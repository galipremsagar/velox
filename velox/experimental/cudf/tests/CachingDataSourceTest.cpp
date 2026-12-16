/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "velox/experimental/cudf/connectors/hive/CacheHostRegistration.h"
#include "velox/experimental/cudf/connectors/hive/CachingDataSource.h"
#include "velox/experimental/cudf/tests/ParquetPageBuilder.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/caching/FileIds.h"
#include "velox/common/caching/SsdCache.h"
#include "velox/common/memory/MallocAllocator.h"

#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <folly/ScopeGuard.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {
using namespace std::chrono_literals;

struct ReadState {
  using Requests = std::vector<std::pair<size_t, size_t>>;

  void recordRead(size_t offset, size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex);
    requests.emplace_back(offset, bytes);
    ++reads;
  }

  Requests recordedReads() {
    std::lock_guard<std::mutex> lock(mutex);
    return requests;
  }

  std::string data = std::string(8192, 'x');
  std::atomic<size_t> reads{0};
  std::atomic<bool> shortRead{false};
  std::atomic<bool> failRead{false};
  // While not negative, every read that covers this offset fails.
  std::atomic<int64_t> failOffset{-1};
  std::atomic<bool> destroyed{false};
  std::shared_future<void> gate;
  // When set, 'gate' holds only the reads that start at this offset.
  std::optional<size_t> gateOffset;
  std::mutex mutex;
  Requests requests;

  bool failsAt(size_t offset, size_t bytes) const {
    const auto failing = failOffset.load();
    return failing >= 0 && offset <= static_cast<size_t>(failing) &&
        static_cast<size_t>(failing) < offset + bytes;
  }
};

class MemorySource : public cudf::io::datasource {
 public:
  explicit MemorySource(std::shared_ptr<ReadState> state)
      : state_(std::move(state)) {}
  ~MemorySource() override {
    state_->destroyed = true;
  }
  size_t size() const override {
    return state_->data.size();
  }
  bool supports_device_read() const override {
    return true;
  }
  bool is_device_read_preferred(size_t) const override {
    return true;
  }
  std::unique_ptr<datasource::buffer> host_read(size_t offset, size_t bytes)
      override {
    std::vector<uint8_t> result(
        offset < size() ? std::min(bytes, size() - offset) : 0);
    result.resize(host_read(offset, result.size(), result.data()));
    return datasource::buffer::create(std::move(result));
  }
  size_t host_read(size_t offset, size_t bytes, uint8_t* dst) override {
    state_->recordRead(offset, bytes);
    if (state_->gate.valid() &&
        (!state_->gateOffset.has_value() || *state_->gateOffset == offset)) {
      state_->gate.wait();
    }
    VELOX_CHECK(!state_->failRead.exchange(false), "Injected remote failure");
    VELOX_CHECK(!state_->failsAt(offset, bytes), "Injected remote failure");
    bytes = offset < size() ? std::min(bytes, size() - offset) : 0;
    if (state_->shortRead.exchange(false) && bytes > 0) {
      --bytes;
    }
    if (bytes > 0) {
      std::memcpy(dst, state_->data.data() + offset, bytes);
    }
    return bytes;
  }

 private:
  std::shared_ptr<ReadState> state_;
};

// External completion, like RemoteHandle::pread: no thread blocks on each
// pending read, and destroying the std::future does not stop writes to dst.
struct AsyncReadControl {
  std::mutex mutex;
  std::vector<std::function<void()>> pending;
  bool open{false};
  std::atomic<size_t> submitted{0};
  std::atomic<size_t> synchronous{0};
  std::atomic<bool> failSubmission{false};
  std::atomic<bool> invalidFuture{false};

  void add(std::function<void()> fill) {
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (!open) {
        pending.push_back(std::move(fill));
        ++submitted;
        return;
      }
    }
    ++submitted;
    fill();
  }

  void completeNewest() {
    std::function<void()> fill;
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (pending.empty()) {
        return;
      }
      fill = std::move(pending.back());
      pending.pop_back();
    }
    fill();
  }

  void releaseAll() {
    std::vector<std::function<void()>> fills;
    {
      std::lock_guard<std::mutex> lock(mutex);
      open = true;
      fills.swap(pending);
    }
    for (auto& fill : fills) {
      fill();
    }
  }
};

class AsyncMemorySource : public MemorySource {
 public:
  AsyncMemorySource(
      std::shared_ptr<ReadState> state,
      std::shared_ptr<AsyncReadControl> control)
      : MemorySource(state), state_(state), control_(std::move(control)) {}

  size_t host_read(size_t offset, size_t bytes, uint8_t* dst) override {
    ++control_->synchronous;
    return MemorySource::host_read(offset, bytes, dst);
  }

  std::future<size_t> host_read_async(size_t offset, size_t bytes, uint8_t* dst)
      override {
    VELOX_CHECK(
        !control_->failSubmission.exchange(false),
        "Injected submission failure");
    if (control_->invalidFuture.exchange(false)) {
      return {};
    }
    auto promise = std::make_shared<std::promise<size_t>>();
    auto future = promise->get_future();
    state_->recordRead(offset, bytes);
    control_->add([state = state_, offset, bytes, dst, promise]() mutable {
      try {
        VELOX_CHECK(
            !state->failRead.exchange(false), "Injected remote failure");
        if (state->shortRead.exchange(false) && bytes != 0) {
          --bytes;
        }
        std::memcpy(dst, state->data.data() + offset, bytes);
        promise->set_value(bytes);
      } catch (...) {
        promise->set_exception(std::current_exception());
      }
    });
    return future;
  }

 private:
  std::shared_ptr<ReadState> state_;
  std::shared_ptr<AsyncReadControl> control_;
};

bool waitUntil(const std::function<bool()>& condition) {
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (!condition() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(1ms);
  }
  return condition();
}

struct StreamGate {
  std::promise<void> entered;
  std::promise<void> release;
  std::shared_future<void> released = release.get_future().share();
};

void CUDART_CB waitForStreamGate(void* argument) {
  auto* gate = static_cast<StreamGate*>(argument);
  gate->entered.set_value();
  gate->released.wait();
}

// Decompressed column chunks (cudf.hive.kvikio-host-cache-decompressed).

using Refusal = ParquetChunkTranscoder::Refusal;

// A file of two column chunks as a Parquet footer would describe them: a
// zstd chunk of a dictionary page and two data pages, then a snappy chunk of
// two data pages. The bodies are large enough for registered cache slabs.
struct TwoChunkFile {
  std::string bytes;
  CachingDataSource::ColumnChunk first;
  CachingDataSource::ColumnChunk second;
  // The chunks as the cache must hold them.
  std::string firstDecompressed;
  std::string secondDecompressed;
};

std::string patternedBody(size_t size, char seed) {
  std::string body(size, '\0');
  for (size_t i = 0; i < size; ++i) {
    body[i] = static_cast<char>(seed + i % 23 + (i / 97) % 5);
  }
  return body;
}

// Describes the chunk of 'pages' at 'offset' of a file the way its footer
// would, the offset index included.
CachingDataSource::ColumnChunk describeChunk(
    test::Codec codec,
    const std::vector<test::TestPage>& pages,
    const std::string& chunk,
    uint64_t offset) {
  const auto layout = ParquetChunkTranscoder::plan(
      reinterpret_cast<const uint8_t*>(chunk.data()),
      chunk.size(),
      codec,
      test::numDataValues(pages));
  EXPECT_EQ(layout.refusal, Refusal::kNone);
  CachingDataSource::ColumnChunk description;
  description.offset = offset;
  description.size = chunk.size();
  description.codec = codec;
  description.numValues = test::numDataValues(pages);
  description.dictionaryPageOffset =
      layout.hasDictionary() ? static_cast<int64_t>(offset) : 0;
  description.dataPageOffset =
      static_cast<int64_t>(offset + layout.sourceDictionarySize());
  auto& locations = description.pageLocations.emplace();
  for (const auto& page : layout.pages) {
    if (!page.dictionary) {
      locations.emplace_back(
          static_cast<int64_t>(offset + page.sourceOffset),
          static_cast<int32_t>(page.sourceSize()));
    }
  }
  return description;
}

TwoChunkFile makeTwoChunkFile() {
  const std::vector<test::TestPage> firstPages{
      {.type = test::kDictionaryPage,
       .body = patternedBody(3'000, 'a'),
       .numValues = 30},
      {.type = test::kDataPage,
       .body = patternedBody(20'000, 'b'),
       .numValues = 1'000,
       .crc = 12'345},
      {.type = test::kDataPage,
       .body = patternedBody(9'000, 'c'),
       .numValues = 500},
  };
  const std::vector<test::TestPage> secondPages{
      {.type = test::kDataPage,
       .body = patternedBody(17'000, 'd'),
       .numValues = 700},
      {.type = test::kDataPage, .body = patternedBody(11, 'e'), .numValues = 1},
  };
  const auto firstChunk = test::makeChunk(test::Codec::kZstd, firstPages);
  const auto secondChunk = test::makeChunk(test::Codec::kSnappy, secondPages);
  TwoChunkFile file;
  // The magic, the chunks, and bytes standing in for the footer.
  file.bytes = "PAR1" + firstChunk + secondChunk + std::string(100, 'f');
  file.first = describeChunk(test::Codec::kZstd, firstPages, firstChunk, 4);
  file.second = describeChunk(
      test::Codec::kSnappy, secondPages, secondChunk, 4 + firstChunk.size());
  file.firstDecompressed = test::expectedChunk(firstPages);
  file.secondDecompressed = test::expectedChunk(secondPages);
  return file;
}

// One column chunk of a ChunkFile.
struct ChunkSpec {
  // Bytes of the bodies of the chunk's data pages.
  std::vector<size_t> pageBytes;
  bool dictionary{false};
  // Makes the last page a V2 data page, which is never rewritten.
  bool dataPageV2{false};
  // Bytes in front of the chunk that belong to no chunk.
  size_t gapBefore{0};
};

// A file of zstd column chunks as a Parquet footer would describe them. The
// chunks touch, as the chunks of a row group do, except where a spec asks
// for a gap.
struct ChunkFile {
  std::string bytes;
  std::vector<CachingDataSource::ColumnChunk> chunks;
  // The chunks as the cache must hold them. Empty for a chunk with a V2
  // page.
  std::vector<std::string> decompressed;

  uint64_t compressedBytes() const {
    uint64_t numBytes{0};
    for (const auto& chunk : chunks) {
      numBytes += chunk.size;
    }
    return numBytes;
  }
};

ChunkFile makeChunkFile(const std::vector<ChunkSpec>& specs) {
  ChunkFile file;
  file.bytes = "PAR1";
  int seed{0};
  const auto nextSeed = [&] { return static_cast<char>('a' + seed++ % 20); };
  for (const auto& spec : specs) {
    std::vector<test::TestPage> pages;
    if (spec.dictionary) {
      pages.push_back(
          {.type = test::kDictionaryPage,
           .body = patternedBody(700, nextSeed()),
           .numValues = 7});
    }
    for (size_t i = 0; i < spec.pageBytes.size(); ++i) {
      const bool v2 = spec.dataPageV2 && i + 1 == spec.pageBytes.size();
      pages.push_back(
          {.type = v2 ? test::kDataPageV2 : test::kDataPage,
           .body = patternedBody(spec.pageBytes[i], nextSeed()),
           .numValues = static_cast<int32_t>(100 + i)});
    }
    const auto chunk = test::makeChunk(test::Codec::kZstd, pages);
    file.bytes.append(spec.gapBefore, '#');
    if (spec.dataPageV2) {
      CachingDataSource::ColumnChunk description;
      description.offset = file.bytes.size();
      description.size = chunk.size();
      description.codec = test::Codec::kZstd;
      description.numValues = test::numDataValues(pages);
      description.dataPageOffset = static_cast<int64_t>(file.bytes.size());
      file.chunks.push_back(description);
      file.decompressed.emplace_back();
    } else {
      file.chunks.push_back(
          describeChunk(test::Codec::kZstd, pages, chunk, file.bytes.size()));
      file.decompressed.push_back(test::expectedChunk(pages));
    }
    file.bytes += chunk;
  }
  // Bytes standing in for the footer.
  file.bytes += std::string(100, 'f');
  return file;
}

std::string toString(const cudf::io::datasource::buffer& buffer) {
  return std::string(
      reinterpret_cast<const char*>(buffer.data()), buffer.size());
}

class CachingDataSourceTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    // This test executable owns its remote executor.
    setenv("KVIKIO_NTHREADS", "2", 1);
    setenv("KVIKIO_REMOTE_IO_MAX_CONCURRENT_REQUESTS", "8", 1);
  }

  std::unique_ptr<cudf::io::datasource> source(bool cacheable = true) {
    return maybeCacheKvikioDataSource(
        std::make_unique<MemorySource>(read_),
        path_,
        cache_.get(),
        cacheable,
        stats_);
  }
  std::string fromDevice(const uint8_t* device, size_t bytes) {
    std::string result(bytes, '\0');
    CUDF_CUDA_TRY(
        cudaMemcpy(result.data(), device, bytes, cudaMemcpyDeviceToHost));
    return result;
  }

  std::unique_ptr<cudf::io::datasource> asyncSource(
      const std::shared_ptr<AsyncReadControl>& control) {
    return maybeCacheKvikioDataSource(
        std::make_unique<AsyncMemorySource>(read_, control),
        path_,
        cache_.get(),
        true,
        stats_);
  }

  void checkAsyncWindow() {
    constexpr size_t kRequests = 24;
    constexpr size_t kBytes = 4096;
    read_->data.resize(kRequests * kBytes);
    for (size_t i = 0; i < read_->data.size(); ++i) {
      read_->data[i] = static_cast<char>(i % 251);
    }
    auto control = std::make_shared<AsyncReadControl>();
    auto input = asyncSource(control);
    rmm::cuda_stream stream;
    rmm::device_buffer destination(
        read_->data.size(),
        stream,
        cudf::get_current_device_resource_ref());
    auto* dst = static_cast<uint8_t*>(destination.data());
    std::vector<std::future<size_t>> reads;
    // Release before the future destructors, including on an ASSERT failure.
    auto release = folly::makeGuard([&] { control->releaseAll(); });
    for (size_t i = 0; i < kRequests; ++i) {
      reads.push_back(input->device_read_async(
          i * kBytes, kBytes, dst + i * kBytes, stream));
    }
    ASSERT_TRUE(waitUntil([&] { return control->submitted.load() >= 8; }));
    std::this_thread::sleep_for(20ms);
    EXPECT_EQ(control->submitted, 8)
        << "The host-read window must exceed two executor threads but stay bounded";
    EXPECT_EQ(control->synchronous, 0);
    control->releaseAll();
    for (auto& read : reads) {
      EXPECT_EQ(read.get(), kBytes);
    }
    EXPECT_EQ(fromDevice(dst, read_->data.size()), read_->data);
    EXPECT_EQ(read_->reads, kRequests);
    const auto metrics = stats_->stats();
    EXPECT_EQ(metrics.at("cudfKvikioCacheAsyncFillSubmitted").sum, kRequests);
    EXPECT_EQ(metrics.at("cudfKvikioCacheAsyncFillInFlightSamples").max, 8);
    EXPECT_EQ(metrics.count("cudfKvikioCacheDeferredHostReads"), 0);
    EXPECT_EQ(metrics.count("cudfKvikioCacheAsyncReadFailures"), 0);
  }

  void checkDeviceFragments(bool nonContiguous = false) {
    // More fragments than the per-key retry limit, with nonuniform data to
    // catch incorrect source offsets or overwriting an earlier destination.
    constexpr size_t kFragments = 40;
    constexpr size_t kFragmentBytes = 4096;
    constexpr size_t kTailBytes = 4096 + 731;
    constexpr size_t kPrefixBytes = kFragments * kFragmentBytes;
    constexpr size_t kBytes = kPrefixBytes + kTailBytes;
    read_->data.resize(kBytes);
    for (size_t i = 0; i < kBytes; ++i) {
      read_->data[i] = static_cast<char>(i % 251);
    }
    const bool registrationEnabled = CacheHostRegistration::enabled();
    if (nonContiguous && registrationEnabled) {
      CacheHostRegistration::configure(false, 0);
    }
    StringIdLease file(fileIds(), path_);
    for (size_t offset = 0; offset < kPrefixBytes; offset += kFragmentBytes) {
      auto pin = cache_->findOrCreate(
          {file.id(), offset}, kFragmentBytes, !nonContiguous);
      auto* entry = pin.checkedEntry();
      ASSERT_TRUE(entry->isExclusive());
      ASSERT_EQ(entry->hasContiguousData(), !nonContiguous);
      size_t copied = 0;
      for (const auto& range : entry->dataRanges(kFragmentBytes)) {
        std::memcpy(
            range.data(), read_->data.data() + offset + copied, range.size());
        copied += range.size();
      }
      entry->setExclusiveToShared();
    }
    if (nonContiguous && registrationEnabled) {
      CacheHostRegistration::configure(true, 32ULL << 20);
    }
    auto control = std::make_shared<AsyncReadControl>();
    control->releaseAll();
    auto input = asyncSource(control);
    rmm::cuda_stream stream;
    rmm::device_buffer destination(
        kBytes, stream, cudf::get_current_device_resource_ref());
    auto* dst = static_cast<uint8_t*>(destination.data());
    EXPECT_EQ(
        input->device_read_async(0, kBytes, dst, stream).get(), kBytes);
    EXPECT_EQ(fromDevice(dst, kBytes), read_->data);
    EXPECT_EQ(
        read_->recordedReads(),
        (ReadState::Requests{{kPrefixBytes, kTailBytes}}));
    EXPECT_EQ(control->synchronous, 0);
    auto metrics = stats_->stats();
    EXPECT_EQ(metrics.at("cudfKvikioCacheHitBytes").sum, kPrefixBytes);
    EXPECT_EQ(metrics.at("cudfKvikioCacheMissBytes").sum, kTailBytes);
    EXPECT_EQ(metrics.at("cudfKvikioCacheReusedPrefixes").sum, kFragments);
    EXPECT_EQ(metrics.at("cudfKvikioCacheReusedPrefixBytes").sum, kPrefixBytes);
    EXPECT_EQ(metrics.count("cudfKvikioCacheAsyncReadSynchronousFallbacks"), 0);

    // Synchronous overloads and a smaller final fragment use the same chain.
    EXPECT_EQ(
        input->device_read(0, kBytes - 17, dst, stream), kBytes - 17);
    auto owned = input->device_read(0, kBytes, stream);
    EXPECT_EQ(fromDevice(owned->data(), owned->size()), read_->data);
    EXPECT_EQ(fromDevice(dst, kBytes - 17), read_->data.substr(0, kBytes - 17));
    EXPECT_EQ(read_->reads, 1);
  }

  // A caching source of the fixture's bytes under a path of its own: the
  // refusals of decompressed chunks are remembered per path for the life of
  // the process, so the path also names the run of the test, which may be
  // repeated in one process.
  std::unique_ptr<cudf::io::datasource> sourceAt(
      const std::string& name,
      std::optional<int64_t> modificationTime = std::nullopt) {
    return maybeCacheKvikioDataSource(
        std::make_unique<MemorySource>(read_),
        "s3://test/decompressed/" + std::to_string(testRun_) + "/" + name,
        cache_.get(),
        true,
        stats_,
        modificationTime);
  }

  static CachingDataSource* caching(
      const std::unique_ptr<cudf::io::datasource>& input) {
    auto* source = dynamic_cast<CachingDataSource*>(input.get());
    EXPECT_NE(source, nullptr);
    return source;
  }

  // The same over a source whose asynchronous host reads complete when
  // 'control' says so.
  std::unique_ptr<cudf::io::datasource> asyncSourceAt(
      const std::string& name,
      const std::shared_ptr<AsyncReadControl>& control) {
    return maybeCacheKvikioDataSource(
        std::make_unique<AsyncMemorySource>(read_, control),
        "s3://test/decompressed/" + std::to_string(testRun_) + "/" + name,
        cache_.get(),
        true,
        stats_);
  }

  // The cache key of the decompressed form of the chunk at 'offset' of the
  // file that sourceAt('name') reads, without a modification time.
  cache::RawFileCacheKey decompressedKey(
      const std::string& name,
      uint64_t offset) {
    decompressedFiles_.push_back(
        std::make_unique<StringIdLease>(
            fileIds(),
            "s3://test/decompressed/" + std::to_string(testRun_) + "/" + name +
                "#cudf-decompressed-v1#" + std::to_string(read_->data.size()) +
                "#"));
    return {decompressedFiles_.back()->id(), offset};
  }

  uint64_t statCount(const std::string& name) const {
    const auto metrics = stats_->stats();
    const auto it = metrics.find(name);
    return it == metrics.end() ? 0 : it->second.count;
  }

  // Gives the chunks of 'chunks' that 'layouts' accepted touching ranges
  // from the base offset, in their order, and returns what the source then
  // serves for those ranges.
  static std::string installAndRead(
      const std::unique_ptr<cudf::io::datasource>& input,
      const std::vector<CachingDataSource::ColumnChunk>& chunks,
      const std::vector<ParquetChunkTranscoder::Layout>& layouts) {
    auto* source = caching(input);
    const auto base = source->decompressedBaseOffset();
    std::vector<CachingDataSource::DecompressedRange> ranges;
    auto offset = base;
    for (size_t i = 0; i < chunks.size(); ++i) {
      if (!layouts[i].ok()) {
        continue;
      }
      ranges.push_back(
          {.offset = offset, .size = layouts[i].size, .chunk = chunks[i]});
      offset += layouts[i].size;
    }
    source->setDecompressedRanges(std::move(ranges));
    return toString(*input->host_read(base, offset - base));
  }

  // Compares the page lists of two layouts of one chunk.
  static void expectSameLayout(
      const ParquetChunkTranscoder::Layout& actual,
      const ParquetChunkTranscoder::Layout& expected) {
    EXPECT_EQ(actual.refusal, expected.refusal);
    EXPECT_EQ(actual.size, expected.size);
    ASSERT_EQ(actual.pages.size(), expected.pages.size());
    for (size_t i = 0; i < actual.pages.size(); ++i) {
      SCOPED_TRACE(i);
      EXPECT_EQ(actual.pages[i].dictionary, expected.pages[i].dictionary);
      EXPECT_EQ(actual.pages[i].numValues, expected.pages[i].numValues);
      EXPECT_EQ(actual.pages[i].offset, expected.pages[i].offset);
      EXPECT_EQ(actual.pages[i].headerSize, expected.pages[i].headerSize);
      EXPECT_EQ(actual.pages[i].bodySize, expected.pages[i].bodySize);
      EXPECT_EQ(actual.pages[i].sourceOffset, expected.pages[i].sourceOffset);
      EXPECT_EQ(
          actual.pages[i].sourceHeaderSize, expected.pages[i].sourceHeaderSize);
      EXPECT_EQ(
          actual.pages[i].sourceBodySize, expected.pages[i].sourceBodySize);
    }
  }

  // Four chunks that touch: a small one, one with a dictionary, one of twelve
  // pages and a small one.
  static ChunkFile makeFourChunkFile() {
    return makeChunkFile(
        {{.pageBytes = {3'000}},
         {.pageBytes = {9'000, 400}, .dictionary = true},
         {.pageBytes =
              {5'000,
               5'100,
               5'200,
               5'300,
               5'400,
               5'500,
               5'600,
               5'700,
               5'800,
               5'900,
               6'000,
               6'100}},
         {.pageBytes = {2'000, 2'500}}});
  }

  int64_t stat(const std::string& name) const {
    const auto metrics = stats_->stats();
    const auto it = metrics.find(name);
    return it == metrics.end() ? 0 : it->second.sum;
  }

  // Prepares both chunks of 'file' and gives them touching ranges at the
  // base offset. Returns the base offset.
  uint64_t installBothChunks(
      const std::unique_ptr<cudf::io::datasource>& input,
      const TwoChunkFile& file) {
    auto* source = caching(input);
    const auto first = source->prepareDecompressedChunk(file.first);
    EXPECT_EQ(first.refusal, Refusal::kNone);
    EXPECT_EQ(first.size, file.firstDecompressed.size());
    const auto second = source->prepareDecompressedChunk(file.second);
    EXPECT_EQ(second.refusal, Refusal::kNone);
    EXPECT_EQ(second.size, file.secondDecompressed.size());
    const auto base = source->decompressedBaseOffset();
    source->setDecompressedRanges(
        {{.offset = base, .size = first.size, .chunk = file.first},
         {.offset = base + first.size,
          .size = second.size,
          .chunk = file.second}});
    return base;
  }

  void checkDecompressedDeviceReads(const std::string& name) {
    const auto file = makeTwoChunkFile();
    read_->data = file.bytes;
    auto input = sourceAt(name);
    const auto base = installBothChunks(input, file);
    const auto expected = file.firstDecompressed + file.secondDecompressed;

    rmm::cuda_stream stream;
    rmm::device_buffer destination(
        expected.size(), stream, cudf::get_current_device_resource_ref());
    auto* dst = static_cast<uint8_t*>(destination.data());
    // One read over both chunks, as cuDF joins ranges that touch.
    EXPECT_EQ(
        input->device_read_async(base, expected.size(), dst, stream).get(),
        expected.size());
    EXPECT_EQ(fromDevice(dst, expected.size()), expected);
    // The synchronous overload, from inside the first chunk into the second.
    const auto firstSize = file.firstDecompressed.size();
    EXPECT_EQ(input->device_read(base + 5, firstSize, dst, stream), firstSize);
    EXPECT_EQ(fromDevice(dst, firstSize), expected.substr(5, firstSize));
    // The owning overload, clamped at the end of the last range.
    auto owned = input->device_read(base + firstSize, expected.size(), stream);
    EXPECT_EQ(
        fromDevice(owned->data(), owned->size()), file.secondDecompressed);
    // Nothing was fetched for these reads: only the two fills.
    EXPECT_EQ(read_->reads, 2);
    EXPECT_EQ(stat("cudfKvikioDecompressedReads"), 3);
    EXPECT_EQ(
        stat("cudfKvikioDecompressedHitBytes"),
        expected.size() + firstSize + file.secondDecompressed.size());
    EXPECT_EQ(
        stat("cudfKvikioCacheHostToDeviceBytes"),
        stat("cudfKvikioDecompressedHitBytes"));
  }

  std::shared_ptr<memory::MallocAllocator> allocator_ =
      std::make_shared<memory::MallocAllocator>(
          memory::MemoryAllocator::Options{
              .capacity = 16 << 20,
              .reservationByteLimit = 0});
  std::shared_ptr<cache::AsyncDataCache> cache_ =
      cache::AsyncDataCache::create(allocator_.get());
  std::shared_ptr<ReadState> read_ = std::make_shared<ReadState>();
  std::shared_ptr<IoStats> stats_ = std::make_shared<IoStats>();
  const std::string path_ = "s3://test/caching-datasource";
  // Counts the fixtures made in this process.
  static inline std::atomic<int> numTestRuns_{0};
  const int testRun_{numTestRuns_++};
  // Keeps the file IDs of decompressedKey() from being given to other files.
  std::vector<std::unique_ptr<StringIdLease>> decompressedFiles_;
  // The bounds of the group fills are those of the process: a test that
  // changes them gets the ones it found back.
  const CachingDataSource::DecompressedFillLimits fillLimits_{
      CachingDataSource::decompressedFillLimits()};

 public:
  ~CachingDataSourceTest() override {
    CachingDataSource::setDecompressedFillLimitsForTesting(fillLimits_);
  }
};

class RegisteredCachingDataSourceTest : public CachingDataSourceTest {
 protected:
  void SetUp() override {
    CacheHostRegistration::configure(true, 32ULL << 20);
    CacheHostRegistration::setBlockSizesForTesting(1 << 20, 2 << 20);
    read_->data.resize(128 << 10);
    for (size_t i = 0; i < read_->data.size(); ++i) {
      read_->data[i] = static_cast<char>(i % 251);
    }
  }
  void TearDown() override {
    cache_->shutdown();
    EXPECT_EQ(CacheHostRegistration::testingReservedBytes(), 0);
    CacheHostRegistration::configure(false, 0);
    CacheHostRegistration::setBlockSizesForTesting(64ULL << 20, 256ULL << 20);
    CacheHostRegistration::setFailureAtForTesting(0);
  }
};

TEST_F(CachingDataSourceTest, asyncFillsExceedExecutorThreadsAndStayBounded) {
  checkAsyncWindow();
}

TEST_F(
    RegisteredCachingDataSourceTest,
    asyncFillsExceedExecutorThreadsAndStayBounded) {
  checkAsyncWindow();
  EXPECT_GT(stats_->stats().at("cudfCacheRegisteredH2DBytes").sum, 0);
}

TEST_F(CachingDataSourceTest, deviceReadsReuseCachedFragments) {
  checkDeviceFragments();
}

TEST_F(CachingDataSourceTest, deviceReadsReuseNonContiguousFragments) {
  checkDeviceFragments(true);
}

TEST_F(RegisteredCachingDataSourceTest, deviceReadsReuseRegisteredFragments) {
  checkDeviceFragments();
  EXPECT_GT(stats_->stats().at("cudfCacheRegisteredH2DBytes").sum, 0);
  EXPECT_EQ(stats_->stats().count("cudfCacheHostRegistrationFallbackBytes"), 0);
}

TEST_F(RegisteredCachingDataSourceTest, deviceReadsReuseMixedBackingFragments) {
  checkDeviceFragments(true);
  EXPECT_GT(stats_->stats().at("cudfCacheRegisteredH2DBytes").sum, 0);
  EXPECT_EQ(
      stats_->stats().at("cudfCacheHostRegistrationFallbackBytes").sum,
      3 * 40 * 4096);
}

TEST_F(
    CachingDataSourceTest,
    longerAsyncReadWaitsForPrefixThenFillsOnlySuffix) {
  auto control = std::make_shared<AsyncReadControl>();
  auto input = asyncSource(control);
  rmm::cuda_stream stream;
  rmm::device_buffer destination(
      5120, stream, cudf::get_current_device_resource_ref());
  auto* dst = static_cast<uint8_t*>(destination.data());
  std::vector<std::future<size_t>> reads;
  auto release = folly::makeGuard([&] { control->releaseAll(); });
  reads.push_back(input->device_read_async(0, 1024, dst, stream));
  ASSERT_TRUE(waitUntil([&] { return control->submitted.load() == 1; }));
  reads.push_back(input->device_read_async(0, 4096, dst + 1024, stream));
  ASSERT_TRUE(
      waitUntil([&] { return cache_->refreshStats().numWaitExclusive > 0; }));
  control->completeNewest();
  ASSERT_TRUE(waitUntil([&] { return control->submitted.load() == 2; }));
  EXPECT_EQ(reads.front().get(), 1024);
  EXPECT_EQ(
      read_->recordedReads(), (ReadState::Requests{{0, 1024}, {1024, 3072}}));
  control->releaseAll();
  EXPECT_EQ(reads.back().get(), 4096);
  EXPECT_EQ(fromDevice(dst, 5120), std::string(5120, 'x'));
  EXPECT_EQ(stats_->stats().at("cudfKvikioCacheHitBytes").sum, 1024);
  EXPECT_EQ(stats_->stats().at("cudfKvikioCacheMissBytes").sum, 4096);
  EXPECT_EQ(control->synchronous, 0);
}

TEST_F(
    RegisteredCachingDataSourceTest,
    discardRetainsAllFragmentsUntilH2DCompletes) {
  constexpr size_t kFragments = 9;
  constexpr size_t kFragmentBytes = 4096;
  constexpr size_t kBytes = kFragments * kFragmentBytes;
  auto input = source();
  for (size_t offset = 0; offset < kBytes; offset += kFragmentBytes) {
    input->host_read(offset, kFragmentBytes);
  }
  rmm::cuda_stream stream;
  rmm::device_buffer destination(
      kBytes, stream, cudf::get_current_device_resource_ref());
  stream.synchronize();
  auto* dst = static_cast<uint8_t*>(destination.data());
  StreamGate gate;
  std::future<size_t> read;
  std::future<void> discard;
  bool released = false;
  auto release = folly::makeGuard([&] {
    if (!released) {
      gate.release.set_value();
    }
  });
  CUDF_CUDA_TRY(cudaLaunchHostFunc(stream.value(), waitForStreamGate, &gate));
  read = input->device_read_async(0, kBytes, dst, stream);
  ASSERT_TRUE(waitUntil([&] {
    auto metrics = stats_->stats();
    auto it = metrics.find("cudfCacheRegisteredH2DBytes");
    return it != metrics.end() && it->second.sum == kBytes;
  }));
  input.reset();
  discard = std::async(
      std::launch::async, [read = std::move(read)]() mutable { read = {}; });
  cache_->clear();
  EXPECT_EQ(cache_->refreshStats().numEntries, kFragments);
  EXPECT_EQ(discard.wait_for(20ms), std::future_status::timeout);
  gate.release.set_value();
  released = true;
  discard.get();
  EXPECT_EQ(fromDevice(dst, kBytes), read_->data.substr(0, kBytes));
  EXPECT_EQ(read_->reads, kFragments);
  cache_->clear();
  EXPECT_EQ(cache_->refreshStats().numEntries, 0);
  EXPECT_EQ(CacheHostRegistration::poolStats().usedBytes, 0);
}

TEST_F(
    RegisteredCachingDataSourceTest,
    failingSuffixFencesPrefixAndDoesNotInvalidateIt) {
  for (const bool shortRead : {false, true}) {
    SCOPED_TRACE(shortRead);
    cache_->clear();
    auto control = std::make_shared<AsyncReadControl>();
    auto input = asyncSource(control);
    input->host_read(0, 4096);
    const auto initialRequests = read_->recordedReads().size();
    rmm::cuda_stream stream;
    rmm::device_buffer destination(
        8192, stream, cudf::get_current_device_resource_ref());
    stream.synchronize();
    auto* dst = static_cast<uint8_t*>(destination.data());
    StreamGate gate;
    std::future<size_t> read;
    std::future<void> completion;
    bool released = false;
    auto release = folly::makeGuard([&] {
      control->releaseAll();
      if (!released) {
        gate.release.set_value();
      }
    });
    CUDF_CUDA_TRY(cudaLaunchHostFunc(stream.value(), waitForStreamGate, &gate));
    read = input->device_read_async(0, 8192, dst, stream);
    ASSERT_TRUE(waitUntil([&] { return control->submitted.load() == 1; }));
    EXPECT_EQ(
        read_->recordedReads().back(), (std::pair<size_t, size_t>{4096, 4096}));
    if (shortRead) {
      read_->shortRead = true;
    } else {
      read_->failRead = true;
    }
    completion =
        std::async(std::launch::async, [read = std::move(read)]() mutable {
          EXPECT_THROW(read.get(), VeloxRuntimeError);
        });
    control->releaseAll();
    cache_->clear();
    EXPECT_GE(cache_->refreshStats().numEntries, 1);
    EXPECT_EQ(completion.wait_for(20ms), std::future_status::timeout)
        << "A failing suffix must not release a still-copying prefix";
    gate.release.set_value();
    released = true;
    completion.get();
    EXPECT_EQ(fromDevice(dst, 4096), read_->data.substr(0, 4096));
    EXPECT_EQ(
        input->device_read_async(0, 8192, dst, stream).get(), 8192);
    EXPECT_EQ(fromDevice(dst, 8192), read_->data.substr(0, 8192));
    EXPECT_EQ(read_->recordedReads().size(), initialRequests + 2);
    EXPECT_EQ(
        read_->recordedReads().back(), (std::pair<size_t, size_t>{4096, 4096}));
  }
}

TEST_F(CachingDataSourceTest, asyncSharedFillAndOutOfOrderCompletion) {
  read_->data.assign(16384, 'a');
  auto control = std::make_shared<AsyncReadControl>();
  auto input = asyncSource(control);
  rmm::cuda_stream stream;
  rmm::device_buffer destination(
      16384, stream, cudf::get_current_device_resource_ref());
  auto* dst = static_cast<uint8_t*>(destination.data());
  std::vector<std::future<size_t>> reads;
  auto release = folly::makeGuard([&] { control->releaseAll(); });
  reads.push_back(input->device_read_async(0, 4096, dst, stream));
  ASSERT_TRUE(waitUntil([&] { return control->submitted.load() == 1; }));
  // Two followers of the pending fill must not occupy the two executor
  // threads and prevent a later, independent fill from being submitted.
  reads.push_back(input->device_read_async(0, 4096, dst + 4096, stream));
  reads.push_back(input->device_read_async(0, 4096, dst + 8192, stream));
  reads.push_back(
      input->device_read_async(4096, 4096, dst + 12288, stream));
  ASSERT_TRUE(waitUntil([&] { return control->submitted.load() == 2; }));
  control->completeNewest();
  ASSERT_TRUE(waitUntil([&] {
    return stats_->stats().contains("cudfKvikioCacheHostToDeviceBytes");
  })) << "A ready range must complete while the oldest range is still pending";
  EXPECT_EQ(reads.back().get(), 4096);
  EXPECT_EQ(fromDevice(dst + 12288, 4096), std::string(4096, 'a'));
  control->releaseAll();
  for (size_t i = 0; i < reads.size() - 1; ++i) {
    EXPECT_EQ(reads[i].get(), 4096);
  }
  EXPECT_EQ(control->submitted, 2);
  EXPECT_EQ(stats_->stats().at("cudfKvikioCacheHitBytes").sum, 8192);
  EXPECT_EQ(fromDevice(dst, 16384), std::string(16384, 'a'));
}

TEST_F(CachingDataSourceTest, asyncFailedAndShortFillsAreNotPublished) {
  auto control = std::make_shared<AsyncReadControl>();
  control->releaseAll();
  auto input = asyncSource(control);
  rmm::cuda_stream stream;
  rmm::device_buffer destination(
      4096, stream, cudf::get_current_device_resource_ref());
  auto* dst = static_cast<uint8_t*>(destination.data());
  read_->failRead = true;
  EXPECT_THROW(
      input->device_read_async(0, 4096, dst, stream).get(),
      VeloxRuntimeError);
  read_->shortRead = true;
  EXPECT_THROW(
      input->device_read_async(0, 4096, dst, stream).get(),
      VeloxRuntimeError);
  control->failSubmission = true;
  EXPECT_THROW(
      input->device_read_async(0, 4096, dst, stream).get(),
      VeloxRuntimeError);
  control->invalidFuture = true;
  EXPECT_THROW(
      input->device_read_async(0, 4096, dst, stream).get(),
      VeloxRuntimeError);
  EXPECT_EQ(input->device_read_async(0, 4096, dst, stream).get(), 4096);
  EXPECT_EQ(input->device_read_async(0, 4096, dst, stream).get(), 4096);
  EXPECT_EQ(control->submitted, 3);
  EXPECT_EQ(stats_->stats().at("cudfKvikioCacheAsyncReadFailures").sum, 4);
  EXPECT_EQ(fromDevice(dst, 4096), read_->data.substr(0, 4096));
}

TEST_F(
    CachingDataSourceTest,
    discardedAsyncReadDrainsBeforeReleasingCacheStorage) {
  auto control = std::make_shared<AsyncReadControl>();
  auto input = asyncSource(control);
  rmm::cuda_stream stream;
  rmm::device_buffer destination(
      4096, stream, cudf::get_current_device_resource_ref());
  auto* dst = static_cast<uint8_t*>(destination.data());
  auto read = input->device_read_async(0, 4096, dst, stream);
  std::future<void> discard;
  auto release = folly::makeGuard([&] { control->releaseAll(); });
  ASSERT_TRUE(waitUntil([&] { return control->submitted.load() == 1; }));
  input.reset();
  discard = std::async(
      std::launch::async, [read = std::move(read)]() mutable { read = {}; });
  cache_->clear();
  // numEntries counts published entries, not this still-exclusive fill.
  EXPECT_EQ(cache_->refreshStats().numExclusive, 1);
  EXPECT_FALSE(read_->destroyed);
  EXPECT_EQ(discard.wait_for(20ms), std::future_status::timeout);
  control->releaseAll();
  discard.get();
  EXPECT_EQ(fromDevice(dst, 4096), read_->data.substr(0, 4096));
  cache_->clear();
  EXPECT_EQ(cache_->refreshStats().numEntries, 0);
}

TEST_F(CachingDataSourceTest, asyncCapacityFailureUsesUncachedFallback) {
  read_->data.assign(32 << 20, 'b');
  auto control = std::make_shared<AsyncReadControl>();
  auto input = asyncSource(control);
  rmm::cuda_stream stream;
  rmm::device_buffer destination(
      read_->data.size(),
      stream,
      cudf::get_current_device_resource_ref());
  auto* dst = static_cast<uint8_t*>(destination.data());
  EXPECT_EQ(
      input->device_read_async(0, read_->data.size(), dst, stream).get(),
      read_->data.size());
  EXPECT_EQ(control->submitted, 0);
  EXPECT_EQ(control->synchronous, 1);
  EXPECT_EQ(
      stats_->stats().at("cudfKvikioCacheAsyncReadSynchronousFallbacks").sum,
      1);
  EXPECT_EQ(fromDevice(dst, read_->data.size()), read_->data);
  EXPECT_EQ(cache_->refreshStats().numEntries, 0);
}

TEST_F(RegisteredCachingDataSourceTest, missesHitsAndSynchronousOverloads) {
  auto input = source();
  rmm::cuda_stream stream;
  constexpr size_t kSize = 17 * 4096 + 37;
  rmm::device_buffer destination(
      kSize, stream, cudf::get_current_device_resource_ref());
  auto* dst = static_cast<uint8_t*>(destination.data());
  EXPECT_EQ(
      input->device_read_async(19, kSize, dst, stream).get(), kSize);
  EXPECT_EQ(input->device_read(19, kSize, dst, stream), kSize);
  auto owned = input->device_read(19, kSize, stream);
  EXPECT_EQ(fromDevice(dst, kSize), read_->data.substr(19, kSize));
  EXPECT_EQ(
      fromDevice(owned->data(), owned->size()), read_->data.substr(19, kSize));
  EXPECT_EQ(read_->reads, 1);
  EXPECT_GT(CacheHostRegistration::testingReservedBytes(), 0);
  const auto metrics = stats_->stats();
  EXPECT_EQ(metrics.at("cudfCacheRegisteredH2DBytes").sum, 3 * kSize);
  EXPECT_EQ(metrics.at("cudfKvikioCacheMissBytes").sum, kSize);
  EXPECT_EQ(metrics.at("cudfKvikioCacheHitBytes").sum, 2 * kSize);
  EXPECT_EQ(metrics.count("cudfCacheHostRegistrationFallbackBytes"), 0);
  EXPECT_GT(metrics.at("cudfCacheHostRegistrationReusedBytes").sum, 0);
  EXPECT_EQ(metrics.count("cudfCacheHostUnregisteredBytes"), 0);
  // Registration retention does not alter the cached data.
  EXPECT_EQ(input->host_read(19, kSize)->size(), kSize);
  EXPECT_EQ(read_->reads, 1);
}

TEST_F(
    RegisteredCachingDataSourceTest,
    preexistingNonContiguousCacheHitUsesFallback) {
  CacheHostRegistration::configure(false, 0);
  StringIdLease file(fileIds(), path_);
  auto pin = cache_->findOrCreate({file.id(), 0}, read_->data.size(), false);
  auto* entry = pin.checkedEntry();
  ASSERT_FALSE(entry->hasContiguousData());
  size_t offset = 0;
  for (const auto& range : entry->dataRanges(read_->data.size())) {
    std::memcpy(range.data(), read_->data.data() + offset, range.size());
    offset += range.size();
  }
  entry->setExclusiveToShared();
  CacheHostRegistration::configure(true, 32ULL << 20);
  auto input = source();
  rmm::cuda_stream stream;
  auto result = input->device_read(0, read_->data.size(), stream);
  EXPECT_EQ(fromDevice(result->data(), result->size()), read_->data);
  EXPECT_EQ(read_->reads, 0);
  EXPECT_EQ(
      stats_->stats().at("cudfCacheHostRegistrationFallbackBytes").sum,
      result->size());
}

TEST_F(RegisteredCachingDataSourceTest, smallerReadsReuseCompleteOwner) {
  auto input = source();
  rmm::cuda_stream stream;
  auto first = input->device_read(0, read_->data.size(), stream);
  const auto calls = stats_->stats().at("cudfCacheHostRegisterCalls").sum;
  CacheHostRegistration::setFailureAtForTesting(1);
  auto slice = input->device_read(0, 4096, stream);
  EXPECT_EQ(
      fromDevice(slice->data(), slice->size()), read_->data.substr(0, 4096));
  EXPECT_EQ(stats_->stats().at("cudfCacheHostRegisterCalls").sum, calls);
  EXPECT_GT(stats_->stats().at("cudfCacheHostRegistrationReusedBytes").sum, 0);
  EXPECT_EQ(read_->reads, 1);
}

TEST_F(RegisteredCachingDataSourceTest, smallReadCannotRetainOversizedOwner) {
  auto input = source();
  input->host_read(0, read_->data.size());
  CacheHostRegistration::configure(true, 32 << 10);
  rmm::cuda_stream stream;
  auto slice = input->device_read(0, 4096, stream);
  EXPECT_EQ(
      fromDevice(slice->data(), slice->size()), read_->data.substr(0, 4096));
  // Disabling pinning must not free backing that still owns cached data.
  EXPECT_GT(CacheHostRegistration::testingRetainedBytes(), 0);
  EXPECT_EQ(CacheHostRegistration::testingReservedBytes(), 0);
  EXPECT_EQ(
      stats_->stats().at("cudfCacheHostRegistrationFallbackBytes").sum, 4096);
  EXPECT_EQ(read_->reads, 1);
}

TEST_F(RegisteredCachingDataSourceTest, registrationFallbackDoesNotRefetch) {
  auto input = source();
  rmm::cuda_stream stream;
  for (const bool budgetFailure : {false, true}) {
    CacheHostRegistration::configure(true, budgetFailure ? 1 : 32ULL << 20);
    CacheHostRegistration::setFailureAtForTesting(budgetFailure ? 0 : 1);
    auto result = input->device_read(0, read_->data.size(), stream);
    EXPECT_EQ(fromDevice(result->data(), result->size()), read_->data);
    EXPECT_EQ(read_->reads, 1);
    EXPECT_EQ(CacheHostRegistration::testingReservedBytes(), 0);
  }
  EXPECT_EQ(
      stats_->stats().at("cudfCacheHostRegistrationFallbackBytes").sum,
      2 * read_->data.size());
}

TEST_F(RegisteredCachingDataSourceTest, failedFillReturnsSliceToPreparedSlab) {
  auto input = source();
  rmm::cuda_stream stream;
  read_->failRead = true;
  EXPECT_THROW(
      input->device_read(0, read_->data.size(), stream),
      VeloxRuntimeError);
  EXPECT_GT(CacheHostRegistration::testingReservedBytes(), 0);
  EXPECT_EQ(CacheHostRegistration::poolStats().usedBytes, 0);
  EXPECT_EQ(stats_->stats().count("cudfCacheHostRegistrationAttempts"), 0);
  auto result = input->device_read(0, read_->data.size(), stream);
  EXPECT_EQ(fromDevice(result->data(), result->size()), read_->data);
}

TEST_F(
    RegisteredCachingDataSourceTest,
    completionAndDiscardRetainCacheAndRegistration) {
  for (const bool discard : {false, true}) {
    SCOPED_TRACE(discard);
    stats_ = std::make_shared<IoStats>();
    auto input = source();
    input->host_read(0, read_->data.size());
    StringIdLease file(fileIds(), path_);
    auto pin = cache_->findOrCreate({file.id(), 0}, read_->data.size(), true);
    // Register before gating CUDA: cudaHostRegister itself is allowed to
    // synchronize. The read shares this registration without another API call.
    auto registration = CacheHostRegistration::tryAcquire(
        std::span<const cache::CachePin>(&pin, 1));
    ASSERT_TRUE(registration);
    rmm::cuda_stream stream;
    rmm::device_buffer destination(
        read_->data.size(),
        stream,
        cudf::get_current_device_resource_ref());
    StreamGate gate;
    CUDF_CUDA_TRY(cudaLaunchHostFunc(stream.value(), waitForStreamGate, &gate));
    auto future = input->device_read_async(
        0,
        read_->data.size(),
        static_cast<uint8_t*>(destination.data()),
        stream);
    input.reset();
    auto completion = std::async(
        std::launch::async, [future = std::move(future), discard]() mutable {
          if (discard) {
            future = {};
          } else {
            future.get();
          }
        });
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (!stats_->stats().contains("cudfCacheHostRegistrationSharedBytes") &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(1ms);
    }
    const bool shared =
        stats_->stats().contains("cudfCacheHostRegistrationSharedBytes");
    if (shared) {
      registration.reset();
      pin.clear();
      cache_->clear();
      EXPECT_GT(cache_->refreshStats().numEntries, 0);
      EXPECT_GT(CacheHostRegistration::testingReservedBytes(), 0);
      EXPECT_EQ(completion.wait_for(0s), std::future_status::timeout);
    }
    gate.release.set_value();
    completion.get();
    EXPECT_TRUE(shared);
    registration.reset();
    pin.clear();
    EXPECT_GT(CacheHostRegistration::testingReservedBytes(), 0);
    EXPECT_EQ(
        fromDevice(
            static_cast<const uint8_t*>(destination.data()),
            read_->data.size()),
        read_->data);
    cache_->clear();
    EXPECT_EQ(cache_->refreshStats().numEntries, 0);
    EXPECT_EQ(CacheHostRegistration::poolStats().usedBytes, 0);
  }
}

TEST_F(CachingDataSourceTest, cacheOffAndNonCacheablePreserveDelegateIdentity) {
  for (const bool cacheable : {false, true}) {
    auto delegate = std::make_unique<MemorySource>(read_);
    auto* original = delegate.get();
    auto actual = maybeCacheKvikioDataSource(
        std::move(delegate),
        path_,
        cacheable ? nullptr : cache_.get(),
        cacheable);
    EXPECT_EQ(actual.get(), original);
  }
}

TEST_F(CachingDataSourceTest, hostMissHitAndFileIdentity) {
  auto input = source();
  auto first = input->host_read(17, 512);
  auto second = input->host_read(17, 512);
  EXPECT_EQ(read_->reads, 1);
  EXPECT_EQ(std::memcmp(first->data(), second->data(), 512), 0);
  const auto metrics = stats_->stats();
  EXPECT_EQ(metrics.at("cudfKvikioCacheMissBytes").sum, 512);
  EXPECT_EQ(metrics.at("cudfKvikioCacheHitBytes").sum, 512);
  auto anotherFile = maybeCacheKvikioDataSource(
      std::make_unique<MemorySource>(read_),
      "s3://test/another-file",
      cache_.get(),
      true);
  anotherFile->host_read(17, 512);
  EXPECT_EQ(read_->reads, 2);
}

TEST_F(CachingDataSourceTest, failedAndShortReadsAreNotPublished) {
  auto input = source();
  read_->shortRead = true;
  EXPECT_THROW(input->host_read(31, 100), VeloxRuntimeError);
  read_->failRead = true;
  EXPECT_THROW(input->host_read(31, 100), VeloxRuntimeError);
  EXPECT_EQ(input->host_read(31, 100)->size(), 100);
  EXPECT_EQ(read_->reads, 3);
  input->host_read(31, 100);
  EXPECT_EQ(read_->reads, 3);
}

TEST_F(CachingDataSourceTest, nonContiguousCacheHit) {
  StringIdLease file(fileIds(), path_);
  auto pin = cache_->findOrCreate({file.id(), 0}, read_->data.size(), false);
  auto* entry = pin.checkedEntry();
  ASSERT_FALSE(entry->hasContiguousData());
  for (const auto& range : entry->dataRanges(read_->data.size())) {
    std::memset(range.data(), 'p', range.size());
  }
  entry->setExclusiveToShared();
  auto input = source();
  auto bytes = input->host_read(0, read_->data.size());
  EXPECT_EQ(
      std::string(reinterpret_cast<const char*>(bytes->data()), bytes->size()),
      std::string(read_->data.size(), 'p'));
  EXPECT_EQ(read_->reads, 0);
}

TEST_F(CachingDataSourceTest, emptyEofAndOverflowingEnd) {
  auto input = source();
  EXPECT_EQ(input->host_read(0, 0)->size(), 0);
  EXPECT_EQ(input->host_read(input->size(), 1)->size(), 0);
  EXPECT_EQ(
      input->host_read(std::numeric_limits<size_t>::max(), 1, nullptr), 0);
  EXPECT_EQ(read_->reads, 0);
  EXPECT_EQ(
      input->host_read(input->size() - 3, std::numeric_limits<size_t>::max())
          ->size(),
      3);
  EXPECT_EQ(read_->reads, 1);
}

TEST_F(CachingDataSourceTest, longerRangeReusesShortPrefix) {
  auto input = source();
  input->host_read(1, 100);
  EXPECT_EQ(input->host_read(1, 200)->size(), 200);
  EXPECT_EQ(read_->reads, 2);
  input->host_read(1, 50);
  EXPECT_EQ(read_->reads, 2);
  EXPECT_EQ(
      read_->recordedReads(), (ReadState::Requests{{1, 100}, {101, 100}}));
  StringIdLease file(fileIds(), path_);
  auto pin = cache_->findOrCreate({file.id(), 1}, 100, true);
  EXPECT_EQ(pin.checkedEntry()->size(), 100);
}

TEST_F(
    CachingDataSourceTest,
    hostReadsReuseFragmentChainAndClampFinalFragment) {
  for (size_t i = 0; i < read_->data.size(); ++i) {
    read_->data[i] = static_cast<char>(i % 251);
  }
  auto input = source();
  input->host_read(0, 1024);
  input->host_read(1024, 512);
  input->host_read(1536, 1024);
  std::vector<uint8_t> dst(4096);
  EXPECT_EQ(input->host_read(0, dst.size(), dst.data()), dst.size());
  EXPECT_EQ(std::memcmp(dst.data(), read_->data.data(), dst.size()), 0);
  EXPECT_EQ(
      read_->recordedReads(),
      (ReadState::Requests{
          {0, 1024}, {1024, 512}, {1536, 1024}, {2560, 1536}}));
  auto metrics = stats_->stats();
  EXPECT_EQ(metrics.at("cudfKvikioCacheMissBytes").sum, 4096);
  EXPECT_EQ(metrics.at("cudfKvikioCacheHitBytes").sum, 2560);
  EXPECT_EQ(metrics.at("cudfKvikioCacheReusedPrefixes").sum, 3);
  EXPECT_EQ(metrics.at("cudfKvikioCacheReusedPrefixBytes").sum, 2560);
  auto owned = input->host_read_async(0, 1800).get();
  EXPECT_EQ(owned->size(), 1800);
  EXPECT_EQ(std::memcmp(owned->data(), read_->data.data(), 1800), 0);
  EXPECT_EQ(
      input->host_read_async(0, dst.size(), dst.data()).get(), dst.size());
  EXPECT_EQ(std::memcmp(dst.data(), read_->data.data(), dst.size()), 0);
  EXPECT_EQ(read_->reads, 4);
}

TEST_F(CachingDataSourceTest, failedHostSuffixPreservesCachedPrefix) {
  auto input = source();
  input->host_read(0, 1024);
  read_->shortRead = true;
  EXPECT_THROW(input->host_read(0, 4096), VeloxRuntimeError);
  read_->failRead = true;
  EXPECT_THROW(input->host_read(0, 4096), VeloxRuntimeError);
  EXPECT_EQ(input->host_read(0, 4096)->size(), 4096);
  EXPECT_EQ(
      read_->recordedReads(),
      (ReadState::Requests{
          {0, 1024}, {1024, 3072}, {1024, 3072}, {1024, 3072}}));
}

TEST_F(CachingDataSourceTest, uncachedFallbackReadsOnlyMissingSuffix) {
  read_->data.assign(32 << 20, 'b');
  auto control = std::make_shared<AsyncReadControl>();
  auto input = asyncSource(control);
  input->host_read(0, 4096);
  // Hold the prefix so an unsuccessful large cache allocation cannot evict it.
  StringIdLease file(fileIds(), path_);
  auto pin = cache_->findOrCreate({file.id(), 0}, 4096, true);
  auto host = input->host_read(0, read_->data.size());
  EXPECT_EQ(host->size(), read_->data.size());
  EXPECT_EQ(std::memcmp(host->data(), read_->data.data(), host->size()), 0);
  rmm::cuda_stream stream;
  rmm::device_buffer destination(
      read_->data.size(),
      stream,
      cudf::get_current_device_resource_ref());
  auto* dst = static_cast<uint8_t*>(destination.data());
  EXPECT_EQ(
      input->device_read_async(0, read_->data.size(), dst, stream).get(),
      read_->data.size());
  EXPECT_EQ(fromDevice(dst, read_->data.size()), read_->data);
  // Short uncached reads return the prefix plus the actual suffix length.
  read_->shortRead = true;
  EXPECT_EQ(
      input->device_read(0, read_->data.size(), dst, stream),
      read_->data.size() - 1);
  EXPECT_EQ(
      read_->recordedReads(),
      (ReadState::Requests{
          {0, 4096},
          {4096, read_->data.size() - 4096},
          {4096, read_->data.size() - 4096},
          {4096, read_->data.size() - 4096}}));
  EXPECT_EQ(control->submitted, 0);
}

TEST_F(CachingDataSourceTest, cacheCapacityFailureFallsBackWithoutPublishing) {
  read_->data.assign(32 << 20, 'b');
  auto input = source();
  auto result = input->host_read(0, read_->data.size());
  EXPECT_EQ(result->size(), read_->data.size());
  EXPECT_EQ(result->data()[result->size() - 1], 'b');
  EXPECT_EQ(read_->reads, 1);
  EXPECT_EQ(
      stats_->stats().at("cudfKvikioCacheBypassBytes").sum, result->size());
}

TEST_F(CachingDataSourceTest, concurrentReadersShareOneFill) {
  auto input = source();
  std::promise<void> start;
  auto started = start.get_future().share();
  std::vector<std::future<void>> readers;
  for (int i = 0; i < 8; ++i) {
    readers.push_back(std::async(std::launch::async, [&input, started] {
      started.wait();
      auto result = input->host_read(0, 4096);
      EXPECT_EQ(result->size(), 4096);
      EXPECT_EQ(result->data()[4095], 'x');
    }));
  }
  start.set_value();
  for (auto& reader : readers) {
    reader.get();
  }
  EXPECT_EQ(read_->reads, 1);
}

TEST_F(CachingDataSourceTest, hostFutureRetainsDelegate) {
  auto input = source();
  auto future = input->host_read_async(0, 100);
  input.reset();
  EXPECT_FALSE(read_->destroyed);
  EXPECT_EQ(future.get()->size(), 100);
  EXPECT_TRUE(read_->destroyed);
}

TEST_F(CachingDataSourceTest, deviceReadServesSecondReadFromCache) {
  auto input = source();
  rmm::cuda_stream stream;
  rmm::device_buffer destination(
      1024, stream, cudf::get_current_device_resource_ref());
  auto* dst = static_cast<uint8_t*>(destination.data());
  EXPECT_EQ(input->device_read_async(0, 1024, dst, stream).get(), 1024);
  EXPECT_EQ(fromDevice(dst, 1024), read_->data.substr(0, 1024));
  EXPECT_EQ(input->device_read_async(0, 1024, dst, stream).get(), 1024);
  EXPECT_EQ(read_->reads, 1);
  EXPECT_EQ(fromDevice(dst, 1024), read_->data.substr(0, 1024));
}

TEST_F(CachingDataSourceTest, owningDeviceReadUsesCache) {
  auto input = source();
  rmm::cuda_stream stream;
  auto first = input->device_read(9, 200, stream);
  auto second = input->device_read(9, 200, stream);
  EXPECT_EQ(read_->reads, 1);
  EXPECT_EQ(
      fromDevice(first->data(), first->size()), read_->data.substr(9, 200));
  EXPECT_EQ(
      fromDevice(second->data(), second->size()), read_->data.substr(9, 200));
}

TEST_F(CachingDataSourceTest, synchronousReadsUseCacheAndClampRanges) {
  auto input = source();
  rmm::cuda_stream stream;
  rmm::device_buffer destination(
      200, stream, cudf::get_current_device_resource_ref());
  auto* dst = static_cast<uint8_t*>(destination.data());
  // Exercise a miss and both synchronous cache-hit overloads.
  EXPECT_EQ(input->device_read(9, 200, dst, stream), 200);
  EXPECT_EQ(input->device_read(9, 200, dst, stream), 200);
  auto owned = input->device_read(9, 200, stream);
  EXPECT_EQ(read_->reads, 1);
  EXPECT_EQ(fromDevice(dst, 200), read_->data.substr(9, 200));
  EXPECT_EQ(
      fromDevice(owned->data(), owned->size()), read_->data.substr(9, 200));

  EXPECT_EQ(input->device_read(0, 0, nullptr, stream), 0);
  EXPECT_EQ(input->device_read(input->size(), 1, nullptr, stream), 0);
  EXPECT_EQ(
      input->device_read(
          std::numeric_limits<size_t>::max(), 1, nullptr, stream),
      0);
  EXPECT_EQ(
      input->device_read(
          input->size() - 3,
          std::numeric_limits<size_t>::max(),
          dst,
          stream),
      3);
  EXPECT_EQ(fromDevice(dst, 3), read_->data.substr(input->size() - 3));
  EXPECT_THROW(
      input->device_read(0, 1, nullptr, stream), VeloxRuntimeError);
}

TEST_F(CachingDataSourceTest, synchronousReadsFromSingleThreadCaller) {
  for (const bool owning : {false, true}) {
    SCOPED_TRACE(owning);
    rmm::cuda_stream stream;
    rmm::device_buffer destination(
        100, stream, cudf::get_current_device_resource_ref());
    auto* dst = static_cast<uint8_t*>(destination.data());
    folly::CPUThreadPoolExecutor pool(1);
    auto input = maybeCacheKvikioDataSource(
        std::make_unique<MemorySource>(read_),
        path_,
        cache_.get(),
        true,
        stats_);
    // Exercise each overload on a cache hit from a single-threaded caller.
    ASSERT_EQ(input->host_read(0, 100)->size(), 100);
    std::unique_ptr<cudf::io::datasource::buffer> owned;
    std::promise<size_t> completed;
    auto result = completed.get_future();
    pool.add([&] {
      try {
        if (owning) {
          owned = input->device_read(0, 100, stream);
          completed.set_value(owned->size());
        } else {
          completed.set_value(input->device_read(0, 100, dst, stream));
        }
      } catch (...) {
        completed.set_exception(std::current_exception());
      }
    });
    const auto initial = result.wait_for(5s);
    EXPECT_EQ(initial, std::future_status::ready)
        << "Synchronous read did not complete from the caller executor";
    EXPECT_EQ(result.get(), 100);
    EXPECT_EQ(
        fromDevice(owning ? owned->data() : dst, 100), std::string(100, 'x'));
    pool.join();
  }
}

TEST_F(CachingDataSourceTest, synchronousReadWaitsForH2D) {
  auto input = source();
  rmm::cuda_stream stream;
  rmm::device_buffer destination(
      100, stream, cudf::get_current_device_resource_ref());
  stream.synchronize();
  auto* dst = static_cast<uint8_t*>(destination.data());
  StreamGate gate;
  CUDF_CUDA_TRY(cudaLaunchHostFunc(stream.value(), waitForStreamGate, &gate));
  gate.entered.get_future().wait();
  auto waiter = std::async(std::launch::async, [&] {
    return input->device_read(10, 100, dst, stream);
  });
  EXPECT_EQ(waiter.wait_for(50ms), std::future_status::timeout);
  gate.release.set_value();
  EXPECT_EQ(waiter.get(), 100);
  EXPECT_EQ(fromDevice(dst, 100), read_->data.substr(10, 100));
}

TEST_F(CachingDataSourceTest, deviceFutureRetainsDelegate) {
  std::promise<void> release;
  read_->gate = release.get_future().share();
  auto input = source();
  rmm::cuda_stream stream;
  rmm::device_buffer destination(
      100, stream, cudf::get_current_device_resource_ref());
  auto* dst = static_cast<uint8_t*>(destination.data());
  auto future = input->device_read_async(10, 100, dst, stream);
  input.reset();
  EXPECT_FALSE(read_->destroyed);
  release.set_value();
  EXPECT_EQ(future.get(), 100);
  EXPECT_EQ(fromDevice(dst, 100), read_->data.substr(10, 100));
}

TEST_F(CachingDataSourceTest, usesTheDestinationStreamsDevice) {
  int count = 0;
  CUDF_CUDA_TRY(cudaGetDeviceCount(&count));
  if (count < 2) {
    GTEST_SKIP() << "Requires two CUDA devices";
  }
  auto input = source();
  for (int device : {0, 1, 0}) {
    const rmm::cuda_set_device_raii scope{rmm::cuda_device_id{device}};
    rmm::cuda_stream stream;
    rmm::device_buffer destination(
        100, stream, cudf::get_current_device_resource_ref());
    auto* dst = static_cast<uint8_t*>(destination.data());
    EXPECT_EQ(input->device_read_async(0, 100, dst, stream).get(), 100);
    EXPECT_EQ(fromDevice(dst, 100), std::string(100, 'x'));
  }
  EXPECT_EQ(read_->reads, 1);
}

TEST_F(CachingDataSourceTest, completionAndDiscardWaitForH2D) {
  for (bool discard : {false, true}) {
    auto input = source();
    rmm::cuda_stream stream;
    rmm::device_buffer destination(
        100, stream, cudf::get_current_device_resource_ref());
    stream.synchronize();
    auto* dst = static_cast<uint8_t*>(destination.data());
    StreamGate gate;
    CUDF_CUDA_TRY(cudaLaunchHostFunc(stream.value(), waitForStreamGate, &gate));
    gate.entered.get_future().wait();
    // Use distinct ranges so both passes exercise asynchronous cache fills.
    auto future =
        input->device_read_async(discard ? 101 : 1, 100, dst, stream);
    auto waiter = std::async(
        std::launch::async, [f = std::move(future), discard]() mutable {
          if (discard) {
            f = {};
          } else {
            EXPECT_EQ(f.get(), 100);
          }
        });
    EXPECT_EQ(waiter.wait_for(50ms), std::future_status::timeout);
    gate.release.set_value();
    waiter.get();
    EXPECT_EQ(fromDevice(dst, 100), std::string(100, 'x'));
  }
}

TEST_F(CachingDataSourceTest, decompressedChunkHostReads) {
  const auto file = makeTwoChunkFile();
  read_->data = file.bytes;
  auto input = sourceAt("hostReads");
  EXPECT_EQ(input->size(), file.bytes.size());
  const auto base = installBothChunks(input, file);
  const auto firstSize = file.firstDecompressed.size();
  const auto secondSize = file.secondDecompressed.size();
  const auto expected = file.firstDecompressed + file.secondDecompressed;

  // Each chunk was fetched once, compressed and whole.
  EXPECT_EQ(
      read_->recordedReads(),
      (ReadState::Requests{
          {file.first.offset, file.first.size},
          {file.second.offset, file.second.size}}));
  EXPECT_GE(base, file.bytes.size());
  EXPECT_EQ(base % 4'096, 0);
  EXPECT_EQ(input->size(), base + expected.size());

  // Both chunks in one read, then a read that starts inside the first chunk
  // and ends inside the second, then one that the end of the ranges cuts.
  EXPECT_EQ(toString(*input->host_read(base, expected.size())), expected);
  EXPECT_EQ(
      toString(*input->host_read(base + 7, firstSize)),
      expected.substr(7, firstSize));
  EXPECT_EQ(
      toString(*input->host_read(base + expected.size() - 3, 100)),
      expected.substr(expected.size() - 3));
  EXPECT_EQ(read_->reads, 2);
  // The offsets between the end of the file and the first range hold
  // nothing, as every offset above the file does without ranges.
  ASSERT_LT(file.bytes.size(), base);
  EXPECT_EQ(input->host_read(file.bytes.size(), 10)->size(), 0);
  EXPECT_EQ(input->host_read(base - 1, 10)->size(), 0);
  EXPECT_EQ(input->host_read(base + expected.size(), 10)->size(), 0);
  EXPECT_EQ(read_->reads, 2);

  EXPECT_EQ(stat("cudfKvikioDecompressedChunks"), 2);
  EXPECT_EQ(
      stat("cudfKvikioDecompressedInputBytes"),
      file.first.size + file.second.size);
  EXPECT_EQ(stat("cudfKvikioDecompressedOutputBytes"), expected.size());
  EXPECT_EQ(stat("cudfKvikioDecompressedReads"), 3);
  EXPECT_EQ(
      stat("cudfKvikioDecompressedHitBytes"), expected.size() + firstSize + 3);
  EXPECT_EQ(stat("cudfKvikioDecompressedRefusedChunks"), 0);
  EXPECT_EQ(
      stat("cudfKvikioCacheMissBytes"), file.first.size + file.second.size);
  EXPECT_GT(stat("cudfKvikioDecompressedTranscodeNanos"), 0);

  // The pages of a chunk found in the cache are the pages of the fill.
  auto other = sourceAt("hostReads");
  const auto again = caching(other)->prepareDecompressedChunk(file.first);
  EXPECT_EQ(again.refusal, Refusal::kNone);
  EXPECT_EQ(again.size, firstSize);
  EXPECT_EQ(again.pages.size(), 3);
  EXPECT_TRUE(again.hasDictionary());
  EXPECT_EQ(read_->reads, 2);
  EXPECT_EQ(stat("cudfKvikioDecompressedChunks"), 2);
}

TEST_F(CachingDataSourceTest, decompressedAndCompressedBytesStayApart) {
  const auto file = makeTwoChunkFile();
  read_->data = file.bytes;
  const auto compressed = file.bytes.substr(file.first.offset, file.first.size);

  // The compressed bytes enter the cache first, under the file's own key.
  auto input = sourceAt("apart");
  EXPECT_EQ(
      toString(*input->host_read(file.first.offset, file.first.size)),
      compressed);
  EXPECT_EQ(read_->reads, 1);

  // The decompressed chunk is made from storage, not from that entry, and
  // lands under another key.
  const auto base = installBothChunks(input, file);
  EXPECT_EQ(read_->reads, 3);
  EXPECT_EQ(
      toString(*input->host_read(base, file.firstDecompressed.size())),
      file.firstDecompressed);

  // A reader without decompressed ranges keeps getting the compressed bytes
  // of the same offsets, from the cache, and its size is the file's.
  auto plain = sourceAt("apart");
  EXPECT_EQ(plain->size(), file.bytes.size());
  EXPECT_EQ(
      toString(*plain->host_read(file.first.offset, file.first.size)),
      compressed);
  EXPECT_EQ(plain->host_read(base, 10)->size(), 0);
  EXPECT_EQ(read_->reads, 3);
}

TEST_F(
    CachingDataSourceTest,
    refusedDecompressedChunksAreCountedAndRemembered) {
  const std::vector<test::TestPage> pages{
      {.type = test::kDataPage,
       .body = patternedBody(500, 'a'),
       .numValues = 5},
      {.type = test::kDataPageV2,
       .body = patternedBody(500, 'b'),
       .numValues = 5},
  };
  const auto chunk = test::makeChunk(test::Codec::kZstd, pages);
  read_->data = "PAR1" + chunk;
  CachingDataSource::ColumnChunk description;
  description.offset = 4;
  description.size = chunk.size();
  description.codec = test::Codec::kZstd;
  description.numValues = 10;
  description.dataPageOffset = 4;

  auto input = sourceAt("refused");
  auto* source = caching(input);
  EXPECT_EQ(
      source->prepareDecompressedChunk(description).refusal,
      Refusal::kDataPageV2);
  EXPECT_EQ(read_->reads, 1);
  // The second question is answered without the chunk's bytes, also for
  // another reader of the file.
  auto other = sourceAt("refused");
  EXPECT_EQ(
      caching(other)->prepareDecompressedChunk(description).refusal,
      Refusal::kDataPageV2);
  EXPECT_EQ(read_->reads, 1);
  EXPECT_EQ(stat("cudfKvikioDecompressedRefusedChunks"), 2);
  EXPECT_EQ(stat("cudfKvikioDecompressedRefusedDataPageV2"), 2);

  // Refusals the footer decides need no bytes at all.
  auto uncompressed = description;
  uncompressed.codec = test::Codec::kUncompressed;
  EXPECT_EQ(
      source->prepareDecompressedChunk(uncompressed).refusal,
      Refusal::kUncompressed);
  auto brotli = description;
  brotli.codec = test::Codec::kBrotli;
  EXPECT_EQ(
      source->prepareDecompressedChunk(brotli).refusal,
      Refusal::kUnsupportedCodec);
  auto known = description;
  known.offset = 5;
  known.knownRefusal = Refusal::kIndexPage;
  EXPECT_EQ(
      source->prepareDecompressedChunk(known).refusal, Refusal::kIndexPage);
  auto beyond = description;
  beyond.size = read_->data.size();
  EXPECT_EQ(
      source->prepareDecompressedChunk(beyond).refusal,
      Refusal::kMetadataMismatch);
  EXPECT_EQ(read_->reads, 1);
  EXPECT_EQ(stat("cudfKvikioDecompressedRefusedChunks"), 6);
  EXPECT_EQ(stat("cudfKvikioDecompressedRefusedUncompressed"), 1);
  EXPECT_EQ(stat("cudfKvikioDecompressedRefusedUnsupportedCodec"), 1);
  EXPECT_EQ(stat("cudfKvikioDecompressedRefusedIndexPage"), 1);
  EXPECT_EQ(stat("cudfKvikioDecompressedRefusedMetadataMismatch"), 1);

  // Nothing was cached and the source reads as before.
  EXPECT_EQ(stat("cudfKvikioDecompressedChunks"), 0);
  EXPECT_EQ(cache_->refreshStats().numEntries, 0);
  EXPECT_EQ(input->size(), read_->data.size());
}

TEST_F(
    CachingDataSourceTest,
    refusedDecompressedChunkIsFetchedOnceByConcurrentPrepares) {
  const std::vector<test::TestPage> pages{
      {.type = test::kDataPage,
       .body = patternedBody(500, 'a'),
       .numValues = 5},
      {.type = test::kDataPageV2,
       .body = patternedBody(500, 'b'),
       .numValues = 5},
  };
  const auto chunk = test::makeChunk(test::Codec::kZstd, pages);
  read_->data = "PAR1" + chunk;
  CachingDataSource::ColumnChunk description;
  description.offset = 4;
  description.size = chunk.size();
  description.codec = test::Codec::kZstd;
  description.numValues = 10;
  description.dataPageOffset = 4;

  // Eight splits of the file are prepared at once. The first one fetches the
  // chunk and refuses it; the others wait for it and take its answer.
  constexpr int kReaders = 8;
  std::vector<std::unique_ptr<cudf::io::datasource>> inputs;
  for (int i = 0; i < kReaders; ++i) {
    inputs.push_back(sourceAt("refusedConcurrent"));
  }
  std::promise<void> release;
  read_->gate = release.get_future().share();
  std::vector<std::future<ParquetChunkTranscoder::Layout>> layouts;
  // Declared after the futures, so that a failed assertion opens the gate
  // before the futures wait for their threads.
  bool released{false};
  const auto releaseOnce = [&] {
    if (!std::exchange(released, true)) {
      release.set_value();
    }
  };
  auto releaseAtExit = folly::makeGuard(releaseOnce);
  for (int i = 0; i < kReaders; ++i) {
    layouts.push_back(std::async(std::launch::async, [&, i] {
      return caching(inputs[i])->prepareDecompressedChunk(description);
    }));
  }
  ASSERT_TRUE(waitUntil([&] { return read_->reads.load() >= 1; }));
  std::this_thread::sleep_for(50ms);
  releaseOnce();
  for (auto& layout : layouts) {
    EXPECT_EQ(layout.get().refusal, Refusal::kDataPageV2);
  }
  EXPECT_EQ(read_->reads, 1);
  EXPECT_EQ(stat("cudfKvikioDecompressedRefusedChunks"), kReaders);
  EXPECT_EQ(stat("cudfKvikioDecompressedRefusedDataPageV2"), kReaders);
  EXPECT_EQ(cache_->refreshStats().numEntries, 0);
}

// The modification time a split carries is part of the key of the
// decompressed chunks, as it is of the key of the parsed footers: a file
// replaced under its path with the same size does not find the chunks of its
// predecessor.
TEST_F(CachingDataSourceTest, decompressedChunksAreKeyedByModificationTime) {
  const auto file = makeTwoChunkFile();
  read_->data = file.bytes;
  const auto prepare = [&](std::optional<int64_t> modificationTime) {
    auto input = sourceAt("modified", modificationTime);
    return caching(input)->prepareDecompressedChunk(file.first).refusal;
  };
  EXPECT_EQ(prepare(1'000), Refusal::kNone);
  EXPECT_EQ(read_->reads, 1);
  EXPECT_EQ(prepare(1'000), Refusal::kNone);
  EXPECT_EQ(read_->reads, 1);
  EXPECT_EQ(prepare(2'000), Refusal::kNone);
  EXPECT_EQ(read_->reads, 2);
  EXPECT_EQ(prepare(std::nullopt), Refusal::kNone);
  EXPECT_EQ(read_->reads, 3);
  EXPECT_EQ(prepare(1'000), Refusal::kNone);
  EXPECT_EQ(prepare(2'000), Refusal::kNone);
  EXPECT_EQ(prepare(std::nullopt), Refusal::kNone);
  EXPECT_EQ(read_->reads, 3);
  EXPECT_EQ(stat("cudfKvikioDecompressedChunks"), 3);
}

TEST_F(CachingDataSourceTest, decompressedChunkFooterMismatchIsRefused) {
  const auto file = makeTwoChunkFile();
  read_->data = file.bytes;
  const auto refusal = [&](const std::string& name,
                           const CachingDataSource::ColumnChunk& chunk) {
    auto input = sourceAt(name);
    return caching(input)->prepareDecompressedChunk(chunk).refusal;
  };
  EXPECT_EQ(refusal("agrees", file.first), Refusal::kNone);
  {
    // The data pages do not start where the dictionary page ends.
    auto chunk = file.first;
    ++chunk.dataPageOffset;
    EXPECT_EQ(refusal("dataPageOffset", chunk), Refusal::kMetadataMismatch);
  }
  {
    // A dictionary page offset for a chunk without a dictionary page.
    auto chunk = file.second;
    chunk.dictionaryPageOffset = static_cast<int64_t>(chunk.offset);
    EXPECT_EQ(refusal("noDictionary", chunk), Refusal::kMetadataMismatch);
  }
  {
    // An offset index with a page too few.
    auto chunk = file.first;
    chunk.pageLocations->pop_back();
    EXPECT_EQ(refusal("fewerPages", chunk), Refusal::kMetadataMismatch);
  }
  {
    // An offset index that puts a page elsewhere.
    auto chunk = file.first;
    chunk.pageLocations->back().first += 1;
    EXPECT_EQ(refusal("movedPage", chunk), Refusal::kMetadataMismatch);
  }
  {
    // Another number of values than the pages hold.
    auto chunk = file.first;
    ++chunk.numValues;
    EXPECT_EQ(refusal("numValues", chunk), Refusal::kValueCountMismatch);
  }
  {
    // A footer without an offset index is taken as it is.
    auto chunk = file.first;
    chunk.pageLocations.reset();
    EXPECT_EQ(refusal("noOffsetIndex", chunk), Refusal::kNone);
  }
  {
    // A chunk that is cached already is checked against the footer of the
    // reader that asks for it: by the number of data pages, and by whether
    // the footer expects a dictionary page.
    auto chunk = file.first;
    chunk.pageLocations->pop_back();
    EXPECT_EQ(refusal("agrees", chunk), Refusal::kMetadataMismatch);
    EXPECT_EQ(refusal("agrees", file.first), Refusal::kNone);
    EXPECT_EQ(refusal("second", file.second), Refusal::kNone);
    chunk = file.second;
    chunk.dictionaryPageOffset = static_cast<int64_t>(chunk.offset);
    EXPECT_EQ(refusal("second", chunk), Refusal::kMetadataMismatch);
  }
  EXPECT_EQ(stat("cudfKvikioDecompressedRefusedMetadataMismatch"), 6);
  EXPECT_EQ(stat("cudfKvikioDecompressedRefusedValueCountMismatch"), 1);
  EXPECT_EQ(stat("cudfKvikioDecompressedChunks"), 3);
}

TEST_F(CachingDataSourceTest, decompressedChunkLostFromCacheIsMadeAgain) {
  const auto file = makeTwoChunkFile();
  read_->data = file.bytes;
  auto input = sourceAt("lost");
  const auto base = installBothChunks(input, file);
  EXPECT_EQ(read_->reads, 2);

  // The cache drops the chunks between the prepare step and the read.
  cache_->clear();
  EXPECT_EQ(cache_->refreshStats().numEntries, 0);
  const auto expected = file.firstDecompressed + file.secondDecompressed;
  EXPECT_EQ(toString(*input->host_read(base, expected.size())), expected);
  EXPECT_EQ(read_->reads, 4);
  EXPECT_EQ(stat("cudfKvikioDecompressedChunks"), 4);
  // And they are cached again.
  EXPECT_EQ(toString(*input->host_read(base, expected.size())), expected);
  EXPECT_EQ(read_->reads, 4);
}

// A fetch that fails or comes back short, a body that does not decompress:
// nothing is left in the cache, and the chunk can be prepared and read
// afterwards.
TEST_F(CachingDataSourceTest, failedDecompressedFillsLeaveNothingBehind) {
  const auto file = makeTwoChunkFile();
  read_->data = file.bytes;
  auto input = sourceAt("failedFill");
  auto* source = caching(input);

  read_->failRead = true;
  VELOX_ASSERT_THROW(
      source->prepareDecompressedChunk(file.first), "Injected remote failure");
  EXPECT_EQ(cache_->refreshStats().numEntries, 0);
  read_->shortRead = true;
  VELOX_ASSERT_THROW(
      source->prepareDecompressedChunk(file.first),
      "Short KvikIO read of a compressed column chunk");
  EXPECT_EQ(cache_->refreshStats().numEntries, 0);
  // Neither failure is remembered as a refusal.
  EXPECT_EQ(stat("cudfKvikioDecompressedRefusedChunks"), 0);

  const auto base = installBothChunks(input, file);
  const auto firstSize = file.firstDecompressed.size();
  EXPECT_EQ(
      toString(*input->host_read(base, firstSize)), file.firstDecompressed);

  // The cache loses the chunk and the fetch that would make it again fails:
  // the read fails, and the next one works.
  cache_->clear();
  read_->failRead = true;
  VELOX_ASSERT_THROW(
      input->host_read(base, firstSize), "Injected remote failure");
  EXPECT_EQ(cache_->refreshStats().numEntries, 0);
  rmm::cuda_stream stream;
  rmm::device_buffer destination(
      firstSize, stream, cudf::get_current_device_resource_ref());
  auto* dst = static_cast<uint8_t*>(destination.data());
  read_->failRead = true;
  VELOX_ASSERT_THROW(
      input->device_read_async(base, firstSize, dst, stream).get(),
      "Injected remote failure");
  EXPECT_EQ(cache_->refreshStats().numEntries, 0);
  EXPECT_EQ(
      input->device_read_async(base, firstSize, dst, stream).get(), firstSize);
  EXPECT_EQ(fromDevice(dst, firstSize), file.firstDecompressed);

  {
    // A chunk whose bytes arrive damaged (the zstd frame of its last page
    // lost its magic number) is refused, and stays refused for the life of
    // the process: it is read compressed from then on.
    const auto layout = ParquetChunkTranscoder::plan(
        reinterpret_cast<const uint8_t*>(file.bytes.data()) + file.first.offset,
        file.first.size,
        file.first.codec,
        file.first.numValues);
    ASSERT_EQ(layout.refusal, Refusal::kNone);
    const auto& lastPage = layout.pages.back();
    const auto lastBody =
        file.first.offset + lastPage.sourceOffset + lastPage.sourceHeaderSize;
    auto damaged = file.bytes;
    damaged[lastBody] ^= 0x55;
    read_->data = damaged;
    const auto numEntries = cache_->refreshStats().numEntries;
    auto other = sourceAt("damagedFill");
    EXPECT_EQ(
        caching(other)->prepareDecompressedChunk(file.first).refusal,
        Refusal::kDecoderError);
    EXPECT_EQ(cache_->refreshStats().numEntries, numEntries);
    const auto numReads = read_->reads.load();
    read_->data = file.bytes;
    auto again = sourceAt("damagedFill");
    EXPECT_EQ(
        caching(again)->prepareDecompressedChunk(file.first).refusal,
        Refusal::kDecoderError);
    EXPECT_EQ(read_->reads, numReads);
    EXPECT_EQ(stat("cudfKvikioDecompressedRefusedDecoderError"), 2);
  }
}

// Readers of both chunks while another thread keeps emptying the cache: a
// chunk the cache lost between the prepare step and the read is made again,
// and every read returns the bytes of the chunks.
TEST_F(CachingDataSourceTest, decompressedReadsSurviveEviction) {
  const auto file = makeTwoChunkFile();
  read_->data = file.bytes;
  const auto expected = file.firstDecompressed + file.secondDecompressed;
  std::atomic<bool> stop{false};
  std::atomic<int> numWrong{0};
  std::atomic<int> numFailed{0};
  std::thread clearer([&] {
    while (!stop) {
      cache_->clear();
      std::this_thread::sleep_for(200us);
    }
  });
  constexpr int kReaders = 6;
  constexpr int kRounds = 60;
  std::vector<std::thread> readers;
  for (int reader = 0; reader < kReaders; ++reader) {
    readers.emplace_back([&] {
      try {
        for (int round = 0; round < kRounds; ++round) {
          auto input = sourceAt("eviction");
          auto* source = caching(input);
          const auto first = source->prepareDecompressedChunk(file.first);
          const auto second = source->prepareDecompressedChunk(file.second);
          if (!first.ok() || !second.ok()) {
            ++numFailed;
            continue;
          }
          const auto base = source->decompressedBaseOffset();
          source->setDecompressedRanges(
              {{.offset = base, .size = first.size, .chunk = file.first},
               {.offset = base + first.size,
                .size = second.size,
                .chunk = file.second}});
          if (toString(*input->host_read(base, expected.size())) != expected) {
            ++numWrong;
          }
          if (toString(*input->host_read(base + 9, 4'000)) !=
              expected.substr(9, 4'000)) {
            ++numWrong;
          }
        }
      } catch (const std::exception&) {
        ++numFailed;
      }
    });
  }
  for (auto& reader : readers) {
    reader.join();
  }
  stop = true;
  clearer.join();
  EXPECT_EQ(numWrong, 0);
  EXPECT_EQ(numFailed, 0);
  EXPECT_EQ(stat("cudfKvikioDecompressedReads"), 2 * kReaders * kRounds);
}

TEST_F(CachingDataSourceTest, concurrentDecompressedPreparesShareOneFill) {
  const auto file = makeTwoChunkFile();
  read_->data = file.bytes;
  std::promise<void> release;
  read_->gate = release.get_future().share();

  // Eight splits of the file are prepared at once, each with its own source.
  constexpr int kReaders = 8;
  std::vector<std::unique_ptr<cudf::io::datasource>> inputs;
  for (int i = 0; i < kReaders; ++i) {
    inputs.push_back(sourceAt("concurrent"));
  }
  std::vector<std::future<ParquetChunkTranscoder::Layout>> layouts;
  // Declared after the futures, so that a failed assertion opens the gate
  // before the futures wait for their threads.
  bool released{false};
  const auto releaseOnce = [&] {
    if (!std::exchange(released, true)) {
      release.set_value();
    }
  };
  auto releaseAtExit = folly::makeGuard(releaseOnce);
  for (int i = 0; i < kReaders; ++i) {
    layouts.push_back(std::async(std::launch::async, [&, i] {
      return caching(inputs[i])->prepareDecompressedChunk(file.first);
    }));
  }
  // One of them fetches the chunk. The others wait for its fill.
  ASSERT_TRUE(waitUntil([&] { return read_->reads.load() >= 1; }));
  std::this_thread::sleep_for(50ms);
  EXPECT_EQ(read_->reads, 1);
  releaseOnce();
  for (auto& layout : layouts) {
    const auto result = layout.get();
    EXPECT_EQ(result.refusal, Refusal::kNone);
    EXPECT_EQ(result.size, file.firstDecompressed.size());
  }
  EXPECT_EQ(read_->reads, 1);
  EXPECT_EQ(stat("cudfKvikioDecompressedChunks"), 1);
}

// The fill of one chunk does not hold up the fill of another: while the
// fetch of the first chunk hangs, the second chunk is fetched, decompressed
// and cached.
TEST_F(
    CachingDataSourceTest,
    decompressedFillsOfDifferentChunksAreIndependent) {
  const auto file = makeTwoChunkFile();
  read_->data = file.bytes;
  std::promise<void> release;
  read_->gateOffset = file.first.offset;
  read_->gate = release.get_future().share();
  auto slow = sourceAt("independent");
  auto fast = sourceAt("independent");
  std::future<ParquetChunkTranscoder::Layout> first;
  std::future<ParquetChunkTranscoder::Layout> second;
  // Declared after the futures, so that a failed assertion opens the gate
  // before the futures wait for their threads.
  bool released{false};
  const auto releaseOnce = [&] {
    if (!std::exchange(released, true)) {
      release.set_value();
    }
  };
  auto releaseAtExit = folly::makeGuard(releaseOnce);
  first = std::async(std::launch::async, [&] {
    return caching(slow)->prepareDecompressedChunk(file.first);
  });
  ASSERT_TRUE(waitUntil([&] { return read_->reads.load() >= 1; }));
  second = std::async(std::launch::async, [&] {
    return caching(fast)->prepareDecompressedChunk(file.second);
  });
  EXPECT_EQ(second.wait_for(5s), std::future_status::ready)
      << "The fill of the second chunk waits for the first";
  EXPECT_EQ(first.wait_for(0s), std::future_status::timeout);
  releaseOnce();
  EXPECT_EQ(second.get().refusal, Refusal::kNone);
  EXPECT_EQ(first.get().refusal, Refusal::kNone);
  EXPECT_EQ(read_->reads, 2);
  EXPECT_EQ(stat("cudfKvikioDecompressedChunks"), 2);
}

// prepareDecompressedChunks(): the chunks of a split that are not cached yet
// and touch in the file come with one storage read, in whatever order the
// split lists them, and every chunk is cached as the single-chunk call
// caches it.
TEST_F(
    CachingDataSourceTest,
    decompressedGroupFetchesTouchingChunksWithOneRead) {
  const auto file = makeFourChunkFile();
  read_->data = file.bytes;
  // Tasks of a few pages each, so that the chunk of twelve pages is written
  // by several of them.
  auto limits = CachingDataSource::decompressedFillLimits();
  limits.taskBytes = 12'000;
  CachingDataSource::setDecompressedFillLimitsForTesting(limits);

  // The order of a projection that differs from the order of the file.
  const std::vector<CachingDataSource::ColumnChunk> chunks{
      file.chunks[2], file.chunks[0], file.chunks[3], file.chunks[1]};
  const auto expected = file.decompressed[2] + file.decompressed[0] +
      file.decompressed[3] + file.decompressed[1];
  auto input = sourceAt("groupOneRead");
  const auto layouts = caching(input)->prepareDecompressedChunks(chunks);
  ASSERT_EQ(layouts.size(), 4);
  EXPECT_EQ(
      read_->recordedReads(),
      (ReadState::Requests{{file.chunks[0].offset, file.compressedBytes()}}));
  EXPECT_EQ(stat("cudfKvikioDecompressedStorageReads"), 1);
  EXPECT_EQ(stat("cudfKvikioDecompressedJoinedChunks"), 4);
  EXPECT_EQ(stat("cudfKvikioDecompressedChunks"), 4);
  EXPECT_EQ(stat("cudfKvikioDecompressedInputBytes"), file.compressedBytes());
  EXPECT_EQ(stat("cudfKvikioDecompressedOutputBytes"), expected.size());
  EXPECT_EQ(stat("cudfKvikioCacheMissBytes"), file.compressedBytes());
  EXPECT_EQ(stat("cudfKvikioDecompressedRefusedChunks"), 0);
  // One fetch time per call, one set of fill times per chunk; the time in
  // the cache allocation and in the decoder are parts of the fill time.
  EXPECT_EQ(statCount("cudfKvikioDecompressedFetchNanos"), 1);
  EXPECT_EQ(statCount("cudfKvikioDecompressedTranscodeNanos"), 4);
  EXPECT_EQ(statCount("cudfKvikioDecompressedAllocNanos"), 4);
  EXPECT_EQ(statCount("cudfKvikioDecompressedDecodeNanos"), 4);
  EXPECT_GT(stat("cudfKvikioDecompressedDecodeNanos"), 0);
  EXPECT_LE(
      stat("cudfKvikioDecompressedAllocNanos") +
          stat("cudfKvikioDecompressedDecodeNanos"),
      stat("cudfKvikioDecompressedTranscodeNanos"));
  EXPECT_EQ(statCount("cudfKvikioDecompressedPrepareNanos"), 1);
  EXPECT_EQ(cache_->refreshStats().numEntries, 4);
  EXPECT_EQ(cache_->refreshStats().numExclusive, 0);
  // The pages of a chunk go to one task until the task holds taskBytes of
  // rewritten bytes; the pages that are left at the end of the chunk make a
  // task as well. The chunk of twelve pages is cut into several.
  int64_t numPageTasks{0};
  for (const auto& layout : layouts) {
    uint64_t numTaskBytes{0};
    for (size_t page = 0; page < layout.pages.size(); ++page) {
      numTaskBytes += layout.pages[page].size();
      if (numTaskBytes >= limits.taskBytes || page + 1 == layout.pages.size()) {
        ++numPageTasks;
        numTaskBytes = 0;
      }
    }
  }
  EXPECT_GE(numPageTasks, 6);
  EXPECT_EQ(stat("cudfKvikioDecompressedPageTasks"), numPageTasks);
  EXPECT_EQ(statCount("cudfKvikioDecompressedPageTasks"), 4);

  // The bytes the ranges serve are the decompressed chunks.
  EXPECT_EQ(installAndRead(input, chunks, layouts), expected);
  EXPECT_EQ(read_->reads, 1);

  // The single-chunk call makes the same pages and the same bytes from the
  // same file under another name.
  auto single = sourceAt("groupOneReadSingle");
  std::vector<ParquetChunkTranscoder::Layout> singleLayouts;
  for (const auto& chunk : chunks) {
    singleLayouts.push_back(caching(single)->prepareDecompressedChunk(chunk));
  }
  for (size_t i = 0; i < chunks.size(); ++i) {
    SCOPED_TRACE(i);
    expectSameLayout(layouts[i], singleLayouts[i]);
  }
  EXPECT_EQ(installAndRead(single, chunks, singleLayouts), expected);
  EXPECT_EQ(read_->reads, 5);

  // A warm call is a cache lookup per chunk: no storage read, no fill, none
  // of the times of a fill, and the pages of the fill.
  const auto numPrepares = statCount("cudfKvikioDecompressedPrepareNanos");
  const auto numFetches = statCount("cudfKvikioDecompressedFetchNanos");
  auto warm = sourceAt("groupOneRead");
  const auto warmLayouts = caching(warm)->prepareDecompressedChunks(chunks);
  for (size_t i = 0; i < chunks.size(); ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(warmLayouts[i].refusal, Refusal::kNone);
    EXPECT_EQ(warmLayouts[i].size, layouts[i].size);
    EXPECT_EQ(warmLayouts[i].pages.size(), layouts[i].pages.size());
  }
  EXPECT_EQ(read_->reads, 5);
  EXPECT_EQ(stat("cudfKvikioDecompressedChunks"), 8);
  EXPECT_EQ(statCount("cudfKvikioDecompressedPrepareNanos"), numPrepares);
  EXPECT_EQ(statCount("cudfKvikioDecompressedFetchNanos"), numFetches);
  EXPECT_EQ(installAndRead(warm, chunks, warmLayouts), expected);

  // No chunks, no work.
  EXPECT_TRUE(caching(warm)->prepareDecompressedChunks({}).empty());
}

// Chunks that do not touch are fetched with a storage read each, and the
// reads of a call are in flight at the same time. A chunk the cache holds
// is not fetched, and splits the run it lies in.
TEST_F(CachingDataSourceTest, decompressedGroupFetchesDistantChunksSeparately) {
  const auto file = makeChunkFile(
      {{.pageBytes = {3'000}},
       {.pageBytes = {4'000, 400}},
       {.pageBytes = {5'000}, .gapBefore = 1},
       {.pageBytes = {2'000}},
       {.pageBytes = {2'500}, .gapBefore = 9'000}});
  read_->data = file.bytes;
  const auto size = [&](size_t i) { return file.chunks[i].size; };
  const auto offset = [&](size_t i) { return file.chunks[i].offset; };

  {
    // Three runs: chunks 0 and 1, chunks 2 and 3, chunk 4.
    auto control = std::make_shared<AsyncReadControl>();
    auto input = asyncSourceAt("groupDistant", control);
    auto prepare = std::async(std::launch::async, [&] {
      return caching(input)->prepareDecompressedChunks(file.chunks);
    });
    // Release before the future's destructor, also on a failed assertion.
    auto release = folly::makeGuard([&] { control->releaseAll(); });
    ASSERT_TRUE(waitUntil([&] { return control->submitted.load() >= 3; }));
    EXPECT_EQ(control->synchronous, 0);
    EXPECT_EQ(prepare.wait_for(0s), std::future_status::timeout);
    control->releaseAll();
    const auto layouts = prepare.get();
    EXPECT_EQ(
        read_->recordedReads(),
        (ReadState::Requests{
            {offset(0), size(0) + size(1)},
            {offset(2), size(2) + size(3)},
            {offset(4), size(4)}}));
    EXPECT_EQ(stat("cudfKvikioDecompressedStorageReads"), 3);
    EXPECT_EQ(stat("cudfKvikioDecompressedJoinedChunks"), 4);
    EXPECT_EQ(stat("cudfKvikioDecompressedChunks"), 5);
    EXPECT_EQ(statCount("cudfKvikioDecompressedFetchNanos"), 1);
    std::string expected;
    for (const auto& chunk : file.decompressed) {
      expected += chunk;
    }
    EXPECT_EQ(installAndRead(input, file.chunks, layouts), expected);
  }

  {
    // With a gap of up to 5,000 bytes allowed inside a storage read, the
    // byte between chunks 1 and 2 is fetched with them and dropped; the
    // 9,000 bytes in front of chunk 4 are not.
    auto limits = CachingDataSource::decompressedFillLimits();
    limits.maxJoinGapBytes = 5'000;
    CachingDataSource::setDecompressedFillLimitsForTesting(limits);
    const auto numReads = read_->reads.load();
    auto input = sourceAt("groupGap");
    const auto layouts = caching(input)->prepareDecompressedChunks(file.chunks);
    auto reads = read_->recordedReads();
    ASSERT_EQ(reads.size(), numReads + 2);
    // The two reads are in flight together and are recorded as they start,
    // in either order.
    std::sort(reads.begin() + numReads, reads.end());
    const auto joinedBytes = offset(3) + size(3) - offset(0);
    EXPECT_EQ(joinedBytes, size(0) + size(1) + size(2) + size(3) + 1);
    EXPECT_EQ(
        reads[numReads], (std::pair<size_t, size_t>{offset(0), joinedBytes}));
    EXPECT_EQ(
        reads[numReads + 1], (std::pair<size_t, size_t>{offset(4), size(4)}));
    EXPECT_EQ(stat("cudfKvikioDecompressedJoinGapBytes"), 1);
    // The byte in between counts against the bound on bytes in flight.
    const auto metrics = stats_->stats();
    EXPECT_EQ(
        metrics.at("cudfKvikioDecompressedBytesInFlight").max,
        file.compressedBytes() + 1);
    std::string expected;
    for (const auto& chunk : file.decompressed) {
      expected += chunk;
    }
    EXPECT_EQ(installAndRead(input, file.chunks, layouts), expected);
    limits.maxJoinGapBytes = 0;
    CachingDataSource::setDecompressedFillLimitsForTesting(limits);
  }

  {
    // One of the three reads comes back short: its two chunks are read
    // again, each alone, and the other reads stand.
    auto control = std::make_shared<AsyncReadControl>();
    control->releaseAll();
    auto input = asyncSourceAt("groupDistantShort", control);
    const auto numReads = read_->reads.load();
    read_->shortRead = true;
    const auto layouts = caching(input)->prepareDecompressedChunks(file.chunks);
    EXPECT_EQ(read_->reads, numReads + 5);
    EXPECT_EQ(stat("cudfKvikioDecompressedReadFallbacks"), 1);
    EXPECT_EQ(stat("cudfKvikioDecompressedChunks"), 15);
    for (size_t i = 0; i < layouts.size(); ++i) {
      SCOPED_TRACE(i);
      EXPECT_EQ(layouts[i].refusal, Refusal::kNone);
      EXPECT_EQ(layouts[i].size, file.decompressed[i].size());
    }
  }

  {
    // Another reader of the file cached chunk 1 before: a split that reads
    // chunks 0 to 3 fetches chunk 0 alone and chunks 2 and 3 together. A
    // single storage read is made with the synchronous call.
    auto first = sourceAt("groupCached");
    EXPECT_EQ(
        caching(first)->prepareDecompressedChunk(file.chunks[1]).refusal,
        Refusal::kNone);
    const auto numReads = read_->reads.load();
    const std::vector<CachingDataSource::ColumnChunk> chunks{
        file.chunks[0], file.chunks[1], file.chunks[2], file.chunks[3]};
    auto input = sourceAt("groupCached");
    const auto layouts = caching(input)->prepareDecompressedChunks(chunks);
    auto reads = read_->recordedReads();
    ASSERT_EQ(reads.size(), numReads + 2);
    // In flight together, recorded in either order.
    std::sort(reads.begin() + numReads, reads.end());
    EXPECT_EQ(reads[numReads], (std::pair<size_t, size_t>{offset(0), size(0)}));
    EXPECT_EQ(
        reads[numReads + 1],
        (std::pair<size_t, size_t>{offset(2), size(2) + size(3)}));
    EXPECT_EQ(
        installAndRead(input, chunks, layouts),
        file.decompressed[0] + file.decompressed[1] + file.decompressed[2] +
            file.decompressed[3]);

    // A chunk listed twice is fetched once and answered twice.
    auto twice = sourceAt("groupTwice");
    const auto before = read_->reads.load();
    const auto doubled = caching(twice)->prepareDecompressedChunks(
        {file.chunks[4], file.chunks[0], file.chunks[4]});
    ASSERT_EQ(doubled.size(), 3);
    EXPECT_EQ(read_->reads, before + 2);
    EXPECT_EQ(doubled[0].size, file.decompressed[4].size());
    EXPECT_EQ(doubled[1].size, file.decompressed[0].size());
    // The second answer is the one of a chunk found in the cache.
    EXPECT_EQ(doubled[2].refusal, Refusal::kNone);
    EXPECT_EQ(doubled[2].size, doubled[0].size);
    EXPECT_EQ(doubled[2].pages.size(), doubled[0].pages.size());
    EXPECT_EQ(stat("cudfKvikioDecompressedRefusedChunks"), 0);
  }
}

// Splits that read overlapping sets of chunks of one file, prepared at the
// same time: every chunk is fetched and filled once, by the call that got to
// it first, and every call gets every chunk it asked for.
TEST_F(
    CachingDataSourceTest,
    concurrentDecompressedGroupPreparesFillEachChunkOnce) {
  const auto file = makeFourChunkFile();
  read_->data = file.bytes;
  auto limits = CachingDataSource::decompressedFillLimits();
  limits.taskBytes = 12'000;
  CachingDataSource::setDecompressedFillLimitsForTesting(limits);
  std::promise<void> release;
  read_->gate = release.get_future().share();

  const std::vector<std::vector<size_t>> projections{
      {0, 1, 2, 3}, {1, 2, 3}, {3, 2}, {0, 2}, {2}, {0, 1, 2, 3}, {1, 3}, {3}};
  std::vector<std::unique_ptr<cudf::io::datasource>> inputs;
  std::vector<std::vector<CachingDataSource::ColumnChunk>> requests;
  for (const auto& projection : projections) {
    inputs.push_back(sourceAt("groupConcurrent"));
    auto& request = requests.emplace_back();
    for (const auto column : projection) {
      request.push_back(file.chunks[column]);
    }
  }
  std::atomic<int> numStarted{0};
  std::vector<std::future<std::vector<ParquetChunkTranscoder::Layout>>> results;
  // Declared after the futures, so that a failed assertion opens the gate
  // before the futures wait for their threads.
  bool released{false};
  const auto releaseOnce = [&] {
    if (!std::exchange(released, true)) {
      release.set_value();
    }
  };
  auto releaseAtExit = folly::makeGuard(releaseOnce);
  for (size_t i = 0; i < projections.size(); ++i) {
    results.push_back(std::async(std::launch::async, [&, i] {
      ++numStarted;
      return caching(inputs[i])->prepareDecompressedChunks(requests[i]);
    }));
  }
  ASSERT_TRUE(waitUntil([&] {
    return numStarted.load() == static_cast<int>(projections.size()) &&
        read_->reads.load() >= 1;
  }));
  // Time for every call to get to its storage read or to a fill lock that
  // another call holds.
  std::this_thread::sleep_for(300ms);
  releaseOnce();
  for (size_t i = 0; i < projections.size(); ++i) {
    SCOPED_TRACE(i);
    const auto layouts = results[i].get();
    ASSERT_EQ(layouts.size(), projections[i].size());
    std::string expected;
    for (size_t j = 0; j < layouts.size(); ++j) {
      EXPECT_EQ(layouts[j].refusal, Refusal::kNone);
      EXPECT_EQ(layouts[j].size, file.decompressed[projections[i][j]].size());
      expected += file.decompressed[projections[i][j]];
    }
    EXPECT_EQ(installAndRead(inputs[i], requests[i], layouts), expected);
  }
  // One fill per chunk, and no chunk's bytes fetched twice.
  EXPECT_EQ(stat("cudfKvikioDecompressedChunks"), 4);
  EXPECT_EQ(stat("cudfKvikioCacheMissBytes"), file.compressedBytes());
  EXPECT_EQ(stat("cudfKvikioDecompressedInputBytes"), file.compressedBytes());
  EXPECT_EQ(cache_->refreshStats().numEntries, 4);
  EXPECT_EQ(cache_->refreshStats().numExclusive, 0);
}

// A call looks at the cache and at the refusal memory once more when it has
// the fill lock of a chunk: another call may have filled or refused the
// chunk since the first look, and its bytes are not fetched a second time.
TEST_F(CachingDataSourceTest, decompressedGroupLooksAgainUnderTheFillLock) {
  const auto file = makeChunkFile(
      {{.pageBytes = {3'000, 3'100}},
       {.pageBytes = {600, 700}, .dataPageV2 = true}});
  read_->data = file.bytes;
  // Room in flight for one call: the second call makes its first look, then
  // waits for room until the first call has filled one chunk and refused
  // the other, and only then gets to the fill locks.
  auto limits = CachingDataSource::decompressedFillLimits();
  limits.maxBytesInFlight = 1;
  CachingDataSource::setDecompressedFillLimitsForTesting(limits);
  std::promise<void> release;
  read_->gate = release.get_future().share();
  auto first = sourceAt("groupSecondLook");
  auto second = sourceAt("groupSecondLook");
  std::future<std::vector<ParquetChunkTranscoder::Layout>> firstCall;
  std::future<std::vector<ParquetChunkTranscoder::Layout>> secondCall;
  std::atomic<bool> secondStarted{false};
  // Declared after the futures, so that a failed assertion opens the gate
  // before the futures wait for their threads.
  bool released{false};
  const auto releaseOnce = [&] {
    if (!std::exchange(released, true)) {
      release.set_value();
    }
  };
  auto releaseAtExit = folly::makeGuard(releaseOnce);
  firstCall = std::async(std::launch::async, [&] {
    return caching(first)->prepareDecompressedChunks(file.chunks);
  });
  ASSERT_TRUE(waitUntil([&] { return read_->reads.load() >= 1; }));
  secondCall = std::async(std::launch::async, [&] {
    secondStarted = true;
    return caching(second)->prepareDecompressedChunks(file.chunks);
  });
  ASSERT_TRUE(waitUntil([&] { return secondStarted.load(); }));
  // Time for the second call to make its first look and to queue for room.
  std::this_thread::sleep_for(300ms);
  releaseOnce();
  for (auto* call : {&firstCall, &secondCall}) {
    const auto layouts = call->get();
    EXPECT_EQ(layouts[0].refusal, Refusal::kNone);
    EXPECT_EQ(layouts[0].size, file.decompressed[0].size());
    EXPECT_EQ(layouts[1].refusal, Refusal::kDataPageV2);
  }
  EXPECT_EQ(read_->reads, 1);
  EXPECT_EQ(stat("cudfKvikioDecompressedStorageReads"), 1);
  EXPECT_EQ(stat("cudfKvikioDecompressedChunks"), 1);
  EXPECT_EQ(stat("cudfKvikioDecompressedRefusedDataPageV2"), 2);
  EXPECT_GT(stat("cudfKvikioDecompressedBudgetWaitNanos"), 0);
}

// A storage read of several chunks that fails is repeated chunk by chunk:
// the chunks that can be read are cached, the failure of the one that cannot
// reaches the caller, and nothing half-made stays in the cache.
TEST_F(CachingDataSourceTest, decompressedGroupSurvivesFailedStorageReads) {
  const auto file = makeFourChunkFile();
  read_->data = file.bytes;
  std::string expected;
  for (const auto& chunk : file.decompressed) {
    expected += chunk;
  }

  {
    // The read of the four chunks fails once.
    auto input = sourceAt("groupFailedOnce");
    read_->failRead = true;
    const auto layouts = caching(input)->prepareDecompressedChunks(file.chunks);
    EXPECT_EQ(read_->reads, 5);
    EXPECT_EQ(stat("cudfKvikioDecompressedReadFallbacks"), 1);
    // The reads that brought their bytes.
    EXPECT_EQ(stat("cudfKvikioDecompressedStorageReads"), 4);
    EXPECT_EQ(stat("cudfKvikioDecompressedJoinedChunks"), 0);
    EXPECT_EQ(stat("cudfKvikioDecompressedChunks"), 4);
    EXPECT_EQ(stat("cudfKvikioCacheMissBytes"), file.compressedBytes());
    EXPECT_EQ(installAndRead(input, file.chunks, layouts), expected);
  }

  {
    // It comes back short once.
    auto input = sourceAt("groupShortOnce");
    read_->shortRead = true;
    const auto layouts = caching(input)->prepareDecompressedChunks(file.chunks);
    EXPECT_EQ(read_->reads, 10);
    EXPECT_EQ(stat("cudfKvikioDecompressedReadFallbacks"), 2);
    EXPECT_EQ(stat("cudfKvikioDecompressedStorageReads"), 8);
    EXPECT_EQ(installAndRead(input, file.chunks, layouts), expected);
  }

  {
    // Every read that covers a byte of the third chunk fails.
    const auto numEntries = cache_->refreshStats().numEntries;
    const auto numFills = stat("cudfKvikioDecompressedChunks");
    read_->failOffset = static_cast<int64_t>(file.chunks[2].offset + 1);
    auto input = sourceAt("groupFailedChunk");
    VELOX_ASSERT_THROW(
        caching(input)->prepareDecompressedChunks(file.chunks),
        "Injected remote failure");
    // One read of all, then one per chunk up to the chunk that cannot be
    // read alone either: the fourth chunk is not asked for.
    EXPECT_EQ(read_->reads, 14);
    EXPECT_EQ(stat("cudfKvikioDecompressedStorageReads"), 10);
    EXPECT_EQ(stat("cudfKvikioDecompressedChunks"), numFills + 2);
    EXPECT_EQ(cache_->refreshStats().numEntries, numEntries + 2);
    EXPECT_EQ(cache_->refreshStats().numExclusive, 0);
    EXPECT_EQ(stat("cudfKvikioDecompressedRefusedChunks"), 0);

    // The two chunks that were read are there for the next split, and the
    // failure is not remembered: the other two are fetched again, with one
    // read.
    read_->failOffset = -1;
    auto next = sourceAt("groupFailedChunk");
    const auto layouts = caching(next)->prepareDecompressedChunks(file.chunks);
    const auto reads = read_->recordedReads();
    ASSERT_EQ(reads.size(), 15);
    EXPECT_EQ(
        reads.back(),
        (std::pair<size_t, size_t>{
            file.chunks[2].offset,
            file.chunks[2].size + file.chunks[3].size}));
    EXPECT_EQ(stat("cudfKvikioDecompressedStorageReads"), 11);
    EXPECT_EQ(installAndRead(next, file.chunks, layouts), expected);
  }

  {
    // A single chunk whose read fails: the failure of that read.
    auto input = sourceAt("groupFailedSingle");
    read_->failRead = true;
    VELOX_ASSERT_THROW(
        caching(input)->prepareDecompressedChunks({file.chunks[1]}),
        "Injected remote failure");
    read_->shortRead = true;
    VELOX_ASSERT_THROW(
        caching(input)->prepareDecompressedChunks({file.chunks[1]}),
        "Short KvikIO read of a compressed column chunk");
    EXPECT_EQ(stat("cudfKvikioDecompressedRefusedChunks"), 0);
  }

  {
    // Two runs of two chunks, and both reads fail: one fails outright, the
    // other comes back short or covers the offset that always fails. The
    // first chunk cannot be read alone either, so the store is taken for
    // failing: the second chunk is not asked for, and the chunks of the
    // other failed read are not asked for one by one.
    const auto apart = makeChunkFile(
        {{.pageBytes = {3'000}},
         {.pageBytes = {4'000}},
         {.pageBytes = {5'000}, .gapBefore = 9'000},
         {.pageBytes = {2'000}}});
    read_->data = apart.bytes;
    const auto numReads = read_->reads.load();
    const auto numFills = stat("cudfKvikioDecompressedChunks");
    const auto numFallbacks = stat("cudfKvikioDecompressedReadFallbacks");
    const auto numStorageReads = stat("cudfKvikioDecompressedStorageReads");
    read_->failOffset = static_cast<int64_t>(apart.chunks[0].offset + 1);
    read_->failRead = true;
    read_->shortRead = true;
    auto input = sourceAt("groupFailingStore");
    VELOX_ASSERT_THROW(
        caching(input)->prepareDecompressedChunks(apart.chunks),
        "Injected remote failure");
    read_->failOffset = -1;
    read_->failRead = false;
    read_->shortRead = false;
    EXPECT_EQ(read_->reads, numReads + 3);
    EXPECT_EQ(stat("cudfKvikioDecompressedReadFallbacks"), numFallbacks + 1);
    EXPECT_EQ(stat("cudfKvikioDecompressedStorageReads"), numStorageReads);
    EXPECT_EQ(stat("cudfKvikioDecompressedChunks"), numFills);
    EXPECT_EQ(cache_->refreshStats().numExclusive, 0);
    EXPECT_EQ(stat("cudfKvikioDecompressedRefusedChunks"), 0);

    // Nothing is remembered: the next split reads both runs.
    auto next = sourceAt("groupFailingStore");
    const auto layouts = caching(next)->prepareDecompressedChunks(apart.chunks);
    EXPECT_EQ(read_->reads, numReads + 5);
    EXPECT_EQ(stat("cudfKvikioDecompressedChunks"), numFills + 4);
    std::string served;
    for (const auto& chunk : apart.decompressed) {
      served += chunk;
    }
    EXPECT_EQ(installAndRead(next, apart.chunks, layouts), served);
  }
}

// A chunk in the middle of a run that is refused, or whose bytes arrive
// damaged, stays compressed and is remembered; its neighbours are cached.
TEST_F(CachingDataSourceTest, decompressedGroupKeepsRefusedChunksApart) {
  const auto file = makeChunkFile(
      {{.pageBytes = {3'000}},
       {.pageBytes = {600, 700}, .dataPageV2 = true},
       {.pageBytes = {5'000, 5'100, 5'200, 5'300, 5'400, 5'500}},
       {.pageBytes = {2'000}}});
  read_->data = file.bytes;
  // A task per page.
  auto limits = CachingDataSource::decompressedFillLimits();
  limits.taskBytes = 1'000;
  CachingDataSource::setDecompressedFillLimitsForTesting(limits);
  const auto expected =
      file.decompressed[0] + file.decompressed[2] + file.decompressed[3];

  {
    auto input = sourceAt("groupRefused");
    const auto layouts = caching(input)->prepareDecompressedChunks(file.chunks);
    EXPECT_EQ(layouts[0].refusal, Refusal::kNone);
    EXPECT_EQ(layouts[1].refusal, Refusal::kDataPageV2);
    EXPECT_TRUE(layouts[1].pages.empty());
    EXPECT_EQ(layouts[2].refusal, Refusal::kNone);
    EXPECT_EQ(layouts[3].refusal, Refusal::kNone);
    EXPECT_EQ(read_->reads, 1);
    EXPECT_EQ(stat("cudfKvikioDecompressedChunks"), 3);
    EXPECT_EQ(stat("cudfKvikioDecompressedRefusedChunks"), 1);
    EXPECT_EQ(stat("cudfKvikioDecompressedRefusedDataPageV2"), 1);
    EXPECT_EQ(cache_->refreshStats().numEntries, 3);
    EXPECT_EQ(cache_->refreshStats().numExclusive, 0);
    EXPECT_EQ(installAndRead(input, file.chunks, layouts), expected);

    // The next split gets three hits and the remembered refusal, without a
    // storage read.
    auto next = sourceAt("groupRefused");
    const auto again = caching(next)->prepareDecompressedChunks(file.chunks);
    EXPECT_EQ(again[1].refusal, Refusal::kDataPageV2);
    EXPECT_EQ(read_->reads, 1);
    EXPECT_EQ(stat("cudfKvikioDecompressedRefusedChunks"), 2);
    EXPECT_EQ(installAndRead(next, file.chunks, again), expected);
  }

  {
    // A chunk whose footer disagrees with its pages is refused by the group
    // call as by the single-chunk call; its neighbours are not.
    auto chunks = file.chunks;
    chunks[3].dataPageOffset += 1;
    const auto numRefused = stat("cudfKvikioDecompressedRefusedChunks");
    auto input = sourceAt("groupFooterMismatch");
    const auto layouts = caching(input)->prepareDecompressedChunks(chunks);
    EXPECT_EQ(layouts[0].refusal, Refusal::kNone);
    EXPECT_EQ(layouts[2].refusal, Refusal::kNone);
    EXPECT_EQ(layouts[3].refusal, Refusal::kMetadataMismatch);
    EXPECT_EQ(stat("cudfKvikioDecompressedRefusedMetadataMismatch"), 1);
    EXPECT_EQ(stat("cudfKvikioDecompressedRefusedChunks"), numRefused + 2);
    EXPECT_EQ(cache_->refreshStats().numExclusive, 0);
  }

  {
    // The zstd frame of the fourth page of the third chunk lost its magic
    // number. The pages before and after it are written by other tasks.
    const auto layout = ParquetChunkTranscoder::plan(
        reinterpret_cast<const uint8_t*>(file.bytes.data()) +
            file.chunks[2].offset,
        file.chunks[2].size,
        file.chunks[2].codec,
        file.chunks[2].numValues);
    ASSERT_EQ(layout.refusal, Refusal::kNone);
    const auto& page = layout.pages[3];
    auto damaged = file.bytes;
    damaged
        [file.chunks[2].offset + page.sourceOffset + page.sourceHeaderSize] ^=
        0x55;
    read_->data = damaged;
    const auto numEntries = cache_->refreshStats().numEntries;
    auto input = sourceAt("groupDamaged");
    const auto layouts = caching(input)->prepareDecompressedChunks(file.chunks);
    EXPECT_EQ(layouts[0].refusal, Refusal::kNone);
    EXPECT_EQ(layouts[1].refusal, Refusal::kDataPageV2);
    EXPECT_EQ(layouts[2].refusal, Refusal::kDecoderError);
    EXPECT_TRUE(layouts[2].pages.empty());
    EXPECT_EQ(layouts[3].refusal, Refusal::kNone);
    EXPECT_EQ(cache_->refreshStats().numEntries, numEntries + 2);
    EXPECT_EQ(cache_->refreshStats().numExclusive, 0);
    EXPECT_EQ(stat("cudfKvikioDecompressedRefusedDecoderError"), 1);
    EXPECT_EQ(
        installAndRead(input, file.chunks, layouts),
        file.decompressed[0] + file.decompressed[3]);

    // Remembered, as a damaged chunk of the single-chunk call is.
    const auto numReads = read_->reads.load();
    read_->data = file.bytes;
    auto next = sourceAt("groupDamaged");
    const auto again = caching(next)->prepareDecompressedChunks(file.chunks);
    EXPECT_EQ(again[2].refusal, Refusal::kDecoderError);
    EXPECT_EQ(read_->reads, numReads);
  }
}

// A chunk of a run that the cache has no room for stays compressed for this
// split and is not remembered; the others are prepared.
TEST_F(CachingDataSourceTest, decompressedGroupWithoutCacheRoomForOneChunk) {
  // The middle chunk is one data page of 6 MiB that compresses to almost
  // nothing. The cache of the fixture holds 16 MiB.
  const auto file = makeChunkFile(
      {{.pageBytes = {3'000}},
       {.pageBytes = {6 << 20}},
       {.pageBytes = {2'000, 2'500}}});
  read_->data = file.bytes;
  // A pinned entry of another file takes the room the middle chunk needs.
  StringIdLease otherFile(fileIds(), "s3://test/decompressed/groupFiller");
  auto filler = cache_->findOrCreate(
      cache::RawFileCacheKey{otherFile.id(), 0}, 12 << 20, /*contiguous=*/true);
  ASSERT_FALSE(filler.empty());

  auto input = sourceAt("groupNoRoom");
  const auto layouts = caching(input)->prepareDecompressedChunks(file.chunks);
  EXPECT_EQ(layouts[0].refusal, Refusal::kNone);
  EXPECT_EQ(layouts[1].refusal, Refusal::kNoCacheSpace);
  EXPECT_EQ(layouts[2].refusal, Refusal::kNone);
  EXPECT_EQ(read_->reads, 1);
  EXPECT_EQ(stat("cudfKvikioDecompressedChunks"), 2);
  EXPECT_EQ(stat("cudfKvikioDecompressedRefusedNoCacheSpace"), 1);
  EXPECT_EQ(cache_->refreshStats().numExclusive, 1);
  EXPECT_EQ(
      installAndRead(input, file.chunks, layouts),
      file.decompressed[0] + file.decompressed[2]);

  // With room, the next split fetches the chunk again, alone.
  filler.clear();
  const auto numReads = read_->reads.load();
  auto next = sourceAt("groupNoRoom");
  const auto again = caching(next)->prepareDecompressedChunks(file.chunks);
  EXPECT_EQ(again[1].refusal, Refusal::kNone);
  EXPECT_EQ(again[1].size, file.decompressed[1].size());
  const auto reads = read_->recordedReads();
  ASSERT_GE(reads.size(), numReads + 1);
  EXPECT_EQ(
      reads[numReads],
      (std::pair<size_t, size_t>{file.chunks[1].offset, file.chunks[1].size}));
}

// The bounds on the compressed bytes of fills: a call fetches at most
// maxBatchBytes at a time, and the calls of the process together hold at
// most maxBytesInFlight.
TEST_F(CachingDataSourceTest, decompressedGroupFillsRespectTheByteBounds) {
  const auto file = makeFourChunkFile();
  read_->data = file.bytes;
  const auto size = [&](size_t i) { return file.chunks[i].size; };
  const auto offset = [&](size_t i) { return file.chunks[i].offset; };
  auto limits = CachingDataSource::decompressedFillLimits();

  {
    // Room for the first two chunks, or for the third, or for the fourth.
    limits.maxBatchBytes = size(0) + size(1);
    ASSERT_LT(limits.maxBatchBytes, size(2) + size(3));
    CachingDataSource::setDecompressedFillLimitsForTesting(limits);
    auto input = sourceAt("groupParts");
    const auto layouts = caching(input)->prepareDecompressedChunks(file.chunks);
    EXPECT_EQ(
        read_->recordedReads(),
        (ReadState::Requests{
            {offset(0), size(0) + size(1)},
            {offset(2), size(2)},
            {offset(3), size(3)}}));
    EXPECT_EQ(statCount("cudfKvikioDecompressedFetchNanos"), 3);
    // The most bytes in flight were those of the largest part.
    const auto metrics = stats_->stats();
    EXPECT_EQ(
        metrics.at("cudfKvikioDecompressedBytesInFlight").max,
        std::max({size(0) + size(1), size(2), size(3)}));
    EXPECT_EQ(stat("cudfKvikioDecompressedChunks"), 4);
    for (size_t i = 0; i < layouts.size(); ++i) {
      EXPECT_EQ(layouts[i].size, file.decompressed[i].size());
    }
  }

  {
    // No joined reads at all: the storage reads of the single-chunk call.
    limits.maxBatchBytes = 0;
    CachingDataSource::setDecompressedFillLimitsForTesting(limits);
    const auto numReads = read_->reads.load();
    auto input = sourceAt("groupNoParts");
    caching(input)->prepareDecompressedChunks(
        {file.chunks[3], file.chunks[1], file.chunks[0]});
    const auto reads = read_->recordedReads();
    ASSERT_EQ(reads.size(), numReads + 3);
    EXPECT_EQ(reads[numReads], (std::pair<size_t, size_t>{offset(0), size(0)}));
    EXPECT_EQ(
        reads[numReads + 1], (std::pair<size_t, size_t>{offset(1), size(1)}));
    EXPECT_EQ(
        reads[numReads + 2], (std::pair<size_t, size_t>{offset(3), size(3)}));
  }

  {
    // Four splits of four files at once, with room in flight for the bytes
    // of one of them: their storage reads come one after the other.
    limits.maxBatchBytes = 64 << 20;
    limits.maxBytesInFlight = file.compressedBytes() + 1;
    CachingDataSource::setDecompressedFillLimitsForTesting(limits);
    constexpr int kSplits = 4;
    std::vector<std::unique_ptr<cudf::io::datasource>> inputs;
    for (int i = 0; i < kSplits; ++i) {
      inputs.push_back(sourceAt("groupInFlight" + std::to_string(i)));
    }
    const auto numReads = read_->reads.load();
    std::promise<void> release;
    read_->gate = release.get_future().share();
    std::atomic<int> numStarted{0};
    std::vector<std::future<std::vector<ParquetChunkTranscoder::Layout>>>
        results;
    // Declared after the futures, so that a failed assertion opens the gate
    // before the futures wait for their threads.
    bool released{false};
    const auto releaseOnce = [&] {
      if (!std::exchange(released, true)) {
        release.set_value();
      }
    };
    auto releaseAtExit = folly::makeGuard(releaseOnce);
    for (int i = 0; i < kSplits; ++i) {
      results.push_back(std::async(std::launch::async, [&, i] {
        ++numStarted;
        return caching(inputs[i])->prepareDecompressedChunks(file.chunks);
      }));
    }
    ASSERT_TRUE(waitUntil([&] {
      return numStarted.load() == kSplits && read_->reads.load() > numReads;
    }));
    // No second storage read starts while the first one holds the room.
    const auto deadline = std::chrono::steady_clock::now() + 500ms;
    while (read_->reads.load() == numReads + 1 &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(5ms);
    }
    EXPECT_EQ(read_->reads, numReads + 1)
        << "More compressed bytes in flight than the bound allows";
    releaseOnce();
    for (auto& result : results) {
      const auto layouts = result.get();
      for (size_t i = 0; i < layouts.size(); ++i) {
        EXPECT_EQ(layouts[i].size, file.decompressed[i].size());
      }
    }
    EXPECT_EQ(read_->reads, numReads + kSplits);
    const auto metrics = stats_->stats();
    EXPECT_EQ(
        metrics.at("cudfKvikioDecompressedBytesInFlight").max,
        file.compressedBytes());
    EXPECT_GT(stat("cudfKvikioDecompressedBudgetWaitNanos"), 0);
  }
}

// The preparing thread and a task on the remote I/O executor share the
// decompression of a call: while one of them is held at the cache entry of
// one chunk, the other one fills the other chunk.
TEST_F(CachingDataSourceTest, decompressedGroupHelperTasksShareTheWork) {
  const auto file = makeChunkFile(
      {{.pageBytes = {5'000, 5'100, 5'200, 5'300}},
       {.pageBytes = {4'000, 4'100, 4'200}}});
  read_->data = file.bytes;
  // One helper task for the call. The bound of the process is wide, so that
  // a helper task of an earlier test that has not run yet does not take the
  // only place.
  auto limits = CachingDataSource::decompressedFillLimits();
  limits.maxHelpers = 8;
  limits.maxHelpersPerCall = 1;
  limits.taskBytes = 1'000;
  CachingDataSource::setDecompressedFillLimitsForTesting(limits);
  const auto firstKey = decompressedKey("groupHelpers", file.chunks[0].offset);
  const auto secondKey = decompressedKey("groupHelpers", file.chunks[1].offset);

  std::promise<void> release;
  read_->gate = release.get_future().share();
  auto input = sourceAt("groupHelpers");
  cache::CachePin blocker;
  std::future<std::vector<ParquetChunkTranscoder::Layout>> prepare;
  // Declared after the future, so that a failed assertion lets the call end
  // before the future waits for its thread.
  bool released{false};
  const auto releaseOnce = [&] {
    if (!std::exchange(released, true)) {
      release.set_value();
    }
  };
  auto releaseAtExit = folly::makeGuard([&] {
    releaseOnce();
    blocker.clear();
  });
  prepare = std::async(std::launch::async, [&] {
    return caching(input)->prepareDecompressedChunks(file.chunks);
  });
  // The call is in its storage read: it found neither chunk and holds both
  // fill locks. An entry that is being filled under the key of the second
  // chunk holds whoever opens that chunk.
  ASSERT_TRUE(waitUntil([&] { return read_->reads.load() >= 1; }));
  blocker = cache_->findOrCreate(secondKey, 100, /*contiguous=*/true);
  ASSERT_TRUE(blocker.checkedEntry()->isExclusive());
  releaseOnce();
  // The first chunk is filled all the same, by the thread that is not held.
  EXPECT_TRUE(waitUntil([&] {
    const auto found = cache_->find(firstKey);
    return found.has_value() && !found->empty();
  })) << "No second thread took the tasks of the first chunk";
  EXPECT_EQ(prepare.wait_for(0s), std::future_status::timeout);
  blocker.clear();
  const auto layouts = prepare.get();
  EXPECT_EQ(layouts[0].refusal, Refusal::kNone);
  EXPECT_EQ(layouts[1].refusal, Refusal::kNone);
  EXPECT_EQ(stat("cudfKvikioDecompressedChunks"), 2);
  EXPECT_GT(stat("cudfKvikioDecompressedHelperNanos"), 0);
  EXPECT_GE(stat("cudfKvikioDecompressedHelperTasks"), 1);
  EXPECT_EQ(
      installAndRead(input, file.chunks, layouts),
      file.decompressed[0] + file.decompressed[1]);
  EXPECT_EQ(read_->reads, 1);
}

// A call needs no thread of the remote I/O executor: with every thread of
// it held by a read, the preparing thread decompresses all chunks itself.
// The helper tasks it asked for start after the call has returned and after
// its source is gone, find nothing to do and touch nothing. While they wait
// for a thread they keep their places in the bounds on helper tasks, per
// call and for the process.
TEST_F(CachingDataSourceTest, decompressedGroupNeedsNoFreeExecutorThread) {
  const auto file = makeFourChunkFile();
  read_->data = file.bytes;
  auto limits = CachingDataSource::decompressedFillLimits();
  limits.maxHelpers = 4;
  limits.maxHelpersPerCall = 3;
  limits.taskBytes = 1'000;
  CachingDataSource::setDecompressedFillLimitsForTesting(limits);

  // Two readers of the first chunk, each through a file name of its own,
  // whose chunk the cache lost: each read makes the chunk again on a thread
  // of the executor, which has two threads here (SetUpTestSuite), and waits
  // there for its storage read.
  constexpr int kReaders = 2;
  const auto firstSize = file.decompressed[0].size();
  std::vector<std::unique_ptr<cudf::io::datasource>> readers;
  std::vector<uint64_t> bases;
  for (int i = 0; i < kReaders; ++i) {
    readers.push_back(sourceAt("groupBusy" + std::to_string(i)));
    auto* source = caching(readers.back());
    const auto layout = source->prepareDecompressedChunk(file.chunks[0]);
    ASSERT_EQ(layout.refusal, Refusal::kNone);
    bases.push_back(source->decompressedBaseOffset());
    source->setDecompressedRanges(
        {{.offset = bases.back(),
          .size = layout.size,
          .chunk = file.chunks[0]}});
  }
  cache_->clear();
  const auto numReads = read_->reads.load();
  std::promise<void> release;
  read_->gateOffset = file.chunks[0].offset;
  read_->gate = release.get_future().share();
  rmm::cuda_stream stream;
  rmm::device_buffer destination(
      kReaders * firstSize, stream, cudf::get_current_device_resource_ref());
  auto* dst = static_cast<uint8_t*>(destination.data());
  std::vector<std::future<size_t>> reads;
  std::future<std::vector<ParquetChunkTranscoder::Layout>> prepare;
  // Declared after the futures, so that a failed assertion opens the gate
  // before the futures wait.
  bool released{false};
  const auto releaseOnce = [&] {
    if (!std::exchange(released, true)) {
      release.set_value();
    }
  };
  auto releaseAtExit = folly::makeGuard(releaseOnce);
  for (int i = 0; i < kReaders; ++i) {
    reads.push_back(
        readers[i]->device_read_async(
            bases[i], firstSize, dst + i * firstSize, stream));
  }
  ASSERT_TRUE(waitUntil([&] { return read_->reads.load() == numReads + 2; }));

  const std::vector<CachingDataSource::ColumnChunk> chunks{
      file.chunks[1], file.chunks[2], file.chunks[3]};
  auto input = sourceAt("groupBusy");
  prepare = std::async(std::launch::async, [&] {
    return caching(input)->prepareDecompressedChunks(chunks);
  });
  ASSERT_EQ(prepare.wait_for(20s), std::future_status::ready)
      << "The call waits for a thread of the remote I/O executor";
  const auto layouts = prepare.get();
  EXPECT_EQ(stat("cudfKvikioDecompressedHelperNanos"), 0);
  // Both threads of the executor were in a read before the call started, so
  // no helper task of an earlier call is left and none of this call has
  // run: the call asked for as many as one call may have, however many
  // tasks its chunks made.
  EXPECT_EQ(stat("cudfKvikioDecompressedHelperTasks"), 3);
  EXPECT_EQ(
      installAndRead(input, chunks, layouts),
      file.decompressed[1] + file.decompressed[2] + file.decompressed[3]);
  // A call on another file gets the one place the bound of the process has
  // left.
  auto other = sourceAt("groupBusyOther");
  const auto otherLayouts = caching(other)->prepareDecompressedChunks(chunks);
  EXPECT_EQ(stat("cudfKvikioDecompressedHelperTasks"), 4);
  EXPECT_EQ(stat("cudfKvikioDecompressedHelperNanos"), 0);
  EXPECT_EQ(
      installAndRead(other, chunks, otherLayouts),
      file.decompressed[1] + file.decompressed[2] + file.decompressed[3]);
  // The source goes away while its helper tasks wait for a thread.
  input.reset();

  releaseOnce();
  for (int i = 0; i < kReaders; ++i) {
    EXPECT_EQ(reads[i].get(), firstSize);
    EXPECT_EQ(fromDevice(dst + i * firstSize, firstSize), file.decompressed[0]);
  }
  // The helper tasks have their turn now. A call made afterwards fills the
  // chunks again.
  cache_->clear();
  auto next = sourceAt("groupBusy");
  const auto again = caching(next)->prepareDecompressedChunks(chunks);
  EXPECT_EQ(
      installAndRead(next, chunks, again),
      file.decompressed[1] + file.decompressed[2] + file.decompressed[3]);
  std::this_thread::sleep_for(50ms);
}

TEST_F(CachingDataSourceTest, decompressedChunkBypassesFullCache) {
  // One data page of 6 MiB that compresses to almost nothing. The cache of
  // the fixture holds 16 MiB.
  constexpr size_t kBodyBytes = 6 << 20;
  const std::vector<test::TestPage> pages{
      {.type = test::kDataPage,
       .body = std::string(kBodyBytes, 'z'),
       .numValues = 1'000}};
  const auto chunk = test::makeChunk(test::Codec::kZstd, pages);
  const auto expected = test::expectedChunk(pages);
  read_->data = "PAR1" + chunk;
  CachingDataSource::ColumnChunk description;
  description.offset = 4;
  description.size = chunk.size();
  description.codec = test::Codec::kZstd;
  description.numValues = 1'000;
  description.dataPageOffset = 4;

  auto input = sourceAt("bypass");
  auto* source = caching(input);
  const auto layout = source->prepareDecompressedChunk(description);
  ASSERT_EQ(layout.refusal, Refusal::kNone);
  const auto base = source->decompressedBaseOffset();
  source->setDecompressedRanges(
      {{.offset = base, .size = layout.size, .chunk = description}});

  // The chunk leaves the cache, and a pinned entry of another file takes
  // the room it would need.
  cache_->clear();
  StringIdLease otherFile(fileIds(), "s3://test/decompressed/filler");
  auto filler = cache_->findOrCreate(
      cache::RawFileCacheKey{otherFile.id(), 0}, 12 << 20, /*contiguous=*/true);
  ASSERT_FALSE(filler.empty());

  // The read decompresses the chunk without the cache, from one fetch: the
  // fill that found no room hands its bytes on.
  const auto readsBefore = read_->reads.load();
  EXPECT_EQ(toString(*input->host_read(base, expected.size())), expected);
  EXPECT_EQ(read_->reads, readsBefore + 1);
  EXPECT_EQ(stat("cudfKvikioDecompressedBypassBytes"), expected.size());
  EXPECT_EQ(stat("cudfKvikioDecompressedChunks"), 1);

  // So does a device read, which starts inside the chunk: the chunk is
  // decompressed into the thread's staging slot and the bytes asked for are
  // copied from there.
  {
    constexpr size_t kSkip = 4'097;
    const auto wanted = expected.size() - kSkip;
    rmm::cuda_stream stream;
    rmm::device_buffer destination(
        wanted, stream, cudf::get_current_device_resource_ref());
    auto* dst = static_cast<uint8_t*>(destination.data());
    EXPECT_EQ(
        input->device_read_async(base + kSkip, wanted, dst, stream).get(),
        wanted);
    EXPECT_EQ(fromDevice(dst, wanted), expected.substr(kSkip));
    EXPECT_EQ(input->device_read(base + kSkip, 1'000, dst, stream), 1'000);
    EXPECT_EQ(fromDevice(dst, 1'000), expected.substr(kSkip, 1'000));
    EXPECT_EQ(stat("cudfKvikioDecompressedBypassBytes"), 3 * expected.size());
    EXPECT_EQ(stat("cudfKvikioDecompressedChunks"), 1);
    EXPECT_EQ(read_->reads, readsBefore + 3);
  }

  // A chunk the cache has no room for at the prepare step stays compressed
  // for that split and is asked for again by the next.
  auto other = sourceAt("bypass");
  EXPECT_EQ(
      caching(other)->prepareDecompressedChunk(description).refusal,
      Refusal::kNoCacheSpace);
  filler.clear();
  EXPECT_EQ(
      caching(other)->prepareDecompressedChunk(description).refusal,
      Refusal::kNone);
}

TEST_F(CachingDataSourceTest, decompressedRangesMustNotOverlap) {
  const auto file = makeTwoChunkFile();
  read_->data = file.bytes;
  auto input = sourceAt("overlap");
  auto* source = caching(input);
  const auto first = source->prepareDecompressedChunk(file.first);
  const auto second = source->prepareDecompressedChunk(file.second);
  const auto base = source->decompressedBaseOffset();
  VELOX_ASSERT_THROW(
      source->setDecompressedRanges(
          {{.offset = base, .size = first.size, .chunk = file.first},
           {.offset = base + first.size - 1,
            .size = second.size,
            .chunk = file.second}}),
      "Decompressed column chunk ranges must not overlap");
  VELOX_ASSERT_THROW(
      source->setDecompressedRanges(
          {{.offset = base - 1, .size = first.size, .chunk = file.first}}),
      "Decompressed column chunk ranges must not overlap");
  // Nothing was installed.
  EXPECT_EQ(input->size(), file.bytes.size());
}

TEST_F(CachingDataSourceTest, decompressedChunkDeviceReads) {
  checkDecompressedDeviceReads("deviceReads");
  EXPECT_EQ(stat("cudfCacheRegisteredH2DBytes"), 0);
}

// Every device read of decompressed chunks gives its admission back. The
// scheduler of this executable admits 8 reads (SetUpTestSuite), so a read
// that kept its admission would leave the ninth queued for ever.
TEST_F(CachingDataSourceTest, decompressedDeviceReadsReleaseAdmission) {
  const auto file = makeTwoChunkFile();
  read_->data = file.bytes;
  auto input = sourceAt("admission");
  const auto base = installBothChunks(input, file);
  const auto expected = file.firstDecompressed + file.secondDecompressed;
  rmm::cuda_stream stream;
  rmm::device_buffer destination(
      expected.size(), stream, cudf::get_current_device_resource_ref());
  auto* dst = static_cast<uint8_t*>(destination.data());
  constexpr int kReads = 40;
  for (int i = 0; i < kReads; ++i) {
    SCOPED_TRACE(i);
    ASSERT_EQ(
        input->device_read_async(base, expected.size(), dst, stream).get(),
        expected.size());
  }
  EXPECT_EQ(fromDevice(dst, expected.size()), expected);
  EXPECT_EQ(stat("cudfKvikioDecompressedReads"), kReads);
  EXPECT_EQ(read_->reads, 2);
}

TEST_F(
    RegisteredCachingDataSourceTest,
    decompressedChunkDeviceReadsFromRegisteredMemory) {
  checkDecompressedDeviceReads("registeredDeviceReads");
  // The copies came straight from the registered cache slabs.
  EXPECT_GT(stat("cudfCacheRegisteredH2DBytes"), 0);
  EXPECT_EQ(stat("cudfCacheHostRegistrationFallbackBytes"), 0);
}

} // namespace
} // namespace facebook::velox::cudf_velox::connector::hive
