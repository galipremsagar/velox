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

#include "velox/experimental/cudf/connectors/hive/TailCacheDataSource.h"

#include "velox/common/file/File.h"
#include "velox/common/testutil/TempDirectoryPath.h"

#include <cudf/io/datasource.hpp>

#include <cuda/stream_ref>
#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {

// A read request: offset and size.
using Request = std::pair<size_t, size_t>;

// The bytes behind a fake datasource and a record of the reads that reach it.
struct SourceState {
  explicit SourceState(size_t size) : data(pattern(size)) {}

  // Bytes that differ from offset to offset, so that a wrong source offset or
  // length shows in a comparison.
  static std::string pattern(size_t size) {
    std::string result(size, '\0');
    for (size_t i = 0; i < size; ++i) {
      result[i] = static_cast<char>((i * 7 + 3) % 251);
    }
    return result;
  }

  void recordHost(size_t offset, size_t size) {
    std::lock_guard<std::mutex> lock(mutex);
    hostReads.emplace_back(offset, size);
  }

  void recordDevice(size_t offset, size_t size) {
    std::lock_guard<std::mutex> lock(mutex);
    deviceReads.emplace_back(offset, size);
  }

  std::vector<Request> recordedHostReads() {
    std::lock_guard<std::mutex> lock(mutex);
    return hostReads;
  }

  std::vector<Request> recordedDeviceReads() {
    std::lock_guard<std::mutex> lock(mutex);
    return deviceReads;
  }

  std::string data;
  std::mutex mutex;
  std::vector<Request> hostReads;
  std::vector<Request> deviceReads;
  std::atomic<size_t> asyncHostReads{0};
};

constexpr size_t kDevicePreferredBytes = 4096;

// A datasource over host memory that records every read. Reads past the end
// of the data are clamped like cuDF's KvikIO sources clamp theirs. Device
// reads copy into 'dst' as if it were device memory, so the forwarding of a
// device read is checked without a GPU.
class RecordingSource : public cudf::io::datasource {
 public:
  explicit RecordingSource(std::shared_ptr<SourceState> state)
      : state_(std::move(state)) {}

  size_t size() const override {
    return state_->data.size();
  }

  bool supports_device_read() const override {
    return true;
  }

  bool is_device_read_preferred(size_t size) const override {
    return size >= kDevicePreferredBytes;
  }

  std::unique_ptr<buffer> host_read(size_t offset, size_t size) override {
    state_->recordHost(offset, size);
    std::vector<uint8_t> out(clamp(offset, size));
    copy(offset, out.size(), out.data());
    return buffer::create(std::move(out));
  }

  size_t host_read(size_t offset, size_t size, uint8_t* dst) override {
    state_->recordHost(offset, size);
    const auto count = clamp(offset, size);
    copy(offset, count, dst);
    return count;
  }

  std::future<std::unique_ptr<buffer>> host_read_async(
      size_t offset,
      size_t size) override {
    ++state_->asyncHostReads;
    return std::async(std::launch::deferred, [this, offset, size] {
      return host_read(offset, size);
    });
  }

  std::future<size_t> host_read_async(size_t offset, size_t size, uint8_t* dst)
      override {
    ++state_->asyncHostReads;
    return std::async(std::launch::deferred, [this, offset, size, dst] {
      return host_read(offset, size, dst);
    });
  }

  std::future<size_t> device_read_async(
      size_t offset,
      size_t size,
      uint8_t* dst,
      cuda::stream_ref /*stream*/) override {
    state_->recordDevice(offset, size);
    const auto count = clamp(offset, size);
    copy(offset, count, dst);
    std::promise<size_t> promise;
    promise.set_value(count);
    return promise.get_future();
  }

  size_t device_read(
      size_t offset,
      size_t size,
      uint8_t* dst,
      cuda::stream_ref stream) override {
    return device_read_async(offset, size, dst, stream).get();
  }

  std::unique_ptr<buffer> device_read(
      size_t offset,
      size_t size,
      cuda::stream_ref /*stream*/) override {
    state_->recordDevice(offset, size);
    std::vector<uint8_t> out(clamp(offset, size));
    copy(offset, out.size(), out.data());
    return buffer::create(std::move(out));
  }

 private:
  size_t clamp(size_t offset, size_t size) const {
    return offset < this->size() ? std::min(size, this->size() - offset) : 0;
  }

  void copy(size_t offset, size_t count, uint8_t* dst) const {
    if (count > 0) {
      std::memcpy(dst, state_->data.data() + offset, count);
    }
  }

  std::shared_ptr<SourceState> state_;
};

std::string toString(const cudf::io::datasource::buffer& buffer) {
  return std::string(
      reinterpret_cast<const char*>(buffer.data()), buffer.size());
}

std::string toString(const std::vector<uint8_t>& bytes) {
  return std::string(bytes.begin(), bytes.end());
}

// Whether the buffer starts at an address as aligned as a fresh allocation,
// which cuDF relies on when it reads the footer trailer through a struct
// pointer into the buffer.
bool isAligned(const cudf::io::datasource::buffer& buffer) {
  const auto address = reinterpret_cast<std::uintptr_t>(buffer.data());
  return address % alignof(std::max_align_t) == 0;
}

class TailCacheDataSourceTest : public testing::Test {
 protected:
  static constexpr size_t kFileSize = 300'000;
  static constexpr size_t kTailBytes = 64 << 10;
  static constexpr size_t kTailOffset = kFileSize - kTailBytes;
  static constexpr const char* kPath =
      "s3a://bucket/warehouse/table/part-00000.parquet";
  static constexpr const char* kOtherPath =
      "s3a://bucket/warehouse/table/part-00001.parquet";

  void SetUp() override {
    // The in-process copies outlive a test; every test starts without them.
    TailCacheDataSource::clearMemoryCacheForTesting();
    directory_ = common::testutil::TempDirectoryPath::create();
    state_ = std::make_shared<SourceState>(kFileSize);
  }

  TailCacheOptions options(
      size_t tailBytes = kTailBytes,
      size_t maxFiles = 65536,
      size_t evictionCheckInterval = 512) const {
    return TailCacheOptions{
        .directory = directory_->getPath(),
        .tailBytes = tailBytes,
        .maxFiles = maxFiles,
        .evictionCheckInterval = evictionCheckInterval};
  }

  std::unique_ptr<cudf::io::datasource> wrap(
      const std::shared_ptr<SourceState>& state,
      std::string_view path = kPath) const {
    return maybeTailCacheDataSource(
        std::make_unique<RecordingSource>(state), path, options(), stats_);
  }

  std::unique_ptr<cudf::io::datasource> wrap(
      const std::shared_ptr<SourceState>& state,
      const TailCacheOptions& options,
      std::string_view path = kPath) const {
    return maybeTailCacheDataSource(
        std::make_unique<RecordingSource>(state), path, options, stats_);
  }

  std::string expected(size_t offset, size_t size) const {
    return state_->data.substr(offset, size);
  }

  std::filesystem::path directoryPath() const {
    return std::filesystem::path(directory_->getPath());
  }

  // The tail files of the cache directory, by name.
  std::vector<std::string> tailFiles() const {
    return filesWithExtension(".tail");
  }

  std::vector<std::string> filesWithExtension(const char* extension) const {
    std::vector<std::string> names;
    for (const auto& entry :
         std::filesystem::directory_iterator(directoryPath())) {
      if (entry.path().extension() == extension) {
        names.push_back(entry.path().filename().string());
      }
    }
    std::sort(names.begin(), names.end());
    return names;
  }

  int64_t counter(const char* name) const {
    const auto stats = stats_->stats();
    const auto it = stats.find(name);
    return it == stats.end() ? 0 : it->second.sum;
  }

  std::shared_ptr<common::testutil::TempDirectoryPath> directory_;
  std::shared_ptr<SourceState> state_;
  std::shared_ptr<IoStats> stats_ = std::make_shared<IoStats>();
};

TEST_F(TailCacheDataSourceTest, disabledWithoutDirectoryOrTailBytes) {
  auto delegate = std::make_unique<RecordingSource>(state_);
  auto* raw = delegate.get();
  auto source = maybeTailCacheDataSource(
      std::move(delegate), kPath, TailCacheOptions{}, stats_);
  EXPECT_EQ(source.get(), raw);

  delegate = std::make_unique<RecordingSource>(state_);
  raw = delegate.get();
  source = maybeTailCacheDataSource(
      std::move(delegate), kPath, options(/*tailBytes=*/0), stats_);
  EXPECT_EQ(source.get(), raw);

  source = wrap(state_);
  EXPECT_NE(dynamic_cast<TailCacheDataSource*>(source.get()), nullptr);
  EXPECT_EQ(source->size(), kFileSize);
}

TEST_F(TailCacheDataSourceTest, tailReadsAreServedFromOneRangeRead) {
  auto source = wrap(state_);
  auto& cache = dynamic_cast<TailCacheDataSource&>(*source);
  EXPECT_EQ(cache.tailOffset(), kTailOffset);
  EXPECT_EQ(cache.tailLength(), kTailBytes);

  // The footer length word, as cuDF's speculative read ends: one ranged read
  // of the whole tail reaches the delegate.
  EXPECT_EQ(
      toString(*source->host_read(kFileSize - 8, 8)),
      expected(kFileSize - 8, 8));
  EXPECT_EQ(
      state_->recordedHostReads(),
      (std::vector<Request>{{kTailOffset, kTailBytes}}));
  EXPECT_EQ(counter("cudfTailCacheMisses"), 1);
  EXPECT_EQ(counter("cudfTailCacheHits"), 0);
  EXPECT_EQ(
      counter("cudfTailCacheFillBytes"), static_cast<int64_t>(kTailBytes));
  EXPECT_EQ(counter("cudfTailCacheServedBytes"), 8);

  // Every overload answers from the cached tail, byte for byte, including the
  // first and the last cached byte.
  EXPECT_EQ(
      toString(*source->host_read(kTailOffset, 1000)),
      expected(kTailOffset, 1000));
  EXPECT_EQ(
      toString(*source->host_read(kTailOffset, kTailBytes)),
      expected(kTailOffset, kTailBytes));
  std::vector<uint8_t> dst(100);
  EXPECT_EQ(source->host_read(kTailOffset + 5000, 100, dst.data()), 100);
  EXPECT_EQ(toString(dst), expected(kTailOffset + 5000, 100));
  EXPECT_EQ(
      toString(*source->host_read_async(kFileSize - 300, 300).get()),
      expected(kFileSize - 300, 300));
  EXPECT_EQ(
      source->host_read_async(kTailOffset + 77, 100, dst.data()).get(), 100);
  EXPECT_EQ(toString(dst), expected(kTailOffset + 77, 100));

  EXPECT_EQ(state_->recordedHostReads().size(), 1);
  EXPECT_EQ(state_->asyncHostReads.load(), 0);
  EXPECT_EQ(counter("cudfTailCacheMisses"), 1);
  EXPECT_EQ(counter("cudfTailCacheHits"), 0);
  EXPECT_EQ(counter("cudfTailCacheForwardedReads"), 0);
  EXPECT_EQ(
      counter("cudfTailCacheServedBytes"),
      static_cast<int64_t>(8 + 1000 + kTailBytes + 100 + 300 + 100));

  // The tail is stored as one file, named from the path, the size and the
  // tail length.
  EXPECT_EQ(
      tailFiles(),
      std::vector<std::string>{
          TailCacheDataSource::cacheFileName(kPath, kFileSize, kTailBytes)});
  EXPECT_EQ(
      std::filesystem::file_size(directoryPath() / tailFiles().front()),
      kTailBytes);
  EXPECT_TRUE(filesWithExtension(".tmp").empty());
}

TEST_F(TailCacheDataSourceTest, readsCrossingOrOutsideTheTailAreForwarded) {
  auto source = wrap(state_);
  std::vector<Request> forwarded;

  // Crossing the tail boundary by one byte: forwarded, and counted as a read
  // the tail could not serve.
  EXPECT_EQ(
      toString(*source->host_read(kTailOffset - 1, 10)),
      expected(kTailOffset - 1, 10));
  forwarded.emplace_back(kTailOffset - 1, 10);
  EXPECT_EQ(counter("cudfTailCacheForwardedReads"), 1);
  // Before the tail: forwarded, not counted.
  EXPECT_EQ(toString(*source->host_read(0, 100)), expected(0, 100));
  forwarded.emplace_back(0, 100);
  std::vector<uint8_t> dst(100);
  EXPECT_EQ(source->host_read(12'345, 100, dst.data()), 100);
  EXPECT_EQ(toString(dst), expected(12'345, 100));
  forwarded.emplace_back(12'345, 100);
  EXPECT_EQ(counter("cudfTailCacheForwardedReads"), 1);
  // Across the end of the file: the delegate clamps; counted.
  EXPECT_EQ(
      toString(*source->host_read(kFileSize - 8, 9)),
      expected(kFileSize - 8, 8));
  forwarded.emplace_back(kFileSize - 8, 9);
  EXPECT_EQ(counter("cudfTailCacheForwardedReads"), 2);
  // At the end of the file: nothing of the tail is covered; not counted.
  EXPECT_EQ(source->host_read(kFileSize, 5, dst.data()), 0);
  forwarded.emplace_back(kFileSize, 5);
  // Empty reads load nothing.
  EXPECT_EQ(source->host_read(kTailOffset + 10, 0)->size(), 0);
  forwarded.emplace_back(kTailOffset + 10, 0);
  EXPECT_EQ(counter("cudfTailCacheForwardedReads"), 2);
  // The asynchronous overloads go to the delegate's asynchronous overloads.
  EXPECT_EQ(
      toString(*source->host_read_async(kTailOffset - 50, 100).get()),
      expected(kTailOffset - 50, 100));
  forwarded.emplace_back(kTailOffset - 50, 100);
  EXPECT_EQ(source->host_read_async(7, 100, dst.data()).get(), 100);
  EXPECT_EQ(toString(dst), expected(7, 100));
  forwarded.emplace_back(7, 100);

  EXPECT_EQ(state_->recordedHostReads(), forwarded);
  EXPECT_EQ(state_->asyncHostReads.load(), 2);
  EXPECT_EQ(counter("cudfTailCacheForwardedReads"), 3);
  // Nothing was cached: no fill, no other counters, no file.
  EXPECT_EQ(counter("cudfTailCacheMisses"), 0);
  EXPECT_EQ(counter("cudfTailCacheHits"), 0);
  EXPECT_EQ(counter("cudfTailCacheServedBytes"), 0);
  EXPECT_TRUE(tailFiles().empty());
}

TEST_F(TailCacheDataSourceTest, deviceReadsAreForwarded) {
  auto source = wrap(state_);
  EXPECT_TRUE(source->supports_device_read());
  EXPECT_TRUE(source->is_device_read_preferred(kDevicePreferredBytes));
  EXPECT_FALSE(source->is_device_read_preferred(kDevicePreferredBytes - 1));

  cuda::stream_ref stream{cudaStream_t{nullptr}};
  std::vector<uint8_t> dst(100);
  // Inside the tail, before it and across the end of the file alike.
  EXPECT_EQ(
      source->device_read_async(kTailOffset + 10, 100, dst.data(), stream)
          .get(),
      100);
  EXPECT_EQ(toString(dst), expected(kTailOffset + 10, 100));
  EXPECT_EQ(source->device_read(5, 100, dst.data(), stream), 100);
  EXPECT_EQ(toString(dst), expected(5, 100));
  auto owned = source->device_read(kFileSize - 100, 100, stream);
  EXPECT_EQ(toString(*owned), expected(kFileSize - 100, 100));
  EXPECT_EQ(source->device_read(kFileSize - 50, 100, dst.data(), stream), 50);

  EXPECT_EQ(
      state_->recordedDeviceReads(),
      (std::vector<Request>{
          {kTailOffset + 10, 100},
          {5, 100},
          {kFileSize - 100, 100},
          {kFileSize - 50, 100}}));
  EXPECT_TRUE(state_->recordedHostReads().empty());
  EXPECT_EQ(counter("cudfTailCacheMisses"), 0);
  EXPECT_EQ(counter("cudfTailCacheHits"), 0);
  EXPECT_EQ(counter("cudfTailCacheForwardedReads"), 0);
  EXPECT_TRUE(tailFiles().empty());
}

TEST_F(TailCacheDataSourceTest, cachedTailIsReusedForTheSamePathAndSizeOnly) {
  const auto fileName =
      TailCacheDataSource::cacheFileName(kPath, kFileSize, kTailBytes);
  {
    auto first = wrap(state_);
    EXPECT_EQ(
        toString(*first->host_read(kFileSize - 8, 8)),
        expected(kFileSize - 8, 8));
  }
  EXPECT_EQ(counter("cudfTailCacheMisses"), 1);
  EXPECT_EQ(tailFiles(), std::vector<std::string>{fileName});

  // A second instance in another process finds the file: no delegate read.
  TailCacheDataSource::clearMemoryCacheForTesting();
  auto second = wrap(state_);
  EXPECT_EQ(
      toString(*second->host_read(kTailOffset + 100, 50)),
      expected(kTailOffset + 100, 50));
  EXPECT_EQ(state_->recordedHostReads().size(), 1);
  EXPECT_EQ(counter("cudfTailCacheHits"), 1);
  EXPECT_EQ(counter("cudfTailCacheMisses"), 1);

  // The same size under another path is another object.
  auto otherPath = wrap(state_, kOtherPath);
  EXPECT_EQ(
      toString(*otherPath->host_read(kFileSize - 8, 8)),
      expected(kFileSize - 8, 8));
  EXPECT_EQ(state_->recordedHostReads().size(), 2);
  EXPECT_EQ(counter("cudfTailCacheMisses"), 2);
  EXPECT_EQ(tailFiles().size(), 2);

  // The same path rewritten with another size never serves the old tail.
  auto rewritten = std::make_shared<SourceState>(kFileSize + 1);
  auto third = wrap(rewritten);
  EXPECT_EQ(
      toString(*third->host_read(kFileSize + 1 - 8, 8)),
      rewritten->data.substr(kFileSize + 1 - 8, 8));
  EXPECT_EQ(
      rewritten->recordedHostReads(),
      (std::vector<Request>{{kFileSize + 1 - kTailBytes, kTailBytes}}));
  EXPECT_EQ(counter("cudfTailCacheMisses"), 3);
  EXPECT_EQ(tailFiles().size(), 3);
  EXPECT_NE(
      TailCacheDataSource::cacheFileName(kPath, kFileSize + 1, kTailBytes),
      fileName);

  // A file that does not hold the whole tail is ignored and rewritten.
  TailCacheDataSource::clearMemoryCacheForTesting();
  const auto file = directoryPath() / fileName;
  std::filesystem::resize_file(file, kTailBytes - 1);
  auto fourth = wrap(state_);
  EXPECT_EQ(
      toString(*fourth->host_read(kFileSize - 8, 8)),
      expected(kFileSize - 8, 8));
  EXPECT_EQ(state_->recordedHostReads().size(), 3);
  EXPECT_EQ(counter("cudfTailCacheMisses"), 4);
  EXPECT_EQ(std::filesystem::file_size(file), kTailBytes);

  // The tails a process loaded stay in memory: the file is not needed again.
  std::filesystem::remove(file);
  auto fifth = wrap(state_);
  EXPECT_EQ(
      toString(*fifth->host_read(kFileSize - 8, 8)),
      expected(kFileSize - 8, 8));
  EXPECT_EQ(state_->recordedHostReads().size(), 3);
  EXPECT_EQ(counter("cudfTailCacheHits"), 2);
  EXPECT_FALSE(std::filesystem::exists(file));
}

TEST_F(TailCacheDataSourceTest, modificationTimeIsPartOfTheKey) {
  constexpr int64_t kModified = 1'700'000'000'000;
  auto withTime = options();
  withTime.modificationTime = kModified;
  const auto fileName = TailCacheDataSource::cacheFileName(
      kPath, kFileSize, kTailBytes, kModified);
  EXPECT_NE(
      fileName,
      TailCacheDataSource::cacheFileName(kPath, kFileSize, kTailBytes));
  EXPECT_NE(fileName.find("-1700000000000.tail"), std::string::npos);

  auto first = wrap(state_, withTime);
  EXPECT_EQ(
      toString(*first->host_read(kFileSize - 8, 8)),
      expected(kFileSize - 8, 8));
  EXPECT_EQ(counter("cudfTailCacheMisses"), 1);
  EXPECT_EQ(tailFiles(), std::vector<std::string>{fileName});

  // The same path, size and modification time is the same object, in this
  // process and, with the memory map cleared, in another.
  TailCacheDataSource::clearMemoryCacheForTesting();
  auto same = wrap(state_, withTime);
  EXPECT_EQ(
      toString(*same->host_read(kTailOffset, 100)), expected(kTailOffset, 100));
  EXPECT_EQ(counter("cudfTailCacheHits"), 1);
  EXPECT_EQ(state_->recordedHostReads().size(), 1);

  // The same path and size rewritten at another time is a new key.
  auto rewritten = options();
  rewritten.modificationTime = kModified + 1;
  auto later = wrap(state_, rewritten);
  EXPECT_EQ(
      toString(*later->host_read(kFileSize - 8, 8)),
      expected(kFileSize - 8, 8));
  EXPECT_EQ(counter("cudfTailCacheMisses"), 2);
  EXPECT_EQ(state_->recordedHostReads().size(), 2);
  EXPECT_EQ(tailFiles().size(), 2);

  // A split without a modification time keeps the name without one.
  auto untimed = wrap(state_);
  EXPECT_EQ(
      toString(*untimed->host_read(kFileSize - 8, 8)),
      expected(kFileSize - 8, 8));
  EXPECT_EQ(counter("cudfTailCacheMisses"), 3);
  EXPECT_EQ(tailFiles().size(), 3);
  EXPECT_TRUE(
      std::filesystem::exists(
          directoryPath() /
          TailCacheDataSource::cacheFileName(kPath, kFileSize, kTailBytes)));
}

TEST_F(TailCacheDataSourceTest, fileSmallerThanTheTailIsCachedWhole) {
  auto small = std::make_shared<SourceState>(1000);
  auto source = wrap(small);
  auto& cache = dynamic_cast<TailCacheDataSource&>(*source);
  EXPECT_EQ(cache.tailOffset(), 0);
  EXPECT_EQ(cache.tailLength(), 1000);

  EXPECT_EQ(toString(*source->host_read(0, 1000)), small->data);
  EXPECT_EQ(small->recordedHostReads(), (std::vector<Request>{{0, 1000}}));
  EXPECT_EQ(toString(*source->host_read(10, 20)), small->data.substr(10, 20));
  EXPECT_EQ(small->recordedHostReads().size(), 1);
  // Across the end of the file: forwarded and clamped by the delegate.
  EXPECT_EQ(source->host_read(990, 20)->size(), 10);
  EXPECT_EQ(small->recordedHostReads().size(), 2);
  EXPECT_EQ(counter("cudfTailCacheForwardedReads"), 1);
  EXPECT_EQ(
      tailFiles(),
      std::vector<std::string>{
          TailCacheDataSource::cacheFileName(kPath, 1000, 1000)});
}

TEST_F(TailCacheDataSourceTest, servedBuffersAreAlignedLikeFreshAllocations) {
  // Views into the tail start at the requested offset; one that would start
  // at an unaligned address is copied, so that cuDF's struct reads at the end
  // of its speculative buffer are as aligned as with its own buffers.
  auto source = wrap(state_);
  for (const size_t offset :
       {kTailOffset,
        kTailOffset + 1,
        kTailOffset + 3,
        kTailOffset + 16,
        kTailOffset + 4093,
        kFileSize - 8,
        kFileSize - 13}) {
    const size_t size = std::min<size_t>(100, kFileSize - offset);
    auto buffer = source->host_read(offset, size);
    EXPECT_TRUE(isAligned(*buffer)) << "offset " << offset;
    EXPECT_EQ(toString(*buffer), expected(offset, size)) << "offset " << offset;
  }
  EXPECT_EQ(state_->recordedHostReads().size(), 1);

  // A file shorter than the tail whose length is not a multiple of the
  // alignment: cuDF's speculative read of a short file.
  constexpr size_t kShort = 1001;
  auto small = std::make_shared<SourceState>(kShort);
  auto shortSource = wrap(small, kOtherPath);
  for (const size_t size : {kShort, size_t{64}, size_t{8}}) {
    auto buffer = shortSource->host_read(kShort - size, size);
    EXPECT_TRUE(isAligned(*buffer)) << "size " << size;
    EXPECT_EQ(toString(*buffer), small->data.substr(kShort - size, size));
  }
  EXPECT_EQ(small->recordedHostReads(), (std::vector<Request>{{0, kShort}}));
}

TEST_F(TailCacheDataSourceTest, servedBufferOutlivesTheDataSource) {
  auto source = wrap(state_);
  auto buffer = source->host_read(kTailOffset + 16, 1000);
  auto trailer = source->host_read(kFileSize - 8, 8);
  source.reset();
  TailCacheDataSource::clearMemoryCacheForTesting();
  EXPECT_EQ(toString(*buffer), expected(kTailOffset + 16, 1000));
  EXPECT_EQ(toString(*trailer), expected(kFileSize - 8, 8));
}

TEST_F(TailCacheDataSourceTest, concurrentTailReadsFillOnce) {
  auto source = wrap(state_);
  constexpr size_t kThreads = 8;
  constexpr size_t kReadsPerThread = 32;
  std::atomic<size_t> mismatches{0};
  std::vector<std::thread> threads;
  for (size_t t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      for (size_t i = 0; i < kReadsPerThread; ++i) {
        const size_t offset =
            kTailOffset + (t * 977 + i * 131) % (kTailBytes - 512);
        const size_t size = 1 + (t + i) % 512;
        if (toString(*source->host_read(offset, size)) !=
            expected(offset, size)) {
          ++mismatches;
        }
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  EXPECT_EQ(mismatches.load(), 0);
  EXPECT_EQ(
      state_->recordedHostReads(),
      (std::vector<Request>{{kTailOffset, kTailBytes}}));
  EXPECT_EQ(counter("cudfTailCacheMisses"), 1);
  EXPECT_EQ(counter("cudfTailCacheHits"), 0);
}

TEST_F(TailCacheDataSourceTest, concurrentInstancesOfOneFileAgree) {
  // Two splits of one file opened at the same instant, as two drivers do:
  // each may fill the cache once, every read is exact, one file results.
  constexpr size_t kInstances = 4;
  constexpr size_t kReadsPerInstance = 64;
  std::vector<std::unique_ptr<cudf::io::datasource>> sources;
  for (size_t i = 0; i < kInstances; ++i) {
    sources.push_back(wrap(state_));
  }
  std::atomic<size_t> mismatches{0};
  std::vector<std::thread> threads;
  for (size_t t = 0; t < kInstances; ++t) {
    threads.emplace_back([&, t] {
      for (size_t i = 0; i < kReadsPerInstance; ++i) {
        const size_t offset = kTailOffset + (t * 4099 + i * 257) % kTailBytes;
        const size_t size = std::min<size_t>(1 + i, kFileSize - offset);
        if (toString(*sources[t]->host_read(offset, size)) !=
            expected(offset, size)) {
          ++mismatches;
        }
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  EXPECT_EQ(mismatches.load(), 0);
  const auto reads = state_->recordedHostReads();
  EXPECT_GE(reads.size(), 1);
  EXPECT_LE(reads.size(), kInstances);
  for (const auto& read : reads) {
    EXPECT_EQ(read, Request(kTailOffset, kTailBytes));
  }
  EXPECT_EQ(counter("cudfTailCacheMisses"), static_cast<int64_t>(reads.size()));
  EXPECT_EQ(
      counter("cudfTailCacheMisses") + counter("cudfTailCacheHits"),
      static_cast<int64_t>(kInstances));
  EXPECT_EQ(tailFiles().size(), 1);
  EXPECT_TRUE(filesWithExtension(".tmp").empty());
}

TEST_F(TailCacheDataSourceTest, memoryCacheIsBoundedInBytes) {
  // Room for two tails in memory: after a third the oldest is dropped and,
  // with the directory emptied, read from the delegate again.
  auto bounded = options();
  bounded.memoryCacheBytes = 2 * kTailBytes;
  const char* kThirdPath = "s3a://bucket/warehouse/table/part-00002.parquet";
  auto first = wrap(state_, bounded, kPath);
  auto second = wrap(state_, bounded, kOtherPath);
  auto third = wrap(state_, bounded, kThirdPath);
  for (auto* source : {&first, &second, &third}) {
    EXPECT_EQ(
        toString(*(*source)->host_read(kFileSize - 8, 8)),
        expected(kFileSize - 8, 8));
  }
  EXPECT_EQ(counter("cudfTailCacheMisses"), 3);
  EXPECT_EQ(tailFiles().size(), 3);
  for (const auto& name : tailFiles()) {
    std::filesystem::remove(directoryPath() / name);
  }

  auto firstAgain = wrap(state_, bounded, kPath);
  EXPECT_EQ(
      toString(*firstAgain->host_read(kFileSize - 8, 8)),
      expected(kFileSize - 8, 8));
  EXPECT_EQ(counter("cudfTailCacheMisses"), 4);
  EXPECT_EQ(state_->recordedHostReads().size(), 4);

  auto thirdAgain = wrap(state_, bounded, kThirdPath);
  EXPECT_EQ(
      toString(*thirdAgain->host_read(kFileSize - 8, 8)),
      expected(kFileSize - 8, 8));
  // The second tail was the oldest when the first was put back.
  auto secondAgain = wrap(state_, bounded, kOtherPath);
  EXPECT_EQ(
      toString(*secondAgain->host_read(kFileSize - 8, 8)),
      expected(kFileSize - 8, 8));
  EXPECT_EQ(counter("cudfTailCacheHits"), 1);
  EXPECT_EQ(counter("cudfTailCacheMisses"), 5);
  EXPECT_EQ(state_->recordedHostReads().size(), 5);
}

TEST_F(TailCacheDataSourceTest, unwritableDirectoryServesFromMemoryOnly) {
  // The cache directory cannot be created: a regular file is in its way.
  const auto blocker = directoryPath() / "blocker";
  std::ofstream(blocker) << "not a directory";
  auto unwritable = options();
  unwritable.directory = (blocker / "tails").string();

  auto source = wrap(state_, unwritable);
  EXPECT_EQ(
      toString(*source->host_read(kFileSize - 8, 8)),
      expected(kFileSize - 8, 8));
  EXPECT_EQ(
      toString(*source->host_read(kTailOffset, 100)),
      expected(kTailOffset, 100));
  EXPECT_EQ(
      state_->recordedHostReads(),
      (std::vector<Request>{{kTailOffset, kTailBytes}}));
  EXPECT_EQ(counter("cudfTailCacheMisses"), 1);
  EXPECT_EQ(counter("cudfTailCacheHits"), 0);
  EXPECT_EQ(counter("cudfTailCacheServedBytes"), 108);
  std::error_code ec;
  EXPECT_FALSE(std::filesystem::exists(blocker / "tails", ec));
  EXPECT_TRUE(std::filesystem::is_regular_file(blocker));

  // The tail stays in memory for the next instance of this process.
  auto second = wrap(state_, unwritable);
  EXPECT_EQ(
      toString(*second->host_read(kFileSize - 100, 100)),
      expected(kFileSize - 100, 100));
  EXPECT_EQ(counter("cudfTailCacheHits"), 1);
  EXPECT_EQ(state_->recordedHostReads().size(), 1);

  // Nothing was left behind next to the blocker.
  EXPECT_EQ(
      std::distance(
          std::filesystem::directory_iterator(directoryPath()),
          std::filesystem::directory_iterator()),
      1);
}

TEST_F(TailCacheDataSourceTest, maxFilesEvictionRemovesTheOldestFiles) {
  using namespace std::chrono_literals;
  const auto dir = directoryPath();
  // Six stale tails, oldest first, and a file that is not a tail.
  const auto now = std::filesystem::file_time_type::clock::now();
  for (int i = 0; i < 6; ++i) {
    const auto stale = dir / ("stale-" + std::to_string(i) + ".tail");
    std::ofstream(stale, std::ios::binary) << "stale";
    std::filesystem::last_write_time(stale, now - 60min + i * 1min);
  }
  std::ofstream(dir / "other.txt") << "kept";

  // A cap of 4 with a scan on every miss: the scan finds 7 tails and removes
  // the 4 oldest, down to 90% of the cap.
  auto source = wrap(
      state_, options(kTailBytes, /*maxFiles=*/4, /*evictionCheckInterval=*/1));
  EXPECT_EQ(
      toString(*source->host_read(kFileSize - 8, 8)),
      expected(kFileSize - 8, 8));
  EXPECT_EQ(
      tailFiles(),
      (std::vector<std::string>{
          TailCacheDataSource::cacheFileName(kPath, kFileSize, kTailBytes),
          "stale-4.tail",
          "stale-5.tail"}));
  EXPECT_TRUE(std::filesystem::exists(dir / "other.txt"));

  // A miss whose scan finds the directory within the cap removes nothing.
  auto another = wrap(
      state_,
      options(kTailBytes, /*maxFiles=*/4, /*evictionCheckInterval=*/1),
      kOtherPath);
  EXPECT_EQ(
      toString(*another->host_read(kFileSize - 8, 8)),
      expected(kFileSize - 8, 8));
  EXPECT_EQ(counter("cudfTailCacheMisses"), 2);
  EXPECT_EQ(tailFiles().size(), 4);
  EXPECT_TRUE(std::filesystem::exists(dir / "other.txt"));
}

TEST_F(TailCacheDataSourceTest, staleTemporaryFilesAreSwept) {
  using namespace std::chrono_literals;
  const auto dir = directoryPath();
  // A temporary file of a writer that died an hour ago, and one of a writer
  // that is still at work.
  const auto now = std::filesystem::file_time_type::clock::now();
  const auto stale = dir / ".dead-writer.tail.4242.7.tmp";
  std::ofstream(stale, std::ios::binary) << "partial";
  std::filesystem::last_write_time(stale, now - 60min);
  const auto fresh = dir / ".live-writer.tail.4243.1.tmp";
  std::ofstream(fresh, std::ios::binary) << "partial";
  std::ofstream(dir / "other.tmp.txt") << "kept";

  auto source = wrap(
      state_,
      options(kTailBytes, /*maxFiles=*/65536, /*evictionCheckInterval=*/1));
  EXPECT_EQ(
      toString(*source->host_read(kFileSize - 8, 8)),
      expected(kFileSize - 8, 8));
  EXPECT_FALSE(std::filesystem::exists(stale));
  EXPECT_TRUE(std::filesystem::exists(fresh));
  EXPECT_TRUE(std::filesystem::exists(dir / "other.tmp.txt"));
  EXPECT_EQ(tailFiles().size(), 1);
}

// The wrapper over cuDF's own file datasource, as the split reader uses it
// over the KvikIO source of an object store.
TEST_F(TailCacheDataSourceTest, wrapsCudfFileDatasource) {
  constexpr size_t kBytes = 200'000;
  const auto data = SourceState::pattern(kBytes);
  const auto path = (directoryPath() / "data.bin").string();
  {
    std::ofstream out(path, std::ios::binary);
    out.write(data.data(), data.size());
  }
  const TailCacheOptions cacheOptions{
      .directory = (directoryPath() / "tails").string(),
      .tailBytes = kTailBytes};
  const size_t tailOffset = kBytes - kTailBytes;

  auto source = maybeTailCacheDataSource(
      cudf::io::datasource::create(path), path, cacheOptions, stats_);
  EXPECT_EQ(source->size(), kBytes);
  EXPECT_EQ(
      toString(*source->host_read(kBytes - 8, 8)), data.substr(kBytes - 8, 8));
  EXPECT_EQ(
      toString(*source->host_read(tailOffset, 1000)),
      data.substr(tailOffset, 1000));
  EXPECT_EQ(toString(*source->host_read(0, 1000)), data.substr(0, 1000));
  EXPECT_EQ(
      toString(*source->host_read(tailOffset - 10, 20)),
      data.substr(tailOffset - 10, 20));
  EXPECT_EQ(counter("cudfTailCacheMisses"), 1);
  EXPECT_EQ(counter("cudfTailCacheServedBytes"), 8 + 1000);
  EXPECT_EQ(counter("cudfTailCacheForwardedReads"), 1);

  // The directory did not exist: it is created, and holds the tail.
  const auto file = std::filesystem::path(cacheOptions.directory) /
      TailCacheDataSource::cacheFileName(path, kBytes, kTailBytes);
  ASSERT_TRUE(std::filesystem::exists(file));
  EXPECT_EQ(std::filesystem::file_size(file), kTailBytes);
  std::string cached(kTailBytes, '\0');
  std::ifstream(file, std::ios::binary).read(cached.data(), cached.size());
  EXPECT_EQ(cached, data.substr(tailOffset, kTailBytes));

  TailCacheDataSource::clearMemoryCacheForTesting();
  auto second = maybeTailCacheDataSource(
      cudf::io::datasource::create(path), path, cacheOptions, stats_);
  EXPECT_EQ(
      toString(*second->host_read(kBytes - 100, 100)),
      data.substr(kBytes - 100, 100));
  EXPECT_EQ(counter("cudfTailCacheHits"), 1);
  EXPECT_EQ(counter("cudfTailCacheMisses"), 1);
}

} // namespace
} // namespace facebook::velox::cudf_velox::connector::hive
