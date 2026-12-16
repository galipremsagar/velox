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

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/exec/CudfConversion.h"
#include "velox/experimental/cudf/exec/CudfPrestoOutput.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/ToCudf.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/compression/Compression.h"
#include "velox/core/QueryCtx.h"
#include "velox/exec/DefaultOutputBufferManager.h"
#include "velox/exec/HashPartitionFunction.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/RoundRobinPartitionFunction.h"
#include "velox/exec/SerializedPage.h"
#include "velox/exec/Task.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/exec/tests/utils/QueryAssertions.h"
#include "velox/serializers/PrestoHeader.h"
#include "velox/serializers/PrestoSerializer.h"
#include "velox/serializers/PrestoSerializerSerializationUtils.h"
#include "velox/vector/VectorStream.h"

#include <cudf/types.hpp>
#include <cudf/utilities/pinned_memory.hpp>

#include <rmm/aligned.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <fmt/format.h>
#include <folly/ScopeGuard.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <exception>
#include <functional>
#include <random>
#include <set>
#include <thread>

using namespace facebook::velox;
using namespace facebook::velox::exec;
using namespace facebook::velox::exec::test;
using facebook::velox::test::assertEqualVectors;

namespace {

// Converts GPU batches per input vector instead of accumulating 100k rows.
const std::unordered_map<std::string, std::string> kPerBatchGpuInput{
    {cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "1"}};

// Patch 150: the input a partitioned output gathers before a partition pass.
const char* const kPendingBytes =
    cudf_velox::CudfConfig::kCudfPrestoOutputPartitionPendingBytes;

/// A pinned memory resource that counts the live allocations of the resource
/// it forwards to. Copies share the count, as a resource_ref may copy it.
class CountingPinnedResource {
 public:
  explicit CountingPinnedResource(rmm::host_device_async_resource_ref upstream)
      : upstream_(upstream), live_(std::make_shared<std::atomic<int64_t>>(0)) {}

  void* allocate_sync(
      size_t bytes,
      size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) {
    ++*live_;
    return upstream_.allocate_sync(bytes, alignment);
  }

  void deallocate_sync(
      void* ptr,
      size_t bytes,
      size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept {
    --*live_;
    upstream_.deallocate_sync(ptr, bytes, alignment);
  }

  void* allocate(
      cuda::stream_ref stream,
      size_t bytes,
      size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) {
    ++*live_;
    return upstream_.allocate(stream, bytes, alignment);
  }

  void deallocate(
      cuda::stream_ref stream,
      void* ptr,
      size_t bytes,
      size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept {
    --*live_;
    upstream_.deallocate(stream, ptr, bytes, alignment);
  }

  bool operator==(const CountingPinnedResource& other) const noexcept {
    return live_ == other.live_;
  }

  bool operator!=(const CountingPinnedResource& other) const noexcept {
    return live_ != other.live_;
  }

  int64_t live() const {
    return live_->load();
  }

  friend void get_property(
      const CountingPinnedResource&,
      cuda::mr::device_accessible) noexcept {}

  friend void get_property(
      const CountingPinnedResource&,
      cuda::mr::host_accessible) noexcept {}

 private:
  rmm::host_device_async_resource_ref upstream_;
  std::shared_ptr<std::atomic<int64_t>> live_;
};

class PrestoOutputTest : public OperatorTestBase {
 protected:
  void SetUp() override {
    OperatorTestBase::SetUp();
    // Patch 150: while the device is low on memory a partitioned output runs
    // its partition passes early and holds no rows back, which would change
    // the pass, page and balance counts these tests assert on a loaded test
    // GPU. Pinned to "not low"; the pressure test sets "low" itself.
    cudf_velox::setDeviceMemoryLowForTesting(false);
    savedCpuFallback_ = cudf_velox::CudfConfig::getInstance().allowCpuFallback;
    savedTimestampUnit_ = cudf_velox::CudfConfig::getInstance().timestampUnit;
    cudf_velox::CudfConfig::getInstance().allowCpuFallback = false;
    cudf_velox::registerCudf();
  }

  void TearDown() override {
    bufferManager_->setListenerFactory(nullptr);
    cudf_velox::setDeviceMemoryLowForTesting(std::nullopt);
    cudf_velox::unregisterCudf();
    cudf_velox::CudfConfig::getInstance().allowCpuFallback = savedCpuFallback_;
    cudf_velox::CudfConfig::getInstance().timestampUnit = savedTimestampUnit_;
    OperatorTestBase::TearDown();
  }

  struct Destination {
    // The pages of the destination, deserialized with the Presto serde.
    std::vector<RowVectorPtr> pages;
    // The bytes of every page.
    std::vector<std::string> pageBytes;

    size_t numRows() const {
      size_t rows = 0;
      for (const auto& page : pages) {
        rows += page->size();
      }
      return rows;
    }

    serializer::presto::detail::PrestoHeader header(size_t page) const {
      std::string_view bytes(pageBytes.at(page));
      auto header = serializer::presto::detail::PrestoHeader::read(&bytes);
      VELOX_CHECK(header.has_value());
      return *header;
    }
  };

  struct Run {
    std::shared_ptr<Task> task;
    std::vector<Destination> destinations;

    // Destination 0.
    const std::vector<RowVectorPtr>& pages() const {
      return destinations.at(0).pages;
    }

    size_t numRows() const {
      return destinations.at(0).numRows();
    }
  };

  /// Task ids are unique within the process: Task::terminate() removes the
  /// output buffer of its id after the task finished, which would remove the
  /// buffer of a later task that reused the id.
  std::shared_ptr<Task> makeTask(
      const core::PlanNodePtr& plan,
      std::unordered_map<std::string, std::string> config) {
    static std::atomic<int> taskCounter{0};
    return Task::create(
        fmt::format("local://presto-output-test-{}", ++taskCounter),
        core::PlanFragment{plan},
        0,
        core::QueryCtx::create(
            executor_.get(), core::QueryConfig(std::move(config))),
        Task::ExecutionMode::kParallel);
  }

  /// Runs 'plan' as a task with 'numDrivers' drivers, then drains the pages
  /// of every destination and deserializes them when the node uses the Presto
  /// serde. A broadcast output gets 'numDestinations' destinations. Draining
  /// starts after 'drainDelay_'.
  Run execute(
      const core::PlanNodePtr& plan,
      std::unordered_map<std::string, std::string> config = {},
      int numDestinations = 1,
      int numDrivers = 1) {
    // The deserializer needs the LZ4 codec for the pages the CPU serializer
    // compresses under an LZ4 shuffle compression and for the pages the GPU
    // compresses under cudf.presto_output_compression=lz4; it leaves
    // uncompressed pages alone either way.
    auto compression = common::CompressionKind::CompressionKind_NONE;
    if (config.count(core::QueryConfig::kShuffleCompressionKind)) {
      compression = common::stringToCompressionKind(
          config.at(core::QueryConfig::kShuffleCompressionKind));
    } else if (
        config.count(cudf_velox::CudfConfig::kCudfPrestoOutputCompression) &&
        config.at(cudf_velox::CudfConfig::kCudfPrestoOutputCompression) ==
            "lz4") {
      compression = common::CompressionKind::CompressionKind_LZ4;
    }
    Run run;
    run.task = makeTask(plan, std::move(config));
    const auto& taskId = run.task->taskId();
    run.task->start(numDrivers);
    const auto outputNode =
        std::dynamic_pointer_cast<const core::PartitionedOutputNode>(plan);
    if (outputNode->isBroadcast()) {
      bufferManager_->updateOutputBuffers(taskId, numDestinations, true);
    }
    const bool isPresto = outputNode->serdeKind() ==
        VectorSerde::kindName(VectorSerde::Kind::kPresto);
    std::this_thread::sleep_for(drainDelay_);

    serializer::presto::PrestoVectorSerde::PrestoOptions options;
    options.compressionKind = compression;
    const auto rowType = asRowType(plan->outputType());
    auto drained = drainAll(
        *run.task,
        numDestinations,
        outputNode->isPartitioned() && numDestinations > 1);
    for (int destination = 0; destination < numDestinations; ++destination) {
      Destination result;
      for (auto& iobuf : drained[destination]) {
        iobuf->coalesce();
        result.pageBytes.emplace_back(
            reinterpret_cast<const char*>(iobuf->data()), iobuf->length());
        if (!isPresto) {
          continue;
        }
        result.pages.push_back(deserialize(std::move(iobuf), rowType, options));
      }
      run.destinations.push_back(std::move(result));
    }
    EXPECT_TRUE(waitForTaskCompletion(run.task.get(), 10'000'000))
        << run.task->taskId();
    return run;
  }

  RowVectorPtr deserialize(
      std::unique_ptr<folly::IOBuf> iobuf,
      const RowTypePtr& rowType,
      const serializer::presto::PrestoVectorSerde::PrestoOptions& options) {
    PrestoSerializedPage page(std::move(iobuf));
    auto stream = page.prepareStreamForDeserialize();
    RowVectorPtr vector;
    getNamedVectorSerde("Presto")->deserialize(
        stream.get(), pool(), rowType, &vector, &options);
    return vector;
  }

  std::vector<std::unique_ptr<folly::IOBuf>>
  getData(const Task& task, int destination, int64_t sequence) {
    auto [promise, semiFuture] = folly::makePromiseContract<
        std::vector<std::unique_ptr<folly::IOBuf>>>();
    const bool found = bufferManager_->getData(
        task.taskId(),
        destination,
        kMaxBytesPerFetch,
        sequence,
        [result = std::make_shared<
             folly::Promise<std::vector<std::unique_ptr<folly::IOBuf>>>>(
             std::move(promise))](
            std::vector<std::unique_ptr<folly::IOBuf>> pages,
            int64_t /*inSequence*/,
            std::vector<int64_t> /*remainingBytes*/) {
          result->setValue(std::move(pages));
        });
    VELOX_CHECK(
        found,
        "No output buffer for {} in state {}: {}",
        task.taskId(),
        taskStateString(task.state()),
        task.errorMessage());
    auto future = std::move(semiFuture).via(executor_.get());
    future.wait(std::chrono::seconds{30});
    VELOX_CHECK(future.isReady(), "Timed out waiting for output pages");
    return std::move(future).value();
  }

  std::vector<std::unique_ptr<folly::IOBuf>> drain(
      const Task& task,
      int destination) {
    std::vector<std::unique_ptr<folly::IOBuf>> result;
    for (;;) {
      auto pages = getData(task, destination, result.size());
      for (auto& page : pages) {
        if (page == nullptr) {
          bufferManager_->deleteResults(task.taskId(), destination);
          return result;
        }
        result.push_back(std::move(page));
      }
    }
  }

  /// Drains every destination of 'task'. With 'concurrently' each destination
  /// is drained on a thread of its own: the producer of a partitioned output
  /// blocks once the buffer is full of pages of destinations nobody fetches,
  /// so draining them one after the other would wait forever for the end of
  /// the first.
  std::vector<std::vector<std::unique_ptr<folly::IOBuf>>>
  drainAll(const Task& task, int numDestinations, bool concurrently) {
    std::vector<std::vector<std::unique_ptr<folly::IOBuf>>> pages(
        numDestinations);
    if (!concurrently) {
      for (int destination = 0; destination < numDestinations; ++destination) {
        pages[destination] = drain(task, destination);
      }
      return pages;
    }
    std::vector<std::exception_ptr> errors(numDestinations);
    std::vector<std::thread> threads;
    threads.reserve(numDestinations);
    for (int destination = 0; destination < numDestinations; ++destination) {
      threads.emplace_back([&, destination] {
        try {
          pages[destination] = drain(task, destination);
        } catch (...) {
          errors[destination] = std::current_exception();
        }
      });
    }
    for (auto& thread : threads) {
      thread.join();
    }
    for (const auto& error : errors) {
      if (error != nullptr) {
        std::rethrow_exception(error);
      }
    }
    return pages;
  }

  RowVectorPtr concat(const std::vector<RowVectorPtr>& vectors) {
    VELOX_CHECK(!vectors.empty());
    vector_size_t total = 0;
    for (const auto& vector : vectors) {
      total += vector->size();
    }
    auto result =
        BaseVector::create<RowVector>(vectors.front()->type(), total, pool());
    vector_size_t offset = 0;
    for (const auto& vector : vectors) {
      result->copy(vector.get(), offset, 0, vector->size());
      offset += vector->size();
    }
    return result;
  }

  std::set<std::string> operatorTypes(
      const Task& task,
      const core::PlanNodeId& nodeId) {
    const auto planStats = toPlanStats(task.taskStats());
    std::set<std::string> types;
    for (const auto& [type, stats] : planStats.at(nodeId).operatorStats) {
      types.insert(type);
    }
    return types;
  }

  /// All input columns projected as they are: a GPU operator that keeps the
  /// rows, so that the CPU baseline also converts the batches through cuDF.
  static PlanBuilder& passThrough(PlanBuilder& builder) {
    return builder.project(builder.planNode()->outputType()->names());
  }

  /// Rows of every flat Presto type, with nulls in every column when
  /// 'withNulls'. Timestamps are whole milliseconds, which the Presto serde
  /// carries exactly.
  RowVectorPtr makeFlatRows(vector_size_t size, int seed, bool withNulls) {
    auto nulls = [&](int n) -> std::function<bool(vector_size_t)> {
      if (!withNulls) {
        return nullptr;
      }
      return nullEvery(n, seed % n);
    };
    return makeRowVector(
        {"b",
         "t",
         "s",
         "i",
         "l",
         "r",
         "d",
         "v",
         "vb",
         "ts",
         "dt",
         "sd",
         "ld",
         "iv"},
        {
            makeFlatVector<bool>(
                size,
                [&](auto row) { return (row + seed) % 3 == 0; },
                nulls(2)),
            makeFlatVector<int8_t>(
                size, [&](auto row) { return row * 7 + seed; }, nulls(3)),
            makeFlatVector<int16_t>(
                size, [&](auto row) { return row * 31 - seed; }, nulls(5)),
            makeFlatVector<int32_t>(
                size,
                [&](auto row) { return row * 1001 - 500 * seed; },
                nulls(7)),
            makeFlatVector<int64_t>(
                size,
                [&](auto row) { return row * 1'000'000'007LL - seed; },
                nulls(11)),
            makeFlatVector<float>(
                size, [&](auto row) { return row * 0.5f - seed; }, nulls(13)),
            makeFlatVector<double>(
                size, [&](auto row) { return row * 1e-3 + seed; }, nulls(17)),
            makeFlatVector<StringView>(
                size,
                [&](auto row) {
                  // Inline and long strings, and empty strings.
                  if ((row + seed) % 4 == 0) {
                    return StringView();
                  }
                  stringBuffer_ = fmt::format(
                      "{}-{}-{}",
                      row,
                      seed,
                      std::string((row + seed) % 29, 'x'));
                  return StringView(stringBuffer_);
                },
                nulls(4)),
            makeFlatVector<StringView>(
                size,
                [&](auto row) {
                  stringBuffer_ = fmt::format("{:02x}{}", row % 256, seed);
                  return StringView(stringBuffer_);
                },
                nulls(6),
                VARBINARY()),
            makeFlatVector<Timestamp>(
                size,
                [&](auto row) {
                  return Timestamp::fromMillis(
                      (row - size / 2) * 86'400'123LL + seed);
                },
                nulls(8)),
            makeFlatVector<int32_t>(
                size,
                [&](auto row) { return row - 10'000 + seed; },
                nulls(9),
                DATE()),
            makeFlatVector<int64_t>(
                size,
                [&](auto row) { return (row - size / 3) * 12'345LL + seed; },
                nulls(10),
                DECIMAL(10, 2)),
            makeFlatVector<int128_t>(
                size,
                [&](auto row) {
                  return (static_cast<int128_t>(row - size / 2) << 70) +
                      row * 99'999LL - seed;
                },
                nulls(12),
                DECIMAL(30, 5)),
            makeFlatVector<int64_t>(
                size,
                [&](auto row) { return row * 3'600'000LL - seed; },
                nulls(14),
                INTERVAL_DAY_TIME()),
        });
  }

  /// Rows that LZ4 compresses well: runs of equal values and strings from a
  /// small vocabulary, with nulls in every column when 'withNulls'.
  RowVectorPtr
  makeCompressibleRows(vector_size_t size, int seed, bool withNulls) {
    static const std::vector<std::string> kWords = {
        "alpha", "beta", "gamma", "delta", "epsilon"};
    auto nulls = [&](int n) -> std::function<bool(vector_size_t)> {
      return withNulls ? nullEvery(n, seed % n) : nullptr;
    };
    return makeRowVector(
        {"l", "i", "v", "d"},
        {
            makeFlatVector<int64_t>(
                size,
                [&](auto row) { return (row / 64) * 7 + seed; },
                nulls(5)),
            makeFlatVector<int32_t>(
                size, [&](auto row) { return row % 16; }, nulls(3)),
            makeFlatVector<StringView>(
                size,
                [&](auto row) {
                  stringBuffer_ = fmt::format(
                      "{}-{}-{}", kWords[row % 5], row / 1'000, seed);
                  return StringView(stringBuffer_);
                },
                nulls(7)),
            makeFlatVector<double>(
                size, [&](auto row) { return (row / 128) * 0.25; }, nulls(11)),
        });
  }

  /// Rows of pseudo-random bytes, which LZ4 cannot shrink.
  RowVectorPtr makeIncompressibleRows(vector_size_t size, uint64_t seed) {
    std::mt19937_64 random(seed);
    return makeRowVector({makeFlatVector<StringView>(
        size,
        [&](auto /*row*/) {
          stringBuffer_.resize(48);
          for (size_t i = 0; i < stringBuffer_.size(); i += sizeof(uint64_t)) {
            const uint64_t bits = random();
            std::memcpy(&stringBuffer_[i], &bits, sizeof(bits));
          }
          return StringView(stringBuffer_);
        },
        nullptr,
        VARBINARY())});
  }

  static std::unordered_map<std::string, std::string> lz4Config(
      int64_t pageBytes) {
    // Patch 95: GPU LZ4 pages need a consumer that decodes LZ4, i.e. an LZ4
    // shuffle compression; under NONE the operator writes uncompressed pages.
    return {
        {cudf_velox::CudfConfig::kCudfPrestoOutputCompression, "lz4"},
        {core::QueryConfig::kShuffleCompressionKind, "lz4"},
        {cudf_velox::CudfConfig::kCudfPrestoOutputLz4PageBytes,
         std::to_string(pageBytes)}};
  }

  /// Checks that the GPU pages of 'plan' hold the rows the CPU path serializes
  /// for the same plan, and returns the GPU run. When both produce one page of
  /// a multiple of 8 rows, the pages must be the same bytes; with other row
  /// counts the CPU path leaves the pad bits of the null bitmaps unspecified.
  Run assertSameRowsAsCpuPath(
      const core::PlanNodePtr& plan,
      const core::PlanNodeId& outputId,
      std::unordered_map<std::string, std::string> config = {}) {
    auto gpu = execute(plan, config);
    EXPECT_EQ(
        operatorTypes(*gpu.task, outputId),
        std::set<std::string>{"CudfPrestoOutput"});

    config[cudf_velox::CudfConfig::kCudfPrestoOutputEnabled] = "false";
    auto cpu = execute(plan, config);
    EXPECT_EQ(
        operatorTypes(*cpu.task, outputId),
        std::set<std::string>{"PartitionedOutput"});

    EXPECT_EQ(gpu.numRows(), cpu.numRows());
    if (gpu.numRows() > 0) {
      assertEqualVectors(concat(cpu.pages()), concat(gpu.pages()));
    }
    if (gpu.pages().size() == 1 && cpu.pages().size() == 1 &&
        gpu.numRows() % 8 == 0 &&
        !config.count(cudf_velox::CudfConfig::kCudfPrestoOutputCompression)) {
      assertSamePageBytes(
          gpu.destinations[0].pageBytes[0], cpu.destinations[0].pageBytes[0]);
    }
    return gpu;
  }

  /// Runs 'plan', whose output is partitioned across 'numDestinations', on
  /// the GPU and through exec::PartitionedOutput, which the switch of the
  /// partitioned GPU output turned off leaves in the plan, and checks that
  /// every destination holds the same rows in both runs: each row is
  /// delivered once, to the destination the CPU operator sends it to. Returns
  /// the GPU run.
  Run assertSameDestinationsAsCpuPath(
      const core::PlanNodePtr& plan,
      const core::PlanNodeId& outputId,
      int numDestinations,
      std::unordered_map<std::string, std::string> config = {},
      int numDrivers = 1) {
    auto gpu = execute(plan, config, numDestinations, numDrivers);
    EXPECT_EQ(
        operatorTypes(*gpu.task, outputId),
        std::set<std::string>{"CudfPrestoOutput"});

    config[cudf_velox::CudfConfig::kCudfPrestoOutputPartitionedEnabled] =
        "false";
    auto cpu = execute(plan, config, numDestinations, numDrivers);
    EXPECT_EQ(
        operatorTypes(*cpu.task, outputId),
        std::set<std::string>{"PartitionedOutput"});

    const bool hasColumns = asRowType(plan->outputType())->size() > 0;
    EXPECT_EQ(gpu.destinations.size(), cpu.destinations.size());
    const auto numCompared =
        std::min(gpu.destinations.size(), cpu.destinations.size());
    for (size_t destination = 0; destination < numCompared; ++destination) {
      SCOPED_TRACE(fmt::format("destination {}", destination));
      const auto& expected = cpu.destinations[destination];
      const auto& actual = gpu.destinations[destination];
      EXPECT_EQ(actual.numRows(), expected.numRows());
      if (hasColumns && expected.numRows() > 0 && actual.numRows() > 0) {
        assertEqualResults(expected.pages, actual.pages);
      }
    }
    return gpu;
  }

  /// Rows of all destinations of 'run'.
  static size_t totalRows(const Run& run) {
    size_t rows = 0;
    for (const auto& destination : run.destinations) {
      rows += destination.numRows();
    }
    return rows;
  }

  /// Pages of all destinations of 'run'.
  static std::vector<RowVectorPtr> allPages(const Run& run) {
    std::vector<RowVectorPtr> pages;
    for (const auto& destination : run.destinations) {
      pages.insert(
          pages.end(), destination.pages.begin(), destination.pages.end());
    }
    return pages;
  }

  static std::string joined(const std::vector<std::string>& names) {
    std::string result;
    for (const auto& name : names) {
      result += result.empty() ? name : "," + name;
    }
    return result;
  }

  /// Checks the headers of LZ4 pages: a compressed page carries the
  /// compressed bit and a body below the minimum compression ratio, an
  /// uncompressed one neither. Pages with more than 'compressedAboveBytes'
  /// of body must be compressed when that is not negative; a trailing page
  /// of a few rows may be too small for LZ4 whatever its rows. Returns the
  /// number of compressed pages.
  static size_t checkLz4Headers(
      const Destination& destination,
      int8_t extraMarkerBits = 0,
      int32_t compressedAboveBytes = -1,
      double minCompressionRatio = 0.8) {
    using namespace serializer::presto::detail;
    size_t numCompressed = 0;
    for (size_t p = 0; p < destination.pages.size(); ++p) {
      SCOPED_TRACE(fmt::format("page {}", p));
      const auto header = destination.header(p);
      const auto size = destination.pageBytes[p].size();
      EXPECT_EQ(header.numRows, destination.pages[p]->size());
      EXPECT_EQ(header.compressedSize, size - kHeaderSize);
      if (header.pageCodecMarker & kCompressedBitMask) {
        ++numCompressed;
        EXPECT_EQ(header.pageCodecMarker, kCompressedBitMask | extraMarkerBits);
        EXPECT_LT(
            header.compressedSize,
            minCompressionRatio * header.uncompressedSize);
      } else {
        EXPECT_EQ(header.pageCodecMarker, extraMarkerBits);
        EXPECT_EQ(header.compressedSize, header.uncompressedSize);
        if (compressedAboveBytes >= 0) {
          EXPECT_LE(header.uncompressedSize, compressedAboveBytes)
              << "a page this large should be compressed";
        }
      }
    }
    return numCompressed;
  }

  /// Body bytes above which the compressible rows always compress.
  static constexpr int32_t kCompressibleAbove = 4 << 10;

  std::unordered_map<std::string, RuntimeMetric> outputStats(
      const Run& run,
      const core::PlanNodeId& outputId) {
    const auto planStats = toPlanStats(run.task->taskStats());
    return planStats.at(outputId)
        .operatorStats.at("CudfPrestoOutput")
        ->customStats;
  }

  static void assertSamePageBytes(
      const std::string& gpu,
      const std::string& cpu) {
    ASSERT_EQ(gpu.size(), cpu.size());
    std::string differences;
    int numDifferences = 0;
    for (size_t i = 0; i < gpu.size(); ++i) {
      if (gpu[i] != cpu[i] && numDifferences++ < 8) {
        differences += fmt::format(
            " [{}] {:#04x} vs {:#04x}",
            i,
            static_cast<uint8_t>(gpu[i]),
            static_cast<uint8_t>(cpu[i]));
      }
    }
    EXPECT_EQ(numDifferences, 0)
        << "GPU page bytes differ from the CPU page bytes at" << differences;
  }

  static constexpr uint64_t kMaxBytesPerFetch = 1 << 20;

  const std::shared_ptr<DefaultOutputBufferManager> bufferManager_{
      DefaultOutputBufferManager::getInstanceRef()};
  std::string stringBuffer_;
  std::chrono::milliseconds drainDelay_{0};
  bool savedCpuFallback_{true};
  cudf::type_id savedTimestampUnit_{cudf::type_id::TIMESTAMP_NANOSECONDS};
};

TEST_F(PrestoOutputTest, flatTypes) {
  for (bool withNulls : {false, true}) {
    SCOPED_TRACE(fmt::format("withNulls = {}", withNulls));
    std::vector<RowVectorPtr> inputs = {
        makeFlatRows(1'000, 1, withNulls),
        makeFlatRows(776, 2, withNulls),
        makeFlatRows(1'496, 3, withNulls)};
    core::PlanNodeId outputId;
    PlanBuilder builder;
    builder.values(inputs);
    auto plan = passThrough(builder)
                    .partitionedOutput({}, 1)
                    .capturePlanNodeId(outputId)
                    .planNode();

    // One GPU batch and one page.
    auto run = assertSameRowsAsCpuPath(plan, outputId);
    ASSERT_EQ(run.pages().size(), 1);
    assertEqualVectors(concat(inputs), run.pages()[0]);

    // Three GPU batches, gathered into one table before serialization.
    run = assertSameRowsAsCpuPath(plan, outputId, kPerBatchGpuInput);
    ASSERT_EQ(run.pages().size(), 1);
    assertEqualVectors(concat(inputs), run.pages()[0]);
  }
}

TEST_F(PrestoOutputTest, multiplePages) {
  std::vector<RowVectorPtr> inputs = {
      makeFlatRows(20'000, 4, true), makeFlatRows(20'000, 5, false)};
  core::PlanNodeId outputId;
  PlanBuilder builder;
  builder.values(inputs);
  auto plan = passThrough(builder)
                  .partitionedOutput({}, 1)
                  .capturePlanNodeId(outputId)
                  .planNode();
  // Small pages make several waves of pages and several host copies per wave.
  constexpr int64_t kPageBytes = 64 << 10;
  auto run = assertSameRowsAsCpuPath(
      plan,
      outputId,
      {{cudf_velox::CudfConfig::kCudfPrestoOutputPageBytes,
        std::to_string(kPageBytes)}});
  const auto& pages = run.destinations[0];
  ASSERT_GT(pages.pages.size(), 40);
  assertEqualVectors(concat(inputs), concat(pages.pages));
  for (size_t p = 0; p < pages.pages.size(); ++p) {
    SCOPED_TRACE(fmt::format("page {}", p));
    // A page exceeds the configured size by less than one row plus the block
    // headers, and every page but the last is nearly full.
    const auto size = pages.pageBytes[p].size();
    EXPECT_LE(size, kPageBytes + 2'048);
    if (p + 1 < pages.pages.size()) {
      EXPECT_GT(size, kPageBytes / 2);
    }
    const auto header = pages.header(p);
    EXPECT_EQ(header.numRows, pages.pages[p]->size());
    EXPECT_EQ(header.pageCodecMarker, 0);
    EXPECT_EQ(
        header.uncompressedSize,
        size - serializer::presto::detail::kHeaderSize);
    EXPECT_EQ(header.compressedSize, header.uncompressedSize);
    EXPECT_EQ(header.checksum, 0);
  }
  const auto planStats = toPlanStats(run.task->taskStats());
  const auto& stats = planStats.at(outputId).operatorStats;
  EXPECT_EQ(stats.at("CudfPrestoOutput")->outputVectors, pages.pages.size());
  EXPECT_EQ(stats.at("CudfPrestoOutput")->outputRows, pages.numRows());
}

TEST_F(PrestoOutputTest, checksummedPages) {
  // With the Presto listener installed, as Prestissimo installs it, every
  // page carries the CRC32 that the deserializer verifies.
  bufferManager_->setListenerFactory([]() {
    return std::make_unique<serializer::presto::PrestoOutputStreamListener>();
  });
  auto input = makeFlatRows(3'000, 22, true);
  core::PlanNodeId outputId;
  PlanBuilder builder;
  builder.values({input});
  auto plan = passThrough(builder)
                  .partitionedOutput({}, 1)
                  .capturePlanNodeId(outputId)
                  .planNode();

  // One page, equal to the checksummed CPU page.
  auto run = assertSameRowsAsCpuPath(plan, outputId);
  ASSERT_EQ(run.pages().size(), 1);
  auto header = run.destinations[0].header(0);
  EXPECT_EQ(
      header.pageCodecMarker, serializer::presto::detail::kCheckSumBitMask);
  EXPECT_NE(header.checksum, 0);

  // The checksum covers the page body: a damaged page is rejected.
  auto damaged = run.destinations[0].pageBytes[0];
  damaged[damaged.size() / 2] ^= 0x5a;
  serializer::presto::PrestoVectorSerde::PrestoOptions options;
  VELOX_ASSERT_THROW(
      deserialize(
          folly::IOBuf::copyBuffer(damaged.data(), damaged.size()),
          asRowType(plan->outputType()),
          options),
      "corrupted");

  // Several pages, each with its own checksum.
  run = execute(
      plan,
      {{cudf_velox::CudfConfig::kCudfPrestoOutputPageBytes,
        std::to_string(64 << 10)}});
  ASSERT_GT(run.pages().size(), 1);
  for (size_t p = 0; p < run.pages().size(); ++p) {
    header = run.destinations[0].header(p);
    EXPECT_EQ(
        header.pageCodecMarker, serializer::presto::detail::kCheckSumBitMask)
        << "page " << p;
  }
  assertEqualVectors(input, concat(run.pages()));
}

TEST_F(PrestoOutputTest, projectedOutputLayout) {
  // The output layout reorders and drops input columns.
  auto input = makeFlatRows(1'000, 23, true);
  core::PlanNodeId outputId;
  PlanBuilder builder;
  builder.values({input});
  auto plan = passThrough(builder)
                  .partitionedOutput({}, 1, {"v", "l", "b"})
                  .capturePlanNodeId(outputId)
                  .planNode();
  auto run = assertSameRowsAsCpuPath(plan, outputId);
  auto expected = makeRowVector(
      {"v", "l", "b"},
      {input->childAt(7), input->childAt(4), input->childAt(0)});
  assertEqualVectors(expected, concat(run.pages()));
}

TEST_F(PrestoOutputTest, singleRowPages) {
  // A page holds at least one row: with a one-byte page every row is its own
  // page, the rows of empty strings included, and every page is its own wave.
  auto input = makeFlatRows(257, 24, true);
  core::PlanNodeId outputId;
  PlanBuilder builder;
  builder.values({input});
  auto plan = passThrough(builder)
                  .partitionedOutput({}, 1)
                  .capturePlanNodeId(outputId)
                  .planNode();
  auto run = assertSameRowsAsCpuPath(
      plan,
      outputId,
      {{cudf_velox::CudfConfig::kCudfPrestoOutputPageBytes, "1"}});
  ASSERT_EQ(run.pages().size(), 257);
  for (const auto& page : run.pages()) {
    EXPECT_EQ(page->size(), 1);
  }
  assertEqualVectors(input, concat(run.pages()));
}

TEST_F(PrestoOutputTest, timestampUnits) {
  // Values with sub-millisecond parts and negative values: the serde carries
  // milliseconds, rounded down as Timestamp::toMillis() rounds.
  auto input = makeRowVector({makeFlatVector<Timestamp>(
      2'000,
      [](auto row) {
        return Timestamp(
            (row - 1'000) * 86'400LL + row % 7, (row * 7'919) % 1'000'000'000);
      },
      nullEvery(5))});
  core::PlanNodeId outputId;
  PlanBuilder builder;
  builder.values({input});
  auto plan = passThrough(builder)
                  .partitionedOutput({}, 1)
                  .capturePlanNodeId(outputId)
                  .planNode();
  for (auto unit :
       {cudf::type_id::TIMESTAMP_SECONDS,
        cudf::type_id::TIMESTAMP_MILLISECONDS,
        cudf::type_id::TIMESTAMP_MICROSECONDS,
        cudf::type_id::TIMESTAMP_NANOSECONDS}) {
    SCOPED_TRACE(fmt::format("unit = {}", static_cast<int>(unit)));
    cudf_velox::CudfConfig::getInstance().timestampUnit = unit;
    assertSameRowsAsCpuPath(plan, outputId);
  }
}

TEST_F(PrestoOutputTest, timestampOverflow) {
  // The earliest Timestamp has no millisecond form. With seconds on the GPU,
  // the task fails as it fails on the CPU path, instead of wrapping the value.
  cudf_velox::CudfConfig::getInstance().timestampUnit =
      cudf::type_id::TIMESTAMP_SECONDS;
  auto input = makeRowVector({makeFlatVector<Timestamp>(
      {Timestamp(Timestamp::kMinSeconds, 0), Timestamp(0, 0)})});
  PlanBuilder builder;
  builder.values({input});
  auto plan = passThrough(builder).partitionedOutput({}, 1).planNode();
  for (bool gpu : {true, false}) {
    SCOPED_TRACE(fmt::format("gpu = {}", gpu));
    auto task = makeTask(
        plan,
        {{cudf_velox::CudfConfig::kCudfPrestoOutputEnabled,
          gpu ? "true" : "false"}});
    task->start(1);
    ASSERT_TRUE(waitForTaskFailure(task.get(), 10'000'000));
    EXPECT_NE(task->errorMessage().find("milliseconds"), std::string::npos)
        << task->errorMessage();
  }
}

TEST_F(PrestoOutputTest, slicedInput) {
  // A limit with an offset keeps a row range in the middle of the input.
  std::vector<RowVectorPtr> inputs = {
      makeFlatRows(1'003, 6, true), makeFlatRows(997, 7, true)};
  core::PlanNodeId outputId;
  auto plan = PlanBuilder()
                  .values(inputs)
                  .limit(13, 1'496, false)
                  .partitionedOutput({}, 1)
                  .capturePlanNodeId(outputId)
                  .planNode();
  auto run = assertSameRowsAsCpuPath(plan, outputId, kPerBatchGpuInput);
  EXPECT_EQ(run.numRows(), 1'496);
  assertEqualVectors(concat(inputs)->slice(13, 1'496), concat(run.pages()));
}

TEST_F(PrestoOutputTest, eagerFlushUnderPartialLimit) {
  // A small partial limit makes the output flush every batch, so each GPU
  // batch becomes its own page although all fit in one.
  auto input = makeFlatRows(100, 8, false);
  core::PlanNodeId outputId;
  auto plan = PlanBuilder()
                  .values({input}, false, 5)
                  .limit(0, 400, true)
                  .partitionedOutput({}, 1)
                  .capturePlanNodeId(outputId)
                  .planNode();
  auto run = assertSameRowsAsCpuPath(plan, outputId, kPerBatchGpuInput);
  EXPECT_EQ(run.numRows(), 400);
  EXPECT_EQ(run.pages().size(), 4);
}

TEST_F(PrestoOutputTest, zeroColumns) {
  // Pages of row counts only. The row cap splits them and bounds how much
  // input is gathered before a page is serialized.
  auto input =
      makeRowVector({makeFlatVector<int64_t>(300'000, folly::identity)});
  core::PlanNodeId outputId;
  auto plan = PlanBuilder()
                  .values({input}, false, 4)
                  .project({})
                  .partitionedOutput({}, 1)
                  .capturePlanNodeId(outputId)
                  .planNode();
  auto run = assertSameRowsAsCpuPath(plan, outputId);
  EXPECT_EQ(run.numRows(), 4 * 300'000);
  ASSERT_EQ(run.pages().size(), 2);
  EXPECT_EQ(run.pages()[0]->size(), cudf_velox::CudfPrestoOutput::kMaxPageRows);
  for (const auto& page : run.pages()) {
    EXPECT_EQ(page->childrenSize(), 0);
  }
}

TEST_F(PrestoOutputTest, emptyOutput) {
  auto input = makeFlatRows(1'000, 9, false);
  core::PlanNodeId outputId;
  auto plan = PlanBuilder()
                  .values({input})
                  .filter("l < -1000000")
                  .partitionedOutput({}, 1)
                  .capturePlanNodeId(outputId)
                  .planNode();
  auto run = execute(plan);
  EXPECT_TRUE(run.pages().empty());
  EXPECT_EQ(
      operatorTypes(*run.task, outputId),
      std::set<std::string>{"CudfPrestoOutput"});
}

TEST_F(PrestoOutputTest, broadcastAndArbitrary) {
  std::vector<RowVectorPtr> inputs = {
      makeFlatRows(504, 10, true), makeFlatRows(600, 11, false)};
  {
    core::PlanNodeId outputId;
    PlanBuilder builder;
    builder.values(inputs);
    auto plan = passThrough(builder)
                    .partitionedOutputBroadcast()
                    .capturePlanNodeId(outputId)
                    .planNode();
    // Both destinations receive every page.
    auto run = execute(plan, {}, 2);
    EXPECT_EQ(
        operatorTypes(*run.task, outputId),
        std::set<std::string>{"CudfPrestoOutput"});
    ASSERT_EQ(run.destinations.size(), 2);
    assertEqualVectors(concat(inputs), concat(run.destinations[0].pages));
    assertEqualVectors(concat(inputs), concat(run.destinations[1].pages));
  }
  {
    core::PlanNodeId outputId;
    PlanBuilder builder;
    builder.values(inputs);
    auto plan = passThrough(builder)
                    .partitionedOutputArbitrary()
                    .capturePlanNodeId(outputId)
                    .planNode();
    auto run = assertSameRowsAsCpuPath(plan, outputId);
    assertEqualVectors(concat(inputs), concat(run.pages()));
  }
}

// Patch 150: a hash-partitioned output is partitioned and serialized on the
// GPU. Every row must reach the destination exec::PartitionedOutput sends it
// to, since a CPU operator may produce the other side of a co-partitioned
// join: for each key type by itself, NULL keys included, and for several
// keys, across few and many destinations.
TEST_F(PrestoOutputTest, hashPartitionedKeyTypes) {
  std::vector<RowVectorPtr> inputs = {
      makeFlatRows(3'000, 31, true),
      makeFlatRows(1'000, 32, false),
      makeFlatRows(2'504, 33, true)};
  const std::vector<std::vector<std::string>> keySets = {
      {"l"},
      {"i"},
      {"v"},
      {"dt"},
      {"ts"},
      {"b"},
      {"t"},
      {"s"},
      {"r"},
      {"d"},
      {"vb"},
      {"sd"},
      {"ld"},
      {"iv"},
      {"l", "v"},
      {"dt", "i", "ts"},
      {"v", "l", "b", "d"},
  };
  for (const auto& keys : keySets) {
    for (int numPartitions : {2, 5, 16, 64}) {
      SCOPED_TRACE(
          fmt::format("keys {} partitions {}", joined(keys), numPartitions));
      core::PlanNodeId outputId;
      PlanBuilder builder;
      builder.values(inputs);
      auto plan = passThrough(builder)
                      .partitionedOutput(keys, numPartitions)
                      .capturePlanNodeId(outputId)
                      .planNode();
      auto run = assertSameDestinationsAsCpuPath(
          plan, outputId, numPartitions, kPerBatchGpuInput);
      EXPECT_EQ(totalRows(run), 6'504);
    }
  }
}

TEST_F(PrestoOutputTest, hashPartitionedTimestampUnits) {
  // A TIMESTAMP key hashes by its seconds and nanoseconds, whatever the unit
  // the GPU holds it in, before and after the epoch.
  auto input = makeRowVector(
      {"ts", "l"},
      {makeFlatVector<Timestamp>(
           4'000,
           [](auto row) {
             return Timestamp(
                 (row - 2'000) * 86'400LL + row % 7, (row % 1'000) * 1'000'000);
           },
           nullEvery(9)),
       makeFlatVector<int64_t>(4'000, folly::identity)});
  core::PlanNodeId outputId;
  PlanBuilder builder;
  builder.values({input});
  auto plan = passThrough(builder)
                  .partitionedOutput({"ts"}, 5)
                  .capturePlanNodeId(outputId)
                  .planNode();
  for (auto unit :
       {cudf::type_id::TIMESTAMP_SECONDS,
        cudf::type_id::TIMESTAMP_MILLISECONDS,
        cudf::type_id::TIMESTAMP_MICROSECONDS,
        cudf::type_id::TIMESTAMP_NANOSECONDS}) {
    SCOPED_TRACE(fmt::format("unit = {}", static_cast<int>(unit)));
    cudf_velox::CudfConfig::getInstance().timestampUnit = unit;
    auto run = assertSameDestinationsAsCpuPath(plan, outputId, 5);
    EXPECT_EQ(totalRows(run), 4'000);
  }
}

TEST_F(PrestoOutputTest, hashPartitionedConstantKeys) {
  // Constant keys take part in the hash with the hash of their value: next
  // to column keys, a NULL constant, and constants alone, which send every
  // row to one destination.
  std::vector<RowVectorPtr> inputs = {
      makeFlatRows(2'000, 34, true), makeFlatRows(1'000, 35, false)};
  const auto inputType = asRowType(inputs[0]->type());
  struct TestCase {
    std::string name;
    std::vector<std::string> keyNames;
    std::vector<column_index_t> channels;
    std::vector<VectorPtr> constants;
  };
  std::vector<TestCase> testCases = {
      {"column and constant",
       {"l"},
       {inputType->getChildIdx("l"), kConstantChannel},
       {makeConstant<int64_t>(42, 1)}},
      {"constant between columns",
       {"v", "i"},
       {inputType->getChildIdx("v"),
        kConstantChannel,
        inputType->getChildIdx("i")},
       {makeConstant<StringView>("literal", 1)}},
      {"null constant and column",
       {"dt"},
       {kConstantChannel, inputType->getChildIdx("dt")},
       {makeNullConstant(TypeKind::BIGINT, 1)}},
      {"constants only",
       {},
       {kConstantChannel, kConstantChannel},
       {makeConstant<int64_t>(7, 1), makeConstant<int32_t>(-3, 1)}},
  };
  for (const auto& testCase : testCases) {
    for (int numPartitions : {2, 5, 16, 64}) {
      SCOPED_TRACE(
          fmt::format("{}, partitions {}", testCase.name, numPartitions));
      core::PlanNodeId outputId;
      PlanBuilder builder;
      builder.values(inputs);
      auto plan = passThrough(builder)
                      .partitionedOutput(
                          testCase.keyNames,
                          numPartitions,
                          false,
                          std::make_shared<exec::HashPartitionFunctionSpec>(
                              inputType, testCase.channels, testCase.constants))
                      .capturePlanNodeId(outputId)
                      .planNode();
      auto run = assertSameDestinationsAsCpuPath(
          plan, outputId, numPartitions, kPerBatchGpuInput);
      EXPECT_EQ(totalRows(run), 3'000);
      if (testCase.name == "constants only") {
        size_t numUsed = 0;
        for (const auto& destination : run.destinations) {
          numUsed += destination.numRows() > 0 ? 1 : 0;
        }
        EXPECT_EQ(numUsed, 1);
        // No partition pass is needed for one destination.
        EXPECT_EQ(outputStats(run, outputId).at("partitionPasses").sum, 0);
      }
    }
  }
}

TEST_F(PrestoOutputTest, hashPartitionedBatchShapes) {
  // Batches of a few rows, a batch the filter leaves nothing of ('i' is
  // negative in all of its rows), and batches of many pages: gathered into
  // one partition pass with the default sizes, and partitioned as they come
  // with small ones, when the rows of one destination fill several pages.
  std::vector<RowVectorPtr> inputs = {
      makeFlatRows(3, 41, true),
      makeFlatRows(20'000, 42, true),
      makeFlatRows(5, 1, false),
      makeFlatRows(100, 0, false),
      makeFlatRows(7'001, 3, true)};
  constexpr int64_t kPageBytes = 16 << 10;
  for (int numPartitions : {2, 5, 16, 64}) {
    for (bool smallPages : {false, true}) {
      SCOPED_TRACE(
          fmt::format(
              "partitions {} smallPages {}", numPartitions, smallPages));
      auto config = kPerBatchGpuInput;
      if (smallPages) {
        config[cudf_velox::CudfConfig::kCudfPrestoOutputPageBytes] =
            std::to_string(kPageBytes);
        config[kPendingBytes] = std::to_string(4 * kPageBytes);
      }
      core::PlanNodeId outputId;
      auto plan = PlanBuilder()
                      .values(inputs)
                      .filter("i >= 0")
                      .partitionedOutput({"l"}, numPartitions)
                      .capturePlanNodeId(outputId)
                      .planNode();
      auto run = assertSameDestinationsAsCpuPath(
          plan, outputId, numPartitions, config);
      EXPECT_GT(totalRows(run), 20'000);
      const auto stats = outputStats(run, outputId);
      if (!smallPages) {
        // Everything fits the batch of one pass.
        EXPECT_EQ(stats.at("partitionPasses").sum, 1);
        continue;
      }
      EXPECT_GT(stats.at("partitionPasses").sum, 1);
      size_t numPages = 0;
      for (const auto& destination : run.destinations) {
        numPages += destination.pages.size();
        for (const auto& bytes : destination.pageBytes) {
          // A page, the last quarter page of the destination at most, and
          // less than a row with the headers.
          EXPECT_LE(bytes.size(), kPageBytes + kPageBytes / 4 + 2'048);
        }
      }
      EXPECT_GT(numPages, static_cast<size_t>(numPartitions));
    }
  }
}

TEST_F(PrestoOutputTest, hashPartitionedManySmallBatches) {
  // Many batches of a few rows are gathered and partitioned once, at the end
  // of the input, not once per batch.
  auto input = makeFlatRows(7, 46, true);
  core::PlanNodeId outputId;
  PlanBuilder builder;
  builder.values({input}, false, 50);
  auto plan = passThrough(builder)
                  .partitionedOutput({"i", "v"}, 16)
                  .capturePlanNodeId(outputId)
                  .planNode();
  auto run =
      assertSameDestinationsAsCpuPath(plan, outputId, 16, kPerBatchGpuInput);
  EXPECT_EQ(totalRows(run), 350);
  EXPECT_EQ(outputStats(run, outputId).at("partitionPasses").sum, 1);
  for (const auto& destination : run.destinations) {
    EXPECT_LE(destination.pages.size(), 1);
  }
}

TEST_F(PrestoOutputTest, hashPartitionedSharesJustOverAPage) {
  // A pass gathers about a page per destination, so the share of a
  // destination is often a page and a little. It goes out as one page, not
  // as a page and a sliver: 2,048 rows of four BIGINT columns fill a 64 KiB
  // page, a pass runs every fifth batch over 11,500 rows, and each of the 5
  // destinations gets between 2,243 and 2,344 of them.
  constexpr int32_t kNumBatches = 20;
  constexpr vector_size_t kBatchRows = 2'300;
  constexpr int kNumPartitions = 5;
  constexpr int64_t kPageBytes = 64 << 10;
  std::vector<RowVectorPtr> inputs;
  for (int32_t batch = 0; batch < kNumBatches; ++batch) {
    // The row number across the batches, which is the key, times 'scale'.
    const int64_t firstRow = static_cast<int64_t>(batch) * kBatchRows;
    auto value = [firstRow](int64_t scale) {
      return [firstRow, scale](auto row) -> int64_t {
        return (firstRow + row) * scale;
      };
    };
    inputs.push_back(
        makeRowVector(
            {"k", "a", "b", "c"},
            {makeFlatVector<int64_t>(kBatchRows, value(1)),
             makeFlatVector<int64_t>(kBatchRows, value(3)),
             makeFlatVector<int64_t>(kBatchRows, value(-7)),
             makeFlatVector<int64_t>(kBatchRows, value(1'000'003))}));
  }
  core::PlanNodeId outputId;
  PlanBuilder builder;
  builder.values(inputs);
  auto plan = passThrough(builder)
                  .partitionedOutput({"k"}, kNumPartitions)
                  .capturePlanNodeId(outputId)
                  .planNode();
  auto config = kPerBatchGpuInput;
  config[cudf_velox::CudfConfig::kCudfPrestoOutputPageBytes] =
      std::to_string(kPageBytes);
  auto run =
      assertSameDestinationsAsCpuPath(plan, outputId, kNumPartitions, config);
  EXPECT_EQ(totalRows(run), kNumBatches * kBatchRows);
  const auto stats = outputStats(run, outputId);
  EXPECT_EQ(stats.at("partitionPasses").sum, 4);
  EXPECT_EQ(stats.count("partitionCarriedRows"), 0);
  for (size_t i = 0; i < run.destinations.size(); ++i) {
    SCOPED_TRACE(fmt::format("destination {}", i));
    const auto& destination = run.destinations[i];
    // One page per pass.
    EXPECT_EQ(destination.pages.size(), 4);
    for (const auto& bytes : destination.pageBytes) {
      EXPECT_GT(bytes.size(), kPageBytes);
      EXPECT_LE(bytes.size(), kPageBytes + kPageBytes / 4 + 1'024);
    }
  }
}

TEST_F(PrestoOutputTest, hashPartitionedProjectedOutputLayout) {
  auto input = makeFlatRows(4'000, 36, true);
  {
    // The keys are used for partitioning only, and the output reorders the
    // other columns.
    core::PlanNodeId outputId;
    PlanBuilder builder;
    builder.values({input});
    auto plan = passThrough(builder)
                    .partitionedOutput({"l", "dt"}, 5, {"v", "b", "ts"})
                    .capturePlanNodeId(outputId)
                    .planNode();
    auto run = assertSameDestinationsAsCpuPath(plan, outputId, 5);
    auto expected = makeRowVector(
        {"v", "b", "ts"},
        {input->childAt(7), input->childAt(0), input->childAt(9)});
    assertEqualResults({expected}, allPages(run));
  }
  {
    // No output column at all: the pages carry the row counts of the
    // destinations.
    PlanBuilder builder;
    builder.values({input});
    auto node = std::dynamic_pointer_cast<const core::PartitionedOutputNode>(
        passThrough(builder).partitionedOutput({"l"}, 5).planNode());
    ASSERT_NE(node, nullptr);
    core::PlanNodePtr plan = core::PartitionedOutputNode::Builder(*node)
                                 .outputType(ROW({}, {}))
                                 .build();
    auto run = assertSameDestinationsAsCpuPath(plan, plan->id(), 5);
    EXPECT_EQ(totalRows(run), 4'000);
    for (const auto& page : allPages(run)) {
      EXPECT_EQ(page->childrenSize(), 0);
    }
  }
}

TEST_F(PrestoOutputTest, hashPartitionedCarriesSmallDestinations) {
  // One key holds 98% of the rows, so each partition pass leaves the other
  // destinations a dozen rows: they stay pending until they are worth a page
  // instead of going out as one tiny page per pass, and every row still
  // arrives once, at its destination.
  constexpr int32_t kNumBatches = 12;
  constexpr vector_size_t kBatchRows = 4'000;
  constexpr int kNumPartitions = 8;
  std::vector<RowVectorPtr> inputs;
  for (int32_t batch = 0; batch < kNumBatches; ++batch) {
    inputs.push_back(
        makeRowVector(
            {"k", "n", "v"},
            {makeFlatVector<int64_t>(
                 kBatchRows,
                 [&](auto row) -> int64_t {
                   return row % 50 == 0 ? batch * kBatchRows + row + 1'000 : 7;
                 }),
             makeFlatVector<int64_t>(
                 kBatchRows,
                 [&](auto row) -> int64_t {
                   return batch * 1'000'000LL + row;
                 }),
             makeFlatVector<StringView>(kBatchRows, [&](auto row) {
               stringBuffer_ = fmt::format("row-{}-{}", batch, row);
               return StringView(stringBuffer_);
             })}));
  }
  core::PlanNodeId outputId;
  PlanBuilder builder;
  builder.values(inputs);
  auto plan = passThrough(builder)
                  .partitionedOutput({"k"}, kNumPartitions)
                  .capturePlanNodeId(outputId)
                  .planNode();
  // Every batch exceeds the pending bytes, so each is a pass of its own.
  auto config = kPerBatchGpuInput;
  config[cudf_velox::CudfConfig::kCudfPrestoOutputPageBytes] =
      std::to_string(32 << 10);
  config[kPendingBytes] = std::to_string(64 << 10);
  auto run =
      assertSameDestinationsAsCpuPath(plan, outputId, kNumPartitions, config);
  EXPECT_EQ(totalRows(run), kNumBatches * kBatchRows);
  const auto stats = outputStats(run, outputId);
  EXPECT_GE(stats.at("partitionPasses").sum, kNumBatches);
  ASSERT_EQ(stats.count("partitionCarriedRows"), 1);
  EXPECT_GT(stats.at("partitionCarriedRows").sum, 0);
  for (size_t i = 0; i < run.destinations.size(); ++i) {
    SCOPED_TRACE(fmt::format("destination {}", i));
    const auto& destination = run.destinations[i];
    EXPECT_GT(destination.numRows(), 0);
    if (destination.numRows() < static_cast<size_t>(kBatchRows)) {
      // A destination of the rare keys: fewer pages than passes.
      EXPECT_LE(
          destination.pages.size(), static_cast<size_t>(kNumBatches / 2));
    }
  }
}

TEST_F(PrestoOutputTest, hashPartitionedUnderMemoryPressure) {
  // While the device is low on memory a partition pass runs at a quarter of
  // the input a pass otherwise gathers, and nothing stays pending.
  cudf_velox::setDeviceMemoryLowForTesting(true);
  auto restore = folly::makeGuard(
      [] { cudf_velox::setDeviceMemoryLowForTesting(false); });
  {
    // Batches of about 1 MB against 2 MiB of pending input: each is above
    // the quarter and below the whole, so each is partitioned and sent as it
    // arrives.
    std::vector<RowVectorPtr> inputs;
    for (int seed = 50; seed < 56; ++seed) {
      inputs.push_back(makeFlatRows(10'000, seed, true));
    }
    core::PlanNodeId outputId;
    PlanBuilder builder;
    builder.values(inputs);
    auto plan = passThrough(builder)
                    .partitionedOutput({"v"}, 16)
                    .capturePlanNodeId(outputId)
                    .planNode();
    auto config = kPerBatchGpuInput;
    config[kPendingBytes] = std::to_string(2 << 20);
    auto run = assertSameDestinationsAsCpuPath(plan, outputId, 16, config);
    EXPECT_EQ(totalRows(run), 60'000);
    const auto stats = outputStats(run, outputId);
    EXPECT_EQ(stats.at("partitionPasses").sum, 6);
    ASSERT_EQ(stats.count("partitionPressureFlushes"), 1);
    EXPECT_GT(stats.at("partitionPressureFlushes").sum, 0);
    EXPECT_EQ(stats.count("partitionCarriedRows"), 0);
  }
  {
    // Batches of a few rows stay far below the quarter: a pass for each
    // would cost the device more than the rows it releases. They are
    // gathered and partitioned once, at the end of the input.
    auto input = makeFlatRows(7, 46, true);
    core::PlanNodeId outputId;
    PlanBuilder builder;
    builder.values({input}, false, 50);
    auto plan = passThrough(builder)
                    .partitionedOutput({"v"}, 16)
                    .capturePlanNodeId(outputId)
                    .planNode();
    auto run =
        assertSameDestinationsAsCpuPath(plan, outputId, 16, kPerBatchGpuInput);
    EXPECT_EQ(totalRows(run), 350);
    const auto stats = outputStats(run, outputId);
    EXPECT_EQ(stats.at("partitionPasses").sum, 1);
    EXPECT_EQ(stats.count("partitionPressureFlushes"), 0);
    EXPECT_EQ(stats.count("partitionCarriedRows"), 0);
  }
}

TEST_F(PrestoOutputTest, hashPartitionedChecksummedAndCompressedPages) {
  // The pages of every destination carry the checksum the deserializer
  // verifies, uncompressed and LZ4-compressed.
  bufferManager_->setListenerFactory([]() {
    return std::make_unique<serializer::presto::PrestoOutputStreamListener>();
  });
  std::vector<RowVectorPtr> inputs = {
      makeCompressibleRows(30'000, 40, true),
      makeCompressibleRows(10'000, 41, false)};
  core::PlanNodeId outputId;
  PlanBuilder builder;
  builder.values(inputs);
  auto plan = passThrough(builder)
                  .partitionedOutput({"i"}, 5)
                  .capturePlanNodeId(outputId)
                  .planNode();
  {
    auto run = assertSameDestinationsAsCpuPath(
        plan,
        outputId,
        5,
        {{cudf_velox::CudfConfig::kCudfPrestoOutputPageBytes,
          std::to_string(16 << 10)}});
    EXPECT_EQ(totalRows(run), 40'000);
    for (const auto& destination : run.destinations) {
      for (size_t p = 0; p < destination.pages.size(); ++p) {
        const auto header = destination.header(p);
        EXPECT_EQ(
            header.pageCodecMarker,
            serializer::presto::detail::kCheckSumBitMask);
        EXPECT_NE(header.checksum, 0);
      }
    }
  }
  {
    auto run =
        assertSameDestinationsAsCpuPath(plan, outputId, 5, lz4Config(16 << 10));
    EXPECT_EQ(totalRows(run), 40'000);
    size_t numCompressed = 0;
    for (const auto& destination : run.destinations) {
      numCompressed += checkLz4Headers(
          destination, serializer::presto::detail::kCheckSumBitMask);
    }
    EXPECT_GT(numCompressed, 0);
  }
}

TEST_F(PrestoOutputTest, hashPartitionedMultipleDrivers) {
  // Two drivers partition their own batches into the same destinations,
  // which complete once both are done.
  std::vector<RowVectorPtr> inputs = {
      makeFlatRows(500, 37, true), makeFlatRows(300, 38, false)};
  core::PlanNodeId outputId;
  PlanBuilder builder;
  builder.values(inputs, /*parallelizable=*/true, /*repeatTimes=*/2);
  auto plan = passThrough(builder)
                  .partitionedOutput({"l", "v"}, 5)
                  .capturePlanNodeId(outputId)
                  .planNode();
  auto run = assertSameDestinationsAsCpuPath(
      plan, outputId, 5, {}, /*numDrivers=*/2);
  EXPECT_EQ(totalRows(run), 2 * 2 * 800);
}

TEST_F(PrestoOutputTest, hashPartitionedConsumerBackpressure) {
  // The output buffer holds 256 KiB and the consumers start late, so the
  // operator blocks on them and resumes as the pages of the destinations are
  // fetched.
  drainDelay_ = std::chrono::milliseconds(500);
  std::vector<RowVectorPtr> inputs = {
      makeFlatRows(20'000, 12, true), makeFlatRows(20'000, 13, false)};
  core::PlanNodeId outputId;
  PlanBuilder builder;
  builder.values(inputs);
  auto plan = passThrough(builder)
                  .partitionedOutput({"l"}, 5)
                  .capturePlanNodeId(outputId)
                  .planNode();
  auto run = assertSameDestinationsAsCpuPath(
      plan,
      outputId,
      5,
      {{cudf_velox::CudfConfig::kCudfPrestoOutputPageBytes,
        std::to_string(64 << 10)},
       {core::QueryConfig::kMaxOutputBufferSize, std::to_string(256 << 10)}});
  EXPECT_EQ(totalRows(run), 40'000);
  const auto planStats = toPlanStats(run.task->taskStats());
  const auto& stats = planStats.at(outputId).operatorStats;
  EXPECT_GT(stats.at("CudfPrestoOutput")->blockedWallNanos, 0);
}

TEST_F(PrestoOutputTest, hashPartitionedEagerFlushUnderPartialLimit) {
  // A small partial limit makes the output flush every batch: each of the
  // four batches the limit lets through is partitioned and sent by itself.
  auto input = makeFlatRows(100, 8, false);
  core::PlanNodeId outputId;
  auto plan = PlanBuilder()
                  .values({input}, false, 5)
                  .limit(0, 400, true)
                  .partitionedOutput({"l"}, 4)
                  .capturePlanNodeId(outputId)
                  .planNode();
  auto run =
      assertSameDestinationsAsCpuPath(plan, outputId, 4, kPerBatchGpuInput);
  EXPECT_EQ(totalRows(run), 400);
  EXPECT_EQ(outputStats(run, outputId).at("partitionPasses").sum, 4);
  for (const auto& destination : run.destinations) {
    // The batches are equal, so a destination gets a page of each or none.
    EXPECT_TRUE(destination.pages.empty() || destination.pages.size() == 4)
        << destination.pages.size();
  }
}

TEST_F(PrestoOutputTest, roundRobinPartitioned) {
  // A round-robin output promises no row a destination: the GPU splits the
  // rows it gathered into equal consecutive shares without a partition pass.
  // Every row arrives once and the destinations are balanced.
  std::vector<RowVectorPtr> inputs = {
      makeFlatRows(1'003, 39, true),
      makeFlatRows(10, 40, false),
      makeFlatRows(2'000, 41, true)};
  for (int numPartitions : {2, 5, 16, 64}) {
    for (bool perBatch : {false, true}) {
      SCOPED_TRACE(
          fmt::format("partitions {} perBatch {}", numPartitions, perBatch));
      core::PlanNodeId outputId;
      PlanBuilder builder;
      builder.values(inputs);
      auto plan =
          passThrough(builder)
              .partitionedOutput(
                  {},
                  numPartitions,
                  false,
                  std::make_shared<exec::RoundRobinPartitionFunctionSpec>())
              .capturePlanNodeId(outputId)
              .planNode();
      std::unordered_map<std::string, std::string> config;
      if (perBatch) {
        config = kPerBatchGpuInput;
      }
      auto run = execute(plan, config, numPartitions);
      EXPECT_EQ(
          operatorTypes(*run.task, outputId),
          std::set<std::string>{"CudfPrestoOutput"});
      assertEqualResults(inputs, allPages(run));
      // The rows are split once, at the end of the input.
      size_t minRows = std::numeric_limits<size_t>::max();
      size_t maxRows = 0;
      for (const auto& destination : run.destinations) {
        minRows = std::min(minRows, destination.numRows());
        maxRows = std::max(maxRows, destination.numRows());
      }
      EXPECT_LE(maxRows - minRows, 1);
      EXPECT_EQ(outputStats(run, outputId).at("partitionPasses").sum, 0);
    }
  }
}

TEST_F(PrestoOutputTest, partitionedRuntimeStats) {
  // The operator reports the rows, pages and bytes it enqueued, as
  // exec::PartitionedOutput does, and its partition passes.
  auto input = makeFlatRows(5'000, 45, true);
  core::PlanNodeId outputId;
  PlanBuilder builder;
  builder.values({input});
  auto plan = passThrough(builder)
                  .partitionedOutput({"i"}, 5)
                  .capturePlanNodeId(outputId)
                  .planNode();
  auto run = execute(
      plan,
      {{cudf_velox::CudfConfig::kCudfPrestoOutputPageBytes,
        std::to_string(16 << 10)}},
      5);
  size_t numPages = 0;
  size_t numBytes = 0;
  for (const auto& destination : run.destinations) {
    numPages += destination.pages.size();
    for (const auto& bytes : destination.pageBytes) {
      numBytes += bytes.size();
    }
  }
  const auto planStats = toPlanStats(run.task->taskStats());
  const auto& stats = planStats.at(outputId).operatorStats;
  const auto& operatorStats = *stats.at("CudfPrestoOutput");
  EXPECT_EQ(operatorStats.outputRows, 5'000);
  EXPECT_EQ(operatorStats.outputVectors, numPages);
  EXPECT_EQ(operatorStats.outputBytes, numBytes);
  const auto& customStats = operatorStats.customStats;
  EXPECT_EQ(
      customStats.at(std::string(Operator::kShuffleSerdeKind)).sum,
      static_cast<int64_t>(VectorSerde::Kind::kPresto));
  EXPECT_EQ(customStats.at("partitionPasses").sum, 1);
  EXPECT_GT(customStats.at("partitionNanos").sum, 0);
  EXPECT_GT(customStats.at("pageLayoutNanos").sum, 0);
  EXPECT_GT(customStats.at("deviceToHostNanos").sum, 0);
}

TEST_F(PrestoOutputTest, multipleDrivers) {
  // Two drivers serialize their own batches into the same destination, which
  // completes once both are done.
  std::vector<RowVectorPtr> inputs = {
      makeFlatRows(500, 25, true), makeFlatRows(300, 26, false)};
  core::PlanNodeId outputId;
  PlanBuilder builder;
  builder.values(inputs, /*parallelizable=*/true, /*repeatTimes=*/2);
  auto plan = passThrough(builder)
                  .partitionedOutput({}, 1)
                  .capturePlanNodeId(outputId)
                  .planNode();
  auto run = execute(plan, {}, 1, /*numDrivers=*/2);
  EXPECT_EQ(
      operatorTypes(*run.task, outputId),
      std::set<std::string>{"CudfPrestoOutput"});
  std::vector<RowVectorPtr> expected;
  for (int i = 0; i < 2 * 2; ++i) {
    expected.insert(expected.end(), inputs.begin(), inputs.end());
  }
  assertEqualResults(expected, run.pages());
}

TEST_F(PrestoOutputTest, consumerBackpressure) {
  // The output buffer holds 256 KiB and the consumer starts late, so the
  // operator blocks on the consumer and resumes as pages are fetched.
  drainDelay_ = std::chrono::milliseconds(500);
  std::vector<RowVectorPtr> inputs = {
      makeFlatRows(20'000, 12, true), makeFlatRows(20'000, 13, false)};
  core::PlanNodeId outputId;
  auto plan = PlanBuilder()
                  .values(inputs)
                  .partitionedOutput({}, 1)
                  .capturePlanNodeId(outputId)
                  .planNode();
  auto run = execute(
      plan,
      {{cudf_velox::CudfConfig::kCudfPrestoOutputPageBytes,
        std::to_string(64 << 10)},
       {core::QueryConfig::kMaxOutputBufferSize, std::to_string(256 << 10)}});
  assertEqualVectors(concat(inputs), concat(run.pages()));
  const auto planStats = toPlanStats(run.task->taskStats());
  const auto& stats = planStats.at(outputId).operatorStats;
  EXPECT_GT(stats.at("CudfPrestoOutput")->blockedWallNanos, 0);
}

TEST_F(PrestoOutputTest, abortWhileBlocked) {
  // The task is aborted while pages wait in the full output buffer and in the
  // operator; all pinned memory comes back.
  CountingPinnedResource pinned(cudf::get_pinned_memory_resource());
  const auto previous = cudf::set_pinned_memory_resource(pinned);
  auto restore =
      folly::makeGuard([&] { cudf::set_pinned_memory_resource(previous); });

  std::vector<RowVectorPtr> inputs = {
      makeFlatRows(20'000, 27, true), makeFlatRows(20'000, 28, false)};
  auto plan = PlanBuilder()
                  .values(inputs, false, 3)
                  .partitionedOutput({}, 1)
                  .planNode();
  auto task = makeTask(
      plan,
      {{cudf_velox::CudfConfig::kCudfPrestoOutputPageBytes,
        std::to_string(64 << 10)},
       {core::QueryConfig::kMaxOutputBufferSize, std::to_string(256 << 10)}});
  const auto taskId = task->taskId();
  task->start(1);
  // Over the buffer limit, the operator blocks on the consumer.
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (bufferManager_->getUtilization(taskId).value_or(0) <= 1.0) {
    ASSERT_LT(std::chrono::steady_clock::now(), deadline);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  EXPECT_GT(pinned.live(), 0);
  task->requestAbort();
  ASSERT_TRUE(waitForTaskAborted(task.get(), 10'000'000));
  task.reset();
  waitForAllTasksToBeDeleted();
  EXPECT_EQ(pinned.live(), 0);
}

TEST_F(PrestoOutputTest, runtimeStats) {
  auto input = makeFlatRows(1'000, 14, true);
  core::PlanNodeId outputId;
  auto plan = PlanBuilder()
                  .values({input})
                  .partitionedOutput({}, 1)
                  .capturePlanNodeId(outputId)
                  .planNode();
  auto run = execute(plan);
  const auto planStats = toPlanStats(run.task->taskStats());
  const auto& stats =
      planStats.at(outputId).operatorStats.at("CudfPrestoOutput")->customStats;
  EXPECT_EQ(
      stats.at(std::string(Operator::kShuffleSerdeKind)).sum,
      static_cast<int64_t>(VectorSerde::Kind::kPresto));
  EXPECT_EQ(
      stats.at(std::string(Operator::kShuffleCompressionKind)).sum,
      static_cast<int64_t>(common::CompressionKind::CompressionKind_NONE));
  EXPECT_GT(stats.at("pageLayoutNanos").sum, 0);
  EXPECT_GT(stats.at("deviceToHostNanos").sum, 0);
}

// Outputs the GPU serializer does not serve keep the CPU PartitionedOutput
// behind a CudfToVelox, also with CPU fallback disabled: they are no failed
// GPU replacement.
TEST_F(PrestoOutputTest, cpuOutputs) {
  auto input = makeFlatRows(1'000, 15, true);
  struct TestCase {
    std::string name;
    std::function<PlanBuilder&(PlanBuilder&)> output;
    std::unordered_map<std::string, std::string> config;
    int numDestinations{1};
  };
  std::vector<TestCase> testCases = {
      // Patch 150: a hash or round-robin partitioned output runs on the GPU
      // unless its switch is off, which gives the plan from before it.
      {"partitionedSwitchedOff",
       [](PlanBuilder& builder) -> PlanBuilder& {
         return builder.partitionedOutput({"i"}, 2);
       },
       {{cudf_velox::CudfConfig::kCudfPrestoOutputPartitionedEnabled, "false"}},
       2},
      {"roundRobinSwitchedOff",
       [](PlanBuilder& builder) -> PlanBuilder& {
         return builder.partitionedOutput(
             {},
             2,
             false,
             std::make_shared<exec::RoundRobinPartitionFunctionSpec>());
       },
       {{cudf_velox::CudfConfig::kCudfPrestoOutputPartitionedEnabled, "false"}},
       2},
      // Rows with a NULL key and one more row go to every destination, which
      // the GPU does not do.
      {"replicateNullsAndAny",
       [](PlanBuilder& builder) -> PlanBuilder& {
         return builder.partitionedOutput({"i"}, 2, true);
       },
       {},
       2},
      {"compactRow",
       [](PlanBuilder& builder) -> PlanBuilder& {
         return builder.partitionedOutput({}, 1, {}, "CompactRow");
       },
       {}},
      {"compressed",
       [](PlanBuilder& builder) -> PlanBuilder& {
         return builder.partitionedOutput({}, 1);
       },
       {{core::QueryConfig::kShuffleCompressionKind, "lz4"}}},
      {"disabled",
       [](PlanBuilder& builder) -> PlanBuilder& {
         return builder.partitionedOutput({}, 1);
       },
       {{cudf_velox::CudfConfig::kCudfPrestoOutputEnabled, "false"}}},
  };
  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.name);
    core::PlanNodeId orderById;
    core::PlanNodeId outputId;
    PlanBuilder builder;
    builder.values({input}).orderBy({"l"}, false).capturePlanNodeId(orderById);
    auto plan = testCase.output(builder).capturePlanNodeId(outputId).planNode();
    auto run = execute(plan, testCase.config, testCase.numDestinations);
    EXPECT_EQ(
        operatorTypes(*run.task, outputId),
        std::set<std::string>{"PartitionedOutput"});
    // The GPU batches are converted before the CPU output.
    EXPECT_TRUE(operatorTypes(*run.task, orderById).count("CudfToVelox"));
    if (testCase.name == "compactRow") {
      // CompactRow pages are not deserialized.
      EXPECT_FALSE(run.destinations[0].pageBytes.empty());
      continue;
    }
    size_t numRows = 0;
    for (const auto& destination : run.destinations) {
      numRows += destination.numRows();
    }
    if (testCase.name == "replicateNullsAndAny") {
      // Some rows arrive at both destinations.
      EXPECT_GT(numRows, input->size());
      continue;
    }
    EXPECT_EQ(numRows, input->size());
  }

  // A column without a flat Presto encoding.
  auto nested = makeRowVector(
      {makeFlatVector<int64_t>(100, folly::identity),
       makeArrayVector<int64_t>(
           100,
           [](auto row) { return row % 3; },
           [](auto row) { return row; })});
  core::PlanNodeId orderById;
  core::PlanNodeId outputId;
  auto plan = PlanBuilder()
                  .values({nested})
                  .orderBy({"c0"}, false)
                  .capturePlanNodeId(orderById)
                  .partitionedOutput({}, 1)
                  .capturePlanNodeId(outputId)
                  .planNode();
  auto run = execute(plan);
  EXPECT_EQ(
      operatorTypes(*run.task, outputId),
      std::set<std::string>{"PartitionedOutput"});
  EXPECT_TRUE(operatorTypes(*run.task, orderById).count("CudfToVelox"));
  EXPECT_EQ(run.numRows(), 100);
}

TEST_F(PrestoOutputTest, partitionedOutputBehindCpuOperator) {
  // Patch 150: an output with several destinations moves to the GPU only
  // behind an operator that produces GPU batches. RowNumber has no GPU
  // form, so the pipeline behind it has no device work: there
  // exec::PartitionedOutput stays as it is, with no CudfFromVelox in front
  // of it. One destination behind the same operator is serialized on the
  // GPU, as before the patch.
  auto input = makeFlatRows(1'000, 16, true);
  struct TestCase {
    std::string name;
    std::function<PlanBuilder&(PlanBuilder&)> output;
    int numDestinations;
    std::set<std::string> outputOperators;
  };
  std::vector<TestCase> testCases = {
      {"hash",
       [](PlanBuilder& builder) -> PlanBuilder& {
         return builder.partitionedOutput({"l"}, 5);
       },
       5,
       {"PartitionedOutput"}},
      {"roundRobin",
       [](PlanBuilder& builder) -> PlanBuilder& {
         return builder.partitionedOutput(
             {},
             5,
             false,
             std::make_shared<exec::RoundRobinPartitionFunctionSpec>());
       },
       5,
       {"PartitionedOutput"}},
      {"single",
       [](PlanBuilder& builder) -> PlanBuilder& {
         return builder.partitionedOutput({}, 1);
       },
       1,
       {"CudfFromVelox", "CudfPrestoOutput"}},
  };
  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.name);
    core::PlanNodeId rowNumberId;
    core::PlanNodeId outputId;
    PlanBuilder builder;
    builder.values({input}).rowNumber({}).capturePlanNodeId(rowNumberId);
    auto plan = testCase.output(builder).capturePlanNodeId(outputId).planNode();
    auto run = execute(
        plan,
        {{cudf_velox::CudfConfig::kCudfAllowCpuFallback, "true"}},
        testCase.numDestinations);
    EXPECT_EQ(
        operatorTypes(*run.task, rowNumberId),
        std::set<std::string>{"RowNumber"});
    EXPECT_EQ(operatorTypes(*run.task, outputId), testCase.outputOperators);
    EXPECT_EQ(totalRows(run), input->size());
  }
}

TEST_F(PrestoOutputTest, lz4Pages) {
  // Small pages make several waves of pages, compressed on the GPU and read
  // back by the Presto serde with the LZ4 codec. Pages of the flat types take
  // the compressed or the uncompressed form by their ratio; the compressible
  // rows take the compressed one.
  constexpr int64_t kPageBytes = 8 << 10;
  for (bool compressible : {false, true}) {
    SCOPED_TRACE(fmt::format("compressible = {}", compressible));
    std::vector<RowVectorPtr> inputs;
    if (compressible) {
      inputs = {
          makeCompressibleRows(40'000, 18, true),
          makeCompressibleRows(40'000, 19, false)};
    } else {
      inputs = {
          makeFlatRows(20'000, 20, true), makeFlatRows(20'000, 21, false)};
    }
    core::PlanNodeId outputId;
    PlanBuilder builder;
    builder.values(inputs);
    auto plan = passThrough(builder)
                    .partitionedOutput({}, 1)
                    .capturePlanNodeId(outputId)
                    .planNode();
    auto run = assertSameRowsAsCpuPath(plan, outputId, lz4Config(kPageBytes));
    const auto& pages = run.destinations[0];
    ASSERT_GT(pages.pages.size(), 20);
    assertEqualVectors(concat(inputs), concat(pages.pages));
    const auto numCompressed =
        checkLz4Headers(pages, 0, compressible ? kCompressibleAbove : -1);
    const auto stats = outputStats(run, outputId);
    EXPECT_EQ(
        stats.at(std::string(Operator::kShuffleCompressionKind)).sum,
        static_cast<int64_t>(common::CompressionKind::CompressionKind_LZ4));
    EXPECT_GT(stats.at("compressionInputBytes").sum, 0);
    EXPECT_LE(
        stats.at("compressedBytes").sum, stats.at("compressionInputBytes").sum);
    EXPECT_EQ(stats.count("compressionSkippedBytes"), 0);
    EXPECT_GT(stats.at("pageCompressionNanos").sum, 0);
    if (compressible) {
      EXPECT_GT(numCompressed, pages.pages.size() / 2);
      EXPECT_LT(
          stats.at("compressedBytes").sum,
          stats.at("compressionInputBytes").sum / 2);
    }
  }
}

TEST_F(PrestoOutputTest, lz4ConfigUnderNoneShuffleWritesUncompressedPages) {
  // Patch 95: the Presto deserializer decodes a page with the codec of the
  // query's shuffle compression, not with the one its marker names: under
  // NONE a compressed page fails with "NoCompressionCodec: invalid
  // uncompressed length" (the HTTP exchange of 5 of 12 telemetry queries on
  // 2026-11-08 with cudf.presto_output_compression=lz4 in the worker config).
  // So under NONE the GPU writes uncompressed pages whatever that key says,
  // and the consumer reads them with the NONE codec.
  constexpr int64_t kPageBytes = 8 << 10;
  std::vector<RowVectorPtr> inputs = {
      makeCompressibleRows(40'000, 24, true),
      makeCompressibleRows(40'000, 25, false)};
  core::PlanNodeId outputId;
  PlanBuilder builder;
  builder.values(inputs);
  auto plan = passThrough(builder)
                  .partitionedOutput({}, 1)
                  .capturePlanNodeId(outputId)
                  .planNode();
  auto config = lz4Config(kPageBytes);
  config[core::QueryConfig::kShuffleCompressionKind] = "none";
  config[cudf_velox::CudfConfig::kCudfPrestoOutputPageBytes] =
      std::to_string(kPageBytes);
  auto run = assertSameRowsAsCpuPath(plan, outputId, config);
  const auto& pages = run.destinations[0];
  ASSERT_GT(pages.pages.size(), 2);
  assertEqualVectors(concat(inputs), concat(pages.pages));
  EXPECT_EQ(checkLz4Headers(pages), 0) << "a page was compressed under NONE";
  const auto stats = outputStats(run, outputId);
  EXPECT_EQ(
      stats.at(std::string(Operator::kShuffleCompressionKind)).sum,
      static_cast<int64_t>(common::CompressionKind::CompressionKind_NONE));
  EXPECT_EQ(stats.count("compressionInputBytes"), 0);
}

TEST_F(PrestoOutputTest, lz4ChecksummedPages) {
  // With the Presto listener installed, a compressed page carries the CRC32
  // of its compressed body, which the deserializer verifies.
  bufferManager_->setListenerFactory([]() {
    return std::make_unique<serializer::presto::PrestoOutputStreamListener>();
  });
  std::vector<RowVectorPtr> inputs = {
      makeCompressibleRows(30'000, 22, true),
      makeCompressibleRows(10'000, 23, false)};
  core::PlanNodeId outputId;
  PlanBuilder builder;
  builder.values(inputs);
  auto plan = passThrough(builder)
                  .partitionedOutput({}, 1)
                  .capturePlanNodeId(outputId)
                  .planNode();
  auto run = assertSameRowsAsCpuPath(plan, outputId, lz4Config(16 << 10));
  const auto& pages = run.destinations[0];
  ASSERT_GT(pages.pages.size(), 10);
  assertEqualVectors(concat(inputs), concat(pages.pages));
  EXPECT_GT(
      checkLz4Headers(
          pages,
          serializer::presto::detail::kCheckSumBitMask,
          kCompressibleAbove),
      pages.pages.size() / 2);

  // The checksum covers the compressed body: a damaged compressed page is
  // rejected before it is decompressed.
  size_t compressedPage = 0;
  while (compressedPage < pages.pages.size() &&
         !(pages.header(compressedPage).pageCodecMarker &
           serializer::presto::detail::kCompressedBitMask)) {
    ++compressedPage;
  }
  ASSERT_LT(compressedPage, pages.pages.size());
  auto damaged = pages.pageBytes[compressedPage];
  damaged[damaged.size() / 2] ^= 0x5a;
  serializer::presto::PrestoVectorSerde::PrestoOptions options;
  options.compressionKind = common::CompressionKind::CompressionKind_LZ4;
  VELOX_ASSERT_THROW(
      deserialize(
          folly::IOBuf::copyBuffer(damaged.data(), damaged.size()),
          asRowType(plan->outputType()),
          options),
      "corrupted");
}

TEST_F(PrestoOutputTest, lz4KeepsIncompressiblePagesUncompressed) {
  // Pages that LZ4 does not shrink below the minimum compression ratio go out
  // uncompressed: random bytes under the default ratio, and compressible rows
  // under a ratio no LZ4 output reaches.
  struct TestCase {
    std::string name;
    RowVectorPtr input;
    std::string minCompressionRatio;
  };
  std::vector<TestCase> testCases = {
      {"random bytes", makeIncompressibleRows(10'000, 25), "0.8"},
      {"tiny ratio", makeCompressibleRows(30'000, 26, true), "0.001"},
  };
  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.name);
    core::PlanNodeId outputId;
    PlanBuilder builder;
    builder.values({testCase.input});
    auto plan = passThrough(builder)
                    .partitionedOutput({}, 1)
                    .capturePlanNodeId(outputId)
                    .planNode();
    auto config = lz4Config(16 << 10);
    config[cudf_velox::CudfConfig::kCudfPrestoOutputMinCompressionRatio] =
        testCase.minCompressionRatio;
    auto run = assertSameRowsAsCpuPath(plan, outputId, config);
    const auto& pages = run.destinations[0];
    ASSERT_GT(pages.pages.size(), 10);
    assertEqualVectors(testCase.input, concat(pages.pages));
    EXPECT_EQ(checkLz4Headers(pages), 0);
    const auto stats = outputStats(run, outputId);
    EXPECT_GT(stats.at("compressionInputBytes").sum, 0);
    EXPECT_EQ(
        stats.at("compressedBytes").sum, stats.at("compressionInputBytes").sum);
  }
}

TEST_F(PrestoOutputTest, lz4ChunkLimit) {
  // A page body over nvcomp's 16 MiB LZ4 chunk is not compressed, and is
  // counted as skipped; the same rows in smaller pages are.
  constexpr vector_size_t kRows = cudf_velox::CudfPrestoOutput::kMaxPageRows;
  auto values = makeFlatVector<int64_t>(
      kRows, [](auto row) { return static_cast<int64_t>(row / 64); });
  auto input = makeRowVector({values, values, values});
  core::PlanNodeId outputId;
  PlanBuilder builder;
  builder.values({input});
  auto plan = passThrough(builder)
                  .partitionedOutput({}, 1)
                  .capturePlanNodeId(outputId)
                  .planNode();

  auto run = execute(plan, lz4Config(64LL << 20));
  EXPECT_EQ(
      operatorTypes(*run.task, outputId),
      std::set<std::string>{"CudfPrestoOutput"});
  ASSERT_EQ(run.pages().size(), 1);
  assertEqualVectors(input, run.pages()[0]);
  const auto header = run.destinations[0].header(0);
  EXPECT_EQ(header.pageCodecMarker, 0);
  EXPECT_GT(header.uncompressedSize, 16 << 20);
  auto stats = outputStats(run, outputId);
  EXPECT_EQ(stats.at("compressionSkippedBytes").sum, header.uncompressedSize);
  EXPECT_EQ(stats.count("compressionInputBytes"), 0);

  run = execute(plan, lz4Config(8 << 20));
  ASSERT_GE(run.pages().size(), 3);
  assertEqualVectors(input, concat(run.pages()));
  EXPECT_EQ(
      checkLz4Headers(run.destinations[0], 0, kCompressibleAbove),
      run.pages().size());
  stats = outputStats(run, outputId);
  EXPECT_EQ(stats.count("compressionSkippedBytes"), 0);
}

TEST_F(PrestoOutputTest, lz4ShuffleCompression) {
  // An LZ4 shuffle compression is served by the GPU when its pages are LZ4
  // compressed, and stays with PartitionedOutput otherwise, as cpuOutputs
  // checks.
  auto input = makeCompressibleRows(5'000, 27, true);
  core::PlanNodeId outputId;
  PlanBuilder builder;
  builder.values({input});
  auto plan = passThrough(builder)
                  .partitionedOutput({}, 1)
                  .capturePlanNodeId(outputId)
                  .planNode();
  auto config = lz4Config(16 << 10);
  config[core::QueryConfig::kShuffleCompressionKind] = "lz4";
  auto run = assertSameRowsAsCpuPath(plan, outputId, config);
  assertEqualVectors(input, concat(run.pages()));
  EXPECT_GT(checkLz4Headers(run.destinations[0], 0, kCompressibleAbove), 0);
}

TEST_F(PrestoOutputTest, invalidCompressionConfig) {
  auto input = makeCompressibleRows(100, 28, false);
  PlanBuilder builder;
  builder.values({input});
  auto plan = passThrough(builder).partitionedOutput({}, 1).planNode();
  struct TestCase {
    std::string key;
    std::string value;
    std::string message;
  };
  std::vector<TestCase> testCases = {
      {cudf_velox::CudfConfig::kCudfPrestoOutputCompression,
       "zstd",
       "must be none or lz4"},
      {cudf_velox::CudfConfig::kCudfPrestoOutputMinCompressionRatio,
       "1.5",
       "must be in (0, 1]"},
      {cudf_velox::CudfConfig::kCudfPrestoOutputLz4PageBytes,
       "0",
       "must be positive"},
  };
  for (const auto& testCase : testCases) {
    SCOPED_TRACE(testCase.key);
    auto config = lz4Config(16 << 10);
    config[testCase.key] = testCase.value;
    auto task = makeTask(plan, config);
    // The operator is created in Task::start(), which rethrows after failing
    // the task.
    std::string message;
    try {
      task->start(1);
      ASSERT_TRUE(waitForTaskFailure(task.get(), 10'000'000));
      message = task->errorMessage();
    } catch (const VeloxUserError& e) {
      message = e.message();
    }
    EXPECT_NE(message.find(testCase.message), std::string::npos) << message;
  }
}

} // namespace
