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
#include "velox/experimental/cudf/exec/CudfBatchConcat.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/exec/Utilities.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"

#include "velox/common/base/Exceptions.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/exec/Driver.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/Task.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"

#include <rmm/aligned.hpp>
#include <rmm/error.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>
#include <cuda/stream_ref>

#include <fmt/format.h>

using namespace facebook::velox;
using namespace facebook::velox::exec;
using namespace facebook::velox::exec::test;
using namespace facebook::velox::cudf_velox;

namespace {

// Reports a fixed byte estimate so tests can drive the byte target without
// large allocations.
class EstimatedSizeCudfVector final : public CudfVector {
 public:
  EstimatedSizeCudfVector(
      memory::MemoryPool* pool,
      TypePtr type,
      vector_size_t size,
      std::unique_ptr<cudf::table>&& table,
      cuda::stream_ref stream,
      uint64_t estimatedSizeBytes)
      : CudfVector(pool, type, size, std::move(table), stream),
        estimatedSizeBytes_(estimatedSizeBytes) {}

  uint64_t estimateFlatSize() const override {
    return estimatedSizeBytes_;
  }

 private:
  const uint64_t estimatedSizeBytes_;
};

// Patch 94: a non-blocking CUDA stream of the test's own (see
// failedConcatenateLeavesInputsBoundToOutputStream).
class TestStream {
 public:
  TestStream() {
    auto status = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
    VELOX_CHECK(
        status == cudaSuccess,
        "cudaStreamCreateWithFlags failed: {}",
        cudaGetErrorString(status));
  }
  ~TestStream() {
    if (stream_ != nullptr) {
      cudaStreamSynchronize(stream_);
      cudaStreamDestroy(stream_);
    }
  }
  TestStream(const TestStream&) = delete;
  TestStream& operator=(const TestStream&) = delete;
  cuda::stream_ref ref() const {
    return cuda::stream_ref{stream_};
  }
  void sync() const {
    VELOX_CHECK(cudaStreamSynchronize(stream_) == cudaSuccess);
  }

 private:
  cudaStream_t stream_{nullptr};
};

// Patch 94: a device memory resource that fails the first allocation of at
// least 'threshold' bytes with rmm::out_of_memory and forwards the others.
// Copies share the state, as a resource_ref may copy it.
class ThrowingDeviceResource {
 public:
  ThrowingDeviceResource(
      rmm::device_async_resource_ref upstream,
      std::size_t threshold)
      : upstream_(upstream), state_(std::make_shared<State>(threshold)) {}

  void* allocate(
      cuda::stream_ref stream,
      std::size_t bytes,
      std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) {
    failIfDue(bytes);
    return upstream_.allocate(stream, bytes, alignment);
  }

  void deallocate(
      cuda::stream_ref stream,
      void* ptr,
      std::size_t bytes,
      std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept {
    upstream_.deallocate(stream, ptr, bytes, alignment);
  }

  void* allocate_sync(
      std::size_t bytes,
      std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) {
    failIfDue(bytes);
    return upstream_.allocate_sync(bytes, alignment);
  }

  void deallocate_sync(
      void* ptr,
      std::size_t bytes,
      std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept {
    upstream_.deallocate_sync(ptr, bytes, alignment);
  }

  bool operator==(const ThrowingDeviceResource& other) const noexcept {
    return state_ == other.state_;
  }

  bool operator!=(const ThrowingDeviceResource& other) const noexcept {
    return state_ != other.state_;
  }

  int failures() const {
    return state_->failures;
  }

  friend void get_property(
      const ThrowingDeviceResource&,
      cuda::mr::device_accessible) noexcept {}

 private:
  struct State {
    explicit State(std::size_t threshold) : threshold(threshold) {}
    const std::size_t threshold;
    int failures{0};
  };

  void failIfDue(std::size_t bytes) {
    if (state_->failures == 0 && bytes >= state_->threshold) {
      ++state_->failures;
      throw rmm::out_of_memory("injected concatenate allocation");
    }
  }

  rmm::device_async_resource_ref upstream_;
  std::shared_ptr<State> state_;
};

class CudfBatchConcatTest : public OperatorTestBase {
 protected:
  void SetUp() override {
    OperatorTestBase::SetUp();
    CudfConfig::getInstance().debugEnabled = true;
    CudfConfig::getInstance().allowCpuFallback = false;
    // Patch 99-batching: a buffer with columns hands its inputs on one at a
    // time while the device is low on memory, which would change the output
    // counts these tests assert on a loaded test GPU. Pin "not low"; the
    // pressure tests set "low" themselves.
    setDeviceMemoryLowForTesting(false);
    // Patch 125: the CudfBatchConcat behind a local exchange that feeds a GPU
    // projection would merge the fragments createFragmentedSource() emits
    // before they reach the aggregation whose batch counts the cases below
    // assert. Pinned off; the Patch 125 cases set it themselves.
    CudfConfig::getInstance().exchangeBatchConcatEnabled = false;
    cudf_velox::registerCudf();
  }

  void TearDown() override {
    auto& config = CudfConfig::getInstance();
    config.concatOptimizationEnabled = false;
    config.batchSizeMinThreshold = 100'000;
    config.batchSizeMinBytes.reset();
    config.batchSizeMaxThreshold.reset();
    config.batchFlushFreeFraction = 0.35;
    config.exchangeBatchConcatEnabled = true; // Patch 125: the defaults
    config.exchangeBatchConcatRows = 0;
    config.exchangeBatchConcatBytes = 256LL << 20;
    setDeviceMemoryLowForTesting(std::nullopt);
    cudf_velox::unregisterCudf();
    OperatorTestBase::TearDown();
  }

  void updateCudfConfig(int32_t min, std::optional<int32_t> max) {
    auto& config = CudfConfig::getInstance();
    config.batchSizeMinBytes.reset();
    config.batchSizeMinThreshold = min;
    config.batchSizeMaxThreshold = max;
  }

  void updateCudfByteConfig(uint64_t minBytes, std::optional<int32_t> maxRows) {
    auto& config = CudfConfig::getInstance();
    config.batchSizeMinBytes = minBytes;
    config.batchSizeMaxThreshold = maxRows;
  }

  CudfVectorPtr toCudfVector(
      const RowVectorPtr& input,
      std::optional<uint64_t> estimatedSizeBytes = std::nullopt) {
    auto stream = cudfGlobalStreamPool().get_stream();
    std::unique_ptr<cudf::table> table;
    if (input->childrenSize() == 0) {
      table = std::make_unique<cudf::table>();
    } else {
      table =
          with_arrow::toCudfTable(input, pool_.get(), stream, get_output_mr());
    }

    if (estimatedSizeBytes.has_value()) {
      return std::make_shared<EstimatedSizeCudfVector>(
          pool_.get(),
          input->type(),
          input->size(),
          std::move(table),
          stream,
          estimatedSizeBytes.value());
    }
    return std::make_shared<CudfVector>(
        pool_.get(), input->type(), input->size(), std::move(table), stream);
  }

  core::PlanNodePtr createAggregationPlan(const RowVectorPtr& input) {
    return PlanBuilder()
        .values({input})
        .singleAggregation({}, {"count(*)"})
        .planNode();
  }

  std::shared_ptr<Task> createTask(const core::PlanNodePtr& planNode) {
    core::PlanFragment planFragment;
    planFragment.planNode = planNode->sources().front();
    return Task::create(
        "CudfBatchConcatTest",
        std::move(planFragment),
        0,
        core::QueryCtx::create(driverExecutor_.get()),
        Task::ExecutionMode::kParallel);
  }

  template <typename T>
  FlatVectorPtr<T> makeFlatSequence(T start, vector_size_t size) {
    return makeFlatVector<T>(size, [start](auto row) { return start + row; });
  }

  // Builds fragmented input via localPartitionRoundRobin to prevent Values
  // from coalescing small batches.
  core::PlanNodePtr createFragmentedSource(
      const std::vector<RowVectorPtr>& vectors,
      std::shared_ptr<core::PlanNodeIdGenerator> generator) {
    std::vector<core::PlanNodePtr> sources;
    for (const auto& vec : vectors) {
      sources.push_back(PlanBuilder(generator).values({vec}).planNode());
    }
    return PlanBuilder(generator).localPartitionRoundRobin(sources).planNode();
  }

  // Returns the CudfBatchConcat stats for the given plan node, or nullptr if
  // CudfBatchConcat wasn't inserted for that node.
  std::unique_ptr<PlanNodeStats> getConcatStats(
      const std::shared_ptr<Task>& task,
      const core::PlanNodeId& aggNodeId) {
    auto planStats = toPlanStats(task->taskStats());
    auto nodeIt = planStats.find(aggNodeId);
    if (nodeIt == planStats.end()) {
      return nullptr;
    }
    auto opIt = nodeIt->second.operatorStats.find("CudfBatchConcat");
    if (opIt == nodeIt->second.operatorStats.end()) {
      return nullptr;
    }
    // Move out: planStats is destroyed on return.
    return std::move(opIt->second);
  }
};

} // namespace

TEST_F(CudfBatchConcatTest, singleColumnBearingInputPassesThrough) {
  updateCudfConfig(/*min=*/4, /*max=*/std::nullopt);

  auto input = makeRowVector({makeFlatSequence<int64_t>(0, 4)});
  auto plan = PlanBuilder()
                  .values({input})
                  .singleAggregation({}, {"sum(c0)"})
                  .planNode();
  auto task = createTask(plan);
  DriverCtx driverCtx(task, 0, 0, 0, 0);
  CudfBatchConcat concat(0, &driverCtx, plan);

  auto cudfInput = toCudfVector(input);
  concat.addInput(cudfInput);
  auto output = concat.getOutput();

  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output.get(), cudfInput.get())
      << "A single column-bearing input must not be materialized by concat";
  concat.close();
}

// Verifies flushing at the byte target. The single concatenated batch measures
// below the target its inputs met, and must be emitted rather than re-buffered.
// Patch 99-batching: the row target flushes too, but 10 to 30 rows stay far
// below the fixture's 100k-row default, so only the bytes decide here.
TEST_F(CudfBatchConcatTest, flushesAtByteTarget) {
  constexpr vector_size_t kRowsPerBatch = 10;
  constexpr uint64_t kTargetBytes = 1'000'000;
  auto input = makeRowVector({makeFlatSequence<int64_t>(0, kRowsPerBatch)});

  updateCudfByteConfig(/*minBytes=*/kTargetBytes, /*maxRows=*/std::nullopt);
  auto plan = createAggregationPlan(input);
  auto task = createTask(plan);
  DriverCtx driverCtx(task, 0, 0, 0, 0);
  CudfBatchConcat concat(0, &driverCtx, plan);

  concat.addInput(toCudfVector(input, kTargetBytes / 2));
  EXPECT_TRUE(concat.needsInput());
  EXPECT_EQ(concat.getOutput(), nullptr);

  concat.addInput(toCudfVector(input, kTargetBytes / 2));
  EXPECT_FALSE(concat.needsInput());
  auto output = concat.getOutput();
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output->size(), 2 * kRowsPerBatch);
  EXPECT_LT(output->estimateFlatSize(), kTargetBytes);

  // A below-target input waits for noMoreInput.
  concat.addInput(toCudfVector(input, kTargetBytes / 2));
  EXPECT_EQ(concat.getOutput(), nullptr);
  EXPECT_FALSE(concat.isFinished());

  concat.noMoreInput();
  output = concat.getOutput();
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output->size(), kRowsPerBatch);
  EXPECT_TRUE(concat.isFinished());
  concat.close();
}

// Verifies that a split's below-target tail stays buffered and its bytes count
// towards the next flush. Patch 99-batching: rows flush as well, but every
// count here stays far below the fixture's 100k-row default.
TEST_F(CudfBatchConcatTest, byteTargetRetainsSplitTailBytes) {
  constexpr vector_size_t kRowsPerBatch = 20;
  // Inputs are grouped whole, so two 20-row inputs cannot share a 25-row batch
  // and every flush of two inputs splits into two outputs.
  constexpr int32_t kMaxRows = 25;
  constexpr uint64_t kTargetBytes = 1'000'000;
  auto input = makeRowVector({makeFlatSequence<int64_t>(0, kRowsPerBatch)});

  updateCudfByteConfig(/*minBytes=*/kTargetBytes, /*maxRows=*/kMaxRows);
  auto plan = createAggregationPlan(input);
  auto task = createTask(plan);
  DriverCtx driverCtx(task, 0, 0, 0, 0);
  CudfBatchConcat concat(0, &driverCtx, plan);

  concat.addInput(toCudfVector(input, kTargetBytes / 2));
  concat.addInput(toCudfVector(input, kTargetBytes / 2));
  auto output = concat.getOutput();
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output->size(), kRowsPerBatch);
  EXPECT_EQ(concat.getOutput(), nullptr) << "The tail must stay buffered";

  // One byte short on its own, so this flushes only if the tail is counted.
  ASSERT_TRUE(concat.needsInput());
  concat.addInput(toCudfVector(input, kTargetBytes - 1));
  EXPECT_FALSE(concat.needsInput());
  output = concat.getOutput();
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output->size(), kRowsPerBatch);

  concat.noMoreInput();
  output = concat.getOutput();
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output->size(), kRowsPerBatch);
  EXPECT_TRUE(concat.isFinished());
  concat.close();
}

// Patch 99-batching: an unset cudf.batch_size_min_bytes means the operator's
// default byte target, not rows only, so a buffer of long strings flushes by
// bytes long before the worker's 10M-row target. Replaces
// usesRowTargetWhenByteTargetIsNotConfigured, whose premise (bytes ignored
// without a configured target) no longer holds.
TEST_F(CudfBatchConcatTest, usesDefaultByteTargetWhenNoneIsConfigured) {
  constexpr vector_size_t kRowsPerBatch = 10;
  constexpr uint64_t kTarget = CudfBatchConcat::kDefaultTargetBytes;
  auto input = makeRowVector({makeFlatSequence<int64_t>(0, kRowsPerBatch)});

  // Row target out of reach, so only bytes can flush.
  updateCudfConfig(/*min=*/100 * kRowsPerBatch, /*max=*/std::nullopt);
  ASSERT_FALSE(CudfConfig::getInstance().batchSizeMinBytes.has_value());
  auto plan = createAggregationPlan(input);
  auto task = createTask(plan);
  DriverCtx driverCtx(task, 0, 0, 0, 0);
  CudfBatchConcat concat(0, &driverCtx, plan);

  // One input estimated at the default target flushes on its own, unchanged.
  auto large = toCudfVector(input, kTarget);
  concat.addInput(large);
  EXPECT_FALSE(concat.needsInput());
  auto output = concat.getOutput();
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output.get(), large.get())
      << "A single input at the target passes through without a copy";

  // Smaller inputs accumulate until their bytes reach the default target.
  concat.addInput(toCudfVector(input, kTarget / 2));
  EXPECT_TRUE(concat.needsInput());
  EXPECT_EQ(concat.getOutput(), nullptr);

  concat.addInput(toCudfVector(input, kTarget / 2));
  EXPECT_FALSE(concat.needsInput());
  output = concat.getOutput();
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output->size(), 2 * kRowsPerBatch);
  concat.close();
}

// Patch 99-batching: with a byte target set, the row target still flushes
// when it is reached first. Before, a byte target made the rows irrelevant.
TEST_F(CudfBatchConcatTest, rowTargetFlushesWhenReachedBeforeByteTarget) {
  constexpr vector_size_t kRowsPerBatch = 10;
  constexpr uint64_t kTargetBytes = 1'000'000;
  auto input = makeRowVector({makeFlatSequence<int64_t>(0, kRowsPerBatch)});

  updateCudfByteConfig(/*minBytes=*/kTargetBytes, /*maxRows=*/std::nullopt);
  CudfConfig::getInstance().batchSizeMinThreshold = 2 * kRowsPerBatch;
  auto plan = createAggregationPlan(input);
  auto task = createTask(plan);
  DriverCtx driverCtx(task, 0, 0, 0, 0);
  CudfBatchConcat concat(0, &driverCtx, plan);

  // Tiny byte estimates: only the rows can flush.
  concat.addInput(toCudfVector(input, 1));
  EXPECT_TRUE(concat.needsInput());
  EXPECT_EQ(concat.getOutput(), nullptr);

  concat.addInput(toCudfVector(input, 1));
  EXPECT_FALSE(concat.needsInput());
  auto output = concat.getOutput();
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output->size(), 2 * kRowsPerBatch);
  concat.close();
}

// Patch 99-batching: while the device is low on memory, a below-target buffer
// with columns stops taking input and hands its inputs on one at a time,
// unchanged: no cudf::concatenate, so nothing is allocated under pressure.
// Buffering resumes once memory recovers, and the emitted inputs no longer
// count towards the targets.
TEST_F(CudfBatchConcatTest, flushesWithoutConcatenatingWhenDeviceMemoryLow) {
  constexpr vector_size_t kRowsPerBatch = 10;
  constexpr uint64_t kTarget = CudfBatchConcat::kDefaultTargetBytes;
  auto input = makeRowVector({makeFlatSequence<int64_t>(0, kRowsPerBatch)});

  // Row target out of reach, so only bytes or memory pressure can flush.
  updateCudfConfig(/*min=*/100 * kRowsPerBatch, /*max=*/std::nullopt);
  auto plan = createAggregationPlan(input);
  auto task = createTask(plan);
  DriverCtx driverCtx(task, 0, 0, 0, 0);
  CudfBatchConcat concat(0, &driverCtx, plan);

  // Two below-target inputs are buffered while memory is fine.
  auto first = toCudfVector(input, kTarget / 4);
  auto second = toCudfVector(input, kTarget / 4);
  concat.addInput(first);
  concat.addInput(second);
  EXPECT_TRUE(concat.needsInput());
  EXPECT_EQ(concat.getOutput(), nullptr);

  // Low memory: the buffer takes no more input and drains input by input.
  setDeviceMemoryLowForTesting(true);
  EXPECT_FALSE(concat.needsInput());
  auto output = concat.getOutput();
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output.get(), first.get())
      << "Under pressure an input is handed on unchanged, not concatenated";
  EXPECT_FALSE(concat.needsInput());
  output = concat.getOutput();
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output.get(), second.get());
  EXPECT_TRUE(concat.needsInput()) << "An empty buffer takes input again";
  EXPECT_EQ(concat.getOutput(), nullptr);
  EXPECT_FALSE(concat.isFinished());

  // Memory recovered: buffering resumes, and the two quarters that left no
  // longer count. Half the target on its own must wait; with the quarters
  // still counted it would flush here.
  setDeviceMemoryLowForTesting(false);
  concat.addInput(toCudfVector(input, kTarget / 2));
  EXPECT_TRUE(concat.needsInput());
  EXPECT_EQ(concat.getOutput(), nullptr);

  concat.addInput(toCudfVector(input, kTarget / 2));
  EXPECT_FALSE(concat.needsInput());
  output = concat.getOutput();
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output->size(), 2 * kRowsPerBatch);

  concat.noMoreInput();
  EXPECT_TRUE(concat.isFinished());
  concat.close();
}

// Patch 99-batching: the pressure path runs before the normal flush, so with
// the target reached and the device low on memory the inputs are still handed
// on unchanged. The normal flush would concatenate the target plus the input
// that crossed it, a whole-file scan chunk of several GB included, while the
// device is low. The drain after noMoreInput() is not preempted.
TEST_F(CudfBatchConcatTest, pressureFlushPreemptsConcatenationAtTarget) {
  constexpr vector_size_t kRowsPerBatch = 10;
  constexpr uint64_t kTarget = CudfBatchConcat::kDefaultTargetBytes;
  auto input = makeRowVector({makeFlatSequence<int64_t>(0, kRowsPerBatch)});

  updateCudfConfig(/*min=*/100 * kRowsPerBatch, /*max=*/std::nullopt);
  auto plan = createAggregationPlan(input);
  auto task = createTask(plan);
  DriverCtx driverCtx(task, 0, 0, 0, 0);
  CudfBatchConcat concat(0, &driverCtx, plan);

  // The two halves reach the target while memory is fine.
  auto first = toCudfVector(input, kTarget / 2);
  auto second = toCudfVector(input, kTarget / 2);
  concat.addInput(first);
  concat.addInput(second);
  EXPECT_FALSE(concat.needsInput());

  // Low memory before the flush: no concatenate, the inputs leave as they are.
  setDeviceMemoryLowForTesting(true);
  auto output = concat.getOutput();
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output.get(), first.get())
      << "With the target reached, pressure still hands the inputs on "
         "unchanged";
  EXPECT_FALSE(concat.needsInput());
  output = concat.getOutput();
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output.get(), second.get());
  EXPECT_TRUE(concat.needsInput());
  EXPECT_EQ(concat.getOutput(), nullptr);

  // The final drain is not preempted: after noMoreInput() what is left is
  // concatenated, bounded by the target plus one input, under pressure too.
  setDeviceMemoryLowForTesting(false);
  concat.addInput(toCudfVector(input, 1));
  concat.addInput(toCudfVector(input, 1));
  setDeviceMemoryLowForTesting(true);
  concat.noMoreInput();
  EXPECT_FALSE(concat.needsInput());
  output = concat.getOutput();
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output->size(), 2 * kRowsPerBatch)
      << "The drain after noMoreInput() merges what is left";
  EXPECT_TRUE(concat.isFinished());
  concat.close();
}

// Patch 99-batching: cudf.batch_flush_free_fraction=0 turns the pressure
// flush off; the buffer then accumulates to its targets however low the
// device memory reads.
TEST_F(CudfBatchConcatTest, flushFreeFractionOfZeroTurnsPressureFlushOff) {
  constexpr vector_size_t kRowsPerBatch = 10;
  constexpr uint64_t kTarget = CudfBatchConcat::kDefaultTargetBytes;
  auto input = makeRowVector({makeFlatSequence<int64_t>(0, kRowsPerBatch)});

  updateCudfConfig(/*min=*/100 * kRowsPerBatch, /*max=*/std::nullopt);
  CudfConfig::getInstance().batchFlushFreeFraction = 0;
  auto plan = createAggregationPlan(input);
  auto task = createTask(plan);
  DriverCtx driverCtx(task, 0, 0, 0, 0);
  CudfBatchConcat concat(0, &driverCtx, plan);

  setDeviceMemoryLowForTesting(true);
  concat.addInput(toCudfVector(input, kTarget / 4));
  EXPECT_TRUE(concat.needsInput())
      << "With the pressure flush off, a below-target buffer keeps taking "
         "input";
  EXPECT_EQ(concat.getOutput(), nullptr);

  concat.addInput(toCudfVector(input, kTarget / 4));
  EXPECT_TRUE(concat.needsInput());
  EXPECT_EQ(concat.getOutput(), nullptr);

  concat.addInput(toCudfVector(input, kTarget / 2));
  EXPECT_FALSE(concat.needsInput());
  auto output = concat.getOutput();
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output->size(), 3 * kRowsPerBatch);
  concat.close();
}

// Patch 99-batching: the fraction is validated at construction as well as at
// parse time, because the operator reads the config instance directly.
TEST_F(CudfBatchConcatTest, rejectsFlushFreeFractionOutOfRange) {
  auto input = makeRowVector({makeFlatVector<int64_t>({1})});
  auto plan = createAggregationPlan(input);
  auto task = createTask(plan);
  DriverCtx driverCtx(task, 0, 0, 0, 0);
  CudfConfig::getInstance().batchFlushFreeFraction = 1.5;

  VELOX_ASSERT_THROW(
      CudfBatchConcat(0, &driverCtx, plan),
      "cuDF BatchConcat flush free fraction must be in [0, 1]");
}

// Patch 99-batching: zero-column inputs hold no device memory, so memory
// pressure does not flush them; they wait for the row target as before.
TEST_F(CudfBatchConcatTest, zeroColumnVectorsIgnoreDeviceMemoryPressure) {
  constexpr vector_size_t kRowsPerBatch = 10;
  auto input = std::make_shared<RowVector>(
      pool_.get(),
      ROW({}, {}),
      BufferPtr(nullptr),
      kRowsPerBatch,
      std::vector<VectorPtr>{},
      std::nullopt);

  updateCudfConfig(/*min=*/2 * kRowsPerBatch, /*max=*/std::nullopt);
  auto plan = createAggregationPlan(input);
  auto task = createTask(plan);
  DriverCtx driverCtx(task, 0, 0, 0, 0);
  CudfBatchConcat concat(0, &driverCtx, plan);

  setDeviceMemoryLowForTesting(true);
  concat.addInput(toCudfVector(input));
  EXPECT_TRUE(concat.needsInput())
      << "A zero-column buffer keeps accumulating under memory pressure";
  EXPECT_EQ(concat.getOutput(), nullptr);

  concat.addInput(toCudfVector(input));
  EXPECT_FALSE(concat.needsInput());
  auto output = concat.getOutput();
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output->size(), 2 * kRowsPerBatch);
  concat.close();
}

// Patch 99-batching: cudf.batch_size_min_bytes=0 turns the byte target off,
// so the rows alone decide as before the patch (the Patch 98 behaviour,
// available without a rebuild), like 0 for the UCX output's byte cap.
// Replaces rejectsZeroByteTarget.
TEST_F(CudfBatchConcatTest, byteTargetOfZeroMeansRowsOnly) {
  constexpr vector_size_t kRowsPerBatch = 10;
  auto input = makeRowVector({makeFlatSequence<int64_t>(0, kRowsPerBatch)});

  updateCudfByteConfig(/*minBytes=*/0, /*maxRows=*/std::nullopt);
  CudfConfig::getInstance().batchSizeMinThreshold = 2 * kRowsPerBatch;
  auto plan = createAggregationPlan(input);
  auto task = createTask(plan);
  DriverCtx driverCtx(task, 0, 0, 0, 0);
  CudfBatchConcat concat(0, &driverCtx, plan);

  // An input estimated far above the default byte target waits for the rows.
  const uint64_t kHugeEstimate = 4 * CudfBatchConcat::kDefaultTargetBytes;
  concat.addInput(toCudfVector(input, kHugeEstimate));
  EXPECT_TRUE(concat.needsInput());
  EXPECT_EQ(concat.getOutput(), nullptr);

  concat.addInput(toCudfVector(input, kHugeEstimate));
  EXPECT_FALSE(concat.needsInput());
  auto output = concat.getOutput();
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output->size(), 2 * kRowsPerBatch);
  concat.close();
}

TEST_F(CudfBatchConcatTest, zeroColumnVectorsUseRowFallback) {
  constexpr vector_size_t kRowsPerBatch = 10;
  auto input = std::make_shared<RowVector>(
      pool_.get(),
      ROW({}, {}),
      BufferPtr(nullptr),
      kRowsPerBatch,
      std::vector<VectorPtr>{},
      std::nullopt);

  // A one-byte target would flush on the first input if bytes were counted.
  updateCudfByteConfig(/*minBytes=*/1, /*maxRows=*/std::nullopt);
  CudfConfig::getInstance().batchSizeMinThreshold = 2 * kRowsPerBatch;
  auto plan = createAggregationPlan(input);
  auto task = createTask(plan);
  DriverCtx driverCtx(task, 0, 0, 0, 0);
  CudfBatchConcat concat(0, &driverCtx, plan);

  concat.addInput(toCudfVector(input));
  EXPECT_TRUE(concat.needsInput());
  EXPECT_EQ(concat.getOutput(), nullptr);

  concat.addInput(toCudfVector(input));
  EXPECT_FALSE(concat.needsInput());
  auto output = concat.getOutput();
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output->size(), 2 * kRowsPerBatch);
  concat.close();
}

// Verifies that CudfBatchConcat is inserted before aggregation and reduces
// the number of batches reaching the aggregation operator.
TEST_F(CudfBatchConcatTest, concatReducesBatchesBeforeAggregation) {
  // 6 batches of 10 rows each = 60 rows total.
  // With min threshold 30, concat should accumulate ~3 batches before flushing,
  // producing fewer output batches than the 6 it received.
  updateCudfConfig(/*min=*/30, /*max=*/std::nullopt);
  CudfConfig::getInstance().concatOptimizationEnabled = true;

  std::vector<RowVectorPtr> vectors;
  for (int i = 0; i < 6; ++i) {
    vectors.push_back(makeRowVector({makeFlatSequence<int64_t>(i * 10, 10)}));
  }
  createDuckDbTable(vectors);

  auto generator = std::make_shared<core::PlanNodeIdGenerator>();
  core::PlanNodeId aggNodeId;

  auto plan = PlanBuilder(generator)
                  .addNode([&](auto id, auto pool) {
                    return createFragmentedSource(vectors, generator);
                  })
                  .singleAggregation({}, {"sum(c0)"})
                  .capturePlanNodeId(aggNodeId)
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .plan(plan)
                  .maxDrivers(1)
                  .assertResults("SELECT sum(c0) FROM tmp");

  auto planStats = toPlanStats(task->taskStats());
  auto& nodeStats = planStats.at(aggNodeId);
  auto concatIt = nodeStats.operatorStats.find("CudfBatchConcat");
  ASSERT_NE(concatIt, nodeStats.operatorStats.end())
      << "CudfBatchConcat should be present in operator stats";

  auto& concatStats = *concatIt->second;
  EXPECT_EQ(concatStats.inputVectors, 6)
      << "CudfBatchConcat should have received all 6 input batches";
  EXPECT_LT(concatStats.outputVectors, concatStats.inputVectors)
      << "CudfBatchConcat should produce fewer output batches than input";
}

// Verifies that a byte target below the total input size flushes mid-stream
// rather than holding everything until noMoreInput.
TEST_F(CudfBatchConcatTest, concatFlushesMidStreamAtByteTarget) {
  std::vector<RowVectorPtr> vectors;
  for (int i = 0; i < 6; ++i) {
    vectors.push_back(makeRowVector({makeFlatSequence<int64_t>(i * 10, 10)}));
  }
  createDuckDbTable(vectors);

  // Measure rather than hard-code, so the target tracks cuDF's layout.
  const auto batchBytes = toCudfVector(vectors[0])->estimateFlatSize();
  ASSERT_GT(batchBytes, 0u);
  updateCudfByteConfig(/*minBytes=*/3 * batchBytes, /*maxRows=*/std::nullopt);
  CudfConfig::getInstance().concatOptimizationEnabled = true;

  auto generator = std::make_shared<core::PlanNodeIdGenerator>();
  core::PlanNodeId aggNodeId;

  auto plan = PlanBuilder(generator)
                  .addNode([&](auto id, auto pool) {
                    return createFragmentedSource(vectors, generator);
                  })
                  .singleAggregation({}, {"sum(c0)"})
                  .capturePlanNodeId(aggNodeId)
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .plan(plan)
                  .maxDrivers(1)
                  .assertResults("SELECT sum(c0) FROM tmp");

  auto concatStats = getConcatStats(task, aggNodeId);
  ASSERT_NE(concatStats, nullptr);
  EXPECT_EQ(concatStats->inputVectors, 6);
  EXPECT_GT(concatStats->outputVectors, 1)
      << "A byte target below the total input size should flush mid-stream";
  EXPECT_LT(concatStats->outputVectors, concatStats->inputVectors)
      << "CudfBatchConcat should still reduce the number of batches";
}

// Verifies that CudfBatchConcat is not inserted when the optimization is
// disabled, even when aggregation is present.
TEST_F(CudfBatchConcatTest, concatNotInsertedWhenDisabled) {
  updateCudfConfig(/*min=*/30, /*max=*/std::nullopt);
  CudfConfig::getInstance().concatOptimizationEnabled = false;

  std::vector<RowVectorPtr> vectors;
  for (int i = 0; i < 6; ++i) {
    vectors.push_back(makeRowVector({makeFlatSequence<int64_t>(i * 10, 10)}));
  }
  createDuckDbTable(vectors);

  auto generator = std::make_shared<core::PlanNodeIdGenerator>();
  core::PlanNodeId aggNodeId;

  auto plan = PlanBuilder(generator)
                  .addNode([&](auto id, auto pool) {
                    return createFragmentedSource(vectors, generator);
                  })
                  .singleAggregation({}, {"sum(c0)"})
                  .capturePlanNodeId(aggNodeId)
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .plan(plan)
                  .maxDrivers(1)
                  .assertResults("SELECT sum(c0) FROM tmp");

  auto planStats = toPlanStats(task->taskStats());
  auto& nodeStats = planStats.at(aggNodeId);
  EXPECT_EQ(nodeStats.operatorStats.count("CudfBatchConcat"), 0)
      << "CudfBatchConcat should not be present when optimization is disabled";
}

// When the threshold exceeds total input rows, concat accumulates all batches
// and flushes them as a single merged batch on noMoreInput.
TEST_F(CudfBatchConcatTest, concatMergesAllOnFlushWithHighThreshold) {
  updateCudfConfig(/*min=*/100000, /*max=*/std::nullopt);
  CudfConfig::getInstance().concatOptimizationEnabled = true;

  std::vector<RowVectorPtr> vectors;
  for (int i = 0; i < 6; ++i) {
    vectors.push_back(makeRowVector({makeFlatSequence<int64_t>(i * 10, 10)}));
  }
  createDuckDbTable(vectors);

  auto generator = std::make_shared<core::PlanNodeIdGenerator>();
  core::PlanNodeId aggNodeId;

  auto plan = PlanBuilder(generator)
                  .addNode([&](auto id, auto pool) {
                    return createFragmentedSource(vectors, generator);
                  })
                  .singleAggregation({}, {"sum(c0)"})
                  .capturePlanNodeId(aggNodeId)
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .plan(plan)
                  .maxDrivers(1)
                  .assertResults("SELECT sum(c0) FROM tmp");

  auto planStats = toPlanStats(task->taskStats());
  auto& nodeStats = planStats.at(aggNodeId);
  auto concatIt = nodeStats.operatorStats.find("CudfBatchConcat");
  ASSERT_NE(concatIt, nodeStats.operatorStats.end())
      << "CudfBatchConcat should still be inserted even with high threshold";

  auto& concatStats = *concatIt->second;
  EXPECT_EQ(concatStats.inputVectors, 6);
  EXPECT_EQ(concatStats.outputVectors, 1)
      << "All batches should be merged into one on noMoreInput flush";
}

// Verifies correctness with grouped aggregation (non-global) and concat.
TEST_F(CudfBatchConcatTest, concatWithGroupedAggregation) {
  updateCudfConfig(/*min=*/30, /*max=*/std::nullopt);
  CudfConfig::getInstance().concatOptimizationEnabled = true;

  std::vector<RowVectorPtr> vectors;
  for (int i = 0; i < 6; ++i) {
    vectors.push_back(makeRowVector(
        {makeFlatVector<int64_t>(10, [](auto row) { return row % 3; }),
         makeFlatSequence<int64_t>(i * 10, 10)}));
  }
  createDuckDbTable(vectors);

  auto generator = std::make_shared<core::PlanNodeIdGenerator>();
  core::PlanNodeId aggNodeId;

  auto plan = PlanBuilder(generator)
                  .addNode([&](auto id, auto pool) {
                    return createFragmentedSource(vectors, generator);
                  })
                  .singleAggregation({"c0"}, {"sum(c1)"})
                  .capturePlanNodeId(aggNodeId)
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .plan(plan)
                  .maxDrivers(1)
                  .assertResults("SELECT c0, sum(c1) FROM tmp GROUP BY c0");

  auto planStats = toPlanStats(task->taskStats());
  auto& nodeStats = planStats.at(aggNodeId);
  auto concatIt = nodeStats.operatorStats.find("CudfBatchConcat");
  ASSERT_NE(concatIt, nodeStats.operatorStats.end());
  EXPECT_EQ(concatIt->second->inputVectors, 6);
  EXPECT_LT(concatIt->second->outputVectors, 6);
}

TEST_F(CudfBatchConcatTest, concatPreservesZeroColumnRowCountForCountStar) {
  updateCudfConfig(/*min=*/30, /*max=*/std::nullopt);
  CudfConfig::getInstance().concatOptimizationEnabled = true;

  auto data = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3, 4}),
  });
  createDuckDbTable({data});

  auto generator = std::make_shared<core::PlanNodeIdGenerator>();
  core::PlanNodeId aggNodeId;

  auto plan = PlanBuilder(generator)
                  .values({data})
                  .filter("c0 > 0")
                  .project({})
                  .singleAggregation({}, {"count(*)"})
                  .capturePlanNodeId(aggNodeId)
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .plan(plan)
                  .maxDrivers(1)
                  .assertResults("SELECT count(*) FROM tmp WHERE c0 > 0");

  auto planStats = toPlanStats(task->taskStats());
  auto& nodeStats = planStats.at(aggNodeId);
  auto concatIt = nodeStats.operatorStats.find("CudfBatchConcat");
  ASSERT_NE(concatIt, nodeStats.operatorStats.end());
  EXPECT_EQ(concatIt->second->inputVectors, 1);
  EXPECT_EQ(concatIt->second->outputVectors, 1);
}

// Verifies that CudfBatchConcat is inserted before the hash join probe and
// correctly handles the 2-source HashJoinNode plan node.
TEST_F(CudfBatchConcatTest, concatBeforeHashJoinProbe) {
  updateCudfConfig(/*min=*/30, /*max=*/std::nullopt);
  CudfConfig::getInstance().concatOptimizationEnabled = true;

  // Probe side: 6 batches of 10 rows each.
  std::vector<RowVectorPtr> probeVectors;
  for (int i = 0; i < 6; ++i) {
    probeVectors.push_back(makeRowVector(
        {"c0", "c1"},
        {makeFlatVector<int64_t>(10, [i](auto row) { return row % 3; }),
         makeFlatSequence<int64_t>(i * 10, 10)}));
  }

  // Build side: small dimension table.
  auto buildVector =
      makeRowVector({"u_c0"}, {makeFlatVector<int64_t>({0, 1, 2})});

  createDuckDbTable("probe", probeVectors);
  createDuckDbTable("build", {buildVector});

  auto generator = std::make_shared<core::PlanNodeIdGenerator>();
  core::PlanNodeId joinNodeId;

  auto plan = PlanBuilder(generator)
                  .addNode([&](auto id, auto pool) {
                    return createFragmentedSource(probeVectors, generator);
                  })
                  .hashJoin(
                      {"c0"},
                      {"u_c0"},
                      PlanBuilder(generator).values({buildVector}).planNode(),
                      "",
                      {"c0", "c1"},
                      core::JoinType::kInner)
                  .capturePlanNodeId(joinNodeId)
                  .planNode();

  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .plan(plan)
          .maxDrivers(1)
          .assertResults(
              "SELECT p.c0, p.c1 FROM probe p INNER JOIN build b ON p.c0 = b.u_c0");

  auto planStats = toPlanStats(task->taskStats());
  auto& nodeStats = planStats.at(joinNodeId);
  auto concatIt = nodeStats.operatorStats.find("CudfBatchConcat");
  ASSERT_NE(concatIt, nodeStats.operatorStats.end())
      << "CudfBatchConcat should be present before hash join probe";

  auto& concatStats = *concatIt->second;
  EXPECT_EQ(concatStats.inputVectors, 6)
      << "CudfBatchConcat should have received all 6 probe batches";
  EXPECT_LT(concatStats.outputVectors, concatStats.inputVectors)
      << "CudfBatchConcat should produce fewer output batches than input";
}

TEST_F(CudfBatchConcatTest, rightJoinCollectsMatchedRowsFromPeerProbes) {
  updateCudfConfig(/*min=*/30, /*max=*/std::nullopt);
  CudfConfig::getInstance().concatOptimizationEnabled = true;

  std::vector<RowVectorPtr> probeVectors;
  for (int i = 0; i < 6; ++i) {
    probeVectors.push_back(makeRowVector(
        {"c0", "c1"},
        {makeConstant<int64_t>(i, 10), makeFlatSequence<int64_t>(i * 10, 10)}));
  }
  auto buildVector = makeRowVector(
      {"u_c0"}, {makeFlatSequence<int64_t>(0, probeVectors.size())});

  createDuckDbTable("probe", probeVectors);
  createDuckDbTable("build", {buildVector});

  auto generator = std::make_shared<core::PlanNodeIdGenerator>();
  core::PlanNodeId joinNodeId;
  auto plan = PlanBuilder(generator)
                  .addNode([&](auto id, auto pool) {
                    return createFragmentedSource(probeVectors, generator);
                  })
                  .hashJoin(
                      {"c0"},
                      {"u_c0"},
                      PlanBuilder(generator).values({buildVector}).planNode(),
                      "",
                      {"c0", "c1", "u_c0"},
                      core::JoinType::kRight)
                  .capturePlanNodeId(joinNodeId)
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .plan(plan)
                  .maxDrivers(3)
                  .assertResults(
                      "SELECT p.c0, p.c1, b.u_c0 FROM probe p "
                      "RIGHT JOIN build b ON p.c0 = b.u_c0");

  auto planStats = toPlanStats(task->taskStats());
  auto& nodeStats = planStats.at(joinNodeId);
  ASSERT_NE(nodeStats.operatorStats.count("CudfBatchConcat"), 0);
  ASSERT_NE(nodeStats.operatorStats.count("CudfHashJoinProbe"), 0);
  ASSERT_EQ(nodeStats.operatorStats.at("CudfHashJoinProbe")->numDrivers, 3);
}

TEST_F(CudfBatchConcatTest, concatSplitsZeroColumnBatchesAtMaxThreshold) {
  updateCudfConfig(/*min=*/30, /*max=*/20);
  CudfConfig::getInstance().concatOptimizationEnabled = true;

  std::vector<RowVectorPtr> vectors;
  for (int i = 0; i < 3; ++i) {
    vectors.push_back(makeRowVector({makeFlatSequence<int64_t>(i * 10, 10)}));
  }
  createDuckDbTable(vectors);

  auto generator = std::make_shared<core::PlanNodeIdGenerator>();
  core::PlanNodeId aggNodeId;

  auto plan = PlanBuilder(generator)
                  .addNode([&](auto id, auto pool) {
                    return createFragmentedSource(vectors, generator);
                  })
                  .filter("c0 >= 0")
                  .project({})
                  .singleAggregation({}, {"count(*)"})
                  .capturePlanNodeId(aggNodeId)
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .plan(plan)
                  .maxDrivers(1)
                  .assertResults("SELECT count(*) FROM tmp WHERE c0 >= 0");

  auto planStats = toPlanStats(task->taskStats());
  auto& nodeStats = planStats.at(aggNodeId);
  auto concatIt = nodeStats.operatorStats.find("CudfBatchConcat");
  ASSERT_NE(concatIt, nodeStats.operatorStats.end());
  EXPECT_EQ(concatIt->second->inputVectors, 3);
  EXPECT_EQ(concatIt->second->outputVectors, 2)
      << "30 zero-column rows should be split into 20-row and 10-row batches";
}

TEST_F(CudfBatchConcatTest, singleZeroColumnBatchSplitsAtMaxThreshold) {
  updateCudfConfig(/*min=*/30, /*max=*/20);
  CudfConfig::getInstance().concatOptimizationEnabled = true;

  auto data = makeRowVector({makeFlatSequence<int64_t>(0, 30)});
  createDuckDbTable({data});

  core::PlanNodeId aggNodeId;
  auto plan = PlanBuilder()
                  .values({data})
                  .filter("c0 >= 0")
                  .project({})
                  .singleAggregation({}, {"count(*)"})
                  .capturePlanNodeId(aggNodeId)
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .plan(plan)
                  .maxDrivers(1)
                  .assertResults("SELECT count(*) FROM tmp WHERE c0 >= 0");

  auto planStats = toPlanStats(task->taskStats());
  auto& nodeStats = planStats.at(aggNodeId);
  auto concatIt = nodeStats.operatorStats.find("CudfBatchConcat");
  ASSERT_NE(concatIt, nodeStats.operatorStats.end());
  EXPECT_EQ(concatIt->second->inputVectors, 1);
  EXPECT_EQ(concatIt->second->outputVectors, 2)
      << "A 30-row zero-column input should be split into 20 and 10 rows";
}

// Patch 94: getConcatenatedTable() binds its inputs' deallocation to the
// output stream before the copy is enqueued, so a concatenate that throws
// (here: its first output allocation) still leaves every input to be freed
// behind its kernels on that stream rather than on the input's own producer
// stream, where the free would not wait for them.
TEST_F(CudfBatchConcatTest, failedConcatenateLeavesInputsBoundToOutputStream) {
  // Explicit streams: the cudf stream pool may hand the same stream to
  // consecutive callers in a test process, which would void the premise.
  TestStream producerA, producerB, consumer;
  auto makeStrings = [&](int32_t seed, cuda::stream_ref stream) {
    auto input = makeRowVector(
        {"c0"},
        {makeFlatVector<std::string>(64, [seed](auto row) {
          return fmt::format("value-{}-{}", seed, row);
        })});
    auto table =
        with_arrow::toCudfTable(input, pool_.get(), stream, get_output_mr());
    return std::make_shared<CudfVector>(
        pool_.get(), input->type(), input->size(), std::move(table), stream);
  };
  {
    std::vector<CudfVectorPtr> inputs{
        makeStrings(1, producerA.ref()), makeStrings(2, producerB.ref())};
    const cuda::stream_ref stream = consumer.ref();
    ASSERT_NE(inputs[0]->stream().get(), inputs[1]->stream().get());
    for (const auto& input : inputs) {
      ASSERT_NE(input->stream().get(), stream.get());
    }

    ThrowingDeviceResource mr(get_output_mr(), /*threshold=*/1);
    EXPECT_THROW(
        getConcatenatedTable(
            inputs,
            inputs[0]->type(),
            stream,
            rmm::to_device_async_resource_ref_checked(&mr)),
        rmm::out_of_memory);
    EXPECT_EQ(mr.failures(), 1);
    for (const auto& input : inputs) {
      EXPECT_EQ(input->stream().get(), stream.get())
          << "An input of the failed concatenate is still bound to its "
             "producer stream";
    }
    // The inputs are released here, on 'stream', before the streams go.
  }
  consumer.sync();
}

// Patch 125: the explicit-type constructor, for an exchange node that has no
// source to take the input type from. With neither target reached, the
// exchange-fed instance holds every input to the end of the stream and hands
// them on as one batch in arrival order, reported under the plan node id it
// was given with the operator type of the other sites.
TEST_F(
    CudfBatchConcatTest,
    explicitTypeConstructorAccumulatesUntilNoMoreInput) {
  constexpr vector_size_t kRowsPerBatch = 10;
  constexpr int kNumBatches = 5;
  auto& config = CudfConfig::getInstance();
  config.exchangeBatchConcatEnabled = true;
  // Rows 0 inherits the fixture's 100k-row target; the 256 MiB default bytes.
  config.exchangeBatchConcatRows = 0;
  const auto rowType = ROW({"c0"}, {BIGINT()});
  auto plan = createAggregationPlan(
      makeRowVector({makeFlatSequence<int64_t>(0, kRowsPerBatch)}));
  auto task = createTask(plan);
  DriverCtx driverCtx(task, 0, 0, 0, 0);
  CudfBatchConcat concat(
      0, &driverCtx, rowType, "exchange-node", /*exchangeFed=*/true);
  EXPECT_EQ(concat.planNodeId(), "exchange-node");
  EXPECT_EQ(concat.operatorType(), "CudfBatchConcat");
  EXPECT_NE(concat.toString().find("(exchange)"), std::string::npos);
  EXPECT_EQ(concat.planNodeBoundary(), core::PlanNode::Boundary::kOutput)
      << "The exchange-fed instance reports its node's output side only";

  for (int i = 0; i < kNumBatches; ++i) {
    concat.addInput(toCudfVector(makeRowVector(
        {makeFlatSequence<int64_t>(i * kRowsPerBatch, kRowsPerBatch)})));
    EXPECT_TRUE(concat.needsInput());
    EXPECT_EQ(concat.getOutput(), nullptr);
    EXPECT_FALSE(concat.isFinished());
  }

  concat.noMoreInput();
  EXPECT_FALSE(concat.needsInput());
  auto output = std::dynamic_pointer_cast<CudfVector>(concat.getOutput());
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output->size(), kNumBatches * kRowsPerBatch);
  EXPECT_TRUE(concat.isFinished());

  // Arrival order: c0 runs 0 .. 49.
  auto host = with_arrow::toVeloxColumn(
      output->getTableView(),
      pool_.get(),
      rowType,
      "",
      output->stream(),
      get_output_mr());
  output->stream().sync();
  ASSERT_EQ(host->size(), kNumBatches * kRowsPerBatch);
  auto* c0 = host->childAt(0)->as<SimpleVector<int64_t>>();
  ASSERT_NE(c0, nullptr);
  for (vector_size_t row = 0; row < host->size(); ++row) {
    EXPECT_EQ(c0->valueAt(row), row);
  }
  concat.close();
}

// Patch 125: the exchange-fed instance flushes at its own keys,
// cudf.exchange_batch_concat_rows (0 = cudf.batch_size_min_threshold) and
// cudf.exchange_batch_concat_bytes (0 = rows only), and the aggregation
// site's instance ignores them.
TEST_F(CudfBatchConcatTest, exchangeFedTargetsAreDedicated) {
  constexpr vector_size_t kRowsPerBatch = 10;
  auto input = makeRowVector({makeFlatSequence<int64_t>(0, kRowsPerBatch)});
  const auto rowType = asRowType(input->type());
  auto plan = createAggregationPlan(input);
  auto task = createTask(plan);
  DriverCtx driverCtx(task, 0, 0, 0, 0);
  auto& config = CudfConfig::getInstance();
  config.exchangeBatchConcatEnabled = true;
  // The aggregation site's row target is out of reach throughout.
  updateCudfConfig(/*min=*/100 * kRowsPerBatch, /*max=*/std::nullopt);

  // A dedicated row target of two inputs flushes at the second input.
  config.exchangeBatchConcatRows = 2 * kRowsPerBatch;
  {
    CudfBatchConcat concat(0, &driverCtx, rowType, "exchange-rows", true);
    concat.addInput(toCudfVector(input, 1));
    EXPECT_TRUE(concat.needsInput());
    EXPECT_EQ(concat.getOutput(), nullptr);
    concat.addInput(toCudfVector(input, 1));
    EXPECT_FALSE(concat.needsInput());
    auto output = concat.getOutput();
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->size(), 2 * kRowsPerBatch);
    concat.close();
  }
  // The aggregation site's instance keeps its own target and waits.
  {
    CudfBatchConcat concat(0, &driverCtx, plan);
    EXPECT_EQ(concat.planNodeBoundary(), core::PlanNode::Boundary::kBoth)
        << "The aggregation site's instance reports both sides, as before";
    concat.addInput(toCudfVector(input, 1));
    concat.addInput(toCudfVector(input, 1));
    EXPECT_TRUE(concat.needsInput())
        << "The exchange key must not reach the aggregation site's instance";
    EXPECT_EQ(concat.getOutput(), nullptr);
    concat.noMoreInput();
    auto output = concat.getOutput();
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->size(), 2 * kRowsPerBatch);
    concat.close();
  }
  // 0 inherits cudf.batch_size_min_threshold.
  config.exchangeBatchConcatRows = 0;
  config.batchSizeMinThreshold = 3 * kRowsPerBatch;
  {
    CudfBatchConcat concat(0, &driverCtx, rowType, "exchange-inherit", true);
    concat.addInput(toCudfVector(input, 1));
    concat.addInput(toCudfVector(input, 1));
    EXPECT_TRUE(concat.needsInput());
    EXPECT_EQ(concat.getOutput(), nullptr);
    concat.addInput(toCudfVector(input, 1));
    EXPECT_FALSE(concat.needsInput());
    auto output = concat.getOutput();
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->size(), 3 * kRowsPerBatch);
    concat.close();
  }
  // The dedicated byte target, independent of cudf.batch_size_min_bytes,
  // which here would flush the aggregation site's instance at once.
  config.batchSizeMinThreshold = 100 * kRowsPerBatch;
  config.batchSizeMinBytes = 1;
  config.exchangeBatchConcatBytes = 1000;
  {
    CudfBatchConcat concat(0, &driverCtx, rowType, "exchange-bytes", true);
    concat.addInput(toCudfVector(input, 400));
    EXPECT_TRUE(concat.needsInput());
    EXPECT_EQ(concat.getOutput(), nullptr);
    concat.addInput(toCudfVector(input, 600));
    EXPECT_FALSE(concat.needsInput());
    auto output = concat.getOutput();
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->size(), 2 * kRowsPerBatch);
    concat.close();
  }
  // 0 bytes: rows only, however large the inputs measure.
  config.exchangeBatchConcatBytes = 0;
  config.exchangeBatchConcatRows = 2 * kRowsPerBatch;
  {
    const uint64_t kHugeEstimate = 4 * CudfBatchConcat::kDefaultTargetBytes;
    CudfBatchConcat concat(0, &driverCtx, rowType, "exchange-rows-only", true);
    concat.addInput(toCudfVector(input, kHugeEstimate));
    EXPECT_TRUE(concat.needsInput());
    EXPECT_EQ(concat.getOutput(), nullptr);
    concat.addInput(toCudfVector(input, kHugeEstimate));
    EXPECT_FALSE(concat.needsInput());
    auto output = concat.getOutput();
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->size(), 2 * kRowsPerBatch);
    concat.close();
  }
  // A negative value set directly is caught at construction, as the parse
  // time check catches it in a config file. Each construction has its own
  // plan node id: the Operator base registers the operator's memory pool
  // (op.<nodeId>.<pipeline>.<driver>.<type>) with the task before the targets
  // are read, and the task keeps that pool after the failed construction, so
  // a second operator under the same id would fail the task's duplicate-pool
  // check instead of the target check.
  config.exchangeBatchConcatRows = -1;
  VELOX_ASSERT_THROW(
      CudfBatchConcat(0, &driverCtx, rowType, "exchange-negative-rows", true),
      "cuDF exchange BatchConcat row target must not be negative");
  config.exchangeBatchConcatRows = 0;
  config.exchangeBatchConcatBytes = -1;
  VELOX_ASSERT_THROW(
      CudfBatchConcat(0, &driverCtx, rowType, "exchange-negative-bytes", true),
      "cuDF exchange BatchConcat byte target must not be negative");
}

// Patch 125: the pressure pass-through serves the exchange-fed instance as it
// serves the aggregation site's: while the device is low on memory the
// buffered pages are handed on one by one, unconcatenated, and the operator
// counts the pass-throughs in its runtime stats (the batch counts alone would
// read as "no batching", the silent failure mode a verdict must tell apart).
TEST_F(CudfBatchConcatTest, exchangeFedConcatHandsInputsOnUnderMemoryPressure) {
  constexpr vector_size_t kRowsPerBatch = 10;
  constexpr uint64_t kTarget = 256ULL << 20;
  auto input = makeRowVector({makeFlatSequence<int64_t>(0, kRowsPerBatch)});
  const auto rowType = asRowType(input->type());
  auto plan = createAggregationPlan(input);
  auto task = createTask(plan);
  DriverCtx driverCtx(task, 0, 0, 0, 0);
  auto& config = CudfConfig::getInstance();
  config.exchangeBatchConcatEnabled = true;
  config.exchangeBatchConcatRows = 100 * kRowsPerBatch;
  ASSERT_EQ(config.exchangeBatchConcatBytes, kTarget);
  CudfBatchConcat concat(0, &driverCtx, rowType, "exchange-pressure", true);

  auto first = toCudfVector(input, kTarget / 4);
  auto second = toCudfVector(input, kTarget / 4);
  concat.addInput(first);
  concat.addInput(second);
  EXPECT_TRUE(concat.needsInput());
  EXPECT_EQ(concat.getOutput(), nullptr);

  setDeviceMemoryLowForTesting(true);
  EXPECT_FALSE(concat.needsInput());
  auto output = concat.getOutput();
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output.get(), first.get())
      << "Under pressure a page is handed on unchanged, not concatenated";
  output = concat.getOutput();
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output.get(), second.get());
  EXPECT_TRUE(concat.needsInput());
  EXPECT_EQ(concat.getOutput(), nullptr);
  {
    const auto stats = concat.stats().copy();
    const auto it = stats.runtimeStats.find("cudfBatchConcatPressureFlushes");
    ASSERT_TRUE(it != stats.runtimeStats.end())
        << "The pass-through must be visible in the runtime stats";
    EXPECT_EQ(it->second.sum, 2);
  }

  // Memory recovered: the tail of the stream is batched again and drained
  // whole at the end of the stream.
  setDeviceMemoryLowForTesting(false);
  concat.addInput(toCudfVector(input, 1));
  concat.addInput(toCudfVector(input, 1));
  EXPECT_TRUE(concat.needsInput());
  concat.noMoreInput();
  output = concat.getOutput();
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output->size(), 2 * kRowsPerBatch);
  EXPECT_TRUE(concat.isFinished());
  concat.close();
}

// Patch 125: an exchange-fed plan: the round-robin local exchange of
// createFragmentedSource() feeds a GPU projection. With both switches on, a
// CudfBatchConcat under the local partition node (built with the explicit
// output type: the node has six sources) gathers the six fragments for the
// projection, one batch at the end of the stream with the fixture's 100k-row
// target, and the aggregation keeps its own concat; with the exchange switch
// off the projection runs once per fragment and only the aggregation's concat
// remains; with cudf.concat_optimization_enabled off neither is inserted. The
// sum is DuckDB's in every arm.
TEST_F(CudfBatchConcatTest, exchangeFedConcatFollowsBothSwitches) {
  updateCudfConfig(/*min=*/100'000, /*max=*/std::nullopt);

  std::vector<RowVectorPtr> vectors;
  for (int i = 0; i < 6; ++i) {
    vectors.push_back(makeRowVector({makeFlatSequence<int64_t>(i * 10, 10)}));
  }
  createDuckDbTable(vectors);

  struct Arm {
    bool concatEnabled;
    bool exchangeConcatEnabled;
  };
  for (const auto& arm :
       {Arm{true, true}, Arm{true, false}, Arm{false, true}}) {
    SCOPED_TRACE(fmt::format(
        "concat {} exchange concat {}",
        arm.concatEnabled,
        arm.exchangeConcatEnabled));
    auto& config = CudfConfig::getInstance();
    config.concatOptimizationEnabled = arm.concatEnabled;
    config.exchangeBatchConcatEnabled = arm.exchangeConcatEnabled;

    auto generator = std::make_shared<core::PlanNodeIdGenerator>();
    core::PlanNodeId localId;
    core::PlanNodeId projectId;
    core::PlanNodeId aggNodeId;
    auto plan = PlanBuilder(generator)
                    .addNode([&](auto id, auto pool) {
                      auto source = createFragmentedSource(vectors, generator);
                      localId = source->id();
                      return source;
                    })
                    .project({"c0 + 1 AS c0"})
                    .capturePlanNodeId(projectId)
                    .singleAggregation({}, {"sum(c0)"})
                    .capturePlanNodeId(aggNodeId)
                    .planNode();

    auto task = AssertQueryBuilder(duckDbQueryRunner_)
                    .plan(plan)
                    .maxDrivers(1)
                    .assertResults("SELECT sum(c0 + 1) FROM tmp");

    auto planStats = toPlanStats(task->taskStats());
    const auto& projectStats =
        planStats.at(projectId).operatorStats.at("CudfFilterProject");
    auto exchangeConcat = getConcatStats(task, localId);
    auto aggregationConcat = getConcatStats(task, aggNodeId);
    // The node totals under the local partition node count its input once in
    // every arm: CudfLocalPartition reports kInput, the kept LocalExchange
    // kOutput and the exchange-fed concat kOutput.
    const auto& localNodeStats = planStats.at(localId);
    EXPECT_EQ(localNodeStats.inputVectors, 6)
        << "The exchange-fed concat must not double the node's input batches";
    EXPECT_EQ(localNodeStats.inputRows, 60);
    if (arm.concatEnabled && arm.exchangeConcatEnabled) {
      ASSERT_NE(exchangeConcat, nullptr)
          << "A CudfBatchConcat under the local partition node";
      EXPECT_EQ(exchangeConcat->inputVectors, 6);
      EXPECT_EQ(exchangeConcat->inputRows, 60);
      EXPECT_EQ(exchangeConcat->outputVectors, 1)
          << "One batch per consumer driver at the end of the stream";
      EXPECT_EQ(projectStats->inputVectors, 1);
      ASSERT_NE(aggregationConcat, nullptr);
      EXPECT_EQ(aggregationConcat->inputVectors, 1);
    } else if (arm.concatEnabled) {
      EXPECT_EQ(exchangeConcat, nullptr)
          << "The kill switch restores today's chain";
      EXPECT_EQ(projectStats->inputVectors, 6)
          << "Without the concat the projection runs once per fragment";
      ASSERT_NE(aggregationConcat, nullptr);
      EXPECT_EQ(aggregationConcat->inputVectors, 6);
    } else {
      EXPECT_EQ(exchangeConcat, nullptr)
          << "cudf.concat_optimization_enabled gates the exchange site too";
      EXPECT_EQ(aggregationConcat, nullptr);
      EXPECT_EQ(projectStats->inputVectors, 6);
    }
  }
}
