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

// Two-fragment plans over the UCX transport, run through real exec::Task
// instances. The cases in UcxExchangeTest.cpp drive UcxPartitionedOutput and
// UcxExchange from SourceDriverMock/SinkDriverMock; these go through Task and
// LocalPlanner, so both operators are resolved from the transport registries.

#include <cudf/utilities/memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <folly/ScopeGuard.h>
#include <folly/Synchronized.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/futures/SharedPromise.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "velox/common/memory/MemoryPool.h"
#include "velox/common/testutil/TestValue.h"
#include "velox/core/QueryConfig.h"
#include "velox/core/QueryCtx.h"
#include "velox/exec/ExchangeTransportRegistry.h"
#include "velox/exec/OutputTransportRegistry.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/Task.h"
#include "velox/exec/TaskStats.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/exec/tests/utils/QueryAssertions.h"
#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/exec/CudfConversion.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/vector/CudfVector.h"
#include "velox/experimental/ucx-exchange/UcxExchangeSource.h"
#include "velox/experimental/ucx-exchange/tests/UcxExchangeTestBase.h"
#include "velox/functions/prestosql/aggregates/RegisterAggregateFunctions.h"
#include "velox/functions/prestosql/registration/RegistrationFunctions.h"
#include "velox/parse/TypeResolver.h"
#include "velox/serializers/PrestoSerializer.h"
#include "velox/vector/FlatVector.h"
#include "velox/vector/VectorStream.h"

namespace facebook::velox::ucx_exchange {

// Each case registers cuDF, and with it both UCX transports, for its own
// duration, through CudfRegistration.
class UcxExchangeTaskTest : public UcxExchangeTestBase {
 protected:
  // The body of closedConsumerCompletesTheProducersInFlightSend over the UCX
  // path (intraNode false) or the process-local registry (true). Patch 127:
  // 'beforeUnregister' runs at the end of the body while cuDF, and with it
  // the memory resources of the case, are still registered.
  void closedConsumerCompletesTheProducersInFlightSend(
      bool intraNode,
      const std::function<void()>& beforeUnregister = {});
};

namespace {

// Row type for the real-Task cases below. Two fixed-width columns keep the
// host/device round trip cheap while still exercising a multi-column table.
const RowTypePtr& taskShuffleRowType() {
  static const RowTypePtr rowType = ROW({{"c0", INTEGER()}, {"c1", BIGINT()}});
  return rowType;
}

// Serde named on both plan nodes of the two-fragment plans. The UCX transport
// ignores it because it ships packed cudf tables, but PlanBuilder requires a
// registered name on the nodes.
const std::string& taskShuffleSerdeKind() {
  static const std::string kind =
      VectorSerde::kindName(VectorSerde::Kind::kPresto);
  return kind;
}

// Registers what a serialized-page transport needs. OperatorTestBase does this
// for the tests derived from it; this suite has its own fixture.
void registerSerdes() {
  if (!isRegisteredVectorSerde()) {
    serializer::presto::PrestoVectorSerde::registerVectorSerde();
  }
  if (!isRegisteredNamedVectorSerde(taskShuffleSerdeKind())) {
    serializer::presto::PrestoVectorSerde::registerNamedVectorSerde();
  }
}

// Drives every Task built below. QueryCtx keeps a raw pointer to the executor,
// so it has to outlive the Tasks. It is deliberately never destroyed: folly
// joins its threads in the destructor, and doing that at static destruction
// races with the communicator shutdown this binary performs at exit.
folly::CPUThreadPoolExecutor* taskShuffleExecutor() {
  static auto* executor = new folly::CPUThreadPoolExecutor(8);
  return executor;
}

// Patch 125: 'queryConfig' is the Task's session config, empty unless a case
// needs one (the producer-side batch sizes of smallPageProducerConfig()).
std::shared_ptr<exec::Task> makeTaskShuffleTask(
    const std::string& taskId,
    core::PlanFragment planFragment,
    exec::Consumer consumer,
    std::unordered_map<std::string, std::string> queryConfig = {}) {
  auto queryCtx = core::QueryCtx::create(
      taskShuffleExecutor(), core::QueryConfig(std::move(queryConfig)));
  return exec::Task::create(
      taskId,
      std::move(planFragment),
      /*destination=*/0,
      std::move(queryCtx),
      exec::Task::ExecutionMode::kParallel,
      std::move(consumer));
}

// Builds one deterministic batch. c0 runs 'firstValue', 'firstValue + stride',
// ... so callers can interleave the ranges of several producers, and c1 is
// derived from c0 so a column mix-up cannot go unnoticed.
RowVectorPtr makeTaskShuffleBatch(
    memory::MemoryPool* pool,
    int32_t firstValue,
    int32_t stride,
    vector_size_t numRowsInBatch) {
  auto keys =
      BaseVector::create<FlatVector<int32_t>>(INTEGER(), numRowsInBatch, pool);
  auto payload =
      BaseVector::create<FlatVector<int64_t>>(BIGINT(), numRowsInBatch, pool);
  for (vector_size_t i = 0; i < numRowsInBatch; ++i) {
    const int32_t value = firstValue + i * stride;
    keys->set(i, value);
    payload->set(i, static_cast<int64_t>(value) * 10);
  }
  return std::make_shared<RowVector>(
      pool,
      taskShuffleRowType(),
      BufferPtr(nullptr),
      numRowsInBatch,
      std::vector<VectorPtr>{keys, payload});
}

// Brings a batch the consumer saw into 'pool'. CallbackSinkAdapter declares it
// does not accept GPU input, so CompileState splices a CudfToVelox in front of
// the sink and the batches arrive on the host. The CudfVector branch only keeps
// a run without that splice from crashing; the cases that care assert the
// consumer's pipeline shape, which is what catches it.
// Either way the result is a fresh vector owned by 'pool': what the consumer
// hands over is allocated from its operator pools, which report a leak and fail
// the arbitrator's reservation check if anything still references them when the
// Task is destroyed.
RowVectorPtr toHost(const RowVectorPtr& batch, memory::MemoryPool* pool) {
  auto cudfVector = std::dynamic_pointer_cast<cudf_velox::CudfVector>(batch);
  if (cudfVector != nullptr) {
    auto stream = cudfVector->stream();
    auto host = cudf_velox::with_arrow::toVeloxColumn(
        cudfVector->getTableView(),
        pool,
        taskShuffleRowType(),
        "",
        stream,
        cudf::get_current_device_resource_ref());
    stream.sync();
    return host;
  }
  auto copy =
      BaseVector::create<RowVector>(taskShuffleRowType(), batch->size(), pool);
  copy->copy(batch.get(), 0, 0, batch->size());
  return copy;
}

// Collects a consumer Task's output. The Consumer callback runs on driver
// threads, so the batches need their own lock. The callback holds the store
// rather than 'this': a Task can outlive a case that failed early.
class TaskShuffleResults {
 public:
  exec::Consumer consumer() {
    return
        [batches = batches_](
            RowVectorPtr batch, bool /*drained*/, ContinueFuture* /*future*/) {
          if (batch != nullptr && batch->size() > 0) {
            batches->wlock()->push_back(std::move(batch));
          }
          return exec::BlockingReason::kNotBlocked;
        };
  }

  std::vector<RowVectorPtr> batches() const {
    return batches_->copy();
  }

  void clear() {
    batches_->wlock()->clear();
  }

 private:
  const std::shared_ptr<folly::Synchronized<std::vector<RowVectorPtr>>>
      batches_{
          std::make_shared<folly::Synchronized<std::vector<RowVectorPtr>>>()};
};

// The UCX round trip goes through the communicator's event loop, so allow well
// over waitForTaskCompletion's 1s default.
constexpr uint64_t kTaskShuffleMaxWaitMicros = 60'000'000;

// Cancels the Tasks a case started, and waits for their drivers to stop, when
// it goes out of scope. A case that bails out early -- a failed ASSERT or
// VELOX_CHECK -- would otherwise leave producers blocked in the process-wide
// UcxOutputQueueManager for every later case, running over cuDF state that
// CudfRegistration has already torn down. Then it drops 'results', whose
// vectors come from the Tasks' operator pools, before the Tasks themselves go.
// The wait is bounded: a Task that does not stop in time is reported as a test
// failure rather than hanging the binary, which would hide which case failed.
// Declare it after the CudfRegistration and TaskShuffleResults it protects.
class StartedTasks {
 public:
  explicit StartedTasks(TaskShuffleResults* results) : results_(results) {}

  StartedTasks(const StartedTasks&) = delete;
  StartedTasks& operator=(const StartedTasks&) = delete;

  ~StartedTasks() {
    for (const auto& task : tasks_) {
      if (!task->requestCancel().wait(
              std::chrono::microseconds(kTaskShuffleMaxWaitMicros))) {
        ADD_FAILURE() << "Task did not stop after cancellation: "
                      << task->taskId();
      }
    }
    if (results_ != nullptr) {
      results_->clear();
    }
  }

  void add(std::shared_ptr<exec::Task> task) {
    tasks_.push_back(std::move(task));
  }

  void add(const std::vector<std::shared_ptr<exec::Task>>& tasks) {
    tasks_.insert(tasks_.end(), tasks.begin(), tasks.end());
  }

 private:
  TaskShuffleResults* const results_;
  std::vector<std::shared_ptr<exec::Task>> tasks_;
};

// Pairs registerCudf() with unregisterCudf() so the cuDF driver adapter and the
// transport registrations it installs do not outlive the case even if the body
// throws. unregisterCudf() empties output_mr_, which main() seeded for the
// whole binary, so the previous value is put back for the cases that run later
// and still allocate through get_output_mr().
class CudfRegistration {
 public:
  CudfRegistration() : previousOutputMr_(cudf_velox::output_mr_) {
    cudf_velox::registerCudf();
  }

  ~CudfRegistration() {
    cudf_velox::unregisterCudf();
    cudf_velox::output_mr_ = std::move(previousOutputMr_);
  }

  CudfRegistration(const CudfRegistration&) = delete;
  CudfRegistration& operator=(const CudfRegistration&) = delete;

 private:
  std::optional<cuda::mr::any_resource<cuda::mr::device_accessible>>
      previousOutputMr_;
};

// A producer Task and the batches its Values node emits.
struct TaskShuffleProducer {
  std::string taskId;
  std::vector<RowVectorPtr> batches;
};

// Sums the row counts of 'batches'.
vector_size_t totalRows(const std::vector<RowVectorPtr>& batches) {
  vector_size_t total = 0;
  for (const auto& batch : batches) {
    total += batch->size();
  }
  return total;
}

// Starts one 'Values -> PartitionedOutput' Task per entry in 'producers', all
// on 'transportKind'. The Tasks are returned rather than waited for: a producer
// only completes once whatever reads its output buffer has drained it. Patch
// 125: 'producerQueryConfig' is each producer Task's session config.
std::vector<std::shared_ptr<exec::Task>> startTaskShuffleProducers(
    const std::string& transportKind,
    const std::vector<TaskShuffleProducer>& producers,
    const std::unordered_map<std::string, std::string>& producerQueryConfig =
        {}) {
  std::vector<std::shared_ptr<exec::Task>> producerTasks;
  for (const auto& producer : producers) {
    auto plan = exec::test::PlanBuilder()
                    .values(producer.batches)
                    .partitionedOutput(
                        /*keys=*/{},
                        /*numPartitions=*/1,
                        /*outputLayout=*/{},
                        taskShuffleSerdeKind(),
                        transportKind)
                    .planFragment();
    auto task = makeTaskShuffleTask(
        producer.taskId, std::move(plan), nullptr, producerQueryConfig);
    task->start(1);
    producerTasks.push_back(std::move(task));
  }
  return producerTasks;
}

// The operator types of 'pipeline', in pipeline order. Read from TaskStats
// rather than from the Driver because TaskStats is the vector
// Driver::initializeOperatorStats() indexes by operatorId: a repeated id lands
// here as an overwritten entry plus a nameless leftover.
std::vector<std::string> operatorTypesOf(const exec::PipelineStats& pipeline) {
  std::vector<std::string> types;
  types.reserve(pipeline.operatorStats.size());
  for (const auto& stats : pipeline.operatorStats) {
    types.push_back(stats.operatorType);
  }
  return types;
}

// The operator ids of 'pipeline', in pipeline order.
std::vector<int32_t> operatorIdsOf(const exec::PipelineStats& pipeline) {
  std::vector<int32_t> ids;
  ids.reserve(pipeline.operatorStats.size());
  for (const auto& stats : pipeline.operatorStats) {
    ids.push_back(stats.operatorId);
  }
  return ids;
}

// The plan-node boundary each operator of 'pipeline' reported, in pipeline
// order.
std::vector<core::PlanNode::Boundary> planNodeBoundariesOf(
    const exec::PipelineStats& pipeline) {
  std::vector<core::PlanNode::Boundary> boundaries;
  boundaries.reserve(pipeline.operatorStats.size());
  for (const auto& stats : pipeline.operatorStats) {
    boundaries.push_back(stats.planNodeBoundary);
  }
  return boundaries;
}

// The c0 column of 'batches' flattened into one sequence, so that a single
// assertion can report the first ordering violation rather than one per row.
std::vector<int32_t> sortKeysOf(const std::vector<RowVectorPtr>& batches) {
  std::vector<int32_t> sortKeys;
  for (const auto& batch : batches) {
    auto* keyColumn = batch->childAt(0)->as<SimpleVector<int32_t>>();
    VELOX_CHECK_NOT_NULL(keyColumn, "Sort key column is not a flat INTEGER");
    for (vector_size_t i = 0; i < batch->size(); ++i) {
      VELOX_CHECK(!keyColumn->isNullAt(i), "Sort key is null at row: {}", i);
      sortKeys.push_back(keyColumn->valueAt(i));
    }
  }
  return sortKeys;
}

// Index of the first key that is not strictly greater than its predecessor, or
// 'sortKeys.size()' when the whole sequence ascends.
int64_t firstUnorderedIndex(const std::vector<int32_t>& sortKeys) {
  return std::distance(
      sortKeys.begin(),
      std::adjacent_find(
          sortKeys.begin(), sortKeys.end(), [](int32_t left, int32_t right) {
            return left >= right;
          }));
}

// Builds 'numProducers' producers whose c0 ranges interleave -- producer i
// emits i, i + numProducers, ... -- so that no producer's output is globally
// ordered on its own. The batches stay on the host: CompileState puts a
// CudfFromVelox between Values and UcxPartitionedOutput, see
// taskShuffleOverUcx.
std::vector<TaskShuffleProducer> makeInterleavedProducers(
    memory::MemoryPool* pool,
    const std::string& taskIdPrefix,
    int numProducers,
    vector_size_t numRowsPerProducer) {
  std::vector<TaskShuffleProducer> producers;
  producers.reserve(numProducers);
  for (int i = 0; i < numProducers; ++i) {
    producers.push_back(
        TaskShuffleProducer{
            taskIdPrefix + std::to_string(i),
            {makeTaskShuffleBatch(
                pool,
                /*firstValue=*/i,
                /*stride=*/numProducers,
                numRowsPerProducer)},
        });
  }
  return producers;
}

// The batches of every producer in 'producers', in producer order.
std::vector<RowVectorPtr> allBatchesOf(
    const std::vector<TaskShuffleProducer>& producers) {
  std::vector<RowVectorPtr> batches;
  for (const auto& producer : producers) {
    batches.insert(
        batches.end(), producer.batches.begin(), producer.batches.end());
  }
  return batches;
}

// Fails the current test unless the c0 column of 'batches' strictly ascends,
// reporting the first violation.
void expectGloballyOrdered(const std::vector<RowVectorPtr>& batches) {
  const auto sortKeys = sortKeysOf(batches);
  const auto firstUnordered = firstUnorderedIndex(sortKeys);
  EXPECT_EQ(firstUnordered, static_cast<int64_t>(sortKeys.size()))
      << "Merge over UCX produced unordered output at index: "
      << firstUnordered;
}

// Starts one 'Values -> PartitionedOutput' producer Task per entry in
// 'producers', all on 'transportKind', then runs 'consumerPlan' against them,
// feeding it one split per producer built by 'splitFor'. Returns the
// consumer's output in host memory. Starts the consumer with
// 'numConsumerDrivers' drivers; a MergeExchangeNode pipeline runs
// single-threaded regardless. Copies the consumer's stats into 'consumerStats'
// when it is not null, which is the only way to see the consumer's operator
// pipeline after its Task is gone. Patch 125: 'producerQueryConfig' is the
// producer Tasks' session config.
std::vector<RowVectorPtr> runTaskShuffle(
    const std::string& transportKind,
    const std::vector<TaskShuffleProducer>& producers,
    const core::PlanFragment& consumerPlan,
    const core::PlanNodeId& consumerNodeId,
    const std::string& consumerTaskId,
    const std::function<exec::Split(const std::string&)>& splitFor,
    memory::MemoryPool* pool,
    uint32_t numConsumerDrivers,
    exec::TaskStats* consumerStats,
    const std::unordered_map<std::string, std::string>& producerQueryConfig =
        {}) {
  TaskShuffleResults results;
  StartedTasks startedTasks(&results);
  auto producerTasks =
      startTaskShuffleProducers(transportKind, producers, producerQueryConfig);
  startedTasks.add(producerTasks);
  auto consumerTask =
      makeTaskShuffleTask(consumerTaskId, consumerPlan, results.consumer());
  startedTasks.add(consumerTask);
  consumerTask->start(numConsumerDrivers);
  for (const auto& producer : producers) {
    consumerTask->addSplit(consumerNodeId, splitFor(producer.taskId));
  }
  consumerTask->noMoreSplits(consumerNodeId);

  VELOX_CHECK(
      exec::test::waitForTaskCompletion(
          consumerTask.get(), kTaskShuffleMaxWaitMicros),
      "Consumer task did not complete for transport: {}",
      transportKind);
  for (const auto& task : producerTasks) {
    VELOX_CHECK(
        exec::test::waitForTaskCompletion(
            task.get(), kTaskShuffleMaxWaitMicros),
        "Producer task did not complete: {}",
        task->taskId());
  }

  if (consumerStats != nullptr) {
    *consumerStats = consumerTask->taskStats();
  }

  std::vector<RowVectorPtr> hostBatches;
  for (const auto& batch : results.batches()) {
    hostBatches.push_back(toHost(batch, pool));
  }
  // Drop the consumer's own vectors before the Tasks go out of scope below.
  // They are allocated from operator pools that check for leaks on destruction,
  // and 'results' outlives 'consumerTask' by declaration order.
  results.clear();
  return hostBatches;
}

// A consumer callback that holds the consuming driver on every batch until
// opened, so that a case can act on a producer while its output is still in
// flight. The state is shared because the Task may outlive the case.
class GatedSink {
 public:
  exec::Consumer consumer() {
    return [state = state_](
               RowVectorPtr batch, bool /*drained*/, ContinueFuture* future) {
      if (batch != nullptr) {
        state->batchesSeen.fetch_add(1);
      }
      if (state->open.load()) {
        return exec::BlockingReason::kNotBlocked;
      }
      *future = state->opened.getSemiFuture();
      return exec::BlockingReason::kWaitForConsumer;
    };
  }

  void open() {
    if (!state_->open.exchange(true)) {
      state_->opened.setValue(folly::Unit{});
    }
  }

  int64_t batchesSeen() const {
    return state_->batchesSeen.load();
  }

 private:
  struct State {
    std::atomic<bool> open{false};
    std::atomic<int64_t> batchesSeen{0};
    folly::SharedPromise<folly::Unit> opened;
  };

  const std::shared_ptr<State> state_{std::make_shared<State>()};
};

// Polls 'condition' every 10 ms until it holds or 'timeout' passes.
bool waitFor(
    const std::function<bool()>& condition,
    std::chrono::seconds timeout = std::chrono::seconds(30)) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (!condition()) {
    if (std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return true;
}

// Patch 125: the consumer plans below project and aggregate, which PlanBuilder
// types through the Velox function registry and the parse type resolver;
// OperatorTestBase registers both for the suites derived from it, this one
// has its own fixture. Once per process.
void registerFunctionsForConsumerPlans() {
  static const bool registered = [] {
    parse::registerTypeResolver();
    functions::prestosql::registerAllScalarFunctions();
    aggregate::prestosql::registerAllAggregateFunctions();
    return true;
  }();
  (void)registered;
}

// Patch 125: producers whose Values nodes emit 'numBatches' batches of
// 'rowsPerBatch' rows each, every value distinct across producers and batches,
// so that the consumer sees many small pages when the producer Tasks run with
// smallPageProducerConfig().
std::vector<TaskShuffleProducer> makeSmallPageProducers(
    memory::MemoryPool* pool,
    const std::string& taskIdPrefix,
    int numProducers,
    int numBatches,
    vector_size_t rowsPerBatch) {
  std::vector<TaskShuffleProducer> producers;
  producers.reserve(numProducers);
  for (int i = 0; i < numProducers; ++i) {
    std::vector<RowVectorPtr> batches;
    batches.reserve(numBatches);
    for (int b = 0; b < numBatches; ++b) {
      batches.push_back(makeTaskShuffleBatch(
          pool,
          /*firstValue=*/(b * numProducers + i) * rowsPerBatch,
          /*stride=*/1,
          rowsPerBatch));
    }
    producers.push_back(
        TaskShuffleProducer{
            taskIdPrefix + std::to_string(i), std::move(batches)});
  }
  return producers;
}

// Patch 125: the producer-side session config that makes every Values batch
// one device batch and one page (the host-to-device conversion and
// UcxPartitionedOutput both flush at 'rowsPerBatch' rows), so a producer of N
// batches sends N pages.
std::unordered_map<std::string, std::string> smallPageProducerConfig(
    vector_size_t rowsPerBatch) {
  return {
      {cudf_velox::CudfFromVelox::kGpuBatchSizeRows,
       std::to_string(rowsPerBatch)},
      {cudf_velox::CudfConfig::kUcxPartitionedOutputBatchRows,
       std::to_string(rowsPerBatch)}};
}

// Patch 125: 'batches' with c1 + 1, what the consumer plans below project.
std::vector<RowVectorPtr> withPayloadPlusOne(
    const std::vector<RowVectorPtr>& batches,
    memory::MemoryPool* pool) {
  std::vector<RowVectorPtr> result;
  result.reserve(batches.size());
  for (const auto& batch : batches) {
    const auto* keys = batch->childAt(0)->as<SimpleVector<int32_t>>();
    const auto* payload = batch->childAt(1)->as<SimpleVector<int64_t>>();
    VELOX_CHECK_NOT_NULL(keys);
    VELOX_CHECK_NOT_NULL(payload);
    auto newKeys = BaseVector::create<FlatVector<int32_t>>(
        INTEGER(), batch->size(), pool);
    auto newPayload = BaseVector::create<FlatVector<int64_t>>(
        BIGINT(), batch->size(), pool);
    for (vector_size_t row = 0; row < batch->size(); ++row) {
      newKeys->set(row, keys->valueAt(row));
      newPayload->set(row, payload->valueAt(row) + 1);
    }
    result.push_back(
        std::make_shared<RowVector>(
            pool,
            taskShuffleRowType(),
            BufferPtr(nullptr),
            batch->size(),
            std::vector<VectorPtr>{newKeys, newPayload}));
  }
  return result;
}

// Patch 125: the stats of the first operator of type 'operatorType' in
// 'pipeline', or nullptr. The pointer is into 'pipeline'.
const exec::OperatorStats* findOperatorStats(
    const exec::PipelineStats& pipeline,
    const std::string& operatorType) {
  for (const auto& stats : pipeline.operatorStats) {
    if (stats.operatorType == operatorType) {
      return &stats;
    }
  }
  return nullptr;
}

// Patch 125: both switches the exchange-fed CudfBatchConcat needs, on for a
// case's duration (the base fixture pins the exchange switch off), and the
// previous values of every exchange-concat key restored afterwards.
class ExchangeBatchConcatSwitches {
 public:
  ExchangeBatchConcatSwitches()
      : config_(cudf_velox::CudfConfig::getInstance()),
        savedConcat_(config_.concatOptimizationEnabled),
        savedExchangeConcat_(config_.exchangeBatchConcatEnabled),
        savedRows_(config_.exchangeBatchConcatRows),
        savedBytes_(config_.exchangeBatchConcatBytes) {
    config_.concatOptimizationEnabled = true;
    config_.exchangeBatchConcatEnabled = true;
  }

  ~ExchangeBatchConcatSwitches() {
    config_.concatOptimizationEnabled = savedConcat_;
    config_.exchangeBatchConcatEnabled = savedExchangeConcat_;
    config_.exchangeBatchConcatRows = savedRows_;
    config_.exchangeBatchConcatBytes = savedBytes_;
  }

  ExchangeBatchConcatSwitches(const ExchangeBatchConcatSwitches&) = delete;
  ExchangeBatchConcatSwitches& operator=(const ExchangeBatchConcatSwitches&) =
      delete;

 private:
  cudf_velox::CudfConfig& config_;
  const bool savedConcat_;
  const bool savedExchangeConcat_;
  const int64_t savedRows_;
  const int64_t savedBytes_;
};

} // namespace

// Runs a two-fragment plan over UCX through real Tasks. The exchange operator
// is resolved through ExchangeTransportRegistry and the output buffer through
// OutputTransportRegistry, both keyed by the transportKind on the plan nodes.
// It is the non-merge control for mergeExchangeOverUcxIsGloballyOrdered: the
// producers are the same, so if only the merge case fails, the merge expansion
// is at fault.
TEST_F(UcxExchangeTaskTest, taskShuffleOverUcx) {
  registerSerdes();
  const auto taskPrefix = getUniqueTaskPrefix();

  // registerCudf() is what seeds both transport registries, so it is a
  // prerequisite of the Task-level path and not just of the merge case.
  exec::ExchangeTransportRegistry::unregisterAll();
  exec::OutputTransportRegistry::unregisterAll();
  CudfRegistration cudfRegistration;

  // The batches stay on the host. UcxPartitionedOutput requires CudfVector
  // input, but UcxPartitionedOutputAdapter declares acceptsGpuInput(), so
  // CompileState splices a CudfFromVelox between Values and it. Staging the
  // batches on the device first makes that conversion operator call childAt()
  // on a childless CudfVector and the producer task dies with "Trying to access
  // non-existing child in RowVector". The producers are the same as in
  // mergeExchangeOverUcxIsGloballyOrdered, so that the two cases differ only in
  // plain versus merge exchange.
  constexpr vector_size_t kNumRowsPerProducer = 512;
  constexpr int kNumProducers = 2;
  const auto producers = makeInterleavedProducers(
      pool_.get(),
      taskPrefix + "ucxProducer",
      kNumProducers,
      kNumRowsPerProducer);
  const auto expected = allBatchesOf(producers);

  core::PlanNodeId exchangeNodeId;
  auto consumerPlan = exec::test::PlanBuilder()
                          .exchange(
                              taskShuffleRowType(),
                              taskShuffleSerdeKind(),
                              std::string{core::TransportKind::kUcx})
                          .capturePlanNodeId(exchangeNodeId)
                          .planFragment();

  // Two consumer drivers share the one UcxExchangeClient the factory builds
  // for them, which is what its numberOfConsumers forwarding is for.
  exec::TaskStats consumerStats;
  auto actual = runTaskShuffle(
      std::string{core::TransportKind::kUcx},
      producers,
      consumerPlan,
      exchangeNodeId,
      taskPrefix + "ucxConsumer",
      [this](const std::string& taskId) { return remoteSplit(taskId, 0); },
      pool_.get(),
      /*numConsumerDrivers=*/2,
      &consumerStats);

  EXPECT_EQ(totalRows(actual), kNumProducers * kNumRowsPerProducer);
  EXPECT_TRUE(exec::test::assertEqualResults(expected, actual));

  // The cuDF pass keeps the registry-built UcxExchange as a GPU source and
  // converts its output for the CPU sink. A missing adapter would leave the
  // CudfToVelox out, and CPU fallback would hide it from the row checks above.
  EXPECT_EQ(consumerStats.numTotalDrivers, 2);
  ASSERT_EQ(consumerStats.pipelineStats.size(), 1);
  EXPECT_THAT(
      operatorTypesOf(consumerStats.pipelineStats[0]),
      testing::ElementsAre("UcxExchange", "CudfToVelox", "CallbackSink"));
  // A plain exchange is its node's only operator and counts both sides; only
  // the merge expansion narrows it.
  const auto boundaries = planNodeBoundariesOf(consumerStats.pipelineStats[0]);
  ASSERT_FALSE(boundaries.empty());
  EXPECT_EQ(boundaries[0], core::PlanNode::Boundary::kBoth);
}

// A fragment whose output layout is empty ships rows that carry no columns --
// the build side of a cross join that projects nothing, for instance. A cuDF
// table derives num_rows() from its columns, so once such a payload is packed
// it can no longer report its own cardinality: the count only survives if it
// travels beside the data, in MetadataMsg on the remote path and in the
// registry entry on the intra-node one.
//
// The row count is the entire observable result here, which is the point. If
// UcxExchange derived the count from the packed table instead, it would rebuild
// a 0-row vector and the consumer task would die on "Operator::getOutput() must
// return nullptr or a non-empty vector"; a downstream global aggregation would
// turn that into a wrong scalar rather than an error -- SELECT count(*) over
// such a plan would return 0.
TEST_F(UcxExchangeTaskTest, zeroColumnPayloadKeepsItsRowCount) {
  registerSerdes();
  const auto taskPrefix = getUniqueTaskPrefix();

  exec::ExchangeTransportRegistry::unregisterAll();
  exec::OutputTransportRegistry::unregisterAll();
  CudfRegistration cudfRegistration;

  // Zero columns, non-zero rows, staged on the host so that CudfFromVelox takes
  // its zero-column path and hands UcxPartitionedOutput a CudfVector whose
  // size() is the only remaining record of the cardinality.
  const RowTypePtr zeroColumnRowType = ROW({});
  constexpr vector_size_t kRowsPerBatch = 125;
  constexpr int kNumBatches = 2;
  constexpr int64_t kExpectedRows =
      static_cast<int64_t>(kNumBatches) * kRowsPerBatch;

  std::vector<RowVectorPtr> batches;
  batches.reserve(kNumBatches);
  for (int i = 0; i < kNumBatches; ++i) {
    batches.push_back(
        std::make_shared<RowVector>(
            pool_.get(),
            zeroColumnRowType,
            BufferPtr(nullptr),
            kRowsPerBatch,
            std::vector<VectorPtr>{}));
  }

  core::PlanNodeId exchangeNodeId;
  auto consumerPlan = exec::test::PlanBuilder()
                          .exchange(
                              zeroColumnRowType,
                              taskShuffleSerdeKind(),
                              std::string{core::TransportKind::kUcx})
                          .capturePlanNodeId(exchangeNodeId)
                          .planFragment();

  const auto producerTaskId = taskPrefix + "zeroColumnProducer";
  // Not runTaskShuffle(): its toHost() converts through taskShuffleRowType(),
  // and there is nothing to convert here. The counts are read directly instead.
  TaskShuffleResults results;
  StartedTasks startedTasks(&results);
  auto producerTasks = startTaskShuffleProducers(
      std::string{core::TransportKind::kUcx}, {{producerTaskId, batches}});
  startedTasks.add(producerTasks);
  auto consumerTask = makeTaskShuffleTask(
      taskPrefix + "zeroColumnConsumer", consumerPlan, results.consumer());
  startedTasks.add(consumerTask);
  consumerTask->start(1);
  consumerTask->addSplit(exchangeNodeId, remoteSplit(producerTaskId, 0));
  consumerTask->noMoreSplits(exchangeNodeId);

  ASSERT_TRUE(
      exec::test::waitForTaskCompletion(
          consumerTask.get(), kTaskShuffleMaxWaitMicros))
      << "Consumer task did not complete";
  for (const auto& task : producerTasks) {
    ASSERT_TRUE(
        exec::test::waitForTaskCompletion(
            task.get(), kTaskShuffleMaxWaitMicros))
        << "Producer task did not complete: " << task->taskId();
  }

  int64_t receivedRows = 0;
  for (const auto& batch : results.batches()) {
    EXPECT_EQ(batch->type()->size(), 0) << "expected a column-less batch";
    receivedRows += batch->size();
  }
  // Drop the consumer's vectors before the Tasks go out of scope, for the
  // reason given in runTaskShuffle().
  results.clear();

  EXPECT_EQ(receivedRows, kExpectedRows);
}

// The inverse case: the batches carry columns but the output layout is empty.
// prestodb prunes an exchange's layout to what the consumer reads (a count(*)
// over a LIMIT subquery reads nothing) without projecting the LimitNode below
// it, and presto_cpp builds the PartitionedOutputNode with that empty layout
// over the columned source. Several batches must be pending in one flush: the
// defect paired the first batch's unprojected table with the summed row count,
// which the consumer rejected ("UCX page table rows != numRows") or, without
// the check, would have reduced to the first batch's rows. Only the row count
// may travel, so every received batch has no columns and the counts add up.
TEST_F(UcxExchangeTaskTest, columnedBatchesUnderEmptyLayoutShipOnlyTheirRowCount) {
  registerSerdes();
  const auto taskPrefix = getUniqueTaskPrefix();

  exec::ExchangeTransportRegistry::unregisterAll();
  exec::OutputTransportRegistry::unregisterAll();
  CudfRegistration cudfRegistration;

  constexpr vector_size_t kFirstBatchRows = 8'109;
  constexpr vector_size_t kSecondBatchRows = 51'891;
  constexpr int64_t kExpectedRows = kFirstBatchRows + kSecondBatchRows;

  // Two batches of different sizes, so that a page built from one batch's
  // table cannot accidentally carry the right count.
  std::vector<RowVectorPtr> batches;
  for (auto rows : {kFirstBatchRows, kSecondBatchRows}) {
    auto batch = BaseVector::create<RowVector>(
        taskShuffleRowType(), rows, pool_.get());
    auto* c0 = batch->childAt(0)->asFlatVector<int32_t>();
    auto* c1 = batch->childAt(1)->asFlatVector<int64_t>();
    for (vector_size_t row = 0; row < rows; ++row) {
      c0->set(row, row);
      c1->set(row, static_cast<int64_t>(row) * 2);
    }
    batches.push_back(std::move(batch));
  }

  const RowTypePtr emptyRowType = ROW({});
  core::PlanNodeId exchangeNodeId;
  auto consumerPlan = exec::test::PlanBuilder()
                          .exchange(
                              emptyRowType,
                              taskShuffleSerdeKind(),
                              std::string{core::TransportKind::kUcx})
                          .capturePlanNodeId(exchangeNodeId)
                          .planFragment();

  // A single-destination output whose layout projects none of the source
  // columns, with the whole driver output flushed in one page (no batch-row
  // flush threshold is hit by two batches).
  const auto producerTaskId = taskPrefix + "emptyLayoutProducer";
  auto producerPlan = exec::test::PlanBuilder()
                          .values(batches)
                          .partitionedOutput(
                              /*keys=*/{},
                              /*numPartitions=*/1,
                              /*outputLayout=*/{},
                              taskShuffleSerdeKind(),
                              std::string{core::TransportKind::kUcx})
                          .planFragment();
  {
    auto* outputNode = dynamic_cast<const core::PartitionedOutputNode*>(
        producerPlan.planNode.get());
    ASSERT_NE(outputNode, nullptr);
    // PlanBuilder keeps the source layout for an empty 'outputLayout'; rebuild
    // the node with the pruned, column-less layout the planner produces.
    producerPlan.planNode = std::make_shared<core::PartitionedOutputNode>(
        outputNode->id(),
        outputNode->kind(),
        outputNode->keys(),
        outputNode->numPartitions(),
        outputNode->isReplicateNullsAndAny(),
        outputNode->partitionFunctionSpecPtr(),
        emptyRowType,
        outputNode->serdeKind(),
        outputNode->transportKind(),
        outputNode->sources()[0]);
  }

  TaskShuffleResults results;
  StartedTasks startedTasks(&results);
  auto producerTask =
      makeTaskShuffleTask(producerTaskId, std::move(producerPlan), nullptr);
  startedTasks.add(producerTask);
  producerTask->start(1);
  auto consumerTask = makeTaskShuffleTask(
      taskPrefix + "emptyLayoutConsumer", consumerPlan, results.consumer());
  startedTasks.add(consumerTask);
  consumerTask->start(1);
  consumerTask->addSplit(exchangeNodeId, remoteSplit(producerTaskId, 0));
  consumerTask->noMoreSplits(exchangeNodeId);

  ASSERT_TRUE(
      exec::test::waitForTaskCompletion(
          consumerTask.get(), kTaskShuffleMaxWaitMicros))
      << "Consumer task did not complete: " << consumerTask->errorMessage();
  ASSERT_TRUE(
      exec::test::waitForTaskCompletion(
          producerTask.get(), kTaskShuffleMaxWaitMicros))
      << "Producer task did not complete";

  int64_t receivedRows = 0;
  for (const auto& batch : results.batches()) {
    EXPECT_EQ(batch->type()->size(), 0) << "expected a column-less batch";
    receivedRows += batch->size();
  }
  results.clear();

  EXPECT_EQ(receivedRows, kExpectedRows);
}

// A consumer whose producer never answers -- here a task that never starts, so
// the server side keeps a placeholder queue and no page is ever sent -- fails
// after cudf.exchange_stall_timeout_s with the state of its sources, instead
// of waiting for ever.
TEST_F(UcxExchangeTaskTest, consumerFailsWhenNoPageArrivesWithinTheStallTimeout) {
  registerSerdes();
  const auto taskPrefix = getUniqueTaskPrefix();

  exec::ExchangeTransportRegistry::unregisterAll();
  exec::OutputTransportRegistry::unregisterAll();
  CudfRegistration cudfRegistration;

  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto savedTimeout = config.exchangeStallTimeoutS;
  config.exchangeStallTimeoutS = 2;
  SCOPE_EXIT {
    config.exchangeStallTimeoutS = savedTimeout;
  };

  core::PlanNodeId exchangeNodeId;
  auto consumerPlan = exec::test::PlanBuilder()
                          .exchange(
                              taskShuffleRowType(),
                              taskShuffleSerdeKind(),
                              std::string{core::TransportKind::kUcx})
                          .capturePlanNodeId(exchangeNodeId)
                          .planFragment();
  const auto producerTaskId = taskPrefix + "producerThatNeverStarts";

  TaskShuffleResults results;
  StartedTasks startedTasks(&results);
  auto consumerTask = makeTaskShuffleTask(
      taskPrefix + "stalledConsumer", consumerPlan, results.consumer());
  startedTasks.add(consumerTask);
  consumerTask->start(1);
  consumerTask->addSplit(exchangeNodeId, remoteSplit(producerTaskId, 0));
  consumerTask->noMoreSplits(exchangeNodeId);

  ASSERT_TRUE(exec::test::waitForTaskFailure(consumerTask.get(), 60'000'000))
      << "consumer did not fail, state "
      << exec::taskStateString(consumerTask->state());
  const auto error = consumerTask->errorMessage();
  EXPECT_THAT(error, testing::HasSubstr("received no page for"));
  EXPECT_THAT(error, testing::HasSubstr(producerTaskId));
  EXPECT_THAT(error, testing::HasSubstr("[ExSrc "));
  results.clear();
}

#ifndef NDEBUG
// A failed UCX send (fault injected through TestValue) fails the producing
// task with the UCX status, rather than closing the server silently and
// leaving the consumer waiting for the lost page.
TEST_F(UcxExchangeTaskTest, producerFailsWhenADataSendFails) {
  registerSerdes();
  const auto taskPrefix = getUniqueTaskPrefix();

  exec::ExchangeTransportRegistry::unregisterAll();
  exec::OutputTransportRegistry::unregisterAll();
  CudfRegistration cudfRegistration;

  common::testutil::TestValue::enable();
  SCOPED_TESTVALUE_SET(
      "facebook::velox::ucx_exchange::UcxExchangeServer::sendComplete",
      std::function<void(ucs_status_t*)>(
          [](ucs_status_t* status) { *status = UCS_ERR_IO_ERROR; }));

  constexpr vector_size_t kRows = 16;
  auto batch =
      BaseVector::create<RowVector>(taskShuffleRowType(), kRows, pool_.get());
  auto* c0 = batch->childAt(0)->asFlatVector<int32_t>();
  auto* c1 = batch->childAt(1)->asFlatVector<int64_t>();
  for (vector_size_t row = 0; row < kRows; ++row) {
    c0->set(row, row);
    c1->set(row, row);
  }

  core::PlanNodeId exchangeNodeId;
  auto consumerPlan = exec::test::PlanBuilder()
                          .exchange(
                              taskShuffleRowType(),
                              taskShuffleSerdeKind(),
                              std::string{core::TransportKind::kUcx})
                          .capturePlanNodeId(exchangeNodeId)
                          .planFragment();
  const auto producerTaskId = taskPrefix + "failingSendProducer";

  TaskShuffleResults results;
  StartedTasks startedTasks(&results);
  auto producerTasks = startTaskShuffleProducers(
      std::string{core::TransportKind::kUcx}, {{producerTaskId, {batch}}});
  startedTasks.add(producerTasks);
  auto consumerTask = makeTaskShuffleTask(
      taskPrefix + "failingSendConsumer", consumerPlan, results.consumer());
  startedTasks.add(consumerTask);
  consumerTask->start(1);
  consumerTask->addSplit(exchangeNodeId, remoteSplit(producerTaskId, 0));
  consumerTask->noMoreSplits(exchangeNodeId);

  ASSERT_TRUE(
      exec::test::waitForTaskFailure(producerTasks[0].get(), 60'000'000))
      << "producer did not fail, state "
      << exec::taskStateString(producerTasks[0]->state());
  const auto error = producerTasks[0]->errorMessage();
  EXPECT_THAT(error, testing::HasSubstr("UCX exchange send of the data of page"));
  EXPECT_THAT(error, testing::HasSubstr("Input/output error"));
  results.clear();
}
#endif

// A consumer that closes before the end of its stream (its task failed, was
// aborted or finished early) keeps matching the producer's sends until the
// stream ends. A UCX tag send cannot be cancelled by its sender: without the
// drain, the send of the page the producer had in flight for the consumer
// never completed and the page's device buffer stayed allocated for the life
// of the worker. On the 8-GPU cluster every failed query left its in-flight
// exchange pages behind, 53 to 88 GB per GPU after an hour of failing queries,
// until every scan failed with an out-of-memory. An exchange server is
// unregistered from the communicator only once its stream has ended, which is
// what is checked here: the element count returns to what it was before the
// query.
void UcxExchangeTaskTest::closedConsumerCompletesTheProducersInFlightSend(
    bool intraNode,
    const std::function<void()>& beforeUnregister) {
  registerSerdes();
  const auto taskPrefix = getUniqueTaskPrefix();

  exec::ExchangeTransportRegistry::unregisterAll();
  exec::OutputTransportRegistry::unregisterAll();
  CudfRegistration cudfRegistration;

  // intraNode false: the UCX path, where a tag send waits for its receive;
  // true: the process-local registry, where a published page waits to be
  // taken (patch 70).
  auto& config = cudf_velox::CudfConfig::getInstance();
  const bool savedIntraNode = config.intraNodeExchange;
  config.intraNodeExchange = intraNode;
  SCOPE_EXIT {
    config.intraNodeExchange = savedIntraNode;
  };

  auto communicator = Communicator::getInstance();
  const auto elementsBefore = communicator->numRegisteredElements();

  // Pages well over the rendezvous threshold, and more of them than the
  // consumer's exchange queue takes before backpressure stops its receives
  // (UcxExchangeSource::kBackpressureHighWaterMark), so that the producer's
  // send of the next page is waiting for a receive when the consumer closes.
  constexpr int32_t kBatches = 64;
  constexpr vector_size_t kRowsPerBatch = 100'000;
  std::vector<RowVectorPtr> batches;
  batches.reserve(kBatches);
  for (int32_t i = 0; i < kBatches; ++i) {
    batches.push_back(
        makeTaskShuffleBatch(pool_.get(), i, kBatches, kRowsPerBatch));
  }

  // The consumer's sink never takes a batch: it blocks its driver on a future
  // that is fulfilled only after the Task has ended, so the exchange queue
  // fills up behind it.
  auto blockedPromises =
      std::make_shared<folly::Synchronized<std::vector<ContinuePromise>>>();
  exec::Consumer blockedConsumer =
      [blockedPromises](RowVectorPtr batch, bool, ContinueFuture* future) {
        if (batch == nullptr || future == nullptr) {
          // CallbackSink::close() reports the end of the input with no
          // batch and no future to block on.
          return exec::BlockingReason::kNotBlocked;
        }
        ContinuePromise promise("blockedConsumer");
        *future = promise.getSemiFuture();
        blockedPromises->wlock()->push_back(std::move(promise));
        return exec::BlockingReason::kWaitForConsumer;
      };
  SCOPE_EXIT {
    auto promises = blockedPromises->wlock();
    for (auto& promise : *promises) {
      promise.setValue();
    }
  };

  core::PlanNodeId exchangeNodeId;
  auto consumerPlan = exec::test::PlanBuilder()
                          .exchange(
                              taskShuffleRowType(),
                              taskShuffleSerdeKind(),
                              std::string{core::TransportKind::kUcx})
                          .capturePlanNodeId(exchangeNodeId)
                          .planFragment();
  const auto producerTaskId = taskPrefix + "abandonedProducer";

  TaskShuffleResults results;
  StartedTasks startedTasks(&results);
  auto producerTasks = startTaskShuffleProducers(
      std::string{core::TransportKind::kUcx}, {{producerTaskId, batches}});
  startedTasks.add(producerTasks);
  auto consumerTask = makeTaskShuffleTask(
      taskPrefix + "closedConsumer", consumerPlan, blockedConsumer);
  startedTasks.add(consumerTask);
  consumerTask->start(1);
  consumerTask->addSplit(exchangeNodeId, remoteSplit(producerTaskId, 0));
  consumerTask->noMoreSplits(exchangeNodeId);

  // Wait for the producer's output queue to back up: the consumer has then
  // stopped receiving, and the server's send of the next page is in flight.
  const auto backedUpDeadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(30);
  for (;;) {
    const auto stats = queueManager()->stats(producerTaskId);
    if (stats.has_value() && stats->bufferedPages >= 8) {
      break;
    }
    ASSERT_LT(std::chrono::steady_clock::now(), backedUpDeadline)
        << "the producer never backed up behind the blocked consumer: "
        << (stats.has_value() ? fmt::format(
                                    "bufferedPages={} bufferedBytes={} "
                                    "totalPagesSent={}",
                                    stats->bufferedPages,
                                    stats->bufferedBytes,
                                    stats->totalPagesSent)
                              : std::string("no stats"));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  ASSERT_GT(communicator->numRegisteredElements(), elementsBefore);

  // The consumer's Task ends: it closes its exchange client, whose sources now
  // drain instead of dropping out of the exchange.
  consumerTask->requestAbort();
  ASSERT_TRUE(exec::test::waitForTaskAborted(consumerTask.get(), 60'000'000))
      << exec::taskStateString(consumerTask->state());

  // What the coordinator does to the other tasks of a failed query: the
  // producer is aborted too. Once the send in flight has completed, its
  // exchange server learns from the output queue that the stream is over and
  // tells the draining consumer so, which ends the drain.
  producerTasks[0]->requestAbort();
  ASSERT_TRUE(
      exec::test::waitForTaskAborted(producerTasks[0].get(), 60'000'000))
      << exec::taskStateString(producerTasks[0]->state());

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (communicator->numRegisteredElements() > elementsBefore &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  EXPECT_EQ(communicator->numRegisteredElements(), elementsBefore)
      << "an exchange server or source of the aborted query is still "
         "registered: its stream never ended (the producer's page send "
         "never completed)";
  if (beforeUnregister) {
    beforeUnregister();
  }
}

TEST_F(UcxExchangeTaskTest, closedConsumerCompletesTheProducersInFlightSend) {
  closedConsumerCompletesTheProducersInFlightSend(/*intraNode=*/false);
}

// Patch 70: the same over the process-local registry. A consumer closed under
// backpressure (ReadyToReceive) drained by posting a UCX metadata receive,
// which an intra-node producer never answers: six sources of one failed query
// sat "in WaitingForMetadata (draining)" for minutes on 2026-11-07, their
// producers' published pages with them.
TEST_F(UcxExchangeTaskTest, closedConsumerTakesTheIntraNodeProducersPage) {
  closedConsumerCompletesTheProducersInFlightSend(/*intraNode=*/true);
}

// Patch 127: the same hand-off with the batched deferred-free fence and the
// same-stream scopes on. The pages cross from the producer's stream to the
// consumer's, so their frees are never same-call same-stream temporaries:
// nothing is exempt (no operator of these plans opens a scope, and a scope
// never covers a buffer allocated outside it) and the pages' frees reach the
// fence.
TEST_F(
    UcxExchangeTaskTest,
    closedConsumerTakesTheIntraNodeProducersPageUnderScopedFence) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const bool savedFence = config.deferredFreeFence;
  const bool savedScopes = config.deferredFreeFenceSameStreamScopes;
  const auto savedOperators = config.deferredFreeFenceScopeOperators;
  config.deferredFreeFence = true;
  config.deferredFreeFenceSameStreamScopes = true;
  config.deferredFreeFenceScopeOperators = "filter_project,table_scan";
  SCOPE_EXIT {
    config.deferredFreeFence = savedFence;
    config.deferredFreeFenceSameStreamScopes = savedScopes;
    config.deferredFreeFenceScopeOperators = savedOperators;
  };
  using Fence = cudf_velox::StreamFencedResource;
  const auto before = Fence::processScopeCounters();
  Fence::FenceCounters fence;
  closedConsumerCompletesTheProducersInFlightSend(
      /*intraNode=*/true, [&fence] { fence = Fence::processFenceCounters(); });
  const auto after = Fence::processScopeCounters();
  EXPECT_EQ(after.sameStreamFrees, before.sameStreamFrees)
      << "a free of the exchange hand-off was exempted from the fence";
  EXPECT_EQ(after.scopeStreamMismatch, before.scopeStreamMismatch);
  EXPECT_EQ(after.unwindFencedFrees, before.unwindFencedFrees);
  EXPECT_GT(fence.fences + fence.deferredFrees + fence.pendingFrees, 0)
      << "no free of the exchange's pages reached the fence";
}

// Patch 70: a page whose receive buffer cannot be allocated no longer fails
// the query at once. The source waits for device memory, polled from the
// communicator's work queue (which it never blocks), for up to
// cudf.device_alloc_retry_max_ms. The current device resource is capped here
// and filled to less than a page before the consumer starts; the memory is
// released 300 ms later and every row arrives. With no budget the consumer
// fails as before, and the producer's send of the page still completes
// (failPage() drains the source), so its exchange server unregisters.
TEST_F(UcxExchangeTaskTest, receiveBufferWaitsForDeviceMemory) {
  registerSerdes();
  exec::ExchangeTransportRegistry::unregisterAll();
  exec::OutputTransportRegistry::unregisterAll();
  CudfRegistration cudfRegistration;

  auto& config = cudf_velox::CudfConfig::getInstance();
  const bool savedIntraNode = config.intraNodeExchange;
  const auto savedMaxMs = config.deviceAllocRetryMaxMs;
  // The UCX path: the registry path allocates no receive buffer.
  config.intraNodeExchange = false;
  SCOPE_EXIT {
    config.intraNodeExchange = savedIntraNode;
    config.deviceAllocRetryMaxMs = savedMaxMs;
  };

  // The exchange source allocates from the current device resource: a capped
  // one for the duration of the case. The cap is not under the synchronous
  // retry of GpuResources, so only the source's own wait can ride it out.
  // The resources outlive the case on purpose: a received page's buffer
  // remembers the resource it came from and may be released after the case,
  // by the communicator's deferred request clean-up.
  constexpr std::size_t kLimit = std::size_t{1} << 30;
  constexpr std::size_t kSlack = std::size_t{1} << 20;
  const auto previousMr = cudf::get_current_device_resource_ref();
  static rmm::mr::cuda_memory_resource cudaMr;
  static auto& limited =
      *new rmm::mr::limiting_resource_adaptor(cudaMr, kLimit);
  cudf::set_current_device_resource_ref(limited);
  SCOPE_EXIT {
    cudf::set_current_device_resource_ref(previousMr);
  };

  // Pages of 4.8 MB, well over the slack left under the cap.
  constexpr int32_t kBatches = 16;
  constexpr vector_size_t kRowsPerBatch = 400'000;
  std::vector<RowVectorPtr> batches;
  batches.reserve(kBatches);
  for (int32_t i = 0; i < kBatches; ++i) {
    batches.push_back(
        makeTaskShuffleBatch(pool_.get(), i, kBatches, kRowsPerBatch));
  }

  const auto runCase = [&](const std::string& caseName,
                           int64_t budgetMs,
                           bool releaseMemory) {
    SCOPED_TRACE(caseName);
    config.deviceAllocRetryMaxMs = budgetMs;
    const auto taskPrefix = getUniqueTaskPrefix() + caseName;
    auto communicator = Communicator::getInstance();
    const auto elementsBefore = communicator->numRegisteredElements();
    const auto waitsBefore = UcxExchangeSource::totalMemoryWaits();

    // Fill the cap to less than a page before anything starts. The producer
    // packs its pages from the output resource (get_output_mr()), not from
    // the current one, so only the consumer's receive buffers see the cap.
    auto stream = cudf_velox::cudfGlobalStreamPool().get_stream();
    const std::size_t used = limited.get_allocated_bytes();
    ASSERT_LT(used + kSlack, kLimit);
    auto hold = std::make_unique<rmm::device_buffer>(
        kLimit - used - kSlack, stream, limited);
    stream.sync();
    SCOPE_EXIT {
      hold.reset();
    };

    core::PlanNodeId exchangeNodeId;
    auto consumerPlan = exec::test::PlanBuilder()
                            .exchange(
                                taskShuffleRowType(),
                                taskShuffleSerdeKind(),
                                std::string{core::TransportKind::kUcx})
                            .capturePlanNodeId(exchangeNodeId)
                            .planFragment();
    const auto producerTaskId = taskPrefix + "Producer";

    TaskShuffleResults results;
    StartedTasks startedTasks(&results);
    auto producerTasks = startTaskShuffleProducers(
        std::string{core::TransportKind::kUcx}, {{producerTaskId, batches}});
    startedTasks.add(producerTasks);
    auto consumerTask = makeTaskShuffleTask(
        taskPrefix + "Consumer", consumerPlan, results.consumer());
    startedTasks.add(consumerTask);
    consumerTask->start(1);
    consumerTask->addSplit(exchangeNodeId, remoteSplit(producerTaskId, 0));
    consumerTask->noMoreSplits(exchangeNodeId);

    std::thread releaser;
    SCOPE_EXIT {
      if (releaser.joinable()) {
        releaser.join();
      }
    };
    if (releaseMemory) {
      releaser = std::thread([&hold] {
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        hold.reset();
      });
      ASSERT_TRUE(exec::test::waitForTaskCompletion(
          consumerTask.get(), kTaskShuffleMaxWaitMicros))
          << exec::taskStateString(consumerTask->state()) << " "
          << consumerTask->errorMessage();
      EXPECT_EQ(totalRows(results.batches()), kBatches * kRowsPerBatch);
      EXPECT_GT(UcxExchangeSource::totalMemoryWaits(), waitsBefore)
          << "no receive buffer waited for device memory: the cap did not "
             "bite";
      ASSERT_TRUE(exec::test::waitForTaskCompletion(
          producerTasks[0].get(), kTaskShuffleMaxWaitMicros))
          << exec::taskStateString(producerTasks[0]->state());
    } else {
      ASSERT_TRUE(exec::test::waitForTaskFailure(
          consumerTask.get(), kTaskShuffleMaxWaitMicros))
          << exec::taskStateString(consumerTask->state());
      EXPECT_THAT(
          consumerTask->errorMessage(),
          testing::HasSubstr("Failed to alloc GPU memory"));
      EXPECT_EQ(UcxExchangeSource::totalMemoryWaits(), waitsBefore);
      // What the coordinator does to the other tasks of a failed query. The
      // drain of the failed source may already have taken the whole stream,
      // in which case the producer has finished on its own.
      producerTasks[0]->requestAbort();
      ASSERT_TRUE(
          exec::test::waitForTaskStateChange(
              producerTasks[0].get(),
              exec::TaskState::kFinished,
              kTaskShuffleMaxWaitMicros) ||
          exec::test::waitForTaskAborted(
              producerTasks[0].get(), kTaskShuffleMaxWaitMicros))
          << exec::taskStateString(producerTasks[0]->state());
    }

    // Either way the producer's send of the first page completed and both
    // ends of the exchange have left the communicator.
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (communicator->numRegisteredElements() > elementsBefore &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    EXPECT_EQ(communicator->numRegisteredElements(), elementsBefore)
        << "an exchange server or source is still registered: the send of "
           "the page the consumer could not take never completed";
  };
  runCase("WaitsForMemory", /*budgetMs=*/20'000, /*releaseMemory=*/true);
  runCase("NoBudget", /*budgetMs=*/0, /*releaseMemory=*/false);
}

// End-to-end check of the UCX merge path: a kUcx MergeExchangeNode runs as
// UcxExchange followed by CudfOrderBy, because UcxExchangeClient multiplexes
// every source into one queue and so destroys the per-source orderings
// exec::MergeExchange relies on. The transport builds only the exchange; the
// sort is spliced in behind it by the cuDF driver-adaptation pass, which is
// also what renumbers the operator ids.
//
// Two properties are asserted, and only two: global ordering, since nothing
// about merge internals, batch boundaries or per-source runs survives that
// substitution, and the shape of the resulting operator pipeline, since that is
// where the expansion and the renumbering are observable.
TEST_F(UcxExchangeTaskTest, mergeExchangeOverUcxIsGloballyOrdered) {
  registerSerdes();
  const auto taskPrefix = getUniqueTaskPrefix();

  // Start from an empty pair of registries so the assertions below prove that
  // registerCudf() -- the path a real worker takes with cudf.exchange enabled
  // -- is what seeds the kUcx transport on both sides of the edge.
  exec::ExchangeTransportRegistry::unregisterAll();
  exec::OutputTransportRegistry::unregisterAll();
  CudfRegistration cudfRegistration;
  auto exchangeEntry = exec::ExchangeTransportRegistry::tryGet(
      std::string{core::TransportKind::kUcx});
  ASSERT_NE(exchangeEntry, nullptr);
  // Without this, Task fails the MergeExchangeNode before any driver is built.
  ASSERT_NE(exchangeEntry->makeMergeExchangeOperator, nullptr);
  ASSERT_NE(
      exec::OutputTransportRegistry::tryGet(
          std::string{core::TransportKind::kUcx}),
      nullptr);

  // Two producers with interleaved key ranges: neither is globally ordered on
  // its own, so an ordered result can only come from ordering across both.
  // CudfOrderBy accumulates every batch on the device before sorting, so the
  // row counts stay small.
  constexpr vector_size_t kNumRowsPerProducer = 512;
  constexpr int kNumProducers = 2;
  const auto producers = makeInterleavedProducers(
      pool_.get(),
      taskPrefix + "mergeProducer",
      kNumProducers,
      kNumRowsPerProducer);
  const auto expected = allBatchesOf(producers);

  core::PlanNodeId mergeNodeId;
  auto consumerPlan = exec::test::PlanBuilder()
                          .mergeExchange(
                              taskShuffleRowType(),
                              {"c0"},
                              taskShuffleSerdeKind(),
                              std::string{core::TransportKind::kUcx})
                          .capturePlanNodeId(mergeNodeId)
                          .planFragment();

  exec::TaskStats consumerStats;
  auto actual = runTaskShuffle(
      std::string{core::TransportKind::kUcx},
      producers,
      consumerPlan,
      mergeNodeId,
      taskPrefix + "mergeConsumer",
      [this](const std::string& taskId) { return remoteSplit(taskId, 0); },
      pool_.get(),
      /*numConsumerDrivers=*/1,
      &consumerStats);

  ASSERT_EQ(totalRows(actual), kNumProducers * kNumRowsPerProducer);
  EXPECT_TRUE(exec::test::assertEqualResults(expected, actual));

  // One plan node became four operators: the exchange the transport built, the
  // sort the cuDF pass spliced in behind it, the conversion back to host
  // vectors that the CallbackSink needs, and the sink. The ids have to be
  // consecutive from zero -- Driver::initializeOperatorStats indexes the stats
  // by operatorId, so a repeated id would silently overwrite a slot and leave a
  // nameless one behind.
  ASSERT_EQ(consumerStats.pipelineStats.size(), 1);
  EXPECT_THAT(
      operatorTypesOf(consumerStats.pipelineStats[0]),
      testing::ElementsAre(
          "UcxExchange", "CudfOrderBy", "CudfToVelox", "CallbackSink"));
  EXPECT_THAT(
      operatorIdsOf(consumerStats.pipelineStats[0]),
      testing::ElementsAre(0, 1, 2, 3));

  // UcxExchange and CudfOrderBy share the merge node's id, so the exchange
  // reports only the node's input and the sort only its output
  // (Operator::planNodeBoundary()).
  const auto boundaries = planNodeBoundariesOf(consumerStats.pipelineStats[0]);
  ASSERT_GE(boundaries.size(), 2);
  EXPECT_EQ(boundaries[0], core::PlanNode::Boundary::kInput);
  EXPECT_EQ(boundaries[1], core::PlanNode::Boundary::kOutput);

  expectGloballyOrdered(actual);
}

// The same merge expansion as above, but in the driver shape where the operator
// ids are not repaired by anything else: every operator of the pipeline runs on
// the GPU, so the cuDF pass splices in no conversion operator and the merge
// expansion is the only replacement made.
//
// That distinction is the whole point of the case.
// DriverFactory::replaceOperators renumbers the entire driver, so a single
// CudfToVelox in front of a CPU sink is enough to make the ids come out
// consecutive whatever produced them, and
// mergeExchangeOverUcxIsGloballyOrdered, which ends in a CallbackSink, cannot
// see a repeated id. This pipeline ends in UcxPartitionedOutput, which consumes
// CudfVectors, so nothing else is spliced and the ids are whatever the merge
// expansion produced: [0, 1, 2] when it goes through replaceOperators.
//
// Three Tasks are needed to reach that shape: the two producers feed the merge,
// and a third Task drains the sorted output so the middle Task can finish and
// report its stats.
TEST_F(UcxExchangeTaskTest, mergeExchangeOverUcxNumbersOperatorsConsecutively) {
  registerSerdes();
  const auto taskPrefix = getUniqueTaskPrefix();
  const auto ucx = std::string{core::TransportKind::kUcx};

  exec::ExchangeTransportRegistry::unregisterAll();
  exec::OutputTransportRegistry::unregisterAll();
  CudfRegistration cudfRegistration;

  // Interleaved key ranges again, so the output cannot be ordered by accident.
  constexpr vector_size_t kNumRowsPerProducer = 512;
  constexpr int kNumProducers = 2;
  const auto producers = makeInterleavedProducers(
      pool_.get(),
      taskPrefix + "gpuMergeProducer",
      kNumProducers,
      kNumRowsPerProducer);
  const auto expected = allBatchesOf(producers);
  TaskShuffleResults results;
  StartedTasks startedTasks(&results);
  auto producerTasks = startTaskShuffleProducers(ucx, producers);
  startedTasks.add(producerTasks);

  // The Task under test: a kUcx merge exchange straight into a kUcx partitioned
  // output, which is the all-GPU driver.
  core::PlanNodeId mergeNodeId;
  auto sorterPlan =
      exec::test::PlanBuilder()
          .mergeExchange(
              taskShuffleRowType(), {"c0"}, taskShuffleSerdeKind(), ucx)
          .capturePlanNodeId(mergeNodeId)
          .partitionedOutput(
              /*keys=*/{},
              /*numPartitions=*/1,
              /*outputLayout=*/{},
              taskShuffleSerdeKind(),
              ucx)
          .planFragment();
  const auto sorterTaskId = taskPrefix + "gpuMergeSorter";
  auto sorterTask = makeTaskShuffleTask(sorterTaskId, sorterPlan, nullptr);
  startedTasks.add(sorterTask);
  sorterTask->start(1);
  for (const auto& producer : producers) {
    sorterTask->addSplit(mergeNodeId, remoteSplit(producer.taskId, 0));
  }
  sorterTask->noMoreSplits(mergeNodeId);

  // A plain exchange to drain the sorted output. Its own pipeline is not under
  // test; it exists so the sorter's output buffer is consumed.
  core::PlanNodeId drainNodeId;
  auto drainPlan =
      exec::test::PlanBuilder()
          .exchange(taskShuffleRowType(), taskShuffleSerdeKind(), ucx)
          .capturePlanNodeId(drainNodeId)
          .planFragment();
  auto drainTask = makeTaskShuffleTask(
      taskPrefix + "gpuMergeDrain", drainPlan, results.consumer());
  startedTasks.add(drainTask);
  drainTask->start(1);
  drainTask->addSplit(drainNodeId, remoteSplit(sorterTaskId, 0));
  drainTask->noMoreSplits(drainNodeId);

  ASSERT_TRUE(
      exec::test::waitForTaskCompletion(
          drainTask.get(), kTaskShuffleMaxWaitMicros))
      << "Drain task did not complete";
  ASSERT_TRUE(
      exec::test::waitForTaskCompletion(
          sorterTask.get(), kTaskShuffleMaxWaitMicros))
      << "Sorter task did not complete";
  for (const auto& task : producerTasks) {
    ASSERT_TRUE(
        exec::test::waitForTaskCompletion(
            task.get(), kTaskShuffleMaxWaitMicros))
        << "Producer task did not complete: " << task->taskId();
  }

  const auto sorterStats = sorterTask->taskStats();

  std::vector<RowVectorPtr> actual;
  for (const auto& batch : results.batches()) {
    actual.push_back(toHost(batch, pool_.get()));
  }
  // The consumer's vectors come from its operator pools, which check for leaks
  // when the Task is destroyed; 'results' outlives 'drainTask' by declaration
  // order, so let them go here. See runTaskShuffle.
  results.clear();

  ASSERT_EQ(sorterStats.pipelineStats.size(), 1);
  EXPECT_THAT(
      operatorTypesOf(sorterStats.pipelineStats[0]),
      testing::ElementsAre(
          "UcxExchange", "CudfOrderBy", "cudfPartitionedOutput"));
  EXPECT_THAT(
      operatorIdsOf(sorterStats.pipelineStats[0]),
      testing::ElementsAre(0, 1, 2));

  // Nothing but the merge expansion shares the merge node's id here, so its
  // totals are UcxExchange's input and CudfOrderBy's output, each counted once.
  const auto planStats = exec::toPlanStats(sorterStats);
  const auto& mergeStats = planStats.at(mergeNodeId);
  const uint64_t numMergedRows = kNumProducers * kNumRowsPerProducer;
  EXPECT_EQ(mergeStats.inputRows, numMergedRows);
  EXPECT_EQ(mergeStats.outputRows, numMergedRows);

  // The consequence of a repeated id, asserted directly: stats.resize() default
  // constructs OperatorStats(0, 0, "", ""), and every slot has to be claimed by
  // an operator afterwards.
  for (const auto& pipeline : sorterStats.pipelineStats) {
    for (const auto& stats : pipeline.operatorStats) {
      EXPECT_FALSE(stats.operatorType.empty())
          << "Operator stats slot left unwritten at operatorId: "
          << stats.operatorId << ", planNodeId: " << stats.planNodeId;
    }
  }

  // The sort still has to be a sort, or the assertions above would be happy
  // with a pipeline that merely has the right shape.
  ASSERT_EQ(totalRows(actual), kNumProducers * kNumRowsPerProducer);
  EXPECT_TRUE(exec::test::assertEqualResults(expected, actual));
  expectGloballyOrdered(actual);
}

// A producer Task that fails while its output is still being consumed takes
// its consumer Task down with it, along the production chain:
// Task::terminate(kFailed) -> maybeRemoveFromOutputBufferManager() ->
// UcxOutputQueueManager::removeTask() -> the exchange server reports the
// failure -> UcxExchangeSource fails the consumer's queue -> the UcxExchange
// operator throws -> the consumer Task fails with the upstream error. Without
// this the consumer finishes on the pages it has, and SELECT count(*) over a
// failed scan reports FINISHED with a wrong count.
//
// The consumer's sink is held closed until the producer has failed. The
// producer converts and flushes one page per input batch (CudfFromVelox and
// UcxPartitionedOutput are both told to pass a batch through) into a queue
// that holds less than one page, so its driver blocks in UcxPartitionedOutput;
// the consumer's source stops receiving at its backpressure mark, well before
// the 64 pages are out. The failure is therefore injected with pages still
// queued and noMoreData() not yet called: the stream is incomplete.
TEST_F(UcxExchangeTaskTest, failedProducerTaskFailsConsumerTask) {
  registerSerdes();
  const auto taskPrefix = getUniqueTaskPrefix();

  exec::ExchangeTransportRegistry::unregisterAll();
  exec::OutputTransportRegistry::unregisterAll();
  CudfRegistration cudfRegistration;

  constexpr int kNumBatches = 64;
  constexpr vector_size_t kRowsPerBatch = 1024;
  // Smaller than one page of kRowsPerBatch rows (12 bytes each).
  constexpr uint64_t kProducerQueueBytes = 8192;
  std::vector<RowVectorPtr> batches;
  batches.reserve(kNumBatches);
  for (int i = 0; i < kNumBatches; ++i) {
    batches.push_back(makeTaskShuffleBatch(
        pool_.get(),
        /*firstValue=*/i * kRowsPerBatch,
        /*stride=*/1,
        kRowsPerBatch));
  }

  const auto producerTaskId = taskPrefix + "failingProducer";
  auto producerPlan = exec::test::PlanBuilder()
                          .values(batches)
                          .partitionedOutput(
                              /*keys=*/{},
                              /*numPartitions=*/1,
                              /*outputLayout=*/{},
                              taskShuffleSerdeKind(),
                              std::string{core::TransportKind::kUcx})
                          .planFragment();
  auto producerQueryCtx = core::QueryCtx::create(
      taskShuffleExecutor(),
      core::QueryConfig(
          std::unordered_map<std::string, std::string>{
              {core::QueryConfig::kMaxOutputBufferSize,
               std::to_string(kProducerQueueBytes)},
              // CompileState puts a CudfFromVelox between Values and
              // UcxPartitionedOutput. By default it holds its input until it
              // has 100000 rows, which would turn the 64 batches into one page,
              // flushed at noMoreInput when the producer has nothing left to
              // fail mid-stream. One device batch per input batch instead.
              {cudf_velox::CudfFromVelox::kGpuBatchSizeRows,
               std::to_string(kRowsPerBatch)},
              {cudf_velox::CudfConfig::kUcxPartitionedOutputBatchRows,
               std::to_string(kRowsPerBatch)}}));
  auto producerTask = exec::Task::create(
      producerTaskId,
      std::move(producerPlan),
      /*destination=*/0,
      std::move(producerQueryCtx),
      exec::Task::ExecutionMode::kParallel);

  core::PlanNodeId exchangeNodeId;
  auto consumerPlan = exec::test::PlanBuilder()
                          .exchange(
                              taskShuffleRowType(),
                              taskShuffleSerdeKind(),
                              std::string{core::TransportKind::kUcx})
                          .capturePlanNodeId(exchangeNodeId)
                          .planFragment();
  GatedSink gate;
  auto consumerTask = makeTaskShuffleTask(
      taskPrefix + "failingProducerConsumer", consumerPlan, gate.consumer());

  StartedTasks startedTasks(nullptr);
  startedTasks.add(producerTask);
  startedTasks.add(consumerTask);
  producerTask->start(1);
  consumerTask->start(1);
  consumerTask->addSplit(exchangeNodeId, remoteSplit(producerTaskId, 0));
  consumerTask->noMoreSplits(exchangeNodeId);

  // The first page has crossed the exchange; the producer is mid-stream.
  ASSERT_TRUE(waitFor([&] { return gate.batchesSeen() >= 1; }))
      << "no page reached the consumer";
  ASSERT_TRUE(producerTask->isRunning());
  ASSERT_TRUE(queueManager()->stats(producerTaskId).has_value());

  // The failure a GPU operator would raise on the producer's driver thread.
  producerTask->setError("injected producer failure");
  ASSERT_TRUE(
      exec::test::waitForTaskFailure(
          producerTask.get(), kTaskShuffleMaxWaitMicros));
  // Task::terminate(kFailed) removed the queue through the output buffer
  // manager interface, and the removal is on record as a failure.
  EXPECT_FALSE(queueManager()->stats(producerTaskId).has_value());
  EXPECT_TRUE(queueManager()->producerFailure(producerTaskId).has_value());

  gate.open();

  ASSERT_TRUE(
      exec::test::waitForTaskFailure(
          consumerTask.get(), kTaskShuffleMaxWaitMicros))
      << "consumer task state: " << exec::taskStateString(consumerTask->state())
      << " error: " << consumerTask->errorMessage();
  EXPECT_THAT(
      consumerTask->errorMessage(),
      testing::HasSubstr("Upstream task " + producerTaskId + " failed"));
  EXPECT_THAT(
      consumerTask->errorMessage(),
      testing::HasSubstr("injected producer failure"));
}

// Patch 125: a GPU projection fed by a plain exchange receives the stream as
// whole batches. Two producers send 16 pages of 64 rows each (one page per
// Values batch under smallPageProducerConfig()); the consumer's two drivers
// hold their pages in the CudfBatchConcat that CompileState splices in behind
// the UcxExchange and hand them to the CudfFilterProject as one batch each at
// the end of the stream (cudf.exchange_batch_concat_rows=0 inherits the
// 100k-row default, far above the shuffle's 2,048 rows). The rows are those
// of the unbatched chain, which runs second with the kill switch off and
// projects once per page.
TEST_F(UcxExchangeTaskTest, exchangeFedGpuProjectGetsOneBatchPerDriver) {
  registerSerdes();
  registerFunctionsForConsumerPlans();
  const auto taskPrefix = getUniqueTaskPrefix();
  const auto ucx = std::string{core::TransportKind::kUcx};

  exec::ExchangeTransportRegistry::unregisterAll();
  exec::OutputTransportRegistry::unregisterAll();
  CudfRegistration cudfRegistration;
  ExchangeBatchConcatSwitches switches;

  constexpr int kNumProducers = 2;
  constexpr int kBatchesPerProducer = 16;
  constexpr vector_size_t kRowsPerBatch = 64;
  constexpr int kNumPages = kNumProducers * kBatchesPerProducer;
  constexpr vector_size_t kNumRows = kNumPages * kRowsPerBatch;
  constexpr uint32_t kNumConsumerDrivers = 2;

  core::PlanNodeId exchangeNodeId;
  auto consumerPlan =
      exec::test::PlanBuilder()
          .exchange(taskShuffleRowType(), taskShuffleSerdeKind(), ucx)
          .capturePlanNodeId(exchangeNodeId)
          .project({"c0", "c1 + 1 AS c1"})
          .planFragment();

  const auto runArm = [&](const std::string& arm, exec::TaskStats* stats) {
    const auto producers = makeSmallPageProducers(
        pool_.get(),
        taskPrefix + arm + "Producer",
        kNumProducers,
        kBatchesPerProducer,
        kRowsPerBatch);
    auto actual = runTaskShuffle(
        ucx,
        producers,
        consumerPlan,
        exchangeNodeId,
        taskPrefix + arm + "Consumer",
        [this](const std::string& taskId) { return remoteSplit(taskId, 0); },
        pool_.get(),
        kNumConsumerDrivers,
        stats,
        smallPageProducerConfig(kRowsPerBatch));
    EXPECT_EQ(totalRows(actual), kNumRows);
    EXPECT_TRUE(
        exec::test::assertEqualResults(
            withPayloadPlusOne(allBatchesOf(producers), pool_.get()), actual));
    return actual;
  };

  exec::TaskStats batchedStats;
  const auto batched = runArm("batched", &batchedStats);
  ASSERT_EQ(batchedStats.pipelineStats.size(), 1);
  EXPECT_THAT(
      operatorTypesOf(batchedStats.pipelineStats[0]),
      testing::ElementsAre(
          "UcxExchange",
          "CudfBatchConcat",
          "CudfFilterProject",
          "CudfToVelox",
          "CallbackSink"));
  const auto* concat =
      findOperatorStats(batchedStats.pipelineStats[0], "CudfBatchConcat");
  ASSERT_NE(concat, nullptr);
  EXPECT_EQ(concat->planNodeId, exchangeNodeId)
      << "The concat reports under the exchange node id";
  EXPECT_EQ(concat->numDrivers, kNumConsumerDrivers);
  // The fixture pins the Patch 122 merge off, so the exchange hands on one
  // batch per page: every page reached the concat.
  EXPECT_EQ(concat->inputVectors, kNumPages);
  EXPECT_EQ(concat->inputPositions, kNumRows);
  EXPECT_LE(concat->outputVectors, kNumConsumerDrivers)
      << "One batch per consumer driver with rows";
  EXPECT_LT(concat->outputVectors, concat->inputVectors);
  const auto* project =
      findOperatorStats(batchedStats.pipelineStats[0], "CudfFilterProject");
  ASSERT_NE(project, nullptr);
  EXPECT_EQ(project->inputVectors, concat->outputVectors);
  EXPECT_EQ(project->inputPositions, kNumRows);

  // The kill switch restores today's operator chain, with the same rows.
  cudf_velox::CudfConfig::getInstance().exchangeBatchConcatEnabled = false;
  exec::TaskStats unbatchedStats;
  const auto unbatched = runArm("unbatched", &unbatchedStats);
  ASSERT_EQ(unbatchedStats.pipelineStats.size(), 1);
  EXPECT_THAT(
      operatorTypesOf(unbatchedStats.pipelineStats[0]),
      testing::ElementsAre(
          "UcxExchange", "CudfFilterProject", "CudfToVelox", "CallbackSink"));
  const auto* unbatchedProject =
      findOperatorStats(unbatchedStats.pipelineStats[0], "CudfFilterProject");
  ASSERT_NE(unbatchedProject, nullptr);
  EXPECT_EQ(unbatchedProject->inputVectors, kNumPages)
      << "Without the concat the projection runs once per page";
  EXPECT_TRUE(exec::test::assertEqualResults(batched, unbatched));
}

// Patch 125: the exchange-fed concat flushes at its own targets. A row target
// of one page, or a byte target any page meets, hands every page on as it
// arrives (uncopied); a row target of two pages halves the batches, give or
// take the odd tail of a driver; and while the device is low on memory the
// pages pass through unconcatenated, counted in cudfBatchConcatPressureFlushes
// (the silent mode a verdict must tell from "nothing to batch").
TEST_F(UcxExchangeTaskTest, exchangeBatchConcatBoundedByTargets) {
  registerSerdes();
  registerFunctionsForConsumerPlans();
  const auto taskPrefix = getUniqueTaskPrefix();
  const auto ucx = std::string{core::TransportKind::kUcx};

  exec::ExchangeTransportRegistry::unregisterAll();
  exec::OutputTransportRegistry::unregisterAll();
  CudfRegistration cudfRegistration;
  ExchangeBatchConcatSwitches switches;
  auto& config = cudf_velox::CudfConfig::getInstance();

  constexpr int kNumProducers = 2;
  constexpr int kBatchesPerProducer = 16;
  constexpr vector_size_t kRowsPerBatch = 64;
  constexpr int kNumPages = kNumProducers * kBatchesPerProducer;
  constexpr uint32_t kNumConsumerDrivers = 2;

  core::PlanNodeId exchangeNodeId;
  auto consumerPlan =
      exec::test::PlanBuilder()
          .exchange(taskShuffleRowType(), taskShuffleSerdeKind(), ucx)
          .capturePlanNodeId(exchangeNodeId)
          .project({"c0", "c1 + 1 AS c1"})
          .planFragment();

  struct Arm {
    const char* name;
    int64_t rows;
    int64_t bytes;
    bool deviceMemoryLow;
  };
  const std::vector<Arm> arms = {
      {"rowsOfOnePage", kRowsPerBatch, 256LL << 20, false},
      {"bytesAnyPageMeets", 0, 1, false},
      {"rowsOfTwoPages", 2 * kRowsPerBatch, 256LL << 20, false},
      {"deviceMemoryLow", 0, 256LL << 20, true},
  };
  for (const auto& arm : arms) {
    SCOPED_TRACE(arm.name);
    config.exchangeBatchConcatRows = arm.rows;
    config.exchangeBatchConcatBytes = arm.bytes;
    // The base fixture pins "not low"; put that back after a "low" arm.
    cudf_velox::setDeviceMemoryLowForTesting(arm.deviceMemoryLow);
    SCOPE_EXIT {
      cudf_velox::setDeviceMemoryLowForTesting(false);
    };

    const auto producers = makeSmallPageProducers(
        pool_.get(),
        taskPrefix + arm.name + "Producer",
        kNumProducers,
        kBatchesPerProducer,
        kRowsPerBatch);
    exec::TaskStats stats;
    auto actual = runTaskShuffle(
        ucx,
        producers,
        consumerPlan,
        exchangeNodeId,
        taskPrefix + arm.name + "Consumer",
        [this](const std::string& taskId) { return remoteSplit(taskId, 0); },
        pool_.get(),
        kNumConsumerDrivers,
        &stats,
        smallPageProducerConfig(kRowsPerBatch));
    EXPECT_TRUE(
        exec::test::assertEqualResults(
            withPayloadPlusOne(allBatchesOf(producers), pool_.get()), actual));

    ASSERT_EQ(stats.pipelineStats.size(), 1);
    const auto* concat =
        findOperatorStats(stats.pipelineStats[0], "CudfBatchConcat");
    ASSERT_NE(concat, nullptr);
    EXPECT_EQ(concat->inputVectors, kNumPages);
    if (arm.rows == 2 * kRowsPerBatch) {
      EXPECT_GE(concat->outputVectors, kNumPages / 2);
      EXPECT_LE(concat->outputVectors, kNumPages / 2 + kNumConsumerDrivers);
    } else {
      EXPECT_EQ(concat->outputVectors, kNumPages)
          << "Every page leaves on its own";
    }
    const auto pressure =
        concat->runtimeStats.find("cudfBatchConcatPressureFlushes");
    if (arm.deviceMemoryLow) {
      ASSERT_TRUE(pressure != concat->runtimeStats.end())
          << "The pass-through must be counted";
      EXPECT_GE(pressure->second.sum, 1);
    } else {
      EXPECT_TRUE(pressure == concat->runtimeStats.end());
    }
  }
}

// Patch 125: a pipeline that ends in a Limit keeps streaming: no concat is
// spliced in (LocalPlanner's eager flush exists for these plans), the
// projection and the limit run as today and the limit still ends the stream
// early.
TEST_F(UcxExchangeTaskTest, exchangeBatchConcatSkipsLimitPipelines) {
  registerSerdes();
  registerFunctionsForConsumerPlans();
  const auto taskPrefix = getUniqueTaskPrefix();
  const auto ucx = std::string{core::TransportKind::kUcx};

  exec::ExchangeTransportRegistry::unregisterAll();
  exec::OutputTransportRegistry::unregisterAll();
  CudfRegistration cudfRegistration;
  ExchangeBatchConcatSwitches switches;

  constexpr vector_size_t kNumRowsPerProducer = 512;
  constexpr int kNumProducers = 2;
  constexpr int64_t kLimit = 5;
  const auto producers = makeInterleavedProducers(
      pool_.get(),
      taskPrefix + "limitProducer",
      kNumProducers,
      kNumRowsPerProducer);

  core::PlanNodeId exchangeNodeId;
  auto consumerPlan =
      exec::test::PlanBuilder()
          .exchange(taskShuffleRowType(), taskShuffleSerdeKind(), ucx)
          .capturePlanNodeId(exchangeNodeId)
          .project({"c0", "c1 + 1 AS c1"})
          .limit(0, kLimit, /*isPartial=*/false)
          .planFragment();

  TaskShuffleResults results;
  StartedTasks startedTasks(&results);
  auto producerTasks = startTaskShuffleProducers(ucx, producers);
  startedTasks.add(producerTasks);
  auto consumerTask = makeTaskShuffleTask(
      taskPrefix + "limitConsumer", consumerPlan, results.consumer());
  startedTasks.add(consumerTask);
  consumerTask->start(1);
  for (const auto& producer : producers) {
    consumerTask->addSplit(exchangeNodeId, remoteSplit(producer.taskId, 0));
  }
  consumerTask->noMoreSplits(exchangeNodeId);

  ASSERT_TRUE(
      exec::test::waitForTaskCompletion(
          consumerTask.get(), kTaskShuffleMaxWaitMicros))
      << "Consumer task did not complete: " << consumerTask->errorMessage();
  EXPECT_EQ(totalRows(results.batches()), kLimit);
  const auto consumerStats = consumerTask->taskStats();
  results.clear();
  ASSERT_EQ(consumerStats.pipelineStats.size(), 1);
  EXPECT_THAT(
      operatorTypesOf(consumerStats.pipelineStats[0]),
      testing::ElementsAre(
          "UcxExchange",
          "CudfFilterProject",
          "CudfLimit",
          "CudfToVelox",
          "CallbackSink"));

  // The consumer stopped early. What the coordinator does to the rest of the
  // query: the producers are aborted, unless the drain of the closed exchange
  // already took their whole stream and they finished on their own.
  for (const auto& task : producerTasks) {
    task->requestAbort();
    ASSERT_TRUE(
        exec::test::waitForTaskStateChange(
            task.get(),
            exec::TaskState::kFinished,
            kTaskShuffleMaxWaitMicros) ||
        exec::test::waitForTaskAborted(task.get(), kTaskShuffleMaxWaitMicros))
        << exec::taskStateString(task->state());
  }
}

// Patch 125: a merge exchange keeps its CudfOrderBy and gets no concat: the
// per-source slices and the sort behind them are what the ordering rests on.
TEST_F(UcxExchangeTaskTest, exchangeBatchConcatSkipsMergeExchange) {
  registerSerdes();
  registerFunctionsForConsumerPlans();
  const auto taskPrefix = getUniqueTaskPrefix();
  const auto ucx = std::string{core::TransportKind::kUcx};

  exec::ExchangeTransportRegistry::unregisterAll();
  exec::OutputTransportRegistry::unregisterAll();
  CudfRegistration cudfRegistration;
  ExchangeBatchConcatSwitches switches;

  constexpr vector_size_t kNumRowsPerProducer = 512;
  constexpr int kNumProducers = 2;
  const auto producers = makeInterleavedProducers(
      pool_.get(),
      taskPrefix + "mergeConcatProducer",
      kNumProducers,
      kNumRowsPerProducer);

  core::PlanNodeId mergeNodeId;
  auto consumerPlan = exec::test::PlanBuilder()
                          .mergeExchange(
                              taskShuffleRowType(),
                              {"c0"},
                              taskShuffleSerdeKind(),
                              ucx)
                          .capturePlanNodeId(mergeNodeId)
                          .project({"c0", "c1 + 1 AS c1"})
                          .planFragment();

  exec::TaskStats consumerStats;
  auto actual = runTaskShuffle(
      ucx,
      producers,
      consumerPlan,
      mergeNodeId,
      taskPrefix + "mergeConcatConsumer",
      [this](const std::string& taskId) { return remoteSplit(taskId, 0); },
      pool_.get(),
      /*numConsumerDrivers=*/1,
      &consumerStats);

  EXPECT_EQ(totalRows(actual), kNumProducers * kNumRowsPerProducer);
  EXPECT_TRUE(
      exec::test::assertEqualResults(
          withPayloadPlusOne(allBatchesOf(producers), pool_.get()), actual));
  expectGloballyOrdered(actual);
  ASSERT_EQ(consumerStats.pipelineStats.size(), 1);
  EXPECT_THAT(
      operatorTypesOf(consumerStats.pipelineStats[0]),
      testing::ElementsAre(
          "UcxExchange",
          "CudfOrderBy",
          "CudfFilterProject",
          "CudfToVelox",
          "CallbackSink"));
}

// Patch 125: a FilterProject its adapter declined (a try the GPU is told to
// keep on the CPU, cudf.try_enabled=false, with CPU fallback allowed) does not
// take device batches, so no concat is spliced in: the exchange keeps its
// CudfToVelox and the CPU projection follows, as today.
TEST_F(UcxExchangeTaskTest, exchangeBatchConcatSkipsDeclinedProjection) {
  registerSerdes();
  registerFunctionsForConsumerPlans();
  const auto taskPrefix = getUniqueTaskPrefix();
  const auto ucx = std::string{core::TransportKind::kUcx};

  exec::ExchangeTransportRegistry::unregisterAll();
  exec::OutputTransportRegistry::unregisterAll();
  CudfRegistration cudfRegistration;
  ExchangeBatchConcatSwitches switches;
  auto& config = cudf_velox::CudfConfig::getInstance();
  const bool savedTry = config.tryEnabled;
  const bool savedFallback = config.allowCpuFallback;
  config.tryEnabled = false;
  config.allowCpuFallback = true;
  SCOPE_EXIT {
    config.tryEnabled = savedTry;
    config.allowCpuFallback = savedFallback;
  };

  constexpr vector_size_t kNumRowsPerProducer = 512;
  constexpr int kNumProducers = 2;
  const auto producers = makeInterleavedProducers(
      pool_.get(),
      taskPrefix + "declinedProducer",
      kNumProducers,
      kNumRowsPerProducer);

  core::PlanNodeId exchangeNodeId;
  auto consumerPlan =
      exec::test::PlanBuilder()
          .exchange(taskShuffleRowType(), taskShuffleSerdeKind(), ucx)
          .capturePlanNodeId(exchangeNodeId)
          .project({"c0", "try(c1 + 1) AS c1"})
          .planFragment();

  exec::TaskStats consumerStats;
  auto actual = runTaskShuffle(
      ucx,
      producers,
      consumerPlan,
      exchangeNodeId,
      taskPrefix + "declinedConsumer",
      [this](const std::string& taskId) { return remoteSplit(taskId, 0); },
      pool_.get(),
      /*numConsumerDrivers=*/2,
      &consumerStats);

  EXPECT_EQ(totalRows(actual), kNumProducers * kNumRowsPerProducer);
  EXPECT_TRUE(
      exec::test::assertEqualResults(
          withPayloadPlusOne(allBatchesOf(producers), pool_.get()), actual));
  ASSERT_EQ(consumerStats.pipelineStats.size(), 1);
  EXPECT_THAT(
      operatorTypesOf(consumerStats.pipelineStats[0]),
      testing::ElementsAre(
          "UcxExchange", "CudfToVelox", "FilterProject", "CallbackSink"));
}

// Patch 125: an exchange that feeds an aggregation gets no concat of its own:
// the aggregation's adapter inserts one already, under the aggregation node,
// and the rule covers FilterProject and Unnest only. Exactly one
// CudfBatchConcat in the pipeline, and the count is every row.
TEST_F(UcxExchangeTaskTest, exchangeBatchConcatNotDoubledBeforeAggregation) {
  registerSerdes();
  registerFunctionsForConsumerPlans();
  const auto taskPrefix = getUniqueTaskPrefix();
  const auto ucx = std::string{core::TransportKind::kUcx};

  exec::ExchangeTransportRegistry::unregisterAll();
  exec::OutputTransportRegistry::unregisterAll();
  CudfRegistration cudfRegistration;
  ExchangeBatchConcatSwitches switches;

  constexpr int kNumProducers = 2;
  constexpr int kBatchesPerProducer = 4;
  constexpr vector_size_t kRowsPerBatch = 64;
  constexpr int64_t kNumRows =
      static_cast<int64_t>(kNumProducers) * kBatchesPerProducer * kRowsPerBatch;
  const auto producers = makeSmallPageProducers(
      pool_.get(),
      taskPrefix + "countProducer",
      kNumProducers,
      kBatchesPerProducer,
      kRowsPerBatch);

  core::PlanNodeId exchangeNodeId;
  core::PlanNodeId aggregationNodeId;
  auto consumerPlan =
      exec::test::PlanBuilder()
          .exchange(taskShuffleRowType(), taskShuffleSerdeKind(), ucx)
          .capturePlanNodeId(exchangeNodeId)
          .singleAggregation({}, {"count(*)"})
          .capturePlanNodeId(aggregationNodeId)
          .planFragment();

  // Not runTaskShuffle(): its toHost() converts through taskShuffleRowType(),
  // and the output here is the one BIGINT count.
  TaskShuffleResults results;
  StartedTasks startedTasks(&results);
  auto producerTasks = startTaskShuffleProducers(
      ucx, producers, smallPageProducerConfig(kRowsPerBatch));
  startedTasks.add(producerTasks);
  auto consumerTask = makeTaskShuffleTask(
      taskPrefix + "countConsumer", consumerPlan, results.consumer());
  startedTasks.add(consumerTask);
  consumerTask->start(1);
  for (const auto& producer : producers) {
    consumerTask->addSplit(exchangeNodeId, remoteSplit(producer.taskId, 0));
  }
  consumerTask->noMoreSplits(exchangeNodeId);

  ASSERT_TRUE(
      exec::test::waitForTaskCompletion(
          consumerTask.get(), kTaskShuffleMaxWaitMicros))
      << "Consumer task did not complete: " << consumerTask->errorMessage();
  for (const auto& task : producerTasks) {
    ASSERT_TRUE(
        exec::test::waitForTaskCompletion(
            task.get(), kTaskShuffleMaxWaitMicros))
        << "Producer task did not complete: " << task->taskId();
  }

  int64_t count = 0;
  for (const auto& batch : results.batches()) {
    ASSERT_EQ(batch->childrenSize(), 1);
    const auto* counts = batch->childAt(0)->as<SimpleVector<int64_t>>();
    ASSERT_NE(counts, nullptr);
    for (vector_size_t row = 0; row < batch->size(); ++row) {
      count += counts->valueAt(row);
    }
  }
  const auto consumerStats = consumerTask->taskStats();
  results.clear();
  EXPECT_EQ(count, kNumRows);

  ASSERT_EQ(consumerStats.pipelineStats.size(), 1);
  const auto types = operatorTypesOf(consumerStats.pipelineStats[0]);
  EXPECT_EQ(std::count(types.begin(), types.end(), "CudfBatchConcat"), 1)
      << "Exactly one concat, the aggregation's own";
  const auto* concat =
      findOperatorStats(consumerStats.pipelineStats[0], "CudfBatchConcat");
  ASSERT_NE(concat, nullptr);
  EXPECT_EQ(concat->planNodeId, aggregationNodeId);
  EXPECT_EQ(types.front(), "UcxExchange");
}

// Patch 125: a zero-column shuffle (zeroColumnPayloadKeepsItsRowCount) whose
// consumer projects a constant: the exchange-fed concat has no byte target
// for a zero-column output and merges the pages' row counts through the
// zero-column path, and the GPU projection fills its constant for every row.
TEST_F(UcxExchangeTaskTest, exchangeBatchConcatKeepsZeroColumnRowCount) {
  registerSerdes();
  registerFunctionsForConsumerPlans();
  const auto taskPrefix = getUniqueTaskPrefix();
  const auto ucx = std::string{core::TransportKind::kUcx};

  exec::ExchangeTransportRegistry::unregisterAll();
  exec::OutputTransportRegistry::unregisterAll();
  CudfRegistration cudfRegistration;
  ExchangeBatchConcatSwitches switches;

  const RowTypePtr zeroColumnRowType = ROW({});
  constexpr vector_size_t kRowsPerBatch = 125;
  constexpr int kNumBatches = 2;
  constexpr int64_t kExpectedRows =
      static_cast<int64_t>(kNumBatches) * kRowsPerBatch;

  std::vector<RowVectorPtr> batches;
  batches.reserve(kNumBatches);
  for (int i = 0; i < kNumBatches; ++i) {
    batches.push_back(
        std::make_shared<RowVector>(
            pool_.get(),
            zeroColumnRowType,
            BufferPtr(nullptr),
            kRowsPerBatch,
            std::vector<VectorPtr>{}));
  }

  core::PlanNodeId exchangeNodeId;
  auto consumerPlan =
      exec::test::PlanBuilder()
          .exchange(zeroColumnRowType, taskShuffleSerdeKind(), ucx)
          .capturePlanNodeId(exchangeNodeId)
          .project({"1 AS one"})
          .planFragment();

  const auto producerTaskId = taskPrefix + "zeroColumnConcatProducer";
  TaskShuffleResults results;
  StartedTasks startedTasks(&results);
  // One page per batch, so that the concat has two pages to merge.
  auto producerTasks = startTaskShuffleProducers(
      ucx, {{producerTaskId, batches}}, smallPageProducerConfig(kRowsPerBatch));
  startedTasks.add(producerTasks);
  auto consumerTask = makeTaskShuffleTask(
      taskPrefix + "zeroColumnConcatConsumer",
      consumerPlan,
      results.consumer());
  startedTasks.add(consumerTask);
  consumerTask->start(1);
  consumerTask->addSplit(exchangeNodeId, remoteSplit(producerTaskId, 0));
  consumerTask->noMoreSplits(exchangeNodeId);

  ASSERT_TRUE(
      exec::test::waitForTaskCompletion(
          consumerTask.get(), kTaskShuffleMaxWaitMicros))
      << "Consumer task did not complete: " << consumerTask->errorMessage();
  for (const auto& task : producerTasks) {
    ASSERT_TRUE(
        exec::test::waitForTaskCompletion(
            task.get(), kTaskShuffleMaxWaitMicros))
        << "Producer task did not complete: " << task->taskId();
  }

  int64_t receivedRows = 0;
  for (const auto& batch : results.batches()) {
    EXPECT_EQ(batch->type()->size(), 1) << "expected the projected constant";
    receivedRows += batch->size();
  }
  const auto consumerStats = consumerTask->taskStats();
  results.clear();
  EXPECT_EQ(receivedRows, kExpectedRows);

  ASSERT_EQ(consumerStats.pipelineStats.size(), 1);
  EXPECT_THAT(
      operatorTypesOf(consumerStats.pipelineStats[0]),
      testing::ElementsAre(
          "UcxExchange",
          "CudfBatchConcat",
          "CudfFilterProject",
          "CudfToVelox",
          "CallbackSink"));
  const auto* concat =
      findOperatorStats(consumerStats.pipelineStats[0], "CudfBatchConcat");
  ASSERT_NE(concat, nullptr);
  EXPECT_EQ(concat->inputVectors, kNumBatches);
  EXPECT_EQ(concat->inputPositions, kExpectedRows);
  EXPECT_EQ(concat->outputVectors, 1)
      << "The two zero-column pages leave as one row count";
}

} // namespace facebook::velox::ucx_exchange
