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
#include "velox/experimental/ucx-exchange/UcxOutputQueueManager.h"
#include <cudf/column/column_factories.hpp>
#include <cudf/contiguous_split.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <folly/Executor.h>
#include <folly/synchronization/EventCount.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <rmm/device_buffer.hpp>
#include <array>
#include <limits>
#include <memory>
#include <optional>
#include <type_traits>
#include <vector>
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/memory/MemoryPool.h"
#include "velox/core/PlanNode.h"
#include "velox/exec/ExchangeTransportRegistry.h"
#include "velox/exec/OutputTransportRegistry.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/experimental/ucx-exchange/UcxExchangeProtocol.h"
#include "velox/experimental/ucx-exchange/UcxExchangeRegistration.h"
#include "velox/experimental/ucx-exchange/tests/UcxTestHelpers.h"

using namespace facebook::velox::ucx_exchange;
using namespace facebook::velox;
using namespace facebook::velox::exec;
using namespace facebook::velox::core;

class UcxOutputQueueManagerTest : public testing::Test {
 protected:
  UcxOutputQueueManagerTest() {}

  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  void SetUp() override {
    pool_ = facebook::velox::memory::memoryManager()->addLeafPool();
    queueManager_ = UcxOutputQueueManager::getInstanceRef();
  }

  std::shared_ptr<Task> initializeTask(
      const std::string& taskId,
      int numDestinations,
      int numDrivers,
      bool cleanup = true,
      core::PartitionedOutputNode::Kind kind =
          core::PartitionedOutputNode::Kind::kPartitioned,
      uint64_t maxOutputBufferSize = FOUR_GBYTES,
      Task::ExecutionMode mode = Task::ExecutionMode::kParallel) {
    if (cleanup) {
      queueManager_->removeTask(taskId);
    }

    auto task = createSourceTask(
        taskId, pool_, UcxTestData::kTestRowType, maxOutputBufferSize, mode);

    queueManager_->initializeTask(task, kind, numDestinations, numDrivers);
    return task;
  }

  std::unique_ptr<cudf::packed_columns> makePackedColumns(std::size_t numRows) {
    cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{cudaStreamDefault}};
    auto table = facebook::velox::ucx_exchange::makeTable(
        numRows, UcxTestData::kTestRowType, stream);
    auto cols = std::make_unique<cudf::packed_columns>(
        cudf::pack(table->view(), stream));
    stream.sync();
    return cols;
  }

  void enqueue(std::string_view taskId, vector_size_t size) {
    enqueue(taskId, 0, size);
  }

  void enqueue(std::string_view taskId, int destination, vector_size_t size) {
    auto data = makePackedColumns(size);
    queueManager_->enqueue(taskId, destination, std::move(data), size);
  }

  void noMoreData(std::string_view taskId) {
    queueManager_->noMoreData(taskId);
  }

  // Fetches the page at the head of 'destination' and returns its row count.
  // Fails when nothing is queued or when the page is the end marker, so a
  // sequence of calls pins which batch each destination received and in what
  // order.
  vector_size_t fetchNumRows(std::string_view taskId, int destination) {
    std::optional<vector_size_t> rows;
    queueManager_->getData(
        taskId,
        destination,
        [destination, &rows](
            std::shared_ptr<cudf::packed_columns> data,
            vector_size_t numRows,
            std::vector<int64_t> /*remainingBytes*/) {
          EXPECT_NE(data, nullptr)
              << "end marker instead of data for destination " << destination;
          if (data != nullptr) {
            rows = numRows;
          }
        });
    EXPECT_TRUE(rows.has_value())
        << "no page queued for destination " << destination;
    return rows.value_or(-1);
  }

  void fetch(
      std::string_view taskId,
      int destination,
      bool expectedEndMarker = false) {
    bool receivedData = false;
    queueManager_->getData(
        taskId,
        destination,
        [destination, expectedEndMarker, &receivedData](
            std::shared_ptr<cudf::packed_columns> data,
            vector_size_t /*numRows*/,
            std::vector<int64_t> remainingBytes) {
          ASSERT_EQ(expectedEndMarker, data == nullptr)
              << "for destination " << destination;
          receivedData = true;
        });
    ASSERT_TRUE(receivedData) << "for destination " << destination;
  }

  UcxDataAvailableCallback receiveEndMarker(
      int destination,
      bool& receivedEndMarker) {
    return [destination, &receivedEndMarker](
               std::shared_ptr<cudf::packed_columns> data,
               vector_size_t /*numRows*/,
               std::vector<int64_t> remainingBytes) {
      EXPECT_FALSE(receivedEndMarker) << "for destination " << destination;
      EXPECT_TRUE(data == nullptr) << "for destination " << destination;
      EXPECT_TRUE(remainingBytes.empty());
      receivedEndMarker = true;
    };
  }

  void fetchEndMarker(std::string_view taskId, int destination) {
    bool receivedData = false;
    queueManager_->getData(
        taskId, destination, receiveEndMarker(destination, receivedData));
    EXPECT_TRUE(receivedData) << "for destination " << destination;
    queueManager_->deleteResults(taskId, destination);
  }

  void deleteResults(std::string_view taskId, int destination) {
    queueManager_->deleteResults(taskId, destination);
  }

  void registerForEndMarker(
      std::string_view taskId,
      int destination,
      bool& receivedEndMarker) {
    receivedEndMarker = false;
    queueManager_->getData(
        taskId, destination, receiveEndMarker(destination, receivedEndMarker));
    EXPECT_FALSE(receivedEndMarker) << "for destination " << destination;
  }

  UcxDataAvailableCallback receiveData(int destination, bool& receivedData) {
    receivedData = false;
    return [destination, &receivedData](
               std::shared_ptr<cudf::packed_columns> data,
               vector_size_t /*numRows*/,
               std::vector<int64_t> /*remainingBytes*/) {
      EXPECT_FALSE(receivedData) << "for destination " << destination;
      EXPECT_TRUE(data != nullptr) << "for destination " << destination;
      receivedData = true;
    };
  }

  void registerForData(
      std::string_view taskId,
      int destination,
      bool& receivedData) {
    receivedData = false;
    queueManager_->getData(
        taskId, destination, receiveData(destination, receivedData));
    EXPECT_FALSE(receivedData) << "for destination " << destination;
  }

  void dataFetcher(
      std::string_view taskId,
      int destination,
      int64_t& fetchedPackedColumns,
      bool earlyTermination) {
    int64_t received{0};
    while (true) {
      if (earlyTermination && folly::Random().oneIn(200)) {
        queueManager_->deleteResults(taskId, destination);
        return;
      }
      bool atEnd{false};
      folly::EventCount dataWait;
      auto dataWaitKey = dataWait.prepareWait();
      queueManager_->getData(
          taskId,
          destination,
          [&](std::shared_ptr<cudf::packed_columns> data,
              vector_size_t /*numRows*/,
              std::vector<int64_t> /*remainingBytes*/) {
            if (data == nullptr) {
              atEnd = true;
            } else {
              received++;
            }
            dataWait.notify();
          });
      dataWait.wait(dataWaitKey);
      if (atEnd) {
        break;
      }
    }
    queueManager_->deleteResults(taskId, destination);
    // out of order requests are allowed (fetch after delete)
    {
      struct Response {
        std::shared_ptr<cudf::packed_columns> data;
        std::vector<int64_t> remainingBytes;
      };
      folly::Promise<Response> promise;
      auto future = promise.getSemiFuture();
      queueManager_->getData(
          taskId,
          destination,
          [&promise](
              std::shared_ptr<cudf::packed_columns> data,
              vector_size_t /*numRows*/,
              std::vector<int64_t> remainingBytes) {
            promise.setValue(
                Response{std::move(data), std::move(remainingBytes)});
          });
      future.wait();
      ASSERT_TRUE(future.isReady());
      auto& response = future.value();
      ASSERT_EQ(response.remainingBytes.size(), 0);
      ASSERT_EQ(response.data, nullptr);
    }

    fetchedPackedColumns = received;
  }

  std::shared_ptr<facebook::velox::memory::MemoryPool> pool_;
  std::shared_ptr<UcxOutputQueueManager> queueManager_;
};

// Drives all eight exec::OutputBufferManager virtuals through a base-class
// pointer, which is the only surface exec::Task and the Presto stats layer see.
// The utilization pair is pinned to the queue's own byte accounting rather than
// to a loose bound, so a constant-returning implementation cannot satisfy it.
TEST_F(UcxOutputQueueManagerTest, implementsOutputBufferManager) {
  static_assert(
      std::is_base_of_v<exec::OutputBufferManager, UcxOutputQueueManager>);

  std::shared_ptr<exec::OutputBufferManager> mgr = queueManager_;
  ASSERT_NE(mgr, nullptr);

  // An unknown task is tolerated by every method, and the two observability
  // methods report "no answer" rather than inventing one.
  const std::string unknownTaskId = "outputBufferManagerIface.unknown";
  EXPECT_NO_THROW(mgr->toString(unknownTaskId));
  EXPECT_FALSE(mgr->updateNumDrivers(unknownTaskId, 1));
  EXPECT_FALSE(mgr->updateOutputBuffers(unknownTaskId, 1, true));
  EXPECT_EQ(mgr->stats(unknownTaskId), std::nullopt);
  EXPECT_EQ(mgr->getUtilization(unknownTaskId), std::nullopt);
  EXPECT_EQ(mgr->isOverutilized(unknownTaskId), std::nullopt);

  // Use an id unique to this case: the manager is a process-wide singleton
  // shared with every other case in the binary.
  const std::string taskId = "outputBufferManagerIface";
  const int numDestinations = 2;
  // A capacity small enough that a handful of pages crosses the
  // over-utilization threshold, so isOverutilized() is seen in both states.
  const uint64_t maxOutputBufferSize{4'096};
  auto task = initializeTask(
      taskId,
      numDestinations,
      1 /*numDrivers*/,
      true /*cleanup*/,
      core::PartitionedOutputNode::Kind::kPartitioned,
      maxOutputBufferSize);

  // Empty but bounded: a real ratio of exactly zero, which is a different
  // answer from the unbounded placeholder queue's nullopt (see
  // lateTaskCreation).
  auto stats = mgr->stats(taskId);
  ASSERT_TRUE(stats.has_value());
  ASSERT_EQ(stats->bufferedBytes, 0);
  EXPECT_EQ(mgr->getUtilization(taskId), 0.0);
  EXPECT_EQ(mgr->isOverutilized(taskId), false);

  // One page: utilization is queued bytes over the configured capacity.
  // Producers are only blocked *after* adding data (UcxOutputQueue::
  // checkBlocked), so queuedBytes_ may exceed maxSize_ and the ratio is not
  // bounded by 1.0.
  enqueue(taskId, 0, /*size=*/10);
  stats = mgr->stats(taskId);
  ASSERT_TRUE(stats.has_value());
  const int64_t bufferedBytes = stats->bufferedBytes;
  ASSERT_GT(bufferedBytes, 0);

  auto utilization = mgr->getUtilization(taskId);
  ASSERT_TRUE(utilization.has_value());
  EXPECT_GT(*utilization, 0.0);
  EXPECT_DOUBLE_EQ(
      *utilization, bufferedBytes / static_cast<double>(maxOutputBufferSize));

  const auto halfCapacity = static_cast<int64_t>(maxOutputBufferSize / 2);
  auto overutilized = mgr->isOverutilized(taskId);
  ASSERT_TRUE(overutilized.has_value());
  EXPECT_EQ(*overutilized, bufferedBytes > halfCapacity);

  // Fill past half the capacity: the flag must follow the queued bytes. The
  // iteration bound only stops a runaway loop if enqueue ever stops
  // accumulating; the assertion after it is what the case actually checks.
  for (int i = 0; i < 100 && mgr->stats(taskId)->bufferedBytes <= halfCapacity;
       ++i) {
    enqueue(taskId, 0, /*size=*/10);
  }
  ASSERT_GT(mgr->stats(taskId)->bufferedBytes, halfCapacity);
  EXPECT_EQ(mgr->isOverutilized(taskId), true);
  ASSERT_TRUE(mgr->getUtilization(taskId).has_value());
  EXPECT_GT(*mgr->getUtilization(taskId), 0.5);

  EXPECT_TRUE(mgr->updateNumDrivers(taskId, 2));
  EXPECT_TRUE(mgr->updateOutputBuffers(taskId, numDestinations, true));
  EXPECT_FALSE(mgr->toString(taskId).empty());

  mgr->removeTask(taskId);
  EXPECT_EQ(mgr->stats(taskId), std::nullopt);
}

// The output half of the kUcx registration: the entry the manager is published
// under, and that a second registration replaces rather than rejects.
TEST_F(UcxOutputQueueManagerTest, registersUcxOutputTransport) {
  // Start from a clean baseline so this case does not depend on registration
  // state left behind by other suites in the binary. unregisterAll() re-seeds
  // the built-in in-memory default, so only kUcx is actually cleared.
  exec::OutputTransportRegistry::unregisterAll();
  ASSERT_EQ(
      exec::OutputTransportRegistry::tryGet(
          std::string{core::TransportKind::kUcx}),
      nullptr);

  registerUcxTransports();
  auto entry = exec::OutputTransportRegistry::tryGet(
      std::string{core::TransportKind::kUcx});
  ASSERT_NE(entry, nullptr);
  EXPECT_EQ(entry->manager, UcxOutputQueueManager::getInstanceRef());
  EXPECT_TRUE(static_cast<bool>(entry->makeOutputOperator));

  // Idempotent: a second call replaces the entry rather than throwing on the
  // duplicate key.
  registerUcxTransports();
  auto entryAfterSecondCall = exec::OutputTransportRegistry::tryGet(
      std::string{core::TransportKind::kUcx});
  ASSERT_NE(entryAfterSecondCall, nullptr);
  EXPECT_EQ(
      entryAfterSecondCall->manager, UcxOutputQueueManager::getInstanceRef());

  // unregisterUcxTransports() erases kUcx from both registries and leaves the
  // in-memory default alone.
  unregisterUcxTransports();
  EXPECT_EQ(
      exec::OutputTransportRegistry::tryGet(
          std::string{core::TransportKind::kUcx}),
      nullptr);
  EXPECT_EQ(
      exec::ExchangeTransportRegistry::tryGet(
          std::string{core::TransportKind::kUcx}),
      nullptr);
  EXPECT_NE(
      exec::OutputTransportRegistry::tryGet(
          std::string{core::TransportKind::kInMemory}),
      nullptr);
}

TEST_F(UcxOutputQueueManagerTest, basicPartitioned) {
  vector_size_t size = 100;
  std::string taskId = "t0";
  auto task = initializeTask(taskId, 5 /* numDestinations*/, 1 /*numDrivers*/);

  ASSERT_FALSE(queueManager_->isFinished(taskId));

  for (int destination = 0; destination < 5; ++destination) {
    enqueue(taskId, destination, size);
  }
  EXPECT_FALSE(queueManager_->isFinished(taskId));

  for (int destination = 0; destination < 5; destination++) {
    fetch(taskId, destination);
  }

  EXPECT_FALSE(queueManager_->isFinished(taskId));

  for (int destination = 0; destination < 3; destination++) {
    enqueue(taskId, destination, size);
  }

  for (int destination = 0; destination < 3; destination++) {
    fetch(taskId, destination);
  }

  // destinations 0-2 received 2 packed_columns each
  // destinations 3-4 received 1 packed_columns each

  bool receivedEndMarker3;
  registerForEndMarker(taskId, 3, receivedEndMarker3);

  bool receivedData4;
  registerForData(taskId, 4, receivedData4);

  enqueue(taskId, 4, size);
  EXPECT_TRUE(receivedData4);

  noMoreData(taskId);
  EXPECT_TRUE(receivedEndMarker3);
  EXPECT_FALSE(queueManager_->isFinished(taskId));

  for (int destination = 0; destination < 3; destination++) {
    fetchEndMarker(taskId, destination);
  }

  EXPECT_TRUE(task->isRunning());

  deleteResults(taskId, 3);
  fetchEndMarker(taskId, 4);
  EXPECT_TRUE(queueManager_->isFinished(taskId));

  queueManager_->removeTask(taskId);
  EXPECT_TRUE(task->isFinished());
}

TEST_F(UcxOutputQueueManagerTest, invalidReaderDestinations) {
  const std::string taskId = "invalidReaderDestinations";
  initializeTask(taskId, 1, 1);
  for (int destination : {-1, 1, std::numeric_limits<int>::max()}) {
    bool receivedEnd{false};
    queueManager_->getData(
        taskId, destination, receiveEndMarker(destination, receivedEnd));
    EXPECT_TRUE(receivedEnd);
    queueManager_->deleteResults(taskId, destination);
  }
  noMoreData(taskId);
  fetchEndMarker(taskId, 0);
  EXPECT_TRUE(queueManager_->isFinished(taskId));
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, basicAsyncFetch) {
  const vector_size_t size = 10;
  const std::string taskId = "t0";
  int numPartitions = 1;
  bool earlyTermination = false;

  initializeTask(taskId, numPartitions, 1);

  // asynchronously fetch data.
  int64_t fetchedPackedColumns = 0;
  std::thread thread([&]() {
    dataFetcher(taskId, 0, fetchedPackedColumns, earlyTermination);
  });
  const int totalPackedColumns = 100;
  int64_t producedPackedColumns = 0;

  for (int i = 0; i < totalPackedColumns; ++i) {
    const int partition = 0;
    try {
      enqueue(taskId, partition, size);
    } catch (...) {
      // Early termination might cause the task to fail early.
      ASSERT_TRUE(earlyTermination);
      break;
    }
    ++producedPackedColumns;
    if (folly::Random().oneIn(4)) {
      std::this_thread::sleep_for(std::chrono::microseconds(5)); // NOLINT
    }
  }
  noMoreData(taskId);

  thread.join();

  if (!earlyTermination) {
    ASSERT_EQ(fetchedPackedColumns, producedPackedColumns);
  }
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, lateTaskCreation) {
  const vector_size_t size = 10;
  const std::string taskId = "t0";
  int numPartitions = 1;
  int destination = 0;

  // Clear stale state from prior tests (removeTask on a non-existing queue
  // clears the removedTasks_ set, allowing getData to create a placeholder).
  queueManager_->removeTask(taskId);

  // Fetch data from a non-existing task.
  struct Response {
    std::shared_ptr<cudf::packed_columns> data;
    std::vector<int64_t> remainingBytes;
  };
  folly::Promise<Response> promise;
  auto future = promise.getSemiFuture();
  queueManager_->getData(
      taskId,
      destination,
      [&promise](
          std::shared_ptr<cudf::packed_columns> data,
          vector_size_t /*numRows*/,
          std::vector<int64_t> remainingBytes) {
        promise.setValue(Response{std::move(data), std::move(remainingBytes)});
      });

  // A placeholder has no configured capacity until initializeTask().
  std::shared_ptr<exec::OutputBufferManager> mgr = queueManager_;
  EXPECT_EQ(mgr->getUtilization(taskId), std::nullopt);
  EXPECT_EQ(mgr->isOverutilized(taskId), std::nullopt);

  // initialize task.
  auto task = initializeTask(taskId, numPartitions, 1, false);
  // enqueue some data.
  enqueue(taskId, destination, size);
  noMoreData(taskId);
  uint32_t i = 0;
  while (true) {
    ++i;
    future.wait();
    ASSERT_TRUE(future.isReady());
    Response& response = future.value();
    if (!response.data) {
      // nullptr -> end of transmission.
      break;
    }
    folly::Promise<Response> promise;
    future = promise.getSemiFuture();
    queueManager_->getData(
        taskId,
        destination,
        [&promise](
            std::shared_ptr<cudf::packed_columns> data,
            vector_size_t /*numRows*/,
            std::vector<int64_t> remainingBytes) {
          promise.setValue(
              Response{std::move(data), std::move(remainingBytes)});
        });
  }
  ASSERT_EQ(i, 2);

  queueManager_->deleteResults(taskId, destination);
  queueManager_->removeTask(taskId);
  EXPECT_TRUE(task->isFinished());
}

TEST_F(UcxOutputQueueManagerTest, pendingReadersBeforeInitialization) {
  for (auto kind :
       {core::PartitionedOutputNode::Kind::kPartitioned,
        core::PartitionedOutputNode::Kind::kBroadcast}) {
    SCOPED_TRACE(kind);
    const std::string taskId = "pendingBeforeInit";
    queueManager_->removeTask(taskId);
    bool receivedEnd{false};
    queueManager_->getData(taskId, 3, receiveEndMarker(3, receivedEnd));
    EXPECT_FALSE(receivedEnd);
    bool receivedData{false};
    queueManager_->getData(taskId, 0, receiveData(0, receivedData));
    int endCount{0};
    queueManager_->getData(
        taskId,
        std::numeric_limits<int>::max(),
        [&](std::shared_ptr<cudf::packed_columns> data,
            vector_size_t,
            std::vector<int64_t>) {
          EXPECT_EQ(data, nullptr);
          EXPECT_TRUE(queueManager_->stats(taskId).has_value());
          ++endCount;
        });
    EXPECT_FALSE(queueManager_->isFinished(taskId));
    initializeTask(taskId, 1, 1, false, kind);
    EXPECT_EQ(
        endCount,
        kind == core::PartitionedOutputNode::Kind::kPartitioned ? 1 : 0);
    enqueue(taskId, 0, 10);
    EXPECT_TRUE(receivedData);
    EXPECT_NO_THROW(queueManager_->updateOutputBuffers(taskId, 1, true));
    EXPECT_TRUE(receivedEnd);
    EXPECT_EQ(endCount, 1);
    noMoreData(taskId);
    fetchEndMarker(taskId, 0);
    EXPECT_TRUE(queueManager_->isFinished(taskId));
    queueManager_->removeTask(taskId);
  }
}

TEST_F(UcxOutputQueueManagerTest, multiFetchers) {
  const std::vector<bool> earlyTerminations = {false, true};
  for (const auto earlyTermination : earlyTerminations) {
    SCOPED_TRACE(fmt::format("earlyTermination {}", earlyTermination));

    const vector_size_t size = 10;
    const std::string taskId = "t0";
    int numPartitions = 10;
    initializeTask(taskId, numPartitions, 1);

    // create one thread per partition to asynchronously fetch data.
    std::vector<std::thread> threads;
    std::vector<int64_t> fetchedPackedColumns(numPartitions, 0);

    for (size_t i = 0; i < numPartitions; ++i) {
      threads.emplace_back([&, i]() {
        dataFetcher(taskId, i, fetchedPackedColumns.at(i), earlyTermination);
      });
    }

    // enqueue packed columns.
    folly::Random::DefaultGenerator rng;
    rng.seed(1234);
    const int totalPackedColumns = 1000;
    std::vector<int64_t> producedPackedColumns(numPartitions, 0);
    for (int i = 0; i < totalPackedColumns; ++i) {
      // randomly chose a partition.
      const int partition = folly::Random().rand32(rng) % numPartitions;
      try {
        enqueue(taskId, partition, size);
      } catch (...) {
        // Early termination might cause the task to fail early.
        ASSERT_TRUE(earlyTermination);
        break;
      }
      ++producedPackedColumns[partition];
      if (folly::Random().oneIn(4)) {
        std::this_thread::sleep_for(std::chrono::microseconds(5)); // NOLINT
      }
    }
    noMoreData(taskId);

    for (int i = 0; i < threads.size(); ++i) {
      threads[i].join();
    }

    if (!earlyTermination) {
      for (int i = 0; i < numPartitions; ++i) {
        ASSERT_EQ(fetchedPackedColumns[i], producedPackedColumns[i]);
      }
    }
    queueManager_->removeTask(taskId);
  }
}

TEST_F(UcxOutputQueueManagerTest, callbackFiredOnTerminateBeforeInit) {
  const std::string taskId = "orphanTest";
  queueManager_->removeTask(taskId);

  bool receivedEndMarker{false};
  registerForEndMarker(taskId, 0, receivedEndMarker);

  queueManager_->removeTask(taskId);
  EXPECT_TRUE(receivedEndMarker);
}

TEST_F(UcxOutputQueueManagerTest, callbackFiredOnTerminateAfterInit) {
  const std::string taskId = "crashTest";
  constexpr int kNumDestinations = 2;
  auto task = initializeTask(taskId, kNumDestinations, 1);

  std::array<bool, kNumDestinations> receivedEndMarkers{};
  for (int destination = 0; destination < kNumDestinations; ++destination) {
    registerForEndMarker(taskId, destination, receivedEndMarkers[destination]);
  }

  task->requestAbort().wait();
  queueManager_->removeTask(taskId);

  for (int destination = 0; destination < kNumDestinations; ++destination) {
    EXPECT_TRUE(receivedEndMarkers[destination])
        << "for destination " << destination;
  }
}

TEST_F(UcxOutputQueueManagerTest, terminateUnpublishedReader) {
  const std::string taskId = "terminatedPendingReader";
  auto task = initializeTask(
      taskId, 1, 1, true, core::PartitionedOutputNode::Kind::kBroadcast);
  auto queue = std::make_shared<UcxOutputQueue>(
      task, 1, 1, core::PartitionedOutputNode::Kind::kBroadcast);
  int endCount{0};
  queue->getData(
      5,
      [&](std::shared_ptr<cudf::packed_columns> data,
          vector_size_t,
          std::vector<int64_t>) {
        EXPECT_EQ(data, nullptr);
        // A racing reader must not register another pending callback.
        bool receivedEnd{false};
        queue->getData(10, receiveEndMarker(10, receivedEnd));
        EXPECT_TRUE(receivedEnd);
        ++endCount;
      });
  EXPECT_EQ(endCount, 0);
  queue->terminate(/*producerFailed=*/false);
  queue->terminate(/*producerFailed=*/false);
  EXPECT_EQ(endCount, 1);
  queue->updateOutputBuffers(3, true);
  EXPECT_FALSE(queue->stats().noMoreBuffers);
  bool receivedEnd{false};
  queue->getData(0, receiveEndMarker(0, receivedEnd));
  EXPECT_TRUE(receivedEnd);
  queueManager_->removeTask(taskId);
}

TEST_F(
    UcxOutputQueueManagerTest,
    intraNodeEligibilityWaitsForPartitionedTaskInitialization) {
  const std::string taskId = "partitionedEligibility";
  queueManager_->removeTask(taskId);

  std::optional<bool> eligibility;
  queueManager_->notifyOnIntraNodeEligibility(
      taskId, [&](bool value) { eligibility = value; });
  EXPECT_FALSE(eligibility.has_value());

  auto task = initializeTask(
      taskId,
      /*numDestinations=*/2,
      /*numDrivers=*/1,
      /*cleanup=*/false,
      core::PartitionedOutputNode::Kind::kPartitioned);

  ASSERT_TRUE(eligibility.has_value());
  EXPECT_TRUE(*eligibility);
  queueManager_->removeTask(taskId);
}

TEST_F(
    UcxOutputQueueManagerTest,
    intraNodeEligibilityWaitsForBroadcastTaskInitialization) {
  const std::string taskId = "broadcastEligibility";
  queueManager_->removeTask(taskId);

  std::optional<bool> eligibility;
  queueManager_->notifyOnIntraNodeEligibility(
      taskId, [&](bool value) { eligibility = value; });
  EXPECT_FALSE(eligibility.has_value());

  auto task = initializeTask(
      taskId,
      /*numDestinations=*/2,
      /*numDrivers=*/1,
      /*cleanup=*/false,
      core::PartitionedOutputNode::Kind::kBroadcast);

  ASSERT_TRUE(eligibility.has_value());
  EXPECT_FALSE(*eligibility);
  queueManager_->removeTask(taskId);
}

TEST_F(
    UcxOutputQueueManagerTest,
    intraNodeEligibilityResolvesWhenPlaceholderIsRemoved) {
  const std::string taskId = "removedEligibility";
  queueManager_->removeTask(taskId);

  std::optional<bool> eligibility;
  queueManager_->notifyOnIntraNodeEligibility(
      taskId, [&](bool value) { eligibility = value; });
  EXPECT_FALSE(eligibility.has_value());

  queueManager_->removeTask(taskId);

  ASSERT_TRUE(eligibility.has_value());
  EXPECT_FALSE(*eligibility);
}

// removeTask() decides what the consumers of the removed task are told, from
// the state the task ended in, and keeps the decision for fetches that arrive
// later. Only a task that finished may hand out the end-of-stream marker: a
// consumer that took a failed task's marker for a complete stream would finish
// on the task's partial output, and the coordinator would report the query
// FINISHED (observed: SELECT count(*) over a GPU scan that threw ended
// FINISHED with 0 rows).
TEST_F(UcxOutputQueueManagerTest, removedFailedTaskReportsFailure) {
  const std::string taskId = "failedProducer";
  auto task =
      initializeTask(taskId, 2 /* numDestinations */, 1 /* numDrivers */);
  EXPECT_FALSE(queueManager_->producerFailure(taskId).has_value());

  // Destination 0 has a server waiting for data; destination 1 holds a page
  // nobody has fetched.
  bool receivedEndMarker = false;
  registerForEndMarker(taskId, 0, receivedEndMarker);
  enqueue(taskId, 1, 10);

  task->setError("No cuDF expression evaluator can handle regexp_like");
  ASSERT_EQ(task->state(), TaskState::kFailed);
  queueManager_->removeTask(taskId);

  // The pending fetch completes with nullptr, and the manager records why:
  // the exchange server behind the fetch reports the failure rather than the
  // end of the stream.
  EXPECT_TRUE(receivedEndMarker);
  auto failure = queueManager_->producerFailure(taskId);
  ASSERT_TRUE(failure.has_value());
  EXPECT_THAT(
      *failure,
      testing::HasSubstr(
          "No cuDF expression evaluator can handle regexp_like"));

  // A fetch arriving after the removal is answered the same way, and the page
  // the failed task left behind is not handed out.
  fetch(taskId, 1, /*expectedEndMarker=*/true);
  fetch(taskId, 0, /*expectedEndMarker=*/true);
  EXPECT_TRUE(queueManager_->producerFailure(taskId).has_value());

  // A task initialized under the same id starts afresh.
  auto reused = initializeTask(taskId, 1, 1, /*cleanup=*/false);
  EXPECT_FALSE(queueManager_->producerFailure(taskId).has_value());
  queueManager_->removeTask(taskId);
}

// The coordinator aborts the producers of a query whose outcome is already
// fixed: it failed elsewhere, it finished early (a LIMIT satisfied) or the user
// cancelled it; in presto_cpp every coordinator DELETE is an abort. Their
// consumers are torn down by the same decision and keep getting the end of the
// stream, so that a consumer still polling stops without an error of its own:
// a LIMIT query must not end FAILED because its producers were aborted.
TEST_F(UcxOutputQueueManagerTest, removedAbortedTaskEndsStream) {
  const std::string taskId = "abortedProducer";
  auto task = initializeTask(taskId, 1, 1);
  bool receivedEndMarker = false;
  registerForEndMarker(taskId, 0, receivedEndMarker);

  task->requestAbort().wait();
  ASSERT_EQ(task->state(), TaskState::kAborted);
  queueManager_->removeTask(taskId);

  EXPECT_TRUE(receivedEndMarker);
  EXPECT_FALSE(queueManager_->producerFailure(taskId).has_value());
  // A late fetch gets the end marker too.
  fetch(taskId, 0, /*expectedEndMarker=*/true);
  EXPECT_FALSE(queueManager_->producerFailure(taskId).has_value());
}

// A cancelled task did not finish either, and on a presto_cpp worker only the
// local abandoned-task cleanup cancels a task (its coordinator stopped polling
// it), a decision the workers of its consumers know nothing about. The
// consumers may be live, so they must fail rather than finish on the task's
// partial output.
TEST_F(UcxOutputQueueManagerTest, removedCancelledTaskReportsFailure) {
  const std::string taskId = "cancelledProducer";
  auto task = initializeTask(taskId, 1, 1);
  bool receivedEndMarker = false;
  registerForEndMarker(taskId, 0, receivedEndMarker);

  task->requestCancel().wait();
  ASSERT_EQ(task->state(), TaskState::kCanceled);
  queueManager_->removeTask(taskId);

  // The pending fetch completes with nullptr, which the exchange server
  // behind it turns into the recorded failure.
  EXPECT_TRUE(receivedEndMarker);
  auto failure = queueManager_->producerFailure(taskId);
  ASSERT_TRUE(failure.has_value());
  EXPECT_THAT(*failure, testing::HasSubstr("was cancelled"));
  fetch(taskId, 0, /*expectedEndMarker=*/true);
  EXPECT_TRUE(queueManager_->producerFailure(taskId).has_value());
}

// The recorded error text is bounded to what a failure message carries on the
// wire, so that a long error does not stay in the manager at full length.
TEST_F(UcxOutputQueueManagerTest, removedFailedTaskErrorTextIsBounded) {
  const std::string taskId = "verboseFailedProducer";
  auto task = initializeTask(taskId, 1, 1);
  task->setError(std::string(kMaxProducerErrorBytes + 100, 'x'));
  ASSERT_EQ(task->state(), TaskState::kFailed);
  queueManager_->removeTask(taskId);

  auto failure = queueManager_->producerFailure(taskId);
  ASSERT_TRUE(failure.has_value());
  EXPECT_EQ(failure->size(), kMaxProducerErrorBytes);
}

// A task that finished hands out the end marker, when it is removed and after.
TEST_F(UcxOutputQueueManagerTest, removedFinishedTaskEndsStream) {
  const std::string taskId = "finishedProducer";
  auto task = initializeTask(taskId, 1, 1);
  enqueue(taskId, 0, 10);
  noMoreData(taskId);
  EXPECT_EQ(fetchNumRows(taskId, 0), 10);
  // Fetching the end marker and deleting the results finishes the task: a
  // never-started task has no drivers to wait for.
  fetchEndMarker(taskId, 0);
  ASSERT_TRUE(task->isFinished());

  queueManager_->removeTask(taskId);
  EXPECT_FALSE(queueManager_->producerFailure(taskId).has_value());
  fetch(taskId, 0, /*expectedEndMarker=*/true);
  EXPECT_FALSE(queueManager_->producerFailure(taskId).has_value());
}

// A placeholder queue stands for a task that consumers connected to before it
// published its metadata. Removing it means the task went away without ever
// initializing its output, so it cannot have finished: its consumers fail.
TEST_F(UcxOutputQueueManagerTest, removedPlaceholderReportsFailure) {
  const std::string taskId = "removedPlaceholder";
  queueManager_->removeTask(taskId); // ensure clean state
  EXPECT_FALSE(queueManager_->producerFailure(taskId).has_value());

  bool receivedEndMarker = false;
  registerForEndMarker(taskId, 0, receivedEndMarker);
  queueManager_->removeTask(taskId);

  EXPECT_TRUE(receivedEndMarker);
  auto failure = queueManager_->producerFailure(taskId);
  ASSERT_TRUE(failure.has_value());
  EXPECT_THAT(
      *failure, testing::HasSubstr("before its output queue was initialized"));
}

// Task::terminate() removes a task only after it left kRunning. A queue removed
// from under a running task cannot be complete either, so its consumers fail
// rather than finish on whatever they received.
TEST_F(UcxOutputQueueManagerTest, removedRunningTaskReportsFailure) {
  const std::string taskId = "runningProducer";
  auto task = initializeTask(taskId, 1, 1);
  ASSERT_TRUE(task->isRunning());
  queueManager_->removeTask(taskId);
  auto failure = queueManager_->producerFailure(taskId);
  ASSERT_TRUE(failure.has_value());
  EXPECT_THAT(*failure, testing::HasSubstr("while the task was running"));
}

// --- Broadcast tests ---

// Basic broadcast: enqueue data, all destinations receive the same data.
TEST_F(UcxOutputQueueManagerTest, broadcastBasic) {
  const vector_size_t size = 100;
  const std::string taskId = "broadcast0";
  const int numDestinations = 3;

  auto task = initializeTask(
      taskId,
      numDestinations,
      1 /* numDrivers */,
      true /* cleanup */,
      core::PartitionedOutputNode::Kind::kBroadcast);

  // Broadcast must not be finished before noMoreQueues.
  EXPECT_FALSE(queueManager_->isFinished(taskId));

  // Tell the queue manager the final number of destinations.
  queueManager_->updateOutputBuffers(taskId, numDestinations, true);

  // Enqueue one batch (broadcast always uses destination 0).
  enqueue(taskId, 0, size);

  // All destinations should receive the data.
  for (int dest = 0; dest < numDestinations; ++dest) {
    fetch(taskId, dest);
  }

  // Signal no more data.
  noMoreData(taskId);

  // Fetch end markers from all destinations.
  for (int dest = 0; dest < numDestinations; ++dest) {
    fetchEndMarker(taskId, dest);
  }

  EXPECT_TRUE(queueManager_->isFinished(taskId));
  queueManager_->removeTask(taskId);
}

// Broadcast: late destination receives backfilled data.
TEST_F(UcxOutputQueueManagerTest, broadcastLateDestination) {
  const vector_size_t size = 50;
  const std::string taskId = "broadcast1";

  // Start with 2 destinations.
  auto task = initializeTask(
      taskId,
      2 /* numDestinations */,
      1 /* numDrivers */,
      true /* cleanup */,
      core::PartitionedOutputNode::Kind::kBroadcast);

  // Enqueue 2 batches before the 3rd destination arrives.
  enqueue(taskId, 0, size);
  enqueue(taskId, 0, size);

  // Fetch from existing destinations to verify data is there.
  fetch(taskId, 0);
  fetch(taskId, 1);

  // Now add a 3rd destination (late arrival). It should be backfilled.
  queueManager_->updateOutputBuffers(taskId, 3, false);

  // The new destination should have both batches.
  fetch(taskId, 2);
  fetch(taskId, 2);

  // Finalize destinations and data.
  queueManager_->updateOutputBuffers(taskId, 3, true);
  noMoreData(taskId);

  // Fetch remaining data + end markers.
  fetch(taskId, 0);
  fetchEndMarker(taskId, 0);
  fetch(taskId, 1);
  fetchEndMarker(taskId, 1);
  fetchEndMarker(taskId, 2);

  EXPECT_TRUE(queueManager_->isFinished(taskId));
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, broadcastReaderArrivesBeforeBufferUpdate) {
  for (bool hasData : {false, true}) {
    for (bool atEnd : {false, true}) {
      SCOPED_TRACE(fmt::format("hasData={} atEnd={}", hasData, atEnd));
      const std::string taskId = "broadcastPendingReader";
      initializeTask(
          taskId, 1, 1, true, core::PartitionedOutputNode::Kind::kBroadcast);
      if (hasData) {
        enqueue(taskId, 0, 10);
      }
      if (atEnd) {
        noMoreData(taskId);
      }
      int dataCount{0};
      int endCount{0};
      auto receive = [&](std::shared_ptr<cudf::packed_columns> data,
                         vector_size_t rows,
                         std::vector<int64_t>) {
        // Re-enter the manager and queue to detect notifications under locks.
        EXPECT_TRUE(queueManager_->stats(taskId).has_value());
        if (data) {
          ++dataCount;
          EXPECT_EQ(rows, 10);
        } else {
          ++endCount;
          EXPECT_EQ(rows, 0);
        }
      };
      const auto bytes = queueManager_->stats(taskId)->bufferedBytes;
      queueManager_->getData(taskId, 1, receive);
      EXPECT_EQ(dataCount, 0);
      EXPECT_EQ(endCount, 0);
      EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, bytes);

      queueManager_->updateOutputBuffers(taskId, 2, false);
      EXPECT_EQ(dataCount, hasData ? 1 : 0);
      EXPECT_EQ(endCount, !hasData && atEnd ? 1 : 0);
      if (hasData) {
        queueManager_->getData(taskId, 1, receive);
      }
      if (!atEnd) {
        EXPECT_EQ(endCount, 0);
        noMoreData(taskId);
      }
      EXPECT_EQ(endCount, 1);
      queueManager_->updateOutputBuffers(taskId, 2, true);
      queueManager_->deleteResults(taskId, 0);
      queueManager_->deleteResults(taskId, 1);
      EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, 0);
      EXPECT_TRUE(queueManager_->isFinished(taskId));
      queueManager_->removeTask(taskId);
    }
  }
}

TEST_F(UcxOutputQueueManagerTest, broadcastLargeDestinationBothArrivalOrders) {
  for (bool readerFirst : {false, true}) {
    SCOPED_TRACE(readerFirst);
    const std::string taskId = "broadcastLargeDestination";
    constexpr int kDestination = 4096;
    initializeTask(
        taskId, 1, 1, true, core::PartitionedOutputNode::Kind::kBroadcast);
    enqueue(taskId, 0, 10);
    noMoreData(taskId);
    bool receivedData{false};
    if (readerFirst) {
      queueManager_->getData(
          taskId, kDestination, receiveData(kDestination, receivedData));
      EXPECT_FALSE(receivedData);
      queueManager_->updateOutputBuffers(taskId, 2, false);
      EXPECT_FALSE(receivedData);
    }
    queueManager_->updateOutputBuffers(taskId, kDestination + 1, true);
    if (!readerFirst) {
      queueManager_->getData(
          taskId, kDestination, receiveData(kDestination, receivedData));
    }
    EXPECT_TRUE(receivedData);
    fetchEndMarker(taskId, kDestination);
    for (int destination = 0; destination < kDestination; ++destination) {
      queueManager_->deleteResults(taskId, destination);
    }
    EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, 0);
    EXPECT_TRUE(queueManager_->isFinished(taskId));
    queueManager_->removeTask(taskId);
  }
}

TEST_F(UcxOutputQueueManagerTest, deleteUnpublishedReader) {
  const std::string taskId = "deletedPendingReader";
  initializeTask(
      taskId, 1, 1, true, core::PartitionedOutputNode::Kind::kBroadcast);
  enqueue(taskId, 0, 10);
  bool receivedEnd{false};
  queueManager_->getData(taskId, 1, receiveEndMarker(1, receivedEnd));
  EXPECT_FALSE(receivedEnd);
  queueManager_->deleteResults(taskId, 1);
  EXPECT_TRUE(receivedEnd);
  const auto bytes = queueManager_->stats(taskId)->bufferedBytes;
  queueManager_->updateOutputBuffers(taskId, 2, true);
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, bytes);
  bool retryEnd{false};
  queueManager_->getData(taskId, 1, receiveEndMarker(1, retryEnd));
  EXPECT_TRUE(retryEnd);
  noMoreData(taskId);
  queueManager_->deleteResults(taskId, 0);
  EXPECT_TRUE(queueManager_->isFinished(taskId));
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, deleteUnpublishedDestinationBeforeGetData) {
  const std::string taskId = "deletedUnpublishedDestination";
  initializeTask(
      taskId, 1, 1, true, core::PartitionedOutputNode::Kind::kBroadcast);
  enqueue(taskId, 0, 10);
  const auto pageBytes = queueManager_->stats(taskId)->bufferedBytes;
  queueManager_->deleteResults(taskId, -1);
  queueManager_->deleteResults(taskId, 2);
  bool receivedEnd{false};
  queueManager_->getData(taskId, 2, receiveEndMarker(2, receivedEnd));
  EXPECT_TRUE(receivedEnd);
  queueManager_->updateOutputBuffers(taskId, 3, true);
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, 2 * pageBytes);
  noMoreData(taskId);
  for (int destination : {0, 1}) {
    fetch(taskId, destination);
    fetchEndMarker(taskId, destination);
  }
  EXPECT_TRUE(queueManager_->isFinished(taskId));
  queueManager_->removeTask(taskId);
}

// Broadcast: isFinished requires noMoreQueues.
TEST_F(UcxOutputQueueManagerTest, broadcastNotFinishedWithoutNoMoreQueues) {
  const std::string taskId = "broadcast2";

  auto task = initializeTask(
      taskId,
      2 /* numDestinations */,
      1 /* numDrivers */,
      true /* cleanup */,
      core::PartitionedOutputNode::Kind::kBroadcast);

  // Signal no more data.
  noMoreData(taskId);

  // Fetch end markers and delete results from all destinations.
  fetchEndMarker(taskId, 0);
  fetchEndMarker(taskId, 1);

  // Still not finished because noMoreQueues hasn't been signaled.
  EXPECT_FALSE(queueManager_->isFinished(taskId));

  // Signal no more queues.
  queueManager_->updateOutputBuffers(taskId, 2, true);

  EXPECT_TRUE(queueManager_->isFinished(taskId));
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, broadcastEndsReaderAfterFinalBuffers) {
  const std::string taskId = "broadcastReaderAfterFinalBuffers";
  initializeTask(
      taskId, 1, 1, true, core::PartitionedOutputNode::Kind::kBroadcast);
  queueManager_->updateOutputBuffers(taskId, 1, true);
  bool receivedEnd{false};
  queueManager_->getData(taskId, 1, receiveEndMarker(1, receivedEnd));
  EXPECT_TRUE(receivedEnd);
  EXPECT_TRUE(queueManager_->updateOutputBuffers(taskId, 1, true));
  VELOX_ASSERT_THROW(
      queueManager_->updateOutputBuffers(taskId, 2, true),
      "Cannot add broadcast destinations after no more output buffers");
  queueManager_->deleteResults(taskId, 1);
  noMoreData(taskId);
  fetchEndMarker(taskId, 0);
  EXPECT_TRUE(queueManager_->isFinished(taskId));
  queueManager_->removeTask(taskId);
}

TEST_F(UcxOutputQueueManagerTest, unpublishedReadersDoNotAmplifyBackpressure) {
  const std::string taskId = "broadcastSparseReaders";
  auto page = makePackedColumns(10);
  const auto pageBytes = page->gpu_data->size();
  ASSERT_GT(pageBytes, 0);
  // One queued page fits; a phantom destination would block the producer.
  auto task = initializeTask(
      taskId,
      1,
      1,
      true,
      core::PartitionedOutputNode::Kind::kBroadcast,
      pageBytes * 2);
  int endCount{0};
  for (int destination : {5, 4095, std::numeric_limits<int>::max()}) {
    queueManager_->getData(
        taskId,
        destination,
        [&](std::shared_ptr<cudf::packed_columns> data,
            vector_size_t rows,
            std::vector<int64_t> remaining) {
          EXPECT_EQ(data, nullptr);
          EXPECT_EQ(rows, 0);
          EXPECT_TRUE(remaining.empty());
          EXPECT_TRUE(queueManager_->stats(taskId).has_value());
          ++endCount;
        });
  }
  EXPECT_EQ(endCount, 0);
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, 0);
  queueManager_->updateOutputBuffers(taskId, 1, false);
  EXPECT_EQ(endCount, 0);
  queueManager_->enqueue(taskId, 0, std::move(page), 10);
  EXPECT_EQ(endCount, 0);
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, pageBytes);
  EXPECT_DOUBLE_EQ(*queueManager_->getUtilization(taskId), 0.5);
  ContinueFuture future;
  EXPECT_FALSE(queueManager_->checkBlocked(taskId, &future));
  noMoreData(taskId);
  fetch(taskId, 0);
  fetchEndMarker(taskId, 0);
  EXPECT_EQ(endCount, 0);
  EXPECT_EQ(queueManager_->stats(taskId)->bufferedBytes, 0);
  EXPECT_FALSE(task->isFinished());
  queueManager_->updateOutputBuffers(taskId, 1, true);
  EXPECT_EQ(endCount, 3);
  EXPECT_TRUE(queueManager_->isFinished(taskId));
  EXPECT_TRUE(task->isFinished());
  queueManager_->removeTask(taskId);
  EXPECT_EQ(endCount, 3);
}

// Broadcast: end marker propagated to late-arriving destinations.
TEST_F(UcxOutputQueueManagerTest, broadcastEndMarkerToLateDestination) {
  const std::string taskId = "broadcast3";

  auto task = initializeTask(
      taskId,
      1 /* numDestinations */,
      1 /* numDrivers */,
      true /* cleanup */,
      core::PartitionedOutputNode::Kind::kBroadcast);

  enqueue(taskId, 0, 10);
  noMoreData(taskId);

  // Add a late destination after end marker was set.
  queueManager_->updateOutputBuffers(taskId, 2, true);

  // Destination 0: data + end marker.
  fetch(taskId, 0);
  fetchEndMarker(taskId, 0);

  // Destination 1 (late): backfilled data + end marker.
  fetch(taskId, 1);
  fetchEndMarker(taskId, 1);

  EXPECT_TRUE(queueManager_->isFinished(taskId));
  queueManager_->removeTask(taskId);
}

// --- Arbitrary tests ---
//
// Presto's SCALED / ROUND_ROBIN partitioning (the exchange in front of a
// TableWriter stage) plans a PartitionedOutputNode of kind kArbitrary with
// numPartitions == 1, so the producer enqueues every batch at destination 0 and
// the queue spreads the batches over the live destinations round-robin.

// Batches alternate over the destinations in enqueue order; each queue keeps
// its own FIFO order, and nothing is duplicated or lost.
TEST_F(UcxOutputQueueManagerTest, arbitraryRoundRobin) {
  const std::string taskId = "arbitrary0";
  const int numDestinations = 3;

  auto task = initializeTask(
      taskId,
      numDestinations,
      1 /* numDrivers */,
      true /* cleanup */,
      core::PartitionedOutputNode::Kind::kArbitrary);
  queueManager_->updateOutputBuffers(taskId, numDestinations, true);

  // The producer addresses an arbitrary output through destination 0 only.
  VELOX_ASSERT_THROW(
      enqueue(taskId, 1, 10), "Arbitrary output uses destination 0");

  const std::vector<vector_size_t> batchRows = {10, 20, 30, 40, 50, 60};
  for (const auto rows : batchRows) {
    enqueue(taskId, 0, rows);
  }

  // Counted once per batch, as for partitioned output.
  auto stats = queueManager_->stats(taskId);
  ASSERT_TRUE(stats.has_value());
  const auto numBatches = static_cast<int64_t>(batchRows.size());
  EXPECT_EQ(stats->totalPagesSent, numBatches);
  EXPECT_EQ(stats->totalRowsSent, 210);
  EXPECT_EQ(stats->bufferedPages, numBatches);

  EXPECT_EQ(fetchNumRows(taskId, 0), 10);
  EXPECT_EQ(fetchNumRows(taskId, 1), 20);
  EXPECT_EQ(fetchNumRows(taskId, 2), 30);
  EXPECT_EQ(fetchNumRows(taskId, 0), 40);
  EXPECT_EQ(fetchNumRows(taskId, 1), 50);
  EXPECT_EQ(fetchNumRows(taskId, 2), 60);

  stats = queueManager_->stats(taskId);
  ASSERT_TRUE(stats.has_value());
  EXPECT_EQ(stats->bufferedBytes, 0);
  EXPECT_EQ(stats->bufferedPages, 0);

  noMoreData(taskId);

  // A seventh page on any queue would surface here instead of the end marker.
  for (int dest = 0; dest < numDestinations; ++dest) {
    fetchEndMarker(taskId, dest);
  }

  EXPECT_TRUE(queueManager_->isFinished(taskId));
  queueManager_->removeTask(taskId);
  EXPECT_TRUE(task->isFinished());
}

// A destination added while the task runs is not backfilled (unlike
// broadcast); it joins the round-robin from the next batch on.
TEST_F(UcxOutputQueueManagerTest, arbitraryLateDestination) {
  const std::string taskId = "arbitrary1";

  // numPartitions == 1, as Presto plans it.
  auto task = initializeTask(
      taskId,
      1 /* numDestinations */,
      1 /* numDrivers */,
      true /* cleanup */,
      core::PartitionedOutputNode::Kind::kArbitrary);

  enqueue(taskId, 0, 10);
  enqueue(taskId, 0, 20);

  queueManager_->updateOutputBuffers(taskId, 2, false);

  // Nothing queued for the new destination: the callback is installed, not
  // fired.
  bool receivedData1;
  registerForData(taskId, 1, receivedData1);

  // The cursor stands at destination 0 after two single-queue batches, so the
  // third batch stays on 0 and the fourth is the first one routed to 1.
  enqueue(taskId, 0, 30);
  EXPECT_FALSE(receivedData1);
  enqueue(taskId, 0, 40);
  EXPECT_TRUE(receivedData1);

  EXPECT_EQ(fetchNumRows(taskId, 0), 10);
  EXPECT_EQ(fetchNumRows(taskId, 0), 20);
  EXPECT_EQ(fetchNumRows(taskId, 0), 30);

  queueManager_->updateOutputBuffers(taskId, 2, true);
  noMoreData(taskId);

  fetchEndMarker(taskId, 0);
  fetchEndMarker(taskId, 1);

  EXPECT_TRUE(queueManager_->isFinished(taskId));
  queueManager_->removeTask(taskId);
  EXPECT_TRUE(task->isFinished());
}

// A deleted destination is skipped by the round-robin; the remaining ones
// share the batches and nothing is dropped.
TEST_F(UcxOutputQueueManagerTest, arbitrarySkipsDeletedDestination) {
  const std::string taskId = "arbitrary2";
  const int numDestinations = 3;

  auto task = initializeTask(
      taskId,
      numDestinations,
      1 /* numDrivers */,
      true /* cleanup */,
      core::PartitionedOutputNode::Kind::kArbitrary);
  queueManager_->updateOutputBuffers(taskId, numDestinations, true);

  deleteResults(taskId, 1);

  for (const auto rows : {10, 20, 30, 40}) {
    enqueue(taskId, 0, rows);
  }

  auto stats = queueManager_->stats(taskId);
  ASSERT_TRUE(stats.has_value());
  EXPECT_EQ(stats->totalPagesSent, 4);
  EXPECT_EQ(stats->totalRowsSent, 100);

  EXPECT_EQ(fetchNumRows(taskId, 0), 10);
  EXPECT_EQ(fetchNumRows(taskId, 2), 20);
  EXPECT_EQ(fetchNumRows(taskId, 0), 30);
  EXPECT_EQ(fetchNumRows(taskId, 2), 40);

  noMoreData(taskId);
  fetchEndMarker(taskId, 0);
  fetchEndMarker(taskId, 2);

  EXPECT_TRUE(queueManager_->isFinished(taskId));
  queueManager_->removeTask(taskId);
  EXPECT_TRUE(task->isFinished());
}

// Once every destination has been deleted a batch is dropped, exactly as the
// partitioned path drops a batch for a deleted queue, and the statistics do
// not count it.
TEST_F(UcxOutputQueueManagerTest, arbitraryDropsWhenAllDestinationsDeleted) {
  const std::string taskId = "arbitrary3";
  const int numDestinations = 2;

  // Deleting the last destination makes the queue report all output consumed,
  // which finishes a task that counts no drivers; enqueue() then rejects the
  // batch for the terminated task before the queue ever sees it. A serial task
  // has its single driver from creation on and stays running until drained,
  // so the batch reaches the queue.
  auto task = initializeTask(
      taskId,
      numDestinations,
      1 /* numDrivers */,
      true /* cleanup */,
      core::PartitionedOutputNode::Kind::kArbitrary,
      FOUR_GBYTES,
      Task::ExecutionMode::kSerial);
  queueManager_->updateOutputBuffers(taskId, numDestinations, true);

  deleteResults(taskId, 0);
  deleteResults(taskId, 1);
  EXPECT_TRUE(queueManager_->isFinished(taskId));
  ASSERT_TRUE(task->isRunning());

  enqueue(taskId, 0, 10);

  auto stats = queueManager_->stats(taskId);
  ASSERT_TRUE(stats.has_value());
  EXPECT_EQ(stats->totalPagesSent, 0);
  EXPECT_EQ(stats->totalRowsSent, 0);
  EXPECT_EQ(stats->bufferedBytes, 0);
  EXPECT_EQ(stats->bufferedPages, 0);
  EXPECT_TRUE(queueManager_->isFinished(taskId));

  noMoreData(taskId);

  // Drain the serial task so it finishes cleanly.
  while (task->next() != nullptr) {
  }
  EXPECT_TRUE(task->isFinished());
  queueManager_->removeTask(taskId);
}

// A destination added after the producers finished receives only the end
// marker: no backfill for arbitrary output.
TEST_F(UcxOutputQueueManagerTest, arbitraryEndMarkerToLateDestination) {
  const std::string taskId = "arbitrary4";

  auto task = initializeTask(
      taskId,
      1 /* numDestinations */,
      1 /* numDrivers */,
      true /* cleanup */,
      core::PartitionedOutputNode::Kind::kArbitrary);

  enqueue(taskId, 0, 10);
  noMoreData(taskId);

  queueManager_->updateOutputBuffers(taskId, 2, true);

  // Destination 0: data + end marker.
  EXPECT_EQ(fetchNumRows(taskId, 0), 10);
  fetchEndMarker(taskId, 0);

  // Destination 1 (late): end marker only.
  fetchEndMarker(taskId, 1);

  EXPECT_TRUE(queueManager_->isFinished(taskId));
  queueManager_->removeTask(taskId);
  EXPECT_TRUE(task->isFinished());
}
