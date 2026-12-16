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
// Assisted by watsonx Code Assistant
#include "velox/experimental/ucx-exchange/UcxOutputQueueManager.h"
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/io/types.hpp>
#include <cudf/table/table.hpp>
#include <rmm/exec_policy.hpp>
#include "velox/experimental/ucx-exchange/IntraNodeTransferRegistry.h"
#include "velox/experimental/ucx-exchange/UcxExchangeProtocol.h"

namespace facebook::velox::ucx_exchange {

namespace {

// Bounds an error text to what a failure message carries on the wire, so that
// the recorded, logged, intra-node and remote texts are one and the same
// string, and a task that failed with a long stack trace does not keep it in
// removedTasks_ for the life of the process.
std::string boundedErrorText(std::string text) {
  if (text.size() > kMaxProducerErrorBytes) {
    text.resize(kMaxProducerErrorBytes);
  }
  return text;
}

// What the consumers of a task being removed are told, decided from the state
// the task ended in. Only a task that finished produced its complete output. A
// consumer that takes another task's end marker for a complete stream finishes
// with a partial result, and the coordinator then reports the query FINISHED
// (see UcxOutputQueueManager::removeTask()). The one exception is a task the
// coordinator aborted (kAborted): an abort follows a decision that already
// fixed the query's outcome, the consumers are torn down by the same decision,
// and the end marker lets one that still polls stop instead of waiting for an
// output that never comes. A cancelled task (kCanceled) is no exception: in
// presto_cpp every coordinator DELETE aborts the task, and the only cancel is
// the worker's own abandoned-task cleanup (no coordinator heartbeat for
// old-task-cleanup-ms), a local decision that the workers of the consumers,
// which may well be live, know nothing about.
std::optional<std::string> producerFailureOf(
    const std::string& taskId,
    const std::shared_ptr<exec::Task>& task) {
  if (task == nullptr) {
    // A placeholder queue: a consumer connected, but the task never published
    // its metadata before it was removed, so it cannot have finished.
    return fmt::format(
        "task {} was removed before its output queue was initialized", taskId);
  }
  switch (task->state()) {
    case exec::TaskState::kFinished:
    case exec::TaskState::kAborted:
      return std::nullopt;
    case exec::TaskState::kCanceled:
      return fmt::format(
          "task {} was cancelled before its output was complete", taskId);
    case exec::TaskState::kFailed: {
      auto message = task->errorMessage();
      if (message.empty()) {
        return fmt::format("task {} failed", taskId);
      }
      return boundedErrorText(std::move(message));
    }
    case exec::TaskState::kRunning:
      // Task::terminate() removes a task only once it has left kRunning. A
      // queue removed from under a running task cannot be complete either.
      return fmt::format(
          "the output queue of task {} was removed while the task was running",
          taskId);
  }
  VELOX_UNREACHABLE();
}

} // namespace

/* static */
const std::shared_ptr<UcxOutputQueueManager>&
UcxOutputQueueManager::getInstanceRef() {
  // In C++11, the static local variable is guaranteed to only be initialized
  // once even in a multi-threaded context.
  static const std::shared_ptr<UcxOutputQueueManager> instance =
      std::make_shared<UcxOutputQueueManager>();
  return instance;
}

void UcxOutputQueueManager::initializeTask(
    std::shared_ptr<exec::Task> task,
    core::PartitionedOutputNode::Kind kind,
    int numDestinations,
    int numDrivers,
    const std::string& /*transportOptions*/) {
  const auto& taskId = task->taskId();
  std::vector<UcxDataAvailable> notifications;
  queues_.withLock([&](auto& queues) {
    auto it = queues.find(taskId);
    if (it == queues.end()) {
      queues[taskId] = std::make_shared<UcxOutputQueue>(
          std::move(task), numDestinations, numDrivers, kind);
    } else {
      if (!it->second->initialize(
              task, numDestinations, numDrivers, kind, notifications)) {
        VELOX_FAIL(
            "Registering a cudf output queue for pre-existing taskId {}",
            taskId);
      }
    }
  });
  // Clear any stale "removed" state so that getData() calls after this
  // initializeTask() create proper placeholder queues if needed.
  removedTasks_.withLock([&](auto& removed) { removed.erase(taskId); });
  // Clear any stale "cancelled" state in the intra-node registry so
  // that the cancelledTasks_ set doesn't grow unboundedly across queries.
  IntraNodeTransferRegistry::getInstance()->clearCancelledTask(taskId);
  if (kind == core::PartitionedOutputNode::Kind::kPartitioned &&
      !notifications.empty()) {
    VLOG(1) << "UCX reader requests outside partitioned destinations: task="
            << taskId << " rejected=" << notifications.size();
  }
  for (auto& notification : notifications) {
    notification.notify();
  }
}

bool UcxOutputQueueManager::updateOutputBuffers(
    const std::string& taskId,
    int numBuffers,
    bool noMoreBuffers) {
  if (auto queue = getQueueIfExists(taskId)) {
    queue->updateOutputBuffers(numBuffers, noMoreBuffers);
    return true;
  }
  return false;
}

void UcxOutputQueueManager::enqueue(
    std::string_view taskId,
    int destination,
    std::unique_ptr<cudf::packed_columns> txData,
    vector_size_t numRows) {
  getQueue(taskId)->enqueue(destination, std::move(txData), numRows);
}

bool UcxOutputQueueManager::checkBlocked(
    std::string_view taskId,
    ContinueFuture* future) {
  return getQueue(taskId)->checkBlocked(future);
}

void UcxOutputQueueManager::noMoreData(std::string_view taskId) {
  getQueue(taskId)->noMoreData();
}

bool UcxOutputQueueManager::isFinished(std::string_view taskId) {
  return getQueue(taskId)->isFinished();
}

void UcxOutputQueueManager::deleteResults(
    std::string_view taskId,
    int destination) {
  if (auto queue = getQueueIfExists(taskId)) {
    queue->deleteResults(destination);
  }
}

void UcxOutputQueueManager::getData(
    std::string_view taskId,
    int destination,
    UcxDataAvailableCallback notify) {
  std::shared_ptr<UcxOutputQueue> outputQueue;
  bool taskRemoved = false;
  std::string taskIdStr{taskId};
  queues_.withLock([&](auto& queues) {
    auto it = queues.find(taskIdStr);
    if (it == queues.end()) {
      // Late readers of removed tasks must receive EOS rather than wait on
      // a new placeholder.
      if (removedTasks_.withLock(
              [&](auto& removed) { return removed.count(taskIdStr) > 0; })) {
        VLOG(2) << "[QUEUE-MGR] task=" << taskId << " dest=" << destination
                << " getData ignored (task already removed)";
        taskRemoved = true;
        return;
      }
      // create the queue structures such that the notify callback can be
      // stored. It will be later initialized once the task is being created.
      VLOG(2)
          << "[QUEUE-MGR] task=" << taskId << " dest=" << destination
          << " creating placeholder queue (server arrived before task init)";
      outputQueue = std::make_shared<UcxOutputQueue>(nullptr, 0, 0);
      queues[taskIdStr] = outputQueue;
    } else {
      // queue exists.
      outputQueue = it->second;
    }
  });
  if (taskRemoved) {
    // Fire callback immediately with nullptr. The exchange server behind the
    // fetch asks producerFailure() whether the removed task ended in failure
    // and reports that, or else the end of the stream.
    notify(nullptr, /*numRows=*/0, {});
    return;
  }
  // outside of lock. Queue must exist.
  // get the data or install the notify callback.
  outputQueue->getData(destination, notify);
}

bool UcxOutputQueueManager::canUseIntraNode(std::string_view taskId) {
  auto queue = getQueueIfExists(taskId);
  return queue && queue->isInitialized() &&
      queue->kind() != core::PartitionedOutputNode::Kind::kBroadcast;
}

void UcxOutputQueueManager::notifyOnIntraNodeEligibility(
    std::string_view taskId,
    UcxIntraNodeEligibilityCallback callback) {
  VELOX_CHECK(callback, "Intra-node eligibility callback must be set");

  const std::string taskIdStr{taskId};
  std::shared_ptr<UcxOutputQueue> outputQueue;
  bool taskRemoved = false;
  queues_.withLock([&](auto& queues) {
    auto it = queues.find(taskIdStr);
    if (it != queues.end()) {
      outputQueue = it->second;
      return;
    }

    taskRemoved = removedTasks_.withLock(
        [&](auto& removed) { return removed.count(taskIdStr) > 0; });
    if (!taskRemoved) {
      // A local source can connect before the producer task is initialized.
      // Preserve the handshake until initializeTask() publishes the real kind.
      outputQueue = std::make_shared<UcxOutputQueue>(
          nullptr,
          /*numDestinations=*/0,
          /*numDrivers=*/0,
          core::PartitionedOutputNode::Kind::kPartitioned);
      queues[taskIdStr] = outputQueue;
    }
  });

  if (taskRemoved) {
    callback(false);
    return;
  }
  outputQueue->notifyOnIntraNodeEligibility(std::move(callback));
}

void UcxOutputQueueManager::failTask(
    std::string_view taskId,
    const std::exception_ptr& error) {
  auto queue = getQueueIfExists(taskId);
  auto task = queue ? queue->task() : nullptr;
  if (task) {
    task->setError(error);
    return;
  }
  LOG(ERROR) << "[QUEUE-MGR] no task to fail for output queue " << taskId;
}

void UcxOutputQueueManager::removeTask(const std::string& taskId) {
  std::string taskIdStr{taskId};
  // Decide what the task's consumers are told before any of them is told:
  // terminate() below completes the pending fetches, and the exchange servers
  // behind them look the outcome up through producerFailure(), so it has to
  // be on record by the time the queue leaves queues_. The task state is read
  // outside the queues_ lock because Task::state() takes the task's mutex,
  // which Task::maybeRemoveFromOutputBufferManager() and Task::taskStats()
  // hold while they read this manager's stats and utilization. Should the
  // queue under 'taskId' change between that read and the locked removal (an
  // id reused by a test), the decision is made again for the queue that is
  // actually removed.
  std::optional<std::string> failure;
  std::shared_ptr<UcxOutputQueue> queue;
  for (;;) {
    auto candidate = getQueueIfExists(taskIdStr);
    failure.reset();
    if (candidate != nullptr) {
      failure = producerFailureOf(taskIdStr, candidate->task());
    }
    bool changed = false;
    queue =
        queues_.withLock([&](auto& queues) -> std::shared_ptr<UcxOutputQueue> {
          auto it = queues.find(taskIdStr);
          const auto current = it == queues.end() ? nullptr : it->second;
          if (current != candidate) {
            changed = true;
            return nullptr;
          }
          if (it == queues.end()) {
            // Already removed. Patch 107: the "removed" record stays, so a
            // consumer that connects later still gets the end of the stream
            // or the failure instead of a placeholder queue nobody will ever
            // initialize; a second removeTask() (Task::terminate() and the
            // task abort path both remove) is a no-op. The record is dropped
            // by forgetRemovedTask() (tests that reuse task ids).
            return nullptr;
          }
          queues.erase(it);
          // Insert into removedTasks_ while still holding the queues_ lock
          // to prevent getData() from seeing a gap between erase and insert,
          // which would cause it to create a zombie placeholder queue.
          removedTasks_.withLock(
              [&](auto& removed) { removed[taskIdStr] = failure; });
          return current;
        });
    if (!changed) {
      break;
    }
  }
  VLOG(2) << "[QUEUE-MGR] removeTask=" << taskId
          << " queueExists=" << (queue != nullptr)
          << " producerFailed=" << failure.has_value();
  if (failure.has_value()) {
    LOG(WARNING) << "[QUEUE-MGR] consumers of task " << taskId
                 << " will fail: " << *failure;
  }
  if (queue != nullptr) {
    // Patch 111: one line per removed queue of a task that did not finish,
    // for the attribution of stuck exchange servers.
    if (failure.has_value()) {
      LOG(INFO) << "[QUEUE-MGR] removing the output queue of task " << taskId
                << " (" << (queue->isInitialized() ? "initialized" : "placeholder")
                << "): " << *failure;
    }
    queue->terminate(failure.has_value());
  }
  // Notify the intra-node registry so that any sources polling for this
  // task get an atEnd result, or the failure, instead of spinning forever.
  IntraNodeTransferRegistry::getInstance()->cancelTask(taskId, failure);
}

void UcxOutputQueueManager::forgetRemovedTask(std::string_view taskId) {
  std::string taskIdStr{taskId};
  removedTasks_.withLock([&](auto& removed) { removed.erase(taskIdStr); });
}

std::optional<std::string> UcxOutputQueueManager::producerFailure(
    std::string_view taskId) {
  std::string taskIdStr{taskId};
  return removedTasks_.withLock(
      [&](auto& removed) -> std::optional<std::string> {
        auto it = removed.find(taskIdStr);
        return it == removed.end() ? std::nullopt : it->second;
      });
}

UcxOutputQueueManager::ProducerState UcxOutputQueueManager::producerState(
    std::string_view taskId) {
  auto queue = getQueueIfExists(taskId);
  if (queue == nullptr) {
    return ProducerState::kGone;
  }
  if (queue->isTerminated()) {
    return ProducerState::kTerminated;
  }
  if (!queue->isInitialized()) {
    return ProducerState::kPlaceholder;
  }
  auto task = queue->task();
  if (task == nullptr || task->state() == exec::TaskState::kRunning) {
    return ProducerState::kRunning;
  }
  return ProducerState::kEnded;
}

std::string UcxOutputQueueManager::describeProducer(std::string_view taskId) {
  if (auto queue = getQueueIfExists(taskId)) {
    std::string taskState = "no-task";
    if (auto task = queue->task()) {
      switch (task->state()) {
        case exec::TaskState::kRunning:
          taskState = "running";
          break;
        case exec::TaskState::kFinished:
          taskState = "finished";
          break;
        case exec::TaskState::kCanceled:
          taskState = "cancelled";
          break;
        case exec::TaskState::kAborted:
          taskState = "aborted";
          break;
        case exec::TaskState::kFailed:
          taskState = "failed";
          break;
      }
    }
    return fmt::format(
        "queue={}{} task={}",
        queue->isInitialized() ? "initialized" : "placeholder",
        queue->isTerminated() ? ",terminated" : "",
        taskState);
  }
  return producerFailure(taskId).has_value() ? "queue=removed(failed)"
                                             : "queue=removed";
}

std::shared_ptr<UcxOutputQueue> UcxOutputQueueManager::getQueueIfExists(
    std::string_view taskId) {
  std::string taskIdStr{taskId};
  return queues_.withLock([&](auto& queues) {
    auto it = queues.find(taskIdStr);
    return it == queues.end() ? nullptr : it->second;
  });
}

std::shared_ptr<UcxOutputQueue> UcxOutputQueueManager::getQueue(
    std::string_view taskId) {
  std::string taskIdStr{taskId};
  return queues_.withLock([&](auto& queues) {
    auto it = queues.find(taskIdStr);
    VELOX_CHECK(
        it != queues.end(), "Output cudf queue for task not found: {}", taskId);
    return it->second;
  });
}

std::optional<exec::OutputBuffer::Stats> UcxOutputQueueManager::stats(
    const std::string& taskId) {
  auto queue = getQueueIfExists(taskId);
  if (queue != nullptr) {
    return queue->stats();
  }
  return std::nullopt;
}

bool UcxOutputQueueManager::updateNumDrivers(
    const std::string& taskId,
    uint32_t newNumDrivers) {
  if (auto queue = getQueueIfExists(taskId)) {
    queue->updateNumDrivers(newNumDrivers);
    return true;
  }
  return false;
}

std::optional<double> UcxOutputQueueManager::getUtilization(
    const std::string& taskId) {
  auto queue = getQueueIfExists(taskId);
  if (queue == nullptr) {
    return std::nullopt;
  }
  return queue->getUtilization();
}

std::optional<bool> UcxOutputQueueManager::isOverutilized(
    const std::string& taskId) {
  auto queue = getQueueIfExists(taskId);
  if (queue == nullptr) {
    return std::nullopt;
  }
  return queue->isOverutilized();
}

std::string UcxOutputQueueManager::toString(const std::string& taskId) {
  auto queue = getQueueIfExists(taskId);
  if (queue != nullptr) {
    return "UcxOutputQueue[" + taskId + "]";
  }
  return "UcxOutputQueue[" + taskId + " not found]";
}

} // namespace facebook::velox::ucx_exchange
