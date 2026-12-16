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
#include "velox/experimental/ucx-exchange/UcxExchange.h"
#include "velox/common/Casts.h"
#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/vector/CudfVector.h"
#include "velox/experimental/ucx-exchange/UcxPageValidation.h"

#include <cudf/concatenate.hpp>
#include <cudf/detail/utilities/stream_pool.hpp>

#include <fmt/format.h>

#include <limits>

using facebook::velox::exec::Operator;
using facebook::velox::exec::RemoteConnectorSplit;
// Required by VELOX_NVTX_OPERATOR_FUNC_RANGE macro in NvtxHelper.h which
// references extractClassAndFunction and VeloxDomain unqualified.
using namespace facebook::velox::cudf_velox; // NOLINT

namespace facebook::velox::ucx_exchange {

// --- Implementation of the UcxExchange operator.

UcxExchange::UcxExchange(
    int32_t operatorId,
    DriverCtx* driverCtx,
    const std::shared_ptr<const core::PlanNode>& planNode,
    std::shared_ptr<UcxExchangeClient> ucxExchangeClient,
    std::string_view operatorType)
    : SourceOperator(
          driverCtx,
          planNode->outputType(),
          operatorId,
          planNode->id(),
          operatorType),
      NvtxHelper(
          nvtx3::rgb{0, 191, 255},
          operatorId,
          fmt::format("[{}]", planNode->id())),
      preferredOutputBatchBytes_{
          driverCtx->queryConfig().preferredOutputBatchBytes()},
      outputBatchRows_{
          planNode->is<core::MergeExchangeNode>()
              ? 0
              : cudf_velox::CudfConfig::getInstance().exchangeOutputBatchRows},
      outputBatchBytes_{
          cudf_velox::CudfConfig::getInstance().exchangeOutputBatchBytes},
      processSplits_{driverCtx->driverId == 0},
      pipelineId_{driverCtx->pipelineId},
      driverId_{driverCtx->driverId},
      planNodeBoundary_{
          planNode->is<core::MergeExchangeNode>()
              ? core::PlanNode::Boundary::kInput
              : core::PlanNode::Boundary::kBoth},
      forwardsSplits_{planNode->is<core::MergeExchangeNode>()},
      stallTimeout_{
          cudf_velox::CudfConfig::getInstance().exchangeStallTimeoutS} {
  VELOX_CHECK_NOT_NULL(
      ucxExchangeClient,
      "UCX exchange client is null, plan node: {}",
      planNode->id());
  exchangeClient_ = std::move(ucxExchangeClient);
}

UcxExchange::~UcxExchange() {
  close();
}

void UcxExchange::getSplits(ContinueFuture* future) {
  VLOG(3) << "@" << taskId() << "#" << pipelineId_ << "/" << driverId_
          << " getSplits called for task: " << taskId();
  if (!processSplits_) {
    VLOG(3) << "@" << taskId() << "#" << pipelineId_ << "/" << driverId_
            << " getSplits: Not allowed to process splits for task: "
            << taskId();
    return;
  }
  if (noMoreSplits_) {
    VLOG(3) << "@" << taskId() << "#" << pipelineId_ << "/" << driverId_
            << " getSplits: No more splits for task: " << taskId();
    return;
  }
  // loop until we get an end marker.
  for (;;) {
    exec::Split split;
    auto reason = operatorCtx_->task()->getSplitOrFuture(
        operatorCtx_->driverCtx()->driverId,
        operatorCtx_->driverCtx()->splitGroupId,
        planNodeId(),
        /*maxPreloadSplits=*/0,
        /*preload=*/nullptr,
        split,
        *future);
    if (reason != BlockingReason::kNotBlocked) {
      return;
    }

    if (split.hasConnectorSplit()) {
      if (forwardsSplits_) {
        exchangeClient_->addRemoteTaskId(
            checkedPointerCast<RemoteConnectorSplit>(split.connectorSplit)
                ->taskId);
      }
      ++stats_.wlock()->numSplits;
      // check for more splits.
      continue;
    }

    // not blocked but also no connector split.
    // we've reached the end.
    if (forwardsSplits_) {
      exchangeClient_->noMoreRemoteTasks();
    }
    noMoreSplits_ = true;
    return;
  }
}

BlockingReason UcxExchange::isBlocked(ContinueFuture* future) {
  VELOX_NVTX_OPERATOR_FUNC_RANGE();
  if (currentData_ || atEnd_) {
    return BlockingReason::kNotBlocked;
  }

  // Get splits from the task if no splits are outstanding.
  if (!splitFuture_.valid()) {
    getSplits(&splitFuture_);
  }

  ContinueFuture dataFuture = ContinueFuture::makeEmpty();
  currentData_ = exchangeClient_->next(driverId_, &atEnd_, &dataFuture);
  if (currentData_ || atEnd_) {
    // got some data or reached the end.
    lastProgress_ = std::chrono::steady_clock::now();
    if (atEnd_ && !noMoreSplits_) {
      // The task stores 'no more splits' before it tells the client, so the
      // remaining splits are in the store. When the task terminates, the client
      // can report the end first; the splits are then not reported finished.
      splitFuture_ = ContinueFuture::makeEmpty();
      getSplits(&splitFuture_);
    }
    if (atEnd_ && noMoreSplits_) {
      operatorCtx_->task()->splitsFinished(
          planNodeId(), *operatorCtx_->driverCtx());
    }
    recordExchangeClientStats();
    return BlockingReason::kNotBlocked;
  }

  if (splitFuture_.valid()) {
    // Combine the futures and block until data becomes available or more splits
    // arrive.
    std::vector<ContinueFuture> futures;
    futures.push_back(std::move(splitFuture_));
    futures.push_back(std::move(dataFuture));
    *future = folly::collectAny(futures).unit();
    return BlockingReason::kWaitForSplit;
  }

  // Block until data becomes available or, with a stall timeout, until the
  // time without a page runs out: the driver then comes back here, finds no
  // page again and fails the task with the state of every source, naming the
  // producer that never answered, instead of waiting for it for ever.
  if (stallTimeout_.count() > 0) {
    const auto waited = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::steady_clock::now() - lastProgress_);
    if (waited >= stallTimeout_) {
      VELOX_FAIL(
          "UCX exchange {} of task {} received no page for {} s "
          "(cudf.exchange_stall_timeout_s = {}); sources:\n{}",
          planNodeId(),
          operatorCtx_->task()->taskId(),
          waited.count(),
          stallTimeout_.count(),
          exchangeClient_->describeSources());
    }
    // The timeout must complete the future with a value: the driver fails the
    // task on a future realized with an error, before this operator can say
    // why.
    *future = std::move(dataFuture)
                  .within(stallTimeout_ - waited + std::chrono::seconds(1))
                  .deferError(
                      folly::tag_t<folly::FutureTimeout>{},
                      [](const folly::FutureTimeout&) { return folly::unit; });
    return BlockingReason::kWaitForProducer;
  }
  *future = std::move(dataFuture);
  return BlockingReason::kWaitForProducer;
}

bool UcxExchange::isFinished() {
  return atEnd_ && !currentData_;
}

RowVectorPtr UcxExchange::getOutputFromPackedTable() {
  if (!currentData_) {
    return nullptr;
  }

  // Patch 122: the pages already received join this one, up to the batch
  // targets. nextIfQueued() registers no wait, so a page that has not
  // arrived is never waited for, and the end of the stream is left to
  // isBlocked(), which reports the splits finished.
  std::vector<PackedTableWithStreamPtr> pages;
  pages.push_back(std::move(currentData_));
  int64_t totalRows = pages.back()->numRows;
  int64_t gpuDataSize = static_cast<int64_t>(pages.back()->gpuDataSize());
  while (outputBatchRows_ > 0 && totalRows > 0 &&
         totalRows < outputBatchRows_ &&
         (outputBatchBytes_ <= 0 || gpuDataSize < outputBatchBytes_)) {
    bool atEnd = false;
    auto page = exchangeClient_->nextIfQueued(driverId_, &atEnd);
    if (!page) {
      break;
    }
    if (page->numRows == 0) {
      // Dropped like a zero-row first page; it still has to agree with its
      // table.
      const auto& emptyView = page->packedTable->table;
      VELOX_CHECK(
          emptyView.num_columns() == 0 || emptyView.num_rows() == 0,
          "Row count from the exchange disagrees with the received table: {} vs. {}",
          page->numRows,
          emptyView.num_rows());
      continue;
    }
    const auto pageBytes = static_cast<int64_t>(page->gpuDataSize());
    if (totalRows + page->numRows > outputBatchRows_ ||
        (outputBatchBytes_ > 0 && gpuDataSize + pageBytes > outputBatchBytes_)) {
      // Over the targets: the page heads the next batch. isBlocked() reports
      // kNotBlocked while currentData_ is set, so nothing waits and the order
      // of the pages is kept. A page that alone exceeds a target goes out as
      // a batch of its own, uncopied.
      currentData_ = std::move(page);
      break;
    }
    totalRows += page->numRows;
    gpuDataSize += pageBytes;
    pages.push_back(std::move(page));
  }
  VELOX_CHECK_LE(
      totalRows,
      std::numeric_limits<vector_size_t>::max(),
      "An exchange batch of {} rows is more than a vector holds",
      totalRows);

  const auto& validation =
      cudf_velox::CudfConfig::getInstance().exchangePageValidation;
  for (const auto& page : pages) {
    // The producer's count, not table.num_rows(): a packed table with no
    // columns reports zero rows however many it holds, which is what an
    // exchange fragment with an empty output layout sends.
    const auto& tableView = page->packedTable->table;
    VELOX_CHECK(
        tableView.num_columns() == 0 || tableView.num_rows() == page->numRows,
        "Row count from the exchange disagrees with the received table: {} vs. {}",
        page->numRows,
        tableView.num_rows());
    // Patch 88b: a page whose columns or string offsets are out of range
    // fails the query here, with its identity, instead of faulting the worker
    // in the gather or copy kernel that would follow the garbage.
    if (validation) {
      validatePackedPage(
          tableView,
          page->packedTable->data.gpu_data->data(),
          page->gpuDataSize(),
          page->stream,
          fmt::format(
              "exchange page of {} rows, {} columns, {} bytes for {}",
              page->numRows,
              tableView.num_columns(),
              page->gpuDataSize(),
              planNodeId()));
    }
  }

  if (totalRows == 0) {
    // An empty page carries no rows to hand on, and Operator::getOutput() must
    // never return an empty vector. Drop it and let the next isBlocked() fetch
    // the following page or reach the end of the stream. Producers do not
    // enqueue empty pages, so this is a defence rather than a live path.
    pages.clear();
    return nullptr;
  }

  std::shared_ptr<cudf_velox::CudfVector> result;
  // Use the stream that was allocated in UcxExchangeSource::onMetadata and
  // the packed_table constructor of CudfVector to avoid copying the data.
  const auto stream = pages.front()->stream;
  if (pages.size() == 1) {
    result = std::make_shared<cudf_velox::CudfVector>(
        pool(),
        outputType_,
        static_cast<vector_size_t>(totalRows),
        std::move(pages.front()->packedTable),
        stream);
  } else {
    // Several pages: one table on the first page's stream, ordered behind the
    // work of the other pages' streams.
    std::vector<cudf::table_view> views;
    std::vector<cuda::stream_ref> otherStreams;
    views.reserve(pages.size());
    for (const auto& page : pages) {
      views.push_back(page->packedTable->table);
      if (page->stream.get() != stream.get()) {
        otherStreams.push_back(page->stream);
      }
    }
    if (!otherStreams.empty()) {
      cudf::detail::join_streams(otherStreams, stream);
    }
    if (views.front().num_columns() == 0) {
      // Row counts only: the first page's column-less table carries the sum.
      result = std::make_shared<cudf_velox::CudfVector>(
          pool(),
          outputType_,
          static_cast<vector_size_t>(totalRows),
          std::move(pages.front()->packedTable),
          stream);
    } else {
      // The pages' buffers are read by the concatenate on 'stream': bind
      // their frees to 'stream' first (host-only; 'stream' already waits on
      // every other page's stream), so that they follow the concatenate
      // whether it returns or throws, when 'pages' goes.
      for (auto& page : pages) {
        page->packedTable->data.gpu_data->set_stream(stream);
      }
      auto merged =
          cudf::concatenate(views, stream, cudf_velox::get_output_mr());
      result = std::make_shared<cudf_velox::CudfVector>(
          pool(),
          outputType_,
          static_cast<vector_size_t>(totalRows),
          std::move(merged),
          stream);
    }
  }
  const auto numPages = pages.size();
  pages.clear();

  recordInputStats(static_cast<uint64_t>(gpuDataSize), result);
  if (outputBatchRows_ > 0) {
    stats_.wlock()->addRuntimeStat(
        "cudfExchangePagesPerBatch",
        RuntimeCounter(static_cast<int64_t>(numPages)));
  }
  return result;
}

RowVectorPtr UcxExchange::getOutput() {
  VELOX_NVTX_OPERATOR_FUNC_RANGE();
  return getOutputFromPackedTable();
}

void UcxExchange::recordInputStats(
    uint64_t rawInputBytes,
    const RowVectorPtr& result) {
  auto lockedStats = stats_.wlock();
  lockedStats->rawInputBytes += rawInputBytes;
  lockedStats->rawInputPositions += result->size();
  lockedStats->addInputVector(result->estimateFlatSize(), result->size());
}

void UcxExchange::close() {
  if (closed_) {
    return;
  }
  closed_ = true;
  SourceOperator::close();
  currentData_.reset();
  if (exchangeClient_) {
    recordExchangeClientStats();
  }
  // The client is shared by all consumers of this pipeline and owned by the
  // Task, which closes it on termination. Only drop this operator's reference.
  exchangeClient_ = nullptr;
}

void UcxExchange::recordExchangeClientStats() {
  if (!processSplits_) {
    return;
  }

  auto lockedStats = stats_.wlock();
  const auto exchangeClientStats = exchangeClient_->stats();
  for (const auto& [name, value] : exchangeClientStats) {
    lockedStats->runtimeStats.erase(name);
    lockedStats->runtimeStats.insert({name, value});
  }

  const auto iter = exchangeClientStats.find(Operator::kBackgroundCpuTimeNanos);
  if (iter != exchangeClientStats.end()) {
    const CpuWallTiming backgroundTiming{
        static_cast<uint64_t>(iter->second.count),
        0,
        static_cast<uint64_t>(iter->second.sum)};
    lockedStats->backgroundTiming.clear();
    lockedStats->backgroundTiming.add(backgroundTiming);
  }
}

} // namespace facebook::velox::ucx_exchange
