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
#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/CudfBatchConcat.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/Utilities.h"

#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <utility>

namespace facebook::velox::cudf_velox {
namespace {

RowTypePtr getConcatOutputType(
    const std::shared_ptr<const core::PlanNode>& planNode) {
  const auto numSources = planNode->sources().size();
  if (planNode->is<core::AbstractJoinNode>()) {
    VELOX_CHECK_EQ(
        numSources,
        2,
        "CudfBatchConcat expects a join plan node to have exactly 2 sources");
  } else {
    VELOX_CHECK_EQ(
        numSources, 1, "CudfBatchConcat expects a single-source plan node");
  }
  return planNode->sources()[0]->outputType();
}

// Returns the byte target, or nullopt when the output has no columns or the
// byte target is turned off. Zero-column vectors own no GPU buffers to
// measure. Patch 99-batching: an unset cudf.batch_size_min_bytes no longer
// means rows only, the operator's default applies, so the device bytes of
// every column-bearing buffer are measured and bounded; 0 is the explicit
// "rows only" of the Patch 98 behaviour, as 0 turns the UCX output's byte cap
// off, so the two can be compared without a rebuild.
std::optional<uint64_t> getTargetBytes(const RowTypePtr& outputType) {
  if (outputType->size() == 0) {
    return std::nullopt;
  }
  const auto targetBytes = CudfConfig::getInstance().batchSizeMinBytes;
  if (!targetBytes.has_value()) {
    return CudfBatchConcat::kDefaultTargetBytes;
  }
  if (targetBytes.value() == 0) {
    return std::nullopt;
  }
  return targetBytes;
}

size_t getTargetRows() {
  const auto targetRows = CudfConfig::getInstance().batchSizeMinThreshold;
  VELOX_CHECK_GT(
      targetRows, 0, "cuDF BatchConcat minimum row target must be positive");
  return targetRows;
}

// Patch 125: the byte target of the exchange-fed instance,
// cudf.exchange_batch_concat_bytes; nullopt for a zero-column output (no
// device buffers to measure) and for 0 (rows only), as getTargetBytes() for
// the aggregation site. Checked here as well as at parse time because tests
// set the config directly.
std::optional<uint64_t> getExchangeTargetBytes(const RowTypePtr& outputType) {
  if (outputType->size() == 0) {
    return std::nullopt;
  }
  const auto targetBytes = CudfConfig::getInstance().exchangeBatchConcatBytes;
  VELOX_CHECK_GE(
      targetBytes,
      0,
      "cuDF exchange BatchConcat byte target must not be negative");
  if (targetBytes == 0) {
    return std::nullopt;
  }
  return static_cast<uint64_t>(targetBytes);
}

// Patch 125: the row target of the exchange-fed instance,
// cudf.exchange_batch_concat_rows, or cudf.batch_size_min_threshold when it
// is 0 (the default: on the cluster that is the 10M-row pin, so the batch is
// the driver's whole stream unless the bytes or memory pressure flush first).
size_t getExchangeTargetRows() {
  const auto targetRows = CudfConfig::getInstance().exchangeBatchConcatRows;
  VELOX_CHECK_GE(
      targetRows,
      0,
      "cuDF exchange BatchConcat row target must not be negative");
  if (targetRows == 0) {
    return getTargetRows();
  }
  return static_cast<size_t>(targetRows);
}

// Patch 99-batching: the free-memory fraction below which the buffer yields.
// Checked here as well as at parse time because tests set the config directly.
double getFlushFreeFraction() {
  const auto fraction = CudfConfig::getInstance().batchFlushFreeFraction;
  VELOX_CHECK(
      fraction >= 0 && fraction <= 1,
      "cuDF BatchConcat flush free fraction must be in [0, 1]");
  return fraction;
}

// Patch 125: whether the exchange-fed pass-through may log now: at most one
// line per 5 s per process, as GpuResources' own "device memory low" line.
// The window is shared by every exchange-fed instance, since under sustained
// pressure every driver of every exchange-fed site would otherwise log once
// per query (32 drivers x sites, stage-wide). The runtime stat
// cudfBatchConcatPressureFlushes stays the per-operator signal.
bool shouldLogPressureFlush() {
  static std::atomic<int64_t> lastLogNs{0};
  const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::steady_clock::now().time_since_epoch())
                          .count();
  auto last = lastLogNs.load(std::memory_order_relaxed);
  return now - last > 5'000'000'000 &&
      lastLogNs.compare_exchange_strong(last, now);
}

} // namespace

CudfBatchConcat::CudfBatchConcat(
    int32_t operatorId,
    exec::DriverCtx* driverCtx,
    std::shared_ptr<const core::PlanNode> planNode)
    : CudfBatchConcat(
          operatorId,
          driverCtx,
          getConcatOutputType(planNode),
          planNode->id(),
          /*exchangeFed=*/false,
          planNode) {}

CudfBatchConcat::CudfBatchConcat(
    int32_t operatorId,
    exec::DriverCtx* driverCtx,
    RowTypePtr outputType,
    const core::PlanNodeId& planNodeId,
    bool exchangeFed)
    : CudfBatchConcat(
          operatorId,
          driverCtx,
          std::move(outputType),
          planNodeId,
          exchangeFed,
          std::nullopt) {}

CudfBatchConcat::CudfBatchConcat(
    int32_t operatorId,
    exec::DriverCtx* driverCtx,
    RowTypePtr outputType,
    const core::PlanNodeId& planNodeId,
    bool exchangeFed,
    std::optional<std::shared_ptr<const core::PlanNode>> planNode)
    : CudfOperatorBase(
          operatorId,
          driverCtx,
          outputType,
          planNodeId,
          "CudfBatchConcat",
          nvtx3::rgb{211, 211, 211}, /* LightGrey */
          NvtxMethodFlag::kAll,
          std::nullopt,
          std::move(planNode)),
      exchangeFed_(exchangeFed),
      targetBytes_(
          exchangeFed ? getExchangeTargetBytes(outputType_)
                      : getTargetBytes(outputType_)),
      targetRows_(exchangeFed ? getExchangeTargetRows() : getTargetRows()),
      flushFreeFraction_(getFlushFreeFraction()) {}

std::string CudfBatchConcat::toString() const {
  return exchangeFed_ ? Operator::toString() + " (exchange)"
                      : Operator::toString();
}

bool CudfBatchConcat::meetsTarget(size_t numRows, uint64_t numBytes) const {
  // Patch 99-batching: either target flushes. Before, a byte target made the
  // rows irrelevant and no byte target (the worker config) made the bytes
  // irrelevant. Patch 99: with the worker's 10M-row target the crossover is
  // about 54 B per row at the 512 MiB default: narrower rows flush by rows,
  // 14 BIGINT columns (112 B per row) by bytes at about 4.8M rows, and the
  // telemetry table's long strings (500 to 2000 B per row) at 0.25M to 1M
  // rows.
  if (targetBytes_.has_value() && numBytes >= targetBytes_.value()) {
    return true;
  }
  return numRows >= targetRows_;
}

bool CudfBatchConcat::shouldFlushForMemory() const {
  // The cheap checks first: deviceMemoryLow() reads a process-wide snapshot
  // under a mutex, and the driver asks needsInput() on every pass. Not after
  // noMoreInput(): the final drain concatenates what is left, which is bounded
  // by the target plus one input, and the zero-column path needs the batching
  // helper either way.
  return !noMoreInput_ && !buffer_.empty() && outputType_->size() > 0 &&
      flushFreeFraction_ > 0 && deviceMemoryLow(flushFreeFraction_);
}

uint64_t CudfBatchConcat::estimateBytes(const CudfVector& vector) const {
  // Patch 99-batching: measured for every column-bearing output with a byte
  // target, which every one has unless cudf.batch_size_min_bytes is 0; 0 for
  // zero-column vectors.
  return targetBytes_.has_value() ? vector.estimateFlatSize() : 0;
}

void CudfBatchConcat::doAddInput(RowVectorPtr input) {
  auto cudfVector = std::dynamic_pointer_cast<CudfVector>(input);
  VELOX_CHECK_NOT_NULL(cudfVector, "CudfBatchConcat expects CudfVector input");

  if (cudfVector->size() == 0) {
    return;
  }

  currentNumRows_ += cudfVector->size();
  currentBytes_ += estimateBytes(*cudfVector);
  buffer_.push_back(std::move(cudfVector));
}

RowVectorPtr CudfBatchConcat::doGetOutput() {
  // Drain the queue if there is any output to be flushed
  if (!outputQueue_.empty()) {
    auto output = std::move(outputQueue_.front());
    outputQueue_.pop();
    return output;
  }

  // Patch 99-batching: the device is low on memory and more input can come.
  // Hand the buffered inputs on one at a time, unchanged, whether or not the
  // target is reached: the normal flush below would allocate the buffered
  // bytes once more for the concatenated output, which is the allocation that
  // failed on the box ("failed to allocate 4972009215 bytes" after 20 s of
  // retries), and with the target reached the buffer holds the target plus
  // the whole input that crossed it, a 5 GB whole-file scan chunk included.
  // Every cuDF operator takes a batch of any size, and the single-input
  // pass-through below is the precedent. The counters drop by what leaves, so
  // the next flush needs a full target again once memory recovers.
  if (shouldFlushForMemory()) {
    // Patch 125: the pass-through leaves outputBatches equal to inputBatches,
    // which a verdict could read as "nothing was batched"; the counter in the
    // runtime stats and, for the exchange-fed instance, a line in the worker
    // log (at most one per 5 s per process, like GpuResources' own "device
    // memory low" line) tell the two apart.
    {
      auto lockedStats = stats().wlock();
      lockedStats->addRuntimeStat(
          "cudfBatchConcatPressureFlushes", RuntimeCounter(1));
    }
    if (exchangeFed_ && shouldLogPressureFlush()) {
      LOG(INFO) << "CudfBatchConcat [" << planNodeId()
                << "] behind an exchange: device memory low, handing "
                << buffer_.size() << " buffered inputs (" << currentNumRows_
                << " rows) on unconcatenated";
    }
    auto output = std::move(buffer_.front());
    buffer_.erase(buffer_.begin());
    currentNumRows_ -=
        std::min(currentNumRows_, static_cast<size_t>(output->size()));
    currentBytes_ -= std::min(currentBytes_, estimateBytes(*output));
    return output;
  }

  // Merge tables once the target is reached.
  if (!buffer_.empty() && (targetReached() || noMoreInput_)) {
    // Concatenating a single column-bearing input only materializes a copy of
    // the same table. Pass it through unchanged. Zero-column inputs still need
    // the batching helper below to preserve their row count and enforce the
    // maximum batch-size threshold.
    if (buffer_.size() == 1 && outputType_->size() > 0) {
      auto output = std::move(buffer_.front());
      buffer_.clear();
      currentNumRows_ = 0;
      currentBytes_ = 0;
      return output;
    }

    // Use stream from existing buffer vectors
    const auto outputStream = buffer_[0]->stream();
    auto outputVectors = getConcatenatedCudfVectorsBatched(
        pool(),
        std::exchange(buffer_, {}),
        outputType_,
        outputStream,
        get_output_mr());

    currentNumRows_ = 0;
    currentBytes_ = 0;
    VELOX_CHECK_GT(outputVectors.size(), 0);

    for (auto it = outputVectors.begin(); it + 1 != outputVectors.end(); ++it) {
      outputQueue_.push(std::move(*it));
    }

    // Keep the below-target tail of a split buffered while more input can
    // arrive. A lone output is emitted even if it now measures below the
    // target: concatenation merges null masks and string offsets, so byte
    // estimates shrink, and re-buffering would concatenate the rows twice.
    auto& last = outputVectors.back();
    const auto lastRows = static_cast<size_t>(last->size());
    const auto lastBytes = estimateBytes(*last);
    if (!noMoreInput_ && outputVectors.size() > 1 &&
        !meetsTarget(lastRows, lastBytes)) {
      currentNumRows_ = lastRows;
      currentBytes_ = lastBytes;
      buffer_.push_back(std::move(last));
    } else {
      outputQueue_.push(std::move(last));
    }

    // Return the first batch from the new queue
    if (!outputQueue_.empty()) {
      auto output = std::move(outputQueue_.front());
      outputQueue_.pop();
      return output;
    }
  }

  return nullptr;
}

void CudfBatchConcat::doClose() {
  buffer_.clear();
  while (!outputQueue_.empty()) {
    outputQueue_.pop();
  }
  currentNumRows_ = 0;
  currentBytes_ = 0;
  Operator::close();
}

bool CudfBatchConcat::isFinished() {
  return noMoreInput_ && buffer_.empty() && outputQueue_.empty();
}

} // namespace facebook::velox::cudf_velox
