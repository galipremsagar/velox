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

#pragma once

#include "velox/experimental/cudf/exec/CudfOperator.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/vector/CudfVector.h"

#include "velox/exec/Operator.h"

#include <cstdint>
#include <optional>
#include <queue>

namespace facebook::velox::cudf_velox {

class CudfBatchConcat : public CudfOperatorBase {
 public:
  // Patch 99-batching: the byte target used when cudf.batch_size_min_bytes is
  // unset and the output has columns. Before, an unset key meant rows only,
  // and the worker's 10M-row target let a buffer of long strings grow to 5 to
  // 20 GB per driver, with as much again allocated by cudf::concatenate at
  // the flush. Patch 99: 512 MiB, the value the box measured, rather than the
  // 1 GiB the batching track's review had raised it to on an unmeasured
  // fast-path worry: pinned as cudf.batch_size_min_bytes=536870912 it made 19
  // of the 20 telemetry queries that failed with device out-of-memory finish,
  // and the second full pass over 800+ telemetry queries with that pin ran at
  // a median wall ratio of 1.026 against the previous 10M-row batches (no
  // fast-path regression). At the worker's 10M-row target the crossover is
  // about 54 B per row: narrower tables still flush by rows, 14 BIGINT
  // columns (112 B per row) flush by bytes at about 4.8M rows, and the
  // telemetry table's long strings (500 to 2000 B per row) at 0.25M to 1M
  // rows. It also keeps a single concatenated strings column far under the
  // 2 GiB offsets limit.
  static constexpr uint64_t kDefaultTargetBytes = 512ULL << 20;

  CudfBatchConcat(
      int32_t operatorId,
      exec::DriverCtx* driverCtx,
      std::shared_ptr<const core::PlanNode> planNode);

  /// Patch 125: the exchange-fed form, for a plan node that has no source to
  /// take the input type from (an ExchangeNode has none, a UNION ALL
  /// LocalPartitionNode has several). 'outputType' is the exchange's output
  /// type and 'planNodeId' the exchange's or local partition's node id, under
  /// which the operator reports its batch counts (operatorType() stays
  /// "CudfBatchConcat", so the coordinator shows a CudfBatchConcat row under
  /// that node id). With 'exchangeFed' the targets are
  /// cudf.exchange_batch_concat_rows (0 = cudf.batch_size_min_threshold) and
  /// cudf.exchange_batch_concat_bytes (0 = rows only) instead of the
  /// aggregation site's; needsInput(), the flush rules, the pressure
  /// pass-through and isFinished() are the same.
  CudfBatchConcat(
      int32_t operatorId,
      exec::DriverCtx* driverCtx,
      RowTypePtr outputType,
      const core::PlanNodeId& planNodeId,
      bool exchangeFed);

  /// Patch 125: the operator's description with an "(exchange)" suffix for
  /// the exchange-fed form, for the cudf.debug_enabled operator lists.
  std::string toString() const override;

  /// Patch 125: kOutput for the exchange-fed instance, which shares its plan
  /// node id with the exchange source in front of it and emits that node's
  /// output, so that toPlanStats() counts the node's input rows once (the
  /// CudfOrderBy behind a merge exchange reports kOutput the same way, see
  /// CudfOrderBy.h); the kept exchange still counts its own output, as it
  /// does today. kBoth for the aggregation and probe sites, as before.
  core::PlanNode::Boundary planNodeBoundary() const override {
    return exchangeFed_ ? core::PlanNode::Boundary::kOutput
                        : core::PlanNode::Boundary::kBoth;
  }

  bool needsInput() const override {
    // Patch 99-batching: no more input either while the device is low on
    // memory and the buffer holds inputs to hand on.
    return !noMoreInput_ && outputQueue_.empty() && !targetReached() &&
        !shouldFlushForMemory();
  }

  exec::BlockingReason isBlocked(ContinueFuture* /*future*/) override {
    return exec::BlockingReason::kNotBlocked;
  }

  bool isFinished() override;

 protected:
  void doAddInput(RowVectorPtr input) override;
  RowVectorPtr doGetOutput() override;
  void doClose() override;

 private:
  // Patch 125: the one constructor both public forms delegate to.
  CudfBatchConcat(
      int32_t operatorId,
      exec::DriverCtx* driverCtx,
      RowTypePtr outputType,
      const core::PlanNodeId& planNodeId,
      bool exchangeFed,
      std::optional<std::shared_ptr<const core::PlanNode>> planNode);

  // Returns true if 'numRows' rows occupying 'numBytes' estimated GPU bytes
  // meet the flush target. Patch 99-batching: either target flushes, the byte
  // target (when set) or the row target, whichever is reached first.
  bool meetsTarget(size_t numRows, uint64_t numBytes) const;

  bool targetReached() const {
    return meetsTarget(currentNumRows_, currentBytes_);
  }

  // Patch 99-batching: true while more input can come, the buffer holds
  // column-bearing inputs and less than flushFreeFraction_ of the device
  // memory is free. needsInput() is then false, and doGetOutput() hands the
  // buffered inputs on one at a time without concatenating them, whether or
  // not the target is reached, so nothing is allocated under pressure and the
  // buffer stops growing while the operators downstream drain. Zero-column
  // inputs hold no device memory and are not affected; a fraction of 0 turns
  // the pressure flush off.
  bool shouldFlushForMemory() const;

  // Returns the estimated GPU bytes of 'vector', or 0 when no byte target is
  // set (a zero-column output, or cudf.batch_size_min_bytes=0; see
  // targetBytes_).
  uint64_t estimateBytes(const CudfVector& vector) const;

  // Input vectors awaiting concatenation.
  std::vector<CudfVectorPtr> buffer_;

  // Concatenated vectors ready for downstream consumption.
  std::queue<CudfVectorPtr> outputQueue_;

  // Rows held in buffer_.
  size_t currentNumRows_{0};

  // Estimated GPU bytes held in buffer_. Tracked only when targetBytes_ is set.
  uint64_t currentBytes_{0};

  // Patch 125: true for the instance behind an exchange source (see the
  // explicit-type constructor); its targets come from the exchange keys.
  const bool exchangeFed_;

  // Byte target from batchSizeMinBytes, or kDefaultTargetBytes when that is
  // unset (Patch 99-batching). Unset for a zero-column output, which has no
  // GPU buffers to measure, and for batchSizeMinBytes = 0, which means rows
  // only as before the patch. Patch 125: exchangeBatchConcatBytes for the
  // exchange-fed instance, with the same two unset cases.
  const std::optional<uint64_t> targetBytes_;

  // Row target from batchSizeMinThreshold. Patch 99-batching: applies next to
  // the byte target rather than only without one. Patch 125:
  // exchangeBatchConcatRows for the exchange-fed instance when it is set.
  const size_t targetRows_;

  // Patch 99-batching: fraction of the device memory below which the buffer
  // yields (cudf.batch_flush_free_fraction, read at construction like the
  // targets); 0 turns the pressure flush off.
  const double flushFreeFraction_;
};

} // namespace facebook::velox::cudf_velox
