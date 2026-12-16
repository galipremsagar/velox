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

#include "velox/experimental/cudf/exec/CudfAggregation.h"
#include "velox/experimental/cudf/exec/CudfOperator.h"

#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <cstdint>
#include <memory>
#include <queue>
#include <vector>

namespace facebook::velox::cudf_velox {

// Patch 35: a pinned host block holding spilled DISTINCT buckets; returned to
// the process-wide block cache on destruction (CudfDistinct.cpp).
struct DistinctPinnedHostBlock {
  void* ptr{nullptr};
  size_t capacity{0};
  ~DistinctPinnedHostBlock();
};

class CudfDistinct : public CudfOperatorBase {
 public:
  CudfDistinct(
      int32_t operatorId,
      exec::DriverCtx* driverCtx,
      std::shared_ptr<const core::AggregationNode> const& aggregationNode);

  void initialize() override;

  bool needsInput() const override {
    return !noMoreInput_ && outputQueue_.empty();
  }

  exec::BlockingReason isBlocked(ContinueFuture* future) override;

  bool isFinished() override;

 protected:
  void doAddInput(RowVectorPtr input) override;

  RowVectorPtr doGetOutput() override;

  // The regular output; doGetOutput() appends the default rows of the global
  // grouping sets once it is drained (see GlobalGroupingSetDefaults.h and
  // CudfGroupby, which follows the same election as exec::HashAggregation).
  RowVectorPtr doGetRegularOutput();
  bool shouldEmitDefaultGlobalGroupingSetRows();
  bool electDefaultGlobalGroupingSetDriver();

  void doNoMoreInput() override;

  void doClose() override;

 private:
  CudfVectorPtr getDistinctKeys(
      cudf::table_view tableView,
      std::vector<column_index_t> const& groupByKeys,
      cuda::stream_ref stream);

  CudfVectorPtr releaseAndResetBufferedResult();

  // Records the flush statistics of a partial output of 'numOutputRows' rows
  // and restarts the input row count they are relative to.
  void recordPartialFlush(int64_t numOutputRows);

  void computePartialDistinctStreaming(CudfVectorPtr tbl);

  // Patch 55: deduplicates one slice of the input keys of a PARTIAL step, or
  // passes it through unchanged when the device cannot hold the hash set: a
  // partial step may emit duplicates, which the FINAL step removes. Returns
  // nullptr for an empty result.
  CudfVectorPtr distinctSliceOrPassThrough(
      cudf::table_view keysSlice,
      cuda::stream_ref stream);

  std::vector<column_index_t> groupingKeyInputChannels_;
  std::vector<column_index_t> groupingKeyOutputChannels_;

  std::shared_ptr<const core::AggregationNode> aggregationNode_;

  const bool isPartialOutput_;
  const int64_t maxPartialAggregationMemoryUsage_;
  int64_t numInputRows_ = 0;

  bool hasGlobalGroupingSets_{false};
  // Kept for the default rows: aggregationNode_ is released after initialize().
  std::shared_ptr<const core::AggregationNode> globalGroupingSetNode_;
  uint64_t totalInputRows_{0};
  bool emitDefaultGlobalGroupingSetRows_{false};
  ContinueFuture future_{ContinueFuture::makeEmpty()};

  bool finished_ = false;

  std::vector<CudfVectorPtr> inputs_;
  TypePtr inputType_;
  CudfVectorPtr bufferedResult_;

  // Patch 55: partial results ready to be returned ahead of bufferedResult_:
  // the buffered keys flushed before an oversized input, and that input's
  // per-slice results. No further input is accepted until it drains.
  std::queue<CudfVectorPtr> outputQueue_;

  // Patch 34: final step buffers the key columns of every batch
  // hash-partitioned into buckets; 'offsets' has numBuckets + 1 entries (row
  // ranges per bucket). Patch 35: a batch is either device-resident ('table')
  // or spilled to pinned host memory ('spilled', one packed buffer per bucket)
  // when the device is nearly full; spilled buckets are restored one at a time
  // in doGetOutput.
  struct SpilledBucket {
    std::vector<uint8_t> metadata; // cudf::packed_columns metadata
    std::shared_ptr<DistinctPinnedHostBlock>
        data; // packed gpu_data, on the host
    size_t bytes{0};
    cudf::size_type rows{0};
  };
  struct PartitionedBatch {
    std::unique_ptr<cudf::table> table;
    std::vector<cudf::size_type> offsets;
    std::vector<SpilledBucket> spilled;
  };
  std::vector<PartitionedBatch> partitionedInputs_;
  int32_t nextBucket_{0};

  // Patch 114: the input batches of a single or final step kept as they
  // arrived while the whole input is small (see
  // cudf.distinct_final_direct_max_bytes); they are deduplicated in one pass
  // once the input is complete. 'bucketed_' is set when the input outgrows
  // the direct path: the batches kept so far then go through the buckets in
  // arrival order, followed by every later batch.
  std::vector<CudfVectorPtr> directInputs_;
  int64_t directInputBytes_{0};
  int64_t directInputRows_{0};
  bool bucketed_{false};

  // Patch 34: hash-partitions the keys of 'input' into the buckets (with the
  // compaction of patch 61 and the spill of patch 35).
  void addBucketedInput(const CudfVectorPtr& cudfInput);

  // Patch 114: deduplicates the batches kept by the direct path; returns
  // nullptr when there are none.
  CudfVectorPtr getDirectOutput();
  bool spilling_{false};
  int64_t spilledBytes_{0};
  int64_t spilledBatches_{0};
  // Patch 61: pinned host bytes currently held in spilled buckets, capped by
  // cudf.distinct_spill_max_bytes.
  int64_t liveSpilledBytes_{0};
  // Patch 61: device bytes of the raw (not yet deduplicated) batches buffered
  // since the last compaction, and of the compacted keys the first batch
  // holds after one; compactBuckets() runs when the raw bytes reach
  // max(cudf.distinct_compaction_bytes, accumulatorBytes_), which amortises
  // its cost over the input.
  int64_t residentRawBytes_{0};
  int64_t accumulatorBytes_{0};
  int64_t compactions_{0};

  void spillBatch(PartitionedBatch& batch, cuda::stream_ref stream);
  void spillResidentBatchesWhileLow(cuda::stream_ref stream);
  void recordSpillStats();

  // Patch 61: the slices of 'bucket' across the buffered batches, restoring a
  // spilled bucket to the device into 'restored' for the caller's lifetime.
  void collectBucketSlices(
      int32_t bucket,
      cuda::stream_ref stream,
      std::vector<cudf::table_view>& slices,
      std::vector<std::unique_ptr<rmm::device_buffer>>& restored);

  // Patch 61: replaces the buffered batches by one batch of deduplicated keys
  // per bucket, so that the operator's memory follows the distinct result
  // rather than the input (a 122k x 20M-row join fed 13.6 billion rows into a
  // DISTINCT of 2,450 rows). Bucket by bucket, like the final step.
  void compactBuckets(cuda::stream_ref stream);
};

} // namespace facebook::velox::cudf_velox
