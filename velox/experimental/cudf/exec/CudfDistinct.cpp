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
#include "velox/experimental/cudf/exec/CudfDistinct.h"
#include "velox/experimental/cudf/exec/GlobalGroupingSetDefaults.h"

#include <folly/ScopeGuard.h>
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/Utilities.h"

#include "velox/common/testutil/TestValue.h"
#include "velox/exec/Aggregate.h"
#include "velox/exec/HashAggregation.h"

#include <cudf/concatenate.hpp>
#include <cudf/contiguous_split.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/utilities/stream_pool.hpp>
#include <cudf/partitioning.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <mutex>
#include <numeric>
#include <span>
#include <unordered_map>

namespace facebook::velox::cudf_velox {

namespace {
// Patch 34: number of hash buckets the final DISTINCT is processed in.
constexpr int32_t kDistinctFinalBuckets = 16;

// Patch 114: the direct path of a small final DISTINCT also stops at this
// many rows, whatever the bytes say, so that one concatenation never comes
// near the cudf::size_type limit.
constexpr int64_t kDistinctDirectMaxRows = 16'000'000;

// Patch 35: spill the buffered buckets to pinned host memory while less than
// this fraction of the device memory is available.
constexpr double kSpillFreeFraction = 0.40;

// Patch 76: a DISTINCT whose buffered keys take less than this acts on low
// device memory neither by spilling nor by compacting: moving a few MB to the
// host and back frees nothing worth having and cost the final DISTINCT of
// G00165 (310k rows, 1.25 MB spilled in 33 batches) tens of seconds while the
// scans of the same query held the device.
constexpr int64_t kMinResidentBytesForLowMemoryAction = int64_t{64} << 20;

// Patch 55: a partial step deduplicates an input in slices when its streaming
// working set would take more than this fraction of the available device
// memory.
constexpr double kPartialDistinctMemoryFraction = 0.5;

// Patch 55: device bytes cudf::distinct needs per input row besides the input
// itself: a cuco::static_set of two cudf::size_type slots per row (0.5 load)
// plus its result indices.
constexpr int64_t kDistinctWorkingBytesPerRow = 16;

// Patch 35: process-wide cache of pinned host blocks (power-of-two sizes >= 1
// MiB) so that cudaHostAlloc is paid once per block, not once per spill.
class PinnedBlockCache {
 public:
  static PinnedBlockCache& instance() {
    static PinnedBlockCache cache;
    return cache;
  }

  std::shared_ptr<DistinctPinnedHostBlock> acquire(size_t bytes) {
    const size_t capacity = roundUp(bytes);
    void* ptr = nullptr;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto it = free_.find(capacity);
      if (it != free_.end() && !it->second.empty()) {
        ptr = it->second.back();
        it->second.pop_back();
        cachedBytes_ -= capacity;
      }
    }
    if (ptr == nullptr) {
      const auto status = cudaHostAlloc(&ptr, capacity, cudaHostAllocPortable);
      VELOX_CHECK(
          status == cudaSuccess,
          "pinned host allocation of {} bytes for the DISTINCT spill failed: {}",
          capacity,
          cudaGetErrorString(status));
    }
    auto block = std::make_shared<DistinctPinnedHostBlock>();
    block->ptr = ptr;
    block->capacity = capacity;
    return block;
  }

  void release(void* ptr, size_t capacity) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (cachedBytes_ + capacity <= kMaxCachedBytes) {
        free_[capacity].push_back(ptr);
        cachedBytes_ += capacity;
        return;
      }
    }
    cudaFreeHost(ptr);
  }

 private:
  static constexpr size_t kMinBlockBytes = size_t{1} << 20;
  static constexpr size_t kMaxCachedBytes = size_t{32} << 30;

  static size_t roundUp(size_t bytes) {
    size_t capacity = kMinBlockBytes;
    while (capacity < bytes) {
      capacity <<= 1;
    }
    return capacity;
  }

  std::mutex mutex_;
  std::unordered_map<size_t, std::vector<void*>> free_;
  size_t cachedBytes_{0};
};
} // namespace

DistinctPinnedHostBlock::~DistinctPinnedHostBlock() {
  if (ptr != nullptr) {
    PinnedBlockCache::instance().release(ptr, capacity);
  }
}

void CudfDistinct::spillBatch(
    PartitionedBatch& batch,
    cuda::stream_ref stream) {
  VELOX_CHECK_NOT_NULL(batch.table);
  const auto numBuckets = static_cast<int32_t>(batch.offsets.size()) - 1;
  // Split points are the bucket boundaries without the first (0) and the last
  // (num_rows) offset; equal consecutive points produce empty buckets.
  std::vector<cudf::size_type> splits(
      batch.offsets.begin() + 1, batch.offsets.end() - 1);
  auto packs = cudf::contiguous_split(
      batch.table->view(), splits, stream, get_output_mr());
  VELOX_CHECK_EQ(static_cast<int32_t>(packs.size()), numBuckets);
  batch.spilled.resize(numBuckets);
  auto& cache = PinnedBlockCache::instance();
  for (int32_t b = 0; b < numBuckets; ++b) {
    auto& dst = batch.spilled[b];
    dst.rows = batch.offsets[b + 1] - batch.offsets[b];
    auto& packed = packs[b].data;
    if (packed.metadata != nullptr) {
      dst.metadata = *packed.metadata;
    }
    dst.bytes = packed.gpu_data != nullptr ? packed.gpu_data->size() : 0;
    if (dst.bytes > 0) {
      // Patch 61: a spill past the cap fails the query instead of the host.
      const int64_t cap = CudfConfig::getInstance().distinctSpillMaxBytes;
      if (liveSpilledBytes_ + static_cast<int64_t>(dst.bytes) > cap) {
        VELOX_USER_FAIL(
            "DISTINCT would hold {} bytes of spilled keys in pinned host "
            "memory, over {} = {}: the input of the DISTINCT is too large for "
            "the GPU and the host",
            liveSpilledBytes_ + static_cast<int64_t>(dst.bytes),
            CudfConfig::kCudfDistinctSpillMaxBytes,
            cap);
      }
      dst.data = cache.acquire(dst.bytes);
      const auto status = cudaMemcpyAsync(
          dst.data->ptr,
          packed.gpu_data->data(),
          dst.bytes,
          cudaMemcpyDeviceToHost,
          stream.get());
      VELOX_CHECK(
          status == cudaSuccess,
          "DISTINCT spill copy to host failed: {}",
          cudaGetErrorString(status));
      spilledBytes_ += static_cast<int64_t>(dst.bytes);
      liveSpilledBytes_ += static_cast<int64_t>(dst.bytes);
    }
  }
  // The host copies are complete once the stream is drained; the packed
  // device buffers and the device-resident table can go.
  stream.sync();
  packs.clear();
  batch.table.reset();
  ++spilledBatches_;
}

void CudfDistinct::spillResidentBatchesWhileLow(cuda::stream_ref stream) {
  for (auto& batch : partitionedInputs_) {
    if (batch.table == nullptr) {
      // Patch 77: spilled already; the memory check is for resident ones.
      continue;
    }
    if (residentRawBytes_ + accumulatorBytes_ <
            kMinResidentBytesForLowMemoryAction ||
        !deviceMemoryLow(kSpillFreeFraction)) {
      return;
    }
    spillBatch(batch, stream);
  }
}

void CudfDistinct::collectBucketSlices(
    int32_t bucket,
    cuda::stream_ref stream,
    std::vector<cudf::table_view>& slices,
    std::vector<std::unique_ptr<rmm::device_buffer>>& restored) {
  for (auto& batch : partitionedInputs_) {
    if (batch.table != nullptr) {
      const auto begin = batch.offsets[bucket];
      const auto end = batch.offsets[bucket + 1];
      if (end > begin) {
        slices.push_back(
            cudf::slice(batch.table->view(), {begin, end}, stream)[0]);
      }
      continue;
    }
    auto& spilled = batch.spilled[bucket];
    if (spilled.rows == 0) {
      continue;
    }
    uint8_t const* gpuData = nullptr;
    if (spilled.bytes > 0) {
      auto buffer = std::make_unique<rmm::device_buffer>(
          spilled.bytes, stream, get_output_mr());
      const auto status = cudaMemcpyAsync(
          buffer->data(),
          spilled.data->ptr,
          spilled.bytes,
          cudaMemcpyHostToDevice,
          stream.get());
      VELOX_CHECK(
          status == cudaSuccess,
          "DISTINCT spill restore copy failed: {}",
          cudaGetErrorString(status));
      gpuData = static_cast<uint8_t const*>(buffer->data());
      restored.push_back(std::move(buffer));
    }
    slices.push_back(
        cudf::unpack(std::span<uint8_t const>{spilled.metadata}, gpuData));
  }
}

void CudfDistinct::compactBuckets(cuda::stream_ref stream) {
  std::vector<std::unique_ptr<cudf::table>> buckets(kDistinctFinalBuckets);
  std::vector<cudf::size_type> offsets{0};
  for (int32_t bucket = 0; bucket < kDistinctFinalBuckets; ++bucket) {
    std::vector<cudf::table_view> slices;
    std::vector<std::unique_ptr<rmm::device_buffer>> restored;
    // Patch 94: as in doGetRegularOutput(), drain 'stream' before 'restored'
    // goes when the restore, the concatenate or the dedup throws.
    auto drainOnError = folly::makeGuard([&]() noexcept {
      (void)cudaStreamSynchronize(stream.get());
    });
    collectBucketSlices(bucket, stream, slices, restored);
    cudf::size_type rows = 0;
    if (!slices.empty()) {
      std::unique_ptr<cudf::table> concatenated;
      cudf::table_view bucketView = slices[0];
      if (slices.size() > 1) {
        concatenated = concatenateBounded(slices, stream, get_output_mr());
        bucketView = concatenated->view();
      }
      std::vector<cudf::size_type> keys(bucketView.num_columns());
      std::iota(keys.begin(), keys.end(), 0);
      buckets[bucket] = cudf::distinct(
          bucketView,
          keys,
          cudf::duplicate_keep_option::KEEP_FIRST,
          cudf::null_equality::EQUAL,
          cudf::nan_equality::ALL_EQUAL,
          stream,
          get_output_mr());
      rows = buckets[bucket]->num_rows();
      // The restored and concatenated copies can go once the dedup is done.
      stream.sync();
    }
    drainOnError.dismiss();
    offsets.push_back(offsets.back() + rows);
  }

  // One batch holds the compacted buckets in bucket order; the raw batches,
  // their device tables and their pinned host copies are released.
  std::vector<cudf::table_view> views;
  for (auto& bucket : buckets) {
    if (bucket != nullptr && bucket->num_rows() > 0) {
      views.push_back(bucket->view());
    }
  }
  PartitionedBatch compacted;
  if (views.size() == 1) {
    for (auto& bucket : buckets) {
      if (bucket != nullptr && bucket->num_rows() > 0) {
        compacted.table = std::move(bucket);
      }
    }
  } else if (!views.empty()) {
    compacted.table = cudf::concatenate(views, stream, get_output_mr());
    stream.sync();
  }
  buckets.clear();
  partitionedInputs_.clear();
  liveSpilledBytes_ = 0;
  spilling_ = false;
  residentRawBytes_ = 0;
  accumulatorBytes_ = 0;
  ++compactions_;
  if (compacted.table == nullptr) {
    return;
  }
  compacted.offsets = std::move(offsets);
  accumulatorBytes_ = estimateRowBytes(compacted.table->view(), stream) *
      compacted.table->num_rows();
  partitionedInputs_.push_back(std::move(compacted));
}

void CudfDistinct::recordSpillStats() {
  if (compactions_ > 0) {
    auto lockedStats = stats_.wlock();
    lockedStats->addRuntimeStat(
        "cudfDistinctCompactions", RuntimeCounter(compactions_));
    compactions_ = 0;
  }
  if (spilledBatches_ == 0) {
    return;
  }
  auto lockedStats = stats_.wlock();
  lockedStats->addRuntimeStat(
      "cudfDistinctSpilledBytes",
      RuntimeCounter(spilledBytes_, RuntimeCounter::Unit::kBytes));
  lockedStats->addRuntimeStat(
      "cudfDistinctSpilledBatches", RuntimeCounter(spilledBatches_));
  spilledBatches_ = 0;
  spilledBytes_ = 0;
}

CudfDistinct::CudfDistinct(
    int32_t operatorId,
    exec::DriverCtx* driverCtx,
    std::shared_ptr<core::AggregationNode const> const& aggregationNode)
    : CudfOperatorBase(
          operatorId,
          driverCtx,
          aggregationNode->outputType(),
          aggregationNode->id(),
          std::string{"CudfDistinct"} +
              std::string{
                  core::AggregationNode::toName(aggregationNode->step())},
          nvtx3::rgb{34, 139, 34}, // Forest Green
          NvtxMethodFlag::kAddInput | NvtxMethodFlag::kGetOutput,
          std::nullopt,
          aggregationNode),
      aggregationNode_(aggregationNode),
      isPartialOutput_(
          exec::isPartialOutput(aggregationNode->step()) &&
          !hasFinalAggs(aggregationNode->aggregates())),
      maxPartialAggregationMemoryUsage_(
          driverCtx->queryConfig().maxPartialAggregationMemoryUsage()) {}

void CudfDistinct::initialize() {
  Operator::initialize();
  hasGlobalGroupingSets_ = hasDefaultGlobalGroupingSetOutput(*aggregationNode_);
  if (hasGlobalGroupingSets_) {
    globalGroupingSetNode_ = aggregationNode_;
  }

  inputType_ = aggregationNode_->sources()[0]->outputType();
  setupGroupingKeyChannelProjections(
      *aggregationNode_, groupingKeyInputChannels_, groupingKeyOutputChannels_);

  aggregationNode_.reset();
}

CudfVectorPtr CudfDistinct::distinctSliceOrPassThrough(
    cudf::table_view keysSlice,
    cuda::stream_ref stream) {
  std::vector<column_index_t> identity(keysSlice.num_columns());
  std::iota(identity.begin(), identity.end(), 0);
  try {
    return getDistinctKeys(keysSlice, identity, stream);
  } catch (const rmm::out_of_memory&) {
    // Pass the slice through below.
  } catch (const cudf::cuda_error& e) {
    // CUB temporary storage is allocated with the CUDA runtime directly.
    if (e.error_code() != cudaErrorMemoryAllocation) {
      throw;
    }
  }
  // A failed allocation leaves its error for the next runtime call to report.
  (void)cudaGetLastError();
  LOG(WARNING) << "CudfDistinct: partial DISTINCT of " << keysSlice.num_rows()
               << " rows ran out of device memory; passing the rows through "
                  "to the final step";
  auto keys = std::make_unique<cudf::table>(keysSlice, stream, get_output_mr());
  return std::make_shared<cudf_velox::CudfVector>(
      pool(), outputType_, keysSlice.num_rows(), std::move(keys), stream);
}

void CudfDistinct::computePartialDistinctStreaming(CudfVectorPtr tbl) {
  // For every input, we'll concat with existing distinct results and then do a
  // distinct on the concatenated results.

  auto inputTableStream = tbl->stream();

  // Patch 55: the streaming step copies the buffered keys and the input into
  // their concatenation and builds a hash set over every row of it. An input
  // of more rows than a batch may hold, or whose working set would take too
  // much of the available device memory (a join output batch of a billion
  // rows, say), is deduplicated slice by slice instead, after the buffered
  // keys have been flushed to the output.
  const int64_t numRows = tbl->size();
  const int64_t inputBytes = static_cast<int64_t>(tbl->estimateFlatSize());
  const int64_t bufferedBytes = bufferedResult_ == nullptr
      ? 0
      : static_cast<int64_t>(bufferedResult_->estimateFlatSize());
  const int64_t rowBudget = static_cast<int64_t>(maxBatchRows());
  // Unknown (0) when the device cannot be queried: only the row budget holds.
  const auto availableBytes = availableDeviceMemoryBytes();
  const int64_t memoryBudget = availableBytes == 0
      ? std::numeric_limits<int64_t>::max()
      : static_cast<int64_t>(
            static_cast<double>(availableBytes) *
            kPartialDistinctMemoryFraction);
  const int64_t workingBytes = 2 * (inputBytes + bufferedBytes) +
      kDistinctWorkingBytesPerRow * numRows;
  if (numRows > rowBudget || workingBytes > memoryBudget) {
    if (bufferedResult_ != nullptr) {
      outputQueue_.push(releaseAndResetBufferedResult());
    }
    const int64_t bytesPerRow =
        std::max<int64_t>(1, inputBytes / std::max<int64_t>(numRows, 1));
    int64_t sliceRows = rowBudget;
    if (memoryBudget != std::numeric_limits<int64_t>::max()) {
      const int64_t sliceRowBytes =
          2 * bytesPerRow + kDistinctWorkingBytesPerRow;
      sliceRows = std::min(
          sliceRows, std::max<int64_t>(1, memoryBudget / sliceRowBytes));
    }
    auto inputKeys = tbl->getTableView().select(
        groupingKeyInputChannels_.begin(), groupingKeyInputChannels_.end());
    int64_t numOutputRows = 0;
    for (int64_t begin = 0; begin < numRows; begin += sliceRows) {
      const auto end = std::min(numRows, begin + sliceRows);
      auto keysSlice = cudf::slice(
          inputKeys,
          {static_cast<cudf::size_type>(begin),
           static_cast<cudf::size_type>(end)},
          inputTableStream)[0];
      auto result = distinctSliceOrPassThrough(keysSlice, inputTableStream);
      if (result != nullptr) {
        numOutputRows += result->size();
        outputQueue_.push(std::move(result));
      }
    }
    recordPartialFlush(numOutputRows);
    return;
  }

  if (bufferedResult_) {
    // Concatenate the input table with the existing distinct results.
    std::vector<cudf::table_view> tablesToConcat;
    tablesToConcat.push_back(bufferedResult_->getTableView());
    tablesToConcat.push_back(tbl->getTableView().select(
        groupingKeyInputChannels_.begin(), groupingKeyInputChannels_.end()));

    auto partialOutputStream = bufferedResult_->stream();
    // We need to join the input table stream on the partial output stream to
    // make sure the input table is available when we do the concat.
    cudf::detail::join_streams(
        std::vector<cuda::stream_ref>{inputTableStream}, partialOutputStream);

    auto concatenatedTable =
        cudf::concatenate(tablesToConcat, partialOutputStream, get_output_mr());
    cudf::detail::join_streams(
        std::vector<cuda::stream_ref>{partialOutputStream}, inputTableStream);

    // Do a distinct on the concatenated results.
    // Keep concatenatedTable alive while we use its view.
    auto distinctOutput = getDistinctKeys(
        concatenatedTable->view(),
        groupingKeyOutputChannels_,
        partialOutputStream);
    bufferedResult_ = distinctOutput;
  } else {
    // First time processing, just store the result of the input batch's
    // distinct. Use getTableView() to avoid expensive materialization for
    // packed_table. tbl stays alive during this function call.
    bufferedResult_ = getDistinctKeys(
        tbl->getTableView(), groupingKeyInputChannels_, inputTableStream);
  }
}

void CudfDistinct::doAddInput(RowVectorPtr input) {
  totalInputRows_ += input->size();
  if (input->size() == 0) {
    return;
  }
  numInputRows_ += input->size();

  auto cudfInput = std::dynamic_pointer_cast<cudf_velox::CudfVector>(input);
  VELOX_CHECK_NOT_NULL(cudfInput);

  if (isPartialOutput_) {
    computePartialDistinctStreaming(cudfInput);
    return;
  }

  // Patch 114: a small input is kept as it arrives, with no device work per
  // batch, and deduplicated in one pass once it is complete. The direct
  // buffer stays within the compaction budget, below which the bucketed path
  // would not have deduplicated anything either.
  if (!bucketed_) {
    const auto& config = CudfConfig::getInstance();
    const int64_t directMaxBytes = std::min(
        config.distinctFinalDirectMaxBytes, config.distinctCompactionBytes);
    const auto inputBytes =
        static_cast<int64_t>(cudfInput->estimateFlatSize());
    if (directMaxBytes > 0 &&
        directInputBytes_ + inputBytes <= directMaxBytes &&
        directInputRows_ + cudfInput->size() <= kDistinctDirectMaxRows) {
      directInputBytes_ += inputBytes;
      directInputRows_ += cudfInput->size();
      directInputs_.push_back(std::move(cudfInput));
      return;
    }
    // The input outgrew the direct path: bucket what was kept, in arrival
    // order, and every batch from here on.
    bucketed_ = true;
    auto kept = std::move(directInputs_);
    directInputs_.clear();
    directInputBytes_ = 0;
    directInputRows_ = 0;
    for (auto& batch : kept) {
      addBucketedInput(batch);
      batch.reset();
    }
  }
  addBucketedInput(cudfInput);
}

void CudfDistinct::addBucketedInput(const CudfVectorPtr& cudfInput) {
  // Patch 34: keep only the key columns, hash-partitioned into buckets, so the
  // final step can deduplicate one bucket at a time (peak ~ input + 2 *
  // input / buckets instead of ~3 * input for "concatenate everything, then
  // distinct"). Rows of equal keys share a bucket, so the result is the same.
  auto stream = cudfInput->stream();
  auto keys = cudfInput->getTableView().select(
      groupingKeyInputChannels_.begin(), groupingKeyInputChannels_.end());
  std::vector<cudf::size_type> hashColumns(keys.num_columns());
  std::iota(hashColumns.begin(), hashColumns.end(), 0);
  auto [partitioned, offsets] = cudf::hash_partition(
      keys,
      hashColumns,
      kDistinctFinalBuckets,
      cudf::hash_id::HASH_MURMUR3,
      cudf::DEFAULT_HASH_SEED,
      stream,
      get_output_mr());
  // cuDF 26.12 returns num_partitions + 1 offsets (the last one is the row
  // count); older versions returned num_partitions and need it appended.
  if (offsets.size() == static_cast<size_t>(kDistinctFinalBuckets)) {
    offsets.push_back(keys.num_rows());
  }
  VELOX_CHECK_EQ(
      offsets.size(), static_cast<size_t>(kDistinctFinalBuckets) + 1);
  // The partitioned copy is complete once the stream is drained; the input
  // batch may be released by the caller afterwards.
  stream.sync();
  partitionedInputs_.push_back(
      {std::move(partitioned), std::move(offsets), {}});

  // Patch 61: deduplicate what is buffered once the raw keys outweigh the
  // compaction budget or the keys deduplicated so far, and before spilling
  // when the device runs low: a duplicate-heavy input (a join fan-out feeding
  // a DISTINCT) then costs the distinct result, not the input.
  {
    const auto& raw = *partitionedInputs_.back().table;
    residentRawBytes_ +=
        estimateRowBytes(raw.view(), stream) * raw.num_rows();
    const int64_t budget = std::max(
        CudfConfig::getInstance().distinctCompactionBytes, accumulatorBytes_);
    // Patch 76: only a DISTINCT holding a worthwhile amount acts on low memory.
    const bool worthActingOnLowMemory = residentRawBytes_ + accumulatorBytes_ >=
        kMinResidentBytesForLowMemoryAction;
    if (partitionedInputs_.size() > 1 &&
        (residentRawBytes_ >= budget ||
         (worthActingOnLowMemory && deviceMemoryLow(kSpillFreeFraction)))) {
      compactBuckets(stream);
    }
  }

  // Patch 35: keep the buffered buckets off the device while it is nearly
  // full. Once spilling has started, every further batch is spilled too (the
  // pressure only grows until the input is complete), and older resident
  // batches are spilled while the device stays low. Patch 76: not below the
  // minimum resident size.
  if (spilling_ ||
      (residentRawBytes_ + accumulatorBytes_ >=
           kMinResidentBytesForLowMemoryAction &&
       deviceMemoryLow(kSpillFreeFraction))) {
    spilling_ = true;
    spillBatch(partitionedInputs_.back(), stream);
    spillResidentBatchesWhileLow(stream);
  }
}

CudfVectorPtr CudfDistinct::getDistinctKeys(
    cudf::table_view tableView,
    std::vector<column_index_t> const& groupByKeys,
    cuda::stream_ref stream) {
  auto result = cudf::distinct(
      tableView.select(groupByKeys.begin(), groupByKeys.end()),
      {groupingKeyOutputChannels_.begin(), groupingKeyOutputChannels_.end()},
      cudf::duplicate_keep_option::KEEP_FIRST,
      cudf::null_equality::EQUAL,
      cudf::nan_equality::ALL_EQUAL,
      stream,
      get_output_mr());

  auto numRows = result->num_rows();

  // velox expects nullptr instead of a table with 0 rows
  if (numRows == 0) {
    return nullptr;
  }

  return std::make_shared<cudf_velox::CudfVector>(
      pool(), outputType_, numRows, std::move(result), stream);
}

void CudfDistinct::recordPartialFlush(int64_t numOutputRows) {
  const double aggregationPct = numOutputRows == 0 || numInputRows_ == 0
      ? 0
      : (numOutputRows * 1.0) / numInputRows_ * 100;
  {
    auto lockedStats = stats_.wlock();
    lockedStats->addRuntimeStat(
        std::string(exec::HashAggregation::kFlushRowCount),
        RuntimeCounter(numOutputRows));
    lockedStats->addRuntimeStat(
        std::string(exec::HashAggregation::kFlushTimes), RuntimeCounter(1));
    lockedStats->addRuntimeStat(
        std::string(exec::HashAggregation::kPartialAggregationPct),
        RuntimeCounter(aggregationPct));
  }
  numInputRows_ = 0;
}

CudfVectorPtr CudfDistinct::releaseAndResetBufferedResult() {
  recordPartialFlush(bufferedResult_->size());
  // We're moving bufferedResult_ to the caller because we want it to be null
  // after this call.
  return std::move(bufferedResult_);
}

RowVectorPtr CudfDistinct::doGetOutput() {
  auto output = doGetRegularOutput();
  if (output == nullptr && finished_ && emitDefaultGlobalGroupingSetRows_) {
    emitDefaultGlobalGroupingSetRows_ = false;
    auto stream = cudfGlobalStreamPool().get_stream();
    // Patch 94: a pool stream of this operator's own, which close() must wait
    // for like the batch streams (the output notes it only once it is made).
    noteStream(stream);
    return makeDefaultGlobalGroupingSetOutput(
        *globalGroupingSetNode_, outputType_, pool(), stream, get_output_mr());
  }
  return output;
}

bool CudfDistinct::shouldEmitDefaultGlobalGroupingSetRows() {
  if (!hasGlobalGroupingSets_) {
    return false;
  }
  if (operatorCtx_->numPeers() == 0) {
    return totalInputRows_ == 0;
  }
  return electDefaultGlobalGroupingSetDriver();
}

bool CudfDistinct::electDefaultGlobalGroupingSetDriver() {
  std::vector<ContinuePromise> promises;
  std::vector<std::shared_ptr<exec::Operator>> peerOperators;
  if (!operatorCtx_->allPeersArrived(&future_, promises, peerOperators)) {
    VELOX_CHECK(future_.valid());
    return false;
  }
  SCOPE_EXIT {
    peerOperators.clear();
    for (auto& promise : promises) {
      promise.setValue();
    }
  };
  uint64_t totalInputRows = totalInputRows_;
  for (const auto& peer : peerOperators) {
    auto* distinct = peer->as<CudfDistinct>();
    VELOX_CHECK_NOT_NULL(distinct);
    totalInputRows += distinct->totalInputRows_;
  }
  return totalInputRows == 0;
}

exec::BlockingReason CudfDistinct::isBlocked(ContinueFuture* future) {
  if (future_.valid()) {
    *future = std::move(future_);
    return exec::BlockingReason::kWaitForAggregationPeers;
  }
  return exec::BlockingReason::kNotBlocked;
}

RowVectorPtr CudfDistinct::doGetRegularOutput() {
  if (isPartialOutput_) {
    if (!outputQueue_.empty()) {
      auto output = std::move(outputQueue_.front());
      outputQueue_.pop();
      return output;
    }
    if (bufferedResult_ &&
        bufferedResult_->estimateFlatSize() >
            maxPartialAggregationMemoryUsage_) {
      return releaseAndResetBufferedResult();
    }
    if (not noMoreInput_) {
      // Don't produce output if the partial output hasn't reached memory limit
      // and there's more batches to come.
      return nullptr;
    }
    if (!bufferedResult_ && finished_) {
      return nullptr;
    }
    return releaseAndResetBufferedResult();
  }

  if (finished_) {
    return nullptr;
  }

  if (!noMoreInput_) {
    // Final aggregation has to wait for all batches to arrive so we cannot
    // return any results here.
    return nullptr;
  }

  // Patch 114: a small input was kept as it arrived; one pass deduplicates it.
  if (!bucketed_) {
    auto result = getDirectOutput();
    finished_ = true;
    recordSpillStats();
    return result;
  }

  // Patch 34: deduplicate the buckets one at a time; each non-empty bucket
  // becomes one output batch.
  auto stream = cudfGlobalStreamPool().get_stream();
  // Patch 94: a pool stream of this operator's own: the restore copies and
  // the kernels below run on it, so close() must wait for it like it does for
  // the batch streams (an output carries it only when a bucket yields one).
  noteStream(stream);
  while (nextBucket_ < kDistinctFinalBuckets) {
    const int32_t bucket = nextBucket_++;
    std::vector<cudf::table_view> slices;
    // Patch 35: spilled buckets are brought back to the device only for the
    // duration of their deduplication.
    std::vector<std::unique_ptr<rmm::device_buffer>> restored;
    // Patch 94: when the restore, the concatenate or the dedup throws, the
    // restored device copies (now, on unwind) and the pinned host blocks they
    // were copied from (at close) would be released while the copies and
    // kernels queued on 'stream' still run: drain it first. Declared after
    // 'restored' so that it runs before 'restored' is destroyed; the normal
    // path waits itself and dismisses it.
    auto drainOnError = folly::makeGuard([&]() noexcept {
      (void)cudaStreamSynchronize(stream.get());
    });
    collectBucketSlices(bucket, stream, slices, restored);
    if (slices.empty()) {
      drainOnError.dismiss();
      continue;
    }
    std::unique_ptr<cudf::table> concatenated;
    cudf::table_view bucketView = slices[0];
    if (slices.size() > 1) {
      concatenated = concatenateBounded(slices, stream, get_output_mr());
      bucketView = concatenated->view();
    }
    // The bucket holds exactly the grouping keys in input-channel order.
    std::vector<column_index_t> identity(bucketView.num_columns());
    std::iota(identity.begin(), identity.end(), 0);
    common::testutil::TestValue::adjust(
        "facebook::velox::cudf_velox::CudfDistinct::doGetRegularOutput::beforeDistinct",
        &stream);
    auto result = getDistinctKeys(bucketView, identity, stream);
    stream.sync();
    drainOnError.dismiss();
    concatenated.reset();
    restored.clear();
    // Patch 35: the host copies of this bucket are no longer needed.
    for (auto& batch : partitionedInputs_) {
      if (batch.table == nullptr && !batch.spilled.empty()) {
        liveSpilledBytes_ -= static_cast<int64_t>(batch.spilled[bucket].bytes);
        batch.spilled[bucket].bytes = 0;
        batch.spilled[bucket].data.reset();
        batch.spilled[bucket].metadata.clear();
        batch.spilled[bucket].rows = 0;
      }
    }
    if (nextBucket_ >= kDistinctFinalBuckets) {
      partitionedInputs_.clear();
      finished_ = true;
      recordSpillStats();
    }
    if (result != nullptr) {
      return result;
    }
  }
  partitionedInputs_.clear();
  finished_ = true;
  recordSpillStats();
  return nullptr;
}

CudfVectorPtr CudfDistinct::getDirectOutput() {
  if (directInputs_.empty()) {
    return nullptr;
  }
  auto stream = cudfGlobalStreamPool().get_stream();
  // A pool stream of this operator's own, like the bucketed path's (patch
  // 94): close() must wait for it, and a failure below drains it before the
  // kept batches it reads are released on unwind or at close.
  noteStream(stream);
  auto drainOnError = folly::makeGuard(
      [&]() noexcept { (void)cudaStreamSynchronize(stream.get()); });

  // The kept batches were produced on their own streams; 'stream' reads them
  // only after those are done.
  std::vector<cuda::stream_ref> inputStreams;
  std::vector<cudf::table_view> keyViews;
  keyViews.reserve(directInputs_.size());
  for (const auto& batch : directInputs_) {
    const auto batchStream = batch->stream();
    if (!(batchStream == stream) &&
        std::find(inputStreams.begin(), inputStreams.end(), batchStream) ==
            inputStreams.end()) {
      inputStreams.push_back(batchStream);
    }
    keyViews.push_back(batch->getTableView().select(
        groupingKeyInputChannels_.begin(), groupingKeyInputChannels_.end()));
  }
  if (!inputStreams.empty()) {
    cudf::detail::join_streams(inputStreams, stream);
  }

  std::unique_ptr<cudf::table> concatenated;
  cudf::table_view keys = keyViews[0];
  if (keyViews.size() > 1) {
    concatenated = concatenateBounded(keyViews, stream, get_output_mr());
    keys = concatenated->view();
  }
  // 'keys' holds exactly the grouping keys in input-channel order.
  std::vector<column_index_t> identity(keys.num_columns());
  std::iota(identity.begin(), identity.end(), 0);
  common::testutil::TestValue::adjust(
      "facebook::velox::cudf_velox::CudfDistinct::doGetRegularOutput::beforeDistinct",
      &stream);
  auto result = getDistinctKeys(keys, identity, stream);
  // The result is complete, and the kept batches free to go, once the stream
  // is drained.
  stream.sync();
  drainOnError.dismiss();
  concatenated.reset();
  {
    auto lockedStats = stats_.wlock();
    lockedStats->addRuntimeStat(
        "cudfDistinctDirectBatches",
        RuntimeCounter(static_cast<int64_t>(directInputs_.size())));
  }
  directInputs_.clear();
  directInputBytes_ = 0;
  directInputRows_ = 0;
  return result;
}

void CudfDistinct::doNoMoreInput() {
  Operator::noMoreInput();
  if (hasGlobalGroupingSets_) {
    emitDefaultGlobalGroupingSetRows_ =
        shouldEmitDefaultGlobalGroupingSetRows();
  }
  if (isPartialOutput_ && inputs_.empty()) {
    finished_ = true;
  }
}

void CudfDistinct::doClose() {
  // Patch 94: lets a test check the stream order before the buckets go.
  common::testutil::TestValue::adjust(
      "facebook::velox::cudf_velox::CudfDistinct::doClose", this);
  inputs_.clear();
  directInputs_.clear();
  partitionedInputs_.clear();
  outputQueue_ = {};
  bufferedResult_.reset();
  Operator::close();
}

bool CudfDistinct::isFinished() {
  return finished_ && outputQueue_.empty() &&
      !emitDefaultGlobalGroupingSetRows_;
}

} // namespace facebook::velox::cudf_velox
