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

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/connectors/hive/CudfTableScanSupport.h"
#include "velox/experimental/cudf/exec/CudfConversion.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/NvtxHelper.h"
#include "velox/experimental/cudf/exec/Utilities.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/vector/CudfVector.h"

#include "velox/buffer/Buffer.h"
#include "velox/common/base/BitUtil.h"
#include "velox/common/testutil/TestValue.h"
#include "velox/connectors/ConnectorRegistry.h"
#include "velox/core/QueryConfig.h"
#include "velox/exec/Driver.h"
#include "velox/exec/HashAggregation.h"
#include "velox/exec/HashBuild.h"
#include "velox/exec/Limit.h"
#include "velox/exec/Operator.h"
#include "velox/exec/OrderBy.h"
#include "velox/exec/Task.h"
#include "velox/exec/TopN.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/DecodedVector.h"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <rmm/device_buffer.hpp>

#include <chrono>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <utility>

namespace facebook::velox::cudf_velox {

// Concatenate multiple RowVectors into a single RowVector.
// Copied from AggregationFuzzer.cpp. Declared in CudfConversion.h (patch 80).
RowVectorPtr mergeRowVectors(
    const std::vector<RowVectorPtr>& results,
    velox::memory::MemoryPool* pool) {
  VELOX_NVTX_FUNC_RANGE();
  if (results.size() == 1) {
    return results[0];
  }
  vector_size_t totalCount = 0;
  for (const auto& result : results) {
    totalCount += result->size();
  }
  auto copy =
      BaseVector::create<RowVector>(results[0]->type(), totalCount, pool);
  auto copyCount = 0;
  for (const auto& result : results) {
    copy->copy(result.get(), copyCount, 0, result->size());
    copyCount += result->size();
  }
  return copy;
}

cudf::size_type preferredGpuBatchSizeRows(
    const facebook::velox::core::QueryConfig& queryConfig) {
  constexpr cudf::size_type kDefaultGpuBatchSizeRows = 100000;
  // Patch 143: the worker's cudf.host_to_gpu_batch_rows replaces the built-in
  // default; the query config still has the last word.
  const auto configuredRows = CudfConfig::getInstance().hostToGpuBatchRows;
  const auto batchSize = queryConfig.get<int32_t>(
      CudfFromVelox::kGpuBatchSizeRows,
      configuredRows > 0 ? configuredRows : kDefaultGpuBatchSizeRows);
  VELOX_CHECK_GT(batchSize, 0, "velox.cudf.gpu_batch_size_rows must be > 0");
  VELOX_CHECK_LE(
      batchSize,
      std::numeric_limits<vector_size_t>::max(),
      "velox.cudf.gpu_batch_size_rows must be <= max(vector_size_t)");
  return batchSize;
}

std::optional<ScanHostBatches> resolveScanHostBatches(
    const exec::DriverCtx& driverCtx,
    const core::PlanNodePtr& planNode) {
  const auto* scanNode =
      dynamic_cast<const core::TableScanNode*>(planNode.get());
  if (scanNode == nullptr) {
    return std::nullopt;
  }
  // The connector and the session properties the TableScan operator creates
  // its data source with.
  const auto& queryCtx = driverCtx.task->queryCtx();
  const auto& connectorId = scanNode->tableHandle()->connectorId();
  const auto scanConnector =
      velox::connector::ConnectorRegistry::tryGet(*queryCtx, connectorId);
  const auto* scanSupport =
      dynamic_cast<const connector::hive::CudfTableScanSupport*>(
          scanConnector.get());
  if (scanSupport == nullptr) {
    return std::nullopt;
  }
  const auto timestampType = scanSupport->hostBatchTimestampType(
      queryCtx->connectorSessionProperties(connectorId));
  if (!timestampType.has_value()) {
    return std::nullopt;
  }
  return ScanHostBatches{
      .scanNodeId = scanNode->id(),
      .timestampType = timestampType.value(),
  };
}

ScanRowsUse resolveScanRowsUse(
    const exec::DriverCtx& driverCtx,
    const std::vector<exec::Operator*>& operators,
    size_t scanIndex) {
  const auto* plan = driverCtx.task->planFragment().planNode.get();
  for (size_t i = scanIndex + 1; i < operators.size(); ++i) {
    const auto* op = operators[i];
    if (op->is<exec::Limit>()) {
      return ScanRowsUse::kLimited;
    }
    if (op->is<exec::HashBuild>() || op->is<exec::OrderBy>() ||
        op->is<exec::TopN>()) {
      return ScanRowsUse::kCollected;
    }
    if (op->is<exec::HashAggregation>() && plan != nullptr) {
      // An aggregation without aggregates (DISTINCT) gives each new group on
      // when it arrives, to a Limit for one; an aggregation over pre-grouped
      // keys is another operator.
      const auto* node = core::PlanNode::findNodeById(plan, op->planNodeId());
      const auto* aggregation =
          node == nullptr ? nullptr : node->as<core::AggregationNode>();
      if (aggregation != nullptr && !aggregation->aggregates().empty()) {
        return ScanRowsUse::kCollected;
      }
    }
  }
  return ScanRowsUse::kStreamed;
}

namespace {

// Patch 151: the registrations of ScanHostBatchConsumers. Never destroyed: a
// registration is released by an operator, which may outlive the statics of
// this file.
struct ScanHostBatchRegistry {
  struct Entry {
    ScanHostBatchConsumers::Consumer consumer;
    // The handles of the registration not released yet, one per driver.
    int32_t numHandles{0};
  };

  static ScanHostBatchRegistry& instance() {
    static auto* const registry = new ScanHostBatchRegistry();
    return *registry;
  }

  std::mutex mutex;
  // By task id and plan node id of the table scan.
  std::map<std::pair<std::string, core::PlanNodeId>, Entry> entries;
};

// Patch 151: one driver's share of a registration, given up when destroyed.
class ScanHostBatchRegistration {
 public:
  ScanHostBatchRegistration(
      const std::string& taskId,
      const core::PlanNodeId& scanNodeId,
      const ScanHostBatchConsumers::Consumer& consumer)
      : key_(taskId, scanNodeId) {
    auto& registry = ScanHostBatchRegistry::instance();
    std::lock_guard<std::mutex> lock(registry.mutex);
    auto& entry = registry.entries[key_];
    if (entry.numHandles == 0) {
      entry.consumer = consumer;
    }
    ++entry.numHandles;
  }

  ~ScanHostBatchRegistration() {
    auto& registry = ScanHostBatchRegistry::instance();
    std::lock_guard<std::mutex> lock(registry.mutex);
    const auto it = registry.entries.find(key_);
    if (it != registry.entries.end() && --it->second.numHandles <= 0) {
      registry.entries.erase(it);
    }
  }

  ScanHostBatchRegistration(const ScanHostBatchRegistration&) = delete;
  ScanHostBatchRegistration& operator=(const ScanHostBatchRegistration&) =
      delete;

 private:
  const std::pair<std::string, core::PlanNodeId> key_;
};

} // namespace

std::shared_ptr<void> ScanHostBatchConsumers::add(
    const std::string& taskId,
    const core::PlanNodeId& scanNodeId,
    const Consumer& consumer) {
  return std::make_shared<ScanHostBatchRegistration>(
      taskId, scanNodeId, consumer);
}

std::optional<ScanHostBatchConsumers::Consumer> ScanHostBatchConsumers::find(
    const std::string& taskId,
    const core::PlanNodeId& scanNodeId) {
  auto& registry = ScanHostBatchRegistry::instance();
  std::lock_guard<std::mutex> lock(registry.mutex);
  const auto it = registry.entries.find(std::make_pair(taskId, scanNodeId));
  if (it == registry.entries.end()) {
    return std::nullopt;
  }
  return it->second.consumer;
}

namespace {

// Marks in 'keptBits' the rows of 'input' that have no NULL in any of the
// 'keyChannels' columns and returns how many there are. 'keptBits' is left
// untouched when every row is kept.
vector_size_t markNonNullKeyRows(
    const RowVector& input,
    const std::vector<column_index_t>& keyChannels,
    std::vector<uint64_t>& keptBits) {
  const auto numRows = input.size();
  // A NULL row of the batch itself has no key to look at.
  if (input.mayHaveNulls() &&
      BaseVector::countNulls(input.nulls(), 0, numRows) > 0) {
    return numRows;
  }
  bool anyNullKey{false};
  for (const auto channel : keyChannels) {
    const auto* key = input.childAt(channel)->loadedVector();
    if (!key->mayHaveNulls() || key->size() < numRows) {
      continue;
    }
    // Flat nulls of the column whatever its encoding: a dictionary or a
    // constant puts its NULLs in the wrapper, the base or both.
    DecodedVector decoded(*key);
    const auto* nulls = decoded.nulls();
    if (nulls == nullptr) {
      continue;
    }
    if (!anyNullKey) {
      keptBits.assign(bits::nwords(numRows), bits::kNotNull64);
      anyNullKey = true;
    }
    bits::andBits(keptBits.data(), nulls, 0, numRows);
  }
  return anyNullKey ? bits::countBits(keptBits.data(), 0, numRows) : numRows;
}

// The runs of set bits in the first 'numRows' bits of 'keptBits' as copy
// ranges that pack the kept rows together from target row 0. 'mostlyKept'
// says which kind of bit is the rarer one, the one worth walking.
std::vector<BaseVector::CopyRange> toPackingRanges(
    const uint64_t* keptBits,
    vector_size_t numRows,
    bool mostlyKept) {
  std::vector<BaseVector::CopyRange> ranges;
  vector_size_t numPacked{0};
  if (!mostlyKept) {
    bits::forEachSetBit(keptBits, 0, numRows, [&](vector_size_t row) {
      if (!ranges.empty() &&
          ranges.back().sourceIndex + ranges.back().count == row) {
        ++ranges.back().count;
      } else {
        ranges.push_back({
            .sourceIndex = row,
            .targetIndex = numPacked,
            .count = 1,
        });
      }
      ++numPacked;
    });
    return ranges;
  }
  vector_size_t runBegin{0};
  const auto endRun = [&](vector_size_t runEnd) {
    if (runEnd > runBegin) {
      ranges.push_back({
          .sourceIndex = runBegin,
          .targetIndex = numPacked,
          .count = runEnd - runBegin,
      });
      numPacked += runEnd - runBegin;
    }
  };
  bits::forEachUnsetBit(keptBits, 0, numRows, [&](vector_size_t row) {
    endRun(row);
    runBegin = row + 1;
  });
  endRun(numRows);
  return ranges;
}

// Copies the rows to convert of the first 'numBatches' of 'batches',
// 'numRows' in all, into one flat RowVector; a single batch that keeps every
// row is handed on as it is. Shifts the kept ranges of the merged batches to
// their place in the result, so a batch can be merged once.
RowVectorPtr mergeKeptRows(
    std::vector<BufferedHostBatch>& batches,
    size_t numBatches,
    vector_size_t numRows) {
  VELOX_NVTX_FUNC_RANGE();
  if (numBatches == 1 && batches[0].keptRanges.empty()) {
    return batches[0].vector;
  }
  // A string column copied within one pool shares the string buffers of its
  // source, across pools it copies the characters. Batches buffered as
  // received live in the pool of the operator before this one, and the result
  // goes to the pool of the first batch, as it does when no row is dropped.
  // The copies of mostly dead batches live in this operator's pool: with one
  // of them among the batches the result goes to the pool of the largest
  // batch, the one whose strings are best shared.
  size_t largest{0};
  bool anyPacked{false};
  for (size_t i = 0; i < numBatches; ++i) {
    anyPacked = anyPacked || batches[i].packed;
    if (batches[i].numRows > batches[largest].numRows) {
      largest = i;
    }
  }
  auto merged = BaseVector::create<RowVector>(
      batches[0].vector->type(),
      numRows,
      batches[anyPacked ? largest : 0].vector->pool());
  vector_size_t numMerged{0};
  for (size_t i = 0; i < numBatches; ++i) {
    auto& batch = batches[i];
    if (batch.keptRanges.empty()) {
      merged->copy(batch.vector.get(), numMerged, 0, batch.numRows);
    } else {
      for (auto& range : batch.keptRanges) {
        range.targetIndex += numMerged;
      }
      merged->copyRanges(batch.vector.get(), batch.keptRanges);
    }
    numMerged += batch.numRows;
  }
  return merged;
}

// Direct scan conversion. Build offsets and validity once, then gather the
// string bytes into their final contiguous order. No pointer to temporary
// StringViews or decoded indices is retained across calls to decode().
struct ScanColumn {
  cudf::type_id type;
  BufferPtr data;
  BufferPtr offsets;
  BufferPtr mask;
  cudf::size_type nulls{0};
};

bool packScanColumn(
    std::span<const BufferedHostBatch> batches,
    column_index_t channel,
    vector_size_t rows,
    memory::MemoryPool* pool,
    uint64_t& remaining,
    ScanColumn& column) {
  const bool strings = column.type == cudf::type_id::STRING;
  const auto bytes = strings ? (static_cast<size_t>(rows) + 1) * sizeof(int32_t)
                             : static_cast<size_t>(rows) * sizeof(int64_t);
  if (bytes > remaining) {
    return false;
  }
  remaining -= bytes;
  int32_t* offsets = nullptr;
  if (strings) {
    column.offsets = AlignedBuffer::allocateExact<int32_t>(rows + 1, pool);
    offsets = column.offsets->asMutable<int32_t>();
    offsets[0] = 0;
  } else {
    column.data = AlignedBuffer::allocateExact<uint8_t>(bytes, pool);
  }

  DecodedVector decoded;
  uint64_t* mask = nullptr;
  uint64_t chars = 0;
  vector_size_t pos = 0;
  for (const auto& batch : batches) {
    decoded.decode(*batch.vector->childAt(channel));
    const auto n = batch.numRows;
    if (!strings && decoded.isIdentityMapping() && !decoded.mayHaveNulls()) {
      std::memcpy(
          column.data->asMutable<uint8_t>() + pos * sizeof(int64_t),
          decoded.data<uint8_t>(),
          n * sizeof(int64_t));
      pos += n;
      continue;
    }
    for (vector_size_t i = 0; i < n; ++i, ++pos) {
      const bool isNull = decoded.isNullAt(i);
      if (isNull) {
        if (!mask) {
          const auto maskBytes = cudf::bitmask_allocation_size_bytes(rows);
          if (maskBytes > remaining) {
            return false;
          }
          remaining -= maskBytes;
          column.mask = AlignedBuffer::allocateExact<uint64_t>(
              maskBytes / sizeof(uint64_t), pool, bits::kNotNull64);
          mask = column.mask->asMutable<uint64_t>();
        }
        bits::clearBit(mask, pos);
        ++column.nulls;
      }
      if (strings) {
        if (!isNull) {
          chars += decoded.valueAt<StringView>(i).size();
          if (chars > remaining ||
              chars > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            return false;
          }
        }
        offsets[pos + 1] = static_cast<int32_t>(chars);
      } else {
        // BIGINT and DOUBLE share a width. Preserve all bits, including
        // NaNs and signed zero. A null may have no backing value at all.
        auto* out = column.data->asMutable<uint8_t>() + pos * sizeof(int64_t);
        if (isNull) {
          std::memset(out, 0, sizeof(int64_t));
        } else {
          std::memcpy(
              out,
              decoded.data<uint8_t>() + decoded.index(i) * sizeof(int64_t),
              sizeof(int64_t));
        }
      }
    }
  }
  if (!strings || chars == 0) {
    return true;
  }
  if (chars > remaining) {
    return false;
  }
  remaining -= chars;
  column.data = AlignedBuffer::allocateExact<char>(chars, pool);
  auto* out = column.data->asMutable<char>();
  pos = 0;
  for (const auto& batch : batches) {
    decoded.decode(*batch.vector->childAt(channel));
    for (vector_size_t i = 0; i < batch.numRows; ++i, ++pos) {
      const auto length = offsets[pos + 1] - offsets[pos];
      if (length != 0) {
        const auto& value = decoded.data<StringView>()[decoded.index(i)];
        std::memcpy(out + offsets[pos], value.data(), length);
      }
    }
  }
  return true;
}

std::unique_ptr<cudf::table> uploadScanColumns(
    const std::vector<ScanColumn>& host,
    cudf::size_type rows,
    cuda::stream_ref stream) {
  const auto mr = get_output_mr();
  const auto newMask = [&](bool nullable) {
    return cudf::create_null_mask(
        nullable ? rows : 0,
        nullable ? cudf::mask_state::UNINITIALIZED
                 : cudf::mask_state::UNALLOCATED,
        stream,
        cudf::memory_resources{mr, mr});
  };
  struct DeviceColumn {
    rmm::device_buffer data;
    rmm::device_buffer offsets;
  };
  // Finish every allocation before submitting the first transfer. All
  // destination buffers and pool-owned host sources outlive both waits.
  std::vector<DeviceColumn> device(host.size());
  std::vector<cuda::device_buffer<std::byte>> masks;
  masks.reserve(host.size());
  for (size_t c = 0; c < host.size(); ++c) {
    const auto& col = host[c];
    masks.push_back(newMask(col.nulls != 0));
    device[c].data = rmm::device_buffer(
        col.data ? col.data->size() : 0, stream, mr);
    if (col.offsets) {
      device[c].offsets = rmm::device_buffer(col.offsets->size(), stream, mr);
    }
  }
  const auto copy = [&](const BufferPtr& src, void* dst) {
    if (src) {
      CUDF_CUDA_TRY(cudaMemcpyAsync(
          dst, src->as<void>(), src->size(), cudaMemcpyHostToDevice, stream.get()));
    }
  };
  try {
    for (size_t c = 0; c < host.size(); ++c) {
      copy(host[c].mask, masks[c].data());
      copy(host[c].offsets, device[c].offsets.data());
      copy(host[c].data, device[c].data.data());
    }
    stream.sync();
  } catch (...) {
    // A preceding transfer can still read host buffers after a later
    // submission fails. Never attempt a second conversion after CUDA work.
    try {
      stream.sync();
    } catch (...) {
    }
    throw;
  }

  std::vector<std::unique_ptr<cudf::column>> result;
  result.reserve(host.size());
  for (size_t c = 0; c < host.size(); ++c) {
    const auto& col = host[c];
    if (col.offsets) {
      auto offsets = std::make_unique<cudf::column>(
          cudf::data_type{cudf::type_id::INT32},
          rows + 1,
          std::move(device[c].offsets),
          newMask(false),
          0);
      result.push_back(cudf::make_strings_column(
          rows,
          std::move(offsets),
          std::move(device[c].data),
          col.nulls,
          std::move(masks[c])));
    } else {
      result.push_back(std::make_unique<cudf::column>(
          cudf::data_type{col.type},
          rows,
          std::move(device[c].data),
          std::move(masks[c]),
          col.nulls));
    }
  }
  return std::make_unique<cudf::table>(std::move(result));
}

} // namespace

DirectScanPack tryPackScanRows(
    std::span<const BufferedHostBatch> batches,
    const RowType& type,
    vector_size_t rows,
    uint64_t maxBytes,
    memory::MemoryPool* pool,
    cuda::stream_ref stream) {
  if (rows <= 0 || rows == std::numeric_limits<int32_t>::max() ||
      type.size() == 0 || batches.empty()) {
    return {};
  }
  const auto start = std::chrono::steady_clock::now();
  std::vector<ScanColumn> columns(type.size());
  for (column_index_t c = 0; c < type.size(); ++c) {
    const auto& t = type.childAt(c);
    // Require the standard type. Short decimals and timestamps with
    // time zone also use int64 and need their usual conversion.
    if (*VARCHAR() == *t) {
      columns[c].type = cudf::type_id::STRING;
    } else if (*BIGINT() == *t) {
      columns[c].type = cudf::type_id::INT64;
    } else if (*DOUBLE() == *t) {
      columns[c].type = cudf::type_id::FLOAT64;
    } else {
      return {};
    }
  }
  vector_size_t left = rows;
  for (const auto& batch : batches) {
    const auto& v = batch.vector;
    if (!v || !batch.keptRanges.empty() || batch.numRows <= 0 ||
        batch.numRows > left || v->size() != batch.numRows ||
        v->childrenSize() != type.size() ||
        (v->rawNulls() != nullptr &&
         bits::countBits(v->rawNulls(), 0, batch.numRows) != batch.numRows)) {
      return {};
    }
    left -= batch.numRows;
    for (column_index_t c = 0; c < type.size(); ++c) {
      const auto& child = v->childAt(c);
      if (!child || child->size() < batch.numRows ||
          !(*type.childAt(c) == *child->type())) {
        return {};
      }
      const auto* base = child->loadedVector();
      while (base->encoding() == VectorEncoding::Simple::DICTIONARY) {
        base = base->valueVector()->loadedVector();
      }
      if (base->encoding() != VectorEncoding::Simple::FLAT &&
          base->encoding() != VectorEncoding::Simple::CONSTANT) {
        return {};
      }
    }
  }
  if (left != 0) {
    return {};
  }
  auto remaining = maxBytes;
  for (column_index_t c = 0; c < type.size(); ++c) {
    if (!packScanColumn(batches, c, rows, pool, remaining, columns[c])) {
      return {};
    }
  }
  const auto packed = std::chrono::steady_clock::now();
  auto table = uploadScanColumns(columns, rows, stream);
  const auto end = std::chrono::steady_clock::now();
  using Ns = std::chrono::nanoseconds;
  return {
      .table = std::move(table),
      .bytes = static_cast<int64_t>(maxBytes - remaining),
      .hostNanos = std::chrono::duration_cast<Ns>(packed - start).count(),
      .uploadNanos = std::chrono::duration_cast<Ns>(end - packed).count()};
}

CudfFromVelox::CudfFromVelox(
    int32_t operatorId,
    RowTypePtr outputType,
    exec::DriverCtx* driverCtx,
    std::string planNodeId,
    std::vector<column_index_t> deadNullKeyChannels)
    : CudfOperatorBase(
          operatorId,
          driverCtx,
          outputType,
          planNodeId,
          "CudfFromVelox",
          nvtx3::rgb{255, 140, 0}, // Orange
          NvtxMethodFlag::kAll,
          std::nullopt,
          std::nullopt),
      timestampTimeZone_(driverCtx->queryConfig().get<std::string>(
          facebook::velox::core::QueryConfig::kSessionTimezone)),
      deadNullKeyChannels_(std::move(deadNullKeyChannels)) {
  for (const auto channel : deadNullKeyChannels_) {
    VELOX_CHECK_LT(
        channel,
        outputType_->size(),
        "Join key column is outside the row type CudfFromVelox converts");
  }
  auto parentId = planNodeId.substr(0, planNodeId.find("-from-velox"));
  stats_.withWLock([&](auto& stats) {
    stats.setStatSplitter(
        [parentId = std::move(parentId)](const auto& combinedStats) {
          auto result = combinedStats;
          result.planNodeId = parentId;
          return std::vector<exec::OperatorStats>{std::move(result)};
        });
  });
}

CudfFromVelox::CudfFromVelox(
    int32_t operatorId,
    RowTypePtr outputType,
    exec::DriverCtx* driverCtx,
    std::string planNodeId,
    const ScanHostBatches& scanHostBatches,
    ScanRowsUse rowsUse)
    : CudfFromVelox(
          operatorId,
          std::move(outputType),
          driverCtx,
          std::move(planNodeId),
          std::vector<column_index_t>{}) {
  scanHostBatches_ = scanHostBatches;
  scanRowsUse_ = rowsUse;
  scanRegistration_ = ScanHostBatchConsumers::add(
      driverCtx->task->taskId(),
      scanHostBatches.scanNodeId,
      ScanHostBatchConsumers::Consumer{
          .maxBatchRows = 0,
          .copiesToDevice = true,
      });
}

cudf::size_type CudfFromVelox::scanBatchRows(
    cudf::size_type configuredRows) const {
  if (scanRowsUse_ == ScanRowsUse::kLimited) {
    return 1;
  }
  const auto firstRows = CudfConfig::getInstance().scanHostBatchFirstRows;
  const auto configured = static_cast<uint64_t>(configuredRows);
  if (firstRows <= 0 || scanRowsHandedOn_ >= configured) {
    return configuredRows;
  }
  // Rows that leave the pipeline as they come are not held for a first
  // batch: an operator elsewhere may be waiting for them.
  const uint64_t first = scanRowsUse_ == ScanRowsUse::kCollected
      ? static_cast<uint64_t>(firstRows)
      : uint64_t{1};
  // Twice the rows handed on: a consumer that needs N rows has them once
  // this driver's scan has read 3 N.
  constexpr uint64_t kGrowth{2};
  const auto allowed = std::max(first, kGrowth * scanRowsHandedOn_);
  return static_cast<cudf::size_type>(std::min(allowed, configured));
}

namespace {

// Patch 151: an estimate of the bytes the rows of 'batch' take in a flat
// copy. BaseVector::estimateFlatSize() gives a flat vector the capacity of
// its buffers, which a reader sizes for the rows it read and not for the rows
// its filter kept, so a flat column of fixed width is counted by its rows.
uint64_t flatCopyBytes(const RowVector& batch) {
  const auto numRows = static_cast<uint64_t>(batch.size());
  uint64_t numBytes{0};
  for (const auto& child : batch.children()) {
    if (child == nullptr) {
      continue;
    }
    if (child->encoding() == VectorEncoding::Simple::FLAT &&
        child->type()->isFixedWidth()) {
      numBytes += numRows * child->type()->cppSizeInBytes();
    } else {
      numBytes += child->estimateFlatSize();
    }
  }
  return numBytes;
}

} // namespace

void CudfFromVelox::countScanBatchBytes(BufferedHostBatch& batch) {
  // Behind a table scan no row is dropped: the batch is the reader's vector
  // and every row of it goes to the device.
  VELOX_CHECK(
      batch.keptRanges.empty(),
      "CudfFromVelox behind a table scan dropped rows of a host batch");
  const auto pinnedBytes = batch.vector->retainedSize();
  // Behind a Limit the batch goes to the device at the next doGetOutput().
  if (scanRowsUse_ != ScanRowsUse::kLimited &&
      pinnedBytes >= kScanPinnedMinBytes &&
      pinnedBytes / kScanPinnedFactor > flatCopyBytes(*batch.vector)) {
    // The copy is made in this operator's pool: a copy in the batch's own
    // pool would share, and so keep alive, the string buffers of the batch
    // (see dropDeadRows()).
    auto rows = BaseVector::create<RowVector>(
        batch.vector->type(), batch.numRows, pool());
    rows->copy(batch.vector.get(), 0, 0, batch.numRows);
    batch.vector = std::move(rows);
    batch.packed = true;
    batch.numBytes = batch.vector->retainedSize();
    stats_.wlock()->addRuntimeStat(
        kScanPackedRows, RuntimeCounter(batch.numRows));
    return;
  }
  // Buffers that batches share are counted once per batch, which only makes
  // a device batch due earlier.
  batch.numBytes = std::max(batch.vector->estimateFlatSize(), pinnedBytes);
}

std::unique_ptr<cudf::table> CudfFromVelox::scanRowsToDevice(
    const RowVectorPtr& input,
    cuda::stream_ref stream) const {
  const auto timestampType = scanHostBatches_->timestampType;
  auto table = with_arrow::toCudfTable(
      input,
      input->pool(),
      stream,
      get_output_mr(),
      timestampTimeZone_,
      timestampType);
  VELOX_CHECK_NOT_NULL(table);
  VELOX_CHECK_EQ(
      static_cast<size_t>(table->num_columns()), outputType_->size());
  // The operators downstream concatenate these batches with the device
  // batches of the scan, which takes equal column types.
  for (cudf::size_type i = 0; i < table->num_columns(); ++i) {
    const auto& type = outputType_->childAt(i);
    const auto expected = type->isTimestamp()
        ? cudf::data_type{timestampType}
        : veloxToCudfDataType(type);
    VELOX_CHECK(
        table->get_column(i).type() == expected,
        "A host batch of a table scan gave a column another cuDF type than "
        "the scan's device batches have; set "
        "cudf.hive.small-split-cpu-read-coalesce to false: {}",
        outputType_->nameOf(i));
  }
  return table;
}

void CudfFromVelox::doAddInput(RowVectorPtr input) {
  // Patch 151: behind a table scan a device batch is one the scan's cuDF
  // reader produced. It waits for the next doGetOutput(), which needsInput()
  // makes the next call but for one that drains the operators downstream.
  if (scanHostBatches_.has_value() &&
      dynamic_cast<const CudfVector*>(input.get()) != nullptr) {
    VELOX_CHECK_NULL(
        scanDeviceBatch_,
        "CudfFromVelox received a device batch of a table scan before the "
        "previous one was handed on");
    if (input->size() > 0) {
      scanDeviceBatch_ = std::move(input);
    }
    return;
  }

  // compile() places CudfFromVelox only after operators classified as
  // producing CPU output, so device-resident input means the upstream operator
  // is misclassified.
  VELOX_CHECK_NULL(
      dynamic_cast<const CudfVector*>(input.get()),
      "CudfFromVelox received a device-resident CudfVector. The upstream "
      "operator produces GPU output but is classified as a CPU operator. "
      "Make it emit host vectors, or fix its operator adapter so that no "
      "CudfFromVelox is placed after it.");

  if (input->size() == 0) {
    return;
  }
  // Materialize lazy vectors
  for (auto& child : input->children()) {
    child->loadedVector();
  }
  input->loadedVector();

  auto batch = dropDeadRows(std::move(input));
  if (batch.numRows == 0) {
    return;
  }
  if (scanHostBatches_.has_value()) {
    // Patch 151: a batch of the reader, counted by the memory it keeps alive.
    countScanBatchBytes(batch);
  } else if (CudfConfig::getInstance().hostToGpuBatchBytes > 0) {
    // The rows left behind take their share of the estimate with them.
    const auto vectorBytes = batch.vector->estimateFlatSize();
    batch.numBytes = batch.keptRanges.empty()
        ? vectorBytes
        : vectorBytes / static_cast<uint64_t>(batch.vector->size()) *
            static_cast<uint64_t>(batch.numRows);
  }

  // Accumulate inputs
  currentOutputSize_ += batch.numRows;
  currentOutputBytes_ += batch.numBytes;
  numPackedBatches_ += batch.packed ? 1 : 0;
  inputs_.push_back(std::move(batch));
}

BufferedHostBatch CudfFromVelox::dropDeadRows(RowVectorPtr input) {
  BufferedHostBatch batch;
  const auto numRows = input->size();
  const auto numKept = deadNullKeyChannels_.empty()
      ? numRows
      : markNonNullKeyRows(*input, deadNullKeyChannels_, keptBits_);
  batch.numRows = numKept;
  if (numKept == numRows) {
    batch.vector = std::move(input);
    return batch;
  }
  {
    auto lockedStats = stats_.wlock();
    lockedStats->addRuntimeStat(
        kDroppedNullKeyRows, RuntimeCounter(numRows - numKept));
  }
  if (numKept == 0) {
    return batch;
  }
  const bool mostlyKept = 2 * static_cast<int64_t>(numKept) >= numRows;
  auto keptRanges = toPackingRanges(keptBits_.data(), numRows, mostlyKept);
  if (mostlyKept) {
    // The merge in doGetOutput() copies every row once anyway: it copies
    // these ranges instead of the whole batch.
    batch.vector = std::move(input);
    batch.keptRanges = std::move(keptRanges);
    return batch;
  }
  // Most of the batch is dead. Holding it until the kept rows of many such
  // batches add up to a device batch would pin all of them (a join key that
  // is NULL in 98% of the rows would hold fifty times the batch target), so
  // the kept rows are copied out now and the batch is released. They are
  // fewer than the rows dropped, so this copies less than the merge used to.
  // The copy is made in this operator's pool: a copy in the batch's own pool
  // would share, and so keep alive, the string buffers of the whole batch.
  // A copy has a cost of its own however few rows it holds, which is why
  // doGetOutput() lets at most kMaxPackedBatches of them wait.
  auto survivors =
      BaseVector::create<RowVector>(input->type(), numKept, pool());
  survivors->copyRanges(input.get(), keptRanges);
  batch.vector = std::move(survivors);
  batch.packed = true;
  return batch;
}

RowVectorPtr CudfFromVelox::doGetOutput() {
  // Patch 151: a device batch of the table scan goes on as it is, ahead of
  // the host rows collected.
  if (scanDeviceBatch_ != nullptr) {
    auto output = std::move(scanDeviceBatch_);
    scanDeviceBatch_.reset();
    scanRowsHandedOn_ += static_cast<uint64_t>(output->size());
    stats_.wlock()->addRuntimeStat(
        kScanDeviceRows, RuntimeCounter(output->size()));
    return output;
  }

  const auto configuredOutputSize =
      preferredGpuBatchSizeRows(operatorCtx_->driverCtx()->queryConfig());
  // Patch 151: behind a table scan the rows already handed on bound the rows
  // held.
  const auto targetOutputSize = scanHostBatches_.has_value()
      ? scanBatchRows(configuredOutputSize)
      : configuredOutputSize;

  finished_ = noMoreInput_ && inputs_.empty();

  // Patch 143: a batch is due at the row target or, when set, at the byte
  // target, whichever comes first: the byte target keeps a wide row type from
  // collecting gigabytes before the row target is reached. Patch 148: a batch
  // is also due at kMaxPackedBatches packed copies, whose host memory follows
  // their number and not the rows the targets count.
  const auto configuredOutputBytes =
      CudfConfig::getInstance().hostToGpuBatchBytes;
  // Patch 151: the host batches of a table scan are counted by the memory
  // they keep alive, which has a bound whether or not a byte target is set.
  const auto targetOutputBytes =
      scanHostBatches_.has_value() && configuredOutputBytes <= 0
      ? kScanHeldBytesWithoutTarget
      : configuredOutputBytes;
  const bool batchDue = currentOutputSize_ >= targetOutputSize ||
      (targetOutputBytes > 0 &&
       currentOutputBytes_ >= static_cast<uint64_t>(targetOutputBytes)) ||
      numPackedBatches_ >= kMaxPackedBatches;
  if (finished_ or (not batchDue and not noMoreInput_) or inputs_.empty()) {
    return nullptr;
  }

  // Select inputs that don't exceed the max vector size limit
  size_t numSelected = 0;
  size_t numPackedSelected{0};
  vector_size_t totalSize = 0;
  uint64_t totalBytes = 0;
  auto const maxVectorSize = std::numeric_limits<vector_size_t>::max();

  for (const auto& buffered : inputs_) {
    if (buffered.numRows > maxVectorSize - totalSize) {
      break;
    }
    ++numSelected;
    numPackedSelected += buffered.packed ? 1 : 0;
    totalSize += buffered.numRows;
    totalBytes += buffered.numBytes;
  }

  // Use the same selected prefix and accounting for either route. Leave all
  // inputs alive until direct packing and the device copies have finished.
  const auto direct = scanHostBatches_.has_value() &&
      CudfConfig::getInstance().scanHostDirectPackEnabled;
  std::optional<cuda::stream_ref> packStream;
  DirectScanPack packed;
  if (direct) {
    packStream.emplace(cudfGlobalStreamPool().get_stream());
    packed = tryPackScanRows(
        std::span<const BufferedHostBatch>(inputs_.data(), numSelected),
        *outputType_,
        totalSize,
        static_cast<uint64_t>(targetOutputBytes),
        pool(),
        *packStream);
  }
  RowVectorPtr input;
  if (!packed.table) {
    input = mergeKeptRows(inputs_, numSelected, totalSize);
  }

  // Remove processed inputs
  inputs_.erase(inputs_.begin(), inputs_.begin() + numSelected);
  currentOutputSize_ -= totalSize;
  currentOutputBytes_ -= totalBytes;
  numPackedBatches_ -= numPackedSelected;

  // Early return if no input
  if (totalSize == 0) {
    return nullptr;
  }

  if (scanHostBatches_.has_value()) {
    scanRowsHandedOn_ += static_cast<uint64_t>(totalSize);
    auto lockedStats = stats_.wlock();
    lockedStats->addRuntimeStat(
        kScanHostBatches, RuntimeCounter(static_cast<int64_t>(numSelected)));
    lockedStats->addRuntimeStat(kScanHostRows, RuntimeCounter(totalSize));
    if (packed.table) {
      lockedStats->addRuntimeStat(kDirectPackRows, RuntimeCounter(totalSize));
      lockedStats->addRuntimeStat(kDirectPackBatches, RuntimeCounter(1));
      lockedStats->addRuntimeStat(
          "cudfFromVeloxDirectPackBytes",
          RuntimeCounter(packed.bytes, RuntimeCounter::Unit::kBytes));
      lockedStats->addRuntimeStat(
          "cudfFromVeloxDirectPackHostNanos",
          RuntimeCounter(packed.hostNanos, RuntimeCounter::Unit::kNanos));
      lockedStats->addRuntimeStat(
          "cudfFromVeloxDirectPackUploadNanos",
          RuntimeCounter(packed.uploadNanos, RuntimeCounter::Unit::kNanos));
    } else if (direct) {
      lockedStats->addRuntimeStat(kDirectPackFallbacks, RuntimeCounter(1));
    }
  }

  auto stream = packStream ? *packStream : cudfGlobalStreamPool().get_stream();

  // cuDF tables with zero columns cannot represent a row count, so we
  // create a CudfVector directly with an empty table, preserving the
  // logical row count. This mirrors the zero-column handling in
  // CudfToVelox::doGetOutput().
  RowVectorPtr output;
  if (packed.table) {
    output = std::make_shared<CudfVector>(
        pool(), outputType_, totalSize, std::move(packed.table), stream);
  } else if (input->childrenSize() == 0) {
    auto emptyTable = std::make_unique<cudf::table>();
    output = std::make_shared<CudfVector>(
        input->pool(),
        outputType_,
        input->size(),
        std::move(emptyTable),
        stream);
  } else {
    // Convert RowVector to cudf table.  toCudfTable synchronizes the stream
    // internally before releasing Arrow host buffers, so no additional sync
    // is needed here.
    auto tbl = scanHostBatches_.has_value()
        ? scanRowsToDevice(input, stream)
        : with_arrow::toCudfTable(
              input,
              input->pool(),
              stream,
              get_output_mr(),
              timestampTimeZone_);

    VELOX_CHECK_NOT_NULL(tbl);

    // Return a CudfVector that owns the cudf table
    const auto size = tbl->num_rows();

    output = std::make_shared<CudfVector>(
        input->pool(), outputType_, size, std::move(tbl), stream);
  }
  common::testutil::TestValue::adjust(
      "facebook::velox::cudf_velox::CudfFromVelox::doGetOutput", &output);
  return output;
}

void CudfFromVelox::doClose() {
  // TODO(kn): Remove default stream after redesign of CudfFromVelox
  cudf::get_default_stream(cudf::allow_default_stream).sync();
  Operator::close();
  inputs_.clear();
  scanDeviceBatch_.reset();
}

CudfToVelox::CudfToVelox(
    int32_t operatorId,
    RowTypePtr outputType,
    exec::DriverCtx* driverCtx,
    std::string planNodeId)
    : CudfOperatorBase(
          operatorId,
          driverCtx,
          outputType,
          planNodeId,
          "CudfToVelox",
          nvtx3::rgb{148, 0, 211}, // Purple
          NvtxMethodFlag::kAll,
          std::nullopt,
          std::nullopt) {
  auto parentId = planNodeId.substr(0, planNodeId.find("-to-velox"));
  stats_.withWLock([&](auto& stats) {
    stats.setStatSplitter(
        [parentId = std::move(parentId)](const auto& combinedStats) {
          auto result = combinedStats;
          result.planNodeId = parentId;
          return std::vector<exec::OperatorStats>{std::move(result)};
        });
  });
}

CudfToVelox::CudfToVelox(
    int32_t operatorId,
    RowTypePtr outputType,
    exec::DriverCtx* driverCtx,
    std::string planNodeId,
    const ScanHostBatches& scanHostBatches)
    : CudfToVelox(
          operatorId,
          std::move(outputType),
          driverCtx,
          std::move(planNodeId)) {
  // A CPU table scan reads at most this many rows at a time.
  scanRegistration_ = ScanHostBatchConsumers::add(
      driverCtx->task->taskId(),
      scanHostBatches.scanNodeId,
      ScanHostBatchConsumers::Consumer{
          .maxBatchRows = driverCtx->queryConfig().maxOutputBatchRows(),
          .copiesToDevice = false,
      });
}

bool CudfToVelox::isPassthroughMode() const {
  return operatorCtx_->driverCtx()->queryConfig().get<bool>(
      kPassthroughMode, true);
}

void CudfToVelox::doAddInput(RowVectorPtr input) {
  // Accumulate inputs
  if (input->size() > 0) {
    auto cudfInput = std::dynamic_pointer_cast<CudfVector>(input);
    if (cudfInput == nullptr && scanRegistration_ != nullptr) {
      // Patch 151: rows the table scan before this operator read on the CPU.
      scanHostInputs_.push_back(std::move(input));
      return;
    }
    VELOX_CHECK_NOT_NULL(cudfInput);
    inputs_.push_back(std::move(cudfInput));
  }
}

std::optional<uint64_t> CudfToVelox::averageRowSize() {
  if (!averageRowSize_) {
    averageRowSize_ =
        inputs_.front()->estimateFlatSize() / inputs_.front()->size();
  }
  return averageRowSize_;
}

// Pop inputs_.front(), convert its GPU table to a Velox RowVector via a
// single to_arrow_host + synchronize, and return it.  The caller is
// responsible for any further slicing.
RowVectorPtr CudfToVelox::convertFrontToVelox() {
  auto cudfVector = std::move(inputs_.front());
  inputs_.pop_front();
  auto stream = cudfVector->stream();
  auto tableView = cudfVector->getTableView();
  auto output = with_arrow::toVeloxColumn(
      tableView, pool(), outputType_, "", stream, get_temp_mr());
  stream.sync();
  output->setType(outputType_);
  return output;
}

// Output batching strategy
// ========================
// The key constraint is minimising D->H (device-to-host) transfers.
// Each call to toVeloxColumn / to_arrow_host triggers one D->H copy per
// column, so calling it once per output batch (rather than once per row
// or once per input batch) is critical for performance.
//
// Two cases arise depending on the size of the front GPU input relative
// to targetBatchSize:
//
//  (A) Front input >= targetBatchSize  (e.g. CudfOrderBy: one large sorted
//      table).  We convert the whole input to Velox in one shot and then
//      slice it purely on the CPU using BaseVector::slice().  Subsequent
//      getOutput() calls return successive CPU slices with no additional
//      D->H work until veloxBuffer_ is exhausted.
//
//  (B) Front input < targetBatchSize  (e.g. CudfFilterProject with high
//      selectivity: many small GPU batches).  We concatenate inputs on device
//      until we accumulate targetBatchSize rows, then convert the concat
//      result to Velox in one shot.  This preserves the GPU-side merge
//      that avoids emitting many undersized Velox batches downstream.
//
// In both cases exactly one toVeloxColumn + stream.sync() is issued
// per output batch, regardless of how many GPU inputs were consumed.
RowVectorPtr CudfToVelox::doGetOutput() {
  if (finished_) {
    return nullptr;
  }

  // Patch 151: a host batch of the table scan is what the CPU operator takes
  // already. The host batches go first, so the code below finds none left
  // when it decides whether this operator is finished.
  if (!scanHostInputs_.empty()) {
    auto output = std::move(scanHostInputs_.front());
    scanHostInputs_.pop_front();
    stats_.wlock()->addRuntimeStat(
        kScanHostRows, RuntimeCounter(output->size()));
    return output;
  }

  if (outputType_->size() == 0) {
    // cuDF zero-column tables do not have a row count, so we sum the sizes
    // of all CudfVectors in the inputs_, to maintain the logical count.
    // This is necessary to ensure correct behavior for e.g. `count` operators.
    vector_size_t totalSize = 0;
    while (!inputs_.empty()) {
      totalSize += inputs_.front()->size();
      inputs_.pop_front();
    }
    finished_ = noMoreInput_ && inputs_.empty();
    if (totalSize == 0) {
      return nullptr;
    }
    return BaseVector::create<RowVector>(outputType_, totalSize, pool());
  }

  // Drain veloxBuffer_ (populated on a previous call) before consuming
  // more GPU inputs.
  if (!veloxBuffer_) {
    if (inputs_.empty()) {
      finished_ = noMoreInput_;
      return nullptr;
    }

    // Passthrough mode: emit each GPU input as a single Velox batch with no
    // re-batching, as long as it is no larger than the batch a CPU operator
    // would produce itself (Patch 116). The GPU operators batch by bytes
    // (CudfBatchConcat flushes at 512 MiB) and a join probe emits millions of
    // rows at a time; a Velox expression over such a batch runs several
    // times slower per row than over the 10,000 rows of a CPU operator's
    // batch (G04708: the CPU FilterProject behind a GPU join received
    // 4.9 M-row batches and took 976 s of CPU for 367 M rows, four times the
    // 11-06 run). A larger input is converted once and handed on in slices
    // of that size (case A below).
    const auto targetBatchSize = outputBatchRows(averageRowSize());
    if (isPassthroughMode() &&
        static_cast<vector_size_t>(inputs_.front()->size()) <=
            targetBatchSize) {
      auto output = convertFrontToVelox();
      averageRowSize_ = std::nullopt; // recompute from next input
      finished_ = noMoreInput_ && inputs_.empty();
      if (output->size() == 0) {
        return nullptr;
      }
      return output;
    }

    if (static_cast<vector_size_t>(inputs_.front()->size()) >=
        targetBatchSize) {
      // Case A: large input.  Convert once; subsequent calls slice CPU-side.
      veloxBuffer_ = convertFrontToVelox();
      veloxOffset_ = 0;
      averageRowSize_ = std::nullopt; // recompute from next input
    } else {
      // Case B: small inputs.  GPU-concat until we reach targetBatchSize,
      // then convert the merged table in one D->H transfer.
      auto stream = inputs_.front()->stream();
      std::vector<CudfVectorPtr> toConcat;
      vector_size_t accumulated = 0;
      while (!inputs_.empty() && accumulated < targetBatchSize) {
        accumulated += static_cast<vector_size_t>(inputs_.front()->size());
        toConcat.push_back(std::move(inputs_.front()));
        inputs_.pop_front();
      }
      VELOX_CHECK_LE(
          accumulated,
          std::numeric_limits<cudf::size_type>::max(),
          "Accumulated row count exceeds cudf int32 limit");
      auto concatTable = getConcatenatedTable(
          std::move(toConcat), outputType_, stream, get_temp_mr());
      auto tableView = concatTable->view();
      veloxBuffer_ = with_arrow::toVeloxColumn(
          tableView, pool(), outputType_, "", stream, get_temp_mr());
      stream.sync();
      veloxBuffer_->setType(outputType_);
      veloxOffset_ = 0;
      averageRowSize_ = std::nullopt;
    }
  }

  // Slice veloxBuffer_ on the CPU to produce the next output batch.
  const auto totalRows = static_cast<vector_size_t>(veloxBuffer_->size());
  if (veloxOffset_ >= totalRows) {
    veloxBuffer_.reset();
    finished_ = noMoreInput_ && inputs_.empty();
    return nullptr;
  }

  const auto targetBatchSize = outputBatchRows(
      veloxBuffer_->estimateFlatSize() /
      static_cast<uint64_t>(std::max<vector_size_t>(totalRows, 1)));
  const auto take = std::min(targetBatchSize, totalRows - veloxOffset_);

  auto slice = std::dynamic_pointer_cast<RowVector>(
      veloxBuffer_->slice(veloxOffset_, take));
  VELOX_CHECK_NOT_NULL(slice);
  veloxOffset_ += take;

  if (veloxOffset_ >= totalRows) {
    veloxBuffer_.reset();
    finished_ = noMoreInput_ && inputs_.empty();
  }

  return slice;
}

void CudfToVelox::doClose() {
  Operator::close();
  inputs_.clear();
  scanHostInputs_.clear();
  veloxBuffer_.reset();
}

} // namespace facebook::velox::cudf_velox
