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
#include "velox/experimental/cudf/exec/CudfHashJoin.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/Utilities.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/AstExpression.h"
#include "velox/experimental/cudf/expression/AstExpressionUtils.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"

#include "velox/core/PlanNode.h"
#include "velox/exec/Task.h" // NOLINT(misc-unused-headers)
#include "velox/expression/ExprOptimizer.h"
#include "velox/type/TypeUtil.h"

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/utilities/stream_pool.hpp>
#include <cudf/filling.hpp>
#include <cudf/groupby.hpp>
#include <cudf/join/filtered_join.hpp>
#include <cudf/join/join.hpp>
#include <cudf/join/mixed_join.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/reshape.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/search.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/unary.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>
#include <nvtx3/nvtx3.hpp>

#include <algorithm>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>

namespace facebook::velox::cudf_velox {

namespace {

vector_size_t filteredOutputNumRows(
    bool zeroColumnOutput,
    cudf::column_view filterColumn,
    const std::vector<std::unique_ptr<cudf::column>>& joinedCols,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref tempMr) {
  if (!zeroColumnOutput) {
    return joinedCols.empty() ? 0 : joinedCols[0]->size();
  }

  auto trueCountScalar = cudf::reduce(
      filterColumn,
      *cudf::make_sum_aggregation<cudf::reduce_aggregation>(),
      cudf::data_type{cudf::type_id::INT32},
      stream,
      tempMr);
  return static_cast<vector_size_t>(
      static_cast<cudf::numeric_scalar<int32_t>*>(trueCountScalar.get())
          ->value(stream));
}

// Selects whether getMaskedIndices keeps rows where the mask is true (kMatched)
// or where the mask is false (kUnmatched).
enum class MaskType { kMatched, kUnmatched };

// Returns row indices selected by mask as a column of size_type. When maskType
// is kMatched, indices where the mask is true are returned; when kUnmatched,
// indices where the mask is false are returned.
std::unique_ptr<cudf::column> getMaskedIndices(
    cudf::column_view mask,
    MaskType maskType,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto seq = cudf::sequence(
      mask.size(),
      cudf::numeric_scalar<cudf::size_type>(0, true, stream, mr),
      cudf::numeric_scalar<cudf::size_type>(1, true, stream, mr),
      stream,
      mr);

  auto indicesTable = maskType == MaskType::kMatched
      ? cudf::apply_retention_mask(
            cudf::table_view{{seq->view()}}, mask, stream, mr)
      : cudf::apply_deletion_mask(
            cudf::table_view{{seq->view()}}, mask, stream, mr);

  return std::move(indicesTable->release().front());
}

// Tracks which probe rows have been matched across multiple build batches.
// Maintains a boolean column that accumulates matches via cudf::contains +
// BITWISE_OR, and provides a method to retrieve unmatched probe row indices.
class ProbeMatchTracker {
 public:
  ProbeMatchTracker(
      cudf::size_type numProbeRows,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) {
    auto falseScalar = cudf::numeric_scalar<bool>(false, true, stream, mr);
    matchCol_ =
        cudf::make_column_from_scalar(falseScalar, numProbeRows, stream, mr);
    probeRowIndices_ = cudf::sequence(
        numProbeRows,
        cudf::numeric_scalar<cudf::size_type>(0, true, stream, mr),
        cudf::numeric_scalar<cudf::size_type>(1, true, stream, mr),
        stream,
        mr);
  }

  // Mark probe rows present in matchedLeftIndices as matched.
  void update(
      cudf::column_view matchedLeftIndices,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) {
    auto matchedInBatch = cudf::contains(
        matchedLeftIndices, probeRowIndices_->view(), stream, mr);
    auto updatedMatch = cudf::binary_operation(
        matchCol_->view(),
        matchedInBatch->view(),
        cudf::binary_operator::BITWISE_OR,
        cudf::data_type{cudf::type_id::BOOL8},
        stream,
        mr);
    stream.sync();
    matchCol_ = std::move(updatedMatch);
  }

  // Returns indices of probe rows that were never matched.
  std::unique_ptr<cudf::column> getUnmatchedIndices(
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) {
    return getMaskedIndices(
        matchCol_->view(), MaskType::kUnmatched, stream, mr);
  }

  // Returns indices of probe rows that matched in at least one build batch.
  std::unique_ptr<cudf::column> getMatchedIndices(
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) {
    return getMaskedIndices(matchCol_->view(), MaskType::kMatched, stream, mr);
  }

 private:
  std::unique_ptr<cudf::column> matchCol_;
  std::unique_ptr<cudf::column> probeRowIndices_;
};

// Copies a fixed-width device column to the host, waiting for 'stream'.
template <typename T>
std::vector<T> copyToHost(cudf::column_view column, cuda::stream_ref stream) {
  std::vector<T> host(column.size());
  if (!host.empty()) {
    const auto status = cudaMemcpyAsync(
        host.data(),
        column.data<T>(),
        host.size() * sizeof(T),
        cudaMemcpyDeviceToHost,
        stream.get());
    VELOX_CHECK(
        status == cudaSuccess,
        "Copy of the join range bounds to the host failed: {}",
        cudaGetErrorString(status));
  }
  stream.sync();
  return host;
}

// Patch 55: cuts the probe rows [0, numProbeRows) into ranges whose join
// pairs, given the per-row match counts, stay within 'pairsBudget'. A probe
// row with more matches than the budget forms a range of its own; its pairs
// are bounded by the build table. Returns the range bounds
// 0 = b0 < b1 < ... < bk = numProbeRows. The cut points are found on the
// device, with a scan of the counts and one search per multiple of the
// budget, so that only a few words per range cross to the host.
std::vector<cudf::size_type> cutProbeRanges(
    const rmm::device_uvector<cudf::size_type>& matchCounts,
    int64_t pairsBudget,
    cuda::stream_ref stream) {
  VELOX_CHECK_GT(pairsBudget, 0);
  const auto numProbeRows = static_cast<cudf::size_type>(matchCounts.size());
  if (numProbeRows == 0) {
    return {0, 0};
  }
  auto mr = get_temp_mr();
  // One count per probe row, so this view is within cudf::size_type.
  auto countsCol = cudf::column_view{
      cudf::device_span<cudf::size_type const>{matchCounts}};
  auto totalScalar = cudf::reduce(
      countsCol,
      *cudf::make_sum_aggregation<cudf::reduce_aggregation>(),
      cudf::data_type{cudf::type_id::INT64},
      stream,
      mr);
  const int64_t totalPairs =
      static_cast<cudf::numeric_scalar<int64_t>*>(totalScalar.get())
          ->value(stream);
  if (totalPairs <= pairsBudget) {
    return {0, numProbeRows};
  }

  // pairsBefore[i] pairs precede probe row i, so rows [b, e) hold
  // pairsBefore[e] - pairsBefore[b] pairs, with pairsBefore[numProbeRows] =
  // totalPairs. Row b straddles the k-th multiple of the budget when
  // pairsBefore[b] <= k * budget < pairsBefore[b + 1], i.e. b is the first
  // index whose exclusive sum exceeds the multiple, minus one. Every multiple
  // below the total is a cut point.
  auto counts64 =
      cudf::cast(countsCol, cudf::data_type{cudf::type_id::INT64}, stream, mr);
  auto pairsBefore = cudf::scan(
      counts64->view(),
      *cudf::make_sum_aggregation<cudf::scan_aggregation>(),
      cudf::scan_type::EXCLUSIVE,
      cudf::null_policy::EXCLUDE,
      stream,
      mr);
  counts64.reset();
  const auto numCuts =
      static_cast<cudf::size_type>((totalPairs - 1) / pairsBudget);
  auto thresholds = cudf::sequence(
      numCuts,
      cudf::numeric_scalar<int64_t>(pairsBudget, true, stream, mr),
      cudf::numeric_scalar<int64_t>(pairsBudget, true, stream, mr),
      stream,
      mr);
  auto firstAbove = cudf::upper_bound(
      cudf::table_view{{pairsBefore->view()}},
      cudf::table_view{{thresholds->view()}},
      {cudf::order::ASCENDING},
      {cudf::null_order::BEFORE},
      stream,
      mr);
  auto cutRows = cudf::binary_operation(
      firstAbove->view(),
      cudf::numeric_scalar<cudf::size_type>(1, true, stream, mr),
      cudf::binary_operator::SUB,
      cudf::data_type{cudf::type_id::INT32},
      stream,
      mr);
  auto pairsBeforeCuts = cudf::gather(
      cudf::table_view{{pairsBefore->view()}},
      cutRows->view(),
      cudf::out_of_bounds_policy::DONT_CHECK,
      stream,
      cudf::memory_resources{mr, mr});
  const auto hostCutRows = copyToHost<cudf::size_type>(cutRows->view(), stream);
  const auto hostPairsBeforeCuts =
      copyToHost<int64_t>(pairsBeforeCuts->view().column(0), stream);

  // A row straddling several multiples repeats as a cut point.
  std::vector<cudf::size_type> bounds{0};
  std::vector<int64_t> pairsBeforeBounds{0};
  for (size_t i = 0; i < hostCutRows.size(); ++i) {
    if (hostCutRows[i] > bounds.back()) {
      bounds.push_back(hostCutRows[i]);
      pairsBeforeBounds.push_back(hostPairsBeforeCuts[i]);
    }
  }
  bounds.push_back(numProbeRows);
  pairsBeforeBounds.push_back(totalPairs);

  // A range exceeds the budget only by the straddling matches of its first
  // row; splitting that row off leaves a remainder within the budget.
  std::vector<cudf::size_type> result;
  result.reserve(2 * bounds.size());
  result.push_back(0);
  for (size_t i = 0; i + 1 < bounds.size(); ++i) {
    const auto begin = bounds[i];
    const auto end = bounds[i + 1];
    if (end - begin > 1 &&
        pairsBeforeBounds[i + 1] - pairsBeforeBounds[i] > pairsBudget) {
      result.push_back(begin + 1);
    }
    result.push_back(end);
  }
  return result;
}

} // namespace

// Patch 55: see the declaration in CudfHashJoin.h.
struct CudfHashJoinProbe::ProbeProgress {
  // The probe batch, and its view extended with the precomputed probe-side
  // filter columns; both outlive every range of the batch.
  cudf::table_view leftTableView;
  std::vector<ColumnOrView> leftPrecomputed;
  cudf::table_view extendedLeftView;

  // Probe rows matched so far, for the joins that emit the unmatched probe
  // rows themselves once every range is done.
  std::unique_ptr<ProbeMatchTracker> probeTracker;

  // True when the ranges come from libcudf's partitioned left join, whose
  // pairs carry the unmatched probe rows with JoinNoMatch right indices: a
  // left join without filter against a single build table.
  bool useLeftJoinContext{false};

  // Build table the ranges below belong to, the match context of the probe
  // keys against it (owning the per-probe-row match counts), the range bounds
  // and the next range to join.
  size_t buildIndex{0};
  std::unique_ptr<cudf::join_match_context> context;
  std::vector<cudf::size_type> rangeBounds;
  size_t nextRange{0};
};

CudfHashJoinProbe::~CudfHashJoinProbe() = default;

CudfHashJoinProbe::ReadStream* CudfHashJoinProbe::findReadStream(
    cuda::stream_ref stream) {
  auto it = std::find_if(
      readStreams_.begin(), readStreams_.end(), [&](const ReadStream& rs) {
        return rs.stream.get() == stream.get();
      });
  return it == readStreams_.end() ? nullptr : &*it;
}

void CudfHashJoinProbe::registerReadStream(cuda::stream_ref stream) {
  auto* readStream = findReadStream(stream);
  if (readStream == nullptr) {
    readStream = &readStreams_.emplace_back(
        ReadStream{
            stream, std::make_unique<CudaEvent>(cudaEventDisableTiming)});
  }
  readStream->pending = true;
}

void CudfHashJoinProbe::recordReadCompletion(cuda::stream_ref stream) noexcept {
  auto* readStream = findReadStream(stream);
  if (readStream == nullptr) {
    return;
  }
  try {
    readStream->completion->recordFrom(stream);
    readStream->pending = false;
  } catch (const std::exception& e) {
    LOG(WARNING) << "Failed to record hash join probe read completion; "
                 << "cleanup will synchronize the stream instead: " << e.what();
  }
}

void CudfHashJoinProbe::waitForReadCompletion() {
  for (auto& readStream : readStreams_) {
    if (readStream.pending) {
      readStream.stream.sync();
    } else {
      readStream.completion->synchronize();
    }
  }
  readStreams_.clear();
}

void CudfHashJoinProbe::doClose() {
  Operator::close();
  waitForReadCompletion();
  // Drop deferred output before the state it indexes into is released.
  probeProgress_.reset();
  pendingIndices_ = {};
  outputQueue_ = {};
  input_.reset();
  filterEvaluator_.reset();
  scalars_.clear();
  tree_ = {};
}

void CudfHashJoinBridge::setHashTable(
    std::optional<CudfHashJoinBridge::hash_type> hashObject) {
  if (CudfConfig::getInstance().debugEnabled) {
    VLOG(2) << "Calling CudfHashJoinBridge::setHashTable";
  }
  std::vector<ContinuePromise> promises;
  {
    std::lock_guard<std::mutex> l(mutex_);
    VELOX_CHECK(
        !hashObject_.has_value(),
        "CudfHashJoinBridge already has a hash table");
    hashObject_ = std::move(hashObject);
    promises = std::move(promises_);
  }
  notify(std::move(promises));
}

std::optional<CudfHashJoinBridge::hash_type> CudfHashJoinBridge::hashOrFuture(
    ContinueFuture* future) {
  if (CudfConfig::getInstance().debugEnabled) {
    VLOG(2) << "Calling CudfHashJoinBridge::hashOrFuture";
  }
  std::lock_guard<std::mutex> l(mutex_);
  if (hashObject_.has_value()) {
    return hashObject_;
  }
  if (CudfConfig::getInstance().debugEnabled) {
    VLOG(2) << "Calling CudfHashJoinBridge::hashOrFuture constructing promise";
  }
  promises_.emplace_back("CudfHashJoinBridge::hashOrFuture");
  if (CudfConfig::getInstance().debugEnabled) {
    VLOG(2) << "Calling CudfHashJoinBridge::hashOrFuture getSemiFuture";
  }
  *future = promises_.back().getSemiFuture();
  if (CudfConfig::getInstance().debugEnabled) {
    VLOG(2) << "Calling CudfHashJoinBridge::hashOrFuture returning nullopt";
  }
  return std::nullopt;
}

void CudfHashJoinBridge::setBuildStream(cuda::stream_ref buildStream) {
  std::lock_guard<std::mutex> l(mutex_);
  buildStream_ = buildStream;
}

std::optional<cuda::stream_ref> CudfHashJoinBridge::getBuildStream() {
  std::lock_guard<std::mutex> l(mutex_);
  return buildStream_;
}

void CudfHashJoinBridge::setBuildReadyEvent(
    std::shared_ptr<CudaEvent> buildReadyEvent) {
  std::lock_guard<std::mutex> l(mutex_);
  buildReadyEvent_ = std::move(buildReadyEvent);
}

std::shared_ptr<CudaEvent> CudfHashJoinBridge::getBuildReadyEvent() {
  std::lock_guard<std::mutex> l(mutex_);
  return buildReadyEvent_;
}

CudfHashJoinBuild::CudfHashJoinBuild(
    int32_t operatorId,
    exec::DriverCtx* driverCtx,
    std::shared_ptr<const core::HashJoinNode> joinNode)
    // TODO check outputType should be set or not?
    : CudfJoinBuild(
          operatorId,
          driverCtx,
          joinNode,
          "CudfHashJoinBuild",
          NvtxMethodFlag::kAll),
      joinNode_(joinNode) {
  const auto& buildType = joinNode_->sources()[1]->outputType();
  for (const auto& key : joinNode_->rightKeys()) {
    buildKeyIndices_.push_back(
        static_cast<cudf::size_type>(buildType->getChildIdx(key->name())));
  }
  dropNullKeyRows_ = CudfConfig::getInstance().joinBuildDropNullKeys &&
      nullBuildKeysAreDead(*joinNode_);
}

namespace {

// The rows of 'table' with a NULL in one of the 'keys' columns. One key's
// count is stored with the column; several keys need the union of the masks.
cudf::size_type countNullKeyRows(
    const cudf::table_view& table,
    const std::vector<cudf::size_type>& keys,
    cuda::stream_ref stream) {
  if (keys.empty() || table.num_rows() == 0) {
    return 0;
  }
  if (keys.size() == 1) {
    return table.column(keys[0]).null_count();
  }
  const bool anyNulls = std::ranges::any_of(keys, [&](cudf::size_type key) {
    return table.column(key).has_nulls();
  });
  if (!anyNulls) {
    return 0;
  }
  auto [mask, nullCount] = cudf::bitmask_and(
      table.select(keys),
      stream,
      cudf::memory_resources{get_temp_mr(), get_temp_mr()});
  return nullCount;
}

} // namespace

bool nullBuildKeysAreDead(const core::HashJoinNode& joinNode) {
  // A null-aware join reads whether the build side had a NULL key off the
  // build table, a join whose keys compare NULL as a value matches on it, and
  // a right or full join outputs the unmatched build rows.
  if (joinNode.isNullAware() || joinNode.isNullAsValue()) {
    return false;
  }
  switch (joinNode.joinType()) {
    case core::JoinType::kInner:
    case core::JoinType::kLeft:
    case core::JoinType::kLeftSemiFilter:
    case core::JoinType::kLeftSemiProject:
    case core::JoinType::kRightSemiFilter:
    case core::JoinType::kAnti:
      return true;
    default:
      return false;
  }
}

bool nullProbeKeysAreDead(const core::HashJoinNode& joinNode) {
  if (joinNode.isNullAware() || joinNode.isNullAsValue()) {
    return false;
  }
  return joinNode.isInnerJoin() || joinNode.isLeftSemiFilterJoin();
}

namespace {

// A plan node that takes the rows of another one as its source
// 'sourceIndex'.
struct RowConsumerEdge {
  const core::PlanNode* node;
  size_t sourceIndex;
};

// Appends every node under 'node' (itself included) that has 'targetId'
// among its sources.
void collectRowConsumers(
    const core::PlanNode& node,
    const core::PlanNodeId& targetId,
    std::vector<RowConsumerEdge>& consumers) {
  const auto& sources = node.sources();
  for (size_t i = 0; i < sources.size(); ++i) {
    if (sources[i] == nullptr) {
      continue;
    }
    if (sources[i]->id() == targetId) {
      consumers.push_back({&node, i});
    }
    collectRowConsumers(*sources[i], targetId, consumers);
  }
}

// Rewrites 'producerChannels', which gives the producer column behind each
// column of 'inputType', to the output columns of 'project'. Returns false
// when a projection is anything but a plain column of the input: the rows
// must reach the join untouched by an expression that sees them.
bool mapThroughProjection(
    const core::ProjectNode& project,
    const RowType& inputType,
    std::vector<column_index_t>& producerChannels) {
  std::vector<column_index_t> projected;
  projected.reserve(project.projections().size());
  for (const auto& projection : project.projections()) {
    const auto* field =
        dynamic_cast<const core::FieldAccessTypedExpr*>(projection.get());
    if (field == nullptr || !field->isInputColumn()) {
      return false;
    }
    const auto inputChannel = inputType.getChildIdxIfExists(field->name());
    if (!inputChannel.has_value()) {
      return false;
    }
    projected.push_back(producerChannels[inputChannel.value()]);
  }
  producerChannels = std::move(projected);
  return true;
}

} // namespace

std::optional<DeadNullJoinKeys> findDeadNullJoinKeys(
    const core::PlanNodePtr& planRoot,
    const core::PlanNodeId& producerId) {
  if (planRoot == nullptr) {
    return std::nullopt;
  }
  DeadNullJoinKeys result;
  // The producer column behind each output column of the node the walk is
  // at; the identity at the producer itself.
  std::vector<column_index_t> producerChannels;
  auto currentId = producerId;
  for (bool atProducer = true;; atProducer = false) {
    std::vector<RowConsumerEdge> consumers;
    collectRowConsumers(*planRoot, currentId, consumers);
    // No consumer: the rows leave the plan. Several: the rows (or a second
    // node of the same id) also go somewhere this walk does not follow.
    if (consumers.size() != 1) {
      return std::nullopt;
    }
    const auto* consumer = consumers[0].node;
    const auto sourceIndex = consumers[0].sourceIndex;
    const auto& currentType = consumer->sources()[sourceIndex]->outputType();
    if (atProducer) {
      result.consumerNodeId = consumer->id();
      producerChannels.resize(currentType->size());
      std::iota(
          producerChannels.begin(), producerChannels.end(), column_index_t{0});
    }

    if (const auto* join = dynamic_cast<const core::HashJoinNode*>(consumer)) {
      if (sourceIndex > 1) {
        return std::nullopt;
      }
      result.buildSide = sourceIndex == 1;
      if (result.buildSide ? !nullBuildKeysAreDead(*join)
                           : !nullProbeKeysAreDead(*join)) {
        return std::nullopt;
      }
      const auto& keys =
          result.buildSide ? join->rightKeys() : join->leftKeys();
      for (const auto& key : keys) {
        if (!key->isInputColumn()) {
          return std::nullopt;
        }
        const auto keyChannel = currentType->getChildIdxIfExists(key->name());
        if (!keyChannel.has_value()) {
          return std::nullopt;
        }
        const auto producerChannel = producerChannels[keyChannel.value()];
        if (std::find(
                result.keyChannels.begin(),
                result.keyChannels.end(),
                producerChannel) == result.keyChannels.end()) {
          result.keyChannels.push_back(producerChannel);
        }
      }
      if (result.keyChannels.empty()) {
        return std::nullopt;
      }
      result.joinNodeId = join->id();
      return result;
    }

    if (const auto* project =
            dynamic_cast<const core::ProjectNode*>(consumer)) {
      if (!mapThroughProjection(*project, *currentType, producerChannels)) {
        return std::nullopt;
      }
    } else if (dynamic_cast<const core::LocalPartitionNode*>(consumer) ==
               nullptr) {
      // A local partition hands every row of every source on with the
      // source's columns; nothing else is known to.
      return std::nullopt;
    }
    currentId = consumer->id();
  }
}

CudfVectorPtr CudfHashJoinBuild::prepareInput(CudfVectorPtr input) {
  const auto tableView = input->getTableView();
  const auto numNullKeyRows =
      countNullKeyRows(tableView, buildKeyIndices_, input->stream());
  if (numNullKeyRows == 0) {
    return input;
  }
  {
    auto lockedStats = stats_.wlock();
    lockedStats->numNullKeys += numNullKeyRows;
  }
  if (!dropNullKeyRows_) {
    return input;
  }
  // Keys compare as unequal when NULL, so these rows only take device memory
  // and build time: a join key that is mostly NULL otherwise puts every one
  // of its rows into the build table of the one task its hash selects.
  if (numNullKeyRows == tableView.num_rows()) {
    return nullptr;
  }
  auto stream = input->stream();
  auto kept =
      cudf::drop_nulls(tableView, buildKeyIndices_, stream, get_output_mr());
  const auto numRows = kept->num_rows();
  return std::make_shared<CudfVector>(
      input->pool(),
      input->type(),
      numRows,
      std::move(kept),
      stream);
}

void CudfHashJoinBuild::buildAndPublish(std::vector<CudfVectorPtr> inputs) {
  if (CudfConfig::getInstance().debugEnabled) {
    VLOG(1) << "CudfHashJoinBuild: build batches count: " << inputs.size();
    if (!inputs.empty()) {
      VLOG(1) << "Build batches number of columns: "
              << inputs[0]->getTableView().num_columns();
    }
    for (auto i = 0; i < inputs.size(); i++) {
      VLOG(1) << "Build batch " << i
              << ": number of rows: " << inputs[i]->getTableView().num_rows();
    }
  }

  auto stream = cudfGlobalStreamPool().get_stream();
  // Using output_mr here to allow spilling queued up large tables
  auto tbls = getConcatenatedTableBatched(
      std::move(inputs),
      joinNode_->sources()[1]->outputType(),
      stream,
      get_output_mr());

  for (auto const& tbl : tbls) {
    VELOX_CHECK_NOT_NULL(tbl);
  }
  if (CudfConfig::getInstance().debugEnabled && !tbls.empty()) {
    VLOG(1) << "Build table number of columns: " << tbls[0]->num_columns();
    for (auto i = 0; i < tbls.size(); i++) {
      VLOG(1) << "Build table " << i
              << ": number of rows: " << tbls[i]->num_rows();
    }
  }

  const auto& buildKeyIndices = buildKeyIndices_;

  // Construct hash_join object for join types that use hb->inner_join() or
  // hb->left_join(). Semi filter and anti joins use standalone cudf functions
  // (e.g., mixed_left_semi_join, filtered_join) that build hash tables
  // internally, so they don't need this.
  bool buildHashJoin =
      (joinNode_->isInnerJoin() || joinNode_->isLeftJoin() ||
       joinNode_->isRightJoin() || joinNode_->isFullJoin() ||
       joinNode_->isLeftSemiProjectJoin());

  std::vector<std::shared_ptr<cudf::hash_join>> hashObjects;
  for (auto i = 0; i < tbls.size(); i++) {
    hashObjects.push_back(
        (buildHashJoin) ? std::make_shared<cudf::hash_join>(
                              tbls[i]->view().select(buildKeyIndices),
                              cudf::null_equality::UNEQUAL,
                              stream,
                              get_temp_mr())
                        : nullptr);
    if (buildHashJoin) {
      VELOX_CHECK_NOT_NULL(hashObjects.back());
    }
    if (CudfConfig::getInstance().debugEnabled) {
      if (hashObjects.back() != nullptr) {
        VLOG(2) << "hashObject " << i << " is not nullptr "
                << hashObjects.back().get() << "\n";
      } else {
        VLOG(2) << "hashObject " << i << " is *** nullptr\n";
      }
    }
  }

  auto buildReadyEvent = std::make_shared<CudaEvent>(cudaEventDisableTiming);
  buildReadyEvent->recordFrom(stream);

  std::vector<std::shared_ptr<cudf::table>> shared_tbls;
  for (auto& tbl : tbls) {
    shared_tbls.push_back(std::move(tbl));
  }
  // set hash table to CudfHashJoinBridge
  auto joinBridge = operatorCtx_->task()->getCustomJoinBridge(
      operatorCtx_->driverCtx()->splitGroupId, planNodeId());
  auto cudfHashJoinBridge =
      std::dynamic_pointer_cast<CudfHashJoinBridge>(joinBridge);

  cudfHashJoinBridge->setBuildStream(stream);
  cudfHashJoinBridge->setBuildReadyEvent(std::move(buildReadyEvent));
  cudfHashJoinBridge->setHashTable(
      std::make_optional(
          std::make_pair(std::move(shared_tbls), std::move(hashObjects))));
}

CudfHashJoinProbe::CudfHashJoinProbe(
    int32_t operatorId,
    exec::DriverCtx* driverCtx,
    std::shared_ptr<const core::HashJoinNode> joinNode)
    : CudfOperatorBase(
          operatorId,
          driverCtx,
          joinNode->outputType(),
          joinNode->id(),
          "CudfHashJoinProbe",
          nvtx3::rgb{0, 128, 128}, // Teal
          NvtxMethodFlag::kAll,
          std::nullopt, // spillConfig
          joinNode),
      joinNode_(joinNode),
      probeType_(joinNode_->sources()[0]->outputType()),
      buildType_(joinNode_->sources()[1]->outputType()),
      cudaEvent_(std::make_unique<CudaEvent>(cudaEventDisableTiming)) {
  auto const& leftKeys = joinNode_->leftKeys(); // probe keys
  auto const& rightKeys = joinNode_->rightKeys(); // build keys

  if (CudfConfig::getInstance().debugEnabled) {
    for (int i = 0; i < probeType_->names().size(); i++) {
      VLOG(1) << "Left column " << i << ": " << probeType_->names()[i];
    }

    for (int i = 0; i < buildType_->names().size(); i++) {
      VLOG(1) << "Right column " << i << ": " << buildType_->names()[i];
    }

    for (int i = 0; i < leftKeys.size(); i++) {
      VLOG(1) << "Left key " << i << ": " << leftKeys[i]->name() << " "
              << leftKeys[i]->type()->kind();
    }

    for (int i = 0; i < rightKeys.size(); i++) {
      VLOG(1) << "Right key " << i << ": " << rightKeys[i]->name() << " "
              << rightKeys[i]->type()->kind();
    }
  }

  auto const probeTableNumColumns = probeType_->size();
  leftKeyIndices_ = std::vector<cudf::size_type>(leftKeys.size());
  for (size_t i = 0; i < leftKeyIndices_.size(); i++) {
    leftKeyIndices_[i] = static_cast<cudf::size_type>(
        probeType_->getChildIdx(leftKeys[i]->name()));
    VELOX_CHECK_LT(leftKeyIndices_[i], probeTableNumColumns);
  }
  auto const buildTableNumColumns = buildType_->size();
  rightKeyIndices_ = std::vector<cudf::size_type>(rightKeys.size());
  for (size_t i = 0; i < rightKeyIndices_.size(); i++) {
    rightKeyIndices_[i] = static_cast<cudf::size_type>(
        buildType_->getChildIdx(rightKeys[i]->name()));
    VELOX_CHECK_LT(rightKeyIndices_[i], buildTableNumColumns);
  }

  auto outputType = joinNode_->outputType();
  if (CudfConfig::getInstance().debugEnabled) {
    for (std::size_t i = 0; i < outputType->size(); ++i) {
      VLOG(1) << "Output column " << i << ": " << outputType->nameOf(i);
    }
  }
  outputLayout_ = CudfJoinOutputLayout(
      probeType_, buildType_, outputType, joinNode_->joinType());

  if (CudfConfig::getInstance().debugEnabled) {
    for (std::size_t i = 0; i < outputLayout_.probeColumnIndices().size();
         i++) {
      VLOG(1) << "Left index to gather " << i << ": "
              << outputLayout_.probeColumnIndices()[i];
    }

    for (std::size_t i = 0; i < outputLayout_.buildColumnIndices().size();
         i++) {
      VLOG(1) << "Right index to gather " << i << ": "
              << outputLayout_.buildColumnIndices()[i];
    }
  }
}

void CudfHashJoinProbe::waitForBuildReady(cuda::stream_ref stream) {
  if (buildReadyEvent_ != nullptr) {
    buildReadyEvent_->waitOn(stream);
  }
}

void CudfHashJoinProbe::initialize() {
  Operator::initialize();

  if (!joinNode_->filter()) {
    return;
  }

  auto* const pool = operatorCtx_->pool();
  auto* const queryCtx = operatorCtx_->execCtx()->queryCtx();
  const auto& config = queryCtx->queryConfig();

  // Optimize once so the filter evaluator and the two-table AST tree see the
  // same constant-folded form.
  const auto optimizedFilter =
      optimizeForCudf(joinNode_->filter(), queryCtx, pool);

  // Disable AST-based filtering (and force precomputation) if the filter
  // expression contains a type the AST/JIT evaluator can't handle, using the
  // same shallow check applied during regular expression evaluation.
  if (containsAstUnsupportedType(optimizedFilter)) {
    useAstFilter_ = false;
  }

  // Validate AST filtering for this join type now to avoid run-time error.
  if (joinNode_->isRightSemiFilterJoin() || joinNode_->isLeftSemiFilterJoin() ||
      joinNode_->isAntiJoin()) {
    VELOX_CHECK(
        useAstFilter_,
        "AST expression evaluation must be enabled for semi-filter and anti joins.");
  }

  // Create a reusable evaluator for the filter column. This is expensive to
  // build, and the expression + input schema are stable for the lifetime of
  // the operator instance.
  std::vector<velox::RowTypePtr> filterRowTypes{probeType_, buildType_};
  filterEvaluator_ = createCudfExpression(
      optimizedFilter,
      facebook::velox::type::concatRowTypes(filterRowTypes),
      pool,
      config);

  // Check if the filter expression spans both join sides (e.g., switch
  // expressions referencing columns from both probe and build). If so, we
  // cannot use AST-based filtering and must fall back to filterEvaluator_.
  if (hasNonAstSubexprSpanningBothSides(
          optimizedFilter, probeType_, buildType_)) {
    VLOG(1) << "Filter expression spans both join sides, using "
               "filterEvaluator_ instead of AST";
    useAstFilter_ = false;
    return;
  }

  // We don't need to get tables that contain conditional comparison columns
  // We'll pass the entire table. The ast will handle finding the required
  // columns. This is required because we build the ast with whole row schema
  // and the column locations in that schema translate to column locations
  // in whole tables

  if (useAstFilter_) {
    // create ast tree
    if (joinNode_->isRightJoin() || joinNode_->isRightSemiFilterJoin()) {
      createAstTree(
          optimizedFilter,
          tree_,
          scalars_,
          buildType_,
          probeType_,
          rightPrecomputeInstructions_,
          leftPrecomputeInstructions_,
          pool,
          config);
    } else {
      createAstTree(
          optimizedFilter,
          tree_,
          scalars_,
          probeType_,
          buildType_,
          leftPrecomputeInstructions_,
          rightPrecomputeInstructions_,
          pool,
          config);
    }
  }
}

bool CudfHashJoinProbe::needsInput() const {
  if (joinNode_->isRightSemiFilterJoin()) {
    return !noMoreInput_;
  }
  return !noMoreInput_ && !finished_ && input_ == nullptr &&
      outputQueue_.empty() && pendingIndices_.empty() &&
      probeProgress_ == nullptr;
}

void CudfHashJoinProbe::doAddInput(RowVectorPtr input) {
  if (skipInput_) {
    VELOX_CHECK_NULL(input_);
    return;
  }
  auto cudfInput = std::dynamic_pointer_cast<CudfVector>(input);
  VELOX_CHECK_NOT_NULL(cudfInput);
  // The statistic counts the rows with a NULL join key. A single key's count
  // is stored with the column; several keys cost a kernel and a read-back per
  // batch, which the statistic is not worth.
  if (leftKeyIndices_.size() == 1 && cudfInput->size() > 0) {
    const auto numNullKeyRows =
        cudfInput->getTableView().column(leftKeyIndices_[0]).null_count();
    if (numNullKeyRows > 0) {
      auto lockedStats = stats_.wlock();
      lockedStats->numNullKeys += numNullKeyRows;
    }
  }
  if (joinNode_->isRightSemiFilterJoin()) {
    // Queue inputs and process all at once
    if (input->size() > 0) {
      inputs_.push_back(std::move(cudfInput));
    }
    return;
  }

  if (input->size() > 0) {
    input_ = std::move(input);
  }
}

void CudfHashJoinProbe::doNoMoreInput() {
  Operator::noMoreInput();
  if (!joinNode_->isRightJoin() && !joinNode_->isRightSemiFilterJoin() &&
      !joinNode_->isFullJoin()) {
    return;
  }
  std::vector<ContinuePromise> promises;
  std::vector<std::shared_ptr<exec::Operator>> peerOperators;
  // Only last driver collects all answers
  if (!operatorCtx_->allPeersArrived(&future_, promises, peerOperators)) {
    return;
  }

  SCOPE_EXIT {
    // Realize the promises so that the other Drivers (which were not
    // the last to finish) can continue from the barrier and finish.
    peerOperators.clear();
    for (auto& promise : promises) {
      promise.setValue();
    }
  };

  if (joinNode_->isRightJoin() || joinNode_->isFullJoin()) {
    isLastDriver_ = true;
    if (hashObject_.has_value()) {
      auto stream = cudfGlobalStreamPool().get_stream();

      // The allPeersArrived barrier above synchronizes CPU threads, but not
      // GPU streams. A driver's CPU thread may return from getOutput() while
      // its GPU work (updating rightMatchedFlags_) is still in flight.
      // join_streams establishes GPU-side ordering so that all probe stream
      // operations complete before the BITWISE_OR reads below.
      // Drivers without lastProbeStream_ (no probe batches) are skipped:
      // their flags are all-false from host-synchronized init with no pending
      // GPU work.
      std::vector<cuda::stream_ref> inputStreams;
      if (lastProbeStream_.has_value()) {
        inputStreams.push_back(lastProbeStream_.value());
      }
      for (const auto& peer : peerOperators) {
        auto* probe = peer->as<CudfHashJoinProbe>();
        if (probe != nullptr && probe->lastProbeStream_.has_value()) {
          inputStreams.push_back(probe->lastProbeStream_.value());
        }
      }
      if (!inputStreams.empty()) {
        cudf::detail::join_streams(inputStreams, stream);
      }

      for (const auto& peer : peerOperators) {
        auto* probe = peer->as<CudfHashJoinProbe>();
        if (probe == nullptr) {
          continue;
        }
        // Combine flags per partition using cuDF bitwise OR
        // DM: This needs a relook. This is for when build side exceeds cudf
        // size_type limits. In case of multiple right side chunks, I'm not sure
        // if partitions to combine are in the same place p
        for (size_t p = 0; p < rightMatchedFlags_.size(); ++p) {
          auto or_result = cudf::binary_operation(
              rightMatchedFlags_[p]->view(),
              probe->rightMatchedFlags_[p]->view(),
              cudf::binary_operator::BITWISE_OR,
              cudf::data_type{cudf::type_id::BOOL8},
              stream,
              get_temp_mr());
          // binary_operation is async on `stream`; the old column destructs via
          // cudaFreeAsync on its allocation stream (not `stream`), so the free
          // can race the kernel. Drain `stream` before the move-assign.
          stream.sync();
          rightMatchedFlags_[p] = std::move(or_result);
        }
      }
      stream.sync();
    }
    return;
  }

  // Handling RightSemiFilterJoin
  // Collect results from peers
  for (const auto& peer : peerOperators) {
    auto* probe = peer->as<CudfHashJoinProbe>();
    VELOX_CHECK_NOT_NULL(probe);
    inputs_.insert(inputs_.end(), probe->inputs_.begin(), probe->inputs_.end());
  }

  auto stream = cudfGlobalStreamPool().get_stream();
  // Using output_mr here to allow spilling queued up large tables
  auto tbl = getConcatenatedTable(
      std::exchange(inputs_, {}), probeType_, stream, get_output_mr());

  VELOX_CHECK_NOT_NULL(tbl);

  if (CudfConfig::getInstance().debugEnabled) {
    VLOG(1) << "Probe table number of columns: " << tbl->num_columns();
    VLOG(1) << "Probe table number of rows: " << tbl->num_rows();
  }

  // Store the concatenated table in input_
  input_ = std::make_shared<CudfVector>(
      operatorCtx_->pool(),
      probeType_,
      tbl->num_rows(),
      std::move(tbl),
      stream);
}

CudfHashJoinProbe::JoinOutput CudfHashJoinProbe::unfilteredOutput(
    cudf::table_view leftTableView,
    cudf::column_view leftIndicesCol,
    cudf::table_view rightTableView,
    cudf::column_view rightIndicesCol,
    cuda::stream_ref stream) {
  std::vector<std::unique_ptr<cudf::column>> joinedCols;
  auto const numRows = static_cast<vector_size_t>(
      std::max(leftIndicesCol.size(), rightIndicesCol.size()));
  auto leftInput = leftTableView.select(outputLayout_.probeColumnIndices());
  auto rightInput = rightTableView.select(outputLayout_.buildColumnIndices());
  auto leftResult = cudf::gather(
      leftInput,
      leftIndicesCol,
      oobPolicy,
      stream,
      cudf::memory_resources{get_output_mr(), get_temp_mr()});
  auto rightResult = cudf::gather(
      rightInput,
      rightIndicesCol,
      oobPolicy,
      stream,
      cudf::memory_resources{get_output_mr(), get_temp_mr()});

  if (CudfConfig::getInstance().debugEnabled) {
    VLOG(1) << "Left result number of columns: " << leftResult->num_columns();
    VLOG(1) << "Right result number of columns: " << rightResult->num_columns();
  }

  auto leftCols = leftResult->release();
  auto rightCols = rightResult->release();
  joinedCols.resize(outputType_->names().size());
  outputLayout_.scatterGatheredProbeColumns(joinedCols, leftCols);
  outputLayout_.scatterGatheredBuildColumns(joinedCols, rightCols);
  if (buildStream_.has_value()) {
    // Ensure deallocation of build table happens after probe gathers
    cudaEvent_->recordFrom(stream).waitOn(buildStream_.value());
  }
  stream.sync();
  return {std::make_unique<cudf::table>(std::move(joinedCols)), numRows};
}

CudfHashJoinProbe::JoinOutput CudfHashJoinProbe::filteredOutput(
    cudf::table_view leftTableView,
    cudf::column_view leftIndicesCol,
    cudf::table_view rightTableView,
    cudf::column_view rightIndicesCol,
    std::function<std::vector<std::unique_ptr<cudf::column>>(
        std::vector<std::unique_ptr<cudf::column>>&&,
        cudf::column_view)> func,
    cuda::stream_ref stream) {
  auto leftResult = cudf::gather(
      leftTableView,
      leftIndicesCol,
      oobPolicy,
      stream,
      cudf::memory_resources{get_output_mr(), get_temp_mr()});
  auto rightResult = cudf::gather(
      rightTableView,
      rightIndicesCol,
      oobPolicy,
      stream,
      cudf::memory_resources{get_output_mr(), get_temp_mr()});
  auto leftColsSize = leftResult->num_columns();
  auto rightColsSize = rightResult->num_columns();

  std::vector<std::unique_ptr<cudf::column>> joinedCols = leftResult->release();
  auto rightCols = rightResult->release();
  joinedCols.insert(
      joinedCols.end(),
      std::make_move_iterator(rightCols.begin()),
      std::make_move_iterator(rightCols.end()));

  VELOX_CHECK_NOT_NULL(
      filterEvaluator_,
      "Join filter evaluator must be initialized before filteredOutput()");
  std::vector<cudf::column_view> joinedColViews;
  joinedColViews.reserve(joinedCols.size());
  for (const auto& col : joinedCols) {
    joinedColViews.push_back(col->view());
  }
  auto filterColumns =
      filterEvaluator_->eval(joinedColViews, stream, get_output_mr());
  auto filterColumn = asView(filterColumns);

  joinedCols = func(std::move(joinedCols), filterColumn);
  auto const numRows = filteredOutputNumRows(
      outputType_->size() == 0,
      filterColumn,
      joinedCols,
      stream,
      get_temp_mr());

  auto filteredjoinedCols =
      std::vector<std::unique_ptr<cudf::column>>(outputType_->names().size());
  outputLayout_.scatterProbeInputColumns(filteredjoinedCols, joinedCols, 0);
  outputLayout_.scatterBuildInputColumns(
      filteredjoinedCols, joinedCols, leftColsSize);
  joinedCols = std::move(filteredjoinedCols);
  if (buildStream_.has_value()) {
    // Ensure any deallocation of join indices is ordered wrt probe gathers
    cudaEvent_->recordFrom(stream).waitOn(buildStream_.value());
  }
  stream.sync();
  return {std::make_unique<cudf::table>(std::move(joinedCols)), numRows};
}

void CudfHashJoinProbe::enqueuePendingIndices(
    std::unique_ptr<rmm::device_uvector<cudf::size_type>> leftIndices,
    std::unique_ptr<rmm::device_uvector<cudf::size_type>> rightIndices,
    size_t buildChunkIndex) {
  VELOX_CHECK_EQ(leftIndices->size(), rightIndices->size());
  if (leftIndices->size() == 0) {
    return;
  }
  pendingIndices_.push(
      {std::move(leftIndices), std::move(rightIndices), 0, buildChunkIndex});
}

void CudfHashJoinProbe::enqueueOutput(
    JoinOutput output,
    cuda::stream_ref stream) {
  if (output.numRows == 0) {
    return;
  }
  outputQueue_.push(
      std::make_shared<CudfVector>(
          pool(),
          outputType_,
          output.numRows,
          std::move(output.table),
          stream));
}

RowVectorPtr CudfHashJoinProbe::popOutput() {
  if (outputQueue_.empty()) {
    return nullptr;
  }
  auto output = std::move(outputQueue_.front());
  outputQueue_.pop();
  return output;
}

void CudfHashJoinProbe::updateRightMatchedFlags(
    size_t chunkIndex,
    cudf::column_view rightIndicesCol,
    cuda::stream_ref stream) {
  if (rightIndicesCol.size() == 0) {
    return;
  }
  // Scatter 'true' at the matched build rows. The cost is proportional to the
  // pairs of this range, where probing every build row against the range
  // would repeat the whole build table for each of the many ranges a large
  // probe batch is now joined in. cudf::scatter leaves duplicate map entries
  // undefined, hence the distinct over the indices first.
  auto distinctIndices = cudf::distinct(
      cudf::table_view{{rightIndicesCol}},
      {0},
      cudf::duplicate_keep_option::KEEP_ANY,
      cudf::null_equality::EQUAL,
      cudf::nan_equality::ALL_EQUAL,
      stream,
      get_temp_mr());
  auto trueScalar =
      cudf::numeric_scalar<bool>(true, true, stream, get_temp_mr());
  auto updatedFlags = cudf::scatter(
      std::vector<std::reference_wrapper<cudf::scalar const>>{
          std::cref(static_cast<cudf::scalar const&>(trueScalar))},
      distinctIndices->view().column(0),
      cudf::table_view{{rightMatchedFlags_[chunkIndex]->view()}},
      stream,
      get_temp_mr());
  // scatter is async on `stream`; the old column destructs via cudaFreeAsync
  // on its allocation stream (not `stream`), so the free can race the kernel.
  // Drain `stream` before the move-assign.
  stream.sync();
  rightMatchedFlags_[chunkIndex] = std::move(updatedFlags->release()[0]);
}

void CudfHashJoinProbe::filterAndEnqueueAstIndices(
    cudf::table_view extendedLeftView,
    size_t rightTableIndex,
    rmm::device_uvector<cudf::size_type>& leftJoinIndices,
    rmm::device_uvector<cudf::size_type>& rightJoinIndices,
    cudf::join_kind joinKind,
    cuda::stream_ref stream,
    const std::function<void(cudf::column_view, cudf::column_view)>&
        onFilteredIndices) {
  VELOX_CHECK_EQ(leftJoinIndices.size(), rightJoinIndices.size());

  auto& rightTables = hashObject_.value().first;
  auto rightTableView = rightTables[rightTableIndex]->view();
  // Use cached precomputed columns for right (build) table
  cudf::table_view extendedRightView = !rightPrecomputeInstructions_.empty()
      ? cachedExtendedRightViews_[rightTableIndex]
      : rightTableView;

  // Filter in sub-ranges so that neither the filter's working set nor a
  // pending entry's gather ever has to address more than maxBatchRows() pairs.
  auto const maxRows = maxBatchRows();
  auto const totalRows = leftJoinIndices.size();
  for (size_t offset = 0; offset < totalRows; offset += maxRows) {
    auto const chunkSize = std::min(maxRows, totalRows - offset);
    auto leftChunk = cudf::device_span<cudf::size_type const>{
        leftJoinIndices.data() + offset, chunkSize};
    auto rightChunk = cudf::device_span<cudf::size_type const>{
        rightJoinIndices.data() + offset, chunkSize};

    auto [filteredLeft, filteredRight] = cudf::filter_join_indices(
        extendedLeftView,
        extendedRightView,
        leftChunk,
        rightChunk,
        tree_.back(),
        joinKind,
        std::nullopt,
        stream,
        get_temp_mr());
    if (filteredLeft->size() == 0) {
      continue;
    }

    if (onFilteredIndices) {
      auto filteredLeftCol = cudf::column_view{
          cudf::device_span<cudf::size_type const>{*filteredLeft}};
      auto filteredRightCol = cudf::column_view{
          cudf::device_span<cudf::size_type const>{*filteredRight}};
      onFilteredIndices(filteredLeftCol, filteredRightCol);
    }
    enqueuePendingIndices(
        std::move(filteredLeft), std::move(filteredRight), rightTableIndex);
  }
}

void CudfHashJoinProbe::gatherFilterAndEnqueue(
    cudf::table_view leftTableView,
    cudf::table_view rightTableView,
    rmm::device_uvector<cudf::size_type>& leftJoinIndices,
    rmm::device_uvector<cudf::size_type>& rightJoinIndices,
    cuda::stream_ref stream,
    const std::function<void(cudf::column_view, cudf::column_view)>&
        onFilteredIndices) {
  VELOX_CHECK_EQ(leftJoinIndices.size(), rightJoinIndices.size());

  // The non-AST filter needs the joined rows materialized, so gather and
  // filter in sub-ranges of at most filterChunkRows_ pairs (every column of
  // both sides within the output byte budget) and queue each surviving
  // sub-range as its own output batch.
  auto const maxRows = filterChunkRows_ > 0 ? filterChunkRows_ : maxBatchRows();
  auto const totalRows = leftJoinIndices.size();
  for (size_t offset = 0; offset < totalRows; offset += maxRows) {
    auto const chunkSize = std::min(maxRows, totalRows - offset);
    auto leftChunk = cudf::device_span<cudf::size_type const>{
        leftJoinIndices.data() + offset, chunkSize};
    auto rightChunk = cudf::device_span<cudf::size_type const>{
        rightJoinIndices.data() + offset, chunkSize};
    auto leftIndicesCol = cudf::column_view{leftChunk};
    auto rightIndicesCol = cudf::column_view{rightChunk};

    auto filterFunc =
        [stream, leftChunk, rightChunk, &onFilteredIndices](
            std::vector<std::unique_ptr<cudf::column>>&& joinedCols,
            cudf::column_view filterColumn) {
          auto filterTable =
              std::make_unique<cudf::table>(std::move(joinedCols));
          auto filteredTable = cudf::apply_retention_mask(
              *filterTable, filterColumn, stream, get_output_mr());
          joinedCols = filteredTable->release();

          if (onFilteredIndices) {
            // Reduce both index chunks by the same mask so the caller sees
            // which probe and build rows passed the filter.
            auto leftIdxCol = cudf::column_view{leftChunk};
            auto rightIdxCol = cudf::column_view{rightChunk};
            auto filteredIdxTable = cudf::apply_retention_mask(
                cudf::table_view{
                    std::vector<cudf::column_view>{leftIdxCol, rightIdxCol}},
                filterColumn,
                stream,
                get_temp_mr());
            auto filteredIdxCols = filteredIdxTable->release();
            onFilteredIndices(
                filteredIdxCols[0]->view(), filteredIdxCols[1]->view());
          }

          return std::move(joinedCols);
        };
    enqueueOutput(
        filteredOutput(
            leftTableView,
            leftIndicesCol,
            rightTableView,
            rightIndicesCol,
            filterFunc,
            stream),
        stream);
  }
}

RowVectorPtr CudfHashJoinProbe::gatherPendingBatch(cuda::stream_ref stream) {
  VELOX_CHECK(!pendingIndices_.empty());
  auto cudfInput = std::dynamic_pointer_cast<CudfVector>(input_);
  VELOX_CHECK_NOT_NULL(cudfInput);
  auto const maxRows = outputChunkRows_ > 0 ? outputChunkRows_ : maxBatchRows();
  auto& rightTables = hashObject_.value().first;
  auto leftTableView = cudfInput->getTableView();

  // Gather sub-ranges from the front of pendingIndices_ until the batch is
  // full. Every entry is non-empty, so each iteration consumes at least one
  // pair.
  std::vector<JoinOutput> gathered;
  size_t rows = 0;
  while (!pendingIndices_.empty() && rows < maxRows) {
    auto& entry = pendingIndices_.front();
    auto const chunkSize = std::min(maxRows - rows, entry.remaining());

    auto leftIndicesCol =
        cudf::column_view{cudf::device_span<cudf::size_type const>{
            entry.leftIndices->data() + entry.offset, chunkSize}};
    auto rightIndicesCol =
        cudf::column_view{cudf::device_span<cudf::size_type const>{
            entry.rightIndices->data() + entry.offset, chunkSize}};
    auto rightTableView = rightTables[entry.buildChunkIndex]->view();

    gathered.push_back(unfilteredOutput(
        leftTableView,
        leftIndicesCol,
        rightTableView,
        rightIndicesCol,
        stream));
    rows += chunkSize;
    entry.offset += chunkSize;

    if (entry.remaining() == 0) {
      pendingIndices_.pop();
    }
  }

  // Release the probe input once nothing indexes into it any more: the pairs
  // are drained and no further range of a budgeted probe is due. The gather
  // above is ordered on the input's own stream, so the stream-ordered free is
  // safe. cudfInput must be released first since input_.reset() only
  // decrements the refcount while cudfInput still holds a reference.
  if (pendingIndices_.empty() && probeProgress_ == nullptr) {
    cudfInput.reset();
    input_.reset();
    finished_ =
        noMoreInput_ && !joinNode_->isRightJoin() && !joinNode_->isFullJoin();
  }

  // Sum the logical row counts rather than reading them off the concatenated
  // table, which reports 0 rows for a zero-column output.
  vector_size_t numRows = 0;
  std::vector<std::unique_ptr<cudf::table>> tables;
  tables.reserve(gathered.size());
  for (auto& output : gathered) {
    numRows += output.numRows;
    tables.push_back(std::move(output.table));
  }
  if (numRows == 0) {
    return nullptr;
  }
  auto table = concatenateTables(std::move(tables), stream, get_output_mr());
  return std::make_shared<CudfVector>(
      pool(), outputType_, numRows, std::move(table), stream);
}

void CudfHashJoinProbe::startProbe(
    cudf::table_view leftTableView,
    cuda::stream_ref stream) {
  VELOX_CHECK_NULL(probeProgress_);
  auto& rightTables = hashObject_.value().first;
  probeProgress_ = std::make_unique<ProbeProgress>();
  auto& progress = *probeProgress_;
  progress.leftTableView = leftTableView;
  progress.extendedLeftView = leftTableView;

  // For now, AST support is necessary to filter a full join's output.
  VELOX_NYI_CHECK(
      !joinNode_->isFullJoin() || !joinNode_->filter() || useAstFilter_,
      "Full join requires AST support for filtering");

  // Precompute the probe-side columns of an AST filter once per batch. A right
  // join evaluates its filter with filterEvaluator_ (its AST tree is built
  // build side first), so it has none.
  if (joinNode_->filter() && useAstFilter_ && !joinNode_->isRightJoin() &&
      !leftPrecomputeInstructions_.empty()) {
    auto leftColumnViews = tableViewToColumnViews(leftTableView);
    progress.leftPrecomputed = precomputeSubexpressions(
        leftColumnViews,
        leftPrecomputeInstructions_,
        scalars_,
        probeType_,
        stream);
    progress.extendedLeftView =
        makeExtendedTableView(leftTableView, progress.leftPrecomputed);
  }

  // A left join without filter against a single build table lets the
  // partitioned left join emit the unmatched probe rows. With several build
  // tables a row unmatched in one table may match in another, and with a
  // filter the matches are known only after it, so those track the probe
  // matches and emit the unmatched rows once every range is done.
  progress.useLeftJoinContext = joinNode_->isLeftJoin() &&
      !joinNode_->filter() && rightTables.size() == 1;
  if ((joinNode_->isLeftJoin() && !progress.useLeftJoinContext) ||
      joinNode_->isFullJoin()) {
    progress.probeTracker = std::make_unique<ProbeMatchTracker>(
        leftTableView.num_rows(), stream, get_temp_mr());
  }

  // Size this input's output batches by bytes as well as rows. The non-AST
  // filter materializes every column of both sides, not just the output ones.
  const auto outputBytes = joinOutputBatchBytes();
  const auto maxRows = maxBatchRows();
  auto rightTableView = rightTables[0]->view();
  const auto outputRowBytes = static_cast<size_t>(
      estimateRowBytes(
          leftTableView.select(outputLayout_.probeColumnIndices()), stream) +
      estimateRowBytes(
          rightTableView.select(outputLayout_.buildColumnIndices()), stream));
  outputChunkRows_ =
      std::clamp<size_t>(outputBytes / outputRowBytes, 1, maxRows);
  filterChunkRows_ = outputChunkRows_;
  if (joinNode_->filter() && (!useAstFilter_ || joinNode_->isRightJoin())) {
    const auto filterRowBytes = static_cast<size_t>(
        estimateRowBytes(leftTableView, stream) +
        estimateRowBytes(rightTableView, stream));
    filterChunkRows_ =
        std::clamp<size_t>(outputBytes / filterRowBytes, 1, maxRows);
  }

  prepareBuildTableRanges(0, stream);
}

void CudfHashJoinProbe::prepareBuildTableRanges(
    size_t buildIndex,
    cuda::stream_ref stream) {
  auto& progress = *probeProgress_;
  auto& hb = hashObject_.value().second[buildIndex];
  VELOX_CHECK_NOT_NULL(hb);

  // One count pass over the probe keys. The context views the keys, which
  // input_ keeps alive while the progress exists.
  auto probeKeys = progress.leftTableView.select(leftKeyIndices_);
  auto context = progress.useLeftJoinContext
      ? hb->left_join_match_context(probeKeys, stream, get_temp_mr())
      : hb->inner_join_match_context(probeKeys, stream, get_temp_mr());
  progress.rangeBounds = cutProbeRanges(
      *context._match_counts,
      static_cast<int64_t>(joinMaxPairsPerBatch()),
      stream);
  progress.context =
      std::make_unique<cudf::join_match_context>(std::move(context));
  progress.buildIndex = buildIndex;
  progress.nextRange = 0;
}

void CudfHashJoinProbe::advanceProbe(cuda::stream_ref stream) {
  VELOX_CHECK_NOT_NULL(probeProgress_);
  auto& progress = *probeProgress_;
  auto& rightTables = hashObject_.value().first;
  auto& hbs = hashObject_.value().second;

  while (pendingIndices_.empty() && outputQueue_.empty()) {
    if (progress.nextRange + 1 >= progress.rangeBounds.size()) {
      // Every range of this build table is done: continue with the next
      // table, or complete the batch.
      if (progress.buildIndex + 1 < rightTables.size()) {
        prepareBuildTableRanges(progress.buildIndex + 1, stream);
        continue;
      }
      finishProbe(stream);
      probeProgress_.reset();
      return;
    }

    const auto begin = progress.rangeBounds[progress.nextRange];
    const auto end = progress.rangeBounds[progress.nextRange + 1];
    ++progress.nextRange;

    // The partition context takes ownership of the match context for the
    // call; take it back afterwards for the next range.
    auto& hb = hbs[progress.buildIndex];
    cudf::join_partition_context partition{
        std::move(progress.context), begin, end};
    auto [leftJoinIndices, rightJoinIndices] = progress.useLeftJoinContext
        ? hb->partitioned_left_join(partition, stream, get_temp_mr())
        : hb->partitioned_inner_join(partition, stream, get_temp_mr());
    progress.context = std::move(partition.left_table_context);
    if (leftJoinIndices->size() == 0) {
      continue;
    }

    RangeIndices range{
        std::move(leftJoinIndices),
        std::move(rightJoinIndices),
        progress.buildIndex};
    switch (joinNode_->joinType()) {
      case core::JoinType::kInner:
        innerJoinRange(std::move(range), stream);
        break;
      case core::JoinType::kLeft:
        leftJoinRange(std::move(range), stream);
        break;
      case core::JoinType::kRight:
        rightJoinRange(std::move(range), stream);
        break;
      case core::JoinType::kFull:
        fullJoinRange(std::move(range), stream);
        break;
      default:
        VELOX_UNREACHABLE(
            "Join type is not probed in ranges: {}", joinNode_->joinType());
    }
  }
}

void CudfHashJoinProbe::finishProbe(cuda::stream_ref stream) {
  auto& progress = *probeProgress_;
  if (progress.probeTracker == nullptr) {
    return;
  }
  auto& rightTables = hashObject_.value().first;

  // Emit unmatched probe rows with JoinNoMatch right indices so that gather
  // with NULLIFY produces NULL build columns.
  auto unmatchedIndices =
      progress.probeTracker->getUnmatchedIndices(stream, get_temp_mr());
  const int64_t numUnmatched = unmatchedIndices->size();
  if (numUnmatched == 0) {
    return;
  }

  // Emit unmatched rows directly via unfilteredOutput for two reasons:
  // (1) filter_join_indices(LEFT_JOIN) cannot be used here because it ensures
  //     every row in the left *table* appears at least once. Since our left
  //     indices are a subset of probe rows (only the unmatched ones), LEFT_JOIN
  //     would re-add all the matched probe rows that are absent from this
  //     subset.
  // (2) Using unfilteredOutput is safe because all right indices are
  //     JoinNoMatch. Per filter_join_indices semantics, input pairs with
  //     JoinNoMatch in either position pass through unchanged (the predicate
  //     cannot be evaluated), so filtering would be a no-op anyway.
  // The row count is bounded by the probe input size; the rows go out in
  // output-sized chunks rather than through pendingIndices_.
  const auto chunkRows = static_cast<cudf::size_type>(
      std::min<int64_t>(outputChunkRows_, numUnmatched));
  auto sentinelScalar = cudf::numeric_scalar<cudf::size_type>(
      cudf::JoinNoMatch, true, stream, get_temp_mr());
  auto unmatchedRightIndices = cudf::make_column_from_scalar(
      sentinelScalar, chunkRows, stream, get_temp_mr());
  for (int64_t begin = 0; begin < numUnmatched; begin += chunkRows) {
    const auto end = static_cast<cudf::size_type>(
        std::min<int64_t>(numUnmatched, begin + chunkRows));
    auto unmatchedLeftCol = cudf::slice(
        unmatchedIndices->view(),
        {static_cast<cudf::size_type>(begin), end},
        stream)[0];
    auto unmatchedRightCol = cudf::slice(
        unmatchedRightIndices->view(),
        {0, end - static_cast<cudf::size_type>(begin)},
        stream)[0];
    enqueueOutput(
        unfilteredOutput(
            progress.leftTableView,
            unmatchedLeftCol,
            rightTables[0]->view(),
            unmatchedRightCol,
            stream),
        stream);
  }
}

void CudfHashJoinProbe::innerJoinRange(
    RangeIndices range,
    cuda::stream_ref stream) {
  auto& progress = *probeProgress_;
  if (!joinNode_->filter()) {
    // No filter: enqueue the raw index pairs for lazy gather.
    enqueuePendingIndices(
        std::move(range.leftIndices),
        std::move(range.rightIndices),
        range.buildChunkIndex);
  } else if (useAstFilter_) {
    // AST filter: reduce the index pairs eagerly, then gather lazily.
    filterAndEnqueueAstIndices(
        progress.extendedLeftView,
        range.buildChunkIndex,
        *range.leftIndices,
        *range.rightIndices,
        cudf::join_kind::INNER_JOIN,
        stream);
  } else {
    // Non-AST filter: gather and filter eagerly in bounded chunks.
    auto rightTableView =
        hashObject_.value().first[range.buildChunkIndex]->view();
    gatherFilterAndEnqueue(
        progress.leftTableView,
        rightTableView,
        *range.leftIndices,
        *range.rightIndices,
        stream);
  }
}

void CudfHashJoinProbe::leftJoinRange(
    RangeIndices range,
    cuda::stream_ref stream) {
  auto& progress = *probeProgress_;
  if (progress.useLeftJoinContext) {
    // The pairs already hold the unmatched probe rows of the range with
    // JoinNoMatch right indices; the NULLIFY gather turns those into NULL
    // build columns.
    enqueuePendingIndices(
        std::move(range.leftIndices),
        std::move(range.rightIndices),
        range.buildChunkIndex);
    return;
  }

  // Track which probe rows matched in any range of any build table so that
  // finishProbe() can emit the unmatched ones with NULL build columns.
  auto& probeTracker = *progress.probeTracker;
  if (!joinNode_->filter()) {
    // No filter: every pair is a match. Track it, then gather lazily. The
    // range holds at most the pairs budget, so the view fits cudf::size_type.
    auto leftIndicesCol = cudf::column_view{
        cudf::device_span<cudf::size_type const>{*range.leftIndices}};
    probeTracker.update(leftIndicesCol, stream, get_temp_mr());
    enqueuePendingIndices(
        std::move(range.leftIndices),
        std::move(range.rightIndices),
        range.buildChunkIndex);
  } else if (useAstFilter_) {
    // AST filter: reduce the index pairs eagerly, tracking which probe rows
    // survive the filter, then gather lazily.
    filterAndEnqueueAstIndices(
        progress.extendedLeftView,
        range.buildChunkIndex,
        *range.leftIndices,
        *range.rightIndices,
        cudf::join_kind::INNER_JOIN,
        stream,
        [&](cudf::column_view filteredLeftIndices,
            cudf::column_view /*filteredRightIndices*/) {
          probeTracker.update(filteredLeftIndices, stream, get_temp_mr());
        });
  } else {
    // Non-AST filter: gather and filter eagerly in bounded chunks, tracking
    // which probe rows survive the filter.
    auto rightTableView =
        hashObject_.value().first[range.buildChunkIndex]->view();
    gatherFilterAndEnqueue(
        progress.leftTableView,
        rightTableView,
        *range.leftIndices,
        *range.rightIndices,
        stream,
        [&](cudf::column_view filteredLeftIndices,
            cudf::column_view /*filteredRightIndices*/) {
          probeTracker.update(filteredLeftIndices, stream, get_temp_mr());
        });
  }
}

void CudfHashJoinProbe::rightJoinRange(
    RangeIndices range,
    cuda::stream_ref stream) {
  auto& progress = *probeProgress_;
  auto rightTableView =
      hashObject_.value().first[range.buildChunkIndex]->view();
  if (joinNode_->filter()) {
    // Filtered right join: gather eagerly in bounded chunks and record the
    // build rows that pass the filter. The filter runs through
    // filterEvaluator_ whatever its AST support, as the AST tree of a right
    // join is built build side first.
    gatherFilterAndEnqueue(
        progress.leftTableView,
        rightTableView,
        *range.leftIndices,
        *range.rightIndices,
        stream,
        [&](cudf::column_view /*filteredLeftIndices*/,
            cudf::column_view filteredRightIndices) {
          updateRightMatchedFlags(
              range.buildChunkIndex, filteredRightIndices, stream);
        });
  } else {
    // No filter: every pair is a match. Record the matched build rows, then
    // enqueue the index pairs for lazy gather.
    auto rightIndicesCol = cudf::column_view{
        cudf::device_span<cudf::size_type const>{*range.rightIndices}};
    updateRightMatchedFlags(range.buildChunkIndex, rightIndicesCol, stream);
    enqueuePendingIndices(
        std::move(range.leftIndices),
        std::move(range.rightIndices),
        range.buildChunkIndex);
  }
}

void CudfHashJoinProbe::fullJoinRange(
    RangeIndices range,
    cuda::stream_ref stream) {
  auto& progress = *probeProgress_;
  // Track the matched probe rows so that finishProbe() can emit the unmatched
  // ones with NULL build columns. Unmatched build rows are emitted in
  // doGetOutput via rightMatchedFlags_.
  auto& probeTracker = *progress.probeTracker;
  if (joinNode_->filter()) {
    // AST filter: reduce the index pairs eagerly, tracking the probe and
    // build rows that survive the filter, then gather lazily.
    filterAndEnqueueAstIndices(
        progress.extendedLeftView,
        range.buildChunkIndex,
        *range.leftIndices,
        *range.rightIndices,
        cudf::join_kind::INNER_JOIN,
        stream,
        [&](cudf::column_view filteredLeftIndices,
            cudf::column_view filteredRightIndices) {
          probeTracker.update(filteredLeftIndices, stream, get_temp_mr());
          updateRightMatchedFlags(
              range.buildChunkIndex, filteredRightIndices, stream);
        });
  } else {
    // No filter: every pair is a match. Track both sides, then gather lazily.
    auto leftIndicesCol = cudf::column_view{
        cudf::device_span<cudf::size_type const>{*range.leftIndices}};
    auto rightIndicesCol = cudf::column_view{
        cudf::device_span<cudf::size_type const>{*range.rightIndices}};
    probeTracker.update(leftIndicesCol, stream, get_temp_mr());
    updateRightMatchedFlags(range.buildChunkIndex, rightIndicesCol, stream);
    enqueuePendingIndices(
        std::move(range.leftIndices),
        std::move(range.rightIndices),
        range.buildChunkIndex);
  }
}

void CudfHashJoinProbe::leftSemiFilterJoin(
    cudf::table_view leftTableView,
    cuda::stream_ref stream) {
  auto& rightTables = hashObject_.value().first;
  auto numProbeRows = leftTableView.num_rows();

  // Track which probe rows matched across all build chunks so that each
  // probe row is emitted at most once (semi-join semantics).
  ProbeMatchTracker probeTracker(numProbeRows, stream, get_temp_mr());

  for (auto i = 0; i < rightTables.size(); i++) {
    auto rightTableView = rightTables[i]->view();
    std::unique_ptr<rmm::device_uvector<cudf::size_type>> leftJoinIndices;

    if (joinNode_->filter()) {
      leftJoinIndices = cudf::mixed_left_semi_join(
          leftTableView.select(leftKeyIndices_),
          rightTableView.select(rightKeyIndices_),
          leftTableView,
          rightTableView,
          tree_.back(),
          cudf::null_equality::UNEQUAL,
          stream,
          get_temp_mr());
    } else {
      cudf::filtered_join filter_join(
          rightTableView.select(rightKeyIndices_),
          cudf::null_equality::UNEQUAL,
          stream,
          get_temp_mr());
      leftJoinIndices = filter_join.semi_join(
          leftTableView.select(leftKeyIndices_), stream, get_temp_mr());
    }

    if (leftJoinIndices->size() > 0) {
      auto leftIndicesSpan =
          cudf::device_span<cudf::size_type const>{*leftJoinIndices};
      auto leftIndicesCol = cudf::column_view{leftIndicesSpan};
      probeTracker.update(leftIndicesCol, stream, get_temp_mr());
    }
  }

  // Gather the deduplicated set of matched probe rows. Semi-join output holds
  // at most one row per probe row, so it cannot exceed the probe input size
  // and goes out as a single queued batch.
  auto matchedIndices = probeTracker.getMatchedIndices(stream, get_temp_mr());

  if (matchedIndices->size() > 0) {
    auto matchedLeftCol = matchedIndices->view();
    auto sentinelScalar = cudf::numeric_scalar<cudf::size_type>(
        cudf::JoinNoMatch, true, stream, get_temp_mr());
    auto matchedRightIndices = cudf::make_column_from_scalar(
        sentinelScalar, matchedIndices->size(), stream, get_temp_mr());

    enqueueOutput(
        unfilteredOutput(
            leftTableView,
            matchedLeftCol,
            rightTables[0]->view(),
            matchedRightIndices->view(),
            stream),
        stream);
  }
}

namespace {
/// Creates a boolean column indicating which rows have NULL in ANY key column.
/// Returns a column where row[i] = true if ANY key column is NULL at row i.
std::unique_ptr<cudf::column> createProbeKeyNullMask(
    cudf::table_view keyView,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto numRows = keyView.num_rows();

  if (keyView.num_columns() == 0 || numRows == 0) {
    auto falseScalar = cudf::numeric_scalar<bool>(false, true, stream, mr);
    return cudf::make_column_from_scalar(falseScalar, numRows, stream, mr);
  }

  // Start with first column's null mask
  auto result = cudf::is_null(keyView.column(0), stream, mr);

  // OR with other columns' null masks
  for (cudf::size_type i = 1; i < keyView.num_columns(); i++) {
    auto colIsNull = cudf::is_null(keyView.column(i), stream, mr);
    result = cudf::binary_operation(
        result->view(),
        colIsNull->view(),
        cudf::binary_operator::BITWISE_OR,
        cudf::data_type{cudf::type_id::BOOL8},
        stream,
        mr);
  }
  return result;
}

/// Applies a null mask to a boolean column.
/// Where nullMask[i] is true, result[i] becomes NULL.
/// Where nullMask[i] is false, result[i] keeps its original value from col.
std::unique_ptr<cudf::column> applyNullMask(
    cudf::column_view col,
    cudf::column_view nullMask,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  // Create a null scalar (valid=false means NULL)
  auto nullScalar = cudf::numeric_scalar<bool>(false, false, stream, mr);

  // copy_if_else: where nullMask is true, use nullScalar (NULL); else use col
  // value
  return cudf::copy_if_else(nullScalar, col, nullMask, stream, mr);
}

/// Create cross-product of two index columns.
/// Given left = [a, b, c] and right = [x, y], produces:
///   leftOut = [a, a, b, b, c, c]
///   rightOut = [x, y, x, y, x, y]
/// Uses cudf::repeat for left (repeat each element) and cudf::tile for right.
std::pair<std::unique_ptr<cudf::column>, std::unique_ptr<cudf::column>>
createCrossProductIndices(
    cudf::column_view leftIndices,
    cudf::column_view rightIndices,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto numLeft = leftIndices.size();
  auto numRight = rightIndices.size();

  if (numLeft == 0 || numRight == 0) {
    // Return empty columns
    auto emptyLeft = cudf::make_empty_column(cudf::type_id::INT32);
    auto emptyRight = cudf::make_empty_column(cudf::type_id::INT32);
    return {std::move(emptyLeft), std::move(emptyRight)};
  }

  // Repeat each left element numRight times: [a,a,b,b,c,c]
  auto leftRepeated =
      cudf::repeat(cudf::table_view{{leftIndices}}, numRight, stream, mr);

  // Tile the right indices numLeft times: [x,y,x,y,x,y]
  auto rightTiled =
      cudf::tile(cudf::table_view{{rightIndices}}, numLeft, stream, mr);

  return {
      std::move(leftRepeated->release()[0]),
      std::move(rightTiled->release()[0])};
}

} // namespace

// LEFT SEMI PROJECT returns all probe rows with a boolean "match" column
// indicating whether each probe row has at least one matching build row
// (that also passes the filter, if specified). Unlike LEFT SEMI FILTER
// which filters out non-matching rows, this preserves all probe rows.
// Output cardinality always equals probe side cardinality.
//
// Implementation approach:
// 1. Count the key matches of every probe row (inner_join_match_context); no
//    index pairs are needed to know that a row matched.
// 2. If a filter exists, materialize the key-matched (probe_idx, build_idx)
//    pairs range by range within the pairs budget and apply
//    filter_join_indices(INNER_JOIN) to keep only pairs where the filter passes
// 3. Use cudf::contains over the range's probe rows to check which of them
//    appear in the result. This correctly handles duplicate probe indices
//    (when one probe row matches multiple build rows) by returning true if the
//    index appears at least once.
// 4. Accumulate matches across build table batches using BITWISE_OR
// 5. For null-aware mode (without filter): apply null mask based on probe key
//    nullity and build side null keys presence
// 6. Output: all probe columns + match column
void CudfHashJoinProbe::leftSemiProjectJoin(
    cudf::table_view leftTableView,
    cuda::stream_ref stream) {
  // For now, AST support is necessary to filter join output
  VELOX_NYI_CHECK(
      !joinNode_->filter() || useAstFilter_,
      "Left semi project join requires AST support for filtering");

  auto& rightTables = hashObject_.value().first;
  auto& hbs = hashObject_.value().second;
  auto numProbeRows = leftTableView.num_rows();

  const bool isNullAware = joinNode_->isNullAware();
  const bool hasFilter = joinNode_->filter() != nullptr;
  // For null-aware without filter, we use a different code path (existing)
  // For null-aware with filter, we need to compute indeterminate cases
  const bool isNullAwareWithFilter = isNullAware && hasFilter;
  const bool isNullAwareWithoutFilter = isNullAware && !hasFilter;

  // Create probe row indices sequence: [0, 1, 2, ..., numProbeRows-1]
  // Used with cudf::contains to create the match column
  auto probeRowIndices = cudf::sequence(
      numProbeRows,
      cudf::numeric_scalar<cudf::size_type>(0, true, stream, get_temp_mr()),
      cudf::numeric_scalar<cudf::size_type>(1, true, stream, get_temp_mr()),
      stream,
      get_temp_mr());

  // Initialize match column to all false
  auto falseScalar =
      cudf::numeric_scalar<bool>(false, true, stream, get_output_mr());
  auto matchCol = cudf::make_column_from_scalar(
      falseScalar, numProbeRows, stream, get_output_mr());

  // Precompute left (probe) table columns if needed for filter
  std::vector<ColumnOrView> leftPrecomputed;
  cudf::table_view extendedLeftView = leftTableView;
  if (joinNode_->filter() && !leftPrecomputeInstructions_.empty()) {
    auto leftColumnViews = tableViewToColumnViews(leftTableView);
    leftPrecomputed = precomputeSubexpressions(
        leftColumnViews,
        leftPrecomputeInstructions_,
        scalars_,
        probeType_,
        stream);
    extendedLeftView = makeExtendedTableView(leftTableView, leftPrecomputed);
  }

  for (auto i = 0; i < rightTables.size(); i++) {
    auto rightTableView = rightTables[i]->view();
    auto& hb = hbs[i];

    // Use cached precomputed columns for right (build) table
    cudf::table_view extendedRightView =
        (joinNode_->filter() && !rightPrecomputeInstructions_.empty())
        ? cachedExtendedRightViews_[i]
        : rightTableView;

    // Step 1: Count the key matches of every probe row. One count per probe
    // row, so the view over the counts fits cudf::size_type.
    VELOX_CHECK_NOT_NULL(hb);
    auto context = hb->inner_join_match_context(
        leftTableView.select(leftKeyIndices_), stream, get_temp_mr());
    auto matchCountsCol = cudf::column_view{
        cudf::device_span<cudf::size_type const>{*context._match_counts}};

    std::unique_ptr<cudf::column> matchedInBatch;
    if (!joinNode_->filter()) {
      // No filter: a probe row matches when it has at least one key match.
      matchedInBatch = cudf::binary_operation(
          matchCountsCol,
          cudf::numeric_scalar<cudf::size_type>(0, true, stream, get_temp_mr()),
          cudf::binary_operator::GREATER,
          cudf::data_type{cudf::type_id::BOOL8},
          stream,
          get_temp_mr());
    } else {
      // Step 2: Materialize the key-matched pairs range by range so that the
      // index vectors stay within the pairs budget, and keep the pairs where
      // the predicate evaluates to true (INNER_JOIN mode). Each range covers
      // consecutive probe rows, so its match flags are a slice of the batch's.
      const auto rangeBounds = cutProbeRanges(
          *context._match_counts,
          static_cast<int64_t>(joinMaxPairsPerBatch()),
          stream);
      auto partitionContext =
          std::make_unique<cudf::join_match_context>(std::move(context));
      auto unmatchedScalar =
          cudf::numeric_scalar<bool>(false, true, stream, get_temp_mr());
      std::vector<std::unique_ptr<cudf::column>> rangeFlags;
      rangeFlags.reserve(rangeBounds.size() - 1);
      for (size_t r = 0; r + 1 < rangeBounds.size(); ++r) {
        const auto begin = rangeBounds[r];
        const auto end = rangeBounds[r + 1];
        cudf::join_partition_context partition{
            std::move(partitionContext), begin, end};
        auto [leftJoinIndices, rightJoinIndices] =
            hb->partitioned_inner_join(partition, stream, get_temp_mr());
        partitionContext = std::move(partition.left_table_context);

        std::unique_ptr<rmm::device_uvector<cudf::size_type>> filteredLeft;
        if (leftJoinIndices->size() > 0) {
          auto [filteredLeftIndices, filteredRightIndices] =
              cudf::filter_join_indices(
                  extendedLeftView,
                  extendedRightView,
                  cudf::device_span<cudf::size_type const>{*leftJoinIndices},
                  cudf::device_span<cudf::size_type const>{*rightJoinIndices},
                  tree_.back(),
                  cudf::join_kind::INNER_JOIN,
                  std::nullopt,
                  stream,
                  get_temp_mr());
          filteredLeft = std::move(filteredLeftIndices);
        }
        if (filteredLeft == nullptr || filteredLeft->size() == 0) {
          rangeFlags.push_back(cudf::make_column_from_scalar(
              unmatchedScalar, end - begin, stream, get_temp_mr()));
          continue;
        }

        // Step 3: Create match flags using cudf::contains. For each probe row
        // of the range, check if it appears in the filtered probe indices.
        // This handles duplicates correctly - if a probe row matches multiple
        // build rows, it appears multiple times, but contains() returns true
        // if it appears at least once.
        auto rangeProbeRows =
            cudf::slice(probeRowIndices->view(), {begin, end}, stream)[0];
        rangeFlags.push_back(cudf::contains(
            cudf::column_view{
                cudf::device_span<cudf::size_type const>{*filteredLeft}},
            rangeProbeRows,
            stream,
            get_temp_mr()));
      }
      if (rangeFlags.size() == 1) {
        matchedInBatch = std::move(rangeFlags[0]);
      } else {
        std::vector<cudf::column_view> rangeFlagViews;
        rangeFlagViews.reserve(rangeFlags.size());
        for (const auto& flags : rangeFlags) {
          rangeFlagViews.push_back(flags->view());
        }
        matchedInBatch =
            cudf::concatenate(rangeFlagViews, stream, get_temp_mr());
      }
    }

    // Step 4: Accumulate matches across build table batches using OR.
    // A probe row's final match value is true if it matched in ANY batch.
    auto updatedMatch = cudf::binary_operation(
        matchCol->view(),
        matchedInBatch->view(),
        cudf::binary_operator::BITWISE_OR,
        cudf::data_type{cudf::type_id::BOOL8},
        stream,
        get_output_mr());
    stream.sync();
    matchCol = std::move(updatedMatch);
  }

  // Step 5: Handle null-aware semantics (IN vs EXISTS).
  // For null-aware mode, we need to compute three-valued logic:
  // - TRUE: at least one match passes filter
  // - FALSE: no match passes filter AND no indeterminate cases
  // - NULL: probe key is NULL, OR (no match AND build has null keys that might
  // match)

  if (isNullAwareWithFilter) {
    // Null-aware LEFT SEMI PROJECT with filter implements SQL IN semantics:
    //   SELECT t0 IN (SELECT u0 FROM u WHERE filter) FROM t
    //
    // "Indeterminate" means the result should be NULL (unknown) rather than
    // FALSE. This happens when we cannot definitively say the probe value is
    // NOT IN the subquery because NULL comparisons are involved:
    //
    // - Type B (null probe key): When probe key is NULL, we can't determine
    //   if NULL equals any subquery value. If the filter passes for ANY build
    //   row, result is NULL (might match). If filter fails for ALL build rows,
    //   the subquery is empty, so result is FALSE.
    //
    // - Type A (non-null probe key, no match): When probe key doesn't match
    //   any non-NULL build key, but build has NULL keys where filter passes,
    //   we can't rule out a match (NULL might equal our probe key), so result
    //   is NULL.
    //
    // We evaluate these by creating synthetic (probe, build) index pairs and
    // running the filter to see if any pair passes.

    // Lambda to create device_span from a column
    auto toSpan = [](cudf::column_view col) {
      return cudf::device_span<cudf::size_type const>{
          static_cast<cudf::size_type const*>(col.head()),
          static_cast<size_t>(col.size())};
    };

    // Lambda to run filter on synthetic pairs and accumulate indeterminate
    // flags. Creates cross-product of probeIndices × buildIndices in chunks of
    // probe indices within the pairs budget (a single probe index pairs with
    // the whole build side at most), runs the filter, and ORs any passing
    // probe rows into indeterminateCol.
    auto accumulateIndeterminate =
        [&](cudf::column_view probeIndices,
            cudf::column_view buildIndices,
            cudf::table_view extendedRight,
            std::unique_ptr<cudf::column>& indeterminateCol) {
          const auto numProbeIndices = probeIndices.size();
          const auto numBuildIndices = buildIndices.size();
          if (numProbeIndices == 0 || numBuildIndices == 0) {
            return;
          }
          const auto chunkProbeIndices =
              static_cast<cudf::size_type>(std::clamp<int64_t>(
                  static_cast<int64_t>(joinMaxPairsPerBatch()) /
                      numBuildIndices,
                  1,
                  numProbeIndices));

          for (cudf::size_type begin = 0; begin < numProbeIndices;
               begin += chunkProbeIndices) {
            const auto end =
                std::min(numProbeIndices, begin + chunkProbeIndices);
            auto probeChunk =
                cudf::slice(probeIndices, {begin, end}, stream)[0];
            auto [syntheticLeft, syntheticRight] = createCrossProductIndices(
                probeChunk, buildIndices, stream, get_temp_mr());

            if (syntheticLeft->size() == 0) {
              continue;
            }

            auto [filteredLeft, filteredRight] = cudf::filter_join_indices(
                extendedLeftView,
                extendedRight,
                toSpan(syntheticLeft->view()),
                toSpan(syntheticRight->view()),
                tree_.back(),
                cudf::join_kind::INNER_JOIN,
                std::nullopt,
                stream,
                get_temp_mr());

            if (filteredLeft->size() == 0) {
              continue;
            }

            auto filteredLeftSpan =
                cudf::device_span<cudf::size_type const>{*filteredLeft};
            auto filteredLeftCol = cudf::column_view{filteredLeftSpan};
            auto indeterminate = cudf::contains(
                filteredLeftCol,
                probeRowIndices->view(),
                stream,
                get_temp_mr());

            indeterminateCol = cudf::binary_operation(
                indeterminateCol->view(),
                indeterminate->view(),
                cudf::binary_operator::BITWISE_OR,
                cudf::data_type{cudf::type_id::BOOL8},
                stream,
                get_temp_mr());
          }
        };

    bool buildSideEmpty = true;
    for (const auto& rt : rightTables) {
      if (rt->num_rows() > 0) {
        buildSideEmpty = false;
        break;
      }
    }

    // For empty build side, IN returns FALSE (already set in matchCol).
    if (!buildSideEmpty) {
      auto probeKeyView = leftTableView.select(leftKeyIndices_);
      bool probeHasNulls = cudf::has_nulls(probeKeyView);

      // Compute probe key null mask upfront
      auto probeKeyNullMask =
          createProbeKeyNullMask(probeKeyView, stream, get_temp_mr());

      // Initialize indeterminate column to all false
      auto falseScalar =
          cudf::numeric_scalar<bool>(false, true, stream, get_temp_mr());
      auto indeterminateCol = cudf::make_column_from_scalar(
          falseScalar, numProbeRows, stream, get_temp_mr());

      // Process each build batch for indeterminate cases
      for (size_t i = 0; i < rightTables.size(); i++) {
        auto rightTableView = rightTables[i]->view();
        auto buildKeyView = rightTableView.select(rightKeyIndices_);
        bool buildBatchHasNullKeys = cudf::has_nulls(buildKeyView);
        auto numBuildRows = rightTableView.num_rows();

        if (numBuildRows == 0) {
          continue;
        }

        // Get extended views for filter evaluation
        cudf::table_view extendedRightView =
            (!rightPrecomputeInstructions_.empty())
            ? cachedExtendedRightViews_[i]
            : rightTableView;

        // Type B: Null probe keys × all build rows
        if (probeHasNulls) {
          auto nullProbeIndices = getMaskedIndices(
              probeKeyNullMask->view(),
              MaskType::kMatched,
              stream,
              get_temp_mr());
          auto allBuildIndices = cudf::sequence(
              numBuildRows,
              cudf::numeric_scalar<cudf::size_type>(
                  0, true, stream, get_temp_mr()),
              cudf::numeric_scalar<cudf::size_type>(
                  1, true, stream, get_temp_mr()),
              stream,
              get_temp_mr());

          accumulateIndeterminate(
              nullProbeIndices->view(),
              allBuildIndices->view(),
              extendedRightView,
              indeterminateCol);
        }

        // Type A: Non-null, non-matching probe keys × null-key build rows
        if (buildBatchHasNullKeys) {
          auto notProbeNull = cudf::unary_operation(
              probeKeyNullMask->view(),
              cudf::unary_operator::NOT,
              stream,
              get_temp_mr());
          auto noMatch = cudf::unary_operation(
              matchCol->view(),
              cudf::unary_operator::NOT,
              stream,
              get_temp_mr());
          auto typeAMask = cudf::binary_operation(
              notProbeNull->view(),
              noMatch->view(),
              cudf::binary_operator::BITWISE_AND,
              cudf::data_type{cudf::type_id::BOOL8},
              stream,
              get_temp_mr());

          auto typeAProbeIndices = getMaskedIndices(
              typeAMask->view(), MaskType::kMatched, stream, get_temp_mr());
          auto buildKeyNullMask =
              createProbeKeyNullMask(buildKeyView, stream, get_temp_mr());
          auto nullBuildIndices = getMaskedIndices(
              buildKeyNullMask->view(),
              MaskType::kMatched,
              stream,
              get_temp_mr());

          accumulateIndeterminate(
              typeAProbeIndices->view(),
              nullBuildIndices->view(),
              extendedRightView,
              indeterminateCol);
        }
      }

      // Apply three-valued logic:
      // - Where matchCol is TRUE → keep TRUE (takes precedence)
      // - Where matchCol is FALSE and indeterminateCol is TRUE → set NULL
      // - Where matchCol is FALSE and indeterminateCol is FALSE → keep FALSE
      auto notMatch = cudf::unary_operation(
          matchCol->view(), cudf::unary_operator::NOT, stream, get_temp_mr());
      auto shouldBeNull = cudf::binary_operation(
          notMatch->view(),
          indeterminateCol->view(),
          cudf::binary_operator::BITWISE_AND,
          cudf::data_type{cudf::type_id::BOOL8},
          stream,
          get_temp_mr());

      matchCol = applyNullMask(
          matchCol->view(), shouldBeNull->view(), stream, get_output_mr());
    }
  } else if (isNullAwareWithoutFilter) {
    // Original null-aware without filter logic
    bool buildSideEmpty = true;
    for (const auto& rt : rightTables) {
      if (rt->num_rows() > 0) {
        buildSideEmpty = false;
        break;
      }
    }

    // For empty build side, IN returns FALSE (already set in matchCol).
    if (!buildSideEmpty) {
      auto probeKeyView = leftTableView.select(leftKeyIndices_);
      bool probeHasNulls = cudf::has_nulls(probeKeyView);

      if (probeHasNulls || buildSideHasNullKeys_) {
        // Compute null mask: true where result should be NULL
        auto probeKeyNullMask =
            createProbeKeyNullMask(probeKeyView, stream, get_temp_mr());

        std::unique_ptr<cudf::column> nullMask;
        if (buildSideHasNullKeys_) {
          // NULL where: probe key is NULL OR no match
          auto noMatchMask = cudf::unary_operation(
              matchCol->view(),
              cudf::unary_operator::NOT,
              stream,
              get_temp_mr());
          nullMask = cudf::binary_operation(
              probeKeyNullMask->view(),
              noMatchMask->view(),
              cudf::binary_operator::BITWISE_OR,
              cudf::data_type{cudf::type_id::BOOL8},
              stream,
              get_temp_mr());
        } else {
          // NULL only where probe key is NULL
          nullMask = std::move(probeKeyNullMask);
        }

        matchCol = applyNullMask(
            matchCol->view(), nullMask->view(), stream, get_output_mr());
      }
    }
  }

  // Step 6: Build output table with all probe columns + match column
  std::vector<std::unique_ptr<cudf::column>> outputCols;
  outputCols.resize(outputType_->names().size());

  // Copy probe columns
  auto leftInput = leftTableView.select(outputLayout_.probeColumnIndices());
  const auto& probeProjections = outputLayout_.probeProjections();
  for (size_t i = 0; i < probeProjections.size(); i++) {
    outputCols[probeProjections[i].outputChannel] =
        std::make_unique<cudf::column>(
            leftInput.column(i), stream, get_output_mr());
  }

  // Add match column as the last column
  outputCols.back() = std::move(matchCol);

  if (buildStream_.has_value()) {
    cudaEvent_->recordFrom(stream).waitOn(buildStream_.value());
  }
  stream.sync();

  auto output = std::make_unique<cudf::table>(std::move(outputCols));
  enqueueOutput(
      {std::move(output), static_cast<vector_size_t>(numProbeRows)}, stream);
}

void CudfHashJoinProbe::rightSemiFilterJoin(
    cudf::table_view leftTableView,
    cuda::stream_ref stream) {
  auto& rightTables = hashObject_.value().first;
  auto rightTableView = rightTables[0]->view();

  VELOX_CHECK_EQ(
      rightTables.size(),
      1,
      "Multiple right tables not yet supported for rightSemiFilterJoin");

  std::unique_ptr<rmm::device_uvector<cudf::size_type>> rightJoinIndices;
  if (joinNode_->filter()) {
    rightJoinIndices = cudf::mixed_left_semi_join(
        rightTableView.select(rightKeyIndices_),
        leftTableView.select(leftKeyIndices_),
        rightTableView,
        leftTableView,
        tree_.back(),
        cudf::null_equality::UNEQUAL,
        stream,
        get_temp_mr());
  } else {
    cudf::filtered_join filter_join(
        leftTableView.select(leftKeyIndices_),
        cudf::null_equality::UNEQUAL,
        stream,
        get_temp_mr());
    rightJoinIndices = filter_join.semi_join(
        rightTableView.select(rightKeyIndices_), stream, get_temp_mr());
  }

  auto rightIndicesSpan =
      cudf::device_span<cudf::size_type const>{*rightJoinIndices};
  auto rightIndicesCol = cudf::column_view{rightIndicesSpan};
  auto leftIndicesCol = cudf::empty_like(rightIndicesCol);
  enqueueOutput(
      unfilteredOutput(
          leftTableView,
          leftIndicesCol->view(),
          rightTableView,
          rightIndicesCol,
          stream),
      stream);
}

void CudfHashJoinProbe::antiJoin(
    cudf::table_view leftTableViewParam,
    cuda::stream_ref stream) {
  auto& rightTables = hashObject_.value().first;

  VELOX_CHECK_EQ(
      rightTables.size(),
      1,
      "Multiple right tables not yet supported for antiJoin");

  auto rightTableView = rightTables[0]->view();

  // For the special case where we need to drop nulls, we create a local table.
  // Otherwise, we use the input view directly.
  std::unique_ptr<cudf::table> modifiedLeftTable;
  cudf::table_view leftTableView = leftTableViewParam;

  // Special case for null-aware anti join where
  // build table is not empty, no nulls, and probe table has nulls
  if (joinNode_->isNullAware() and !joinNode_->filter()) {
    auto const leftTableHasNulls =
        cudf::has_nulls(leftTableViewParam.select(leftKeyIndices_));
    auto const rightTableHasNulls =
        cudf::has_nulls(rightTableView.select(rightKeyIndices_));
    if (rightTables[0]->num_rows() > 0 and !rightTableHasNulls and
        leftTableHasNulls) {
      // drop nulls on probe table - creates a new table
      modifiedLeftTable = cudf::drop_nulls(
          leftTableViewParam, leftKeyIndices_, stream, get_temp_mr());
      leftTableView = modifiedLeftTable->view();
    }
  }

  std::unique_ptr<rmm::device_uvector<cudf::size_type>> leftJoinIndices;
  if (joinNode_->filter()) {
    leftJoinIndices = cudf::mixed_left_anti_join(
        leftTableView.select(leftKeyIndices_),
        rightTableView.select(rightKeyIndices_),
        leftTableView,
        rightTableView,
        tree_.back(),
        cudf::null_equality::UNEQUAL,
        stream,
        get_temp_mr());
  } else {
    auto const rightTableHasNulls =
        cudf::has_nulls(rightTableView.select(rightKeyIndices_));
    if (joinNode_->isNullAware() and rightTableHasNulls) {
      // empty result
      leftJoinIndices = std::make_unique<rmm::device_uvector<cudf::size_type>>(
          0, stream, get_temp_mr());
    } else {
      cudf::filtered_join filter_join(
          rightTableView.select(rightKeyIndices_),
          cudf::null_equality::UNEQUAL,
          stream,
          get_temp_mr());
      leftJoinIndices = filter_join.anti_join(
          leftTableView.select(leftKeyIndices_), stream, get_temp_mr());
    }
  }

  auto leftIndicesSpan =
      cudf::device_span<cudf::size_type const>{*leftJoinIndices};
  auto leftIndicesCol = cudf::column_view{leftIndicesSpan};
  auto rightIndicesCol = cudf::empty_like(leftIndicesCol);
  enqueueOutput(
      unfilteredOutput(
          leftTableView,
          leftIndicesCol,
          rightTableView,
          rightIndicesCol->view(),
          stream),
      stream);
}

RowVectorPtr CudfHashJoinProbe::doGetOutput() {
  // Drain output batches queued by an earlier call before anything else.
  if (!outputQueue_.empty()) {
    return popOutput();
  }

  // Gather the next batch of deferred index pairs. This reads hashObject_
  // tables, so the read is tracked like a probe. The pairs were produced on
  // this same stream after waitForBuildReady(), so no further wait is needed.
  if (!pendingIndices_.empty()) {
    auto cudfInput = std::dynamic_pointer_cast<CudfVector>(input_);
    VELOX_CHECK_NOT_NULL(cudfInput);
    auto stream = cudfInput->stream();
    registerReadStream(stream);
    SCOPE_EXIT {
      recordReadCompletion(stream);
    };
    return gatherPendingBatch(stream);
  }

  // Patch 55: the previous range's output has drained; join the next range(s)
  // of the current input. Reads hashObject_ like a probe does.
  if (probeProgress_ != nullptr) {
    auto cudfInput = std::dynamic_pointer_cast<CudfVector>(input_);
    VELOX_CHECK_NOT_NULL(cudfInput);
    auto stream = cudfInput->stream();
    registerReadStream(stream);
    SCOPE_EXIT {
      recordReadCompletion(stream);
    };
    advanceProbe(stream);
    if (!pendingIndices_.empty()) {
      cudfInput.reset();
      return gatherPendingBatch(stream);
    }
    // Queued output only, or the input is complete: release it once nothing
    // refers to it any more. cudfInput must be released first since
    // input_.reset() only decrements the refcount while cudfInput still holds
    // a reference.
    cudfInput.reset();
    if (probeProgress_ == nullptr) {
      input_.reset();
      finished_ = noMoreInput_ && !joinNode_->isRightJoin() &&
          !joinNode_->isFullJoin();
    }
    return popOutput();
  }

  if (finished_ or !hashObject_.has_value()) {
    return nullptr;
  }
  if (!input_) {
    // If no more input, emit unmatched-right rows if needed.
    if ((joinNode_->isRightJoin() || joinNode_->isFullJoin()) && noMoreInput_ &&
        !finished_ && isLastDriver_) {
      auto& rightTables = hashObject_.value().first;
      auto stream = cudfGlobalStreamPool().get_stream();
      registerReadStream(stream);
      SCOPE_EXIT {
        recordReadCompletion(stream);
      };
      std::vector<std::unique_ptr<cudf::table>> toConcat;
      size_t unmatchedRows = 0;
      for (size_t i = 0; i < rightTables.size(); ++i) {
        auto& rightTable = rightTables[i];
        auto n = rightTable->num_rows();
        if (n == 0) {
          continue;
        }
        auto& flags = rightMatchedFlags_[i];
        // Build a boolean mask: unmatched = NOT(flags)
        auto boolMask = cudf::unary_operation(
            flags->view(), cudf::unary_operator::NOT, stream, get_temp_mr());

        // Count unmatched rows by summing the boolean mask
        auto unmatchedCountScalar = cudf::reduce(
            boolMask->view(),
            *cudf::make_sum_aggregation<cudf::reduce_aggregation>(),
            cudf::data_type{cudf::type_id::INT32},
            stream,
            get_temp_mr());
        auto m = static_cast<cudf::numeric_scalar<int32_t>*>(
                     unmatchedCountScalar.get())
                     ->value(stream);
        if (m == 0) {
          continue;
        }
        unmatchedRows += m;

        // Build left null columns
        std::vector<std::unique_ptr<cudf::column>> outCols(outputType_->size());
        // Left side nulls (types derive from probe schema at the matching
        // channel indices)
        outputLayout_.fillNullProbeColumns(outCols, m, stream);
        // Right side - gather unmatched build columns if any
        if (!outputLayout_.buildColumnIndices().empty()) {
          auto rightInput =
              rightTable->view().select(outputLayout_.buildColumnIndices());
          auto unmatchedRight = cudf::apply_retention_mask(
              rightInput, boolMask->view(), stream, get_output_mr());
          auto rightCols = unmatchedRight->release();
          outputLayout_.scatterGatheredBuildColumns(outCols, rightCols);
        }
        toConcat.push_back(std::make_unique<cudf::table>(std::move(outCols)));
      }
      if (!toConcat.empty()) {
        finished_ = true;

        if (outputType_->size() == 0) {
          // A zero-column table cannot carry its row count, so emit the
          // logical count directly, in batches of at most maxBatchRows().
          auto const maxRows = maxBatchRows();
          auto remaining = unmatchedRows;
          while (remaining > 0) {
            auto const chunkRows =
                static_cast<vector_size_t>(std::min(remaining, maxRows));
            outputQueue_.push(
                std::make_shared<CudfVector>(
                    pool(),
                    outputType_,
                    chunkRows,
                    std::make_unique<cudf::table>(),
                    stream));
            remaining -= chunkRows;
          }
          return popOutput();
        }

        // There are multiple build chunks only when the build side exceeded
        // cudf::size_type rows, in which case their unmatched rows may not fit
        // in one table either: concatenate in batches and queue every batch.
        auto outputBatches = concatenateTablesBatched(
            std::move(toConcat), stream, get_output_mr());
        for (auto& batch : outputBatches) {
          auto const batchRows = static_cast<vector_size_t>(batch->num_rows());
          enqueueOutput({std::move(batch), batchRows}, stream);
        }
        return popOutput();
      }
      finished_ = true;
    }
    return nullptr;
  }

  auto cudfInput = std::dynamic_pointer_cast<CudfVector>(input_);
  VELOX_CHECK_NOT_NULL(cudfInput);
  auto stream = cudfInput->stream();
  registerReadStream(stream);
  SCOPE_EXIT {
    recordReadCompletion(stream);
  };
  waitForBuildReady(stream);
  // Use getTableView() to avoid expensive materialization for packed_table.
  // cudfInput is staying alive until the table view is no longer needed.
  auto leftTableView = cudfInput->getTableView();
  if (CudfConfig::getInstance().debugEnabled) {
    VLOG(1) << "Probe table number of columns: " << leftTableView.num_columns();
    VLOG(1) << "Probe table number of rows: " << leftTableView.num_rows();
  }

  auto& rightTables = hashObject_.value().first;
  auto& hbs = hashObject_.value().second;
  for (auto i = 0; i < rightTables.size(); i++) {
    auto& rightTable = rightTables[i];
    auto& hb = hbs[i];
    VELOX_CHECK_NOT_NULL(rightTable);
    if (CudfConfig::getInstance().debugEnabled) {
      if (rightTable != nullptr)
        VLOG(2) << "right_table is not nullptr " << rightTable.get()
                << " hasValue(" << hashObject_.has_value() << ")\n";
      if (hb != nullptr)
        VLOG(2) << "hb is not nullptr " << hb.get() << " hasValue("
                << hashObject_.has_value() << ")\n";
    }
  }

  // Every join method deposits its result into pendingIndices_ and/or
  // outputQueue_; see the declarations in CudfHashJoin.h.
  switch (joinNode_->joinType()) {
    case core::JoinType::kInner:
    case core::JoinType::kLeft:
    case core::JoinType::kRight:
    case core::JoinType::kFull:
      // Budgeted, partitioned probing: the first range(s) now, the rest in
      // later calls once their output has drained (see advanceProbe()).
      startProbe(leftTableView, stream);
      advanceProbe(stream);
      break;
    case core::JoinType::kLeftSemiFilter:
      leftSemiFilterJoin(leftTableView, stream);
      break;
    case core::JoinType::kLeftSemiProject:
      leftSemiProjectJoin(leftTableView, stream);
      break;
    case core::JoinType::kRightSemiFilter:
      rightSemiFilterJoin(leftTableView, stream);
      break;
    case core::JoinType::kAnti:
      antiJoin(leftTableView, stream);
      break;
    default:
      VELOX_FAIL("Unsupported join type: ", joinNode_->joinType());
  }

  // Record probe stream for cross-driver synchronization in noMoreInput().
  if (joinNode_->isRightJoin() || joinNode_->isFullJoin()) {
    lastProbeStream_ = stream;
  }

  // Lazy gather path: the pending pairs index into input_, which stays alive
  // until gatherPendingBatch() has consumed the last of them. Drop this
  // frame's reference first so that gatherPendingBatch() can actually free the
  // probe input when it drains the last pair, instead of the free waiting for
  // this frame to return.
  if (!pendingIndices_.empty()) {
    cudfInput.reset();
    return gatherPendingBatch(stream);
  }

  // Eager path (non-AST filter, semi and anti joins) or no match at all: any
  // output is already queued. Release input CudfVector to free GPU memory
  // before handing out output. This reduces peak memory from (input + output)
  // to max(input, output). cudfInput must be released first since
  // input_.reset() only decrements the refcount while cudfInput still holds a
  // reference. A budgeted probe with further ranges to join keeps the input.
  cudfInput.reset();
  if (probeProgress_ == nullptr) {
    input_.reset();
    finished_ =
        noMoreInput_ && !joinNode_->isRightJoin() && !joinNode_->isFullJoin();
  }
  return popOutput();
}

bool CudfHashJoinProbe::skipProbeOnEmptyBuild() const {
  auto const joinType = joinNode_->joinType();
  return isInnerJoin(joinType) || isLeftSemiFilterJoin(joinType) ||
      isRightJoin(joinType) || isRightSemiFilterJoin(joinType) ||
      isRightSemiProjectJoin(joinType);
}

exec::BlockingReason CudfHashJoinProbe::isBlocked(ContinueFuture* future) {
  if ((joinNode_->isRightJoin() || joinNode_->isRightSemiFilterJoin() ||
       joinNode_->isFullJoin()) &&
      hashObject_.has_value()) {
    if (!future_.valid()) {
      return exec::BlockingReason::kNotBlocked;
    }
    *future = std::move(future_);
    return exec::BlockingReason::kWaitForJoinProbe;
  }

  if (hashObject_.has_value()) {
    return exec::BlockingReason::kNotBlocked;
  }

  auto joinBridge = operatorCtx_->task()->getCustomJoinBridge(
      operatorCtx_->driverCtx()->splitGroupId, planNodeId());
  auto cudfJoinBridge =
      std::dynamic_pointer_cast<CudfHashJoinBridge>(joinBridge);
  VELOX_CHECK_NOT_NULL(cudfJoinBridge);
  VELOX_CHECK_NOT_NULL(future);
  auto hashObject = cudfJoinBridge->hashOrFuture(future);

  if (!hashObject.has_value()) {
    if (CudfConfig::getInstance().debugEnabled) {
      VLOG(2) << "CudfHashJoinProbe is blocked, waiting for join build";
    }
    return exec::BlockingReason::kWaitForJoinBuild;
  }
  hashObject_ = std::move(hashObject);
  buildStream_ = cudfJoinBridge->getBuildStream();
  buildReadyEvent_ = cudfJoinBridge->getBuildReadyEvent();

  // Lazy initialize matched flags only when build side is done
  if (joinNode_->isRightJoin() || joinNode_->isFullJoin()) {
    auto& rightTablesInit = hashObject_.value().first;
    rightMatchedFlags_.clear();
    rightMatchedFlags_.reserve(rightTablesInit.size());
    auto initStream = cudfGlobalStreamPool().get_stream();
    waitForBuildReady(initStream);
    for (auto& rt : rightTablesInit) {
      auto n = rt->num_rows();
      auto false_scalar =
          cudf::numeric_scalar<bool>(false, true, initStream, get_temp_mr());
      auto flags_col = cudf::make_column_from_scalar(
          false_scalar, n, initStream, get_temp_mr());
      rightMatchedFlags_.push_back(std::move(flags_col));
    }
    initStream.sync();
  }

  // Precompute right table columns if filter exists (once when build is done)
  if (joinNode_->filter() && !rightPrecomputeInstructions_.empty()) {
    auto& rightTablesInit = hashObject_.value().first;
    cachedRightPrecomputed_.clear();
    cachedExtendedRightViews_.clear();
    cachedRightPrecomputed_.reserve(rightTablesInit.size());
    cachedExtendedRightViews_.reserve(rightTablesInit.size());

    auto initStream = cudfGlobalStreamPool().get_stream();
    waitForBuildReady(initStream);
    for (auto& rt : rightTablesInit) {
      auto rightTableView = rt->view();
      auto rightColumnViews = tableViewToColumnViews(rightTableView);
      auto rightPrecomputed = precomputeSubexpressions(
          rightColumnViews,
          rightPrecomputeInstructions_,
          scalars_,
          buildType_,
          initStream);
      auto extendedView =
          makeExtendedTableView(rightTableView, rightPrecomputed);
      cachedRightPrecomputed_.push_back(std::move(rightPrecomputed));
      cachedExtendedRightViews_.push_back(extendedView);
    }
    initStream.sync();
  }

  // Check if build side has any null keys (needed for null-aware left semi
  // project)
  if (joinNode_->isLeftSemiProjectJoin() && joinNode_->isNullAware()) {
    auto& rightTablesInit = hashObject_.value().first;
    buildSideHasNullKeys_ = false;
    for (auto& rt : rightTablesInit) {
      auto keyView = rt->view().select(rightKeyIndices_);
      for (cudf::size_type k = 0; k < keyView.num_columns(); k++) {
        if (keyView.column(k).has_nulls()) {
          buildSideHasNullKeys_ = true;
          break;
        }
      }
      if (buildSideHasNullKeys_) {
        break;
      }
    }
  }

  auto& rightTables = hashObject_.value().first;
  // should be rightTable->numDistinct() but it needs compute,
  // so we use num_rows()
  if (rightTables[0]->num_rows() == 0) {
    if (skipProbeOnEmptyBuild()) {
      if (operatorCtx_->driverCtx()
              ->queryConfig()
              .hashProbeFinishEarlyOnEmptyBuild()) {
        noMoreInput();
      } else {
        skipInput_ = true;
      }
    }
  }
  if ((joinNode_->isRightJoin() || joinNode_->isRightSemiFilterJoin() ||
       joinNode_->isFullJoin()) &&
      future_.valid()) {
    *future = std::move(future_);
    return exec::BlockingReason::kWaitForJoinProbe;
  }
  return exec::BlockingReason::kNotBlocked;
}

bool CudfHashJoinProbe::isFinished() {
  // Queued and pending output must drain, and a budgeted probe must complete,
  // before the operator can finish.
  auto const isFinished = outputQueue_.empty() && pendingIndices_.empty() &&
      probeProgress_ == nullptr &&
      (finished_ || (noMoreInput_ && input_ == nullptr));

  // hashObject_ is shared with the bridge and other probe instances, so this
  // reset() may not be the last reference; each instance still waits for its
  // own reads before dropping its reference.
  if (isFinished) {
    waitForReadCompletion();
    hashObject_.reset();
    buildReadyEvent_.reset();
    buildStream_.reset();
  }
  return isFinished;
}

std::unique_ptr<exec::Operator> CudfHashJoinBridgeTranslator::toOperator(
    exec::DriverCtx* ctx,
    int32_t id,
    const core::PlanNodePtr& node) {
  if (CudfConfig::getInstance().debugEnabled) {
    VLOG(2) << "Calling CudfHashJoinBridgeTranslator::toOperator";
  }
  if (auto joinNode =
          std::dynamic_pointer_cast<const core::HashJoinNode>(node)) {
    return std::make_unique<CudfHashJoinProbe>(id, ctx, joinNode);
  }
  return nullptr;
}

std::unique_ptr<exec::JoinBridge> CudfHashJoinBridgeTranslator::toJoinBridge(
    const core::PlanNodePtr& node) {
  if (CudfConfig::getInstance().debugEnabled) {
    VLOG(2) << "Calling CudfHashJoinBridgeTranslator::toJoinBridge";
  }
  if (auto joinNode =
          std::dynamic_pointer_cast<const core::HashJoinNode>(node)) {
    auto joinBridge = std::make_unique<CudfHashJoinBridge>();
    return joinBridge;
  }
  return nullptr;
}

exec::OperatorSupplier CudfHashJoinBridgeTranslator::toOperatorSupplier(
    const core::PlanNodePtr& node) {
  if (CudfConfig::getInstance().debugEnabled) {
    VLOG(2) << "Calling CudfHashJoinBridgeTranslator::toOperatorSupplier";
  }
  if (auto joinNode =
          std::dynamic_pointer_cast<const core::HashJoinNode>(node)) {
    return [joinNode](int32_t operatorId, exec::DriverCtx* ctx) {
      return std::make_unique<CudfHashJoinBuild>(operatorId, ctx, joinNode);
    };
  }
  return nullptr;
}

} // namespace facebook::velox::cudf_velox
