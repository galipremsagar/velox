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
#include "velox/experimental/cudf/exec/CudfNestedLoopJoin.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/exec/Utilities.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/AstExpression.h"
#include "velox/experimental/cudf/expression/AstExpressionUtils.h"
#include "velox/experimental/cudf/expression/PrecomputeInstruction.h"

#include "velox/exec/Task.h"
#include "velox/expression/ExprOptimizer.h"
#include "velox/type/TypeUtil.h"

#include <cudf/ast/expressions.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/utilities/stream_pool.hpp>
#include <cudf/filling.hpp>
#include <cudf/join/conditional_join.hpp>
#include <cudf/join/join.hpp>
#include <cudf/reshape.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/search.hpp>
#include <cudf/stream_compaction.hpp>

#include <algorithm>

namespace facebook::velox::cudf_velox {

namespace {

// Sums the row counts of zero-column build inputs. A zero-column cuDF table
// cannot represent its row count (num_rows() is derived from its columns), so
// the count is tracked separately. Accumulates in int64 and checks the total
// fits before narrowing to cudf::size_type.
cudf::size_type zeroColumnBuildRows(const std::vector<CudfVectorPtr>& inputs) {
  int64_t numRows{0};
  for (const auto& input : inputs) {
    numRows += input->size();
  }
  VELOX_CHECK_LE(
      numRows,
      std::numeric_limits<cudf::size_type>::max(),
      "Zero-column nested loop join build exceeds cudf::size_type rows: {}",
      numRows);
  return static_cast<cudf::size_type>(numRows);
}

// Returns the cross-join output row count (probe_rows x build_rows) of one
// probe slice. The slicing keeps the product within cudf::size_type (a slice
// of one probe row pairs with the build table at most), so exceeding it is an
// internal error. The product is computed in int64 because both factors are
// int32.
cudf::size_type checkedCrossJoinOutputRows(
    cudf::size_type probeRows,
    cudf::size_type buildRows) {
  auto outputRows =
      static_cast<int64_t>(probeRows) * static_cast<int64_t>(buildRows);
  VELOX_CHECK_LE(
      outputRows,
      std::numeric_limits<cudf::size_type>::max(),
      "Nested loop join slice exceeds cudf::size_type rows: {} x {} = {}",
      probeRows,
      buildRows,
      outputRows);
  return static_cast<cudf::size_type>(outputRows);
}

// Patch 55: the rows [begin, end) of a probe batch. A zero-column view carries
// no rows to slice and is returned as is; its callers pass the slice's row
// count separately, as they do for the whole batch.
cudf::table_view sliceProbeView(
    cudf::table_view probeTableView,
    cudf::size_type begin,
    cudf::size_type end,
    cuda::stream_ref stream) {
  if (probeTableView.num_columns() == 0) {
    return probeTableView;
  }
  return cudf::slice(probeTableView, {begin, end}, stream)[0];
}

} // namespace

void CudfNestedLoopJoinBridge::setData(
    std::optional<CudfNestedLoopJoinBridge::build_data_type> data) {
  std::vector<ContinuePromise> promises;
  {
    std::lock_guard<std::mutex> l(mutex_);
    VELOX_CHECK(!data_.has_value(), "Bridge already has data");
    data_ = std::move(data);
    promises = std::move(promises_); // Extract promises to fulfill outside lock
  }
  notify(std::move(promises)); // Wake up all blocked probe operators
}

// Returns build data if available, otherwise returns a future to wait on.
// Called by probe operators in isBlocked().
std::optional<CudfNestedLoopJoinBridge::build_data_type>
CudfNestedLoopJoinBridge::dataOrFuture(ContinueFuture* future) {
  std::lock_guard<std::mutex> l(mutex_);
  VELOX_CHECK(!cancelled_, "Getting data after the build side is aborted");
  if (data_.has_value()) {
    return data_;
  }
  // Data not ready yet, create a promise that will be fulfilled by setData()
  promises_.emplace_back("CudfNestedLoopJoinBridge::dataOrFuture");
  *future = promises_.back().getSemiFuture();
  return std::nullopt; // Probe will block on the future
}

void CudfNestedLoopJoinBridge::setBuildReadyEvent(
    std::shared_ptr<CudaEvent> buildReadyEvent) {
  std::lock_guard<std::mutex> l(mutex_);
  buildReadyEvent_ = std::move(buildReadyEvent);
}

std::shared_ptr<CudaEvent> CudfNestedLoopJoinBridge::getBuildReadyEvent() {
  std::lock_guard<std::mutex> l(mutex_);
  return buildReadyEvent_;
}

void CudfNestedLoopJoinBridge::setBuildStream(cuda::stream_ref buildStream) {
  std::lock_guard<std::mutex> l(mutex_);
  buildStream_ = buildStream;
}

std::optional<cuda::stream_ref> CudfNestedLoopJoinBridge::getBuildStream() {
  std::lock_guard<std::mutex> l(mutex_);
  return buildStream_;
}

// ============================================================================
// Build Operator Implementation
// ============================================================================
// Accumulates all build-side input batches in GPU memory and transfers them
// to the bridge when all input is received.

CudfNestedLoopJoinBuild::CudfNestedLoopJoinBuild(
    int32_t operatorId,
    exec::DriverCtx* driverCtx,
    std::shared_ptr<const core::NestedLoopJoinNode> joinNode)
    : CudfJoinBuild(
          operatorId,
          driverCtx,
          joinNode,
          "CudfNestedLoopJoinBuild",
          NvtxMethodFlag::kNoMoreInput),
      joinNode_(joinNode) {}

void CudfNestedLoopJoinBuild::buildAndPublish(
    std::vector<CudfVectorPtr> inputs) {
  // Concatenate all input batches into a single cuDF table.
  // getConcatenatedTable throws if the total row count exceeds cudf::size_type
  // limits (~2.1B rows). We don't use getConcatenatedTableBatched here because
  // batching the build side does not prevent output overflow for NLJ: a cross
  // join output is probe_rows × build_rows regardless of how the build is
  // split.
  auto stream = cudfGlobalStreamPool().get_stream();
  auto buildType = joinNode_->sources()[1]->outputType();

  // A zero-column build table reports num_rows() == 0, so track its row count
  // separately from the concatenated table.
  cudf::size_type buildRowCount =
      buildType->size() == 0 ? zeroColumnBuildRows(inputs) : 0;

  auto table = getConcatenatedTable(
      std::move(inputs), buildType, stream, get_output_mr());
  if (buildType->size() > 0) {
    buildRowCount = table->num_rows();
  }

  // Record the build-ready event now, immediately after the build table
  // is materialized on `stream` - not lazily on the probe side - so it
  // captures this exact completion point before `stream` can be recycled
  // by cudfGlobalStreamPool() for unrelated work. Every probe operator
  // instance/batch just waits on this same event before reading buildData_
  // (see CudfNestedLoopJoinProbe::waitForBuildReady()). `stream` is also
  // exposed via setBuildStream() below: buildData_'s eventual free is
  // stream-ordered on `stream` (it was allocated here), so every probe read
  // makes `stream` wait on its own completion first (see
  // CudfNestedLoopJoinProbe::recordReadCompletion()), ensuring that free
  // can't run before all such reads are done.
  auto buildReadyEvent = std::make_shared<CudaEvent>(cudaEventDisableTiming);
  buildReadyEvent->recordFrom(stream);

  // Transfer build data to bridge - this will unblock probe operators.
  auto joinBridge = operatorCtx_->task()->getCustomJoinBridge(
      operatorCtx_->driverCtx()->splitGroupId, planNodeId());
  auto bridge = std::dynamic_pointer_cast<CudfNestedLoopJoinBridge>(joinBridge);

  bridge->setBuildReadyEvent(std::move(buildReadyEvent));
  bridge->setBuildStream(stream);
  bridge->setData(
      std::make_optional(
          CudfNestedLoopJoinBridge::build_data_type{
              std::shared_ptr<cudf::table>(std::move(table)), buildRowCount}));
}

// ============================================================================
// Probe Operator Implementation
// ============================================================================
// Performs the actual nested loop join by combining probe batches with
// build data using cuDF's cross_join or conditional_inner_join APIs.

CudfNestedLoopJoinProbe::CudfNestedLoopJoinProbe(
    int32_t operatorId,
    exec::DriverCtx* driverCtx,
    std::shared_ptr<const core::NestedLoopJoinNode> joinNode)
    : CudfOperatorBase(
          operatorId,
          driverCtx,
          joinNode->outputType(),
          joinNode->id(),
          "CudfNestedLoopJoinProbe",
          nvtx3::rgb{0, 128, 128}, // Teal
          NvtxMethodFlag::kGetOutput | NvtxMethodFlag::kNoMoreInput,
          std::nullopt,
          joinNode),
      joinNode_(joinNode) {
  joinType_ = joinNode_->joinType();
  probeType_ = joinNode_->sources()[0]->outputType();
  buildType_ = joinNode_->sources()[1]->outputType();

  outputLayout_ =
      CudfJoinOutputLayout(probeType_, buildType_, outputType_, joinType_);
}

void CudfNestedLoopJoinProbe::initialize() {
  // Filter construction is deferred from the ctor to avoid memory allocation
  // during driver initialization. Mirrors #17045 for CudfHashJoinProbe.
  Operator::initialize();

  if (!joinNode_->joinCondition()) {
    return;
  }

  auto* const pool = operatorCtx_->pool();

  // Optimize (rewrites + constant folding) the join condition before building
  // the AST so CudfFunctions never see scalar-only operand sets. This carries
  // over the constant folding the exec::ExprSet used to perform.
  auto* const queryCtx = operatorCtx_->execCtx()->queryCtx();
  const auto& config = queryCtx->queryConfig();
  const auto optimizedCondition =
      optimizeForCudf(joinNode_->joinCondition(), queryCtx, pool);
  VELOX_CHECK_NOT_NULL(optimizedCondition);

  if (hasNonAstSubexprSpanningBothSides(
          optimizedCondition, probeType_, buildType_)) {
    useAstFilter_ = false;
    // The condition is evaluated over materialized probe x build pairs, so
    // the evaluator's input is restricted to the columns it references and
    // crossJoinConditionalIndices() gathers only those for every pair.
    const auto referenced = referencedInputFields(optimizedCondition);
    std::vector<std::string> names;
    std::vector<TypePtr> types;
    for (size_t i = 0; i < probeType_->size(); ++i) {
      if (referenced.count(probeType_->nameOf(i)) > 0) {
        probeConditionChannels_.push_back(static_cast<cudf::size_type>(i));
        names.push_back(probeType_->nameOf(i));
        types.push_back(probeType_->childAt(i));
      }
    }
    for (size_t i = 0; i < buildType_->size(); ++i) {
      if (referenced.count(buildType_->nameOf(i)) > 0) {
        buildConditionChannels_.push_back(static_cast<cudf::size_type>(i));
        names.push_back(buildType_->nameOf(i));
        types.push_back(buildType_->childAt(i));
      }
    }
    filterEvaluator_ = createCudfExpression(
        optimizedCondition,
        ROW(std::move(names), std::move(types)),
        pool,
        config);
    hasFilter_ = true;
    return;
  }

  // Convert Velox typed expression to cuDF AST expression tree.
  // The AST will be passed to cudf::conditional_inner_join() for GPU
  // evaluation.
  createAstTree(
      optimizedCondition,
      tree_,
      scalars_,
      probeType_,
      buildType_,
      leftPrecomputeInstructions_,
      rightPrecomputeInstructions_,
      pool,
      config);

  // Set hasFilter_ only after the AST has been fully built so that a throw
  // from createAstTree() does not leave the operator marked as having a filter
  // with a partially-initialized tree.
  hasFilter_ = true;
}

void CudfNestedLoopJoinProbe::doClose() {
  Operator::close();
  // buildData_ needs no wait here: every read of it called
  // recordReadCompletion(), which makes buildStream_ wait on that read's
  // completion, and its stream-ordered free is enqueued on buildStream_ too
  // (it was allocated there), whichever probe instance's reset() below
  // triggers it. Patch 94: that chain covers buildData_ alone.
  // buildPrecomputed_, scalars_ and buildMatchedFlags_ are freed on the
  // streams that made them (the precompute stream, the thread's default
  // stream, the stream of the last flags update), which never waited for the
  // probe streams and the mismatch stream that read them: wait for those
  // readers here, as CudfHashJoinProbe::waitForReadCompletion() does, and
  // independently of cudf.operator_close_syncs_streams.
  for (const auto& stream : readStreams_) {
    stream.sync();
  }
  readStreams_.clear();
  outputQueue_ = {};
  buildData_.reset();
  probeMatchedFlags_.reset();
  buildMatchedFlags_.reset();
  buildPrecomputed_.clear();
  scalars_.clear();
  tree_ = {};
  filterEvaluator_.reset();
}

bool CudfNestedLoopJoinProbe::needsInput() const {
  return !noMoreInput_ && !finished_ && input_ == nullptr &&
      outputQueue_.empty() && buildData_.has_value();
}

void CudfNestedLoopJoinProbe::doAddInput(RowVectorPtr input) {
  // Skip input processing when build is empty for join types with no output.
  if (skipInput_) {
    VELOX_CHECK_NULL(input_);
    return;
  }
  VELOX_CHECK_NULL(input_, "Probe input already set");
  if (input->size() > 0) {
    probeSideEmpty_ = false;
  }
  input_ = std::move(input);
  probeMatchedFlags_.reset();
  probeOffset_ = 0;
  probeSliceRows_ = 0;
}

void CudfNestedLoopJoinProbe::doNoMoreInput() {
  Operator::noMoreInput();

  if (!isRightOrFullJoin()) {
    return;
  }

  // Empty build has no matched flags to merge across peers.
  if (buildEmpty_) {
    return;
  }

  std::vector<ContinuePromise> promises;
  std::vector<std::shared_ptr<exec::Operator>> peerOperators;

  if (!operatorCtx_->allPeersArrived(&peerFuture_, promises, peerOperators)) {
    return;
  }

  SCOPE_EXIT {
    peerOperators.clear();
    for (auto& promise : promises) {
      promise.setValue();
    }
  };

  isLastDriver_ = true;

  // The probe side is empty only if no peer saw a probe row either; an
  // unfiltered join then leaves every build row unmatched (see
  // emitBuildMismatchRows).
  for (const auto& peer : peerOperators) {
    auto* probe = peer->as<CudfNestedLoopJoinProbe>();
    if (probe != nullptr) {
      probeSideEmpty_ = probeSideEmpty_ && probe->probeSideEmpty_;
    }
  }

  // Unfiltered cross_join matches every build row on every probe batch, so
  // every driver's buildMatchedFlags_ would be all-true. Skip the stream-join
  // and peer merge when there is no filter.
  if (!buildEmpty_ && hasFilter_) {
    auto stream = cudfGlobalStreamPool().get_stream();

    // GPU stream synchronization: allPeersArrived synchronizes CPU threads
    // but not GPU streams. A peer's CPU thread may have returned from
    // getOutput() while its GPU work (updating buildMatchedFlags_) is still
    // in flight. join_streams establishes GPU-side ordering.
    std::vector<cuda::stream_ref> inputStreams;
    if (lastProbeStream_.has_value()) {
      inputStreams.push_back(lastProbeStream_.value());
    }
    for (const auto& peer : peerOperators) {
      auto* probe = peer->as<CudfNestedLoopJoinProbe>();
      if (probe != nullptr && probe->lastProbeStream_.has_value()) {
        inputStreams.push_back(probe->lastProbeStream_.value());
      }
    }
    if (!inputStreams.empty()) {
      cudf::detail::join_streams(inputStreams, stream);
    }

    // Merge buildMatchedFlags_ from all peers via BITWISE_OR.
    for (const auto& peer : peerOperators) {
      auto* probe = peer->as<CudfNestedLoopJoinProbe>();
      if (probe == nullptr) {
        continue;
      }
      auto orResult = cudf::binary_operation(
          buildMatchedFlags_->view(),
          probe->buildMatchedFlags_->view(),
          cudf::binary_operator::BITWISE_OR,
          cudf::data_type{cudf::type_id::BOOL8},
          stream,
          get_temp_mr());
      // binary_operation is async on `stream`; the old column destructs via
      // cudaFreeAsync on its allocation stream (not `stream`), so the free
      // can race the kernel. Drain `stream` before the move-assign.
      stream.sync();
      buildMatchedFlags_ = std::move(orResult);
    }
  }
}

bool CudfNestedLoopJoinProbe::isFinished() {
  // Queued output drains before the operator can finish.
  if (!outputQueue_.empty()) {
    return false;
  }
  if (finished_) {
    return true;
  }
  // For right/full join, the last driver must not finish until build mismatch
  // rows have been emitted. Non-last drivers finish normally.
  if (isRightOrFullJoin() && noMoreInput_ && input_ == nullptr) {
    if (!isLastDriver_) {
      return true;
    }
    return buildMismatchEmitted_;
  }
  return false;
}

exec::BlockingReason CudfNestedLoopJoinProbe::isBlocked(
    ContinueFuture* future) {
  // For right/full join: after build data is available, also block on peer
  // probes finishing (allPeersArrived barrier in noMoreInput).
  if (isRightOrFullJoin() && buildData_.has_value()) {
    if (!peerFuture_.valid()) {
      return exec::BlockingReason::kNotBlocked;
    }
    *future = std::move(peerFuture_);
    return exec::BlockingReason::kWaitForJoinProbe;
  }

  if (buildData_.has_value()) {
    return exec::BlockingReason::kNotBlocked;
  }

  auto joinBridge = operatorCtx_->task()->getCustomJoinBridge(
      operatorCtx_->driverCtx()->splitGroupId, planNodeId());
  auto bridge = std::dynamic_pointer_cast<CudfNestedLoopJoinBridge>(joinBridge);
  VELOX_CHECK_NOT_NULL(bridge);
  VELOX_CHECK_NOT_NULL(future);

  buildData_ = bridge->dataOrFuture(future);
  if (!buildData_.has_value()) {
    return exec::BlockingReason::kWaitForJoinBuild;
  }

  buildReadyEvent_ = bridge->getBuildReadyEvent();
  buildStream_ = bridge->getBuildStream();

  if (buildData_->rowCount == 0) {
    buildEmpty_ = true;
    // For inner/right join, set skipInput_ to consume probe batches without
    // processing (prevents upstream exchange hanging). Match CPU NLJ behavior
    // which always consumes input rather than finishing early.
    if (skipProbeOnEmptyBuild()) {
      skipInput_ = true;
    }
  }

  // Initialize build matched flags for filtered right/full join (single BOOL8
  // column with one element per build row, all false). Unfiltered cross_join
  // matches every build row, so flags aren't needed.
  if (isRightOrFullJoin() && hasFilter_ && !buildEmpty_) {
    auto initStream = cudfGlobalStreamPool().get_stream();
    auto numRows = buildData_->rowCount;
    auto falseScalar =
        cudf::numeric_scalar<bool>(false, true, initStream, get_temp_mr());
    buildMatchedFlags_ = cudf::make_column_from_scalar(
        falseScalar, numRows, initStream, get_temp_mr());
    initStream.sync();
  }

  // Precompute build-side sub-expressions for filter evaluation (once, here,
  // since the build table is fixed for the lifetime of this probe operator).
  if (hasFilter_ && !rightPrecomputeInstructions_.empty() && !buildEmpty_) {
    auto precomputeStream = cudfGlobalStreamPool().get_stream();
    waitForBuildReady(precomputeStream);
    auto buildColumnViews = tableViewToColumnViews(buildData_->table->view());
    buildPrecomputed_ = precomputeSubexpressions(
        buildColumnViews,
        rightPrecomputeInstructions_,
        scalars_,
        buildType_,
        precomputeStream);
    buildExtendedView_ =
        makeExtendedTableView(buildData_->table->view(), buildPrecomputed_);
    precomputeStream.sync();
  }

  return exec::BlockingReason::kNotBlocked;
}

void CudfNestedLoopJoinProbe::waitForBuildReady(cuda::stream_ref probeStream) {
  if (buildReadyEvent_ != nullptr) {
    // joinWithBuildBatch() is called once per probe input batch, and each
    // call gets a fresh stream from cudfGlobalStreamPool(). The event was
    // already recorded once by the build side (see
    // CudfNestedLoopJoinBuild::buildAndPublish()); every probe stream that
    // reads build-side data just needs to wait on it, not just the first
    // one - otherwise later batches could start reading before the build
    // data is actually visible on their stream. Matches
    // CudfHashJoinProbe::waitForBuildReady().
    buildReadyEvent_->waitOn(probeStream);
  }
}

void CudfNestedLoopJoinProbe::recordReadCompletion(
    cuda::stream_ref probeStream) {
  if (buildStream_.has_value()) {
    // buildData_'s underlying device memory is allocated on buildStream_
    // (see CudfNestedLoopJoinBuild::buildAndPublish()), so its eventual free
    // is stream-ordered there too, regardless of which probe instance's
    // reference-drop actually triggers it. Recording a completion event
    // from probeStream and waiting on it from buildStream_ chains a
    // dependency: buildStream_ cannot proceed past this point (including
    // to the eventual free) until this read has finished. Every probe
    // batch/instance calls this after reading build-side state, so
    // buildStream_ accumulates a wait for every one of them - matches
    // CudfHashJoinProbe's cudaEvent_/buildStream_ pattern.
    if (!cudaEvent_) {
      cudaEvent_ = std::make_unique<CudaEvent>();
    }
    cudaEvent_->recordFrom(probeStream).waitOn(buildStream_.value());
  }
}

void CudfNestedLoopJoinProbe::noteReadStream(cuda::stream_ref stream) {
  if (std::find(readStreams_.begin(), readStreams_.end(), stream) ==
      readStreams_.end()) {
    readStreams_.push_back(stream);
  }
}

std::pair<std::unique_ptr<cudf::column>, std::unique_ptr<cudf::column>>
CudfNestedLoopJoinProbe::crossJoinConditionalIndices(
    cudf::table_view probeTableView,
    cudf::table_view buildView,
    cuda::stream_ref stream,
    bool needBuildIndices) {
  VELOX_NVTX_FUNC_RANGE();
  auto mr = get_temp_mr();

  const auto numProbeRows = probeTableView.num_rows();
  const auto numBuildRows = buildView.num_rows();
  if (numProbeRows == 0 || numBuildRows == 0) {
    return {
        cudf::make_empty_column(cudf::type_to_id<cudf::size_type>()),
        needBuildIndices
            ? cudf::make_empty_column(cudf::type_to_id<cudf::size_type>())
            : nullptr};
  }
  // The probe slicing keeps the product within cudf::size_type.
  checkedCrossJoinOutputRows(numProbeRows, numBuildRows);

  // repeat() each probe index numBuildRows times, tile() the build range
  // numProbeRows times, matching cudf::cross_join's probe-major row order.
  auto zero = cudf::numeric_scalar<cudf::size_type>(0, true, stream, mr);
  auto one = cudf::numeric_scalar<cudf::size_type>(1, true, stream, mr);
  auto probeRange = cudf::sequence(numProbeRows, zero, one, stream, mr);
  auto buildRange = cudf::sequence(numBuildRows, zero, one, stream, mr);
  auto probeIndicesTable = cudf::repeat(
      cudf::table_view{{probeRange->view()}}, numBuildRows, stream, mr);
  auto buildIndicesTable = cudf::tile(
      cudf::table_view{{buildRange->view()}}, numProbeRows, stream, mr);
  auto probeIndices = std::move(probeIndicesTable->release()[0]);
  auto buildIndices = std::move(buildIndicesTable->release()[0]);

  // Only the columns the condition references are materialized for the
  // pairs; filterEvaluator_ was created over exactly these, probe columns
  // first (see initialize()).
  auto gatheredProbe = cudf::gather(
      probeTableView.select(probeConditionChannels_),
      probeIndices->view(),
      cudf::out_of_bounds_policy::DONT_CHECK,
      stream,
      cudf::memory_resources{mr, get_temp_mr()});
  auto gatheredBuild = cudf::gather(
      buildView.select(buildConditionChannels_),
      buildIndices->view(),
      cudf::out_of_bounds_policy::DONT_CHECK,
      stream,
      cudf::memory_resources{mr, get_temp_mr()});

  std::vector<cudf::column_view> combinedViews;
  auto gatheredProbeView = gatheredProbe->view();
  auto gatheredBuildView = gatheredBuild->view();
  combinedViews.reserve(
      gatheredProbeView.num_columns() + gatheredBuildView.num_columns());
  for (cudf::size_type i = 0; i < gatheredProbeView.num_columns(); ++i) {
    combinedViews.push_back(gatheredProbeView.column(i));
  }
  for (cudf::size_type i = 0; i < gatheredBuildView.num_columns(); ++i) {
    combinedViews.push_back(gatheredBuildView.column(i));
  }

  VELOX_CHECK_NOT_NULL(
      filterEvaluator_,
      "Join filter evaluator must be initialized before "
      "crossJoinConditionalIndices");
  auto filterColumn = filterEvaluator_->eval(combinedViews, stream, mr);
  auto mask = asView(filterColumn);

  auto filteredProbeIndices = cudf::apply_retention_mask(
      cudf::table_view{{probeIndices->view()}}, mask, stream, mr);
  auto probeIndicesCols = filteredProbeIndices->release();

  std::unique_ptr<cudf::column> filteredBuildIndicesCol;
  if (needBuildIndices) {
    auto filteredBuildIndices = cudf::apply_retention_mask(
        cudf::table_view{{buildIndices->view()}}, mask, stream, mr);
    filteredBuildIndicesCol = std::move(filteredBuildIndices->release()[0]);
  }
  return {std::move(probeIndicesCols[0]), std::move(filteredBuildIndicesCol)};
}

std::unique_ptr<cudf::table> CudfNestedLoopJoinProbe::crossJoinZeroColumnBuild(
    cudf::table_view probeView,
    cudf::size_type probeRows,
    cudf::size_type buildRows,
    cuda::stream_ref stream) {
  // With no build columns, the cross join only multiplies probe cardinality:
  // repeat each probe row buildRows times (probe-major, matching
  // cudf::cross_join's row order). The output is exactly the probe output
  // columns in order, so the repeated table is the result.
  auto repeatCounts = cudf::make_column_from_scalar(
      cudf::numeric_scalar<cudf::size_type>(
          buildRows, true, stream, get_temp_mr()),
      probeRows,
      stream,
      get_temp_mr());
  return cudf::repeat(
      probeView.select(outputLayout_.probeColumnIndices()),
      repeatCounts->view(),
      stream,
      get_output_mr());
}

std::unique_ptr<cudf::table> CudfNestedLoopJoinProbe::crossJoinZeroColumnProbe(
    cudf::table_view buildView,
    cudf::size_type probeRows,
    cuda::stream_ref stream) {
  // With no probe columns the cross join only multiplies build cardinality. The
  // pairing is probe-major, so every build row appears once per probe row in
  // build order: that is a tile of the whole build table, not a per-row repeat.
  auto tiled = cudf::tile(
      buildView.select(outputLayout_.buildColumnIndices()),
      probeRows,
      stream,
      get_output_mr());

  // Output column order is arbitrary, so scatter the tiled build columns to
  // their output positions rather than appending them in gather order.
  std::vector<std::unique_ptr<cudf::column>> outCols(outputType_->size());
  auto buildCols = tiled->release();
  outputLayout_.scatterGatheredBuildColumns(outCols, buildCols);
  return std::make_unique<cudf::table>(std::move(outCols));
}

void CudfNestedLoopJoinProbe::sizeProbeSlices(
    cudf::table_view probeTableView,
    cudf::size_type probeRows,
    cudf::size_type buildRows,
    cuda::stream_ref stream) {
  VELOX_CHECK_GT(buildRows, 0);
  auto buildView = buildData_->table->view();
  const auto outputBytes = static_cast<int64_t>(joinOutputBatchBytes());
  const int64_t outputRowBytes =
      estimateRowBytes(
          probeTableView.select(outputLayout_.probeColumnIndices()), stream) +
      estimateRowBytes(
          buildView.select(outputLayout_.buildColumnIndices()), stream);
  outputChunkRows_ = static_cast<size_t>(std::clamp<int64_t>(
      outputBytes / outputRowBytes, 1, static_cast<int64_t>(maxBatchRows())));

  // The pairs of a slice stay within the pairs budget, and, on the paths that
  // materialize every pair of the slice (an unfiltered cross join, or a
  // condition evaluated over the gathered cross product of its columns),
  // within the byte budget as well. A filtered slice's output is gathered in
  // batches of outputChunkRows_ instead.
  int64_t pairsBudget = static_cast<int64_t>(joinMaxPairsPerBatch());
  if (!hasFilter_) {
    pairsBudget = std::min(pairsBudget, outputBytes / outputRowBytes);
  } else if (!useAstFilter_) {
    const int64_t pairBytes =
        static_cast<int64_t>(2 * sizeof(cudf::size_type)) +
        estimateRowBytes(
            probeTableView.select(probeConditionChannels_), stream) +
        estimateRowBytes(buildView.select(buildConditionChannels_), stream);
    pairsBudget = std::min(pairsBudget, outputBytes / pairBytes);
  }
  probeSliceRows_ = static_cast<cudf::size_type>(std::clamp<int64_t>(
      std::max<int64_t>(pairsBudget, 1) / buildRows,
      1,
      std::max<cudf::size_type>(probeRows, 1)));
}

CudfVectorPtr CudfNestedLoopJoinProbe::makeOutput(
    std::unique_ptr<cudf::table> table,
    cudf::size_type numRows,
    cuda::stream_ref stream) {
  return std::make_shared<CudfVector>(
      operatorCtx_->pool(),
      outputType_,
      static_cast<vector_size_t>(numRows),
      std::move(table),
      stream);
}

RowVectorPtr CudfNestedLoopJoinProbe::popOutput() {
  if (outputQueue_.empty()) {
    return nullptr;
  }
  auto output = std::move(outputQueue_.front());
  outputQueue_.pop();
  return output;
}

std::vector<CudfNestedLoopJoinProbe::JoinOutput>
CudfNestedLoopJoinProbe::joinWithBuildBatch(
    cudf::table_view probeTableView,
    cudf::size_type probeRows,
    cudf::table_view buildView,
    cudf::size_type buildRows,
    cuda::stream_ref stream) {
  VELOX_NVTX_FUNC_RANGE();

  // The call site is in doGetOutput(), which already waits for the
  // build-ready event on this same stream before calling in here.

  auto numOutputColumns = outputType_->size();

  // Extend probe view with precomputed columns for filter AST evaluation.
  std::vector<ColumnOrView> leftPrecomputed;
  cudf::table_view extendedProbeView = probeTableView;
  if (hasFilter_ && !leftPrecomputeInstructions_.empty()) {
    auto probeColumnViews = tableViewToColumnViews(probeTableView);
    leftPrecomputed = precomputeSubexpressions(
        probeColumnViews,
        leftPrecomputeInstructions_,
        scalars_,
        probeType_,
        stream);
    extendedProbeView = makeExtendedTableView(probeTableView, leftPrecomputed);
  }
  // Use cached extended build view if build-side precompute was needed.
  const cudf::table_view& extendedBuildView =
      buildPrecomputed_.empty() ? buildView : buildExtendedView_;

  if (hasFilter_) {
    VELOX_CHECK(
        isInitialized(),
        "Filter must be initialized before joinWithBuildBatch");

    // Owning storage for whichever path below produces the index pairs;
    // leftIndicesView/rightIndicesView alias into one of these two.
    std::unique_ptr<rmm::device_uvector<cudf::size_type>> leftIndicesBuffer;
    std::unique_ptr<rmm::device_uvector<cudf::size_type>> rightIndicesBuffer;
    std::unique_ptr<cudf::column> leftIndicesColumn;
    std::unique_ptr<cudf::column> rightIndicesColumn;
    cudf::column_view leftIndicesView;
    cudf::column_view rightIndicesView;

    if (useAstFilter_) {
      std::tie(leftIndicesBuffer, rightIndicesBuffer) =
          cudf::conditional_inner_join(
              extendedProbeView,
              extendedBuildView,
              tree_.back(),
              std::nullopt,
              stream,
              get_temp_mr());

      // At most probe x build pairs of the slice, which the slicing keeps
      // within cudf::size_type.
      VELOX_CHECK_LE(
          static_cast<int64_t>(leftIndicesBuffer->size()),
          std::numeric_limits<cudf::size_type>::max(),
          "Nested loop join slice exceeds cudf::size_type pairs: {}",
          leftIndicesBuffer->size());

      leftIndicesView = cudf::column_view(
          cudf::data_type{cudf::type_to_id<cudf::size_type>()},
          leftIndicesBuffer->size(),
          leftIndicesBuffer->data(),
          nullptr,
          0);
      rightIndicesView = cudf::column_view(
          cudf::data_type{cudf::type_to_id<cudf::size_type>()},
          rightIndicesBuffer->size(),
          rightIndicesBuffer->data(),
          nullptr,
          0);
    } else {
      // Condition spans both sides with a non-AST sub-expression; evaluate
      // it generally against the full cross product instead of driving
      // cudf::conditional_inner_join with an AST tree.
      std::tie(leftIndicesColumn, rightIndicesColumn) =
          crossJoinConditionalIndices(probeTableView, buildView, stream);
      leftIndicesView = leftIndicesColumn->view();
      rightIndicesView = rightIndicesColumn->view();
    }

    // Track which probe rows matched for left/full join mismatch handling.
    // Uses cudf::contains to check which probe row indices [0..N) appear
    // in the join result.
    if (isLeftOrFullJoin()) {
      auto numProbeRows = probeRows;
      auto probeRowSequence = cudf::sequence(
          numProbeRows,
          cudf::numeric_scalar<cudf::size_type>(0, true, stream, get_temp_mr()),
          cudf::numeric_scalar<cudf::size_type>(1, true, stream, get_temp_mr()),
          stream,
          get_temp_mr());

      // The build side is concatenated into a single table (see
      // CudfNestedLoopJoinBuild::buildAndPublish), so joinWithBuildBatch runs
      // exactly once per probe input. probeMatchedFlags_ is the result of
      // this single contains() call; no cross-batch BITWISE_OR is needed.
      probeMatchedFlags_ = cudf::contains(
          leftIndicesView, probeRowSequence->view(), stream, get_temp_mr());
    }

    // Track which build rows matched for right/full join mismatch handling.
    if (isRightOrFullJoin()) {
      auto numBuildRows = buildRows;
      auto buildRowSequence = cudf::sequence(
          numBuildRows,
          cudf::numeric_scalar<cudf::size_type>(0, true, stream, get_temp_mr()),
          cudf::numeric_scalar<cudf::size_type>(1, true, stream, get_temp_mr()),
          stream,
          get_temp_mr());

      auto matchedInBatch = cudf::contains(
          rightIndicesView, buildRowSequence->view(), stream, get_temp_mr());

      auto updatedFlags = cudf::binary_operation(
          buildMatchedFlags_->view(),
          matchedInBatch->view(),
          cudf::binary_operator::BITWISE_OR,
          cudf::data_type{cudf::type_id::BOOL8},
          stream,
          get_temp_mr());
      stream.sync();
      buildMatchedFlags_ = std::move(updatedFlags);
    }

    // Gather only the columns needed for output, in batches within the byte
    // budget: the slice's pairs are bounded, the bytes of their rows are not.
    auto probeGatherView =
        probeTableView.select(outputLayout_.probeColumnIndices());
    auto buildGatherView = buildView.select(outputLayout_.buildColumnIndices());
    const int64_t numPairs = leftIndicesView.size();
    const int64_t chunkRows = std::clamp<int64_t>(
        outputChunkRows_ > 0 ? outputChunkRows_ : maxBatchRows(),
        1,
        std::max<int64_t>(numPairs, 1));

    std::vector<JoinOutput> outputs;
    for (int64_t begin = 0; begin < numPairs; begin += chunkRows) {
      const auto end = std::min(numPairs, begin + chunkRows);
      auto leftChunk = cudf::slice(
          leftIndicesView,
          {static_cast<cudf::size_type>(begin),
           static_cast<cudf::size_type>(end)},
          stream)[0];
      auto rightChunk = cudf::slice(
          rightIndicesView,
          {static_cast<cudf::size_type>(begin),
           static_cast<cudf::size_type>(end)},
          stream)[0];

      auto gatheredProbe = cudf::gather(
          probeGatherView,
          leftChunk,
          cudf::out_of_bounds_policy::DONT_CHECK,
          stream,
          cudf::memory_resources{get_output_mr(), get_temp_mr()});

      auto gatheredBuild = cudf::gather(
          buildGatherView,
          rightChunk,
          cudf::out_of_bounds_policy::DONT_CHECK,
          stream,
          cudf::memory_resources{get_output_mr(), get_temp_mr()});

      std::vector<std::unique_ptr<cudf::column>> outCols(numOutputColumns);
      auto probeCols = gatheredProbe->release();
      auto buildCols = gatheredBuild->release();
      outputLayout_.scatterGatheredProbeColumns(outCols, probeCols);
      outputLayout_.scatterGatheredBuildColumns(outCols, buildCols);
      outputs.push_back(JoinOutput{
          std::make_unique<cudf::table>(std::move(outCols)),
          static_cast<cudf::size_type>(end - begin)});
    }

    recordReadCompletion(stream);
    return outputs;
  }

  // Cross-join output is probe_rows x build_rows of the slice. Both counts
  // are passed in rather than read off the views, because a table with no
  // columns reports num_rows() == 0.
  const auto crossJoinRows = checkedCrossJoinOutputRows(probeRows, buildRows);

  // An unfiltered cross join matches every pair, so each side independently
  // either contributes columns or only multiplies the cardinality.
  std::vector<JoinOutput> outputs;
  if (buildView.num_columns() == 0 && probeTableView.num_columns() == 0) {
    // Nothing to output but the count.
    recordReadCompletion(stream);
    outputs.push_back(
        JoinOutput{std::make_unique<cudf::table>(), crossJoinRows});
    return outputs;
  }
  if (buildView.num_columns() == 0) {
    auto table =
        crossJoinZeroColumnBuild(probeTableView, probeRows, buildRows, stream);
    recordReadCompletion(stream);
    outputs.push_back(JoinOutput{std::move(table), crossJoinRows});
    return outputs;
  }
  if (probeTableView.num_columns() == 0) {
    auto table = crossJoinZeroColumnProbe(buildView, probeRows, stream);
    recordReadCompletion(stream);
    outputs.push_back(JoinOutput{std::move(table), crossJoinRows});
    return outputs;
  }

  auto crossResult =
      cudf::cross_join(probeTableView, buildView, stream, get_output_mr());

  // Cross join matches every row, so no per-row matched flags are needed:
  // probeMatchedFlags_ is only consumed via emitProbeMismatchRows, which is
  // unreachable in the unfiltered path (see doGetOutput). buildMatchedFlags_
  // is skipped in isBlocked for !hasFilter_; emitBuildMismatchRows early-
  // returns in that case.

  auto allCols = crossResult->release();
  auto numProbeCols = probeTableView.num_columns();

  std::vector<std::unique_ptr<cudf::column>> outCols(numOutputColumns);
  outputLayout_.scatterProbeInputColumns(outCols, allCols, 0);
  outputLayout_.scatterBuildInputColumns(outCols, allCols, numProbeCols);

  recordReadCompletion(stream);
  outputs.push_back(JoinOutput{
      std::make_unique<cudf::table>(std::move(outCols)), crossJoinRows});
  return outputs;
}

CudfNestedLoopJoinProbe::JoinOutput
CudfNestedLoopJoinProbe::emitProbeMismatchRows(
    cudf::table_view probeTableView,
    cudf::size_type probeRows,
    cuda::stream_ref stream) {
  cudf::size_type numUnmatched;
  std::unique_ptr<cudf::table> unmatchedProbe;

  if (!probeMatchedFlags_) {
    // No flags means all probe rows are unmatched (empty build case).
    numUnmatched = probeRows;
    if (!outputLayout_.probeColumnIndices().empty()) {
      auto probeGatherView =
          probeTableView.select(outputLayout_.probeColumnIndices());
      unmatchedProbe = std::make_unique<cudf::table>(
          probeGatherView, stream, get_output_mr());
    }
  } else {
    auto matchedMask = probeMatchedFlags_->view();
    if (!outputLayout_.probeColumnIndices().empty()) {
      auto probeGatherView =
          probeTableView.select(outputLayout_.probeColumnIndices());
      unmatchedProbe = cudf::apply_deletion_mask(
          probeGatherView, matchedMask, stream, get_output_mr());
      numUnmatched = static_cast<cudf::size_type>(unmatchedProbe->num_rows());
    } else {
      // No probe columns in output — count unmatched rows from the mask.
      auto countTable = cudf::apply_deletion_mask(
          cudf::table_view{{matchedMask}}, matchedMask, stream, get_temp_mr());
      numUnmatched = static_cast<cudf::size_type>(countTable->num_rows());
    }
  }

  if (numUnmatched == 0) {
    return JoinOutput{nullptr, 0};
  }

  auto numOutputColumns = outputType_->size();
  std::vector<std::unique_ptr<cudf::column>> outCols(numOutputColumns);

  // Place unmatched probe columns at their output positions.
  if (unmatchedProbe) {
    auto probeCols = unmatchedProbe->release();
    outputLayout_.scatterGatheredProbeColumns(outCols, probeCols);
  }

  // Create all-null columns for the build side.
  outputLayout_.fillNullBuildColumns(outCols, numUnmatched, stream);

  // The count travels with the table: with no output columns (a count over
  // the join, for instance) the table itself reports no rows.
  return JoinOutput{
      std::make_unique<cudf::table>(std::move(outCols)), numUnmatched};
}

RowVectorPtr CudfNestedLoopJoinProbe::emitBuildMismatchRows(
    cuda::stream_ref stream) {
  // An unfiltered cross_join pairs every build row with every probe row, so
  // the build side has unmatched rows only when no driver received a probe
  // row at all (probeSideEmpty_, merged across peers in doNoMoreInput): then
  // every build row is unmatched. buildMatchedFlags_ is not allocated in the
  // unfiltered case.
  if (!buildMatchedFlags_ && !probeSideEmpty_) {
    finished_ = true;
    return nullptr;
  }
  // The caller in doGetOutput() already waits for the build-ready event on
  // this stream before calling in here.
  auto& buildTable = buildData_->table;
  auto numOutputColumns = outputType_->size();

  // Select unmatched build rows (deletion mask removes matched rows). The
  // count is kept apart from the table because the output may project no
  // build columns, or no columns at all.
  cudf::size_type numUnmatched;
  std::unique_ptr<cudf::table> unmatchedBuild;
  if (!buildMatchedFlags_) {
    // Unfiltered join over an empty probe side: every build row.
    numUnmatched = buildData_->rowCount;
    if (!outputLayout_.buildColumnIndices().empty()) {
      unmatchedBuild = std::make_unique<cudf::table>(
          buildTable->view().select(outputLayout_.buildColumnIndices()),
          stream,
          get_output_mr());
    }
  } else if (!outputLayout_.buildColumnIndices().empty()) {
    auto matchedMask = buildMatchedFlags_->view();
    auto buildGatherView =
        buildTable->view().select(outputLayout_.buildColumnIndices());
    unmatchedBuild = cudf::apply_deletion_mask(
        buildGatherView, matchedMask, stream, get_output_mr());
    numUnmatched = static_cast<cudf::size_type>(unmatchedBuild->num_rows());
  } else {
    // No build columns in output: count unmatched rows from the mask.
    auto matchedMask = buildMatchedFlags_->view();
    auto countTable = cudf::apply_deletion_mask(
        cudf::table_view{{matchedMask}}, matchedMask, stream, get_temp_mr());
    numUnmatched = static_cast<cudf::size_type>(countTable->num_rows());
  }

  finished_ = true;
  if (numUnmatched == 0) {
    recordReadCompletion(stream);
    return nullptr;
  }

  std::vector<std::unique_ptr<cudf::column>> outCols(numOutputColumns);

  // Create all-null columns for the probe side.
  outputLayout_.fillNullProbeColumns(outCols, numUnmatched, stream);

  // Place unmatched build columns at their output positions.
  if (unmatchedBuild) {
    auto buildCols = unmatchedBuild->release();
    outputLayout_.scatterGatheredBuildColumns(outCols, buildCols);
  }

  auto out = std::make_unique<cudf::table>(std::move(outCols));
  // numUnmatched, not out->num_rows(): a zero-column output reports no rows.
  auto size = static_cast<vector_size_t>(numUnmatched);
  recordReadCompletion(stream);
  return std::make_shared<CudfVector>(
      operatorCtx_->pool(), outputType_, size, std::move(out), stream);
}

RowVectorPtr CudfNestedLoopJoinProbe::doGetOutput() {
  // Drain the output batches queued by an earlier call before anything else.
  if (!outputQueue_.empty()) {
    return popOutput();
  }

  if (!input_) {
    // Right/full join: after all probe inputs, the last driver emits
    // unmatched build rows with null probe columns.
    if (isRightOrFullJoin() && noMoreInput_ && isLastDriver_ &&
        !buildMismatchEmitted_) {
      buildMismatchEmitted_ = true;
      auto stream = cudfGlobalStreamPool().get_stream();
      // Fresh pool stream - must wait for the build-ready event before
      // emitBuildMismatchRows() reads buildData_.
      waitForBuildReady(stream);
      // Patch 94: it reads buildMatchedFlags_; doClose() waits for it.
      noteReadStream(stream);
      return emitBuildMismatchRows(stream);
    }
    if (noMoreInput_) {
      finished_ = true;
    }
    return nullptr;
  }

  VELOX_CHECK(buildData_.has_value(), "Build data not available in getOutput");
  auto cudfInput = std::dynamic_pointer_cast<CudfVector>(input_);
  VELOX_CHECK_NOT_NULL(cudfInput);
  // The probe batch's cardinality, taken from the vector rather than from its
  // table: a batch with no columns reports num_rows() == 0 however many rows it
  // holds. This mirrors buildData_->rowCount on the build side.
  const auto probeRows = static_cast<cudf::size_type>(cudfInput->size());
  auto stream = cudfInput->stream();
  lastProbeStream_ = stream;
  // Patch 94: the batch's kernels read buildPrecomputed_ and scalars_ and
  // update buildMatchedFlags_; doClose() waits for the stream.
  noteReadStream(stream);
  // Wait once here for the rest of doGetOutput(): the LeftSemiProject path
  // below and joinWithBuildBatch() further down both read buildData_ on
  // this same stream.
  waitForBuildReady(stream);
  auto probeTableView = cudfInput->getTableView();

  // LeftSemiProject: emit all probe rows with a boolean match column.
  if (joinType_ == core::JoinType::kLeftSemiProject) {
    // CudfVector::size(), not the view: a zero-column probe batch reports no
    // rows, which would emit an empty match-flag column for every row present.
    auto numProbeRows = probeRows;

    std::unique_ptr<cudf::column> matchFlags;
    if (buildEmpty_ || !hasFilter_) {
      // No filter + non-empty build: all probe rows match (true).
      // Empty build: no probe rows match (false).
      auto scalar =
          cudf::numeric_scalar<bool>(!buildEmpty_, true, stream, get_temp_mr());
      matchFlags = cudf::make_column_from_scalar(
          scalar, numProbeRows, stream, get_temp_mr());
    } else if (useAstFilter_) {
      // Filtered: compute matched probe indices against the single build
      // table. The semi join yields at most one index per probe row, so no
      // slicing is needed.
      // Extend probe view with precomputed columns if needed.
      std::vector<ColumnOrView> leftPrecomputed;
      cudf::table_view extendedProbeView = probeTableView;
      if (!leftPrecomputeInstructions_.empty()) {
        auto probeColumnViews = tableViewToColumnViews(probeTableView);
        leftPrecomputed = precomputeSubexpressions(
            probeColumnViews,
            leftPrecomputeInstructions_,
            scalars_,
            probeType_,
            stream);
        extendedProbeView =
            makeExtendedTableView(probeTableView, leftPrecomputed);
      }
      const cudf::table_view& extendedBuildView = buildPrecomputed_.empty()
          ? buildData_->table->view()
          : buildExtendedView_;

      auto matchedIndicesBuffer = cudf::conditional_left_semi_join(
          extendedProbeView,
          extendedBuildView,
          tree_.back(),
          {},
          stream,
          get_temp_mr());

      if (matchedIndicesBuffer->size() == 0) {
        auto falseScalar =
            cudf::numeric_scalar<bool>(false, true, stream, get_temp_mr());
        matchFlags = cudf::make_column_from_scalar(
            falseScalar, numProbeRows, stream, get_temp_mr());
      } else {
        // Build a sequence [0..numProbeRows) and check which indices
        // appear in the semi-join result.
        auto matchedIndicesView = cudf::column_view(
            cudf::data_type{cudf::type_to_id<cudf::size_type>()},
            matchedIndicesBuffer->size(),
            matchedIndicesBuffer->data(),
            nullptr,
            0);
        auto probeRowSequence = cudf::sequence(
            numProbeRows,
            cudf::numeric_scalar<cudf::size_type>(
                0, true, stream, get_temp_mr()),
            cudf::numeric_scalar<cudf::size_type>(
                1, true, stream, get_temp_mr()),
            stream,
            get_temp_mr());
        matchFlags = cudf::contains(
            matchedIndicesView,
            probeRowSequence->view(),
            stream,
            get_temp_mr());
      }
    } else {
      // Condition spans both sides with a non-AST sub-expression; a probe row
      // "matches" (for the semi-join match flag) if it appears at all among
      // the filtered cross-product probe indices of its slice. The cross
      // product is materialized, so the probe is evaluated slice by slice
      // within the pairs budget; each slice's flags are a slice of the
      // batch's. Build indices aren't needed here, so skip computing them.
      sizeProbeSlices(
          probeTableView, numProbeRows, buildData_->rowCount, stream);
      std::vector<std::unique_ptr<cudf::column>> sliceFlags;
      for (int64_t begin = 0; begin < numProbeRows; begin += probeSliceRows_) {
        const auto end = static_cast<cudf::size_type>(
            std::min<int64_t>(numProbeRows, begin + probeSliceRows_));
        const auto sliceBegin = static_cast<cudf::size_type>(begin);
        auto sliceView =
            sliceProbeView(probeTableView, sliceBegin, end, stream);
        auto [sliceProbeIndices, unusedBuildIndices] =
            crossJoinConditionalIndices(
                sliceView,
                buildData_->table->view(),
                stream,
                /*needBuildIndices=*/false);
        auto sliceRowSequence = cudf::sequence(
            end - sliceBegin,
            cudf::numeric_scalar<cudf::size_type>(
                0, true, stream, get_temp_mr()),
            cudf::numeric_scalar<cudf::size_type>(
                1, true, stream, get_temp_mr()),
            stream,
            get_temp_mr());
        sliceFlags.push_back(cudf::contains(
            sliceProbeIndices->view(),
            sliceRowSequence->view(),
            stream,
            get_temp_mr()));
      }
      if (sliceFlags.empty()) {
        matchFlags = cudf::make_empty_column(cudf::type_id::BOOL8);
      } else if (sliceFlags.size() == 1) {
        matchFlags = std::move(sliceFlags[0]);
      } else {
        std::vector<cudf::column_view> sliceFlagViews;
        sliceFlagViews.reserve(sliceFlags.size());
        for (const auto& flags : sliceFlags) {
          sliceFlagViews.push_back(flags->view());
        }
        matchFlags = cudf::concatenate(sliceFlagViews, stream, get_temp_mr());
      }
    }

    // Copy match flags into output memory resource since they go into the
    // output table passed downstream.
    auto outputMatchFlags = std::make_unique<cudf::column>(
        matchFlags->view(), stream, get_output_mr());

    // Assemble output: probe columns at their mapped positions + match column
    // at the last position.
    auto probeGatherView =
        probeTableView.select(outputLayout_.probeColumnIndices());
    auto gatheredProbe =
        std::make_unique<cudf::table>(probeGatherView, stream, get_output_mr());
    auto probeCols = gatheredProbe->release();

    auto numOutputColumns = outputType_->size();
    std::vector<std::unique_ptr<cudf::column>> outCols(numOutputColumns);
    outputLayout_.scatterGatheredProbeColumns(outCols, probeCols);
    outCols[numOutputColumns - 1] = std::move(outputMatchFlags);

    auto result = std::make_unique<cudf::table>(std::move(outCols));
    input_.reset();

    // Unconditional even though buildData_/buildPrecomputed_ are only
    // actually read in the hasFilter_ branch above - a harmless no-op link
    // in the other case, and much simpler than conditionally tracking it.
    recordReadCompletion(stream);
    if (result->num_rows() == 0) {
      return nullptr;
    }
    auto size = static_cast<cudf::size_type>(result->num_rows());
    return makeOutput(std::move(result), size, stream);
  }

  if (!buildEmpty_) {
    if (probeRows == 0) {
      input_.reset();
      return nullptr;
    }
    const auto buildRows = buildData_->rowCount;

    // A zero-column cudf table cannot carry its logical row count. For an
    // unfiltered inner cross join, cardinality is probe rows x build rows,
    // emitted as count-only batches of at most maxBatchRows() rows (a slice
    // of one probe row counts the build rows, which fit by construction).
    // Filtered and outer joins require separate matched/mismatch accounting.
    // TODO: Add zero-column output support for filtered and outer nested loop
    // joins.
    if (joinType_ == core::JoinType::kInner && !hasFilter_ &&
        outputType_->size() == 0) {
      const auto sliceRows = static_cast<cudf::size_type>(std::clamp<int64_t>(
          static_cast<int64_t>(maxBatchRows()) / buildRows,
          1,
          probeRows - probeOffset_));
      probeOffset_ += sliceRows;
      if (probeOffset_ >= probeRows) {
        input_.reset();
        probeOffset_ = 0;
      }
      const auto outputRows = checkedCrossJoinOutputRows(sliceRows, buildRows);
      return makeOutput(std::make_unique<cudf::table>(), outputRows, stream);
    }

    // Join the probe batch slice by slice against the single build table, one
    // slice per call. A slice may produce several output batches; the first
    // is returned and the rest queued. A slice without output continues with
    // the next one: the driver takes an empty result while the input is
    // incomplete as an error.
    if (probeSliceRows_ == 0) {
      sizeProbeSlices(probeTableView, probeRows, buildRows, stream);
    }
    auto buildView = buildData_->table->view();
    while (probeOffset_ < probeRows) {
      const auto begin = probeOffset_;
      const auto end = static_cast<cudf::size_type>(std::min<int64_t>(
          probeRows, static_cast<int64_t>(begin) + probeSliceRows_));
      probeOffset_ = end;
      const auto sliceRows = end - begin;
      auto sliceView = sliceProbeView(probeTableView, begin, end, stream);

      auto outputs = joinWithBuildBatch(
          sliceView, sliceRows, buildView, buildRows, stream);
      if (isLeftOrFullJoin() && hasFilter_) {
        // The build side is a single table, so a probe row's match status is
        // final after its slice: emit the slice's unmatched probe rows with
        // null build columns right away.
        auto mismatchResult =
            emitProbeMismatchRows(sliceView, sliceRows, stream);
        probeMatchedFlags_.reset();
        if (mismatchResult.numRows > 0) {
          outputs.push_back(std::move(mismatchResult));
        }
      }
      const bool inputDone = probeOffset_ >= probeRows;
      if (inputDone) {
        // Every output of this input is materialized, so its memory can go
        // before the output is handed out (cudfInput keeps the view valid
        // until this call returns).
        input_.reset();
        probeOffset_ = 0;
      }

      CudfVectorPtr first;
      for (auto& output : outputs) {
        if (output.numRows == 0) {
          continue;
        }
        auto vector =
            makeOutput(std::move(output.table), output.numRows, stream);
        if (first == nullptr) {
          first = std::move(vector);
        } else {
          outputQueue_.push(std::move(vector));
        }
      }
      if (first != nullptr) {
        return first;
      }
      if (inputDone) {
        // The last slice produced nothing: the input is consumed. (The loop
        // condition reads probeOffset_, which was just reset for the next
        // input, so it must not decide this.)
        break;
      }
    }
    return nullptr;
  }

  // Left/full join with empty build: emit all probe rows as mismatches.
  if (isLeftOrFullJoin()) {
    auto mismatchResult =
        emitProbeMismatchRows(probeTableView, probeRows, stream);
    input_.reset();
    probeMatchedFlags_.reset();
    if (mismatchResult.numRows > 0) {
      return makeOutput(
          std::move(mismatchResult.table), mismatchResult.numRows, stream);
    }
    return nullptr;
  }

  input_.reset();
  return nullptr;
}

// BridgeTranslator implementation
std::unique_ptr<exec::Operator> CudfNestedLoopJoinBridgeTranslator::toOperator(
    exec::DriverCtx* ctx,
    int32_t id,
    const core::PlanNodePtr& node) {
  if (auto joinNode =
          std::dynamic_pointer_cast<const core::NestedLoopJoinNode>(node)) {
    return std::make_unique<CudfNestedLoopJoinProbe>(id, ctx, joinNode);
  }
  return nullptr;
}

std::unique_ptr<exec::JoinBridge>
CudfNestedLoopJoinBridgeTranslator::toJoinBridge(
    const core::PlanNodePtr& /* node */) {
  return std::make_unique<CudfNestedLoopJoinBridge>();
}

exec::OperatorSupplier CudfNestedLoopJoinBridgeTranslator::toOperatorSupplier(
    const core::PlanNodePtr& node) {
  if (auto joinNode =
          std::dynamic_pointer_cast<const core::NestedLoopJoinNode>(node)) {
    return [joinNode](int32_t operatorId, exec::DriverCtx* ctx) {
      return std::make_unique<CudfNestedLoopJoinBuild>(
          operatorId, ctx, joinNode);
    };
  }
  return nullptr;
}

} // namespace facebook::velox::cudf_velox
