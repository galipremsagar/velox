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

#include "velox/experimental/cudf/exec/CudfJoin.h"
#include "velox/experimental/cudf/exec/CudfJoinBuild.h"
#include "velox/experimental/cudf/exec/CudfOperator.h"
#include "velox/experimental/cudf/exec/JoinNullKeys.h"
#include "velox/experimental/cudf/expression/AstExpression.h"
#include "velox/experimental/cudf/expression/AstExpressionUtils.h"
#include "velox/experimental/cudf/vector/CudfVector.h"

#include "velox/core/PlanNode.h"
#include "velox/exec/JoinBridge.h"
#include "velox/exec/Operator.h"
#include "velox/vector/ComplexVector.h"

#include <cudf/ast/expressions.hpp>
#include <cudf/copying.hpp>
#include <cudf/join/hash_join.hpp>
#include <cudf/table/table.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda/stream>

#include <functional>
#include <memory>
#include <optional>
#include <queue>
#include <vector>

namespace facebook::velox::cudf_velox {

class CudaEvent;
class CudfExpression;

/**
 * @brief Bridge for transferring build-side hash tables between build and probe
 * operators.
 *
 * This bridge manages the lifecycle of CUDF hash join objects and ensures
 * proper synchronization between build and probe phases. It stores the
 * constructed hash tables and hash join objects created from build-side data,
 * making them available to probe operators across different driver threads.
 *
 * The bridge handles batched hash tables when build data exceeds
 * cudf::size_type limits, and manages CUDA stream coordination between build
 * and probe operations.
 */
class CudfHashJoinBridge : public exec::JoinBridge {
 public:
  // The bridge transfers all build side batches and the hash join objects
  // constructed from them to the probe operator
  /** @brief Hash tables paired with their corresponding join objects for
   * batched processing */
  using hash_type = std::pair<
      std::vector<std::shared_ptr<cudf::table>>,
      std::vector<std::shared_ptr<cudf::hash_join>>>;

  void setHashTable(std::optional<hash_type> hashObject);

  std::optional<hash_type> hashOrFuture(ContinueFuture* future);

  // Store and retrieve the CUDA stream used for building the hash join.
  void setBuildStream(cuda::stream_ref buildStream);

  std::optional<cuda::stream_ref> getBuildStream();

  void setBuildReadyEvent(std::shared_ptr<CudaEvent> buildReadyEvent);

  std::shared_ptr<CudaEvent> getBuildReadyEvent();

 private:
  /** @brief Hash tables and join objects transferred from build to probe
   * operators */
  std::optional<hash_type> hashObject_;
  /** @brief CUDA stream used by build operator for proper synchronization */
  std::optional<cuda::stream_ref> buildStream_;
  /** @brief Event recorded after build-side CUDA work is ready for probes */
  std::shared_ptr<CudaEvent> buildReadyEvent_;
};

/**
 * @brief Build operator that constructs CUDF hash tables from build-side input
 * data.
 *
 * This operator accumulates all build-side input batches and constructs hash
 * tables when all input is received. It handles batching when data exceeds
 * cudf::size_type limits and coordinates with other driver threads to ensure
 * only one driver performs the final hash table construction. The constructed
 * hash tables are transferred to probe operators via CudfHashJoinBridge.
 */
class CudfHashJoinBuild : public CudfJoinBuild {
 public:
  CudfHashJoinBuild(
      int32_t operatorId,
      exec::DriverCtx* driverCtx,
      std::shared_ptr<const core::HashJoinNode> joinNode);

 protected:
  CudfVectorPtr prepareInput(CudfVectorPtr input) override;
  void buildAndPublish(std::vector<CudfVectorPtr> inputs) override;

 private:
  std::shared_ptr<const core::HashJoinNode> joinNode_;

  // The build key columns' positions in the build input.
  std::vector<cudf::size_type> buildKeyIndices_;

  // Patch 142: true when a build row with a NULL key can neither match a
  // probe row nor be output by this join, so it is dropped on arrival.
  bool dropNullKeyRows_{false};
};

/**
 * @brief Probe operator that performs CUDF hash join operations on probe-side
 * input.
 *
 * This operator receives hash tables from CudfHashJoinBuild via the bridge and
 * performs join operations on probe-side input data. It supports all standard
 * join types (inner, left, right, anti, semi) with optional filter conditions.
 * The operator handles stream synchronization between build and probe phases,
 * manages right join state across multiple drivers, and supports batched
 * processing for large datasets.
 */
class CudfHashJoinProbe : public CudfOperatorBase {
 public:
  using hash_type = CudfHashJoinBridge::hash_type;

  CudfHashJoinProbe(
      int32_t operatorId,
      exec::DriverCtx* driverCtx,
      std::shared_ptr<const core::HashJoinNode> joinNode);

  /// Defined out of line: probeProgress_ holds a type complete only in the
  /// implementation file.
  ~CudfHashJoinProbe() override;

  void initialize() override;

  bool needsInput() const override;

  bool skipProbeOnEmptyBuild() const;

  exec::BlockingReason isBlocked(ContinueFuture* future) override;

  /// Returns true if the join type is supported by cudf hash join.
  /// Supported types:
  /// - Inner, Left, Right, Full joins
  /// - Left/Right Semi Filter joins
  /// - Left Semi Project join (excluding null-aware join with filter)
  /// - Anti join (non-null-aware, or null-aware without filter)
  /// Note: Right Semi Project, and null-aware left semi-project join with
  /// filter not yet supported.
  static bool isSupportedJoinType(core::JoinType joinType) {
    return joinType == core::JoinType::kInner ||
        joinType == core::JoinType::kLeft ||
        joinType == core::JoinType::kAnti ||
        joinType == core::JoinType::kLeftSemiFilter ||
        joinType == core::JoinType::kLeftSemiProject ||
        joinType == core::JoinType::kRight ||
        joinType == core::JoinType::kRightSemiFilter ||
        joinType == core::JoinType::kFull;
  }

  bool isFinished() override;

 protected:
  void doAddInput(RowVectorPtr input) override;
  RowVectorPtr doGetOutput() override;
  void doNoMoreInput() override;
  void doClose() override;

 private:
  void waitForBuildReady(cuda::stream_ref stream);

  /// Registers a stream that is about to read hashObject_, rightMatchedFlags_,
  /// scalars_, tree_, or filterEvaluator_. Must be called before submitting
  /// those reads so that creating the stream's completion event cannot fail
  /// once work is in flight.
  void registerReadStream(cuda::stream_ref stream);

  /// Records the stream's completion event after this operator's last read on
  /// it has been submitted. Re-recording on a reused stream is sufficient
  /// because stream ordering makes the latest recording cover earlier batches.
  void recordReadCompletion(cuda::stream_ref stream) noexcept;

  /// Host-waits for every registered stream's reads, then clears the tracker
  /// so later isFinished()/doClose() calls do not wait again.
  void waitForReadCompletion();

  struct ReadStream;
  ReadStream* findReadStream(cuda::stream_ref stream);

  std::shared_ptr<const core::HashJoinNode> joinNode_;
  /** @brief Hash tables and join objects received from build operator */
  std::optional<hash_type> hashObject_;

  // Filter related members
  /** @brief Whether to use AST-based filtering (false if filter spans both
   * sides or if filter deals with decimal types) */
  bool useAstFilter_{true};
  /** @brief CUDF AST tree for join filter evaluation */
  cudf::ast::tree tree_;
  /** @brief Scalar values used in filter expressions */
  std::vector<std::unique_ptr<cudf::scalar>> scalars_;
  /** @brief Precompute instructions for left (probe) table columns */
  std::vector<PrecomputeInstruction> leftPrecomputeInstructions_;
  /** @brief Precompute instructions for right (build) table columns */
  std::vector<PrecomputeInstruction> rightPrecomputeInstructions_;
  /** @brief Row type for probe table (needed for precomputation) */
  RowTypePtr probeType_;
  /** @brief Row type for build table (needed for precomputation) */
  RowTypePtr buildType_;
  /** @brief Cached evaluator for post-join filter column */
  std::shared_ptr<CudfExpression> filterEvaluator_;

  bool rightPrecomputed_{false};

  // Batched probe inputs needed for right join
  std::vector<CudfVectorPtr> inputs_;
  ContinueFuture future_{ContinueFuture::makeEmpty()};

  /** @brief Column indices for join keys in left (probe) table */
  std::vector<cudf::size_type> leftKeyIndices_;
  /** @brief Column indices for join keys in right (build) table */
  std::vector<cudf::size_type> rightKeyIndices_;
  CudfJoinOutputLayout outputLayout_;
  bool finished_{false};

  /// Materialized output batches waiting to be returned from doGetOutput().
  /// Filled by the eager join paths (non-AST filters, semi and anti joins,
  /// unmatched probe/build rows) and by batches split at maxBatchRows().
  /// Drained before new probe input is accepted.
  std::queue<CudfVectorPtr> outputQueue_;

  /// True if any build table has NULL values in join key columns.
  /// Used for null-aware LEFT SEMI PROJECT to determine match column
  /// nullability.
  bool buildSideHasNullKeys_{false};

  // Copied from HashProbe.h
  // Indicates whether to skip probe input data processing or not. It only
  // applies for a specific set of join types (see skipProbeOnEmptyBuild()), and
  // the build table is empty and the probe input is read from non-spilled
  // source. This ensures the hash probe operator keeps running until all the
  // probe input from the sources have been processed. It prevents the exchange
  // hanging problem at the producer side caused by the early query finish.
  bool skipInput_{false};

  /** @brief CUDA stream from build operator for synchronization */
  std::optional<cuda::stream_ref> buildStream_;
  /** @brief Event recorded after build-side CUDA work is ready for probes */
  std::shared_ptr<CudaEvent> buildReadyEvent_;
  /** @brief CUDA event for coordinating stream synchronization */
  std::unique_ptr<CudaEvent> cudaEvent_;

  // Streaming right join state
  // Per-build-table flags indicating whether a build row has had at least one
  // left match.
  /** @brief Flags tracking which build rows have been matched (for right joins)
   */
  std::vector<std::unique_ptr<cudf::column>> rightMatchedFlags_;

  /// Cached precomputed columns for right (build) tables
  std::vector<std::vector<ColumnOrView>> cachedRightPrecomputed_;
  /// Cached extended views for right tables (original + precomputed columns)
  std::vector<cudf::table_view> cachedExtendedRightViews_;

  // For Right joins, only one driver collects the unmatched rows mask and
  // emits. This value is set true only for that driver. See noMoreInput
  bool isLastDriver_{false};

  /// CUDA stream used during the last getOutput() probe operation. Set only
  /// for right/full joins, and only for drivers that process at least one probe
  /// batch. Used in noMoreInput() to synchronize GPU streams across drivers
  /// before combining rightMatchedFlags_. Drivers with no probe input are safe
  /// to skip: the driver loop guarantees all addInput batches are consumed by
  /// getOutput() before noMoreInput() fires, and unset flags remain in their
  /// host-synchronized all-false init state with no pending GPU work.
  std::optional<cuda::stream_ref> lastProbeStream_;

  struct ReadStream {
    cuda::stream_ref stream;
    std::unique_ptr<CudaEvent> completion;
    /// Registered but not yet recorded. Only stays true if recording failed,
    /// in which case cleanup falls back to synchronizing the whole stream.
    bool pending{false};
  };

  /// One reusable completion event per stream this probe instance has read
  /// shared or operator-owned state on. Streams are tracked independently so
  /// probe batches on different pool streams can overlap; they only converge
  /// in waitForReadCompletion(). Bounded by the global stream pool size, so a
  /// linear search is sufficient.
  std::vector<ReadStream> readStreams_;

  static constexpr auto oobPolicy = cudf::out_of_bounds_policy::NULLIFY;

  struct JoinOutput {
    std::unique_ptr<cudf::table> table;
    vector_size_t numRows;
  };

  /// A pair of join index vectors whose gather is deferred to doGetOutput().
  /// gatherPendingBatch() consumes an entry in sub-ranges of at most
  /// maxBatchRows() rows, advancing 'offset' and popping the entry once it is
  /// fully consumed, so a single probe batch whose join fan-out exceeds
  /// cudf::size_type rows is emitted as several output batches.
  struct PendingIndices {
    std::unique_ptr<rmm::device_uvector<cudf::size_type>> leftIndices;
    std::unique_ptr<rmm::device_uvector<cudf::size_type>> rightIndices;
    size_t offset{0};
    /// Index of the build table (and hash object) the right indices refer to.
    size_t buildChunkIndex{0};

    size_t remaining() const {
      return leftIndices->size() - offset;
    }
  };

  /// Deferred index pairs for the current probe input, in emission order. While
  /// non-empty, input_ is kept alive because the pairs index into it.
  std::queue<PendingIndices> pendingIndices_;

  /// Patch 55: state of the budgeted probe of the current input (inner, left,
  /// right and full joins). The probe batch is joined in ranges of probe rows
  /// whose match counts fit joinMaxPairsPerBatch(), one range per
  /// doGetOutput() call once the previous range's output has drained, so the
  /// index vectors never hold more than the budget. Defined in the
  /// implementation file; non-null from the first range of an input until its
  /// last range has been consumed, during which needsInput() is false and
  /// input_ stays alive (the match context views its keys).
  struct ProbeProgress;
  std::unique_ptr<ProbeProgress> probeProgress_;

  /// Index pairs of one probe range against one build table. The left indices
  /// refer to the whole probe batch, as libcudf's partitioned joins return
  /// them, so they gather from input_ unchanged.
  struct RangeIndices {
    std::unique_ptr<rmm::device_uvector<cudf::size_type>> leftIndices;
    std::unique_ptr<rmm::device_uvector<cudf::size_type>> rightIndices;
    size_t buildChunkIndex{0};
  };

  /// Rows per gathered output batch for the current probe input:
  /// joinOutputBatchBytes() over the estimated bytes of an output row, at most
  /// maxBatchRows(). Zero until the first budgeted probe sets it.
  size_t outputChunkRows_{0};

  /// Rows per gather of the non-AST filter path for the current probe input,
  /// which materializes every column of both sides, so it is estimated from
  /// all columns rather than the output ones.
  size_t filterChunkRows_{0};

  /// Starts the budgeted probe of one input: precomputes the probe-side filter
  /// columns, creates the probe match tracker when the join needs one, sizes
  /// the output chunks and prepares the ranges of the first build table.
  void startProbe(cudf::table_view leftTableView, cuda::stream_ref stream);

  /// Computes the match context of the probe keys against build table
  /// 'buildIndex' and cuts the probe rows into ranges within the pairs budget.
  void prepareBuildTableRanges(size_t buildIndex, cuda::stream_ref stream);

  /// Joins ranges of the current input until some output is pending in
  /// pendingIndices_ or outputQueue_, or the input is complete, in which case
  /// the unmatched probe rows (left and full joins) are queued and
  /// probeProgress_ is reset. Never leaves the batch incomplete without output:
  /// the driver would otherwise call doGetOutput() again at once.
  void advanceProbe(cuda::stream_ref stream);

  /// Queues the probe rows that matched nothing, with NULL build columns.
  void finishProbe(cuda::stream_ref stream);

  // Each range method consumes the index pairs of one probe range against one
  // build table and deposits its result into pendingIndices_ (index pairs
  // gathered lazily by doGetOutput()) and/or outputQueue_ (materialized
  // batches). Nothing is returned directly; doGetOutput() drains the queues.

  /// Inner join: unfiltered and AST-filtered pairs go to pendingIndices_; a
  /// non-AST filter is applied eagerly in bounded chunks and queued in
  /// outputQueue_.
  void innerJoinRange(RangeIndices range, cuda::stream_ref stream);

  /// Left join: like innerJoinRange, additionally recording the matched probe
  /// rows in the tracker, unless the range came from a partitioned left join
  /// whose pairs already carry the unmatched probe rows.
  void leftJoinRange(RangeIndices range, cuda::stream_ref stream);

  /// Right join: records the matched build rows in rightMatchedFlags_;
  /// unfiltered pairs go to pendingIndices_, filtered output is materialized
  /// into outputQueue_.
  void rightJoinRange(RangeIndices range, cuda::stream_ref stream);

  /// Full join: records matched rows of both sides; pairs go to
  /// pendingIndices_. Requires AST filter support.
  void fullJoinRange(RangeIndices range, cuda::stream_ref stream);
  /**
   * @brief Performs left semi filter join between probe table and all build
   * tables. The result is bounded by the probe input size and is queued in
   * outputQueue_ as a single batch.
   * @param leftTableView Probe-side table view to join
   * @param stream CUDA stream for operations
   */
  void leftSemiFilterJoin(
      cudf::table_view leftTableView,
      cuda::stream_ref stream);
  /**
   * @brief Performs left semi project join between probe table and all build
   * tables. Queues all probe rows with a boolean match column indicating
   * whether each row has a match on the build side.
   * @param leftTableView Probe-side table view to join
   * @param stream CUDA stream for operations
   */
  void leftSemiProjectJoin(
      cudf::table_view leftTableView,
      cuda::stream_ref stream);
  /**
   * @brief Performs right semi filter join between probe table and all build
   * tables. Queues the result in outputQueue_.
   * @param leftTableView Probe-side table view to join
   * @param stream CUDA stream for operations
   */
  void rightSemiFilterJoin(
      cudf::table_view leftTableView,
      cuda::stream_ref stream);
  /**
   * @brief Performs anti join between probe table and all build tables.
   * Queues the result in outputQueue_.
   * @param leftTableView Probe-side table view to join
   * @param stream CUDA stream for operations
   */
  void antiJoin(cudf::table_view leftTableView, cuda::stream_ref stream);
  /**
   * @brief Constructs join output table without applying filter conditions.
   * @param leftTableView Input probe table view
   * @param leftIndicesCol Column of indices into left table
   * @param rightTableView Input build table view
   * @param rightIndicesCol Column of indices into right table
   * @param stream CUDA stream for operations
   * @return Join result table with its logical row count
   */
  JoinOutput unfilteredOutput(
      cudf::table_view leftTableView,
      cudf::column_view leftIndicesCol,
      cudf::table_view rightTableView,
      cudf::column_view rightIndicesCol,
      cuda::stream_ref stream);
  /**
   * @brief Constructs join output table with filter condition applied.
   * @param leftTableView Input probe table view
   * @param leftIndicesCol Column of indices into left table
   * @param rightTableView Input build table view
   * @param rightIndicesCol Column of indices into right table
   * @param func Filter function to apply to joined data
   * @param stream CUDA stream for operations
   * @return Filtered join result table with its logical row count
   */
  JoinOutput filteredOutput(
      cudf::table_view leftTableView,
      cudf::column_view leftIndicesCol,
      cudf::table_view rightTableView,
      cudf::column_view rightIndicesCol,
      std::function<std::vector<std::unique_ptr<cudf::column>>(
          std::vector<std::unique_ptr<cudf::column>>&&,
          cudf::column_view)> func,
      cuda::stream_ref stream);

  /// Enqueues a pair of join index vectors into pendingIndices_ for lazy
  /// gather against build table 'buildChunkIndex'. Empty pairs are dropped.
  /// Sub-chunking at maxBatchRows() happens in gatherPendingBatch().
  void enqueuePendingIndices(
      std::unique_ptr<rmm::device_uvector<cudf::size_type>> leftIndices,
      std::unique_ptr<rmm::device_uvector<cudf::size_type>> rightIndices,
      size_t buildChunkIndex);

  /// Wraps a non-empty join output as a CudfVector on outputQueue_.
  void enqueueOutput(JoinOutput output, cuda::stream_ref stream);

  /// Pops the front of outputQueue_, or returns nullptr when it is empty.
  RowVectorPtr popOutput();

  /// Gathers up to outputChunkRows_ rows from the front of pendingIndices_
  /// into one output batch. Releases input_ and updates finished_ once the
  /// last pending pair of a completed probe has been consumed. Requires a
  /// non-empty pendingIndices_.
  RowVectorPtr gatherPendingBatch(cuda::stream_ref stream);

  /// Sets in rightMatchedFlags_[chunkIndex] the build rows that appear in
  /// rightIndicesCol. Synchronizes 'stream' before move-assigning the updated
  /// flags so the old column's stream-ordered free cannot race the kernel.
  void updateRightMatchedFlags(
      size_t chunkIndex,
      cudf::column_view rightIndicesCol,
      cuda::stream_ref stream);

  /// Applies the AST join filter (cudf::filter_join_indices) to the index
  /// pairs of build table 'rightTableIndex' in sub-ranges of at most
  /// maxBatchRows() rows and enqueues each filtered sub-range into
  /// pendingIndices_. 'extendedLeftView' is the probe view already extended
  /// with the probe-side precomputed filter columns, if any; the cached
  /// extended build view is used for the build side. If 'onFilteredIndices'
  /// is set, it is invoked per non-empty sub-range with the post-filter (left,
  /// right) index columns before they are enqueued, so callers can accumulate
  /// probe/build match state (left and full joins).
  void filterAndEnqueueAstIndices(
      cudf::table_view extendedLeftView,
      size_t rightTableIndex,
      rmm::device_uvector<cudf::size_type>& leftJoinIndices,
      rmm::device_uvector<cudf::size_type>& rightJoinIndices,
      cudf::join_kind joinKind,
      cuda::stream_ref stream,
      const std::function<void(cudf::column_view, cudf::column_view)>&
          onFilteredIndices = {});

  /// Eagerly gathers the index pairs in sub-ranges of at most
  /// filterChunkRows_ rows, applies the non-AST join filter (filterEvaluator_)
  /// to each, and queues the surviving rows in outputQueue_. If
  /// 'onFilteredIndices' is set, it is invoked per sub-range with the (left,
  /// right) index columns reduced by the filter mask, so callers can
  /// accumulate probe match state (left join) or build match state (right
  /// join).
  void gatherFilterAndEnqueue(
      cudf::table_view leftTableView,
      cudf::table_view rightTableView,
      rmm::device_uvector<cudf::size_type>& leftJoinIndices,
      rmm::device_uvector<cudf::size_type>& rightJoinIndices,
      cuda::stream_ref stream,
      const std::function<void(cudf::column_view, cudf::column_view)>&
          onFilteredIndices = {});
};

/**
 * @brief Factory for creating CUDF hash join operators and bridges from plan
 * nodes.
 *
 * This translator converts HashJoinNode plan nodes into the appropriate
 * CUDF-specific operators and bridges. It creates CudfHashJoinProbe operators
 * for probe-side processing, CudfHashJoinBuild operators for build-side
 * processing, and CudfHashJoinBridge instances for coordinating between them.
 */
class CudfHashJoinBridgeTranslator : public exec::Operator::PlanNodeTranslator {
 public:
  std::unique_ptr<exec::Operator>
  toOperator(exec::DriverCtx* ctx, int32_t id, const core::PlanNodePtr& node);

  std::unique_ptr<exec::JoinBridge> toJoinBridge(const core::PlanNodePtr& node);

  exec::OperatorSupplier toOperatorSupplier(const core::PlanNodePtr& node);
};

} // namespace facebook::velox::cudf_velox
