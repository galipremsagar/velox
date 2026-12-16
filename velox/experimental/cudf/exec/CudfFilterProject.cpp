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
#include "velox/experimental/cudf/exec/CudfFilterProject.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/Validation.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/AstUtils.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"
#include "velox/experimental/cudf/vector/CudfVector.h"

#include "velox/common/memory/Memory.h"
#include "velox/core/Expressions.h"
#include "velox/expression/ExprOptimizer.h"

#include <cudf/aggregation.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/reduction.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/unary.hpp>

#include <algorithm>
#include <iostream>
#include <unordered_map>

namespace facebook::velox::cudf_velox {

namespace {

void debugPrintTree(
    const core::TypedExprPtr& expr,
    int indent = 0,
    std::ostream& os = std::cout) {
  if (indent == 0)
    os << "=== Expression Tree ===" << std::endl;
  os << std::string(indent, ' ') << core::ExprKindName::toName(expr->kind())
     << "(" << expr->type()->toString() << ")" << std::endl;
  for (auto& input : expr->inputs()) {
    debugPrintTree(input, indent + 2, os);
  }
}

bool checkAddIdentityProjection(
    const core::TypedExprPtr& projection,
    const RowTypePtr& inputType,
    column_index_t outputChannel,
    std::vector<exec::IdentityProjection>& identityProjections) {
  if (auto field = core::TypedExprs::asFieldAccess(projection)) {
    const auto& inputs = field->inputs();
    if (inputs.empty() ||
        (inputs.size() == 1 &&
         dynamic_cast<const core::InputTypedExpr*>(inputs[0].get()))) {
      const auto inputChannel = inputType->getChildIdx(field->name());
      identityProjections.emplace_back(inputChannel, outputChannel);
      return true;
    }
  }

  return false;
}

// Split stats to attrbitute cardinality reduction to the Filter node.
std::vector<exec::OperatorStats> splitStats(
    const exec::OperatorStats& combinedStats,
    const core::PlanNodeId& filterNodeId) {
  exec::OperatorStats filterStats;

  filterStats.operatorId = combinedStats.operatorId;
  filterStats.pipelineId = combinedStats.pipelineId;
  filterStats.planNodeId = filterNodeId;
  filterStats.operatorType = combinedStats.operatorType;
  filterStats.numDrivers = combinedStats.numDrivers;

  filterStats.inputBytes = combinedStats.inputBytes;
  filterStats.inputPositions = combinedStats.inputPositions;
  filterStats.inputVectors = combinedStats.inputVectors;

  // Estimate Filter's output bytes based on cardinality change.
  const double filterRate = combinedStats.inputPositions > 0
      ? (combinedStats.outputPositions * 1.0 / combinedStats.inputPositions)
      : 1.0;

  filterStats.outputBytes = (uint64_t)(filterStats.inputBytes * filterRate);
  filterStats.outputPositions = combinedStats.outputPositions;
  filterStats.outputVectors = combinedStats.outputVectors;

  auto projectStats = combinedStats;
  projectStats.inputBytes = filterStats.outputBytes;
  projectStats.inputPositions = filterStats.outputPositions;
  projectStats.inputVectors = filterStats.outputVectors;

  return {std::move(projectStats), std::move(filterStats)};
}

// The cudf scalar a constant projection is filled from, in the type the
// pipeline carries: a scalar constant is cast once, e.g. to INT64 for an
// INTERVAL DAY TO SECOND duration (patch 72). Patch 98-operators: an ARRAY or
// ROW constant has no cudf scalar of its own; its one-row value vector crosses
// the Arrow bridge as the batches of CudfFromVelox do, and cudf::get_element
// takes the row as a list or struct scalar, which make_column_from_scalar
// repeats like any other.
std::unique_ptr<cudf::scalar> makeConstantProjectionScalar(
    const core::TypedExprPtr& constant,
    memory::MemoryPool* pool) {
  auto stream = getDefaultStreamForCurrentThread();
  if (!hasCudfScalar(constant->type())) {
    const auto* constantExpr =
        constant->asUnchecked<core::ConstantTypedExpr>();
    auto row = std::make_shared<RowVector>(
        pool,
        ROW({"c"}, {constant->type()}),
        nullptr,
        1,
        std::vector<VectorPtr>{BaseVector::wrapInConstant(
            1, 0, constantExpr->toConstantVector(pool))});
    auto table = with_arrow::toCudfTable(row, pool, stream, get_temp_mr());
    auto scalar =
        cudf::get_element(table->view().column(0), 0, stream, get_temp_mr());
    stream.sync();
    return scalar;
  }
  auto scalar = makeScalarFromConstantExpr(constant, pool);
  const auto type = veloxToCudfDataType(constant->type());
  if (scalar->type() != type) {
    auto column =
        cudf::make_column_from_scalar(*scalar, 1, stream, get_temp_mr());
    column = cudf::cast(column->view(), type, stream, get_temp_mr());
    scalar = cudf::get_element(column->view(), 0, stream, get_temp_mr());
    stream.sync();
  }
  return scalar;
}

} // namespace

CudfFilterProject::CudfFilterProject(
    int32_t operatorId,
    velox::exec::DriverCtx* driverCtx,
    const std::shared_ptr<const core::FilterNode>& filter,
    const std::shared_ptr<const core::ProjectNode>& project)
    : CudfOperatorBase(
          operatorId,
          driverCtx,
          project ? project->outputType() : filter->outputType(),
          project ? project->id() : filter->id(),
          "CudfFilterProject",
          nvtx3::rgb{220, 20, 60}, // Crimson
          NvtxMethodFlag::kAll,
          std::nullopt,
          project ? std::static_pointer_cast<const core::PlanNode>(project)
                  : std::static_pointer_cast<const core::PlanNode>(filter)),
      hasFilter_(filter != nullptr),
      project_(project),
      filter_(filter) {
  if (filter_ != nullptr && project_ != nullptr) {
    folly::Synchronized<exec::OperatorStats>& opStats = Operator::stats();
    opStats.withWLock([&](auto& stats) {
      stats.setStatSplitter(
          [filterId = filter_->id()](const auto& combinedStats) {
            return splitStats(combinedStats, filterId);
          });
    });
  }
}

bool isFillableConstantProjection(const core::TypedExprPtr& projection) {
  if (!projection->isConstantKind()) {
    return false;
  }
  const auto& type = projection->type();
  // Patch 98-operators: an ARRAY or ROW constant fills as a cudf list or
  // struct scalar (makeConstantProjectionScalar()); a MAP has no cuDF type.
  return isScalarConstantProjection(projection) ||
      ((type->isArray() || type->isRow()) && isTypeSupportedByCudf(type));
}

bool isScalarConstantProjection(const core::TypedExprPtr& projection) {
  return projection->isConstantKind() && hasCudfScalar(projection->type());
}

void CudfFilterProject::initialize() {
  Operator::initialize();

  std::vector<core::TypedExprPtr> allExprs;
  auto* const queryCtx = operatorCtx_->execCtx()->queryCtx();
  auto* const pool = operatorCtx_->pool();
  if (hasFilter_) {
    VELOX_CHECK_NOT_NULL(filter_);
    if (filter_->sources()[0]->outputType()->size() == 0) {
      // Patch 98-operators: over no columns the filter folds to a constant
      // (FilterProjectAdapter admits no other), which keeps or drops every
      // row; there is no column to size an evaluation from.
      const auto folded = optimizeForCudf(filter_->filter(), queryCtx, pool);
      VELOX_CHECK(
          folded->isConstantKind(),
          "A filter over a zero-column input must fold to a constant: {}",
          filter_->filter()->toString());
      const auto value =
          folded->asUnchecked<core::ConstantTypedExpr>()->toConstantVector(
              pool);
      zeroColumnConstantFilter_ = true;
      constantFilterKeepsRows_ =
          !value->isNullAt(0) && value->as<SimpleVector<bool>>()->valueAt(0);
    } else {
      allExprs.push_back(filter_->filter());
    }
  }

  if (project_) {
    const auto& inputType = project_->sources()[0]->outputType();

    for (column_index_t i = 0; i < project_->projections().size(); i++) {
      auto& projection = project_->projections()[i];
      // Patch 72: a cast of a constant (cast('2023-10-24 18:54:37' as
      // timestamp)) folds to a constant; the optimized form decides.
      const auto optimizedProjection =
          optimizeForCudf(projection, queryCtx, pool);
      if (isFillableConstantProjection(optimizedProjection)) {
        // The constant is kept as a scalar and filled to the row count of each
        // batch in project() (patch 72: over any input; before, only over a
        // zero-column input, which has no column to size a result from;
        // patch 98-operators: an ARRAY/ROW constant as a list/struct scalar).
        constantProjections_.emplace_back(
            i, makeConstantProjectionScalar(optimizedProjection, pool));
        continue;
      }
      bool identityProjection = checkAddIdentityProjection(
          projection, inputType, i, identityProjections_);
      if (!identityProjection) {
        allExprs.push_back(projection);
        resultProjections_.emplace_back(allExprs.size() - 1, i);
      }
    }
  } else {
    for (column_index_t i = 0; i < outputType_->size(); ++i) {
      identityProjections_.emplace_back(i, i);
    }
    isIdentityProjection_ = true;
  }

  auto lazyDereference =
      (dynamic_cast<const core::LazyDereferenceNode*>(project_.get()) !=
       nullptr);
  VELOX_CHECK(!(lazyDereference && filter_));

  const auto inputType = project_ ? project_->sources()[0]->outputType()
                                  : filter_->sources()[0]->outputType();

  // convert to AST
  if (CudfConfig::getInstance().debugEnabled) {
    int i = 0;
    for (const auto& expr : allExprs) {
      LOG(INFO) << "expr[" << i++ << "] " << expr->toString();
      debugPrintTree(expr, 0, LOG(INFO));
    }
  }
  // Optimize (rewrites + constant folding) each expression before evaluator
  // selection so CudfFunctions never see scalar-only operand sets, then
  // compile. The operator pool owns the folded constants for the evaluator's
  // lifetime.
  const auto optimizeAndCompile =
      [inputType, queryCtx, pool](const core::TypedExprPtr& expr) {
        return createCudfExpression(
            optimizeForCudf(expr, queryCtx, pool),
            inputType,
            pool,
            queryCtx->queryConfig());
      };
  // Patch 98-operators: a folded constant filter has no evaluator.
  if (hasFilter_ && !zeroColumnConstantFilter_) {
    // First expr is Filter, rest are Project.
    filterEvaluator_ = optimizeAndCompile(allExprs.front());
    // Patch 91: the conjuncts are split on the optimized form and compiled
    // only if a batch ever fails with a user error.
    maskedFilter_ = std::make_unique<ConjunctMaskedFilter>(
        optimizeForCudf(allExprs.front(), queryCtx, pool),
        filterEvaluator_,
        optimizeAndCompile);
    std::transform(
        allExprs.begin() + 1,
        allExprs.end(),
        std::back_inserter(projectEvaluators_),
        optimizeAndCompile);
  } else {
    std::transform(
        allExprs.begin(),
        allExprs.end(),
        std::back_inserter(projectEvaluators_),
        optimizeAndCompile);
  }

  filter_.reset();
  project_.reset();
}

void CudfFilterProject::doAddInput(RowVectorPtr input) {
  input_ = std::move(input);
}

RowVectorPtr CudfFilterProject::doGetOutput() {
  if (allInputProcessed()) {
    return nullptr;
  }
  if (input_->size() == 0) {
    input_.reset();
    checkDeviceErrors(/*wait=*/noMoreInput_);
    return nullptr;
  }

  auto cudfInput = std::dynamic_pointer_cast<CudfVector>(input_);
  VELOX_CHECK_NOT_NULL(cudfInput);
  auto stream = cudfInput->stream();
  // Patch 127: every cuDF call of this batch takes 'stream' (the materialised
  // page copy of release(), filter(), project(), the output vector), so the
  // temporaries the batch allocates and frees on it skip the deferred-free
  // fence; the input's buffers, the output and the constant scalars (stream
  // 0, constructor time) stay fenced. Declared before the columns so that it
  // ends after they are destroyed.
  StreamFencedResource::SameStreamScope sameStreamScope(
      stream, StreamFencedResource::ScopeOperator::kFilterProject);
  auto inputTableColumns = cudfInput->release()->release();
  auto outputSize = input_->size();

  if (hasFilter_) {
    if (zeroColumnConstantFilter_) {
      // Patch 98-operators: no column to evaluate against; the constant the
      // filter folded to keeps or drops every row of the batch.
      if (!constantFilterKeepsRows_) {
        outputSize = 0;
      }
    } else {
      outputSize = filter(inputTableColumns, stream);
    }
  }
  if (!inputTableColumns.empty()) {
    outputSize = inputTableColumns.front()->size();
  }
  if (outputSize == 0) {
    // Patch 98-operators: the filter (or the constant it folded to) dropped
    // every row of the batch: nothing to project, and cudf refuses to fill a
    // struct scalar (a ROW constant projection) to 0 rows, so the batch ends
    // here as a 0-row result does below.
    input_.reset();
    checkDeviceErrors(/*wait=*/noMoreInput_);
    return nullptr;
  }
  auto outputColumns = project(inputTableColumns, outputSize, stream);
  // Patch 39: read back the device error flags of the kernels of this batch
  // and of the ones before it; wait only on the last batch.
  checkDeviceErrors(/*wait=*/noMoreInput_);

  auto outputTable = std::make_unique<cudf::table>(std::move(outputColumns));
  auto const numColumns = outputTable->num_columns();
  auto const size = numColumns > 0 ? outputTable->num_rows() : outputSize;
  if (CudfConfig::getInstance().debugEnabled) {
    VLOG(1) << "cudfProject Output: " << size << " rows, " << numColumns
            << " columns";
  }
  if (size == 0) {
    input_.reset();
    return nullptr;
  }
  auto cudfOutput = std::make_shared<CudfVector>(
      input_->pool(), outputType_, size, std::move(outputTable), stream);
  input_.reset();
  return cudfOutput;
}

namespace {

// The number of TRUE values of 'mask', a BOOL8 column without NULLs: the rows
// a filter keeps. One reduction and one read of its result.
cudf::size_type countTrue(
    const cudf::column_view& mask,
    cuda::stream_ref stream) {
  if (mask.is_empty()) {
    return 0;
  }
  auto numTrue = cudf::reduce(
      mask,
      *cudf::make_sum_aggregation<cudf::reduce_aggregation>(),
      cudf::data_type{cudf::type_id::INT32},
      stream,
      get_temp_mr());
  // The sum of a column with a non-NULL row is valid, so its validity, which
  // cuDF reads from the device with a stream synchronisation of its own, is
  // not asked for.
  return static_cast<const cudf::numeric_scalar<int32_t>*>(numTrue.get())
      ->value(stream);
}

} // namespace

cudf::size_type CudfFilterProject::filter(
    std::vector<std::unique_ptr<cudf::column>>& inputTableColumns,
    cuda::stream_ref stream) {
  // Evaluate the Filter
  std::vector<cudf::column_view> inputViews;
  inputViews.reserve(inputTableColumns.size());
  for (auto& col : inputTableColumns) {
    inputViews.push_back(col->view());
  }
  auto filterColumn = maskedFilter_->eval(inputViews, stream, get_temp_mr());
  auto filterColumnView = asView(filterColumn);
  if (!filterColumnView.has_nulls()) {
    // Patch 145: one count settles the two outcomes that copy nothing. A mask
    // with a NULL cannot keep every row and goes straight to the copy, which
    // finds an emptied batch itself.
    const auto numKept = countTrue(filterColumnView, stream);
    if (numKept == filterColumnView.size()) {
      return numKept;
    }
    if (numKept == 0) {
      // The copy would build a device view of the mask and compact the row
      // indices, two more waits for the device, to return no row: what a
      // selective filter over many small batches paid on almost every batch.
      inputTableColumns.clear();
      return 0;
    }
  }
  auto filterTable =
      std::make_unique<cudf::table>(std::move(inputTableColumns));
  auto filteredTable = cudf::apply_retention_mask(
      *filterTable, filterColumnView, stream, get_output_mr());
  const auto numKept = filteredTable->num_rows();
  inputTableColumns = filteredTable->release();
  return numKept;
}

std::vector<std::unique_ptr<cudf::column>> CudfFilterProject::project(
    std::vector<std::unique_ptr<cudf::column>>& inputTableColumns,
    cudf::size_type numRows,
    cuda::stream_ref stream) {
  std::vector<cudf::column_view> inputViews;
  inputViews.reserve(inputTableColumns.size());
  for (auto& col : inputTableColumns) {
    inputViews.push_back(col->view());
  }
  std::vector<ColumnOrView> columns;
  for (auto& projectEvaluator : projectEvaluators_) {
    columns.push_back(
        projectEvaluator->eval(inputViews, stream, get_output_mr(), true));
  }

  // Rearrange columns to match outputType_
  std::vector<std::unique_ptr<cudf::column>> outputColumns(outputType_->size());
  // Constant projections, filled to the batch's row count.
  for (const auto& [outputChannel, scalar] : constantProjections_) {
    outputColumns[outputChannel] = cudf::make_column_from_scalar(
        *scalar, numRows, stream, get_output_mr());
  }
  // computed resultProjections
  for (int i = 0; i < resultProjections_.size(); i++) {
    auto& columnOrView = columns[i];
    if (std::holds_alternative<std::unique_ptr<cudf::column>>(columnOrView)) {
      // Move the owned column
      outputColumns[resultProjections_[i].outputChannel] =
          std::move(std::get<std::unique_ptr<cudf::column>>(columnOrView));
    } else {
      // Materialize the column_view into an owned column
      auto view = std::get<cudf::column_view>(columnOrView);
      outputColumns[resultProjections_[i].outputChannel] =
          std::make_unique<cudf::column>(view, stream, get_output_mr());
    }
  }

  // Count occurrences of each inputChannel, and move columns if they occur only
  // once
  std::unordered_map<column_index_t, int> inputChannelCount;
  for (const auto& identity : identityProjections_) {
    inputChannelCount[identity.inputChannel]++;
  }

  // identityProjections (input to output copy)
  for (auto const& identity : identityProjections_) {
    VELOX_CHECK_NOT_NULL(inputTableColumns[identity.inputChannel]);
    if (inputChannelCount[identity.inputChannel] == 1) {
      // Move the column if it occurs only once
      outputColumns[identity.outputChannel] =
          std::move(inputTableColumns[identity.inputChannel]);
    } else {
      // Otherwise, copy the column and decrement the count
      outputColumns[identity.outputChannel] = std::make_unique<cudf::column>(
          *inputTableColumns[identity.inputChannel], stream, get_output_mr());
    }
    VELOX_CHECK_GT(inputChannelCount[identity.inputChannel], 0);
    inputChannelCount[identity.inputChannel]--;
  }

  return outputColumns;
}

bool CudfFilterProject::allInputProcessed() {
  return !input_;
}

void CudfFilterProject::doNoMoreInput() {
  Operator::noMoreInput();
  if (!input_) {
    // No batch follows, so this is the last chance to read the flags.
    checkDeviceErrors(/*wait=*/true);
  }
}

void CudfFilterProject::checkDeviceErrors(bool wait) {
  if (maskedFilter_) {
    // Patch 91: the masked filter owns the current filter evaluator.
    maskedFilter_->checkDeviceErrors(wait);
  } else if (filterEvaluator_) {
    filterEvaluator_->checkDeviceErrors(wait);
  }
  for (const auto& evaluator : projectEvaluators_) {
    evaluator->checkDeviceErrors(wait);
  }
}

bool CudfFilterProject::isFinished() {
  return noMoreInput_ && allInputProcessed();
}

} // namespace facebook::velox::cudf_velox
