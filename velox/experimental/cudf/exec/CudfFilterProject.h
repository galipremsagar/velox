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

#include "velox/experimental/cudf/exec/CudfConjunctMask.h"
#include "velox/experimental/cudf/exec/CudfOperator.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"

#include "velox/core/PlanNode.h"
#include "velox/exec/FilterProject.h"
#include "velox/exec/Operator.h"
#include "velox/vector/ComplexVector.h"

#include <cudf/scalar/scalar.hpp>

namespace facebook::velox::cudf_velox {

// TODO: Does not support Filter yet.
class CudfFilterProject : public CudfOperatorBase {
 public:
  CudfFilterProject(
      int32_t operatorId,
      velox::exec::DriverCtx* driverCtx,
      const std::shared_ptr<const core::FilterNode>& filter,
      const std::shared_ptr<const core::ProjectNode>& project);

  void initialize() override;

  bool needsInput() const override {
    return !input_;
  }

  /// Evaluates the filter over 'inputTableColumns' and leaves in them the
  /// rows it keeps: untouched when it keeps every row, copied otherwise.
  /// Returns the number of rows kept; when that is 0 the columns are either
  /// cleared (Patch 145: a mask without NULLs is counted, not copied) or
  /// empty.
  cudf::size_type filter(
      std::vector<std::unique_ptr<cudf::column>>& inputTableColumns,
      cuda::stream_ref stream);

  /// Evaluates the projections over 'inputTableColumns'. 'numRows' is the
  /// row count of the batch, which sizes the constant projections of a
  /// zero-column input.
  std::vector<std::unique_ptr<cudf::column>> project(
      std::vector<std::unique_ptr<cudf::column>>& inputTableColumns,
      cudf::size_type numRows,
      cuda::stream_ref stream);

  exec::BlockingReason isBlocked(ContinueFuture* /*future*/) override {
    return exec::BlockingReason::kNotBlocked;
  }

  bool isFinished() override;

 protected:
  void doAddInput(RowVectorPtr input) override;
  RowVectorPtr doGetOutput() override;
  void doNoMoreInput() override;

  void doClose() override {
    Operator::close();
    projectEvaluators_.clear();
    constantProjections_.clear();
    filterEvaluator_.reset();
  }

 private:
  bool allInputProcessed();

  // Patch 39: raises the error a precompiled kernel of the filter or of a
  // projection recorded in its device flag (CudfExpression::checkDeviceErrors)
  // for the batches evaluated so far. doGetOutput() calls it after each batch
  // without waiting, so the host never blocks on the stream, and the last call
  // waits: on the batch produced after noMoreInput(), or in doNoMoreInput()
  // when no batch is pending. An error thus surfaces at the latest at the end
  // of this operator's input, as the VELOX_USER_FAIL the per-call check of the
  // replaced UDFs raised.
  void checkDeviceErrors(bool wait);

  // If true exprs_[0] is a filter and the other expressions are projections
  const bool hasFilter_{false};

  // Cached filter and project node for lazy initialization. After
  // initialization, they will be reset, and initialized_ will be set to true.
  std::shared_ptr<const core::ProjectNode> project_;
  std::shared_ptr<const core::FilterNode> filter_;

  std::vector<CudfExpressionPtr> projectEvaluators_;
  // Constant projections of a zero-column input, as (output channel, scalar)
  // with the scalar in the type the pipeline carries. project() fills each to
  // the row count of the batch.
  std::vector<std::pair<column_index_t, std::unique_ptr<cudf::scalar>>>
      constantProjections_;
  // Patch 98-operators: a filter over a zero-column input has no column to
  // evaluate against and folds to a constant (FilterProjectAdapter admits no
  // other); initialize() folds it and doGetOutput() keeps or drops every row
  // of a batch by the result.
  bool zeroColumnConstantFilter_{false};
  bool constantFilterKeepsRows_{true};
  CudfExpressionPtr filterEvaluator_;
  // Patch 91: the filter with per-row conjunct error masking on a retry.
  std::unique_ptr<ConjunctMaskedFilter> maskedFilter_;

  std::vector<velox::exec::IdentityProjection> resultProjections_;
  std::vector<velox::exec::IdentityProjection> identityProjections_;
};

/// Patch 98-operators: a constant projection CudfFilterProject fills to the
/// row count of each batch, over any input: a scalar constant (patch 72) or
/// an ARRAY/ROW constant of a type cuDF holds, which becomes a cudf list or
/// struct scalar through the Arrow bridge (Presto folds the projections over
/// a column its WHERE clause pins to a literal, ARRAY[ROW(..)] among them:
/// G00018). A MAP has no cuDF type. Shared by FilterProjectAdapter::canRunOnGPU
/// and CudfFilterProject::initialize(), both over the optimized expression, so
/// the two checks cannot drift.
bool isFillableConstantProjection(const core::TypedExprPtr& projection);

/// Patch 72: a constant projection with a cuDF scalar (a constant TIMESTAMP,
/// which the AST declines, among them). CudfFilterProject fills it to the row
/// count of each batch, over any input.
bool isScalarConstantProjection(const core::TypedExprPtr& projection);

} // namespace facebook::velox::cudf_velox
