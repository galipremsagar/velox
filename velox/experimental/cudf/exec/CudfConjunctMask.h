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

#include "velox/core/Expressions.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"

#include <cudf/column/column_view.hpp>
#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <functional>
#include <memory>
#include <vector>

namespace facebook::velox::cudf_velox {

/// Patch 91: Presto's AND masks a conjunct's error on the rows where another
/// conjunct is false (Velox's ConjunctExpr keeps errors per row and drops the
/// masked ones); the GPU evaluates every conjunct on every row and surfaces
/// the error (telemetry G01595: a predicate pushed through a join into
/// UNNEST(SPLIT('', ',')) WHERE TRIM(value) <> '' evaluated
/// from_base(substr('', 17, 2), 16) and failed with "Not a valid base-16
/// number"). The filter keeps the whole-expression evaluator for the common
/// case and, when that throws a VeloxUserError, evaluates the top-level
/// conjuncts one by one on the rows still kept; a conjunct that raises is
/// deferred and runs again on the rows every other conjunct keeps, so that an
/// error surfaces only when it is on a row the filter would keep. The result
/// of that path is a non-null BOOL8 column (NULL counts as false, as a filter
/// treats it). The GPU functions report errors through sticky device flags
/// read by checkDeviceErrors(); eval() reads them right after the whole
/// filter ran (waiting for its kernels), and after a masked batch replaces
/// the whole-filter evaluator so that the stale flag does not fail the next
/// batches. Patch 126: an error a function raises from the host during a
/// conjunct's evaluation (CastFunction's CAST from VARCHAR) is deferred the
/// same way, so a CAST that must throw throws only for a row every other
/// conjunct keeps, whatever the conjunct order, in CudfFilterProject's filter
/// as in the cuDF Hive data source's, which also wraps its filter-first
/// RowMaskFn in this class for the same reason. The masking presumes that an
/// error a GPU function raises in eval() is one the CPU reports per row as
/// well, as Velox's like does for an invalid constant escape or pattern
/// (makeLike's AlwaysFailingVectorFunction sets a row error, which
/// LikeFunction's checks in eval() match); a check Velox makes when it
/// creates a function belongs in the GPU function's constructor, since an
/// error raised per batch is deferred like a row error and, when the other
/// conjuncts keep no row of the batch, is never re-run.
class ConjunctMaskedFilter {
 public:
  using Compile = std::function<CudfExpressionPtr(const core::TypedExprPtr&)>;

  ConjunctMaskedFilter(
      core::TypedExprPtr filter,
      CudfExpressionPtr whole,
      Compile compile);

  ColumnOrView eval(
      const std::vector<cudf::column_view>& inputViews,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr);

  /// How many batches needed the conjunct-by-conjunct evaluation.
  int64_t retries() const {
    return retries_;
  }

  /// The device error flags of the current evaluators (the whole filter's
  /// and the conjuncts'); the operator calls this in place of the
  /// whole-filter evaluator's own, which eval() may have replaced.
  void checkDeviceErrors(bool wait) const;

  /// The top-level conjuncts of an AND chain; the expression itself when it
  /// is not an AND.
  static std::vector<core::TypedExprPtr> topLevelConjuncts(
      const core::TypedExprPtr& expr);

  /// Closes the conjunct evaluators compiled by a retry (the whole-filter
  /// evaluator belongs to the caller).
  void close();

 private:
  core::TypedExprPtr filter_;
  CudfExpressionPtr whole_;
  Compile compile_;
  std::vector<core::TypedExprPtr> conjunctExprs_;
  std::vector<CudfExpressionPtr> conjuncts_;
  int64_t retries_{0};
};

} // namespace facebook::velox::cudf_velox
