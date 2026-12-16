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

#include "velox/experimental/cudf/exec/CudfConjunctMask.h"

#include "velox/common/base/Exceptions.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/CudfNoDefaults.h"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include <glog/logging.h>

namespace facebook::velox::cudf_velox {
namespace {

bool isAnd(const core::TypedExprPtr& expr) {
  if (expr == nullptr || !expr->isCallKind()) {
    return false;
  }
  const auto& name = expr->asUnchecked<core::CallTypedExpr>()->name();
  return name == "and" ||
      (name.size() > 4 && name.compare(name.size() - 4, 4, ".and") == 0);
}

void collectConjuncts(
    const core::TypedExprPtr& expr,
    std::vector<core::TypedExprPtr>& out) {
  if (isAnd(expr)) {
    for (const auto& input : expr->inputs()) {
      collectConjuncts(input, out);
    }
    return;
  }
  out.push_back(expr);
}

} // namespace

std::vector<core::TypedExprPtr> ConjunctMaskedFilter::topLevelConjuncts(
    const core::TypedExprPtr& expr) {
  std::vector<core::TypedExprPtr> out;
  collectConjuncts(expr, out);
  return out;
}

ConjunctMaskedFilter::ConjunctMaskedFilter(
    core::TypedExprPtr filter,
    CudfExpressionPtr whole,
    Compile compile)
    : filter_(std::move(filter)),
      whole_(std::move(whole)),
      compile_(std::move(compile)) {}

ColumnOrView ConjunctMaskedFilter::eval(
    const std::vector<cudf::column_view>& inputViews,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  try {
    auto result = whole_->eval(inputViews, stream, mr, true);
    // The functions' device error flags, now, so that a masked retry is
    // possible (the operator's own check comes after the batch).
    whole_->checkDeviceErrors(/*wait=*/true);
    return result;
  } catch (const VeloxUserError& e) {
    if (conjunctExprs_.empty()) {
      conjunctExprs_ = topLevelConjuncts(filter_);
    }
    if (conjunctExprs_.size() < 2) {
      throw;
    }
    if (conjuncts_.empty()) {
      for (const auto& conjunct : conjunctExprs_) {
        conjuncts_.push_back(compile_(conjunct));
      }
    }
    ++retries_;
    LOG(WARNING) << "cuDF filter: " << e.message() << "; evaluating its "
                 << conjuncts_.size()
                 << " conjuncts one by one on the rows the other ones keep";
    // The whole filter's flags are sticky: a fresh evaluator for the batches
    // that follow.
    // Patch 94: checkDeviceErrors() waited for the error flag's copy only;
    // kernels enqueued on 'stream' after it may still read the evaluator's
    // literal scalars, which go with it: drain the stream first.
    stream.sync();
    whole_ = compile_(filter_);
  }
  const auto numRows =
      inputViews.empty() ? cudf::size_type{0} : inputViews.front().size();
  auto tempMr = get_temp_mr();
  // The rows still true, as indices into the input.
  cudf::numeric_scalar<cudf::size_type> zero(0, true, stream, tempMr);
  std::unique_ptr<cudf::column> alive =
      cudf::sequence(numRows, zero, stream, tempMr);
  const cudf::table_view input(inputViews);

  // Evaluates conjunct 'i' on the rows still true and drops the rows it
  // rejects (NULL counts as false). Returns false, leaving 'alive' as it was,
  // when the conjunct raised a user error on those rows.
  auto applyConjunct = [&](std::size_t i) -> bool {
    if (alive->size() == 0) {
      return true;
    }
    auto subset = cudf::gather(
        input,
        alive->view(),
        cudf::out_of_bounds_policy::DONT_CHECK,
        stream,
        cudf::memory_resources{tempMr, tempMr});
    // (view() returns by value: one copy, or begin() and end() come from
    // two different temporaries.)
    const auto subsetView = subset->view();
    std::vector<cudf::column_view> subsetViews(
        subsetView.begin(), subsetView.end());
    // Patch 126: the evaluation itself is in the try as well. A function that
    // reports its error from the host, such as CastFunction's CAST from
    // VARCHAR ("Cannot cast VARCHAR 'x' to BIGINT.", raised after a reduction
    // over the rows that spell no value), throws from eval() rather than
    // through the device flags, and such a conjunct ahead of the one that
    // drops the failing row escaped the retry here (the whole-filter path
    // above catches both). It is deferred like a flagged one and surfaces
    // below only on a row every other conjunct keeps.
    ColumnOrView result;
    try {
      result = conjuncts_[i]->eval(subsetViews, stream, tempMr, true);
      conjuncts_[i]->checkDeviceErrors(/*wait=*/true);
    } catch (const VeloxUserError& e) {
      VLOG(1) << "cuDF filter: conjunct " << i << " raised on " << alive->size()
              << " rows: " << e.message();
      // Its flag is sticky: a fresh evaluator before it runs again.
      // Patch 94: as above, its queued kernels may still read its scalars.
      stream.sync();
      conjuncts_[i] = compile_(conjunctExprs_[i]);
      return false;
    }
    auto keepView = asView(result);
    std::unique_ptr<cudf::column> keep;
    if (keepView.has_nulls()) {
      cudf::numeric_scalar<bool> falseValue(false, true, stream, tempMr);
      keep = cudf::replace_nulls(keepView, falseValue, stream, tempMr);
      keepView = keep->view();
    }
    alive = std::move(cudf::apply_boolean_mask(
                          cudf::table_view(
                              std::vector<cudf::column_view>{alive->view()}),
                          keepView,
                          stream,
                          tempMr)
                          ->release()
                          .front());
    VLOG(1) << "cuDF filter: conjunct " << i << " keeps " << alive->size()
            << " of " << numRows << " rows";
    return true;
  };

  // Velox masks a conjunct's error on a row that any other conjunct rejects:
  // a conjunct that raises is deferred until every other one has narrowed the
  // rows, then runs once more on the rows all of them keep. An error there is
  // on a row the filter would keep, and surfaces.
  std::vector<std::size_t> deferred;
  for (std::size_t i = 0; i < conjuncts_.size(); ++i) {
    if (!applyConjunct(i)) {
      deferred.push_back(i);
    }
  }
  for (const auto i : deferred) {
    if (!applyConjunct(i)) {
      auto subset = cudf::gather(
          input,
          alive->view(),
          cudf::out_of_bounds_policy::DONT_CHECK,
          stream,
          cudf::memory_resources{tempMr, tempMr});
      const auto subsetView = subset->view();
      std::vector<cudf::column_view> subsetViews(
          subsetView.begin(), subsetView.end());
      auto result = conjuncts_[i]->eval(subsetViews, stream, tempMr, true);
      // Raises the conjunct's error for the rows every other conjunct keeps.
      conjuncts_[i]->checkDeviceErrors(/*wait=*/true);
      VELOX_FAIL(
          "cuDF filter: conjunct {} failed once and passed on retry on {} rows",
          i,
          alive->size());
    }
  }

  cudf::numeric_scalar<bool> falseValue(false, true, stream, tempMr);
  std::unique_ptr<cudf::column> mask =
      cudf::make_column_from_scalar(falseValue, numRows, stream, mr);
  if (alive->size() > 0) {
    cudf::numeric_scalar<bool> trueValue(true, true, stream, tempMr);
    auto trues =
        cudf::make_column_from_scalar(trueValue, alive->size(), stream, tempMr);
    mask = std::move(cudf::scatter(
                         cudf::table_view(
                             std::vector<cudf::column_view>{trues->view()}),
                         alive->view(),
                         cudf::table_view(
                             std::vector<cudf::column_view>{mask->view()}),
                         stream,
                         mr)
                         ->release()
                         .front());
  }
  return mask;
}

void ConjunctMaskedFilter::checkDeviceErrors(bool wait) const {
  if (whole_) {
    whole_->checkDeviceErrors(wait);
  }
  for (const auto& conjunct : conjuncts_) {
    if (conjunct) {
      conjunct->checkDeviceErrors(wait);
    }
  }
}

void ConjunctMaskedFilter::close() {
  for (auto& conjunct : conjuncts_) {
    if (conjunct) {
      conjunct->close();
    }
  }
  conjuncts_.clear();
}

} // namespace facebook::velox::cudf_velox
