/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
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
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/AstUtils.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluatorRegistry.h"
#include "velox/experimental/cudf/expression/prestosql/AotFunctionKernels.h"
#include "velox/experimental/cudf/expression/prestosql/FirstMatchCaseExpression.h"
#include "velox/experimental/cudf/expression/prestosql/LookupCaseFunction.h"

#include "velox/common/base/Exceptions.h"
#include "velox/core/Expressions.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/FlatVector.h"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <fmt/format.h>
#include <glog/logging.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace facebook::velox::cudf_velox::prestosql {

namespace {

// The name of a call without the function prefix, "" for a non-call (the
// rewrite emits the prefixed name; callBaseName() of ExpressionEvaluator.cpp
// strips it the same way).
std::string baseName(const core::TypedExprPtr& expr) {
  if (!expr->isCallKind()) {
    return "";
  }
  const auto& name = expr->asUnchecked<core::CallTypedExpr>()->name();
  const auto& prefix = CudfConfig::getInstance().functionNamePrefix;
  return (!prefix.empty() && name.rfind(prefix, 0) == 0)
      ? name.substr(prefix.size())
      : name;
}

// A constant's value as a one-row vector (LookupCaseFunction.cpp reads its
// constants the same way).
VectorPtr constantVector(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* pool) {
  const auto* constant = expr->asUnchecked<core::ConstantTypedExpr>();
  return constant->hasValueVector() ? constant->valueVector()
                                    : constant->toConstantVector(pool);
}

// True for a node the hoisting neither counts nor looks into: a constant,
// the input-row marker, or a reference to an input column or to a field of
// one, which every evaluator resolves from the batch as it is.
bool isHoistingLeaf(const core::TypedExprPtr& expr) {
  return expr->isConstantKind() || expr->isInputKind() ||
      extractFieldPath(expr).has_value();
}

// True for the kinds substitute() rebuilds over new inputs; the counting walk
// descends into these alone, so a hoisted subtree is always replaced where it
// was counted.
bool isRebuildableKind(const core::TypedExprPtr& expr) {
  switch (expr->kind()) {
    case core::ExprKind::kCall:
    case core::ExprKind::kCast:
    case core::ExprKind::kDereference:
    case core::ExprKind::kFieldAccess:
      return true;
    default:
      return false;
  }
}

// A call or cast subtree seen while counting: the first occurrence, how often
// it occurs and its node count, which orders the hoisting (a subtree is
// hoisted after every hoisted subtree of its own).
struct Candidate {
  core::TypedExprPtr expr;
  int32_t count{0};
  size_t size{0};
};

// Keyed by structural identity: every occurrence of a subtree maps to its
// first one, whichever shared_ptr holds it.
using CandidateMap = std::unordered_map<
    const core::ITypedExpr*,
    Candidate,
    core::ITypedExprHasher,
    core::ITypedExprComparer>;

using Substitutions = std::unordered_map<
    const core::ITypedExpr*,
    core::TypedExprPtr,
    core::ITypedExprHasher,
    core::ITypedExprComparer>;

// Counts the call and cast subtrees of 'expr' into 'candidates', the keys in
// first-seen order in 'order', and returns the node count of 'expr'. A lambda
// body is never entered and a subtree holding a lambda is never a candidate:
// its body's lower(x) is structurally the same in every any_match of the
// G00132 template, and hoisted into the operator's schema its parameter x
// would resolve to no column. 'containsLambda' is set when 'expr' holds one.
size_t countSubtrees(
    const core::TypedExprPtr& expr,
    CandidateMap& candidates,
    std::vector<const core::ITypedExpr*>& order,
    bool& containsLambda) {
  if (expr->isLambdaKind()) {
    containsLambda = true;
    return 1;
  }
  if (isHoistingLeaf(expr) || !isRebuildableKind(expr)) {
    return 1;
  }
  size_t size{1};
  bool lambdaBelow{false};
  for (const auto& input : expr->inputs()) {
    size += countSubtrees(input, candidates, order, lambdaBelow);
  }
  if (lambdaBelow) {
    containsLambda = true;
    return size;
  }
  if (expr->isCallKind() || expr->isCastKind()) {
    auto [it, inserted] =
        candidates.try_emplace(expr.get(), Candidate{expr, 0, size});
    if (inserted) {
      order.push_back(expr.get());
    }
    ++it->second.count;
  }
  return size;
}

// 'expr' with every subtree structurally equal to a key of 'substitutions'
// replaced by its value, decided top-down so that the largest hoisted
// subtree wins, never inside a lambda; the same pointer when nothing changed.
core::TypedExprPtr substitute(
    const core::TypedExprPtr& expr,
    const Substitutions& substitutions) {
  if (expr->isLambdaKind() || isHoistingLeaf(expr) ||
      !isRebuildableKind(expr)) {
    return expr;
  }
  if (const auto it = substitutions.find(expr.get());
      it != substitutions.end()) {
    return it->second;
  }
  std::vector<core::TypedExprPtr> inputs;
  inputs.reserve(expr->inputs().size());
  bool changed{false};
  for (const auto& input : expr->inputs()) {
    inputs.push_back(substitute(input, substitutions));
    changed = changed || inputs.back() != input;
  }
  if (!changed) {
    return expr;
  }
  switch (expr->kind()) {
    case core::ExprKind::kCall:
      return std::make_shared<core::CallTypedExpr>(
          expr->type(),
          std::move(inputs),
          expr->asUnchecked<core::CallTypedExpr>()->name());
    case core::ExprKind::kCast:
      return std::make_shared<core::CastTypedExpr>(
          expr->type(),
          inputs,
          expr->asUnchecked<core::CastTypedExpr>()->isTryCast());
    case core::ExprKind::kDereference:
      return std::make_shared<core::DereferenceTypedExpr>(
          expr->type(),
          inputs[0],
          expr->asUnchecked<core::DereferenceTypedExpr>()->index());
    case core::ExprKind::kFieldAccess:
      return std::make_shared<core::FieldAccessTypedExpr>(
          expr->type(),
          inputs[0],
          expr->asUnchecked<core::FieldAccessTypedExpr>()->name());
    default:
      VELOX_UNREACHABLE(
          "substitute() descends into rebuildable kinds alone: {}",
          expr->toString());
  }
}

// The device bytes of an owned column, which the host knows without a device
// read (cudf::column::alloc_size(): the data, the validity words and the
// children, padding included), or nullopt for a view.
std::optional<int64_t> ownedBytes(const ColumnOrView& column) {
  const auto* owned = std::get_if<std::unique_ptr<cudf::column>>(&column);
  if (owned == nullptr) {
    return std::nullopt;
  }
  return static_cast<int64_t>((*owned)->alloc_size());
}

// The device bytes of a branch the evaluator holds as a view of an input
// column (a bare column THEN or ELSE), the one branch no owned column stands
// behind: the validity words, and for strings the offsets (INT64 at most)
// and the characters. The character count lives on the device alone and is
// read back (one synchronization of the batch stream) only with
// 'countChars', which eval() sets when the rows can reach the bound at all
// (kFirstMatchByteBoundMinRows). For a sliced view the read is the parent
// column's count (strings_column_view::chars_size() does not apply the
// offset), an overestimate that at worst sends a small slice of a wide
// column down the merge path, which selects the same rows.
int64_t viewBytes(
    const cudf::column_view& view,
    bool countChars,
    cuda::stream_ref stream) {
  const int64_t rows = view.size();
  const int64_t maskBytes = view.nullable()
      ? static_cast<int64_t>(cudf::bitmask_allocation_size_bytes(view.size()))
      : 0;
  if (view.type().id() == cudf::type_id::STRING) {
    const int64_t charBytes =
        countChars ? cudf::strings_column_view(view).chars_size(stream) : 0;
    return maskBytes + (rows + 1) * 8 + charBytes;
  }
  return maskBytes + rows * static_cast<int64_t>(cudf::size_of(view.type()));
}

// The position among the hoisted columns of the one a bare column reference
// names, -1 for any other expression (a reference to an input column, a
// call): substitute() turns a THEN that is itself a shared subtree, trim(c2)
// in the G02463 chain, into such a reference, and FunctionExpression
// evaluates it to a view of the hoisted column, whose owner eval() measures.
int32_t hoistedColumnIndex(
    const core::TypedExprPtr& expr,
    size_t numInputColumns,
    const RowTypePtr& extendedSchema) {
  const auto path = extractFieldPath(expr);
  if (!path.has_value() || path->size() != 1) {
    return -1;
  }
  const auto index = extendedSchema->getChildIdxIfExists(path->front());
  if (!index.has_value() || *index < numInputColumns) {
    return -1;
  }
  return static_cast<int32_t>(*index - numInputColumns);
}

} // namespace

void flattenFirstMatchTerms(
    const core::TypedExprPtr& condition,
    std::vector<core::TypedExprPtr>& terms) {
  if (baseName(condition) == "and" && condition->inputs().size() >= 2) {
    for (const auto& input : condition->inputs()) {
      flattenFirstMatchTerms(input, terms);
    }
    return;
  }
  terms.push_back(condition);
}

std::optional<std::string> firstMatchCaseBlocker(
    const std::vector<core::TypedExprPtr>& inputs,
    const TypePtr& resultType) {
  if (inputs.size() < 4) {
    return "fewer than 2 WHEN branches";
  }
  const bool hasElse = inputs.size() % 2 == 1;
  const size_t numBranches = (inputs.size() - (hasElse ? 1 : 0)) / 2;
  if (numBranches > static_cast<size_t>(aot::kMaxFirstMatchBranches)) {
    return fmt::format("{} WHEN branches", numBranches);
  }
  if (!isLookupCaseValueType(resultType)) {
    return fmt::format(
        "result type {} has no constant table row", resultType->toString());
  }
  size_t numTerms{0};
  for (size_t i = 0; i < numBranches; ++i) {
    const auto& condition = inputs[2 * i];
    if (!condition->type()->isBoolean()) {
      return fmt::format(
          "condition of type {}", condition->type()->toString());
    }
    if (condition->isConstantKind()) {
      return "a constant condition";
    }
    std::vector<core::TypedExprPtr> terms;
    flattenFirstMatchTerms(condition, terms);
    for (const auto& term : terms) {
      // A constant operand of an AND has no evaluator of its own.
      if (term->isConstantKind()) {
        return "a constant AND-term";
      }
      if (auto blocker = rowTotalBlocker(term)) {
        return blocker;
      }
    }
    numTerms += terms.size();
  }
  if (numTerms > static_cast<size_t>(aot::kMaxFirstMatchTerms)) {
    return fmt::format("{} AND-terms", numTerms);
  }
  const size_t numResults = numBranches + (hasElse ? 1 : 0);
  for (size_t i = 0; i < numResults; ++i) {
    const auto& result = i < numBranches ? inputs[2 * i + 1] : inputs.back();
    if (!result->type()->equivalent(*resultType)) {
      return fmt::format(
          "branch of type {} under a result of type {}",
          result->type()->toString(),
          resultType->toString());
    }
    if (result->isConstantKind()) {
      if (!hasCudfScalar(result->type())) {
        return fmt::format(
            "constant branch of type {} without a cuDF scalar",
            result->type()->toString());
      }
      continue;
    }
    if (auto blocker = rowTotalBlocker(result)) {
      return blocker;
    }
  }
  return std::nullopt;
}

bool FirstMatchCaseExpression::canEvaluate(const core::TypedExprPtr& expr) {
  if (expr == nullptr || !expr->isCallKind() ||
      baseName(expr) != kFirstMatchCaseName) {
    return false;
  }
  return !firstMatchCaseBlocker(expr->inputs(), expr->type()).has_value();
}

std::shared_ptr<FirstMatchCaseExpression> FirstMatchCaseExpression::create(
    const core::TypedExprPtr& expr,
    const RowTypePtr& inputRowSchema,
    memory::MemoryPool* pool,
    const core::QueryConfig& config) {
  VELOX_CHECK(
      canEvaluate(expr),
      "first_match_case expression cannot be evaluated by "
      "FirstMatchCaseExpression: {}",
      expr->toString());
  std::shared_ptr<FirstMatchCaseExpression> node(
      new FirstMatchCaseExpression());
  node->expr_ = expr;
  node->inputRowSchema_ = inputRowSchema;
  const auto& inputs = expr->inputs();
  const auto& resultType = expr->type();
  node->resultType_ = veloxToCudfDataType(resultType);
  const bool hasElse = inputs.size() % 2 == 1;
  const auto numBranches =
      static_cast<int32_t>((inputs.size() - (hasElse ? 1 : 0)) / 2);
  node->numBranches_ = numBranches;

  // The AND-terms of the conditions, in WHEN order.
  std::vector<core::TypedExprPtr> terms;
  node->termBegin_.reserve(numBranches + 1);
  for (int32_t i = 0; i < numBranches; ++i) {
    node->termBegin_.push_back(static_cast<int32_t>(terms.size()));
    flattenFirstMatchTerms(inputs[2 * i], terms);
  }
  node->termBegin_.push_back(static_cast<int32_t>(terms.size()));

  // A constant branch is a row of the table; any other expression, a bare
  // column included, is a column branch evaluated over the batch.
  std::vector<core::TypedExprPtr> columnBranches;
  node->targets_.reserve(numBranches + 1);
  const auto classify = [&](const core::TypedExprPtr& result, int32_t row) {
    if (result->isConstantKind()) {
      node->targets_.push_back(row);
      return;
    }
    node->targets_.push_back(-static_cast<int32_t>(columnBranches.size()) - 1);
    columnBranches.push_back(result);
  };
  for (int32_t i = 0; i < numBranches; ++i) {
    classify(inputs[2 * i + 1], i);
  }
  if (hasElse) {
    classify(inputs.back(), numBranches);
  } else {
    node->targets_.push_back(numBranches);
  }
  const auto numColumnBranches = static_cast<int32_t>(columnBranches.size());

  // The schema the children compile against: the input columns, then one
  // synthetic column per hoisted subtree. A hoisted body sees the columns
  // hoisted before it alone, the count of views eval() hands it: the AST
  // places its own precomputed columns after the schema's.
  std::vector<std::string> names;
  std::vector<TypePtr> types;
  names.reserve(inputRowSchema->size());
  types.reserve(inputRowSchema->size());
  for (size_t i = 0; i < inputRowSchema->size(); ++i) {
    names.push_back(inputRowSchema->nameOf(i));
    types.push_back(inputRowSchema->childAt(i));
  }
  Substitutions substitutions;
  if (CudfConfig::getInstance().firstMatchCaseCseEnabled) {
    CandidateMap candidates;
    std::vector<const core::ITypedExpr*> order;
    bool unusedLambda{false};
    for (const auto& term : terms) {
      countSubtrees(term, candidates, order, unusedLambda);
    }
    for (const auto& branch : columnBranches) {
      countSubtrees(branch, candidates, order, unusedLambda);
    }
    std::vector<const Candidate*> shared;
    for (const auto* key : order) {
      const auto& candidate = candidates.at(key);
      if (candidate.count >= 2) {
        shared.push_back(&candidate);
      }
    }
    // Post-order: a subtree after every hoisted subtree inside it (a strict
    // subtree has fewer nodes); first-seen order among equals.
    std::stable_sort(
        shared.begin(),
        shared.end(),
        [](const Candidate* left, const Candidate* right) {
          return left->size < right->size;
        });
    int32_t nextName{0};
    for (const auto* candidate : shared) {
      // A name no column of the schema has: an outer first_match_case may
      // have extended this schema with hoisted columns of its own.
      std::string name;
      do {
        name = fmt::format("__fmc_cse{}__", nextName++);
      } while (std::find(names.begin(), names.end(), name) != names.end());
      const auto body = substitute(candidate->expr, substitutions);
      node->hoisted_.push_back(createCudfExpression(
          body,
          ROW(std::vector<std::string>(names), std::vector<TypePtr>(types)),
          pool,
          config));
      substitutions.emplace(
          candidate->expr.get(),
          std::make_shared<core::FieldAccessTypedExpr>(
              candidate->expr->type(), name));
      names.push_back(name);
      types.push_back(candidate->expr->type());
    }
  }
  const auto extendedSchema = ROW(std::move(names), std::move(types));
  node->terms_.reserve(terms.size());
  for (const auto& term : terms) {
    node->terms_.push_back(createCudfExpression(
        substitute(term, substitutions), extendedSchema, pool, config));
  }
  node->branches_.reserve(columnBranches.size());
  node->branchHoisted_.reserve(columnBranches.size());
  for (const auto& branch : columnBranches) {
    const auto substituted = substitute(branch, substitutions);
    node->branches_.push_back(createCudfExpression(
        substituted, extendedSchema, pool, config));
    node->branchHoisted_.push_back(hoistedColumnIndex(
        substituted, inputRowSchema->size(), extendedSchema));
  }

  // The constants table: row i the constant THEN_i or a NULL for a column
  // branch, row K the ELSE constant or a NULL; beside it one BOOL8 flag per
  // column branch, true in that branch's row alone, for the merge path.
  auto values = BaseVector::create(resultType, numBranches + 1, pool);
  std::vector<std::string> tableNames{"value"};
  std::vector<TypePtr> tableTypes{resultType};
  std::vector<VectorPtr> tableColumns;
  tableColumns.reserve(numColumnBranches + 1);
  std::vector<FlatVector<bool>*> flags;
  flags.reserve(numColumnBranches);
  for (int32_t slot = 0; slot < numColumnBranches; ++slot) {
    auto flag = BaseVector::create<FlatVector<bool>>(
        BOOLEAN(), numBranches + 1, pool);
    for (int32_t row = 0; row <= numBranches; ++row) {
      flag->set(row, false);
    }
    flags.push_back(flag.get());
    tableNames.push_back(fmt::format("flag{}", slot));
    tableTypes.push_back(BOOLEAN());
    tableColumns.push_back(std::move(flag));
  }
  for (int32_t row = 0; row <= numBranches; ++row) {
    const core::TypedExprPtr result = row < numBranches
        ? inputs[2 * row + 1]
        : (hasElse ? inputs.back() : nullptr);
    if (result != nullptr && result->isConstantKind()) {
      values->copy(constantVector(result, pool).get(), row, 0, 1);
    } else {
      values->setNull(row, true);
    }
    const int32_t target = node->targets_[row];
    if (target < 0) {
      flags[-target - 1]->set(row, true);
    }
  }
  tableColumns.insert(tableColumns.begin(), std::move(values));
  auto tableRows = std::make_shared<RowVector>(
      pool,
      ROW(std::move(tableNames), std::move(tableTypes)),
      BufferPtr(nullptr),
      numBranches + 1,
      std::move(tableColumns));
  // Uploaded once, on the thread's default stream from the current device
  // resource, as LookupCaseFunction's tables are; the sync completes it
  // before any operator stream gathers from it.
  auto stream = getDefaultStreamForCurrentThread();
  auto tempMr = get_temp_mr();
  node->constants_ = with_arrow::toCudfTable(tableRows, pool, stream, tempMr);
  stream.sync();
  const auto constants = node->constants_->view();
  VELOX_CHECK_EQ(constants.num_columns(), numColumnBranches + 1);
  VELOX_CHECK(
      constants.column(0).type() == node->resultType_,
      "first_match_case: the constants' cuDF type {} differs from the "
      "result's {}",
      static_cast<int32_t>(constants.column(0).type().id()),
      static_cast<int32_t>(node->resultType_.id()));
  for (int32_t slot = 0; slot < numColumnBranches; ++slot) {
    VELOX_CHECK(
        constants.column(1 + slot).type().id() == cudf::type_id::BOOL8,
        "first_match_case: a branch flag column is not BOOL8");
  }
  if (CudfConfig::getInstance().debugEnabled) {
    LOG(INFO) << "Patch 124: first_match_case compiled with " << numBranches
              << " branches, " << terms.size() << " AND-terms, "
              << numColumnBranches << " column branches and "
              << node->hoisted_.size()
              << " hoisted subexpressions: " << expr->toString();
  }
  return node;
}

ColumnOrView FirstMatchCaseExpression::eval(
    std::vector<cudf::column_view> inputColumnViews,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr,
    bool /*finalize*/) {
  VELOX_CHECK_NOT_NULL(constants_, "FirstMatchCaseExpression was closed");
  // The hoisted bodies were compiled against the schema's columns followed by
  // the columns hoisted before them, so the views must be the schema's.
  VELOX_CHECK_EQ(
      inputColumnViews.size(),
      inputRowSchema_->size(),
      "first_match_case takes the input columns of its schema");
  VELOX_CHECK(
      !inputColumnViews.empty(),
      "first_match_case needs an input column to size its result");
  const cudf::size_type numRows = inputColumnViews.front().size();
  if (numRows == 0) {
    return cudf::make_empty_column(resultType_);
  }
  auto tempMr = get_temp_mr();
  const auto numTerms = terms_.size();
  const auto numColumnBranches = branches_.size();

  // The hoisted subexpressions, each over the views the ones before it added,
  // finalized: a synthetic column carries the cuDF type of its Velox type, as
  // an input column of the operator does.
  auto views = std::move(inputColumnViews);
  views.reserve(views.size() + hoisted_.size());
  std::vector<ColumnOrView> hoistedColumns;
  hoistedColumns.reserve(hoisted_.size());
  for (const auto& hoisted : hoisted_) {
    hoistedColumns.push_back(
        hoisted->eval(views, stream, tempMr, /*finalize=*/true));
    views.push_back(asView(hoistedColumns.back()));
  }

  // The AND-terms, BOOL8 over every row, read by the kernel through their
  // raw pointers with their offsets, so a sliced view needs no copy.
  aot::FirstMatchArgs args{};
  args.numConditions = numBranches_;
  args.numTerms = static_cast<int32_t>(numTerms);
  args.constRows = numBranches_ + 1;
  std::vector<ColumnOrView> termColumns;
  termColumns.reserve(numTerms);
  for (size_t term = 0; term < numTerms; ++term) {
    termColumns.push_back(
        terms_[term]->eval(views, stream, tempMr, /*finalize=*/true));
    const auto view = asView(termColumns.back());
    VELOX_CHECK(
        view.type().id() == cudf::type_id::BOOL8,
        "first_match_case: a condition term is not BOOL8: {}",
        static_cast<int32_t>(view.type().id()));
    VELOX_CHECK_EQ(view.size(), numRows);
    args.termData[term] = view.head<uint8_t>();
    args.termMask[term] = view.has_nulls() ? view.null_mask() : nullptr;
    args.termOffset[term] = view.offset();
  }
  for (int32_t i = 0; i <= numBranches_; ++i) {
    args.termBegin[i] = termBegin_[i];
    args.target[i] = targets_[i];
  }

  // The column branches, over every row, in the result's cuDF type (a
  // branch of another type is cast first, as SwitchFunction aligns its
  // operands; not reached for the trees the rewrite emits), and their bytes
  // for the bound below, measured on the host: an owned column knows its
  // allocation, a bare reference to a hoisted column measures that column,
  // and a bare input column alone is measured from its view, its character
  // count read back only in a batch whose rows can reach the bound.
  const int64_t branchRows =
      static_cast<int64_t>(numRows) * static_cast<int64_t>(numColumnBranches);
  const bool countChars = branchRows >= kFirstMatchByteBoundMinRows;
  std::vector<ColumnOrView> branchColumns;
  branchColumns.reserve(numColumnBranches);
  int64_t branchBytes{0};
  for (size_t slot = 0; slot < numColumnBranches; ++slot) {
    auto column =
        branches_[slot]->eval(views, stream, tempMr, /*finalize=*/true);
    if (asView(column).type() != resultType_) {
      column = cudf::cast(asView(column), resultType_, stream, tempMr);
    }
    const auto view = asView(column);
    VELOX_CHECK_EQ(view.size(), numRows);
    auto bytes = ownedBytes(column);
    if (!bytes.has_value() && branchHoisted_[slot] >= 0) {
      bytes = ownedBytes(hoistedColumns[branchHoisted_[slot]]);
    }
    branchBytes +=
        bytes.has_value() ? *bytes : viewBytes(view, countChars, stream);
    branchColumns.push_back(std::move(column));
  }

  // The selection. Without a column branch the map addresses the constants
  // alone; with column branches it addresses their concatenation behind the
  // constants, unless their bytes (or the rows of the concatenation) exceed
  // what one gather should carry, when the map names the table row and the
  // branches are merged one at a time behind the gathered flags.
  const auto constants = constants_->view();
  const int64_t concatenatedRows = static_cast<int64_t>(numBranches_ + 1) +
      static_cast<int64_t>(numColumnBranches) * numRows;
  const bool concatenate = numColumnBranches == 0 ||
      (branchBytes <= concatMaxBytes() &&
       concatenatedRows <= std::numeric_limits<cudf::size_type>::max());
  auto gatherMap = aot::firstMatchGatherMap(
      args, numRows, /*writeConstantRowIndex=*/!concatenate, stream, tempMr);
  if (concatenate) {
    std::unique_ptr<cudf::column> concatenated;
    cudf::column_view source = constants.column(0);
    if (numColumnBranches > 0) {
      std::vector<cudf::column_view> parts;
      parts.reserve(numColumnBranches + 1);
      parts.push_back(source);
      for (auto& branch : branchColumns) {
        parts.push_back(asView(branch));
      }
      concatenated = cudf::concatenate(parts, stream, tempMr);
      source = concatenated->view();
    }
    auto gathered = cudf::gather(
        cudf::table_view{{source}},
        gatherMap->view(),
        cudf::out_of_bounds_policy::DONT_CHECK,
        cudf::negative_index_policy::NOT_ALLOWED,
        stream,
        cudf::memory_resources{mr, tempMr});
    auto columns = gathered->release();
    VELOX_CHECK_EQ(columns.size(), 1);
    return std::move(columns[0]);
  }
  auto gathered = cudf::gather(
      constants,
      gatherMap->view(),
      cudf::out_of_bounds_policy::DONT_CHECK,
      cudf::negative_index_policy::NOT_ALLOWED,
      stream,
      cudf::memory_resources{tempMr, tempMr});
  auto columns = gathered->release();
  VELOX_CHECK_EQ(columns.size(), numColumnBranches + 1);
  std::unique_ptr<cudf::column> result = std::move(columns[0]);
  for (size_t slot = 0; slot < numColumnBranches; ++slot) {
    // The rows of this branch take its values, every other row keeps what it
    // has; the branch is released once merged, so one is alive at a time.
    const bool last = slot + 1 == numColumnBranches;
    auto merged = cudf::copy_if_else(
        asView(branchColumns[slot]),
        result->view(),
        columns[1 + slot]->view(),
        stream,
        last ? mr : tempMr);
    branchColumns[slot] = std::unique_ptr<cudf::column>{};
    result = std::move(merged);
  }
  return result;
}

void FirstMatchCaseExpression::close() {
  // The children first, as LambdaExpression::close() does, so that a child's
  // own teardown (an AST's scalars, a JIT's module) runs here and not only
  // from its destructor once the last holder lets go.
  for (auto& hoisted : hoisted_) {
    hoisted->close();
  }
  for (auto& term : terms_) {
    term->close();
  }
  for (auto& branch : branches_) {
    branch->close();
  }
  hoisted_.clear();
  terms_.clear();
  branches_.clear();
  constants_.reset();
}

void FirstMatchCaseExpression::checkDeviceErrors(bool wait) {
  for (const auto& hoisted : hoisted_) {
    hoisted->checkDeviceErrors(wait);
  }
  for (const auto& term : terms_) {
    term->checkDeviceErrors(wait);
  }
  for (const auto& branch : branches_) {
    branch->checkDeviceErrors(wait);
  }
}

int64_t& FirstMatchCaseExpression::concatMaxBytes() {
  static int64_t bytes{kFirstMatchConcatMaxBytes};
  return bytes;
}

void registerFirstMatchCaseEvaluator(int priority) {
  registerCudfExpressionEvaluator(
      kFirstMatchCaseName,
      priority,
      [](const core::TypedExprPtr& expr) {
        return FirstMatchCaseExpression::canEvaluate(expr);
      },
      [](const core::TypedExprPtr& expr,
         const RowTypePtr& row,
         memory::MemoryPool* pool,
         const core::QueryConfig& config) -> std::shared_ptr<CudfExpression> {
        return FirstMatchCaseExpression::create(expr, row, pool, config);
      },
      /*overwrite=*/false);
}

} // namespace facebook::velox::cudf_velox::prestosql
