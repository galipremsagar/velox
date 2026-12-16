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

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/AstUtils.h"
#include "velox/experimental/cudf/expression/prestosql/LookupCaseFunction.h"
#include "velox/experimental/cudf/expression/prestosql/MapFunctions.h"

#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/FlatVector.h"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/join/distinct_hash_join.hpp>
#include <cudf/join/join.hpp>
#include <cudf/replace.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/device_uvector.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace facebook::velox::cudf_velox::prestosql {

bool isLookupCaseKeyType(const TypePtr& type) {
  return isMapLookupKeyType(type) || type->kind() == TypeKind::BOOLEAN;
}

bool isLookupCaseValueType(const TypePtr& type) {
  return hasCudfScalar(type) && !isTimestampWithTimeZoneType(type) &&
      !type->isDecimal() && !type->isIntervalDayTime() &&
      !type->isIntervalYearMonth() && tryVeloxToCudfDataType(type).has_value();
}

namespace {

// The rewrite emits at most this many keys (its dedupe on the host is
// quadratic); the telemetry's largest CASE has 33.
constexpr size_t kMaxLookupCaseKeys = 4096;

// True for the lookup_case_self name, with or without a function prefix.
bool isSelfName(const std::string& name) {
  constexpr std::string_view kSuffix{"_self"};
  return name.size() >= kSuffix.size() &&
      name.compare(name.size() - kSuffix.size(), kSuffix.size(), kSuffix) ==
      0;
}

// The value of a non-NULL scalar constant as a Variant; nullopt for a NULL
// or a non-constant.
std::optional<Variant> constantKey(const core::TypedExprPtr& expr) {
  if (!expr->isConstantKind()) {
    return std::nullopt;
  }
  const auto* constant = expr->asUnchecked<core::ConstantTypedExpr>();
  if (constant->isNull()) {
    return std::nullopt;
  }
  if (constant->hasValueVector()) {
    return constant->valueVector()->variantAt(0);
  }
  return constant->value();
}

// A constant's value as a one-row vector (ArrayAccessFunctions.cpp reads its
// constants the same way).
VectorPtr constantVector(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* pool) {
  const auto* constant = expr->asUnchecked<core::ConstantTypedExpr>();
  return constant->hasValueVector() ? constant->valueVector()
                                    : constant->toConstantVector(pool);
}

} // namespace

bool LookupCaseFunction::canEvaluate(const core::TypedExprPtr& expr) {
  if (!expr->isCallKind()) {
    return false;
  }
  const bool elseIsSubject =
      isSelfName(expr->asUnchecked<core::CallTypedExpr>()->name());
  const auto& inputs = expr->inputs();
  // The subject and at least two (WHEN, THEN) pairs; an ELSE after the pairs
  // makes the count even, and the _self form takes none.
  if (inputs.size() < 5 || (elseIsSubject && inputs.size() % 2 == 0)) {
    return false;
  }
  const bool hasElseInput = !elseIsSubject && inputs.size() % 2 == 0;
  const auto& subject = inputs[0];
  const auto& subjectType = subject->type();
  const auto& resultType = expr->type();
  if (subject->isConstantKind() || !isLookupCaseKeyType(subjectType) ||
      !isLookupCaseValueType(resultType) ||
      (elseIsSubject && !subjectType->equivalent(*resultType))) {
    return false;
  }
  const size_t numKeys = (inputs.size() - 1 - (hasElseInput ? 1 : 0)) / 2;
  if (numKeys > kMaxLookupCaseKeys) {
    return false;
  }
  std::vector<Variant> keys;
  keys.reserve(numKeys);
  for (size_t i = 0; i < numKeys; ++i) {
    const auto& when = inputs[1 + 2 * i];
    const auto& then = inputs[2 + 2 * i];
    if (!when->type()->equivalent(*subjectType) || !then->isConstantKind() ||
        !then->type()->equivalent(*resultType)) {
      return false;
    }
    // A non-constant or a NULL WHEN value.
    const auto key = constantKey(when);
    if (!key.has_value()) {
      return false;
    }
    // The hash join is undefined over duplicate keys.
    for (const auto& seen : keys) {
      if (seen.kind() == key->kind() && seen == *key) {
        return false;
      }
    }
    keys.push_back(*key);
  }
  return !hasElseInput || inputs.back()->type()->equivalent(*resultType);
}

LookupCaseFunction::LookupCaseFunction(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* pool,
    bool elseIsSubject)
    : elseIsSubject_(elseIsSubject) {
  VELOX_CHECK(
      canEvaluate(expr),
      "lookup_case expression cannot be evaluated by LookupCaseFunction: {}",
      expr->toString());
  const auto& inputs = expr->inputs();
  const auto& subjectType = inputs[0]->type();
  const auto& resultType = expr->type();
  hasElseInput_ = !elseIsSubject_ && inputs.size() % 2 == 0;
  elseIsConstant_ = hasElseInput_ && inputs.back()->isConstantKind();
  numKeys_ = static_cast<cudf::size_type>(
      (inputs.size() - 1 - (hasElseInput_ ? 1 : 0)) / 2);

  // The WHEN values as a column of K rows; the THEN results as one of K + 1
  // rows with the ELSE constant, or a NULL, in row K, beside a flag column
  // that is true in the K result rows and false in row K. A miss is sent to
  // row K, so eval() needs no second pass for the ELSE, and a column ELSE
  // selects by the gathered flag without a comparison.
  auto keys = BaseVector::create(subjectType, numKeys_, pool);
  auto values = BaseVector::create(resultType, numKeys_ + 1, pool);
  auto matched =
      BaseVector::create<FlatVector<bool>>(BOOLEAN(), numKeys_ + 1, pool);
  for (cudf::size_type i = 0; i < numKeys_; ++i) {
    keys->copy(constantVector(inputs[1 + 2 * i], pool).get(), i, 0, 1);
    values->copy(constantVector(inputs[2 + 2 * i], pool).get(), i, 0, 1);
    matched->set(i, true);
  }
  matched->set(numKeys_, false);
  if (elseIsConstant_) {
    values->copy(constantVector(inputs.back(), pool).get(), numKeys_, 0, 1);
  } else {
    values->setNull(numKeys_, true);
  }
  // cudf::distinct_hash_join is undefined over duplicate build keys:
  // canEvaluate() compared the literals as Variants, this compares them as
  // the vector does.
  for (cudf::size_type i = 0; i < numKeys_; ++i) {
    VELOX_CHECK(
        !keys->isNullAt(i),
        "lookup_case takes no NULL WHEN value: {}",
        expr->toString());
    for (cudf::size_type j = 0; j < i; ++j) {
      VELOX_CHECK(
          !keys->equalValueAt(keys.get(), i, j),
          "lookup_case takes distinct WHEN values: {}",
          expr->toString());
    }
  }
  // The remap of eval(): the join's no-match index becomes K, the ELSE row.
  // A one-row table rather than two scalars: cuDF reads a scalar's validity
  // on the host at every use, a column's not.
  auto noMatch = BaseVector::create<FlatVector<int32_t>>(INTEGER(), 1, pool);
  noMatch->set(0, cudf::JoinNoMatch);
  auto pastEnd = BaseVector::create<FlatVector<int32_t>>(INTEGER(), 1, pool);
  pastEnd->set(0, numKeys_);

  auto keyRows = std::make_shared<RowVector>(
      pool,
      ROW({"key"}, {subjectType}),
      BufferPtr(nullptr),
      numKeys_,
      std::vector<VectorPtr>{std::move(keys)});
  auto valueRows = std::make_shared<RowVector>(
      pool,
      ROW({"value", "matched"}, {resultType, BOOLEAN()}),
      BufferPtr(nullptr),
      numKeys_ + 1,
      std::vector<VectorPtr>{std::move(values), std::move(matched)});
  auto remapRows = std::make_shared<RowVector>(
      pool,
      ROW({"no_match", "past_end"}, {INTEGER(), INTEGER()}),
      BufferPtr(nullptr),
      1,
      std::vector<VectorPtr>{std::move(noMatch), std::move(pastEnd)});

  // Uploaded and built once, on the thread's default stream from the current
  // device resource, as MapElementAtFunction's entries are; the sync at the
  // end completes them before any operator stream probes.
  auto stream = getDefaultStreamForCurrentThread();
  auto tempMr = get_temp_mr();
  keys_ = with_arrow::toCudfTable(keyRows, pool, stream, tempMr);
  values_ = with_arrow::toCudfTable(valueRows, pool, stream, tempMr);
  remap_ = with_arrow::toCudfTable(remapRows, pool, stream, tempMr);
  keyType_ = keys_->view().column(0).type();
  valueType_ = values_->view().column(0).type();
  // The probe compares the subject column with the keys and needs identical
  // types; the gathered values go out as the result without a cast; the
  // remap replaces values of the join's index type.
  VELOX_CHECK(
      keyType_ == veloxToCudfDataType(subjectType),
      "lookup_case: the WHEN values' cuDF type {} differs from the "
      "subject's {}",
      static_cast<int32_t>(keyType_.id()),
      static_cast<int32_t>(veloxToCudfDataType(subjectType).id()));
  VELOX_CHECK(
      valueType_ == veloxToCudfDataType(resultType),
      "lookup_case: the THEN values' cuDF type {} differs from the result's {}",
      static_cast<int32_t>(valueType_.id()),
      static_cast<int32_t>(veloxToCudfDataType(resultType).id()));
  const cudf::data_type indexType{cudf::type_to_id<cudf::size_type>()};
  VELOX_CHECK(
      remap_->view().column(0).type() == indexType &&
          remap_->view().column(1).type() == indexType,
      "lookup_case: the remap table is not of the join's index type");
  // EQUAL: the probe then hashes and compares every subject row, a NULL one
  // included, and its comparator never equates a NULL with a value (the
  // table holds no NULL key), so a NULL subject finds no match without a
  // bitmask pass; UNEQUAL would add one per batch over a nullable subject.
  join_ = std::make_unique<cudf::distinct_hash_join>(
      keys_->view(), cudf::null_equality::EQUAL, 0.5, stream, get_temp_mr());
  stream.sync();
}

ColumnOrView LookupCaseFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  const bool elseIsColumn = hasElseInput_ && !elseIsConstant_;
  const size_t expectedInputs = elseIsColumn ? 2 : 1;
  VELOX_CHECK_EQ(
      inputColumns.size(),
      expectedInputs,
      "lookup_case takes the subject column{}",
      elseIsColumn ? " and the ELSE column" : "");
  auto tempMr = get_temp_mr();
  const auto subject = asView(inputColumns[0]);
  VELOX_CHECK(
      subject.type() == keyType_,
      "lookup_case: the subject's cuDF type {} differs from the WHEN "
      "values' {}",
      static_cast<int32_t>(subject.type().id()),
      static_cast<int32_t>(keyType_.id()));

  // The key row each subject value equals, or cudf::JoinNoMatch (negative)
  // for a value no key equals and for a NULL subject: cuDF's probe hashes
  // every row (its has_nulls is a constant true) and its comparator never
  // equates a NULL with a value, and the table holds no NULL key. (Should a
  // later cuDF derive has_nulls from the tables, a NULL subject would need
  // copy_if_else(pastEnd, indices, is_null(subject)) here.) One kernel and
  // the sync of the probe table's device view.
  auto indices = join_->left_join(cudf::table_view{{subject}}, stream, tempMr);
  const cudf::column_view indexView{
      cudf::device_span<cudf::size_type const>{*indices}};
  // No match to K, the ELSE row: one kernel over the one-row remap table.
  // (negative_index_policy::ALLOWED cannot do it, INT32_MIN + (K + 1) is
  // still negative; cudf::clamp with scalar bounds reads their validity on
  // the host at every batch.)
  const auto remap = remap_->view();
  auto gatherMap = cudf::find_and_replace_all(
      indexView, remap.column(0), remap.column(1), stream, tempMr);
  // The values of those rows: the result when the ELSE is a constant or
  // absent (row K holds it or a NULL). For a column ELSE the flags come with
  // them, true where a key matched.
  const bool elseFromColumn = elseIsColumn || elseIsSubject_;
  const auto values = values_->view();
  rmm::device_async_resource_ref gatherMr = elseFromColumn ? tempMr : mr;
  auto gathered = cudf::gather(
      elseFromColumn ? values : cudf::table_view{{values.column(0)}},
      gatherMap->view(),
      cudf::out_of_bounds_policy::DONT_CHECK,
      cudf::negative_index_policy::NOT_ALLOWED,
      stream,
      cudf::memory_resources{gatherMr, tempMr});
  auto gatheredColumns = gathered->release();
  if (!elseFromColumn) {
    VELOX_CHECK_EQ(gatheredColumns.size(), 1);
    return std::move(gatheredColumns[0]);
  }
  // The ELSE is a column (an input field, or the subject itself): the rows a
  // key matched take the gathered value, the others, a NULL subject's among
  // them, the column's.
  VELOX_CHECK_EQ(gatheredColumns.size(), 2);
  cudf::column_view elseView =
      elseIsSubject_ ? subject : asView(inputColumns[1]);
  std::unique_ptr<cudf::column> castElse;
  if (elseView.type() != valueType_) {
    // Not reached for the trees the rewrite emits (the ELSE has the result's
    // type); SwitchFunction aligns its branches the same way.
    castElse = cudf::cast(elseView, valueType_, stream, tempMr);
    elseView = castElse->view();
  }
  return cudf::copy_if_else(
      gatheredColumns[0]->view(),
      elseView,
      gatheredColumns[1]->view(),
      stream,
      mr);
}

} // namespace facebook::velox::cudf_velox::prestosql
