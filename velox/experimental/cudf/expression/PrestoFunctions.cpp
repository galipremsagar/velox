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
#include "velox/experimental/cudf/expression/CommonFunctions.h"
#include "velox/experimental/cudf/expression/DateTruncFunction.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"
#include "velox/experimental/cudf/expression/LambdaFunctions.h"
#include "velox/experimental/cudf/expression/PrestoFunctions.h"
#include "velox/experimental/cudf/expression/prestosql/ArrayFunctions.h"
#include "velox/experimental/cudf/expression/prestosql/ArrayJoinFunction.h"
#include "velox/experimental/cudf/expression/prestosql/JsonFunctions.h"
#include "velox/experimental/cudf/expression/prestosql/LookupCaseFunction.h"
#include "velox/experimental/cudf/expression/prestosql/MapFunctions.h"
#include "velox/experimental/cudf/expression/prestosql/SequenceFunction.h"
#include "velox/experimental/cudf/expression/prestosql/DateAddFunction.h"
#include "velox/experimental/cudf/expression/prestosql/DatePlusIntervalFunction.h"
#include "velox/experimental/cudf/expression/prestosql/DateTimeArithmeticFunctions.h"
#include "velox/experimental/cudf/expression/prestosql/DateTimeFormatFunctions.h"
#include "velox/experimental/cudf/expression/prestosql/FromBaseFunction.h"
// Patch 130: to_utf8, md5, sha256, to_hex and crc32.
#include "velox/experimental/cudf/expression/prestosql/HashFunctions.h"
#include "velox/experimental/cudf/expression/prestosql/Iso8601Functions.h"
#include "velox/experimental/cudf/expression/prestosql/StringFunctions.h"
#include "velox/experimental/cudf/expression/prestosql/TimestampWithTimeZoneFunctions.h"
#include "velox/experimental/cudf/expression/prestosql/UnixtimeFunctions.h"

#include "velox/common/base/Exceptions.h"
#include "velox/expression/FunctionSignature.h"
#include "velox/vector/BaseVector.h"
#include "velox/vector/SimpleVector.h"

#include "velox/experimental/cudf/expression/AstUtils.h"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/lists/contains.hpp>
#include <cudf/lists/extract.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/contains.hpp>
#include <cudf/strings/split/split.hpp>
#include <cudf/strings/regex/regex_program.hpp>
#include <cudf/strings/slice.hpp>
#include <cudf/strings/attributes.hpp>
#include <cudf/strings/split/split_re.hpp>
#include <cudf/unary.hpp>

#include <algorithm>
#include <limits>
#include <cudf/replace.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/strings/strip.hpp>

#include <cstring>

#include <memory>
#include <optional>
#include <string_view>

namespace facebook::velox::cudf_velox {
namespace {

// Reads the scalar value of a constant expression, materialising the constant
// vector via pool when the ConstantTypedExpr does not already hold one.
template <typename T>
T constantScalarValue(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* pool) {
  const auto* constExpr = expr->asUnchecked<core::ConstantTypedExpr>();
  const auto vector = constExpr->hasValueVector()
      ? constExpr->valueVector()
      : constExpr->toConstantVector(pool);
  return vector->template as<SimpleVector<T>>()->valueAt(0);
}

void registerPrestoArrayAccessFunctions(const std::string& prefix) {
  // Presto element_at is 1-based, allows negative indices from the end, and
  // returns NULL for out-of-bounds indices.
  registerArrayAccessFunction(
      prefix + "element_at",
      ArrayAccessPolicy{
          .allowNegativeIndices = true,
          .nullOnNegativeIndices = false,
          .allowOutOfBound = true,
          .indexStartsAtOne = true,
      },
      arrayAccessSignatures({"integer", "bigint"}));

  // Presto subscript is 1-based and raises on negative or out-of-bounds
  // indices.
  registerArrayAccessFunction(
      prefix + "subscript",
      ArrayAccessPolicy{
          .allowNegativeIndices = false,
          .nullOnNegativeIndices = false,
          .allowOutOfBound = false,
          .indexStartsAtOne = true,
      },
      arrayAccessSignatures({"integer", "bigint"}));
}

// Patch 82: the non-null integral value of a constant expression (BIGINT,
// INTEGER, SMALLINT or TINYINT), from its value vector or its Variant.
std::optional<int64_t> constantIntegralValue(const core::TypedExprPtr& expr);

class SubstrFunction : public CudfFunction {
 public:
  // Patch 120: the start and the length may be columns (the telemetry's
  // substr(trim(x), strpos(trim(x), ',') + 1): 28 queries kept their
  // FilterProject on the CPU for it). A NULL constant keeps the CPU.
  static bool canEvaluate(const core::TypedExprPtr& expr) {
    const auto& inputs = expr->inputs();
    if (inputs.size() < 2 || inputs.size() > 3 || !expr->type()->isVarchar()) {
      return false;
    }
    if (inputs[0]->isConstantKind() || !inputs[0]->type()->isVarchar()) {
      return false;
    }
    for (size_t i = 1; i < inputs.size(); ++i) {
      const auto& type = inputs[i]->type();
      if (!type->isBigint() && !type->isInteger()) {
        return false;
      }
      if (inputs[i]->isConstantKind() &&
          !constantIntegralValue(inputs[i]).has_value()) {
        return false;
      }
    }
    return true;
  }

  SubstrFunction(const core::TypedExprPtr& expr, memory::MemoryPool* pool) {
    VELOX_CHECK(
        canEvaluate(expr),
        "substr expression cannot be evaluated by SubstrFunction");
    const auto& inputs = expr->inputs();
    startIsColumn_ = !inputs[1]->isConstantKind();
    if (!startIsColumn_) {
      startValue_ = *constantIntegralValue(inputs[1]);
    }
    hasLength_ = inputs.size() > 2;
    if (hasLength_) {
      lengthIsColumn_ = !inputs[2]->isConstantKind();
      if (!lengthIsColumn_) {
        lengthValue_ = *constantIntegralValue(inputs[2]);
      }
    }
    // A constant start and length: one slice for every row where cuDF's
    // positions agree with Presto's, a start and a length of 1 or more. A
    // start of 0 or less (the empty string, or a count from the end) or a
    // length of 0 or less (the empty string) follows Presto's rules in
    // evalWithColumns().
    useScalarSlice_ = !startIsColumn_ && !lengthIsColumn_ &&
        startValue_ >= 1 && (!hasLength_ || lengthValue_ >= 1);
    if (useScalarSlice_) {
      constexpr int64_t kMaxPosition =
          std::numeric_limits<cudf::size_type>::max();
      // cuDF positions start at 0, Presto's at 1. A position past
      // cudf::size_type is past every string: clamped, not wrapped.
      start_ = static_cast<cudf::size_type>(
          std::min<int64_t>(startValue_ - 1, kMaxPosition));
      if (hasLength_) {
        // cuDF takes [begin, end), Presto a length.
        end_ = static_cast<cudf::size_type>(
            lengthValue_ > kMaxPosition - start_ ? kMaxPosition
                                                 : start_ + lengthValue_);
      }
    }
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    auto inputCol = asView(inputColumns[0]);
    if (useScalarSlice_) {
      const auto start = std::optional<cudf::size_type>{start_};
      const auto end =
          hasLength_ ? std::optional<cudf::size_type>{end_} : std::nullopt;
      const auto step = std::optional<cudf::size_type>{1};
      return cudf::strings::slice_strings(
          inputCol, start, end, step, stream, mr);
    }
    return evalWithColumns(inputColumns, stream, mr);
  }

 private:
  // Presto's rules (velox/functions/prestosql/StringFunctions.h): a start of
  // 0, a length of 0 or less, a start past the end or a negative start that
  // reaches before the first character give the empty string; a negative
  // start counts from the end (-1 is the last character); the length is
  // clamped to the characters left. NULL where the string, the start or the
  // length is NULL.
  ColumnOrView evalWithColumns(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const {
    const auto int64Type = cudf::data_type{cudf::type_id::INT64};
    const auto int32Type = cudf::data_type{cudf::type_id::INT32};
    const auto boolType = cudf::data_type{cudf::type_id::BOOL8};
    auto tempMr = get_temp_mr();
    const auto strings = asView(inputColumns[0]);
    const cudf::strings_column_view stringsView(strings);
    // The column inputs follow the string in order; the constants are not
    // among them.
    size_t next = 1;
    std::optional<cudf::column_view> startColumn;
    std::optional<cudf::column_view> lengthColumn;
    if (startIsColumn_) {
      startColumn = asView(inputColumns[next++]);
    }
    if (lengthIsColumn_) {
      lengthColumn = asView(inputColumns[next++]);
    }
    VELOX_CHECK_EQ(
        inputColumns.size(), next, "substr: unexpected number of column inputs");

    // Everything in INT64: the characters of each string, the start and the
    // length as given.
    auto characters32 = cudf::strings::count_characters(stringsView, stream, tempMr);
    auto n = cudf::cast(characters32->view(), int64Type, stream, tempMr);
    cudf::numeric_scalar<int64_t> zero(0, true, stream, tempMr);
    cudf::numeric_scalar<int64_t> one(1, true, stream, tempMr);
    std::unique_ptr<cudf::column> start = startIsColumn_
        ? cudf::cast(*startColumn, int64Type, stream, tempMr)
        : cudf::make_column_from_scalar(
              cudf::numeric_scalar<int64_t>(startValue_, true, stream, tempMr),
              strings.size(),
              stream,
              tempMr);
    const auto op = [&](const cudf::column_view& lhs,
                        const cudf::column_view& rhs,
                        cudf::binary_operator binop,
                        cudf::data_type type) {
      return cudf::binary_operation(lhs, rhs, binop, type, stream, tempMr);
    };
    const auto opScalar = [&](const cudf::column_view& lhs,
                              const cudf::scalar& rhs,
                              cudf::binary_operator binop,
                              cudf::data_type type) {
      return cudf::binary_operation(lhs, rhs, binop, type, stream, tempMr);
    };
    // A negative start counts from the end: n + start + 1 (1-based).
    auto negative = opScalar(start->view(), zero, cudf::binary_operator::LESS, boolType);
    auto fromEnd = op(n->view(), start->view(), cudf::binary_operator::ADD, int64Type);
    fromEnd = opScalar(fromEnd->view(), one, cudf::binary_operator::ADD, int64Type);
    auto adjusted = cudf::copy_if_else(
        fromEnd->view(), start->view(), negative->view(), stream, tempMr);
    // Valid: start != 0, 1 <= adjusted <= n, and a positive length.
    auto nonZero = opScalar(start->view(), zero, cudf::binary_operator::NOT_EQUAL, boolType);
    auto atLeastOne = opScalar(adjusted->view(), one, cudf::binary_operator::GREATER_EQUAL, boolType);
    auto withinEnd = op(adjusted->view(), n->view(), cudf::binary_operator::LESS_EQUAL, boolType);
    auto valid = op(nonZero->view(), atLeastOne->view(), cudf::binary_operator::LOGICAL_AND, boolType);
    valid = op(valid->view(), withinEnd->view(), cudf::binary_operator::LOGICAL_AND, boolType);
    std::unique_ptr<cudf::column> length;
    if (hasLength_) {
      length = lengthIsColumn_
          ? cudf::cast(*lengthColumn, int64Type, stream, tempMr)
          : cudf::make_column_from_scalar(
                cudf::numeric_scalar<int64_t>(lengthValue_, true, stream, tempMr),
                strings.size(),
                stream,
                tempMr);
      auto positive = opScalar(length->view(), zero, cudf::binary_operator::GREATER, boolType);
      valid = op(valid->view(), positive->view(), cudf::binary_operator::LOGICAL_AND, boolType);
    }
    // The 0-based [begin, end) of each row: adjusted - 1 and the smaller of
    // adjusted - 1 + length and n; [0, 0) where the row is not valid. A NULL
    // anywhere gives a NULL validity, which copy_if_else reads as false.
    auto begin = opScalar(adjusted->view(), one, cudf::binary_operator::SUB, int64Type);
    std::unique_ptr<cudf::column> end;
    if (hasLength_) {
      // The length is clamped to the characters before the add: begin +
      // length would wrap for a length within begin of INT64_MAX.
      auto clampedLength = op(length->view(), n->view(), cudf::binary_operator::NULL_MIN, int64Type);
      end = op(begin->view(), clampedLength->view(), cudf::binary_operator::ADD, int64Type);
      end = op(end->view(), n->view(), cudf::binary_operator::NULL_MIN, int64Type);
    } else {
      end = std::make_unique<cudf::column>(n->view(), stream, tempMr);
    }
    auto beginOrZero = cudf::copy_if_else(begin->view(), zero, valid->view(), stream, tempMr);
    auto endOrZero = cudf::copy_if_else(end->view(), zero, valid->view(), stream, tempMr);
    // slice_strings takes positions without nulls (a NULL string keeps its
    // NULL output whatever its positions).
    auto beginFilled = cudf::replace_nulls(beginOrZero->view(), zero, stream, tempMr);
    auto endFilled = cudf::replace_nulls(endOrZero->view(), zero, stream, tempMr);
    auto begin32 = cudf::cast(beginFilled->view(), int32Type, stream, tempMr);
    auto end32 = cudf::cast(endFilled->view(), int32Type, stream, tempMr);
    auto sliced = cudf::strings::slice_strings(
        stringsView, begin32->view(), end32->view(), stream, mr);
    if (!startIsColumn_ && !lengthIsColumn_) {
      return sliced;
    }
    // NULL where the start or the length is NULL.
    std::unique_ptr<cudf::column> anyNull;
    if (startIsColumn_) {
      anyNull = cudf::is_null(*startColumn, stream, tempMr);
    }
    if (lengthIsColumn_) {
      auto lengthNull = cudf::is_null(*lengthColumn, stream, tempMr);
      anyNull = anyNull
          ? op(anyNull->view(), lengthNull->view(), cudf::binary_operator::LOGICAL_OR, boolType)
          : std::move(lengthNull);
    }
    cudf::string_scalar nullString("", /*is_valid=*/false, stream, tempMr);
    return cudf::copy_if_else(
        nullString, sliced->view(), anyNull->view(), stream, mr);
  }

  bool startIsColumn_{false};
  bool lengthIsColumn_{false};
  bool hasLength_{false};
  bool useScalarSlice_{false};
  int64_t startValue_{0};
  int64_t lengthValue_{0};
  cudf::size_type start_{0};
  cudf::size_type end_{0};
};

// Patch 82: the non-null integral value of a constant expression (BIGINT,
// INTEGER, SMALLINT or TINYINT), from its value vector or its Variant.
std::optional<int64_t> constantIntegralValue(const core::TypedExprPtr& expr) {
  if (expr == nullptr || !expr->isConstantKind()) {
    return std::nullopt;
  }
  const auto* constExpr = expr->asUnchecked<core::ConstantTypedExpr>();
  const auto kind = constExpr->type()->kind();
  if (constExpr->hasValueVector()) {
    const auto& vector = constExpr->valueVector();
    if (vector->isNullAt(0)) {
      return std::nullopt;
    }
    switch (kind) {
      case TypeKind::BIGINT:
        return vector->as<SimpleVector<int64_t>>()->valueAt(0);
      case TypeKind::INTEGER:
        return vector->as<SimpleVector<int32_t>>()->valueAt(0);
      case TypeKind::SMALLINT:
        return vector->as<SimpleVector<int16_t>>()->valueAt(0);
      case TypeKind::TINYINT:
        return vector->as<SimpleVector<int8_t>>()->valueAt(0);
      default:
        return std::nullopt;
    }
  }
  const auto& value = constExpr->value();
  if (value.isNull()) {
    return std::nullopt;
  }
  switch (kind) {
    case TypeKind::BIGINT:
      return value.value<TypeKind::BIGINT>();
    case TypeKind::INTEGER:
      return value.value<TypeKind::INTEGER>();
    case TypeKind::SMALLINT:
      return value.value<TypeKind::SMALLINT>();
    case TypeKind::TINYINT:
      return value.value<TypeKind::TINYINT>();
    default:
      return std::nullopt;
  }
}

// Patch 82: split_part(string, constant delimiter, constant index) with
// Presto's semantics: fields split on the literal delimiter (no regex), the
// 1-based index, NULL for a NULL string and for an index past the last field,
// empty fields kept ('a__b' -> 'a', '', 'b'), the empty string's first field
// the empty string. The telemetry workload uses it as split_part(name, '_', 1),
// split_part(path, '/', 2), split_part(x, ':', 2) and split_part(x, '.', 3)
// (6 sampled queries, ~9k production runs a day). An empty delimiter (Presto:
// the index-th code point), a NULL constant, an index below one (a user error
// on the CPU) or a non-constant delimiter/index stay on the CPU.
class SplitPartFunction : public CudfFunction {
 public:
  static bool canEvaluate(const core::TypedExprPtr& expr) {
    if (expr->inputs().size() != 3 || !expr->type()->isVarchar()) {
      return false;
    }
    const auto& inputs = expr->inputs();
    if (inputs[0]->isConstantKind() || !inputs[0]->type()->isVarchar()) {
      return false;
    }
    const auto delimiter = constantVarcharValue(inputs[1]);
    if (!delimiter.has_value() || delimiter->size() == 0) {
      return false;
    }
    const auto index = constantIntegralValue(inputs[2]);
    return index.has_value() && *index >= 1 &&
        *index < std::numeric_limits<cudf::size_type>::max();
  }

  explicit SplitPartFunction(const core::TypedExprPtr& expr) {
    VELOX_CHECK(
        canEvaluate(expr),
        "split_part expression cannot be evaluated by SplitPartFunction");
    delimiter_ = std::string(*constantVarcharValue(expr->inputs()[1]));
    index_ =
        static_cast<cudf::size_type>(*constantIntegralValue(expr->inputs()[2]));
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    VELOX_CHECK_EQ(
        inputColumns.size(), 1, "split_part takes one column input");
    const auto strings = asView(inputColumns[0]);
    auto tempMr = get_temp_mr();
    cudf::string_scalar delimiter(delimiter_, true, stream, tempMr);
    // At most index_ splits: the field asked for is the last one kept.
    auto fields = cudf::strings::split_record(
        cudf::strings_column_view(strings), delimiter, index_, stream, tempMr);
    auto part = cudf::lists::extract_list_element(
        cudf::lists_column_view(fields->view()), index_ - 1, stream, mr);
    if (index_ == 1) {
      // The empty string has one empty field on the CPU; cuDF may give its
      // split no token. Put the empty string back where the input is empty
      // (a NULL input compares as NULL, which copy_if_else reads as false).
      cudf::string_scalar emptyValue(std::string(), true, stream, tempMr);
      auto isEmpty = cudf::binary_operation(
          strings,
          emptyValue,
          cudf::binary_operator::EQUAL,
          cudf::data_type{cudf::type_id::BOOL8},
          stream,
          tempMr);
      return cudf::copy_if_else(
          emptyValue, part->view(), isEmpty->view(), stream, mr);
    }
    return part;
  }

 private:
  std::string delimiter_;
  cudf::size_type index_{1};
};

// Patch 59: trim / ltrim / rtrim of one argument. The CPU strips the Unicode
// white space of a non-ASCII string and the ASCII white space of an ASCII one
// (TrimFunctionBase in velox/functions/prestosql/StringFunctions.h);
// cudf::strings::strip with its default character set strips white space
// characters by their Unicode category, which covers both. The two-argument
// form, with its own characters to strip, stays on the CPU.
class TrimFunction : public CudfFunction {
 public:
  TrimFunction(const core::TypedExprPtr& expr, cudf::strings::side_type side)
      : side_(side) {
    VELOX_CHECK_EQ(
        expr->inputs().size(), 1, "trim expects exactly 1 input column");
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    auto inputCol = asView(inputColumns[0]);
    return cudf::strings::strip(
        cudf::strings_column_view(inputCol),
        side_,
        cudf::string_scalar("", /*is_valid=*/true, stream, mr),
        stream,
        mr);
  }

 private:
  const cudf::strings::side_type side_;
};

// Patch 73: contains_trimmed_token(s, sep, v), the GPU form simplifyForCudf()
// gives contains(filter(transform(split(s, sep), x -> trim(x)), x -> x <> ''),
// v): true when v equals one of the entries of s split at the constant sep,
// each stripped of its surrounding whitespace, empty entries left out. NULL
// when s or v is NULL, as Presto's contains() over a NULL array or element.
// cuDF: split_record, strip of the list entries, lists::contains of v, and
// v <> '' so that an empty v matches no (removed) empty entry.
class ContainsTrimmedTokenFunction : public CudfFunction {
 public:
  static bool canEvaluate(const core::TypedExprPtr& expr) {
    if (expr->inputs().size() != 3 || !expr->type()->isBoolean()) {
      return false;
    }
    const auto& inputs = expr->inputs();
    return !inputs[0]->isConstantKind() && inputs[0]->type()->isVarchar() &&
        constantVarcharValue(inputs[1]).has_value() &&
        inputs[2]->type()->isVarchar();
  }

  explicit ContainsTrimmedTokenFunction(const core::TypedExprPtr& expr) {
    VELOX_CHECK(
        canEvaluate(expr),
        "contains_trimmed_token expression cannot be evaluated by "
        "ContainsTrimmedTokenFunction");
    separator_ = std::string(*constantVarcharValue(expr->inputs()[1]));
    // The value may be a constant (a literal in the query): then it is not
    // among the input columns and is searched as a scalar.
    const auto& value = expr->inputs()[2];
    if (value->isConstantKind()) {
      constantValue_ = true;
      if (const auto text = constantVarcharValue(value); text.has_value()) {
        constantText_ = std::string(*text);
      } else {
        constantIsNull_ = true;
      }
    }
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    // The constant separator (and a constant value) are not among the input
    // columns.
    VELOX_CHECK_EQ(inputColumns.size(), constantValue_ ? 1 : 2);
    const auto strings = asView(inputColumns[0]);
    auto tempMr = get_temp_mr();
    if (constantIsNull_) {
      // contains(..., NULL) is NULL on every row.
      return cudf::make_column_from_scalar(
          cudf::numeric_scalar<bool>(false, /*is_valid=*/false, stream, tempMr),
          strings.size(),
          stream,
          mr);
    }
    auto entries = cudf::strings::split_record(
        cudf::strings_column_view(strings),
        cudf::string_scalar(separator_, true, stream, tempMr),
        -1,
        stream,
        tempMr);
    cudf::lists_column_view lists(entries->view());
    auto stripped = cudf::strings::strip(
        cudf::strings_column_view(lists.child()),
        cudf::strings::side_type::BOTH,
        cudf::string_scalar("", true, stream, tempMr),
        stream,
        tempMr);
    auto strippedLists = cudf::make_lists_column(
        lists.size(),
        std::make_unique<cudf::column>(lists.offsets(), stream, tempMr),
        std::move(stripped),
        lists.null_count(),
        cudf::copy_bitmask(
            lists.parent(), stream, cudf::memory_resources{tempMr, tempMr}));
    const cudf::lists_column_view strippedView(strippedLists->view());
    if (constantValue_) {
      auto found = cudf::lists::contains(
          strippedView,
          cudf::string_scalar(constantText_, true, stream, tempMr),
          stream,
          tempMr);
      // An empty value matches no (removed) empty entry: false, NULL rows
      // staying NULL.
      return cudf::binary_operation(
          found->view(),
          cudf::numeric_scalar<bool>(!constantText_.empty(), true, stream, tempMr),
          cudf::binary_operator::LOGICAL_AND,
          cudf::data_type{cudf::type_id::BOOL8},
          stream,
          mr);
    }
    const auto values = asView(inputColumns[1]);
    auto found = cudf::lists::contains(strippedView, values, stream, tempMr);
    auto nonEmpty = cudf::binary_operation(
        values,
        cudf::string_scalar("", true, stream, tempMr),
        cudf::binary_operator::NOT_EQUAL,
        cudf::data_type{cudf::type_id::BOOL8},
        stream,
        tempMr);
    return cudf::binary_operation(
        found->view(),
        nonEmpty->view(),
        cudf::binary_operator::LOGICAL_AND,
        cudf::data_type{cudf::type_id::BOOL8},
        stream,
        mr);
  }

 private:
  std::string separator_;
  bool constantValue_{false};
  bool constantIsNull_{false};
  std::string constantText_;
};

// Patch 59: to_iso8601(DATE) -> "yyyy-MM-dd" and to_iso8601(TIMESTAMP) ->
// "yyyy-MM-ddTHH:mm:ss.SSSZ". The CPU prints a TIMESTAMP in the session time
// zone with that zone's offset, "Z" for UTC; the GPU prints UTC, which is the
// session zone of the deployments this serves (the cast from TIMESTAMP to
// VARCHAR makes the same assumption). TIMESTAMP WITH TIME ZONE stays on the
// CPU.
class ToIso8601Function : public CudfFunction {
 public:
  static bool canEvaluate(const core::TypedExprPtr& expr) {
    if (expr->inputs().size() != 1 || !expr->type()->isVarchar()) {
      return false;
    }
    const auto& input = expr->inputs()[0];
    return !input->isConstantKind() &&
        (input->type()->isDate() || input->type()->isTimestamp());
  }

  explicit ToIso8601Function(const core::TypedExprPtr& expr)
      : isDate_(expr->inputs()[0]->type()->isDate()) {
    VELOX_CHECK(
        canEvaluate(expr),
        "to_iso8601 expression cannot be evaluated by ToIso8601Function");
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    return formatTemporalAsVarchar(
        asView(inputColumns[0]),
        isDate_ ? "-%m-%d" : "-%m-%dT%H:%M:%S.%3fZ",
        "to_iso8601",
        isDate_ ? "DATE" : "TIMESTAMP",
        stream,
        mr);
  }

 private:
  const bool isDate_;
};

// Patch 69: regexp_like(VARCHAR, constant pattern) for the patterns cuDF's
// regex engine evaluates as Java's; see prestosql::translateJavaRegex(), which
// patch 98-strings moved to prestosql/StringFunctions.h so that regexp_extract
// and regexp_replace share it.
using prestosql::TranslatedRegex;
using prestosql::translateJavaRegex;

class RegexpLikeFunction : public CudfFunction {
 public:
  static bool canEvaluate(const core::TypedExprPtr& expr) {
    if (expr->inputs().size() != 2 || !expr->type()->isBoolean()) {
      return false;
    }
    const auto& value = expr->inputs()[0];
    if (value->isConstantKind() || !value->type()->isVarchar()) {
      return false;
    }
    const auto pattern = constantVarcharValue(expr->inputs()[1]);
    return pattern.has_value() &&
        translateJavaRegex(std::string_view(pattern->data(), pattern->size()))
            .has_value();
  }

  explicit RegexpLikeFunction(const core::TypedExprPtr& expr) {
    VELOX_CHECK(
        canEvaluate(expr),
        "regexp_like expression cannot be evaluated by RegexpLikeFunction");
    const auto pattern = *constantVarcharValue(expr->inputs()[1]);
    const auto translated =
        *translateJavaRegex(std::string_view(pattern.data(), pattern.size()));
    program_ = cudf::strings::regex_program::create(
        translated.pattern,
        translated.flags,
        cudf::strings::capture_groups::NON_CAPTURE);
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    return cudf::strings::contains_re(
        cudf::strings_column_view(asView(inputColumns[0])),
        *program_,
        stream,
        mr);
  }

 private:
  std::unique_ptr<cudf::strings::regex_program> program_;
};

// Patch 120: regexp_split(string, constant pattern) -> ARRAY<VARCHAR>, the
// pieces between the matches, the piece after the last match included (an
// empty one when the string ends with a match), as Re2RegexpSplit does. A
// pattern some match of which can be empty stays on the CPU (cuDF and re2
// advance differently past an empty match), as does a NULL pattern. The
// empty string gives one empty piece on both sides: Re2RegexpSplit adds the
// remainder, and cuDF's split_record_re stores one empty token for a string
// without a character. 25 telemetry queries kept their FilterProject on the
// CPU for regexp_split(trim(x), '\\s*[,;]\\s*').
class RegexpSplitFunction : public CudfFunction {
 public:
  static bool canEvaluate(const core::TypedExprPtr& expr) {
    if (expr->inputs().size() != 2 || !expr->type()->isArray()) {
      return false;
    }
    const auto& value = expr->inputs()[0];
    if (value->isConstantKind() || !value->type()->isVarchar()) {
      return false;
    }
    const auto pattern = constantVarcharValue(expr->inputs()[1]);
    if (!pattern.has_value()) {
      return false;
    }
    const auto translated =
        translateJavaRegex(std::string_view(pattern->data(), pattern->size()));
    if (!translated.has_value()) {
      return false;
    }
    const auto shape = prestosql::analyzeTranslatedRegex(translated->pattern);
    return shape.parsed && !shape.canMatchEmpty;
  }

  explicit RegexpSplitFunction(const core::TypedExprPtr& expr) {
    VELOX_CHECK(
        canEvaluate(expr),
        "regexp_split expression cannot be evaluated by RegexpSplitFunction");
    const auto pattern = *constantVarcharValue(expr->inputs()[1]);
    const auto translated =
        *translateJavaRegex(std::string_view(pattern.data(), pattern.size()));
    program_ = cudf::strings::regex_program::create(
        translated.pattern,
        translated.flags,
        cudf::strings::capture_groups::NON_CAPTURE);
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    VELOX_CHECK_EQ(
        inputColumns.size(), 1, "regexp_split takes one column input");
    return cudf::strings::split_record_re(
        cudf::strings_column_view(asView(inputColumns[0])),
        *program_,
        -1,
        stream,
        mr);
  }

 private:
  std::unique_ptr<cudf::strings::regex_program> program_;
};

} // namespace

void registerPrestoFunctions(const std::string& prefix) {
  using exec::FunctionSignatureBuilder;

  // Presto special form functions don't have a prefix.
  registerCudfFunction(
      "is_null",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<IsNullFunction>(expr);
      },
      {FunctionSignatureBuilder()
           .typeVariable("T")
           .returnType("boolean")
           .argumentType("T")
           .build()});

  // CastFunction's cast from VARCHAR and cast from TIMESTAMP to VARCHAR follow
  // Presto's rules.
  setPrestoCastEnabled(true);
  registerPrestoArrayAccessFunctions(prefix);

  // Patch 86: json_extract_scalar(json, constant path). No signature: the JSON
  // type may not be registered, and both VARCHAR and JSON inputs qualify
  // (canEvaluate checks the VARCHAR kind and translates the path).
  registerCudfFunction(
      prefix + "json_extract_scalar",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<prestosql::JsonExtractScalarFunction>(expr);
      },
      {},
      true,
      prestosql::JsonExtractScalarFunction::canEvaluate);

  // Patch 84: ARRAY[...] over column expressions and contains(array, value).
  // 8 + 4 sampled telemetry queries (12k production runs a day) kept their
  // FilterProject on the CPU for these.
  registerCudfFunction(
      prefix + "array_constructor",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<prestosql::ArrayConstructorFunction>(
            expr, pool);
      },
      {FunctionSignatureBuilder()
           .typeVariable("T")
           .returnType("array(T)")
           .argumentType("T")
           .variableArity("T")
           .build()},
      true,
      prestosql::ArrayConstructorFunction::canEvaluate);
  registerCudfFunction(
      prefix + "contains",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<prestosql::ArrayContainsFunction>(expr, pool);
      },
      {FunctionSignatureBuilder()
           .typeVariable("T")
           .returnType("boolean")
           .argumentType("array(T)")
           .argumentType("T")
           .build()},
      true, // another spec of contains next to the string one
      prestosql::ArrayContainsFunction::canEvaluate);

  // Patch 98-lambdas: coalesce(array, ARRAY[]) gives the empty array for a
  // NULL one, the form the telemetry queries give a nullable array before a
  // lambda function (any_match(coalesce(labels, CAST(ARRAY[] AS
  // ARRAY(VARCHAR))), x -> ...)); the coalesce spec above takes scalars only.
  registerCudfFunction(
      "coalesce",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<CoalesceEmptyArrayFunction>(expr);
      },
      {FunctionSignatureBuilder()
           .typeVariable("T")
           .returnType("array(T)")
           .argumentType("array(T)")
           .constantArgumentType("array(T)")
           .build()},
      true, // another spec of coalesce next to the scalar one
      CoalesceEmptyArrayFunction::canEvaluate);

  registerCudfFunction(
      prefix + "array_join",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<prestosql::ArrayJoinFunction>(expr, pool);
      },
      {FunctionSignatureBuilder()
           .returnType("varchar")
           .argumentType("array(varchar)")
           .constantArgumentType("varchar")
           .build()},
      true,
      prestosql::ArrayJoinFunction::canEvaluate);

  // Patch 98-arrays: the array and map functions of the telemetry's
  // FilterProjects: array_sort(array_distinct(array_agg)), array_except(x, y)
  // and array_intersect(x, y) with y a column or an array literal, sequence(a,
  // b[, step]), element_at(MAP literal, key). array_or_empty is the GPU form
  // simplifyForCudf() gives coalesce(x, ARRAY[]); no Presto function of that
  // name exists.
  const auto arrayToArraySignature = [] {
    return FunctionSignatureBuilder()
        .typeVariable("T")
        .returnType("array(T)")
        .argumentType("array(T)")
        .build();
  };
  registerCudfFunction(
      prefix + "array_distinct",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<prestosql::ArrayDistinctFunction>(expr);
      },
      {arrayToArraySignature()},
      true,
      prestosql::ArrayDistinctFunction::canEvaluate);
  registerCudfFunction(
      prefix + "array_sort",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<prestosql::ArraySortFunction>(expr);
      },
      {arrayToArraySignature()},
      true,
      prestosql::ArraySortFunction::canEvaluate);
  registerCudfFunction(
      prefix + "array_or_empty",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<prestosql::ArrayOrEmptyFunction>(expr);
      },
      {arrayToArraySignature()},
      true,
      prestosql::ArrayOrEmptyFunction::canEvaluate);
  const auto arraySetSignature = [] {
    return FunctionSignatureBuilder()
        .typeVariable("T")
        .returnType("array(T)")
        .argumentType("array(T)")
        .argumentType("array(T)")
        .build();
  };
  registerCudfFunction(
      prefix + "array_except",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<prestosql::ArraySetFunction>(
            expr, prestosql::ArraySetFunction::Kind::kExcept, pool);
      },
      {arraySetSignature()},
      true,
      prestosql::ArraySetFunction::canEvaluate);
  registerCudfFunction(
      prefix + "array_intersect",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<prestosql::ArraySetFunction>(
            expr, prestosql::ArraySetFunction::Kind::kIntersect, pool);
      },
      {arraySetSignature()},
      true,
      prestosql::ArraySetFunction::canEvaluate);
  // A second spec of element_at beside the array one above: a constant map
  // and a key column (canEvaluate checks the constant).
  registerCudfFunction(
      prefix + "element_at",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<prestosql::MapElementAtFunction>(expr, pool);
      },
      {FunctionSignatureBuilder()
           .typeVariable("K")
           .typeVariable("V")
           .returnType("V")
           .argumentType("map(K,V)")
           .argumentType("K")
           .build()},
      true,
      prestosql::MapElementAtFunction::canEvaluate);
  // Patch 123: the lookup simplifyForCudf() makes of a simple CASE over
  // constants, two names for one factory (the _self name takes the subject
  // as its ELSE). (T, T, R, T, R, ..., [R]) is no FunctionSignature, so
  // there is none and canEvaluate() does the typing, as cast's entry does.
  for (const char* baseName : {"lookup_case", "lookup_case_self"}) {
    registerCudfFunction(
        prefix + baseName,
        [](const std::string& name,
           const core::TypedExprPtr& expr,
           memory::MemoryPool* pool) {
          const std::string suffix = "_self";
          const bool elseIsSubject = name.size() >= suffix.size() &&
              name.compare(
                  name.size() - suffix.size(), suffix.size(), suffix) == 0;
          return std::make_shared<prestosql::LookupCaseFunction>(
              expr, pool, elseIsSubject);
        },
        /*signatures=*/{},
        /*overwrite=*/true,
        prestosql::LookupCaseFunction::canEvaluate);
  }
  registerCudfFunction(
      prefix + "sequence",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<prestosql::SequenceFunction>(expr);
      },
      {FunctionSignatureBuilder()
           .returnType("array(bigint)")
           .argumentType("bigint")
           .argumentType("bigint")
           .build(),
       FunctionSignatureBuilder()
           .returnType("array(bigint)")
           .argumentType("bigint")
           .argumentType("bigint")
           .argumentType("bigint")
           .build(),
       FunctionSignatureBuilder()
           .returnType("array(date)")
           .argumentType("date")
           .argumentType("date")
           .build(),
       FunctionSignatureBuilder()
           .returnType("array(date)")
           .argumentType("date")
           .argumentType("date")
           .argumentType("interval day to second")
           .build(),
       FunctionSignatureBuilder()
           .returnType("array(timestamp)")
           .argumentType("timestamp")
           .argumentType("timestamp")
           .argumentType("interval day to second")
           .build()},
      true,
      prestosql::SequenceFunction::canEvaluate);

  // Patch 120: the start and the length may be columns (SubstrFunction).
  {
    std::vector<exec::FunctionSignaturePtr> substrSignatures;
    for (const auto* integral : {"bigint", "integer"}) {
      substrSignatures.push_back(
          FunctionSignatureBuilder()
              .returnType("varchar")
              .argumentType("varchar")
              .argumentType(integral)
              .build());
      for (const auto* lengthType : {"bigint", "integer"}) {
        substrSignatures.push_back(
            FunctionSignatureBuilder()
                .returnType("varchar")
                .argumentType("varchar")
                .argumentType(integral)
                .argumentType(lengthType)
                .build());
      }
    }
    registerCudfFunctions(
        {prefix + "substr", prefix + "substring"},
        [](const std::string&,
           const core::TypedExprPtr& expr,
           memory::MemoryPool* pool) {
          return std::make_shared<SubstrFunction>(expr, pool);
        },
        substrSignatures,
        /*overwrite=*/true,
        SubstrFunction::canEvaluate);
  }

  registerCudfFunction(
      prefix + "plus",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<prestosql::DatePlusIntervalFunction>(
            expr, pool, /*subtract=*/false);
      },
      {FunctionSignatureBuilder()
           .returnType("date")
           .argumentType("date")
           .argumentType("interval day to second")
           .build()});

  // Patch 98-datetime: minus(DATE, INTERVAL DAY TO SECOND) -> DATE.
  registerCudfFunction(
      prefix + "minus",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<prestosql::DatePlusIntervalFunction>(
            expr, pool, /*subtract=*/true);
      },
      {FunctionSignatureBuilder()
           .returnType("date")
           .argumentType("date")
           .argumentType("interval day to second")
           .build()});

  registerCudfFunction(
      prefix + "date_add",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<prestosql::DateAddFunction>(expr, pool);
      },
      {FunctionSignatureBuilder()
           .returnType("date")
           .constantArgumentType("varchar")
           .argumentType("bigint")
           .argumentType("date")
           .build()},
      true,
      prestosql::DateAddFunction::canEvaluate);
  // Patch 98-datetime: date_add(unit, value, TIMESTAMP) -> TIMESTAMP.
  registerCudfFunction(
      prefix + "date_add",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<prestosql::DateAddFunction>(expr, pool);
      },
      {FunctionSignatureBuilder()
           .returnType("timestamp")
           .constantArgumentType("varchar")
           .argumentType("bigint")
           .argumentType("timestamp")
           .build()},
      true,
      prestosql::DateAddFunction::canEvaluate);

  registerCudfFunction(
      prefix + "date_trunc",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<DateTruncFunction>(expr, pool);
      },
      {FunctionSignatureBuilder()
           .returnType("timestamp")
           .constantArgumentType("varchar")
           .argumentType("timestamp")
           .build(),
       FunctionSignatureBuilder()
           .returnType("date")
           .constantArgumentType("varchar")
           .argumentType("date")
           .build()},
      true,
      DateTruncFunction::canEvaluate);

  registerCudfFunction(
      prefix + "from_unixtime",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<prestosql::FromUnixtimeFunction>(expr, pool);
      },
      // Patch 69: from_unixtime(x) gives TIMESTAMP; with a constant zone, or
      // constant hours and minutes, TIMESTAMP WITH TIME ZONE. No signature
      // (patch 69b): the Presto server fills this registry before it
      // registers its custom types, and FunctionSignatureBuilder::build()
      // throws for a type name it does not find (see at_timezone below), so
      // canEvaluate() checks the argument and result types instead.
      {},
      true,
      prestosql::FromUnixtimeFunction::canEvaluate);

  // Patch 121: from_iso8601_timestamp(VARCHAR) -> TIMESTAMP WITH TIME ZONE,
  // and the GPU-only twin try_from_iso8601_timestamp that rewriteTry()
  // (ExpressionEvaluator.cpp) puts under a try: it gives NULL for a string
  // the CPU rejects, as the try does there. The plain function is lenient
  // under cudf.iso8601_lenient_enabled and strict otherwise. No signature:
  // the result type may not be registered yet (see from_unixtime above).
  for (const char* name :
       {"from_iso8601_timestamp", "try_from_iso8601_timestamp"}) {
    const bool twin = std::string_view(name) == "try_from_iso8601_timestamp";
    registerCudfFunction(
        prefix + name,
        [twin](
            const std::string&,
            const core::TypedExprPtr& expr,
            memory::MemoryPool*) {
          return std::make_shared<prestosql::FromIso8601TimestampFunction>(
              expr,
              /*lenient=*/twin ||
                  CudfConfig::getInstance().iso8601LenientEnabled);
        },
        {},
        true,
        prestosql::FromIso8601TimestampFunction::canEvaluate);
  }

  registerCudfFunction(
      prefix + "to_unixtime",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<prestosql::ToUnixtimeFunction>(expr, pool);
      },
      {FunctionSignatureBuilder()
           .returnType("double")
           .argumentType("timestamp")
           .build()},
      true,
      prestosql::ToUnixtimeFunction::canEvaluate);
  // Patch 98-datetime: to_unixtime(TIMESTAMP WITH TIME ZONE). No signature
  // (the type may not be registered yet, see at_timezone below).
  registerCudfFunction(
      prefix + "to_unixtime",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<prestosql::ToUnixtimeFunction>(expr, pool);
      },
      {},
      true,
      prestosql::ToUnixtimeFunction::canEvaluate);

  // at_timezone over TIMESTAMP WITH TIME ZONE and a constant zone. The
  // signature is left out: the registry may be filled before the Presto types
  // are registered, and FunctionSignatureBuilder::build() rejects the name of
  // a type it does not find; canEvaluate() checks the argument types instead.
  registerCudfFunction(
      prefix + "at_timezone",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<prestosql::AtTimezoneFunction>(expr, pool);
      },
      {},
      true,
      prestosql::AtTimezoneFunction::canEvaluate);

  // Patch 59: the functions below were the most frequent reasons for a CPU
  // fallback of a FilterProject or a Hive remaining filter on the telemetry
  // workload (from_base alone in a third of the fallback logs).
  registerCudfFunction(
      prefix + "from_base",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<prestosql::FromBaseFunction>(
            expr, pool, /*lenient=*/false); // Patch 128
      },
      {FunctionSignatureBuilder()
           .returnType("bigint")
           .argumentType("varchar")
           .constantArgumentType("bigint")
           .build()},
      true,
      prestosql::FromBaseFunction::canEvaluate);
  // Patch 128: the GPU-only twin of from_base that rewriteTry()
  // (ExpressionEvaluator.cpp) puts under a try: NULL for a string the CPU
  // rejects and for a value past BIGINT, as the try gives on the CPU for the
  // row's error. The cuDF registry only, as try_date_parse: the lift renames
  // a call whose string is a column, and the optimizer folds only a call over
  // constants, so the name never reaches the CPU registry.
  registerCudfFunction(
      prefix + "try_from_base",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<prestosql::FromBaseFunction>(
            expr, pool, /*lenient=*/true);
      },
      {FunctionSignatureBuilder()
           .returnType("bigint")
           .argumentType("varchar")
           .constantArgumentType("bigint")
           .build()},
      true,
      prestosql::FromBaseFunction::canEvaluate);

  const auto registerTrim = [&](const std::string& name,
                                cudf::strings::side_type side) {
    registerCudfFunction(
        prefix + name,
        [side](
            const std::string&,
            const core::TypedExprPtr& expr,
            memory::MemoryPool*) {
          return std::make_shared<TrimFunction>(expr, side);
        },
        {FunctionSignatureBuilder()
             .returnType("varchar")
             .argumentType("varchar")
             .build()});
  };
  registerTrim("trim", cudf::strings::side_type::BOTH);
  registerTrim("ltrim", cudf::strings::side_type::LEFT);
  registerTrim("rtrim", cudf::strings::side_type::RIGHT);

  // Patch 73: the GPU form of the token-membership idiom (see
  // simplifyForCudf()); no Presto function of this name exists.
  registerCudfFunction(
      prefix + "contains_trimmed_token",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<ContainsTrimmedTokenFunction>(expr);
      },
      {FunctionSignatureBuilder()
           .returnType("boolean")
           .argumentType("varchar")
           .constantArgumentType("varchar")
           .argumentType("varchar")
           .build()},
      true,
      ContainsTrimmedTokenFunction::canEvaluate);

  // Patch 82: split_part(string, constant delimiter, constant index). The
  // coordinator types the literal index as BIGINT; Velox's own parser (the
  // tests) as INTEGER.
  for (const char* indexType : {"bigint", "integer"}) {
    registerCudfFunction(
        prefix + "split_part",
        [](const std::string&,
           const core::TypedExprPtr& expr,
           memory::MemoryPool*) {
          return std::make_shared<SplitPartFunction>(expr);
        },
        {FunctionSignatureBuilder()
             .returnType("varchar")
             .argumentType("varchar")
             .constantArgumentType("varchar")
             .constantArgumentType(indexType)
             .build()},
        /*overwrite=*/true, // adds a spec; the registry never drops one
        SplitPartFunction::canEvaluate);
  }

  // Patch 60: comparisons of two TIMESTAMP WITH TIME ZONE values. No
  // signature (the type may not be registered yet, see at_timezone above);
  // the numeric specs registered under these names do not match the type, so
  // this spec is the one createCudfFunction() reaches for it.
  for (const char* name :
       {"eq",
        "neq",
        "lt",
        "lte",
        "gt",
        "gte",
        "equalto",
        "notequalto",
        "lessthan",
        "lessthanorequal",
        "greaterthan",
        "greaterthanorequal"}) {
    registerCudfFunction(
        prefix + name,
        [name = std::string(name)](
            const std::string&,
            const core::TypedExprPtr& expr,
            memory::MemoryPool* pool) {
          return std::make_shared<
              prestosql::TimestampWithTimeZoneCompareFunction>(
              expr, name, pool);
        },
        {},
        /*overwrite=*/true,
        prestosql::TimestampWithTimeZoneCompareFunction::canEvaluate);
  }

  registerCudfFunction(
      prefix + "to_iso8601",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<ToIso8601Function>(expr);
      },
      {FunctionSignatureBuilder()
           .returnType("varchar")
           .argumentType("date")
           .build(),
       FunctionSignatureBuilder()
           .returnType("varchar")
           .argumentType("timestamp")
           .build()},
      true,
      ToIso8601Function::canEvaluate);

  // Patch 98-datetime (date_format: patch 69): date_format and
  // format_datetime over a TIMESTAMP with a constant format, date_parse,
  // date_diff, the interval arithmetic of TIMESTAMP and TIMESTAMP WITH TIME
  // ZONE and between over TIMESTAMP WITH TIME ZONE
  // (prestosql/DateTimeFormatFunctions.h, DateTimeArithmeticFunctions.h,
  // TimestampWithTimeZoneFunctions.h). The specs that take TIMESTAMP WITH
  // TIME ZONE carry no signature (see at_timezone above); their
  // canEvaluate() checks the types.
  using prestosql::TimestampFormatFunction;
  registerCudfFunction(
      prefix + "date_format",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<TimestampFormatFunction>(
            expr, TimestampFormatFunction::Dialect::kMysql);
      },
      {FunctionSignatureBuilder()
           .returnType("varchar")
           .argumentType("timestamp")
           .constantArgumentType("varchar")
           .build()},
      true,
      [](const core::TypedExprPtr& expr) {
        return TimestampFormatFunction::canEvaluate(
            expr, TimestampFormatFunction::Dialect::kMysql);
      });
  registerCudfFunction(
      prefix + "format_datetime",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<TimestampFormatFunction>(
            expr, TimestampFormatFunction::Dialect::kJoda);
      },
      {FunctionSignatureBuilder()
           .returnType("varchar")
           .argumentType("timestamp")
           .constantArgumentType("varchar")
           .build()},
      true,
      [](const core::TypedExprPtr& expr) {
        return TimestampFormatFunction::canEvaluate(
            expr, TimestampFormatFunction::Dialect::kJoda);
      });
  registerCudfFunction(
      prefix + "date_parse",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<prestosql::DateParseFunction>(
            expr, /*lenient=*/false);
      },
      {FunctionSignatureBuilder()
           .returnType("timestamp")
           .argumentType("varchar")
           .constantArgumentType("varchar")
           .build()},
      true,
      prestosql::DateParseFunction::canEvaluate);
  // Patch 121: the GPU-only twin of date_parse that rewriteTry()
  // (ExpressionEvaluator.cpp) puts under a try: NULL for a string the format
  // rejects, as the try gives on the CPU.
  registerCudfFunction(
      prefix + "try_date_parse",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<prestosql::DateParseFunction>(
            expr, /*lenient=*/true);
      },
      {FunctionSignatureBuilder()
           .returnType("timestamp")
           .argumentType("varchar")
           .constantArgumentType("varchar")
           .build()},
      true,
      prestosql::DateParseFunction::canEvaluate);
  registerCudfFunction(
      prefix + "date_diff",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<prestosql::DateDiffFunction>(expr, pool);
      },
      {},
      true,
      prestosql::DateDiffFunction::canEvaluate);
  registerCudfFunctions(
      {prefix + "plus", prefix + "minus"},
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<prestosql::TemporalIntervalFunction>(
            expr, pool);
      },
      {},
      true,
      prestosql::TemporalIntervalFunction::canEvaluate);
  registerCudfFunction(
      prefix + "between",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<
            prestosql::TimestampWithTimeZoneBetweenFunction>(expr);
      },
      {},
      true,
      prestosql::TimestampWithTimeZoneBetweenFunction::canEvaluate);
  registerCudfFunction(
      prefix + "regexp_like",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) { return std::make_shared<RegexpLikeFunction>(expr); },
      {FunctionSignatureBuilder()
           .returnType("boolean")
           .argumentType("varchar")
           .constantArgumentType("varchar")
           .build()},
      true,
      RegexpLikeFunction::canEvaluate);
  // Patch 120: regexp_split(string, constant pattern) -> ARRAY<VARCHAR>.
  registerCudfFunction(
      prefix + "regexp_split",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) { return std::make_shared<RegexpSplitFunction>(expr); },
      {FunctionSignatureBuilder()
           .returnType("array(varchar)")
           .argumentType("varchar")
           .constantArgumentType("varchar")
           .build()},
      true,
      RegexpSplitFunction::canEvaluate);

  // Patch 98-strings: the string functions of the telemetry fallback inventory
  // of 2026-11-08: strpos (30 queries), regexp_extract (83), regexp_replace
  // (82), the two-argument split (23) and to_hex(to_big_endian_64(x)) (16),
  // which simplifyForCudf() rewrites to to_hex_big_endian_64(x), a function
  // of the GPU's own (no Presto function of this name exists). The constant
  // pattern of the regexp functions goes through the Java-to-cuDF translation
  // of regexp_like; what the GPU would evaluate differently stays on the CPU
  // (prestosql/StringFunctions.h). The substring of strpos may be a column.
  registerCudfFunction(
      prefix + "strpos",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<prestosql::StrposFunction>(expr);
      },
      {FunctionSignatureBuilder()
           .returnType("bigint")
           .argumentType("varchar")
           .argumentType("varchar")
           .build()},
      true,
      prestosql::StrposFunction::canEvaluate);

  // The coordinator types the literal group as BIGINT; Velox's own parser
  // (the tests) as INTEGER.
  registerCudfFunction(
      prefix + "regexp_extract",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<prestosql::RegexpExtractFunction>(expr);
      },
      {FunctionSignatureBuilder()
           .returnType("varchar")
           .argumentType("varchar")
           .constantArgumentType("varchar")
           .build(),
       FunctionSignatureBuilder()
           .returnType("varchar")
           .argumentType("varchar")
           .constantArgumentType("varchar")
           .constantArgumentType("bigint")
           .build(),
       FunctionSignatureBuilder()
           .returnType("varchar")
           .argumentType("varchar")
           .constantArgumentType("varchar")
           .constantArgumentType("integer")
           .build()},
      true,
      prestosql::RegexpExtractFunction::canEvaluate);

  // Patch 131: regexp_extract_all(string, constant pattern[, constant group])
  // -> ARRAY(VARCHAR) through cudf::strings::findall
  // (prestosql/StringFunctions.h): the telemetry's
  // CARDINALITY(REGEXP_EXTRACT_ALL(x, '(athnet)', 1)) > 0 and
  // CONTAINS(REGEXP_EXTRACT_ALL(UPPER(COALESCE(x, '')), '(safety)'), c). The
  // group is typed BIGINT by the coordinator and INTEGER by Velox's parser,
  // as for regexp_extract above.
  registerCudfFunction(
      prefix + "regexp_extract_all",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<prestosql::RegexpExtractAllFunction>(expr);
      },
      {FunctionSignatureBuilder()
           .returnType("array(varchar)")
           .argumentType("varchar")
           .constantArgumentType("varchar")
           .build(),
       FunctionSignatureBuilder()
           .returnType("array(varchar)")
           .argumentType("varchar")
           .constantArgumentType("varchar")
           .constantArgumentType("bigint")
           .build(),
       FunctionSignatureBuilder()
           .returnType("array(varchar)")
           .argumentType("varchar")
           .constantArgumentType("varchar")
           .constantArgumentType("integer")
           .build()},
      true,
      prestosql::RegexpExtractAllFunction::canEvaluate);

  registerCudfFunction(
      prefix + "regexp_replace",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<prestosql::RegexpReplaceFunction>(expr);
      },
      {FunctionSignatureBuilder()
           .returnType("varchar")
           .argumentType("varchar")
           .constantArgumentType("varchar")
           .build(),
       FunctionSignatureBuilder()
           .returnType("varchar")
           .argumentType("varchar")
           .constantArgumentType("varchar")
           .constantArgumentType("varchar")
           .build()},
      true,
      prestosql::RegexpReplaceFunction::canEvaluate);

  registerCudfFunction(
      prefix + "to_hex_big_endian_64",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<prestosql::ToHexBigEndian64Function>(expr);
      },
      {FunctionSignatureBuilder()
           .returnType("varchar")
           .argumentType("bigint")
           .build()},
      true,
      prestosql::ToHexBigEndian64Function::canEvaluate);

  // Patch 130: to_utf8, md5, sha256, to_hex and crc32 over Presto's types
  // (prestosql/HashFunctions.h); the digest chains of the telemetry queries,
  // to_hex(sha256|md5(to_utf8(x))) and crc32(to_utf8(x)). Each signature is
  // Presto's: the binder has no VARCHAR / VARBINARY coercion, so a digest never
  // reaches a character-aware string evaluator and vice versa.
  registerCudfFunction(
      prefix + "to_utf8",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<prestosql::ToUtf8Function>(expr);
      },
      {FunctionSignatureBuilder()
           .returnType("varbinary")
           .argumentType("varchar")
           .build()},
      true,
      prestosql::ToUtf8Function::canEvaluate);
  registerCudfFunction(
      prefix + "md5",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<prestosql::DigestFunction>(
            expr, prestosql::DigestKind::kMd5);
      },
      {FunctionSignatureBuilder()
           .returnType("varbinary")
           .argumentType("varbinary")
           .build()},
      true,
      prestosql::DigestFunction::canEvaluate);
  registerCudfFunction(
      prefix + "sha256",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<prestosql::DigestFunction>(
            expr, prestosql::DigestKind::kSha256);
      },
      {FunctionSignatureBuilder()
           .returnType("varbinary")
           .argumentType("varbinary")
           .build()},
      true,
      prestosql::DigestFunction::canEvaluate);
  registerCudfFunction(
      prefix + "to_hex",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<prestosql::ToHexFunction>(expr);
      },
      {FunctionSignatureBuilder()
           .returnType("varchar")
           .argumentType("varbinary")
           .build()},
      true,
      prestosql::ToHexFunction::canEvaluate);
  registerCudfFunction(
      prefix + "crc32",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<prestosql::Crc32Function>(expr);
      },
      {FunctionSignatureBuilder()
           .returnType("bigint")
           .argumentType("varbinary")
           .build()},
      true,
      prestosql::Crc32Function::canEvaluate);

  // The two-argument split beside the limited form registerBuiltinFunctions()
  // registers (another spec of split; the registry never drops one).
  registerCudfFunction(
      prefix + "split",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<prestosql::SplitToArrayFunction>(expr);
      },
      {FunctionSignatureBuilder()
           .returnType("array(varchar)")
           .argumentType("varchar")
           .constantArgumentType("varchar")
           .build()},
      true,
      prestosql::SplitToArrayFunction::canEvaluate);
}

} // namespace facebook::velox::cudf_velox
