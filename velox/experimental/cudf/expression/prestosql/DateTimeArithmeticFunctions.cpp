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
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/AstUtils.h"
#include "velox/experimental/cudf/expression/prestosql/AotFunctionKernels.h"
#include "velox/experimental/cudf/expression/prestosql/DateTimeArithmeticFunctions.h"

#include "velox/common/base/Exceptions.h"
#include "velox/functions/lib/TimeUtils.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
#include "velox/type/Time.h"
#include "velox/type/Timestamp.h"
#include "velox/vector/SimpleVector.h"

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/unary.hpp>

#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace facebook::velox::cudf_velox::prestosql {
namespace {

using functions::DateTimeUnit;

constexpr cudf::data_type kInt64{cudf::type_id::INT64};
constexpr cudf::data_type kBool{cudf::type_id::BOOL8};
constexpr cudf::data_type kMillisecondsType{
    cudf::type_id::TIMESTAMP_MILLISECONDS};

// The function name of a call without the function prefix; "" for any other
// expression.
std::string callBaseName(const core::TypedExprPtr& expr) {
  if (expr == nullptr || !expr->isCallKind()) {
    return "";
  }
  const auto& name = expr->asUnchecked<core::CallTypedExpr>()->name();
  const auto& prefix = CudfConfig::getInstance().functionNamePrefix;
  return (!prefix.empty() && name.rfind(prefix, 0) == 0)
      ? name.substr(prefix.size())
      : name;
}

// The value of a non-null constant of kind Kind, from its value vector or
// its Variant; nullopt for a NULL constant.
template <TypeKind Kind>
std::optional<typename TypeTraits<Kind>::NativeType> constantValue(
    const core::TypedExprPtr& expr) {
  using T = typename TypeTraits<Kind>::NativeType;
  const auto* constant = expr->asUnchecked<core::ConstantTypedExpr>();
  if (constant->hasValueVector()) {
    const auto& vector = constant->valueVector();
    if (vector->isNullAt(0)) {
      return std::nullopt;
    }
    return vector->as<SimpleVector<T>>()->valueAt(0);
  }
  if (constant->value().isNull()) {
    return std::nullopt;
  }
  return constant->value().template value<Kind>();
}

// The milliseconds of a constant TIMESTAMP (floored, as Timestamp::toMillis()
// floors), TIMESTAMP WITH TIME ZONE (its UTC instant) or INTERVAL DAY TO
// SECOND; nullopt for a NULL constant.
std::optional<int64_t> constantMillisOf(const core::TypedExprPtr& expr) {
  if (isTimestampWithTimeZoneType(expr->type())) {
    const auto packed = constantValue<TypeKind::BIGINT>(expr);
    if (!packed.has_value()) {
      return std::nullopt;
    }
    return unpackMillisUtc(*packed);
  }
  if (expr->type()->isTimestamp()) {
    const auto timestamp = constantValue<TypeKind::TIMESTAMP>(expr);
    if (!timestamp.has_value()) {
      return std::nullopt;
    }
    return timestamp->toMillis();
  }
  return constantValue<TypeKind::BIGINT>(expr);
}

// An INT64 column, owned when it had to be made, with its view.
struct Int64Column {
  std::unique_ptr<cudf::column> owned;
  cudf::column_view view;
};

// Gives an owned fixed-width column another type of the same width.
std::unique_ptr<cudf::column> retype(
    std::unique_ptr<cudf::column> column,
    cudf::data_type type) {
  const auto numRows = column->size();
  const auto nullCount = column->null_count();
  auto contents = column->release();
  return std::make_unique<cudf::column>(
      type,
      numRows,
      std::move(*contents.data),
      std::move(*contents.null_mask),
      nullCount);
}

// The milliseconds since the epoch of a TIMESTAMP column of any unit, floored
// toward minus infinity as Timestamp::toMillis() floors (cudf::cast floors a
// timestamp to a coarser unit).
Int64Column millisOf(
    cudf::column_view timestamps,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  if (timestamps.type() == kMillisecondsType) {
    return {nullptr, cudf::bit_cast(timestamps, kInt64)};
  }
  auto millis =
      retype(cudf::cast(timestamps, kMillisecondsType, stream, mr), kInt64);
  const auto view = millis->view();
  return {std::move(millis), view};
}

// The days since the epoch of a DATE column as INT64.
Int64Column daysOf(
    cudf::column_view dates,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  VELOX_CHECK(
      dates.type().id() == cudf::type_id::TIMESTAMP_DAYS,
      "date_diff expects a DATE column as TIMESTAMP_DAYS");
  auto days = cudf::cast(
      cudf::bit_cast(dates, cudf::data_type{cudf::type_id::INT32}),
      kInt64,
      stream,
      mr);
  const auto view = days->view();
  return {std::move(days), view};
}

// The UTC milliseconds of a packed TIMESTAMP WITH TIME ZONE column.
Int64Column unpackedMillisOf(
    cudf::column_view packed,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  VELOX_CHECK(
      packed.type() == kInt64,
      "TIMESTAMP WITH TIME ZONE expects the packed INT64 column");
  auto millis = aot::unpackMillisUtc(packed, stream, mr);
  const auto view = millis->view();
  return {std::move(millis), view};
}

// A column of 'type' with every row NULL.
std::unique_ptr<cudf::column> allNullColumn(
    cudf::data_type type,
    cudf::size_type numRows,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto nullScalar =
      cudf::make_default_constructed_scalar(type, stream, get_temp_mr());
  return cudf::make_column_from_scalar(*nullScalar, numRows, stream, mr);
}

} // namespace

bool DateDiffFunction::canEvaluate(const core::TypedExprPtr& expr) {
  const auto& inputs = expr->inputs();
  if (inputs.size() != 3 || !expr->type()->isBigint()) {
    return false;
  }
  const auto unitString = constantVarcharValue(inputs[0]);
  if (!unitString.has_value()) {
    return false;
  }
  const auto unit = functions::fromDateTimeUnitString(*unitString, false);
  if (!unit.has_value() || *unit > DateTimeUnit::kWeek) {
    return false;
  }
  const auto& from = inputs[1];
  const auto& to = inputs[2];
  if (from->isConstantKind() && to->isConstantKind()) {
    return false;
  }
  const auto& fromType = from->type();
  const auto& toType = to->type();
  if (fromType->isDate() && toType->isDate()) {
    return *unit >= DateTimeUnit::kDay;
  }
  if (fromType->isTimestamp() && toType->isTimestamp()) {
    return true;
  }
  if (isTimestampWithTimeZoneType(fromType) &&
      isTimestampWithTimeZoneType(toType)) {
    return functions::isTimeUnit(*unit);
  }
  return false;
}

DateDiffFunction::DateDiffFunction(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* /*pool*/) {
  VELOX_CHECK(
      canEvaluate(expr),
      "date_diff expression cannot be evaluated by "
      "prestosql::DateDiffFunction");
  const auto& inputs = expr->inputs();
  const auto unit = *functions::fromDateTimeUnitString(
      *constantVarcharValue(inputs[0]), false);
  const auto& fromType = inputs[1]->type();
  if (fromType->isDate()) {
    operand_ = Operand::kDate;
    divisor_ = unit == DateTimeUnit::kWeek ? functions::kDaysInWeek : 1;
  } else {
    operand_ = fromType->isTimestamp() ? Operand::kTimestamp
                                       : Operand::kTimestampWithTimeZone;
    switch (unit) {
      case DateTimeUnit::kMillisecond:
        divisor_ = 1;
        break;
      case DateTimeUnit::kSecond:
        divisor_ = kMillisInSecond;
        break;
      case DateTimeUnit::kMinute:
        divisor_ = kMillisInMinute;
        break;
      case DateTimeUnit::kHour:
        divisor_ = kMillisInHour;
        break;
      case DateTimeUnit::kDay:
        divisor_ = kMillisInDay;
        break;
      case DateTimeUnit::kWeek:
        divisor_ = functions::kDaysInWeek * kMillisInDay;
        break;
      default:
        VELOX_UNREACHABLE();
    }
  }
  for (size_t i = 1; i <= 2; ++i) {
    const auto& input = inputs[i];
    if (!input->isConstantKind()) {
      continue;
    }
    hasConstant_ = true;
    constantIsFrom_ = i == 1;
    std::optional<int64_t> value;
    if (operand_ == Operand::kDate) {
      const auto days = constantValue<TypeKind::INTEGER>(input);
      if (days.has_value()) {
        value = *days;
      }
    } else {
      value = constantMillisOf(input);
    }
    constantIsNull_ = !value.has_value();
    constantValue_ = value.value_or(0);
  }
}

ColumnOrView DateDiffFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  auto tempMr = get_temp_mr();
  const auto operandOf = [&](cudf::column_view column) -> Int64Column {
    switch (operand_) {
      case Operand::kDate:
        return daysOf(column, stream, tempMr);
      case Operand::kTimestamp:
        return millisOf(column, stream, tempMr);
      default:
        return unpackedMillisOf(column, stream, tempMr);
    }
  };
  // The difference feeds the division when there is one.
  rmm::device_async_resource_ref differenceMr = mr;
  if (divisor_ != 1) {
    differenceMr = tempMr;
  }
  std::unique_ptr<cudf::column> difference;
  if (!hasConstant_) {
    VELOX_CHECK_EQ(inputColumns.size(), 2, "date_diff takes two columns");
    const auto from = operandOf(asView(inputColumns[0]));
    const auto to = operandOf(asView(inputColumns[1]));
    difference = cudf::binary_operation(
        to.view,
        from.view,
        cudf::binary_operator::SUB,
        kInt64,
        stream,
        differenceMr);
  } else {
    VELOX_CHECK_EQ(
        inputColumns.size(),
        1,
        "date_diff with a constant operand takes one column");
    const auto columnView = asView(inputColumns[0]);
    if (constantIsNull_) {
      return allNullColumn(kInt64, columnView.size(), stream, mr);
    }
    const auto column = operandOf(columnView);
    cudf::numeric_scalar<int64_t> constant(
        constantValue_, /*is_valid=*/true, stream, tempMr);
    difference = constantIsFrom_
        ? cudf::binary_operation(
              column.view,
              constant,
              cudf::binary_operator::SUB,
              kInt64,
              stream,
              differenceMr)
        : cudf::binary_operation(
              constant,
              column.view,
              cudf::binary_operator::SUB,
              kInt64,
              stream,
              differenceMr);
  }
  if (divisor_ == 1) {
    return difference;
  }
  // Integer division rounds toward zero, as the CPU's sign * (|to - from| /
  // unit) does.
  cudf::numeric_scalar<int64_t> divisor(
      divisor_, /*is_valid=*/true, stream, tempMr);
  return cudf::binary_operation(
      difference->view(),
      divisor,
      cudf::binary_operator::DIV,
      kInt64,
      stream,
      mr);
}

bool TemporalIntervalFunction::canEvaluate(const core::TypedExprPtr& expr) {
  const auto name = callBaseName(expr);
  if ((name != "plus" && name != "minus") || expr->inputs().size() != 2) {
    return false;
  }
  const auto& left = expr->inputs()[0];
  const auto& right = expr->inputs()[1];
  if (left->isConstantKind() && right->isConstantKind()) {
    return false;
  }
  const auto& leftType = left->type();
  const auto& rightType = right->type();
  const auto& resultType = expr->type();
  const bool subtract = name == "minus";
  if (rightType->isIntervalDayTime()) {
    if (leftType->isTimestamp()) {
      return resultType->isTimestamp();
    }
    // The zone key of the result is the zoned operand's: a column.
    if (isTimestampWithTimeZoneType(leftType) && !left->isConstantKind()) {
      return isTimestampWithTimeZoneType(resultType);
    }
    return false;
  }
  if (!subtract && leftType->isIntervalDayTime()) {
    if (rightType->isTimestamp()) {
      return resultType->isTimestamp();
    }
    if (isTimestampWithTimeZoneType(rightType) && !right->isConstantKind()) {
      return isTimestampWithTimeZoneType(resultType);
    }
    return false;
  }
  if (subtract && resultType->isIntervalDayTime()) {
    return (leftType->isTimestamp() && rightType->isTimestamp()) ||
        (isTimestampWithTimeZoneType(leftType) &&
         isTimestampWithTimeZoneType(rightType));
  }
  return false;
}

TemporalIntervalFunction::TemporalIntervalFunction(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* /*pool*/)
    : timestampType_(veloxToCudfDataType(TIMESTAMP())) {
  VELOX_CHECK(
      canEvaluate(expr),
      "plus/minus expression cannot be evaluated by "
      "prestosql::TemporalIntervalFunction");
  subtract_ = callBaseName(expr) == "minus";
  const auto& left = expr->inputs()[0];
  const auto& right = expr->inputs()[1];
  if (right->type()->isIntervalDayTime()) {
    form_ = isTimestampWithTimeZoneType(left->type())
        ? Form::kZonedPlusInterval
        : Form::kTimestampPlusInterval;
  } else if (left->type()->isIntervalDayTime()) {
    intervalFirst_ = true;
    form_ = isTimestampWithTimeZoneType(right->type())
        ? Form::kZonedPlusInterval
        : Form::kTimestampPlusInterval;
  } else {
    form_ = isTimestampWithTimeZoneType(left->type())
        ? Form::kZonedMinusZoned
        : Form::kTimestampMinusTimestamp;
  }
  for (size_t i = 0; i < 2; ++i) {
    const auto& input = expr->inputs()[i];
    if (!input->isConstantKind()) {
      continue;
    }
    hasConstant_ = true;
    constantIsLeft_ = i == 0;
    const auto value = constantMillisOf(input);
    constantIsNull_ = !value.has_value();
    constantMillis_ = value.value_or(0);
  }
}

std::unique_ptr<cudf::column> TemporalIntervalFunction::shiftedMillis(
    const cudf::column_view& millis,
    const std::optional<cudf::column_view>& interval,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  const auto op =
      subtract_ ? cudf::binary_operator::SUB : cudf::binary_operator::ADD;
  if (interval.has_value()) {
    return cudf::binary_operation(millis, *interval, op, kInt64, stream, mr);
  }
  cudf::numeric_scalar<int64_t> constant(
      constantMillis_, /*is_valid=*/true, stream, get_temp_mr());
  return cudf::binary_operation(millis, constant, op, kInt64, stream, mr);
}

ColumnOrView TemporalIntervalFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  auto tempMr = get_temp_mr();
  // The constant operand is not among the inputs.
  VELOX_CHECK_EQ(
      inputColumns.size(),
      hasConstant_ ? 1 : 2,
      "plus/minus received an unexpected number of columns");
  const auto numRows = asView(inputColumns[0]).size();
  if (constantIsNull_) {
    return allNullColumn(
        form_ == Form::kTimestampPlusInterval ? timestampType_ : kInt64,
        numRows,
        stream,
        mr);
  }

  if (form_ == Form::kTimestampMinusTimestamp ||
      form_ == Form::kZonedMinusZoned) {
    const bool zoned = form_ == Form::kZonedMinusZoned;
    const auto operandOf = [&](cudf::column_view column) {
      return zoned ? unpackedMillisOf(column, stream, tempMr)
                   : millisOf(column, stream, tempMr);
    };
    if (!hasConstant_) {
      const auto left = operandOf(asView(inputColumns[0]));
      const auto right = operandOf(asView(inputColumns[1]));
      return cudf::binary_operation(
          left.view, right.view, cudf::binary_operator::SUB, kInt64, stream, mr);
    }
    const auto column = operandOf(asView(inputColumns[0]));
    cudf::numeric_scalar<int64_t> constant(
        constantMillis_, /*is_valid=*/true, stream, tempMr);
    if (constantIsLeft_) {
      return cudf::binary_operation(
          constant, column.view, cudf::binary_operator::SUB, kInt64, stream, mr);
    }
    return cudf::binary_operation(
        column.view, constant, cudf::binary_operator::SUB, kInt64, stream, mr);
  }

  // The value and the interval, each a column or the constant.
  const size_t valueIndex = intervalFirst_ ? 1 : 0;
  std::optional<cudf::column_view> valueColumn;
  std::optional<cudf::column_view> intervalColumn;
  size_t slot = 0;
  for (size_t i = 0; i < 2; ++i) {
    if (hasConstant_ && constantIsLeft_ == (i == 0)) {
      continue;
    }
    const auto view = asView(inputColumns[slot++]);
    if (i == valueIndex) {
      valueColumn = view;
    } else {
      intervalColumn = view;
    }
  }

  if (form_ == Form::kTimestampPlusInterval) {
    // Timestamp::fromMillisNoError(a.toMillis() + b): the milliseconds of
    // the timestamp, shifted.
    std::unique_ptr<cudf::column> shifted;
    rmm::device_async_resource_ref resultMr = mr;
    if (timestampType_ != kMillisecondsType) {
      resultMr = tempMr;
    }
    if (valueColumn.has_value()) {
      const auto millis = millisOf(*valueColumn, stream, tempMr);
      shifted = shiftedMillis(millis.view, intervalColumn, stream, resultMr);
    } else {
      // A constant timestamp with a column interval.
      cudf::numeric_scalar<int64_t> constant(
          constantMillis_, /*is_valid=*/true, stream, tempMr);
      shifted = cudf::binary_operation(
          constant,
          *intervalColumn,
          subtract_ ? cudf::binary_operator::SUB : cudf::binary_operator::ADD,
          kInt64,
          stream,
          resultMr);
    }
    auto timestamps = retype(std::move(shifted), kMillisecondsType);
    if (timestampType_ == kMillisecondsType) {
      return timestamps;
    }
    return cudf::cast(timestamps->view(), timestampType_, stream, mr);
  }

  // TIMESTAMP WITH TIME ZONE: the instant shifted, the zone key kept.
  VELOX_CHECK(
      valueColumn.has_value(),
      "plus/minus over TIMESTAMP WITH TIME ZONE takes a column value");
  const auto millis = unpackedMillisOf(*valueColumn, stream, tempMr);
  auto shifted = shiftedMillis(millis.view, intervalColumn, stream, tempMr);
  // pack() raises for a millisecond outside the packed range.
  cudf::numeric_scalar<int64_t> minMillis(
      kMinMillisUtc, /*is_valid=*/true, stream, tempMr);
  cudf::numeric_scalar<int64_t> maxMillis(
      kMaxMillisUtc, /*is_valid=*/true, stream, tempMr);
  auto atLeast = cudf::binary_operation(
      shifted->view(),
      minMillis,
      cudf::binary_operator::GREATER_EQUAL,
      kBool,
      stream,
      tempMr);
  auto atMost = cudf::binary_operation(
      shifted->view(),
      maxMillis,
      cudf::binary_operator::LESS_EQUAL,
      kBool,
      stream,
      tempMr);
  auto inRange = cudf::binary_operation(
      atLeast->view(),
      atMost->view(),
      cudf::binary_operator::LOGICAL_AND,
      kBool,
      stream,
      tempMr);
  checkAllTrue(
      inRange->view(),
      "TimestampWithTimeZone overflow: a shifted instant past the range of "
      "TIMESTAMP WITH TIME ZONE",
      stream,
      tempMr);
  cudf::numeric_scalar<int64_t> shift(
      kMillisShift, /*is_valid=*/true, stream, tempMr);
  cudf::numeric_scalar<int64_t> mask(
      kTimezoneMask, /*is_valid=*/true, stream, tempMr);
  auto packedMillis = cudf::binary_operation(
      shifted->view(),
      shift,
      cudf::binary_operator::SHIFT_LEFT,
      kInt64,
      stream,
      tempMr);
  auto key = cudf::binary_operation(
      *valueColumn, mask, cudf::binary_operator::BITWISE_AND, kInt64, stream, tempMr);
  return cudf::binary_operation(
      packedMillis->view(),
      key->view(),
      cudf::binary_operator::BITWISE_OR,
      kInt64,
      stream,
      mr);
}

} // namespace facebook::velox::cudf_velox::prestosql
