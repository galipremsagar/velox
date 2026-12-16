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
#include "velox/experimental/cudf/expression/prestosql/DateAddFunction.h"

#include "velox/functions/prestosql/DateTimeFunctions.h"
#include "velox/vector/ConstantVector.h"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/datetime.hpp>
#include <cudf/unary.hpp>

#include <limits>
#include <optional>

namespace facebook::velox::cudf_velox::prestosql {

using functions::DateTimeUnit;

namespace {

// Day and week units add a duration_D to the date directly. Month, quarter,
// and year units must go through add_calendrical_months because calendar
// months are not a fixed number of days.
bool isDayBasedUnit(DateTimeUnit unit) {
  return unit == DateTimeUnit::kDay || unit == DateTimeUnit::kWeek;
}

bool isCalendarUnit(DateTimeUnit unit) {
  return unit == DateTimeUnit::kMonth || unit == DateTimeUnit::kQuarter ||
      unit == DateTimeUnit::kYear;
}

// Patch 98-datetime: the ticks of a cuDF timestamp type in one fixed unit;
// 1 for a calendar unit, which add_calendrical_months handles.
int64_t ticksPerUnitOf(cudf::data_type timestampType, DateTimeUnit unit) {
  int64_t ticksPerSecond{1};
  switch (timestampType.id()) {
    case cudf::type_id::TIMESTAMP_SECONDS:
      ticksPerSecond = 1;
      break;
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
      ticksPerSecond = 1'000;
      break;
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
      ticksPerSecond = 1'000'000;
      break;
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
      ticksPerSecond = 1'000'000'000;
      break;
    default:
      VELOX_FAIL(
          "Unsupported cuDF timestamp type for date_add: {}",
          static_cast<int32_t>(timestampType.id()));
  }
  switch (unit) {
    case DateTimeUnit::kMillisecond:
      return ticksPerSecond / 1'000;
    case DateTimeUnit::kSecond:
      return ticksPerSecond;
    case DateTimeUnit::kMinute:
      return ticksPerSecond * 60;
    case DateTimeUnit::kHour:
      return ticksPerSecond * 3'600;
    case DateTimeUnit::kDay:
      return ticksPerSecond * 86'400;
    case DateTimeUnit::kWeek:
      return ticksPerSecond * 604'800;
    default:
      return 1;
  }
}

// Multiplier from the user-supplied value to the underlying duration_D or
// month count. Sub-day units are rejected upstream by getDateUnit so they
// are unreachable here.
int32_t unitScale(DateTimeUnit unit) {
  switch (unit) {
    case DateTimeUnit::kDay:
    case DateTimeUnit::kMonth:
      return 1;
    case DateTimeUnit::kWeek:
      return 7;
    case DateTimeUnit::kQuarter:
      return 3;
    case DateTimeUnit::kYear:
      return 12;
    default:
      VELOX_UNREACHABLE();
  }
}

// Matches the CPU date_add policy: validate the raw value before unit scaling.
void checkDateAddValueInInt32Range(int64_t value) {
  VELOX_USER_CHECK(
      value == static_cast<int32_t>(value), "date_add value is out of range");
}

int32_t checkedScaleValue(int64_t value, int32_t scale) {
  checkDateAddValueInInt32Range(value);
  return static_cast<int32_t>(value * scale);
}

// Throws if a non-null value outside int32_t corresponds to a non-null date.
// Unit scaling happens after the cast to match the CPU date_add policy.
void checkValueRange(
    cudf::column_view valueCol,
    cudf::column_view dateCol,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  constexpr auto kMin = std::numeric_limits<int32_t>::min();
  constexpr auto kMax = std::numeric_limits<int32_t>::max();
  const auto boolType = cudf::data_type(cudf::type_id::BOOL8);

  cudf::numeric_scalar<int64_t> minScalar(kMin, true, stream, mr);
  auto geMin = cudf::binary_operation(
      valueCol,
      minScalar,
      cudf::binary_operator::GREATER_EQUAL,
      boolType,
      stream,
      mr);

  cudf::numeric_scalar<int64_t> maxScalar(kMax, true, stream, mr);
  auto leMax = cudf::binary_operation(
      valueCol,
      maxScalar,
      cudf::binary_operator::LESS_EQUAL,
      boolType,
      stream,
      mr);

  auto inRange = cudf::binary_operation(
      geMin->view(),
      leMax->view(),
      cudf::binary_operator::LOGICAL_AND,
      boolType,
      stream,
      mr);
  auto dateIsNull = cudf::is_null(dateCol, stream, mr);
  auto validOrDateNull = cudf::binary_operation(
      inRange->view(),
      dateIsNull->view(),
      cudf::binary_operator::BITWISE_OR,
      boolType,
      stream,
      mr);
  checkAllTrue(
      validOrDateNull->view(), "date_add value is out of range", stream, mr);
}

// Casts an int64 column to int32 after validating the raw values, then applies
// unit scaling in int32 to match the CPU date_add implementation.
std::unique_ptr<cudf::column> scaleToInt32(
    cudf::column_view valueCol,
    cudf::column_view dateCol,
    int32_t scale,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  checkValueRange(valueCol, dateCol, stream, mr);

  auto int32Type = cudf::data_type(cudf::type_id::INT32);
  auto int32Value = cudf::cast(valueCol, int32Type, stream, mr);
  if (scale == 1) {
    return int32Value;
  }

  cudf::numeric_scalar<int32_t> scaleScalar(scale, true, stream, mr);
  return cudf::binary_operation(
      int32Value->view(),
      scaleScalar,
      cudf::binary_operator::MUL,
      int32Type,
      stream,
      mr);
}

} // namespace

bool DateAddFunction::canEvaluate(const core::TypedExprPtr& expr) {
  if (expr->inputs().size() != 3) {
    return false;
  }
  const auto& targetType = expr->inputs()[2]->type();
  const bool isDate = expr->type()->isDate() && targetType->isDate();
  const bool isTimestamp =
      expr->type()->isTimestamp() && targetType->isTimestamp();
  if (!isDate && !isTimestamp) {
    return false;
  }

  const bool valueIsConstant = expr->inputs()[1]->isConstantKind();
  const bool dateIsConstant = expr->inputs()[2]->isConstantKind();
  if (valueIsConstant && dateIsConstant) {
    return false;
  }

  auto unitString = constantVarcharValue(expr->inputs()[0]);
  if (!unitString.has_value()) {
    return false;
  }

  if (isDate) {
    return functions::getDateUnit(*unitString, false).has_value();
  }
  // Patch 98-datetime: a TIMESTAMP takes every unit; a millisecond is no
  // tick of the seconds unit.
  const auto unit = functions::fromDateTimeUnitString(*unitString, false);
  if (!unit.has_value()) {
    return false;
  }
  return *unit != DateTimeUnit::kMillisecond ||
      CudfConfig::getInstance().timestampUnit !=
      cudf::type_id::TIMESTAMP_SECONDS;
}

DateAddFunction::DateAddFunction(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* pool) {
  VELOX_CHECK(
      canEvaluate(expr),
      "date_add expression cannot be evaluated by prestosql::DateAddFunction");

  auto unitString = constantVarcharValue(expr->inputs()[0]);
  isTimestamp_ = expr->type()->isTimestamp();
  if (isTimestamp_) {
    unit_ = *functions::fromDateTimeUnitString(*unitString, true);
    timestampType_ = veloxToCudfDataType(TIMESTAMP());
    ticksPerUnit_ = ticksPerUnitOf(timestampType_, unit_);
  } else {
    unit_ = *functions::getDateUnit(*unitString, true);
  }

  valueIsLiteral_ = expr->inputs()[1]->isConstantKind();
  dateIsLiteral_ = expr->inputs()[2]->isConstantKind();

  if (valueIsLiteral_) {
    const auto* valueExpr =
        expr->inputs()[1]->asUnchecked<core::ConstantTypedExpr>();
    const auto valueVector = valueExpr->hasValueVector()
        ? valueExpr->valueVector()
        : valueExpr->toConstantVector(pool);
    literalValueIsValid_ = !valueVector->isNullAt(0);
    if (literalValueIsValid_) {
      literalValue_ = valueVector->as<ConstantVector<int64_t>>()->value();
    }
  }
  if (dateIsLiteral_) {
    literalDate_ = makeScalarFromConstantExpr(expr->inputs()[2], pool);
  }
}

ColumnOrView DateAddFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  // Walk the non-literal inputs in argument order. Constants were captured at
  // construction time and never appear in inputColumns, so the first slot
  // holds value (if value is a column), and the next slot holds date (if
  // date is a column).
  size_t idx = 0;

  std::optional<cudf::column_view> valueCol;
  if (!valueIsLiteral_) {
    valueCol = asView(inputColumns[idx++]);
  }

  std::unique_ptr<cudf::column> literalDateColumn;
  cudf::column_view dateCol;
  if (!dateIsLiteral_) {
    dateCol = asView(inputColumns[idx++]);
  } else {
    // Expand the literal date scalar to a column matching the value column's
    // size. literalDateColumn is kept alive for the duration of this call so
    // the view stays valid.
    VELOX_CHECK_NOT_NULL(literalDate_);
    VELOX_CHECK(
        valueCol.has_value(),
        "date_add with only literal inputs is not supported");
    literalDateColumn = cudf::make_column_from_scalar(
        *literalDate_, valueCol->size(), stream, mr);
    dateCol = literalDateColumn->view();
  }

  if (isTimestamp_) {
    return isCalendarUnit(unit_)
        ? evalMonthBased(dateCol, valueCol, stream, mr)
        : evalFixedUnit(dateCol, valueCol, stream, mr);
  }
  return isDayBasedUnit(unit_) ? evalDayBased(dateCol, valueCol, stream, mr)
                               : evalMonthBased(dateCol, valueCol, stream, mr);
}

ColumnOrView DateAddFunction::evalFixedUnit(
    cudf::column_view timestampCol,
    std::optional<cudf::column_view> valueCol,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  auto tempMr = get_temp_mr();
  const auto int64Type = cudf::data_type(cudf::type_id::INT64);
  // A column a reader produced at another resolution is brought to the
  // configured unit first, so that the result has that unit.
  std::unique_ptr<cudf::column> normalized;
  if (timestampCol.type() != timestampType_) {
    normalized = cudf::cast(timestampCol, timestampType_, stream, tempMr);
    timestampCol = normalized->view();
  }
  const auto ticks = cudf::bit_cast(timestampCol, int64Type);
  // addToEpochTime(): the seconds shifted by value * seconds per unit, the
  // nanoseconds kept; in ticks, value * ticksPerUnit_ added.
  std::unique_ptr<cudf::column> shifted;
  if (!valueCol.has_value()) {
    if (literalValueIsValid_) {
      checkDateAddValueInInt32Range(literalValue_);
    }
    cudf::numeric_scalar<int64_t> delta(
        literalValueIsValid_ ? literalValue_ * ticksPerUnit_ : 0,
        literalValueIsValid_,
        stream,
        tempMr);
    shifted = cudf::binary_operation(
        ticks, delta, cudf::binary_operator::ADD, int64Type, stream, mr);
  } else {
    checkValueRange(*valueCol, timestampCol, stream, tempMr);
    cudf::numeric_scalar<int64_t> factor(
        ticksPerUnit_, /*is_valid=*/true, stream, tempMr);
    auto delta = cudf::binary_operation(
        *valueCol, factor, cudf::binary_operator::MUL, int64Type, stream, tempMr);
    shifted = cudf::binary_operation(
        ticks, delta->view(), cudf::binary_operator::ADD, int64Type, stream, mr);
  }
  // The INT64 buffers become the timestamp column as they are.
  const auto numRows = shifted->size();
  const auto nullCount = shifted->null_count();
  auto contents = shifted->release();
  return std::make_unique<cudf::column>(
      timestampType_,
      numRows,
      std::move(*contents.data),
      std::move(*contents.null_mask),
      nullCount);
}

ColumnOrView DateAddFunction::evalDayBased(
    cudf::column_view dateCol,
    std::optional<cudf::column_view> valueCol,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  const auto outType = cudf::data_type(cudf::type_id::TIMESTAMP_DAYS);
  const auto scale = unitScale(unit_);

  if (!valueCol.has_value()) {
    cudf::duration_scalar<cudf::duration_D> days(
        checkedScaleValue(literalValue_, scale),
        literalValueIsValid_,
        stream,
        mr);
    return cudf::binary_operation(
        dateCol, days, cudf::binary_operator::ADD, outType, stream, mr);
  }

  auto daysInt = scaleToInt32(*valueCol, dateCol, scale, stream, mr);
  auto days = cudf::cast(
      daysInt->view(),
      cudf::data_type(cudf::type_id::DURATION_DAYS),
      stream,
      mr);
  return cudf::binary_operation(
      dateCol, days->view(), cudf::binary_operator::ADD, outType, stream, mr);
}

ColumnOrView DateAddFunction::evalMonthBased(
    cudf::column_view dateCol,
    std::optional<cudf::column_view> valueCol,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  const auto scale = unitScale(unit_);
  // Patch 98-datetime: as in evalFixedUnit(), a TIMESTAMP a reader produced
  // at another resolution is brought to the configured unit first, so that
  // the result has that unit.
  std::unique_ptr<cudf::column> normalized;
  if (isTimestamp_ && dateCol.type() != timestampType_) {
    normalized = cudf::cast(dateCol, timestampType_, stream, get_temp_mr());
    dateCol = normalized->view();
  }

  if (!valueCol.has_value()) {
    cudf::numeric_scalar<int32_t> months(
        checkedScaleValue(literalValue_, scale),
        literalValueIsValid_,
        stream,
        mr);
    return cudf::datetime::add_calendrical_months(dateCol, months, stream, mr);
  }

  auto months = scaleToInt32(*valueCol, dateCol, scale, stream, mr);
  return cudf::datetime::add_calendrical_months(
      dateCol, months->view(), stream, mr);
}

} // namespace facebook::velox::cudf_velox::prestosql
