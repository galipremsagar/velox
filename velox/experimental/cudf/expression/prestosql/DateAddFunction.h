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

#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"

#include "velox/functions/lib/DateTimeFormatter.h"

#include <cudf/scalar/scalar.hpp>
#include <cudf/types.hpp>

#include <optional>

namespace facebook::velox::cudf_velox::prestosql {

/// date_add(unit, value, date) -> DATE and, Patch 98-datetime, date_add(unit,
/// value, timestamp) -> TIMESTAMP.
/// Adds value units to the date or timestamp. For a DATE, unit must be a
/// constant string from {day, week, month, quarter, year}; for a TIMESTAMP
/// also from {millisecond, second, minute, hour}. value (bigint) and the date
/// or timestamp may each be a constant or a column, but at least one of the
/// two must be a column. Day and week units of a DATE are handled with a
/// duration_D add, the fixed units of a TIMESTAMP shift its ticks, and month,
/// quarter and year units are handled with
/// cudf::datetime::add_calendrical_months. A TIMESTAMP is shifted as the CPU
/// shifts it without a session time zone; canExprRunOnGpu() keeps it on the
/// CPU under adjust_timestamp_to_session_timezone.
class DateAddFunction : public CudfFunction {
 public:
  /// Returns true if expr matches a supported date_add shape: 3 inputs, a
  /// DATE result over a DATE third argument with a constant unit string of
  /// the date units, or a TIMESTAMP result over a TIMESTAMP third argument
  /// with any constant unit string (a millisecond needs a cuDF timestamp unit
  /// finer than a second), and not both value and date as constants.
  static bool canEvaluate(const core::TypedExprPtr& expr);

  DateAddFunction(const core::TypedExprPtr& expr, memory::MemoryPool* pool);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

 private:
  /// Adds value*scale days (where scale comes from unit_) to dateCol. When
  /// valueCol is empty, the literal value cached at construction time is used.
  ColumnOrView evalDayBased(
      cudf::column_view dateCol,
      std::optional<cudf::column_view> valueCol,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const;

  /// Adds value*scale months (where scale comes from unit_) to dateCol, a
  /// DATE or TIMESTAMP column (a TIMESTAMP brought to the configured unit
  /// first). When valueCol is empty, the literal value cached at construction
  /// time is used.
  ColumnOrView evalMonthBased(
      cudf::column_view dateCol,
      std::optional<cudf::column_view> valueCol,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const;

  /// Shifts the ticks of timestampCol by value * ticksPerUnit_. When valueCol
  /// is empty, the literal value cached at construction time is used.
  ColumnOrView evalFixedUnit(
      cudf::column_view timestampCol,
      std::optional<cudf::column_view> valueCol,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const;

  // Unit of the increment.
  functions::DateTimeUnit unit_{};
  // True if the value (second) argument is a constant ConstantExpr.
  bool valueIsLiteral_{};
  // True if the date (third) argument is a constant ConstantExpr.
  bool dateIsLiteral_{};
  // True if literalValue_ is non-null. When false, literalValue_ is unused
  // and the resulting cudf scalar carries a null validity bit.
  bool literalValueIsValid_{};
  // Constant value when valueIsLiteral_ is true.
  int64_t literalValue_{};
  // Pre-built scalar of the constant date or timestamp input, when
  // dateIsLiteral_ is true.
  std::unique_ptr<cudf::scalar> literalDate_;
  // Patch 98-datetime: whether the third argument is a TIMESTAMP, the
  // configured cuDF type of the result, and the ticks of that type in one
  // unit for a fixed unit (1 for a calendar unit).
  bool isTimestamp_{false};
  cudf::data_type timestampType_;
  int64_t ticksPerUnit_{1};
};

} // namespace facebook::velox::cudf_velox::prestosql
