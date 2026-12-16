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

// Patch 98-datetime: the GPU forms of Presto's date_diff and of the plus and
// minus operators over TIMESTAMP, TIMESTAMP WITH TIME ZONE and INTERVAL DAY TO
// SECOND, with the semantics of velox/functions/prestosql/
// DateTimeCalendarFunctions.h (DateDiffFunction, TimestampPlusInterval,
// TimestampMinusInterval, IntervalPlusTimestamp, TimestampMinusFunction) in a
// session that does not adjust timestamps to its time zone.

#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"

#include <cudf/types.hpp>

#include <cstdint>
#include <optional>

namespace facebook::velox::cudf_velox::prestosql {

/// date_diff(unit, from, to) -> BIGINT: to minus from in whole units, rounded
/// toward zero, over two DATEs (day or week), two TIMESTAMPs (millisecond to
/// week; a TIMESTAMP is taken at its millisecond, floored, as
/// Timestamp::toMillis() does) or two TIMESTAMP WITH TIME ZONEs (millisecond
/// to hour, on the UTC instants; a calendar unit counts local days in the
/// first value's zone on the CPU and stays there). One side may be a
/// constant. The calendar units month, quarter and year, and the DATE forms
/// of the time units, stay on the CPU.
class DateDiffFunction : public CudfFunction {
 public:
  /// Returns true if expr is a BIGINT call over a constant unit the GPU
  /// counts and two operands of one of the types above, not both constant.
  static bool canEvaluate(const core::TypedExprPtr& expr);

  /// Builds the function for expr, which must satisfy canEvaluate().
  DateDiffFunction(const core::TypedExprPtr& expr, memory::MemoryPool* pool);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

 private:
  enum class Operand { kDate, kTimestamp, kTimestampWithTimeZone };

  Operand operand_{Operand::kTimestamp};
  // The difference of the two values in days (DATE) or milliseconds (the
  // others) is divided by this to give the unit.
  int64_t divisor_{1};
  // The constant operand, as days or milliseconds, and whether it is the
  // 'from' side; a NULL constant makes every row NULL.
  bool hasConstant_{false};
  bool constantIsNull_{false};
  bool constantIsFrom_{false};
  int64_t constantValue_{0};
};

/// The plus and minus operators over the temporal types the GPU holds:
///  - TIMESTAMP + INTERVAL DAY TO SECOND, INTERVAL DAY TO SECOND + TIMESTAMP
///    and TIMESTAMP - INTERVAL DAY TO SECOND -> TIMESTAMP, at the millisecond
///    of the TIMESTAMP (Timestamp::fromMillisNoError(a.toMillis() + b));
///  - the same three forms over TIMESTAMP WITH TIME ZONE, shifting the UTC
///    instant and keeping the zone key (a shifted instant outside the packed
///    range raises the CPU's overflow error);
///  - TIMESTAMP - TIMESTAMP and TIMESTAMP WITH TIME ZONE - TIMESTAMP WITH
///    TIME ZONE -> INTERVAL DAY TO SECOND, the difference of the
///    milliseconds.
/// One operand may be a constant. DATE +/- INTERVAL has its own function
/// (DatePlusIntervalFunction), and the INTERVAL YEAR TO MONTH forms stay on
/// the CPU.
class TemporalIntervalFunction : public CudfFunction {
 public:
  /// Returns true if expr is a plus or minus call (by its name) of one of the
  /// forms above, with at most one constant operand.
  static bool canEvaluate(const core::TypedExprPtr& expr);

  /// Builds the function for expr, which must satisfy canEvaluate().
  TemporalIntervalFunction(
      const core::TypedExprPtr& expr,
      memory::MemoryPool* pool);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

 private:
  enum class Form {
    kTimestampPlusInterval,
    kZonedPlusInterval,
    kTimestampMinusTimestamp,
    kZonedMinusZoned,
  };

  // Shifts the temporal operand by the interval operand (a column or
  // constantValue_), subtracting under minus, and returns the milliseconds.
  std::unique_ptr<cudf::column> shiftedMillis(
      const cudf::column_view& millis,
      const std::optional<cudf::column_view>& interval,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const;

  Form form_{Form::kTimestampPlusInterval};
  // True for minus.
  bool subtract_{false};
  // True when the interval is the first operand (INTERVAL + value).
  bool intervalFirst_{false};
  // The constant operand, when there is one: an interval or a difference
  // operand in milliseconds, and whether it is the left operand; a NULL
  // constant makes every row NULL.
  bool hasConstant_{false};
  bool constantIsNull_{false};
  bool constantIsLeft_{false};
  int64_t constantMillis_{0};
  // The configured cuDF timestamp type of a TIMESTAMP result.
  cudf::data_type timestampType_;
};

} // namespace facebook::velox::cudf_velox::prestosql
