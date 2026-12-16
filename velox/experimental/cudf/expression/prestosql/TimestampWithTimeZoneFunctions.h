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
#include "velox/experimental/cudf/expression/prestosql/AotFunctionKernels.h"

#include <cudf/binaryop.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/types.hpp>

#include <array>
#include <memory>
#include <optional>
#include <string_view>

namespace facebook::velox::cudf_velox::prestosql {

/// The GPU holds a TIMESTAMP WITH TIME ZONE only as the INT64 the CPU type
/// packs, the milliseconds of the instant shifted over the key of a time
/// zone, and only the functions here write one: tryVeloxToCudfDataType() maps
/// the type to nothing, so that no evaluator compares, hashes, sorts or
/// formats the packed value, whose Presto semantics only the CPU implements.

/// CAST(TIMESTAMP AS TIMESTAMP WITH TIME ZONE) in a UTC session: the
/// milliseconds of the instant, floored toward minus infinity as
/// Timestamp::toMillis() does whatever unit the column carries, keyed with
/// UTC. A millisecond past the range of the packed value raises the CPU's
/// overflow error. canExprRunOnGpu() keeps the cast on the CPU in a session
/// with another time zone, which the CPU reads the TIMESTAMP in and keys the
/// result with.
class TimestampToTimestampWithTimeZoneCastFunction : public CudfFunction {
 public:
  /// Returns true if expr is a CAST, not a TRY_CAST, of a non-constant
  /// TIMESTAMP to TIMESTAMP WITH TIME ZONE.
  static bool canEvaluate(const core::TypedExprPtr& expr);

  /// Builds the function for expr, which must satisfy canEvaluate().
  explicit TimestampToTimestampWithTimeZoneCastFunction(
      const core::TypedExprPtr& expr);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

  /// Raises the overflow error the kernel recorded for a batch evaluated so
  /// far; see CudfFunction::checkDeviceErrors().
  void checkDeviceErrors(bool wait) const override;

 private:
  // Patch 39: the flag the precompiled kernel sets for a millisecond outside
  // the packed range, read by checkDeviceErrors(). The scale of the column's
  // unit reaches the kernel as plain integers.
  std::unique_ptr<aot::DeviceErrorFlag> errorFlag_;
};

/// at_timezone(TIMESTAMP WITH TIME ZONE, VARCHAR) -> TIMESTAMP WITH TIME ZONE
/// for a constant zone: the same instant keyed with that zone. A zone column,
/// and a zone Velox does not know, whose error the CPU raises, stay there.
class AtTimezoneFunction : public CudfFunction {
 public:
  /// Returns true if expr is at_timezone over a non-constant TIMESTAMP WITH
  /// TIME ZONE and a non-null constant VARCHAR naming a known time zone.
  static bool canEvaluate(const core::TypedExprPtr& expr);

  /// Builds the function for expr, which must satisfy canEvaluate().
  AtTimezoneFunction(const core::TypedExprPtr& expr, memory::MemoryPool* pool);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

 private:
  // The key of the constant zone.
  int64_t timeZoneKey_{0};
};

/// Patch 60: the process-wide device tables of the UTC offsets of every time
/// zone key (aot::ZoneTransitionsView), built on first use from
/// tz::locateZone(key): one entry for a fixed-offset zone, and for a named
/// zone the periods tzdb::time_zone::get_info() enumerates from 1800 to 2300
/// (an instant before the first period takes its offset, one after the last
/// tabulated period takes that period's). The tables live as long as the
/// process does.
class ZoneTransitions {
 public:
  static aot::ZoneTransitionsView get();
};

/// CAST(TIMESTAMP WITH TIME ZONE AS TIMESTAMP) and CAST(... AS DATE): the local
/// wall time of the instant in the value's own zone, as castToTimestamp() and
/// castToDate() of velox/functions/prestosql/types/
/// TimestampWithTimeZoneRegistration.cpp give it with the default session
/// (canExprRunOnGpu() keeps the cast on the CPU under
/// adjust_timestamp_to_session_timezone or ignore_time_zone_label, which
/// make the CPU render another zone). TRY_CAST and the other targets stay on
/// the CPU.
class CastFromTimestampWithTimeZoneFunction : public CudfFunction {
 public:
  /// Returns true if expr is a CAST, not a TRY_CAST, of a non-constant
  /// TIMESTAMP WITH TIME ZONE to TIMESTAMP or DATE.
  static bool canEvaluate(const core::TypedExprPtr& expr);

  /// Builds the function for expr, which must satisfy canEvaluate().
  explicit CastFromTimestampWithTimeZoneFunction(
      const core::TypedExprPtr& expr);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

  /// Raises the overflow error the kernel recorded for a batch evaluated so
  /// far (a local time past the range of the timestamp unit).
  void checkDeviceErrors(bool wait) const override;

 private:
  aot::TimestampWithTimeZoneCastTarget target_;
  cudf::data_type timestampType_;
  int64_t ticksPerMilli_{1};
  int64_t millisPerTick_{1};
  std::unique_ptr<aot::DeviceErrorFlag> errorFlag_;
};

/// The comparisons of two TIMESTAMP WITH TIME ZONE values (eq, neq, lt, lte,
/// gt, gte, with a constant on at most one side): the type compares the UTC
/// millisecond alone, so both sides are unpacked before cudf's comparison.
class TimestampWithTimeZoneCompareFunction : public CudfFunction {
 public:
  /// Returns true if 'name' (without the function prefix) is one of the six
  /// comparison functions.
  static bool isComparisonName(std::string_view name);

  /// Returns true if expr is a BOOLEAN call over two TIMESTAMP WITH TIME ZONE
  /// inputs of which at most one is a constant.
  static bool canEvaluate(const core::TypedExprPtr& expr);

  /// Builds the function for expr, whose name (less the prefix) is 'name'.
  TimestampWithTimeZoneCompareFunction(
      const core::TypedExprPtr& expr,
      std::string_view name,
      memory::MemoryPool* pool);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

 private:
  cudf::binary_operator op_;
  // The unpacked UTC millisecond of the constant side, when there is one, and
  // which side it is.
  std::optional<int64_t> constantMillis_;
  bool hasConstant_{false};
  bool constantOnLeft_{false};
};

/// Patch 98-datetime: between(TIMESTAMP WITH TIME ZONE, TIMESTAMP WITH TIME
/// ZONE, TIMESTAMP WITH TIME ZONE): the type compares the UTC millisecond
/// alone, so every side is unpacked before cudf's comparisons. The value is a
/// column; each bound is a column or a constant (a NULL bound gives NULL for
/// every row, as the CPU's default null behaviour does).
class TimestampWithTimeZoneBetweenFunction : public CudfFunction {
 public:
  /// Returns true if expr is a BOOLEAN call over three TIMESTAMP WITH TIME
  /// ZONE inputs of which the first is not a constant.
  static bool canEvaluate(const core::TypedExprPtr& expr);

  /// Builds the function for expr, which must satisfy canEvaluate().
  explicit TimestampWithTimeZoneBetweenFunction(const core::TypedExprPtr& expr);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

 private:
  // A bound: the unpacked UTC millisecond of a constant (nullopt for a NULL
  // constant), or a column.
  struct Bound {
    bool isConstant{false};
    std::optional<int64_t> constantMillis;
  };
  Bound lower_;
  Bound upper_;
};

/// Patch 98-datetime: returns true if 'expr', a call that takes or gives a
/// TIMESTAMP WITH TIME ZONE, is one the GPU evaluates exactly on the packed
/// representation beyond the casts, from_unixtime, at_timezone and the
/// comparisons: is_null and isnotnull; if, switch and coalesce whose branches
/// are TIMESTAMP WITH TIME ZONE (the packed values are copied as they are);
/// to_unixtime; date_diff in a time unit; between; and plus and minus with an
/// INTERVAL DAY TO SECOND or between two zoned values. Every one of them
/// evaluates on the UTC instant or moves the packed value unchanged.
bool isTimestampWithTimeZoneCallSupported(const core::TypedExprPtr& expr);

/// Returns true if 'name', a session time zone, is UTC, the zone the GPU cast
/// to TIMESTAMP WITH TIME ZONE keys its result with: empty, which the CPU
/// reads as UTC, or a name Velox maps to the key of UTC.
bool isUtcSessionTimeZone(std::string_view name);

/// Returns true if 'type' is or holds a TIMESTAMP WITH TIME ZONE.
bool containsTimestampWithTimeZone(const TypePtr& type);

} // namespace facebook::velox::cudf_velox::prestosql
