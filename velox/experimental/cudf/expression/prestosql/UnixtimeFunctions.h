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

#include <cudf/scalar/scalar.hpp>
#include <cudf/types.hpp>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>

namespace facebook::velox::cudf_velox::prestosql {

/// from_unixtime(double) -> TIMESTAMP with the semantics of the CPU function.
/// The millisecond result takes the configured cuDF timestamp unit: the
/// seconds unit keeps the floor of the seconds, and a result past the range of
/// the microsecond or nanosecond unit raises a user error. Patch 69: the forms
/// from_unixtime(double, zone) and from_unixtime(double, hours, minutes) with
/// constant zone arguments give TIMESTAMP WITH TIME ZONE, the packed INT64 of
/// the millisecond and the zone's key, as the CPU does; a non-constant zone
/// stays on the CPU.
class FromUnixtimeFunction : public CudfFunction {
 public:
  /// Returns true if expr is from_unixtime over a non-constant DOUBLE with a
  /// TIMESTAMP result, or with a constant zone (name, or hours and minutes)
  /// and a TIMESTAMP WITH TIME ZONE result.
  static bool canEvaluate(const core::TypedExprPtr& expr);

  /// Patch 128: the whole seconds the one-argument kernel holds in 'unit'
  /// without flagging a row, (INT64_MAX / ticksPerMilli) / 1000:
  /// 9,223,372,036,854 for microseconds and 9,223,372,036 for nanoseconds;
  /// nullopt for the seconds and milliseconds units, where no value can fail.
  /// The try rewrite (ExpressionEvaluator.cpp) reads it with
  /// CudfConfig::timestampUnit, the unit the kernel is built from, so the rule
  /// and the kernel cannot disagree on the limit.
  static std::optional<int64_t> maxSecondsForUnit(cudf::type_id unit);

  /// Builds the function for expr, which must satisfy canEvaluate().
  FromUnixtimeFunction(
      const core::TypedExprPtr& expr,
      memory::MemoryPool* pool);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

  /// Raises the out-of-range error the kernel recorded for a batch evaluated
  /// so far; see CudfFunction::checkDeviceErrors().
  void checkDeviceErrors(bool wait) const override;

 private:
  // The configured cuDF timestamp type of the result.
  cudf::data_type timestampType_;
  // Ticks of timestampType_ in one second.
  int64_t ticksPerSecond_{1};
  // Patch 39: the flag the precompiled kernel sets for a millisecond past the
  // range of the unit, read by checkDeviceErrors().
  std::unique_ptr<aot::DeviceErrorFlag> errorFlag_;
  // Patch 69: a TIMESTAMP WITH TIME ZONE result, packed with timeZoneKey_.
  bool zoned_{false};
  int64_t timeZoneKey_{0};
};

/// to_unixtime(TIMESTAMP) -> DOUBLE with the semantics of the CPU function.
/// Patch 98-datetime: to_unixtime(TIMESTAMP WITH TIME ZONE) -> DOUBLE as
/// well, the UTC milliseconds of the instant divided by 1000 as the CPU
/// computes it.
class ToUnixtimeFunction : public CudfFunction {
 public:
  /// Returns true if expr is to_unixtime over a non-constant TIMESTAMP or
  /// TIMESTAMP WITH TIME ZONE with a DOUBLE result.
  static bool canEvaluate(const core::TypedExprPtr& expr);

  /// Builds the function for expr, which must satisfy canEvaluate().
  ToUnixtimeFunction(const core::TypedExprPtr& expr, memory::MemoryPool* pool);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

 private:
  // Ticks of one second for each cuDF timestamp unit a column can carry,
  // built once so that eval() does not create and synchronize a scalar per
  // batch.
  std::array<std::unique_ptr<cudf::numeric_scalar<int64_t>>, 4> ticksPerSecond_;
  // Patch 98-datetime: a TIMESTAMP WITH TIME ZONE input, the packed INT64.
  bool zoned_{false};
};

} // namespace facebook::velox::cudf_velox::prestosql
