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

#include <memory>

namespace facebook::velox::cudf_velox::prestosql {

/// Patch 121: from_iso8601_timestamp(VARCHAR) -> TIMESTAMP WITH TIME ZONE
/// with the semantics of the CPU function
/// (velox/functions/prestosql/DateTimeFunctions.h, FromIso8601Timestamp) in
/// a UTC session: the grammar of util::fromTimestampWithTimezoneString() in
/// its ISO 8601 mode, a string without a zone keyed with the session zone,
/// which requiresCpuForSessionTimeZone() keeps UTC. One precompiled kernel
/// (aot::iso8601ToTimestampWithTimeZone()) parses and packs every row.
///
/// A string the CPU rejects raises a user error there, on its row. Lenient,
/// the GPU gives NULL for that row instead: the twin try_from_iso8601_timestamp
/// that rewriteTry() (ExpressionEvaluator.cpp) puts under a try is always
/// lenient, which is what the try gives on the CPU, and the plain function is
/// lenient under CudfConfig::iso8601LenientEnabled, which changes no result
/// the CPU finishes (on a row the CPU evaluates it raises where the GPU gives
/// NULL, and a row the CPU's and, or, coalesce or if skips keeps the GPU's
/// NULL out of the result the same way). Strict, the plain function fails the
/// batch with the CPU's parser error, as CAST from VARCHAR does.
class FromIso8601TimestampFunction : public CudfFunction {
 public:
  /// Returns true if expr is a call over one non-constant plain VARCHAR with a
  /// TIMESTAMP WITH TIME ZONE result.
  static bool canEvaluate(const core::TypedExprPtr& expr);

  /// Builds the function for expr, which must satisfy canEvaluate(); 'lenient'
  /// selects NULL over the batch error for a string the CPU rejects.
  FromIso8601TimestampFunction(const core::TypedExprPtr& expr, bool lenient);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

  /// Lenient: logs once per instance that a string gave NULL; see
  /// CudfFunction::checkDeviceErrors(). Strict: nothing, eval() raised.
  void checkDeviceErrors(bool wait) const override;

 private:
  bool lenient_{true};
  // The flag the kernel sets for a string that spells no timestamp.
  std::unique_ptr<aot::DeviceErrorFlag> errorFlag_;
  // Whether the lenient warning was logged already.
  mutable bool warned_{false};
};

} // namespace facebook::velox::cudf_velox::prestosql
