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

#include <cstdint>
#include <memory>
#include <optional>

namespace facebook::velox::cudf_velox::prestosql {

/// Patch 59: from_base(VARCHAR, constant radix) -> BIGINT with the semantics
/// of the CPU function (velox/functions/prestosql/Arithmetic.h): one leading
/// '+' is allowed, then an optional '-' and the digits of the radix up to the
/// end of the string. A string that is not such a number, or a value past
/// BIGINT, fails the query as on the CPU, except that the GPU's message does
/// not quote the offending string. The radix must be a non-null constant in
/// 2..36; any other form stays on the CPU.
///
/// Patch 128: lenient, the function is the GPU-only twin try_from_base that
/// rewriteTry() (ExpressionEvaluator.cpp) puts under a try: a string the CPU
/// rejects (no digit, a character outside the radix, trailing text) and a
/// value past BIGINT give NULL on their row, as the try gives on the CPU for
/// the row's error, and every other row keeps the strict function's value.
/// The same kernel decides every row in both modes (aot::fromBase()).
class FromBaseFunction : public CudfFunction {
 public:
  /// The radix of 'expr' when it is from_base over a non-constant VARCHAR and
  /// a non-null constant BIGINT radix in 2..36 with a BIGINT result.
  static std::optional<int32_t> radixOf(const core::TypedExprPtr& expr);

  static bool canEvaluate(const core::TypedExprPtr& expr) {
    return radixOf(expr).has_value();
  }

  /// Patch 128: 'lenient' selects NULL over the batch error for a string the
  /// CPU rejects; the GPU-only twin try_from_base that rewriteTry()
  /// (ExpressionEvaluator.cpp) puts under a try is built lenient.
  FromBaseFunction(
      const core::TypedExprPtr& expr,
      memory::MemoryPool* pool,
      bool lenient);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

  /// Strict: raises the error the kernel recorded for an invalid string or a
  /// value past BIGINT. Patch 128: lenient, logs once per instance that a
  /// string gave NULL and never raises; see CudfFunction::checkDeviceErrors().
  void checkDeviceErrors(bool wait) const override;

 private:
  int32_t radix_{10};
  std::unique_ptr<aot::DeviceErrorFlag> errorFlag_;
  // Patch 128: NULL for a rejected string instead of the batch error.
  bool lenient_{false};
  // Patch 128: whether the lenient warning was logged already.
  mutable bool warned_{false};
};

} // namespace facebook::velox::cudf_velox::prestosql
