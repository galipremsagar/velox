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

#pragma once

#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"

#include <cudf/column/column.hpp>

#include <memory>

namespace facebook::velox::cudf_velox {

/// Patch 98-arrays: a constant of a nested type (an ARRAY or ROW literal, such
/// as the ARRAY[1, 3, 6] a telemetry query projects beside its columns and
/// unnests; 44 sampled queries kept their FilterProject on the CPU for one) as
/// a device column: the constant converted once and repeated to the row count
/// of each batch. Scalar constants keep their paths (the AST fills them, and
/// CudfFilterProject fills a scalar constant projection); a MAP constant has no
/// cuDF type. The row count comes from an input column, so a projection over a
/// zero-column input stays on the CPU (OperatorAdapters declines it).
class ConstantExpression : public CudfExpression {
 public:
  static bool canEvaluate(const core::TypedExprPtr& expr);

  ConstantExpression(const core::TypedExprPtr& expr, memory::MemoryPool* pool);

  ColumnOrView eval(
      std::vector<cudf::column_view> inputColumnViews,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr,
      bool finalize = false) override;

  void close() override;

 private:
  // The constant as a one-row column.
  std::unique_ptr<cudf::column> value_;
};

/// Registers the "constant" evaluator at 'priority'. Called from registerCudf()
/// beside registerAstEvaluator(): the registration must live in the expression
/// library (not in velox_cudf_expression_registry, which does not link it), so
/// that the static-library link pulls ConstantExpression's object in.
void registerConstantEvaluator(int priority);

} // namespace facebook::velox::cudf_velox
