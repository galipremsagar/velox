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

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/ConstantExpression.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluatorRegistry.h"
#include "velox/experimental/cudf/expression/prestosql/ArrayFunctions.h"

#include <cudf/filling.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

namespace facebook::velox::cudf_velox {

bool ConstantExpression::canEvaluate(const core::TypedExprPtr& expr) {
  if (expr == nullptr || !expr->isConstantKind()) {
    return false;
  }
  const auto kind = expr->type()->kind();
  return (kind == TypeKind::ARRAY || kind == TypeKind::ROW) &&
      tryVeloxToCudfDataType(expr->type()).has_value();
}

ConstantExpression::ConstantExpression(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* pool) {
  VELOX_CHECK(
      canEvaluate(expr),
      "Not a nested constant for ConstantExpression: {}",
      expr->toString());
  auto stream = getDefaultStreamForCurrentThread();
  value_ = prestosql::constantToDeviceColumn(expr, pool, stream, get_temp_mr());
  stream.sync();
}

ColumnOrView ConstantExpression::eval(
    std::vector<cudf::column_view> inputColumnViews,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr,
    bool /*finalize*/) {
  VELOX_CHECK(
      !inputColumnViews.empty(),
      "A nested constant needs an input column to size its result");
  VELOX_CHECK_NOT_NULL(value_, "ConstantExpression was closed");
  auto repeated = cudf::repeat(
      cudf::table_view{{value_->view()}},
      inputColumnViews[0].size(),
      stream,
      mr);
  auto columns = repeated->release();
  return std::move(columns[0]);
}

void ConstantExpression::close() {
  value_.reset();
}

void registerConstantEvaluator(int priority) {
  registerCudfExpressionEvaluator(
      "constant",
      priority,
      [](const core::TypedExprPtr& expr) {
        return ConstantExpression::canEvaluate(expr);
      },
      [](const core::TypedExprPtr& expr,
         const RowTypePtr& /*row*/,
         memory::MemoryPool* pool,
         const core::QueryConfig& /*config*/) {
        return std::make_shared<ConstantExpression>(expr, pool);
      },
      /*overwrite=*/false);
}

} // namespace facebook::velox::cudf_velox
