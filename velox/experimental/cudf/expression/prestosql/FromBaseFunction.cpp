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
#include "velox/experimental/cudf/expression/prestosql/FromBaseFunction.h"

#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/expression/AstUtils.h"

#include "velox/common/base/Exceptions.h"
#include "velox/vector/SimpleVector.h"

// Patch 128: bools_to_mask() for the lenient null mask, LOG for its warning.
#include <cudf/transform.hpp>

#include <glog/logging.h>

#include <optional>
#include <utility>

namespace facebook::velox::cudf_velox::prestosql {

std::optional<int32_t> FromBaseFunction::radixOf(
    const core::TypedExprPtr& expr) {
  if (expr->inputs().size() != 2 || !expr->type()->isBigint()) {
    return std::nullopt;
  }
  const auto& input = expr->inputs()[0];
  const auto& radixExpr = expr->inputs()[1];
  if (input->isConstantKind() || !input->type()->isVarchar() ||
      !radixExpr->isConstantKind() || !radixExpr->type()->isBigint()) {
    return std::nullopt;
  }
  const auto* constant = radixExpr->asUnchecked<core::ConstantTypedExpr>();
  int64_t radix;
  if (constant->hasValueVector()) {
    const auto& vector = constant->valueVector();
    if (vector->isNullAt(0)) {
      return std::nullopt;
    }
    radix = vector->as<SimpleVector<int64_t>>()->valueAt(0);
  } else {
    if (constant->value().isNull()) {
      return std::nullopt;
    }
    radix = constant->value().value<TypeKind::BIGINT>();
  }
  if (radix < 2 || radix > 36) {
    // The CPU raises "Radix must be between 2 and 36"; leave that to it.
    return std::nullopt;
  }
  return static_cast<int32_t>(radix);
}

// Patch 128: 'lenient', see FromBaseFunction.h.
FromBaseFunction::FromBaseFunction(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* /*pool*/,
    bool lenient)
    : lenient_(lenient) {
  const auto radix = radixOf(expr);
  VELOX_CHECK(
      radix.has_value(),
      "from_base expression cannot be evaluated by prestosql::FromBaseFunction");
  radix_ = *radix;
  // Zeroed and synchronized once here, on this thread's default stream, as
  // the from_unixtime flag is.
  errorFlag_ = std::make_unique<aot::DeviceErrorFlag>(
      getDefaultStreamForCurrentThread(), get_temp_mr());
}

ColumnOrView FromBaseFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK(
      !inputColumns.empty(), "from_base requires its string input column");
  // One precompiled kernel; an invalid string or an overflow sets errorFlag_,
  // which checkDeviceErrors() turns into the user error once the batch is
  // done; nothing waits here.
  auto columns = aot::fromBase( // Patch 128: the value and the validity
      asView(inputColumns[0]), radix_, errorFlag_->data(), stream, mr);
  errorFlag_->recordAfterLaunch(stream);
  if (lenient_) {
    // Patch 128: the try's NULL for a rejected row. 'valid' is false for a
    // rejected string, an overflow and a null string; bools_to_mask() clears
    // all three, and a count of zero leaves 'value' as it is.
    auto [nullMask, nullCount] =
        cudf::bools_to_mask(columns.valid->view(), stream, mr);
    if (nullCount > 0) {
      columns.value->set_null_mask(std::move(*nullMask), nullCount);
    }
    return std::move(columns.value);
  }
  // Strict: the value column as before, the flag raising later.
  return std::move(columns.value); // Patch 128
}

void FromBaseFunction::checkDeviceErrors(bool wait) const {
  const auto status =
      wait ? std::optional<int32_t>(errorFlag_->wait()) : errorFlag_->poll();
  if (!status.has_value() || *status == 0) {
    return;
  }
  if (lenient_) {
    // Patch 128: once per driver: the NULL is the documented lenient result,
    // and the data's rejected strings are worth one line in the log, not one
    // per batch. The flag is kept in this mode for that line alone.
    if (!warned_) {
      warned_ = true;
      LOG(WARNING) << "try_from_base: a string spelled no base-" << radix_
                   << " number, or a value past BIGINT, and gave NULL on the "
                      "GPU";
    }
    return;
  }
  if (*status & aot::kInvalidArgumentBit) {
    VELOX_USER_FAIL("Not a valid base-{} number.", radix_);
  }
  VELOX_USER_FAIL("A base-{} number is out of range.", radix_);
}

} // namespace facebook::velox::cudf_velox::prestosql
