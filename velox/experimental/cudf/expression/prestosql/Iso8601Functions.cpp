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
#include "velox/experimental/cudf/expression/prestosql/Iso8601Functions.h"

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/GpuResources.h"

#include "velox/common/base/Exceptions.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/copying.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/types.hpp>

#include <glog/logging.h>

#include <optional>
#include <utility>

namespace facebook::velox::cudf_velox::prestosql {

bool FromIso8601TimestampFunction::canEvaluate(const core::TypedExprPtr& expr) {
  if (expr->inputs().size() != 1 || !isTimestampWithTimeZoneType(expr->type())) {
    return false;
  }
  const auto& input = expr->inputs()[0];
  return !input->isConstantKind() && input->type()->isVarchar() &&
      isPlainType(input->type());
}

FromIso8601TimestampFunction::FromIso8601TimestampFunction(
    const core::TypedExprPtr& expr,
    bool lenient)
    : lenient_(lenient) {
  VELOX_CHECK(
      canEvaluate(expr),
      "from_iso8601_timestamp expression cannot be evaluated by "
      "prestosql::FromIso8601TimestampFunction");
  // Zeroed and synchronized once here, on this thread's default stream, as
  // the from_unixtime flag is.
  errorFlag_ = std::make_unique<aot::DeviceErrorFlag>(
      getDefaultStreamForCurrentThread(), get_temp_mr());
}

ColumnOrView FromIso8601TimestampFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK_EQ(
      inputColumns.size(), 1, "from_iso8601_timestamp takes one column input");
  const auto strings = asView(inputColumns[0]);
  // One precompiled kernel; nothing waits here.
  auto columns = aot::iso8601ToTimestampWithTimeZone(
      strings, errorFlag_->data(), stream, mr);
  errorFlag_->recordAfterLaunch(stream);
  if (lenient_) {
    // The rows that spell no timestamp become NULL. bools_to_mask() clears a
    // false and a null alike, so a null input stays NULL as well; a count of
    // zero means every input row spelled one, and 'packed' stays as it is.
    auto [nullMask, nullCount] =
        cudf::bools_to_mask(columns.valid->view(), stream, mr);
    if (nullCount > 0) {
      columns.packed->set_null_mask(std::move(*nullMask), nullCount);
    }
    return std::move(columns.packed);
  }
  // Strict: the batch fails on the first string that spells no timestamp,
  // with the CPU parser's text (the CPU names the zone or the overflow in its
  // own words for those two failures). A null input is not such a row.
  auto tempMr = get_temp_mr();
  const auto boolType = cudf::data_type{cudf::type_id::BOOL8};
  auto invalid = cudf::binary_operation(
      columns.valid->view(),
      cudf::numeric_scalar<bool>(false, true, stream, tempMr),
      cudf::binary_operator::NULL_EQUALS,
      boolType,
      stream,
      tempMr);
  auto anyInvalid = cudf::reduce(
      invalid->view(),
      *cudf::make_any_aggregation<cudf::reduce_aggregation>(),
      boolType,
      stream,
      tempMr);
  const auto* anyInvalidScalar =
      static_cast<const cudf::numeric_scalar<bool>*>(anyInvalid.get());
  if (!anyInvalidScalar->is_valid(stream) || !anyInvalidScalar->value(stream)) {
    return std::move(columns.packed);
  }
  auto invalidStrings = cudf::apply_retention_mask(
      cudf::table_view({strings}), invalid->view(), stream, tempMr);
  auto first =
      cudf::get_element(invalidStrings->view().column(0), 0, stream, tempMr);
  VELOX_USER_FAIL(
      "Unable to parse timestamp value: \"{}\", expected format is "
      "(YYYY-MM-DD HH:MM:SS[.MS])",
      static_cast<const cudf::string_scalar*>(first.get())->to_string(stream));
}

void FromIso8601TimestampFunction::checkDeviceErrors(bool wait) const {
  const auto status =
      wait ? std::optional<int32_t>(errorFlag_->wait()) : errorFlag_->poll();
  if (!status.has_value() || *status == 0 || !lenient_ || warned_) {
    return;
  }
  // Once per driver: the NULL is the documented lenient result, and the
  // data's malformed strings are worth one line in the log, not one per batch.
  warned_ = true;
  LOG(WARNING)
      << "from_iso8601_timestamp: a string spelled no ISO 8601 timestamp and "
         "gave NULL on the GPU";
}

} // namespace facebook::velox::cudf_velox::prestosql
