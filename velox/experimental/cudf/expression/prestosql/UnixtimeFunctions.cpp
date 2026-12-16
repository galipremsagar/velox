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

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/AstUtils.h"
#include "velox/experimental/cudf/expression/prestosql/UnixtimeFunctions.h"

#include "velox/common/base/Exceptions.h"

#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
#include "velox/type/tz/TimeZoneMap.h"
#include "velox/vector/SimpleVector.h"

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/column/scalar_column_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>

#include <algorithm>
#include <array>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace facebook::velox::cudf_velox::prestosql {
namespace {

// A cuDF timestamp unit, with the spelling cudf.timestamp_unit takes for it.
struct TimestampUnit {
  cudf::type_id type;
  int64_t ticksPerSecond;
  std::string_view name;
};

constexpr std::array<TimestampUnit, 4> kTimestampUnits{{
    {cudf::type_id::TIMESTAMP_SECONDS, 1, "s"},
    {cudf::type_id::TIMESTAMP_MILLISECONDS, 1'000, "ms"},
    {cudf::type_id::TIMESTAMP_MICROSECONDS, 1'000'000, "us"},
    {cudf::type_id::TIMESTAMP_NANOSECONDS, 1'000'000'000, "ns"},
}};

// Position of a cuDF timestamp type in kTimestampUnits.
size_t unitIndex(cudf::data_type type) {
  const auto unit =
      std::ranges::find(kTimestampUnits, type.id(), &TimestampUnit::type);
  VELOX_CHECK(
      unit != kTimestampUnits.end(),
      "Unsupported cuDF timestamp type: {}",
      static_cast<int32_t>(type.id()));
  return std::ranges::distance(kTimestampUnits.begin(), unit);
}

std::unique_ptr<cudf::numeric_scalar<int64_t>> makeTicksPerSecondScalar(
    int64_t ticksPerSecond) {
  return std::unique_ptr<cudf::numeric_scalar<int64_t>>(
      static_cast<cudf::numeric_scalar<int64_t>*>(
          makeScalarFromValue<int64_t>(BIGINT(), ticksPerSecond, false)
              .release()));
}

// Runs a CUDA UDF of the form f(out, value, ticksPerSecond) over one column,
// with the tick count of one second broadcast as the second argument.
std::unique_ptr<cudf::column> transformWithTicksPerSecond(
    std::string_view udf,
    cudf::column_view input,
    const cudf::numeric_scalar<int64_t>& ticksPerSecond,
    cudf::data_type outputType,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  const cudf::column_view ticksPerSecondView{
      cudf::data_type{cudf::type_id::INT64},
      /*size=*/1,
      ticksPerSecond.data(),
      /*null_mask=*/nullptr,
      /*null_count=*/0};
  const cudf::transform_input transformInputs[] = {
      input,
      cudf::scalar_column_view(ticksPerSecondView),
  };
  const cudf::transform_output transformOutputs[] = {{
      outputType,
      cudf::output_nullability::PRESERVE,
  }};
  auto transformed = cudf::transform(
      std::string{udf},
      cudf::udf_source_type::CUDA,
      cudf::null_aware::NO,
      std::nullopt,
      transformInputs,
      transformOutputs,
      {},
      std::nullopt,
      stream,
      mr);
  return std::move(transformed->release().front());
}

// from_unixtime is the precompiled kernel aot::fromUnixtime() of
// AotFunctionKernels.cu (patch 39), which repeats fromUnixtime() in
// velox/functions/prestosql/DateTimeImpl.h and scales its millisecond result to
// the unit.
// TODO: Reuse fromUnixtime() and toUnixtime() from a compiled kernel once
// DateTimeImpl.h builds under nvcc (#17266), and drop these copies.

// Repeats toUnixtime() in velox/functions/prestosql/DateTimeImpl.h: the floor
// of the seconds plus the non-negative nanoseconds, added as doubles in that
// order so the result agrees with the CPU to the last bit.
constexpr std::string_view kToUnixtimeUdf = R"***(
__device__ void velox_to_unixtime(
    double* out, int64_t ticks, int64_t ticksPerSecond) {
  int64_t seconds = ticks / ticksPerSecond;
  int64_t subSecondTicks = ticks % ticksPerSecond;
  if (subSecondTicks < 0) {
    subSecondTicks += ticksPerSecond;
    seconds -= 1;
  }
  const int64_t nanos = subSecondTicks * (1'000'000'000LL / ticksPerSecond);
  double result = static_cast<double>(seconds);
  result += static_cast<double>(nanos) / 1'000'000'000.0;
  *out = result;
}
)***";

} // namespace

// Patch 128: see UnixtimeFunctions.h. FromUnixtimeRow (AotFunctionKernels.cu)
// flags a millisecond past kMaxMillis / ticksPerMilli, the whole of INT64 in
// the milliseconds unit, and the seconds unit keeps the floor of the
// millisecond and never flags; the bound is that limit in whole seconds.
std::optional<int64_t> FromUnixtimeFunction::maxSecondsForUnit(
    cudf::type_id unit) {
  const int64_t ticksPerSecond =
      kTimestampUnits[unitIndex(cudf::data_type{unit})].ticksPerSecond;
  if (ticksPerSecond <= 1'000) {
    return std::nullopt;
  }
  const int64_t ticksPerMilli = ticksPerSecond / 1'000;
  return (std::numeric_limits<int64_t>::max() / ticksPerMilli) / 1'000;
}

namespace {

std::optional<int64_t> constantBigintValue(const core::TypedExprPtr& expr) {
  if (expr == nullptr || !expr->isConstantKind() ||
      !expr->type()->isBigint()) {
    return std::nullopt;
  }
  const auto* constExpr = expr->asUnchecked<core::ConstantTypedExpr>();
  if (constExpr->hasValueVector()) {
    const auto& vector = constExpr->valueVector();
    if (vector->isNullAt(0)) {
      return std::nullopt;
    }
    return vector->as<SimpleVector<int64_t>>()->valueAt(0);
  }
  if (constExpr->value().isNull()) {
    return std::nullopt;
  }
  return constExpr->value().value<int64_t>();
}

// Patch 69: the zone key of a from_unixtime call's constant zone arguments
// (a zone name, or hours and minutes of a fixed offset), as the CPU resolves
// them; nullopt when they are not constant or name no zone.
std::optional<int16_t> constantZoneKey(const core::TypedExprPtr& expr) {
  const auto& inputs = expr->inputs();
  if (inputs.size() == 2) {
    const auto zone = constantVarcharValue(inputs[1]);
    if (!zone.has_value()) {
      return std::nullopt;
    }
    const auto key = tz::getTimeZoneID(
        std::string_view(zone->data(), zone->size()), /*failOnError=*/false);
    return key >= 0 ? std::optional<int16_t>(key) : std::nullopt;
  }
  if (inputs.size() == 3) {
    const auto hours = constantBigintValue(inputs[1]);
    const auto minutes = constantBigintValue(inputs[2]);
    if (!hours.has_value() || !minutes.has_value()) {
      return std::nullopt;
    }
    try {
      return tz::getTimeZoneID(
          static_cast<int32_t>(*hours * 60 + *minutes));
    } catch (const std::exception&) {
      return std::nullopt;
    }
  }
  return std::nullopt;
}

} // namespace

bool FromUnixtimeFunction::canEvaluate(const core::TypedExprPtr& expr) {
  const auto& inputs = expr->inputs();
  if (inputs.empty() || inputs[0]->isConstantKind() ||
      !inputs[0]->type()->isDouble()) {
    return false;
  }
  if (inputs.size() == 1) {
    return expr->type()->isTimestamp();
  }
  return isTimestampWithTimeZoneType(expr->type()) &&
      constantZoneKey(expr).has_value();
}

FromUnixtimeFunction::FromUnixtimeFunction(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* /*pool*/) {
  VELOX_CHECK(
      canEvaluate(expr),
      "from_unixtime expression cannot be evaluated by "
      "prestosql::FromUnixtimeFunction");
  zoned_ = isTimestampWithTimeZoneType(expr->type());
  if (zoned_) {
    // The packed value holds milliseconds: the kernel writes them directly.
    timestampType_ = cudf::data_type{cudf::type_id::TIMESTAMP_MILLISECONDS};
    timeZoneKey_ = static_cast<int64_t>(*constantZoneKey(expr)) & kTimezoneMask;
  } else {
    timestampType_ = veloxToCudfDataType(expr->type());
  }
  ticksPerSecond_ = kTimestampUnits[unitIndex(timestampType_)].ticksPerSecond;
  // Patch 39: zeroed and synchronized once here, on this thread's default
  // stream, as the scalars of these constructors are.
  errorFlag_ = std::make_unique<aot::DeviceErrorFlag>(
      getDefaultStreamForCurrentThread(), get_temp_mr());
}

ColumnOrView FromUnixtimeFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  // Patch 39: one precompiled kernel. A millisecond outside the range of the
  // unit, the kernel's only error, sets errorFlag_, which checkDeviceErrors()
  // turns into the user error once the batch is done; nothing waits here.
  auto ticks = aot::fromUnixtime(
      asView(inputColumns[0]), ticksPerSecond_, errorFlag_->data(), stream, mr);
  errorFlag_->recordAfterLaunch(stream);
  if (zoned_) {
    // Patch 69: pack(millis, zoneKey) = millis << kMillisShift | key, the
    // TIMESTAMP WITH TIME ZONE the CPU gives for the zone.
    const auto int64 = cudf::data_type{cudf::type_id::INT64};
    cudf::numeric_scalar<int64_t> shift(
        kMillisShift, /*is_valid=*/true, stream, get_temp_mr());
    auto packed = cudf::binary_operation(
        ticks->view(),
        shift,
        cudf::binary_operator::SHIFT_LEFT,
        int64,
        stream,
        timeZoneKey_ == 0 ? mr : get_temp_mr());
    if (timeZoneKey_ == 0) {
      return packed;
    }
    cudf::numeric_scalar<int64_t> key(
        timeZoneKey_, /*is_valid=*/true, stream, get_temp_mr());
    return cudf::binary_operation(
        packed->view(), key, cudf::binary_operator::BITWISE_OR, int64, stream, mr);
  }
  // The kernel writes the ticks of timestampType_, so the timestamp column
  // takes over the INT64 buffers as they are.
  const auto numRows = ticks->size();
  const auto nullCount = ticks->null_count();
  auto contents = ticks->release();
  return std::make_unique<cudf::column>(
      timestampType_,
      numRows,
      std::move(*contents.data),
      std::move(*contents.null_mask),
      nullCount);
}

void FromUnixtimeFunction::checkDeviceErrors(bool wait) const {
  const auto status =
      wait ? std::optional<int32_t>(errorFlag_->wait()) : errorFlag_->poll();
  if (status.has_value() && *status != 0) {
    VELOX_USER_FAIL(
        "from_unixtime result is out of range for the cuDF timestamp unit "
        "set by {}: {}",
        CudfConfig::kCudfTimestampUnit,
        kTimestampUnits[unitIndex(timestampType_)].name);
  }
}

bool ToUnixtimeFunction::canEvaluate(const core::TypedExprPtr& expr) {
  if (expr->inputs().size() != 1 || !expr->type()->isDouble()) {
    return false;
  }
  const auto& input = expr->inputs()[0];
  // Patch 98-datetime: the TIMESTAMP WITH TIME ZONE form too.
  return !input->isConstantKind() &&
      (input->type()->isTimestamp() ||
       isTimestampWithTimeZoneType(input->type()));
}

ToUnixtimeFunction::ToUnixtimeFunction(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* /*pool*/) {
  VELOX_CHECK(
      canEvaluate(expr),
      "to_unixtime expression cannot be evaluated by "
      "prestosql::ToUnixtimeFunction");
  zoned_ = isTimestampWithTimeZoneType(expr->inputs()[0]->type());
  for (size_t unit = 0; unit < kTimestampUnits.size(); ++unit) {
    ticksPerSecond_[unit] =
        makeTicksPerSecondScalar(kTimestampUnits[unit].ticksPerSecond);
  }
}

ColumnOrView ToUnixtimeFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  const auto input = asView(inputColumns[0]);
  if (zoned_) {
    // Patch 98-datetime: (double)unpackMillisUtc(value) / 1000, the one
    // division the CPU performs, so the result agrees to the last bit.
    VELOX_CHECK(
        input.type().id() == cudf::type_id::INT64,
        "to_unixtime expects the packed INT64 of TIMESTAMP WITH TIME ZONE");
    auto tempMr = get_temp_mr();
    auto millis = aot::unpackMillisUtc(input, stream, tempMr);
    auto seconds = cudf::cast(
        millis->view(), cudf::data_type{cudf::type_id::FLOAT64}, stream, tempMr);
    cudf::numeric_scalar<double> millisPerSecond(
        1'000.0, /*is_valid=*/true, stream, tempMr);
    return cudf::binary_operation(
        seconds->view(),
        millisPerSecond,
        cudf::binary_operator::DIV,
        cudf::data_type{cudf::type_id::FLOAT64},
        stream,
        mr);
  }
  // A timestamp column that a reader produced can carry a unit other than the
  // configured one, so the tick count of a second follows the column.
  return transformWithTicksPerSecond(
      kToUnixtimeUdf,
      cudf::bit_cast(input, cudf::data_type{cudf::type_id::INT64}),
      *ticksPerSecond_[unitIndex(input.type())],
      cudf::data_type{cudf::type_id::FLOAT64},
      stream,
      mr);
}

} // namespace facebook::velox::cudf_velox::prestosql
