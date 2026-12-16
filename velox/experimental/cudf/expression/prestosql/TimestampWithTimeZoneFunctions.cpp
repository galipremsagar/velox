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

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/expression/AstUtils.h"
#include "velox/experimental/cudf/expression/prestosql/DateTimeArithmeticFunctions.h"
#include "velox/experimental/cudf/expression/prestosql/TimestampWithTimeZoneFunctions.h"
#include "velox/experimental/cudf/expression/prestosql/UnixtimeFunctions.h"

#include "velox/common/base/Exceptions.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
#include "velox/type/tz/TimeZoneMap.h"
#include "velox/vector/SimpleVector.h"

#include "velox/external/date/date.h"
#include "velox/external/tzdb/time_zone.h"

#include <cudf/binaryop.hpp>
#include <cudf/scalar/scalar.hpp>

#include <cuda_runtime.h>

#include <chrono>
#include <mutex>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>

#include <algorithm>
#include <array>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace facebook::velox::cudf_velox::prestosql {
namespace {

constexpr cudf::data_type kInt64{cudf::type_id::INT64};

// A cuDF timestamp unit with its scale to the millisecond; one of the two
// factors is 1. A TIMESTAMP_DAYS column, which a reader stores at day
// resolution, is widened to seconds first, as its ticks are 32 bits wide.
struct TimestampUnitScale {
  cudf::type_id type;
  int64_t ticksPerMilli;
  int64_t millisPerTick;
};

constexpr std::array<TimestampUnitScale, 4> kTimestampUnitScales{{
    {cudf::type_id::TIMESTAMP_SECONDS, 1, 1'000},
    {cudf::type_id::TIMESTAMP_MILLISECONDS, 1, 1},
    {cudf::type_id::TIMESTAMP_MICROSECONDS, 1'000, 1},
    {cudf::type_id::TIMESTAMP_NANOSECONDS, 1'000'000, 1},
}};

// Position of a cuDF timestamp type in kTimestampUnitScales.
size_t unitIndex(cudf::data_type type) {
  const auto unit = std::ranges::find(
      kTimestampUnitScales, type.id(), &TimestampUnitScale::type);
  VELOX_CHECK(
      unit != kTimestampUnitScales.end(),
      "Unsupported cuDF timestamp type: {}",
      static_cast<int32_t>(type.id()));
  return std::ranges::distance(kTimestampUnitScales.begin(), unit);
}

// The kernels, aot::timestampToTimestampWithTimeZone() and aot::atTimezone()
// of AotFunctionKernels.cu (patch 39), spell out the layout of the packed
// value, which the constants of TimestampWithTimeZoneType.h fix.
static_assert(kMillisShift == 12);
static_assert(kTimezoneMask == 4'095);
static_assert(kMaxMillisUtc == 2'251'799'813'685'247LL);
static_assert(kMinMillisUtc == -kMaxMillisUtc - 1);

// The cast repeats pack(Timestamp::toMillis(), 0) in
// TimestampWithTimeZoneType.h over the ticks of a timestamp column: the
// millisecond floors toward minus infinity, a millisecond outside the packed
// range is the overflow pack() raises, and the key of UTC is 0. at_timezone
// repeats pack(unpackMillisUtc(value), zoneKey): the low 12 bits take the key.
// Both bodies are in AotFunctionKernels.cu.

} // namespace

bool TimestampToTimestampWithTimeZoneCastFunction::canEvaluate(
    const core::TypedExprPtr& expr) {
  if (!expr->isCastKind() || expr->inputs().size() != 1 ||
      !isTimestampWithTimeZoneType(expr->type())) {
    return false;
  }
  // A TRY_CAST gives NULL for the millisecond the cast fails on.
  if (expr->asUnchecked<core::CastTypedExpr>()->isTryCast()) {
    return false;
  }
  const auto& input = expr->inputs()[0];
  // Patch 69: a DATE too (midnight UTC; the session gate keeps a non-UTC
  // session on the CPU, where midnight is the session zone's).
  return !input->isConstantKind() &&
      (input->type()->isTimestamp() || input->type()->isDate());
}

TimestampToTimestampWithTimeZoneCastFunction::
    TimestampToTimestampWithTimeZoneCastFunction(
        const core::TypedExprPtr& expr) {
  VELOX_CHECK(
      canEvaluate(expr),
      "cast expression cannot be evaluated by "
      "prestosql::TimestampToTimestampWithTimeZoneCastFunction");
  // Patch 39: zeroed and synchronized once here, on this thread's default
  // stream, as the scalars these constructors built were.
  errorFlag_ = std::make_unique<aot::DeviceErrorFlag>(
      getDefaultStreamForCurrentThread(), get_temp_mr());
}

ColumnOrView TimestampToTimestampWithTimeZoneCastFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  auto input = asView(inputColumns[0]);
  // A timestamp column that a reader produced can carry a unit other than the
  // configured one, so the scale follows the column.
  std::unique_ptr<cudf::column> seconds;
  if (input.type().id() == cudf::type_id::TIMESTAMP_DAYS) {
    seconds = cudf::cast(
        input,
        cudf::data_type{cudf::type_id::TIMESTAMP_SECONDS},
        stream,
        get_temp_mr());
    input = seconds->view();
  }
  const auto& scale = kTimestampUnitScales[unitIndex(input.type())];
  // Patch 39: one precompiled kernel. A millisecond outside the packed range,
  // the kernel's only error, sets errorFlag_, which checkDeviceErrors() turns
  // into the user error once the batch is done; nothing waits here.
  auto result = aot::timestampToTimestampWithTimeZone(
      cudf::bit_cast(input, kInt64),
      scale.ticksPerMilli,
      scale.millisPerTick,
      errorFlag_->data(),
      stream,
      mr);
  errorFlag_->recordAfterLaunch(stream);
  return result;
}

void TimestampToTimestampWithTimeZoneCastFunction::checkDeviceErrors(
    bool wait) const {
  const auto status =
      wait ? std::optional<int32_t>(errorFlag_->wait()) : errorFlag_->poll();
  if (status.has_value() && *status != 0) {
    VELOX_USER_FAIL(
        "TimestampWithTimeZone overflow: a TIMESTAMP past the range of "
        "TIMESTAMP WITH TIME ZONE");
  }
}

bool AtTimezoneFunction::canEvaluate(const core::TypedExprPtr& expr) {
  if (expr->inputs().size() != 2 ||
      !isTimestampWithTimeZoneType(expr->type())) {
    return false;
  }
  const auto& value = expr->inputs()[0];
  if (value->isConstantKind() || !isTimestampWithTimeZoneType(value->type())) {
    return false;
  }
  const auto zone = constantVarcharValue(expr->inputs()[1]);
  return zone.has_value() &&
      tz::getTimeZoneID(
          std::string_view(zone->data(), zone->size()),
          /*failOnError=*/false) >= 0;
}

AtTimezoneFunction::AtTimezoneFunction(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* /*pool*/) {
  VELOX_CHECK(
      canEvaluate(expr),
      "at_timezone expression cannot be evaluated by "
      "prestosql::AtTimezoneFunction");
  const auto zone = *constantVarcharValue(expr->inputs()[1]);
  timeZoneKey_ = tz::getTimeZoneID(std::string_view(zone.data(), zone.size())) &
      kTimezoneMask;
}

ColumnOrView AtTimezoneFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  const auto input = asView(inputColumns[0]);
  VELOX_CHECK(
      input.type() == kInt64,
      "at_timezone expects the packed INT64 of TIMESTAMP WITH TIME ZONE");
  // Patch 39: one precompiled kernel, no JIT dispatch and no wait.
  return aot::atTimezone(input, timeZoneKey_, stream, mr);
}

// Patch 60: the host-built transition tables; see ZoneTransitions in the
// header. The device copies are never freed: freeing them at process exit
// would race the CUDA context's teardown, and they are 10 MB at most.
namespace {

struct ZoneTransitionsHost {
  std::vector<int32_t> keyStart;
  std::vector<int64_t> beginSeconds;
  std::vector<int32_t> offsetSeconds;
};

ZoneTransitionsHost buildZoneTransitionsHost() {
  // 1800-01-01 and 2300-01-01 in seconds since the epoch.
  constexpr int64_t kFirstSecond = -5'364'662'400LL;
  constexpr int64_t kLastSecond = 10'413'792'000LL;
  constexpr int32_t kNumKeys = kTimezoneMask + 1;
  ZoneTransitionsHost host;
  host.keyStart.reserve(kNumKeys + 1);
  for (int32_t key = 0; key < kNumKeys; ++key) {
    host.keyStart.push_back(static_cast<int32_t>(host.beginSeconds.size()));
    const tz::TimeZone* zone =
        tz::locateZone(static_cast<int16_t>(key), /*failOnError=*/false);
    if (zone == nullptr) {
      continue;
    }
    if (const auto offset = zone->offset()) {
      host.beginSeconds.push_back(kFirstSecond);
      host.offsetSeconds.push_back(static_cast<int32_t>(
          std::chrono::duration_cast<std::chrono::seconds>(*offset).count()));
      continue;
    }
    const auto* tz = zone->tz();
    if (tz == nullptr) {
      continue;
    }
    try {
      int64_t second = kFirstSecond;
      while (true) {
        const auto info =
            tz->get_info(date::sys_seconds{std::chrono::seconds{second}});
        const auto offset = static_cast<int32_t>(info.offset.count());
        // The first period is anchored at kFirstSecond; a period whose offset
        // repeats the previous one is merged into it.
        if (host.beginSeconds.size() ==
                static_cast<size_t>(host.keyStart.back()) ||
            host.offsetSeconds.back() != offset) {
          host.beginSeconds.push_back(
              host.beginSeconds.size() ==
                      static_cast<size_t>(host.keyStart.back())
                  ? kFirstSecond
                  : info.begin.time_since_epoch().count());
          host.offsetSeconds.push_back(offset);
        }
        if (info.end == date::sys_seconds::max()) {
          break;
        }
        second = info.end.time_since_epoch().count();
        if (second >= kLastSecond) {
          break;
        }
      }
    } catch (const std::exception& e) {
      // A zone the database cannot describe is treated as UTC; the CPU would
      // raise its own error for it.
      LOG(WARNING) << "Time zone key " << key << " (" << zone->name()
                   << ") has no usable transitions: " << e.what();
      host.beginSeconds.resize(host.keyStart.back());
      host.offsetSeconds.resize(host.keyStart.back());
    }
  }
  host.keyStart.push_back(static_cast<int32_t>(host.beginSeconds.size()));
  return host;
}

template <typename T>
T* uploadForever(const std::vector<T>& values) {
  T* device = nullptr;
  const auto bytes = std::max<size_t>(values.size(), 1) * sizeof(T);
  CUDF_CUDA_TRY(cudaMalloc(&device, bytes));
  if (!values.empty()) {
    CUDF_CUDA_TRY(
        cudaMemcpy(device, values.data(), bytes, cudaMemcpyHostToDevice));
  }
  return device;
}

} // namespace

aot::ZoneTransitionsView ZoneTransitions::get() {
  static aot::ZoneTransitionsView view = [] {
    const auto host = buildZoneTransitionsHost();
    return aot::ZoneTransitionsView{
        uploadForever(host.keyStart),
        uploadForever(host.beginSeconds),
        uploadForever(host.offsetSeconds),
        static_cast<int32_t>(host.keyStart.size()) - 1};
  }();
  return view;
}

bool CastFromTimestampWithTimeZoneFunction::canEvaluate(
    const core::TypedExprPtr& expr) {
  if (!expr->isCastKind() || expr->inputs().size() != 1) {
    return false;
  }
  if (expr->asUnchecked<core::CastTypedExpr>()->isTryCast()) {
    return false;
  }
  const auto& input = expr->inputs()[0];
  if (input->isConstantKind() || !isTimestampWithTimeZoneType(input->type())) {
    return false;
  }
  const auto& type = expr->type();
  return (type->isTimestamp() && type->equivalent(*TIMESTAMP())) ||
      type->isDate();
}

CastFromTimestampWithTimeZoneFunction::CastFromTimestampWithTimeZoneFunction(
    const core::TypedExprPtr& expr) {
  VELOX_CHECK(
      canEvaluate(expr),
      "cast expression cannot be evaluated by "
      "prestosql::CastFromTimestampWithTimeZoneFunction");
  target_ = expr->type()->isDate()
      ? aot::TimestampWithTimeZoneCastTarget::kDate
      : aot::TimestampWithTimeZoneCastTarget::kTimestamp;
  timestampType_ = veloxToCudfDataType(TIMESTAMP());
  const auto& scale = kTimestampUnitScales[unitIndex(timestampType_)];
  ticksPerMilli_ = scale.ticksPerMilli;
  millisPerTick_ = scale.millisPerTick;
  errorFlag_ = std::make_unique<aot::DeviceErrorFlag>(
      getDefaultStreamForCurrentThread(), get_temp_mr());
  // Build the tables before the first batch, off the hot path.
  ZoneTransitions::get();
}

ColumnOrView CastFromTimestampWithTimeZoneFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  const auto input = asView(inputColumns[0]);
  VELOX_CHECK(
      input.type() == kInt64,
      "The cast from TIMESTAMP WITH TIME ZONE expects the packed INT64");
  auto result = aot::castTimestampWithTimeZone(
      input,
      ZoneTransitions::get(),
      target_,
      timestampType_,
      ticksPerMilli_,
      millisPerTick_,
      errorFlag_->data(),
      stream,
      mr);
  errorFlag_->recordAfterLaunch(stream);
  return result;
}

void CastFromTimestampWithTimeZoneFunction::checkDeviceErrors(
    bool wait) const {
  const auto status =
      wait ? std::optional<int32_t>(errorFlag_->wait()) : errorFlag_->poll();
  if (status.has_value() && *status != 0) {
    VELOX_USER_FAIL(
        "The local time of a TIMESTAMP WITH TIME ZONE is out of range for "
        "the cuDF timestamp unit set by {}",
        CudfConfig::kCudfTimestampUnit);
  }
}

bool TimestampWithTimeZoneCompareFunction::isComparisonName(
    std::string_view name) {
  return name == "eq" || name == "neq" || name == "lt" || name == "lte" ||
      name == "gt" || name == "gte" || name == "equalto" ||
      name == "notequalto" || name == "lessthan" ||
      name == "lessthanorequal" || name == "greaterthan" ||
      name == "greaterthanorequal";
}

bool TimestampWithTimeZoneCompareFunction::canEvaluate(
    const core::TypedExprPtr& expr) {
  if (expr->inputs().size() != 2 || !expr->type()->isBoolean()) {
    return false;
  }
  int constants = 0;
  for (const auto& input : expr->inputs()) {
    if (!isTimestampWithTimeZoneType(input->type())) {
      return false;
    }
    if (input->isConstantKind()) {
      ++constants;
    }
  }
  return constants <= 1;
}

namespace {

std::optional<int64_t> packedConstantValue(const core::TypedExprPtr& expr) {
  const auto* constant = expr->asUnchecked<core::ConstantTypedExpr>();
  if (constant->hasValueVector()) {
    const auto& vector = constant->valueVector();
    if (vector->isNullAt(0)) {
      return std::nullopt;
    }
    return vector->as<SimpleVector<int64_t>>()->valueAt(0);
  }
  if (constant->value().isNull()) {
    return std::nullopt;
  }
  return constant->value().value<TypeKind::BIGINT>();
}

cudf::binary_operator comparisonOperator(std::string_view name) {
  if (name == "eq" || name == "equalto") {
    return cudf::binary_operator::EQUAL;
  }
  if (name == "neq" || name == "notequalto") {
    return cudf::binary_operator::NOT_EQUAL;
  }
  if (name == "lt" || name == "lessthan") {
    return cudf::binary_operator::LESS;
  }
  if (name == "lte" || name == "lessthanorequal") {
    return cudf::binary_operator::LESS_EQUAL;
  }
  if (name == "gt" || name == "greaterthan") {
    return cudf::binary_operator::GREATER;
  }
  VELOX_CHECK(
      name == "gte" || name == "greaterthanorequal",
      "Not a comparison of TIMESTAMP WITH TIME ZONE: {}",
      name);
  return cudf::binary_operator::GREATER_EQUAL;
}

} // namespace

TimestampWithTimeZoneCompareFunction::TimestampWithTimeZoneCompareFunction(
    const core::TypedExprPtr& expr,
    std::string_view name,
    memory::MemoryPool* /*pool*/)
    : op_(comparisonOperator(name)) {
  VELOX_CHECK(
      canEvaluate(expr),
      "comparison cannot be evaluated by "
      "prestosql::TimestampWithTimeZoneCompareFunction");
  for (size_t i = 0; i < 2; ++i) {
    const auto& input = expr->inputs()[i];
    if (input->isConstantKind()) {
      constantOnLeft_ = i == 0;
      if (const auto packed = packedConstantValue(input)) {
        constantMillis_ = unpackMillisUtc(*packed);
      } else {
        // A null constant: the comparison is null for every row, which a
        // null scalar gives.
        constantMillis_ = std::nullopt;
      }
      hasConstant_ = true;
    }
  }
}

ColumnOrView TimestampWithTimeZoneCompareFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  const auto boolType = cudf::data_type{cudf::type_id::BOOL8};
  auto tempMr = get_temp_mr();
  if (!hasConstant_) {
    auto lhs = aot::unpackMillisUtc(asView(inputColumns[0]), stream, tempMr);
    auto rhs = aot::unpackMillisUtc(asView(inputColumns[1]), stream, tempMr);
    return cudf::binary_operation(
        lhs->view(), rhs->view(), op_, boolType, stream, mr);
  }
  auto column = aot::unpackMillisUtc(asView(inputColumns[0]), stream, tempMr);
  cudf::numeric_scalar<int64_t> scalar(
      constantMillis_.value_or(0), constantMillis_.has_value(), stream, tempMr);
  if (constantOnLeft_) {
    return cudf::binary_operation(
        scalar, column->view(), op_, boolType, stream, mr);
  }
  return cudf::binary_operation(
      column->view(), scalar, op_, boolType, stream, mr);
}

bool TimestampWithTimeZoneBetweenFunction::canEvaluate(
    const core::TypedExprPtr& expr) {
  if (expr->inputs().size() != 3 || !expr->type()->isBoolean()) {
    return false;
  }
  for (const auto& input : expr->inputs()) {
    if (!isTimestampWithTimeZoneType(input->type())) {
      return false;
    }
  }
  return !expr->inputs()[0]->isConstantKind();
}

TimestampWithTimeZoneBetweenFunction::TimestampWithTimeZoneBetweenFunction(
    const core::TypedExprPtr& expr) {
  VELOX_CHECK(
      canEvaluate(expr),
      "between cannot be evaluated by "
      "prestosql::TimestampWithTimeZoneBetweenFunction");
  const auto boundOf = [](const core::TypedExprPtr& input) {
    Bound bound;
    if (input->isConstantKind()) {
      bound.isConstant = true;
      if (const auto packed = packedConstantValue(input)) {
        bound.constantMillis = unpackMillisUtc(*packed);
      }
    }
    return bound;
  };
  lower_ = boundOf(expr->inputs()[1]);
  upper_ = boundOf(expr->inputs()[2]);
}

ColumnOrView TimestampWithTimeZoneBetweenFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  const auto boolType = cudf::data_type{cudf::type_id::BOOL8};
  auto tempMr = get_temp_mr();
  // The constant bounds are not among the inputs: the value comes first, then
  // the column bounds in order.
  size_t slot = 0;
  auto value = aot::unpackMillisUtc(asView(inputColumns[slot++]), stream, tempMr);
  const auto compare = [&](const Bound& bound, cudf::binary_operator op) {
    if (!bound.isConstant) {
      auto millis =
          aot::unpackMillisUtc(asView(inputColumns[slot++]), stream, tempMr);
      return cudf::binary_operation(
          value->view(), millis->view(), op, boolType, stream, tempMr);
    }
    cudf::numeric_scalar<int64_t> scalar(
        bound.constantMillis.value_or(0),
        bound.constantMillis.has_value(),
        stream,
        tempMr);
    return cudf::binary_operation(
        value->view(), scalar, op, boolType, stream, tempMr);
  };
  auto atLeast = compare(lower_, cudf::binary_operator::GREATER_EQUAL);
  auto atMost = compare(upper_, cudf::binary_operator::LESS_EQUAL);
  return cudf::binary_operation(
      atLeast->view(),
      atMost->view(),
      cudf::binary_operator::LOGICAL_AND,
      boolType,
      stream,
      mr);
}

bool isTimestampWithTimeZoneCallSupported(const core::TypedExprPtr& expr) {
  if (!expr->isCallKind()) {
    return false;
  }
  const auto& name = expr->asUnchecked<core::CallTypedExpr>()->name();
  const auto& inputs = expr->inputs();
  // The special forms carry no prefix.
  if (name == "is_null" || name == "isnotnull") {
    return inputs.size() == 1;
  }
  if (name == "if" || name == "switch") {
    if ((inputs.size() != 2 && inputs.size() != 3) ||
        !isTimestampWithTimeZoneType(expr->type()) ||
        !inputs[0]->type()->isBoolean()) {
      return false;
    }
    for (size_t i = 1; i < inputs.size(); ++i) {
      if (!isTimestampWithTimeZoneType(inputs[i]->type())) {
        return false;
      }
    }
    return true;
  }
  if (name == "coalesce") {
    if (!isTimestampWithTimeZoneType(expr->type())) {
      return false;
    }
    for (const auto& input : inputs) {
      if (!isTimestampWithTimeZoneType(input->type())) {
        return false;
      }
    }
    return true;
  }
  const auto& prefix = CudfConfig::getInstance().functionNamePrefix;
  if (name.size() < prefix.size() ||
      name.compare(0, prefix.size(), prefix) != 0) {
    return false;
  }
  const std::string_view base = std::string_view(name).substr(prefix.size());
  if (base == "to_unixtime") {
    return ToUnixtimeFunction::canEvaluate(expr);
  }
  if (base == "date_diff") {
    return DateDiffFunction::canEvaluate(expr);
  }
  if (base == "plus" || base == "minus") {
    return TemporalIntervalFunction::canEvaluate(expr);
  }
  if (base == "between") {
    return TimestampWithTimeZoneBetweenFunction::canEvaluate(expr);
  }
  return false;
}

bool isUtcSessionTimeZone(std::string_view name) {
  // getSessionTimeZone() in velox/functions/lib/TimeUtils.h reads an empty
  // name as the zone with key 0, UTC.
  return name.empty() || tz::getTimeZoneID(name, /*failOnError=*/false) == 0;
}

bool containsTimestampWithTimeZone(const TypePtr& type) {
  if (isTimestampWithTimeZoneType(type)) {
    return true;
  }
  for (size_t i = 0; i < type->size(); ++i) {
    if (containsTimestampWithTimeZone(type->childAt(i))) {
      return true;
    }
  }
  return false;
}

} // namespace facebook::velox::cudf_velox::prestosql
