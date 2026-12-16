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

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/AstUtils.h"
#include "velox/experimental/cudf/expression/prestosql/SequenceFunction.h"

#include "velox/type/Timestamp.h"
#include "velox/vector/SimpleVector.h"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/lists/filling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>

#include <fmt/format.h>

namespace facebook::velox::cudf_velox::prestosql {

namespace {

// Velox's default for max_elements_size_in_repeat_and_sequence.
constexpr int64_t kMaxEntries = 10'000;
constexpr int64_t kMillisInDay = 86'400'000;

const cudf::data_type kInt64{cudf::type_id::INT64};
const cudf::data_type kInt32{cudf::type_id::INT32};
const cudf::data_type kBool{cudf::type_id::BOOL8};

bool isPlainBigint(const TypePtr& type) {
  const auto cudfType = tryVeloxToCudfDataType(type);
  return type->kind() == TypeKind::BIGINT && !type->isIntervalDayTime() &&
      cudfType.has_value() && cudfType->id() == cudf::type_id::INT64;
}

// The duration type of a timestamp type's unit, nullopt for a type that is
// not a timestamp. cudf::cast converts between a timestamp and an integer
// only through the duration since the epoch ("Timestamps can be created only
// from duration", cast_ops.cu): a DATE's days and a TIMESTAMP's ticks take
// two casts each way.
std::optional<cudf::data_type> durationTypeOf(cudf::data_type type) {
  switch (type.id()) {
    case cudf::type_id::TIMESTAMP_DAYS:
      return cudf::data_type{cudf::type_id::DURATION_DAYS};
    case cudf::type_id::TIMESTAMP_SECONDS:
      return cudf::data_type{cudf::type_id::DURATION_SECONDS};
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
      return cudf::data_type{cudf::type_id::DURATION_MILLISECONDS};
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
      return cudf::data_type{cudf::type_id::DURATION_MICROSECONDS};
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
      return cudf::data_type{cudf::type_id::DURATION_NANOSECONDS};
    default:
      return std::nullopt;
  }
}

// The value of a non-null constant as the integer its domain computes with:
// a BIGINT as is, a DATE in days, a TIMESTAMP in milliseconds, an INTERVAL
// DAY TO SECOND in milliseconds. Nullopt for a non-constant or a NULL.
std::optional<int64_t> constantSequenceValue(const core::TypedExprPtr& expr) {
  if (!expr->isConstantKind()) {
    return std::nullopt;
  }
  const auto* constExpr = expr->asUnchecked<core::ConstantTypedExpr>();
  const auto kind = constExpr->type()->kind();
  if (constExpr->hasValueVector()) {
    const auto& vector = constExpr->valueVector();
    if (vector->isNullAt(0)) {
      return std::nullopt;
    }
    switch (kind) {
      case TypeKind::BIGINT:
        return vector->as<SimpleVector<int64_t>>()->valueAt(0);
      case TypeKind::INTEGER:
        return vector->as<SimpleVector<int32_t>>()->valueAt(0);
      case TypeKind::TIMESTAMP:
        return vector->as<SimpleVector<Timestamp>>()->valueAt(0).toMillis();
      default:
        return std::nullopt;
    }
  }
  const auto& value = constExpr->value();
  if (value.isNull()) {
    return std::nullopt;
  }
  switch (kind) {
    case TypeKind::BIGINT:
      return value.value<TypeKind::BIGINT>();
    case TypeKind::INTEGER:
      return value.value<TypeKind::INTEGER>();
    case TypeKind::TIMESTAMP:
      return value.value<TypeKind::TIMESTAMP>().toMillis();
    default:
      return std::nullopt;
  }
}

} // namespace

bool SequenceFunction::canEvaluate(const core::TypedExprPtr& expr) {
  const auto& inputs = expr->inputs();
  if ((inputs.size() != 2 && inputs.size() != 3) || !expr->type()->isArray()) {
    return false;
  }
  const auto& startType = inputs[0]->type();
  if (!inputs[1]->type()->equivalent(*startType) ||
      !expr->type()->asArray().elementType()->equivalent(*startType)) {
    return false;
  }
  const bool isDate = startType->isDate();
  const bool isTimestamp = startType->isTimestamp();
  if (!isDate && !isTimestamp && !isPlainBigint(startType)) {
    return false;
  }
  if (isTimestamp) {
    // The values are computed in milliseconds, the CPU's unit, so the
    // configured timestamp unit must hold them: TIMESTAMP_SECONDS stays on
    // the CPU rather than failing when the operator is created.
    const auto unit = tryVeloxToCudfDataType(startType);
    if (!unit.has_value() ||
        (unit->id() != cudf::type_id::TIMESTAMP_MILLISECONDS &&
         unit->id() != cudf::type_id::TIMESTAMP_MICROSECONDS &&
         unit->id() != cudf::type_id::TIMESTAMP_NANOSECONDS)) {
      return false;
    }
  }
  if (inputs.size() == 3) {
    const auto& stepType = inputs[2]->type();
    if (isDate || isTimestamp) {
      if (!stepType->isIntervalDayTime()) {
        return false;
      }
    } else if (!isPlainBigint(stepType)) {
      return false;
    }
  } else if (isTimestamp) {
    // sequence(timestamp, timestamp) has no step to take; Velox has no such
    // signature.
    return false;
  }
  // A column sizes the result (two constants fold on the CPU); a NULL
  // constant folds the result to NULL there as well.
  bool hasColumn = false;
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (inputs[i]->isConstantKind()) {
      if (!constantSequenceValue(inputs[i]).has_value()) {
        return false;
      }
    } else if (i < 2) {
      hasColumn = true;
    }
  }
  return hasColumn;
}

SequenceFunction::SequenceFunction(const core::TypedExprPtr& expr)
    : elementType_(
          veloxToCudfDataType(expr->type()->asArray().elementType())) {
  VELOX_CHECK(
      canEvaluate(expr),
      "sequence expression cannot be evaluated by SequenceFunction");
  const auto& inputs = expr->inputs();
  const auto& startType = inputs[0]->type();
  if (startType->isDate()) {
    domain_ = Domain::kDate;
  } else if (startType->isTimestamp()) {
    domain_ = Domain::kTimestamp;
    switch (elementType_.id()) {
      case cudf::type_id::TIMESTAMP_NANOSECONDS:
        ticksPerMilli_ = 1'000'000;
        break;
      case cudf::type_id::TIMESTAMP_MICROSECONDS:
        ticksPerMilli_ = 1'000;
        break;
      case cudf::type_id::TIMESTAMP_MILLISECONDS:
        ticksPerMilli_ = 1;
        break;
      default:
        VELOX_UNSUPPORTED(
            "sequence over a TIMESTAMP held as cuDF type {}",
            static_cast<int32_t>(elementType_.id()));
    }
  } else {
    domain_ = Domain::kBigint;
  }
  constantStart_ = constantSequenceValue(inputs[0]);
  constantStop_ = constantSequenceValue(inputs[1]);
  hasStep_ = inputs.size() == 3;
  if (hasStep_) {
    // An interval's milliseconds; over dates eval() checks the whole days and
    // converts, as the CPU does per row (an input without a valid row raises
    // nothing).
    constantStep_ = constantSequenceValue(inputs[2]);
  }
}

ColumnOrView SequenceFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  auto tempMr = get_temp_mr();
  VELOX_CHECK(!inputColumns.empty(), "sequence takes at least one column");
  const auto numRows = asView(inputColumns[0]).size();

  // The arguments as INT64 columns in the domain's unit, and the rows where
  // every column argument is non-null.
  size_t next = 0;
  std::unique_ptr<cudf::column> valid;
  const auto argument = [&](const std::optional<int64_t>& constant,
                            bool isStep) -> std::unique_ptr<cudf::column> {
    if (constant.has_value()) {
      cudf::numeric_scalar<int64_t> value(*constant, true, stream, tempMr);
      return cudf::make_column_from_scalar(value, numRows, stream, tempMr);
    }
    VELOX_CHECK_LT(next, inputColumns.size(), "sequence: missing a column");
    const auto view = asView(inputColumns[next++]);
    auto isValid = cudf::is_valid(view, stream, tempMr);
    valid = valid == nullptr
        ? std::move(isValid)
        : cudf::binary_operation(
              valid->view(),
              isValid->view(),
              cudf::binary_operator::LOGICAL_AND,
              kBool,
              stream,
              tempMr);
    std::unique_ptr<cudf::column> column;
    if (view.type() == kInt64) {
      column = std::make_unique<cudf::column>(view, stream, tempMr);
    } else if (const auto duration = durationTypeOf(view.type())) {
      // A DATE gives its days, a TIMESTAMP its ticks, read as the duration
      // since the epoch: cudf::cast has no timestamp to integer.
      auto sinceEpoch = cudf::cast(view, *duration, stream, tempMr);
      column = cudf::cast(sinceEpoch->view(), kInt64, stream, tempMr);
    } else {
      column = cudf::cast(view, kInt64, stream, tempMr);
    }
    if (!isStep && domain_ == Domain::kTimestamp && ticksPerMilli_ != 1) {
      // The CPU computes in milliseconds (Timestamp::toMillis, which floors).
      cudf::numeric_scalar<int64_t> ticks(ticksPerMilli_, true, stream, tempMr);
      column = cudf::binary_operation(
          column->view(),
          ticks,
          cudf::binary_operator::FLOOR_DIV,
          kInt64,
          stream,
          tempMr);
    }
    return column;
  };
  auto startRaw = argument(constantStart_, false);
  auto stopRaw = argument(constantStop_, false);
  std::unique_ptr<cudf::column> stepRaw;
  if (hasStep_) {
    stepRaw = argument(constantStep_, true);
  }
  if (valid == nullptr) {
    cudf::numeric_scalar<bool> allValid(true, true, stream, tempMr);
    valid = cudf::make_column_from_scalar(allValid, numRows, stream, tempMr);
  }

  // A row with a NULL argument gives NULL: it takes start = stop = 0 and
  // step 1 through the checks and gets an empty list and a null at the end.
  const auto fill = [&](const cudf::column_view& column, int64_t value) {
    cudf::numeric_scalar<int64_t> filler(value, true, stream, tempMr);
    return cudf::copy_if_else(column, filler, valid->view(), stream, tempMr);
  };
  auto start = fill(startRaw->view(), 0);
  auto stop = fill(stopRaw->view(), 0);
  std::unique_ptr<cudf::column> step;
  if (hasStep_) {
    // Over dates the step (a constant or a column) holds the interval's
    // milliseconds, a whole number of days each; the null rows take one day.
    const bool stepOfMillis = domain_ == Domain::kDate;
    step = fill(stepRaw->view(), stepOfMillis ? kMillisInDay : 1);
    if (stepOfMillis) {
      cudf::numeric_scalar<int64_t> millisInDay(
          kMillisInDay, true, stream, tempMr);
      auto remainder = cudf::binary_operation(
          step->view(),
          millisInDay,
          cudf::binary_operator::MOD,
          kInt64,
          stream,
          tempMr);
      cudf::numeric_scalar<int64_t> noRemainder(0, true, stream, tempMr);
      auto wholeDays = cudf::binary_operation(
          remainder->view(),
          noRemainder,
          cudf::binary_operator::EQUAL,
          kBool,
          stream,
          tempMr);
      checkAllTrue(
          wholeDays->view(),
          "sequence step must be a day interval if start and end values are dates",
          stream,
          tempMr);
      step = cudf::binary_operation(
          step->view(),
          millisInDay,
          cudf::binary_operator::DIV,
          kInt64,
          stream,
          tempMr);
    }
  } else {
    // 1 when stop >= start, else -1.
    auto ascending = cudf::binary_operation(
        stop->view(),
        start->view(),
        cudf::binary_operator::GREATER_EQUAL,
        kBool,
        stream,
        tempMr);
    cudf::numeric_scalar<int64_t> one(1, true, stream, tempMr);
    cudf::numeric_scalar<int64_t> minusOne(-1, true, stream, tempMr);
    step = cudf::copy_if_else(one, minusOne, ascending->view(), stream, tempMr);
  }

  // Velox's checks (checkArguments in velox/functions/lib/Sequence.cpp).
  cudf::numeric_scalar<int64_t> zero(0, true, stream, tempMr);
  auto stepNonZero = cudf::binary_operation(
      step->view(), zero, cudf::binary_operator::NOT_EQUAL, kBool, stream, tempMr);
  checkAllTrue(stepNonZero->view(), "step must not be zero", stream, tempMr);
  auto positiveStep = cudf::binary_operation(
      step->view(), zero, cudf::binary_operator::GREATER, kBool, stream, tempMr);
  auto stopAfterStart = cudf::binary_operation(
      stop->view(),
      start->view(),
      cudf::binary_operator::GREATER_EQUAL,
      kBool,
      stream,
      tempMr);
  auto stopBeforeStart = cudf::binary_operation(
      stop->view(),
      start->view(),
      cudf::binary_operator::LESS_EQUAL,
      kBool,
      stream,
      tempMr);
  auto rightDirection = cudf::copy_if_else(
      stopAfterStart->view(),
      stopBeforeStart->view(),
      positiveStep->view(),
      stream,
      tempMr);
  checkAllTrue(
      rightDirection->view(),
      "sequence stop value should be greater than or equal to start value if "
      "step is greater than zero otherwise stop should be less than or equal to start",
      stream,
      tempMr);
  // (stop - start) / step + 1 entries, computed on UINT64 magnitudes: the
  // direction check gives stop - start the sign of step, so each is its
  // magnitude or its negation modulo 2^64, where INT64 arithmetic would wrap
  // for a span beyond INT64_MAX (the CPU computes in int128, Sequence.cpp) and
  // the + 1 could overflow.
  const cudf::data_type kUint64{cudf::type_id::UINT64};
  cudf::numeric_scalar<uint64_t> zeroU(0, true, stream, tempMr);
  // |value| for a value of the step's sign: itself, or 0 - value for a
  // negative step.
  const auto magnitude = [&](const cudf::column_view& value) {
    auto negated = cudf::binary_operation(
        zeroU, value, cudf::binary_operator::SUB, kUint64, stream, tempMr);
    return cudf::copy_if_else(
        value, negated->view(), positiveStep->view(), stream, tempMr);
  };
  auto startU = cudf::cast(start->view(), kUint64, stream, tempMr);
  auto stopU = cudf::cast(stop->view(), kUint64, stream, tempMr);
  auto stepU = cudf::cast(step->view(), kUint64, stream, tempMr);
  auto spanU = cudf::binary_operation(
      stopU->view(),
      startU->view(),
      cudf::binary_operator::SUB,
      kUint64,
      stream,
      tempMr);
  auto span = magnitude(spanU->view());
  auto stepMagnitude = magnitude(stepU->view());
  auto quotientU = cudf::binary_operation(
      span->view(),
      stepMagnitude->view(),
      cudf::binary_operator::DIV,
      kUint64,
      stream,
      tempMr);
  // quotient + 1 <= kMaxEntries, checked before the quotient returns to INT64.
  cudf::numeric_scalar<uint64_t> maxQuotient(
      static_cast<uint64_t>(kMaxEntries - 1), true, stream, tempMr);
  auto withinLimit = cudf::binary_operation(
      quotientU->view(),
      maxQuotient,
      cudf::binary_operator::LESS_EQUAL,
      kBool,
      stream,
      tempMr);
  checkAllTrue(
      withinLimit->view(),
      fmt::format(
          "result of sequence function must not have more than {} entries",
          kMaxEntries),
      stream,
      tempMr);
  auto quotient = cudf::cast(quotientU->view(), kInt64, stream, tempMr);
  cudf::numeric_scalar<int64_t> one(1, true, stream, tempMr);
  auto count = cudf::binary_operation(
      quotient->view(), one, cudf::binary_operator::ADD, kInt64, stream, tempMr);

  // The sizes as cudf::size_type, 0 for the null rows.
  auto sizes64 = cudf::copy_if_else(count->view(), zero, valid->view(), stream, tempMr);
  auto sizes = cudf::cast(sizes64->view(), kInt32, stream, tempMr);
  // starts and steps must share a type: days fit INT32, the DATE's storage.
  std::unique_ptr<cudf::column> lists;
  if (domain_ == Domain::kDate) {
    auto start32 = cudf::cast(start->view(), kInt32, stream, tempMr);
    auto step32 = cudf::cast(step->view(), kInt32, stream, tempMr);
    lists = cudf::lists::sequences(
        start32->view(), step32->view(), sizes->view(), stream, mr);
  } else {
    lists = cudf::lists::sequences(
        start->view(), step->view(), sizes->view(), stream, mr);
  }

  // The elements in the result's type, and the null rows.
  auto [nullMask, nullCount] = cudf::bools_to_mask(valid->view(), stream, mr);
  const auto listsSize = lists->size();
  auto contents = lists->release();
  VELOX_CHECK_EQ(contents.children.size(), 2, "sequence: not a list column");
  auto child = std::move(contents.children[1]);
  if (domain_ == Domain::kTimestamp && ticksPerMilli_ != 1) {
    cudf::numeric_scalar<int64_t> ticks(ticksPerMilli_, true, stream, tempMr);
    child = cudf::binary_operation(
        child->view(), ticks, cudf::binary_operator::MUL, kInt64, stream, tempMr);
  }
  if (child->view().type() != elementType_) {
    if (const auto duration = durationTypeOf(elementType_)) {
      // The days or ticks become the DATE or TIMESTAMP as the duration since
      // the epoch: cudf::cast creates a timestamp only from one.
      auto sinceEpoch = cudf::cast(child->view(), *duration, stream, tempMr);
      child = cudf::cast(sinceEpoch->view(), elementType_, stream, mr);
    } else {
      child = cudf::cast(child->view(), elementType_, stream, mr);
    }
  }
  return cudf::make_lists_column(
      listsSize,
      std::move(contents.children[0]),
      std::move(child),
      nullCount,
      std::move(*nullMask));
}

} // namespace facebook::velox::cudf_velox::prestosql
