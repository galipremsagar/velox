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
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/Validation.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/AstUtils.h"
#include "velox/experimental/cudf/expression/DateTruncFunction.h"
#include "velox/experimental/cudf/expression/DecimalExpressionKernels.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluatorRegistry.h"
#include "velox/experimental/cudf/expression/InListFunction.h" // Patch 145
#include "velox/experimental/cudf/expression/NullMask.h"
#include "velox/experimental/cudf/expression/prestosql/AotFunctionKernels.h"
#include "velox/experimental/cudf/expression/prestosql/DateTimeFormatFunctions.h"
#include "velox/experimental/cudf/expression/prestosql/FirstMatchCaseExpression.h"
#include "velox/experimental/cudf/expression/prestosql/FromBaseFunction.h"
// Patch 130: the hashing functions' classes and hashingFunctionShape().
#include "velox/experimental/cudf/expression/prestosql/HashFunctions.h"
#include "velox/experimental/cudf/expression/prestosql/Iso8601Functions.h"
#include "velox/experimental/cudf/expression/prestosql/LookupCaseFunction.h"
#include "velox/experimental/cudf/expression/prestosql/MapFunctions.h"
// Patch 131: translateJavaRegex() and planRegexpExtractAll(), the switch-blind
// probes of patch131DeclineReason().
#include "velox/experimental/cudf/expression/prestosql/StringFunctions.h"
#include "velox/experimental/cudf/expression/prestosql/TimestampWithTimeZoneFunctions.h"
#include "velox/experimental/cudf/expression/prestosql/UnixtimeFunctions.h"

#include "velox/common/base/Exceptions.h"
#include "velox/common/memory/Memory.h"
#include "velox/core/QueryCtx.h"
#include "velox/expression/ExprConstants.h"
#include "velox/expression/ExprOptimizer.h"
#include "velox/expression/FunctionSignature.h"
#include "velox/expression/SignatureBinder.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
// Patch 131: FLAGS_experimental_enable_legacy_cast, the CPU's ".0" rule that
// isDoubleToVarcharCastEnabled() reads.
#include "velox/type/Conversions.h"
#include "velox/type/DecimalUtil.h"
#include "velox/type/Time.h"
#include "velox/type/Type.h"
#include "velox/vector/BaseVector.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/ConstantVector.h"

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/datetime.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/hashing.hpp>
#include <cudf/lists/count_elements.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/round.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/strings/attributes.hpp>
#include <cudf/strings/case.hpp>
#include <cudf/strings/combine.hpp>
#include <cudf/strings/contains.hpp>
#include <cudf/strings/convert/convert_datetime.hpp>
#include <cudf/strings/convert/convert_floats.hpp>
#include <cudf/strings/convert/convert_booleans.hpp>
#include <cudf/strings/convert/convert_integers.hpp>
#include <cudf/strings/find.hpp>
#include <cudf/strings/padding.hpp>
#include <cudf/strings/replace.hpp>
#include <cudf/strings/split/split.hpp>
#include <cudf/strings/string_view.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/strings/strip.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/transform.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda/std/chrono>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <map> // Patch 129 (review): the grouped rows of rewrite B
#include <memory>
#include <set> // Patch 129: the distinct set-membership constants
#include <string_view>
#include <utility> // Patch 130: the (argument, result) kind pairs

namespace facebook::velox::cudf_velox {

// Implementation details in anonymous namespace
namespace {

bool decimalScalarIsZero(const cudf::scalar& scalar, cuda::stream_ref stream) {
  if (!scalar.is_valid(stream)) {
    return false;
  }
  if (scalar.type().id() == cudf::type_id::DECIMAL64) {
    auto const& dec =
        static_cast<cudf::fixed_point_scalar<numeric::decimal64> const&>(
            scalar);
    return dec.value(stream) == 0;
  }
  if (scalar.type().id() == cudf::type_id::DECIMAL128) {
    auto const& dec =
        static_cast<cudf::fixed_point_scalar<numeric::decimal128> const&>(
            scalar);
    return dec.value(stream) == 0;
  }
  return false;
}

bool hasDecimalZero(
    const cudf::column_view& col,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  if (col.is_empty()) {
    return false;
  }
  std::unique_ptr<cudf::scalar> zero;
  auto scale = numeric::scale_type{col.type().scale()};
  if (col.type().id() == cudf::type_id::DECIMAL64) {
    zero =
        cudf::make_fixed_point_scalar<numeric::decimal64>(0, scale, stream, mr);
  } else if (col.type().id() == cudf::type_id::DECIMAL128) {
    zero = cudf::make_fixed_point_scalar<numeric::decimal128>(
        0, scale, stream, mr);
  } else {
    return false;
  }

  auto equals = cudf::binary_operation(
      col,
      *zero,
      cudf::binary_operator::EQUAL,
      cudf::data_type{cudf::type_id::BOOL8},
      stream,
      mr);
  auto anyAgg = cudf::make_any_aggregation<cudf::reduce_aggregation>();
  auto anyScalar = cudf::reduce(
      equals->view(),
      *anyAgg,
      cudf::data_type{cudf::type_id::BOOL8},
      stream,
      mr);
  auto const& boolScalar =
      static_cast<cudf::numeric_scalar<bool> const&>(*anyScalar);
  return boolScalar.is_valid(stream) && boolScalar.value(stream);
}

std::unique_ptr<cudf::scalar> castDecimalScalar(
    const cudf::scalar& src,
    cudf::data_type targetType,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  if (!src.is_valid(stream)) {
    VELOX_CHECK(
        targetType.id() == cudf::type_id::DECIMAL64 ||
            targetType.id() == cudf::type_id::DECIMAL128,
        "castDecimalScalar: target must be DECIMAL64 or DECIMAL128");
    if (targetType.id() == cudf::type_id::DECIMAL128) {
      return std::make_unique<cudf::fixed_point_scalar<numeric::decimal128>>(
          0, numeric::scale_type{targetType.scale()}, false, stream, mr);
    }
    return std::make_unique<cudf::fixed_point_scalar<numeric::decimal64>>(
        0, numeric::scale_type{targetType.scale()}, false, stream, mr);
  }

  __int128_t rep;
  if (src.type().id() == cudf::type_id::DECIMAL64) {
    auto const& dec =
        static_cast<cudf::fixed_point_scalar<numeric::decimal64> const&>(src);
    rep = static_cast<int64_t>(dec.value(stream));
  } else {
    auto const& dec =
        static_cast<cudf::fixed_point_scalar<numeric::decimal128> const&>(src);
    rep = static_cast<__int128_t>(dec.value(stream));
  }

  int32_t scaleDiff = src.type().scale() - targetType.scale();
  if (scaleDiff > 0) {
    for (int32_t i = 0; i < scaleDiff; ++i) {
      rep *= 10;
    }
  } else if (scaleDiff < 0) {
    for (int32_t i = 0; i < -scaleDiff; ++i) {
      rep /= 10;
    }
  }

  if (targetType.id() == cudf::type_id::DECIMAL128) {
    return cudf::make_fixed_point_scalar<numeric::decimal128>(
        rep, numeric::scale_type{targetType.scale()}, stream, mr);
  }
  return cudf::make_fixed_point_scalar<numeric::decimal64>(
      static_cast<int64_t>(rep),
      numeric::scale_type{targetType.scale()},
      stream,
      mr);
}

int32_t getDecimalPrecision(const TypePtr& type) {
  if (type->isShortDecimal()) {
    return type->asShortDecimal().precision();
  }
  if (type->isLongDecimal()) {
    return type->asLongDecimal().precision();
  }
  VELOX_FAIL("Expected decimal type, got {}", type->toString());
}

bool isCheckedDecimalArithmeticOp(cudf::binary_operator op) {
  return op == cudf::binary_operator::ADD || op == cudf::binary_operator::SUB ||
      op == cudf::binary_operator::MUL || op == cudf::binary_operator::MOD ||
      op == cudf::binary_operator::DIV;
}

/// Materialise a ConstantTypedExpr to a VectorPtr.
VectorPtr toConstantVector(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* pool) {
  VELOX_CHECK(expr->isConstantKind());
  const auto* c = expr->asUnchecked<core::ConstantTypedExpr>();
  return c->hasValueVector() ? c->valueVector() : c->toConstantVector(pool);
}

std::string constantToString(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* pool) {
  return toConstantVector(expr, pool)->toString(0);
}

std::unordered_map<std::string, std::vector<CudfFunctionSpec>>&
getCudfFunctionRegistry() {
  static std::unordered_map<std::string, std::vector<CudfFunctionSpec>>
      registry;
  return registry;
}

static bool matchCallAgainstSignatures(
    const core::TypedExprPtr& call,
    const std::vector<exec::FunctionSignaturePtr>& sigs) {
  const auto n = call->inputs().size();
  std::vector<TypePtr> argTypes;
  argTypes.reserve(n);
  for (const auto& in : call->inputs()) {
    argTypes.push_back(in->type());
  }
  for (const auto& sig : sigs) {
    exec::SignatureBinder binder(*sig, argTypes, TypeCoercer::defaults());
    if (!binder.tryBind()) {
      continue;
    }
    // binder does not confirm whether positional arguments are
    // constants(scalars) as expected. we have to check manually
    const auto& constArgs = sig->constantArguments();
    const size_t fixed = std::min(constArgs.size(), n);
    bool ok = true;
    for (size_t i = 0; i < fixed; ++i) {
      if (constArgs[i] && !call->inputs()[i]->isConstantKind()) {
        ok = false;
        break;
      }
    }
    if (!ok) {
      continue;
    }
    return true;
  }
  return false;
}

std::optional<std::string> rootFieldName(const core::TypedExprPtr& expr) {
  auto path = extractFieldPath(expr);
  if (!path.has_value() || path->empty()) {
    return std::nullopt;
  }
  return path->front();
}

bool isInputFieldReference(const core::TypedExprPtr& expr) {
  return rootFieldName(expr).has_value();
}

void collectReferencedInputFields(
    const core::TypedExprPtr& expr,
    std::unordered_set<std::string>& fields,
    const std::unordered_set<std::string>& lambdaInputs = {}) {
  if (expr == nullptr) {
    return;
  }

  if (auto root = rootFieldName(expr);
      root.has_value() && !lambdaInputs.count(*root)) {
    fields.insert(*root);
  }

  if (expr->isLambdaKind()) {
    const auto* lambda = expr->asUnchecked<core::LambdaTypedExpr>();
    auto scopedLambdaInputs = lambdaInputs;
    for (const auto& name : lambda->signature()->names()) {
      scopedLambdaInputs.insert(name);
    }
    collectReferencedInputFields(lambda->body(), fields, scopedLambdaInputs);
    return;
  }

  for (const auto& input : expr->inputs()) {
    collectReferencedInputFields(input, fields, lambdaInputs);
  }
}

// Returns the highest-priority evaluator entry that can handle `expr`, or
// nullptr when none can.
const CudfExpressionEvaluatorEntry* findBestEvaluator(
    const core::TypedExprPtr& expr) {
  ensureBuiltinExpressionEvaluatorsRegistered();
  const auto& registry = getCudfExpressionEvaluatorRegistry();

  const CudfExpressionEvaluatorEntry* best = nullptr;
  for (const auto& [name, entry] : registry) {
    if (entry.canEvaluate && entry.canEvaluate(expr)) {
      if (best == nullptr || entry.priority > best->priority) {
        best = &entry;
      }
    }
  }
  return best;
}

// Patch 98-lambdas: the body of a lambda, which core::LambdaTypedExpr keeps
// out of inputs(), or nullptr for any other node. The tree walkers that decide
// a CPU fallback (the failing-cast guard below and the session-dependent
// walkers beside requiresCpuForTimezone()) descend into it: before Patch 98-lambdas
// any lambda failed canBeEvaluatedByCudf(), so a walker that stopped at one
// lost nothing; now a body runs on the GPU and carries the same casts and
// date_truncs.
core::TypedExprPtr lambdaBody(const core::TypedExprPtr& expr) {
  return expr->isLambdaKind()
      ? expr->asUnchecked<core::LambdaTypedExpr>()->body()
      : nullptr;
}

// Returns true if the tree holds a CAST from VARCHAR, which fails on a string
// that spells no value of the target type; a TRY_CAST gives NULL instead.
bool containsFailingCastFromVarchar(const core::TypedExprPtr& expr) {
  if (const auto body = lambdaBody(expr)) {
    return containsFailingCastFromVarchar(body);
  }
  // Patch 72: a cast of a VARCHAR to VARCHAR (Presto's varchar(n) to varchar)
  // cannot fail.
  if (expr->isCastKind() &&
      !expr->asUnchecked<core::CastTypedExpr>()->isTryCast() &&
      !expr->inputs().empty() && expr->inputs()[0]->type()->isVarchar() &&
      !expr->type()->isVarchar()) {
    return true;
  }
  for (const auto& input : expr->inputs()) {
    if (containsFailingCastFromVarchar(input)) {
      return true;
    }
  }
  return false;
}

// Patch 121: returns true if the tree holds a from_iso8601_timestamp call
// while the function is strict (CudfConfig::iso8601LenientEnabled off): it
// then fails the batch on a string that spells no timestamp, as the CAST from
// VARCHAR does, and the admission rules of that cast apply to it. Lenient, it
// gives NULL, and its twin under a try is always lenient.
bool containsStrictIso8601Call(const core::TypedExprPtr& expr) {
  if (CudfConfig::getInstance().iso8601LenientEnabled) {
    return false;
  }
  if (const auto body = lambdaBody(expr)) {
    return containsStrictIso8601Call(body);
  }
  if (expr->isCallKind() &&
      expr->asUnchecked<core::CallTypedExpr>()->name() ==
          CudfConfig::getInstance().functionNamePrefix +
              "from_iso8601_timestamp") {
    return true;
  }
  for (const auto& input : expr->inputs()) {
    if (containsStrictIso8601Call(input)) {
      return true;
    }
  }
  return false;
}

// Patch 121: names, for the fallback log, the node that fails a batch on a
// string in 'expr': the CAST from VARCHAR, or the strict
// from_iso8601_timestamp when the tree holds no such cast.
std::string batchFailingStringReaderName(const core::TypedExprPtr& expr) {
  return containsFailingCastFromVarchar(expr)
      ? "CAST from VARCHAR"
      : "from_iso8601_timestamp in strict mode";
}

// Returns true if 'expr' holds a CAST from VARCHAR that the GPU would evaluate
// on rows the CPU settles without it. On the CPU a CAST error never surfaces
// on such a row: and and or hold the error and clear it on any row another
// argument decides (ConjunctExpr::finalizeErrors), coalesce evaluates a later
// argument only on the rows still null, a default-null function skips the
// rows where another argument is NULL (Expr::removeSureNulls and
// evalArgsDefaultNulls), and if and switch evaluate a branch only on the rows
// its condition selects. The GPU evaluates every argument over every row, and
// CastFunction raises on any string that spells no value, so a CAST beside
// another non-constant argument, or beside a NULL constant, keeps the tree on
// the CPU. A CAST in a branch of if or switch stays there too: the evaluator
// hands a branch its inputs with the other rows nulled, which spares a cast
// whose input stays NULL on those rows, such as a cast of a column, but not
// one whose input a branch fills in, as in if(c0 is null, 0,
// cast(coalesce(c0, 'x') as bigint)).
// TODO: Let a cast in a branch run on the GPU once the evaluator skips those
// rows instead of nulling their inputs
// (https://github.com/facebookincubator/velox/issues/19677).
bool castFromVarcharNeedsCpu(const core::TypedExprPtr& expr) {
  if (!expr->isCallKind()) {
    return false;
  }
  // Patch 98-lambdas: the lambda of transform and filter settles no row: the
  // CPU evaluates the body on every element of every array it selects and
  // raises as the GPU does, so it is not counted (a cast in such a body under
  // a branch of if or switch is still seen through the lambda by
  // containsFailingCastFromVarchar() at the branch). The lambda of any_match,
  // all_match and none_match counts: the CPU holds a body error and drops it
  // once another element decides the match (ArrayAndMapMatch.cpp), which the
  // GPU cannot.
  const auto& name = expr->asUnchecked<core::CallTypedExpr>()->name();
  const auto& prefix = CudfConfig::getInstance().functionNamePrefix;
  const bool bodyRunsOnEveryElement =
      name == prefix + "transform" || name == prefix + "filter";
  size_t nonConstantOrNullInputs{0};
  for (const auto& input : expr->inputs()) {
    if (bodyRunsOnEveryElement && input->isLambdaKind()) {
      continue;
    }
    nonConstantOrNullInputs += !input->isConstantKind() ||
        input->asUnchecked<core::ConstantTypedExpr>()->isNull();
  }
  // Patch 121: a strict from_iso8601_timestamp counts as such a cast.
  return nonConstantOrNullInputs >= 2 &&
      (containsFailingCastFromVarchar(expr) || containsStrictIso8601Call(expr));
}

// Returns true if CastFunction's registry entry evaluates 'expr', a cast to
// TIMESTAMP WITH TIME ZONE, as TimestampToTimestampWithTimeZoneCastFunction:
// a plain TIMESTAMP source under Presto's casts. Defined beside that switch.
bool isCastToTimestampWithTimeZoneEnabled(const core::TypedExprPtr& expr);
bool isCastFromTimestampWithTimeZoneEnabled(const core::TypedExprPtr& expr);

// Patch 109b: a call of the try special form, and why canBeEvaluatedByCudf()
// keeps one on the CPU. Defined beside rewriteTry() below.
bool isTryCall(const core::TypedExprPtr& expr);
std::string tryFallbackReason(const core::TypedExprPtr& expr);

// Patch 129: why a set-membership shape (arrays_overlap over a constructor
// and a constant array; in / eq over a row_constructor and constant rows)
// keeps today's placement, or nullopt. Read by canBeEvaluatedByCudf() below;
// defined beside the rewrites after rewriteContainsOfConstantArray().
std::optional<std::string> setMembershipDeclineReason(
    const core::TypedExprPtr& expr);

// Patch 130: why a hashing-function call (to_utf8, md5, sha256, to_hex, crc32
// over Presto's types) keeps today's placement, or nullopt. Read by
// canBeEvaluatedByCudf() below; defined before isRowTotalCall().
std::optional<std::string> hashingFunctionDeclineReason(
    const core::TypedExprPtr& expr);

// Patch 131: why one of the five Patch 131 shapes (cast(DOUBLE AS VARCHAR),
// regexp_extract_all, the bounded try_cast to TIMESTAMP WITH TIME ZONE, the
// map subscript, a class-escaped hyphen pattern) keeps today's placement when
// its switch alone does, as the full category text, or nullopt. Read by
// canBeEvaluatedByCudf() below in the TIMESTAMP WITH TIME ZONE gate branch
// and where no evaluator claims the node; defined after
// hashingFunctionDeclineReason(), before isRowTotalCall().
std::optional<std::string> patch131DeclineReason(
    const core::TypedExprPtr& expr);

// Returns true if 'expr' may take or give a TIMESTAMP WITH TIME ZONE on the
// GPU, which holds one only as the packed INT64 of
// TimestampWithTimeZoneFunctions: an input column passes through, the cast
// from TIMESTAMP packs it and at_timezone with a constant zone re-keys it. Any
// other node over one stays on the CPU, which alone compares, hashes, sorts
// and formats the packed value by Presto's rules. A node over none passes.
bool isTimestampWithTimeZoneExprSupported(const core::TypedExprPtr& expr) {
  const bool involved =
      prestosql::containsTimestampWithTimeZone(expr->type()) ||
      std::any_of(
          expr->inputs().begin(), expr->inputs().end(), [](const auto& input) {
            return prestosql::containsTimestampWithTimeZone(input->type());
          });
  if (!involved || isInputFieldReference(expr)) {
    return true;
  }
  if (expr->isCastKind()) {
    return isCastToTimestampWithTimeZoneEnabled(expr) ||
        isCastFromTimestampWithTimeZoneEnabled(expr);
  }
  if (!expr->isCallKind()) {
    return false;
  }
  const auto& name = expr->asUnchecked<core::CallTypedExpr>()->name();
  const auto& prefix = CudfConfig::getInstance().functionNamePrefix;
  if (name == prefix + "at_timezone") {
    return prestosql::AtTimezoneFunction::canEvaluate(expr);
  }
  // Patch 69: from_unixtime with a constant zone.
  if (name == prefix + "from_unixtime") {
    return prestosql::FromUnixtimeFunction::canEvaluate(expr);
  }
  // Patch 121: from_iso8601_timestamp and its lenient twin.
  if (name == prefix + "from_iso8601_timestamp" ||
      name == prefix + "try_from_iso8601_timestamp") {
    return prestosql::FromIso8601TimestampFunction::canEvaluate(expr);
  }
  // Patch 60: the comparisons of two TIMESTAMP WITH TIME ZONE values.
  if (name.size() > prefix.size() && name.compare(0, prefix.size(), prefix) == 0 &&
      prestosql::TimestampWithTimeZoneCompareFunction::isComparisonName(
          std::string_view(name).substr(prefix.size()))) {
    return prestosql::TimestampWithTimeZoneCompareFunction::canEvaluate(expr);
  }
  // Patch 98-datetime: the functions and special forms that evaluate on the
  // UTC instant or copy the packed value as it is (is_null, if, switch,
  // coalesce, to_unixtime, date_diff, plus, minus, between), see
  // TimestampWithTimeZoneFunctions.h.
  if (prestosql::isTimestampWithTimeZoneCallSupported(expr)) {
    return true;
  }
  return false;
}

// Recursive, context-free check that some cuDF evaluator supports every node in
// the expression tree. canExprRunOnGpu wraps this with expression optimization
// and the session-dependent fallbacks. With 'allowFailingCastFromVarchar' a
// CAST from VARCHAR passes beside another argument: the caller accepts that
// the GPU raises on a string that spells no value in a row the CPU settles
// without the cast (see canJoinFilterRunOnGpu()). Patch 126:
// cudfEvaluationCpuReason() mirrors this walk condition by condition; keep
// the two in step.
bool canBeEvaluatedByCudf(
    const core::TypedExprPtr& expr,
    bool allowFailingCastFromVarchar) {
  ensureBuiltinExpressionEvaluatorsRegistered();

  // Patch 98-lambdas: a lambda argument runs on the GPU when its body does
  // (LambdaExpression evaluates the body over the exploded elements), so the
  // check descends into the body; the lambda node itself is no expression any
  // evaluator claims.
  if (expr->isLambdaKind()) {
    return canBeEvaluatedByCudf(
        expr->asUnchecked<core::LambdaTypedExpr>()->body(),
        allowFailingCastFromVarchar);
  }

  // Patch 109b: a try() the simplification left in place holds a node that
  // may raise on a row and has no GPU form that gives NULL there; name it
  // (rewriteTry() drops the trys the GPU evaluates exactly). Patch 121: ahead
  // of the TIMESTAMP WITH TIME ZONE check, so that a kept try over a zoned
  // body logs its blocker rather than the type's message.
  if (isTryCall(expr)) {
    LOG_FALLBACK(
        fmt::format(
            "try() stays on the CPU, {}: {}",
            tryFallbackReason(expr),
            expr->toString()));
    return false;
  }

  if (!isTimestampWithTimeZoneExprSupported(expr)) {
    // Patch 131: a bounded try_cast to TIMESTAMP WITH TIME ZONE kept by its
    // switch names the switch ahead of the gate's text (with the switch on,
    // simplifyForCudf() made it a plain cast before this walk); the decision
    // is the same.
    if (const auto reason = patch131DeclineReason(expr)) {
      LOG_FALLBACK(fmt::format("{}: {}", *reason, expr->toString()));
      return false;
    }
    LOG_FALLBACK(
        fmt::format(
            "Only a column, the casts from TIMESTAMP and DATE, from_unixtime, "
            "from_iso8601_timestamp and at_timezone with a constant zone take "
            "or give TIMESTAMP WITH TIME ZONE on the GPU: {}",
            expr->toString()));
    return false;
  }

  const auto& registry = getCudfExpressionEvaluatorRegistry();

  bool supported = false;
  for (const auto& [name, entry] : registry) {
    if (entry.canEvaluate && entry.canEvaluate(expr)) {
      supported = true;
      break;
    }
  }
  if (!supported) {
    // Patch 129: a set-membership shape the rewrite declined names its
    // reason (setMembershipDeclineReason(), beside the rewrites), the try
    // precedent above; the decision is the same, the node has no evaluator.
    if (const auto reason = setMembershipDeclineReason(expr)) {
      LOG_FALLBACK(
          fmt::format(
              "set membership stays on the CPU, {}: {}",
              *reason,
              expr->toString()));
      return false;
    }
    // Patch 130: a hashing function kept by its switch names the switch
    // (hashingFunctionDeclineReason(), before isRowTotalCall()); the
    // decision is the same, the node has no evaluator.
    if (const auto reason = hashingFunctionDeclineReason(expr)) {
      LOG_FALLBACK(
          fmt::format(
              "hashing functions stay on the CPU, {}: {}",
              *reason,
              expr->toString()));
      return false;
    }
    // Patch 131: one of the five Patch 131 shapes kept by its switch names
    // the switch (patch131DeclineReason(), the full category text, before
    // isRowTotalCall()); the decision is the same, the node has no evaluator.
    if (const auto reason = patch131DeclineReason(expr)) {
      LOG_FALLBACK(fmt::format("{}: {}", *reason, expr->toString()));
      return false;
    }
    LOG_FALLBACK(expr->toString());
    return false;
  }

  if (!allowFailingCastFromVarchar && castFromVarcharNeedsCpu(expr)) {
    LOG_FALLBACK(
        fmt::format(
            "{} beside another argument stays on the CPU: {}",
            batchFailingStringReaderName(expr),
            expr->toString()));
    return false;
  }

  for (const auto& input : expr->inputs()) {
    if (input->isConstantKind() || input->isInputKind()) {
      continue;
    }
    if (!canBeEvaluatedByCudf(input, allowFailingCastFromVarchar)) {
      return false;
    }
  }

  return true;
}

} // namespace

void checkAllTrue(
    cudf::column_view cond,
    std::string_view userMessage,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  if (cond.is_empty() || cond.null_count() == cond.size()) {
    return;
  }

  const auto boolType = cudf::data_type(cudf::type_id::BOOL8);
  auto allTrue = cudf::reduce(
      cond,
      *cudf::make_all_aggregation<cudf::reduce_aggregation>(),
      boolType,
      stream,
      mr);
  auto* result = static_cast<cudf::scalar_type_t<bool>*>(allTrue.get());
  VELOX_USER_CHECK(
      result->is_valid(stream) && result->value(stream), "{}", userMessage);
}

class SplitFunction : public CudfFunction {
 public:
  SplitFunction(const core::TypedExprPtr& expr, memory::MemoryPool* pool) {
    VELOX_CHECK(
        expr->inputs()[1]->isConstantKind(),
        "split delimiter must be a constant");
    delimiter_ = constantToString(expr->inputs()[1], pool);

    VELOX_CHECK(
        expr->inputs()[2]->isConstantKind(), "split limit must be a constant");
    maxSplitCount_ = std::stoll(constantToString(expr->inputs()[2], pool));

    // Presto specifies maxSplitCount as the maximum size of the returned array
    // while cuDF understands the parameter as how many splits can it perform.
    maxSplitCount_ -= 1;
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    auto inputCol = asView(inputColumns[0]);
    cudf::string_scalar delimiterScalar(delimiter_, true, stream, mr);
    return cudf::strings::split_record(
        inputCol, delimiterScalar, maxSplitCount_, stream, mr);
  };

 private:
  std::string delimiter_;
  cudf::size_type maxSplitCount_;
};

// Lists the characters the Presto cast hooks skip around a floating-point
// literal: ASCII whitespace only (stringImpl::isAsciiWhiteSpace()).
constexpr std::string_view kFloatingPointCastTrimCharacters{
    "\t\n\v\f\r\x1c\x1d\x1e\x1f "};

// Casts a string to the integral type T, whose maximum is kMax, with the rules
// of the Presto cast (util::trimWhiteSpace() and folly::tryTo()): after ASCII
// whitespace and control characters, bytes 1 to 32, are dropped from both
// ends, an optional sign and digits whose magnitude is at most kMax, or kMax +
// 1 when negative. A non-ASCII byte anywhere rejects the string, as on the
// CPU, where PrestoCastPolicy::throwOnUnicode fails the cast before
// util::trimWhiteSpace() would drop Unicode whitespace; that is a stopgap
// (https://github.com/facebookincubator/velox/issues/10803) and this kernel
// must trim Unicode whitespace once the CPU does. Writes the value and whether
// the string is one. makePrestoIntegralUdf() defines T and kMax ahead of it.
constexpr std::string_view kPrestoIntegralUdf = R"***(
__device__ void presto_integral(T* value, bool* valid, cudf::string_view s) {
  unsigned char const* d = reinterpret_cast<unsigned char const*>(s.data());
  int n = s.size_bytes();
  int i = 0;
  while (i < n && d[i] >= 1 && d[i] <= 32) {
    ++i;
  }
  while (n > i && d[n - 1] >= 1 && d[n - 1] <= 32) {
    --n;
  }
  bool const negative = i < n && d[i] == '-';
  if (i < n && (d[i] == '+' || d[i] == '-')) {
    ++i;
  }
  unsigned long long const limit = kMax + (negative ? 1ULL : 0ULL);
  unsigned long long magnitude = 0;
  bool ok = i < n;
  for (; ok && i < n; ++i) {
    unsigned char const c = d[i];
    if (c < '0' || c > '9') {
      ok = false;
      break;
    }
    unsigned long long const digit = c - '0';
    if (magnitude > (limit - digit) / 10) {
      ok = false;
      break;
    }
    magnitude = magnitude * 10 + digit;
  }
  *valid = ok;
  *value = !ok ? T{0}
      : negative ? static_cast<T>(0ULL - magnitude)
                 : static_cast<T>(magnitude);
}
)***";

// Returns kPrestoIntegralUdf for the integral 'type', with T and kMax defined
// ahead of it.
std::string makePrestoIntegralUdf(cudf::data_type type) {
  const char* typeName = nullptr;
  uint64_t max = 0;
  switch (type.id()) {
    case cudf::type_id::INT8:
      typeName = "int8_t";
      max = std::numeric_limits<int8_t>::max();
      break;
    case cudf::type_id::INT16:
      typeName = "int16_t";
      max = std::numeric_limits<int16_t>::max();
      break;
    case cudf::type_id::INT32:
      typeName = "int32_t";
      max = std::numeric_limits<int32_t>::max();
      break;
    case cudf::type_id::INT64:
      typeName = "int64_t";
      max = std::numeric_limits<int64_t>::max();
      break;
    default:
      VELOX_FAIL(
          "Cast from VARCHAR to cuDF type {} is not supported",
          static_cast<int32_t>(type.id()));
  }
  return fmt::format(
      "using T = {};\nconstexpr unsigned long long kMax = {}ULL;\n{}",
      typeName,
      max,
      kPrestoIntegralUdf);
}

// Whether a string is a REAL or DOUBLE literal to the Presto cast is decided
// by aot::prestoFloatingPointValid() of prestosql/AotFunctionKernels.cu, a
// precompiled kernel (patch 39). With
// CudfConfig::varcharCastLenientInfNanEnabled it admits the spellings of
// cast_string_to_floating_point_lenient_inf_nan as well (patch 41).

// Casts a string to BOOLEAN with the rules of the Presto cast
// (util::castToBoolean()): t, f, 1, 0, true and false in any case, with
// nothing trimmed. Writes the value and whether the string is one.
constexpr const char* kPrestoBooleanUdf = R"***(
__device__ void presto_boolean(bool* value, bool* valid, cudf::string_view s) {
  unsigned char const* d = reinterpret_cast<unsigned char const*>(s.data());
  int const n = s.size_bytes();
  auto lower = [](unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + ('a' - 'A'))
                                  : c;
  };
  if (n == 1) {
    unsigned char const c = lower(d[0]);
    if (c == 't' || c == '1') {
      *value = true;
      *valid = true;
      return;
    }
    if (c == 'f' || c == '0') {
      *value = false;
      *valid = true;
      return;
    }
  } else if (
      n == 4 && lower(d[0]) == 't' && lower(d[1]) == 'r' &&
      lower(d[2]) == 'u' && lower(d[3]) == 'e') {
    *value = true;
    *valid = true;
    return;
  } else if (
      n == 5 && lower(d[0]) == 'f' && lower(d[1]) == 'a' &&
      lower(d[2]) == 'l' && lower(d[3]) == 's' && lower(d[4]) == 'e') {
    *value = false;
    *valid = true;
    return;
  }
  *value = false;
  *valid = false;
}
)***";

// Returns true if CastFunction casts VARCHAR to 'target'. cudf::cast has no
// string source, so CastFunction parses the strings itself for these targets.
// Patch 121: DATE (TIMESTAMP_DAYS) too, with the Presto cast's date grammar.
bool isCastFromVarcharSupported(cudf::data_type target) {
  return cudf::is_boolean(target) || cudf::is_integral_not_bool(target) ||
      cudf::is_floating_point(target) ||
      target.id() == cudf::type_id::TIMESTAMP_DAYS;
}

// Returns true if 'type' is the plain type of its kind. A logical type under
// another name, such as JSON or INTERVAL DAY TO SECOND, has its own cast rules
// on the CPU and stays there.
bool isPlainType(const TypePtr& type) {
  return std::string_view(type->name()) == type->kindName();
}

namespace {

// Whether the GPU runs the casts CastFunction implements with Presto's rules:
// the cast from VARCHAR, whose strings it parses as Presto does, and the cast
// from TIMESTAMP to VARCHAR, which it prints as Presto does. The Presto
// function registration turns them on and the Spark one off.
// TODO: Register cast as a special form per dialect in place of this switch
// (https://github.com/facebookincubator/velox/issues/19748).
bool prestoCastEnabled{false};

// Returns true if CastFunction casts 'sourceType' to 'targetType'. Patch
// 121: DATE, a logical type over INTEGER, is admitted beside the plain
// targets.
bool isCastFromVarcharEnabled(
    const TypePtr& sourceType,
    const TypePtr& targetType) {
  if (!prestoCastEnabled || !sourceType->isVarchar() ||
      !isPlainType(sourceType) ||
      !(isPlainType(targetType) || targetType->isDate())) {
    return false;
  }
  const auto target = cudf_velox::tryVeloxToCudfDataType(targetType);
  return target.has_value() && isCastFromVarcharSupported(*target);
}

bool isCastToTimestampWithTimeZoneEnabled(const core::TypedExprPtr& expr) {
  using prestosql::TimestampToTimestampWithTimeZoneCastFunction;
  if (!prestoCastEnabled || expr->inputs().size() != 1) {
    return false;
  }
  // Patch 69: DATE (a custom type over INTEGER) is admitted beside the plain
  // TIMESTAMP.
  const auto& inputType = expr->inputs()[0]->type();
  return (isPlainType(inputType) || inputType->isDate()) &&
      TimestampToTimestampWithTimeZoneCastFunction::canEvaluate(expr);
}

// Patch 60: the casts from TIMESTAMP WITH TIME ZONE to TIMESTAMP and DATE.
bool isCastFromTimestampWithTimeZoneEnabled(const core::TypedExprPtr& expr) {
  return prestoCastEnabled &&
      prestosql::CastFromTimestampWithTimeZoneFunction::canEvaluate(expr);
}

// Returns true if CastFunction formats 'sourceType', a DATE or TIMESTAMP, as
// 'targetType', a plain VARCHAR. A DATE prints the same in every dialect; a
// TIMESTAMP prints Presto's text, so it needs the switch.
bool isTemporalToVarcharCastEnabled(
    const TypePtr& sourceType,
    const TypePtr& targetType) {
  if (!targetType->isVarchar() || !isPlainType(targetType)) {
    return false;
  }
  if (sourceType->isDate()) {
    return true;
  }
  return prestoCastEnabled && sourceType->isTimestamp() &&
      isPlainType(sourceType);
}

// The day numbers, counted from 1970-01-01, of the first days of the years 0
// and 10000: cuDF's %Y prints the years between them as the CPU does.
constexpr int64_t kFirstDayOfYear0{-719'528};
constexpr int64_t kFirstDayOfYear10000{2'932'897};

// The days cudf::strings::from_timestamps places on the calendar: it floors a
// timestamp to a 32-bit day count and, as cuda::std::chrono::year_month_day,
// adds 719468 to it in 32-bit arithmetic.
constexpr int64_t kFirstDayOnCalendar{std::numeric_limits<int32_t>::min()};
constexpr int64_t kLastDayOnCalendar{
    std::numeric_limits<int32_t>::max() - 719'468};

// A count of days wide enough for the ticks of any timestamp type.
using Days = cuda::std::chrono::duration<int64_t, cuda::std::ratio<86'400>>;

// Finds the first and last day, counted from 1970-01-01, that the valid rows
// of a timestamp column fall on, from the column's minimum and maximum. The
// two values are copied straight to the host and read after one stream.sync().
struct DaySpanOf {
  template <typename T, CUDF_ENABLE_IF(cudf::is_timestamp<T>())>
  std::pair<int64_t, int64_t> operator()(
      cudf::column_view input,
      cuda::stream_ref stream) const {
    using Rep = typename T::rep;
    auto tempMr = get_temp_mr();
    auto [minimum, maximum] = cudf::minmax(input, stream, tempMr);
    // A copy into pageable host memory may block until it is done, but CUDA
    // promises only that it might; the sync is what makes ticks safe to read.
    Rep ticks[2];
    CUDF_CUDA_TRY(cudaMemcpyAsync(
        &ticks[0],
        static_cast<cudf::timestamp_scalar<T>&>(*minimum).data(),
        sizeof(Rep),
        cudaMemcpyDeviceToHost,
        stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(
        &ticks[1],
        static_cast<cudf::timestamp_scalar<T>&>(*maximum).data(),
        sizeof(Rep),
        cudaMemcpyDeviceToHost,
        stream.get()));
    stream.sync();
    const auto dayOf = [](Rep rep) {
      return cuda::std::chrono::floor<Days>(typename T::duration{rep}).count();
    };
    return {dayOf(ticks[0]), dayOf(ticks[1])};
  }

  template <typename T, CUDF_ENABLE_IF(!cudf::is_timestamp<T>())>
  std::pair<int64_t, int64_t> operator()(cudf::column_view, cuda::stream_ref)
      const {
    VELOX_UNREACHABLE("Not a timestamp column");
  }
};

// How a batch of DATE or TIMESTAMP values prints its years.
enum class YearRange {
  // Every year lies in 0 to 9999, which %Y prints as the CPU does.
  kFourDigits,
  // Some year lies outside 0 to 9999, so the batch formats its years apart.
  kFormatted,
  // Some day lies off the calendar from_timestamps places a day on
  // (https://github.com/facebookincubator/velox/issues/19785).
  kBeyond,
};

// Classifies the years 'input' spans. An empty or all-null column spans no
// year and takes the %Y path.
YearRange yearRangeOf(cudf::column_view input, cuda::stream_ref stream) {
  if (input.size() == input.null_count()) {
    return YearRange::kFourDigits;
  }
  const auto [firstDay, lastDay] =
      cudf::type_dispatcher(input.type(), DaySpanOf{}, input, stream);
  if (firstDay >= kFirstDayOfYear0 && lastDay < kFirstDayOfYear10000) {
    return YearRange::kFourDigits;
  }
  if (firstDay >= kFirstDayOnCalendar && lastDay <= kLastDayOnCalendar) {
    return YearRange::kFormatted;
  }
  return YearRange::kBeyond;
}

// Writes the proleptic Gregorian year of a timestamp, found the way
// cuda::std::chrono::year_month_day finds it (Howard Hinnant's
// civil_from_days) but in 64-bit arithmetic, since cuda::std::chrono::year
// holds 16 bits. makeYearUdf() defines T, the timestamp type, ahead of it.
constexpr std::string_view kYearUdf = R"***(
__device__ void velox_year(int32_t* year, T timestamp) {
  using Days = cuda::std::chrono::duration<int64_t, cuda::std::ratio<86400>>;
  const int64_t days =
      cuda::std::chrono::floor<Days>(timestamp.time_since_epoch()).count();
  const int64_t z = days + 719468;
  const int64_t era = (z >= 0 ? z : z - 146096) / 146097;
  const int64_t doe = z - era * 146097;
  const int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  const int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  const int64_t mp = (5 * doy + 2) / 153;
  const int64_t month = mp < 10 ? mp + 3 : mp - 9;
  *year = static_cast<int32_t>(yoe + era * 400 + (month <= 2 ? 1 : 0));
}
)***";

// Returns kYearUdf for the timestamp 'type', with T defined ahead of it.
std::string makeYearUdf(cudf::data_type type) {
  return fmt::format("using T = {};\n{}", cudf::type_to_name(type), kYearUdf);
}

// Returns the year of each row of the timestamp column 'input' as INT32, with
// the input's nulls.
std::unique_ptr<cudf::column> yearsOf(
    cudf::column_view input,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  const cudf::transform_input inputs[] = {input};
  const cudf::transform_output outputs[] = {
      {cudf::data_type{cudf::type_id::INT32},
       cudf::output_nullability::PRESERVE}};
  return std::move(
      cudf::transform(
          makeYearUdf(input.type()),
          cudf::udf_source_type::CUDA,
          cudf::null_aware::NO,
          std::nullopt,
          inputs,
          outputs,
          {},
          std::nullopt,
          stream,
          mr)
          ->release()
          .front());
}

// Formats a DATE as YYYY-MM-DD and a TIMESTAMP as YYYY-MM-DD HH:MM:SS.mmm, as
// the CPU's Presto cast prints them: the year padded to four digits and led by
// a minus sign when negative, the fraction cut to milliseconds. 'isDate' comes
// from the Velox type, since a TIMESTAMP a reader stores at day resolution is
// a TIMESTAMP_DAYS column as well. cuDF's %Y writes the low four digits of a
// year and nothing for a negative one, so a batch with a year outside 0 to
// 9999 takes its years from velox_year and the rest of the text from
// from_timestamps; a batch with a day the latter cannot place on the calendar,
// which a TIMESTAMP in the seconds or milliseconds unit or a DATE in its last
// 719468 days reaches, fails rather than print a wrong date.
// Formats a DATE or TIMESTAMP column as strings: the year as the CPU prints
// it (four digits, more for years past 9999, a minus sign for years before 0),
// then 'afterYear', a cudf::strings::from_timestamps format, empty for the
// year alone. 'operation' and 'typeName' name the caller in the error for a
// year the GPU cannot print.
std::unique_ptr<cudf::column> formatTemporalImpl(
    cudf::column_view input,
    const std::string& afterYear,
    std::string_view operation,
    std::string_view typeName,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  switch (yearRangeOf(input, stream)) {
    case YearRange::kFourDigits:
      return cudf::strings::from_timestamps(
          input, "%Y" + afterYear, cudf::strings_column_view{}, stream, mr);
    case YearRange::kFormatted:
      break;
    case YearRange::kBeyond:
      VELOX_UNSUPPORTED(
          "{} of a {} before day {} or after day {} of "
          "1970-01-01 is not supported on the GPU "
          "(https://github.com/facebookincubator/velox/issues/19785)",
          operation,
          typeName,
          kFirstDayOnCalendar,
          kLastDayOnCalendar);
  }

  auto tempMr = get_temp_mr();
  auto years = yearsOf(input, stream, tempMr);
  auto yearStrings =
      cudf::strings::from_integers(years->view(), stream, tempMr);
  // zfill_by_widths() counts the minus sign toward the width, so a negative
  // year needs five.
  cudf::numeric_scalar<int32_t> zero(0, /*is_valid=*/true, stream, tempMr);
  auto negative = cudf::binary_operation(
      years->view(),
      zero,
      cudf::binary_operator::LESS,
      cudf::data_type{cudf::type_id::BOOL8},
      stream,
      tempMr);
  auto widths = cudf::copy_if_else(
      cudf::numeric_scalar<int32_t>(5, /*is_valid=*/true, stream, tempMr),
      cudf::numeric_scalar<int32_t>(4, /*is_valid=*/true, stream, tempMr),
      negative->view(),
      stream,
      tempMr);
  // Patch 98-datetime: a year-only format (date_format '%Y', format_datetime
  // 'yyyy') has nothing after the year, and from_timestamps rejects an empty
  // format ("Format parameter must not be empty"); the years are the result.
  if (afterYear.empty()) {
    return cudf::strings::zfill_by_widths(
        cudf::strings_column_view(yearStrings->view()),
        widths->view(),
        stream,
        mr);
  }
  auto year = cudf::strings::zfill_by_widths(
      cudf::strings_column_view(yearStrings->view()),
      widths->view(),
      stream,
      tempMr);
  auto rest = cudf::strings::from_timestamps(
      input, afterYear, cudf::strings_column_view{}, stream, tempMr);
  return cudf::strings::concatenate(
      cudf::table_view({year->view(), rest->view()}),
      /*separator=*/cudf::string_scalar("", /*is_valid=*/true, stream, tempMr),
      /*narep=*/cudf::string_scalar("", /*is_valid=*/false, stream, tempMr),
      cudf::strings::separator_on_nulls::YES,
      stream,
      mr);
}

std::unique_ptr<cudf::column> castTemporalToVarchar(
    cudf::column_view input,
    bool isDate,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  return formatTemporalImpl(
      input,
      isDate ? "-%m-%d" : "-%m-%d %H:%M:%S.%3f",
      "Cast to VARCHAR",
      isDate ? "DATE" : "TIMESTAMP",
      stream,
      mr);
}

// Patch 59: the casts to VARCHAR of the integral types and BOOLEAN, printed
// as every dialect does ("true"/"false", decimal digits with a minus sign).
bool isNumericToVarcharCastEnabled(
    const TypePtr& sourceType,
    const TypePtr& targetType) {
  if (!targetType->isVarchar() || !isPlainType(targetType)) {
    return false;
  }
  // Patch 66: plain integer types only. Type::isBigint() is true for every
  // BIGINT-kind type, DECIMAL(p <= 18), TIME, the intervals and TIMESTAMP WITH
  // TIME ZONE included, whose cuDF columns cudf::strings::from_integers
  // refuses ("Values for from_integers function must be an integer type").
  if (!isPlainType(sourceType)) {
    return false;
  }
  return sourceType->isBoolean() || sourceType->isTinyint() ||
      sourceType->isSmallint() || sourceType->isInteger() ||
      sourceType->isBigint();
}

// Patch 131: the cast of a plain DOUBLE to a plain VARCHAR, printed as Presto
// does by aot::prestoDoubleToVarchar (prestosql/AotFunctionKernels.h): the
// shortest round-trip digits in fixed notation for 0.001 <= |v| < 1e7 with
// ".0" appended to an integer, 17 correctly rounded significant digits as
// "d.dddE-5" otherwise, "NaN", "Infinity", "-Infinity", "-0.0". The kernel
// prints the CPU's default form (velox/type/Conversions.h with the Presto
// cast policy): a session with legacy_cast keeps the cast on the CPU
// (requiresCpuForCastConfig(), containsDoubleToVarcharCast()), and the
// process gflag experimental_enable_legacy_cast, which drops the ".0", is
// read here so the GPU worker stays consistent with its own CPU path. REAL
// keeps its CPU placement (an 8-digit rule of its own).
bool isDoubleToVarcharCastEnabled(
    const TypePtr& sourceType,
    const TypePtr& targetType) {
  return CudfConfig::getInstance().doubleToVarcharCastEnabled &&
      !FLAGS_experimental_enable_legacy_cast && targetType->isVarchar() &&
      isPlainType(targetType) && sourceType->isDouble() &&
      isPlainType(sourceType);
}

} // namespace

std::unique_ptr<cudf::column> formatTemporalAsVarchar(
    cudf::column_view input,
    std::string_view afterYear,
    std::string_view operation,
    std::string_view typeName,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  return formatTemporalImpl(
      input, std::string(afterYear), operation, typeName, stream, mr);
}

class CastFunction : public CudfFunction {
 public:
  CastFunction(const core::TypedExprPtr& expr) {
    VELOX_CHECK_EQ(expr->inputs().size(), 1, "cast expects exactly 1 input");

    const auto& sourceType = expr->inputs()[0]->type();
    targetCudfType_ = cudf_velox::veloxToCudfDataType(expr->type());
    fromVarchar_ = sourceType->isVarchar();
    if (fromVarchar_) {
      VELOX_CHECK(
          isCastFromVarcharEnabled(sourceType, expr->type()),
          "Cast from {} to {} is not supported",
          sourceType->toString(),
          expr->type()->toString());
      isTryCast_ = expr->isCastKind() &&
          expr->asUnchecked<core::CastTypedExpr>()->isTryCast();
      targetTypeName_ = expr->type()->toString();
      // Patch 41: with cudf.varchar_cast_lenient_inf_nan_enabled the GPU
      // accepts the spellings the CPU accepts under
      // cast_string_to_floating_point_lenient_inf_nan, whether or not the
      // session sets that config. Read once per function instance, as the
      // other CudfConfig values are.
      lenientInfNan_ = cudf::is_floating_point(targetCudfType_) &&
          CudfConfig::getInstance().varcharCastLenientInfNanEnabled;
      if (cudf::is_integral_not_bool(targetCudfType_)) {
        integralUdf_ = makePrestoIntegralUdf(targetCudfType_);
      }
      return;
    }
    temporalToVarchar_ =
        isTemporalToVarcharCastEnabled(sourceType, expr->type());
    if (temporalToVarchar_) {
      isDate_ = sourceType->isDate();
      return;
    }
    numericToVarchar_ =
        isNumericToVarcharCastEnabled(sourceType, expr->type());
    if (numericToVarchar_) {
      sourceIsBoolean_ = sourceType->isBoolean();
      return;
    }
    // Patch 131: cast(DOUBLE AS VARCHAR) through the Presto formatter kernel.
    doubleToVarchar_ = isDoubleToVarcharCastEnabled(sourceType, expr->type());
    if (doubleToVarchar_) {
      return;
    }
    const auto sourceCudfType = cudf_velox::veloxToCudfDataType(sourceType);
    VELOX_CHECK(
        cudf::is_supported_cast(sourceCudfType, targetCudfType_),
        "Cast from {} to {} is not supported",
        sourceType->toString(),
        expr->type()->toString());
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    auto inputCol = asView(inputColumns[0]);
    if (fromVarchar_) {
      return castFromVarchar(inputCol, stream, mr);
    }
    if (temporalToVarchar_) {
      return castTemporalToVarchar(inputCol, isDate_, stream, mr);
    }
    if (numericToVarchar_) {
      if (sourceIsBoolean_) {
        return cudf::strings::from_booleans(
            inputCol,
            cudf::string_scalar("true", true, stream, get_temp_mr()),
            cudf::string_scalar("false", true, stream, get_temp_mr()),
            stream,
            mr);
      }
      return cudf::strings::from_integers(inputCol, stream, mr);
    }
    if (doubleToVarchar_) {
      // Patch 131: Presto's text per row under the input's null mask; no row
      // can fail (castCannotFail() lists the cast).
      return aot::prestoDoubleToVarchar(inputCol, stream, mr);
    }
    return cudf::cast(inputCol, targetCudfType_, stream, mr);
  }

 private:
  // Runs 'udf', a CUDA function of one cudf::string_view that writes one value
  // per entry of 'outputTypes', over the rows of 'input', allocating every
  // output from 'mr'. A null row stays null in every output.
  static std::vector<std::unique_ptr<cudf::column>> transformStrings(
      const std::string& udf,
      cudf::column_view input,
      std::initializer_list<cudf::data_type> outputTypes,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) {
    const cudf::transform_input inputs[] = {input};
    std::vector<cudf::transform_output> outputs;
    outputs.reserve(outputTypes.size());
    for (const auto type : outputTypes) {
      outputs.push_back({type, cudf::output_nullability::PRESERVE});
    }
    return cudf::transform(
               udf,
               cudf::udf_source_type::CUDA,
               cudf::null_aware::NO,
               std::nullopt,
               inputs,
               outputs,
               {},
               std::nullopt,
               stream,
               mr)
        ->release();
  }

  // Casts strings with the rules of the CPU's Presto cast: the string, less
  // the whitespace the cast ignores, must spell a value of the target type. A
  // NULL stays NULL; any other string fails CAST and becomes NULL under
  // TRY_CAST.
  std::unique_ptr<cudf::column> castFromVarchar(
      cudf::column_view input,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const {
    auto tempMr = get_temp_mr();
    const auto boolType = cudf::data_type{cudf::type_id::BOOL8};
    // 'valid' is false where the string spells no value and null where the
    // input is null; 'values' holds the parsed values with the input's nulls.
    // A kernel that writes both allocates 'valid' from 'mr' along with them.
    std::unique_ptr<cudf::column> valid;
    std::unique_ptr<cudf::column> values;
    if (cudf::is_boolean(targetCudfType_)) {
      auto columns = transformStrings(
          kPrestoBooleanUdf, input, {boolType, boolType}, stream, mr);
      values = std::move(columns[0]);
      valid = std::move(columns[1]);
    } else if (cudf::is_floating_point(targetCudfType_)) {
      // TODO: Validate, trim and parse the strings in one kernel
      // (https://github.com/facebookincubator/velox/issues/19749).
      // Patch 39: the validity check is a precompiled kernel with the grammar
      // of the Presto cast, launched with no JIT dispatch and no wait for an
      // error code.
      valid =
          aot::prestoFloatingPointValid(input, lenientInfNan_, stream, tempMr);
      // cudf::strings::to_floats() parses the trimmed string. It scales the
      // digits by a power of ten in double arithmetic, which is exact for a
      // significand of at most 15 digits scaled by at most 10^22 when exp10()
      // returns that power exactly, and can differ from the CPU's correctly
      // rounded parse in the last bit beyond that; a REAL is rounded through
      // a double.
      auto stripped = cudf::strings::strip(
          cudf::strings_column_view(input),
          cudf::strings::side_type::BOTH,
          cudf::string_scalar(
              std::string(kFloatingPointCastTrimCharacters),
              true,
              stream,
              tempMr),
          stream,
          tempMr);
      values = cudf::strings::to_floats(
          cudf::strings_column_view(stripped->view()),
          targetCudfType_,
          stream,
          mr);
    } else if (targetCudfType_.id() == cudf::type_id::TIMESTAMP_DAYS) {
      // Patch 121: the DATE target, one precompiled kernel with the Presto
      // cast's date grammar (a TIMESTAMP_DAYS column, the type DATE maps to).
      auto columns = aot::prestoDateFromVarchar(input, stream, mr);
      values = std::move(columns.days);
      valid = std::move(columns.valid);
    } else {
      auto columns = transformStrings(
          integralUdf_, input, {targetCudfType_, boolType}, stream, mr);
      values = std::move(columns[0]);
      valid = std::move(columns[1]);
    }

    if (isTryCast_) {
      // The rows that spell no value become NULL. bools_to_mask() clears a
      // false and a null alike, so a null input stays NULL as well. A count
      // of zero means every input row spelled a value, and 'values' stays as
      // it is.
      auto [nullMask, nullCount] =
          cudf::bools_to_mask(valid->view(), stream, mr);
      if (nullCount > 0) {
        values->set_null_mask(std::move(*nullMask), nullCount);
      }
      return values;
    }

    // The rows whose string spells no value; a null input is not one of them.
    auto invalid = cudf::binary_operation(
        valid->view(),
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
    if (!anyInvalidScalar->is_valid(stream) ||
        !anyInvalidScalar->value(stream)) {
      return values;
    }
    // Name the first offending string, as the CPU cast does.
    auto invalidStrings = cudf::apply_retention_mask(
        cudf::table_view({input}), invalid->view(), stream, tempMr);
    auto first =
        cudf::get_element(invalidStrings->view().column(0), 0, stream, tempMr);
    VELOX_USER_FAIL(
        "Cannot cast VARCHAR '{}' to {}.",
        static_cast<const cudf::string_scalar*>(first.get())->to_string(stream),
        targetTypeName_);
  }

  cudf::data_type targetCudfType_;
  // Set when the source is VARCHAR.
  bool fromVarchar_{false};
  // Set when eval() formats a DATE or TIMESTAMP as text itself, which
  // cudf::cast cannot, and whether that source is the DATE: a TIMESTAMP a
  // reader stores at day resolution shares cuDF's TIMESTAMP_DAYS with it.
  bool temporalToVarchar_{false};
  bool isDate_{false};
  // Patch 59: cast of an integral or BOOLEAN column to VARCHAR.
  bool numericToVarchar_{false};
  bool sourceIsBoolean_{false};
  // Patch 131: cast of a DOUBLE column to VARCHAR
  // (aot::prestoDoubleToVarchar).
  bool doubleToVarchar_{false};
  bool isTryCast_{false};
  // Patch 41: whether the validity check of a cast to REAL or DOUBLE admits
  // inf, infinity and nan in any letter case.
  bool lenientInfNan_{false};
  std::string targetTypeName_;
  // The kernel casting strings to the integral target type.
  std::string integralUdf_;
};

class CardinalityFunction : public CudfFunction {
 public:
  CardinalityFunction(const core::TypedExprPtr& expr) {
    // Cardinality doesn't need any pre-computed scalars, just validates input
    // count
    VELOX_CHECK_EQ(
        expr->inputs().size(), 1, "cardinality expects exactly 1 input");
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    auto inputCol = asView(inputColumns[0]);
    return cudf::lists::count_elements(inputCol, stream, mr);
  }
};

class IsNotNullFunction : public CudfFunction {
 public:
  explicit IsNotNullFunction(const core::TypedExprPtr& expr) {
    VELOX_CHECK_EQ(expr->inputs().size(), 1, "isnotnull expects 1 input");
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    VELOX_CHECK_EQ(inputColumns.size(), 1, "isnotnull expects 1 input");
    return cudf::is_valid(asView(inputColumns[0]), stream, mr);
  }
};

class RoundFunction : public CudfFunction {
 public:
  RoundFunction(const core::TypedExprPtr& expr, memory::MemoryPool* pool)
      : resultType_(veloxToCudfDataType(expr->type())) {
    const auto argSize = expr->inputs().size();
    VELOX_CHECK(argSize >= 1 && argSize <= 2, "round expects 1 or 2 inputs");
    VELOX_CHECK(
        !expr->inputs()[0]->isConstantKind(),
        "round expects first column is not literal");
    if (argSize == 2) {
      VELOX_CHECK(
          expr->inputs()[1]->isConstantKind(),
          "round scale must be a constant");
      scale_ = toConstantVector(expr->inputs()[1], pool)
                   ->as<SimpleVector<int32_t>>()
                   ->valueAt(0);
    }
    // 10^scale once, as the CPU's round() takes it for a constant scale.
    factor_ = std::pow(10.0, static_cast<double>(scale_));
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    auto inputCol = asView(inputColumns[0]);
    auto inputTypeId = inputCol.type().id();

    if (inputTypeId == cudf::type_id::FLOAT64) {
      // Patch 39: a precompiled kernel with the arithmetic of the Velox CPU
      // round (velox/functions/prestosql/ArithmeticImpl.h), so that
      // round(double, scale) is bit-identical to the CPU path, e.g.
      // round(2.675, 2) == 2.68 by the same round(x * factor) / factor
      // trick; launched with no JIT dispatch and no wait.
      return aot::roundDouble(inputCol, scale_, factor_, stream, mr);
    }

    // Velox: round(DECIMAL(p, s), n) has type DECIMAL(p + 1, s) and leaves
    // the value unchanged when n >= s (DecimalMathFunctions.h). cuDF's
    // round_decimal returns scale -n, so the result is rescaled (and widened
    // when p + 1 crosses 18 digits) to the Velox type; at the top level the
    // finalize cast did this, inside if/coalesce/greatest the un-finalized
    // column met a scalar of the Velox type ("Both inputs must be of the same
    // type", copy.cu).
    const auto inputScale = -inputCol.type().scale();
    if (scale_ >= inputScale) {
      return cudf::cast(inputCol, resultType_, stream, mr);
    }
    auto rounded = cudf::round_decimal(
        inputCol, scale_, cudf::rounding_method::HALF_UP, stream, mr);
    if (rounded->type() == resultType_) {
      return rounded;
    }
    return cudf::cast(rounded->view(), resultType_, stream, mr);
  }

 private:
  const cudf::data_type resultType_;
  int32_t scale_ = 0;
  // 10^scale_.
  double factor_ = 1.0;
};

// A short-decimal result can still have a long-decimal operand. The divide
// kernels require matching column widths and cannot write a DECIMAL64 result
// from DECIMAL128 input.
cudf::data_type decimalDivisionWorkingType(
    cudf::data_type lhsType,
    cudf::data_type rhsType,
    cudf::data_type resultType) {
  const auto typeId = lhsType.id() == cudf::type_id::DECIMAL128 ||
          rhsType.id() == cudf::type_id::DECIMAL128 ||
          resultType.id() == cudf::type_id::DECIMAL128
      ? cudf::type_id::DECIMAL128
      : cudf::type_id::DECIMAL64;
  return cudf::data_type{typeId, resultType.scale()};
}

std::unique_ptr<cudf::column> finalizeDecimalDivision(
    std::unique_ptr<cudf::column> result,
    cudf::data_type resultType,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  if (result->type() == resultType) {
    return result;
  }
  return cudf::cast(result->view(), resultType, stream, mr);
}

class BinaryFunction : public CudfFunction {
 public:
  BinaryFunction(
      const core::TypedExprPtr& expr,
      cudf::binary_operator op,
      memory::MemoryPool* pool)
      : op_(op), type_(cudf_velox::veloxToCudfDataType(expr->type())) {
    if (cudf::is_fixed_point(type_) && isCheckedDecimalArithmeticOp(op_)) {
      decimalPrecision_ = getDecimalPrecision(expr->type());
    }
    VELOX_CHECK_EQ(
        expr->inputs().size(), 2, "binary function expects exactly 2 inputs");
    if (expr->inputs()[0]->isConstantKind()) {
      left_ = makeScalarFromConstantExpr(expr->inputs()[0], pool);
    } else if (expr->inputs()[1]->isConstantKind()) {
      right_ = makeScalarFromConstantExpr(expr->inputs()[1], pool);
    }

    VELOX_CHECK(
        !(left_ != nullptr && right_ != nullptr),
        "Binary function on two literals is not supported");
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    auto isComparisonOp = [](cudf::binary_operator op) {
      switch (op) {
        case cudf::binary_operator::EQUAL:
        case cudf::binary_operator::NOT_EQUAL:
        case cudf::binary_operator::GREATER:
        case cudf::binary_operator::GREATER_EQUAL:
        case cudf::binary_operator::LESS:
        case cudf::binary_operator::LESS_EQUAL:
          return true;
        default:
          return false;
      }
    };
    if (left_ == nullptr && right_ == nullptr) {
      if (op_ == cudf::binary_operator::DIV && cudf::is_fixed_point(type_)) {
        auto lhsView = asView(inputColumns[0]);
        auto rhsView = asView(inputColumns[1]);
        std::unique_ptr<cudf::column> lhsCast;
        std::unique_ptr<cudf::column> rhsCast;
        const auto workingType =
            decimalDivisionWorkingType(lhsView.type(), rhsView.type(), type_);
        if (workingType.id() == cudf::type_id::DECIMAL128) {
          if (lhsView.type().id() == cudf::type_id::DECIMAL64) {
            auto castType = cudf::data_type{
                cudf::type_id::DECIMAL128, lhsView.type().scale()};
            lhsCast = cudf::cast(lhsView, castType, stream, mr);
            lhsView = lhsCast->view();
          }
          if (rhsView.type().id() == cudf::type_id::DECIMAL64) {
            auto castType = cudf::data_type{
                cudf::type_id::DECIMAL128, rhsView.type().scale()};
            rhsCast = cudf::cast(rhsView, castType, stream, mr);
            rhsView = rhsCast->view();
          }
        }
        auto lhsScale = -lhsView.type().scale();
        auto rhsScale = -rhsView.type().scale();
        auto outScale = -type_.scale();
        auto aRescale = outScale - lhsScale + rhsScale;
        auto result =
            decimalDivide(lhsView, rhsView, workingType, aRescale, stream, mr);
        return finalizeDecimalDivision(std::move(result), type_, stream, mr);
      }
      auto lhsView = asView(inputColumns[0]);
      auto rhsView = asView(inputColumns[1]);
      if (isComparisonOp(op_) && cudf::is_fixed_point(lhsView.type()) &&
          cudf::is_fixed_point(rhsView.type())) {
        auto lhsScale = -lhsView.type().scale();
        auto rhsScale = -rhsView.type().scale();
        auto targetScale = lhsScale > rhsScale ? lhsScale : rhsScale;
        auto targetTypeId = (lhsView.type().id() == cudf::type_id::DECIMAL128 ||
                             rhsView.type().id() == cudf::type_id::DECIMAL128)
            ? cudf::type_id::DECIMAL128
            : cudf::type_id::DECIMAL64;
        auto targetType =
            cudf::data_type{targetTypeId, numeric::scale_type{-targetScale}};
        std::unique_ptr<cudf::column> lhsCast;
        std::unique_ptr<cudf::column> rhsCast;
        if (lhsView.type() != targetType) {
          lhsCast = cudf::cast(lhsView, targetType, stream, mr);
          lhsView = lhsCast->view();
        }
        if (rhsView.type() != targetType) {
          rhsCast = cudf::cast(rhsView, targetType, stream, mr);
          rhsView = rhsCast->view();
        }
        // @TODO Check for divide-by-zero as in the DECIMAL case above?
        return cudf::binary_operation(lhsView, rhsView, op_, type_, stream, mr);
      }
      if (cudf::is_fixed_point(type_)) {
        if (op_ == cudf::binary_operator::ADD ||
            op_ == cudf::binary_operator::SUB ||
            op_ == cudf::binary_operator::MUL ||
            op_ == cudf::binary_operator::MOD) {
          // Operands keep their own storage width and scale: the
          // overflow-checked kernel dispatches on the lhs, rhs and output
          // widths independently and rescales ADD/SUB/MOD operands to the
          // output scale itself, so both conversions stay inside the fail-fast
          // path instead of an unchecked cudf::cast here.
          // @TODO Check for divide-by-zero as in the DECIMAL case above?
          return decimalBinaryOperation(
              lhsView, rhsView, op_, type_, decimalPrecision_, stream, mr);
        }
      }
      // @TODO Check for divide-by-zero as in the DECIMAL case above?
      return cudf::binary_operation(lhsView, rhsView, op_, type_, stream, mr);
    } else if (left_ == nullptr) {
      if (op_ == cudf::binary_operator::DIV && cudf::is_fixed_point(type_)) {
        if (decimalScalarIsZero(*right_, stream)) {
          VELOX_USER_FAIL("Division by zero");
        }
        auto lhsView = asView(inputColumns[0]);
        const auto workingType =
            decimalDivisionWorkingType(lhsView.type(), right_->type(), type_);
        std::unique_ptr<cudf::column> lhsCast;
        if (lhsView.type().id() != workingType.id()) {
          lhsCast = cudf::cast(
              lhsView,
              cudf::data_type{workingType.id(), lhsView.type().scale()},
              stream,
              mr);
          lhsView = lhsCast->view();
        }
        auto lhsScale = -lhsView.type().scale();
        auto rhsScale = -right_->type().scale();
        auto outScale = -type_.scale();
        auto aRescale = outScale - lhsScale + rhsScale;
        auto result =
            decimalDivide(lhsView, *right_, workingType, aRescale, stream, mr);
        return finalizeDecimalDivision(std::move(result), type_, stream, mr);
      }
      auto lhsView = asView(inputColumns[0]);
      if (isComparisonOp(op_) && cudf::is_fixed_point(lhsView.type()) &&
          cudf::is_fixed_point(right_->type())) {
        auto lhsScale = -lhsView.type().scale();
        auto rhsScale = -right_->type().scale();
        auto targetScale = lhsScale > rhsScale ? lhsScale : rhsScale;
        auto targetTypeId = (lhsView.type().id() == cudf::type_id::DECIMAL128 ||
                             right_->type().id() == cudf::type_id::DECIMAL128)
            ? cudf::type_id::DECIMAL128
            : cudf::type_id::DECIMAL64;
        auto targetType =
            cudf::data_type{targetTypeId, numeric::scale_type{-targetScale}};
        std::unique_ptr<cudf::column> lhsCast;
        if (lhsView.type() != targetType) {
          lhsCast = cudf::cast(lhsView, targetType, stream, mr);
          lhsView = lhsCast->view();
        }
        if (right_->type() != targetType) {
          auto rhsScalar = castDecimalScalar(*right_, targetType, stream, mr);
          return cudf::binary_operation(
              lhsView, *rhsScalar, op_, type_, stream, mr);
        }
        return cudf::binary_operation(lhsView, *right_, op_, type_, stream, mr);
      }
      if (cudf::is_fixed_point(type_)) {
        if (op_ == cudf::binary_operator::ADD ||
            op_ == cudf::binary_operator::SUB ||
            op_ == cudf::binary_operator::MUL ||
            op_ == cudf::binary_operator::MOD) {
          // Operand widths and scales are handled by the checked kernel (see
          // the column/column path above).
          return decimalBinaryOperation(
              lhsView, *right_, op_, type_, decimalPrecision_, stream, mr);
        }
      }
      return cudf::binary_operation(
          asView(inputColumns[0]), *right_, op_, type_, stream, mr);
    }
    if (op_ == cudf::binary_operator::DIV && cudf::is_fixed_point(type_)) {
      auto rhsView = asView(inputColumns[0]);
      const auto workingType =
          decimalDivisionWorkingType(left_->type(), rhsView.type(), type_);
      std::unique_ptr<cudf::column> rhsCast;
      if (rhsView.type().id() != workingType.id()) {
        rhsCast = cudf::cast(
            rhsView,
            cudf::data_type{workingType.id(), rhsView.type().scale()},
            stream,
            mr);
        rhsView = rhsCast->view();
      }
      auto lhsScale = -left_->type().scale();
      auto rhsScale = -rhsView.type().scale();
      auto outScale = -type_.scale();
      auto aRescale = outScale - lhsScale + rhsScale;
      auto result =
          decimalDivide(*left_, rhsView, workingType, aRescale, stream, mr);
      return finalizeDecimalDivision(std::move(result), type_, stream, mr);
    }
    auto rhsView = asView(inputColumns[0]);
    if (isComparisonOp(op_) && cudf::is_fixed_point(left_->type()) &&
        cudf::is_fixed_point(rhsView.type())) {
      auto lhsScale = -left_->type().scale();
      auto rhsScale = -rhsView.type().scale();
      auto targetScale = lhsScale > rhsScale ? lhsScale : rhsScale;
      auto targetTypeId = (left_->type().id() == cudf::type_id::DECIMAL128 ||
                           rhsView.type().id() == cudf::type_id::DECIMAL128)
          ? cudf::type_id::DECIMAL128
          : cudf::type_id::DECIMAL64;
      auto targetType =
          cudf::data_type{targetTypeId, numeric::scale_type{-targetScale}};
      std::unique_ptr<cudf::column> rhsCast;
      if (rhsView.type() != targetType) {
        rhsCast = cudf::cast(rhsView, targetType, stream, mr);
        rhsView = rhsCast->view();
      }
      if (left_->type() != targetType) {
        auto lhsScalar = castDecimalScalar(*left_, targetType, stream, mr);
        return cudf::binary_operation(
            *lhsScalar, rhsView, op_, type_, stream, mr);
      }
      return cudf::binary_operation(*left_, rhsView, op_, type_, stream, mr);
    }
    if (cudf::is_fixed_point(type_)) {
      if (op_ == cudf::binary_operator::ADD ||
          op_ == cudf::binary_operator::SUB ||
          op_ == cudf::binary_operator::MUL ||
          op_ == cudf::binary_operator::MOD) {
        // Operand widths and scales are handled by the checked kernel (see the
        // column/column path above).
        return decimalBinaryOperation(
            *left_, rhsView, op_, type_, decimalPrecision_, stream, mr);
      }
    }
    return cudf::binary_operation(*left_, rhsView, op_, type_, stream, mr);
  }

 private:
  const cudf::binary_operator op_;
  const cudf::data_type type_;
  int32_t decimalPrecision_{0};
  std::unique_ptr<cudf::scalar> left_;
  std::unique_ptr<cudf::scalar> right_;
};

// @TODO 4/22/26
// Simplify or remove the logic in this class that handles constant-folding or
// short-circuiting of logical operations, once the cuDF expression optimizer
// enhancements land (Velox PR #17108, see also Velox Issue #17307).
class LogicalFunction : public CudfFunction {
 public:
  LogicalFunction(
      const core::TypedExprPtr& expr,
      cudf::binary_operator op,
      memory::MemoryPool* pool)
      : op_(op) {
    VELOX_CHECK_GE(
        expr->inputs().size(), 2, "Logical function expects at least 2 inputs");
    literals_.reserve(expr->inputs().size());
    for (const auto& input : expr->inputs()) {
      if (input->isConstantKind()) {
        VELOX_CHECK_EQ(
            input->type()->kind(),
            TypeKind::BOOLEAN,
            "Logical function only supports boolean literals");
        auto boolConst =
            toConstantVector(input, pool)->as<ConstantVector<bool>>();
        VELOX_CHECK_NOT_NULL(boolConst);
        if (!shortCircuitScalar_ && !boolConst->isNullAt(0)) {
          const bool v = boolConst->valueAt(0);
          if ((op_ == cudf::binary_operator::NULL_LOGICAL_AND && !v) ||
              (op_ == cudf::binary_operator::NULL_LOGICAL_OR && v)) {
            // If we encounter non-null false (for AND) or true (for OR), we
            // know what the final result must be, although it will still need
            // to be expanded to a column the same size as the input columns. No
            // need to continue capturing literals in that case.
            shortCircuitScalar_ = makeScalarFromConstantExpr(input, pool);
            break;
          }
        }
        literals_.push_back(makeScalarFromConstantExpr(input, pool));
      } else {
        literals_.push_back(nullptr);
      }
    }
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    // If there are no input columns, the result is a scalar.
    const size_t rowCount =
        inputColumns.empty() ? 1 : asView(inputColumns[0]).size();

    // If we determined a short-circuit result in the constructor, we
    // return it directly here, expanded to the size of the input
    // columns if not all the inputs are literals.
    if (shortCircuitScalar_) {
      return cudf::make_column_from_scalar(
          *shortCircuitScalar_, rowCount, stream, mr);
    }

    // Now build the vector of actual operands, each of which is either a
    // pre-computed literal or an input column.
    struct Operand {
      const cudf::scalar* scalar;
      cudf::column_view column;
    };
    std::vector<Operand> operands;
    operands.reserve(literals_.size());
    size_t columnIndex = 0;
    for (const auto& literal : literals_) {
      if (literal) {
        operands.push_back(Operand{literal.get(), {}});
      } else {
        VELOX_CHECK_LT(columnIndex, inputColumns.size());
        operands.push_back(
            Operand{nullptr, asView(inputColumns[columnIndex++])});
      }
    }

    // There must be at least one operand.
    VELOX_CHECK(!operands.empty());

    // If there is only one operand, we can return it directly,
    // again expanded to the size of the input columns if needed.
    if (operands.size() == 1) {
      const auto& only = operands[0];
      if (only.scalar) {
        return cudf::make_column_from_scalar(
            *only.scalar, rowCount, stream, mr);
      }
      return ColumnOrView(only.column);
    }

    // If we get this far, we have at least two operands. We can
    // now compute the result by iterating over the operands and
    // applying the binary operator to each pair of operands.
    const auto& left = operands[0];
    const auto& right = operands[1];
    std::unique_ptr<cudf::column> result;
    if (left.scalar && right.scalar) {
      // This case may still happen even in the case where a short-circuit
      // result was not determined in the constructor, for example, if the
      // inputs are 'true OR true' or 'false AND false'.
      auto tmp =
          cudf::make_column_from_scalar(*left.scalar, rowCount, stream, mr);
      result = cudf::binary_operation(
          tmp->view(), *right.scalar, op_, kBoolType, stream, mr);
    } else if (left.scalar) {
      result = cudf::binary_operation(
          *left.scalar, right.column, op_, kBoolType, stream, mr);
    } else if (right.scalar) {
      result = cudf::binary_operation(
          left.column, *right.scalar, op_, kBoolType, stream, mr);
    } else {
      result = cudf::binary_operation(
          left.column, right.column, op_, kBoolType, stream, mr);
    }
    for (size_t i = 2; i < operands.size(); ++i) {
      const auto& next = operands[i];
      if (next.scalar) {
        result = cudf::binary_operation(
            result->view(), *next.scalar, op_, kBoolType, stream, mr);
      } else {
        result = cudf::binary_operation(
            result->view(), next.column, op_, kBoolType, stream, mr);
      }
    }
    return result;
  }

 private:
  static constexpr cudf::data_type kBoolType{cudf::type_id::BOOL8};
  const cudf::binary_operator op_;
  std::unique_ptr<cudf::scalar> shortCircuitScalar_;
  std::vector<std::unique_ptr<cudf::scalar>> literals_;
};

class UnaryFunction : public CudfFunction {
 public:
  UnaryFunction(const core::TypedExprPtr& expr, cudf::unary_operator op)
      : op_(op) {
    VELOX_CHECK_EQ(
        expr->inputs().size(), 1, "Unary function expects exactly 1 input");
    VELOX_CHECK(
        !expr->inputs()[0]->isConstantKind(),
        "Unary function on literal input is not supported");
    // @TODO (seves 1/28/26)
    // binary functions require at least ONE input to be non-literal
    // do we need to support unary functions with ONLY a literal input?
    // assuming not for now
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    return cudf::unary_operation(asView(inputColumns[0]), op_, stream, mr);
  }

 private:
  const cudf::unary_operator op_;
};

class BetweenFunction : public CudfFunction {
 public:
  BetweenFunction(const core::TypedExprPtr& expr, memory::MemoryPool* pool) {
    // must have exactly three inputs: value, min, max
    VELOX_CHECK_EQ(
        expr->inputs().size(), 3, "Between function expects exactly 3 inputs");
    // value must not be a literal
    VELOX_CHECK(
        !expr->inputs()[0]->isConstantKind(),
        "Between function with literal input is not supported");
    if (expr->inputs()[1]->isConstantKind()) {
      // min is a literal
      minLiteral_ = makeScalarFromConstantExpr(expr->inputs()[1], pool);
    }
    if (expr->inputs()[2]->isConstantKind()) {
      // max is a literal
      maxLiteral_ = makeScalarFromConstantExpr(expr->inputs()[2], pool);
    }
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    // return (value >= min) && (value <= max)
    std::unique_ptr<cudf::column> geResultColumn, leResultColumn;
    if (minLiteral_) {
      geResultColumn = cudf::binary_operation(
          asView(inputColumns[0]),
          *minLiteral_,
          cudf::binary_operator::GREATER_EQUAL,
          kBoolType,
          stream,
          mr);
    } else {
      geResultColumn = cudf::binary_operation(
          asView(inputColumns[0]),
          asView(inputColumns[1]),
          cudf::binary_operator::GREATER_EQUAL,
          kBoolType,
          stream,
          mr);
    }
    if (maxLiteral_) {
      leResultColumn = cudf::binary_operation(
          asView(inputColumns[0]),
          *maxLiteral_,
          cudf::binary_operator::LESS_EQUAL,
          kBoolType,
          stream,
          mr);
    } else {
      leResultColumn = cudf::binary_operation(
          asView(inputColumns[0]),
          asView(inputColumns[minLiteral_ ? 1 : 2]),
          cudf::binary_operator::LESS_EQUAL,
          kBoolType,
          stream,
          mr);
    }
    return cudf::binary_operation(
        geResultColumn->view(),
        leResultColumn->view(),
        cudf::binary_operator::LOGICAL_AND,
        kBoolType,
        stream,
        mr);
  }

 private:
  static constexpr cudf::data_type kBoolType{cudf::type_id::BOOL8};
  std::unique_ptr<cudf::scalar> minLiteral_;
  std::unique_ptr<cudf::scalar> maxLiteral_;
};

template <TypeKind Kind>
static VectorPtr foldConstantPair(
    const VectorPtr& a,
    const VectorPtr& b,
    cudf::binary_operator op) {
  using T = typename TypeTraits<Kind>::NativeType;
  if (a->isNullAt(0))
    return b;
  if (b->isNullAt(0))
    return a;
  auto aVal = a->as<ConstantVector<T>>()->value();
  auto bVal = b->as<ConstantVector<T>>()->value();
  bool bWins =
      (op == cudf::binary_operator::NULL_MAX) ? (bVal > aVal) : (bVal < aVal);
  return bWins ? b : a;
}

class GreatestLeastFunction : public CudfFunction {
 public:
  GreatestLeastFunction(
      const core::TypedExprPtr& expr,
      cudf::binary_operator op,
      memory::MemoryPool* pool)
      : op_(op), type_(cudf_velox::veloxToCudfDataType(expr->type())) {
    VELOX_CHECK_GE(
        expr->inputs().size(),
        2,
        "Greatest/Least function expects at least 2 inputs");
    // Separate column inputs (into order_) from constant inputs (folded into
    // a single scalar). Column indices refer to positions in the packed
    // inputColumns vector that eval() receives (which excludes literals).
    std::vector<VectorPtr> constValues;
    size_t columnIndex = 0;
    for (const auto& input : expr->inputs()) {
      if (input->isConstantKind()) {
        auto constValue = toConstantVector(input, pool);
        // Patch 98-rewrites: a NULL constant makes every row NULL (Presto's
        // greatest and least are NULL where any argument is NULL) whatever
        // the other constants are; foldConstantPair() would drop it for a
        // non-null one. Known on the host here, so eval() never reads a
        // scalar's validity back from the device.
        if (constValue->isNullAt(0)) {
          constantIsNull_ = true;
        }
        constValues.push_back(std::move(constValue));
      } else {
        order_.push_back(columnIndex++);
      }
    }
    // Fold all constant values into a single scalar on the host.
    if (!constValues.empty() && !constantIsNull_) {
      auto winner = constValues[0];
      for (size_t i = 1; i < constValues.size(); ++i) {
        winner = VELOX_DYNAMIC_SCALAR_TYPE_DISPATCH(
            foldConstantPair, winner->typeKind(), winner, constValues[i], op);
      }
      foldedScalar_ = makeScalarFromConstantExpr(
          std::make_shared<core::ConstantTypedExpr>(winner), pool);
    }
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    // Patch 98-rewrites: Presto's greatest and least are NULL where any
    // argument is NULL (ExtremeValueFunction::call takes non-null arguments
    // only), while cuDF's NULL_MAX and NULL_MIN skip a NULL operand: a NULL
    // among the constants makes every row NULL (one row when every argument
    // is a constant), and the nulls of the column arguments are merged into
    // the result below.
    if (constantIsNull_) {
      const auto numRows =
          order_.empty() ? 1 : asView(inputColumns[order_[0]]).size();
      auto nullScalar =
          cudf::make_default_constructed_scalar(type_, stream, mr);
      return cudf::make_column_from_scalar(*nullScalar, numRows, stream, mr);
    }

    // All inputs were constant -- return the pre-folded scalar as a column.
    if (order_.empty()) {
      return cudf::make_column_from_scalar(*foldedScalar_, 1, stream, mr);
    }

    // Accumulate across column inputs.
    std::unique_ptr<cudf::column> result;
    for (size_t i = 1; i < order_.size(); ++i) {
      cudf::column_view lhs =
          result ? result->view() : asView(inputColumns[order_[0]]);
      result = cudf::binary_operation(
          lhs, asView(inputColumns[order_[i]]), op_, type_, stream, mr);
    }

    // Apply the folded constant as a final (column, scalar) operation.
    if (foldedScalar_) {
      cudf::column_view lhs =
          result ? result->view() : asView(inputColumns[order_[0]]);
      result =
          cudf::binary_operation(lhs, *foldedScalar_, op_, type_, stream, mr);
    }
    // At least two arguments: two or more columns, or a column and the folded
    // constant, so a binary operation ran.
    VELOX_CHECK_NOT_NULL(result);
    std::vector<cudf::column_view> nullSources;
    nullSources.reserve(order_.size());
    for (const auto index : order_) {
      nullSources.push_back(asView(inputColumns[index]));
    }
    mergeNullSourceNullsIntoResult(*result, nullSources, stream, mr);
    return result;
  }

 private:
  const cudf::binary_operator op_;
  const cudf::data_type type_;
  std::unique_ptr<cudf::scalar> foldedScalar_;
  std::vector<size_t> order_;
  // Patch 98-rewrites: a NULL among the constant arguments.
  bool constantIsNull_{false};
};

namespace {

// Patch 98-rewrites: a constant ARRAY the GPU holds as a cudf::list_scalar
// (NULL, ARRAY[] or a literal list; Presto plans CAST(ARRAY[] AS
// ARRAY(VARCHAR)) and ARRAY['Code not reported'] as such constants): an array
// of a plain scalar element type that the Arrow interop carries. Decimal,
// TIMESTAMP, DATE, interval and nested elements stay on the CPU.
bool isListConstantSupported(const TypePtr& type) {
  if (!type->isArray()) {
    return false;
  }
  const auto& elementType = type->asArray().elementType();
  switch (elementType->kind()) {
    case TypeKind::BOOLEAN:
    case TypeKind::TINYINT:
    case TypeKind::SMALLINT:
    case TypeKind::INTEGER:
    case TypeKind::BIGINT:
    case TypeKind::REAL:
    case TypeKind::DOUBLE:
    case TypeKind::VARCHAR:
      return isPlainType(elementType);
    default:
      return false;
  }
}

bool supportsImplicitNullElse(const TypePtr& type) {
  // Interval constant scalars differ from the cuDF storage type used for the
  // implicit null ELSE.
  if (type->isIntervalYearMonth() || type->isIntervalDayTime()) {
    return false;
  }
  // Patch 98-rewrites: the implicit NULL ELSE of an ARRAY result is a NULL
  // list scalar (makeNullListScalar()).
  if (isListConstantSupported(type)) {
    return true;
  }
  switch (type->kind()) {
    case TypeKind::BOOLEAN:
    case TypeKind::TINYINT:
    case TypeKind::SMALLINT:
    case TypeKind::INTEGER:
    case TypeKind::BIGINT:
    case TypeKind::REAL:
    case TypeKind::DOUBLE:
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
    case TypeKind::TIMESTAMP:
      return true;
    case TypeKind::HUGEINT:
      return type->isDecimal();
    default:
      return false;
  }
}

// True when every constant input of 'expr' has a cuDF scalar: the special
// forms below materialise their constant operands with
// makeScalarFromConstantExpr() in their constructors.
bool constantInputsHaveCudfScalar(const core::TypedExprPtr& expr) {
  for (const auto& input : expr->inputs()) {
    if (input->isConstantKind() && !hasCudfScalar(input->type())) {
      return false;
    }
  }
  return true;
}

// Patch 98-datetime: the cuDF type of a conditional's result: INT64 for a
// TIMESTAMP WITH TIME ZONE, whose packed values the branches copy as they are
// (tryVeloxToCudfDataType() maps the type to nothing).
cudf::data_type conditionalResultCudfType(const TypePtr& type) {
  if (isTimestampWithTimeZoneType(type)) {
    return cudf::data_type{cudf::type_id::INT64};
  }
  return cudf_velox::veloxToCudfDataType(type);
}

// Patch 98-rewrites: hasCudfScalar(), or a constant ARRAY held as a
// cudf::list_scalar; for the special forms that take one (if/switch,
// coalesce).
bool hasCudfScalarOrList(const TypePtr& type) {
  return hasCudfScalar(type) || isListConstantSupported(type);
}

bool constantInputsHaveCudfScalarOrList(const core::TypedExprPtr& expr) {
  for (const auto& input : expr->inputs()) {
    if (input->isConstantKind() && !hasCudfScalarOrList(input->type())) {
      return false;
    }
  }
  return true;
}

// Patch 98-rewrites: an invalid (NULL) cudf::list_scalar over the element type
// of 'arrayType': a NULL array constant, and the implicit NULL ELSE of a CASE
// of ARRAY type, which cudf::make_default_constructed_scalar cannot make.
std::unique_ptr<cudf::scalar> makeNullListScalar(const TypePtr& arrayType) {
  VELOX_CHECK(
      isListConstantSupported(arrayType),
      "No cuDF list scalar for a constant of type {}",
      arrayType->toString());
  auto stream = getDefaultStreamForCurrentThread();
  auto mr = get_temp_mr();
  auto elements = cudf::make_empty_column(
      veloxToCudfDataType(arrayType->asArray().elementType()));
  auto scalar = std::make_unique<cudf::list_scalar>(
      elements->view(), /*is_valid=*/false, stream, mr);
  stream.sync();
  return scalar;
}

// Patch 98-rewrites: the cudf::list_scalar of a constant ARRAY expression:
// invalid for NULL, without elements for ARRAY[], otherwise the elements of
// the literal, brought to the device through the Arrow interop as the one row
// of a table (as makeRepeatedArrayColumn() in ArrayAccessFunctions.cpp does
// for element_at over a literal array).
std::unique_ptr<cudf::scalar> makeListScalarFromConstantExpr(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* pool) {
  VELOX_CHECK(expr->isConstantKind());
  const auto& type = expr->type();
  VELOX_CHECK(
      isListConstantSupported(type),
      "No cuDF list scalar for a constant of type {}: {}",
      type->toString(),
      expr->toString());
  if (expr->asUnchecked<core::ConstantTypedExpr>()->isNull()) {
    return makeNullListScalar(type);
  }
  auto stream = getDefaultStreamForCurrentThread();
  auto mr = get_temp_mr();
  const auto elementType =
      veloxToCudfDataType(type->asArray().elementType());
  // The one array value as a flat one-row ArrayVector.
  auto constantVector = toConstantVector(expr, pool);
  auto* vectorPool = constantVector->pool();
  auto literalArray = BaseVector::create(type, 1, vectorPool);
  SelectivityVector singleRow(1);
  std::vector<vector_size_t> sourceRows(1, 0);
  literalArray->copy(constantVector.get(), singleRow, sourceRows.data());
  auto* arrayVector = literalArray->as<ArrayVector>();
  VELOX_CHECK_NOT_NULL(arrayVector);
  if (arrayVector->sizeAt(0) == 0) {
    auto scalar = std::make_unique<cudf::list_scalar>(
        cudf::make_empty_column(elementType)->view(),
        /*is_valid=*/true,
        stream,
        mr);
    stream.sync();
    return scalar;
  }
  auto rowVector = std::make_shared<RowVector>(
      vectorPool,
      ROW({"literal_array"}, {type}),
      BufferPtr(nullptr),
      1,
      std::vector<VectorPtr>{literalArray});
  auto table = with_arrow::toCudfTable(rowVector, vectorPool, stream, mr);
  auto columns = table->release();
  VELOX_CHECK_EQ(columns.size(), 1);
  const cudf::lists_column_view lists(columns[0]->view());
  auto scalar = std::make_unique<cudf::list_scalar>(
      lists.get_sliced_child(stream), /*is_valid=*/true, stream, mr);
  stream.sync();
  return scalar;
}

// Patch 98-rewrites: the scalar of a constant operand of a special form: a
// cudf::list_scalar for an ARRAY, else makeScalarFromConstantExpr().
std::unique_ptr<cudf::scalar> makeScalarOrListFromConstantExpr(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* pool) {
  return expr->type()->isArray() ? makeListScalarFromConstantExpr(expr, pool)
                                 : makeScalarFromConstantExpr(expr, pool);
}

} // namespace

class SwitchFunction : public CudfFunction {
 public:
  SwitchFunction(const core::TypedExprPtr& expr, memory::MemoryPool* pool)
      : resultType_(conditionalResultCudfType(expr->type())),
        hasElseClause_(expr->inputs().size() == 3) {
    VELOX_CHECK(
        expr->inputs().size() == 2 || expr->inputs().size() == 3,
        "Single-branch CASE expects 2 or 3 inputs");
    VELOX_CHECK_EQ(
        expr->inputs()[0]->type()->kind(),
        TypeKind::BOOLEAN,
        "The switch condition result type should be boolean");
    VELOX_CHECK(
        !expr->inputs()[0]->isConstantKind(),
        "The condition should not be constant");
    // Patch 98-rewrites: a constant ARRAY branch (NULL, ARRAY[] or a literal
    // list) is a cudf::list_scalar.
    if (expr->inputs()[1]->isConstantKind()) {
      left_ = makeScalarOrListFromConstantExpr(expr->inputs()[1], pool);
    }
    if (hasElseClause_ && expr->inputs()[2]->isConstantKind()) {
      right_ = makeScalarOrListFromConstantExpr(expr->inputs()[2], pool);
    } else if (!hasElseClause_ && expr->type()->isArray()) {
      // Patch 98-rewrites: the implicit NULL ELSE of an ARRAY result, which
      // cudf::make_default_constructed_scalar cannot make.
      right_ = makeNullListScalar(expr->type());
    }
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    std::unique_ptr<cudf::scalar> nullElse;
    const auto* right = right_.get();
    if (!hasElseClause_ && right == nullptr) {
      nullElse = cudf::make_default_constructed_scalar(resultType_, stream, mr);
      right = nullElse.get();
    }
    // cudf::copy_if_else requires identical operand types (including the
    // decimal scale); a branch produced by a GPU function at another scale
    // or width is brought to the result type first.
    for (size_t i = 1; i < inputColumns.size(); ++i) {
      if (asView(inputColumns[i]).type() != resultType_) {
        inputColumns[i] =
            cudf::cast(asView(inputColumns[i]), resultType_, stream, mr);
      }
    }
    if (left_ == nullptr && right == nullptr) {
      return cudf::copy_if_else(
          asView(inputColumns[1]),
          asView(inputColumns[2]),
          asView(inputColumns[0]),
          stream,
          mr);
    } else if (left_ == nullptr) {
      return cudf::copy_if_else(
          asView(inputColumns[1]), *right, asView(inputColumns[0]), stream, mr);
    } else if (right == nullptr) {
      return cudf::copy_if_else(
          *left_, asView(inputColumns[1]), asView(inputColumns[0]), stream, mr);
    }
    // right != null and left != null
    return cudf::copy_if_else(
        *left_, *right, asView(inputColumns[0]), stream, mr);
  }

 private:
  const cudf::data_type resultType_;
  const bool hasElseClause_;
  std::unique_ptr<cudf::scalar> left_;
  std::unique_ptr<cudf::scalar> right_;
};

class CoalesceFunction : public CudfFunction {
 public:
  CoalesceFunction(const core::TypedExprPtr& expr, memory::MemoryPool* pool)
      : resultType_(conditionalResultCudfType(expr->type())),
        isList_(expr->type()->isArray()) {
    // Storing the first literal that appears in inputs because we don't need to
    // process after that. This is the last fallback.
    numColumnsBeforeLiteral_ = expr->inputs().size();
    for (size_t i = 0; i < expr->inputs().size(); ++i) {
      const auto& input = expr->inputs()[i];
      if (input->isConstantKind()) {
        const auto* c = input->asUnchecked<core::ConstantTypedExpr>();
        if (!c->isNull()) {
          // Patch 98-rewrites: COALESCE(array, ARRAY[]) holds its fallback as
          // a cudf::list_scalar.
          literalScalar_ = makeScalarOrListFromConstantExpr(input, pool);
          numColumnsBeforeLiteral_ = i;
          break;
        }
      }
    }
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    // Coalesce is practically a cudf::replace_nulls over multiple columns.
    // Starting from first column, we keep calling replace nulls with
    // subsequent cols until we get an all valid col or run out of columns

    // If a literal comes before any column input, fill the result with it.
    if (literalScalar_ && numColumnsBeforeLiteral_ == 0) {
      if (inputColumns.empty()) {
        // We need at least one column to tell us the required output size
        VELOX_NYI("coalesce with only literal inputs is not supported");
      }
      auto size = asView(inputColumns[0]).size();
      return cudf::make_column_from_scalar(*literalScalar_, size, stream, mr);
    }

    VELOX_CHECK(
        !inputColumns.empty(),
        "coalesce requires at least one non-literal input");
    // cudf::replace_nulls requires identical operand types (including the
    // decimal scale); bring every operand to the result type first.
    for (auto& input : inputColumns) {
      if (asView(input).type() != resultType_) {
        input = cudf::cast(asView(input), resultType_, stream, mr);
      }
    }
    ColumnOrView result = asView(inputColumns[0]);
    if (std::holds_alternative<std::unique_ptr<cudf::column>>(
            inputColumns[0])) {
      // Preserve an owned subexpression result instead of returning a view
      // that dangles when FunctionExpression destroys its temporary results.
      result =
          std::move(std::get<std::unique_ptr<cudf::column>>(inputColumns[0]));
    }
    size_t stop = std::min(numColumnsBeforeLiteral_, inputColumns.size());
    for (size_t i = 1; i < stop && asView(result).has_nulls(); ++i) {
      result =
          replaceNulls(asView(result), asView(inputColumns[i]), stream, mr);
    }

    if (literalScalar_ && asView(result).has_nulls()) {
      result = replaceNulls(asView(result), *literalScalar_, stream, mr);
    }

    return result;
  }

 private:
  // Patch 98-rewrites: cudf::replace_nulls has no LIST specialisation; a list
  // result takes its replacement (a column or a list scalar) through
  // copy_if_else on the rows that are valid.
  template <typename Replacement>
  std::unique_ptr<cudf::column> replaceNulls(
      cudf::column_view input,
      const Replacement& replacement,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const {
    if (!isList_) {
      return cudf::replace_nulls(input, replacement, stream, mr);
    }
    auto valid = cudf::is_valid(input, stream, get_temp_mr());
    return cudf::copy_if_else(input, replacement, valid->view(), stream, mr);
  }

  const cudf::data_type resultType_;
  const bool isList_;
  size_t numColumnsBeforeLiteral_;
  std::unique_ptr<cudf::scalar> literalScalar_;
};

class ExtractComponentFunction : public CudfFunction {
 public:
  ExtractComponentFunction(
      const core::TypedExprPtr& expr,
      cudf::datetime::datetime_component component)
      : component_(component) {
    VELOX_CHECK_EQ(
        expr->inputs().size(), 1, "extract expects exactly 1 input column");
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    auto inputCol = asView(inputColumns[0]);
    return cudf::datetime::extract_datetime_component(
        inputCol, component_, stream, mr);
  }

 private:
  cudf::datetime::datetime_component component_;
};

// Builds an ExtractComponentFunction for a fixed datetime component, avoiding a
// near-identical registration lambda for every component (year, month, ...).
struct ExtractComponentFactory {
  cudf::datetime::datetime_component component;

  std::shared_ptr<CudfFunction> operator()(
      const std::string&,
      const core::TypedExprPtr& expr,
      memory::MemoryPool*) const {
    return std::make_shared<ExtractComponentFunction>(expr, component);
  }
};

class QuarterFunction : public CudfFunction {
 public:
  explicit QuarterFunction(const core::TypedExprPtr& expr) {
    VELOX_CHECK_EQ(
        expr->inputs().size(), 1, "quarter expects exactly 1 input column");
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    auto inputCol = asView(inputColumns[0]);
    return cudf::datetime::extract_quarter(inputCol, stream, mr);
  }
};

class DayOfYearFunction : public CudfFunction {
 public:
  explicit DayOfYearFunction(const core::TypedExprPtr& expr) {
    VELOX_CHECK_EQ(
        expr->inputs().size(), 1, "day_of_year expects exactly 1 input column");
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    auto inputCol = asView(inputColumns[0]);
    return cudf::datetime::day_of_year(inputCol, stream, mr);
  }
};

class WeekFunction : public CudfFunction {
 public:
  explicit WeekFunction(const core::TypedExprPtr& expr) {
    VELOX_CHECK_EQ(
        expr->inputs().size(), 1, "week expects exactly 1 input column");
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    auto inputCol = asView(inputColumns[0]);
    auto weekStrings = cudf::strings::from_timestamps(
        inputCol, "%V", cudf::strings_column_view{}, stream, mr);
    return cudf::strings::to_integers(
        cudf::strings_column_view(weekStrings->view()),
        cudf::data_type(cudf::type_id::INT32),
        stream,
        mr);
  }
};

class YearOfWeekFunction : public CudfFunction {
 public:
  explicit YearOfWeekFunction(const core::TypedExprPtr& expr) {
    VELOX_CHECK_EQ(
        expr->inputs().size(),
        1,
        "year_of_week expects exactly 1 input column");
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    auto inputCol = asView(inputColumns[0]);
    auto yearStrings = cudf::strings::from_timestamps(
        inputCol, "%G", cudf::strings_column_view{}, stream, mr);
    return cudf::strings::to_integers(
        cudf::strings_column_view(yearStrings->view()),
        cudf::data_type(cudf::type_id::INT32),
        stream,
        mr);
  }
};

class LengthFunction : public CudfFunction {
 public:
  explicit LengthFunction(const core::TypedExprPtr& expr) {
    VELOX_CHECK_EQ(
        expr->inputs().size(), 1, "length expects exactly 1 input column");
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    auto inputCol = asView(inputColumns[0]);
    return cudf::strings::count_characters(inputCol, stream, mr);
  }
};

class LowerFunction : public CudfFunction {
 public:
  explicit LowerFunction(const core::TypedExprPtr& expr) {
    VELOX_CHECK_EQ(
        expr->inputs().size(), 1, "lower expects exactly 1 input column");
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    auto inputCol = asView(inputColumns[0]);
    return cudf::strings::to_lower(inputCol, stream, mr);
  }
};

class UpperFunction : public CudfFunction {
 public:
  explicit UpperFunction(const core::TypedExprPtr& expr) {
    VELOX_CHECK_EQ(
        expr->inputs().size(), 1, "upper expects exactly 1 input column");
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    auto inputCol = asView(inputColumns[0]);
    return cudf::strings::to_upper(inputCol, stream, mr);
  }
};

// replace(target_str, search_str[, replacement_str]): replaces every
// occurrence of search_str in target_str with replacement_str. With only
// search_str it removes search_str (i.e. an empty replacement). Backed by
// cudf::strings::replace with a maxrepl of -1 so all occurrences are replaced.
// Only a constant, non-empty search_str and constant replacement_str are
// allowed.
class ReplaceFunction : public CudfFunction {
 public:
  ReplaceFunction(const core::TypedExprPtr& expr, memory::MemoryPool* pool) {
    VELOX_CHECK(
        expr->inputs().size() == 2 || expr->inputs().size() == 3,
        "replace expects 2 or 3 inputs");

    // Search is a constant per the registered signatures; read it once here.
    // canEvaluate declines an empty search, so enforce that invariant here too
    // rather than let it surface as a raw cudf error deeper in eval.
    auto searchValue = toConstantVector(expr->inputs()[1], pool);
    searchIsNull_ = searchValue->isNullAt(0);
    if (!searchIsNull_) {
      search_ = searchValue->toString(0);
      VELOX_CHECK(!search_.empty(), "replace search must not be empty");
    }

    // The 3-argument form carries a constant replacement; the 2-argument form
    // removes the search, which is an empty, non-null replacement.
    if (expr->inputs().size() == 3) {
      auto replacementValue = toConstantVector(expr->inputs()[2], pool);
      replacementIsNull_ = replacementValue->isNullAt(0);
      if (!replacementIsNull_) {
        replacement_ = replacementValue->toString(0);
      }
    }
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    VELOX_CHECK(
        !inputColumns.empty(),
        "replace requires at least one non-literal input column");
    // inputColumns holds only non-literal children, so the string column is the
    // first (and only) entry and determines the output row count.
    auto inputCol = asView(inputColumns[0]);

    // replace(x, NULL, y) and replace(x, s, NULL) are NULL for every row.
    // Match Velox null propagation by producing an all-null varchar column.
    if (searchIsNull_ || replacementIsNull_) {
      cudf::string_scalar nullString("", false, stream, mr);
      return cudf::make_column_from_scalar(
          nullString, inputCol.size(), stream, mr);
    }

    const cudf::strings_column_view stringsView(inputCol);
    cudf::string_scalar searchScalar(search_, true, stream, mr);
    cudf::string_scalar replacementScalar(replacement_, true, stream, mr);
    // maxrepl == -1 replaces all occurrences. Nulls in the input column
    // propagate to a null result.
    return cudf::strings::replace(
        stringsView, searchScalar, replacementScalar, -1, stream, mr);
  }

 private:
  // Constant search value, valid only when searchIsNull_ is false.
  std::string search_;
  // Constant replacement value; empty for the 2-argument form, valid only when
  // replacementIsNull_ is false.
  std::string replacement_;
  // Set when the constant search argument is null.
  bool searchIsNull_{false};
  // Set when the constant replacement argument is null.
  bool replacementIsNull_{false};
};

class LikeFunction : public CudfFunction {
 public:
  LikeFunction(const core::TypedExprPtr& expr, memory::MemoryPool* pool) {
    VELOX_CHECK(
        expr->inputs().size() == 2 || expr->inputs().size() == 3,
        "like expects 2 or 3 inputs");

    if (expr->inputs()[0]->isConstantKind()) {
      inputIsConstant_ = true;
      auto inputValue = toConstantVector(expr->inputs()[0], pool);
      inputIsNull_ = inputValue->isNullAt(0);
      if (!inputIsNull_) {
        input_ = inputValue->toString(0);
      }
    }

    if (expr->inputs()[1]->isConstantKind()) {
      patternIsConstant_ = true;
      auto patternValue = toConstantVector(expr->inputs()[1], pool);
      patternIsNull_ = patternValue->isNullAt(0);
      if (!patternIsNull_) {
        pattern_ = patternValue->toString(0);
      }
    }

    VELOX_CHECK(
        !(inputIsConstant_ && patternIsConstant_),
        "like with constant input and pattern is not supported by the cuDF "
        "evaluator because there is no input column to derive the output row "
        "count from");

    hasEscape_ = expr->inputs().size() == 3;
    if (hasEscape_) {
      VELOX_CHECK(
          expr->inputs()[2]->isConstantKind(),
          "like escape must be a constant");
      auto escapeValue = toConstantVector(expr->inputs()[2], pool);
      escapeIsNull_ = escapeValue->isNullAt(0);
      if (!escapeIsNull_) {
        escape_ = escapeValue->toString(0);
        if (!patternIsConstant_ && escape_.size() == 1) {
          // Column-pattern LIKE ESCAPE reuses the same three legal escape
          // sequences for every batch, so cache those tiny helper columns once
          // here. Constant patterns are validated on the host and don't need
          // these columns.
          auto stream = getDefaultStreamForCurrentThread();
          auto mr = get_temp_mr();
          targetsColumn_ = makeEscapeTargetsColumn(escape_[0], stream, mr);
          replacementsColumn_ = makeEscapeReplacementsColumn(stream, mr);
        }
      }
    }
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    size_t nextInput = 0;
    VELOX_CHECK(
        !inputColumns.empty(),
        "like requires at least one non-literal input column");
    // inputColumns only contains non-literal children, so the first entry
    // determines the output row count even when the input itself is constant.
    auto outputRowCount = asView(inputColumns[0]).size();

    std::unique_ptr<cudf::column> inputColumnHolder;
    cudf::column_view inputCol;
    if (inputIsConstant_) {
      cudf::string_scalar inputScalar(input_, !inputIsNull_, stream, mr);
      inputColumnHolder = cudf::make_column_from_scalar(
          inputScalar, outputRowCount, stream, mr);
      inputCol = inputColumnHolder->view();
    } else {
      inputCol = asView(inputColumns[nextInput++]);
    }

    auto makeAllNullResult = [&]() {
      // Match Velox CPU null propagation for constant null pattern/escape
      // inputs by producing a fully null boolean column.
      auto nullScalar = cudf::numeric_scalar<bool>(false, false, stream, mr);
      return cudf::make_column_from_scalar(
          nullScalar, inputCol.size(), stream, mr);
    };

    if (patternIsConstant_ && patternIsNull_) {
      return makeAllNullResult();
    }
    if (hasEscape_ && escapeIsNull_) {
      return makeAllNullResult();
    }

    char escapeChar{0};
    if (hasEscape_) {
      VELOX_USER_CHECK_EQ(
          escape_.size(), 1, "Escape string must be a single character");
      escapeChar = escape_[0];
    }

    if (patternIsConstant_) {
      if (hasEscape_) {
        validateConstantPattern(pattern_, escapeChar);
      }
      return cudf::strings::like(inputCol, pattern_, escape_, stream, mr);
    }

    auto patternCol = asView(inputColumns[nextInput]);
    if (hasEscape_) {
      validatePatternColumn(patternCol, escapeChar, stream, mr);
    }

    std::unique_ptr<cudf::column> sanitizedPatternHolder;
    auto sanitizedPattern = patternCol;
    if (patternCol.has_nulls()) {
      // libcudf rejects null pattern rows for column/column LIKE. Replace them
      // only for the LIKE call after validation so the temporary column
      // overlaps less with the validation intermediates above.
      cudf::string_scalar emptyPattern("", true, stream, mr);
      sanitizedPatternHolder =
          cudf::replace_nulls(patternCol, emptyPattern, stream, mr);
      sanitizedPattern = sanitizedPatternHolder->view();
    }

    cudf::string_scalar escapeScalar(escape_, true, stream, mr);
    auto result = cudf::strings::like(
        inputCol, sanitizedPattern, escapeScalar, stream, mr);
    sanitizedPatternHolder.reset();
    // Velox returns null if either the input or pattern row is null. cuDF
    // already propagated input nulls into the result, so only merge the pattern
    // nulls back when needed.
    mergeNullSourceNullsIntoResult(*result, patternCol, stream, mr);
    return result;
  }

 private:
  static void validateConstantPattern(std::string_view pattern, char escape);

  static std::unique_ptr<cudf::column> makeEscapeTargetsColumn(
      char escape,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr);

  static std::unique_ptr<cudf::column> makeEscapeReplacementsColumn(
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr);

  void validatePatternColumn(
      cudf::column_view patternColumn,
      char escape,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const;

  bool inputIsConstant_{false};
  bool inputIsNull_{false};
  bool patternIsConstant_{false};
  bool patternIsNull_{false};
  bool hasEscape_{false};
  bool escapeIsNull_{false};
  std::string input_;
  std::string pattern_;
  std::string escape_;
  std::unique_ptr<cudf::column> targetsColumn_;
  std::unique_ptr<cudf::column> replacementsColumn_;
};

void LikeFunction::validateConstantPattern(
    std::string_view pattern,
    char escape) {
  // Match Velox CPU invalid escape validation before calling libcudf LIKE.
  for (size_t index = 0; index < pattern.size(); ++index) {
    if (pattern[index] != escape) {
      continue;
    }

    VELOX_USER_CHECK_LT(
        index + 1,
        pattern.size(),
        "Escape character must be followed by '%', '_' or the escape character itself");
    auto next = pattern[index + 1];
    if (next != escape && next != '%' && next != '_') {
      VELOX_USER_FAIL(
          "Escape character must be followed by '%', '_' or the escape character itself");
    }
    ++index;
  }
}

std::unique_ptr<cudf::column> LikeFunction::makeEscapeTargetsColumn(
    char escape,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  // Build the three legal escape sequences so column-pattern LIKE ESCAPE can
  // strip them before checking whether any invalid escape usage remains. This
  // keeps cuDF aligned with Velox CPU pattern validation semantics.
  cudf::string_scalar escapedEscapeScalar(
      std::string(2, escape), true, stream, mr);
  cudf::string_scalar escapedPercentScalar(
      std::string(1, escape) + '%', true, stream, mr);
  cudf::string_scalar escapedUnderscoreScalar(
      std::string(1, escape) + '_', true, stream, mr);
  auto escapedEscapeView = escapedEscapeScalar.value(stream);
  auto escapedPercentView = escapedPercentScalar.value(stream);
  auto escapedUnderscoreView = escapedUnderscoreScalar.value(stream);
  rmm::device_uvector<cudf::string_view> deviceTargetViews(3, stream, mr);
  deviceTargetViews.set_element_async(0, escapedEscapeView, stream);
  deviceTargetViews.set_element_async(1, escapedPercentView, stream);
  deviceTargetViews.set_element_async(2, escapedUnderscoreView, stream);
  auto targetsColumn = cudf::make_strings_column(
      cudf::device_span<cudf::string_view const>{deviceTargetViews},
      cudf::string_view{nullptr, 0},
      stream,
      mr);
  // The temporary scalars and string_view array above back async work used to
  // build the output column, so wait for the stream before returning.
  stream.sync();
  return targetsColumn;
}

std::unique_ptr<cudf::column> LikeFunction::makeEscapeReplacementsColumn(
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  cudf::string_scalar emptyString("", true, stream, mr);
  auto replacementsColumn =
      cudf::make_column_from_scalar(emptyString, 1, stream, mr);
  // make_column_from_scalar(string_scalar) reads the scalar's device string
  // data asynchronously, so keep the scalar alive until the stream completes.
  stream.sync();
  return replacementsColumn;
}

void LikeFunction::validatePatternColumn(
    cudf::column_view patternColumn,
    char escape,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK_NOT_NULL(targetsColumn_);
  VELOX_CHECK_NOT_NULL(replacementsColumn_);

  // Remove the three legal escape forms first. Any remaining escape character
  // must be dangling or followed by an unsupported character, which matches the
  // Velox CPU invalid-escape check.
  auto normalized = cudf::strings::replace_multiple(
      cudf::strings_column_view(patternColumn),
      cudf::strings_column_view(targetsColumn_->view()),
      cudf::strings_column_view(replacementsColumn_->view()),
      stream,
      mr);

  auto escapeScalar =
      cudf::string_scalar(std::string(1, escape), true, stream, mr);
  auto hasDanglingEscape = cudf::strings::contains(
      cudf::strings_column_view(normalized->view()), escapeScalar, stream, mr);
  normalized.reset();

  auto anyAggregation = cudf::make_any_aggregation<cudf::reduce_aggregation>();
  auto invalidScalar = cudf::reduce(
      hasDanglingEscape->view(),
      *anyAggregation,
      cudf::data_type{cudf::type_id::BOOL8},
      stream,
      mr);
  hasDanglingEscape.reset();

  auto const& invalidBool =
      static_cast<cudf::numeric_scalar<bool> const&>(*invalidScalar);
  auto hasInvalidEscapeUsageValue =
      invalidBool.is_valid(stream) && invalidBool.value(stream);
  invalidScalar.reset();

  VELOX_USER_CHECK(
      !hasInvalidEscapeUsageValue,
      "Escape character must be followed by '%', '_' or the escape character itself");
}

class StringPatternPredicateFunction : public CudfFunction {
 public:
  StringPatternPredicateFunction(
      const core::TypedExprPtr& expr,
      memory::MemoryPool* pool,
      std::string_view functionName) {
    VELOX_CHECK_EQ(
        expr->inputs().size(), 2, "{} expects 2 inputs", functionName);

    if (expr->inputs()[0]->isConstantKind()) {
      inputIsConstant_ = true;
      auto inputValue = toConstantVector(expr->inputs()[0], pool);
      inputIsNull_ = inputValue->isNullAt(0);
      if (!inputIsNull_) {
        input_ = inputValue->toString(0);
      }
    }

    if (expr->inputs()[1]->isConstantKind()) {
      patternIsConstant_ = true;
      auto patternValue = toConstantVector(expr->inputs()[1], pool);
      patternIsNull_ = patternValue->isNullAt(0);
      if (!patternIsNull_) {
        pattern_ = patternValue->toString(0);
      }
    }

    // Fully constant string-match calls stay off the cuDF path because the
    // evaluator has no input column to derive the output row count from.
    VELOX_CHECK(
        !(inputIsConstant_ && patternIsConstant_),
        "{} with two constant inputs is not supported by the cuDF evaluator",
        functionName);
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    size_t nextInput = 0;
    auto rowCount = inputColumns.empty() ? vector_size_t{1}
                                         : asView(inputColumns[0]).size();

    std::unique_ptr<cudf::column> inputColumnHolder;
    cudf::column_view inputCol;
    if (inputIsConstant_) {
      cudf::string_scalar inputScalar(input_, !inputIsNull_, stream, mr);
      inputColumnHolder =
          cudf::make_column_from_scalar(inputScalar, rowCount, stream, mr);
      inputCol = inputColumnHolder->view();
    } else {
      inputCol = asView(inputColumns[nextInput++]);
    }

    if (patternIsConstant_) {
      if (patternIsNull_) {
        auto nullScalar = cudf::numeric_scalar<bool>(false, false, stream, mr);
        return cudf::make_column_from_scalar(
            nullScalar, inputCol.size(), stream, mr);
      }
      cudf::string_scalar patternScalar(pattern_, true, stream, mr);
      return evaluateMatch(inputCol, patternScalar, stream, mr);
    }

    auto patternCol = asView(inputColumns[nextInput]);
    auto result = evaluateMatch(inputCol, patternCol, stream, mr);
    // Match Velox CPU null propagation for column/column evaluation: libcudf
    // can return a valid false when the pattern row is null, but Velox returns
    // null if either side is null. cuDF already propagated input nulls into the
    // result, so only merge the pattern nulls back when needed.
    mergeNullSourceNullsIntoResult(*result, patternCol, stream, mr);
    return result;
  }

 protected:
  virtual std::unique_ptr<cudf::column> evaluateMatch(
      cudf::column_view inputCol,
      cudf::string_scalar const& patternScalar,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const = 0;

  virtual std::unique_ptr<cudf::column> evaluateMatch(
      cudf::column_view inputCol,
      cudf::column_view patternCol,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const = 0;

  bool inputIsConstant_{false};
  bool inputIsNull_{false};
  bool patternIsNull_{false};
  bool patternIsConstant_{false};
  std::string input_;
  std::string pattern_;
};

class StartswithFunction : public StringPatternPredicateFunction {
 public:
  StartswithFunction(const core::TypedExprPtr& expr, memory::MemoryPool* pool)
      : StringPatternPredicateFunction(expr, pool, "startswith") {}

 protected:
  std::unique_ptr<cudf::column> evaluateMatch(
      cudf::column_view inputCol,
      cudf::string_scalar const& patternScalar,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    return cudf::strings::starts_with(inputCol, patternScalar, stream, mr);
  }

  std::unique_ptr<cudf::column> evaluateMatch(
      cudf::column_view inputCol,
      cudf::column_view patternCol,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    return cudf::strings::starts_with(inputCol, patternCol, stream, mr);
  }
};

class EndswithFunction : public StringPatternPredicateFunction {
 public:
  EndswithFunction(const core::TypedExprPtr& expr, memory::MemoryPool* pool)
      : StringPatternPredicateFunction(expr, pool, "endswith") {}

 protected:
  std::unique_ptr<cudf::column> evaluateMatch(
      cudf::column_view inputCol,
      cudf::string_scalar const& patternScalar,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    return cudf::strings::ends_with(inputCol, patternScalar, stream, mr);
  }

  std::unique_ptr<cudf::column> evaluateMatch(
      cudf::column_view inputCol,
      cudf::column_view patternCol,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    return cudf::strings::ends_with(inputCol, patternCol, stream, mr);
  }
};

class ContainsFunction : public StringPatternPredicateFunction {
 public:
  ContainsFunction(const core::TypedExprPtr& expr, memory::MemoryPool* pool)
      : StringPatternPredicateFunction(expr, pool, "contains") {}

 protected:
  std::unique_ptr<cudf::column> evaluateMatch(
      cudf::column_view inputCol,
      cudf::string_scalar const& patternScalar,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    return cudf::strings::contains(inputCol, patternScalar, stream, mr);
  }

  std::unique_ptr<cudf::column> evaluateMatch(
      cudf::column_view inputCol,
      cudf::column_view patternCol,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    return cudf::strings::contains(inputCol, patternCol, stream, mr);
  }
};

class ConcatFunction : public CudfFunction {
 public:
  ConcatFunction(const core::TypedExprPtr& expr, memory::MemoryPool* pool) {
    numInputs_ = expr->inputs().size();
    VELOX_CHECK_GE(numInputs_, 2, "concat expects at least 2 inputs");

    // Scan inputs for literals and store strings in map by input index.
    // Patch 98-strings: a NULL constant is kept as nullopt (constantToString()
    // would spell it "null"); it makes every row NULL, as on the CPU, where a
    // NULL constant argument of a default-null function nulls the result
    // (Expr::evalArgsDefaultNulls deselects every row).
    for (size_t i = 0; i < numInputs_; ++i) {
      const auto& input = expr->inputs()[i];
      if (!input->isConstantKind()) {
        continue;
      }
      if (input->asUnchecked<core::ConstantTypedExpr>()->isNull()) {
        inputIndexToLiteral_[i] = std::nullopt;
      } else {
        inputIndexToLiteral_[i] = constantToString(input, pool);
      }
    }
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    // Validate sizes.
    VELOX_CHECK_EQ(
        inputColumns.size() + inputIndexToLiteral_.size(),
        numInputs_,
        "Unexpected number of input columns");

    // If there is at least one input column, fetch its size as the output size.
    // If there are no input columns, this means that all the inputs are
    // literals, and the output size will be 1.
    const size_t outputSize =
        inputColumns.empty() ? 1u : asView(inputColumns[0]).size();

    // Iterate the inputs, building a vector of column views, either a literal
    // from the map, or the next input column. We also keep a vector of the
    // columns created for literals, so that they persist while their views
    // are used in the concatenation.
    std::vector<cudf::column_view> columnViews;
    std::vector<std::unique_ptr<cudf::column>> literalColumns;
    size_t nextInputColumnIndex = 0u;
    for (size_t i = 0; i < numInputs_; ++i) {
      auto it = inputIndexToLiteral_.find(i);
      if (it == inputIndexToLiteral_.end()) {
        // No literal for this input. Use the next input column.
        auto& column = inputColumns[nextInputColumnIndex++];
        columnViews.push_back(asView(column));
      } else {
        // Create a column of the literal repeated for the entire output size:
        // an all-null column for a NULL constant (Patch 98-strings), which the
        // invalid null replacement below turns into a NULL on every row.
        auto const& literal = it->second;
        cudf::string_scalar scalar(
            literal.value_or(std::string()), literal.has_value(), stream, mr);
        auto col =
            cudf::make_column_from_scalar(scalar, outputSize, stream, mr);
        columnViews.push_back(col->view());
        literalColumns.emplace_back(std::move(col));
      }
    }

    // Concatenate the columns, no separators. Patch 98-strings: a NULL input
    // makes the row NULL (an invalid null replacement), as Presto's concat
    // and the CPU's, a vector function with the default null behavior, have
    // it; the upstream form concatenated nulls as empty strings, which turned
    // concat('0x', regexp_replace(lower(to_hex(to_big_endian_64(code))),
    // '^0+', '')) into '0x' for a NULL code.
    cudf::string_scalar emptyString("", true, stream, mr);
    cudf::string_scalar nullReplacement("", false, stream, mr);
    return cudf::strings::concatenate(
        cudf::table_view(columnViews),
        emptyString,
        nullReplacement,
        cudf::strings::separator_on_nulls::YES,
        stream,
        mr);
  }

 private:
  // The constant arguments by input index; nullopt for a NULL constant.
  std::map<int, std::optional<std::string>> inputIndexToLiteral_;
  size_t numInputs_{0};
};

class RowConstructorFunction : public CudfFunction {
 public:
  RowConstructorFunction(
      const core::TypedExprPtr& expr,
      memory::MemoryPool* pool) {
    VELOX_CHECK_GE(
        expr->inputs().size(), 1, "row_constructor expects at least 1 input");
    numInputs_ = expr->inputs().size();
    bool hasNonLiteralInput = false;
    literals_.reserve(numInputs_);
    for (const auto& input : expr->inputs()) {
      if (input->isConstantKind()) {
        literals_.push_back(makeScalarFromConstantExpr(input, pool));
      } else {
        hasNonLiteralInput = true;
        literals_.push_back(nullptr);
      }
    }
    VELOX_NYI_CHECK(
        hasNonLiteralInput,
        "row_constructor with only literal inputs is not supported");
  }

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override {
    VELOX_CHECK(
        !inputColumns.empty(),
        "row_constructor requires at least one non-literal input column");
    const cudf::size_type outputSize = asView(inputColumns[0]).size();

    std::vector<std::unique_ptr<cudf::column>> children;
    children.reserve(numInputs_);

    size_t nextInputColumnIndex = 0;
    for (const auto& literal : literals_) {
      if (literal) {
        children.push_back(
            cudf::make_column_from_scalar(*literal, outputSize, stream, mr));
      } else {
        VELOX_CHECK_LT(nextInputColumnIndex, inputColumns.size());
        children.push_back(
            makeOwnedColumn(inputColumns[nextInputColumnIndex++], stream, mr));
      }
    }

    VELOX_CHECK_EQ(nextInputColumnIndex, inputColumns.size());
    return cudf::make_structs_column(
        outputSize,
        std::move(children),
        0,
        cudf::create_null_mask(
            0,
            cudf::mask_state::UNALLOCATED,
            stream,
            cudf::memory_resources{mr, get_temp_mr()}),
        stream,
        mr);
  }

 private:
  static std::unique_ptr<cudf::column> makeOwnedColumn(
      ColumnOrView& holder,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr);

  std::vector<std::unique_ptr<cudf::scalar>> literals_;
  size_t numInputs_{0};
};

std::unique_ptr<cudf::column> RowConstructorFunction::makeOwnedColumn(
    ColumnOrView& holder,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  return std::visit(
      [&](auto& value) -> std::unique_ptr<cudf::column> {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, cudf::column_view>) {
          return std::make_unique<cudf::column>(value, stream, mr);
        } else {
          return std::move(value);
        }
      },
      holder);
}

bool registerCudfFunction(
    const std::string& name,
    CudfFunctionFactory factory,
    const std::vector<exec::FunctionSignaturePtr>& signatures,
    bool overwrite,
    CudfCanEvaluate canEvaluate) {
  auto& registry = getCudfFunctionRegistry();
  if (!overwrite && !registry[name].empty()) {
    return false;
  }
  registry[name].push_back(
      CudfFunctionSpec{std::move(factory), signatures, std::move(canEvaluate)});
  return true;
}

void registerCudfFunctions(
    const std::vector<std::string>& aliases,
    CudfFunctionFactory factory,
    const std::vector<exec::FunctionSignaturePtr>& signatures,
    bool overwrite,
    CudfCanEvaluate canEvaluate) {
  for (const auto& name : aliases) {
    registerCudfFunction(name, factory, signatures, overwrite, canEvaluate);
  }
}

const std::unordered_map<std::string, std::vector<CudfFunctionSpec>>&
cudfFunctionRegistry() {
  return getCudfFunctionRegistry();
}

std::shared_ptr<CudfFunction> createCudfFunction(
    const std::string& name,
    const core::TypedExprPtr& expr,
    memory::MemoryPool* pool) {
  auto& registry = getCudfFunctionRegistry();
  auto it = registry.find(name);
  if (it == registry.end()) {
    return nullptr;
  }
  for (const auto& spec : it->second) {
    // Empty signatures matching must be allowed to handle
    // the special case of cast.
    if (!spec.signatures.empty() &&
        !matchCallAgainstSignatures(expr, spec.signatures)) {
      continue;
    }
    if (spec.canEvaluate && !spec.canEvaluate(expr)) {
      continue;
    }
    return spec.factory(name, expr, pool);
  }
  return nullptr;
}

bool registerBuiltinFunctions(const std::string& prefix) {
  using exec::FunctionSignatureBuilder;

  registerCudfFunction(
      prefix + "split",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<SplitFunction>(expr, pool);
      },
      {FunctionSignatureBuilder()
           .returnType("array(varchar)")
           .argumentType("varchar")
           .constantArgumentType("varchar")
           .constantArgumentType("integer")
           .build(),
       FunctionSignatureBuilder()
           .returnType("array(varchar)")
           .argumentType("varchar")
           .constantArgumentType("varchar")
           // cuDF expects cudf::size_type (int32) but we may get bigint from
           // presto. SplitFunction hacks around this by converting to string
           // and back
           .constantArgumentType("bigint")
           .build()});

  registerCudfFunction(
      prefix + "cardinality",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<CardinalityFunction>(expr);
      },
      {FunctionSignatureBuilder()
           .returnType("integer")
           .argumentType("array(any)")
           .build()});

  // Coalesce is special form and doesn't have a prefix in its name. Only
  // scalar results: a constant ARRAY/MAP/ROW operand has no cuDF scalar and
  // cudf::replace_nulls has no nested specialisation, so such expressions
  // stay on the CPU.
  registerCudfFunction(
      "coalesce",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<CoalesceFunction>(expr, pool);
      },
      {FunctionSignatureBuilder()
           .typeVariable("T")
           .returnType("T")
           .argumentType("T")
           .variableArity("T")
           .build()},
      /*overwrite=*/true,
      [](const core::TypedExprPtr& expr) {
        // Patch 98-rewrites: an ARRAY result whose fallback is ARRAY[] or a
        // literal list is held as a cudf::list_scalar.
        return hasCudfScalarOrList(expr->type()) &&
            constantInputsHaveCudfScalarOrList(expr);
      });

  // row_constructor is a special form and doesn't have a prefix in its name.
  // A nested constant field (ARRAY[...] inside ROW(...)) has no cuDF scalar.
  registerCudfFunction(
      "row_constructor",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<RowConstructorFunction>(expr, pool);
      },
      {},
      /*overwrite=*/true,
      [](const core::TypedExprPtr& expr) {
        return constantInputsHaveCudfScalar(expr);
      });

  registerCudfFunction(
      "and",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<LogicalFunction>(
            expr, cudf::binary_operator::NULL_LOGICAL_AND, pool);
      },
      {FunctionSignatureBuilder()
           .returnType("boolean")
           .argumentType("boolean")
           .variableArity("boolean")
           .build()});

  registerCudfFunction(
      "or",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<LogicalFunction>(
            expr, cudf::binary_operator::NULL_LOGICAL_OR, pool);
      },
      {FunctionSignatureBuilder()
           .returnType("boolean")
           .argumentType("boolean")
           .variableArity("boolean")
           .build()});

  registerCudfFunction(
      "not",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<UnaryFunction>(expr, cudf::unary_operator::NOT);
      },
      {FunctionSignatureBuilder()
           .returnType("boolean")
           .argumentType("boolean")
           .build()});

  registerCudfFunction(
      "isnotnull",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<IsNotNullFunction>(expr);
      },
      {FunctionSignatureBuilder()
           .typeVariable("T")
           .returnType("boolean")
           .argumentType("T")
           .build()});

  // Patch 145: IN over a constant list as one set-membership kernel
  // (InListFunction::canEvaluate() says for which lists; the AST and JIT
  // evaluators, which outrank this one, decline exactly those:
  // isInListSetMembership()). IN is a special form, named with or without
  // the prefix depending on the plan's producer. No signature: the list is a
  // constant array, which canEvaluate() checks against the value's type.
  std::vector<std::string> inNames{"in"};
  if (!prefix.empty()) {
    inNames.push_back(prefix + "in");
  }
  registerCudfFunctions(
      inNames,
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<InListFunction>(expr, pool);
      },
      {},
      /*overwrite=*/true,
      InListFunction::canEvaluate);

  registerCudfFunction(
      prefix + "round",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<RoundFunction>(expr, pool);
      },
      {FunctionSignatureBuilder()
           .integerVariable("p")
           .integerVariable("s")
           .returnType("decimal(p,s)")
           .argumentType("decimal(p,s)")
           .build(),
       FunctionSignatureBuilder()
           .integerVariable("p")
           .integerVariable("s")
           .returnType("decimal(p,s)")
           .argumentType("decimal(p,s)")
           .constantArgumentType("integer")
           .build(),
       FunctionSignatureBuilder()
           .returnType("tinyint")
           .argumentType("tinyint")
           .build(),
       FunctionSignatureBuilder()
           .returnType("tinyint")
           .argumentType("tinyint")
           .constantArgumentType("integer")
           .build(),
       FunctionSignatureBuilder()
           .returnType("smallint")
           .argumentType("smallint")
           .build(),
       FunctionSignatureBuilder()
           .returnType("smallint")
           .argumentType("smallint")
           .constantArgumentType("integer")
           .build(),
       FunctionSignatureBuilder()
           .returnType("integer")
           .argumentType("integer")
           .build(),
       FunctionSignatureBuilder()
           .returnType("integer")
           .argumentType("integer")
           .constantArgumentType("integer")
           .build(),
       FunctionSignatureBuilder()
           .returnType("bigint")
           .argumentType("bigint")
           .build(),
       FunctionSignatureBuilder()
           .returnType("bigint")
           .argumentType("bigint")
           .constantArgumentType("integer")
           .build(),
       FunctionSignatureBuilder()
           .returnType("double")
           .argumentType("double")
           .build(),
       FunctionSignatureBuilder()
           .returnType("double")
           .argumentType("double")
           .constantArgumentType("integer")
           .build()});

  const std::vector<exec::FunctionSignaturePtr> timestampDateIntegerSignatures{
      FunctionSignatureBuilder()
          .returnType("integer")
          .argumentType("timestamp")
          .build(),
      FunctionSignatureBuilder()
          .returnType("integer")
          .argumentType("date")
          .build()};

  registerCudfFunction(
      prefix + "year",
      ExtractComponentFactory{cudf::datetime::datetime_component::YEAR},
      timestampDateIntegerSignatures);

  registerCudfFunction(
      prefix + "month",
      ExtractComponentFactory{cudf::datetime::datetime_component::MONTH},
      timestampDateIntegerSignatures);

  registerCudfFunction(
      prefix + "day",
      ExtractComponentFactory{cudf::datetime::datetime_component::DAY},
      timestampDateIntegerSignatures);

  registerCudfFunctions(
      {prefix + "dow", prefix + "day_of_week"},
      ExtractComponentFactory{cudf::datetime::datetime_component::WEEKDAY},
      timestampDateIntegerSignatures);

  registerCudfFunctions(
      {prefix + "doy", prefix + "day_of_year"},
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<DayOfYearFunction>(expr);
      },
      timestampDateIntegerSignatures);

  registerCudfFunctions(
      {prefix + "week", prefix + "week_of_year"},
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) { return std::make_shared<WeekFunction>(expr); },
      timestampDateIntegerSignatures);

  registerCudfFunction(
      prefix + "quarter",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<QuarterFunction>(expr);
      },
      timestampDateIntegerSignatures);

  registerCudfFunctions(
      {prefix + "yow", prefix + "year_of_week"},
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<YearOfWeekFunction>(expr);
      },
      timestampDateIntegerSignatures);

  registerCudfFunction(
      prefix + "hour",
      ExtractComponentFactory{cudf::datetime::datetime_component::HOUR},
      timestampDateIntegerSignatures);

  registerCudfFunction(
      prefix + "minute",
      ExtractComponentFactory{cudf::datetime::datetime_component::MINUTE},
      timestampDateIntegerSignatures);

  registerCudfFunction(
      prefix + "second",
      ExtractComponentFactory{cudf::datetime::datetime_component::SECOND},
      timestampDateIntegerSignatures);

  registerCudfFunction(
      prefix + "millisecond",
      ExtractComponentFactory{cudf::datetime::datetime_component::MILLISECOND},
      timestampDateIntegerSignatures);

  registerCudfFunction(
      prefix + "length",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) {
        return std::make_shared<LengthFunction>(expr);
      },
      {FunctionSignatureBuilder()
           .returnType("bigint")
           .argumentType("varchar")
           .build()});

  registerCudfFunction(
      prefix + "lower",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) { return std::make_shared<LowerFunction>(expr); },
      {FunctionSignatureBuilder()
           .returnType("varchar")
           .argumentType("varchar")
           .build()});

  registerCudfFunction(
      prefix + "upper",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) { return std::make_shared<UpperFunction>(expr); },
      {FunctionSignatureBuilder()
           .returnType("varchar")
           .argumentType("varchar")
           .build()});

  registerCudfFunction(
      prefix + "replace",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<ReplaceFunction>(expr, pool);
      },
      {FunctionSignatureBuilder()
           .returnType("varchar")
           .argumentType("varchar")
           .constantArgumentType("varchar")
           .constantArgumentType("varchar")
           .build(),
       FunctionSignatureBuilder()
           .returnType("varchar")
           .argumentType("varchar")
           .constantArgumentType("varchar")
           .build()},
      /*overwrite=*/true,
      /*canEvaluate=*/
      [](const core::TypedExprPtr& expr) {
        // Decline an empty constant search_str: the expected semantics insert
        // the replacement_str around every character, i.e. replace('abc', '',
        // 'X') → 'XaXbXcX', which cudf::strings::replace does not implement.
        auto search = constantVarcharValue(expr->inputs()[1]);
        return !(search.has_value() && search->empty());
      });

  registerCudfFunction(
      prefix + "like",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<LikeFunction>(expr, pool);
      },
      {FunctionSignatureBuilder()
           .returnType("boolean")
           .argumentType("varchar")
           .argumentType("varchar")
           .build(),
       FunctionSignatureBuilder()
           .returnType("boolean")
           .argumentType("varchar")
           .argumentType("varchar")
           .constantArgumentType("varchar")
           .build()});

  // Patch 98-rewrites: Presto spells them starts_with and ends_with (17
  // telemetry queries with STARTS_WITH(LOWER(TRIM(x)), 'behavior__')).
  registerCudfFunctions(
      {prefix + "startswith", prefix + "starts_with"},
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<StartswithFunction>(expr, pool);
      },
      {FunctionSignatureBuilder()
           .returnType("boolean")
           .argumentType("varchar")
           .argumentType("varchar")
           .build()});

  registerCudfFunctions(
      {prefix + "endswith", prefix + "ends_with"},
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<EndswithFunction>(expr, pool);
      },
      {FunctionSignatureBuilder()
           .returnType("boolean")
           .argumentType("varchar")
           .argumentType("varchar")
           .build()});

  registerCudfFunction(
      prefix + "contains",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<ContainsFunction>(expr, pool);
      },
      {FunctionSignatureBuilder()
           .returnType("boolean")
           .argumentType("varchar")
           .argumentType("varchar")
           .build()});

  registerCudfFunction(
      prefix + "concat",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<ConcatFunction>(expr, pool);
      },
      {FunctionSignatureBuilder()
           .returnType("varchar")
           .argumentType("varchar")
           .variableArity("varchar")
           .build()});

  // No prefix because switch and if are special forms. Only the two-argument
  // form needs a scalar for the implicit null ELSE.
  auto switchFactory = [](const std::string&,
                          const core::TypedExprPtr& expr,
                          memory::MemoryPool* pool) {
    return std::make_shared<SwitchFunction>(expr, pool);
  };
  registerCudfFunctions(
      {"switch", "if"},
      switchFactory,
      {FunctionSignatureBuilder()
           .typeVariable("T")
           .returnType("T")
           .argumentType("boolean")
           .argumentType("T")
           .build()},
      /*overwrite=*/true,
      [](const core::TypedExprPtr& expr) {
        // Patch 98-rewrites: a constant ARRAY branch is a cudf::list_scalar.
        return !expr->inputs()[0]->isConstantKind() &&
            supportsImplicitNullElse(expr->type()) &&
            constantInputsHaveCudfScalarOrList(expr);
      });
  registerCudfFunctions(
      {"switch", "if"},
      switchFactory,
      {FunctionSignatureBuilder()
           .typeVariable("T")
           .returnType("T")
           .argumentType("boolean")
           .argumentType("T")
           .argumentType("T")
           .build()},
      /*overwrite=*/true,
      [](const core::TypedExprPtr& expr) {
        // A constant MAP/ROW branch has no cuDF scalar: evaluate on the CPU.
        // Patch 98-rewrites: a constant ARRAY branch (CASE WHEN ... THEN NULL
        // ELSE ARRAY[] END, THEN ARRAY['Code not reported']) is a
        // cudf::list_scalar.
        return !expr->inputs()[0]->isConstantKind() &&
            constantInputsHaveCudfScalarOrList(expr);
      });

  registerCudfFunctions(
      // No signatures required for cast and try_cast. They are special forms.
      {"try_cast", "cast"},
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool*) -> std::shared_ptr<CudfFunction> {
        if (isTimestampWithTimeZoneType(expr->type())) {
          return std::make_shared<
              prestosql::TimestampToTimestampWithTimeZoneCastFunction>(expr);
        }
        if (!expr->inputs().empty() &&
            isTimestampWithTimeZoneType(expr->inputs()[0]->type())) {
          return std::make_shared<
              prestosql::CastFromTimestampWithTimeZoneFunction>(expr);
        }
        return std::make_shared<CastFunction>(expr);
      },
      {
          // Cast needs special handling dynamically using cudf.
      });

  //
  // regular binary operators
  //

  auto registerBinaryOp = [&](const std::vector<std::string>& aliases,
                              cudf::binary_operator op) {
    auto decimalBinarySignature = [&]() {
      return FunctionSignatureBuilder()
          .integerVariable("a_precision")
          .integerVariable("a_scale")
          .integerVariable("b_precision")
          .integerVariable("b_scale")
          .integerVariable("r_precision")
          .integerVariable("r_scale")
          .returnType("decimal(r_precision, r_scale)")
          .argumentType("decimal(a_precision, a_scale)")
          .argumentType("decimal(b_precision, b_scale)")
          .build();
    };

    registerCudfFunctions(
        aliases,
        [op](
            const std::string&,
            const core::TypedExprPtr& expr,
            memory::MemoryPool* pool) {
          return std::make_shared<BinaryFunction>(expr, op, pool);
        },
        {FunctionSignatureBuilder()
             .returnType("double")
             .argumentType("double")
             .argumentType("double")
             .build(),
         decimalBinarySignature()});
  };

  registerBinaryOp(
      {prefix + "plus", prefix + "add"}, cudf::binary_operator::ADD);
  registerBinaryOp(
      {prefix + "minus", prefix + "subtract"}, cudf::binary_operator::SUB);
  registerBinaryOp({prefix + "multiply"}, cudf::binary_operator::MUL);
  registerBinaryOp({prefix + "divide"}, cudf::binary_operator::DIV);
  registerBinaryOp({prefix + "mod"}, cudf::binary_operator::MOD);

  //
  // regular comparison operators
  //

  const std::vector<exec::FunctionSignaturePtr> comparisonSignatures{
      FunctionSignatureBuilder()
          .returnType("boolean")
          .argumentType("bigint")
          .argumentType("bigint")
          .build(),
      FunctionSignatureBuilder()
          .returnType("boolean")
          .argumentType("double")
          .argumentType("double")
          .build(),
      FunctionSignatureBuilder()
          .returnType("boolean")
          .argumentType("timestamp")
          .argumentType("timestamp")
          .build(),
      FunctionSignatureBuilder()
          .returnType("boolean")
          .argumentType("date")
          .argumentType("date")
          .build(),
      FunctionSignatureBuilder()
          .integerVariable("a_precision")
          .integerVariable("a_scale")
          .integerVariable("b_precision")
          .integerVariable("b_scale")
          .returnType("boolean")
          .argumentType("decimal(a_precision, a_scale)")
          .argumentType("decimal(b_precision, b_scale)")
          .build()};

  auto registerComparisonOp = [&](const std::vector<std::string>& aliases,
                                  cudf::binary_operator op) {
    registerCudfFunctions(
        aliases,
        [op](
            const std::string&,
            const core::TypedExprPtr& expr,
            memory::MemoryPool* pool) {
          return std::make_shared<BinaryFunction>(expr, op, pool);
        },
        comparisonSignatures);
  };

  registerComparisonOp(
      {prefix + "equalto", prefix + "eq"}, cudf::binary_operator::EQUAL);
  registerComparisonOp(
      {prefix + "notequalto", prefix + "neq"},
      cudf::binary_operator::NOT_EQUAL);
  registerComparisonOp(
      {prefix + "greaterthanorequal", prefix + "gte"},
      cudf::binary_operator::GREATER_EQUAL);
  registerComparisonOp(
      {prefix + "lessthanorequal", prefix + "lte"},
      cudf::binary_operator::LESS_EQUAL);
  registerComparisonOp(
      {prefix + "greaterthan", prefix + "gt"}, cudf::binary_operator::GREATER);
  registerComparisonOp(
      {prefix + "lessthan", prefix + "lt"}, cudf::binary_operator::LESS);

  //
  // regular unary operators
  //

  auto registerUnaryOp = [&](const std::vector<std::string>& aliases,
                             cudf::unary_operator op) {
    registerCudfFunctions(
        aliases,
        [op](
            const std::string&,
            const core::TypedExprPtr& expr,
            memory::MemoryPool*) {
          return std::make_shared<UnaryFunction>(expr, op);
        },
        {FunctionSignatureBuilder()
             .returnType("double")
             .argumentType("double")
             .build(),
         FunctionSignatureBuilder()
             .integerVariable("p")
             .integerVariable("s")
             .returnType("decimal(p,s)")
             .argumentType("decimal(p,s)")
             .build()});
  };

  registerUnaryOp({prefix + "abs"}, cudf::unary_operator::ABS);
  registerUnaryOp({prefix + "negate"}, cudf::unary_operator::NEGATE);
  registerUnaryOp({prefix + "floor"}, cudf::unary_operator::FLOOR);
  registerUnaryOp({prefix + "ceil"}, cudf::unary_operator::CEIL);

  // @TODO (seves 1/28/26)
  // truncate
  // no direct cudf mapping
  // perhaps a compound operation using round/round_decimal

  //
  // between
  //

  const std::vector<exec::FunctionSignaturePtr> betweenSignatures{
      FunctionSignatureBuilder()
          .returnType("boolean")
          .argumentType("double")
          .argumentType("double")
          .argumentType("double")
          .build(),
      FunctionSignatureBuilder()
          .returnType("boolean")
          .argumentType("timestamp")
          .argumentType("timestamp")
          .argumentType("timestamp")
          .build(),
      FunctionSignatureBuilder()
          .returnType("boolean")
          .argumentType("date")
          .argumentType("date")
          .argumentType("date")
          .build(),
      FunctionSignatureBuilder()
          .integerVariable("p")
          .integerVariable("s")
          .returnType("boolean")
          .argumentType("decimal(p,s)")
          .argumentType("decimal(p,s)")
          .argumentType("decimal(p,s)")
          .build()};

  registerCudfFunction(
      prefix + "between",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<BetweenFunction>(expr, pool);
      },
      betweenSignatures);

  //
  // greatest & least
  //

  // Patch 98-rewrites: the integral, REAL, DATE and TIMESTAMP types beside
  // DOUBLE and the decimals (telemetry: LEAST(5, count), LEAST over BIGINT
  // differences, GREATEST(1, bigint); 33 queries). GreatestLeastFunction gives
  // NULL where an argument is NULL, as the CPU does.
  std::vector<exec::FunctionSignaturePtr> greatestLeastSignatures;
  for (const char* type :
       {"tinyint",
        "smallint",
        "integer",
        "bigint",
        "real",
        "double",
        "date",
        "timestamp"}) {
    greatestLeastSignatures.push_back(
        FunctionSignatureBuilder()
            .returnType(type)
            .argumentType(type)
            .variableArity(type)
            .build());
  }
  greatestLeastSignatures.push_back(
      FunctionSignatureBuilder()
          .integerVariable("p")
          .integerVariable("s")
          .returnType("decimal(p,s)")
          .argumentType("decimal(p,s)")
          .variableArity("decimal(p,s)")
          .build());

  registerCudfFunction(
      prefix + "greatest",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<GreatestLeastFunction>(
            expr, cudf::binary_operator::NULL_MAX, pool);
      },
      greatestLeastSignatures);

  registerCudfFunction(
      prefix + "least",
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool) {
        return std::make_shared<GreatestLeastFunction>(
            expr, cudf::binary_operator::NULL_MIN, pool);
      },
      greatestLeastSignatures);

  // Note: Spark and Presto functions are now registered separately via
  // registerSparkFunctions() and registerPrestoFunctions()
  return true;
}

/// Return the registry key for an expression node.
/// For calls: the function name. For casts: "cast"/"try_cast".
/// For concat: "row_constructor". Otherwise: toString().
std::string exprRegistryName(const core::TypedExprPtr& expr) {
  switch (expr->kind()) {
    case core::ExprKind::kCall:
      return expr->asUnchecked<core::CallTypedExpr>()->name();
    case core::ExprKind::kCast:
      return expr->asUnchecked<core::CastTypedExpr>()->isTryCast()
          ? expression::kTryCast
          : expression::kCast;
    case core::ExprKind::kConcat:
      return expression::kRowConstructor;
    default:
      return expr->toString();
  }
}

std::shared_ptr<FunctionExpression> FunctionExpression::create(
    const core::TypedExprPtr& expr,
    const RowTypePtr& inputRowSchema,
    memory::MemoryPool* pool,
    const core::QueryConfig& config) {
  auto node = std::make_shared<FunctionExpression>();
  node->expr_ = expr;
  node->inputRowSchema_ = inputRowSchema;

  auto name = exprRegistryName(expr);
  node->function_ = createCudfFunction(name, expr, pool);

  // For nested field accesses on computed ROW values (e.g. dereferencing the
  // result of row_constructor), pre-resolve the child index inside the parent
  // ROW so eval() can extract the right struct child without re-running the
  // CPU FieldReference resolution.
  const bool isFieldAccess = expr->isFieldAccessKind();
  const bool isDereference = expr->isDereferenceKind();
  if (isFieldAccess || isDereference) {
    if (!expr->inputs().empty() && !expr->inputs()[0]->isInputKind()) {
      const auto parentRowType = asRowType(expr->inputs()[0]->type());
      VELOX_CHECK_NOT_NULL(
          parentRowType,
          "Nested field reference parent must be a ROW: {}",
          expr->toString());
      if (isDereference) {
        // Dereference carries the child index directly; resolving by name
        // would be ambiguous for unnamed ROW fields (e.g. row_constructor).
        node->fieldIndex_ = static_cast<int32_t>(
            expr->asUnchecked<core::DereferenceTypedExpr>()->index());
      } else {
        node->fieldIndex_ = static_cast<int32_t>(parentRowType->getChildIdx(
            expr->asUnchecked<core::FieldAccessTypedExpr>()->name()));
      }
    }
  }

  if (node->function_ || isFieldAccess || isDereference) {
    for (const auto& input : expr->inputs()) {
      // Constant inputs are inlined by the cuDF function, and an InputTypedExpr
      // child marks an input-column field reference whose value eval() reads
      // directly from the input columns; neither needs its own subexpression.
      if (!input->isConstantKind() && !input->isInputKind()) {
        // Each child selects its own best evaluator via
        // createCudfExpression (e.g. AST for arithmetic, Function for
        // string ops).  Field references are handled as leaf
        // FunctionExpressions.
        node->subexpressions_.push_back(
            createCudfExpression(input, inputRowSchema, pool, config));
      }
    }
  }

  return node;
}

std::unique_ptr<cudf::column> FunctionExpression::makeStructChildColumn(
    ColumnOrView& structColumn,
    cudf::size_type childIndex,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  return std::visit(
      [&](auto& value) -> std::unique_ptr<cudf::column> {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, cudf::column_view>) {
          VELOX_CHECK(
              value.type().id() == cudf::type_id::STRUCT,
              "Nested field reference expects a ROW input");
          VELOX_CHECK_LT(static_cast<size_t>(childIndex), value.num_children());
          auto const childView =
              cudf::structs_column_view(value).get_sliced_child(
                  childIndex, stream);
          auto child = std::make_unique<cudf::column>(childView, stream, mr);
          mergeNullSourceNullsIntoResult(*child, value, stream, mr);
          return child;
        } else {
          auto const structView = value->view();
          VELOX_CHECK(
              structView.type().id() == cudf::type_id::STRUCT,
              "Nested field reference expects a ROW input");
          VELOX_CHECK_LT(
              static_cast<size_t>(childIndex), structView.num_children());

          // `structView` points into `value`. Keep `contents` alive until after
          // merging parent nulls so structView's null mask remains valid.
          auto contents = value->release();
          auto child = std::move(contents.children[childIndex]);
          mergeNullSourceNullsIntoResult(*child, structView, stream, mr);
          return child;
        }
      },
      structColumn);
}

namespace {

/// The cuDF type of a result of Velox type 'type': INT64 for TIMESTAMP WITH
/// TIME ZONE, the packed value TimestampWithTimeZoneFunctions write and
/// tryVeloxToCudfDataType() leaves unmapped; otherwise the mapped type.
cudf::data_type resultCudfType(const TypePtr& type) {
  if (isTimestampWithTimeZoneType(type)) {
    return cudf::data_type{cudf::type_id::INT64};
  }
  return cudf_velox::veloxToCudfDataType(type);
}

/// True for the special forms registered as SwitchFunction.
bool isConditionalFunction(const core::TypedExprPtr& expr) {
  if (expr->kind() != core::ExprKind::kCall) {
    return false;
  }
  const auto& name = expr->asUnchecked<core::CallTypedExpr>()->name();
  return name == "switch" || name == "if";
}

/// Maps each entry of subexpressions_ back to its expr_->inputs() index.
/// create() drops constant children, so `if(c, x, 1)` yields {0, 1}.
std::vector<size_t> conditionalOperandIndex(const core::TypedExprPtr& expr) {
  std::vector<size_t> indices;
  indices.reserve(expr->inputs().size());
  for (size_t input = 0; input < expr->inputs().size(); ++input) {
    const auto& child = expr->inputs()[input];
    if (!child->isConstantKind() && !child->isInputKind()) {
      indices.push_back(input);
    }
  }
  return indices;
}

/// Rows where copy_if_else takes the branch chosen by \p takeWhenTrue. It
/// selects `(valid(i) and condition[i]) ? then : else`, so a null condition row
/// belongs to the else branch alone.
cuda::device_buffer<std::byte> makeBranchRowMask(
    const cudf::column_view& condition,
    bool takeWhenTrue,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  // bools_to_mask clears false and null alike, already the then branch's set.
  if (takeWhenTrue) {
    auto [mask, unusedUnsetCount] = cudf::bools_to_mask(condition, stream, mr);
    return std::move(*mask);
  }
  // The else branch also owns the null rows, and NOT maps null to null.
  auto negated =
      cudf::unary_operation(condition, cudf::unary_operator::NOT, stream, mr);
  std::unique_ptr<cudf::column> elseCondition;
  if (negated->view().has_nulls()) {
    const cudf::numeric_scalar<bool> nullsTakeElse(true, true, stream, mr);
    elseCondition =
        cudf::replace_nulls(negated->view(), nullsTakeElse, stream, mr);
  }
  auto [mask, unusedUnsetCount] = cudf::bools_to_mask(
      elseCondition ? elseCondition->view() : negated->view(), stream, mr);
  return std::move(*mask);
}

/// Views over \p inputs' data with \p rowMask ANDed into every null mask, so a
/// branch subtree sees the rows its conditional discards as null. The masks
/// travel with the views because the views only borrow them, and a subtree
/// result can itself be a view (e.g. a bare field reference).
struct MaskedInputs {
  std::vector<cudf::column_view> views;
  std::vector<cuda::device_buffer<std::byte>> masks;
};

MaskedInputs maskInputRows(
    const std::vector<cudf::column_view>& inputs,
    const cudf::bitmask_type* rowMask,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  MaskedInputs masked;
  masked.views.reserve(inputs.size());
  masked.masks.reserve(inputs.size());
  for (const auto& input : inputs) {
    if (input.size() == 0) {
      masked.views.push_back(input);
      continue;
    }
    // rowMask is indexed from row 0, so a view carrying its own offset would
    // read it out of step, so the branch would see the rows the conditional
    // discards: the abort this masking exists to prevent. No operator hands
    // one down today, because those that slice (CudfLimit, CudfTopN,
    // CudfLocalPartition) each materialize into a fresh cudf::table, so
    // CudfVector columns start at offset 0. Fail here rather than mask the
    // wrong rows if that ever changes; the fix is to teach this function to
    // apply the offset.
    VELOX_CHECK_EQ(
        input.offset(),
        0,
        "Non-zero column_view offset not yet supported in branch masking");
    std::vector<const cudf::bitmask_type*> masks{rowMask};
    std::vector<cudf::size_type> beginBits{0};
    if (input.nullable()) {
      masks.push_back(input.null_mask());
      beginBits.push_back(0);
    }
    auto [combined, nullCount] = cudf::bitmask_and(
        masks,
        beginBits,
        input.size(),
        stream,
        cudf::memory_resources{mr, get_temp_mr()});
    std::vector<cudf::column_view> children;
    children.reserve(input.num_children());
    for (cudf::size_type child = 0; child < input.num_children(); ++child) {
      children.push_back(input.child(child));
    }
    masked.masks.push_back(std::move(combined));
    masked.views.emplace_back(
        input.type(),
        input.size(),
        input.head<void>(),
        reinterpret_cast<const cudf::bitmask_type*>(masked.masks.back().data()),
        nullCount,
        0,
        children);
  }
  return masked;
}

} // namespace

ColumnOrView FunctionExpression::eval(
    std::vector<cudf::column_view> inputColumnViews,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr,
    bool finalize) {
  // Top-level field access (or chain of field accesses on input columns) maps
  // directly to a column_view zero-copy.
  if (isInputFieldReference(expr_)) {
    auto path = extractFieldPath(expr_);
    VELOX_CHECK(path.has_value() && !path->empty());
    auto columnView =
        inputColumnViews[inputRowSchema_->getChildIdx(path->front())];
    // Walk nested struct fields using the extracted path. Use get_sliced_child
    // rather than child() so a sliced struct column's offset is applied to the
    // child; child() would return the unsliced child and misalign the rows.
    TypePtr current = inputRowSchema_->findChild(path->front());
    for (size_t i = 1; i < path->size(); ++i) {
      const auto& row = current->asRow();
      auto idx = row.getChildIdx(path->at(i));
      columnView =
          cudf::structs_column_view(columnView).get_sliced_child(idx, stream);
      current = row.childAt(idx);
    }
    return columnView;
  }

  // Nested field access on a computed ROW (e.g. dereference of
  // row_constructor): evaluate the parent expression and extract the cached
  // child index, propagating parent-struct nulls into the result.
  if (expr_->isFieldAccessKind() || expr_->isDereferenceKind()) {
    VELOX_CHECK_EQ(
        subexpressions_.size(),
        1,
        "Nested field reference expects exactly one subexpression");
    auto parent = subexpressions_[0]->eval(inputColumnViews, stream, mr);
    VELOX_DCHECK_GE(fieldIndex_, 0);
    auto child = FunctionExpression::makeStructChildColumn(
        parent, static_cast<cudf::size_type>(fieldIndex_), stream, mr);
    VELOX_DCHECK(
        child->view().type() == cudf_velox::veloxToCudfDataType(expr_->type()));
    return child;
  }

  if (function_) {
    std::vector<ColumnOrView> subexprResults;
    subexprResults.reserve(subexpressions_.size());

    // Borrowed by the masked views until after function_->eval.
    std::vector<MaskedInputs> branchInputs;
    std::vector<cuda::device_buffer<std::byte>> branchRowMasks;

    // Operand 0 is the condition, 1 and 2 the branches. Not positionally
    // aligned with subexpressions_, which omits constant branches.
    const auto operandIndex = isConditionalFunction(expr_)
        ? conditionalOperandIndex(expr_)
        : std::vector<size_t>{};

    const bool maskBranches = operandIndex.size() == subexpressions_.size() &&
        !operandIndex.empty() && operandIndex.front() == 0;

    if (maskBranches) {
      // Branches are materialized over every row before copy_if_else selects,
      // so a fail-fast kernel in one would abort the batch over rows the
      // conditional discards. Hand each branch inputs whose null mask excludes
      // the rows it does not supply; the kernels already skip null rows. Velox
      // CPU narrows a SelectivityVector per branch instead.
      auto condition = subexpressions_[0]->eval(inputColumnViews, stream, mr);
      const auto conditionView = asView(condition);
      subexprResults.push_back(std::move(condition));

      branchInputs.reserve(subexpressions_.size() - 1);
      branchRowMasks.reserve(subexpressions_.size() - 1);
      for (size_t branch = 1; branch < subexpressions_.size(); ++branch) {
        branchRowMasks.push_back(makeBranchRowMask(
            conditionView,
            /*takeWhenTrue=*/operandIndex[branch] == 1,
            stream,
            mr));
        branchInputs.push_back(maskInputRows(
            inputColumnViews,
            reinterpret_cast<const cudf::bitmask_type*>(
                branchRowMasks.back().data()),
            stream,
            mr));
        subexprResults.push_back(
            subexpressions_[branch]->eval(
                branchInputs.back().views, stream, mr));
      }
    } else {
      for (const auto& subexpr : subexpressions_) {
        subexprResults.push_back(subexpr->eval(inputColumnViews, stream, mr));
      }
    }

    auto result = function_->eval(subexprResults, stream, mr);
    if (finalize) {
      const auto requestedType = resultCudfType(expr_->type());
      auto resultView = asView(result);
      if (resultView.type() != requestedType) {
        return cudf::cast(resultView, requestedType, stream, mr);
      }
    }
    return result;
  }

  VELOX_FAIL(
      "Unsupported expression for recursive evaluation: " +
      exprRegistryName(expr_));
}

void FunctionExpression::close() {
  function_.reset();
  subexpressions_.clear();
}

void FunctionExpression::checkDeviceErrors(bool wait) {
  if (function_) {
    function_->checkDeviceErrors(wait);
  }
  for (const auto& subexpression : subexpressions_) {
    subexpression->checkDeviceErrors(wait);
  }
}

bool FunctionExpression::canEvaluate(const core::TypedExprPtr& expr) {
  if (isInputFieldReference(expr)) {
    return true;
  }

  // Field access / dereference on a computed ROW value (e.g. dereferencing the
  // result of row_constructor). The parent expression is validated separately
  // by the recursive deep check; here we only confirm the shape so eval() can
  // extract the struct child. Input-column references are handled above by
  // isInputFieldReference.
  if (expr->isFieldAccessKind() || expr->isDereferenceKind()) {
    return !expr->inputs().empty() && !expr->inputs()[0]->isInputKind() &&
        expr->inputs()[0]->type()->kind() == TypeKind::ROW;
  }

  const auto opName = exprRegistryName(expr);
  if (expr->isCastKind()) {
    const auto& srcType =
        expr->inputs().empty() ? nullptr : expr->inputs()[0]->type();
    const auto& dstType = expr->type();
    if (srcType == nullptr || dstType == nullptr) {
      return false;
    }
    // TIMESTAMP WITH TIME ZONE has no cuDF type; its cast from TIMESTAMP has
    // a function of its own.
    if (isTimestampWithTimeZoneType(dstType)) {
      return isCastToTimestampWithTimeZoneEnabled(expr);
    }
    if (isTimestampWithTimeZoneType(srcType)) {
      return isCastFromTimestampWithTimeZoneEnabled(expr);
    }
    auto src = cudf_velox::tryVeloxToCudfDataType(srcType);
    auto dst = cudf_velox::tryVeloxToCudfDataType(dstType);
    if (!src || !dst) {
      return false;
    }
    // After expression::optimize(), which canExprRunOnGpu() applies, a cast
    // of a constant is only left unfolded when it fails; the CPU raises its
    // error. CastFunction gets no column for a constant, so such a cast stays
    // on the CPU, as does one in a tree that was not optimized.
    if (expr->inputs()[0]->isConstantKind()) {
      return false;
    }
    if (srcType->isVarchar()) {
      return isCastFromVarcharEnabled(srcType, dstType);
    }
    if (isTemporalToVarcharCastEnabled(srcType, dstType) ||
        isNumericToVarcharCastEnabled(srcType, dstType) ||
        isDoubleToVarcharCastEnabled(srcType, dstType)) { // Patch 131
      return true;
    }
    return cudf::is_supported_cast(*src, *dst);
  }

  auto& registry = getCudfFunctionRegistry();
  auto it = registry.find(opName);
  if (it == registry.end()) {
    return false;
  }
  for (const auto& spec : it->second) {
    if (!spec.signatures.empty() &&
        !matchCallAgainstSignatures(expr, spec.signatures)) {
      continue;
    }
    if (spec.canEvaluate && !spec.canEvaluate(expr)) {
      continue;
    }
    return true;
  }
  return false;
}

std::optional<std::vector<std::string>> extractFieldPath(
    const core::TypedExprPtr& expr) {
  if (expr == nullptr) {
    return std::nullopt;
  }

  if (expr->isFieldAccessKind()) {
    const auto* field = expr->asUnchecked<core::FieldAccessTypedExpr>();
    if (field->inputs().empty() || field->inputs()[0]->isInputKind()) {
      return std::vector<std::string>{field->name()};
    }

    auto path = extractFieldPath(field->inputs()[0]);
    if (!path.has_value()) {
      return std::nullopt;
    }
    path->push_back(field->name());
    return path;
  }

  if (expr->isDereferenceKind()) {
    const auto* dereference = expr->asUnchecked<core::DereferenceTypedExpr>();
    auto path = extractFieldPath(dereference->inputs()[0]);
    if (!path.has_value()) {
      return std::nullopt;
    }
    path->push_back(dereference->name());
    return path;
  }

  return std::nullopt;
}

std::unordered_set<std::string> referencedInputFields(
    const core::TypedExprPtr& expr) {
  std::unordered_set<std::string> fields;
  collectReferencedInputFields(expr, fields);
  return fields;
}

namespace {

// True if the expression tree contains a timezone-sensitive date_trunc call.
// date_trunc on a timestamp needs the session timezone when
// adjust_timestamp_to_session_timezone is enabled, which cuDF cannot honor, so
// such trees must stay on CPU.
bool containsTimezoneSensitiveDateTrunc(const core::TypedExprPtr& expr) {
  if (const auto body = lambdaBody(expr)) {
    return containsTimezoneSensitiveDateTrunc(body);
  }
  const auto dateTruncName =
      CudfConfig::getInstance().functionNamePrefix + "date_trunc";
  if (expr->kind() == core::ExprKind::kCall &&
      exprRegistryName(expr) == dateTruncName &&
      DateTruncFunction::isTimezoneSensitive(expr)) {
    return true;
  }
  for (const auto& input : expr->inputs()) {
    if (containsTimezoneSensitiveDateTrunc(input)) {
      return true;
    }
  }
  return false;
}

// Patch 126: true if 'expr' holds a cast between the plain TIMESTAMP and DATE,
// in either direction, lambda bodies included. Under
// adjust_timestamp_to_session_timezone with a session zone the CPU reads and
// writes the day in that zone (CastExpr: util::toDate(timestamp, zone) for
// TIMESTAMP to DATE, castDateTimestampToGMT() for DATE to TIMESTAMP); the
// GPU's cudf::cast gives the UTC day.
bool containsPlainTimestampDateCast(const core::TypedExprPtr& expr) {
  if (const auto body = lambdaBody(expr)) {
    return containsPlainTimestampDateCast(body);
  }
  if (expr->isCastKind() && !expr->inputs().empty()) {
    const auto& sourceType = expr->inputs()[0]->type();
    const auto& targetType = expr->type();
    if ((sourceType->isTimestamp() && isPlainType(sourceType) &&
         targetType->isDate()) ||
        (sourceType->isDate() && targetType->isTimestamp() &&
         isPlainType(targetType))) {
      return true;
    }
  }
  for (const auto& input : expr->inputs()) {
    if (containsPlainTimestampDateCast(input)) {
      return true;
    }
  }
  return false;
}

// True if `expr` must fall back to CPU because it contains a timezone-sensitive
// date_trunc while the session enables adjust_timestamp_to_session_timezone,
// or a cast from TIMESTAMP to VARCHAR, or between TIMESTAMP and DATE (Patch
// 126), while the session enables that and sets a time zone, which cuDF
// cannot honor: the CPU prints such a cast, and reads or writes such a day, in
// the session time zone, cuDF in UTC. False when `queryCtx` is null or the
// config is disabled.
bool requiresCpuForTimezone(
    const core::TypedExprPtr& expr,
    core::QueryCtx* queryCtx) {
  if (queryCtx == nullptr) {
    return false;
  }
  const auto& config = queryCtx->queryConfig();
  // Patch 98-datetime: date_parse reads its text in the session zone whether
  // or not timestamps are adjusted to it; date_format, format_datetime,
  // to_iso8601, date_add and date_diff over TIMESTAMPs follow the zone under
  // adjust_timestamp_to_session_timezone (prestosql/DateTimeFormatFunctions.h).
  if (prestosql::requiresCpuForSessionTimeZone(expr, config)) {
    return true;
  }
  if (!config.adjustTimestampToTimezone()) {
    return false;
  }
  if (containsTimezoneSensitiveDateTrunc(expr)) {
    LOG_FALLBACK(
        "date_trunc(timestamp) requires CPU evaluation when "
        "adjust_timestamp_to_session_timezone is enabled");
    return true;
  }
  if (!config.sessionTimezone().empty() &&
      containsTimestampToVarcharCast(expr)) {
    LOG_FALLBACK(
        "cast(timestamp as varchar) requires CPU evaluation when "
        "adjust_timestamp_to_session_timezone is enabled with a session time "
        "zone");
    return true;
  }
  if (!config.sessionTimezone().empty() &&
      containsPlainTimestampDateCast(expr)) {
    LOG_FALLBACK(
        "cast between TIMESTAMP and DATE requires CPU evaluation when "
        "adjust_timestamp_to_session_timezone is enabled with a session time "
        "zone");
    return true;
  }
  return false;
}

// Returns true if 'expr' must stay on the CPU because it holds a cast whose
// rules a session config changes in a way CastFunction does not implement:
// legacy_cast, for every cast from VARCHAR and for the cast from TIMESTAMP to
// VARCHAR, which it prints with a 'T' separator and an unpadded year, and
// cast_string_to_floating_point_lenient_inf_nan, which admits inf, infinity
// and nan in any letter case, for the casts from VARCHAR to REAL and
// DOUBLE, unless CudfConfig::varcharCastLenientInfNanEnabled has
// CastFunction admit them (patch 41). False when 'queryCtx' is null or both
// configs are off.
// Patch 131 (review): legacy_cast also keeps the cast from DOUBLE to VARCHAR:
// it prints a DOUBLE through folly::to<std::string> (then the same ".0"
// normalisation), folly's shortest digits with its own fixed/exponent
// windows, e.g. "10000000.0" where Presto prints "1.0E7", so the GPU's Presto
// formatter must not serve such a session (containsDoubleToVarcharCast()).
bool requiresCpuForCastConfig(
    const core::TypedExprPtr& expr,
    core::QueryCtx* queryCtx) {
  if (queryCtx == nullptr) {
    return false;
  }
  const auto& config = queryCtx->queryConfig();
  if (config.isLegacyCast() &&
      (containsCastFromVarchar(expr, /*floatingPointOnly=*/false) ||
       containsTimestampToVarcharCast(expr) ||
       containsDoubleToVarcharCast(expr))) { // Patch 131: the DOUBLE text
    LOG_FALLBACK(
        "A cast from VARCHAR, or from TIMESTAMP or DOUBLE to VARCHAR, stays "
        "on the CPU under legacy_cast"); // Patch 131: DOUBLE joined the text
    return true;
  }
  if (config.isCastStringToFloatingPointLenientInfNan() &&
      !CudfConfig::getInstance().varcharCastLenientInfNanEnabled &&
      containsCastFromVarchar(expr, /*floatingPointOnly=*/true)) {
    LOG_FALLBACK(
        "A cast from VARCHAR to REAL or DOUBLE stays on the CPU under "
        "cast_string_to_floating_point_lenient_inf_nan");
    return true;
  }
  return false;
}

// Returns true if 'expr' holds a cast to TIMESTAMP WITH TIME ZONE.
bool containsCastToTimestampWithTimeZone(const core::TypedExprPtr& expr) {
  if (const auto body = lambdaBody(expr)) {
    return containsCastToTimestampWithTimeZone(body);
  }
  if (expr->isCastKind() && isTimestampWithTimeZoneType(expr->type())) {
    return true;
  }
  for (const auto& input : expr->inputs()) {
    if (containsCastToTimestampWithTimeZone(input)) {
      return true;
    }
  }
  return false;
}

// Returns true if 'expr' must stay on the CPU because it casts to TIMESTAMP
// WITH TIME ZONE in a session whose time zone is not UTC: the CPU reads the
// TIMESTAMP as a wall time of that zone, unless
// adjust_timestamp_to_session_timezone is on, and keys the result with the
// zone either way, where the GPU cast keys the instant with UTC. False when
// 'queryCtx' is null, where the default config sets no session time zone.
// Patch 60: returns true if 'expr' holds a cast from TIMESTAMP WITH TIME ZONE.
bool containsCastFromTimestampWithTimeZone(const core::TypedExprPtr& expr) {
  if (const auto body = lambdaBody(expr)) {
    return containsCastFromTimestampWithTimeZone(body);
  }
  if (expr->isCastKind() && !expr->inputs().empty() &&
      isTimestampWithTimeZoneType(expr->inputs()[0]->type())) {
    return true;
  }
  for (const auto& input : expr->inputs()) {
    if (containsCastFromTimestampWithTimeZone(input)) {
      return true;
    }
  }
  return false;
}

bool requiresCpuForTimestampWithTimeZoneCast(
    const core::TypedExprPtr& expr,
    core::QueryCtx* queryCtx) {
  if (queryCtx == nullptr) {
    return false;
  }
  // Patch 60: the GPU renders a TIMESTAMP WITH TIME ZONE in the zone of its
  // key; under adjust_timestamp_to_session_timezone the CPU cast to TIMESTAMP
  // gives the UTC instant, and under ignore_time_zone_label it renders the
  // session zone.
  if (containsCastFromTimestampWithTimeZone(expr)) {
    const auto& config = queryCtx->queryConfig();
    if (config.adjustTimestampToTimezone() || config.ignoreTimeZoneLabel()) {
      LOG_FALLBACK(
          "A cast from TIMESTAMP WITH TIME ZONE stays on the CPU under "
          "adjust_timestamp_to_session_timezone or ignore_time_zone_label");
      return true;
    }
  }
  if (!containsCastToTimestampWithTimeZone(expr)) {
    return false;
  }
  const auto sessionTimezone = queryCtx->queryConfig().sessionTimezone();
  if (prestosql::isUtcSessionTimeZone(sessionTimezone)) {
    return false;
  }
  LOG_FALLBACK(
      "A cast to TIMESTAMP WITH TIME ZONE stays on the CPU when the session "
      "time zone is not UTC: {}",
      sessionTimezone);
  return true;
}

// Optimizes 'expr' the way the operators do before compiling, so that a support
// check sees the same tree; see canExprRunOnGpu() in the header. Skips Velox's
// optimizer without a query context or pool.
core::TypedExprPtr optimizeForCheck(
    const core::TypedExprPtr& expr,
    core::QueryCtx* queryCtx,
    memory::MemoryPool* pool) {
  return optimizeForCudf(expr, queryCtx, pool);
}

// Decides canExprRunOnGpu() for an expression optimizeForCheck() returned.
bool canOptimizedExprRunOnGpu(
    const core::TypedExprPtr& checked,
    core::QueryCtx* queryCtx,
    bool allowFailingCastFromVarchar) {
  return !requiresCpuForTimezone(checked, queryCtx) &&
      !requiresCpuForCastConfig(checked, queryCtx) &&
      !requiresCpuForTimestampWithTimeZoneCast(checked, queryCtx) &&
      canBeEvaluatedByCudf(checked, allowFailingCastFromVarchar);
}

// Patch 98-operators: the conjuncts of a top-level AND chain, the expression
// itself when it is not an AND. The same split as
// ConjunctMaskedFilter::topLevelConjuncts() (exec/CudfConjunctMask.cpp),
// which evaluates them one by one on a retry; keep the two in step.
void collectTopLevelConjuncts(
    const core::TypedExprPtr& expr,
    std::vector<core::TypedExprPtr>& out) {
  if (expr->isCallKind()) {
    const auto& name = expr->asUnchecked<core::CallTypedExpr>()->name();
    if (name == "and" ||
        (name.size() > 4 && name.compare(name.size() - 4, 4, ".and") == 0)) {
      for (const auto& input : expr->inputs()) {
        collectTopLevelConjuncts(input, out);
      }
      return;
    }
  }
  out.push_back(expr);
}

} // namespace

bool containsCastFromVarchar(
    const core::TypedExprPtr& expr,
    bool floatingPointOnly) {
  if (const auto body = lambdaBody(expr)) {
    return containsCastFromVarchar(body, floatingPointOnly);
  }
  if (expr->isCastKind() && !expr->inputs().empty() &&
      expr->inputs()[0]->type()->isVarchar() &&
      (!floatingPointOnly || expr->type()->isReal() ||
       expr->type()->isDouble())) {
    return true;
  }
  for (const auto& input : expr->inputs()) {
    if (containsCastFromVarchar(input, floatingPointOnly)) {
      return true;
    }
  }
  return false;
}

bool containsTimestampToVarcharCast(const core::TypedExprPtr& expr) {
  if (const auto body = lambdaBody(expr)) {
    return containsTimestampToVarcharCast(body);
  }
  if (expr->isCastKind() && !expr->inputs().empty()) {
    const auto& sourceType = expr->inputs()[0]->type();
    if (sourceType->isTimestamp() && isPlainType(sourceType) &&
        expr->type()->isVarchar() && isPlainType(expr->type())) {
      return true;
    }
  }
  for (const auto& input : expr->inputs()) {
    if (containsTimestampToVarcharCast(input)) {
      return true;
    }
  }
  return false;
}

// Patch 131: the DOUBLE twin of containsTimestampToVarcharCast(), for the
// legacy_cast gate (requiresCpuForCastConfig() and castConfigCpuReason()):
// Patch 131 (review): under legacy_cast the CPU prints a DOUBLE through
// folly::to<std::string> (then the same ".0" normalisation), folly's shortest
// digits with its own fixed/exponent windows, e.g. "10000000.0" where Presto
// prints "1.0E7" (Conversions.h), so the cast stays on the CPU there.
bool containsDoubleToVarcharCast(const core::TypedExprPtr& expr) {
  if (const auto body = lambdaBody(expr)) {
    return containsDoubleToVarcharCast(body);
  }
  if (expr->isCastKind() && !expr->inputs().empty()) {
    const auto& sourceType = expr->inputs()[0]->type();
    if (sourceType->isDouble() && isPlainType(sourceType) &&
        expr->type()->isVarchar() && isPlainType(expr->type())) {
      return true;
    }
  }
  for (const auto& input : expr->inputs()) {
    if (containsDoubleToVarcharCast(input)) {
      return true;
    }
  }
  return false;
}

namespace {

// Rebuilds 'expr' over 'inputs' when they changed; the kinds the plans of a
// Presto query hold (call, cast, dereference, nested field access). Other
// kinds (lambdas, concat, constants, input columns) are returned as they are.
core::TypedExprPtr withInputs(
    const core::TypedExprPtr& expr,
    std::vector<core::TypedExprPtr> inputs) {
  bool changed = inputs.size() != expr->inputs().size();
  for (size_t i = 0; !changed && i < inputs.size(); ++i) {
    changed = inputs[i] != expr->inputs()[i];
  }
  if (!changed) {
    return expr;
  }
  switch (expr->kind()) {
    case core::ExprKind::kCall:
      return std::make_shared<core::CallTypedExpr>(
          expr->type(),
          std::move(inputs),
          expr->asUnchecked<core::CallTypedExpr>()->name());
    case core::ExprKind::kCast:
      return std::make_shared<core::CastTypedExpr>(
          expr->type(),
          std::move(inputs),
          expr->asUnchecked<core::CastTypedExpr>()->isTryCast());
    case core::ExprKind::kDereference:
      return std::make_shared<core::DereferenceTypedExpr>(
          expr->type(),
          std::move(inputs[0]),
          expr->asUnchecked<core::DereferenceTypedExpr>()->index());
    case core::ExprKind::kFieldAccess:
      return std::make_shared<core::FieldAccessTypedExpr>(
          expr->type(),
          std::move(inputs[0]),
          expr->asUnchecked<core::FieldAccessTypedExpr>()->name());
    default:
      return expr;
  }
}

bool isRowConstructor(const core::TypedExprPtr& expr) {
  return expr->isCallKind() &&
      expr->asUnchecked<core::CallTypedExpr>()->name() == "row_constructor";
}

// The name of a call without the function prefix, or "" for a non-call.
std::string callBaseName(const core::TypedExprPtr& expr) {
  if (!expr->isCallKind()) {
    return "";
  }
  const auto& name = expr->asUnchecked<core::CallTypedExpr>()->name();
  const auto& prefix = CudfConfig::getInstance().functionNamePrefix;
  return (!prefix.empty() && name.rfind(prefix, 0) == 0)
      ? name.substr(prefix.size())
      : name;
}

// True if 'expr' is a lambda of one VARCHAR argument whose body is
// 'function'(argument[, 'constantValue']): trim(x) or neq(x, '').
bool isUnaryVarcharLambda(
    const core::TypedExprPtr& expr,
    const std::string& function,
    const std::optional<std::string>& constantValue) {
  if (!expr->isLambdaKind()) {
    return false;
  }
  const auto* lambda = expr->asUnchecked<core::LambdaTypedExpr>();
  if (lambda->signature()->size() != 1 ||
      !lambda->signature()->childAt(0)->isVarchar()) {
    return false;
  }
  const auto& body = lambda->body();
  if (callBaseName(body) != function ||
      body->inputs().size() != (constantValue.has_value() ? 2 : 1)) {
    return false;
  }
  const auto& argument = body->inputs()[0];
  if (!argument->isFieldAccessKind() ||
      argument->asUnchecked<core::FieldAccessTypedExpr>()->name() !=
          lambda->signature()->nameOf(0)) {
    return false;
  }
  if (constantValue.has_value()) {
    const auto value = constantVarcharValue(body->inputs()[1]);
    return value.has_value() && std::string(*value) == *constantValue;
  }
  return true;
}

// Patch 73: the token-membership idiom of the telemetry queries,
//   contains(filter(transform(split(s, sep), x -> trim(x)), x -> x <> ''), v)
// ("v is one of the comma-separated entries of s") becomes the one cuDF
// function contains_trimmed_token(s, sep, v) (PrestoFunctions.cpp): it had no
// GPU evaluation of the lambdas before Patch 98-lambdas, and the one function
// still spares the two explodes and the regroup. Only the cuDF operators see
// the rewritten tree; a CPU fallback runs the original.
core::TypedExprPtr rewriteTokenMembership(const core::TypedExprPtr& expr) {
  if (callBaseName(expr) != "contains" || expr->inputs().size() != 2 ||
      !expr->type()->isBoolean()) {
    return expr;
  }
  const auto& filter = expr->inputs()[0];
  const auto& value = expr->inputs()[1];
  if (callBaseName(filter) != "filter" || filter->inputs().size() != 2 ||
      !value->type()->isVarchar() ||
      !isUnaryVarcharLambda(filter->inputs()[1], "neq", std::string())) {
    return expr;
  }
  const auto& transform = filter->inputs()[0];
  if (callBaseName(transform) != "transform" ||
      transform->inputs().size() != 2 ||
      !isUnaryVarcharLambda(transform->inputs()[1], "trim", std::nullopt)) {
    return expr;
  }
  const auto& split = transform->inputs()[0];
  if (callBaseName(split) != "split" || split->inputs().size() != 2 ||
      !split->inputs()[0]->type()->isVarchar() ||
      !constantVarcharValue(split->inputs()[1]).has_value()) {
    return expr;
  }
  return std::make_shared<core::CallTypedExpr>(
      BOOLEAN(),
      std::vector<core::TypedExprPtr>{
          split->inputs()[0], split->inputs()[1], value},
      CudfConfig::getInstance().functionNamePrefix + "contains_trimmed_token");
}

// Patch 90: x IN (e1, e2, ...) with non-constant elements arrives as
// in(x, array_constructor(e1, e2, ...)); the AST IN takes a constant list
// only (telemetry G03851: so.teststudio.job_id IN (r.teststudio_base_id,
// r.teststudio_change_id) failed its run-time check). Presto's IN over a list
// is x = e1 OR x = e2 OR ..., NULL when no element matches and a comparison
// is NULL, which is what the chain of ORs gives.
core::TypedExprPtr rewriteNonConstantIn(const core::TypedExprPtr& expr) {
  if (callBaseName(expr) != "in" || expr->inputs().size() != 2 ||
      expr->inputs()[1]->isConstantKind()) {
    return expr;
  }
  const auto& list = expr->inputs()[1];
  if (callBaseName(list) != "array_constructor" || list->inputs().empty()) {
    return expr;
  }
  const auto& value = expr->inputs()[0];
  core::TypedExprPtr result;
  for (const auto& element : list->inputs()) {
    core::TypedExprPtr eq = std::make_shared<core::CallTypedExpr>(
        BOOLEAN(), std::vector<core::TypedExprPtr>{value, element}, "eq");
    result = result == nullptr
        ? std::move(eq)
        : std::make_shared<core::CallTypedExpr>(
              BOOLEAN(),
              std::vector<core::TypedExprPtr>{std::move(result), std::move(eq)},
              "or");
  }
  return result;
}

// Patch 98-lambdas: a simple CASE, CASE s WHEN v1 THEN r1 WHEN v2 THEN r2
// [ELSE e] END, arrives from the SQL parser as the special form
// case(s, v1, r1, v2, r2, ..., [e]) (DuckParser.cpp detects it; CaseExpr
// evaluates the subject once), which no GPU evaluator takes: the telemetry's
// transform(a, x -> CASE x WHEN 'a' THEN 'A' ... END) kept its FilterProject
// on the CPU. It becomes switch(eq(s, v1), r1, eq(s, v2), r2, ..., [e]), the
// form Presto's planner gives a simple CASE, which the switch rewrite below
// then nests; the subject is evaluated per branch, as in that plan. A WHEN
// value of another type than the subject (an implicit cast the parser left
// in) keeps the CASE as it is, on the CPU.
core::TypedExprPtr rewriteSimpleCase(const core::TypedExprPtr& expr) {
  if (callBaseName(expr) != "case" || expr->inputs().size() < 3) {
    return expr;
  }
  const auto& inputs = expr->inputs();
  const auto& subject = inputs[0];
  std::vector<core::TypedExprPtr> branches;
  branches.reserve(inputs.size() - 1);
  size_t i = 1;
  for (; i + 1 < inputs.size(); i += 2) {
    if (!inputs[i]->type()->equivalent(*subject->type())) {
      // Patch 123: the one CASE shape that stays on the CPU, named.
      LOG_FALLBACK(
          "Simple CASE stays on the CPU: WHEN value of type {} is not of the "
          "subject's type {}: {}",
          inputs[i]->type()->toString(),
          subject->type()->toString(),
          expr->toString());
      return expr;
    }
    branches.push_back(std::make_shared<core::CallTypedExpr>(
        BOOLEAN(), std::vector<core::TypedExprPtr>{subject, inputs[i]}, "eq"));
    branches.push_back(inputs[i + 1]);
  }
  if (i < inputs.size()) {
    branches.push_back(inputs[i]); // ELSE
  }
  return std::make_shared<core::CallTypedExpr>(
      expr->type(), std::move(branches), "switch");
}

// Patch 83: a CASE with several WHEN branches arrives as
// switch(c1, v1, c2, v2, ..., [else]); the GPU SwitchFunction takes one
// branch (2 or 3 inputs). Nesting the branches, switch(c1, v1, switch(c2, v2,
// ..., [else])), keeps Presto's order of evaluation: the existing branch
// masking evaluates the inner switch (so c2 and the later conditions) only on
// the rows c1 did not take, a NULL condition counts as false, and the
// innermost switch without an ELSE yields NULL for the rows no branch took.
// 23 of 500 sampled telemetry queries (17.6k production runs a day) kept
// their FilterProject on the CPU for this shape. Patch 124: a chain whose
// conditions and column branches are all row-total takes first_match_case
// (rewriteFirstMatchCase() below) before this; the nested path remains for
// a chain with a node that may raise on a row, which the masks protect.
core::TypedExprPtr rewriteMultiBranchSwitch(const core::TypedExprPtr& expr) {
  if (callBaseName(expr) != "switch" || expr->inputs().size() < 4) {
    return expr;
  }
  const auto& inputs = expr->inputs();
  std::vector<core::TypedExprPtr> rest(inputs.begin() + 2, inputs.end());
  auto inner = rewriteMultiBranchSwitch(std::make_shared<core::CallTypedExpr>(
      expr->type(), std::move(rest), "switch"));
  return std::make_shared<core::CallTypedExpr>(
      expr->type(),
      std::vector<core::TypedExprPtr>{inputs[0], inputs[1], std::move(inner)},
      "switch");
}

// Patch 84: coalesce(ARRAY[...], ...) and coalesce(ROW(...), ...): the
// constructors never give NULL, so the first input is the result (Presto
// plans CONTAINS(COALESCE(ARRAY[a, b], ARRAY[]), v) this way).
core::TypedExprPtr rewriteCoalesceOfConstructor(const core::TypedExprPtr& expr) {
  if (callBaseName(expr) != "coalesce" || expr->inputs().empty()) {
    return expr;
  }
  const auto& first = expr->inputs()[0];
  const auto firstName = callBaseName(first);
  if ((firstName == "array_constructor" || firstName == "row_constructor") &&
      first->type()->equivalent(*expr->type())) {
    return first;
  }
  return expr;
}

// Patch 98-rewrites: floor(x) and ceil(x) of an integral x (BIGINT, INTEGER,
// SMALLINT, TINYINT) are x itself: Presto's division of two integers is an
// integer, so FLOOR(timestamp / 1000000) (telemetry G03227, 17 queries) and
// FLOOR(DATE_DIFF('day', d, ts) / 7) (G02231) take the floor of a BIGINT,
// which neither the function registry nor the AST evaluates.
core::TypedExprPtr rewriteIntegralFloorCeil(const core::TypedExprPtr& expr) {
  const auto name = callBaseName(expr);
  if ((name != "floor" && name != "ceil" && name != "ceiling") ||
      expr->inputs().size() != 1) {
    return expr;
  }
  const auto& input = expr->inputs()[0];
  const auto& type = input->type();
  const bool integral = isPlainType(type) &&
      (type->isBigint() || type->isInteger() || type->isSmallint() ||
       type->isTinyint());
  if (!integral || !type->equivalent(*expr->type())) {
    return expr;
  }
  return input;
}

// Patch 98-rewrites: is_finite(x) is x BETWEEN -DBL_MAX AND DBL_MAX (false for
// NaN and the infinities, NULL for NULL, as std::isfinite on the CPU) and
// is_nan(x) is x <> x; the between and the comparison run in the AST and the
// function evaluator, which have no is_finite or is_nan (telemetry G02584 and
// 15 more queries with IS_FINITE(CAST(x AS DOUBLE))).
core::TypedExprPtr rewriteIsFiniteIsNan(const core::TypedExprPtr& expr) {
  const auto name = callBaseName(expr);
  if ((name != "is_finite" && name != "is_nan") ||
      expr->inputs().size() != 1 || !expr->type()->isBoolean()) {
    return expr;
  }
  const auto& input = expr->inputs()[0];
  const auto& type = input->type();
  if (!isPlainType(type) || (!type->isDouble() && !type->isReal())) {
    return expr;
  }
  const auto& prefix = CudfConfig::getInstance().functionNamePrefix;
  if (name == "is_nan") {
    return std::make_shared<core::CallTypedExpr>(
        BOOLEAN(),
        std::vector<core::TypedExprPtr>{input, input},
        prefix + "neq");
  }
  core::TypedExprPtr lowest;
  core::TypedExprPtr highest;
  if (type->isDouble()) {
    lowest = std::make_shared<core::ConstantTypedExpr>(
        DOUBLE(), variant(std::numeric_limits<double>::lowest()));
    highest = std::make_shared<core::ConstantTypedExpr>(
        DOUBLE(), variant(std::numeric_limits<double>::max()));
  } else {
    lowest = std::make_shared<core::ConstantTypedExpr>(
        REAL(), variant(std::numeric_limits<float>::lowest()));
    highest = std::make_shared<core::ConstantTypedExpr>(
        REAL(), variant(std::numeric_limits<float>::max()));
  }
  return std::make_shared<core::CallTypedExpr>(
      BOOLEAN(),
      std::vector<core::TypedExprPtr>{
          input, std::move(lowest), std::move(highest)},
      prefix + "between");
}

// The non-null value of a constant BOOLEAN expression, from its value vector
// or its Variant.
std::optional<bool> constantBooleanValue(const core::TypedExprPtr& expr) {
  if (!expr->isConstantKind() || !expr->type()->isBoolean()) {
    return std::nullopt;
  }
  const auto* constExpr = expr->asUnchecked<core::ConstantTypedExpr>();
  if (constExpr->isNull()) {
    return std::nullopt;
  }
  if (constExpr->hasValueVector()) {
    return constExpr->valueVector()->as<SimpleVector<bool>>()->valueAt(0);
  }
  return constExpr->value().value<TypeKind::BOOLEAN>();
}

// Patch 98-rewrites: a IS DISTINCT FROM b (presto.default.distinct_from; 30
// telemetry queries: COALESCE(flag, FALSE) IS DISTINCT FROM TRUE, source IS
// DISTINCT FROM 'tracker-probe', old_value IS DISTINCT FROM new_value) has no
// cuDF function. Its rule, never NULL, true when one side alone is NULL and a
// <> b otherwise, becomes special forms and comparisons the GPU runs: with a
// NULL constant, the other side IS NOT NULL; with a constant TRUE or FALSE,
// NOT COALESCE(a, FALSE) or COALESCE(a, TRUE); with another non-null constant
// c, a IS NULL OR a <> c; and with two columns COALESCE(a <> b, NOT (a IS NULL
// AND b IS NULL)).
core::TypedExprPtr rewriteDistinctFrom(const core::TypedExprPtr& expr) {
  if (callBaseName(expr) != "distinct_from" || expr->inputs().size() != 2 ||
      !expr->type()->isBoolean()) {
    return expr;
  }
  auto left = expr->inputs()[0];
  auto right = expr->inputs()[1];
  if (!left->type()->equivalent(*right->type())) {
    return expr;
  }
  // Velox's distinct_from compares NaN equal to NaN (DistinctFromFunction's
  // kNullAsValue compare), cuDF's NOT_EQUAL is IEEE: DOUBLE and REAL operands
  // keep the call and run on the CPU.
  if (left->type()->isDouble() || left->type()->isReal()) {
    return expr;
  }
  const auto& prefix = CudfConfig::getInstance().functionNamePrefix;
  auto call = [](const std::string& name,
                 std::vector<core::TypedExprPtr> inputs) -> core::TypedExprPtr {
    return std::make_shared<core::CallTypedExpr>(
        BOOLEAN(), std::move(inputs), name);
  };
  auto isNull = [&](const core::TypedExprPtr& input) {
    return call("is_null", {input});
  };
  auto notOf = [&](const core::TypedExprPtr& input) {
    return call(prefix + "not", {input});
  };
  // The constant, if there is one, on the right.
  if (left->isConstantKind() && !right->isConstantKind()) {
    std::swap(left, right);
  }
  if (right->isConstantKind()) {
    if (left->isConstantKind()) {
      return expr; // Velox folds two constants.
    }
    if (right->asUnchecked<core::ConstantTypedExpr>()->isNull()) {
      return notOf(isNull(left));
    }
    if (const auto value = constantBooleanValue(right); value.has_value()) {
      auto coalesce = call(
          "coalesce",
          {left,
           std::make_shared<core::ConstantTypedExpr>(
               BOOLEAN(), variant(!*value))});
      return *value ? notOf(coalesce) : coalesce;
    }
    return call("or", {isNull(left), call(prefix + "neq", {left, right})});
  }
  return call(
      "coalesce",
      {call(prefix + "neq", {left, right}),
       notOf(call("and", {isNull(left), isNull(right)}))});
}

// Patch 98-strings: to_hex(to_big_endian_64(x)), the 16 upper-case hex digits
// of a BIGINT's big-endian bytes (the telemetry queries spell an error code as
// regexp_replace(lower(to_hex(to_big_endian_64(code))), '^0+', '')), becomes
// the one cuDF function to_hex_big_endian_64(x) (prestosql/StringFunctions.h):
// the VARBINARY between the two Presto functions has no GPU form of its own.
// Patch 130: to_hex(VARBINARY) and the digests have GPU forms now; this fused
// function stays for the integers_to_hex path.
// Only the cuDF operators see the rewritten tree; a CPU fallback runs the
// original. A constant x is left alone (Velox folds it; the GPU function takes
// a column).
core::TypedExprPtr rewriteToHexBigEndian64(const core::TypedExprPtr& expr) {
  if (callBaseName(expr) != "to_hex" || expr->inputs().size() != 1 ||
      !expr->type()->isVarchar()) {
    return expr;
  }
  const auto& bytes = expr->inputs()[0];
  if (callBaseName(bytes) != "to_big_endian_64" ||
      bytes->inputs().size() != 1) {
    return expr;
  }
  const auto& value = bytes->inputs()[0];
  // The plain BIGINT only: Type::isBigint() is true for every BIGINT-kind
  // type (a short DECIMAL, TIME, the intervals, TIMESTAMP WITH TIME ZONE).
  if (value->isConstantKind() || !value->type()->isBigint() ||
      !isPlainType(value->type())) {
    return expr;
  }
  return std::make_shared<core::CallTypedExpr>(
      expr->type(),
      std::vector<core::TypedExprPtr>{value},
      CudfConfig::getInstance().functionNamePrefix + "to_hex_big_endian_64");
}

// Patch 98-arrays: the elements of a non-null constant array of scalar
// elements as Variants (a null element a null Variant), read from its value
// vector or its Variant. Nullopt for anything else.
std::optional<std::vector<Variant>> constantArrayElements(
    const core::TypedExprPtr& expr) {
  if (!expr->isConstantKind() || !expr->type()->isArray()) {
    return std::nullopt;
  }
  const auto& elementType = expr->type()->asArray().elementType();
  if (!hasCudfScalar(elementType)) {
    return std::nullopt;
  }
  const auto* constExpr = expr->asUnchecked<core::ConstantTypedExpr>();
  const auto kind = elementType->kind();
  if (constExpr->hasValueVector()) {
    const auto& wrapper = constExpr->valueVector();
    if (wrapper->isNullAt(0)) {
      return std::nullopt;
    }
    const auto* base = wrapper->wrappedVector();
    if (base->encoding() != VectorEncoding::Simple::ARRAY) {
      return std::nullopt;
    }
    const auto* array = base->as<ArrayVector>();
    const auto row = wrapper->wrappedIndex(0);
    const auto offset = array->offsetAt(row);
    const auto size = array->sizeAt(row);
    const auto& values = array->elements();
    std::vector<Variant> elements;
    elements.reserve(size);
    for (auto i = offset; i < offset + size; ++i) {
      if (values->isNullAt(i)) {
        elements.push_back(Variant::null(kind));
      } else {
        elements.push_back(
            VELOX_DYNAMIC_SCALAR_TYPE_DISPATCH(getVariant, kind, values, i));
      }
    }
    return elements;
  }
  const auto& value = constExpr->value();
  if (value.isNull()) {
    return std::nullopt;
  }
  return value.value<TypeKind::ARRAY>();
}

// Patch 98-arrays: the value of a non-null scalar constant as a Variant.
std::optional<Variant> constantScalarVariant(const core::TypedExprPtr& expr) {
  if (!expr->isConstantKind() || !hasCudfScalar(expr->type())) {
    return std::nullopt;
  }
  const auto* constExpr = expr->asUnchecked<core::ConstantTypedExpr>();
  if (constExpr->hasValueVector()) {
    const auto& vector = constExpr->valueVector();
    if (vector->isNullAt(0)) {
      return std::nullopt;
    }
    return VELOX_DYNAMIC_SCALAR_TYPE_DISPATCH(
        getVariant, expr->type()->kind(), vector, 0);
  }
  if (constExpr->value().isNull()) {
    return std::nullopt;
  }
  return constExpr->value();
}

// Patch 98-arrays: true for a non-null constant array without elements.
bool isEmptyConstantArray(const core::TypedExprPtr& expr) {
  const auto elements = constantArrayElements(expr);
  return elements.has_value() && elements->empty();
}

// Patch 98-arrays: true for the types the AST compares with EQUAL as
// contains() does: strings and plain integers (no DATE, DECIMAL, interval,
// TIMESTAMP or BOOLEAN, and no REAL or DOUBLE: contains() is NaN-aware where
// the AST's EQUAL and IN are IEEE, so floating-point arrays keep
// ArrayContainsFunction).
bool isAstEqualityType(const TypePtr& type) {
  if (type->isIntervalDayTime()) {
    return false;
  }
  const auto cudfType = tryVeloxToCudfDataType(type);
  if (!cudfType.has_value()) {
    return false;
  }
  switch (cudfType->id()) {
    case cudf::type_id::STRING:
    case cudf::type_id::INT8:
    case cudf::type_id::INT16:
    case cudf::type_id::INT32:
    case cudf::type_id::INT64:
      return true;
    default:
      return false;
  }
}

// Patch 98-arrays: contains(ARRAY[e1, ..., en], x) with x a constant or an
// input column becomes e1 = x OR ... OR en = x. Presto's result (true on a
// match, NULL when x is NULL or when no element matches and one is NULL, else
// false) is the three-valued OR of the equalities, which the AST evaluates in
// one kernel where ArrayContainsFunction builds a lists column and searches
// it (14 sampled telemetry queries: CONTAINS(ARRAY[program_name,
// project_name, set_element_name], 'mlops')). An x that is an expression keeps
// the function, which evaluates it once. Patch 129: arrays_overlap over a
// constructor and the IN over a row_constructor take the same route in
// rewriteSetMembership() below.
core::TypedExprPtr rewriteContainsOfConstructor(const core::TypedExprPtr& expr) {
  if (callBaseName(expr) != "contains" || expr->inputs().size() != 2 ||
      !expr->type()->isBoolean()) {
    return expr;
  }
  const auto& array = expr->inputs()[0];
  const auto& value = expr->inputs()[1];
  if (callBaseName(array) != "array_constructor" || array->inputs().empty() ||
      !array->type()->isArray() ||
      (!value->isConstantKind() && !isInputFieldReference(value))) {
    return expr;
  }
  const auto& elementType = array->type()->asArray().elementType();
  if (!value->type()->equivalent(*elementType) ||
      !isAstEqualityType(elementType)) {
    return expr;
  }
  for (const auto& element : array->inputs()) {
    if (!element->type()->equivalent(*elementType)) {
      return expr;
    }
  }
  const auto eqName = CudfConfig::getInstance().functionNamePrefix + "eq";
  core::TypedExprPtr result;
  for (const auto& element : array->inputs()) {
    core::TypedExprPtr eq = std::make_shared<core::CallTypedExpr>(
        BOOLEAN(), std::vector<core::TypedExprPtr>{element, value}, eqName);
    result = result == nullptr
        ? std::move(eq)
        : std::make_shared<core::CallTypedExpr>(
              BOOLEAN(),
              std::vector<core::TypedExprPtr>{std::move(result), std::move(eq)},
              "or");
  }
  return result;
}

// Patch 98-arrays: contains(ARRAY['a', 'b', ...], x) over a constant array
// (the telemetry's CONTAINS(SPLIT('0x330 0x7C6 ...', ' '), v), which folds to
// one; 5 sampled queries) is x IN ('a', 'b', ...): the same three-valued
// result, evaluated by the AST as a chain of equalities. Only for an array
// without a NULL element (the AST IN leaves those out, which would turn
// Presto's NULL into false), of at most 256 elements, over the types the AST
// compares. Patch 129: the arrays_overlap and row_constructor rewrites below
// share the type and NULL guards, with a cap of their own.
constexpr size_t kMaxContainsInListSize = 256;

core::TypedExprPtr rewriteContainsOfConstantArray(
    const core::TypedExprPtr& expr) {
  if (callBaseName(expr) != "contains" || expr->inputs().size() != 2 ||
      !expr->type()->isBoolean()) {
    return expr;
  }
  const auto& array = expr->inputs()[0];
  const auto& value = expr->inputs()[1];
  if (!array->isConstantKind() || !array->type()->isArray() ||
      value->isConstantKind()) {
    return expr;
  }
  const auto& elementType = array->type()->asArray().elementType();
  if (!value->type()->equivalent(*elementType) ||
      !isAstEqualityType(elementType)) {
    return expr;
  }
  const auto elements = constantArrayElements(array);
  if (!elements.has_value() || elements->empty() ||
      elements->size() > kMaxContainsInListSize) {
    return expr;
  }
  for (const auto& element : *elements) {
    if (element.isNull()) {
      return expr;
    }
  }
  return std::make_shared<core::CallTypedExpr>(
      BOOLEAN(), std::vector<core::TypedExprPtr>{value, array}, "in");
}

// ---------------------------------------------------------------------------
// Patch 129: set-membership predicates over constructors on the GPU.
//
// Two WHERE shapes of the telemetry have no GPU evaluator: Presto's
// ARRAYS_OVERLAP(ARRAY[e1, .., en], ARRAY['a', ..]) (no cuDF arrays_overlap
// exists) and (e1, e2) IN (('u', 'd'), ..), planned as
// in(row_constructor(e1, e2), {{u, d}, ..}) or, for one row, as
// eq(row_constructor(e1, e2), {u, d}) (the AST's IN takes a scalar left side
// and a constant list; eq has no ROW form). Both are combinations of the
// equalities the AST already evaluates with Presto's three-valued semantics,
// by the CPU's own code:
//  - ArraysOverlapFunction gives TRUE at the first non-NULL element found in
//    the constant set, NULL when nothing matched and a NULL element was
//    seen, FALSE otherwise (ArrayIntersectExcept.cpp): the Kleene OR of
//    in(e1, C*), .., in(en, C*) over the distinct constants C*, each IN
//    being TRUE on a match, NULL for a NULL ei and FALSE otherwise when C*
//    holds no NULL. Both operand orders: the CPU swaps a constant left side.
//  - VectorSetInPredicate gives TRUE on an exact row match, NULL on an
//    indeterminate one and FALSE otherwise (InPredicate.cpp), ROW equality
//    being the Kleene AND over the fields (ComplexVector.cpp): the OR over
//    the distinct constant rows of the AND over eq(ei, c_ji), nested
//    left-deep as rewriteContainsOfConstructor() nests;
//    eq(row_constructor(..), ROW c) is the one-row case, AND_i eq(ei, ci).
//    For two fields with a field that is no input column the rows are
//    grouped by that field's constants, OR_d and(eq(e_g, d), in(e_o, U_d)),
//    exact by distributivity (AND over OR holds in the three-valued logic),
//    so the field's expression is compiled once per distinct constant and
//    not once per row (the AST compiles a sub-expression per occurrence).
// Admitted for strings and plain integers (isAstEqualityType(), as the
// contains rewrites: the CPU is NaN-aware where the AST's EQUAL is IEEE;
// Patch 129 (review): VARBINARY, an AST string too, is declined, since the
// constant readers give VARCHAR Variants, which ConstantTypedExpr rejects
// for a VARBINARY type), for constants without NULLs (a NULL element or
// field would need a NULL literal the AST drops) and for at most
// cudf.set_membership_rewrite_max_terms equality terms (n x K* for the
// array, m* x k for the rows) after de-duplication. A declined node keeps
// today's placement and names its reason (setMembershipDeclineReason()),
// which canBeEvaluatedByCudf() and cudfEvaluationCpuReason() surface as
// "set membership stays on the CPU: <reason>" in place of the generic text.
// cudf.set_membership_rewrites_enabled=false keeps both shapes on the CPU as
// before this patch, for comparisons.
// ---------------------------------------------------------------------------

// Patch 129: the value of a scalar vector at 'index' as a Variant, read from
// the vector a wrapper decodes to (getVariant() of AstUtils.h takes the
// shared pointer of an unwrapped vector, which wrappedVector() does not
// give).
template <TypeKind KIND>
Variant scalarVariantAt(const BaseVector* vector, vector_size_t index) {
  using T = typename facebook::velox::KindToFlatVector<KIND>::WrapperType;
  if constexpr (!std::is_same_v<T, ComplexType>) {
    return vector->as<SimpleVector<T>>()->valueAt(index);
  } else {
    return Variant();
  }
}

// Patch 129: the rows of a non-NULL constant ARRAY(ROW(..)) of scalar fields
// as Variants per field, or nullopt when 'expr' is no such constant;
// 'hasNull' is set when a row is NULL or holds a NULL field, the CPU's own
// test (InPredicate.cpp), and such a row is left out. constantArrayElements()
// stops at a ROW element type, which has no cuDF scalar. The elements of a
// constant ArrayVector and the children of its RowVector may be dictionary-
// or constant-wrapped, so every read goes through wrappedVector() at
// wrappedIndex(), as InPredicate reads the list.
struct ConstantRows {
  std::vector<std::vector<Variant>> rows;
  bool hasNull{false};
};

std::optional<ConstantRows> constantRowList(const core::TypedExprPtr& expr) {
  if (!expr->isConstantKind() || !expr->type()->isArray() ||
      !expr->type()->asArray().elementType()->isRow()) {
    return std::nullopt;
  }
  const auto& rowType = expr->type()->asArray().elementType()->asRow();
  const size_t fieldCount = rowType.size();
  for (size_t i = 0; i < fieldCount; ++i) {
    if (!hasCudfScalar(rowType.childAt(i))) {
      return std::nullopt;
    }
  }
  const auto* constExpr = expr->asUnchecked<core::ConstantTypedExpr>();
  ConstantRows result;
  if (constExpr->hasValueVector()) {
    const auto& wrapper = constExpr->valueVector();
    if (wrapper->isNullAt(0)) {
      return std::nullopt;
    }
    const auto* base = wrapper->wrappedVector();
    if (base->encoding() != VectorEncoding::Simple::ARRAY) {
      return std::nullopt;
    }
    const auto* array = base->as<ArrayVector>();
    const auto arrayRow = wrapper->wrappedIndex(0);
    const auto offset = array->offsetAt(arrayRow);
    const auto size = array->sizeAt(arrayRow);
    const auto& elements = array->elements();
    const auto* rows = elements->wrappedVector();
    if (rows->encoding() != VectorEncoding::Simple::ROW ||
        rows->as<RowVector>()->childrenSize() != fieldCount) {
      return std::nullopt;
    }
    const auto& children = rows->as<RowVector>()->children();
    result.rows.reserve(size);
    for (auto j = offset; j < offset + size; ++j) {
      if (elements->containsNullAt(j)) {
        result.hasNull = true;
        continue;
      }
      const auto index = elements->wrappedIndex(j);
      std::vector<Variant> fields;
      fields.reserve(fieldCount);
      for (size_t i = 0; i < fieldCount; ++i) {
        fields.push_back(VELOX_DYNAMIC_SCALAR_TYPE_DISPATCH(
            scalarVariantAt,
            rowType.childAt(i)->kind(),
            children[i]->wrappedVector(),
            children[i]->wrappedIndex(index)));
      }
      result.rows.push_back(std::move(fields));
    }
    return result;
  }
  const auto& value = constExpr->value();
  if (value.isNull()) {
    return std::nullopt;
  }
  for (const auto& row : value.value<TypeKind::ARRAY>()) {
    if (row.isNull()) {
      result.hasNull = true;
      continue;
    }
    if (row.kind() != TypeKind::ROW) {
      return std::nullopt;
    }
    const auto& fields = row.value<TypeKind::ROW>();
    if (fields.size() != fieldCount) {
      return std::nullopt;
    }
    if (std::any_of(fields.begin(), fields.end(), [](const Variant& field) {
          return field.isNull();
        })) {
      result.hasNull = true;
      continue;
    }
    result.rows.push_back(fields);
  }
  return result;
}

// Patch 129: the fields of a non-NULL constant ROW of scalar fields as
// Variants, a NULL field a null Variant (the planner's form of a one-row IN
// list: eq(row_constructor(..), ROW constant)); nullopt when 'expr' is no
// such constant.
std::optional<std::vector<Variant>> constantRowFields(
    const core::TypedExprPtr& expr) {
  if (!expr->isConstantKind() || !expr->type()->isRow()) {
    return std::nullopt;
  }
  const auto& rowType = expr->type()->asRow();
  const size_t fieldCount = rowType.size();
  for (size_t i = 0; i < fieldCount; ++i) {
    if (!hasCudfScalar(rowType.childAt(i))) {
      return std::nullopt;
    }
  }
  const auto* constExpr = expr->asUnchecked<core::ConstantTypedExpr>();
  if (constExpr->hasValueVector()) {
    const auto& wrapper = constExpr->valueVector();
    if (wrapper->isNullAt(0)) {
      return std::nullopt;
    }
    const auto* row = wrapper->wrappedVector();
    if (row->encoding() != VectorEncoding::Simple::ROW ||
        row->as<RowVector>()->childrenSize() != fieldCount) {
      return std::nullopt;
    }
    const auto& children = row->as<RowVector>()->children();
    const auto index = wrapper->wrappedIndex(0);
    std::vector<Variant> fields;
    fields.reserve(fieldCount);
    for (size_t i = 0; i < fieldCount; ++i) {
      const auto kind = rowType.childAt(i)->kind();
      if (children[i]->isNullAt(index)) {
        fields.push_back(Variant::null(kind));
      } else {
        fields.push_back(VELOX_DYNAMIC_SCALAR_TYPE_DISPATCH(
            scalarVariantAt,
            kind,
            children[i]->wrappedVector(),
            children[i]->wrappedIndex(index)));
      }
    }
    return fields;
  }
  const auto& value = constExpr->value();
  if (value.isNull() || value.value<TypeKind::ROW>().size() != fieldCount) {
    return std::nullopt;
  }
  return value.value<TypeKind::ROW>();
}

// Patch 129: the most equality terms a rewrite may build for one predicate
// after de-duplication (cudf.set_membership_rewrite_max_terms), and the
// reason text when 'terms' exceed it.
int64_t setMembershipTermLimit() {
  return CudfConfig::getInstance().setMembershipRewriteMaxTerms;
}

std::optional<std::string> setMembershipTermsReason(size_t terms) {
  const auto limit = setMembershipTermLimit();
  if (static_cast<int64_t>(terms) <= limit) {
    return std::nullopt;
  }
  return fmt::format(
      "{} equality terms exceed cudf.set_membership_rewrite_max_terms={}",
      terms,
      limit);
}

// Patch 129: a set-membership shape kept as it is, its reason logged under
// debugEnabled only here: the admission names it in its own fallback line.
core::TypedExprPtr keepSetMembership(
    const core::TypedExprPtr& expr,
    const std::string& reason) {
  if (CudfConfig::getInstance().debugEnabled) {
    LOG(INFO) << "Patch 129: set membership kept on the CPU (" << reason
              << "): " << expr->toString();
  }
  return expr;
}

// Patch 129: the left-deep binary chain op(op(t1, t2), t3) .. of
// rewriteContainsOfConstructor(), the special form named without prefix
// (the AST takes a binary and / or); a single term is itself.
core::TypedExprPtr logicalChain(
    std::vector<core::TypedExprPtr> terms,
    const char* name) {
  core::TypedExprPtr result;
  for (auto& term : terms) {
    result = result == nullptr
        ? std::move(term)
        : std::make_shared<core::CallTypedExpr>(
              BOOLEAN(),
              std::vector<core::TypedExprPtr>{
                  std::move(result), std::move(term)},
              name);
  }
  return result;
}

core::TypedExprPtr orChain(std::vector<core::TypedExprPtr> terms) {
  return logicalChain(std::move(terms), "or");
}

core::TypedExprPtr andChain(std::vector<core::TypedExprPtr> terms) {
  return logicalChain(std::move(terms), "and");
}

// Patch 129: the constructor and the constant array of
// arrays_overlap(array_constructor(e1, .., en), C) in either order, or
// nullopt when 'expr' is no such call (an ARRAY column or a split() on the
// left is no Patch 129 shape and keeps the generic text).
struct ArraysOverlapOperands {
  core::TypedExprPtr constructor;
  core::TypedExprPtr constants;
};

std::optional<ArraysOverlapOperands> arraysOverlapOperands(
    const core::TypedExprPtr& expr) {
  if (callBaseName(expr) != "arrays_overlap" || expr->inputs().size() != 2 ||
      !expr->type()->isBoolean()) {
    return std::nullopt;
  }
  const auto isConstructor = [](const core::TypedExprPtr& input) {
    return callBaseName(input) == "array_constructor" &&
        !input->inputs().empty() && input->type()->isArray();
  };
  const auto isConstantArray = [](const core::TypedExprPtr& input) {
    return input->isConstantKind() && input->type()->isArray();
  };
  const auto& left = expr->inputs()[0];
  const auto& right = expr->inputs()[1];
  if (isConstructor(left) && isConstantArray(right)) {
    return ArraysOverlapOperands{left, right};
  }
  if (isConstantArray(left) && isConstructor(right)) {
    return ArraysOverlapOperands{right, left};
  }
  return std::nullopt;
}

// Patch 129: the distinct constants of rewrite A in their first order, and
// whether the array held a repeat (then the IN takes a new constant over
// them; else the planner's own node).
struct DistinctConstants {
  std::vector<Variant> values;
  bool deduplicated{false};
};

// Patch 129: why rewrite A keeps 'operands', the reasons in the order of
// section 3.3 of the design, or nullopt when the rewrite applies; then
// 'admitted', when given, receives the distinct constants. A constant the
// reader cannot decode (no planner builds one) gives nullopt without them.
std::optional<std::string> arraysOverlapDeclineReason(
    const ArraysOverlapOperands& operands,
    std::optional<DistinctConstants>* admitted) {
  if (!CudfConfig::getInstance().setMembershipRewritesEnabled) {
    return "cudf.set_membership_rewrites_enabled=false";
  }
  const auto& constants = operands.constants;
  if (constants->asUnchecked<core::ConstantTypedExpr>()->isNull()) {
    return "constant array is NULL";
  }
  const auto& elementType = constants->type()->asArray().elementType();
  // Patch 129 (review): VARBINARY reads back as a VARCHAR Variant, which
  // ConstantTypedExpr rejects for the de-duplicated list; it is declined.
  if (!isAstEqualityType(elementType) ||
      elementType->kind() == TypeKind::VARBINARY) {
    return fmt::format(
        "element type {} is not an AST equality type",
        elementType->kindName());
  }
  const auto elements = constantArrayElements(constants);
  if (!elements.has_value()) {
    return std::nullopt;
  }
  if (elements->empty()) {
    return "constant array is empty";
  }
  for (const auto& element : *elements) {
    if (element.isNull()) {
      return "constant array has a NULL element";
    }
  }
  for (const auto& element : operands.constructor->inputs()) {
    if (!element->type()->equivalent(*elementType)) {
      return "array elements are not of the constant array's element type";
    }
  }
  DistinctConstants distinct;
  std::set<Variant> seen;
  for (const auto& element : *elements) {
    if (seen.insert(element).second) {
      distinct.values.push_back(element);
    }
  }
  distinct.deduplicated = distinct.values.size() != elements->size();
  if (auto reason = setMembershipTermsReason(
          operands.constructor->inputs().size() * distinct.values.size())) {
    return reason;
  }
  if (admitted != nullptr) {
    *admitted = std::move(distinct);
  }
  return std::nullopt;
}

// Patch 129: arrays_overlap(array_constructor(e1, .., en), C) and its mirror
// image become in(e1, C*) OR .. OR in(en, C*) over the distinct constants
// (section 3 of the design); the in and or calls named without prefix, as
// rewriteContainsOfConstantArray() and rewriteContainsOfConstructor() name
// theirs.
core::TypedExprPtr rewriteArraysOverlapOfConstructor(
    const core::TypedExprPtr& expr) {
  const auto operands = arraysOverlapOperands(expr);
  if (!operands.has_value()) {
    return expr;
  }
  std::optional<DistinctConstants> admitted;
  if (const auto reason = arraysOverlapDeclineReason(*operands, &admitted)) {
    return keepSetMembership(expr, *reason);
  }
  if (!admitted.has_value()) {
    return expr;
  }
  core::TypedExprPtr list = operands->constants;
  if (admitted->deduplicated) {
    list = std::make_shared<core::ConstantTypedExpr>(
        list->type(), Variant::array(std::move(admitted->values)));
  }
  std::vector<core::TypedExprPtr> terms;
  terms.reserve(operands->constructor->inputs().size());
  for (const auto& element : operands->constructor->inputs()) {
    terms.push_back(std::make_shared<core::CallTypedExpr>(
        BOOLEAN(), std::vector<core::TypedExprPtr>{element, list}, "in"));
  }
  return orChain(std::move(terms));
}

// Patch 129: a row_constructor call of one or more fields, typed by them.
bool isRowConstructorOfFields(const core::TypedExprPtr& expr) {
  return callBaseName(expr) == "row_constructor" && !expr->inputs().empty() &&
      expr->type()->isRow() && expr->type()->size() == expr->inputs().size();
}

// Patch 129: the constructor and the constant of in(row_constructor(e1, ..,
// ek), R), or of eq(row_constructor(e1, .., ek), ROW c) in either order (the
// planner's form of a one-row IN list; 'oneRow'); nullopt when 'expr' is no
// such call. The in form takes any list, so that one that is no constant
// ARRAY(ROW) literal names its reason.
struct RowMembershipOperands {
  core::TypedExprPtr constructor;
  core::TypedExprPtr constant;
  bool oneRow{false};
};

std::optional<RowMembershipOperands> rowMembershipOperands(
    const core::TypedExprPtr& expr) {
  if (expr->inputs().size() != 2 || !expr->type()->isBoolean()) {
    return std::nullopt;
  }
  const auto name = callBaseName(expr);
  const auto& left = expr->inputs()[0];
  const auto& right = expr->inputs()[1];
  if (name == "in") {
    if (!isRowConstructorOfFields(left)) {
      return std::nullopt;
    }
    return RowMembershipOperands{left, right, false};
  }
  if (name != "eq") {
    return std::nullopt;
  }
  const auto isRowConstant = [](const core::TypedExprPtr& input,
                                const core::TypedExprPtr& constructor) {
    return input->isConstantKind() && input->type()->isRow() &&
        input->type()->size() == constructor->inputs().size();
  };
  if (isRowConstructorOfFields(left) && isRowConstant(right, left)) {
    return RowMembershipOperands{left, right, true};
  }
  if (isRowConstructorOfFields(right) && isRowConstant(left, right)) {
    return RowMembershipOperands{right, left, true};
  }
  return std::nullopt;
}

// Patch 129: the ROW type of the constant rows: the eq form's constant, the
// in form's list element (a constant ARRAY(ROW) by then).
const RowType& constantRowType(const RowMembershipOperands& operands) {
  return operands.oneRow
      ? operands.constant->type()->asRow()
      : operands.constant->type()->asArray().elementType()->asRow();
}

// Patch 129: why rewrite B keeps 'operands', the reasons in the order of
// section 4.4 of the design, or nullopt when the rewrite applies; then
// 'admitted', when given, receives the distinct constant rows in their first
// order. A constant the reader cannot decode gives nullopt without them.
std::optional<std::string> rowConstructorInDeclineReason(
    const RowMembershipOperands& operands,
    std::optional<std::vector<std::vector<Variant>>>* admitted) {
  if (!CudfConfig::getInstance().setMembershipRewritesEnabled) {
    return "cudf.set_membership_rewrites_enabled=false";
  }
  const auto& fields = operands.constructor->inputs();
  const auto& constant = operands.constant;
  const auto* constExpr = constant->isConstantKind()
      ? constant->asUnchecked<core::ConstantTypedExpr>()
      : nullptr;
  if (!operands.oneRow &&
      (constExpr == nullptr || !constant->type()->isArray() ||
       !constant->type()->asArray().elementType()->isRow() ||
       constant->type()->asArray().elementType()->size() != fields.size() ||
       constExpr->isNull())) {
    return "the list is not a constant ARRAY(ROW) literal";
  }
  const auto& rowType = constantRowType(operands);
  for (size_t i = 0; i < fields.size(); ++i) {
    const auto& fieldType = rowType.childAt(i);
    // Patch 129 (review): VARBINARY reads back as a VARCHAR Variant, which
    // ConstantTypedExpr rejects for the field equalities; it is declined.
    if (!isAstEqualityType(fieldType) ||
        fieldType->kind() == TypeKind::VARBINARY) {
      return fmt::format(
          "field {} of type {} is not an AST equality type",
          i + 1,
          fieldType->kindName());
    }
    if (!fields[i]->type()->equivalent(*fieldType)) {
      return fmt::format("field {} is not of the constant row's type", i + 1);
    }
  }
  std::vector<std::vector<Variant>> rows;
  if (operands.oneRow) {
    if (constExpr->isNull()) {
      return "a constant row is NULL or holds a NULL field";
    }
    auto row = constantRowFields(constant);
    if (!row.has_value()) {
      return std::nullopt;
    }
    for (const auto& field : *row) {
      if (field.isNull()) {
        return "a constant row is NULL or holds a NULL field";
      }
    }
    rows.push_back(std::move(*row));
  } else {
    auto list = constantRowList(constant);
    if (!list.has_value()) {
      return std::nullopt;
    }
    if (list->rows.empty() && !list->hasNull) {
      return "the list is empty";
    }
    if (list->hasNull) {
      return "a constant row is NULL or holds a NULL field";
    }
    rows = std::move(list->rows);
  }
  // The distinct rows in their first order: the CPU's set holds no repeat.
  std::vector<std::vector<Variant>> distinct;
  std::set<Variant> seen;
  for (auto& row : rows) {
    if (seen.insert(Variant::row(row)).second) {
      distinct.push_back(std::move(row));
    }
  }
  if (auto reason =
          setMembershipTermsReason(distinct.size() * fields.size())) {
    return reason;
  }
  if (admitted != nullptr) {
    *admitted = std::move(distinct);
  }
  return std::nullopt;
}

// Patch 129: in(row_constructor(e1, .., ek), R) becomes the OR over the
// distinct rows of the AND over the field equalities, eq named with the
// function prefix as rewriteContainsOfConstructor() names it; grouped by a
// field that is no input column when k = 2 and more than one row remains;
// eq(row_constructor(..), ROW c) is the one-row form (section 4 of the
// design). Patch 129 (review): the grouped form has an and root whenever
// the grouping field has one distinct constant, with the same conjunct
// split by collectTopLevelConjuncts() as the one-row forms (section 5.4 of
// the design: the two differ from the CPU's one call only when a field
// expression raises, which no admitted field expression of the table does).
core::TypedExprPtr rewriteRowConstructorIn(const core::TypedExprPtr& expr) {
  const auto operands = rowMembershipOperands(expr);
  if (!operands.has_value()) {
    return expr;
  }
  std::optional<std::vector<std::vector<Variant>>> admitted;
  if (const auto reason =
          rowConstructorInDeclineReason(*operands, &admitted)) {
    return keepSetMembership(expr, *reason);
  }
  if (!admitted.has_value()) {
    return expr;
  }
  const auto& rows = *admitted;
  const auto& fields = operands->constructor->inputs();
  const auto& rowType = constantRowType(*operands);
  const auto eqName = CudfConfig::getInstance().functionNamePrefix + "eq";
  const auto equality = [&](size_t i, Variant value) -> core::TypedExprPtr {
    return std::make_shared<core::CallTypedExpr>(
        BOOLEAN(),
        std::vector<core::TypedExprPtr>{
            fields[i],
            std::make_shared<core::ConstantTypedExpr>(
                rowType.childAt(i), std::move(value))},
        eqName);
  };
  // The grouped form: the grouping field is the one, among the fields that
  // are no input column (a column is an AST reference and costs nothing per
  // copy), with the fewest distinct constants.
  if (fields.size() == 2 && rows.size() > 1) {
    std::optional<size_t> groupField;
    size_t fewest = 0;
    for (size_t g = 0; g < 2; ++g) {
      if (isInputFieldReference(fields[g])) {
        continue;
      }
      std::set<Variant> values;
      for (const auto& row : rows) {
        values.insert(row[g]);
      }
      if (!groupField.has_value() || values.size() < fewest) {
        groupField = g;
        fewest = values.size();
      }
    }
    if (groupField.has_value()) {
      const size_t g = *groupField;
      const size_t o = 1 - g;
      std::vector<Variant> keys;
      std::vector<std::vector<Variant>> members;
      std::map<Variant, size_t> groupOf;
      for (const auto& row : rows) {
        const auto [it, inserted] = groupOf.emplace(row[g], keys.size());
        if (inserted) {
          keys.push_back(row[g]);
          members.emplace_back();
        }
        members[it->second].push_back(row[o]);
      }
      std::vector<core::TypedExprPtr> groups;
      groups.reserve(keys.size());
      for (size_t d = 0; d < keys.size(); ++d) {
        core::TypedExprPtr membership;
        if (members[d].size() == 1) {
          membership = equality(o, members[d].front());
        } else {
          membership = std::make_shared<core::CallTypedExpr>(
              BOOLEAN(),
              std::vector<core::TypedExprPtr>{
                  fields[o],
                  std::make_shared<core::ConstantTypedExpr>(
                      ARRAY(rowType.childAt(o)),
                      Variant::array(std::move(members[d])))},
              "in");
        }
        groups.push_back(
            andChain({equality(g, keys[d]), std::move(membership)}));
      }
      return orChain(std::move(groups));
    }
  }
  // The plain form, the one-row forms among them.
  std::vector<core::TypedExprPtr> disjuncts;
  disjuncts.reserve(rows.size());
  for (const auto& row : rows) {
    std::vector<core::TypedExprPtr> conjuncts;
    conjuncts.reserve(fields.size());
    for (size_t i = 0; i < fields.size(); ++i) {
      conjuncts.push_back(equality(i, row[i]));
    }
    disjuncts.push_back(andChain(std::move(conjuncts)));
  }
  return orChain(std::move(disjuncts));
}

// Patch 129: the two rewrites over a node whose inputs simplifyForCudf() has
// rebuilt; each fires on its own function only.
core::TypedExprPtr rewriteSetMembership(const core::TypedExprPtr& expr) {
  return rewriteRowConstructorIn(rewriteArraysOverlapOfConstructor(expr));
}

// Patch 129: why 'expr', an arrays_overlap over a constructor and a constant
// array, or an in / eq over a row_constructor and constant rows, keeps
// today's placement; nullopt when the rewrite applies, or when 'expr' is no
// such shape (then the generic "no cuDF evaluator" text stands). Read by the
// rewrites and by canBeEvaluatedByCudf() / cudfEvaluationCpuReason(), so the
// logged line, the connector's category and the rewrite's decision agree.
std::optional<std::string> setMembershipDeclineReason(
    const core::TypedExprPtr& expr) {
  if (const auto operands = arraysOverlapOperands(expr)) {
    return arraysOverlapDeclineReason(*operands, nullptr);
  }
  if (const auto operands = rowMembershipOperands(expr)) {
    return rowConstructorInDeclineReason(*operands, nullptr);
  }
  return std::nullopt;
}

// Patch 98-arrays: the keys of map(ARRAY[k1, ...], array_constructor(v1,
// ...)) when they are constant, distinct and non-null (as a Presto map
// requires; a CPU error otherwise) and the values as many as the keys.
// Nullopt otherwise. A constant values array folds the map on the CPU before
// this.
std::optional<std::vector<Variant>> constantKeysOfMapConstructor(
    const core::TypedExprPtr& expr) {
  if (callBaseName(expr) != "map" || expr->inputs().size() != 2 ||
      !expr->type()->isMap() ||
      // VARCHAR and plain integer keys only: their Variants compare as the
      // CPU's map does, where a VARBINARY read from a vector is a VARCHAR
      // Variant unlike one a constant holds.
      !prestosql::isMapLookupKeyType(expr->type()->asMap().keyType())) {
    return std::nullopt;
  }
  auto keys = constantArrayElements(expr->inputs()[0]);
  const auto& values = expr->inputs()[1];
  if (!keys.has_value() || callBaseName(values) != "array_constructor" ||
      values->inputs().size() != keys->size()) {
    return std::nullopt;
  }
  for (size_t i = 0; i < keys->size(); ++i) {
    if ((*keys)[i].isNull()) {
      return std::nullopt;
    }
    for (size_t j = 0; j < i; ++j) {
      if ((*keys)[i].kind() == (*keys)[j].kind() && (*keys)[i] == (*keys)[j]) {
        return std::nullopt;
      }
    }
  }
  return keys;
}

// Patch 98-arrays: element_at(map(ARRAY[k1, ...], ARRAY[v1, ...]), k) with
// constant keys and a constant k (Presto inlines a CTE's MAP(...) column into
// the element_at(tags, 'program') that reads it; 8 sampled telemetry queries)
// is the v_i of the k_i equal to k, or NULL for a k the map lacks or a NULL
// k. cardinality(map(ARRAY[k1, ...], ARRAY[v1, ...])) is the number of keys.
// cuDF holds no MAP column, so the map itself never runs on the GPU. The
// value expressions the lookup drops are not evaluated: one that would raise
// on the CPU (a failing cast, a division by zero) raises nothing here.
core::TypedExprPtr rewriteMapConstructorLookup(const core::TypedExprPtr& expr) {
  const auto name = callBaseName(expr);
  if (name == "cardinality" && expr->inputs().size() == 1 &&
      expr->type()->isBigint()) {
    const auto keys = constantKeysOfMapConstructor(expr->inputs()[0]);
    if (!keys.has_value()) {
      return expr;
    }
    return std::make_shared<core::ConstantTypedExpr>(
        BIGINT(), Variant(static_cast<int64_t>(keys->size())));
  }
  // Patch 131: Presto's m['k'] is subscript(m, 'k'); over a constant-key map
  // constructor it is the same lookup as element_at (SubscriptUtil.cpp: a
  // missing key is NULL on the Velox CPU too), so the fold is exact for it.
  // cudf.map_subscript_rewrite_enabled keeps the old refusal.
  const bool subscriptForm = name == "subscript" &&
      expr->inputs().size() == 2 && expr->inputs()[0]->type()->isMap() &&
      CudfConfig::getInstance().mapSubscriptRewriteEnabled;
  if ((name != "element_at" && !subscriptForm) ||
      expr->inputs().size() != 2) { // Patch 131: was name != "element_at"
    return expr;
  }
  const auto& map = expr->inputs()[0];
  const auto& key = expr->inputs()[1];
  if (!key->isConstantKind()) {
    return expr;
  }
  const auto keys = constantKeysOfMapConstructor(map);
  if (!keys.has_value()) {
    return expr;
  }
  const auto& mapType = map->type()->asMap();
  if (!key->type()->equivalent(*mapType.keyType()) ||
      !expr->type()->equivalent(*mapType.valueType())) {
    return expr;
  }
  const auto& values = map->inputs()[1]->inputs();
  const auto keyValue = constantScalarVariant(key);
  if (keyValue.has_value()) {
    for (size_t i = 0; i < keys->size(); ++i) {
      if ((*keys)[i].kind() == keyValue->kind() && (*keys)[i] == *keyValue) {
        return values[i]->type()->equivalent(*expr->type()) ? values[i] : expr;
      }
    }
  }
  return std::make_shared<core::ConstantTypedExpr>(
      expr->type(), Variant::null(expr->type()->kind()));
}

// Patch 98-arrays: coalesce(x, ARRAY[]) over an array column (the
// telemetry's COALESCE(tags, CAST(ARRAY[] AS ARRAY(VARCHAR))), 25 sampled
// queries) is array_or_empty(x) (prestosql/ArrayFunctions.h): the generic
// CoalesceFunction has no cuDF scalar for an array. Only the two-argument form
// with an empty constant of x's type.
core::TypedExprPtr rewriteCoalesceOfEmptyArray(const core::TypedExprPtr& expr) {
  if (callBaseName(expr) != "coalesce" || expr->inputs().size() != 2) {
    return expr;
  }
  const auto& first = expr->inputs()[0];
  const auto& second = expr->inputs()[1];
  if (first->isConstantKind() || !first->type()->isArray() ||
      !first->type()->equivalent(*expr->type()) ||
      !second->type()->equivalent(*first->type()) ||
      !isEmptyConstantArray(second)) {
    return expr;
  }
  return std::make_shared<core::CallTypedExpr>(
      expr->type(),
      std::vector<core::TypedExprPtr>{first},
      CudfConfig::getInstance().functionNamePrefix + "array_or_empty");
}

// Patch 98-arrays: array_except(x, ARRAY[]) (15 sampled telemetry queries) is
// array_distinct(x): the distinct elements of x in order of first occurrence,
// a NULL x staying NULL.
core::TypedExprPtr rewriteArrayExceptOfEmptyArray(
    const core::TypedExprPtr& expr) {
  if (callBaseName(expr) != "array_except" || expr->inputs().size() != 2) {
    return expr;
  }
  const auto& left = expr->inputs()[0];
  const auto& right = expr->inputs()[1];
  if (left->isConstantKind() || !left->type()->isArray() ||
      !left->type()->equivalent(*expr->type()) ||
      !right->type()->equivalent(*left->type()) ||
      !isEmptyConstantArray(right)) {
    return expr;
  }
  return std::make_shared<core::CallTypedExpr>(
      expr->type(),
      std::vector<core::TypedExprPtr>{left},
      CudfConfig::getInstance().functionNamePrefix + "array_distinct");
}

// Patch 123: a simple CASE whose WHEN values and THEN results are all
// constants, CASE s WHEN c1 THEN r1 ... WHEN cK THEN rK [ELSE e] END, is a
// lookup of s in a constant table. It arrives as the parser's
// case(s, c1, r1, ..., [e]) or as the planner's
// switch(eq(s, c1), r1, ..., [e]) (Presto's form, the subject repeated as
// equal subtrees), and the rewrites below made K nested switches of it, each
// evaluating s again, masking every input column of the operator and
// selecting with copy_if_else: 4 to 6 cuDF calls per branch, plus one
// evaluation of the subject per level. 709 CASEs in 484 telemetry queries
// have this shape with two or more branches (the enum maps CASE state_int
// WHEN 0 THEN 'INVALID' ... up to 33 branches; the 8,985 one-branch pivots
// CASE WHEN sensor_name = 'x' THEN 1 ELSE 0 END are two calls today and stay
// as they are). It becomes lookup_case(s, c1, r1, ..., cK, rK[, e])
// (prestosql/LookupCaseFunction.h): one probe of a hash table built once,
// one index remap and one gather per batch, the subject evaluated once.
//
// The WHEN values are deduplicated here, the first kept (the CASE takes the
// first match; the hash join is undefined over duplicates), and a NULL one
// dropped (s = NULL never matches). The ELSE: absent or a constant goes into
// the lookup's table (NULL for a miss and for a NULL subject); the subject
// itself (CASE trim(x) WHEN .. ELSE trim(x) END, 95 telemetry CASEs) is
// lookup_case_self, whose misses take the subject column; an input column
// is evaluated over every row (it cannot raise) and taken on a miss; any
// other expression may raise on the rows a WHEN value takes (concat(
// 'UNKNOWN_', cast(s AS VARCHAR)), element_at(ARRAY[..], s)), so it keeps
// its branch masking in switch(in(s, ARRAY[c1, .., cK]), lookup_case(s, ..),
// e): the lookup and the ELSE each under one mask instead of K. Keys are
// VARCHAR, plain integers or BOOLEAN, values any type with a cuDF scalar
// (no decimal, interval or zoned timestamp); anything else, fewer than two
// distinct keys, a subject already folded to a constant, or an unregistered
// lookup_case (a Spark session) keeps the nested switches on the GPU as
// before. cudf.lookup_case_enabled=false keeps them too, for comparisons.
constexpr size_t kMinLookupCaseKeys = 2;
constexpr size_t kMaxLookupCaseKeys = 4096;

// The reason a simple CASE keeps the nested switches, logged under
// debugEnabled only: it is no CPU fallback.
core::TypedExprPtr keepNestedCase(
    const core::TypedExprPtr& expr,
    const std::string& reason) {
  if (CudfConfig::getInstance().debugEnabled) {
    LOG(INFO) << "Patch 123: simple CASE kept on the nested switch path ("
              << reason << "): " << expr->toString();
  }
  return expr;
}

core::TypedExprPtr rewriteConstantCaseLookup(const core::TypedExprPtr& expr) {
  const auto base = callBaseName(expr);
  const bool parserForm = base == "case";
  if ((!parserForm && base != "switch") ||
      !CudfConfig::getInstance().lookupCaseEnabled) {
    return expr;
  }
  const auto& inputs = expr->inputs();
  // The parser form holds the subject and then (WHEN value, THEN result)
  // pairs, the planner form (eq(subject, value), result) pairs; in both an
  // ELSE may follow the pairs. Two pairs at least.
  size_t i = parserForm ? 1 : 0;
  if (inputs.size() < i + 4) {
    return expr;
  }
  core::TypedExprPtr subject = parserForm ? inputs[0] : nullptr;
  std::vector<std::pair<core::TypedExprPtr, core::TypedExprPtr>> branches;
  branches.reserve(inputs.size() / 2);
  for (; i + 1 < inputs.size(); i += 2) {
    if (parserForm) {
      branches.emplace_back(inputs[i], inputs[i + 1]);
      continue;
    }
    const auto& condition = inputs[i];
    if (callBaseName(condition) != "eq" || condition->inputs().size() != 2 ||
        !condition->type()->isBoolean()) {
      return expr;
    }
    const auto& left = condition->inputs()[0];
    const auto& right = condition->inputs()[1];
    if (left->isConstantKind() == right->isConstantKind()) {
      return expr;
    }
    const auto& conditionSubject = left->isConstantKind() ? right : left;
    if (subject == nullptr) {
      subject = conditionSubject;
    } else if (!(*subject == *conditionSubject)) {
      return expr;
    }
    branches.emplace_back(
        left->isConstantKind() ? left : right, inputs[i + 1]);
  }
  const core::TypedExprPtr elseExpr =
      i < inputs.size() ? inputs[i] : nullptr;

  // A constant subject folds with the whole CASE before this, and one that
  // references no input column folds in the next round (the dereference of
  // a constant field of a CAST(ROW(..)), the Patch 75 shape, is exposed by
  // this pass, so a function over it is still a call here): the nested
  // switches fold with it, where a lookup_case over it would be left with a
  // constant subject that no evaluator takes and no CPU function folds.
  if (subject->isConstantKind() || referencedInputFields(subject).empty()) {
    return expr;
  }
  const auto& subjectType = subject->type();
  const auto& resultType = expr->type();
  if (!prestosql::isLookupCaseKeyType(subjectType)) {
    return keepNestedCase(
        expr,
        fmt::format(
            "key type {} is not VARCHAR, a plain integer or BOOLEAN",
            subjectType->toString()));
  }
  if (!prestosql::isLookupCaseValueType(resultType)) {
    return keepNestedCase(
        expr,
        fmt::format(
            "result type {} has no lookup value", resultType->toString()));
  }
  std::vector<Variant> keys;
  std::vector<core::TypedExprPtr> lookupInputs;
  lookupInputs.reserve(inputs.size() + 1);
  lookupInputs.push_back(subject);
  for (const auto& [when, then] : branches) {
    if (!when->isConstantKind() || !then->isConstantKind()) {
      return expr;
    }
    // A NULL WHEN value never matches: the branch goes, whatever its type
    // (the parser leaves a bare NULL as UNKNOWN).
    if (when->asUnchecked<core::ConstantTypedExpr>()->isNull()) {
      continue;
    }
    if (!when->type()->equivalent(*subjectType) ||
        !then->type()->equivalent(*resultType)) {
      return expr;
    }
    const auto key = constantScalarVariant(when);
    if (!key.has_value()) {
      return expr;
    }
    // A value an earlier WHEN has never matches here: the first wins.
    bool seen = false;
    for (const auto& earlier : keys) {
      if (earlier.kind() == key->kind() && earlier == *key) {
        seen = true;
        break;
      }
    }
    if (seen) {
      continue;
    }
    keys.push_back(*key);
    lookupInputs.push_back(when);
    lookupInputs.push_back(then);
  }
  if (keys.size() < kMinLookupCaseKeys) {
    return keepNestedCase(expr, "fewer than 2 distinct non-NULL WHEN values");
  }
  if (keys.size() > kMaxLookupCaseKeys) {
    return keepNestedCase(expr, fmt::format("{} WHEN values", keys.size()));
  }
  const auto& prefix = CudfConfig::getInstance().functionNamePrefix;
  const auto& registry = cudfFunctionRegistry();
  if (registry.count(prefix + "lookup_case") == 0 ||
      registry.count(prefix + "lookup_case_self") == 0) {
    return keepNestedCase(expr, "lookup_case is not registered");
  }
  const auto lookup = [&](std::vector<core::TypedExprPtr> arguments,
                          const char* name) -> core::TypedExprPtr {
    return std::make_shared<core::CallTypedExpr>(
        resultType, std::move(arguments), prefix + name);
  };
  if (elseExpr == nullptr) {
    return lookup(std::move(lookupInputs), "lookup_case");
  }
  if (elseExpr->isConstantKind()) {
    if (!elseExpr->type()->equivalent(*resultType)) {
      return expr;
    }
    lookupInputs.push_back(elseExpr);
    return lookup(std::move(lookupInputs), "lookup_case");
  }
  // The subject itself, checked before the field reference: a bare column
  // repeated as the ELSE is this form, with one subexpression.
  if (*elseExpr == *subject && subjectType->equivalent(*resultType)) {
    return lookup(std::move(lookupInputs), "lookup_case_self");
  }
  if (isInputFieldReference(elseExpr)) {
    if (!elseExpr->type()->equivalent(*resultType)) {
      return expr;
    }
    lookupInputs.push_back(elseExpr);
    return lookup(std::move(lookupInputs), "lookup_case");
  }
  // The guard form. The AST's IN compares strings and plain integers (no
  // BOOLEAN) with a list of at most kMaxContainsInListSize values.
  if (!isAstEqualityType(subjectType)) {
    return keepNestedCase(expr, "ELSE expression with a BOOLEAN subject");
  }
  if (keys.size() > kMaxContainsInListSize) {
    return keepNestedCase(
        expr,
        fmt::format("ELSE expression with {} WHEN values", keys.size()));
  }
  core::TypedExprPtr keyList = std::make_shared<core::ConstantTypedExpr>(
      ARRAY(subjectType), Variant::array(std::move(keys)));
  core::TypedExprPtr membership = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(),
      std::vector<core::TypedExprPtr>{subject, std::move(keyList)},
      "in");
  return std::make_shared<core::CallTypedExpr>(
      resultType,
      std::vector<core::TypedExprPtr>{
          std::move(membership),
          lookup(std::move(lookupInputs), "lookup_case"),
          elseExpr},
      "switch");
}

// Patch 98-arrays: the rewrites of the array and map shapes above, applied
// to a node whose inputs simplifyForCudf() has already rebuilt.
core::TypedExprPtr rewriteArrayFunctions(const core::TypedExprPtr& expr) {
  return rewriteArrayExceptOfEmptyArray(rewriteCoalesceOfEmptyArray(
      rewriteMapConstructorLookup(rewriteContainsOfConstantArray(
          rewriteContainsOfConstructor(expr)))));
}

// ---------------------------------------------------------------------------
// Patch 109b: Presto's try(e) on the GPU.
//
// On the CPU try(e) evaluates e with the errors held per row and nulls the
// rows that raised (TryExpr::nullOutErrors). A cuDF kernel raises no
// row-level error: a GPU function gives every row a value or NULL, or fails
// the whole batch. So try(e) is exactly e on the GPU once every node of e is
// row-total, that is its CPU evaluation raises on no row: the try then has
// nothing to catch on either side. isRowTotalCall() and castCannotFail() name
// those nodes; whatever they leave out keeps the try, which
// canBeEvaluatedByCudf() then rejects naming the node: integer and decimal
// arithmetic (Presto raises on overflow and division by zero, the GPU's
// kernels wrap or fail the batch), subscript and the array element_at (an
// index of 0 or out of bounds raises on the GPU too), date_parse, sequence,
// the regexp functions, greatest and least (NaN), ...
// Patch 128: from_base left this list for a lenient twin, and the integer
// arithmetic an interval analysis bounds is row-total; see below.
//
// The CAST from VARCHAR is the one node that raises per row and has a GPU form
// that gives NULL on exactly that row: TRY_CAST (CastFunction::
// castFromVarchar()). Under a try the two agree not only for try(cast(x AS T))
// = try_cast(x AS T) but down any chain of nodes through which a row's error
// and a NULL reach the try alike: a default-null function
// (Expr::evalArgsDefaultNulls deselects the raising row and nulls its result,
// as it does for a NULL argument), and/or (ConjunctExpr leaves the raising row
// undecided unless another argument decides it, as it leaves a NULL), not,
// between, the comparisons and a cast. liftCastsUnderTry() turns such casts
// into TRY_CASTs. A cast under coalesce, if, switch, is_null, in or a lambda
// is left alone (coalesce would take its default where the CPU gives NULL) and
// keeps the try on the CPU. A TRY_CAST whose source is not VARCHAR is the
// plain cudf::cast it is today, with or without a try above it.
//
// Patch 121: date_parse and from_iso8601_timestamp raise per row on the CPU
// too, and each has a GPU-only twin that gives NULL on exactly that row,
// try_date_parse and try_from_iso8601_timestamp (prestosql/
// DateTimeFormatFunctions.h, prestosql/Iso8601Functions.h; registered in the
// cuDF function registry alone, as array_or_empty is). liftLenientUnderTry()
// renames a call to its twin down the same error-transparent nodes, and the
// twins are row-total; the plain names stay blockers, so that a call under a
// null-handling node keeps its try on the CPU (try(coalesce(
// from_iso8601_timestamp(s), z)) is NULL on the CPU for a bad s, not z). A
// twin left with constant inputs after a later folding round is harmless:
// the CPU's optimizer leaves the unregistered name alone and canEvaluate()
// rejects the constant, so the expression falls back to the original plan.
//
// Patch 128: three more kinds of node are row-total, which lets the lift
// reach the from_base deep in the telemetry chains try(cast(date_parse(
// regexp_extract(trim(cast(cast(from_unixtime(cast(1261890688 + 2 *
// from_base(substr(session_id, 1, 7), 16) + 873 AS DOUBLE)) AS DATE) AS
// VARCHAR)), ..), ..) AS DATE)) and erase the try. (A) from_unixtime(DOUBLE):
// fromUnixtime() of DateTimeImpl.h raises on no value (NaN gives the epoch, a
// value past Timestamp::kMaxSeconds or kMinSeconds clamps), and the GPU
// kernel agrees on every value the cuDF unit holds but fails the batch past
// it (Patch 39), where today's try keeps the body on the CPU and the query
// succeeds; so the one-argument form counts as row-total only where the
// kernel cannot flag: any argument in the seconds and milliseconds units, in
// the microsecond and nanosecond units a cast of an integer expression whose
// interval lies within the unit (FromUnixtimeFunction::maxSecondsForUnit()).
// A bare DOUBLE column keeps its try there, so no working query turns into a
// failed batch, and the plain from_unixtime outside a try keeps the Patch 39
// batch error, as before (the fix for a workload past 2262 is a wider unit,
// not a clamp: the CPU returns a value there). The zoned forms pack() the
// millisecond, which raises past 2^51 - 1 ms on the CPU where the GPU wraps,
// so they count only over a cast of an integer expression bounded within
// that range. (B) The integer plus, minus, multiply, divide, mod, negate and
// abs are the checked forms on the CPU (CheckedArithmetic.h: overflow at the
// result width, a zero divisor, the minimum divided or reduced by -1) and
// unchecked cudf operations on the GPU; integerInterval() bounds every
// operand in int128_t (constants, type ranges, widening casts, from_base over
// substr(x, a, N) within [-(r^N - 1), r^N - 1], the calendar fields, mod and
// divide results, ...), and integerArithmeticCannotRaise() admits a node only
// when no row can meet a raise condition, so both sides compute the same
// value on every row. cudf.integer_range_analysis_enabled=false restores the
// blanket refusal, the A/B arm; the intervals themselves stay available to
// the from_unixtime rules. (C) from_base gets the GPU-only lenient twin
// try_from_base (prestosql/FromBaseFunction.h), NULL on exactly the rows the
// CPU raises on (a string that is no number of the radix, a value past
// BIGINT), renamed by liftLenientUnderTry() as the Patch 121 twins are; the
// plain name stays a blocker.
//
// cudf.try_enabled=false keeps every try() on the CPU, as before this patch.
// ---------------------------------------------------------------------------

// Patch 109b: a call of the try special form (Presto's $internal$try arrives
// as the unprefixed call "try" over the body, PrestoToVeloxExpr.cpp).
bool isTryCall(const core::TypedExprPtr& expr) {
  return expr->isCallKind() && expr->inputs().size() == 1 &&
      callBaseName(expr) == "try";
}

// Patch 109b: true if the CPU's CAST from 'from' to 'to' raises on no value:
// any value prints as VARCHAR, the integers widen (BOOLEAN counts as the
// narrowest), and the integers and REAL convert to DOUBLE (REAL takes the
// integers). A logical type (DATE, DECIMAL, INTERVAL, JSON, ...) has its own
// rules and counts only as a source of the cast to VARCHAR, plus DATE to
// TIMESTAMP. Not here: DOUBLE to REAL and to the integers (range, NaN),
// BIGINT to INTEGER (range), anything from VARCHAR. A TIMESTAMP prints for
// every value within the wide-range calendar (Timestamp::tsToStringView,
// epochToCalendarUtc); outside it, millions of years from the epoch, the CPU
// raises on the row where the GPU fails the batch (Patch 59), as it does
// without a try.
//
// Patch 121: the plain TIMESTAMP to DATE (util::toDate(), a floor division;
// the TIMESTAMP UTC type checks a day range per row, CastExpr.cpp, and is not
// plain), and TIMESTAMP WITH TIME ZONE to DATE and to TIMESTAMP (the value
// unpacked and rendered in its own zone, TimestampWithTimeZoneRegistration.cpp;
// the zone conversion's range check lies far beyond the packed range).
bool castCannotFail(const TypePtr& from, const TypePtr& to) {
  if (to->isVarchar() && isPlainType(to)) {
    switch (from->kind()) {
      case TypeKind::BOOLEAN:
      case TypeKind::TINYINT:
      case TypeKind::SMALLINT:
      case TypeKind::INTEGER:
      case TypeKind::BIGINT:
      case TypeKind::HUGEINT:
      case TypeKind::REAL:
      case TypeKind::DOUBLE:
      case TypeKind::VARCHAR:
      case TypeKind::TIMESTAMP:
        return true;
      default:
        return false;
    }
  }
  if (from->isDate() && to->isTimestamp() && isPlainType(to)) {
    return true;
  }
  if (from->isTimestamp() && isPlainType(from) && to->isDate()) {
    return true;
  }
  if (isTimestampWithTimeZoneType(from) &&
      (to->isDate() || (to->isTimestamp() && isPlainType(to)))) {
    return true;
  }
  if (!isPlainType(from) || !isPlainType(to)) {
    return false;
  }
  auto integerRank = [](const TypePtr& type) {
    switch (type->kind()) {
      case TypeKind::BOOLEAN:
        return 0;
      case TypeKind::TINYINT:
        return 1;
      case TypeKind::SMALLINT:
        return 2;
      case TypeKind::INTEGER:
        return 3;
      case TypeKind::BIGINT:
        return 4;
      default:
        return -1;
    }
  };
  const int fromRank = integerRank(from);
  const int toRank = integerRank(to);
  if (fromRank >= 0 && toRank > fromRank) {
    return true;
  }
  if (to->isDouble()) {
    return fromRank >= 0 || from->isReal() || from->isDouble();
  }
  if (to->isReal()) {
    return fromRank >= 0 || from->isReal();
  }
  return false;
}

// Patch 109b: the value of a non-null TINYINT, SMALLINT, INTEGER or BIGINT
// constant, or nullopt (constantVarcharValue() of AstUtils.h for the
// integers).
std::optional<int64_t> constantIntegralValue(const core::TypedExprPtr& expr) {
  if (expr == nullptr || !expr->isConstantKind()) {
    return std::nullopt;
  }
  const auto kind = expr->type()->kind();
  if (kind != TypeKind::TINYINT && kind != TypeKind::SMALLINT &&
      kind != TypeKind::INTEGER && kind != TypeKind::BIGINT) {
    return std::nullopt;
  }
  const auto* constExpr = expr->asUnchecked<core::ConstantTypedExpr>();
  if (constExpr->hasValueVector()) {
    const auto& vector = constExpr->valueVector();
    if (vector->isNullAt(0)) {
      return std::nullopt;
    }
    switch (kind) {
      case TypeKind::TINYINT:
        return vector->as<SimpleVector<int8_t>>()->valueAt(0);
      case TypeKind::SMALLINT:
        return vector->as<SimpleVector<int16_t>>()->valueAt(0);
      case TypeKind::INTEGER:
        return vector->as<SimpleVector<int32_t>>()->valueAt(0);
      default:
        return vector->as<SimpleVector<int64_t>>()->valueAt(0);
    }
  }
  const auto& value = constExpr->value();
  if (value.isNull()) {
    return std::nullopt;
  }
  switch (kind) {
    case TypeKind::TINYINT:
      return value.value<TypeKind::TINYINT>();
    case TypeKind::SMALLINT:
      return value.value<TypeKind::SMALLINT>();
    case TypeKind::INTEGER:
      return value.value<TypeKind::INTEGER>();
    default:
      return value.value<TypeKind::BIGINT>();
  }
}

// Patch 128: the closed range of the int64 values 'expr', of a plain integer
// type, takes on a row where it does not raise; the type's own range when
// nothing narrower is known. Combined in int128_t (__int128) and kept only
// when it fits. nullopt only for a node that is not of a plain integer type.
struct IntegerInterval {
  int64_t lo;
  int64_t hi;
};
std::optional<IntegerInterval> integerInterval(const core::TypedExprPtr& expr);

// Patch 128: the whole seconds pack() accepts, (2^51 - 1) ms / 1000
// (TimestampWithTimeZoneType.h): the bound of the zoned from_unixtime forms,
// which raise "TimestampWithTimeZone overflow" past it on the CPU where the
// GPU wraps.
constexpr int64_t kMaxPackedSeconds = 2'251'799'813'685;

// Patch 128: the range of a plain TINYINT, SMALLINT, INTEGER or BIGINT type,
// the top of the lattice; nullopt for any other type (DATE, DECIMAL and
// INTERVAL share kinds with the integers and are not plain, isPlainType()).
std::optional<IntegerInterval> integerTypeRange(const TypePtr& type) {
  if (!isPlainType(type)) {
    return std::nullopt;
  }
  switch (type->kind()) {
    case TypeKind::TINYINT:
      return IntegerInterval{
          std::numeric_limits<int8_t>::min(),
          std::numeric_limits<int8_t>::max()};
    case TypeKind::SMALLINT:
      return IntegerInterval{
          std::numeric_limits<int16_t>::min(),
          std::numeric_limits<int16_t>::max()};
    case TypeKind::INTEGER:
      return IntegerInterval{
          std::numeric_limits<int32_t>::min(),
          std::numeric_limits<int32_t>::max()};
    case TypeKind::BIGINT:
      return IntegerInterval{
          std::numeric_limits<int64_t>::min(),
          std::numeric_limits<int64_t>::max()};
    default:
      return std::nullopt;
  }
}

// Patch 128: [lo, hi] clamped to 'range'.
IntegerInterval clampInterval(
    int128_t lo,
    int128_t hi,
    const IntegerInterval& range) {
  return IntegerInterval{
      static_cast<int64_t>(
          std::clamp<int128_t>(lo, int128_t{range.lo}, int128_t{range.hi})),
      static_cast<int64_t>(
          std::clamp<int128_t>(hi, int128_t{range.lo}, int128_t{range.hi}))};
}

// Patch 128: true if [lo, hi] lies within 'range'.
bool withinRange(int128_t lo, int128_t hi, const IntegerInterval& range) {
  return lo >= range.lo && hi <= range.hi;
}

// Patch 128: true if 'interval' holds 'value'.
bool intervalHolds(const IntegerInterval& interval, int64_t value) {
  return interval.lo <= value && value <= interval.hi;
}

// Patch 128: the interval of from_base(s, r) and of its twin try_from_base
// (both names: the lift sees the plain name top-down and tryBlocker() the
// twin): [-(r^N - 1), r^N - 1] when 's' is substr(x, a, N) or
// substring(x, a, N) with a constant N >= 1 and r^N - 1 fits int64, the
// BIGINT range for any other first input, length or radix. The CPU's substr
// clamps the length to the characters left (StringFunctions.h) and the GPU
// slices [start - 1, start - 1 + N) or clamps the same way
// (PrestoFunctions.cpp), so the string holds at most N characters; a valid
// parse spends one byte per digit after at most two sign bytes, and a
// multi-byte character is never a digit, so a row that does not raise holds
// at most N digits. r^N is accumulated in int128_t with an early stop past
// 2^63 - 1.
IntegerInterval fromBaseInterval(
    const core::TypedExprPtr& expr,
    const IntegerInterval& range) {
  const auto radix = prestosql::FromBaseFunction::radixOf(expr);
  if (!radix.has_value() || !expr->inputs()[0]->isCallKind()) {
    return range;
  }
  const auto& source = expr->inputs()[0];
  const auto sourceName = callBaseName(source);
  if ((sourceName != "substr" && sourceName != "substring") ||
      source->inputs().size() != 3) {
    return range;
  }
  const auto length = constantIntegralValue(source->inputs()[2]);
  if (!length.has_value() || *length < 1) {
    return range;
  }
  int128_t power = 1;
  for (int64_t i = 0; i < *length; ++i) {
    power *= *radix;
    if (power > std::numeric_limits<int64_t>::max()) {
      return range;
    }
  }
  const auto bound = static_cast<int64_t>(power - 1);
  return IntegerInterval{-bound, bound};
}

// Patch 128: the interval and the totality of an integer arithmetic node
// (plus, minus, multiply, divide, mod and its symmetry name modulus, negate,
// abs; plain integer operands and result), computed together so that
// integerInterval() and integerArithmeticCannotRaise() cannot disagree.
// 'total' is the operator's own raise condition of CheckedArithmetic.h over
// the operand intervals X and Y and the result type's range [min, max]: the
// sum, difference or product fits [min, max]; divide and mod have no 0 in Y
// and not (min in X and -1 in Y), since min / -1 overflows and min % -1 is
// undefined on the device at every width where the CPU's checkedModulus
// returns 0 for -1 without computing; negate and abs have no min in X.
// 'interval' is the result's bound clamped to [min, max]: the sum,
// difference, product or negation itself; [min(lo, -hi), max(hi, -lo)] of X
// for divide (|x / y| <= |x| for |y| >= 1, the clamp absorbs -INT64_MIN);
// [-(max |y| - 1), max |y| - 1] for mod, [0, max |y| - 1] when X is
// non-negative; [0, max(|lo|, |hi|)] for abs. The clamped bound stays sound
// for the rows where the node does not raise whether or not it is total.
// nullopt for any other node (round included, refused as before).
struct IntegerArithmeticAnalysis {
  bool total;
  IntegerInterval interval;
};

std::optional<IntegerArithmeticAnalysis> analyzeIntegerArithmetic(
    const core::TypedExprPtr& expr) {
  if (!expr->isCallKind()) {
    return std::nullopt;
  }
  const auto range = integerTypeRange(expr->type());
  if (!range.has_value()) {
    return std::nullopt;
  }
  const auto name = callBaseName(expr);
  const auto& inputs = expr->inputs();
  const bool unary = name == "negate" || name == "abs";
  const bool binary = name == "plus" || name == "minus" ||
      name == "multiply" || name == "divide" || name == "mod" ||
      name == "modulus";
  if (!((unary && inputs.size() == 1) || (binary && inputs.size() == 2))) {
    return std::nullopt;
  }
  const auto x = integerInterval(inputs[0]);
  if (!x.has_value()) {
    return std::nullopt;
  }
  const int128_t xlo = x->lo;
  const int128_t xhi = x->hi;
  const bool minInX = intervalHolds(*x, range->lo);
  if (name == "negate") {
    return IntegerArithmeticAnalysis{
        !minInX, clampInterval(-xhi, -xlo, *range)};
  }
  if (name == "abs") {
    // max(|lo|, |hi|) is max(-lo, hi) for any interval with lo <= hi.
    return IntegerArithmeticAnalysis{
        !minInX, clampInterval(0, std::max<int128_t>(-xlo, xhi), *range)};
  }
  const auto y = integerInterval(inputs[1]);
  if (!y.has_value()) {
    return std::nullopt;
  }
  const int128_t ylo = y->lo;
  const int128_t yhi = y->hi;
  if (name == "plus") {
    const int128_t lo = xlo + ylo;
    const int128_t hi = xhi + yhi;
    return IntegerArithmeticAnalysis{
        withinRange(lo, hi, *range), clampInterval(lo, hi, *range)};
  }
  if (name == "minus") {
    const int128_t lo = xlo - yhi;
    const int128_t hi = xhi - ylo;
    return IntegerArithmeticAnalysis{
        withinRange(lo, hi, *range), clampInterval(lo, hi, *range)};
  }
  if (name == "multiply") {
    const auto corners = {xlo * ylo, xlo * yhi, xhi * ylo, xhi * yhi};
    const int128_t lo = std::min(corners);
    const int128_t hi = std::max(corners);
    return IntegerArithmeticAnalysis{
        withinRange(lo, hi, *range), clampInterval(lo, hi, *range)};
  }
  // divide, mod and modulus.
  const bool total =
      !intervalHolds(*y, 0) && !(minInX && intervalHolds(*y, -1));
  if (name == "divide") {
    const int128_t lo = std::min<int128_t>(xlo, -xhi);
    const int128_t hi = std::max<int128_t>(xhi, -xlo);
    return IntegerArithmeticAnalysis{total, clampInterval(lo, hi, *range)};
  }
  const int128_t bound =
      std::max<int128_t>(std::max<int128_t>(-ylo, yhi) - 1, 0);
  return IntegerArithmeticAnalysis{
      total, clampInterval(xlo >= 0 ? 0 : -bound, bound, *range)};
}

// Patch 128: the lattice (see the declaration above). A non-null constant is
// [c, c] (constantIntegralValue(); a null constant is nullopt, Presto folds
// NULL arithmetic before Velox sees it). A cast from a BOOLEAN or integer
// source that castCannotFail() accepts keeps the source's interval (BOOLEAN
// is [0, 1]); any other cast takes the target type's range, and whether it
// may fail is tryBlocker()'s separate question. from_base and try_from_base
// over substr(x, a, N) are bounded by the radix and N (fromBaseInterval()).
// length lies in [0, 2^32 - 1] and cardinality over an ARRAY or a MAP in
// [0, 2^31 - 1] (Patch 128 (review): the sketch forms, HyperLogLog,
// SetDigest, KHyperLogLog and SfmSketch, estimate an unbounded BIGINT and
// keep the type's range). The calendar fields over TIMESTAMP, DATE and
// TIMESTAMP WITH TIME ZONE have their own bounds (year, year_of_week and yow
// within 2^40 for any int64 seconds; the INTERVAL forms of the same names
// return a signed part of the interval and keep the type's range); their
// totality is tryBlocker()'s job, the interval only bounds values. The
// arithmetic nodes combine their operands (analyzeIntegerArithmetic()).
// Every other node of a plain integer type, an unbounded column above all,
// is the type's own range.
std::optional<IntegerInterval> integerInterval(const core::TypedExprPtr& expr) {
  const auto range = integerTypeRange(expr->type());
  if (!range.has_value()) {
    return std::nullopt;
  }
  if (expr->isConstantKind()) {
    const auto value = constantIntegralValue(expr);
    if (!value.has_value()) {
      return std::nullopt;
    }
    return IntegerInterval{*value, *value};
  }
  if (expr->isCastKind()) {
    const auto& source = expr->inputs()[0];
    if (castCannotFail(source->type(), expr->type())) {
      if (source->type()->isBoolean()) {
        return IntegerInterval{0, 1};
      }
      if (const auto sourceInterval = integerInterval(source)) {
        return sourceInterval;
      }
    }
    return range;
  }
  if (!expr->isCallKind()) {
    return range;
  }
  const auto name = callBaseName(expr);
  if (name == "from_base" || name == "try_from_base") {
    return fromBaseInterval(expr, *range);
  }
  if (name == "length") {
    return clampInterval(0, (int128_t{1} << 32) - 1, *range);
  }
  if (name == "cardinality") {
    // Patch 128 (review): the bound holds for the collection forms only, an
    // ARRAY or a MAP, whose size is an int32; the CPU also registers
    // cardinality over HyperLogLog, SetDigest, KHyperLogLog and SfmSketch,
    // whose estimate is an unbounded BIGINT and keeps the type's range.
    const auto& inputs = expr->inputs();
    if (inputs.size() == 1 &&
        (inputs[0]->type()->isArray() || inputs[0]->type()->isMap())) {
      return clampInterval(0, (int128_t{1} << 31) - 1, *range);
    }
    return range;
  }
  static const std::unordered_map<std::string, IntegerInterval>
      kCalendarFields = {
          {"year", {-(int64_t{1} << 40), int64_t{1} << 40}},
          {"year_of_week", {-(int64_t{1} << 40), int64_t{1} << 40}},
          {"yow", {-(int64_t{1} << 40), int64_t{1} << 40}},
          {"quarter", {1, 4}},
          {"month", {1, 12}},
          {"week", {1, 53}},
          {"week_of_year", {1, 53}},
          {"day", {1, 31}},
          {"day_of_week", {1, 7}},
          {"dow", {1, 7}},
          {"day_of_year", {1, 366}},
          {"doy", {1, 366}},
          {"hour", {0, 23}},
          {"minute", {0, 59}},
          {"second", {0, 59}},
          {"millisecond", {0, 999}}};
  const auto field = kCalendarFields.find(name);
  if (field != kCalendarFields.end()) {
    const auto& inputs = expr->inputs();
    if (inputs.size() == 1 &&
        (inputs[0]->type()->isTimestamp() || inputs[0]->type()->isDate() ||
         isTimestampWithTimeZoneType(inputs[0]->type()))) {
      return clampInterval(field->second.lo, field->second.hi, *range);
    }
    return range;
  }
  if (const auto analysis = analyzeIntegerArithmetic(expr)) {
    return analysis->interval;
  }
  return range;
}

// Patch 128: true if the checked integer form of 'expr' (plus, minus,
// multiply, divide, mod, negate, abs; CheckedArithmetic.h) raises on no row,
// proven from the operands' intervals: the result fits the result type, no
// divisor interval holds 0, and no minimum is divided by or reduced by -1.
bool integerArithmeticCannotRaise(const core::TypedExprPtr& expr) {
  const auto analysis = analyzeIntegerArithmetic(expr);
  return analysis.has_value() && analysis->total;
}

// Patch 128: true if 'expr' is a cast to DOUBLE of an expression of a plain
// integer type whose interval lies within [-maxSeconds, maxSeconds]: the cuDF
// unit's bound for the one-argument from_unixtime
// (FromUnixtimeFunction::maxSecondsForUnit()), kMaxPackedSeconds for the
// zoned forms. The cast of an integer below 2^53 is exact, so the kernel sees
// the integer itself, and no NaN or infinity can arrive.
bool unixtimeArgumentFitsSeconds(
    const core::TypedExprPtr& expr,
    int64_t maxSeconds) {
  if (!expr->isCastKind() || !expr->type()->isDouble() ||
      !isPlainType(expr->type())) {
    return false;
  }
  const auto interval = integerInterval(expr->inputs()[0]);
  return interval.has_value() && interval->lo >= -maxSeconds &&
      interval->hi <= maxSeconds;
}

// Patch 130: Presto's (argument, result) kinds of one of the five hashing
// functions by base name, nullopt for any other name.
std::optional<std::pair<TypeKind, TypeKind>> hashingFunctionKinds(
    const std::string& baseName) {
  if (baseName == "to_utf8") {
    return std::make_pair(TypeKind::VARCHAR, TypeKind::VARBINARY);
  }
  if (baseName == "md5" || baseName == "sha256") {
    return std::make_pair(TypeKind::VARBINARY, TypeKind::VARBINARY);
  }
  if (baseName == "to_hex") {
    return std::make_pair(TypeKind::VARBINARY, TypeKind::VARCHAR);
  }
  if (baseName == "crc32") {
    return std::make_pair(TypeKind::VARBINARY, TypeKind::BIGINT);
  }
  return std::nullopt;
}

// Patch 130: one of the five in Presto's exact shape, whatever the switch says.
bool isHashingFunctionShape(const core::TypedExprPtr& expr) {
  const auto kinds = hashingFunctionKinds(callBaseName(expr));
  return kinds.has_value() &&
      prestosql::hashingFunctionShape(expr, kinds->first, kinds->second);
}

// Patch 130: the registry loop of canBeEvaluatedByCudf() without its log line.
bool someEvaluatorClaims(const core::TypedExprPtr& expr) {
  for (const auto& [name, entry] : getCudfExpressionEvaluatorRegistry()) {
    if (entry.canEvaluate && entry.canEvaluate(expr)) {
      return true;
    }
  }
  return false;
}

// Patch 130: "cudf.hashing_functions_enabled=false" when the switch alone keeps
// 'expr' on the CPU: a hashing shape with the switch off whose argument, below
// any nested hashing shapes, is a leaf or a node some evaluator claims. A
// blocker in that argument keeps today's generic text, which the ON arm names.
std::optional<std::string> hashingFunctionDeclineReason(
    const core::TypedExprPtr& expr) {
  if (CudfConfig::getInstance().hashingFunctionsEnabled ||
      !isHashingFunctionShape(expr)) {
    return std::nullopt;
  }
  auto arg = expr->inputs()[0];
  while (isHashingFunctionShape(arg)) {
    arg = arg->inputs()[0];
  }
  if (!arg->isConstantKind() && !arg->isInputKind() &&
      !someEvaluatorClaims(arg)) {
    return std::nullopt;
  }
  return "cudf.hashing_functions_enabled=false";
}

// Patch 131: try_cast(x AS TIMESTAMP WITH TIME ZONE) is cast(x AS ..) when x
// is the one-argument from_unixtime over a cast to DOUBLE of an integer
// expression whose interval keeps every check of the CPU's cast quiet:
// pack()'s range (2^51 - 1 ms, kMaxPackedSeconds), toGMT()'s year range
// (-32767..32767, TimeZoneMap.cpp validateRangeImpl, a user error that
// TRY_CAST turns into NULL) and the cuDF unit's range. Below the bound the
// two casts agree on every row (the proof table in the design), so the
// plan-time rewrite is exact and the Patch 39/60/69 evaluators take the tree
// unchanged; the session gate (requiresCpuForTimestampWithTimeZoneCast())
// still applies to the rewritten tree. The bound is the nanosecond unit's
// (FromUnixtimeFunction::maxSecondsForUnit(), the year 2262), the smallest of
// the three checks; it serves every unit, and the min with the unit's own
// bound only guards a unit finer than nanoseconds, should one be added.
constexpr int64_t kTryCastRewriteMaxSeconds = 9'223'372'036;

// Patch 131: true if 'expr' is a try_cast to TIMESTAMP WITH TIME ZONE of that
// shape within the bound; switch-blind (patch131DeclineReason()'s probe).
bool boundedTryCastToTimestampWithTimeZone(const core::TypedExprPtr& expr) {
  if (!expr->isCastKind() || expr->inputs().size() != 1 ||
      !isTimestampWithTimeZoneType(expr->type()) ||
      !expr->asUnchecked<core::CastTypedExpr>()->isTryCast()) {
    return false;
  }
  const auto& input = expr->inputs()[0];
  if (callBaseName(input) != "from_unixtime" || input->inputs().size() != 1 ||
      !input->type()->isTimestamp() || !isPlainType(input->type())) {
    return false;
  }
  int64_t bound = kTryCastRewriteMaxSeconds;
  if (const auto unit = prestosql::FromUnixtimeFunction::maxSecondsForUnit(
          CudfConfig::getInstance().timestampUnit)) {
    bound = std::min(bound, *unit);
  }
  return unixtimeArgumentFitsSeconds(input->inputs()[0], bound);
}

// Patch 131: the rewrite, under
// cudf.try_cast_to_timestamp_with_time_zone_rewrite_enabled; applied by
// simplifyForCudf() right after rewriteTry().
core::TypedExprPtr rewriteBoundedTryCastToTimestampWithTimeZone(
    const core::TypedExprPtr& expr) {
  if (!CudfConfig::getInstance()
           .tryCastToTimestampWithTimeZoneRewriteEnabled ||
      !boundedTryCastToTimestampWithTimeZone(expr)) {
    return expr;
  }
  return std::make_shared<core::CastTypedExpr>(
      expr->type(), expr->inputs()[0], /*isTryCast=*/false);
}

// Patch 131: the five texts of the Patch 131 shapes, returned only when the
// switch alone keeps 'expr' on the CPU: the switch is off and the node has
// the admitted shape by a switch-blind check. Otherwise nullopt and the node
// keeps today's text. The decision never changes, only the text
// (ExpressionEvaluator.h). The declined shapes (power, great_circle_distance,
// the row_constructor over a constant ARRAY) get no text here.
std::optional<std::string> patch131DeclineReason(
    const core::TypedExprPtr& expr) {
  const auto& config = CudfConfig::getInstance();
  const auto& inputs = expr->inputs();
  // The cast: a non-constant plain DOUBLE to a plain VARCHAR with the gflag
  // off (isDoubleToVarcharCastEnabled() without its switch).
  if (!config.doubleToVarcharCastEnabled && expr->isCastKind() &&
      inputs.size() == 1 && !inputs[0]->isConstantKind() &&
      !FLAGS_experimental_enable_legacy_cast &&
      inputs[0]->type()->isDouble() && isPlainType(inputs[0]->type()) &&
      expr->type()->isVarchar() && isPlainType(expr->type())) {
    return "cast(DOUBLE AS VARCHAR) stays on the CPU: "
           "cudf.double_to_varchar_cast_enabled=false";
  }
  const auto name = callBaseName(expr);
  // regexp_extract_all: the plan with the switch's line skipped.
  if (!config.regexpExtractAllEnabled && name == "regexp_extract_all" &&
      prestosql::planRegexpExtractAll(expr, /*ignoreSwitch=*/true)
          .has_value()) {
    return "regexp_extract_all stays on the CPU: "
           "cudf.regexp_extract_all_enabled=false";
  }
  // The bounded try_cast to TIMESTAMP WITH TIME ZONE.
  if (!config.tryCastToTimestampWithTimeZoneRewriteEnabled &&
      boundedTryCastToTimestampWithTimeZone(expr)) {
    return "TRY_CAST to TIMESTAMP WITH TIME ZONE stays on the CPU: "
           "cudf.try_cast_to_timestamp_with_time_zone_rewrite_enabled=false";
  }
  // The map subscript: a constant-key map constructor and a constant key.
  if (!config.mapSubscriptRewriteEnabled && name == "subscript" &&
      inputs.size() == 2 && inputs[0]->type()->isMap() &&
      inputs[1]->isConstantKind() &&
      constantKeysOfMapConstructor(inputs[0]).has_value()) {
    return "map subscript stays on the CPU: "
           "cudf.map_subscript_rewrite_enabled=false";
  }
  // The class-escaped hyphen: a constant pattern that only the Patch 131
  // rule of translateJavaRegex() takes.
  if (!config.regexClassEscapedHyphenEnabled && inputs.size() >= 2 &&
      (name == "regexp_like" || name == "regexp_extract" ||
       name == "regexp_replace" || name == "regexp_split" ||
       name == "regexp_extract_all")) {
    if (const auto pattern = constantVarcharValue(inputs[1])) {
      const std::string_view view(pattern->data(), pattern->size());
      if (prestosql::translateJavaRegex(view, /*classHyphen=*/true)
              .has_value() &&
          !prestosql::translateJavaRegex(view, /*classHyphen=*/false)
               .has_value()) {
        return "regexp class hyphen stays on the CPU: "
               "cudf.regex_class_escaped_hyphen_enabled=false";
      }
    }
  }
  return std::nullopt;
}

// Patch 109b: true if this call gives every row a value or NULL on the CPU
// (no VELOX_USER_FAIL on a row), for the arguments it has; 'blocker' names
// the reason otherwise. The special forms, the functions the GPU has whose
// CPU form raises on no input (checked against velox/functions/prestosql),
// and the shape-dependent ones: the comparisons of scalars, floating-point
// arithmetic (IEEE: no overflow or division error, unlike the integer and
// decimal forms), strpos without an instance (the instance must be positive),
// split_part and like with constant arguments (a constant the CPU rejects
// fails the query at compile time, under a try too, and the GPU's
// split_part evaluates a positive index only), json_extract_scalar with a
// constant path (the GPU takes the paths the CPU accepts; a malformed document
// is NULL on both), element_at over a MAP (NULL for a missing key; the array
// form raises on an index of 0), split with two arguments or a positive
// constant limit (the CPU raises per row on a limit of 0 or less, where the
// GPU's constant means no limit), hour/minute/second/millisecond and
// date_trunc over TIMESTAMP, DATE or TIMESTAMP WITH TIME ZONE (the CPU's TIME
// forms check the day range per row; date_trunc with the constant unit the
// GPU takes). The calendar functions over a TIMESTAMP raise only outside the
// wide-range calendar (TimeUtils.h getDateTime -> Timestamp::
// epochToCalendarUtc, millions of years from the epoch), where the GPU
// computes a value; no telemetry value is near it.
//
// Patch 121: the lenient twins try_date_parse and try_from_iso8601_timestamp
// (NULL on the row the CPU's original raises on; they exist only under a try
// that owned the error, see liftLenientUnderTry()); date_format and
// format_datetime in the forms the GPU prints (a constant format of the
// specifiers TimestampFormatFunction translates over a TIMESTAMP: the CPU
// builds the formatter once and raises per row only for a zone token, which
// the translation rejects, or outside the wide-range calendar); the regexp
// functions with a constant pattern (and a constant group or replacement:
// the CPU compiles those once, and regexp_extract's out-of-range group,
// which it raises per row, keeps the GPU form off, StringFunctions.cpp).
// date_parse and from_iso8601_timestamp themselves stay blockers: the lift
// renames the forms the GPU takes, and one left in place sits under a
// null-handling node or has a shape the GPU does not evaluate.
//
// Patch 128: the lenient twin try_from_base (NULL where the CPU's from_base
// raises; from_base itself stays a blocker, as date_parse does); from_unixtime
// where the kernel cannot flag a row (any argument in the seconds and
// milliseconds units, in the microsecond and nanosecond units a cast of an
// integer expression the interval analysis bounds within the unit, and for
// the zoned forms within pack()'s range, kMaxPackedSeconds); the integer
// arithmetic whose operands' intervals exclude every raise condition of the
// CPU's checked form (integerArithmeticCannotRaise(), under
// cudf.integer_range_analysis_enabled).
bool isRowTotalCall(const core::TypedExprPtr& expr, std::string& blocker) {
  static const std::unordered_set<std::string> kTotal = {
      "and",
      "or",
      "not",
      "is_null",
      "isnotnull",
      "coalesce",
      "if",
      "switch",
      // Patch 124: the GPU forms of a CASE: each evaluates its subject or
      // its conditions and branches over every row, none of which may raise
      // (the rewrites admit only total conditions and branches, and a
      // raising ELSE keeps its own switch around lookup_case).
      "first_match_case",
      "lookup_case",
      "lookup_case_self",
      "between",
      "in",
      "row_constructor",
      "array_constructor",
      "try_date_parse",
      "try_from_iso8601_timestamp",
      "try_from_base", // Patch 128
      "length",
      "lower",
      "upper",
      "trim",
      "ltrim",
      "rtrim",
      "concat",
      "replace",
      "substr",
      "substring",
      "starts_with",
      "startswith",
      "ends_with",
      "endswith",
      "contains_trimmed_token",
      "to_hex_big_endian_64",
      // Patch 130: byte-exact on every row, NULL for NULL, no raise.
      "to_utf8",
      "md5",
      "sha256",
      "to_hex",
      "crc32",
      "cardinality",
      "contains",
      "array_distinct",
      "array_sort",
      "array_except",
      "array_intersect",
      "array_join",
      "array_or_empty",
      "floor",
      "ceil",
      "ceiling",
      "year",
      "month",
      "day",
      "quarter",
      "week",
      "week_of_year",
      "day_of_week",
      "dow",
      "day_of_year",
      "doy",
      "year_of_week",
      "yow",
      "to_unixtime",
      "transform",
      "filter",
      "any_match",
      "all_match",
      "none_match"};
  static const std::unordered_set<std::string> kComparisons = {
      "eq", "neq", "lt", "gt", "lte", "gte"};
  static const std::unordered_set<std::string> kArithmetic = {
      "plus",
      "minus",
      "multiply",
      "divide",
      "mod",
      "modulus",
      "negate",
      "abs",
      "round"};
  const auto name = callBaseName(expr);
  const auto& inputs = expr->inputs();
  if (kTotal.count(name) > 0) {
    return true;
  }
  if (kComparisons.count(name) > 0) {
    for (const auto& input : inputs) {
      if (!input->type()->isPrimitiveType()) {
        blocker = fmt::format(
            "{} over {} may raise on a row", name, input->type()->toString());
        return false;
      }
    }
    return true;
  }
  if (kArithmetic.count(name) > 0) {
    const auto& type = expr->type();
    if ((type->isDouble() || type->isReal()) && isPlainType(type)) {
      return true;
    }
    // Patch 128: the checked integer forms raise on overflow, on a zero
    // divisor and on the minimum divided or reduced by -1; when the operands'
    // intervals exclude every such row the CPU raises on none, and the GPU's
    // unchecked kernel computes the same value on every row.
    // Patch 128 (review): negate and abs stay refused over the integer types
    // whatever their interval: the GPU registers them for DOUBLE and DECIMAL
    // only (registerUnaryOp above), so an erased try would leave a body
    // without an evaluator. Their intervals still bound the nodes above.
    if (CudfConfig::getInstance().integerRangeAnalysisEnabled &&
        name != "negate" && name != "abs" &&
        integerArithmeticCannotRaise(expr)) {
      return true;
    }
    blocker = fmt::format(
        "{} over {} may overflow or divide by zero on a row",
        name,
        type->toString());
    return false;
  }
  if (name == "split") {
    // Patch 109b (review): the three-argument CPU split raises on every row
    // for a limit of 0 or less ("Limit must be positive", Split.cpp), where
    // the GPU's SplitFunction takes such a constant as no limit; the
    // two-argument form and a positive constant limit (the GPU's form) are
    // total.
    if (inputs.size() == 2) {
      return true;
    }
    if (inputs.size() == 3) {
      const auto limit = constantIntegralValue(inputs[2]);
      if (limit.has_value() && *limit > 0) {
        return true;
      }
    }
    blocker =
        "split with a limit that is not a positive constant may raise on a row";
    return false;
  }
  static const std::unordered_set<std::string> kTimeFields = {
      "hour", "minute", "second", "millisecond"};
  if (kTimeFields.count(name) > 0 || name == "date_trunc") {
    // Patch 109b (review): the CPU's TIME forms of hour, minute, second and
    // millisecond check the day range per row, and date_trunc over TIME
    // rejects its unit per row (DateTimeCalendarFunctions.h); over TIMESTAMP,
    // DATE and TIMESTAMP WITH TIME ZONE, the forms the GPU has, every row
    // gets a value (date_trunc with the constant unit the GPU takes; a unit
    // the CPU rejects for the type fails the query at compile time, under a
    // try too).
    const size_t valueIndex = name == "date_trunc" ? 1 : 0;
    if (inputs.size() == valueIndex + 1 &&
        (valueIndex == 0 || inputs[0]->isConstantKind())) {
      const auto& type = inputs[valueIndex]->type();
      if (type->isTimestamp() || type->isDate() ||
          isTimestampWithTimeZoneType(type)) {
        return true;
      }
    }
    blocker = fmt::format(
        "{} over {} may raise on a row",
        name,
        inputs.size() > valueIndex ? inputs[valueIndex]->type()->toString()
                                   : std::string("no value"));
    return false;
  }
  if (name == "strpos") {
    if (inputs.size() == 2) {
      return true;
    }
    blocker = "strpos with an instance may raise on a row";
    return false;
  }
  // Patch 128: from_unixtime(DOUBLE) raises on no row on the CPU
  // (fromUnixtime() of DateTimeImpl.h: NaN gives the epoch, a value past
  // Timestamp::kMaxSeconds or kMinSeconds clamps). The GPU kernel agrees on
  // every value the cuDF unit holds and fails the batch past it (Patch 39),
  // where today's try keeps the body on the CPU and the query succeeds; so
  // the one-argument form counts as row-total only where the kernel cannot
  // flag: any argument in the seconds and milliseconds units, and in the
  // microsecond and nanosecond units a cast of an integer expression the
  // interval analysis bounds within the unit. The zoned forms pack() the
  // millisecond, which raises past 2^51 - 1 ms where the GPU wraps, so they
  // count only over a cast of an integer expression bounded within that
  // range. One text per cause, the argument shape before canEvaluate().
  // Patch 128 (review): in the seconds and milliseconds units, where any
  // DOUBLE argument counts, an erased try can carry the clamped extreme (an
  // infinity, a value at or past Timestamp::kMaxSeconds) into a
  // TIMESTAMP-to-VARCHAR cast or a printing form whose GPU kernel fails the
  // batch past the calendar range where the CPU's try gives NULL: the
  // Patch 59 convention for those casts (castCannotFail()), as without a try.
  // The default nanosecond unit never meets it, since a DOUBLE column keeps
  // its try there; a per-row lenient form of that cast under a try would
  // close it in every unit, a later item.
  if (name == "from_unixtime") {
    if (inputs.empty() || inputs[0]->isConstantKind() ||
        !inputs[0]->type()->isDouble() ||
        (inputs.size() == 1 && !expr->type()->isTimestamp())) {
      blocker =
          "from_unixtime in a form the GPU does not evaluate may raise on a "
          "row";
      return false;
    }
    if (!prestosql::FromUnixtimeFunction::canEvaluate(expr)) {
      blocker =
          "from_unixtime with a zone the GPU does not resolve may raise on a "
          "row";
      return false;
    }
    if (inputs.size() == 1) {
      const auto bound = prestosql::FromUnixtimeFunction::maxSecondsForUnit(
          CudfConfig::getInstance().timestampUnit);
      if (!bound.has_value() ||
          unixtimeArgumentFitsSeconds(inputs[0], *bound)) {
        return true;
      }
      blocker =
          "from_unixtime over an unbounded argument may fail the batch past "
          "the cuDF unit range";
      return false;
    }
    if (unixtimeArgumentFitsSeconds(inputs[0], kMaxPackedSeconds)) {
      return true;
    }
    blocker = "from_unixtime with a zone may raise on a row";
    return false;
  }
  if (name == "split_part") {
    if (inputs.size() == 3 && inputs[2]->isConstantKind()) {
      return true;
    }
    blocker = "split_part with a non-constant index may raise on a row";
    return false;
  }
  if (name == "like") {
    if (inputs.size() >= 2 && inputs[1]->isConstantKind() &&
        (inputs.size() == 2 || inputs[2]->isConstantKind())) {
      return true;
    }
    blocker = "like with a non-constant pattern may raise on a row";
    return false;
  }
  if (name == "json_extract_scalar") {
    if (inputs.size() == 2 && inputs[1]->isConstantKind()) {
      return true;
    }
    blocker = "json_extract_scalar with a non-constant path may raise on a row";
    return false;
  }
  if (name == "element_at") {
    if (inputs.size() == 2 && inputs[0]->type()->isMap()) {
      return true;
    }
    blocker = "element_at over an array may raise on a row (index 0)";
    return false;
  }
  // Patch 121: the functions with a lenient twin, left in place.
  if (name == "date_parse") {
    blocker = prestosql::DateParseFunction::canEvaluate(expr)
        ? "date_parse may raise on a row"
        : "date_parse with a format the GPU does not parse may raise on a row";
    return false;
  }
  if (name == "from_iso8601_timestamp") {
    blocker = "from_iso8601_timestamp may raise on a row";
    return false;
  }
  // Patch 128: from_base has a lenient twin (try_from_base); the plain name,
  // left under a null-handling node or in a shape the GPU does not evaluate,
  // stays a blocker, as date_parse does.
  if (name == "from_base") {
    blocker = prestosql::FromBaseFunction::canEvaluate(expr)
        ? "from_base may raise on a row"
        : "from_base with a non-constant radix may raise on a row";
    return false;
  }
  // Patch 121: the GPU's printing forms of date_format and format_datetime.
  if (name == "date_format" || name == "format_datetime") {
    using prestosql::TimestampFormatFunction;
    if (TimestampFormatFunction::canEvaluate(
            expr,
            name == "date_format" ? TimestampFormatFunction::Dialect::kMysql
                                  : TimestampFormatFunction::Dialect::kJoda)) {
      return true;
    }
    blocker = fmt::format(
        "{} with a format the GPU does not print may raise on a row", name);
    return false;
  }
  // Patch 121: the regexp functions with constant pattern, group and
  // replacement.
  // Patch 131: and regexp_extract_all (RegexpExtractAllFunction over
  // findall; a bad constant pattern or group is a per-batch error on the CPU,
  // NULL per row under try, and the GPU declines exactly those shapes);
  // switch-blind like the rest of the branch.
  if (name == "regexp_like" || name == "regexp_extract" ||
      name == "regexp_replace" || name == "regexp_split" ||
      name == "regexp_extract_all") { // Patch 131
    const bool constantPattern = inputs.size() >= 2 &&
        inputs[1]->isConstantKind() &&
        (inputs.size() == 2 || inputs[2]->isConstantKind());
    if (constantPattern) {
      return true;
    }
    blocker = fmt::format(
        "{} with a non-constant pattern, group or replacement may raise on a "
        "row",
        name);
    return false;
  }
  blocker = fmt::format("{} may raise on a row", name);
  return false;
}

core::TypedExprPtr liftLenientUnderTry(const core::TypedExprPtr& expr);

// Patch 109b: nullopt if every node of 'expr' is row-total (see above), the
// bodies of its lambdas included; otherwise the first blocker, for the
// fallback reason. A cast counts when it is a TRY_CAST or cannot fail; a
// nested try that its own rewrite kept names its blocker.
std::optional<std::string> tryBlocker(const core::TypedExprPtr& expr) {
  if (expr->isConstantKind() || expr->isInputKind()) {
    return std::nullopt;
  }
  if (expr->isLambdaKind()) {
    return tryBlocker(expr->asUnchecked<core::LambdaTypedExpr>()->body());
  }
  if (expr->isCastKind()) {
    const auto& from = expr->inputs()[0]->type();
    const auto& to = expr->type();
    if (!expr->asUnchecked<core::CastTypedExpr>()->isTryCast() &&
        !castCannotFail(from, to)) {
      return fmt::format(
          "CAST from {} to {} may fail on a row",
          from->toString(),
          to->toString());
    }
  } else if (expr->isCallKind()) {
    if (isTryCall(expr)) {
      // Patch 109b (review): a nested try is here because its own rewrite
      // found a blocker in its body; name that one, not the try.
      return fmt::format(
          "nested try: {}",
          tryBlocker(liftLenientUnderTry(expr->inputs()[0]))
              .value_or("try may raise on a row"));
    }
    std::string blocker;
    if (!isRowTotalCall(expr, blocker)) {
      return blocker;
    }
  } else if (
      !expr->isFieldAccessKind() && !expr->isDereferenceKind() &&
      expr->kind() != core::ExprKind::kConcat) {
    return fmt::format("{} is not a row-total node", expr->toString());
  }
  for (const auto& input : expr->inputs()) {
    if (auto blocker = tryBlocker(input)) {
      return blocker;
    }
  }
  return std::nullopt;
}

// Patch 109b: true if a row's error in an argument of 'expr' reaches the try
// above as a NULL argument would (see the note above): a cast, and a row-total
// call other than the forms that handle a NULL argument themselves (coalesce,
// and its GPU form array_or_empty, take the next argument, if/switch a
// branch, is_null gives true, in and the constructors a value, a lambda runs
// its body per element).
bool isTryErrorTransparent(const core::TypedExprPtr& expr) {
  if (expr->isCastKind()) {
    return true;
  }
  if (!expr->isCallKind()) {
    return false;
  }
  static const std::unordered_set<std::string> kNullHandling = {
      "coalesce",
      // Patch 109b (review): coalesce(x, ARRAY[]) after the Patch 98-arrays
      // rewrite; an error row of x is NULL on the CPU, [] on the GPU.
      "array_or_empty",
      "if",
      "switch",
      // Patch 124: the GPU forms of a CASE settle a NULL argument as switch
      // does (a NULL subject or condition takes the ELSE), so they are not
      // transparent: with lookup_case total but transparent, the lift would
      // turn try(CASE CAST(s AS BIGINT) WHEN 1 THEN 'a' ELSE 'z' END) into a
      // lookup over TRY_CAST that gives 'z' where the CPU's try gives NULL.
      "first_match_case",
      "lookup_case",
      "lookup_case_self",
      "is_null",
      "isnotnull",
      "in",
      "row_constructor",
      "array_constructor",
      "try",
      "transform",
      "filter",
      "any_match",
      "all_match",
      "none_match"};
  if (kNullHandling.count(callBaseName(expr)) > 0) {
    return false;
  }
  std::string blocker;
  return isRowTotalCall(expr, blocker);
}

// Patch 121: the GPU-only lenient twin of a call whose CPU form raises per
// row and whose GPU form gives NULL on that row, when the GPU evaluates the
// call's shape (a non-constant value and, for date_parse, a format it
// parses); nullopt otherwise. The name carries the function prefix.
// Patch 128: from_base too (try_from_base, prestosql/FromBaseFunction.h),
// over a non-constant string with a constant radix in 2..36.
std::optional<std::string> lenientTwinName(const core::TypedExprPtr& expr) {
  const auto name = callBaseName(expr);
  const auto& prefix = CudfConfig::getInstance().functionNamePrefix;
  if (name == "date_parse" && prestosql::DateParseFunction::canEvaluate(expr)) {
    return prefix + "try_date_parse";
  }
  if (name == "from_iso8601_timestamp" &&
      prestosql::FromIso8601TimestampFunction::canEvaluate(expr)) {
    return prefix + "try_from_iso8601_timestamp";
  }
  // Patch 128: the shape the GPU evaluates (FromBaseFunction::radixOf()).
  if (name == "from_base" && prestosql::FromBaseFunction::canEvaluate(expr)) {
    return prefix + "try_from_base";
  }
  return std::nullopt;
}

// Patch 109b: 'expr', the body of a try, with every CAST from VARCHAR the
// GPU's TRY_CAST gives NULL for (isCastFromVarcharEnabled(): the plain
// BOOLEAN, integer and floating-point targets, and DATE since Patch 121)
// rewritten to a TRY_CAST, down the error-transparent nodes only. A cast that
// cannot fail and a cast the GPU has no NULL-on-failure form for (DOUBLE to
// BIGINT) are left as they are; the latter keeps the try on the CPU
// (tryBlocker()).
// Patch 121: a date_parse or from_iso8601_timestamp the GPU evaluates becomes
// its lenient twin (lenientTwinName()), its inputs lifted the same way: both
// are default-null functions on the CPU, so a row's error in an argument
// reaches the try as a NULL argument would.
// Patch 128: from_base becomes try_from_base the same way (a default-null
// function too), and the lift now descends through the from_unixtime and
// integer arithmetic nodes isRowTotalCall() admits, which is how it reaches
// the from_base of the telemetry chains.
core::TypedExprPtr liftLenientUnderTry(const core::TypedExprPtr& expr) {
  if (expr->isCastKind()) {
    const auto* cast = expr->asUnchecked<core::CastTypedExpr>();
    const auto& from = expr->inputs()[0]->type();
    auto input = liftLenientUnderTry(expr->inputs()[0]);
    const bool lift = !cast->isTryCast() && from->isVarchar() &&
        !castCannotFail(from, expr->type()) &&
        isCastFromVarcharEnabled(from, expr->type());
    if (!lift && input == expr->inputs()[0]) {
      return expr;
    }
    return std::make_shared<core::CastTypedExpr>(
        expr->type(), std::move(input), lift || cast->isTryCast());
  }
  if (expr->isCallKind()) {
    if (const auto twin = lenientTwinName(expr)) {
      std::vector<core::TypedExprPtr> inputs;
      inputs.reserve(expr->inputs().size());
      for (const auto& input : expr->inputs()) {
        inputs.push_back(liftLenientUnderTry(input));
      }
      return std::make_shared<core::CallTypedExpr>(
          expr->type(), std::move(inputs), *twin);
    }
  }
  if (!isTryErrorTransparent(expr)) {
    return expr;
  }
  std::vector<core::TypedExprPtr> inputs;
  inputs.reserve(expr->inputs().size());
  for (const auto& input : expr->inputs()) {
    inputs.push_back(liftLenientUnderTry(input));
  }
  return withInputs(expr, std::move(inputs));
}

// Patch 109b / Patch 128: try(e) becomes e with its casts from VARCHAR lifted
// to TRY_CASTs (Patch 121: and date_parse and from_iso8601_timestamp to their
// lenient twins; Patch 128: and from_base to try_from_base) when every node
// of that body is row-total; otherwise the try stays and
// canBeEvaluatedByCudf() keeps the expression on the CPU. Applied by
// simplifyForCudf() to a try whose body it has already simplified (a nested
// try is handled first).
core::TypedExprPtr rewriteTry(const core::TypedExprPtr& expr) {
  if (!isTryCall(expr) || !CudfConfig::getInstance().tryEnabled) {
    return expr;
  }
  auto body = liftLenientUnderTry(expr->inputs()[0]);
  if (tryBlocker(body).has_value()) {
    return expr;
  }
  return body;
}

// Patch 109b: the first try call of 'expr' in evaluation order, the bodies of
// its lambdas included, or nullptr.
core::TypedExprPtr findFirstTry(const core::TypedExprPtr& expr) {
  if (expr == nullptr) {
    return nullptr;
  }
  if (isTryCall(expr)) {
    return expr;
  }
  if (expr->isLambdaKind()) {
    return findFirstTry(expr->asUnchecked<core::LambdaTypedExpr>()->body());
  }
  for (const auto& input : expr->inputs()) {
    if (auto found = findFirstTry(input)) {
      return found;
    }
  }
  return nullptr;
}

// Patch 109b: why canBeEvaluatedByCudf() keeps 'expr', a try, on the CPU.
std::string tryFallbackReason(const core::TypedExprPtr& expr) {
  if (!CudfConfig::getInstance().tryEnabled) {
    return "cudf.try_enabled=false";
  }
  return tryBlocker(liftLenientUnderTry(expr->inputs()[0]))
      .value_or("the try was not simplified away");
}

// Patch 124: the reason a multi-branch searched CASE keeps the nested
// switches, logged under debugEnabled only: it is no CPU fallback.
core::TypedExprPtr keepNestedFirstMatch(
    const core::TypedExprPtr& expr,
    const std::string& reason) {
  if (CudfConfig::getInstance().debugEnabled) {
    LOG(INFO) << "Patch 124: multi-branch CASE kept on the nested switch path ("
              << reason << "): " << expr->toString();
  }
  return expr;
}

// Patch 124: a searched CASE of two or more WHEN branches, switch(c1, r1,
// ..., cK, rK[, e]), whose conditions and column-valued branches are all
// row-total becomes one call first_match_case(c1, r1, ..., cK, rK[, e])
// (prestosql/FirstMatchCaseExpression.h) instead of the K right-nested
// switches of rewriteMultiBranchSwitch(): the nested path evaluated every
// level under a branch mask over every input column of the operator to
// protect fail-fast kernels, which a total tree has none of, so the
// first-match evaluator computes each term and each column branch once over
// the raw batch and selects with one kernel and one gather. Runs after
// rewriteConstantCaseLookup(), so a constant-keyed simple CASE keeps its
// lookup, and after rewriteSimpleCase(), so a simple CASE with column-valued
// THENs arrives as the switch of eq(s, v) conditions and is taken as well;
// the guard form switch(in(..), lookup_case(..), e) has three inputs and is
// untouched. The parser's bare NULL arrives as an UNKNOWN-typed constant and
// becomes a typed NULL of the result (Presto's planner sends typed NULLs).
// A CASE the admission rules decline (firstMatchCaseBlocker(): more than 64
// branches or AND-terms, a node that may raise, a result type without a
// constant table row), cudf.first_match_case_enabled=false, and a session
// without the evaluator keep the nested switches on the GPU as before;
// nothing new falls to the CPU.
core::TypedExprPtr rewriteFirstMatchCase(const core::TypedExprPtr& expr) {
  if (callBaseName(expr) != "switch" || expr->inputs().size() < 4 ||
      !CudfConfig::getInstance().firstMatchCaseEnabled) {
    return expr;
  }
  if (getCudfExpressionEvaluatorRegistry().count(
          prestosql::kFirstMatchCaseName) == 0) {
    return keepNestedFirstMatch(expr, "first_match_case is not registered");
  }
  std::vector<core::TypedExprPtr> inputs = expr->inputs();
  for (size_t i = 1; i < inputs.size(); i += 2) {
    const auto& result = inputs[i];
    if (result->isConstantKind() &&
        result->type()->kind() == TypeKind::UNKNOWN &&
        result->asUnchecked<core::ConstantTypedExpr>()->isNull()) {
      inputs[i] = core::ConstantTypedExpr::makeNull(expr->type());
    }
  }
  if (inputs.size() % 2 == 1) {
    const auto& elseExpr = inputs.back();
    if (elseExpr->isConstantKind() &&
        elseExpr->type()->kind() == TypeKind::UNKNOWN &&
        elseExpr->asUnchecked<core::ConstantTypedExpr>()->isNull()) {
      inputs.back() = core::ConstantTypedExpr::makeNull(expr->type());
    }
  }
  // As rewriteConstantCaseLookup(): a CASE that references no input column
  // (the dereference of a constant field of a CAST(ROW(..)), the Patch 75
  // shape, is exposed by this pass) folds to a constant in the next round
  // together with its nested switches, where a first_match_case over it
  // would be left with constant conditions that no evaluator takes.
  if (referencedInputFields(expr).empty()) {
    return keepNestedFirstMatch(expr, "no input column referenced");
  }
  if (const auto blocker =
          prestosql::firstMatchCaseBlocker(inputs, expr->type())) {
    return keepNestedFirstMatch(expr, *blocker);
  }
  return std::make_shared<core::CallTypedExpr>(
      expr->type(),
      std::move(inputs),
      CudfConfig::getInstance().functionNamePrefix +
          prestosql::kFirstMatchCaseName);
}

} // namespace

core::TypedExprPtr simplifyForCudf(const core::TypedExprPtr& expr) {
  // Patch 98-lambdas: a lambda body is simplified like any other tree (the
  // CAST(ROW(..)) and multi-branch CASE of the telemetry's transform bodies
  // need the rewrites to run on the GPU); the lambda is rebuilt only when its
  // body changed, so the token-membership matcher above still sees the
  // original lambdas.
  if (expr != nullptr && expr->isLambdaKind()) {
    const auto* lambda = expr->asUnchecked<core::LambdaTypedExpr>();
    auto body = simplifyForCudf(lambda->body());
    if (body == lambda->body()) {
      return expr;
    }
    return std::make_shared<core::LambdaTypedExpr>(
        lambda->signature(), std::move(body));
  }
  if (expr == nullptr || expr->isConstantKind() || expr->isInputKind()) {
    return expr;
  }
  std::vector<core::TypedExprPtr> inputs;
  inputs.reserve(expr->inputs().size());
  for (const auto& input : expr->inputs()) {
    inputs.push_back(simplifyForCudf(input));
  }
  // Each rewrite fires on its own function only and sees the node the earlier
  // ones gave.
  core::TypedExprPtr rebuilt =
      rewriteTokenMembership(withInputs(expr, std::move(inputs)));
  rebuilt = rewriteNonConstantIn(rebuilt);
  // Patch 129: arrays_overlap over a constructor and a constant array, and
  // in / eq over a row_constructor and constant rows, become the equalities
  // the AST evaluates (cudf.set_membership_rewrites_enabled).
  rebuilt = rewriteSetMembership(rebuilt);
  // Patch 123: rewriteConstantCaseLookup() ahead of rewriteSimpleCase(): it
  // takes the parser's case() as well as the planner's switch(eq(..)).
  rebuilt = rewriteConstantCaseLookup(rebuilt);
  // Patch 98-lambdas: rewriteSimpleCase() ahead of the multi-branch rewrite.
  rebuilt = rewriteSimpleCase(rebuilt);
  // Patch 124: a total multi-branch CASE becomes one first_match_case; the
  // nested switches below take what it declines.
  rebuilt = rewriteFirstMatchCase(rebuilt);
  rebuilt = rewriteMultiBranchSwitch(rebuilt);
  rebuilt = rewriteCoalesceOfConstructor(rebuilt);
  // Patch 98-rewrites: the floor/ceil, is_finite/is_nan and distinct_from
  // rewrites follow the earlier ones.
  rebuilt = rewriteDistinctFrom(
      rewriteIsFiniteIsNan(rewriteIntegralFloorCeil(rebuilt)));
  // Patch 98-strings: rewriteToHexBigEndian64() over the rebuilt node.
  rebuilt = rewriteToHexBigEndian64(rebuilt);
  // Patch 98-arrays: the array and map rewrites come last, over the node the
  // others gave (coalesce(ARRAY[..], ..) is its constructor by then).
  rebuilt = rewriteArrayFunctions(rebuilt);
  // Patch 109b: try(e) over a row-total body, after every other rewrite of
  // that body (a nested try was rewritten with the inputs).
  rebuilt = rewriteTry(rebuilt);
  // Patch 131: the bounded try_cast to TIMESTAMP WITH TIME ZONE becomes the
  // plain cast (rewriteBoundedTryCastToTimestampWithTimeZone(), the proof in
  // the design); the cast block below then sees a plain cast.
  rebuilt = rewriteBoundedTryCastToTimestampWithTimeZone(rebuilt);

  if (rebuilt->isCastKind() && !rebuilt->inputs().empty()) {
    const auto& input = rebuilt->inputs()[0];
    // A cast to the input's own type.
    if (input->type()->equivalent(*rebuilt->type())) {
      return input;
    }
    // CAST(ROW(a, b) AS ROW(x T0, y T1)): the fields cast one by one, the
    // tuple keeps the target type (and its field names).
    if (isRowConstructor(input) && rebuilt->type()->isRow() &&
        input->type()->isRow() &&
        rebuilt->type()->size() == input->inputs().size()) {
      const auto& targetRow = rebuilt->type()->asRow();
      const bool tryCast =
          rebuilt->asUnchecked<core::CastTypedExpr>()->isTryCast();
      std::vector<core::TypedExprPtr> fields;
      fields.reserve(input->inputs().size());
      for (size_t i = 0; i < input->inputs().size(); ++i) {
        const auto& field = input->inputs()[i];
        if (field->type()->equivalent(*targetRow.childAt(i))) {
          fields.push_back(field);
        } else {
          fields.push_back(std::make_shared<core::CastTypedExpr>(
              targetRow.childAt(i), field, tryCast));
        }
      }
      return std::make_shared<core::CallTypedExpr>(
          rebuilt->type(), std::move(fields), "row_constructor");
    }
  }

  // ROW(a, b).1: the field itself.
  if (rebuilt->isDereferenceKind() && !rebuilt->inputs().empty() &&
      isRowConstructor(rebuilt->inputs()[0])) {
    const auto index =
        rebuilt->asUnchecked<core::DereferenceTypedExpr>()->index();
    const auto& fields = rebuilt->inputs()[0]->inputs();
    if (index < fields.size() &&
        fields[index]->type()->equivalent(*rebuilt->type())) {
      return fields[index];
    }
  }
  return rebuilt;
}

core::TypedExprPtr optimizeForCudf(
    const core::TypedExprPtr& expr,
    core::QueryCtx* queryCtx,
    memory::MemoryPool* pool) {
  if (expr == nullptr) {
    return expr;
  }
  // Patch 75: a simplification may expose constant arguments Velox's folding
  // could not see (json_extract_scalar(CAST(ROW(.., '<json>') AS ROW(..)).d,
  // '$.id') folds only once the dereference is gone), so fold again after a
  // simplification that changed the tree, until nothing changes. The checks
  // (canExprRunOnGpu, the Hive connector) and the operators' compiles then
  // see the same tree; before, a check that happened to optimize twice
  // accepted a filter the data source's single pass could not compile
  // (G07046, 2026-11-07).
  // Patch 98-datetime: the date/time rewrites follow the simplification
  // (prestosql/DateTimeFormatFunctions.h); the date_parse(date_format(..))
  // round trip is a truncation in a UTC session only, which a missing context
  // is.
  const bool utcSession = queryCtx == nullptr ||
      prestosql::isUtcSessionTimeZone(
          queryCtx->queryConfig().sessionTimezone());
  auto current = expr;
  for (int round = 0; round < 3; ++round) {
    const auto optimized = (queryCtx != nullptr && pool != nullptr)
        ? expression::optimize(current, queryCtx, pool)
        : current;
    const auto simplified = prestosql::rewriteDateTimeExpressions(
        simplifyForCudf(optimized), utcSession);
    if (simplified == optimized) {
      return simplified;
    }
    current = simplified;
  }
  return current;
}

bool canExprRunOnGpu(
    const core::TypedExprPtr& expr,
    core::QueryCtx* queryCtx,
    memory::MemoryPool* pool) {
  return canOptimizedExprRunOnGpu(
      optimizeForCheck(expr, queryCtx, pool),
      queryCtx,
      /*allowFailingCastFromVarchar=*/false);
}

namespace {

// Patch 126: the reason-returning twins of the gates canOptimizedExprRunOnGpu()
// applies, for remainingFilterCpuReason(). The booleans decide (and log their
// own fallback lines); these name the category of a refusal they made, in the
// order of the connector's fallback texts. Each mirrors its boolean twin
// condition by condition; keep the pairs in step.

// requiresCpuForCastConfig()'s reason.
std::optional<std::string> castConfigCpuReason(
    const core::TypedExprPtr& expr,
    core::QueryCtx* queryCtx) {
  if (queryCtx == nullptr) {
    return std::nullopt;
  }
  const auto& config = queryCtx->queryConfig();
  if (config.isLegacyCast() &&
      (containsCastFromVarchar(expr, /*floatingPointOnly=*/false) ||
       containsTimestampToVarcharCast(expr) ||
       containsDoubleToVarcharCast(expr))) { // Patch 131: the gate's twin
    return "legacy_cast is on";
  }
  if (config.isCastStringToFloatingPointLenientInfNan() &&
      !CudfConfig::getInstance().varcharCastLenientInfNanEnabled &&
      containsCastFromVarchar(expr, /*floatingPointOnly=*/true)) {
    return "cast_string_to_floating_point_lenient_inf_nan is on and "
           "cudf.varchar_cast_lenient_inf_nan_enabled is off";
  }
  return std::nullopt;
}

// requiresCpuForTimezone()'s reason.
std::optional<std::string> timezoneCpuReason(
    const core::TypedExprPtr& expr,
    core::QueryCtx* queryCtx) {
  if (queryCtx == nullptr) {
    return std::nullopt;
  }
  const auto& config = queryCtx->queryConfig();
  if (auto reason = prestosql::sessionTimeZoneCpuReason(expr, config)) {
    return reason;
  }
  if (!config.adjustTimestampToTimezone()) {
    return std::nullopt;
  }
  if (containsTimezoneSensitiveDateTrunc(expr)) {
    return "date_trunc(timestamp) under adjust_timestamp_to_session_timezone";
  }
  if (!config.sessionTimezone().empty() &&
      containsTimestampToVarcharCast(expr)) {
    return fmt::format(
        "cast(TIMESTAMP AS VARCHAR) under adjust_timestamp_to_session_timezone "
        "with session zone {}",
        config.sessionTimezone());
  }
  if (!config.sessionTimezone().empty() &&
      containsPlainTimestampDateCast(expr)) {
    return fmt::format(
        "cast between TIMESTAMP and DATE under "
        "adjust_timestamp_to_session_timezone with session zone {}",
        config.sessionTimezone());
  }
  return std::nullopt;
}

// requiresCpuForTimestampWithTimeZoneCast()'s reason.
std::optional<std::string> timestampWithTimeZoneCastCpuReason(
    const core::TypedExprPtr& expr,
    core::QueryCtx* queryCtx) {
  if (queryCtx == nullptr) {
    return std::nullopt;
  }
  const auto& config = queryCtx->queryConfig();
  if (containsCastFromTimestampWithTimeZone(expr) &&
      (config.adjustTimestampToTimezone() || config.ignoreTimeZoneLabel())) {
    return "cast from TIMESTAMP WITH TIME ZONE under "
           "adjust_timestamp_to_session_timezone or ignore_time_zone_label";
  }
  if (!containsCastToTimestampWithTimeZone(expr)) {
    return std::nullopt;
  }
  const auto sessionTimezone = config.sessionTimezone();
  if (prestosql::isUtcSessionTimeZone(sessionTimezone)) {
    return std::nullopt;
  }
  return fmt::format(
      "cast to TIMESTAMP WITH TIME ZONE with session zone {} (not UTC)",
      sessionTimezone);
}

// canBeEvaluatedByCudf()'s reason: the first node, in its walk order, that it
// refuses. 'conjunct' names the conjunct of an AND the node sits in (" in
// conjunct i of n"), or is empty.
std::optional<std::string> cudfEvaluationCpuReason(
    const core::TypedExprPtr& expr,
    bool allowFailingCastFromVarchar,
    const std::string& conjunct) {
  if (expr->isLambdaKind()) {
    return cudfEvaluationCpuReason(
        expr->asUnchecked<core::LambdaTypedExpr>()->body(),
        allowFailingCastFromVarchar,
        conjunct);
  }
  if (isTryCall(expr)) {
    return fmt::format("try() stays on the CPU: {}", tryFallbackReason(expr));
  }
  if (!isTimestampWithTimeZoneExprSupported(expr)) {
    // Patch 131: the category twin of the gate branch in
    // canBeEvaluatedByCudf().
    if (const auto reason = patch131DeclineReason(expr)) {
      return *reason;
    }
    return fmt::format(
        "no cuDF evaluator for the TIMESTAMP WITH TIME ZONE expression {}",
        expr->toString());
  }
  bool supported = false;
  for (const auto& [name, entry] : getCudfExpressionEvaluatorRegistry()) {
    if (entry.canEvaluate && entry.canEvaluate(expr)) {
      supported = true;
      break;
    }
  }
  if (!supported) {
    // Patch 129: the category twin of the branch in canBeEvaluatedByCudf().
    if (const auto reason = setMembershipDeclineReason(expr)) {
      return fmt::format("set membership stays on the CPU: {}", *reason);
    }
    // Patch 130: the category twin of the branch in canBeEvaluatedByCudf().
    if (const auto reason = hashingFunctionDeclineReason(expr)) {
      return fmt::format("hashing functions stay on the CPU: {}", *reason);
    }
    // Patch 131: the category twin of the branch in canBeEvaluatedByCudf().
    if (const auto reason = patch131DeclineReason(expr)) {
      return *reason;
    }
    return fmt::format("no cuDF evaluator for {}", expr->toString());
  }
  if (!allowFailingCastFromVarchar && castFromVarcharNeedsCpu(expr)) {
    return fmt::format(
        "{} beside another argument{}: {}",
        batchFailingStringReaderName(expr),
        conjunct,
        expr->toString());
  }
  for (const auto& input : expr->inputs()) {
    if (input->isConstantKind() || input->isInputKind()) {
      continue;
    }
    if (auto reason = cudfEvaluationCpuReason(
            input, allowFailingCastFromVarchar, conjunct)) {
      return reason;
    }
  }
  return std::nullopt;
}

// Patch 126: canOptimizedExprRunOnGpu() on 'checked' (an optimizeForCheck()
// tree, or one conjunct of it), and on a refusal the category, named by the
// twins above in the order of the connector's texts; a refusal none of them
// explains (the twins and the booleans having drifted apart) names the whole
// expression.
std::optional<std::string> optimizedExprCpuReason(
    const core::TypedExprPtr& checked,
    core::QueryCtx* queryCtx,
    bool allowFailingCastFromVarchar,
    const std::string& conjunct) {
  if (canOptimizedExprRunOnGpu(
          checked, queryCtx, allowFailingCastFromVarchar)) {
    return std::nullopt;
  }
  if (auto reason = castConfigCpuReason(checked, queryCtx)) {
    return reason;
  }
  if (auto reason = timezoneCpuReason(checked, queryCtx)) {
    return reason;
  }
  if (auto reason = timestampWithTimeZoneCastCpuReason(checked, queryCtx)) {
    return reason;
  }
  if (auto reason = cudfEvaluationCpuReason(
          checked, allowFailingCastFromVarchar, conjunct)) {
    return reason;
  }
  return fmt::format("no cuDF evaluator for {}", checked->toString());
}

} // namespace

std::optional<std::string> remainingFilterCpuReason(
    const core::TypedExprPtr& optimizedFilter,
    core::QueryCtx* queryCtx) {
  std::vector<core::TypedExprPtr> conjuncts;
  collectTopLevelConjuncts(optimizedFilter, conjuncts);
  if (conjuncts.size() < 2) {
    return optimizedExprCpuReason(
        optimizedFilter, queryCtx, /*allowFailingCastFromVarchar=*/false, "");
  }
  // Every conjunct on its own, the CAST-beside-another-argument rule applying
  // within it (castFromVarcharNeedsCpu()) ...
  for (size_t i = 0; i < conjuncts.size(); ++i) {
    if (auto reason = optimizedExprCpuReason(
            conjuncts[i],
            queryCtx,
            /*allowFailingCastFromVarchar=*/false,
            fmt::format(" in conjunct {} of {}", i + 1, conjuncts.size()))) {
      return reason;
    }
  }
  // ... and the AND nodes over them without it: the conjuncts passed with the
  // rule on, so lifting it here frees the ANDs alone, whose masking of a
  // conjunct's error ConjunctMaskedFilter supplies.
  return optimizedExprCpuReason(
      optimizedFilter, queryCtx, /*allowFailingCastFromVarchar=*/true, "");
}

bool canFilterRunOnGpu(
    const core::TypedExprPtr& filter,
    core::QueryCtx* queryCtx,
    memory::MemoryPool* pool) {
  // Patch 126: one rule with the cuDF Hive connector's remaining-filter check.
  return !remainingFilterCpuReason(
              optimizeForCheck(filter, queryCtx, pool), queryCtx)
              .has_value();
}

bool canJoinFilterRunOnGpu(
    const core::TypedExprPtr& filter,
    core::QueryCtx* queryCtx,
    memory::MemoryPool* pool) {
  // The filter is optimized first, so that a cast of a literal folds away
  // before the check.
  const auto checked = optimizeForCheck(filter, queryCtx, pool);
  const bool allowFailingCastFromVarchar =
      CudfConfig::getInstance().joinFilterVarcharCastEnabled;
  if (!allowFailingCastFromVarchar &&
      (containsFailingCastFromVarchar(checked) ||
       containsStrictIso8601Call(checked))) {
    LOG_FALLBACK(
        "{} in a join filter stays on the CPU, which evaluates it only on "
        "the pairs the join matches",
        batchFailingStringReaderName(checked));
    return false;
  }
  return canOptimizedExprRunOnGpu(
      checked, queryCtx, allowFailingCastFromVarchar);
}

// Patch 109b: see ExpressionEvaluator.h.
std::optional<std::string> firstTryFallbackReason(
    const core::TypedExprPtr& expr,
    core::QueryCtx* queryCtx,
    memory::MemoryPool* pool) {
  const auto firstTry = findFirstTry(optimizeForCheck(expr, queryCtx, pool));
  if (firstTry == nullptr) {
    return std::nullopt;
  }
  return tryFallbackReason(firstTry);
}

// Patch 124: see ExpressionEvaluator.h.
std::optional<std::string> rowTotalBlocker(const core::TypedExprPtr& expr) {
  return tryBlocker(expr);
}

bool isRowTotalExpr(const core::TypedExprPtr& expr) {
  return !tryBlocker(expr).has_value();
}

// Patch 145: see ExpressionEvaluator.h. Through the function registry, not
// InListFunction::canEvaluate() alone, so that a session without the
// registration (unregisterFunctions()) keeps every IN on the AST.
bool isInListSetMembership(const core::TypedExprPtr& expr) {
  return callBaseName(expr) == "in" && FunctionExpression::canEvaluate(expr);
}

std::shared_ptr<CudfExpression> createCudfExpression(
    const core::TypedExprPtr& expr,
    const RowTypePtr& inputRowSchema,
    memory::MemoryPool* pool,
    const core::QueryConfig& config) {
  const auto* best = findBestEvaluator(expr);
  VELOX_CHECK_NOT_NULL(
      best, "No cuDF expression evaluator can handle: {}", expr->toString());
  return best->create(expr, inputRowSchema, pool, config);
}

void unregisterFunctions() {
  auto& registry = getCudfFunctionRegistry();
  registry.clear();
  prestoCastEnabled = false;
}

void setPrestoCastEnabled(bool enabled) {
  prestoCastEnabled = enabled;
}

} // namespace facebook::velox::cudf_velox
