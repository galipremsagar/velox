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

#include "velox/experimental/cudf/expression/ExpressionEvaluatorRegistry.h"

#include "velox/core/Expressions.h"
#include "velox/expression/FunctionSignature.h"
#include "velox/type/Type.h"

#include <cudf/column/column.hpp>
#include <cudf/table/table_view.hpp>

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

namespace facebook::velox::core {
class QueryCtx;
} // namespace facebook::velox::core

namespace facebook::velox::cudf_velox {

// Holds either a non-owning cudf::column_view (zero-copy) or an owning
// cudf::column (materialised result).
using ColumnOrView =
    std::variant<cudf::column_view, std::unique_ptr<cudf::column>>;

// Helper to always obtain a column_view.
inline cudf::column_view asView(ColumnOrView& holder) {
  return std::visit(
      [](auto& h) -> cudf::column_view {
        using T = std::decay_t<decltype(h)>;
        if constexpr (std::is_same_v<T, cudf::column_view>) {
          return h;
        } else {
          return h->view();
        }
      },
      holder);
}

// Helper to convert a table_view to a vector of column_views.
inline std::vector<cudf::column_view> tableViewToColumnViews(
    cudf::table_view tableView) {
  std::vector<cudf::column_view> result;
  result.reserve(tableView.num_columns());
  for (cudf::size_type i = 0; i < tableView.num_columns(); ++i) {
    result.push_back(tableView.column(i));
  }
  return result;
}

// Throws a VeloxUserError with userMessage if any non-null entry of cond is
// false. cond must be a BOOL8 column. Does nothing for empty or all-null
// columns.
void checkAllTrue(
    cudf::column_view cond,
    std::string_view userMessage,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Returns true if 'type' is the plain type of its kind: a logical type under
/// another name (JSON, INTERVAL DAY TO SECOND, TIMESTAMP WITH TIME ZONE, a
/// short DECIMAL) has its own rules on the CPU and stays there. Defined in
/// ExpressionEvaluator.cpp; patch 98-strings declares it here for
/// prestosql/StringFunctions.cpp.
bool isPlainType(const TypePtr& type);

/// Patch 59: formats a DATE or TIMESTAMP column as strings, the year printed as
/// the CPU does (four digits, more past 9999, a minus sign before year 0)
/// followed by 'afterYear', a cudf::strings::from_timestamps format such as
/// "-%m-%dT%H:%M:%S.%3fZ". Raises VELOX_UNSUPPORTED, naming 'operation' and
/// 'typeName', for a year the GPU cannot print. The cast from DATE/TIMESTAMP
/// to VARCHAR and to_iso8601 are built on it.
std::unique_ptr<cudf::column> formatTemporalAsVarchar(
    cudf::column_view input,
    std::string_view afterYear,
    std::string_view operation,
    std::string_view typeName,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

class CudfFunction {
 public:
  virtual ~CudfFunction() = default;
  virtual ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const = 0;

  /// Patch 39: raises the user error that a precompiled kernel of this
  /// function recorded in its device flag for a row of a batch evaluated so
  /// far (see prestosql/AotFunctionKernels.h). Without 'wait' the flag is read
  /// only if its last copy to the host has landed, so nothing blocks; with
  /// 'wait' the host waits for it. CudfFilterProject calls it after each batch
  /// without waiting and once more, waiting, at the end of its input. A
  /// function without such a kernel has nothing to check.
  virtual void checkDeviceErrors(bool /*wait*/) const {}
};

using CudfFunctionFactory = std::function<std::shared_ptr<CudfFunction>(
    const std::string& name,
    const core::TypedExprPtr& expr,
    memory::MemoryPool* pool)>;

// Optional function-specific eligibility check applied after signature
// matching. Use this for semantic restrictions that cannot be expressed by a
// FunctionSignature. Both FunctionExpression::canEvaluate and
// createCudfFunction apply this filter.
using CudfCanEvaluate = std::function<bool(const core::TypedExprPtr& expr)>;

struct CudfFunctionSpec {
  CudfFunctionFactory factory;
  std::vector<exec::FunctionSignaturePtr> signatures;
  // If set, this must return true before the factory is selected.
  CudfCanEvaluate canEvaluate;
};

bool registerCudfFunction(
    const std::string& name,
    CudfFunctionFactory factory,
    const std::vector<exec::FunctionSignaturePtr>& signatures,
    bool overwrite = true,
    CudfCanEvaluate canEvaluate = nullptr);

void registerCudfFunctions(
    const std::vector<std::string>& aliases,
    CudfFunctionFactory factory,
    const std::vector<exec::FunctionSignaturePtr>& signatures,
    bool overwrite = true,
    CudfCanEvaluate canEvaluate = nullptr);

/// The registered cuDF functions by name (diagnostics and tests). Patch 69b.
const std::unordered_map<std::string, std::vector<CudfFunctionSpec>>&
cudfFunctionRegistry();

/// Create a CudfFunction for the given name and expression.
/// Returns nullptr if no registered function matches the expression's
/// signature.
std::shared_ptr<CudfFunction> createCudfFunction(
    const std::string& name,
    const core::TypedExprPtr& expr,
    memory::MemoryPool* pool);

bool registerBuiltinFunctions(const std::string& prefix);

void unregisterFunctions();

/// Turns the GPU casts that follow Presto's rules on or off: the cast from
/// VARCHAR, whose strings CastFunction parses as Presto does, and the cast
/// from TIMESTAMP to VARCHAR, which it prints as Presto does.
/// registerPrestoFunctions() turns them on and registerSparkFunctions() off;
/// unregisterFunctions() turns them off as well.
void setPrestoCastEnabled(bool enabled);

class CudfExpression {
 public:
  virtual ~CudfExpression() = default;
  virtual void close() = 0;

  virtual ColumnOrView eval(
      std::vector<cudf::column_view> inputColumnViews,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr,
      bool finalize = false) = 0;

  /// Patch 39: CudfFunction::checkDeviceErrors() over every function of this
  /// expression tree, the ones precomputed under an AST or JIT node included.
  virtual void checkDeviceErrors(bool /*wait*/) {}
};

using CudfExpressionPtr = std::shared_ptr<CudfExpression>;

class FunctionExpression : public CudfExpression {
 public:
  static std::shared_ptr<FunctionExpression> create(
      const core::TypedExprPtr& expr,
      const RowTypePtr& inputRowSchema,
      memory::MemoryPool* pool,
      const core::QueryConfig& config);

  ColumnOrView eval(
      std::vector<cudf::column_view> inputColumnViews,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr,
      bool finalize = false) override;

  void close() override;

  void checkDeviceErrors(bool wait) override;

  /// Check if this specific operation can be evaluated by FunctionExpression.
  /// Does not recursively check children.
  static bool canEvaluate(const core::TypedExprPtr& expr);

 private:
  static std::unique_ptr<cudf::column> makeStructChildColumn(
      ColumnOrView& structColumn,
      cudf::size_type childIndex,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr);

  core::TypedExprPtr expr_;
  std::shared_ptr<CudfFunction> function_;
  std::vector<std::shared_ptr<CudfExpression>> subexpressions_;
  // Index of the dereferenced field inside its parent ROW for nested
  // FieldAccess/Dereference expressions. -1 for non-nested or non-field
  // expressions.
  int32_t fieldIndex_{-1};

  RowTypePtr inputRowSchema_;
};

/// Create a CudfExpression from a TypedExpr, selecting the best evaluator.
/// Does not apply expression-level optimization; callers that need
/// optimization should run expression::optimize at the top-level entry point
/// first.
///
/// `config` is the session query config. Evaluators that compile Velox simple
/// functions need it because Velox hands initialize() a QueryConfig, so a
/// function whose setup depends on a session setting resolves it the same way
/// it would on the CPU path.
std::shared_ptr<CudfExpression> createCudfExpression(
    const core::TypedExprPtr& expr,
    const RowTypePtr& inputRowSchema,
    memory::MemoryPool* pool,
    const core::QueryConfig& config);

/// Plan-time GPU eligibility for a top-level operator expression, as invoked by
/// the OperatorAdapters and the aggregation validators. Optimizes the
/// expression (constant folding and rewrites) with `pool` so the check sees the
/// same form the operator compiles at runtime; e.g. cast(<literal> as DECIMAL)
/// folds to a plain decimal constant that the structural check accepts, rather
/// than a live decimal-target cast that it would reject. Then applies the
/// query-context-dependent fallbacks (a timezone-sensitive date_trunc, and
/// with a session time zone a cast from TIMESTAMP to VARCHAR, under
/// adjust_timestamp_to_session_timezone; a cast from VARCHAR, or from
/// TIMESTAMP to VARCHAR, under legacy_cast; and a cast from VARCHAR to REAL or
/// DOUBLE under cast_string_to_floating_point_lenient_inf_nan, unless
/// CudfConfig::varcharCastLenientInfNanEnabled has the GPU accept the
/// spellings it admits, and a cast from
/// TIMESTAMP to TIMESTAMP WITH TIME ZONE under a session time zone other than
/// UTC, must stay on CPU) and a structural support check on the optimized
/// expression. When `queryCtx` or `pool` is null, skips optimization and
/// checks `expr` directly.
/// \param pool Leaf pool used for constant folding during optimization,
///             typically the operator's own pool.
bool canExprRunOnGpu(
    const core::TypedExprPtr& expr,
    core::QueryCtx* queryCtx,
    memory::MemoryPool* pool);

/// Patch 98-operators: canExprRunOnGpu() for the filter of a FilterProject.
/// The conjuncts of a top-level AND are checked one by one, each with the
/// CAST-from-VARCHAR-beside-another-argument rule of canExprRunOnGpu() within
/// itself, and the AND over them without it: CudfFilterProject evaluates the
/// conjuncts of a filter that raised one by one on the rows the others keep
/// (ConjunctMaskedFilter, patch 91), which is what the CPU's AND does with a
/// conjunct's error, so a CAST in one conjunct beside another conjunct
/// (rn = 1 AND CAST(json_extract_scalar(..) AS INTEGER) = 1, G00772) runs on
/// the GPU. A projection, which has no such retry, keeps canExprRunOnGpu().
///
/// Known lenient semantics (patch 91's retry, which this admission exposes
/// more often): on a batch where the cast raises, the retry drops the rows on
/// which another conjunct is NULL (NULL counts as false) and never
/// re-evaluates the raising conjunct on them, while the CPU's AND keeps a
/// NULL-result row active and raises the cast's error on it. No row of the
/// result differs (it is dropped either way); a filter such as
/// cast('x' as bigint) = 5 AND <NULL> fails on the CPU and succeeds here.
bool canFilterRunOnGpu(
    const core::TypedExprPtr& filter,
    core::QueryCtx* queryCtx,
    memory::MemoryPool* pool);

/// Patch 126: canFilterRunOnGpu()'s rule on a filter optimizeForCudf() has
/// already optimized, returning why the GPU cannot evaluate it as the CPU
/// would, or nullopt when it can; canFilterRunOnGpu() is this on the optimized
/// tree, so the FilterProject adapter and the cuDF Hive connector and data
/// source share one rule. The conjuncts of a top-level AND are judged one by
/// one, then the AND over them, and the first refusal names its category, for
/// the connector's fallback text (the campaign's attribution keeps the first
/// 400 characters, so the category comes before the expression):
///  - "legacy_cast is on";
///  - "cast_string_to_floating_point_lenient_inf_nan is on and
///    cudf.varchar_cast_lenient_inf_nan_enabled is off";
///  - "<call> ..., which the GPU does not: <zone>" (a date/time function that
///    reads the session zone, prestosql::sessionTimeZoneCpuReason()),
///    "date_trunc(timestamp) under adjust_timestamp_to_session_timezone",
///    "cast(TIMESTAMP AS VARCHAR) under adjust_timestamp_to_session_timezone
///    with session zone <zone>", "cast between TIMESTAMP and DATE under
///    adjust_timestamp_to_session_timezone with session zone <zone>";
///  - "cast from TIMESTAMP WITH TIME ZONE under
///    adjust_timestamp_to_session_timezone or ignore_time_zone_label", "cast
///    to TIMESTAMP WITH TIME ZONE with session zone <zone> (not UTC)";
///  - "try() stays on the CPU: <blocker>";
///  - "CAST from VARCHAR beside another argument[ in conjunct i of n]: <node>"
///    (or "from_iso8601_timestamp in strict mode beside another argument ..");
///  - "set membership stays on the CPU: <reason>" (Patch 129: an
///    arrays_overlap over a constructor and a constant array, or an in / eq
///    over a row_constructor and constant rows, that the rewrite declined;
///    the reasons in ExpressionEvaluator.cpp, setMembershipDeclineReason());
///  - "hashing functions stay on the CPU: <reason>" (Patch 130: a to_utf8,
///    md5, sha256, to_hex or crc32 call in Presto's shape that the switch
///    alone keeps, the reason "cudf.hashing_functions_enabled=false"; a
///    blocker in its argument keeps the generic text below;
///    ExpressionEvaluator.cpp, hashingFunctionDeclineReason();
///    Patch 130 (review): a try over such a call is erased first, kTotal
///    being switch-blind, so this text replaces the try's in the OFF arm);
///  - "cast(DOUBLE AS VARCHAR) stays on the CPU: <reason>" (Patch 131: a
///    cast of a non-constant plain DOUBLE to a plain VARCHAR that the switch
///    alone keeps, the reason "cudf.double_to_varchar_cast_enabled=false";
///    ExpressionEvaluator.cpp, patch131DeclineReason(), which gives the five
///    Patch 131 texts of this list);
///  - "regexp_extract_all stays on the CPU: <reason>" (Patch 131: a
///    regexp_extract_all in the shape RegexpExtractAllFunction takes that
///    the switch alone keeps, the reason
///    "cudf.regexp_extract_all_enabled=false"; a try over it is erased first,
///    kTotal being switch-blind, so this text replaces the try's in the OFF
///    arm);
///  - "TRY_CAST to TIMESTAMP WITH TIME ZONE stays on the CPU: <reason>"
///    (Patch 131: a try_cast(from_unixtime(..) AS TIMESTAMP WITH TIME ZONE)
///    within the rewrite's bound that the switch alone keeps, the reason
///    "cudf.try_cast_to_timestamp_with_time_zone_rewrite_enabled=false",
///    named ahead of the TIMESTAMP WITH TIME ZONE gate's text);
///  - "map subscript stays on the CPU: <reason>" (Patch 131: a subscript
///    over a constant-key map constructor with a constant key that the
///    switch alone keeps, the reason
///    "cudf.map_subscript_rewrite_enabled=false");
///  - "regexp class hyphen stays on the CPU: <reason>" (Patch 131: a regexp
///    function whose constant pattern only the class-escaped hyphen rule of
///    translateJavaRegex() takes, with the switch off, the reason
///    "cudf.regex_class_escaped_hyphen_enabled=false"; a try over a
///    regexp_like with it is erased first, as above);
///  - "no cuDF evaluator for <node>", the first node, in the walk order of
///    canBeEvaluatedByCudf(), that no registered evaluator takes.
/// The decision is the boolean gates' (requiresCpuForTimezone(),
/// requiresCpuForCastConfig(), requiresCpuForTimestampWithTimeZoneCast() and
/// canBeEvaluatedByCudf(), which keep logging their own lines); the text is
/// derived from them afterwards, so the two can never disagree. 'queryCtx' as
/// for canExprRunOnGpu().
std::optional<std::string> remainingFilterCpuReason(
    const core::TypedExprPtr& optimizedFilter,
    core::QueryCtx* queryCtx);

/// Patch 72: the optimization the GPU operators apply before compiling an
/// expression and canExprRunOnGpu() applies before checking one: Velox's
/// expression::optimize() (rewrites and constant folding; skipped without a
/// query context or pool) followed by simplifyForCudf(), repeated while the
/// simplification changes the tree (patch 75: it can expose constants to
/// fold).
core::TypedExprPtr optimizeForCudf(
    const core::TypedExprPtr& expr,
    core::QueryCtx* queryCtx,
    memory::MemoryPool* pool);

/// Patch 72: structural simplifications Velox's optimizer leaves alone and
/// that keep an expression off the GPU otherwise. A cast of row_constructor to
/// a ROW type becomes a row_constructor of the casts of its fields (Presto
/// spells a named tuple as CAST(ROW(a, b) AS ROW(x VARCHAR, y VARCHAR)), and
/// CastFunction takes no ROW); a dereference of a row_constructor becomes the
/// field itself; a cast to the input's own type (a VARCHAR to VARCHAR cast,
/// which the failing-cast guard would otherwise count) disappears. Patch
/// 98-lambdas: a lambda's body is simplified the same way, and the simple
/// CASE of the SQL parser, case(s, v1, r1, ...), becomes the switch of
/// eq(s, v1) branches that Presto's planner gives.
/// Patch 129: arrays_overlap over a constructor and (e1, e2) IN (constant
/// rows) become the AST's equalities (rewriteSetMembership(), under
/// cudf.set_membership_rewrites_enabled).
core::TypedExprPtr simplifyForCudf(const core::TypedExprPtr& expr);

/// Patch 109b: the reason canExprRunOnGpu() keeps 'expr' on the CPU for a
/// try() in it: the text canBeEvaluatedByCudf() logs for the first try left in
/// the optimizeForCudf() tree ("CAST from VARCHAR to DATE may fail on a row",
/// "nested try: ...", "cudf.try_enabled=false", ...), or nullopt when that
/// tree holds no try: each try was simplified away and runs on the GPU as its
/// body. For the tests and the fallback diagnostics; 'queryCtx' and 'pool' as
/// for canExprRunOnGpu().
/// Patch 128: the texts of the new rules: "from_unixtime over an unbounded
/// argument may fail the batch past the cuDF unit range" (a DOUBLE argument
/// the interval analysis does not bound, in the microsecond and nanosecond
/// units), "from_unixtime with a zone may raise on a row", "from_unixtime
/// with a zone the GPU does not resolve may raise on a row", "from_unixtime
/// in a form the GPU does not evaluate may raise on a row", "from_base may
/// raise on a row" (the plain name left under a null-handling node, where
/// the lift did not rename it to try_from_base) and "from_base with a
/// non-constant radix may raise on a row"; "plus over BIGINT may overflow or
/// divide by zero on a row" and its siblings now name only an integer node
/// the interval analysis cannot bound (cudf.integer_range_analysis_enabled).
std::optional<std::string> firstTryFallbackReason(
    const core::TypedExprPtr& expr,
    core::QueryCtx* queryCtx,
    memory::MemoryPool* pool);

/// Patch 124: the first node of 'expr' (the bodies of its lambdas included)
/// that may raise on a row, named as the try fallback names it ("CAST from
/// VARCHAR to BIGINT may fail on a row", "divide over BIGINT may overflow or
/// divide by zero on a row", ...), or nullopt when every node is row-total:
/// in the Patch 121 whitelist, a TRY_CAST or a cast that cannot fail. The
/// admission rule of first_match_case (prestosql/FirstMatchCaseExpression.h),
/// whose conditions and branches run unmasked over every row: an evaluation
/// the CPU never makes must be unable to raise.
/// Patch 128: a BIGINT plus, minus, multiply, divide, mod, negate or abs the
/// interval analysis bounds counts as row-total (no overflow at the result
/// width, no divisor interval holding 0, no minimum divided or reduced by -1;
/// cudf.integer_range_analysis_enabled), as does from_unixtime where the
/// kernel cannot flag a row; both are exactly what an unmasked evaluation
/// over every row needs.
std::optional<std::string> rowTotalBlocker(const core::TypedExprPtr& expr);

/// Patch 124: rowTotalBlocker(expr) == nullopt.
bool isRowTotalExpr(const core::TypedExprPtr& expr);

/// Patch 145: true when 'expr' is an IN over a constant list that the
/// function evaluator runs as one set-membership kernel (InListFunction: a
/// VARCHAR or plain integer value over one input column and a list of at
/// least cudf.in_list_set_membership_min_size values, or with a NULL beside
/// its values). The AST and JIT evaluators decline such a node, so that it
/// reaches the function evaluator instead of becoming one equality and one
/// literal scalar per list value; under a larger AST or JIT tree it is
/// precomputed as a column.
bool isInListSetMembership(const core::TypedExprPtr& expr);

/// Plan-time GPU eligibility for a join filter: canExprRunOnGpu(), and no CAST
/// from VARCHAR. The GPU precomputes such a cast over every row of a side,
/// where the CPU casts only the pairs the join matches, so a string that spells
/// no value in a row the join never matches would fail only on the GPU. A
/// TRY_CAST gives NULL instead and is fine. With
/// CudfConfig::joinFilterVarcharCastEnabled the CAST is accepted, beside
/// another argument too, and the GPU raises on such a string where the CPU
/// would not; the other checks of canExprRunOnGpu() still apply.
bool canJoinFilterRunOnGpu(
    const core::TypedExprPtr& filter,
    core::QueryCtx* queryCtx,
    memory::MemoryPool* pool);

/// Returns true if 'expr' holds a CAST or TRY_CAST from VARCHAR; with
/// 'floatingPointOnly', one to REAL or DOUBLE.
bool containsCastFromVarchar(
    const core::TypedExprPtr& expr,
    bool floatingPointOnly);

/// Returns true if 'expr' holds a CAST or TRY_CAST from TIMESTAMP to VARCHAR.
bool containsTimestampToVarcharCast(const core::TypedExprPtr& expr);

/// Patch 131: returns true if 'expr' holds a CAST or TRY_CAST from a plain
/// DOUBLE to VARCHAR. Patch 131 (review): legacy_cast prints a DOUBLE through
/// folly::to<std::string> (then the same ".0" normalisation;
/// velox/type/Conversions.h), folly's shortest digits with its own
/// fixed/exponent windows, e.g. "10000000.0" where Presto prints "1.0E7", so
/// the GPU's Presto formatter must not serve such a session: the legacy_cast
/// gate keeps the cast on the CPU.
bool containsDoubleToVarcharCast(const core::TypedExprPtr& expr);

/// Extract the full field path from a field access / dereference chain.
/// Returns nullopt for non-field expressions.
std::optional<std::vector<std::string>> extractFieldPath(
    const core::TypedExprPtr& expr);

/// Return the set of top-level input field names referenced by the expression.
std::unordered_set<std::string> referencedInputFields(
    const core::TypedExprPtr& expr);

} // namespace facebook::velox::cudf_velox
