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
#include "velox/experimental/cudf/expression/prestosql/AotFunctionKernels.h"

#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace facebook::velox::cudf_velox::prestosql {

/// Patch 124: the name of the evaluator in the expression evaluator registry
/// and, behind the function prefix, of the call simplifyForCudf() emits for a
/// multi-branch searched CASE over row-total conditions.
inline constexpr const char* kFirstMatchCaseName = "first_match_case";

/// Patch 124: the summed bytes of the column-valued branches above which
/// eval() selects by one copy_if_else per column branch instead of one
/// concatenation of them with the constants and one gather (256 MB; a
/// constant until a measurement asks for a knob).
inline constexpr int64_t kFirstMatchConcatMaxBytes = int64_t{256} << 20;

/// Patch 124: the rows, summed over the column branches, below which eval()
/// does not read a bare input column's character count back from the device
/// for that bound. An owned branch and a branch that is a hoisted column are
/// measured on the host from their allocations; a bare input column of
/// strings is the one branch whose bytes only the device knows, and under
/// 2^18 rows it would need 1 KB or more per string to reach 256 MB, a shape
/// no telemetry column has, while the Patch 125 batch sizes the bound exists
/// for lie above it.
inline constexpr int64_t kFirstMatchByteBoundMinRows = int64_t{1} << 18;

/// Patch 124: the AND-terms of a condition: the operands of its top-level and
/// nodes, flattened recursively (the binary chains of the Velox parser and
/// the n-ary and of a planner alike); any other node is one term. A condition
/// is TRUE iff every term is valid and true, exactly and(...) IS TRUE.
void flattenFirstMatchTerms(
    const core::TypedExprPtr& condition,
    std::vector<core::TypedExprPtr>& terms);

/// Patch 124: why the inputs c1, r1, ..., cK, rK[, e] of a switch cannot run
/// as first_match_case, or nullopt when they can: two to
/// aot::kMaxFirstMatchBranches branches whose AND-terms number at most
/// aot::kMaxFirstMatchTerms, every condition BOOLEAN, not a constant and
/// row-total (no node of it may raise on any row, the Patch 121 whitelist),
/// every THEN and the ELSE of the result's type and either a constant with a
/// cuDF scalar (a typed NULL included) or row-total, and a result type that
/// has a constant table row (isLookupCaseValueType()). The rewrite logs the
/// reason under cudf.debug_enabled; canEvaluate() asks the same question.
std::optional<std::string> firstMatchCaseBlocker(
    const std::vector<core::TypedExprPtr>& inputs,
    const TypePtr& resultType);

/// Patch 124: first_match_case(c1, r1, ..., cK, rK[, e]), the form
/// simplifyForCudf() gives a searched CASE of two or more WHEN branches whose
/// conditions and column-valued branches are all row-total: the result is
/// r_i for the first i whose c_i is TRUE, else e, else NULL, as the CPU's
/// CaseExpr gives. The nested path (one SwitchFunction per branch) evaluated
/// each condition on the rows the earlier ones left, masking every input
/// column of the operator per level, negating and null-filling the condition
/// and selecting with copy_if_else: for the 17-branch REGEXP_LIKE chain of
/// G02463 164 libcudf calls per batch, 20 of them lower(x). The masks exist
/// to protect fail-fast kernels, which a row-total tree has none of, so this
/// evaluator computes every AND-term of every condition and every
/// column-valued branch once, unmasked, over the raw batch, hoisting each
/// call or cast subtree that occurs twice or more (structural identity, never
/// inside a lambda body) into a synthetic input column __fmc_cse<j>__ that
/// only this compiled tree sees. The constant THENs and ELSE go once, in
/// create(), into a (K + 1)-row device table whose row K holds the ELSE
/// constant or a NULL (an absent ELSE, a typed NULL, a column ELSE). A batch
/// is then one precompiled kernel writing a gather map (the first condition
/// whose terms are all valid and true, in WHEN order, K for none; a NULL term
/// is not true), one concatenation of the constants with the column branches
/// when there are any, and one gather: 28 calls for that chain, 18 of them
/// the distinct regex evaluations. No scalar takes part in a batch (cuDF
/// reads a scalar's validity on the host at every use); no bitmask_and,
/// bools_to_mask, NOT, replace_nulls or copy_if_else on the main path. When
/// the column branches exceed kFirstMatchConcatMaxBytes the kernel writes the
/// table row instead, the constants are gathered beside one BOOL8 flag per
/// column branch and the branches are merged one copy_if_else at a time;
/// their bytes are known on the host (cudf::column::alloc_size() of an owned
/// branch, or of the hoisted column a bare reference names), and only a bare
/// input column of strings is measured from the device, in a batch of
/// kFirstMatchByteBoundMinRows rows or more alone.
/// cudf.first_match_case_enabled=false restores the nested switches;
/// cudf.first_match_case_cse_enabled=false keeps the unmasked selection
/// without the hoisting, for the same-image attribution.
class FirstMatchCaseExpression : public CudfExpression {
 public:
  /// A first_match_case call firstMatchCaseBlocker() admits. Checked again
  /// here, not only in the rewrite, so that a hand-built node with a branch
  /// that may raise is refused rather than evaluated unmasked.
  static bool canEvaluate(const core::TypedExprPtr& expr);

  static std::shared_ptr<FirstMatchCaseExpression> create(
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

  /// Over the hoisted subexpressions, the terms and the column branches (the
  /// kernel has no error flag).
  void checkDeviceErrors(bool wait) override;

  /// The shape create() compiled, for the tests.
  int32_t numBranches() const {
    return numBranches_;
  }

  int32_t numTerms() const {
    return static_cast<int32_t>(terms_.size());
  }

  int32_t numColumnBranches() const {
    return static_cast<int32_t>(branches_.size());
  }

  size_t numHoisted() const {
    return hoisted_.size();
  }

  /// The hoisted column (its position among the hoisted) that column branch
  /// 'slot' is a bare reference to, -1 when it is an input column or a
  /// computed expression; eval() measures the former's owner on the host.
  int32_t hoistedColumnOfBranch(int32_t slot) const {
    return branchHoisted_.at(slot);
  }

  /// The byte bound of eval()'s concatenation, kFirstMatchConcatMaxBytes
  /// unless a test lowers it to force the merge path.
  static int64_t& concatMaxBytes();

 private:
  FirstMatchCaseExpression() = default;

  core::TypedExprPtr expr_;
  RowTypePtr inputRowSchema_;
  cudf::data_type resultType_{cudf::type_id::EMPTY};
  int32_t numBranches_{0};
  // The terms of condition i are terms_[termBegin_[i]] to
  // terms_[termBegin_[i + 1] - 1]; K + 1 entries.
  std::vector<int32_t> termBegin_;
  // Entry i < K: the row of the constants table for a constant THEN_i, or
  // -(slot + 1) for the column branch branches_[slot]; entry K the same for
  // the ELSE, row K (the ELSE constant or a NULL) when it is a constant or
  // absent.
  std::vector<int32_t> targets_;
  // The hoisted subexpressions in dependency order, each compiled against the
  // input schema extended by the columns hoisted before it; the terms and
  // the column branches against the schema extended by all of them.
  std::vector<std::shared_ptr<CudfExpression>> hoisted_;
  std::vector<std::shared_ptr<CudfExpression>> terms_;
  std::vector<std::shared_ptr<CudfExpression>> branches_;
  // Per column branch, the position among hoisted_ of the column it is a
  // bare reference to (substitute() turns a THEN that is itself a shared
  // subtree into one), -1 otherwise.
  std::vector<int32_t> branchHoisted_;
  // Column 0: K + 1 rows of the result type, the constant THENs in their
  // rows, NULL in a column branch's row, the ELSE constant or a NULL in row
  // K. Columns 1 to J: BOOL8, true in the row of column branch slot - 1
  // alone, the flags the merge path selects with.
  std::unique_ptr<cudf::table> constants_;
};

/// Registers the first_match_case evaluator at 'priority'. Called from
/// registerCudf() after the AST and JIT blocks: it claims the one call the
/// rewrite emits, which no other evaluator takes, and the registration lives
/// in the expression library so that the static-library link pulls this
/// object in, as registerConstantEvaluator() does.
void registerFirstMatchCaseEvaluator(int priority);

} // namespace facebook::velox::cudf_velox::prestosql
