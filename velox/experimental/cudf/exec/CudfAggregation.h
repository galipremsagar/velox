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

#include "velox/experimental/cudf/exec/AggregationRegistry.h"
#include "velox/experimental/cudf/vector/CudfVector.h"

#include "velox/exec/Operator.h"
#include "velox/expression/FunctionSignature.h"

#include <cudf/copying.hpp>

#include <optional>
#include <string_view>

namespace facebook::velox::cudf_velox {

/// \brief Convert companion function to step for the aggregation function
///
/// Companion functions are functions that are registered in velox along with
/// their main aggregation functions. These are designed to always function
/// with a fixed `step`. This is to allow spark style planNodes where `step` is
/// the property of the aggregation function rather than the planNode.
/// Companion functions allow us to override the planNode's step and use
/// aggregations of different steps in the same planNode
/// If an agg function name contains companionStep keyword, may cause error, now
/// it does not exist.
core::AggregationNode::Step getCompanionStep(
    std::string const& kind,
    core::AggregationNode::Step step);

std::string getOriginalName(const std::string& kind);

/// Returns true if the cuDF aggregator of 'registry', the groupby or the
/// reduce registry, for 'aggregateName' honors a FILTER mask. Eligibility is
/// declared at registration (maskSupportedAggregations) rather than hardcoded
/// here. An aggregator that opts in excludes masked rows via null-injection
/// (or the validity column for count(*)/count(const)); one that ignores the
/// mask would silently produce an unmasked result, so callers must fall back
/// to CPU for it.
bool aggregationSupportsMask(
    const std::string& aggregateName,
    const StepAwareAggregationRegistry& registry);

/// Returns true if cuDF can honor 'aggregate's FILTER mask at 'step' on the
/// path of 'registry' (no mask is trivially true). The mask must sit at a
/// raw-input step, be a bare boolean field access, and target an aggregate in
/// aggregationSupportsMask for that registry. Shared by groupby and reduce
/// validation, so the two paths agree on the shape of a mask and differ only
/// in the aggregates their registries declare.
bool maskSupportedByCudf(
    const core::AggregationNode::Aggregate& aggregate,
    core::AggregationNode::Step step,
    const StepAwareAggregationRegistry& registry);

/// Returns true if cuDF can run 'aggregate' without the sort its ORDER BY asks
/// for: it has no sorting keys, or its function is not order sensitive, which
/// is when the CPU operator skips that sort as well. cuDF aggregates each group
/// in input order, so an order-sensitive aggregate with ORDER BY stays on the
/// CPU. Shared by groupby and reduce validation.
bool sortingKeysSupportedByCudf(
    const core::AggregationNode::Aggregate& aggregate);

enum class CountInputKind {
  kColumn,
  kCountAll,
  kNullConstant,
};

CountInputKind getCountInputKind(
    const core::AggregationNode::Aggregate& aggregate,
    const VectorPtr& constant);

// Resolved per-aggregate parameters shared by groupby and reduce aggregator
// construction.  Computed once by resolveAggregateInfo and consumed by the
// type-specific factory in each module.
struct ResolvedAggregateInfo {
  core::AggregationNode::Step companionStep;
  std::string kind;
  // Post-permutation index of the aggregate's first (for most aggregates,
  // only) input column.
  uint32_t inputIndex;
  // Patch 119: post-permutation index of every input column of the aggregate
  // in call order, inputIndex first. max_by and min_by have two at the
  // raw-input steps (the value and the compare key); every aggregate has one
  // at the intermediate and final steps, its state column.
  std::vector<uint32_t> inputIndices;
  VectorPtr constant;
  TypePtr resultType;
  std::optional<CountInputKind> countInputKind;
  // Post-permutation index of this aggregate's boolean mask column. Set only
  // for masked aggregates at raw-input steps; nullopt otherwise.
  std::optional<uint32_t> maskIndex;
  // True if the aggregate was declared on a decimal raw input in the plan.
  // Routing keys off the function family, not the physical batch type (which is
  // VARBINARY/STRING on intermediate and final steps).
  bool isDecimalAggregate;
};

// Parse aggregate inputs from the aggregation node and resolve companion steps,
// original names, and result types. Returns one entry per aggregate.
// 'inputIndices' carries the post-permutation index of every input column per
// aggregate (AggregationInputChannels::inputIndices) when the aggregators run
// over the permuted input; callers whose aggregators run over the buffered
// states (grouping keys followed by one state column per aggregate) pass an
// empty vector and the index of aggregate i is derived as numKeys + i.
// 'maskChannels' carries the post-permutation mask column index per aggregate
// (parallel to aggregationNode.aggregates()); resolved maskIndex is gated to
// raw-input steps only.
std::vector<ResolvedAggregateInfo> resolveAggregateInfos(
    core::AggregationNode const& aggregationNode,
    core::AggregationNode::Step step,
    TypePtr const& outputType,
    std::vector<VectorPtr> const& constants,
    std::vector<std::vector<uint32_t>> const& inputIndices,
    std::vector<std::optional<uint32_t>> const& maskChannels);

// Returns a copy of 'values' where rows with a false or null 'mask' entry are
// NULL (mask[i] ? values[i] : NULL). Both columns must have equal length.
// Used by groupby and reduce to honor per-aggregate masks via null-exclusion.
std::unique_ptr<cudf::column> applyMask(
    cudf::column_view values,
    cudf::column_view mask,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

// Materializes the masked raw-input value column for an aggregate: when
// 'maskIndex' is set, returns applyMask(values, mask); when it is unset,
// returns nullptr (callers then use input.column(inputIndex) directly). Returns
// the OWNING column so both callers manage its lifetime — groupby stores it in
// a member, reduce keeps it as a local through the reduce call. Shared by
// groupby and reduce so both materialize masked input the same way.
std::unique_ptr<cudf::column> materializeMaskedColumn(
    cudf::table_view const& input,
    uint32_t inputIndex,
    std::optional<uint32_t> maskIndex,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

// Returns a BOOL8 column whose validity is exactly "mask is true": a true entry
// is valid, a false or null entry is null. Counting valid entries (COUNT_VALID)
// over the result yields the number of mask-true rows, used for masked
// count(*)/count(const).
std::unique_ptr<cudf::column> maskToValidityColumn(
    cudf::column_view mask,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

// Patch 119: gathers the rows of 'payload' at the ARGMAX/ARGMIN result
// 'argIndex' (INT32, NULL for a group without a valid compare key) and returns
// one column per payload column, NULL where the index is NULL. cudf::gather
// takes no nullable map, and the word under a NULL index is the sentinel -1 or
// an in-range index of a row the group skipped (a null-key row), so the index
// validity is applied to every gathered column after the gather; a nested
// column then has the elements under its new NULLs purged.
std::vector<std::unique_ptr<cudf::column>> gatherAtArgIndex(
    cudf::table_view const& payload,
    cudf::column_view const& argIndex,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

// Patch 119: returns a copy of a REAL or DOUBLE compare column of max_by or
// min_by with its NaNs replaced by +Infinity, which orders them above every
// other key as the CPU function does but ties with a +Infinity key; nullptr
// for a column of any other type, which serves as it is.
std::unique_ptr<cudf::column> replaceNanCompareKeys(
    cudf::column_view const& compare,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

// The types of the inputs of 'call', comma separated, for fallback messages.
std::string aggregateInputTypeNames(const core::CallTypedExpr& call);

// Result of buildAggregationInputChannels: a channel permutation that places
// grouping keys first, followed by the aggregate input columns in aggregate
// order (every input of an aggregate, in call order), then one mask channel
// per masked raw-input aggregate; plus per-aggregate constants, input indices
// and mask indices.
struct AggregationInputChannels {
  std::vector<column_index_t> channels;
  std::vector<VectorPtr> constants;
  // Patch 119: per-aggregate post-permutation indices of its input columns,
  // in call order. Parallel to aggregationNode.aggregates().
  std::vector<std::vector<uint32_t>> inputIndices;
  // Per-aggregate post-permutation index of the mask column, or nullopt.
  // Parallel to aggregationNode.aggregates().
  std::vector<std::optional<uint32_t>> maskChannels;
};

// Build the input channel permutation for an aggregation node.  The returned
// channels vector contains grouping key channels first, then the channels of
// each aggregate's inputs (resolved from the aggregate's input expressions;
// one for most aggregates, two for max_by and min_by).  Constants are stored
// in the parallel constants vector (nullptr when the aggregate uses a column,
// non-null when it uses a constant; an aggregate of several inputs never has
// one, see canAggregationBeEvaluatedByRegistry).
AggregationInputChannels buildAggregationInputChannels(
    core::AggregationNode const& aggregationNode,
    exec::OperatorCtx const& operatorCtx,
    RowTypePtr const& inputRowSchema,
    std::vector<column_index_t> const& groupingKeyInputChannels);

bool isCountFunctionName(std::string_view kind);

bool hasOnlyConstantArguments(const core::CallTypedExpr& call);

// Returns true if the aggregation node contains companion aggregates
// (e.g. _merge, _partial, _merge_extract suffixes), which disables streaming.
bool hasCompanionAggregates(
    std::vector<core::AggregationNode::Aggregate> const& aggregates);

// Compute the intermediate ROW type used for buffered results in kFinal/kSingle
// streaming.  The key columns keep their original types but aggregate columns
// are replaced with the corresponding intermediate types.
RowTypePtr getBufferedResultType(core::AggregationNode const& aggregationNode);

bool hasFinalAggs(
    std::vector<core::AggregationNode::Aggregate> const& aggregates);

void setupGroupingKeyChannelProjections(
    const core::AggregationNode& aggregationNode,
    std::vector<column_index_t>& groupingKeyInputChannels,
    std::vector<column_index_t>& groupingKeyOutputChannels);

// Top-level validation: dispatches to groupby or reduce validation based on
// whether the aggregation node is global. `pool` is used to optimize checked
// expressions during eligibility, typically the operator's own pool.
bool canBeEvaluatedByCudf(
    const core::AggregationNode& aggregationNode,
    core::QueryCtx* queryCtx,
    memory::MemoryPool* pool);

// Utility functions shared by groupby and reduce validation.
core::TypedExprPtr expandFieldReference(
    const core::TypedExprPtr& expr,
    const core::PlanNode* sourceNode);

bool canGroupingKeysBeEvaluatedByCudf(
    const std::vector<core::FieldAccessTypedExprPtr>& groupingKeys,
    const core::PlanNode* sourceNode,
    core::QueryCtx* queryCtx,
    memory::MemoryPool* pool);

bool matchTypedCallAgainstSignatures(
    const core::CallTypedExpr& call,
    const std::vector<exec::FunctionSignaturePtr>& sigs);

// Validate a single aggregation call against a given registry.
bool canAggregationBeEvaluatedByRegistry(
    const StepAwareAggregationRegistry& registry,
    const core::CallTypedExpr& call,
    core::AggregationNode::Step step,
    const std::vector<TypePtr>& rawInputTypes,
    core::QueryCtx* queryCtx);

} // namespace facebook::velox::cudf_velox
