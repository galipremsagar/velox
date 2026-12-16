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
#include "velox/experimental/cudf/exec/CudfAggregation.h"
#include "velox/experimental/cudf/exec/CudfGroupby.h"
#include "velox/experimental/cudf/exec/CudfReduce.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"

#include "velox/core/Expressions.h"
#include "velox/exec/Aggregate.h"
#include "velox/exec/AggregateFunctionRegistry.h"
#include "velox/expression/SignatureBinder.h"

#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/traits.hpp>

#include <algorithm>
#include <limits>
#include <numeric>

namespace facebook::velox::cudf_velox {

bool isCountFunctionName(std::string_view kind) {
  auto prefix = CudfConfig::getInstance().functionNamePrefix;
  if (kind.rfind(prefix + "count", 0) != 0) {
    return false;
  }
  // Patch 68: count_if is a sum of a boolean, not a count.
  return kind.rfind(prefix + "count_if", 0) != 0;
}

CountInputKind getCountInputKind(
    const core::AggregationNode::Aggregate& aggregate,
    const VectorPtr& constant) {
  if (aggregate.call->inputs().empty()) {
    return CountInputKind::kCountAll;
  }
  if (constant != nullptr) {
    return constant->isNullAt(0) ? CountInputKind::kNullConstant
                                 : CountInputKind::kCountAll;
  }
  return CountInputKind::kColumn;
}

bool hasOnlyConstantArguments(const core::CallTypedExpr& call) {
  return !call.inputs().empty() &&
      std::all_of(
          call.inputs().begin(), call.inputs().end(), [](const auto& arg) {
            return dynamic_cast<const core::ConstantTypedExpr*>(arg.get()) !=
                nullptr;
          });
}

core::AggregationNode::Step getCompanionStep(
    std::string const& kind,
    core::AggregationNode::Step step) {
  if (kind.ends_with("_merge")) {
    return core::AggregationNode::Step::kIntermediate;
  }

  if (kind.ends_with("_partial")) {
    return core::AggregationNode::Step::kPartial;
  }

  // The format is count_merge_extract_BIGINT or count_merge_extract.
  if (kind.find("_merge_extract") != std::string::npos) {
    return core::AggregationNode::Step::kFinal;
  }

  return step;
}

// Patch 65: the aggregates that take a TIMESTAMP WITH TIME ZONE input as the
// packed INT64 the GPU holds it in (see canAggregationBeEvaluatedByRegistry).
bool isTimestampWithTimeZonePassThroughAggregate(const std::string& name) {
  for (const auto suffix : {"min", "max", "count"}) {
    if (name == suffix) {
      return true;
    }
    const std::string dotted = std::string(".") + suffix;
    if (name.size() > dotted.size() && name.ends_with(dotted)) {
      return true;
    }
  }
  return false;
}

std::string getOriginalName(const std::string& kind) {
  if (kind.ends_with("_merge")) {
    return kind.substr(0, kind.size() - std::string("_merge").size());
  }

  if (kind.ends_with("_partial")) {
    return kind.substr(0, kind.size() - std::string("_partial").size());
  }
  // The format is count_merge_extract_BIGINT or count_merge_extract.
  if (auto pos = kind.find("_merge_extract"); pos != std::string::npos) {
    return kind.substr(0, pos);
  }

  return kind;
}

bool aggregationSupportsMask(
    const std::string& aggregateName,
    const StepAwareAggregationRegistry& registry) {
  // Mask eligibility is declared at registration (see
  // maskSupportedAggregations(), populated per registry by the registration
  // functions in AggregationRegistry.cpp), so no aggregate names are
  // hardcoded here. getOriginalName strips the _partial/_merge companion
  // suffixes to the registered name before lookup.
  const auto& supported = maskSupportedAggregations(registry);
  return supported.count(getOriginalName(aggregateName)) > 0;
}

bool maskSupportedByCudf(
    const core::AggregationNode::Aggregate& aggregate,
    core::AggregationNode::Step step,
    const StepAwareAggregationRegistry& registry) {
  if (!aggregate.mask) {
    return true;
  }
  // Masks only apply to raw rows.
  const auto companionStep = getCompanionStep(aggregate.call->name(), step);
  if (!exec::isRawInput(companionStep)) {
    return false;
  }
  // Mask must be a plain boolean column reference (it is projected via
  // inputRowSchema->getChildIdx(mask->name())).
  if (aggregate.mask->type()->kind() != TypeKind::BOOLEAN ||
      aggregate.mask->kind() != core::ExprKind::kFieldAccess) {
    return false;
  }
  // Aggregates that ignore the mask must fall back to CPU rather than silently
  // produce an unmasked result.
  return aggregationSupportsMask(aggregate.call->name(), registry);
}

bool sortingKeysSupportedByCudf(
    const core::AggregationNode::Aggregate& aggregate) {
  if (aggregate.sortingKeys.empty()) {
    return true;
  }
  // A function the CPU registry does not know counts as order sensitive.
  const auto* entry =
      exec::getAggregateFunctionEntry(getOriginalName(aggregate.call->name()));
  return entry != nullptr && !entry->metadata.orderSensitive;
}

namespace {
bool isCompanionAggregateName(std::string const& kind) {
  return kind.ends_with("_merge") || kind.ends_with("_partial") ||
      kind.find("_merge_extract") != std::string::npos;
}

bool isSupportedZeroColumnAggregation(
    const core::AggregationNode& aggregationNode) {
  // Zero-column input: only global prefixed `count` aggregates (same as
  // createAggregator). No GROUP BY keys. Patch 79: also the global aggregation
  // with no aggregates at all (Aggregate[] => [], one row of no columns for a
  // non-empty input: the presence test Presto plans for EXISTS and scalar
  // subqueries; 42 of 500 sampled telemetry queries, 70k production runs a
  // day, kept it on the CPU with a conversion on both sides).
  return aggregationNode.groupingKeys().empty() &&
      std::all_of(
             aggregationNode.aggregates().begin(),
             aggregationNode.aggregates().end(),
             [](const auto& aggregate) {
               return isCountFunctionName(aggregate.call->name());
             });
}
} // namespace

bool hasCompanionAggregates(
    std::vector<core::AggregationNode::Aggregate> const& aggregates) {
  return std::any_of(aggregates.begin(), aggregates.end(), [](auto const& agg) {
    return isCompanionAggregateName(agg.call->name());
  });
}

std::unique_ptr<cudf::column> applyMask(
    cudf::column_view values,
    cudf::column_view mask,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  // copy_if_else(lhs, rhs, bool_mask): out[i] = (mask.valid(i) && mask[i]) ?
  // lhs[i] : rhs. A null mask element is treated as false, so mask-false and
  // mask-null both yield NULL (excluded) — matching Velox mask semantics.
  // make_default_constructed_scalar uses values.type() so decimal scale and
  // string/timestamp types are preserved.
  auto nullScalar =
      cudf::make_default_constructed_scalar(values.type(), stream, mr);
  nullScalar->set_valid_async(false, stream);
  return cudf::copy_if_else(values, *nullScalar, mask, stream, mr);
}

std::unique_ptr<cudf::column> materializeMaskedColumn(
    cudf::table_view const& input,
    uint32_t inputIndex,
    std::optional<uint32_t> maskIndex,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  if (!maskIndex.has_value()) {
    return nullptr;
  }
  return applyMask(
      input.column(inputIndex), input.column(*maskIndex), stream, mr);
}

std::unique_ptr<cudf::column> maskToValidityColumn(
    cudf::column_view mask,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  // bools_to_mask sets bit i iff mask[i] is true; a false or null entry clears
  // it. Using that bitmask as the column's validity makes COUNT_VALID over the
  // result count the mask-true rows. The data buffer is never read by
  // COUNT_VALID, so it is left uninitialized.
  auto [validity, nullCount] = cudf::bools_to_mask(mask, stream, mr);
  return std::make_unique<cudf::column>(
      cudf::data_type{cudf::type_id::BOOL8},
      mask.size(),
      rmm::device_buffer{static_cast<std::size_t>(mask.size()), stream, mr},
      std::move(*validity),
      nullCount);
}

std::vector<std::unique_ptr<cudf::column>> gatherAtArgIndex(
    cudf::table_view const& payload,
    cudf::column_view const& argIndex,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  VELOX_CHECK(
      argIndex.type().id() == cudf::type_id::INT32,
      "ARGMAX/ARGMIN results are INT32 row indices");
  VELOX_CHECK_EQ(argIndex.offset(), 0);
  // libcudf's own MIN/MAX-via-ARGMIN pattern: view the indices without their
  // null mask, since a nullable gather map is refused, and let the gather
  // nullify the sentinel -1 (negative indices are not wrapped).
  const cudf::column_view indices(
      cudf::data_type{cudf::type_id::INT32},
      argIndex.size(),
      argIndex.head(),
      /*null_mask=*/nullptr,
      /*null_count=*/0);
  auto gathered = cudf::gather(
      payload,
      indices,
      cudf::out_of_bounds_policy::NULLIFY,
      cudf::negative_index_policy::NOT_ALLOWED,
      stream,
      cudf::memory_resources{mr, get_temp_mr()});
  auto columns = gathered->release();
  if (argIndex.null_count() == 0) {
    return columns;
  }
  // A NULL index whose word is in range addresses a row the group skipped,
  // and the gather returned that row's value: AND the index validity into
  // every gathered column so the group's result is NULL.
  for (auto& column : columns) {
    std::vector<cudf::column_view> masked{column->view(), argIndex};
    auto [nullMask, nullCount] = cudf::bitmask_and(
        cudf::table_view{masked},
        stream,
        cudf::memory_resources{mr, get_temp_mr()});
    column->set_null_mask(std::move(nullMask), nullCount);
    // A list or struct set to NULL after the fact keeps its elements; cuDF
    // wants them gone.
    if (cudf::is_nested(column->type()) &&
        cudf::has_nonempty_nulls(column->view(), stream)) {
      column = cudf::purge_nonempty_nulls(column->view(), stream, mr);
    }
  }
  return columns;
}

std::unique_ptr<cudf::column> replaceNanCompareKeys(
    cudf::column_view const& compare,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  switch (compare.type().id()) {
    case cudf::type_id::FLOAT32: {
      cudf::numeric_scalar<float> infinity(
          std::numeric_limits<float>::infinity(),
          /*is_valid=*/true,
          stream,
          get_temp_mr());
      return cudf::replace_nans(compare, infinity, stream, mr);
    }
    case cudf::type_id::FLOAT64: {
      cudf::numeric_scalar<double> infinity(
          std::numeric_limits<double>::infinity(),
          /*is_valid=*/true,
          stream,
          get_temp_mr());
      return cudf::replace_nans(compare, infinity, stream, mr);
    }
    default:
      return nullptr;
  }
}

std::string aggregateInputTypeNames(const core::CallTypedExpr& call) {
  std::string names;
  for (const auto& input : call.inputs()) {
    if (!names.empty()) {
      names += ", ";
    }
    names += input->type()->toString();
  }
  return names;
}

std::vector<ResolvedAggregateInfo> resolveAggregateInfos(
    core::AggregationNode const& aggregationNode,
    core::AggregationNode::Step step,
    TypePtr const& outputType,
    std::vector<VectorPtr> const& constants,
    std::vector<std::vector<uint32_t>> const& inputIndices,
    std::vector<std::optional<uint32_t>> const& maskChannels) {
  const auto numKeys = aggregationNode.groupingKeys().size();

  std::vector<ResolvedAggregateInfo> params;
  params.reserve(aggregationNode.aggregates().size());
  for (size_t i = 0; i < aggregationNode.aggregates().size(); ++i) {
    auto const& aggregate = aggregationNode.aggregates()[i];
    auto const companionStep = getCompanionStep(aggregate.call->name(), step);
    const auto originalName = getOriginalName(aggregate.call->name());
    const auto resultType = exec::isPartialOutput(companionStep)
        ? exec::resolveIntermediateType(originalName, aggregate.rawInputTypes)
        : outputType->childAt(numKeys + i);
    const auto isDecimalAggregate = aggregate.rawInputTypes.size() == 1 &&
        aggregate.rawInputTypes[0]->isDecimal();

    // Masks apply only at raw-input steps; non-raw steps (kIntermediate/kFinal)
    // gate it off so maskIndex stays nullopt there.
    std::optional<uint32_t> maskIndex;
    if (exec::isRawInput(companionStep) && i < maskChannels.size()) {
      maskIndex = maskChannels[i];
    }

    // Patch 119: the channel builder's indices when given; otherwise the
    // aggregators run over the buffered states, grouping keys followed by one
    // state column per aggregate.
    std::vector<uint32_t> indices;
    if (i < inputIndices.size() && !inputIndices[i].empty()) {
      indices = inputIndices[i];
    } else {
      indices.push_back(static_cast<uint32_t>(numKeys + i));
    }

    params.emplace_back(
        companionStep,
        aggregate.call->name(),
        indices.front(),
        indices,
        constants[i],
        resultType,
        isCountFunctionName(aggregate.call->name())
            ? std::make_optional(getCountInputKind(aggregate, constants[i]))
            : std::nullopt,
        maskIndex,
        isDecimalAggregate);
  }
  return params;
}

AggregationInputChannels buildAggregationInputChannels(
    core::AggregationNode const& aggregationNode,
    exec::OperatorCtx const& operatorCtx,
    RowTypePtr const& inputRowSchema,
    std::vector<column_index_t> const& groupingKeyInputChannels) {
  AggregationInputChannels result;
  result.constants.resize(aggregationNode.aggregates().size());
  result.inputIndices.resize(aggregationNode.aggregates().size());
  result.channels.reserve(
      groupingKeyInputChannels.size() + aggregationNode.aggregates().size());
  result.channels.insert(
      result.channels.end(),
      groupingKeyInputChannels.begin(),
      groupingKeyInputChannels.end());

  const auto fallbackChannel =
      groupingKeyInputChannels.empty() ? 0 : groupingKeyInputChannels.front();

  for (auto i = 0; i < aggregationNode.aggregates().size(); ++i) {
    auto const& aggregate = aggregationNode.aggregates()[i];
    std::vector<column_index_t> aggInputs;
    for (auto const& arg : aggregate.call->inputs()) {
      if (auto const field =
              dynamic_cast<core::FieldAccessTypedExpr const*>(arg.get())) {
        aggInputs.push_back(inputRowSchema->getChildIdx(field->name()));
      } else if (
          auto constant =
              dynamic_cast<const core::ConstantTypedExpr*>(arg.get())) {
        result.constants[i] = constant->toConstantVector(operatorCtx.pool());
        aggInputs.push_back(fallbackChannel);
      } else {
        VELOX_NYI("Constants and lambdas not yet supported");
      }
    }

    if (aggInputs.empty()) {
      aggInputs.push_back(fallbackChannel);
    }
    // Patch 119: one constant is kept per aggregate, and it stands in for the
    // whole input; an aggregate of several inputs with a constant among them
    // is declined at validation (canAggregationBeEvaluatedByRegistry).
    VELOX_CHECK(
        aggInputs.size() == 1 || result.constants[i] == nullptr,
        "An aggregate of several inputs cannot take a constant: {}",
        aggregate.call->toString());

    VELOX_NYI_CHECK(
        !aggregate.distinct, "De-dup before aggregation is not yet supported");

    // Patch 119: every input gets a channel, in call order, so max_by(v, c)
    // sees its value and its compare key; the mask channels follow all of
    // them.
    for (const auto channel : aggInputs) {
      result.inputIndices[i].push_back(
          static_cast<uint32_t>(result.channels.size()));
      result.channels.push_back(channel);
    }
  }

  // Append a mask channel for each masked aggregate whose (companion) step is
  // raw input. Masks only apply to raw rows; final/intermediate carry none.
  // Position is independent of which raw step (kSingle/kPartial), so the
  // single-permutation table is correct for the streaming partial path too.
  result.maskChannels.assign(aggregationNode.aggregates().size(), std::nullopt);
  for (auto i = 0; i < aggregationNode.aggregates().size(); ++i) {
    auto const& aggregate = aggregationNode.aggregates()[i];
    if (aggregate.mask == nullptr) {
      continue;
    }
    if (!exec::isRawInput(
            getCompanionStep(aggregate.call->name(), aggregationNode.step()))) {
      continue;
    }
    result.maskChannels[i] = static_cast<uint32_t>(result.channels.size());
    result.channels.push_back(
        inputRowSchema->getChildIdx(aggregate.mask->name()));
  }

  return result;
}

RowTypePtr getBufferedResultType(core::AggregationNode const& aggregationNode) {
  const auto outputRowType = asRowType(aggregationNode.outputType());
  const auto numKeys = aggregationNode.groupingKeys().size();

  std::vector<std::string> names = outputRowType->names();
  std::vector<TypePtr> types = outputRowType->children();

  VELOX_CHECK_EQ(names.size(), types.size());
  VELOX_CHECK_GE(types.size(), numKeys + aggregationNode.aggregates().size());

  for (auto i = 0; i < aggregationNode.aggregates().size(); ++i) {
    auto const& aggregate = aggregationNode.aggregates()[i];
    const auto originalName = getOriginalName(aggregate.call->name());
    types[numKeys + i] =
        exec::resolveIntermediateType(originalName, aggregate.rawInputTypes);
  }

  return ROW(std::move(names), std::move(types));
}

bool hasFinalAggs(
    std::vector<core::AggregationNode::Aggregate> const& aggregates) {
  return std::any_of(aggregates.begin(), aggregates.end(), [](auto const& agg) {
    return agg.call->name().ends_with("_merge_extract");
  });
}

void setupGroupingKeyChannelProjections(
    const core::AggregationNode& aggregationNode,
    std::vector<column_index_t>& groupingKeyInputChannels,
    std::vector<column_index_t>& groupingKeyOutputChannels) {
  VELOX_CHECK(groupingKeyInputChannels.empty());
  VELOX_CHECK(groupingKeyOutputChannels.empty());

  auto const& inputType = aggregationNode.sources()[0]->outputType();
  auto const& groupingKeys = aggregationNode.groupingKeys();
  // The map from the grouping key output channel to the input channel.
  //
  // NOTE: grouping key output order is specified as 'groupingKeys' in
  // 'aggregationNode_'.
  std::vector<exec::IdentityProjection> groupingKeyProjections;
  groupingKeyProjections.reserve(groupingKeys.size());
  for (auto i = 0; i < groupingKeys.size(); ++i) {
    groupingKeyProjections.emplace_back(
        exec::exprToChannel(groupingKeys[i].get(), inputType), i);
  }

  groupingKeyInputChannels.reserve(groupingKeys.size());
  for (auto i = 0; i < groupingKeys.size(); ++i) {
    groupingKeyInputChannels.push_back(groupingKeyProjections[i].inputChannel);
  }

  groupingKeyOutputChannels.resize(groupingKeys.size());

  std::iota(
      groupingKeyOutputChannels.begin(), groupingKeyOutputChannels.end(), 0);
}

bool matchArgTypesAgainstSignatures(
    const std::vector<TypePtr>& argTypes,
    const std::vector<exec::FunctionSignaturePtr>& sigs) {
  const auto n = argTypes.size();
  for (const auto& sig : sigs) {
    std::vector<Coercion> coercions(n);
    exec::SignatureBinder binder(*sig, argTypes, TypeCoercer::defaults());
    if (!binder.tryBindWithCoercions(coercions)) {
      continue;
    }

    // For simplicity we skip checking for constant agruments, this may be added
    // in the future

    return true;
  }
  return false;
}

bool matchTypedCallAgainstSignatures(
    const core::CallTypedExpr& call,
    const std::vector<exec::FunctionSignaturePtr>& sigs) {
  std::vector<TypePtr> argTypes;
  argTypes.reserve(call.inputs().size());
  for (const auto& input : call.inputs()) {
    argTypes.push_back(input->type());
  }
  return matchArgTypesAgainstSignatures(argTypes, sigs);
}

// Patch 65: the signatures of min, max and count are written for the types
// cuDF compares; a TIMESTAMP WITH TIME ZONE input binds them as the BIGINT it
// is held as.
bool matchZonedTimestampCallAsBigint(
    const core::CallTypedExpr& call,
    const std::vector<exec::FunctionSignaturePtr>& sigs) {
  std::vector<TypePtr> argTypes;
  argTypes.reserve(call.inputs().size());
  for (const auto& input : call.inputs()) {
    argTypes.push_back(
        isTimestampWithTimeZoneType(input->type()) ? BIGINT() : input->type());
  }
  return matchArgTypesAgainstSignatures(argTypes, sigs);
}

bool canAggregationBeEvaluatedByRegistry(
    const StepAwareAggregationRegistry& registry,
    const core::CallTypedExpr& call,
    core::AggregationNode::Step step,
    const std::vector<TypePtr>& rawInputTypes,
    core::QueryCtx* queryCtx) {
  // Check against step-aware aggregation registry
  const auto companionStep = getCompanionStep(call.name(), step);
  const auto originalName = getOriginalName(call.name());
  auto funcIt = registry.find(originalName);
  if (funcIt == registry.end()) {
    return false;
  }

  auto stepIt = funcIt->second.find(companionStep);
  if (stepIt == funcIt->second.end()) {
    return false;
  }

  if (isCountFunctionName(call.name())) {
    return true;
  }

  if (hasOnlyConstantArguments(call)) {
    return false;
  }

  // Patch 119: an aggregate of several inputs with a constant among them stays
  // on the CPU: the channel builder keeps one constant per aggregate and puts
  // the first grouping key in the constant's place, and canExprRunOnGpu
  // accepts a bare constant, so this is the gate (max_by(x, 1), a constant
  // compare key, 9 telemetry queries).
  if (call.inputs().size() > 1 &&
      std::any_of(
          call.inputs().begin(), call.inputs().end(), [](const auto& arg) {
            return dynamic_cast<const core::ConstantTypedExpr*>(arg.get()) !=
                nullptr;
          })) {
    return false;
  }

  // Patch 119: max_by and min_by run on the GPU in their two-argument form
  // alone; the N-ary max_by(x, y, n) binds none of the signatures below, and
  // its raw input count says so at every step.
  const auto prefix = CudfConfig::getInstance().functionNamePrefix;
  const bool isMinMaxBy =
      originalName == prefix + "max_by" || originalName == prefix + "min_by";
  if (isMinMaxBy && !rawInputTypes.empty() && rawInputTypes.size() != 2) {
    return false;
  }

  // The aggregate reads each input as a cuDF value, so its type must be one
  // cuDF holds: a TIMESTAMP WITH TIME ZONE a GPU projection gives is a packed
  // INT64 whose comparison by instant only the CPU implements. Patch 65: min
  // and max are the exception, since the instant sits in the high bits of the
  // packed value (the zone in the low 12), so the packed order is the order of
  // the instants and the GPU returns the value the CPU returns, apart from the
  // zone it reports for two equal instants in different zones; count reads no
  // value.
  const bool zonedTimestampPassesThrough =
      isTimestampWithTimeZonePassThroughAggregate(originalName);
  for (const auto& input : call.inputs()) {
    if (!isTypeSupportedByCudf(input->type()) &&
        !(zonedTimestampPassesThrough &&
          isTimestampWithTimeZoneType(input->type()))) {
      return false;
    }
  }

  // Validate against step-specific signatures from registry. A type variable
  // in a signature binds any type, so the result must still be one cuDF holds.
  const bool hasZonedInput =
      std::any_of(call.inputs().begin(), call.inputs().end(), [](auto& in) {
        return isTimestampWithTimeZoneType(in->type());
      });
  const bool matches = zonedTimestampPassesThrough && hasZonedInput
      ? matchZonedTimestampCallAsBigint(call, stepIt->second)
      : matchTypedCallAgainstSignatures(call, stepIt->second);
  return matches &&
      (isTypeSupportedByCudf(call.type()) ||
       (zonedTimestampPassesThrough &&
        isTimestampWithTimeZoneType(call.type())));
}

bool canBeEvaluatedByCudf(
    const core::AggregationNode& aggregationNode,
    core::QueryCtx* queryCtx,
    memory::MemoryPool* pool) {
  const core::PlanNode* sourceNode = aggregationNode.sources().empty()
      ? nullptr
      : aggregationNode.sources()[0].get();

  if (sourceNode && sourceNode->outputType()->size() == 0 &&
      !isSupportedZeroColumnAggregation(aggregationNode)) {
    return false;
  }

  bool isGlobal = aggregationNode.groupingKeys().empty();
  bool isDistinct = !isGlobal && aggregationNode.aggregates().empty();

  if (isDistinct) {
    return canGroupingKeysBeEvaluatedByCudf(
        aggregationNode.groupingKeys(), sourceNode, queryCtx, pool);
  } else if (isGlobal) {
    return canReduceBeEvaluatedByCudf(aggregationNode, queryCtx, pool);
  } else {
    return canGroupbyBeEvaluatedByCudf(aggregationNode, queryCtx, pool);
  }
}

core::TypedExprPtr expandFieldReference(
    const core::TypedExprPtr& expr,
    const core::PlanNode* sourceNode) {
  // If this is a field reference and we have a source projection, expand it
  if (expr->kind() == core::ExprKind::kFieldAccess && sourceNode) {
    auto projectNode = dynamic_cast<const core::ProjectNode*>(sourceNode);
    if (projectNode) {
      auto fieldExpr =
          std::dynamic_pointer_cast<const core::FieldAccessTypedExpr>(expr);
      if (fieldExpr) {
        // Find the corresponding projection expression
        const auto& projections = projectNode->projections();
        const auto& names = projectNode->names();
        for (size_t i = 0; i < names.size(); ++i) {
          if (names[i] == fieldExpr->name()) {
            return projections[i];
          }
        }
      }
    }
  }
  return expr;
}

bool canGroupingKeysBeEvaluatedByCudf(
    const std::vector<core::FieldAccessTypedExprPtr>& groupingKeys,
    const core::PlanNode* sourceNode,
    core::QueryCtx* queryCtx,
    memory::MemoryPool* pool) {
  // Check grouping key expressions (with expansion)
  for (const auto& groupingKey : groupingKeys) {
    // Patch 65: a TIMESTAMP WITH TIME ZONE groups by its instant on the CPU;
    // cuDF would group by the packed value, zone included.
    if (isTimestampWithTimeZoneType(groupingKey->type())) {
      return false;
    }
    auto expandedKey = expandFieldReference(groupingKey, sourceNode);
    if (!canExprRunOnGpu(expandedKey, queryCtx, pool)) {
      return false;
    }
  }

  return true;
}

} // namespace facebook::velox::cudf_velox
