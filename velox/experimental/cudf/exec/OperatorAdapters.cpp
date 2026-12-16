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
#include "velox/experimental/cudf/connectors/hive/CudfHiveConnector.h"
#include "velox/experimental/cudf/connectors/hive/CudfTableScanSupport.h"
#include "velox/experimental/cudf/exec/CudfAggregation.h"
#include "velox/experimental/cudf/exec/CudfAssignUniqueId.h"
#include "velox/experimental/cudf/exec/CudfBatchConcat.h"
#include "velox/experimental/cudf/exec/CudfDistinct.h"
#include "velox/experimental/cudf/exec/CudfEnforceSingleRow.h"
#include "velox/experimental/cudf/exec/CudfFilterProject.h"
#include "velox/experimental/cudf/exec/CudfGroupId.h"
#include "velox/experimental/cudf/exec/CudfGroupby.h"
#include "velox/experimental/cudf/exec/CudfHashJoin.h"
#include "velox/experimental/cudf/exec/CudfLimit.h"
#include "velox/experimental/cudf/exec/CudfLocalMerge.h"
#include "velox/experimental/cudf/exec/CudfLocalPartition.h"
#include "velox/experimental/cudf/exec/CudfMarkDistinct.h"
#include "velox/experimental/cudf/exec/CudfNestedLoopJoin.h"
#include "velox/experimental/cudf/exec/CudfOrderBy.h"
#include "velox/experimental/cudf/exec/CudfPrestoOutput.h"
#include "velox/experimental/cudf/exec/CudfReduce.h"
#include "velox/experimental/cudf/exec/CudfTopN.h"
#include "velox/experimental/cudf/exec/CudfTopNRowNumber.h"
#include "velox/experimental/cudf/exec/CudfUnnest.h"
#include "velox/experimental/cudf/exec/CudfValues.h"
#include "velox/experimental/cudf/exec/CudfWindow.h"
#include "velox/experimental/cudf/exec/OperatorAdapters.h"
#include "velox/experimental/cudf/exec/Utilities.h"
#include "velox/experimental/cudf/exec/Validation.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"
#ifdef VELOX_ENABLE_UCX_EXCHANGE
#include "velox/experimental/ucx-exchange/UcxExchange.h"
#include "velox/experimental/ucx-exchange/UcxPartitionedOutput.h"
#endif

#include "velox/common/memory/Memory.h"
#include "velox/connectors/Connector.h"
#include "velox/connectors/ConnectorRegistry.h"
#include "velox/exec/AssignUniqueId.h"
#include "velox/exec/CallbackSink.h"
#include "velox/exec/EnforceSingleRow.h"
#include "velox/exec/FilterProject.h"
#include "velox/exec/GroupId.h"
#include "velox/exec/HashAggregation.h"
#include "velox/exec/HashBuild.h"
#include "velox/exec/HashProbe.h"
#include "velox/exec/Limit.h"
#include "velox/exec/LocalPartition.h"
#include "velox/exec/MarkDistinct.h"
#include "velox/exec/Merge.h"
#include "velox/exec/NestedLoopJoinBuild.h"
#include "velox/exec/NestedLoopJoinProbe.h"
#include "velox/exec/OrderBy.h"
#include "velox/exec/PartitionedOutput.h"
#include "velox/exec/StreamingAggregation.h"
#include "velox/exec/TableScan.h"
#include "velox/exec/TableWriter.h"
#include "velox/exec/Task.h"
#include "velox/exec/TopN.h"
#include "velox/exec/TopNRowNumber.h"
#include "velox/exec/Unnest.h"
#include "velox/exec/Values.h"
#include "velox/exec/Window.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"

#include <algorithm>

namespace facebook::velox::cudf_velox {

namespace {

bool containsCustomComparison(const TypePtr& type) {
  if (type->providesCustomComparison()) {
    return true;
  }
  for (size_t i = 0; i < type->size(); ++i) {
    if (containsCustomComparison(type->childAt(i))) {
      return true;
    }
  }
  return false;
}

bool containsCustomComparison(const core::TypedExprPtr& expression) {
  if (containsCustomComparison(expression->type())) {
    return true;
  }
  return std::any_of(
      expression->inputs().begin(),
      expression->inputs().end(),
      [](const auto& input) { return containsCustomComparison(input); });
}

// Patch 98-operators: whether the operator of 'node' may accept device
// batches, as ToCudf's skipGpuReplacement rule asks (see
// pipelineBeforeStaysOnCpu()). The adapters' canRunOnGPU() is not replayed
// here, so every operator with an adapter counts as one that may, which
// errs toward keeping a pipeline on the CPU. Patch 118: an Unnest takes
// device batches only when the Unnest adapter takes the node (registered
// under that name, enabled, and able to evaluate it); a declined one takes
// host batches, so the GPU resumes after it.
bool mayAcceptGpuInput(const core::PlanNode* node) {
  const auto* unnest = dynamic_cast<const core::UnnestNode*>(node);
  if (unnest == nullptr) {
    return true;
  }
  const auto& adapters = OperatorAdapterRegistry::getInstance().getAdapters();
  const bool registered =
      std::any_of(adapters.begin(), adapters.end(), [](const auto& adapter) {
        return adapter->name() == "Unnest";
      });
  if (!registered || !CudfConfig::getInstance().unnestEnabled) {
    return false;
  }
  std::string reason;
  return CudfUnnest::canRunOnGpu(*unnest, reason);
}

// Patch 98-operators: the node that heads the pipeline of its consumer: a leaf
// or a node whose sources exec::LocalPlanner runs in pipelines of their own
// (mustStartNewPipeline()). The build side of a join is such a pipeline too;
// the probe side (sources()[0]) continues the consumer's.
bool isPipelineHead(const core::PlanNode* node) {
  return node->sources().empty() ||
      dynamic_cast<const core::LocalPartitionNode*>(node) != nullptr ||
      dynamic_cast<const core::LocalMergeNode*>(node) != nullptr ||
      dynamic_cast<const core::MixedUnionNode*>(node) != nullptr ||
      dynamic_cast<const core::ExchangeNode*>(node) != nullptr ||
      dynamic_cast<const core::TableScanNode*>(node) != nullptr ||
      dynamic_cast<const core::ValuesNode*>(node) != nullptr;
}

// Patch 65: a TIMESTAMP WITH TIME ZONE column rides along as a payload (see
// isTypeHeldByCudf()); the operators that compare on one gate their keys with
// anyKeyIsTimestampWithTimeZone() below. Used by the LocalMerge pair
// (CallbackSink, LocalMerge); the joins and the LocalPartition pair replay
// ToCudf's rule instead (pipelineBeforeStaysOnCpu()).
bool subtreeHasUnsupportedType(const core::PlanNodePtr& root) {
  return core::PlanNode::findFirstNode(root.get(), [](const auto* node) {
           return !isRowTypeHeldByCudf(node->outputType());
         }) != nullptr;
}

// Patch 98-operators: whether ToCudf keeps the pipeline that produces
// 'source' on the CPU by the time it reaches the GPU-capable operator that
// consumes it (skipGpuReplacement in CompileState::compile()). That flag is
// set when a GPU-capable operator whose own output cuDF holds follows one
// whose output type cuDF cannot hold, and only then: after an operator without
// an adapter (Unnest) the GPU resumes with a CudfFromVelox when its output is
// held. The walk replays the rule over this pipeline alone, from 'source' down
// to the node that heads it (isPipelineHead()) and along the probe side of a
// join, whose build side is a pipeline of its own. Before, any node of the
// whole subtree with such a type kept the join or local exchange on the CPU,
// including a MAP projected for an UNNEST several operators upstream (G01290,
// 30 joins and 21 local exchanges of the telemetry set). A join or local
// exchange checks every source: its build and probe (or producer and consumer)
// operators are compiled in different drivers and must agree, and the flag of
// one pipeline is what the other cannot see.
bool pipelineBeforeStaysOnCpu(const core::PlanNodePtr& source) {
  // The consumer of 'source' (the join or partition operator) accepts device
  // batches, so an output it cannot hold sets the flag at the consumer.
  if (!isRowTypeHeldByCudf(source->outputType())) {
    return true;
  }
  // chain[i] consumes chain[i + 1].
  std::vector<const core::PlanNode*> chain;
  for (const auto* node = source.get(); node != nullptr;) {
    chain.push_back(node);
    if (isPipelineHead(node)) {
      break;
    }
    node = node->sources()[0].get();
  }
  for (size_t i = 0; i + 1 < chain.size(); ++i) {
    // ToCudf sets the flag at a consumer that accepts device batches, which
    // takes its own output type to be held (getOperatorProperties() zeroes
    // acceptsGpuInput otherwise): a FilterProject that keeps the MAP for an
    // Unnest further down stays on the CPU without setting it.
    if (!isRowTypeHeldByCudf(chain[i + 1]->outputType()) &&
        isRowTypeHeldByCudf(chain[i]->outputType()) &&
        mayAcceptGpuInput(chain[i])) {
      return true;
    }
  }
  return false;
}

bool anyPipelineBeforeStaysOnCpu(
    const std::vector<core::PlanNodePtr>& sources) {
  return std::any_of(sources.begin(), sources.end(), pipelineBeforeStaysOnCpu);
}

// Patch 65: whether a key the operator compares, groups or hashes by is a
// TIMESTAMP WITH TIME ZONE. The CPU compares those by the instant alone;
// cuDF would compare the packed value, zone included, so such an operator
// stays on the CPU. Partitioning is the exception: the GPU hash of a zoned
// timestamp is Velox's hash of its instant (see VeloxHashPartition).
bool anyKeyIsTimestampWithTimeZone(
    const std::vector<core::FieldAccessTypedExprPtr>& keys) {
  return std::any_of(keys.begin(), keys.end(), [](const auto& key) {
    return isTimestampWithTimeZoneType(key->type());
  });
}

} // namespace

bool OperatorAdapter::supportsOutputType(const RowTypePtr& outputType) const {
  return isRowTypeHeldByCudf(outputType);
}

/// OperatorAdapterRegistry Implementation
OperatorAdapterRegistry& OperatorAdapterRegistry::getInstance() {
  static OperatorAdapterRegistry instance;
  return instance;
}

void OperatorAdapterRegistry::registerAdapter(
    std::unique_ptr<OperatorAdapter> adapter) {
  adapters_.push_back(std::move(adapter));
}

void OperatorAdapterRegistry::registerAdapterFront(
    std::unique_ptr<OperatorAdapter> adapter) {
  adapters_.insert(adapters_.begin(), std::move(adapter));
}

const OperatorAdapter* OperatorAdapterRegistry::findAdapter(
    const exec::Operator* op) const {
  for (const auto& adapter : adapters_) {
    if (adapter->canHandle(op)) {
      return adapter.get();
    }
  }
  // Note: It is possible to have priority based adapter search.
  // But this is not implemented because it is not needed for now.
  return nullptr;
}

const std::vector<std::unique_ptr<OperatorAdapter>>&
OperatorAdapterRegistry::getAdapters() const {
  return adapters_;
}

void OperatorAdapterRegistry::clear() {
  adapters_.clear();
}

/// TableScanAdapter - Keeps original operator (produces GPU output)
class TableScanAdapter : public OperatorAdapter {
 public:
  TableScanAdapter() : OperatorAdapter("TableScan") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<exec::TableScan>();
  }

  bool canRunOnGPU(
      const exec::Operator* op,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx) const override {
    auto tableScanNode =
        std::dynamic_pointer_cast<const core::TableScanNode>(planNode);
    if (!tableScanNode) {
      LOG_FALLBACK(
          "TableScan planNode is not TableScanNode, PlanNode id: {}",
          planNode->id());
      return false;
    }
    auto const& connector = velox::connector::ConnectorRegistry::tryGet(
        tableScanNode->tableHandle()->connectorId());
    // Every cuDF connector (Hive, Delta, Iceberg) reports whether its reader
    // can produce the scan; other connectors have no cuDF reader.
    const auto scanSupport =
        std::dynamic_pointer_cast<const connector::hive::CudfTableScanSupport>(
            connector);
    if (scanSupport == nullptr) {
      LOG_FALLBACK(
          "TableScan connector has no cuDF reader, PlanNode id: {}",
          planNode->id());
      return false;
    }
    // Patch 42 / Patch 126: the session QueryConfig the cuDF Hive data source
    // folds and compiles its remaining filter with, whole.
    // OperatorCtx::createConnectorQueryCtx() hands the same QueryConfig to
    // createDataSource() (ConnectorQueryCtx::queryConfig()), so the
    // connector's answer there matches this one.
    if (const auto reason = scanSupport->unsupportedGpuScanReason(
            tableScanNode->tableHandle(),
            tableScanNode->assignments(),
            ctx->queryConfig())) {
      LOG_FALLBACK("{}, PlanNode id: {}", reason.value(), planNode->id());
      return false;
    }
    return true;
  }

  bool acceptsGpuInput() const override {
    return false;
  }

  bool producesGpuOutput() const override {
    return true;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& /*planNode*/,
      exec::DriverCtx* /*ctx*/,
      int32_t /*operatorId*/) const override {
    return {}; // Keep original operator
  }

  bool keepOperator() const override {
    return true;
  }
};

/// FilterProjectAdapter - Replaces with CudfFilterProject
class FilterProjectAdapter : public OperatorAdapter {
 public:
  FilterProjectAdapter() : OperatorAdapter("FilterProject") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<exec::FilterProject>();
  }

  bool canRunOnGPU(
      const exec::Operator* op,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx) const override {
    auto filterProjectOp = op->as<exec::FilterProject>();
    if (!filterProjectOp) {
      LOG_FALLBACK(
          "FilterProjectAdapter operator is not FilterProject, PlanNode id: {}",
          planNode->id());
      return false;
    }

    auto projectPlanNode =
        std::dynamic_pointer_cast<const core::ProjectNode>(planNode);
    auto filterNode = filterProjectOp->filterNode();

    auto* const queryCtx = ctx->task->queryCtx().get();
    auto* const pool = op->pool();

    // cuDF sizes an expression result from an input column. Over a
    // zero-column input there is nothing to evaluate against: only what folds
    // to a constant can run (patch 98-operators; before, a filter never did
    // and a projection had to be a scalar constant in the plan). Presto pins
    // the column of a WHERE clause to its literal and the projections over it
    // fold to constants, ARRAY[ROW(..)] among them (G00018, 81 queries);
    // CudfFilterProject keeps or drops the rows of a batch by the folded
    // filter and fills each constant to its row count. A FilterNode keeps its
    // input type, so the source of 'planNode' gives the input type of a fused
    // FilterProject too. Nothing else is checked: a constant needs no
    // evaluator.
    const auto& inputType = planNode->sources()[0]->outputType();
    if (inputType->size() == 0) {
      if (filterNode &&
          !optimizeForCudf(filterNode->filter(), queryCtx, pool)
               ->isConstantKind()) {
        LOG_FALLBACK(
            "FilterProject filter over a zero-column input, PlanNode id: {}",
            planNode->id());
        return false;
      }
      if (projectPlanNode &&
          !std::all_of(
              projectPlanNode->projections().begin(),
              projectPlanNode->projections().end(),
              [&](const auto& projection) {
                return isFillableConstantProjection(
                    optimizeForCudf(projection, queryCtx, pool));
              })) {
        LOG_FALLBACK(
            "FilterProject non-constant projection over a zero-column input, PlanNode id: {}",
            planNode->id());
        return false;
      }
      return true;
    }

    // Check filter separately. Patch 98-operators: conjunct by conjunct, as
    // CudfFilterProject evaluates a filter that raised (see
    // canFilterRunOnGpu()).
    if (filterNode) {
      if (!canFilterRunOnGpu(filterNode->filter(), queryCtx, pool)) {
        LOG_FALLBACK(
            "FilterProject filter cannot be evaluated by cuDF, PlanNode id: {}",
            planNode->id());
        return false;
      }
    }

    // Check projects separately
    if (projectPlanNode) {
      for (const auto& projection : projectPlanNode->projections()) {
        // Patch 72: a scalar constant (a cast of one folds to one) is filled
        // by CudfFilterProject itself; patch 98-operators: an ARRAY or ROW
        // constant too.
        if (isFillableConstantProjection(
                optimizeForCudf(projection, queryCtx, pool))) {
          continue;
        }
        if (!canExprRunOnGpu(projection, queryCtx, pool)) {
          LOG_FALLBACK(
              "FilterProject projections cannot be evaluated by cuDF, PlanNode id: {}",
              planNode->id());
          return false;
        }
      }
    }
    return true;
  }

  bool acceptsGpuInput() const override {
    return true;
  }

  bool producesGpuOutput() const override {
    return true;
  }

  /// A projection may give a TIMESTAMP WITH TIME ZONE, which cuDF holds as the
  /// packed INT64 of TimestampWithTimeZoneFunctions and CudfToVelox types
  /// back; canExprRunOnGpu() admits no other use of one. The column is a
  /// payload to CudfFilterProject alone: every operator that compares, hashes
  /// or sorts keeps its type gate, which a nested one never passes either.
  bool supportsOutputType(const RowTypePtr& outputType) const override {
    return std::all_of(
        outputType->children().begin(),
        outputType->children().end(),
        [](const TypePtr& type) {
          return isTypeSupportedByCudf(type) ||
              isTimestampWithTimeZoneType(type);
        });
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* op,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const override {
    auto filterProjectOp = op->as<exec::FilterProject>();
    auto projectPlanNode =
        std::dynamic_pointer_cast<const core::ProjectNode>(planNode);
    auto filterPlanNode = filterProjectOp->filterNode();

    std::vector<std::unique_ptr<exec::Operator>> result;
    result.push_back(
        std::make_unique<CudfFilterProject>(
            operatorId, ctx, filterPlanNode, projectPlanNode));
    return result;
  }
};

/// AggregationAdapter - Replaces with CudfGroupby, CudfDistinct, or CudfReduce
class AggregationAdapter : public OperatorAdapter {
 public:
  AggregationAdapter() : OperatorAdapter("Aggregation") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<exec::HashAggregation>() ||
        op->is<exec::StreamingAggregation>();
  }

  bool canRunOnGPU(
      const exec::Operator* op,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx) const override {
    if (!canHandle(op)) {
      LOG_FALLBACK(
          "Aggregation op is not HashAggregation or StreamingAggregation, PlanNode id: {}",
          planNode->id());
      return false;
    }

    auto aggregationPlanNode =
        std::dynamic_pointer_cast<const core::AggregationNode>(planNode);
    if (!aggregationPlanNode) {
      LOG_FALLBACK(
          "Aggregation planNode is not AggregationNode, PlanNode id: {}",
          planNode->id());
      return false;
    }

    bool canEvaluate = canBeEvaluatedByCudf(
        *aggregationPlanNode, ctx->task->queryCtx().get(), op->pool());
    if (!canEvaluate) {
      LOG_FALLBACK(
          "Aggregation aggregation cannot be evaluated by cuDF, PlanNode id: {}",
          planNode->id());
    }
    return canEvaluate;
  }

  bool acceptsGpuInput() const override {
    return true;
  }

  bool producesGpuOutput() const override {
    return true;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const override {
    auto aggregationPlanNode =
        std::dynamic_pointer_cast<const core::AggregationNode>(planNode);

    bool isGlobal = aggregationPlanNode->groupingKeys().empty();
    bool isDistinct = !isGlobal && aggregationPlanNode->aggregates().empty();

    std::vector<std::unique_ptr<exec::Operator>> result;
    // Patch 35: the final/single DISTINCT hash-partitions every batch itself
    // (patch 34); rebatching its input to the minimum batch size would only add
    // a copy of the whole input and double its device footprint.
    const auto step = aggregationPlanNode->step();
    const bool finalDistinct = isDistinct &&
        (step == core::AggregationNode::Step::kFinal ||
         step == core::AggregationNode::Step::kSingle);
    if (CudfConfig::getInstance().concatOptimizationEnabled && !finalDistinct) {
      result.push_back(
          std::make_unique<CudfBatchConcat>(
              operatorId, ctx, aggregationPlanNode));
    }
    if (isGlobal) {
      result.push_back(
          std::make_unique<CudfReduce>(operatorId, ctx, aggregationPlanNode));
    } else if (isDistinct) {
      result.push_back(
          std::make_unique<CudfDistinct>(operatorId, ctx, aggregationPlanNode));
    } else {
      result.push_back(
          std::make_unique<CudfGroupby>(operatorId, ctx, aggregationPlanNode));
    }
    return result;
  }
};

class CudfHashJoinBaseAdapter : public OperatorAdapter {
 public:
  using OperatorAdapter::OperatorAdapter;

  bool canRunOnGPU(
      const exec::Operator* op,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx) const override {
    if (!canHandle(op)) {
      LOG_FALLBACK(
          "HashJoin operator is not HashBuild or HashProbe, PlanNode id: {}",
          planNode->id());
      return false;
    }

    auto joinPlanNode =
        std::dynamic_pointer_cast<const core::HashJoinNode>(planNode);
    if (!joinPlanNode) {
      LOG_FALLBACK(
          "HashJoin planNode is not HashJoinNode, PlanNode id: {}",
          planNode->id());
      return false;
    }

    if (!CudfHashJoinProbe::isSupportedJoinType(joinPlanNode->joinType())) {
      LOG_FALLBACK(
          "HashJoin unsupported join type, PlanNode id: {}", planNode->id());
      return false;
    }

    // Disabling null-aware anti join with filter until we implement it right
    if (joinPlanNode->joinType() == core::JoinType::kAnti &&
        joinPlanNode->isNullAware() && joinPlanNode->filter()) {
      LOG_FALLBACK(
          "HashJoin null-aware anti join with filter not implemented, PlanNode id: {}",
          planNode->id());
      return false;
    }

    if (joinPlanNode->filter()) {
      if (!canJoinFilterRunOnGpu(
              joinPlanNode->filter(),
              ctx->task->queryCtx().get(),
              op->pool())) {
        LOG_FALLBACK(
            "HashJoin join filter cannot be evaluated by cuDF, PlanNode id: {}",
            planNode->id());
        return false;
      }
    }

    if (anyKeyIsTimestampWithTimeZone(joinPlanNode->leftKeys()) ||
        anyKeyIsTimestampWithTimeZone(joinPlanNode->rightKeys())) {
      LOG_FALLBACK(
          "HashJoin key of type TIMESTAMP WITH TIME ZONE compares by instant "
          "on the CPU, PlanNode id: {}",
          planNode->id());
      return false;
    }

    // Reject if the pipeline of either join source stays on the CPU for a
    // type cuDF cannot represent (patch 98-operators: that pipeline alone,
    // see pipelineBeforeStaysOnCpu(); before, any node of the subtree). The
    // probe and build pipelines are compiled independently by ToCudf, so one
    // side may reject GPU execution (e.g. due to unsupported types) while the
    // other does not. This check prevents a bridge mismatch where
    // CudfHashJoinProbe waits for a CudfHashJoinBridge that CudfHashJoinBuild
    // never populates because it stayed on CPU.
    if (anyPipelineBeforeStaysOnCpu(joinPlanNode->sources())) {
      LOG_FALLBACK(
          "HashJoin source has column types unsupported by cuDF, "
          "PlanNode id: {}",
          planNode->id());
      return false;
    }

    return true;
  }
};

/// HashJoinBuildAdapter - Replaces with CudfHashJoinBuild
class HashJoinBuildAdapter : public CudfHashJoinBaseAdapter {
 public:
  HashJoinBuildAdapter() : CudfHashJoinBaseAdapter("HashJoinBuild") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<exec::HashBuild>();
  }

  bool acceptsGpuInput() const override {
    return true;
  }

  bool producesGpuOutput() const override {
    return false;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const override {
    auto joinPlanNode =
        std::dynamic_pointer_cast<const core::HashJoinNode>(planNode);

    std::vector<std::unique_ptr<exec::Operator>> result;
    result.push_back(
        std::make_unique<CudfHashJoinBuild>(operatorId, ctx, joinPlanNode));
    return result;
  }
};

/// HashJoinProbeAdapter - Replaces with CudfHashJoinProbe
class HashJoinProbeAdapter : public CudfHashJoinBaseAdapter {
 public:
  HashJoinProbeAdapter() : CudfHashJoinBaseAdapter("HashJoinProbe") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<exec::HashProbe>();
  }

  bool acceptsGpuInput() const override {
    return true;
  }

  bool producesGpuOutput() const override {
    return true;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const override {
    auto joinPlanNode =
        std::dynamic_pointer_cast<const core::HashJoinNode>(planNode);

    std::vector<std::unique_ptr<exec::Operator>> result;
    if (CudfConfig::getInstance().concatOptimizationEnabled) {
      result.push_back(
          std::make_unique<CudfBatchConcat>(operatorId, ctx, joinPlanNode));
    }
    result.push_back(
        std::make_unique<CudfHashJoinProbe>(operatorId, ctx, joinPlanNode));
    return result;
  }
};

class CudfNestedLoopJoinBaseAdapter : public OperatorAdapter {
 public:
  using OperatorAdapter::OperatorAdapter;

  bool canRunOnGPU(
      const exec::Operator* op,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx) const override {
    if (!canHandle(op)) {
      return false;
    }

    auto joinPlanNode =
        std::dynamic_pointer_cast<const core::NestedLoopJoinNode>(planNode);
    if (!joinPlanNode) {
      LOG_FALLBACK(
          "NestedLoopJoin planNode is not NestedLoopJoinNode, PlanNode id: {}",
          planNode->id());
      return false;
    }

    if (!CudfNestedLoopJoinProbe::isSupportedJoinType(
            joinPlanNode->joinType())) {
      LOG_FALLBACK(
          "NestedLoopJoin unsupported join type: {}, PlanNode id: {}",
          static_cast<int>(joinPlanNode->joinType()),
          planNode->id());
      return false;
    }

    // Check if join condition can be evaluated on GPU
    if (joinPlanNode->joinCondition()) {
      if (containsCustomComparison(joinPlanNode->joinCondition())) {
        LOG_FALLBACK(
            "NestedLoopJoin condition has custom comparison semantics, "
            "PlanNode id: {}",
            planNode->id());
        return false;
      }
      if (!canJoinFilterRunOnGpu(
              joinPlanNode->joinCondition(),
              ctx->task->queryCtx().get(),
              op->pool())) {
        LOG_FALLBACK(
            "NestedLoopJoin filter cannot be evaluated by cuDF, PlanNode id: {}",
            planNode->id());
        return false;
      }
    }

    // Reject if the pipeline of either join source stays on the CPU for a
    // type cuDF cannot represent. See CudfHashJoinBaseAdapter::canRunOnGPU.
    if (anyPipelineBeforeStaysOnCpu(joinPlanNode->sources())) {
      LOG_FALLBACK(
          "NestedLoopJoin source has column types unsupported by cuDF, "
          "PlanNode id: {}",
          planNode->id());
      return false;
    }

    return true;
  }
};

/// NestedLoopJoinBuildAdapter - Replaces with CudfNestedLoopJoinBuild
class NestedLoopJoinBuildAdapter : public CudfNestedLoopJoinBaseAdapter {
 public:
  NestedLoopJoinBuildAdapter()
      : CudfNestedLoopJoinBaseAdapter("NestedLoopJoinBuild") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<exec::NestedLoopJoinBuild>();
  }

  bool acceptsGpuInput() const override {
    return true;
  }

  bool producesGpuOutput() const override {
    return false;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const override {
    auto joinPlanNode =
        std::dynamic_pointer_cast<const core::NestedLoopJoinNode>(planNode);

    std::vector<std::unique_ptr<exec::Operator>> result;
    result.push_back(
        std::make_unique<CudfNestedLoopJoinBuild>(
            operatorId, ctx, joinPlanNode));
    return result;
  }
};

/// NestedLoopJoinProbeAdapter - Replaces with CudfNestedLoopJoinProbe
class NestedLoopJoinProbeAdapter : public CudfNestedLoopJoinBaseAdapter {
 public:
  NestedLoopJoinProbeAdapter()
      : CudfNestedLoopJoinBaseAdapter("NestedLoopJoinProbe") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<exec::NestedLoopJoinProbe>();
  }

  bool acceptsGpuInput() const override {
    return true;
  }

  bool producesGpuOutput() const override {
    return true;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const override {
    auto joinPlanNode =
        std::dynamic_pointer_cast<const core::NestedLoopJoinNode>(planNode);

    std::vector<std::unique_ptr<exec::Operator>> result;
    result.push_back(
        std::make_unique<CudfNestedLoopJoinProbe>(
            operatorId, ctx, joinPlanNode));
    return result;
  }
};

/// OrderByAdapter - Replaces with CudfOrderBy
class OrderByAdapter : public OperatorAdapter {
 public:
  OrderByAdapter() : OperatorAdapter("OrderBy") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<exec::OrderBy>();
  }

  bool canRunOnGPU(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* /*ctx*/) const override {
    return std::dynamic_pointer_cast<const core::OrderByNode>(planNode) !=
        nullptr;
  }

  bool acceptsGpuInput() const override {
    return true;
  }

  bool producesGpuOutput() const override {
    return true;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const override {
    auto orderByPlanNode =
        std::dynamic_pointer_cast<const core::OrderByNode>(planNode);

    std::vector<std::unique_ptr<exec::Operator>> result;
    result.push_back(
        std::make_unique<CudfOrderBy>(operatorId, ctx, orderByPlanNode));
    return result;
  }
};

/// TopNAdapter - Replaces with CudfTopN
class TopNAdapter : public OperatorAdapter {
 public:
  TopNAdapter() : OperatorAdapter("TopN") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<exec::TopN>();
  }

  bool canRunOnGPU(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* /*ctx*/) const override {
    return std::dynamic_pointer_cast<const core::TopNNode>(planNode) != nullptr;
  }

  bool acceptsGpuInput() const override {
    return true;
  }

  bool producesGpuOutput() const override {
    return true;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const override {
    auto topNPlanNode =
        std::dynamic_pointer_cast<const core::TopNNode>(planNode);

    std::vector<std::unique_ptr<exec::Operator>> result;
    result.push_back(std::make_unique<CudfTopN>(operatorId, ctx, topNPlanNode));
    return result;
  }
};

/// TopNRowNumberAdapter - Replaces with CudfTopNRowNumber
class TopNRowNumberAdapter : public OperatorAdapter {
 public:
  TopNRowNumberAdapter() : OperatorAdapter("TopNRowNumber") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<exec::TopNRowNumber>();
  }

  bool canRunOnGPU(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* /*ctx*/) const override {
    auto node =
        std::dynamic_pointer_cast<const core::TopNRowNumberNode>(planNode);
    if (!node) {
      return false;
    }
    if (anyKeyIsTimestampWithTimeZone(node->partitionKeys())) {
      LOG_FALLBACK(
          "TopNRowNumber partition key of type TIMESTAMP WITH TIME ZONE "
          "compares by instant on the CPU, PlanNode id: {}",
          planNode->id());
      return false;
    }
    return CudfTopNRowNumber::canRunOnGPU(*node);
  }

  bool acceptsGpuInput() const override {
    return true;
  }

  bool producesGpuOutput() const override {
    return true;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const override {
    auto node =
        std::dynamic_pointer_cast<const core::TopNRowNumberNode>(planNode);
    std::vector<std::unique_ptr<exec::Operator>> result;
    result.push_back(
        std::make_unique<CudfTopNRowNumber>(operatorId, ctx, node));
    return result;
  }
};

/// LimitAdapter - Replaces with CudfLimit
class LimitAdapter : public OperatorAdapter {
 public:
  LimitAdapter() : OperatorAdapter("Limit") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<exec::Limit>();
  }

  bool canRunOnGPU(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* /*ctx*/) const override {
    return std::dynamic_pointer_cast<const core::LimitNode>(planNode) !=
        nullptr;
  }

  bool acceptsGpuInput() const override {
    return true;
  }

  bool producesGpuOutput() const override {
    return true;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const override {
    auto limitPlanNode =
        std::dynamic_pointer_cast<const core::LimitNode>(planNode);

    std::vector<std::unique_ptr<exec::Operator>> result;
    result.push_back(
        std::make_unique<CudfLimit>(operatorId, ctx, limitPlanNode));
    return result;
  }
};

/// Patch 118: UnnestAdapter - Replaces with CudfUnnest, which expands ARRAY
/// and MAP columns on the device (with ordinality; the marker column stays on
/// the CPU). Before, every UNNEST ran on the CPU with a device-to-host
/// conversion in front and a host-to-device one behind (745 of the 15,809
/// telemetry queries, 5,007 s of their pass-2 wall; the conversions cost far
/// more than the unnest).
class UnnestAdapter : public OperatorAdapter {
 public:
  UnnestAdapter() : OperatorAdapter("Unnest") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<exec::Unnest>();
  }

  bool canRunOnGPU(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* /*ctx*/) const override {
    auto node = std::dynamic_pointer_cast<const core::UnnestNode>(planNode);
    if (node == nullptr) {
      return false;
    }
    if (!CudfConfig::getInstance().unnestEnabled) {
      LOG_FALLBACK(
          "Unnest on the GPU is disabled (cudf.unnest_enabled=false), "
          "PlanNode id: {}",
          planNode->id());
      return false;
    }
    std::string reason;
    if (!CudfUnnest::canRunOnGpu(*node, reason)) {
      LOG_FALLBACK(
          "Unnest is not evaluated on the GPU: {}, PlanNode id: {}",
          reason,
          planNode->id());
      return false;
    }
    return true;
  }

  bool acceptsGpuInput() const override {
    return true;
  }

  bool producesGpuOutput() const override {
    return true;
  }

  // The CPU Unnest is always a valid form of the node: a declined node (a
  // MAP, a marker column, the knob off) keeps it, with CPU fallback
  // enabled or not, as before this adapter existed.
  bool allowsCpuOperator() const override {
    return true;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const override {
    auto unnestPlanNode =
        std::dynamic_pointer_cast<const core::UnnestNode>(planNode);
    std::vector<std::unique_ptr<exec::Operator>> result;
    result.push_back(
        std::make_unique<CudfUnnest>(operatorId, ctx, unnestPlanNode));
    return result;
  }
};

/// LocalPartitionAdapter - Conditionally replaces with CudfLocalPartition
class LocalPartitionAdapter : public OperatorAdapter {
 public:
  LocalPartitionAdapter() : OperatorAdapter("LocalPartition") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<exec::LocalPartition>();
  }

  bool canRunOnGPU(
      const exec::Operator* op,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* /*ctx*/) const override {
    auto localPartitionPlanNode =
        std::dynamic_pointer_cast<const core::LocalPartitionNode>(planNode);
    // Patch 98-operators: a producer pipeline that stays on the CPU keeps
    // every LocalPartition of the node on the CPU, and the LocalExchange
    // below reports host output (see pipelineBeforeStaysOnCpu()).
    bool canRun = canHandle(op) && localPartitionPlanNode &&
        CudfLocalPartition::shouldReplace(localPartitionPlanNode) &&
        !anyPipelineBeforeStaysOnCpu(localPartitionPlanNode->sources());
    if (!canRun) {
      LOG_FALLBACK(
          "LocalPartitionAdapter {}, PlanNode id: {}",
          !canHandle(op) ? "operator is not LocalPartition"
              : !localPartitionPlanNode
              ? "planNode is not LocalPartitionNode"
              : "partition spec or source types are unsupported by cuDF",
          planNode->id());
    }
    return canRun;
  }

  bool acceptsGpuInput() const override {
    return true;
  }

  bool producesGpuOutput() const override {
    return false;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const override {
    auto localPartitionPlanNode =
        std::dynamic_pointer_cast<const core::LocalPartitionNode>(planNode);

    std::vector<std::unique_ptr<exec::Operator>> result;
    result.push_back(
        std::make_unique<CudfLocalPartition>(
            operatorId, ctx, localPartitionPlanNode));
    return result;
  }

  bool keepOperator() const override {
    return false;
  }
};

/// LocalExchangeAdapter - Keeps original operator
class LocalExchangeAdapter : public OperatorAdapter {
 public:
  LocalExchangeAdapter() : OperatorAdapter("LocalExchange") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<exec::LocalExchange>();
  }

  // LocalExchange consumes whatever the producing pipeline enqueued, so it
  // only yields device-resident vectors when that pipeline's LocalPartition
  // was replaced by CudfLocalPartition. Both operators are built from the same
  // LocalPartitionNode, so the producer's predicate can be evaluated directly
  // here. Claiming GPU output unconditionally would suppress the CudfFromVelox
  // insertion in front of downstream GPU operators, which then receive host
  // RowVectors and fail on the CudfVector cast.
  //
  // Patch 125: when this returns true and the operator after the kept
  // LocalExchange is a GPU FilterProject or Unnest with no Limit later in the
  // pipeline, CompileState::compile() appends a CudfBatchConcat after the
  // kept operator, so that the consumer driver receives the pieces routed to
  // its queue as whole batches. The rule lives in compile(), not here: an
  // adapter does not know the next operator.
  bool canRunOnGPU(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* /*ctx*/) const override {
    auto localPartitionPlanNode =
        std::dynamic_pointer_cast<const core::LocalPartitionNode>(planNode);
    bool canRun = localPartitionPlanNode &&
        CudfLocalPartition::shouldReplace(localPartitionPlanNode) &&
        !anyPipelineBeforeStaysOnCpu(localPartitionPlanNode->sources());
    if (!canRun) {
      LOG_FALLBACK(
          "LocalExchangeAdapter {}, PlanNode id: {}",
          !localPartitionPlanNode
              ? "planNode is not LocalPartitionNode"
              : "partition spec or source types are unsupported by cuDF",
          planNode->id());
    }
    return canRun;
  }

  bool acceptsGpuInput() const override {
    return false;
  }

  bool producesGpuOutput() const override {
    return true;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& /*planNode*/,
      exec::DriverCtx* /*ctx*/,
      int32_t /*operatorId*/) const override {
    return {}; // Keep original operator
  }

  bool keepOperator() const override {
    return true;
  }
};

/// AssignUniqueIdAdapter - Replaces with CudfAssignUniqueId
class AssignUniqueIdAdapter : public OperatorAdapter {
 public:
  AssignUniqueIdAdapter() : OperatorAdapter("AssignUniqueId") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<exec::AssignUniqueId>();
  }

  bool canRunOnGPU(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* /*ctx*/) const override {
    return std::dynamic_pointer_cast<const core::AssignUniqueIdNode>(
               planNode) != nullptr;
  }

  bool acceptsGpuInput() const override {
    return true;
  }

  bool producesGpuOutput() const override {
    return true;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const override {
    auto assignUniqueIdPlanNode =
        std::dynamic_pointer_cast<const core::AssignUniqueIdNode>(planNode);

    std::vector<std::unique_ptr<exec::Operator>> result;
    result.push_back(
        std::make_unique<CudfAssignUniqueId>(
            operatorId,
            ctx,
            assignUniqueIdPlanNode,
            ctx->task->planFragment().taskUniqueId.value_or(
                assignUniqueIdPlanNode->taskUniqueId()),
            ctx->task->uniqueRowIdPool()));
    return result;
  }
};

/// ValuesAdapter - Keeps original operator
class ValuesAdapter : public OperatorAdapter {
 public:
  ValuesAdapter() : OperatorAdapter("Values") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<exec::Values>();
  }

  // Patch 80: the node's rows go out as device tables (CudfValues) when
  // every output type is one cuDF holds; otherwise the CPU operator stays and
  // a conversion follows it. Patch 98-operators: a TIMESTAMP WITH TIME ZONE
  // column is held as its packed INT64 (patch 65), through the same Arrow
  // bridge CudfFromVelox converts it with, so a Values node with one (ten
  // telemetry queries) goes out as device tables too.
  bool canRunOnGPU(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* /*ctx*/) const override {
    auto valuesNode =
        std::dynamic_pointer_cast<const core::ValuesNode>(planNode);
    if (!valuesNode) {
      LOG_FALLBACK(
          "Values planNode is not ValuesNode, PlanNode id: {}", planNode->id());
      return false;
    }
    for (const auto& type : valuesNode->outputType()->children()) {
      if (!isTypeHeldByCudf(type)) {
        LOG_FALLBACK(
            "Values output type {} not supported on cuDF, PlanNode id: {}",
            type->toString(),
            planNode->id());
        return false;
      }
    }
    return true;
  }

  bool acceptsGpuInput() const override {
    return false;
  }

  bool producesGpuOutput() const override {
    return true;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const override {
    auto valuesNode =
        std::dynamic_pointer_cast<const core::ValuesNode>(planNode);
    std::vector<std::unique_ptr<exec::Operator>> result;
    result.push_back(
        std::make_unique<CudfValues>(operatorId, ctx, valuesNode));
    return result;
  }
};

/// MarkDistinctAdapter - Replaces with CudfMarkDistinct
class MarkDistinctAdapter : public OperatorAdapter {
 public:
  MarkDistinctAdapter() : OperatorAdapter("MarkDistinct") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<exec::MarkDistinct>();
  }

  bool canRunOnGPU(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* /*ctx*/) const override {
    auto node =
        std::dynamic_pointer_cast<const core::MarkDistinctNode>(planNode);
    if (node != nullptr && anyKeyIsTimestampWithTimeZone(node->distinctKeys())) {
      LOG_FALLBACK(
          "MarkDistinct key of type TIMESTAMP WITH TIME ZONE compares by "
          "instant on the CPU, PlanNode id: {}",
          planNode->id());
      return false;
    }
    return node != nullptr;
  }

  bool acceptsGpuInput() const override {
    return true;
  }

  bool producesGpuOutput() const override {
    return true;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const override {
    auto markDistinctPlanNode =
        std::dynamic_pointer_cast<const core::MarkDistinctNode>(planNode);

    std::vector<std::unique_ptr<exec::Operator>> result;
    result.push_back(
        std::make_unique<CudfMarkDistinct>(
            operatorId, ctx, markDistinctPlanNode));
    return result;
  }
};

/// EnforceSingleRowAdapter - Replaces with CudfEnforceSingleRow
class EnforceSingleRowAdapter : public OperatorAdapter {
 public:
  EnforceSingleRowAdapter() : OperatorAdapter("EnforceSingleRow") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<exec::EnforceSingleRow>();
  }

  bool canRunOnGPU(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* /*ctx*/) const override {
    return std::dynamic_pointer_cast<const core::EnforceSingleRowNode>(
               planNode) != nullptr;
  }

  bool acceptsGpuInput() const override {
    return true;
  }

  bool producesGpuOutput() const override {
    return true;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const override {
    auto enforceSingleRowPlanNode =
        std::dynamic_pointer_cast<const core::EnforceSingleRowNode>(planNode);

    std::vector<std::unique_ptr<exec::Operator>> result;
    result.push_back(
        std::make_unique<CudfEnforceSingleRow>(
            operatorId, ctx, enforceSingleRowPlanNode));
    return result;
  }
};

/// CallbackSinkAdapter - Keeps original operator (accepts GPU input when part
/// of LocalMergeNode)
class CallbackSinkAdapter : public OperatorAdapter {
 public:
  CallbackSinkAdapter() : OperatorAdapter("CallbackSink") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<exec::CallbackSink>();
  }

  bool canRunOnGPU(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* /*ctx*/) const override {
    auto supported = planNode &&
        std::dynamic_pointer_cast<const core::LocalMergeNode>(planNode) !=
            nullptr &&
        !subtreeHasUnsupportedType(planNode);
    if (!supported) {
      LOG_FALLBACK(
          "CallbackSink operator not supported on cuDF, PlanNode id: {}",
          planNode ? planNode->id() : "null");
    }
    return supported;
  }

  bool acceptsGpuInput() const override {
    return true;
  }

  bool producesGpuOutput() const override {
    return false;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& /*planNode*/,
      exec::DriverCtx* /*ctx*/,
      int32_t /*operatorId*/) const override {
    return {}; // Keep original operator
  }

  bool keepOperator() const override {
    return true;
  }
};

/// LocalMergeAdapter - Replaces CPU LocalMerge with GPU CudfLocalMerge
class LocalMergeAdapter : public OperatorAdapter {
 public:
  LocalMergeAdapter() : OperatorAdapter("LocalMerge") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<exec::LocalMerge>();
  }

  bool canRunOnGPU(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* /*ctx*/) const override {
    return planNode &&
        std::dynamic_pointer_cast<const core::LocalMergeNode>(planNode) !=
        nullptr &&
        !subtreeHasUnsupportedType(planNode);
  }

  bool acceptsGpuInput() const override {
    return false;
  }

  bool producesGpuOutput() const override {
    return true;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* op,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const override {
    auto localMergePlanNode =
        std::dynamic_pointer_cast<const core::LocalMergeNode>(planNode);

    std::vector<std::unique_ptr<exec::Operator>> result;
    result.push_back(
        std::make_unique<CudfLocalMerge>(operatorId, ctx, localMergePlanNode));
    return result;
  }

  bool keepOperator() const override {
    return false;
  }
};

/// PartitionedOutputAdapter - Replaces a single-destination PartitionedOutput
/// with CudfPrestoOutput, which serializes Presto pages from the GPU table,
/// and (Patch 150) one partitioned by a hash or round-robin function, which
/// it partitions on the GPU as well; that one only behind an operator that
/// produces GPU batches, which CompileState::compile() sees to.
/// Declines, which keeps the CPU operator behind a CudfToVelox, for the
/// other partitioned, compressed and non-Presto outputs and for output
/// columns without a flat Presto encoding.
class PartitionedOutputAdapter : public OperatorAdapter {
 public:
  PartitionedOutputAdapter() : OperatorAdapter("PartitionedOutput") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<exec::PartitionedOutput>();
  }

  bool canRunOnGPU(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx) const override {
    auto node =
        std::dynamic_pointer_cast<const core::PartitionedOutputNode>(planNode);
    if (!node) {
      return false;
    }
    const auto& queryCtx = *ctx->task->queryCtx();
    const auto reason = CudfPrestoOutput::cpuFallbackReason(*node, queryCtx);
    if (!reason.has_value()) {
      return true;
    }
    // Turning the operator off is no unsupported operation.
    if (CudfPrestoOutput::isEnabled(queryCtx.queryConfig())) {
      LOG_FALLBACK(
          "PartitionedOutput {} stays on the CPU: {}", node->id(), *reason);
    }
    return false;
  }

  bool acceptsGpuInput() const override {
    return true;
  }

  bool producesGpuOutput() const override {
    // Terminal operator: getOutput() always returns nullptr, so no conversion
    // operator may be appended after it.
    return false;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* op,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const override {
    auto node =
        std::dynamic_pointer_cast<const core::PartitionedOutputNode>(planNode);
    const auto* output = op->as<exec::PartitionedOutput>();
    VELOX_CHECK_NOT_NULL(output);
    std::vector<std::unique_ptr<exec::Operator>> result;
    result.push_back(
        std::make_unique<CudfPrestoOutput>(
            operatorId,
            ctx,
            node,
            output->eagerFlush(),
            CudfPrestoOutput::bufferManagerFor(*node, *ctx->task->queryCtx())));
    return result;
  }

  /// A partitioned, compressed or non-Presto output has no GPU form, so the
  /// CPU operator is not a failed replacement.
  bool allowsCpuOperator() const override {
    return true;
  }
};

// WindowAdapter - Replaces with CudfWindow
class WindowAdapter : public OperatorAdapter {
 public:
  WindowAdapter() : OperatorAdapter("Window") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<exec::Window>();
  }

  bool canRunOnGPU(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* /*ctx*/) const override {
    auto windowNode =
        std::dynamic_pointer_cast<const core::WindowNode>(planNode);
    if (!windowNode) {
      return false;
    }
    if (anyKeyIsTimestampWithTimeZone(windowNode->partitionKeys())) {
      LOG_FALLBACK(
          "Window partition key of type TIMESTAMP WITH TIME ZONE compares by "
          "instant on the CPU, PlanNode id: {}",
          planNode->id());
      return false;
    }
    std::string reason;
    if (!CudfWindow::canRunOnGPU(*windowNode, &reason)) {
      LOG_FALLBACK(
          "{}, PlanNode id: {}",
          reason.empty() ? "unknown" : reason,
          planNode->id());
      return false;
    }
    return true;
  }

  bool acceptsGpuInput() const override {
    return true;
  }

  bool producesGpuOutput() const override {
    return true;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const override {
    auto windowPlanNode =
        std::dynamic_pointer_cast<const core::WindowNode>(planNode);

    std::vector<std::unique_ptr<exec::Operator>> result;
    result.push_back(
        std::make_unique<CudfWindow>(operatorId, ctx, windowPlanNode));
    return result;
  }
};

/// GroupIdAdapter - Replaces with CudfGroupId
class GroupIdAdapter : public OperatorAdapter {
 public:
  GroupIdAdapter() : OperatorAdapter("GroupId") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<exec::GroupId>();
  }

  bool canRunOnGPU(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* /*ctx*/) const override {
    return std::dynamic_pointer_cast<const core::GroupIdNode>(planNode) !=
        nullptr;
  }

  bool acceptsGpuInput() const override {
    return true;
  }

  bool producesGpuOutput() const override {
    return true;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const override {
    auto groupIdNode =
        std::dynamic_pointer_cast<const core::GroupIdNode>(planNode);
    VELOX_CHECK_NOT_NULL(groupIdNode);

    std::vector<std::unique_ptr<exec::Operator>> result;
    result.push_back(
        std::make_unique<CudfGroupId>(operatorId, ctx, groupIdNode));
    return result;
  }
};

#ifdef VELOX_ENABLE_UCX_EXCHANGE

/// UcxExchangeAdapter - Keeps the operator; describes its GPU capabilities and,
/// for a merge exchange, the sort that follows it.
///
/// UcxExchange itself is not a replacement produced here: it is built directly
/// by the exec::ExchangeTransportEntry registered under
/// core::TransportKind::kUcx, so by the time the cuDF driver adapter runs, the
/// operator already exists. Describing it here is what tells CompileState the
/// operator emits CudfVectors and is not a CPU operator, which keeps it from
/// being wrapped in conversion operators or reported as a failed replacement.
///
/// A core::MergeExchangeNode additionally needs a sort behind the exchange,
/// because UcxExchangeClient multiplexes every source into one queue and so
/// destroys the per-source orderings exec::MergeExchange relies on. That sort
/// is described here rather than built by the transport, so that
/// DriverFactory::replaceOperators splices it in and renumbers the driver's
/// operator ids -- one plan node, two operators, consecutive ids.
///
/// Patch 125: behind a plain exchange whose next operator is a GPU
/// FilterProject or Unnest, with no Limit later in the pipeline,
/// CompileState::compile() appends a CudfBatchConcat after the kept operator
/// the same way, so the projection receives the exchange's stream as whole
/// batches (one per consumer driver at the pinned targets) instead of one
/// batch per received page. The rule lives in compile(), not here: an adapter
/// does not know the next operator.
class UcxExchangeAdapter : public OperatorAdapter {
 public:
  UcxExchangeAdapter() : OperatorAdapter("UcxExchange") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<ucx_exchange::UcxExchange>();
  }

  bool canRunOnGPU(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& /*planNode*/,
      exec::DriverCtx* /*ctx*/) const override {
    return true;
  }

  bool acceptsGpuInput() const override {
    // A source operator; it has no upstream operator in its pipeline.
    return false;
  }

  bool producesGpuOutput() const override {
    return true;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx,
      int32_t operatorId) const override {
    // Inserted after the kept UcxExchange, not in place of it.
    const auto mergeExchangeNode =
        std::dynamic_pointer_cast<const core::MergeExchangeNode>(planNode);
    if (mergeExchangeNode == nullptr) {
      return {}; // A plain exchange needs no sort.
    }
    std::vector<std::unique_ptr<exec::Operator>> result;
    result.push_back(
        std::make_unique<CudfOrderBy>(operatorId, ctx, mergeExchangeNode));
    return result;
  }

  bool keepOperator() const override {
    return true;
  }
};

/// UcxPartitionedOutputAdapter - Keeps the operator; describes its GPU
/// capabilities.
///
/// The counterpart of UcxExchangeAdapter for the producer side: the operator
/// comes from the exec::OutputTransportEntry registered under
/// core::TransportKind::kUcx, and this adapter only tells CompileState that it
/// consumes CudfVectors and emits nothing.
class UcxPartitionedOutputAdapter : public OperatorAdapter {
 public:
  UcxPartitionedOutputAdapter() : OperatorAdapter("UcxPartitionedOutput") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<ucx_exchange::UcxPartitionedOutput>();
  }

  bool canRunOnGPU(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& /*planNode*/,
      exec::DriverCtx* /*ctx*/) const override {
    return true;
  }

  bool acceptsGpuInput() const override {
    return true;
  }

  bool requiresGpuInput() const override {
    // Built by the plan's transport, not by this adapter, and consumes only
    // CudfVector batches: ToCudf must convert in front of it whatever the
    // rest of the pipeline did.
    return true;
  }

  bool producesGpuOutput() const override {
    // Terminal operator: getOutput() always returns nullptr, so no conversion
    // operator may be appended after it.
    return false;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& /*planNode*/,
      exec::DriverCtx* /*ctx*/,
      int32_t /*operatorId*/) const override {
    return {}; // Keep original operator.
  }

  bool keepOperator() const override {
    return true;
  }
};

#endif // VELOX_ENABLE_UCX_EXCHANGE

/// TableWriterAdapter (patch 31) - keeps exec::TableWriter but lets it take
/// device-resident batches when the connector will write them with the cuDF
/// Parquet writer (CudfHiveConnector::canUseCudfDataSink). Without it ToCudf
/// inserts a CudfToVelox in front of the TableWriter and the CPU HiveDataSink
/// writes the file (Arrow Parquet + GZIP on one core per writer driver).
class TableWriterAdapter : public OperatorAdapter {
 public:
  TableWriterAdapter() : OperatorAdapter("TableWriter") {}

  bool canHandle(const exec::Operator* op) const override {
    return op->is<exec::TableWriter>();
  }

  bool canRunOnGPU(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& planNode,
      exec::DriverCtx* ctx) const override {
    auto tableWriteNode =
        std::dynamic_pointer_cast<const core::TableWriteNode>(planNode);
    if (tableWriteNode == nullptr) {
      LOG_FALLBACK(
          "TableWriter planNode is not TableWriteNode, PlanNode id: {}",
          planNode->id());
      return false;
    }
    // Column statistics and NOT NULL checks need host vectors.
    if (tableWriteNode->columnStatsSpec().has_value()) {
      LOG_FALLBACK(
          "TableWriter collects column statistics, PlanNode id: {}",
          planNode->id());
      return false;
    }
    if (!tableWriteNode->insertTableHandle()->notNullColumns().empty()) {
      LOG_FALLBACK(
          "TableWriter enforces NOT NULL constraints, PlanNode id: {}",
          planNode->id());
      return false;
    }
    // Patch 31e: the column order of the device batch does not matter; the
    // sink applies exec::TableWriter's input mapping (appendDeviceData).
    //
    // The connector instance exec::TableWriter itself resolves (a per-query
    // override first, then the global registry) decides, for the written
    // columns, whether the write goes to the cuDF Parquet writer.
    const auto& connectorId =
        tableWriteNode->insertTableHandle()->connectorId();
    auto connector = (ctx != nullptr && ctx->task != nullptr)
        ? velox::connector::ConnectorRegistry::tryGet(
              *ctx->task->queryCtx(), connectorId)
        : velox::connector::ConnectorRegistry::tryGet(connectorId);
    auto cudfHiveConnector =
        std::dynamic_pointer_cast<connector::hive::CudfHiveConnector>(
            connector);
    if (cudfHiveConnector == nullptr) {
      LOG_FALLBACK(
          "TableWriter connector is not CudfHiveConnector, PlanNode id: {}",
          planNode->id());
      return false;
    }
    if (!cudfHiveConnector->canUseCudfDataSink(
            tableWriteNode->insertTableHandle()->connectorInsertTableHandle(),
            tableWriteNode->columns())) {
      LOG_FALLBACK(
          "TableWriter write is not supported by the cuDF Parquet writer, PlanNode id: {}",
          planNode->id());
      return false;
    }
    return true;
  }

  bool acceptsGpuInput() const override {
    return true;
  }

  bool producesGpuOutput() const override {
    return false;
  }

  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator* /*op*/,
      const core::PlanNodePtr& /*planNode*/,
      exec::DriverCtx* /*ctx*/,
      int32_t /*operatorId*/) const override {
    return {};
  }

  bool keepOperator() const override {
    return true;
  }

  // Patch 31c: host batches (from CPU fallback operators) go to the writer
  // unchanged; CudfHiveDataSink converts them itself.
  bool acceptsHostInput() const override {
    return true;
  }
};

/// Registration Function
void registerAllOperatorAdapters() {
  auto& registry = OperatorAdapterRegistry::getInstance();

  // Clear any existing adapters
  registry.clear();

  // Register all adapters
  registry.registerAdapter(std::make_unique<TableScanAdapter>());
  registry.registerAdapter(std::make_unique<FilterProjectAdapter>());
  registry.registerAdapter(std::make_unique<AggregationAdapter>());
  registry.registerAdapter(std::make_unique<HashJoinBuildAdapter>());
  registry.registerAdapter(std::make_unique<HashJoinProbeAdapter>());
  registry.registerAdapter(std::make_unique<NestedLoopJoinBuildAdapter>());
  registry.registerAdapter(std::make_unique<NestedLoopJoinProbeAdapter>());
  registry.registerAdapter(std::make_unique<OrderByAdapter>());
  registry.registerAdapter(std::make_unique<TopNAdapter>());
  registry.registerAdapter(std::make_unique<TopNRowNumberAdapter>());
  registry.registerAdapter(std::make_unique<LimitAdapter>());
  registry.registerAdapter(std::make_unique<UnnestAdapter>());
  registry.registerAdapter(std::make_unique<LocalPartitionAdapter>());
  registry.registerAdapter(std::make_unique<LocalExchangeAdapter>());
  registry.registerAdapter(std::make_unique<LocalMergeAdapter>());
  registry.registerAdapter(std::make_unique<AssignUniqueIdAdapter>());
  registry.registerAdapter(std::make_unique<MarkDistinctAdapter>());
  registry.registerAdapter(std::make_unique<EnforceSingleRowAdapter>());
  registry.registerAdapter(std::make_unique<GroupIdAdapter>());
  registry.registerAdapter(std::make_unique<ValuesAdapter>());
  registry.registerAdapter(std::make_unique<CallbackSinkAdapter>());
  registry.registerAdapter(std::make_unique<PartitionedOutputAdapter>());
  registry.registerAdapter(std::make_unique<WindowAdapter>());
  registry.registerAdapter(std::make_unique<TableWriterAdapter>());
#ifdef VELOX_ENABLE_UCX_EXCHANGE
  registry.registerAdapter(std::make_unique<UcxExchangeAdapter>());
  registry.registerAdapter(std::make_unique<UcxPartitionedOutputAdapter>());
#endif
}

} // namespace facebook::velox::cudf_velox
