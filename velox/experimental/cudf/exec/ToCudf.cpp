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
#include "velox/experimental/cudf/WxdGpuDefaults.h"
#include "velox/experimental/cudf/connectors/hive/CacheHostRegistration.h"
#include "velox/experimental/cudf/connectors/hive/CudfTableScanSupport.h"
#include "velox/experimental/cudf/connectors/hive/PinnedStagingArena.h"
#include "velox/experimental/cudf/exec/CudfBatchConcat.h"
#include "velox/experimental/cudf/exec/CudfConversion.h"
#include "velox/experimental/cudf/exec/CudfHashJoin.h"
#include "velox/experimental/cudf/exec/CudfNestedLoopJoin.h"
#include "velox/experimental/cudf/exec/CudfOperator.h"
#include "velox/experimental/cudf/exec/CudfPrestoExchange.h"
#include "velox/experimental/cudf/exec/GpuCapabilities.h"
#include "velox/experimental/cudf/exec/ExchangeStagingArena.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/StreamWait.h"
#include "velox/experimental/cudf/exec/OperatorAdapters.h"
#include "velox/experimental/cudf/exec/PrestoAggregateFunctions.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/AstExpression.h"
#include "velox/experimental/cudf/expression/ConstantExpression.h"
#include "velox/experimental/cudf/expression/LambdaFunctions.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"
#include "velox/experimental/cudf/expression/JitExpression.h"
#include "velox/experimental/cudf/expression/prestosql/FirstMatchCaseExpression.h"
#ifdef VELOX_ENABLE_UCX_EXCHANGE
#include "velox/experimental/ucx-exchange/UcxExchange.h"
#include "velox/experimental/ucx-exchange/UcxExchangeRegistration.h"
#endif

#include "folly/Conv.h"
#include "velox/common/base/Exceptions.h"
#include "velox/connectors/ConnectorRegistry.h"
#include "velox/exec/Task.h"
#include "velox/exec/FilterProject.h"
#include "velox/exec/Limit.h"
#include "velox/exec/LocalPartition.h"
#include "velox/exec/PartitionedOutput.h"
#include "velox/exec/Unnest.h"

#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <limits>
#include <unordered_set>

static const std::string kCudfAdapterName = "cuDF";

namespace facebook::velox::cudf_velox {

namespace {

template <class... Deriveds, class Base>
bool isAnyOf(const Base* p) {
  return ((dynamic_cast<const Deriveds*>(p) != nullptr) || ...);
}

// Patch 127 (R12): with the deferred-free fence on, the fence's and the
// scopes' process-wide counts are logged at every task completion, so the
// per-query reconciliation of the verdict (scripts/analyze_iter.py
// differences consecutive lines per worker) has a line per task; the
// unregisterCudf() line stays the process total.
class DeferredFreeFenceTaskListener : public exec::TaskListener {
 public:
  void onTaskCompletion(
      const std::string& /*taskUuid*/,
      const std::string& taskId,
      exec::TaskState state,
      std::exception_ptr /*error*/,
      exec::TaskStats /*stats*/) override {
    LOG(INFO) << "deferred-free fence task " << taskId << " "
              << exec::taskStateString(state) << ": "
              << cudf_velox::StreamFencedResource::processSummary();
  }
};

// The listener registerCudf() installs, unregistered by unregisterCudf().
std::shared_ptr<exec::TaskListener> deferredFreeFenceTaskListener;
// Patch 125: true when 'oper', built from 'planNode', is an exchange source
// whose device batches a CudfBatchConcat may gather for the operator behind
// it: a UcxExchange on a plain exchange node, or the kept exec::LocalExchange
// of a local partition. A merge exchange keeps its CudfOrderBy and the
// per-source slices the sort relies on; LocalMerge is another operator and is
// not matched. Whether the operator took the GPU path and emits device
// batches is the caller's check, from the cached operator properties.
bool isGpuExchangeSource(
    const exec::Operator* oper,
    const core::PlanNodePtr& planNode) {
  if (planNode->is<core::MergeExchangeNode>()) {
    return false;
  }
  if (oper->is<exec::LocalExchange>()) {
    return true;
  }
#ifdef VELOX_ENABLE_UCX_EXCHANGE
  return oper->is<ucx_exchange::UcxExchange>();
#else
  return false;
#endif
}

// Patch 125: true when the operator at 'nextIndex' is a FilterProject or an
// Unnest, the stateless per-batch operators whose cost is per call (an
// aggregation and a hash-join probe already get their own concat, OrderBy,
// TopN, Window and HashBuild accumulate themselves), and no Limit follows
// anywhere in the pipeline: CudfLimit is built from exec::Limit, so the host
// class suffices, and LocalPlanner::eagerFlush() exists for exactly those
// plans, which a concat would undo. 'operators' is the driver's original
// operator vector: the operators after 'nextIndex' - 1 are still the originals
// when the exchange at 'nextIndex' - 1 is processed, since replacements
// happen at lower indexes.
bool isExchangeBatchingConsumer(
    const std::vector<exec::Operator*>& operators,
    size_t nextIndex) {
  if (nextIndex >= operators.size()) {
    return false;
  }
  const auto* next = operators[nextIndex];
  if (!next->is<exec::FilterProject>() && !next->is<exec::Unnest>()) {
    return false;
  }
  return std::none_of(
      operators.begin() + nextIndex,
      operators.end(),
      [](const exec::Operator* op) { return op->is<exec::Limit>(); });
}

// Patch 148: the columns of the output of 'producer' in which a NULL makes a
// row dead for the hash join the rows feed, for the CudfFromVelox placed
// between the operators of 'producer' and 'consumer'. Empty when every row
// must be converted: the switches are off, the plan gives no such join (see
// findDeadNullJoinKeys()), or the operator behind the conversion is not the
// one the plan names as the consumer of the producer's rows, in which case
// the plan says nothing about where these rows go.
std::vector<column_index_t> deadNullKeyChannels(
    const exec::DriverCtx& ctx,
    const core::PlanNode& producer,
    const core::PlanNode& consumer) {
  const auto& config = CudfConfig::getInstance();
  if (!config.joinHostDropNullKeys) {
    return {};
  }
  auto keys =
      findDeadNullJoinKeys(ctx.task->planFragment().planNode, producer.id());
  if (!keys.has_value() || keys->consumerNodeId != consumer.id()) {
    return {};
  }
  if (keys->buildSide ? !config.joinBuildDropNullKeys
                      : !config.joinProbeDropNullKeys) {
    return {};
  }
  if (config.debugEnabled) {
    LOG(INFO) << "CudfFromVelox behind plan node " << producer.id()
              << " drops rows with a NULL key of the "
              << (keys->buildSide ? "build" : "probe") << " side of join "
              << keys->joinNodeId << " on the host: "
              << keys->keyChannels.size() << " key column(s)";
  }
  return std::move(keys->keyChannels);
}

} // namespace

core::PlanNodePtr CompileState::getPlanNode(const core::PlanNodeId& id) const {
  auto& nodes = driverFactory_.planNodes;
  auto it = std::find_if(nodes.cbegin(), nodes.cend(), [&id](const auto& node) {
    return node->id() == id;
  });
  if (it != nodes.end()) {
    return *it;
  }
  VELOX_CHECK(driverFactory_.consumerNode->id() == id);
  return driverFactory_.consumerNode;
}

core::PlanNodePtr CompileState::resolveOperatorPlanNode(
    const exec::Operator* op) const {
  const auto& id = op->planNodeId();
  if (!id.empty() && id != "N/A") {
    return getPlanNode(id);
  }
  return driverFactory_.consumerNode;
}

bool CompileState::compile(bool allowCpuFallback) {
  auto operators = driver_.operators();

  // Cache debug flag to avoid repeated getInstance() calls
  const bool debugEnabled = CudfConfig::getInstance().debugEnabled;

  // Cache "before" operator descriptions so we can print before/after together.
  std::vector<std::pair<int32_t, std::string>> beforeOperators;
  if (debugEnabled) {
    for (const auto& op : operators) {
      beforeOperators.emplace_back(op->operatorId(), op->toString());
    }
  }

  bool replacementsMade = false;
  auto ctx = driver_.driverCtx();

  // Use adapter registry for GPU Operator Replacement
  auto& registry = OperatorAdapterRegistry::getInstance();

  // Cached operator properties including adapter pointer.
  struct OperatorProperties : OperatorAdapter::Properties {
    const OperatorAdapter* adapter = nullptr;
    core::PlanNodePtr planNode;
  };

  auto getOperatorProperties = [&registry, this, ctx](
                                   const exec::Operator* op) {
    OperatorProperties props;
    auto adapter = registry.findAdapter(op);
    props.adapter = adapter;
    props.planNode = resolveOperatorPlanNode(op);
    if (adapter && props.planNode) {
      static_cast<OperatorAdapter::Properties&>(props) =
          adapter->properties(op, props.planNode, ctx);
    }
    if (isAnyOf<CudfOperator>(op)) {
      // CudfOperator is always fully GPU compatible
      // (runs on GPU, accepts GPU input, produces GPU output).
      props.canRunOnGPU = true;
      props.acceptsGpuInput = true;
      props.producesGpuOutput = true;
    }
    // Reject operators whose output types cannot be represented in cuDF;
    // an adapter may admit a type its operator carries as a payload.
    if (props.planNode &&
        !(adapter ? adapter->supportsOutputType(props.planNode->outputType())
                  : isRowTypeHeldByCudf(props.planNode->outputType()))) {
      props.canRunOnGPU = false;
      props.acceptsGpuInput = false;
      props.producesGpuOutput = false;
    }
    return props;
  };

  // caching operator properties
  std::vector<OperatorProperties> opProps(operators.size());
  std::transform(
      operators.begin(),
      operators.end(),
      opProps.begin(),
      getOperatorProperties);

  // Patch 150: an output partitioned across several destinations moves to
  // the GPU only behind an operator that hands it device batches. Behind a
  // CPU operator the pipeline has no device work, and CudfFromVelox would
  // copy every column to the device for the partition pass alone and make
  // the destinations follow from the converted values instead of the host
  // values. exec::PartitionedOutput stays there, as it does with
  // cudf.presto_output_partitioned_enabled off.
  for (size_t i = 1; i < opProps.size(); ++i) {
    if (!opProps[i].canRunOnGPU || opProps[i - 1].producesGpuOutput ||
        !operators[i]->is<exec::PartitionedOutput>()) {
      continue;
    }
    const auto* outputNode = dynamic_cast<const core::PartitionedOutputNode*>(
        opProps[i].planNode.get());
    if (outputNode != nullptr && outputNode->numPartitions() > 1) {
      opProps[i].canRunOnGPU = false;
      opProps[i].acceptsGpuInput = false;
      opProps[i].producesGpuOutput = false;
    }
  }

  // Patch 152: the exec::Exchange at the head of this pipeline hands its
  // Presto pages to a CudfPrestoExchange, which decodes them on the device,
  // when the operator behind it is one a CudfFromVelox would be placed in
  // front of (see below): the pair exec::Exchange + CudfFromVelox becomes one
  // operator. The exchange then counts as producing device batches, so that
  // no CudfFromVelox is placed behind it. With
  // cudf.presto_exchange_gpu_decode_enabled off nothing here changes.
  const bool decodesExchangePagesOnGpu = operators.size() > 1 &&
      opProps[0].planNode != nullptr && opProps[1].planNode != nullptr &&
      opProps[1].acceptsGpuInput && !opProps[1].acceptsHostInput &&
      !CudfPrestoExchange::cpuFallbackReason(
           *operators[0], opProps[0].planNode, ctx->queryConfig())
           .has_value();
  if (decodesExchangePagesOnGpu) {
    opProps[0].canRunOnGPU = true;
    opProps[0].producesGpuOutput = true;
  }

  int32_t operatorsOffset = 0;
  // When an operator's input types are unsupported by cuDF, all subsequent
  // operators in the pipeline must also stay on CPU.
  // TODO: This is conservative — once set, it never resets, so a later
  // operator whose inputs drop the unsupported column will still stay on CPU.
  // Resuming GPU once types are supported again requires coordinated backend
  // selection across joins and local exchanges.
  bool skipGpuReplacement = false;
  for (int32_t operatorIndex = 0; operatorIndex < operators.size();
       ++operatorIndex) {
    std::vector<std::unique_ptr<exec::Operator>> replaceOp;

    exec::Operator* oper = operators[operatorIndex];
    auto replacingOperatorIndex = operatorIndex + operatorsOffset;
    VELOX_CHECK(oper);
    const auto& thisOpProps =
        opProps[operatorIndex]; // cached operator properties

    // Once an operator kept the pipeline on the CPU (skipGpuReplacement), the
    // operators after it stay there whatever their cached properties say.
    const bool previousOperatorIsNotGpu = operatorIndex > 0 and
        (skipGpuReplacement or !opProps[operatorIndex - 1].producesGpuOutput);
    const bool nextOperatorIsNotGpu = (operatorIndex < operators.size() - 1) and
        !opProps[operatorIndex + 1].acceptsGpuInput;
    const bool isLastOperatorOfTask =
        driverFactory_.outputDriver and operatorIndex == operators.size() - 1;

    auto id = oper->operatorId();

    const auto& planNode = thisOpProps.planNode;

    // An operator that only takes device batches, built by the plan's
    // transport rather than by an adapter (UcxPartitionedOutput), has no CPU
    // form to stay on: it gets its conversion even after an earlier operator
    // kept the rest of the pipeline on the CPU, and the pipeline fails
    // clearly when the batches in front of it cannot be converted.
    const bool needsDeviceInput =
        thisOpProps.requiresGpuInput and previousOperatorIsNotGpu and planNode;
    if (needsDeviceInput) {
      VELOX_USER_CHECK(
          thisOpProps.acceptsGpuInput,
          "Operator {} takes only device batches, but cuDF cannot hold its output type: {}",
          oper->toString(),
          planNode->outputType()->toString());
    }
    if ((!skipGpuReplacement or needsDeviceInput) and
        previousOperatorIsNotGpu and thisOpProps.acceptsGpuInput and
        not thisOpProps.acceptsHostInput and planNode) {
      // Check that the previous operator's output types can be converted to
      // cuDF.  If not, skip both the CudfFromVelox insertion and the current
      // operator's GPU replacement so the whole pipeline stays on CPU.
      const auto& prevPlanNode = opProps[operatorIndex - 1].planNode;
      if (prevPlanNode && isRowTypeHeldByCudf(prevPlanNode->outputType())) {
        // CudfFromVelox converts the batches of the CPU operator before
        // 'oper', so it takes that operator's output type. That operator may
        // already have been replaced, so its plan node comes from 'opProps',
        // which was filled before any replacement.
        //
        // 'planNode' cannot provide the type: its output type is what 'oper'
        // produces, and its first source is not always the input of 'oper'.
        // For HashBuild, 'planNode' is the HashJoinNode, whose output type is
        // the join result and whose first source is the probe side. The
        // build-side batches come from the second source.
        replaceOp.push_back(
            std::make_unique<CudfFromVelox>(
                id,
                prevPlanNode->outputType(),
                ctx,
                planNode->id() + "-from-velox",
                deadNullKeyChannels(*ctx, *prevPlanNode, *planNode)));
      } else {
        VELOX_USER_CHECK(
            !needsDeviceInput,
            "Operator {} takes only device batches, but the operator before it produces a type cuDF cannot hold: {}",
            oper->toString(),
            prevPlanNode ? prevPlanNode->outputType()->toString()
                         : std::string("<unknown>"));
        skipGpuReplacement = true;
      }
    }
    if (not replaceOp.empty()) {
      // from-velox only, because need to inserted before current operator.
      operatorsOffset += replaceOp.size();
      [[maybe_unused]] auto replaced = driverFactory_.replaceOperators(
          driver_,
          replacingOperatorIndex,
          replacingOperatorIndex,
          std::move(replaceOp));
      replacingOperatorIndex = operatorIndex + operatorsOffset;
      replaceOp.clear();
      replacementsMade = true;
    }

    // Use adapter registry to handle operator replacement
    auto keepOperator = 1; // Default: keep original
    const auto& adapter = thisOpProps.adapter;
    bool isPureCpuOperator = true;

    if (adapter) {
      keepOperator = adapter->keepOperator();
      const bool canUseGpuPath =
          planNode && thisOpProps.canRunOnGPU && !skipGpuReplacement;
      if (canUseGpuPath) {
        // canRunOnGPU() controls whether createReplacements() is called;
        // keepOperator() determines whether returned operators replace or
        // follow the original.
        auto replacements =
            adapter->createReplacements(oper, planNode, ctx, id);
        // A replacing adapter must produce an operator. Check before appending
        // an output conversion, which could make the result appear non-empty.
        VELOX_CHECK(
            keepOperator != 0 || !replacements.empty(),
            "Adapter replaced an operator with nothing: {}",
            adapter->name());
        for (auto& r : replacements) {
          replaceOp.push_back(std::move(r));
        }
      }

      // A kept operator is valid with or without appended operators, and so
      // is a declined operator that its adapter allows on the CPU.
      isPureCpuOperator = !canUseGpuPath && !adapter->allowsCpuOperator();
    } else {
      // special case for CudfOperator
      if (isAnyOf<CudfOperator>(oper)) {
        isPureCpuOperator = false;
      } else {
        // CPU operator without adapter
        isPureCpuOperator = true;
      }
    }

    // Patch 152: see decodesExchangePagesOnGpu. The CudfPrestoExchange takes
    // the exchange client over from the exec::Exchange it replaces, and the
    // join keys whose NULL rows the CudfFromVelox it stands in for would
    // have dropped (Patch 148).
    if (operatorIndex == 0 && decodesExchangePagesOnGpu) {
      replaceOp.push_back(
          CudfPrestoExchange::replace(
              *oper->as<exec::Exchange>(),
              id,
              ctx,
              std::dynamic_pointer_cast<const core::ExchangeNode>(planNode),
              deadNullKeyChannels(*ctx, *planNode, *opProps[1].planNode)));
      keepOperator = 0;
      isPureCpuOperator = false;
    }

    // Patch 125: a GPU projection fed by an exchange receives the stream as
    // whole batches. Behind a kept exchange source that took the GPU path
    // (for a LocalExchange only when its LocalPartition became a
    // CudfLocalPartition and no producing pipeline stayed on the CPU, so host
    // RowVectors never reach the concat), whose next operator is a
    // FilterProject or Unnest that takes device batches (a declined one, such
    // as a projection with a try the GPU keeps, gets no concat and keeps its
    // CudfToVelox), with no Limit later in the pipeline, a CudfBatchConcat is
    // appended after the kept operator, exactly as CudfOrderBy follows a
    // merge exchange. The Driver keeps pulling the exchange while the
    // concat's needsInput() is true, parks on the exchange's future when
    // nothing is queued and calls noMoreInput() on the concat when the
    // exchange isFinished(), so the projection sees one batch per driver at
    // the pinned targets instead of one per received page. The CudfToVelox
    // branch below cannot fire in the same iteration: the next operator
    // accepts GPU input here. The exchange-fed concat reports under the
    // exchange's (or the local partition's) plan node id; the three
    // insertion sites share cudf.concat_optimization_enabled.
    const auto& cudfConfig = CudfConfig::getInstance();
    const bool exchangeBatchConcat = planNode && thisOpProps.canRunOnGPU &&
        !skipGpuReplacement && thisOpProps.producesGpuOutput &&
        static_cast<size_t>(operatorIndex) + 1 < operators.size() &&
        opProps[operatorIndex + 1].acceptsGpuInput &&
        isGpuExchangeSource(oper, planNode) &&
        isExchangeBatchingConsumer(
            operators, static_cast<size_t>(operatorIndex) + 1) &&
        cudfConfig.concatOptimizationEnabled &&
        cudfConfig.exchangeBatchConcatEnabled;
    if (exchangeBatchConcat) {
      replaceOp.push_back(
          std::make_unique<CudfBatchConcat>(
              id,
              ctx,
              planNode->outputType(),
              planNode->id(),
              /*exchangeFed=*/true));
    }

    // Patch 151: a cuDF table scan whose data source reads small splits on
    // the CPU hands their rows on as host batches when the operator behind
    // the TableScan takes them (cudf.hive.small-split-cpu-read-coalesce; the
    // operator registers for them, see ScanHostBatchConsumers). That operator
    // is placed here, behind the kept TableScan: the CudfToVelox when the
    // scan's rows go straight to a CPU operator, which then gets the host
    // batches as they are, otherwise a CudfFromVelox that merges them and
    // copies each merged batch to the device once. Both report under the
    // scan's plan node. 'operators' still holds the originals behind the
    // scan (see isExchangeBatchingConsumer()), by which resolveScanRowsUse()
    // tells how many rows the CudfFromVelox may hold back.
    std::optional<ScanHostBatches> scanHostBatches;
    if (planNode && thisOpProps.canRunOnGPU && thisOpProps.producesGpuOutput &&
        !skipGpuReplacement) {
      scanHostBatches = resolveScanHostBatches(*ctx, planNode);
    }
    if (thisOpProps.producesGpuOutput and !skipGpuReplacement and
        (nextOperatorIsNotGpu or isLastOperatorOfTask) and planNode) {
      if (scanHostBatches.has_value()) {
        replaceOp.push_back(
            std::make_unique<CudfToVelox>(
                id,
                planNode->outputType(),
                ctx,
                planNode->id() + "-to-velox",
                scanHostBatches.value()));
      } else {
        replaceOp.push_back(
            std::make_unique<CudfToVelox>(
                id, planNode->outputType(), ctx, planNode->id() + "-to-velox"));
      }
    } else if (scanHostBatches.has_value()) {
      replaceOp.push_back(
          std::make_unique<CudfFromVelox>(
              id,
              planNode->outputType(),
              ctx,
              planNode->id() + "-from-velox",
              scanHostBatches.value(),
              resolveScanRowsUse(
                  *ctx, operators, static_cast<size_t>(operatorIndex))));
    }

    if (debugEnabled) {
      LOG(INFO) << "Operator: ID " << oper->operatorId() << ": "
                << oper->toString() << ", keepOperator = " << keepOperator
                << ", isPureCpuOperator = " << isPureCpuOperator
                << ", replaceOp.size() = " << replaceOp.size()
                << ", previousOperatorIsNotGpu = " << previousOperatorIsNotGpu
                << ", nextOperatorIsNotGpu = " << nextOperatorIsNotGpu
                << ", isLastOperatorOfTask = " << isLastOperatorOfTask
                << ", canRunOnGPU[" << operatorIndex
                << "] = " << thisOpProps.canRunOnGPU << ", acceptsGpuInput["
                << operatorIndex << "] = " << thisOpProps.acceptsGpuInput
                << ", producesGpuOutput[" << operatorIndex
                << "] = " << thisOpProps.producesGpuOutput
                << ", planNode = " << bool(planNode)
                << ", exchangeBatchConcat = " << exchangeBatchConcat;
    }
    if (isPureCpuOperator) {
      LOG(WARNING) << "Replacement with cuDF operator failed. "
                   << (allowCpuFallback ? "Falling back to CPU execution"
                                        : "No fallback allowed");
      LOG(WARNING) << "Replacement Failed Operator: " << oper->toString();
      LOG(WARNING) << "Replacement Failed PlanNode: "
                   << (planNode ? planNode->toString(true, false) : "null");
    }
    if (!allowCpuFallback) {
      // condition is if GPU replacement success or if CPU operators itself is
      // GPU compatible. or if specific CPU operator is allowed even when
      // fallback is disabled.
      VELOX_CHECK(!isPureCpuOperator, "Replacement with cuDF operator failed");
    }

    if (not replaceOp.empty()) {
      // ReplaceOp, to-velox.
      operatorsOffset += replaceOp.size() - 1 + keepOperator;
      [[maybe_unused]] auto replaced = driverFactory_.replaceOperators(
          driver_,
          replacingOperatorIndex + keepOperator,
          replacingOperatorIndex + 1,
          std::move(replaceOp));
      replacementsMade = true;
    }
  }

  if (debugEnabled) {
    // Print before/after together for easy comparison.
    LOG(INFO) << "Operators " << "before adapting for cuDF"
              << ": count [" << beforeOperators.size() << "]";
    for (const auto& [id, desc] : beforeOperators) {
      LOG(INFO) << "  Operator: ID " << id << ": " << desc;
    }
    LOG(INFO) << "allowCpuFallback = " << allowCpuFallback;

    operators = driver_.operators();
    LOG(INFO) << "Operators " << "after adapting for cuDF"
              << ": count [" << operators.size() << "]";
    for (const auto& op : operators) {
      LOG(INFO) << "  Operator: ID " << op->operatorId() << ": "
                << op->toString();
    }
  }

  return replacementsMade;
}

namespace {

// Tells the connector of the table scan that starts the pipeline of 'factory'
// about the filter the plan applies directly to the scan's rows, when there
// is one. The connector may leave out data in which no row can pass that
// filter (the key sketches of the cuDF Hive connector); the filter itself
// stays where it is. Runs before the driver does, so before the scan creates
// a data source.
void noteFilterAboveScan(
    const exec::DriverFactory& factory,
    const exec::Driver& driver) {
  const auto& nodes = factory.planNodes;
  if (nodes.size() < 2) {
    return;
  }
  const auto* scan = dynamic_cast<const core::TableScanNode*>(nodes[0].get());
  const auto* filter = dynamic_cast<const core::FilterNode*>(nodes[1].get());
  if (scan == nullptr || filter == nullptr || filter->sources().size() != 1 ||
      filter->sources()[0].get() != scan) {
    return;
  }
  const auto& connectorId = scan->tableHandle()->connectorId();
  const auto& task = driver.driverCtx()->task;
  // The connector the scan operator creates its data sources with.
  const auto scanSupport =
      std::dynamic_pointer_cast<const connector::hive::CudfTableScanSupport>(
          velox::connector::ConnectorRegistry::tryGet(
              *task->queryCtx(), connectorId));
  if (scanSupport == nullptr) {
    return;
  }
  scanSupport->noteFilterAboveScan(
      *scan,
      *filter,
      task,
      task->taskId(),
      task->queryCtx()->connectorSessionProperties(connectorId));
}

} // namespace

struct CudfDriverAdapter {
  // Call operator needed by DriverAdapter
  bool operator()(const exec::DriverFactory& factory, exec::Driver& driver) {
    noteFilterAboveScan(factory, driver);
    const auto& queryConfig = driver.driverCtx()->queryConfig();
    const auto allowCpuFallback = queryConfig.get<bool>(
        CudfConfig::kCudfAllowCpuFallback,
        CudfConfig::getInstance().allowCpuFallback);
    if (!queryConfig.get<bool>(
            CudfConfig::kCudfEnabled, CudfConfig::getInstance().enabled) &&
        allowCpuFallback) {
      return false;
    }
    auto state = CompileState(factory, driver);
    return state.compile(allowCpuFallback);
  }
};

static bool isCudfRegistered = false;

bool cudfIsRegistered() {
  return isCudfRegistered;
}

namespace {

// Patch 99-failover: the cudf.memory_resource modes whose every allocation is
// managed memory already; a failover to managed memory adds nothing to them.
bool allocatesManagedMemory(std::string_view mode) {
  return mode.rfind("managed", 0) == 0 ||
      mode.rfind("prefetch_managed", 0) == 0;
}

// Patch 99d: cap the device allocations of a resource stack at
// cudf.device_memory_limit_percent of the device's memory (see CudfConfig.h).
// Below the managed failover, so the cap is what makes a request fall over
// while the device still has headroom for streams and kernel launches.
cuda::mr::any_resource<cuda::mr::device_accessible> withDeviceMemoryLimit(
    cuda::mr::any_resource<cuda::mr::device_accessible> base,
    const char* what) {
  const auto percent = CudfConfig::getInstance().deviceMemoryLimitPercent;
  if (percent <= 0) {
    return base;
  }
  std::size_t freeBytes = 0;
  std::size_t totalBytes = 0;
  if (cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess ||
      totalBytes == 0) {
    LOG(WARNING) << "cudf.device_memory_limit_percent=" << percent
                 << " not applied to the " << what
                 << " resource: the device memory size cannot be read";
    return base;
  }
  const std::size_t limitBytes =
      totalBytes / 100 * static_cast<std::size_t>(percent);
  LOG(INFO) << "cudf.device_memory_limit_percent=" << percent << ": the "
            << what << " resource's device allocations are capped at "
            << (limitBytes >> 20) << " MiB of " << (totalBytes >> 20)
            << " MiB";
  return rmm::mr::limiting_resource_adaptor(std::move(base), limitBytes);
}

// Patch 99-failover: the failover's options from the config.
cudf_velox::ManagedFailoverResource::Options managedFailoverOptions() {
  const auto& config = CudfConfig::getInstance();
  cudf_velox::ManagedFailoverResource::Options options;
  options.waitMs = config.managedFailoverWaitMs;
  options.immediateBytes = config.managedFailoverImmediateBytes;
  options.maxBytes = config.managedFailoverMaxBytes;
  options.preferDevice = config.managedFailoverPreferredLocation == "device";
  options.directBytes = config.managedFailoverDirectBytes; // Patch 99e
  return options;
}

} // namespace

int32_t loadAwareDriverLimit(
    int32_t normalLimit,
    int32_t idleLimit,
    int32_t idleQueries,
    int32_t numQueries) {
  if (idleLimit > 0 && numQueries <= idleQueries) {
    return idleLimit;
  }
  return normalLimit;
}

namespace {

// True for the operators whose result depends on every row of a key reaching
// the same driver.
bool isKeyedLocalExchangeConsumer(const core::PlanNode& node) {
  if (const auto* aggregation =
          dynamic_cast<const core::AggregationNode*>(&node)) {
    return !aggregation->groupingKeys().empty() &&
        (aggregation->step() == core::AggregationNode::Step::kFinal ||
         aggregation->step() == core::AggregationNode::Step::kSingle);
  }
  return dynamic_cast<const core::TopNRowNumberNode*>(&node) != nullptr ||
      dynamic_cast<const core::WindowNode*>(&node) != nullptr ||
      dynamic_cast<const core::RowNumberNode*>(&node) != nullptr ||
      dynamic_cast<const core::MarkDistinctNode*>(&node) != nullptr;
}

// True when the rows of 'node' come from a repartitioning local exchange
// through filters and projections only.
bool isFedByLocalRepartition(const core::PlanNode& node) {
  const core::PlanNode* current = &node;
  while (current->sources().size() == 1 && current->sources()[0] != nullptr) {
    current = current->sources()[0].get();
    if (const auto* localPartition =
            dynamic_cast<const core::LocalPartitionNode*>(current)) {
      return localPartition->type() ==
          core::LocalPartitionNode::Type::kRepartition;
    }
    if (dynamic_cast<const core::ProjectNode*>(current) == nullptr &&
        dynamic_cast<const core::FilterNode*>(current) == nullptr) {
      return false;
    }
  }
  return false;
}

// Patch 170: the driver limit chosen for a plan, kept per thread.
// LocalPlanner::plan() runs the inspect hook of the cuDF driver adapter and
// then asks for the limit of each pipeline on the same thread, and
// Operator::maxDrivers() is given a plan node, not the task.
struct PlannedDriverLimit {
  // The root of the plan the limit was chosen for. Empty when no limit was
  // chosen, expired once that plan is gone.
  std::weak_ptr<const core::PlanNode> root;
  // The nodes of that plan. While 'root' is alive no node of another plan
  // can be at one of these addresses.
  std::unordered_set<const core::PlanNode*> nodes;
  // The limit of every pipeline of that plan; 0 = no limit.
  int32_t limit{0};
};

thread_local PlannedDriverLimit plannedDriverLimit;

// Patch 170: the inspect hook of the cuDF driver adapter. Chooses the limit
// once per LocalPlanner::plan() call, so all pipelines of a task get the same
// limit whatever starts or ends on the worker meanwhile. Drops the earlier
// choice of this thread first, also when
// cudf.max_drivers_per_pipeline_idle is off.
void chooseDriverLimit(const core::PlanFragment& planFragment) {
  auto& planned = plannedDriverLimit;
  planned.root.reset();
  const auto& config = CudfConfig::getInstance();
  if (config.maxDriversPerPipelineIdle <= 0 ||
      planFragment.planNode == nullptr) {
    return;
  }
  // The caller holds the mutex of the task it plans (Task::start()) and a
  // worker keeps a task for a while after its end: the count must take no
  // task's mutex, hold no reference to a task and leave ended tasks out.
  const auto numQueries =
      static_cast<int32_t>(exec::Task::numRunningQueries());
  planned.limit = loadAwareDriverLimit(
      config.maxDriversPerPipeline,
      config.maxDriversPerPipelineIdle,
      config.maxDriversIdleQueries,
      numQueries);
  planned.nodes.clear();
  core::PlanNode::findFirstNode(
      planFragment.planNode.get(), [&](const core::PlanNode* node) {
        planned.nodes.insert(node);
        return false;
      });
  planned.root = planFragment.planNode;
  VLOG(1) << "cuDF driver limit per pipeline " << planned.limit
          << " for a task planned with " << numQueries
          << " running queries on the worker";
}

// Patch 170: the limit of every pipeline of the plan 'node' belongs to: the
// one chooseDriverLimit() chose on this thread if 'node' is of the plan it
// chose for, else cudf.max_drivers_per_pipeline. So the choice made for an
// earlier plan on this thread never reaches a caller that did not run the
// hook for its own plan.
int32_t pipelineDriverLimit(const core::PlanNodePtr& node) {
  const auto& config = CudfConfig::getInstance();
  if (config.maxDriversPerPipelineIdle > 0) {
    const auto& planned = plannedDriverLimit;
    if (!planned.root.expired() && planned.nodes.count(node.get()) > 0) {
      return planned.limit;
    }
  }
  return config.maxDriversPerPipeline;
}

// Limits the drivers of a pipeline: every pipeline to
// cudf.max_drivers_per_pipeline (Patch 155) or, in a task planned on an idle
// worker, to cudf.max_drivers_per_pipeline_idle (Patch 170), and the
// pipelines that consume a repartitioning local exchange with a keyed
// operator to cudf.local_exchange_consumer_max_drivers (Patch 143). One
// translator holds the limits because Operator::maxDrivers() takes the answer
// of the first translator that gives one for a node.
class PipelineDriverLimit : public exec::Operator::PlanNodeTranslator {
 public:
  std::optional<uint32_t> maxDrivers(const core::PlanNodePtr& node) override {
    if (node == nullptr || !cudfIsRegistered()) {
      return std::nullopt;
    }
    const auto& config = CudfConfig::getInstance();
    std::optional<uint32_t> limit;
    const auto pipelineLimit = pipelineDriverLimit(node);
    if (pipelineLimit > 0) {
      limit = static_cast<uint32_t>(pipelineLimit);
    }
    const auto consumerLimit = config.localExchangeConsumerMaxDrivers;
    if (consumerLimit > 0 && isKeyedLocalExchangeConsumer(*node) &&
        isFedByLocalRepartition(*node)) {
      const auto consumerDrivers = static_cast<uint32_t>(consumerLimit);
      limit = limit.has_value() ? std::min(*limit, consumerDrivers)
                                : consumerDrivers;
    }
    return limit;
  }
};

} // namespace

void registerCudf() {
  if (cudfIsRegistered()) {
    return;
  }

  if (CudfConfig::getInstance().wxdGpuDefaultsEnabled) {
    // Opt-in WXD/IBM runtime profile: supply the measured UCX and KvikIO
    // environment defaults before UCXX or KvikIO read them. Values already in
    // the environment (including explicit empty values) are never replaced.
    applyWxdGpuEnvironmentDefaults(
        CudfConfig::getInstance().exchange, /*kvikio=*/true);

    const auto environmentValue = [](const char* name) {
      const char* value = std::getenv(name);
      return value == nullptr ? "<unset>" : value;
    };
    const auto& config = CudfConfig::getInstance();
    LOG(WARNING) << "cudf.wxd_gpu_defaults_enabled: applied the experimental "
                 << "WXD/IBM GPU environment profile; explicit properties and "
                 << "environment values override it";
    LOG(INFO) << "WXD GPU effective settings: exchange=" << config.exchange
              << " compression=" << config.exchangeCompression
              << " ipcCompression=" << config.exchangeCompressionAllowCudaIpc
              << " memoryResource=" << config.memoryResource
              << " registeredCache=" << config.cacheHostRegistrationEnabled
              << " pinnedStaging=" << config.hostToDeviceStagingEnabled
              << " UCX_TLS=" << environmentValue("UCX_TLS")
              << " UCX_MAX_RNDV_RAILS="
              << environmentValue("UCX_MAX_RNDV_RAILS")
              << " KVIKIO_REMOTE_IO_BACKEND="
              << environmentValue("KVIKIO_REMOTE_IO_BACKEND")
              << " KVIKIO_NTHREADS=" << environmentValue("KVIKIO_NTHREADS")
              << " KVIKIO_NUM_THREADS="
              << environmentValue("KVIKIO_NUM_THREADS")
              << " KVIKIO_TASK_SIZE=" << environmentValue("KVIKIO_TASK_SIZE")
              << " KVIKIO_BOUNCE_BUFFER_SIZE="
              << environmentValue("KVIKIO_BOUNCE_BUFFER_SIZE")
              << " KVIKIO_REMOTE_IO_MAX_CONCURRENT_REQUESTS="
              << environmentValue("KVIKIO_REMOTE_IO_MAX_CONCURRENT_REQUESTS")
              << " KVIKIO_REMOTE_IO_NUM_REACTORS="
              << environmentValue("KVIKIO_REMOTE_IO_NUM_REACTORS")
              << " KVIKIO_REMOTE_IO_REACTOR_DISPATCH="
              << environmentValue("KVIKIO_REMOTE_IO_REACTOR_DISPATCH");
  }

  // Register operator adapters
  registerAllOperatorAdapters();

  auto prefix = CudfConfig::getInstance().functionNamePrefix;
  registerBuiltinFunctions(prefix);
  registerPrestoAggregateFunctions(prefix);

  if (const auto streamPoolSize = CudfConfig::getInstance().streamPoolSize;
      streamPoolSize > 0) {
    // Patch 149: cuDF and configuredStreamPoolSize() read the variable once,
    // on a thread's first stream pool use; no cuDF call precedes this one.
    ::setenv(
        "LIBCUDF_STREAM_POOL_SIZE",
        std::to_string(streamPoolSize).c_str(),
        /*overwrite=*/0);
  }
  if (const auto pinnedPoolBytes = CudfConfig::getInstance().pinnedPoolBytes;
      pinnedPoolBytes > 0) {
    // Patch 154: cuDF reads the variable once, at its first pinned
    // allocation; no cuDF call precedes this one.
    ::setenv(
        "LIBCUDF_PINNED_POOL_SIZE",
        std::to_string(pinnedPoolBytes).c_str(),
        /*overwrite=*/0);
  }
  LOG(INFO) << "cudf.pinned_pool_bytes="
            << CudfConfig::getInstance().pinnedPoolBytes
            << " LIBCUDF_PINNED_POOL_SIZE="
            << [] {
                 const char* value = std::getenv("LIBCUDF_PINNED_POOL_SIZE");
                 return std::string(value == nullptr ? "<unset>" : value);
               }();
  LOG(INFO) << "cudf.stream_pool_size=" << CudfConfig::getInstance().streamPoolSize
            << " LIBCUDF_STREAM_POOL_SIZE="
            << [] {
                 const char* value = std::getenv("LIBCUDF_STREAM_POOL_SIZE");
                 return std::string(value == nullptr ? "<unset>" : value);
               }()
            << " cudf.deferred_free_fence="
            << CudfConfig::getInstance().deferredFreeFence;

  CUDF_FUNC_RANGE();
  {
    // Patch 143: the wait policy must be set before the context exists.
    const auto& schedule = CudfConfig::getInstance().cudaDeviceSchedule;
    unsigned int flags = cudaDeviceScheduleAuto;
    if (schedule == "spin") {
      flags = cudaDeviceScheduleSpin;
    } else if (schedule == "yield") {
      flags = cudaDeviceScheduleYield;
    } else if (schedule == "blocking_sync") {
      flags = cudaDeviceScheduleBlockingSync;
    }
    if (flags != cudaDeviceScheduleAuto) {
      const auto status = cudaSetDeviceFlags(flags);
      LOG(INFO) << "cudf.cuda_device_schedule=" << schedule
                << ": cudaSetDeviceFlags returned "
                << cudaGetErrorName(status);
    }
  }
  cudaFree(nullptr); // Initialize CUDA context at startup

  // Record this context's device so worker threads can bind it later (see
  // ensureCudaContextForThread()).
  int contextDevice = -1;
  cudaGetDevice(&contextDevice);
  VELOX_CHECK_GE(contextDevice, 0, "Failed to get current CUDA device ordinal");
  setCudfContextDevice(contextDevice);

  // Patch 167: before any thread waits for a stream. A process that
  // registers again takes the wait of the new configuration.
  if (CudfConfig::getInstance().streamWait == "hybrid") {
    installHybridStreamWait(
        CudfConfig::getInstance().streamWaitSpinMicros,
        CudfConfig::getInstance().streamWaitSleepMicros,
        CudfConfig::getInstance().streamWaitMaxSleepMicros);
  } else if (removeHybridStreamWait()) {
    LOG(INFO) << "hybrid stream wait removed: cudf.stream_wait=driver";
  }

  // Read the device before anything derives a default from it. The context
  // exists by this point, and every memory-related default below is a size that
  // only means something relative to the device it will live on.
  initializeGpuCapabilities(contextDevice);

  // Host-side read infrastructure, both opt-in: configure(false, ...) leaves
  // buffered GPU reads on pageable transfers and AsyncDataCache on ordinary
  // backing, exactly as without these calls.
  connector::hive::PinnedStagingArena::configure(
      CudfConfig::getInstance().hostToDeviceStagingEnabled,
      CudfConfig::getInstance().hostToDeviceStagingWindowBytes,
      CudfConfig::getInstance().hostToDeviceStagingPackThreads,
      CudfConfig::getInstance().hostToDeviceStagingWindowSets);
  connector::hive::CacheHostRegistration::configure(
      CudfConfig::getInstance().cacheHostRegistrationEnabled,
      CudfConfig::getInstance().cacheHostRegistrationMaxBytes);
  // Patch 162: the size only; the first exchange batch pins the region.
  ExchangeStagingArena::configure(
      CudfConfig::getInstance().prestoExchangePinnedStagingBytes);

  const std::string mrMode = CudfConfig::getInstance().memoryResource;
  auto base = cudf_velox::createMemoryResource(
      mrMode, CudfConfig::getInstance().memoryPercent);
  // Patch 99d: the cap sits right above the base pool, below everything else.
  base = withDeviceMemoryLimit(std::move(base), "main");
  // Patch 147: small and medium allocations are served from the blocks freed
  // on the same stream before, without a driver call (see
  // CachingDeviceResource). Above the cap, so the cap counts the cached
  // blocks as the device does; below the failover, the fence and the
  // statistics adaptor, so a refusal reaches them only after the cached
  // blocks went back, a parked free reaches the cache when the fence
  // releases it, and the statistics count what the callers hold.
  base = cudf_velox::withDeviceAllocationCache(std::move(base), "main");
  // Patch 99-failover: a device allocation the base refuses is served from
  // managed memory once waiting has not helped (see ManagedFailoverResource).
  // Below the fence, so a managed free is fenced like a device free; below
  // the statistics adaptor, so the managed bytes count in cudfAllocatedBytes()
  // and in the scans' learned peaks; below the retry adaptor, which re-enters
  // it after each sleep, so the wait before falling over is the failover's
  // own short one and not the 20 s retry budget per allocation.
  if (CudfConfig::getInstance().managedFailoverEnabled) {
    if (allocatesManagedMemory(mrMode)) {
      LOG(INFO) << "cudf.managed_failover_enabled=true has no effect: "
                << "cudf.memory_resource=" << mrMode
                << " allocates managed memory already";
    } else {
      managedFailoverMr_.emplace(std::move(base), managedFailoverOptions());
      base = cuda::mr::any_resource<cuda::mr::device_accessible>(
          managedFailoverMr_.value());
      LOG(INFO) << "cudf.managed_failover_enabled=true: a device allocation "
                << "the memory resource refuses falls over to managed memory";
    }
  }
  // Patch 97: fence every stream-ordered free behind the work of all pool
  // streams (see StreamFencedResource); below the statistics adaptor so the
  // counters are unchanged.
  const bool deferredFreeFence = CudfConfig::getInstance().deferredFreeFence;
  // Patch 115: one fence per batch of frees.
  const auto fenceBatchCount =
      CudfConfig::getInstance().deferredFreeFenceBatchCount;
  const auto fenceBatchBytes =
      CudfConfig::getInstance().deferredFreeFenceBatchBytes;
  if (deferredFreeFence) {
    base = cudf_velox::StreamFencedResource(
        std::move(base), fenceBatchCount, fenceBatchBytes);
    if (fenceBatchCount > 1) {
      LOG(INFO) << "cudf.deferred_free_fence=true: device frees are parked "
                << "and released behind their own stream and the pool "
                << "streams of the thread that freed them, one fence per "
                << fenceBatchCount << " frees or " << fenceBatchBytes
                << " bytes";
      if (!CudfConfig::getInstance().streamPoolPregrowEnabled) {
        LOG(WARNING) << "cudf.deferred_free_fence: with "
                     << "cudf.stream_pool_pregrow_enabled=false no thread "
                     << "lists its pool streams, so the batched fence keeps "
                     << "each free's own stream order only";
      }
    } else {
      LOG(INFO) << "cudf.deferred_free_fence=true: device frees wait for the "
                << "work queued on every cudf pool stream, one fence per "
                << "free";
    }
  }
  // Patch 127: the same-stream scopes of the fence (see
  // StreamFencedResource::SameStreamScope); inert without a fence.
  const auto scopeOptions =
      cudf_velox::StreamFencedResource::scopeOptionsFromConfig(
          CudfConfig::getInstance(), deferredFreeFence);
  cudf_velox::StreamFencedResource::setScopeOptions(scopeOptions);
  if (deferredFreeFence) {
    if (!scopeOptions.enabled) {
      LOG(INFO) << "cudf.deferred_free_fence_same_stream_scopes=false: every "
                << "free is fenced";
    } else {
      LOG(INFO) << "cudf.deferred_free_fence_same_stream_scopes=true: "
                << "same-stream temporaries of ["
                << cudf_velox::StreamFencedResource::scopeOperatorNames(
                       scopeOptions.operators)
                << "] are "
                << (scopeOptions.trackOnly
                        ? "counted and fenced (track only)"
                        : "freed on their own stream without the fence")
                << (scopeOptions.largeFreeAlone
                        ? "; a free of the batch bytes or more goes alone"
                        : "")
                << (scopeOptions.ownStreamEvents
                        ? "; every parked free records an event"
                        : "; a free on a pool stream of its thread records "
                          "no event")
                << (scopeOptions.poisonOnFree
                        ? "; exempt buffers are poisoned before the free"
                        : "");
    }
    // Patch 127 (R12): a counters line per completed task.
    deferredFreeFenceTaskListener =
        std::make_shared<DeferredFreeFenceTaskListener>();
    exec::registerTaskListener(deferredFreeFenceTaskListener);
  }
  // Patch 45: the statistics adaptor takes its one lock on every allocate
  // and deallocate, so every driver thread and the exchange thread allocating
  // through the wrapped resource contend for it.
  // cudf.memory_statistics_enabled=false installs the resources directly;
  // cudfAllocatedBytes() then reports -1.
  const bool memoryStatistics =
      CudfConfig::getInstance().memoryStatisticsEnabled;
  if (memoryStatistics) {
    // Wrap the device resource in a statistics adaptor so that
    // cudfAllocatedBytes() can report live device memory.
    statsMr_.emplace(std::move(base));
    // Patch 67: a failed device allocation waits for memory, bounded, before
    // it fails the query (see withDeviceAllocationRetry()). The retry wraps
    // the statistics adaptor, not the other way round: the adaptor holds its
    // lock while it calls upstream, and a wait inside that call would block
    // every other allocation and free of the worker, the frees the wait is
    // for among them (12:54-12:59 UTC on 2026-11-07: 20 s stalls, a worker
    // lost).
    mr_ = cudf_velox::withDeviceAllocationRetry(statsMr_.value());
  } else {
    mr_ = cudf_velox::withDeviceAllocationRetry(std::move(base));
    LOG(INFO) << "cudf.memory_statistics_enabled=false: memory resource "
              << "installed without the statistics adaptor, "
              << "cudfAllocatedBytes() reports -1";
  }
  cudf::set_current_device_resource(mr_.value());

  const auto& outputMrMode = CudfConfig::getInstance().outputMemoryResource;
  if (!outputMrMode.empty() && outputMrMode != mrMode) {
    auto outputBase = cudf_velox::createMemoryResource(
        outputMrMode, CudfConfig::getInstance().memoryPercent);
    // Patch 99d: a separate output resource gets its own cap of the same
    // percentage (the two caps are not one device-wide bound; production
    // leaves cudf.output_mr unset and shares the main stack).
    outputBase = withDeviceMemoryLimit(std::move(outputBase), "output");
    // Patch 147: the separate output resource is cached the same way.
    outputBase =
        cudf_velox::withDeviceAllocationCache(std::move(outputBase), "output");
    if (managedFailoverMr_.has_value() &&
        !allocatesManagedMemory(outputMrMode)) {
      // Patch 99-failover: the separate output resource shares the
      // failover's pool, cap and counters.
      outputBase = cudf_velox::ManagedFailoverResource(
          std::move(outputBase), managedFailoverMr_.value());
    }
    if (deferredFreeFence) {
      // Patch 97: the separate output resource is fenced the same way.
      outputBase = cudf_velox::StreamFencedResource(
          std::move(outputBase), fenceBatchCount, fenceBatchBytes);
    }
    if (memoryStatistics) {
      outputStatsMr_.emplace(std::move(outputBase));
      output_mr_ = cudf_velox::withDeviceAllocationRetry(outputStatsMr_.value());
    } else {
      output_mr_ = cudf_velox::withDeviceAllocationRetry(std::move(outputBase));
    }
  } else {
    output_mr_ = mr_;
  }

  exec::Operator::registerOperator(
      std::make_unique<CudfHashJoinBridgeTranslator>());
  exec::Operator::registerOperator(
      std::make_unique<PipelineDriverLimit>());
  exec::Operator::registerOperator(
      std::make_unique<CudfNestedLoopJoinBridgeTranslator>());
  CudfDriverAdapter cda;
  // Patch 170: the inspect hook chooses the driver limit of each task.
  exec::DriverAdapter cudfAdapter{kCudfAdapterName, chooseDriverLimit, cda};
  exec::DriverFactory::registerAdapter(cudfAdapter);
  if (const auto& config = CudfConfig::getInstance();
      config.maxDriversPerPipelineIdle > 0) {
    LOG(INFO) << CudfConfig::kCudfMaxDriversPerPipelineIdle << "="
              << config.maxDriversPerPipelineIdle
              << ": the driver limit per pipeline of a task planned while "
              << "at most " << config.maxDriversIdleQueries
              << " queries, the task's own included, have a running task on "
              << "this worker (" << CudfConfig::kCudfMaxDriversIdleQueries
              << "); every other task gets "
              << CudfConfig::kCudfMaxDriversPerPipeline << "="
              << config.maxDriversPerPipeline
              << (config.maxDriversPerPipeline > 0 ? "" : " (no limit)");
  }

  if (CudfConfig::getInstance().astExpressionEnabled) {
    registerAstEvaluator(CudfConfig::getInstance().astExpressionPriority);
    // Patch 98-arrays: nested ARRAY/ROW constants as device columns, at the
    // function evaluator's priority (nothing else claims a constant).
    registerConstantEvaluator(/*priority=*/50);
    // Patch 98-lambdas: transform, filter, any_match, all_match and
    // none_match over arrays (lambda body over the exploded elements).
    // Registered here, not in velox_cudf_expression_registry, which does not
    // link the expression library (static-library link order).
    // Patch 103: the lambda family is a switch; off, every lambda expression
    // stays on the CPU as before Patch 98.
    if (CudfConfig::getInstance().lambdaFunctionsEnabled) {
      registerLambdaEvaluator();
    } else {
      LOG(INFO) << "cudf.lambda_functions_enabled=false: lambda functions "
                << "are not evaluated on the GPU";
    }
  }

  if (CudfConfig::getInstance().jitExpressionEnabled) {
    registerJitEvaluator(CudfConfig::getInstance().jitExpressionPriority);
  }

  // Patch 124: the evaluator of the first_match_case call simplifyForCudf()
  // makes of a multi-branch searched CASE over row-total conditions. Outside
  // the AST and JIT blocks: it claims that one call, which no other evaluator
  // takes, so the priority only has to be positive, and a session with the
  // AST off would otherwise silently keep every such CASE on the nested
  // switch path. The rewrite checks this registration before it emits the
  // name.
  prestosql::registerFirstMatchCaseEvaluator(/*priority=*/60);

#ifdef VELOX_ENABLE_UCX_EXCHANGE
  // Registered last, after the memory resources and driver adapter it relies
  // on, so a registerCudf() that fails part way leaves no kUcx behind.
  if (CudfConfig::getInstance().exchange) {
    // UCX pages are cuDF tables, so the transport carries exactly the row
    // types cuDF holds (patch 65: a TIMESTAMP WITH TIME ZONE as its packed
    // INT64). The planner keeps other edges on the in-memory transport and
    // exec::Task rejects a plan that names kUcx for one.
    ucx_exchange::registerUcxTransports([](const RowTypePtr& rowType) {
      return isRowTypeHeldByCudf(rowType);
    });
  }
#endif

  isCudfRegistered = true;
}

void unregisterCudf() {
#ifdef VELOX_ENABLE_UCX_EXCHANGE
  // Unconditionally unregister the UCX transports, whether or not
  // CudfConfig::exchange was set when registerCudf() ran.
  ucx_exchange::unregisterUcxTransports();
#endif
  // Release the pinned staging windows while CUDA is still usable and before
  // the memory resources below go away.
  connector::hive::PinnedStagingArena::reset();
  // Patch 127 (R12): no task line after this point.
  if (deferredFreeFenceTaskListener != nullptr) {
    exec::unregisterTaskListener(deferredFreeFenceTaskListener);
    deferredFreeFenceTaskListener.reset();
  }
  // Patch 115/127: the fence's and the scopes' counts, while the fenced
  // resources are alive (the process total; a line per task precedes it).
  if (CudfConfig::getInstance().deferredFreeFence && mr_.has_value()) {
    LOG(INFO) << "deferred-free fence at unregister: "
              << cudf_velox::StreamFencedResource::processSummary();
  }
  // Patch 167: the hybrid wait stays installed, since a thread may be inside
  // a wait; its counts so far.
  if (hybridStreamWaitInstalled()) {
    const auto waits = hybridStreamWaitCounters();
    LOG(INFO) << "hybrid stream wait at unregister: waits=" << waits.numWaits
              << " sleptWaits=" << waits.numSleptWaits
              << " sleeps=" << waits.numSleeps
              << " spinMs=" << waits.spinNanos / 1'000'000
              << " sleepMs=" << waits.sleepNanos / 1'000'000
              << " errors=" << waits.numErrors
              << " longestMs=" << waits.maxWaitNanos / 1'000'000;
  }
  // Patch 147: the caches' counts, then their blocks: the resource chain
  // stays alive as cuDF's current device resource until the next
  // registration, and nothing allocates from it until then.
  if (CudfConfig::getInstance().deviceAllocCacheEnabled && mr_.has_value()) {
    LOG(INFO) << "device allocation cache at unregister: "
              << cudf_velox::DeviceAllocationCache::processCounters()
                     .toString();
  }
  cudf_velox::DeviceAllocationCache::flushAll();
  // Reset the any_resource copies before the adaptors they were copied from,
  // so that the wrapped upstream resources are released here.
  output_mr_.reset();
  mr_.reset();
  outputStatsMr_.reset();
  statsMr_.reset();
  // Patch 99-failover: the failover's counts, then its own copy; the fallback
  // pool goes with the chain cuDF's current device resource still holds, at
  // the next registration, as the base pool does.
  if (managedFailoverMr_.has_value()) {
    LOG(INFO) << "managed failover at unregister: "
              << managedFailoverMr_->summary();
    managedFailoverMr_.reset();
  }
  // Undo registerCudf()'s operator adapter registration.
  OperatorAdapterRegistry::getInstance().clear();
  exec::DriverFactory::adapters.erase(
      std::remove_if(
          exec::DriverFactory::adapters.begin(),
          exec::DriverFactory::adapters.end(),
          [](const exec::DriverAdapter& adapter) {
            return adapter.label == kCudfAdapterName;
          }),
      exec::DriverFactory::adapters.end());

  isCudfRegistered = false;
}

CudfConfig& CudfConfig::getInstance() {
  static CudfConfig instance;
  return instance;
}

void CudfConfig::initialize(
    std::unordered_map<std::string, std::string>&& config) {
  if (config.find(kCudfEnabled) != config.end()) {
    enabled = folly::to<bool>(config[kCudfEnabled]);
  }
  if (config.find(kCudfDebugEnabled) != config.end()) {
    debugEnabled = folly::to<bool>(config[kCudfDebugEnabled]);
  }
  if (config.find(kCudfMemoryResource) != config.end()) {
    memoryResource = config[kCudfMemoryResource];
  }
  if (config.find(kCudfMemoryPercent) != config.end()) {
    memoryPercent = folly::to<int32_t>(config[kCudfMemoryPercent]);
  }
  if (config.find(kCudfMemoryStatisticsEnabled) != config.end()) {
    memoryStatisticsEnabled =
        folly::to<bool>(config[kCudfMemoryStatisticsEnabled]);
  }
  if (config.find(kCudfOperatorCloseSyncsStreams) != config.end()) {
    operatorCloseSyncsStreams =
        folly::to<bool>(config[kCudfOperatorCloseSyncsStreams]);
  }
  if (config.find(kCudfDeviceAllocRetryMaxMs) != config.end()) {
    deviceAllocRetryMaxMs =
        folly::to<int64_t>(config[kCudfDeviceAllocRetryMaxMs]);
    VELOX_USER_CHECK_GE(
        deviceAllocRetryMaxMs,
        0,
        "{} must not be negative",
        kCudfDeviceAllocRetryMaxMs);
  }
  if (config.find(kCudfOutputMr) != config.end()) {
    outputMemoryResource = config[kCudfOutputMr];
  }
  if (config.find(kCudfHostToDeviceStagingEnabled) != config.end()) {
    hostToDeviceStagingEnabled =
        folly::to<bool>(config[kCudfHostToDeviceStagingEnabled]);
  }
  if (config.find(kCudfHostToDeviceStagingWindowBytes) != config.end()) {
    hostToDeviceStagingWindowBytes =
        folly::to<uint64_t>(config[kCudfHostToDeviceStagingWindowBytes]);
  }
  if (config.find(kCudfHostToDeviceStagingPackThreads) != config.end()) {
    hostToDeviceStagingPackThreads =
        folly::to<uint32_t>(config[kCudfHostToDeviceStagingPackThreads]);
  }
  if (config.find(kCudfHostToDeviceStagingWindowSets) != config.end()) {
    hostToDeviceStagingWindowSets =
        folly::to<uint32_t>(config[kCudfHostToDeviceStagingWindowSets]);
  }
  if (config.find(kCudfCacheHostRegistrationEnabled) != config.end()) {
    cacheHostRegistrationEnabled =
        folly::to<bool>(config[kCudfCacheHostRegistrationEnabled]);
  }
  if (config.find(kCudfCacheHostRegistrationMaxBytes) != config.end()) {
    cacheHostRegistrationMaxBytes =
        folly::to<uint64_t>(config[kCudfCacheHostRegistrationMaxBytes]);
  }
  VELOX_USER_CHECK(
      !cacheHostRegistrationEnabled || cacheHostRegistrationMaxBytes > 0,
      "Cache host registration requires a positive byte limit");
  if (config.find(kCudfWxdGpuDefaultsEnabled) != config.end()) {
    wxdGpuDefaultsEnabled = folly::to<bool>(config[kCudfWxdGpuDefaultsEnabled]);
  }
  if (config.find(kCudfBatchSizeMinThreshold) != config.end()) {
    const auto targetRows =
        folly::to<int32_t>(config[kCudfBatchSizeMinThreshold]);
    VELOX_USER_CHECK_GT(
        targetRows, 0, "cuDF BatchConcat minimum row target must be positive");
    batchSizeMinThreshold = targetRows;
  }
  if (config.find(kCudfBatchSizeMinBytes) != config.end()) {
    // tryTo so that a negative or malformed value is a user error, not a
    // folly::ConversionError.
    const auto& value = config[kCudfBatchSizeMinBytes];
    const auto targetBytes = folly::tryTo<uint64_t>(value);
    // Patch 99-batching: 0 turns the byte target off (rows only, the Patch 98
    // behaviour), as 0 does for kUcxPartitionedOutputBatchBytes.
    VELOX_USER_CHECK(
        targetBytes.hasValue(),
        "cuDF BatchConcat minimum byte target must be a non-negative integer "
        "(0 turns it off): {}",
        value);
    batchSizeMinBytes = targetBytes.value();
  }
  if (config.find(kCudfBatchSizeMaxThreshold) != config.end()) {
    batchSizeMaxThreshold =
        folly::to<int32_t>(config[kCudfBatchSizeMaxThreshold]);
  }
  // Patch 99-batching: free-memory fraction below which the batching buffers
  // yield; 0 turns the pressure flush off.
  if (config.find(kCudfBatchFlushFreeFraction) != config.end()) {
    batchFlushFreeFraction =
        folly::to<double>(config[kCudfBatchFlushFreeFraction]);
    VELOX_USER_CHECK(
        batchFlushFreeFraction >= 0 && batchFlushFreeFraction <= 1,
        "{} must be in [0, 1]",
        kCudfBatchFlushFreeFraction);
  }
  if (config.find(kCudfJoinMaxPairsPerBatch) != config.end()) {
    const auto pairs = folly::to<int64_t>(config[kCudfJoinMaxPairsPerBatch]);
    VELOX_USER_CHECK_GT(
        pairs, 0, "cuDF join pairs budget per batch must be positive");
    joinMaxPairsPerBatch = pairs;
  }
  if (config.find(kCudfDistinctCompactionBytes) != config.end()) {
    distinctCompactionBytes =
        folly::to<int64_t>(config[kCudfDistinctCompactionBytes]);
    VELOX_USER_CHECK_GT(
        distinctCompactionBytes,
        0,
        "{} must be positive",
        kCudfDistinctCompactionBytes);
  }
  if (config.find(kCudfDistinctFinalDirectMaxBytes) != config.end()) {
    distinctFinalDirectMaxBytes =
        folly::to<int64_t>(config[kCudfDistinctFinalDirectMaxBytes]);
    VELOX_USER_CHECK_GE(
        distinctFinalDirectMaxBytes,
        0,
        "{} must not be negative",
        kCudfDistinctFinalDirectMaxBytes);
  }
  if (config.find(kCudfScanMemoryWaitFraction) != config.end()) {
    scanMemoryWaitFraction =
        folly::to<double>(config[kCudfScanMemoryWaitFraction]);
    VELOX_USER_CHECK(
        scanMemoryWaitFraction >= 0 && scanMemoryWaitFraction < 1,
        "{} must be in [0, 1)",
        kCudfScanMemoryWaitFraction);
  }
  if (config.find(kCudfScanMemoryBudgetFraction) != config.end()) {
    scanMemoryBudgetFraction =
        folly::to<double>(config[kCudfScanMemoryBudgetFraction]);
    VELOX_USER_CHECK(
        scanMemoryBudgetFraction >= 0 && scanMemoryBudgetFraction <= 1,
        "{} must be in [0, 1]",
        kCudfScanMemoryBudgetFraction);
  }
  if (config.find(kCudfScanMaxConcurrentChunks) != config.end()) {
    scanMaxConcurrentChunks =
        folly::to<int32_t>(config[kCudfScanMaxConcurrentChunks]);
    VELOX_USER_CHECK_GE(
        scanMaxConcurrentChunks,
        0,
        "{} must not be negative",
        kCudfScanMaxConcurrentChunks);
  }
  if (config.find(kCudfScanMemoryWaitMaxMs) != config.end()) {
    scanMemoryWaitMaxMs = folly::to<int64_t>(config[kCudfScanMemoryWaitMaxMs]);
    VELOX_USER_CHECK_GE(
        scanMemoryWaitMaxMs, 0, "{} must not be negative", kCudfScanMemoryWaitMaxMs);
  }
  if (config.find(kCudfScanAdaptiveChunkThresholdBytes) != config.end()) {
    scanAdaptiveChunkThresholdBytes =
        folly::to<int64_t>(config[kCudfScanAdaptiveChunkThresholdBytes]);
    VELOX_USER_CHECK_GE(
        scanAdaptiveChunkThresholdBytes,
        0,
        "{} must not be negative",
        kCudfScanAdaptiveChunkThresholdBytes);
  }
  if (config.find(kCudfScanAdaptiveChunkBytes) != config.end()) {
    scanAdaptiveChunkBytes =
        folly::to<int64_t>(config[kCudfScanAdaptiveChunkBytes]);
    VELOX_USER_CHECK_GE(
        scanAdaptiveChunkBytes,
        0,
        "{} must not be negative",
        kCudfScanAdaptiveChunkBytes);
  }
  if (config.find(kCudfScanAdaptivePassBytes) != config.end()) {
    scanAdaptivePassBytes =
        folly::to<int64_t>(config[kCudfScanAdaptivePassBytes]);
    VELOX_USER_CHECK_GE(
        scanAdaptivePassBytes,
        0,
        "{} must not be negative",
        kCudfScanAdaptivePassBytes);
  }
  // Patch 99-scan: see CudfConfig.h.
  if (config.find(kCudfLambdaFunctionsEnabled) != config.end()) {
    lambdaFunctionsEnabled =
        folly::to<bool>(config[kCudfLambdaFunctionsEnabled]);
  }
  // Patch 109b: see CudfConfig.h.
  if (config.find(kCudfTryEnabled) != config.end()) {
    tryEnabled = folly::to<bool>(config[kCudfTryEnabled]);
  }
  // Patch 128: see CudfConfig.h.
  if (config.find(kCudfIntegerRangeAnalysisEnabled) != config.end()) {
    integerRangeAnalysisEnabled =
        folly::to<bool>(config[kCudfIntegerRangeAnalysisEnabled]);
  }
  // Patch 129: see CudfConfig.h.
  if (config.find(kCudfSetMembershipRewritesEnabled) != config.end()) {
    setMembershipRewritesEnabled =
        folly::to<bool>(config[kCudfSetMembershipRewritesEnabled]);
  }
  // Patch 130: see CudfConfig.h.
  if (config.find(kCudfHashingFunctionsEnabled) != config.end()) {
    hashingFunctionsEnabled =
        folly::to<bool>(config[kCudfHashingFunctionsEnabled]);
  }
  // Patch 131: see CudfConfig.h (the five Patch 131 switches).
  if (config.find(kCudfDoubleToVarcharCastEnabled) != config.end()) {
    doubleToVarcharCastEnabled =
        folly::to<bool>(config[kCudfDoubleToVarcharCastEnabled]);
  }
  if (config.find(kCudfRegexpExtractAllEnabled) != config.end()) {
    regexpExtractAllEnabled =
        folly::to<bool>(config[kCudfRegexpExtractAllEnabled]);
  }
  if (config.find(kCudfTryCastToTimestampWithTimeZoneRewriteEnabled) !=
      config.end()) {
    tryCastToTimestampWithTimeZoneRewriteEnabled = folly::to<bool>(
        config[kCudfTryCastToTimestampWithTimeZoneRewriteEnabled]);
  }
  if (config.find(kCudfMapSubscriptRewriteEnabled) != config.end()) {
    mapSubscriptRewriteEnabled =
        folly::to<bool>(config[kCudfMapSubscriptRewriteEnabled]);
  }
  if (config.find(kCudfRegexClassEscapedHyphenEnabled) != config.end()) {
    regexClassEscapedHyphenEnabled =
        folly::to<bool>(config[kCudfRegexClassEscapedHyphenEnabled]);
  }
  // Patch 121: see CudfConfig.h.
  if (config.find(kCudfIso8601LenientEnabled) != config.end()) {
    iso8601LenientEnabled =
        folly::to<bool>(config[kCudfIso8601LenientEnabled]);
  }
  if (config.find(kCudfScanStringChunkMinRows) != config.end()) {
    scanStringChunkMinRows =
        folly::to<int64_t>(config[kCudfScanStringChunkMinRows]);
    VELOX_USER_CHECK_GE(
        scanStringChunkMinRows,
        0,
        "{} must not be negative",
        kCudfScanStringChunkMinRows);
  }
  // Patch 118: see CudfConfig.h.
  if (config.find(kCudfUnnestEnabled) != config.end()) {
    unnestEnabled = folly::to<bool>(config[kCudfUnnestEnabled]);
  }
  // Patch 117: see CudfConfig.h.
  if (config.find(kCudfScanSharedResultMaxBytes) != config.end()) {
    scanSharedResultMaxBytes =
        folly::to<int64_t>(config[kCudfScanSharedResultMaxBytes]);
    VELOX_USER_CHECK_GE(
        scanSharedResultMaxBytes,
        0,
        "{} must not be negative",
        kCudfScanSharedResultMaxBytes);
  }
  if (config.find(kCudfScanSharedResultTotalBytes) != config.end()) {
    scanSharedResultTotalBytes =
        folly::to<int64_t>(config[kCudfScanSharedResultTotalBytes]);
    VELOX_USER_CHECK_GE(
        scanSharedResultTotalBytes,
        0,
        "{} must not be negative",
        kCudfScanSharedResultTotalBytes);
  }
  if (config.find(kCudfScanSharedResultTtlMs) != config.end()) {
    scanSharedResultTtlMs =
        folly::to<int64_t>(config[kCudfScanSharedResultTtlMs]);
    VELOX_USER_CHECK_GE(
        scanSharedResultTtlMs,
        0,
        "{} must not be negative",
        kCudfScanSharedResultTtlMs);
  }
  if (config.find(kCudfScanSharedResultWaitMs) != config.end()) {
    scanSharedResultWaitMs =
        folly::to<int64_t>(config[kCudfScanSharedResultWaitMs]);
    VELOX_USER_CHECK_GE(
        scanSharedResultWaitMs,
        0,
        "{} must not be negative",
        kCudfScanSharedResultWaitMs);
  }
  // Patch 102-lambdas: see CudfConfig.h.
  if (config.find(kCudfLambdaMaxExplodedElements) != config.end()) {
    lambdaMaxExplodedElements =
        folly::to<int64_t>(config[kCudfLambdaMaxExplodedElements]);
    VELOX_USER_CHECK_GE(
        lambdaMaxExplodedElements,
        0,
        "{} must not be negative",
        kCudfLambdaMaxExplodedElements);
  }
  if (config.find(kCudfLambdaMaxExplodedBytes) != config.end()) {
    lambdaMaxExplodedBytes =
        folly::to<int64_t>(config[kCudfLambdaMaxExplodedBytes]);
    VELOX_USER_CHECK_GE(
        lambdaMaxExplodedBytes,
        0,
        "{} must not be negative",
        kCudfLambdaMaxExplodedBytes);
  }
  if (config.find(kCudfDistinctSpillMaxBytes) != config.end()) {
    distinctSpillMaxBytes =
        folly::to<int64_t>(config[kCudfDistinctSpillMaxBytes]);
    VELOX_USER_CHECK_GE(
        distinctSpillMaxBytes,
        0,
        "{} must not be negative",
        kCudfDistinctSpillMaxBytes);
  }
  if (config.find(kCudfJoinOutputBatchBytes) != config.end()) {
    const auto bytes = folly::to<int64_t>(config[kCudfJoinOutputBatchBytes]);
    VELOX_USER_CHECK_GT(
        bytes, 0, "cuDF join output batch bytes must be positive");
    joinOutputBatchBytes = bytes;
  }
  if (config.find(kCudfConcatOptimizationEnabled) != config.end()) {
    concatOptimizationEnabled =
        folly::to<bool>(config[kCudfConcatOptimizationEnabled]);
  }
  if (config.find(kCudfStreamingGroupbyEnabled) != config.end()) {
    streamingGroupbyEnabled =
        folly::to<bool>(config[kCudfStreamingGroupbyEnabled]);
  }
  if (config.find(kCudfStreamingGroupbyCapacityMultiplier) != config.end()) {
    streamingGroupbyCapacityMultiplier =
        folly::to<double>(config[kCudfStreamingGroupbyCapacityMultiplier]);
  }
  if (config.find(kCudfFunctionNamePrefix) != config.end()) {
    functionNamePrefix = config[kCudfFunctionNamePrefix];
  }
  if (config.find(kCudfAstExpressionEnabled) != config.end()) {
    astExpressionEnabled = folly::to<bool>(config[kCudfAstExpressionEnabled]);
  }
  if (config.find(kCudfJitExpressionEnabled) != config.end()) {
    jitExpressionEnabled = folly::to<bool>(config[kCudfJitExpressionEnabled]);
  }
  if (config.find(kCudfAstExpressionPriority) != config.end()) {
    astExpressionPriority =
        folly::to<int32_t>(config[kCudfAstExpressionPriority]);
  }
  if (config.find(kCudfAllowCpuFallback) != config.end()) {
    allowCpuFallback = folly::to<bool>(config[kCudfAllowCpuFallback]);
  }
  if (config.find(kUcxExchange) != config.end()) {
    exchange = folly::to<bool>(config[kUcxExchange]);
  }
  if (config.find(kUcxxErrorHandling) != config.end()) {
    ucxxErrorHandling = folly::to<bool>(config[kUcxxErrorHandling]);
  }
  if (config.find(kUcxIntraNodeExchange) != config.end()) {
    intraNodeExchange = folly::to<bool>(config[kUcxIntraNodeExchange]);
  }
  if (config.find(kUcxxBlockingProgress) != config.end()) {
    ucxxBlockingProgress = folly::to<bool>(config[kUcxxBlockingProgress]);
  }
  if (config.find(kUcxExchangeLogLevel) != config.end()) {
    exchangeLogLevel = folly::to<int32_t>(config[kUcxExchangeLogLevel]);
  }
  if (config.find(kUcxPartitionedOutputBatchRows) != config.end()) {
    partitionedOutputBatchRows =
        folly::to<int64_t>(config[kUcxPartitionedOutputBatchRows]);
    VELOX_USER_CHECK_GE(
        partitionedOutputBatchRows,
        0,
        "{} must not be negative",
        kUcxPartitionedOutputBatchRows);
  }
  // Patch 99-batching: byte cap of the inputs pending in UcxPartitionedOutput.
  if (config.find(kUcxPartitionedOutputBatchBytes) != config.end()) {
    partitionedOutputBatchBytes =
        folly::to<int64_t>(config[kUcxPartitionedOutputBatchBytes]);
    VELOX_USER_CHECK_GE(
        partitionedOutputBatchBytes,
        0,
        "{} must not be negative",
        kUcxPartitionedOutputBatchBytes);
  }
  // Patch 122: the batch a UcxExchange operator merges received pages into.
  if (config.find(kCudfExchangeOutputBatchRows) != config.end()) {
    exchangeOutputBatchRows =
        folly::to<int64_t>(config[kCudfExchangeOutputBatchRows]);
    VELOX_USER_CHECK_GE(
        exchangeOutputBatchRows,
        0,
        "{} must not be negative",
        kCudfExchangeOutputBatchRows);
    VELOX_USER_CHECK_LE(
        exchangeOutputBatchRows,
        std::numeric_limits<vector_size_t>::max(),
        "{} must fit a cudf::size_type",
        kCudfExchangeOutputBatchRows);
  }
  if (config.find(kCudfExchangeOutputBatchBytes) != config.end()) {
    exchangeOutputBatchBytes =
        folly::to<int64_t>(config[kCudfExchangeOutputBatchBytes]);
    VELOX_USER_CHECK_GE(
        exchangeOutputBatchBytes,
        0,
        "{} must not be negative",
        kCudfExchangeOutputBatchBytes);
  }
  // Patch 125: the CudfBatchConcat behind an exchange that feeds a GPU
  // FilterProject or Unnest (see CudfConfig.h).
  if (config.find(kCudfExchangeBatchConcatEnabled) != config.end()) {
    exchangeBatchConcatEnabled =
        folly::to<bool>(config[kCudfExchangeBatchConcatEnabled]);
  }
  if (config.find(kCudfExchangeBatchConcatRows) != config.end()) {
    exchangeBatchConcatRows =
        folly::to<int64_t>(config[kCudfExchangeBatchConcatRows]);
    VELOX_USER_CHECK_GE(
        exchangeBatchConcatRows,
        0,
        "{} must not be negative",
        kCudfExchangeBatchConcatRows);
    VELOX_USER_CHECK_LE(
        exchangeBatchConcatRows,
        std::numeric_limits<vector_size_t>::max(),
        "{} must fit a cudf::size_type",
        kCudfExchangeBatchConcatRows);
  }
  if (config.find(kCudfExchangeBatchConcatBytes) != config.end()) {
    exchangeBatchConcatBytes =
        folly::to<int64_t>(config[kCudfExchangeBatchConcatBytes]);
    VELOX_USER_CHECK_GE(
        exchangeBatchConcatBytes,
        0,
        "{} must not be negative",
        kCudfExchangeBatchConcatBytes);
  }
  // Patch 152: see CudfConfig.h.
  if (config.find(kCudfPrestoExchangeGpuDecodeEnabled) != config.end()) {
    prestoExchangeGpuDecodeEnabled =
        folly::to<bool>(config[kCudfPrestoExchangeGpuDecodeEnabled]);
  }
  // Patch 162: see CudfConfig.h.
  if (config.find(kCudfPrestoExchangePinnedStagingBytes) != config.end()) {
    prestoExchangePinnedStagingBytes =
        folly::to<int64_t>(config[kCudfPrestoExchangePinnedStagingBytes]);
    VELOX_USER_CHECK_GE(
        prestoExchangePinnedStagingBytes,
        0,
        "{} must not be negative",
        kCudfPrestoExchangePinnedStagingBytes);
  }
  if (config.find(kUcxExchangeStallTimeoutS) != config.end()) {
    exchangeStallTimeoutS =
        folly::to<int32_t>(config[kUcxExchangeStallTimeoutS]);
    VELOX_USER_CHECK_GE(
        exchangeStallTimeoutS,
        0,
        "{} must not be negative",
        kUcxExchangeStallTimeoutS);
  }
  if (config.find(kUcxExchangeDrainOnClose) != config.end()) {
    exchangeDrainOnClose = folly::to<bool>(config[kUcxExchangeDrainOnClose]);
  }
  // Patch 112: the reservation cap.
  if (config.find(kCudfScanReserveMaxBytes) != config.end()) {
    scanReserveMaxBytes = folly::to<int64_t>(config[kCudfScanReserveMaxBytes]);
    VELOX_USER_CHECK_GE(
        scanReserveMaxBytes, 0, "{} must not be negative", kCudfScanReserveMaxBytes);
  }
  // Patch 141: the small-read bound.
  if (config.find(kCudfScanSmallReadBytes) != config.end()) {
    scanSmallReadBytes = folly::to<int64_t>(config[kCudfScanSmallReadBytes]);
    VELOX_USER_CHECK_GE(
        scanSmallReadBytes, 0, "{} must not be negative", kCudfScanSmallReadBytes);
  }
  // Patch 155: the driver limit of every pipeline.
  if (config.find(kCudfMaxDriversPerPipeline) != config.end()) {
    maxDriversPerPipeline =
        folly::to<int32_t>(config[kCudfMaxDriversPerPipeline]);
    VELOX_USER_CHECK_GE(
        maxDriversPerPipeline,
        0,
        "{} must not be negative",
        kCudfMaxDriversPerPipeline);
  }
  // Patch 170: the driver limit of a task planned on an idle worker.
  if (config.find(kCudfMaxDriversPerPipelineIdle) != config.end()) {
    maxDriversPerPipelineIdle =
        folly::to<int32_t>(config[kCudfMaxDriversPerPipelineIdle]);
    VELOX_USER_CHECK_GE(
        maxDriversPerPipelineIdle,
        0,
        "{} must not be negative",
        kCudfMaxDriversPerPipelineIdle);
  }
  if (config.find(kCudfMaxDriversIdleQueries) != config.end()) {
    maxDriversIdleQueries =
        folly::to<int32_t>(config[kCudfMaxDriversIdleQueries]);
    VELOX_USER_CHECK_GE(
        maxDriversIdleQueries,
        1,
        "{} must be at least 1",
        kCudfMaxDriversIdleQueries);
  }
  // Patch 143: the driver limit of local-exchange consumers.
  if (config.find(kCudfLocalExchangeConsumerMaxDrivers) != config.end()) {
    localExchangeConsumerMaxDrivers =
        folly::to<int32_t>(config[kCudfLocalExchangeConsumerMaxDrivers]);
    VELOX_USER_CHECK_GE(
        localExchangeConsumerMaxDrivers,
        0,
        "{} must not be negative",
        kCudfLocalExchangeConsumerMaxDrivers);
  }
  // Patch 143: the host-to-device batch targets.
  if (config.find(kCudfHostToGpuBatchRows) != config.end()) {
    hostToGpuBatchRows = folly::to<int32_t>(config[kCudfHostToGpuBatchRows]);
    VELOX_USER_CHECK_GE(
        hostToGpuBatchRows, 0, "{} must not be negative", kCudfHostToGpuBatchRows);
  }
  if (config.find(kCudfHostToGpuBatchBytes) != config.end()) {
    hostToGpuBatchBytes = folly::to<int64_t>(config[kCudfHostToGpuBatchBytes]);
    VELOX_USER_CHECK_GE(
        hostToGpuBatchBytes,
        0,
        "{} must not be negative",
        kCudfHostToGpuBatchBytes);
  }
  // Patch 151: the first batch made of a table scan's host rows.
  if (config.find(kCudfScanHostBatchFirstRows) != config.end()) {
    scanHostBatchFirstRows =
        folly::to<int32_t>(config[kCudfScanHostBatchFirstRows]);
    VELOX_USER_CHECK_GE(
        scanHostBatchFirstRows,
        0,
        "{} must not be negative",
        kCudfScanHostBatchFirstRows);
  }
  if (config.find(kCudfScanHostDirectPackEnabled) != config.end()) {
    scanHostDirectPackEnabled =
        folly::to<bool>(config[kCudfScanHostDirectPackEnabled]);
  }
  // Patch 143: the CUDA wait policy.
  if (config.find(kCudfCudaDeviceSchedule) != config.end()) {
    cudaDeviceSchedule = config[kCudfCudaDeviceSchedule];
    VELOX_USER_CHECK(
        cudaDeviceSchedule == "auto" || cudaDeviceSchedule == "spin" ||
            cudaDeviceSchedule == "yield" ||
            cudaDeviceSchedule == "blocking_sync",
        "{} must be auto, spin, yield or blocking_sync: {}",
        kCudfCudaDeviceSchedule,
        cudaDeviceSchedule);
  }
  // Patch 167: the stream wait.
  if (config.find(kCudfStreamWait) != config.end()) {
    streamWait = config[kCudfStreamWait];
    VELOX_USER_CHECK(
        streamWait == "driver" || streamWait == "hybrid",
        "{} must be driver or hybrid: {}",
        kCudfStreamWait,
        streamWait);
  }
  if (config.find(kCudfStreamWaitSpinMicros) != config.end()) {
    streamWaitSpinMicros =
        folly::to<int32_t>(config[kCudfStreamWaitSpinMicros]);
    VELOX_USER_CHECK_GE(
        streamWaitSpinMicros,
        0,
        "{} must not be negative",
        kCudfStreamWaitSpinMicros);
  }
  if (config.find(kCudfStreamWaitSleepMicros) != config.end()) {
    streamWaitSleepMicros =
        folly::to<int32_t>(config[kCudfStreamWaitSleepMicros]);
    VELOX_USER_CHECK_GT(
        streamWaitSleepMicros,
        0,
        "{} must be positive",
        kCudfStreamWaitSleepMicros);
  }
  if (config.find(kCudfStreamWaitMaxSleepMicros) != config.end()) {
    streamWaitMaxSleepMicros =
        folly::to<int32_t>(config[kCudfStreamWaitMaxSleepMicros]);
    VELOX_USER_CHECK_GT(
        streamWaitMaxSleepMicros,
        0,
        "{} must be positive",
        kCudfStreamWaitMaxSleepMicros);
  }
  // Patch 142: the join build's input handling.
  if (config.find(kCudfJoinBuildDropNullKeys) != config.end()) {
    joinBuildDropNullKeys =
        folly::to<bool>(config[kCudfJoinBuildDropNullKeys]);
  }
  if (config.find(kCudfJoinBuildLocalPartitionPassThrough) != config.end()) {
    joinBuildLocalPartitionPassThrough =
        folly::to<bool>(config[kCudfJoinBuildLocalPartitionPassThrough]);
  }
  // Patch 148: the host-side drop of NULL join keys.
  if (config.find(kCudfJoinHostDropNullKeys) != config.end()) {
    joinHostDropNullKeys = folly::to<bool>(config[kCudfJoinHostDropNullKeys]);
  }
  if (config.find(kCudfJoinProbeDropNullKeys) != config.end()) {
    joinProbeDropNullKeys = folly::to<bool>(config[kCudfJoinProbeDropNullKeys]);
  }
  // Patch 111: the server-side stall timeout.
  if (config.find(kUcxExchangeServerStallTimeoutMs) != config.end()) {
    exchangeServerStallTimeoutMs =
        folly::to<int64_t>(config[kUcxExchangeServerStallTimeoutMs]);
    VELOX_USER_CHECK_GE(
        exchangeServerStallTimeoutMs,
        0,
        "{} must not be negative",
        kUcxExchangeServerStallTimeoutMs);
  }
  // Patch 107: the drain timeout.
  if (config.find(kUcxExchangeDrainTimeoutMs) != config.end()) {
    exchangeDrainTimeoutMs =
        folly::to<int64_t>(config[kUcxExchangeDrainTimeoutMs]);
    VELOX_USER_CHECK_GE(
        exchangeDrainTimeoutMs,
        0,
        "{} must not be negative",
        kUcxExchangeDrainTimeoutMs);
  }
  if (config.find(kUcxExchangeCompression) != config.end()) {
    exchangeCompression = config[kUcxExchangeCompression];
  }
  if (config.find(kUcxExchangeCompressionAllowCudaIpc) != config.end()) {
    exchangeCompressionAllowCudaIpc =
        folly::to<bool>(config[kUcxExchangeCompressionAllowCudaIpc]);
  }
  if (config.find(kUcxExchangeCompressionPipeline) != config.end()) {
    exchangeCompressionPipeline =
        folly::to<bool>(config[kUcxExchangeCompressionPipeline]);
  }
  if (config.find(kUcxExchangePageValidation) != config.end()) {
    exchangePageValidation = folly::to<bool>(config[kUcxExchangePageValidation]);
  }
  if (config.find(kCudfAsyncPoolIdleTrimEnabled) != config.end()) {
    asyncPoolIdleTrimEnabled =
        folly::to<bool>(config[kCudfAsyncPoolIdleTrimEnabled]);
  }
  // Patch 105: the per-thread stream pool growth and its wait.
  if (config.find(kCudfStreamPoolPregrowEnabled) != config.end()) {
    streamPoolPregrowEnabled =
        folly::to<bool>(config[kCudfStreamPoolPregrowEnabled]);
  }
  // Patch 154: the size of cuDF's pinned host memory pool.
  if (config.find(kCudfPinnedPoolBytes) != config.end()) {
    pinnedPoolBytes = folly::to<int64_t>(config[kCudfPinnedPoolBytes]);
    VELOX_USER_CHECK_GE(
        pinnedPoolBytes, 0, "{} must not be negative", kCudfPinnedPoolBytes);
  }
  // Patch 149: the size of a thread's stream pool.
  if (config.find(kCudfStreamPoolSize) != config.end()) {
    streamPoolSize = folly::to<int32_t>(config[kCudfStreamPoolSize]);
    VELOX_USER_CHECK_GE(
        streamPoolSize, 0, "{} must not be negative", kCudfStreamPoolSize);
  }
  if (config.find(kCudfStreamPoolWaitMaxMs) != config.end()) {
    streamPoolWaitMaxMs = folly::to<int64_t>(config[kCudfStreamPoolWaitMaxMs]);
    VELOX_USER_CHECK_GE(
        streamPoolWaitMaxMs,
        0,
        "{} must not be negative",
        kCudfStreamPoolWaitMaxMs);
  }
  // Patch 129: see CudfConfig.h.
  if (config.find(kCudfSetMembershipRewriteMaxTerms) != config.end()) {
    setMembershipRewriteMaxTerms =
        folly::to<int64_t>(config[kCudfSetMembershipRewriteMaxTerms]);
    VELOX_USER_CHECK_GE(
        setMembershipRewriteMaxTerms,
        1,
        "{} must be at least 1",
        kCudfSetMembershipRewriteMaxTerms);
  }
  // Patch 145: see CudfConfig.h.
  if (config.find(kCudfInListSetMembershipMinSize) != config.end()) {
    inListSetMembershipMinSize =
        folly::to<int32_t>(config[kCudfInListSetMembershipMinSize]);
    VELOX_USER_CHECK_GE(
        inListSetMembershipMinSize,
        0,
        "{} must not be negative",
        kCudfInListSetMembershipMinSize);
  }
  if (config.find(kCudfDeferredFreeFence) != config.end()) {
    deferredFreeFence = folly::to<bool>(config[kCudfDeferredFreeFence]);
  }
  // Patch 115: the fence's batch.
  if (config.find(kCudfDeferredFreeFenceBatchCount) != config.end()) {
    deferredFreeFenceBatchCount =
        folly::to<int32_t>(config[kCudfDeferredFreeFenceBatchCount]);
    VELOX_USER_CHECK_GE(
        deferredFreeFenceBatchCount,
        1,
        "{} must be at least 1",
        kCudfDeferredFreeFenceBatchCount);
  }
  if (config.find(kCudfDeferredFreeFenceBatchBytes) != config.end()) {
    deferredFreeFenceBatchBytes =
        folly::to<int64_t>(config[kCudfDeferredFreeFenceBatchBytes]);
    VELOX_USER_CHECK_GT(
        deferredFreeFenceBatchBytes,
        0,
        "{} must be positive",
        kCudfDeferredFreeFenceBatchBytes);
  }
  // Patch 127: the same-stream scopes of the fence.
  if (config.find(kCudfDeferredFreeFenceSameStreamScopes) != config.end()) {
    deferredFreeFenceSameStreamScopes =
        folly::to<bool>(config[kCudfDeferredFreeFenceSameStreamScopes]);
  }
  if (config.find(kCudfDeferredFreeFenceScopeOperators) != config.end()) {
    // An unknown operator name is refused here, before it reaches
    // registerCudf(), and leaves the list as it was.
    const auto& names = config[kCudfDeferredFreeFenceScopeOperators];
    (void)cudf_velox::StreamFencedResource::parseScopeOperators(names);
    deferredFreeFenceScopeOperators = names;
  }
  if (config.find(kCudfDeferredFreeFenceLargeFreeAlone) != config.end()) {
    deferredFreeFenceLargeFreeAlone =
        folly::to<bool>(config[kCudfDeferredFreeFenceLargeFreeAlone]);
  }
  if (config.find(kCudfDeferredFreeFenceOwnStreamEvents) != config.end()) {
    deferredFreeFenceOwnStreamEvents =
        folly::to<bool>(config[kCudfDeferredFreeFenceOwnStreamEvents]);
  }
  if (config.find(kCudfDeferredFreeFenceScopesTrackOnly) != config.end()) {
    deferredFreeFenceScopesTrackOnly =
        folly::to<bool>(config[kCudfDeferredFreeFenceScopesTrackOnly]);
  }
  if (config.find(kCudfDeferredFreeFencePoisonOnFree) != config.end()) {
    deferredFreeFencePoisonOnFree =
        folly::to<bool>(config[kCudfDeferredFreeFencePoisonOnFree]);
  }
  // Patch 99-failover: the managed-memory failover (ManagedFailoverResource).
  if (config.find(kCudfManagedFailoverEnabled) != config.end()) {
    managedFailoverEnabled =
        folly::to<bool>(config[kCudfManagedFailoverEnabled]);
  }
  if (config.find(kCudfManagedFailoverWaitMs) != config.end()) {
    managedFailoverWaitMs =
        folly::to<int64_t>(config[kCudfManagedFailoverWaitMs]);
    VELOX_USER_CHECK_GE(
        managedFailoverWaitMs,
        0,
        "{} must not be negative",
        kCudfManagedFailoverWaitMs);
  }
  if (config.find(kCudfManagedFailoverImmediateBytes) != config.end()) {
    managedFailoverImmediateBytes =
        folly::to<int64_t>(config[kCudfManagedFailoverImmediateBytes]);
    VELOX_USER_CHECK_GT(
        managedFailoverImmediateBytes,
        0,
        "{} must be greater than zero",
        kCudfManagedFailoverImmediateBytes);
  }
  if (config.find(kCudfManagedFailoverMaxBytes) != config.end()) {
    managedFailoverMaxBytes =
        folly::to<int64_t>(config[kCudfManagedFailoverMaxBytes]);
    VELOX_USER_CHECK_GT(
        managedFailoverMaxBytes,
        0,
        "{} must be greater than zero",
        kCudfManagedFailoverMaxBytes);
  }
  if (config.find(kCudfManagedFailoverDirectBytes) != config.end()) {
    managedFailoverDirectBytes =
        folly::to<int64_t>(config[kCudfManagedFailoverDirectBytes]);
    VELOX_USER_CHECK_GE(
        managedFailoverDirectBytes,
        0,
        "{} must not be negative",
        kCudfManagedFailoverDirectBytes);
  }
  // Patch 147: the device allocation cache (CachingDeviceResource).
  if (config.find(kCudfDeviceAllocCacheEnabled) != config.end()) {
    deviceAllocCacheEnabled =
        folly::to<bool>(config[kCudfDeviceAllocCacheEnabled]);
  }
  if (config.find(kCudfDeviceAllocCacheMaxBlockBytes) != config.end()) {
    const auto bytes =
        folly::to<int64_t>(config[kCudfDeviceAllocCacheMaxBlockBytes]);
    VELOX_USER_CHECK_GE(
        bytes,
        256,
        "{} must be at least 256, the smallest block",
        kCudfDeviceAllocCacheMaxBlockBytes);
    VELOX_USER_CHECK_LE(
        bytes,
        int64_t{1} << 30,
        "{} must be at most 1 GiB",
        kCudfDeviceAllocCacheMaxBlockBytes);
    deviceAllocCacheMaxBlockBytes = bytes;
  }
  if (config.find(kCudfDeviceAllocCacheStreamBytes) != config.end()) {
    const auto bytes =
        folly::to<int64_t>(config[kCudfDeviceAllocCacheStreamBytes]);
    VELOX_USER_CHECK_GE(
        bytes,
        0,
        "{} must not be negative",
        kCudfDeviceAllocCacheStreamBytes);
    deviceAllocCacheStreamBytes = bytes;
  }
  if (config.find(kCudfDeviceAllocCacheTotalBytes) != config.end()) {
    const auto bytes =
        folly::to<int64_t>(config[kCudfDeviceAllocCacheTotalBytes]);
    VELOX_USER_CHECK_GE(
        bytes,
        0,
        "{} must not be negative",
        kCudfDeviceAllocCacheTotalBytes);
    deviceAllocCacheTotalBytes = bytes;
  }
  if (config.find(kCudfDeviceAllocCacheIdleMs) != config.end()) {
    const auto idleMs = folly::to<int64_t>(config[kCudfDeviceAllocCacheIdleMs]);
    VELOX_USER_CHECK_GE(
        idleMs, 0, "{} must not be negative", kCudfDeviceAllocCacheIdleMs);
    deviceAllocCacheIdleMs = idleMs;
  }
  if (config.find(kCudfDeviceMemoryLimitPercent) != config.end()) {
    deviceMemoryLimitPercent =
        folly::to<int32_t>(config[kCudfDeviceMemoryLimitPercent]);
    VELOX_USER_CHECK(
        deviceMemoryLimitPercent >= 0 && deviceMemoryLimitPercent <= 100,
        "{} must be between 0 and 100: {}",
        kCudfDeviceMemoryLimitPercent,
        deviceMemoryLimitPercent);
  }
  if (config.find(kCudfManagedFailoverPreferredLocation) != config.end()) {
    managedFailoverPreferredLocation =
        config[kCudfManagedFailoverPreferredLocation];
    VELOX_USER_CHECK(
        managedFailoverPreferredLocation == "host" ||
            managedFailoverPreferredLocation == "device",
        "{} must be host or device: {}",
        kCudfManagedFailoverPreferredLocation,
        managedFailoverPreferredLocation);
  }
  if (config.find(kCudfAsyncPoolReleaseThresholdPercent) != config.end()) {
    asyncPoolReleaseThresholdPercent =
        folly::to<int32_t>(config[kCudfAsyncPoolReleaseThresholdPercent]);
    VELOX_USER_CHECK(
        asyncPoolReleaseThresholdPercent >= 0 &&
            asyncPoolReleaseThresholdPercent <= 100,
        "{} must be in [0, 100]",
        kCudfAsyncPoolReleaseThresholdPercent);
  }
  if (config.find(kUcxExchangeCompressionPipelineThreads) != config.end()) {
    exchangeCompressionPipelineThreads =
        folly::to<int32_t>(config[kUcxExchangeCompressionPipelineThreads]);
    VELOX_USER_CHECK_GT(
        exchangeCompressionPipelineThreads,
        0,
        "{} must be greater than zero",
        kUcxExchangeCompressionPipelineThreads);
  }
  if (config.find(kUcxExchangeCompressionMinBytes) != config.end()) {
    exchangeCompressionMinBytes =
        folly::to<int64_t>(config[kUcxExchangeCompressionMinBytes]);
    VELOX_USER_CHECK_GE(
        exchangeCompressionMinBytes,
        0,
        "{} must not be negative",
        kUcxExchangeCompressionMinBytes);
  }
  if (config.find(kUcxExchangeCompressionSafetyMargin) != config.end()) {
    exchangeCompressionSafetyMargin =
        folly::to<double>(config[kUcxExchangeCompressionSafetyMargin]);
    VELOX_USER_CHECK_GE(
        exchangeCompressionSafetyMargin,
        1.0,
        "{} must be at least one",
        kUcxExchangeCompressionSafetyMargin);
  }
  if (config.find(kCudfPrestoOutputEnabled) != config.end()) {
    prestoOutputEnabled = folly::to<bool>(config[kCudfPrestoOutputEnabled]);
  }
  if (config.find(kCudfPrestoOutputPageBytes) != config.end()) {
    prestoOutputPageBytes =
        folly::to<int64_t>(config[kCudfPrestoOutputPageBytes]);
    VELOX_USER_CHECK_GT(
        prestoOutputPageBytes,
        0,
        "{} must be positive",
        kCudfPrestoOutputPageBytes);
  }
  if (config.find(kCudfPrestoOutputCompression) != config.end()) {
    prestoOutputCompression = config[kCudfPrestoOutputCompression];
    VELOX_USER_CHECK(
        prestoOutputCompression == "none" || prestoOutputCompression == "lz4",
        "{} must be none or lz4, got {}",
        kCudfPrestoOutputCompression,
        prestoOutputCompression);
  }
  if (config.find(kCudfPrestoOutputMinCompressionRatio) != config.end()) {
    prestoOutputMinCompressionRatio =
        folly::to<double>(config[kCudfPrestoOutputMinCompressionRatio]);
    VELOX_USER_CHECK(
        prestoOutputMinCompressionRatio > 0 &&
            prestoOutputMinCompressionRatio <= 1,
        "{} must be in (0, 1], got {}",
        kCudfPrestoOutputMinCompressionRatio,
        prestoOutputMinCompressionRatio);
  }
  if (config.find(kCudfPrestoOutputLz4PageBytes) != config.end()) {
    prestoOutputLz4PageBytes =
        folly::to<int64_t>(config[kCudfPrestoOutputLz4PageBytes]);
    VELOX_USER_CHECK_GT(
        prestoOutputLz4PageBytes,
        0,
        "{} must be positive",
        kCudfPrestoOutputLz4PageBytes);
  }
  // Patch 150: see CudfConfig.h.
  if (config.find(kCudfPrestoOutputPartitionedEnabled) != config.end()) {
    prestoOutputPartitionedEnabled =
        folly::to<bool>(config[kCudfPrestoOutputPartitionedEnabled]);
  }
  if (config.find(kCudfPrestoOutputPartitionPendingBytes) != config.end()) {
    const auto pendingBytes =
        folly::to<int64_t>(config[kCudfPrestoOutputPartitionPendingBytes]);
    VELOX_USER_CHECK_GT(
        pendingBytes,
        0,
        "{} must be positive",
        kCudfPrestoOutputPartitionPendingBytes);
    prestoOutputPartitionPendingBytes = pendingBytes;
  }
  if (config.find(kCudfLogFallback) != config.end()) {
    logFallback = folly::to<bool>(config[kCudfLogFallback]);
  }
  if (config.find(kCudfJoinFilterVarcharCastEnabled) != config.end()) {
    joinFilterVarcharCastEnabled =
        folly::to<bool>(config[kCudfJoinFilterVarcharCastEnabled]);
  }
  // Patch 113: see CudfConfig.h.
  if (config.find(kCudfConstantArrayGatherEnabled) != config.end()) {
    constantArrayGatherEnabled =
        folly::to<bool>(config[kCudfConstantArrayGatherEnabled]);
  }
  // Patch 123: see CudfConfig.h.
  if (config.find(kCudfLookupCaseEnabled) != config.end()) {
    lookupCaseEnabled = folly::to<bool>(config[kCudfLookupCaseEnabled]);
  }
  // Patch 124: see CudfConfig.h.
  if (config.find(kCudfFirstMatchCaseEnabled) != config.end()) {
    firstMatchCaseEnabled =
        folly::to<bool>(config[kCudfFirstMatchCaseEnabled]);
  }
  if (config.find(kCudfFirstMatchCaseCseEnabled) != config.end()) {
    firstMatchCaseCseEnabled =
        folly::to<bool>(config[kCudfFirstMatchCaseCseEnabled]);
  }
  // Patch 126: see CudfConfig.h.
  if (config.find(kCudfScanRemainingFilterCastsEnabled) != config.end()) {
    scanRemainingFilterCastsEnabled =
        folly::to<bool>(config[kCudfScanRemainingFilterCastsEnabled]);
  }
  if (config.find(kCudfVarcharCastLenientInfNanEnabled) != config.end()) {
    varcharCastLenientInfNanEnabled =
        folly::to<bool>(config[kCudfVarcharCastLenientInfNanEnabled]);
  }
  if (config.find(kCudfTopNBatchSize) != config.end()) {
    topNBatchSize = folly::to<int32_t>(config[kCudfTopNBatchSize]);
  }
  if (config.find(kCudfTimestampUnit) != config.end()) {
    const auto& unit = config[kCudfTimestampUnit];
    if (unit == "s") {
      timestampUnit = cudf::type_id::TIMESTAMP_SECONDS;
    } else if (unit == "ms") {
      timestampUnit = cudf::type_id::TIMESTAMP_MILLISECONDS;
    } else if (unit == "us") {
      timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
    } else if (unit == "ns") {
      timestampUnit = cudf::type_id::TIMESTAMP_NANOSECONDS;
    } else {
      VELOX_FAIL(
          "Invalid timestamp unit: {}. Valid values are: s, ms, us, ns", unit);
    }
  }
}

} // namespace facebook::velox::cudf_velox
