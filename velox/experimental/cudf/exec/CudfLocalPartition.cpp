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
#include "velox/experimental/cudf/exec/CudfLocalPartition.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/VeloxHashPartition.h"
#include "velox/experimental/cudf/vector/CudfVector.h"

#include "velox/core/PlanNode.h"
#include "velox/exec/HashPartitionFunction.h"
#include "velox/exec/RoundRobinPartitionFunction.h"
#include "velox/exec/Task.h"

#include <cudf/copying.hpp>
#include <cudf/partitioning.hpp>

#include <limits>

namespace facebook::velox::cudf_velox {

namespace {
// Hash partitioning follows velox::exec::HashPartitionFunction exactly (see
// VeloxHashPartition.h): the remote exchange uses the raw Velox hash and the
// local exchange Velox's re-mixed localExchangeHash(), which keeps the two
// uncorrelated (no empty local drivers for divisible partition counts) and
// lets CPU and GPU producers of one exchange agree on every key's consumer.

template <class... Deriveds, class Base>
bool isAnyOf(const Base* p) {
  return ((dynamic_cast<const Deriveds*>(p) != nullptr) || ...);
}

int64_t retainedBytes(const CudfVector& vector) {
  const auto bytes = vector.retainedSize();
  VELOX_CHECK_LE(
      bytes,
      std::numeric_limits<int64_t>::max(),
      "CudfVector is too large for local exchange byte accounting");
  return static_cast<int64_t>(bytes);
}
} // namespace

bool CudfLocalPartition::shouldReplace(
    const std::shared_ptr<const core::LocalPartitionNode>& planNode) {
  // Only replace for Hash, Round Robin, and Round Robin Row-Wise Partitioning.
  if (isAnyOf<
          exec::HashPartitionFunctionSpec,
          exec::RoundRobinPartitionFunctionSpec,
          core::GatherPartitionFunctionSpec>(
          &planNode->partitionFunctionSpec())) {
    return true;
  }
  std::string spec = planNode->partitionFunctionSpec().toString();
  if (spec.find("ROUND ROBIN ROW") != std::string::npos) {
    return true;
  }
  LOG(WARNING) << "CudfLocalPartition unsupported spec = " << spec;
  return false;
}

namespace {

// Where the rows of a plan node go.
enum class RowConsumer {
  kNotFound, // the node is not in this subtree
  kPassThrough, // only filters and projections so far
  kJoinBuild, // the build side of a hash join
  kOther, // anything else
};

// Finds 'targetId' below 'node' and classifies the first node above it that
// is not a filter or a projection.
RowConsumer findRowConsumer(
    const core::PlanNode& node,
    const core::PlanNodeId& targetId) {
  const auto& sources = node.sources();
  for (size_t i = 0; i < sources.size(); ++i) {
    const auto& source = sources[i];
    if (source == nullptr) {
      continue;
    }
    const auto below = source->id() == targetId
        ? RowConsumer::kPassThrough
        : findRowConsumer(*source, targetId);
    if (below == RowConsumer::kNotFound) {
      continue;
    }
    if (below != RowConsumer::kPassThrough) {
      return below;
    }
    if (dynamic_cast<const core::HashJoinNode*>(&node) != nullptr) {
      return i == 1 ? RowConsumer::kJoinBuild : RowConsumer::kOther;
    }
    if (dynamic_cast<const core::ProjectNode*>(&node) != nullptr ||
        dynamic_cast<const core::FilterNode*>(&node) != nullptr) {
      return RowConsumer::kPassThrough;
    }
    return RowConsumer::kOther;
  }
  return RowConsumer::kNotFound;
}

} // namespace

bool localPartitionFeedsJoinBuild(
    const core::PlanNodePtr& planRoot,
    const core::PlanNodeId& localPartitionId) {
  return planRoot != nullptr &&
      findRowConsumer(*planRoot, localPartitionId) == RowConsumer::kJoinBuild;
}

CudfLocalPartition::CudfLocalPartition(
    int32_t operatorId,
    exec::DriverCtx* ctx,
    const std::shared_ptr<const core::LocalPartitionNode>& planNode)
    : CudfOperatorBase(
          operatorId,
          ctx,
          planNode->outputType(),
          planNode->id(),
          "CudfLocalPartition",
          nvtx3::rgb{255, 215, 0}, // Gold
          NvtxMethodFlag::kAll,
          std::nullopt,
          planNode),
      queues_{
          ctx->task->getLocalExchangeQueues(ctx->splitGroupId, planNode->id())},
      numPartitions_{queues_.size()} {
  // The partition keys come from the spec object: exec::HashPartitionFunctionSpec
  // exposes its key channels (kConstantChannel for a constant key) and the
  // constant values, so a spec such as HASH(c0, 'literal') or the key-less
  // HASH() is handled exactly as the Velox LocalPartition handles it.
  std::string spec = planNode->partitionFunctionSpec().toString();
  auto* hashFunctionSpec = dynamic_cast<const exec::HashPartitionFunctionSpec*>(
      &planNode->partitionFunctionSpec());

  if (hashFunctionSpec) {
    const auto& inputType = hashFunctionSpec->inputType();
    const auto& rowType = planNode->outputType();
    const auto& constants = hashFunctionSpec->constValues();
    size_t constIndex = 0;
    for (const auto channel : hashFunctionSpec->keyChannels()) {
      if (channel == kConstantChannel) {
        VELOX_CHECK_LT(
            constIndex,
            constants.size(),
            "constant partition key value missing");
        const auto& value = constants[constIndex++];
        hashKeyChannels_.push_back(kConstantChannel);
        hashKeyTypes_.push_back(value->type());
        hashKeyConstants_.push_back(value);
        continue;
      }
      const auto fieldIndex = rowType->getChildIdx(inputType->nameOf(channel));
      hashKeyChannels_.push_back(fieldIndex);
      hashKeyTypes_.push_back(rowType->childAt(fieldIndex));
      partitionKeyIndices_.push_back(fieldIndex);
    }
    VELOX_CHECK_EQ(
        constIndex, constants.size(), "unused constant partition key values");
    partitionFunctionType_ = PartitionFunctionType::kHash;
    // Patch 142: a join build merges the batches of all its drivers into one
    // table per task, so which driver gets which key does not matter: hand
    // whole batches round, instead of hashing, scattering and deep-copying
    // every batch into one piece per driver.
    if (numPartitions_ > 1 &&
        CudfConfig::getInstance().joinBuildLocalPartitionPassThrough &&
        localPartitionFeedsJoinBuild(
            ctx->task->planFragment().planNode, planNode->id())) {
      partitionFunctionType_ = PartitionFunctionType::kRoundRobin;
    }
  } else if (
      dynamic_cast<const exec::RoundRobinPartitionFunctionSpec*>(
          &planNode->partitionFunctionSpec()) &&
      numPartitions_ > 1) {
    partitionFunctionType_ = PartitionFunctionType::kRoundRobin;
  } else if (
      numPartitions_ > 1 && spec.find("ROUND ROBIN ROW") != std::string::npos) {
    partitionFunctionType_ = PartitionFunctionType::kRoundRobinRow;
  }
  VELOX_CHECK(
      numPartitions_ == 1 ||
      partitionFunctionType_ == PartitionFunctionType::kHash ||
      partitionFunctionType_ == PartitionFunctionType::kRoundRobin ||
      partitionFunctionType_ == PartitionFunctionType::kRoundRobinRow);

  // Since we're replacing the LocalPartition with CudfLocalPartition, the
  // number of producers is already set. Adding producer only adds to a counter
  // which we don't have to do again.
  // Normally, this is what we'd have to do:
  // for (auto& queue : queues_) {
  //   queue->addProducer();
  // }
}

void CudfLocalPartition::recordOutputStats(RowVectorPtr& input) {
  {
    auto lockedStats = stats_.wlock();
    lockedStats->addOutputVector(input->estimateFlatSize(), input->size());
  }
}

void CudfLocalPartition::flushVectorPool() {
  // We reuse the LocalExchangeQueue from the CPU implementation. That impl
  // stores used vectors in a vector pool for the CPU LocalPartition to re-use.
  // CudfLocalPartition does not need it and does not extract it. This results
  // in unnecessary extension of the lifetimes of vectors that were exchanged,
  // resulting in kind of a memory leak.
  // This is a hack to forcefully flush the vector pools.

  for (auto& queue : queues_) {
    queue->getVector();
  }
}

void CudfLocalPartition::enqueuePartition(
    int partitionIndex,
    const CudfVectorPtr& cudfVector) {
  if (cudfVector->size() == 0) {
    // Skip empty partitions.
    return;
  }

  ContinueFuture future;
  auto blockingReason = queues_[partitionIndex]->enqueue(
      cudfVector, retainedBytes(*cudfVector), &future);
  if (blockingReason != exec::BlockingReason::kNotBlocked) {
    blockingReasons_.push_back(blockingReason);
    futures_.push_back(std::move(future));
  }
}

void CudfLocalPartition::doAddInput(RowVectorPtr input) {
  flushVectorPool();
  recordOutputStats(input);
  auto cudfVector = std::dynamic_pointer_cast<CudfVector>(input);
  VELOX_CHECK(cudfVector, "Input must be a CudfVector");
  auto stream = cudfVector->stream();

  if (numPartitions_ > 1) {
    if (partitionFunctionType_ == PartitionFunctionType::kRoundRobin) {
      const auto partition = counter_ % numPartitions_;
      ++counter_;
      enqueuePartition(partition, cudfVector);
      return;
    }
    if (partitionFunctionType_ == PartitionFunctionType::kHash) {
      // HASH() without keys or with constant keys only: one queue for every
      // row, as exec::HashPartitionFunction assigns it.
      if (const auto single = veloxConstantKeysPartition(
              hashKeyChannels_,
              hashKeyConstants_,
              static_cast<uint32_t>(numPartitions_),
              /*localExchange=*/true)) {
        enqueuePartition(static_cast<int>(*single), cudfVector);
        return;
      }
    }
    auto [partitionedTable, partitionOffsets] = [&]() {
      auto tableView = cudfVector->getTableView();
      // Partition exactly as the Velox LocalPartition would (its local
      // exchange hash), so that CPU and GPU producers of one local exchange
      // agree on the consumer of every key.
      if (partitionFunctionType_ == PartitionFunctionType::kHash) {
        return veloxHashPartition(
            tableView,
            hashKeyChannels_,
            hashKeyTypes_,
            hashKeyConstants_,
            static_cast<uint32_t>(numPartitions_),
            /*localExchange=*/true,
            pool(),
            stream,
            get_temp_mr());
      } else if (
          partitionFunctionType_ == PartitionFunctionType::kRoundRobinRow) {
        auto result = cudf::round_robin_partition(
            tableView, numPartitions_, counter_, stream, get_temp_mr());
        counter_ = (counter_ + cudfVector->size()) % numPartitions_;
        return result;
      }
      VELOX_FAIL("Unsupported partition function");
    }();

    // cuDF partitioning APIs return num_partitions + 1 offsets where:
    // - offsets[i] is the starting row index for partition i
    // - offsets[num_partitions] is the total row count
    VELOX_CHECK(partitionOffsets.size() == numPartitions_ + 1);
    VELOX_CHECK(partitionOffsets[0] == 0);

    // cudf::split expects split points (excluding first 0 and last totalRows).
    // Erase first element (always 0) and last element (total row count).
    partitionOffsets.erase(partitionOffsets.begin());
    partitionOffsets.pop_back();

    auto partitionedTables =
        cudf::split(partitionedTable->view(), partitionOffsets, stream);

    // DM: We should investigate if keeping partitionedTables alive and using
    // the table view in partitionData is more efficient than creating a new
    // table each time. Currently out of scope because it would need a new
    // type of RowVector that can hold a table view and shared_ptr to the
    // table.
    for (int i = 0; i < numPartitions_; ++i) {
      auto partitionData = partitionedTables[i];
      if (partitionData.num_rows() == 0) {
        continue;
      }

      auto partitionCudfVector = std::make_shared<CudfVector>(
          pool(),
          outputType_,
          partitionData.num_rows(),
          std::make_unique<cudf::table>(partitionData, stream, get_output_mr()),
          stream);
      enqueuePartition(i, partitionCudfVector);
    }
  } else {
    // Single partition case.
    ContinueFuture future;
    auto blockingReason =
        queues_[0]->enqueue(input, retainedBytes(*cudfVector), &future);
    if (blockingReason != exec::BlockingReason::kNotBlocked) {
      blockingReasons_.push_back(blockingReason);
      futures_.push_back(std::move(future));
    }
  }
}

exec::BlockingReason CudfLocalPartition::isBlocked(ContinueFuture* future) {
  if (!futures_.empty()) {
    auto blockingReason = blockingReasons_.front();
    *future = folly::collectAll(futures_.begin(), futures_.end()).unit();
    futures_.clear();
    blockingReasons_.clear();
    return blockingReason;
  }

  return exec::BlockingReason::kNotBlocked;
}

void CudfLocalPartition::doNoMoreInput() {
  Operator::noMoreInput();
  for (const auto& queue : queues_) {
    queue->noMoreData();
  }
}

bool CudfLocalPartition::isFinished() {
  if (!futures_.empty() || !noMoreInput_) {
    return false;
  }
  flushVectorPool();

  return true;
}

} // namespace facebook::velox::cudf_velox
