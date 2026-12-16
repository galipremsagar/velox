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
#include "velox/experimental/cudf/exec/CudfConversion.h"
#include "velox/experimental/cudf/exec/CudfPrestoExchange.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/vector/CudfVector.h"

#include "velox/common/memory/ByteStream.h"
#include "velox/common/time/Timer.h"
#include "velox/exec/Task.h"
#include "velox/serializers/PrestoSerializer.h"
#include "velox/vector/VectorStream.h"

#include <cudf/stream_compaction.hpp>

#include <fmt/format.h>
#include <folly/ScopeGuard.h>
#include <glog/logging.h>

#include <algorithm>
#include <limits>
#include <typeinfo>

namespace facebook::velox::cudf_velox {
namespace {

using serializer::presto::PrestoVectorSerde;

// The Presto options exec::Exchange made for its serde.
const PrestoVectorSerde::PrestoOptions& prestoOptionsOf(
    const VectorSerde::Options* options) {
  const auto* prestoOptions =
      dynamic_cast<const PrestoVectorSerde::PrestoOptions*>(options);
  VELOX_CHECK_NOT_NULL(
      prestoOptions, "The exchange was not made with Presto serde options");
  return *prestoOptions;
}

std::vector<cudf::size_type> toCudfIndices(
    const std::vector<column_index_t>& channels,
    const RowTypePtr& rowType) {
  std::vector<cudf::size_type> indices;
  indices.reserve(channels.size());
  for (const auto channel : channels) {
    VELOX_CHECK_LT(
        channel,
        rowType->size(),
        "Join key column is outside the row type of the exchange");
    indices.push_back(static_cast<cudf::size_type>(channel));
  }
  return indices;
}

// The arena the batches of a query gather their pages in, or nullptr when the
// query config switches pinned staging off.
ExchangeStagingArena* stagingArenaOf(const core::QueryConfig& queryConfig) {
  const auto bytes = queryConfig.get<int64_t>(
      CudfConfig::kCudfPrestoExchangePinnedStagingBytes,
      CudfConfig::getInstance().prestoExchangePinnedStagingBytes);
  VELOX_USER_CHECK_GE(
      bytes,
      0,
      "{} must not be negative",
      CudfConfig::kCudfPrestoExchangePinnedStagingBytes);
  return bytes > 0 ? &ExchangeStagingArena::instance() : nullptr;
}

const char* refusalStat(PrestoPageDecoder::Refusal refusal) {
  switch (refusal) {
    case PrestoPageDecoder::Refusal::kEncoding:
      return CudfPrestoExchange::kHostPagesEncoding;
    case PrestoPageDecoder::Refusal::kSize:
      return CudfPrestoExchange::kHostPagesSize;
    case PrestoPageDecoder::Refusal::kDevice:
      return CudfPrestoExchange::kHostPagesDevice;
    default:
      return CudfPrestoExchange::kHostPagesFormat;
  }
}

} // namespace

// static
bool CudfPrestoExchange::isEnabled(const core::QueryConfig& config) {
  return config.get<bool>(
      CudfConfig::kCudfPrestoExchangeGpuDecodeEnabled,
      CudfConfig::getInstance().prestoExchangeGpuDecodeEnabled);
}

// static
std::optional<std::string> CudfPrestoExchange::cpuFallbackReason(
    const exec::Operator& exchange,
    const core::PlanNodePtr& planNode,
    const core::QueryConfig& config) {
  if (!isEnabled(config)) {
    return fmt::format(
        "disabled by {}", CudfConfig::kCudfPrestoExchangeGpuDecodeEnabled);
  }
  // A subclass of exec::Exchange reads its pages its own way.
  if (typeid(exchange) != typeid(exec::Exchange)) {
    return std::string("not the exchange operator of the in-memory transport");
  }
  const auto* node = dynamic_cast<const core::ExchangeNode*>(planNode.get());
  if (node == nullptr) {
    return std::string("not an exchange plan node");
  }
  if (dynamic_cast<const core::MergeExchangeNode*>(planNode.get()) != nullptr) {
    return std::string("merge exchange");
  }
  if (node->serdeKind() != VectorSerde::kindName(VectorSerde::Kind::kPresto)) {
    return fmt::format("{} serde", node->serdeKind());
  }
  // exec::Exchange reads its pages with the defaults of the Presto options
  // and the query's shuffle compression, which no column format depends on.
  const PrestoVectorSerde::PrestoOptions options{};
  return PrestoPageDecoder::unsupportedReason(node->outputType(), options);
}

// static
std::unique_ptr<CudfPrestoExchange> CudfPrestoExchange::replace(
    exec::Exchange& exchange,
    int32_t operatorId,
    exec::DriverCtx* driverCtx,
    const std::shared_ptr<const core::ExchangeNode>& exchangeNode,
    const std::vector<column_index_t>& deadNullKeyChannels) {
  // exec::Exchange has no accessor for its client. The member is protected,
  // so a class derived from it may name it, and the pointer to it applies to
  // any exec::Exchange.
  auto& client = exchange.*(&CudfPrestoExchange::exchangeClient_);
  VELOX_CHECK_NOT_NULL(client, "The exchange to replace has no client");
  // The client moves over only once the operator exists: if making it
  // throws, 'exchange' still closes the client.
  auto replacement = std::make_unique<CudfPrestoExchange>(
      operatorId, driverCtx, exchangeNode, client, deadNullKeyChannels);
  client.reset();
  return replacement;
}

CudfPrestoExchange::CudfPrestoExchange(
    int32_t operatorId,
    exec::DriverCtx* driverCtx,
    const std::shared_ptr<const core::ExchangeNode>& exchangeNode,
    std::shared_ptr<exec::InMemoryExchangeClient> exchangeClient,
    const std::vector<column_index_t>& deadNullKeyChannels)
    : exec::Exchange(
          operatorId,
          driverCtx,
          exchangeNode,
          std::move(exchangeClient),
          kOperatorType),
      NvtxHelper(
          nvtx3::rgb{255, 140, 0}, // Orange
          operatorId,
          fmt::format("[{}]", exchangeNode->id())),
      targetRows_(preferredGpuBatchSizeRows(driverCtx->queryConfig())),
      targetBytes_(CudfConfig::getInstance().hostToGpuBatchBytes),
      timestampTimeZone_(
          driverCtx->queryConfig().get<std::string>(
              core::QueryConfig::kSessionTimezone)),
      deadNullKeys_(toCudfIndices(deadNullKeyChannels, outputType_)),
      decoder_(
          outputType_,
          prestoOptionsOf(serdeOptions_.get()),
          pool(),
          stagingArenaOf(driverCtx->queryConfig())) {}

void CudfPrestoExchange::takeCurrentPages() {
  if (currentPages_.empty()) {
    return;
  }
  uint64_t rawInputBytes{0};
  for (auto& page : currentPages_) {
    if (page == nullptr) {
      continue;
    }
    PendingPage pending;
    pending.bytes = page->getIOBuf();
    const auto summary = PrestoPageDecoder::summarize(*pending.bytes);
    pending.numRows = summary.numRows;
    // A page whose headers do not parse counts with its bytes on the wire,
    // so that it fills a batch all the same.
    pending.numBytes =
        summary.valid ? summary.numBytes : static_cast<int64_t>(page->size());
    rawInputBytes += page->size();
    pending.page = std::move(page);
    pendingRows_ += pending.numRows;
    pendingBytes_ += pending.numBytes;
    pending_.push_back(std::move(pending));
  }
  currentPages_.clear();
  stats_.wlock()->rawInputBytes += rawInputBytes;
}

bool CudfPrestoExchange::batchDue() const {
  if (pending_.empty()) {
    return false;
  }
  return hostNext_ || atEnd_ || pendingRows_ >= targetRows_ ||
      (targetBytes_ > 0 && pendingBytes_ >= targetBytes_) ||
      pendingBytes_ >= PrestoPageDecoder::kMaxBatchBytes;
}

exec::BlockingReason CudfPrestoExchange::isBlocked(ContinueFuture* future) {
  // The base class fetches when it holds no page, and would wait for the
  // next one with a batch due.
  if (batchDue()) {
    return exec::BlockingReason::kNotBlocked;
  }
  return exec::Exchange::isBlocked(future);
}

bool CudfPrestoExchange::isFinished() {
  return exec::Exchange::isFinished() && pending_.empty();
}

RowVectorPtr CudfPrestoExchange::getOutput() {
  ensureCudaContextForThread();
  VELOX_NVTX_OPERATOR_FUNC_RANGE();
  takeCurrentPages();
  // Every round releases pending pages or hands them to the Presto
  // deserializer, which releases them in the next round.
  while (batchDue()) {
    auto output = hostNext_ ? decodeOnHost() : decodeOnDevice();
    if (output != nullptr) {
      return output;
    }
  }
  return nullptr;
}

void CudfPrestoExchange::noteRefusal() {
  hostNext_ = true;
  hostReason_ = decoder_.refusal();
  if (!refusalLogged_) {
    refusalLogged_ = true;
    LOG(INFO) << "CudfPrestoExchange of plan node " << planNodeId()
              << " in task " << operatorCtx_->task()->taskId()
              << " deserializes pages on the CPU: it received "
              << decoder_.refusalMessage();
  }
}

void CudfPrestoExchange::releasePending(size_t numPages) {
  VELOX_CHECK_LE(numPages, pending_.size());
  for (size_t i = 0; i < numPages; ++i) {
    pendingRows_ -= pending_[i].numRows;
    pendingBytes_ -= pending_[i].numBytes;
  }
  pending_.erase(pending_.begin(), pending_.begin() + numPages);
}

int64_t CudfPrestoExchange::nextBatchBytes() const {
  int64_t numRows{0};
  int64_t numBytes{0};
  for (const auto& pending : pending_) {
    if (numRows >= targetRows_ ||
        (targetBytes_ > 0 && numBytes >= targetBytes_)) {
      break;
    }
    numRows += pending.numRows;
    numBytes += pending.numBytes;
  }
  return numBytes;
}

RowVectorPtr CudfPrestoExchange::decodeOnDevice() {
  // A buffer of the arena is held for the batch in flight only, so that the
  // arena serves the operators that are decoding. Pool memory stays with the
  // decoder, for a batch that finds the arena full.
  SCOPE_EXIT {
    if (decoder_.stagingPinned()) {
      decoder_.releaseMemory();
    }
  };
  uint64_t stageNanos{0};
  size_t numStaged{0};
  bool refused{false};
  {
    NanosecondWallTimer timer(&stageNanos);
    decoder_.clear(nextBatchBytes());
    for (; numStaged < pending_.size(); ++numStaged) {
      // The batch ends with the page that takes it to its rows or bytes; the
      // pages behind it wait for the next one.
      if (decoder_.numRows() >= targetRows_ ||
          (targetBytes_ > 0 && decoder_.numBytes() >= targetBytes_)) {
        break;
      }
      const auto result = decoder_.stage(*pending_[numStaged].bytes);
      if (result != PrestoPageDecoder::StageResult::kStaged) {
        refused = result == PrestoPageDecoder::StageResult::kRefused;
        break;
      }
    }
  }
  if (refused) {
    // The refused page and the pages behind it go to the Presto deserializer
    // once the pages before it are decoded.
    noteRefusal();
  }
  if (numStaged == 0) {
    VELOX_CHECK(refused, "A device batch must take its first page");
    return nullptr;
  }

  auto stream = cudfGlobalStreamPool().get_stream();
  uint64_t decodeNanos{0};
  std::unique_ptr<cudf::table> table;
  {
    NanosecondWallTimer timer(&decodeNanos);
    table = decoder_.decode(stream, get_output_mr(), get_temp_mr());
  }
  if (table == nullptr) {
    // The device found what the host could not see in the headers. Nothing
    // was released: every pending page goes to the Presto deserializer.
    noteRefusal();
    return nullptr;
  }

  const int64_t numRows = decoder_.numRows();
  const int64_t numBytes = decoder_.numBytes();
  const bool copied = numRows > 0 && outputType_->size() > 0;
  {
    auto lockedStats = stats_.wlock();
    lockedStats->rawInputPositions += numRows;
    lockedStats->addInputVector(numBytes, numRows);
    lockedStats->addRuntimeStat(
        kDevicePages, RuntimeCounter(decoder_.numPages()));
    lockedStats->addRuntimeStat(
        kDeviceBytes, RuntimeCounter(numBytes, RuntimeCounter::Unit::kBytes));
    lockedStats->addRuntimeStat(
        kHostToDeviceCopies, RuntimeCounter(copied ? 1 : 0));
    lockedStats->addRuntimeStat(
        kPinnedStagingBatches,
        RuntimeCounter(decoder_.stagingPinned() ? 1 : 0));
    lockedStats->addRuntimeStat(
        kStageWallNanos,
        RuntimeCounter(
            static_cast<int64_t>(stageNanos), RuntimeCounter::Unit::kNanos));
    lockedStats->addRuntimeStat(
        kDecodeWallNanos,
        RuntimeCounter(
            static_cast<int64_t>(decodeNanos), RuntimeCounter::Unit::kNanos));
  }
  releasePending(numStaged);
  return makeOutput(std::move(table), numRows, stream);
}

RowVectorPtr CudfPrestoExchange::decodeOnHost() {
  auto* serde = getSerde();
  RowVectorPtr rows;
  size_t numDecoded{0};
  int64_t numRows{0};
  for (; numDecoded < pending_.size(); ++numDecoded) {
    auto& pending = pending_[numDecoded];
    // One vector holds the rows of the batch.
    if (numDecoded > 0 &&
        numRows + pending.numRows > std::numeric_limits<vector_size_t>::max()) {
      break;
    }
    BufferInputStream input(byteRangesFromIOBuf(pending.bytes.get()));
    while (!input.atEnd()) {
      serde->deserialize(
          &input,
          pool(),
          outputType_,
          &rows,
          rows == nullptr ? 0 : rows->size(),
          serdeOptions_.get());
    }
    numRows = rows == nullptr ? 0 : rows->size();
  }

  {
    auto lockedStats = stats_.wlock();
    lockedStats->rawInputPositions += numRows;
    lockedStats->addInputVector(
        rows == nullptr ? 0 : rows->estimateFlatSize(), numRows);
    lockedStats->addRuntimeStat(
        kHostPages, RuntimeCounter(static_cast<int64_t>(numDecoded)));
    lockedStats->addRuntimeStat(
        refusalStat(hostReason_),
        RuntimeCounter(static_cast<int64_t>(numDecoded)));
  }
  releasePending(numDecoded);
  hostNext_ = false;
  if (numRows == 0) {
    return nullptr;
  }

  auto stream = cudfGlobalStreamPool().get_stream();
  std::unique_ptr<cudf::table> table;
  if (rows->childrenSize() == 0) {
    // A cuDF table without columns has no row count; the vector carries it.
    table = std::make_unique<cudf::table>();
  } else {
    // The conversion waits for the stream before it releases the host rows.
    table = with_arrow::toCudfTable(
        rows, rows->pool(), stream, get_output_mr(), timestampTimeZone_);
    VELOX_CHECK_NOT_NULL(table);
  }
  return makeOutput(std::move(table), numRows, stream);
}

RowVectorPtr CudfPrestoExchange::makeOutput(
    std::unique_ptr<cudf::table> table,
    int64_t numRows,
    cuda::stream_ref stream) {
  if (numRows == 0) {
    return nullptr;
  }
  if (!deadNullKeys_.empty() && outputType_->size() > 0) {
    // The null counts come with the columns: no kernel runs for a batch
    // whose keys have no NULL.
    const bool anyNullKey = std::any_of(
        deadNullKeys_.begin(), deadNullKeys_.end(), [&](cudf::size_type key) {
          return table->get_column(key).null_count() > 0;
        });
    if (anyNullKey) {
      auto kept = cudf::drop_nulls(
          table->view(), deadNullKeys_, stream, get_output_mr());
      const int64_t numKept = kept->num_rows();
      if (numKept < numRows) {
        // Under the name CudfFromVelox reports its host drop with, so that
        // the rows dropped before the join add up whichever operator fed it.
        stats_.wlock()->addRuntimeStat(
            CudfFromVelox::kDroppedNullKeyRows,
            RuntimeCounter(numRows - numKept));
      }
      // The batch as decoded is freed on 'stream', behind the kernels that
      // read it.
      table = std::move(kept);
      numRows = numKept;
      if (numRows == 0) {
        return nullptr;
      }
    }
  }
  return std::make_shared<CudfVector>(
      pool(),
      outputType_,
      static_cast<vector_size_t>(numRows),
      std::move(table),
      stream);
}

void CudfPrestoExchange::close() {
  pending_.clear();
  pendingRows_ = 0;
  pendingBytes_ = 0;
  decoder_.releaseMemory();
  exec::Exchange::close();
}

} // namespace facebook::velox::cudf_velox
