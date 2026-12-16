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

#include "velox/experimental/cudf/exec/NvtxHelper.h"
#include "velox/experimental/cudf/exec/PrestoPageDecoder.h"

#include "velox/core/PlanNode.h"
#include "velox/core/QueryConfig.h"
#include "velox/exec/Exchange.h"

#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <cuda/stream>

#include <folly/io/IOBuf.h>

#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace facebook::velox::cudf_velox {

/// Receives the Presto pages of an exchange as exec::Exchange does and
/// decodes them on the device (Patch 152).
///
/// Takes the place of exec::Exchange and the CudfFromVelox behind it at the
/// head of a GPU pipeline: for a plain exchange (not a merge exchange) with
/// the Presto serde whose columns all have a flat Presto encoding and whose
/// next operator takes device batches. It is an exec::Exchange in everything
/// but getOutput(): the splits, the calls of the exchange client, the queue's
/// back pressure and the runtime stats of the client and of the shuffle are
/// the base class's.
///
/// The received pages are gathered until they hold the rows or bytes of a
/// device batch (cudf.host_to_gpu_batch_rows / cudf.host_to_gpu_batch_bytes,
/// as CudfFromVelox gathers host batches) or the exchange ends, and are then
/// decoded together by PrestoPageDecoder. A page the decoder refuses (a
/// dictionary, RLE or nested block, a header that does not parse) goes to
/// the Presto deserializer and the host-to-device conversion of
/// CudfFromVelox: the pages before it in the batch are decoded on the device
/// first, then that page and the rest of the batch on the CPU, so the rows
/// keep the order of the pages.
///
/// Rows with a NULL in a join key that makes them dead for the join they
/// feed (see findDeadNullJoinKeys()) are dropped on the device right after
/// the decode, where CudfFromVelox drops them on the host.
class CudfPrestoExchange : public exec::Exchange, public NvtxHelper {
 public:
  static constexpr const char* kOperatorType{"CudfPrestoExchange"};

  /// Runtime stats, one entry per batch: the Presto pages and the bytes of
  /// their bodies decoded on the device, the host-to-device copies made for
  /// them, and the wall time of the host work (headers, checksum,
  /// decompression, gathering) and of the device work, the wait included.
  static constexpr const char* kDevicePages{"cudfPrestoExchangeDevicePages"};
  static constexpr const char* kDeviceBytes{"cudfPrestoExchangeDeviceBytes"};
  static constexpr const char* kHostToDeviceCopies{
      "cudfPrestoExchangeHostToDeviceCopies"};
  static constexpr const char* kStageWallNanos{
      "cudfPrestoExchangeStageWallNanos"};
  static constexpr const char* kDecodeWallNanos{
      "cudfPrestoExchangeDecodeWallNanos"};
  /// Runtime stat, one entry per batch decoded on the device: 1 when its page
  /// bodies were gathered in pinned host memory (ExchangeStagingArena,
  /// cudf.presto_exchange_pinned_staging_bytes), 0 when in pool memory.
  static constexpr const char* kPinnedStagingBatches{
      "cudfPrestoExchangePinnedStagingBatches"};

  /// Runtime stats, one entry per batch decoded by the Presto deserializer:
  /// the serialized pages of the batch, and the same number under the reason
  /// the device decode was given up for (PrestoPageDecoder::Refusal).
  static constexpr const char* kHostPages{"cudfPrestoExchangeHostPages"};
  static constexpr const char* kHostPagesEncoding{
      "cudfPrestoExchangeHostPagesEncoding"};
  static constexpr const char* kHostPagesFormat{
      "cudfPrestoExchangeHostPagesFormat"};
  static constexpr const char* kHostPagesSize{
      "cudfPrestoExchangeHostPagesSize"};
  static constexpr const char* kHostPagesDevice{
      "cudfPrestoExchangeHostPagesDevice"};

  /// Whether cudf.presto_exchange_gpu_decode_enabled allows the operator
  /// under 'config'.
  static bool isEnabled(const core::QueryConfig& config);

  /// Returns why 'exchange', the operator built from 'planNode', keeps
  /// deserializing its pages on the CPU under the query's configuration, or
  /// nullopt when this operator can take its place.
  static std::optional<std::string> cpuFallbackReason(
      const exec::Operator& exchange,
      const core::PlanNodePtr& planNode,
      const core::QueryConfig& config);

  /// Makes the operator that takes the place of 'exchange', which has not
  /// run yet, and moves the exchange client over to it: 'exchange' is
  /// destroyed when it leaves the driver, and an exec::Exchange closes the
  /// client it holds. 'deadNullKeyChannels' are the columns in which a NULL
  /// makes a row dead for the hash join the rows feed; empty keeps every
  /// row.
  static std::unique_ptr<CudfPrestoExchange> replace(
      exec::Exchange& exchange,
      int32_t operatorId,
      exec::DriverCtx* driverCtx,
      const std::shared_ptr<const core::ExchangeNode>& exchangeNode,
      const std::vector<column_index_t>& deadNullKeyChannels);

  CudfPrestoExchange(
      int32_t operatorId,
      exec::DriverCtx* driverCtx,
      const std::shared_ptr<const core::ExchangeNode>& exchangeNode,
      std::shared_ptr<exec::InMemoryExchangeClient> exchangeClient,
      const std::vector<column_index_t>& deadNullKeyChannels);

  /// Returns the next device batch, or nullptr while the received pages do
  /// not fill one.
  RowVectorPtr getOutput() override;

  /// Not blocked while a batch is due; otherwise as exec::Exchange.
  exec::BlockingReason isBlocked(ContinueFuture* future) override;

  bool isFinished() override;

  void close() override;

 private:
  // A received page that waits for its batch.
  struct PendingPage {
    std::unique_ptr<exec::SerializedPageBase> page;
    // The bytes of 'page'. Declared after it, so that they are released
    // first.
    std::unique_ptr<folly::IOBuf> bytes;
    // What the headers of the Presto pages inside say.
    int64_t numRows{0};
    int64_t numBytes{0};
  };

  // Moves the pages the base class dequeued to the pending ones.
  void takeCurrentPages();

  // True when the pending pages are to be decoded now: they fill a batch,
  // the exchange is at its end, or they wait for the Presto deserializer.
  bool batchDue() const;

  // Decodes the pending pages on the device, up to the first one the decoder
  // refuses or does not have room for. Returns nullptr when no row is left,
  // or when the pages go to the Presto deserializer instead.
  RowVectorPtr decodeOnDevice();

  // Deserializes the pending pages with the Presto serde and converts the
  // rows as CudfFromVelox does. Returns nullptr when no row is left.
  RowVectorPtr decodeOnHost();

  // Drops the rows that are dead for the join the rows feed and wraps the
  // rest. Returns nullptr when no row is left.
  RowVectorPtr makeOutput(
      std::unique_ptr<cudf::table> table,
      int64_t numRows,
      cuda::stream_ref stream);

  // Hands the pending pages from the first one on to the Presto deserializer
  // for the reason the decoder gives.
  void noteRefusal();

  // Releases the first 'numPages' pending pages.
  void releasePending(size_t numPages);

  // The bytes of the page bodies the next device batch takes: the pending
  // pages up to the one that reaches the rows or the bytes of a batch.
  int64_t nextBatchBytes() const;

  // The rows and, when positive, the bytes of a device batch.
  const int64_t targetRows_;
  const int64_t targetBytes_;
  // The session time zone, which the host-to-device conversion of the pages
  // decoded on the CPU names in its Arrow schema.
  const std::optional<std::string> timestampTimeZone_;
  // The columns in which a NULL makes a row dead for the join the rows feed.
  const std::vector<cudf::size_type> deadNullKeys_;

  PrestoPageDecoder decoder_;

  std::deque<PendingPage> pending_;
  int64_t pendingRows_{0};
  int64_t pendingBytes_{0};

  // True when the first pending page was refused by the decoder: the pending
  // pages are then deserialized on the CPU, for 'hostReason_'.
  bool hostNext_{false};
  PrestoPageDecoder::Refusal hostReason_{PrestoPageDecoder::Refusal::kNone};
  // True once a refusal was logged; one line per operator says why.
  bool refusalLogged_{false};
};

} // namespace facebook::velox::cudf_velox
