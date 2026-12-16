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

#include "velox/experimental/cudf/exec/CudfOperator.h"
#include "velox/experimental/cudf/vector/CudfVector.h"

#include "velox/core/PlanNode.h"
#include "velox/exec/Driver.h"
#include "velox/exec/Operator.h"
#include "velox/vector/ComplexVector.h"

#include <deque>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>
#include "velox/core/QueryConfig.h"

#include <cudf/types.hpp>

namespace facebook::velox::cudf_velox {

/// Concatenates 'vectors' into one flat RowVector (the vector itself when
/// there is only one). Used by CudfValues (patch 80) and the CPU-read path of
/// CudfHiveDataSource; CudfFromVelox merges only the rows it keeps.
RowVectorPtr mergeRowVectors(
    const std::vector<RowVectorPtr>& vectors,
    velox::memory::MemoryPool* pool);

/// The device batch size a query asks for (velox.cudf.gpu_batch_size_rows,
/// 100,000 rows by default).
cudf::size_type preferredGpuBatchSizeRows(
    const facebook::velox::core::QueryConfig& queryConfig);

/// Patch 151: a cuDF table scan whose data source reads small splits on the
/// CPU (Patch 146) and may hand their rows on as host batches, as the operator
/// placed directly behind the TableScan needs to know it.
struct ScanHostBatches {
  /// The plan node id of the table scan, which its data source is created
  /// with.
  core::PlanNodeId scanNodeId;

  /// The cuDF type the scan's own device batches carry TIMESTAMP columns in.
  /// Host batches are exported in it, so that the operators downstream see one
  /// type from both kinds of batch.
  cudf::type_id timestampType{cudf::type_id::TIMESTAMP_MILLISECONDS};
};

/// Patch 151: returns what the operator behind the TableScan of 'planNode'
/// needs to take host batches from the scan, or std::nullopt when the scan
/// returns device batches only: 'planNode' is no table scan, its connector
/// reads no split on the CPU, or the connector's
/// cudf.hive.small-split-cpu-read-coalesce is off for the session. The caller
/// has established that the scan runs on the cuDF data source.
std::optional<ScanHostBatches> resolveScanHostBatches(
    const exec::DriverCtx& driverCtx,
    const core::PlanNodePtr& planNode);

/// Patch 151: what becomes of the rows of a cuDF table scan in the scan's
/// pipeline, which decides how many host rows the CudfFromVelox behind the
/// scan may hold back for a larger device batch.
enum class ScanRowsUse {
  /// A Limit takes the rows and may have enough of them before the scan
  /// ends. Nothing is held: every host batch goes to the device when it
  /// arrives.
  kLimited,
  /// The rows leave the pipeline as they come (a local exchange, the output
  /// of the task, a join probe), for an operator the compile step does not
  /// see, which may have enough of them before the scan ends. The first host
  /// batch goes to the device at once and each later device batch is made at
  /// twice the rows handed on.
  kStreamed,
  /// An operator of the pipeline takes every row of the scan before it gives
  /// a row to the operators behind it (a join build, a sort, a top-N, an
  /// aggregation that computes aggregates), so no operator can have enough
  /// before the scan ends. The first device batch is made at
  /// cudf.scan_host_batch_first_rows rows.
  kCollected,
};

/// Patch 151: returns what becomes of the rows of the table scan at
/// 'scanIndex' of 'operators', the original operators of a driver of
/// 'driverCtx': the first operator behind the scan that is a Limit or that
/// takes every row before it gives one decides, and without one the rows
/// leave the pipeline as they come.
ScanRowsUse resolveScanRowsUse(
    const exec::DriverCtx& driverCtx,
    const std::vector<exec::Operator*>& operators,
    size_t scanIndex);

/// Patch 151: the table scans whose rows go to an operator that takes host
/// batches, by task and plan node. A cuDF data source hands on a host batch
/// only when the operator behind its TableScan registered here: a data source
/// is created by the connector, long after and far from the place where the
/// driver's operators are chosen, and every other consumer of a cuDF table
/// scan takes device batches only.
class ScanHostBatchConsumers {
 public:
  /// What the registered operator does with a host batch.
  struct Consumer {
    /// The most rows the operator wants in one host batch; 0 when any number
    /// suits it.
    vector_size_t maxBatchRows{0};

    /// True when the operator copies the rows to the device (CudfFromVelox),
    /// false when it hands them to a CPU operator as they are (CudfToVelox).
    bool copiesToDevice{true};
  };

  /// Registers the operator behind the scan 'scanNodeId' of task 'taskId'.
  /// The registration lasts until the returned handle and those of the other
  /// drivers of the pipeline are released. The drivers of a pipeline register
  /// the same 'consumer'.
  static std::shared_ptr<void> add(
      const std::string& taskId,
      const core::PlanNodeId& scanNodeId,
      const Consumer& consumer);

  /// Returns the consumer registered for the scan 'scanNodeId' of task
  /// 'taskId', or std::nullopt when the scan's rows go to an operator that
  /// takes device batches only.
  static std::optional<Consumer> find(
      const std::string& taskId,
      const core::PlanNodeId& scanNodeId);
};

/// A host batch buffered by CudfFromVelox and the rows of it that go to the
/// device (Patch 148).
struct BufferedHostBatch {
  /// The batch as received with its lazy columns loaded, or the copy of its
  /// surviving rows.
  RowVectorPtr vector;

  /// The rows of 'vector' to convert, as runs in row order whose target
  /// indices count from the first of them. Empty when every row goes.
  std::vector<BaseVector::CopyRange> keptRanges;

  /// The rows of 'vector' that go to the device.
  vector_size_t numRows{0};

  /// Estimated flat size of those rows; kept only when a byte target is
  /// configured (cudf.host_to_gpu_batch_bytes). Patch 151: for a batch of a
  /// table scan, always kept, the memory 'vector' keeps alive when that is
  /// more.
  uint64_t numBytes{0};

  /// True when 'vector' is the operator's own copy of the surviving rows of a
  /// mostly dead batch or (Patch 151) of the rows of a table scan's batch
  /// that kept much more memory alive than they take, false when it is the
  /// batch as received.
  bool packed{false};
};

/// Pack materialized host rows from the scan directly into cuDF columns.
/// An empty result requests the ordinary merge and Arrow conversion. The
/// input stays unchanged. No asynchronous host access outlives this call.
struct DirectScanPack {
  std::unique_ptr<cudf::table> table;
  int64_t bytes{0};
  int64_t hostNanos{0};
  int64_t uploadNanos{0};
};

DirectScanPack tryPackScanRows(
    std::span<const BufferedHostBatch> batches,
    const RowType& type,
    vector_size_t rows,
    uint64_t maxBytes,
    memory::MemoryPool* pool,
    cuda::stream_ref stream);

class CudfFromVelox : public CudfOperatorBase {
 public:
  static constexpr const char* kGpuBatchSizeRows =
      "velox.cudf.gpu_batch_size_rows";

  /// Runtime stat (Patch 148): the rows dropped on the host because a join
  /// key is NULL, one entry per input batch that lost rows.
  static constexpr const char* kDroppedNullKeyRows =
      "cudfFromVeloxDroppedNullKeyRows";

  /// Patch 148: the number of buffered copies of the surviving rows of mostly
  /// dead batches (BufferedHostBatch::packed) at which a device batch is made
  /// of everything buffered, whatever the row target. A copy takes host
  /// memory by existing, not by its rows: each of its string columns with a
  /// string too long to be inline holds a buffer of
  /// FlatVector::kInitialStringSize (32 KB), which this number keeps at about
  /// 8 MB per such column and operator.
  static constexpr size_t kMaxPackedBatches{256};

  /// Runtime stats of the operator behind a cuDF table scan (Patch 151). One
  /// entry per device batch made of host batches: the host batches merged
  /// into it (sum = host batches received, count = device batches made) and
  /// its rows.
  static constexpr const char* kScanHostBatches =
      "cudfFromVeloxScanHostBatches";
  static constexpr const char* kScanHostRows = "cudfFromVeloxScanHostRows";
  static constexpr const char* kDirectPackRows = "cudfFromVeloxDirectPackRows";
  static constexpr const char* kDirectPackBatches =
      "cudfFromVeloxDirectPackBatches";
  static constexpr const char* kDirectPackFallbacks =
      "cudfFromVeloxDirectPackFallbacks";

  /// Runtime stat (Patch 151): the rows of a device batch of the scan handed
  /// on as it is, one entry per batch.
  static constexpr const char* kScanDeviceRows = "cudfFromVeloxScanDeviceRows";

  /// Runtime stat (Patch 151): the rows of a host batch of the scan that were
  /// copied out of it on arrival, because the batch kept much more memory
  /// alive than they take, one entry per such batch.
  static constexpr const char* kScanPackedRows = "cudfFromVeloxScanPackedRows";

  /// Patch 151: a host batch of the scan is held as the reader returned it
  /// unless it keeps alive more than this many times the bytes of its rows
  /// (and at least kScanPinnedMinBytes). A reader's batch can pin far more
  /// than it carries: a remaining filter that keeps one row in a thousand
  /// returns a dictionary over the whole batch it read, a filter the reader
  /// applies leaves the few rows it kept in buffers (and under a dictionary)
  /// sized for the row group. The rows of such a batch are copied out and
  /// the batch is released, as for a mostly dead batch of Patch 148, with
  /// kMaxPackedBatches as the bound of the copies.
  static constexpr uint64_t kScanPinnedFactor{4};

  /// Patch 151: the memory a host batch of the scan must keep alive to be
  /// replaced by a copy of its rows. Below it a copy, which may hold a 32 KB
  /// string buffer per string column, frees too little to be worth making.
  static constexpr uint64_t kScanPinnedMinBytes{uint64_t{64} << 10};

  /// Patch 151: the bytes of host batches of the scan that make a device
  /// batch due when cudf.host_to_gpu_batch_bytes is 0. The batches are the
  /// reader's and are counted by the memory they keep alive, which the row
  /// target says nothing about, so behind a table scan the bytes held always
  /// have a bound.
  static constexpr int64_t kScanHeldBytesWithoutTarget{int64_t{256} << 20};

  /// 'deadNullKeyChannels' (Patch 148) are the columns of 'outputType' in
  /// which a NULL makes a row dead for the hash join the rows feed (see
  /// findDeadNullJoinKeys()); such rows are dropped before the device copy.
  /// Empty converts every row.
  CudfFromVelox(
      int32_t operatorId,
      RowTypePtr outputType,
      exec::DriverCtx* driverCtx,
      std::string planNodeId,
      std::vector<column_index_t> deadNullKeyChannels);

  /// Patch 151: the CudfFromVelox placed directly behind the cuDF table scan
  /// 'scanHostBatches' describes. Registers with ScanHostBatchConsumers, so
  /// that the scan's data source hands the rows of the splits it reads on the
  /// CPU on as host batches. Those are merged up to the host-to-device batch
  /// targets (cudf.host_to_gpu_batch_rows and _bytes) and copied to the
  /// device once per merged batch, in the order received. A device batch of
  /// the scan is handed on as it is, ahead of the host rows collected.
  ///
  /// 'rowsUse' bounds the rows held by the rows already handed on (see
  /// ScanRowsUse): each device batch is made at twice the rows handed on,
  /// the first at cudf.scan_host_batch_first_rows rows or of the first host
  /// batch alone, until the targets are reached; behind a Limit nothing is
  /// held. The bytes held are bounded by cudf.host_to_gpu_batch_bytes
  /// (kScanHeldBytesWithoutTarget when that is 0), counted as the memory the
  /// batches keep alive.
  CudfFromVelox(
      int32_t operatorId,
      RowTypePtr outputType,
      exec::DriverCtx* driverCtx,
      std::string planNodeId,
      const ScanHostBatches& scanHostBatches,
      ScanRowsUse rowsUse);

  bool needsInput() const override {
    // Patch 151: a device batch of the scan leaves before the next arrives.
    return !finished_ && scanDeviceBatch_ == nullptr;
  }

  exec::BlockingReason isBlocked(ContinueFuture* /*future*/) override {
    return exec::BlockingReason::kNotBlocked;
  }

  bool isFinished() override {
    return finished_;
  }

 protected:
  void doAddInput(RowVectorPtr input) override;
  RowVectorPtr doGetOutput() override;
  void doClose() override;

 private:
  // Patch 148: drops the rows of 'input' with a NULL in one of
  // deadNullKeyChannels_ and returns what is left to buffer; numRows is 0
  // when nothing is.
  BufferedHostBatch dropDeadRows(RowVectorPtr input);

  // Patch 151: the rows at which the host rows collected behind a table scan
  // go to the device: 'configuredRows', the host-to-device batch target,
  // bounded by what scanRowsUse_ and the rows handed on so far allow to be
  // held.
  cudf::size_type scanBatchRows(cudf::size_type configuredRows) const;

  // Patch 151: sets the bytes 'batch', a host batch of the table scan as the
  // reader returned it, counts for while it is held: the memory it keeps
  // alive, or its estimated flat size when that is more. A batch that keeps
  // alive much more than its rows take (kScanPinnedFactor) is replaced by a
  // copy of its rows in this operator's pool, and so released.
  void countScanBatchBytes(BufferedHostBatch& batch);

  // Patch 151: copies 'input', host rows of the table scan, to the device with
  // the column types of the scan's own device batches.
  std::unique_ptr<cudf::table> scanRowsToDevice(
      const RowVectorPtr& input,
      cuda::stream_ref stream) const;

  const std::optional<std::string> timestampTimeZone_;
  // Patch 148: the columns in which a NULL makes a row dead for the join the
  // rows feed. Empty when every row is converted.
  const std::vector<column_index_t> deadNullKeyChannels_;
  std::vector<BufferedHostBatch> inputs_;
  // Patch 148: the rows kept from the batch being added, one bit per row.
  std::vector<uint64_t> keptBits_;
  // Patch 148: the entries of inputs_ that are packed copies.
  size_t numPackedBatches_{0};
  // The rows of inputs_ that go to the device.
  std::size_t currentOutputSize_ = 0;
  // Patch 143: estimated flat bytes of those rows, kept only when a byte
  // target is configured.
  uint64_t currentOutputBytes_ = 0;
  bool finished_ = false;
  // Patch 151: set for the operator behind a cuDF table scan, which takes the
  // scan's host batches and its device batches.
  std::optional<ScanHostBatches> scanHostBatches_;
  // Patch 151: what becomes of the scan's rows in the pipeline, which bounds
  // the host rows held.
  ScanRowsUse scanRowsUse_{ScanRowsUse::kCollected};
  // Patch 151: keeps this operator registered as the taker of the scan's host
  // batches.
  std::shared_ptr<void> scanRegistration_;
  // Patch 151: a device batch of the scan on its way through.
  RowVectorPtr scanDeviceBatch_;
  // Patch 151: the rows of the scan handed on so far, of both kinds of batch.
  uint64_t scanRowsHandedOn_{0};
};

class CudfToVelox : public CudfOperatorBase {
 public:
  static constexpr const char* kPassthroughMode =
      "velox.cudf.to_velox.passthrough_mode";

  /// Runtime stat of the operator behind a cuDF table scan (Patch 151): the
  /// rows of a host batch of the scan handed to the CPU operator as it is,
  /// one entry per batch.
  static constexpr const char* kScanHostRows = "cudfToVeloxScanHostRows";

  CudfToVelox(
      int32_t operatorId,
      RowTypePtr outputType,
      exec::DriverCtx* driverCtx,
      std::string planNodeId);

  /// Patch 151: the CudfToVelox placed directly behind the cuDF table scan
  /// 'scanHostBatches' describes, whose rows go straight to a CPU operator.
  /// Registers with ScanHostBatchConsumers, so that the scan's data source
  /// hands the rows of the splits it reads on the CPU on as host batches of
  /// at most max_output_batch_rows rows. Those go to the CPU operator as they
  /// are, without a visit to the device; the scan's device batches are
  /// converted as before.
  CudfToVelox(
      int32_t operatorId,
      RowTypePtr outputType,
      exec::DriverCtx* driverCtx,
      std::string planNodeId,
      const ScanHostBatches& scanHostBatches);

  bool needsInput() const override {
    return !finished_;
  }

  exec::BlockingReason isBlocked(ContinueFuture* /*future*/) override {
    return exec::BlockingReason::kNotBlocked;
  }

  bool isFinished() override {
    return finished_;
  }

 protected:
  void doAddInput(RowVectorPtr input) override;
  RowVectorPtr doGetOutput() override;
  void doClose() override;

 private:
  bool isPassthroughMode() const;
  std::optional<uint64_t> averageRowSize();
  // Convert inputs_.front() to Velox once; slice it CPU-side per batch.
  RowVectorPtr convertFrontToVelox();
  std::optional<uint64_t> averageRowSize_;
  std::deque<CudfVectorPtr> inputs_;
  // Patch 151: keeps this operator registered as the taker of the host batches
  // of the table scan before it; null for any other CudfToVelox.
  std::shared_ptr<void> scanRegistration_;
  // Patch 151: the host batches of the table scan not handed on yet.
  std::deque<RowVectorPtr> scanHostInputs_;
  // Converted CPU-side buffer being drained by successive doGetOutput() calls.
  RowVectorPtr veloxBuffer_;
  // Current offset into veloxBuffer_ for the next slice.
  vector_size_t veloxOffset_{0};
  bool finished_ = false;
};

} // namespace facebook::velox::cudf_velox
