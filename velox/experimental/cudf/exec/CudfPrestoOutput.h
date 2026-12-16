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
#include "velox/core/QueryCtx.h"
#include "velox/exec/DefaultOutputBufferManager.h"
#include "velox/exec/Operator.h"

#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <deque>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace facebook::velox::serializer::presto {
class PrestoOutputStreamListener;
}

namespace facebook::velox::cudf_velox {

/// Serializes the rows of a task into Presto SerializedPages directly from
/// the GPU table and enqueues them into the task's DefaultOutputBufferManager,
/// which consumers drain as they drain the pages of exec::PartitionedOutput.
///
/// Replaces the CudfToVelox + exec::PartitionedOutput pair at the end of a GPU
/// pipeline when the output goes to one destination buffer (a single,
/// broadcast or arbitrary output without partition keys) through the Presto
/// serde without compression, and every output column has a flat Presto
/// encoding. Input is gathered until it fills a page of
/// cudf.presto_output_page_bytes or kMaxPageRows rows, unless the output
/// flushes eagerly. The pages carry the CRC32 checksum when the buffer
/// manager has a Presto output stream listener, as the pages of
/// exec::PartitionedOutput do.
///
/// With cudf.presto_output_compression=lz4 the page bodies are compressed on
/// the GPU with nvcomp's batched LZ4, whose output is the LZ4 block format
/// that the Presto coordinator's LZ4 decompressor and Velox's LZ4 codec read.
/// A page is sent compressed when its compressed body is below
/// cudf.presto_output_min_compression_ratio of the uncompressed one and the
/// body fits nvcomp's 16 MiB chunk; the other pages of the same output stay
/// uncompressed, which the Presto page format allows page by page. The pages
/// are then cudf.presto_output_lz4_page_bytes large, and the consumer must
/// decompress LZ4 pages: a coordinator with exchange.compression-codec=LZ4.
/// Patch 95: a Presto page is decoded with the codec of the query's shuffle
/// compression (QueryConfig::shuffleCompressionKind, Presto
/// exchange.compression-codec), not with the one its marker names, so LZ4
/// pages are written only when that compression is LZ4; under NONE the pages
/// go out uncompressed whatever cudf.presto_output_compression says.
/// Pages are laid out and compressed in waves on the input's stream while the
/// previous wave is copied to the host on a stream of the operator's own.
///
/// Patch 150: with cudf.presto_output_partitioned_enabled the operator also
/// serves an output partitioned across several destinations by a hash or a
/// round-robin partition function. The input is gathered until it holds
/// about a page per destination (cudf.presto_output_partition_pending_bytes
/// at most), then one partition pass reorders it into one row range per
/// destination: the partition ids are those of exec::HashPartitionFunction
/// (exec/VeloxHashPartition.h), so a CPU producer of the same exchange sends
/// every key to the same destination. The pages of a destination are cut
/// from its range and enqueued to its buffer; no device work is done per
/// destination. Rows of a destination that got less than a quarter of its
/// share stay pending for the next pass, and the last quarter page of a
/// destination goes out with the page before it, so that many destinations,
/// skewed keys or a share just over a page do not make tiny pages. A
/// round-robin output needs no pass: the gathered rows are split into equal
/// consecutive ranges. Such an output is served only behind an operator that
/// produces GPU batches: behind a CPU operator exec::PartitionedOutput stays
/// (CompileState::compile in ToCudf.cpp).
class CudfPrestoOutput : public CudfOperatorBase {
 public:
  /// Rows a page holds at most. Bounds the pages of narrow rows and of rows
  /// without columns, which bytes do not bound.
  static constexpr int64_t kMaxPageRows = 1 << 20;

  CudfPrestoOutput(
      int32_t operatorId,
      exec::DriverCtx* ctx,
      const std::shared_ptr<const core::PartitionedOutputNode>& planNode,
      bool eagerFlush,
      const std::shared_ptr<exec::DefaultOutputBufferManager>& bufferManager);

  ~CudfPrestoOutput() override;

  /// Returns why 'node' cannot be served by this operator under the query's
  /// configuration, or nullopt when it can.
  static std::optional<std::string> cpuFallbackReason(
      const core::PartitionedOutputNode& node,
      const core::QueryCtx& queryCtx);

  /// Whether cudf.presto_output_enabled allows the operator under 'config'.
  static bool isEnabled(const core::QueryConfig& config);

  /// Whether cudf.presto_output_partitioned_enabled lets the operator serve
  /// an output with several destinations under 'config'.
  static bool isPartitionedEnabled(const core::QueryConfig& config);

  /// Whether cudf.presto_output_compression asks for LZ4 pages under
  /// 'config'. Throws a user error for a value other than none or lz4.
  static bool compressesWithLz4(const core::QueryConfig& config);

  /// Patch 95: whether the query's shuffle compression is LZ4, the one
  /// compression a Presto consumer decodes GPU LZ4 pages with.
  static bool shuffleCompressionIsLz4(const core::QueryConfig& config);

  /// Returns the DefaultOutputBufferManager of the output transport that
  /// 'node' names, or nullptr when that transport is not registered or does
  /// not use the default manager.
  static std::shared_ptr<exec::DefaultOutputBufferManager> bufferManagerFor(
      const core::PartitionedOutputNode& node,
      const core::QueryCtx& queryCtx);

  /// Always true: the driver checks isBlocked() before adding input, so the
  /// blocked state never accumulates input.
  bool needsInput() const override {
    return true;
  }

  exec::BlockingReason isBlocked(ContinueFuture* future) override;

  bool isFinished() override {
    return finished_;
  }

 protected:
  void doAddInput(RowVectorPtr input) override;

  /// Always returns nullptr. Serializes the buffered input until every page
  /// is enqueued or the consumer blocks.
  RowVectorPtr doGetOutput() override;

  void doClose() override;

 private:
  struct Column;
  struct Serializer;

  // One serialized page inside a wave buffer: its header at 'offset' and the
  // body after it, which is aligned for nvcomp. With LZ4, 'compressed' says
  // whether the page goes out as its compressed body, which lives in
  // Wave::compressed.
  struct PageRange {
    size_t offset;
    size_t size;
    int32_t numRows;
    bool compressed{false};
    size_t compressedOffset{0};
    size_t compressedSize{0};
    // The destination buffer the page goes to.
    int32_t destination{0};
  };

  // A batch of pages that share one device buffer. Laid out, and with LZ4
  // compressed, on the serializer's stream; finishWave() waits for that work
  // before copyPagesToHost() reads the pages on the copy stream.
  struct Wave {
    rmm::device_buffer data;
    std::vector<PageRange> pages;
    // Compression in flight for the pages 'candidates': their compressed
    // bodies 'stride' bytes apart, nvcomp's workspace, and the compressed
    // sizes followed by the per-page statuses.
    rmm::device_buffer compressed;
    rmm::device_buffer workspace;
    rmm::device_buffer results;
    std::vector<size_t> candidates;
    size_t stride{0};
    size_t next{0};
  };

  // A page copied to pinned host memory, ready to be enqueued. 'size' counts
  // the bytes on the wire: the header and the compressed body when
  // 'compressed'.
  struct HostPage {
    void* data;
    size_t size;
    int32_t numRows;
    int32_t uncompressedSize;
    bool compressed;
    // The destination buffer the page goes to.
    int32_t destination{0};
  };

  // How the rows are assigned to the destinations.
  enum class Partitioning {
    // One destination.
    kSingle,
    // The destination exec::HashPartitionFunction gives the row.
    kHash,
    // Equal shares of the gathered rows.
    kRoundRobin,
  };

  // Reads the destinations and the partition function of 'node' and the
  // settings of a partitioned output.
  void initPartitioning(
      const core::PartitionedOutputNode& node,
      const exec::DriverCtx& ctx);

  // Turns the pending inputs into a Serializer over one table.
  void startSerializer();

  // Partitioned output: turns the pending inputs into a Serializer over one
  // table whose rows are ordered by destination, after a partition pass for
  // a hash function. With 'carrySmallDestinations' the rows of destinations
  // that got too few bytes for a page become the pending input of the next
  // pass instead of pages.
  void startPartitionedSerializer(bool carrySmallDestinations);

  // Lays out the output columns of 'view', the table of 'serializer', and
  // cuts its rows into pages: all rows when 'rangeBounds' is empty, else
  // each of the row ranges it delimits (numRanges + 1 values from 0 to the
  // row count), so that no page holds rows of two ranges and no range ends
  // in a page below 'minLastPageBytes_'.
  void layoutPages(
      Serializer* serializer,
      cudf::table_view view,
      std::span<const int64_t> rangeBounds);

  // Hash partition pass over 'input', which holds the pending rows in the
  // input layout: returns the rows ordered by destination and the first row
  // of each destination followed by the row count. Sets 'keysCast' when a
  // key column had to be cast to the cuDF type of its Velox type to hash as
  // the CPU hashes it; the returned rows then hold the cast column.
  std::pair<std::unique_ptr<cudf::table>, std::vector<int64_t>> hashPartition(
      const cudf::table_view& input,
      cuda::stream_ref stream,
      bool& keysCast);

  // Lays out the next wave of pages of the current Serializer on the device
  // and launches its compression; returns without waiting for the device.
  Wave buildWave();

  // Launches nvcomp's LZ4 over the page bodies of 'wave' on the serializer's
  // stream. Bodies over nvcomp's chunk limit stay uncompressed.
  void compressWave(Wave& wave);

  // Waits for the device work of 'wave' and marks the pages whose compressed
  // body reaches the minimum compression ratio as compressed.
  void finishWave(Wave& wave);

  // Copies a batch of pages of the current wave to pinned host memory.
  void copyPagesToHost();

  // The stream of the device-to-host copies, created on first use.
  cuda::stream_ref copyStream();

  // Writes the header of a compressed host page.
  static void writeCompressedHeader(const HostPage& page);

  // Sets the codec marker and the CRC32 of a host page.
  void checksumPage(HostPage& page);

  // Enqueues the ready host pages. Returns true when the consumer blocked.
  bool enqueueReadyPages(exec::DefaultOutputBufferManager& bufferManager);

  // Runs the pipeline until everything is enqueued or the consumer blocks.
  void drain();

  // Waits for the device work of the waves and drops them with the
  // serializer and the pending input.
  void releaseDeviceState();

  void releaseHostPage(HostPage& page);

  const std::weak_ptr<exec::DefaultOutputBufferManager> bufferManager_;
  const RowTypePtr inputType_;
  const std::vector<column_index_t> outputChannels_;
  // LZ4-compress the pages on the GPU, keeping a compressed page only below
  // this ratio of compressed to uncompressed body bytes.
  const bool lz4_;
  const double minCompressionRatio_;
  const int64_t pageBytes_;
  // Device bytes laid out per wave, and bytes copied to the host between two
  // stream synchronizations: a bounded number of pages each.
  const int64_t waveBytes_;
  const int64_t hostBatchBytes_;
  // Serialize each input as it arrives instead of filling a page first.
  const bool eagerFlush_;
  // The buffer manager's listener, and the same when it computes the Presto
  // checksum; null otherwise.
  const std::unique_ptr<OutputStreamListener> listener_;
  serializer::presto::PrestoOutputStreamListener* const checksumListener_;
  rmm::host_device_async_resource_ref pinnedMr_;
  // Destination buffers of the output, and how the rows are assigned to
  // them. Set once by initPartitioning().
  int32_t numDestinations_{1};
  Partitioning partitioning_{Partitioning::kSingle};
  // The hash function's keys in key order, as exec::HashPartitionFunctionSpec
  // holds them: channels of the input layout, kConstantChannel for a constant
  // key; the Velox type of each key; the values of the constant keys.
  std::vector<column_index_t> hashKeyChannels_;
  std::vector<TypePtr> hashKeyTypes_;
  std::vector<VectorPtr> hashKeyConstants_;
  // The destination of every row when the hash function has no key column.
  std::optional<uint32_t> constantDestination_;
  // Pending input that triggers a partition pass, in device bytes and rows.
  int64_t partitionBatchBytes_{0};
  int64_t partitionBatchRows_{0};
  // Serialized bytes below which the rows of a destination stay pending.
  int64_t minDestinationBytes_{0};
  // Serialized bytes below which the last page of a destination stays in
  // the page before it; 0 cuts every page at the page size.
  int64_t minLastPageBytes_{0};
  // Pending device bytes from which low device memory starts a pass.
  int64_t partitionPressureBytes_{0};
  // Fraction of free device memory below which a pass starts at
  // 'partitionPressureBytes_' (cudf.batch_flush_free_fraction); 0 turns that
  // off.
  double flushFreeFraction_{0};
  // First destination of the next round-robin split.
  uint32_t roundRobinStart_{0};
  // Whether input arrived since the last partition pass. A pass over carried
  // rows alone would carry them again.
  bool hasFreshInput_{false};
  // Device-to-host copies run here, so that copying out a wave does not
  // queue behind the layout and compression of the next wave on the
  // serializer's stream. Created by copyStream() on a thread bound to the
  // cuDF device, which the constructor's thread need not be.
  std::optional<rmm::cuda_stream> copyStream_;

  std::vector<CudfVectorPtr> pendingInputs_;
  int64_t pendingRows_{0};
  int64_t pendingBytes_{0};

  std::unique_ptr<Serializer> serializer_;
  // The wave being copied out and enqueued, and the one in flight behind it.
  std::optional<Wave> wave_;
  std::optional<Wave> nextWave_;
  std::deque<HostPage> ready_;

  exec::BlockingReason blockingReason_{exec::BlockingReason::kNotBlocked};
  ContinueFuture future_;
  bool finished_{false};

  int64_t layoutNanos_{0};
  int64_t copyNanos_{0};
  int64_t compressionNanos_{0};
  int64_t compressionInputBytes_{0};
  int64_t compressedBytes_{0};
  int64_t compressionSkippedBytes_{0};
  // Partitioned output: hash partition passes and their time, rows that
  // stayed pending after a pass, and passes started by low device memory.
  int64_t numPartitionPasses_{0};
  int64_t partitionNanos_{0};
  int64_t numCarriedRows_{0};
  int64_t numPressureFlushes_{0};
};

} // namespace facebook::velox::cudf_velox
