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

#include "velox/experimental/cudf/connectors/hive/ParquetChunkTranscoder.h"
#include "velox/experimental/cudf/connectors/hive/ParquetPageSplitter.h"

#include "velox/common/caching/AsyncDataCache.h"
#include "velox/common/file/File.h"

#include <cudf/io/datasource.hpp>

#include <cuda/stream_ref>

#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {

/// KvikIO-backed cache fills, followed by a reusable per-thread pinned H2D
/// staging buffer. Based on Velox PR #18941. This is separate from the
/// BufferedInput/AWS SDK datasource; it does not change that reader's I/O or
/// bounded staging policy.
/// When cache host registration is enabled, both adapters can instead copy
/// directly from registered cache ranges retained through CUDA completion.
/// Host reads and the cache-off delegate are unchanged.
/// Device-read cache misses use the delegate's asynchronous host API. Pending
/// fills and exclusive-entry waits do not occupy remote executor threads.
/// Admission is bounded before allocating cache entries, independently of
/// driver/preload counts. The returned future still fences destination writes
/// on both consumption and discard; failed/short fills are never published.
///
/// Cache keys are (file ID, request offset). Like BufferedInput, reads reuse
/// smaller entries at successive offsets and fill only the remaining suffix.
/// This is exact-offset fragment reuse, not an arbitrary interval lookup:
/// differently aligned ranges need not reuse cached bytes. Every registered
/// fragment remains owned until the logical device read's H2D fence completes.
/// The process-wide cache must outlive reads.
///
/// Decompressed column chunks (cudf.hive.kvikio-host-cache-decompressed). The
/// cache can also hold a Parquet column chunk with its pages decompressed
/// (ParquetChunkTranscoder), so that a warm read copies uncompressed pages to
/// the device and the reader finds nothing to decompress there. Such an entry
/// is keyed by a file ID of its own, derived from the path, the file size and
/// the modification time, and by the chunk's file offset, so a read of the
/// compressed bytes never finds it and the reverse. The compressed bytes of
/// such a chunk are fetched once, to fill the entry, and are not cached. A
/// reader asks for the decompressed form of a chunk with
/// prepareDecompressedChunk(), gives each accepted chunk a range of offsets
/// above the file size with setDecompressedRanges() and then reads those
/// ranges like any other bytes of the file. Nothing of this is active until
/// setDecompressedRanges() is called.
///
/// A reader that asks for all chunks of a split at once, with
/// prepareDecompressedChunks(), gets the chunks that are not cached yet with
/// one storage read per run of chunks that touch in the file, and their pages
/// are decompressed by the calling thread together with a bounded number of
/// tasks on the remote I/O executor.
class CachingDataSource final : public cudf::io::datasource {
 public:
  /// 'modificationTime' is the modification time of the file at 'path' when
  /// the split carries one. It is part of the key of the decompressed column
  /// chunks only (see above), as it is of the key of the parsed footers.
  CachingDataSource(
      std::unique_ptr<cudf::io::datasource> delegate,
      std::string_view path,
      cache::AsyncDataCache* cache,
      std::shared_ptr<IoStats> ioStats = nullptr,
      std::optional<int64_t> modificationTime = std::nullopt);
  ~CachingDataSource() override;

  /// A Parquet column chunk as the file's footer describes it.
  struct ColumnChunk {
    /// File offset of the chunk's first page: the smaller of the dictionary
    /// and the data page offset.
    uint64_t offset{0};
    /// total_compressed_size.
    uint64_t size{0};
    ParquetChunkTranscoder::Codec codec{
        ParquetChunkTranscoder::Codec::kUncompressed};
    /// num_values.
    int64_t numValues{0};
    /// dictionary_page_offset, 0 when the footer has none.
    int64_t dictionaryPageOffset{0};
    /// data_page_offset.
    int64_t dataPageOffset{0};
    /// File offset and size, header included, of every data page in the
    /// chunk's offset index. Unset when the footer carries no offset index
    /// for the chunk.
    std::optional<std::vector<std::pair<int64_t, int32_t>>> pageLocations;
    /// A reason the footer itself gives for leaving the chunk compressed,
    /// such as encoding stats that list a V2 data page, or kNone. The chunk
    /// is then refused without a look at its bytes.
    ParquetChunkTranscoder::Refusal knownRefusal{
        ParquetChunkTranscoder::Refusal::kNone};

    /// A split layout always retains a pin on the exact bytes it describes.
    /// The metadata above continues to name the original file chunk.
    std::shared_ptr<const cache::CachePin> splitPin{nullptr};
  };

  /// The offsets at which reads find the decompressed form of a chunk.
  struct DecompressedRange {
    /// First offset of the range, at or above decompressedBaseOffset().
    uint64_t offset{0};
    /// Bytes of the decompressed chunk.
    uint64_t size{0};
    ColumnChunk chunk;
  };

  /// Returns the pages of the decompressed form of 'chunk'. A chunk that is
  /// not cached in that form yet is fetched, decompressed and cached by this
  /// call, on the calling thread. The result's refusal says why the chunk
  /// stays compressed: it holds a page that is not rewritten, it fails a
  /// check, the footer disagrees with its pages, or the cache has no room.
  /// Refusals are counted by reason and are remembered per file, so that a
  /// later call does not fetch the chunk again. Thread-safe.
  ParquetChunkTranscoder::Layout prepareDecompressedChunk(
      const ColumnChunk& chunk);

  /// Calls 'use' with the decompressed form of 'chunk' when the cache holds
  /// it, and returns whether it does. The bytes stay valid and unchanged
  /// during the call. Nothing is fetched and nothing is cached: for a host
  /// reader of the pages that must not compete with the scans for the cache,
  /// such as the builder of key sketches. Thread-safe.
  bool withCachedDecompressedChunk(
      const ColumnChunk& chunk,
      const std::function<void(const uint8_t* data, size_t size)>& use);

  /// Looks up the exact split variant only. The key sketch reader may
  /// consume its pages without an additional read of the original file.
  bool withCachedSplitChunk(
      const ColumnChunk& chunk,
      const ParquetPageSplitter::Options& options,
      const std::function<void(const uint8_t* data, size_t size)>& use);

  /// Reads the 'size' bytes the file holds at 'offset' from storage into
  /// 'dst', past the cache: nothing is looked up and nothing is cached.
  /// Returns the bytes read.
  size_t readUncached(uint64_t offset, uint64_t size, uint8_t* dst);

  /// Returns the first offset setDecompressedRanges() may use: the file size
  /// rounded up to 4 KiB.
  uint64_t decompressedBaseOffset() const;

  /// Makes reads at the offsets of 'ranges' return the decompressed chunks.
  /// The ranges must not overlap, must start at or above
  /// decompressedBaseOffset() and must have the sizes of the final layouts
  /// after any splitting. Afterwards size() covers them. A read may start
  /// anywhere inside a range and may span ranges that touch.
  /// To be called before the first read of such an offset.
  void setDecompressedRanges(std::vector<DecompressedRange> ranges);

  /// Optional per-request state for a single-copy prepare. A zero target
  /// always reads the ordinary entry. A returned pin must travel with the
  /// layout into the range. A failed rewrite must not be retried on this
  /// read, especially if the self-check rejected it.
  struct SingleCopy {
    ParquetPageSplitter::Options options;
    std::shared_ptr<const cache::CachePin> pin;
    bool attempted{false};
  };

  /// Returns for every chunk of 'chunks', in their order, what
  /// prepareDecompressedChunk() returns for it, with the same refusals, the
  /// same counters and the same cache entries. The chunks that are not cached
  /// yet are fetched together: chunks whose byte ranges touch in the file
  /// (or lie within DecompressedFillLimits::maxJoinGapBytes of each other)
  /// share one storage read, the storage reads of a call are in flight at the
  /// same time, and the pages are decompressed by the calling thread and by
  /// tasks on the remote I/O executor. The calling thread never waits for a
  /// task that has not started, so the call makes progress when that executor
  /// is busy, also when the caller runs on it. A chunk whose fill lock another
  /// thread holds is not fetched a second time: the call waits for that fill
  /// after its own work. A chunk that is refused or finds no cache room does
  /// not affect the others. When the storage read or the decompression of a
  /// chunk fails, the chunks that were read are still cached and the first
  /// failure, in the order of 'chunks', is rethrown at the end. Thread-safe.
  /// A nonempty 'copies' supplies one SingleCopy per chunk. In this mode
  /// fresh split fills retain only the split entry on success. An original
  /// that was already shared stays in the cache.
  std::vector<ParquetChunkTranscoder::Layout> prepareDecompressedChunks(
      const std::vector<ColumnChunk>& chunks,
      std::span<SingleCopy> copies = {});

  /// After preparing a chunk, optionally replace its layout with that of
  /// smaller data pages. On success move 'chunk' into the DecompressedRange
  /// with this layout's size. The chunk retains a pin to those exact bytes.
  /// A false result leaves both arguments unchanged. Never fetches storage.
  bool trySplitDecompressedChunk(
      ColumnChunk& chunk,
      ParquetChunkTranscoder::Layout& layout,
      const ParquetPageSplitter::Options& options) noexcept;

  /// Bounds of the fills prepareDecompressedChunks() makes. They apply to
  /// the process, not to one data source.
  struct DecompressedFillLimits {
    /// Most compressed bytes the calls in flight hold in fetch buffers
    /// together. A call waits for room, first come first served; a call
    /// whose bytes exceed the bound runs when nothing else is in flight.
    /// Environment: CUDF_KVIKIO_DECOMPRESSED_FILL_MAX_BYTES.
    uint64_t maxBytesInFlight{1ULL << 30};
    /// Most compressed bytes one call fetches and holds at a time. A call
    /// with more missing bytes works through them in parts. A single chunk
    /// above the bound is a part of its own. 0 makes every chunk its own
    /// part: one storage read per chunk, one after the other. Environment:
    /// CUDF_KVIKIO_DECOMPRESSED_FILL_BATCH_BYTES.
    uint64_t maxBatchBytes{64ULL << 20};
    /// Most bytes between two chunks that one storage read may cover. 0, the
    /// default, joins only chunks that touch, as cuDF joins the byte ranges
    /// of a pass. With a larger value the bytes in between are fetched and
    /// dropped; they count against both bounds above. Environment:
    /// CUDF_KVIKIO_DECOMPRESSED_FILL_GAP_BYTES.
    uint64_t maxJoinGapBytes{0};
    /// Most decompression tasks on the remote I/O executor for all calls
    /// together. 0 leaves all decompression to the calling threads.
    /// Environment: CUDF_KVIKIO_DECOMPRESSED_FILL_HELPERS; without it a
    /// quarter of the hardware threads, at most a quarter of KVIKIO_NTHREADS
    /// when that sizes the executor, and at least 1.
    int32_t maxHelpers{0};
    /// Most of those tasks for one call.
    int32_t maxHelpersPerCall{3};
    /// Decompressed bytes of the pages one decompression task takes. A chunk
    /// with more bytes is cut at page boundaries into several tasks.
    uint64_t taskBytes{4ULL << 20};
  };

  /// Returns the bounds in force.
  static DecompressedFillLimits decompressedFillLimits();

  /// Replaces the bounds. To be called while no fill runs.
  static void setDecompressedFillLimitsForTesting(
      const DecompressedFillLimits& limits);

  size_t size() const override;
  bool supports_device_read() const override;
  bool is_device_read_preferred(size_t size) const override;

  std::unique_ptr<datasource::buffer> host_read(size_t offset, size_t size)
      override;
  size_t host_read(size_t offset, size_t size, uint8_t* dst) override;
  std::future<std::unique_ptr<datasource::buffer>> host_read_async(
      size_t offset,
      size_t size) override;
  std::future<size_t> host_read_async(size_t offset, size_t size, uint8_t* dst)
      override;
  std::future<size_t> device_read_async(
      size_t offset,
      size_t size,
      uint8_t* dst,
      cuda::stream_ref stream) override;
  size_t device_read(
      size_t offset,
      size_t size,
      uint8_t* dst,
      cuda::stream_ref stream) override;
  std::unique_ptr<datasource::buffer> device_read(
      size_t offset,
      size_t size,
      cuda::stream_ref stream) override;

 private:
  struct State;
  // Asynchronous work owns the delegate and file ID independently of the
  // datasource object's lifetime.
  std::shared_ptr<State> state_;
};

/// With caching disabled (or a non-cacheable split), return the original
/// datasource itself. This preserves the direct KvikIO path, including native
/// async/batch interfaces, without extra pools, file IDs or staging
/// allocations.
std::unique_ptr<cudf::io::datasource> maybeCacheKvikioDataSource(
    std::unique_ptr<cudf::io::datasource> delegate,
    std::string_view path,
    cache::AsyncDataCache* cache,
    bool cacheable,
    std::shared_ptr<IoStats> ioStats = nullptr,
    std::optional<int64_t> modificationTime = std::nullopt);

} // namespace facebook::velox::cudf_velox::connector::hive
