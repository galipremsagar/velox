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

#include "velox/common/config/Config.h"

#include <cudf/types.hpp>

#include <optional>

namespace facebook::velox::config {
class ConfigBase;
}

namespace facebook::velox::cudf_velox::connector::hive {

class CudfHiveConfig {
 public:
  // Reader config options

  // This isn't a typo; parquet connector and session config names are different
  // ('-' vs '_').
  static constexpr const char* kMaxChunkReadLimit =
      "parquet.reader.chunk-read-limit";
  static constexpr const char* kMaxChunkReadLimitSession =
      "parquet.reader.chunk_read_limit";

  static constexpr const char* kMaxPassReadLimit =
      "parquet.reader.pass-read-limit";
  static constexpr const char* kMaxPassReadLimitSession =
      "parquet.reader.pass_read_limit";

  // Whether to store string data as categorical type
  static constexpr const char* kConvertStringsToCategories =
      "parquet.reader.convert-strings-to-categories";
  static constexpr const char* kConvertStringsToCategoriesSession =
      "parquet.reader.convert_strings_to_categories";

  // Whether to use PANDAS metadata to load columns
  static constexpr const char* kUsePandasMetadata =
      "parquet.reader.use-pandas-metadata";
  static constexpr const char* kUsePandasMetadataSession =
      "parquet.reader.use_pandas_metadata";

  // Whether to read and use ARROW schema
  static constexpr const char* kUseArrowSchema =
      "parquet.reader.use-arrow-schema";
  static constexpr const char* kUseArrowSchemaSession =
      "parquet.reader.use_arrow_schema";

  // Whether to allow reading matching select columns from mismatched CudfHive
  // files.
  static constexpr const char* kAllowMismatchedCudfHiveSchemas =
      "parquet.reader.allow-mismatched-parquet-schemas";
  static constexpr const char* kAllowMismatchedCudfHiveSchemasSession =
      "parquet.reader.allow_mismatched_parquet_schemas";

  // Cast timestamp columns to a specific type
  static constexpr const char* kTimestampType = "parquet.reader.timestamp-type";
  static constexpr const char* kTimestampTypeSession =
      "parquet.reader.timestamp_type";

  // Whether to use the BufferedInput source for CudfHiveDataSource. The
  // buffered source takes advantage of the `AsyncDataCache` if available. The
  // `AsyncDataCache` is controlled (default: enabled) using the
  // HiveConfig::kEnableFileHandleCache config option
  static constexpr const char* kUseBufferedInput =
      "cudf.hive.use-buffered-input";
  static constexpr const char* kUseBufferedInputSession =
      "cudf.hive.use_buffered_input";

  // Whether background split preparation starts reading the first column-chunk
  // pass. Disable to keep queued preloaded splits metadata-only.
  static constexpr const char* kPreloadColumnChunks =
      "cudf.hive.preload-column-chunks";
  static constexpr const char* kPreloadColumnChunksSession =
      "cudf.hive.preload_column_chunks";

  // Whether to serialize concurrent I/O request submission batches.
  static constexpr const char* kSerializeIoRequests =
      "cudf.hive.serialize-io-requests";
  static constexpr const char* kSerializeIoRequestsSession =
      "cudf.hive.serialize_io_requests";

  // Whether KvikIO data sources (cudf.hive.use-buffered-input=false) read
  // through the process-wide AsyncDataCache, so repeated scans of a cacheable
  // split are served from host memory (and SSD when configured) instead of
  // remote storage. Has no effect without an AsyncDataCache instance or for
  // splits the scheduler marks non-cacheable. Off by default: a plain
  // configuration keeps the direct KvikIO path.
  static constexpr const char* kKvikioHostCacheEnabled =
      "cudf.hive.kvikio-host-cache-enabled";
  static constexpr const char* kKvikioHostCacheEnabledSession =
      "cudf.hive.kvikio_host_cache_enabled";

  /// Whether the KvikIO host cache (cudf.hive.kvikio-host-cache-enabled)
  /// holds the column chunks the cuDF reader reads with their pages already
  /// decompressed. A chunk is then decompressed once, on the host, when it
  /// enters the cache; a warm read copies uncompressed pages to the device
  /// and the reader, which is told the chunk's codec is UNCOMPRESSED, has
  /// nothing to decompress there. Only chunks made of V1 data pages and a
  /// dictionary page in a codec with a host decoder (ZSTD, SNAPPY, GZIP,
  /// and LZ4_RAW where Velox is built with lz4) take this form; any other
  /// chunk is read as before. The cache then holds the uncompressed size of
  /// such chunks instead of the compressed one. Has no effect without the
  /// KvikIO host cache, with the Parquet tail cache
  /// (cudf.hive.footer-cache-dir), for a filter-first read, or for a read
  /// with a filter whose row groups are not chosen on the host
  /// (cudf.hive.host-row-group-pruning off): such a split is counted under
  /// cudfKvikioDecompressedSkippedSplits. Off by default. See
  /// CachingDataSource.h.
  static constexpr const char* kKvikioHostCacheDecompressed =
      "cudf.hive.kvikio-host-cache-decompressed";
  static constexpr const char* kKvikioHostCacheDecompressedSession =
      "cudf.hive.kvikio_host_cache_decompressed";

  /// Optional second representation of a flat decompressed chunk. Zero
  /// keeps the original pages. The verification pass runs on cache fill.
  static constexpr const char* kKvikioHostCacheDecompressedMaxPageRows =
      "cudf.hive.kvikio-host-cache-decompressed-max-page-rows";
  static constexpr const char* kKvikioHostCacheDecompressedMaxPageRowsSession =
      "cudf.hive.kvikio_host_cache_decompressed_max_page_rows";
  static constexpr const char* kKvikioHostCacheDecompressedPageSplitVerify =
      "cudf.hive.kvikio-host-cache-decompressed-page-split-verify";
  static constexpr const char* kKvikioHostCacheDecompressedPageSplitVerifySession =
      "cudf.hive.kvikio_host_cache_decompressed_page_split_verify";

  /// Opt in to publishing the smaller pages alone on a cold fill. A
  /// different page target can require fetching the source column again.
  /// Inert without the decompressed cache and a positive page row limit.
  static constexpr const char* kKvikioHostCacheDecompressedSingleCopy =
      "cudf.hive.kvikio-host-cache-decompressed-single-copy";
  static constexpr const char* kKvikioHostCacheDecompressedSingleCopySession =
      "cudf.hive.kvikio_host_cache_decompressed_single_copy";

  /// Restrict page splitting to BYTE_ARRAY columns. The translation of
  /// physical values to text or binary strings is left to the reader.
  static constexpr const char* kKvikioHostCacheDecompressedStringsOnly =
      "cudf.hive.kvikio-host-cache-decompressed-strings-only";
  static constexpr const char* kKvikioHostCacheDecompressedStringsOnlySession =
      "cudf.hive.kvikio_host_cache_decompressed_strings_only";

  // Whether row groups are pruned on the host from the Parquet column-chunk
  // statistics and the Velox subfield filters instead of by cuDF's GPU
  // statistics filter pass.
  static constexpr const char* kHostRowGroupPruning =
      "cudf.hive.host-row-group-pruning";
  static constexpr const char* kHostRowGroupPruningSession =
      "cudf.hive.host_row_group_pruning";

  /// Patch 81: a scan with a remaining filter reads the filter's columns
  /// first, evaluates the filter on the device per chunk and materializes the
  /// other columns for the surviving rows only (cuDF hybrid scan filter and
  /// payload passes). Off by default until validated on the workload.
  static constexpr const char* kFilterFirstScan = "cudf.hive.filter-first-scan";
  static constexpr const char* kFilterFirstScanSession =
      "cudf.hive.filter_first_scan";

  /// Patch 146: a split the Parquet footer shows to be small is read by the
  /// Velox CPU reader inside the cuDF data source and its rows are copied to
  /// the device, instead of being decoded by the cuDF reader: no chunk-read
  /// admission, no cuDF reader over the file schema. Small means that the row
  /// groups the split reads (after host row-group pruning) hold at most
  /// small-split-max-rows rows and that their chunks of the read columns
  /// (projected and filter columns) take at most small-split-max-bytes
  /// uncompressed bytes. See CudfHiveDataSource::chooseSplitRead().
  static constexpr const char* kSmallSplitCpuRead =
      "cudf.hive.small-split-cpu-read";
  static constexpr const char* kSmallSplitCpuReadSession =
      "cudf.hive.small_split_cpu_read";
  static constexpr const char* kSmallSplitMaxRows =
      "cudf.hive.small-split-max-rows";
  static constexpr const char* kSmallSplitMaxRowsSession =
      "cudf.hive.small_split_max_rows";
  static constexpr const char* kSmallSplitMaxBytes =
      "cudf.hive.small-split-max-bytes";
  static constexpr const char* kSmallSplitMaxBytesSession =
      "cudf.hive.small_split_max_bytes";

  /// Patch 151: the rows of the small splits the Velox CPU reader reads
  /// (small-split-cpu-read) leave the data source as host batches when the
  /// operator behind the TableScan takes them. A CudfFromVelox there merges
  /// them up to cudf.host_to_gpu_batch_rows and _bytes and copies each merged
  /// batch to the device once, instead of one device batch per split; a
  /// CudfToVelox there (the scan's rows go straight to a CPU operator) hands
  /// them on without a visit to the device. The splits the cuDF reader reads
  /// are untouched. false: one device batch per split, made by the data
  /// source, and no operator added behind the scan.
  static constexpr const char* kSmallSplitCpuReadCoalesce =
      "cudf.hive.small-split-cpu-read-coalesce";
  static constexpr const char* kSmallSplitCpuReadCoalesceSession =
      "cudf.hive.small_split_cpu_read_coalesce";

  /// Let a narrow projection of a wide row group use larger CPU reads
  /// after bounding its projected memory. The default keeps the file-wide
  /// estimate. Only affects coalesced host batches going to the GPU.
  static constexpr const char* kSmallSplitProjectedBatchSize =
      "cudf.hive.small-split-projected-batch-size";
  static constexpr const char* kSmallSplitProjectedBatchSizeSession =
      "cudf.hive.small_split_projected_batch_size";

  /// Patch 161: a small split that the TableScan prepares ahead of its driver
  /// (driver.max-split-preload) has its rows read by the thread that prepares
  /// it, an I/O thread, and hands them to the driver with the prepared split.
  /// The reads of several splits then wait for storage at the same time; read
  /// on the driver's thread, each cache miss is one storage round trip (tens
  /// of milliseconds on S3) that the driver sits out. A dynamic filter that
  /// reaches the driver's data source later is not applied to rows read
  /// ahead. false (the default): every row is read by the driver's thread.
  /// Off by default: the reads move from the drivers of the scan to the
  /// connector's I/O threads, which every scan of the worker shares, and a
  /// query alone took up to twice as long with nothing gained on a cold
  /// cache (2026-12-03).
  static constexpr const char* kSmallSplitCpuReadPreloadRows =
      "cudf.hive.small-split-cpu-read-preload-rows";
  static constexpr const char* kSmallSplitCpuReadPreloadRowsSession =
      "cudf.hive.small_split_cpu_read_preload_rows";

  // Per-host Parquet tail cache of the KvikIO data source
  // (cudf.hive.use-buffered-input=false). Host reads inside the last
  // footer-cache-tail-bytes of a file, where cuDF reads the footer length
  // word, the footer and the page index, are served from one small file per
  // Parquet object in footer-cache-dir, filled once per host with a single
  // ranged read; footer-cache-max-files caps the directory. An empty
  // directory, the default, disables the cache. footer-cache-tail-bytes must
  // be at least cuDF's speculative footer read
  // (LIBCUDF_PARQUET_METADATA_SIZE_HINT, default 64 KiB), or no footer read
  // is ever served. See TailCacheDataSource.h.
  static constexpr const char* kFooterCacheDir = "cudf.hive.footer-cache-dir";
  static constexpr const char* kFooterCacheTailBytes =
      "cudf.hive.footer-cache-tail-bytes";
  static constexpr const char* kFooterCacheMaxFiles =
      "cudf.hive.footer-cache-max-files";

  /// Patch 144: byte bound of the process-wide cache of parsed Parquet
  /// footers (ParquetFooterCache.h), counted by an estimate of what each
  /// footer holds on the host. A split whose file's footer is cached reads
  /// and decodes nothing for it. 0 turns the cache off; the session value
  /// decides for the scans of that session and bounds the cache when they
  /// insert. Unlike the tail cache above it serves every data source and
  /// holds decoded footers, not file bytes.
  static constexpr const char* kParsedFooterCacheBytes =
      "cudf.hive.parsed-footer-cache-bytes";
  static constexpr const char* kParsedFooterCacheBytesSession =
      "cudf.hive.parsed_footer_cache_bytes";

  /// Key sketches: a table scan leaves out the row groups in which no row
  /// can pass an equality or IN filter on a string column that the plan
  /// applies directly above the scan (KeySketchScanHints.h). Whether a row
  /// group can hold one of the filter's values is answered by a sketch of
  /// the column's values in that row group (ParquetKeySketch.h), which the
  /// worker builds in the background, on the connector's I/O executor, the
  /// first time a scan asks for a file column and then keeps in a
  /// process-wide cache (ParquetKeySketchCache.h). Until the sketches of a
  /// file exist its row groups are read as before, and the filter above the
  /// scan drops the rows in every case, so the rows a query returns do not
  /// depend on this setting. Only splits that carry the size and the
  /// modification time of their file are tested: sketches are those of one
  /// version of a file. Sketches are built for scans that read through
  /// KvikIO (cudf.hive.use-buffered-input=false), from the decompressed
  /// column chunks of the KvikIO host cache when it holds them
  /// (cudf.hive.kvikio-host-cache-decompressed) and from storage otherwise.
  /// Off by default.
  static constexpr const char* kKeySketchEnabled =
      "cudf.hive.key-sketch-enabled";
  static constexpr const char* kKeySketchEnabledSession =
      "cudf.hive.key_sketch_enabled";

  /// Size of a key sketch in bits per value of its row group. 26.4 gives
  /// one false answer in about 10,000 tests of a value the row group does
  /// not hold, 16.9 one in 1,000. Applies to the sketches a scan asks for;
  /// cached ones keep their size.
  static constexpr const char* kKeySketchBitsPerKey =
      "cudf.hive.key-sketch-bits-per-key";
  static constexpr const char* kKeySketchBitsPerKeySession =
      "cudf.hive.key_sketch_bits_per_key";

  /// Byte bound of the process-wide cache of key sketches: plain heap that
  /// no Velox pool accounts for. The least recently used file columns go
  /// first. 0 builds and caches nothing. A catalog key only: the cache is
  /// shared by every session, and a session with a smaller bound would
  /// evict the sketches of the others.
  static constexpr const char* kKeySketchCacheBytes =
      "cudf.hive.key-sketch-cache-bytes";

  /// The longest list of values of one filter term that is tested against
  /// key sketches; a longer list is left to the filter alone.
  static constexpr const char* kKeySketchMaxValues =
      "cudf.hive.key-sketch-max-values";
  static constexpr const char* kKeySketchMaxValuesSession =
      "cudf.hive.key_sketch_max_values";

  /// A column chunk with more uncompressed bytes than this gets no key
  /// sketch: a build holds the chunk's decompressed pages and eight bytes
  /// per value on the host.
  static constexpr const char* kKeySketchMaxChunkBytes =
      "cudf.hive.key-sketch-max-chunk-bytes";
  static constexpr const char* kKeySketchMaxChunkBytesSession =
      "cudf.hive.key_sketch_max_chunk_bytes";

  /// Builds of key sketches that run at once on the connector's I/O
  /// executor (0 builds nothing), and file columns that may wait for one; a
  /// request beyond that is dropped and made again by the next scan that
  /// misses the sketches.
  static constexpr const char* kKeySketchBuildThreads =
      "cudf.hive.key-sketch-build-threads";
  static constexpr const char* kKeySketchMaxPendingBuilds =
      "cudf.hive.key-sketch-max-pending-builds";

  // Writer config options

  /// Whether new data can be inserted into a CudfHive file
  /// Cudf-Velox currently does not support appending data to existing files.
  static constexpr const char* kImmutableFiles = "parquet.immutable-files";

  /// Sort Writer will exit finish() method after this many milliseconds even if
  /// it has not completed its work yet. Zero means no time limit.
  static constexpr const char* kSortWriterFinishTimeSliceLimitMs =
      "sort-writer-finish-time-slice-limit-ms";
  static constexpr const char* kSortWriterFinishTimeSliceLimitMsSession =
      "sort_writer_finish_time_slice_limit_ms";

  static constexpr const char* kWriteTimestampsAsUTC =
      "parquet.writer.write-timestamps-as-utc";
  static constexpr const char* kWriteTimestampsAsUTCSession =
      "parquet.writer.write_timestamps_as_utc";

  static constexpr const char* kWriteArrowSchema =
      "parquet.writer.write-arrow-schema";
  static constexpr const char* kWriteArrowSchemaSession =
      "parquet.writer.write_arrow_schema";

  static constexpr const char* kWritev2PageHeaders =
      "parquet.writer.write-v2-page-headers";
  static constexpr const char* kWritev2PageHeadersSession =
      "parquet.writer.write_v2_page_headers";

  // Patch 31: write Hive Parquet tables with the cuDF Parquet writer
  // (CudfHiveDataSink) instead of the CPU HiveDataSink when the write is one
  // the GPU writer supports (see CudfHiveConnector::canUseCudfDataSink).
  static constexpr const char* kTableWriterEnabled =
      "cudf.hive.table-writer-enabled";

  CudfHiveConfig(std::shared_ptr<const config::ConfigBase> config) {
    VELOX_CHECK_NOT_NULL(
        config, "Config is null for CudfHiveConfig initialization");
    config_ = std::move(config);
  }

  const std::shared_ptr<const config::ConfigBase>& config() const {
    return config_;
  }

  uint64_t sortWriterFinishTimeSliceLimitMs(
      const config::ConfigBase* session) const;

  std::size_t maxChunkReadLimit() const;
  std::size_t maxChunkReadLimitSession(const config::ConfigBase* session) const;

  std::size_t maxPassReadLimit() const;
  std::size_t maxPassReadLimitSession(const config::ConfigBase* session) const;

  bool isConvertStringsToCategories() const;
  bool isConvertStringsToCategoriesSession(
      const config::ConfigBase* session) const;

  bool isUsePandasMetadata() const;
  bool isUsePandasMetadataSession(const config::ConfigBase* session) const;

  bool isUseArrowSchema() const;
  bool isUseArrowSchemaSession(const config::ConfigBase* session) const;

  bool isAllowMismatchedCudfHiveSchemas() const;
  bool isAllowMismatchedCudfHiveSchemasSession(
      const config::ConfigBase* session) const;

  cudf::data_type timestampType() const;
  cudf::data_type timestampTypeSession(const config::ConfigBase* session) const;

  bool useBufferedInput() const;
  bool useBufferedInputSession(const config::ConfigBase* session) const;

  bool preloadColumnChunks() const;
  bool preloadColumnChunksSession(const config::ConfigBase* session) const;

  bool serializeIoRequests() const;
  bool serializeIoRequestsSession(const config::ConfigBase* session) const;

  bool kvikioHostCacheEnabled() const;
  bool kvikioHostCacheEnabledSession(const config::ConfigBase* session) const;

  /// Whether the KvikIO host cache holds decompressed column chunks for the
  /// scans of 'session' (default false).
  bool kvikioHostCacheDecompressedSession(
      const config::ConfigBase* session) const;

  uint32_t kvikioHostCacheDecompressedMaxPageRowsSession(
      const config::ConfigBase* session) const;
  bool kvikioHostCacheDecompressedPageSplitVerifySession(
      const config::ConfigBase* session) const;

  bool kvikioHostCacheDecompressedSingleCopySession(
      const config::ConfigBase* session) const;

  bool kvikioHostCacheDecompressedStringsOnlySession(
      const config::ConfigBase* session) const;

  bool hostRowGroupPruning() const;
  bool hostRowGroupPruningSession(const config::ConfigBase* session) const;

  bool filterFirstScanSession(const config::ConfigBase* session) const;

  /// Patch 146: whether small splits are read by the Velox CPU reader
  /// (default true), and the bounds of a small split: rows (default 131,072)
  /// and uncompressed bytes of the read columns (default 32 MiB).
  bool smallSplitCpuReadSession(const config::ConfigBase* session) const;
  uint64_t smallSplitMaxRowsSession(const config::ConfigBase* session) const;
  uint64_t smallSplitMaxBytesSession(const config::ConfigBase* session) const;

  /// Patch 151: whether the rows of the splits the Velox CPU reader reads
  /// leave the data source as host batches for the operator behind the
  /// TableScan to merge (default true).
  bool smallSplitCpuReadCoalesceSession(
      const config::ConfigBase* session) const;

  bool smallSplitProjectedBatchSizeSession(
      const config::ConfigBase* session) const;

  /// Patch 161: whether a small split prepared ahead of its driver has its
  /// rows read by the thread that prepares it (default false).
  bool smallSplitCpuReadPreloadRowsSession(
      const config::ConfigBase* session) const;

  /// Directory of the per-host Parquet tail cache; empty means disabled.
  std::string footerCacheDir() const;
  std::size_t footerCacheTailBytes() const;
  std::size_t footerCacheMaxFiles() const;

  /// Patch 144: byte bound of the parsed-footer cache for the scans of
  /// 'session' (default 2 GiB); 0 means they do not use the cache.
  uint64_t parsedFooterCacheBytesSession(
      const config::ConfigBase* session) const;

  /// Whether the scans of 'session' rule out row groups with key sketches
  /// (default false), with sketches of how many bits per value (default
  /// 26.4; must be positive), for filter terms of at most how many values
  /// (default 10,000) and column chunks of at most how many uncompressed
  /// bytes (default 256 MiB).
  bool keySketchEnabledSession(const config::ConfigBase* session) const;
  double keySketchBitsPerKeySession(const config::ConfigBase* session) const;
  uint64_t keySketchMaxValuesSession(const config::ConfigBase* session) const;
  uint64_t keySketchMaxChunkBytesSession(
      const config::ConfigBase* session) const;

  /// Bytes the cache of key sketches may hold (default 2 GiB), builds of key
  /// sketches that run at once (default 2) and file columns that may wait
  /// for one (default 1,024).
  uint64_t keySketchCacheBytes() const;
  uint32_t keySketchBuildThreads() const;
  uint32_t keySketchMaxPendingBuilds() const;

  bool immutableFiles() const;

  bool writeTimestampsAsUTC() const;
  bool writeTimestampsAsUTCSession(const config::ConfigBase* session) const;

  bool writeArrowSchema() const;
  bool writeArrowSchemaSession(const config::ConfigBase* session) const;

  bool writev2PageHeaders() const;
  bool writev2PageHeadersSession(const config::ConfigBase* session) const;

  /// Patch 31: GPU Parquet writes enabled (default true).
  bool tableWriterEnabled() const;

 private:
  std::shared_ptr<const config::ConfigBase> config_;
};
} // namespace facebook::velox::cudf_velox::connector::hive
