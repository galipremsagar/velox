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

#include "velox/experimental/cudf/connectors/hive/CudfHiveConfig.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveConnectorSplit.h"
#include "velox/experimental/cudf/connectors/hive/CudfRowGroupPruning.h"
#include "velox/experimental/cudf/connectors/hive/CudfSplitReaderByteFetch.h"
#include "velox/experimental/cudf/exec/NvtxHelper.h"

#include "velox/common/io/IoStatistics.h"
#include "velox/common/io/Options.h"
#include "velox/connectors/Connector.h"
#include "velox/connectors/hive/FileHandle.h"
#include "velox/connectors/hive/HiveConfig.h"
#include "velox/connectors/hive/TableHandle.h"
#include "velox/dwio/common/Statistics.h"
#include "velox/type/Filter.h"
#include "velox/type/Type.h"

#include <cudf/ast/expressions.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/experimental/hybrid_scan_multifile.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/io/types.hpp>

#include <algorithm>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_set>
#include <utility>

namespace facebook::velox::cudf_velox::connector::hive {

using namespace facebook::velox::connector;

using CudfParquetReader =
    cudf::io::parquet::experimental::hybrid_scan_multifile;
using CudfParquetReaderPtr = std::unique_ptr<CudfParquetReader>;

/// Converts read columns, recursively, to the physical form of their Velox
/// types:
///  - Decimals get their logical scale and storage width (DECIMAL64 for short,
///    DECIMAL128 for long decimals).
///  - TIMESTAMP WITH TIME ZONE timestamps are packed into Velox's BIGINT form,
///    (UTC millis << 12) | zone key, stamped with the UTC key. cuDF has no
///    zoned timestamp type, so the Parquet reader returns them as plain
///    timestamps.
/// columnTypes must describe every column after numPrependedColumns, which
/// are left unchanged. Casts and buffer releases use the supplied stream.
std::unique_ptr<cudf::table> castColumnsToVeloxTypes(
    std::unique_ptr<cudf::table>&& table,
    std::span<const TypePtr> columnTypes,
    size_t numPrependedColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Returns the type a TIMESTAMP constant takes to match the split reader's
/// timestamp columns: the session's timestamp type setting, or the connector's
/// when the session sets none. Returns nullopt when that setting is
/// TIMESTAMP_DAYS, a unit no TIMESTAMP scalar can take.
std::optional<cudf::type_id> constantTimestampType(
    const CudfHiveConfig& config,
    const config::ConfigBase* session);

/// Resolves the type of a column that the scan reads, in order of preference:
/// the table's data columns, the table handle's filter column handles, then
/// 'outputType' when provided. Throws a user error naming the column when none
/// of them describe it.
///
/// Shared by the Hive, Delta and Iceberg cuDF readers. Data columns come first
/// so that columns stored in the file keep their existing types. The filter
/// column handles are needed because connectors such as Delta exclude
/// partition columns from dataColumns but still allow filters on them; the
/// handles are the only place a filter-only partition column's type is
/// recorded. Presto's Hive connector sends no filter column handles, so plain
/// Hive scans with a filter-only partition column stay on the CPU (see
/// CudfHiveConnector::unsupportedGpuScanReason()).
TypePtr resolveScanColumnType(
    const ::facebook::velox::connector::hive::HiveTableHandle& tableHandle,
    const std::string& name,
    const RowTypePtr& outputType = nullptr);

class CudfSplitReader : public NvtxHelper {
 public:
  CudfSplitReader(
      std::shared_ptr<CudfHiveConnectorSplit> split,
      std::shared_ptr<const ::facebook::velox::connector::hive::HiveTableHandle>
          tableHandle,
      const RowTypePtr& outputType,
      const std::vector<std::string>& readColumnNames,
      FileHandleFactory* fileHandleFactory,
      folly::Executor* executor,
      const ConnectorQueryCtx* connectorQueryCtx,
      const std::shared_ptr<CudfHiveConfig>& cudfHiveConfig,
      const std::shared_ptr<io::IoStatistics>& ioStatistics,
      const std::shared_ptr<IoStats>& ioStats,
      const cudf::ast::expression* subfieldFilterAst);

  virtual ~CudfSplitReader();

  /// Returns the Parquet footer of the split's data file, loading it on the
  /// first call, or nullptr when the split is empty. Patch 144: the footer
  /// comes from the process-wide ParquetFooterCache when the split names the
  /// version of the file it reads (it carries the file size, and the
  /// modification time joins the key when it carries that too), the session
  /// leaves cudf.hive.parsed_footer_cache_bytes above 0 and does not ignore
  /// missing files; otherwise, and on a cache miss, it is read from storage.
  /// A cached footer costs no storage read and no decode, and opens no data
  /// source. The footer is immutable and stays valid until resetSplit().
  const cudf::io::parquet::FileMetaData* footer();

  /// Patch 144: what the parsed-footer cache did for the current split.
  struct FooterCacheStats {
    /// 1 when the split's footer came from the cache.
    int64_t hits{0};
    /// 1 when the split read its footer from storage and offered it to the
    /// cache.
    int64_t misses{0};
    /// Footers the cache dropped to make room for this split's.
    int64_t evictions{0};
  };

  /// Returns the counters of the current split; zero again after
  /// resetSplit().
  const FooterCacheStats& footerCacheStats() const {
    return footerCacheStats_;
  }

  /// Patch 144: true when the footer shows that the split has nothing to
  /// read: no row group of the file starts in the split's byte range, or the
  /// host statistics test ruled out every one that does. Such a split has no
  /// cuDF reader and no stream order to keep, and, when its footer was
  /// cached, opened no data source; next() returns no chunk.
  bool nothingToRead() const {
    return nothingToRead_;
  }

  /// Sets the split-specific pushdown filter. The expression must remain alive
  /// while the split is being read.
  void setPushdownFilter(const cudf::ast::expression* filter);

  /// Sets the Velox subfield filters the pushed-down filter was built from and
  /// the table row type they refer to. When cudf.hive.host-row-group-pruning
  /// is on, the row groups they rule out are pruned on the host from the
  /// footer statistics instead of by cuDF's GPU statistics pass. The filters
  /// must remain alive until prepareSplit() returns.
  void setHostRowGroupPruning(
      const common::SubfieldFilters* filters,
      RowTypePtr tableType) {
    hostPruningFilters_ = filters;
    hostPruningTableType_ = std::move(tableType);
  }

  /// Sets what the row groups of every split are tested against key sketches
  /// with (cudf.hive.key-sketch-enabled): the values the filter directly
  /// above the scan asks for. Null, the default, tests nothing.
  void setKeySketchPruning(std::shared_ptr<const KeySketchPruning> pruning) {
    keySketchPruning_ = std::move(pruning);
  }

  /// Tests the row groups of the current split against key sketches and
  /// returns whether it did. A split is not tested when no pruning is set
  /// and when it has no footer, owns no row group or does not carry the size
  /// and the modification time of its file: the sketches of a file are those
  /// of one version of it. The test runs once per split, at the first call,
  /// over the row groups that start in the split's byte range; its counters
  /// go to the scan's runtime statistics. A file column without sketches
  /// rules nothing out; requestMissingKeySketches() asks for its sketches. The
  /// reader of the split leaves out the row groups keySketchRuledOut() names
  /// unless it reads filter columns first.
  bool testKeySketches();

  /// Returns whether testKeySketches() found a sketch that proves that row
  /// group 'rowGroup' of the split's file holds no row with a value the
  /// filter above the scan asks for. False for every row group the test did
  /// not judge, whatever the reason.
  bool keySketchRuledOut(cudf::size_type rowGroup) const {
    return std::ranges::binary_search(keySketchRuledOut_, rowGroup);
  }

  /// Asks the builder for the sketches testKeySketches() found missing for
  /// the current split, once. Called by the reader itself once the column
  /// chunks of the split are in the host cache, where a build finds them,
  /// and by the data source for a split that ends without a cuDF reader.
  void requestMissingKeySketches();

  /// Opens the cuDF reader and sets up its options. Returns early without
  /// updating runtime statistics when the split is empty.
  /// @param runtimeStats Reference to the DataSource's runtime statistics
  void prepareSplit(dwio::common::RuntimeStats& runtimeStats);

  /// Returns whether the split is empty because its missing data file is
  /// ignored.
  bool emptySplit() const {
    return emptySplit_;
  }

  /// Patch 117: true when next() would return no chunk without touching the
  /// device: the split is empty or has nothing to read (nothingToRead()), or
  /// every pass of its row groups has been read (the test next() makes
  /// itself). False while a filter-first read is active, whose end only the
  /// read finds.
  bool exhausted() const;

  /// Patch 117: drops the split's fetched byte ranges and marks every pass
  /// read, so that next() returns no chunk from now on; for a scan that
  /// takes the split's rows from another scan's read of it.
  void skipSplit();

  /// Patch 115/117: moves the reader onto a stream of the calling thread's
  /// cuDF pool, ordered behind the work queued on its previous stream (the
  /// batched deferred-free fence waits for the pool streams of the thread
  /// that frees, which a stream prepared on an I/O thread is not among).
  /// Skipped while a byte-range fetch is in flight on the previous stream.
  /// Patch 127 (R11): the fetched byte ranges of the pass and of the payload
  /// follow the reader to the new stream, so they are freed on the stream
  /// that reads them. This takes effect only for a reader adopted after its
  /// fetch was waited for, which no caller does today: the one caller
  /// (CudfHiveDataSource::setFromDataSource) adopts before the first next(),
  /// when either no fetch has started (cudf.hive.preload-column-chunks is off
  /// by default) or the I/O thread's fetch is still pending, in which case the
  /// reader keeps the I/O thread's stream for the whole split (own-stream
  /// order, as before Patch 127).
  void adoptCurrentThreadStream();

  /// A table chunk and its row count
  struct TableChunk {
    std::unique_ptr<cudf::table> table;
    vector_size_t numRows{0};
  };

  /// Read the next raw cudf table chunk. Returns nullopt when done.
  virtual std::optional<TableChunk> next(uint64_t size);

  /// Rebinds the query context of a reader prepared in the background to the
  /// context owned by the driver that reads it. Must be called before reading
  /// from a reader that outlives the context it was prepared with.
  void setConnectorQueryCtx(const ConnectorQueryCtx* connectorQueryCtx);

  /// Start the reads of the column chunks of the current pass without waiting
  /// for them. Does nothing when they are already in flight or complete.
  void startColumnChunkFetch();

  /// Get the stream.
  cuda::stream_ref stream() const {
    return stream_;
  }

  /// Patch 127: true when every cuDF call of next() takes stream() or a cuDF
  /// fork stream that is joined back to stream() before anything it wrote is
  /// freed, so that CudfHiveDataSource::next may open a
  /// StreamFencedResource::SameStreamScope on stream() around it (the buffers
  /// next() allocates and frees on stream() then skip the deferred-free
  /// fence). A reader that enqueues on a second stream inside next() returns
  /// false and keeps every free fenced.
  virtual bool nextUsesOneStream() const {
    return true;
  }

  /// Releases the reader, data source, parquet metadata and any pending
  /// column chunk fetches.
  virtual void resetSplit();

 protected:
  // Returns the connector config the reader was built with.
  const CudfHiveConfig& cudfHiveConfig() const {
    return *cudfHiveConfig_;
  }

  // Performs split-specific setup after the Parquet footer is loaded.
  virtual void prepareSplitInternal(dwio::common::RuntimeStats& runtimeStats);

  // Returns whether the split is skipped.
  virtual bool isSplitSkipped() const;

  // Return the split-specific filter to push down to the cuDF reader.
  virtual cudf::ast::expression const* pushdownFilter() const;

  // Determine the output memory resource for the cuDF reader.
  virtual rmm::device_async_resource_ref determineCudfMemoryResource() const;

  // Read the next table chunk from the parquet reader. Returns nullopt when no
  // more data. All read decimals, including nested,filter-only and
  // equality-delete key columns, have their logical Velox scale and storage
  // width (DECIMAL64 for short decimals, DECIMAL128 for long decimals) before
  // deferred filters or equality deletes consume the table. A prepended
  // row-index column is not part of the logical read schema.
  virtual std::optional<TableChunk> readNextChunk();

  // Setup the cuDF data source. Marks the split empty when its missing data
  // file is ignored.
  void setupCudfDataSource();

  // Returns whether the session ignores missing files.
  bool ignoreMissingFiles() const;

  // Marks the split empty after an ignored missing data file, dropping its
  // data source and footer metadata.
  void markSplitEmpty();

  // Create the parquet reader and select the row group passes to read.
  // Patch 144: creates nothing and sets 'nothingToRead_' when the footer
  // shows no row group to read.
  void createCudfReader();

  // Load the footer and cache `fileColumnNames_`, `baseReadOffset_` and
  // `splitRowCount_` from it.
  void cacheSchemaFromMetadata();

  // Returns the {start row, row count} covered by the split.
  std::pair<std::size_t, std::size_t> computeSplitRowRange() const;

 public:
  /// Patch 64: the decompressed bytes the next chunk of this split may take
  /// on the device, from the Parquet footer: the total_byte_size of the row
  /// groups the split reads (those host row-group pruning kept), bounded by
  /// the chunk read limit when one is set. The data source reserves device
  /// memory for a chunk from this before reading it. 0 when unknown.
  std::size_t estimatedChunkBytes() const;

  /// Patch 87e: a lower bound of the decoded device bytes per row of the read
  /// columns from their types alone (fixed width: the type's size; strings
  /// and binaries: 256 since Patch 99-scan, was 48, see the definition;
  /// nested types: 64). The Parquet footer's uncompressed sizes under-predict
  /// the decoded size of dictionary-encoded strings several times over (a
  /// 14-column split: 600 MB in the footer, 4.9 GB decoded), so the chunking
  /// decision also uses rows x this bound.
  std::size_t estimatedDecodedBytesPerRow() const;

  /// Patch 99-scan: whether a read column (hidden filter columns included) is
  /// a VARCHAR or VARBINARY, the types whose decoded size the footer
  /// under-predicts the most.
  bool readsStringColumn() const;

  /// Patch 99-scan: the page granularity of the read columns in the current
  /// split's row groups, from the footer (describePageGranularity() below),
  /// for the once-per-table decision log: the chunk read limit splits a row
  /// group at data page boundaries only, so a column whose pages span whole
  /// row groups comes out in row-group-sized chunks whatever the limit.
  std::string pageGranularity() const;

  /// Patch 78: the rows the next chunk of this split may hold: the num_rows of
  /// the row groups the split reads (those host row-group pruning kept). With
  /// the device bytes per row learned per column (LearnedChunkBytes) this
  /// gives the reservation for a projection of columns seen before, whatever
  /// the size of the chunk they were seen in. 0 when unknown.
  std::size_t estimatedChunkRows() const;

  /// Patch 87c: chunk and pass read limits for the current split, used when
  /// the configured ones are 0 (a wide split read in chunks); cleared by
  /// resetSplit().
  void setSplitReadLimits(std::size_t chunkBytes, std::size_t passBytes);
  std::size_t effectiveChunkReadLimit() const {
    return chunkReadLimit_ > 0 ? chunkReadLimit_ : splitChunkReadLimit_;
  }
  std::size_t effectivePassReadLimit() const {
    return passReadLimit_ > 0 ? passReadLimit_ : splitPassReadLimit_;
  }

  /// Patch 81: the remaining filter evaluated inside the reader. Takes the
  /// filter columns of a chunk (in the order given to setFilterFirst()) and
  /// returns a BOOL8 column, one row per chunk row; a null means drop.
  using RowMaskFn = std::function<std::unique_ptr<cudf::column>(
      const cudf::table_view& filterColumns,
      cuda::stream_ref stream)>;

  /// Patch 81: read 'filterColumns' (a subset of the read columns, in read
  /// order) first, keep the rows 'fn' selects and materialize the other read
  /// columns for those rows only. Call once, before the first prepareSplit().
  /// A split with a pushed-down AST filter or a row index reads the usual
  /// way; filterApplied() says whether the chunks of the current split come
  /// out filtered.
  void setFilterFirst(std::vector<std::string> filterColumns, RowMaskFn fn);

  bool filterApplied() const {
    return filterFirstActive_;
  }

  /// Patch 117: whether the split's rows are those of its data file range
  /// alone, so that another scan's read of the range can stand in for this
  /// one. A table format whose split carries row-level deletes says no.
  virtual bool readIsShareable() const {
    return true;
  }

  struct FilterFirstStats {
    int64_t splits{0};
    int64_t rowsIn{0};
    int64_t rowsOut{0};
    int64_t payloadRanges{0};
  };

  const FilterFirstStats& filterFirstStats() const {
    return filterFirstStats_;
  }

 protected:

  // Hive reader settings, e.g. how to parse partition values, built from the
  // connector config. Subclasses use this rather than taking their own copy.
  const ::facebook::velox::connector::hive::HiveConfig& hiveConfig() const {
    return hiveConfig_;
  }

  // Rejects TIMESTAMP WITH TIME ZONE reads of Parquet timestamps that are not
  // UTC-normalized, which hold wall clock readings in an unrecorded zone and so
  // have no instant to pack. Mirrors the CPU Parquet TimestampColumnReader.
  void checkTimestampWithTimeZoneColumns() const;

  // Return the logical subfield filter AST used after reading.
  const cudf::ast::expression* subfieldFilterAst() const;

  // Return whether the pushdown filter was built for the current split.
  bool hasSplitSpecificPushdownFilter() const;

  std::shared_ptr<CudfHiveConnectorSplit> split_;
  std::shared_ptr<const ::facebook::velox::connector::hive::HiveTableHandle>
      tableHandle_;
  const RowTypePtr outputType_;
  std::vector<std::string> readColumnNames_;
  // Logical types aligned with readColumnNames_, including hidden read columns.
  std::vector<TypePtr> readColumnTypes_;

  FileHandleFactory* fileHandleFactory_;
  folly::Executor* executor_;
  const ConnectorQueryCtx* connectorQueryCtx_;

  std::shared_ptr<io::IoStatistics> ioStatistics_;
  std::shared_ptr<IoStats> ioStats_;

  cuda::stream_ref stream_{cudaStream_t{cudaStreamDefault}};

  // Patch 144: the footer of the current split's data file, shared with the
  // parsed-footer cache and with the other splits of the file. The cuDF
  // reader annotates the metadata it is given, so it works on a copy made
  // when it is created; the pruning and the estimates of the reads
  // (estimatedChunkBytes(), estimatedChunkRows(), Patch 87d) look at this
  // one, which no split may change.
  std::shared_ptr<const cudf::io::parquet::FileMetaData> footer_;

  // Whether to prepend a row index column to the output.
  bool prependRowIndex_{false};

  // Whether Parquet column names are matched case-insensitively.
  bool caseInsensitiveColumnNames_{false};

  // Top-level column names from the file metadata.
  std::unordered_set<std::string> fileColumnNames_;

  // Whether `readColumnNames_` is just file columns in the same order.
  bool readAllFileColumns_{false};

  // Tracks the absolute row range covered by the split.
  std::size_t baseReadOffset_{0};
  std::size_t splitRowCount_{0};

  // Whether the split reads no columns, so no cuDF reader exists and the row
  // count comes from the Parquet footer.
  bool noColumnsToRead_{false};

 private:
  // Stores row group indices for one Parquet source.
  using RowGroupIndices = std::vector<cudf::size_type>;

  // Stores row group indices by split.
  using RowGroupIndicesBySplit = std::vector<RowGroupIndices>;

  // Stores per-split row group indices by read pass.
  using RowGroupPasses = std::vector<RowGroupIndicesBySplit>;

  // Tracks how far the row group passes of the current split have been read.
  struct RowGroupPassState {
    // Row groups to read, indexed as passes[pass][split][rowGroup], in read
    // order.
    RowGroupPasses passes;

    // The pass being materialized.
    size_t currentPass{0};

    // Whether the chunked read of the current pass has been set up.
    bool isChunkingSetup{false};

    // Owns the device data of the current pass.
    ByteRangeFetch fetch;
  };

  // Setup the cuDF reader options
  void setupReaderOptions();

  // Setup Parquet column and offset indexes for the cudf split reader.
  void setupPageIndexes();

  // Return the row groups to read, grouped into passes bounded by the pass
  // read limit. Empty when the split has no row groups left after pruning.
  RowGroupPasses selectRowGroupPasses();

  // Return, per source, the row groups the host statistics test keeps for the
  // pushed-down filter, or nullopt when the session leaves that decision to
  // cuDF's GPU statistics pass. Uses the footer and the reader options, and
  // runs before the cuDF reader exists, so that a split it leaves nothing of
  // creates none.
  std::optional<RowGroupIndicesBySplit> pruneRowGroupsOnHost() const;

  // Wait for the column chunks of the current pass, fetching them first if
  // that has not started yet, and set up its chunked read.
  void setupChunkingForCurrentPass(rmm::device_async_resource_ref mr);

  // Wait for any reads of the current pass, then release its column chunk data.
  void releaseCurrentPassData();

  // With cudf.hive.kvikio-host-cache-decompressed: asks the KvikIO host cache
  // for the decompressed form of every column chunk the split reads, which
  // fetches and decompresses the chunks that are not cached yet, and makes
  // 'readerFooter', the cuDF reader's own copy of the footer, describe each
  // chunk the cache holds that way: codec UNCOMPRESSED, the decompressed size
  // and page offsets in a range of offsets above the file size that the data
  // source serves from the cache. A chunk the cache refuses keeps its
  // metadata and is read as before. The shared footer is not changed, so the
  // row group choice, the pruning and the size estimates of the split see
  // the file as it is. Does nothing without the KvikIO host cache as the
  // split's data source, for a filter-first read, or for a read with a
  // filter whose row groups the host statistics test did not choose (cuDF
  // then drops row groups after this step).
  void useDecompressedChunks(cudf::io::parquet::FileMetaData& readerFooter);

  std::shared_ptr<CudfHiveConfig> cudfHiveConfig_;
  // Hive reader settings from the same connector config as 'cudfHiveConfig_'.
  const ::facebook::velox::connector::hive::HiveConfig hiveConfig_;
  memory::MemoryPool* pool_;

  // cuDF split reader stuff.
  std::shared_ptr<cudf::io::datasource> dataSource_;
  cudf::io::parquet_reader_options readerOptions_;
  CudfParquetReaderPtr splitReader_;

  // Row group passes and byte fetch states.
  std::unique_ptr<RowGroupPassState> passState_;
  bool serializeIoRequests_{false};

  // Chunk and pass read limits resolved from the session when the reader is
  // created.
  std::size_t chunkReadLimit_{0};
  std::size_t passReadLimit_{0};
  std::size_t splitChunkReadLimit_{0};
  std::size_t splitPassReadLimit_{0};

  // Patch 81: filter-first state. Set once by setFilterFirst(); the rest is
  // per split and reset by resetSplit().
  bool filterFirst_{false};
  std::vector<std::string> filterColumnNames_;
  RowMaskFn rowMaskFn_;
  cudf::ast::tree filterFirstTree_;
  const cudf::ast::expression* filterFirstAst_{nullptr};
  bool filterFirstActive_{false};
  std::vector<cudf::size_type> filterColumnPositions_;
  std::vector<cudf::size_type> payloadColumnPositions_;
  RowGroupIndicesBySplit filterFirstRowGroups_;
  std::unique_ptr<cudf::column> rowMask_;
  std::unique_ptr<cudf::table> survivingFilterRows_;
  cudf::size_type survivingOffset_{0};
  bool filterPassDone_{false};
  bool payloadSetup_{false};
  bool noSurvivors_{false};
  // Whether the split's files carry Parquet page indexes (the payload pass
  // reads pages when they do, whole column chunks otherwise).
  bool pageIndexesSetUp_{false};
  ByteRangeFetch payloadFetch_;
  FilterFirstStats filterFirstStats_;

  std::optional<TableChunk> readNextChunkFilterFirst();
  void runFilterPass();
  void setupPayloadPass();
  void resetFilterFirstSplitState();

  dwio::common::ReaderOptions baseReaderOpts_;
  const cudf::ast::expression* subfieldFilterAst_;
  cudf::ast::expression const* pushdownFilterExpr_;
  bool hasSplitSpecificPushdownFilter_{false};
  // Velox subfield filters and table type for host-side row-group pruning.
  const common::SubfieldFilters* hostPruningFilters_{nullptr};
  RowTypePtr hostPruningTableType_;
  // Row groups kept by the host statistics test for the current split, by
  // source. Unset when cuDF's GPU statistics pass decides.
  std::optional<RowGroupIndicesBySplit> hostKeptRowGroups_;
  // Patch 99-scan: the row groups of 'footer' the current split reads: those
  // starting in the split's byte range that host row-group pruning kept, as
  // estimatedChunkRows() counts them.
  RowGroupIndices splitRowGroupIndices(
      const cudf::io::parquet::FileMetaData& footer) const;
  // Set when an ignored missing data file leaves nothing to read.
  bool emptySplit_{false};
  // Patch 144: see nothingToRead() and footerCacheStats().
  bool nothingToRead_{false};
  FooterCacheStats footerCacheStats_;
  // See setKeySketchPruning().
  std::shared_ptr<const KeySketchPruning> keySketchPruning_;
  // Whether testKeySketches() ran for the current split, and its answer.
  bool keySketchAsked_{false};
  bool keySketchTested_{false};
  // The row groups of the current split's file that a sketch ruled out, as
  // ascending indices. Only these are ever left out: a row group the test
  // did not see is read, whatever list it is missing from.
  std::vector<cudf::size_type> keySketchRuledOut_;
  // The file columns whose sketches the test of the current split did not
  // find, until requestMissingKeySketches() asked for them.
  std::vector<KeySketchMiss> keySketchMisses_;
  // Whether the reader of the current split leaves out the row groups of
  // 'keySketchRuledOut_'.
  bool keySketchApplied_{false};
  // Whether the reader of the current split leaves out row group 'rowGroup'
  // of the file because of a key sketch.
  bool keySketchRulesOut(cudf::size_type rowGroup) const {
    return keySketchApplied_ && keySketchRuledOut(rowGroup);
  }
};

/// Patch 99-scan: one clause per name of 'columnNames' describing the pages of
/// its column chunks in the 'rowGroups' of 'footer' (indices into
/// footer.row_groups): the largest data page in values (rounded up, from the
/// footer's encoding stats: values of the chunk over its data pages), the
/// most data pages of a chunk, the rows of the largest row group, whether the
/// data pages are dictionary-encoded, and the unencoded string bytes of the
/// chunks when the writer recorded size statistics (the decoded size the
/// footer's byte counts under-predict). A column without encoding stats or
/// not in the footer says so. The names are matched to the top-level columns
/// of the footer as the read columns are ('caseInsensitiveColumnNames').
std::string describePageGranularity(
    const cudf::io::parquet::FileMetaData& footer,
    const std::vector<cudf::size_type>& rowGroups,
    const std::vector<std::string>& columnNames,
    bool caseInsensitiveColumnNames);

} // namespace facebook::velox::cudf_velox::connector::hive
