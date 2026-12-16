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

#include "velox/experimental/cudf/exec/CudfConjunctMask.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveConfig.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveConnectorSplit.h"
#include "velox/experimental/cudf/connectors/hive/CudfSplitReader.h"
#include "velox/experimental/cudf/exec/NvtxHelper.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"

#include "velox/common/base/RandomUtil.h"
#include "velox/common/io/IoStatistics.h"
#include "velox/common/io/Options.h"
#include "velox/connectors/Connector.h"
#include "velox/connectors/hive/FileHandle.h"
#include "velox/connectors/hive/TableHandle.h"
#include "velox/dwio/common/Statistics.h"
#include "velox/type/Type.h"

#include <cudf/ast/expressions.hpp>
#include <cudf/table/table_view.hpp>

#include <mutex>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace facebook::velox::cudf_velox::connector::hive {

using namespace facebook::velox::connector;

/// Patch 117: the identity of a scan's read of a split, for the scans of one
/// query on one worker that read the same split the same way to read it once
/// (SharedScanResults in CudfHiveDataSource.cpp).
struct SharedScanKey;

class CudfHiveDataSource : public DataSource, public NvtxHelper {
 public:
  /// DWIO bytes read, preserved separately from ReadFile bytes.
  static constexpr std::string_view kDwioStorageReadBytes{
      "dwio.storageReadBytes"};

  /// Patch 146: 'hiveConfig' is the connector's Hive config, which the Velox
  /// CPU data source this one reads small splits with is built from
  /// (cudf.hive.small-split-cpu-read). Null keeps every split on the cuDF
  /// reader. 'keySketchBuilder' builds the key sketches the scan finds
  /// missing (cudf.hive.key-sketch-enabled); null builds none.
  CudfHiveDataSource(
      const RowTypePtr& outputType,
      const ConnectorTableHandlePtr& tableHandle,
      const ColumnHandleMap& columnHandles,
      facebook::velox::FileHandleFactory* fileHandleFactory,
      folly::Executor* executor,
      const ConnectorQueryCtx* connectorQueryCtx,
      const std::shared_ptr<CudfHiveConfig>& CudfHiveConfig,
      const std::shared_ptr<::facebook::velox::connector::hive::HiveConfig>&
          hiveConfig,
      std::shared_ptr<ParquetKeySketchBuilder> keySketchBuilder);

  void addSplit(std::shared_ptr<ConnectorSplit> split) override;

  void setFromDataSource(std::unique_ptr<DataSource> source) override;

  /// Patch 146: the cuDF reader applies no dynamic filter, so a data source
  /// that may read splits with the Velox CPU reader hands the filter to that
  /// reader and reads every later split with it; any other data source
  /// refuses, as before. The cuDF connectors answer canAddDynamicFilter()
  /// with false, so no operator sends one today.
  void addDynamicFilter(
      column_index_t outputChannel,
      const std::shared_ptr<facebook::velox::common::Filter>& filter) override;

  /// Patch 146: passes the cancellation on to the Velox data source that
  /// reads small splits, when there is one.
  void cancel() override;

  std::optional<RowVectorPtr> next(
      uint64_t size,
      velox::ContinueFuture& /* future */) override;

  uint64_t getCompletedRows() override {
    return completedRows_;
  }

  const common::SubfieldFilters* getFilters() const override {
    return &subfieldFilters_;
  }

  uint64_t getCompletedBytes() override {
    return completedBytes_;
  }

  std::unordered_map<std::string, RuntimeMetric> getRuntimeStats() override;

  /// Patch 151: the cuDF type the rows of a split read by the Velox reader
  /// carry TIMESTAMP columns in on the device, when the cuDF reader gives its
  /// own batches 'readerType' (parquet.reader.timestamp_type): that type when
  /// it is a timestamp of seconds or finer. Any other type gives
  /// milliseconds, which then goes unused: a scan that reads a TIMESTAMP
  /// column under such a reader type reads no split with the Velox reader.
  /// The data source and the operator that converts the host batches it hands
  /// on (ScanHostBatches::timestampType) both go by this.
  static cudf::type_id cpuReadTimestampType(cudf::type_id readerType);

  ~CudfHiveDataSource() override;

 protected:
  // Indicates the component that turns the partition keys of a split into
  // columns.
  enum class PartitionKeySource {
    // Partition key columns are left out of the split reader's projection:
    // pushed-down filters on them are tested once per split against the
    // split's partition value, and the columns are materialized as constants
    // after the read.
    kDataSource,
    // Partition key columns stay in the split reader's projection, for table
    // formats whose readers resolve them per data file.
    kSplitReader,
  };

  // Same as the public constructor, with 'partitionKeySource' choosing which
  // component resolves partition keys.
  CudfHiveDataSource(
      const RowTypePtr& outputType,
      const ConnectorTableHandlePtr& tableHandle,
      const ColumnHandleMap& columnHandles,
      facebook::velox::FileHandleFactory* fileHandleFactory,
      folly::Executor* executor,
      const ConnectorQueryCtx* connectorQueryCtx,
      const std::shared_ptr<CudfHiveConfig>& cudfHiveConfig,
      PartitionKeySource partitionKeySource);

  // Virtual method to create a `CudfSplitReader` or subclass for the data
  // source.
  virtual std::unique_ptr<CudfSplitReader> createCudfSplitReader();

  // Virtual method to convert the input `ConnectorSplit` to appropriate
  // subclass(es).
  virtual void convertSplit(std::shared_ptr<ConnectorSplit> split);

  std::shared_ptr<CudfHiveConnectorSplit> split_;
  std::shared_ptr<const ::facebook::velox::connector::hive::HiveTableHandle>
      tableHandle_;

  const std::shared_ptr<CudfHiveConfig> cudfHiveConfig_;
  facebook::velox::FileHandleFactory* const fileHandleFactory_;
  folly::Executor* const executor_;
  const ConnectorQueryCtx* const connectorQueryCtx_;

  // Carries the session settings the remaining filter is folded and compiled
  // against (Patch 126: a copy of the session's whole QueryConfig,
  // remainingFilterQueryCtx()). Kept for the data source's lifetime:
  // createCudfExpression borrows its config, and an evaluator may hold on to
  // it.
  std::shared_ptr<core::QueryCtx> optimizeQueryCtx_;

  // Columns to read.
  std::vector<std::string> readColumnNames_;

  std::shared_ptr<io::IoStatistics> ioStatistics_;
  std::shared_ptr<velox::IoStats> ioStats_;

  // The row type for the data source output, not including filter-only columns.
  const RowTypePtr outputType_;

  // Cached combined AST filter expression compiled from 'subfieldFilters_',
  // owned by 'subfieldTree_'.
  const cudf::ast::expression* subfieldFilterAst_{nullptr};
  // Whether any subfield filter targets a decimal column. If so, addSplit()
  // rebuilds the pushdown AST against each split's Parquet decimal types.
  bool hasDecimalSubfieldFilter_{false};

 private:
  // A partition key the data source resolves from the split.
  struct PartitionKey {
    TypePtr type;
    // Whether a DATE value is a count of days since the epoch rather than an
    // ISO date.
    bool dateValueDaysSinceEpoch;
  };

  // Construct and cache a RowTypePtr for the table column names and types.
  const RowTypePtr getTableRowType();

  // Returns the type of a column read from the file or materialized by the
  // data source, by table column name.
  const TypePtr& columnType(const std::string& name) const;

  // Returns the current split's value of a partition key. A key the split
  // does not carry reads as NULL.
  std::optional<std::string> partitionKeyValue(const std::string& name) const;

  // Returns whether every pushed-down partition key filter accepts the current
  // split.
  bool partitionKeyFiltersAcceptSplit() const;

  // Returns the current split's partition key values as scalars, in
  // 'partitionKeyNames_' order, each parsed per its key's type. A TIMESTAMP
  // value takes the type the split reader gives file timestamps.
  std::vector<std::unique_ptr<cudf::scalar>> makePartitionKeyScalars(
      cuda::stream_ref stream) const;

  // Returns the materialized partition key columns of the current split, each
  // a constant column of 'numRows' rows built from 'partitionKeyScalars_'.
  std::vector<std::unique_ptr<cudf::column>> makePartitionKeyColumns(
      cudf::size_type numRows,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const;

  // Returns whether TIMESTAMP partition values are read as local time.
  bool readTimestampPartitionValueAsLocalTime() const;

  // Counts the current split as skipped without opening it.
  void recordSkippedSplit();

  RowTypePtr cachedTableRowType_{};

  // Table-column names and types of the scan's own column handles, used to
  // resolve read column types that are not data columns (e.g. partition
  // columns of Delta tables).
  RowTypePtr scanColumnsType_;

  memory::MemoryPool* const pool_;

  size_t completedRows_{0};
  size_t completedBytes_{0};

  dwio::common::RuntimeStats runtimeStats_;

  std::unique_ptr<CudfSplitReader> cudfSplitReader_;

  // Optimized remaining-filter expression, or null when there is no remaining
  // filter or it folded to a constant. Gates remaining-filter evaluation in
  // next().
  core::TypedExprPtr optimizedRemainingFilter_;

  // Whether the remaining filter folded to a constant that no row satisfies,
  // in which case splits are skipped without opening them.
  bool remainingFilterRejectsAllRows_{false};

  // Compiled cuDF evaluator for the remaining filter, applied post-read in
  // next(). Null when there is no remaining filter.
  std::shared_ptr<velox::cudf_velox::CudfExpression>
      cudfRemainingFilterExpression_;
  // Patch 91: the remaining filter with per-row conjunct error masking.
  std::unique_ptr<cudf_velox::ConjunctMaskedFilter> maskedRemainingFilter_;

  // Patch 81: the remaining filter compiled over its own columns only, for the
  // split reader's filter-first read, as the ConjunctMaskedFilter the reader's
  // RowMaskFn evaluates (Patch 126: per-row conjunct error masking). The
  // masked filter owns the whole-filter evaluator it started with and may
  // replace it after a retry, so the filter is read through it alone. Shared
  // with the reader, which may outlive this data source; null when the scan
  // does not qualify.
  std::shared_ptr<cudf_velox::ConjunctMaskedFilter> filterFirstMaskedFilter_;
  std::vector<std::string> filterFirstColumns_;
  std::atomic<int64_t> filterFirstSplits_{0};
  std::atomic<int64_t> filterFirstRowsIn_{0};
  std::atomic<int64_t> filterFirstRowsOut_{0};
  std::atomic<int64_t> filterFirstPayloadRanges_{0};

  std::atomic<uint64_t> totalRemainingFilterTime_{0};

  // Patch 62: milliseconds waited for device memory before the chunk being
  // read (reset when a chunk is produced), and the totals for the stats.
  int64_t memoryWaitedMs_{0};
  std::atomic<uint64_t> totalMemoryWaits_{0};
  std::atomic<uint64_t> totalMemoryWaitMs_{0};
  /// Patch 64: waits for a chunk-read slot (cudf.scan_max_concurrent_chunks).
  std::atomic<uint64_t> totalSlotWaits_{0};
  /// Patch 74: the device bytes of the largest chunk this data source read.
  std::atomic<uint64_t> maxChunkBytes_{0};
  /// Patch 77: chunk reads admitted alone because a read column had not been
  /// seen in this process yet.
  std::atomic<uint64_t> totalExclusiveChunkReads_{0};
  // Patch 141: admission attempts of reads classified as small.
  std::atomic<uint64_t> totalSmallReads_{0};
  // Patch 87: the exclusive reads whose device-memory peak was measured.
  std::atomic<uint64_t> totalPeakMeasuredReads_{0};
  // Patch 99-scan: the measured reads whose peak was masked by frees
  // elsewhere (below the chunk's output) and discarded; the second masked
  // measurement of a set records its output instead and counts as measured.
  std::atomic<uint64_t> totalPeakMaskedReads_{0};
  // Patch 99-scan: chunk reads whose reservation was taken for the rows of
  // one chunk of a split read in chunks, not for the whole split's rows.
  std::atomic<uint64_t> totalChunkScaledReservations_{0};
  // Patch 110: the admission's figures (runtime stats + the wait log).
  std::atomic<uint64_t> totalReserveBytes_{0};
  std::atomic<uint64_t> maxReserveBytes_{0};
  std::atomic<uint64_t> minBudgetBytes_{0};
  std::atomic<uint64_t> totalLearnedReservations_{0};
  std::atomic<uint64_t> totalPeakReservations_{0};
  int64_t admissionLogBucket_{0};
  // Patch 112.
  std::atomic<uint64_t> totalImplausiblePeaks_{0};
  std::atomic<uint64_t> totalCappedReservations_{0};
  // Patch 99-scan: chunks the remaining filter kept whole and passed through
  // without the gather copy.
  std::atomic<uint64_t> totalRemainingFilterKeepAllChunks_{0};
  // Patch 87c: splits read in chunks because their decoded bytes were
  // estimated above cudf.scan_adaptive_chunk_threshold_bytes.
  std::atomic<uint64_t> totalAdaptiveChunkedSplits_{0};
  bool adaptiveLimitsDecided_{false};

  std::unordered_set<std::string> readColumnSet_;

  // Expression evaluator for remaining filter.
  core::ExpressionEvaluator* const expressionEvaluator_;

  // Logical and split-specific physical AST storage for subfield filters.
  std::vector<std::unique_ptr<cudf::scalar>> subfieldScalars_;
  cudf::ast::tree subfieldTree_;
  std::vector<std::unique_ptr<cudf::scalar>> pushdownFilterScalars_;
  cudf::ast::tree pushdownFilterTree_;

  // The table handle's subfield filters, merged with the ones extracted from
  // its remaining filter, except the ones on partition keys the data source
  // resolves, which are kept in 'partitionKeyFilters_'.
  common::SubfieldFilters subfieldFilters_;

  const PartitionKeySource partitionKeySource_;

  // Table column name of each output column, in 'outputType_' order.
  std::vector<std::string> outputSourceNames_;

  // Types of the output and materialized columns, by table column name.
  std::unordered_map<std::string, TypePtr> columnTypes_;

  // Row type of what the split reader returns: 'readColumnNames_' with their
  // types.
  RowTypePtr readerOutputType_;

  // Partition keys the data source resolves from the split, by table column
  // name.
  std::unordered_map<std::string, PartitionKey> partitionKeys_;

  // The partition keys materialized as columns, those of the output and of
  // the remaining filter, in the order they follow the read columns in the
  // table the remaining filter sees.
  std::vector<std::string> partitionKeyNames_;

  // Pushed-down filters on partition keys the data source resolves. Each
  // decides for the whole split, so none is compiled into the reader's
  // filter.
  common::SubfieldFilters partitionKeyFilters_;

  // The current split's partition key values as scalars, in
  // 'partitionKeyNames_' order. Built once per split in addSplit(); next()
  // expands each into a constant column per batch.
  std::vector<std::unique_ptr<cudf::scalar>> partitionKeyScalars_;

  // Whether a partition key filter rejected the current split, which then has
  // no split reader.
  bool splitSkipped_{false};

  // Patch 117: within one query on one worker, the scans that read the same
  // split with the same columns and filters read it once. The first scan to
  // register the split (the producer) reads it as before and publishes a
  // copy of its filtered result when that is the whole split and small; the
  // other scans (the followers) start no fetch, take no chunk-read slot,
  // wait for the producer and copy the published table.
  // The key of this scan's read of the current split when it may be shared;
  // null otherwise.
  std::shared_ptr<const SharedScanKey> sharedScanKey_;
  // Identifies this data source's registrations (a prepared split's source
  // hands its registration over in setFromDataSource()).
  uint64_t sharedScanOwnerId_{0};
  bool sharedProducer_{false};
  int64_t sharedWaitedMs_{0};
  // Whether the optimized remaining filter is deterministic (a result may be
  // shared only then).
  bool remainingFilterDeterministic_{true};
  // Patch 126: the optimized remaining filter with its constants over
  // Variants (withoutConstantVectors() in CudfHiveDataSource.cpp), the copy
  // free of this data source's pool that the key carries; built once in the
  // constructor. Null without a remaining filter, and when the rebuild failed,
  // in which case 'sharedScanDisabled_' keeps this scan's splits out of the
  // registry (an optimization) rather than failing the scan.
  core::TypedExprPtr sharedScanFilter_;
  bool sharedScanDisabled_{false};
  std::string sharedQueryId_;
  std::atomic<uint64_t> sharedResultsPublished_{0};
  std::atomic<uint64_t> sharedResultHits_{0};
  std::atomic<uint64_t> sharedResultWaitMs_{0};
  std::atomic<uint64_t> sharedResultUnshareable_{0};
  std::atomic<uint64_t> sharedResultWaitTimeouts_{0};
  std::atomic<uint64_t> sharedResultBytes_{0};

  // Patch 144: splits whose footer came from the parsed-footer cache, splits
  // that read theirs and offered it to the cache, and footers the cache
  // dropped for those (ParquetFooterCache.h).
  std::atomic<int64_t> footerCacheHits_{0};
  std::atomic<int64_t> footerCacheMisses_{0};
  std::atomic<int64_t> footerCacheEvictions_{0};
  // Patch 144: splits that ended with their footer: no row group of the file
  // starts in their byte range, or the host statistics test ruled out all
  // that do (CudfSplitReader::nothingToRead()).
  std::atomic<int64_t> splitsWithoutRowGroups_{0};

  bool sharedFollower() const {
    return sharedScanKey_ != nullptr && !sharedProducer_;
  }
  // Registers the current split's read for sharing when it qualifies, and
  // takes the producer or follower role.
  void joinSharedScan();
  // A follower's output: a copy of the published table on this split
  // reader's stream; the split is then marked read.
  RowVectorPtr consumeSharedScanResult(
      std::shared_ptr<const cudf::table> shared);
  // Wraps a read's table as this data source's output (a CudfVector when
  // cuDF is registered) and synchronises the stream.
  RowVectorPtr wrapScanOutput(
      std::unique_ptr<cudf::table> table,
      cudf::size_type numRows,
      cuda::stream_ref stream);

  // Patch 146: the reader the current split is read with.
  enum class SplitRead {
    // The cuDF reader: admitted, fetched to the device and decoded there.
    kGpu,
    // The Velox reader of 'cpuDataSource_': decoded on the host with filter
    // pushdown and lazy materialization; the rows it keeps are copied to the
    // device.
    kCpu,
    // No reader: the footer shows that the split reads no row group.
    kNone,
  };

  // Patch 146: decides from the scan alone whether its splits may be read by
  // the Velox reader, and keeps what that needs. Called by the public
  // constructor only: the table formats that derive from this class resolve
  // deletes and partition columns in their own split readers.
  void setUpCpuSplitRead(
      const ColumnHandleMap& columnHandles,
      const std::shared_ptr<::facebook::velox::connector::hive::HiveConfig>&
          hiveConfig);

  // Looks up the values the filter directly above this scan asks for, which
  // the cuDF driver adapter published for the scan's task and plan node
  // (KeySketchScanHints), and keeps what the splits need to rule out row
  // groups with them. Does nothing unless cudf.hive.key-sketch-enabled is on
  // for the session and that filter gives hints. Called by the public
  // constructor only: the table formats that derive from this class do not
  // use key sketches.
  void setUpKeySketchPruning(
      const ConnectorTableHandlePtr& tableHandle,
      std::shared_ptr<ParquetKeySketchBuilder> builder);

  // Patch 146: classifies the current split from its Parquet footer, which
  // 'cudfSplitReader_' has not opened a cuDF reader for yet. kCpu needs a
  // split whose rows and read-column bytes are within the small-split bounds
  // and for which the Velox reader is known to return what the cuDF reader
  // returns (see the definition); kNone a split without a row group to read.
  SplitRead chooseSplitRead();

  // Patch 146: creates 'cpuDataSource_' over the scan this data source was
  // built for, with the dynamic filters received so far, unless it exists.
  void ensureCpuDataSource();

  // Patch 146: returns the channel in 'cpuOutputType_' of the output column
  // at 'outputChannel'.
  column_index_t cpuOutputChannel(column_index_t outputChannel) const;

  // Patch 146: hands the current split to 'cpuDataSource_'. Returns false,
  // leaving the split to the cuDF reader, when the Velox reader refuses the
  // scan or the split as unsupported.
  bool startCpuSplitRead();

  // Patch 146: next() of a split the Velox reader reads: collects its rows up
  // to a device batch and returns them as one CudfVector. Waits for device
  // memory as the cuDF reader's next() does (Patch 62), for nothing else.
  // Patch 151: with 'cpuReadHostBatches_' each batch of the Velox reader is
  // returned as it is, a host RowVector of the scan's output type.
  std::optional<RowVectorPtr> nextCpuSplitRead(velox::ContinueFuture& future);

  // The inner reader estimates the bytes of every file column. For
  // narrow projections, bound the selected columns of the next row group
  // instead. No object in this state refers to the footer or a reader.
  struct CpuProjectedGroup {
    uint64_t remainingRows{0};
    uint64_t spareBytes{0};
    std::vector<column_index_t> dictionaryChannels;
  };

  std::vector<CpuProjectedGroup> projectedCpuGroups(
      const cudf::io::parquet::FileMetaData& footer,
      const std::vector<cudf::size_type>& rowGroups) const;

  void advanceProjectedCpuRead(const RowVector& rows, uint64_t requested);

  // Patch 161: reads the next batch of the current split from
  // 'cpuDataSource_', loads its lazy columns and puts the columns in the
  // order of the scan's output. nullptr at the end of the split; nullopt when
  // the reader waits for 'future'.
  std::optional<RowVectorPtr> readCpuSplitBatch(
      uint64_t maxRows,
      velox::ContinueFuture& future);

  // Patch 161: called by addSplit() on the thread that prepares a split ahead
  // of its driver: reads the rows of the split into 'preloadedCpuRows_'.
  void preloadCpuSplitRows();

  // Patch 146: copies 'cpuReadRows_' to the device as one batch of the
  // scan's output type, with the column types the cuDF reader gives it.
  RowVectorPtr cpuReadRowsToDevice();

  // Adds the file range the current split covers to 'completedBytes_'.
  void accountSplitBytes();

  // Patch 146: the connector's Hive config; null when no split of this data
  // source may be read by the Velox reader.
  std::shared_ptr<::facebook::velox::connector::hive::HiveConfig> hiveConfig_;
  // Patch 146: the scan's column handles, which 'cpuDataSource_' is built
  // from.
  ColumnHandleMap columnHandles_;
  // Patch 146: the output type 'cpuDataSource_' is built with: the columns of
  // 'outputType_', those read from the file ahead of the partition keys. The
  // Velox Parquet reader, when it maps columns by position, takes a top-level
  // column whose output channel is not below the number of columns of the
  // file for one the file lacks and returns NULL for it
  // (SelectiveStructColumnReaderBase::isChildMissing()), so no partition key
  // may sit ahead of a file column.
  RowTypePtr cpuOutputType_;
  // Patch 146: the channel in 'cpuOutputType_' of each column of
  // 'outputType_'; empty when the two types list the columns in one order.
  std::vector<column_index_t> cpuOutputChannels_;
  // Patch 146: the file columns among the columns of 'cpuOutputType_', which
  // they lead.
  uint32_t numCpuOutputFileColumns_{0};
  // Patch 146: an upper bound of the columns 'cpuDataSource_' reads for its
  // remaining filter alone, which it puts after those of 'cpuOutputType_'
  // (the columns the table handle's remaining filter names and the scan does
  // not output), and whether a file column is among them.
  uint32_t numCpuFilterOnlyColumns_{0};
  bool cpuFilterOnlyFileColumn_{false};
  // What the splits of this scan are tested against key sketches with, or
  // null: see setUpKeySketchPruning(). Shared with the split readers, which
  // may outlive this data source.
  std::shared_ptr<const KeySketchPruning> keySketchPruning_;
  // Patch 146: whether small splits of this scan are read by the Velox
  // reader: cudf.hive.small_split_cpu_read, and a scan whose columns and
  // filters the two readers are known to read alike.
  bool cpuSplitRead_{false};
  // Patch 146: the bounds of a small split (cudf.hive.small_split_max_rows
  // and cudf.hive.small_split_max_bytes).
  uint64_t smallSplitMaxRows_{0};
  uint64_t smallSplitMaxBytes_{0};
  // Patch 146: the sampling rate left after the constructor took the filters
  // out of the remaining filter; a scan that samples stays on the cuDF
  // reader.
  double sampleRate_{1};
  // Patch 146: the type the cuDF reader gives TIMESTAMP columns, which the
  // rows of a CPU-read split are exported in.
  cudf::type_id readerTimestampType_{cudf::type_id::TIMESTAMP_MILLISECONDS};
  // Patch 146: the session time zone the Arrow export labels timestamps with,
  // as CudfFromVelox does.
  std::optional<std::string> timestampTimeZone_;
  // Patch 146: rows of a device batch (velox.cudf.gpu_batch_size_rows): the
  // rows of a CPU-read split are handed on once this many are collected, or
  // at the end of the split. Patch 151: with 'cpuReadHostBatches_' the most
  // rows asked of the Velox reader at a time, bounded by what the operator
  // behind the scan wants in a host batch.
  vector_size_t cpuReadBatchRows_{0};
  bool projectedCpuBatches_{false};
  // Only for the current split. The next group is at the back.
  std::vector<CpuProjectedGroup> projectedGroups_;
  // Patch 151: the rows of a CPU-read split leave this data source as host
  // batches: cudf.hive.small_split_cpu_read_coalesce, and an operator behind
  // the TableScan that registered for them (ScanHostBatchConsumers). Decided
  // once, when the data source is created; false returns device batches.
  bool cpuReadHostBatches_{false};
  // Patch 151: whether the operator that takes the host batches copies them
  // to the device. A split's read waits for device memory (Patch 62) only
  // then.
  bool cpuReadRowsGoToDevice_{true};
  // Patch 146: the Velox data source small splits are read with; created
  // with the first such split.
  std::unique_ptr<DataSource> cpuDataSource_;
  // Patch 146: the current split as the scan handed it over, which
  // 'cpuDataSource_' reads.
  std::shared_ptr<ConnectorSplit> connectorSplit_;
  SplitRead splitRead_{SplitRead::kGpu};
  // Patch 146: the dynamic filters received, by output channel; given to
  // 'cpuDataSource_' when it is created.
  std::unordered_map<column_index_t, std::shared_ptr<common::Filter>>
      dynamicFilters_;
  // Patch 146: the rows of the current CPU-read split not handed on yet, and
  // whether the Velox reader has reached the end of the split.
  std::vector<RowVectorPtr> cpuReadRows_;
  vector_size_t numCpuReadRows_{0};
  bool cpuReadSplitDone_{false};
  // Patch 161: batches of the current CPU-read split that the thread which
  // prepared the split read ahead, oldest first from 'nextPreloadedCpuRows_',
  // and whether that thread reached the end of the split.
  std::vector<RowVectorPtr> preloadedCpuRows_;
  size_t nextPreloadedCpuRows_{0};
  bool preloadedCpuSplitDone_{false};
  // Patch 161: splits whose rows were read ahead, and those rows.
  std::atomic<uint64_t> cpuReadPreloadedSplits_{0};
  std::atomic<uint64_t> cpuReadPreloadedRows_{0};
  // Patch 146: splits read by the Velox reader, the rows and batches they
  // produced (device batches made here, or with 'cpuReadHostBatches_' host
  // batches handed on), the time spent copying rows to the device here,
  // splits that ended with their footer, and splits the Velox reader
  // refused.
  std::atomic<uint64_t> cpuReadSplits_{0};
  std::atomic<uint64_t> cpuReadOutputRows_{0};
  std::atomic<uint64_t> cpuReadBatches_{0};
  // Patch 151: the batches among 'cpuReadBatches_' handed on as host batches.
  std::atomic<uint64_t> numCpuReadHostBatches_{0};
  std::atomic<uint64_t> cpuReadConvertNanos_{0};
  std::atomic<uint64_t> footerOnlySplits_{0};
  std::atomic<uint64_t> cpuReadRefusedSplits_{0};
};

/// Patch 74: the device bytes 'table' takes: fixed-width data, string chars
/// and offsets, list offsets, nested children and null masks. What the scan
/// admission learns per table from the chunks it reads. Reads the last offset
/// of every string column from the device, which waits for 'stream': for a
/// view whose buffers have no owner at hand. A table that owns its columns
/// goes to the overload below.
std::size_t cudfTableDeviceBytes(
    const cudf::table_view& table,
    cuda::stream_ref stream);

/// The device bytes the columns of 'table' own, without touching the device:
/// a scan thread waits for its stream on every device read, and a size read
/// after each chunk makes it wait for every string column. For every column
/// and nested child the larger of the bytes its buffers are allocated with
/// and the bytes the overload above counts for its type, size and null mask.
/// The result is not below that overload's for the table's view as long as
/// the buffers meet cuDF's own size rules (the chars buffer of a string
/// column covers its last offset, the null mask of a nullable column is
/// bitmask_allocation_size_bytes() long), and equal to it when every buffer
/// is allocated at exactly the size of its content.
std::size_t cudfTableDeviceBytes(const cudf::table& table);

/// Patch 99-scan: the bytes the chunk reads in flight may reserve together:
/// 'notionalBudgetBytes' (cudf.scan_memory_budget_fraction of the device's
/// total memory; 0 is no budget and returns 0) bounded by 'availableBytes',
/// the free device memory of the latest snapshot (availableDeviceMemoryBytes();
/// 0 when the device cannot be queried, which leaves the notional budget).
/// The budget used to be notional only, so chunk reads were admitted against
/// memory other operators already held; with reservations of one chunk
/// instead of a whole split (LearnedChunkBytes::chunkRows) more of them fit,
/// so they are admitted against memory that exists. At least 1 when bounded,
/// so that a full device never reads as "no budget".
std::size_t scanChunkBudgetBytes(
    std::size_t notionalBudgetBytes,
    std::size_t availableBytes);

/// Patch 74/77/78: the device bytes PER ROW the chunks of a table took,
/// remembered per read column, so the scan admission reserves what a chunk of
/// a projection really takes: the Parquet row-group bytes the first
/// reservation went by count a dictionary-encoded string column as dictionary
/// and indices, far below the materialized values (five scans of one worker
/// each asked for a 5.5 GB string gather at once, G09214), and a table-wide
/// largest chunk is unknown after every worker restart (G07209 failed on a
/// fresh process). Per row, because the chunk a column is first seen in may be
/// tiny (a pruned split: 3-7 MiB where whole files take 100-400 MiB, 2026-11-07
/// 19:52) while the reservation is for the rows of the next split. A
/// projection with a column never seen in this process reads its first chunk
/// alone; the next ones go by what it took. Keyed by the directory of the
/// file (the table or partition).
class LearnedChunkBytes {
 public:
  static LearnedChunkBytes& instance();

  /// Records the largest device bytes per row seen for each of 'names' of
  /// 'table': 'names' are the trailing columns of 'chunk', in order (a column
  /// the reader prepends is not named). Returns the device bytes of the whole
  /// chunk. Waits for 'stream' for every string column (see
  /// cudfTableDeviceBytes()): for a chunk that is only a view.
  std::size_t observe(
      const std::string& table,
      const std::vector<std::string>& names,
      const cudf::table_view& chunk,
      cuda::stream_ref stream);

  /// As above for a chunk that owns its columns, which is what a scan reads:
  /// the bytes come from the columns' buffers on the host
  /// (cudfTableDeviceBytes() of a table), so the scan thread does not wait
  /// for its stream. Under the condition stated there, a reservation learned
  /// from them is not below the one the overload above would have taught for
  /// the same chunk.
  std::size_t observe(
      const std::string& table,
      const std::vector<std::string>& names,
      const cudf::table& chunk);

  /// Patch 141: marks 'names' of 'table' as seen without a size, for a read
  /// that kept no row: estimate() then answers for them (with what other
  /// chunks taught, or nothing) instead of leaving the set unmeasured.
  void observeEmpty(
      const std::string& table,
      const std::vector<std::string>& names);

  /// The bytes a chunk of 'rows' rows of 'names' of 'table' may take: the sum
  /// of the largest bytes per row seen per column times 'rows'; nullopt when
  /// one of them has not been seen in this process.
  std::optional<std::size_t> estimate(
      const std::string& table,
      const std::vector<std::string>& names,
      std::size_t rows) const;

  /// How many chunks of 'name' of 'table' have been seen.
  int64_t observations(const std::string& table, const std::string& name)
      const;

  /// Patch 99-scan: what observePeak() did with a measurement.
  enum class PeakOutcome {
    kRecorded, // the set is measured; reservations follow its peak
    kMasked, // a peak below the output, discarded; the set reads alone again
    kIgnored // no column set: nothing to record
  };

  /// Patch 87: records the peak device bytes per row that the exclusive first
  /// read of exactly 'names' of 'table' allocated while it ran (its output
  /// and the reader's working memory, measured through the cuDF memory
  /// statistics); 'rows' are the chunk's rows. Every measured read counts,
  /// a zero peak too, so that the set is known as measured. Patch 141: a
  /// read that kept no row counts from the second one of an unmeasured set
  /// (the first only raises the floor and returns kMasked: it has no output
  /// to tell a masked peak by). Patch 99-scan:
  /// except a peak below 'outputBytes', the chunk's own device bytes, which
  /// is a masked measurement (the peak is a process-wide net counter and
  /// frees by other threads in the window hide the read's allocations): the
  /// first one of a set is not recorded, so that the set reads alone and is
  /// measured once more; the second (kMaskedPeakRetries) records
  /// 'outputBytes', a lower bound of what the read allocated, so that a set
  /// whose window is always disturbed does not keep the worker's scans
  /// serialized.
  PeakOutcome observePeak(
      const std::string& table,
      const std::vector<std::string>& names,
      std::size_t rows,
      std::size_t peakBytes,
      std::size_t outputBytes);

  /// Patch 99-scan: the rows one chunk of a split read in chunks of
  /// 'chunkLimitBytes' may hold when the split's 'rows' rows are estimated at
  /// 'bytes': min(rows, limit / bytes per row), at least one. 'rows' when the
  /// limit or the bytes are 0 (not read in chunks, or nothing learned). The
  /// admission reserves for these rows rather than for the whole split's.
  static std::size_t
  chunkRows(std::size_t rows, std::size_t bytes, std::size_t chunkLimitBytes);

  /// The peak bytes a read of 'rows' rows of exactly 'names' of 'table' may
  /// take, from observePeak(); nullopt when that column set has not been
  /// measured in this process.
  std::optional<std::size_t> peakEstimate(
      const std::string& table,
      const std::vector<std::string>& names,
      std::size_t rows) const;

  /// How many reads of exactly 'names' of 'table' have been measured.
  int64_t peakObservations(
      const std::string& table,
      const std::vector<std::string>& names) const;

  void clearForTesting();

  /// The key of the column set 'names', whatever their order (Patch 99-scan:
  /// public for the once-per-table-and-projection decision log).
  static std::string setKey(const std::vector<std::string>& names);

 private:
  struct Column {
    std::size_t bytesPerRow{0};
    int64_t observations{0};
  };
  // Patch 87b: the peak is a floor in absolute bytes (the reader's working
  // memory does not shrink with a pruned split: 2.1 GB for a 141-row chunk,
  // 2026-11-07 23:05) plus, from chunks of at least kPeakPerRowMinRows rows,
  // the largest peak per row.
  struct ColumnSet {
    std::size_t peakBytesPerRow{0};
    std::size_t peakFloorBytes{0};
    int64_t observations{0};
    // Patch 99-scan: measurements masked by frees elsewhere (a peak below the
    // chunk's output); the set is unmeasured until 'observations' > 0.
    int64_t maskedObservations{0};
  };
  static constexpr std::size_t kPeakPerRowMinRows = std::size_t{1} << 20;
  // Patch 99-scan: the masked measurement of a set that records its output.
  static constexpr int64_t kMaskedPeakRetries = 2;

  // Keeps, for each of 'names' of 'table', the largest bytes per row among
  // what is recorded and 'columnBytes', the device bytes of every column of a
  // chunk of 'numRows' rows whose trailing columns 'names' are. Returns the
  // sum of 'columnBytes'. Both observe() overloads end here, so the two ways
  // of measuring a chunk cannot differ in what they record from equal bytes.
  std::size_t recordColumnBytes(
      const std::string& table,
      const std::vector<std::string>& names,
      cudf::size_type numRows,
      const std::vector<std::size_t>& columnBytes);

  mutable std::mutex mutex_;
  std::unordered_map<std::string, std::unordered_map<std::string, Column>>
      columns_;
  std::unordered_map<std::string, std::unordered_map<std::string, ColumnSet>>
      sets_;
};

} // namespace facebook::velox::cudf_velox::connector::hive
