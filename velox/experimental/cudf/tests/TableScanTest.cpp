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
#include "velox/experimental/cudf/connectors/hive/CudfHiveConfig.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveConnector.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveConnectorSplit.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveDataSource.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveTableHandle.h"
#include "velox/experimental/cudf/connectors/hive/ParquetFooterCache.h"
#include "velox/experimental/cudf/connectors/hive/ParquetKeySketchCache.h"
#include "velox/experimental/cudf/exec/CudfConversion.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"
#include "velox/experimental/cudf/expression/PrestoFunctions.h"
#include "velox/experimental/cudf/expression/SubfieldFiltersToAst.h"
#include "velox/experimental/cudf/tests/utils/CudfHiveConnectorTestBase.h"
#include "velox/experimental/cudf/vector/CudfVector.h"

#include "velox/common/base/Fs.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/caching/AsyncDataCache.h"
#include "velox/common/file/FileSystems.h"
#include "velox/common/file/tests/FaultyFile.h"
#include "velox/common/file/tests/FaultyFileSystem.h"
#include "velox/common/io/IoStatisticsRuntimeStats.h"
#include "velox/common/memory/MemoryArbitrator.h"
#include "velox/common/testutil/TempDirectoryPath.h"
#include "velox/common/testutil/TestValue.h"
#include "velox/connectors/ConnectorRegistry.h"
#include "velox/connectors/common/BufferedInputBuilder.h"
#include "velox/connectors/hive/HiveConnector.h"
#include "velox/connectors/hive/HiveConnectorSplit.h"
#include "velox/dwio/common/FileSink.h"
#include "velox/dwio/common/tests/utils/DataFiles.h"
#include "velox/dwio/parquet/RegisterParquetReader.h"
#include "velox/dwio/parquet/writer/Writer.h"
#include "velox/exec/Exchange.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/TableScan.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/LocalExchangeSource.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/exec/tests/utils/QueryAssertions.h"
#include "velox/expression/Expr.h"
#include "velox/expression/ExprToSubfieldFilter.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
#include "velox/type/TimestampConversion.h"
#include "velox/type/Type.h"
#include "velox/type/tests/SubfieldFiltersBuilder.h"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <numeric>
#include <cudf/io/datasource.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/io/parquet_schema.hpp>

#include <cuda_runtime_api.h>

#include <fmt/ranges.h>
#include <folly/ScopeGuard.h>
#include <folly/synchronization/Baton.h>
#include <folly/synchronization/Latch.h>

#include <atomic>
#include <chrono>
#include <functional>
#include <limits>
#include <optional>
#include <thread>

using namespace facebook::velox;
using namespace facebook::velox::common::testutil;
using namespace facebook::velox::connector;
using namespace facebook::velox::core;
using namespace facebook::velox::exec;
using namespace facebook::velox::exec::test;
using namespace facebook::velox::common::test;
using namespace facebook::velox::tests::utils;
using namespace facebook::velox::cudf_velox;
using namespace facebook::velox::cudf_velox::exec;
using namespace facebook::velox::cudf_velox::exec::test;

namespace {
class CacheabilityCapturingBufferedInputBuilder final
    : public facebook::velox::connector::BufferedInputBuilder {
 public:
  explicit CacheabilityCapturingBufferedInputBuilder(
      std::shared_ptr<facebook::velox::connector::BufferedInputBuilder>
          delegate)
      : delegate_(std::move(delegate)) {}

  std::unique_ptr<dwio::common::BufferedInput> create(
      const FileHandle& fileHandle,
      const dwio::common::ReaderOptions& readerOpts,
      const facebook::velox::connector::ConnectorQueryCtx* connectorQueryCtx,
      std::shared_ptr<io::IoStatistics> ioStatistics,
      std::shared_ptr<IoStats> ioStats,
      folly::Executor* executor,
      const folly::F14FastMap<std::string, std::string>& fileReadOps = {})
      override {
    (readerOpts.cacheable() ? cacheableCalls_ : nonCacheableCalls_)
        .fetch_add(1, std::memory_order_relaxed);
    return delegate_->create(
        fileHandle,
        readerOpts,
        connectorQueryCtx,
        std::move(ioStatistics),
        std::move(ioStats),
        executor,
        fileReadOps);
  }

  uint64_t cacheableCalls() const {
    return cacheableCalls_.load(std::memory_order_relaxed);
  }

  uint64_t nonCacheableCalls() const {
    return nonCacheableCalls_.load(std::memory_order_relaxed);
  }

 private:
  const std::shared_ptr<facebook::velox::connector::BufferedInputBuilder>
      delegate_;
  std::atomic<uint64_t> cacheableCalls_{0};
  std::atomic<uint64_t> nonCacheableCalls_{0};
};

struct StatsFilterMetrics {
  cudf::size_type inputRowGroups{0};
  std::optional<cudf::size_type> rowGroupsAfterStats;
  cudf::size_type outputRows{0};
};

StatsFilterMetrics readParquetWithStatsFilter(
    const std::string& filePath,
    const RowTypePtr& rowType,
    const common::SubfieldFilters& filters,
    bool useJitFilter) {
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  auto const& expr =
      createAstFromSubfieldFilters(filters, tree, scalars, rowType);

  auto options =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info(filePath))
          .use_jit_filter(useJitFilter)
          .build();
  options.set_filter(expr);

  auto result = cudf::io::read_parquet(options);
  return {
      result.metadata.num_input_row_groups,
      result.metadata.num_row_groups_after_stats_filter,
      result.tbl->num_rows()};
}
} // namespace

class TableScanTest : public virtual CudfHiveConnectorTestBase {
 protected:
  void SetUp() override {
    CudfHiveConnectorTestBase::SetUp();
    ExchangeSource::factories().clear();
    ExchangeSource::registerFactory(createLocalExchangeSource);
  }

  static void SetUpTestCase() {
    CudfHiveConnectorTestBase::SetUpTestCase();
    parquet::registerParquetReaderFactory();
    // The set of GPU Presto functions a worker registers, so the routing of a
    // remaining filter (patch 42) sees the functions the GPU runs. The order
    // against registerCudf()'s builtins does not matter: no name is shared
    // with a common signature.
    facebook::velox::cudf_velox::registerPrestoFunctions(
        facebook::velox::cudf_velox::CudfConfig::getInstance()
            .functionNamePrefix);
  }

  static void TearDownTestCase() {
    facebook::velox::cudf_velox::unregisterFunctions();
    parquet::unregisterParquetReaderFactory();
    CudfHiveConnectorTestBase::TearDownTestCase();
  }

  // Writes 'data' to 'filePath' and returns a cuDF Hive scan of it with
  // 'remainingFilter'.
  core::PlanNodePtr makeRemainingFilterPlan(
      const RowVectorPtr& data,
      const std::string& remainingFilter,
      const std::shared_ptr<TempFilePath>& filePath) {
    writeToFile(filePath->getPath(), data);
    const auto rowType = asRowType(data->type());
    return PlanBuilder(pool_.get())
        .startTableScan()
        .connectorId(kCudfHiveConnectorId)
        .outputType(rowType)
        .dataColumns(rowType)
        .assignments(
            facebook::velox::exec::test::HiveConnectorTestBase::
                allRegularColumns(rowType))
        .remainingFilter(remainingFilter)
        .endTableScan()
        .planNode();
  }

  // Returns the cuDF Hive connector's reason for keeping the scan of
  // 'tableHandle' with 'assignments' on the CPU data source under the session
  // 'settings' (QueryConfig keys and values; Patch 126: the connector judges
  // with the session's whole QueryConfig, as the driver hands it), or nullopt
  // when its reader produces the scan (patch 42).
  static std::optional<std::string> cudfHandleUnsupportedReason(
      const facebook::velox::connector::ConnectorTableHandlePtr& tableHandle,
      const facebook::velox::connector::ColumnHandleMap& assignments,
      const std::unordered_map<std::string, std::string>& settings = {}) {
    const auto connector = std::dynamic_pointer_cast<
        facebook::velox::cudf_velox::connector::hive::CudfHiveConnector>(
        facebook::velox::connector::ConnectorRegistry::tryGet(
            kCudfHiveConnectorId));
    VELOX_CHECK_NOT_NULL(connector);
    return connector->unsupportedGpuScanReason(
        tableHandle, assignments, core::QueryConfig(settings));
  }

  // The same for the scan of 'plan', a TableScanNode.
  static std::optional<std::string> cudfScanUnsupportedReason(
      const core::PlanNodePtr& plan,
      const std::unordered_map<std::string, std::string>& settings = {}) {
    const auto scan =
        std::dynamic_pointer_cast<const core::TableScanNode>(plan);
    VELOX_CHECK_NOT_NULL(scan);
    return cudfHandleUnsupportedReason(
        scan->tableHandle(), scan->assignments(), settings);
  }

  // Patch 42: expects the connector to keep the scan of 'data' with
  // 'remainingFilter' on the CPU data source, which returns 'expected'. A
  // CPU TableScan gets no CudfToVelox after it; a GPU one does.
  void assertRemainingFilterOnCpu(
      const RowVectorPtr& data,
      const std::string& remainingFilter,
      const RowVectorPtr& expected) {
    SCOPED_TRACE(remainingFilter);
    const auto filePath = TempFilePath::create();
    auto plan = makeRemainingFilterPlan(data, remainingFilter, filePath);
    EXPECT_TRUE(cudfScanUnsupportedReason(plan).has_value());
    std::shared_ptr<Task> task;
    auto result = AssertQueryBuilder(plan)
                      .splits(makeCudfHiveConnectorSplits({filePath}))
                      .copyResults(pool_.get(), task);
    facebook::velox::test::assertEqualVectors(expected, result);
    EXPECT_EQ(toOperatorStats(task->taskStats()).count("CudfToVelox"), 0);
  }

  // Patch 126: runs the scan 'plan' over 'filePath' under the session
  // 'settings'. Returns its rows and whether it ran on the GPU (a GPU
  // TableScan gets a CudfToVelox after it, a CPU one does not); 'taskOut', when
  // given, receives the task.
  std::pair<RowVectorPtr, bool> runRemainingFilterScan(
      const core::PlanNodePtr& plan,
      const std::shared_ptr<TempFilePath>& filePath,
      const std::unordered_map<std::string, std::string>& settings = {},
      std::shared_ptr<Task>* taskOut = nullptr) {
    std::shared_ptr<Task> task;
    auto result = AssertQueryBuilder(plan)
                      .configs(settings)
                      .splits(makeCudfHiveConnectorSplits({filePath}))
                      .copyResults(pool_.get(), task);
    const bool onGpu =
        toOperatorStats(task->taskStats()).count("CudfToVelox") == 1;
    if (taskOut != nullptr) {
      *taskOut = task;
    }
    return {result, onGpu};
  }

  // Patch 126: expects the connector to admit the scan of 'data' with
  // 'remainingFilter', a filter with a cast Patch 42 refused by its text, to
  // the cuDF data source under the session 'settings', the filter to have run
  // in the reader, and the rows to equal the CPU data source's, which the scan
  // runs on under cudf.scan_remaining_filter_casts_enabled=false (Patch 42's
  // routing). Returns the GPU rows; 'gpuTaskOut', when given, receives the
  // GPU task.
  RowVectorPtr assertRemainingFilterGpuMatchesCpu(
      const RowVectorPtr& data,
      const std::string& remainingFilter,
      const std::unordered_map<std::string, std::string>& settings = {},
      std::shared_ptr<Task>* gpuTaskOut = nullptr) {
    SCOPED_TRACE(remainingFilter);
    const auto filePath = TempFilePath::create();
    auto plan = makeRemainingFilterPlan(data, remainingFilter, filePath);
    EXPECT_FALSE(cudfScanUnsupportedReason(plan, settings).has_value());
    std::shared_ptr<Task> gpuTask;
    const auto [gpuResult, onGpu] =
        runRemainingFilterScan(plan, filePath, settings, &gpuTask);
    EXPECT_TRUE(onGpu);
    EXPECT_GT(
        getTableScanRuntimeStat(
            gpuTask,
            facebook::velox::connector::Connector::kTotalRemainingFilterTime),
        0);
    if (gpuTaskOut != nullptr) {
      *gpuTaskOut = gpuTask;
    }

    auto& config = cudf_velox::CudfConfig::getInstance();
    const auto saved = config.scanRemainingFilterCastsEnabled;
    config.scanRemainingFilterCastsEnabled = false;
    SCOPE_EXIT {
      config.scanRemainingFilterCastsEnabled = saved;
    };
    EXPECT_TRUE(cudfScanUnsupportedReason(plan, settings).has_value());
    const auto [cpuResult, cpuOnGpu] =
        runRemainingFilterScan(plan, filePath, settings);
    EXPECT_FALSE(cpuOnGpu);
    facebook::velox::test::assertEqualVectors(cpuResult, gpuResult);
    return gpuResult;
  }

  // Patch 126: expects the connector to admit the scan of 'data' with
  // 'remainingFilter' and the query to fail, on the GPU and on the CPU data
  // source alike, with a message holding 'error'.
  void assertRemainingFilterFailsOnBothSides(
      const RowVectorPtr& data,
      const std::string& remainingFilter,
      const std::string& error) {
    SCOPED_TRACE(remainingFilter);
    const auto filePath = TempFilePath::create();
    auto plan = makeRemainingFilterPlan(data, remainingFilter, filePath);
    EXPECT_FALSE(cudfScanUnsupportedReason(plan).has_value());
    VELOX_ASSERT_THROW(
        AssertQueryBuilder(plan)
            .splits(makeCudfHiveConnectorSplits({filePath}))
            .copyResults(pool_.get()),
        error);
    auto& config = cudf_velox::CudfConfig::getInstance();
    const auto saved = config.scanRemainingFilterCastsEnabled;
    config.scanRemainingFilterCastsEnabled = false;
    SCOPE_EXIT {
      config.scanRemainingFilterCastsEnabled = saved;
    };
    EXPECT_TRUE(cudfScanUnsupportedReason(plan).has_value());
    VELOX_ASSERT_THROW(
        AssertQueryBuilder(plan)
            .splits(makeCudfHiveConnectorSplits({filePath}))
            .copyResults(pool_.get()),
        error);
  }

  // Patch 129: the rows of the set-membership scan tests: three nullable
  // VARCHAR columns holding the NULL cases of the design's tables 3.2 and 4.2
  // (a NULL element beside a match and beside none, every element NULL; a
  // NULL field beside a field some constant row holds and beside one no row
  // holds, both fields NULL).
  RowVectorPtr makeSetMembershipScanData() {
    return makeRowVector(
        {"c0", "c1", "c2"},
        {makeNullableFlatVector<std::string>(
             {"a",
              "c",
              "a",
              std::nullopt,
              std::nullopt,
              "a",
              std::nullopt,
              "c",
              "e",
              std::nullopt,
              "a",
              "a"}),
         makeNullableFlatVector<std::string>(
             {"b",
              "d",
              "d",
              "b",
              "zz",
              std::nullopt,
              std::nullopt,
              "b",
              "f",
              "q",
              "x",
              "b"}),
         makeNullableFlatVector<std::string>(
             {"x",
              "y",
              "z",
              "c",
              "b",
              "e",
              std::nullopt,
              "d",
              "g",
              "r",
              "b",
              "w"})});
  }

  // Patch 129: expects the connector to admit the scan 'plan' over 'filePath',
  // whose remaining filter is a set-membership shape simplifyForCudf()
  // rewrites (arrays_overlap over a constructor and a constant array, in or
  // eq over a row_constructor and constant rows), to the cuDF data source,
  // the filter to have run in the reader and the rows to equal 'expected';
  // then, under cudf.set_membership_rewrites_enabled=false, the connector to
  // refuse the scan naming the category and the CPU data source to return
  // the same rows. The Patch 128 pattern with the set-membership switch in
  // place of the try switch: the cast switch of
  // assertRemainingFilterGpuMatchesCpu() does not route these filters to the
  // CPU.
  void assertSetMembershipFilterGpuMatchesCpu(
      const core::PlanNodePtr& plan,
      const std::shared_ptr<TempFilePath>& filePath,
      const RowVectorPtr& expected) {
    const auto gpuReason = cudfScanUnsupportedReason(plan);
    EXPECT_FALSE(gpuReason.has_value()) << gpuReason.value_or("");
    std::shared_ptr<Task> gpuTask;
    const auto [gpuResult, onGpu] =
        runRemainingFilterScan(plan, filePath, {}, &gpuTask);
    EXPECT_TRUE(onGpu);
    EXPECT_GT(
        getTableScanRuntimeStat(
            gpuTask,
            facebook::velox::connector::Connector::kTotalRemainingFilterTime),
        0);
    facebook::velox::test::assertEqualVectors(expected, gpuResult);

    auto& config = cudf_velox::CudfConfig::getInstance();
    const auto saved = config.setMembershipRewritesEnabled;
    config.setMembershipRewritesEnabled = false;
    SCOPE_EXIT {
      config.setMembershipRewritesEnabled = saved;
    };
    const auto cpuReason = cudfScanUnsupportedReason(plan);
    ASSERT_TRUE(cpuReason.has_value());
    EXPECT_NE(
        cpuReason->find("set membership stays on the CPU"), std::string::npos)
        << cpuReason.value();
    const auto [cpuResult, cpuOnGpu] = runRemainingFilterScan(plan, filePath);
    EXPECT_FALSE(cpuOnGpu);
    facebook::velox::test::assertEqualVectors(cpuResult, gpuResult);
  }

  std::vector<RowVectorPtr> makeVectors(
      int32_t count,
      int32_t rowsPerVector,
      const RowTypePtr& rowType = nullptr) {
    auto inputs = rowType ? rowType : rowType_;
    return CudfHiveConnectorTestBase::makeVectors(inputs, count, rowsPerVector);
  }

  std::shared_ptr<TempFilePath> writeUnsupportedMapInput() {
    auto input = makeRowVector(
        {"k", "m"},
        {makeFlatVector<int64_t>({1, 2}),
         makeMapVector<int64_t, int64_t>({{{10, 100}}, {{20, 200}}})});
    auto filePath = TempFilePath::create();
    auto fs = filesystems::getFileSystem(filePath->getPath(), {});
    auto writeFile = fs->openFileForWrite(
        filePath->getPath(),
        {.shouldCreateParentDirectories = true,
         .shouldThrowOnFileAlreadyExists = false});
    auto sink = std::make_unique<dwio::common::WriteFileSink>(
        std::move(writeFile), filePath->getPath());
    auto writerPool =
        rootPool_->addAggregateChild("TableScanTest.UnsupportedMapWriter");
    dwio::common::WriterOptions options;
    options.memoryPool = writerPool.get();
    parquet::Writer writer(
        std::move(sink), options, writerPool, asRowType(input->type()));
    writer.write(input);
    writer.close();
    return filePath;
  }

  Split makeCudfHiveSplit(std::string path, int64_t splitWeight = 0) {
    return Split(makeCudfHiveConnectorSplit(std::move(path), splitWeight));
  }

  // Returns a split of 'filePath' that carries 'partitionKeys'.
  static std::shared_ptr<facebook::velox::connector::ConnectorSplit>
  makePartitionedSplit(
      const std::string& filePath,
      const std::unordered_map<std::string, std::optional<std::string>>&
          partitionKeys) {
    auto builder = hive::HiveConnectorSplitBuilder(filePath)
                       .connectorId(kCudfHiveConnectorId)
                       .fileFormat(dwio::common::FileFormat::PARQUET);
    for (const auto& [name, value] : partitionKeys) {
      builder.partitionKey(name, value);
    }
    return builder.build();
  }

  std::shared_ptr<Task> assertQuery(
      const PlanNodePtr& plan,
      const std::shared_ptr<facebook::velox::connector::ConnectorSplit>&
          parquetSplit,
      const std::string& duckDbSql) {
    return OperatorTestBase::assertQuery(plan, {parquetSplit}, duckDbSql);
  }

  std::shared_ptr<Task> assertQuery(
      const PlanNodePtr& plan,
      const Split&& split,
      const std::string& duckDbSql) {
    return OperatorTestBase::assertQuery(plan, {split}, duckDbSql);
  }

  std::shared_ptr<Task> assertQuery(
      const PlanNodePtr& plan,
      const std::vector<std::shared_ptr<TempFilePath>>& filePaths,
      const std::string& duckDbSql) {
    return CudfHiveConnectorTestBase::assertQuery(plan, filePaths, duckDbSql);
  }

  // Run query with spill enabled.
  std::shared_ptr<Task> assertQuery(
      const PlanNodePtr& plan,
      const std::vector<std::shared_ptr<TempFilePath>>& filePaths,
      const std::string& spillDirectory,
      const std::string& duckDbSql) {
    return AssertQueryBuilder(plan, duckDbQueryRunner_)
        .spillDirectory(spillDirectory)
        .config(core::QueryConfig::kSpillEnabled, false)
        .config(core::QueryConfig::kAggregationSpillEnabled, false)
        .splits(makeCudfHiveConnectorSplits(filePaths))
        .assertResults(duckDbSql);
  }

  core::PlanNodePtr tableScanNode() {
    return tableScanNode(rowType_);
  }

  core::PlanNodePtr tableScanNode(const RowTypePtr& outputType) {
    auto tableHandle = makeTableHandle();
    return PlanBuilder(pool_.get())
        .startTableScan()
        .outputType(outputType)
        .tableHandle(tableHandle)
        .endTableScan()
        .planNode();
  }

  static PlanNodeStats getTableScanStats(const std::shared_ptr<Task>& task) {
    auto planStats = toPlanStats(task->taskStats());
    return std::move(planStats.at("0"));
  }

  static std::unordered_map<std::string, RuntimeMetric>
  getTableScanRuntimeStats(const std::shared_ptr<Task>& task) {
    return task->taskStats().pipelineStats[0].operatorStats[0].runtimeStats;
  }

  // Runtime stats omit zero-valued counters, so a missing stat reads as zero.
  static int64_t getTableScanRuntimeStat(
      const std::shared_ptr<Task>& task,
      std::string_view name) {
    const auto runtimeStats = getTableScanRuntimeStats(task);
    const auto it = runtimeStats.find(std::string(name));
    return it == runtimeStats.end() ? 0 : it->second.sum;
  }

  // Writes 'data' to 'filePath' with the cuDF Parquet writer: row groups of
  // 10,000 rows, pages of at most 2,000 rows, and the given compression, page
  // header version and statistics level (STATISTICS_COLUMN adds the column
  // and offset indexes). The chunks of 'uncompressedColumns' are written
  // without compression. Returns the number of row groups written.
  int64_t writeParquet(
      const std::string& filePath,
      const RowVectorPtr& data,
      cudf::io::compression_type compression,
      bool v2Headers,
      cudf::io::statistics_freq statistics,
      const std::vector<size_t>& uncompressedColumns = {}) {
    auto stream = cudf_velox::cudfGlobalStreamPool().get_stream();
    auto table = cudf_velox::with_arrow::toCudfTable(
        data, pool(), stream, cudf_velox::get_output_mr());
    stream.sync();
    const auto rowType = asRowType(data->type());
    cudf::io::table_input_metadata metadata(table->view());
    for (size_t i = 0; i < rowType->size(); ++i) {
      metadata.column_metadata[i].set_name(rowType->nameOf(i));
    }
    for (const auto column : uncompressedColumns) {
      metadata.column_metadata[column].set_skip_compression(true);
    }
    const auto options = cudf::io::parquet_writer_options::builder(
                             cudf::io::sink_info(filePath), table->view())
                             .metadata(metadata)
                             .compression(compression)
                             .write_v2_headers(v2Headers)
                             .stats_level(statistics)
                             .row_group_size_rows(10'000)
                             .max_page_fragment_size(1'000)
                             .max_page_size_rows(2'000)
                             .build();
    cudf::io::write_parquet(options, stream);
    return cudf::io::read_parquet_metadata(cudf::io::source_info(filePath))
        .num_rowgroups();
  }

  struct PageSplitSettings {
    uint32_t rows;
    bool verify;
    bool singleCopy{false};
    bool stringsOnly{false};
  };

  static void setPageSplitSettings(
      AssertQueryBuilder& query,
      const PageSplitSettings& settings) {
    using cudf_velox::connector::hive::CudfHiveConfig;
    query
        .connectorSessionProperty(
            kCudfHiveConnectorId,
            CudfHiveConfig::kKvikioHostCacheDecompressedMaxPageRowsSession,
            std::to_string(settings.rows))
        .connectorSessionProperty(
            kCudfHiveConnectorId,
            CudfHiveConfig::kKvikioHostCacheDecompressedPageSplitVerifySession,
            settings.verify ? "true" : "false")
        .connectorSessionProperty(
            kCudfHiveConnectorId,
            CudfHiveConfig::kKvikioHostCacheDecompressedSingleCopySession,
            settings.singleCopy ? "true" : "false")
        .connectorSessionProperty(
            kCudfHiveConnectorId,
            CudfHiveConfig::kKvikioHostCacheDecompressedStringsOnlySession,
            settings.stringsOnly ? "true" : "false");
  }

  // Scans 'splits' through KvikIO and its host cache, which holds the column
  // chunks decompressed or as they are in the file, and checks the rows
  // against 'duckDbSql'.
  std::shared_ptr<Task> scanThroughKvikioHostCache(
      const core::PlanNodePtr& plan,
      std::vector<std::shared_ptr<ConnectorSplit>> splits,
      bool decompressed,
      const std::string& duckDbSql = "SELECT * FROM tmp",
      std::optional<PageSplitSettings> pageSplit = std::nullopt) {
    using cudf_velox::connector::hive::CudfHiveConfig;
    AssertQueryBuilder query(plan, duckDbQueryRunner_);
    if (pageSplit) {
      setPageSplitSettings(query, *pageSplit);
    }
    return query
        .connectorSessionProperty(
            kCudfHiveConnectorId,
            CudfHiveConfig::kUseBufferedInputSession,
            "false")
        .connectorSessionProperty(
            kCudfHiveConnectorId,
            CudfHiveConfig::kKvikioHostCacheEnabledSession,
            "true")
        .connectorSessionProperty(
            kCudfHiveConnectorId,
            CudfHiveConfig::kKvikioHostCacheDecompressedSession,
            decompressed ? "true" : "false")
        .splits(std::move(splits))
        .assertResults(duckDbSql);
  }

  // What a scan with cudf.hive.kvikio-host-cache-decompressed did with the
  // column chunks it read.
  struct DecompressedChunkCounts {
    // Chunks the reader was told are UNCOMPRESSED and read from the cache.
    int64_t patched{0};
    // Chunks left as they are, in total and because the file holds them
    // uncompressed. The cuDF writer leaves a chunk uncompressed when
    // compression does not make it smaller, so the tests do not assume that
    // every chunk of a compressed file is compressed.
    int64_t refused{0};
    int64_t uncompressed{0};
    // Chunks fetched, decompressed and cached by this scan.
    int64_t filled{0};
  };

  static DecompressedChunkCounts decompressedChunkCounts(
      const std::shared_ptr<Task>& task) {
    return {
        .patched = getTableScanRuntimeStat(
            task, "cudfKvikioDecompressedPatchedChunks"),
        .refused = getTableScanRuntimeStat(
            task, "cudfKvikioDecompressedRefusedChunks"),
        .uncompressed = getTableScanRuntimeStat(
            task, "cudfKvikioDecompressedRefusedUncompressed"),
        .filled = getTableScanRuntimeStat(task, "cudfKvikioDecompressedChunks"),
    };
  }

  // Rows with the shapes of a clip table: plain and dictionary strings,
  // integers, doubles and a column that is null in 12 of 13 rows.
  RowVectorPtr makeDecompressedScanData(vector_size_t numRows) {
    return makeRowVector(
        {"c0", "c1", "c2", "c3", "c4"},
        {makeFlatVector<int64_t>(numRows, [](auto row) { return row * 7; }),
         makeFlatVector<double>(numRows, [](auto row) { return row * 0.25; }),
         makeFlatVector<std::string>(
             numRows,
             [](auto row) { return fmt::format("session-{}", row % 97); }),
         makeFlatVector<std::string>(
             numRows,
             [](auto row) {
               return fmt::format("clip-{:08}-{}", row, row * 31 % 1'009);
             }),
         makeFlatVector<int64_t>(
             numRows,
             [](auto row) { return row; },
             [](auto row) { return row % 13 != 0; })});
  }

  // Three groups of 10,000 rows with a unique PLAIN ID, a nullable
  // dictionary ID and a numeric row number to make value shifts visible.
  RowVectorPtr makePageSplitLookupData() {
    constexpr vector_size_t kRows = 30'000;
    return makeRowVector(
        {"id", "id_nulls", "payload"},
        {makeFlatVector<std::string>(
             kRows, [](auto row) { return fmt::format("clip-{:08}", row); }),
         makeFlatVector<std::string>(
             kRows,
             [](auto row) {
               return fmt::format("s-{}-{}", row / 10'000, (row / 37) % 97);
             },
             nullEvery(7)),
         makeFlatVector<int64_t>(kRows, [](auto row) { return row; })});
  }

  // Row groups of a table that is looked up by id: 'numRowGroups' vectors of
  // 'rowsPerGroup' rows with a unique id ("key-<row group>-<row>"), the same
  // id with every third one NULL, and a payload.
  std::vector<RowVectorPtr> makeKeySketchRowGroups(
      int numRowGroups,
      vector_size_t rowsPerGroup) {
    std::vector<RowVectorPtr> rowGroups;
    for (int rowGroup = 0; rowGroup < numRowGroups; ++rowGroup) {
      const auto idAt = [rowGroup](auto row) {
        return fmt::format("key-{}-{:06}", rowGroup, row * 7 % 1'000'003);
      };
      rowGroups.push_back(makeRowVector(
          {"id", "id_nulls", "payload"},
          {makeFlatVector<std::string>(rowsPerGroup, idAt),
           makeFlatVector<std::string>(
               rowsPerGroup, idAt, [](auto row) { return row % 3 == 0; }),
           makeFlatVector<int64_t>(rowsPerGroup, [rowGroup](auto row) {
             return rowGroup * 1'000'000LL + row;
           })}));
    }
    return rowGroups;
  }

  // Writes one row group per vector of 'rowGroups' to 'filePath' with the
  // Velox Parquet writer: a CPU writer, so every chunk is compressed when
  // 'compression' names a codec and none is with CompressionKind_NONE, which
  // the cuDF writer does not promise. The pages are V1 and, without
  // 'dictionary', PLAIN.
  void writeKeySketchFile(
      const std::string& filePath,
      const std::vector<RowVectorPtr>& rowGroups,
      common::CompressionKind compression,
      bool dictionary = false) {
    auto fs = filesystems::getFileSystem(filePath, {});
    auto writeFile = fs->openFileForWrite(
        filePath,
        {.shouldCreateParentDirectories = true,
         .shouldThrowOnFileAlreadyExists = false});
    auto sink = std::make_unique<dwio::common::WriteFileSink>(
        std::move(writeFile), filePath);
    auto writerPool =
        rootPool_->addAggregateChild("TableScanTest.KeySketchWriter");
    dwio::common::WriterOptions options;
    options.memoryPool = writerPool.get();
    options.compressionKind = compression;
    auto parquetOptions = std::make_shared<parquet::ParquetWriterOptions>();
    parquetOptions->enableDictionary = dictionary;
    parquetOptions->useParquetDataPageV2 = false;
    options.formatSpecificOptions = std::move(parquetOptions);
    parquet::Writer writer(
        std::move(sink), options, writerPool, rowGroups.front()->rowType());
    for (const auto& rowGroup : rowGroups) {
      writer.write(rowGroup);
      // Ends the row group.
      writer.flush();
    }
    writer.close();
  }

  // How a scan with a filter above it reads for the tests of the key
  // sketches.
  struct KeySketchScan {
    // cudf.hive.key-sketch-enabled.
    bool enabled{true};
    // cudf.hive.kvikio-host-cache-decompressed.
    bool decompressedCache{true};
    // Bits per value of the sketches the scan asks for. Far above the
    // default, so that no test meets a false positive.
    std::string bitsPerKey{"64"};
    // Makes the filters the scan itself applies (the subfield filters of its
    // table handle), and the same condition in SQL for DuckDB. Empty: the
    // scan has no filter of its own.
    std::function<common::SubfieldFilters()> scanFilters;
    std::string scanFiltersSql;
    // cudf.hive.host-row-group-pruning, when set.
    std::optional<bool> hostRowGroupPruning;
    std::optional<PageSplitSettings> pageSplit;
  };

  // Scans 'splits' of a file of makeKeySketchRowGroups() through KvikIO and
  // its host cache with 'filter' directly above the scan, and checks the
  // rows against DuckDB.
  std::shared_ptr<Task> scanWithFilterAbove(
      std::vector<std::shared_ptr<ConnectorSplit>> splits,
      const std::string& filter,
      const KeySketchScan& scan) {
    using cudf_velox::connector::hive::CudfHiveConfig;
    const auto rowType =
        ROW({"id", "id_nulls", "payload"}, {VARCHAR(), VARCHAR(), BIGINT()});
    const auto tableHandle = scan.scanFilters
        ? makeTableHandle("parquet_table", rowType, scan.scanFilters(), nullptr)
        : makeTableHandle();
    const auto plan = PlanBuilder(pool_.get())
                          .startTableScan()
                          .outputType(rowType)
                          .tableHandle(tableHandle)
                          .endTableScan()
                          .filter(filter)
                          .planNode();
    AssertQueryBuilder query(plan, duckDbQueryRunner_);
    query
        .connectorSessionProperty(
            kCudfHiveConnectorId,
            CudfHiveConfig::kUseBufferedInputSession,
            "false")
        .connectorSessionProperty(
            kCudfHiveConnectorId,
            CudfHiveConfig::kKvikioHostCacheEnabledSession,
            "true")
        .connectorSessionProperty(
            kCudfHiveConnectorId,
            CudfHiveConfig::kKvikioHostCacheDecompressedSession,
            scan.decompressedCache ? "true" : "false")
        .connectorSessionProperty(
            kCudfHiveConnectorId,
            CudfHiveConfig::kKeySketchEnabledSession,
            scan.enabled ? "true" : "false")
        .connectorSessionProperty(
            kCudfHiveConnectorId,
            CudfHiveConfig::kKeySketchBitsPerKeySession,
            scan.bitsPerKey);
    if (scan.pageSplit) {
      setPageSplitSettings(query, *scan.pageSplit);
    }
    if (scan.hostRowGroupPruning.has_value()) {
      query.connectorSessionProperty(
          kCudfHiveConnectorId,
          CudfHiveConfig::kHostRowGroupPruningSession,
          *scan.hostRowGroupPruning ? "true" : "false");
    }
    auto sql = "SELECT * FROM tmp WHERE " + filter;
    if (!scan.scanFiltersSql.empty()) {
      sql += " AND " + scan.scanFiltersSql;
    }
    return query.splits(std::move(splits)).assertResults(sql);
  }

  // Returns when no build of key sketches waits or runs. The builds a scan
  // asked for are registered before the scan ends.
  static void waitForKeySketchBuilds() {
    auto& cache =
        cudf_velox::connector::hive::ParquetKeySketchCache::instance();
    for (int i = 0; i < 6'000 && cache.stats().numPending > 0; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ASSERT_EQ(cache.stats().numPending, 0);
  }

  // The rows the TableScan operator of 'task' returned.
  static int64_t scanOutputRows(const std::shared_ptr<Task>& task) {
    return static_cast<int64_t>(
        task->taskStats().pipelineStats[0].operatorStats[0].outputPositions);
  }

  // Whether the scan of 'task' reported any counter of the key sketches.
  static bool hasKeySketchStats(const std::shared_ptr<Task>& task) {
    for (const auto& [name, _] : getTableScanRuntimeStats(task)) {
      if (name.rfind("cudfKeySketch", 0) == 0) {
        return true;
      }
    }
    return false;
  }

  // Patch 146: resets the connector with 'properties' and with small splits
  // read by the Velox reader, which the test base turns off for the tests of
  // the cuDF reader. Patch 151: the data source copies the rows of each such
  // split to the device itself, one batch per split, which the tests of
  // Patch 146 count, unless 'properties' sets
  // cudf.hive.small-split-cpu-read-coalesce.
  void enableSmallSplitCpuRead(
      std::unordered_map<std::string, std::string> properties = {}) {
    using cudf_velox::connector::hive::CudfHiveConfig;
    properties.emplace(CudfHiveConfig::kSmallSplitCpuRead, "true");
    properties.emplace(CudfHiveConfig::kSmallSplitCpuReadCoalesce, "false");
    resetCudfHiveConnector(
        std::make_shared<config::ConfigBase>(std::move(properties)));
  }

  // Patch 151: the same with the connector's default for the rows of those
  // splits: they leave the data source as host batches for the operator
  // behind the TableScan.
  void enableSmallSplitCoalescing(
      std::unordered_map<std::string, std::string> properties = {}) {
    properties.emplace(
        cudf_velox::connector::hive::CudfHiveConfig::kSmallSplitCpuReadCoalesce,
        "true");
    enableSmallSplitCpuRead(std::move(properties));
  }

  // Patch 151: the runtime stat 'name' of the operators of type
  // 'operatorType' of 'task' taken together; a metric without entries when
  // the task has no such operator or the operators have no such stat.
  static RuntimeMetric getOperatorRuntimeStat(
      const std::shared_ptr<Task>& task,
      const std::string& operatorType,
      std::string_view name) {
    const auto operatorStats = toOperatorStats(task->taskStats());
    const auto stats = operatorStats.find(operatorType);
    if (stats == operatorStats.end()) {
      return RuntimeMetric();
    }
    const auto metric = stats->second.runtimeStats.find(std::string(name));
    if (metric == stats->second.runtimeStats.end()) {
      return RuntimeMetric();
    }
    return metric->second;
  }

  // Verifies I/O is bounded by one footer and one data read of the unique file.
  static void assertStorageReadStats(
      const std::unordered_map<std::string, RuntimeMetric>& runtimeStats,
      int64_t fileSize) {
    for (const auto key : {
             io::kStorageReadBytes,
             cudf_velox::connector::hive::CudfHiveDataSource::
                 kDwioStorageReadBytes,
         }) {
      const auto& metric = runtimeStats.at(std::string(key));
      EXPECT_GT(metric.sum, 0);
      EXPECT_LE(metric.sum, 2 * fileSize);
    }
  }

  static int64_t getSkippedStridesStat(const std::shared_ptr<Task>& task) {
    VELOX_NYI(
        "RuntimeStats not yet implemented for the cudf CudfHiveConnector");
    // return getTableScanRuntimeStats(task)["skippedStrides"].sum;
  }

  static int64_t getSkippedSplitsStat(const std::shared_ptr<Task>& task) {
    VELOX_NYI(
        "RuntimeStats not yet implemented for the cudf CudfHiveConnector");
    // return getTableScanRuntimeStats(task)["skippedSplits"].sum;
  }

  static void waitForFinishedDrivers(
      const std::shared_ptr<Task>& task,
      uint32_t n) {
    // Limit wait to 10 seconds.
    size_t iteration{0};
    while (task->numFinishedDrivers() < n and iteration < 100) {
      /* sleep override */
      usleep(100'000); // 0.1 second.
      ++iteration;
    }
    ASSERT_EQ(n, task->numFinishedDrivers());
  }

  void writeCompactDecimalParquet(
      const std::shared_ptr<TempFilePath>& filePath,
      const RowVectorPtr& vector) {
    auto fs = filesystems::getFileSystem(filePath->getPath(), {});
    auto writeFile = fs->openFileForWrite(
        filePath->getPath(),
        {.shouldCreateParentDirectories = true,
         .shouldThrowOnFileAlreadyExists = false});
    auto sink = std::make_unique<dwio::common::WriteFileSink>(
        std::move(writeFile), filePath->getPath());
    auto writerPool =
        rootPool_->addAggregateChild("TableScanTest.ParquetWriter");
    dwio::common::WriterOptions options;
    options.memoryPool = writerPool.get();
    auto parquetOptions = std::make_shared<parquet::ParquetWriterOptions>();
    parquetOptions->enableStoreDecimalAsInteger = true;
    options.formatSpecificOptions = std::move(parquetOptions);
    parquet::Writer writer(
        std::move(sink), options, writerPool, vector->rowType());
    writer.write(vector);
    writer.close();
  }

  void assertDecimalScanRoundTrip(
      const RowVectorPtr& vector,
      const RowTypePtr& rowType) {
    auto filePath = TempFilePath::create();
    writeCompactDecimalParquet(filePath, vector);
    createDuckDbTable({vector});

    auto assignments =
        facebook::velox::exec::test::HiveConnectorTestBase::allRegularColumns(
            rowType);
    auto plan = PlanBuilder(pool_.get())
                    .startTableScan()
                    .connectorId(kCudfHiveConnectorId)
                    .outputType(rowType)
                    .dataColumns(rowType)
                    .assignments(assignments)
                    .endTableScan()
                    .planNode();

    AssertQueryBuilder(plan, duckDbQueryRunner_)
        .splits(makeCudfHiveConnectorSplits({filePath}))
        .assertResults("SELECT * FROM tmp");
  }

  RowTypePtr rowType_{
      ROW({"c0", "c1", "c2", "c3", "c4", "c5", "c6"},
          {INTEGER(),
           VARCHAR(),
           TINYINT(),
           DOUBLE(),
           BIGINT(),
           VARCHAR(),
           REAL()})};
};

class TableScanTestParameterized : public TableScanTest,
                                   public testing::WithParamInterface<bool> {};

TEST(CudfHiveConnectorSplitTest, cacheability) {
  namespace cudfHive = facebook::velox::cudf_velox::connector::hive;

  EXPECT_TRUE(
      cudfHive::CudfHiveConnectorSplitBuilder("/tmp/default.parquet")
          .connectorId("test")
          .build()
          ->cacheable);

  auto split =
      cudfHive::CudfHiveConnectorSplitBuilder("/tmp/non-cacheable.parquet")
          .connectorId("test")
          .cacheable(false)
          .build();
  EXPECT_FALSE(split->cacheable);

  auto serialized = split->serialize();
  ASSERT_TRUE(serialized.count("cacheable"));
  EXPECT_FALSE(serialized["cacheable"].asBool());
  EXPECT_FALSE(cudfHive::CudfHiveConnectorSplit::create(serialized)->cacheable);

  // Serializations from before the flag existed read as cacheable.
  serialized.erase("cacheable");
  ASSERT_FALSE(serialized.count("cacheable"));
  EXPECT_TRUE(cudfHive::CudfHiveConnectorSplit::create(serialized)->cacheable);
}

TEST_F(TableScanTest, nonCacheableSplitReachesBufferedInput) {
  resetCudfHiveConnector(
      std::make_shared<config::ConfigBase>(
          std::unordered_map<std::string, std::string>{
              {cudf_velox::connector::hive::CudfHiveConfig::kUseBufferedInput,
               "true"}}));

  auto vectors = makeVectors(1, 100);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);

  // Copy the shared pointer. registerBuilder() mutates the static shared
  // pointer returned by getInstance().
  auto originalBuilder =
      facebook::velox::connector::BufferedInputBuilder::getInstance();
  auto capturingBuilder =
      std::make_shared<CacheabilityCapturingBufferedInputBuilder>(
          originalBuilder);
  facebook::velox::connector::BufferedInputBuilder::registerBuilder(
      capturingBuilder);
  auto restoreBuilder = folly::makeGuard([originalBuilder]() {
    facebook::velox::connector::BufferedInputBuilder::registerBuilder(
        originalBuilder);
  });

  auto split = facebook::velox::connector::hive::HiveConnectorSplitBuilder(
                   filePath->getPath())
                   .connectorId(kCudfHiveConnectorId)
                   .fileFormat(dwio::common::FileFormat::PARQUET)
                   .cacheable(false)
                   .build();
  assertQuery(tableScanNode(), split, "SELECT * FROM tmp");

  EXPECT_GT(capturingBuilder->nonCacheableCalls(), 0);
  EXPECT_EQ(capturingBuilder->cacheableCalls(), 0);
}

// Patch 62: under device memory pressure the scan waits, bounded, before each
// chunk instead of reading into the pressure. The threshold is set so that any
// use of the device counts as pressure and the bound to a few waits per chunk;
// the rows come out the same and the waits are counted.
TEST_F(TableScanTest, scanWaitsForDeviceMemoryUnderPressure) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto savedFraction = config.scanMemoryWaitFraction;
  const auto savedMaxMs = config.scanMemoryWaitMaxMs;
  config.scanMemoryWaitFraction = 0.9999;
  config.scanMemoryWaitMaxMs = 60;
  SCOPE_EXIT {
    config.scanMemoryWaitFraction = savedFraction;
    config.scanMemoryWaitMaxMs = savedMaxMs;
  };

  auto vectors = makeVectors(3, 1'000);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);

  auto task =
      assertQuery(tableScanNode(), makePartitionedSplit(filePath->getPath(), {}), "SELECT * FROM tmp");
  EXPECT_GT(getTableScanRuntimeStat(task, "cudfScanMemoryWaits"), 0);
  EXPECT_GT(getTableScanRuntimeStat(task, "cudfScanMemoryWaitMs"), 0);
}

// Patch 64: with one chunk-read slot for the whole process and a byte budget
// too small for any chunk (so only a read with none in flight is admitted),
// several splits read by several drivers still come out complete, one chunk
// at a time, and the waits for admission are counted.
// Patch 74: the scan admission reserves what a chunk of a table really takes,
// learned from the chunks read: cudfTableDeviceBytes() counts fixed-width
// data, string chars and offsets and null masks (the Parquet row-group bytes
// the first reservation goes by count a dictionary-encoded string column as
// dictionary and indices, far below the materialized values).
TEST_F(TableScanTest, chunkDeviceBytesCountStringsOffsetsAndNullMasks) {
  constexpr int32_t kRows = 100;
  std::vector<int64_t> numbers(kRows);
  std::iota(numbers.begin(), numbers.end(), 1);
  std::vector<std::string> tenChars(kRows, "abcdefghij");
  std::vector<std::optional<std::string>> sparse(kRows);
  for (int32_t i = 0; i < kRows; i += 2) {
    sparse[i] = "wxyz";
  }
  auto rows = makeRowVector(
      {"c0", "c1", "c2"},
      {makeFlatVector<int64_t>(numbers),
       makeFlatVector<std::string>(tenChars),
       makeNullableFlatVector<std::string>(sparse)});
  auto stream = cudf_velox::cudfGlobalStreamPool().get_stream();
  auto table = cudf_velox::with_arrow::toCudfTable(
      rows, pool(), stream, cudf_velox::get_output_mr());
  stream.sync();
  const auto view = table->view();
  const auto offsetBytes = [&](int column) {
    return static_cast<std::size_t>(kRows + 1) *
        cudf::size_of(
               cudf::strings_column_view(view.column(column)).offsets().type());
  };
  // A null mask counts whenever the column carries one (the Arrow import may
  // give a column without nulls one too): what the device holds.
  const auto maskBytes = [&](int column) {
    return view.column(column).nullable()
        ? cudf::bitmask_allocation_size_bytes(kRows)
        : std::size_t{0};
  };
  EXPECT_TRUE(view.column(2).nullable());
  const std::size_t expected = (kRows * sizeof(int64_t) + maskBytes(0)) +
      (kRows * 10 + offsetBytes(1) + maskBytes(1)) +
      (kRows / 2 * 4 + offsetBytes(2) + maskBytes(2));
  EXPECT_EQ(
      cudf_velox::connector::hive::cudfTableDeviceBytes(view, stream),
      expected);
  EXPECT_EQ(
      cudf_velox::connector::hive::cudfTableDeviceBytes(
          view.select({0}), stream),
      kRows * sizeof(int64_t) + maskBytes(0));
}

// Patches 77 and 78: the admission learns what a chunk takes per row and read
// column, so a projection of seen columns reserves their sum for the rows of
// the next split and a projection with a column never seen in the process
// reads its first chunk alone.
TEST_F(TableScanTest, learnedChunkBytesPerColumn) {
  using cudf_velox::connector::hive::LearnedChunkBytes;
  auto& learned = LearnedChunkBytes::instance();
  learned.clearForTesting();
  EXPECT_FALSE(learned.estimate("t", {"c0"}, 1000).has_value());

  constexpr int32_t kRows = 1000;
  std::vector<int64_t> numbers(kRows);
  std::iota(numbers.begin(), numbers.end(), 1);
  auto rows = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>(numbers),
       makeFlatVector<std::string>(kRows, [](auto row) {
         return std::string(1 + row % 7, 'x');
       })});
  auto stream = cudf_velox::cudfGlobalStreamPool().get_stream();
  auto table = cudf_velox::with_arrow::toCudfTable(
      rows, pool(), stream, cudf_velox::get_output_mr());
  stream.sync();
  const auto view = table->view();
  const auto bytes0 =
      cudf_velox::connector::hive::cudfTableDeviceBytes(view.select({0}), stream);
  const auto bytes1 =
      cudf_velox::connector::hive::cudfTableDeviceBytes(view.select({1}), stream);
  ASSERT_GT(bytes0, 0);
  ASSERT_GT(bytes1, bytes0);

  // Bytes per row are rounded up per column: the estimate for the rows seen
  // is at least what the chunk took and at most a byte per row and column
  // more.
  const auto within = [&](std::optional<std::size_t> estimate,
                          std::size_t bytes,
                          std::size_t rows,
                          std::size_t columns) {
    return estimate.has_value() && *estimate >= bytes &&
        *estimate <= bytes + rows * columns;
  };
  EXPECT_EQ(learned.observe("t", {"c0", "c1"}, view, stream), bytes0 + bytes1);
  EXPECT_EQ(learned.observations("t", "c0"), 1);
  EXPECT_EQ(learned.observations("t", "c2"), 0);
  EXPECT_TRUE(within(learned.estimate("t", {"c0"}, kRows), bytes0, kRows, 1));
  EXPECT_TRUE(within(
      learned.estimate("t", {"c1", "c0"}, kRows), bytes0 + bytes1, kRows, 2));
  // The estimate follows the rows of the next split, not the chunk seen.
  EXPECT_TRUE(within(
      learned.estimate("t", {"c1", "c0"}, 3 * kRows),
      3 * (bytes0 + bytes1),
      3 * kRows,
      2));
  // A column not seen yet makes the projection unknown; another table too.
  EXPECT_FALSE(learned.estimate("t", {"c0", "c2"}, kRows).has_value());
  EXPECT_FALSE(learned.estimate("u", {"c0"}, kRows).has_value());
  // The names are the trailing columns: a prepended column is not named.
  EXPECT_EQ(learned.observe("u", {"c1"}, view, stream), bytes0 + bytes1);
  EXPECT_TRUE(within(learned.estimate("u", {"c1"}, kRows), bytes1, kRows, 1));
  // The largest bytes per row seen per column stay: a smaller chunk of the
  // same shape (100 rows) cannot lower them (its per-row figures are the same
  // or, through the null mask's rounding, slightly higher).
  constexpr int32_t kSmallRows = 100;
  std::vector<int64_t> smallNumbers(kSmallRows);
  std::iota(smallNumbers.begin(), smallNumbers.end(), 1);
  auto smallRows = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>(smallNumbers),
       makeFlatVector<std::string>(kSmallRows, [](auto row) {
         return std::string(1 + row % 7, 'x');
       })});
  auto smallTable = cudf_velox::with_arrow::toCudfTable(
      smallRows, pool(), stream, cudf_velox::get_output_mr());
  stream.sync();
  const auto smallView = smallTable->view();
  const auto smallBytes =
      cudf_velox::connector::hive::cudfTableDeviceBytes(smallView, stream);
  EXPECT_EQ(learned.observe("t", {"c0", "c1"}, smallView, stream), smallBytes);
  EXPECT_EQ(learned.observations("t", "c0"), 2);
  EXPECT_TRUE(within(
      learned.estimate("t", {"c0", "c1"}, kRows), bytes0 + bytes1, kRows, 2));
  learned.clearForTesting();
  EXPECT_FALSE(learned.estimate("t", {"c0"}, kRows).has_value());
}

namespace {

// The null mask of a column that has none.
cuda::device_buffer<std::byte> noNullMask(
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  return cudf::create_null_mask(
      0, cudf::mask_state::UNALLOCATED, stream, cudf::memory_resources{mr, mr});
}

// An all-valid null mask as cuDF allocates one for 'numRows' rows.
cuda::device_buffer<std::byte> validNullMask(
    cudf::size_type numRows,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  return cudf::create_null_mask(
      numRows,
      cudf::mask_state::ALL_VALID,
      stream,
      cudf::memory_resources{mr, mr});
}

// A column of 'numRows' values of 'type' whose data buffer is 'dataBytes'
// long. The values are not initialized: no size formula reads them.
std::unique_ptr<cudf::column> makeFixedWidthColumnOfSize(
    cudf::data_type type,
    cudf::size_type numRows,
    std::size_t dataBytes,
    cuda::device_buffer<std::byte> nullMask,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  return std::make_unique<cudf::column>(
      type,
      numRows,
      rmm::device_buffer(dataBytes, stream, mr),
      std::move(nullMask),
      0);
}

// A column of 'numRows' strings of 'rowBytes' bytes each, with offsets of the
// type 'Offset' and a chars buffer of 'charsBytes' bytes. The offsets are
// real, because the device formula reads the last one; the chars are not
// initialized.
template <typename Offset>
std::unique_ptr<cudf::column> makeStringColumnOfSize(
    cudf::size_type numRows,
    std::size_t rowBytes,
    std::size_t charsBytes,
    cuda::device_buffer<std::byte> nullMask,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  std::vector<Offset> offsets(numRows + 1);
  for (cudf::size_type i = 0; i <= numRows; ++i) {
    offsets[i] = static_cast<Offset>(i * rowBytes);
  }
  auto offsetsColumn = std::make_unique<cudf::column>(
      cudf::data_type{cudf::type_to_id<Offset>()},
      numRows + 1,
      rmm::device_buffer(
          offsets.data(), offsets.size() * sizeof(Offset), stream, mr),
      noNullMask(stream, mr),
      0);
  // The copy to the device reads 'offsets' until the stream is drained.
  stream.sync();
  return cudf::make_strings_column(
      numRows,
      std::move(offsetsColumn),
      rmm::device_buffer(charsBytes, stream, mr),
      0,
      std::move(nullMask));
}

} // namespace

// The scan measures a chunk it read from the buffers the chunk's columns own,
// without a device read (a scan thread waits for its stream on every one, and
// the device formula reads once per string column). For buffers allocated at
// the size of their content that is what the device formula counts, column
// type by column type; a larger buffer counts with what is allocated and a
// buffer below the formula's term with that term, so a reservation learned
// from a chunk never falls below the formula's.
TEST_F(TableScanTest, ownedChunkDeviceBytesCoverTheDeviceFormula) {
  using cudf_velox::connector::hive::cudfTableDeviceBytes;
  constexpr cudf::size_type kRows = 100;
  constexpr std::size_t kMaskBytes = 64;
  ASSERT_EQ(cudf::bitmask_allocation_size_bytes(kRows), kMaskBytes);
  constexpr std::size_t kOffsets32Bytes = (kRows + 1) * sizeof(int32_t);
  constexpr std::size_t kOffsets64Bytes = (kRows + 1) * sizeof(int64_t);
  auto stream = cudf_velox::cudfGlobalStreamPool().get_stream();
  const auto mr = cudf_velox::get_output_mr();
  const cudf::data_type bigint{cudf::type_id::INT64};
  const cudf::data_type integer{cudf::type_id::INT32};

  // A column, what the device formula counts for it and what its buffers
  // hold.
  struct Case {
    std::string name;
    std::unique_ptr<cudf::column> column;
    std::size_t formulaBytes;
    std::size_t ownedBytes;
  };
  std::vector<Case> cases;
  const auto addExact = [&](std::string name,
                            std::unique_ptr<cudf::column> column,
                            std::size_t bytes) {
    cases.push_back({std::move(name), std::move(column), bytes, bytes});
  };

  // Buffers of exactly the size of their content.
  addExact(
      "bigint",
      makeFixedWidthColumnOfSize(
          bigint, kRows, kRows * 8, noNullMask(stream, mr), stream, mr),
      kRows * 8);
  addExact(
      "nullable integer",
      makeFixedWidthColumnOfSize(
          integer,
          kRows,
          kRows * 4,
          validNullMask(kRows, stream, mr),
          stream,
          mr),
      kRows * 4 + kMaskBytes);
  addExact(
      "nullable decimal128",
      makeFixedWidthColumnOfSize(
          cudf::data_type{cudf::type_id::DECIMAL128, -2},
          kRows,
          kRows * 16,
          validNullMask(kRows, stream, mr),
          stream,
          mr),
      kRows * 16 + kMaskBytes);
  addExact(
      "varchar",
      makeStringColumnOfSize<int32_t>(
          kRows, 7, kRows * 7, noNullMask(stream, mr), stream, mr),
      kRows * 7 + kOffsets32Bytes);
  addExact(
      "nullable varchar",
      makeStringColumnOfSize<int32_t>(
          kRows, 7, kRows * 7, validNullMask(kRows, stream, mr), stream, mr),
      kRows * 7 + kOffsets32Bytes + kMaskBytes);
  addExact(
      "nullable varchar with 64-bit offsets",
      makeStringColumnOfSize<int64_t>(
          kRows, 7, kRows * 7, validNullMask(kRows, stream, mr), stream, mr),
      kRows * 7 + kOffsets64Bytes + kMaskBytes);
  {
    // Two and a half values per list.
    constexpr cudf::size_type kValues = 250;
    addExact(
        "nullable array(bigint)",
        cudf::make_lists_column(
            kRows,
            makeFixedWidthColumnOfSize(
                integer,
                kRows + 1,
                kOffsets32Bytes,
                noNullMask(stream, mr),
                stream,
                mr),
            makeFixedWidthColumnOfSize(
                bigint,
                kValues,
                kValues * 8,
                noNullMask(stream, mr),
                stream,
                mr),
            0,
            validNullMask(kRows, stream, mr)),
        kOffsets32Bytes + kValues * 8 + kMaskBytes);
  }
  {
    std::vector<std::unique_ptr<cudf::column>> fields;
    fields.push_back(
        makeFixedWidthColumnOfSize(
            bigint, kRows, kRows * 8, noNullMask(stream, mr), stream, mr));
    fields.push_back(
        makeStringColumnOfSize<int32_t>(
            kRows, 3, kRows * 3, noNullMask(stream, mr), stream, mr));
    addExact(
        "nullable row(bigint, varchar)",
        std::make_unique<cudf::column>(
            cudf::data_type{cudf::type_id::STRUCT},
            kRows,
            rmm::device_buffer{},
            validNullMask(kRows, stream, mr),
            0,
            std::move(fields)),
        kMaskBytes + kRows * 8 + kRows * 3 + kOffsets32Bytes);
  }

  // Buffers above the size of their content: what is allocated counts.
  cases.push_back(
      {"bigint with spare data and mask bytes",
       makeFixedWidthColumnOfSize(
           bigint,
           kRows,
           kRows * 8 + 24,
           validNullMask(10 * kRows, stream, mr),
           stream,
           mr),
       kRows * 8 + kMaskBytes,
       kRows * 8 + 24 + cudf::bitmask_allocation_size_bytes(10 * kRows)});
  cases.push_back(
      {"varchar with spare chars bytes",
       makeStringColumnOfSize<int32_t>(
           kRows, 7, kRows * 7 + 50, noNullMask(stream, mr), stream, mr),
       kRows * 7 + kOffsets32Bytes,
       kRows * 7 + 50 + kOffsets32Bytes});

  // Buffers below what the formula counts for them (not columns a kernel
  // could read): the formula's term counts.
  addExact(
      "bigint with half a data buffer",
      makeFixedWidthColumnOfSize(
          bigint, kRows, kRows * 4, noNullMask(stream, mr), stream, mr),
      kRows * 8);
  addExact(
      "integer with a mask that is not padded",
      makeFixedWidthColumnOfSize(
          integer,
          kRows,
          kRows * 4,
          cuda::device_buffer<std::byte>(stream, mr, 16, cuda::no_init),
          stream,
          mr),
      kRows * 4 + kMaskBytes);

  for (auto& [name, column, formulaBytes, ownedBytes] : cases) {
    SCOPED_TRACE(name);
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(std::move(column));
    const cudf::table table(std::move(columns));
    EXPECT_EQ(cudfTableDeviceBytes(table.view(), stream), formulaBytes);
    EXPECT_EQ(cudfTableDeviceBytes(table), ownedBytes);
    EXPECT_GE(ownedBytes, formulaBytes);
  }

  {
    SCOPED_TRACE("no rows");
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(cudf::make_empty_column(cudf::type_id::INT64));
    columns.push_back(cudf::make_empty_column(cudf::type_id::STRING));
    const cudf::table table(std::move(columns));
    EXPECT_EQ(cudfTableDeviceBytes(table.view(), stream), 0);
    EXPECT_EQ(cudfTableDeviceBytes(table), 0);
  }

  {
    // The columns cuDF itself makes: the Arrow import of a batch may leave
    // spare bytes, a copy sizes every buffer by its content.
    SCOPED_TRACE("imported and copied");
    std::vector<std::optional<std::string>> sparse(kRows);
    for (int32_t i = 0; i < kRows; i += 3) {
      sparse[i] = std::string(1 + i % 5, 'x');
    }
    const auto rows = makeRowVector(
        {"c0", "c1", "c2", "c3"},
        {makeFlatVector<int64_t>(kRows, [](auto row) { return row; }),
         makeNullableFlatVector<std::string>(sparse),
         makeArrayVector<int64_t>(
             kRows,
             [](vector_size_t row) { return row % 4; },
             [](vector_size_t index) { return int64_t{index}; }),
         makeRowVector(
             {makeFlatVector<int32_t>(kRows, [](auto row) { return row; }),
              makeFlatVector<std::string>(kRows, [](auto row) {
                return std::string(row % 6, 'y');
              })})});
    const auto imported =
        cudf_velox::with_arrow::toCudfTable(rows, pool(), stream, mr);
    const cudf::table copy(imported->view(), stream, mr);
    stream.sync();
    EXPECT_GE(
        cudfTableDeviceBytes(*imported),
        cudfTableDeviceBytes(imported->view(), stream));
    EXPECT_EQ(
        cudfTableDeviceBytes(copy), cudfTableDeviceBytes(copy.view(), stream));
  }
}

// The reservations follow the owned bytes: a chunk observed as the table that
// owns it teaches, per row and column, what the same chunk teaches as a view
// when its buffers have the size of their content and more when they are
// larger, and a chunk without rows marks its columns as seen.
TEST_F(TableScanTest, learnedChunkBytesFromOwnedChunk) {
  using cudf_velox::connector::hive::LearnedChunkBytes;
  auto& learned = LearnedChunkBytes::instance();
  learned.clearForTesting();
  constexpr cudf::size_type kRows = 1'000;
  auto stream = cudf_velox::cudfGlobalStreamPool().get_stream();
  const auto mr = cudf_velox::get_output_mr();
  const cudf::data_type bigint{cudf::type_id::INT64};
  const std::vector<std::string> names{"c0", "c1", "c2"};

  // A nullable BIGINT, a VARCHAR and a nullable VARCHAR with 'spareBytes'
  // more than their content in the data buffer of each.
  const auto makeChunk = [&](std::size_t spareBytes) {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(
        makeFixedWidthColumnOfSize(
            bigint,
            kRows,
            kRows * 8 + spareBytes,
            validNullMask(kRows, stream, mr),
            stream,
            mr));
    columns.push_back(
        makeStringColumnOfSize<int32_t>(
            kRows,
            11,
            kRows * 11 + spareBytes,
            noNullMask(stream, mr),
            stream,
            mr));
    columns.push_back(
        makeStringColumnOfSize<int32_t>(
            kRows,
            5,
            kRows * 5 + spareBytes,
            validNullMask(kRows, stream, mr),
            stream,
            mr));
    return cudf::table(std::move(columns));
  };

  {
    SCOPED_TRACE("buffers of the size of their content");
    const auto chunk = makeChunk(0);
    const auto viewBytes = learned.observe("view", names, chunk.view(), stream);
    EXPECT_EQ(learned.observe("owned", names, chunk), viewBytes);
    for (const auto& name : names) {
      SCOPED_TRACE(name);
      const auto owned = learned.estimate("owned", {name}, kRows);
      ASSERT_TRUE(owned.has_value());
      EXPECT_GT(*owned, 0);
      EXPECT_EQ(owned, learned.estimate("view", {name}, kRows));
      EXPECT_EQ(learned.observations("owned", name), 1);
    }
  }

  {
    // Three bytes more per row and column.
    SCOPED_TRACE("larger buffers");
    const auto chunk = makeChunk(3 * kRows);
    const auto viewBytes =
        learned.observe("spareView", names, chunk.view(), stream);
    EXPECT_EQ(
        learned.observe("spareOwned", names, chunk),
        viewBytes + names.size() * 3 * kRows);
    for (const auto& name : names) {
      SCOPED_TRACE(name);
      const auto view = learned.estimate("spareView", {name}, kRows);
      ASSERT_TRUE(view.has_value());
      EXPECT_EQ(
          learned.estimate("spareOwned", {name}, kRows),
          std::optional<std::size_t>(*view + 3 * kRows));
    }
  }

  {
    SCOPED_TRACE("no rows");
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(cudf::make_empty_column(cudf::type_id::INT64));
    columns.push_back(cudf::make_empty_column(cudf::type_id::STRING));
    const cudf::table chunk(std::move(columns));
    EXPECT_EQ(learned.observe("empty", {"c0", "c1"}, chunk), 0);
    EXPECT_EQ(learned.observations("empty", "c0"), 1);
    EXPECT_EQ(learned.observations("empty", "c1"), 1);
    EXPECT_EQ(
        learned.estimate("empty", {"c0", "c1"}, kRows),
        std::optional<std::size_t>(0));
  }
  learned.clearForTesting();
}

// A scan counts the chunk its reader returns as the device formula counts the
// same file read by cuDF: the Parquet reader allocates the data, offsets,
// chars and mask buffers of its columns at the size of their content, so the
// size taken from the buffers leaves the reservations where they were.
TEST_F(TableScanTest, scanChunkBytesEqualTheDeviceFormula) {
  using cudf_velox::connector::hive::cudfTableDeviceBytes;
  using cudf_velox::connector::hive::LearnedChunkBytes;
  constexpr int32_t kRows = 10'000;
  std::vector<std::optional<int64_t>> sparseNumbers(kRows);
  std::vector<std::optional<std::string>> sparseStrings(kRows);
  for (int32_t i = 0; i < kRows; ++i) {
    if (i % 3 != 0) {
      sparseNumbers[i] = i;
    }
    if (i % 5 != 0) {
      sparseStrings[i] = std::string(1 + i % 9, 'x');
    }
  }
  const auto data = makeRowVector(
      {"c0", "c1", "c2", "c3"},
      {makeFlatVector<int64_t>(kRows, [](auto row) { return row; }),
       makeNullableFlatVector<int64_t>(sparseNumbers),
       makeFlatVector<std::string>(kRows, [](auto row) {
         return std::string(1 + row % 13, 'y');
       }),
       makeNullableFlatVector<std::string>(sparseStrings)});
  createDuckDbTable({data});
  const auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), data);

  const auto rowType = asRowType(data->type());
  const auto plan =
      PlanBuilder(pool_.get())
          .startTableScan()
          .connectorId(kCudfHiveConnectorId)
          .outputType(rowType)
          .dataColumns(rowType)
          .assignments(
              facebook::velox::exec::test::HiveConnectorTestBase::
                  allRegularColumns(rowType))
          .endTableScan()
          .planNode();
  LearnedChunkBytes::instance().clearForTesting();
  // One driver: the stat is summed over the drivers.
  const auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                        .splits(makeCudfHiveConnectorSplits({filePath}))
                        .maxDrivers(1)
                        .assertResults("SELECT * FROM tmp");
  LearnedChunkBytes::instance().clearForTesting();

  auto stream = cudf_velox::cudfGlobalStreamPool().get_stream();
  const auto options = cudf::io::parquet_reader_options::builder(
                           cudf::io::source_info(filePath->getPath()))
                           .build();
  const auto read =
      cudf::io::read_parquet(options, stream, cudf_velox::get_output_mr());
  stream.sync();
  ASSERT_EQ(read.tbl->num_rows(), kRows);
  const auto formulaBytes = cudfTableDeviceBytes(read.tbl->view(), stream);
  EXPECT_GT(formulaBytes, 0);
  EXPECT_EQ(cudfTableDeviceBytes(*read.tbl), formulaBytes);
  EXPECT_EQ(
      getTableScanRuntimeStat(task, "cudfScanChunkBytesMax"),
      static_cast<int64_t>(formulaBytes));
}

TEST_F(TableScanTest, firstChunkOfUnseenColumnsReadsAlone) {
  using cudf_velox::connector::hive::LearnedChunkBytes;
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto savedSlots = config.scanMaxConcurrentChunks;
  const auto savedBudget = config.scanMemoryBudgetFraction;
  const auto savedSmallReadBytes = config.scanSmallReadBytes;
  config.scanMaxConcurrentChunks = 16;
  config.scanMemoryBudgetFraction = 0.3;
  // Patch 141: these files are small reads by default, which never read
  // alone; the rule under test is the one for the others.
  config.scanSmallReadBytes = 0;
  SCOPE_EXIT {
    config.scanMaxConcurrentChunks = savedSlots;
    config.scanMemoryBudgetFraction = savedBudget;
    config.scanSmallReadBytes = savedSmallReadBytes;
  };

  constexpr int kFiles = 4;
  std::vector<std::shared_ptr<TempFilePath>> filePaths;
  std::vector<RowVectorPtr> allVectors;
  for (int i = 0; i < kFiles; ++i) {
    auto vectors = makeVectors(2, 1'000);
    filePaths.push_back(TempFilePath::create());
    writeToFile(filePaths.back()->getPath(), vectors);
    allVectors.insert(allVectors.end(), vectors.begin(), vectors.end());
  }
  createDuckDbTable(allVectors);

  // Nothing learned: the first chunk of the table is read alone.
  LearnedChunkBytes::instance().clearForTesting();
  auto task = AssertQueryBuilder(tableScanNode(), duckDbQueryRunner_)
                  .splits(makeCudfHiveConnectorSplits(filePaths))
                  .maxDrivers(4)
                  .assertResults("SELECT * FROM tmp");
  EXPECT_GE(getTableScanRuntimeStat(task, "cudfScanExclusiveChunkReads"), 1);
  EXPECT_GT(getTableScanRuntimeStat(task, "cudfScanChunkBytesMax"), 0);

  // Every read column has been seen: the reads go by what the chunks took.
  task = AssertQueryBuilder(tableScanNode(), duckDbQueryRunner_)
             .splits(makeCudfHiveConnectorSplits(filePaths))
             .maxDrivers(4)
             .assertResults("SELECT * FROM tmp");
  EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanExclusiveChunkReads"), 0);
  LearnedChunkBytes::instance().clearForTesting();
}

TEST_F(TableScanTest, wideSplitsAreReadInChunks) {
  // Patch 87c: with the threshold at one byte every split counts as wide and
  // is read in small chunks with bounded passes; the results are the same and
  // the stat counts the splits.
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto savedThreshold = config.scanAdaptiveChunkThresholdBytes;
  const auto savedChunk = config.scanAdaptiveChunkBytes;
  const auto savedPass = config.scanAdaptivePassBytes;
  config.scanAdaptiveChunkThresholdBytes = 1;
  config.scanAdaptiveChunkBytes = 64 << 10;
  config.scanAdaptivePassBytes = 256 << 10;
  SCOPE_EXIT {
    config.scanAdaptiveChunkThresholdBytes = savedThreshold;
    config.scanAdaptiveChunkBytes = savedChunk;
    config.scanAdaptivePassBytes = savedPass;
  };
  constexpr int kFiles = 3;
  std::vector<std::shared_ptr<TempFilePath>> filePaths;
  std::vector<RowVectorPtr> allVectors;
  for (int i = 0; i < kFiles; ++i) {
    auto vectors = makeVectors(4, 5'000);
    filePaths.push_back(TempFilePath::create());
    writeToFile(filePaths.back()->getPath(), vectors);
    allVectors.insert(allVectors.end(), vectors.begin(), vectors.end());
  }
  createDuckDbTable(allVectors);
  auto task = AssertQueryBuilder(tableScanNode(), duckDbQueryRunner_)
                  .splits(makeCudfHiveConnectorSplits(filePaths))
                  .maxDrivers(2)
                  .assertResults("SELECT * FROM tmp");
  EXPECT_EQ(
      getTableScanRuntimeStat(task, "cudfScanAdaptiveChunkedSplits"), kFiles);

  // Above the threshold nothing changes.
  config.scanAdaptiveChunkThresholdBytes = 1LL << 40;
  task = AssertQueryBuilder(tableScanNode(), duckDbQueryRunner_)
             .splits(makeCudfHiveConnectorSplits(filePaths))
             .maxDrivers(2)
             .assertResults("SELECT * FROM tmp");
  EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanAdaptiveChunkedSplits"), 0);
}

TEST_F(TableScanTest, learnedPeakPerColumnSet) {
  // Patch 87: the peak a measured read took is kept per exact column set and
  // per row; a set not measured has no estimate.
  using cudf_velox::connector::hive::LearnedChunkBytes;
  auto& learned = LearnedChunkBytes::instance();
  learned.clearForTesting();
  // A small chunk (under 2^20 rows) only sets the absolute floor (87b): the
  // reader's working memory does not shrink with a pruned split.
  learned.observePeak("t", {"c1", "c0"}, 1'000, 3'000'001, 1'000'000);
  EXPECT_EQ(learned.peakObservations("t", {"c0", "c1"}), 1);
  EXPECT_EQ(learned.peakObservations("t", {"c0"}), 0);
  ASSERT_TRUE(learned.peakEstimate("t", {"c0", "c1"}, 2'000).has_value());
  EXPECT_EQ(*learned.peakEstimate("t", {"c0", "c1"}, 2'000), 3'000'001);
  EXPECT_EQ(*learned.peakEstimate("t", {"c0", "c1"}, 8'000'000), 3'000'001);
  EXPECT_FALSE(learned.peakEstimate("t", {"c0"}, 2'000).has_value());
  EXPECT_FALSE(learned.peakEstimate("u", {"c0", "c1"}, 2'000).has_value());
  // A large chunk also sets the bytes per row: 4'000'000'001 bytes over
  // 2'000'000 rows round up to 2'001 per row.
  learned.observePeak("t", {"c0", "c1"}, 2'000'000, 4'000'000'001, 500'000'000);
  EXPECT_EQ(learned.peakObservations("t", {"c0", "c1"}), 2);
  EXPECT_EQ(
      *learned.peakEstimate("t", {"c0", "c1"}, 3'000'000),
      std::size_t{2'001} * 3'000'000);
  EXPECT_EQ(*learned.peakEstimate("t", {"c0", "c1"}, 1'000), 4'000'000'001);
  // A smaller peak does not lower what is kept; a zero peak still counts.
  learned.observePeak("t", {"c0", "c1"}, 2'000'000, 0, 0);
  EXPECT_EQ(learned.peakObservations("t", {"c0", "c1"}), 3);
  EXPECT_EQ(
      *learned.peakEstimate("t", {"c0", "c1"}, 3'000'000),
      std::size_t{2'001} * 3'000'000);
  // Patch 99-scan: a peak below the chunk's own output is a masked
  // measurement (frees by other threads in the window). The first one of a
  // set is not recorded: the set stays unmeasured, so that its next read is
  // exclusive and measured once more. A peak of at least the output is
  // recorded as before.
  using Outcome = LearnedChunkBytes::PeakOutcome;
  EXPECT_EQ(
      learned.observePeak("v", {"c0"}, 2'000'000, 999, 1'000),
      Outcome::kMasked);
  EXPECT_EQ(learned.peakObservations("v", {"c0"}), 0);
  EXPECT_FALSE(learned.peakEstimate("v", {"c0"}, 1'000).has_value());
  EXPECT_EQ(
      learned.observePeak("v", {"c0"}, 2'000'000, 1'000, 1'000),
      Outcome::kRecorded);
  EXPECT_EQ(learned.peakObservations("v", {"c0"}), 1);
  EXPECT_EQ(*learned.peakEstimate("v", {"c0"}, 1'000), 1'000);
  // The second masked measurement of a set records the chunk's output as the
  // set's peak (a lower bound of what the read allocated), so that a set
  // whose window is always disturbed by frees does not keep reading alone:
  // 6'000'000'000 bytes of output over 3'000'000 rows are 2'000 per row.
  EXPECT_EQ(
      learned.observePeak("w", {"c0"}, 3'000'000, 10, 6'000'000'000),
      Outcome::kMasked);
  EXPECT_EQ(learned.peakObservations("w", {"c0"}), 0);
  EXPECT_FALSE(learned.peakEstimate("w", {"c0"}, 1'000).has_value());
  EXPECT_EQ(
      learned.observePeak("w", {"c0"}, 3'000'000, 10, 6'000'000'000),
      Outcome::kRecorded);
  EXPECT_EQ(learned.peakObservations("w", {"c0"}), 1);
  EXPECT_EQ(
      *learned.peakEstimate("w", {"c0"}, 1'000), std::size_t{6'000'000'000});
  EXPECT_EQ(
      *learned.peakEstimate("w", {"c0"}, 4'000'000),
      std::size_t{2'000} * 4'000'000);
  // Nothing to record without a column set.
  EXPECT_EQ(
      learned.observePeak("w", {}, 1'000, 1'000, 1'000), Outcome::kIgnored);
  // Patch 141: a read that kept no row is a measurement too, from the second
  // one of an unmeasured set (there is no output to tell a masked peak by),
  // and its columns count as seen, so that a selective lookup does not read
  // every split alone.
  EXPECT_EQ(learned.observePeak("x", {"c0"}, 0, 900, 0), Outcome::kMasked);
  EXPECT_EQ(learned.peakObservations("x", {"c0"}), 0);
  EXPECT_FALSE(learned.peakEstimate("x", {"c0"}, 5'000).has_value());
  EXPECT_EQ(
      learned.observePeak("x", {"c0"}, 0, 1'000, 0), Outcome::kRecorded);
  EXPECT_EQ(learned.peakObservations("x", {"c0"}), 1);
  EXPECT_EQ(*learned.peakEstimate("x", {"c0"}, 5'000), 1'000);
  EXPECT_FALSE(learned.estimate("x", {"c0"}, 5'000).has_value());
  learned.observeEmpty("x", {"c0"});
  ASSERT_TRUE(learned.estimate("x", {"c0"}, 5'000).has_value());
  EXPECT_EQ(*learned.estimate("x", {"c0"}, 5'000), 0);
  EXPECT_EQ(learned.observations("x", "c0"), 1);
  // A masked peak does not lower what a set has already recorded either.
  EXPECT_EQ(
      learned.observePeak("t", {"c0", "c1"}, 2'000'000, 1'000, 500'000'000),
      Outcome::kMasked);
  EXPECT_EQ(learned.peakObservations("t", {"c0", "c1"}), 3);
  EXPECT_EQ(
      *learned.peakEstimate("t", {"c0", "c1"}, 3'000'000),
      std::size_t{2'001} * 3'000'000);
  learned.clearForTesting();
  EXPECT_EQ(learned.peakObservations("t", {"c0", "c1"}), 0);
}

TEST_F(TableScanTest, firstReadOfAColumnSetMeasuresItsPeak) {
  // Patch 87: the exclusive first read of a column set measures the device
  // bytes it allocated while it ran; the set's later reads are not exclusive.
  using cudf_velox::connector::hive::LearnedChunkBytes;
  if (cudf_velox::cudfAllocatedBytes() < 0) {
    GTEST_SKIP() << "cudf.memory_statistics_enabled=false: no measurement";
  }
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto savedSlots = config.scanMaxConcurrentChunks;
  const auto savedBudget = config.scanMemoryBudgetFraction;
  const auto savedSmallReadBytes = config.scanSmallReadBytes;
  config.scanMaxConcurrentChunks = 16;
  config.scanMemoryBudgetFraction = 0.3;
  // Patch 141: these files are small reads by default, which never read
  // alone; the rule under test is the one for the others.
  config.scanSmallReadBytes = 0;
  SCOPE_EXIT {
    config.scanMaxConcurrentChunks = savedSlots;
    config.scanMemoryBudgetFraction = savedBudget;
    config.scanSmallReadBytes = savedSmallReadBytes;
  };

  constexpr int kFiles = 3;
  std::vector<std::shared_ptr<TempFilePath>> filePaths;
  std::vector<RowVectorPtr> allVectors;
  for (int i = 0; i < kFiles; ++i) {
    auto vectors = makeVectors(2, 1'000);
    filePaths.push_back(TempFilePath::create());
    writeToFile(filePaths.back()->getPath(), vectors);
    allVectors.insert(allVectors.end(), vectors.begin(), vectors.end());
  }
  createDuckDbTable(allVectors);

  LearnedChunkBytes::instance().clearForTesting();
  auto task = AssertQueryBuilder(tableScanNode(), duckDbQueryRunner_)
                  .splits(makeCudfHiveConnectorSplits(filePaths))
                  .maxDrivers(4)
                  .assertResults("SELECT * FROM tmp");
  EXPECT_GE(getTableScanRuntimeStat(task, "cudfScanExclusiveChunkReads"), 1);
  EXPECT_GE(getTableScanRuntimeStat(task, "cudfScanPeakMeasuredReads"), 1);

  // The set is measured: no read of it is exclusive or measured again.
  task = AssertQueryBuilder(tableScanNode(), duckDbQueryRunner_)
             .splits(makeCudfHiveConnectorSplits(filePaths))
             .maxDrivers(4)
             .assertResults("SELECT * FROM tmp");
  EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanExclusiveChunkReads"), 0);
  EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanPeakMeasuredReads"), 0);
  LearnedChunkBytes::instance().clearForTesting();
}

// Patch 99-scan: a split read in chunks reserves the learned and measured
// bytes of one chunk's rows, not of the whole split's (a 512 MiB chunk of an
// 8.6M-row split otherwise reserved 2 x 5.4 GB; two such reads filled the
// budget and every other scan of the worker waited).
TEST_F(TableScanTest, chunkedSplitReservesOneChunk) {
  using cudf_velox::connector::hive::LearnedChunkBytes;
  // The rows of one chunk: min(rows, limit / ceil(bytes / rows)), at least
  // one; the split's rows without a limit or without learned bytes.
  constexpr std::size_t kLimit = std::size_t{512} << 20;
  EXPECT_EQ(
      LearnedChunkBytes::chunkRows(
          8'600'000, std::size_t{8'600'000} * 600, kLimit),
      kLimit / 600);
  EXPECT_EQ(LearnedChunkBytes::chunkRows(1'000, 1'000 * 600, kLimit), 1'000);
  EXPECT_EQ(LearnedChunkBytes::chunkRows(1'000, 0, kLimit), 1'000);
  EXPECT_EQ(LearnedChunkBytes::chunkRows(1'000, 1'000 * 600, 0), 1'000);
  EXPECT_EQ(LearnedChunkBytes::chunkRows(0, 0, kLimit), 0);
  EXPECT_EQ(LearnedChunkBytes::chunkRows(10, 10 * 1'000, 100), 1);
  // Bytes per row are rounded up: 1'001 bytes over 1'000 rows are 2 per row.
  EXPECT_EQ(LearnedChunkBytes::chunkRows(1'000, 1'001, 1'000), 500);

  // Through the scan: every split is read in 64 KiB chunks (threshold one
  // byte); once the bytes per row of the read columns are learned, each chunk
  // read reserves for the rows of one chunk.
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto savedThreshold = config.scanAdaptiveChunkThresholdBytes;
  const auto savedChunk = config.scanAdaptiveChunkBytes;
  const auto savedPass = config.scanAdaptivePassBytes;
  const auto savedSlots = config.scanMaxConcurrentChunks;
  const auto savedBudget = config.scanMemoryBudgetFraction;
  config.scanAdaptiveChunkThresholdBytes = 1;
  config.scanAdaptiveChunkBytes = 64 << 10;
  config.scanAdaptivePassBytes = 256 << 10;
  config.scanMaxConcurrentChunks = 16;
  config.scanMemoryBudgetFraction = 0.3;
  SCOPE_EXIT {
    config.scanAdaptiveChunkThresholdBytes = savedThreshold;
    config.scanAdaptiveChunkBytes = savedChunk;
    config.scanAdaptivePassBytes = savedPass;
    config.scanMaxConcurrentChunks = savedSlots;
    config.scanMemoryBudgetFraction = savedBudget;
  };
  constexpr int kFiles = 3;
  std::vector<std::shared_ptr<TempFilePath>> filePaths;
  std::vector<RowVectorPtr> allVectors;
  for (int i = 0; i < kFiles; ++i) {
    auto vectors = makeVectors(4, 5'000);
    filePaths.push_back(TempFilePath::create());
    writeToFile(filePaths.back()->getPath(), vectors);
    allVectors.insert(allVectors.end(), vectors.begin(), vectors.end());
  }
  createDuckDbTable(allVectors);
  LearnedChunkBytes::instance().clearForTesting();
  // The first run learns the bytes per row of the read columns.
  auto task = AssertQueryBuilder(tableScanNode(), duckDbQueryRunner_)
                  .splits(makeCudfHiveConnectorSplits(filePaths))
                  .maxDrivers(2)
                  .assertResults("SELECT * FROM tmp");
  EXPECT_EQ(
      getTableScanRuntimeStat(task, "cudfScanAdaptiveChunkedSplits"), kFiles);
  // Known columns: a 20'000-row split of the test's row type is far more than
  // 64 KiB, so every chunk read of it reserves for one chunk's rows.
  task = AssertQueryBuilder(tableScanNode(), duckDbQueryRunner_)
             .splits(makeCudfHiveConnectorSplits(filePaths))
             .maxDrivers(2)
             .assertResults("SELECT * FROM tmp");
  EXPECT_EQ(
      getTableScanRuntimeStat(task, "cudfScanAdaptiveChunkedSplits"), kFiles);
  EXPECT_GE(
      getTableScanRuntimeStat(task, "cudfScanChunkScaledReservations"),
      kFiles);
  LearnedChunkBytes::instance().clearForTesting();
}

// Patch 99-scan: the chunk reads' budget is bounded by the free device memory
// of the latest snapshot; unknown free memory (0) leaves the notional budget,
// no notional budget stays none, and a bounded budget is never 0.
TEST_F(TableScanTest, chunkBudgetFollowsFreeDeviceMemory) {
  using cudf_velox::connector::hive::scanChunkBudgetBytes;
  constexpr std::size_t kGiB = std::size_t{1} << 30;
  EXPECT_EQ(scanChunkBudgetBytes(30 * kGiB, 10 * kGiB), 10 * kGiB);
  EXPECT_EQ(scanChunkBudgetBytes(30 * kGiB, 50 * kGiB), 30 * kGiB);
  EXPECT_EQ(scanChunkBudgetBytes(30 * kGiB, 0), 30 * kGiB);
  EXPECT_EQ(scanChunkBudgetBytes(0, 10 * kGiB), std::size_t{0});
  EXPECT_EQ(scanChunkBudgetBytes(30 * kGiB, 1), std::size_t{1});
}

// Patch 99-scan: the page granularity of the read columns, from the footer's
// encoding stats and size statistics, as the once-per-table decision log
// reports it: whether the chunk read limit can split a row group at all.
TEST_F(TableScanTest, pageGranularityFromTheFooter) {
  namespace pq = cudf::io::parquet;
  using cudf_velox::connector::hive::describePageGranularity;
  pq::FileMetaData footer;
  for (int rg = 0; rg < 3; ++rg) {
    pq::RowGroup rowGroup;
    rowGroup.num_rows = rg == 2 ? 1'000'000 : 2'870'000;
    // C0: a dictionary-encoded string column in 144 data pages per row group
    // with size statistics; c1: an integer column without encoding stats.
    pq::ColumnChunk c0;
    c0.meta_data.path_in_schema = {"C0"};
    c0.meta_data.num_values = rowGroup.num_rows;
    c0.meta_data.encoding_stats = std::vector<pq::PageEncodingStats>{
        {pq::PageType::DICTIONARY_PAGE, pq::Encoding::PLAIN, 1},
        {pq::PageType::DATA_PAGE, pq::Encoding::RLE_DICTIONARY, 144}};
    pq::SizeStatistics sizeStatistics;
    sizeStatistics.unencoded_byte_array_data_bytes =
        int64_t{500} * rowGroup.num_rows;
    c0.meta_data.size_statistics = sizeStatistics;
    pq::ColumnChunk c1;
    c1.meta_data.path_in_schema = {"c1"};
    c1.meta_data.num_values = rowGroup.num_rows;
    rowGroup.columns.push_back(std::move(c0));
    rowGroup.columns.push_back(std::move(c1));
    footer.row_groups.push_back(std::move(rowGroup));
  }
  // Row groups 0 and 1 are the split's (the third is another split's): the
  // largest row group read has 2.87M rows in 144 pages of 19'931 values
  // (rounded up); the size statistics add up over the two row groups.
  const auto description = describePageGranularity(
      footer, {0, 1}, {"c0", "c1", "c9"}, /*caseInsensitiveColumnNames=*/true);
  EXPECT_NE(
      description.find(
          "c0: up to 19931 values per data page, 144 data pages per row group "
          "of up to 2870000 rows, dictionary-encoded, 2870000000 unencoded "
          "string bytes in the size statistics"),
      std::string::npos)
      << description;
  EXPECT_NE(
      description.find(
          "c1: no encoding stats in the footer, row groups of up to 2870000 "
          "rows, no size statistics"),
      std::string::npos)
      << description;
  EXPECT_NE(description.find("c9: not in the footer"), std::string::npos)
      << description;
  // Case-sensitive, the file's "C0" is not the read column "c0"; a third row
  // group alone has its own rows; no read columns at all.
  EXPECT_NE(
      describePageGranularity(footer, {0}, {"c0"}, false)
          .find("c0: not in the footer"),
      std::string::npos);
  EXPECT_NE(
      describePageGranularity(footer, {2}, {"c1"}, false)
          .find("row groups of up to 1000000 rows"),
      std::string::npos);
  EXPECT_EQ(describePageGranularity(footer, {0}, {}, false), "no read columns");
}

// Patch 99-scan: at the DEFAULT thresholds a split of at least
// cudf.scan_string_chunk_min_rows rows with a string column is read in chunks
// on its first read, and the chunks stay under the chunk limit. The column is
// a dictionary-encoded 500-byte string, 625 MB decoded per file and far above
// what its footer says, as the telemetry table's set_description is (~578
// B/row); the footer and type-floor estimate of a 1.25M-row split would not
// have chunked it, and the first read would have decoded the whole column.
TEST_F(TableScanTest, longDictionaryStringSplitsAreReadInChunksByDefault) {
  using cudf_velox::connector::hive::LearnedChunkBytes;
  const auto& config = cudf_velox::CudfConfig::getInstance();
  ASSERT_EQ(config.scanAdaptiveChunkThresholdBytes, 1LL << 30);
  ASSERT_EQ(config.scanAdaptiveChunkBytes, 512LL << 20);
  ASSERT_EQ(config.scanStringChunkMinRows, 1LL << 20);
  constexpr int32_t kRows = 1'250'000;
  constexpr int32_t kChars = 500;
  constexpr int kFiles = 2;
  // Eight distinct values, a 4 KB dictionary: the cuDF writer's default
  // dictionary policy encodes the column as RLE_DICTIONARY indices in pages
  // of 20'000 rows, so the chunk limit can split the column.
  std::vector<std::string> values;
  for (int i = 0; i < 8; ++i) {
    values.emplace_back(kChars, static_cast<char>('a' + i));
  }
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>(kRows, [](auto row) { return row; }),
       makeFlatVector<std::string>(
           kRows, [&](auto row) { return values[row % values.size()]; })});
  std::vector<std::shared_ptr<TempFilePath>> filePaths;
  for (int i = 0; i < kFiles; ++i) {
    filePaths.push_back(TempFilePath::create());
    writeToFile(filePaths.back()->getPath(), data);
  }
  // Nothing learned about the columns (another test may have read a 'c1'):
  // the decision below is a first read's.
  LearnedChunkBytes::instance().clearForTesting();
  // Verified through an aggregation: 2 x 1.25M rows of 500 bytes are too
  // many for a row-by-row comparison.
  const auto rowType = asRowType(data->type());
  auto plan =
      PlanBuilder(pool_.get())
          .startTableScan()
          .connectorId(kCudfHiveConnectorId)
          .outputType(rowType)
          .dataColumns(rowType)
          .assignments(
              facebook::velox::exec::test::HiveConnectorTestBase::
                  allRegularColumns(rowType))
          .endTableScan()
          .project({"length(c1) AS len"})
          .singleAggregation({}, {"count(1)", "sum(len)"})
          .planNode();
  // One driver: a global aggregation runs once per driver and the TableScan
  // stats below are summed over the drivers; with one of each the result is
  // one row and cudfScanChunkBytesMax is the largest chunk of either split.
  std::shared_ptr<Task> task;
  auto result = AssertQueryBuilder(plan)
                    .splits(makeCudfHiveConnectorSplits(filePaths))
                    .maxDrivers(1)
                    .copyResults(pool_.get(), task);
  assertEqualResults(
      {makeRowVector(
          {makeFlatVector<int64_t>({int64_t{kRows} * kFiles}),
           makeFlatVector<int64_t>({int64_t{kRows} * kFiles * kChars})})},
      {result});
  EXPECT_EQ(
      getTableScanRuntimeStat(task, "cudfScanAdaptiveChunkedSplits"), kFiles);
  const auto maxChunkBytes =
      getTableScanRuntimeStat(task, "cudfScanChunkBytesMax");
  EXPECT_GT(maxChunkBytes, 0);
  EXPECT_LT(maxChunkBytes, 2 * config.scanAdaptiveChunkBytes);
  // Below the whole column: each split came out in more than one chunk.
  EXPECT_LT(maxChunkBytes, int64_t{kRows} * kChars);
  LearnedChunkBytes::instance().clearForTesting();
}

// Patch 99-scan: a remaining filter whose mask keeps every row of a chunk
// passes the chunk through instead of gathering a full copy next to it (the
// second ~5 GB allocation of a chunk of the telemetry table's long strings);
// a selective mask, or one with a NULL, copies the rows it keeps as before.
TEST_F(TableScanTest, remainingFilterKeepingEveryRowPassesChunksThrough) {
  constexpr int32_t kRows = 40'000;
  constexpr int32_t kChars = 200;
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>(kRows, [](auto row) { return row; }),
       makeFlatVector<std::string>(kRows, [](auto row) {
         return (row % 10 == 3 ? std::string("abc") : std::string("zzz")) +
             std::string(kChars, 'p') + std::to_string(row);
       })});
  createDuckDbTable({data});
  // substr() is evaluated by the GPU expression evaluator, not by the Parquet
  // AST pushdown, so the filters stay remaining filters.
  auto filePath = TempFilePath::create();
  auto keepAll =
      makeRemainingFilterPlan(data, "substr(c1, 1, 1) <> 'q'", filePath);
  const std::string keepAllSql =
      "SELECT * FROM tmp WHERE substr(c1, 1, 1) <> 'q'";
  auto task = AssertQueryBuilder(keepAll, duckDbQueryRunner_)
                  .splits(makeCudfHiveConnectorSplits({filePath}))
                  .assertResults(keepAllSql);
  EXPECT_GE(
      getTableScanRuntimeStat(task, "cudfScanRemainingFilterKeepAllChunks"),
      1);

  // A selective filter, and one that keeps nothing, copy as before.
  for (const auto& [filter, expected] :
       std::vector<std::pair<std::string, std::string>>{
           {"substr(c1, 1, 3) = 'abc'",
            "SELECT * FROM tmp WHERE substr(c1, 1, 3) = 'abc'"},
           {"substr(c1, 1, 3) = 'nop'", "SELECT * FROM tmp WHERE false"}}) {
    SCOPED_TRACE(filter);
    auto filePath2 = TempFilePath::create();
    auto plan2 = makeRemainingFilterPlan(data, filter, filePath2);
    auto task2 = AssertQueryBuilder(plan2, duckDbQueryRunner_)
                     .splits(makeCudfHiveConnectorSplits({filePath2}))
                     .assertResults(expected);
    EXPECT_EQ(
        getTableScanRuntimeStat(
            task2, "cudfScanRemainingFilterKeepAllChunks"),
        0);
  }

  // A NULL mask value is a dropped row, not a kept one: with c1 NULL on one
  // row the same filter is NULL there, the chunk is not keep-all and is
  // copied; the row is dropped as DuckDB drops it.
  std::vector<std::optional<std::string>> withNull(kRows);
  for (int32_t row = 0; row < kRows; ++row) {
    if (row != 7) {
      withNull[row] = std::string(kChars, 'p') + std::to_string(row);
    }
  }
  auto dataWithNull = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>(kRows, [](auto row) { return row; }),
       makeNullableFlatVector<std::string>(withNull)});
  createDuckDbTable({dataWithNull});
  auto filePath3 = TempFilePath::create();
  auto plan3 = makeRemainingFilterPlan(
      dataWithNull, "substr(c1, 1, 1) <> 'q'", filePath3);
  auto task3 = AssertQueryBuilder(plan3, duckDbQueryRunner_)
                   .splits(makeCudfHiveConnectorSplits({filePath3}))
                   .assertResults(keepAllSql);
  EXPECT_EQ(
      getTableScanRuntimeStat(task3, "cudfScanRemainingFilterKeepAllChunks"),
      0);

  // The stat is the proof of the pass-through. A device-peak comparison of a
  // filtered against an unfiltered run would also measure the temporaries of
  // both (the conversion, the exchange, the measurement windows of the scan)
  // and is not asserted.
}

// Patch 81: with cudf.hive.filter_first_scan the reader evaluates a remaining
// filter over its own columns first and materializes the other columns for
// the surviving rows only; the results equal the usual read.
TEST_F(TableScanTest, filterFirstScanReadsPayloadForSurvivorsOnly) {
  using cudf_velox::connector::hive::CudfHiveConfig;
  constexpr int32_t kRows = 20'000;
  auto data = makeRowVector(
      {"c0", "c1", "c2", "c3"},
      {makeFlatVector<int64_t>(kRows, [](auto row) { return row; }),
       makeFlatVector<std::string>(
           kRows,
           [](auto row) {
             return (row % 10 == 3 ? std::string("abc") : std::string("zzz")) +
                 std::to_string(row);
           }),
       makeFlatVector<std::string>(
           kRows,
           [](auto row) { return std::string(200, 'p') + std::to_string(row); }),
       makeFlatVector<double>(kRows, [](auto row) { return row * 0.5; })});
  createDuckDbTable({data});
  auto filePath = TempFilePath::create();
  // substr() is evaluated by the GPU expression evaluator, not by the Parquet
  // AST pushdown, so the filter stays a remaining filter.
  auto plan = makeRemainingFilterPlan(data, "substr(c1, 1, 3) = 'abc'", filePath);
  const auto sql = "SELECT * FROM tmp WHERE substr(c1, 1, 3) = 'abc'";

  auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                  .connectorSessionProperty(
                      kCudfHiveConnectorId,
                      CudfHiveConfig::kFilterFirstScanSession,
                      "true")
                  .splits(makeCudfHiveConnectorSplits({filePath}))
                  .assertResults(sql);
  EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanFilterFirstSplits"), 1);
  EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanFilterFirstRowsIn"), kRows);
  EXPECT_EQ(
      getTableScanRuntimeStat(task, "cudfScanFilterFirstRowsOut"), kRows / 10);

  // Off by default: the same results through the usual read.
  task = AssertQueryBuilder(plan, duckDbQueryRunner_)
             .splits(makeCudfHiveConnectorSplits({filePath}))
             .assertResults(sql);
  EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanFilterFirstSplits"), 0);

  // A filter that keeps every row, and one that keeps none.
  for (const auto& [filter, expected] :
       std::vector<std::pair<std::string, std::string>>{
           {"substr(c1, 1, 1) <> 'q'", "SELECT * FROM tmp"},
           {"substr(c1, 1, 3) = 'nop'", "SELECT * FROM tmp WHERE false"}}) {
    SCOPED_TRACE(filter);
    auto filePath2 = TempFilePath::create();
    auto plan2 = makeRemainingFilterPlan(data, filter, filePath2);
    auto task2 = AssertQueryBuilder(plan2, duckDbQueryRunner_)
                     .connectorSessionProperty(
                         kCudfHiveConnectorId,
                         CudfHiveConfig::kFilterFirstScanSession,
                         "true")
                     .splits(makeCudfHiveConnectorSplits({filePath2}))
                     .assertResults(expected);
    EXPECT_EQ(getTableScanRuntimeStat(task2, "cudfScanFilterFirstSplits"), 1);
  }

  // A filter over every read column leaves no payload: the usual read.
  auto narrow = makeRowVector(
      {"c1"},
      {makeFlatVector<std::string>(kRows, [](auto row) {
        return (row % 10 == 3 ? std::string("abc") : std::string("zzz")) +
            std::to_string(row);
      })});
  createDuckDbTable({narrow});
  auto filePath3 = TempFilePath::create();
  auto plan3 = makeRemainingFilterPlan(narrow, "substr(c1, 1, 3) = 'abc'", filePath3);
  auto task3 = AssertQueryBuilder(plan3, duckDbQueryRunner_)
                   .connectorSessionProperty(
                       kCudfHiveConnectorId,
                       CudfHiveConfig::kFilterFirstScanSession,
                       "true")
                   .splits(makeCudfHiveConnectorSplits({filePath3}))
                   .assertResults("SELECT * FROM tmp WHERE substr(c1, 1, 3) = 'abc'");
  EXPECT_EQ(getTableScanRuntimeStat(task3, "cudfScanFilterFirstSplits"), 0);
}

// Patch 126: under cudf.hive.filter_first_scan the reader evaluates the
// remaining filter itself (Patch 81), once per chunk; a conjunct that raises
// on a row another conjunct drops, such as a CAST from VARCHAR of a string
// that spells no value, would fail the split read where the CPU's AND settles
// the row. The reader's filter is now the same ConjunctMaskedFilter as the
// post-read path's: the survivors equal the CPU data source's and no error
// surfaces; the invalid string on a kept row fails both sides. The filter
// reads two columns, so the chunk the reader hands its filter must carry them
// in the filter's order whatever order the Parquet reader materializes them
// in (c0 and c1 are both VARCHAR: swapped, the cast raises on every row and
// substr keeps none).
TEST_F(TableScanTest, filterFirstScanMasksConjunctErrors) {
  using cudf_velox::connector::hive::CudfHiveConfig;
  constexpr int32_t kRows = 2'000;
  // c0 spells a number except on 'invalidRow'; c1 starts with "abc" on every
  // tenth row; c2 is the payload the filter does not read.
  const auto makeData = [&](int32_t invalidRow) {
    return makeRowVector(
        {"c0", "c1", "c2"},
        {makeFlatVector<std::string>(
             kRows,
             [invalidRow](auto row) {
               return row == invalidRow ? std::string("x")
                                        : std::to_string(row);
             }),
         makeFlatVector<std::string>(
             kRows,
             [](auto row) {
               const auto* prefix = row % 10 == 3 ? "abc" : "zzz";
               return prefix + std::to_string(row);
             }),
         makeFlatVector<std::string>(kRows, [](auto row) {
           return std::string(200, 'p') + std::to_string(row);
         })});
  };
  // Neither conjunct is a pushdown, so both reach the reader's filter.
  const std::string filter =
      "cast(c0 as bigint) > 1 and substr(c1, 1, 3) = 'abc'";
  const auto filterFirstScan = [&](const core::PlanNodePtr& plan,
                                   const std::shared_ptr<TempFilePath>& path,
                                   std::shared_ptr<Task>& task) {
    return AssertQueryBuilder(plan)
        .connectorSessionProperty(
            kCudfHiveConnectorId,
            CudfHiveConfig::kFilterFirstScanSession,
            "true")
        .splits(makeCudfHiveConnectorSplits({path}))
        .copyResults(pool_.get(), task);
  };

  // Row 7 is "zzz7": the substr conjunct drops it, so the CPU never casts its
  // "x", and nor may the GPU.
  const auto data = makeData(7);
  const auto filePath = TempFilePath::create();
  auto plan = makeRemainingFilterPlan(data, filter, filePath);
  EXPECT_FALSE(cudfScanUnsupportedReason(plan).has_value());
  std::shared_ptr<Task> task;
  auto result = filterFirstScan(plan, filePath, task);
  std::vector<std::string> c0;
  std::vector<std::string> c1;
  std::vector<std::string> c2;
  for (int32_t row = 0; row < kRows; ++row) {
    if (row % 10 == 3 && row > 1) {
      c0.push_back(std::to_string(row));
      c1.push_back("abc" + std::to_string(row));
      c2.push_back(std::string(200, 'p') + std::to_string(row));
    }
  }
  facebook::velox::test::assertEqualVectors(
      makeRowVector(
          {"c0", "c1", "c2"},
          {makeFlatVector<std::string>(c0),
           makeFlatVector<std::string>(c1),
           makeFlatVector<std::string>(c2)}),
      result);
  EXPECT_EQ(toOperatorStats(task->taskStats()).count("CudfToVelox"), 1);
  EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanFilterFirstSplits"), 1);
  EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanFilterFirstRowsIn"), kRows);
  EXPECT_EQ(
      getTableScanRuntimeStat(task, "cudfScanFilterFirstRowsOut"),
      static_cast<int64_t>(c0.size()));
  // The CPU data source (Patch 42's routing) gives the same rows.
  {
    auto& config = cudf_velox::CudfConfig::getInstance();
    const auto saved = config.scanRemainingFilterCastsEnabled;
    config.scanRemainingFilterCastsEnabled = false;
    SCOPE_EXIT {
      config.scanRemainingFilterCastsEnabled = saved;
    };
    const auto [cpuResult, cpuOnGpu] = runRemainingFilterScan(plan, filePath);
    EXPECT_FALSE(cpuOnGpu);
    facebook::velox::test::assertEqualVectors(result, cpuResult);
  }

  // Row 13 is "abc13": the substr conjunct keeps it, so its "x" fails the
  // cast on both sides.
  const auto invalidKept = makeData(13);
  const auto keptPath = TempFilePath::create();
  auto keptPlan = makeRemainingFilterPlan(invalidKept, filter, keptPath);
  EXPECT_FALSE(cudfScanUnsupportedReason(keptPlan).has_value());
  std::shared_ptr<Task> keptTask;
  VELOX_ASSERT_THROW(
      filterFirstScan(keptPlan, keptPath, keptTask),
      "Cannot cast VARCHAR 'x' to BIGINT.");
  assertRemainingFilterFailsOnBothSides(
      invalidKept, filter, "Cannot cast VARCHAR 'x' to BIGINT.");
}

TEST_F(TableScanTest, scanLimitsConcurrentChunkReads) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto savedSlots = config.scanMaxConcurrentChunks;
  const auto savedBudget = config.scanMemoryBudgetFraction;
  config.scanMaxConcurrentChunks = 1;
  config.scanMemoryBudgetFraction = 1e-9;
  SCOPE_EXIT {
    config.scanMaxConcurrentChunks = savedSlots;
    config.scanMemoryBudgetFraction = savedBudget;
  };

  constexpr int kFiles = 6;
  std::vector<std::shared_ptr<TempFilePath>> filePaths;
  std::vector<RowVectorPtr> allVectors;
  for (int i = 0; i < kFiles; ++i) {
    auto vectors = makeVectors(2, 2'000);
    filePaths.push_back(TempFilePath::create());
    writeToFile(filePaths.back()->getPath(), vectors);
    allVectors.insert(allVectors.end(), vectors.begin(), vectors.end());
  }
  createDuckDbTable(allVectors);

  auto task = AssertQueryBuilder(tableScanNode(), duckDbQueryRunner_)
                  .splits(makeCudfHiveConnectorSplits(filePaths))
                  .maxDrivers(4)
                  .assertResults("SELECT * FROM tmp");
  EXPECT_GE(getTableScanRuntimeStat(task, "cudfScanSlotWaits"), 0);
}

// Patch 117: the scans of one query that read the same split the same way
// read it once. Helpers: a plan of 'filters.size()' scans of one file, each
// with its remaining filter, under a local union and a global aggregation;
// the shared-read counters summed over the scan nodes.
namespace {
// The follower of a shared read waits for the producer as long as a test
// takes (the default of 2 s is sized for a worker).
struct SharedScanTestWait {
  SharedScanTestWait()
      : saved_(cudf_velox::CudfConfig::getInstance().scanSharedResultWaitMs) {
    cudf_velox::CudfConfig::getInstance().scanSharedResultWaitMs = 60'000;
  }
  ~SharedScanTestWait() {
    cudf_velox::CudfConfig::getInstance().scanSharedResultWaitMs = saved_;
  }
  int64_t saved_;
};

struct SharedScanPlan {
  core::PlanNodePtr plan;
  std::vector<core::PlanNodeId> scanIds;
};

// Scans of 'rowType' with 'filters' (one scan per filter), each projecting
// 'outputType' (the row type when null), under one global aggregation.
SharedScanPlan makeSharedScanPlan(
    memory::MemoryPool* pool,
    const RowTypePtr& rowType,
    const std::vector<std::string>& filters,
    const RowTypePtr& outputType = nullptr,
    const std::vector<std::string>& aggregates = {"count(1)", "sum(c0)"}) {
  auto idGenerator = std::make_shared<core::PlanNodeIdGenerator>();
  SharedScanPlan result;
  std::vector<core::PlanNodePtr> scans;
  for (const auto& filter : filters) {
    core::PlanNodeId scanId;
    scans.push_back(
        PlanBuilder(idGenerator, pool)
            .startTableScan()
            .connectorId(kCudfHiveConnectorId)
            .outputType(outputType ? outputType : rowType)
            .dataColumns(rowType)
            .assignments(
                facebook::velox::exec::test::HiveConnectorTestBase::
                    allRegularColumns(rowType))
            .remainingFilter(filter)
            .endTableScan()
            .capturePlanNodeId(scanId)
            .planNode());
    result.scanIds.push_back(scanId);
  }
  result.plan = PlanBuilder(idGenerator, pool)
                    .localPartitionRoundRobin(scans)
                    .singleAggregation({}, aggregates)
                    .planNode();
  return result;
}

int64_t sharedScanStat(
    const std::shared_ptr<Task>& task,
    const std::vector<core::PlanNodeId>& scanIds,
    const std::string& name) {
  const auto planStats = toPlanStats(task->taskStats());
  int64_t sum = 0;
  for (const auto& id : scanIds) {
    const auto& custom = planStats.at(id).customStats;
    const auto it = custom.find(name);
    if (it != custom.end()) {
      sum += it->second.sum;
    }
  }
  return sum;
}
} // namespace

TEST_F(TableScanTest, identicalScansOfASplitReadItOnce) {
  SharedScanTestWait wait;
  constexpr int32_t kRows = 20'000;
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>(kRows, [](auto row) { return row; }),
       makeFlatVector<std::string>(kRows, [](auto row) {
         return (row % 10 == 3 ? std::string("abc") : std::string("zzz")) +
             std::to_string(row);
       })});
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), data);
  const auto rowType = asRowType(data->type());
  const std::string filter = "substr(c1, 1, 3) = 'abc'";
  auto shared = makeSharedScanPlan(
      pool_.get(), rowType, {filter, filter, filter, filter});

  // One driver per pipeline: the four scans run at once, a global
  // aggregation runs once.
  AssertQueryBuilder builder(shared.plan);
  for (const auto& id : shared.scanIds) {
    for (auto& split : makeCudfHiveConnectorSplits({filePath})) {
      builder.split(id, facebook::velox::exec::Split(std::move(split)));
    }
  }
  std::shared_ptr<Task> task;
  auto result = builder.maxDrivers(1).copyResults(pool_.get(), task);
  // 2,000 rows per scan (rows 3, 13, ..., 19993), four scans.
  assertEqualResults(
      {makeRowVector(
          {makeFlatVector<int64_t>({8'000}),
           makeFlatVector<int64_t>({4 * 19'996'000})})},
      {result});
  EXPECT_EQ(sharedScanStat(task, shared.scanIds, "cudfScanSharedResultPublished"), 1);
  EXPECT_EQ(sharedScanStat(task, shared.scanIds, "cudfScanSharedResultHits"), 3);
  EXPECT_EQ(
      sharedScanStat(task, shared.scanIds, "cudfScanSharedResultUnshareable"),
      0);
}

// Patch 117: a scan without an output column (count(*) with a filter) shares
// its read too; the shared result carries the row count.
TEST_F(TableScanTest, zeroColumnSharedResultKeepsItsRowCount) {
  SharedScanTestWait wait;
  constexpr int32_t kRows = 20'000;
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>(kRows, [](auto row) { return row; }),
       makeFlatVector<std::string>(kRows, [](auto row) {
         return (row % 10 == 3 ? std::string("abc") : std::string("zzz")) +
             std::to_string(row);
       })});
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), data);
  const auto rowType = asRowType(data->type());
  const std::string filter = "substr(c1, 1, 3) = 'abc'";
  auto shared = makeSharedScanPlan(
      pool_.get(),
      rowType,
      {filter, filter, filter, filter},
      ROW({}, {}),
      {"count(1)"});
  AssertQueryBuilder builder(shared.plan);
  for (const auto& id : shared.scanIds) {
    for (auto& split : makeCudfHiveConnectorSplits({filePath})) {
      builder.split(id, facebook::velox::exec::Split(std::move(split)));
    }
  }
  std::shared_ptr<Task> task;
  auto result = builder.maxDrivers(1).copyResults(pool_.get(), task);
  // 2,000 rows per scan, from the followers too.
  assertEqualResults(
      {makeRowVector({makeFlatVector<int64_t>({8'000})})}, {result});
  EXPECT_EQ(sharedScanStat(task, shared.scanIds, "cudfScanSharedResultPublished"), 1);
  EXPECT_EQ(sharedScanStat(task, shared.scanIds, "cudfScanSharedResultHits"), 3);
}

// Patch 117: the same conjuncts in another order, and an equality with its
// sides swapped, are the same filter.
TEST_F(TableScanTest, reorderedFiltersShareTheRead) {
  SharedScanTestWait wait;
  constexpr int32_t kRows = 20'000;
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>(kRows, [](auto row) { return row; }),
       makeFlatVector<std::string>(kRows, [](auto row) {
         return (row % 10 == 3 ? std::string("abc") : std::string("zzz")) +
             std::to_string(row);
       })});
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), data);
  const auto rowType = asRowType(data->type());
  auto shared = makeSharedScanPlan(
      pool_.get(),
      rowType,
      {"substr(c1, 1, 3) = 'abc' AND c0 > 5",
       "c0 > 5 AND 'abc' = substr(c1, 1, 3)"});
  AssertQueryBuilder builder(shared.plan);
  for (const auto& id : shared.scanIds) {
    for (auto& split : makeCudfHiveConnectorSplits({filePath})) {
      builder.split(id, facebook::velox::exec::Split(std::move(split)));
    }
  }
  std::shared_ptr<Task> task;
  auto result = builder.maxDrivers(1).copyResults(pool_.get(), task);
  // Row 3 is excluded by c0 > 5: 1,999 rows per scan.
  assertEqualResults(
      {makeRowVector(
          {makeFlatVector<int64_t>({3'998}),
           makeFlatVector<int64_t>({2 * (19'996'000 - 3)})})},
      {result});
  EXPECT_EQ(sharedScanStat(task, shared.scanIds, "cudfScanSharedResultPublished"), 1);
  EXPECT_EQ(sharedScanStat(task, shared.scanIds, "cudfScanSharedResultHits"), 1);
}

// Patch 117: scans with different filters read the split each.
TEST_F(TableScanTest, differentFiltersDoNotShareTheRead) {
  SharedScanTestWait wait;
  constexpr int32_t kRows = 20'000;
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>(kRows, [](auto row) { return row; }),
       makeFlatVector<std::string>(kRows, [](auto row) {
         return (row % 10 == 3 ? std::string("abc") : std::string("zzz")) +
             std::to_string(row);
       })});
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), data);
  const auto rowType = asRowType(data->type());
  auto shared = makeSharedScanPlan(
      pool_.get(),
      rowType,
      {"substr(c1, 1, 3) = 'abc'", "substr(c1, 1, 3) = 'abd'"});
  AssertQueryBuilder builder(shared.plan);
  for (const auto& id : shared.scanIds) {
    for (auto& split : makeCudfHiveConnectorSplits({filePath})) {
      builder.split(id, facebook::velox::exec::Split(std::move(split)));
    }
  }
  std::shared_ptr<Task> task;
  auto result = builder.maxDrivers(1).copyResults(pool_.get(), task);
  assertEqualResults(
      {makeRowVector(
          {makeFlatVector<int64_t>({2'000}),
           makeFlatVector<int64_t>({19'996'000})})},
      {result});
  EXPECT_EQ(sharedScanStat(task, shared.scanIds, "cudfScanSharedResultHits"), 0);
  // Each scan is the producer of its own key; a scan whose result holds no
  // row publishes it too.
  EXPECT_EQ(sharedScanStat(task, shared.scanIds, "cudfScanSharedResultPublished"), 2);
}

// Patch 117: a result above cudf.scan_shared_result_max_bytes is not
// published; the other scans read the split themselves and the scan's
// signature bypasses the sharing.
TEST_F(TableScanTest, largeSharedResultIsReadByEveryScan) {
  SharedScanTestWait wait;
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto savedMaxBytes = config.scanSharedResultMaxBytes;
  config.scanSharedResultMaxBytes = 1;
  SCOPE_EXIT {
    config.scanSharedResultMaxBytes = savedMaxBytes;
  };
  constexpr int32_t kRows = 20'000;
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>(kRows, [](auto row) { return row; }),
       makeFlatVector<std::string>(kRows, [](auto row) {
         return (row % 10 == 3 ? std::string("abc") : std::string("zzz")) +
             std::to_string(row);
       })});
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), data);
  const auto rowType = asRowType(data->type());
  const std::string filter = "substr(c1, 1, 3) = 'abc'";
  auto shared = makeSharedScanPlan(
      pool_.get(), rowType, {filter, filter, filter, filter});
  AssertQueryBuilder builder(shared.plan);
  for (const auto& id : shared.scanIds) {
    for (auto& split : makeCudfHiveConnectorSplits({filePath})) {
      builder.split(id, facebook::velox::exec::Split(std::move(split)));
    }
  }
  std::shared_ptr<Task> task;
  auto result = builder.maxDrivers(1).copyResults(pool_.get(), task);
  assertEqualResults(
      {makeRowVector(
          {makeFlatVector<int64_t>({8'000}),
           makeFlatVector<int64_t>({4 * 19'996'000})})},
      {result});
  EXPECT_EQ(sharedScanStat(task, shared.scanIds, "cudfScanSharedResultPublished"), 0);
  EXPECT_EQ(sharedScanStat(task, shared.scanIds, "cudfScanSharedResultHits"), 0);
  EXPECT_GE(
      sharedScanStat(task, shared.scanIds, "cudfScanSharedResultUnshareable"),
      1);
}

TEST_P(TableScanTestParameterized, ignoreMissingFiles) {
  using cudf_velox::connector::hive::CudfHiveConfig;
  using hive::HiveConfig;
  auto directory = TempDirectoryPath::create();
  const auto missingPath = directory->getPath() + "/missing.parquet";
  auto missingSplit = [&]() {
    return hive::HiveConnectorSplitBuilder(missingPath)
        .connectorId(kCudfHiveConnectorId)
        .fileFormat(dwio::common::FileFormat::PARQUET)
        .length(123)
        .build();
  };
  auto vectors = makeVectors(1, 100);
  auto file = TempFilePath::create();
  writeToFile(file->getPath(), vectors);
  createDuckDbTable(vectors);
  auto plan = tableScanNode();

  const auto useBufferedInput = GetParam() ? "true" : "false";
  EXPECT_THROW(
      AssertQueryBuilder(plan)
          .connectorSessionProperty(
              kCudfHiveConnectorId,
              CudfHiveConfig::kUseBufferedInputSession,
              useBufferedInput)
          .split(missingSplit())
          .assertEmptyResults(),
      std::exception);

  for (const auto preload : {0, 4}) {
    std::vector<std::shared_ptr<ConnectorSplit>> splits{missingSplit()};
    auto existingSplits = makeCudfHiveConnectorSplits({file});
    splits.insert(splits.end(), existingSplits.begin(), existingSplits.end());
    splits.push_back(missingSplit());
    auto moreExistingSplits = makeCudfHiveConnectorSplits({file});
    splits.insert(
        splits.end(), moreExistingSplits.begin(), moreExistingSplits.end());
    auto task =
        AssertQueryBuilder(plan, duckDbQueryRunner_)
            .maxDrivers(1)
            .config(
                QueryConfig::kMaxSplitPreloadPerDriver, std::to_string(preload))
            .connectorSessionProperty(
                kCudfHiveConnectorId,
                CudfHiveConfig::kUseBufferedInputSession,
                useBufferedInput)
            .connectorSessionProperty(
                kCudfHiveConnectorId,
                HiveConfig::kIgnoreMissingFilesSession,
                "true")
            .splits(splits)
            .assertResults("SELECT * FROM tmp UNION ALL SELECT * FROM tmp");
    const auto stats = getTableScanRuntimeStats(task);
    EXPECT_EQ(stats.count("skippedSplits"), 0);
    EXPECT_EQ(stats.count("skippedSplitBytes"), 0);
    EXPECT_EQ(stats.at("processedSplits").sum, 2);
  }
}

TEST_F(TableScanTest, ignoreMissingFilesPreservesReadErrors) {
  // Preserve the actual open failure instead of retrying through KvikIO.
  filesystems::registerFileSystem(
      [](std::string_view path) { return path.starts_with("denied:"); },
      [](std::shared_ptr<const config::ConfigBase>,
         std::string_view) -> std::shared_ptr<filesystems::FileSystem> {
        VELOX_FAIL("Injected permission denied at open");
      });
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(tableScanNode())
          .connectorSessionProperty(
              kCudfHiveConnectorId,
              cudf_velox::connector::hive::CudfHiveConfig::
                  kUseBufferedInputSession,
              "true")
          .connectorSessionProperty(
              kCudfHiveConnectorId,
              hive::HiveConfig::kIgnoreMissingFilesSession,
              "true")
          .split(makeCudfHiveConnectorSplit("denied:/missing.parquet"))
          .assertEmptyResults(),
      "Injected permission denied at open");
}

TEST_F(TableScanTest, ignoreMissingFilesPreservesCorruption) {
  // An existing empty file is invalid Parquet, not a missing split.
  auto file = TempFilePath::create();
  EXPECT_THROW(
      AssertQueryBuilder(tableScanNode())
          .connectorSessionProperty(
              kCudfHiveConnectorId,
              hive::HiveConfig::kIgnoreMissingFilesSession,
              "true")
          .splits(makeCudfHiveConnectorSplits({file}))
          .assertEmptyResults(),
      std::exception);
}

TEST_P(TableScanTestParameterized, allColumns) {
  auto vectors = makeVectors(10, 1'000);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);

  createDuckDbTable(vectors);
  auto plan = tableScanNode();

  const std::string duckDbSql = "SELECT * FROM tmp";

  // Helper to test scan all columns for the given splits
  auto testScanAllColumns =
      [&](const std::vector<std::shared_ptr<
              facebook::velox::connector::ConnectorSplit>>& splits) {
        auto task = AssertQueryBuilder(duckDbQueryRunner_)
                        .plan(plan)
                        .splits(splits)
                        .assertResults(duckDbSql);

        // A quick sanity check for memory usage reporting. Check that peak
        // total memory usage for the project node is > 0.
        auto planStats = toPlanStats(task->taskStats());
        auto scanNodeId = plan->id();
        auto it = planStats.find(scanNodeId);
        ASSERT_TRUE(it != planStats.end());
        // TODO (dm): enable this test once we start to track gpu memory
        // ASSERT_TRUE(it->second.peakMemoryBytes > 0);

        //  Verifies there is no dynamic filter stats.
        ASSERT_TRUE(it->second.dynamicFilterStats.empty());

        // TODO: We are not writing any customStats yet so disable this check
        // ASSERT_LT(0, it->second.customStats.at("ioWaitWallNanos").sum);
      };

  const bool useBufferedInput = GetParam();
  auto config = std::unordered_map<std::string, std::string>{
      {facebook::velox::cudf_velox::connector::hive::CudfHiveConfig::
           kUseBufferedInput,
       useBufferedInput ? "true" : "false"}};
  resetCudfHiveConnector(
      std::make_shared<config::ConfigBase>(std::move(config)));

  // Test scan all columns with CudfHiveConnectorSplits
  {
    auto splits = makeCudfHiveConnectorSplits({filePath});
    testScanAllColumns(splits);
  }

  // Test scan all columns with HiveConnectorSplits
  {
    std::vector<std::shared_ptr<facebook::velox::connector::ConnectorSplit>>
        splits;
    splits.push_back(
        facebook::velox::connector::hive::HiveConnectorSplitBuilder(
            filePath->getPath())
            .connectorId(kCudfHiveConnectorId)
            .fileFormat(dwio::common::FileFormat::PARQUET)
            .build());
    testScanAllColumns(splits);
  }
}

// Reads several splits of a multi-row-group file with chunk and pass read
// limits small enough that each split is read as multiple row group passes,
// each yielding multiple table chunks.
TEST_P(TableScanTestParameterized, allColumnsWithRowGroupPasses) {
  auto vectors = makeVectors(10, 1'000);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);

  createDuckDbTable(vectors);
  const std::string duckDbSql =
      "SELECT * FROM tmp UNION ALL "
      "SELECT * FROM tmp UNION ALL "
      "SELECT * FROM tmp UNION ALL "
      "SELECT * FROM tmp UNION ALL "
      "SELECT * FROM tmp";

  auto splits = makeCudfHiveConnectorSplits(
      {filePath, filePath, filePath, filePath, filePath});

  const bool useBufferedInput = GetParam();
  auto config = std::unordered_map<std::string, std::string>{
      {facebook::velox::cudf_velox::connector::hive::CudfHiveConfig::
           kMaxChunkReadLimit,
       "8192"},
      {facebook::velox::cudf_velox::connector::hive::CudfHiveConfig::
           kMaxPassReadLimit,
       "32768"},
      {facebook::velox::cudf_velox::connector::hive::CudfHiveConfig::
           kUseBufferedInput,
       useBufferedInput ? "true" : "false"}};
  resetCudfHiveConnector(
      std::make_shared<config::ConfigBase>(std::move(config)));

  auto plan = tableScanNode();
  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .plan(plan)
                  .splits(splits)
                  .assertResults(duckDbSql);

  auto planStats = toPlanStats(task->taskStats());
  auto it = planStats.find(plan->id());
  ASSERT_TRUE(it != planStats.end());

  // Reading in chunks must not change the number of rows returned.
  const auto& scanStats = it->second.operatorStatsFor("TableScan");
  EXPECT_EQ(scanStats.outputRows, 5 * 10 * 1'000);

  // Splitting the read into chunks must produce more than one output vector
  // per split.
  EXPECT_GT(scanStats.outputVectors, splits.size());

  //  Verifies there is no dynamic filter stats.
  ASSERT_TRUE(it->second.dynamicFilterStats.empty());
}

// Splits prepared in the background by the preloader must produce the same
// results as splits prepared on the driver thread.
TEST_F(TableScanTest, preloadSplits) {
  auto filePaths = makeFilePaths(10);
  auto vectors = makeVectors(10, 1'000);
  for (auto i = 0; i < vectors.size(); ++i) {
    writeToFile(filePaths[i]->getPath(), vectors[i]);
  }
  createDuckDbTable(vectors);

  auto plan = tableScanNode();
  auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                  .config(core::QueryConfig::kMaxSplitPreloadPerDriver, "10")
                  .splits(makeCudfHiveConnectorSplits(filePaths))
                  .assertResults("SELECT * FROM tmp");

  auto planStats = toPlanStats(task->taskStats());
  const auto& customStats = planStats.at(plan->id()).customStats;
  ASSERT_EQ(customStats.count(std::string(TableScan::kPreloadedSplits)), 1);
  EXPECT_EQ(
      customStats.at(std::string(TableScan::kPreloadedSplits)).sum,
      filePaths.size());
}

// cudf.hive.kvikio-host-cache-decompressed: the KvikIO host cache holds the
// column chunks decompressed and the cuDF reader is told they are
// UNCOMPRESSED. The scan returns the rows it returns with the chunks
// compressed, for snappy and zstd files with and without a page index, read
// whole and in byte-range splits, cold and warm; the counters tell which
// form each scan read.
TEST_F(TableScanTest, kvikioHostCacheDecompressed) {
  constexpr vector_size_t kRows = 30'000;
  const auto data = makeDecompressedScanData(kRows);
  createDuckDbTable({data});
  const auto plan = tableScanNode(asRowType(data->type()));
  const auto stat = [](const std::shared_ptr<Task>& task, const char* name) {
    return getTableScanRuntimeStat(task, name);
  };

  struct Shape {
    const char* name;
    cudf::io::compression_type compression;
    cudf::io::statistics_freq statistics;
  };
  for (const auto& shape : {
           Shape{
               "snappy",
               cudf::io::compression_type::SNAPPY,
               cudf::io::statistics_freq::STATISTICS_ROWGROUP},
           Shape{
               "zstd",
               cudf::io::compression_type::ZSTD,
               cudf::io::statistics_freq::STATISTICS_ROWGROUP},
           Shape{
               "zstd with page index",
               cudf::io::compression_type::ZSTD,
               cudf::io::statistics_freq::STATISTICS_COLUMN},
           Shape{
               "snappy with page index",
               cudf::io::compression_type::SNAPPY,
               cudf::io::statistics_freq::STATISTICS_COLUMN},
       }) {
    SCOPED_TRACE(shape.name);
    const auto file = TempFilePath::create();
    const auto numRowGroups = writeParquet(
        file->getPath(), data, shape.compression, false, shape.statistics);
    ASSERT_GT(numRowGroups, 1);
    const auto numChunks = numRowGroups * 5;
    const auto wholeFile = [&] { return makeCudfHiveConnectorSplits({file}); };

    // Off: the chunks are cached and read as they are in the file.
    auto task = scanThroughKvikioHostCache(plan, wholeFile(), false);
    EXPECT_EQ(stat(task, "cudfKvikioDecompressedPatchedChunks"), 0);
    EXPECT_EQ(stat(task, "cudfKvikioDecompressedReads"), 0);
    EXPECT_EQ(stat(task, "cudfKvikioDecompressedChunks"), 0);
    // The chunks and the footer, which this first scan of the file reads
    // through the cache too.
    const auto coldBytes = stat(task, "cudfKvikioCacheMissBytes");
    EXPECT_GT(coldBytes, 0);

    // On, first scan: every compressed chunk is fetched once more,
    // decompressed and cached in that form, and the read is served from it.
    task = scanThroughKvikioHostCache(plan, wholeFile(), true);
    const auto cold = decompressedChunkCounts(task);
    EXPECT_GT(cold.patched, 0);
    EXPECT_EQ(cold.patched + cold.uncompressed, numChunks);
    EXPECT_EQ(cold.refused, cold.uncompressed);
    EXPECT_EQ(cold.filled, cold.patched);
    // A chunk the file holds uncompressed is read from the file's own cache
    // entries, which changes the byte counters below.
    const bool allCompressed = cold.uncompressed == 0;
    const auto compressedBytes = stat(task, "cudfKvikioDecompressedInputBytes");
    EXPECT_GT(compressedBytes, 0);
    EXPECT_LE(compressedBytes, coldBytes);
    EXPECT_EQ(stat(task, "cudfKvikioCacheMissBytes"), compressedBytes);
    const auto decompressedBytes =
        stat(task, "cudfKvikioDecompressedOutputBytes");
    EXPECT_GT(decompressedBytes, compressedBytes);
    EXPECT_EQ(stat(task, "cudfKvikioDecompressedHitBytes"), decompressedBytes);
    EXPECT_GT(stat(task, "cudfKvikioDecompressedTranscodeNanos"), 0);
    // The chunks of the split that were not cached came together: a storage
    // read per run of chunks that touch in the file, so never more reads
    // than chunks, and fewer exactly when chunks shared a read. Which chunks
    // touch depends on which ones the writer compressed.
    const auto storageReads = stat(task, "cudfKvikioDecompressedStorageReads");
    EXPECT_GT(storageReads, 0);
    EXPECT_LE(storageReads, cold.filled);
    EXPECT_EQ(
        storageReads < cold.filled,
        stat(task, "cudfKvikioDecompressedJoinedChunks") > 0);
    // The writer lays the chunks of the file back to back and the split
    // reads all of them, so only a chunk that stays as it is ends a run of
    // chunks that share a storage read.
    EXPECT_LE(storageReads, cold.uncompressed + 1);
    EXPECT_EQ(stat(task, "cudfKvikioDecompressedReadFallbacks"), 0);
    // The time in the cache allocation and in the decoder are parts of the
    // time of the fills.
    EXPECT_GT(stat(task, "cudfKvikioDecompressedDecodeNanos"), 0);
    EXPECT_LE(
        stat(task, "cudfKvikioDecompressedAllocNanos") +
            stat(task, "cudfKvikioDecompressedDecodeNanos"),
        stat(task, "cudfKvikioDecompressedTranscodeNanos"));
    EXPECT_GT(stat(task, "cudfKvikioDecompressedPrepareNanos"), 0);

    // On, second scan: nothing is fetched and nothing is decompressed.
    task = scanThroughKvikioHostCache(plan, wholeFile(), true);
    const auto warm = decompressedChunkCounts(task);
    EXPECT_EQ(warm.patched, cold.patched);
    EXPECT_EQ(warm.refused, cold.refused);
    EXPECT_EQ(warm.filled, 0);
    EXPECT_EQ(stat(task, "cudfKvikioCacheMissBytes"), 0);
    // A warm prepare is a cache lookup per chunk: none of the counters of
    // a fill.
    EXPECT_EQ(stat(task, "cudfKvikioDecompressedStorageReads"), 0);
    EXPECT_EQ(stat(task, "cudfKvikioDecompressedPrepareNanos"), 0);
    EXPECT_EQ(stat(task, "cudfKvikioDecompressedFetchNanos"), 0);
    EXPECT_EQ(stat(task, "cudfKvikioDecompressedHitBytes"), decompressedBytes);
    if (allCompressed) {
      EXPECT_EQ(stat(task, "cudfKvikioCacheHitBytes"), 0);
      // The chunks lie back to back in the order the reader asks for them,
      // so its fetch joins them into one read. More reads here mean extra
      // copies, not other rows.
      EXPECT_EQ(stat(task, "cudfKvikioDecompressedReads"), 1);
    }

    // The same in byte-range splits: each row group goes with the split its
    // first page starts in, whatever offsets its chunks are read at.
    {
      std::vector<std::shared_ptr<ConnectorSplit>> splits;
      constexpr int kSplits = 4;
      const auto fileSize = static_cast<uint64_t>(file->fileSize());
      const auto splitSize = fileSize / kSplits + 1;
      for (int i = 0; i < kSplits; ++i) {
        splits.push_back(makeCudfHiveConnectorSplit(
            file->getPath(),
            file->fileSize(),
            file->fileModifiedTime(),
            i * splitSize,
            splitSize));
      }
      task = scanThroughKvikioHostCache(plan, splits, true);
      EXPECT_EQ(
          stat(task, "cudfKvikioDecompressedPatchedChunks"), cold.patched);
      EXPECT_EQ(
          stat(task, "cudfKvikioDecompressedHitBytes"), decompressedBytes);
      EXPECT_EQ(stat(task, "cudfKvikioCacheMissBytes"), 0);
    }

    // A projection reads the chunks of its columns only, from the same
    // cache entries.
    {
      const auto projected =
          tableScanNode(ROW({{"c3", VARCHAR()}, {"c0", BIGINT()}}));
      task = scanThroughKvikioHostCache(
          projected, wholeFile(), true, "SELECT c3, c0 FROM tmp");
      const auto counts = decompressedChunkCounts(task);
      EXPECT_EQ(counts.patched + counts.uncompressed, numRowGroups * 2);
      EXPECT_EQ(counts.refused, counts.uncompressed);
      EXPECT_EQ(counts.filled, 0);
      EXPECT_EQ(stat(task, "cudfKvikioCacheMissBytes"), 0);
      if (allCompressed) {
        // Also for columns read in another order than the file has them.
        EXPECT_EQ(stat(task, "cudfKvikioDecompressedReads"), 1);
      }
    }

    // Off again: the compressed bytes are read, from their own entries.
    task = scanThroughKvikioHostCache(plan, wholeFile(), false);
    EXPECT_EQ(stat(task, "cudfKvikioDecompressedReads"), 0);
    EXPECT_EQ(stat(task, "cudfKvikioCacheMissBytes"), 0);
    if (allCompressed) {
      EXPECT_EQ(stat(task, "cudfKvikioCacheHitBytes"), compressedBytes);
    } else {
      EXPECT_GT(stat(task, "cudfKvikioCacheHitBytes"), compressedBytes);
    }
  }
}

// Keep the same file version through every switch. The row number in c0
// makes a shift of the values of any other column visible to DuckDB.
TEST_F(TableScanTest, kvikioHostCacheDecompressedPageSplit) {
  constexpr vector_size_t kRows = 20'000;
  const auto data = makeRowVector(
      {"c0", "c1", "c2", "c3", "c4", "c5", "c6"},
      {makeFlatVector<int64_t>(kRows, [](auto row) { return row; }),
       makeFlatVector<std::string>(
           kRows,
           [](auto row) { return fmt::format("s-{}", (row / 23) % 97); },
           nullEvery(7)),
       makeFlatVector<std::string>(
           kRows,
           [](auto row) {
             return fmt::format(
                 "clip-{:08}-{}", row, std::string(row % 79, 'x'));
           },
           [](auto row) { return row % 2'000 < 701 || row % 11 == 0; }),
       makeFlatVector<int32_t>(
           kRows, [](auto row) { return row * 31 - 300'000; }, nullEvery(5)),
       makeFlatVector<double>(kRows, [](auto row) { return row * 0.125; }),
       makeFlatVector<bool>(
           kRows, [](auto row) { return row % 3 == 0; }, nullEvery(13)),
       makeFlatVector<Timestamp>(
           kRows,
           [](auto row) {
             return Timestamp(1'700'000'000 + row, (row % 1'000) * 1'000'000);
           },
           nullEvery(17))});
  createDuckDbTable({data});
  const auto plan = tableScanNode(asRowType(data->type()));
  const auto file = TempFilePath::create();
  const auto groups = writeParquet(
      file->getPath(),
      data,
      cudf::io::compression_type::ZSTD,
      false,
      cudf::io::statistics_freq::STATISTICS_COLUMN);
  ASSERT_EQ(groups, 2);
  // Verify that the string coverage includes both encodings. A writer may
  // choose its own encoding policy, even when metadata requests one.
  std::vector<std::unique_ptr<cudf::io::datasource>> sources;
  sources.push_back(cudf::io::datasource::create(file->getPath()));
  const auto footers = cudf::io::read_parquet_footers(sources);
  ASSERT_EQ(footers.size(), 1);
  for (const auto& group : footers.front().row_groups) {
    ASSERT_EQ(group.columns.size(), 7);
    ASSERT_GT(group.columns[1].meta_data.dictionary_page_offset, 0);
    ASSERT_EQ(group.columns[2].meta_data.dictionary_page_offset, 0);
  }

  const auto splits = [&] { return makeCudfHiveConnectorSplits({file}); };
  const auto stat = [](const auto& task, const char* key) {
    return getTableScanRuntimeStat(task, key);
  };
  const auto scan = [&](bool decompress, PageSplitSettings settings) {
    SCOPED_TRACE(fmt::format(
        "decompress {} rows {} verify {}",
        decompress,
        settings.rows,
        settings.verify));
    auto task = scanThroughKvikioHostCache(
        plan, splits(), decompress, "SELECT * FROM tmp", settings);
    EXPECT_EQ(stat(task, "cudfKvikioDecompressedPageSplitVerifyFailures"), 0);
    EXPECT_EQ(stat(task, "cudfKvikioDecompressedPageSplitFallbacks"), 0);
    EXPECT_EQ(stat(task, "cudfKvikioDecompressedPagesKeptMalformed"), 0);
    return task;
  };
  const auto bytes = [&](const auto& task) {
    return stat(task, "cudfKvikioDecompressedHitBytes");
  };

  auto task = scan(false, {257, true});
  EXPECT_EQ(bytes(task), 0);
  EXPECT_EQ(stat(task, "cudfKvikioDecompressedSplitReads"), 0);
  // No page settings supplied. Warm up the ordinary decompressed entries.
  task = scanThroughKvikioHostCache(plan, splits(), true);
  const auto original = bytes(task);
  ASSERT_GT(original, 0);
  EXPECT_EQ(stat(task, "cudfKvikioDecompressedSplitReads"), 0);

  const auto newVariant = [&](PageSplitSettings settings) {
    SCOPED_TRACE(fmt::format(
        "target {} verification {}", settings.rows, settings.verify));
    const auto fresh = scan(true, settings);
    const auto chunks = stat(fresh, "cudfKvikioDecompressedPageSplitChunks");
    const auto pages = stat(fresh, "cudfKvikioDecompressedPagesSplit");
    EXPECT_GT(chunks, 0);
    EXPECT_EQ(stat(fresh, "cudfKvikioDecompressedSplitReads"), chunks);
    EXPECT_GT(pages, chunks);
    EXPECT_GT(stat(fresh, "cudfKvikioDecompressedPiecesWritten"), pages);
    EXPECT_EQ(
        stat(fresh, "cudfKvikioDecompressedPageSplitVerifiedChunks"),
        settings.verify ? chunks : 0);
    EXPECT_EQ(stat(fresh, "cudfKvikioCacheMissBytes"), 0);
    const auto warm = scan(true, settings);
    EXPECT_EQ(stat(warm, "cudfKvikioDecompressedPageSplitChunks"), 0);
    EXPECT_EQ(stat(warm, "cudfKvikioDecompressedPageSplitHits"), chunks);
    EXPECT_EQ(stat(warm, "cudfKvikioDecompressedSplitReads"), chunks);
    EXPECT_EQ(stat(warm, "cudfKvikioCacheMissBytes"), 0);
    EXPECT_EQ(bytes(warm), bytes(fresh));
    return bytes(fresh);
  };
  const auto larger = newVariant({512, false});
  const auto smaller = newVariant({257, false});
  EXPECT_NE(larger, smaller);
  // Verification must run even if an unchecked version is already cached.
  EXPECT_EQ(newVariant({257, true}), smaller);
  // The dictionary and plain columns both take the split path. A projection
  // changes the order of the ranges and leaves out the other columns.
  task = scanThroughKvikioHostCache(
      tableScanNode(ROW({"c2", "c1"}, {VARCHAR(), VARCHAR()})),
      splits(),
      true,
      "SELECT c2, c1 FROM tmp",
      PageSplitSettings{257, true});
  EXPECT_EQ(stat(task, "cudfKvikioDecompressedPageSplitHits"), 2 * groups);
  EXPECT_EQ(stat(task, "cudfKvikioDecompressedSplitReads"), 2 * groups);

  // A larger target than the writer's pages and the disabled setting both
  // read the original bytes. Revisit the first variant after both switches.
  for (const auto target : {4096U, 0U}) {
    task = scan(true, {target, true});
    EXPECT_EQ(
        stat(task, "cudfKvikioDecompressedPagesKeptSmall") > 0, target != 0);
    EXPECT_EQ(stat(task, "cudfKvikioDecompressedSplitReads"), 0);
    EXPECT_EQ(stat(task, "cudfKvikioCacheMissBytes"), 0);
    EXPECT_EQ(bytes(task), original);
  }
  task = scan(true, {512, false});
  EXPECT_GT(stat(task, "cudfKvikioDecompressedPageSplitHits"), 0);
  EXPECT_EQ(stat(task, "cudfKvikioDecompressedPageSplitChunks"), 0);
  EXPECT_EQ(bytes(task), larger);
}

// A key sketch built while small pages are in use must contain every key.
// Check both a plain id and a nullable dictionary column, first on a cold
// read, then with the sketches populated and a pushed-down numeric filter.
TEST_F(TableScanTest, kvikioHostCacheDecompressedPageSplitKeySketch) {
  const auto data = makePageSplitLookupData();
  createDuckDbTable({data});
  const auto file = TempFilePath::create();
  const auto groups = writeParquet(
      file->getPath(),
      data,
      cudf::io::compression_type::ZSTD,
      false,
      cudf::io::statistics_freq::STATISTICS_ROWGROUP);
  ASSERT_EQ(groups, 3);
  const auto splits = [&] { return makeCudfHiveConnectorSplits({file}); };
  const auto stat = [](const auto& task, const char* name) {
    return getTableScanRuntimeStat(task, name);
  };
  for (const auto* filter : {"id = 'clip-00010257'", "id_nulls = 's-1-42'"}) {
    SCOPED_TRACE(filter);
    KeySketchScan scan;
    scan.pageSplit = PageSplitSettings{257, true};
    const auto first = scanWithFilterAbove(splits(), filter, scan);
    waitForKeySketchBuilds();
    EXPECT_EQ(stat(first, "cudfKeySketchBuildsRequested"), 1);
    EXPECT_GT(stat(first, "cudfKvikioDecompressedSplitReads"), 0);
    EXPECT_EQ(stat(first, "cudfKvikioDecompressedPageSplitFallbacks"), 0);
    EXPECT_EQ(
        stat(first, "cudfKvikioDecompressedPageSplitVerifyFailures"),
        0);
    const auto warm = scanWithFilterAbove(splits(), filter, scan);
    EXPECT_EQ(stat(warm, "cudfKeySketchHits"), 1);
    EXPECT_EQ(
        stat(warm, "cudfKeySketchRowGroupsSkipped"),
        groups - 1);
    EXPECT_EQ(scanOutputRows(warm), 10'000);
    EXPECT_GT(
        stat(warm, "cudfKvikioDecompressedPageSplitHits"),
        0);
    EXPECT_EQ(
        stat(first, "cudfKeySketchBuildDecompressedCacheChunks") +
            stat(warm, "cudfKeySketchBuildDecompressedCacheChunks"),
        groups);

    scan.hostRowGroupPruning = true;
    scan.scanFilters = [] {
      return common::test::SubfieldFiltersBuilder()
          .add(
              "payload",
              std::make_unique<common::BigintRange>(9'999, 17'300, false))
          .build();
    };
    scan.scanFiltersSql = "payload BETWEEN 9999 AND 17300";
    const auto pushed = scanWithFilterAbove(splits(), filter, scan);
    EXPECT_EQ(stat(pushed, "cudfKeySketchHits"), 1);
    EXPECT_GT(
        stat(pushed, "cudfKvikioDecompressedSplitReads"), 0);
    EXPECT_GT(scanOutputRows(pushed), 0);
    EXPECT_LT(scanOutputRows(pushed), scanOutputRows(warm));

    scan.pageSplit = PageSplitSettings{0, false};
    const auto original = scanWithFilterAbove(splits(), filter, scan);
    EXPECT_EQ(stat(original, "cudfKvikioDecompressedSplitReads"), 0);
    EXPECT_EQ(scanOutputRows(original), scanOutputRows(pushed));
  }
}

// Exercise the same file through distinct keys and a real data-cache
// eviction. Each scan compares every projected value against DuckDB.
TEST_F(TableScanTest, kvikioHostCacheDecompressedSingleCopy) {
  const auto data = makePageSplitLookupData();
  createDuckDbTable({data});
  const auto file = TempFilePath::create();
  const auto groups = writeParquet(
      file->getPath(),
      data,
      cudf::io::compression_type::ZSTD,
      false,
      cudf::io::statistics_freq::STATISTICS_COLUMN);
  ASSERT_EQ(groups, 3);
  const auto plan = tableScanNode(data->rowType());
  const auto stat = [](const auto& task, const char* name) {
    return getTableScanRuntimeStat(task, name);
  };
  const auto scan = [&](PageSplitSettings settings) {
    auto task = scanThroughKvikioHostCache(
        plan,
        makeCudfHiveConnectorSplits({file}),
        true,
        "SELECT * FROM tmp",
        settings);
    EXPECT_EQ(stat(task, "cudfKvikioDecompressedPageSplitVerifyFailures"), 0);
    EXPECT_EQ(stat(task, "cudfKvikioDecompressedPageSplitFallbacks"), 0);
    EXPECT_EQ(stat(task, "cudfKvikioDecompressedPagesKeptMalformed"), 0);
    return task;
  };
  const auto pair = [&](PageSplitSettings settings, bool emptyCache) {
    SCOPED_TRACE(fmt::format(
        "rows {} verify {} strings only {}",
        settings.rows,
        settings.verify,
        settings.stringsOnly));
    const auto first = scan(settings);
    const auto chunks = stat(first, "cudfKvikioDecompressedPageSplitChunks");
    ASSERT_GT(chunks, 0);
    EXPECT_EQ(stat(first, "cudfKvikioDecompressedSplitReads"), chunks);
    EXPECT_EQ(
        stat(first, "cudfKvikioDecompressedPageSplitVerifiedChunks"),
        settings.verify ? chunks : 0);
    if (emptyCache) {
      EXPECT_GT(stat(first, "cudfKvikioDecompressedStorageReads"), 0);
      EXPECT_EQ(stat(first, "cudfKvikioDecompressedSingleCopyChunks"), chunks);
      EXPECT_GT(stat(first, "cudfKvikioDecompressedSingleCopyBytes"), 0);
    }
    if (settings.stringsOnly) {
      EXPECT_EQ(chunks, 2 * groups);
    } else {
      // The numeric payload must also take the split path.
      EXPECT_EQ(chunks, 3 * groups);
    }
    const auto warm = scan(settings);
    EXPECT_EQ(stat(warm, "cudfKvikioDecompressedPageSplitHits"), chunks);
    EXPECT_EQ(stat(warm, "cudfKvikioDecompressedSplitReads"), chunks);
    EXPECT_EQ(stat(warm, "cudfKvikioDecompressedPageSplitChunks"), 0);
    EXPECT_EQ(stat(warm, "cudfKvikioDecompressedSingleCopyChunks"), 0);
    EXPECT_EQ(stat(warm, "cudfKvikioDecompressedStorageReads"), 0);
    EXPECT_EQ(stat(warm, "cudfKvikioCacheMissBytes"), 0);
    EXPECT_EQ(
        stat(warm, "cudfKvikioDecompressedHitBytes"),
        stat(first, "cudfKvikioDecompressedHitBytes"));
  };

  pair({257, true, true}, true);
  // A transition may refetch chunks. A repeat of the same variant may not.
  pair({512, false, true}, false);
  pair({512, true, true}, false);
  for (int pass = 0; pass != 2; ++pass) {
    const auto original = scan({0, false, true});
    EXPECT_EQ(stat(original, "cudfKvikioDecompressedSplitReads"), 0);
    EXPECT_EQ(stat(original, "cudfKvikioDecompressedSingleCopyChunks"), 0);
    EXPECT_GT(stat(original, "cudfKvikioDecompressedPatchedChunks"), 0);
    if (pass != 0) {
      EXPECT_EQ(stat(original, "cudfKvikioDecompressedStorageReads"), 0);
      EXPECT_EQ(stat(original, "cudfKvikioCacheMissBytes"), 0);
    }
  }
  // Only unpinned entries are evicted. Drop all task owners first.
  waitForAllTasksToBeDeleted();
  asyncDataCache_->clear();
  pair({257, true, true, true}, true);
}

// A sketch miss after the first query must build from a warmed split cache,
// even when the original decompressed form has never been published.
TEST_F(TableScanTest, kvikioHostCacheSingleCopySketchRebuild) {
  using cudf_velox::connector::hive::ParquetKeySketchCache;
  const auto data = makePageSplitLookupData();
  createDuckDbTable({data});
  const auto file = TempFilePath::create();
  const auto groups = writeParquet(
      file->getPath(),
      data,
      cudf::io::compression_type::ZSTD,
      false,
      cudf::io::statistics_freq::STATISTICS_ROWGROUP);
  ASSERT_EQ(groups, 3);
  std::vector<std::unique_ptr<cudf::io::datasource>> sources;
  sources.push_back(cudf::io::datasource::create(file->getPath()));
  const auto footers = cudf::io::read_parquet_footers(sources);
  ASSERT_EQ(footers.size(), 1);
  for (const auto& group : footers.front().row_groups) {
    ASSERT_EQ(group.columns.size(), 3);
    ASSERT_EQ(group.columns[0].meta_data.dictionary_page_offset, 0);
    ASSERT_GT(group.columns[1].meta_data.dictionary_page_offset, 0);
  }

  const auto splits = [&] { return makeCudfHiveConnectorSplits({file}); };
  const auto stat = [](const auto& task, const char* name) {
    return getTableScanRuntimeStat(task, name);
  };
  KeySketchScan scan;
  scan.pageSplit = PageSplitSettings{257, true, true};
  {
    const auto prime = scanThroughKvikioHostCache(
        tableScanNode(data->rowType()),
        splits(),
        true,
        "SELECT * FROM tmp",
        scan.pageSplit);
    ASSERT_EQ(
        stat(prime, "cudfKvikioDecompressedSingleCopyChunks"), 3 * groups);
    ASSERT_EQ(
        stat(prime, "cudfKvikioDecompressedPageSplitVerifiedChunks"),
        3 * groups);
  }

  auto& cache = ParquetKeySketchCache::instance();
  for (int pass = 0; pass != 2; ++pass) {
    SCOPED_TRACE(pass);
    if (pass != 0) {
      // Leave the data cache warm. Only the two key sketches should vanish.
      waitForKeySketchBuilds();
      ASSERT_EQ(cache.stats().numEntries, 2);
      cache.clear();
    }
    ASSERT_EQ(cache.stats().numEntries, 0);
    for (const auto* filter : {"id = 'clip-00010257'", "id_nulls = 's-1-42'"}) {
      SCOPED_TRACE(filter);
      const auto first = scanWithFilterAbove(splits(), filter, scan);
      waitForKeySketchBuilds();
      const auto warm = scanWithFilterAbove(splits(), filter, scan);
      EXPECT_EQ(stat(first, "cudfKeySketchBuildsRequested"), 1);
      EXPECT_EQ(stat(warm, "cudfKeySketchHits"), 1);
      EXPECT_EQ(stat(warm, "cudfKeySketchRowGroupsSkipped"), groups - 1);
      EXPECT_EQ(scanOutputRows(warm), 10'000);
      // Completion counters may land on either side of the async build.
      const auto sum = [&](const char* name) {
        return stat(first, name) + stat(warm, name);
      };
      EXPECT_EQ(sum("cudfKeySketchBuildsFinished"), 1);
      EXPECT_EQ(sum("cudfKeySketchBuildsFailed"), 0);
      EXPECT_EQ(sum("cudfKeySketchBuildDecompressedCacheChunks"), groups);
      EXPECT_EQ(sum("cudfKeySketchBuildSplitCacheChunks"), groups);
      EXPECT_EQ(sum("cudfKeySketchBuildStorageChunks"), 0);
      EXPECT_EQ(sum("cudfKvikioDecompressedStorageReads"), 0);
      EXPECT_EQ(sum("cudfKvikioCacheMissBytes"), 0);
      EXPECT_EQ(sum("cudfKvikioDecompressedPageSplitVerifyFailures"), 0);
      EXPECT_EQ(sum("cudfKvikioDecompressedPageSplitFallbacks"), 0);
      EXPECT_GT(stat(warm, "cudfKvikioDecompressedPageSplitHits"), 0);
    }
  }
}

// A chunk the transcoder does not rewrite keeps its read path: a file with V2
// data pages returns the same rows with the key on, every chunk is counted as
// refused, and its compressed bytes are cached as before.
TEST_F(TableScanTest, kvikioHostCacheDecompressedLeavesV2PagesCompressed) {
  constexpr vector_size_t kRows = 20'000;
  const auto data = makeDecompressedScanData(kRows);
  createDuckDbTable({data});
  const auto plan = tableScanNode(asRowType(data->type()));
  const auto file = TempFilePath::create();
  const auto numChunks = 5 *
      writeParquet(file->getPath(),
                   data,
                   cudf::io::compression_type::ZSTD,
                   true,
                   cudf::io::statistics_freq::STATISTICS_COLUMN);

  for (const auto warm : {false, true}) {
    SCOPED_TRACE(warm ? "warm" : "cold");
    const auto task = scanThroughKvikioHostCache(
        plan, makeCudfHiveConnectorSplits({file}), true);
    const auto counts = decompressedChunkCounts(task);
    EXPECT_EQ(counts.refused, numChunks);
    const auto numV2Chunks = getTableScanRuntimeStat(
        task, "cudfKvikioDecompressedRefusedDataPageV2");
    EXPECT_GT(numV2Chunks, 0);
    EXPECT_EQ(numV2Chunks + counts.uncompressed, numChunks);
    EXPECT_EQ(counts.patched, 0);
    EXPECT_EQ(counts.filled, 0);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfKvikioDecompressedReads"), 0);
    if (warm) {
      // The refusal is remembered or read from the footer: nothing is
      // fetched to decide again, and the compressed chunks are cache hits.
      EXPECT_EQ(getTableScanRuntimeStat(task, "cudfKvikioCacheMissBytes"), 0);
      EXPECT_GT(getTableScanRuntimeStat(task, "cudfKvikioCacheHitBytes"), 0);
    }
  }
}

// Row groups whose chunks are partly rewritten and partly left as they are:
// two columns are written uncompressed, so every pass of the reader holds
// chunks it is told are UNCOMPRESSED at offsets above the file next to
// chunks at their file offsets. This is also what a single refused chunk
// (no cache room, a V2 page) gives.
TEST_F(TableScanTest, kvikioHostCacheDecompressedMixedRowGroups) {
  constexpr vector_size_t kRows = 30'000;
  const auto data = makeDecompressedScanData(kRows);
  createDuckDbTable({data});
  const auto plan = tableScanNode(asRowType(data->type()));
  for (const auto statistics :
       {cudf::io::statistics_freq::STATISTICS_ROWGROUP,
        cudf::io::statistics_freq::STATISTICS_COLUMN}) {
    SCOPED_TRACE(static_cast<int>(statistics));
    const auto file = TempFilePath::create();
    // The double column and the plain string column stay uncompressed.
    const auto numRowGroups = writeParquet(
        file->getPath(),
        data,
        cudf::io::compression_type::ZSTD,
        false,
        statistics,
        {1, 3});
    ASSERT_GT(numRowGroups, 1);
    for (const auto warm : {false, true}) {
      SCOPED_TRACE(warm ? "warm" : "cold");
      const auto task = scanThroughKvikioHostCache(
          plan, makeCudfHiveConnectorSplits({file}), true);
      const auto counts = decompressedChunkCounts(task);
      // Both kinds of chunk in one row group: every row group holds the two
      // columns written uncompressed, so a rewritten chunk of another column
      // shares its row group with them. The writer decides per chunk whether
      // the other three columns compress, so only one such chunk is required.
      EXPECT_GE(counts.uncompressed, numRowGroups * 2);
      EXPECT_GT(counts.patched, 0);
      EXPECT_EQ(counts.patched + counts.uncompressed, numRowGroups * 5);
      EXPECT_EQ(counts.refused, counts.uncompressed);
      EXPECT_EQ(counts.filled, warm ? 0 : counts.patched);
      // A chunk that stays as it is lies between the chunks that are
      // filled, so most of them have a storage read of their own; a cold
      // scan makes at least one and never more than it fills chunks.
      const auto storageReads =
          getTableScanRuntimeStat(task, "cudfKvikioDecompressedStorageReads");
      EXPECT_EQ(storageReads > 0, !warm);
      EXPECT_LE(storageReads, counts.filled);
      // Only a chunk that stays as it is ends a run of chunks that share a
      // storage read: the chunks of the file lie back to back.
      EXPECT_LE(storageReads, counts.uncompressed + 1);
      // The uncompressed chunks come from the file's own cache entries.
      EXPECT_GT(
          getTableScanRuntimeStat(
              task,
              warm ? "cudfKvikioCacheHitBytes" : "cudfKvikioCacheMissBytes"),
          0);
    }
  }
}

// A file whose footer has a page index that the footer read did not parse (no
// string column): the reader would fetch the index itself and find the page
// locations of the compressed chunks, so the index is hidden from it and the
// pages are found by walking each chunk.
TEST_F(TableScanTest, kvikioHostCacheDecompressedWithUnparsedPageIndex) {
  constexpr vector_size_t kRows = 30'000;
  const auto data = makeRowVector(
      {"c0", "c1", "c2"},
      {makeFlatVector<int64_t>(kRows, [](auto row) { return row * 3; }),
       makeFlatVector<double>(kRows, [](auto row) { return row * 1.5; }),
       makeFlatVector<int64_t>(
           kRows,
           [](auto row) { return row % 100; },
           [](auto row) { return row % 7 == 0; })});
  createDuckDbTable({data});
  const auto plan = tableScanNode(asRowType(data->type()));
  const auto file = TempFilePath::create();
  const auto numChunks = 3 *
      writeParquet(file->getPath(),
                   data,
                   cudf::io::compression_type::ZSTD,
                   false,
                   cudf::io::statistics_freq::STATISTICS_COLUMN);

  scanThroughKvikioHostCache(plan, makeCudfHiveConnectorSplits({file}), false);
  for (const auto warm : {false, true}) {
    SCOPED_TRACE(warm ? "warm" : "cold");
    const auto task = scanThroughKvikioHostCache(
        plan, makeCudfHiveConnectorSplits({file}), true);
    const auto counts = decompressedChunkCounts(task);
    EXPECT_GT(counts.patched, 0);
    EXPECT_EQ(counts.patched + counts.uncompressed, numChunks);
    EXPECT_EQ(counts.refused, counts.uncompressed);
    EXPECT_EQ(counts.filled, warm ? 0 : counts.patched);
  }
}

// An uncompressed file has nothing to decompress, and the key changes nothing
// without the KvikIO host cache.
TEST_F(TableScanTest, kvikioHostCacheDecompressedDoesNotApply) {
  using cudf_velox::connector::hive::CudfHiveConfig;
  constexpr vector_size_t kRows = 20'000;
  const auto data = makeDecompressedScanData(kRows);
  createDuckDbTable({data});
  const auto plan = tableScanNode(asRowType(data->type()));

  const auto uncompressed = TempFilePath::create();
  const auto numChunks = 5 *
      writeParquet(uncompressed->getPath(),
                   data,
                   cudf::io::compression_type::NONE,
                   false,
                   cudf::io::statistics_freq::STATISTICS_ROWGROUP);
  auto task = scanThroughKvikioHostCache(
      plan, makeCudfHiveConnectorSplits({uncompressed}), true);
  EXPECT_EQ(
      getTableScanRuntimeStat(
          task, "cudfKvikioDecompressedRefusedUncompressed"),
      numChunks);
  EXPECT_EQ(
      getTableScanRuntimeStat(task, "cudfKvikioDecompressedPatchedChunks"), 0);

  const auto compressed = TempFilePath::create();
  writeParquet(
      compressed->getPath(),
      data,
      cudf::io::compression_type::ZSTD,
      false,
      cudf::io::statistics_freq::STATISTICS_ROWGROUP);
  // The key alone: the scan reads through BufferedInput (the default) or
  // through KvikIO without its host cache, and counts a split that the key
  // does not apply to.
  for (const auto useBufferedInput : {"true", "false"}) {
    SCOPED_TRACE(useBufferedInput);
    task = AssertQueryBuilder(plan, duckDbQueryRunner_)
               .connectorSessionProperty(
                   kCudfHiveConnectorId,
                   CudfHiveConfig::kUseBufferedInputSession,
                   useBufferedInput)
               .connectorSessionProperty(
                   kCudfHiveConnectorId,
                   CudfHiveConfig::kKvikioHostCacheDecompressedSession,
                   "true")
               .splits(makeCudfHiveConnectorSplits({compressed}))
               .assertResults("SELECT * FROM tmp");
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfKvikioDecompressedSkippedSplits"),
        1);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfKvikioDecompressedPatchedChunks"),
        0);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfKvikioDecompressedReads"), 0);
  }
}

// Patch 144: the footers of a table's files are read and decoded once per
// process. The first scan of the files misses the parsed-footer cache for
// each and fills it; the same scan run again finds every footer there, with
// splits prepared inline and by the preloader (whose data source hands its
// counters to the one that reads the split). A session that sets the cache
// size to 0 neither looks footers up nor adds any, and a cache too small for
// the table drops the least recently used footers.
TEST_F(TableScanTest, parsedFooterCache) {
  using cudf_velox::connector::hive::CudfHiveConfig;
  using cudf_velox::connector::hive::ParquetFooterCache;
  auto filePaths = makeFilePaths(6);
  auto vectors = makeVectors(6, 1'000);
  for (auto i = 0; i < vectors.size(); ++i) {
    writeToFile(filePaths[i]->getPath(), vectors[i]);
  }
  createDuckDbTable(vectors);
  const auto numFiles = static_cast<int64_t>(filePaths.size());
  auto plan = tableScanNode();
  auto& cache = ParquetFooterCache::instance();

  for (const auto preload : {0, 4}) {
    SCOPED_TRACE(fmt::format("{} preloaded splits per driver", preload));
    const auto scan = [&](uint64_t cacheBytes) {
      return AssertQueryBuilder(plan, duckDbQueryRunner_)
          .config(
              core::QueryConfig::kMaxSplitPreloadPerDriver,
              std::to_string(preload))
          .connectorSessionProperty(
              kCudfHiveConnectorId,
              CudfHiveConfig::kParsedFooterCacheBytesSession,
              std::to_string(cacheBytes))
          .splits(makeCudfHiveConnectorSplits(filePaths))
          .assertResults("SELECT * FROM tmp");
    };
    const auto hits = [](const std::shared_ptr<Task>& task) {
      return getTableScanRuntimeStat(task, "cudfScanFooterCacheHits");
    };
    const auto misses = [](const std::shared_ptr<Task>& task) {
      return getTableScanRuntimeStat(task, "cudfScanFooterCacheMisses");
    };
    const auto evictions = [](const std::shared_ptr<Task>& task) {
      return getTableScanRuntimeStat(task, "cudfScanFooterCacheEvictions");
    };
    constexpr uint64_t kAmpleBytes = 1ULL << 30;
    cache.clear();

    auto task = scan(kAmpleBytes);
    EXPECT_EQ(misses(task), numFiles);
    EXPECT_EQ(hits(task), 0);
    EXPECT_EQ(evictions(task), 0);
    EXPECT_EQ(cache.stats().numEntries, numFiles);
    const auto tableBytes = cache.stats().bytes;
    EXPECT_GT(tableBytes, 0);

    task = scan(kAmpleBytes);
    EXPECT_EQ(hits(task), numFiles);
    EXPECT_EQ(misses(task), 0);
    EXPECT_EQ(cache.stats().numEntries, numFiles);

    // Turned off for the session: the cache is neither read nor changed.
    task = scan(0);
    EXPECT_EQ(hits(task), 0);
    EXPECT_EQ(misses(task), 0);
    EXPECT_EQ(cache.stats().numEntries, numFiles);

    // Room for about half of the table's footers.
    cache.clear();
    task = scan(tableBytes / 2);
    EXPECT_EQ(misses(task), numFiles);
    EXPECT_EQ(hits(task), 0);
    EXPECT_GE(evictions(task), 1);
    EXPECT_LT(cache.stats().numEntries, numFiles);
    EXPECT_LE(cache.stats().bytes, tableBytes / 2);
  }
}

// Patch 127: the scan with the batched deferred-free fence on and table_scan
// in the scope list, the exempt frees poisoned (a missed ordering of an
// exempt free shows as wrong rows, not as a rare fault): the rows equal, the
// reader's per-chunk temporaries and the fetch buffers of a pass that begins
// and ends inside one next() skip the fence (exempt frees are counted; with
// cudf.hive.preload-column-chunks off, its default, every split's fetch
// starts inside next()), no free is classified as cross-stream, unwinding or
// suspended, nothing of these small files is released alone (R10), and
// without table_scan in the list nothing of the scan is exempt. Two arms:
// splits prepared by the preloader on an I/O thread (the reader adopts the
// driver's stream before its first next()) and splits prepared inline.
TEST_F(TableScanTest, preloadSplitsUnderScopedFence) {
  auto filePaths = makeFilePaths(10);
  auto vectors = makeVectors(10, 1'000);
  for (std::size_t i = 0; i < vectors.size(); ++i) {
    writeToFile(filePaths[i]->getPath(), vectors[i]);
  }
  createDuckDbTable(vectors);

  auto& config = CudfConfig::getInstance();
  const bool savedFence = config.deferredFreeFence;
  const bool savedScopes = config.deferredFreeFenceSameStreamScopes;
  const auto savedOperators = config.deferredFreeFenceScopeOperators;
  const bool savedPoison = config.deferredFreeFencePoisonOnFree;
  SCOPE_EXIT {
    unregisterCudf();
    config.deferredFreeFence = savedFence;
    config.deferredFreeFenceSameStreamScopes = savedScopes;
    config.deferredFreeFenceScopeOperators = savedOperators;
    config.deferredFreeFencePoisonOnFree = savedPoison;
    registerCudf();
  };
  // Scans the files under the fence with 'operators' scoped, the exempt frees
  // poisoned and 'preload' splits prepared ahead per driver, and returns the
  // scope counts of the run.
  const auto scan = [&](const std::string& operators,
                        const std::string& preload) {
    unregisterCudf();
    config.deferredFreeFence = true;
    config.deferredFreeFenceSameStreamScopes = true;
    config.deferredFreeFenceScopeOperators = operators;
    config.deferredFreeFencePoisonOnFree = true;
    registerCudf();
    const auto before = StreamFencedResource::processScopeCounters();
    auto plan = tableScanNode();
    auto task =
        AssertQueryBuilder(plan, duckDbQueryRunner_)
            .config(core::QueryConfig::kMaxSplitPreloadPerDriver, preload)
            .splits(makeCudfHiveConnectorSplits(filePaths))
            .assertResults("SELECT * FROM tmp");
    const auto after = StreamFencedResource::processScopeCounters();
    StreamFencedResource::ScopeCounters delta;
    delta.sameStreamFrees = after.sameStreamFrees - before.sameStreamFrees;
    delta.scopedAllocations =
        after.scopedAllocations - before.scopedAllocations;
    delta.escapedAllocations =
        after.escapedAllocations - before.escapedAllocations;
    delta.unwindFencedFrees =
        after.unwindFencedFrees - before.unwindFencedFrees;
    delta.scopeStreamMismatch =
        after.scopeStreamMismatch - before.scopeStreamMismatch;
    delta.suspendedFencedFrees =
        after.suspendedFencedFrees - before.suspendedFencedFrees;
    delta.inertScopes = after.inertScopes - before.inertScopes;
    delta.largeFreesReleasedAlone =
        after.largeFreesReleasedAlone - before.largeFreesReleasedAlone;
    return delta;
  };

  for (const std::string preload : {"10", "0"}) {
    SCOPED_TRACE(fmt::format("max split preload per driver {}", preload));
    const auto scoped = scan("filter_project,table_scan", preload);
    EXPECT_GT(scoped.sameStreamFrees, 0)
        << "no temporary of the GPU scan skipped the fence";
    EXPECT_GE(scoped.scopedAllocations, scoped.sameStreamFrees);
    EXPECT_EQ(scoped.scopeStreamMismatch, 0);
    EXPECT_EQ(scoped.unwindFencedFrees, 0);
    EXPECT_EQ(scoped.suspendedFencedFrees, 0);
    EXPECT_EQ(scoped.inertScopes, 0);
    EXPECT_EQ(scoped.largeFreesReleasedAlone, 0);

    const auto unscoped = scan("filter_project", preload);
    EXPECT_EQ(unscoped.sameStreamFrees, 0);
    EXPECT_EQ(unscoped.scopedAllocations, 0);
    EXPECT_EQ(unscoped.inertScopes, 0);
    EXPECT_EQ(unscoped.largeFreesReleasedAlone, 0);
  }
}

// A busy IO thread pool never runs the queued preload tasks, so every split is
// prepared inline by the driver that comes to read it.
TEST_F(TableScanTest, preloadingSplitClose) {
  auto filePaths = makeFilePaths(20);
  auto vectors = makeVectors(20, 100);
  for (auto i = 0; i < vectors.size(); ++i) {
    writeToFile(filePaths[i]->getPath(), vectors[i]);
  }
  createDuckDbTable(vectors);

  auto* ioExecutor = ioExecutor_.get();
  folly::Latch latch(ioExecutor->numThreads());
  std::vector<folly::Baton<>> batons(ioExecutor->numThreads());
  // Simulate a busy IO thread pool by blocking all its threads.
  for (auto& baton : batons) {
    ioExecutor->add([&]() {
      baton.wait();
      latch.count_down();
    });
  }

  ASSERT_EQ(Task::numRunningTasks(), 0);
  auto plan = tableScanNode();
  auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                  .config(core::QueryConfig::kMaxSplitPreloadPerDriver, "4")
                  .splits(makeCudfHiveConnectorSplits(filePaths))
                  .assertResults("SELECT * FROM tmp");

  auto planStats = toPlanStats(task->taskStats());
  EXPECT_GT(
      planStats.at(plan->id())
          .customStats.at(std::string(TableScan::kPreloadedSplits))
          .sum,
      1);

  task.reset();
  // Once all task references are cleared, all the tasks should be destroyed.
  ASSERT_EQ(Task::numRunningTasks(), 0);
  // Unblock the IO thread pool.
  for (auto& baton : batons) {
    baton.post();
  }
  latch.wait();
}

// A query that stops early leaves the splits the preloader has already prepared
// unread, so their readers are destroyed with a payload fetch outstanding.
TEST_F(TableScanTest, abandonPreloadedSplits) {
  auto filePaths = makeFilePaths(10);
  auto vectors = makeVectors(10, 1'000);
  for (auto i = 0; i < vectors.size(); ++i) {
    writeToFile(filePaths[i]->getPath(), vectors[i]);
  }
  createDuckDbTable(vectors);

  // Consume all but one IO threads so the preloader can post column chunk fetch
  // tasks queuing behind the blockers and stay pending. Driver reads complete
  // inline via work-stealing.
  auto* ioExecutor = ioExecutor_.get();
  const auto numBlocked = ioExecutor->numThreads() - 1;
  ASSERT_GE(numBlocked, 1);
  folly::Latch latch(numBlocked);
  std::vector<folly::Baton<>> batons(numBlocked);
  for (auto& baton : batons) {
    ioExecutor->add([&]() {
      baton.wait();
      latch.count_down();
    });
  }

  // The limit is reached partway into the second split, so the splits the
  // preloader prepared behind it are never read. Which rows are returned is
  // unspecified, so only the row count can be asserted.
  constexpr int32_t kLimit = 1'500;
  core::PlanNodeId scanNodeId;
  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .outputType(rowType_)
                  .tableHandle(makeTableHandle())
                  .endTableScan()
                  .capturePlanNodeId(scanNodeId)
                  .limit(0, kLimit, false)
                  .planNode();

  std::shared_ptr<Task> task;
  auto result = AssertQueryBuilder(plan)
                    .config(core::QueryConfig::kMaxSplitPreloadPerDriver, "8")
                    // Enable column chunk fetch during preload
                    .connectorSessionProperty(
                        kCudfHiveConnectorId,
                        cudf_velox::connector::hive::CudfHiveConfig::
                            kPreloadColumnChunksSession,
                        "true")
                    .splits(makeCudfHiveConnectorSplits(filePaths))
                    .copyResults(pool_.get(), task);
  EXPECT_EQ(result->size(), kLimit);

  // The first split is read before the preloader runs, so only the splits
  // after it are preloaded. The stat counts the preloaded splits that were
  // read, so it confirms preloading was on but cannot measure how many were
  // abandoned.
  auto planStats = toPlanStats(task->taskStats());
  const auto& customStats = planStats.at(scanNodeId).customStats;
  ASSERT_EQ(customStats.count(std::string(TableScan::kPreloadedSplits)), 1);
  EXPECT_GE(customStats.at(std::string(TableScan::kPreloadedSplits)).sum, 1);

  // Tear down while abandoned splits' payload fetches are still queued.
  task.reset();
  ASSERT_EQ(Task::numRunningTasks(), 0);

  // Unblock the IO thread pool.
  for (auto& baton : batons) {
    baton.post();
  }
  latch.wait();
}

// Patch 146: with cudf.hive.small-split-cpu-read the splits the footer shows
// to be small are read by the Velox reader and handed on as device batches.
// The rows are the ones the cuDF reader returns, every split is counted, none
// takes part in the chunk-read admission and none teaches the admission what
// a chunk of the table takes. The session switch puts the same splits back
// on the cuDF reader.
TEST_F(TableScanTest, smallSplitsAreReadByTheVeloxReader) {
  using cudf_velox::connector::hive::CudfHiveConfig;
  using cudf_velox::connector::hive::LearnedChunkBytes;
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto savedSlots = config.scanMaxConcurrentChunks;
  const auto savedBudget = config.scanMemoryBudgetFraction;
  config.scanMaxConcurrentChunks = 16;
  config.scanMemoryBudgetFraction = 0.3;
  SCOPE_EXIT {
    config.scanMaxConcurrentChunks = savedSlots;
    config.scanMemoryBudgetFraction = savedBudget;
    LearnedChunkBytes::instance().clearForTesting();
  };
  enableSmallSplitCpuRead();

  constexpr int32_t kFiles = 12;
  constexpr int32_t kRows = 1'000;
  // Rows of a file with c3 = 5: 5, 18, ..., 993.
  constexpr int32_t kKeptRowsPerFile = 77;
  const auto rowType =
      ROW({{"c0", BIGINT()},
           {"c1", VARCHAR()},
           {"c2", DOUBLE()},
           {"c3", BIGINT()}});
  auto filePaths = makeFilePaths(kFiles);
  std::vector<RowVectorPtr> vectors;
  for (int32_t file = 0; file < kFiles; ++file) {
    vectors.push_back(makeRowVector(
        {"c0", "c1", "c2", "c3"},
        {makeFlatVector<int64_t>(
             kRows, [file](auto row) { return file * kRows + row; }),
         makeFlatVector<std::string>(
             kRows,
             [file](auto row) { return fmt::format("f{}r{}", file, row); }),
         makeFlatVector<double>(
             kRows, [](auto row) { return row * 0.5; }, nullEvery(7)),
         // Every value in every file, so that no row group is pruned.
         makeFlatVector<int64_t>(kRows, [](auto row) { return row % 13; })}));
    writeToFile(filePaths[file]->getPath(), vectors.back());
  }
  createDuckDbTable(vectors);

  common::SubfieldFilters subfieldFilters =
      common::test::SubfieldFiltersBuilder()
          .add("c3", std::make_unique<common::BigintRange>(5, 5, false))
          .build();
  const auto plan =
      PlanBuilder()
          .startTableScan()
          .outputType(
              ROW({{"c1", VARCHAR()}, {"c2", DOUBLE()}, {"c0", BIGINT()}}))
          .tableHandle(
              makeTableHandle(
                  "parquet_table",
                  rowType,
                  std::move(subfieldFilters),
                  nullptr))
          .assignments(HiveConnectorTestBase::allRegularColumns(rowType))
          .endTableScan()
          .planNode();
  const std::string sql = "SELECT c1, c2, c0 FROM tmp WHERE c3 = 5";
  const auto& filePath = filePaths.front()->getPath();
  const auto tableDirectory = filePath.substr(0, filePath.rfind('/'));

  {
    SCOPED_TRACE("Velox reader");
    LearnedChunkBytes::instance().clearForTesting();
    const auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                          .splits(makeCudfHiveConnectorSplits(filePaths))
                          .assertResults(sql);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadSplits"), kFiles);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanCpuReadRows"),
        kFiles * kKeptRowsPerFile);
    // One device batch per split: no split reaches the rows of a batch.
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadBatches"), kFiles);
    EXPECT_GT(getTableScanRuntimeStat(task, "cudfScanCpuReadConvertNanos"), 0);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanFooterOnlySplits"), 0);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadRefusedSplits"), 0);
    for (const auto* name :
         {"cudfScanExclusiveChunkReads",
          "cudfScanSmallReads",
          "cudfScanSlotWaits",
          "cudfScanMemoryWaits",
          "cudfScanReserveBytesSum",
          "cudfScanLearnedReservations",
          "cudfScanPeakMeasuredReads",
          "cudfScanChunkBytesMax",
          "cudfScanSharedResultPublished"}) {
      EXPECT_EQ(getTableScanRuntimeStat(task, name), 0) << name;
    }
    for (const auto* name : {"c0", "c1", "c2", "c3"}) {
      EXPECT_EQ(
          LearnedChunkBytes::instance().observations(tableDirectory, name), 0)
          << name;
    }
  }

  {
    SCOPED_TRACE("cuDF reader");
    const auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                          .connectorSessionProperty(
                              kCudfHiveConnectorId,
                              CudfHiveConfig::kSmallSplitCpuReadSession,
                              "false")
                          .splits(makeCudfHiveConnectorSplits(filePaths))
                          .assertResults(sql);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadSplits"), 0);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadBatches"), 0);
    EXPECT_GT(getTableScanRuntimeStat(task, "cudfScanChunkBytesMax"), 0);
    EXPECT_GT(
        LearnedChunkBytes::instance().observations(tableDirectory, "c0"), 0);
  }
}

// Patch 161: a small split that the scan prepares ahead of its driver is read
// by the thread that prepares it, and its rows reach the driver with the
// prepared split. With the switch off the driver reads every row itself.
TEST_F(TableScanTest, smallSplitsAreReadAheadWithTheirSplit) {
  using cudf_velox::connector::hive::CudfHiveConfig;
  using cudf_velox::connector::hive::LearnedChunkBytes;
  SCOPE_EXIT {
    LearnedChunkBytes::instance().clearForTesting();
  };
  enableSmallSplitCpuRead();

  constexpr int32_t kFiles = 24;
  constexpr int32_t kRows = 1'000;
  // Rows of a file with c3 = 5: 5, 18, ..., 993.
  constexpr int32_t kKeptRowsPerFile = 77;
  const auto rowType =
      ROW({{"c0", BIGINT()},
           {"c1", VARCHAR()},
           {"c2", DOUBLE()},
           {"c3", BIGINT()}});
  auto filePaths = makeFilePaths(kFiles);
  std::vector<RowVectorPtr> vectors;
  for (int32_t file = 0; file < kFiles; ++file) {
    vectors.push_back(makeRowVector(
        {"c0", "c1", "c2", "c3"},
        {makeFlatVector<int64_t>(
             kRows, [file](auto row) { return file * kRows + row; }),
         makeFlatVector<std::string>(
             kRows,
             [file](auto row) { return fmt::format("f{}r{}", file, row); }),
         makeFlatVector<double>(
             kRows, [](auto row) { return row * 0.5; }, nullEvery(7)),
         makeFlatVector<int64_t>(kRows, [](auto row) { return row % 13; })}));
    writeToFile(filePaths[file]->getPath(), vectors.back());
  }
  createDuckDbTable(vectors);

  common::SubfieldFilters subfieldFilters =
      common::test::SubfieldFiltersBuilder()
          .add("c3", std::make_unique<common::BigintRange>(5, 5, false))
          .build();
  const auto plan =
      PlanBuilder()
          .startTableScan()
          .outputType(
              ROW({{"c1", VARCHAR()}, {"c2", DOUBLE()}, {"c0", BIGINT()}}))
          .tableHandle(
              makeTableHandle(
                  "parquet_table",
                  rowType,
                  std::move(subfieldFilters),
                  nullptr))
          .assignments(HiveConnectorTestBase::allRegularColumns(rowType))
          .endTableScan()
          .planNode();
  const std::string sql = "SELECT c1, c2, c0 FROM tmp WHERE c3 = 5";

  {
    SCOPED_TRACE("Read ahead");
    const auto task =
        AssertQueryBuilder(plan, duckDbQueryRunner_)
            .config(core::QueryConfig::kMaxSplitPreloadPerDriver, "4")
            .connectorSessionProperty(
                kCudfHiveConnectorId,
                CudfHiveConfig::kSmallSplitCpuReadPreloadRowsSession,
                "true")
            .splits(makeCudfHiveConnectorSplits(filePaths))
            .assertResults(sql);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadSplits"), kFiles);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanCpuReadRows"),
        kFiles * kKeptRowsPerFile);
    const auto numPreloadedSplits =
        getTableScanRuntimeStat(task, "cudfScanCpuReadPreloadedSplits");
    EXPECT_GT(numPreloadedSplits, 0);
    EXPECT_LE(numPreloadedSplits, kFiles);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanCpuReadPreloadedRows"),
        numPreloadedSplits * kKeptRowsPerFile);
  }

  {
    SCOPED_TRACE("Off, the default");
    const auto task =
        AssertQueryBuilder(plan, duckDbQueryRunner_)
            .config(core::QueryConfig::kMaxSplitPreloadPerDriver, "4")
            .splits(makeCudfHiveConnectorSplits(filePaths))
            .assertResults(sql);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadSplits"), kFiles);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanCpuReadRows"),
        kFiles * kKeptRowsPerFile);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanCpuReadPreloadedSplits"), 0);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadPreloadedRows"), 0);
  }
}

// Patch 146: a split read by the Velox reader returns what the cuDF reader
// returns for it, for every scalar type the two are taken to read alike: the
// same scan run with the session switch on and off gives equal rows.
TEST_F(TableScanTest, smallSplitsReturnTheCudfReadersRows) {
  using cudf_velox::connector::hive::CudfHiveConfig;
  enableSmallSplitCpuRead();

  constexpr vector_size_t kRows = 2'000;
  const auto rowType =
      ROW({{"tiny", TINYINT()},
           {"small", SMALLINT()},
           {"int", INTEGER()},
           {"big", BIGINT()},
           {"real", REAL()},
           {"dbl", DOUBLE()},
           {"bool", BOOLEAN()},
           {"str", VARCHAR()},
           {"day", DATE()},
           {"ts", TIMESTAMP()}});
  const auto vector = makeRowVector(
      rowType->names(),
      {makeFlatVector<int8_t>(
           kRows, [](auto row) { return row % 100 - 50; }, nullEvery(11)),
       makeFlatVector<int16_t>(
           kRows, [](auto row) { return row * 7 - 5'000; }, nullEvery(13)),
       makeFlatVector<int32_t>(
           kRows,
           [](auto row) { return row * 1'000 - 500'000; },
           nullEvery(17)),
       makeFlatVector<int64_t>(
           kRows,
           [](auto row) { return row * 1'000'000'007LL - 9'000'000'000LL; },
           nullEvery(19)),
       makeFlatVector<float>(
           kRows, [](auto row) { return row * 0.25f - 100; }, nullEvery(23)),
       makeFlatVector<double>(
           kRows, [](auto row) { return row * 1e-3 - 1; }, nullEvery(29)),
       makeFlatVector<bool>(
           kRows, [](auto row) { return row % 3 == 0; }, nullEvery(31)),
       makeFlatVector<std::string>(
           kRows,
           [](auto row) { return std::string(row % 40, 'a' + row % 26); },
           nullEvery(37)),
       makeFlatVector<int32_t>(
           kRows, [](auto row) { return 19'000 + row; }, nullEvery(41), DATE()),
       // Before and after the epoch, to the millisecond.
       makeFlatVector<Timestamp>(
           kRows,
           [](auto row) {
             return Timestamp(
                 row * 86'400 - 1'000'000, (row % 1'000) * 1'000'000);
           },
           nullEvery(43))});
  const auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vector);

  const auto plan =
      PlanBuilder()
          .startTableScan()
          .outputType(rowType)
          .tableHandle(makeTableHandle("parquet_table", rowType))
          .assignments(HiveConnectorTestBase::allRegularColumns(rowType))
          .endTableScan()
          .planNode();
  const auto run = [&](bool cpuRead) {
    std::shared_ptr<Task> task;
    auto result = AssertQueryBuilder(plan)
                      .connectorSessionProperty(
                          kCudfHiveConnectorId,
                          CudfHiveConfig::kSmallSplitCpuReadSession,
                          cpuRead ? "true" : "false")
                      .splits(makeCudfHiveConnectorSplits({filePath}))
                      .copyResults(pool_.get(), task);
    return std::make_pair(std::move(result), std::move(task));
  };
  const auto [cudfRows, cudfTask] = run(false);
  const auto [veloxRows, veloxTask] = run(true);
  EXPECT_EQ(getTableScanRuntimeStat(cudfTask, "cudfScanCpuReadSplits"), 0);
  EXPECT_EQ(getTableScanRuntimeStat(veloxTask, "cudfScanCpuReadSplits"), 1);
  EXPECT_EQ(getTableScanRuntimeStat(veloxTask, "cudfScanCpuReadRows"), kRows);
  ASSERT_EQ(cudfRows->size(), kRows);
  facebook::velox::test::assertEqualVectors(cudfRows, veloxRows);
}

// Patch 146: one scan reads its small splits with the Velox reader and its
// large one with the cuDF reader, with the splits prepared on the driver
// thread or by the preloader, and an operator downstream takes the batches of
// both. The row bound and the byte bound each decide what small is.
TEST_F(TableScanTest, smallAndLargeSplitsShareAScan) {
  using cudf_velox::connector::hive::CudfHiveConfig;
  enableSmallSplitCpuRead();

  constexpr int32_t kSmallFiles = 5;
  constexpr int32_t kSmallRows = 500;
  constexpr int32_t kLargeRows = 20'000;
  const auto rowType =
      ROW({{"c0", BIGINT()}, {"c1", VARCHAR()}, {"c2", INTEGER()}});
  const auto makeFile = [&](int32_t file, int32_t numRows) {
    return makeRowVector(
        {"c0", "c1", "c2"},
        {makeFlatVector<int64_t>(
             numRows, [file](auto row) { return file * 100'000 + row; }),
         makeFlatVector<std::string>(
             numRows,
             [file](auto row) { return fmt::format("f{}r{}", file, row); },
             nullEvery(11)),
         makeFlatVector<int32_t>(numRows, [](auto row) { return row % 7; })});
  };
  auto filePaths = makeFilePaths(kSmallFiles + 1);
  std::vector<RowVectorPtr> vectors;
  for (int32_t file = 0; file <= kSmallFiles; ++file) {
    // The large file sits between the small ones.
    vectors.push_back(makeFile(file, file == 2 ? kLargeRows : kSmallRows));
    writeToFile(filePaths[file]->getPath(), vectors.back());
  }
  createDuckDbTable(vectors);

  const auto scan = [&](bool aggregate) {
    PlanBuilder builder;
    builder.startTableScan()
        .outputType(rowType)
        .tableHandle(makeTableHandle("parquet_table", rowType))
        .assignments(HiveConnectorTestBase::allRegularColumns(rowType))
        .endTableScan();
    if (aggregate) {
      builder.singleAggregation({"c2"}, {"count(1)", "sum(c0)"});
    }
    return builder.planNode();
  };
  // Between the rows of a small file and those of the large one.
  const std::string maxRows = "2000";

  {
    SCOPED_TRACE("splits prepared on the driver thread");
    const auto task =
        AssertQueryBuilder(scan(false), duckDbQueryRunner_)
            .connectorSessionProperty(
                kCudfHiveConnectorId,
                CudfHiveConfig::kSmallSplitMaxRowsSession,
                maxRows)
            .config(core::QueryConfig::kMaxSplitPreloadPerDriver, "0")
            .splits(makeCudfHiveConnectorSplits(filePaths))
            .assertResults("SELECT * FROM tmp");
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanCpuReadSplits"), kSmallFiles);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanCpuReadRows"),
        kSmallFiles * kSmallRows);
    // The large split went through the cuDF reader.
    EXPECT_GT(getTableScanRuntimeStat(task, "cudfScanChunkBytesMax"), 0);
  }

  {
    SCOPED_TRACE("splits prepared by the preloader");
    const auto plan = scan(false);
    const auto task =
        AssertQueryBuilder(plan, duckDbQueryRunner_)
            .connectorSessionProperty(
                kCudfHiveConnectorId,
                CudfHiveConfig::kSmallSplitMaxRowsSession,
                maxRows)
            .config(core::QueryConfig::kMaxSplitPreloadPerDriver, "4")
            .splits(makeCudfHiveConnectorSplits(filePaths))
            .assertResults("SELECT * FROM tmp");
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanCpuReadSplits"), kSmallFiles);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanCpuReadRows"),
        kSmallFiles * kSmallRows);
    EXPECT_GT(getTableScanRuntimeStat(task, "cudfScanChunkBytesMax"), 0);
    const auto planStats = toPlanStats(task->taskStats());
    const auto& customStats = planStats.at(plan->id()).customStats;
    ASSERT_EQ(customStats.count(std::string(TableScan::kPreloadedSplits)), 1);
    EXPECT_GE(customStats.at(std::string(TableScan::kPreloadedSplits)).sum, 1);
  }

  {
    SCOPED_TRACE("an aggregation over the batches of both readers");
    const auto task =
        AssertQueryBuilder(scan(true), duckDbQueryRunner_)
            .connectorSessionProperty(
                kCudfHiveConnectorId,
                CudfHiveConfig::kSmallSplitMaxRowsSession,
                maxRows)
            .splits(makeCudfHiveConnectorSplits(filePaths))
            .assertResults("SELECT c2, count(1), sum(c0) FROM tmp GROUP BY c2");
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanCpuReadSplits"), kSmallFiles);
  }

  {
    SCOPED_TRACE("no split within the byte bound");
    const auto task =
        AssertQueryBuilder(scan(false), duckDbQueryRunner_)
            .connectorSessionProperty(
                kCudfHiveConnectorId,
                CudfHiveConfig::kSmallSplitMaxBytesSession,
                "1")
            .splits(makeCudfHiveConnectorSplits(filePaths))
            .assertResults("SELECT * FROM tmp");
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadSplits"), 0);
  }
}

// Patch 146: the Velox reader fills the partition key columns of the splits
// it reads wherever the output puts them, and a split a partition key filter
// rejects is opened by neither reader. The file has as many columns as the
// scans output file columns, so every key in the output puts a column past
// that count: a file column there would read as NULL from the Velox Parquet
// reader, which the data source keeps from happening.
TEST_F(TableScanTest, smallSplitsWithPartitionKeys) {
  enableSmallSplitCpuRead();

  constexpr int32_t kFiles = 4;
  constexpr int32_t kRows = 300;
  const auto fileType = ROW({{"c0", BIGINT()}, {"c1", DOUBLE()}});
  auto filePaths = makeFilePaths(kFiles);
  // The table as DuckDB sees it: the file columns and the keys.
  std::vector<RowVectorPtr> tableVectors;
  // A split is consumed by the task it is added to, so each scan gets fresh
  // ones.
  const auto makeSplits = [&]() {
    std::vector<std::shared_ptr<facebook::velox::connector::ConnectorSplit>>
        splits;
    for (int32_t file = 0; file < kFiles; ++file) {
      splits.push_back(makePartitionedSplit(
          filePaths[file]->getPath(),
          {{"pkey", std::to_string(file + 1)},
           {"region", file % 2 == 0 ? std::optional<std::string>("east")
                                    : std::nullopt}}));
    }
    return splits;
  };
  for (int32_t file = 0; file < kFiles; ++file) {
    auto c0 = makeFlatVector<int64_t>(
        kRows, [file](auto row) { return file * 1'000 + row; });
    auto c1 = makeFlatVector<double>(
        kRows, [](auto row) { return row * 1.5; }, nullEvery(5));
    writeToFile(
        filePaths[file]->getPath(), makeRowVector({"c0", "c1"}, {c0, c1}));
    tableVectors.push_back(makeRowVector(
        {"c0", "c1", "pkey", "region"},
        {c0,
         c1,
         makeFlatVector<int64_t>(kRows, [file](auto) { return file + 1; }),
         makeFlatVector<std::string>(
             kRows,
             [](auto) { return std::string("east"); },
             [file](auto) { return file % 2 != 0; })}));
  }
  createDuckDbTable(tableVectors);

  const facebook::velox::connector::ColumnHandleMap assignments = {
      {"pkey", HiveConnectorTestBase::partitionKey("pkey", BIGINT())},
      {"region", HiveConnectorTestBase::partitionKey("region", VARCHAR())},
      {"c0", HiveConnectorTestBase::regularColumn("c0", BIGINT())},
      {"c1", HiveConnectorTestBase::regularColumn("c1", DOUBLE())}};
  const auto outputType =
      ROW({{"c0", BIGINT()},
           {"pkey", BIGINT()},
           {"c1", DOUBLE()},
           {"region", VARCHAR()}});

  {
    SCOPED_TRACE("every partition");
    const auto task =
        AssertQueryBuilder(
            PlanBuilder(pool_.get())
                .startTableScan()
                .outputType(outputType)
                .tableHandle(makeTableHandle("parquet_table", fileType))
                .assignments(assignments)
                .endTableScan()
                .planNode(),
            duckDbQueryRunner_)
            .splits(makeSplits())
            .assertResults("SELECT c0, pkey, c1, region FROM tmp");
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadSplits"), kFiles);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanCpuReadRows"), kFiles * kRows);
  }

  {
    SCOPED_TRACE("a filter on the key and one on a file column");
    const auto task =
        AssertQueryBuilder(
            PlanBuilder(pool_.get())
                .startTableScan()
                .outputType(outputType)
                .tableHandle(
                    makeTableHandle(
                        "parquet_table",
                        fileType,
                        common::test::SubfieldFiltersBuilder()
                            .add(
                                "pkey",
                                std::make_unique<common::BigintRange>(
                                    2, 3, false))
                            .add(
                                "c0",
                                std::make_unique<common::BigintRange>(
                                    1'000, 2'009, false))
                            .build()))
                .assignments(assignments)
                .endTableScan()
                .planNode(),
            duckDbQueryRunner_)
            .splits(makeSplits())
            .assertResults(
                "SELECT c0, pkey, c1, region FROM tmp "
                "WHERE pkey BETWEEN 2 AND 3 AND c0 BETWEEN 1000 AND 2009");
    // The splits of the keys 1 and 4 are skipped before any footer is read.
    EXPECT_EQ(getTableScanRuntimeStat(task, "skippedSplits"), 2);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadSplits"), 2);
    // Every row of the key 2 and the first ten of the key 3.
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanCpuReadRows"), kRows + 10);
  }

  {
    // The Velox reader is asked for the file columns ahead of the keys and
    // the batch is put back in the order of the scan, whatever that is.
    SCOPED_TRACE("keys ahead of the file columns");
    const auto task =
        AssertQueryBuilder(
            PlanBuilder(pool_.get())
                .startTableScan()
                .outputType(
                    ROW({{"region", VARCHAR()},
                         {"c1", DOUBLE()},
                         {"pkey", BIGINT()},
                         {"c0", BIGINT()}}))
                .tableHandle(makeTableHandle("parquet_table", fileType))
                .assignments(assignments)
                .endTableScan()
                .planNode(),
            duckDbQueryRunner_)
            .splits(makeSplits())
            .assertResults("SELECT region, c1, pkey, c0 FROM tmp");
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadSplits"), kFiles);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanCpuReadRows"), kFiles * kRows);
  }

  {
    SCOPED_TRACE("the keys alone, with a filter on a file column");
    const auto task =
        AssertQueryBuilder(
            PlanBuilder(pool_.get())
                .startTableScan()
                .outputType(ROW({{"pkey", BIGINT()}, {"region", VARCHAR()}}))
                .tableHandle(
                    makeTableHandle(
                        "parquet_table",
                        fileType,
                        common::test::SubfieldFiltersBuilder()
                            .add(
                                "c0",
                                std::make_unique<common::BigintRange>(
                                    1'000, 2'009, false))
                            .build()))
                .assignments(assignments)
                .endTableScan()
                .planNode(),
            duckDbQueryRunner_)
            .splits(makeSplits())
            .assertResults(
                "SELECT pkey, region FROM tmp WHERE c0 BETWEEN 1000 AND 2009");
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanCpuReadRows"), kRows + 10);
  }

  // The remaining filter of the scans below, parsed against a table schema
  // that lists the key it names: every row of the keys 1 and 3 ('east'), none
  // of the key 2 and the rows 101 and up of the key 4.
  const auto filterColumns =
      ROW({{"c0", BIGINT()}, {"c1", DOUBLE()}, {"region", VARCHAR()}});
  const std::string remainingFilter = "region = 'east' OR c0 > 3100";

  {
    SCOPED_TRACE("a remaining filter over a key and an output column");
    const auto task =
        AssertQueryBuilder(
            PlanBuilder(pool_.get())
                .startTableScan()
                .connectorId(kCudfHiveConnectorId)
                .outputType(ROW({{"region", VARCHAR()}, {"c0", BIGINT()}}))
                .dataColumns(filterColumns)
                .assignments(assignments)
                .remainingFilter(remainingFilter)
                .endTableScan()
                .planNode(),
            duckDbQueryRunner_)
            .splits(makeSplits())
            .assertResults(
                "SELECT region, c0 FROM tmp "
                "WHERE region = 'east' OR c0 > 3100");
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadSplits"), kFiles);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanCpuReadRows"), 2 * kRows + 199);
  }

  {
    // The Velox data source reads a column of its remaining filter that the
    // scan does not output after the output columns and the keys. Its Parquet
    // reader, mapping by position, takes a column that far out for one the
    // file lacks: the filter would see c0 as NULL and drop the rows of the
    // key 4. Such a split keeps the cuDF reader.
    SCOPED_TRACE("a remaining filter over a file column that is not output");
    const auto task =
        AssertQueryBuilder(
            PlanBuilder(pool_.get())
                .startTableScan()
                .connectorId(kCudfHiveConnectorId)
                .outputType(ROW("c1", DOUBLE()))
                .dataColumns(filterColumns)
                .assignments(assignments)
                .remainingFilter(remainingFilter)
                .endTableScan()
                .planNode(),
            duckDbQueryRunner_)
            .splits(makeSplits())
            .assertResults(
                "SELECT c1 FROM tmp WHERE region = 'east' OR c0 > 3100");
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadSplits"), 0);
    EXPECT_GT(getTableScanRuntimeStat(task, "cudfScanChunkBytesMax"), 0);
  }
}

// Patch 146: a split without a row group to read ends with its footer: no
// row group of the file starts in its byte range, or the statistics rule out
// every one that does. It gets no reader of either kind.
TEST_F(TableScanTest, splitsWithoutRowGroupsEndWithTheirFooter) {
  enableSmallSplitCpuRead();

  constexpr int32_t kFiles = 6;
  constexpr int32_t kRows = 1'000;
  const auto rowType = ROW({{"c0", BIGINT()}, {"c1", VARCHAR()}});
  auto filePaths = makeFilePaths(kFiles);
  std::vector<RowVectorPtr> vectors;
  for (int32_t file = 0; file < kFiles; ++file) {
    vectors.push_back(makeRowVector(
        {"c0", "c1"},
        {makeFlatVector<int64_t>(
             kRows, [file](auto row) { return file * kRows + row; }),
         makeFlatVector<std::string>(kRows, [](auto row) {
           return fmt::format("r{}", row);
         })}));
    writeToFile(filePaths[file]->getPath(), vectors.back());
  }
  createDuckDbTable(vectors);

  const auto scan = [&](common::SubfieldFilters subfieldFilters) {
    return PlanBuilder()
        .startTableScan()
        .outputType(rowType)
        .tableHandle(
            makeTableHandle(
                "parquet_table", rowType, std::move(subfieldFilters), nullptr))
        .assignments(HiveConnectorTestBase::allRegularColumns(rowType))
        .endTableScan()
        .planNode();
  };

  {
    SCOPED_TRACE("byte ranges without a row group");
    constexpr uint32_t kSplits = 4;
    std::vector<std::shared_ptr<facebook::velox::connector::ConnectorSplit>>
        splits;
    for (const auto& split :
         makeCudfHiveConnectorSplits(filePaths.front()->getPath(), kSplits)) {
      splits.push_back(split);
    }
    const auto task = AssertQueryBuilder(scan({}), duckDbQueryRunner_)
                          .splits(splits)
                          .assertResults("SELECT * FROM tmp WHERE c0 < 1000");
    // The file's one row group starts in the first range.
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadSplits"), 1);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanFooterOnlySplits"), kSplits - 1);
  }

  {
    SCOPED_TRACE("row groups the statistics rule out");
    const auto task =
        AssertQueryBuilder(
            scan(
                common::test::SubfieldFiltersBuilder()
                    .add(
                        "c0",
                        std::make_unique<common::BigintRange>(
                            2'500, 2'599, false))
                    .build()),
            duckDbQueryRunner_)
            .splits(makeCudfHiveConnectorSplits(filePaths))
            .assertResults(
                "SELECT * FROM tmp WHERE c0 BETWEEN 2500 AND 2599");
    // Only the third file holds the range.
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadSplits"), 1);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadRows"), 100);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanFooterOnlySplits"), kFiles - 1);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanExclusiveChunkReads"), 0);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanReserveBytesSum"), 0);
  }
}

// Patch 146: a scan with a column whose values the two readers are not known
// to return alike (a nested type here) keeps every split on the cuDF reader.
TEST_F(TableScanTest, nestedColumnsKeepTheCudfReader) {
  enableSmallSplitCpuRead();

  const auto rowType = ROW({{"c0", BIGINT()}, {"a", ARRAY(BIGINT())}});
  const auto vector = makeRowVector(
      {"c0", "a"},
      {makeFlatVector<int64_t>({1, 2, 3}),
       makeArrayVector<int64_t>({{1, 2}, {}, {3, 4, 5}})});
  const auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vector);

  const auto task =
      AssertQueryBuilder(
          PlanBuilder()
              .startTableScan()
              .outputType(rowType)
              .tableHandle(makeTableHandle("parquet_table", rowType))
              .assignments(HiveConnectorTestBase::allRegularColumns(rowType))
              .endTableScan()
              .planNode())
          .splits(makeCudfHiveConnectorSplits({filePath}))
          .assertResults(vector);
  EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadSplits"), 0);
  EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanFooterOnlySplits"), 0);
}

// Patch 146: the cuDF reader applies no dynamic filter, so a data source that
// may read splits with the Velox reader hands the filter to that reader and
// reads every later split with it, whatever its size. No operator pushes a
// filter into a cuDF scan today (the cuDF connectors answer
// canAddDynamicFilter() with false and CudfToVelox passes none through), so
// the filter a join would push down is given to the data source the way
// TableScan gives it. A data source that reads no split with the Velox reader
// refuses the filter as before.
TEST_F(TableScanTest, dynamicFilterGoesToTheVeloxReader) {
  using cudf_velox::connector::hive::CudfHiveConfig;
  constexpr int32_t kFiles = 3;
  constexpr int32_t kRows = 1'000;
  const auto rowType = ROW({{"c0", BIGINT()}, {"c1", VARCHAR()}});
  auto filePaths = makeFilePaths(kFiles);
  for (int32_t file = 0; file < kFiles; ++file) {
    writeToFile(
        filePaths[file]->getPath(),
        makeRowVector(
            {"c0", "c1"},
            {makeFlatVector<int64_t>(
                 kRows, [file](auto row) { return file * kRows + row; }),
             makeFlatVector<std::string>(kRows, [file](auto row) {
               return fmt::format("f{}r{}", file, row);
             })}));
  }

  const auto queryCtx = core::QueryCtx::create();
  const auto sessionProperties = std::make_shared<config::ConfigBase>(
      std::unordered_map<std::string, std::string>{});
  const auto makeDataSource = [&](ConnectorQueryCtx* connectorQueryCtx) {
    return ConnectorRegistry::tryGet(kCudfHiveConnectorId)
        ->createDataSource(
            rowType,
            makeTableHandle("parquet_table", rowType),
            HiveConnectorTestBase::allRegularColumns(rowType),
            connectorQueryCtx);
  };
  const auto makeConnectorQueryCtx = [&]() {
    return ConnectorQueryCtx::Builder()
        .operatorPool(pool_.get())
        .connectorPool(pool_.get())
        .sessionProperties(sessionProperties.get())
        .expressionEvaluator(
            std::make_unique<facebook::velox::exec::SimpleExpressionEvaluator>(
                queryCtx.get(), pool_.get()))
        .queryId("dynamicFilterGoesToTheVeloxReader")
        .taskId("dynamicFilterGoesToTheVeloxReader")
        .planNodeId("scan")
        .build();
  };
  // What a join whose build side holds the keys 1,100 to 1,199 pushes down.
  const std::shared_ptr<common::Filter> filter =
      std::make_shared<common::BigintRange>(1'100, 1'199, false);

  {
    SCOPED_TRACE("Velox reader");
    // Splits of 1,000 rows are not small: the filter alone sends them to the
    // Velox reader.
    enableSmallSplitCpuRead({{CudfHiveConfig::kSmallSplitMaxRows, "10"}});
    const auto connectorQueryCtx = makeConnectorQueryCtx();
    auto dataSource = makeDataSource(connectorQueryCtx.get());
    dataSource->addDynamicFilter(0, filter);

    std::vector<RowVectorPtr> batches;
    for (const auto& filePath : filePaths) {
      dataSource->addSplit(makeCudfHiveConnectorSplit(filePath->getPath()));
      for (;;) {
        ContinueFuture future = ContinueFuture::makeEmpty();
        auto batch = dataSource->next(1'000, future);
        ASSERT_TRUE(batch.has_value());
        if (batch.value() == nullptr) {
          break;
        }
        const auto cudfVector =
            std::dynamic_pointer_cast<cudf_velox::CudfVector>(batch.value());
        ASSERT_NE(cudfVector, nullptr);
        auto rows = cudf_velox::with_arrow::toVeloxColumn(
            cudfVector->getTableView(),
            pool_.get(),
            rowType,
            cudfVector->stream(),
            cudf_velox::get_output_mr());
        cudfVector->stream().sync();
        batches.push_back(std::move(rows));
      }
    }
    const auto expected = makeRowVector(
        {"c0", "c1"},
        {makeFlatVector<int64_t>(100, [](auto row) { return 1'100 + row; }),
         makeFlatVector<std::string>(100, [](auto row) {
           return fmt::format("f1r{}", 100 + row);
         })});
    ASSERT_EQ(batches.size(), 1);
    facebook::velox::test::assertEqualVectors(expected, batches.front());
    const auto stats = dataSource->getRuntimeStats();
    EXPECT_EQ(stats.at("cudfScanCpuReadSplits").sum, kFiles);
    EXPECT_EQ(stats.at("cudfScanCpuReadRows").sum, 100);
    EXPECT_EQ(stats.at("cudfScanExclusiveChunkReads").sum, 0);
  }

  {
    SCOPED_TRACE("cuDF reader");
    resetCudfHiveConnector(
        std::make_shared<config::ConfigBase>(
            std::unordered_map<std::string, std::string>{}));
    const auto connectorQueryCtx = makeConnectorQueryCtx();
    auto dataSource = makeDataSource(connectorQueryCtx.get());
    VELOX_ASSERT_THROW(
        dataSource->addDynamicFilter(0, filter),
        "Dynamic filters not yet implemented by cudf::CudfHiveConnector.");
  }
}

// The unselected, highly compressible payload makes the file-wide estimate
// exceed 64 MiB more than twice. Only the two narrow columns are scanned.
// A real file exercises the estimate in optimized builds without test hooks.
TEST_F(TableScanTest, projectedCpuBatchSize) {
  using cudf_velox::connector::hive::CudfHiveConfig;
  constexpr vector_size_t kRows = 4'096;
  const auto ids = makeFlatVector<int64_t>(kRows, [](auto i) { return i; });
  const auto keys = makeFlatVector<std::string>(kRows, [](auto i) {
    return fmt::format("session-{:06}", (i / 11) % 37);
  });
  const auto selected = makeRowVector({"c0", "c1"}, {ids, keys});
  createDuckDbTable({selected});
  const auto file = TempFilePath::create();
  const auto fileType = ROW(
      {"c0", "c1", "wide"}, {BIGINT(), VARCHAR(), VARCHAR()});
  {
    auto data = makeRowVector(
        fileType->names(),
        {ids,
         keys,
         makeFlatVector<std::string>(kRows, [](auto i) {
           return std::string(40 * 1024, 'x') + std::to_string(i);
         })});
    writeKeySketchFile(
        file->getPath(), {data}, common::CompressionKind_ZSTD, true);
  }

  const auto scan = [&](std::optional<bool> enabled,
                        bool filter,
                        bool preload) {
    common::SubfieldFilters filters;
    if (filter) {
      filters = common::test::SubfieldFiltersBuilder()
                    .add("c0", std::make_unique<common::BigintRange>(
                                   4, 2'000, false))
                    .build();
    }
    const auto plan = PlanBuilder(pool_.get())
                          .startTableScan()
                          .outputType(selected->rowType())
                          .tableHandle(makeTableHandle(
                              "parquet_table", fileType, std::move(filters)))
                          .assignments(HiveConnectorTestBase::allRegularColumns(
                              selected->rowType()))
                          .endTableScan()
                          .project({"c0 + 1", "c1"})
                          .planNode();
    AssertQueryBuilder query(plan, duckDbQueryRunner_);
    if (enabled.has_value()) {
      query.connectorSessionProperty(
          kCudfHiveConnectorId,
          CudfHiveConfig::kSmallSplitProjectedBatchSizeSession,
          *enabled ? "true" : "false");
    }
    const std::string sql = filter
        ? "SELECT c0 + 1, c1 FROM tmp WHERE c0 BETWEEN 4 AND 2000"
        : "SELECT c0 + 1, c1 FROM tmp";
    const std::vector<std::shared_ptr<TempFilePath>> paths(preload ? 3 : 1, file);
    return query.maxDrivers(1)
        .config(core::QueryConfig::kMaxSplitPreloadPerDriver, preload ? "3" : "0")
        .splits(makeCudfHiveConnectorSplits(paths))
        .assertResults(preload ? sql + " UNION ALL " + sql + " UNION ALL " + sql
                               : sql);
  };
  const auto stat = [](const auto& task, const char* key) {
    return getTableScanRuntimeStat(task, key);
  };

  enableSmallSplitCoalescing();
  const auto control = scan(std::nullopt, false, false);
  ASSERT_EQ(stat(control, "cudfScanCpuReadSplits"), 1);
  EXPECT_EQ(stat(control, "cudfScanCpuProjectedBatchSplits"), 0);
  const auto batches = stat(control, "cudfScanCpuReadHostBatches");
  ASSERT_GT(batches, 2);
  const auto on = scan(true, false, false);
  EXPECT_EQ(stat(on, "cudfScanCpuProjectedBatchSplits"), 1);
  EXPECT_GT(stat(on, "cudfScanCpuProjectedLargerReads"), 0);
  EXPECT_LT(stat(on, "cudfScanCpuReadHostBatches"), batches);
  EXPECT_EQ(stat(on, "cudfScanCpuReadRows"), kRows);
  const auto limited = scan(true, true, false);
  EXPECT_EQ(stat(limited, "cudfScanCpuProjectedFallbackSplits"), 1);
  EXPECT_EQ(stat(limited, "cudfScanCpuProjectedLargerReads"), 0);
  EXPECT_EQ(stat(limited, "cudfScanCpuReadHostBatches"),
            stat(scan(false, true, false), "cudfScanCpuReadHostBatches"));

  // A driver must adopt the prepared split's own row-group bounds and
  // reset them at EOF. A session can disable the catalog setting.
  enableSmallSplitCoalescing(
      {{CudfHiveConfig::kSmallSplitProjectedBatchSize, "true"}});
  const auto warm = scan(std::nullopt, false, true);
  EXPECT_EQ(stat(warm, "cudfScanCpuReadRows"), 3 * kRows);
  EXPECT_EQ(stat(warm, "cudfScanCpuProjectedBatchSplits"), 3);
  EXPECT_EQ(stat(warm, "cudfScanCpuProjectedLargerReads"),
            3 * stat(on, "cudfScanCpuProjectedLargerReads"));
  EXPECT_EQ(stat(scan(false, false, true), "cudfScanCpuReadHostBatches"),
            3 * batches);
}

// Patch 151: with cudf.hive.small-split-cpu-read-coalesce the rows of the
// splits the Velox reader reads leave the data source as host batches, and
// the CudfFromVelox placed behind the TableScan merges them and copies each
// merged batch to the device once. In a pipeline whose aggregation takes
// every row anyway, a driver whose small splits hold fewer rows than
// cudf.scan_host_batch_first_rows makes one device batch of them all; with a
// first batch of one row the first host batch goes on at once and the
// batches grow from there. The session switch puts back one device
// batch per split, made by the data source, and no operator behind the scan.
TEST_F(TableScanTest, smallSplitRowsAreMergedOnTheHost) {
  using cudf_velox::CudfFromVelox;
  using cudf_velox::connector::hive::CudfHiveConfig;
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto savedFirstRows = config.scanHostBatchFirstRows;
  SCOPE_EXIT {
    config.scanHostBatchFirstRows = savedFirstRows;
  };
  enableSmallSplitCoalescing();

  constexpr int32_t kFiles = 30;
  constexpr int32_t kRows = 1'000;
  // Rows of a file with c3 = 5: 5, 18, ..., 993.
  constexpr int32_t kKeptRowsPerFile = 77;
  constexpr int64_t kKeptRows = kFiles * kKeptRowsPerFile;
  const auto rowType =
      ROW({{"c0", BIGINT()},
           {"c1", VARCHAR()},
           {"c2", INTEGER()},
           {"c3", BIGINT()}});
  auto filePaths = makeFilePaths(kFiles);
  std::vector<RowVectorPtr> vectors;
  for (int32_t file = 0; file < kFiles; ++file) {
    vectors.push_back(makeRowVector(
        {"c0", "c1", "c2", "c3"},
        {makeFlatVector<int64_t>(
             kRows, [file](auto row) { return file * kRows + row; }),
         makeFlatVector<std::string>(
             kRows,
             [file](auto row) { return fmt::format("f{}r{}", file, row); },
             nullEvery(11)),
         makeFlatVector<int32_t>(kRows, [](auto row) { return row % 7; }),
         // Every value in every file, so that no row group is pruned.
         makeFlatVector<int64_t>(kRows, [](auto row) { return row % 13; })}));
    writeToFile(filePaths[file]->getPath(), vectors.back());
  }
  createDuckDbTable(vectors);

  const auto plan =
      PlanBuilder()
          .startTableScan()
          .outputType(
              ROW({{"c2", INTEGER()}, {"c0", BIGINT()}, {"c1", VARCHAR()}}))
          .tableHandle(
              makeTableHandle(
                  "parquet_table",
                  rowType,
                  common::test::SubfieldFiltersBuilder()
                      .add(
                          "c3",
                          std::make_unique<common::BigintRange>(5, 5, false))
                      .build(),
                  nullptr))
          .assignments(HiveConnectorTestBase::allRegularColumns(rowType))
          .endTableScan()
          .singleAggregation({"c2"}, {"count(1)", "sum(c0)"})
          .planNode();
  const std::string sql =
      "SELECT c2, count(1), sum(c0) FROM tmp WHERE c3 = 5 GROUP BY c2";

  {
    SCOPED_TRACE("batches that grow from the first host batch");
    config.scanHostBatchFirstRows = 1;
    const auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                          .splits(makeCudfHiveConnectorSplits(filePaths))
                          .assertResults(sql);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadSplits"), kFiles);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadRows"), kKeptRows);
    // Every batch of the Velox reader left the data source as it was read,
    // and the data source copied none to the device.
    const auto numHostBatches =
        getTableScanRuntimeStat(task, "cudfScanCpuReadHostBatches");
    EXPECT_GE(numHostBatches, kFiles);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanCpuReadBatches"),
        numHostBatches);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadConvertNanos"), 0);

    const auto operatorStats = toOperatorStats(task->taskStats());
    ASSERT_EQ(operatorStats.count("CudfFromVelox"), 1);
    const auto& fromVelox = operatorStats.at("CudfFromVelox");
    EXPECT_EQ(static_cast<int64_t>(fromVelox.inputPositions), kKeptRows);
    EXPECT_EQ(static_cast<int64_t>(fromVelox.outputPositions), kKeptRows);
    const auto hostBatches = getOperatorRuntimeStat(
        task, "CudfFromVelox", CudfFromVelox::kScanHostBatches);
    const auto hostRows = getOperatorRuntimeStat(
        task, "CudfFromVelox", CudfFromVelox::kScanHostRows);
    EXPECT_EQ(hostBatches.sum, numHostBatches);
    EXPECT_EQ(hostRows.sum, kKeptRows);
    // The first device batch is the first host batch. Each one after it but
    // the last holds at least twice the rows handed on before it, so n
    // batches before the last hold at least 3^(n-1) rows of the 2,310: at
    // most 8, and the last. Five when every file arrives as one host batch
    // (1, 2, 6, 18 and 3 files).
    EXPECT_EQ(hostBatches.min, 1);
    EXPECT_GT(static_cast<int64_t>(hostBatches.count), 1);
    EXPECT_LE(static_cast<int64_t>(hostBatches.count), 9);
    EXPECT_EQ(
        static_cast<int64_t>(fromVelox.outputVectors),
        static_cast<int64_t>(hostBatches.count));
    // No split went through the cuDF reader.
    EXPECT_EQ(
        getOperatorRuntimeStat(
            task, "CudfFromVelox", CudfFromVelox::kScanDeviceRows)
            .count,
        0);
  }

  {
    SCOPED_TRACE("one batch of all the small splits");
    // More than the 2,310 rows the scan returns.
    config.scanHostBatchFirstRows = 100'000;
    const auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                          .splits(makeCudfHiveConnectorSplits(filePaths))
                          .assertResults(sql);
    const auto hostBatches = getOperatorRuntimeStat(
        task, "CudfFromVelox", CudfFromVelox::kScanHostBatches);
    EXPECT_EQ(static_cast<int64_t>(hostBatches.count), 1);
    EXPECT_EQ(
        hostBatches.sum,
        getTableScanRuntimeStat(task, "cudfScanCpuReadHostBatches"));
    EXPECT_EQ(
        getOperatorRuntimeStat(
            task, "CudfFromVelox", CudfFromVelox::kScanHostRows)
            .sum,
        kKeptRows);
  }

  {
    SCOPED_TRACE("switch off");
    const auto task =
        AssertQueryBuilder(plan, duckDbQueryRunner_)
            .connectorSessionProperty(
                kCudfHiveConnectorId,
                CudfHiveConfig::kSmallSplitCpuReadCoalesceSession,
                "false")
            .splits(makeCudfHiveConnectorSplits(filePaths))
            .assertResults(sql);
    // The plan and the batches of Patch 146: no operator behind the scan and
    // one device batch per split, made by the data source.
    EXPECT_EQ(toOperatorStats(task->taskStats()).count("CudfFromVelox"), 0);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadSplits"), kFiles);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadRows"), kKeptRows);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadBatches"), kFiles);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadHostBatches"), 0);
    EXPECT_GT(getTableScanRuntimeStat(task, "cudfScanCpuReadConvertNanos"), 0);
  }
}

// Patch 151: the merged host rows reach the device with the values and the
// column types the cuDF reader gives the same files, for every scalar type
// the two readers are taken to read alike: the same scan gives equal rows
// with the cuDF reader, with one device batch per split made by the data
// source, and with the host batches of both files merged into one device
// batch.
TEST_F(TableScanTest, mergedSmallSplitRowsAreTheCudfReadersRows) {
  using cudf_velox::CudfFromVelox;
  using cudf_velox::connector::hive::CudfHiveConfig;
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto savedFirstRows = config.scanHostBatchFirstRows;
  SCOPE_EXIT {
    config.scanHostBatchFirstRows = savedFirstRows;
  };
  // Everything a driver's small splits hold goes to the device as one batch.
  config.scanHostBatchFirstRows = 0;
  enableSmallSplitCoalescing();

  const auto rowType =
      ROW({{"c_tiny", TINYINT()},
           {"c_small", SMALLINT()},
           {"c_int", INTEGER()},
           {"c_big", BIGINT()},
           {"c_real", REAL()},
           {"c_dbl", DOUBLE()},
           {"c_bool", BOOLEAN()},
           {"c_str", VARCHAR()},
           {"c_day", DATE()},
           {"c_ts", TIMESTAMP()}});
  const auto makeFile = [&](vector_size_t numRows, int32_t file) {
    return makeRowVector(
        rowType->names(),
        {makeFlatVector<int8_t>(
             numRows,
             [file](auto row) { return (row + file) % 100 - 50; },
             nullEvery(11)),
         makeFlatVector<int16_t>(
             numRows,
             [file](auto row) { return row * 7 - 5'000 + file; },
             nullEvery(13)),
         makeFlatVector<int32_t>(
             numRows,
             [file](auto row) { return row * 1'000 - 500'000 + file; },
             nullEvery(17)),
         makeFlatVector<int64_t>(
             numRows,
             [file](auto row) {
               return row * 1'000'000'007LL - 9'000'000'000LL + file;
             },
             nullEvery(19)),
         makeFlatVector<float>(
             numRows,
             [file](auto row) { return row * 0.25f - 100 + file; },
             nullEvery(23)),
         makeFlatVector<double>(
             numRows,
             [file](auto row) { return row * 1e-3 - 1 + file; },
             nullEvery(29)),
         makeFlatVector<bool>(
             numRows,
             [file](auto row) { return (row + file) % 3 == 0; },
             nullEvery(31)),
         makeFlatVector<std::string>(
             numRows,
             [file](auto row) {
               return std::string((row + file) % 40, 'a' + row % 26);
             },
             nullEvery(37)),
         makeFlatVector<int32_t>(
             numRows,
             [file](auto row) { return 19'000 + row + file; },
             nullEvery(41),
             DATE()),
         // Before and after the epoch, to the millisecond.
         makeFlatVector<Timestamp>(
             numRows,
             [file](auto row) {
               return Timestamp(
                   row * 86'400 - 1'000'000 + file,
                   (row % 1'000) * 1'000'000);
             },
             nullEvery(43))});
  };
  constexpr vector_size_t kFirstRows = 2'000;
  constexpr vector_size_t kSecondRows = 1'500;
  auto filePaths = makeFilePaths(2);
  writeToFile(filePaths[0]->getPath(), makeFile(kFirstRows, 0));
  writeToFile(filePaths[1]->getPath(), makeFile(kSecondRows, 1));

  // A projection of every column, so that a GPU operator takes the scan's
  // batches.
  const auto plan =
      PlanBuilder()
          .startTableScan()
          .outputType(rowType)
          .tableHandle(makeTableHandle("parquet_table", rowType))
          .assignments(HiveConnectorTestBase::allRegularColumns(rowType))
          .endTableScan()
          .project(rowType->names())
          .planNode();
  const auto run = [&](bool cpuRead, bool coalesce) {
    std::shared_ptr<Task> task;
    auto result = AssertQueryBuilder(plan)
                      .connectorSessionProperty(
                          kCudfHiveConnectorId,
                          CudfHiveConfig::kSmallSplitCpuReadSession,
                          cpuRead ? "true" : "false")
                      .connectorSessionProperty(
                          kCudfHiveConnectorId,
                          CudfHiveConfig::kSmallSplitCpuReadCoalesceSession,
                          coalesce ? "true" : "false")
                      .splits(makeCudfHiveConnectorSplits(filePaths))
                      .copyResults(pool_.get(), task);
    return std::make_pair(std::move(result), std::move(task));
  };
  const auto [cudfRows, cudfTask] = run(false, true);
  const auto [splitRows, splitTask] = run(true, false);
  const auto [mergedRows, mergedTask] = run(true, true);

  ASSERT_EQ(cudfRows->size(), kFirstRows + kSecondRows);
  EXPECT_EQ(getTableScanRuntimeStat(cudfTask, "cudfScanCpuReadSplits"), 0);
  EXPECT_EQ(toOperatorStats(cudfTask->taskStats()).count("CudfFromVelox"), 0);

  EXPECT_EQ(getTableScanRuntimeStat(splitTask, "cudfScanCpuReadSplits"), 2);
  EXPECT_EQ(getTableScanRuntimeStat(splitTask, "cudfScanCpuReadBatches"), 2);
  EXPECT_EQ(
      getTableScanRuntimeStat(splitTask, "cudfScanCpuReadHostBatches"), 0);
  EXPECT_EQ(toOperatorStats(splitTask->taskStats()).count("CudfFromVelox"), 0);
  EXPECT_TRUE(
      facebook::velox::exec::test::assertEqualResults(
          std::vector<RowVectorPtr>{cudfRows},
          std::vector<RowVectorPtr>{splitRows}));

  EXPECT_EQ(getTableScanRuntimeStat(mergedTask, "cudfScanCpuReadSplits"), 2);
  const auto hostBatches = getOperatorRuntimeStat(
      mergedTask, "CudfFromVelox", CudfFromVelox::kScanHostBatches);
  EXPECT_EQ(static_cast<int64_t>(hostBatches.count), 1);
  EXPECT_GE(hostBatches.sum, 2);
  EXPECT_EQ(
      getOperatorRuntimeStat(
          mergedTask, "CudfFromVelox", CudfFromVelox::kScanHostRows)
          .sum,
      kFirstRows + kSecondRows);
  EXPECT_TRUE(
      facebook::velox::exec::test::assertEqualResults(
          std::vector<RowVectorPtr>{cudfRows},
          std::vector<RowVectorPtr>{mergedRows}));
}

// Patch 151: in a scan of small and large splits the host batches of the
// small ones are merged while the device batches of the large one pass the
// CudfFromVelox as they are, with the splits prepared on the driver thread or
// by the preloader. A scan whose rows go straight to a CPU operator hands
// that operator the host batches without a visit to the device, in batches
// of at most max_output_batch_rows rows.
TEST_F(TableScanTest, smallAndLargeSplitsWithMergedHostBatches) {
  using cudf_velox::CudfFromVelox;
  using cudf_velox::CudfToVelox;
  using cudf_velox::connector::hive::CudfHiveConfig;
  constexpr int32_t kSmallFiles = 5;
  constexpr int32_t kSmallRows = 500;
  constexpr int32_t kLargeRows = 20'000;
  constexpr int64_t kAllSmallRows = kSmallFiles * kSmallRows;
  // Between the rows of a small file and those of the large one.
  enableSmallSplitCoalescing({{CudfHiveConfig::kSmallSplitMaxRows, "2000"}});

  const auto rowType =
      ROW({{"c0", BIGINT()}, {"c1", VARCHAR()}, {"c2", INTEGER()}});
  const auto makeFile = [&](int32_t file, int32_t numRows) {
    return makeRowVector(
        {"c0", "c1", "c2"},
        {makeFlatVector<int64_t>(
             numRows, [file](auto row) { return file * 100'000 + row; }),
         makeFlatVector<std::string>(
             numRows,
             [file](auto row) { return fmt::format("f{}r{}", file, row); },
             nullEvery(11)),
         makeFlatVector<int32_t>(numRows, [](auto row) { return row % 7; })});
  };
  auto filePaths = makeFilePaths(kSmallFiles + 1);
  std::vector<RowVectorPtr> vectors;
  for (int32_t file = 0; file <= kSmallFiles; ++file) {
    // The large file sits between the small ones.
    vectors.push_back(makeFile(file, file == 2 ? kLargeRows : kSmallRows));
    writeToFile(filePaths[file]->getPath(), vectors.back());
  }
  createDuckDbTable(vectors);

  const auto scan = [&](bool aggregate) {
    PlanBuilder builder;
    builder.startTableScan()
        .outputType(rowType)
        .tableHandle(makeTableHandle("parquet_table", rowType))
        .assignments(HiveConnectorTestBase::allRegularColumns(rowType))
        .endTableScan();
    if (aggregate) {
      builder.singleAggregation({"c2"}, {"count(1)", "sum(c0)"});
    }
    return builder.planNode();
  };

  for (const char* preload : {"0", "4"}) {
    SCOPED_TRACE(
        fmt::format("an aggregation, {} splits preloaded per driver", preload));
    const auto task =
        AssertQueryBuilder(scan(true), duckDbQueryRunner_)
            .config(core::QueryConfig::kMaxSplitPreloadPerDriver, preload)
            .splits(makeCudfHiveConnectorSplits(filePaths))
            .assertResults("SELECT c2, count(1), sum(c0) FROM tmp GROUP BY c2");
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanCpuReadSplits"), kSmallFiles);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanCpuReadRows"), kAllSmallRows);
    // The large split went through the cuDF reader.
    EXPECT_GT(getTableScanRuntimeStat(task, "cudfScanChunkBytesMax"), 0);

    const auto operatorStats = toOperatorStats(task->taskStats());
    ASSERT_EQ(operatorStats.count("CudfFromVelox"), 1);
    const auto& fromVelox = operatorStats.at("CudfFromVelox");
    EXPECT_EQ(
        static_cast<int64_t>(fromVelox.inputPositions),
        kAllSmallRows + kLargeRows);
    EXPECT_EQ(
        static_cast<int64_t>(fromVelox.outputPositions),
        kAllSmallRows + kLargeRows);
    const auto hostBatches = getOperatorRuntimeStat(
        task, "CudfFromVelox", CudfFromVelox::kScanHostBatches);
    const auto hostRows = getOperatorRuntimeStat(
        task, "CudfFromVelox", CudfFromVelox::kScanHostRows);
    const auto deviceRows = getOperatorRuntimeStat(
        task, "CudfFromVelox", CudfFromVelox::kScanDeviceRows);
    EXPECT_EQ(hostRows.sum, kAllSmallRows);
    EXPECT_EQ(
        hostBatches.sum,
        getTableScanRuntimeStat(task, "cudfScanCpuReadHostBatches"));
    // Fewer device batches than small splits.
    EXPECT_LT(static_cast<int64_t>(hostBatches.count), kSmallFiles);
    // The batches of the large split, each as the cuDF reader returned it.
    EXPECT_EQ(deviceRows.sum, kLargeRows);
    EXPECT_GE(static_cast<int64_t>(deviceRows.count), 1);
    EXPECT_EQ(
        static_cast<int64_t>(fromVelox.outputVectors),
        static_cast<int64_t>(hostBatches.count + deviceRows.count));
  }

  {
    SCOPED_TRACE("rows that go straight to a CPU operator");
    constexpr int32_t kMaxBatchRows = 200;
    const auto task =
        AssertQueryBuilder(scan(false), duckDbQueryRunner_)
            .config(
                core::QueryConfig::kMaxOutputBatchRows,
                std::to_string(kMaxBatchRows))
            .splits(makeCudfHiveConnectorSplits(filePaths))
            .assertResults("SELECT * FROM tmp");
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanCpuReadSplits"), kSmallFiles);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanCpuReadRows"), kAllSmallRows);
    // Nothing of the small splits went to the device.
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadConvertNanos"), 0);
    const auto operatorStats = toOperatorStats(task->taskStats());
    EXPECT_EQ(operatorStats.count("CudfFromVelox"), 0);
    ASSERT_EQ(operatorStats.count("CudfToVelox"), 1);
    const auto& toVelox = operatorStats.at("CudfToVelox");
    EXPECT_EQ(
        static_cast<int64_t>(toVelox.inputPositions),
        kAllSmallRows + kLargeRows);
    EXPECT_EQ(
        static_cast<int64_t>(toVelox.outputPositions),
        kAllSmallRows + kLargeRows);
    const auto hostRows =
        getOperatorRuntimeStat(task, "CudfToVelox", CudfToVelox::kScanHostRows);
    EXPECT_EQ(hostRows.sum, kAllSmallRows);
    EXPECT_EQ(
        static_cast<int64_t>(hostRows.count),
        getTableScanRuntimeStat(task, "cudfScanCpuReadHostBatches"));
    // 200, 200 and 100 rows of each small file.
    EXPECT_LE(hostRows.max, kMaxBatchRows);
    EXPECT_GE(static_cast<int64_t>(hostRows.count), kSmallFiles * 3);
  }

  {
    SCOPED_TRACE("switch off");
    const auto task =
        AssertQueryBuilder(scan(false), duckDbQueryRunner_)
            .connectorSessionProperty(
                kCudfHiveConnectorId,
                CudfHiveConfig::kSmallSplitCpuReadCoalesceSession,
                "false")
            .splits(makeCudfHiveConnectorSplits(filePaths))
            .assertResults("SELECT * FROM tmp");
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanCpuReadBatches"), kSmallFiles);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadHostBatches"), 0);
    EXPECT_EQ(
        getOperatorRuntimeStat(task, "CudfToVelox", CudfToVelox::kScanHostRows)
            .count,
        0);
  }
}

// Patch 151: rows that go straight to a CPU operator skip the device, where a
// timestamp is cut to the cuDF reader's unit, and keep the unit the Velox
// reader returns. With the two units equal (milliseconds, the default of
// both) the CPU operator gets the host batches, which hold the cuDF reader's
// values. With a finer Velox unit the rows go over the device, as they do
// with the switch off, so that small and large splits return one unit.
TEST_F(TableScanTest, cpuOperatorGetsTimestampsInTheCudfReadersUnit) {
  using cudf_velox::CudfToVelox;
  using cudf_velox::connector::hive::CudfHiveConfig;
  constexpr vector_size_t kRows = 1'000;
  const auto rowType = ROW({{"c0", BIGINT()}, {"ts", TIMESTAMP()}});
  const auto vector = makeRowVector(
      {"c0", "ts"},
      {makeFlatVector<int64_t>(kRows, [](auto row) { return row; }),
       // Before and after the epoch, to the millisecond.
       makeFlatVector<Timestamp>(
           kRows,
           [](auto row) {
             return Timestamp(
                 row * 86'400 - 1'000'000, (row % 1'000) * 1'000'000);
           },
           nullEvery(43))});
  const auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vector);

  const auto plan =
      PlanBuilder()
          .startTableScan()
          .outputType(rowType)
          .tableHandle(makeTableHandle("parquet_table", rowType))
          .assignments(HiveConnectorTestBase::allRegularColumns(rowType))
          .endTableScan()
          .planNode();
  const auto run = [&](bool cpuRead) {
    std::shared_ptr<Task> task;
    auto result = AssertQueryBuilder(plan)
                      .connectorSessionProperty(
                          kCudfHiveConnectorId,
                          CudfHiveConfig::kSmallSplitCpuReadSession,
                          cpuRead ? "true" : "false")
                      .splits(makeCudfHiveConnectorSplits({filePath}))
                      .copyResults(pool_.get(), task);
    return std::make_pair(std::move(result), std::move(task));
  };

  {
    SCOPED_TRACE("both readers return milliseconds");
    enableSmallSplitCoalescing();
    const auto [cudfRows, cudfTask] = run(false);
    const auto [veloxRows, veloxTask] = run(true);
    ASSERT_EQ(cudfRows->size(), kRows);
    facebook::velox::test::assertEqualVectors(cudfRows, veloxRows);
    EXPECT_EQ(getTableScanRuntimeStat(veloxTask, "cudfScanCpuReadSplits"), 1);
    EXPECT_EQ(
        getOperatorRuntimeStat(
            veloxTask, "CudfToVelox", CudfToVelox::kScanHostRows)
            .sum,
        kRows);
    EXPECT_EQ(
        getTableScanRuntimeStat(veloxTask, "cudfScanCpuReadConvertNanos"), 0);
  }

  {
    SCOPED_TRACE("the Velox reader returns microseconds");
    enableSmallSplitCoalescing(
        {{facebook::velox::connector::hive::HiveConfig::kReadTimestampUnit,
          "6"}});
    const auto [cudfRows, cudfTask] = run(false);
    const auto [veloxRows, veloxTask] = run(true);
    ASSERT_EQ(cudfRows->size(), kRows);
    facebook::velox::test::assertEqualVectors(cudfRows, veloxRows);
    EXPECT_EQ(getTableScanRuntimeStat(veloxTask, "cudfScanCpuReadSplits"), 1);
    // One device batch, made by the data source, and no host batch.
    EXPECT_EQ(getTableScanRuntimeStat(veloxTask, "cudfScanCpuReadBatches"), 1);
    EXPECT_EQ(
        getTableScanRuntimeStat(veloxTask, "cudfScanCpuReadHostBatches"), 0);
    EXPECT_EQ(
        getOperatorRuntimeStat(
            veloxTask, "CudfToVelox", CudfToVelox::kScanHostRows)
            .count,
        0);
  }
}

// Patch 151: a pipeline with a Limit may have enough rows before its scan
// ends, so the CudfFromVelox behind the scan holds none back: every host
// batch goes to the device as it arrives, and the scan ends as early as it
// does without the merge.
TEST_F(TableScanTest, limitTakesSmallSplitRowsAsTheyArrive) {
  using cudf_velox::CudfFromVelox;
  enableSmallSplitCoalescing();

  constexpr int32_t kFiles = 20;
  constexpr int32_t kRows = 1'000;
  constexpr int32_t kLimit = 2'500;
  const auto rowType = ROW({{"c0", BIGINT()}, {"c1", VARCHAR()}});
  auto filePaths = makeFilePaths(kFiles);
  for (int32_t file = 0; file < kFiles; ++file) {
    writeToFile(
        filePaths[file]->getPath(),
        makeRowVector(
            {"c0", "c1"},
            {makeFlatVector<int64_t>(
                 kRows, [file](auto row) { return file * kRows + row; }),
             makeFlatVector<std::string>(kRows, [file](auto row) {
               return fmt::format("f{}r{}", file, row);
             })}));
  }

  const auto plan =
      PlanBuilder()
          .startTableScan()
          .outputType(rowType)
          .tableHandle(makeTableHandle("parquet_table", rowType))
          .assignments(HiveConnectorTestBase::allRegularColumns(rowType))
          .endTableScan()
          .limit(0, kLimit, false)
          .planNode();
  std::shared_ptr<Task> task;
  const auto result = AssertQueryBuilder(plan)
                          .splits(makeCudfHiveConnectorSplits(filePaths))
                          .copyResults(pool_.get(), task);
  EXPECT_EQ(result->size(), kLimit);

  const auto hostBatches = getOperatorRuntimeStat(
      task, "CudfFromVelox", CudfFromVelox::kScanHostBatches);
  const auto hostRows = getOperatorRuntimeStat(
      task, "CudfFromVelox", CudfFromVelox::kScanHostRows);
  // Every device batch is one host batch; a CudfFromVelox that held rows
  // would have put the second and third file into one.
  EXPECT_GE(static_cast<int64_t>(hostBatches.count), 1);
  EXPECT_EQ(hostBatches.max, 1);
  EXPECT_EQ(hostBatches.sum, static_cast<int64_t>(hostBatches.count));
  // The scan ended when the Limit had its rows.
  EXPECT_GE(hostRows.sum, kLimit);
  EXPECT_LT(hostRows.sum, kFiles * kRows);
}

// Patch 151: rows that leave the scan's pipeline as they come may be all an
// operator elsewhere waits for (a Limit behind a local exchange, or in
// another task), so the CudfFromVelox behind the scan hands the first host
// batch on at once and lets the device batches grow from there. The
// cudf.scan_host_batch_first_rows rows of smallSplitRowsAreMergedOnTheHost
// are held first only where an operator of the pipeline takes every row
// before it gives one.
TEST_F(TableScanTest, rowsLeavingThePipelineAreNotHeldForAFirstBatch) {
  using cudf_velox::CudfFromVelox;
  // More than the rows of the scan: a pipeline that held this many first
  // would make one device batch of all the files.
  ASSERT_EQ(
      cudf_velox::CudfConfig::getInstance().scanHostBatchFirstRows, 100'000);
  enableSmallSplitCoalescing();

  constexpr int32_t kFiles = 30;
  constexpr int32_t kRows = 1'000;
  constexpr int64_t kAllRows = kFiles * kRows;
  const auto rowType = ROW({{"c0", BIGINT()}, {"c1", VARCHAR()}});
  auto filePaths = makeFilePaths(kFiles);
  std::vector<RowVectorPtr> vectors;
  for (int32_t file = 0; file < kFiles; ++file) {
    vectors.push_back(makeRowVector(
        {"c0", "c1"},
        {makeFlatVector<int64_t>(
             kRows, [file](auto row) { return file * kRows + row; }),
         makeFlatVector<std::string>(kRows, [file](auto row) {
           return fmt::format("f{}r{}", file, row);
         })}));
    writeToFile(filePaths[file]->getPath(), vectors.back());
  }
  createDuckDbTable(vectors);

  {
    SCOPED_TRACE("to the output of the task");
    const auto plan =
        PlanBuilder()
            .startTableScan()
            .outputType(rowType)
            .tableHandle(makeTableHandle("parquet_table", rowType))
            .assignments(HiveConnectorTestBase::allRegularColumns(rowType))
            .endTableScan()
            .project({"c0 + 1", "c1"})
            .planNode();
    const auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                          .splits(makeCudfHiveConnectorSplits(filePaths))
                          .assertResults("SELECT c0 + 1, c1 FROM tmp");
    const auto hostBatches = getOperatorRuntimeStat(
        task, "CudfFromVelox", CudfFromVelox::kScanHostBatches);
    EXPECT_EQ(
        hostBatches.sum,
        getTableScanRuntimeStat(task, "cudfScanCpuReadHostBatches"));
    EXPECT_EQ(
        getOperatorRuntimeStat(
            task, "CudfFromVelox", CudfFromVelox::kScanHostRows)
            .sum,
        kAllRows);
    // The first device batch is the first host batch. Each one after it but
    // the last holds at least twice the rows handed on before it, so n
    // batches before the last hold at least 3^(n-1) rows of the 30,000: at
    // most 10, and the last. Five when every file arrives as one host batch
    // (1, 2, 6, 18 and 3 files).
    EXPECT_EQ(hostBatches.min, 1);
    EXPECT_GT(static_cast<int64_t>(hostBatches.count), 1);
    EXPECT_LE(static_cast<int64_t>(hostBatches.count), 11);
  }

  {
    SCOPED_TRACE("through a local exchange to a Limit");
    constexpr int32_t kLimit = 10;
    const auto plan =
        PlanBuilder()
            .startTableScan()
            .outputType(rowType)
            .tableHandle(makeTableHandle("parquet_table", rowType))
            .assignments(HiveConnectorTestBase::allRegularColumns(rowType))
            .endTableScan()
            .project({"c0 + 1", "c1"})
            .localPartitionRoundRobin()
            .limit(0, kLimit, false)
            .planNode();
    std::shared_ptr<Task> task;
    const auto result = AssertQueryBuilder(plan)
                            .splits(makeCudfHiveConnectorSplits(filePaths))
                            .copyResults(pool_.get(), task);
    EXPECT_EQ(result->size(), kLimit);
    // The Limit sits in another pipeline, where the compile step of the
    // scan's pipeline does not see it. Its rows came with a device batch made
    // of the first host batch alone, not with one of 100,000 rows or at the
    // end of the scan.
    const auto hostBatches = getOperatorRuntimeStat(
        task, "CudfFromVelox", CudfFromVelox::kScanHostBatches);
    ASSERT_GE(static_cast<int64_t>(hostBatches.count), 1);
    EXPECT_EQ(hostBatches.min, 1);
  }
}

// Patch 151: a host batch can keep alive far more memory than its rows take.
// A remaining filter that keeps a few rows returns them as a dictionary over
// the whole batch the reader read, so holding such batches until their rows
// add up to a device batch would hold every file read so far. The
// CudfFromVelox behind the scan copies the rows out of such a batch when it
// arrives and releases it; a batch whose rows fill it is held as the reader
// returned it.
TEST_F(TableScanTest, hostBatchesPinningMoreThanTheirRowsAreCopied) {
  using cudf_velox::CudfFromVelox;
  enableSmallSplitCoalescing();

  constexpr int32_t kFiles = 8;
  constexpr int32_t kRows = 4'000;
  constexpr int32_t kChars = 200;
  // Rows of a file whose c1 starts with "abc": 3, 403, ..., 3,603.
  constexpr int32_t kKeptRowsPerFile = 10;
  constexpr int64_t kKeptRows = kFiles * kKeptRowsPerFile;
  const auto rowType =
      ROW({{"c0", BIGINT()}, {"c1", VARCHAR()}, {"c2", INTEGER()}});
  auto filePaths = makeFilePaths(kFiles);
  std::vector<RowVectorPtr> vectors;
  for (int32_t file = 0; file < kFiles; ++file) {
    vectors.push_back(makeRowVector(
        {"c0", "c1", "c2"},
        {makeFlatVector<int64_t>(
             kRows, [file](auto row) { return file * kRows + row; }),
         // More than 800 KB of strings in a file, all of which the filter
         // reads.
         makeFlatVector<std::string>(
             kRows,
             [file](auto row) {
               return (row % 400 == 3 ? std::string("abc")
                                      : std::string("zzz")) +
                   std::string(kChars, 'p') +
                   fmt::format("f{}r{}", file, row);
             }),
         makeFlatVector<int32_t>(kRows, [](auto row) { return row % 7; })}));
    writeToFile(filePaths[file]->getPath(), vectors.back());
  }
  createDuckDbTable(vectors);

  // substr() stays a remaining filter of both readers (see
  // remainingFilterKeepingEveryRowPassesChunksThrough).
  const auto scan = [&](const std::string& remainingFilter) {
    return PlanBuilder(pool_.get())
        .startTableScan()
        .connectorId(kCudfHiveConnectorId)
        .outputType(rowType)
        .dataColumns(rowType)
        .assignments(HiveConnectorTestBase::allRegularColumns(rowType))
        .remainingFilter(remainingFilter)
        .endTableScan()
        .singleAggregation({"c2"}, {"count(1)", "sum(c0)"})
        .planNode();
  };

  {
    SCOPED_TRACE("a filter that keeps one row in 400");
    const auto task =
        AssertQueryBuilder(scan("substr(c1, 1, 3) = 'abc'"), duckDbQueryRunner_)
            .splits(makeCudfHiveConnectorSplits(filePaths))
            .assertResults(
                "SELECT c2, count(1), sum(c0) FROM tmp "
                "WHERE substr(c1, 1, 3) = 'abc' GROUP BY c2");
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadSplits"), kFiles);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadRows"), kKeptRows);
    const auto numHostBatches =
        getTableScanRuntimeStat(task, "cudfScanCpuReadHostBatches");
    EXPECT_GE(numHostBatches, kFiles);
    // Every host batch was copied on arrival: none of the reader's batches
    // was held.
    const auto packedRows = getOperatorRuntimeStat(
        task, "CudfFromVelox", CudfFromVelox::kScanPackedRows);
    EXPECT_EQ(static_cast<int64_t>(packedRows.count), numHostBatches);
    EXPECT_EQ(packedRows.sum, kKeptRows);
    // The copies are merged as the batches themselves would have been.
    const auto hostBatches = getOperatorRuntimeStat(
        task, "CudfFromVelox", CudfFromVelox::kScanHostBatches);
    EXPECT_EQ(static_cast<int64_t>(hostBatches.count), 1);
    EXPECT_EQ(hostBatches.sum, numHostBatches);
    EXPECT_EQ(
        getOperatorRuntimeStat(
            task, "CudfFromVelox", CudfFromVelox::kScanHostRows)
            .sum,
        kKeptRows);
  }

  {
    SCOPED_TRACE("a filter that keeps every row");
    const auto task =
        AssertQueryBuilder(scan("substr(c1, 1, 1) <> 'q'"), duckDbQueryRunner_)
            .splits(makeCudfHiveConnectorSplits(filePaths))
            .assertResults(
                "SELECT c2, count(1), sum(c0) FROM tmp "
                "WHERE substr(c1, 1, 1) <> 'q' GROUP BY c2");
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadSplits"), kFiles);
    EXPECT_EQ(
        getOperatorRuntimeStat(
            task, "CudfFromVelox", CudfFromVelox::kScanHostRows)
            .sum,
        kFiles * kRows);
    EXPECT_EQ(
        getOperatorRuntimeStat(
            task, "CudfFromVelox", CudfFromVelox::kScanPackedRows)
            .count,
        0);
  }
}

// Patch 151: a split without a row group to read and a split whose rows the
// filter drops add nothing to the merged batches: the first ends with its
// footer, the second hands on no host batch.
TEST_F(TableScanTest, splitsWithoutRowsAddNothingToMergedHostBatches) {
  using cudf_velox::CudfFromVelox;
  enableSmallSplitCoalescing();

  constexpr int32_t kFiles = 6;
  constexpr int32_t kRows = 1'000;
  const auto rowType =
      ROW({{"c0", BIGINT()}, {"c1", VARCHAR()}, {"c2", INTEGER()}});
  auto filePaths = makeFilePaths(kFiles);
  std::vector<RowVectorPtr> vectors;
  for (int32_t file = 0; file < kFiles; ++file) {
    // Even values of c0, so that an odd one is within a file's range and in
    // none of its rows.
    vectors.push_back(makeRowVector(
        {"c0", "c1", "c2"},
        {makeFlatVector<int64_t>(
             kRows, [file](auto row) { return 2 * (file * kRows + row); }),
         makeFlatVector<std::string>(
             kRows, [](auto row) { return fmt::format("r{}", row); }),
         makeFlatVector<int32_t>(kRows, [](auto row) { return row % 7; })}));
    writeToFile(filePaths[file]->getPath(), vectors.back());
  }
  createDuckDbTable(vectors);

  const auto scan = [&](common::SubfieldFilters subfieldFilters) {
    return PlanBuilder()
        .startTableScan()
        .outputType(rowType)
        .tableHandle(
            makeTableHandle(
                "parquet_table", rowType, std::move(subfieldFilters), nullptr))
        .assignments(HiveConnectorTestBase::allRegularColumns(rowType))
        .endTableScan()
        .singleAggregation({"c2"}, {"count(1)", "sum(c0)"})
        .planNode();
  };

  {
    SCOPED_TRACE("byte ranges without a row group");
    constexpr uint32_t kSplits = 4;
    std::vector<std::shared_ptr<facebook::velox::connector::ConnectorSplit>>
        splits;
    for (const auto& split :
         makeCudfHiveConnectorSplits(filePaths.front()->getPath(), kSplits)) {
      splits.push_back(split);
    }
    const auto task =
        AssertQueryBuilder(scan({}), duckDbQueryRunner_)
            .splits(splits)
            .assertResults(
                "SELECT c2, count(1), sum(c0) FROM tmp WHERE c0 < 2000 "
                "GROUP BY c2");
    // The file's one row group starts in the first range.
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadSplits"), 1);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanFooterOnlySplits"), kSplits - 1);
    EXPECT_EQ(
        getOperatorRuntimeStat(
            task, "CudfFromVelox", CudfFromVelox::kScanHostRows)
            .sum,
        kRows);
  }

  {
    SCOPED_TRACE("rows the filter drops");
    const auto task =
        AssertQueryBuilder(
            scan(
                common::test::SubfieldFiltersBuilder()
                    .add(
                        "c0",
                        std::make_unique<common::BigintRange>(
                            3'001, 3'001, false))
                    .build()),
            duckDbQueryRunner_)
            .splits(makeCudfHiveConnectorSplits(filePaths))
            .assertResults(
                "SELECT c2, count(1), sum(c0) FROM tmp WHERE c0 = 3001 "
                "GROUP BY c2");
    // The statistics rule out every file but the second, whose range holds
    // the value: the Velox reader reads it and keeps no row.
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadSplits"), 1);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanFooterOnlySplits"), kFiles - 1);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadRows"), 0);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanCpuReadHostBatches"), 0);
    EXPECT_EQ(
        getOperatorRuntimeStat(
            task, "CudfFromVelox", CudfFromVelox::kScanHostBatches)
            .count,
        0);
  }
}

// Patch 151: a data source hands the rows the Velox reader reads on as host
// batches only for an operator that registered for those of its task's scan,
// as the operators placed behind a TableScan do. The data source is driven
// the way TableScan drives it, with the dynamic filter of
// dynamicFilterGoesToTheVeloxReader: with a registration the rows that pass
// the filter arrive as host batches of at most the rows the operator asked
// for; without one, and with the connector's switch off, they arrive as
// device batches.
TEST_F(TableScanTest, dataSourceHandsHostBatchesToARegisteredOperator) {
  using cudf_velox::ScanHostBatchConsumers;
  using cudf_velox::connector::hive::CudfHiveConfig;
  constexpr int32_t kFiles = 3;
  constexpr int32_t kRows = 1'000;
  constexpr vector_size_t kMaxBatchRows = 40;
  const auto rowType = ROW({{"c0", BIGINT()}, {"c1", VARCHAR()}});
  auto filePaths = makeFilePaths(kFiles);
  for (int32_t file = 0; file < kFiles; ++file) {
    writeToFile(
        filePaths[file]->getPath(),
        makeRowVector(
            {"c0", "c1"},
            {makeFlatVector<int64_t>(
                 kRows, [file](auto row) { return file * kRows + row; }),
             makeFlatVector<std::string>(kRows, [file](auto row) {
               return fmt::format("f{}r{}", file, row);
             })}));
  }

  const std::string taskId{"dataSourceHandsHostBatchesToARegisteredOperator"};
  const std::string scanNodeId{"scan"};
  const auto queryCtx = core::QueryCtx::create();
  const auto sessionProperties = std::make_shared<config::ConfigBase>(
      std::unordered_map<std::string, std::string>{});
  const auto makeDataSource = [&](ConnectorQueryCtx* connectorQueryCtx) {
    return ConnectorRegistry::tryGet(kCudfHiveConnectorId)
        ->createDataSource(
            rowType,
            makeTableHandle("parquet_table", rowType),
            HiveConnectorTestBase::allRegularColumns(rowType),
            connectorQueryCtx);
  };
  const auto makeConnectorQueryCtx = [&]() {
    return ConnectorQueryCtx::Builder()
        .operatorPool(pool_.get())
        .connectorPool(pool_.get())
        .sessionProperties(sessionProperties.get())
        .expressionEvaluator(
            std::make_unique<facebook::velox::exec::SimpleExpressionEvaluator>(
                queryCtx.get(), pool_.get()))
        .queryId(taskId)
        .taskId(taskId)
        .planNodeId(scanNodeId)
        .build();
  };
  // What a join whose build side holds the keys 1,100 to 1,199 pushes down.
  const std::shared_ptr<common::Filter> filter =
      std::make_shared<common::BigintRange>(1'100, 1'199, false);
  // Reads every file with a data source that has the filter and returns the
  // batches and the data source's stats.
  const auto readFiles = [&]() {
    const auto connectorQueryCtx = makeConnectorQueryCtx();
    auto dataSource = makeDataSource(connectorQueryCtx.get());
    dataSource->addDynamicFilter(0, filter);
    std::vector<RowVectorPtr> batches;
    for (const auto& filePath : filePaths) {
      dataSource->addSplit(makeCudfHiveConnectorSplit(filePath->getPath()));
      for (;;) {
        ContinueFuture future = ContinueFuture::makeEmpty();
        auto batch = dataSource->next(1'000, future);
        VELOX_CHECK(batch.has_value());
        if (batch.value() == nullptr) {
          break;
        }
        batches.push_back(std::move(batch).value());
      }
    }
    return std::make_pair(std::move(batches), dataSource->getRuntimeStats());
  };
  const auto expected = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>(100, [](auto row) { return 1'100 + row; }),
       makeFlatVector<std::string>(
           100, [](auto row) { return fmt::format("f1r{}", 100 + row); })});
  // The rows of device batches, in the order received.
  const auto deviceRows = [&](const std::vector<RowVectorPtr>& batches) {
    std::vector<RowVectorPtr> rows;
    for (const auto& batch : batches) {
      const auto cudfVector =
          std::dynamic_pointer_cast<cudf_velox::CudfVector>(batch);
      VELOX_CHECK_NOT_NULL(cudfVector, "The batch is not a device batch");
      rows.push_back(cudf_velox::with_arrow::toVeloxColumn(
          cudfVector->getTableView(),
          pool_.get(),
          rowType,
          cudfVector->stream(),
          cudf_velox::get_output_mr()));
      cudfVector->stream().sync();
    }
    return cudf_velox::mergeRowVectors(rows, pool_.get());
  };

  // Splits of 1,000 rows are not small: the filter alone sends them to the
  // Velox reader.
  enableSmallSplitCoalescing({{CudfHiveConfig::kSmallSplitMaxRows, "10"}});

  {
    SCOPED_TRACE("registered operator");
    const auto registration = ScanHostBatchConsumers::add(
        taskId,
        scanNodeId,
        ScanHostBatchConsumers::Consumer{
            .maxBatchRows = kMaxBatchRows,
            .copiesToDevice = true,
        });
    ASSERT_TRUE(ScanHostBatchConsumers::find(taskId, scanNodeId).has_value());
    EXPECT_FALSE(ScanHostBatchConsumers::find(taskId, "other").has_value());
    const auto [batches, stats] = readFiles();
    // The rows 100 to 199 of the second file, read 40 rows at a time.
    EXPECT_GE(batches.size(), 3);
    for (const auto& batch : batches) {
      EXPECT_EQ(
          std::dynamic_pointer_cast<cudf_velox::CudfVector>(batch), nullptr);
      EXPECT_LE(batch->size(), kMaxBatchRows);
    }
    facebook::velox::test::assertEqualVectors(
        expected, cudf_velox::mergeRowVectors(batches, pool_.get()));
    EXPECT_EQ(stats.at("cudfScanCpuReadSplits").sum, kFiles);
    EXPECT_EQ(stats.at("cudfScanCpuReadRows").sum, 100);
    EXPECT_EQ(
        stats.at("cudfScanCpuReadHostBatches").sum,
        static_cast<int64_t>(batches.size()));
    EXPECT_EQ(
        stats.at("cudfScanCpuReadBatches").sum,
        static_cast<int64_t>(batches.size()));
    EXPECT_EQ(stats.at("cudfScanCpuReadConvertNanos").sum, 0);
  }

  {
    SCOPED_TRACE("no registered operator");
    // The registration went with its handle.
    ASSERT_FALSE(ScanHostBatchConsumers::find(taskId, scanNodeId).has_value());
    const auto [batches, stats] = readFiles();
    ASSERT_EQ(batches.size(), 1);
    facebook::velox::test::assertEqualVectors(expected, deviceRows(batches));
    // A data source that hands on no host batch reports the stats of Patch
    // 146 and no other.
    EXPECT_EQ(stats.count("cudfScanCpuReadHostBatches"), 0);
    EXPECT_EQ(stats.at("cudfScanCpuReadBatches").sum, 1);
  }

  {
    SCOPED_TRACE("switch off");
    enableSmallSplitCpuRead({{CudfHiveConfig::kSmallSplitMaxRows, "10"}});
    const auto registration = ScanHostBatchConsumers::add(
        taskId,
        scanNodeId,
        ScanHostBatchConsumers::Consumer{
            .maxBatchRows = kMaxBatchRows,
            .copiesToDevice = true,
        });
    const auto [batches, stats] = readFiles();
    ASSERT_EQ(batches.size(), 1);
    facebook::velox::test::assertEqualVectors(expected, deviceRows(batches));
    EXPECT_EQ(stats.count("cudfScanCpuReadHostBatches"), 0);
  }
}

// A filter that no row group can satisfy prunes every row group of the split,
// leaving no row group passes to read.
TEST_F(TableScanTest, filterPrunesAllRowGroups) {
  auto rowType = ROW({"c0"}, {BIGINT()});
  // One row group per vector, all holding values well below the filter bound.
  std::vector<RowVectorPtr> vectors = {
      makeRowVector({"c0"}, {makeFlatVector<int64_t>({1, 2, 3})}),
      makeRowVector({"c0"}, {makeFlatVector<int64_t>({4, 5, 6})}),
      makeRowVector({"c0"}, {makeFlatVector<int64_t>({7, 8, 9})}),
  };
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);

  constexpr int64_t kUnmatchedValue = 1'000;
  common::SubfieldFilters subfieldFilters =
      common::test::SubfieldFiltersBuilder()
          .add(
              "c0",
              std::make_unique<common::BigintRange>(
                  kUnmatchedValue, kUnmatchedValue, false))
          .build();

  auto tableHandle = makeTableHandle(
      "parquet_table", rowType, std::move(subfieldFilters), nullptr);

  auto plan = PlanBuilder()
                  .startTableScan()
                  .outputType(rowType)
                  .tableHandle(tableHandle)
                  .assignments(
                      facebook::velox::exec::test::HiveConnectorTestBase::
                          allRegularColumns(rowType))
                  .endTableScan()
                  .planNode();

  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .plan(plan)
          .splits(makeCudfHiveConnectorSplits({filePath}))
          .assertResults(
              fmt::format("SELECT c0 FROM tmp WHERE c0 = {}", kUnmatchedValue));

  auto planStats = toPlanStats(task->taskStats());
  EXPECT_EQ(planStats.at(plan->id()).outputRows, 0);
  // Patch 144: the host statistics test (on by default) left the split
  // nothing to read, so it ended with its footer, without a cuDF reader.
  EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanSplitsWithoutRowGroups"), 1);
}

// Host-side row-group pruning and cuDF's GPU statistics pass make the same
// decision, so a scan returns the same rows with the session property on and
// off, whether the pushed-down filter prunes every row group, none or some.
TEST_F(TableScanTest, hostRowGroupPruning) {
  using cudf_velox::connector::hive::CudfHiveConfig;
  auto rowType = ROW({"c0", "c1"}, {BIGINT(), VARCHAR()});
  // One row group per vector.
  std::vector<RowVectorPtr> vectors = {
      makeRowVector(
          {"c0", "c1"},
          {makeFlatVector<int64_t>({1, 2, 3}),
           makeFlatVector<std::string>({"a", "b", "c"})}),
      makeRowVector(
          {"c0", "c1"},
          {makeFlatVector<int64_t>({4, 5, 6}),
           makeFlatVector<std::string>({"d", "e", "f"})}),
      makeRowVector(
          {"c0", "c1"},
          {makeFlatVector<int64_t>({7, 8, 9}),
           makeFlatVector<std::string>({"g", "h", "i"})}),
  };
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);

  struct TestCase {
    int64_t lower;
    int64_t upper;
    int64_t expectedRows;
  };
  const std::vector<TestCase> testCases = {
      // Every row group lies below the range.
      {1'000, 1'000, 0},
      // Every row group overlaps the range.
      {0, 100, 9},
      // Only the second row group overlaps the range.
      {4, 6, 3},
  };
  for (const auto& testCase : testCases) {
    for (const auto* hostPruning : {"true", "false"}) {
      SCOPED_TRACE(
          fmt::format(
              "c0 BETWEEN {} AND {}, host pruning {}",
              testCase.lower,
              testCase.upper,
              hostPruning));
      auto tableHandle = makeTableHandle(
          "parquet_table",
          rowType,
          common::test::SubfieldFiltersBuilder()
              .add(
                  "c0",
                  std::make_unique<common::BigintRange>(
                      testCase.lower, testCase.upper, false))
              .build(),
          nullptr);
      auto plan = PlanBuilder()
                      .startTableScan()
                      .outputType(rowType)
                      .tableHandle(tableHandle)
                      .assignments(
                          facebook::velox::exec::test::HiveConnectorTestBase::
                              allRegularColumns(rowType))
                      .endTableScan()
                      .planNode();
      auto task =
          AssertQueryBuilder(duckDbQueryRunner_)
              .plan(plan)
              .splits(makeCudfHiveConnectorSplits({filePath}))
              .connectorSessionProperty(
                  kCudfHiveConnectorId,
                  CudfHiveConfig::kHostRowGroupPruningSession,
                  hostPruning)
              .assertResults(
                  fmt::format(
                      "SELECT c0, c1 FROM tmp WHERE c0 BETWEEN {} AND {}",
                      testCase.lower,
                      testCase.upper));
      // The cuDF driver adapter appends a CudfToVelox operator that reports
      // under the scan node's id, so the node total counts every row twice;
      // check the TableScan operator's own output.
      auto planStats = toPlanStats(task->taskStats());
      const auto& scanStats =
          planStats.at(plan->id()).operatorStatsFor("TableScan");
      EXPECT_EQ(scanStats.outputRows, testCase.expectedRows);
    }
  }
}

// Key sketches (cudf.hive.key-sketch-enabled): a scan under a filter that
// asks for values of a string column leaves out the row groups that hold
// none of them, once the sketches of the file exist. The first scan reads
// everything and asks for the sketches; the rows are the same in every
// state, with the cache of decompressed chunks on and off.
TEST_F(TableScanTest, keySketchSkipsRowGroupsWithoutAMatch) {
  constexpr int kRowGroups = 8;
  constexpr vector_size_t kRowsPerGroup = 2'000;
  const auto rowGroups = makeKeySketchRowGroups(kRowGroups, kRowsPerGroup);
  createDuckDbTable(rowGroups);
  const auto stat = [](const std::shared_ptr<Task>& task, const char* name) {
    return getTableScanRuntimeStat(task, name);
  };
  const auto idOf = [](int rowGroup, int row) {
    return fmt::format("'key-{}-{:06}'", rowGroup, row * 7 % 1'000'003);
  };

  struct TestCase {
    std::string name;
    std::string filter;
    // Row groups that hold a value the filter asks for.
    int matchingRowGroups;
  };
  const std::vector<TestCase> testCases = {
      {"no row group",
       "id IN ('key-0-absent', 'key-9-000000', 'key-3-00001')",
       0},
      {"some row groups",
       fmt::format(
           "id IN ({}, {}, {}, 'key-absent')",
           idOf(1, 0),
           idOf(1, 1'999),
           idOf(5, 1'000)),
       2},
      {"every row group",
       fmt::format(
           "id IN ({}, {}, {}, {}, {}, {}, {}, {})",
           idOf(0, 1),
           idOf(1, 2),
           idOf(2, 3),
           idOf(3, 4),
           idOf(4, 5),
           idOf(5, 6),
           idOf(6, 7),
           idOf(7, 8)),
       kRowGroups},
      {"equality", fmt::format("id = {}", idOf(6, 123)), 1},
      {"equality and another term",
       fmt::format("payload >= 0 AND {} = id", idOf(2, 77)),
       1},
  };
  for (const bool decompressedCache : {true, false}) {
    for (const auto& testCase : testCases) {
      SCOPED_TRACE(fmt::format(
          "{}, decompressed chunks {}", testCase.name, decompressedCache));
      // A file of its own, so that every case starts without sketches.
      const auto file = TempFilePath::create();
      writeKeySketchFile(
          file->getPath(), rowGroups, common::CompressionKind_ZSTD);
      const auto wholeFile = [&] {
        return makeCudfHiveConnectorSplits({file});
      };
      KeySketchScan scan;
      scan.decompressedCache = decompressedCache;

      // Off: every row group is read and nothing is counted.
      scan.enabled = false;
      auto task = scanWithFilterAbove(wholeFile(), testCase.filter, scan);
      EXPECT_FALSE(hasKeySketchStats(task));
      EXPECT_EQ(scanOutputRows(task), kRowGroups * kRowsPerGroup);
      const auto bytesToDevice = stat(task, "cudfKvikioCacheHostToDeviceBytes");
      EXPECT_GT(bytesToDevice, 0);

      // On, first scan: no sketch yet. Every row group is read as before and
      // the sketches of the file column are asked for, once.
      scan.enabled = true;
      const auto first =
          scanWithFilterAbove(wholeFile(), testCase.filter, scan);
      EXPECT_EQ(scanOutputRows(first), kRowGroups * kRowsPerGroup);
      EXPECT_EQ(stat(first, "cudfKeySketchMisses"), 1);
      EXPECT_EQ(stat(first, "cudfKeySketchBuildsRequested"), 1);
      EXPECT_EQ(stat(first, "cudfKeySketchHits"), 0);
      EXPECT_EQ(stat(first, "cudfKeySketchRowGroupsTested"), 0);
      EXPECT_EQ(stat(first, "cudfKeySketchRowGroupsSkipped"), 0);
      EXPECT_EQ(
          stat(first, "cudfKvikioCacheHostToDeviceBytes"), bytesToDevice);
      waitForKeySketchBuilds();

      // On, second scan: only the row groups with a match are read.
      task = scanWithFilterAbove(wholeFile(), testCase.filter, scan);
      EXPECT_EQ(stat(task, "cudfKeySketchHits"), 1);
      EXPECT_EQ(stat(task, "cudfKeySketchMisses"), 0);
      EXPECT_EQ(stat(task, "cudfKeySketchBuildsRequested"), 0);
      EXPECT_EQ(stat(task, "cudfKeySketchRowGroupsTested"), kRowGroups);
      EXPECT_EQ(
          stat(task, "cudfKeySketchRowGroupsSkipped"),
          kRowGroups - testCase.matchingRowGroups);
      EXPECT_EQ(
          scanOutputRows(task), testCase.matchingRowGroups * kRowsPerGroup);
      EXPECT_EQ(
          stat(task, "cudfKeySketchSplitsSkipped"),
          testCase.matchingRowGroups == 0 ? 1 : 0);
      if (testCase.matchingRowGroups == 0) {
        // The split ended with its footer: no reader, no read.
        EXPECT_EQ(stat(task, "cudfScanSplitsWithoutRowGroups"), 1);
        EXPECT_EQ(stat(task, "cudfKvikioCacheHostToDeviceBytes"), 0);
      } else if (testCase.matchingRowGroups < kRowGroups) {
        EXPECT_LT(
            stat(task, "cudfKvikioCacheHostToDeviceBytes"), bytesToDevice);
        EXPECT_GT(stat(task, "cudfKvikioCacheHostToDeviceBytes"), 0);
      } else {
        EXPECT_EQ(
            stat(task, "cudfKvikioCacheHostToDeviceBytes"), bytesToDevice);
      }
      // The build that ended is reported once, by the scan that prepares a
      // split next: the scan after the wait here, or a later split of the
      // scan that asked. One file column, one sketch per row group, every
      // value inserted. With decompressed chunks in the host cache the build
      // takes them from there, having been asked for when the scan had put
      // them there; otherwise it reads the file.
      const auto built = [&](const char* name) {
        return stat(first, name) + stat(task, name);
      };
      EXPECT_EQ(built("cudfKeySketchBuildsFinished"), 1);
      EXPECT_EQ(built("cudfKeySketchBuildsFailed"), 0);
      EXPECT_EQ(built("cudfKeySketchBuiltSketches"), kRowGroups);
      EXPECT_EQ(
          built("cudfKeySketchBuiltValues"), kRowGroups * kRowsPerGroup);
      EXPECT_GT(built("cudfKeySketchBuiltBytes"), 0);
      EXPECT_EQ(
          built("cudfKeySketchBuildDecompressedCacheChunks"),
          decompressedCache ? kRowGroups : 0);
      EXPECT_EQ(
          built("cudfKeySketchBuildStorageChunks"),
          decompressedCache ? 0 : kRowGroups);

      // Off again: everything is read, whatever the cache holds.
      scan.enabled = false;
      task = scanWithFilterAbove(wholeFile(), testCase.filter, scan);
      EXPECT_FALSE(hasKeySketchStats(task));
      EXPECT_EQ(scanOutputRows(task), kRowGroups * kRowsPerGroup);
    }
  }
}

// Byte-range splits: a row group goes with the split its first page starts
// in, and each split tests the row groups it owns. A split left without a
// row group ends without a reader; a split that keeps some reads those only.
TEST_F(TableScanTest, keySketchWithSplitsThatOwnSomeRowGroups) {
  constexpr int kRowGroups = 8;
  constexpr vector_size_t kRowsPerGroup = 2'000;
  const auto rowGroups = makeKeySketchRowGroups(kRowGroups, kRowsPerGroup);
  createDuckDbTable(rowGroups);
  const auto file = TempFilePath::create();
  writeKeySketchFile(file->getPath(), rowGroups, common::CompressionKind_ZSTD);
  const auto stat = [](const std::shared_ptr<Task>& task, const char* name) {
    return getTableScanRuntimeStat(task, name);
  };
  // The ids of the first and the last row of row group 2 and one of row
  // group 7.
  const std::string filter =
      "id IN ('key-2-000000', 'key-2-013993', 'key-7-000007')";
  const auto splitsOf = [&](int numSplits) {
    std::vector<std::shared_ptr<ConnectorSplit>> splits;
    const auto fileSize = static_cast<uint64_t>(file->fileSize());
    const auto splitSize = fileSize / numSplits + 1;
    for (int i = 0; i < numSplits; ++i) {
      splits.push_back(makeCudfHiveConnectorSplit(
          file->getPath(),
          file->fileSize(),
          file->fileModifiedTime(),
          i * splitSize,
          splitSize));
    }
    return splits;
  };
  KeySketchScan scan;
  for (const auto numSplits : {3, 16}) {
    SCOPED_TRACE(numSplits);
    // The first scan in splits asks for the build once per split that owns
    // a row group and finds it queued or done from the second on.
    auto task = scanWithFilterAbove(splitsOf(numSplits), filter, scan);
    waitForKeySketchBuilds();
    task = scanWithFilterAbove(splitsOf(numSplits), filter, scan);
    EXPECT_EQ(stat(task, "cudfKeySketchRowGroupsTested"), kRowGroups);
    EXPECT_EQ(stat(task, "cudfKeySketchRowGroupsSkipped"), kRowGroups - 2);
    EXPECT_EQ(scanOutputRows(task), 2 * kRowsPerGroup);
    EXPECT_EQ(stat(task, "cudfKeySketchMisses"), 0);
    // Splits that own row groups and keep none of them. With 16 splits for 8
    // row groups at least 6 of those that own one are left without.
    EXPECT_GE(
        stat(task, "cudfKeySketchSplitsSkipped"), numSplits == 16 ? 6 : 1);
  }
  // The sketches were built once for the file, whatever the splits.
  EXPECT_EQ(
      cudf_velox::connector::hive::ParquetKeySketchCache::instance()
          .stats()
          .numInserts,
      1);
}

// The plan of a lookup by a long list of ids as the coordinator sends it: the
// scan itself carries a range over the ids (the list compacted to its
// smallest and largest value) and the exact list sits in the filter above.
// Statistics and sketches then both leave row groups out, with the
// statistics tested on the host and by cuDF on the device.
TEST_F(TableScanTest, keySketchWithARangeFilterInTheScan) {
  constexpr int kRowGroups = 8;
  constexpr vector_size_t kRowsPerGroup = 2'000;
  const auto rowGroups = makeKeySketchRowGroups(kRowGroups, kRowsPerGroup);
  createDuckDbTable(rowGroups);
  const auto stat = [](const std::shared_ptr<Task>& task, const char* name) {
    return getTableScanRuntimeStat(task, name);
  };
  // Row 1 of row group 2 and row 2 of row group 5. The range between them
  // covers the row groups 2 to 5; the list has a value in the first and the
  // last of those only.
  const std::string lower = "key-2-000007";
  const std::string upper = "key-5-000014";
  const auto filter = fmt::format("id IN ('{}', '{}')", lower, upper);
  for (const bool hostPruning : {true, false}) {
    SCOPED_TRACE(fmt::format("host pruning {}", hostPruning));
    const auto file = TempFilePath::create();
    writeKeySketchFile(
        file->getPath(), rowGroups, common::CompressionKind_ZSTD);
    const auto wholeFile = [&] { return makeCudfHiveConnectorSplits({file}); };
    KeySketchScan scan;
    scan.hostRowGroupPruning = hostPruning;
    scan.scanFilters = [&]() {
      return common::test::SubfieldFiltersBuilder()
          .add(
              "id",
              std::make_unique<common::BytesRange>(
                  lower,
                  /*lowerUnbounded*/ false,
                  /*lowerExclusive*/ false,
                  upper,
                  /*upperUnbounded*/ false,
                  /*upperExclusive*/ false,
                  /*nullAllowed*/ false))
          .build();
    };
    scan.scanFiltersSql = fmt::format("id BETWEEN '{}' AND '{}'", lower, upper);

    // No sketch yet: the range alone decides what is read.
    const auto first = scanWithFilterAbove(wholeFile(), filter, scan);
    EXPECT_EQ(stat(first, "cudfKeySketchMisses"), 1);
    EXPECT_EQ(stat(first, "cudfKeySketchBuildsRequested"), 1);
    EXPECT_EQ(stat(first, "cudfKeySketchRowGroupsSkipped"), 0);
    waitForKeySketchBuilds();

    // With the sketches the row groups 3 and 4, which the range keeps, are
    // left out as well. The sketch test covers every row group of the split,
    // whatever the statistics say about it.
    const auto task = scanWithFilterAbove(wholeFile(), filter, scan);
    EXPECT_EQ(stat(task, "cudfKeySketchHits"), 1);
    EXPECT_EQ(stat(task, "cudfKeySketchRowGroupsTested"), kRowGroups);
    EXPECT_EQ(stat(task, "cudfKeySketchRowGroupsSkipped"), kRowGroups - 2);
    EXPECT_EQ(stat(task, "cudfKeySketchSplitsSkipped"), 0);
    EXPECT_GT(scanOutputRows(task), 0);
    EXPECT_LE(scanOutputRows(task), 2 * kRowsPerGroup);
    EXPECT_LT(scanOutputRows(task), scanOutputRows(first));
    EXPECT_GT(stat(task, "cudfKvikioCacheHostToDeviceBytes"), 0);
    EXPECT_LT(
        stat(task, "cudfKvikioCacheHostToDeviceBytes"),
        stat(first, "cudfKvikioCacheHostToDeviceBytes"));
  }
}

// Sketches belong to one version of a file: its path, size and modification
// time. A split that does not name both the size and the time is not tested
// and asks for no build, so that a file rewritten under its path never meets
// the sketches of the file it replaced.
TEST_F(TableScanTest, keySketchNeedsTheVersionOfTheFile) {
  constexpr int kRowGroups = 4;
  constexpr vector_size_t kRowsPerGroup = 1'000;
  const auto rowGroups = makeKeySketchRowGroups(kRowGroups, kRowsPerGroup);
  createDuckDbTable(rowGroups);
  const auto file = TempFilePath::create();
  writeKeySketchFile(file->getPath(), rowGroups, common::CompressionKind_ZSTD);
  const auto stat = [](const std::shared_ptr<Task>& task, const char* name) {
    return getTableScanRuntimeStat(task, name);
  };
  const std::string filter = "id = 'key-1-000007'";
  KeySketchScan scan;
  scan.decompressedCache = false;

  const auto withoutSize = [&]() {
    return std::vector<std::shared_ptr<ConnectorSplit>>{
        makeCudfHiveConnectorSplit(file->getPath())};
  };
  const auto withoutTime = [&]() {
    return std::vector<std::shared_ptr<ConnectorSplit>>{
        hive::HiveConnectorSplitBuilder(file->getPath())
            .connectorId(kCudfHiveConnectorId)
            .fileFormat(dwio::common::FileFormat::PARQUET)
            .infoColumn("$file_size", fmt::format("{}", file->fileSize()))
            .build()};
  };
  const auto expectUntested = [&](const std::shared_ptr<Task>& task) {
    EXPECT_EQ(stat(task, "cudfKeySketchUntestedSplits"), 1);
    EXPECT_EQ(stat(task, "cudfKeySketchMisses"), 0);
    EXPECT_EQ(stat(task, "cudfKeySketchHits"), 0);
    EXPECT_EQ(stat(task, "cudfKeySketchBuildsRequested"), 0);
    EXPECT_EQ(stat(task, "cudfKeySketchRowGroupsSkipped"), 0);
    EXPECT_EQ(scanOutputRows(task), kRowGroups * kRowsPerGroup);
  };
  expectUntested(scanWithFilterAbove(withoutSize(), filter, scan));
  expectUntested(scanWithFilterAbove(withoutTime(), filter, scan));
  EXPECT_EQ(
      cudf_velox::connector::hive::ParquetKeySketchCache::instance()
          .stats()
          .numPending,
      0);

  // A split that names the version has the sketches built, and the splits
  // that do not name it still read everything.
  auto task =
      scanWithFilterAbove(makeCudfHiveConnectorSplits({file}), filter, scan);
  EXPECT_EQ(stat(task, "cudfKeySketchBuildsRequested"), 1);
  waitForKeySketchBuilds();
  task = scanWithFilterAbove(makeCudfHiveConnectorSplits({file}), filter, scan);
  EXPECT_EQ(stat(task, "cudfKeySketchRowGroupsSkipped"), kRowGroups - 1);
  EXPECT_EQ(scanOutputRows(task), kRowsPerGroup);
  expectUntested(scanWithFilterAbove(withoutSize(), filter, scan));
  expectUntested(scanWithFilterAbove(withoutTime(), filter, scan));
}

// A key column with NULLs: the NULLs are not in the sketches and pass
// neither an equality nor a list. A filter that lets NULLs pass gives no
// hint, so nothing is skipped for it.
TEST_F(TableScanTest, keySketchWithNullableKeyColumn) {
  constexpr int kRowGroups = 6;
  constexpr vector_size_t kRowsPerGroup = 1'500;
  const auto rowGroups = makeKeySketchRowGroups(kRowGroups, kRowsPerGroup);
  createDuckDbTable(rowGroups);
  const auto stat = [](const std::shared_ptr<Task>& task, const char* name) {
    return getTableScanRuntimeStat(task, name);
  };
  KeySketchScan scan;
  for (const bool dictionary : {false, true}) {
    SCOPED_TRACE(dictionary);
    const auto file = TempFilePath::create();
    writeKeySketchFile(
        file->getPath(), rowGroups, common::CompressionKind_SNAPPY, dictionary);
    const auto wholeFile = [&] { return makeCudfHiveConnectorSplits({file}); };

    // Row 1 of row group 3 has an id; row 0 of every row group is NULL.
    const std::string filter = "id_nulls IN ('key-3-000007', 'key-3-000000')";
    const auto first = scanWithFilterAbove(wholeFile(), filter, scan);
    EXPECT_EQ(stat(first, "cudfKeySketchBuildsRequested"), 1);
    waitForKeySketchBuilds();
    auto task = scanWithFilterAbove(wholeFile(), filter, scan);
    EXPECT_EQ(stat(task, "cudfKeySketchRowGroupsTested"), kRowGroups);
    EXPECT_EQ(stat(task, "cudfKeySketchRowGroupsSkipped"), kRowGroups - 1);
    EXPECT_EQ(scanOutputRows(task), kRowsPerGroup);
    // A third of the rows are NULL and were not inserted. The build is
    // reported by the scan after the wait or by the one that asked.
    EXPECT_EQ(
        stat(first, "cudfKeySketchBuiltValues") +
            stat(task, "cudfKeySketchBuiltValues"),
        kRowGroups * (kRowsPerGroup - kRowsPerGroup / 3));

    // Rows with a NULL pass this filter in every row group.
    task = scanWithFilterAbove(
        wholeFile(), "id_nulls = 'key-3-000007' OR id_nulls IS NULL", scan);
    EXPECT_FALSE(hasKeySketchStats(task));
    EXPECT_EQ(scanOutputRows(task), kRowGroups * kRowsPerGroup);

    // Two terms on two columns: each rules out row groups by itself, and a
    // column without sketches yet rules nothing out.
    const std::string both =
        "id_nulls = 'key-3-000007' AND id IN ('key-3-000007', 'key-4-000007')";
    task = scanWithFilterAbove(wholeFile(), both, scan);
    EXPECT_EQ(stat(task, "cudfKeySketchHits"), 1);
    EXPECT_EQ(stat(task, "cudfKeySketchMisses"), 1);
    EXPECT_EQ(stat(task, "cudfKeySketchRowGroupsSkipped"), kRowGroups - 1);
    waitForKeySketchBuilds();
    task = scanWithFilterAbove(wholeFile(), both, scan);
    EXPECT_EQ(stat(task, "cudfKeySketchHits"), 2);
    EXPECT_EQ(stat(task, "cudfKeySketchRowGroupsSkipped"), kRowGroups - 1);
    EXPECT_EQ(scanOutputRows(task), kRowsPerGroup);
  }
}

// The sketches are built from whatever form the key column chunks have: a
// file that holds them uncompressed is walked as it is, with the cache of
// decompressed chunks on and off.
TEST_F(TableScanTest, keySketchOfUncompressedKeyChunks) {
  constexpr int kRowGroups = 5;
  constexpr vector_size_t kRowsPerGroup = 1'000;
  const auto rowGroups = makeKeySketchRowGroups(kRowGroups, kRowsPerGroup);
  createDuckDbTable(rowGroups);
  const auto stat = [](const std::shared_ptr<Task>& task, const char* name) {
    return getTableScanRuntimeStat(task, name);
  };
  const std::string filter = "id = 'key-4-000700'";
  for (const bool decompressedCache : {true, false}) {
    SCOPED_TRACE(decompressedCache);
    const auto file = TempFilePath::create();
    writeKeySketchFile(
        file->getPath(), rowGroups, common::CompressionKind_NONE);
    const auto wholeFile = [&] { return makeCudfHiveConnectorSplits({file}); };
    KeySketchScan scan;
    scan.decompressedCache = decompressedCache;
    const auto first = scanWithFilterAbove(wholeFile(), filter, scan);
    EXPECT_EQ(stat(first, "cudfKeySketchBuildsRequested"), 1);
    waitForKeySketchBuilds();
    const auto task = scanWithFilterAbove(wholeFile(), filter, scan);
    EXPECT_EQ(stat(task, "cudfKeySketchRowGroupsSkipped"), kRowGroups - 1);
    EXPECT_EQ(scanOutputRows(task), kRowsPerGroup);
    // The build is reported by the scan after the wait or by the one that
    // asked.
    const auto built = [&](const char* name) {
      return stat(first, name) + stat(task, name);
    };
    EXPECT_EQ(built("cudfKeySketchBuiltSketches"), kRowGroups);
    // No chunk of this file has a decompressed form in the cache: the build
    // reads the file.
    EXPECT_EQ(built("cudfKeySketchBuildDecompressedCacheChunks"), 0);
    EXPECT_EQ(built("cudfKeySketchBuildStorageChunks"), kRowGroups);
  }
}

// Chunks the builder does not read (V2 data pages here) get no sketch: their
// row groups are read as before, the verdict is cached with the file column
// and the build is not asked for again.
TEST_F(TableScanTest, keySketchLeavesUnreadableChunksAlone) {
  constexpr vector_size_t kRows = 30'000;
  const auto data = makeRowVector(
      {"id", "id_nulls", "payload"},
      {makeFlatVector<std::string>(
           kRows, [](auto row) { return fmt::format("key-{:08}", row); }),
       makeFlatVector<std::string>(
           kRows,
           [](auto row) { return fmt::format("key-{:08}", row); },
           [](auto row) { return row % 3 == 0; }),
       makeFlatVector<int64_t>(kRows, [](auto row) { return row; })});
  createDuckDbTable({data});
  const auto file = TempFilePath::create();
  const auto numRowGroups = writeParquet(
      file->getPath(),
      data,
      cudf::io::compression_type::ZSTD,
      true,
      cudf::io::statistics_freq::STATISTICS_ROWGROUP);
  ASSERT_GT(numRowGroups, 1);
  const auto stat = [](const std::shared_ptr<Task>& task, const char* name) {
    return getTableScanRuntimeStat(task, name);
  };
  const auto wholeFile = [&] { return makeCudfHiveConnectorSplits({file}); };
  const std::string filter = "id = 'key-00000042'";
  KeySketchScan scan;
  auto task = scanWithFilterAbove(wholeFile(), filter, scan);
  EXPECT_EQ(stat(task, "cudfKeySketchBuildsRequested"), 1);
  waitForKeySketchBuilds();
  for (int i = 0; i < 2; ++i) {
    task = scanWithFilterAbove(wholeFile(), filter, scan);
    EXPECT_EQ(stat(task, "cudfKeySketchHits"), 1);
    EXPECT_EQ(stat(task, "cudfKeySketchBuildsRequested"), 0);
    EXPECT_EQ(stat(task, "cudfKeySketchRowGroupsTested"), 0);
    EXPECT_EQ(stat(task, "cudfKeySketchRowGroupsWithoutSketch"), numRowGroups);
    EXPECT_EQ(stat(task, "cudfKeySketchRowGroupsSkipped"), 0);
    EXPECT_EQ(scanOutputRows(task), kRows);
  }
}

// Small splits on the Velox reader (cudf.hive.small-split-cpu-read): a split
// whose row groups hold none of the values ends with its footer, before a
// Velox reader exists for it.
TEST_F(TableScanTest, keySketchEndsSmallSplitsWithoutAMatch) {
  enableSmallSplitCpuRead();
  constexpr int kFiles = 6;
  constexpr vector_size_t kRowsPerFile = 500;
  const auto rowGroups = makeKeySketchRowGroups(kFiles, kRowsPerFile);
  createDuckDbTable(rowGroups);
  std::vector<std::shared_ptr<TempFilePath>> files;
  for (int i = 0; i < kFiles; ++i) {
    files.push_back(TempFilePath::create());
    writeKeySketchFile(
        files.back()->getPath(), {rowGroups[i]}, common::CompressionKind_ZSTD);
  }
  const auto stat = [](const std::shared_ptr<Task>& task, const char* name) {
    return getTableScanRuntimeStat(task, name);
  };
  const std::string filter = "id IN ('key-1-000007', 'key-4-000014')";
  KeySketchScan scan;
  auto task =
      scanWithFilterAbove(makeCudfHiveConnectorSplits(files), filter, scan);
  EXPECT_EQ(stat(task, "cudfScanCpuReadSplits"), kFiles);
  EXPECT_EQ(stat(task, "cudfKeySketchBuildsRequested"), kFiles);
  waitForKeySketchBuilds();
  task = scanWithFilterAbove(makeCudfHiveConnectorSplits(files), filter, scan);
  EXPECT_EQ(stat(task, "cudfKeySketchRowGroupsSkipped"), kFiles - 2);
  EXPECT_EQ(stat(task, "cudfKeySketchSplitsSkipped"), kFiles - 2);
  EXPECT_EQ(stat(task, "cudfScanFooterOnlySplits"), kFiles - 2);
  EXPECT_EQ(stat(task, "cudfScanCpuReadSplits"), 2);
  EXPECT_EQ(scanOutputRows(task), 2 * kRowsPerFile);
}

// Two scans of one split in one query with different filters above them: a
// scan that left row groups out for its own filter must not stand in for the
// other one (Patch 117 shares the read of scans that are alike).
TEST_F(TableScanTest, keySketchScansDoNotShareTheirReads) {
  constexpr int kRowGroups = 4;
  constexpr vector_size_t kRowsPerGroup = 1'000;
  const auto rowGroups = makeKeySketchRowGroups(kRowGroups, kRowsPerGroup);
  createDuckDbTable(rowGroups);
  const auto file = TempFilePath::create();
  writeKeySketchFile(file->getPath(), rowGroups, common::CompressionKind_ZSTD);
  using cudf_velox::connector::hive::CudfHiveConfig;
  const auto rowType =
      ROW({"id", "id_nulls", "payload"}, {VARCHAR(), VARCHAR(), BIGINT()});
  const std::string first = "id = 'key-0-000007'";
  const std::string second = "id = 'key-3-000014'";
  const auto run = [&]() {
    auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
    core::PlanNodeId firstScanId;
    core::PlanNodeId secondScanId;
    const auto branch = [&](const std::string& filter, core::PlanNodeId& id) {
      return PlanBuilder(planNodeIdGenerator, pool_.get())
          .startTableScan()
          .outputType(rowType)
          .tableHandle(makeTableHandle())
          .endTableScan()
          .capturePlanNodeId(id)
          .filter(filter)
          .planNode();
    };
    const auto plan = PlanBuilder(planNodeIdGenerator, pool_.get())
                          .localPartitionRoundRobin(
                              {branch(first, firstScanId),
                               branch(second, secondScanId)})
                          .planNode();
    // Splits that carry the size of the file: sketches are kept per file
    // version.
    const auto split = [&]() {
      return Split(makeCudfHiveConnectorSplit(
          file->getPath(),
          file->fileSize(),
          file->fileModifiedTime(),
          0,
          std::numeric_limits<uint64_t>::max()));
    };
    auto task =
        AssertQueryBuilder(plan, duckDbQueryRunner_)
            .connectorSessionProperty(
                kCudfHiveConnectorId,
                CudfHiveConfig::kUseBufferedInputSession,
                "false")
            .connectorSessionProperty(
                kCudfHiveConnectorId,
                CudfHiveConfig::kKvikioHostCacheEnabledSession,
                "true")
            .connectorSessionProperty(
                kCudfHiveConnectorId,
                CudfHiveConfig::kKeySketchEnabledSession,
                "true")
            .connectorSessionProperty(
                kCudfHiveConnectorId,
                CudfHiveConfig::kKeySketchBitsPerKeySession,
                "64")
            .split(firstScanId, split())
            .split(secondScanId, split())
            .assertResults(fmt::format(
                "SELECT * FROM tmp WHERE {} UNION ALL "
                "SELECT * FROM tmp WHERE {}",
                first,
                second));
    return std::make_pair(
        task, std::vector<core::PlanNodeId>{firstScanId, secondScanId});
  };
  run();
  waitForKeySketchBuilds();
  // With the sketches each scan reads one row group, a different one, and
  // neither takes the rows of the other.
  const auto [task, scanIds] = run();
  EXPECT_EQ(
      sharedScanStat(task, scanIds, "cudfKeySketchRowGroupsSkipped"),
      2 * (kRowGroups - 1));
  EXPECT_EQ(sharedScanStat(task, scanIds, "cudfScanSharedResultHits"), 0);
  EXPECT_EQ(sharedScanStat(task, scanIds, "cudfScanSharedResultPublished"), 0);
}

// Table schemas use lowercase names while the file keeps mixed-case names. The
// filter-only column must still be read so the pushed-down filter can find it.
TEST_F(TableScanTest, mixedCaseFileColumnNames) {
  auto vector = makeRowVector(
      {"Filter_Col", "Value_Col"},
      {makeFlatVector<std::string>({"a", "b", "c", "d"}),
       makeFlatVector<int64_t>({1, 2, 3, 4})});
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), {vector});
  createDuckDbTable({vector});

  auto rowType = ROW({"filter_col", "value_col"}, {VARCHAR(), BIGINT()});
  auto outputType = ROW({"value_col"}, {BIGINT()});
  common::SubfieldFilters subfieldFilters =
      common::test::SubfieldFiltersBuilder()
          .add(
              "filter_col",
              std::make_unique<common::BytesRange>(
                  "b",
                  /*lowerUnbounded*/ false,
                  /*lowerExclusive*/ false,
                  "",
                  /*upperUnbounded*/ true,
                  /*upperExclusive*/ false,
                  /*nullAllowed*/ false))
          .build();
  auto plan =
      PlanBuilder()
          .startTableScan()
          .outputType(outputType)
          .tableHandle(makeTableHandle(
              "parquet_table", rowType, std::move(subfieldFilters), nullptr))
          .assignments(
              facebook::velox::exec::test::HiveConnectorTestBase::
                  allRegularColumns(outputType))
          .endTableScan()
          .planNode();

  AssertQueryBuilder(duckDbQueryRunner_)
      .plan(plan)
      .connectorSessionProperty(
          kCudfHiveConnectorId,
          facebook::velox::connector::hive::HiveConfig::
              kFileColumnNamesReadAsLowerCaseSession,
          "true")
      .splits(makeCudfHiveConnectorSplits({filePath}))
      .assertResults("SELECT Value_Col FROM tmp WHERE Filter_Col >= 'b'");
}

INSTANTIATE_TEST_SUITE_P(
    ,
    TableScanTestParameterized,
    testing::Bool(),
    [](const testing::TestParamInfo<bool>& info) {
      return info.param ? "BufferedInput" : "FileDataSource";
    });

TEST_F(TableScanTest, directBufferInputRawInputBytes) {
  constexpr int kSize = 10;
  auto vector = makeRowVector({
      makeFlatIdentityVector<int64_t>(kSize),
      makeFlatIdentityVector<int64_t>(kSize),
      makeFlatIdentityVector<int64_t>(kSize),
  });
  auto filePath = TempFilePath::create();
  createDuckDbTable({vector});
  writeToFile(filePath->getPath(), {vector});

  auto tableHandle = makeTableHandle();
  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .tableHandle(tableHandle)
                  .outputType(ROW({"c0", "c2"}, {BIGINT(), BIGINT()}))
                  .endTableScan()
                  .planNode();

  std::unordered_map<std::string, std::string> config;
  std::unordered_map<std::string, std::shared_ptr<config::ConfigBase>>
      connectorConfigs = {};
  auto queryCtx = core::QueryCtx::create(
      executor_.get(),
      core::QueryConfig(std::move(config)),
      connectorConfigs,
      nullptr);

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .plan(plan)
                  .splits(makeCudfHiveConnectorSplits({filePath}))
                  .queryCtx(queryCtx)
                  .assertResults("SELECT c0, c2 FROM tmp");

  // A quick sanity check for memory usage reporting. Check that peak total
  // memory usage for the project node is > 0.
  auto planStats = toPlanStats(task->taskStats());
  auto scanNodeId = plan->id();
  auto it = planStats.find(scanNodeId);
  ASSERT_TRUE(it != planStats.end());
  auto rawInputBytes = it->second.rawInputBytes;
  // Reduced from 500 to 400 as cudf CudfHive writer seems to be writing smaller
  // files.
  ASSERT_GE(rawInputBytes, 400);

  const auto runtimeStats = getTableScanRuntimeStats(task);
  assertStorageReadStats(runtimeStats, filePath->fileSize());
  ASSERT_GT(runtimeStats.at("totalScanTime").sum, 0);
  ASSERT_GT(runtimeStats.at("ioWaitWallNanos").sum, 0);
}

// The split's size differs from the file's so that the assertion tells which
// one the scan reports. Local opens take the size from the file itself.
TEST_F(TableScanTest, rawInputBytesFromSplitFileSize) {
  using cudf_velox::connector::hive::CudfHiveConfig;
  auto vectors = makeVectors(2, 100);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);
  const int64_t fileSize = filePath->fileSize();
  const int64_t splitFileSize = fileSize + 4'096;

  struct FileSizeSource {
    std::string name;
    std::function<void(hive::HiveConnectorSplitBuilder&)> setFileSize;
    int64_t expectedRawInputBytes;
  };
  const std::vector<FileSizeSource> fileSizeSources = {
      {"none", [](auto&) {}, fileSize},
      {"$file_size",
       [&](auto& builder) {
         builder.infoColumn("$file_size", std::to_string(splitFileSize));
       },
       splitFileSize},
      {"properties",
       [&](auto& builder) {
         builder.fileProperties(FileProperties{.fileSize = splitFileSize});
       },
       splitFileSize},
  };

  for (const auto* useBufferedInput : {"true", "false"}) {
    for (const auto& source : fileSizeSources) {
      SCOPED_TRACE(
          fmt::format(
              "use_buffered_input={} file size from {}",
              useBufferedInput,
              source.name));
      // A scan consumes its split, so every case builds a fresh one.
      hive::HiveConnectorSplitBuilder builder(filePath->getPath());
      builder.connectorId(kCudfHiveConnectorId)
          .fileFormat(dwio::common::FileFormat::PARQUET);
      source.setFileSize(builder);
      auto task = AssertQueryBuilder(tableScanNode(), duckDbQueryRunner_)
                      .connectorSessionProperty(
                          kCudfHiveConnectorId,
                          CudfHiveConfig::kUseBufferedInputSession,
                          useBufferedInput)
                      .split(builder.build())
                      .assertResults("SELECT * FROM tmp");
      EXPECT_EQ(
          getTableScanStats(task).rawInputBytes, source.expectedRawInputBytes);
    }
  }
}

TEST_P(TableScanTestParameterized, scanOnNonDefaultGpu) {
  int deviceCount = 0;
  ASSERT_EQ(cudaSuccess, cudaGetDeviceCount(&deviceCount));
  if (deviceCount < 2) {
    GTEST_SKIP() << "Requires two GPUs";
  }

  int originalDevice = -1;
  ASSERT_EQ(cudaSuccess, cudaGetDevice(&originalDevice));
  const int selectedDevice = originalDevice == 0 ? 1 : 0;
  ensureCudaContextForThread();
  unregisterCudf();
  SCOPE_EXIT {
    unregisterCudf();
    EXPECT_EQ(cudaSuccess, cudaSetDevice(originalDevice));
    registerCudf();
  };
  ASSERT_EQ(cudaSuccess, cudaSetDevice(selectedDevice));
  registerCudf();
  // Verify re-registration rebinds a thread still using the previous device.
  ASSERT_EQ(cudaSuccess, cudaSetDevice(originalDevice));
  ensureCudaContextForThread();
  int boundDevice = -1;
  ASSERT_EQ(cudaSuccess, cudaGetDevice(&boundDevice));
  ASSERT_EQ(selectedDevice, boundDevice);
  auto config = std::unordered_map<std::string, std::string>{
      {facebook::velox::cudf_velox::connector::hive::CudfHiveConfig::
           kUseBufferedInput,
       GetParam() ? "true" : "false"}};
  resetCudfHiveConnector(
      std::make_shared<config::ConfigBase>(std::move(config)));

  auto filePaths = makeFilePaths(10);
  auto vectors = makeVectors(10, 1'000);
  for (auto i = 0; i < vectors.size(); ++i) {
    writeToFile(filePaths[i]->getPath(), vectors[i]);
  }
  createDuckDbTable(vectors);

  auto plan = tableScanNode();
  auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                  .config(core::QueryConfig::kMaxSplitPreloadPerDriver, "10")
                  .splits(makeCudfHiveConnectorSplits(filePaths))
                  .assertResults("SELECT * FROM tmp");

  auto planStats = toPlanStats(task->taskStats());
  const auto& customStats = planStats.at(plan->id()).customStats;
  ASSERT_EQ(customStats.count(std::string(TableScan::kPreloadedSplits)), 1);
  EXPECT_EQ(
      customStats.at(std::string(TableScan::kPreloadedSplits)).sum,
      filePaths.size());
}

TEST_F(TableScanTest, columnAliases) {
  auto vectors = makeVectors(1, 1'000);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);

  std::string tableName = "t";
  std::unordered_map<std::string, std::string> aliases = {{"a", "c0"}};
  auto outputType = ROW({"a"}, {INTEGER()});
  auto tableHandle = makeTableHandle();
  auto op = PlanBuilder(pool_.get())
                .startTableScan()
                .tableHandle(tableHandle)
                .tableName(tableName)
                .outputType(outputType)
                .columnAliases(aliases)
                .endTableScan()
                .planNode();
  assertQuery(op, {filePath}, "SELECT c0 FROM tmp");
}

// Partition keys are not in the data file: the scan materializes each from
// the split's partition value, typed per its column handle, wherever the
// output puts it.
TEST_F(TableScanTest, partitionedTable) {
  auto rowType = ROW({"c0", "c1"}, {BIGINT(), DOUBLE()});
  auto vectors = makeVectors(10, 1'000, rowType);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);

  const auto scan =
      [&](const RowTypePtr& outputType,
          const facebook::velox::connector::ColumnHandleMap& assignments) {
        return PlanBuilder(pool_.get())
            .startTableScan()
            .connectorId(kCudfHiveConnectorId)
            .outputType(outputType)
            .assignments(assignments)
            .endTableScan()
            .planNode();
      };

  // Scans a split in the partition 'partitionValue' of a key of
  // 'partitionType', expecting 'expectedValueSql' for the key. A split is
  // consumed by the task it is added to, so each scan gets its own.
  const auto assertPartitionedScan =
      [&](const TypePtr& partitionType,
          const std::optional<std::string>& partitionValue,
          const std::string& expectedValueSql) {
        SCOPED_TRACE(
            fmt::format(
                "{} key {}",
                partitionType->toString(),
                partitionValue.value_or("null")));
        const auto makeSplit = [&]() {
          return makePartitionedSplit(
              filePath->getPath(), {{"pkey", partitionValue}});
        };
        const facebook::velox::connector::ColumnHandleMap assignments = {
            {"pkey",
             HiveConnectorTestBase::partitionKey("pkey", partitionType)},
            {"c0", HiveConnectorTestBase::regularColumn("c0", BIGINT())},
            {"c1", HiveConnectorTestBase::regularColumn("c1", DOUBLE())}};

        // The key at every output position.
        assertQuery(
            scan(
                ROW({"pkey", "c0", "c1"}, {partitionType, BIGINT(), DOUBLE()}),
                assignments),
            makeSplit(),
            fmt::format("SELECT {}, c0, c1 FROM tmp", expectedValueSql));
        assertQuery(
            scan(
                ROW({"c0", "pkey", "c1"}, {BIGINT(), partitionType, DOUBLE()}),
                assignments),
            makeSplit(),
            fmt::format("SELECT c0, {}, c1 FROM tmp", expectedValueSql));
        assertQuery(
            scan(
                ROW({"c0", "c1", "pkey"}, {BIGINT(), DOUBLE(), partitionType}),
                assignments),
            makeSplit(),
            fmt::format("SELECT c0, c1, {} FROM tmp", expectedValueSql));
        // The key alone: nothing is read from the file but its row count.
        assertQuery(
            scan(ROW({"pkey"}, {partitionType}), assignments),
            makeSplit(),
            fmt::format("SELECT {} FROM tmp", expectedValueSql));
      };

  // A value is parsed per the key's type.
  assertPartitionedScan(VARCHAR(), "2020-11-01", "'2020-11-01'");
  assertPartitionedScan(BIGINT(), "123456789123456789", "'123456789123456789'");
  assertPartitionedScan(INTEGER(), "123456789", "'123456789'");
  assertPartitionedScan(SMALLINT(), "1", "'1'");
  assertPartitionedScan(TINYINT(), "1", "'1'");
  assertPartitionedScan(BOOLEAN(), "0", "'0'");
  assertPartitionedScan(REAL(), "3.5", "'3.5'");
  assertPartitionedScan(DOUBLE(), "3.5", "'3.5'");
  assertPartitionedScan(
      DECIMAL(10, 2), "1234.56", "CAST(1234.56 AS DECIMAL(10, 2))");
  assertPartitionedScan(DATE(), "2023-10-27", "'2023-10-27'");
  // A NULL value, whatever the type.
  for (const auto& type :
       std::vector<TypePtr>{VARCHAR(), BIGINT(), DATE(), TIMESTAMP()}) {
    assertPartitionedScan(type, std::nullopt, "null");
  }

  {
    // A split read in several batches carries the key in each of them.
    SCOPED_TRACE("several batches");
    auto plan = scan(
        ROW({"pkey", "c0", "c1"}, {VARCHAR(), BIGINT(), DOUBLE()}),
        {{"pkey", HiveConnectorTestBase::partitionKey("pkey", VARCHAR())},
         {"c0", HiveConnectorTestBase::regularColumn("c0", BIGINT())},
         {"c1", HiveConnectorTestBase::regularColumn("c1", DOUBLE())}});
    auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                    .connectorSessionProperty(
                        kCudfHiveConnectorId,
                        cudf_velox::connector::hive::CudfHiveConfig::
                            kMaxChunkReadLimitSession,
                        "8192")
                    .connectorSessionProperty(
                        kCudfHiveConnectorId,
                        cudf_velox::connector::hive::CudfHiveConfig::
                            kMaxPassReadLimitSession,
                        "32768")
                    .splits({makePartitionedSplit(
                        filePath->getPath(), {{"pkey", "a"}})})
                    .assertResults("SELECT 'a', c0, c1 FROM tmp");
    const auto planStats = toPlanStats(task->taskStats());
    EXPECT_GT(
        planStats.at(plan->id()).operatorStatsFor("TableScan").outputVectors,
        1);
  }

  {
    // A DATE value is a count of days since the epoch when its handle says so.
    SCOPED_TRACE("days since epoch");
    const facebook::velox::connector::ColumnHandleMap assignments = {
        {"pkey",
         std::make_shared<hive::HiveColumnHandle>(
             "pkey",
             hive::HiveColumnHandle::ColumnType::kPartitionKey,
             DATE(),
             DATE(),
             std::vector<common::Subfield>{},
             hive::HiveColumnHandle::ColumnParseParameters{
                 hive::HiveColumnHandle::ColumnParseParameters::
                     kDaysSinceEpoch})},
        {"c0", HiveConnectorTestBase::regularColumn("c0", BIGINT())}};
    assertQuery(
        scan(ROW({"pkey", "c0"}, {DATE(), BIGINT()}), assignments),
        makePartitionedSplit(filePath->getPath(), {{"pkey", "19657"}}),
        "SELECT '2023-10-27', c0 FROM tmp");
  }

  {
    // A TIMESTAMP value is local time or UTC, as the session says.
    SCOPED_TRACE("local time");
    const std::string partitionValue = "2023-10-27 00:12:35";
    auto plan = scan(
        ROW({"pkey", "c0"}, {TIMESTAMP(), BIGINT()}),
        {{"pkey", HiveConnectorTestBase::partitionKey("pkey", TIMESTAMP())},
         {"c0", HiveConnectorTestBase::regularColumn("c0", BIGINT())}});
    const auto utcTimestamp =
        util::fromTimestampString(
            StringView(partitionValue), util::TimestampParseMode::kPrestoCast)
            .thenOrThrow(std::identity{}, [&](const Status& status) {
              VELOX_USER_FAIL("{}", status.message());
            });
    auto localTimestamp = utcTimestamp;
    localTimestamp.toGMT(Timestamp::defaultTimezone());
    for (const auto& [asLocalTime, expected] :
         {std::pair{false, utcTimestamp}, std::pair{true, localTimestamp}}) {
      AssertQueryBuilder(plan, duckDbQueryRunner_)
          .connectorSessionProperty(
              kCudfHiveConnectorId,
              hive::HiveConfig::kReadTimestampPartitionValueAsLocalTimeSession,
              asLocalTime ? "true" : "false")
          .splits({makePartitionedSplit(
              filePath->getPath(), {{"pkey", partitionValue}})})
          .assertResults(
              fmt::format("SELECT '{}', c0 FROM tmp", expected.toString()));
    }
  }

  {
    // An output name need not be the key's name, a key may be projected under
    // several names, and a key the split carries but no handle requests is
    // ignored.
    SCOPED_TRACE("alias");
    const auto makeSplit = [&]() {
      return makePartitionedSplit(filePath->getPath(), {{"ds", "2021-12-02"}});
    };
    assertQuery(
        scan(
            ROW({"a", "ds_alias"}, {BIGINT(), VARCHAR()}),
            {{"a", HiveConnectorTestBase::regularColumn("c0", BIGINT())},
             {"ds_alias",
              HiveConnectorTestBase::partitionKey("ds", VARCHAR())}}),
        makeSplit(),
        "SELECT c0, '2021-12-02' FROM tmp");
    assertQuery(
        scan(
            ROW({"ds_alias", "a", "ds"}, {VARCHAR(), BIGINT(), VARCHAR()}),
            {{"a", HiveConnectorTestBase::regularColumn("c0", BIGINT())},
             {"ds_alias", HiveConnectorTestBase::partitionKey("ds", VARCHAR())},
             {"ds", HiveConnectorTestBase::partitionKey("ds", VARCHAR())}}),
        makeSplit(),
        "SELECT '2021-12-02', c0, '2021-12-02' FROM tmp");
    assertQuery(
        scan(
            ROW({"a"}, {BIGINT()}),
            {{"a", HiveConnectorTestBase::regularColumn("c0", BIGINT())}}),
        makeSplit(),
        "SELECT c0 FROM tmp");
  }
}

// A TIMESTAMP partition key takes the type the reader gives file timestamps,
// whatever unit cuDF expressions default to, so an expression can combine the
// two.
TEST_F(TableScanTest, partitionTimestampMixedWithFileTimestamp) {
  auto& config = CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };

  auto input = makeRowVector(
      {"flag", "file_ts"},
      {makeFlatVector<bool>({true, false}),
       makeFlatVector<Timestamp>(
           {Timestamp(1'700'000'000, 0), Timestamp(1'700'000'001, 0)})});
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), input);
  const auto outputType =
      ROW({"flag", "file_ts", "partition_ts"},
          {BOOLEAN(), TIMESTAMP(), TIMESTAMP()});
  const auto fileValues = makeRowVector({input->childAt(1)});
  const auto caseValues = makeRowVector({makeFlatVector<Timestamp>(
      {Timestamp(1'577'836'800, 0), Timestamp(1'700'000'001, 0)})});

  // The reader's timestamp type is pinned to a unit distinct from both default
  // units below, so each scan proves the key follows the reader rather than a
  // fixed unit. The connector and session settings take the enumerator's
  // integer value.
  const auto readerTimestampType = std::to_string(
      static_cast<int32_t>(cudf::type_id::TIMESTAMP_MICROSECONDS));

  // Projects 'projection' over the file and partition timestamps of a split
  // in the partition 'partitionValue', expecting 'expected'. The session pins
  // the reader's timestamp type to 'sessionTimestampType' when that is set.
  const auto check = [&](const std::string& projection,
                         const std::optional<std::string>& partitionValue,
                         const RowVectorPtr& expected,
                         const std::optional<std::string>&
                             sessionTimestampType) {
    SCOPED_TRACE(projection);
    auto plan =
        PlanBuilder(pool_.get())
            .startTableScan()
            .connectorId(kCudfHiveConnectorId)
            .outputType(outputType)
            .assignments(
                {{"flag",
                  HiveConnectorTestBase::regularColumn("flag", BOOLEAN())},
                 {"file_ts",
                  HiveConnectorTestBase::regularColumn("file_ts", TIMESTAMP())},
                 {"partition_ts",
                  HiveConnectorTestBase::partitionKey(
                      "partition_ts", TIMESTAMP())}})
            .endTableScan()
            .project({projection})
            .planNode();
    AssertQueryBuilder builder(plan, duckDbQueryRunner_);
    builder.connectorSessionProperty(
        kCudfHiveConnectorId,
        hive::HiveConfig::kReadTimestampPartitionValueAsLocalTimeSession,
        "false");
    if (sessionTimestampType.has_value()) {
      builder.connectorSessionProperty(
          kCudfHiveConnectorId,
          cudf_velox::connector::hive::CudfHiveConfig::kTimestampTypeSession,
          *sessionTimestampType);
    }
    builder
        .splits({makePartitionedSplit(
            filePath->getPath(), {{"partition_ts", partitionValue}})})
        .assertResults(expected);
  };

  for (const auto& [unit, label] :
       {std::pair{cudf::type_id::TIMESTAMP_MILLISECONDS, "ms default unit"},
        std::pair{cudf::type_id::TIMESTAMP_NANOSECONDS, "ns default unit"}}) {
    SCOPED_TRACE(label);
    config.timestampUnit = unit;
    check("file_ts", std::nullopt, fileValues, readerTimestampType);
    check(
        "coalesce(partition_ts, file_ts)",
        std::nullopt,
        fileValues,
        readerTimestampType);
    check(
        "CASE WHEN flag THEN partition_ts ELSE file_ts END",
        "2020-01-01 00:00:00",
        caseValues,
        readerTimestampType);
  }

  // Without a session timestamp type, the key follows the connector's
  // parquet.reader.timestamp-type.
  {
    SCOPED_TRACE("connector timestamp type");
    config.timestampUnit = cudf::type_id::TIMESTAMP_MILLISECONDS;
    resetCudfHiveConnector(
        std::make_shared<config::ConfigBase>(
            std::unordered_map<std::string, std::string>{
                {cudf_velox::connector::hive::CudfHiveConfig::kTimestampType,
                 readerTimestampType}}));
    check(
        "coalesce(partition_ts, file_ts)",
        /*partitionValue=*/std::nullopt,
        fileValues,
        /*sessionTimestampType=*/std::nullopt);
  }
}

// A pushed-down filter on a partition key is decided once per split from the
// split's partition value: a split it rejects is skipped without being read.
TEST_F(TableScanTest, partitionKeyFilter) {
  auto rowType = ROW({"c0", "c1"}, {BIGINT(), DOUBLE()});
  auto vectors = makeVectors(5, 1'000, rowType);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);

  using PartitionKeys =
      std::unordered_map<std::string, std::optional<std::string>>;
  // The same file in the partitions 'a', 'b' and NULL. A split is consumed by
  // the task it is added to, so each scan gets fresh ones.
  std::vector<PartitionKeys> partitions = {
      PartitionKeys{{"ds", "a"}},
      PartitionKeys{{"ds", "b"}},
      PartitionKeys{{"ds", std::nullopt}}};
  const auto makeSplits = [&]() {
    std::vector<std::shared_ptr<facebook::velox::connector::ConnectorSplit>>
        splits;
    for (const auto& partition : partitions) {
      splits.push_back(makePartitionedSplit(filePath->getPath(), partition));
    }
    return splits;
  };
  facebook::velox::connector::ColumnHandleMap assignments = {
      {"c0", HiveConnectorTestBase::regularColumn("c0", BIGINT())},
      {"ds", HiveConnectorTestBase::partitionKey("ds", VARCHAR())}};

  // Scans the partitions with 'filter' on the key, checking the rows and how
  // many splits were skipped. The table schema lists the file columns only.
  const auto assertFilteredScan = [&](std::unique_ptr<common::Filter> filter,
                                      const RowTypePtr& outputType,
                                      const std::string& expectedSql,
                                      int64_t expectedSkippedSplits) {
    auto plan = PlanBuilder(pool_.get())
                    .startTableScan()
                    .outputType(outputType)
                    .tableHandle(makeTableHandle(
                        "parquet_table",
                        rowType,
                        common::test::SubfieldFiltersBuilder()
                            .add("ds", std::move(filter))
                            .build()))
                    .assignments(assignments)
                    .endTableScan()
                    .planNode();
    auto task = OperatorTestBase::assertQuery(plan, makeSplits(), expectedSql);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "skippedSplits"), expectedSkippedSplits);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "processedSplits"),
        static_cast<int64_t>(partitions.size()) - expectedSkippedSplits);
  };

  {
    SCOPED_TRACE("ds = 'a'");
    assertFilteredScan(
        std::make_unique<common::BytesValues>(
            std::vector<std::string>{"a"}, false),
        ROW({"c0", "ds"}, {BIGINT(), VARCHAR()}),
        "SELECT c0, 'a' FROM tmp",
        2);
  }
  {
    SCOPED_TRACE("ds IS NULL");
    assertFilteredScan(
        std::make_unique<common::IsNull>(),
        ROW({"c0", "ds"}, {BIGINT(), VARCHAR()}),
        "SELECT c0, null FROM tmp",
        2);
  }
  {
    // The key need not be projected.
    SCOPED_TRACE("ds IS NOT NULL");
    assertFilteredScan(
        std::make_unique<common::IsNotNull>(),
        ROW({"c0"}, {BIGINT()}),
        "SELECT c0 FROM tmp UNION ALL SELECT c0 FROM tmp",
        1);
  }
  {
    SCOPED_TRACE("ds = 'b' OR ds IS NULL");
    assertFilteredScan(
        std::make_unique<common::BytesValues>(
            std::vector<std::string>{"b"}, true),
        ROW({"c0"}, {BIGINT()}),
        "SELECT c0 FROM tmp UNION ALL SELECT c0 FROM tmp",
        1);
  }
  {
    // A key the split does not carry is NULL.
    SCOPED_TRACE("missing key");
    partitions = {PartitionKeys{}};
    assertFilteredScan(
        std::make_unique<common::IsNull>(),
        ROW({"c0"}, {BIGINT()}),
        "SELECT c0 FROM tmp",
        0);
    assertFilteredScan(
        std::make_unique<common::BytesValues>(
            std::vector<std::string>{"a"}, false),
        ROW({"c0"}, {BIGINT()}),
        "SELECT c0 FROM tmp WHERE false",
        1);
  }
  {
    // A typed key with a range filter: ds > DATE '2020-09-01' over day counts.
    SCOPED_TRACE("date range");
    partitions = {
        PartitionKeys{{"ds", "19657"}}, PartitionKeys{{"ds", "18000"}}};
    assignments["ds"] = std::make_shared<hive::HiveColumnHandle>(
        "ds",
        hive::HiveColumnHandle::ColumnType::kPartitionKey,
        DATE(),
        DATE(),
        std::vector<common::Subfield>{},
        hive::HiveColumnHandle::ColumnParseParameters{
            hive::HiveColumnHandle::ColumnParseParameters::kDaysSinceEpoch});
    assertFilteredScan(
        std::make_unique<common::BigintRange>(
            18506, std::numeric_limits<int64_t>::max(), false),
        ROW({"c0", "ds"}, {BIGINT(), DATE()}),
        "SELECT c0, '2023-10-27' FROM tmp",
        1);
  }
  {
    // A key only the filter references comes with the table handle's filter
    // column handles.
    SCOPED_TRACE("filter column handle");
    partitions = {PartitionKeys{{"ds", "a"}}, PartitionKeys{{"ds", "b"}}};
    auto tableHandle = std::make_shared<hive::HiveTableHandle>(
        kCudfHiveConnectorId,
        "parquet_table",
        common::test::SubfieldFiltersBuilder()
            .add(
                "ds",
                std::make_unique<common::BytesValues>(
                    std::vector<std::string>{"a"}, false))
            .build(),
        nullptr,
        rowType,
        std::vector<std::string>{},
        std::unordered_map<std::string, std::string>{},
        std::vector<hive::HiveColumnHandlePtr>{
            HiveConnectorTestBase::partitionKey("ds", VARCHAR())});
    auto plan =
        PlanBuilder(pool_.get())
            .startTableScan()
            .outputType(ROW({"c0"}, {BIGINT()}))
            .tableHandle(tableHandle)
            .assignments(
                {{"c0", HiveConnectorTestBase::regularColumn("c0", BIGINT())}})
            .endTableScan()
            .planNode();
    auto task =
        OperatorTestBase::assertQuery(plan, makeSplits(), "SELECT c0 FROM tmp");
    EXPECT_EQ(getTableScanRuntimeStat(task, "skippedSplits"), 1);
  }
  {
    // The decision on a split prepared ahead of time carries over to the
    // driver that adopts it.
    SCOPED_TRACE("preloaded splits");
    partitions.clear();
    for (int i = 0; i < 3; ++i) {
      partitions.insert(
          partitions.end(),
          {PartitionKeys{{"ds", "a"}},
           PartitionKeys{{"ds", "b"}},
           PartitionKeys{{"ds", std::nullopt}}});
    }
    assignments["ds"] = HiveConnectorTestBase::partitionKey("ds", VARCHAR());
    auto plan = PlanBuilder(pool_.get())
                    .startTableScan()
                    .outputType(ROW({"c0", "ds"}, {BIGINT(), VARCHAR()}))
                    .tableHandle(makeTableHandle(
                        "parquet_table",
                        rowType,
                        common::test::SubfieldFiltersBuilder()
                            .add(
                                "ds",
                                std::make_unique<common::BytesValues>(
                                    std::vector<std::string>{"a"}, false))
                            .build()))
                    .assignments(assignments)
                    .endTableScan()
                    .singleAggregation({"ds"}, {"count(1)"})
                    .planNode();
    auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                    .config(core::QueryConfig::kMaxSplitPreloadPerDriver, "4")
                    .splits(makeSplits())
                    .assertResults("SELECT 'a', 3 * count(*) FROM tmp");
    EXPECT_EQ(getTableScanRuntimeStat(task, "skippedSplits"), 6);
    EXPECT_EQ(getTableScanRuntimeStat(task, "processedSplits"), 3);
  }
}

// The remaining filter sees a partition key as a constant column of the split,
// whether or not the key is projected and whether or not a file column is
// read along with it.
TEST_F(TableScanTest, partitionKeyRemainingFilter) {
  auto rowType = ROW({"c0", "c1"}, {BIGINT(), DOUBLE()});
  auto vectors = makeVectors(5, 1'000, rowType);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);

  // The same file in the partitions 'a' and 'bb'. A split is consumed by the
  // task it is added to, so each scan gets fresh ones.
  const auto makeSplits = [&]() {
    return std::vector<
        std::shared_ptr<facebook::velox::connector::ConnectorSplit>>{
        makePartitionedSplit(filePath->getPath(), {{"ds", "a"}}),
        makePartitionedSplit(filePath->getPath(), {{"ds", "bb"}})};
  };
  const facebook::velox::connector::ColumnHandleMap assignments = {
      {"c0", HiveConnectorTestBase::regularColumn("c0", BIGINT())},
      {"c1", HiveConnectorTestBase::regularColumn("c1", DOUBLE())},
      {"ds", HiveConnectorTestBase::partitionKey("ds", VARCHAR())}};
  // The filter is parsed against the table schema, which lists the key here.
  const auto dataColumns =
      ROW({"c0", "c1", "ds"}, {BIGINT(), DOUBLE(), VARCHAR()});

  const auto assertFilteredScan = [&](const RowTypePtr& outputType,
                                      const std::string& remainingFilter,
                                      const std::string& expectedSql,
                                      int64_t expectedSkippedSplits) {
    SCOPED_TRACE(remainingFilter);
    auto plan = PlanBuilder(pool_.get())
                    .startTableScan()
                    .connectorId(kCudfHiveConnectorId)
                    .outputType(outputType)
                    .dataColumns(dataColumns)
                    .assignments(assignments)
                    .remainingFilter(remainingFilter)
                    .endTableScan()
                    .planNode();
    auto task = OperatorTestBase::assertQuery(plan, makeSplits(), expectedSql);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "skippedSplits"), expectedSkippedSplits);
  };

  // A filter over the key and a file column runs after the read, with the key
  // projected or not.
  assertFilteredScan(
      ROW({"c0", "ds"}, {BIGINT(), VARCHAR()}),
      "ds = 'a' OR c0 > 500",
      "SELECT c0, 'a' FROM tmp UNION ALL "
      "SELECT c0, 'bb' FROM tmp WHERE c0 > 500",
      0);
  assertFilteredScan(
      ROW({"c1"}, {DOUBLE()}),
      "ds = 'a' OR c0 > 500",
      "SELECT c1 FROM tmp UNION ALL SELECT c1 FROM tmp WHERE c0 > 500",
      0);
  // A comparison of the key alone is decided per split.
  assertFilteredScan(
      ROW({"c0"}, {BIGINT()}), "ds = 'bb'", "SELECT c0 FROM tmp", 1);
  // Any other filter on the key alone runs over the materialized key, even
  // when no file column is read.
  assertFilteredScan(
      ROW({"c0"}, {BIGINT()}), "length(ds) = 2", "SELECT c0 FROM tmp", 0);
  assertFilteredScan(
      ROW({"ds"}, {VARCHAR()}), "length(ds) = 2", "SELECT 'bb' FROM tmp", 0);
}

// A split round-trips through its serialized form with its partition keys,
// NULL ones included.
TEST_F(TableScanTest, partitionedSplitSerde) {
  auto split = CudfHiveConnectorSplitBuilder("/path/to/file.parquet")
                   .infoColumn("$file_size", "123")
                   .partitionKey("ds", "2021-12-02")
                   .partitionKey("region", std::nullopt)
                   .build();
  auto copy = cudf_velox::connector::hive::CudfHiveConnectorSplit::create(
      split->serialize());
  EXPECT_EQ(copy->filePath, split->filePath);
  EXPECT_EQ(copy->infoColumns, split->infoColumns);
  EXPECT_EQ(copy->partitionKeys, split->partitionKeys);
}

TEST_F(TableScanTest, filterPushdown) {
  auto rowType =
      ROW({"c0", "c1", "c2", "c3"}, {TINYINT(), BIGINT(), DOUBLE(), BOOLEAN()});
  auto filePaths = makeFilePaths(10);
  auto vectors = makeVectors(10, 1'000, rowType);
  for (int32_t i = 0; i < vectors.size(); i++) {
    writeToFile(filePaths[i]->getPath(), vectors[i]);
  }
  createDuckDbTable(vectors);

  // c1 >= 0 or null and c3 is true
  common::SubfieldFilters subfieldFilters =
      common::test::SubfieldFiltersBuilder()
          .add(
              "c1",
              std::make_unique<common::BigintRange>(
                  int64_t(0), std::numeric_limits<int64_t>::max(), true))
          .add("c3", std::make_unique<common::BoolValue>(true, false))
          .build();

  auto tableHandle = makeTableHandle(
      "parquet_table", rowType, std::move(subfieldFilters), nullptr);

  auto assignments =
      facebook::velox::exec::test::HiveConnectorTestBase::allRegularColumns(
          rowType);

  auto task = assertQuery(
      PlanBuilder()
          .startTableScan()
          .outputType(ROW({"c1", "c3", "c0"}, {BIGINT(), BOOLEAN(), TINYINT()}))
          .tableHandle(tableHandle)
          .assignments(assignments)
          .endTableScan()
          .planNode(),
      filePaths,
      "SELECT c1, c3, c0 FROM tmp WHERE (c1 >= 0 OR c1 IS NULL) AND c3");

  auto tableScanStats = getTableScanStats(task);
  // EXPECT_EQ(tableScanStats.rawInputRows, 10'000);
  // EXPECT_LT(tableScanStats.inputRows, tableScanStats.rawInputRows);
  EXPECT_EQ(tableScanStats.inputRows, tableScanStats.outputRows);

  // Repeat the same but do not project out the filtered columns.
  assignments.clear();
  assignments["c0"] =
      facebook::velox::exec::test::HiveConnectorTestBase::regularColumn(
          "c0", TINYINT());
  assertQuery(
      PlanBuilder()
          .startTableScan()
          .outputType(ROW({"c0"}, {TINYINT()}))
          .tableHandle(tableHandle)
          .assignments(assignments)
          .endTableScan()
          .planNode(),
      filePaths,
      "SELECT c0 FROM tmp WHERE (c1 >= 0 OR c1 IS NULL) AND c3");

  // Count with no projections, however the filter columns c1 and c3 are still
  // read.
  assignments.clear();
  assertQuery(
      PlanBuilder()
          .startTableScan()
          .outputType(ROW({}, {}))
          .tableHandle(tableHandle)
          .assignments(assignments)
          .endTableScan()
          .singleAggregation({}, {"count(1)"})
          .planNode(),
      filePaths,
      "SELECT count(*) FROM tmp WHERE (c1 >= 0 OR c1 IS NULL) AND c3");

  // Do the same for count, no filter, no projections. Only the footer is read.
  assignments.clear();
  tableHandle = makeTableHandle("parquet_table", rowType);
  assertQuery(
      PlanBuilder()
          .startTableScan()
          .outputType(ROW({}, {}))
          .tableHandle(tableHandle)
          .assignments(assignments)
          .endTableScan()
          .singleAggregation({}, {"count(1)"})
          .planNode(),
      filePaths,
      "SELECT count(*) FROM tmp");
}

// Presto pushes an equality on a column into the scan and re-creates the
// column above it as a constant projection. When the scan reads no other
// column, that projection sits over a zero-column input and still runs on the
// GPU, filled to the row count of each batch.
TEST_F(TableScanTest, constantProjectionOverZeroColumnScan) {
  auto rowType = ROW({"c0", "c1"}, {BIGINT(), VARCHAR()});
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({1, 2, 3, 4, 5}),
       makeFlatVector<std::string>({"a", "b", "a", "c", "a"})});
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), data);

  common::SubfieldFilters subfieldFilters =
      common::test::SubfieldFiltersBuilder()
          .add(
              "c1",
              std::make_unique<common::BytesValues>(
                  std::vector<std::string>{"a"}, false))
          .build();
  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .outputType(ROW({}, {}))
                  .tableHandle(makeTableHandle(
                      "parquet_table", rowType, std::move(subfieldFilters)))
                  .endTableScan()
                  .project({"'a' AS c1"})
                  .singleAggregation({"c1"}, {"count(1)"})
                  .planNode();

  std::shared_ptr<Task> task;
  auto result = AssertQueryBuilder(plan)
                    .split(makeCudfHiveSplit(filePath->getPath()))
                    .copyResults(pool_.get(), task);
  assertEqualResults(
      {makeRowVector(
          {makeFlatVector<std::string>({"a"}), makeFlatVector<int64_t>({3})})},
      {result});

  bool cudfFilterProjectUsed = false;
  for (const auto& pipeline : task->taskStats().pipelineStats) {
    for (const auto& op : pipeline.operatorStats) {
      cudfFilterProjectUsed |= op.operatorType == "CudfFilterProject";
    }
  }
  EXPECT_TRUE(cudfFilterProjectUsed);
}

TEST_F(TableScanTest, decimalFilterPushdown) {
  auto rowType = ROW({"c0", "c1"}, {DECIMAL(12, 2), DECIMAL(20, 2)});

  auto vector = makeRowVector(
      {"c0", "c1"},
      {
          makeFlatVector<int64_t>(
              {123, 500, -250, 300, 400, 200}, DECIMAL(12, 2)),
          makeFlatVector<int128_t>(
              {int128_t{200},
               int128_t{200},
               int128_t{700},
               int128_t{700},
               int128_t{900},
               int128_t{-100}},
              DECIMAL(20, 2)),
      });

  std::vector<RowVectorPtr> vectors = {vector};
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);

  // c0 between 1.00 and 4.00 and c1 in (2.00, 7.00)
  common::SubfieldFilters subfieldFilters =
      common::test::SubfieldFiltersBuilder()
          .add(
              "c0",
              std::make_unique<common::BigintRange>(
                  int64_t{100}, int64_t{400}, /*nullAllowed*/ false))
          .add(
              "c1",
              common::createHugeintValues(
                  {int128_t{200}, int128_t{700}},
                  /*nullAllowed*/ false))
          .build();

  auto tableHandle = makeTableHandle(
      "parquet_table", rowType, std::move(subfieldFilters), nullptr);

  auto assignments =
      facebook::velox::exec::test::HiveConnectorTestBase::allRegularColumns(
          rowType);

  auto plan = PlanBuilder()
                  .startTableScan()
                  .outputType(rowType)
                  .tableHandle(tableHandle)
                  .assignments(assignments)
                  .endTableScan()
                  .planNode();

  assertQuery(
      plan,
      {filePath},
      "SELECT c0, c1 FROM tmp "
      "WHERE c0 BETWEEN CAST('1.00' AS DECIMAL(12, 2)) "
      "AND CAST('4.00' AS DECIMAL(12, 2)) "
      "AND c1 IN (CAST('2.00' AS DECIMAL(20, 2)), "
      "CAST('7.00' AS DECIMAL(20, 2)))");
}

TEST_F(TableScanTest, decimalStatsFilterIoPruning) {
  auto rowType = ROW({"c0", "c1"}, {DECIMAL(12, 2), DECIMAL(20, 2)});
  auto vec0 = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({100, 200}, DECIMAL(12, 2)),
       makeFlatVector<int128_t>(
           {int128_t{1000}, int128_t{2000}}, DECIMAL(20, 2))});
  auto vec1 = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({300, 400}, DECIMAL(12, 2)),
       makeFlatVector<int128_t>(
           {int128_t{3000}, int128_t{4000}}, DECIMAL(20, 2))});
  auto vec2 = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({500, 600}, DECIMAL(12, 2)),
       makeFlatVector<int128_t>(
           {int128_t{5000}, int128_t{6000}}, DECIMAL(20, 2))});

  std::vector<RowVectorPtr> vectors = {vec0, vec1, vec2};
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);

  common::SubfieldFilters filters =
      common::test::SubfieldFiltersBuilder()
          .add(
              "c0",
              std::make_unique<common::BigintRange>(
                  int64_t{300}, int64_t{400}, /*nullAllowed*/ false))
          .add(
              "c1",
              std::make_unique<common::HugeintRange>(
                  int128_t{3000}, int128_t{4000}, /*nullAllowed*/ false))
          .build();

  auto metrics = readParquetWithStatsFilter(
      filePath->getPath(), rowType, filters, /*useJitFilter*/ true);
  EXPECT_EQ(metrics.inputRowGroups, 3);
  ASSERT_TRUE(metrics.rowGroupsAfterStats.has_value());
  EXPECT_EQ(metrics.rowGroupsAfterStats.value(), 1);
  EXPECT_EQ(metrics.outputRows, 2);
}

TEST_F(TableScanTest, doubleStatsFilterIoPruning) {
  auto rowType = ROW({"c0", "c1"}, {DOUBLE(), DOUBLE()});
  auto vec0 = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<double>({1.0, 2.0}),
       makeFlatVector<double>({10.0, 20.0})});
  auto vec1 = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<double>({3.0, 4.0}),
       makeFlatVector<double>({30.0, 40.0})});
  auto vec2 = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<double>({5.0, 6.0}),
       makeFlatVector<double>({50.0, 60.0})});

  std::vector<RowVectorPtr> vectors = {vec0, vec1, vec2};
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);

  common::SubfieldFilters filters =
      common::test::SubfieldFiltersBuilder()
          .add(
              "c0",
              std::make_unique<common::DoubleRange>(
                  3.0,
                  /*lowerUnbounded*/ false,
                  /*lowerExclusive*/ false,
                  4.0,
                  /*upperUnbounded*/ false,
                  /*upperExclusive*/ false,
                  /*nullAllowed*/ false))
          .add(
              "c1",
              std::make_unique<common::DoubleRange>(
                  30.0,
                  /*lowerUnbounded*/ false,
                  /*lowerExclusive*/ false,
                  40.0,
                  /*upperUnbounded*/ false,
                  /*upperExclusive*/ false,
                  /*nullAllowed*/ false))
          .build();

  auto metrics = readParquetWithStatsFilter(
      filePath->getPath(), rowType, filters, /*useJitFilter*/ true);
  EXPECT_EQ(metrics.inputRowGroups, 3);
  ASSERT_TRUE(metrics.rowGroupsAfterStats.has_value());
  EXPECT_EQ(metrics.rowGroupsAfterStats.value(), 1);
  EXPECT_EQ(metrics.outputRows, 2);
}

TEST_F(TableScanTest, splitOffsetAndLength) {
  auto vectors = makeVectors(10, 1'000);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);

  const auto fileSize = fs::file_size(filePath->getPath());

  // Note that the number of row groups selected within `halfFileSize` may
  // change in the future and this test may start failing. In such a case,
  // just adjust the duckdb sql string accordingly.
  const auto halfFileSize = fileSize / 2;

  auto rawInputBytes = [](const std::shared_ptr<Task>& task,
                          const PlanNodeId& scanNodeId) {
    return toPlanStats(task->taskStats()).at(scanNodeId).rawInputBytes;
  };

  // First half of file - OFFSET 0 LIMIT 6000
  auto plan = tableScanNode();
  auto task = assertQuery(
      plan,
      makeCudfHiveConnectorSplit(filePath->getPath(), 0, halfFileSize),
      "SELECT * FROM tmp OFFSET 0 LIMIT 6000");
  EXPECT_EQ(rawInputBytes(task, plan->id()), halfFileSize);

  // Second half of file - OFFSET 6000 LIMIT 4000. An unbounded suffix
  // contributes only the bytes remaining in the file.
  plan = tableScanNode();
  task = assertQuery(
      plan,
      makeCudfHiveConnectorSplit(
          filePath->getPath(),
          halfFileSize,
          std::numeric_limits<uint64_t>::max()),
      "SELECT * FROM tmp OFFSET 6000 LIMIT 4000");
  EXPECT_EQ(rawInputBytes(task, plan->id()), fileSize - halfFileSize);

  // Two adjacent splits cover the file exactly. Make the second split longer
  // than the remaining suffix to exercise clamping at the file boundary: the
  // scan reports the file once, not the whole file per split.
  plan = tableScanNode();
  const std::vector<std::shared_ptr<facebook::velox::connector::ConnectorSplit>>
      adjacentSplits = {
          makeCudfHiveConnectorSplit(filePath->getPath(), 0, halfFileSize),
          makeCudfHiveConnectorSplit(
              filePath->getPath(), halfFileSize, fileSize)};
  task = AssertQueryBuilder(duckDbQueryRunner_)
             .plan(plan)
             .maxDrivers(1)
             .splits(adjacentSplits)
             .assertResults("SELECT * FROM tmp");
  EXPECT_EQ(rawInputBytes(task, plan->id()), fileSize);

  // All row groups
  plan = tableScanNode();
  task = assertQuery(
      plan,
      makeCudfHiveConnectorSplit(filePath->getPath(), 0, fileSize),
      "SELECT * FROM tmp");
  EXPECT_EQ(rawInputBytes(task, plan->id()), fileSize);

  // No row groups. A split beginning at EOF contributes no bytes.
  plan = tableScanNode();
  task = assertQuery(
      plan,
      makeCudfHiveConnectorSplit(
          filePath->getPath(), fileSize, std::numeric_limits<uint64_t>::max()),
      "SELECT * FROM tmp LIMIT 0");
  EXPECT_EQ(rawInputBytes(task, plan->id()), 0);
}

// Patch 144: a file of one row group cut into eight splits. The row group
// belongs to the split its first page starts in, the first one; the other
// seven end with their footer (no cuDF reader, nothing fetched) and the scan
// still returns every row once. The footer is read for the first split of
// the file to be prepared and comes from the parsed-footer cache for the
// rest, in the scan's own splits already.
TEST_F(TableScanTest, splitsWithoutRowGroups) {
  constexpr int64_t kNumSplits = 8;
  auto vectors = makeVectors(1, 1'000);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);
  const int64_t fileSize = filePath->fileSize();
  const int64_t splitSize = (fileSize + kNumSplits - 1) / kNumSplits;
  const auto makeSplits = [&]() {
    std::vector<std::shared_ptr<facebook::velox::connector::ConnectorSplit>>
        splits;
    for (int64_t i = 0; i < kNumSplits; ++i) {
      splits.push_back(makeCudfHiveConnectorSplit(
          filePath->getPath(),
          fileSize,
          filePath->fileModifiedTime(),
          i * splitSize,
          splitSize));
    }
    return splits;
  };
  auto plan = tableScanNode();

  for (const auto preload : {0, 4}) {
    SCOPED_TRACE(fmt::format("{} preloaded splits per driver", preload));
    cudf_velox::connector::hive::ParquetFooterCache::instance().clear();
    auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                    .maxDrivers(1)
                    .config(
                        core::QueryConfig::kMaxSplitPreloadPerDriver,
                        std::to_string(preload))
                    .splits(makeSplits())
                    .assertResults("SELECT * FROM tmp");
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanSplitsWithoutRowGroups"),
        kNumSplits - 1);
    EXPECT_EQ(getTableScanRuntimeStat(task, "processedSplits"), kNumSplits);
    const auto hits = getTableScanRuntimeStat(task, "cudfScanFooterCacheHits");
    const auto misses =
        getTableScanRuntimeStat(task, "cudfScanFooterCacheMisses");
    EXPECT_EQ(hits + misses, kNumSplits);
    EXPECT_GE(misses, 1);
    if (preload == 0) {
      // Prepared one after the other on the driver: one read of the footer.
      EXPECT_EQ(misses, 1);
    }

    // Every split of the same scan run again finds the footer cached.
    task = AssertQueryBuilder(plan, duckDbQueryRunner_)
               .maxDrivers(1)
               .config(
                   core::QueryConfig::kMaxSplitPreloadPerDriver,
                   std::to_string(preload))
               .splits(makeSplits())
               .assertResults("SELECT * FROM tmp");
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanFooterCacheHits"), kNumSplits);
    EXPECT_EQ(getTableScanRuntimeStat(task, "cudfScanFooterCacheMisses"), 0);
    EXPECT_EQ(
        getTableScanRuntimeStat(task, "cudfScanSplitsWithoutRowGroups"),
        kNumSplits - 1);
  }
}

// A split carries the file size in its properties or, as Presto sends it, in
// the $file_size info column; both survive a serialization round trip.
TEST_F(TableScanTest, splitCarriesFileSize) {
  using cudf_velox::connector::hive::CudfHiveConnectorSplit;
  auto split =
      CudfHiveConnectorSplitBuilder("/data/file.parquet")
          .fileProperties(
              FileProperties{.fileSize = 1'234, .modificationTime = 5'678})
          .build();
  auto copy = CudfHiveConnectorSplit::create(split->serialize());
  ASSERT_TRUE(copy->properties.has_value());
  EXPECT_EQ(copy->properties->fileSize, 1'234);
  EXPECT_EQ(copy->properties->modificationTime, 5'678);
  EXPECT_EQ(copy->fileSize(), 1'234);

  auto fromInfoColumn = CudfHiveConnectorSplitBuilder("/data/file.parquet")
                            .infoColumn("$file_size", "1234")
                            .build();
  EXPECT_FALSE(fromInfoColumn->properties.has_value());
  EXPECT_EQ(fromInfoColumn->fileSize(), 1'234);
  EXPECT_EQ(
      CudfHiveConnectorSplit::create(fromInfoColumn->serialize())->fileSize(),
      1'234);

  auto bare = CudfHiveConnectorSplitBuilder("/data/file.parquet").build();
  EXPECT_FALSE(bare->fileSize().has_value());
  EXPECT_FALSE(
      CudfHiveConnectorSplit::create(bare->serialize())
          ->properties.has_value());

  // A negative size in the properties is no size, so the info column stands
  // in for it, and a valid size in the properties wins over the info column.
  EXPECT_EQ(
      CudfHiveConnectorSplitBuilder("/data/file.parquet")
          .fileProperties(FileProperties{.fileSize = -1})
          .infoColumn("$file_size", "1234")
          .build()
          ->fileSize(),
      1'234);
  EXPECT_FALSE(CudfHiveConnectorSplitBuilder("/data/file.parquet")
                   .fileProperties(FileProperties{.fileSize = -1})
                   .build()
                   ->fileSize()
                   .has_value());
  EXPECT_EQ(
      CudfHiveConnectorSplitBuilder("/data/file.parquet")
          .fileProperties(FileProperties{.fileSize = 1'234})
          .infoColumn("$file_size", "5678")
          .build()
          ->fileSize(),
      1'234);
  for (const auto* notASize : {"", "abc", "-1", "12.5"}) {
    EXPECT_FALSE(CudfHiveConnectorSplitBuilder("/data/file.parquet")
                     .infoColumn("$file_size", notASize)
                     .build()
                     ->fileSize()
                     .has_value())
        << notASize;
  }
}

// Verify that a `count(*)` scan with no projected columns returns the correct
// row count from the Parquet footer
TEST_F(TableScanTest, countStarNoProjectedColumns) {
  auto vectors = makeVectors(10, 1'000);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);

  // Scans no columns, the shape a `SELECT count(*)` plan produces.
  auto countStarPlan = PlanBuilder(pool_.get())
                           .startTableScan()
                           .outputType(ROW({}, {}))
                           .tableHandle(makeTableHandle())
                           .endTableScan()
                           .singleAggregation({}, {"count(1)"})
                           .planNode();

  // Counts the same rows through a decoded column, the oracle for the
  // footer-derived counts below.
  auto countColumnPlan = PlanBuilder(pool_.get())
                             .startTableScan()
                             .outputType(ROW({"c0"}, {INTEGER()}))
                             .tableHandle(makeTableHandle())
                             .endTableScan()
                             .singleAggregation({}, {"count(1)"})
                             .planNode();

  const auto fileSize = fs::file_size(filePath->getPath());
  const auto halfFileSize = fileSize / 2;

  const auto countRows = [&](const core::PlanNodePtr& plan,
                             uint64_t start,
                             uint64_t length) {
    std::shared_ptr<Task> task;
    auto result = AssertQueryBuilder(plan)
                      .split(Split(makeCudfHiveConnectorSplit(
                          filePath->getPath(), start, length)))
                      .copyResults(pool_.get(), task);
    EXPECT_EQ(result->size(), 1);
    // A footer-only scan reads no column chunks.
    if (plan == countStarPlan) {
      EXPECT_LT(
          getTableScanRuntimeStat(task, io::kStorageReadBytes), fileSize / 4);
    }
    return result->childAt(0)->as<SimpleVector<int64_t>>()->valueAt(0);
  };

  // A split owns only the row groups that start inside its byte range, so a
  // whole-file footer count would over-count either half.
  const auto firstHalf = countRows(countStarPlan, 0, halfFileSize);
  const auto secondHalf =
      countRows(countStarPlan, halfFileSize, fileSize - halfFileSize);
  EXPECT_EQ(firstHalf, countRows(countColumnPlan, 0, halfFileSize));
  EXPECT_EQ(
      secondHalf,
      countRows(countColumnPlan, halfFileSize, fileSize - halfFileSize));
  EXPECT_EQ(firstHalf + secondHalf, 10'000);

  // A split that starts past the last row group owns no rows.
  EXPECT_EQ(countRows(countStarPlan, fileSize, 1), 0);
}

// A remaining filter that folds to a constant must either keep the row count
// from the footer or skip the split without reading any columns.
TEST_F(TableScanTest, constantRemainingFilter) {
  auto vectors = makeVectors(10, 1'000);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);

  using CountAndSkippedSplits = std::pair<int64_t, int64_t>;
  const auto countRows = [&](const core::TypedExprPtr& remainingFilter) {
    auto plan = PlanBuilder(pool_.get())
                    .startTableScan()
                    .outputType(ROW({}, {}))
                    .tableHandle(makeTableHandle(
                        "parquet_table", rowType_, {}, remainingFilter))
                    .endTableScan()
                    .singleAggregation({}, {"count(1)"})
                    .planNode();
    std::shared_ptr<Task> task;
    auto result = AssertQueryBuilder(plan)
                      .split(makeCudfHiveSplit(filePath->getPath()))
                      .copyResults(pool_.get(), task);
    EXPECT_EQ(result->size(), 1);
    return CountAndSkippedSplits{
        result->childAt(0)->as<SimpleVector<int64_t>>()->valueAt(0),
        getTableScanRuntimeStat(task, "skippedSplits")};
  };

  EXPECT_EQ(
      countRows(std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), true)),
      CountAndSkippedSplits(10'000, 0));
  EXPECT_EQ(
      countRows(std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), false)),
      CountAndSkippedSplits(0, 1));
  EXPECT_EQ(
      countRows(
          std::make_shared<core::ConstantTypedExpr>(
              BOOLEAN(), Variant::null(TypeKind::BOOLEAN))),
      CountAndSkippedSplits(0, 1));

  // A non-constant filter that references no column gives the cuDF data
  // source no rows to evaluate it over, so the connector keeps the scan on
  // the CPU data source, which evaluates it per row (patch 42; the cuDF data
  // source rejected such a filter before).
  auto randomFilter = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(),
      std::vector<core::TypedExprPtr>{
          std::make_shared<core::CallTypedExpr>(
              DOUBLE(), std::vector<core::TypedExprPtr>{}, "rand"),
          std::make_shared<core::ConstantTypedExpr>(DOUBLE(), 0.5),
      },
      "gt");
  EXPECT_TRUE(
      cudfHandleUnsupportedReason(
          makeTableHandle("parquet_table", rowType_, {}, randomFilter), {})
          .has_value());
  const auto [randomCount, randomSkippedSplits] = countRows(randomFilter);
  EXPECT_GE(randomCount, 0);
  EXPECT_LE(randomCount, 10'000);
  EXPECT_EQ(randomSkippedSplits, 0);
}

// Verify that extractFiltersFromRemainingFilter extracts simple single-column
// filters from the remaining filter into subfield filters for pushdown.
// When a filter like "c0 = 1" is fully extracted,
// cudfRemainingFilterExpression_ is null and totalRemainingFilterWallNanos is
// 0. Without extraction, the filter runs post-read on the GPU and the stat is
// > 0.
TEST_F(TableScanTest, remainingFilterExtraction) {
  auto rowType = ROW({"c0", "c1", "c2"}, {BIGINT(), BIGINT(), DOUBLE()});
  auto vectors = makeVectors(5, 1'000, rowType);
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);

  auto assignments =
      facebook::velox::exec::test::HiveConnectorTestBase::allRegularColumns(
          rowType);

  // "c0 = 1" is a single-column equality that should be fully extracted into
  // a subfield filter, leaving no remaining filter to evaluate post-read.
  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .connectorId(kCudfHiveConnectorId)
                  .outputType(rowType)
                  .dataColumns(rowType)
                  .assignments(assignments)
                  .remainingFilter("c0 = 1")
                  .endTableScan()
                  .planNode();

  auto task = assertQuery(plan, {filePath}, "SELECT * FROM tmp WHERE c0 = 1");

  // Verify the filter was fully extracted: no post-read remaining filter ran.
  auto planStats = toPlanStats(task->taskStats());
  const auto& scanStats = planStats.at(plan->id());
  auto it = scanStats.customStats.find("totalRemainingFilterWallNanos");
  ASSERT_NE(it, scanStats.customStats.end());
  EXPECT_EQ(it->second.sum, 0)
      << "Expected no remaining filter time when filter is fully extracted";
}

TEST_F(TableScanTest, decimalSubfieldFilter) {
  auto rowType = ROW({"c0", "c1"}, {DECIMAL(5, 2), BIGINT()});
  auto vector = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({100, -500, -700, -500}, DECIMAL(5, 2)),
       makeFlatVector<int64_t>({1, 2, 3, 4})});

  std::vector<RowVectorPtr> vectors = {vector};
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);

  common::SubfieldFilters subfieldFilters =
      common::test::SubfieldFiltersBuilder()
          .add(
              "c0",
              std::make_unique<common::BigintRange>(
                  int64_t{-500}, int64_t{-500}, /*nullAllowed*/ false))
          .build();

  auto tableHandle = makeTableHandle(
      "parquet_table", rowType, std::move(subfieldFilters), nullptr);
  auto assignments =
      facebook::velox::exec::test::HiveConnectorTestBase::allRegularColumns(
          rowType);

  auto plan = PlanBuilder()
                  .startTableScan()
                  .outputType(rowType)
                  .tableHandle(tableHandle)
                  .assignments(assignments)
                  .endTableScan()
                  .planNode();

  assertQuery(
      plan,
      {filePath},
      "SELECT c0, c1 FROM tmp WHERE c0 = CAST('-5.00' AS DECIMAL(5, 2))");
}

TEST_F(TableScanTest, mixedCaseDecimalFilterUsesSplitPhysicalType) {
  auto fileVector = makeRowVector(
      {"Price", "Value"},
      {makeFlatVector<int64_t>({100, -500, -700}, DECIMAL(5, 2)),
       makeFlatVector<int64_t>({1, 2, 3})});
  auto filePath = TempFilePath::create();
  writeCompactDecimalParquet(filePath, fileVector);
  createDuckDbTable({fileVector});

  auto rowType = ROW({{"price", DECIMAL(18, 2)}, {"value", BIGINT()}});
  auto filters = common::test::SubfieldFiltersBuilder()
                     .add(
                         "price",
                         std::make_unique<common::BigintRange>(
                             -500, -500, /*nullAllowed=*/false))
                     .build();
  auto plan = PlanBuilder()
                  .startTableScan()
                  .outputType(rowType)
                  .tableHandle(makeTableHandle(
                      "parquet_table", rowType, std::move(filters), nullptr))
                  .assignments(
                      facebook::velox::exec::test::HiveConnectorTestBase::
                          allRegularColumns(rowType))
                  .endTableScan()
                  .planNode();

  AssertQueryBuilder(duckDbQueryRunner_)
      .plan(plan)
      .connectorSessionProperty(
          kCudfHiveConnectorId,
          facebook::velox::connector::hive::HiveConfig::
              kFileColumnNamesReadAsLowerCaseSession,
          "true")
      .splits(makeCudfHiveConnectorSplits({filePath}))
      .assertResults(
          "SELECT Price, Value FROM tmp "
          "WHERE Price = CAST('-5.00' AS DECIMAL(5, 2))");
}

TEST_F(TableScanTest, decimalFilterUsesSplitPhysicalType) {
  // Both file schemas fit the table's wider logical precision.
  auto rowType = ROW({{"c0", DECIMAL(18, 2)}, {"c1", BIGINT()}});
  auto decimal32Vector = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({100, -500, -700}, DECIMAL(5, 2)),
       makeFlatVector<int64_t>({1, 2, 3})});
  auto decimal64Vector = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({200, -500, -800}, DECIMAL(18, 2)),
       makeFlatVector<int64_t>({4, 5, 6})});

  auto decimal32Path = TempFilePath::create();
  auto decimal64Path = TempFilePath::create();
  writeCompactDecimalParquet(decimal32Path, decimal32Vector);
  writeToFile(decimal64Path->getPath(), {decimal64Vector});
  createDuckDbTable({makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>(
           {100, -500, -700, 200, -500, -800}, DECIMAL(18, 2)),
       makeFlatVector<int64_t>({1, 2, 3, 4, 5, 6})})});

  auto filters = common::test::SubfieldFiltersBuilder()
                     .add(
                         "c0",
                         std::make_unique<common::BigintRange>(
                             int64_t{-500},
                             int64_t{-500},
                             /*nullAllowed*/ false))
                     .build();
  auto tableHandle =
      makeTableHandle("parquet_table", rowType, std::move(filters), nullptr);
  auto plan = PlanBuilder()
                  .startTableScan()
                  .outputType(rowType)
                  .tableHandle(tableHandle)
                  .assignments(
                      facebook::velox::exec::test::HiveConnectorTestBase::
                          allRegularColumns(rowType))
                  .endTableScan()
                  .planNode();

  const auto expected =
      "SELECT c0, c1 FROM tmp "
      "WHERE c0 = CAST('-5.00' AS DECIMAL(5, 2))";
  for (const auto& paths :
       {std::vector{decimal32Path, decimal64Path},
        std::vector{decimal64Path, decimal32Path}}) {
    // A missing file is skipped before its footer is read for the filter.
    auto splits = makeCudfHiveConnectorSplits(paths);
    splits.insert(
        splits.begin() + 1,
        makeCudfHiveConnectorSplit(paths.front()->getPath() + ".missing"));
    AssertQueryBuilder(plan, duckDbQueryRunner_)
        .maxDrivers(1)
        .connectorSessionProperty(
            kCudfHiveConnectorId,
            hive::HiveConfig::kIgnoreMissingFilesSession,
            "true")
        .splits(splits)
        .assertResults(expected);
  }
}

TEST_F(TableScanTest, decimalFilterUsesSplitScale) {
  auto rowType = ROW({{"c0", DECIMAL(12, 4)}, {"c1", BIGINT()}});
  auto fileVector = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({30000000, 123}, DECIMAL(9, 2)),
       makeFlatVector<int64_t>({1, 2})});
  auto filePath = TempFilePath::create();
  writeCompactDecimalParquet(filePath, fileVector);
  createDuckDbTable({makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({3000000000, 12300}, DECIMAL(12, 4)),
       makeFlatVector<int64_t>({1, 2})})});

  auto filters = common::test::SubfieldFiltersBuilder()
                     .add(
                         "c0",
                         std::make_unique<common::BigintRange>(
                             int64_t{3000000000},
                             int64_t{3000000000},
                             /*nullAllowed*/ false))
                     .build();
  auto tableHandle =
      makeTableHandle("parquet_table", rowType, std::move(filters), nullptr);
  auto plan = PlanBuilder()
                  .startTableScan()
                  .outputType(rowType)
                  .tableHandle(tableHandle)
                  .assignments(
                      facebook::velox::exec::test::HiveConnectorTestBase::
                          allRegularColumns(rowType))
                  .endTableScan()
                  .planNode();

  assertQuery(
      plan,
      {filePath},
      "SELECT * FROM tmp WHERE c0 = CAST('300000.0000' AS DECIMAL(12, 4))");
}

TEST_F(TableScanTest, decimalFilterRejectsFileScaleAboveTableScale) {
  auto fileVector =
      makeRowVector({makeFlatVector<int64_t>({12399}, DECIMAL(7, 4))});
  auto filePath = TempFilePath::create();
  writeCompactDecimalParquet(filePath, fileVector);

  auto rowType = ROW({{"c0", DECIMAL(5, 2)}});
  auto filters = common::test::SubfieldFiltersBuilder()
                     .add(
                         "c0",
                         std::make_unique<common::BigintRange>(
                             123, 123, /*nullAllowed=*/false))
                     .build();
  auto plan = PlanBuilder()
                  .startTableScan()
                  .outputType(rowType)
                  .tableHandle(makeTableHandle(
                      "parquet_table", rowType, std::move(filters), nullptr))
                  .assignments(
                      facebook::velox::exec::test::HiveConnectorTestBase::
                          allRegularColumns(rowType))
                  .endTableScan()
                  .planNode();

  VELOX_ASSERT_THROW(
      assertQuery(plan, {filePath}, "SELECT CAST(1.23 AS DECIMAL(5, 2))"),
      "Parquet decimal scale of 'c0' exceeds the table scale");
}

TEST_F(TableScanTest, decimalFilterUsesRawIntegerStorage) {
  auto rowType = ROW({{"c0", DECIMAL(10, 0)}, {"c1", BIGINT()}});
  auto fileVector = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int32_t>({123, 456}), makeFlatVector<int64_t>({1, 2})});
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), {fileVector});
  createDuckDbTable({makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({123, 456}, DECIMAL(10, 0)),
       makeFlatVector<int64_t>({1, 2})})});

  auto filters = common::test::SubfieldFiltersBuilder()
                     .add(
                         "c0",
                         std::make_unique<common::BigintRange>(
                             123, 123, /*nullAllowed=*/false))
                     .build();
  auto tableHandle =
      makeTableHandle("parquet_table", rowType, std::move(filters), nullptr);
  auto plan = PlanBuilder()
                  .startTableScan()
                  .outputType(rowType)
                  .tableHandle(tableHandle)
                  .assignments(
                      facebook::velox::exec::test::HiveConnectorTestBase::
                          allRegularColumns(rowType))
                  .endTableScan()
                  .planNode();

  assertQuery(
      plan,
      {filePath},
      "SELECT * FROM tmp WHERE c0 = CAST(123 AS DECIMAL(10, 0))");
}

TEST_F(TableScanTest, decimalFilterUsesAnnotatedIntegerStorage) {
  auto fileVector =
      makeRowVector({makeFlatVector<int8_t>({-100, 0, 100}, TINYINT())});
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), {fileVector});
  createDuckDbTable({fileVector});

  auto rowType = ROW({{"c0", DECIMAL(10, 0)}});
  auto filters = common::test::SubfieldFiltersBuilder()
                     .add(
                         "c0",
                         std::make_unique<common::BigintRange>(
                             -100, -100, /*nullAllowed=*/false))
                     .build();
  auto plan = PlanBuilder()
                  .startTableScan()
                  .outputType(rowType)
                  .tableHandle(makeTableHandle(
                      "parquet_table", rowType, std::move(filters), nullptr))
                  .assignments(
                      facebook::velox::exec::test::HiveConnectorTestBase::
                          allRegularColumns(rowType))
                  .endTableScan()
                  .planNode();

  assertQuery(
      plan,
      {filePath},
      "SELECT CAST(c0 AS DECIMAL(10, 0)) FROM tmp WHERE c0 = -100");
}

TEST_F(TableScanTest, nullableDecimalFilterUsesSplitPhysicalType) {
  // The file retains precision 5; the table schema widens it to precision 12.
  auto rowType = ROW({{"c0", DECIMAL(12, 2)}, {"c1", BIGINT()}});
  auto outputType = ROW("c1", BIGINT());
  auto mixedPath = TempFilePath::create();
  auto allNullPath = TempFilePath::create();
  auto nonNullPath = TempFilePath::create();
  writeCompactDecimalParquet(
      mixedPath,
      makeRowVector(
          {"c0", "c1"},
          {makeNullableFlatVector<int64_t>(
               {std::nullopt, -500, 200}, DECIMAL(5, 2)),
           makeFlatVector<int64_t>({1, 2, 3})}));
  writeCompactDecimalParquet(
      allNullPath,
      makeRowVector(
          {"c0", "c1"},
          {makeNullableFlatVector<int64_t>(
               {std::nullopt, std::nullopt, std::nullopt}, DECIMAL(5, 2)),
           makeFlatVector<int64_t>({4, 5, 6})}));
  writeCompactDecimalParquet(
      nonNullPath,
      makeRowVector(
          {"c0", "c1"},
          {makeFlatVector<int64_t>({100, -500, 200}, DECIMAL(5, 2)),
           makeFlatVector<int64_t>({7, 8, 9})}));

  for (const bool nullAllowed : {false, true}) {
    auto check = [&](std::unique_ptr<common::Filter> filter,
                     bool matchesNonNull) {
      SCOPED_TRACE(filter->toString());
      common::SubfieldFilters filters;
      filters.emplace(common::Subfield("c0"), std::move(filter));
      auto tableHandle = makeTableHandle(
          "parquet_table", rowType, std::move(filters), nullptr);
      auto plan = PlanBuilder()
                      .startTableScan()
                      .outputType(outputType)
                      .tableHandle(tableHandle)
                      .assignments(
                          facebook::velox::exec::test::HiveConnectorTestBase::
                              allRegularColumns(outputType))
                      .endTableScan()
                      .planNode();
      std::vector<int64_t> expectedIds;
      if (nullAllowed) {
        expectedIds = {1, 4, 5, 6};
      }
      if (matchesNonNull) {
        expectedIds.insert(expectedIds.end(), {2, 8});
      }
      auto expected =
          makeRowVector({"c1"}, {makeFlatVector<int64_t>(expectedIds)});
      AssertQueryBuilder(plan)
          .maxDrivers(1)
          .splits(makeCudfHiveConnectorSplits(
              {mixedPath, allNullPath, nonNullPath}))
          .assertResults(expected);
    };
    check(std::make_unique<common::BigintRange>(-500, -500, nullAllowed), true);
    // These bounds fit the logical decimal, but no DECIMAL32 value matches.
    check(
        std::make_unique<common::BigintRange>(
            3'000'000'000, 4'000'000'000, nullAllowed),
        false);
    check(common::createBigintValues({-500, 3'000'000'000}, nullAllowed), true);
    check(
        common::createBigintValues({3'000'000'000, 3'000'000'002}, nullAllowed),
        false);
  }
}

TEST_F(TableScanTest, decimalRemainingFilter) {
  auto rowType = ROW({"c0", "c1"}, {DECIMAL(5, 2), BIGINT()});
  auto vector = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({100, -500, -700, -500}, DECIMAL(5, 2)),
       makeFlatVector<int64_t>({1, 2, 3, 4})});

  std::vector<RowVectorPtr> vectors = {vector};
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), vectors);
  createDuckDbTable(vectors);

  auto assignments =
      facebook::velox::exec::test::HiveConnectorTestBase::allRegularColumns(
          rowType);

  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .connectorId(kCudfHiveConnectorId)
                  .outputType(rowType)
                  .dataColumns(rowType)
                  .assignments(assignments)
                  .remainingFilter("c0 = CAST('-5.00' AS DECIMAL(5, 2))")
                  .endTableScan()
                  .planNode();

  assertQuery(
      plan,
      {filePath},
      "SELECT c0, c1 FROM tmp WHERE c0 = CAST('-5.00' AS DECIMAL(5, 2))");
}

// Patch 126: a remaining filter that casts a TIMESTAMP to VARCHAR runs in the
// cuDF reader; Patch 42 kept it on the CPU data source by its text alone,
// because the data source saw two of the session's settings only. The
// connector now judges the filter with the session's whole QueryConfig, so
// the gates the text stood in for fire exactly when a session setting changes
// what the CPU would print (legacy_cast, the session zone under
// adjust_timestamp_to_session_timezone), and a constant cast under an OR,
// which the data source once folded with default rules, is folded with the
// session's. The plan-time decision and the data source's agree on every
// case.
TEST_F(TableScanTest, remainingFilterCastTimestampToVarcharRunsOnGpu) {
  const auto data = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<Timestamp>(
           {Timestamp(0, 0), Timestamp(1'767'314'700, 0)}),
       makeFlatVector<std::string>({"1970-01-01 00:00:00.000", "x"})});
  const auto firstRow = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<Timestamp>({Timestamp(0, 0)}),
       makeFlatVector<std::string>({"1970-01-01 00:00:00.000"})});
  const auto secondRow = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<Timestamp>({Timestamp(1'767'314'700, 0)}),
       makeFlatVector<std::string>({"x"})});
  const std::string columnCast = "cast(c0 as varchar) like '2026-%'";
  const std::string constantCastUnderOr =
      "c1 = cast(TIMESTAMP '1970-01-01 00:00:00' as varchar) or c0 is null";

  // (a) A column's text and (b) a constant's text folded with the session's
  // (default) rules: both on the GPU, equal to the CPU data source.
  facebook::velox::test::assertEqualVectors(
      secondRow, assertRemainingFilterGpuMatchesCpu(data, columnCast));
  facebook::velox::test::assertEqualVectors(
      firstRow, assertRemainingFilterGpuMatchesCpu(data, constantCastUnderOr));

  // Runs 'filter' under 'settings' and checks the Patch 42 agreement: the
  // connector refuses the scan exactly when it ran on the CPU data source.
  // Returns the rows and the connector's reason.
  const auto runUnder =
      [&](const std::string& filter,
          const std::unordered_map<std::string, std::string>& settings) {
        SCOPED_TRACE(filter);
        const auto filePath = TempFilePath::create();
        auto plan = makeRemainingFilterPlan(data, filter, filePath);
        const auto reason = cudfScanUnsupportedReason(plan, settings);
        const auto [result, onGpu] =
            runRemainingFilterScan(plan, filePath, settings);
        EXPECT_EQ(reason.has_value(), !onGpu) << reason.value_or("<gpu>");
        return std::make_pair(result, reason);
      };

  // (c) Under legacy_cast the CPU prints 1970-01-01T00:00:00.000: the column
  // cast is refused, the category ahead of the expression, and the scan runs
  // on the CPU data source (whose 'T' text still matches '2026-%').
  const std::unordered_map<std::string, std::string> legacyCast{
      {core::QueryConfig::kLegacyCast, "true"}};
  {
    const auto [result, reason] = runUnder(columnCast, legacyCast);
    ASSERT_TRUE(reason.has_value());
    EXPECT_EQ(
        reason->rfind(
            "cuDF Hive reader cannot evaluate the remaining filter "
            "(legacy_cast is on): ",
            0),
        0)
        << reason.value();
    facebook::velox::test::assertEqualVectors(secondRow, result);
  }
  // The constant's text is folded with legacy_cast on, 'T' included, on
  // whichever side runs the filter: no c1 equals it and no c0 is null.
  EXPECT_EQ(runUnder(constantCastUnderOr, legacyCast).first->size(), 0);

  // (d) Under adjust_timestamp_to_session_timezone with a zone the CPU prints
  // the local time, which the GPU cast does not: refused with that category
  // and run on the CPU data source (the second row is still in 2026 in Los
  // Angeles).
  {
    const auto [result, reason] = runUnder(
        columnCast,
        {{core::QueryConfig::kAdjustTimestampToTimezone, "true"},
         {core::QueryConfig::kSessionTimezone, "America/Los_Angeles"}});
    ASSERT_TRUE(reason.has_value());
    EXPECT_NE(
        reason->find(
            "(cast(TIMESTAMP AS VARCHAR) under "
            "adjust_timestamp_to_session_timezone with session zone "
            "America/Los_Angeles): "),
        std::string::npos)
        << reason.value();
    facebook::velox::test::assertEqualVectors(secondRow, result);
  }
}

// Patch 126: a remaining filter that casts from VARCHAR runs in the cuDF
// reader with the CPU's semantics; Patch 42 kept every such filter on the CPU
// data source. A TRY_CAST turns a string that spells no value into NULL, a
// CAST raises on it unless another conjunct drops the row first (the data
// source's ConjunctMaskedFilter re-runs a raising conjunct on the rows the
// others keep, as the CPU's AND settles a conjunct's error), a CAST beside
// another non-constant argument of the same call stays on the CPU data
// source (the CPU skips the cast where that argument is NULL, which the GPU
// cannot), and cast_string_to_floating_point_lenient_inf_nan is honoured
// through the session's QueryConfig.
TEST_F(TableScanTest, remainingFilterCastFromVarcharRunsOnGpu) {
  const auto data = makeRowVector(
      {"c0", "c1"},
      {makeNullableFlatVector<std::string>({"1.5", "x", std::nullopt, "2"}),
       makeFlatVector<int64_t>({1, 5, 7, 20})});

  // (a) TRY_CAST: the invalid and the NULL string are dropped.
  facebook::velox::test::assertEqualVectors(
      makeRowVector(
          {"c0", "c1"},
          {makeFlatVector<std::string>({"1.5", "2"}),
           makeFlatVector<int64_t>({1, 20})}),
      assertRemainingFilterGpuMatchesCpu(data, "try_cast(c0 as double) > 1.0"));

  // (b) CAST: admitted (one non-constant input), and the invalid string fails
  // the query on both sides with the CPU's message.
  assertRemainingFilterFailsOnBothSides(
      data, "cast(c0 as double) > 1.0", "Cannot cast VARCHAR 'x' to DOUBLE.");

  // (c) CAST beside a conjunct that drops the invalid row (mod(c1, 2) = 0 is
  // no pushdown, so both conjuncts stay in the remaining filter): the whole
  // filter raises on the GPU, the conjuncts are then run one by one on the
  // rows the others keep, and no error surfaces, as on the CPU.
  facebook::velox::test::assertEqualVectors(
      makeRowVector(
          {"c0", "c1"},
          {makeFlatVector<std::string>({"2"}), makeFlatVector<int64_t>({20})}),
      assertRemainingFilterGpuMatchesCpu(
          data, "cast(c0 as double) > 1.0 and mod(c1, 2) = 0"));
  // The invalid string on a row the other conjunct keeps fails both sides.
  assertRemainingFilterFailsOnBothSides(
      makeRowVector(
          {"c0", "c1"},
          {makeNullableFlatVector<std::string>({"1.5", "x", std::nullopt, "2"}),
           makeFlatVector<int64_t>({1, 6, 7, 20})}),
      "cast(c0 as double) > 1.0 and mod(c1, 2) = 0",
      "Cannot cast VARCHAR 'x' to DOUBLE.");

  // (d) A CAST beside another non-constant argument of the same call: the CPU
  // never casts 'x', because c1 is NULL on that row and the comparison skips
  // it, which the GPU cannot reproduce; the scan stays on the CPU data source
  // with that reason.
  {
    const auto nullBeside = makeRowVector(
        {"c0", "c1"},
        {makeNullableFlatVector<std::string>({"1.5", "x", std::nullopt, "2"}),
         makeNullableFlatVector<int64_t>({1, std::nullopt, 7, 20})});
    const auto filePath = TempFilePath::create();
    auto plan = makeRemainingFilterPlan(
        nullBeside,
        "cast(c0 as double) > cast(cast(c1 as varchar) as double)",
        filePath);
    const auto reason = cudfScanUnsupportedReason(plan);
    ASSERT_TRUE(reason.has_value());
    EXPECT_NE(
        reason->find("(CAST from VARCHAR beside another argument"),
        std::string::npos)
        << reason.value();
    const auto [result, onGpu] = runRemainingFilterScan(plan, filePath);
    EXPECT_FALSE(onGpu);
    facebook::velox::test::assertEqualVectors(
        makeRowVector(
            {"c0", "c1"},
            {makeFlatVector<std::string>({"1.5"}),
             makeFlatVector<int64_t>({1})}),
        result);
  }

  // (e) cast_string_to_floating_point_lenient_inf_nan: the session admits
  // "inf", which the GPU cast does not unless
  // cudf.varchar_cast_lenient_inf_nan_enabled makes it: refused until then,
  // then on the GPU, equal on both sides.
  {
    const auto infData =
        makeRowVector({"c0"}, {makeFlatVector<std::string>({"inf", "1.5"})});
    const std::unordered_map<std::string, std::string> lenient{
        {core::QueryConfig::kCastStringToFloatingPointLenientInfNan, "true"}};
    const auto filePath = TempFilePath::create();
    auto plan = makeRemainingFilterPlan(
        infData, "try_cast(c0 as double) > 1.0", filePath);
    const auto reason = cudfScanUnsupportedReason(plan, lenient);
    ASSERT_TRUE(reason.has_value());
    EXPECT_NE(
        reason->find(
            "(cast_string_to_floating_point_lenient_inf_nan is on and "
            "cudf.varchar_cast_lenient_inf_nan_enabled is off): "),
        std::string::npos)
        << reason.value();
    const auto [cpuResult, cpuOnGpu] =
        runRemainingFilterScan(plan, filePath, lenient);
    EXPECT_FALSE(cpuOnGpu);
    facebook::velox::test::assertEqualVectors(infData, cpuResult);

    auto& config = cudf_velox::CudfConfig::getInstance();
    const auto saved = config.varcharCastLenientInfNanEnabled;
    config.varcharCastLenientInfNanEnabled = true;
    SCOPE_EXIT {
      config.varcharCastLenientInfNanEnabled = saved;
    };
    EXPECT_FALSE(cudfScanUnsupportedReason(plan, lenient).has_value());
    const auto [gpuResult, onGpu] =
        runRemainingFilterScan(plan, filePath, lenient);
    EXPECT_TRUE(onGpu);
    facebook::velox::test::assertEqualVectors(infData, gpuResult);
  }
}

namespace {

// Session ids in the telemetry's shape (36 characters) whose first seven hex
// digits encode a time: 1261890688 + 2 * from_base(substr(id, 1, 7), 16) is
// 11:56:46 UTC of the day in the comment, + 194 noon of it.
const std::vector<std::string>& timedSessionIds() {
  static const std::vector<std::string> ids{
      "fb922ff0-0000-4000-8000-000000000001", // 2026-09-15
      "fc3063f0-0000-4000-8000-000000000002", // 2026-09-30
      "fc3aeff0-0000-4000-8000-000000000003", // 2026-10-01
      "fcce97f0-0000-4000-8000-000000000004", // 2026-10-15
      "fd623ff0-0000-4000-8000-000000000005", // 2026-10-29
      "fd6ccbf0-0000-4000-8000-000000000006", // 2026-10-30
      "fe4a47f0-0000-4000-8000-000000000007", // 2026-11-20
  };
  return ids;
}

// from_unixtime(..) of the time 'offset' seconds after the id's encoded time,
// over column c0 ('offset' with its sign, such as "+ 194" or "- 300").
std::string fromUnixtimeOfId(const std::string& offset) {
  return fmt::format(
      "from_unixtime(cast(1261890688 + 2 * from_base(substr(c0, 1, 7), 16) "
      "{} as double))",
      offset);
}

} // namespace

// Patch 126: the telemetry's stringified-timestamp day windows (class B1, the
// G13747 shape): TRY_CAST(substr(CAST(from_unixtime(..) AS VARCHAR), 1, 10) AS
// DATE) BETWEEN two dates over a session id whose first seven hex digits
// encode the time. Every node has a GPU evaluator; Patch 42 refused the
// filter for its casts. The plain-CAST form (class B2) too; a session id whose
// digits spell no base-16 number fails both sides in from_base.
TEST_F(TableScanTest, remainingFilterTryCastDateWindowRunsOnGpu) {
  const auto& ids = timedSessionIds();
  std::vector<std::optional<std::string>> withNull(ids.begin(), ids.end());
  withNull.push_back(std::nullopt);
  const auto data =
      makeRowVector({"c0"}, {makeNullableFlatVector<std::string>(withNull)});

  const auto tryCastWindow = fmt::format(
      "try_cast(substr(cast({} as varchar), 1, 10) as date) "
      "between date '2026-10-01' and date '2026-10-29'",
      fromUnixtimeOfId("+ 194"));
  facebook::velox::test::assertEqualVectors(
      makeRowVector(
          {"c0"}, {makeFlatVector<std::string>({ids[2], ids[3], ids[4]})}),
      assertRemainingFilterGpuMatchesCpu(data, tryCastWindow));

  const auto castFrom = fmt::format(
      "cast(substr(cast({} as varchar), 1, 10) as date) >= date '2026-10-01'",
      fromUnixtimeOfId("+ 0"));
  facebook::velox::test::assertEqualVectors(
      makeRowVector(
          {"c0"},
          {makeFlatVector<std::string>(
              {ids[2], ids[3], ids[4], ids[5], ids[6]})}),
      assertRemainingFilterGpuMatchesCpu(data, castFrom));

  // A session id whose digits spell no base-16 number: from_base raises on
  // both sides (the CPU names the string, the GPU's device flag does not).
  assertRemainingFilterFailsOnBothSides(
      makeRowVector(
          {"c0"},
          {makeFlatVector<std::string>(
              {ids[3], "zzzzzzz0-0000-4000-8000-000000000008"})}),
      castFrom,
      "Not a valid base-16 number");
}

// Patch 128 (review): the design's scan-path test, added in the review round.
// The telemetry's class-A try (G02536 and nine other keys, 58 refused scans
// per pass): try(cast(date_parse(regexp_extract(trim(cast(cast(
// from_unixtime(cast(1261890688 + 2 * from_base(substr(id, 1, 7), 16) + 873
// as double)) as date) as varchar)), '^(..)', 1), '%Y-%c-%d') as date))
// between two dates. Patch 121's rules kept the try on the CPU data source:
// from_unixtime had no rule, the integer arithmetic and from_base were
// blockers. The try is now erased (from_base runs as try_from_base, the
// arithmetic over it is proven total by the 7-character substr's interval,
// from_unixtime is bounded within every cuDF unit) and the filter runs inside
// the cuDF reader, where the twin's NULL for a string that spells no hex
// number drops the row as the CPU's try does. Equal to the CPU data source,
// which the scan runs on under cudf.try_enabled=false with the try kept (the
// assertRemainingFilterGpuMatchesCpu pattern with the try switch in place of
// the cast switch).
TEST_F(TableScanTest, remainingFilterTryFromBaseDateWindowRunsOnGpu) {
  // The strings of fromBaseLenientUnderTry (FilterProjectTest): with
  // seconds = 1261891561 + 2 * v, the prefix fc2b08c is 2026-09-30 00:00:01
  // and fcc93cb is 2026-10-14 23:59:59, the first and last inside the window;
  // fc2b08b and fcc93cc fall just outside it, so do 2021, 2009 and 2027 (the
  // 16-digit overflow's 7-character prefix fffffff is a number, 2027-01-01);
  // the bad strings (a digit past the radix, a sign alone, the empty string)
  // are NULL under the try and dropped on both sides, as is the NULL row.
  const auto data = makeRowVector(
      {"c0"},
      {makeNullableFlatVector<std::string>(
          {"fc2b08c0-0000-4000-8000-000000000000",
           "fc2b08b1-0000-4000-8000-000000000000",
           "fc7a22b2-0000-4000-8000-000000000000",
           "FC7A22B3-0000-4000-8000-000000000000",
           "fcc93cb4-0000-4000-8000-000000000000",
           "fcc93cc5-0000-4000-8000-000000000000",
           "abcdef06-0000-4000-8000-000000000000",
           "00000007-0000-4000-8000-000000000000",
           "fffffff8-0000-4000-8000-000000000000",
           "ffffffffffffffff",
           "fc80000",
           "+fc7a22b",
           "-fc7a22b",
           "g1234567",
           "zz",
           "",
           "-",
           std::nullopt})});
  const auto expected = makeRowVector(
      {"c0"},
      {makeFlatVector<std::string>(
          {"fc2b08c0-0000-4000-8000-000000000000",
           "fc7a22b2-0000-4000-8000-000000000000",
           "FC7A22B3-0000-4000-8000-000000000000",
           "fcc93cb4-0000-4000-8000-000000000000",
           "fc80000"})});
  const std::string classAWindow =
      "try(cast(date_parse(regexp_extract(trim(cast(cast(from_unixtime(cast("
      "1261890688 + 2 * from_base(substr(c0, 1, 7), 16) + 873 as double)) as "
      "date) as varchar)), '^([0-9]{4}-[0-9]{1,2}-[0-9]{1,2})', 1), "
      "'%Y-%c-%d') as date)) between date '2026-09-30' and date '2026-10-14'";

  const auto filePath = TempFilePath::create();
  auto plan = makeRemainingFilterPlan(data, classAWindow, filePath);
  const auto gpuReason = cudfScanUnsupportedReason(plan);
  EXPECT_FALSE(gpuReason.has_value()) << gpuReason.value_or("");
  std::shared_ptr<Task> gpuTask;
  const auto [gpuResult, onGpu] =
      runRemainingFilterScan(plan, filePath, {}, &gpuTask);
  EXPECT_TRUE(onGpu);
  EXPECT_GT(
      getTableScanRuntimeStat(
          gpuTask,
          facebook::velox::connector::Connector::kTotalRemainingFilterTime),
      0);
  facebook::velox::test::assertEqualVectors(expected, gpuResult);

  // cudf.try_enabled=false keeps the try, the connector refuses the scan
  // naming it, and the CPU data source evaluates the same filter.
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto saved = config.tryEnabled;
  config.tryEnabled = false;
  SCOPE_EXIT {
    config.tryEnabled = saved;
  };
  const auto cpuReason = cudfScanUnsupportedReason(plan);
  ASSERT_TRUE(cpuReason.has_value());
  EXPECT_NE(cpuReason->find("try() stays on the CPU"), std::string::npos)
      << cpuReason.value();
  const auto [cpuResult, cpuOnGpu] = runRemainingFilterScan(plan, filePath);
  EXPECT_FALSE(cpuOnGpu);
  facebook::velox::test::assertEqualVectors(cpuResult, gpuResult);
}

// Patch 131: the remaining filters of the five admitted shapes (14 keys, 26
// refused scans per pass) run inside the cuDF reader with the CPU's rows:
// cast(DOUBLE AS VARCHAR) in an IN list (the speed-limit class), the
// telemetry's regexp_extract_all under cardinality(..) > 0, the bounded
// TRY_CAST to TIMESTAMP WITH TIME ZONE compared with a zoned constant at the
// Patch 128 window's lower edge (in the UTC session an unset zone reads as),
// the map subscript fold and the class-escaped hyphen. Under each shape's
// switch the connector refuses the scan naming the switch and the CPU data
// source returns the same rows (the Patch 128 pattern with that switch in
// place of the try switch).
TEST_F(TableScanTest, remainingFilterPatch131ShapesRunOnGpu) {
  // The 13 strings from_base takes of remainingFilterTryFromBaseDateWindow-
  // RunsOnGpu and a NULL; the four it rejects are left out, so neither side
  // raises. c1: doubles of both branches of the cast's rule and a NULL.
  const std::vector<std::optional<std::string>> ids{
      "fc2b08c0-0000-4000-8000-000000000000",
      "fc2b08b1-0000-4000-8000-000000000000",
      "fc7a22b2-0000-4000-8000-000000000000",
      "FC7A22B3-0000-4000-8000-000000000000",
      "fcc93cb4-0000-4000-8000-000000000000",
      "fcc93cc5-0000-4000-8000-000000000000",
      "abcdef06-0000-4000-8000-000000000000",
      "00000007-0000-4000-8000-000000000000",
      "fffffff8-0000-4000-8000-000000000000",
      "ffffffffffffffff",
      "fc80000",
      "+fc7a22b",
      "-fc7a22b",
      std::nullopt};
  const std::vector<std::optional<double>> doubles{
      130.0,
      64.99900816357672,
      -2.288853284504455e-05,
      0.0,
      -0.0,
      1e7,
      0.00099,
      12345.0,
      1e-7,
      1.5,
      -1.5,
      0.5,
      2.5e-5,
      std::nullopt};
  const auto data = makeRowVector(
      {"c0", "c1"},
      {makeNullableFlatVector<std::string>(ids),
       makeNullableFlatVector<double>(doubles)});
  // The rows of 'data' at 'indices', in file order.
  const auto rowsAt = [&](const std::vector<int32_t>& indices) {
    std::vector<std::optional<std::string>> c0;
    std::vector<std::optional<double>> c1;
    for (const auto index : indices) {
      c0.push_back(ids[index]);
      c1.push_back(doubles[index]);
    }
    return makeRowVector(
        {"c0", "c1"},
        {makeNullableFlatVector<std::string>(c0),
         makeNullableFlatVector<double>(c1)});
  };
  auto& config = cudf_velox::CudfConfig::getInstance();
  struct Shape {
    std::string filter;
    RowVectorPtr expected;
    bool* flag;
    std::string switchText;
  };
  // The strings of 130.0, -2.288853284504455e-05 and 0.00099 are the design's
  // proof table's (Python repr and '%.16E'); 'fc2b' heads two ids; the
  // instants 1261890882 + 2 * from_base(prefix, 16) s from 2026-09-30 on are
  // those of fc7a22b2, FC7A22B3, fcc93cb4, fcc93cc5, fffffff8, the 16 f's (its
  // 7-character prefix) and fc80000, while fc2b08c0 is 2026-09-29 23:48:42
  // UTC, just below the edge; one id is fc80000; the canonical lower-case
  // UUIDs are the 36-character ids but FC7A22B3.
  const std::vector<Shape> shapes{
      {"cast(c1 as varchar) in ('130.0', '-2.2888532845044551E-5', "
       "'9.8999999999999999E-4')",
       rowsAt({0, 2, 6}),
       &config.doubleToVarcharCastEnabled,
       "cast(DOUBLE AS VARCHAR) stays on the CPU: "
       "cudf.double_to_varchar_cast_enabled=false"},
      {"cardinality(regexp_extract_all(c0, '(fc2b)', 1)) > 0",
       rowsAt({0, 1}),
       &config.regexpExtractAllEnabled,
       "regexp_extract_all stays on the CPU: "
       "cudf.regexp_extract_all_enabled=false"},
      {"try_cast(from_unixtime(cast(1261890688 + 2 * from_base(substr(c0, 1, "
       "7), 16) + 194 as double)) as timestamp with time zone) >= "
       "cast('2026-09-30 00:00:00 UTC' as timestamp with time zone)",
       rowsAt({2, 3, 4, 5, 8, 9, 10}),
       &config.tryCastToTimestampWithTimeZoneRewriteEnabled,
       "TRY_CAST to TIMESTAMP WITH TIME ZONE stays on the CPU: "
       "cudf.try_cast_to_timestamp_with_time_zone_rewrite_enabled=false"},
      {"map(ARRAY['program'], ARRAY[c0])['program'] = 'fc80000'",
       rowsAt({10}),
       &config.mapSubscriptRewriteEnabled,
       "map subscript stays on the CPU: "
       "cudf.map_subscript_rewrite_enabled=false"},
      {"regexp_like(c0, '^[0-9a-f\\-]{36}$')",
       rowsAt({0, 1, 2, 4, 5, 6, 7, 8}),
       &config.regexClassEscapedHyphenEnabled,
       "regexp class hyphen stays on the CPU: "
       "cudf.regex_class_escaped_hyphen_enabled=false"}};
  for (const auto& shape : shapes) {
    SCOPED_TRACE(shape.filter);
    const auto filePath = TempFilePath::create();
    auto plan = makeRemainingFilterPlan(data, shape.filter, filePath);
    const auto gpuReason = cudfScanUnsupportedReason(plan);
    EXPECT_FALSE(gpuReason.has_value()) << gpuReason.value_or("");
    std::shared_ptr<Task> gpuTask;
    const auto [gpuResult, onGpu] =
        runRemainingFilterScan(plan, filePath, {}, &gpuTask);
    EXPECT_TRUE(onGpu);
    EXPECT_GT(
        getTableScanRuntimeStat(
            gpuTask,
            facebook::velox::connector::Connector::kTotalRemainingFilterTime),
        0);
    facebook::velox::test::assertEqualVectors(shape.expected, gpuResult);

    // The shape's switch off: the connector refuses the scan naming the
    // switch, and the CPU data source evaluates the same filter.
    const bool saved = *shape.flag;
    *shape.flag = false;
    SCOPE_EXIT {
      *shape.flag = saved;
    };
    const auto cpuReason = cudfScanUnsupportedReason(plan);
    ASSERT_TRUE(cpuReason.has_value());
    EXPECT_NE(cpuReason->find(shape.switchText), std::string::npos)
        << cpuReason.value();
    const auto [cpuResult, cpuOnGpu] = runRemainingFilterScan(plan, filePath);
    EXPECT_FALSE(cpuOnGpu);
    facebook::velox::test::assertEqualVectors(cpuResult, gpuResult);
  }
}

// Patch 129: the telemetry's arrays_overlap(ARRAY[program_name, project_name,
// set_element_name], ARRAY['mlops', ..]) remaining filters (classes A1-A3, 14
// keys, 30 refused scans per pass): the cuDF Hive connector had no evaluator
// for arrays_overlap; simplifyForCudf() now rewrites the node, in the
// connector's own optimizeForCudf() step, into an OR of per-element IN lists
// the AST evaluates, so the filter runs inside the cuDF reader with the CPU's
// three-valued result: a NULL element beside a match keeps the row, beside
// none drops it as NULL. Alone, inside an OR conjunct (the G15268 position,
// which the connector judges as one conjunct) and as two conjuncts (G04597).
// Equal to the CPU data source, which the scan runs on under
// cudf.set_membership_rewrites_enabled=false with the node kept.
TEST_F(TableScanTest, remainingFilterSetMembershipRunsOnGpu) {
  const auto data = makeSetMembershipScanData();
  const auto check = [&](const std::string& filter,
                         const RowVectorPtr& expected) {
    SCOPED_TRACE(filter);
    const auto filePath = TempFilePath::create();
    assertSetMembershipFilterGpuMatchesCpu(
        makeRemainingFilterPlan(data, filter, filePath), filePath, expected);
  };
  // 'a' or 'b' among c0, c1, c2: the (NULL, NULL, NULL) and (NULL, q, r) rows
  // are NULL and dropped, (c, d, y) and (e, f, g) false; a NULL beside a
  // match keeps its row.
  check(
      "arrays_overlap(ARRAY[c0, c1, c2], ARRAY['a', 'b'])",
      makeRowVector(
          {"c0", "c1", "c2"},
          {makeNullableFlatVector<std::string>(
               {"a", "a", std::nullopt, std::nullopt, "a", "c", "a", "a"}),
           makeNullableFlatVector<std::string>(
               {"b", "d", "b", "zz", std::nullopt, "b", "x", "b"}),
           makeFlatVector<std::string>(
               {"x", "z", "c", "b", "e", "d", "b", "w"})}));
  // Inside an OR: the (e, f, g) row joins; (NULL, q, r) is NULL OR NULL.
  check(
      "arrays_overlap(ARRAY[c0, c1, c2], ARRAY['a', 'b']) OR c0 = 'e'",
      makeRowVector(
          {"c0", "c1", "c2"},
          {makeNullableFlatVector<std::string>(
               {"a",
                "a",
                std::nullopt,
                std::nullopt,
                "a",
                "c",
                "e",
                "a",
                "a"}),
           makeNullableFlatVector<std::string>(
               {"b", "d", "b", "zz", std::nullopt, "b", "f", "x", "b"}),
           makeFlatVector<std::string>(
               {"x", "z", "c", "b", "e", "d", "g", "b", "w"})}));
  // Two conjuncts: c0 = 'a' and 'b' among c1, c2; a NULL c0 beside a 'b' is
  // NULL AND true and is dropped, (NULL, q, r) is NULL AND false.
  check(
      "arrays_overlap(ARRAY[c0], ARRAY['a']) AND "
      "arrays_overlap(ARRAY[c1, c2], ARRAY['b'])",
      makeRowVector(
          {"c0", "c1", "c2"},
          {makeFlatVector<std::string>({"a", "a", "a"}),
           makeFlatVector<std::string>({"b", "x", "b"}),
           makeFlatVector<std::string>({"x", "b", "w"})}));
}

// Patch 129: the telemetry's (session_id, element_at(ARRAY[..], ..)) IN
// ((uuid, domain), ..) remaining filters (classes I1-I3, 22 keys) and the
// one-row list Presto plans as eq(row_constructor(..), ROW(..)) (class E,
// G01160), 30 refused scans per pass: no GPU form of in or eq takes a ROW, and
// simplifyForCudf() now rewrites both, in the connector's optimizeForCudf()
// step, into the OR over the constant rows of the AND over the field
// equalities (the AND alone for one row), so the filter runs inside the cuDF
// reader with the CPU's result: a match keeps the row, a NULL field beside a
// field some constant row holds is NULL and drops it, a NULL field beside
// one no row holds is false. The fixture's parser cannot spell an IN list of
// rows (a list element must be a constant or a cast of one, and in( is no
// function name), so the remaining filter is a TypedExpr built by hand and
// handed to a HiveTableHandle. Equal to the CPU data source under
// cudf.set_membership_rewrites_enabled=false.
TEST_F(TableScanTest, remainingFilterSetMembershipRowListRunsOnGpu) {
  const auto data = makeSetMembershipScanData();
  const auto rowType = asRowType(data->type());
  const auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), data);

  const auto field = [](const std::string& name) -> core::TypedExprPtr {
    return std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), name);
  };
  const auto pairType = ROW({"c0", "c1"}, {VARCHAR(), VARCHAR()});
  const core::TypedExprPtr rowPair = std::make_shared<core::CallTypedExpr>(
      pairType,
      std::vector<core::TypedExprPtr>{field("c0"), field("c1")},
      "row_constructor");
  const auto rows = [&](const std::vector<std::string>& firsts,
                        const std::vector<std::string>& seconds) {
    return makeRowVector(
        {"c0", "c1"},
        {makeFlatVector<std::string>(firsts),
         makeFlatVector<std::string>(seconds)});
  };
  // 'name'(row_constructor(c0, c1), 'constant'), the constant a folded
  // ARRAY(ROW) list or a ROW.
  const auto predicate = [&](const std::string& name,
                             const VectorPtr& constant) -> core::TypedExprPtr {
    return std::make_shared<core::CallTypedExpr>(
        BOOLEAN(),
        std::vector<core::TypedExprPtr>{
            rowPair,
            std::make_shared<core::ConstantTypedExpr>(
                BaseVector::wrapInConstant(1, 0, constant))},
        name);
  };
  // The scan of 'data' with 'filter' as the remaining filter of a hand-built
  // HiveTableHandle, which the connector and the data source read as they
  // read the planner's.
  const auto scanWith = [&](const core::TypedExprPtr& filter) {
    return PlanBuilder(pool_.get())
        .startTableScan()
        .outputType(rowType)
        .tableHandle(makeTableHandle("parquet_table", rowType, {}, filter))
        .assignments(
            facebook::velox::exec::test::HiveConnectorTestBase::
                allRegularColumns(rowType))
        .endTableScan()
        .planNode();
  };

  // (c0, c1) IN (('a', 'b'), ('c', 'd')): the (a, b, x), (c, d, y) and
  // (a, b, w) rows; (NULL, b, c) and (a, NULL, e) are undecided against
  // ('a', 'b') and dropped as NULL, (NULL, zz, b) and (NULL, q, r) differ
  // from both rows on c1.
  {
    SCOPED_TRACE("in");
    assertSetMembershipFilterGpuMatchesCpu(
        scanWith(predicate(
            "in", makeArrayVector({0}, rows({"a", "c"}, {"b", "d"})))),
        filePath,
        makeRowVector(
            {"c0", "c1", "c2"},
            {makeFlatVector<std::string>({"a", "c", "a"}),
             makeFlatVector<std::string>({"b", "d", "b"}),
             makeFlatVector<std::string>({"x", "y", "w"})}));
  }
  // The one-row list, (c0, c1) = ROW('a', 'b'): the (a, b, x) and (a, b, w)
  // rows; the same NULL rows are dropped.
  {
    SCOPED_TRACE("eq");
    assertSetMembershipFilterGpuMatchesCpu(
        scanWith(predicate("eq", rows({"a"}, {"b"}))),
        filePath,
        makeRowVector(
            {"c0", "c1", "c2"},
            {makeFlatVector<std::string>({"a", "a"}),
             makeFlatVector<std::string>({"b", "b"}),
             makeFlatVector<std::string>({"x", "w"})}));
  }
}

// Patch 130: the telemetry's hashing remaining filters (14 keys, 21 refused
// scans per pass): crc32(to_utf8(coalesce(session_id, ''))) % 128 = k (class
// C, four keys, 37,956 production runs in 30 days), substr(to_hex(md5(to_utf8(
// x))), 1, n) < '..' (class M2) and to_hex(sha256(to_utf8(x))) = '..' against
// a folded constant (class S), alone and inside an OR conjunct. The cuDF Hive
// connector had no evaluator for to_utf8, md5, sha256, to_hex or crc32; with
// their GPU forms (prestosql/HashFunctions.h) the filter runs inside the cuDF
// reader with the CPU's rows, the non-ASCII row included. Equal to the CPU
// data source, which the scan runs on under cudf.hashing_functions_enabled=
// false with the connector naming the switch (the Patch 128 pattern with the
// hashing switch in place of the try switch).
TEST_F(TableScanTest, remainingFilterHashingFunctionsRunOnGpu) {
  // zlib.crc32 of each row's bytes and its residue mod 128 (the NULL row goes
  // through coalesce as '', crc32 0): '' 0 and 0; NULL 0 and 0; a 3904355907
  // and 67; abc 891568578 and 66; hashme 603088830 and 62; 123456789
  // 3421780262 and 38; the two-byte character C3 A9 235179326 and 62; mlops
  // 1942542647 and 55; the session id 3823556897 and 33. Bucket 38 keeps
  // 123456789 alone and bucket 62 keeps hashme and the two-byte character
  // together; bucket 0 would keep '' and the NULL row together, so it is not
  // used. The first digit of the upper-case md5: '' D, a 0, abc 9, hashme 5,
  // 123456789 2, the two-byte character 6, mlops C, the session id B, so
  // '< 4' keeps a and 123456789; the NULL row is NULL and dropped. The
  // constant below is sha256('abc'). Python hashlib / zlib.
  const std::vector<std::optional<std::string>> values{
      "",
      std::nullopt,
      "a",
      "abc",
      "hashme",
      "123456789",
      "\xc3\xa9",
      "mlops",
      "cedf3830-185d-4085-87d4-2ec01b87cf90"};
  const auto data = makeRowVector(
      {"c0", "c1"},
      {makeNullableFlatVector<std::string>(values),
       makeFlatVector<int64_t>({0, 1, 2, 3, 4, 5, 6, 7, 8})});
  // The rows of 'data' at 'indices', in file order.
  const auto rowsAt = [&](const std::vector<int32_t>& indices) {
    std::vector<std::optional<std::string>> c0;
    std::vector<int64_t> c1;
    for (const auto index : indices) {
      c0.push_back(values[index]);
      c1.push_back(index);
    }
    return makeRowVector(
        {"c0", "c1"},
        {makeNullableFlatVector<std::string>(c0),
         makeFlatVector<int64_t>(c1)});
  };
  const std::string sha256OfAbc =
      "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD";
  const std::string sha256Compare =
      "to_hex(sha256(to_utf8(c0))) = '" + sha256OfAbc + "'";
  for (const auto& [filter, expected] :
       std::vector<std::pair<std::string, RowVectorPtr>>{
           {"crc32(to_utf8(coalesce(c0, ''))) % 128 = 38", rowsAt({5})},
           {"crc32(to_utf8(coalesce(c0, ''))) % 128 = 62", rowsAt({4, 6})},
           {"substr(to_hex(md5(to_utf8(c0))), 1, 1) < '4'", rowsAt({2, 5})},
           {sha256Compare, rowsAt({3})},
           // The OR position: the digest compare beside another disjunct.
           {sha256Compare + " OR c1 = 7", rowsAt({3, 7})}}) {
    SCOPED_TRACE(filter);
    const auto filePath = TempFilePath::create();
    auto plan = makeRemainingFilterPlan(data, filter, filePath);
    const auto gpuReason = cudfScanUnsupportedReason(plan);
    EXPECT_FALSE(gpuReason.has_value()) << gpuReason.value_or("");
    std::shared_ptr<Task> gpuTask;
    const auto [gpuResult, onGpu] =
        runRemainingFilterScan(plan, filePath, {}, &gpuTask);
    EXPECT_TRUE(onGpu);
    EXPECT_GT(
        getTableScanRuntimeStat(
            gpuTask,
            facebook::velox::connector::Connector::kTotalRemainingFilterTime),
        0);
    facebook::velox::test::assertEqualVectors(expected, gpuResult);

    // cudf.hashing_functions_enabled=false keeps the five functions on the
    // CPU: the connector refuses the scan naming the switch, and the CPU data
    // source evaluates the same filter.
    auto& config = cudf_velox::CudfConfig::getInstance();
    const auto saved = config.hashingFunctionsEnabled;
    config.hashingFunctionsEnabled = false;
    SCOPE_EXIT {
      config.hashingFunctionsEnabled = saved;
    };
    const auto cpuReason = cudfScanUnsupportedReason(plan);
    ASSERT_TRUE(cpuReason.has_value());
    EXPECT_NE(
        cpuReason->find("hashing functions stay on the CPU"),
        std::string::npos)
        << cpuReason.value();
    const auto [cpuResult, cpuOnGpu] = runRemainingFilterScan(plan, filePath);
    EXPECT_FALSE(cpuOnGpu);
    facebook::velox::test::assertEqualVectors(cpuResult, gpuResult);
  }
}

// Patch 126: the telemetry's join-key tautologies (class A, 49 of the 103
// scans Patch 42 refused): NOT (concat(session_id, '_', CAST(from_unixtime(..)
// AS VARCHAR), ..) IS NULL), Presto's null-rejecting inference on a join key
// built from stringified timestamps. Every row with a session id passes, so
// the reader's keep-all pass-through applies; a NULL id is dropped on both
// sides. With the replace(.., ',', '') of the double-pipe chains (class A2)
// and the CAST(CAST(x AS BIGINT) AS VARCHAR) key part (class A4) as well.
TEST_F(TableScanTest, remainingFilterJoinKeyNotNullKeepsEveryRow) {
  const auto& ids = timedSessionIds();
  const auto data = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<std::string>(ids),
       makeFlatVector<double>(
           static_cast<vector_size_t>(ids.size()),
           [](auto row) { return row * 1.0; })});
  std::vector<std::optional<std::string>> withNull(ids.begin(), ids.end());
  withNull.push_back(std::nullopt);
  const auto dataWithNull = makeRowVector(
      {"c0", "c1"},
      {makeNullableFlatVector<std::string>(withNull),
       makeFlatVector<double>(
           static_cast<vector_size_t>(withNull.size()),
           [](auto row) { return row * 1.0; })});

  for (const auto& filter :
       {fmt::format(
            "not (concat(c0, '_', cast({} as varchar), '_', cast({} as "
            "varchar)) is null)",
            fromUnixtimeOfId("- 300"),
            fromUnixtimeOfId("+ 6000")),
        fmt::format(
            "concat(c0, '_', replace(cast({} as varchar), ',', '')) is not "
            "null",
            fromUnixtimeOfId("+ 0")),
        fmt::format(
            "concat(c0, '_', cast(cast(c1 as bigint) as varchar), '_', "
            "cast({} as varchar)) is not null",
            fromUnixtimeOfId("+ 6000"))}) {
    SCOPED_TRACE(filter);
    // Every row kept: the chunk passes through without a copy.
    std::shared_ptr<Task> gpuTask;
    facebook::velox::test::assertEqualVectors(
        data, assertRemainingFilterGpuMatchesCpu(data, filter, {}, &gpuTask));
    EXPECT_GE(
        getTableScanRuntimeStat(
            gpuTask, "cudfScanRemainingFilterKeepAllChunks"),
        1);
    // The NULL id is dropped on both sides, and the chunk is copied.
    std::shared_ptr<Task> gpuTaskWithNull;
    facebook::velox::test::assertEqualVectors(
        data,
        assertRemainingFilterGpuMatchesCpu(
            dataWithNull, filter, {}, &gpuTaskWithNull));
    EXPECT_EQ(
        getTableScanRuntimeStat(
            gpuTaskWithNull, "cudfScanRemainingFilterKeepAllChunks"),
        0);
  }
}

// Patch 126: the other stringified-timestamp and string-function shapes of
// the 57 telemetry queries (classes B3, B4, C1, D1, D2, D4), each on the GPU
// and equal to the CPU data source, and the D5 shape, two CASTs from VARCHAR
// beside each other in one call, which stays on the CPU data source.
TEST_F(TableScanTest, remainingFilterStringifiedTimestampShapesRunOnGpu) {
  // 2017-12-31 23:00, 2018-02-28 12:00, 2018-06-01 12:00 and 2018-12-31 12:00
  // UTC.
  const auto data = makeRowVector(
      {"ts", "b", "b2", "s", "j"},
      {makeFlatVector<Timestamp>(
           {Timestamp(1'514'761'200, 0),
            Timestamp(1'519'819'200, 0),
            Timestamp(1'527'854'400, 0),
            Timestamp(1'546'257'600, 0)}),
       makeFlatVector<int64_t>({12, 13, 7, 1'234'567}),
       makeFlatVector<int64_t>({12, 2'000'013, 7, 1'234'567}),
       makeFlatVector<std::string>({"12", "a_7_c", " X ", "x"}),
       makeFlatVector<std::string>(
           {"{\"latitude\":\"37.1\"}",
            "{\"latitude\":\"abc\"}",
            "{\"lat\":\"1\"}",
            "{\"latitude\":\"-122.5\"}"})});
  for (const auto& [filter, expectedRows] :
       std::vector<std::pair<std::string, vector_size_t>>{
           // B3: the day's text, twice cast.
           {"cast(cast(cast(ts as date) as varchar) as date) >= "
            "date '2018-02-28'",
            3},
           // B4: byte-wise comparisons of the Presto text.
           {"cast(ts as varchar) >= '2018-02-28'", 3},
           {"cast(ts as varchar) between '2018-01-01' and '2018-12-31'", 2},
           // C1: a number's text in a list, and its TRY_CAST back.
           {"cast(b as varchar) not in ('12', '13') and "
            "try_cast(cast(b as varchar) as integer) is not null",
            2},
           // D1: a JSON field's TRY_CAST, beside a string test.
           {"try_cast(json_extract_scalar(j, '$.latitude') as double) is not "
            "null and lower(trim(s)) <> 'x'",
            1},
           // D4: TRY_CAST of a split field; a missing field is NULL.
           {"try_cast(split_part(s, '_', 2) as bigint) is not null", 1},
           // D2: a regexp test beside a TRY_CAST window.
           {"regexp_like(regexp_replace(s, '\\s+', ''), '^a') and "
            "try_cast(split_part(s, '_', 2) as integer) between 1 and 12",
            1},
       }) {
    SCOPED_TRACE(filter);
    EXPECT_EQ(
        assertRemainingFilterGpuMatchesCpu(data, filter)->size(),
        expectedRows);
  }

  // B3 under adjust_timestamp_to_session_timezone with a session zone: the
  // CPU reads the day of cast(ts AS DATE) in that zone (CastExpr's
  // util::toDate(ts, zone)), the GPU's cudf::cast gives the UTC day, so the
  // connector refuses the scan with that category and it runs on the CPU
  // data source. 2018-02-28 03:00 UTC is 2018-02-27 19:00 in Los Angeles: the
  // row is dropped there and kept in UTC (Patch 42's text rule kept every B3
  // filter off the GPU, by accident; this gate is the reviewed replacement).
  {
    const auto zoned = makeRowVector(
        {"ts"},
        {makeFlatVector<Timestamp>(
            {Timestamp(1'519'786'800, 0), Timestamp(1'519'819'200, 0)})});
    const std::string b3 =
        "cast(cast(cast(ts as date) as varchar) as date) >= date '2018-02-28'";
    // Both days are 2018-02-28 in UTC: on the GPU, equal to the CPU data
    // source.
    EXPECT_EQ(assertRemainingFilterGpuMatchesCpu(zoned, b3)->size(), 2);
    const std::unordered_map<std::string, std::string> losAngeles{
        {core::QueryConfig::kAdjustTimestampToTimezone, "true"},
        {core::QueryConfig::kSessionTimezone, "America/Los_Angeles"}};
    const auto filePath = TempFilePath::create();
    auto plan = makeRemainingFilterPlan(zoned, b3, filePath);
    const auto reason = cudfScanUnsupportedReason(plan, losAngeles);
    ASSERT_TRUE(reason.has_value());
    EXPECT_NE(
        reason->find(
            "(cast between TIMESTAMP and DATE under "
            "adjust_timestamp_to_session_timezone with session zone "
            "America/Los_Angeles): "),
        std::string::npos)
        << reason.value();
    const auto [result, onGpu] =
        runRemainingFilterScan(plan, filePath, losAngeles);
    EXPECT_FALSE(onGpu);
    facebook::velox::test::assertEqualVectors(
        makeRowVector(
            {"ts"},
            {makeFlatVector<Timestamp>({Timestamp(1'519'819'200, 0)})}),
        result);
  }

  // D5: the difference of two CASTs from VARCHAR, two non-constant inputs of
  // one call, stays on the CPU data source: the CPU skips the casts where the
  // other argument is NULL.
  {
    const std::string difference =
        "cast(regexp_replace(cast(b2 as varchar), ',', '') as bigint) - "
        "cast(regexp_replace(cast(b as varchar), ',', '') as bigint) > 500000";
    const auto filePath = TempFilePath::create();
    auto plan = makeRemainingFilterPlan(data, difference, filePath);
    const auto reason = cudfScanUnsupportedReason(plan);
    ASSERT_TRUE(reason.has_value());
    EXPECT_NE(
        reason->find("(CAST from VARCHAR beside another argument"),
        std::string::npos)
        << reason.value();
    const auto [result, onGpu] = runRemainingFilterScan(plan, filePath);
    EXPECT_FALSE(onGpu);
    EXPECT_EQ(result->size(), 1);
  }
}

// Patch 126: cudf.scan_remaining_filter_casts_enabled=false restores Patch
// 42's textual guards and routing verbatim, for a same-image comparison: the
// scans of remainingFilterCastFromVarcharRunsOnGpu and
// remainingFilterCastTimestampToVarcharRunsOnGpu run on the CPU data source
// with Patch 42's reasons.
TEST_F(TableScanTest, remainingFilterCastsSwitchRestoresPatch42) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto saved = config.scanRemainingFilterCastsEnabled;
  config.scanRemainingFilterCastsEnabled = false;
  SCOPE_EXIT {
    config.scanRemainingFilterCastsEnabled = saved;
  };
  const auto reasonFor = [&](const RowVectorPtr& data,
                             const std::string& filter) {
    return cudfScanUnsupportedReason(
               makeRemainingFilterPlan(data, filter, TempFilePath::create()))
        .value_or("<gpu>");
  };

  const auto strings =
      makeRowVector({"c0"}, {makeFlatVector<std::string>({"1.5", "x"})});
  EXPECT_EQ(
      reasonFor(strings, "try_cast(c0 as double) > 1.0")
          .rfind(
              "cuDF Hive reader cannot evaluate a remaining filter with a "
              "cast from VARCHAR: ",
              0),
      0);
  assertRemainingFilterOnCpu(
      strings,
      "try_cast(c0 as double) > 1.0",
      makeRowVector({"c0"}, {makeFlatVector<std::string>({"1.5"})}));

  const auto timestamps = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<Timestamp>(
           {Timestamp(0, 0), Timestamp(1'767'314'700, 0)}),
       makeFlatVector<std::string>({"1970-01-01 00:00:00.000", "x"})});
  EXPECT_EQ(
      reasonFor(timestamps, "cast(c0 as varchar) like '2026-%'")
          .rfind(
              "cuDF Hive reader cannot evaluate a remaining filter with a "
              "cast from TIMESTAMP to VARCHAR: ",
              0),
      0);
  assertRemainingFilterOnCpu(
      timestamps,
      "cast(c0 as varchar) like '2026-%'",
      makeRowVector(
          {"c0", "c1"},
          {makeFlatVector<Timestamp>({Timestamp(1'767'314'700, 0)}),
           makeFlatVector<std::string>({"x"})}));
  assertRemainingFilterOnCpu(
      timestamps,
      "c1 = cast(TIMESTAMP '1970-01-01 00:00:00' as varchar) or c0 is null",
      makeRowVector(
          {"c0", "c1"},
          {makeFlatVector<Timestamp>({Timestamp(0, 0)}),
           makeFlatVector<std::string>({"1970-01-01 00:00:00.000"})}));
}

// The text of a DATE depends on no session setting, so a remaining filter that
// casts one to VARCHAR runs on the data source.
TEST_F(TableScanTest, remainingFilterCastDateToVarchar) {
  const auto day = DATE()->toDays("2026-01-02");
  const auto filePath = TempFilePath::create();
  auto plan = makeRemainingFilterPlan(
      makeRowVector({"c0"}, {makeFlatVector<int32_t>({day, 0}, DATE())}),
      "cast(c0 as varchar) like '2026-%'",
      filePath);
  AssertQueryBuilder(plan)
      .splits(makeCudfHiveConnectorSplits({filePath}))
      .assertResults(
          makeRowVector({"c0"}, {makeFlatVector<int32_t>({day}, DATE())}));
}

// A remaining filter with a function no cuDF evaluator implements, such as
// strpos, used to reach the cuDF data source, whose constructor failed the
// task ("No cuDF expression evaluator can handle"). The connector keeps such
// a scan on the CPU data source, which evaluates the filter; a filter the
// evaluators handle keeps the scan on the GPU (patch 42). regexp_like, the
// other example this test used, runs on the GPU since patch 69, and the
// two-argument strpos since Patch 98 (strings family): it is now a GPU-staying
// case at the end. Three-argument strpos and levenshtein_distance have none.
TEST_F(TableScanTest, remainingFilterWithoutCudfEvaluatorRunsOnCpu) {
  const auto data = makeRowVector(
      {"result", "id"},
      {makeNullableFlatVector<std::string>(
           {"inf", "1.5", "-inf", std::nullopt, "info", "0"}),
       makeFlatVector<int64_t>({1, 2, 3, 4, 5, 6})});
  const auto matching = makeRowVector(
      {"result", "id"},
      {makeFlatVector<std::string>({"inf", "-inf", "info"}),
       makeFlatVector<int64_t>({1, 3, 5})});
  // Patch 99 (test): two-argument strpos runs on the GPU since Patch 98 (the
  // GPU-staying loop below); the three-argument form (instance) has no cuDF
  // evaluator, nor has levenshtein_distance ("inf" 0, "-inf" 1, "info" 1).
  assertRemainingFilterOnCpu(data, "strpos(result, 'inf', 1) > 0", matching);
  assertRemainingFilterOnCpu(
      data, "levenshtein_distance(result, 'inf') <= 1", matching);
  // The function's NULL result on the null row fails the filter.
  assertRemainingFilterOnCpu(
      data,
      "not (levenshtein_distance(result, 'inf') <= 1)",
      makeRowVector(
          {"result", "id"},
          {makeFlatVector<std::string>({"1.5", "0"}),
           makeFlatVector<int64_t>({2, 6})}));
  // The conjunct on id becomes a pushed-down filter; the rest keeps the scan
  // on the CPU.
  assertRemainingFilterOnCpu(
      data,
      "id > 1 and levenshtein_distance(result, 'inf') <= 1",
      makeRowVector(
          {"result", "id"},
          {makeFlatVector<std::string>({"-inf", "info"}),
           makeFlatVector<int64_t>({3, 5})}));

  // A filter the cuDF evaluators handle stays on the GPU data source; since
  // Patch 98 that includes two-argument strpos (Patch 99 test change).
  for (const auto& gpuFilter : {std::string("strpos(result, 'inf') > 0")}) {
    SCOPED_TRACE(gpuFilter);
    const auto gpuPath = TempFilePath::create();
    auto gpuPlan = makeRemainingFilterPlan(data, gpuFilter, gpuPath);
    EXPECT_FALSE(cudfScanUnsupportedReason(gpuPlan).has_value());
    std::shared_ptr<Task> gpuTask;
    auto gpuResult = AssertQueryBuilder(gpuPlan)
                         .splits(makeCudfHiveConnectorSplits({gpuPath}))
                         .copyResults(pool_.get(), gpuTask);
    facebook::velox::test::assertEqualVectors(matching, gpuResult);
    EXPECT_EQ(toOperatorStats(gpuTask->taskStats()).count("CudfToVelox"), 1);
  }
  const auto filePath = TempFilePath::create();
  auto plan =
      makeRemainingFilterPlan(data, "result = 'inf' or id = 6", filePath);
  EXPECT_FALSE(cudfScanUnsupportedReason(plan).has_value());
  std::shared_ptr<Task> task;
  auto result = AssertQueryBuilder(plan)
                    .splits(makeCudfHiveConnectorSplits({filePath}))
                    .copyResults(pool_.get(), task);
  facebook::velox::test::assertEqualVectors(
      makeRowVector(
          {"result", "id"},
          {makeFlatVector<std::string>({"inf", "0"}),
           makeFlatVector<int64_t>({1, 6})}),
      result);
  EXPECT_EQ(toOperatorStats(task->taskStats()).count("CudfToVelox"), 1);
}

// A remaining filter on a nested field, s.a > 1 here, is extracted into a
// subfield filter on the path s.a. The cuDF data source reads a column by
// that name and converts the filter against the top-level row type, both of
// which fail, so the connector keeps such a scan on the CPU data source,
// which applies the filter (patch 42). The CPU Parquet writer names the
// struct's fields in the file for the CPU reader.
TEST_F(TableScanTest, remainingFilterOnNestedFieldRunsOnCpu) {
  const auto data = makeRowVector(
      {"s", "id"},
      {makeRowVector(
           {"a", "b"},
           {makeFlatVector<int64_t>({1, 2, 3}),
            makeFlatVector<int64_t>({10, 20, 30})}),
       makeFlatVector<int64_t>({1, 2, 3})});
  const auto filePath = TempFilePath::create();
  writeCompactDecimalParquet(filePath, data);
  const auto rowType = asRowType(data->type());
  auto plan =
      PlanBuilder(pool_.get())
          .startTableScan()
          .connectorId(kCudfHiveConnectorId)
          .outputType(rowType)
          .dataColumns(rowType)
          .assignments(HiveConnectorTestBase::allRegularColumns(rowType))
          .remainingFilter("s.a > 1")
          .endTableScan()
          .planNode();
  EXPECT_TRUE(cudfScanUnsupportedReason(plan).has_value());
  std::shared_ptr<Task> task;
  auto result = AssertQueryBuilder(plan)
                    .splits(makeCudfHiveConnectorSplits({filePath}))
                    .copyResults(pool_.get(), task);
  facebook::velox::test::assertEqualVectors(
      makeRowVector(
          {"s", "id"},
          {makeRowVector(
               {"a", "b"},
               {makeFlatVector<int64_t>({2, 3}),
                makeFlatVector<int64_t>({20, 30})}),
           makeFlatVector<int64_t>({2, 3})}),
      result);
  EXPECT_EQ(toOperatorStats(task->taskStats()).count("CudfToVelox"), 0);
}

// A remaining filter with a time-zone-sensitive date_trunc is evaluated in
// the session time zone when adjust_timestamp_to_session_timezone is on,
// which no cuDF evaluator does, so under that session the connector keeps the
// scan on the CPU data source; without the adjustment it stays on the GPU
// (patch 42). The session settings reach the check from the driver's
// QueryConfig at plan time and from the ConnectorQueryCtx when the data
// source is built.
TEST_F(TableScanTest, remainingFilterTimezoneSensitiveDateTruncRunsOnCpu) {
  // 2026-08-09 00:00:00 UTC, 07:00:00 UTC (midnight of that day in
  // America/Los_Angeles, UTC-7 in August) and 12:00:00 UTC.
  constexpr int64_t kDayStart = 1'786'233'600;
  const Timestamp utcMidnight(kDayStart, 0);
  const Timestamp losAngelesMidnight(kDayStart + 7 * 3'600, 0);
  const auto data = makeRowVector(
      {"ts", "id"},
      {makeFlatVector<Timestamp>(
           {utcMidnight,
            losAngelesMidnight,
            Timestamp(kDayStart + 12 * 3'600, 0)}),
       makeFlatVector<int64_t>({1, 2, 3})});
  const auto filePath = TempFilePath::create();
  // True for the row at midnight of its day in the time zone the truncation
  // uses.
  auto plan =
      makeRemainingFilterPlan(data, "date_trunc('day', ts) = ts", filePath);

  // Under America/Los_Angeles with the adjustment the CPU truncates in that
  // zone.
  EXPECT_TRUE(cudfScanUnsupportedReason(
                  plan,
                  {{core::QueryConfig::kSessionTimezone, "America/Los_Angeles"},
                   {core::QueryConfig::kAdjustTimestampToTimezone, "true"}})
                  .has_value());
  {
    std::shared_ptr<Task> task;
    auto result =
        AssertQueryBuilder(plan)
            .config(core::QueryConfig::kAdjustTimestampToTimezone, "true")
            .config(core::QueryConfig::kSessionTimezone, "America/Los_Angeles")
            .splits(makeCudfHiveConnectorSplits({filePath}))
            .copyResults(pool_.get(), task);
    facebook::velox::test::assertEqualVectors(
        makeRowVector(
            {"ts", "id"},
            {makeFlatVector<Timestamp>({losAngelesMidnight}),
             makeFlatVector<int64_t>({2})}),
        result);
    EXPECT_EQ(toOperatorStats(task->taskStats()).count("CudfToVelox"), 0);
  }

  // Without the adjustment both sides truncate in UTC and the scan stays on
  // the GPU, whatever the session time zone.
  EXPECT_FALSE(
      cudfScanUnsupportedReason(
          plan, {{core::QueryConfig::kSessionTimezone, "America/Los_Angeles"}})
          .has_value());
  EXPECT_FALSE(cudfScanUnsupportedReason(plan).has_value());
  {
    std::shared_ptr<Task> task;
    auto result =
        AssertQueryBuilder(plan)
            .config(core::QueryConfig::kSessionTimezone, "America/Los_Angeles")
            .splits(makeCudfHiveConnectorSplits({filePath}))
            .copyResults(pool_.get(), task);
    facebook::velox::test::assertEqualVectors(
        makeRowVector(
            {"ts", "id"},
            {makeFlatVector<Timestamp>({utcMidnight}),
             makeFlatVector<int64_t>({1})}),
        result);
    EXPECT_EQ(toOperatorStats(task->taskStats()).count("CudfToVelox"), 1);
  }
}

// A pushed-down filter on a partition key is tested per split with
// common::Filter, which handles every kind, so a kind without an AST
// conversion keeps the scan on the GPU when it is on a partition key, and
// moves it to the CPU on a data column (patch 42).
TEST_F(TableScanTest, partitionKeyFilterOfUnconvertedKindStaysOnGpu) {
  const auto data = makeRowVector({"id"}, {makeFlatVector<int64_t>({1, 2, 3})});
  const auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), data);
  // NOT IN (1, 3) is extracted into a NegatedBigintValuesUsingBitmask, a
  // kind without an AST conversion.
  auto plan =
      PlanBuilder(pool_.get())
          .startTableScan()
          .connectorId(kCudfHiveConnectorId)
          .outputType(ROW({"id", "pk"}, {BIGINT(), BIGINT()}))
          .assignments(
              {{"id", HiveConnectorTestBase::regularColumn("id", BIGINT())},
               {"pk", HiveConnectorTestBase::partitionKey("pk", BIGINT())}})
          .remainingFilter("pk NOT IN (1, 3)")
          .endTableScan()
          .planNode();
  EXPECT_FALSE(cudfScanUnsupportedReason(plan).has_value());
  EXPECT_TRUE(cudfScanUnsupportedReason(
                  makeRemainingFilterPlan(
                      data, "id NOT IN (1, 3)", TempFilePath::create()))
                  .has_value());

  // A split whose key passes the filter yields every row, one whose key the
  // filter rejects none.
  std::shared_ptr<Task> task;
  auto result =
      AssertQueryBuilder(plan)
          .split(makePartitionedSplit(filePath->getPath(), {{"pk", "2"}}))
          .copyResults(pool_.get(), task);
  facebook::velox::test::assertEqualVectors(
      makeRowVector(
          {"id", "pk"},
          {makeFlatVector<int64_t>({1, 2, 3}),
           makeFlatVector<int64_t>({2, 2, 2})}),
      result);
  EXPECT_EQ(toOperatorStats(task->taskStats()).count("CudfToVelox"), 1);
  AssertQueryBuilder(plan)
      .split(makePartitionedSplit(filePath->getPath(), {{"pk", "3"}}))
      .assertEmptyResults();
}

// A pushed-down filter that inspects the value of a TIMESTAMP WITH TIME ZONE
// column is refused by the cuDF data source (the reader filters the raw
// Parquet timestamps before the column is packed), so the connector keeps
// such a scan on the CPU data source; a null test on the column inspects no
// value and stays (patch 42).
TEST_F(TableScanTest, timestampWithTimeZoneFilterPushdownRunsOnCpu) {
  const auto rowType =
      ROW({"tz", "id"}, {TIMESTAMP_WITH_TIME_ZONE(), BIGINT()});
  const facebook::velox::connector::ColumnHandleMap assignments{
      {"id", HiveConnectorTestBase::regularColumn("id", BIGINT())}};
  const auto reason = [&](std::unique_ptr<common::Filter> filter) {
    common::SubfieldFilters filters;
    filters.emplace(common::Subfield("tz"), std::move(filter));
    return cudfHandleUnsupportedReason(
        makeTableHandle("parquet_table", rowType, std::move(filters), nullptr),
        assignments);
  };
  EXPECT_TRUE(
      reason(std::make_unique<common::BigintRange>(0, 10, false)).has_value());
  EXPECT_FALSE(reason(std::make_unique<common::IsNotNull>()).has_value());
  EXPECT_FALSE(reason(std::make_unique<common::IsNull>()).has_value());
}

// AlwaysTrue on a REAL or DOUBLE column keeps a NaN row: its AST is the
// IsNotNull tree, not column == column, which IEEE comparison makes false
// for NaN (patch 42).
TEST_F(TableScanTest, alwaysTrueFilterKeepsNaN) {
  const auto rowType = ROW({"d", "id"}, {DOUBLE(), BIGINT()});
  const auto data = makeRowVector(
      {"d", "id"},
      {makeNullableFlatVector<double>(
           {1.5, std::numeric_limits<double>::quiet_NaN(), std::nullopt}),
       makeFlatVector<int64_t>({1, 2, 3})});
  const auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), data);
  common::SubfieldFilters filters;
  filters.emplace(
      common::Subfield("d"), std::make_unique<common::AlwaysTrue>());
  auto plan =
      PlanBuilder()
          .startTableScan()
          .outputType(ROW({"id"}, {BIGINT()}))
          .tableHandle(makeTableHandle(
              "parquet_table", rowType, std::move(filters), nullptr))
          .assignments(
              {{"id", HiveConnectorTestBase::regularColumn("id", BIGINT())}})
          .endTableScan()
          .planNode();
  EXPECT_FALSE(cudfScanUnsupportedReason(plan).has_value());
  std::shared_ptr<Task> task;
  auto result = AssertQueryBuilder(plan)
                    .splits(makeCudfHiveConnectorSplits({filePath}))
                    .copyResults(pool_.get(), task);
  facebook::velox::test::assertEqualVectors(
      makeRowVector({"id"}, {makeFlatVector<int64_t>({1, 2, 3})}), result);
  EXPECT_EQ(toOperatorStats(task->taskStats()).count("CudfToVelox"), 1);
}

// presto_cpp sends `ts >= TIMESTAMP 'a' AND ts < TIMESTAMP 'b'` as a
// TimestampRange whose exclusive bound is moved back by a nanosecond
// (timestampRangeToFilter). The AST conversion had no case for the kind, so
// the cuDF data source failed the task (patch 42). The literals take the
// reader's timestamp unit, TIMESTAMP_MILLISECONDS by default, the lower bound
// rounded up and the upper bound down, so the moved bound keeps excluding the
// boundary value in that coarser unit.
TEST_F(TableScanTest, timestampRangeFilterPushdown) {
  // The file is written in the reader's default unit; the stored values are
  // whole milliseconds.
  auto& config = CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  config.timestampUnit = cudf::type_id::TIMESTAMP_MILLISECONDS;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };

  // 2026-08-09 00:00:00 UTC and 2026-08-10 00:00:00 UTC, the bounds of the
  // query that returned no rows.
  constexpr int64_t kDayStart = 1'786'233'600;
  constexpr int64_t kNextDayStart = 1'786'320'000;
  constexpr uint64_t kMilli = 1'000'000;
  const auto rowType = ROW({"ts", "id"}, {TIMESTAMP(), BIGINT()});
  const auto data = makeRowVector(
      {"ts", "id"},
      {makeNullableFlatVector<Timestamp>(
           {Timestamp(kDayStart - 1, 999 * kMilli), // 1: 23:59:59.999 before
            Timestamp(kDayStart, 0), // 2: 00:00:00.000
            Timestamp(kDayStart, kMilli), // 3: 00:00:00.001
            Timestamp(kDayStart + 43'200, 0), // 4: 12:00:00.000
            Timestamp(kNextDayStart - 1, 999 * kMilli), // 5: 23:59:59.999
            Timestamp(kNextDayStart, 0), // 6: 00:00:00.000 the next day
            std::nullopt}), // 7
       makeFlatVector<int64_t>({1, 2, 3, 4, 5, 6, 7})});
  const auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), data);

  // Scans the ids of the rows the TimestampRange [lower, upper] on ts admits,
  // on the GPU, expecting 'expectedIds'.
  const auto check = [&](const Timestamp& lower,
                         const Timestamp& upper,
                         bool nullAllowed,
                         const std::vector<int64_t>& expectedIds) {
    common::SubfieldFilters filters;
    filters.emplace(
        common::Subfield("ts"),
        std::make_unique<common::TimestampRange>(lower, upper, nullAllowed));
    SCOPED_TRACE(filters.begin()->second->toString());
    auto plan =
        PlanBuilder()
            .startTableScan()
            .outputType(ROW({"id"}, {BIGINT()}))
            .tableHandle(makeTableHandle(
                "parquet_table", rowType, std::move(filters), nullptr))
            .assignments(
                {{"id", HiveConnectorTestBase::regularColumn("id", BIGINT())}})
            .endTableScan()
            .planNode();
    EXPECT_FALSE(cudfScanUnsupportedReason(plan).has_value());
    std::shared_ptr<Task> task;
    auto result = AssertQueryBuilder(plan)
                      .splits(makeCudfHiveConnectorSplits({filePath}))
                      .copyResults(pool_.get(), task);
    facebook::velox::test::assertEqualVectors(
        makeRowVector({"id"}, {makeFlatVector<int64_t>(expectedIds)}), result);
    EXPECT_EQ(toOperatorStats(task->taskStats()).count("CudfToVelox"), 1);
  };

  const Timestamp dayStart(kDayStart, 0);
  const Timestamp nextDayStart(kNextDayStart, 0);
  // ts >= '2026-08-09' AND ts < '2026-08-10' as presto_cpp sends it: the
  // upper bound a nanosecond before the next day rounds down to 23:59:59.999
  // and still excludes the next day.
  const Timestamp lastNanoOfDay(kNextDayStart - 1, 999'999'999);
  check(dayStart, lastNanoOfDay, false, {2, 3, 4, 5});
  check(dayStart, lastNanoOfDay, true, {2, 3, 4, 5, 7});
  // Both bounds inclusive.
  check(dayStart, nextDayStart, false, {2, 3, 4, 5, 6});
  // A lower bound between two milliseconds rounds up to the later one.
  check(Timestamp(kDayStart, kMilli / 2), nextDayStart, false, {3, 4, 5, 6});
  // An upper bound between two milliseconds rounds down to the earlier one.
  check(Timestamp::min(), Timestamp(kDayStart, kMilli / 2), false, {1, 2});
  // One side or both unbounded.
  check(dayStart, Timestamp::max(), false, {2, 3, 4, 5, 6});
  check(Timestamp::min(), Timestamp::max(), false, {1, 2, 3, 4, 5, 6});
  check(Timestamp::min(), Timestamp::max(), true, {1, 2, 3, 4, 5, 6, 7});
  // A single value.
  check(dayStart, dayStart, false, {2});
  // No millisecond lies between the bounds: no non-null row passes.
  check(
      Timestamp(kDayStart, kMilli / 5),
      Timestamp(kDayStart, kMilli / 2),
      false,
      {});
  check(
      Timestamp(kDayStart, kMilli / 5),
      Timestamp(kDayStart, kMilli / 2),
      true,
      {7});

  // The same predicate as a remaining filter, the form a Velox client gives:
  // the data source extracts it into a TimestampRange, ExprToSubfieldFilter
  // moving the exclusive bound by a nanosecond as presto_cpp does, and has no
  // remaining filter left to evaluate.
  auto plan =
      PlanBuilder(pool_.get())
          .startTableScan()
          .connectorId(kCudfHiveConnectorId)
          .outputType(ROW({"id"}, {BIGINT()}))
          .dataColumns(rowType)
          .assignments(
              {{"id", HiveConnectorTestBase::regularColumn("id", BIGINT())}})
          .remainingFilter(
              "ts >= '2026-08-09 00:00:00'::TIMESTAMP AND "
              "ts < '2026-08-10 00:00:00'::TIMESTAMP")
          .endTableScan()
          .planNode();
  EXPECT_FALSE(cudfScanUnsupportedReason(plan).has_value());
  std::shared_ptr<Task> task;
  auto result = AssertQueryBuilder(plan)
                    .splits(makeCudfHiveConnectorSplits({filePath}))
                    .copyResults(pool_.get(), task);
  facebook::velox::test::assertEqualVectors(
      makeRowVector({"id"}, {makeFlatVector<int64_t>({2, 3, 4, 5})}), result);
  auto planStats = toPlanStats(task->taskStats());
  const auto& scanStats = planStats.at(plan->id());
  const auto it = scanStats.customStats.find("totalRemainingFilterWallNanos");
  ASSERT_NE(it, scanStats.customStats.end());
  EXPECT_EQ(it->second.sum, 0);
}

// The literals of a TimestampRange take the reader's unit: the session
// property parquet.reader.timestamp_type (the integer value of the
// cudf::type_id, as CudfHiveConfig reads it) selects seconds, micro- or
// nanoseconds here, with the file written in the same unit. A bound between
// two ticks rounds inward, a tick-exact bound is exact (patch 42).
TEST_F(TableScanTest, timestampRangeFilterPushdownReaderUnit) {
  // 2026-08-09 00:00:00 UTC and 2026-08-10 00:00:00 UTC.
  constexpr int64_t kDayStart = 1'786'233'600;
  constexpr int64_t kNextDayStart = 1'786'320'000;
  const auto rowType = ROW({"ts", "id"}, {TIMESTAMP(), BIGINT()});
  auto& config = CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };

  for (const auto unit :
       {cudf::type_id::TIMESTAMP_SECONDS,
        cudf::type_id::TIMESTAMP_MICROSECONDS,
        cudf::type_id::TIMESTAMP_NANOSECONDS}) {
    SCOPED_TRACE(fmt::format("reader unit {}", static_cast<int32_t>(unit)));
    const uint64_t tickNanos = unit == cudf::type_id::TIMESTAMP_SECONDS
        ? 1'000'000'000
        : unit == cudf::type_id::TIMESTAMP_MICROSECONDS ? 1'000
                                                        : 1;
    // The tick after the day's start.
    const Timestamp tickAfterDayStart(
        kDayStart + static_cast<int64_t>(tickNanos / 1'000'000'000),
        tickNanos % 1'000'000'000);
    // The fixture writes in 'unit'; every stored value is a whole tick.
    config.timestampUnit = unit;
    const auto data = makeRowVector(
        {"ts", "id"},
        {makeNullableFlatVector<Timestamp>(
             {Timestamp(kDayStart - 1, 0), // 1: a second before the day
              Timestamp(kDayStart, 0), // 2: the day's start
              tickAfterDayStart, // 3
              Timestamp(kNextDayStart - 1, 1'000'000'000 - tickNanos), // 4
              Timestamp(kNextDayStart, 0), // 5: the next day
              std::nullopt}), // 6
         makeFlatVector<int64_t>({1, 2, 3, 4, 5, 6})});
    const auto filePath = TempFilePath::create();
    writeToFile(filePath->getPath(), data);

    // Scans the ids of the rows the TimestampRange [lower, upper] on ts
    // admits with the reader in 'unit', on the GPU, expecting 'expectedIds'.
    const auto check = [&](const Timestamp& lower,
                           const Timestamp& upper,
                           bool nullAllowed,
                           const std::vector<int64_t>& expectedIds) {
      common::SubfieldFilters filters;
      filters.emplace(
          common::Subfield("ts"),
          std::make_unique<common::TimestampRange>(lower, upper, nullAllowed));
      SCOPED_TRACE(filters.begin()->second->toString());
      auto plan =
          PlanBuilder()
              .startTableScan()
              .outputType(ROW({"id"}, {BIGINT()}))
              .tableHandle(makeTableHandle(
                  "parquet_table", rowType, std::move(filters), nullptr))
              .assignments(
                  {{"id",
                    HiveConnectorTestBase::regularColumn("id", BIGINT())}})
              .endTableScan()
              .planNode();
      EXPECT_FALSE(cudfScanUnsupportedReason(plan).has_value());
      std::shared_ptr<Task> task;
      auto result = AssertQueryBuilder(plan)
                        .connectorSessionProperty(
                            kCudfHiveConnectorId,
                            facebook::velox::cudf_velox::connector::hive::
                                CudfHiveConfig::kTimestampTypeSession,
                            std::to_string(static_cast<int32_t>(unit)))
                        .splits(makeCudfHiveConnectorSplits({filePath}))
                        .copyResults(pool_.get(), task);
      facebook::velox::test::assertEqualVectors(
          makeRowVector({"id"}, {makeFlatVector<int64_t>(expectedIds)}),
          result);
      EXPECT_EQ(toOperatorStats(task->taskStats()).count("CudfToVelox"), 1);
    };

    const Timestamp dayStart(kDayStart, 0);
    const Timestamp nextDayStart(kNextDayStart, 0);
    // presto_cpp's form of ts >= day AND ts < next day: the upper bound a
    // nanosecond before the next day rounds down to the last tick of the day.
    check(
        dayStart, Timestamp(kNextDayStart - 1, 999'999'999), false, {2, 3, 4});
    // A lower bound a nanosecond after the day's start rounds up to the next
    // tick; in nanoseconds it is that tick.
    check(Timestamp(kDayStart, 1), nextDayStart, false, {3, 4, 5});
    // An upper bound a nanosecond before the tick after the day's start
    // rounds down to the day's start; in nanoseconds it is the day's start.
    check(Timestamp::min(), Timestamp(kDayStart, tickNanos - 1), false, {1, 2});
    // A single tick.
    check(tickAfterDayStart, tickAfterDayStart, false, {3});
    // Both bounds inclusive, with the nulls.
    check(dayStart, nextDayStart, true, {2, 3, 4, 5, 6});
  }
}

// isSubfieldFilterSupportedByCudf() mirrors the cases of the AST conversion:
// one filter of every FilterKind (patch 42).
TEST_F(TableScanTest, subfieldFilterSupportedByCudf) {
  EXPECT_TRUE(isSubfieldFilterSupportedByCudf(common::AlwaysFalse()));
  EXPECT_TRUE(isSubfieldFilterSupportedByCudf(common::AlwaysTrue()));
  EXPECT_TRUE(isSubfieldFilterSupportedByCudf(common::IsNull()));
  EXPECT_TRUE(isSubfieldFilterSupportedByCudf(common::IsNotNull()));
  EXPECT_TRUE(isSubfieldFilterSupportedByCudf(common::BoolValue(true, false)));
  EXPECT_TRUE(
      isSubfieldFilterSupportedByCudf(common::BigintRange(1, 10, false)));
  EXPECT_TRUE(isSubfieldFilterSupportedByCudf(
      common::BigintValuesUsingHashTable(1, 1'000'000, {1, 1'000'000}, false)));
  EXPECT_TRUE(isSubfieldFilterSupportedByCudf(
      common::BigintValuesUsingBitmask(1, 10, {1, 10}, false)));
  EXPECT_TRUE(isSubfieldFilterSupportedByCudf(
      common::NegatedBigintRange(1, 10, false)));
  EXPECT_FALSE(isSubfieldFilterSupportedByCudf(
      common::NegatedBigintValuesUsingHashTable(
          1, 1'000'000, {1, 1'000'000}, false)));
  EXPECT_FALSE(isSubfieldFilterSupportedByCudf(
      common::NegatedBigintValuesUsingBitmask(1, 10, {1, 10}, false)));
  EXPECT_TRUE(isSubfieldFilterSupportedByCudf(
      common::DoubleRange(0.0, false, false, 1.0, false, false, false)));
  EXPECT_TRUE(isSubfieldFilterSupportedByCudf(
      common::FloatRange(0.0f, false, false, 1.0f, false, false, false)));
  EXPECT_TRUE(isSubfieldFilterSupportedByCudf(
      common::BytesRange("a", false, false, "b", false, false, false)));
  EXPECT_FALSE(isSubfieldFilterSupportedByCudf(
      common::NegatedBytesRange("a", false, false, "b", false, false, false)));
  EXPECT_TRUE(
      isSubfieldFilterSupportedByCudf(common::BytesValues({"a"}, false)));
  EXPECT_TRUE(isSubfieldFilterSupportedByCudf(
      common::NegatedBytesValues({"a"}, false)));
  {
    std::vector<std::unique_ptr<common::BigintRange>> ranges;
    ranges.push_back(std::make_unique<common::BigintRange>(1, 2, false));
    ranges.push_back(std::make_unique<common::BigintRange>(5, 6, false));
    EXPECT_TRUE(isSubfieldFilterSupportedByCudf(
        common::BigintMultiRange(std::move(ranges), false)));
  }
  {
    std::vector<std::unique_ptr<common::Filter>> filters;
    filters.push_back(
        std::make_unique<common::BytesRange>(
            "a", false, false, "b", false, false, false));
    filters.push_back(std::make_unique<common::IsNull>());
    EXPECT_TRUE(isSubfieldFilterSupportedByCudf(
        common::MultiRange(std::move(filters), false)));
  }
  {
    // A MultiRange is converted only if every child is.
    std::vector<std::unique_ptr<common::Filter>> filters;
    filters.push_back(
        std::make_unique<common::BytesRange>(
            "a", false, false, "b", false, false, false));
    filters.push_back(
        std::make_unique<common::NegatedBytesRange>(
            "c", false, false, "d", false, false, false));
    EXPECT_FALSE(isSubfieldFilterSupportedByCudf(
        common::MultiRange(std::move(filters), false)));
  }
  EXPECT_TRUE(
      isSubfieldFilterSupportedByCudf(common::HugeintRange(1, 10, false)));
  EXPECT_TRUE(isSubfieldFilterSupportedByCudf(
      common::TimestampRange(Timestamp(0, 0), Timestamp(1, 0), false)));
  EXPECT_TRUE(isSubfieldFilterSupportedByCudf(
      common::HugeintValuesUsingHashTable(1, 10, {1, 10}, false)));
  EXPECT_FALSE(isSubfieldFilterSupportedByCudf(
      common::BigintValuesUsingBloomFilter(100, false)));
}

TEST_F(TableScanTest, unsupportedScanColumnProjectedOut) {
  auto rowType = ROW({"k", "m"}, {BIGINT(), MAP(BIGINT(), BIGINT())});
  auto filePath = writeUnsupportedMapInput();

  auto assignments =
      facebook::velox::exec::test::HiveConnectorTestBase::allRegularColumns(
          rowType);
  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .connectorId(kCudfHiveConnectorId)
                  .outputType(rowType)
                  .dataColumns(rowType)
                  .assignments(assignments)
                  .endTableScan()
                  .project({"k"})
                  .planNode();

  std::shared_ptr<Task> task;
  auto result = AssertQueryBuilder(plan)
                    .config(cudf_velox::CudfConfig::kCudfAllowCpuFallback, true)
                    .split(makeCudfHiveConnectorSplit(filePath->getPath()))
                    .copyResults(pool(), task);
  auto expected = makeRowVector({"k"}, {makeFlatVector<int64_t>({1, 2})});
  facebook::velox::test::assertEqualVectors(expected, result);

  const auto operatorStats = toOperatorStats(task->taskStats());
  EXPECT_EQ(operatorStats.count("CudfFilterProject"), 0);
  EXPECT_EQ(operatorStats.count("FilterProject"), 1);
}

TEST_F(TableScanTest, unsupportedScanOutputFallsBack) {
  auto rowType = ROW({"k", "m"}, {BIGINT(), MAP(BIGINT(), BIGINT())});
  auto filePath = writeUnsupportedMapInput();

  auto assignments =
      facebook::velox::exec::test::HiveConnectorTestBase::allRegularColumns(
          rowType);
  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .connectorId(kCudfHiveConnectorId)
                  .outputType(rowType)
                  .dataColumns(rowType)
                  .assignments(assignments)
                  .endTableScan()
                  .planNode();

  auto expected = makeRowVector(
      {"k", "m"},
      {makeFlatVector<int64_t>({1, 2}),
       makeMapVector<int64_t, int64_t>({{{10, 100}}, {{20, 200}}})});
  AssertQueryBuilder(plan)
      .config(cudf_velox::CudfConfig::kCudfAllowCpuFallback, true)
      .split(makeCudfHiveConnectorSplit(filePath->getPath()))
      .assertResults(expected);
}

// Velox's parquet writer stores DECIMAL(7, 2) as INT32 when
// enableStoreDecimalAsInteger is true, and cuDF's reader maps INT32 decimals
// to DECIMAL32. Velox short decimals are always DECIMAL64, so the scan output
// must be cast from DECIMAL32 to DECIMAL64.
TEST_F(TableScanTest, lowPrecisionDecimalScan) {
  auto rowType = ROW({"d"}, {DECIMAL(7, 2)});
  auto vector = makeRowVector(
      {"d"},
      {makeNullableFlatVector<int64_t>(
          {12345, std::nullopt, -2500, 300}, DECIMAL(7, 2))});
  assertDecimalScanRoundTrip(vector, rowType);
}

TEST_F(TableScanTest, lowPrecisionDecimalScanNoCast) {
  auto rowType = ROW({"d"}, {DECIMAL(12, 4)});
  auto vector = makeRowVector(
      {"d"},
      {makeNullableFlatVector<int64_t>(
          {123456789, std::nullopt, -999999}, DECIMAL(12, 4))});
  assertDecimalScanRoundTrip(vector, rowType);
}

TEST_F(TableScanTest, nestedDecimalScan) {
  auto rowType = ROW({"s"}, {ROW({"x", "d"}, {INTEGER(), DECIMAL(7, 2)})});
  auto vector = makeRowVector(
      {"s"},
      {makeRowVector(
          {"x", "d"},
          {makeNullableFlatVector<int32_t>({1, 2, std::nullopt}),
           makeNullableFlatVector<int64_t>(
               {100, std::nullopt, -200}, DECIMAL(7, 2))})});
  assertDecimalScanRoundTrip(vector, rowType);
}

TEST_F(TableScanTest, arrayDecimalScan) {
  auto rowType = ROW({"a"}, {ARRAY(DECIMAL(7, 2))});
  auto elements = makeNullableFlatVector<int64_t>(
      {100, 200, std::nullopt, 300}, DECIMAL(7, 2));
  auto vector = makeRowVector({"a"}, {makeArrayVector({0, 2}, elements)});
  assertDecimalScanRoundTrip(vector, rowType);
}

// Exercises the recursive cast through struct -> struct -> list nesting so a
// decimal buried several levels deep is normalized. Schema:
// struct<int, decimal, struct<int, list<decimal>>>.
TEST_F(TableScanTest, multiLevelNestedDecimalScan) {
  auto rowType =
      ROW({"s"},
          {ROW(
              {"x", "d", "nested"},
              {INTEGER(),
               DECIMAL(7, 2),
               ROW({"y", "a"}, {INTEGER(), ARRAY(DECIMAL(7, 2))})})});
  auto listElements = makeNullableFlatVector<int64_t>(
      {100, 200, std::nullopt, 300, 400}, DECIMAL(7, 2));
  auto vector = makeRowVector(
      {"s"},
      {makeRowVector(
          {"x", "d", "nested"},
          {makeNullableFlatVector<int32_t>({1, 2, std::nullopt}),
           makeNullableFlatVector<int64_t>(
               {100, std::nullopt, -200}, DECIMAL(7, 2)),
           makeRowVector(
               {"y", "a"},
               {makeNullableFlatVector<int32_t>({10, std::nullopt, 30}),
                makeArrayVector({0, 2, 4}, listElements)})})});
  assertDecimalScanRoundTrip(vector, rowType);
}

// The plain Hive cuDF reader only reads columns stored in the Parquet file, so
// scans with unresolved or synthesized column values are kept on the CPU.
TEST_F(TableScanTest, unsupportedHiveScanColumns) {
  using HiveColumnHandle = facebook::velox::connector::hive::HiveColumnHandle;
  const auto connector = std::dynamic_pointer_cast<
      facebook::velox::cudf_velox::connector::hive::CudfHiveConnector>(
      facebook::velox::connector::ConnectorRegistry::tryGet(
          kCudfHiveConnectorId));
  ASSERT_NE(connector, nullptr);
  const auto makeHandle = [](const std::string& name,
                             const TypePtr& type,
                             HiveColumnHandle::ColumnType columnType =
                                 HiveColumnHandle::ColumnType::kRegular) {
    return std::make_shared<HiveColumnHandle>(
        name,
        columnType,
        type,
        type,
        std::vector<facebook::velox::common::Subfield>{});
  };
  const auto dataColumns = ROW({"id", "name"}, {BIGINT(), VARCHAR()});
  const auto makeTableHandle = [&](facebook::velox::common::SubfieldFilters
                                       filters,
                                   core::TypedExprPtr remainingFilter) {
    return std::make_shared<facebook::velox::connector::hive::HiveTableHandle>(
        kCudfHiveConnectorId,
        "t",
        std::move(filters),
        std::move(remainingFilter),
        dataColumns);
  };
  // Returns the column named in the fallback reason, or "" when supported.
  const auto unsupportedColumn =
      [&](const facebook::velox::connector::ConnectorTableHandlePtr& handle,
          const facebook::velox::connector::ColumnHandleMap& assignments) {
        const auto reason =
            connector->unsupportedGpuScanReason(handle, assignments);
        if (!reason.has_value()) {
          return std::string();
        }
        const auto begin = reason->find('\'') + 1;
        return reason->substr(begin, reason->rfind('\'') - begin);
      };

  facebook::velox::connector::ColumnHandleMap regular{
      {"id", makeHandle("id", BIGINT())}};
  EXPECT_EQ(unsupportedColumn(makeTableHandle({}, nullptr), regular), "");

  // Projected partition key.
  facebook::velox::connector::ColumnHandleMap withPartition{
      {"id", makeHandle("id", BIGINT())},
      {"ds",
       makeHandle(
           "ds", VARCHAR(), HiveColumnHandle::ColumnType::kPartitionKey)}};
  EXPECT_EQ(unsupportedColumn(makeTableHandle({}, nullptr), withPartition), "");

  // Filter on a data column that is not projected is supported.
  facebook::velox::common::SubfieldFilters dataFilter;
  dataFilter[facebook::velox::common::Subfield("name")] =
      std::make_unique<facebook::velox::common::IsNotNull>();
  EXPECT_EQ(
      unsupportedColumn(
          makeTableHandle(std::move(dataFilter), nullptr), regular),
      "");

  // Filter-only column that is not a data column, i.e. a partition column.
  facebook::velox::common::SubfieldFilters partitionFilter;
  partitionFilter[facebook::velox::common::Subfield("ds")] =
      std::make_unique<facebook::velox::common::IsNotNull>();
  EXPECT_EQ(
      unsupportedColumn(
          makeTableHandle(std::move(partitionFilter), nullptr), regular),
      "ds");

  // Remaining filter referencing a partition column.
  auto remainingFilter = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(),
      "is_null",
      std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "ds"));
  EXPECT_EQ(
      unsupportedColumn(makeTableHandle({}, remainingFilter), regular), "ds");
}

TEST_F(TableScanTest, hivePartitionKeyScanFallsBackToCpu) {
  // The scan runs on the CPU Hive data source, which needs the CPU Parquet
  // reader that this cuDF test binary does not register by default.
  facebook::velox::parquet::registerParquetReaderFactory();
  SCOPE_EXIT {
    facebook::velox::parquet::unregisterParquetReaderFactory();
  };
  auto data = makeRowVector({"id"}, {makeFlatVector<int64_t>({1, 2, 3})});
  auto filePath = TempFilePath::create();
  writeToFile(filePath->getPath(), data);

  using HiveColumnHandle = facebook::velox::connector::hive::HiveColumnHandle;
  facebook::velox::connector::ColumnHandleMap assignments{
      {"id",
       std::make_shared<HiveColumnHandle>(
           "id", HiveColumnHandle::ColumnType::kRegular, BIGINT(), BIGINT())},
      {"ds",
       std::make_shared<HiveColumnHandle>(
           "ds",
           HiveColumnHandle::ColumnType::kPartitionKey,
           VARCHAR(),
           VARCHAR())}};
  auto plan = PlanBuilder()
                  .startTableScan()
                  .connectorId(kCudfHiveConnectorId)
                  .outputType(ROW({"id", "ds"}, {BIGINT(), VARCHAR()}))
                  .dataColumns(ROW({"id"}, {BIGINT()}))
                  .assignments(assignments)
                  .endTableScan()
                  .planNode();
  auto split = facebook::velox::connector::hive::HiveConnectorSplitBuilder(
                   filePath->getPath())
                   .connectorId(kCudfHiveConnectorId)
                   .fileFormat(dwio::common::FileFormat::PARQUET)
                   .partitionKey("ds", "2021-01-01")
                   .build();
  auto expected = makeRowVector(
      {"id", "ds"},
      {makeFlatVector<int64_t>({1, 2, 3}),
       makeFlatVector<std::string>(
           {"2021-01-01", "2021-01-01", "2021-01-01"})});
  AssertQueryBuilder(plan).split(split).assertResults(expected);
}
