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

#include "velox/experimental/cudf/connectors/hive/CudfHiveConfig.h"
#include "velox/experimental/cudf/connectors/hive/CudfRowGroupPruning.h"
#include "velox/experimental/cudf/connectors/hive/CudfSplitReader.h"
#include "velox/experimental/cudf/connectors/hive/ParquetFooterCache.h"
#include "velox/experimental/cudf/tests/utils/CudfHiveConnectorTestBase.h"

#include "velox/common/caching/FileHandle.h"
#include "velox/common/config/Config.h"
#include "velox/connectors/hive/HiveConfig.h"
#include "velox/type/tests/SubfieldFiltersBuilder.h"

#include <cudf/ast/expressions.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/types.hpp>

#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {

class MetadataOnlySplitReader final : public CudfSplitReader {
 public:
  using CudfSplitReader::CudfSplitReader;

  cudf::ast::expression const* logicalFilter() const {
    return subfieldFilterAst();
  }

  cudf::ast::expression const* splitFilter() const {
    return pushdownFilter();
  }

  bool hasSplitFilter() const {
    return hasSplitSpecificPushdownFilter();
  }

 protected:
  void prepareSplitInternal(
      dwio::common::RuntimeStats& /*runtimeStats*/) override {}
};

std::vector<cudf::io::parquet::FileMetaData> readFooters(
    const std::string& path) {
  std::vector<std::unique_ptr<cudf::io::datasource>> sources;
  sources.push_back(cudf::io::datasource::create(path));
  return cudf::io::read_parquet_footers(sources);
}

class CudfSplitReaderTest : public ::facebook::velox::cudf_velox::exec::test::
                                CudfHiveConnectorTestBase {
 protected:
  // A split reader of the BIGINT column "c0" with the objects it points at.
  struct TestReader {
    std::shared_ptr<config::ConfigBase> session;
    std::unique_ptr<::facebook::velox::connector::ConnectorQueryCtx> queryCtx;
    std::unique_ptr<FileHandleFactory> fileHandleFactory;
    std::unique_ptr<CudfSplitReader> reader;
  };

  // Returns a reader of 'split' under the session properties 'session' and
  // an empty connector config.
  TestReader makeReader(
      std::shared_ptr<CudfHiveConnectorSplit> split,
      const std::unordered_map<std::string, std::string>& session = {}) {
    TestReader result;
    result.session = std::make_shared<config::ConfigBase>(
        std::unordered_map<std::string, std::string>(session));
    result.queryCtx = ::facebook::velox::connector::ConnectorQueryCtx::Builder()
                          .operatorPool(pool_.get())
                          .connectorPool(pool_.get())
                          .sessionProperties(result.session.get())
                          .queryId("query.CudfSplitReaderTest")
                          .taskId("task.CudfSplitReaderTest")
                          .planNodeId("plan.CudfSplitReaderTest")
                          .build();
    result.fileHandleFactory = std::make_unique<FileHandleFactory>(
        std::make_unique<FileHandleCache>(1000),
        std::make_unique<FileHandleGenerator>());
    const auto rowType = ROW("c0", BIGINT());
    result.reader = std::make_unique<CudfSplitReader>(
        std::move(split),
        makeTableHandle("parquet_table", rowType),
        rowType,
        std::vector<std::string>{"c0"},
        result.fileHandleFactory.get(),
        ioExecutor_.get(),
        result.queryCtx.get(),
        std::make_shared<CudfHiveConfig>(std::make_shared<config::ConfigBase>(
            std::unordered_map<std::string, std::string>{})),
        std::make_shared<io::IoStatistics>(),
        std::make_shared<IoStats>(),
        nullptr);
    return result;
  }
};

TEST_F(CudfSplitReaderTest, setsPushdownFilterAfterReadingMetadata) {
  auto rowType = ROW({"c0"}, {BIGINT()});
  auto dataFile = common::testutil::TempFilePath::create();
  writeToFile(
      dataFile->getPath(),
      makeRowVector({"c0"}, {makeFlatVector<int64_t>({1, 2, 3})}));

  auto properties = std::make_shared<config::ConfigBase>(
      std::unordered_map<std::string, std::string>{});
  auto connectorQueryCtx =
      ::facebook::velox::connector::ConnectorQueryCtx::Builder()
          .operatorPool(pool_.get())
          .connectorPool(pool_.get())
          .sessionProperties(properties.get())
          .queryId("query.CudfSplitReaderTest")
          .taskId("task.CudfSplitReaderTest")
          .planNodeId("plan.CudfSplitReaderTest")
          .build();
  FileHandleFactory fileHandleFactory(
      std::make_unique<FileHandleCache>(1000),
      std::make_unique<FileHandleGenerator>());
  auto split =
      CudfHiveConnectorSplitBuilder(dataFile->getPath())
          .connectorId(
              ::facebook::velox::cudf_velox::exec::test::kCudfHiveConnectorId)
          .build();

  cudf::ast::column_reference logicalFilter{0};
  cudf::ast::column_reference splitFilter{0};
  MetadataOnlySplitReader reader(
      std::move(split),
      ::facebook::velox::cudf_velox::exec::test::CudfHiveConnectorTestBase::
          makeTableHandle("parquet_table", rowType),
      rowType,
      {"c0"},
      &fileHandleFactory,
      ioExecutor_.get(),
      connectorQueryCtx.get(),
      std::make_shared<CudfHiveConfig>(properties),
      std::make_shared<io::IoStatistics>(),
      std::make_shared<IoStats>(),
      &logicalFilter);

  EXPECT_EQ(reader.logicalFilter(), &logicalFilter);
  EXPECT_EQ(reader.splitFilter(), &logicalFilter);
  EXPECT_FALSE(reader.hasSplitFilter());

  const auto* footer = reader.footer();
  ASSERT_NE(footer, nullptr);
  EXPECT_GT(footer->schema.size(), 1);
  EXPECT_EQ(reader.footer(), footer);

  reader.setPushdownFilter(&splitFilter);
  dwio::common::RuntimeStats runtimeStats;
  reader.prepareSplit(runtimeStats);
  EXPECT_EQ(reader.logicalFilter(), &logicalFilter);
  EXPECT_EQ(reader.splitFilter(), &splitFilter);
  EXPECT_TRUE(reader.hasSplitFilter());
  EXPECT_EQ(runtimeStats.processedSplits, 1);
}

// Patch 144: splits that name the version of their file (its size, with the
// modification time when they carry one) take its footer from the
// process-wide cache: the first one reads and caches it, the next ones get
// the very same object without a read. Another modification time is another
// file version. A split without the file size, a session that sets the cache
// size to 0 and a session that ignores missing files read the footer as
// before and leave the cache alone.
TEST_F(CudfSplitReaderTest, parsedFooterCache) {
  auto dataFile = common::testutil::TempFilePath::create();
  writeToFile(
      dataFile->getPath(),
      makeRowVector({"c0"}, {makeFlatVector<int64_t>({1, 2, 3})}));
  const int64_t fileSize = dataFile->fileSize();
  const int64_t modificationTime = dataFile->fileModifiedTime();
  const auto makeSplit = [&](std::optional<int64_t> size,
                             std::optional<int64_t> time) {
    return CudfHiveConnectorSplitBuilder(dataFile->getPath())
        .connectorId(
            ::facebook::velox::cudf_velox::exec::test::kCudfHiveConnectorId)
        .fileProperties(
            FileProperties{.fileSize = size, .modificationTime = time})
        .build();
  };
  auto& cache = ParquetFooterCache::instance();
  cache.clear();

  auto first = makeReader(makeSplit(fileSize, modificationTime));
  const auto* footer = first.reader->footer();
  ASSERT_NE(footer, nullptr);
  EXPECT_EQ(first.reader->footerCacheStats().hits, 0);
  EXPECT_EQ(first.reader->footerCacheStats().misses, 1);
  EXPECT_EQ(cache.stats().numEntries, 1);
  EXPECT_GT(cache.stats().bytes, sizeof(cudf::io::parquet::FileMetaData));

  {
    auto second = makeReader(makeSplit(fileSize, modificationTime));
    EXPECT_EQ(second.reader->footer(), footer);
    EXPECT_EQ(second.reader->footerCacheStats().hits, 1);
    EXPECT_EQ(second.reader->footerCacheStats().misses, 0);
  }
  {
    auto rewritten = makeReader(makeSplit(fileSize, modificationTime + 1));
    const auto* other = rewritten.reader->footer();
    ASSERT_NE(other, nullptr);
    EXPECT_NE(other, footer);
    EXPECT_EQ(rewritten.reader->footerCacheStats().hits, 0);
    EXPECT_EQ(rewritten.reader->footerCacheStats().misses, 1);
    EXPECT_EQ(cache.stats().numEntries, 2);
  }
  {
    auto withoutTime = makeReader(makeSplit(fileSize, std::nullopt));
    EXPECT_NE(withoutTime.reader->footer(), footer);
    EXPECT_EQ(withoutTime.reader->footerCacheStats().misses, 1);
    EXPECT_EQ(cache.stats().numEntries, 3);
  }

  // Not cached.
  const auto expectBypass = [&](TestReader bypassing) {
    const auto* own = bypassing.reader->footer();
    ASSERT_NE(own, nullptr);
    EXPECT_NE(own, footer);
    EXPECT_EQ(own->schema.size(), footer->schema.size());
    EXPECT_EQ(bypassing.reader->footerCacheStats().hits, 0);
    EXPECT_EQ(bypassing.reader->footerCacheStats().misses, 0);
    EXPECT_EQ(cache.stats().numEntries, 3);
  };
  {
    SCOPED_TRACE("split without the file size");
    expectBypass(makeReader(makeSplit(std::nullopt, modificationTime)));
  }
  {
    SCOPED_TRACE("cache size 0");
    expectBypass(makeReader(
        makeSplit(fileSize, modificationTime),
        {{CudfHiveConfig::kParsedFooterCacheBytesSession, "0"}}));
  }
  {
    SCOPED_TRACE("missing files ignored");
    expectBypass(makeReader(
        makeSplit(fileSize, modificationTime),
        {{::facebook::velox::connector::hive::HiveConfig::
              kIgnoreMissingFilesSession,
          "true"}}));
  }
}

// Patch 144: a row group belongs to the split its first page starts in. A
// split in whose byte range none starts is done once its footer is known: it
// gets no cuDF reader and returns no chunk. The split that owns the row
// groups reads them as before.
TEST_F(CudfSplitReaderTest, splitWithoutRowGroups) {
  auto dataFile = common::testutil::TempFilePath::create();
  // One row group per vector.
  writeToFile(
      dataFile->getPath(),
      std::vector<RowVectorPtr>{
          makeRowVector({"c0"}, {makeFlatVector<int64_t>({1, 2, 3})}),
          makeRowVector({"c0"}, {makeFlatVector<int64_t>({4, 5, 6})})});
  const int64_t fileSize = dataFile->fileSize();
  const auto makeSplit = [&](uint64_t start, uint64_t length) {
    return CudfHiveConnectorSplitBuilder(dataFile->getPath())
        .connectorId(
            ::facebook::velox::cudf_velox::exec::test::kCudfHiveConnectorId)
        .start(start)
        .length(length)
        .fileProperties(
            FileProperties{
                .fileSize = fileSize,
                .modificationTime = dataFile->fileModifiedTime()})
        .build();
  };
  ParquetFooterCache::instance().clear();

  {
    // The footer and the page index end the file: no row group starts in
    // its last byte.
    auto tail = makeReader(makeSplit(fileSize - 1, 1));
    dwio::common::RuntimeStats runtimeStats;
    tail.reader->prepareSplit(runtimeStats);
    EXPECT_TRUE(tail.reader->nothingToRead());
    EXPECT_TRUE(tail.reader->exhausted());
    EXPECT_FALSE(tail.reader->emptySplit());
    EXPECT_EQ(tail.reader->estimatedChunkRows(), 0);
    EXPECT_EQ(runtimeStats.processedSplits, 1);
    EXPECT_FALSE(
        tail.reader->next(std::numeric_limits<uint64_t>::max()).has_value());
  }
  {
    // The same footer, from the cache, tells the split of the whole file
    // that it has both row groups.
    auto whole = makeReader(makeSplit(0, fileSize));
    dwio::common::RuntimeStats runtimeStats;
    whole.reader->prepareSplit(runtimeStats);
    EXPECT_EQ(whole.reader->footerCacheStats().hits, 1);
    EXPECT_FALSE(whole.reader->nothingToRead());
    EXPECT_FALSE(whole.reader->exhausted());
    EXPECT_EQ(whole.reader->estimatedChunkRows(), 6);
    auto chunk = whole.reader->next(std::numeric_limits<uint64_t>::max());
    whole.reader->stream().sync();
    ASSERT_TRUE(chunk.has_value());
    EXPECT_EQ(chunk->numRows, 6);
    EXPECT_TRUE(whole.reader->exhausted());
  }
}

// Host-side row-group pruning decides from the footer statistics what cuDF's
// GPU statistics pass would: the row groups a top-level filter rules out are
// dropped, and those the statistics cannot decide are kept.
TEST_F(CudfSplitReaderTest, hostRowGroupPruning) {
  using Indices = std::vector<cudf::size_type>;
  using common::test::SubfieldFiltersBuilder;
  const auto rowType = ROW({"c0", "c1"}, {BIGINT(), VARCHAR()});
  auto dataFile = common::testutil::TempFilePath::create();
  // One row group per vector; no column holds nulls.
  writeToFile(
      dataFile->getPath(),
      std::vector<RowVectorPtr>{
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
               makeFlatVector<std::string>({"g", "h", "i"})})});
  const auto files = readFooters(dataFile->getPath());
  ASSERT_EQ(files.size(), 1);
  ASSERT_EQ(files.front().row_groups.size(), 3);
  const std::vector<Indices> allRowGroups{{0, 1, 2}};
  const Indices all{0, 1, 2};

  auto prune = [&](const common::SubfieldFilters& filters,
                   const RowType& tableType,
                   bool caseInsensitive) {
    int64_t pruned = 0;
    auto kept = pruneRowGroupsWithStatistics(
        files, allRowGroups, filters, tableType, caseInsensitive, &pruned);
    EXPECT_EQ(kept.size(), 1);
    EXPECT_EQ(pruned + static_cast<int64_t>(kept.front().size()), 3);
    return kept.front();
  };
  auto bigintRange = [](const std::string& column, int64_t min, int64_t max) {
    return SubfieldFiltersBuilder()
        .add(column, std::make_unique<common::BigintRange>(min, max, false))
        .build();
  };

  // Every row group lies below the range.
  EXPECT_EQ(prune(bigintRange("c0", 1'000, 1'000), *rowType, false), Indices{});
  // Every row group overlaps the range.
  EXPECT_EQ(
      prune(
          bigintRange("c0", 0, std::numeric_limits<int64_t>::max()),
          *rowType,
          false),
      all);
  // Only the second row group overlaps the range.
  EXPECT_EQ(prune(bigintRange("c0", 4, 6), *rowType, false), Indices{1});
  // String statistics.
  EXPECT_EQ(
      prune(
          SubfieldFiltersBuilder()
              .add(
                  "c1",
                  std::make_unique<common::BytesRange>(
                      "d", false, false, "f", false, false, false))
              .build(),
          *rowType,
          false),
      Indices{1});
  // Filters on two columns prune the union of what each rules out.
  EXPECT_EQ(
      prune(
          SubfieldFiltersBuilder()
              .add("c0", std::make_unique<common::BigintRange>(4, 9, false))
              .add(
                  "c1",
                  std::make_unique<common::BytesRange>(
                      "a", false, false, "c", false, false, false))
              .build(),
          *rowType,
          false),
      Indices{});
  // No column holds nulls: IS NULL rules out every row group, IS NOT NULL
  // none.
  EXPECT_EQ(
      prune(
          SubfieldFiltersBuilder()
              .add("c0", std::make_unique<common::IsNull>())
              .build(),
          *rowType,
          false),
      Indices{});
  EXPECT_EQ(
      prune(
          SubfieldFiltersBuilder()
              .add("c0", std::make_unique<common::IsNotNull>())
              .build(),
          *rowType,
          false),
      all);
  // A column the file does not have and a nested subfield keep every row
  // group.
  const auto widerType =
      ROW({"c0", "c1", "c2"}, {BIGINT(), VARCHAR(), BIGINT()});
  EXPECT_EQ(prune(bigintRange("c2", 1'000, 1'000), *widerType, false), all);
  EXPECT_EQ(prune(bigintRange("c0.x", 1'000, 1'000), *rowType, false), all);

  // Mixed-case file names match a lower-case table name only when the table
  // reads file names lower-cased.
  auto mixedCaseFile = common::testutil::TempFilePath::create();
  writeToFile(
      mixedCaseFile->getPath(),
      std::vector<RowVectorPtr>{
          makeRowVector({"C0"}, {makeFlatVector<int64_t>({1, 2, 3})}),
          makeRowVector({"C0"}, {makeFlatVector<int64_t>({7, 8, 9})})});
  const auto mixedCaseFiles = readFooters(mixedCaseFile->getPath());
  const std::vector<Indices> twoRowGroups{{0, 1}};
  const auto unmatched = bigintRange("c0", 1'000, 1'000);
  EXPECT_EQ(
      pruneRowGroupsWithStatistics(
          mixedCaseFiles, twoRowGroups, unmatched, *rowType, false)
          .front(),
      (Indices{0, 1}));
  EXPECT_EQ(
      pruneRowGroupsWithStatistics(
          mixedCaseFiles, twoRowGroups, unmatched, *rowType, true)
          .front(),
      Indices{});
}

// The reader casts file timestamps to the session's
// parquet.reader.timestamp_type when the session sets it, and to the
// connector's parquet.reader.timestamp-type otherwise.
TEST_F(CudfSplitReaderTest, timestampTypeFollowsSession) {
  auto rowType = ROW({"c0"}, {TIMESTAMP()});
  auto dataFile = common::testutil::TempFilePath::create();
  writeToFile(
      dataFile->getPath(),
      makeRowVector(
          {"c0"},
          {makeFlatVector<Timestamp>({Timestamp(1, 0), Timestamp(2, 0)})}));
  // Both settings take the enumerator's integer value.
  const auto seconds =
      std::to_string(static_cast<int32_t>(cudf::type_id::TIMESTAMP_SECONDS));
  const auto microseconds = std::to_string(
      static_cast<int32_t>(cudf::type_id::TIMESTAMP_MICROSECONDS));

  // Reads the file with the connector config 'connectorConfig' under
  // 'session' and returns the cuDF type of its column.
  const auto readTimestampType =
      [&](const std::unordered_map<std::string, std::string>& connectorConfig,
          const std::unordered_map<std::string, std::string>& session) {
        auto sessionProperties = std::make_shared<config::ConfigBase>(
            std::unordered_map<std::string, std::string>(session));
        auto connectorQueryCtx =
            ::facebook::velox::connector::ConnectorQueryCtx::Builder()
                .operatorPool(pool_.get())
                .connectorPool(pool_.get())
                .sessionProperties(sessionProperties.get())
                .queryId("query.CudfSplitReaderTest")
                .taskId("task.CudfSplitReaderTest")
                .planNodeId("plan.CudfSplitReaderTest")
                .build();
        FileHandleFactory fileHandleFactory(
            std::make_unique<FileHandleCache>(1000),
            std::make_unique<FileHandleGenerator>());
        auto split = CudfHiveConnectorSplitBuilder(dataFile->getPath())
                         .connectorId(
                             ::facebook::velox::cudf_velox::exec::test::
                                 kCudfHiveConnectorId)
                         .build();
        CudfSplitReader reader(
            std::move(split),
            ::facebook::velox::cudf_velox::exec::test::
                CudfHiveConnectorTestBase::makeTableHandle(
                    "parquet_table", rowType),
            rowType,
            {"c0"},
            &fileHandleFactory,
            ioExecutor_.get(),
            connectorQueryCtx.get(),
            std::make_shared<CudfHiveConfig>(
                std::make_shared<config::ConfigBase>(
                    std::unordered_map<std::string, std::string>(
                        connectorConfig))),
            std::make_shared<io::IoStatistics>(),
            std::make_shared<IoStats>(),
            nullptr);
        dwio::common::RuntimeStats runtimeStats;
        reader.prepareSplit(runtimeStats);
        auto chunk = reader.next(std::numeric_limits<uint64_t>::max());
        reader.stream().sync();
        if (!chunk.has_value()) {
          ADD_FAILURE() << "The reader returned no chunk";
          return cudf::type_id::EMPTY;
        }
        return chunk->table->view().column(0).type().id();
      };

  EXPECT_EQ(readTimestampType({}, {}), cudf::type_id::TIMESTAMP_MILLISECONDS);
  EXPECT_EQ(
      readTimestampType({{CudfHiveConfig::kTimestampType, seconds}}, {}),
      cudf::type_id::TIMESTAMP_SECONDS);
  EXPECT_EQ(
      readTimestampType(
          {{CudfHiveConfig::kTimestampType, seconds}},
          {{CudfHiveConfig::kTimestampTypeSession, microseconds}}),
      cudf::type_id::TIMESTAMP_MICROSECONDS);
}

} // namespace
} // namespace facebook::velox::cudf_velox::connector::hive
