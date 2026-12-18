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
#include "velox/experimental/cudf/connectors/hive/CudfSplitReader.h"
#include "velox/experimental/cudf/connectors/hive/ParquetFooterCache.h"
#include "velox/experimental/cudf/tests/utils/CudfHiveConnectorTestBase.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/caching/FileHandle.h"
#include "velox/common/config/Config.h"

#include <cudf/ast/expressions.hpp>
#include <cudf/types.hpp>

#include <limits>
#include <memory>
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

class CudfSplitReaderTest : public ::facebook::velox::cudf_velox::exec::test::
                                CudfHiveConnectorTestBase {};

TEST_F(CudfSplitReaderTest, setsPushdownFilterAfterReadingMetadata) {
  auto rowType = ROW({"c0"}, {BIGINT()});
  auto dataFile = common::testutil::TempFilePath::create();
  writeToFile(
      dataFile->getPath(),
      makeNamedRowVector("c0", makeFlatVector<int64_t>({1, 2, 3})));

  auto properties = std::make_shared<config::ConfigBase>(
      std::unordered_map<std::string, std::string>{});
  auto connectorQueryCtx = makeConnectorQueryCtx(properties.get());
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

  const auto& fileMetadatas = reader.fileMetaDatas();
  ASSERT_FALSE(fileMetadatas.empty());
  EXPECT_GT(fileMetadatas.front().schema.size(), 1);
  EXPECT_EQ(&reader.fileMetaDatas(), &fileMetadatas);

  reader.setPushdownFilter(&splitFilter);
  dwio::common::RuntimeStats runtimeStats;
  reader.prepareSplit(runtimeStats);
  EXPECT_EQ(reader.logicalFilter(), &logicalFilter);
  EXPECT_EQ(reader.splitFilter(), &splitFilter);
  EXPECT_TRUE(reader.hasSplitFilter());
  EXPECT_EQ(runtimeStats.processedSplits, 1);
}

TEST_F(CudfSplitReaderTest, reusesParsedFooterAcrossProjections) {
  auto file = common::testutil::TempFilePath::create();
  auto input = makeRowVector(
      {"a", "b"},
      {makeFlatVector<int64_t>({1, 2, 3}), makeFlatVector<double>({4, 5, 6})});
  writeToFile(file->getPath(), input);

  auto properties = std::make_shared<config::ConfigBase>(
      std::unordered_map<std::string, std::string>{});
  auto ctx = makeConnectorQueryCtx(properties.get());
  FileHandleFactory handles(
      std::make_unique<FileHandleCache>(1000),
      std::make_unique<FileHandleGenerator>());
  // Make room for exactly one version of this file.
  ParquetFooterCache::Key key{
      {file->getPath()}, file->fileSize(), file->fileModifiedTime()};
  auto source = cudf::io::datasource::create(file->getPath());
  bool parsed;
  ParquetFooterCache sample(1 << 20);
  const auto bytes =
      sample.generate(key, source.get(), &parsed)->estimatedBytes;
  auto cache = std::make_shared<ParquetFooterCache>(bytes);
  const auto table = makeTableHandle("parquet_table", asRowType(input->type()));
  const auto makeReader = [&](const RowTypePtr& output) {
    auto split = CudfHiveConnectorSplitBuilder(file->getPath())
                     .connectorId(table->connectorId())
                     .fileProperties(
                         FileProperties{
                             .fileSize = file->fileSize(),
                             .modificationTime = file->fileModifiedTime()})
                     .build();
    auto reader = std::make_unique<CudfSplitReader>(
        std::move(split),
        table,
        output,
        output->names(),
        &handles,
        ioExecutor_.get(),
        ctx.get(),
        std::make_shared<CudfHiveConfig>(properties),
        std::make_shared<io::IoStatistics>(),
        std::make_shared<IoStats>(),
        nullptr);
    reader->setFooterCache(cache);
    return reader;
  };

  // Warm the cache without constructing a hybrid scan reader.
  auto count = makeReader(ROW({}, {}));
  dwio::common::RuntimeStats stats;
  count->prepareSplit(stats);
  auto entry = cache->generate(key, source.get(), &parsed);
  ASSERT_FALSE(parsed);
  const auto& footer = entry->metadata;
  ASSERT_EQ(footer.size(), 1);
  EXPECT_EQ(footer.front().num_rows, 3);
  ASSERT_EQ(footer.front().row_groups.size(), 1);
  EXPECT_EQ(footer.front().row_groups.front().columns.size(), 2);

  // Each projection starts from the same parsed object. Setting up the
  // first reader must leave the cached schema usable by the second.
  const auto checkProjection = [&](const RowTypePtr& output,
                                   cudf::type_id expectedType) {
    auto reader = makeReader(output);
    EXPECT_EQ(&reader->fileMetaDatas(), &footer);
    reader->prepareSplit(stats);
    auto chunk = reader->next(3);
    ASSERT_TRUE(chunk.has_value());
    EXPECT_EQ(chunk->numRows, 3);
    ASSERT_EQ(chunk->table->num_columns(), 1);
    EXPECT_EQ(chunk->table->get_column(0).type().id(), expectedType);
  };
  checkProjection(ROW({"b"}, {DOUBLE()}), cudf::type_id::FLOAT64);
  checkProjection(ROW({"a"}, {BIGINT()}), cudf::type_id::INT64);

  // The prepared count is still waiting to be consumed. It must not pin
  // the first version or need its footer after eviction.
  entry = {};
  ++key.modificationTime;
  EXPECT_TRUE(cache->generate(key, source.get(), &parsed).cached());
  EXPECT_TRUE(parsed);
  const auto chunk = count->next(3);
  ASSERT_TRUE(chunk.has_value());
  EXPECT_EQ(chunk->numRows, 3);
  EXPECT_FALSE(count->next(3).has_value());
}

TEST_F(CudfSplitReaderTest, timestampConfigRejectsDays) {
  const auto days =
      std::to_string(static_cast<int32_t>(cudf::type_id::TIMESTAMP_DAYS));
  const auto micros = std::to_string(
      static_cast<int32_t>(cudf::type_id::TIMESTAMP_MICROSECONDS));
  const config::ConfigBase emptySession(
      std::unordered_map<std::string, std::string>{});
  const config::ConfigBase daysSession(
      std::unordered_map<std::string, std::string>{
          {CudfHiveConfig::kTimestampTypeSession, days}});
  const config::ConfigBase microsSession(
      std::unordered_map<std::string, std::string>{
          {CudfHiveConfig::kTimestampTypeSession, micros}});
  const CudfHiveConfig daysConfig(
      std::make_shared<config::ConfigBase>(
          std::unordered_map<std::string, std::string>{
              {CudfHiveConfig::kTimestampType, days}}));
  const CudfHiveConfig microsConfig(
      std::make_shared<config::ConfigBase>(
          std::unordered_map<std::string, std::string>{
              {CudfHiveConfig::kTimestampType, micros}}));
  VELOX_ASSERT_USER_THROW(
      daysConfig.timestampType(), "Invalid Parquet TIMESTAMP reader unit");
  VELOX_ASSERT_USER_THROW(
      daysConfig.timestampTypeSession(&emptySession),
      "Invalid Parquet TIMESTAMP reader unit");
  VELOX_ASSERT_USER_THROW(
      microsConfig.timestampTypeSession(&daysSession),
      "Invalid Parquet TIMESTAMP reader unit");
  // A valid session override still takes precedence over the connector.
  EXPECT_EQ(
      daysConfig.timestampTypeSession(&microsSession).id(),
      cudf::type_id::TIMESTAMP_MICROSECONDS);
}

// The reader casts file timestamps to the session's
// parquet.reader.timestamp_type when the session sets it, and to the
// connector's parquet.reader.timestamp-type otherwise.
TEST_F(CudfSplitReaderTest, timestampTypeFollowsSession) {
  auto rowType = ROW({"c0"}, {TIMESTAMP()});
  auto dataFile = common::testutil::TempFilePath::create();
  writeToFile(
      dataFile->getPath(),
      makeNamedRowVector(
          "c0", makeFlatVector<Timestamp>({Timestamp(1, 0), Timestamp(2, 0)})));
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
        auto connectorQueryCtx = makeConnectorQueryCtx(sessionProperties.get());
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
