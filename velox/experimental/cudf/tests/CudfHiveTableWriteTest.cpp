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

// Writes Hive Parquet tables through a PlanBuilder tableWrite plan on the
// cuDF Hive connector (CudfHiveConnector::createDataSink routes supported
// writes to CudfHiveDataSink, the cuDF chunked Parquet writer) and reads the
// files back with Velox's CPU Parquet reader and with the cuDF reader.

#include "velox/experimental/cudf/connectors/hive/CudfHiveConfig.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveConnector.h"
#include "velox/experimental/cudf/tests/utils/CudfHiveConnectorTestBase.h"

#include "velox/common/testutil/TempDirectoryPath.h"
#include "velox/connectors/ConnectorRegistry.h"
#include "velox/connectors/hive/HiveConnector.h"
#include "velox/connectors/hive/HiveConnectorSplit.h"
#include "velox/core/TableWriteTraits.h"
#include "velox/dwio/parquet/RegisterParquetReader.h"
#include "velox/dwio/parquet/RegisterParquetWriter.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/PlanBuilder.h"

#include <folly/String.h>
#include <folly/json.h>

#include <algorithm>
#include <filesystem>
#include <optional>

using namespace facebook::velox;
using namespace facebook::velox::exec::test;
using namespace facebook::velox::cudf_velox::exec::test;
using facebook::velox::common::testutil::TempDirectoryPath;

namespace {

/// CPU Hive connector that reads the written files back with Velox's own
/// Parquet reader (and writes them when a write falls back to HiveDataSink).
constexpr const char* kCpuHiveConnectorId = "test-hive-cpu";

class CudfHiveTableWriteTest : public CudfHiveConnectorTestBase {
 protected:
  void SetUp() override {
    CudfHiveConnectorTestBase::SetUp();
    parquet::registerParquetReaderFactory();
    parquet::registerParquetWriterFactory();
    facebook::velox::connector::hive::HiveConnectorFactory factory;
    auto cpuConnector = factory.newConnector(
        kCpuHiveConnectorId,
        std::make_shared<config::ConfigBase>(
            std::unordered_map<std::string, std::string>{}),
        ioExecutor_.get());
    facebook::velox::connector::ConnectorRegistry::global().insert(
        cpuConnector->connectorId(), cpuConnector);
    rowType_ = ROW({"c0", "c1", "c2"}, {BIGINT(), DOUBLE(), VARCHAR()});
  }

  void TearDown() override {
    facebook::velox::connector::ConnectorRegistry::global().erase(
        kCpuHiveConnectorId);
    parquet::unregisterParquetWriterFactory();
    parquet::unregisterParquetReaderFactory();
    CudfHiveConnectorTestBase::TearDown();
  }

  /// 'numBatches' batches of 'rowsPerBatch' rows of rowType_ with nulls in
  /// the DOUBLE and VARCHAR columns.
  std::vector<RowVectorPtr> makeInput(
      int32_t numBatches,
      vector_size_t rowsPerBatch) {
    std::vector<RowVectorPtr> batches;
    batches.reserve(numBatches);
    for (int32_t batch = 0; batch < numBatches; ++batch) {
      std::vector<std::optional<std::string>> strings;
      strings.reserve(rowsPerBatch);
      for (vector_size_t row = 0; row < rowsPerBatch; ++row) {
        if (row % 11 == 0) {
          strings.push_back(std::nullopt);
        } else {
          strings.push_back(
              fmt::format("s{}", (batch * rowsPerBatch + row) % 13));
        }
      }
      batches.push_back(makeRowVector(
          rowType_->names(),
          {makeFlatVector<int64_t>(
               rowsPerBatch,
               [batch, rowsPerBatch](auto row) {
                 return static_cast<int64_t>(batch) * rowsPerBatch + row;
               }),
           makeFlatVector<double>(
               rowsPerBatch, [](auto row) { return row * 0.5; }, nullEvery(7)),
           makeNullableFlatVector<std::string>(strings)}));
    }
    return batches;
  }

  /// Adds a TableWriteNode on the cuDF Hive connector that writes the
  /// upstream output (or 'targetColumns') as Parquet into 'directory'.
  static PlanBuilder& cudfTableWrite(
      PlanBuilder& builder,
      const std::string& directory,
      const RowTypePtr& targetColumns = nullptr,
      std::optional<common::CompressionKind> compression = std::nullopt) {
    auto& writer = builder.startTableWriter()
                       .outputDirectoryPath(directory)
                       .fileFormat(dwio::common::FileFormat::PARQUET)
                       .connectorId(kCudfHiveConnectorId);
    if (targetColumns != nullptr) {
      writer.targetColumns(targetColumns);
    }
    if (compression.has_value()) {
      writer.compressionKind(compression.value());
    }
    return writer.endTableWriter();
  }

  struct WriteResult {
    RowVectorPtr output;
    std::shared_ptr<exec::Task> task;
  };

  /// Runs a single-driver write plan and returns the TableWriter output
  /// (Prestissimo layout: a row-count row followed by one fragment row per
  /// written file) together with the task.
  WriteResult runWrite(const core::PlanNodePtr& plan) {
    WriteResult result;
    result.output =
        AssertQueryBuilder(plan).maxDrivers(1).copyResults(pool(), result.task);
    return result;
  }

  static std::vector<std::string> operatorTypes(
      const std::shared_ptr<exec::Task>& task) {
    std::vector<std::string> types;
    for (const auto& pipeline : task->taskStats().pipelineStats) {
      for (const auto& op : pipeline.operatorStats) {
        types.push_back(op.operatorType);
      }
    }
    return types;
  }

  static bool contains(
      const std::vector<std::string>& types,
      const std::string& type) {
    return std::find(types.begin(), types.end(), type) != types.end();
  }

  static uint64_t tableWriterPhysicalWrittenBytes(
      const std::shared_ptr<exec::Task>& task) {
    uint64_t bytes{0};
    for (const auto& pipeline : task->taskStats().pipelineStats) {
      for (const auto& op : pipeline.operatorStats) {
        if (op.operatorType == "TableWrite") {
          bytes += op.physicalWrittenBytes;
        }
      }
    }
    return bytes;
  }

  static int64_t writtenRows(const RowVectorPtr& output) {
    auto* rows = output->childAt(core::TableWriteTraits::kRowCountChannel)
                     ->as<SimpleVector<int64_t>>();
    VELOX_CHECK_NOT_NULL(rows);
    VELOX_CHECK_GT(output->size(), 0);
    VELOX_CHECK(!rows->isNullAt(0));
    return rows->valueAt(0);
  }

  /// The PartitionUpdate JSON objects (one per written file) of 'output'.
  static std::vector<folly::dynamic> fragments(const RowVectorPtr& output) {
    auto* fragmentsVector =
        output->childAt(core::TableWriteTraits::kFragmentChannel)
            ->as<SimpleVector<StringView>>();
    VELOX_CHECK_NOT_NULL(fragmentsVector);
    std::vector<folly::dynamic> result;
    for (vector_size_t i = 0; i < output->size(); ++i) {
      if (!fragmentsVector->isNullAt(i)) {
        result.push_back(folly::parseJson(fragmentsVector->valueAt(i).str()));
      }
    }
    return result;
  }

  /// Full path of the single file 'output' reports, after checking the
  /// PartitionUpdate fields Presto needs.
  static std::string singleWrittenFile(
      const RowVectorPtr& output,
      const std::string& directory,
      int64_t expectedRows) {
    const auto updates = fragments(output);
    VELOX_CHECK_EQ(updates.size(), 1);
    const auto& update = updates[0];
    EXPECT_EQ(update["name"].asString(), "");
    EXPECT_EQ(update["updateMode"].asString(), "NEW");
    EXPECT_EQ(update["writePath"].asString(), directory);
    EXPECT_EQ(update["targetPath"].asString(), directory);
    EXPECT_EQ(update["rowCount"].asInt(), expectedRows);
    EXPECT_TRUE(update["containsNumberedFileNames"].asBool());
    VELOX_CHECK_EQ(update["fileWriteInfos"].size(), 1);
    const auto& fileInfo = update["fileWriteInfos"][0];
    const auto fileName = fileInfo["writeFileName"].asString();
    EXPECT_EQ(fileInfo["targetFileName"].asString(), fileName);
    // Named like the CPU HiveDataSink names its files:
    // <taskId>_<driverId>_<planNodeId>_<uuid>.parquet.
    EXPECT_TRUE(fileName.ends_with(".parquet")) << fileName;
    EXPECT_TRUE(fileName.starts_with("test_cursor")) << fileName;
    const auto filePath = fmt::format("{}/{}", directory, fileName);
    VELOX_CHECK(std::filesystem::exists(filePath), "{} is missing", filePath);
    const auto fileSize =
        static_cast<int64_t>(std::filesystem::file_size(filePath));
    EXPECT_GT(fileSize, 0);
    EXPECT_EQ(fileInfo["fileSize"].asInt(), fileSize);
    EXPECT_EQ(update["onDiskDataSizeInBytes"].asInt(), fileSize);
    return filePath;
  }

  /// Reads 'filePath' with Velox's CPU Parquet reader.
  RowVectorPtr readWithCpuReader(
      const std::string& filePath,
      const RowTypePtr& type) {
    auto plan = PlanBuilder()
                    .startTableScan()
                    .outputType(type)
                    .connectorId(kCpuHiveConnectorId)
                    .endTableScan()
                    .planNode();
    auto split =
        facebook::velox::connector::hive::HiveConnectorSplitBuilder(filePath)
            .connectorId(kCpuHiveConnectorId)
            .fileFormat(dwio::common::FileFormat::PARQUET)
            .build();
    return AssertQueryBuilder(plan).split(split).copyResults(pool());
  }

  /// Reads 'filePath' with the cuDF Parquet reader.
  RowVectorPtr readWithCudfReader(
      const std::string& filePath,
      const RowTypePtr& type) {
    auto plan = PlanBuilder()
                    .startTableScan()
                    .outputType(type)
                    .tableHandle(makeTableHandle())
                    .endTableScan()
                    .planNode();
    return AssertQueryBuilder(plan)
        .split(makeCudfHiveConnectorSplit(filePath))
        .copyResults(pool());
  }

  RowTypePtr rowType_;
};

// A GPU operator feeds the writer: the device batches reach CudfHiveDataSink
// without a CudfToVelox conversion, and the file reads back on both readers.
TEST_F(CudfHiveTableWriteTest, deviceInputRoundTrip) {
  const auto input = makeInput(3, 100);
  auto directory = TempDirectoryPath::create();
  auto builder = PlanBuilder().values(input).project({"c0", "c1", "c2"});
  auto plan = cudfTableWrite(builder, directory->getPath()).planNode();

  auto [output, task] = runWrite(plan);
  ASSERT_EQ(writtenRows(output), 300);

  const auto types = operatorTypes(task);
  EXPECT_TRUE(contains(types, "CudfFilterProject")) << folly::join(",", types);
  EXPECT_TRUE(contains(types, "TableWrite")) << folly::join(",", types);
  EXPECT_FALSE(contains(types, "CudfToVelox")) << folly::join(",", types);
  EXPECT_GT(tableWriterPhysicalWrittenBytes(task), 0u);

  const auto filePath = singleWrittenFile(output, directory->getPath(), 300);
  assertEqualResults(input, {readWithCpuReader(filePath, rowType_)});
  assertEqualResults(input, {readWithCudfReader(filePath, rowType_)});
}

// A CPU operator feeds the writer: no CudfFromVelox is inserted, the sink
// converts the host batches itself, flattening encoded columns first.
TEST_F(CudfHiveTableWriteTest, hostInputRoundTrip) {
  constexpr vector_size_t kSize = 64;
  const auto flat = makeInput(1, kSize)[0];
  auto indices = makeIndicesInReverse(kSize);
  auto input = makeRowVector(
      rowType_->names(),
      {makeConstant<int64_t>(7, kSize),
       wrapInDictionary(indices, kSize, flat->childAt(1)),
       wrapInDictionary(indices, kSize, flat->childAt(2))});
  // The same rows: both dictionaries use the same reversal, so row i of
  // 'input' is row kSize - 1 - i of 'flat' (results compare as multisets).
  auto expected = makeRowVector(
      rowType_->names(),
      {makeFlatVector<int64_t>(kSize, [](auto) { return 7; }),
       flat->childAt(1),
       flat->childAt(2)});
  auto directory = TempDirectoryPath::create();
  auto builder = PlanBuilder().values({input});
  auto plan = cudfTableWrite(builder, directory->getPath()).planNode();

  auto [output, task] = runWrite(plan);
  ASSERT_EQ(writtenRows(output), kSize);

  const auto types = operatorTypes(task);
  EXPECT_FALSE(contains(types, "CudfFromVelox")) << folly::join(",", types);
  EXPECT_FALSE(contains(types, "CudfToVelox")) << folly::join(",", types);

  const auto filePath = singleWrittenFile(output, directory->getPath(), kSize);
  assertEqualResults({expected}, {readWithCpuReader(filePath, rowType_)});
  assertEqualResults({expected}, {readWithCudfReader(filePath, rowType_)});
}

// The target columns are a reordered subset of the writer's input: the sink
// applies exec::TableWriter's input mapping to the device batch.
TEST_F(CudfHiveTableWriteTest, reorderedTargetColumns) {
  const auto input = makeInput(2, 50);
  const auto targetType = ROW({"c2", "c0"}, {VARCHAR(), BIGINT()});
  std::vector<RowVectorPtr> expected;
  for (const auto& batch : input) {
    expected.push_back(makeRowVector(
        targetType->names(), {batch->childAt(2), batch->childAt(0)}));
  }
  auto directory = TempDirectoryPath::create();
  auto builder = PlanBuilder().values(input).project({"c0", "c1", "c2"});
  auto plan =
      cudfTableWrite(builder, directory->getPath(), targetType).planNode();

  auto [output, task] = runWrite(plan);
  ASSERT_EQ(writtenRows(output), 100);
  const auto types = operatorTypes(task);
  EXPECT_FALSE(contains(types, "CudfToVelox")) << folly::join(",", types);

  const auto filePath = singleWrittenFile(output, directory->getPath(), 100);
  assertEqualResults(expected, {readWithCpuReader(filePath, targetType)});
  assertEqualResults(expected, {readWithCudfReader(filePath, targetType)});
}

// A writer that receives no rows writes no file and commits nothing.
TEST_F(CudfHiveTableWriteTest, emptyInput) {
  auto input = makeRowVector(
      rowType_->names(),
      {makeFlatVector<int64_t>(0, [](auto row) { return row; }),
       makeFlatVector<double>(0, [](auto row) { return row * 1.0; }),
       makeFlatVector<std::string>(std::vector<std::string>{})});
  auto directory = TempDirectoryPath::create();
  auto builder = PlanBuilder().values({input});
  auto plan = cudfTableWrite(builder, directory->getPath()).planNode();

  auto [output, task] = runWrite(plan);
  ASSERT_EQ(output->size(), 1);
  EXPECT_EQ(writtenRows(output), 0);
  EXPECT_TRUE(fragments(output).empty());
  EXPECT_TRUE(std::filesystem::is_empty(directory->getPath()));
  const auto types = operatorTypes(task);
  EXPECT_TRUE(contains(types, "TableWrite")) << folly::join(",", types);
  EXPECT_FALSE(contains(types, "CudfToVelox")) << folly::join(",", types);
}

// A codec the cuDF writer does not support keeps the write on the CPU
// HiveDataSink: the device batches are converted back to host vectors.
TEST_F(CudfHiveTableWriteTest, unsupportedCompressionFallsBackToCpuSink) {
  const auto input = makeInput(2, 50);
  auto directory = TempDirectoryPath::create();
  auto builder = PlanBuilder().values(input).project({"c0", "c1", "c2"});
  auto plan = cudfTableWrite(
                  builder,
                  directory->getPath(),
                  nullptr,
                  common::CompressionKind::CompressionKind_GZIP)
                  .planNode();

  auto [output, task] = runWrite(plan);
  ASSERT_EQ(writtenRows(output), 100);
  const auto types = operatorTypes(task);
  EXPECT_TRUE(contains(types, "CudfToVelox")) << folly::join(",", types);

  const auto filePath = singleWrittenFile(output, directory->getPath(), 100);
  assertEqualResults(input, {readWithCpuReader(filePath, rowType_)});
}

// cudf.hive.table-writer-enabled=false restores the CPU HiveDataSink.
TEST_F(CudfHiveTableWriteTest, tableWriterDisabledFallsBackToCpuSink) {
  resetCudfHiveConnector(std::make_shared<config::ConfigBase>(
      std::unordered_map<std::string, std::string>{
          {cudf_velox::connector::hive::CudfHiveConfig::kTableWriterEnabled,
           "false"}}));
  const auto input = makeInput(2, 50);
  auto directory = TempDirectoryPath::create();
  auto builder = PlanBuilder().values(input).project({"c0", "c1", "c2"});
  auto plan = cudfTableWrite(builder, directory->getPath()).planNode();

  auto [output, task] = runWrite(plan);
  ASSERT_EQ(writtenRows(output), 100);
  const auto types = operatorTypes(task);
  EXPECT_TRUE(contains(types, "CudfToVelox")) << folly::join(",", types);

  const auto filePath = singleWrittenFile(output, directory->getPath(), 100);
  assertEqualResults(input, {readWithCpuReader(filePath, rowType_)});
}

} // namespace
