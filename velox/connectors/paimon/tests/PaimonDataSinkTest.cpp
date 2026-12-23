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

#include "velox/connectors/paimon/PaimonDataSink.h"

#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>

#include <fmt/format.h>
#include <folly/String.h>
#include <folly/Synchronized.h>
#include <folly/init/Init.h>
#include <folly/json.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <re2/re2.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/file/File.h"
#include "velox/common/testutil/TempDirectoryPath.h"
#include "velox/connectors/ConnectorRegistry.h"
#include "velox/connectors/paimon/PaimonBinaryRow.h"
#include "velox/connectors/paimon/PaimonColumnHandle.h"
#include "velox/connectors/paimon/PaimonCommitMessage.h"
#include "velox/connectors/paimon/PaimonConnector.h"
#include "velox/connectors/paimon/PaimonConnectorSplit.h"
#include "velox/connectors/paimon/PaimonTableHandle.h"
#include "velox/dwio/common/BufferedInput.h"
#include "velox/dwio/common/tests/utils/DataFiles.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"

#ifdef VELOX_ENABLE_NIMBLE
#include "velox/dwio/nimble/selective/ReaderBase.h"
#include "velox/dwio/nimble/selective/SelectiveNimbleReader.h"
#include "velox/dwio/nimble/writer/WriterFactory.h"
#endif

#ifdef VELOX_ENABLE_PARQUET
#include "velox/dwio/parquet/RegisterParquetReader.h"
#include "velox/dwio/parquet/RegisterParquetWriter.h"
#include "velox/dwio/parquet/reader/ParquetReader.h"
#include "velox/dwio/parquet/reader/ParquetTypeWithId.h"
#endif

namespace facebook::velox::connector::paimon {
namespace {

const std::string kPaimonConnectorId{"test-paimon-sink"};

// Returns the bucket directory, the names of the first two data files with
// their UUID replaced by '<uuid>', and the value statistics that Paimon Java's
// append writers give the data files of case 'name', which
// examples/data_files.json holds.
const folly::dynamic& fixture(const std::string& name) {
  static const folly::dynamic fixtures = [] {
    std::ifstream file(
        test::getDataFilePath(
            "velox/connectors/paimon/tests", "examples/data_files.json"));
    std::stringstream contents;
    contents << file.rdbuf();
    return folly::parseJson(contents.str());
  }();
  return fixtures.at(name);
}

// Returns 'fileName' with its UUID replaced by '<uuid>'.
std::string maskUuid(std::string fileName) {
  static const re2::RE2 kUuid(
      "[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}");
  re2::RE2::GlobalReplace(&fileName, kUuid, "<uuid>");
  return fileName;
}

// Returns the UUID in 'fileName'.
std::string uuidOf(const std::string& fileName) {
  static const re2::RE2 kUuid(
      "([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})");
  std::string uuid;
  EXPECT_TRUE(re2::RE2::PartialMatch(fileName, kUuid, &uuid)) << fileName;
  return uuid;
}

// Returns the BinaryRow of no fields in its serialized form, which append-only
// data files have as their min and max keys.
std::string emptyRow() {
  return PaimonBinaryRow::serialize(0, PaimonBinaryWriter::row(0).complete());
}

// Returns the local date-time now as milliseconds since the epoch.
int64_t localTimeNowMs() {
  const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                         std::chrono::system_clock::now().time_since_epoch())
                         .count();
  const std::time_t nowS = nowMs / 1'000;
  std::tm local{};
  localtime_r(&nowS, &local);
  return nowMs + int64_t{local.tm_gmtoff} * 1'000;
}

// Returns field IDs for the columns of 'rowType': 1, 2 and so on for the
// fields of rows in pre-order, and -1 for the elements of arrays and the keys
// and values of maps.
std::vector<PaimonFieldId> makeFieldIds(const RowType& rowType) {
  int32_t nextId{1};
  std::function<PaimonFieldId(const Type&, int32_t)> makeFieldId =
      [&](const Type& type, int32_t id) {
        PaimonFieldId fieldId{id, {}};
        for (uint32_t i = 0; i < type.size(); ++i) {
          const auto childId = type.kind() == TypeKind::ROW ? nextId++ : -1;
          fieldId.children.emplace_back(makeFieldId(*type.childAt(i), childId));
        }
        return fieldId;
      };
  std::vector<PaimonFieldId> fieldIds;
  for (uint32_t i = 0; i < rowType.size(); ++i) {
    const auto id = nextId++;
    fieldIds.emplace_back(makeFieldId(*rowType.childAt(i), id));
  }
  return fieldIds;
}

// Returns the same existing files for every bucket, and records the buckets
// that writes ask about.
class RecordingWriteRestore : public PaimonWriteRestore {
 public:
  struct Request {
    std::string partition;
    int32_t bucket{0};

    bool operator==(const Request& other) const = default;
  };

  explicit RecordingWriteRestore(Bucket bucket) : bucket_(bucket) {}

  Bucket restore(std::string_view partition, int32_t bucket) const override {
    requests_.wlock()->push_back({std::string(partition), bucket});
    return bucket_;
  }

  std::vector<Request> requests() const {
    return *requests_.rlock();
  }

  std::string toString() const override {
    return "RecordingWriteRestore";
  }

  folly::dynamic serialize() const override {
    folly::dynamic obj = folly::dynamic::object;
    obj["name"] = "RecordingWriteRestore";
    return obj;
  }

 private:
  const Bucket bucket_;
  mutable folly::Synchronized<std::vector<Request>> requests_;
};

// Returns columns with nested fields and collections.
RowTypePtr nestedRowType() {
  return ROW({
      {"id", BIGINT()},
      {"tags", ARRAY(VARCHAR())},
      {"attrs", MAP(VARCHAR(), ROW("x", INTEGER()))},
  });
}

// Returns the field IDs of the columns of nestedRowType().
std::vector<PaimonFieldId> nestedFieldIds() {
  return {
      {1, {}},
      {2, {{-1, {}}}},
      {3, {{-1, {}}, {-1, {{5, {}}}}}},
  };
}

// Returns the field ID of each node of nestedRowType() but the root in
// pre-order. The children of collections take Paimon Java's SpecialFields IDs:
// an element or value is Integer.MAX_VALUE / 4 + 1024 * <field ID> + <depth>,
// and a key is Integer.MAX_VALUE / 4 - 1024 * <field ID> - <depth>.
std::vector<std::string> nestedPreorderFieldIds() {
  return {"1", "2", "536872960", "3", "536867838", "536873984", "5"};
}

class PaimonDataSinkTest : public exec::test::HiveConnectorTestBase {
 protected:
  // Arguments of makeHandle(). Empty ones take the defaults of the table of
  // the fixtures.
  struct HandleArgs {
    RowTypePtr rowType{};
    std::vector<PaimonFieldId> fieldIds{};
    std::unordered_map<std::string, int32_t> timestampPrecisions{};
    std::unordered_map<std::string, int32_t> charLengths{};
    std::vector<std::string> partitionKeys{};
    std::unordered_map<std::string, std::string> options{};
    bool overwrite{false};
    std::shared_ptr<const PaimonWriteRestore> restore{};
  };

  // A written table and its commit messages.
  struct Written {
    std::shared_ptr<const PaimonInsertTableHandle> handle;
    std::vector<PaimonCommitMessage> messages;
    // Path of each data file by its name.
    std::unordered_map<std::string, std::string> paths;
  };

  void SetUp() override {
    HiveConnectorTestBase::SetUp();
    Type::registerSerDe();
    PaimonConnector::registerSerDe();
    connector_ = PaimonConnectorFactory().newConnector(
        kPaimonConnectorId,
        std::make_shared<config::ConfigBase>(
            std::unordered_map<std::string, std::string>{}));
    ConnectorRegistry::global().insert(connector_->connectorId(), connector_);
#ifdef VELOX_ENABLE_NIMBLE
    velox::nimble::registerNimbleWriterFactory();
    facebook::nimble::registerSelectiveNimbleReaderFactory();
#endif
#ifdef VELOX_ENABLE_PARQUET
    parquet::registerParquetWriterFactory();
    parquet::registerParquetReaderFactory();
#endif
    root_ = memory::memoryManager()->addRootPool("PaimonDataSinkTest");
    operatorPool_ = root_->addLeafChild("operator");
    connectorPool_ = root_->addAggregateChild("connector");
    connectorQueryCtx_ = ConnectorQueryCtx::Builder()
                             .operatorPool(operatorPool_.get())
                             .connectorPool(connectorPool_.get())
                             .sessionProperties(sessionProperties_.get())
                             .queryId("query.PaimonDataSinkTest")
                             .taskId("task.PaimonDataSinkTest")
                             .planNodeId("planNodeId.PaimonDataSinkTest")
                             .build();
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
  }

  void TearDown() override {
    connectorQueryCtx_.reset();
    connectorPool_.reset();
    operatorPool_.reset();
    root_.reset();
#ifdef VELOX_ENABLE_NIMBLE
    velox::nimble::unregisterNimbleWriterFactory();
    facebook::nimble::unregisterSelectiveNimbleReaderFactory();
#endif
#ifdef VELOX_ENABLE_PARQUET
    parquet::unregisterParquetWriterFactory();
    parquet::unregisterParquetReaderFactory();
#endif
    ConnectorRegistry::global().erase(kPaimonConnectorId);
    HiveConnectorTestBase::TearDown();
  }

  // Returns the columns of the table of the fixtures, which have decimals and
  // timestamps of both of their BinaryRow forms.
  static RowTypePtr tableType() {
    return ROW({
        {"id", BIGINT()},
        {"dt", VARCHAR()},
        {"hr", INTEGER()},
        {"dec", DECIMAL(10, 2)},
        {"ldec", DECIMAL(38, 10)},
        {"ts", TIMESTAMP()},
        {"ts6", TIMESTAMP()},
        {"tags", ARRAY(VARCHAR())},
    });
  }

  // Returns the table directory of the current test.
  std::string tablePath() const {
    return tableDirectory_->getPath() + "/table";
  }

  std::shared_ptr<const PaimonInsertTableHandle> makeHandle(
      const HandleArgs& args) const {
    auto rowType = args.rowType;
    auto timestampPrecisions = args.timestampPrecisions;
    if (rowType == nullptr) {
      rowType = tableType();
      timestampPrecisions = {{"ts", 3}, {"ts6", 6}};
    }
    auto fieldIds = args.fieldIds;
    if (fieldIds.empty()) {
      fieldIds = makeFieldIds(*rowType);
    }
    return std::make_shared<PaimonInsertTableHandle>(
        tablePath(),
        /*schemaId=*/3,
        rowType,
        std::move(fieldIds),
        std::move(timestampPrecisions),
        args.charLengths,
        args.partitionKeys,
        /*primaryKeys=*/std::vector<std::string>{},
        args.options,
        args.overwrite,
        args.restore);
  }

  // Returns 'numRows' rows of the table of the fixtures with ids from
  // 'firstId', in partition 'dt', 'hr'. Timestamps have the precisions of
  // their columns.
  RowVectorPtr makeRows(
      int64_t firstId,
      vector_size_t numRows,
      const std::optional<std::string>& dt,
      int32_t hr) {
    return makeRowVector(
        tableType()->names(),
        {
            makeFlatVector<int64_t>(
                numRows, [&](auto row) { return firstId + row; }),
            makeNullableFlatVector<std::string>(
                std::vector<std::optional<std::string>>(numRows, dt)),
            makeConstant<int32_t>(hr, numRows),
            makeFlatVector<int64_t>(
                numRows,
                [&](auto row) { return (firstId + row) * 101; },
                nullptr,
                DECIMAL(10, 2)),
            makeFlatVector<int128_t>(
                numRows,
                [&](auto row) {
                  return HugeInt::build(firstId + row, 7) * (row % 2 ? -1 : 1);
                },
                nullptr,
                DECIMAL(38, 10)),
            makeFlatVector<Timestamp>(
                numRows,
                [&](auto row) {
                  return Timestamp(1'700'000'000 + firstId + row, 123'000'000);
                }),
            makeFlatVector<Timestamp>(
                numRows,
                [&](auto row) {
                  return Timestamp(1'700'000'000 - firstId - row, 456'789'000);
                }),
            makeArrayVector<StringView>(
                numRows,
                [](auto row) { return row % 3; },
                [](auto index) {
                  return StringView(index % 2 ? "short" : "a longer string");
                }),
        });
  }

  // Writes 'batches' with a sink of the connector and returns the commit
  // messages with the paths of the data files.
  Written write(
      const std::shared_ptr<const PaimonInsertTableHandle>& handle,
      const std::vector<RowVectorPtr>& batches) {
    auto sink = connector_->createDataSink(
        handle->rowType(),
        handle,
        connectorQueryCtx_.get(),
        CommitStrategy::kNoCommit);
    for (const auto& batch : batches) {
      sink->appendData(batch);
    }
    EXPECT_TRUE(sink->finish());
    return decode(handle, sink->close());
  }

  // Decodes the commit messages 'fragments', and finds the data files in the
  // table directory, which must have no other files.
  Written decode(
      const std::shared_ptr<const PaimonInsertTableHandle>& handle,
      const std::vector<std::string>& fragments) const {
    Written written{handle, {}, {}};
    for (const auto& fragment : fragments) {
      EXPECT_EQ(folly::hexlify(fragment.substr(0, 4)), "0000000b");
      written.messages.emplace_back(
          PaimonCommitMessage::deserialize(
              std::string_view(fragment).substr(4)));
    }
    size_t numFiles{0};
    for (const auto& message : written.messages) {
      numFiles += message.dataIncrement.newFiles.size();
    }
    if (std::filesystem::exists(tablePath())) {
      for (const auto& entry :
           std::filesystem::recursive_directory_iterator(tablePath())) {
        if (entry.is_regular_file()) {
          written.paths.emplace(
              entry.path().filename().string(), entry.path().string());
        }
      }
    }
    EXPECT_EQ(written.paths.size(), numFiles);
    return written;
  }

  // Reads the data files of 'written' back through the Paimon connector and
  // compares them with 'expected'.
  void assertReadBack(
      const Written& written,
      const std::vector<RowVectorPtr>& expected) {
    const auto& handle = *written.handle;
    const auto& rowType = handle.rowType();
    connector::ColumnHandleMap assignments;
    for (column_index_t i = 0; i < rowType->size(); ++i) {
      const auto& name = rowType->nameOf(i);
      assignments[name] = std::make_shared<PaimonColumnHandle>(
          name,
          handle.fieldIds()[i].id,
          connector::FileColumnHandle::ColumnType::kRegular,
          rowType->childAt(i));
    }
    const auto tableHandle = std::make_shared<PaimonTableHandle>(
        kPaimonConnectorId,
        "paimon_table",
        handle.schemaId(),
        rowType,
        handle.fieldIds(),
        PaimonTableType::kAppendOnly,
        /*partitionNames=*/std::vector<std::string>{},
        /*options=*/std::unordered_map<std::string, std::string>{},
        /*subfieldFilters=*/common::SubfieldFilters{},
        /*remainingFilter=*/nullptr,
        /*filterColumns=*/std::vector<connector::FileColumnHandlePtr>{},
        /*sampleRate=*/1.0,
        /*dbName=*/"",
        /*primaryKeys=*/std::vector<std::string>{});
    const auto plan = exec::test::PlanBuilder()
                          .startTableScan()
                          .connectorId(kPaimonConnectorId)
                          .outputType(rowType)
                          .tableHandle(tableHandle)
                          .assignments(assignments)
                          .endTableScan()
                          .planNode();
    std::vector<std::shared_ptr<connector::ConnectorSplit>> splits;
    for (const auto& message : written.messages) {
      for (const auto& file : message.dataIncrement.newFiles) {
        splits.emplace_back(PaimonConnectorSplitBuilder(
                                kPaimonConnectorId,
                                /*snapshotId=*/1,
                                PaimonTableType::kAppendOnly)
                                .addFile(
                                    written.paths.at(file.fileName),
                                    handle.writeOptions().fileFormat,
                                    file.fileSize)
                                .build());
      }
    }
    // Reads timestamps in nanoseconds rather than the default milliseconds.
    exec::test::AssertQueryBuilder(plan)
        .connectorSessionProperty(
            kPaimonConnectorId, PaimonConfig::kReadTimestampUnitSession, "9")
        .splits(splits)
        .assertResults(expected);
  }

  // Checks the fields of the data file metadata of 'file' that Paimon Java's
  // append writers set the same for every file.
  void assertAppendFile(
      const Written& written,
      const PaimonCommitMessage::DataFile& file,
      int64_t creationTimeMs) const {
    SCOPED_TRACE(file.fileName);
    EXPECT_EQ(
        file.fileSize,
        std::filesystem::file_size(written.paths.at(file.fileName)));
    EXPECT_EQ(file.minKey, emptyRow());
    EXPECT_EQ(file.maxKey, emptyRow());
    EXPECT_EQ(file.keyStats, PaimonCommitMessage::Stats::empty());
    EXPECT_EQ(file.schemaId, 3);
    EXPECT_EQ(file.level, 0);
    EXPECT_THAT(file.extraFiles, testing::IsEmpty());
    // The creation time is the local date-time when the sink closed.
    EXPECT_GE(file.creationTimeMs, creationTimeMs);
    EXPECT_LE(file.creationTimeMs, localTimeNowMs());
    EXPECT_EQ(file.deleteRowCount, 0);
    EXPECT_EQ(file.embeddedIndex, std::nullopt);
    EXPECT_EQ(file.fileSource, PaimonDataFile::Source::kAppend);
    EXPECT_EQ(file.externalPath, std::nullopt);
    EXPECT_EQ(file.firstRowId, std::nullopt);
    EXPECT_EQ(file.writeCols, std::nullopt);
  }

  // Returns rows of nestedRowType().
  RowVectorPtr makeNestedRows() {
    return makeRowVector(
        nestedRowType()->names(),
        {
            makeFlatVector<int64_t>({1, 2}),
            makeArrayVector<StringView>({{"a", "b"}, {}}),
            makeMapVector(
                {0, 1},
                makeFlatVector<StringView>({"k", "l"}),
                makeRowVector({"x"}, {makeFlatVector<int32_t>({7, 8})})),
        });
  }

  // Returns the minimum and maximum sequence numbers of each data file of
  // 'message', in order.
  static std::vector<std::pair<int64_t, int64_t>> sequenceNumbers(
      const PaimonCommitMessage& message) {
    std::vector<std::pair<int64_t, int64_t>> sequenceNumbers;
    sequenceNumbers.reserve(message.dataIncrement.newFiles.size());
    for (const auto& file : message.dataIncrement.newFiles) {
      sequenceNumbers.emplace_back(
          file.minSequenceNumber, file.maxSequenceNumber);
    }
    return sequenceNumbers;
  }

#ifdef VELOX_ENABLE_PARQUET
  // Returns a reader of the Parquet file 'path' that names nodes by their
  // field IDs.
  std::unique_ptr<parquet::ParquetReader> parquetReader(
      const std::string& path) {
    dwio::common::ReaderOptions options(pool(), /*scanSpec=*/nullptr);
    options.setColumnMappingMode(
        dwio::common::ColumnMappingMode::kParquetFieldId);
    return std::make_unique<parquet::ParquetReader>(
        std::make_unique<dwio::common::BufferedInput>(
            std::make_shared<LocalReadFile>(path),
            FileIoContext{.pool = pool()}),
        options);
  }
#endif

  std::shared_ptr<config::ConfigBase> sessionProperties_ =
      std::make_shared<config::ConfigBase>(
          std::unordered_map<std::string, std::string>{},
          /*mutable=*/true);
  std::shared_ptr<Connector> connector_;
  std::shared_ptr<memory::MemoryPool> root_;
  std::shared_ptr<memory::MemoryPool> operatorPool_;
  std::shared_ptr<memory::MemoryPool> connectorPool_;
  std::unique_ptr<ConnectorQueryCtx> connectorQueryCtx_;
  std::shared_ptr<common::testutil::TempDirectoryPath> tableDirectory_;
};

// Returns 'rowType' without the column 'name'.
RowTypePtr dropColumn(const RowTypePtr& rowType, std::string_view name) {
  auto names = rowType->names();
  auto types = rowType->children();
  const auto index = rowType->getChildIdx(name);
  names.erase(names.begin() + index);
  types.erase(types.begin() + index);
  return ROW(std::move(names), std::move(types));
}

TEST_F(PaimonDataSinkTest, dataFiles) {
  struct TestParam {
    std::string name;
    std::unordered_map<std::string, std::string> options;
    std::vector<std::string> partitionKeys;
    std::optional<std::string> dt;
    int32_t hr{0};
    // Bucket of the rows: the bucket function of fixed buckets takes the id
    // modulo the number of buckets.
    int32_t bucket{0};
    // Number of files to write, one per batch.
    int32_t numFiles{0};
    // Whether the table has the DECIMAL(38, 10) column 'ldec', which Nimble
    // files do not support.
    bool longDecimal{true};

    std::string debugString() const {
      return fmt::format("name {}", name);
    }
  };
  // Nimble writers write no bytes before they close, so they never roll files
  // over at 'target-file-size'.
  const std::vector<TestParam> testSettings = {
      {"unpartitioned", {}, {}, "2024-01-01", 1, 0, 2, true},
      {"names",
       {{"file.compression", "GZIP"},
        {"file.suffix.include.compression", "true"},
        {"data-file.prefix", "part-"},
        {"bucket", "2"},
        {"bucket-key", "id"},
        {"bucket-function.type", "mod"}},
       {},
       "2024-01-01",
       1,
       1,
       2,
       true},
#ifdef VELOX_ENABLE_NIMBLE
      {"nimble",
       {{"file.format", "Nimble"}, {"file.suffix.include.compression", "true"}},
       {},
       "2024-01-01",
       1,
       0,
       1,
       false},
#endif
      {"partitioned",
       {{"data-file.path-directory", "data"},
        {"metadata.stats-dense-store", "false"},
        {"bucket", "4"},
        {"bucket-key", "id"},
        {"bucket-function.type", "mod"}},
       {"dt", "hr"},
       "2024-01-01",
       10,
       3,
       2,
       true},
      {"null_partition", {}, {"dt", "hr"}, std::nullopt, 7, 0, 2, true},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    auto options = testData.options;
    options["target-file-size"] = "1 b";
    const auto restore =
        std::make_shared<RecordingWriteRestore>(PaimonWriteRestore::Bucket{});
    const auto rowType =
        testData.longDecimal ? tableType() : dropColumn(tableType(), "ldec");
    const auto handle = makeHandle({
        .rowType = rowType,
        .timestampPrecisions = {{"ts", 3}, {"ts6", 6}},
        .partitionKeys = testData.partitionKeys,
        .options = options,
        .restore = restore,
    });
    const auto numBuckets = handle->writeOptions().numBuckets;
    // Each batch has one row of the bucket of the case.
    std::vector<RowVectorPtr> batches;
    for (int32_t i = 0; i < testData.numFiles; ++i) {
      const auto rows = makeRows(
          testData.bucket + i * std::max(numBuckets, 1),
          1,
          testData.dt,
          testData.hr);
      std::vector<VectorPtr> columns;
      for (const auto& name : rowType->names()) {
        columns.emplace_back(rows->childAt(name));
      }
      batches.emplace_back(makeRowVector(rowType->names(), columns));
    }
    const auto creationTimeMs = localTimeNowMs();
    const auto written = write(handle, batches);

    const auto& expected = fixture(testData.name);
    ASSERT_EQ(written.messages.size(), 1);
    const auto& message = written.messages[0];
    const auto& files = message.dataIncrement.newFiles;
    ASSERT_EQ(files.size(), testData.numFiles);
    for (int32_t i = 0; i < testData.numFiles; ++i) {
      const auto& file = files[i];
      EXPECT_EQ(
          maskUuid(file.fileName), expected.at("fileNames")[i].asString());
      EXPECT_EQ(
          written.paths.at(file.fileName),
          fmt::format(
              "{}/{}/{}",
              tablePath(),
              expected.at("bucketPath").asString(),
              file.fileName));
      EXPECT_EQ(file.rowCount, 1);
      EXPECT_EQ(
          folly::hexlify(file.valueStats.minValues),
          expected.at("minValues").asString());
      EXPECT_EQ(
          folly::hexlify(file.valueStats.maxValues),
          expected.at("maxValues").asString());
      std::vector<std::optional<int64_t>> nullCounts;
      for (const auto& nullCount : expected.at("nullCounts")) {
        EXPECT_TRUE(nullCount.isNull());
        nullCounts.emplace_back(std::nullopt);
      }
      EXPECT_EQ(file.valueStats.nullCounts, nullCounts);
      if (expected.at("valueStatsCols").isNull()) {
        EXPECT_EQ(file.valueStatsCols, std::nullopt);
      } else {
        EXPECT_EQ(file.valueStatsCols, std::vector<std::string>{});
      }
      assertAppendFile(written, file, creationTimeMs);
    }
    // All files of a writer have one UUID.
    EXPECT_EQ(uuidOf(files[0].fileName), uuidOf(files.back().fileName));
    EXPECT_EQ(message.bucket, testData.bucket);
    EXPECT_EQ(message.totalBuckets, numBuckets);
    EXPECT_THAT(
        sequenceNumbers(message),
        testing::ElementsAreArray(
            testData.numFiles == 1
                ? std::vector<std::pair<int64_t, int64_t>>{{0, 0}}
                : std::vector<std::pair<int64_t, int64_t>>{{0, 0}, {1, 1}}));
    assertReadBack(written, batches);
  }
}

TEST_F(PaimonDataSinkTest, partitions) {
  // Rows of two partitions and of four buckets go to a writer per bucket of a
  // partition, and the messages hold the partitions as BinaryRows.
  const auto handle = makeHandle({
      .partitionKeys = {"dt", "hr"},
      .options = {{"bucket", "4"}, {"bucket-key", "id"}},
      .overwrite = true,
  });
  const std::vector<RowVectorPtr> batches = {
      makeRows(0, 100, "2024-01-01", 10),
      makeRows(100, 100, std::nullopt, 11),
      makeRows(200, 100, "2024-01-01", 10),
  };
  const auto written = write(handle, batches);
  ASSERT_EQ(written.messages.size(), 8);
  std::set<std::pair<std::string, int32_t>> buckets;
  for (const auto& message : written.messages) {
    buckets.emplace(folly::hexlify(message.partition), message.bucket);
    EXPECT_EQ(message.totalBuckets, 4);
    ASSERT_EQ(message.dataIncrement.newFiles.size(), 1);
    const auto& file = message.dataIncrement.newFiles[0];
    EXPECT_THAT(
        written.paths.at(file.fileName),
        testing::EndsWith(
            fmt::format("/bucket-{}/{}", message.bucket, file.fileName)));
  }
  auto writer = PaimonBinaryWriter::row(2);
  writer.writeBinary(0, "2024-01-01");
  writer.writeInt(1, 10);
  const auto firstPartition =
      folly::hexlify(PaimonBinaryRow::serialize(2, writer.complete()));
  writer.reset();
  writer.setNullAt(0);
  writer.writeInt(1, 11);
  const auto secondPartition =
      folly::hexlify(PaimonBinaryRow::serialize(2, writer.complete()));
  std::set<std::pair<std::string, int32_t>> expectedBuckets;
  for (int32_t bucket = 0; bucket < 4; ++bucket) {
    expectedBuckets.emplace(firstPartition, bucket);
    expectedBuckets.emplace(secondPartition, bucket);
  }
  EXPECT_EQ(buckets, expectedBuckets);
  assertReadBack(written, batches);
}

TEST_F(PaimonDataSinkTest, charColumns) {
  // Paimon Java stores CHAR(n) values padded with spaces to n characters. The
  // sink pads a CHAR partition column 'c', a CHAR bucket key 'k' and a CHAR
  // column 'v' before it computes partitions and buckets and writes files.
  const auto rowType = ROW({
      {"id", BIGINT()},
      {"c", VARCHAR()},
      {"k", VARCHAR()},
      {"v", VARCHAR()},
  });
  const auto handle = makeHandle({
      .rowType = rowType,
      .charLengths = {{"c", 4}, {"k", 3}, {"v", 5}},
      .partitionKeys = {"c"},
      .options = {{"bucket", "4"}, {"bucket-key", "k"}},
      .overwrite = true,
  });
  const auto rows = makeRowVector(
      rowType->names(),
      {
          makeFlatVector<int64_t>({1, 2}),
          makeFlatVector<std::string>({"ab", "abcd"}),
          makeFlatVector<std::string>({"x", "xyz"}),
          makeNullableFlatVector<std::string>({"hi", std::nullopt}),
      });
  const auto padded = makeRowVector(
      rowType->names(),
      {
          makeFlatVector<int64_t>({1, 2}),
          makeFlatVector<std::string>({"ab  ", "abcd"}),
          makeFlatVector<std::string>({"x  ", "xyz"}),
          makeNullableFlatVector<std::string>({"hi   ", std::nullopt}),
      });
  const auto written = write(handle, {rows});
  assertReadBack(written, {padded});

  // The partitions and the buckets are those of the padded values.
  PaimonBucketFunction bucketFunction(
      PaimonBucketFunctionType::kDefault, 4, {{2, VARCHAR()}}, {});
  std::vector<uint32_t> paddedBuckets;
  bucketFunction.partition(*padded, paddedBuckets);
  std::set<std::pair<std::string, int32_t>> expected;
  const std::vector<std::string> partitions = {"ab  ", "abcd"};
  for (vector_size_t row = 0; row < 2; ++row) {
    auto writer = PaimonBinaryWriter::row(1);
    writer.writeBinary(0, partitions[row]);
    expected.emplace(
        folly::hexlify(PaimonBinaryRow::serialize(1, writer.complete())),
        static_cast<int32_t>(paddedBuckets[row]));
  }
  std::set<std::pair<std::string, int32_t>> actual;
  for (const auto& message : written.messages) {
    actual.emplace(folly::hexlify(message.partition), message.bucket);
  }
  EXPECT_EQ(actual, expected);
}

TEST_F(PaimonDataSinkTest, sequenceNumbers) {
  struct TestParam {
    std::string name;
    std::unordered_map<std::string, std::string> options;
    bool overwrite{false};
    bool restored{false};
    std::vector<std::pair<int64_t, int64_t>> sequenceNumbers;

    std::string debugString() const {
      return fmt::format("name {}", name);
    }
  };
  // Files of a restored bucket number their rows after the largest existing
  // sequence number, 41. Writes to unaware buckets and overwrites restore
  // nothing, and each file of a data-evolution table numbers its rows from 0.
  const std::vector<TestParam> testSettings = {
      {"fixed",
       {{"bucket", "1"}, {"bucket-key", "id"}},
       false,
       true,
       {{42, 44}, {45, 47}}},
      {"overwrite",
       {{"bucket", "1"}, {"bucket-key", "id"}},
       true,
       false,
       {{0, 2}, {3, 5}}},
      {"writeOnly",
       {{"bucket", "1"},
        {"bucket-key", "id"},
        {"bucket-append-ordered", "false"},
        {"write-only", "true"}},
       false,
       false,
       {{0, 2}, {3, 5}}},
      {"unaware", {}, false, false, {{0, 2}, {3, 5}}},
      {"dataEvolution",
       {{"bucket", "1"},
        {"bucket-key", "id"},
        {"data-evolution.enabled", "true"}},
       false,
       true,
       {{0, 2}, {0, 2}}},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    auto options = testData.options;
    options["target-file-size"] = "1 b";
    const auto restore = std::make_shared<RecordingWriteRestore>(
        PaimonWriteRestore::Bucket{.totalBuckets = 1, .maxSequenceNumber = 41});
    const auto handle = makeHandle({
        .partitionKeys = {"dt"},
        .options = options,
        .overwrite = testData.overwrite,
        .restore = restore,
    });
    const std::vector<RowVectorPtr> batches = {
        makeRows(0, 3, "a", 0),
        makeRows(3, 3, "a", 0),
    };
    const auto written = write(handle, batches);
    ASSERT_EQ(written.messages.size(), 1);
    EXPECT_THAT(
        sequenceNumbers(written.messages[0]),
        testing::ElementsAreArray(testData.sequenceNumbers));
    auto partition = PaimonBinaryWriter::row(1);
    partition.writeBinary(0, "a");
    if (testData.restored) {
      EXPECT_THAT(
          restore->requests(),
          testing::ElementsAre(
              RecordingWriteRestore::Request{
                  std::string(partition.complete()), 0}));
    } else {
      EXPECT_THAT(restore->requests(), testing::IsEmpty());
    }
  }
}

TEST_F(PaimonDataSinkTest, bucketMismatch) {
  // The existing files of a bucket were written with 2 buckets, and the table
  // has 4. Paimon Java names the partition with the default
  // 'partition.default-name' and without escaping.
  const auto restore = std::make_shared<RecordingWriteRestore>(
      PaimonWriteRestore::Bucket{.totalBuckets = 2, .maxSequenceNumber = 7});
  {
    const auto handle = makeHandle({
        .options = {{"bucket", "4"}, {"bucket-key", "id"}},
        .restore = restore,
    });
    VELOX_ASSERT_THROW(
        write(handle, {makeRows(0, 1, "a", 0)}),
        "Try to write table with a new bucket num 4, but the previous bucket "
        "num is 2. Please switch to batch mode, and perform INSERT OVERWRITE "
        "to rescale current data layout first.");
  }
  {
    const auto handle = makeHandle({
        .partitionKeys = {"dt", "hr"},
        .options =
            {{"bucket", "4"},
             {"bucket-key", "id"},
             {"partition.default-name", "custom"}},
        .restore = restore,
    });
    VELOX_ASSERT_THROW(
        write(handle, {makeRows(0, 1, "a/b=c", 7)}),
        "Try to write partition {dt=a/b=c, hr=7} with a new bucket num 4, but "
        "the previous bucket num is 2.");
    VELOX_ASSERT_THROW(
        write(handle, {makeRows(0, 1, std::nullopt, 7)}),
        "Try to write partition {dt=__DEFAULT_PARTITION__, hr=7} with a new "
        "bucket num 4");
  }
}

TEST_F(PaimonDataSinkTest, rotation) {
  // Files roll over at 'target-file-size' inside fixed buckets too, and not
  // before it.
  for (const auto* targetFileSize : {"1 b", "256 mb"}) {
    SCOPED_TRACE(targetFileSize);
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    const auto handle = makeHandle({
        .options =
            {{"bucket", "1"},
             {"bucket-key", "id"},
             {"target-file-size", targetFileSize}},
        .overwrite = true,
    });
    const std::vector<RowVectorPtr> batches = {
        makeRows(0, 10, "a", 0),
        makeRows(10, 10, "a", 0),
        makeRows(20, 10, "a", 0),
    };
    const auto written = write(handle, batches);
    ASSERT_EQ(written.messages.size(), 1);
    std::vector<std::string> names;
    for (const auto& file : written.messages[0].dataIncrement.newFiles) {
      names.emplace_back(maskUuid(file.fileName));
    }
    if (std::string_view(targetFileSize) == "1 b") {
      EXPECT_THAT(
          names,
          testing::ElementsAre(
              "data-<uuid>-0.parquet",
              "data-<uuid>-1.parquet",
              "data-<uuid>-2.parquet"));
    } else {
      EXPECT_THAT(names, testing::ElementsAre("data-<uuid>-0.parquet"));
    }
    assertReadBack(written, batches);
  }
}

#ifdef VELOX_ENABLE_NIMBLE
// Appends the 'paimon.id' attribute of each node of 'type' in pre-order, or ""
// for a node without one.
void appendNimbleFieldIds(
    const facebook::nimble::Type& type,
    std::vector<std::string>& fieldIds) {
  std::string fieldId;
  for (const auto& [key, value] : type.attributes()) {
    if (key == PaimonSpecialFields::kFieldIdAttribute) {
      fieldId = value;
    }
  }
  fieldIds.emplace_back(std::move(fieldId));
  switch (type.kind()) {
    case facebook::nimble::Kind::Row:
      for (size_t i = 0; i < type.asRow().childrenCount(); ++i) {
        appendNimbleFieldIds(*type.asRow().childAt(i), fieldIds);
      }
      break;
    case facebook::nimble::Kind::Array:
      appendNimbleFieldIds(*type.asArray().elements(), fieldIds);
      break;
    case facebook::nimble::Kind::Map:
      appendNimbleFieldIds(*type.asMap().keys(), fieldIds);
      appendNimbleFieldIds(*type.asMap().values(), fieldIds);
      break;
    default:
      break;
  }
}

TEST_F(PaimonDataSinkTest, nimbleFieldIds) {
  const auto handle = makeHandle({
      .rowType = nestedRowType(),
      .fieldIds = nestedFieldIds(),
      .options = {{"file.format", "nimble"}},
  });
  const auto batches = std::vector<RowVectorPtr>{makeNestedRows()};
  const auto written = write(handle, batches);
  ASSERT_EQ(written.paths.size(), 1);
  const auto readFile =
      std::make_shared<LocalReadFile>(written.paths.begin()->second);
  const auto reader = facebook::nimble::ReaderBase::create(
      std::make_unique<dwio::common::BufferedInput>(
          readFile, FileIoContext{.pool = pool()}),
      dwio::common::ReaderOptions(pool(), /*scanSpec=*/nullptr));
  std::vector<std::string> fieldIds;
  appendNimbleFieldIds(*reader->nimbleSchema(), fieldIds);
  auto expected = nestedPreorderFieldIds();
  expected.insert(expected.begin(), "");
  EXPECT_EQ(fieldIds, expected);
  assertReadBack(written, batches);
}
#endif

#ifdef VELOX_ENABLE_PARQUET
// Appends the name of each node of 'node' in pre-order, which a reader that
// names nodes by their field IDs gives them.
void appendParquetNames(
    const dwio::common::TypeWithId& node,
    std::vector<std::string>& names) {
  names.emplace_back(
      static_cast<const parquet::ParquetTypeWithId&>(node).name_);
  for (uint32_t i = 0; i < node.size(); ++i) {
    appendParquetNames(*node.childAt(i), names);
  }
}

TEST_F(PaimonDataSinkTest, parquetFieldIds) {
  const auto handle = makeHandle({
      .rowType = nestedRowType(),
      .fieldIds = nestedFieldIds(),
  });
  const auto batches = std::vector<RowVectorPtr>{makeNestedRows()};
  const auto written = write(handle, batches);
  ASSERT_EQ(written.paths.size(), 1);
  const auto reader = parquetReader(written.paths.begin()->second);
  std::vector<std::string> names;
  for (uint32_t i = 0; i < reader->typeWithId()->size(); ++i) {
    appendParquetNames(*reader->typeWithId()->childAt(i), names);
  }
  EXPECT_EQ(names, nestedPreorderFieldIds());
  assertReadBack(written, batches);
}

TEST_F(PaimonDataSinkTest, parquetTimestamps) {
  // Paimon Java reads INT64 timestamps in milliseconds for precisions of 3 or
  // less and in microseconds for 4 to 6. Files whose timestamps need more,
  // or units of both, or whose precisions are unknown, store INT96.
  struct TestParam {
    std::vector<int32_t> precisions;
    bool nested{false};
    std::string expected;

    std::string debugString() const {
      return fmt::format(
          "precisions {}, nested {}", folly::join(",", precisions), nested);
    }
  };
  const std::vector<TestParam> testSettings = {
      {{0, 3}, false, "INT64 MILLIS"},
      {{4, 6}, false, "INT64 MICROS"},
      {{7}, false, "INT96"},
      {{9}, false, "INT96"},
      {{3, 6}, false, "INT96"},
      {{3}, true, "INT96"},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    std::vector<std::string> names;
    std::vector<TypePtr> types;
    std::vector<VectorPtr> columns;
    std::unordered_map<std::string, int32_t> precisions;
    for (size_t i = 0; i < testData.precisions.size(); ++i) {
      const auto precision = testData.precisions[i];
      names.emplace_back(fmt::format("ts{}", i));
      types.emplace_back(TIMESTAMP());
      precisions.emplace(names.back(), precision);
      // Nanoseconds that the precision of the column keeps.
      uint64_t unit{1};
      for (int32_t digits = precision; digits < 9; ++digits) {
        unit *= 10;
      }
      columns.emplace_back(
          makeFlatVector<Timestamp>(
              {Timestamp(1'700'000'000, 123'456'789 / unit * unit),
               Timestamp(-1, 999'999'999 / unit * unit)}));
    }
    if (testData.nested) {
      names.emplace_back("nested");
      types.emplace_back(ARRAY(TIMESTAMP()));
      columns.emplace_back(
          makeArrayVector<Timestamp>({{Timestamp(1, 2)}, {Timestamp(3, 4)}}));
    }
    const auto rowType = ROW(names, types);
    const auto handle = makeHandle({
        .rowType = rowType,
        .timestampPrecisions = precisions,
    });
    const auto batches =
        std::vector<RowVectorPtr>{makeRowVector(names, columns)};
    const auto written = write(handle, batches);
    ASSERT_EQ(written.paths.size(), 1);
    const auto reader = parquetReader(written.paths.begin()->second);
    for (uint32_t i = 0; i < testData.precisions.size(); ++i) {
      const auto& node = static_cast<const parquet::ParquetTypeWithId&>(
          *reader->typeWithId()->childAt(i));
      std::string kind;
      if (node.parquetType_ == parquet::thrift::Type::INT96) {
        kind = "INT96";
      } else {
        ASSERT_EQ(node.parquetType_, parquet::thrift::Type::INT64);
        const auto unit =
            node.logicalType_->TIMESTAMP().value().unit()->getType();
        kind = unit == parquet::thrift::TimeUnit::Type::MILLIS
            ? "INT64 MILLIS"
            : (unit == parquet::thrift::TimeUnit::Type::MICROS ? "INT64 MICROS"
                                                               : "INT64 NANOS");
      }
      EXPECT_EQ(kind, testData.expected);
    }
    assertReadBack(written, batches);
  }
}

TEST_F(PaimonDataSinkTest, parquetCompression) {
  struct TestParam {
    std::unordered_map<std::string, std::string> options;
    common::CompressionKind expected;

    std::string debugString() const {
      return fmt::format(
          "expected {}", common::compressionKindToString(expected));
    }
  };
  const std::vector<TestParam> testSettings = {
      {{}, common::CompressionKind_ZSTD},
      {{{"file.compression", "snappy"}}, common::CompressionKind_SNAPPY},
      {{{"file.compression", "gzip"}, {"parquet.compression", "uncompressed"}},
       common::CompressionKind_NONE},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    const auto handle = makeHandle({.options = testData.options});
    const auto batches =
        std::vector<RowVectorPtr>{makeRows(0, 10, "2024-01-01", 1)};
    const auto written = write(handle, batches);
    ASSERT_EQ(written.paths.size(), 1);
    const auto reader = parquetReader(written.paths.begin()->second);
    EXPECT_EQ(
        reader->fileMetaData().rowGroup(0).columnChunk(0).compression(),
        testData.expected);
    assertReadBack(written, batches);
  }
}
#endif

TEST_F(PaimonDataSinkTest, invalidSink) {
  const auto handle = makeHandle({});
  VELOX_ASSERT_THROW(
      connector_->createDataSink(
          ROW("id", BIGINT()),
          handle,
          connectorQueryCtx_.get(),
          CommitStrategy::kNoCommit),
      "Paimon write input must have the columns of the table");
  VELOX_ASSERT_THROW(
      connector_->createDataSink(
          handle->rowType(),
          handle,
          connectorQueryCtx_.get(),
          CommitStrategy::kTaskCommit),
      "Paimon writes do not support the commit strategy: TASK_COMMIT");
#ifdef VELOX_ENABLE_NIMBLE
  {
    const auto nimbleHandle = makeHandle({
        .rowType = ROW({{"id", BIGINT()}, {"prices", ARRAY(DECIMAL(38, 10))}}),
        .options = {{"file.format", "nimble"}},
    });
    VELOX_ASSERT_THROW(
        connector_->createDataSink(
            nimbleHandle->rowType(),
            nimbleHandle,
            connectorQueryCtx_.get(),
            CommitStrategy::kNoCommit),
        "Paimon writes of Nimble files do not support decimals of a precision "
        "over 18: prices");
  }
#endif
}

TEST_F(PaimonDataSinkTest, tableWriter) {
  // A table write plan writes the rows and returns the commit messages as
  // fragments.
  const auto handle = makeHandle({
      .partitionKeys = {"dt"},
      .options = {{"bucket", "2"}, {"bucket-key", "id"}},
      .overwrite = true,
  });
  const std::vector<RowVectorPtr> batches = {
      makeRows(0, 50, "x", 0),
      makeRows(50, 50, "y", 0),
  };
  const auto plan = exec::test::PlanBuilder()
                        .values(batches)
                        .startTableWriter()
                        .connectorId(kPaimonConnectorId)
                        .insertHandle(handle)
                        .endTableWriter()
                        .planNode();
  const auto result = exec::test::AssertQueryBuilder(plan).copyResults(pool());
  const auto* fragments =
      result->childAt(1)->asChecked<SimpleVector<StringView>>();
  std::vector<std::string> messages;
  for (vector_size_t row = 0; row < result->size(); ++row) {
    if (!fragments->isNullAt(row)) {
      messages.emplace_back(fragments->valueAt(row).str());
    }
  }
  const auto written = decode(handle, messages);
  EXPECT_EQ(written.messages.size(), 4);
  assertReadBack(written, batches);
}

} // namespace
} // namespace facebook::velox::connector::paimon

// Initializes folly, which gtest_main does not. The queries of these tests use
// folly singletons, such as the Timekeeper that a failed query waits on.
int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  folly::Init init{&argc, &argv, false};
  return RUN_ALL_TESTS();
}
