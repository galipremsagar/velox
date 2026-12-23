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
#include "velox/connectors/paimon/PaimonInsertTableHandle.h"

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "velox/common/base/Exceptions.h"
#include "velox/common/base/tests/GTestUtils.h"

namespace facebook::velox::connector::paimon {
namespace {

// Tells writes that every bucket has files written with 'totalBuckets'
// buckets, up to sequence number 'maxSequenceNumber'.
class TestWriteRestore : public PaimonWriteRestore {
 public:
  TestWriteRestore(int32_t totalBuckets, int64_t maxSequenceNumber)
      : totalBuckets_(totalBuckets), maxSequenceNumber_(maxSequenceNumber) {}

  Bucket restore(std::string_view /*partition*/, int32_t /*bucket*/)
      const override {
    return {totalBuckets_, maxSequenceNumber_};
  }

  std::string toString() const override {
    return fmt::format(
        "TestWriteRestore[{}, {}]", totalBuckets_, maxSequenceNumber_);
  }

  folly::dynamic serialize() const override {
    return folly::dynamic::object("name", "TestWriteRestore")(
        "totalBuckets", totalBuckets_)("maxSequenceNumber", maxSequenceNumber_);
  }

  static std::shared_ptr<const TestWriteRestore> create(
      const folly::dynamic& obj,
      void* /*context*/) {
    return std::make_shared<TestWriteRestore>(
        obj.at("totalBuckets").asInt(), obj.at("maxSequenceNumber").asInt());
  }

  static void registerSerDe() {
    DeserializationWithContextRegistryForSharedPtr().Register(
        "TestWriteRestore", create);
  }

 private:
  const int32_t totalBuckets_;
  const int64_t maxSequenceNumber_;
};

// Arguments of a PaimonInsertTableHandle of a table partitioned by 'dt'.
struct HandleArgs {
  std::string tablePath{"file:/warehouse/db.db/t"};
  int64_t schemaId{3};
  RowTypePtr rowType{ROW({
      {"id", BIGINT()},
      {"dt", VARCHAR()},
      {"ts", TIMESTAMP()},
      {"tags", ARRAY(VARCHAR())},
  })};
  std::vector<PaimonFieldId> fieldIds{{0, {}}, {1, {}}, {2, {}}, {3, {{}}}};
  std::unordered_map<std::string, int32_t> timestampPrecisions{{"ts", 6}};
  std::unordered_map<std::string, int32_t> charLengths{};
  std::vector<std::string> partitionKeys{"dt"};
  std::vector<std::string> primaryKeys{};
  std::unordered_map<std::string, std::string> options{};
  bool overwrite{false};
  std::shared_ptr<const PaimonWriteRestore> restore{
      std::make_shared<TestWriteRestore>(4, 9)};
};

std::shared_ptr<const PaimonInsertTableHandle> makeHandle(HandleArgs args) {
  return std::make_shared<PaimonInsertTableHandle>(
      std::move(args.tablePath),
      args.schemaId,
      std::move(args.rowType),
      std::move(args.fieldIds),
      std::move(args.timestampPrecisions),
      std::move(args.charLengths),
      std::move(args.partitionKeys),
      std::move(args.primaryKeys),
      std::move(args.options),
      args.overwrite,
      std::move(args.restore));
}

class PaimonInsertTableHandleTest : public testing::Test {
 protected:
  static void SetUpTestCase() {
    Type::registerSerDe();
    PaimonInsertTableHandle::registerSerDe();
    TestWriteRestore::registerSerDe();
  }
};

TEST_F(PaimonInsertTableHandleTest, defaults) {
  const HandleArgs args;
  const auto handle = makeHandle(args);
  EXPECT_EQ(handle->tablePath(), "file:/warehouse/db.db/t");
  EXPECT_EQ(handle->schemaId(), 3);
  EXPECT_EQ(*handle->rowType(), *args.rowType);
  EXPECT_EQ(handle->fieldIds(), args.fieldIds);
  EXPECT_EQ(handle->timestampPrecision("ts"), 6);
  EXPECT_EQ(handle->charLength("dt"), 0);
  EXPECT_THAT(handle->partitionKeys(), testing::ElementsAre("dt"));
  EXPECT_THAT(handle->primaryKeys(), testing::IsEmpty());
  EXPECT_THAT(handle->options(), testing::IsEmpty());
  EXPECT_FALSE(handle->overwrite());
  EXPECT_EQ(handle->restore(), args.restore);
  EXPECT_TRUE(handle->supportsMultiThreading());

  const auto& options = handle->writeOptions();
  EXPECT_EQ(options.numBuckets, -1);
  EXPECT_THAT(options.bucketKeys, testing::IsEmpty());
  EXPECT_EQ(options.bucketFunctionType, PaimonBucketFunctionType::kDefault);
  EXPECT_EQ(options.fileFormat, dwio::common::FileFormat::PARQUET);
  EXPECT_EQ(options.compressionKind, common::CompressionKind_ZSTD);
  EXPECT_EQ(options.dataFilePrefix, "data-");
  EXPECT_EQ(options.dataFileExtension, ".parquet");
  EXPECT_EQ(options.dataFilePathDirectory, std::nullopt);
  EXPECT_EQ(options.targetFileSize, 256 << 20);
  EXPECT_EQ(options.partitionDefaultName, "__DEFAULT_PARTITION__");
  EXPECT_TRUE(options.partitionLegacyName);
  EXPECT_TRUE(options.statsDenseStore);
  EXPECT_FALSE(options.dataEvolution);
  EXPECT_FALSE(options.restoreBuckets);

  // Writes to unaware buckets need no PaimonWriteRestore.
  EXPECT_EQ(makeHandle({.restore = nullptr})->restore(), nullptr);
}

TEST_F(PaimonInsertTableHandleTest, options) {
  const auto handle = makeHandle({
      .options =
          {
              {"file.format", "Nimble"},
              {"data-file.prefix", "part-"},
              {"data-file.path-directory", "data"},
              {"target-file-size", "64 mb"},
              {"partition.default-name", "null"},
              {"partition.legacy-name", "false"},
              {"metadata.stats-dense-store", "FALSE"},
              {"data-evolution.enabled", "true"},
              // Paimon Java uses external paths only with a strategy.
              {"data-file.external-paths", "s3://bucket/path"},
              {"data-file.external-paths.strategy", "None"},
          },
  });
  const auto& options = handle->writeOptions();
  EXPECT_EQ(options.fileFormat, dwio::common::FileFormat::NIMBLE);
  EXPECT_EQ(options.dataFilePrefix, "part-");
  EXPECT_EQ(options.dataFileExtension, ".nimble");
  EXPECT_EQ(options.dataFilePathDirectory, "data");
  EXPECT_EQ(options.targetFileSize, 64 << 20);
  EXPECT_EQ(options.partitionDefaultName, "null");
  EXPECT_FALSE(options.partitionLegacyName);
  EXPECT_FALSE(options.statsDenseStore);
  EXPECT_TRUE(options.dataEvolution);
}

TEST_F(PaimonInsertTableHandleTest, compression) {
  struct TestParam {
    std::unordered_map<std::string, std::string> options;
    common::CompressionKind compressionKind;
    std::string dataFileExtension;

    std::string debugString() const {
      return fmt::format(
          "options {}, compressionKind {}, dataFileExtension {}",
          fmt::join(options, ", "),
          common::compressionKindToString(compressionKind),
          dataFileExtension);
    }
  };
  const std::vector<TestParam> testSettings = {
      {{}, common::CompressionKind_ZSTD, ".parquet"},
      {{{"file.suffix.include.compression", "true"}},
       common::CompressionKind_ZSTD,
       ".zst.parquet"},
      {{{"file.compression", "GZIP"},
        {"file.suffix.include.compression", "true"}},
       common::CompressionKind_GZIP,
       ".gz.parquet"},
      {{{"file.compression", "snappy"}},
       common::CompressionKind_SNAPPY,
       ".parquet"},
      // Hadoop does not know 'uncompressed' and 'lz4_raw', so names hold them
      // as they are.
      {{{"file.compression", "uncompressed"},
        {"file.suffix.include.compression", "true"}},
       common::CompressionKind_NONE,
       ".uncompressed.parquet"},
      {{{"file.compression", "LZ4_RAW"},
        {"file.suffix.include.compression", "true"}},
       common::CompressionKind_LZ4,
       ".LZ4_RAW.parquet"},
      {{{"file.compression", "LZ4"},
        {"file.suffix.include.compression", "true"}},
       common::CompressionKind_LZ4_HADOOP,
       ".lz4.parquet"},
      // 'parquet.compression' compresses Parquet files, but does not name
      // them.
      {{{"parquet.compression", "snappy"},
        {"file.suffix.include.compression", "true"}},
       common::CompressionKind_SNAPPY,
       ".zst.parquet"},
      // Nimble files pick their own compression, and names leave out none.
      {{{"file.format", "nimble"},
        {"file.compression", "none"},
        {"file.suffix.include.compression", "true"}},
       common::CompressionKind_ZSTD,
       ".nimble"},
      {{{"file.format", "nimble"},
        {"file.compression", "BZIP2"},
        {"file.suffix.include.compression", "true"}},
       common::CompressionKind_ZSTD,
       ".bz2.nimble"},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const auto handle = makeHandle({.options = testData.options});
    EXPECT_EQ(handle->writeOptions().compressionKind, testData.compressionKind);
    EXPECT_EQ(
        handle->writeOptions().dataFileExtension, testData.dataFileExtension);
  }
}

TEST_F(PaimonInsertTableHandleTest, fixedBuckets) {
  {
    const auto handle = makeHandle({
        .options =
            {
                {"bucket", "4"},
                {"bucket-key", "id"},
                {"bucket-function.type", "MOD"},
            },
    });
    const auto& options = handle->writeOptions();
    EXPECT_EQ(options.numBuckets, 4);
    EXPECT_THAT(options.bucketKeys, testing::ElementsAre("id"));
    EXPECT_EQ(options.bucketFunctionType, PaimonBucketFunctionType::kMod);
    EXPECT_TRUE(options.restoreBuckets);
  }

  struct TestParam {
    std::unordered_map<std::string, std::string> options;
    bool overwrite;
    bool restoreBuckets;

    std::string debugString() const {
      return fmt::format(
          "options {}, overwrite {}, restoreBuckets {}",
          fmt::join(options, ", "),
          overwrite,
          restoreBuckets);
    }
  };
  // Writes of ordered buckets restore them unless they overwrite. Writes of
  // unordered buckets restore them unless the table is write-only.
  const std::vector<TestParam> testSettings = {
      {{}, false, true},
      {{}, true, false},
      {{{"write-only", "true"}}, false, true},
      {{{"bucket-append-ordered", "false"}}, true, true},
      {{{"bucket-append-ordered", "false"}, {"write-only", "true"}},
       false,
       false},
      {{{"bucket-append-ordered", "false"}, {"write.compaction-skip", "true"}},
       false,
       false},
      {{{"bucket-append-ordered", "false"},
        {"write-only", "false"},
        {"write.compaction-skip", "true"}},
       false,
       true},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    auto options = testData.options;
    options.emplace("bucket", "4");
    options.emplace("bucket-key", "id");
    EXPECT_EQ(
        makeHandle({.options = options, .overwrite = testData.overwrite})
            ->writeOptions()
            .restoreBuckets,
        testData.restoreBuckets);
    if (testData.restoreBuckets) {
      VELOX_ASSERT_THROW(
          makeHandle(
              {.options = options,
               .overwrite = testData.overwrite,
               .restore = nullptr}),
          "Paimon write to fixed buckets must have a PaimonWriteRestore");
    }
  }
}

TEST_F(PaimonInsertTableHandleTest, invalidOptions) {
  struct TestParam {
    std::unordered_map<std::string, std::string> options;
    std::string error;

    std::string debugString() const {
      return fmt::format("options {}", fmt::join(options, ", "));
    }
  };
  const std::vector<TestParam> testSettings = {
      {{{"bucket", "0"}},
       "(0 vs. 0) Paimon table option 'bucket' must be -1 or greater than 0"},
      {{{"bucket", "-2"}},
       "(-2 vs. 0) Paimon table option 'bucket' must be -1 or greater than 0"},
      {{{"bucket", "two"}}, "Paimon table option must be an integer: bucket"},
      {{{"bucket-key", "id"}},
       "Paimon table option 'bucket-key' must not be set with 'bucket' = -1"},
      {{{"bucket", "2"}},
       "Paimon append-only table with a fixed number of buckets must set the "
       "'bucket-key' option"},
      {{{"bucket", "2"}, {"bucket-key", "id"}, {"bucket-function.type", "x"}},
       "Unknown Paimon bucket function type: x"},
      {{{"bucket", "2"},
        {"bucket-key", "id"},
        {"bucket-append-ordered", "false"},
        {"write.compaction-skip", "1"}},
       "Paimon table option must be true or false: write.compaction-skip"},
      {{{"file.format", "orc"}},
       "Paimon writes support only Parquet and Nimble files: orc"},
      {{{"file.compression", "none"}},
       "Paimon table option must be a Parquet compression codec: "
       "file.compression"},
      {{{"parquet.compression", "brotli"}},
       "Paimon table option must be a Parquet compression codec: "
       "parquet.compression"},
      {{{"rowkind.field", "kind"}},
       "Paimon writes do not support the 'rowkind.field' table option yet"},
      {{{"data-file.external-paths", "s3://bucket/path"},
        {"data-file.external-paths.strategy", "Round-Robin"}},
       "Paimon writes do not support external data file paths yet"},
      {{{"data-file.path-directory", ""}},
       "Paimon table option 'data-file.path-directory' must not be empty"},
      {{{"target-file-size", "1.5 gb"}},
       "Paimon table option must be a memory size: target-file-size"},
      {{{"partition.legacy-name", "yes"}},
       "Paimon table option must be true or false: partition.legacy-name"},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    VELOX_ASSERT_THROW(
        makeHandle({.options = testData.options}), testData.error);
  }
}

TEST_F(PaimonInsertTableHandleTest, invalidSchema) {
  VELOX_ASSERT_THROW(
      makeHandle({.tablePath = ""}), "Paimon write must have a table path");
  VELOX_ASSERT_THROW(
      makeHandle({.schemaId = -1}),
      "(-1 vs. 0) Paimon schema ID must not be negative");
  VELOX_ASSERT_THROW(
      makeHandle({.rowType = nullptr}), "Paimon write must have a row type");
  VELOX_ASSERT_THROW(
      makeHandle({.fieldIds = {{0, {}}, {1, {}}, {2, {}}}}),
      "(3 vs. 4) Paimon field IDs must have one tree per field of a row");
  VELOX_ASSERT_THROW(
      makeHandle({.fieldIds = {{0, {}}, {1, {}}, {2, {}}, {0, {{}}}}}),
      "Duplicate Paimon field ID: 0");
  VELOX_ASSERT_THROW(
      makeHandle({.timestampPrecisions = {}}),
      "Paimon TIMESTAMP column must have a precision: ts");
  VELOX_ASSERT_THROW(
      makeHandle({.timestampPrecisions = {{"ts", 10}}}),
      "(10 vs. 9) Precision of a Paimon TIMESTAMP column must be from 0 to 9: "
      "ts");
  VELOX_ASSERT_THROW(
      makeHandle({.timestampPrecisions = {{"ts", -1}}}),
      "(-1 vs. 0) Precision of a Paimon TIMESTAMP column must be from 0 to 9: "
      "ts");
  VELOX_ASSERT_THROW(
      makeHandle({.timestampPrecisions = {{"ts", 3}, {"id", 3}}}),
      "(2 vs. 1) Paimon timestamp precisions must be of TIMESTAMP columns");
  VELOX_ASSERT_THROW(
      makeHandle({.charLengths = {{"x", 4}}}),
      "Paimon CHAR column must be a column: x");
  VELOX_ASSERT_THROW(
      makeHandle({.charLengths = {{"id", 4}}}),
      "Paimon CHAR column must be a VARCHAR column: id");
  VELOX_ASSERT_THROW(
      makeHandle({.charLengths = {{"dt", 0}}}),
      "(0 vs. 0) Length of a Paimon CHAR column must be positive: dt");
  VELOX_ASSERT_THROW(
      makeHandle({.partitionKeys = {"x"}}),
      "Unknown Paimon partition column: x");
  VELOX_ASSERT_THROW(
      makeHandle({.partitionKeys = {"dt", "dt"}}),
      "Duplicate Paimon partition column: dt");
  VELOX_ASSERT_THROW(
      makeHandle({.primaryKeys = {"id"}}),
      "Paimon writes to primary-key tables are not supported yet");
}

TEST_F(PaimonInsertTableHandleTest, serde) {
  {
    const auto handle = makeHandle({
        .charLengths = {{"dt", 10}},
        .options = {{"bucket", "4"}, {"bucket-key", "id"}},
    });
    EXPECT_EQ(
        handle->toString(),
        "PaimonInsertTableHandle[tablePath file:/warehouse/db.db/t, schemaId "
        "3, rowType ROW<id:BIGINT,dt:VARCHAR,ts:TIMESTAMP,tags:ARRAY<VARCHAR>>, "
        "partitionKeys [dt], fileFormat parquet, numBuckets 4, overwrite "
        "false, restore TestWriteRestore[4, 9]]");
    const auto copy = ISerializable::deserialize<PaimonInsertTableHandle>(
        handle->serialize());
    EXPECT_EQ(copy->serialize(), handle->serialize());
    EXPECT_EQ(copy->toString(), handle->toString());
    EXPECT_EQ(copy->fieldIds(), handle->fieldIds());
    EXPECT_EQ(copy->timestampPrecision("ts"), 6);
    EXPECT_EQ(copy->charLength("dt"), 10);
    EXPECT_EQ(copy->options(), handle->options());
    EXPECT_EQ(copy->restore()->toString(), "TestWriteRestore[4, 9]");
  }
  {
    const auto handle = makeHandle({
        .options = {{"file.format", "nimble"}},
        .overwrite = true,
        .restore = nullptr,
    });
    const auto copy = ISerializable::deserialize<PaimonInsertTableHandle>(
        handle->serialize());
    EXPECT_EQ(copy->serialize(), handle->serialize());
    EXPECT_TRUE(copy->overwrite());
    EXPECT_EQ(copy->restore(), nullptr);
    EXPECT_EQ(
        copy->writeOptions().fileFormat, dwio::common::FileFormat::NIMBLE);
  }
}

} // namespace
} // namespace facebook::velox::connector::paimon
