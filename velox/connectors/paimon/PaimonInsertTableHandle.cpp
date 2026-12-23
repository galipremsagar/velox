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

#include <algorithm>
#include <unordered_set>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <folly/String.h>

#include "velox/common/base/Exceptions.h"
#include "velox/connectors/paimon/PaimonTableOptions.h"

namespace facebook::velox::connector::paimon {
namespace {

using Options = std::unordered_map<std::string, std::string>;

// Returns the value of the option 'key', or nullptr if it is not set.
const std::string* findOption(const Options& options, const std::string& key) {
  const auto it = options.find(key);
  return it == options.end() ? nullptr : &it->second;
}

bool booleanOption(
    const Options& options,
    const std::string& key,
    bool defaultValue) {
  const auto* value = findOption(options, key);
  return value == nullptr ? defaultValue
                          : PaimonTableOptions::parseBoolean(key, *value);
}

std::string stringOption(
    const Options& options,
    const std::string& key,
    std::string_view defaultValue) {
  const auto* value = findOption(options, key);
  return value == nullptr ? std::string(defaultValue) : *value;
}

// Returns 'value' in lower case, as Paimon Java takes the names of formats and
// codecs in any capitalization.
std::string lowerAscii(std::string_view value) {
  std::string lower{value};
  folly::toLowerAscii(lower);
  return lower;
}

// Returns the format of data files that the 'file.format' option 'format'
// names, which Paimon Java takes in any capitalization.
dwio::common::FileFormat dataFileFormat(const std::string& format) {
  if (format == "parquet") {
    return dwio::common::FileFormat::PARQUET;
  }
  if (format == "nimble") {
    return dwio::common::FileFormat::NIMBLE;
  }
  VELOX_NYI("Paimon writes support only Parquet and Nimble files: {}", format);
}

// Returns the compression of Parquet files for 'codec', the value of the
// option 'key'. Paimon Java's Parquet writer takes parquet-mr's codec names in
// any capitalization. parquet-mr's LZ4 frames blocks as Hadoop does, and its
// LZ4_RAW does not.
common::CompressionKind parquetCompressionKind(
    const std::string& key,
    const std::string& codec) {
  const auto lower = lowerAscii(codec);
  if (lower == "uncompressed") {
    return common::CompressionKind_NONE;
  }
  if (lower == "snappy") {
    return common::CompressionKind_SNAPPY;
  }
  if (lower == "gzip") {
    return common::CompressionKind_GZIP;
  }
  if (lower == "zstd") {
    return common::CompressionKind_ZSTD;
  }
  if (lower == "lz4") {
    return common::CompressionKind_LZ4_HADOOP;
  }
  if (lower == "lz4_raw") {
    return common::CompressionKind_LZ4;
  }
  VELOX_USER_FAIL(
      "Paimon table option must be a Parquet compression codec: {}: {}",
      key,
      codec);
}

// Returns the extension of the data files of 'compression', the
// 'file.compression' option, as Paimon Java's
// DataFilePathFactory.compressFileExtension returns it from
// HadoopCompressionType, which takes the names in any capitalization. Returns
// nullopt for none.
std::optional<std::string> compressionExtension(
    const std::string& compression) {
  if (compression.empty()) {
    return std::nullopt;
  }
  auto lower = lowerAscii(compression);
  if (lower == "none") {
    return std::nullopt;
  }
  if (lower == "gzip") {
    return "gz";
  }
  if (lower == "bzip2") {
    return "bz2";
  }
  if (lower == "zstd") {
    return "zst";
  }
  if (lower == "deflate" || lower == "snappy" || lower == "lz4") {
    return lower;
  }
  // Paimon Java uses the name of a compression that Hadoop does not know.
  return compression;
}

void checkPartitionKeys(
    const RowType& rowType,
    const std::vector<std::string>& partitionKeys) {
  std::unordered_set<std::string> keys;
  for (const auto& key : partitionKeys) {
    VELOX_USER_CHECK(
        rowType.containsChild(key), "Unknown Paimon partition column: {}", key);
    const bool inserted = keys.insert(key).second;
    VELOX_USER_CHECK(inserted, "Duplicate Paimon partition column: {}", key);
  }
}

PaimonInsertTableHandle::WriteOptions parseWriteOptions(
    const RowTypePtr& rowType,
    const std::vector<std::string>& partitionKeys,
    const std::vector<std::string>& primaryKeys,
    const Options& options,
    bool overwrite) {
  VELOX_USER_CHECK_NOT_NULL(rowType, "Paimon write must have a row type");
  checkPartitionKeys(*rowType, partitionKeys);
  if (!primaryKeys.empty()) {
    VELOX_NYI("Paimon writes to primary-key tables are not supported yet");
  }
  if (findOption(options, "rowkind.field") != nullptr) {
    VELOX_NYI(
        "Paimon writes do not support the 'rowkind.field' table option yet");
  }

  PaimonInsertTableHandle::WriteOptions writeOptions;
  if (const auto* bucket = findOption(options, "bucket")) {
    writeOptions.numBuckets =
        PaimonTableOptions::parseInteger("bucket", *bucket);
  }
  if (writeOptions.numBuckets == -1) {
    VELOX_USER_CHECK_NULL(
        findOption(options, "bucket-key"),
        "Paimon table option 'bucket-key' must not be set with 'bucket' = -1");
  } else {
    VELOX_USER_CHECK_GT(
        writeOptions.numBuckets,
        0,
        "Paimon table option 'bucket' must be -1 or greater than 0");
    writeOptions.bucketKeys =
        paimonBucketKeys(*rowType, partitionKeys, primaryKeys, options);
    if (const auto* type = findOption(options, "bucket-function.type")) {
      writeOptions.bucketFunctionType =
          paimonBucketFunctionTypeFromString(*type);
    }
    // Paimon Java falls back to the 'write.compaction-skip' option.
    const std::string writeOnlyKey =
        options.contains("write-only") ? "write-only" : "write.compaction-skip";
    const bool writeOnly = booleanOption(options, writeOnlyKey, false);
    writeOptions.restoreBuckets =
        booleanOption(options, "bucket-append-ordered", true) ? !overwrite
                                                              : !writeOnly;
  }

  const auto format =
      lowerAscii(stringOption(options, "file.format", kDefaultFileFormat));
  writeOptions.fileFormat = dataFileFormat(format);
  const auto compression =
      stringOption(options, "file.compression", kDefaultFileCompression);
  if (writeOptions.fileFormat == dwio::common::FileFormat::PARQUET) {
    const auto* codec = findOption(options, "parquet.compression");
    writeOptions.compressionKind = codec != nullptr
        ? parquetCompressionKind("parquet.compression", *codec)
        : parquetCompressionKind("file.compression", compression);
  }
  writeOptions.dataFilePrefix =
      stringOption(options, "data-file.prefix", kDefaultDataFilePrefix);
  writeOptions.dataFileExtension = "." + format;
  if (booleanOption(options, "file.suffix.include.compression", false)) {
    if (const auto extension = compressionExtension(compression)) {
      writeOptions.dataFileExtension =
          fmt::format(".{}.{}", *extension, format);
    }
  }
  if (const auto* directory = findOption(options, "data-file.path-directory")) {
    VELOX_USER_CHECK(
        !directory->empty(),
        "Paimon table option 'data-file.path-directory' must not be empty");
    writeOptions.dataFilePathDirectory = *directory;
  }
  if (const auto* paths = findOption(options, "data-file.external-paths");
      paths != nullptr && !paths->empty()) {
    const auto strategy = lowerAscii(
        stringOption(options, "data-file.external-paths.strategy", "none"));
    if (strategy != "none") {
      VELOX_NYI("Paimon writes do not support external data file paths yet");
    }
  }
  if (const auto* size = findOption(options, "target-file-size")) {
    writeOptions.targetFileSize =
        PaimonTableOptions::parseMemorySize("target-file-size", *size);
  }
  writeOptions.partitionDefaultName = stringOption(
      options, "partition.default-name", writeOptions.partitionDefaultName);
  writeOptions.partitionLegacyName =
      booleanOption(options, "partition.legacy-name", true);
  writeOptions.statsDenseStore =
      booleanOption(options, "metadata.stats-dense-store", true);
  writeOptions.dataEvolution =
      booleanOption(options, "data-evolution.enabled", false);
  return writeOptions;
}

void checkTimestampPrecisions(
    const RowType& rowType,
    const std::unordered_map<std::string, int32_t>& timestampPrecisions) {
  size_t numTimestamps{0};
  for (column_index_t i = 0; i < rowType.size(); ++i) {
    if (rowType.childAt(i)->kind() != TypeKind::TIMESTAMP) {
      continue;
    }
    ++numTimestamps;
    const auto& name = rowType.nameOf(i);
    const auto it = timestampPrecisions.find(name);
    VELOX_USER_CHECK(
        it != timestampPrecisions.end(),
        "Paimon TIMESTAMP column must have a precision: {}",
        name);
    VELOX_USER_CHECK_GE(
        it->second,
        0,
        "Precision of a Paimon TIMESTAMP column must be from 0 to 9: {}",
        name);
    VELOX_USER_CHECK_LE(
        it->second,
        9,
        "Precision of a Paimon TIMESTAMP column must be from 0 to 9: {}",
        name);
  }
  VELOX_USER_CHECK_EQ(
      timestampPrecisions.size(),
      numTimestamps,
      "Paimon timestamp precisions must be of TIMESTAMP columns");
}

void checkCharLengths(
    const RowType& rowType,
    const std::unordered_map<std::string, int32_t>& charLengths) {
  for (const auto& [name, length] : charLengths) {
    const auto index = rowType.getChildIdxIfExists(name);
    VELOX_USER_CHECK(
        index.has_value(), "Paimon CHAR column must be a column: {}", name);
    VELOX_USER_CHECK_EQ(
        rowType.childAt(*index)->kind(),
        TypeKind::VARCHAR,
        "Paimon CHAR column must be a VARCHAR column: {}",
        name);
    VELOX_USER_CHECK_GT(
        length, 0, "Length of a Paimon CHAR column must be positive: {}", name);
  }
}

// Adds the IDs of 'fieldId' and of the fields nested in it to 'ids'. The
// element of an array and the key and value of a map have none.
void addFieldIds(
    const PaimonFieldId& fieldId,
    std::unordered_set<int32_t>& ids) {
  if (fieldId.id >= 0) {
    const bool inserted = ids.insert(fieldId.id).second;
    VELOX_USER_CHECK(inserted, "Duplicate Paimon field ID: {}", fieldId.id);
  }
  for (const auto& child : fieldId.children) {
    addFieldIds(child, ids);
  }
}

} // namespace

PaimonInsertTableHandle::PaimonInsertTableHandle(
    std::string tablePath,
    int64_t schemaId,
    RowTypePtr rowType,
    std::vector<PaimonFieldId> fieldIds,
    std::unordered_map<std::string, int32_t> timestampPrecisions,
    std::unordered_map<std::string, int32_t> charLengths,
    std::vector<std::string> partitionKeys,
    std::vector<std::string> primaryKeys,
    std::unordered_map<std::string, std::string> options,
    bool overwrite,
    std::shared_ptr<const PaimonWriteRestore> restore)
    : tablePath_(std::move(tablePath)),
      schemaId_(schemaId),
      rowType_(std::move(rowType)),
      fieldIds_(std::move(fieldIds)),
      timestampPrecisions_(std::move(timestampPrecisions)),
      charLengths_(std::move(charLengths)),
      partitionKeys_(std::move(partitionKeys)),
      primaryKeys_(std::move(primaryKeys)),
      options_(std::move(options)),
      overwrite_(overwrite),
      restore_(std::move(restore)),
      writeOptions_(parseWriteOptions(
          rowType_,
          partitionKeys_,
          primaryKeys_,
          options_,
          overwrite_)) {
  VELOX_USER_CHECK(!tablePath_.empty(), "Paimon write must have a table path");
  VELOX_USER_CHECK_GE(schemaId_, 0, "Paimon schema ID must not be negative");
  // Checks that the field IDs fit the columns.
  PaimonSpecialFields::preorderFieldIds(*rowType_, fieldIds_);
  std::unordered_set<int32_t> ids;
  for (const auto& fieldId : fieldIds_) {
    addFieldIds(fieldId, ids);
  }
  checkTimestampPrecisions(*rowType_, timestampPrecisions_);
  checkCharLengths(*rowType_, charLengths_);
  if (writeOptions_.restoreBuckets) {
    VELOX_USER_CHECK_NOT_NULL(
        restore_,
        "Paimon write to fixed buckets must have a PaimonWriteRestore");
  }
}

int32_t PaimonInsertTableHandle::timestampPrecision(
    const std::string& name) const {
  const auto it = timestampPrecisions_.find(name);
  VELOX_CHECK(
      it != timestampPrecisions_.end(),
      "Paimon column is not a TIMESTAMP column: {}",
      name);
  return it->second;
}

int32_t PaimonInsertTableHandle::charLength(const std::string& name) const {
  const auto it = charLengths_.find(name);
  return it == charLengths_.end() ? 0 : it->second;
}

std::string PaimonInsertTableHandle::toString() const {
  return fmt::format(
      "PaimonInsertTableHandle[tablePath {}, schemaId {}, rowType {}, "
      "partitionKeys [{}], fileFormat {}, numBuckets {}, overwrite {}, "
      "restore {}]",
      tablePath_,
      schemaId_,
      rowType_->toString(),
      fmt::join(partitionKeys_, ", "),
      writeOptions_.fileFormat,
      writeOptions_.numBuckets,
      overwrite_,
      restore_ == nullptr ? "none" : restore_->toString());
}

folly::dynamic PaimonInsertTableHandle::serialize() const {
  folly::dynamic obj = folly::dynamic::object;
  obj["name"] = "PaimonInsertTableHandle";
  obj["tablePath"] = tablePath_;
  obj["schemaId"] = schemaId_;
  obj["rowType"] = rowType_->serialize();
  folly::dynamic fieldIds = folly::dynamic::array;
  for (const auto& fieldId : fieldIds_) {
    fieldIds.push_back(fieldId.serialize());
  }
  obj["fieldIds"] = std::move(fieldIds);
  folly::dynamic timestampPrecisions = folly::dynamic::object;
  for (const auto& [name, precision] : timestampPrecisions_) {
    timestampPrecisions[name] = precision;
  }
  obj["timestampPrecisions"] = std::move(timestampPrecisions);
  folly::dynamic charLengths = folly::dynamic::object;
  for (const auto& [name, length] : charLengths_) {
    charLengths[name] = length;
  }
  obj["charLengths"] = std::move(charLengths);
  obj["partitionKeys"] = ISerializable::serialize(partitionKeys_);
  obj["primaryKeys"] = ISerializable::serialize(primaryKeys_);
  folly::dynamic options = folly::dynamic::object;
  for (const auto& [key, value] : options_) {
    options[key] = value;
  }
  obj["options"] = std::move(options);
  obj["overwrite"] = overwrite_;
  if (restore_ != nullptr) {
    obj["restore"] = restore_->serialize();
  }
  return obj;
}

// static
std::shared_ptr<const PaimonInsertTableHandle> PaimonInsertTableHandle::create(
    const folly::dynamic& obj,
    void* context) {
  std::vector<PaimonFieldId> fieldIds;
  for (const auto& fieldId : obj.at("fieldIds")) {
    fieldIds.push_back(PaimonFieldId::create(fieldId));
  }
  std::unordered_map<std::string, int32_t> timestampPrecisions;
  for (const auto& [name, precision] : obj.at("timestampPrecisions").items()) {
    timestampPrecisions.emplace(
        name.asString(), static_cast<int32_t>(precision.asInt()));
  }
  std::unordered_map<std::string, int32_t> charLengths;
  for (const auto& [name, length] : obj.at("charLengths").items()) {
    charLengths.emplace(name.asString(), static_cast<int32_t>(length.asInt()));
  }
  std::unordered_map<std::string, std::string> options;
  for (const auto& [key, value] : obj.at("options").items()) {
    options.emplace(key.asString(), value.asString());
  }
  std::shared_ptr<const PaimonWriteRestore> restore;
  if (const auto* restoreObj = obj.get_ptr("restore")) {
    restore =
        ISerializable::deserialize<PaimonWriteRestore>(*restoreObj, context);
  }
  return std::make_shared<PaimonInsertTableHandle>(
      obj.at("tablePath").asString(),
      obj.at("schemaId").asInt(),
      ISerializable::deserialize<RowType>(obj.at("rowType"), context),
      std::move(fieldIds),
      std::move(timestampPrecisions),
      std::move(charLengths),
      ISerializable::deserialize<std::vector<std::string>>(
          obj.at("partitionKeys")),
      ISerializable::deserialize<std::vector<std::string>>(
          obj.at("primaryKeys")),
      std::move(options),
      obj.at("overwrite").asBool(),
      std::move(restore));
}

// static
void PaimonInsertTableHandle::registerSerDe() {
  DeserializationWithContextRegistryForSharedPtr().Register(
      "PaimonInsertTableHandle", create);
}

} // namespace facebook::velox::connector::paimon
