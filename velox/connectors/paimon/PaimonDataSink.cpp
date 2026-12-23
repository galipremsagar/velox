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

#include <algorithm>
#include <chrono>
#include <cstring>
#include <ctime>
#include <filesystem>

#include <boost/uuid/uuid_generators.hpp>
#include <boost/uuid/uuid_io.hpp>
#include <fmt/format.h>
#include <folly/String.h>
#include <folly/lang/Bits.h>

#include "velox/common/Casts.h"
#include "velox/common/base/Exceptions.h"
#include "velox/common/memory/MemoryArbitrator.h"
#include "velox/common/time/Timer.h"
#include "velox/connectors/paimon/PaimonBinaryRow.h"
#include "velox/connectors/paimon/PaimonChars.h"
#include "velox/connectors/paimon/PaimonCommitMessage.h"
#include "velox/connectors/paimon/PaimonConstants.h"
#include "velox/dwio/common/FileSink.h"

#ifdef VELOX_ENABLE_NIMBLE
#include "velox/dwio/nimble/writer/WriterFactory.h"
#endif

#ifdef VELOX_ENABLE_PARQUET
#include "velox/dwio/parquet/writer/Writer.h"
#endif

namespace facebook::velox::connector::paimon {
namespace {

// Returns the channels of the columns 'names' of 'rowType', in order.
std::vector<column_index_t> columnChannels(
    const RowType& rowType,
    const std::vector<std::string>& names) {
  std::vector<column_index_t> channels;
  channels.reserve(names.size());
  for (const auto& name : names) {
    channels.emplace_back(rowType.getChildIdx(name));
  }
  return channels;
}

// Returns the Paimon precision of column 'channel' of the table of 'handle' if
// it is a TIMESTAMP, or else 0.
int32_t timestampPrecision(
    const PaimonInsertTableHandle& handle,
    column_index_t channel) {
  const auto& rowType = *handle.rowType();
  if (rowType.childAt(channel)->kind() != TypeKind::TIMESTAMP) {
    return 0;
  }
  return handle.timestampPrecision(rowType.nameOf(channel));
}

// Returns the channel and the length of each CHAR column of the table of
// 'handle'.
std::vector<std::pair<column_index_t, int32_t>> charColumns(
    const PaimonInsertTableHandle& handle) {
  const auto& rowType = *handle.rowType();
  std::vector<std::pair<column_index_t, int32_t>> columns;
  for (column_index_t i = 0; i < rowType.size(); ++i) {
    if (const auto length = handle.charLength(rowType.nameOf(i)); length > 0) {
      columns.emplace_back(i, length);
    }
  }
  return columns;
}

// Returns a computer of the partitions of the table of 'handle' that names a
// null or blank value 'defaultPartitionName', or nullptr if the table is not
// partitioned.
std::unique_ptr<PaimonPartitionComputer> makePartitionComputer(
    const PaimonInsertTableHandle& handle,
    const std::string& defaultPartitionName) {
  if (handle.partitionKeys().empty()) {
    return nullptr;
  }
  const auto& rowType = *handle.rowType();
  std::vector<PaimonPartitionComputer::Key> keys;
  keys.reserve(handle.partitionKeys().size());
  for (const auto& name : handle.partitionKeys()) {
    const auto channel = rowType.getChildIdx(name);
    keys.push_back(
        {name, rowType.childAt(channel), timestampPrecision(handle, channel)});
  }
  return std::make_unique<PaimonPartitionComputer>(
      std::move(keys),
      defaultPartitionName,
      handle.writeOptions().partitionLegacyName);
}

// Returns the function that maps rows to the fixed buckets of the table of
// 'handle', or nullptr if the table has unaware buckets.
std::unique_ptr<core::PartitionFunction> makeBucketFunction(
    const PaimonInsertTableHandle& handle) {
  const auto& writeOptions = handle.writeOptions();
  if (writeOptions.numBuckets <= 0) {
    return nullptr;
  }
  const auto& rowType = *handle.rowType();
  // appendData() pads the CHAR columns before it computes the buckets, so the
  // keys take no CHAR lengths.
  std::vector<PaimonBucketFunction::Key> keys;
  keys.reserve(writeOptions.bucketKeys.size());
  for (const auto& name : writeOptions.bucketKeys) {
    const auto channel = rowType.getChildIdx(name);
    keys.push_back(
        {channel,
         rowType.childAt(channel),
         timestampPrecision(handle, channel)});
  }
  // The sink takes the bucket of each row as is: it picks the writer and the
  // 'bucket-N' directory of the row, and the commit message records it. Only
  // the exchange before the writers maps buckets to its partitions, with a
  // PaimonPartitionFunctionSpec.
  return std::make_unique<PaimonBucketFunction>(
      writeOptions.bucketFunctionType,
      writeOptions.numBuckets,
      std::move(keys),
      /*bucketToPartition=*/std::vector<int32_t>{});
}

std::unique_ptr<hive::PartitionIdGenerator> makePartitionIdGenerator(
    const PaimonInsertTableHandle& handle,
    const PaimonConfig& config,
    const ConnectorQueryCtx& connectorQueryCtx) {
  if (handle.partitionKeys().empty()) {
    return nullptr;
  }
  return std::make_unique<hive::PartitionIdGenerator>(
      handle.rowType(),
      columnChannels(*handle.rowType(), handle.partitionKeys()),
      config.maxPartitionsPerWriters(connectorQueryCtx.sessionProperties()),
      connectorQueryCtx.memoryPool());
}

// Returns whether 'type' or a type nested in it is of kind 'kind'.
bool containsKind(const Type& type, TypeKind kind) {
  if (type.kind() == kind) {
    return true;
  }
  for (uint32_t i = 0; i < type.size(); ++i) {
    if (containsKind(*type.childAt(i), kind)) {
      return true;
    }
  }
  return false;
}

// Returns the unit in which Parquet files store the TIMESTAMP columns of the
// table of 'handle' as INT64, or nullopt to store them as INT96. Paimon Java
// reads an INT64 timestamp as milliseconds if its column has a precision of 3
// or less, and as microseconds if 4 to 6. It reads an INT96 timestamp at any
// precision. A Parquet file has one unit for all its timestamps, and the
// precision of a timestamp in an ARRAY, MAP or ROW is unknown. Only Parquet
// needs this: Nimble files store Velox timestamps at nanosecond precision.
std::optional<TimestampPrecision> parquetTimestampUnit(
    const PaimonInsertTableHandle& handle) {
  const auto& rowType = *handle.rowType();
  bool hasMillis{false};
  bool hasMicros{false};
  for (column_index_t i = 0; i < rowType.size(); ++i) {
    const auto& type = rowType.childAt(i);
    if (type->kind() == TypeKind::TIMESTAMP) {
      const auto precision = handle.timestampPrecision(rowType.nameOf(i));
      if (precision <= kMaxMillisecondTimestampPrecision) {
        hasMillis = true;
      } else if (precision <= kMaxMicrosecondTimestampPrecision) {
        hasMicros = true;
      } else {
        return std::nullopt;
      }
    } else if (containsKind(*type, TypeKind::TIMESTAMP)) {
      return std::nullopt;
    }
  }
  // E.g. a TIMESTAMP(3) and a TIMESTAMP(6) column: microseconds would make
  // Paimon Java read the first as microseconds, and milliseconds would drop
  // the microseconds of the second, so the file stores INT96 instead.
  if (hasMillis && hasMicros) {
    return std::nullopt;
  }
  return hasMicros ? TimestampPrecision::kMicroseconds
                   : TimestampPrecision::kMilliseconds;
}

// Returns the name of data file 'count' of a writer with UUID 'uuid', as Paimon
// Java's DataFilePathFactory names it.
std::string dataFileName(
    const PaimonInsertTableHandle::WriteOptions& writeOptions,
    std::string_view uuid,
    uint32_t count) {
  return fmt::format(
      "{}{}-{}{}",
      writeOptions.dataFilePrefix,
      uuid,
      count,
      writeOptions.dataFileExtension);
}

// Returns the statistics of the values of a data file without column
// statistics, as Paimon Java's SimpleStatsConverter makes them: of no columns
// with the 'metadata.stats-dense-store' option, or else nulls for all columns.
// A null decimal of precision over 18 and a null timestamp of precision over 3
// still take their bytes of the BinaryRow, as in Paimon Java.
PaimonCommitMessage::Stats makeNoColumnStats(
    const PaimonInsertTableHandle& handle) {
  if (handle.writeOptions().statsDenseStore) {
    return PaimonCommitMessage::Stats::empty();
  }
  const auto& rowType = *handle.rowType();
  const auto numColumns = static_cast<int32_t>(rowType.size());
  auto writer = PaimonBinaryWriter::row(numColumns);
  for (int32_t i = 0; i < numColumns; ++i) {
    const auto& type = rowType.childAt(i);
    if (type->isDecimal() &&
        getDecimalPrecisionScale(*type).first > kMaxCompactDecimalPrecision) {
      writer.writeDecimal(
          i, std::nullopt, getDecimalPrecisionScale(*type).first);
      continue;
    }
    if (type->kind() == TypeKind::TIMESTAMP) {
      const auto precision = timestampPrecision(handle, i);
      if (precision > kMaxCompactTimestampPrecision) {
        writer.writeTimestamp(i, std::nullopt, precision);
        continue;
      }
    }
    writer.setNullAt(i);
  }
  const auto nulls = PaimonBinaryRow::serialize(numColumns, writer.complete());
  return {nulls, nulls, std::vector<std::optional<int64_t>>(numColumns)};
}

// Returns the local date-time now as milliseconds since the epoch, which is
// how Paimon Java's DataFileMeta records the creation time of a data file: in
// the default time zone of the JVM.
int64_t localTimeNowMs() {
  const auto nowMs =
      static_cast<int64_t>(EpochTime::now<std::chrono::milliseconds>());
  const std::time_t nowS = nowMs / 1'000;
  std::tm local{};
  localtime_r(&nowS, &local);
  return nowMs + int64_t{local.tm_gmtoff} * 1'000;
}

// Returns the version of Paimon Java's CommitMessageSerializer as a big-endian
// int, which starts each commit message.
std::string commitMessageVersion() {
  const auto version = folly::Endian::big(PaimonCommitMessage::kVersion);
  std::string bytes(sizeof(version), '\0');
  std::memcpy(bytes.data(), &version, sizeof(version));
  return bytes;
}

#ifdef VELOX_ENABLE_NIMBLE
// Sets the field ID of each node of the file schema but the root as its
// 'paimon.id' attribute, as Paimon Java's ORC writer stamps them.
void setNimbleFieldIds(
    const std::vector<int32_t>& preorderFieldIds,
    dwio::common::WriterOptions& options) {
  auto* nimbleOptions =
      checkedPointerCast<velox::nimble::NimbleWriterOptions>(&options);
  for (uint32_t node = 1; node < preorderFieldIds.size(); ++node) {
    nimbleOptions->schemaAttributes[node] = {
        {std::string(PaimonSpecialFields::kFieldIdAttribute),
         std::to_string(preorderFieldIds[node])},
    };
  }
}
#endif

#ifdef VELOX_ENABLE_PARQUET
// Sets the field IDs of the columns and how to store timestamps over the
// options of the session, so that Paimon Java reads the file.
void setParquetOptions(
    const std::vector<dwio::common::FieldId>& fieldIds,
    std::optional<TimestampPrecision> timestampUnit,
    dwio::common::WriterOptions& options) {
  std::shared_ptr<parquet::ParquetWriterOptions> parquetOptions;
  if (options.formatSpecificOptions == nullptr) {
    parquetOptions = std::make_shared<parquet::ParquetWriterOptions>();
  } else {
    parquetOptions = checkedPointerCast<parquet::ParquetWriterOptions>(
        options.formatSpecificOptions);
  }
  parquetOptions->parquetFieldIds = fieldIds;
  parquetOptions->parquetWriteTimestampUnit =
      timestampUnit.value_or(TimestampPrecision::kNanoseconds);
  parquetOptions->writeInt96AsTimestamp = !timestampUnit.has_value();
  parquetOptions->parquetWriteTimestampTimeZone = std::nullopt;
  options.formatSpecificOptions = std::move(parquetOptions);
}
#endif

} // namespace

PaimonDataSink::PaimonDataSink(
    RowTypePtr inputType,
    std::shared_ptr<const PaimonInsertTableHandle> insertTableHandle,
    const ConnectorQueryCtx* connectorQueryCtx,
    CommitStrategy commitStrategy,
    std::shared_ptr<const PaimonConfig> paimonConfig)
    : FileDataSink(
          std::move(inputType),
          connectorQueryCtx,
          commitStrategy,
          insertTableHandle->writeOptions().fileFormat,
          paimonConfig->maxPartitionsPerWriters(
              connectorQueryCtx->sessionProperties()),
          columnChannels(
              *insertTableHandle->rowType(),
              insertTableHandle->partitionKeys()),
          // Paimon data files hold all columns, partition columns included.
          columnChannels(
              *insertTableHandle->rowType(),
              insertTableHandle->rowType()->names()),
          std::max(insertTableHandle->writeOptions().numBuckets, 0),
          makeBucketFunction(*insertTableHandle),
          makePartitionIdGenerator(
              *insertTableHandle,
              *paimonConfig,
              *connectorQueryCtx),
          dwio::common::getWriterFactory(
              insertTableHandle->writeOptions().fileFormat),
          // Rolls over after each write if 'target-file-size' is 0, as Paimon
          // Java does after each check. 0 here would never roll over.
          static_cast<uint64_t>(std::max<int64_t>(
              insertTableHandle->writeOptions().targetFileSize,
              1)),
          /*partitionKeyAsLowerCase=*/false,
          /*spillConfig=*/nullptr,
          /*sortWriterFinishTimeSliceLimitMs=*/0),
      insertTableHandle_(std::move(insertTableHandle)),
      paimonConfig_(std::move(paimonConfig)),
      partitionComputer_(makePartitionComputer(
          *insertTableHandle_,
          insertTableHandle_->writeOptions().partitionDefaultName)),
      fieldIdTree_(
          PaimonSpecialFields::fieldIdTree(
              *insertTableHandle_->rowType(),
              insertTableHandle_->fieldIds())),
      preorderFieldIds_(
          PaimonSpecialFields::preorderFieldIds(
              *insertTableHandle_->rowType(),
              insertTableHandle_->fieldIds())),
      parquetTimestampUnit_(parquetTimestampUnit(*insertTableHandle_)),
      charColumns_(charColumns(*insertTableHandle_)) {
  VELOX_USER_CHECK(
      !isCommitRequired(),
      "Paimon writes do not support the commit strategy: {}",
      CommitStrategyName::toName(commitStrategy_));
  VELOX_USER_CHECK(
      *inputType_ == *insertTableHandle_->rowType(),
      "Paimon write input must have the columns of the table: {} vs. {}",
      inputType_->toString(),
      insertTableHandle_->rowType()->toString());
  if (storageFormat_ == dwio::common::FileFormat::NIMBLE) {
    const auto& rowType = *insertTableHandle_->rowType();
    for (column_index_t i = 0; i < rowType.size(); ++i) {
      if (containsKind(*rowType.childAt(i), TypeKind::HUGEINT)) {
        VELOX_NYI(
            "Paimon writes of Nimble files do not support decimals of a "
            "precision over 18: {}",
            rowType.nameOf(i));
      }
    }
  }
}

void PaimonDataSink::appendData(RowVectorPtr input) {
  if (charColumns_.empty()) {
    hive::FileDataSink::appendData(std::move(input));
    return;
  }
  auto children = input->children();
  for (const auto& [channel, length] : charColumns_) {
    VELOX_CHECK_LT(channel, children.size());
    children[channel] =
        padPaimonChars(children[channel], length, input->pool());
  }
  hive::FileDataSink::appendData(
      std::make_shared<RowVector>(
          input->pool(),
          input->type(),
          input->nulls(),
          input->size(),
          std::move(children)));
}

std::vector<std::string> PaimonDataSink::commitMessage() const {
  const auto& writeOptions = insertTableHandle_->writeOptions();
  const auto numPartitionKeys =
      static_cast<int32_t>(insertTableHandle_->partitionKeys().size());
  const auto emptyRow =
      PaimonBinaryRow::serialize(0, PaimonBinaryWriter::row(0).complete());

  // TODO: Collect the statistics of the columns of each data file, as Paimon
  // Java's writers do with the 'metadata.stats-mode' table option.
  const auto noColumnStats = makeNoColumnStats(*insertTableHandle_);
  const auto creationTimeMs = localTimeNowMs();
  const auto version = commitMessageVersion();
  std::vector<std::string> messages;
  for (size_t i = 0; i < writerInfo_.size(); ++i) {
    const auto& files = writerInfo_[i]->writtenFiles;
    if (files.empty()) {
      continue;
    }
    const auto& writer = bucketWriters_.at(i);
    PaimonCommitMessage message;
    message.partition =
        PaimonBinaryRow::serialize(numPartitionKeys, writer.partition);
    message.bucket = writer.bucket;
    // A bucket of restored files that the table had with another number of
    // buckets fails in ensureWriter().
    message.totalBuckets = writeOptions.numBuckets;
    auto sequenceNumber = writer.firstSequenceNumber;
    for (const auto& file : files) {
      // Each data file of a data-evolution table numbers its rows from 0.
      if (writeOptions.dataEvolution) {
        sequenceNumber = 0;
      }
      const auto numRows = static_cast<int64_t>(file.numRows);
      PaimonCommitMessage::DataFile dataFile;
      dataFile.fileName = file.targetFileName;
      dataFile.fileSize = static_cast<int64_t>(file.fileSize);
      dataFile.rowCount = numRows;
      dataFile.minKey = emptyRow;
      dataFile.maxKey = emptyRow;
      dataFile.keyStats = PaimonCommitMessage::Stats::empty();
      dataFile.valueStats = noColumnStats;
      dataFile.minSequenceNumber = sequenceNumber;
      dataFile.maxSequenceNumber = sequenceNumber + numRows - 1;
      dataFile.schemaId = insertTableHandle_->schemaId();
      dataFile.level = 0;
      dataFile.creationTimeMs = creationTimeMs;
      dataFile.deleteRowCount = 0;
      dataFile.fileSource = PaimonDataFile::Source::kAppend;
      if (writeOptions.statsDenseStore) {
        dataFile.valueStatsCols = std::vector<std::string>{};
      }
      message.dataIncrement.newFiles.emplace_back(std::move(dataFile));
      sequenceNumber += numRows;
    }
    messages.emplace_back(version + message.serialize());
  }
  return messages;
}

void PaimonDataSink::computePartitionAndBucketIds(const RowVectorPtr& input) {
  VELOX_CHECK(isPartitioned() || isBucketed());
  if (isPartitioned()) {
    partitionIdGenerator_->run(input, partitionIds_);
  }
  if (isBucketed()) {
    bucketFunction_->partition(*input, bucketIds_);
  }
}

uint32_t PaimonDataSink::ensureWriter(const hive::WriterId& id) {
  if (const auto it = writerIndexMap_.find(id); it != writerIndexMap_.end()) {
    return it->second;
  }
  VELOX_CHECK_EQ(bucketWriters_.size(), writerInfo_.size());

  BucketWriter writer;
  writer.partition = isPartitioned()
      ? partitionComputer_->partitionRow(
            *partitionIdGenerator_->partitionValues(),
            static_cast<vector_size_t>(id.partitionId.value()))
      : std::string(PaimonBinaryWriter::row(0).complete());
  writer.bucket = static_cast<int32_t>(id.bucketId.value_or(0));
  writer.uuid = boost::uuids::to_string(boost::uuids::random_generator()());
  if (insertTableHandle_->writeOptions().restoreBuckets) {
    const auto restored =
        insertTableHandle_->restore()->restore(writer.partition, writer.bucket);
    if (restored.totalBuckets.has_value()) {
      checkRestoredBuckets(id, restored.totalBuckets.value());
    }
    VELOX_CHECK_GE(
        restored.maxSequenceNumber,
        -1,
        "Paimon write restore must return a sequence number of -1 or more");
    writer.firstSequenceNumber = restored.maxSequenceNumber + 1;
  }
  bucketWriters_.emplace_back(std::move(writer));
  return appendWriter(id);
}

void PaimonDataSink::checkRestoredBuckets(
    const hive::WriterId& id,
    int32_t restoredBuckets) const {
  const auto numBuckets = insertTableHandle_->writeOptions().numBuckets;
  // The counts differ after the 'bucket' table option changed since the files
  // of the bucket were written, e.g. ALTER TABLE SET ('bucket' = '8') after
  // writes with 4 buckets. Writes may not mix the two: the existing files of a
  // bucket hold the keys that the old count hashes to it. Paimon Java fails
  // the same way, and an INSERT OVERWRITE rescales the data.
  if (restoredBuckets == numBuckets) {
    return;
  }
  VELOX_CHECK_EQ(id.partitionId.has_value(), isPartitioned());
  std::string target{"table"};
  if (isPartitioned()) {
    // Paimon Java names the partition with the default 'partition.default-name'
    // rather than the table's.
    const auto computer = makePartitionComputer(
        *insertTableHandle_, std::string(kDefaultPartitionName));
    const auto values = computer->partitionValues(
        *partitionIdGenerator_->partitionValues(),
        static_cast<vector_size_t>(id.partitionId.value()));
    const auto& keys = insertTableHandle_->partitionKeys();
    std::vector<std::string> entries;
    entries.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
      entries.emplace_back(fmt::format("{}={}", keys[i], values[i]));
    }
    target = fmt::format("partition {{{}}}", folly::join(", ", entries));
  }
  VELOX_USER_FAIL(
      "Try to write {} with a new bucket num {}, but the previous bucket num "
      "is {}. Please switch to batch mode, and perform INSERT OVERWRITE to "
      "rescale current data layout first.",
      target,
      numBuckets,
      restoredBuckets);
}

std::unique_ptr<dwio::common::Writer> PaimonDataSink::createWriterForIndex(
    size_t writerIndex) {
  VELOX_CHECK_LT(writerIndex, writerInfo_.size());
  VELOX_CHECK_LT(writerIndex, ioStats_.size());
  VELOX_CHECK_LT(writerIndex, bucketWriters_.size());

  auto& info = writerInfo_[writerIndex];
  const auto fileName = dataFileName(
      insertTableHandle_->writeOptions(),
      bucketWriters_[writerIndex].uuid,
      info->fileSequenceNumber);
  info->currentWriteFileName = fileName;
  info->currentTargetFileName = fileName;
  auto options = createWriterOptions(writerIndex);

  // Keeps memory from being reclaimed from the writer while it is created.
  memory::NonReclaimableSectionGuard nonReclaimableGuard(
      info->nonReclaimableSectionHolder.get());
  return writerFactory_->createWriter(
      dwio::common::FileSink::create(
          fmt::format(
              "{}/{}", info->writerParameters.targetDirectory(), fileName),
          {
              .bufferWrite = false,
              .connectorProperties = paimonConfig_->config(),
              .fileCreateConfig = "",
              .pool = info->sinkPool.get(),
              .metricLogger = dwio::common::MetricsLog::voidLog(),
              .stats = ioStats_[writerIndex].get(),
              .fileSystemStats = fileSystemStats_.get(),
              .storageParameters = {},
          }),
      options);
}

std::shared_ptr<dwio::common::WriterOptions>
PaimonDataSink::createWriterOptions() const {
  // appendWriter() calls this for the writer it just added.
  return createWriterOptions(writerInfo_.size() - 1);
}

std::shared_ptr<dwio::common::WriterOptions>
PaimonDataSink::createWriterOptions(size_t writerIndex) const {
  VELOX_CHECK_LT(writerIndex, writerInfo_.size());
  const auto& info = *writerInfo_[writerIndex];
  std::shared_ptr<dwio::common::WriterOptions> options =
      writerFactory_->createWriterOptions();
  options->schema = insertTableHandle_->rowType();
  options->memoryPool = info.writerPool.get();
  options->nonReclaimableSection = info.nonReclaimableSectionHolder.get();
  // Paimon writers give no memory back to the arbitrator yet, so their pools
  // have no memory reclaimers, and a child of a pool may only have one if the
  // pool does.
  options->memoryReclaimerFactory =
      []() -> std::unique_ptr<memory::MemoryReclaimer> { return nullptr; };
  // Paimon TIMESTAMP columns hold date-times without a time zone, which data
  // files store as they are.
  options->sessionTimezoneName = "";
  options->adjustTimestampToTimezone = false;
  options->maxTargetFileSizeBytes = maxTargetFileBytes_;

  const auto* session = connectorQueryCtx_->sessionProperties();
  const auto formatScopedConfigs =
      paimonConfig_->formatScopedConfigs(storageFormat_, *session);
  auto sessionFormatOptions = writerFactory_->createFormatOptions(
      formatScopedConfigs.connectorConfig,
      formatScopedConfigs.sessionProperties);
  if (options->formatSpecificOptions == nullptr) {
    options->formatSpecificOptions = std::move(sessionFormatOptions);
  } else if (sessionFormatOptions != nullptr) {
    options->formatSpecificOptions->merge(*sessionFormatOptions);
  }
  options->processConfigs(*paimonConfig_->config(), *session);

  switch (storageFormat_) {
#ifdef VELOX_ENABLE_NIMBLE
    case dwio::common::FileFormat::NIMBLE:
      setNimbleFieldIds(preorderFieldIds_, *options);
      break;
#endif
#ifdef VELOX_ENABLE_PARQUET
    case dwio::common::FileFormat::PARQUET:
      options->compressionKind =
          insertTableHandle_->writeOptions().compressionKind;
      setParquetOptions(fieldIdTree_, parquetTimestampUnit_, *options);
      break;
#endif
    default:
      VELOX_UNSUPPORTED(
          "Paimon writes of this file format are not built in: {}",
          storageFormat_);
  }
  return options;
}

std::string PaimonDataSink::getPartitionName(uint32_t partitionId) const {
  VELOX_CHECK_NOT_NULL(partitionComputer_);
  return partitionComputer_->partitionPath(
      *partitionIdGenerator_->partitionValues(),
      static_cast<vector_size_t>(partitionId));
}

hive::WriterParameters PaimonDataSink::getWriterParameters(
    const std::optional<std::string>& partition,
    std::optional<uint32_t> bucketId) const {
  // ensureWriter() added the writer before appendWriter() calls this.
  VELOX_CHECK_EQ(bucketWriters_.size(), writerInfo_.size() + 1);
  const auto& writeOptions = insertTableHandle_->writeOptions();
  std::filesystem::path directory{insertTableHandle_->tablePath()};
  if (writeOptions.dataFilePathDirectory.has_value()) {
    directory /= writeOptions.dataFilePathDirectory.value();
  }
  if (partition.has_value()) {
    directory /= partition.value();
  }
  directory /= fmt::format("bucket-{}", bucketId.value_or(0));
  // Paimon writes add files to the directories of buckets, and an overwrite
  // drops the files it replaces when the engine commits.
  return hive::WriterParameters(
      hive::WriterParameters::UpdateMode::kAppend,
      partition,
      // The name of the first file of the writer: file 0. A writer numbers
      // its files from 0, and createWriterForIndex() names each one, also
      // those after a rotation, by its file sequence number.
      dataFileName(writeOptions, bucketWriters_.back().uuid, /*count=*/0),
      directory.string());
}

bool PaimonDataSink::canRotate() const {
  return true;
}

} // namespace facebook::velox::connector::paimon
