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

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveDataSource.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/vector/CudfVector.h"

#include "velox/common/file/FileSystems.h"
#include "velox/common/time/Timer.h"
#include "velox/connectors/hive/HiveConfig.h"
#include "velox/connectors/hive/HiveConnectorSplit.h"
#include "velox/connectors/hive/HiveDataSource.h"
#include "velox/dwio/common/ReaderFactory.h"
#include "velox/functions/lib/string/StringImpl.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"

#include <algorithm>
#include <chrono>
#include <utility>

namespace facebook::velox::cudf_velox::connector::hive {

using namespace facebook::velox::connector::hive;

namespace {

// Only switch readers for types whose Arrow export and Parquet decoding
// produce the same cuDF representation.
bool cpuReadSupportsType(const TypePtr& type) {
  if (!type->isPrimitiveType() || isTimestampWithTimeZoneType(type) ||
      !isTypeSupportedByCudf(type)) {
    return false;
  }
  switch (type->kind()) {
    case TypeKind::BOOLEAN:
    case TypeKind::TINYINT:
    case TypeKind::SMALLINT:
    case TypeKind::REAL:
    case TypeKind::DOUBLE:
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
    case TypeKind::TIMESTAMP:
      return true;
    case TypeKind::INTEGER:
      return !type->isIntervalYearMonth();
    case TypeKind::BIGINT:
      return !type->isIntervalDayTime() && !type->isTime();
    case TypeKind::HUGEINT:
      return type->isLongDecimal();
    default:
      return false;
  }
}

// Number of fractional digits retained by the Parquet reader.
std::optional<uint8_t> timestampFractionDigits(cudf::type_id type) {
  switch (type) {
    case cudf::type_id::TIMESTAMP_SECONDS:
      return uint8_t{0};
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
      return uint8_t{3};
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
      return uint8_t{6};
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
      return uint8_t{9};
    default:
      return std::nullopt;
  }
}

// Match the CPU Parquet reader's filterRowGroups() assignment. A zero
// dictionary page offset denotes an absent optional field in cuDF.
int64_t cpuReaderRowGroupOffset(const cudf::io::parquet::RowGroup& rowGroup) {
  if (rowGroup.file_offset.has_value() && rowGroup.file_offset.value() != 0) {
    return rowGroup.file_offset.value();
  }
  const auto& column = rowGroup.columns.front().meta_data;
  return column.dictionary_page_offset != 0 ? column.dictionary_page_offset
                                            : column.data_page_offset;
}

// Returns whether a row group at 'offset' belongs to the split of 'size'
// bytes at 'start', the test both readers make.
bool offsetInSplit(int64_t offset, uint64_t start, uint64_t size) {
  return !std::cmp_less(offset, start) &&
      static_cast<uint64_t>(offset) - start < size;
}

// The readers can apply different coercions. Require the file's physical
// and logical types to match the requested scalar type, including the
// precision and scale of a decimal.
bool readersAgreeOnColumn(
    const cudf::io::parquet::SchemaElement& column,
    const Type& type) {
  using ConvertedType = cudf::io::parquet::ConvertedType;
  using LogicalType = cudf::io::parquet::LogicalType;
  using ParquetType = cudf::io::parquet::Type;

  if (column.num_children != 0 || !column.children_idx.empty() ||
      column.repetition_type ==
          cudf::io::parquet::FieldRepetitionType::REPEATED) {
    return false;
  }
  const bool hasLogicalType = column.logical_type.has_value();
  const auto logical =
      hasLogicalType ? column.logical_type->type : LogicalType::UNDEFINED;
  if (hasLogicalType && logical == LogicalType::UNDEFINED &&
      column.converted_type.has_value()) {
    // cuDF goes by the physical type, the Velox reader may go by the
    // converted type.
    return false;
  }
  const auto converted = !hasLogicalType && column.converted_type.has_value()
      ? column.converted_type.value()
      : ConvertedType::UNKNOWN;
  const bool annotated =
      logical != LogicalType::UNDEFINED || converted != ConvertedType::UNKNOWN;

  const auto signedInteger = [&](int8_t bitWidth, ConvertedType convertedType) {
    return hasLogicalType
        ? logical == LogicalType::INTEGER && column.logical_type->is_signed() &&
            column.logical_type->bit_width() == bitWidth
        : converted == convertedType;
  };
  const auto decimal = [&]() {
    int32_t precision{0};
    int32_t scale{0};
    if (hasLogicalType) {
      if (logical != LogicalType::DECIMAL) {
        return false;
      }
      precision = column.logical_type->precision();
      scale = column.logical_type->scale();
    } else {
      if (converted != ConvertedType::DECIMAL) {
        return false;
      }
      precision = column.decimal_precision;
      scale = column.decimal_scale;
    }
    const auto [tablePrecision, tableScale] = getDecimalPrecisionScale(type);
    return precision == tablePrecision && scale == tableScale &&
        (column.type == ParquetType::INT32 ||
         column.type == ParquetType::INT64 ||
         column.type == ParquetType::FIXED_LEN_BYTE_ARRAY);
  };

  switch (type.kind()) {
    case TypeKind::BOOLEAN:
      return column.type == ParquetType::BOOLEAN && !annotated;
    case TypeKind::TINYINT:
      return column.type == ParquetType::INT32 &&
          signedInteger(8, ConvertedType::INT_8);
    case TypeKind::SMALLINT:
      return column.type == ParquetType::INT32 &&
          signedInteger(16, ConvertedType::INT_16);
    case TypeKind::INTEGER:
      if (type.isDate()) {
        return column.type == ParquetType::INT32 &&
            (hasLogicalType ? logical == LogicalType::DATE
                            : converted == ConvertedType::DATE);
      }
      return column.type == ParquetType::INT32 &&
          (!annotated || signedInteger(32, ConvertedType::INT_32));
    case TypeKind::BIGINT:
      if (type.isShortDecimal()) {
        return decimal();
      }
      return column.type == ParquetType::INT64 &&
          (!annotated || signedInteger(64, ConvertedType::INT_64));
    case TypeKind::HUGEINT:
      return type.isLongDecimal() && decimal();
    case TypeKind::REAL:
      return column.type == ParquetType::FLOAT && !annotated;
    case TypeKind::DOUBLE:
      return column.type == ParquetType::DOUBLE && !annotated;
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
      if (column.type != ParquetType::BYTE_ARRAY) {
        return false;
      }
      if (hasLogicalType) {
        return logical == LogicalType::UNDEFINED ||
            logical == LogicalType::STRING || logical == LogicalType::ENUM ||
            logical == LogicalType::JSON || logical == LogicalType::BSON;
      }
      return converted == ConvertedType::UNKNOWN ||
          converted == ConvertedType::UTF8 ||
          converted == ConvertedType::ENUM ||
          converted == ConvertedType::JSON || converted == ConvertedType::BSON;
    case TypeKind::TIMESTAMP:
      if (column.type == ParquetType::INT96) {
        return !annotated;
      }
      return column.type == ParquetType::INT64 &&
          (hasLogicalType ? logical == LogicalType::TIMESTAMP
                          : converted == ConvertedType::TIMESTAMP_MILLIS ||
                   converted == ConvertedType::TIMESTAMP_MICROS);
    default:
      return false;
  }
}

// Velox orders NaN above finite values. A cuDF range comparison can
// reject the same NaN, so keep the whole scan on one reader.
bool containsFloatingPointRange(const common::Filter& filter) {
  switch (filter.kind()) {
    case common::FilterKind::kDoubleRange:
    case common::FilterKind::kFloatRange:
      return true;
    case common::FilterKind::kMultiRange:
      return std::ranges::any_of(
          static_cast<const common::MultiRange&>(filter).filters(),
          [](const auto& child) { return containsFloatingPointRange(*child); });
    default:
      return false;
  }
}

// Only recover from unsupported arguments, schemas and encodings.
bool isRefusalByCpuReader(const VeloxException& e) {
  const auto& code = e.errorCode();
  return code == error_code::kUnsupported ||
      code == error_code::kNotImplemented ||
      code == error_code::kSchemaMismatch ||
      code == error_code::kInvalidArgument;
}

// Restrict the CPU path to columns without reader-specific transformations.
bool isPlainColumnHandle(
    const ::facebook::velox::connector::FileColumnHandle& handle) {
  return handle.requiredSubfields().empty() && handle.extractions().empty() &&
      !handle.postProcessor();
}

} // namespace

void CudfHiveDataSource::initializeSmallSplitReader(
    const ColumnHandleMap& assignments) {
  const auto* session = connectorQueryCtx_->sessionProperties();
  const auto rows = cudfHiveConfig_->smallSplitMaxRowsSession(session);
  // A remaining expression could have different semantics or use hidden
  // columns after the partition keys. Keep these scans on a single reader.
  if (rows == 0 || readColumnNames_.empty() ||
      tableHandle_->remainingFilter() ||
      !cudfHiveConfig_->useBufferedInputSession(session) ||
      !dwio::common::hasReaderFactory(dwio::common::FileFormat::PARQUET)) {
    return;
  }
  const auto hasFloatingPointRange = [](const auto& entry) {
    return containsFloatingPointRange(*entry.second);
  };
  if (std::ranges::any_of(subfieldFilters_, hasFloatingPointRange) ||
      std::ranges::any_of(partitionKeyFilters_, hasFloatingPointRange)) {
    return;
  }
  const auto bytes = cudfHiveConfig_->smallSplitMaxBytesSession(session);
  if (bytes == 0 ||
      std::unordered_set<std::string>(
          outputSourceNames_.begin(), outputSourceNames_.end())
              .size() != outputSourceNames_.size()) {
    return;
  }
  for (const auto& [_, handle] : assignments) {
    const auto* column = dynamic_cast<const FileColumnHandle*>(handle.get());
    if (!column || !isPlainColumnHandle(*column)) {
      return;
    }
  }
  for (const auto& handle : tableHandle_->hiveFilterColumnHandles()) {
    if (!isPlainColumnHandle(*handle)) {
      return;
    }
  }
  const auto timestampType =
      cudfHiveConfig_->timestampTypeSession(session).id();
  const auto digits = timestampFractionDigits(timestampType);
  const HiveConfig config(cudfHiveConfig_->config());
  for (const auto& type : readerOutputType_->children()) {
    if (!cpuReadSupportsType(type) ||
        (type->isTimestamp() &&
         (!digits || config.readTimestampUnit(session) < *digits ||
          hasTimestampSubfieldFilter_))) {
      return;
    }
  }
  for (const auto& [_, key] : partitionKeys_) {
    if (!cpuReadSupportsType(key.type) || key.type->isTimestamp()) {
      return;
    }
  }

  smallSplit_ = std::make_unique<SmallSplitState>();
  smallSplit_->maxRows = rows;
  smallSplit_->maxBytes = bytes;
  smallSplit_->assignments = assignments;
  // The CPU reader can interpret output channels past the physical schema
  // width as missing columns when mapping by position. Keep file columns
  // before partition keys and restore the scan's projection on export.
  std::vector<std::string> names;
  std::vector<TypePtr> types;
  auto& channels = smallSplit_->outputChannels;
  channels.resize(outputType_->size());
  for (const bool partition : {false, true}) {
    for (column_index_t i = 0; i < outputType_->size(); ++i) {
      if (partitionKeys_.contains(outputSourceNames_[i]) != partition) {
        continue;
      }
      channels[i] = names.size();
      names.push_back(outputType_->nameOf(i));
      types.push_back(outputType_->childAt(i));
    }
  }
  smallSplit_->outputType = ROW(std::move(names), std::move(types));
}

bool CudfHiveDataSource::canReadSmallSplit(const ConnectorSplit& split) {
  const auto* hiveSplit = dynamic_cast<const HiveConnectorSplit*>(&split);
  if (hiveSplit &&
      (hiveSplit->bucketConversion || hiveSplit->rowIdProperties ||
       hiveSplit->columnMappingMode || !hiveSplit->physicalFilePath.empty())) {
    return false;
  }
  for (const auto& [name, _] : partitionKeys_) {
    if (!split_->partitionKeys.contains(name)) {
      return false;
    }
  }
  // Hive opens the original path, which can differ from the normalized
  // cuDF path. A backend available only through KvikIO must stay on cuDF.
  const auto& path = hiveSplit ? hiveSplit->readPath() : split_->filePath;
  if (!filesystems::isPathSupportedByRegisteredFileSystems(path)) {
    return false;
  }
  const auto& metadata = cudfSplitReader_->fileMetaDatas();
  if (metadata.empty() || metadata.front().schema.empty() ||
      !cudfSplitReader_->usingBufferedInput()) {
    return false;
  }
  const auto& footer = metadata.front();
  const auto* session = connectorQueryCtx_->sessionProperties();
  const HiveConfig config(cudfHiveConfig_->config());
  const bool lowerCase = config.isFileColumnNamesReadAsLowerCase(session);
  const auto fileColumnName = [&](const std::string& name) {
    return lowerCase ? functions::stringImpl::utf8StrToLowerCopy(name) : name;
  };

  uint64_t remainingRows = smallSplit_->maxRows;
  uint64_t remainingBytes = smallSplit_->maxBytes;
  for (const auto& group : footer.row_groups) {
    if (group.columns.empty()) {
      return false;
    }
    // Both readers must assign every row group to the same split. Otherwise
    // switching readers between neighboring splits can lose or duplicate rows.
    const auto cpuOffset = cpuReaderRowGroupOffset(group);
    const bool selected = offsetInSplit(
        parquetRowGroupOffset(group), split_->start, split_->size());
    if (cpuOffset <= 0 ||
        selected != offsetInSplit(cpuOffset, split_->start, split_->size())) {
      return false;
    }
    if (!selected) {
      continue;
    }
    if (group.num_rows < 0 || std::cmp_greater(group.num_rows, remainingRows)) {
      return false;
    }
    remainingRows -= group.num_rows;
    for (const auto& chunk : group.columns) {
      const auto& column = chunk.meta_data;
      if (column.path_in_schema.empty()) {
        return false;
      }
      if (!readColumnSet_.contains(
              fileColumnName(column.path_in_schema.front()))) {
        continue;
      }
      if (column.total_uncompressed_size < 0 ||
          std::cmp_greater(column.total_uncompressed_size, remainingBytes)) {
        return false;
      }
      remainingBytes -= column.total_uncompressed_size;
    }
  }
  if (remainingRows == smallSplit_->maxRows) {
    return false;
  }

  // An Arrow schema stored in the file may change the types cuDF returns.
  if (cudfHiveConfig_->isUseArrowSchemaSession(session)) {
    for (const auto& keyValue : footer.key_value_metadata) {
      if (keyValue.key == "ARROW:schema") {
        return false;
      }
    }
  }

  // Every read column is a top-level column of the file that both readers
  // find and read alike. The cuDF reader finds a column by its name; the
  // Velox reader, unless use_column_names is set, by the position the table
  // schema gives it, so the two must name the same file column.
  const auto& root = footer.schema.front();
  std::vector<std::string> fileColumnNames;
  fileColumnNames.reserve(root.children_idx.size());
  for (const auto childIndex : root.children_idx) {
    if (childIndex < 0 ||
        static_cast<size_t>(childIndex) >= footer.schema.size()) {
      return false;
    }
    fileColumnNames.push_back(fileColumnName(footer.schema[childIndex].name));
  }
  const auto& dataColumns = tableHandle_->dataColumns();
  const bool byPosition = !config.useColumnNames(session);
  if (byPosition && !dataColumns) {
    return false;
  }
  for (const auto& name : readColumnNames_) {
    const auto first =
        std::find(fileColumnNames.begin(), fileColumnNames.end(), name);
    if (first == fileColumnNames.end() ||
        std::find(first + 1, fileColumnNames.end(), name) !=
            fileColumnNames.end()) {
      return false;
    }
    const auto fileIndex =
        static_cast<size_t>(std::distance(fileColumnNames.begin(), first));
    if (byPosition) {
      const auto tableIndex = dataColumns->getChildIdxIfExists(name);
      if (!tableIndex.has_value() || tableIndex.value() != fileIndex) {
        return false;
      }
    }
    if (!readersAgreeOnColumn(
            footer.schema[root.children_idx[fileIndex]], *columnType(name))) {
      return false;
    }
  }
  return true;
}

void CudfHiveDataSource::ensureCpuHiveDataSource() {
  if (!smallSplit_->source) {
    // Let Hive configure the native ParquetRowReader with the scan's
    // projection, pushed filters and partition keys, just as for a CPU scan.
    smallSplit_->source = std::make_unique<HiveDataSource>(
        smallSplit_->outputType,
        tableHandle_,
        smallSplit_->assignments,
        fileHandleFactory_,
        executor_,
        connectorQueryCtx_,
        std::make_shared<HiveConfig>(cudfHiveConfig_->config()));
  }
}

bool CudfHiveDataSource::startSmallSplit(
    const std::shared_ptr<ConnectorSplit>& split) {
  try {
    ensureCpuHiveDataSource();
    if (dynamic_cast<const HiveConnectorSplit*>(split.get())) {
      smallSplit_->source->addSplit(split);
    } else {
      // The native cuDF split has no Hive-specific extensions.
      auto builder = HiveConnectorSplitBuilder(split_->filePath)
                         .connectorId(split_->connectorId)
                         .fileFormat(split_->fileFormat)
                         .start(split_->start)
                         .length(split_->length)
                         .splitWeight(split_->splitWeight)
                         .cacheable(split_->cacheable);
      if (split_->properties) {
        builder.fileProperties(*split_->properties);
      }
      for (const auto& [name, value] : split_->partitionKeys) {
        builder.partitionKey(name, value);
      }
      for (const auto& [name, value] : split_->infoColumns) {
        builder.infoColumn(name, value);
      }
      smallSplit_->source->addSplit(builder.build());
    }
  } catch (const VeloxException& e) {
    // No rows have been returned. A reader that refuses this schema can
    // still fall back safely. I/O, memory and cancellation errors propagate.
    if (!isRefusalByCpuReader(e)) {
      throw;
    }
    smallSplit_->source.reset();
    ioStats_->addCounter("cudfScanCpuReadRefusedSplits", RuntimeCounter(1));
    return false;
  }
  smallSplit_->atEnd = false;
  ioStats_->addCounter("cudfScanCpuReadSplits", RuntimeCounter(1));
  return true;
}

std::optional<RowVectorPtr> CudfHiveDataSource::nextSmallSplit(
    velox::ContinueFuture& future) {
  auto& state = *smallSplit_;
  // Load lazy columns before advancing the host reader. Keep batches
  // across a blocked read and bound the rows retained for one conversion.
  constexpr vector_size_t kBatchRows = 131'072;
  constexpr int64_t kBatchBytes = 64LL << 20;
  int64_t batchRows = kBatchRows;
  if (const auto bytes = state.source->estimatedRowSize(); bytes > 0) {
    batchRows = std::min(batchRows, std::max<int64_t>(1, kBatchBytes / bytes));
  }
  while (!state.atEnd && state.numRows < batchRows) {
    auto next = state.source->next(batchRows - state.numRows, future);
    if (!next) {
      return std::nullopt;
    }
    if (!*next) {
      state.atEnd = true;
      break;
    }
    auto& rows = *next;
    if (rows->size() == 0) {
      continue;
    }
    for (auto& column : rows->children()) {
      column->loadedVector();
    }
    state.numRows += rows->size();
    state.batches.push_back(std::move(rows));
  }
  if (state.batches.empty()) {
    return nullptr;
  }
  const auto start = SteadyTime::now<std::chrono::nanoseconds>();
  ensureCudaContextForThread();
  const auto numRows = std::exchange(state.numRows, 0);
  RowVectorPtr rows;
  if (state.batches.size() == 1) {
    rows = std::move(state.batches.front());
  } else {
    rows = BaseVector::create<RowVector>(state.outputType, numRows, pool_);
    vector_size_t offset = 0;
    for (const auto& batch : state.batches) {
      rows->copy(batch.get(), offset, 0, batch->size());
      offset += batch->size();
    }
  }
  state.batches.clear();
  if (!partitionKeys_.empty()) {
    std::vector<VectorPtr> columns;
    for (const auto channel : state.outputChannels) {
      columns.push_back(rows->childAt(channel));
    }
    rows = std::make_shared<RowVector>(
        pool_, outputType_, nullptr, numRows, std::move(columns));
  }
  auto stream = cudfGlobalStreamPool().get_stream();
  const auto timestampType = cudfHiveConfig_->timestampTypeSession(
      connectorQueryCtx_->sessionProperties());
  const auto timeZone = optimizeQueryCtx_->queryConfig().get<std::string>(
      core::QueryConfig::kSessionTimezone);
  auto table = rows->childrenSize() == 0
      ? std::make_unique<cudf::table>()
      : with_arrow::toCudfTable(
            rows, pool_, stream, get_output_mr(), timeZone, timestampType.id());
  VELOX_CHECK_EQ(table->num_columns(), outputType_->size());
  for (cudf::size_type i = 0; i < table->num_columns(); ++i) {
    const auto& type = outputType_->childAt(i);
    const auto expected =
        type->isTimestamp() ? timestampType : veloxToCudfDataType(type);
    VELOX_CHECK(
        table->get_column(i).type() == expected,
        "Unexpected cuDF type for column {}",
        outputType_->nameOf(i));
  }
  ioStats_->addCounter(
      "cudfScanCpuReadConvertNanos",
      RuntimeCounter(
          SteadyTime::now<std::chrono::nanoseconds>() - start,
          RuntimeCounter::Unit::kNanos));
  completedRows_ += numRows;
  ioStats_->addCounter("cudfScanCpuReadRows", RuntimeCounter(numRows));
  ioStats_->addCounter("cudfScanCpuReadBatches", RuntimeCounter(1));
  return std::make_shared<CudfVector>(
      pool_, outputType_, numRows, std::move(table), stream);
}

} // namespace facebook::velox::cudf_velox::connector::hive
