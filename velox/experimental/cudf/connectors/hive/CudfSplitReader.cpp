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
#include "velox/experimental/cudf/connectors/hive/BufferedInputDataSource.h"
#include "velox/experimental/cudf/connectors/hive/CachingDataSource.h"
#include "velox/experimental/cudf/connectors/hive/CudfRowGroupPruning.h"
#include "velox/experimental/cudf/connectors/hive/CudfSplitReader.h"
#include "velox/experimental/cudf/connectors/hive/ParquetFooterCache.h"
#include "velox/experimental/cudf/connectors/hive/ParquetPageSplitter.h"
#include "velox/experimental/cudf/connectors/hive/TailCacheDataSource.h"
#include "velox/experimental/cudf/exec/GpuResources.h"

#include <cudf/detail/utilities/stream_pool.hpp>
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"

#include "velox/common/caching/AsyncDataCache.h"
#include "velox/common/caching/CacheTTLController.h"
#include "velox/common/file/FileSystems.h"
#include "velox/common/time/Timer.h"
#include "velox/connectors/common/BufferedInputBuilder.h"
#include "velox/connectors/hive/FileHandle.h"
#include "velox/connectors/hive/HiveConfig.h"
#include "velox/connectors/hive/HiveConnectorSplit.h"
#include "velox/connectors/hive/HiveDataSource.h"
#include "velox/connectors/hive/TableHandle.h"
#include "velox/functions/lib/string/StringImpl.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
#include "velox/type/tz/TimeZoneMap.h"
#ifdef VELOX_ENABLE_ABFS
#include "velox/connectors/hive/storage_adapters/abfs/AbfsUtil.h"
#endif

#include <cudf/ast/expressions.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/replace.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/experimental/hybrid_scan_multifile.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/io/text/byte_range_info.hpp>
#include <cudf/io/types.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/traits.hpp>

#include <cuda_runtime.h>
#include <nvtx3/nvtx3.hpp>

#include <folly/Conv.h>

#include <algorithm>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <system_error>
#include <tuple>
#include <utility>

namespace facebook::velox::cudf_velox::connector::hive {

using namespace facebook::velox::connector;
using namespace facebook::velox::connector::hive;

namespace {

// Checks whether the `path` uses an ABFS scheme
bool isAbfsPath([[maybe_unused]] const std::string_view path) {
#ifdef VELOX_ENABLE_ABFS
  return ::facebook::velox::filesystems::isAbfsFile(path);
#else
  return false;
#endif
}

// Rebuilds a struct/list column in-place after possibly transforming (e.g.,
// decimal-casting) its children.
template <typename TransformChildrenFn>
std::unique_ptr<cudf::column> rebuildWithTransformedChildren(
    std::unique_ptr<cudf::column> col,
    TransformChildrenFn&& transformFn) {
  auto const type = col->type();
  auto const size = col->size();
  auto const nullCount = col->null_count();
  auto contents = col->release();
  transformFn(contents.children);
  return std::make_unique<cudf::column>(
      type,
      size,
      std::move(*contents.data),
      std::move(*contents.null_mask),
      nullCount,
      std::move(contents.children));
}

// Packs a timestamp column into Velox's TIMESTAMP WITH TIME ZONE form,
// (UTC millis << 12) | zone key. Parquet instants are UTC, whose zone key is
// 0, so packing is a shift of the INT64 milliseconds. Nulls propagate.
std::unique_ptr<cudf::column> packAsUtcTimestampWithTimeZone(
    std::unique_ptr<cudf::column> col,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  VELOX_CHECK(
      cudf::is_timestamp(col->type()),
      "Expected a timestamp column to read as TIMESTAMP WITH TIME ZONE, got cuDF type id {}",
      static_cast<int32_t>(col->type().id()));
  VELOX_DCHECK_EQ(tz::getTimeZoneID("UTC"), 0);
  const cudf::data_type millisType{cudf::type_id::TIMESTAMP_MILLISECONDS};
  if (col->type() != millisType) {
    col = cudf::cast(col->view(), millisType, stream, mr);
  }
  const cudf::data_type int64Type{cudf::type_id::INT64};
  const auto shift =
      cudf::numeric_scalar<int32_t>(kMillisShift, true, stream, mr);
  return cudf::binary_operation(
      cudf::bit_cast(col->view(), int64Type),
      shift,
      cudf::binary_operator::SHIFT_LEFT,
      int64Type,
      stream,
      mr);
}

// Recursively converts a column to the physical form of its Velox type:
//  - Decimal: cast to the expected Velox storage type if it differs.
//  - TIMESTAMP WITH TIME ZONE: packed as UTC (see above).
//  - Struct/list: rebuilt in place with converted children.
std::unique_ptr<cudf::column> castColumnToVeloxType(
    std::unique_ptr<cudf::column> col,
    const TypePtr& veloxType,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  if (isTimestampWithTimeZoneType(veloxType)) {
    return packAsUtcTimestampWithTimeZone(std::move(col), stream, mr);
  }

  // Decimal type (base case)
  if (veloxType->isDecimal()) {
    auto const targetType = veloxToCudfDataType(veloxType);
    if (col->type() != targetType) {
      return cudf::cast(col->view(), targetType, stream, mr);
    }
    return col;
  }

  // Struct type
  if (veloxType->kind() == TypeKind::ROW) {
    auto const& rowType = veloxType->asRow();
    auto const numChildren = static_cast<size_t>(col->num_children());
    VELOX_CHECK_EQ(
        numChildren,
        rowType.size(),
        "Scanned STRUCT column has {} fields but the expected schema has {}.",
        numChildren,
        rowType.size());
    return rebuildWithTransformedChildren(std::move(col), [&](auto& children) {
      for (size_t i = 0; i < numChildren; ++i) {
        children[i] = castColumnToVeloxType(
            std::move(children[i]), rowType.childAt(i), stream, mr);
      }
    });
  }

  // List type
  if (veloxType->kind() == TypeKind::ARRAY) {
    // A LIST column stores [offsets, child]; only the child needs converting.
    VELOX_CHECK_EQ(
        col->num_children(),
        2,
        "LIST column must have exactly 2 children: [offsets, child]");
    return rebuildWithTransformedChildren(std::move(col), [&](auto& children) {
      auto const childIdx = cudf::lists_column_view::child_column_index;
      children[childIdx] = castColumnToVeloxType(
          std::move(children[childIdx]), veloxType->childAt(0), stream, mr);
    });
  }

  return col;
}

bool containsTimestampWithTimeZone(const TypePtr& type) {
  if (isTimestampWithTimeZoneType(type)) {
    return true;
  }
  for (size_t i = 0; i < type->size(); ++i) {
    if (containsTimestampWithTimeZone(type->childAt(i))) {
      return true;
    }
  }
  return false;
}

// Returns whether the Parquet schema subtree rooted at 'index' holds a
// timestamp that is not normalized to UTC.
bool containsLocalTimestamp(
    const cudf::io::parquet::FileMetaData& metadata,
    cudf::size_type index) {
  const auto& element = metadata.schema[index];
  if (element.logical_type.has_value() &&
      element.logical_type->timestamp_type.has_value() &&
      !element.logical_type->timestamp_type->isAdjustedToUTC) {
    return true;
  }
  return std::any_of(
      element.children_idx.begin(),
      element.children_idx.end(),
      [&](auto child) { return containsLocalTimestamp(metadata, child); });
}

} // namespace

std::unique_ptr<cudf::table> castColumnsToVeloxTypes(
    std::unique_ptr<cudf::table>&& table,
    std::span<const TypePtr> columnTypes,
    size_t numPrependedColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  VELOX_CHECK_EQ(
      numPrependedColumns + columnTypes.size(),
      table->view().num_columns(),
      "Read column types must match the cuDF table width");
  auto columns = table->release();
  for (size_t i = 0; i < columnTypes.size(); ++i) {
    const auto columnIndex = numPrependedColumns + i;
    columns[columnIndex] = castColumnToVeloxType(
        std::move(columns[columnIndex]), columnTypes[i], stream, mr);
  }
  return std::make_unique<cudf::table>(std::move(columns));
}

std::optional<cudf::type_id> constantTimestampType(
    const CudfHiveConfig& config,
    const config::ConfigBase* session) {
  const auto timestampType = config.timestampTypeSession(session).id();
  if (timestampType == cudf::type_id::TIMESTAMP_DAYS) {
    return std::nullopt;
  }
  return timestampType;
}

TypePtr resolveScanColumnType(
    const HiveTableHandle& tableHandle,
    const std::string& name,
    const RowTypePtr& outputType) {
  if (const auto& dataColumns = tableHandle.dataColumns();
      dataColumns != nullptr && dataColumns->containsChild(name)) {
    return dataColumns->findChild(name);
  }
  for (const auto& handle : tableHandle.hiveFilterColumnHandles()) {
    if (handle->name() == name) {
      return handle->dataType();
    }
  }
  if (outputType != nullptr && outputType->containsChild(name)) {
    return outputType->findChild(name);
  }
  VELOX_USER_FAIL(
      "Column '{}' of table {} is neither a data column nor described by a column handle. "
      "Partition and synthesized columns used only in filters are not supported by this cuDF reader.",
      name,
      tableHandle.tableName());
}

CudfSplitReader::CudfSplitReader(
    std::shared_ptr<CudfHiveConnectorSplit> split,
    std::shared_ptr<const HiveTableHandle> tableHandle,
    const RowTypePtr& outputType,
    const std::vector<std::string>& readColumnNames,
    FileHandleFactory* fileHandleFactory,
    folly::Executor* executor,
    const ConnectorQueryCtx* connectorQueryCtx,
    const std::shared_ptr<CudfHiveConfig>& cudfHiveConfig,
    const std::shared_ptr<io::IoStatistics>& ioStatistics,
    const std::shared_ptr<IoStats>& ioStats,
    const cudf::ast::expression* subfieldFilterAst)
    : NvtxHelper(
          nvtx3::rgb{80, 171, 241},
          std::nullopt,
          fmt::format("[split:{}]", split ? split->filePath : "unknown")),
      split_(std::move(split)),
      tableHandle_(std::move(tableHandle)),
      outputType_(outputType),
      readColumnNames_(readColumnNames),
      readColumnTypes_(outputType->children()),
      fileHandleFactory_(fileHandleFactory),
      executor_(executor),
      connectorQueryCtx_(connectorQueryCtx),
      ioStatistics_(ioStatistics),
      ioStats_(ioStats),
      cudfHiveConfig_(cudfHiveConfig),
      hiveConfig_(cudfHiveConfig_->config()),
      pool_(connectorQueryCtx->memoryPool()),
      baseReaderOpts_(pool_),
      subfieldFilterAst_(subfieldFilterAst),
      pushdownFilterExpr_(subfieldFilterAst) {
  VELOX_CHECK_GE(
      readColumnNames_.size(),
      readColumnTypes_.size(),
      "Read columns must include all output columns");
  if (readColumnNames_.size() > readColumnTypes_.size()) {
    // Filter-only columns are not in outputType. Resolve them through the
    // shared helper rather than dataColumns alone, because a partition column
    // that only appears in a filter (e.g. Delta's `WHERE part IS NULL`) is not
    // a data column; its type comes from the filter column handles.
    for (size_t i = readColumnTypes_.size(); i < readColumnNames_.size(); ++i) {
      readColumnTypes_.push_back(
          resolveScanColumnType(*tableHandle_, readColumnNames_[i]));
    }
  }
  VELOX_DCHECK_EQ(readColumnNames_.size(), readColumnTypes_.size());
  baseReaderOpts_.setDataIoStats(ioStatistics_);
  baseReaderOpts_.setMetadataIoStats(ioStatistics_);
  // Like FileConnectorUtil's configureReaderOptions(), keep a non-cacheable
  // split's data out of the AsyncDataCache.
  baseReaderOpts_.setCacheable(split_->cacheable);

  // The cuDF path doesn't use connector::hive::configureReaderOptions() to
  // apply configurations so load-quantum, max-coalesced-bytes and
  // max-coalesced-distance-bytes are applied here so a tuned load-quantum
  // reaches CachedBufferedInput.
  const auto* sessionProperties = connectorQueryCtx_->sessionProperties();
  baseReaderOpts_.setLoadQuantum(hiveConfig_.loadQuantum(sessionProperties));
  baseReaderOpts_.setMaxCoalesceBytes(
      hiveConfig_.maxCoalescedBytes(sessionProperties));
  baseReaderOpts_.setMaxCoalesceDistance(
      hiveConfig_.maxCoalescedDistanceBytes(sessionProperties));
  caseInsensitiveColumnNames_ =
      hiveConfig_.isFileColumnNamesReadAsLowerCase(sessionProperties);
}

CudfSplitReader::~CudfSplitReader() {
  // A split abandoned before it is read, e.g. when the task is cancelled while
  // the preloader prepares it, can still have reads in flight or queued.
  if (passState_ == nullptr) {
    return;
  }
  try {
    releaseCurrentPassData();
  } catch (const std::exception& e) {
    // The data of a failed read is being dropped anyway, so the failure must
    // not propagate out of the destructor.
    LOG(ERROR) << fmt::format(
        "Failed to discard the reads of an abandoned split. Path: {}. Error: {}.",
        split_ != nullptr ? split_->filePath : "unknown",
        e.what());
  }
}

void CudfSplitReader::prepareSplitInternal(
    dwio::common::RuntimeStats& /*runtimeStats*/) {
  // Read file metadata and cache schema information
  cacheSchemaFromMetadata();

  // No columns to read (e.g. `count(*)`): take the row count from the footer.
  noColumnsToRead_ = readColumnNames_.empty();
  if (noColumnsToRead_) {
    VELOX_CHECK_NULL(
        pushdownFilter(),
        "A footer-derived row count cannot honor a pushed-down filter");
    return;
  }

  createCudfReader();
}

void CudfSplitReader::cacheSchemaFromMetadata() {
  VELOX_CHECK_NOT_NULL(
      footer(), "Expected a parquet footer for the split's data file");
  const auto& meta = *footer_;
  VELOX_CHECK(not meta.schema.empty(), "Parquet footer schema is empty");
  VELOX_CHECK_GE(meta.num_rows, 0, "Parquet footer reports negative row count");
  std::tie(baseReadOffset_, splitRowCount_) = computeSplitRowRange();

  const auto& root = meta.schema.front();
  fileColumnNames_.clear();
  fileColumnNames_.reserve(root.children_idx.size());
  for (const auto childIdx : root.children_idx) {
    VELOX_CHECK_LT(
        childIdx,
        meta.schema.size(),
        "Parquet schema child index out of range");
    const auto& name = meta.schema[childIdx].name;
    fileColumnNames_.insert(
        caseInsensitiveColumnNames_
            ? ::facebook::velox::functions::stringImpl::utf8StrToLowerCopy(name)
            : name);
  }
}

namespace {
// The file offset of a row group, as cuDF's hybrid scan reader's
// `filter_row_groups_with_byte_range()` determines it.
int64_t rowGroupFileOffset(const cudf::io::parquet::RowGroup& rowGroup) {
  if (rowGroup.file_offset.has_value()) {
    return rowGroup.file_offset.value();
  }
  if (rowGroup.columns.front().file_offset != 0) {
    return rowGroup.columns.front().file_offset;
  }
  const auto& column = rowGroup.columns.front().meta_data;
  return column.dictionary_page_offset != 0
      ? std::min(column.dictionary_page_offset, column.data_page_offset)
      : column.data_page_offset;
}

// Patch 144: whether a row group of 'footer' starts in the byte range of
// 'split', the test of cuDF's filter_row_groups_with_byte_range() (and of
// computeSplitRowRange()): when none does, the cuDF reader would select no
// row group. A row group the footer does not locate counts as inside, so
// that the reader decides about it as before.
bool anyRowGroupStartsInSplit(
    const cudf::io::parquet::FileMetaData& footer,
    const CudfHiveConnectorSplit& split) {
  return std::ranges::any_of(footer.row_groups, [&](const auto& rowGroup) {
    if (rowGroup.columns.empty() && !rowGroup.file_offset.has_value()) {
      return true;
    }
    const auto offset = rowGroupFileOffset(rowGroup);
    return !std::cmp_less(offset, split.start) &&
        offset - split.start < split.size();
  });
}
} // namespace

std::size_t CudfSplitReader::estimatedChunkBytes() const {
  if (footer_ == nullptr || split_ == nullptr) {
    return 0;
  }
  std::size_t bytes = 0;
  const auto& rowGroups = footer_->row_groups;
  for (size_t i = 0; i < rowGroups.size(); ++i) {
    const auto& rowGroup = rowGroups[i];
    if (rowGroup.columns.empty()) {
      continue;
    }
    const auto offset = rowGroupFileOffset(rowGroup);
    if (std::cmp_less(offset, split_->start) ||
        offset - split_->start >= split_->size()) {
      continue;
    }
    if (hostKeptRowGroups_.has_value() && !hostKeptRowGroups_->empty() &&
        !std::ranges::binary_search(
            hostKeptRowGroups_->front(),
            static_cast<cudf::size_type>(i))) {
      continue;
    }
    if (keySketchRulesOut(static_cast<cudf::size_type>(i))) {
      continue;
    }
    bytes += static_cast<std::size_t>(std::max<int64_t>(
        0, static_cast<int64_t>(rowGroup.total_byte_size)));
  }
  if (effectiveChunkReadLimit() > 0) {
    bytes = std::min<std::size_t>(bytes, effectiveChunkReadLimit());
  }
  return bytes;
}

std::size_t CudfSplitReader::estimatedDecodedBytesPerRow() const {
  std::size_t bytes = 0;
  for (const auto& type : readColumnTypes_) {
    if (type == nullptr) {
      continue;
    }
    switch (type->kind()) {
      case TypeKind::BOOLEAN:
      case TypeKind::TINYINT:
        bytes += 1;
        break;
      case TypeKind::SMALLINT:
        bytes += 2;
        break;
      case TypeKind::INTEGER:
      case TypeKind::REAL:
        bytes += 4;
        break;
      case TypeKind::BIGINT:
      case TypeKind::DOUBLE:
        bytes += 8;
        break;
      case TypeKind::TIMESTAMP:
      case TypeKind::HUGEINT:
        bytes += 16;
        break;
      case TypeKind::VARCHAR:
      case TypeKind::VARBINARY:
        // Patch 99-scan: 256, was 48. The telemetry table's RLE_DICTIONARY
        // string columns decode to ~500 B/row (set_description: 4,972,009,215
        // bytes for one file's 8.6M rows) while the footer counts them as
        // dictionary plus indices, so with 48 B a two-column read of an
        // 8.6M-row split was estimated at 843 MB, under the 1 GiB chunking
        // threshold, and the first read of the column in the process (nothing
        // learned yet) decoded the whole 4.97 GB column at once. With 256 B a
        // single string column of 4.2M rows or more is chunked on its first
        // read; smaller splits are covered by cudf.scan_string_chunk_min_rows.
        bytes += 256;
        break;
      default:
        bytes += 64;
        break;
    }
    // The null mask.
    bytes += 1;
  }
  return bytes;
}

bool CudfSplitReader::readsStringColumn() const {
  return std::ranges::any_of(readColumnTypes_, [](const TypePtr& type) {
    return type != nullptr &&
        (type->kind() == TypeKind::VARCHAR ||
         type->kind() == TypeKind::VARBINARY);
  });
}

CudfSplitReader::RowGroupIndices CudfSplitReader::splitRowGroupIndices(
    const cudf::io::parquet::FileMetaData& footer) const {
  RowGroupIndices indices;
  if (split_ == nullptr) {
    return indices;
  }
  const auto& rowGroups = footer.row_groups;
  for (size_t i = 0; i < rowGroups.size(); ++i) {
    const auto& rowGroup = rowGroups[i];
    if (rowGroup.columns.empty()) {
      continue;
    }
    const auto offset = rowGroupFileOffset(rowGroup);
    if (std::cmp_less(offset, split_->start) ||
        offset - split_->start >= split_->size()) {
      continue;
    }
    if (hostKeptRowGroups_.has_value() && !hostKeptRowGroups_->empty() &&
        !std::ranges::binary_search(
            hostKeptRowGroups_->front(),
            static_cast<cudf::size_type>(i))) {
      continue;
    }
    if (keySketchRulesOut(static_cast<cudf::size_type>(i))) {
      continue;
    }
    indices.push_back(static_cast<cudf::size_type>(i));
  }
  return indices;
}

std::string CudfSplitReader::pageGranularity() const {
  if (footer_ == nullptr || split_ == nullptr) {
    return "unknown (no footer)";
  }
  return describePageGranularity(
      *footer_,
      splitRowGroupIndices(*footer_),
      readColumnNames_,
      caseInsensitiveColumnNames_);
}

std::string describePageGranularity(
    const cudf::io::parquet::FileMetaData& footer,
    const std::vector<cudf::size_type>& rowGroups,
    const std::vector<std::string>& columnNames,
    bool caseInsensitiveColumnNames) {
  namespace pq = cudf::io::parquet;
  const auto fileName = [&](const std::string& name) {
    return caseInsensitiveColumnNames
        ? ::facebook::velox::functions::stringImpl::utf8StrToLowerCopy(name)
        : name;
  };
  std::string out;
  for (const auto& columnName : columnNames) {
    const auto wanted = fileName(columnName);
    bool found = false;
    bool encodingStats = false;
    bool sizeStats = false;
    int64_t maxRows = 0; // rows of the largest row group read
    int64_t maxPages = 0; // data pages of the chunk with the most
    int64_t maxValuesPerPage = 0; // over the chunks, rounded up
    int64_t dataPages = 0;
    int64_t dictionaryPages = 0; // data pages that are dictionary-encoded
    int64_t unencodedBytes = 0; // decoded string bytes, when recorded
    for (const auto rg : rowGroups) {
      if (rg < 0 || static_cast<size_t>(rg) >= footer.row_groups.size()) {
        continue;
      }
      const auto& rowGroup = footer.row_groups[rg];
      for (const auto& chunk : rowGroup.columns) {
        const auto& path = chunk.meta_data.path_in_schema;
        if (path.size() != 1 || fileName(path[0]) != wanted) {
          continue;
        }
        found = true;
        maxRows = std::max(maxRows, rowGroup.num_rows);
        const auto& meta = chunk.meta_data;
        if (meta.encoding_stats.has_value()) {
          encodingStats = true;
          int64_t pages = 0;
          int64_t dictionary = 0;
          for (const auto& stat : *meta.encoding_stats) {
            if (stat.page_type != pq::PageType::DATA_PAGE &&
                stat.page_type != pq::PageType::DATA_PAGE_V2) {
              continue;
            }
            pages += stat.count;
            if (stat.encoding == pq::Encoding::RLE_DICTIONARY ||
                stat.encoding == pq::Encoding::PLAIN_DICTIONARY) {
              dictionary += stat.count;
            }
          }
          dataPages += pages;
          dictionaryPages += dictionary;
          maxPages = std::max(maxPages, pages);
          if (pages > 0) {
            maxValuesPerPage = std::max(
                maxValuesPerPage, (meta.num_values + pages - 1) / pages);
          }
        }
        if (meta.size_statistics.has_value() &&
            meta.size_statistics->unencoded_byte_array_data_bytes
                .has_value()) {
          sizeStats = true;
          unencodedBytes +=
              *meta.size_statistics->unencoded_byte_array_data_bytes;
        }
        break;
      }
    }
    if (!out.empty()) {
      out += "; ";
    }
    out += columnName + ": ";
    if (!found) {
      out += "not in the footer";
      continue;
    }
    if (encodingStats) {
      out += fmt::format(
          "up to {} values per data page, {} data pages per row group of up "
          "to {} rows, {}",
          maxValuesPerPage,
          maxPages,
          maxRows,
          dataPages > 0 && dictionaryPages == dataPages
              ? "dictionary-encoded"
              : (dictionaryPages > 0 ? "partly dictionary-encoded"
                                     : "not dictionary-encoded"));
    } else {
      out += fmt::format(
          "no encoding stats in the footer, row groups of up to {} rows",
          maxRows);
    }
    out += sizeStats
        ? fmt::format(
              ", {} unencoded string bytes in the size statistics",
              unencodedBytes)
        : std::string(", no size statistics");
  }
  return out.empty() ? std::string("no read columns") : out;
}

void CudfSplitReader::setSplitReadLimits(
    std::size_t chunkBytes,
    std::size_t passBytes) {
  splitChunkReadLimit_ = chunkBytes;
  splitPassReadLimit_ = passBytes;
}

std::size_t CudfSplitReader::estimatedChunkRows() const {
  if (footer_ == nullptr || split_ == nullptr) {
    return 0;
  }
  std::size_t rows = 0;
  const auto& rowGroups = footer_->row_groups;
  for (size_t i = 0; i < rowGroups.size(); ++i) {
    const auto& rowGroup = rowGroups[i];
    if (rowGroup.columns.empty()) {
      continue;
    }
    const auto offset = rowGroupFileOffset(rowGroup);
    if (std::cmp_less(offset, split_->start) ||
        offset - split_->start >= split_->size()) {
      continue;
    }
    if (hostKeptRowGroups_.has_value() && !hostKeptRowGroups_->empty() &&
        !std::ranges::binary_search(
            hostKeptRowGroups_->front(),
            static_cast<cudf::size_type>(i))) {
      continue;
    }
    if (keySketchRulesOut(static_cast<cudf::size_type>(i))) {
      continue;
    }
    rows += static_cast<std::size_t>(
        std::max<int64_t>(0, static_cast<int64_t>(rowGroup.num_rows)));
  }
  return rows;
}

std::pair<std::size_t, std::size_t> CudfSplitReader::computeSplitRowRange()
    const {
  // Note: This function implements the same logic as cuDF's hybrid scan
  // reader's `filter_row_groups_with_byte_range()` API
  const auto rowGroupOffset = [](const auto& rowGroup) {
    return rowGroupFileOffset(rowGroup);
  };

  std::size_t startRow{0};
  std::size_t numRows{0};
  for (const auto& rowGroup : footer_->row_groups) {
    VELOX_CHECK(
        not rowGroup.columns.empty(),
        "Parquet footer reports a row group with no column chunks");
    const auto offset = rowGroupOffset(rowGroup);
    if (std::cmp_less(offset, split_->start)) {
      startRow += rowGroup.num_rows;
    } else if (offset - split_->start < split_->size()) {
      numRows += rowGroup.num_rows;
    }
  }
  return {startRow, numRows};
}

void CudfSplitReader::setPushdownFilter(const cudf::ast::expression* filter) {
  VELOX_CHECK_NOT_NULL(filter);
  pushdownFilterExpr_ = filter;
  hasSplitSpecificPushdownFilter_ = true;
}

void CudfSplitReader::prepareSplit(dwio::common::RuntimeStats& runtimeStats) {
  stream_ = cudfGlobalStreamPool().get_stream();
  footer();
  if (emptySplit_) {
    return;
  }
  prepareSplitInternal(runtimeStats);

  // Update runtime stats.
  if (isSplitSkipped()) {
    runtimeStats.skippedSplits++;
    // An unbounded length means the whole file, whose size the split does not
    // carry, so it contributes no byte count.
    if (split_->length != std::numeric_limits<uint64_t>::max()) {
      runtimeStats.skippedSplitBytes += static_cast<int64_t>(split_->length);
    }
  } else {
    runtimeStats.processedSplits++;
  }
}

std::optional<CudfSplitReader::TableChunk> CudfSplitReader::next(
    uint64_t /*size*/) {
  VELOX_NVTX_OPERATOR_FUNC_RANGE();

  // Record start time before reading chunk
  auto startTimeUs = SteadyTime::now<std::chrono::microseconds>();

  auto chunkOpt = readNextChunk();
  if (!chunkOpt.has_value()) {
    return std::nullopt;
  }

  // Timed on the calling thread. A host function queued on the stream would
  // also count the tail of the device work, but cudaLaunchHostFunc takes the
  // CUDA driver's lock exclusively and holds the stream back until the
  // driver's callback thread has run it.
  if (ioStatistics_ != nullptr) {
    const auto elapsedUs =
        SteadyTime::now<std::chrono::microseconds>() - startTimeUs;
    ioStatistics_->incTotalScanTimeNs(elapsedUs * 1'000);
  }

  return chunkOpt;
}

void CudfSplitReader::setConnectorQueryCtx(
    const ConnectorQueryCtx* connectorQueryCtx) {
  VELOX_CHECK_NOT_NULL(connectorQueryCtx);
  // A preloaded split can be adopted by a driver with a different memory pool.
  // Only the context pointer changes; 'pool_' and its buffers stay with the
  // pool that allocated them.
  connectorQueryCtx_ = connectorQueryCtx;
}

std::optional<CudfSplitReader::TableChunk> CudfSplitReader::readNextChunk() {
  if (nothingToRead_) {
    // No cuDF reader and no row group passes exist for this split.
    return std::nullopt;
  }
  if (filterFirstActive_) {
    return readNextChunkFilterFirst();
  }
  if (noColumnsToRead_) {
    // A Velox vector holds at most `vector_size_t` rows, so the footer row
    // count of a larger split is returned over several tables.
    const auto numRows = std::min<std::size_t>(
        splitRowCount_,
        static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max()));
    if (numRows == 0) {
      return std::nullopt;
    }
    splitRowCount_ -= numRows;
    return TableChunk{
        std::make_unique<cudf::table>(
            std::vector<std::unique_ptr<cudf::column>>{}),
        static_cast<vector_size_t>(numRows)};
  }

  VELOX_CHECK_NOT_NULL(splitReader_, "cuDF parquet reader not present");
  VELOX_CHECK_NOT_NULL(passState_, "Row group pass state not present");

  auto outputMr = determineCudfMemoryResource();

  if (passState_->currentPass >= passState_->passes.size()) {
    return std::nullopt;
  }

  if (not passState_->isChunkingSetup) {
    setupChunkingForCurrentPass(outputMr);
    VELOX_CHECK(
        splitReader_->has_next_table_chunk(),
        "cuDF row group pass did not produce a table chunk");
  }

  auto tableWithMetadata = splitReader_->materialize_all_columns_chunk();

  // This was the last chunk of the pass. Drop its fetch buffers and begin
  // I/O for the next pass while the caller consumes this table.
  if (not splitReader_->has_next_table_chunk()) {
    releaseCurrentPassData();
    passState_->isChunkingSetup = false;
    ++passState_->currentPass;
    if (passState_->currentPass < passState_->passes.size()) {
      startColumnChunkFetch();
    } else {
      passState_->passes.clear();
    }
  }

  auto table = castColumnsToVeloxTypes(
      std::move(tableWithMetadata.tbl),
      readColumnTypes_,
      prependRowIndex_ ? 1 : 0,
      stream_,
      outputMr);
  const auto numRows = table->num_rows();
  return TableChunk{std::move(table), numRows};
}

void CudfSplitReader::startColumnChunkFetch() {
  // Return if there's no passes or if the fetch is already started or if
  // the chunking is already setup.
  if (passState_ == nullptr or
      passState_->currentPass >= passState_->passes.size() or
      passState_->fetch.pending.valid() or passState_->isChunkingSetup) {
    return;
  }

  const auto& rowGroupIndices = passState_->passes[passState_->currentPass];

  // Byte ranges are flattened across sources; the source index map is only
  // needed once a reader spans multiple data sources.
  const auto columnChunkByteRanges =
      splitReader_
          ->all_column_chunks_byte_ranges(rowGroupIndices, readerOptions_)
          .first;

  nvtxRangePush("startColumnChunkFetch");
  passState_->fetch = fetchByteRangesAsync(
      dataSource_,
      columnChunkByteRanges,
      serializeIoRequests_,
      stream_,
      {get_temp_mr(), get_temp_mr()});
  nvtxRangePop();
}

void CudfSplitReader::setupChunkingForCurrentPass(
    rmm::device_async_resource_ref mr) {
  // No-op when the fetch was already started while preparing the split.
  startColumnChunkFetch();

  // Wait for all reads of the pass to complete.
  passState_->fetch.wait();

  splitReader_->setup_chunking_for_all_columns(
      effectiveChunkReadLimit(),
      effectivePassReadLimit(),
      passState_->passes[passState_->currentPass],
      passState_->fetch.data,
      readerOptions_,
      stream_,
      mr);

  passState_->isChunkingSetup = true;
}

void CudfSplitReader::releaseCurrentPassData() {
  // Queued or active reads can still write into the buffers being released.
  passState_->fetch.wait();
  passState_->fetch = {};
}

bool CudfSplitReader::exhausted() const {
  if (emptySplit_ || nothingToRead_) {
    return true;
  }
  if (filterFirstActive_) {
    return false;
  }
  if (noColumnsToRead_) {
    return splitRowCount_ == 0;
  }
  return passState_ != nullptr &&
      passState_->currentPass >= passState_->passes.size();
}

void CudfSplitReader::adoptCurrentThreadStream() {
  // Patch 144: a split without a cuDF reader queued nothing on its stream and
  // never will, so there is no order to carry over to another stream (joining
  // two streams costs a CUDA event per split).
  if (emptySplit_ || nothingToRead_) {
    return;
  }
  if ((passState_ != nullptr && passState_->fetch.pending.valid()) ||
      payloadFetch_.pending.valid()) {
    return;
  }
  const auto next = cudf_velox::cudfGlobalStreamPool().get_stream();
  if (next.get() == stream_.get()) {
    return;
  }
  const std::vector<cuda::stream_ref> previous{stream_};
  cudf::detail::join_streams(previous, next);
  // Patch 127 (R11): the fetched byte ranges were allocated on the previous
  // stream and would be freed on it, which orders their free behind nothing
  // this thread's reads enqueue; freed on the stream that reads them, in its
  // order, they are safe without any fence (as Patch 94 did for the
  // vectors). No fetch is in flight here, so nothing else holds the buffers'
  // stream. Today's one caller adopts before the first next(), when the
  // buffers are either not allocated yet or still being fetched (the early
  // return above), so this rebinds nothing until a caller adopts a reader
  // after its fetch was waited for.
  if (passState_ != nullptr) {
    for (auto& buffer : passState_->fetch.buffers) {
      buffer.set_stream(next);
    }
  }
  for (auto& buffer : payloadFetch_.buffers) {
    buffer.set_stream(next);
  }
  stream_ = next;
}

void CudfSplitReader::skipSplit() {
  if (passState_ == nullptr) {
    return;
  }
  releaseCurrentPassData();
  passState_->isChunkingSetup = false;
  passState_->passes.clear();
  passState_->currentPass = 0;
  splitRowCount_ = 0;
}

void CudfSplitReader::resetSplit() {
  if (passState_ != nullptr) {
    releaseCurrentPassData();
  }
  resetFilterFirstSplitState();
  splitReader_.reset();
  passState_.reset();
  dataSource_.reset();
  footer_.reset();
  pushdownFilterExpr_ = subfieldFilterAst_;
  hasSplitSpecificPushdownFilter_ = false;
  emptySplit_ = false;
  nothingToRead_ = false;
  keySketchAsked_ = false;
  keySketchTested_ = false;
  keySketchRuledOut_.clear();
  keySketchMisses_.clear();
  keySketchApplied_ = false;
  footerCacheStats_ = {};
  splitChunkReadLimit_ = 0;
  splitPassReadLimit_ = 0;
  fileColumnNames_.clear();
  baseReadOffset_ = 0;
  splitRowCount_ = 0;
  readAllFileColumns_ = false;
  noColumnsToRead_ = false;
}

cudf::ast::expression const* CudfSplitReader::pushdownFilter() const {
  return pushdownFilterExpr_;
}

// Patch 81 -------------------------------------------------------------------

void CudfSplitReader::setFilterFirst(
    std::vector<std::string> filterColumns,
    RowMaskFn fn) {
  VELOX_CHECK(!filterColumns.empty());
  VELOX_CHECK_NOT_NULL(fn);
  filterColumnNames_ = std::move(filterColumns);
  rowMaskFn_ = std::move(fn);
  filterColumnPositions_.clear();
  payloadColumnPositions_.clear();
  for (size_t i = 0; i < readColumnNames_.size(); ++i) {
    const bool isFilterColumn = std::find(
                                    filterColumnNames_.begin(),
                                    filterColumnNames_.end(),
                                    readColumnNames_[i]) !=
        filterColumnNames_.end();
    (isFilterColumn ? filterColumnPositions_ : payloadColumnPositions_)
        .push_back(static_cast<cudf::size_type>(i));
  }
  VELOX_CHECK_EQ(
      filterColumnPositions_.size(),
      filterColumnNames_.size(),
      "filter-first scan: every filter column must be a read column");
  filterFirst_ = !payloadColumnPositions_.empty();
}

void CudfSplitReader::resetFilterFirstSplitState() {
  if (payloadFetch_.pending.valid()) {
    payloadFetch_.wait();
  }
  payloadFetch_ = {};
  rowMask_.reset();
  survivingFilterRows_.reset();
  survivingOffset_ = 0;
  filterPassDone_ = false;
  payloadSetup_ = false;
  noSurvivors_ = false;
  filterFirstActive_ = false;
  pageIndexesSetUp_ = false;
  filterFirstRowGroups_.clear();
}

namespace {
// The hybrid scan reader returns byte ranges alone or paired with a source
// map, depending on the entry point and the libcudf version.
template <typename T>
auto& byteRangesOf(T& ranges) {
  if constexpr (requires { ranges.first; }) {
    return ranges.first;
  } else {
    return ranges;
  }
}

// Patch 126: the filter columns of 'chunk' in the order of 'filterColumnNames'
// (the order setFilterFirst() took, which the RowMaskFn and the payload
// assembly through filterColumnPositions_ expect). The hybrid scan reader
// materializes the filter columns in the iteration order of the
// std::unordered_set it collects the filter expression's column names into
// (names_from_expression), not in the order of the column selection, so a
// filter over two or more columns can come back permuted; a single filter
// column cannot. The chunk's metadata names its columns.
std::unique_ptr<cudf::table> orderFilterColumns(
    cudf::io::table_with_metadata chunk,
    const std::vector<std::string>& filterColumnNames,
    bool caseInsensitiveColumnNames) {
  auto columns = chunk.tbl->release();
  const auto& schemaInfo = chunk.metadata.schema_info;
  VELOX_CHECK_EQ(
      columns.size(),
      filterColumnNames.size(),
      "filter-first scan: the reader returned an unexpected number of filter "
      "columns");
  VELOX_CHECK_EQ(
      schemaInfo.size(),
      columns.size(),
      "filter-first scan: the chunk metadata names an unexpected number of "
      "columns");
  const auto normalize = [&](const std::string& name) {
    return caseInsensitiveColumnNames
        ? ::facebook::velox::functions::stringImpl::utf8StrToLowerCopy(name)
        : name;
  };
  std::vector<std::unique_ptr<cudf::column>> ordered;
  ordered.reserve(columns.size());
  for (const auto& name : filterColumnNames) {
    const auto wanted = normalize(name);
    std::size_t found = columns.size();
    for (std::size_t i = 0; i < columns.size(); ++i) {
      if (columns[i] != nullptr && normalize(schemaInfo[i].name) == wanted) {
        found = i;
        break;
      }
    }
    VELOX_CHECK_LT(
        found,
        columns.size(),
        "filter-first scan: the reader returned no column for the filter "
        "column {}",
        name);
    ordered.push_back(std::move(columns[found]));
  }
  return std::make_unique<cudf::table>(std::move(ordered));
}
} // namespace

void CudfSplitReader::runFilterPass() {
  VELOX_NVTX_OPERATOR_FUNC_RANGE();
  filterPassDone_ = true;
  ++filterFirstStats_.splits;
  const cudf::host_span<std::vector<cudf::size_type> const> rowGroups(
      filterFirstRowGroups_);
  auto ranges =
      splitReader_->filter_column_chunks_byte_ranges(rowGroups, readerOptions_);
  auto fetch = fetchByteRangesAsync(
      dataSource_,
      byteRangesOf(ranges),
      serializeIoRequests_,
      stream_,
      {get_temp_mr(), get_temp_mr()});
  fetch.wait();
  rowMask_ =
      splitReader_->build_all_true_row_mask(rowGroups, stream_, get_temp_mr());
  cudf::mutable_column_view maskView = rowMask_->mutable_view();
  splitReader_->setup_chunking_for_filter_columns(
      effectiveChunkReadLimit(),
      effectivePassReadLimit(),
      rowGroups,
      rowMask_->view(),
      cudf::io::parquet::experimental::use_data_page_mask::NO,
      fetch.data,
      readerOptions_,
      stream_,
      get_temp_mr());
  std::vector<std::unique_ptr<cudf::table>> survivors;
  std::unique_ptr<cudf::table> empty;
  cudf::size_type offset = 0;
  while (splitReader_->has_next_table_chunk()) {
    auto chunk = orderFilterColumns(
        splitReader_->materialize_filter_columns_chunk(maskView),
        filterColumnNames_,
        caseInsensitiveColumnNames_);
    const auto rows = chunk->num_rows();
    VELOX_CHECK_LE(
        offset + rows,
        rowMask_->size(),
        "filter-first scan: the filter chunks exceed the row mask");
    if (rows == 0) {
      continue;
    }
    if (empty == nullptr) {
      // Keeps the column types for the no-survivor case: a copy of zero rows.
      empty = std::make_unique<cudf::table>(
          cudf::slice(chunk->view(), {0, 0}, stream_)[0],
          stream_,
          get_output_mr());
    }
    auto keep = rowMaskFn_(chunk->view(), stream_);
    VELOX_CHECK_NOT_NULL(keep);
    VELOX_CHECK_EQ(keep->size(), rows);
    VELOX_CHECK(
        keep->type().id() == cudf::type_id::BOOL8,
        "filter-first scan: the remaining filter must give a boolean");
    if (keep->null_count() > 0) {
      cudf::numeric_scalar<bool> falseValue(false, true, stream_, get_temp_mr());
      keep = cudf::replace_nulls(
          keep->view(), falseValue, stream_, get_temp_mr());
    }
    cudf::copy_range_in_place(
        keep->view(),
        maskView,
        0,
        rows,
        offset,
        stream_,
        {get_temp_mr(), get_temp_mr()});
    auto kept = cudf::apply_boolean_mask(
        chunk->view(), keep->view(), stream_, get_output_mr());
    filterFirstStats_.rowsIn += rows;
    filterFirstStats_.rowsOut += kept->num_rows();
    if (kept->num_rows() > 0) {
      survivors.push_back(std::move(kept));
    }
    offset += rows;
  }
  // The filter columns' device data can go; the mask and survivors stay.
  stream_.sync();
  if (survivors.empty()) {
    noSurvivors_ = true;
    survivingFilterRows_ = std::move(empty);
    return;
  }
  if (survivors.size() == 1) {
    survivingFilterRows_ = std::move(survivors.front());
  } else {
    std::vector<cudf::table_view> views;
    views.reserve(survivors.size());
    for (const auto& table : survivors) {
      views.push_back(table->view());
    }
    survivingFilterRows_ = cudf::concatenate(views, stream_, get_output_mr());
    stream_.sync();
  }
}

void CudfSplitReader::setupPayloadPass() {
  VELOX_NVTX_OPERATOR_FUNC_RANGE();
  payloadSetup_ = true;
  const cudf::host_span<std::vector<cudf::size_type> const> rowGroups(
      filterFirstRowGroups_);
  if (pageIndexesSetUp_) {
    // Only the pages that hold surviving rows are read.
    auto ranges = splitReader_->payload_pages_byte_ranges(
        rowGroups, rowMask_->view(), readerOptions_, stream_);
    filterFirstStats_.payloadRanges +=
        static_cast<int64_t>(byteRangesOf(ranges).size());
    payloadFetch_ = fetchByteRangesAsync(
        dataSource_,
        byteRangesOf(ranges),
        serializeIoRequests_,
        stream_,
        {get_temp_mr(), get_temp_mr()});
    payloadFetch_.wait();
    splitReader_->setup_chunking_for_payload_columns(
        effectiveChunkReadLimit(),
        effectivePassReadLimit(),
        rowGroups,
        rowMask_->view(),
        payloadFetch_.data,
        readerOptions_,
        stream_,
        get_output_mr());
    return;
  }
  // No page index in the file: the payload column chunks are read whole and
  // the row mask is applied while they are decoded.
  auto ranges = splitReader_->payload_column_chunks_byte_ranges(
      rowGroups, readerOptions_);
  filterFirstStats_.payloadRanges +=
      static_cast<int64_t>(byteRangesOf(ranges).size());
  payloadFetch_ = fetchByteRangesAsync(
      dataSource_,
      byteRangesOf(ranges),
      serializeIoRequests_,
      stream_,
      {get_temp_mr(), get_temp_mr()});
  payloadFetch_.wait();
  splitReader_->setup_chunking_for_payload_columns(
      effectiveChunkReadLimit(),
      effectivePassReadLimit(),
      rowGroups,
      rowMask_->view(),
      cudf::io::parquet::experimental::use_data_page_mask::NO,
      payloadFetch_.data,
      readerOptions_,
      stream_,
      get_output_mr());
}

std::optional<CudfSplitReader::TableChunk>
CudfSplitReader::readNextChunkFilterFirst() {
  if (noSurvivors_ && filterPassDone_) {
    return std::nullopt;
  }
  if (!filterPassDone_) {
    if (noSurvivors_) {
      // No row group to read.
      filterPassDone_ = true;
      return std::nullopt;
    }
    runFilterPass();
    if (noSurvivors_) {
      return std::nullopt;
    }
  }
  if (!payloadSetup_) {
    setupPayloadPass();
  }
  if (!splitReader_->has_next_table_chunk()) {
    return std::nullopt;
  }
  auto payload =
      splitReader_->materialize_payload_columns_chunk(rowMask_->view()).tbl;
  const auto rows = payload->num_rows();
  VELOX_CHECK_EQ(
      static_cast<size_t>(payload->num_columns()),
      payloadColumnPositions_.size(),
      "filter-first scan: unexpected payload column count");
  VELOX_CHECK_LE(
      survivingOffset_ + rows,
      survivingFilterRows_->num_rows(),
      "filter-first scan: more payload rows than surviving filter rows");
  // The filter columns of these rows, copied out of the surviving rows.
  const auto filterSlice = cudf::slice(
      survivingFilterRows_->view(),
      {survivingOffset_, survivingOffset_ + rows},
      stream_)[0];
  survivingOffset_ += rows;
  auto payloadColumns = payload->release();
  std::vector<std::unique_ptr<cudf::column>> columns(readColumnNames_.size());
  for (size_t i = 0; i < filterColumnPositions_.size(); ++i) {
    columns[filterColumnPositions_[i]] = std::make_unique<cudf::column>(
        filterSlice.column(static_cast<cudf::size_type>(i)),
        stream_,
        get_output_mr());
  }
  for (size_t i = 0; i < payloadColumnPositions_.size(); ++i) {
    columns[payloadColumnPositions_[i]] = std::move(payloadColumns[i]);
  }
  if (!splitReader_->has_next_table_chunk()) {
    // Last chunk: the payload pages can go.
    payloadFetch_.wait();
    payloadFetch_ = {};
  }
  auto table = castColumnsToVeloxTypes(
      std::make_unique<cudf::table>(std::move(columns)),
      readColumnTypes_,
      0,
      stream_,
      get_output_mr());
  const auto numRows = table->num_rows();
  if (numRows == 0) {
    return readNextChunkFilterFirst();
  }
  return TableChunk{std::move(table), numRows};
}

const cudf::ast::expression* CudfSplitReader::subfieldFilterAst() const {
  return subfieldFilterAst_;
}

bool CudfSplitReader::isSplitSkipped() const {
  return false;
}

bool CudfSplitReader::hasSplitSpecificPushdownFilter() const {
  return hasSplitSpecificPushdownFilter_;
}

namespace {

// Names the split's file for cuDF, with its size when the split carries one,
// so that a remote open skips the request for the size. The scheme is
// normalized for KvikIO, which accepts s3:// but not the s3a:// and s3n://
// forms Hive catalogs use; the split itself keeps the original path.
cudf::io::source_info makeSourceInfo(const CudfHiveConnectorSplit& split) {
  cudf::io::filepath_source source{.path = normalizeKvikioUri(split.filePath)};
  if (const auto fileSize = split.fileSize()) {
    source.size = static_cast<std::size_t>(*fileSize);
  }
  return cudf::io::source_info{
      std::vector<cudf::io::filepath_source>{std::move(source)}};
}

// The modification time the split carries, from its properties or else from
// the $file_modified_time info column Presto fills. With the path and the
// size it keys the Parquet tail cache, so that a rewritten file is a new
// entry; absent, the key is the path and the size alone.
std::optional<int64_t> fileModificationTime(
    const CudfHiveConnectorSplit& split) {
  if (split.properties.has_value() &&
      split.properties->modificationTime.has_value()) {
    return split.properties->modificationTime;
  }
  if (const auto it = split.infoColumns.find("$file_modified_time");
      it != split.infoColumns.end()) {
    if (const auto parsed = folly::tryTo<int64_t>(it->second);
        parsed.hasValue()) {
      return parsed.value();
    }
  }
  return std::nullopt;
}

// Patch 144: the version of the split's file its footer is cached under, or
// nullopt when the split does not carry the file size (a file rewritten in
// place could not be told from its predecessor by the path alone). Presto's
// Hive splits carry the size and the modification time ($file_size,
// $file_modified_time), its Delta splits the size.
std::optional<ParquetFooterKey> footerKey(const CudfHiveConnectorSplit& split) {
  const auto fileSize = split.fileSize();
  if (!fileSize.has_value()) {
    return std::nullopt;
  }
  return ParquetFooterKey{
      .path = split.filePath,
      .fileSize = *fileSize,
      .modificationTime = fileModificationTime(split),
  };
}

} // namespace

bool CudfSplitReader::ignoreMissingFiles() const {
  const HiveConfig hiveConfig(cudfHiveConfig_->config());
  return hiveConfig.ignoreMissingFiles(connectorQueryCtx_->sessionProperties());
}

void CudfSplitReader::markSplitEmpty() {
  emptySplit_ = true;
  dataSource_.reset();
  footer_.reset();
}

void CudfSplitReader::setupCudfDataSource() {
  if (dataSource_ or emptySplit_) {
    return;
  }

  const auto useBufferedInput = cudfHiveConfig_->useBufferedInputSession(
      connectorQueryCtx_->sessionProperties());

  VELOX_CHECK(
      not isAbfsPath(split_->filePath) or useBufferedInput,
      "ABFS blobs require buffered input data source. "
      "Set the session property '{}' (or connector property '{}') to 'true'. "
      "Blob Path: {}.",
      CudfHiveConfig::kUseBufferedInputSession,
      CudfHiveConfig::kUseBufferedInput,
      split_->filePath);

  const bool ignoreMissingFiles = this->ignoreMissingFiles();

  // Helper to create a KvikIO data source.
  auto makeKvikioDataSource = [&]() {
    try {
      auto source = std::move(
          cudf::io::make_datasources(makeSourceInfo(*split_)).front());
      // Opt-in read-through host cache. With the option off, without an
      // AsyncDataCache or for a non-cacheable split the KvikIO source is used
      // directly, keeping its native async and batch interfaces.
      if (cudfHiveConfig_->kvikioHostCacheEnabledSession(
              connectorQueryCtx_->sessionProperties())) {
        source = maybeCacheKvikioDataSource(
            std::move(source),
            split_->filePath,
            cache::AsyncDataCache::getInstance(),
            split_->cacheable,
            ioStats_,
            fileModificationTime(*split_));
      }
      // Opt-in per-host Parquet tail cache (cudf.hive.footer-cache-dir). Host
      // reads inside the last footer-cache-tail-bytes of the file, where cuDF
      // reads the footer length word, the footer and the page index, are
      // served from one file per Parquet object shared by the workers of the
      // host, keyed by the path, the size and the modification time; every
      // other read, the device reads of the column chunks in particular,
      // reaches the source below unchanged. With the directory unset the
      // source is returned as is.
      source = maybeTailCacheDataSource(
          std::move(source),
          split_->filePath,
          TailCacheOptions{
              .directory = cudfHiveConfig_->footerCacheDir(),
              .tailBytes = cudfHiveConfig_->footerCacheTailBytes(),
              .maxFiles = cudfHiveConfig_->footerCacheMaxFiles(),
              .modificationTime = fileModificationTime(*split_)},
          ioStats_);
      dataSource_ = std::move(source);
    } catch (const std::system_error& e) {
      // KvikIO preserves errno for local opens only.
      // TODO: Ignore missing remote files once KvikIO reports them
      // distinctly.
      if (ignoreMissingFiles and
          e.code() == std::errc::no_such_file_or_directory) {
        markSplitEmpty();
        return;
      }
      throw;
    }
  };

  // Use KvikIO data source if we don't want to use the BufferedInput source
  if (not useBufferedInput) {
    VLOG(1) << fmt::format(
        "Using KvikIO data source for file: {}", split_->filePath);
    makeKvikioDataSource();
    return;
  }

  auto fileHandleCachePtr = FileHandleCachedPtr{};
  try {
    const auto fileHandleKey = FileHandleKey{
        .filename = split_->filePath,
        .tokenProvider = connectorQueryCtx_->fsTokenProvider()};
    auto fileProperties = split_->properties.value_or(FileProperties{});
    // The size can also come from the $file_size info column.
    fileProperties.fileSize = split_->fileSize();
    fileHandleCachePtr = fileHandleFactory_->generate(
        fileHandleKey, &fileProperties, ioStats_ ? ioStats_.get() : nullptr);
    VELOX_CHECK_NOT_NULL(fileHandleCachePtr.get());
  } catch (const VeloxRuntimeError& e) {
    if (ignoreMissingFiles) {
      if (e.errorCode() == error_code::kFileNotFound) {
        markSplitEmpty();
        return;
      }
      // Rethrow actual filesystem errors only. Unsupported paths may fall back
      // to KvikIO.
      if (filesystems::isPathSupportedByRegisteredFileSystems(
              split_->filePath)) {
        throw;
      }
    }
    // ABFS blobs can not fall back to KvikIO. Throw the original error.
    if (isAbfsPath(split_->filePath)) {
      VELOX_USER_FAIL(
          "Failed to generate file handle cache for ABFS blob. Ensure "
          "registerAbfsFileSystem() and registerAzureClientProvider() have "
          "been called and the connector config provides Azure credentials. "
          "Blob path: {}. Error: {}.",
          split_->filePath,
          e.what());
    }

    LOG(WARNING) << fmt::format(
        "Failed to generate file handle cache for file. Falling back to KvikIO. Path: {}",
        split_->filePath);
    makeKvikioDataSource();
    return;
  }

  // Here we keep adding new entries to CacheTTLController when new
  // fileHandles are generated, if CacheTTLController was created. Creator of
  // CacheTTLController needs to make sure a size control strategy was
  // available such as removing aged out entries.
  if (auto* cacheTTLController = cache::CacheTTLController::getInstance()) {
    cacheTTLController->addOpenFileInfo(fileHandleCachePtr->uuid.id());
  }

  auto bufferedInput =
      velox::connector::BufferedInputBuilder::getInstance()->create(
          *fileHandleCachePtr,
          baseReaderOpts_,
          connectorQueryCtx_,
          ioStatistics_,
          ioStats_,
          executor_);
  if (not bufferedInput) {
    // ABFS blobs can not fall back to KvikIO
    if (isAbfsPath(split_->filePath)) {
      VELOX_USER_FAIL(
          "Failed to create buffered input data source for the ABFS blob. Ensure that the registered "
          "BufferedInputBuilder is ABFS-aware. Blob path: {}.",
          split_->filePath);
    }

    LOG(WARNING) << fmt::format(
        "Failed to create buffered input data source for file. Falling back to the KvikIO. Path: {}",
        split_->filePath);
    makeKvikioDataSource();
    return;
  }
  dataSource_ = std::make_unique<BufferedInputDataSource>(
      std::move(bufferedInput), ioStats_);
}

void CudfSplitReader::setupReaderOptions() {
  const auto* sessionProperties = connectorQueryCtx_->sessionProperties();

  // Reader options
  readerOptions_ =
      cudf::io::parquet_reader_options::builder()
          .use_pandas_metadata(
              cudfHiveConfig_->isUsePandasMetadataSession(sessionProperties))
          .use_arrow_schema(
              cudfHiveConfig_->isUseArrowSchemaSession(sessionProperties))
          .allow_mismatched_pq_schemas(
              cudfHiveConfig_->isAllowMismatchedCudfHiveSchemasSession(
                  sessionProperties))
          .timestamp_type(
              cudfHiveConfig_->timestampTypeSession(sessionProperties))
          // cuDF currently only folds ASCII letters, unlike the CPU reader's
          // UTF-8 folding, so non-ASCII names (rare case) that differ in case
          // do not match.
          .case_sensitive_names(not caseInsensitiveColumnNames_)
          .build();

  // Set skip_bytes and num_bytes if available
  if (split_->start != 0) {
    readerOptions_.set_skip_bytes(split_->start);
  }
  if (split_->size() != std::numeric_limits<uint64_t>::max()) {
    readerOptions_.set_num_bytes(split_->size());
  }

  if (auto* filter = pushdownFilter(); filter != nullptr) {
    readerOptions_.set_filter(*filter);
  }

  // Patch 81: filter-first needs the reader to classify the filter columns
  // as such, which it does from the columns the options' filter references.
  // Without a pushed-down AST (the only case taken: with one, the chunk rows
  // of the filter pass no longer map one to one onto the row mask) an
  // always-true AST over the filter columns does it: NOT(IS_NULL(c)) OR
  // IS_NULL(c) for each column, ANDed. Page-index pruning with it keeps every
  // page, which is right.
  filterFirstActive_ = false;
  if (filterFirst_ && pushdownFilter() == nullptr && !prependRowIndex_ &&
      !noColumnsToRead_ && !filterColumnNames_.empty() &&
      filterColumnNames_.size() < readColumnNames_.size()) {
    filterFirstTree_ = cudf::ast::tree{};
    const cudf::ast::expression* all = nullptr;
    for (const auto& name : filterColumnNames_) {
      const auto& column =
          filterFirstTree_.push(cudf::ast::column_name_reference{name});
      const auto& isNull = filterFirstTree_.push(
          cudf::ast::operation{cudf::ast::ast_operator::IS_NULL, column});
      const auto& notNull = filterFirstTree_.push(
          cudf::ast::operation{cudf::ast::ast_operator::NOT, isNull});
      const auto& either = filterFirstTree_.push(cudf::ast::operation{
          cudf::ast::ast_operator::LOGICAL_OR, notNull, isNull});
      all = all == nullptr
          ? &either
          : &filterFirstTree_.push(cudf::ast::operation{
                cudf::ast::ast_operator::LOGICAL_AND, *all, either});
    }
    filterFirstAst_ = all;
    readerOptions_.set_filter(*filterFirstAst_);
    filterFirstActive_ = true;
  }

  // Skip column selection when reading every file column in file order
  if (not readAllFileColumns_ || filterFirstActive_) {
    readerOptions_.set_column_names(readColumnNames_);
  }

  if (prependRowIndex_) {
    readerOptions_.enable_prepend_row_index_column(true);
  }
}

rmm::device_async_resource_ref CudfSplitReader::determineCudfMemoryResource()
    const {
  return get_output_mr();
}

void CudfSplitReader::checkTimestampWithTimeZoneColumns() const {
  if (footer_ == nullptr || footer_->schema.empty()) {
    return;
  }
  const auto& metadata = *footer_;
  for (size_t i = 0; i < readColumnTypes_.size(); ++i) {
    if (!containsTimestampWithTimeZone(readColumnTypes_[i])) {
      continue;
    }
    // Conservatively checks every timestamp under the column. INT96 and
    // converted-type timestamps carry no flag and are UTC by definition.
    for (const auto childIndex : metadata.schema.front().children_idx) {
      VELOX_USER_CHECK(
          metadata.schema[childIndex].name != readColumnNames_[i] ||
              !containsLocalTimestamp(metadata, childIndex),
          "Cannot read a Parquet timestamp that is not UTC-normalized as TIMESTAMP WITH TIME ZONE: {}",
          readColumnNames_[i]);
    }
  }
}

const cudf::io::parquet::FileMetaData* CudfSplitReader::footer() {
  if (footer_ != nullptr || emptySplit_) {
    return footer_.get();
  }

  // Patch 144: the parsed-footer cache first. Not for a session that ignores
  // missing files: its missing file must show while the split is prepared,
  // which a cached footer would put off until the column chunks are read.
  const auto capacityBytes = cudfHiveConfig_->parsedFooterCacheBytesSession(
      connectorQueryCtx_->sessionProperties());
  std::optional<ParquetFooterKey> key;
  if (capacityBytes > 0 && !ignoreMissingFiles()) {
    key = footerKey(*split_);
  }
  if (key.has_value()) {
    footer_ = ParquetFooterCache::instance().find(*key);
    if (footer_ != nullptr) {
      ++footerCacheStats_.hits;
      return footer_.get();
    }
  }

  // Setup the datasource
  setupCudfDataSource();
  if (emptySplit_) {
    return nullptr;
  }

  // Check that the datasource is set up
  VELOX_CHECK_NOT_NULL(
      dataSource_,
      "CudfSplitReader does not have a datasource. Call setupCudfDataSource() first");

  // Wrap the existing datasource without transferring ownership.
  std::vector<std::unique_ptr<cudf::io::datasource>> sources;
  sources.push_back(cudf::io::datasource::create(dataSource_.get()));
  std::vector<cudf::io::parquet::FileMetaData> footers;
  try {
    footers = cudf::io::read_parquet_footers(sources);
  } catch (const VeloxRuntimeError& e) {
    // An open that knows the file size sends no request to the storage, so a
    // missing file first shows at this read.
    if (ignoreMissingFiles() and e.errorCode() == error_code::kFileNotFound) {
      markSplitEmpty();
      return nullptr;
    }
    throw;
  }
  VELOX_CHECK_EQ(
      footers.size(),
      1,
      "Expected a single parquet footer for the split's data file");
  footer_ = std::make_shared<const cudf::io::parquet::FileMetaData>(
      std::move(footers.front()));
  if (key.has_value()) {
    ++footerCacheStats_.misses;
    const auto footerBytes = ParquetFooterCache::estimateBytes(*footer_);
    uint64_t numEvicted{0};
    // Another split of the file may have cached its footer meanwhile; the
    // cache then hands that one back and this copy goes.
    footer_ = ParquetFooterCache::instance().insert(
        *key, footer_, footerBytes, capacityBytes, numEvicted);
    footerCacheStats_.evictions += static_cast<int64_t>(numEvicted);
    if (numEvicted > 0) {
      LOG_FIRST_N(INFO, 1)
          << "cuDF table scan: the parsed-footer cache is full at "
          << (capacityBytes >> 20) << " MiB and drops its least recently "
          << "used footers (this one is estimated at " << footerBytes
          << " bytes); raise " << CudfHiveConfig::kParsedFooterCacheBytes
          << " if cudfScanFooterCacheMisses stays high on repeated scans";
    }
  }
  return footer_.get();
}

void CudfSplitReader::createCudfReader() {
  VELOX_CHECK_NOT_NULL(
      footer(), "Expected a parquet footer for the split's data file");
  const auto& fileFooter = *footer_;

  // Patch 144: a file is cut into splits by byte range, and a row group
  // belongs to the split its first page starts in, so a split of a file with
  // few row groups often owns none. cuDF's byte range filter would select
  // nothing for such a split. It ends here, before a data source, the reader
  // options or a cuDF reader exist for it.
  if (!anyRowGroupStartsInSplit(fileFooter, *split_)) {
    nothingToRead_ = true;
    return;
  }

  // Check if we are reading all columns in order
  const auto& schema = fileFooter.schema;
  readAllFileColumns_ = std::ranges::equal(
      schema.front().children_idx, readColumnNames_, {}, [&](auto childIdx) {
        const auto& name = schema[childIdx].name;
        return caseInsensitiveColumnNames_
            ? ::facebook::velox::functions::stringImpl::utf8StrToLowerCopy(name)
            : name;
      });
  // Reject zoned timestamp columns the reader cannot pack correctly before
  // any column data is read.
  checkTimestampWithTimeZoneColumns();

  // Setup reader options
  setupReaderOptions();

  const auto* sessionProperties = connectorQueryCtx_->sessionProperties();
  chunkReadLimit_ =
      cudfHiveConfig_->maxChunkReadLimitSession(sessionProperties);
  passReadLimit_ = cudfHiveConfig_->maxPassReadLimitSession(sessionProperties);
  serializeIoRequests_ =
      cudfHiveConfig_->serializeIoRequestsSession(sessionProperties);

  // Decide on the host which row groups the statistics rule out.
  hostKeptRowGroups_ = pruneRowGroupsOnHost();

  // Key sketches rule out the row groups in which no row holds a value the
  // filter above the scan asks for. A filter-first read is left as it is:
  // its row group lists are made for its own passes.
  keySketchApplied_ = false;
  if (!filterFirstActive_ && testKeySketches()) {
    const bool anyBefore = !splitRowGroupIndices(fileFooter).empty();
    keySketchApplied_ = true;
    if (anyBefore && ioStats_ != nullptr &&
        splitRowGroupIndices(fileFooter).empty()) {
      ioStats_->addCounter("cudfKeySketchSplitsSkipped", RuntimeCounter(1));
    }
  }

  // Patch 144: the statistics ruled out every row group of the split, for
  // which selectRowGroupPasses() would return no pass. (A filter-first read
  // has no pushed-down filter and does not apply the host test.) The same
  // for the key sketches.
  if ((hostKeptRowGroups_.has_value() || keySketchApplied_) &&
      !filterFirstActive_ && splitRowGroupIndices(fileFooter).empty()) {
    nothingToRead_ = true;
    // The split reads nothing a build of missing sketches could wait for.
    requestMissingKeySketches();
    return;
  }

  // A footer served by the parsed-footer cache has not opened the file.
  setupCudfDataSource();
  if (emptySplit_) {
    // The file is gone: there is nothing to build sketches of.
    keySketchMisses_.clear();
    return;
  }
  VELOX_CHECK_NOT_NULL(
      dataSource_, "CudfSplitReader does not have a datasource");

  // The cuDF reader owns the metadata it reads with and annotates it (the
  // Arrow schema types, a page index fetched below), so it gets a copy: the
  // one deep copy of the footer per split that reads. The footer itself stays
  // shared with the cache, the other splits of the file and the estimates of
  // the next reads. A reader spanning multiple sources would also need the
  // byte range source index map to fetch column chunks from the matching
  // data source.
  std::vector<cudf::io::parquet::FileMetaData> readerFooters;
  readerFooters.reserve(1);
  readerFooters.push_back(fileFooter);
  useDecompressedChunks(readerFooters.back());
  // The decompressed chunks of the split's row groups are in the host cache
  // now, when the split reads that way: a build of the sketches the split
  // missed takes the key column from there and reads nothing from storage
  // that the split has just read.
  requestMissingKeySketches();
  splitReader_ = std::make_unique<CudfParquetReader>(
      std::move(readerFooters), readerOptions_);

  setupPageIndexes();

  passState_ = std::make_unique<RowGroupPassState>();
  passState_->passes = selectRowGroupPasses();

  // Patch 81: the filter-first read takes the split's kept row groups at once
  // (the filter columns are narrow; the payload is read for the surviving
  // rows only), so the passes collapse into one list per source.
  if (filterFirstActive_) {
    filterFirstRowGroups_.clear();
    for (const auto& pass : passState_->passes) {
      if (filterFirstRowGroups_.size() < pass.size()) {
        filterFirstRowGroups_.resize(pass.size());
      }
      for (size_t src = 0; src < pass.size(); ++src) {
        filterFirstRowGroups_[src].insert(
            filterFirstRowGroups_[src].end(),
            pass[src].begin(),
            pass[src].end());
      }
    }
    for (auto& rowGroups : filterFirstRowGroups_) {
      std::sort(rowGroups.begin(), rowGroups.end());
    }
    const bool empty = std::all_of(
        filterFirstRowGroups_.begin(),
        filterFirstRowGroups_.end(),
        [](const auto& rowGroups) { return rowGroups.empty(); });
    noSurvivors_ = empty;
    passState_->passes.clear();
  }
}

void CudfSplitReader::useDecompressedChunks(
    cudf::io::parquet::FileMetaData& readerFooter) {
  if (!cudfHiveConfig_->kvikioHostCacheDecompressedSession(
          connectorQueryCtx_->sessionProperties())) {
    return;
  }
  const auto count = [&](const char* name, int64_t value) {
    if (ioStats_ != nullptr) {
      ioStats_->addCounter(name, RuntimeCounter(value));
    }
  };
  // The ranges of decompressed chunks are served by the KvikIO host cache
  // itself: not by a source that wraps it (the Parquet tail cache reports
  // the plain file size) and not by the buffered input. A filter-first read
  // keeps the compressed chunks: its page-level reads are not tested with
  // decompressed ones.
  auto* cachingSource = dynamic_cast<CachingDataSource*>(dataSource_.get());
  if (cachingSource == nullptr || filterFirstActive_) {
    count("cudfKvikioDecompressedSkippedSplits", 1);
    return;
  }
  // With a filter that the host statistics test did not decide, cuDF drops
  // row groups on the GPU after the reader exists. Their chunks would be
  // fetched and decompressed here for nothing, where today they are never
  // read. Such a split keeps the compressed chunks.
  if (readerOptions_.get_filter().has_value() &&
      !hostKeptRowGroups_.has_value()) {
    count("cudfKvikioDecompressedSkippedSplits", 1);
    return;
  }

  const auto fileName = [&](const std::string& name) {
    return caseInsensitiveColumnNames_
        ? ::facebook::velox::functions::stringImpl::utf8StrToLowerCopy(name)
        : name;
  };
  std::vector<std::string> readNames;
  readNames.reserve(readColumnNames_.size());
  for (const auto& name : readColumnNames_) {
    readNames.push_back(fileName(name));
  }

  // Every chunk the split reads, in the order the cuDF reader asks for them
  // (row group, then read column, then leaf). The cache is asked for all of
  // them at once, so that it fetches the chunks it does not hold yet with one
  // storage read per run of chunks that touch in the file and decompresses
  // them side by side.
  struct Candidate {
    // Index of the row group in the footer and of the chunk in it.
    cudf::size_type rowGroup{0};
    size_t column{0};
    // The name of the chunk's top-level column in the file, for the log.
    std::string name;
  };
  const auto rowGroupIndices = splitRowGroupIndices(*footer_);
  std::vector<Candidate> candidates;
  std::vector<CachingDataSource::ColumnChunk> requests;
  for (const auto rowGroupIndex : rowGroupIndices) {
    const auto& rowGroup = readerFooter.row_groups[rowGroupIndex];
    std::vector<std::string> chunkNames;
    chunkNames.reserve(rowGroup.columns.size());
    for (const auto& chunk : rowGroup.columns) {
      const auto& path = chunk.meta_data.path_in_schema;
      chunkNames.push_back(
          path.empty() ? std::string() : fileName(path.front()));
    }
    std::vector<bool> visited(rowGroup.columns.size(), false);
    for (const auto& readName : readNames) {
      for (size_t i = 0; i < rowGroup.columns.size(); ++i) {
        if (visited[i] || chunkNames[i] != readName) {
          continue;
        }
        visited[i] = true;
        const auto& chunk = rowGroup.columns[i];
        const auto& meta = chunk.meta_data;
        // The first byte of the chunk, as cuDF computes it.
        const auto chunkOffset = meta.dictionary_page_offset != 0
            ? std::min(meta.data_page_offset, meta.dictionary_page_offset)
            : meta.data_page_offset;
        if (chunkOffset < 0 || meta.total_compressed_size < 0) {
          continue;
        }
        CachingDataSource::ColumnChunk request;
        request.offset = static_cast<uint64_t>(chunkOffset);
        request.size = static_cast<uint64_t>(meta.total_compressed_size);
        // cuDF's codec enumerators carry the values of the Parquet enum.
        request.codec = static_cast<ParquetChunkTranscoder::Codec>(
            static_cast<int32_t>(meta.codec));
        request.numValues = meta.num_values;
        request.dictionaryPageOffset = meta.dictionary_page_offset;
        request.dataPageOffset = meta.data_page_offset;
        if (meta.encoding_stats.has_value()) {
          // The footer may already list a kind of page that is never
          // rewritten. The chunk's bytes need not be fetched to find it.
          for (const auto& stats : *meta.encoding_stats) {
            if (stats.count <= 0) {
              continue;
            }
            if (stats.page_type == cudf::io::parquet::PageType::DATA_PAGE_V2) {
              request.knownRefusal =
                  ParquetChunkTranscoder::Refusal::kDataPageV2;
            } else if (
                stats.page_type == cudf::io::parquet::PageType::INDEX_PAGE) {
              request.knownRefusal =
                  ParquetChunkTranscoder::Refusal::kIndexPage;
            }
          }
        }
        if (chunk.offset_index.has_value()) {
          auto& locations = request.pageLocations.emplace();
          locations.reserve(chunk.offset_index->page_locations.size());
          for (const auto& location : chunk.offset_index->page_locations) {
            locations.emplace_back(
                location.offset, location.compressed_page_size);
          }
        }
        candidates.push_back(
            Candidate{
                .rowGroup = rowGroupIndex,
                .column = i,
                .name = chunkNames[i],
            });
        requests.push_back(std::move(request));
      }
    }
  }
  if (requests.empty()) {
    return;
  }
  const auto* session = connectorQueryCtx_->sessionProperties();
  const auto pageRows =
      cudfHiveConfig_->kvikioHostCacheDecompressedMaxPageRowsSession(session);
  const bool verify = pageRows != 0 &&
      cudfHiveConfig_->kvikioHostCacheDecompressedPageSplitVerifySession(
          session);
  const bool singleCopy = pageRows != 0 &&
      cudfHiveConfig_->kvikioHostCacheDecompressedSingleCopySession(session);
  const bool stringsOnly = pageRows != 0 &&
      cudfHiveConfig_->kvikioHostCacheDecompressedStringsOnlySession(session);
  std::vector<CachingDataSource::SingleCopy> variants;
  if (pageRows != 0) {
    variants.resize(requests.size());
    for (size_t i = 0; i < candidates.size(); ++i) {
      const auto& candidate = candidates[i];
      const auto& group = readerFooter.row_groups[candidate.rowGroup];
      const auto& column = group.columns[candidate.column];
      const auto& meta = column.meta_data;
      if (meta.path_in_schema.size() != 1 || meta.num_values != group.num_rows ||
          column.schema_idx <= 0 ||
          static_cast<size_t>(column.schema_idx) >= readerFooter.schema.size() ||
          (stringsOnly && meta.type != cudf::io::parquet::Type::BYTE_ARRAY)) {
        continue;
      }
      const auto& field = readerFooter.schema[column.schema_idx];
      if (field.type == meta.type && field.num_children == 0 &&
          field.parent_idx == 0 && field.name == meta.path_in_schema.front() &&
          field.max_repetition_level == 0 &&
          (field.max_definition_level == 0 || field.max_definition_level == 1)) {
        variants[i].options = {
            .physicalType = static_cast<int32_t>(field.type),
            .typeLength = field.type_length,
            .maxDefinitionLevel = field.max_definition_level,
            .maxRepetitionLevel = field.max_repetition_level,
            .targetRows = pageRows,
            .verify = verify};
      }
    }
  }
  bool anySplit = false;
  auto layouts = singleCopy
      ? cachingSource->prepareDecompressedChunks(requests, variants)
      : cachingSource->prepareDecompressedChunks(requests);
  VELOX_CHECK_EQ(layouts.size(), requests.size());

  // The chunks get consecutive offsets in the order the cuDF reader asks for
  // them, so that its fetch joins them into one read.
  std::vector<CachingDataSource::DecompressedRange> ranges;
  auto nextOffset = cachingSource->decompressedBaseOffset();
  size_t next{0};
  for (const auto rowGroupIndex : rowGroupIndices) {
    auto& rowGroup = readerFooter.row_groups[rowGroupIndex];
    // Where the row group starts in the file, before any chunk moves.
    const auto rowGroupOffset = rowGroupFileOffset(rowGroup);
    bool anyMoved{false};
    for (;
         next < candidates.size() && candidates[next].rowGroup == rowGroupIndex;
         ++next) {
      auto& chunk = rowGroup.columns[candidates[next].column];
      auto& meta = chunk.meta_data;
      auto& request = requests[next];
      auto& layout = layouts[next];
      if (!layout.ok()) {
        // A chunk the file holds uncompressed is the one refusal that
        // needs no line in the log.
        if (layout.refusal != ParquetChunkTranscoder::Refusal::kUncompressed) {
          LOG_FIRST_N(WARNING, 20)
              << "cuDF table scan: a column chunk stays compressed in the "
              << "KvikIO host cache ("
              << ParquetChunkTranscoder::refusalName(layout.refusal)
              << "): column " << candidates[next].name << ", offset "
              << request.offset << ", " << request.size << " bytes, "
              << split_->filePath;
        }
        continue;
      }
      // A single-copy fill checks the original index before publication.
      // Its pinned layout already describes the replacement pages.
      if (singleCopy) {
        request.splitPin = std::move(variants[next].pin);
      }
      bool split = request.splitPin != nullptr;
      if (!split && chunk.offset_index.has_value() &&
          chunk.offset_index->page_locations.size() != layout.numDataPages()) {
        count("cudfKvikioDecompressedRefusedChunks", 1);
        count("cudfKvikioDecompressedRefusedMetadataMismatch", 1);
        continue;
      }
      // An already shared original may still populate a second variant.
      if (!split && pageRows != 0 && !variants[next].attempted &&
          variants[next].options.targetRows != 0) {
        split = cachingSource->trySplitDecompressedChunk(
            request, layout, variants[next].options);
      }
      if (split) {
        anySplit = true;
        // The old per-page bounds and counts are no longer valid. Keep
        // chunk-wide statistics. Use headers if the file had no parsed
        // offset index, as in the existing decompressed reader.
        chunk.column_index.reset();
        meta.encoding_stats.reset();
        meta.total_uncompressed_size = static_cast<int64_t>(layout.size);
        if (chunk.offset_index.has_value()) {
          chunk.offset_index->unencoded_byte_array_data_bytes.reset();
          try {
            chunk.offset_index->page_locations.resize(layout.numDataPages());
          } catch (const std::bad_alloc&) {
            chunk.offset_index.reset();
          }
        }
        count("cudfKvikioDecompressedSplitReads", 1);
      }
      meta.codec = cudf::io::parquet::Compression::UNCOMPRESSED;
      meta.total_compressed_size = static_cast<int64_t>(layout.size);
      meta.dictionary_page_offset =
          layout.hasDictionary() ? static_cast<int64_t>(nextOffset) : 0;
      meta.data_page_offset =
          static_cast<int64_t>(nextOffset + layout.dictionarySize());
      if (chunk.offset_index.has_value()) {
        // With an offset index cuDF takes the place and the size of every
        // data page from it.
        auto& locations = chunk.offset_index->page_locations;
        const size_t firstDataPage = layout.hasDictionary() ? 1 : 0;
        int64_t firstRow = 0;
        for (size_t page = 0; page < locations.size(); ++page) {
          const auto& rewritten = layout.pages[firstDataPage + page];
          if (split) {
            locations[page].first_row_index = firstRow;
            firstRow += rewritten.numValues;
          }
          locations[page].offset =
              static_cast<int64_t>(nextOffset + rewritten.offset);
          locations[page].compressed_page_size =
              static_cast<int32_t>(rewritten.size());
        }
      }
      ranges.push_back(
          {.offset = nextOffset,
           .size = layout.size,
           .chunk = std::move(request)});
      nextOffset += layout.size;
      anyMoved = true;
    }
    // cuDF assigns a row group to the split by the offset of its first
    // chunk unless the row group names its own.
    if (anyMoved && !rowGroup.file_offset.has_value()) {
      rowGroup.file_offset = rowGroupOffset;
    }
  }
  if (ranges.empty()) {
    return;
  }

  // A footer whose page index has not been parsed makes the reader fetch and
  // parse it from the file, which would bring in the page locations of the
  // compressed chunks. Hide the index from the reader then: it finds the
  // pages by walking each chunk, as it does for a file without an index.
  const bool pageIndexParsed =
      std::ranges::any_of(readerFooter.row_groups, [](const auto& rowGroup) {
        return std::ranges::any_of(rowGroup.columns, [](const auto& chunk) {
          return chunk.offset_index.has_value() ||
              chunk.column_index.has_value();
        });
      });
  // A split also invalidates on-disk column and offset indexes. Never
  // reload them even for a footer that already has some parsed indexes.
  if (!pageIndexParsed || anySplit) {
    for (auto& rowGroup : readerFooter.row_groups) {
      for (auto& chunk : rowGroup.columns) {
        chunk.offset_index_offset = 0;
        chunk.offset_index_length = 0;
        chunk.column_index_offset = 0;
        chunk.column_index_length = 0;
      }
    }
  }

  count(
      "cudfKvikioDecompressedPatchedChunks",
      static_cast<int64_t>(ranges.size()));
  LOG_FIRST_N(INFO, 1)
      << "cuDF table scan: the KvikIO host cache holds decompressed column "
      << "chunks (" << CudfHiveConfig::kKvikioHostCacheDecompressed
      << "); the first split read that way has " << ranges.size()
      << " of them: " << split_->filePath;
  cachingSource->setDecompressedRanges(std::move(ranges));
}

void CudfSplitReader::setupPageIndexes() {
  const auto pageIndexByteRanges = splitReader_->page_index_byte_ranges();

  // No page index bytes
  if (std::ranges::all_of(pageIndexByteRanges, [](const auto& byteRange) {
        return byteRange.is_empty();
      })) {
    return;
  }

  [[maybe_unused]] auto [pageIndexBuffers, pageIndexData] =
      fetchPageIndexes(dataSource_, pageIndexByteRanges);
  splitReader_->setup_page_indexes(pageIndexData);
  pageIndexesSetUp_ = true;
}

std::optional<CudfSplitReader::RowGroupIndicesBySplit>
CudfSplitReader::pruneRowGroupsOnHost() const {
  if (!readerOptions_.get_filter().has_value() ||
      hostPruningFilters_ == nullptr || hostPruningFilters_->empty() ||
      hostPruningTableType_ == nullptr ||
      !cudfHiveConfig_->hostRowGroupPruningSession(
          connectorQueryCtx_->sessionProperties())) {
    return std::nullopt;
  }
  // A split has one footer; a view of it stands in for the list of files
  // the statistics test takes.
  const std::span<const cudf::io::parquet::FileMetaData> files{
      footer_.get(), 1};
  RowGroupIndicesBySplit allRowGroups(1);
  allRowGroups.front().resize(footer_->row_groups.size());
  std::iota(allRowGroups.front().begin(), allRowGroups.front().end(), 0);
  int64_t pruned = 0;
  auto kept = pruneRowGroupsWithStatistics(
      files,
      allRowGroups,
      *hostPruningFilters_,
      *hostPruningTableType_,
      caseInsensitiveColumnNames_,
      &pruned);
  VLOG(2) << fmt::format(
      "Host row-group pruning dropped {} row groups of {}",
      pruned,
      split_ ? split_->filePath : "unknown");
  return kept;
}

bool CudfSplitReader::testKeySketches() {
  if (keySketchAsked_) {
    return keySketchTested_;
  }
  keySketchAsked_ = true;
  if (keySketchPruning_ == nullptr || footer() == nullptr || emptySplit_) {
    return false;
  }
  const auto count = [&](const char* name, int64_t value) {
    if (value != 0 && ioStats_ != nullptr) {
      ioStats_->addCounter(name, RuntimeCounter(value));
    }
  };
  // Sketches are cached under the version of the file: its path, size and
  // modification time. A split that does not carry both is not tested. With
  // the size alone a file rewritten under its path with the same size and
  // row group layout would be tested against the sketches of the file it
  // replaced.
  const auto fileVersion = footerKey(*split_);
  if (!fileVersion.has_value() || !fileVersion->modificationTime.has_value()) {
    count("cudfKeySketchUntestedSplits", 1);
    return false;
  }
  // The row groups that start in the split's byte range, the test of
  // splitRowGroupIndices().
  std::vector<cudf::size_type> rowGroups;
  for (size_t i = 0; i < footer_->row_groups.size(); ++i) {
    const auto& rowGroup = footer_->row_groups[i];
    if (rowGroup.columns.empty()) {
      continue;
    }
    const auto offset = rowGroupFileOffset(rowGroup);
    if (std::cmp_less(offset, split_->start) ||
        offset - split_->start >= split_->size()) {
      continue;
    }
    rowGroups.push_back(static_cast<cudf::size_type>(i));
  }
  if (rowGroups.empty()) {
    return false;
  }

  const auto& pruning = *keySketchPruning_;
  KeySketchPruneStats stats;
  const auto kept = pruneRowGroupsWithKeySketches(
      *footer_, rowGroups, pruning, *fileVersion, stats);
  // What a sketch ruled out, and nothing else: the row groups that were
  // tested and not kept. Both lists ascend.
  keySketchRuledOut_.clear();
  for (const auto rowGroup : rowGroups) {
    if (!std::ranges::binary_search(kept, rowGroup)) {
      keySketchRuledOut_.push_back(rowGroup);
    }
  }
  keySketchMisses_ = std::move(stats.misses);
  keySketchTested_ = true;

  count("cudfKeySketchRowGroupsTested", stats.numTested);
  count("cudfKeySketchRowGroupsSkipped", stats.numSkipped);
  count("cudfKeySketchRowGroupsWithoutSketch", stats.numWithoutSketch);
  count("cudfKeySketchHits", stats.numHits);
  count("cudfKeySketchMisses", stats.numMisses);
  count("cudfKeySketchStale", stats.numStale);
  count("cudfKeySketchUnsupportedColumns", stats.numUnsupportedColumns);
  if (stats.numTested > 0) {
    LOG_FIRST_N(INFO, 1)
        << "cuDF table scan: key sketches rule out row groups ("
        << CudfHiveConfig::kKeySketchEnabled << "); the first split tested "
        << "skips " << stats.numSkipped << " of " << rowGroups.size()
        << " row groups: " << split_->filePath;
  }

  // The builds that ended since a scan last asked are reported once, by
  // whichever scan prepares a split next: they ran in the background and
  // belong to no scan.
  if (pruning.builder != nullptr) {
    const auto built = pruning.builder->takeStats();
    count("cudfKeySketchBuildsFinished", built.numBuilds);
    count("cudfKeySketchBuildsFailed", built.numFailedBuilds);
    count("cudfKeySketchBuiltSketches", built.numSketches);
    count("cudfKeySketchBuiltValues", built.numInsertedValues);
    count("cudfKeySketchEvictions", built.numEvictions);
    count(
        "cudfKeySketchBuildDecompressedCacheChunks",
        built.read.numDecompressedCacheChunks);
    count("cudfKeySketchBuildSplitCacheChunks", built.read.numSplitCacheChunks);
    count("cudfKeySketchBuildStorageChunks", built.read.numStorageChunks);
    if (ioStats_ != nullptr) {
      if (built.sketchBytes > 0) {
        ioStats_->addCounter(
            "cudfKeySketchBuiltBytes",
            RuntimeCounter(built.sketchBytes, RuntimeCounter::Unit::kBytes));
      }
      if (built.read.storageBytes > 0) {
        ioStats_->addCounter(
            "cudfKeySketchBuildStorageBytes",
            RuntimeCounter(
                built.read.storageBytes, RuntimeCounter::Unit::kBytes));
      }
      if (built.buildNanos > 0) {
        ioStats_->addCounter(
            "cudfKeySketchBuildNanos",
            RuntimeCounter(built.buildNanos, RuntimeCounter::Unit::kNanos));
      }
      for (size_t i = 0; i < built.numRefusedChunks.size(); ++i) {
        if (built.numRefusedChunks[i] > 0) {
          ioStats_->addCounter(
              fmt::format(
                  "cudfKeySketchBuildRefused{}",
                  keySketchRefusalName(static_cast<KeySketchRefusal>(i))),
              RuntimeCounter(built.numRefusedChunks[i]));
        }
      }
    }
  }
  return true;
}

void CudfSplitReader::requestMissingKeySketches() {
  if (keySketchMisses_.empty()) {
    return;
  }
  // Taken first: the request is made once per split, also when it throws.
  const auto misses = std::move(keySketchMisses_);
  keySketchMisses_.clear();
  if (keySketchPruning_ == nullptr || footer_ == nullptr) {
    return;
  }
  const auto stats = requestKeySketchBuilds(
      *footer_, *keySketchPruning_, split_->cacheable, misses);
  const auto count = [&](const char* name, int64_t value) {
    if (value != 0 && ioStats_ != nullptr) {
      ioStats_->addCounter(name, RuntimeCounter(value));
    }
  };
  count("cudfKeySketchBuildsRequested", stats.numRequested);
  count("cudfKeySketchBuildsRefusedQueueFull", stats.numRefusedQueueFull);
  count(
      "cudfKeySketchBuildsRefusedFailedBefore", stats.numRefusedFailedBefore);
  count("cudfKeySketchBuildsRefusedDisabled", stats.numRefusedDisabled);
  if (stats.numRequested > 0) {
    LOG_FIRST_N(INFO, 1)
        << "cuDF table scan: key sketches are on ("
        << CudfHiveConfig::kKeySketchEnabled << "); the first build was "
        << "requested for column " << stats.firstColumn << " of "
        << split_->filePath << ". Its row groups are read until the sketches "
        << "exist";
  }
}

CudfSplitReader::RowGroupPasses CudfSplitReader::selectRowGroupPasses() {
  auto rowGroupIndices = splitReader_->all_row_groups(readerOptions_);

  // Filter row groups using row group byte ranges
  if (readerOptions_.get_skip_bytes() > 0 or
      readerOptions_.get_num_bytes().has_value()) {
    rowGroupIndices = splitReader_->filter_row_groups_with_byte_range(
        rowGroupIndices, readerOptions_);
  }

  // Filter row groups using column chunk statistics, on the host when the
  // footer test already decided, otherwise with cuDF's GPU statistics pass.
  if (readerOptions_.get_filter().has_value() &&
      !(filterFirstActive_ && pushdownFilter() == nullptr)) {
    if (hostKeptRowGroups_.has_value()) {
      const auto& kept = *hostKeptRowGroups_;
      VELOX_CHECK_EQ(kept.size(), rowGroupIndices.size());
      for (size_t src = 0; src < rowGroupIndices.size(); ++src) {
        std::erase_if(rowGroupIndices[src], [&](auto rowGroup) {
          return !std::ranges::binary_search(kept[src], rowGroup);
        });
      }
    } else {
      rowGroupIndices = splitReader_->filter_row_groups_with_stats(
          rowGroupIndices, readerOptions_, stream_);
    }
  }

  // Leave out the row groups the key sketches ruled out, whether or not the
  // reader has a filter of its own.
  if (keySketchApplied_) {
    for (auto& sourceRowGroups : rowGroupIndices) {
      std::erase_if(sourceRowGroups, [&](auto rowGroup) {
        return keySketchRulesOut(rowGroup);
      });
    }
  }

  const auto numRowGroups = std::accumulate(
      rowGroupIndices.begin(),
      rowGroupIndices.end(),
      std::size_t{0},
      [](auto sum, const auto& sourceRowGroups) {
        return sum + sourceRowGroups.size();
      });

  // No row groups to read.
  if (numRowGroups == 0) {
    return {};
  }

  // Construct row group passes using all (or selected) columns for pass memory
  // estimation.
  return splitReader_->construct_row_group_passes(
      cudf::io::parquet::experimental::read_columns_mode::ALL_COLUMNS,
      rowGroupIndices,
      passReadLimit_,
      readerOptions_);
}

} // namespace facebook::velox::cudf_velox::connector::hive
