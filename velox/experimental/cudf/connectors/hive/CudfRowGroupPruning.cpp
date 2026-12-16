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

#include "velox/experimental/cudf/connectors/hive/CudfRowGroupPruning.h"

#include "velox/experimental/cudf/connectors/hive/ParquetKeySketch.h"
#include "velox/experimental/cudf/connectors/hive/ParquetKeySketchCache.h"

#include "velox/dwio/common/ScanSpec.h"
#include "velox/dwio/common/Statistics.h"
#include "velox/functions/lib/string/StringImpl.h"
#include "velox/type/Subfield.h"
#include "velox/type/Timestamp.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {

namespace pq = cudf::io::parquet;
using Bytes = std::optional<std::vector<uint8_t>>;

template <typename T>
std::optional<T> loadStat(const Bytes& bytes) {
  if (!bytes.has_value() || bytes->size() < sizeof(T)) {
    return std::nullopt;
  }
  T value;
  std::memcpy(&value, bytes->data(), sizeof(T));
  return value;
}

// INT32 and INT64 physical statistics, widened to int64 (as the CPU reader's
// decodeInt64Stat).
std::optional<int64_t> loadIntStat(const Bytes& bytes) {
  if (!bytes.has_value()) {
    return std::nullopt;
  }
  switch (bytes->size()) {
    case sizeof(int64_t):
      return loadStat<int64_t>(bytes);
    case sizeof(int32_t): {
      auto v = loadStat<int32_t>(bytes);
      return v ? std::optional<int64_t>(*v) : std::nullopt;
    }
    default:
      return std::nullopt;
  }
}

// min_value/max_value (ordered by the column order) are preferred; the
// deprecated min/max (signed comparison order) are only used for numeric
// types, never for strings.
const Bytes& minBytes(const pq::Statistics& s, bool allowDeprecated) {
  static const Bytes kNone;
  if (s.min_value.has_value()) {
    return s.min_value;
  }
  return allowDeprecated ? s.min : kNone;
}

const Bytes& maxBytes(const pq::Statistics& s, bool allowDeprecated) {
  static const Bytes kNone;
  if (s.max_value.has_value()) {
    return s.max_value;
  }
  return allowDeprecated ? s.max : kNone;
}

std::optional<std::string> toString(const Bytes& bytes) {
  if (!bytes.has_value()) {
    return std::nullopt;
  }
  return std::string(
      reinterpret_cast<const char*>(bytes->data()), bytes->size());
}

std::optional<Timestamp> toTimestamp(
    std::optional<int64_t> value,
    const pq::SchemaElement& element) {
  if (!value.has_value()) {
    return std::nullopt;
  }
  if (element.logical_type.has_value() &&
      element.logical_type->type == pq::LogicalType::TIMESTAMP &&
      element.logical_type->timestamp_type.has_value()) {
    switch (element.logical_type->timestamp_type->unit.type) {
      case pq::TimeUnit::MILLIS:
        return Timestamp::fromMillis(*value);
      case pq::TimeUnit::NANOS:
        return Timestamp::fromNanos(*value);
      default:
        return Timestamp::fromMicros(*value);
    }
  }
  if (element.converted_type == pq::ConvertedType::TIMESTAMP_MILLIS) {
    return Timestamp::fromMillis(*value);
  }
  if (element.converted_type == pq::ConvertedType::TIMESTAMP_MICROS) {
    return Timestamp::fromMicros(*value);
  }
  return std::nullopt;
}

bool hasAnyStatistics(const pq::Statistics& s) {
  return s.min_value.has_value() || s.max_value.has_value() ||
      s.min.has_value() || s.max.has_value() || s.null_count.has_value();
}

// Whether the column stores an unsigned integer, whose statistics bytes do
// not decode as the signed values the Velox type compares.
bool isUnsignedInteger(const pq::SchemaElement& element) {
  return element.logical_type.has_value() &&
      element.logical_type->type == pq::LogicalType::INTEGER &&
      element.logical_type->int_type.has_value() &&
      !element.logical_type->int_type->isSigned;
}

// Builds the dwio column statistics the CPU Parquet reader would build from
// this column chunk (Metadata.cpp buildColumnStatisticsFromThrift).
std::unique_ptr<dwio::common::ColumnStatistics> buildStatistics(
    const pq::ColumnChunkMetaData& chunk,
    const pq::SchemaElement& element,
    const Type& type,
    int64_t numRows) {
  const auto& s = chunk.statistics;
  std::optional<uint64_t> nullCount;
  if (s.null_count.has_value() && *s.null_count >= 0) {
    nullCount = static_cast<uint64_t>(*s.null_count);
  }
  std::optional<uint64_t> valueCount;
  if (nullCount.has_value() && numRows >= 0 &&
      static_cast<uint64_t>(numRows) >= *nullCount) {
    valueCount = static_cast<uint64_t>(numRows) - *nullCount;
  }
  std::optional<bool> hasNull;
  if (nullCount.has_value()) {
    hasNull = *nullCount > 0;
  }
  auto base = [&]() {
    return std::make_unique<dwio::common::ColumnStatistics>(
        valueCount, hasNull, std::nullopt, std::nullopt);
  };

  if (type.isDecimal()) {
    return base();
  }
  switch (type.kind()) {
    case TypeKind::BOOLEAN:
      return std::make_unique<dwio::common::BooleanColumnStatistics>(
          valueCount, hasNull, std::nullopt, std::nullopt, std::nullopt);
    case TypeKind::TINYINT:
    case TypeKind::SMALLINT:
    case TypeKind::INTEGER:
    case TypeKind::BIGINT:
      if ((chunk.type != pq::Type::INT32 && chunk.type != pq::Type::INT64) ||
          isUnsignedInteger(element)) {
        return base();
      }
      return std::make_unique<dwio::common::IntegerColumnStatistics>(
          valueCount,
          hasNull,
          std::nullopt,
          std::nullopt,
          loadIntStat(minBytes(s, true)),
          loadIntStat(maxBytes(s, true)),
          std::nullopt);
    case TypeKind::REAL:
      if (chunk.type != pq::Type::FLOAT) {
        return base();
      }
      return std::make_unique<dwio::common::DoubleColumnStatistics>(
          valueCount,
          hasNull,
          std::nullopt,
          std::nullopt,
          loadStat<float>(minBytes(s, true)),
          loadStat<float>(maxBytes(s, true)),
          std::nullopt);
    case TypeKind::DOUBLE:
      if (chunk.type != pq::Type::DOUBLE) {
        return base();
      }
      return std::make_unique<dwio::common::DoubleColumnStatistics>(
          valueCount,
          hasNull,
          std::nullopt,
          std::nullopt,
          loadStat<double>(minBytes(s, true)),
          loadStat<double>(maxBytes(s, true)),
          std::nullopt);
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
      if (chunk.type != pq::Type::BYTE_ARRAY) {
        return base();
      }
      return std::make_unique<dwio::common::StringColumnStatistics>(
          valueCount,
          hasNull,
          std::nullopt,
          std::nullopt,
          toString(minBytes(s, false)),
          toString(maxBytes(s, false)),
          std::nullopt);
    case TypeKind::TIMESTAMP: {
      if (chunk.type != pq::Type::INT64) {
        return base();
      }
      auto min = toTimestamp(loadIntStat(minBytes(s, true)), element);
      auto max = toTimestamp(loadIntStat(maxBytes(s, true)), element);
      if (!min.has_value() && !max.has_value()) {
        return base();
      }
      return std::make_unique<dwio::common::TimestampColumnStatistics>(
          valueCount, hasNull, std::nullopt, std::nullopt, min, max);
    }
    default:
      return base();
  }
}

std::string fileColumnName(const std::string& name, bool caseInsensitive) {
  return caseInsensitive
      ? ::facebook::velox::functions::stringImpl::utf8StrToLowerCopy(name)
      : name;
}

// Index of the primitive top-level schema element called 'name' in the
// footer's flattened schema (-1 if there is none).
int findTopLevelPrimitive(
    const pq::FileMetaData& file,
    const std::string& name,
    bool caseInsensitive) {
  if (file.schema.empty()) {
    return -1;
  }
  for (const auto childIdx : file.schema.front().children_idx) {
    const auto& element = file.schema[childIdx];
    if (element.num_children == 0 &&
        fileColumnName(element.name, caseInsensitive) == name) {
      return childIdx;
    }
  }
  return -1;
}

// Column chunk of the top-level column 'name' in 'rowGroup' (-1 if none).
int findColumnChunk(
    const pq::RowGroup& rowGroup,
    const std::string& name,
    bool caseInsensitive) {
  for (size_t i = 0; i < rowGroup.columns.size(); ++i) {
    const auto& path = rowGroup.columns[i].meta_data.path_in_schema;
    if (path.size() == 1 && fileColumnName(path[0], caseInsensitive) == name) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

struct PruningFilter {
  std::string column;
  const common::Filter* filter;
  TypePtr type;
};

} // namespace

std::vector<std::vector<cudf::size_type>> pruneRowGroupsWithStatistics(
    std::span<const pq::FileMetaData> files,
    const std::vector<std::vector<cudf::size_type>>& rowGroupIndices,
    const common::SubfieldFilters& filters,
    const RowType& tableType,
    bool caseInsensitiveColumnNames,
    int64_t* prunedRowGroups) {
  // Top-level columns with a filter and a known table type.
  std::vector<PruningFilter> pruningFilters;
  for (const auto& [subfield, filter] : filters) {
    if (!filter || filter->kind() == common::FilterKind::kAlwaysTrue) {
      continue;
    }
    const auto& path = subfield.path();
    if (path.size() != 1 ||
        path[0]->kind() != common::SubfieldKind::kNestedField) {
      continue;
    }
    const auto& name =
        static_cast<const common::Subfield::NestedField*>(path[0].get())
            ->name();
    auto childIdx = tableType.getChildIdxIfExists(name);
    if (!childIdx.has_value()) {
      continue;
    }
    pruningFilters.push_back(
        {name, filter.get(), tableType.childAt(*childIdx)});
  }

  std::vector<std::vector<cudf::size_type>> result = rowGroupIndices;
  if (pruningFilters.empty() || files.size() != rowGroupIndices.size()) {
    return result;
  }

  int64_t pruned = 0;
  for (size_t src = 0; src < files.size(); ++src) {
    const auto& file = files[src];
    // Resolve the schema element of each filtered column once per file.
    std::vector<int> schemaIdx(pruningFilters.size(), -1);
    for (size_t f = 0; f < pruningFilters.size(); ++f) {
      schemaIdx[f] = findTopLevelPrimitive(
          file, pruningFilters[f].column, caseInsensitiveColumnNames);
    }
    std::vector<cudf::size_type> kept;
    kept.reserve(rowGroupIndices[src].size());
    for (auto rg : rowGroupIndices[src]) {
      if (rg < 0 || static_cast<size_t>(rg) >= file.row_groups.size()) {
        kept.push_back(rg);
        continue;
      }
      const auto& rowGroup = file.row_groups[rg];
      bool keep = true;
      for (size_t f = 0; f < pruningFilters.size() && keep; ++f) {
        if (schemaIdx[f] < 0) {
          continue;
        }
        const int chunkIdx = findColumnChunk(
            rowGroup, pruningFilters[f].column, caseInsensitiveColumnNames);
        if (chunkIdx < 0) {
          continue;
        }
        const auto& chunk = rowGroup.columns[chunkIdx].meta_data;
        if (!hasAnyStatistics(chunk.statistics)) {
          continue;
        }
        auto stats = buildStatistics(
            chunk,
            file.schema[schemaIdx[f]],
            *pruningFilters[f].type,
            rowGroup.num_rows);
        keep = common::testFilter(
            pruningFilters[f].filter,
            stats.get(),
            static_cast<uint64_t>(std::max<int64_t>(rowGroup.num_rows, 0)),
            pruningFilters[f].type);
      }
      if (keep) {
        kept.push_back(rg);
      } else {
        ++pruned;
      }
    }
    result[src] = std::move(kept);
  }
  if (prunedRowGroups != nullptr) {
    *prunedRowGroups += pruned;
  }
  return result;
}

namespace {

// The file column a key sketch can be made of for the table column 'name':
// the one top-level column of that name when it is a BYTE_ARRAY of strings or
// plain bytes that is not repeated. A column that is missing, nested, of
// another physical type, a decimal or the like, or that shares its name with
// another column gets no sketch.
struct KeyColumn {
  // The definition level of a value that is not NULL.
  int32_t maxDefinitionLevel{0};
  int32_t typeLength{0};
};

std::optional<KeyColumn> findKeyColumn(
    const pq::FileMetaData& file,
    const std::string& name,
    bool caseInsensitive) {
  if (file.schema.empty()) {
    return std::nullopt;
  }
  const pq::SchemaElement* found{nullptr};
  for (const auto childIndex : file.schema.front().children_idx) {
    if (childIndex < 0 ||
        static_cast<size_t>(childIndex) >= file.schema.size()) {
      return std::nullopt;
    }
    const auto& element = file.schema[childIndex];
    if (fileColumnName(element.name, caseInsensitive) != name) {
      continue;
    }
    if (found != nullptr) {
      return std::nullopt;
    }
    found = &element;
  }
  if (found == nullptr || found->num_children != 0 ||
      found->type != pq::Type::BYTE_ARRAY ||
      found->repetition_type == pq::FieldRepetitionType::REPEATED) {
    return std::nullopt;
  }
  // The readers return such a column's bytes as they are. With another
  // annotation (a decimal, for one) the value the filter sees is not the
  // stored bytes.
  if (found->converted_type.has_value() &&
      *found->converted_type != pq::ConvertedType::UTF8) {
    return std::nullopt;
  }
  if (found->logical_type.has_value() &&
      found->logical_type->type != pq::LogicalType::STRING) {
    return std::nullopt;
  }
  return KeyColumn{
      .maxDefinitionLevel =
          found->repetition_type == pq::FieldRepetitionType::OPTIONAL ? 1 : 0,
      .typeLength = found->type_length,
  };
}

// The file offset of a row group as the cuDF reader assigns it to a split
// (rowGroupFileOffset() of CudfSplitReader.cpp). Here it only names the row
// group in the sketches' identity.
int64_t keySketchRowGroupOffset(const pq::RowGroup& rowGroup) {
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

// The chunk of the key column 'name' in 'rowGroup', or null when the row
// group has none or one that no sketch is made of.
const pq::ColumnChunk* findKeyChunk(
    const pq::RowGroup& rowGroup,
    const std::string& name,
    bool caseInsensitive) {
  const int chunkIndex = findColumnChunk(rowGroup, name, caseInsensitive);
  if (chunkIndex < 0) {
    return nullptr;
  }
  const auto& meta = rowGroup.columns[chunkIndex].meta_data;
  if (meta.type != pq::Type::BYTE_ARRAY || meta.data_page_offset < 0 ||
      meta.dictionary_page_offset < 0 || meta.total_compressed_size < 0 ||
      meta.total_uncompressed_size < 0) {
    return nullptr;
  }
  return &rowGroup.columns[chunkIndex];
}

// What the footer says about every row group of the key column 'name', for
// the lookup of its sketches. Empty when a row group has no chunk a sketch
// is made of: the file then has no sketches.
std::vector<KeySketchRowGroupIdentity> keyColumnIdentity(
    const pq::FileMetaData& file,
    const std::string& name,
    bool caseInsensitive) {
  std::vector<KeySketchRowGroupIdentity> identity;
  identity.reserve(file.row_groups.size());
  for (const auto& rowGroup : file.row_groups) {
    const auto* chunk = findKeyChunk(rowGroup, name, caseInsensitive);
    if (chunk == nullptr) {
      return {};
    }
    identity.push_back(
        {.fileOffset = keySketchRowGroupOffset(rowGroup),
         .numRows = rowGroup.num_rows,
         .chunkCompressedBytes = chunk->meta_data.total_compressed_size});
  }
  return identity;
}

// The chunks keyColumnIdentity() found, in the form a build request takes.
std::vector<KeySketchChunk> keyColumnChunks(
    const pq::FileMetaData& file,
    const std::string& name,
    bool caseInsensitive) {
  std::vector<KeySketchChunk> chunks;
  chunks.reserve(file.row_groups.size());
  for (const auto& rowGroup : file.row_groups) {
    const auto* column = findKeyChunk(rowGroup, name, caseInsensitive);
    if (column == nullptr) {
      return {};
    }
    const auto& meta = column->meta_data;
    KeySketchChunk chunk;
    chunk.rowGroupFileOffset = keySketchRowGroupOffset(rowGroup);
    chunk.numRows = rowGroup.num_rows;
    // The first byte of the chunk, as cuDF computes it.
    chunk.offset = static_cast<uint64_t>(
        meta.dictionary_page_offset != 0
            ? std::min(meta.data_page_offset, meta.dictionary_page_offset)
            : meta.data_page_offset);
    chunk.compressedSize = static_cast<uint64_t>(meta.total_compressed_size);
    chunk.uncompressedSize =
        static_cast<uint64_t>(meta.total_uncompressed_size);
    // cuDF's codec enumerators carry the values of the Parquet enum.
    chunk.codec = static_cast<int32_t>(meta.codec);
    chunk.numValues = meta.num_values;
    chunk.dictionaryPageOffset = meta.dictionary_page_offset;
    chunk.dataPageOffset = meta.data_page_offset;
    if (meta.statistics.null_count.has_value() &&
        *meta.statistics.null_count >= 0) {
      chunk.numNulls = *meta.statistics.null_count;
    }
    if (meta.encoding_stats.has_value()) {
      // The footer may already list a kind of page no sketch is made of. The
      // chunk's bytes need not be read to find it.
      for (const auto& pageStats : *meta.encoding_stats) {
        if (pageStats.count <= 0) {
          continue;
        }
        if (pageStats.page_type == pq::PageType::DATA_PAGE_V2) {
          chunk.knownRefusal = KeySketchRefusal::kDataPageV2;
        } else if (pageStats.page_type == pq::PageType::INDEX_PAGE) {
          chunk.knownRefusal = KeySketchRefusal::kIndexPage;
        }
      }
    }
    chunks.push_back(std::move(chunk));
  }
  return chunks;
}

} // namespace

std::vector<cudf::size_type> pruneRowGroupsWithKeySketches(
    const pq::FileMetaData& file,
    const std::vector<cudf::size_type>& rowGroups,
    const KeySketchPruning& pruning,
    const ParquetFooterKey& fileVersion,
    KeySketchPruneStats& stats) {
  auto kept = rowGroups;
  auto& cache = ParquetKeySketchCache::instance();
  for (const auto& hint : pruning.hints->columns) {
    if (kept.empty()) {
      break;
    }
    const auto keyColumn =
        findKeyColumn(file, hint.name, pruning.caseInsensitiveColumnNames);
    const auto identity = keyColumn.has_value()
        ? keyColumnIdentity(
              file, hint.name, pruning.caseInsensitiveColumnNames)
        : std::vector<KeySketchRowGroupIdentity>{};
    if (identity.empty()) {
      ++stats.numUnsupportedColumns;
      continue;
    }
    KeySketchKey key{
        .path = fileVersion.path,
        .fileSize = fileVersion.fileSize,
        .modificationTime = fileVersion.modificationTime,
        .column = hint.name,
    };
    const auto lookup = cache.find(key, identity);
    if (lookup.stale) {
      ++stats.numStale;
    }
    if (lookup.sketches == nullptr) {
      ++stats.numMisses;
      stats.misses.push_back(
          {.key = std::move(key),
           .maxDefinitionLevel = keyColumn->maxDefinitionLevel,
           .typeLength = keyColumn->typeLength});
      continue;
    }
    ++stats.numHits;
    const auto& sketches = *lookup.sketches;
    const auto numBefore = kept.size();
    std::erase_if(kept, [&](cudf::size_type rowGroup) {
      if (rowGroup < 0 ||
          static_cast<size_t>(rowGroup) >= sketches.rowGroups.size()) {
        return false;
      }
      if (sketches.rowGroups[rowGroup].sketch == nullptr) {
        ++stats.numWithoutSketch;
        return false;
      }
      ++stats.numTested;
      return keySketchRulesOut(
          sketches, static_cast<size_t>(rowGroup), hint.literalHashes);
    });
    stats.numSkipped += static_cast<int64_t>(numBefore - kept.size());
  }
  return kept;
}

KeySketchRequestStats requestKeySketchBuilds(
    const pq::FileMetaData& file,
    const KeySketchPruning& pruning,
    bool cacheable,
    std::span<const KeySketchMiss> misses) {
  KeySketchRequestStats stats;
  for (const auto& miss : misses) {
    if (pruning.builder == nullptr) {
      ++stats.numRefusedDisabled;
      continue;
    }
    const auto submitted =
        pruning.builder->submit(miss.key, pruning.cacheBytes, [&]() {
          KeySketchBuildRequest request;
          request.chunks = keyColumnChunks(
              file, miss.key.column, pruning.caseInsensitiveColumnNames);
          request.maxDefinitionLevel = miss.maxDefinitionLevel;
          request.bitsPerKey = pruning.bitsPerKey;
          request.maxChunkBytes = pruning.maxChunkBytes;
          request.decompressedCache = pruning.decompressedCache && cacheable;
          if (request.decompressedCache && pruning.splitPageRows != 0) {
            // findKeyColumn admits only top-level, non-repeated BYTE_ARRAY.
            request.splitOptions = {
                .physicalType = static_cast<int32_t>(pq::Type::BYTE_ARRAY),
                .typeLength = miss.typeLength,
                .maxDefinitionLevel = miss.maxDefinitionLevel,
                .maxRepetitionLevel = 0,
                .targetRows = pruning.splitPageRows,
                .verify = pruning.verifySplitPages};
          }
          return request;
        });
    switch (submitted) {
      case ParquetKeySketchBuilder::Submit::kQueued:
        if (stats.numRequested == 0) {
          stats.firstColumn = miss.key.column;
        }
        ++stats.numRequested;
        break;
      case ParquetKeySketchBuilder::Submit::kAlreadyRequested:
        break;
      case ParquetKeySketchBuilder::Submit::kQueueFull:
        ++stats.numRefusedQueueFull;
        break;
      case ParquetKeySketchBuilder::Submit::kFailedBefore:
        ++stats.numRefusedFailedBefore;
        break;
      case ParquetKeySketchBuilder::Submit::kDisabled:
        ++stats.numRefusedDisabled;
        break;
    }
  }
  return stats;
}

} // namespace facebook::velox::cudf_velox::connector::hive
