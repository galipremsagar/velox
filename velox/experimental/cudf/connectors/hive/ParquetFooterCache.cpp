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

#include "velox/experimental/cudf/connectors/hive/ParquetFooterCache.h"

#include <folly/hash/Hash.h>

#include <functional>
#include <utility>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {

namespace {

// What a heap block costs beyond the bytes asked for: the allocator's header
// and its rounding to a size class.
constexpr uint64_t kBlockOverheadBytes = 16;

uint64_t vectorBytes(const std::vector<bool>& values) {
  return values.capacity() == 0 ? 0
                                : values.capacity() / 8 + kBlockOverheadBytes;
}

// The heap block of 'values', not what its elements own.
template <typename T>
uint64_t vectorBytes(const std::vector<T>& values) {
  return values.capacity() == 0
      ? 0
      : values.capacity() * sizeof(T) + kBlockOverheadBytes;
}

// For std::optional and cuda::std::optional alike: the footer structs use
// both.
template <typename Optional>
uint64_t optionalVectorBytes(const Optional& values) {
  return values.has_value() ? vectorBytes(*values) : 0;
}

uint64_t stringBytes(const std::string& value) {
  // A short string lives inside the std::string object.
  return value.capacity() <= std::string().capacity()
      ? 0
      : value.capacity() + 1 + kBlockOverheadBytes;
}

uint64_t binaryValuesBytes(const std::vector<std::vector<uint8_t>>& values) {
  uint64_t bytes = vectorBytes(values);
  for (const auto& value : values) {
    bytes += vectorBytes(value);
  }
  return bytes;
}

uint64_t columnChunkBytes(const cudf::io::parquet::ColumnChunk& chunk) {
  uint64_t bytes = stringBytes(chunk.file_path);
  const auto& metadata = chunk.meta_data;
  bytes += vectorBytes(metadata.encodings);
  bytes += vectorBytes(metadata.path_in_schema);
  for (const auto& name : metadata.path_in_schema) {
    bytes += stringBytes(name);
  }
  bytes += optionalVectorBytes(metadata.statistics.max);
  bytes += optionalVectorBytes(metadata.statistics.min);
  bytes += optionalVectorBytes(metadata.statistics.max_value);
  bytes += optionalVectorBytes(metadata.statistics.min_value);
  bytes += optionalVectorBytes(metadata.encoding_stats);
  if (metadata.size_statistics.has_value()) {
    bytes += optionalVectorBytes(
        metadata.size_statistics->repetition_level_histogram);
    bytes += optionalVectorBytes(
        metadata.size_statistics->definition_level_histogram);
  }
  if (chunk.offset_index.has_value()) {
    bytes += vectorBytes(chunk.offset_index->page_locations);
    bytes += optionalVectorBytes(
        chunk.offset_index->unencoded_byte_array_data_bytes);
  }
  if (chunk.column_index.has_value()) {
    const auto& columnIndex = *chunk.column_index;
    bytes += vectorBytes(columnIndex.null_pages);
    bytes += binaryValuesBytes(columnIndex.min_values);
    bytes += binaryValuesBytes(columnIndex.max_values);
    bytes += optionalVectorBytes(columnIndex.null_counts);
    bytes += optionalVectorBytes(columnIndex.repetition_level_histogram);
    bytes += optionalVectorBytes(columnIndex.definition_level_histogram);
  }
  return bytes;
}

uint64_t estimateBytes(const cudf::io::parquet::FileMetaData& footer) {
  // The footer itself and the control block of its shared pointer.
  uint64_t bytes =
      sizeof(cudf::io::parquet::FileMetaData) + 2 * kBlockOverheadBytes;
  bytes += vectorBytes(footer.schema);
  for (const auto& element : footer.schema) {
    bytes += stringBytes(element.name);
    bytes += vectorBytes(element.children_idx);
  }
  bytes += vectorBytes(footer.row_groups);
  for (const auto& rowGroup : footer.row_groups) {
    bytes += vectorBytes(rowGroup.columns);
    for (const auto& chunk : rowGroup.columns) {
      bytes += columnChunkBytes(chunk);
    }
    bytes += optionalVectorBytes(rowGroup.sorting_columns);
  }
  bytes += vectorBytes(footer.key_value_metadata);
  for (const auto& keyValue : footer.key_value_metadata) {
    bytes += stringBytes(keyValue.key);
    if (keyValue.value.has_value()) {
      bytes += stringBytes(*keyValue.value);
    }
  }
  bytes += stringBytes(footer.created_by);
  bytes += optionalVectorBytes(footer.column_orders);
  return bytes;
}

} // namespace

size_t ParquetFooterCache::KeyHash::operator()(const Key& key) const {
  return folly::hash::hash_combine(
      std::hash<FileHandleKey>{}(key.file), key.fileSize, key.modificationTime);
}

ParquetFooterCache::MetadataPtr ParquetFooterCache::find(const Key& key) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto* value = cache_.get(key);
  if (value == nullptr) {
    return nullptr;
  }
  auto metadata = *value;
  cache_.release(key);
  return metadata;
}

size_t ParquetFooterCache::insert(const Key& key, MetadataPtr metadata) {
  VELOX_CHECK_NOT_NULL(metadata);
  VELOX_CHECK_EQ(metadata->size(), 1);
  // SimpleLRUCache keeps two copies of its key. Estimate variable-size
  // fields outside the lock, including statistics and nested page indexes.
  const auto bytes = estimateBytes(metadata->front()) + sizeof(Metadata) +
      2 * (sizeof(Key) + key.file.filename.size()) + sizeof(MetadataPtr);
  auto entry = std::make_unique<MetadataPtr>(std::move(metadata));
  std::lock_guard<std::mutex> lock(mutex_);
  const auto count = cache_.stats().numElements;
  if (!cache_.add(key, entry.get(), bytes)) {
    return 0;
  }
  entry.release();
  return count + 1 - cache_.stats().numElements;
}

SimpleLRUCacheStats ParquetFooterCache::stats() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return cache_.stats();
}

} // namespace facebook::velox::cudf_velox::connector::hive
