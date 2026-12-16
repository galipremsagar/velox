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

#include <functional>
#include <utility>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {

namespace {

// Folds 'value' into 'seed' (the boost::hash_combine mix).
size_t combineHash(size_t seed, size_t value) {
  return seed ^ (value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2));
}

} // namespace

size_t ParquetFooterKeyHash::operator()(const ParquetFooterKey& key) const {
  size_t hash = std::hash<std::string>{}(key.path);
  hash = combineHash(hash, std::hash<int64_t>{}(key.fileSize));
  hash = combineHash(hash, key.modificationTime.has_value() ? 1 : 0);
  return combineHash(
      hash, std::hash<int64_t>{}(key.modificationTime.value_or(0)));
}

ParquetFooterCache& ParquetFooterCache::instance() {
  static ParquetFooterCache cache;
  return cache;
}

ParquetFooterCache::FooterPtr ParquetFooterCache::find(
    const ParquetFooterKey& key) {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto it = entries_.find(key);
  if (it == entries_.end()) {
    ++numMisses_;
    return nullptr;
  }
  ++numHits_;
  recency_.splice(recency_.begin(), recency_, it->second.recency);
  return it->second.footer;
}

ParquetFooterCache::FooterPtr ParquetFooterCache::insert(
    const ParquetFooterKey& key,
    FooterPtr footer,
    uint64_t footerBytes,
    uint64_t capacityBytes,
    uint64_t& numEvicted) {
  numEvicted = 0;
  if (footer == nullptr || footerBytes > capacityBytes) {
    return footer;
  }
  // Freeing a footer is thousands of deallocations: the evicted ones are
  // released after the lock.
  std::vector<FooterPtr> evicted;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto [it, inserted] = entries_.try_emplace(key);
    if (!inserted) {
      // Another split of the file read the footer at the same time: the first
      // one in stays, so that the splits holding it keep sharing one object.
      recency_.splice(recency_.begin(), recency_, it->second.recency);
      return it->second.footer;
    }
    recency_.push_front(&it->first);
    it->second.footer = footer;
    it->second.bytes = footerBytes;
    it->second.recency = recency_.begin();
    bytes_ += footerBytes;
    ++numInserts_;
    // The new footer fits by itself, so the loop ends before reaching it.
    while (bytes_ > capacityBytes && recency_.size() > 1) {
      const auto victim = entries_.find(*recency_.back());
      bytes_ -= victim->second.bytes;
      evicted.push_back(std::move(victim->second.footer));
      recency_.pop_back();
      entries_.erase(victim);
    }
    numEvictions_ += evicted.size();
  }
  numEvicted = evicted.size();
  return footer;
}

ParquetFooterCache::Stats ParquetFooterCache::stats() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return Stats{
      .numEntries = entries_.size(),
      .bytes = bytes_,
      .numHits = numHits_,
      .numMisses = numMisses_,
      .numInserts = numInserts_,
      .numEvictions = numEvictions_,
  };
}

void ParquetFooterCache::clear() {
  std::unordered_map<ParquetFooterKey, Entry, ParquetFooterKeyHash> dropped;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    dropped.swap(entries_);
    recency_.clear();
    bytes_ = 0;
    numHits_ = 0;
    numMisses_ = 0;
    numInserts_ = 0;
    numEvictions_ = 0;
  }
}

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

} // namespace

uint64_t ParquetFooterCache::estimateBytes(
    const cudf::io::parquet::FileMetaData& footer) {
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

} // namespace facebook::velox::cudf_velox::connector::hive
