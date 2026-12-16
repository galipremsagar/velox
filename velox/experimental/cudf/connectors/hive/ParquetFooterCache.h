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

#pragma once

#include "velox/common/caching/FileHandle.h"
#include "velox/common/caching/SimpleLRUCache.h"

#include <cudf/io/parquet_schema.hpp>

#include <memory>
#include <mutex>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {

/// Parsed Parquet footers shared by splits of one Hive connector. Each
/// cache entry describes one file. Keep the vector returned by cuDF so a
/// reader can inspect a cached footer without copying its nested metadata.
class ParquetFooterCache {
 public:
  using Metadata = std::vector<cudf::io::parquet::FileMetaData>;
  using MetadataPtr = std::shared_ptr<const Metadata>;

  struct Key {
    FileHandleKey file;
    int64_t fileSize;
    int64_t modificationTime;

    bool operator==(const Key&) const = default;
  };

  explicit ParquetFooterCache(size_t maxBytes) : cache_(maxBytes) {}

  /// The caller can keep reading an entry after it is evicted.
  MetadataPtr find(const Key& key);

  /// Retains the first value for a key on concurrent misses. Returns the
  /// number of entries evicted to accommodate this footer.
  size_t insert(const Key& key, MetadataPtr metadata);

  SimpleLRUCacheStats stats() const;

 private:
  struct KeyHash {
    size_t operator()(const Key& key) const;
  };

  mutable std::mutex mutex_;
  SimpleLRUCache<Key, MetadataPtr, std::equal_to<Key>, KeyHash> cache_;
};

} // namespace facebook::velox::cudf_velox::connector::hive
