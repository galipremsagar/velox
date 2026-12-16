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

#include <cudf/io/parquet_schema.hpp>

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

namespace facebook::velox::cudf_velox::connector::hive {

/// Identifies one version of a Parquet file by what a split says about it. A
/// file rewritten under the same path is another key as soon as its size or
/// its modification time differs; a split that carries no modification time
/// is told apart by the size alone.
struct ParquetFooterKey {
  /// Path of the file as the split names it.
  std::string path;

  /// Size of the file in bytes.
  int64_t fileSize{0};

  /// Modification time of the file, when the split carries one.
  std::optional<int64_t> modificationTime;

  bool operator==(const ParquetFooterKey& other) const = default;
};

/// Hashes a ParquetFooterKey for the cache's index.
struct ParquetFooterKeyHash {
  size_t operator()(const ParquetFooterKey& key) const;
};

/// Patch 144: parsed Parquet footers by file version, shared by every GPU
/// table scan of the process and bounded by an estimate of the bytes they
/// hold; the least recently used footers go first.
///
/// A table of many small files is scheduled as several splits per file and
/// scanned by query after query, and every split used to read the file's tail
/// from storage and decode the footer (and the page index cuDF reads with it)
/// again. A cached footer costs a split one lookup. The footers are immutable
/// and handed out as shared pointers, so a split keeps its footer alive after
/// the cache evicted it and no reader copies one to look at it.
///
/// Thread-safe. Lookups and inserts take one mutex for a hash lookup and a
/// list splice; evicted footers are destroyed outside it.
class ParquetFooterCache {
 public:
  using FooterPtr = std::shared_ptr<const cudf::io::parquet::FileMetaData>;

  /// Counters of a cache since it was created or last cleared, and what it
  /// holds now.
  struct Stats {
    /// Footers held.
    uint64_t numEntries{0};
    /// Estimated bytes of the footers held.
    uint64_t bytes{0};
    /// Lookups that found a footer.
    uint64_t numHits{0};
    /// Lookups that found none.
    uint64_t numMisses{0};
    /// Footers added.
    uint64_t numInserts{0};
    /// Footers dropped to keep the byte bound.
    uint64_t numEvictions{0};
  };

  /// Returns the cache the GPU table scans of this process share.
  static ParquetFooterCache& instance();

  /// Returns the footer cached for 'key' and makes it the most recently used
  /// one, or nullptr when the cache holds none.
  FooterPtr find(const ParquetFooterKey& key);

  /// Caches 'footer', whose estimateBytes() is 'footerBytes', for 'key' and
  /// then drops the least recently used footers until the cache holds at most
  /// 'capacityBytes'; 'numEvicted' receives how many were dropped. Returns
  /// the footer the cache now serves for 'key': the one a concurrent caller
  /// inserted first when there is one, else 'footer'. A footer larger than
  /// 'capacityBytes' is returned without being cached, which also makes a
  /// capacity of 0 turn the cache off.
  FooterPtr insert(
      const ParquetFooterKey& key,
      FooterPtr footer,
      uint64_t footerBytes,
      uint64_t capacityBytes,
      uint64_t& numEvicted);

  /// Returns the counters and the current contents.
  Stats stats() const;

  /// Drops every footer and zeroes the counters.
  void clear();

  /// Estimates the host bytes 'footer' holds: the structs and the heap blocks
  /// of their vectors and strings, with a fixed allowance per block. Walks
  /// the whole footer, the page index included.
  static uint64_t estimateBytes(const cudf::io::parquet::FileMetaData& footer);

 private:
  // Recency order of the cached keys, most recently used first. The keys
  // live in 'entries_', whose nodes never move.
  using RecencyList = std::list<const ParquetFooterKey*>;

  struct Entry {
    FooterPtr footer;
    // The estimate the footer was inserted with.
    uint64_t bytes{0};
    RecencyList::iterator recency;
  };

  mutable std::mutex mutex_;
  std::unordered_map<ParquetFooterKey, Entry, ParquetFooterKeyHash> entries_;
  RecencyList recency_;
  // Sum of Entry::bytes over 'entries_'.
  uint64_t bytes_{0};
  uint64_t numHits_{0};
  uint64_t numMisses_{0};
  uint64_t numInserts_{0};
  uint64_t numEvictions_{0};
};

} // namespace facebook::velox::cudf_velox::connector::hive
