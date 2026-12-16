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

#include "velox/experimental/cudf/connectors/hive/ParquetKeySketch.h"

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace facebook::velox::cudf_velox::connector::hive {

/// Identifies the sketches of one column of one version of a Parquet file.
/// The file part is that of ParquetFooterKey: a file rewritten under the same
/// path is another key as soon as its size or its modification time differs.
struct KeySketchKey {
  /// Path of the file as the split names it.
  std::string path;
  /// Size of the file in bytes.
  int64_t fileSize{0};
  /// Modification time of the file, when the split carries one.
  std::optional<int64_t> modificationTime;
  /// Name of the top-level file column as the reader resolves it: lower case
  /// when file column names are read as lower case.
  std::string column;

  bool operator==(const KeySketchKey& other) const = default;
};

/// Hashes a KeySketchKey for the cache's index.
struct KeySketchKeyHash {
  size_t operator()(const KeySketchKey& key) const;
};

/// What the footer in use says about one row group of a sketched column.
struct KeySketchRowGroupIdentity {
  /// File offset of the row group: the first page of its first column chunk.
  int64_t fileOffset{0};
  /// Rows of the row group.
  int64_t numRows{0};
  /// Compressed bytes of the sketched column chunk.
  int64_t chunkCompressedBytes{0};

  bool operator==(const KeySketchRowGroupIdentity& other) const = default;
};

/// Holds key sketches by file version and column, shared by every table scan
/// of the process and bounded by the bytes they take; the least recently
/// used go first. Also keeps the keys whose sketches are being built, so that
/// one file column is built once at a time, and the keys whose builds
/// failed, so that such a build is not tried forever.
///
/// A sketch is a property of an immutable file version. Losing one costs a
/// rebuild and never a wrong result: without a sketch a scan reads as it
/// does with the feature off. The sketches are immutable and handed out as
/// shared pointers, so a split keeps the sketches it tests alive after the
/// cache dropped them.
///
/// Thread-safe.
class ParquetKeySketchCache {
 public:
  using SketchPtr = std::shared_ptr<const FileColumnKeySketch>;

  /// The answer of find().
  struct Lookup {
    /// Null when the cache holds no sketches for the key and the footer.
    SketchPtr sketches;
    /// True when the cache held sketches of another file than the footer in
    /// use describes and dropped them.
    bool stale{false};
  };

  /// What tryStartBuild() decided.
  enum class BuildStart : uint8_t {
    /// The caller builds, and calls finishBuild() when it is done.
    kStarted,
    /// Another build of the key runs or waits.
    kPending,
    /// The cache holds sketches for the key.
    kCached,
    /// As many builds as allowed run or wait.
    kQueueFull,
    /// As many builds of the key as allowed have failed.
    kFailed,
  };

  /// Counters of a cache since it was created or last cleared, and what it
  /// holds now.
  struct Stats {
    /// File columns held.
    uint64_t numEntries{0};
    /// Bytes of the sketches held.
    uint64_t bytes{0};
    uint64_t numHits{0};
    uint64_t numMisses{0};
    uint64_t numInserts{0};
    /// File columns dropped to keep the byte bound.
    uint64_t numEvictions{0};
    /// File columns dropped because the footer in use did not match them.
    uint64_t numStale{0};
    /// Builds that run or wait.
    uint64_t numPending{0};
    /// Keys with a failed build.
    uint64_t numFailedKeys{0};
  };

  /// Returns the cache the table scans of this process share.
  static ParquetKeySketchCache& instance();

  /// Returns the sketches cached for 'key' when they were built from a file
  /// with exactly the row groups 'footerRowGroups', and makes them the most
  /// recently used. Sketches that do not match are dropped.
  Lookup find(
      const KeySketchKey& key,
      std::span<const KeySketchRowGroupIdentity> footerRowGroups);

  /// Caches 'sketches' for 'key', in place of older ones, and then drops the
  /// least recently used entries until the cache holds at most
  /// 'capacityBytes'. Returns how many were dropped. Sketches that take more
  /// than 'capacityBytes' are not cached, which also makes a capacity of 0
  /// turn the cache off.
  uint64_t insert(
      const KeySketchKey& key,
      SketchPtr sketches,
      uint64_t capacityBytes);

  /// Decides whether the caller builds the sketches of 'key': not while a
  /// build of the key is pending, while 'maxPending' builds are, when the
  /// cache holds sketches for the key or after 'maxFailures' failed builds
  /// of the key.
  BuildStart tryStartBuild(
      const KeySketchKey& key,
      size_t maxPending,
      uint32_t maxFailures);

  /// Ends the build that tryStartBuild() started for 'key'. 'failed' says
  /// that the build ended without a result for a reason that may not last.
  void finishBuild(const KeySketchKey& key, bool failed);

  /// Returns the counters and the current contents.
  Stats stats() const;

  /// Drops every sketch, every pending and failed mark and the counters.
  void clear();

 private:
  // Recency order of the cached keys, most recently used first. The keys
  // live in 'entries_', whose nodes never move.
  using RecencyList = std::list<const KeySketchKey*>;

  struct Entry {
    SketchPtr sketches;
    // FileColumnKeySketch::bytes() of 'sketches' when they were inserted.
    uint64_t bytes{0};
    RecencyList::iterator recency;
  };

  // The failed marks are dropped as a whole at this many keys, so that a
  // process that sees many unreadable files does not grow without bound. A
  // dropped mark costs the builds it stood for once more.
  static constexpr size_t kMaxFailedKeys = 1 << 16;

  mutable std::mutex mutex_;
  std::unordered_map<KeySketchKey, Entry, KeySketchKeyHash> entries_;
  RecencyList recency_;
  std::unordered_set<KeySketchKey, KeySketchKeyHash> pending_;
  // Failed builds per key.
  std::unordered_map<KeySketchKey, uint32_t, KeySketchKeyHash> failures_;
  // Sum of Entry::bytes over 'entries_'.
  uint64_t bytes_{0};
  uint64_t numHits_{0};
  uint64_t numMisses_{0};
  uint64_t numInserts_{0};
  uint64_t numEvictions_{0};
  uint64_t numStale_{0};
};

} // namespace facebook::velox::cudf_velox::connector::hive
