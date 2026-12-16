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

#include "velox/experimental/cudf/connectors/hive/ParquetKeySketchCache.h"

#include <functional>
#include <utility>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {

namespace {

// Folds 'value' into 'seed' (the boost::hash_combine mix).
size_t combineHash(size_t seed, size_t value) {
  return seed ^ (value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2));
}

// Whether 'sketches' were built from a file with exactly the row groups
// 'footerRowGroups'.
bool matchesFooter(
    const FileColumnKeySketch& sketches,
    std::span<const KeySketchRowGroupIdentity> footerRowGroups) {
  if (sketches.rowGroups.size() != footerRowGroups.size()) {
    return false;
  }
  for (size_t i = 0; i < footerRowGroups.size(); ++i) {
    const auto& built = sketches.rowGroups[i];
    const KeySketchRowGroupIdentity identity{
        .fileOffset = built.fileOffset,
        .numRows = built.numRows,
        .chunkCompressedBytes = built.chunkCompressedBytes,
    };
    if (identity != footerRowGroups[i]) {
      return false;
    }
  }
  return true;
}

} // namespace

size_t KeySketchKeyHash::operator()(const KeySketchKey& key) const {
  size_t hash = std::hash<std::string>{}(key.path);
  hash = combineHash(hash, std::hash<int64_t>{}(key.fileSize));
  hash = combineHash(hash, key.modificationTime.has_value() ? 1 : 0);
  hash = combineHash(
      hash, std::hash<int64_t>{}(key.modificationTime.value_or(0)));
  return combineHash(hash, std::hash<std::string>{}(key.column));
}

ParquetKeySketchCache& ParquetKeySketchCache::instance() {
  // Never destroyed: a build that still runs when the process exits must not
  // find the cache gone.
  static auto* const cache = new ParquetKeySketchCache();
  return *cache;
}

ParquetKeySketchCache::Lookup ParquetKeySketchCache::find(
    const KeySketchKey& key,
    std::span<const KeySketchRowGroupIdentity> footerRowGroups) {
  // Dropped after the lock: freeing the sketches of a file is many frees.
  SketchPtr stale;
  std::lock_guard<std::mutex> lock(mutex_);
  const auto it = entries_.find(key);
  if (it == entries_.end()) {
    ++numMisses_;
    return {};
  }
  if (!matchesFooter(*it->second.sketches, footerRowGroups)) {
    ++numStale_;
    ++numMisses_;
    bytes_ -= it->second.bytes;
    stale = std::move(it->second.sketches);
    recency_.erase(it->second.recency);
    entries_.erase(it);
    return {.sketches = nullptr, .stale = true};
  }
  ++numHits_;
  recency_.splice(recency_.begin(), recency_, it->second.recency);
  return {.sketches = it->second.sketches, .stale = false};
}

uint64_t ParquetKeySketchCache::insert(
    const KeySketchKey& key,
    SketchPtr sketches,
    uint64_t capacityBytes) {
  if (sketches == nullptr) {
    return 0;
  }
  const uint64_t sketchBytes = sketches->bytes();
  if (sketchBytes > capacityBytes) {
    return 0;
  }
  std::vector<SketchPtr> dropped;
  uint64_t numEvicted{0};
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto [it, inserted] = entries_.try_emplace(key);
    if (!inserted) {
      // A later build of the same file column replaces the earlier one.
      bytes_ -= it->second.bytes;
      dropped.push_back(std::move(it->second.sketches));
      recency_.erase(it->second.recency);
    }
    recency_.push_front(&it->first);
    it->second.sketches = std::move(sketches);
    it->second.bytes = sketchBytes;
    it->second.recency = recency_.begin();
    bytes_ += sketchBytes;
    ++numInserts_;
    // The new entry fits by itself, so the loop ends before reaching it.
    while (bytes_ > capacityBytes && recency_.size() > 1) {
      const auto victim = entries_.find(*recency_.back());
      bytes_ -= victim->second.bytes;
      dropped.push_back(std::move(victim->second.sketches));
      recency_.pop_back();
      entries_.erase(victim);
      ++numEvicted;
    }
    numEvictions_ += numEvicted;
  }
  return numEvicted;
}

ParquetKeySketchCache::BuildStart ParquetKeySketchCache::tryStartBuild(
    const KeySketchKey& key,
    size_t maxPending,
    uint32_t maxFailures) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (entries_.count(key) > 0) {
    return BuildStart::kCached;
  }
  if (pending_.count(key) > 0) {
    return BuildStart::kPending;
  }
  if (const auto it = failures_.find(key);
      it != failures_.end() && it->second >= maxFailures) {
    return BuildStart::kFailed;
  }
  if (pending_.size() >= maxPending) {
    return BuildStart::kQueueFull;
  }
  pending_.insert(key);
  return BuildStart::kStarted;
}

void ParquetKeySketchCache::finishBuild(const KeySketchKey& key, bool failed) {
  std::lock_guard<std::mutex> lock(mutex_);
  pending_.erase(key);
  if (!failed) {
    return;
  }
  if (failures_.size() >= kMaxFailedKeys && failures_.count(key) == 0) {
    failures_.clear();
  }
  ++failures_[key];
}

ParquetKeySketchCache::Stats ParquetKeySketchCache::stats() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return Stats{
      .numEntries = entries_.size(),
      .bytes = bytes_,
      .numHits = numHits_,
      .numMisses = numMisses_,
      .numInserts = numInserts_,
      .numEvictions = numEvictions_,
      .numStale = numStale_,
      .numPending = pending_.size(),
      .numFailedKeys = failures_.size(),
  };
}

void ParquetKeySketchCache::clear() {
  std::unordered_map<KeySketchKey, Entry, KeySketchKeyHash> dropped;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    dropped.swap(entries_);
    recency_.clear();
    pending_.clear();
    failures_.clear();
    bytes_ = 0;
    numHits_ = 0;
    numMisses_ = 0;
    numInserts_ = 0;
    numEvictions_ = 0;
    numStale_ = 0;
  }
}

} // namespace facebook::velox::cudf_velox::connector::hive
