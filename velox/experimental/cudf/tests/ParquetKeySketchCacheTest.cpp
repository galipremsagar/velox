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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {

using BuildStart = ParquetKeySketchCache::BuildStart;

KeySketchKey keyOf(const std::string& path, const std::string& column = "id") {
  return KeySketchKey{
      .path = path,
      .fileSize = 1'000,
      .modificationTime = 7,
      .column = column};
}

// What a footer says about a file of 'numRowGroups' row groups.
std::vector<KeySketchRowGroupIdentity> identityOf(size_t numRowGroups) {
  std::vector<KeySketchRowGroupIdentity> identity;
  for (size_t i = 0; i < numRowGroups; ++i) {
    identity.push_back(
        {.fileOffset = static_cast<int64_t>(4 + 1'000 * i),
         .numRows = 100,
         .chunkCompressedBytes = 500});
  }
  return identity;
}

// The sketches of a file that 'identity' describes, each of 'numKeys' keys.
std::shared_ptr<const FileColumnKeySketch> sketchesOf(
    const std::vector<KeySketchRowGroupIdentity>& identity,
    uint64_t numKeys = 100) {
  auto sketches = std::make_shared<FileColumnKeySketch>();
  for (const auto& rowGroup : identity) {
    sketches->rowGroups.push_back(
        {.fileOffset = rowGroup.fileOffset,
         .numRows = rowGroup.numRows,
         .chunkCompressedBytes = rowGroup.chunkCompressedBytes,
         .numNulls = 0,
         .refusal = KeySketchRefusal::kNone,
         .sketch = std::make_shared<KeySketch>(numKeys, 26.4)});
  }
  return sketches;
}

constexpr uint64_t kNoLimit = 1ULL << 40;

} // namespace

TEST(ParquetKeySketchCacheTest, findReturnsWhatWasInserted) {
  ParquetKeySketchCache cache;
  const auto identity = identityOf(3);
  EXPECT_EQ(cache.find(keyOf("a"), identity).sketches, nullptr);

  const auto sketches = sketchesOf(identity);
  EXPECT_EQ(cache.insert(keyOf("a"), sketches, kNoLimit), 0U);
  const auto found = cache.find(keyOf("a"), identity);
  EXPECT_EQ(found.sketches, sketches);
  EXPECT_FALSE(found.stale);

  // Another path, size, modification time or column is another key.
  EXPECT_EQ(cache.find(keyOf("b"), identity).sketches, nullptr);
  EXPECT_EQ(cache.find(keyOf("a", "other"), identity).sketches, nullptr);
  auto otherSize = keyOf("a");
  otherSize.fileSize = 1'001;
  EXPECT_EQ(cache.find(otherSize, identity).sketches, nullptr);
  auto otherTime = keyOf("a");
  otherTime.modificationTime = 8;
  EXPECT_EQ(cache.find(otherTime, identity).sketches, nullptr);
  auto noTime = keyOf("a");
  noTime.modificationTime.reset();
  EXPECT_EQ(cache.find(noTime, identity).sketches, nullptr);

  const auto stats = cache.stats();
  EXPECT_EQ(stats.numEntries, 1U);
  EXPECT_EQ(stats.bytes, sketches->bytes());
  EXPECT_EQ(stats.numHits, 1U);
  EXPECT_EQ(stats.numMisses, 6U);
  EXPECT_EQ(stats.numInserts, 1U);
  EXPECT_EQ(stats.numStale, 0U);
}

TEST(ParquetKeySketchCacheTest, sketchesOfAnotherFileAreDropped) {
  // The same path, size and modification time, but a footer that describes
  // other row groups: the sketches were built from another file.
  const auto identity = identityOf(3);
  const auto changed = [&](auto change) {
    auto other = identity;
    change(other);
    return other;
  };
  const std::vector<std::vector<KeySketchRowGroupIdentity>> others{
      changed([](auto& other) { other[1].numRows = 101; }),
      changed([](auto& other) { other[2].fileOffset += 1; }),
      changed([](auto& other) { other[0].chunkCompressedBytes = 499; }),
      changed([](auto& other) { other.pop_back(); }),
      changed([](auto& other) { other.push_back(other.back()); }),
  };
  for (const auto& other : others) {
    ParquetKeySketchCache cache;
    cache.insert(keyOf("a"), sketchesOf(identity), kNoLimit);
    const auto lookup = cache.find(keyOf("a"), other);
    EXPECT_EQ(lookup.sketches, nullptr);
    EXPECT_TRUE(lookup.stale);
    // Gone, also for the footer they were built from.
    EXPECT_EQ(cache.find(keyOf("a"), identity).sketches, nullptr);
    const auto stats = cache.stats();
    EXPECT_EQ(stats.numStale, 1U);
    EXPECT_EQ(stats.numEntries, 0U);
    EXPECT_EQ(stats.bytes, 0U);
    // A build of the file column may start again.
    EXPECT_EQ(cache.tryStartBuild(keyOf("a"), 8, 3), BuildStart::kStarted);
  }
}

TEST(ParquetKeySketchCacheTest, leastRecentlyUsedGoFirst) {
  ParquetKeySketchCache cache;
  const auto identity = identityOf(2);
  // Room for three file columns of this size.
  const auto capacity = 3 * sketchesOf(identity)->bytes();
  for (const auto* path : {"a", "b", "c"}) {
    EXPECT_EQ(cache.insert(keyOf(path), sketchesOf(identity), capacity), 0U);
  }
  // "a" is used, so "b" is the least recently used.
  const auto held = cache.find(keyOf("a"), identity).sketches;
  ASSERT_NE(held, nullptr);
  EXPECT_EQ(cache.insert(keyOf("d"), sketchesOf(identity), capacity), 1U);
  EXPECT_EQ(cache.find(keyOf("b"), identity).sketches, nullptr);
  EXPECT_NE(cache.find(keyOf("c"), identity).sketches, nullptr);
  EXPECT_NE(cache.find(keyOf("d"), identity).sketches, nullptr);
  EXPECT_EQ(cache.find(keyOf("a"), identity).sketches, held);
  EXPECT_EQ(cache.stats().bytes, capacity);

  // Sketches that do not fit by themselves are not cached and drop nothing.
  EXPECT_EQ(
      cache.insert(keyOf("large"), sketchesOf(identityOf(100)), capacity), 0U);
  EXPECT_EQ(cache.find(keyOf("large"), identityOf(100)).sketches, nullptr);
  EXPECT_EQ(cache.stats().numEntries, 3U);

  // Three more push out the three that are left, "a" last. Sketches a split
  // holds outlive their entry.
  for (const auto* path : {"e", "f", "g"}) {
    EXPECT_EQ(cache.insert(keyOf(path), sketchesOf(identity), capacity), 1U);
  }
  EXPECT_EQ(cache.find(keyOf("a"), identity).sketches, nullptr);
  ASSERT_EQ(held->rowGroups.size(), 2U);
  EXPECT_NE(held->rowGroups[0].sketch, nullptr);

  // A capacity of 0 caches nothing.
  EXPECT_EQ(cache.insert(keyOf("h"), sketchesOf(identity), 0), 0U);
  EXPECT_EQ(cache.find(keyOf("h"), identity).sketches, nullptr);
  const auto stats = cache.stats();
  EXPECT_EQ(stats.numEntries, 3U);
  EXPECT_EQ(stats.bytes, capacity);
  EXPECT_EQ(stats.numEvictions, 4U);
}

TEST(ParquetKeySketchCacheTest, laterBuildReplacesTheEarlierOne) {
  ParquetKeySketchCache cache;
  const auto identity = identityOf(2);
  const auto first = sketchesOf(identity, 100);
  const auto second = sketchesOf(identity, 10'000);
  cache.insert(keyOf("a"), first, kNoLimit);
  cache.insert(keyOf("a"), second, kNoLimit);
  EXPECT_EQ(cache.find(keyOf("a"), identity).sketches, second);
  const auto stats = cache.stats();
  EXPECT_EQ(stats.numEntries, 1U);
  EXPECT_EQ(stats.bytes, second->bytes());
  EXPECT_EQ(stats.numEvictions, 0U);
}

TEST(ParquetKeySketchCacheTest, oneBuildPerFileColumn) {
  ParquetKeySketchCache cache;
  const auto identity = identityOf(1);
  EXPECT_EQ(cache.tryStartBuild(keyOf("a"), 2, 3), BuildStart::kStarted);
  EXPECT_EQ(cache.tryStartBuild(keyOf("a"), 2, 3), BuildStart::kPending);
  // Another column of the file is another build.
  EXPECT_EQ(
      cache.tryStartBuild(keyOf("a", "other"), 2, 3), BuildStart::kStarted);
  // No more than the bound wait or run.
  EXPECT_EQ(cache.tryStartBuild(keyOf("b"), 2, 3), BuildStart::kQueueFull);
  EXPECT_EQ(cache.stats().numPending, 2U);

  cache.insert(keyOf("a"), sketchesOf(identity), kNoLimit);
  cache.finishBuild(keyOf("a"), false);
  EXPECT_EQ(cache.tryStartBuild(keyOf("a"), 2, 3), BuildStart::kCached);
  EXPECT_EQ(cache.tryStartBuild(keyOf("b"), 2, 3), BuildStart::kStarted);
  EXPECT_EQ(cache.stats().numPending, 2U);
}

TEST(ParquetKeySketchCacheTest, failedBuildsAreNotTriedForever) {
  ParquetKeySketchCache cache;
  for (int attempt = 0; attempt < 3; ++attempt) {
    EXPECT_EQ(cache.tryStartBuild(keyOf("a"), 8, 3), BuildStart::kStarted);
    cache.finishBuild(keyOf("a"), true);
  }
  EXPECT_EQ(cache.tryStartBuild(keyOf("a"), 8, 3), BuildStart::kFailed);
  EXPECT_EQ(cache.stats().numFailedKeys, 1U);
  EXPECT_EQ(cache.stats().numPending, 0U);
  // Another file is not held back.
  EXPECT_EQ(cache.tryStartBuild(keyOf("b"), 8, 3), BuildStart::kStarted);
  // A build that ended without a verdict on the file does not count.
  cache.finishBuild(keyOf("b"), false);
  EXPECT_EQ(cache.tryStartBuild(keyOf("b"), 8, 3), BuildStart::kStarted);

  cache.clear();
  EXPECT_EQ(cache.tryStartBuild(keyOf("a"), 8, 3), BuildStart::kStarted);
  EXPECT_THAT(cache.stats().numFailedKeys, testing::Eq(0U));
}

TEST(ParquetKeySketchCacheTest, processCacheIsShared) {
  EXPECT_EQ(
      &ParquetKeySketchCache::instance(), &ParquetKeySketchCache::instance());
}

} // namespace facebook::velox::cudf_velox::connector::hive
