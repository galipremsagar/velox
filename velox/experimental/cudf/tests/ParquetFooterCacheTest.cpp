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

#include <cudf/io/parquet_schema.hpp>

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {

namespace pq = cudf::io::parquet;

// The cache is host-only: these tests build footers by hand and touch neither
// a file nor the device.
class ParquetFooterCacheTest : public testing::Test {
 protected:
  static constexpr uint64_t kFooterBytes = 1'000;

  // A footer of 'numRows' rows, which tells one footer from another.
  static ParquetFooterCache::FooterPtr makeFooter(int64_t numRows) {
    auto footer = std::make_shared<pq::FileMetaData>();
    footer->num_rows = numRows;
    return footer;
  }

  static ParquetFooterKey makeKey(
      const std::string& path,
      int64_t fileSize = 100,
      std::optional<int64_t> modificationTime = 7) {
    return ParquetFooterKey{
        .path = path,
        .fileSize = fileSize,
        .modificationTime = modificationTime,
    };
  }

  // Inserts 'footer' as kFooterBytes bytes under 'capacityBytes' and returns
  // what the cache serves for 'key' with the number of footers it dropped.
  std::pair<ParquetFooterCache::FooterPtr, uint64_t> insert(
      const ParquetFooterKey& key,
      ParquetFooterCache::FooterPtr footer,
      uint64_t capacityBytes) {
    uint64_t numEvicted{0};
    auto cached = cache_.insert(
        key, std::move(footer), kFooterBytes, capacityBytes, numEvicted);
    return {std::move(cached), numEvicted};
  }

  ParquetFooterCache cache_;
};

TEST_F(ParquetFooterCacheTest, hitAndMiss) {
  const auto key = makeKey("/data/a.parquet");
  EXPECT_EQ(cache_.find(key), nullptr);

  const auto footer = makeFooter(1);
  const auto [cached, numEvicted] = insert(key, footer, 10 * kFooterBytes);
  EXPECT_EQ(cached, footer);
  EXPECT_EQ(numEvicted, 0);
  // The cache hands out the footer it was given, not a copy of it.
  EXPECT_EQ(cache_.find(key), footer);
  EXPECT_EQ(cache_.find(makeKey("/data/b.parquet")), nullptr);

  const auto stats = cache_.stats();
  EXPECT_EQ(stats.numEntries, 1);
  EXPECT_EQ(stats.bytes, kFooterBytes);
  EXPECT_EQ(stats.numHits, 1);
  EXPECT_EQ(stats.numMisses, 2);
  EXPECT_EQ(stats.numInserts, 1);
  EXPECT_EQ(stats.numEvictions, 0);
}

// A file rewritten under the same path is another key once its size or its
// modification time differs, so it is never served its predecessor's footer;
// a split without a modification time does not match one that carries it.
TEST_F(ParquetFooterCacheTest, sizeAndModificationTimeAreTheFileVersion) {
  const auto key = makeKey("/data/a.parquet", 100, 7);
  const auto footer = makeFooter(1);
  insert(key, footer, 10 * kFooterBytes);

  EXPECT_EQ(cache_.find(makeKey("/data/a.parquet", 100, 7)), footer);
  EXPECT_EQ(cache_.find(makeKey("/data/a.parquet", 101, 7)), nullptr);
  EXPECT_EQ(cache_.find(makeKey("/data/a.parquet", 100, 8)), nullptr);
  EXPECT_EQ(
      cache_.find(makeKey("/data/a.parquet", 100, std::nullopt)), nullptr);
  // No modification time is not the same as modification time 0.
  const auto untimed = makeFooter(2);
  insert(
      makeKey("/data/a.parquet", 100, std::nullopt),
      untimed,
      10 * kFooterBytes);
  EXPECT_EQ(
      cache_.find(makeKey("/data/a.parquet", 100, std::nullopt)), untimed);
  EXPECT_EQ(cache_.find(makeKey("/data/a.parquet", 100, 0)), nullptr);

  // The rewritten file gets its own entry next to the old one.
  const auto rewritten = makeFooter(3);
  insert(makeKey("/data/a.parquet", 100, 8), rewritten, 10 * kFooterBytes);
  EXPECT_EQ(cache_.find(makeKey("/data/a.parquet", 100, 8)), rewritten);
  EXPECT_EQ(cache_.find(key), footer);
  EXPECT_EQ(cache_.stats().numEntries, 3);
}

TEST_F(ParquetFooterCacheTest, evictsLeastRecentlyUsedByBytes) {
  const uint64_t capacityBytes = 2 * kFooterBytes + kFooterBytes / 2;
  const auto a = makeFooter(1);
  const auto b = makeFooter(2);
  const auto c = makeFooter(3);
  insert(makeKey("a"), a, capacityBytes);
  insert(makeKey("b"), b, capacityBytes);
  // 'a' is now the more recently used of the two.
  EXPECT_EQ(cache_.find(makeKey("a")), a);

  const auto [cached, numEvicted] = insert(makeKey("c"), c, capacityBytes);
  EXPECT_EQ(cached, c);
  EXPECT_EQ(numEvicted, 1);
  EXPECT_EQ(cache_.find(makeKey("b")), nullptr);
  EXPECT_EQ(cache_.find(makeKey("a")), a);
  EXPECT_EQ(cache_.find(makeKey("c")), c);

  auto stats = cache_.stats();
  EXPECT_EQ(stats.numEntries, 2);
  EXPECT_EQ(stats.bytes, 2 * kFooterBytes);
  EXPECT_EQ(stats.numEvictions, 1);

  // An insert under a smaller bound shrinks the cache to it, keeping the
  // footer just inserted.
  const auto d = makeFooter(4);
  EXPECT_EQ(insert(makeKey("d"), d, kFooterBytes).second, 2);
  EXPECT_EQ(cache_.find(makeKey("d")), d);
  stats = cache_.stats();
  EXPECT_EQ(stats.numEntries, 1);
  EXPECT_EQ(stats.bytes, kFooterBytes);
  EXPECT_EQ(stats.numEvictions, 3);
}

// A split keeps the footer it holds after the cache dropped it.
TEST_F(ParquetFooterCacheTest, evictedFooterStaysWithItsHolders) {
  auto a = makeFooter(1);
  const std::weak_ptr<const pq::FileMetaData> weak = a;
  insert(makeKey("a"), a, kFooterBytes);
  EXPECT_EQ(insert(makeKey("b"), makeFooter(2), kFooterBytes).second, 1);
  ASSERT_FALSE(weak.expired());
  EXPECT_EQ(a->num_rows, 1);
  a.reset();
  EXPECT_TRUE(weak.expired());
}

TEST_F(ParquetFooterCacheTest, footerAboveTheBoundIsNotCached) {
  const auto kept = makeFooter(1);
  insert(makeKey("kept"), kept, kFooterBytes);

  // Too large for the bound: handed back, and nothing is dropped for it.
  const auto large = makeFooter(2);
  const auto [returned, numEvicted] =
      insert(makeKey("large"), large, kFooterBytes - 1);
  EXPECT_EQ(returned, large);
  EXPECT_EQ(numEvicted, 0);
  EXPECT_EQ(cache_.find(makeKey("large")), nullptr);
  EXPECT_EQ(cache_.find(makeKey("kept")), kept);

  // A bound of 0 is the cache turned off.
  EXPECT_EQ(insert(makeKey("off"), makeFooter(3), 0).second, 0);
  EXPECT_EQ(cache_.find(makeKey("off")), nullptr);
  EXPECT_EQ(cache_.stats().numEntries, 1);
}

// Two splits of a file that read its footer at the same time both offer it;
// the first one in is served to everyone from then on.
TEST_F(ParquetFooterCacheTest, firstInsertOfAKeyWins) {
  const auto key = makeKey("/data/a.parquet");
  const auto first = makeFooter(1);
  const auto second = makeFooter(1);
  EXPECT_EQ(insert(key, first, 10 * kFooterBytes).first, first);
  EXPECT_EQ(insert(key, second, 10 * kFooterBytes).first, first);
  EXPECT_EQ(cache_.find(key), first);

  const auto stats = cache_.stats();
  EXPECT_EQ(stats.numEntries, 1);
  EXPECT_EQ(stats.bytes, kFooterBytes);
  EXPECT_EQ(stats.numInserts, 1);
}

TEST_F(ParquetFooterCacheTest, clear) {
  insert(makeKey("a"), makeFooter(1), 10 * kFooterBytes);
  EXPECT_NE(cache_.find(makeKey("a")), nullptr);
  cache_.clear();
  EXPECT_EQ(cache_.find(makeKey("a")), nullptr);

  const auto stats = cache_.stats();
  EXPECT_EQ(stats.numEntries, 0);
  EXPECT_EQ(stats.bytes, 0);
  EXPECT_EQ(stats.numHits, 0);
  EXPECT_EQ(stats.numMisses, 1);
  EXPECT_EQ(stats.numInserts, 0);
}

// The byte estimate follows what the footer holds: row groups, column
// chunks, statistics, the page index and long strings all add to it.
TEST_F(ParquetFooterCacheTest, estimateBytes) {
  pq::FileMetaData footer;
  const auto emptyBytes = ParquetFooterCache::estimateBytes(footer);
  EXPECT_GE(emptyBytes, sizeof(pq::FileMetaData));

  pq::SchemaElement root;
  root.name = "schema";
  root.children_idx = {1};
  pq::SchemaElement leaf;
  leaf.name = "a_column_name_too_long_for_the_small_string_buffer";
  footer.schema = {root, leaf};
  const auto schemaBytes = ParquetFooterCache::estimateBytes(footer);
  EXPECT_GE(
      schemaBytes,
      emptyBytes + 2 * sizeof(pq::SchemaElement) + leaf.name.size());

  pq::ColumnChunk chunk;
  chunk.meta_data.path_in_schema = {leaf.name};
  chunk.meta_data.statistics.min_value = std::vector<uint8_t>(64, 0);
  chunk.meta_data.statistics.max_value = std::vector<uint8_t>(64, 1);
  pq::RowGroup rowGroup;
  rowGroup.columns = {chunk};
  footer.row_groups = {rowGroup, rowGroup};
  const auto rowGroupBytes = ParquetFooterCache::estimateBytes(footer);
  EXPECT_GE(
      rowGroupBytes,
      schemaBytes +
          2 * (sizeof(pq::RowGroup) + sizeof(pq::ColumnChunk) + 2 * 64));

  // The page index of one column chunk: 100 pages with 32-byte bounds.
  auto& indexed = footer.row_groups.front().columns.front();
  indexed.offset_index = pq::OffsetIndex{};
  indexed.offset_index->page_locations.resize(100);
  indexed.column_index = pq::ColumnIndex{};
  indexed.column_index->null_pages.resize(100);
  indexed.column_index->min_values.assign(100, std::vector<uint8_t>(32, 0));
  indexed.column_index->max_values.assign(100, std::vector<uint8_t>(32, 1));
  const auto pageIndexBytes = ParquetFooterCache::estimateBytes(footer);
  EXPECT_GE(
      pageIndexBytes,
      rowGroupBytes + 100 * sizeof(pq::PageLocation) + 2 * 100 * 32);

  pq::KeyValue keyValue;
  keyValue.key = "org.apache.spark.sql.parquet.row.metadata";
  keyValue.value = std::string(4'096, 'x');
  footer.key_value_metadata = {keyValue};
  EXPECT_GE(ParquetFooterCache::estimateBytes(footer), pageIndexBytes + 4'096);
}

// Lookups and inserts from many threads keep the cache within its bound and
// its books balanced.
TEST_F(ParquetFooterCacheTest, concurrentUse) {
  constexpr int kNumThreads = 8;
  constexpr int kNumKeys = 64;
  constexpr int kNumRounds = 2'000;
  const uint64_t capacityBytes = 16 * kFooterBytes;

  std::atomic<uint64_t> numEvicted{0};
  std::atomic<uint64_t> numWrongFooters{0};
  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);
  for (int thread = 0; thread < kNumThreads; ++thread) {
    threads.emplace_back([&, thread] {
      for (int round = 0; round < kNumRounds; ++round) {
        const int file = (round * 7 + thread * 13) % kNumKeys;
        const auto key = makeKey("/data/" + std::to_string(file));
        auto footer = cache_.find(key);
        if (footer == nullptr) {
          uint64_t evicted{0};
          footer = cache_.insert(
              key, makeFooter(file), kFooterBytes, capacityBytes, evicted);
          numEvicted.fetch_add(evicted);
        }
        // A key is only ever served a footer made for it.
        if (footer == nullptr || footer->num_rows != file) {
          numWrongFooters.fetch_add(1);
        }
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }

  const auto stats = cache_.stats();
  EXPECT_EQ(numWrongFooters.load(), 0);
  EXPECT_LE(stats.bytes, capacityBytes);
  EXPECT_EQ(stats.bytes, stats.numEntries * kFooterBytes);
  EXPECT_EQ(stats.numEvictions, numEvicted.load());
  EXPECT_EQ(stats.numEntries, stats.numInserts - stats.numEvictions);
  EXPECT_EQ(
      stats.numHits + stats.numMisses,
      static_cast<uint64_t>(kNumThreads) * kNumRounds);
}

} // namespace
} // namespace facebook::velox::cudf_velox::connector::hive
