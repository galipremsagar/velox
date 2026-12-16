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

#include <gtest/gtest.h>

#include <thread>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {

using Key = ParquetFooterCache::Key;

ParquetFooterCache::MetadataPtr makeFooter(int64_t numRows) {
  auto metadata = std::make_shared<ParquetFooterCache::Metadata>(1);
  metadata->front().num_rows = numRows;
  return metadata;
}

TEST(ParquetFooterCacheTest, fileVersion) {
  ParquetFooterCache cache(1 << 20);
  const Key key{{"a"}, 100, 7};
  EXPECT_EQ(cache.find(key), nullptr);
  const auto footer = makeFooter(1);
  cache.insert(key, footer);
  cache.insert(key, makeFooter(2));
  EXPECT_EQ(cache.find(key), footer);
  EXPECT_EQ(cache.find({{"b"}, 100, 7}), nullptr);
  EXPECT_EQ(cache.find({{"a"}, 101, 7}), nullptr);
  EXPECT_EQ(cache.find({{"a"}, 100, 8}), nullptr);
  EXPECT_EQ(cache.stats().numElements, 1);
}

TEST(ParquetFooterCacheTest, evictByBytes) {
  const Key a{{"a"}, 100, 7};
  const Key b{{"b"}, 100, 7};
  const Key c{{"c"}, 100, 7};
  ParquetFooterCache sample(1 << 20);
  sample.insert(a, makeFooter(1));
  const auto bytes = sample.stats().curSize;
  ASSERT_GT(bytes, 0);
  ParquetFooterCache cache(2 * bytes);
  cache.insert(a, makeFooter(1));
  cache.insert(b, makeFooter(2));
  const auto borrowed = cache.find(b);
  ASSERT_NE(borrowed, nullptr);
  ASSERT_NE(cache.find(a), nullptr);
  EXPECT_EQ(cache.insert(c, makeFooter(3)), 1);
  EXPECT_EQ(cache.stats().curSize, 2 * bytes);
  EXPECT_NE(cache.find(a), nullptr);
  EXPECT_EQ(cache.find(b), nullptr);
  EXPECT_EQ(borrowed->front().num_rows, 2);
  EXPECT_NE(cache.find(c), nullptr);

  // A large statistics payload must not displace the remaining entries.
  auto large = std::make_shared<ParquetFooterCache::Metadata>(1);
  large->front().row_groups.resize(1);
  auto& columns = large->front().row_groups.front().columns;
  columns.resize(1);
  columns.front().meta_data.statistics.min_value.emplace(3 * bytes, 0);
  EXPECT_EQ(cache.insert(b, large), 0);
  EXPECT_EQ(cache.find(b), nullptr);
  EXPECT_EQ(cache.stats().numElements, 2);
}

TEST(ParquetFooterCacheTest, concurrentReaders) {
  ParquetFooterCache cache(1 << 20);
  std::vector<std::thread> threads;
  for (int i = 0; i < 8; ++i) {
    threads.emplace_back([&] {
      for (int64_t row = 1; row <= 100; ++row) {
        const Key key{{"a"}, row, 7};
        cache.insert(key, makeFooter(row));
        auto entry = cache.find(key);
        ASSERT_NE(entry, nullptr);
        EXPECT_EQ(entry->front().num_rows, row);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  EXPECT_EQ(cache.stats().numElements, 100);
}

} // namespace
} // namespace facebook::velox::cudf_velox::connector::hive
