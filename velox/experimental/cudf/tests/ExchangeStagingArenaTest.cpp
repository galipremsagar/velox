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

#include "velox/experimental/cudf/exec/ExchangeStagingArena.h"

#include "velox/common/base/Exceptions.h"
#include "velox/common/base/tests/GTestUtils.h"

#include <gtest/gtest.h>

#include <atomic>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace facebook::velox::cudf_velox::test {
namespace {

constexpr size_t kMiB{size_t{1} << 20};
// The same for the counters, which are signed.
constexpr int64_t kCounterMiB{int64_t{1} << 20};

TEST(ExchangeStagingArenaTest, rangesAreFirstFit) {
  // 10 granules of 4 bytes; the 2 bytes behind them are not part of the
  // region.
  HostRangeAllocator ranges(42, 4);
  EXPECT_EQ(ranges.regionBytes(), size_t{40});
  EXPECT_EQ(ranges.numFreeRanges(), size_t{1});

  // A range is whole granules, one at least.
  const auto first = ranges.allocate(0);
  ASSERT_TRUE(first.has_value());
  EXPECT_EQ(first->offset, size_t{0});
  EXPECT_EQ(first->bytes, size_t{4});
  const auto second = ranges.allocate(9);
  ASSERT_TRUE(second.has_value());
  EXPECT_EQ(second->offset, size_t{4});
  EXPECT_EQ(second->bytes, size_t{12});
  const auto third = ranges.allocate(8);
  ASSERT_TRUE(third.has_value());
  EXPECT_EQ(third->offset, size_t{16});
  EXPECT_EQ(ranges.usedBytes(), size_t{24});

  // 16 bytes are left, behind the third range.
  EXPECT_FALSE(ranges.allocate(17).has_value());
  EXPECT_FALSE(ranges.allocate(41).has_value());

  // The gap the second range leaves is taken before the room at the end,
  // and only by a request that fits in it.
  ranges.free(second->offset);
  EXPECT_EQ(ranges.numFreeRanges(), size_t{2});
  const auto large = ranges.allocate(13);
  ASSERT_TRUE(large.has_value());
  EXPECT_EQ(large->offset, size_t{24});
  const auto small = ranges.allocate(5);
  ASSERT_TRUE(small.has_value());
  EXPECT_EQ(small->offset, size_t{4});
  EXPECT_EQ(small->bytes, size_t{8});
}

TEST(ExchangeStagingArenaTest, freedRangesMerge) {
  HostRangeAllocator ranges(40, 4);
  std::vector<size_t> offsets;
  for (int i = 0; i < 10; ++i) {
    const auto range = ranges.allocate(4);
    ASSERT_TRUE(range.has_value());
    offsets.push_back(range->offset);
  }
  EXPECT_EQ(ranges.numFreeRanges(), size_t{0});
  EXPECT_FALSE(ranges.allocate(1).has_value());

  // Every second range: five gaps, none next to another.
  for (int i = 0; i < 10; i += 2) {
    ranges.free(offsets[i]);
  }
  EXPECT_EQ(ranges.numFreeRanges(), size_t{5});
  EXPECT_FALSE(ranges.allocate(5).has_value());

  // A range between two gaps joins both; one at the end joins the gap
  // before it.
  ranges.free(offsets[1]);
  EXPECT_EQ(ranges.numFreeRanges(), size_t{4});
  ranges.free(offsets[9]);
  EXPECT_EQ(ranges.numFreeRanges(), size_t{4});
  const auto merged = ranges.allocate(12);
  ASSERT_TRUE(merged.has_value());
  EXPECT_EQ(merged->offset, size_t{0});
  ranges.free(merged->offset);

  for (int i = 3; i < 9; i += 2) {
    ranges.free(offsets[i]);
  }
  EXPECT_EQ(ranges.usedBytes(), size_t{0});
  EXPECT_EQ(ranges.numFreeRanges(), size_t{1});
  const auto whole = ranges.allocate(40);
  ASSERT_TRUE(whole.has_value());
  EXPECT_EQ(whole->offset, size_t{0});

  VELOX_ASSERT_THROW(ranges.free(4), "Not the offset of a range in use");
}

TEST(ExchangeStagingArenaTest, emptyRegion) {
  HostRangeAllocator ranges(3, 4);
  EXPECT_EQ(ranges.regionBytes(), size_t{0});
  EXPECT_FALSE(ranges.allocate(0).has_value());

  // An arena without bytes pins nothing and hands out nothing.
  ExchangeStagingArena arena(kMiB - 1);
  EXPECT_EQ(arena.allocate(1).data, nullptr);
  const auto counters = arena.counters();
  EXPECT_EQ(counters.regionBytes, 0);
  EXPECT_EQ(counters.numAllocations, 0);
  EXPECT_EQ(counters.numRefusals, 0);
}

TEST(ExchangeStagingArenaTest, buffersOfThePinnedRegion) {
  ExchangeStagingArena arena(8 * kMiB);
  // Nothing is pinned before the first buffer.
  EXPECT_EQ(arena.counters().regionBytes, 0);

  const auto first = arena.allocate(3 * kMiB - 100);
  ASSERT_NE(first.data, nullptr);
  EXPECT_EQ(first.bytes, 3 * kMiB);
  EXPECT_EQ(arena.counters().regionBytes, 8 * kCounterMiB);
  std::memset(first.data, 0x5a, first.bytes);

  // 5 MiB are left.
  EXPECT_EQ(arena.allocate(5 * kMiB + 1).data, nullptr);
  const auto second = arena.allocate(5 * kMiB);
  ASSERT_NE(second.data, nullptr);
  EXPECT_EQ(second.data, first.data + 3 * kMiB);
  std::memset(second.data, 0xa5, second.bytes);
  EXPECT_EQ(first.data[first.bytes - 1], 0x5a);
  EXPECT_EQ(arena.allocate(1).data, nullptr);

  auto counters = arena.counters();
  EXPECT_EQ(counters.numAllocations, 2);
  EXPECT_EQ(counters.numRefusals, 2);
  EXPECT_EQ(counters.usedBytes, 8 * kCounterMiB);
  EXPECT_EQ(counters.peakUsedBytes, 8 * kCounterMiB);

  // A freed buffer is handed out again, at the same place.
  arena.free(first.data);
  arena.free(nullptr);
  const auto third = arena.allocate(kMiB);
  ASSERT_NE(third.data, nullptr);
  EXPECT_EQ(third.data, first.data);
  arena.free(third.data);
  arena.free(second.data);

  counters = arena.counters();
  EXPECT_EQ(counters.usedBytes, 0);
  EXPECT_EQ(counters.peakUsedBytes, 8 * kCounterMiB);
  const auto whole = arena.allocate(8 * kMiB);
  ASSERT_NE(whole.data, nullptr);
  EXPECT_EQ(whole.data, first.data);
  arena.free(whole.data);
}

TEST(ExchangeStagingArenaTest, concurrentBuffersDoNotOverlap) {
  constexpr int kNumThreads{8};
  constexpr int kNumRounds{400};
  ExchangeStagingArena arena(24 * kMiB);
  // The calling thread has the CUDA context the pinning needs.
  const auto warm = arena.allocate(1);
  ASSERT_NE(warm.data, nullptr);
  arena.free(warm.data);

  std::atomic<int> numMismatches{0};
  std::atomic<int> numBuffers{0};
  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);
  for (int t = 0; t < kNumThreads; ++t) {
    threads.emplace_back([&, t]() {
      std::mt19937 rng(1'000 + t);
      for (int round = 0; round < kNumRounds; ++round) {
        const size_t bytes = 1 + rng() % (4 * kMiB);
        const auto buffer = arena.allocate(bytes);
        if (buffer.data == nullptr) {
          // The arena is full: a batch would use pool memory.
          std::this_thread::yield();
          continue;
        }
        numBuffers.fetch_add(1);
        const auto mark = static_cast<uint8_t>(t * 16 + round % 16);
        // The first and the last byte of every granule of the buffer.
        for (size_t offset = 0; offset < buffer.bytes; offset += kMiB) {
          buffer.data[offset] = mark;
          buffer.data[offset + kMiB - 1] = mark;
        }
        std::this_thread::yield();
        for (size_t offset = 0; offset < buffer.bytes; offset += kMiB) {
          if (buffer.data[offset] != mark ||
              buffer.data[offset + kMiB - 1] != mark) {
            numMismatches.fetch_add(1);
          }
        }
        arena.free(buffer.data);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  EXPECT_EQ(numMismatches.load(), 0);
  EXPECT_GT(numBuffers.load(), kNumRounds);
  const auto counters = arena.counters();
  EXPECT_EQ(counters.usedBytes, 0);
  EXPECT_LE(counters.peakUsedBytes, 24 * kCounterMiB);
  EXPECT_EQ(counters.numAllocations, numBuffers.load() + 1);
}

} // namespace
} // namespace facebook::velox::cudf_velox::test
