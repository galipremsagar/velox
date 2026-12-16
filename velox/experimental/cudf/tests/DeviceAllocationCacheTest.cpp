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

#include "velox/experimental/cudf/exec/DeviceAllocationCache.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <limits>
#include <mutex>
#include <new>
#include <optional>
#include <random>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace facebook::velox::cudf_velox {
namespace {

using StreamHandle = DeviceAllocationCache::StreamHandle;

constexpr std::size_t kAlignment = DeviceAllocationCache::kBlockAlignment;

// A stream handle that no other test of this binary uses: the cacheable
// streams are process-wide and never revoked.
StreamHandle newStream() {
  static std::atomic<std::uintptr_t> next{0x10000};
  return reinterpret_cast<StreamHandle>(next.fetch_add(0x100));
}

StreamHandle newCacheableStream() {
  const auto stream = newStream();
  DeviceAllocationCache::addCacheableStream(stream);
  return stream;
}

// A device resource without a device. Hands out addresses it never repeats,
// so a pointer a test sees twice was served from a list. Refuses, as a full
// device does, once its live bytes would pass a limit. Records what it is
// asked and fails the test when a free does not name the bytes and the
// alignment its block was allocated with. Its frees can be made to wait, or
// to run a callback first, to stand for a driver call that takes long.
class FakeUpstream : public DeviceAllocationCache::Upstream {
 public:
  // An allocation or a free as the upstream saw it.
  struct Call {
    StreamHandle stream;
    std::size_t bytes;
    std::size_t alignment;
    bool sync;

    bool operator==(const Call& other) const {
      return stream == other.stream && bytes == other.bytes &&
          alignment == other.alignment && sync == other.sync;
    }
  };

  void* allocate(StreamHandle stream, std::size_t bytes, std::size_t alignment)
      override {
    return serve(Call{stream, bytes, alignment, false});
  }

  void deallocate(
      StreamHandle stream,
      void* ptr,
      std::size_t bytes,
      std::size_t alignment) noexcept override {
    take(ptr, Call{stream, bytes, alignment, false});
  }

  void* allocateSync(std::size_t bytes, std::size_t alignment) override {
    return serve(Call{nullptr, bytes, alignment, true});
  }

  void deallocateSync(
      void* ptr,
      std::size_t bytes,
      std::size_t alignment) noexcept override {
    take(ptr, Call{nullptr, bytes, alignment, true});
  }

  // Refuses an allocation that would raise the live bytes past 'bytes'.
  void setLimit(int64_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    limitBytes_ = bytes;
  }

  // Makes every free wait until releaseFrees().
  void holdFrees() {
    std::lock_guard<std::mutex> lock(mutex_);
    freesHeld_ = true;
  }

  void releaseFrees() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      freesHeld_ = false;
    }
    freesReleased_.notify_all();
  }

  // Runs 'onFree' at the start of every free, on the thread that frees and
  // without a lock of this class held: what other threads do while a trim or
  // a flush returns its blocks.
  void setOnFree(std::function<void()> onFree) {
    std::lock_guard<std::mutex> lock(mutex_);
    onFree_ = std::move(onFree);
  }

  int64_t liveBytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return liveBytes_;
  }

  int64_t numRefusals() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return numRefusals_;
  }

  // Frees that wait for releaseFrees() now.
  int64_t numHeldFrees() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return numHeldFrees_;
  }

  int64_t numAllocations() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<int64_t>(allocations_.size());
  }

  int64_t numFrees() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<int64_t>(frees_.size());
  }

  std::vector<Call> allocations() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return allocations_;
  }

  std::vector<Call> frees() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return frees_;
  }

  // Forgets the recorded calls; the live blocks stay.
  void clearCalls() {
    std::lock_guard<std::mutex> lock(mutex_);
    allocations_.clear();
    frees_.clear();
  }

 private:
  void* serve(const Call& call) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (liveBytes_ + static_cast<int64_t>(call.bytes) > limitBytes_) {
      ++numRefusals_;
      throw std::bad_alloc();
    }
    allocations_.push_back(call);
    if (call.bytes == 0) {
      return nullptr;
    }
    nextAddress_ += 0x1000;
    void* ptr = reinterpret_cast<void*>(nextAddress_);
    live_.emplace(ptr, call);
    liveBytes_ += static_cast<int64_t>(call.bytes);
    return ptr;
  }

  void take(void* ptr, const Call& call) noexcept {
    std::function<void()> onFree;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      onFree = onFree_;
    }
    if (onFree) {
      onFree();
    }
    std::unique_lock<std::mutex> lock(mutex_);
    ++numHeldFrees_;
    freesReleased_.wait(lock, [&] { return !freesHeld_; });
    --numHeldFrees_;
    frees_.push_back(call);
    if (ptr == nullptr) {
      return;
    }
    const auto it = live_.find(ptr);
    if (it == live_.end()) {
      ADD_FAILURE() << "free of a block the upstream does not hold";
      return;
    }
    EXPECT_EQ(it->second.bytes, call.bytes);
    EXPECT_EQ(it->second.alignment, call.alignment);
    liveBytes_ -= static_cast<int64_t>(call.bytes);
    live_.erase(it);
  }

  mutable std::mutex mutex_;
  std::uintptr_t nextAddress_{0x100000};
  int64_t limitBytes_{std::numeric_limits<int64_t>::max()};
  int64_t liveBytes_{0};
  int64_t numRefusals_{0};
  int64_t numHeldFrees_{0};
  bool freesHeld_{false};
  std::condition_variable freesReleased_;
  std::function<void()> onFree_;
  std::unordered_map<void*, Call> live_;
  std::vector<Call> allocations_;
  std::vector<Call> frees_;
};

using Call = FakeUpstream::Call;

TEST(DeviceAllocationCacheTest, sizeClasses) {
  std::vector<int64_t> sizes;
  for (int32_t index = 0; index < 8; ++index) {
    sizes.push_back(
        static_cast<int64_t>(DeviceAllocationCache::classBytes(index)));
  }
  EXPECT_THAT(
      sizes,
      testing::ElementsAre(256, 512, 768, 1'024, 1'536, 2'048, 3'072, 4'096));

  // Every size up to 1 MiB lands in the smallest class that holds it, and a
  // block is at most half as large again as the request above the smallest
  // classes.
  for (std::size_t bytes = 1; bytes <= (std::size_t{1} << 20); ++bytes) {
    const auto index = DeviceAllocationCache::classIndex(bytes);
    const auto block = DeviceAllocationCache::classBytes(index);
    ASSERT_GE(block, bytes);
    if (index > 0) {
      ASSERT_LT(DeviceAllocationCache::classBytes(index - 1), bytes);
    }
    if (bytes > 512) {
      ASSERT_LT(block, bytes + bytes / 2 + 1);
    }
    ASSERT_EQ(block % DeviceAllocationCache::kBlockAlignment, std::size_t{0});
  }

  FakeUpstream upstream;
  {
    DeviceAllocationCache cache(&upstream, DeviceAllocationCache::Options{});
    EXPECT_EQ(cache.numClasses(), 28);
    EXPECT_EQ(cache.maxCachedBlockBytes(), std::size_t{4} << 20);
    EXPECT_EQ(cache.blockBytes(1, 16), std::size_t{256});
    EXPECT_EQ(cache.blockBytes(256, 256), std::size_t{256});
    EXPECT_EQ(cache.blockBytes(257, 8), std::size_t{512});
    EXPECT_EQ(cache.blockBytes(513, 1), std::size_t{768});
    EXPECT_EQ(cache.blockBytes(16'388, 256), std::size_t{24'576});
    constexpr std::size_t kLargest = std::size_t{4} << 20;
    EXPECT_EQ(cache.blockBytes(kLargest, 256), kLargest);
    // Not cacheable: above the largest block, nothing to allocate, or an
    // alignment the blocks do not provide.
    EXPECT_EQ(cache.blockBytes(kLargest + 1, 256), std::size_t{0});
    EXPECT_EQ(cache.blockBytes(0, 256), std::size_t{0});
    EXPECT_EQ(cache.blockBytes(1'000, 512), std::size_t{0});
    EXPECT_EQ(cache.blockBytes(1'000, 48), std::size_t{0});
    EXPECT_EQ(cache.blockBytes(1'000, 0), std::size_t{0});
  }
  {
    // A maximum between two class sizes takes the lower one.
    DeviceAllocationCache::Options options;
    options.maxBlockBytes = 1'000;
    DeviceAllocationCache cache(&upstream, options);
    EXPECT_EQ(cache.numClasses(), 3);
    EXPECT_EQ(cache.maxCachedBlockBytes(), std::size_t{768});
    EXPECT_EQ(cache.blockBytes(768, 256), std::size_t{768});
    EXPECT_EQ(cache.blockBytes(769, 256), std::size_t{0});
  }
  {
    // Below the smallest block nothing is cacheable.
    DeviceAllocationCache::Options options;
    options.maxBlockBytes = 100;
    DeviceAllocationCache cache(&upstream, options);
    EXPECT_EQ(cache.numClasses(), 0);
    EXPECT_EQ(cache.blockBytes(1, 256), std::size_t{0});
  }
}

TEST(DeviceAllocationCacheTest, reusesABlockOnItsStream) {
  FakeUpstream upstream;
  DeviceAllocationCache cache(&upstream, DeviceAllocationCache::Options{});
  const auto stream = newCacheableStream();

  // The upstream is asked for the class size at the blocks' alignment.
  void* first = cache.allocate(stream, 1'000, 16);
  ASSERT_NE(first, nullptr);
  EXPECT_THAT(
      upstream.allocations(),
      testing::ElementsAre(Call{stream, 1'024, kAlignment, false}));

  // The free stays in the cache, and the next request of the class on the
  // stream takes the block without an upstream call, whatever its exact size.
  cache.deallocate(stream, first, 1'000, 16);
  EXPECT_EQ(upstream.numFrees(), 0);
  EXPECT_EQ(cache.cachedBytes(), 1'024);
  void* second = cache.allocate(stream, 900, 8);
  EXPECT_EQ(second, first);
  EXPECT_EQ(upstream.numAllocations(), 1);
  EXPECT_EQ(cache.cachedBytes(), 0);

  // Another class on the same stream is a miss.
  void* other = cache.allocate(stream, 2'000, 16);
  EXPECT_NE(other, first);
  EXPECT_EQ(upstream.numAllocations(), 2);

  // The block freed last is handed out first.
  void* third = cache.allocate(stream, 1'024, 256);
  cache.deallocate(stream, second, 900, 8);
  cache.deallocate(stream, third, 1'024, 256);
  EXPECT_EQ(cache.allocate(stream, 1'001, 16), third);
  EXPECT_EQ(cache.allocate(stream, 1'002, 16), second);
  EXPECT_EQ(upstream.numAllocations(), 3);
  EXPECT_EQ(upstream.numFrees(), 0);

  const auto counts = cache.counters();
  EXPECT_EQ(counts.hits, 3);
  EXPECT_EQ(counts.misses, 3);
  EXPECT_EQ(counts.cachedFrees, 3);
  EXPECT_EQ(counts.cachedBlocks, 0);
  EXPECT_EQ(counts.numStreams, 1);

  cache.deallocate(stream, second, 1'002, 16);
  cache.deallocate(stream, third, 1'001, 16);
  cache.deallocate(stream, other, 2'000, 16);
  EXPECT_EQ(cache.counters().cachedBlocks, 3);
  EXPECT_EQ(cache.cachedBytes(), 2 * 1'024 + 2'048);
}

TEST(DeviceAllocationCacheTest, neverHandsABlockToAnotherStream) {
  FakeUpstream upstream;
  DeviceAllocationCache cache(&upstream, DeviceAllocationCache::Options{});
  const auto a = newCacheableStream();
  const auto b = newCacheableStream();

  void* onA = cache.allocate(a, 4'096, 256);
  cache.deallocate(a, onA, 4'096, 256);

  // The block freed on A is not for B: B's request goes upstream, on B.
  void* onB = cache.allocate(b, 4'096, 256);
  EXPECT_NE(onB, onA);
  EXPECT_THAT(
      upstream.allocations(),
      testing::ElementsAre(
          Call{a, 4'096, kAlignment, false},
          Call{b, 4'096, kAlignment, false}));
  EXPECT_EQ(cache.cachedBytes(), 4'096);

  // A block allocated on B and freed on A joins A's list: it is A's work it
  // is ordered behind.
  cache.deallocate(a, onB, 4'096, 256);
  EXPECT_EQ(upstream.numFrees(), 0);
  void* missOnB = cache.allocate(b, 4'096, 256);
  EXPECT_NE(missOnB, onA);
  EXPECT_NE(missOnB, onB);
  EXPECT_EQ(cache.allocate(a, 4'096, 256), onB);
  EXPECT_EQ(cache.allocate(a, 4'096, 256), onA);
  EXPECT_EQ(upstream.numAllocations(), 3);

  // A flush returns each block on the stream of its list.
  cache.deallocate(a, onA, 4'096, 256);
  cache.deallocate(b, onB, 4'096, 256);
  cache.deallocate(b, missOnB, 4'096, 256);
  upstream.clearCalls();
  EXPECT_EQ(cache.flush(), std::size_t{3});
  EXPECT_THAT(
      upstream.frees(),
      testing::UnorderedElementsAre(
          Call{a, 4'096, kAlignment, false},
          Call{b, 4'096, kAlignment, false},
          Call{b, 4'096, kAlignment, false}));
  EXPECT_EQ(upstream.liveBytes(), 0);
  EXPECT_EQ(cache.cachedBytes(), 0);
  EXPECT_EQ(cache.flush(), std::size_t{0});
  const auto counts = cache.counters();
  EXPECT_EQ(counts.flushes, 1);
  EXPECT_EQ(counts.flushedBlocks, 3);
}

TEST(DeviceAllocationCacheTest, streamsWithoutListsGoUpstreamWithTheClassSize) {
  FakeUpstream upstream;
  DeviceAllocationCache cache(&upstream, DeviceAllocationCache::Options{});
  const auto transient = newStream();
  EXPECT_FALSE(DeviceAllocationCache::isCacheableStream(transient));

  // A stream that was never declared has no lists: its allocation and its
  // free are upstream calls, with the class size, so that the block may be
  // freed on any stream later.
  void* block = cache.allocate(transient, 1'000, 16);
  cache.deallocate(transient, block, 1'000, 16);
  EXPECT_THAT(
      upstream.allocations(),
      testing::ElementsAre(Call{transient, 1'024, kAlignment, false}));
  EXPECT_THAT(
      upstream.frees(),
      testing::ElementsAre(Call{transient, 1'024, kAlignment, false}));
  EXPECT_EQ(cache.cachedBytes(), 0);

  // A declared stream gets its lists with its first allocation; a free that
  // arrives before goes upstream.
  const auto declared = newCacheableStream();
  EXPECT_TRUE(DeviceAllocationCache::isCacheableStream(declared));
  block = cache.allocate(transient, 3'000, 16);
  cache.deallocate(declared, block, 3'000, 16);
  EXPECT_EQ(upstream.numFrees(), 2);
  EXPECT_EQ(cache.cachedBytes(), 0);

  // A block allocated on a stream without lists and freed on one with lists
  // is cached there, with the class size it was allocated with.
  void* own = cache.allocate(declared, 100, 16);
  block = cache.allocate(transient, 3'000, 16);
  cache.deallocate(declared, block, 3'000, 16);
  EXPECT_EQ(upstream.numFrees(), 2);
  EXPECT_EQ(cache.cachedBytes(), 3'072);
  EXPECT_EQ(cache.allocate(declared, 2'500, 16), block);
  cache.deallocate(declared, block, 2'500, 16);
  cache.deallocate(declared, own, 100, 16);

  const auto counts = cache.counters();
  EXPECT_EQ(counts.uncachedStreamAllocations, 3);
  EXPECT_EQ(counts.uncachedStreamFrees, 2);
  EXPECT_EQ(counts.hits, 1);
  EXPECT_EQ(counts.misses, 1);
  EXPECT_EQ(counts.numStreams, 1);
}

TEST(DeviceAllocationCacheTest, requestsThatAreNotCacheablePassUnchanged) {
  FakeUpstream upstream;
  DeviceAllocationCache cache(&upstream, DeviceAllocationCache::Options{});
  const auto stream = newCacheableStream();
  constexpr std::size_t kLarge = (std::size_t{4} << 20) + 1;

  void* large = cache.allocate(stream, kLarge, 256);
  void* aligned = cache.allocate(stream, 1'000, 4'096);
  void* empty = cache.allocate(stream, 0, 256);
  EXPECT_EQ(empty, nullptr);
  cache.deallocate(stream, large, kLarge, 256);
  cache.deallocate(stream, aligned, 1'000, 4'096);
  cache.deallocate(stream, empty, 0, 256);
  // A null pointer with a size is the caller's affair, passed as it is.
  cache.deallocate(stream, nullptr, 1'000, 16);

  EXPECT_THAT(
      upstream.allocations(),
      testing::ElementsAre(
          Call{stream, kLarge, 256, false},
          Call{stream, 1'000, 4'096, false},
          Call{stream, 0, 256, false}));
  EXPECT_THAT(
      upstream.frees(),
      testing::ElementsAre(
          Call{stream, kLarge, 256, false},
          Call{stream, 1'000, 4'096, false},
          Call{stream, 0, 256, false},
          Call{stream, 1'000, 16, false}));
  EXPECT_EQ(cache.cachedBytes(), 0);
  EXPECT_EQ(cache.counters().bypassedAllocations, 3);
}

TEST(DeviceAllocationCacheTest, synchronousPathsUseTheClassSize) {
  FakeUpstream upstream;
  DeviceAllocationCache cache(&upstream, DeviceAllocationCache::Options{});
  const auto stream = newCacheableStream();

  // Neither path caches, but both name the class size, so a block may be
  // allocated on one path and freed on the other.
  void* sync = cache.allocateSync(1'000, 16);
  void* ordered = cache.allocate(stream, 5'000, 16);
  cache.deallocate(stream, sync, 1'000, 16);
  cache.deallocateSync(ordered, 5'000, 16);
  void* large = cache.allocateSync(std::size_t{8} << 20, 64);
  cache.deallocateSync(large, std::size_t{8} << 20, 64);
  cache.deallocateSync(nullptr, 0, 16);

  EXPECT_THAT(
      upstream.allocations(),
      testing::ElementsAre(
          Call{nullptr, 1'024, kAlignment, true},
          Call{stream, 6'144, kAlignment, false},
          Call{nullptr, std::size_t{8} << 20, 64, true}));
  EXPECT_THAT(
      upstream.frees(),
      testing::ElementsAre(
          Call{nullptr, 6'144, kAlignment, true},
          Call{nullptr, std::size_t{8} << 20, 64, true},
          Call{nullptr, 0, 16, true}));
  // The block that came from the synchronous path is in the stream's list.
  EXPECT_EQ(cache.cachedBytes(), 1'024);
  EXPECT_EQ(cache.allocate(stream, 1'024, 256), sync);
  cache.deallocate(stream, sync, 1'024, 256);
}

TEST(DeviceAllocationCacheTest, capsBoundTheCachedBytes) {
  FakeUpstream upstream;
  DeviceAllocationCache::Options options;
  options.streamBytes = 4'096;
  options.totalBytes = 6'144;
  DeviceAllocationCache cache(&upstream, options);
  const auto a = newCacheableStream();
  const auto b = newCacheableStream();

  std::vector<void*> onA;
  std::vector<void*> onB;
  for (int i = 0; i < 5; ++i) {
    onA.push_back(cache.allocate(a, 1'024, 256));
    onB.push_back(cache.allocate(b, 1'024, 256));
  }

  // Four blocks fill A's lists; the fifth goes upstream.
  for (auto* block : onA) {
    cache.deallocate(a, block, 1'024, 256);
  }
  EXPECT_EQ(cache.cachedBytes(), 4'096);
  EXPECT_THAT(
      upstream.frees(),
      testing::ElementsAre(Call{a, 1'024, kAlignment, false}));

  // B's lists have room, the cache as a whole for two more blocks only.
  for (auto* block : onB) {
    cache.deallocate(b, block, 1'024, 256);
  }
  EXPECT_EQ(cache.cachedBytes(), 6'144);
  EXPECT_EQ(upstream.numFrees(), 4);
  EXPECT_EQ(upstream.liveBytes(), 6'144);

  auto counts = cache.counters();
  EXPECT_EQ(counts.streamCapFrees, 1);
  EXPECT_EQ(counts.totalCapFrees, 3);
  EXPECT_EQ(counts.cachedFrees, 6);
  EXPECT_EQ(counts.cachedBlocks, 6);
  EXPECT_EQ(counts.cachedBytes, 6'144);

  // A hit makes room again.
  void* reused = cache.allocate(b, 1'024, 256);
  EXPECT_EQ(cache.cachedBytes(), 5'120);
  cache.deallocate(b, reused, 1'024, 256);
  EXPECT_EQ(cache.cachedBytes(), 6'144);
  EXPECT_EQ(upstream.numFrees(), 4);
}

TEST(DeviceAllocationCacheTest, trimsTheStreamsThatWereIdle) {
  FakeUpstream upstream;
  DeviceAllocationCache::Options options;
  options.idleMs = 1'000;
  DeviceAllocationCache cache(&upstream, options);
  const auto idle = newCacheableStream();
  const auto busy = newCacheableStream();
  constexpr int64_t kIdleNs = 1'000'000'000;
  const auto start = DeviceAllocationCache::nowNs();

  // Both streams are used at 'start'.
  EXPECT_EQ(cache.trimIdle(start), std::size_t{0});
  void* first = cache.allocate(idle, 1'000, 16);
  void* second = cache.allocate(idle, 70'000, 16);
  void* third = cache.allocate(busy, 1'000, 16);
  cache.deallocate(idle, first, 1'000, 16);
  cache.deallocate(idle, second, 70'000, 16);
  cache.deallocate(busy, third, 1'000, 16);
  EXPECT_EQ(cache.cachedBytes(), 1'024 + 98'304 + 1'024);

  // Half the idle time later only 'busy' is used again.
  EXPECT_EQ(cache.trimIdle(start + kIdleNs / 2), std::size_t{0});
  EXPECT_EQ(cache.allocate(busy, 1'000, 16), third);
  cache.deallocate(busy, third, 1'000, 16);

  // An idle time after 'start' nothing is trimmed: all that is known of
  // 'idle' is that it was not used since the call at half the idle time.
  EXPECT_EQ(cache.trimIdle(start + kIdleNs), std::size_t{0});

  // An idle time after that call the blocks of 'idle' return upstream, on its
  // stream and with their class sizes; those of 'busy' stay.
  upstream.clearCalls();
  EXPECT_EQ(cache.trimIdle(start + kIdleNs + kIdleNs / 2), std::size_t{2});
  EXPECT_THAT(
      upstream.frees(),
      testing::UnorderedElementsAre(
          Call{idle, 1'024, kAlignment, false},
          Call{idle, 98'304, kAlignment, false}));
  EXPECT_EQ(cache.cachedBytes(), 1'024);
  auto counts = cache.counters();
  EXPECT_EQ(counts.trims, 1);
  EXPECT_EQ(counts.trimmedBlocks, 2);

  // 'busy' follows once it has been idle for as long.
  EXPECT_EQ(cache.trimIdle(start + 2 * kIdleNs), std::size_t{1});
  EXPECT_EQ(cache.cachedBytes(), 0);
  EXPECT_EQ(upstream.liveBytes(), 0);
  counts = cache.counters();
  EXPECT_EQ(counts.trims, 2);
  EXPECT_EQ(counts.trimmedBlocks, 3);

  // A trimmed stream keeps its lists and caches again.
  void* again = cache.allocate(idle, 1'000, 16);
  cache.deallocate(idle, again, 1'000, 16);
  EXPECT_EQ(cache.allocate(idle, 1'000, 16), again);
  cache.deallocate(idle, again, 1'000, 16);
}

// A trim pass returns its blocks one upstream call after the other and may
// take longer than the idle time. A stream used while it runs or after it is
// in use, whatever the time the pass began at, and is trimmed only once it
// was idle for the idle time itself.
TEST(DeviceAllocationCacheTest, aLongTrimPassKeepsTheStreamsInUse) {
  FakeUpstream upstream;
  DeviceAllocationCache::Options options;
  options.idleMs = 1'000;
  DeviceAllocationCache cache(&upstream, options);
  const auto idle = newCacheableStream();
  const auto hot = newCacheableStream();
  const auto rotating = newCacheableStream();
  constexpr int64_t kTickNs = 250'000'000;
  const auto start = DeviceAllocationCache::nowNs();
  // Takes the stream's block and puts it back.
  const auto use = [&](StreamHandle stream) {
    void* block = cache.allocate(stream, 1'000, 16);
    cache.deallocate(stream, block, 1'000, 16);
    return block;
  };

  EXPECT_EQ(cache.trimIdle(start), std::size_t{0});
  use(idle);
  void* hotBlock = use(hot);
  void* rotatingBlock = use(rotating);

  // 'hot' is used after every tick, 'rotating' less often than a tick comes
  // and more often than the idle time.
  for (int64_t tick = 1; tick <= 4; ++tick) {
    EXPECT_EQ(cache.trimIdle(start + tick * kTickNs), std::size_t{0});
    EXPECT_EQ(use(hot), hotBlock);
    if (tick == 3) {
      EXPECT_EQ(use(rotating), rotatingBlock);
    }
  }

  // The pass that returns the block of 'idle' takes 1.5 s. Both other streams
  // are used while it runs, and 'hot' again after it.
  upstream.setOnFree([&] {
    upstream.setOnFree(nullptr);
    EXPECT_EQ(use(hot), hotBlock);
    EXPECT_EQ(use(rotating), rotatingBlock);
  });
  const auto longPass = start + 5 * kTickNs;
  upstream.clearCalls();
  EXPECT_EQ(cache.trimIdle(longPass), std::size_t{1});
  EXPECT_THAT(
      upstream.frees(),
      testing::ElementsAre(Call{idle, 1'024, kAlignment, false}));
  EXPECT_EQ(use(hot), hotBlock);

  // The ticks that follow the pass leave both alone: 'rotating' was used
  // some time in the 1.5 s before the first of them.
  const auto afterPass = longPass + 1'500'000'000;
  for (int64_t tick = 1; tick <= 4; ++tick) {
    EXPECT_EQ(cache.trimIdle(afterPass + tick * kTickNs), std::size_t{0});
    EXPECT_EQ(use(hot), hotBlock);
  }

  // An idle time after the first tick that found 'rotating' unused its block
  // returns; 'hot' keeps its own.
  upstream.clearCalls();
  EXPECT_EQ(cache.trimIdle(afterPass + 5 * kTickNs), std::size_t{1});
  EXPECT_THAT(
      upstream.frees(),
      testing::ElementsAre(Call{rotating, 1'024, kAlignment, false}));
  EXPECT_EQ(use(hot), hotBlock);
  const auto counts = cache.counters();
  EXPECT_EQ(counts.trims, 2);
  EXPECT_EQ(counts.trimmedBlocks, 2);
  EXPECT_EQ(counts.cachedBytes, 1'024);
}

TEST(DeviceAllocationCacheTest, neverTrimsWithoutAnIdleTime) {
  FakeUpstream upstream;
  DeviceAllocationCache::Options options;
  options.idleMs = 0;
  DeviceAllocationCache cache(&upstream, options);
  const auto stream = newCacheableStream();
  void* block = cache.allocate(stream, 1'000, 16);
  cache.deallocate(stream, block, 1'000, 16);
  EXPECT_EQ(
      cache.trimIdle(DeviceAllocationCache::nowNs() + 3'600'000'000'000),
      std::size_t{0});
  EXPECT_EQ(cache.cachedBytes(), 1'024);
}

TEST(DeviceAllocationCacheTest, aRefusalFlushesEveryCacheAndIsTriedAgain) {
  FakeUpstream upstream;
  DeviceAllocationCache cache(&upstream, DeviceAllocationCache::Options{});
  DeviceAllocationCache other(&upstream, DeviceAllocationCache::Options{});
  const auto a = newCacheableStream();
  const auto b = newCacheableStream();
  const auto start = DeviceAllocationCache::nowNs();
  cache.trimIdle(start);
  other.trimIdle(start);

  // 2 KiB cached in one cache and 1 KiB in the other fill a 4 KiB device to
  // three quarters.
  void* first = cache.allocate(a, 2'048, 256);
  void* second = other.allocate(b, 1'024, 256);
  cache.deallocate(a, first, 2'048, 256);
  other.deallocate(b, second, 1'024, 256);
  upstream.setLimit(4'096);
  EXPECT_EQ(upstream.liveBytes(), 3'072);
  EXPECT_EQ(DeviceAllocationCache::processCachedBytes(), 3'072);

  // A 4 KiB request does not fit beside them: the refusal returns the blocks
  // of both caches and the second attempt is served.
  upstream.clearCalls();
  void* large = cache.allocate(b, 4'096, 256);
  ASSERT_NE(large, nullptr);
  EXPECT_THAT(
      upstream.frees(),
      testing::UnorderedElementsAre(
          Call{a, 2'048, kAlignment, false},
          Call{b, 1'024, kAlignment, false}));
  EXPECT_EQ(upstream.liveBytes(), 4'096);
  EXPECT_EQ(DeviceAllocationCache::processCachedBytes(), 0);
  auto counts = cache.counters();
  EXPECT_EQ(counts.refusals, 1);
  EXPECT_EQ(counts.flushes, 1);
  EXPECT_EQ(other.counters().flushes, 1);

  // With nothing cached the refusal reaches the caller as it was thrown,
  // from either path and for a request that is not cacheable too.
  EXPECT_THROW((void)cache.allocate(a, 1'000, 16), std::bad_alloc);
  EXPECT_THROW((void)cache.allocateSync(1'000, 16), std::bad_alloc);
  EXPECT_THROW(
      (void)cache.allocate(a, std::size_t{16} << 20, 256), std::bad_alloc);
  EXPECT_EQ(cache.counters().refusals, 4);

  // After a refusal the caches keep nothing for a while: the device is short
  // of memory.
  upstream.clearCalls();
  cache.deallocate(b, large, 4'096, 256);
  EXPECT_THAT(
      upstream.frees(),
      testing::ElementsAre(Call{b, 4'096, kAlignment, false}));
  EXPECT_EQ(cache.counters().backoffFrees, 1);
  void* third = other.allocate(b, 1'024, 256);
  other.deallocate(b, third, 1'024, 256);
  EXPECT_EQ(other.counters().backoffFrees, 1);
  EXPECT_EQ(DeviceAllocationCache::processCachedBytes(), 0);

  // Six seconds later they cache again.
  EXPECT_EQ(
      DeviceAllocationCache::trimIdleAll(start + 6'000'000'000),
      std::size_t{0});
  void* fourth = cache.allocate(a, 1'024, 256);
  cache.deallocate(a, fourth, 1'024, 256);
  EXPECT_EQ(cache.cachedBytes(), 1'024);

  // A refusal that the flush cannot help is rethrown after it.
  EXPECT_THROW((void)cache.allocate(a, 8'192, 256), std::bad_alloc);
  EXPECT_EQ(cache.cachedBytes(), 0);
  EXPECT_EQ(upstream.liveBytes(), 0);
}

TEST(DeviceAllocationCacheTest, refusalOnlyFlushesTheRequestingDevice) {
  for (const bool deferred : {false, true}) {
    SCOPED_TRACE(deferred);
    FakeUpstream first;
    FakeUpstream second;
    DeviceAllocationCache cache(&first, {}, 0);
    DeviceAllocationCache peer(&first, {}, 0);
    DeviceAllocationCache unrelated(&second, {}, 1);
    const auto stream = newCacheableStream();
    for (auto* resource : {&cache, &peer, &unrelated}) {
      auto* ptr = resource->allocate(stream, 1'024, kAlignment);
      resource->deallocate(stream, ptr, 1'024, kAlignment);
    }

    first.setLimit(4'096);
    if (deferred) {
      std::thread worker([&] {
        DeviceAllocationCache::setRefusalFlushEnabledForThread(false);
        EXPECT_THROW(
            (void)cache.allocateSync(4'096, kAlignment), std::bad_alloc);
      });
      worker.join();
      EXPECT_EQ(first.numFrees(), 0);
      for (auto* resource : {&unrelated, &cache, &peer}) {
        resource->trimIdle(DeviceAllocationCache::nowNs());
      }
    } else {
      auto* ptr = cache.allocateSync(4'096, kAlignment);
      cache.deallocateSync(ptr, 4'096, kAlignment);
    }
    EXPECT_EQ(first.liveBytes(), 0);
    EXPECT_EQ(cache.counters().flushes, 1);
    EXPECT_EQ(peer.counters().flushes, 1);
    EXPECT_EQ(unrelated.cachedBytes(), 1'024);
    EXPECT_EQ(second.numFrees(), 0);
    // The other device must not enter the refusal backoff either.
    auto* ptr = unrelated.allocate(stream, 1'024, kAlignment);
    unrelated.deallocate(stream, ptr, 1'024, kAlignment);
    EXPECT_EQ(unrelated.cachedBytes(), 1'024);
  }
}

// Two allocations are refused while the blocks are still cached. One thread
// flushes; the other waits for that flush and then finds nothing left to
// return. The blocks that went back while it waited serve it as its own
// flush would have: both are tried again.
TEST(DeviceAllocationCacheTest, concurrentRefusalsAreAllTriedAgain) {
  FakeUpstream upstream;
  DeviceAllocationCache cache(&upstream, DeviceAllocationCache::Options{});
  const auto cached = newCacheableStream();
  const std::vector<StreamHandle> streams{
      newCacheableStream(),
      newCacheableStream(),
  };

  // 8 KiB cached on one stream are the whole of an 8 KiB device.
  void* first = cache.allocate(cached, 4'096, 256);
  void* second = cache.allocate(cached, 4'096, 256);
  cache.deallocate(cached, first, 4'096, 256);
  cache.deallocate(cached, second, 4'096, 256);
  upstream.setLimit(8'192);

  // The frees of the flush wait until both threads were refused.
  upstream.holdFrees();
  std::mutex servedMutex;
  std::vector<std::pair<StreamHandle, void*>> served;
  std::vector<std::thread> threads;
  for (const auto stream : streams) {
    threads.emplace_back([&, stream] {
      try {
        void* block = cache.allocate(stream, 4'096, 256);
        std::lock_guard<std::mutex> lock(servedMutex);
        served.emplace_back(stream, block);
      } catch (const std::bad_alloc&) {
        // Counted as not served.
      }
    });
  }
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (upstream.numRefusals() < 2 &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  EXPECT_EQ(upstream.numRefusals(), 2);
  EXPECT_EQ(upstream.numFrees(), 0);
  upstream.releaseFrees();
  for (auto& thread : threads) {
    thread.join();
  }

  EXPECT_THAT(served, testing::SizeIs(2));
  EXPECT_EQ(upstream.liveBytes(), 8'192);
  EXPECT_EQ(upstream.numFrees(), 2);
  EXPECT_EQ(cache.cachedBytes(), 0);
  const auto counts = cache.counters();
  EXPECT_EQ(counts.refusals, 2);
  EXPECT_EQ(counts.flushes, 1);
  EXPECT_EQ(counts.flushedBlocks, 2);

  for (const auto& [stream, block] : served) {
    cache.deallocate(stream, block, 4'096, 256);
  }
  EXPECT_EQ(upstream.liveBytes(), 0);
}

// A thread that must not wait neither flushes for a refusal, which takes one
// upstream call per cached block, nor waits for the flush of another thread:
// its refusal is rethrown at once and the next tick flushes in its place.
TEST(DeviceAllocationCacheTest, aThreadWithoutRefusalFlushesNeverWaits) {
  FakeUpstream upstream;
  DeviceAllocationCache cache(&upstream, DeviceAllocationCache::Options{});
  const auto a = newCacheableStream();
  const auto b = newCacheableStream();
  constexpr int64_t kSecondNs = 1'000'000'000;
  const auto start = DeviceAllocationCache::nowNs();
  cache.trimIdle(start);
  // Refused on a thread of its own, which has refusal flushes off.
  const auto refusedWithoutFlush = [&](StreamHandle stream) {
    std::atomic<bool> refused{false};
    std::thread thread([&] {
      DeviceAllocationCache::setRefusalFlushEnabledForThread(false);
      EXPECT_THROW((void)cache.allocate(stream, 4'096, 256), std::bad_alloc);
      EXPECT_THROW((void)cache.allocateSync(4'096, 256), std::bad_alloc);
      refused.store(true);
    });
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (!refused.load() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    const bool result = refused.load();
    // A thread that waits for the frees after all ends once they go on.
    upstream.releaseFrees();
    thread.join();
    return result;
  };

  // 2 KiB cached fill half of a 4 KiB device: 4 KiB more are refused, and
  // the cached block stays where it is.
  void* block = cache.allocate(a, 2'048, 256);
  cache.deallocate(a, block, 2'048, 256);
  upstream.setLimit(4'096);
  EXPECT_TRUE(refusedWithoutFlush(b));
  EXPECT_EQ(upstream.numFrees(), 0);
  EXPECT_EQ(cache.cachedBytes(), 2'048);
  auto counts = cache.counters();
  EXPECT_EQ(counts.refusals, 2);
  EXPECT_EQ(counts.flushes, 0);

  // The next tick flushes in the thread's place, and the caches back off as
  // after any refusal.
  EXPECT_EQ(
      DeviceAllocationCache::trimIdleAll(start + kSecondNs), std::size_t{1});
  EXPECT_THAT(
      upstream.frees(),
      testing::ElementsAre(Call{a, 2'048, kAlignment, false}));
  EXPECT_EQ(cache.counters().flushes, 1);
  void* large = cache.allocate(b, 4'096, 256);
  cache.deallocate(b, large, 4'096, 256);
  EXPECT_EQ(cache.counters().backoffFrees, 1);
  EXPECT_EQ(upstream.liveBytes(), 0);

  // One flush per request: the ticks that follow return nothing.
  EXPECT_EQ(
      DeviceAllocationCache::trimIdleAll(start + 7 * kSecondNs),
      std::size_t{0});
  block = cache.allocate(a, 2'048, 256);
  cache.deallocate(a, block, 2'048, 256);
  EXPECT_EQ(
      DeviceAllocationCache::trimIdleAll(start + 8 * kSecondNs),
      std::size_t{0});
  EXPECT_EQ(cache.cachedBytes(), 2'048);

  // Another thread is refused and flushes; its first free takes long. The
  // thread that must not wait is refused meanwhile and returns at once.
  upstream.clearCalls();
  upstream.holdFrees();
  std::thread flusher([&] {
    void* served = cache.allocate(b, 4'096, 256);
    cache.deallocate(b, served, 4'096, 256);
  });
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (upstream.numHeldFrees() < 1 &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  EXPECT_EQ(upstream.numHeldFrees(), 1);
  EXPECT_TRUE(refusedWithoutFlush(a));
  flusher.join();
  EXPECT_THAT(
      upstream.frees(),
      testing::ElementsAre(
          Call{a, 2'048, kAlignment, false},
          Call{b, 4'096, kAlignment, false}));
  EXPECT_EQ(upstream.liveBytes(), 0);

  // Spends the request the thread left, for the tests that follow.
  EXPECT_EQ(
      DeviceAllocationCache::trimIdleAll(start + 9 * kSecondNs),
      std::size_t{0});
}

TEST(DeviceAllocationCacheTest, processWideFlushAndCounts) {
  FakeUpstream upstream;
  const auto a = newCacheableStream();
  const auto before = DeviceAllocationCache::processCounters();
  {
    DeviceAllocationCache cache(&upstream, DeviceAllocationCache::Options{});
    DeviceAllocationCache other(&upstream, DeviceAllocationCache::Options{});
    void* first = cache.allocate(a, 1'024, 256);
    void* second = other.allocate(a, 2'048, 256);
    cache.deallocate(a, first, 1'024, 256);
    other.deallocate(a, second, 2'048, 256);
    EXPECT_EQ(DeviceAllocationCache::processCachedBytes(), 3'072);
    auto counts = DeviceAllocationCache::processCounters();
    EXPECT_EQ(counts.misses - before.misses, 2);
    EXPECT_EQ(counts.cachedFrees - before.cachedFrees, 2);
    EXPECT_EQ(counts.cachedBytes, 3'072);
    EXPECT_THAT(
        counts.toString(),
        testing::HasSubstr("cachedBytes=3072 cachedBlocks=2 streams=2"));

    EXPECT_EQ(DeviceAllocationCache::flushAll(), std::size_t{2});
    EXPECT_EQ(DeviceAllocationCache::processCachedBytes(), 0);
    EXPECT_EQ(upstream.liveBytes(), 0);
    EXPECT_EQ(DeviceAllocationCache::flushAll(), std::size_t{0});
  }
  // A destroyed cache leaves the process-wide walks.
  EXPECT_EQ(DeviceAllocationCache::processCounters().numStreams, 0);
}

TEST(DeviceAllocationCacheTest, theDestructorReturnsWhatIsCached) {
  FakeUpstream upstream;
  const auto a = newCacheableStream();
  const auto b = newCacheableStream();
  {
    DeviceAllocationCache cache(&upstream, DeviceAllocationCache::Options{});
    void* first = cache.allocate(a, 1'000, 16);
    void* second = cache.allocate(b, 300'000, 16);
    cache.deallocate(a, first, 1'000, 16);
    cache.deallocate(b, second, 300'000, 16);
    EXPECT_EQ(upstream.numFrees(), 0);
  }
  EXPECT_THAT(
      upstream.frees(),
      testing::UnorderedElementsAre(
          Call{a, 1'024, kAlignment, false},
          Call{b, 393'216, kAlignment, false}));
  EXPECT_EQ(upstream.liveBytes(), 0);
}

// Tracks which thread holds each block, and the stream each block was last
// freed on, for the concurrent tests: a block must never be held twice, and a
// block that comes back (the upstream never repeats an address, so it came
// from a list) must come back on the stream it was freed on.
class BlockLedger {
 public:
  void acquired(void* ptr, StreamHandle stream) {
    std::lock_guard<std::mutex> lock(mutex_);
    EXPECT_TRUE(held_.emplace(ptr, stream).second)
        << "a block was handed out while it was in use";
    const auto it = freedOn_.find(ptr);
    if (it != freedOn_.end()) {
      EXPECT_EQ(it->second, stream)
          << "a block was handed to another stream than it was freed on";
      ++numReused_;
    }
  }

  // Called before the free, so that the block is not seen as held when the
  // cache hands it out again.
  void released(void* ptr, StreamHandle stream) {
    std::lock_guard<std::mutex> lock(mutex_);
    EXPECT_EQ(held_.erase(ptr), std::size_t{1});
    freedOn_[ptr] = stream;
  }

  int64_t numReused() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return numReused_;
  }

 private:
  mutable std::mutex mutex_;
  std::unordered_map<void*, StreamHandle> held_;
  std::unordered_map<void*, StreamHandle> freedOn_;
  int64_t numReused_{0};
};

// Allocates and frees blocks of mixed sizes, some of them not cacheable,
// picking a stream of 'streams' for every allocation and, when
// 'freeOnOtherStreams', another one for the free. Holds up to 8 blocks.
void churn(
    DeviceAllocationCache& cache,
    BlockLedger& ledger,
    const std::vector<StreamHandle>& streams,
    bool freeOnOtherStreams,
    uint32_t seed,
    int32_t numRounds) {
  struct Held {
    void* ptr;
    std::size_t bytes;
    StreamHandle stream;
  };
  std::mt19937 random(seed);
  std::vector<Held> held;
  const auto freeOne = [&](std::size_t index) {
    const auto block = held[index];
    held[index] = held.back();
    held.pop_back();
    const auto stream =
        freeOnOtherStreams ? streams[random() % streams.size()] : block.stream;
    ledger.released(block.ptr, stream);
    cache.deallocate(stream, block.ptr, block.bytes, 16);
  };
  for (int32_t round = 0; round < numRounds; ++round) {
    if (held.size() < 8 && random() % 3 != 0) {
      // One request in sixteen is above the largest cached block.
      const std::size_t bytes = random() % 16 == 0
          ? (std::size_t{5} << 20) + random() % 1'000
          : 1 + random() % 20'000;
      const auto stream = streams[random() % streams.size()];
      void* ptr = cache.allocate(stream, bytes, 16);
      ledger.acquired(ptr, stream);
      held.push_back(Held{ptr, bytes, stream});
    } else if (!held.empty()) {
      freeOne(random() % held.size());
    }
  }
  while (!held.empty()) {
    freeOne(held.size() - 1);
  }
}

TEST(DeviceAllocationCacheTest, concurrentUseOfOneStream) {
  FakeUpstream upstream;
  BlockLedger ledger;
  constexpr int32_t kNumThreads = 8;
  constexpr int32_t kNumRounds = 20'000;
  {
    DeviceAllocationCache cache(&upstream, DeviceAllocationCache::Options{});
    const std::vector<StreamHandle> streams{newCacheableStream()};
    std::vector<std::thread> threads;
    for (int32_t i = 0; i < kNumThreads; ++i) {
      threads.emplace_back([&, i] {
        churn(
            cache,
            ledger,
            streams,
            /*freeOnOtherStreams=*/false,
            static_cast<uint32_t>(i + 1),
            kNumRounds);
      });
    }
    for (auto& thread : threads) {
      thread.join();
    }

    const auto counts = cache.counters();
    EXPECT_GT(counts.hits, 0);
    EXPECT_EQ(counts.hits, ledger.numReused());
    // Every allocation is a hit or an upstream call, and every free is kept
    // or an upstream call.
    EXPECT_EQ(
        counts.hits + upstream.numAllocations(),
        counts.cachedFrees + upstream.numFrees());
    EXPECT_EQ(counts.cachedBytes, upstream.liveBytes());
    EXPECT_EQ(counts.numStreams, 1);
  }
  EXPECT_EQ(upstream.liveBytes(), 0);
}

TEST(DeviceAllocationCacheTest, concurrentUseOfManyStreams) {
  FakeUpstream upstream;
  BlockLedger ledger;
  constexpr int32_t kNumThreads = 8;
  constexpr int32_t kNumRounds = 20'000;
  {
    DeviceAllocationCache::Options options;
    // Small caps and a short idle time, so that the caps, the trim and the
    // flush all run against the allocations and frees.
    options.streamBytes = 64 << 10;
    options.totalBytes = 256 << 10;
    options.idleMs = 1;
    DeviceAllocationCache cache(&upstream, options);

    // Four streams of its own for every thread, as a thread's stream pool
    // has, two shared by all threads and one that has no lists.
    const std::vector<StreamHandle> shared{
        newCacheableStream(),
        newCacheableStream(),
    };
    const auto transient = newStream();
    std::atomic<bool> done{false};
    std::thread maintenance([&] {
      while (!done.load()) {
        DeviceAllocationCache::trimIdleAll(std::nullopt);
        cache.flush();
        (void)cache.counters();
        (void)DeviceAllocationCache::processCachedBytes();
        std::this_thread::yield();
      }
    });
    std::vector<std::thread> threads;
    for (int32_t i = 0; i < kNumThreads; ++i) {
      auto streams = shared;
      streams.push_back(transient);
      for (int32_t j = 0; j < 4; ++j) {
        streams.push_back(newCacheableStream());
      }
      threads.emplace_back([&, i, streams] {
        churn(
            cache,
            ledger,
            streams,
            /*freeOnOtherStreams=*/i % 2 == 1,
            static_cast<uint32_t>(100 + i),
            kNumRounds);
      });
    }
    for (auto& thread : threads) {
      thread.join();
    }
    done.store(true);
    maintenance.join();

    const auto counts = cache.counters();
    EXPECT_EQ(counts.hits, ledger.numReused());
    // A block that a trim or a flush returned was counted as kept before.
    EXPECT_EQ(
        counts.hits + upstream.numAllocations(),
        counts.cachedFrees + upstream.numFrees() - counts.trimmedBlocks -
            counts.flushedBlocks);
    EXPECT_EQ(counts.cachedBytes, upstream.liveBytes());
    EXPECT_LE(counts.cachedBytes, 256 << 10);
    EXPECT_GT(counts.uncachedStreamAllocations, 0);
    EXPECT_GT(counts.bypassedAllocations, 0);
  }
  EXPECT_EQ(upstream.liveBytes(), 0);
}

} // namespace
} // namespace facebook::velox::cudf_velox
