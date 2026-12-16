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

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <exception>
#include <limits>
#include <optional>
#include <shared_mutex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace facebook::velox::cudf_velox {

namespace {

// Stripe the stream map so independent drivers can access different
// streams without contending on a single lock.
constexpr std::size_t kNumStripes{64};

// Class sizes stop far below this index, whatever the configured maximum: a
// larger shift would overflow std::size_t.
constexpr int32_t kMaxClasses{48};

// How long no free is cached after an upstream refusal.
constexpr int64_t kRefusalBackoffNs{5'000'000'000};

// The streams addCacheableStream() named. Never destroyed: a thread_local
// destructor or the trimmer thread may read it after the static
// destructors ran.
struct CacheableStreams {
  std::shared_mutex mutex;
  std::unordered_set<DeviceAllocationCache::StreamHandle> streams;
};

CacheableStreams& cacheableStreams() {
  static auto* const streams = new CacheableStreams();
  return *streams;
}

// The live caches, for the process-wide flush, trim and counts. A cache
// leaves the list, under the lock a walk holds, before it is destroyed.
// Never destroyed, for the trimmer thread.
struct LiveCaches {
  std::mutex mutex;
  std::vector<DeviceAllocationCache*> caches;
};

LiveCaches& liveCaches() {
  static auto* const live = new LiveCaches();
  return *live;
}

// False on a thread whose refusals must not flush the caches themselves.
thread_local bool refusalFlushEnabled{true};

// The number of classes whose size is at most 'maxBlockBytes'.
int32_t numClassesUpTo(int64_t maxBlockBytes) {
  int32_t numClasses{0};
  while (numClasses < kMaxClasses &&
         static_cast<int64_t>(DeviceAllocationCache::classBytes(numClasses)) <=
             maxBlockBytes) {
    ++numClasses;
  }
  return numClasses;
}

} // namespace

// Only releases on the requesting device can help an allocation succeed.
// Share these counters until that device's last resource is destroyed.
struct DeviceAllocationCache::DeviceState {
  explicit DeviceState(int deviceId) : id(deviceId) {}

  const int id;
  std::atomic<uint64_t> releaseEpoch{0};
  std::atomic<uint64_t> deferredFlushEpoch{0};
};

// The free lists of one stream.
struct DeviceAllocationCache::StreamCache {
  static constexpr int64_t kInUse{std::numeric_limits<int64_t>::max()};

  StreamCache(StreamHandle handle, int32_t numClasses)
      : stream(handle), blocks(static_cast<std::size_t>(numClasses)) {}

  // Records an allocation or free on the lists at the coarse time 'nowNs'.
  void used(int64_t nowNs) {
    lastUseNs = nowNs;
    idleSinceNs = kInUse;
  }

  // Whether the trim pass that began at 'passNs' finds that the lists were
  // not used for 'idleNs'. A pass cannot tell when a use stamped with its own
  // time happened, and all it knows of an earlier use is that it came before
  // the pass began: the idle time runs from the first pass after the use,
  // however long the passes take.
  bool idleAt(int64_t passNs, int64_t idleNs) {
    if (lastUseNs >= passNs) {
      return false;
    }
    if (idleSinceNs == kInUse) {
      idleSinceNs = passNs;
    }
    return passNs - idleSinceNs >= idleNs;
  }

  const StreamHandle stream;
  // Guards everything below. Several threads allocate and free on one stream
  // when batches travel between drivers.
  std::mutex mutex;
  // The free blocks of each size class; the last one freed is handed out
  // first.
  std::vector<std::vector<void*>> blocks;
  std::size_t cachedBytes{0};
  int64_t cachedBlocks{0};
  // The coarse time of the last allocation or free on the lists: the use was
  // no earlier than the trim pass that began at this time.
  int64_t lastUseNs{0};
  // The time of the first trim pass that began after the last use, so the
  // lists were idle since then at least; kInUse until such a pass.
  int64_t idleSinceNs{kInUse};
  int64_t hits{0};
  int64_t misses{0};
  int64_t cachedFrees{0};
  int64_t streamCapFrees{0};
};

struct DeviceAllocationCache::Stripe {
  std::mutex mutex;
  std::unordered_map<StreamHandle, std::unique_ptr<StreamCache>> streams;
};

void DeviceAllocationCache::Counters::add(const Counters& other) {
  hits += other.hits;
  misses += other.misses;
  uncachedStreamAllocations += other.uncachedStreamAllocations;
  bypassedAllocations += other.bypassedAllocations;
  cachedFrees += other.cachedFrees;
  uncachedStreamFrees += other.uncachedStreamFrees;
  streamCapFrees += other.streamCapFrees;
  totalCapFrees += other.totalCapFrees;
  backoffFrees += other.backoffFrees;
  trims += other.trims;
  trimmedBlocks += other.trimmedBlocks;
  flushes += other.flushes;
  flushedBlocks += other.flushedBlocks;
  refusals += other.refusals;
  cachedBytes += other.cachedBytes;
  cachedBlocks += other.cachedBlocks;
  numStreams += other.numStreams;
}

std::string DeviceAllocationCache::Counters::toString() const {
  std::ostringstream out;
  out << "hits=" << hits << " misses=" << misses
      << " uncachedStreamAllocations=" << uncachedStreamAllocations
      << " bypassedAllocations=" << bypassedAllocations
      << " cachedFrees=" << cachedFrees
      << " uncachedStreamFrees=" << uncachedStreamFrees
      << " streamCapFrees=" << streamCapFrees
      << " totalCapFrees=" << totalCapFrees << " backoffFrees=" << backoffFrees
      << " trims=" << trims << " trimmedBlocks=" << trimmedBlocks
      << " flushes=" << flushes << " flushedBlocks=" << flushedBlocks
      << " refusals=" << refusals << " cachedBytes=" << cachedBytes
      << " cachedBlocks=" << cachedBlocks << " streams=" << numStreams;
  return out.str();
}

DeviceAllocationCache::DeviceAllocationCache(
    Upstream* upstream,
    const Options& options,
    int deviceId)
    : upstream_(upstream),
      numClasses_(numClassesUpTo(options.maxBlockBytes)),
      maxCachedBlockBytes_(numClasses_ > 0 ? classBytes(numClasses_ - 1) : 0),
      streamBytes_(
          static_cast<std::size_t>(std::max<int64_t>(options.streamBytes, 0))),
      totalBytes_(std::max<int64_t>(options.totalBytes, 0)),
      idleNs_(std::max<int64_t>(options.idleMs, 0) * 1'000'000),
      stripes_(std::make_unique<Stripe[]>(kNumStripes)),
      coarseNowNs_(nowNs()) {
  auto& live = liveCaches();
  std::lock_guard<std::mutex> lock(live.mutex);
  for (const auto* cache : live.caches) {
    if (cache->device_->id == deviceId) {
      device_ = cache->device_;
      lastDeferredFlush_ =
          device_->deferredFlushEpoch.load(std::memory_order_relaxed);
      break;
    }
  }
  if (!device_) {
    device_ = std::make_shared<DeviceState>(deviceId);
  }
  live.caches.push_back(this);
}

DeviceAllocationCache::~DeviceAllocationCache() {
  {
    // Waits for a flush or trim of this cache that is under way.
    auto& live = liveCaches();
    std::lock_guard<std::mutex> lock(live.mutex);
    live.caches.erase(
        std::remove(live.caches.begin(), live.caches.end(), this),
        live.caches.end());
  }
  // Nothing allocates through a resource that is going away: what is cached
  // returns before the upstream does.
  std::lock_guard<std::mutex> lock(releaseMutex_);
  int64_t numStreams{0};
  releaseBlocks(std::nullopt, numStreams);
}

int32_t DeviceAllocationCache::classIndex(std::size_t bytes) noexcept {
  // In units of the smallest block, rounded up.
  const std::size_t units =
      bytes / kBlockAlignment + (bytes % kBlockAlignment != 0 ? 1 : 0);
  if (units <= 1) {
    return 0;
  }
  // 2^(exponent - 1) < units <= 2^exponent.
  const auto exponent = static_cast<int32_t>(std::bit_width(units - 1));
  // The step halfway between the two powers, three quarters of the upper one.
  if (exponent >= 2 && units <= (std::size_t{3} << (exponent - 2))) {
    return 2 * (exponent - 1);
  }
  return 2 * exponent - 1;
}

std::size_t DeviceAllocationCache::classBytes(int32_t index) noexcept {
  if (index <= 0) {
    return kBlockAlignment;
  }
  if (index % 2 == 1) {
    return kBlockAlignment << ((index + 1) / 2);
  }
  return (3 * kBlockAlignment) << (index / 2 - 1);
}

int32_t DeviceAllocationCache::classOf(std::size_t bytes, std::size_t alignment)
    const noexcept {
  if (bytes == 0 || bytes > maxCachedBlockBytes_ ||
      alignment > kBlockAlignment || !std::has_single_bit(alignment)) {
    return -1;
  }
  return classIndex(bytes);
}

std::size_t DeviceAllocationCache::blockBytes(
    std::size_t bytes,
    std::size_t alignment) const noexcept {
  const auto blockClass = classOf(bytes, alignment);
  return blockClass < 0 ? 0 : classBytes(blockClass);
}

DeviceAllocationCache::Stripe& DeviceAllocationCache::stripeOf(
    StreamHandle stream) const noexcept {
  // A stream handle is an address: its low bits are zero and its high bits
  // are shared, so the product's top bits pick the stripe.
  static_assert(kNumStripes == 64);
  const auto key =
      static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(stream));
  return stripes_[(key * 0x9E3779B97F4A7C15ULL) >> 58];
}

DeviceAllocationCache::StreamCache* DeviceAllocationCache::findStream(
    StreamHandle stream) const noexcept {
  auto& stripe = stripeOf(stream);
  std::lock_guard<std::mutex> lock(stripe.mutex);
  const auto it = stripe.streams.find(stream);
  return it == stripe.streams.end() ? nullptr : it->second.get();
}

DeviceAllocationCache::StreamCache* DeviceAllocationCache::findOrCreateStream(
    StreamHandle stream) noexcept {
  if (auto* found = findStream(stream)) {
    return found;
  }
  if (!isCacheableStream(stream)) {
    return nullptr;
  }
  try {
    auto& stripe = stripeOf(stream);
    std::lock_guard<std::mutex> lock(stripe.mutex);
    auto& slot = stripe.streams[stream];
    if (slot == nullptr) {
      auto created = std::make_unique<StreamCache>(stream, numClasses_);
      {
        std::lock_guard<std::mutex> allLock(allStreamsMutex_);
        allStreams_.push_back(created.get());
      }
      slot = std::move(created);
    }
    return slot.get();
  } catch (const std::exception&) {
    // No host memory for the lists: the stream stays uncached for now.
    return nullptr;
  }
}

void* DeviceAllocationCache::allocateUpstream(
    bool sync,
    StreamHandle stream,
    std::size_t bytes,
    std::size_t alignment) {
  const auto epoch = device_->releaseEpoch.load(std::memory_order_acquire);
  try {
    return sync ? upstream_->allocateSync(bytes, alignment)
                : upstream_->allocate(stream, bytes, alignment);
  } catch (const std::exception&) {
    // The cached blocks are device memory the upstream may need.
    refusals_.fetch_add(1, std::memory_order_relaxed);
    if (refusalFlushEnabled) {
      flushDeviceForRefusal();
    } else {
      device_->deferredFlushEpoch.fetch_add(1, std::memory_order_relaxed);
    }
    // Several threads are refused at once when the device is full and one of
    // them flushes: the others find nothing left to return, but the blocks
    // went back all the same. With nothing returned since this attempt began
    // the refusal stands, as the upstream threw it.
    if (device_->releaseEpoch.load(std::memory_order_acquire) == epoch) {
      throw;
    }
  }
  return sync ? upstream_->allocateSync(bytes, alignment)
              : upstream_->allocate(stream, bytes, alignment);
}

void* DeviceAllocationCache::allocate(
    StreamHandle stream,
    std::size_t bytes,
    std::size_t alignment) {
  const auto blockClass = classOf(bytes, alignment);
  if (blockClass < 0) {
    bypassedAllocations_.fetch_add(1, std::memory_order_relaxed);
    return allocateUpstream(/*sync=*/false, stream, bytes, alignment);
  }
  const auto blockBytes = classBytes(blockClass);
  if (auto* streamCache = findOrCreateStream(stream)) {
    std::lock_guard<std::mutex> lock(streamCache->mutex);
    streamCache->used(coarseNowNs_.load(std::memory_order_relaxed));
    auto& blocks = streamCache->blocks[static_cast<std::size_t>(blockClass)];
    if (!blocks.empty()) {
      void* ptr = blocks.back();
      blocks.pop_back();
      streamCache->cachedBytes -= blockBytes;
      --streamCache->cachedBlocks;
      ++streamCache->hits;
      cachedBytes_.fetch_sub(
          static_cast<int64_t>(blockBytes), std::memory_order_relaxed);
      return ptr;
    }
    ++streamCache->misses;
  } else {
    uncachedStreamAllocations_.fetch_add(1, std::memory_order_relaxed);
  }
  return allocateUpstream(/*sync=*/false, stream, blockBytes, kBlockAlignment);
}

bool DeviceAllocationCache::keep(
    StreamHandle stream,
    void* ptr,
    int32_t blockClass,
    std::size_t blockBytes) noexcept {
  auto* streamCache = findStream(stream);
  if (streamCache == nullptr) {
    uncachedStreamFrees_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  if (coarseNowNs_.load(std::memory_order_relaxed) <
      backoffUntilNs_.load(std::memory_order_relaxed)) {
    backoffFrees_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  std::lock_guard<std::mutex> lock(streamCache->mutex);
  if (streamCache->cachedBytes + blockBytes > streamBytes_) {
    ++streamCache->streamCapFrees;
    return false;
  }
  const auto signedBytes = static_cast<int64_t>(blockBytes);
  if (cachedBytes_.fetch_add(signedBytes, std::memory_order_relaxed) +
          signedBytes >
      totalBytes_) {
    cachedBytes_.fetch_sub(signedBytes, std::memory_order_relaxed);
    totalCapFrees_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  try {
    streamCache->blocks[static_cast<std::size_t>(blockClass)].push_back(ptr);
  } catch (const std::exception&) {
    // No host memory to grow the list.
    cachedBytes_.fetch_sub(signedBytes, std::memory_order_relaxed);
    return false;
  }
  streamCache->cachedBytes += blockBytes;
  ++streamCache->cachedBlocks;
  ++streamCache->cachedFrees;
  // The time is read under the stream's lock, as allocate() reads it: a trim
  // pass moves the time before it locks the stream, so a use that follows
  // the pass's visit carries the time of that pass, not an earlier one.
  streamCache->used(coarseNowNs_.load(std::memory_order_relaxed));
  return true;
}

void DeviceAllocationCache::deallocate(
    StreamHandle stream,
    void* ptr,
    std::size_t bytes,
    std::size_t alignment) noexcept {
  const auto blockClass = ptr == nullptr ? -1 : classOf(bytes, alignment);
  if (blockClass < 0) {
    upstream_->deallocate(stream, ptr, bytes, alignment);
    return;
  }
  const auto blockBytes = classBytes(blockClass);
  if (!keep(stream, ptr, blockClass, blockBytes)) {
    upstream_->deallocate(stream, ptr, blockBytes, kBlockAlignment);
  }
}

void* DeviceAllocationCache::allocateSync(
    std::size_t bytes,
    std::size_t alignment) {
  const auto blockClass = classOf(bytes, alignment);
  if (blockClass < 0) {
    return allocateUpstream(/*sync=*/true, nullptr, bytes, alignment);
  }
  return allocateUpstream(
      /*sync=*/true, nullptr, classBytes(blockClass), kBlockAlignment);
}

void DeviceAllocationCache::deallocateSync(
    void* ptr,
    std::size_t bytes,
    std::size_t alignment) noexcept {
  const auto blockClass = ptr == nullptr ? -1 : classOf(bytes, alignment);
  if (blockClass < 0) {
    upstream_->deallocateSync(ptr, bytes, alignment);
    return;
  }
  upstream_->deallocateSync(ptr, classBytes(blockClass), kBlockAlignment);
}

std::size_t DeviceAllocationCache::releaseBlocks(
    std::optional<int64_t> trimPassNs,
    int64_t& numStreams) noexcept {
  if (cachedBytes_.load(std::memory_order_relaxed) == 0) {
    return 0;
  }
  // Flush and destruction must be able to release memory even when the
  // host is out of memory. Swapping each list needs no dynamic allocation.
  std::array<std::vector<void*>, kMaxClasses> taken;
  const auto numClasses = static_cast<std::size_t>(numClasses_);
  std::size_t numBlocks{0};
  for (std::size_t i = 0;; ++i) {
    StreamCache* streamCache{nullptr};
    {
      std::lock_guard<std::mutex> lock(allStreamsMutex_);
      if (i >= allStreams_.size()) {
        break;
      }
      streamCache = allStreams_[i];
    }
    std::size_t takenBytes{0};
    {
      std::lock_guard<std::mutex> lock(streamCache->mutex);
      if (streamCache->cachedBlocks == 0 ||
          (trimPassNs.has_value() &&
           !streamCache->idleAt(*trimPassNs, idleNs_))) {
        continue;
      }
      for (std::size_t blockClass = 0; blockClass < numClasses; ++blockClass) {
        taken[blockClass].swap(streamCache->blocks[blockClass]);
      }
      takenBytes = streamCache->cachedBytes;
      streamCache->cachedBytes = 0;
      streamCache->cachedBlocks = 0;
    }
    cachedBytes_.fetch_sub(
        static_cast<int64_t>(takenBytes), std::memory_order_relaxed);
    for (std::size_t blockClass = 0; blockClass < numClasses; ++blockClass) {
      const auto bytes = classBytes(static_cast<int32_t>(blockClass));
      for (void* ptr : taken[blockClass]) {
        // On the list's stream: the upstream orders the block's next use, by
        // whichever stream, behind what this stream had queued.
        upstream_->releaseCached(
            streamCache->stream, ptr, bytes, kBlockAlignment);
      }
      numBlocks += taken[blockClass].size();
      taken[blockClass].clear();
    }
    ++numStreams;
    device_->releaseEpoch.fetch_add(1, std::memory_order_release);
  }
  return numBlocks;
}

std::size_t DeviceAllocationCache::flush() noexcept {
  std::lock_guard<std::mutex> lock(releaseMutex_);
  return flushLocked();
}

std::size_t DeviceAllocationCache::flushLocked() noexcept {
  int64_t numStreams{0};
  const auto numBlocks = releaseBlocks(std::nullopt, numStreams);
  if (numBlocks > 0) {
    flushes_.fetch_add(1, std::memory_order_relaxed);
    flushedBlocks_.fetch_add(
        static_cast<int64_t>(numBlocks), std::memory_order_relaxed);
  }
  return numBlocks;
}

std::size_t DeviceAllocationCache::flushForRefusal() noexcept {
  backoffUntilNs_.store(
      coarseNowNs_.load(std::memory_order_relaxed) + kRefusalBackoffNs,
      std::memory_order_relaxed);
  return flush();
}

std::size_t DeviceAllocationCache::trimIdle(int64_t nowNs) noexcept {
  std::lock_guard<std::mutex> lock(releaseMutex_);
  // Before the pass, which makes one upstream call per block and may take
  // long: the uses while it runs are then stamped with its time, and the
  // next pass knows they were no earlier.
  if (nowNs > coarseNowNs_.load(std::memory_order_relaxed)) {
    coarseNowNs_.store(nowNs, std::memory_order_relaxed);
  }
  const auto requested =
      device_->deferredFlushEpoch.load(std::memory_order_relaxed);
  if (lastDeferredFlush_ != requested) {
    lastDeferredFlush_ = requested;
    backoffUntilNs_.store(
        coarseNowNs_.load(std::memory_order_relaxed) + kRefusalBackoffNs,
        std::memory_order_relaxed);
    return flushLocked();
  }
  if (idleNs_ == 0) {
    return 0;
  }
  int64_t numStreams{0};
  const auto numBlocks = releaseBlocks(nowNs, numStreams);
  trims_.fetch_add(numStreams, std::memory_order_relaxed);
  trimmedBlocks_.fetch_add(
      static_cast<int64_t>(numBlocks), std::memory_order_relaxed);
  return numBlocks;
}

DeviceAllocationCache::Counters DeviceAllocationCache::counters() const {
  Counters counts;
  for (std::size_t i = 0;; ++i) {
    StreamCache* streamCache{nullptr};
    {
      std::lock_guard<std::mutex> lock(allStreamsMutex_);
      if (i >= allStreams_.size()) {
        break;
      }
      streamCache = allStreams_[i];
    }
    std::lock_guard<std::mutex> lock(streamCache->mutex);
    counts.hits += streamCache->hits;
    counts.misses += streamCache->misses;
    counts.cachedFrees += streamCache->cachedFrees;
    counts.streamCapFrees += streamCache->streamCapFrees;
    counts.cachedBlocks += streamCache->cachedBlocks;
    ++counts.numStreams;
  }
  counts.uncachedStreamAllocations =
      uncachedStreamAllocations_.load(std::memory_order_relaxed);
  counts.bypassedAllocations =
      bypassedAllocations_.load(std::memory_order_relaxed);
  counts.uncachedStreamFrees =
      uncachedStreamFrees_.load(std::memory_order_relaxed);
  counts.totalCapFrees = totalCapFrees_.load(std::memory_order_relaxed);
  counts.backoffFrees = backoffFrees_.load(std::memory_order_relaxed);
  counts.trims = trims_.load(std::memory_order_relaxed);
  counts.trimmedBlocks = trimmedBlocks_.load(std::memory_order_relaxed);
  counts.flushes = flushes_.load(std::memory_order_relaxed);
  counts.flushedBlocks = flushedBlocks_.load(std::memory_order_relaxed);
  counts.refusals = refusals_.load(std::memory_order_relaxed);
  counts.cachedBytes = cachedBytes_.load(std::memory_order_relaxed);
  return counts;
}

void DeviceAllocationCache::addCacheableStream(StreamHandle stream) {
  auto& cacheable = cacheableStreams();
  std::unique_lock<std::shared_mutex> lock(cacheable.mutex);
  cacheable.streams.insert(stream);
}

bool DeviceAllocationCache::isCacheableStream(StreamHandle stream) {
  auto& cacheable = cacheableStreams();
  std::shared_lock<std::shared_mutex> lock(cacheable.mutex);
  return cacheable.streams.count(stream) > 0;
}

std::size_t DeviceAllocationCache::flushAll() noexcept {
  auto& live = liveCaches();
  std::lock_guard<std::mutex> lock(live.mutex);
  std::size_t numBlocks{0};
  for (auto* cache : live.caches) {
    numBlocks += cache->flush();
  }
  return numBlocks;
}

void DeviceAllocationCache::flushDeviceForRefusal() noexcept {
  auto& live = liveCaches();
  std::lock_guard<std::mutex> lock(live.mutex);
  for (auto* cache : live.caches) {
    if (cache->device_ == device_) {
      cache->flushForRefusal();
    }
  }
}

std::size_t DeviceAllocationCache::trimIdleAll(
    std::optional<int64_t> nowNs) noexcept {
  auto& live = liveCaches();
  std::lock_guard<std::mutex> lock(live.mutex);
  const auto passNs =
      nowNs.has_value() ? *nowNs : DeviceAllocationCache::nowNs();
  std::size_t numBlocks{0};
  for (auto* cache : live.caches) {
    numBlocks += cache->trimIdle(passNs);
  }
  return numBlocks;
}

void DeviceAllocationCache::setRefusalFlushEnabledForThread(
    bool enabled) noexcept {
  refusalFlushEnabled = enabled;
}

DeviceAllocationCache::Counters DeviceAllocationCache::processCounters() {
  auto& live = liveCaches();
  std::lock_guard<std::mutex> lock(live.mutex);
  Counters counts;
  for (const auto* cache : live.caches) {
    counts.add(cache->counters());
  }
  return counts;
}

int64_t DeviceAllocationCache::processCachedBytes() noexcept {
  static std::atomic<int64_t> lastTotal{0};
  auto& live = liveCaches();
  std::unique_lock<std::mutex> lock(live.mutex, std::try_to_lock);
  if (!lock.owns_lock()) {
    return lastTotal.load(std::memory_order_relaxed);
  }
  int64_t total{0};
  for (const auto* cache : live.caches) {
    total += cache->cachedBytes();
  }
  lastTotal.store(total, std::memory_order_relaxed);
  return total;
}

int64_t DeviceAllocationCache::nowNs() noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

} // namespace facebook::velox::cudf_velox
