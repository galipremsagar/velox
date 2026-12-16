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

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/CudfDefaultStreamOverload.h"
#include "velox/experimental/cudf/exec/GpuCapabilities.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/exec/Driver.h"
#include "velox/exec/Task.h"

#include <cudf/detail/utilities/stream_pool.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/prefetch.hpp>

#include <rmm/aligned.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/arena_memory_resource.hpp>
#include <rmm/mr/cuda_async_managed_memory_resource.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/failure_callback_resource_adaptor.hpp>
#include <rmm/mr/managed_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/mr/prefetch_resource_adaptor.hpp>

#include <cuda_runtime.h>

#include <common/base/Exceptions.h>
#include <fmt/format.h>
#include <folly/container/F14Set.h>
#include <glog/logging.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace facebook::velox::cudf_velox {

// Patch 106: see GpuResources.h.
namespace {
std::mutex taskCancelledOverrideMutex;
std::optional<bool> taskCancelledOverride;
std::atomic<int64_t> cancelledTaskWaitsSkippedCount{0};
} // namespace

bool currentTaskCancelled() {
  {
    std::lock_guard<std::mutex> lock(taskCancelledOverrideMutex);
    if (taskCancelledOverride.has_value()) {
      return *taskCancelledOverride;
    }
  }
  const auto* threadContext = exec::driverThreadContext();
  if (threadContext == nullptr) {
    return false;
  }
  try {
    const auto* driverCtx = threadContext->driverCtx();
    return driverCtx != nullptr && driverCtx->task != nullptr &&
        driverCtx->task->isCancelled();
  } catch (const VeloxException&) {
    // A context without a driver (restored around an async hop).
    return false;
  }
}

void setTaskCancelledForTesting(std::optional<bool> cancelled) {
  std::lock_guard<std::mutex> lock(taskCancelledOverrideMutex);
  taskCancelledOverride = cancelled;
}

int64_t cancelledTaskWaitsSkipped() {
  return cancelledTaskWaitsSkippedCount.load(std::memory_order_relaxed);
}

namespace {
// Patch 107: a WARNING at most every 5 s with the running count, so a worker
// log shows the cancelled-task path at work (the per-wait lines are VLOG(1)).
void noteCancelledTaskWaitSkipped() {
  const auto count =
      cancelledTaskWaitsSkippedCount.fetch_add(1, std::memory_order_relaxed) +
      1;
  static std::atomic<int64_t> lastLogNs{0};
  const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                       std::chrono::steady_clock::now().time_since_epoch())
                       .count();
  auto last = lastLogNs.load(std::memory_order_relaxed);
  if (now - last > 5'000'000'000 &&
      lastLogNs.compare_exchange_strong(last, now)) {
    LOG(WARNING) << "cancelled task: " << count
                 << " memory waits skipped so far in this process (the "
                 << "query is dying; its refusals are raised at once)";
  }
}
} // namespace


namespace {

// The live RMM cuda_async pools, for the idle trimmer and for
// availableDeviceMemoryBytes(). A pool enters the registry when
// createMemoryResource("async") creates its resource and leaves it, under the
// lock that guards every use of the handle, just before the last copy of that
// resource destroys the pool (see RegisteredAsyncMemoryResource). Only live
// pools may be queried: cudaMemPoolGetAttribute on a destroyed pool does not
// fail, it reads the freed driver memory of the pool and crashed in
// cuMemPoolGetAttribute once that memory had been reused (tests register and
// unregister cuDF repeatedly, destroying one pool per test). The registry is
// never destroyed because the detached trimmer thread can outlive the static
// destructors.
class AsyncPoolRegistry {
 public:
  // A pool whose keep size is unknown is accounted for but never trimmed.
  static constexpr size_t kNeverTrim = std::numeric_limits<size_t>::max();

  static AsyncPoolRegistry& instance() {
    static auto* const registry = new AsyncPoolRegistry();
    return *registry;
  }

  void add(cudaMemPool_t pool, size_t keepBytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    pools_.push_back({pool, keepBytes});
  }

  // Waits for an in-flight query or trim of the pool to finish.
  void remove(cudaMemPool_t pool) {
    std::lock_guard<std::mutex> lock(mutex_);
    pools_.erase(
        std::remove_if(
            pools_.begin(),
            pools_.end(),
            [pool](const Entry& entry) { return entry.pool == pool; }),
        pools_.end());
  }

  // Reserved-but-unused bytes of the live pools.
  size_t slackBytes() {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t slack = 0;
    for (const auto& entry : pools_) {
      cuuint64_t used = 0;
      cuuint64_t reserved = 0;
      if (poolUsage(entry.pool, used, reserved) && reserved > used) {
        slack += static_cast<size_t>(reserved - used);
      }
    }
    return slack;
  }

  // Trims every live pool whose live allocations are below 'idleLiveBytes'
  // and whose reserve exceeds its keep size by more than 'marginBytes' down to
  // its keep size.
  void trimIdlePools(size_t idleLiveBytes, size_t marginBytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    // Patch 147: a pool counts the blocks the device allocation caches hold
    // as used. They are no query's allocations: a worker whose pools hold
    // little else is idle all the same. (With a separate output pool the sum
    // over both caches is taken off each pool, which errs towards a trim.)
    const auto cachedBytes = static_cast<cuuint64_t>(
        std::max<int64_t>(DeviceAllocationCache::processCachedBytes(), 0));
    bool synchronized = false;
    for (const auto& entry : pools_) {
      if (entry.keepBytes == kNeverTrim) {
        continue;
      }
      cuuint64_t used = 0;
      cuuint64_t reserved = 0;
      if (!poolUsage(entry.pool, used, reserved)) {
        continue;
      }
      if (withoutCached(used, cachedBytes) < idleLiveBytes &&
          reserved > entry.keepBytes + marginBytes) {
        // Patch 71: a trim unmaps the pool's free memory. A kernel or copy
        // still reading a buffer that was freed on another stream (a
        // cross-stream use after free, benign while the memory stays mapped
        // in the pool) then faults: the GPU core dumps of the worker crashes
        // of 2026-11-05..07 (Xid 13 "MMU Fault") hold a cudf hash_partition
        // row hasher, a join retrieve kernel and a device memcpy, each
        // reading an unmapped address. The trim runs only while the pool's
        // live allocations are small, so waiting for the device's queued work
        // first costs little and leaves nothing in flight on the memory that
        // goes.
        if (!synchronized) {
          auto const syncStatus = cudaDeviceSynchronize();
          if (syncStatus != cudaSuccess) {
            LOG(WARNING) << "cudf async pool idle trimmer: "
                            "cudaDeviceSynchronize failed before the trim: "
                         << cudaGetErrorString(syncStatus) << "; not trimming";
            return;
          }
          synchronized = true;
          // Live allocations may have grown while the device drained.
          if (!poolUsage(entry.pool, used, reserved) ||
              withoutCached(used, cachedBytes) >= idleLiveBytes ||
              reserved <= entry.keepBytes + marginBytes) {
            continue;
          }
        }
        auto const status = cudaMemPoolTrimTo(entry.pool, entry.keepBytes);
        LOG(INFO) << "cudf async pool trimmed: reserved " << (reserved >> 20)
                  << " MiB -> <= " << (entry.keepBytes >> 20) << " MiB (live "
                  << (used >> 20) << " MiB), status " << static_cast<int>(status);
      }
    }
  }

 private:
  struct Entry {
    cudaMemPool_t pool;
    size_t keepBytes;
  };

  // Patch 147: the pool's used bytes less what the caches hold of them.
  static cuuint64_t withoutCached(cuuint64_t used, cuuint64_t cachedBytes) {
    return used > cachedBytes ? used - cachedBytes : 0;
  }

  static bool
  poolUsage(cudaMemPool_t pool, cuuint64_t& used, cuuint64_t& reserved) {
    return cudaMemPoolGetAttribute(
               pool, cudaMemPoolAttrUsedMemCurrent, &used) == cudaSuccess &&
        cudaMemPoolGetAttribute(
            pool, cudaMemPoolAttrReservedMemCurrent, &reserved) == cudaSuccess;
  }

  std::mutex mutex_;
  std::vector<Entry> pools_;
};

// Idle trimmer for the "async" memory resource. The RMM cuda_async pool is
// created with its default (unbounded) release threshold, so memory freed by a
// query stays reserved in the pool for the lifetime of the process: after a
// long session the pool held 71-93 GB of a 96 GB GPU and the next large query
// failed with out-of-memory although it ran stand-alone. A release threshold
// instead made queries whose working set exceeds it ~45 % slower (map/unmap
// churn at every stream synchronisation), so a background thread trims each
// pool to its keep size ('percent' % of the device memory, see
// asyncPoolKeepBytes()) only while the worker is idle: every 2 s, when the
// pool's live allocations are below 10 % of the device and it reserves more
// than the keep size plus a 1 GiB margin (the pool rounds its reserve up a few
// MiB after a trim). The thread is detached and started once per process; it
// finds the pools to trim in the registry.
void startAsyncPoolIdleTrimmer() {
  static std::once_flag once;
  std::call_once(once, [] {
    // Patch 92: experiment switch (cudf.async_pool_idle_trim_enabled=false).
    if (!CudfConfig::getInstance().asyncPoolIdleTrimEnabled) {
      LOG(INFO) << "cudf async pool idle trimmer: disabled by "
                   "cudf.async_pool_idle_trim_enabled=false";
      return;
    }
    int device = 0;
    cudaGetDevice(&device);
    size_t freeMem = 0, totalMem = 0;
    if (cudaMemGetInfo(&freeMem, &totalMem) != cudaSuccess || totalMem == 0) {
      LOG(WARNING) << "cudf async pool idle trimmer: cudaMemGetInfo failed, "
                      "trimmer not started";
      return;
    }
    const size_t idleLiveBytes = totalMem / 10;
    LOG(INFO) << "cudf async pool idle trimmer: trims a pool while its live "
                 "allocations are < "
              << (idleLiveBytes >> 20) << " MiB";
    std::thread([device, idleLiveBytes] {
      cudaSetDevice(device);
      constexpr size_t kTrimMarginBytes = size_t{1} << 30;
      while (true) {
        std::this_thread::sleep_for(std::chrono::seconds(2));
        AsyncPoolRegistry::instance().trimIdlePools(
            idleLiveBytes, kTrimMarginBytes);
      }
    }).detach();
  });
}

// Reserve the idle trimmer leaves to a pool: 'percent' % of the device memory.
size_t asyncPoolKeepBytes(int percent) {
  size_t freeMem = 0, totalMem = 0;
  if (cudaMemGetInfo(&freeMem, &totalMem) != cudaSuccess || totalMem == 0) {
    LOG(WARNING) << "cudf async pool idle trimmer: cudaMemGetInfo failed, "
                    "the pool is not trimmed";
    return AsyncPoolRegistry::kNeverTrim;
  }
  const int clamped = std::max(1, std::min(percent, 100));
  const auto keepBytes = static_cast<size_t>(totalMem / 100.0 * clamped);
  LOG(INFO) << "cudf async pool idle trimmer: keep <= " << (keepBytes >> 20)
            << " MiB reserved";
  return keepBytes;
}

// Keeps a pool in the registry for as long as it exists; shared by the copies
// of the resource that owns the pool.
class AsyncPoolRegistration {
 public:
  AsyncPoolRegistration(cudaMemPool_t pool, int percent) : pool_(pool) {
    // The pool is added last: should either step throw, nothing refers to it.
    startAsyncPoolIdleTrimmer();
    AsyncPoolRegistry::instance().add(pool_, asyncPoolKeepBytes(percent));
  }

  ~AsyncPoolRegistration() {
    AsyncPoolRegistry::instance().remove(pool_);
  }

  AsyncPoolRegistration(const AsyncPoolRegistration&) = delete;
  AsyncPoolRegistration& operator=(const AsyncPoolRegistration&) = delete;

 private:
  const cudaMemPool_t pool_;
};

// An rmm::mr::cuda_async_memory_resource whose pool is registered for as long
// as any copy of the resource is alive: copies share the pool (a
// cuda::mr::shared_resource) and the registration, and the registration is
// released before the pool, so the pool leaves the registry, and any in-flight
// query or trim of it completes, before cudaMemPoolDestroy.
class RegisteredAsyncMemoryResource {
 public:
  explicit RegisteredAsyncMemoryResource(int percent)
      : mr_{},
        registration_(
            std::make_shared<AsyncPoolRegistration>(
                mr_.pool_handle(),
                percent)) {
    // Patch 93: leave the CUDA runtime its headroom (kernel launches need
    // device memory of their own) by releasing the pool's free memory above
    // a fraction of the device; 0 keeps RMM's unbounded default.
    const auto thresholdPercent =
        CudfConfig::getInstance().asyncPoolReleaseThresholdPercent;
    if (thresholdPercent > 0 && thresholdPercent < 100) {
      size_t freeMem = 0, totalMem = 0;
      if (cudaMemGetInfo(&freeMem, &totalMem) == cudaSuccess && totalMem > 0) {
        cuuint64_t threshold = static_cast<cuuint64_t>(
            totalMem / 100.0 * static_cast<double>(thresholdPercent));
        const auto status = cudaMemPoolSetAttribute(
            mr_.pool_handle(), cudaMemPoolAttrReleaseThreshold, &threshold);
        LOG(INFO) << "cudf async pool: release threshold "
                  << (threshold >> 20) << " MiB (" << thresholdPercent
                  << "% of the device), status "
                  << cudaGetErrorString(status);
      }
    }
  }

  [[nodiscard]] void* allocate_sync(std::size_t bytes, std::size_t alignment) {
    return mr_.allocate_sync(bytes, alignment);
  }

  void deallocate_sync(
      void* ptr,
      std::size_t bytes,
      std::size_t alignment) noexcept {
    mr_.deallocate_sync(ptr, bytes, alignment);
  }

  [[nodiscard]] void*
  allocate(cuda::stream_ref stream, std::size_t bytes, std::size_t alignment) {
    return mr_.allocate(stream, bytes, alignment);
  }

  void deallocate(
      cuda::stream_ref stream,
      void* ptr,
      std::size_t bytes,
      std::size_t alignment) noexcept {
    mr_.deallocate(stream, ptr, bytes, alignment);
  }

  [[nodiscard]] bool operator==(
      const RegisteredAsyncMemoryResource& other) const noexcept {
    return mr_ == other.mr_;
  }

  [[nodiscard]] bool operator!=(
      const RegisteredAsyncMemoryResource& other) const noexcept {
    return !(*this == other);
  }

  friend void get_property(
      const RegisteredAsyncMemoryResource&,
      cuda::mr::device_accessible) noexcept {}

 private:
  // Declared before 'registration_' so that it is destroyed after it.
  rmm::mr::cuda_async_memory_resource mr_;
  std::shared_ptr<AsyncPoolRegistration> registration_;
};

} // namespace

namespace {

// Patch 76: the device memory figures behind availableDeviceMemoryBytes() and
// deviceMemoryLow(), refreshed by whichever caller finds them older than
// kSnapshotMaxAgeNs, one refresher at a time. cudaMemGetInfo and the pools'
// cudaMemPoolGetAttribute take the driver's lock; the DISTINCT asked per
// input batch and the scans per chunk, from hundreds of driver threads at
// once, and every CUDA call of the worker slowed down with them (the final
// DISTINCT of G00165 took 30x longer than before those checks). Decisions
// about memory pressure tolerate figures a few tens of milliseconds old.
struct DeviceMemorySnapshot {
  int64_t atNs{0};
  size_t freeBytes{0};
  size_t totalBytes{0};
  size_t slackBytes{0};
  // Patch 147: bytes the device allocation caches hold. The device and the
  // pools count them as used, but an allocation the device refuses gets them
  // back (the caches are flushed before the refusal is raised), so they are
  // memory an allocation can still obtain.
  size_t cachedBytes{0};
  bool valid{false};
};

constexpr int64_t kSnapshotMaxAgeNs = 20'000'000; // 20 ms

std::mutex snapshotMutex;
DeviceMemorySnapshot snapshot;
std::atomic<int64_t> snapshotAtNs{0};
std::atomic<bool> snapshotRefreshing{false};
std::optional<bool> deviceMemoryLowOverride;

int64_t nowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

void refreshSnapshot() {
  DeviceMemorySnapshot fresh;
  fresh.atNs = nowNs();
  fresh.valid = cudaMemGetInfo(&fresh.freeBytes, &fresh.totalBytes) ==
          cudaSuccess &&
      fresh.totalBytes > 0;
  if (fresh.valid) {
    fresh.slackBytes = AsyncPoolRegistry::instance().slackBytes();
    fresh.cachedBytes = static_cast<size_t>(
        std::max<int64_t>(DeviceAllocationCache::processCachedBytes(), 0));
  }
  std::lock_guard<std::mutex> lock(snapshotMutex);
  snapshot = fresh;
  snapshotAtNs.store(fresh.atNs, std::memory_order_release);
}

DeviceMemorySnapshot currentSnapshot() {
  if (nowNs() - snapshotAtNs.load(std::memory_order_acquire) >
      kSnapshotMaxAgeNs) {
    // One refresher; the others take what is there (or wait for the first
    // snapshot of the process).
    bool expected = false;
    if (snapshotRefreshing.compare_exchange_strong(expected, true)) {
      refreshSnapshot();
      snapshotRefreshing.store(false);
    } else if (snapshotAtNs.load(std::memory_order_acquire) == 0) {
      while (snapshotRefreshing.load()) {
        std::this_thread::yield();
      }
    }
  }
  std::lock_guard<std::mutex> lock(snapshotMutex);
  return snapshot;
}

} // namespace

void refreshDeviceMemorySnapshot() {
  refreshSnapshot();
}

void setDeviceMemoryLowForTesting(std::optional<bool> low) {
  std::lock_guard<std::mutex> lock(snapshotMutex);
  deviceMemoryLowOverride = low;
}

size_t availableDeviceMemoryBytes() {
  const auto s = currentSnapshot();
  return s.valid ? s.freeBytes + s.slackBytes + s.cachedBytes : 0;
}

bool deviceMemoryLow(double freeFraction) {
  {
    std::lock_guard<std::mutex> lock(snapshotMutex);
    if (deviceMemoryLowOverride.has_value()) {
      return *deviceMemoryLowOverride;
    }
  }
  const auto s = currentSnapshot();
  if (!s.valid) {
    return false;
  }
  const bool low =
      static_cast<double>(s.freeBytes + s.slackBytes + s.cachedBytes) <
      static_cast<double>(s.totalBytes) * freeFraction;
  if (low) {
    // Patch 77: the figures behind a low verdict, at most once per 5 s, so a
    // worker log shows when a query's spills and waits were decided and why.
    static std::atomic<int64_t> lastLogNs{0};
    const auto now = nowNs();
    auto last = lastLogNs.load(std::memory_order_relaxed);
    if (now - last > 5'000'000'000 &&
        lastLogNs.compare_exchange_strong(last, now)) {
      LOG(INFO) << "device memory low: free " << (s.freeBytes >> 20)
                << " MiB + pool slack " << (s.slackBytes >> 20)
                << " MiB + allocation cache " << (s.cachedBytes >> 20)
                << " MiB < " << static_cast<int>(freeFraction * 100) << "% of "
                << (s.totalBytes >> 20) << " MiB";
    }
  }
  return low;
}

// Patch 105: see GpuResources.h.
void releaseIdleDeviceMemoryNow() {
  // Patch 115: the parked frees first, so that the synchronisation below
  // finds them enqueued and the pool can return their memory.
  StreamFencedResource::flushAll();
  // Patch 147: then the blocks the device allocation caches hold, each on
  // the stream of its list, for the same reason.
  DeviceAllocationCache::flushAll();
  // The async pool returns its reserve above the release threshold to the
  // driver at a stream, event or device synchronisation; an idle worker makes
  // none between two queries, so the device stays as full as the last query
  // left it until something synchronises.
  auto const syncStatus = cudaDeviceSynchronize();
  if (syncStatus != cudaSuccess) {
    LOG(WARNING) << "releaseIdleDeviceMemoryNow: cudaDeviceSynchronize failed: "
                 << cudaGetErrorString(syncStatus);
    (void)cudaGetLastError();
    return;
  }
  size_t freeMem = 0;
  size_t totalMem = 0;
  if (cudaMemGetInfo(&freeMem, &totalMem) != cudaSuccess || totalMem == 0) {
    (void)cudaGetLastError();
    return;
  }
  // The idle trimmer's tick: pools whose live allocations are below 10% of
  // the device and whose reserve exceeds the keep size by over 1 GiB.
  constexpr size_t kTrimMarginBytes = size_t{1} << 30;
  AsyncPoolRegistry::instance().trimIdlePools(
      totalMem / 10, kTrimMarginBytes);
}

cuda::mr::any_resource<cuda::mr::device_accessible> createMemoryResource(
    std::string_view mode,
    int percent) {
  if (mode == "cuda") {
    return rmm::mr::cuda_memory_resource{};
  } else if (mode == "pool") {
    return rmm::mr::pool_memory_resource(
        rmm::mr::cuda_memory_resource{},
        rmm::percent_of_free_device_memory(percent));
  } else if (mode == "async") {
    // Default (unbounded) release threshold; see startAsyncPoolIdleTrimmer()
    // for how reserved-but-unused memory is returned while the worker is idle.
    return RegisteredAsyncMemoryResource(percent);
  } else if (mode == "arena") {
    return rmm::mr::arena_memory_resource(
        rmm::mr::cuda_memory_resource{},
        rmm::percent_of_free_device_memory(percent));
  } else if (mode == "managed") {
    return rmm::mr::managed_memory_resource{};
  } else if (mode == "managed_pool") {
    return rmm::mr::pool_memory_resource(
        rmm::mr::managed_memory_resource{},
        rmm::percent_of_free_device_memory(percent));
  } else if (mode == "managed_async") {
    return rmm::mr::cuda_async_managed_memory_resource{};
  } else if (mode == "prefetch_managed") {
    cudf::prefetch::enable();
    return rmm::mr::prefetch_resource_adaptor(
        rmm::mr::managed_memory_resource{});
  } else if (mode == "prefetch_managed_pool") {
    cudf::prefetch::enable();
    return rmm::mr::prefetch_resource_adaptor(
        rmm::mr::pool_memory_resource(
            rmm::mr::managed_memory_resource{},
            rmm::percent_of_free_device_memory(percent)));
  } else if (mode == "prefetch_managed_async") {
    cudf::prefetch::enable();
    return rmm::mr::prefetch_resource_adaptor(
        rmm::mr::cuda_async_managed_memory_resource{});
  }
  VELOX_FAIL(
      "Unknown memory resource mode: " + std::string(mode) +
      "\nExpecting: cuda, pool, async, arena, managed, prefetch_managed, " +
      "managed_pool, prefetch_managed_pool, managed_async, prefetch_managed_async");
}

namespace {

thread_local bool deviceAllocationRetryEnabled = true;

// The retry episode of this thread: a failed allocation and the retries that
// follow it. A new failure more than a second after the last retry starts a
// new episode, so a thread that once waited keeps its full budget for later.
struct RetryEpisode {
  std::chrono::steady_clock::time_point lastRetry{};
  int64_t waitedMs{0};
  int64_t delayMs{5};
  int64_t retries{0};
};
thread_local RetryEpisode retryEpisode;

// rmm::mr::failure_callback_t: returns true to retry the allocation.
bool retryDeviceAllocation(std::size_t bytes, void* /*arg*/) {
  const auto maxMs = CudfConfig::getInstance().deviceAllocRetryMaxMs;
  if (maxMs <= 0 || !deviceAllocationRetryEnabled) {
    return false;
  }
  auto& episode = retryEpisode;
  if (currentTaskCancelled()) {
    // Patch 106: the query is dying; its out-of-memory is raised at once so
    // the driver closes and frees what it holds.
    noteCancelledTaskWaitSkipped();
    VLOG(1) << "device allocation of " << bytes
            << " bytes refused for a cancelled task: not retried";
    episode = RetryEpisode{};
    return false;
  }
  const auto now = std::chrono::steady_clock::now();
  if (episode.retries > 0 &&
      now - episode.lastRetry > std::chrono::seconds(1)) {
    episode = RetryEpisode{};
  }
  if (episode.waitedMs >= maxMs) {
    LOG(WARNING) << "device allocation of " << bytes << " bytes still fails after "
                 << episode.retries << " retries over " << episode.waitedMs
                 << " ms (cudf.device_alloc_retry_max_ms = " << maxMs
                 << "); raising the out-of-memory";
    episode = RetryEpisode{};
    return false;
  }
  const auto delay = std::min<int64_t>(episode.delayMs, maxMs - episode.waitedMs);
  std::this_thread::sleep_for(std::chrono::milliseconds(delay));
  episode.waitedMs += delay;
  episode.delayMs = std::min<int64_t>(200, episode.delayMs * 2);
  ++episode.retries;
  episode.lastRetry = std::chrono::steady_clock::now();
  if (episode.retries == 1) {
    VLOG(1) << "device allocation of " << bytes
            << " bytes failed; retrying after waits of up to " << maxMs
            << " ms";
  }
  return true;
}

} // namespace

cuda::mr::any_resource<cuda::mr::device_accessible> withDeviceAllocationRetry(
    cuda::mr::any_resource<cuda::mr::device_accessible> upstream) {
  if (CudfConfig::getInstance().deviceAllocRetryMaxMs <= 0) {
    return upstream;
  }
  return rmm::mr::failure_callback_resource_adaptor<rmm::out_of_memory>(
      std::move(upstream), &retryDeviceAllocation, nullptr);
}

void setDeviceAllocationRetryEnabledForThread(bool enabled) {
  deviceAllocationRetryEnabled = enabled;
  // Patch 147: a thread that does not wait for memory does not return the
  // cached blocks of the worker either, one driver call each, nor wait for
  // the thread that does.
  DeviceAllocationCache::setRefusalFlushEnabledForThread(enabled);
}

bool deviceAllocationRetryEnabledForThread() {
  return deviceAllocationRetryEnabled;
}

// Patch 115: the pool streams of every thread that pre-grew its cuDF stream
// pool (Patch 105), with one event per stream for the fence. cuDF keeps a
// thread's pool when the thread exits and hands it to a later thread (the
// pool registry in stream_pool.cpp recycles pools and never destroys them),
// so the stream handles stay valid for the life of the process and an entry
// belongs to a pool, not to a thread: a thread that takes over a recycled
// pool finds that pool's entry. Entries and their events are never destroyed:
// a batch of parked frees may name an entry whose thread is gone, and a
// thread_local destructor must not call into CUDA.
namespace {

struct ThreadStreams {
  std::vector<cudaStream_t> streams;
  std::vector<cudaEvent_t> events;
  // A record on one of the events and the wait on it must not interleave
  // with another fence's.
  std::mutex mutex;
};

struct ThreadStreamsRegistry {
  std::mutex mutex;
  std::unordered_map<const cudf::detail::cuda_stream_pool*, ThreadStreams*>
      byPool;
};

ThreadStreamsRegistry& threadStreamsRegistry() {
  static auto* const registry = new ThreadStreamsRegistry();
  return *registry;
}

// The calling thread's entry; null until the thread's pool was grown.
// Trivially destructible, so a free that runs while the thread is torn down
// still reads it.
thread_local ThreadStreams* currentThreadStreams = nullptr;

// Lists the calling thread's pool streams for the fence. The pool holds its
// maximum, 'size' streams, by now and cannot grow past it, so the list stays
// complete. Called once per thread, by ensureThreadStreamPool().
void registerThreadStreams(std::size_t size) noexcept {
  try {
    auto& pool = cudf::detail::current_cuda_stream_pool();
    auto& registry = threadStreamsRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    if (const auto it = registry.byPool.find(&pool);
        it != registry.byPool.end()) {
      currentThreadStreams = it->second;
      return;
    }
    auto entry = std::make_unique<ThreadStreams>();
    const auto listStream = [&entry](cudaStream_t handle) {
      // The per-thread default stream handle names the stream of whichever
      // thread records on it, so it cannot be listed for this thread.
      if (handle == cudaStreamPerThread) {
        return;
      }
      if (std::find(entry->streams.begin(), entry->streams.end(), handle) ==
          entry->streams.end()) {
        entry->streams.push_back(handle);
      }
    };
    // The pool hands its streams out round-robin: asking for twice its size
    // returns every one of them (de-duplicated by handle).
    for (const auto& stream : pool.get_streams(2 * size)) {
      listStream(stream.get());
    }
    // The default stream too: in this build it is the legacy default stream,
    // on which the expression kernels and the scalars run, so a reader there
    // is covered as well. An event recorded on it stands for the work queued
    // on it, and on every blocking stream, by then; only a release stream
    // waits for it.
    listStream(cudf::get_default_stream(cudf::allow_default_stream).get());
    // Patch 147: these streams live as long as the process (cuDF recycles a
    // thread's pool and never destroys one; the default stream is the
    // context's), so the device allocation caches may keep free lists for
    // them. cudaStreamPerThread is not among them: its handle names another
    // stream on every thread, and a block must return to the stream it was
    // freed on.
    for (auto handle : entry->streams) {
      DeviceAllocationCache::addCacheableStream(handle);
    }
    entry->events.reserve(entry->streams.size());
    for (std::size_t i = 0; i < entry->streams.size(); ++i) {
      cudaEvent_t event = nullptr;
      const auto status =
          cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
      if (status != cudaSuccess) {
        (void)cudaGetLastError();
        for (auto created : entry->events) {
          (void)cudaEventDestroy(created);
        }
        LOG(WARNING) << "StreamFencedResource: cudaEventCreateWithFlags "
                     << "failed (" << cudaGetErrorString(status)
                     << "); this thread's frees are ordered behind their own "
                     << "stream only";
        return;
      }
      entry->events.push_back(event);
    }
    try {
      registry.byPool.emplace(&pool, entry.get());
    } catch (const std::exception& e) {
      for (auto created : entry->events) {
        (void)cudaEventDestroy(created);
      }
      LOG(WARNING) << "StreamFencedResource: registering the thread's pool "
                   << "streams failed (" << e.what()
                   << "); this thread's frees are ordered behind their own "
                   << "stream only";
      return;
    }
    currentThreadStreams = entry.release();
  } catch (const std::exception& e) {
    LOG(WARNING) << "StreamFencedResource: listing the thread's pool streams "
                 << "failed (" << e.what()
                 << "); this thread's frees are ordered behind their own "
                 << "stream only";
  }
}

} // namespace

// Patch 127: see SameStreamScope in GpuResources.h.
struct SameStreamScopeState {
  // The scope's stream.
  cudaStream_t stream{nullptr};
  // The buffers allocated on 'stream' inside the scope and not freed yet.
  folly::F14FastSet<void*> live;
  // Scopes open on 'stream', the outermost included.
  int32_t depth{0};
  // Scopes open on another stream inside this one: inserts and exemptions
  // are off while > 0.
  int32_t suspended{0};
};

namespace {

// The scope open on the calling thread, null outside one. Trivially
// destructible, so a free that runs while the thread is torn down reads it
// (and finds no scope).
thread_local SameStreamScopeState* currentScope = nullptr;

// The storage of the thread's last scope, taken by its next one, so that a
// scope allocates no host memory per operator call while its set stays small
// (folly's F14 set releases a table of 16 or more chunks, some 200 entries,
// on clear(), so a call whose live set grew that far re-grows the table on
// the next call's inserts: microseconds, host only). Host memory only: its
// destruction at thread exit calls into no CUDA, and only a scope's
// constructor and destructor touch it, never a free.
thread_local std::unique_ptr<SameStreamScopeState> spareScopeState;

// The switches of ScopeOptions and the counters of ScopeCounters, process
// wide (the scopes belong to threads, not to a resource; two fenced
// resources, the main and a separate output one, share them).
struct ScopeSettings {
  std::atomic<bool> enabled{true};
  std::atomic<uint32_t> operators{StreamFencedResource::scopeOperatorBit(
      StreamFencedResource::ScopeOperator::kFilterProject)};
  std::atomic<bool> trackOnly{false};
  std::atomic<bool> largeFreeAlone{true};
  std::atomic<bool> ownStreamEvents{false};
  std::atomic<bool> poisonOnFree{false};
  // Tests only (setScopeEscapeRuleForTesting).
  std::atomic<bool> escapeRule{true};
  std::atomic<int64_t> sameStreamFrees{0};
  std::atomic<int64_t> scopedAllocations{0};
  std::atomic<int64_t> escapedAllocations{0};
  std::atomic<int64_t> unwindFencedFrees{0};
  std::atomic<int64_t> scopeStreamMismatch{0};
  std::atomic<int64_t> suspendedFencedFrees{0};
  std::atomic<int64_t> inertScopes{0};
  std::atomic<int64_t> largeFreesReleasedAlone{0};
};

ScopeSettings& scopeSettings() {
  static auto* const settings = new ScopeSettings();
  return *settings;
}

// The legacy default stream (either handle) and the per-thread default
// stream: a scope on them is inert (R7). The scalars and literals of the
// expression tree live on the legacy default stream and are never exempt.
bool isDefaultStreamHandle(cudaStream_t handle) noexcept {
  return handle == nullptr || handle == cudaStreamLegacy ||
      handle == cudaStreamPerThread;
}

} // namespace

// Patch 97 and Patch 115: see StreamFencedResource in GpuResources.h.
struct StreamFencedResource::State {
  struct PendingFree {
    void* ptr;
    std::size_t bytes;
    std::size_t alignment;
    // Recorded on the buffer's own stream when the free was parked: the work
    // that stream had queued before the free. Null for a free on a pool
    // stream of the thread that parked it (Patch 159): the release fences
    // that thread's pool streams as of the release, which covers it.
    cudaEvent_t event;
  };

  // The parked frees one fence releases.
  struct Batch {
    std::vector<PendingFree> frees;
    // The registered threads that parked one of 'frees'.
    std::vector<ThreadStreams*> threads;
    std::size_t bytes{0};

    void swap(Batch& other) noexcept {
      frees.swap(other.frees);
      threads.swap(other.threads);
      std::swap(bytes, other.bytes);
    }

    void clear() noexcept {
      frees.clear();
      threads.clear();
      bytes = 0;
    }
  };

  // Streams of its own that the fence enqueues the parked frees on. A batch
  // waits for the streams of several threads; were it enqueued on a caller's
  // stream, that caller's next kernels would wait for them too.
  static constexpr std::size_t kNumReleaseStreams = 8;
  // Bounds on what is set aside up front or kept for reuse, whatever the
  // configured batch.
  static constexpr std::size_t kMaxReservedFrees = 4'096;
  static constexpr std::size_t kMaxSpareEvents = 16'384;

  cuda::mr::any_resource<cuda::mr::device_accessible> upstream;
  // Patch 115: frees are parked until this many, or this many bytes, are
  // pending, and are then released behind one fence. A count of 1 fences
  // every free on its own (Patch 97).
  const std::size_t batchCount;
  const std::size_t batchBytes;

  // Per-free mode: the pool streams of the thread that created the resource,
  // with one event each.
  std::vector<cudaStream_t> streams;
  std::vector<cudaEvent_t> events;

  // Batching mode: the release streams, with one event each for an
  // allocation that has to wait for them.
  std::vector<cudaStream_t> releaseStreams;
  std::vector<cudaEvent_t> releaseEvents;
  std::mutex releaseEventMutex;

  // Guards 'events' in per-free mode (a record and the wait on it must not
  // interleave with another fence) and, in batching mode, everything below
  // down to 'nextReleaseStream'.
  mutable std::mutex mutex;
  Batch pending;
  // The storage of a released batch, kept for the next one.
  Batch recycled;
  std::vector<cudaEvent_t> spareEvents;
  std::size_t nextReleaseStream{0};

  // Batches taken off 'pending' whose frees are not all enqueued yet.
  std::atomic<int> flushing{0};
  std::atomic<int64_t> fences{0};
  std::atomic<int64_t> deferredFrees{0};
  std::atomic<int64_t> threadFences{0};
  std::atomic<int64_t> unparkedFrees{0};
  std::atomic<int64_t> eventlessFrees{0};

  State(
      cuda::mr::any_resource<cuda::mr::device_accessible> up,
      int32_t count,
      int64_t bytes)
      : upstream(std::move(up)),
        batchCount(static_cast<std::size_t>(std::max<int32_t>(count, 1))),
        batchBytes(static_cast<std::size_t>(std::max<int64_t>(bytes, 1))) {
    try {
      if (batching()) {
        createReleaseStreams();
      } else {
        listPoolStreams();
      }
    } catch (...) {
      destroyHandles();
      throw;
    }
  }

  ~State() {
    if (batching()) {
      // Frees still parked: no caller is left to queue work, so once the
      // device is idle they go upstream synchronously. The frees of earlier
      // batches are enqueued on the release streams, which are drained before
      // the upstream goes away.
      if (!pending.frees.empty()) {
        (void)cudaDeviceSynchronize();
        for (const auto& free : pending.frees) {
          upstream.deallocate_sync(free.ptr, free.bytes, free.alignment);
        }
      }
      for (auto stream : releaseStreams) {
        (void)cudaStreamSynchronize(stream);
      }
    }
    destroyHandles();
  }

  bool batching() const {
    return batchCount > 1;
  }

  // Per-free mode. The pool hands its streams out round-robin: asking for
  // more than it holds returns every one of them (de-duplicated by handle).
  void listPoolStreams() {
    for (const auto& stream :
         cudf::detail::current_cuda_stream_pool().get_streams(64)) {
      const cudaStream_t handle = stream.get();
      if (std::find(streams.begin(), streams.end(), handle) == streams.end()) {
        streams.push_back(handle);
      }
    }
    events.reserve(streams.size());
    for (std::size_t i = 0; i < streams.size(); ++i) {
      events.push_back(createEvent());
    }
    LOG(INFO) << "StreamFencedResource: frees are fenced behind "
              << streams.size() << " pool streams, one fence per free";
  }

  // Batching mode.
  void createReleaseStreams() {
    releaseStreams.reserve(kNumReleaseStreams);
    releaseEvents.reserve(kNumReleaseStreams);
    for (std::size_t i = 0; i < kNumReleaseStreams; ++i) {
      cudaStream_t stream = nullptr;
      // Non-blocking, as the cuDF pool streams are: the legacy default stream
      // does not synchronise with it.
      const auto status =
          cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
      VELOX_CHECK(
          status == cudaSuccess,
          "StreamFencedResource: cudaStreamCreateWithFlags failed: {}",
          cudaGetErrorString(status));
      releaseStreams.push_back(stream);
      releaseEvents.push_back(createEvent());
    }
    pending.frees.reserve(std::min(batchCount, kMaxReservedFrees));
    recycled.frees.reserve(std::min(batchCount, kMaxReservedFrees));
    spareEvents.reserve(kMaxSpareEvents);
    LOG(INFO) << "StreamFencedResource: frees are parked and released on "
              << releaseStreams.size() << " release streams, behind their own "
              << "stream and the pool streams of the threads that freed "
              << "them, one fence per " << batchCount << " frees or "
              << batchBytes << " bytes";
  }

  static cudaEvent_t createEvent() {
    cudaEvent_t event = nullptr;
    const auto status =
        cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
    VELOX_CHECK(
        status == cudaSuccess,
        "StreamFencedResource: cudaEventCreateWithFlags failed: {}",
        cudaGetErrorString(status));
    return event;
  }

  void destroyHandles() noexcept {
    for (const auto& free : pending.frees) {
      if (free.event != nullptr) {
        (void)cudaEventDestroy(free.event);
      }
    }
    pending.clear();
    for (auto event : spareEvents) {
      (void)cudaEventDestroy(event);
    }
    spareEvents.clear();
    for (auto event : events) {
      (void)cudaEventDestroy(event);
    }
    events.clear();
    for (auto event : releaseEvents) {
      (void)cudaEventDestroy(event);
    }
    releaseEvents.clear();
    for (auto stream : releaseStreams) {
      (void)cudaStreamDestroy(stream);
    }
    releaseStreams.clear();
  }

  // Per-free mode: orders 'stream' after the work queued on every other
  // listed stream now. The caller holds 'mutex'.
  void fenceLocked(cuda::stream_ref stream) noexcept {
    for (std::size_t i = 0; i < streams.size(); ++i) {
      if (streams[i] == stream.get()) {
        continue;
      }
      if (cudaEventRecord(events[i], streams[i]) != cudaSuccess) {
        continue; // sticky device error: the free goes on, the query fails.
      }
      (void)cudaStreamWaitEvent(stream.get(), events[i], 0);
    }
    fences.fetch_add(1, std::memory_order_relaxed);
  }

  // Keeps 'event' for a later free. The caller holds 'mutex'.
  void recycleEventLocked(cudaEvent_t event) noexcept {
    if (spareEvents.size() < spareEvents.capacity()) {
      spareEvents.push_back(event); // within the capacity: does not allocate.
    } else {
      (void)cudaEventDestroy(event);
    }
  }

  // Parks a free into 'batch': an event recorded on its own stream now stands
  // for the work that stream had queued before the free, wherever the free is
  // enqueued later. 'batch' is the pending list, or a batch of its own for a
  // free that is released alone (Patch 127, R10). False when the free cannot
  // be parked. The caller holds 'mutex'.
  bool parkLocked(
      cuda::stream_ref stream,
      void* ptr,
      std::size_t bytes,
      std::size_t alignment,
      ThreadStreams* thread,
      Batch& batch) noexcept {
    cudaEvent_t event = nullptr;
    // Patch 159: releaseBatch() orders the frees of a batch behind every pool
    // stream of each thread that parked one, as of the release. A free on
    // one of those streams is covered by that, later, point: no event.
    const bool covered = thread != nullptr &&
        !scopeSettings().ownStreamEvents.load(std::memory_order_relaxed) &&
        std::find(
            thread->streams.begin(), thread->streams.end(), stream.get()) !=
            thread->streams.end();
    if (covered) {
      eventlessFrees.fetch_add(1, std::memory_order_relaxed);
    } else {
      if (!spareEvents.empty()) {
        event = spareEvents.back();
        spareEvents.pop_back();
      } else if (
          cudaEventCreateWithFlags(&event, cudaEventDisableTiming) !=
          cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      if (cudaEventRecord(event, stream.get()) != cudaSuccess) {
        recycleEventLocked(event); // sticky device error: the query fails.
        return false;
      }
    }
    try {
      if (thread != nullptr &&
          (batch.threads.empty() || batch.threads.back() != thread) &&
          std::find(batch.threads.begin(), batch.threads.end(), thread) ==
              batch.threads.end()) {
        batch.threads.push_back(thread);
      }
      batch.frees.push_back(PendingFree{ptr, bytes, alignment, event});
    } catch (const std::exception&) {
      if (event != nullptr) {
        recycleEventLocked(event); // no host memory to park it.
      }
      return false;
    }
    batch.bytes += bytes;
    return true;
  }

  // Picks the stream that releases a batch and counts the batch as on its
  // way. The caller holds 'mutex' and then calls releaseBatch().
  cudaStream_t pickReleaseStreamLocked() noexcept {
    flushing.fetch_add(1, std::memory_order_acq_rel);
    const auto stream = releaseStreams[nextReleaseStream];
    nextReleaseStream = (nextReleaseStream + 1) % releaseStreams.size();
    return stream;
  }

  // Moves what is pending to 'batch', which is empty, and picks the stream
  // that releases it. The caller holds 'mutex' and then calls releaseBatch().
  cudaStream_t takePendingLocked(Batch& batch) noexcept {
    batch.swap(pending);
    pending.swap(recycled);
    return pickReleaseStreamLocked();
  }

  // The fence: enqueues the frees of 'batch' on 'releaseStream' behind (1)
  // the work each buffer's own stream had queued when it was freed and (2)
  // the work queued by now on every pool stream of the threads that freed
  // them. No lock is held around the upstream calls.
  void releaseBatch(cudaStream_t releaseStream, Batch& batch) noexcept {
    for (const auto& free : batch.frees) {
      if (free.event != nullptr) {
        (void)cudaStreamWaitEvent(releaseStream, free.event, 0);
      }
    }
    for (auto* thread : batch.threads) {
      std::lock_guard<std::mutex> lock(thread->mutex);
      for (std::size_t i = 0; i < thread->streams.size(); ++i) {
        if (cudaEventRecord(thread->events[i], thread->streams[i]) !=
            cudaSuccess) {
          continue; // sticky device error: the frees go on, the query fails.
        }
        (void)cudaStreamWaitEvent(releaseStream, thread->events[i], 0);
      }
      threadFences.fetch_add(1, std::memory_order_relaxed);
    }
    fences.fetch_add(1, std::memory_order_relaxed);
    const cuda::stream_ref stream{releaseStream};
    for (const auto& free : batch.frees) {
      upstream.deallocate(stream, free.ptr, free.bytes, free.alignment);
    }
    {
      // A wait has taken what its event stood for: the events can be recorded
      // again. The storage is handed back so that the next batch does not
      // allocate.
      std::lock_guard<std::mutex> lock(mutex);
      for (const auto& free : batch.frees) {
        if (free.event != nullptr) {
          recycleEventLocked(free.event);
        }
      }
      batch.clear();
      if (recycled.frees.capacity() < batch.frees.capacity()) {
        recycled.swap(batch);
      }
    }
    flushing.fetch_sub(1, std::memory_order_acq_rel);
  }

  // A free that could not be parked. Every pool stream of the calling thread
  // is drained, then the free goes on its own stream, as without the fence.
  void releaseUnparked(
      cuda::stream_ref stream,
      void* ptr,
      std::size_t bytes,
      std::size_t alignment,
      ThreadStreams* thread) noexcept {
    unparkedFrees.fetch_add(1, std::memory_order_relaxed);
    if (thread != nullptr) {
      for (auto threadStream : thread->streams) {
        (void)cudaStreamSynchronize(threadStream);
      }
    }
    upstream.deallocate(stream, ptr, bytes, alignment);
  }

  // Patch 127 (R2): a buffer the calling thread's open scope allocated on the
  // scope's stream is tracked. One on another stream (a fork stream, the
  // default stream), one allocated while a scope on another stream suspends
  // the tracking, and one that no host memory is left to track go untracked
  // and are fenced when they are freed.
  void noteScopedAllocation(
      cuda::stream_ref stream,
      void* ptr,
      std::size_t bytes) noexcept {
    auto* scope = currentScope;
    if (scope == nullptr || scope->suspended > 0 || ptr == nullptr ||
        bytes == 0 || stream.get() != scope->stream) {
      return;
    }
    bool inserted = false;
    try {
      inserted = scope->live.insert(ptr).second;
    } catch (const std::exception&) {
      return; // no host memory to track it: fenced when it is freed.
    }
    // An address already in the set (a stale entry of a buffer another thread
    // freed, re-served to this thread on the scope's stream) is one entry and
    // counts once.
    if (inserted) {
      scopeSettings().scopedAllocations.fetch_add(
          1, std::memory_order_relaxed);
    }
  }

  // Patch 127 (R3): frees a buffer the open scope tracked straight upstream,
  // on its own stream and in that stream's order, when it is freed on the
  // scope's stream, by the scope's thread, with no exception propagating and
  // no scope on another stream open inside this one. The pointer is erased
  // first, whatever the stream, so no entry outlives the free it stood for.
  // Returns true when the free went upstream here; false leaves it to the
  // fence, as Patch 115 fences it.
  bool exemptSameStreamFree(
      cuda::stream_ref stream,
      void* ptr,
      std::size_t bytes,
      std::size_t alignment) noexcept {
    auto* scope = currentScope;
    if (scope == nullptr || scope->live.erase(ptr) == 0) {
      return false;
    }
    auto& settings = scopeSettings();
    if (stream.get() != scope->stream) {
      settings.scopeStreamMismatch.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    if (std::uncaught_exceptions() > 0) {
      // A destructor free on the way out of the call: a throw between cuDF's
      // fork and join streams is the one way a same-stream temporary can be
      // freed while a kernel on another stream still reads it.
      settings.unwindFencedFrees.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    if (scope->suspended > 0) {
      // A scope on another stream, on a default stream or for an unlisted
      // operator is open inside this one (R5): fenced.
      settings.suspendedFencedFrees.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    settings.sameStreamFrees.fetch_add(1, std::memory_order_relaxed);
    if (settings.trackOnly.load(std::memory_order_relaxed)) {
      return false;
    }
    if (settings.poisonOnFree.load(std::memory_order_relaxed) &&
        cudaMemsetAsync(ptr, 0xDD, bytes, stream.get()) != cudaSuccess) {
      (void)cudaGetLastError(); // sticky device error: the query fails.
    }
    upstream.deallocate(stream, ptr, bytes, alignment);
    return true;
  }

  // A stream-ordered free of a real buffer that no scope exempted.
  void release(
      cuda::stream_ref stream,
      void* ptr,
      std::size_t bytes,
      std::size_t alignment) noexcept {
    if (!batching()) {
      {
        std::lock_guard<std::mutex> lock(mutex);
        fenceLocked(stream);
      }
      upstream.deallocate(stream, ptr, bytes, alignment);
      return;
    }
    ThreadStreams* const thread = currentThreadStreams;
    // Patch 127 (R10): a free of 'batchBytes' or more is released on its own,
    // behind its own stream's event and the freeing thread's pool streams,
    // and leaves the parked frees to the count cap with their own threads'
    // fences: a scan's 265 MB fetch buffers otherwise took every parked free
    // of some 20 threads, and the 33-pair fence of each, with each of them.
    const bool alone = bytes >= batchBytes &&
        scopeSettings().largeFreeAlone.load(std::memory_order_relaxed);
    Batch batch;
    cudaStream_t releaseStream = nullptr;
    bool parked = false;
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (alone) {
        parked = parkLocked(stream, ptr, bytes, alignment, thread, batch);
        if (parked) {
          releaseStream = pickReleaseStreamLocked();
        }
      } else {
        parked = parkLocked(stream, ptr, bytes, alignment, thread, pending);
        if (parked) {
          if (pending.frees.size() < batchCount &&
              pending.bytes < batchBytes) {
            deferredFrees.fetch_add(1, std::memory_order_relaxed);
            return;
          }
          releaseStream = takePendingLocked(batch);
        }
      }
    }
    if (!parked) {
      releaseUnparked(stream, ptr, bytes, alignment, thread);
      return;
    }
    if (alone) {
      scopeSettings().largeFreesReleasedAlone.fetch_add(
          1, std::memory_order_relaxed);
    }
    releaseBatch(releaseStream, batch);
  }

  // Releases what is pending behind one fence. Returns the number of frees.
  std::size_t flush() noexcept {
    Batch batch;
    cudaStream_t releaseStream = nullptr;
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (pending.frees.empty()) {
        return 0;
      }
      releaseStream = takePendingLocked(batch);
    }
    const auto released = batch.frees.size();
    releaseBatch(releaseStream, batch);
    return released;
  }

  // The upstream refused an allocation on 'stream'. Releases what is parked
  // and orders 'stream' behind the release streams, so that the next attempt
  // can take the memory of the frees enqueued there. False when no free is
  // parked or on its way: the refusal stands.
  bool releaseForRefusedAllocation(cuda::stream_ref stream) noexcept {
    bool released = flush() > 0;
    // Batches other threads took and have not enqueued yet (a short step:
    // no blocking call).
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    while (flushing.load(std::memory_order_acquire) > 0) {
      released = true;
      if (std::chrono::steady_clock::now() >= deadline) {
        break;
      }
      std::this_thread::yield();
    }
    std::lock_guard<std::mutex> lock(releaseEventMutex);
    if (!released) {
      // Frees of an earlier batch that still wait for their fence.
      for (auto releaseStream : releaseStreams) {
        if (cudaStreamQuery(releaseStream) != cudaSuccess) {
          (void)cudaGetLastError(); // cudaErrorNotReady is not an error.
          released = true;
          break;
        }
      }
    }
    if (!released) {
      return false;
    }
    // The legacy default stream is left out: a wait on it holds back every
    // blocking stream, and the device takes the dependency itself when it
    // reuses the memory.
    if (stream.get() != nullptr) {
      for (std::size_t i = 0; i < releaseStreams.size(); ++i) {
        if (cudaEventRecord(releaseEvents[i], releaseStreams[i]) !=
            cudaSuccess) {
          continue;
        }
        (void)cudaStreamWaitEvent(stream.get(), releaseEvents[i], 0);
      }
    }
    return true;
  }
};

namespace {
// Patch 115: the live fenced resources, for StreamFencedResource::flushAll().
struct FenceStates {
  std::mutex mutex;
  std::vector<std::weak_ptr<StreamFencedResource::State>> states;
};

FenceStates& fenceStates() {
  static auto* const states = new FenceStates();
  return *states;
}
} // namespace

StreamFencedResource::StreamFencedResource(
    cuda::mr::any_resource<cuda::mr::device_accessible> upstream)
    : StreamFencedResource(std::move(upstream), 1, 1) {}

StreamFencedResource::StreamFencedResource(
    cuda::mr::any_resource<cuda::mr::device_accessible> upstream,
    int32_t batchCount,
    int64_t batchBytes)
    : state_(
          std::make_shared<State>(std::move(upstream), batchCount, batchBytes)) {
  auto& registry = fenceStates();
  std::lock_guard<std::mutex> lock(registry.mutex);
  registry.states.erase(
      std::remove_if(
          registry.states.begin(),
          registry.states.end(),
          [](const auto& state) { return state.expired(); }),
      registry.states.end());
  registry.states.push_back(state_);
}

std::size_t StreamFencedResource::flushAll() noexcept {
  std::vector<std::shared_ptr<State>> live;
  {
    auto& registry = fenceStates();
    std::lock_guard<std::mutex> lock(registry.mutex);
    for (auto it = registry.states.begin(); it != registry.states.end();) {
      if (auto state = it->lock()) {
        live.push_back(std::move(state));
        ++it;
      } else {
        it = registry.states.erase(it);
      }
    }
  }
  std::size_t released = 0;
  for (const auto& state : live) {
    if (state->batching()) {
      released += state->flush();
    }
  }
  return released;
}

void* StreamFencedResource::allocate_sync(
    std::size_t bytes,
    std::size_t alignment) {
  return state_->upstream.allocate_sync(bytes, alignment);
}

void StreamFencedResource::deallocate_sync(
    void* ptr,
    std::size_t bytes,
    std::size_t alignment) noexcept {
  // Patch 127: a tracked buffer freed synchronously leaves the set; the
  // synchronous free is forwarded unfenced, as before.
  if (auto* scope = currentScope; scope != nullptr && ptr != nullptr) {
    scope->live.erase(ptr);
  }
  state_->upstream.deallocate_sync(ptr, bytes, alignment);
}

void* StreamFencedResource::allocate(
    cuda::stream_ref stream,
    std::size_t bytes,
    std::size_t alignment) {
  void* ptr = nullptr;
  if (!state_->batching()) {
    ptr = state_->upstream.allocate(stream, bytes, alignment);
  } else {
    try {
      ptr = state_->upstream.allocate(stream, bytes, alignment);
    } catch (const rmm::bad_alloc&) {
      // Patch 115: the parked frees hold device memory the upstream may need.
      // With none parked or on its way the refusal stands.
      if (!state_->releaseForRefusedAllocation(stream)) {
        throw;
      }
      ptr = state_->upstream.allocate(stream, bytes, alignment);
    }
  }
  // Patch 127: tracked while a scope on 'stream' is open on this thread.
  state_->noteScopedAllocation(stream, ptr, bytes);
  return ptr;
}

void StreamFencedResource::deallocate(
    cuda::stream_ref stream,
    void* ptr,
    std::size_t bytes,
    std::size_t alignment) noexcept {
  if (ptr != nullptr && bytes > 0) {
    // Patch 127: a same-call same-stream temporary skips the fence.
    if (state_->exemptSameStreamFree(stream, ptr, bytes, alignment)) {
      return;
    }
    state_->release(stream, ptr, bytes, alignment);
    return;
  }
  // A null or zero-byte free: nothing to fence and, as noteScopedAllocation()
  // tracks no zero-byte allocation, nothing to erase.
  state_->upstream.deallocate(stream, ptr, bytes, alignment);
}

std::size_t StreamFencedResource::flush() noexcept {
  return state_->batching() ? state_->flush() : 0;
}

std::size_t StreamFencedResource::numStreams() const {
  return state_->streams.size();
}

int64_t StreamFencedResource::numFences() const {
  return state_->fences.load(std::memory_order_relaxed);
}

int64_t StreamFencedResource::numDeferredFrees() const {
  return state_->deferredFrees.load(std::memory_order_relaxed);
}

int64_t StreamFencedResource::numThreadFences() const {
  return state_->threadFences.load(std::memory_order_relaxed);
}

int64_t StreamFencedResource::numUnparkedFrees() const {
  return state_->unparkedFrees.load(std::memory_order_relaxed);
}

std::size_t StreamFencedResource::numPendingFrees() const {
  std::lock_guard<std::mutex> lock(state_->mutex);
  return state_->pending.frees.size();
}

std::size_t StreamFencedResource::pendingBytes() const {
  std::lock_guard<std::mutex> lock(state_->mutex);
  return state_->pending.bytes;
}

// Patch 127: see GpuResources.h.
StreamFencedResource::SameStreamScope::SameStreamScope(
    cuda::stream_ref stream,
    ScopeOperator op) {
  auto& settings = scopeSettings();
  const bool honoured = settings.enabled.load(std::memory_order_relaxed) &&
      (settings.operators.load(std::memory_order_relaxed) &
       scopeOperatorBit(op)) != 0;
  const bool defaultStream = isDefaultStreamHandle(stream.get());
  auto* current = currentScope;
  if (current != nullptr) {
    // R5, inside an open scope: an honoured scope on the same stream extends
    // it. Everything else (another stream, a default stream, an operator the
    // list leaves out, the switch off, a suspension already open) suspends
    // the tracking and the exemptions of the open scope until this one ends:
    // an inner call the exemption's argument does not cover fences the outer
    // call's buffers while it runs.
    if (honoured && !defaultStream && current->stream == stream.get() &&
        current->suspended == 0) {
      ++current->depth;
      role_ = Role::kNestedSame;
      return;
    }
    if (defaultStream) {
      settings.inertScopes.fetch_add(1, std::memory_order_relaxed); // R7
    }
    ++current->suspended;
    role_ = Role::kNestedOther;
    return;
  }
  if (!honoured) {
    return; // switched off, or the operator is not listed (R8): a no-op.
  }
  if (defaultStream) {
    settings.inertScopes.fetch_add(1, std::memory_order_relaxed);
    return; // R7
  }
  if (spareScopeState != nullptr) {
    state_ = std::move(spareScopeState);
  } else {
    try {
      state_ = std::make_unique<SameStreamScopeState>();
    } catch (const std::exception&) {
      return; // no host memory for the set: the call's frees are fenced.
    }
  }
  state_->stream = stream.get();
  state_->depth = 1;
  state_->suspended = 0;
  currentScope = state_.get();
  role_ = Role::kOutermost;
}

StreamFencedResource::SameStreamScope::~SameStreamScope() {
  switch (role_) {
    case Role::kInert:
      return;
    case Role::kNestedSame:
      --currentScope->depth;
      return;
    case Role::kNestedOther:
      --currentScope->suspended;
      return;
    case Role::kOutermost: {
      auto& settings = scopeSettings();
      // R4: what is still live outlives the call (the output, a vector handed
      // to a queue, reader state) and is fenced when it is freed, by whichever
      // thread frees it. Runs during unwinding too (noexcept, no CUDA call).
      if (settings.escapeRule.load(std::memory_order_relaxed)) {
        settings.escapedAllocations.fetch_add(
            static_cast<int64_t>(state_->live.size()),
            std::memory_order_relaxed);
        state_->live.clear();
      }
      state_->depth = 0;
      currentScope = nullptr;
      spareScopeState = std::move(state_);
      return;
    }
  }
}

void StreamFencedResource::setScopeOptions(
    const ScopeOptions& options) noexcept {
  auto& settings = scopeSettings();
  settings.enabled.store(options.enabled, std::memory_order_relaxed);
  settings.operators.store(options.operators, std::memory_order_relaxed);
  settings.trackOnly.store(options.trackOnly, std::memory_order_relaxed);
  settings.largeFreeAlone.store(
      options.largeFreeAlone, std::memory_order_relaxed);
  settings.ownStreamEvents.store(
      options.ownStreamEvents, std::memory_order_relaxed);
  settings.poisonOnFree.store(options.poisonOnFree, std::memory_order_relaxed);
}

StreamFencedResource::ScopeOptions
StreamFencedResource::scopeOptions() noexcept {
  const auto& settings = scopeSettings();
  ScopeOptions options;
  options.enabled = settings.enabled.load(std::memory_order_relaxed);
  options.operators = settings.operators.load(std::memory_order_relaxed);
  options.trackOnly = settings.trackOnly.load(std::memory_order_relaxed);
  options.largeFreeAlone =
      settings.largeFreeAlone.load(std::memory_order_relaxed);
  options.ownStreamEvents =
      settings.ownStreamEvents.load(std::memory_order_relaxed);
  options.poisonOnFree = settings.poisonOnFree.load(std::memory_order_relaxed);
  return options;
}

StreamFencedResource::ScopeOptions StreamFencedResource::scopeOptionsFromConfig(
    const CudfConfig& config,
    bool fenceInstalled) {
  ScopeOptions options;
  options.enabled = fenceInstalled && config.deferredFreeFenceSameStreamScopes;
  options.operators =
      parseScopeOperators(config.deferredFreeFenceScopeOperators);
  options.trackOnly = config.deferredFreeFenceScopesTrackOnly;
  options.largeFreeAlone = config.deferredFreeFenceLargeFreeAlone;
  options.ownStreamEvents = config.deferredFreeFenceOwnStreamEvents;
  options.poisonOnFree = config.deferredFreeFencePoisonOnFree;
  return options;
}

namespace {
constexpr std::array<std::string_view, StreamFencedResource::kNumScopeOperators>
    kScopeOperatorNames{
        "filter_project",
        "table_scan",
        "local_partition",
        "partitioned_output"};
} // namespace

uint32_t StreamFencedResource::parseScopeOperators(const std::string& names) {
  uint32_t operators = 0;
  std::size_t start = 0;
  while (start <= names.size()) {
    auto end = names.find(',', start);
    if (end == std::string::npos) {
      end = names.size();
    }
    std::string_view token{names.data() + start, end - start};
    while (!token.empty() &&
           std::isspace(static_cast<unsigned char>(token.front())) != 0) {
      token.remove_prefix(1);
    }
    while (!token.empty() &&
           std::isspace(static_cast<unsigned char>(token.back())) != 0) {
      token.remove_suffix(1);
    }
    if (!token.empty()) {
      const auto it = std::find(
          kScopeOperatorNames.begin(), kScopeOperatorNames.end(), token);
      VELOX_USER_CHECK(
          it != kScopeOperatorNames.end(),
          "{}: unknown operator '{}' (accepted: filter_project, table_scan, "
          "local_partition, partitioned_output)",
          CudfConfig::kCudfDeferredFreeFenceScopeOperators,
          token);
      operators |= 1u
          << static_cast<uint32_t>(
                 std::distance(kScopeOperatorNames.begin(), it));
    }
    start = end + 1;
  }
  return operators;
}

std::string StreamFencedResource::scopeOperatorNames(uint32_t operators) {
  std::string names;
  for (std::size_t i = 0; i < kScopeOperatorNames.size(); ++i) {
    if ((operators & (1u << i)) == 0) {
      continue;
    }
    if (!names.empty()) {
      names += ',';
    }
    names.append(kScopeOperatorNames[i]);
  }
  return names;
}

bool StreamFencedResource::sameStreamScopeOpen() noexcept {
  const auto* scope = currentScope;
  return scope != nullptr && scope->suspended == 0;
}

StreamFencedResource::ScopeCounters
StreamFencedResource::processScopeCounters() noexcept {
  const auto& settings = scopeSettings();
  ScopeCounters counts;
  counts.sameStreamFrees =
      settings.sameStreamFrees.load(std::memory_order_relaxed);
  counts.scopedAllocations =
      settings.scopedAllocations.load(std::memory_order_relaxed);
  counts.escapedAllocations =
      settings.escapedAllocations.load(std::memory_order_relaxed);
  counts.unwindFencedFrees =
      settings.unwindFencedFrees.load(std::memory_order_relaxed);
  counts.scopeStreamMismatch =
      settings.scopeStreamMismatch.load(std::memory_order_relaxed);
  counts.suspendedFencedFrees =
      settings.suspendedFencedFrees.load(std::memory_order_relaxed);
  counts.inertScopes = settings.inertScopes.load(std::memory_order_relaxed);
  counts.largeFreesReleasedAlone =
      settings.largeFreesReleasedAlone.load(std::memory_order_relaxed);
  return counts;
}

StreamFencedResource::FenceCounters
StreamFencedResource::processFenceCounters() {
  std::vector<std::shared_ptr<State>> live;
  {
    auto& registry = fenceStates();
    std::lock_guard<std::mutex> lock(registry.mutex);
    for (const auto& weak : registry.states) {
      if (auto state = weak.lock()) {
        live.push_back(std::move(state));
      }
    }
  }
  FenceCounters counts;
  for (const auto& state : live) {
    counts.fences += state->fences.load(std::memory_order_relaxed);
    counts.deferredFrees +=
        state->deferredFrees.load(std::memory_order_relaxed);
    counts.threadFences +=
        state->threadFences.load(std::memory_order_relaxed);
    counts.unparkedFrees +=
        state->unparkedFrees.load(std::memory_order_relaxed);
    counts.eventlessFrees +=
        state->eventlessFrees.load(std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(state->mutex);
    counts.pendingFrees += static_cast<int64_t>(state->pending.frees.size());
  }
  return counts;
}

std::string StreamFencedResource::processSummary() {
  const auto scope = processScopeCounters();
  const auto fence = processFenceCounters();
  return fmt::format(
      "fences={} deferredFrees={} threadFences={} unparkedFrees={} "
      "pendingFrees={} sameStreamFrees={} scopedAllocations={} "
      "escapedAllocations={} unwindFencedFrees={} scopeStreamMismatch={} "
      "suspendedFencedFrees={} inertScopes={} largeFreesReleasedAlone={} "
      "eventlessFrees={}",
      fence.fences,
      fence.deferredFrees,
      fence.threadFences,
      fence.unparkedFrees,
      fence.pendingFrees,
      scope.sameStreamFrees,
      scope.scopedAllocations,
      scope.escapedAllocations,
      scope.unwindFencedFrees,
      scope.scopeStreamMismatch,
      scope.suspendedFencedFrees,
      scope.inertScopes,
      scope.largeFreesReleasedAlone,
      fence.eventlessFrees);
}

void StreamFencedResource::setScopeEscapeRuleForTesting(bool enabled) noexcept {
  scopeSettings().escapeRule.store(enabled, std::memory_order_relaxed);
}

cudf::detail::cuda_stream_pool& cudfGlobalStreamPool() {
  return cudf::detail::current_cuda_stream_pool();
};

namespace {

// Device owning the registration-time primary context
int cudfContextDevice = -1;

} // namespace

void setCudfContextDevice(int device) {
  cudfContextDevice = device;
}

// Patch 105: see GpuResources.h.
namespace {

struct StreamPoolState {
  std::atomic<int64_t> threads{0};
  std::atomic<int64_t> attempts{0};
  std::atomic<int64_t> failures{0};
  std::atomic<int64_t> waitedMs{0};
  std::atomic<int64_t> gaveUp{0};
  std::atomic<int> injectedFailures{0};
  std::atomic<int64_t> lastLogNs{0};
};

StreamPoolState& streamPoolState() {
  static auto* const state = new StreamPoolState();
  return *state;
}

// The size cuDF caps a thread's pool at (stream_pool.cpp reads the same
// variable once; 32 when unset or unparsable).
std::size_t configuredStreamPoolSize() {
  static const std::size_t size = [] {
    constexpr std::size_t kDefault = 32;
    const char* value = std::getenv("LIBCUDF_STREAM_POOL_SIZE");
    if (value == nullptr || *value == '\0') {
      return kDefault;
    }
    char* end = nullptr;
    const auto parsed = std::strtoll(value, &end, 10);
    if (end == value || parsed <= 0) {
      return kDefault;
    }
    return static_cast<std::size_t>(parsed);
  }();
  return size;
}

// One growth attempt: the pool grows to min(2 * count, maximum), so asking for
// the maximum fills it; fork_streams also creates the thread's cuDF event.
void growThreadStreamPool(std::size_t size) {
  auto& state = streamPoolState();
  auto injected = state.injectedFailures.load(std::memory_order_relaxed);
  while (injected > 0) {
    if (state.injectedFailures.compare_exchange_weak(injected, injected - 1)) {
      throw std::runtime_error(
          "injected stream pool growth failure (testing)");
    }
  }
  const auto streams = cudf::detail::fork_streams(
      cudf::get_default_stream(cudf::allow_default_stream), size);
  VELOX_CHECK_EQ(streams.size(), size);
}

} // namespace

bool ensureThreadStreamPool() {
  static thread_local bool grown = false;
  if (grown) {
    // Patch 115: a registration of the thread's pool streams that failed (no
    // memory for an event at the time) is tried again on the next call; the
    // driver threads live as long as the process.
    if (currentThreadStreams == nullptr) {
      registerThreadStreams(configuredStreamPoolSize());
    }
    return true;
  }
  const auto& config = CudfConfig::getInstance();
  if (!config.streamPoolPregrowEnabled) {
    return false;
  }
  auto& state = streamPoolState();
  const auto size = configuredStreamPoolSize();
  constexpr int64_t kStepMs = 50;
  int64_t waitedMs = 0;
  std::string lastError;
  while (true) {
    state.attempts.fetch_add(1, std::memory_order_relaxed);
    try {
      growThreadStreamPool(size);
      grown = true;
      registerThreadStreams(size);
      state.threads.fetch_add(1, std::memory_order_relaxed);
      if (waitedMs > 0) {
        LOG(INFO) << "stream pool: the thread's " << size
                  << " streams were created after waiting " << waitedMs
                  << " ms for device memory";
      }
      return true;
    } catch (const std::exception& e) {
      state.failures.fetch_add(1, std::memory_order_relaxed);
      lastError = e.what();
      (void)cudaGetLastError();
    }
    if (waitedMs == 0) {
      // The first refusal: give back what the device can release now (the
      // pool's reserve above its threshold, the idle pools' slack).
      releaseIdleDeviceMemoryNow();
      const auto now = nowNs();
      auto last = state.lastLogNs.load(std::memory_order_relaxed);
      if (now - last > 5'000'000'000 &&
          state.lastLogNs.compare_exchange_strong(last, now)) {
        size_t freeMem = 0;
        size_t totalMem = 0;
        if (cudaMemGetInfo(&freeMem, &totalMem) != cudaSuccess) {
          (void)cudaGetLastError();
          freeMem = 0;
        }
        LOG(WARNING) << "stream pool: creating the thread's " << size
                     << " CUDA streams failed (" << lastError
                     << "); device free " << (freeMem >> 20)
                     << " MiB after a synchronisation and trim; waiting up to "
                     << config.streamPoolWaitMaxMs << " ms";
      }
    }
    if (currentTaskCancelled()) {
      // Patch 106: a dying query's thread does not wait for streams.
      noteCancelledTaskWaitSkipped();
      state.gaveUp.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    if (waitedMs >= config.streamPoolWaitMaxMs) {
      state.gaveUp.fetch_add(1, std::memory_order_relaxed);
      LOG(WARNING) << "stream pool: gave up creating the thread's streams "
                   << "after " << waitedMs << " ms (" << lastError
                   << "); the thread keeps the streams it has";
      return false;
    }
    const auto step =
        std::min<int64_t>(kStepMs, config.streamPoolWaitMaxMs - waitedMs);
    std::this_thread::sleep_for(std::chrono::milliseconds(step));
    waitedMs += step;
    state.waitedMs.fetch_add(step, std::memory_order_relaxed);
  }
}

StreamPoolCounters streamPoolCounters() {
  const auto& state = streamPoolState();
  StreamPoolCounters counts;
  counts.threads = state.threads.load(std::memory_order_relaxed);
  counts.attempts = state.attempts.load(std::memory_order_relaxed);
  counts.failures = state.failures.load(std::memory_order_relaxed);
  counts.waitedMs = state.waitedMs.load(std::memory_order_relaxed);
  counts.gaveUp = state.gaveUp.load(std::memory_order_relaxed);
  return counts;
}

void setStreamPoolGrowthFailuresForTesting(int count) {
  streamPoolState().injectedFailures.store(count, std::memory_order_relaxed);
}

void ensureCudaContextForThread() {
  // Device is recorded by setCudfContextDevice() from registerCudf().
  VELOX_CHECK_GE(
      cudfContextDevice,
      0,
      "cuDF is not yet registered. Please call registerCudf() first.");
  static thread_local int threadDevice = -1;
  if (threadDevice == cudfContextDevice) {
    // Patch 105: the pool growth may have given up on an earlier call.
    ensureThreadStreamPool();
    return;
  }

  VELOX_CHECK_EQ(
      static_cast<int>(cudaSuccess),
      static_cast<int>(cudaSetDevice(cudfContextDevice)),
      "Failed to set CUDA device for cuDF worker thread",
      cudfContextDevice);
  VELOX_CHECK_EQ(
      static_cast<int>(cudaSuccess),
      static_cast<int>(cudaFree(nullptr)),
      "Failed to initialize CUDA context on cuDF worker thread");
  int boundDevice = -1;
  VELOX_CHECK_EQ(
      static_cast<int>(cudaSuccess),
      static_cast<int>(cudaGetDevice(&boundDevice)),
      "Failed to get current CUDA device ordinal");
  VELOX_CHECK_EQ(boundDevice, cudfContextDevice);

  threadDevice = boundDevice;
  // Patch 105: create the thread's cuDF streams now, while the context is
  // fresh, rather than inside an operator when the device may be full.
  ensureThreadStreamPool();
}

cuda::stream_ref getDefaultStreamForCurrentThread() {
  ensureCudaContextForThread();
  return cudf::get_default_stream(cudf::allow_default_stream);
}

std::optional<cuda::mr::any_resource<cuda::mr::device_accessible>> mr_;
std::optional<cuda::mr::any_resource<cuda::mr::device_accessible>> output_mr_;
std::optional<rmm::mr::statistics_resource_adaptor> statsMr_;
std::optional<rmm::mr::statistics_resource_adaptor> outputStatsMr_;

rmm::device_async_resource_ref get_output_mr() {
  return output_mr_.value();
}

int64_t cudfAllocatedBytes() {
  // Not registered, or registered with cudf.memory_statistics_enabled=false:
  // no adaptor counts the allocations, so the statistics are unavailable.
  if (!statsMr_.has_value()) {
    return -1;
  }
  int64_t bytes = statsMr_->get_bytes_counter().value;
  if (outputStatsMr_.has_value()) {
    bytes += outputStatsMr_->get_bytes_counter().value;
  }
  return bytes;
}

namespace {
std::atomic<bool> peakMeasurementActive_{false};
} // namespace

bool beginDeviceBytesPeakMeasurement() {
  if (!statsMr_.has_value()) {
    return false;
  }
  if (peakMeasurementActive_.exchange(true)) {
    return false;
  }
  statsMr_->push_counters();
  if (outputStatsMr_.has_value()) {
    outputStatsMr_->push_counters();
  }
  return true;
}

int64_t endDeviceBytesPeakMeasurement() {
  // The two adaptors' peaks need not coincide: their sum is an upper bound.
  int64_t peak = 0;
  if (outputStatsMr_.has_value()) {
    peak += outputStatsMr_->pop_counters().first.peak;
  }
  peak += statsMr_->pop_counters().first.peak;
  peakMeasurementActive_.store(false);
  return peak;
}

// Patch 99-failover: see ManagedFailoverResource in GpuResources.h.
namespace {

// The error of the last cudaMallocManaged that failed on this thread, for the
// failover (which clears it before it asks its pool). rmm's pool catches what
// its base throws and reports every growth that failed as rmm::out_of_memory,
// the same as its own maximum, and it calls the base on the asking thread, so
// this tells a growth the driver refused from the cap without a race.
thread_local cudaError_t lastManagedGrowthError = cudaSuccess;

// Managed memory with placement advice, the base of the failover pool. Not
// stream-ordered, which the pool above tolerates: cudaMallocManaged hands out
// memory every stream may use at once (its pages appear on first touch), and
// the pool frees a block only when it is destroyed, with nothing in flight.
class AdvisedManagedMemoryResource {
 public:
  AdvisedManagedMemoryResource(
      int device,
      bool preferDevice,
      bool accessedByDevice)
      : device_(device),
        preferDevice_(preferDevice),
        accessedByDevice_(accessedByDevice) {}

  [[nodiscard]] void* allocate_sync(
      std::size_t bytes,
      std::size_t /*alignment*/) {
    void* ptr = nullptr;
    const auto status = cudaMallocManaged(
        &ptr, std::max<std::size_t>(bytes, 1), cudaMemAttachGlobal);
    if (status != cudaSuccess) {
      (void)cudaGetLastError();
      // The pool above swallows this exception and raises an out-of-memory
      // of its own; the error reaches the failover through the thread_local.
      lastManagedGrowthError = status;
      throw rmm::bad_alloc(fmt::format(
          "cudaMallocManaged of {} bytes failed: {}",
          bytes,
          cudaGetErrorString(status)));
    }
    advise(ptr, bytes);
    return ptr;
  }

  void deallocate_sync(
      void* ptr,
      std::size_t /*bytes*/,
      std::size_t /*alignment*/) noexcept {
    if (ptr != nullptr) {
      (void)cudaFree(ptr);
    }
  }

  [[nodiscard]] void* allocate(
      cuda::stream_ref /*stream*/,
      std::size_t bytes,
      std::size_t alignment) {
    return allocate_sync(bytes, alignment);
  }

  void deallocate(
      cuda::stream_ref /*stream*/,
      void* ptr,
      std::size_t bytes,
      std::size_t alignment) noexcept {
    deallocate_sync(ptr, bytes, alignment);
  }

  [[nodiscard]] bool operator==(
      const AdvisedManagedMemoryResource& other) const noexcept {
    return device_ == other.device_ && preferDevice_ == other.preferDevice_ &&
        accessedByDevice_ == other.accessedByDevice_;
  }
  [[nodiscard]] bool operator!=(
      const AdvisedManagedMemoryResource& other) const noexcept {
    return !(*this == other);
  }
  friend void get_property(
      const AdvisedManagedMemoryResource&,
      cuda::mr::device_accessible) noexcept {}

 private:
  // Where the pages should live, and that the device may map them there
  // (SetAccessedBy needs concurrentManagedAccess). A hint: when the driver
  // declines it the block is used wherever the driver places it.
  void advise(void* ptr, std::size_t bytes) const noexcept {
#if CUDART_VERSION >= 13000
    cudaMemLocation preferred{};
    preferred.type =
        preferDevice_ ? cudaMemLocationTypeDevice : cudaMemLocationTypeHost;
    preferred.id = preferDevice_ ? device_ : 0;
    auto status = cudaMemAdvise(
        ptr, bytes, cudaMemAdviseSetPreferredLocation, preferred);
    if (status == cudaSuccess && accessedByDevice_) {
      cudaMemLocation device{};
      device.type = cudaMemLocationTypeDevice;
      device.id = device_;
      status = cudaMemAdvise(ptr, bytes, cudaMemAdviseSetAccessedBy, device);
    }
#else
    auto status = cudaMemAdvise(
        ptr,
        bytes,
        cudaMemAdviseSetPreferredLocation,
        preferDevice_ ? device_ : cudaCpuDeviceId);
    if (status == cudaSuccess && accessedByDevice_) {
      status = cudaMemAdvise(ptr, bytes, cudaMemAdviseSetAccessedBy, device_);
    }
#endif
    if (status != cudaSuccess) {
      (void)cudaGetLastError();
      LOG_FIRST_N(WARNING, 1)
          << "managed failover: cudaMemAdvise failed: "
          << cudaGetErrorString(status)
          << "; the pages stay where the driver places them";
    }
  }

  int device_;
  bool preferDevice_;
  bool accessedByDevice_;
};

// The refusals of the calling thread: the first one starts the clock the
// wait is measured on, and a second without one forgets them (as
// RetryEpisode does), so a thread that fell over keeps falling over while its
// refusals go on and starts afresh later.
struct FailoverRefusals {
  std::chrono::steady_clock::time_point first{};
  std::chrono::steady_clock::time_point last{};
  bool active{false};
};
thread_local FailoverRefusals failoverRefusals;

// What a refusal becomes: rethrown for the retry adaptor (no reason), or
// served by the fallback for the reason.
struct FailoverVerdict {
  const char* reason{nullptr};
  int64_t refusedForMs{0};
};

std::atomic<bool> forceNextManagedFailover{false};

constexpr int64_t kFailoverEpisodeGapNs = 1'000'000'000; // 1 s
constexpr int64_t kOverCapLogIntervalNs = 5'000'000'000; // 5 s

} // namespace

// The pool, the cap and the counters; shared by every copy of a resource and
// by the instances made with the sharing constructor.
struct ManagedFailoverResource::Fallback {
  const Options options;
  cuda::mr::any_resource<cuda::mr::device_accessible> pool;
  // Patch 99e: the driver itself for the large requests (see Options).
  AdvisedManagedMemoryResource direct;
  std::mutex mutex;
  std::unordered_set<void*> pointers; // guarded by 'mutex'
  std::unordered_set<void*> directPointers; // guarded by 'mutex'
  std::atomic<int64_t> directAllocations{0};
  std::atomic<int64_t> livePointers{0};
  std::atomic<int64_t> episodes{0};
  std::atomic<int64_t> allocations{0};
  std::atomic<int64_t> bytesTotal{0};
  std::atomic<int64_t> liveBytes{0};
  std::atomic<int64_t> peakLiveBytes{0};
  std::atomic<int64_t> rethrownForRetry{0};
  std::atomic<int64_t> immediateLarge{0};
  std::atomic<int64_t> noRetryThread{0};
  std::atomic<int64_t> cancelledTask{0}; // Patch 106
  std::atomic<int64_t> overCap{0};
  std::atomic<int64_t> fallbackFailures{0};
  std::atomic<int64_t> lastFailoverNs{0};
  std::atomic<int64_t> lastOverCapLogNs{0};

  explicit Fallback(Options chosen)
      : options(chosen), pool(makePool(options)), direct(makeDirect(options)) {}

  // The device as registerCudf() published it, else read now (a resource
  // made outside the registration, as the tests do), and whether its managed
  // pages may be mapped for it.
  static std::pair<int, bool> deviceAndAccess() {
    int device = cudfContextDevice;
    if (device < 0 && cudaGetDevice(&device) != cudaSuccess) {
      device = 0;
    }
    const auto& published = gpuCapabilities();
    const bool accessedByDevice = published.totalMemoryBytes > 0
        ? published.concurrentManagedAccess
        : readGpuCapabilities(device).concurrentManagedAccess;
    return {device, accessedByDevice};
  }

  // Patch 99e: the driver for the large requests.
  static AdvisedManagedMemoryResource makeDirect(const Options& chosen) {
    const auto [device, accessedByDevice] = deviceAndAccess();
    return AdvisedManagedMemoryResource(
        device, chosen.preferDevice, accessedByDevice);
  }

  static cuda::mr::any_resource<cuda::mr::device_accessible> makePool(
      const Options& chosen) {
    const auto [device, accessedByDevice] = deviceAndAccess();
    // The pool wants its maximum in whole allocation units.
    const auto maxBytes = rmm::align_up(
        static_cast<std::size_t>(std::max<int64_t>(chosen.maxBytes, 1)),
        rmm::CUDA_ALLOCATION_ALIGNMENT);
    LOG(INFO) << "managed failover: pool over managed memory preferred on the "
              << (chosen.preferDevice ? "device" : "host")
              << (accessedByDevice ? ", mapped for the device" : "")
              << "; cap " << (maxBytes >> 20) << " MiB, wait "
              << chosen.waitMs << " ms, at once from "
              << (chosen.immediateBytes >> 20) << " MiB"
              << (chosen.directBytes > 0
                      ? fmt::format(
                            ", straight from the driver from {} MiB",
                            chosen.directBytes >> 20)
                      : std::string(", all through the pool"));
    return rmm::mr::pool_memory_resource(
        AdvisedManagedMemoryResource(
            device, chosen.preferDevice, accessedByDevice),
        /*initial_pool_size=*/std::size_t{0},
        maxBytes);
  }

  // Serves 'bytes' from the base, or from the pool once a refusal of the
  // base is to fall over. 'stream' empty is the synchronous path.
  void* serve(
      cuda::mr::any_resource<cuda::mr::device_accessible>& upstream,
      std::optional<cuda::stream_ref> stream,
      std::size_t bytes,
      std::size_t alignment) {
    // One relaxed load on the common path; the exchange, which bounces the
    // flag's cache line between the cores, only when a test set the flag.
    if (bytes > 0 &&
        forceNextManagedFailover.load(std::memory_order_relaxed) &&
        forceNextManagedFailover.exchange(false)) {
      return allocate(
          stream,
          bytes,
          alignment,
          FailoverVerdict{"forced for a test", 0},
          nullptr);
    }
    try {
      return stream.has_value()
          ? upstream.allocate(*stream, bytes, alignment)
          : upstream.allocate_sync(bytes, alignment);
    } catch (const rmm::out_of_memory&) {
      if (bytes == 0) {
        throw;
      }
      const auto verdict = judge(bytes);
      if (verdict.reason == nullptr) {
        throw;
      }
      return allocate(
          stream, bytes, alignment, verdict, std::current_exception());
    }
  }

  // Routes a free: a pointer of the pool goes back to it, every other one,
  // and nullptr or zero bytes, to the base.
  void give(
      cuda::mr::any_resource<cuda::mr::device_accessible>& upstream,
      std::optional<cuda::stream_ref> stream,
      void* ptr,
      std::size_t bytes,
      std::size_t alignment) noexcept {
    const auto origin =
        (ptr != nullptr && bytes > 0) ? release(ptr) : Origin::kBase;
    if (origin != Origin::kBase) {
      if (origin == Origin::kDirect) {
        // Patch 99e: cudaFree, which waits for the whole device, so no
        // stream ordering is needed.
        direct.deallocate_sync(ptr, bytes, alignment);
      } else if (stream.has_value()) {
        pool.deallocate(*stream, ptr, bytes, alignment);
      } else {
        pool.deallocate_sync(ptr, bytes, alignment);
      }
      liveBytes.fetch_sub(
          static_cast<int64_t>(bytes), std::memory_order_relaxed);
      livePointers.fetch_sub(1, std::memory_order_release);
      return;
    }
    if (stream.has_value()) {
      upstream.deallocate(*stream, ptr, bytes, alignment);
    } else {
      upstream.deallocate_sync(ptr, bytes, alignment);
    }
  }

  // Decides what a refusal of 'bytes' on the calling thread becomes.
  FailoverVerdict judge(std::size_t bytes) {
    const auto now = std::chrono::steady_clock::now();
    auto& refusals = failoverRefusals;
    if (refusals.active && now - refusals.last > std::chrono::seconds(1)) {
      refusals.active = false;
    }
    if (!refusals.active) {
      refusals.active = true;
      refusals.first = now;
    }
    refusals.last = now;
    FailoverVerdict verdict;
    verdict.refusedForMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            now - refusals.first)
            .count();
    // Nothing re-enters after a rethrow without the retry adaptor, and a
    // wait longer than its budget would end in the retries' out-of-memory
    // instead of here, so the wait never exceeds the budget.
    const auto retryBudgetMs = CudfConfig::getInstance().deviceAllocRetryMaxMs;
    if (currentTaskCancelled()) {
      // Patch 106: no managed memory for a query that is dying; the refusal
      // is rethrown and the retry adaptor raises it at once (same check).
      cancelledTask.fetch_add(1, std::memory_order_relaxed);
      noteCancelledTaskWaitSkipped();
    } else if (!deviceAllocationRetryEnabledForThread() || retryBudgetMs <= 0) {
      noRetryThread.fetch_add(1, std::memory_order_relaxed);
      verdict.reason = "no retries on this thread";
    } else if (static_cast<int64_t>(bytes) >= options.immediateBytes) {
      immediateLarge.fetch_add(1, std::memory_order_relaxed);
      verdict.reason = "large request";
    } else if (
        verdict.refusedForMs < std::min(options.waitMs, retryBudgetMs)) {
      rethrownForRetry.fetch_add(1, std::memory_order_relaxed);
    } else {
      verdict.reason = "wait elapsed";
    }
    return verdict;
  }

  // Serves 'bytes' from the pool or raises: past the cap, the base's refusal
  // ('refusal', the exception in flight), so the retry adaptor keeps waiting
  // for device memory; for a growth the driver refused, rmm::bad_alloc naming
  // the key, which the retry adaptor does not retry. The pool reports both as
  // rmm::out_of_memory (it catches what its base throws); the error the base
  // recorded on this thread tells them apart.
  void* allocate(
      std::optional<cuda::stream_ref> stream,
      std::size_t bytes,
      std::size_t alignment,
      const FailoverVerdict& verdict,
      const std::exception_ptr& refusal) {
    const auto live = liveBytes.load(std::memory_order_relaxed);
    if (live + static_cast<int64_t>(bytes) > options.maxBytes) {
      refuseOverCap(bytes, live, refusal);
    }
    void* ptr = nullptr;
    lastManagedGrowthError = cudaSuccess;
    // Patch 99e: a large request goes straight to the driver, so the pool's
    // reserved size cannot refuse it; cudaMallocManaged needs no stream and
    // cudaFree synchronises the device, so the free needs no ordering.
    const bool viaDriver = options.directBytes > 0 &&
        bytes >= static_cast<std::size_t>(options.directBytes);
    if (viaDriver) {
      try {
        ptr = direct.allocate_sync(bytes, alignment);
      } catch (const rmm::bad_alloc&) {
        const auto driverError = lastManagedGrowthError;
        lastManagedGrowthError = cudaSuccess;
        fallbackFailures.fetch_add(1, std::memory_order_relaxed);
        LOG(WARNING) << "managed failover: the driver refused managed memory "
                     << "for " << bytes << " B (" << (live >> 20)
                     << " MiB live): " << cudaGetErrorString(driverError);
        throw rmm::bad_alloc(fmt::format(
            "managed failover: cannot allocate {} bytes of managed memory, "
            "{} bytes live under {}={}: {}",
            bytes,
            live,
            CudfConfig::kCudfManagedFailoverMaxBytes,
            options.maxBytes,
            cudaGetErrorString(driverError)));
      }
      {
        std::lock_guard<std::mutex> lock(mutex);
        directPointers.insert(ptr);
      }
      livePointers.fetch_add(1, std::memory_order_release);
      directAllocations.fetch_add(1, std::memory_order_relaxed);
      record(bytes, verdict);
      return ptr;
    }
    try {
      ptr = stream.has_value() ? pool.allocate(*stream, bytes, alignment)
                               : pool.allocate_sync(bytes, alignment);
    } catch (const rmm::out_of_memory&) {
      const auto driverError = lastManagedGrowthError;
      lastManagedGrowthError = cudaSuccess;
      if (driverError == cudaSuccess) {
        // The pool's own maximum: the cap as the pool rounds it.
        refuseOverCap(bytes, live, refusal);
      }
      fallbackFailures.fetch_add(1, std::memory_order_relaxed);
      LOG(WARNING) << "managed failover: the driver refused managed memory "
                   << "for " << bytes << " B (" << (live >> 20)
                   << " MiB live): " << cudaGetErrorString(driverError);
      throw rmm::bad_alloc(fmt::format(
          "managed failover: cannot allocate {} bytes of managed memory, "
          "{} bytes live under {}={}: {}",
          bytes,
          live,
          CudfConfig::kCudfManagedFailoverMaxBytes,
          options.maxBytes,
          cudaGetErrorString(driverError)));
    }
    {
      std::lock_guard<std::mutex> lock(mutex);
      pointers.insert(ptr);
    }
    // After the insert: a free that reads a zero count never looks for a
    // pointer that is in the set.
    livePointers.fetch_add(1, std::memory_order_release);
    record(bytes, verdict);
    return ptr;
  }

  [[noreturn]] void refuseOverCap(
      std::size_t bytes,
      int64_t live,
      const std::exception_ptr& refusal) {
    overCap.fetch_add(1, std::memory_order_relaxed);
    const auto now = nowNs();
    auto last = lastOverCapLogNs.load(std::memory_order_relaxed);
    if (now - last > kOverCapLogIntervalNs &&
        lastOverCapLogNs.compare_exchange_strong(last, now)) {
      LOG(WARNING) << "managed failover: the cap of "
                   << (options.maxBytes >> 20) << " MiB refuses " << bytes
                   << " B (" << (live >> 20)
                   << " MiB live); raising the device out-of-memory";
    }
    if (refusal) {
      std::rethrow_exception(refusal);
    }
    throw rmm::out_of_memory(fmt::format(
        "managed failover: {} bytes past the cap of {} bytes ({})",
        bytes,
        options.maxBytes,
        CudfConfig::kCudfManagedFailoverMaxBytes));
  }

  // Counts a served allocation; the first of an episode (a second or more
  // after the last one) is a WARNING with the device figures, the rest VLOG.
  void record(std::size_t bytes, const FailoverVerdict& verdict) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    bytesTotal.fetch_add(
        static_cast<int64_t>(bytes), std::memory_order_relaxed);
    const auto live =
        liveBytes.fetch_add(
            static_cast<int64_t>(bytes), std::memory_order_relaxed) +
        static_cast<int64_t>(bytes);
    auto peak = peakLiveBytes.load(std::memory_order_relaxed);
    while (live > peak && !peakLiveBytes.compare_exchange_weak(peak, live)) {
    }
    const auto now = nowNs();
    const auto last = lastFailoverNs.exchange(now, std::memory_order_relaxed);
    if (now - last > kFailoverEpisodeGapNs) {
      const auto episode = episodes.fetch_add(1, std::memory_order_relaxed) + 1;
      const auto figures = currentSnapshot();
      LOG(WARNING) << "managed failover: episode " << episode << ", " << bytes
                   << " B after " << verdict.refusedForMs
                   << " ms of refusals (" << verdict.reason
                   << "); device free " << (figures.freeBytes >> 20)
                   << " MiB + pool slack " << (figures.slackBytes >> 20)
                   << " MiB; managed live " << (live >> 20) << " MiB (peak "
                   << (std::max(peak, live) >> 20) << " MiB), "
                   << allocations.load(std::memory_order_relaxed)
                   << " allocations; cap " << (options.maxBytes >> 20)
                   << " MiB";
    } else {
      VLOG(1) << "managed failover: " << bytes << " B (" << verdict.reason
              << "), managed live " << (live >> 20) << " MiB";
    }
  }

  // Where 'ptr' came from: the pool or (Patch 99e) the driver, which then
  // forget it, or the base. One atomic load while nothing managed is live,
  // the common case.
  enum class Origin { kBase, kPool, kDirect };
  Origin release(void* ptr) {
    if (livePointers.load(std::memory_order_acquire) == 0) {
      return Origin::kBase;
    }
    std::lock_guard<std::mutex> lock(mutex);
    if (pointers.erase(ptr) > 0) {
      return Origin::kPool;
    }
    return directPointers.erase(ptr) > 0 ? Origin::kDirect : Origin::kBase;
  }

  Counters counters() const {
    Counters counts;
    counts.episodes = episodes.load(std::memory_order_relaxed);
    counts.allocations = allocations.load(std::memory_order_relaxed);
    counts.bytesTotal = bytesTotal.load(std::memory_order_relaxed);
    counts.liveBytes = liveBytes.load(std::memory_order_relaxed);
    counts.peakLiveBytes = peakLiveBytes.load(std::memory_order_relaxed);
    counts.rethrownForRetry = rethrownForRetry.load(std::memory_order_relaxed);
    counts.immediateLarge = immediateLarge.load(std::memory_order_relaxed);
    counts.noRetryThread = noRetryThread.load(std::memory_order_relaxed);
    counts.cancelledTask = cancelledTask.load(std::memory_order_relaxed);
    counts.overCap = overCap.load(std::memory_order_relaxed);
    counts.fallbackFailures = fallbackFailures.load(std::memory_order_relaxed);
    counts.directAllocations =
        directAllocations.load(std::memory_order_relaxed);
    return counts;
  }
};

// The base this instance wraps, and the fallback it shares.
struct ManagedFailoverResource::State {
  cuda::mr::any_resource<cuda::mr::device_accessible> upstream;
  std::shared_ptr<Fallback> fallback;

  State(
      cuda::mr::any_resource<cuda::mr::device_accessible> base,
      std::shared_ptr<Fallback> shared)
      : upstream(std::move(base)), fallback(std::move(shared)) {}
};

ManagedFailoverResource::ManagedFailoverResource(
    cuda::mr::any_resource<cuda::mr::device_accessible> upstream,
    Options options)
    : state_(std::make_shared<State>(
          std::move(upstream),
          std::make_shared<Fallback>(options))) {}

ManagedFailoverResource::ManagedFailoverResource(
    cuda::mr::any_resource<cuda::mr::device_accessible> upstream,
    const ManagedFailoverResource& sharedWith)
    : state_(std::make_shared<State>(
          std::move(upstream),
          sharedWith.state_->fallback)) {}

void* ManagedFailoverResource::allocate_sync(
    std::size_t bytes,
    std::size_t alignment) {
  return state_->fallback->serve(
      state_->upstream, std::nullopt, bytes, alignment);
}

void ManagedFailoverResource::deallocate_sync(
    void* ptr,
    std::size_t bytes,
    std::size_t alignment) noexcept {
  state_->fallback->give(
      state_->upstream, std::nullopt, ptr, bytes, alignment);
}

void* ManagedFailoverResource::allocate(
    cuda::stream_ref stream,
    std::size_t bytes,
    std::size_t alignment) {
  return state_->fallback->serve(state_->upstream, stream, bytes, alignment);
}

void ManagedFailoverResource::deallocate(
    cuda::stream_ref stream,
    void* ptr,
    std::size_t bytes,
    std::size_t alignment) noexcept {
  state_->fallback->give(state_->upstream, stream, ptr, bytes, alignment);
}

const ManagedFailoverResource::Options& ManagedFailoverResource::options()
    const {
  return state_->fallback->options;
}

ManagedFailoverResource::Counters ManagedFailoverResource::counters() const {
  return state_->fallback->counters();
}

int64_t ManagedFailoverResource::liveBytes() const {
  return state_->fallback->liveBytes.load(std::memory_order_relaxed);
}

std::string ManagedFailoverResource::summary() const {
  const auto counts = counters();
  return fmt::format(
      "{} episodes, {} allocations, {} MiB in all, live {} MiB, peak {} MiB; "
      "rethrown for retry {}, at once for a large request {}, for a no-retry "
      "thread {}; over the cap {}, fallback failures {}; straight from the "
      "driver {}",
      counts.episodes,
      counts.allocations,
      counts.bytesTotal >> 20,
      counts.liveBytes >> 20,
      counts.peakLiveBytes >> 20,
      counts.rethrownForRetry,
      counts.immediateLarge,
      counts.noRetryThread,
      counts.overCap,
      counts.fallbackFailures,
      counts.directAllocations);
}

std::optional<ManagedFailoverResource> managedFailoverMr_;

bool managedFailoverInstalled() {
  return managedFailoverMr_.has_value();
}

int64_t managedFailoverLiveBytes() {
  return managedFailoverMr_.has_value() ? managedFailoverMr_->liveBytes() : 0;
}

ManagedFailoverResource::Counters managedFailoverCounters() {
  return managedFailoverMr_.has_value()
      ? managedFailoverMr_->counters()
      : ManagedFailoverResource::Counters{};
}

void forceNextManagedFailoverForTesting() {
  forceNextManagedFailover.store(true);
}

// Patch 147: see CachingDeviceResource in GpuResources.h. The cache's
// upstream is the wrapped resource: a stream handle becomes a stream again on
// the way up.
struct CachingDeviceResource::State final
    : public DeviceAllocationCache::Upstream {
  State(
      cuda::mr::any_resource<cuda::mr::device_accessible> base,
      const DeviceAllocationCache::Options& options)
      : upstream(std::move(base)), cache(this, options) {}

  void* allocate(
      DeviceAllocationCache::StreamHandle stream,
      std::size_t bytes,
      std::size_t alignment) override {
    return upstream.allocate(streamOf(stream), bytes, alignment);
  }

  void deallocate(
      DeviceAllocationCache::StreamHandle stream,
      void* ptr,
      std::size_t bytes,
      std::size_t alignment) noexcept override {
    upstream.deallocate(streamOf(stream), ptr, bytes, alignment);
  }

  void* allocateSync(std::size_t bytes, std::size_t alignment) override {
    return upstream.allocate_sync(bytes, alignment);
  }

  void deallocateSync(
      void* ptr,
      std::size_t bytes,
      std::size_t alignment) noexcept override {
    upstream.deallocate_sync(ptr, bytes, alignment);
  }

  static cuda::stream_ref streamOf(
      DeviceAllocationCache::StreamHandle stream) noexcept {
    return cuda::stream_ref{static_cast<cudaStream_t>(stream)};
  }

  cuda::mr::any_resource<cuda::mr::device_accessible> upstream;
  // Declared after 'upstream' so that it is destroyed first: its destructor
  // returns the cached blocks while the upstream is still there.
  DeviceAllocationCache cache;
};

CachingDeviceResource::CachingDeviceResource(
    cuda::mr::any_resource<cuda::mr::device_accessible> upstream,
    const DeviceAllocationCache::Options& options)
    : state_(std::make_shared<State>(std::move(upstream), options)) {}

void* CachingDeviceResource::allocate_sync(
    std::size_t bytes,
    std::size_t alignment) {
  return state_->cache.allocateSync(bytes, alignment);
}

void CachingDeviceResource::deallocate_sync(
    void* ptr,
    std::size_t bytes,
    std::size_t alignment) noexcept {
  state_->cache.deallocateSync(ptr, bytes, alignment);
}

void* CachingDeviceResource::allocate(
    cuda::stream_ref stream,
    std::size_t bytes,
    std::size_t alignment) {
  return state_->cache.allocate(stream.get(), bytes, alignment);
}

void CachingDeviceResource::deallocate(
    cuda::stream_ref stream,
    void* ptr,
    std::size_t bytes,
    std::size_t alignment) noexcept {
  state_->cache.deallocate(stream.get(), ptr, bytes, alignment);
}

DeviceAllocationCache& CachingDeviceResource::cache() const {
  return state_->cache;
}

namespace {

// Patch 147: the thread behind the device allocation caches. On every tick
// it gives the caches the time (their coarse clock, which also ends the
// back-off after a refusal), returns the blocks of the streams that were
// idle for cudf.device_alloc_cache_idle_ms and flushes the caches for a
// refusal on a thread that must not do it itself (the UCX communicator
// thread, setDeviceAllocationRetryEnabledForThread(false)); once a minute it
// logs the counts when they moved. Detached and started once per process, as
// the async pool's idle trimmer is; it finds the caches in their own
// never-destroyed list, so it may outlive the static destructors.
void startDeviceAllocationCacheTrimmer(int64_t idleMs) {
  static std::once_flag once;
  std::call_once(once, [idleMs] {
    int device = 0;
    cudaGetDevice(&device);
    // A quarter of the idle time: a stream is trimmed within two ticks of
    // its idle time, half of it at most. A second at most, which bounds the
    // back-off's error and the wait for a flush this thread does for
    // another.
    const auto tickMs =
        idleMs > 0 ? std::clamp<int64_t>(idleMs / 4, 50, 1'000) : 1'000;
    std::thread([device, tickMs] {
      cudaSetDevice(device);
      constexpr int64_t kLogIntervalNs = 60'000'000'000;
      int64_t lastLogNs = DeviceAllocationCache::nowNs();
      int64_t loggedRequests = 0;
      while (true) {
        std::this_thread::sleep_for(std::chrono::milliseconds(tickMs));
        // Without a time: the call may wait for a flush, and trims at the
        // time it gets the caches.
        DeviceAllocationCache::trimIdleAll(std::nullopt);
        const auto now = DeviceAllocationCache::nowNs();
        if (now - lastLogNs < kLogIntervalNs) {
          continue;
        }
        lastLogNs = now;
        const auto counts = DeviceAllocationCache::processCounters();
        const auto requests = counts.hits + counts.misses;
        if (requests != loggedRequests) {
          loggedRequests = requests;
          LOG(INFO) << "device allocation cache: " << counts.toString();
        }
      }
    }).detach();
  });
}

} // namespace

cuda::mr::any_resource<cuda::mr::device_accessible> withDeviceAllocationCache(
    cuda::mr::any_resource<cuda::mr::device_accessible> upstream,
    std::string_view what) {
  const auto& config = CudfConfig::getInstance();
  if (!config.deviceAllocCacheEnabled) {
    return upstream;
  }
  // A cached block is taken upstream with the alignment RMM's own device
  // allocations have, whatever smaller alignment its request names.
  VELOX_CHECK_EQ(
      DeviceAllocationCache::kBlockAlignment,
      static_cast<std::size_t>(rmm::CUDA_ALLOCATION_ALIGNMENT));
  DeviceAllocationCache::Options options;
  options.maxBlockBytes = config.deviceAllocCacheMaxBlockBytes;
  options.streamBytes = config.deviceAllocCacheStreamBytes;
  options.totalBytes = config.deviceAllocCacheTotalBytes;
  options.idleMs = config.deviceAllocCacheIdleMs;
  // The configured total suits a 96 GB device; on a smaller one the caches
  // hold an eighth of it at most.
  size_t freeBytes = 0;
  size_t totalBytes = 0;
  if (cudaMemGetInfo(&freeBytes, &totalBytes) == cudaSuccess &&
      totalBytes > 0) {
    options.totalBytes = std::min<int64_t>(
        options.totalBytes, static_cast<int64_t>(totalBytes / 8));
  } else {
    (void)cudaGetLastError();
  }
  CachingDeviceResource resource(std::move(upstream), options);
  const auto& cache = resource.cache();
  LOG(INFO) << "cudf.device_alloc_cache_enabled=true: the " << what
            << " resource serves device allocations of up to "
            << (cache.maxCachedBlockBytes() >> 10) << " KiB from the blocks "
            << "freed on the same stream (" << cache.numClasses()
            << " size classes), at most " << (options.streamBytes >> 20)
            << " MiB per stream and " << (options.totalBytes >> 20)
            << " MiB in all; a stream idle for " << options.idleMs
            << " ms is trimmed"
            << (options.idleMs > 0 ? "" : " (0: never)");
  if (!config.streamPoolPregrowEnabled) {
    LOG(WARNING) << "cudf.device_alloc_cache_enabled: with "
                 << "cudf.stream_pool_pregrow_enabled=false no thread lists "
                 << "its pool streams, so nothing is cached";
  }
  startDeviceAllocationCacheTrimmer(options.idleMs);
  return cuda::mr::any_resource<cuda::mr::device_accessible>(
      std::move(resource));
}

} // namespace facebook::velox::cudf_velox

// This must NOT be in a file that includes CudfNoDefaults.h, because
// CudfNoDefaults.h redeclares cudf::get_default_stream() with
// __attribute__((error)). The overload below calls the real function.
namespace cudf {

cuda::stream_ref const get_default_stream(allow_default_stream_t) {
  return cudf::get_default_stream();
}

} // namespace cudf
