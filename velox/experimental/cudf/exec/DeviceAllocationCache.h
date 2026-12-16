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

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace facebook::velox::cudf_velox {

/// Reuses small device allocations from host-managed free lists. A hit
/// avoids both a CUDA allocation and a CUDA free.
///
/// The lists are keyed by (stream, size class). A block freed on stream S
/// joins S's list and is handed out again only to an allocation on S, so its
/// next use is queued on S behind everything S had queued when it was freed:
/// the order a stream-ordered free gives. A block never moves between streams
/// inside the cache; it reaches another stream only through the upstream
/// resource, on the stream it was freed on.
///
/// Every request of a cacheable size is served with a block of its class
/// size, whatever its stream and whether or not the stream has lists, and a
/// free finds the class from the bytes its caller names. A block's size is
/// therefore a function of the request alone, which is what lets a free
/// arrive on another stream than the allocation, or through the synchronous
/// path, and still be returned upstream with the size it was taken with.
///
/// Lists exist only for the streams addCacheableStream() named, which must
/// live as long as the process: a list holds blocks until they are trimmed or
/// flushed, and both return them on the list's stream. An allocation or free
/// on any other stream goes upstream, with the class size.
///
/// Holds no CUDA type: the stream handle is an opaque key and the upstream is
/// an interface, so the logic is tested without a device.
class DeviceAllocationCache {
 public:
  /// A CUDA stream handle (cudaStream_t), used as a key and handed back to
  /// the upstream; never dereferenced.
  using StreamHandle = void*;

  /// The resource the blocks come from and return to.
  class Upstream {
   public:
    virtual ~Upstream() = default;

    /// Allocates 'bytes' on 'stream'. Throws when the device refuses.
    virtual void*
    allocate(StreamHandle stream, std::size_t bytes, std::size_t alignment) = 0;

    /// Frees a block ordered behind the work queued on 'stream'.
    virtual void deallocate(
        StreamHandle stream,
        void* ptr,
        std::size_t bytes,
        std::size_t alignment) noexcept = 0;

    /// Return a cached block during a flush or trim. The calling thread may
    /// have a different device current, or be tearing down the process.
    virtual void releaseCached(
        StreamHandle stream,
        void* ptr,
        std::size_t bytes,
        std::size_t alignment) noexcept {
      deallocate(stream, ptr, bytes, alignment);
    }

    /// Allocates 'bytes' outside any stream order. Throws when the device
    /// refuses.
    virtual void* allocateSync(std::size_t bytes, std::size_t alignment) = 0;

    /// Frees a block outside any stream order.
    virtual void deallocateSync(
        void* ptr,
        std::size_t bytes,
        std::size_t alignment) noexcept = 0;
  };

  /// The limits of one cache.
  struct Options {
    /// The largest block that is cached. A larger request goes upstream as it
    /// is. The effective limit is the largest class size not above it.
    int64_t maxBlockBytes{int64_t{4} << 20};
    /// Most bytes one stream's lists hold; a free past it goes upstream.
    int64_t streamBytes{int64_t{64} << 20};
    /// Most bytes all lists hold; a free past it goes upstream.
    int64_t totalBytes{int64_t{8} << 30};
    /// A stream whose lists were not used for this long is trimmed by
    /// trimIdle(), never one that was used more recently. 0 never trims.
    int64_t idleMs{10'000};
  };

  /// Counts since construction, and what is cached now.
  struct Counters {
    /// Allocations served from a list, without an upstream call.
    int64_t hits{0};
    /// Allocations of a cacheable size that found their stream's list empty.
    int64_t misses{0};
    /// Allocations of a cacheable size on a stream without lists.
    int64_t uncachedStreamAllocations{0};
    /// Allocations that are not cacheable: above the largest block, zero
    /// bytes or an alignment the blocks do not provide.
    int64_t bypassedAllocations{0};
    /// Frees kept in a list, without an upstream call.
    int64_t cachedFrees{0};
    /// Frees of a cacheable size on a stream without lists.
    int64_t uncachedStreamFrees{0};
    /// Frees sent upstream by the per-stream and by the total byte cap.
    int64_t streamCapFrees{0};
    int64_t totalCapFrees{0};
    /// Frees sent upstream while the cache backs off after a refusal.
    int64_t backoffFrees{0};
    /// Streams trimmed for idleness, and the blocks that returned.
    int64_t trims{0};
    int64_t trimmedBlocks{0};
    /// Flushes that returned at least one block, and the blocks.
    int64_t flushes{0};
    int64_t flushedBlocks{0};
    /// Upstream refusals flush the caches on this device, or leave
    /// that to the next trim on a thread that must not wait.
    int64_t refusals{0};
    /// Bytes and blocks in the lists now, and the streams that have lists.
    int64_t cachedBytes{0};
    int64_t cachedBlocks{0};
    int64_t numStreams{0};

    /// Adds 'other' field by field.
    void add(const Counters& other);

    /// The counts in one line, for the log.
    std::string toString() const;
  };

  /// The size of the smallest block, the unit the class sizes are multiples
  /// of, and the alignment every cached block is taken upstream with (RMM's
  /// CUDA_ALLOCATION_ALIGNMENT). A request for a larger alignment is not
  /// cacheable.
  static constexpr std::size_t kBlockAlignment{256};

  /// 'upstream' must outlive the cache. The destructor returns every cached
  /// block to it.
  DeviceAllocationCache(
      Upstream* upstream,
      const Options& options,
      int deviceId = 0);
  ~DeviceAllocationCache();

  DeviceAllocationCache(const DeviceAllocationCache&) = delete;
  DeviceAllocationCache& operator=(const DeviceAllocationCache&) = delete;

  /// Serves 'bytes' on 'stream' from the stream's list of the request's size
  /// class, else from the upstream. An upstream refusal flushes every cache of
  /// the same device, behind a flush or trim that is under way, and is tried
  /// once more when blocks went back upstream since the attempt began,
  /// whichever thread returned them. A second refusal, or one with nothing
  /// returned, is rethrown as the upstream threw it. See
  /// setRefusalFlushEnabledForThread() for a thread that must not wait.
  [[nodiscard]] void*
  allocate(StreamHandle stream, std::size_t bytes, std::size_t alignment);

  /// Keeps the block in the list of 'stream' when the stream has lists and
  /// the caps allow, else returns it upstream on 'stream'. 'bytes' and
  /// 'alignment' must be the ones the block was allocated with.
  void deallocate(
      StreamHandle stream,
      void* ptr,
      std::size_t bytes,
      std::size_t alignment) noexcept;

  /// The synchronous paths: never cached, but served and returned with the
  /// class size, so that a block may cross between them and the
  /// stream-ordered paths.
  [[nodiscard]] void* allocateSync(std::size_t bytes, std::size_t alignment);
  void
  deallocateSync(void* ptr, std::size_t bytes, std::size_t alignment) noexcept;

  /// Returns every cached block upstream, each on the stream of its list.
  /// Returns the number of blocks. One flush or trim of a cache runs at a
  /// time: a second one waits and finds the blocks of the first returned.
  std::size_t flush() noexcept;

  /// Makes 'nowNs' the time the uses of a list are stamped with from here on,
  /// then returns upstream the blocks of every stream that was not used since
  /// a call Options::idleMs or longer before this one. The caller passes
  /// nowNs() on a regular tick. A stream is trimmed between idleMs and idleMs
  /// plus two ticks after its last use; a call that takes long delays the
  /// trim of the streams used meanwhile and never hastens it. Returns the
  /// number of blocks.
  std::size_t trimIdle(int64_t nowNs) noexcept;

  /// The counts so far.
  Counters counters() const;

  /// Bytes in the lists now.
  int64_t cachedBytes() const noexcept {
    return cachedBytes_.load(std::memory_order_relaxed);
  }

  /// The number of size classes, and the size of the largest.
  int32_t numClasses() const noexcept {
    return numClasses_;
  }
  std::size_t maxCachedBlockBytes() const noexcept {
    return maxCachedBlockBytes_;
  }

  /// The bytes of the block that serves a request, which is what the upstream
  /// sees for it; 0 when the request is not cacheable and goes upstream as it
  /// is.
  std::size_t blockBytes(std::size_t bytes, std::size_t alignment)
      const noexcept;

  /// The index of the smallest size class that holds 'bytes' (at least 1),
  /// and the size of a class: 256 bytes, then every power of two and the
  /// step halfway to the next (512, 768, 1024, 1536, 2048, ...).
  static int32_t classIndex(std::size_t bytes) noexcept;
  static std::size_t classBytes(int32_t index) noexcept;

  /// Declares that 'stream' lives as long as the process, so every cache may
  /// keep lists for it. Never revoked.
  static void addCacheableStream(StreamHandle stream);
  static bool isCacheableStream(StreamHandle stream);

  /// flush() and trimIdle() over every live cache of the process, and the
  /// sums of their counts. trimIdleAll() also does the flush that a refusal
  /// on a thread without refusal flushes requested on the same device.
  /// Without a time it trims at nowNs(), read once no other flush or trim is
  /// under way: the thread on a regular tick passes none, because a time it
  /// read before the call would be older than the uses made while it waited.
  static std::size_t flushAll() noexcept;
  static std::size_t trimIdleAll(std::optional<int64_t> nowNs) noexcept;
  static Counters processCounters();

  /// Whether a refusal on the calling thread flushes the caches before it is
  /// tried again, which takes one upstream call per cached block and waits
  /// for a flush or trim that is under way. Default: true. A thread that must
  /// not wait sets false: its refusal is rethrown at once, unless blocks went
  /// back since the attempt began. The next trim on each cache of the same
  /// device flushes for it.
  static void setRefusalFlushEnabledForThread(bool enabled) noexcept;

  /// Bytes cached by every live cache. Never blocks: while a flush or trim
  /// holds the list of caches the last sum is returned.
  static int64_t processCachedBytes() noexcept;

  /// The steady clock in nanoseconds, the time base of trimIdle().
  static int64_t nowNs() noexcept;

 private:
  struct DeviceState;
  struct StreamCache;
  struct Stripe;

  // The class of a request, or -1 when it is not cacheable.
  int32_t classOf(std::size_t bytes, std::size_t alignment) const noexcept;

  Stripe& stripeOf(StreamHandle stream) const noexcept;

  // The lists of 'stream', null when it has none. The second form creates
  // them for a cacheable stream.
  StreamCache* findStream(StreamHandle stream) const noexcept;
  StreamCache* findOrCreateStream(StreamHandle stream) noexcept;

  // Asks the upstream, synchronously when 'sync'; handles a refusal as
  // allocate() describes.
  void* allocateUpstream(
      bool sync,
      StreamHandle stream,
      std::size_t bytes,
      std::size_t alignment);

  // Puts a block into the list of its stream. False when the stream has no
  // lists, a cap is reached, the cache backs off or host memory is short:
  // the caller returns the block upstream.
  bool keep(
      StreamHandle stream,
      void* ptr,
      int32_t blockClass,
      std::size_t blockBytes) noexcept;

  // Returns upstream the blocks of every stream, or with 'trimPassNs', the
  // time a trim pass began at, of the streams that pass finds idle. Adds the
  // streams that had blocks to 'numStreams' and returns the number of
  // blocks. Called with 'releaseMutex_' held.
  std::size_t releaseBlocks(
      std::optional<int64_t> trimPassNs,
      int64_t& numStreams) noexcept;

  std::size_t flushLocked() noexcept;

  // Makes the cache back off, then flushes it; returns the blocks.
  std::size_t flushForRefusal() noexcept;

  // Flush only resources that can release memory on this device.
  void flushDeviceForRefusal() noexcept;

  std::shared_ptr<DeviceState> device_;
  // Updated under releaseMutex_.
  uint64_t lastDeferredFlush_{0};

  Upstream* const upstream_;
  const int32_t numClasses_;
  const std::size_t maxCachedBlockBytes_;
  const std::size_t streamBytes_;
  const int64_t totalBytes_;
  const int64_t idleNs_;

  // The lists by stream handle, in stripes so that a lookup locks a small
  // part of the streams. An entry is never removed: a pointer to it stays
  // valid for the life of the cache.
  const std::unique_ptr<Stripe[]> stripes_;
  // Every entry of 'stripes_', for the walks of flush, trim and counters.
  mutable std::mutex allStreamsMutex_;
  std::vector<StreamCache*> allStreams_;

  // Held by a flush or trim for as long as it returns blocks. A refused
  // allocation that finds the lists empty has therefore waited for the
  // upstream calls of the pass that emptied them.
  std::mutex releaseMutex_;

  // The time the last trimIdle() began at, which the uses of a list are
  // stamped with: a clock read per allocation would cost more than the list.
  // Never moves back.
  std::atomic<int64_t> coarseNowNs_;
  // No free is cached before this time (of 'coarseNowNs_'): after a refusal
  // the device is short of memory, and lists that fill again would only be
  // flushed by the next refusal.
  std::atomic<int64_t> backoffUntilNs_{0};

  std::atomic<int64_t> cachedBytes_{0};
  std::atomic<int64_t> uncachedStreamAllocations_{0};
  std::atomic<int64_t> bypassedAllocations_{0};
  std::atomic<int64_t> uncachedStreamFrees_{0};
  std::atomic<int64_t> totalCapFrees_{0};
  std::atomic<int64_t> backoffFrees_{0};
  std::atomic<int64_t> trims_{0};
  std::atomic<int64_t> trimmedBlocks_{0};
  std::atomic<int64_t> flushes_{0};
  std::atomic<int64_t> flushedBlocks_{0};
  std::atomic<int64_t> refusals_{0};
};

} // namespace facebook::velox::cudf_velox
