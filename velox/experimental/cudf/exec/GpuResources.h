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

#include "velox/experimental/cudf/exec/DeviceAllocationCache.h"

#include <cudf/detail/utilities/stream_pool.hpp>

#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace facebook::velox::cudf_velox {

extern std::optional<cuda::mr::any_resource<cuda::mr::device_accessible>> mr_;
extern std::optional<cuda::mr::any_resource<cuda::mr::device_accessible>>
    output_mr_;

/// Statistics adaptors wrapping the main (and, if distinct, output) memory
/// resources so that live-allocated GPU bytes can be reported.
/// statistics_resource_adaptor is a cuda::mr::shared_resource: it is copyable
/// and copies share the same counter state, so the copies placed in
/// mr_/output_mr_ increment the same counters that these read.
/// Engaged by registerCudf() only while CudfConfig::memoryStatisticsEnabled
/// (the default): with it off the resources are installed directly, both
/// stay empty and cudfAllocatedBytes() reports -1.
extern std::optional<rmm::mr::statistics_resource_adaptor> statsMr_;
extern std::optional<rmm::mr::statistics_resource_adaptor> outputStatsMr_;

/// Returns the memory resource designated for output vector allocations.
rmm::device_async_resource_ref get_output_mr();

/// Live bytes currently allocated through the cuDF/RMM memory resource(s), or
/// -1 if the statistics are unavailable: cuDF is not registered, or it was
/// registered with cudf.memory_statistics_enabled=false. Counts the bytes
/// callers hold rather than the device memory a pool resource retains for
/// reuse, so the value drops as queries free their allocations. Patch
/// 99-failover: includes what the managed failover serves (it sits below the
/// statistics adaptor); managedFailoverLiveBytes() reports that part alone.
int64_t cudfAllocatedBytes();

/// Creates a memory resource based on the given mode.
///
/// @param mode rmm::mr::pool_memory_resource mode.
/// @param percent The initial percent of GPU memory to allocate for memory
/// resource.
[[nodiscard]] cuda::mr::any_resource<cuda::mr::device_accessible>
createMemoryResource(std::string_view mode, int percent);

struct CudfConfig;
// Patch 127: the per-thread state of StreamFencedResource::SameStreamScope
// (GpuResources.cpp).
struct SameStreamScopeState;

/// Patch 97: wraps a device memory resource so that every stream-ordered
/// deallocation is ordered after the work queued, at the time of the free, on
/// every stream of the cudf stream pool: an event is recorded on each other
/// pool stream and the freeing stream waits for all of them before the
/// upstream free is enqueued. A kernel on another pool stream that still reads
/// the buffer (a hand-off whose stream ordering was missed) therefore finishes
/// before the memory can be reused. Synchronous frees and allocations are
/// forwarded unchanged. Copies share one state (an any_resource may copy it).
///
/// Patch 115: the fence is batched. A free is parked instead of enqueued: an
/// event recorded on the buffer's own stream stands for the work that stream
/// had queued before the free. Once 'batchCount' frees or 'batchBytes' bytes
/// are parked, the freeing thread takes the whole list and enqueues every
/// parked free on one of the resource's own release streams behind ONE fence:
/// the release stream first waits for each parked free's own-stream event
/// (stream order, as without the fence), then for the work queued by now on
/// every pool stream of each thread that parked one of the frees (the streams
/// a thread pre-grew with Patch 105, listed when its pool is grown). That
/// covers the hand-off the fence exists for, a thread that launches a kernel
/// on one of its pool streams, or on the legacy default stream (listed with
/// them), and then drops an input or a scalar, which is freed on the
/// buffer's own or on the default stream. It does not cover a
/// reader on another thread's pool streams (the backends chain those with
/// events of their own) nor a free from a thread that never grew its pool,
/// which keeps stream order only. The parked frees are released on streams
/// of the resource's own, so that no caller's stream is made to wait for
/// another thread's work (the device may still order a reuse of the freed
/// memory behind the release stream, as it does behind any stream a block
/// was freed on). A free of 'batchBytes' or more flushes at once, and an
/// allocation the upstream refuses releases the parked frees, waits for the
/// release streams and is tried once more. The pending list holds less than
/// 'batchBytes' of device memory and fewer than 'batchCount' buffers. A
/// 'batchCount' of 1 is Patch 97: one fence per free on the pool streams of
/// the thread that created the resource (a wide query measured 221,000
/// fences, 7.1 million event record and wait pairs and 13 s under the fence
/// lock per worker in 17 s of wall time, 2026-11-09).
///
/// Patch 127: an audited single-stream operator call may declare its stream
/// with a SameStreamScope. A buffer the call allocates on that stream S and
/// frees on S inside the same call, on the same thread, with no exception in
/// flight, was only ever touched by work the call enqueued on S, so it is
/// freed the way it was without the fence: one stream-ordered free on S, in
/// S's own order, with no event, no park and no fence. (The per-free event
/// record and wait pair of the batched fence cost 1.2-1.7x of the wall time
/// of the expression-heavy telemetry queries and 1.3-1.5x of the wide scans,
/// at an unchanged per-call cost: 1.9-4.4 records and 1.6-4.0 waits per
/// cudaFreeAsync against 0.4-0.6 and 0.0-0.2 without the fence, 2026-11-10.)
/// Every other free keeps Patch 115 exactly: a buffer allocated outside the
/// call (an input, the previous operator's output, a scalar or AST literal
/// on the default stream, an exchange page, a fetch buffer, join, DISTINCT or
/// NLJ state), a buffer that outlives the call (the output, a vector handed
/// to a queue), a free on another stream than S, a free by another thread, a
/// free while an exception propagates and every free in an operator without
/// a scope. The exchange-fed hot path computes on a communicator-pool stream
/// that no driver's fence list holds, so own-stream order has been the
/// structural protection of its temporaries all along; the exemption keeps
/// it verbatim. A scope is placed only in a call whose every cuDF call takes
/// S. The default-stream work of the expression tree is constructor- or
/// compile-time and host-synced, which a review of a new scope site
/// re-checks: the scalar builders of AstUtils.h, the constants of
/// ExpressionEvaluator.cpp and ConstantExpression.cpp, DateTruncFunction.cpp,
/// SubfieldFiltersToAst.cpp, the prestosql UnixtimeFunctions, ArrayFunctions,
/// FromBaseFunction, DatePlusIntervalFunction, Iso8601Functions,
/// MapFunctions, TimestampWithTimeZoneFunctions and LookupCaseFunction
/// constructors and CudfFilterProject's constant projection scalars (19
/// sites). A per-batch launch on a second stream, or on the default stream,
/// inside a scoped call voids the exemption's argument: it needs a join back
/// to S before any buffer it reads is freed, or the scope must go.
class StreamFencedResource {
 public:
  /// One fence per free.
  explicit StreamFencedResource(
      cuda::mr::any_resource<cuda::mr::device_accessible> upstream);
  /// One fence per 'batchCount' frees or 'batchBytes' freed bytes, whichever
  /// comes first; 'batchCount' <= 1 fences every free.
  StreamFencedResource(
      cuda::mr::any_resource<cuda::mr::device_accessible> upstream,
      int32_t batchCount,
      int64_t batchBytes);

  [[nodiscard]] void* allocate_sync(std::size_t bytes, std::size_t alignment);
  void deallocate_sync(
      void* ptr,
      std::size_t bytes,
      std::size_t alignment) noexcept;
  [[nodiscard]] void*
  allocate(cuda::stream_ref stream, std::size_t bytes, std::size_t alignment);
  void deallocate(
      cuda::stream_ref stream,
      void* ptr,
      std::size_t bytes,
      std::size_t alignment) noexcept;

  [[nodiscard]] bool operator==(
      const StreamFencedResource& other) const noexcept {
    return state_ == other.state_;
  }
  [[nodiscard]] bool operator!=(
      const StreamFencedResource& other) const noexcept {
    return !(*this == other);
  }
  friend void get_property(
      const StreamFencedResource&,
      cuda::mr::device_accessible) noexcept {}

  /// Patch 115: releases every parked free behind one fence on a release
  /// stream. Returns the number of frees released; 0 runs no fence. Does
  /// nothing in per-free mode.
  std::size_t flush() noexcept;

  /// Per-free mode: number of pool streams the fence covers (test and log
  /// use). 0 when batching.
  [[nodiscard]] std::size_t numStreams() const;
  /// Number of fences run so far (test and stats use).
  [[nodiscard]] int64_t numFences() const;
  /// Patch 115: number of frees that were parked for a later fence so far.
  [[nodiscard]] int64_t numDeferredFrees() const;
  /// Patch 115: number of (fence, freeing thread) pairs whose pool streams a
  /// fence waited for so far.
  [[nodiscard]] int64_t numThreadFences() const;
  /// Patch 115: number of frees that could not be parked (no event) and went
  /// upstream on their own stream after their thread's pool streams were
  /// drained.
  [[nodiscard]] int64_t numUnparkedFrees() const;
  /// Patch 115: frees parked now, and the bytes they hold.
  [[nodiscard]] std::size_t numPendingFrees() const;
  [[nodiscard]] std::size_t pendingBytes() const;

  /// Patch 115: releases the parked frees of every live fenced resource
  /// behind one fence each. releaseIdleDeviceMemoryNow() calls it before it
  /// synchronises the device: the parked memory of the last query would
  /// otherwise stay held through an idle period, and it is counted as freed
  /// by the statistics above the fence. Returns the number of frees
  /// released.
  static std::size_t flushAll() noexcept;

  /// Patch 127: the operator calls that may open a SameStreamScope, one bit
  /// each in ScopeOptions::operators; cudf.deferred_free_fence_scope_operators
  /// names them filter_project, table_scan, local_partition and
  /// partitioned_output (the first two have a scope site today).
  enum class ScopeOperator : uint8_t {
    kFilterProject = 0,
    kTableScan = 1,
    kLocalPartition = 2,
    kPartitionedOutput = 3,
  };
  static constexpr std::size_t kNumScopeOperators = 4;
  static constexpr uint32_t scopeOperatorBit(ScopeOperator op) noexcept {
    return 1u << static_cast<uint32_t>(op);
  }

  /// Patch 127: the process-wide switches of the scopes, set by registerCudf()
  /// from the cudf.deferred_free_fence_* keys (scopeOptionsFromConfig()).
  struct ScopeOptions {
    /// False: every scope is a no-op and every free is fenced as Patch 115
    /// fences it (cudf.deferred_free_fence_same_stream_scopes=false, the
    /// one-flag rollback). registerCudf() clears it when no fence is
    /// installed.
    bool enabled{true};
    /// The operators whose scopes are honoured (scopeOperatorBit() bits);
    /// filter_project alone by default.
    uint32_t operators{scopeOperatorBit(ScopeOperator::kFilterProject)};
    /// Classify and count the exempt frees, but fence them all (a dry run).
    bool trackOnly{false};
    /// R10: a free of batchBytes or more is released on its own, behind its
    /// own stream's event and the freeing thread's pool streams, without
    /// taking the parked frees of other threads with it.
    bool largeFreeAlone{true};
    /// Patch 159: false = a parked free on a pool stream of the thread that
    /// frees records no event of its own (the release fences that thread's
    /// pool streams anyway); true = one event per parked free.
    bool ownStreamEvents{false};
    /// Debug only: an exempt buffer is filled with 0xDD on its stream before
    /// it is freed, so a missed ordering shows as deterministic garbage.
    bool poisonOnFree{false};
  };

  /// Patch 127: process-wide counts since the process started; logged with
  /// the fence's own at every task completion and at unregisterCudf()
  /// (ToCudf.cpp).
  struct ScopeCounters {
    /// Frees that went straight upstream on their own stream (in track-only
    /// mode: that would have).
    int64_t sameStreamFrees{0};
    /// Allocations a scope tracked.
    int64_t scopedAllocations{0};
    /// Tracked buffers still live when their scope ended: fenced later.
    int64_t escapedAllocations{0};
    /// Tracked buffers freed while an exception was propagating: fenced.
    int64_t unwindFencedFrees{0};
    /// Tracked buffers freed on another stream than the scope's: fenced.
    int64_t scopeStreamMismatch{0};
    /// Tracked buffers freed on the scope's stream while a scope on another
    /// stream, on a default stream or for an unlisted operator was open
    /// inside it (R5, suspended): fenced.
    int64_t suspendedFencedFrees{0};
    /// Scopes requested on a default stream: inert.
    int64_t inertScopes{0};
    /// Frees of batchBytes or more released on their own (R10).
    int64_t largeFreesReleasedAlone{0};
  };

  /// Patch 127: the fence's own counts, summed over the live fenced
  /// resources (the ones registerCudf() installed, in production).
  struct FenceCounters {
    int64_t fences{0};
    int64_t deferredFrees{0};
    int64_t threadFences{0};
    int64_t unparkedFrees{0};
    /// Patch 159: parked frees that recorded no event of their own.
    int64_t eventlessFrees{0};
    int64_t pendingFrees{0};
  };

  /// Patch 127: declares, for the extent of an operator call, that every
  /// buffer the calling thread allocates on 'stream' and frees on 'stream'
  /// inside it is touched by work enqueued on 'stream' alone (see the class
  /// comment). RAII only: the tracked buffers still live when the scope ends
  /// are counted as escaped and fenced whenever they are freed. A scope
  /// nested in one on the same stream extends it; a scope nested in one on
  /// another stream suspends the tracking and the exemptions (not the
  /// erasures) until it ends, and so does a nested scope on a default stream
  /// or for an operator the options leave out (R5: an inner call the
  /// exemption's argument does not cover fences the outer call's buffers
  /// while it runs). On its own, a scope on the legacy default stream or on
  /// the per-thread default stream is inert, as is every scope while the
  /// options switch the scopes off or leave its operator out.
  class SameStreamScope {
   public:
    SameStreamScope(cuda::stream_ref stream, ScopeOperator op);
    ~SameStreamScope();
    SameStreamScope(const SameStreamScope&) = delete;
    SameStreamScope& operator=(const SameStreamScope&) = delete;
    SameStreamScope(SameStreamScope&&) = delete;
    SameStreamScope& operator=(SameStreamScope&&) = delete;

   private:
    enum class Role : uint8_t { kInert, kOutermost, kNestedSame, kNestedOther };
    Role role_{Role::kInert};
    // Owned while this is the outermost scope of its thread.
    std::unique_ptr<SameStreamScopeState> state_;
  };

  static void setScopeOptions(const ScopeOptions& options) noexcept;
  [[nodiscard]] static ScopeOptions scopeOptions() noexcept;
  /// The options the cudf.deferred_free_fence_* keys of 'config' ask for;
  /// 'fenceInstalled' false leaves the scopes off.
  [[nodiscard]] static ScopeOptions scopeOptionsFromConfig(
      const CudfConfig& config,
      bool fenceInstalled);
  /// Parses a comma-separated operator list into scopeOperatorBit() bits;
  /// an unknown name is a user error.
  [[nodiscard]] static uint32_t parseScopeOperators(const std::string& names);
  /// The names of the operators of 'operators', comma-separated.
  [[nodiscard]] static std::string scopeOperatorNames(uint32_t operators);
  /// True while a scope that exempts frees is open on the calling thread
  /// (tests).
  [[nodiscard]] static bool sameStreamScopeOpen() noexcept;
  [[nodiscard]] static ScopeCounters processScopeCounters() noexcept;
  [[nodiscard]] static FenceCounters processFenceCounters();
  /// Both sets of counts in one line, for the log.
  [[nodiscard]] static std::string processSummary();
  /// Tests only: with false a scope's tracked buffers are kept when it ends
  /// instead of being counted as escaped, so a later free of an escaped
  /// buffer on the same stream by the same thread is exempt (the control arm
  /// of the poison test, which must then see a lost order).
  static void setScopeEscapeRuleForTesting(bool enabled) noexcept;

  struct State;

 private:
  std::shared_ptr<State> state_;
};

/// Patch 99-failover: wraps the base device memory resource so that an
/// allocation the base refuses with rmm::out_of_memory is served from managed
/// (unified) memory instead of failing the query (20 telemetry queries failed
/// with a device out-of-memory even alone on the box, 2026-11-08: their
/// whole-column string reads exceed the device). A refusal is first rethrown
/// for the retry adaptor above (withDeviceAllocationRetry() re-enters after
/// each of its sleeps) until the calling thread has been refused for
/// Options::waitMs; a request of Options::immediateBytes or more falls over
/// at once (a whole-column request never fits into what others are about to
/// free), as does a thread whose retries are off (the UCX communicator
/// thread) and every thread while cudf.device_alloc_retry_max_ms is 0. The
/// fallback is an rmm pool over cudaMallocManaged memory advised to stay on
/// the host or the device (Options::preferDevice), capped at
/// Options::maxBytes: past the cap the base's out-of-memory is rethrown, so
/// the retry adaptor keeps waiting for device memory as today; a pool the
/// driver will not grow raises rmm::bad_alloc, which that adaptor does not
/// retry. Frees are routed by pointer: a managed pointer returns to the pool,
/// stream-ordered, every other pointer (and every nullptr or zero-byte free)
/// goes to the base. Copies share one state; an instance made with the
/// sharing constructor (the separate output resource) shares the pool, the
/// cap and the counters as well.
class ManagedFailoverResource {
 public:
  struct Options {
    /// Milliseconds a thread's refusals are rethrown for the retry adaptor.
    int64_t waitMs{1'000};
    /// A request of this many bytes or more falls over at once.
    int64_t immediateBytes{1LL << 30};
    /// Most bytes the fallback may hold.
    int64_t maxBytes{64LL << 30};
    /// Advises the managed pages to live on the device rather than the host.
    bool preferDevice{false};
    /// Patch 99e: a request of this many bytes or more is allocated straight
    /// from the driver (cudaMallocManaged, freed with cudaFree) instead of
    /// the fallback pool, whose reserved size, grown in large steps and
    /// fragmented by multi-GB blocks, refused requests at 40 GB live under a
    /// 64 GiB maximum. 0: everything through the pool.
    int64_t directBytes{1LL << 30};
  };

  /// Counts since construction.
  struct Counters {
    /// Bursts of failovers at least a second apart (one WARNING each).
    int64_t episodes{0};
    /// Allocations the fallback served, and their bytes in all.
    int64_t allocations{0};
    int64_t bytesTotal{0};
    /// Bytes live in the fallback now, and the most there ever were.
    int64_t liveBytes{0};
    int64_t peakLiveBytes{0};
    /// Refusals rethrown for the retry adaptor.
    int64_t rethrownForRetry{0};
    /// Failovers at once: for a large request, for a thread without retries.
    int64_t immediateLarge{0};
    int64_t noRetryThread{0};
    /// Requests the cap refused, and fallback growths the driver refused.
    int64_t overCap{0};
    int64_t fallbackFailures{0};
    /// Patch 99e: allocations served straight from the driver, not the pool.
    int64_t directAllocations{0};
    /// Patch 106: refusals rethrown at once because the asking driver's task
    /// was cancelled (no managed memory for a query that is dying).
    int64_t cancelledTask{0};
  };

  ManagedFailoverResource(
      cuda::mr::any_resource<cuda::mr::device_accessible> upstream,
      Options options);

  /// Wraps 'upstream' with the pool, cap and counters of 'sharedWith'.
  ManagedFailoverResource(
      cuda::mr::any_resource<cuda::mr::device_accessible> upstream,
      const ManagedFailoverResource& sharedWith);

  [[nodiscard]] void* allocate_sync(std::size_t bytes, std::size_t alignment);
  void deallocate_sync(
      void* ptr,
      std::size_t bytes,
      std::size_t alignment) noexcept;
  [[nodiscard]] void*
  allocate(cuda::stream_ref stream, std::size_t bytes, std::size_t alignment);
  void deallocate(
      cuda::stream_ref stream,
      void* ptr,
      std::size_t bytes,
      std::size_t alignment) noexcept;

  [[nodiscard]] bool operator==(
      const ManagedFailoverResource& other) const noexcept {
    return state_ == other.state_;
  }
  [[nodiscard]] bool operator!=(
      const ManagedFailoverResource& other) const noexcept {
    return !(*this == other);
  }
  friend void get_property(
      const ManagedFailoverResource&,
      cuda::mr::device_accessible) noexcept {}

  /// The options in force.
  [[nodiscard]] const Options& options() const;
  /// The counts so far.
  [[nodiscard]] Counters counters() const;
  /// Bytes live in the fallback now.
  [[nodiscard]] int64_t liveBytes() const;
  /// The counts in one line, for the log.
  [[nodiscard]] std::string summary() const;

 private:
  struct Fallback;
  struct State;
  std::shared_ptr<State> state_;
};

/// Patch 99-failover: the failover registerCudf() installed under
/// cudf.managed_failover_enabled, between the base resource and the fence of
/// the main stack (the output stack shares its pool), or empty: the key is
/// off, or cudf.memory_resource allocates managed memory already.
extern std::optional<ManagedFailoverResource> managedFailoverMr_;

/// Patch 99-failover: true while registerCudf() has the failover installed.
bool managedFailoverInstalled();

/// Patch 99-failover: bytes live in the installed failover's managed memory,
/// 0 without one. Part of cudfAllocatedBytes() as well, except for a managed
/// buffer whose free the deferred-free fence has parked: the statistics above
/// the fence no longer count it, the failover below it does until the fence
/// releases the free (a full batch, a refused allocation,
/// StreamFencedResource::flushAll()).
int64_t managedFailoverLiveBytes();

/// Patch 99-failover: the installed failover's counts, zeros without one.
ManagedFailoverResource::Counters managedFailoverCounters();

/// Patch 99-failover: makes the next allocation through any
/// ManagedFailoverResource of the process take the fallback as if the base
/// had refused it (tests).
void forceNextManagedFailoverForTesting();

/// Patch 147: wraps a device memory resource with a DeviceAllocationCache, so
/// that an allocation of a cacheable size on a stream of the cuDF stream
/// pools is served from the blocks freed on that stream before, and its free
/// is kept for the next one, without a CUDA driver call either way. Sits
/// right above the base resource and its cap (cudf.device_memory_limit_percent
/// counts the cached blocks), below the managed failover, the fence and the
/// statistics adaptor: a refusal reaches them only after every cached block
/// went back (except on a thread that must not wait, see
/// setDeviceAllocationRetryEnabledForThread()), a free the fence parks
/// reaches the cache when the fence releases it, and the statistics count
/// what the callers hold, not what is cached. Copies share one cache; the
/// last copy returns the cached blocks before it releases the upstream.
///
/// The cache keeps lists for the streams the threads' stream pools listed
/// (ensureThreadStreamPool()), which live as long as the process, and for the
/// legacy default stream listed with them. It never keeps one for
/// cudaStreamPerThread, a handle that names another stream on every thread,
/// nor for a stream the worker did not list, which may be destroyed while its
/// list holds blocks (a codec stream of the exchange, the fence's release
/// streams). With the batched fence on, a parked free arrives on a release
/// stream, on which nothing allocates, and goes upstream as before: only the
/// frees the fence exempts (SameStreamScope) or releases on their own stream
/// are cached.
class CachingDeviceResource {
 public:
  CachingDeviceResource(
      cuda::mr::any_resource<cuda::mr::device_accessible> upstream,
      const DeviceAllocationCache::Options& options);

  [[nodiscard]] void* allocate_sync(std::size_t bytes, std::size_t alignment);
  void deallocate_sync(
      void* ptr,
      std::size_t bytes,
      std::size_t alignment) noexcept;
  [[nodiscard]] void*
  allocate(cuda::stream_ref stream, std::size_t bytes, std::size_t alignment);
  void deallocate(
      cuda::stream_ref stream,
      void* ptr,
      std::size_t bytes,
      std::size_t alignment) noexcept;

  [[nodiscard]] bool operator==(
      const CachingDeviceResource& other) const noexcept {
    return state_ == other.state_;
  }
  [[nodiscard]] bool operator!=(
      const CachingDeviceResource& other) const noexcept {
    return !(*this == other);
  }

  /// The cache the copies of this resource share (counts, flush, tests).
  [[nodiscard]] DeviceAllocationCache& cache() const;

 private:
  struct State;
  std::shared_ptr<State> state_;
};

/// Marks CachingDeviceResource as a resource of device-accessible memory.
inline void get_property(
    const CachingDeviceResource&,
    cuda::mr::device_accessible) noexcept {}

/// Patch 147: wraps 'upstream' in a CachingDeviceResource with the limits of
/// the cudf.device_alloc_cache_* keys and starts the thread that trims the
/// idle streams; returns 'upstream' as it is while
/// cudf.device_alloc_cache_enabled is false. 'what' names the resource stack
/// in the log ("main", "output").
cuda::mr::any_resource<cuda::mr::device_accessible> withDeviceAllocationCache(
    cuda::mr::any_resource<cuda::mr::device_accessible> upstream,
    std::string_view what);

/// Patch 35: device memory that an allocation could still obtain: the
/// cudaMemGetInfo free bytes plus the reserved-but-unused bytes of the async
/// pools created by createMemoryResource("async") (the pool does not return
/// them to the driver while a query runs). A pool counts for as long as the
/// resource that owns it is alive. Patch 147: plus the bytes the device
/// allocation caches hold, which a refused allocation gets back. The frees
/// the deferred-free fence has parked are left out, although a refused
/// allocation gets them back as well: a pool counts them as used until the
/// fence releases them (less than cudf.deferred_free_fence_batch_bytes per
/// fenced resource). Returns 0 when the query fails.
size_t availableDeviceMemoryBytes();

/// Patch 67: wraps 'upstream' so that an allocation it fails with
/// rmm::out_of_memory is retried after a short wait (5 ms, doubling to 200 ms)
/// for up to cudf.device_alloc_retry_max_ms in all before the error is raised:
/// memory that other queries are releasing at that moment (the stream-ordered
/// frees of a query that just ended, a neighbour's batch going out) is waited
/// for instead of failing the query. A thread for which
/// setDeviceAllocationRetryEnabledForThread(false) was called (the UCX
/// communicator thread, which must keep progressing) gets the error at once.
/// With cudf.device_alloc_retry_max_ms = 0 'upstream' is returned as is.
cuda::mr::any_resource<cuda::mr::device_accessible> withDeviceAllocationRetry(
    cuda::mr::any_resource<cuda::mr::device_accessible> upstream);

/// See withDeviceAllocationRetry(). Default: enabled. Patch 147: a thread
/// that turns the retries off does not flush the device allocation caches
/// for a refused allocation either
/// (DeviceAllocationCache::setRefusalFlushEnabledForThread()): its refusal
/// is raised at once and the caches' thread flushes within its next tick.
void setDeviceAllocationRetryEnabledForThread(bool enabled);

/// Patch 99-failover: whether the calling thread takes the retries (see
/// setDeviceAllocationRetryEnabledForThread()); the managed failover falls
/// over at once on a thread that does not.
bool deviceAllocationRetryEnabledForThread();

/// Patch 35: true when availableDeviceMemoryBytes() is below 'freeFraction' of
/// the device's total memory; false when the device cannot be queried. Patch
/// 76: both read a snapshot of the device figures at most 20 ms old, refreshed
/// by one caller at a time (see GpuResources.cpp).
bool deviceMemoryLow(double freeFraction);

/// Patch 76: takes a fresh snapshot now (tests).
void refreshDeviceMemorySnapshot();

/// Patch 76: makes deviceMemoryLow() return 'low' regardless of the device
/// (tests); nullopt restores the measurement.
void setDeviceMemoryLowForTesting(std::optional<bool> low);

/// Patch 87: the peak of the device bytes allocated through the cuDF memory
/// resources between the two calls (nested statistics counters), for what a
/// scan's first read of a column set takes while it runs. One measurement at
/// a time in the process: begin returns false when another one is running or
/// when cudf.memory_statistics_enabled=false, and end is then not called.
bool beginDeviceBytesPeakMeasurement();
int64_t endDeviceBytesPeakMeasurement();

/// Returns the global CUDA stream pool used by cudf.
[[nodiscard]] cudf::detail::cuda_stream_pool& cudfGlobalStreamPool();

/// Records the CUDA device owning the primary context, so worker threads can
/// bind it via `ensureCudaContextForThread()`.
///
/// @param device The CUDA device ordinal that was current during registration.
void setCudfContextDevice(int device);

/// Binds the primary CUDA context on the calling thread for the registered
/// device, rebinding when cuDF is registered on another device.
/// Needed as `cuda::stream_ref` uses the driver API, which does not lazily
/// create a context like the runtime API does.
void ensureCudaContextForThread();

/// Patch 105: grows the calling thread's cuDF stream pool to its maximum
/// (LIBCUDF_STREAM_POOL_SIZE, 32 by default) once per thread, so that no
/// operator or reader on this thread creates CUDA streams later, when the
/// device may be full. Called by ensureCudaContextForThread(); the first
/// failed creation synchronises the device, trims the idle async pools and
/// waits up to cudf.stream_pool_wait_max_ms for the memory. Returns true when
/// the pool is at its maximum; false when the growth is disabled
/// (cudf.stream_pool_pregrow_enabled=false) or gave up (the next call tries
/// again).
bool ensureThreadStreamPool();

/// Patch 106: true when the calling thread runs a Velox driver whose task has
/// been cancelled or aborted (Task::isCancelled() through the driver thread
/// context). The memory waits (allocation retries, the failover's wait, the
/// stream pool growth, the scan admission) stop at once for such a thread, so
/// a failed query's drivers release their memory within one operator call
/// instead of after minutes of retries: on 2026-11-09 the failed G15697 kept
/// its 8 workers at 100% device memory and 160 GiB of managed memory for over
/// four minutes after the coordinator's abort, and the next two queries died.
bool currentTaskCancelled();

/// Patch 106 (tests): overrides currentTaskCancelled(); nullopt restores it.
void setTaskCancelledForTesting(std::optional<bool> cancelled);

/// Patch 106: how many memory waits were cut short for a cancelled task.
int64_t cancelledTaskWaitsSkipped();

/// Patch 105: process-wide counters of ensureThreadStreamPool().
struct StreamPoolCounters {
  int64_t threads{0}; // threads whose pool reached its maximum
  int64_t attempts{0}; // growth attempts
  int64_t failures{0}; // growth attempts that threw
  int64_t waitedMs{0}; // milliseconds spent waiting for device memory
  int64_t gaveUp{0}; // waits that reached the maximum
};
StreamPoolCounters streamPoolCounters();

/// Patch 105 (tests): the next 'count' growth attempts fail as if the driver
/// had refused the streams.
void setStreamPoolGrowthFailuresForTesting(int count);

/// Patch 105: synchronises the device (the async pool releases its reserve
/// above the release threshold at a synchronisation) and trims every live
/// async pool whose live allocations are small, as the idle trimmer does on
/// its tick. For the paths that need driver memory while the pool holds it.
/// Patch 115: the parked frees of the fenced resources are released first.
/// Patch 147: and the blocks of the device allocation caches after them.
void releaseIdleDeviceMemoryNow();

/// Ensures that the calling thread has a CUDA context and returns the
/// `cudf::get_default_stream()`. Use it for host-thread stream work outside
/// cuDF operators.
[[nodiscard]] cuda::stream_ref getDefaultStreamForCurrentThread();

} // namespace facebook::velox::cudf_velox
