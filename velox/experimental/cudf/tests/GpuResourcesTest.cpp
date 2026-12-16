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
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/ToCudf.h"

#include "velox/exec/tests/utils/OperatorTestBase.h"

#include <cudf/detail/utilities/stream_pool.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime.h>

#include <fmt/format.h>
#include <folly/ScopeGuard.h>

#include <atomic>
#include <exception>
#include <cstdint>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <chrono>
#include <algorithm>
#include <string>
#include <unordered_set>
#include <vector>

using namespace facebook::velox;
using namespace facebook::velox::exec::test;

namespace facebook::velox::cudf_velox {
namespace {

constexpr int64_t kAllocSize = 8 << 20; // 8MB.

class GpuResourcesTest : public OperatorTestBase {
 protected:
  // The memory resource configuration has to be in place before registerCudf()
  // creates the resources, so each test registers cuDF itself.
  void SetUp() override {
    OperatorTestBase::SetUp();
    auto& config = CudfConfig::getInstance();
    savedMemoryResource_ = config.memoryResource;
    savedOutputMemoryResource_ = config.outputMemoryResource;
    savedMemoryStatisticsEnabled_ = config.memoryStatisticsEnabled;
    // Patch 99-failover.
    savedManagedFailoverEnabled_ = config.managedFailoverEnabled;
    savedManagedFailoverWaitMs_ = config.managedFailoverWaitMs;
    savedManagedFailoverImmediateBytes_ = config.managedFailoverImmediateBytes;
    savedManagedFailoverMaxBytes_ = config.managedFailoverMaxBytes;
    savedManagedFailoverPreferredLocation_ =
        config.managedFailoverPreferredLocation;
    // Patch 105.
    savedStreamPoolPregrowEnabled_ = config.streamPoolPregrowEnabled;
    savedStreamPoolWaitMaxMs_ = config.streamPoolWaitMaxMs;
    // Patch 127.
    savedScopeOptions_ = StreamFencedResource::scopeOptions();
    // Patch 149: registerCudf() installs the deferred-free fence by default.
    // A test that follows a free to a layer below the fence (the failover,
    // the allocation cache, the pool) states the fence it registers with.
    savedDeferredFreeFence_ = config.deferredFreeFence;
    savedDeferredFreeFenceBatchCount_ = config.deferredFreeFenceBatchCount;
    savedDeferredFreeFenceBatchBytes_ = config.deferredFreeFenceBatchBytes;
  }

  void TearDown() override {
    unregisterCudf();
    StreamFencedResource::setScopeOptions(savedScopeOptions_); // Patch 127
    StreamFencedResource::setScopeEscapeRuleForTesting(true);
    auto& config = CudfConfig::getInstance();
    config.memoryResource = savedMemoryResource_;
    config.outputMemoryResource = savedOutputMemoryResource_;
    config.memoryStatisticsEnabled = savedMemoryStatisticsEnabled_;
    config.managedFailoverEnabled = savedManagedFailoverEnabled_;
    config.managedFailoverWaitMs = savedManagedFailoverWaitMs_;
    config.managedFailoverImmediateBytes = savedManagedFailoverImmediateBytes_;
    config.managedFailoverMaxBytes = savedManagedFailoverMaxBytes_;
    config.managedFailoverPreferredLocation =
        savedManagedFailoverPreferredLocation_;
    config.streamPoolPregrowEnabled = savedStreamPoolPregrowEnabled_;
    config.streamPoolWaitMaxMs = savedStreamPoolWaitMaxMs_;
    config.deferredFreeFence = savedDeferredFreeFence_;
    config.deferredFreeFenceBatchCount = savedDeferredFreeFenceBatchCount_;
    config.deferredFreeFenceBatchBytes = savedDeferredFreeFenceBatchBytes_;
    setStreamPoolGrowthFailuresForTesting(0);
    setTaskCancelledForTesting(std::nullopt); // Patch 106
    OperatorTestBase::TearDown();
  }

  // Patch 105: runs 'body' on a new thread, whose cuDF stream pool starts
  // empty and whose ensureThreadStreamPool() state is its own, with the CUDA
  // context bound the way ensureCudaContextForThread() binds it (without
  // calling it, which would grow the pool itself).
  template <typename Body>
  void onFreshThread(Body body) {
    std::exception_ptr failure;
    std::thread thread([&] {
      try {
        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
        ASSERT_EQ(cudaFree(nullptr), cudaSuccess);
        body();
      } catch (...) {
        failure = std::current_exception();
      }
    });
    thread.join();
    if (failure) {
      std::rethrow_exception(failure);
    }
  }

  // Asserts that an allocation from each of 'resources' raises the live byte
  // count, and that freeing them returns it to the value it started at.
  void assertTracksAllocations(
      const std::vector<rmm::device_async_resource_ref>& resources) {
    const auto baseline = cudfAllocatedBytes();
    ASSERT_GE(baseline, 0);

    auto stream = cudfGlobalStreamPool().get_stream();
    {
      std::vector<rmm::device_buffer> buffers;
      buffers.reserve(resources.size());
      for (const auto& resource : resources) {
        buffers.emplace_back(kAllocSize, stream, resource);
      }
      // A resource may round the request up, hence the inequality.
      EXPECT_GE(
          cudfAllocatedBytes(),
          baseline + static_cast<int64_t>(resources.size()) * kAllocSize);
    }
    EXPECT_EQ(cudfAllocatedBytes(), baseline);
  }

  std::string savedMemoryResource_;
  std::string savedOutputMemoryResource_;
  bool savedMemoryStatisticsEnabled_{true};
  bool savedManagedFailoverEnabled_{false};
  int64_t savedManagedFailoverWaitMs_{0};
  int64_t savedManagedFailoverImmediateBytes_{0};
  int64_t savedManagedFailoverMaxBytes_{0};
  std::string savedManagedFailoverPreferredLocation_;
  bool savedStreamPoolPregrowEnabled_{true};
  int64_t savedStreamPoolWaitMaxMs_{0};
  StreamFencedResource::ScopeOptions savedScopeOptions_;
  bool savedDeferredFreeFence_{true};
  int32_t savedDeferredFreeFenceBatchCount_{0};
  int64_t savedDeferredFreeFenceBatchBytes_{0};
};

namespace {
// Patch 97: holds the stream it is launched on for a while.
void CUDART_CB holdStreamForFence(void* /*argument*/) {
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
}

// Patch 99-failover: a device resource that refuses with rmm::out_of_memory,
// the way an exhausted device reports it, once its live bytes would pass
// 'limit' or always while failAll(true) holds, and serves the rest with
// cudaMalloc. Counts what it served and freed and keeps every pointer it
// handed out, so a test can tell which frees reached it. Copies share state.
class ThrowingDeviceResource {
 public:
  explicit ThrowingDeviceResource(std::size_t limit)
      : state_(std::make_shared<State>()) {
    state_->limit = limit;
  }

  void*
  allocate(cuda::stream_ref stream, std::size_t bytes, std::size_t alignment) {
    admit(bytes);
    void* ptr = state_->upstream.allocate(stream, bytes, alignment);
    served(ptr, bytes);
    return ptr;
  }

  void deallocate(
      cuda::stream_ref stream,
      void* ptr,
      std::size_t bytes,
      std::size_t alignment) noexcept {
    returned(bytes);
    state_->upstream.deallocate(stream, ptr, bytes, alignment);
  }

  void* allocate_sync(std::size_t bytes, std::size_t alignment) {
    admit(bytes);
    void* ptr = state_->upstream.allocate_sync(bytes, alignment);
    served(ptr, bytes);
    return ptr;
  }

  void deallocate_sync(
      void* ptr,
      std::size_t bytes,
      std::size_t alignment) noexcept {
    returned(bytes);
    state_->upstream.deallocate_sync(ptr, bytes, alignment);
  }

  // Refuses every allocation while 'fail' holds.
  void failAll(bool fail) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    state_->failAll = fail;
  }

  int64_t allocations() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->allocations;
  }

  int64_t frees() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->frees;
  }

  int64_t liveBytes() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->liveBytes;
  }

  // True when this resource ever handed 'ptr' out.
  bool handedOut(const void* ptr) const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->pointers.count(ptr) > 0;
  }

  bool operator==(const ThrowingDeviceResource& other) const noexcept {
    return state_ == other.state_;
  }
  bool operator!=(const ThrowingDeviceResource& other) const noexcept {
    return !(*this == other);
  }

 private:
  struct State {
    rmm::mr::cuda_memory_resource upstream;
    std::size_t limit{0};
    bool failAll{false};
    mutable std::mutex mutex;
    std::unordered_set<const void*> pointers;
    int64_t allocations{0};
    int64_t frees{0};
    int64_t liveBytes{0};
  };

  void admit(std::size_t bytes) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    if (state_->failAll ||
        state_->liveBytes + static_cast<int64_t>(bytes) >
            static_cast<int64_t>(state_->limit)) {
      throw rmm::out_of_memory("injected device refusal");
    }
  }

  void served(void* ptr, std::size_t bytes) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    ++state_->allocations;
    state_->liveBytes += static_cast<int64_t>(bytes);
    state_->pointers.insert(ptr);
  }

  void returned(std::size_t bytes) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    ++state_->frees;
    state_->liveBytes -= static_cast<int64_t>(bytes);
  }

  std::shared_ptr<State> state_;
};

void get_property(
    const ThrowingDeviceResource&,
    cuda::mr::device_accessible) noexcept {}

using AnyDeviceResource = cuda::mr::any_resource<cuda::mr::device_accessible>;

// Patch 99-failover: the fallback is small in the tests (the pool reserves
// half of the remaining cap at its first growth) and falls over at the first
// refusal unless a test says otherwise.
ManagedFailoverResource::Options testFailoverOptions() {
  ManagedFailoverResource::Options options;
  options.waitMs = 0;
  options.maxBytes = 256 << 20;
  return options;
}

bool isManagedPointer(const void* ptr) {
  cudaPointerAttributes attributes{};
  if (cudaPointerGetAttributes(&attributes, ptr) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return attributes.type == cudaMemoryTypeManaged;
}

// Patch 99-failover: the thread's refusal clock (the failover's) and its
// retry episode (Patch 67) both expire after a second without a refusal; a
// test that measures a wait starts from a clean slate.
void letRefusalEpisodesExpire() {
  std::this_thread::sleep_for(std::chrono::milliseconds(1'100));
}

int64_t elapsedMs(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now() - start)
      .count();
}

// Patch 99-failover: the first allocation of a fallback grows its pool (a
// cudaMallocManaged of half the cap and the advice over it) and, first in the
// process, initialises unified memory; a test that times a verdict pays that
// first, so the time it measures is the verdict's. The forced path leaves the
// thread's refusal clock and the verdict counters alone and counts one
// allocation.
void warmFallback(ManagedFailoverResource& mr, cuda::stream_ref stream) {
  constexpr std::size_t kBytes = 1 << 20;
  forceNextManagedFailoverForTesting();
  void* block = mr.allocate(stream, kBytes, 256);
  EXPECT_TRUE(isManagedPointer(block));
  mr.deallocate(stream, block, kBytes, 256);
  EXPECT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
}

// Patch 99-failover: runs 'allocation' and expects rmm::bad_alloc, which the
// retry adaptor does not retry, and not its subclass rmm::out_of_memory,
// which it does. Returns the message; empty when nothing was thrown.
template <typename Allocation>
std::string expectBadAllocButNotOutOfMemory(Allocation&& allocation) {
  try {
    (void)allocation();
  } catch (const rmm::out_of_memory& e) {
    ADD_FAILURE() << "rmm::out_of_memory where rmm::bad_alloc was expected: "
                  << e.what();
    return e.what();
  } catch (const rmm::bad_alloc& e) {
    return e.what();
  }
  ADD_FAILURE() << "nothing was thrown";
  return {};
}

// Bytes of 'ptr' that differ from 'value', read back after 'stream' drains.
int64_t bytesNotEqualTo(
    const void* ptr,
    std::size_t bytes,
    uint8_t value,
    cuda::stream_ref stream) {
  std::vector<uint8_t> host(bytes);
  EXPECT_EQ(
      cudaMemcpyAsync(
          host.data(), ptr, bytes, cudaMemcpyDeviceToHost, stream.get()),
      cudaSuccess);
  EXPECT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
  return std::count_if(
      host.begin(), host.end(), [value](auto x) { return x != value; });
}

// Patch 127: holds the stream it is launched on for half a millisecond: a
// late reader that a free on another stream must not overtake.
void CUDART_CB holdStreamBriefly(void* /*argument*/) {
  std::this_thread::sleep_for(std::chrono::microseconds(500));
}

// Patch 127: a device resource that fills every buffer it is asked to free
// with 0xDD, on the freeing stream, right before it forwards the free: a
// buffer freed ahead of a reader shows that reader deterministic garbage
// instead of a rare fault. Copies share state.
class PoisonOnFreeResource {
 public:
  PoisonOnFreeResource() : state_(std::make_shared<State>()) {}

  void*
  allocate(cuda::stream_ref stream, std::size_t bytes, std::size_t alignment) {
    return state_->upstream.allocate(stream, bytes, alignment);
  }

  void deallocate(
      cuda::stream_ref stream,
      void* ptr,
      std::size_t bytes,
      std::size_t alignment) noexcept {
    if (ptr != nullptr && bytes > 0) {
      (void)cudaMemsetAsync(ptr, 0xDD, bytes, stream.get());
    }
    state_->frees.fetch_add(1, std::memory_order_relaxed);
    state_->upstream.deallocate(stream, ptr, bytes, alignment);
  }

  void* allocate_sync(std::size_t bytes, std::size_t alignment) {
    return state_->upstream.allocate_sync(bytes, alignment);
  }

  void deallocate_sync(
      void* ptr,
      std::size_t bytes,
      std::size_t alignment) noexcept {
    state_->frees.fetch_add(1, std::memory_order_relaxed);
    state_->upstream.deallocate_sync(ptr, bytes, alignment);
  }

  int64_t frees() const {
    return state_->frees.load(std::memory_order_relaxed);
  }

  bool operator==(const PoisonOnFreeResource& other) const noexcept {
    return state_ == other.state_;
  }
  bool operator!=(const PoisonOnFreeResource& other) const noexcept {
    return !(*this == other);
  }

 private:
  struct State {
    rmm::mr::cuda_async_memory_resource upstream;
    std::atomic<int64_t> frees{0};
  };

  std::shared_ptr<State> state_;
};

void get_property(
    const PoisonOnFreeResource&,
    cuda::mr::device_accessible) noexcept {}

// Patch 127: a buffer freed by its destructor, so that a free can run while
// an exception propagates.
struct ScopedBlock {
  StreamFencedResource& mr;
  cuda::stream_ref stream;
  std::size_t bytes;
  void* ptr;

  ScopedBlock(StreamFencedResource& resource, cuda::stream_ref s, std::size_t n)
      : mr(resource), stream(s), bytes(n), ptr(mr.allocate(s, n, 256)) {}
  ~ScopedBlock() {
    mr.deallocate(stream, ptr, bytes, 256);
  }
  ScopedBlock(const ScopedBlock&) = delete;
  ScopedBlock& operator=(const ScopedBlock&) = delete;
};

// Patch 127: the counts since 'before'.
StreamFencedResource::ScopeCounters operator-(
    const StreamFencedResource::ScopeCounters& after,
    const StreamFencedResource::ScopeCounters& before) {
  StreamFencedResource::ScopeCounters delta;
  delta.sameStreamFrees = after.sameStreamFrees - before.sameStreamFrees;
  delta.scopedAllocations =
      after.scopedAllocations - before.scopedAllocations;
  delta.escapedAllocations =
      after.escapedAllocations - before.escapedAllocations;
  delta.unwindFencedFrees = after.unwindFencedFrees - before.unwindFencedFrees;
  delta.scopeStreamMismatch =
      after.scopeStreamMismatch - before.scopeStreamMismatch;
  delta.suspendedFencedFrees =
      after.suspendedFencedFrees - before.suspendedFencedFrees;
  delta.inertScopes = after.inertScopes - before.inertScopes;
  delta.largeFreesReleasedAlone =
      after.largeFreesReleasedAlone - before.largeFreesReleasedAlone;
  return delta;
}
} // namespace

// Patch 97: a buffer freed on stream A while a copy queued on stream B still
// reads it. The async pool hands the same block to the next allocation on A
// at once, so without the fence the next write on A races the reader; with
// the fence the free (and so the reuse) waits for B's queued work.
TEST_F(GpuResourcesTest, fencedDeallocationWaitsForOtherPoolStreams) {
  cudaFree(nullptr); // a context, as the other tests have
  StreamFencedResource mr{
      cuda::mr::any_resource<cuda::mr::device_accessible>(
          rmm::mr::cuda_async_memory_resource{})};
  ASSERT_GE(mr.numStreams(), 2);
  const auto streams = cudfGlobalStreamPool().get_streams(2);
  const cuda::stream_ref a = streams[0];
  const cuda::stream_ref b = streams[1];
  ASSERT_NE(a.get(), b.get());

  constexpr std::size_t kBytes = 4 << 20;
  auto* buffer = static_cast<uint8_t*>(mr.allocate(a, kBytes, 256));
  ASSERT_EQ(cudaMemsetAsync(buffer, 0x11, kBytes, a.get()), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(a.get()), cudaSuccess);

  // Stream B reads the buffer late: a host function holds it for 300 ms,
  // then the copy runs.
  uint8_t* snapshot = nullptr;
  ASSERT_EQ(cudaMalloc(&snapshot, kBytes), cudaSuccess);
  ASSERT_EQ(
      cudaLaunchHostFunc(b.get(), holdStreamForFence, nullptr), cudaSuccess);
  ASSERT_EQ(
      cudaMemcpyAsync(
          snapshot, buffer, kBytes, cudaMemcpyDeviceToDevice, b.get()),
      cudaSuccess);

  // Stream A frees the buffer (fenced), takes the next block and overwrites
  // it. Nothing on A waits for B except the fence.
  const auto fencesBefore = mr.numFences();
  mr.deallocate(a, buffer, kBytes, 256);
  EXPECT_EQ(mr.numFences(), fencesBefore + 1);
  auto* next = static_cast<uint8_t*>(mr.allocate(a, kBytes, 256));
  ASSERT_EQ(cudaMemsetAsync(next, 0x22, kBytes, a.get()), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(a.get()), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(b.get()), cudaSuccess);

  std::vector<uint8_t> host(kBytes);
  ASSERT_EQ(
      cudaMemcpy(host.data(), snapshot, kBytes, cudaMemcpyDeviceToHost),
      cudaSuccess);
  const auto overwritten =
      std::count_if(host.begin(), host.end(), [](auto x) { return x != 0x11; });
  if (next == buffer) {
    EXPECT_EQ(overwritten, 0)
        << "the reader on stream B saw bytes written after the fenced free";
  } else {
    // The pool handed out another block: the ordering cannot be observed here
    // through the data; the fence itself was exercised above.
    EXPECT_EQ(overwritten, 0);
  }
  mr.deallocate(a, next, kBytes, 256);
  ASSERT_EQ(cudaStreamSynchronize(a.get()), cudaSuccess);
  cudaFree(snapshot);
}

// Patch 115: with a batch the frees are parked, and one fence releases them
// all once the batch is full by count or by bytes.
TEST_F(GpuResourcesTest, batchedFenceParksFreesUntilTheBatchIsFull) {
  cudaFree(nullptr);
  StreamFencedResource::setScopeOptions(StreamFencedResource::ScopeOptions{});
  ThrowingDeviceResource device{std::size_t{1} << 30};
  constexpr std::size_t kBytes = 1 << 20;
  constexpr std::size_t kBatchBytes = 64 << 20;
  StreamFencedResource mr{
      AnyDeviceResource(device), 4, static_cast<int64_t>(kBatchBytes)};
  const auto streams = cudfGlobalStreamPool().get_streams(1);
  const cuda::stream_ref a = streams[0];

  std::vector<void*> buffers;
  for (int i = 0; i < 4; ++i) {
    buffers.push_back(mr.allocate(a, kBytes, 256));
  }
  const auto fencesBefore = mr.numFences();
  for (std::size_t i = 0; i < 3; ++i) {
    mr.deallocate(a, buffers[i], kBytes, 256);
    EXPECT_EQ(mr.numFences(), fencesBefore);
    EXPECT_EQ(mr.numPendingFrees(), i + 1);
    EXPECT_EQ(mr.pendingBytes(), (i + 1) * kBytes);
    EXPECT_EQ(device.frees(), 0);
  }
  EXPECT_EQ(mr.numDeferredFrees(), 3);

  // The fourth free fills the batch: one fence, four upstream frees.
  mr.deallocate(a, buffers[3], kBytes, 256);
  EXPECT_EQ(mr.numFences(), fencesBefore + 1);
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{0});
  EXPECT_EQ(mr.pendingBytes(), std::size_t{0});
  EXPECT_EQ(mr.numDeferredFrees(), 3);
  EXPECT_EQ(device.frees(), 4);
  EXPECT_EQ(device.liveBytes(), 0);

  // A free of the byte cap or more is fenced at once. Patch 127 (R10): on
  // its own, so the parked free stays for the count cap; with the knob off
  // it takes what is parked with it, as Patch 115 did.
  void* small = mr.allocate(a, kBytes, 256);
  void* large = mr.allocate(a, kBatchBytes, 256);
  mr.deallocate(a, small, kBytes, 256);
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{1});
  mr.deallocate(a, large, kBatchBytes, 256);
  EXPECT_EQ(mr.numFences(), fencesBefore + 2);
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{1});
  EXPECT_EQ(device.frees(), 5);
  auto options = StreamFencedResource::scopeOptions();
  options.largeFreeAlone = false;
  StreamFencedResource::setScopeOptions(options);
  large = mr.allocate(a, kBatchBytes, 256);
  mr.deallocate(a, large, kBatchBytes, 256);
  EXPECT_EQ(mr.numFences(), fencesBefore + 3);
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{0});
  EXPECT_EQ(device.frees(), 7);
  EXPECT_EQ(device.liveBytes(), 0);
  options.largeFreeAlone = true;
  StreamFencedResource::setScopeOptions(options);

  // flush() releases a partial batch; with nothing parked it runs no fence.
  void* one = mr.allocate(a, kBytes, 256);
  mr.deallocate(a, one, kBytes, 256);
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{1});
  EXPECT_EQ(device.frees(), 7);
  EXPECT_EQ(mr.flush(), std::size_t{1});
  EXPECT_EQ(mr.numFences(), fencesBefore + 4);
  EXPECT_EQ(device.frees(), 8);
  EXPECT_EQ(mr.flush(), std::size_t{0});
  EXPECT_EQ(mr.numFences(), fencesBefore + 4);

  // A null or empty free is not parked and not fenced.
  mr.deallocate(a, nullptr, 0, 256);
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{0});
  EXPECT_EQ(mr.numFences(), fencesBefore + 4);
  EXPECT_EQ(device.liveBytes(), 0);
  ASSERT_EQ(cudaStreamSynchronize(a.get()), cudaSuccess);
}

// Patch 115: a parked buffer that a copy queued on another pool stream of
// the freeing thread still reads is handed on only after that copy, whichever
// stream the free that fills the batch is on: the buffer's own stream, the
// reader's stream or a third one. The fence waits for the pool streams of the
// thread that parked the free, so the thread's pool is grown and listed
// first, as ensureCudaContextForThread() does on a driver thread.
TEST_F(GpuResourcesTest, batchedFenceOrdersParkedFreesBehindReaders) {
  cudaFree(nullptr);
  CudfConfig::getInstance().streamPoolPregrowEnabled = true;
  ASSERT_TRUE(ensureThreadStreamPool());
  const auto streams = cudfGlobalStreamPool().get_streams(3);
  const cuda::stream_ref a = streams[0];
  const cuda::stream_ref b = streams[1];
  const cuda::stream_ref c = streams[2];
  ASSERT_NE(a.get(), b.get());

  constexpr std::size_t kBytes = 4 << 20;
  constexpr std::size_t kSmallBytes = 4 << 10;
  for (const cuda::stream_ref filler : {a, b, c}) {
    SCOPED_TRACE(
        filler.get() == a.get() ? "the batch is filled from the buffer's stream"
            : filler.get() == b.get()
            ? "the batch is filled from the reader's stream"
            : "the batch is filled from a third stream");
    StreamFencedResource mr{
        cuda::mr::any_resource<cuda::mr::device_accessible>(
            rmm::mr::cuda_async_memory_resource{}),
        2,
        int64_t{1} << 30};
    EXPECT_EQ(mr.numStreams(), std::size_t{0});

    auto* buffer = static_cast<uint8_t*>(mr.allocate(a, kBytes, 256));
    void* other = mr.allocate(filler, kSmallBytes, 256);
    ASSERT_EQ(cudaMemsetAsync(buffer, 0x11, kBytes, a.get()), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(a.get()), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(filler.get()), cudaSuccess);

    // Stream B reads the buffer late: a host function holds it for 300 ms,
    // then the copy runs.
    uint8_t* snapshot = nullptr;
    ASSERT_EQ(cudaMalloc(&snapshot, kBytes), cudaSuccess);
    ASSERT_EQ(
        cudaLaunchHostFunc(b.get(), holdStreamForFence, nullptr), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpyAsync(
            snapshot, buffer, kBytes, cudaMemcpyDeviceToDevice, b.get()),
        cudaSuccess);

    // The buffer is parked: no fence, nothing freed yet.
    const auto fencesBefore = mr.numFences();
    mr.deallocate(a, buffer, kBytes, 256);
    EXPECT_EQ(mr.numFences(), fencesBefore);
    EXPECT_EQ(mr.numPendingFrees(), std::size_t{1});

    // A second free, on 'filler', fills the batch: one fence, and both
    // buffers are freed on a release stream behind it, that is behind the
    // reader on B among this thread's pool streams. The next block of the
    // same size on 'filler' is written at once.
    mr.deallocate(filler, other, kSmallBytes, 256);
    EXPECT_EQ(mr.numFences(), fencesBefore + 1);
    EXPECT_EQ(mr.numThreadFences(), 1);
    EXPECT_EQ(mr.numPendingFrees(), std::size_t{0});
    auto* next = static_cast<uint8_t*>(mr.allocate(filler, kBytes, 256));
    ASSERT_EQ(
        cudaMemsetAsync(next, 0x22, kBytes, filler.get()), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(filler.get()), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(b.get()), cudaSuccess);

    std::vector<uint8_t> host(kBytes);
    ASSERT_EQ(
        cudaMemcpy(host.data(), snapshot, kBytes, cudaMemcpyDeviceToHost),
        cudaSuccess);
    EXPECT_EQ(
        std::count_if(
            host.begin(), host.end(), [](auto x) { return x != 0x11; }),
        0)
        << "the reader on stream B saw bytes written after the parked free"
        << (next == buffer ? " (the block was reused)" : "");

    mr.deallocate(filler, next, kBytes, 256);
    EXPECT_EQ(mr.flush(), std::size_t{1});
    ASSERT_EQ(cudaStreamSynchronize(filler.get()), cudaSuccess);
    ASSERT_EQ(cudaFree(snapshot), cudaSuccess);
  }
}

// Patch 115: a parked free keeps the order of its own stream even when that
// stream belongs to no pool: the fence waits for the work the stream had
// queued when the buffer was freed, wherever the batch is released from. (The
// first build released parked frees on the stream of the free that filled
// the batch and lost this order: an illegal memory access in a table scan.)
TEST_F(GpuResourcesTest, batchedFenceKeepsTheOrderOfAStreamOutsideThePool) {
  cudaFree(nullptr);
  cudaStream_t raw = nullptr;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&raw, cudaStreamNonBlocking), cudaSuccess);
  const cuda::stream_ref s{raw};
  const cuda::stream_ref p = cudfGlobalStreamPool().get_stream();
  ASSERT_NE(s.get(), p.get());

  constexpr std::size_t kBytes = 4 << 20;
  constexpr std::size_t kSmallBytes = 4 << 10;
  {
    StreamFencedResource mr{
        cuda::mr::any_resource<cuda::mr::device_accessible>(
            rmm::mr::cuda_async_memory_resource{}),
        2,
        int64_t{1} << 30};

    auto* buffer = static_cast<uint8_t*>(mr.allocate(s, kBytes, 256));
    void* other = mr.allocate(p, kSmallBytes, 256);
    ASSERT_EQ(cudaMemsetAsync(buffer, 0x11, kBytes, s.get()), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(s.get()), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(p.get()), cudaSuccess);

    // A late reader on the buffer's own stream: a host function holds S for
    // 300 ms, then the copy runs, then (in S's order) the free.
    uint8_t* snapshot = nullptr;
    ASSERT_EQ(cudaMalloc(&snapshot, kBytes), cudaSuccess);
    ASSERT_EQ(
        cudaLaunchHostFunc(s.get(), holdStreamForFence, nullptr), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpyAsync(
            snapshot, buffer, kBytes, cudaMemcpyDeviceToDevice, s.get()),
        cudaSuccess);
    const auto fencesBefore = mr.numFences();
    mr.deallocate(s, buffer, kBytes, 256);
    EXPECT_EQ(mr.numFences(), fencesBefore);
    EXPECT_EQ(mr.numPendingFrees(), std::size_t{1});

    // A free on the pool stream fills the batch. The next block of the same
    // size on P is written at once: it must not be the parked block before
    // S's copy has run.
    mr.deallocate(p, other, kSmallBytes, 256);
    EXPECT_EQ(mr.numFences(), fencesBefore + 1);
    EXPECT_EQ(mr.numPendingFrees(), std::size_t{0});
    auto* next = static_cast<uint8_t*>(mr.allocate(p, kBytes, 256));
    ASSERT_EQ(cudaMemsetAsync(next, 0x22, kBytes, p.get()), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(p.get()), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(s.get()), cudaSuccess);

    std::vector<uint8_t> host(kBytes);
    ASSERT_EQ(
        cudaMemcpy(host.data(), snapshot, kBytes, cudaMemcpyDeviceToHost),
        cudaSuccess);
    EXPECT_EQ(
        std::count_if(
            host.begin(), host.end(), [](auto x) { return x != 0x11; }),
        0)
        << "the reader on stream S saw bytes written after the parked free"
        << (next == buffer ? " (the block was reused)" : "");

    mr.deallocate(p, next, kBytes, 256);
    EXPECT_EQ(mr.flush(), std::size_t{1});
    ASSERT_EQ(cudaStreamSynchronize(p.get()), cudaSuccess);
    ASSERT_EQ(cudaFree(snapshot), cudaSuccess);
  }
  ASSERT_EQ(cudaStreamDestroy(raw), cudaSuccess);
}

// Patch 159: a free on a pool stream of the thread that frees records no event
// of its own, and a reader queued on that stream before the free still
// finishes before the block is handed on: the release fences the pool streams
// of the freeing thread as of the release.
TEST_F(GpuResourcesTest, batchedFenceFreesOnAPoolStreamRecordNoEvent) {
  cudaFree(nullptr);
  CudfConfig::getInstance().streamPoolPregrowEnabled = true;
  ASSERT_TRUE(ensureThreadStreamPool());
  StreamFencedResource::setScopeOptions(StreamFencedResource::ScopeOptions{});
  const auto streams = cudfGlobalStreamPool().get_streams(2);
  const cuda::stream_ref s = streams[0];
  const cuda::stream_ref p = streams[1];
  ASSERT_NE(s.get(), p.get());

  constexpr std::size_t kBytes = 4 << 20;
  constexpr std::size_t kSmallBytes = 4 << 10;
  StreamFencedResource mr{
      cuda::mr::any_resource<cuda::mr::device_accessible>(
          rmm::mr::cuda_async_memory_resource{}),
      2,
      int64_t{1} << 30};

  auto* buffer = static_cast<uint8_t*>(mr.allocate(s, kBytes, 256));
  void* other = mr.allocate(p, kSmallBytes, 256);
  ASSERT_EQ(cudaMemsetAsync(buffer, 0x11, kBytes, s.get()), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(s.get()), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(p.get()), cudaSuccess);

  // A late reader on the buffer's own stream, a pool stream of this thread:
  // a host function holds S, then the copy runs.
  uint8_t* snapshot = nullptr;
  ASSERT_EQ(cudaMalloc(&snapshot, kBytes), cudaSuccess);
  ASSERT_EQ(
      cudaLaunchHostFunc(s.get(), holdStreamForFence, nullptr), cudaSuccess);
  ASSERT_EQ(
      cudaMemcpyAsync(
          snapshot, buffer, kBytes, cudaMemcpyDeviceToDevice, s.get()),
      cudaSuccess);
  const auto eventlessBefore =
      StreamFencedResource::processFenceCounters().eventlessFrees;
  const auto fencesBefore = mr.numFences();
  mr.deallocate(s, buffer, kBytes, 256);
  EXPECT_EQ(mr.numFences(), fencesBefore);
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{1});
  EXPECT_EQ(
      StreamFencedResource::processFenceCounters().eventlessFrees,
      eventlessBefore + 1);

  // The second free fills the batch. The next block of the same size on P is
  // written at once: it must not be the parked block before S's copy has run.
  mr.deallocate(p, other, kSmallBytes, 256);
  EXPECT_EQ(mr.numFences(), fencesBefore + 1);
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{0});
  EXPECT_EQ(
      StreamFencedResource::processFenceCounters().eventlessFrees,
      eventlessBefore + 2);
  auto* next = static_cast<uint8_t*>(mr.allocate(p, kBytes, 256));
  ASSERT_EQ(cudaMemsetAsync(next, 0x22, kBytes, p.get()), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(p.get()), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(s.get()), cudaSuccess);

  std::vector<uint8_t> host(kBytes);
  ASSERT_EQ(
      cudaMemcpy(host.data(), snapshot, kBytes, cudaMemcpyDeviceToHost),
      cudaSuccess);
  EXPECT_EQ(
      std::count_if(
          host.begin(), host.end(), [](auto x) { return x != 0x11; }),
      0)
      << "the reader on the pool stream saw bytes written after the parked "
      << "free" << (next == buffer ? " (the block was reused)" : "");

  // With the switch on, every parked free records an event again.
  auto options = StreamFencedResource::scopeOptions();
  options.ownStreamEvents = true;
  StreamFencedResource::setScopeOptions(options);
  const auto eventlessWithEvents =
      StreamFencedResource::processFenceCounters().eventlessFrees;
  mr.deallocate(p, next, kBytes, 256);
  EXPECT_EQ(
      StreamFencedResource::processFenceCounters().eventlessFrees,
      eventlessWithEvents);
  EXPECT_EQ(mr.flush(), std::size_t{1});
  ASSERT_EQ(cudaStreamSynchronize(p.get()), cudaSuccess);
  ASSERT_EQ(cudaFree(snapshot), cudaSuccess);
}

// Patch 115: the fence waits for the pool streams of the thread that parked
// a free, not for those of the thread that releases the batch, and it still
// does so after the freeing thread has exited: cuDF keeps the pool (and so
// the streams) for a later thread. A reader on another pool stream of the
// freeing thread, which the buffer's own stream order does not cover,
// finishes before the block is handed on.
TEST_F(GpuResourcesTest, batchedFenceWaitsForTheFreeingThreadsPoolStreams) {
  cudaFree(nullptr);
  CudfConfig::getInstance().streamPoolPregrowEnabled = true;
  constexpr std::size_t kBytes = 4 << 20;
  StreamFencedResource mr{
      cuda::mr::any_resource<cuda::mr::device_accessible>(
          rmm::mr::cuda_async_memory_resource{}),
      64,
      int64_t{1} << 30};
  uint8_t* snapshot = nullptr;
  ASSERT_EQ(cudaMalloc(&snapshot, kBytes), cudaSuccess);
  // The stream of the exited thread's pool that the copy runs on.
  cudaStream_t reader = nullptr;
  onFreshThread([&] {
    ASSERT_TRUE(ensureThreadStreamPool());
    const auto streams = cudfGlobalStreamPool().get_streams(2);
    const cuda::stream_ref x = streams[0];
    const cuda::stream_ref y = streams[1];
    ASSERT_NE(x.get(), y.get());
    auto* buffer = static_cast<uint8_t*>(mr.allocate(x, kBytes, 256));
    ASSERT_EQ(cudaMemsetAsync(buffer, 0x11, kBytes, x.get()), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(x.get()), cudaSuccess);
    // A late reader on another pool stream of this thread.
    ASSERT_EQ(
        cudaLaunchHostFunc(y.get(), holdStreamForFence, nullptr), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpyAsync(
            snapshot, buffer, kBytes, cudaMemcpyDeviceToDevice, y.get()),
        cudaSuccess);
    // Parked on X, which has nothing queued: X's order alone would let the
    // block go at once.
    mr.deallocate(x, buffer, kBytes, 256);
    EXPECT_EQ(mr.numPendingFrees(), std::size_t{1});
    reader = y.get();
  });
  ASSERT_NE(reader, nullptr);

  // The freeing thread is gone. The batch is released from this thread: one
  // fence, which waited for the pool streams of the thread that parked the
  // free.
  const auto fencesBefore = mr.numFences();
  EXPECT_EQ(mr.flush(), std::size_t{1});
  EXPECT_EQ(mr.numFences(), fencesBefore + 1);
  EXPECT_EQ(mr.numThreadFences(), 1);
  EXPECT_EQ(mr.numUnparkedFrees(), 0);

  // This thread takes the next block of the same size and writes it at once.
  const cuda::stream_ref m = cudfGlobalStreamPool().get_stream();
  auto* next = static_cast<uint8_t*>(mr.allocate(m, kBytes, 256));
  ASSERT_EQ(cudaMemsetAsync(next, 0x22, kBytes, m.get()), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(m.get()), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(reader), cudaSuccess);

  std::vector<uint8_t> host(kBytes);
  ASSERT_EQ(
      cudaMemcpy(host.data(), snapshot, kBytes, cudaMemcpyDeviceToHost),
      cudaSuccess);
  EXPECT_EQ(
      std::count_if(
          host.begin(), host.end(), [](auto x) { return x != 0x11; }),
      0)
      << "the reader on the exited thread's pool stream saw bytes written "
      << "after the parked free";

  mr.deallocate(m, next, kBytes, 256);
  EXPECT_EQ(mr.flush(), std::size_t{1});
  ASSERT_EQ(cudaStreamSynchronize(m.get()), cudaSuccess);
  ASSERT_EQ(cudaFree(snapshot), cudaSuccess);
}

// Patch 115: an allocation the upstream refuses releases the parked frees and
// is tried once more; with nothing parked the refusal stands.
TEST_F(GpuResourcesTest, batchedFenceReleasesParkedFreesForARefusedAllocation) {
  cudaFree(nullptr);
  constexpr std::size_t kBytes = 6 << 20;
  ThrowingDeviceResource device{8 << 20};
  StreamFencedResource mr{
      AnyDeviceResource(device), 64, int64_t{1} << 30};
  const auto streams = cudfGlobalStreamPool().get_streams(1);
  const cuda::stream_ref a = streams[0];

  void* first = mr.allocate(a, kBytes, 256);
  mr.deallocate(a, first, kBytes, 256);
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{1});
  EXPECT_EQ(device.liveBytes(), static_cast<int64_t>(kBytes));

  // 6 MB parked + 6 MB asked for passes the device's 8 MB: the refusal
  // releases the parked buffer and the second attempt is served.
  const auto fencesBefore = mr.numFences();
  void* second = mr.allocate(a, kBytes, 256);
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(mr.numFences(), fencesBefore + 1);
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{0});
  EXPECT_EQ(device.frees(), 1);
  EXPECT_EQ(device.liveBytes(), static_cast<int64_t>(kBytes));

  // Nothing is parked now: the refusal reaches the caller as it was thrown.
  EXPECT_THROW((void)mr.allocate(a, kBytes, 256), rmm::out_of_memory);
  EXPECT_EQ(mr.numFences(), fencesBefore + 1);

  mr.deallocate(a, second, kBytes, 256);
  EXPECT_EQ(mr.flush(), std::size_t{1});
  EXPECT_EQ(device.liveBytes(), 0);
  ASSERT_EQ(cudaStreamSynchronize(a.get()), cudaSuccess);
}

// Patch 115: frees still parked when the resource goes away reach the
// upstream.
TEST_F(GpuResourcesTest, batchedFenceReleasesParkedFreesAtDestruction) {
  cudaFree(nullptr);
  constexpr std::size_t kBytes = 1 << 20;
  ThrowingDeviceResource device{std::size_t{1} << 30};
  const auto streams = cudfGlobalStreamPool().get_streams(1);
  const cuda::stream_ref a = streams[0];
  {
    StreamFencedResource mr{
        AnyDeviceResource(device), 8, int64_t{1} << 30};
    void* first = mr.allocate(a, kBytes, 256);
    void* second = mr.allocate(a, kBytes, 256);
    mr.deallocate(a, first, kBytes, 256);
    mr.deallocate(a, second, kBytes, 256);
    EXPECT_EQ(mr.numPendingFrees(), std::size_t{2});
    EXPECT_EQ(device.frees(), 0);
  }
  EXPECT_EQ(device.frees(), 2);
  EXPECT_EQ(device.liveBytes(), 0);
}

// Patch 115: the parked frees of every live fenced resource are released
// when the idle device memory is released, so that the memory of a query's
// last frees does not stay held through an idle period.
TEST_F(GpuResourcesTest, batchedFenceFlushesParkedFreesWithIdleDeviceMemory) {
  cudaFree(nullptr);
  constexpr std::size_t kBytes = 1 << 20;
  ThrowingDeviceResource device{std::size_t{1} << 30};
  StreamFencedResource mr{AnyDeviceResource(device), 8, int64_t{1} << 30};
  StreamFencedResource other{AnyDeviceResource(device), 8, int64_t{1} << 30};
  const auto streams = cudfGlobalStreamPool().get_streams(1);
  const cuda::stream_ref a = streams[0];
  void* first = mr.allocate(a, kBytes, 256);
  void* second = other.allocate(a, kBytes, 256);
  mr.deallocate(a, first, kBytes, 256);
  other.deallocate(a, second, kBytes, 256);
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{1});
  EXPECT_EQ(other.numPendingFrees(), std::size_t{1});
  EXPECT_EQ(device.frees(), 0);

  releaseIdleDeviceMemoryNow();
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{0});
  EXPECT_EQ(other.numPendingFrees(), std::size_t{0});
  EXPECT_EQ(device.frees(), 2);
  EXPECT_EQ(device.liveBytes(), 0);
  // Nothing parked: nothing to release.
  EXPECT_EQ(StreamFencedResource::flushAll(), std::size_t{0});
  ASSERT_EQ(cudaStreamSynchronize(a.get()), cudaSuccess);
}

// Patch 147: a block freed on a pool stream is handed to the next request of
// its size class on that stream without a call to the wrapped resource, and
// never to a request on another stream; what is cached returns to the wrapped
// resource when the idle device memory is released.
TEST_F(GpuResourcesTest, cachingResourceReusesABlockOnItsStreamOnly) {
  cudaFree(nullptr);
  ThrowingDeviceResource device{std::size_t{1} << 30};
  const auto streams = cudfGlobalStreamPool().get_streams(2);
  const cuda::stream_ref a = streams[0];
  const cuda::stream_ref b = streams[1];
  ASSERT_NE(a.get(), b.get());
  // The lists are for streams that live as long as the process, as a
  // thread's pool streams do; in the worker ensureThreadStreamPool() declares
  // them.
  DeviceAllocationCache::addCacheableStream(a.get());
  DeviceAllocationCache::addCacheableStream(b.get());
  CachingDeviceResource mr{
      AnyDeviceResource(device), DeviceAllocationCache::Options{}};

  // The wrapped resource is asked for the class size, 1 MiB here.
  constexpr std::size_t kBytes = 1 << 20;
  void* first = mr.allocate(a, kBytes - 100, 256);
  EXPECT_TRUE(device.handedOut(first));
  EXPECT_EQ(device.allocations(), 1);
  EXPECT_EQ(device.liveBytes(), static_cast<int64_t>(kBytes));
  ASSERT_EQ(cudaMemsetAsync(first, 0x11, kBytes, a.get()), cudaSuccess);

  mr.deallocate(a, first, kBytes - 100, 256);
  EXPECT_EQ(device.frees(), 0);
  EXPECT_EQ(mr.cache().cachedBytes(), static_cast<int64_t>(kBytes));

  // Stream B does not get the block.
  void* onB = mr.allocate(b, kBytes, 256);
  EXPECT_NE(onB, first);
  EXPECT_EQ(device.allocations(), 2);

  // Stream A does, behind the fill it queued before the free.
  void* second = mr.allocate(a, kBytes, 256);
  EXPECT_EQ(second, first);
  EXPECT_EQ(device.allocations(), 2);
  ASSERT_EQ(cudaMemsetAsync(second, 0x22, kBytes, a.get()), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(a.get()), cudaSuccess);
  std::vector<uint8_t> host(kBytes);
  ASSERT_EQ(
      cudaMemcpy(host.data(), second, kBytes, cudaMemcpyDeviceToHost),
      cudaSuccess);
  EXPECT_EQ(
      std::count_if(
          host.begin(), host.end(), [](auto byte) { return byte != 0x22; }),
      0);

  mr.deallocate(a, second, kBytes, 256);
  mr.deallocate(b, onB, kBytes, 256);
  EXPECT_EQ(device.frees(), 0);
  EXPECT_EQ(mr.cache().cachedBytes(), static_cast<int64_t>(2 * kBytes));

  releaseIdleDeviceMemoryNow();
  EXPECT_EQ(device.frees(), 2);
  EXPECT_EQ(device.liveBytes(), 0);
  EXPECT_EQ(mr.cache().cachedBytes(), 0);
  const auto counts = mr.cache().counters();
  EXPECT_EQ(counts.hits, 1);
  EXPECT_EQ(counts.misses, 2);
  EXPECT_EQ(counts.flushedBlocks, 2);
  ASSERT_EQ(cudaStreamSynchronize(b.get()), cudaSuccess);
}

// Patch 147: an allocation the wrapped resource refuses returns the cached
// blocks to it and is tried once more. With nothing cached the refusal
// reaches the caller as the resource threw it, which is what the failover and
// the retries above the cache act on, and the cache keeps nothing for a while
// after it.
TEST_F(GpuResourcesTest, cachingResourceFlushesForARefusedAllocation) {
  cudaFree(nullptr);
  constexpr std::size_t kBytes = 3 << 20;
  ThrowingDeviceResource device{4 << 20};
  const auto streams = cudfGlobalStreamPool().get_streams(2);
  const cuda::stream_ref a = streams[0];
  const cuda::stream_ref b = streams[1];
  DeviceAllocationCache::addCacheableStream(a.get());
  DeviceAllocationCache::addCacheableStream(b.get());
  CachingDeviceResource mr{
      AnyDeviceResource(device), DeviceAllocationCache::Options{}};

  void* first = mr.allocate(a, kBytes, 256);
  mr.deallocate(a, first, kBytes, 256);
  EXPECT_EQ(device.frees(), 0);
  EXPECT_EQ(device.liveBytes(), static_cast<int64_t>(kBytes));

  // 3 MiB cached for stream A + 3 MiB asked for on stream B pass the
  // device's 4 MiB: the refusal returns the cached block and the second
  // attempt is served.
  void* second = mr.allocate(b, kBytes, 256);
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(device.frees(), 1);
  EXPECT_EQ(device.liveBytes(), static_cast<int64_t>(kBytes));
  EXPECT_EQ(mr.cache().counters().refusals, 1);
  EXPECT_EQ(mr.cache().cachedBytes(), 0);

  // Nothing is cached now: the refusal reaches the caller as it was thrown.
  EXPECT_THROW((void)mr.allocate(a, kBytes, 256), rmm::out_of_memory);

  // The device was short of memory a moment ago: this free is not kept.
  mr.deallocate(b, second, kBytes, 256);
  EXPECT_EQ(device.frees(), 2);
  EXPECT_EQ(device.liveBytes(), 0);
  EXPECT_EQ(mr.cache().counters().backoffFrees, 1);
  ASSERT_EQ(cudaStreamSynchronize(a.get()), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(b.get()), cudaSuccess);
}

// Patch 147: a thread that takes no allocation retries (the UCX communicator
// thread, which must keep progressing) does not return the cached blocks for
// a refused allocation either, a driver call each: the refusal reaches the
// caller at once and the next tick of the caches' thread flushes.
TEST_F(GpuResourcesTest, cachingResourceLeavesTheFlushToTheTickWithoutRetries) {
  cudaFree(nullptr);
  constexpr std::size_t kBytes = 3 << 20;
  ThrowingDeviceResource device{4 << 20};
  const auto streams = cudfGlobalStreamPool().get_streams(2);
  const cuda::stream_ref a = streams[0];
  const cuda::stream_ref b = streams[1];
  DeviceAllocationCache::addCacheableStream(a.get());
  DeviceAllocationCache::addCacheableStream(b.get());
  CachingDeviceResource mr{
      AnyDeviceResource(device), DeviceAllocationCache::Options{}};

  void* first = mr.allocate(a, kBytes, 256);
  mr.deallocate(a, first, kBytes, 256);
  EXPECT_EQ(mr.cache().cachedBytes(), static_cast<int64_t>(kBytes));

  setDeviceAllocationRetryEnabledForThread(false);
  SCOPE_EXIT {
    setDeviceAllocationRetryEnabledForThread(true);
  };
  EXPECT_THROW((void)mr.allocate(b, kBytes, 256), rmm::out_of_memory);
  EXPECT_EQ(device.frees(), 0);
  EXPECT_EQ(mr.cache().cachedBytes(), static_cast<int64_t>(kBytes));

  // What the caches' thread does on its tick.
  DeviceAllocationCache::trimIdleAll(std::nullopt);
  EXPECT_EQ(device.frees(), 1);
  EXPECT_EQ(mr.cache().cachedBytes(), 0);
  void* second = mr.allocate(b, kBytes, 256);
  mr.deallocate(b, second, kBytes, 256);
  EXPECT_EQ(device.liveBytes(), 0);
  ASSERT_EQ(cudaStreamSynchronize(a.get()), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(b.get()), cudaSuccess);
}

// Patch 127: a buffer that an operator call allocates and frees on its
// stream inside a scope goes straight upstream, on its own stream, with no
// fence: nothing is parked and no event is recorded. The same frees without
// a scope are parked as Patch 115 parks them; track-only counts the same
// frees and fences them; per-free mode (Patch 97) honours the scope too.
TEST_F(GpuResourcesTest, sameStreamScopeFreesInScopeTemporariesWithoutAFence) {
  cudaFree(nullptr);
  StreamFencedResource::setScopeOptions(StreamFencedResource::ScopeOptions{});
  ThrowingDeviceResource device{std::size_t{1} << 30};
  constexpr std::size_t kBytes = 1 << 20;
  StreamFencedResource mr{AnyDeviceResource(device), 64, int64_t{1} << 30};
  const cuda::stream_ref a = cudfGlobalStreamPool().get_stream();
  const auto before = StreamFencedResource::processScopeCounters();
  const auto fencesBefore = mr.numFences();
  EXPECT_FALSE(StreamFencedResource::sameStreamScopeOpen());
  {
    StreamFencedResource::SameStreamScope scope(
        a, StreamFencedResource::ScopeOperator::kFilterProject);
    EXPECT_TRUE(StreamFencedResource::sameStreamScopeOpen());
    for (int i = 0; i < 10; ++i) {
      void* ptr = mr.allocate(a, kBytes, 256);
      mr.deallocate(a, ptr, kBytes, 256);
      EXPECT_EQ(device.frees(), i + 1);
    }
  }
  EXPECT_FALSE(StreamFencedResource::sameStreamScopeOpen());
  EXPECT_EQ(device.frees(), 10);
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{0});
  EXPECT_EQ(mr.numFences(), fencesBefore);
  EXPECT_EQ(mr.numDeferredFrees(), 0);
  auto delta = StreamFencedResource::processScopeCounters() - before;
  EXPECT_EQ(delta.sameStreamFrees, 10);
  EXPECT_EQ(delta.scopedAllocations, 10);
  EXPECT_EQ(delta.escapedAllocations, 0);
  EXPECT_EQ(delta.unwindFencedFrees, 0);
  EXPECT_EQ(delta.scopeStreamMismatch, 0);

  // Without a scope the same frees are parked until the batch is full or
  // flushed.
  for (int i = 0; i < 10; ++i) {
    void* ptr = mr.allocate(a, kBytes, 256);
    mr.deallocate(a, ptr, kBytes, 256);
  }
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{10});
  EXPECT_EQ(mr.numDeferredFrees(), 10);
  EXPECT_EQ(device.frees(), 10);
  EXPECT_EQ(mr.flush(), std::size_t{10});
  EXPECT_EQ(device.frees(), 20);
  delta = StreamFencedResource::processScopeCounters() - before;
  EXPECT_EQ(delta.sameStreamFrees, 10);
  EXPECT_EQ(delta.scopedAllocations, 10);

  // Track-only: the frees are classified and counted, and fenced.
  auto options = StreamFencedResource::scopeOptions();
  options.trackOnly = true;
  StreamFencedResource::setScopeOptions(options);
  {
    StreamFencedResource::SameStreamScope scope(
        a, StreamFencedResource::ScopeOperator::kFilterProject);
    for (int i = 0; i < 3; ++i) {
      void* ptr = mr.allocate(a, kBytes, 256);
      mr.deallocate(a, ptr, kBytes, 256);
    }
  }
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{3});
  EXPECT_EQ(device.frees(), 20);
  delta = StreamFencedResource::processScopeCounters() - before;
  EXPECT_EQ(delta.sameStreamFrees, 13);
  EXPECT_EQ(mr.flush(), std::size_t{3});
  EXPECT_EQ(device.frees(), 23);
  options.trackOnly = false;
  StreamFencedResource::setScopeOptions(options);

  // Per-free mode honours the scope as well: no fence for an in-scope
  // temporary, one for every other free.
  StreamFencedResource perFree{AnyDeviceResource(device)};
  {
    StreamFencedResource::SameStreamScope scope(
        a, StreamFencedResource::ScopeOperator::kFilterProject);
    void* ptr = perFree.allocate(a, kBytes, 256);
    perFree.deallocate(a, ptr, kBytes, 256);
  }
  EXPECT_EQ(device.frees(), 24);
  EXPECT_EQ(perFree.numFences(), 0);
  void* fenced = perFree.allocate(a, kBytes, 256);
  perFree.deallocate(a, fenced, kBytes, 256);
  EXPECT_EQ(perFree.numFences(), 1);
  EXPECT_EQ(device.frees(), 25);
  EXPECT_EQ(device.liveBytes(), 0);
  ASSERT_EQ(cudaStreamSynchronize(a.get()), cudaSuccess);
}

// Patch 127: a buffer that outlives its scope is fenced when it is freed
// later (R4), even inside a later scope on the same stream, as the next
// operator call frees the previous call's output; a buffer allocated before
// the scope is fenced when the scoped call frees it (R9), so a reader on
// another pool stream of the thread never sees the block reused; a buffer
// allocated, written, read and freed inside the scope on its stream is
// covered by that stream's order alone.
TEST_F(GpuResourcesTest, sameStreamScopeFencesEscapedBuffers) {
  cudaFree(nullptr);
  CudfConfig::getInstance().streamPoolPregrowEnabled = true;
  ASSERT_TRUE(ensureThreadStreamPool());
  StreamFencedResource::setScopeOptions(StreamFencedResource::ScopeOptions{});
  const auto streams = cudfGlobalStreamPool().get_streams(2);
  const cuda::stream_ref a = streams[0];
  const cuda::stream_ref b = streams[1];
  ASSERT_NE(a.get(), b.get());
  constexpr std::size_t kBytes = 4 << 20;
  constexpr std::size_t kSmallBytes = 4 << 10;
  using Scope = StreamFencedResource::SameStreamScope;
  constexpr auto kOp = StreamFencedResource::ScopeOperator::kFilterProject;

  // The counts: an escaped buffer is parked when it is freed.
  {
    ThrowingDeviceResource device{std::size_t{1} << 30};
    StreamFencedResource mr{AnyDeviceResource(device), 64, int64_t{1} << 30};
    const auto before = StreamFencedResource::processScopeCounters();
    void* escaped = nullptr;
    {
      Scope scope(a, kOp);
      escaped = mr.allocate(a, kSmallBytes, 256);
    }
    auto delta = StreamFencedResource::processScopeCounters() - before;
    EXPECT_EQ(delta.scopedAllocations, 1);
    EXPECT_EQ(delta.escapedAllocations, 1);
    {
      Scope scope(a, kOp);
      mr.deallocate(a, escaped, kSmallBytes, 256);
    }
    EXPECT_EQ(mr.numPendingFrees(), std::size_t{1});
    EXPECT_EQ(device.frees(), 0);
    delta = StreamFencedResource::processScopeCounters() - before;
    EXPECT_EQ(delta.sameStreamFrees, 0);
    EXPECT_EQ(mr.flush(), std::size_t{1});
    EXPECT_EQ(device.frees(), 1);
  }

  // The data, as in batchedFenceOrdersParkedFreesBehindReaders: a buffer
  // allocated before the scope and freed inside it, read late on B.
  StreamFencedResource mr{
      cuda::mr::any_resource<cuda::mr::device_accessible>(
          rmm::mr::cuda_async_memory_resource{}),
      2,
      int64_t{1} << 30};
  auto* buffer = static_cast<uint8_t*>(mr.allocate(a, kBytes, 256));
  ASSERT_EQ(cudaMemsetAsync(buffer, 0x11, kBytes, a.get()), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(a.get()), cudaSuccess);
  uint8_t* snapshot = nullptr;
  ASSERT_EQ(cudaMalloc(&snapshot, kBytes), cudaSuccess);
  ASSERT_EQ(
      cudaLaunchHostFunc(b.get(), holdStreamForFence, nullptr), cudaSuccess);
  ASSERT_EQ(
      cudaMemcpyAsync(
          snapshot, buffer, kBytes, cudaMemcpyDeviceToDevice, b.get()),
      cudaSuccess);
  const auto fencesBefore = mr.numFences();
  void* other = nullptr;
  {
    Scope scope(a, kOp);
    // Allocated outside the scope: parked, not exempt.
    mr.deallocate(a, buffer, kBytes, 256);
    EXPECT_EQ(mr.numFences(), fencesBefore);
    EXPECT_EQ(mr.numPendingFrees(), std::size_t{1});
    // An in-scope temporary: freed at once on A, the batch unchanged.
    void* temporary = mr.allocate(a, kSmallBytes, 256);
    mr.deallocate(a, temporary, kSmallBytes, 256);
    EXPECT_EQ(mr.numPendingFrees(), std::size_t{1});
    // Escapes the scope.
    other = mr.allocate(a, kSmallBytes, 256);
  }
  // The escaped buffer's free fills the batch: one fence, both parked frees
  // released behind the reader on B among this thread's pool streams.
  mr.deallocate(a, other, kSmallBytes, 256);
  EXPECT_EQ(mr.numFences(), fencesBefore + 1);
  EXPECT_EQ(mr.numThreadFences(), 1);
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{0});
  auto* next = static_cast<uint8_t*>(mr.allocate(a, kBytes, 256));
  ASSERT_EQ(cudaMemsetAsync(next, 0x22, kBytes, a.get()), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(a.get()), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(b.get()), cudaSuccess);
  EXPECT_EQ(bytesNotEqualTo(snapshot, kBytes, 0x11, a), 0)
      << "the reader on stream B saw bytes written after the fenced free"
      << (next == buffer ? " (the block was reused)" : "");
  mr.deallocate(a, next, kBytes, 256);
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{1});

  // Allocated, written, read and freed inside the scope on A: exempt, and
  // the late reader on A (in A's order) sees the data whole.
  {
    Scope scope(a, kOp);
    auto* temporary = static_cast<uint8_t*>(mr.allocate(a, kBytes, 256));
    ASSERT_EQ(cudaMemsetAsync(temporary, 0x33, kBytes, a.get()), cudaSuccess);
    ASSERT_EQ(
        cudaLaunchHostFunc(a.get(), holdStreamForFence, nullptr), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpyAsync(
            snapshot, temporary, kBytes, cudaMemcpyDeviceToDevice, a.get()),
        cudaSuccess);
    mr.deallocate(a, temporary, kBytes, 256);
    EXPECT_EQ(mr.numPendingFrees(), std::size_t{1});
    auto* reused = static_cast<uint8_t*>(mr.allocate(a, kBytes, 256));
    ASSERT_EQ(cudaMemsetAsync(reused, 0x44, kBytes, a.get()), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(a.get()), cudaSuccess);
    EXPECT_EQ(bytesNotEqualTo(snapshot, kBytes, 0x33, a), 0)
        << "the reader on stream A saw bytes written after the exempt free"
        << (reused == temporary ? " (the block was reused)" : "");
    mr.deallocate(a, reused, kBytes, 256);
    EXPECT_EQ(mr.numPendingFrees(), std::size_t{1});
  }
  EXPECT_EQ(mr.flush(), std::size_t{1});
  ASSERT_EQ(cudaStreamSynchronize(a.get()), cudaSuccess);
  ASSERT_EQ(cudaFree(snapshot), cudaSuccess);
}

// Patch 127 (R3, R9): inside a scope on A, a buffer of another stream is
// never tracked; a tracked buffer freed on another stream is fenced and
// counted (and erased, so a later free of the address is handled afresh); a
// tracked buffer freed while an exception propagates is fenced and counted,
// with no CUDA error; a buffer of the legacy default stream is fenced; and
// the exempt path still works after all of that.
TEST_F(GpuResourcesTest, sameStreamScopeFencesOtherStreamsAndUnwinding) {
  cudaFree(nullptr);
  StreamFencedResource::setScopeOptions(StreamFencedResource::ScopeOptions{});
  ThrowingDeviceResource device{std::size_t{1} << 30};
  constexpr std::size_t kBytes = 1 << 20;
  StreamFencedResource mr{AnyDeviceResource(device), 64, int64_t{1} << 30};
  const auto streams = cudfGlobalStreamPool().get_streams(2);
  const cuda::stream_ref a = streams[0];
  const cuda::stream_ref b = streams[1];
  ASSERT_NE(a.get(), b.get());
  const auto before = StreamFencedResource::processScopeCounters();
  {
    StreamFencedResource::SameStreamScope scope(
        a, StreamFencedResource::ScopeOperator::kFilterProject);
    // Allocated and freed on B: not tracked, parked.
    void* onB = mr.allocate(b, kBytes, 256);
    EXPECT_EQ(
        (StreamFencedResource::processScopeCounters() - before)
            .scopedAllocations,
        0);
    mr.deallocate(b, onB, kBytes, 256);
    EXPECT_EQ(mr.numPendingFrees(), std::size_t{1});
    // Allocated on A, freed on B: tracked, a mismatch, parked.
    void* crossed = mr.allocate(a, kBytes, 256);
    mr.deallocate(b, crossed, kBytes, 256);
    EXPECT_EQ(mr.numPendingFrees(), std::size_t{2});
    auto delta = StreamFencedResource::processScopeCounters() - before;
    EXPECT_EQ(delta.scopedAllocations, 1);
    EXPECT_EQ(delta.scopeStreamMismatch, 1);
    EXPECT_EQ(delta.sameStreamFrees, 0);
    // A local destroyed while an exception propagates out of the call:
    // fenced.
    try {
      ScopedBlock local(mr, a, kBytes);
      throw std::runtime_error("the operator call fails");
    } catch (const std::runtime_error&) {
    }
    EXPECT_EQ(mr.numPendingFrees(), std::size_t{3});
    delta = StreamFencedResource::processScopeCounters() - before;
    EXPECT_EQ(delta.unwindFencedFrees, 1);
    EXPECT_EQ(delta.sameStreamFrees, 0);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    // Allocated and freed on the legacy default stream inside the scope:
    // parked.
    const cuda::stream_ref legacy{cudaStream_t{cudaStreamLegacy}};
    void* onDefault = mr.allocate(legacy, kBytes, 256);
    mr.deallocate(legacy, onDefault, kBytes, 256);
    EXPECT_EQ(mr.numPendingFrees(), std::size_t{4});
    // The exempt path after all that.
    void* temporary = mr.allocate(a, kBytes, 256);
    mr.deallocate(a, temporary, kBytes, 256);
    EXPECT_EQ(mr.numPendingFrees(), std::size_t{4});
    delta = StreamFencedResource::processScopeCounters() - before;
    EXPECT_EQ(delta.sameStreamFrees, 1);
    EXPECT_EQ(delta.escapedAllocations, 0);
  }
  EXPECT_EQ(mr.flush(), std::size_t{4});
  EXPECT_EQ(device.frees(), 5);
  EXPECT_EQ(device.liveBytes(), 0);
  const auto delta = StreamFencedResource::processScopeCounters() - before;
  EXPECT_EQ(delta.escapedAllocations, 0);
  ASSERT_EQ(cudaStreamSynchronize(a.get()), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(b.get()), cudaSuccess);
}

// Patch 127 (R6): the set of tracked buffers belongs to the thread. A buffer
// another thread allocated inside its own open scope on the same stream is
// not in this thread's set: freed here, inside a scope on that stream, it is
// parked; the other thread's scope counts it as escaped when it ends.
TEST_F(GpuResourcesTest, sameStreamScopeIsPerThread) {
  cudaFree(nullptr);
  StreamFencedResource::setScopeOptions(StreamFencedResource::ScopeOptions{});
  ThrowingDeviceResource device{std::size_t{1} << 30};
  constexpr std::size_t kBytes = 1 << 20;
  StreamFencedResource mr{AnyDeviceResource(device), 64, int64_t{1} << 30};
  const cuda::stream_ref a = cudfGlobalStreamPool().get_stream();
  const auto before = StreamFencedResource::processScopeCounters();

  std::promise<void*> allocated;
  std::promise<void> freed;
  auto freedFuture = freed.get_future();
  std::thread producer([&] {
    (void)cudaSetDevice(0);
    (void)cudaFree(nullptr);
    StreamFencedResource::SameStreamScope scope(
        a, StreamFencedResource::ScopeOperator::kFilterProject);
    allocated.set_value(mr.allocate(a, kBytes, 256));
    // The scope stays open until the main thread has freed the buffer.
    freedFuture.wait();
  });
  void* ptr = allocated.get_future().get();
  {
    StreamFencedResource::SameStreamScope scope(
        a, StreamFencedResource::ScopeOperator::kFilterProject);
    mr.deallocate(a, ptr, kBytes, 256);
  }
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{1});
  EXPECT_EQ(device.frees(), 0);
  freed.set_value();
  producer.join();
  const auto delta = StreamFencedResource::processScopeCounters() - before;
  EXPECT_EQ(delta.scopedAllocations, 1);
  EXPECT_EQ(delta.sameStreamFrees, 0);
  EXPECT_EQ(delta.escapedAllocations, 1);
  EXPECT_EQ(mr.flush(), std::size_t{1});
  EXPECT_EQ(device.frees(), 1);
  ASSERT_EQ(cudaStreamSynchronize(a.get()), cudaSuccess);
}

// Patch 127 (R5, R7, R8): a scope nested on the same stream keeps exempting;
// a scope nested on another stream suspends the tracking and the exemptions
// until it ends (the frees it fences meanwhile are counted), and so does one
// nested on a default stream or for an unlisted operator; on their own the
// switch, the operator list and a default stream make a scope a no-op (the
// default streams counted as inert).
TEST_F(GpuResourcesTest, sameStreamScopeNestingDisabledAndInert) {
  cudaFree(nullptr);
  StreamFencedResource::setScopeOptions(StreamFencedResource::ScopeOptions{});
  ThrowingDeviceResource device{std::size_t{1} << 30};
  constexpr std::size_t kBytes = 1 << 20;
  StreamFencedResource mr{AnyDeviceResource(device), 64, int64_t{1} << 30};
  const auto streams = cudfGlobalStreamPool().get_streams(2);
  const cuda::stream_ref a = streams[0];
  const cuda::stream_ref b = streams[1];
  ASSERT_NE(a.get(), b.get());
  using Scope = StreamFencedResource::SameStreamScope;
  constexpr auto kFilterProject =
      StreamFencedResource::ScopeOperator::kFilterProject;
  constexpr auto kTableScan = StreamFencedResource::ScopeOperator::kTableScan;
  const auto before = StreamFencedResource::processScopeCounters();

  // Nested on the same stream: still exempt, the outer scope's buffer too.
  {
    Scope outer(a, kFilterProject);
    void* outerBuffer = mr.allocate(a, kBytes, 256);
    {
      Scope inner(a, kFilterProject);
      EXPECT_TRUE(StreamFencedResource::sameStreamScopeOpen());
      mr.deallocate(a, outerBuffer, kBytes, 256);
      void* innerBuffer = mr.allocate(a, kBytes, 256);
      mr.deallocate(a, innerBuffer, kBytes, 256);
    }
    EXPECT_TRUE(StreamFencedResource::sameStreamScopeOpen());
    void* after = mr.allocate(a, kBytes, 256);
    mr.deallocate(a, after, kBytes, 256);
  }
  EXPECT_EQ(device.frees(), 3);
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{0});

  // Nested on another stream: suspended until it ends.
  {
    Scope outer(a, kFilterProject);
    void* tracked = mr.allocate(a, kBytes, 256);
    {
      Scope inner(b, kFilterProject);
      EXPECT_FALSE(StreamFencedResource::sameStreamScopeOpen());
      void* untracked = mr.allocate(a, kBytes, 256);
      mr.deallocate(a, tracked, kBytes, 256); // erased, fenced
      mr.deallocate(a, untracked, kBytes, 256); // never tracked, fenced
      EXPECT_EQ(mr.numPendingFrees(), std::size_t{2});
    }
    EXPECT_TRUE(StreamFencedResource::sameStreamScopeOpen());
    void* resumed = mr.allocate(a, kBytes, 256);
    mr.deallocate(a, resumed, kBytes, 256);
    EXPECT_EQ(mr.numPendingFrees(), std::size_t{2});
  }
  EXPECT_EQ(device.frees(), 4);
  auto delta = StreamFencedResource::processScopeCounters() - before;
  EXPECT_EQ(delta.sameStreamFrees, 4);
  EXPECT_EQ(delta.scopedAllocations, 5);
  EXPECT_EQ(delta.escapedAllocations, 0);
  EXPECT_EQ(delta.suspendedFencedFrees, 1);
  EXPECT_EQ(mr.flush(), std::size_t{2});
  EXPECT_EQ(device.frees(), 6);

  // Switched off: a no-op.
  auto options = StreamFencedResource::scopeOptions();
  options.enabled = false;
  StreamFencedResource::setScopeOptions(options);
  {
    Scope scope(a, kFilterProject);
    EXPECT_FALSE(StreamFencedResource::sameStreamScopeOpen());
    void* ptr = mr.allocate(a, kBytes, 256);
    mr.deallocate(a, ptr, kBytes, 256);
    EXPECT_EQ(mr.numPendingFrees(), std::size_t{1});
  }
  // An operator left out of the list: a no-op too; a listed one is not.
  options.enabled = true;
  options.operators = StreamFencedResource::scopeOperatorBit(kTableScan);
  StreamFencedResource::setScopeOptions(options);
  {
    Scope scope(a, kFilterProject);
    EXPECT_FALSE(StreamFencedResource::sameStreamScopeOpen());
    void* ptr = mr.allocate(a, kBytes, 256);
    mr.deallocate(a, ptr, kBytes, 256);
    EXPECT_EQ(mr.numPendingFrees(), std::size_t{2});
  }
  {
    Scope scope(a, kTableScan);
    EXPECT_TRUE(StreamFencedResource::sameStreamScopeOpen());
    void* ptr = mr.allocate(a, kBytes, 256);
    mr.deallocate(a, ptr, kBytes, 256);
    EXPECT_EQ(mr.numPendingFrees(), std::size_t{2});
  }
  StreamFencedResource::setScopeOptions(StreamFencedResource::ScopeOptions{});

  // The legacy default stream, either handle, and the per-thread default
  // stream: inert, counted.
  for (const cudaStream_t handle :
       {cudaStream_t{cudaStreamLegacy},
        cudaStream_t{cudaStreamPerThread},
        cudaStream_t{nullptr}}) {
    Scope scope(cuda::stream_ref{handle}, kFilterProject);
    EXPECT_FALSE(StreamFencedResource::sameStreamScopeOpen());
    void* ptr = mr.allocate(a, kBytes, 256);
    mr.deallocate(a, ptr, kBytes, 256);
  }
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{5});
  delta = StreamFencedResource::processScopeCounters() - before;
  EXPECT_EQ(delta.inertScopes, 3);
  EXPECT_EQ(delta.sameStreamFrees, 5);
  EXPECT_EQ(delta.scopedAllocations, 6);

  // Nested inside an open scope, a scope on a default stream (inert on its
  // own) or for an operator the list leaves out (a no-op on its own) suspends
  // the open scope: its tracked buffer freed on 'a' meanwhile is fenced and
  // counted, and the exemption resumes when the inner scope ends.
  {
    Scope outer(a, kFilterProject);
    void* tracked = mr.allocate(a, kBytes, 256);
    {
      Scope inner(
          cuda::stream_ref{cudaStream_t{cudaStreamLegacy}}, kFilterProject);
      EXPECT_FALSE(StreamFencedResource::sameStreamScopeOpen());
      mr.deallocate(a, tracked, kBytes, 256); // erased, fenced
      EXPECT_EQ(mr.numPendingFrees(), std::size_t{6});
    }
    EXPECT_TRUE(StreamFencedResource::sameStreamScopeOpen());
    void* trackedToo = mr.allocate(a, kBytes, 256);
    {
      Scope inner(b, kTableScan); // not in the default list
      EXPECT_FALSE(StreamFencedResource::sameStreamScopeOpen());
      mr.deallocate(a, trackedToo, kBytes, 256); // erased, fenced
      EXPECT_EQ(mr.numPendingFrees(), std::size_t{7});
    }
    EXPECT_TRUE(StreamFencedResource::sameStreamScopeOpen());
    void* resumed = mr.allocate(a, kBytes, 256);
    mr.deallocate(a, resumed, kBytes, 256);
    EXPECT_EQ(mr.numPendingFrees(), std::size_t{7});
  }
  delta = StreamFencedResource::processScopeCounters() - before;
  EXPECT_EQ(delta.inertScopes, 4);
  EXPECT_EQ(delta.sameStreamFrees, 6);
  EXPECT_EQ(delta.scopedAllocations, 9);
  EXPECT_EQ(delta.suspendedFencedFrees, 3);
  EXPECT_EQ(delta.escapedAllocations, 0);
  EXPECT_EQ(mr.flush(), std::size_t{7});
  EXPECT_EQ(device.liveBytes(), 0);
  ASSERT_EQ(cudaStreamSynchronize(a.get()), cudaSuccess);
}

// Patch 127 (the class of the first build of Patch 115): an exempt free is a
// stream-ordered free on the buffer's own stream, so a late reader queued on
// that stream before the free, here a stream outside any pool, never sees
// the block reused.
TEST_F(GpuResourcesTest, sameStreamScopeKeepsOwnStreamOrder) {
  cudaFree(nullptr);
  StreamFencedResource::setScopeOptions(StreamFencedResource::ScopeOptions{});
  cudaStream_t raw = nullptr;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&raw, cudaStreamNonBlocking), cudaSuccess);
  const cuda::stream_ref s{raw};
  constexpr std::size_t kBytes = 4 << 20;
  {
    StreamFencedResource mr{
        cuda::mr::any_resource<cuda::mr::device_accessible>(
            rmm::mr::cuda_async_memory_resource{}),
        2,
        int64_t{1} << 30};
    uint8_t* snapshot = nullptr;
    ASSERT_EQ(cudaMalloc(&snapshot, kBytes), cudaSuccess);
    const auto before = StreamFencedResource::processScopeCounters();
    const auto fencesBefore = mr.numFences();
    {
      StreamFencedResource::SameStreamScope scope(
          s, StreamFencedResource::ScopeOperator::kFilterProject);
      auto* buffer = static_cast<uint8_t*>(mr.allocate(s, kBytes, 256));
      ASSERT_EQ(cudaMemsetAsync(buffer, 0x11, kBytes, s.get()), cudaSuccess);
      // A late reader on S: a host function holds S, then the copy runs,
      // then (in S's order) the exempt free and the reuse.
      ASSERT_EQ(
          cudaLaunchHostFunc(s.get(), holdStreamForFence, nullptr),
          cudaSuccess);
      ASSERT_EQ(
          cudaMemcpyAsync(
              snapshot, buffer, kBytes, cudaMemcpyDeviceToDevice, s.get()),
          cudaSuccess);
      mr.deallocate(s, buffer, kBytes, 256);
      EXPECT_EQ(mr.numFences(), fencesBefore);
      EXPECT_EQ(mr.numPendingFrees(), std::size_t{0});
      auto* next = static_cast<uint8_t*>(mr.allocate(s, kBytes, 256));
      ASSERT_EQ(cudaMemsetAsync(next, 0x22, kBytes, s.get()), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(s.get()), cudaSuccess);
      EXPECT_EQ(bytesNotEqualTo(snapshot, kBytes, 0x11, s), 0)
          << "the reader on stream S saw bytes written after the exempt free"
          << (next == buffer ? " (the block was reused)" : "");
      mr.deallocate(s, next, kBytes, 256);
    }
    const auto delta = StreamFencedResource::processScopeCounters() - before;
    EXPECT_EQ(delta.sameStreamFrees, 2);
    EXPECT_EQ(mr.numPendingFrees(), std::size_t{0});
    ASSERT_EQ(cudaStreamSynchronize(s.get()), cudaSuccess);
    ASSERT_EQ(cudaFree(snapshot), cudaSuccess);
  }
  ASSERT_EQ(cudaStreamDestroy(raw), cudaSuccess);
}

// Patch 127 (R10): a free of the batch bytes or more is released on its own,
// behind its own stream's event and the freeing thread's pool streams, and
// leaves the frees parked by another thread to the count cap, which releases
// them with both threads' fences; with the knob off it takes them with it,
// as Patch 115 did.
TEST_F(GpuResourcesTest, largeFreeIsReleasedAlone) {
  cudaFree(nullptr);
  CudfConfig::getInstance().streamPoolPregrowEnabled = true;
  ASSERT_TRUE(ensureThreadStreamPool());
  StreamFencedResource::setScopeOptions(StreamFencedResource::ScopeOptions{});
  ThrowingDeviceResource device{std::size_t{1} << 30};
  constexpr std::size_t kSmallBytes = 256 << 10;
  constexpr std::size_t kBatchBytes = 64 << 20;
  constexpr int32_t kBatchCount = 8;
  StreamFencedResource mr{
      AnyDeviceResource(device),
      kBatchCount,
      static_cast<int64_t>(kBatchBytes)};
  const cuda::stream_ref a = cudfGlobalStreamPool().get_stream();
  const auto before = StreamFencedResource::processScopeCounters();

  // Two small frees of another registered thread are parked.
  onFreshThread([&] {
    ASSERT_TRUE(ensureThreadStreamPool());
    const cuda::stream_ref x = cudfGlobalStreamPool().get_stream();
    for (int i = 0; i < 2; ++i) {
      void* small = mr.allocate(x, kSmallBytes, 256);
      mr.deallocate(x, small, kSmallBytes, 256);
    }
  });
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{2});

  // The large free goes alone: one fence over this thread's streams only,
  // the two parked frees untouched.
  const auto fencesBefore = mr.numFences();
  const auto threadFencesBefore = mr.numThreadFences();
  void* large = mr.allocate(a, kBatchBytes, 256);
  mr.deallocate(a, large, kBatchBytes, 256);
  EXPECT_EQ(mr.numFences(), fencesBefore + 1);
  EXPECT_EQ(mr.numThreadFences(), threadFencesBefore + 1);
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{2});
  EXPECT_EQ(device.frees(), 1);
  EXPECT_EQ(
      (StreamFencedResource::processScopeCounters() - before)
          .largeFreesReleasedAlone,
      1);

  // The count cap releases the parked frees with the fences of both threads.
  for (int32_t i = 0; i < kBatchCount - 2; ++i) {
    void* small = mr.allocate(a, kSmallBytes, 256);
    mr.deallocate(a, small, kSmallBytes, 256);
  }
  EXPECT_EQ(mr.numFences(), fencesBefore + 2);
  EXPECT_EQ(mr.numThreadFences(), threadFencesBefore + 3);
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{0});
  EXPECT_EQ(device.frees(), 1 + kBatchCount);

  // Knob off: the large free takes what is parked with it.
  auto options = StreamFencedResource::scopeOptions();
  options.largeFreeAlone = false;
  StreamFencedResource::setScopeOptions(options);
  void* small = mr.allocate(a, kSmallBytes, 256);
  mr.deallocate(a, small, kSmallBytes, 256);
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{1});
  large = mr.allocate(a, kBatchBytes, 256);
  mr.deallocate(a, large, kBatchBytes, 256);
  EXPECT_EQ(mr.numFences(), fencesBefore + 3);
  EXPECT_EQ(mr.numPendingFrees(), std::size_t{0});
  EXPECT_EQ(device.frees(), 3 + kBatchCount);
  EXPECT_EQ(
      (StreamFencedResource::processScopeCounters() - before)
          .largeFreesReleasedAlone,
      1);
  EXPECT_EQ(device.liveBytes(), 0);
  ASSERT_EQ(cudaStreamSynchronize(a.get()), cudaSuccess);
}

// Patch 127: eight threads race allocations, writes, hand-offs and frees
// under the scoped fence over a resource that poisons every buffer it frees,
// on the freeing stream, right before the free, so a reader that a free
// overtook reads 0xDD. (i) a temporary allocated, written, read and freed
// inside the scope on its stream; (ii) a buffer that escapes its scope, is
// read late on another pool stream of the thread and is freed inside the
// thread's next scope on the same stream; (iii) a buffer handed to another
// thread, which reads it on its own stream and frees it there; (iv) a buffer
// written on the scope's stream and read and freed on another stream of the
// thread inside the scope. The control arm switches the escape rule off,
// which exempts the frees of case (ii): the test must then see poison, or it
// could not detect a lost order.
TEST_F(GpuResourcesTest, sameStreamScopeStressNoLateReaderSeesPoison) {
  cudaFree(nullptr);
  CudfConfig::getInstance().streamPoolPregrowEnabled = true;
  StreamFencedResource::setScopeOptions(StreamFencedResource::ScopeOptions{});
  using Scope = StreamFencedResource::SameStreamScope;
  constexpr auto kOp = StreamFencedResource::ScopeOperator::kFilterProject;
  constexpr int kThreads = 8;
  constexpr std::size_t kMiB = std::size_t{1} << 20;
  constexpr std::size_t kCheckBytes = 64 << 10;
  constexpr std::size_t kMaxQueuedHandOffs = 64;

  // A buffer handed from the thread that wrote it to the consumer thread.
  struct HandOff {
    uint8_t* ptr;
    std::size_t bytes;
    uint8_t pattern;
    cudaEvent_t written; // recorded on the writer's stream after the write
  };
  const auto cudaCheck = [](cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
      throw std::runtime_error(
          fmt::format("{}: {}", what, cudaGetErrorString(status)));
    }
  };

  // Runs the race with 'iterations' per producer thread and returns the
  // number of checked bytes a reader saw that were not the pattern it had
  // written.
  const auto run = [&](int iterations, bool escapeRule) -> int64_t {
    StreamFencedResource::setScopeEscapeRuleForTesting(escapeRule);
    PoisonOnFreeResource poison;
    StreamFencedResource mr{
        AnyDeviceResource(poison), 256, int64_t{256} << 20};
    std::atomic<int64_t> corrupted{0};
    std::mutex handOffMutex;
    std::vector<HandOff> handOffs;
    std::atomic<int> producersDone{0};
    std::atomic<bool> consumerDone{false};
    std::mutex failureMutex;
    std::exception_ptr failure;
    const auto noteFailure = [&] {
      std::lock_guard<std::mutex> lock(failureMutex);
      if (!failure) {
        failure = std::current_exception();
      }
    };
    // Counts the bytes of the first kCheckBytes of 'snapshot' that differ
    // from 'pattern', read back after 'stream' drains.
    const auto checkSnapshot = [&](const uint8_t* snapshot,
                                   std::vector<uint8_t>& host,
                                   uint8_t pattern,
                                   cuda::stream_ref stream) {
      cudaCheck(
          cudaMemcpyAsync(
              host.data(),
              snapshot,
              kCheckBytes,
              cudaMemcpyDeviceToHost,
              stream.get()),
          "copy of the snapshot to the host");
      cudaCheck(cudaStreamSynchronize(stream.get()), "sync after the check");
      corrupted.fetch_add(
          std::count_if(
              host.begin(),
              host.end(),
              [pattern](uint8_t x) { return x != pattern; }),
          std::memory_order_relaxed);
    };

    // Case (iii)'s consumer: reads each handed buffer on its own pool stream
    // after the writer's event, frees it there (not in its set: fenced) and
    // checks what it read.
    std::thread consumer([&] {
      try {
        cudaCheck(cudaSetDevice(0), "cudaSetDevice");
        cudaCheck(cudaFree(nullptr), "cudaFree(nullptr)");
        if (!ensureThreadStreamPool()) {
          throw std::runtime_error("the consumer's stream pool was not grown");
        }
        const cuda::stream_ref c = cudfGlobalStreamPool().get_stream();
        uint8_t* snapshot = nullptr;
        cudaCheck(cudaMalloc(&snapshot, 4 * kMiB), "cudaMalloc(snapshot)");
        std::vector<uint8_t> host(kCheckBytes);
        for (;;) {
          HandOff item{};
          bool have = false;
          {
            std::lock_guard<std::mutex> lock(handOffMutex);
            if (!handOffs.empty()) {
              item = handOffs.back();
              handOffs.pop_back();
              have = true;
            } else if (
                producersDone.load(std::memory_order_acquire) == kThreads) {
              break;
            }
          }
          if (!have) {
            std::this_thread::yield();
            continue;
          }
          cudaCheck(
              cudaStreamWaitEvent(c.get(), item.written, 0),
              "wait for the writer");
          cudaCheck(
              cudaMemcpyAsync(
                  snapshot,
                  item.ptr,
                  item.bytes,
                  cudaMemcpyDeviceToDevice,
                  c.get()),
              "copy of the handed buffer");
          mr.deallocate(c, item.ptr, item.bytes, 256);
          checkSnapshot(snapshot, host, item.pattern, c);
          cudaCheck(cudaEventDestroy(item.written), "cudaEventDestroy");
        }
        cudaCheck(cudaStreamSynchronize(c.get()), "sync of the consumer");
        cudaCheck(cudaFree(snapshot), "cudaFree(snapshot)");
      } catch (...) {
        noteFailure();
      }
      consumerDone.store(true, std::memory_order_release);
    });

    std::vector<std::thread> producers;
    producers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
      producers.emplace_back([&, t] {
        try {
          cudaCheck(cudaSetDevice(0), "cudaSetDevice");
          cudaCheck(cudaFree(nullptr), "cudaFree(nullptr)");
          if (!ensureThreadStreamPool()) {
            throw std::runtime_error("a producer's stream pool was not grown");
          }
          const auto streams = cudfGlobalStreamPool().get_streams(3);
          const cuda::stream_ref s = streams[0];
          const cuda::stream_ref r = streams[1];
          const cuda::stream_ref w = streams[2];
          uint8_t* snapshot = nullptr;
          cudaCheck(cudaMalloc(&snapshot, 4 * kMiB), "cudaMalloc(snapshot)");
          std::vector<uint8_t> host(kCheckBytes);
          const auto newEvent = [&] {
            cudaEvent_t event = nullptr;
            cudaCheck(
                cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
                "cudaEventCreateWithFlags");
            return event;
          };
          for (int i = 0; i < iterations; ++i) {
            const std::size_t bytes =
                static_cast<std::size_t>(1 + (i % 4)) * kMiB;
            const auto pattern = static_cast<uint8_t>(1 + ((i + 7 * t) % 200));
            switch (i % 4) {
              case 0: {
                // (i) allocated, written, read and freed inside the scope on
                // S; the next block on S is written at once.
                Scope scope(s, kOp);
                auto* p = static_cast<uint8_t*>(mr.allocate(s, bytes, 256));
                cudaCheck(
                    cudaMemsetAsync(p, pattern, bytes, s.get()), "memset");
                cudaCheck(
                    cudaMemcpyAsync(
                        snapshot, p, bytes, cudaMemcpyDeviceToDevice, s.get()),
                    "copy on S");
                mr.deallocate(s, p, bytes, 256);
                auto* q = static_cast<uint8_t*>(mr.allocate(s, bytes, 256));
                cudaCheck(
                    cudaMemsetAsync(q, 0xEE, bytes, s.get()),
                    "memset of the reuse");
                mr.deallocate(s, q, bytes, 256);
                checkSnapshot(snapshot, host, pattern, s);
                break;
              }
              case 1: {
                // (ii) escapes its scope, is read late on R and is freed
                // inside the thread's next scope on S.
                uint8_t* p = nullptr;
                {
                  Scope scope(s, kOp);
                  p = static_cast<uint8_t*>(mr.allocate(s, bytes, 256));
                  cudaCheck(
                      cudaMemsetAsync(p, pattern, bytes, s.get()), "memset");
                }
                cudaEvent_t written = newEvent();
                cudaCheck(cudaEventRecord(written, s.get()), "record");
                cudaCheck(cudaStreamWaitEvent(r.get(), written, 0), "wait");
                cudaCheck(
                    cudaLaunchHostFunc(r.get(), holdStreamBriefly, nullptr),
                    "hold R");
                cudaCheck(
                    cudaMemcpyAsync(
                        snapshot, p, bytes, cudaMemcpyDeviceToDevice, r.get()),
                    "copy on R");
                {
                  Scope scope(s, kOp);
                  mr.deallocate(s, p, bytes, 256);
                  auto* q = static_cast<uint8_t*>(mr.allocate(s, bytes, 256));
                  cudaCheck(
                      cudaMemsetAsync(q, 0xEE, bytes, s.get()),
                      "memset of the reuse");
                  mr.deallocate(s, q, bytes, 256);
                }
                checkSnapshot(snapshot, host, pattern, r);
                cudaCheck(cudaEventDestroy(written), "cudaEventDestroy");
                break;
              }
              case 2: {
                // (iii) handed to the consumer thread.
                uint8_t* p = nullptr;
                {
                  Scope scope(s, kOp);
                  p = static_cast<uint8_t*>(mr.allocate(s, bytes, 256));
                  cudaCheck(
                      cudaMemsetAsync(p, pattern, bytes, s.get()), "memset");
                }
                cudaEvent_t written = newEvent();
                cudaCheck(cudaEventRecord(written, s.get()), "record");
                for (;;) {
                  {
                    std::lock_guard<std::mutex> lock(handOffMutex);
                    if (handOffs.size() < kMaxQueuedHandOffs) {
                      handOffs.push_back(HandOff{p, bytes, pattern, written});
                      break;
                    }
                  }
                  if (consumerDone.load(std::memory_order_acquire)) {
                    throw std::runtime_error(
                        "the consumer stopped before the producers");
                  }
                  std::this_thread::yield();
                }
                break;
              }
              default: {
                // (iv) written on S, read late and freed on W inside the
                // scope.
                Scope scope(s, kOp);
                auto* p = static_cast<uint8_t*>(mr.allocate(s, bytes, 256));
                cudaCheck(
                    cudaMemsetAsync(p, pattern, bytes, s.get()), "memset");
                cudaEvent_t written = newEvent();
                cudaCheck(cudaEventRecord(written, s.get()), "record");
                cudaCheck(cudaStreamWaitEvent(w.get(), written, 0), "wait");
                cudaCheck(
                    cudaLaunchHostFunc(w.get(), holdStreamBriefly, nullptr),
                    "hold W");
                cudaCheck(
                    cudaMemcpyAsync(
                        snapshot, p, bytes, cudaMemcpyDeviceToDevice, w.get()),
                    "copy on W");
                mr.deallocate(w, p, bytes, 256);
                auto* q = static_cast<uint8_t*>(mr.allocate(s, bytes, 256));
                cudaCheck(
                    cudaMemsetAsync(q, 0xEE, bytes, s.get()),
                    "memset of the reuse");
                mr.deallocate(s, q, bytes, 256);
                checkSnapshot(snapshot, host, pattern, w);
                cudaCheck(cudaEventDestroy(written), "cudaEventDestroy");
                break;
              }
            }
          }
          cudaCheck(cudaStreamSynchronize(s.get()), "sync S");
          cudaCheck(cudaStreamSynchronize(r.get()), "sync R");
          cudaCheck(cudaStreamSynchronize(w.get()), "sync W");
          cudaCheck(cudaFree(snapshot), "cudaFree(snapshot)");
        } catch (...) {
          noteFailure();
        }
        producersDone.fetch_add(1, std::memory_order_acq_rel);
      });
    }
    for (auto& producer : producers) {
      producer.join();
    }
    consumer.join();
    (void)mr.flush();
    cudaCheck(cudaDeviceSynchronize(), "device sync");
    if (failure) {
      std::rethrow_exception(failure);
    }
    return corrupted.load(std::memory_order_relaxed);
  };

  EXPECT_EQ(run(2'000, /*escapeRule=*/true), 0)
      << "a late reader saw a block that a free overtook";
  // The control arm: without the escape rule the free of case (ii) is exempt
  // and poisons the buffer on S while the reader on R is still held back.
  EXPECT_GT(run(200, /*escapeRule=*/false), 0)
      << "the control arm saw no poison: the test cannot detect a lost order";
  StreamFencedResource::setScopeEscapeRuleForTesting(true);
}

// Patch 127: the Patch 115 paths with a scope open. An allocation the
// upstream refuses still releases the parked frees and is tried once more
// while the exempt frees go straight upstream beside them, and a resource
// destroyed with a free parked and a scope open hands the parked free
// upstream synchronously; a synchronous free of a tracked buffer leaves the
// set.
TEST_F(GpuResourcesTest, sameStreamScopeWithRefusedAllocationAndDestruction) {
  cudaFree(nullptr);
  StreamFencedResource::setScopeOptions(StreamFencedResource::ScopeOptions{});
  constexpr std::size_t kBytes = 6 << 20;
  const auto streams = cudfGlobalStreamPool().get_streams(2);
  const cuda::stream_ref a = streams[0];
  const cuda::stream_ref b = streams[1];
  ASSERT_NE(a.get(), b.get());
  using Scope = StreamFencedResource::SameStreamScope;
  constexpr auto kOp = StreamFencedResource::ScopeOperator::kFilterProject;
  {
    ThrowingDeviceResource device{8 << 20};
    StreamFencedResource mr{AnyDeviceResource(device), 64, int64_t{1} << 30};
    void* outside = mr.allocate(a, kBytes, 256);
    Scope scope(a, kOp);
    mr.deallocate(a, outside, kBytes, 256); // allocated before: parked
    EXPECT_EQ(mr.numPendingFrees(), std::size_t{1});
    EXPECT_EQ(device.liveBytes(), static_cast<int64_t>(kBytes));
    // 6 MB parked + 6 MB asked for passes the device's 8 MB: the refusal
    // releases the parked buffer and the second attempt is served.
    const auto fencesBefore = mr.numFences();
    void* temporary = mr.allocate(a, kBytes, 256);
    ASSERT_NE(temporary, nullptr);
    EXPECT_EQ(mr.numFences(), fencesBefore + 1);
    EXPECT_EQ(mr.numPendingFrees(), std::size_t{0});
    EXPECT_EQ(device.frees(), 1);
    // Exempt: upstream at once, the memory there for the next one without a
    // fence.
    mr.deallocate(a, temporary, kBytes, 256);
    EXPECT_EQ(device.frees(), 2);
    EXPECT_EQ(device.liveBytes(), 0);
    void* again = mr.allocate(a, kBytes, 256);
    EXPECT_EQ(mr.numFences(), fencesBefore + 1);
    mr.deallocate(a, again, kBytes, 256);
    EXPECT_EQ(device.frees(), 3);
    // Nothing parked: the refusal reaches the caller as it was thrown.
    void* held = mr.allocate(a, kBytes, 256);
    EXPECT_THROW((void)mr.allocate(a, kBytes, 256), rmm::out_of_memory);
    EXPECT_EQ(mr.numFences(), fencesBefore + 1);
    mr.deallocate(a, held, kBytes, 256);
    EXPECT_EQ(device.frees(), 4);
    EXPECT_EQ(device.liveBytes(), 0);
  }

  const auto before = StreamFencedResource::processScopeCounters();
  {
    ThrowingDeviceResource device{std::size_t{1} << 30};
    Scope scope(a, kOp);
    {
      StreamFencedResource mr{AnyDeviceResource(device), 8, int64_t{1} << 30};
      void* onB = mr.allocate(b, kBytes, 256);
      mr.deallocate(b, onB, kBytes, 256); // another stream: parked
      void* temporary = mr.allocate(a, kBytes, 256);
      mr.deallocate(a, temporary, kBytes, 256); // exempt
      void* live = mr.allocate(a, kBytes, 256); // tracked, kept
      EXPECT_EQ(mr.numPendingFrees(), std::size_t{1});
      EXPECT_EQ(device.frees(), 1);
      mr.deallocate_sync(live, kBytes, 256); // leaves the set
      EXPECT_EQ(device.frees(), 2);
      // The resource goes away with the scope open: the parked free reaches
      // the upstream synchronously.
    }
    EXPECT_EQ(device.frees(), 3);
    EXPECT_EQ(device.liveBytes(), 0);
  }
  const auto delta = StreamFencedResource::processScopeCounters() - before;
  EXPECT_EQ(delta.sameStreamFrees, 1);
  EXPECT_EQ(delta.scopedAllocations, 2);
  EXPECT_EQ(delta.escapedAllocations, 0);
  ASSERT_EQ(cudaStreamSynchronize(a.get()), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(b.get()), cudaSuccess);
}

// Patch 99-failover: an allocation the device resource refuses comes from
// managed memory, usable from the device, counted, and routed back to the
// pool when freed; the device resource sees only its own frees.
TEST_F(GpuResourcesTest, failoverServesWhatTheUpstreamRefuses) {
  cudaFree(nullptr);
  constexpr std::size_t kBytes = 6 << 20;
  ThrowingDeviceResource device{8 << 20};
  ManagedFailoverResource mr{AnyDeviceResource(device), testFailoverOptions()};
  auto stream = cudfGlobalStreamPool().get_stream();

  auto* first = static_cast<uint8_t*>(mr.allocate(stream, kBytes, 256));
  EXPECT_TRUE(device.handedOut(first));
  EXPECT_FALSE(isManagedPointer(first));
  EXPECT_EQ(mr.counters().allocations, 0);

  auto* second = static_cast<uint8_t*>(mr.allocate(stream, kBytes, 256));
  EXPECT_FALSE(device.handedOut(second));
  EXPECT_TRUE(isManagedPointer(second));
  ASSERT_EQ(cudaMemsetAsync(second, 0xAB, kBytes, stream.get()), cudaSuccess);
  EXPECT_EQ(bytesNotEqualTo(second, kBytes, 0xAB, stream), 0);
  auto counters = mr.counters();
  EXPECT_EQ(counters.allocations, 1);
  EXPECT_EQ(counters.episodes, 1);
  EXPECT_EQ(counters.bytesTotal, static_cast<int64_t>(kBytes));
  EXPECT_GE(counters.liveBytes, static_cast<int64_t>(kBytes));
  EXPECT_GE(counters.peakLiveBytes, static_cast<int64_t>(kBytes));
  EXPECT_EQ(mr.liveBytes(), counters.liveBytes);
  EXPECT_EQ(counters.overCap, 0);
  EXPECT_EQ(counters.fallbackFailures, 0);

  mr.deallocate(stream, second, kBytes, 256);
  mr.deallocate(stream, first, kBytes, 256);
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
  EXPECT_EQ(mr.liveBytes(), 0);
  EXPECT_EQ(device.allocations(), 1);
  EXPECT_EQ(device.frees(), 1);
  EXPECT_EQ(device.liveBytes(), 0);
  // nullptr and zero bytes go to the device resource untouched.
  mr.deallocate(stream, nullptr, 0, 256);
  EXPECT_EQ(device.frees(), 2);
}

// Patch 99d: the device memory cap (an rmm limiting adaptor over the base,
// what cudf.device_memory_limit_percent installs) is an upstream refusal
// like any other: the request past the cap is served from managed memory
// while the device keeps its headroom.
TEST_F(GpuResourcesTest, failoverServesWhatTheDeviceMemoryCapRefuses) {
  cudaFree(nullptr);
  constexpr std::size_t kBytes = 6 << 20;
  rmm::mr::cuda_memory_resource cudaMr;
  rmm::mr::limiting_resource_adaptor capped(cudaMr, 8 << 20);
  ManagedFailoverResource mr{AnyDeviceResource(capped), testFailoverOptions()};
  auto stream = cudfGlobalStreamPool().get_stream();

  auto* first = static_cast<uint8_t*>(mr.allocate(stream, kBytes, 256));
  EXPECT_FALSE(isManagedPointer(first));
  EXPECT_EQ(mr.counters().allocations, 0);

  auto* second = static_cast<uint8_t*>(mr.allocate(stream, kBytes, 256));
  EXPECT_TRUE(isManagedPointer(second));
  ASSERT_EQ(cudaMemsetAsync(second, 0x5A, kBytes, stream.get()), cudaSuccess);
  EXPECT_EQ(bytesNotEqualTo(second, kBytes, 0x5A, stream), 0);
  auto counters = mr.counters();
  EXPECT_EQ(counters.allocations, 1);
  EXPECT_EQ(counters.episodes, 1);
  EXPECT_EQ(counters.overCap, 0);

  mr.deallocate(stream, second, kBytes, 256);
  mr.deallocate(stream, first, kBytes, 256);
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
  EXPECT_EQ(mr.liveBytes(), 0);
}

// Patch 99e: a request at or above Options::directBytes comes straight from
// the driver, not the pool: managed, usable, counted as direct, freed with
// cudaFree and forgotten; the device resource sees only its own frees.
TEST_F(GpuResourcesTest, failoverServesLargeRequestsStraightFromTheDriver) {
  cudaFree(nullptr);
  constexpr std::size_t kBytes = 6 << 20;
  ThrowingDeviceResource device{8 << 20};
  auto options = testFailoverOptions();
  options.directBytes = 4 << 20;
  ManagedFailoverResource mr{AnyDeviceResource(device), options};
  auto stream = cudfGlobalStreamPool().get_stream();

  auto* first = static_cast<uint8_t*>(mr.allocate(stream, kBytes, 256));
  EXPECT_TRUE(device.handedOut(first));
  auto* second = static_cast<uint8_t*>(mr.allocate(stream, kBytes, 256));
  EXPECT_FALSE(device.handedOut(second));
  EXPECT_TRUE(isManagedPointer(second));
  ASSERT_EQ(cudaMemsetAsync(second, 0x3C, kBytes, stream.get()), cudaSuccess);
  EXPECT_EQ(bytesNotEqualTo(second, kBytes, 0x3C, stream), 0);
  auto counters = mr.counters();
  EXPECT_EQ(counters.allocations, 1);
  EXPECT_EQ(counters.directAllocations, 1);
  EXPECT_GE(counters.liveBytes, static_cast<int64_t>(kBytes));

  mr.deallocate(stream, second, kBytes, 256);
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
  EXPECT_EQ(mr.liveBytes(), 0);
  EXPECT_EQ(device.frees(), 0);
  // With the device still full, a second large request after the free is
  // served again (nothing is stuck in a pool's reserved size).
  auto* third = static_cast<uint8_t*>(mr.allocate(stream, kBytes, 256));
  EXPECT_FALSE(device.handedOut(third));
  EXPECT_TRUE(isManagedPointer(third));
  EXPECT_EQ(mr.counters().directAllocations, 2);
  mr.deallocate(stream, third, kBytes, 256);
  mr.deallocate(stream, first, kBytes, 256);
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
  EXPECT_EQ(mr.liveBytes(), 0);
  EXPECT_EQ(device.frees(), 1);
}

// Patch 99-failover: the synchronous allocate and deallocate route the same
// way.
TEST_F(GpuResourcesTest, failoverRoutesSyncPaths) {
  cudaFree(nullptr);
  constexpr std::size_t kBytes = 6 << 20;
  ThrowingDeviceResource device{8 << 20};
  ManagedFailoverResource mr{AnyDeviceResource(device), testFailoverOptions()};

  void* first = mr.allocate_sync(kBytes, 256);
  void* second = mr.allocate_sync(kBytes, 256);
  EXPECT_TRUE(device.handedOut(first));
  EXPECT_FALSE(device.handedOut(second));
  EXPECT_TRUE(isManagedPointer(second));
  EXPECT_EQ(mr.counters().allocations, 1);
  ASSERT_EQ(cudaMemset(second, 0xCD, kBytes), cudaSuccess);
  std::vector<uint8_t> host(kBytes);
  ASSERT_EQ(
      cudaMemcpy(host.data(), second, kBytes, cudaMemcpyDeviceToHost),
      cudaSuccess);
  EXPECT_EQ(
      std::count_if(
          host.begin(), host.end(), [](auto x) { return x != 0xCD; }),
      0);

  mr.deallocate_sync(second, kBytes, 256);
  mr.deallocate_sync(first, kBytes, 256);
  EXPECT_EQ(mr.liveBytes(), 0);
  EXPECT_EQ(device.frees(), 1);
  EXPECT_EQ(device.liveBytes(), 0);
}

// Patch 99-failover: under the retry adaptor a refusal is rethrown and
// retried until the thread has been refused for the wait, then served from
// managed memory; a thread without retries (the UCX communicator thread) is
// served at once.
TEST_F(GpuResourcesTest, failoverWaitsThenFallsOver) {
  cudaFree(nullptr);
  auto& config = CudfConfig::getInstance();
  const auto savedMaxMs = config.deviceAllocRetryMaxMs;
  // Well past the wait: the budget takes no part in this test.
  config.deviceAllocRetryMaxMs = 1'000;
  SCOPE_EXIT {
    config.deviceAllocRetryMaxMs = savedMaxMs;
    setDeviceAllocationRetryEnabledForThread(true);
  };
  letRefusalEpisodesExpire();

  constexpr std::size_t kBytes = 1 << 20;
  ThrowingDeviceResource device{8 << 20};
  device.failAll(true);
  auto options = testFailoverOptions();
  options.waitMs = 100;
  ManagedFailoverResource failover{AnyDeviceResource(device), options};
  auto mr = withDeviceAllocationRetry(AnyDeviceResource(failover));
  auto stream = cudfGlobalStreamPool().get_stream();
  warmFallback(failover, stream);

  auto start = std::chrono::steady_clock::now();
  void* ptr = mr.allocate(stream, kBytes, 256);
  const auto waited = elapsedMs(start);
  EXPECT_TRUE(isManagedPointer(ptr));
  EXPECT_GE(waited, 100) << "fell over before cudf.managed_failover_wait_ms";
  // The retries slept 5, 10, 20, 40 and 80 ms before the refusal past the
  // wait; one retry later would be 315 ms.
  EXPECT_LT(waited, 300) << "fell over a retry late";
  auto counters = failover.counters();
  EXPECT_GE(counters.rethrownForRetry, 1);
  EXPECT_EQ(counters.noRetryThread, 0);
  EXPECT_EQ(counters.immediateLarge, 0);
  EXPECT_EQ(counters.allocations, 2); // the warm-up and this one
  mr.deallocate(stream, ptr, kBytes, 256);

  // The communicator thread's setting: no waiting at all.
  setDeviceAllocationRetryEnabledForThread(false);
  EXPECT_FALSE(deviceAllocationRetryEnabledForThread());
  const auto rethrownBefore = counters.rethrownForRetry;
  start = std::chrono::steady_clock::now();
  ptr = mr.allocate(stream, kBytes, 256);
  EXPECT_LT(elapsedMs(start), 50);
  EXPECT_TRUE(isManagedPointer(ptr));
  counters = failover.counters();
  EXPECT_EQ(counters.rethrownForRetry, rethrownBefore);
  EXPECT_EQ(counters.noRetryThread, 1);
  EXPECT_EQ(counters.allocations, 3);
  mr.deallocate(stream, ptr, kBytes, 256);
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
  EXPECT_EQ(failover.liveBytes(), 0);
  EXPECT_EQ(device.allocations(), 0);
}

// Patch 99-failover: a request of cudf.managed_failover_immediate_bytes or
// more never waits (a whole-column request does not fit into what others are
// about to free); a smaller one is still rethrown for the retry adaptor.
TEST_F(GpuResourcesTest, failoverIsImmediateForLargeRequests) {
  cudaFree(nullptr);
  ThrowingDeviceResource device{8 << 20};
  device.failAll(true);
  auto options = testFailoverOptions();
  options.waitMs = 10'000;
  options.immediateBytes = 1 << 20;
  ManagedFailoverResource mr{AnyDeviceResource(device), options};
  auto stream = cudfGlobalStreamPool().get_stream();
  warmFallback(mr, stream);

  const auto start = std::chrono::steady_clock::now();
  void* large = mr.allocate(stream, 2 << 20, 256);
  EXPECT_LT(elapsedMs(start), 200) << "waited for a request past the limit";
  EXPECT_TRUE(isManagedPointer(large));
  EXPECT_EQ(mr.counters().immediateLarge, 1);
  EXPECT_EQ(mr.counters().rethrownForRetry, 0);
  // No retry adaptor here, so the rethrown refusal reaches the caller.
  EXPECT_THROW((void)mr.allocate(stream, 512 << 10, 256), rmm::out_of_memory);
  EXPECT_EQ(mr.counters().rethrownForRetry, 1);
  EXPECT_EQ(mr.counters().allocations, 2); // the warm-up and the large one

  mr.deallocate(stream, large, 2 << 20, 256);
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
  EXPECT_EQ(mr.liveBytes(), 0);
}

// Patch 99-failover: the cap holds. A request past
// cudf.managed_failover_max_bytes raises the device's out-of-memory, which the
// retry adaptor retries for its budget and raises as today, and the space
// comes back with a free.
TEST_F(GpuResourcesTest, failoverCapRaisesOutOfMemory) {
  cudaFree(nullptr);
  constexpr std::size_t kBytes = 12 << 20;
  ThrowingDeviceResource device{8 << 20};
  device.failAll(true);
  auto options = testFailoverOptions();
  options.maxBytes = 16 << 20;
  ManagedFailoverResource failover{AnyDeviceResource(device), options};
  auto stream = cudfGlobalStreamPool().get_stream();

  void* first = failover.allocate(stream, kBytes, 256);
  EXPECT_TRUE(isManagedPointer(first));
  EXPECT_THROW(
      (void)failover.allocate(stream, kBytes, 256), rmm::out_of_memory);
  EXPECT_EQ(failover.counters().overCap, 1);
  EXPECT_EQ(failover.counters().fallbackFailures, 0);
  EXPECT_EQ(failover.counters().allocations, 1);

  // Through the retry adaptor the refusal is retried for the budget first.
  auto& config = CudfConfig::getInstance();
  const auto savedMaxMs = config.deviceAllocRetryMaxMs;
  config.deviceAllocRetryMaxMs = 100;
  SCOPE_EXIT {
    config.deviceAllocRetryMaxMs = savedMaxMs;
  };
  letRefusalEpisodesExpire();
  auto retrying = withDeviceAllocationRetry(AnyDeviceResource(failover));
  const auto start = std::chrono::steady_clock::now();
  EXPECT_THROW(
      (void)retrying.allocate(stream, kBytes, 256), rmm::out_of_memory);
  EXPECT_GE(elapsedMs(start), 100) << "gave up before the retry budget";
  EXPECT_GE(failover.counters().overCap, 3);

  failover.deallocate(stream, first, kBytes, 256);
  void* second = failover.allocate(stream, kBytes, 256);
  EXPECT_TRUE(isManagedPointer(second));
  failover.deallocate(stream, second, kBytes, 256);
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
  EXPECT_EQ(failover.liveBytes(), 0);
}

// Patch 99-failover: a growth of the fallback the driver refuses is not the
// cap. It is counted as a fallback failure and raised as rmm::bad_alloc naming
// cudf.managed_failover_max_bytes, which the retry adaptor does not retry (a
// host out of memory does not recover within a retry budget). rmm's pool
// reports the refusal as its own out-of-memory, so the failover tells it
// apart by the error the driver returned on the asking thread.
TEST_F(GpuResourcesTest, failoverReportsManagedMemoryTheDriverRefuses) {
  cudaFree(nullptr);
  ThrowingDeviceResource device{8 << 20};
  device.failAll(true);
  auto options = testFailoverOptions();
  // A cap no address space holds: the pool asks the driver for the request
  // itself, once, and no driver grants it.
  options.maxBytes = std::numeric_limits<int64_t>::max();
  ManagedFailoverResource failover{AnyDeviceResource(device), options};
  auto stream = cudfGlobalStreamPool().get_stream();
  constexpr std::size_t kImpossible = std::size_t{1} << 62;

  auto message = expectBadAllocButNotOutOfMemory(
      [&] { return failover.allocate(stream, kImpossible, 256); });
  EXPECT_NE(
      message.find(CudfConfig::kCudfManagedFailoverMaxBytes),
      std::string::npos)
      << message;
  auto counters = failover.counters();
  EXPECT_EQ(counters.fallbackFailures, 1);
  EXPECT_EQ(counters.overCap, 0);
  EXPECT_EQ(counters.allocations, 0);
  EXPECT_EQ(failover.liveBytes(), 0);

  // Through the retry adaptor it is raised at once, not retried for the
  // budget as the device's out-of-memory is.
  auto& config = CudfConfig::getInstance();
  const auto savedMaxMs = config.deviceAllocRetryMaxMs;
  config.deviceAllocRetryMaxMs = 1'000;
  SCOPE_EXIT {
    config.deviceAllocRetryMaxMs = savedMaxMs;
  };
  auto retrying = withDeviceAllocationRetry(AnyDeviceResource(failover));
  const auto start = std::chrono::steady_clock::now();
  message = expectBadAllocButNotOutOfMemory(
      [&] { return retrying.allocate(stream, kImpossible, 256); });
  EXPECT_LT(elapsedMs(start), 500) << "retried a refusal of the driver";
  EXPECT_FALSE(message.empty());
  counters = failover.counters();
  EXPECT_EQ(counters.fallbackFailures, 2);
  EXPECT_EQ(counters.overCap, 0);
  EXPECT_EQ(counters.allocations, 0);
  EXPECT_EQ(device.allocations(), 0);
}

// Patch 99-failover: under the fence (Patch 97) a managed buffer freed on
// stream A while a copy queued on stream B still reads it is handed on only
// after B's work: the fence orders A behind B before the pool takes the block
// back, and A reuses it without a wait of its own.
TEST_F(GpuResourcesTest, failoverUnderTheFence) {
  cudaFree(nullptr);
  ThrowingDeviceResource device{1 << 20};
  ManagedFailoverResource failover{
      AnyDeviceResource(device), testFailoverOptions()};
  StreamFencedResource mr{AnyDeviceResource(failover)};
  ASSERT_GE(mr.numStreams(), 2);
  const auto streams = cudfGlobalStreamPool().get_streams(2);
  const cuda::stream_ref a = streams[0];
  const cuda::stream_ref b = streams[1];
  ASSERT_NE(a.get(), b.get());

  constexpr std::size_t kBytes = 4 << 20;
  auto* buffer = static_cast<uint8_t*>(mr.allocate(a, kBytes, 256));
  ASSERT_TRUE(isManagedPointer(buffer));
  ASSERT_EQ(cudaMemsetAsync(buffer, 0x11, kBytes, a.get()), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(a.get()), cudaSuccess);

  uint8_t* snapshot = nullptr;
  ASSERT_EQ(cudaMalloc(&snapshot, kBytes), cudaSuccess);
  ASSERT_EQ(
      cudaLaunchHostFunc(b.get(), holdStreamForFence, nullptr), cudaSuccess);
  ASSERT_EQ(
      cudaMemcpyAsync(
          snapshot, buffer, kBytes, cudaMemcpyDeviceToDevice, b.get()),
      cudaSuccess);

  const auto fencesBefore = mr.numFences();
  mr.deallocate(a, buffer, kBytes, 256);
  EXPECT_EQ(mr.numFences(), fencesBefore + 1);
  auto* next = static_cast<uint8_t*>(mr.allocate(a, kBytes, 256));
  EXPECT_TRUE(isManagedPointer(next));
  ASSERT_EQ(cudaMemsetAsync(next, 0x22, kBytes, a.get()), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(a.get()), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(b.get()), cudaSuccess);

  std::vector<uint8_t> host(kBytes);
  ASSERT_EQ(
      cudaMemcpy(host.data(), snapshot, kBytes, cudaMemcpyDeviceToHost),
      cudaSuccess);
  EXPECT_EQ(
      std::count_if(
          host.begin(), host.end(), [](auto x) { return x != 0x11; }),
      0)
      << "the reader on stream B saw bytes written after the fenced free";
  mr.deallocate(a, next, kBytes, 256);
  ASSERT_EQ(cudaStreamSynchronize(a.get()), cudaSuccess);
  cudaFree(snapshot);
  EXPECT_EQ(failover.liveBytes(), 0);
  EXPECT_EQ(device.allocations(), 0);
}

// Patch 99-failover: a managed block freed on stream A and handed to stream
// B is written on B only after A's queued work: the pool makes B wait for the
// event recorded at the free.
TEST_F(GpuResourcesTest, failoverCrossStreamReuse) {
  cudaFree(nullptr);
  ThrowingDeviceResource device{1 << 20};
  ManagedFailoverResource mr{AnyDeviceResource(device), testFailoverOptions()};
  const auto streams = cudfGlobalStreamPool().get_streams(2);
  const cuda::stream_ref a = streams[0];
  const cuda::stream_ref b = streams[1];
  ASSERT_NE(a.get(), b.get());

  constexpr std::size_t kBytes = 4 << 20;
  auto* buffer = static_cast<uint8_t*>(mr.allocate(a, kBytes, 256));
  ASSERT_TRUE(isManagedPointer(buffer));
  // A late write on A: a host function holds the stream, then the memset.
  ASSERT_EQ(
      cudaLaunchHostFunc(a.get(), holdStreamForFence, nullptr), cudaSuccess);
  ASSERT_EQ(cudaMemsetAsync(buffer, 0x11, kBytes, a.get()), cudaSuccess);
  mr.deallocate(a, buffer, kBytes, 256);

  auto* next = static_cast<uint8_t*>(mr.allocate(b, kBytes, 256));
  ASSERT_TRUE(isManagedPointer(next));
  ASSERT_EQ(cudaMemsetAsync(next, 0x22, kBytes, b.get()), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(a.get()), cudaSuccess);
  EXPECT_EQ(bytesNotEqualTo(next, kBytes, 0x22, b), 0)
      << "stream A's write landed after stream B's";
  mr.deallocate(b, next, kBytes, 256);
  ASSERT_EQ(cudaStreamSynchronize(b.get()), cudaSuccess);
  EXPECT_EQ(mr.liveBytes(), 0);
}

// Patch 99-failover: registerCudf() installs the failover under the key,
// below the statistics adaptor: an allocation that falls over is managed and
// counted both in cudfAllocatedBytes() and in managedFailoverLiveBytes(), a
// device allocation beside it is served by the base as before, and the
// registration rounds leave nothing behind. The failover is also below the
// deferred-free fence (cudf.deferred_free_fence, on by default since Patch
// 149), so the rounds register both stacks in turn. Without the fence a free
// reaches the failover at once. With it the free is parked: the statistics
// above the fence no longer count the managed buffer while the failover
// below it still does, until the fence releases the parked frees.
TEST_F(GpuResourcesTest, registerCudfInstallsFailover) {
  constexpr int32_t kRounds = 8;
  auto& config = CudfConfig::getInstance();
  config.memoryResource = "async";
  config.managedFailoverEnabled = true;
  config.managedFailoverMaxBytes = 256 << 20;
  // The batch of the defaults: the two frees of a round, 16 MiB, fill
  // neither its count nor its bytes, so the fence keeps both parked.
  config.deferredFreeFenceBatchCount = 256;
  config.deferredFreeFenceBatchBytes = int64_t{256} << 20;

  for (int32_t round = 0; round < kRounds; ++round) {
    // In turn, so that a stack of either kind replaces one of the other.
    const bool fenced = round % 2 == 1;
    SCOPED_TRACE(fmt::format("round {}, fenced {}", round, fenced));
    config.deferredFreeFence = fenced;
    registerCudf();
    ASSERT_TRUE(managedFailoverInstalled());
    EXPECT_EQ(managedFailoverLiveBytes(), 0);
    const auto baseline = cudfAllocatedBytes();
    ASSERT_GE(baseline, 0);

    auto stream = cudfGlobalStreamPool().get_stream();
    {
      forceNextManagedFailoverForTesting();
      rmm::device_buffer managed(
          kAllocSize, stream, cudf::get_current_device_resource_ref());
      EXPECT_TRUE(isManagedPointer(managed.data()));
      EXPECT_GE(cudfAllocatedBytes(), baseline + kAllocSize);
      EXPECT_GE(managedFailoverLiveBytes(), kAllocSize);
      EXPECT_EQ(managedFailoverCounters().allocations, 1);

      rmm::device_buffer device(
          kAllocSize, stream, cudf::get_current_device_resource_ref());
      EXPECT_FALSE(isManagedPointer(device.data()));
      EXPECT_GE(cudfAllocatedBytes(), baseline + 2 * kAllocSize);
      EXPECT_EQ(managedFailoverCounters().allocations, 1);
    }
    stream.sync();
    EXPECT_EQ(cudfAllocatedBytes(), baseline);
    if (fenced) {
      // Both frees are parked in the fence: the failover has not been handed
      // the managed buffer yet and reports it, and nothing else, as live.
      EXPECT_EQ(managedFailoverLiveBytes(), kAllocSize);
      // The fence hands both on, as it does for a full batch, for a refused
      // allocation and when the idle device memory is released.
      EXPECT_EQ(StreamFencedResource::flushAll(), std::size_t{2});
    }
    EXPECT_EQ(managedFailoverLiveBytes(), 0);

    unregisterCudf();
    EXPECT_FALSE(managedFailoverInstalled());
    EXPECT_EQ(managedFailoverLiveBytes(), 0);
    EXPECT_EQ(managedFailoverCounters().allocations, 0);
  }

  size_t freeBytes = 0;
  size_t totalBytes = 0;
  ASSERT_EQ(cudaMemGetInfo(&freeBytes, &totalBytes), cudaSuccess);
  const auto available = availableDeviceMemoryBytes();
  EXPECT_GT(available, 0u);
  EXPECT_LE(available, totalBytes);
}

// Patch 99-failover: a cudf.memory_resource that allocates managed memory
// already needs no failover: the key is noted and nothing is installed.
TEST_F(GpuResourcesTest, managedModeSkipsFailover) {
  auto& config = CudfConfig::getInstance();
  config.memoryResource = "managed";
  config.managedFailoverEnabled = true;
  registerCudf();
  ASSERT_TRUE(cudfIsRegistered());
  EXPECT_FALSE(managedFailoverInstalled());
  EXPECT_EQ(managedFailoverLiveBytes(), 0);

  auto stream = cudfGlobalStreamPool().get_stream();
  rmm::device_buffer buffer(
      kAllocSize, stream, cudf::get_current_device_resource_ref());
  EXPECT_TRUE(isManagedPointer(buffer.data()));
  EXPECT_EQ(managedFailoverCounters().allocations, 0);
}

TEST_F(GpuResourcesTest, allocatedBytesWithoutCudf) {
  {
    SCOPED_TRACE("Before registration");
    ASSERT_FALSE(cudfIsRegistered());
    EXPECT_EQ(cudfAllocatedBytes(), -1);
  }

  registerCudf();
  ASSERT_GE(cudfAllocatedBytes(), 0);
  unregisterCudf();

  {
    SCOPED_TRACE("After unregistration");
    EXPECT_EQ(cudfAllocatedBytes(), -1);
  }
}

TEST_F(GpuResourcesTest, allocatedBytesTracksLiveAllocations) {
  registerCudf();
  ASSERT_TRUE(cudfIsRegistered());

  assertTracksAllocations({cudf::get_current_device_resource_ref()});
}

// Patch 147: with cudf.device_alloc_cache_enabled the registered stack
// serves a buffer from the block its stream freed before, and the statistics
// count what the callers hold: a freed buffer leaves cudfAllocatedBytes()
// although its block stays cached. Registered without the deferred-free
// fence, so that every free reaches the cache on its own stream;
// deviceAllocationCacheBelowTheFence registers the stack with it.
TEST_F(GpuResourcesTest, deviceAllocationCacheInTheResourceStack) {
  auto& config = CudfConfig::getInstance();
  const bool savedEnabled = config.deviceAllocCacheEnabled;
  SCOPE_EXIT {
    config.deviceAllocCacheEnabled = savedEnabled;
  };
  config.memoryResource = "async";
  config.deviceAllocCacheEnabled = true;
  config.deferredFreeFence = false;
  registerCudf();
  ASSERT_TRUE(cudfIsRegistered());
  // Lists this thread's pool streams, which makes them cacheable.
  ensureCudaContextForThread();

  constexpr std::size_t kBytes = 1 << 20;
  const auto baseline = cudfAllocatedBytes();
  ASSERT_GE(baseline, 0);
  const auto before = DeviceAllocationCache::processCounters();
  auto stream = cudfGlobalStreamPool().get_stream();
  void* firstData = nullptr;
  {
    rmm::device_buffer buffer(
        kBytes, stream, cudf::get_current_device_resource_ref());
    firstData = buffer.data();
    ASSERT_NE(firstData, nullptr);
    EXPECT_GE(cudfAllocatedBytes(), baseline + static_cast<int64_t>(kBytes));
  }
  EXPECT_EQ(cudfAllocatedBytes(), baseline);
  auto counts = DeviceAllocationCache::processCounters();
  EXPECT_EQ(counts.misses - before.misses, 1);
  EXPECT_EQ(counts.cachedFrees - before.cachedFrees, 1);
  EXPECT_EQ(
      counts.cachedBytes - before.cachedBytes, static_cast<int64_t>(kBytes));
  {
    rmm::device_buffer buffer(
        kBytes, stream, cudf::get_current_device_resource_ref());
    EXPECT_EQ(buffer.data(), firstData);
    EXPECT_GE(cudfAllocatedBytes(), baseline + static_cast<int64_t>(kBytes));
  }
  EXPECT_EQ(cudfAllocatedBytes(), baseline);
  counts = DeviceAllocationCache::processCounters();
  EXPECT_EQ(counts.hits - before.hits, 1);
  EXPECT_EQ(counts.misses - before.misses, 1);
  EXPECT_EQ(counts.cachedFrees - before.cachedFrees, 2);
  stream.sync();
}

// Patch 147 under the fence of the defaults (Patch 149): the cache is below
// the deferred-free fence, so of the frees of the registered stack it is
// handed only those the fence lets through on their own stream. A buffer that
// a scoped operator call allocates and frees on its stream skips the fence
// (SameStreamScope): its block is cached and reused. Every other free is
// parked, and the fence releases it on one of its release streams, for which
// the cache keeps no lists: the block returns to the pool.
TEST_F(GpuResourcesTest, deviceAllocationCacheBelowTheFence) {
  auto& config = CudfConfig::getInstance();
  const bool savedEnabled = config.deviceAllocCacheEnabled;
  SCOPE_EXIT {
    config.deviceAllocCacheEnabled = savedEnabled;
  };
  config.memoryResource = "async";
  config.deviceAllocCacheEnabled = true;
  config.deferredFreeFence = true;
  // The batch of the defaults, which the one free parked below does not fill.
  config.deferredFreeFenceBatchCount = 256;
  config.deferredFreeFenceBatchBytes = int64_t{256} << 20;
  registerCudf();
  ASSERT_TRUE(cudfIsRegistered());
  // Lists this thread's pool streams, which makes them cacheable.
  ensureCudaContextForThread();

  constexpr std::size_t kBytes = 1 << 20;
  const auto baseline = cudfAllocatedBytes();
  ASSERT_GE(baseline, 0);
  const auto before = DeviceAllocationCache::processCounters();
  auto stream = cudfGlobalStreamPool().get_stream();
  void* firstData = nullptr;
  {
    StreamFencedResource::SameStreamScope scope(
        stream, StreamFencedResource::ScopeOperator::kFilterProject);
    // registerCudf() switches the scopes of filter_project on with the fence
    // (cudf.deferred_free_fence_same_stream_scopes and _scope_operators).
    ASSERT_TRUE(StreamFencedResource::sameStreamScopeOpen());
    {
      rmm::device_buffer buffer(
          kBytes, stream, cudf::get_current_device_resource_ref());
      firstData = buffer.data();
      ASSERT_NE(firstData, nullptr);
    }
    EXPECT_EQ(cudfAllocatedBytes(), baseline);
    auto counts = DeviceAllocationCache::processCounters();
    EXPECT_EQ(counts.misses - before.misses, 1);
    EXPECT_EQ(counts.cachedFrees - before.cachedFrees, 1);
    EXPECT_EQ(
        counts.cachedBytes - before.cachedBytes, static_cast<int64_t>(kBytes));
    {
      rmm::device_buffer buffer(
          kBytes, stream, cudf::get_current_device_resource_ref());
      EXPECT_EQ(buffer.data(), firstData);
    }
    counts = DeviceAllocationCache::processCounters();
    EXPECT_EQ(counts.hits - before.hits, 1);
    EXPECT_EQ(counts.misses - before.misses, 1);
    EXPECT_EQ(counts.cachedFrees - before.cachedFrees, 2);
  }

  // Outside a scope the buffer takes the cached block and its free is parked:
  // the statistics count it as freed, the cache has not been handed it.
  {
    rmm::device_buffer buffer(
        kBytes, stream, cudf::get_current_device_resource_ref());
    EXPECT_EQ(buffer.data(), firstData);
  }
  EXPECT_EQ(cudfAllocatedBytes(), baseline);
  auto counts = DeviceAllocationCache::processCounters();
  EXPECT_EQ(counts.hits - before.hits, 2);
  EXPECT_EQ(counts.cachedFrees - before.cachedFrees, 2);
  EXPECT_EQ(counts.cachedBytes - before.cachedBytes, 0);
  EXPECT_EQ(counts.uncachedStreamFrees - before.uncachedStreamFrees, 0);

  // The fence releases the free on a release stream, and the cache passes the
  // block on.
  EXPECT_EQ(StreamFencedResource::flushAll(), std::size_t{1});
  counts = DeviceAllocationCache::processCounters();
  EXPECT_EQ(counts.uncachedStreamFrees - before.uncachedStreamFrees, 1);
  EXPECT_EQ(counts.cachedFrees - before.cachedFrees, 2);
  EXPECT_EQ(counts.cachedBytes - before.cachedBytes, 0);
  stream.sync();
}

TEST_F(GpuResourcesTest, allocatedBytesIncludesSeparateOutputResource) {
  auto& config = CudfConfig::getInstance();
  config.memoryResource = "async";
  config.outputMemoryResource = "cuda";
  registerCudf();

  assertTracksAllocations(
      {cudf::get_current_device_resource_ref(), get_output_mr()});
}

// Patch 45: with cudf.memory_statistics_enabled=false registerCudf() installs
// the memory resources without the statistics adaptor, whose lock every
// allocate and deallocate through the wrapped resource takes. Neither adaptor
// is engaged, both resources still serve allocations, and cudfAllocatedBytes()
// reports -1 (statistics unavailable) throughout, the value it reports without
// cuDF. Registering again with the default brings the adaptors and the report
// back.
TEST_F(GpuResourcesTest, memoryStatisticsDisabled) {
  auto& config = CudfConfig::getInstance();
  config.memoryResource = "async";
  config.outputMemoryResource = "cuda";
  config.memoryStatisticsEnabled = false;
  registerCudf();
  ASSERT_TRUE(cudfIsRegistered());

  EXPECT_FALSE(statsMr_.has_value());
  EXPECT_FALSE(outputStatsMr_.has_value());
  ASSERT_TRUE(mr_.has_value());
  ASSERT_TRUE(output_mr_.has_value());
  EXPECT_EQ(cudfAllocatedBytes(), -1);

  auto stream = cudfGlobalStreamPool().get_stream();
  {
    rmm::device_buffer buffer(
        kAllocSize, stream, cudf::get_current_device_resource_ref());
    rmm::device_buffer outputBuffer(kAllocSize, stream, get_output_mr());
    EXPECT_NE(buffer.data(), nullptr);
    EXPECT_NE(outputBuffer.data(), nullptr);
    EXPECT_EQ(cudfAllocatedBytes(), -1);
  }
  stream.sync();
  EXPECT_EQ(cudfAllocatedBytes(), -1);

  unregisterCudf();
  config.memoryStatisticsEnabled = true;
  registerCudf();
  EXPECT_TRUE(statsMr_.has_value());
  EXPECT_TRUE(outputStatsMr_.has_value());
  EXPECT_GE(cudfAllocatedBytes(), 0);
}

// Patch 45: the production configuration leaves cudf.output_mr unset, so
// registerCudf() shares the one resource with the output side. With the key
// off that branch copies the base resource itself rather than the adaptor:
// the copies held by mr_, output_mr_ and cuDF's current device resource must
// share one pool and one registry entry, serve allocations, keep the report
// at -1, and re-registering must still destroy exactly one pool per round
// (availableDeviceMemoryAfterReregistration asserts the same of the default
// path).
TEST_F(GpuResourcesTest, memoryStatisticsDisabledSharedOutput) {
  constexpr size_t kSlackBytes = size_t{64} << 20;
  constexpr int32_t kRounds = 8;
  auto& config = CudfConfig::getInstance();
  config.memoryResource = "async";
  config.outputMemoryResource = "";
  config.memoryStatisticsEnabled = false;
  // The slack read below is the pool's own: a freed buffer counts once the
  // pool has it back. The deferred-free fence (on by default since Patch 149)
  // would keep both frees parked, and the pool would count them as used.
  config.deferredFreeFence = false;

  size_t freeBytes = 0;
  size_t totalBytes = 0;
  for (int32_t round = 0; round < kRounds; ++round) {
    SCOPED_TRACE(fmt::format("round {}", round));
    registerCudf();
    ASSERT_TRUE(cudfIsRegistered());
    EXPECT_FALSE(statsMr_.has_value());
    EXPECT_FALSE(outputStatsMr_.has_value());
    ASSERT_TRUE(mr_.has_value());
    ASSERT_TRUE(output_mr_.has_value());
    EXPECT_EQ(cudfAllocatedBytes(), -1);

    // One allocation through each copy: both are served by the shared pool,
    // whose reserve keeps the freed bytes as slack (unbounded release
    // threshold), and the report stays unavailable.
    auto stream = cudfGlobalStreamPool().get_stream();
    {
      rmm::device_buffer buffer(
          kSlackBytes, stream, cudf::get_current_device_resource_ref());
      rmm::device_buffer outputBuffer(kAllocSize, stream, get_output_mr());
      EXPECT_NE(buffer.data(), nullptr);
      EXPECT_NE(outputBuffer.data(), nullptr);
      EXPECT_EQ(cudfAllocatedBytes(), -1);
    }
    stream.sync();
    EXPECT_EQ(cudfAllocatedBytes(), -1);
    ASSERT_EQ(cudaMemGetInfo(&freeBytes, &totalBytes), cudaSuccess);
    const auto available = availableDeviceMemoryBytes();
    EXPECT_GE(available, freeBytes + kSlackBytes / 2);
    EXPECT_LE(available, totalBytes);
    // Destroys the pool; its reserved bytes go back to the device.
    unregisterCudf();
  }

  // cuDF's current device resource keeps only the last round's pool alive, so
  // at most one pool's slack (kSlackBytes + kAllocSize, which the pool rounds
  // up to its growth step: 96 MiB observed) may be reported, not the kRounds
  // pools' worth: the copies shared one pool and one registry entry,
  // destroyed together once per round.
  ASSERT_EQ(cudaMemGetInfo(&freeBytes, &totalBytes), cudaSuccess);
  const auto available = availableDeviceMemoryBytes();
  EXPECT_GT(available, 0u);
  EXPECT_LT(available, freeBytes + 2 * kSlackBytes);
}

TEST_F(GpuResourcesTest, availableDeviceMemoryIsBounded) {
  auto& config = CudfConfig::getInstance();
  config.memoryResource = "async";
  registerCudf();

  size_t freeBytes = 0;
  size_t totalBytes = 0;
  ASSERT_EQ(cudaMemGetInfo(&freeBytes, &totalBytes), cudaSuccess);
  // Free device memory plus the async pool's reserved-but-unused slack: never
  // more than the device holds, and the CUDA context's own footprint is never
  // part of it, so the device is always "low" against the whole of it.
  const auto available = availableDeviceMemoryBytes();
  EXPECT_GT(available, 0u);
  EXPECT_LE(available, totalBytes);
  EXPECT_FALSE(deviceMemoryLow(0.0));
  EXPECT_TRUE(deviceMemoryLow(1.0));
}

// A pool leaves the accounting together with the resource that owns it.
// cudaMemPoolGetAttribute on a destroyed pool does not fail cleanly: it reads
// the driver memory of the dead pool and crashed in cuMemPoolGetAttribute once
// that memory had been reused, so the pools of earlier registrations must never
// be queried again, nor may their stale counters be added to the free bytes.
TEST_F(GpuResourcesTest, availableDeviceMemoryAfterReregistration) {
  constexpr size_t kSlackBytes = size_t{64} << 20;
  constexpr int32_t kRounds = 16;
  auto& config = CudfConfig::getInstance();
  config.memoryResource = "async";
  // The free below has to reach the pool to become its slack. The
  // deferred-free fence (on by default since Patch 149) would keep it parked,
  // and the pool would count the buffer as used.
  config.deferredFreeFence = false;

  size_t freeBytes = 0;
  size_t totalBytes = 0;
  for (int32_t round = 0; round < kRounds; ++round) {
    SCOPED_TRACE(fmt::format("round {}", round));
    registerCudf();
    // Allocate and free through the pool: the freed bytes stay reserved in the
    // pool (unbounded release threshold) and count as available slack.
    auto stream = cudfGlobalStreamPool().get_stream();
    {
      rmm::device_buffer buffer(
          kSlackBytes, stream, cudf::get_current_device_resource_ref());
    }
    stream.sync();
    ASSERT_EQ(cudaMemGetInfo(&freeBytes, &totalBytes), cudaSuccess);
    const auto available = availableDeviceMemoryBytes();
    EXPECT_GE(available, freeBytes + kSlackBytes / 2);
    EXPECT_LE(available, totalBytes);
    // Destroys the pool; its reserved bytes go back to the device.
    unregisterCudf();
  }

  // Every pool but the last is destroyed (cuDF's current device resource keeps
  // the last one alive until the next registration replaces it), so at most
  // one pool's slack may be reported, not the kRounds x kSlackBytes the
  // destroyed pools held.
  ASSERT_EQ(cudaMemGetInfo(&freeBytes, &totalBytes), cudaSuccess);
  const auto available = availableDeviceMemoryBytes();
  EXPECT_GT(available, 0u);
  EXPECT_LT(available, freeBytes + kSlackBytes + kSlackBytes / 2);
}


// Patch 105: the thread's stream pool is grown once, with the growth attempts
// counted; a thread that already grew it makes no further attempt.
TEST_F(GpuResourcesTest, threadStreamPoolIsGrownOncePerThread) {
  auto& config = CudfConfig::getInstance();
  config.streamPoolPregrowEnabled = true;
  config.streamPoolWaitMaxMs = 1'000;
  onFreshThread([&] {
    const auto before = streamPoolCounters();
    ASSERT_TRUE(ensureThreadStreamPool());
    ASSERT_TRUE(ensureThreadStreamPool());
    const auto after = streamPoolCounters();
    EXPECT_EQ(after.threads, before.threads + 1);
    EXPECT_EQ(after.attempts, before.attempts + 1);
    EXPECT_EQ(after.failures, before.failures);
    EXPECT_EQ(after.gaveUp, before.gaveUp);
    // The pool holds its maximum: more distinct streams than this cannot be
    // had, and asking for them creates none.
    const auto streams =
        cudf::detail::current_cuda_stream_pool().get_streams(256);
    std::unordered_set<cudaStream_t> distinct;
    for (const auto& stream : streams) {
      distinct.insert(stream.get());
    }
    EXPECT_GE(distinct.size(), 1);
    EXPECT_LE(distinct.size(), 256);
    EXPECT_EQ(streamPoolCounters().attempts, after.attempts);
  });
}

// Patch 105: a refused creation is retried after a synchronisation and trim,
// and the wait is bounded.
TEST_F(GpuResourcesTest, threadStreamPoolRetriesRefusedCreations) {
  auto& config = CudfConfig::getInstance();
  config.streamPoolPregrowEnabled = true;
  config.streamPoolWaitMaxMs = 2'000;
  onFreshThread([&] {
    const auto before = streamPoolCounters();
    setStreamPoolGrowthFailuresForTesting(2);
    const auto start = std::chrono::steady_clock::now();
    ASSERT_TRUE(ensureThreadStreamPool());
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - start)
                             .count();
    const auto after = streamPoolCounters();
    EXPECT_EQ(after.attempts, before.attempts + 3);
    EXPECT_EQ(after.failures, before.failures + 2);
    EXPECT_EQ(after.threads, before.threads + 1);
    EXPECT_EQ(after.gaveUp, before.gaveUp);
    EXPECT_GE(after.waitedMs, before.waitedMs + 100);
    EXPECT_LT(after.waitedMs, before.waitedMs + 2'000);
    EXPECT_GE(elapsed, 100);
    EXPECT_LT(elapsed, 2'000);
  });
}

// Patch 105: after the wait the thread goes on without the streams and the
// next call tries again (and succeeds once the device gives the memory).
TEST_F(GpuResourcesTest, threadStreamPoolGivesUpAfterTheWaitAndRetriesLater) {
  auto& config = CudfConfig::getInstance();
  config.streamPoolPregrowEnabled = true;
  config.streamPoolWaitMaxMs = 200;
  onFreshThread([&] {
    const auto before = streamPoolCounters();
    setStreamPoolGrowthFailuresForTesting(1'000);
    ASSERT_FALSE(ensureThreadStreamPool());
    auto after = streamPoolCounters();
    EXPECT_EQ(after.gaveUp, before.gaveUp + 1);
    EXPECT_GE(after.waitedMs, before.waitedMs + 200);
    EXPECT_EQ(after.threads, before.threads);
    EXPECT_GE(after.attempts, before.attempts + 4); // 200 ms in 50 ms steps
    setStreamPoolGrowthFailuresForTesting(0);
    ASSERT_TRUE(ensureThreadStreamPool());
    after = streamPoolCounters();
    EXPECT_EQ(after.threads, before.threads + 1);
    EXPECT_EQ(after.gaveUp, before.gaveUp + 1);
  });
}

// Patch 105: switched off, nothing is grown and nothing is counted.
TEST_F(GpuResourcesTest, threadStreamPoolPregrowDisabled) {
  auto& config = CudfConfig::getInstance();
  config.streamPoolPregrowEnabled = false;
  onFreshThread([&] {
    const auto before = streamPoolCounters();
    setStreamPoolGrowthFailuresForTesting(1);
    ASSERT_FALSE(ensureThreadStreamPool());
    const auto after = streamPoolCounters();
    EXPECT_EQ(after.attempts, before.attempts);
    EXPECT_EQ(after.failures, before.failures);
    setStreamPoolGrowthFailuresForTesting(0);
  });
}

// Patch 105: releaseIdleDeviceMemoryNow() synchronises and trims without a
// registered cuDF and with one, and leaves the device usable.
TEST_F(GpuResourcesTest, releaseIdleDeviceMemoryNowIsSafe) {
  releaseIdleDeviceMemoryNow();
  auto& config = CudfConfig::getInstance();
  config.memoryResource = "async";
  registerCudf();
  {
    auto stream = cudfGlobalStreamPool().get_stream();
    rmm::device_buffer buffer(kAllocSize, stream);
    releaseIdleDeviceMemoryNow();
    ASSERT_EQ(
        cudaMemsetAsync(buffer.data(), 0, kAllocSize, stream.get()),
        cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
  }
  releaseIdleDeviceMemoryNow();
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}


// Patch 106: outside a driver thread nothing is cancelled; the testing
// override stands in for a driver whose task was aborted.
TEST_F(GpuResourcesTest, currentTaskCancelledOutsideDriversIsFalse) {
  EXPECT_FALSE(currentTaskCancelled());
  setTaskCancelledForTesting(true);
  EXPECT_TRUE(currentTaskCancelled());
  setTaskCancelledForTesting(false);
  EXPECT_FALSE(currentTaskCancelled());
  setTaskCancelledForTesting(std::nullopt);
  EXPECT_FALSE(currentTaskCancelled());
}

// Patch 106: the retry adaptor raises a refusal at once for a cancelled task
// instead of retrying for cudf.device_alloc_retry_max_ms.
TEST_F(GpuResourcesTest, retriesStopAtOnceForACancelledTask) {
  cudaFree(nullptr);
  auto& config = CudfConfig::getInstance();
  const auto savedMaxMs = config.deviceAllocRetryMaxMs;
  config.deviceAllocRetryMaxMs = 2'000;
  SCOPE_EXIT {
    config.deviceAllocRetryMaxMs = savedMaxMs;
    setTaskCancelledForTesting(std::nullopt);
  };
  constexpr std::size_t kBytes = 1 << 20;
  ThrowingDeviceResource device{8 << 20};
  device.failAll(true);
  auto mr = withDeviceAllocationRetry(AnyDeviceResource(device));
  auto stream = cudfGlobalStreamPool().get_stream();

  setTaskCancelledForTesting(true);
  const auto skippedBefore = cancelledTaskWaitsSkipped();
  const auto start = std::chrono::steady_clock::now();
  EXPECT_THROW(mr.allocate(stream, kBytes, 256), rmm::out_of_memory);
  EXPECT_LT(elapsedMs(start), 500) << "retried although the task is cancelled";
  EXPECT_GE(cancelledTaskWaitsSkipped(), skippedBefore + 1);

  // The same refusal is retried for the budget while the task runs.
  setTaskCancelledForTesting(false);
  const auto start2 = std::chrono::steady_clock::now();
  EXPECT_THROW(mr.allocate(stream, kBytes, 256), rmm::out_of_memory);
  EXPECT_GE(elapsedMs(start2), 1'000) << "did not retry for a live task";
}

// Patch 106: the failover rethrows the refusal of a cancelled task (no managed
// memory for a dying query) and counts it.
TEST_F(GpuResourcesTest, failoverRefusesACancelledTask) {
  cudaFree(nullptr);
  auto& config = CudfConfig::getInstance();
  const auto savedMaxMs = config.deviceAllocRetryMaxMs;
  config.deviceAllocRetryMaxMs = 1'000;
  SCOPE_EXIT {
    config.deviceAllocRetryMaxMs = savedMaxMs;
    setTaskCancelledForTesting(std::nullopt);
    setDeviceAllocationRetryEnabledForThread(true);
  };
  letRefusalEpisodesExpire();
  constexpr std::size_t kBytes = 1 << 20;
  ThrowingDeviceResource device{8 << 20};
  device.failAll(true);
  auto options = testFailoverOptions();
  options.waitMs = 0; // a live task would fall over at once
  ManagedFailoverResource failover{AnyDeviceResource(device), options};
  auto stream = cudfGlobalStreamPool().get_stream();
  warmFallback(failover, stream);
  const auto before = failover.counters();

  setTaskCancelledForTesting(true);
  EXPECT_THROW(failover.allocate(stream, kBytes, 256), rmm::out_of_memory);
  auto after = failover.counters();
  EXPECT_EQ(after.cancelledTask, before.cancelledTask + 1);
  EXPECT_EQ(after.allocations, before.allocations);

  // A live task is served from managed memory as before.
  setTaskCancelledForTesting(false);
  void* ptr = failover.allocate(stream, kBytes, 256);
  EXPECT_TRUE(isManagedPointer(ptr));
  after = failover.counters();
  EXPECT_EQ(after.allocations, before.allocations + 1);
  failover.deallocate(stream, ptr, kBytes, 256);
}

// Patch 106: the stream pool growth does not wait for a cancelled task.
TEST_F(GpuResourcesTest, threadStreamPoolDoesNotWaitForACancelledTask) {
  auto& config = CudfConfig::getInstance();
  config.streamPoolPregrowEnabled = true;
  config.streamPoolWaitMaxMs = 5'000;
  onFreshThread([&] {
    setStreamPoolGrowthFailuresForTesting(1'000);
    setTaskCancelledForTesting(true);
    const auto before = streamPoolCounters();
    const auto start = std::chrono::steady_clock::now();
    ASSERT_FALSE(ensureThreadStreamPool());
    EXPECT_LT(elapsedMs(start), 1'000);
    const auto after = streamPoolCounters();
    EXPECT_EQ(after.gaveUp, before.gaveUp + 1);
    EXPECT_EQ(after.threads, before.threads);
    setStreamPoolGrowthFailuresForTesting(0);
    setTaskCancelledForTesting(std::nullopt);
    ASSERT_TRUE(ensureThreadStreamPool());
  });
}

} // namespace
} // namespace facebook::velox::cudf_velox
