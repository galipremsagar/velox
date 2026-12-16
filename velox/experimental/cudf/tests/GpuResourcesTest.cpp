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
#include "velox/experimental/cudf/exec/CudfJoinMatchTracker.h"
#include "velox/experimental/cudf/exec/CudfJoinReadTracker.h"
#include "velox/experimental/cudf/exec/DeviceAllocationCache.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/ToCudf.h"

#include "velox/exec/tests/utils/OperatorTestBase.h"

#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime.h>

#include <folly/ScopeGuard.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <latch>
#include <string>
#include <vector>

using namespace facebook::velox;
using namespace facebook::velox::exec::test;

namespace facebook::velox::cudf_velox {
namespace {

class StreamGate {
 public:
  explicit StreamGate(cuda::stream_ref stream) : stream_(stream) {}

  cudaError_t block() {
    return cudaLaunchHostFunc(
        stream_.get(),
        [](void* data) { static_cast<std::atomic<bool>*>(data)->wait(false); },
        &released_);
  }

  template <typename Wait>
  void expectBlocked(Wait wait) {
    std::latch started{1};
    auto waiter = std::async(std::launch::async, [&] {
      started.count_down();
      wait();
    });
    started.wait();
    EXPECT_EQ(
        waiter.wait_for(std::chrono::milliseconds(100)),
        std::future_status::timeout);
    release();
    waiter.get();
  }

  ~StreamGate() {
    release();
    stream_.sync(); // The callback must finish before released_ is destroyed.
  }

 private:
  void release() {
    released_.store(true);
    released_.notify_one();
  }

  cuda::stream_ref stream_;
  std::atomic<bool> released_{false};
};

TEST(CudfJoinReadTrackerTest, waitsForInFlightRead) {
  auto stream = cudfGlobalStreamPool().get_stream();
  CudfJoinReadTracker tracker;
  StreamGate gate(stream);
  {
    auto readGuard = tracker.beginRead(stream);
    ASSERT_EQ(gate.block(), cudaSuccess);
  }
  gate.expectBlocked([&] { tracker.waitForCompletion(); });
}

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
  }

  void TearDown() override {
    unregisterCudf();
    auto& config = CudfConfig::getInstance();
    config.memoryResource = savedMemoryResource_;
    config.outputMemoryResource = savedOutputMemoryResource_;
    OperatorTestBase::TearDown();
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
};

TEST_F(GpuResourcesTest, crossStreamMergeOrdersPeerReadAndFree) {
  registerCudf();
  auto& pool = cudfGlobalStreamPool();
  auto mergeStream = pool.get_stream();
  auto peerStream = pool.get_stream();
  if (peerStream.get() == mergeStream.get()) {
    GTEST_SKIP() << "Requires distinct CUDA streams";
  }
  auto mr = rmm::mr::get_current_device_resource_ref();
  CudfJoinMatchTracker tracker(512, mergeStream, mr);
  CudfJoinMatchTracker peer(512, peerStream, mr);
  // Initialize the OR kernel and allocator before delaying either stream.
  peerStream.sync();
  tracker.merge(peer, mergeStream, mr);
  mergeStream.sync();
  for (bool delayPeer : {true, false}) {
    SCOPED_TRACE(delayPeer ? "peer write before OR" : "OR before peer free");
    auto producer = delayPeer ? peerStream : mergeStream;
    auto consumer = delayPeer ? mergeStream : peerStream;
    StreamGate gate(producer);
    ASSERT_EQ(gate.block(), cudaSuccess);
    gate.expectBlocked([&] {
      tracker.merge(peer, mergeStream, mr);
      consumer.sync();
    });
  }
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

TEST_F(GpuResourcesTest, cachedAsyncKeepsBlocksOnTheFreeingStream) {
  CudfConfig::getInstance().memoryResource = "cached_async";
  registerCudf();
  auto mr = cudf::get_current_device_resource_ref();
  auto streams = cudfGlobalStreamPool().get_streams(2);
  if (streams[0] == streams[1]) {
    GTEST_SKIP() << "Requires two distinct CUDA streams";
  }
  constexpr size_t kBytes = 1 << 20;
  const auto baseline = cudfAllocatedBytes();
  const auto hits = DeviceAllocationCache::processCounters().hits;
  void* first;
  {
    rmm::device_buffer buffer(kBytes, streams[0], mr);
    first = buffer.data();
    ASSERT_EQ(
        cudaMemsetAsync(first, 17, kBytes, streams[0].get()), cudaSuccess);
    EXPECT_EQ(cudfAllocatedBytes(), baseline + kBytes);
  }
  EXPECT_EQ(cudfAllocatedBytes(), baseline);
  {
    rmm::device_buffer other(kBytes, streams[1], mr);
    EXPECT_NE(other.data(), first);
    rmm::device_buffer reused(kBytes, streams[0], mr);
    EXPECT_EQ(reused.data(), first);
    EXPECT_EQ(DeviceAllocationCache::processCounters().hits, hits + 1);
    ASSERT_EQ(
        cudaMemsetAsync(reused.data(), 42, kBytes, streams[0].get()),
        cudaSuccess);
    streams[0].sync();
    std::vector<uint8_t> host(kBytes);
    ASSERT_EQ(
        cudaMemcpy(host.data(), first, kBytes, cudaMemcpyDeviceToHost),
        cudaSuccess);
    EXPECT_TRUE(
        std::ranges::all_of(host, [](uint8_t value) { return value == 42; }));
  }
  EXPECT_EQ(cudfAllocatedBytes(), baseline);
  EXPECT_GE(DeviceAllocationCache::processCachedBytes(), 2 * kBytes);
  DeviceAllocationCache::flushAll();
  EXPECT_EQ(DeviceAllocationCache::processCachedBytes(), 0);
}

TEST_F(GpuResourcesTest, unregisterReleasesCachedBlocks) {
  CudfConfig::getInstance().memoryResource = "cached_async";
  registerCudf();
  {
    auto stream = cudfGlobalStreamPool().get_stream();
    if (stream.get() == nullptr || stream.get() == cudaStreamLegacy ||
        stream.get() == cudaStreamPerThread) {
      GTEST_SKIP() << "The debug stream pool has no cacheable streams";
    }
    rmm::device_buffer buffer(1024, stream, get_output_mr());
  }
  EXPECT_GE(DeviceAllocationCache::processCachedBytes(), 1024);
  unregisterCudf();
  EXPECT_EQ(DeviceAllocationCache::processCachedBytes(), 0);
  EXPECT_EQ(DeviceAllocationCache::processCounters().numStreams, 0);
}

TEST_F(GpuResourcesTest, cachedAsyncRegistrationCanRetry) {
  auto marker = createMemoryResource("cuda", 0);
  auto original = cudf::set_current_device_resource(marker);
  SCOPE_EXIT {
    cudf::set_current_device_resource(std::move(original));
  };
  auto& config = CudfConfig::getInstance();
  config.memoryResource = "cached_async";
  config.outputMemoryResource = "invalid";
  const auto adapters = exec::DriverFactory::adapters.size();
  EXPECT_THROW(registerCudf(), VeloxException);
  EXPECT_FALSE(cudfIsRegistered());
  EXPECT_EQ(cudfAllocatedBytes(), -1);
  EXPECT_EQ(exec::DriverFactory::adapters.size(), adapters);
  EXPECT_TRUE(cudf::get_current_device_resource_ref() == marker);

  config.outputMemoryResource.clear();
  registerCudf();
  registerCudf();
  EXPECT_EQ(exec::DriverFactory::adapters.size(), adapters + 1);
  unregisterCudf();
  EXPECT_EQ(exec::DriverFactory::adapters.size(), adapters);
  EXPECT_TRUE(cudf::get_current_device_resource_ref() == marker);
}

TEST_F(GpuResourcesTest, unregisterCachedAsyncFromAnotherDevice) {
  if (rmm::get_num_cuda_devices() < 2) {
    GTEST_SKIP() << "Requires two GPUs";
  }
  const auto device = rmm::get_current_cuda_device();
  const rmm::cuda_device_id other{device.value() == 0 ? 1 : 0};
  auto marker = createMemoryResource("cuda", 0);
  auto original = cudf::set_current_device_resource(marker);
  SCOPE_EXIT {
    cudf::set_current_device_resource(std::move(original));
  };

  for (const bool separateOutput : {false, true}) {
    SCOPED_TRACE(separateOutput);
    auto& config = CudfConfig::getInstance();
    config.memoryResource = separateOutput ? "async" : "cached_async";
    config.outputMemoryResource = separateOutput ? "cached_async" : "";
    registerCudf();
    {
      auto stream = cudfGlobalStreamPool().get_stream();
      rmm::device_buffer buffer(1024, stream, get_output_mr());
    }
    {
      const rmm::cuda_set_device_raii guard(other);
      unregisterCudf();
      EXPECT_EQ(rmm::get_current_cuda_device(), other);
      EXPECT_EQ(DeviceAllocationCache::processCachedBytes(), 0);
      EXPECT_EQ(DeviceAllocationCache::processCounters().numStreams, 0);
    }
    EXPECT_TRUE(cudf::get_current_device_resource_ref() == marker);
  }
}

TEST_F(GpuResourcesTest, cachedAsyncFlushAcrossDevices) {
  if (rmm::get_num_cuda_devices() < 2) {
    GTEST_SKIP() << "Requires two GPUs";
  }
  const auto device = rmm::get_current_cuda_device();
  const rmm::cuda_device_id other{device.value() == 0 ? 1 : 0};
  auto first = createMemoryResource("cached_async", 0);
  {
    auto stream = cudfGlobalStreamPool().get_stream();
    if (stream.get() == nullptr || stream.get() == cudaStreamLegacy ||
        stream.get() == cudaStreamPerThread) {
      GTEST_SKIP() << "The debug stream pool has no cacheable streams";
    }
    rmm::device_buffer buffer(1'024, stream, first);
  }
  {
    const rmm::cuda_set_device_raii guard(other);
    auto second = createMemoryResource("cached_async", 0);
    {
      auto stream = cudfGlobalStreamPool().get_stream();
      rmm::device_buffer buffer(2'048, stream, second);
    }
    EXPECT_EQ(DeviceAllocationCache::processCachedBytes(), 3'072);
    EXPECT_EQ(DeviceAllocationCache::flushAll(), 2);
    EXPECT_EQ(DeviceAllocationCache::processCachedBytes(), 0);
    EXPECT_EQ(rmm::get_current_cuda_device(), other);
  }
  EXPECT_EQ(rmm::get_current_cuda_device(), device);
}

TEST_F(GpuResourcesTest, cachedAsyncHonorsExternalResourceReplacement) {
  auto original =
      cudf::set_current_device_resource(createMemoryResource("async", 0));
  SCOPE_EXIT {
    cudf::set_current_device_resource(std::move(original));
  };
  CudfConfig::getInstance().memoryResource = "cached_async";
  registerCudf();
  auto external = createMemoryResource("cuda", 0);
  cudf::set_current_device_resource(external);
  unregisterCudf();
  EXPECT_TRUE(cudf::get_current_device_resource_ref() == external);
}

TEST_F(GpuResourcesTest, cachedAsyncSkipsShortLivedStreams) {
  CudfConfig::getInstance().outputMemoryResource = "cached_async";
  registerCudf();
  const auto before = DeviceAllocationCache::processCounters();
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  {
    rmm::device_buffer buffer(1024, cuda::stream_ref{stream}, get_output_mr());
  }
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  const auto after = DeviceAllocationCache::processCounters();
  EXPECT_EQ(after.uncachedStreamFrees, before.uncachedStreamFrees + 1);
  EXPECT_EQ(after.cachedBytes, before.cachedBytes);
}

TEST_F(GpuResourcesTest, allocatedBytesIncludesSeparateOutputResource) {
  auto& config = CudfConfig::getInstance();
  config.memoryResource = "async";
  config.outputMemoryResource = "cuda";
  registerCudf();

  assertTracksAllocations(
      {cudf::get_current_device_resource_ref(), get_output_mr()});
}

} // namespace
} // namespace facebook::velox::cudf_velox
