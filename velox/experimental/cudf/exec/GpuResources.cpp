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

#include "velox/experimental/cudf/CudfDefaultStreamOverload.h"
#include "velox/experimental/cudf/exec/DeviceAllocationCache.h"
#include "velox/experimental/cudf/exec/GpuResources.h"

#include <cudf/detail/utilities/stream_pool.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/prefetch.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/mr/arena_memory_resource.hpp>
#include <rmm/mr/cuda_async_managed_memory_resource.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/managed_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/mr/prefetch_resource_adaptor.hpp>
#include <rmm/process_is_exiting.hpp>

#include <cuda_runtime.h>

#include <common/base/Exceptions.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <string_view>
#include <thread>
#include <unordered_set>

namespace facebook::velox::cudf_velox {

namespace {

std::atomic<int> activeCaches{0};

// Copies held by the statistics adaptor and by cuDF share a cache. A
// cached block is reusable only on the stream that released it.
class CachingDeviceResource {
 public:
  CachingDeviceResource(
      cuda::mr::any_resource<cuda::mr::device_accessible> upstream,
      const DeviceAllocationCache::Options& options);

  [[nodiscard]] void* allocate_sync(std::size_t bytes, std::size_t alignment);
  void
  deallocate_sync(void* ptr, std::size_t bytes, std::size_t alignment) noexcept;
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

 private:
  struct State;
  std::shared_ptr<State> state_;
};

/// Marks CachingDeviceResource as a resource of device-accessible memory.
inline void get_property(
    const CachingDeviceResource&,
    cuda::mr::device_accessible) noexcept {}

struct CachingDeviceResource::State final
    : public DeviceAllocationCache::Upstream {
  State(
      cuda::mr::any_resource<cuda::mr::device_accessible> base,
      const DeviceAllocationCache::Options& options)
      : device(rmm::get_current_cuda_device()),
        upstream(std::move(base)),
        cache(this, options, device.value()) {
    trimmer = std::jthread([this](std::stop_token stop) {
      if (cudaSetDevice(device.value()) != cudaSuccess) {
        return;
      }
      std::mutex mutex;
      std::unique_lock lock(mutex);
      std::condition_variable_any cv;
      while (!stop.stop_requested()) {
        cv.wait_for(lock, stop, std::chrono::seconds(1), [] { return false; });
        if (!stop.stop_requested()) {
          cache.trimIdle(DeviceAllocationCache::nowNs());
        }
      }
    });
    ++activeCaches;
  }

  ~State() override {
    --activeCaches;
  }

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

  void releaseCached(
      DeviceAllocationCache::StreamHandle stream,
      void* ptr,
      std::size_t bytes,
      std::size_t alignment) noexcept override {
    if (!rmm::process_is_exiting()) {
      // Global flushes and the final owning copy can run on any thread.
      const rmm::cuda_set_device_raii guard(device);
      deallocate(stream, ptr, bytes, alignment);
    }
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

  const rmm::cuda_device_id device;
  cuda::mr::any_resource<cuda::mr::device_accessible> upstream;
  // Declared after 'upstream' so that it is destroyed first: its destructor
  // returns the cached blocks while the upstream is still there.
  DeviceAllocationCache cache;
  // Stop and join before the cache and its upstream are destroyed.
  std::jthread trimmer;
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

// cuDF guarantees that pool streams outlive their owning thread. Register
// the streams actually handed out, without forcing a lazy pool to grow or
// assuming a particular LIBCUDF_STREAM_POOL_SIZE.
class CacheableStreamPool final : public cudf::detail::cuda_stream_pool {
 public:
  cuda::stream_ref get_stream() override {
    auto stream = cudf::detail::current_cuda_stream_pool().get_stream();
    remember(stream);
    return stream;
  }

  std::vector<cuda::stream_ref> get_streams(std::size_t count) override {
    auto streams = cudf::detail::current_cuda_stream_pool().get_streams(count);
    for (const auto stream : streams) {
      remember(stream);
    }
    return streams;
  }

 private:
  void remember(cuda::stream_ref stream) {
    if (stream.get() != cudaStreamPerThread &&
        stream.get() != cudaStreamLegacy && stream.get() != nullptr &&
        !registered_.contains(stream.get())) {
      DeviceAllocationCache::addCacheableStream(stream.get());
      registered_.insert(stream.get());
    }
  }

  std::unordered_set<cudaStream_t> registered_;
};

} // namespace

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
    return rmm::mr::cuda_async_memory_resource{};
  } else if (mode == "cached_async") {
    DeviceAllocationCache::Options options;
    size_t freeBytes = 0;
    size_t totalBytes = 0;
    VELOX_CHECK_EQ(
        static_cast<int>(cudaMemGetInfo(&freeBytes, &totalBytes)), 0);
    options.totalBytes = std::min<int64_t>(options.totalBytes, totalBytes / 8);
    return CachingDeviceResource(
        rmm::mr::cuda_async_memory_resource{}, options);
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
      "\nExpecting: cuda, pool, async, cached_async, arena, managed, prefetch_managed, " +
      "managed_pool, prefetch_managed_pool, managed_async, prefetch_managed_async");
}

cudf::detail::cuda_stream_pool& cudfGlobalStreamPool() {
  if (activeCaches.load(std::memory_order_relaxed) == 0) {
    return cudf::detail::current_cuda_stream_pool();
  }
  static thread_local CacheableStreamPool pool;
  return pool;
}

namespace {

// Device owning the registration-time primary context
int cudfContextDevice = -1;

} // namespace

void setCudfContextDevice(int device) {
  cudfContextDevice = device;
}

void ensureCudaContextForThread() {
  // Device is recorded by setCudfContextDevice() from registerCudf().
  VELOX_CHECK_GE(
      cudfContextDevice,
      0,
      "cuDF is not yet registered. Please call registerCudf() first.");
  static thread_local int threadDevice = -1;
  if (threadDevice == cudfContextDevice) {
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
  if (!statsMr_.has_value()) {
    return -1;
  }
  int64_t bytes = statsMr_->get_bytes_counter().value;
  if (outputStatsMr_.has_value()) {
    bytes += outputStatsMr_->get_bytes_counter().value;
  }
  return bytes;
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
