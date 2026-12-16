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

// Tests of libcudf's pinned host memory resource as velox-cudf uses it from
// many driver threads: small pinned blocks are served by a per-thread cache
// and the stream wait after a host allocation is skipped when the block is
// known to be unused.

#include <cudf/column/column.hpp>
#include <cudf/filling.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/pinned_memory.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace facebook::velox::cudf_velox {
namespace {

constexpr size_t kAlignment = 256;

bool smallBlockCacheEnabled() {
  const char* value = std::getenv("LIBCUDF_PINNED_SMALL_CACHE");
  if (value == nullptr) {
    return true;
  }
  const std::string text{value};
  return text == "1" || text == "ON" || text == "on" || text == "true" ||
      text == "TRUE" || text == "True";
}

// A CUDA stream of its own, destroyed with the object.
class TestStream {
 public:
  TestStream() {
    const auto status =
        cudaStreamCreateWithFlags(&handle_, cudaStreamNonBlocking);
    if (status != cudaSuccess) {
      throw std::runtime_error("cudaStreamCreateWithFlags failed");
    }
  }

  TestStream(const TestStream&) = delete;
  TestStream& operator=(const TestStream&) = delete;

  ~TestStream() {
    (void)cudaStreamSynchronize(handle_);
    (void)cudaStreamDestroy(handle_);
  }

  cudaStream_t handle() const {
    return handle_;
  }

  cuda::stream_ref ref() const {
    return cuda::stream_ref{handle_};
  }

 private:
  cudaStream_t handle_{nullptr};
};

// A block freed while a copy that reads it is still queued must not be handed
// out again before that copy has run.
TEST(PinnedHostAllocationTest, freedBlockIsNotReusedBeforeQueuedWork) {
  if (!smallBlockCacheEnabled()) {
    GTEST_SKIP() << "the small-block cache is disabled";
  }
  auto mr = cudf::get_pinned_memory_resource();
  TestStream stream;
  const auto streamRef = stream.ref();
  constexpr size_t kBytes = 4'096;
  constexpr int kRounds = 40;

  rmm::device_buffer busy(
      size_t{1} << 30, streamRef, cudf::get_current_device_resource_ref());
  for (int round = 0; round < kRounds; ++round) {
    rmm::device_buffer target(
        kBytes, streamRef, cudf::get_current_device_resource_ref());
    // Work that keeps the stream busy in front of the copy.
    for (int i = 0; i < 6; ++i) {
      ASSERT_EQ(
          cudaMemsetAsync(busy.data(), i, busy.size(), stream.handle()),
          cudaSuccess);
    }
    auto* source =
        static_cast<uint8_t*>(mr.allocate(streamRef, kBytes, kAlignment));
    std::memset(source, 0xA5, kBytes);
    ASSERT_EQ(
        cudaMemcpyAsync(
            target.data(),
            source,
            kBytes,
            cudaMemcpyHostToDevice,
            stream.handle()),
        cudaSuccess);
    mr.deallocate(streamRef, source, kBytes, kAlignment);

    // Churn through far more blocks of the same size than the cache parks
    // before it recycles, overwriting each one.
    for (int i = 0; i < 2'000; ++i) {
      auto* block =
          static_cast<uint8_t*>(mr.allocate(streamRef, kBytes, kAlignment));
      std::memset(block, 0x5A, kBytes);
      mr.deallocate(streamRef, block, kBytes, kAlignment);
    }

    std::vector<uint8_t> result(kBytes);
    ASSERT_EQ(cudaStreamSynchronize(stream.handle()), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(
            result.data(), target.data(), kBytes, cudaMemcpyDeviceToHost),
        cudaSuccess);
    for (size_t i = 0; i < kBytes; ++i) {
      ASSERT_EQ(result[i], 0xA5) << "round " << round << " byte " << i;
    }
  }
}

struct LiveBlock {
  uint8_t* data;
  size_t bytes;
  uint64_t tag;
  cudaStream_t stream;
};

void fill(const LiveBlock& block) {
  if (block.bytes < sizeof(uint64_t)) {
    return;
  }
  const auto words = block.bytes / sizeof(uint64_t);
  auto* data = reinterpret_cast<uint64_t*>(block.data);
  data[0] = block.tag;
  data[words / 2] = block.tag;
  data[words - 1] = block.tag;
}

bool intact(const LiveBlock& block) {
  if (block.bytes < sizeof(uint64_t)) {
    return true;
  }
  const auto words = block.bytes / sizeof(uint64_t);
  const auto* data = reinterpret_cast<const uint64_t*>(block.data);
  return data[0] == block.tag && data[words / 2] == block.tag &&
      data[words - 1] == block.tag;
}

// Many threads, each on its own stream, allocate and free blocks of every
// size; one block in eight is freed by another thread. No two live blocks
// may overlap.
TEST(PinnedHostAllocationTest, concurrentThreadsGetDistinctBlocks) {
  auto mr = cudf::get_pinned_memory_resource();
  constexpr int kThreads = 16;
  constexpr int kIterations = 40'000;
  std::mutex handoffMutex;
  std::vector<LiveBlock> handoff;
  std::atomic<uint64_t> corrupted{0};
  std::atomic<uint64_t> misaligned{0};

  auto release = [&](const LiveBlock& block) {
    if (!intact(block)) {
      ++corrupted;
    }
    mr.deallocate(
        cuda::stream_ref{block.stream}, block.data, block.bytes, kAlignment);
  };

  std::vector<std::unique_ptr<TestStream>> streams;
  for (int i = 0; i < kThreads; ++i) {
    streams.push_back(std::make_unique<TestStream>());
  }
  std::vector<std::thread> threads;
  for (int threadIndex = 0; threadIndex < kThreads; ++threadIndex) {
    threads.emplace_back([&, threadIndex] {
      std::mt19937_64 rng(977 + threadIndex);
      std::vector<LiveBlock> mine;
      uint64_t sequence = 0;
      const auto stream = streams[threadIndex]->handle();
      for (int i = 0; i < kIterations; ++i) {
        const auto random = rng();
        if (mine.size() < 32 && (random & 3) != 0) {
          size_t bytes;
          switch ((random >> 8) % 10) {
            case 0:
              bytes = 1 + (random >> 16) % 16;
              break;
            case 1:
            case 2:
            case 3:
            case 4:
            case 5:
              bytes = 16 + (random >> 16) % 2'048;
              break;
            case 6:
            case 7:
              bytes = 2'048 + (random >> 16) % 100'000;
              break;
            case 8:
              bytes = 100'000 + (random >> 16) % 900'000;
              break;
            default:
              // Larger than the cache serves: the pool.
              bytes = (size_t{1} << 20) + 1 + (random >> 16) % 3'000'000;
          }
          LiveBlock block{
              static_cast<uint8_t*>(
                  mr.allocate(cuda::stream_ref{stream}, bytes, kAlignment)),
              bytes,
              (uint64_t(threadIndex) << 48) | ++sequence,
              stream};
          if ((reinterpret_cast<uintptr_t>(block.data) & (kAlignment - 1)) !=
              0) {
            ++misaligned;
          }
          fill(block);
          mine.push_back(block);
        } else if (!mine.empty()) {
          const auto victim = (random >> 8) % mine.size();
          const auto block = mine[victim];
          mine[victim] = mine.back();
          mine.pop_back();
          if (((random >> 24) & 7) == 0) {
            std::lock_guard<std::mutex> lock(handoffMutex);
            handoff.push_back(block);
          } else {
            release(block);
          }
        }
        if ((random & 0x3ff) == 0) {
          std::vector<LiveBlock> taken;
          {
            std::lock_guard<std::mutex> lock(handoffMutex);
            taken.swap(handoff);
          }
          for (const auto& block : taken) {
            release(block);
          }
        }
      }
      for (const auto& block : mine) {
        release(block);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  for (const auto& block : handoff) {
    release(block);
  }
  EXPECT_EQ(corrupted.load(), 0);
  EXPECT_EQ(misaligned.load(), 0);
}

// Threads that exit leave blocks parked for their stream; later threads on
// the same stream must be able to keep allocating without the pinned memory
// in use growing with every thread.
TEST(PinnedHostAllocationTest, shortLivedThreads) {
  auto mr = cudf::get_pinned_memory_resource();
  TestStream stream;
  const auto streamRef = stream.ref();
  std::atomic<uint64_t> corrupted{0};
  for (int round = 0; round < 300; ++round) {
    std::thread([&] {
      std::vector<LiveBlock> blocks;
      for (int i = 0; i < 200; ++i) {
        const size_t bytes = 64 + i * 53;
        LiveBlock block{
            static_cast<uint8_t*>(mr.allocate(streamRef, bytes, kAlignment)),
            bytes,
            uint64_t(i) + 1,
            stream.handle()};
        fill(block);
        blocks.push_back(block);
      }
      for (const auto& block : blocks) {
        if (!intact(block)) {
          ++corrupted;
        }
        mr.deallocate(streamRef, block.data, block.bytes, kAlignment);
      }
    }).join();
  }
  EXPECT_EQ(corrupted.load(), 0);
}

// The synchronous calls, as the scan's staging buffers and the page output
// use them: allocate on a stream or synchronously, free synchronously,
// possibly on another thread.
TEST(PinnedHostAllocationTest, synchronousCalls) {
  auto mr = cudf::get_pinned_memory_resource();
  TestStream stream;
  std::vector<LiveBlock> blocks;
  for (int i = 0; i < 2'000; ++i) {
    const size_t bytes = 100 + (i % 97) * 4'099;
    auto* data = static_cast<uint8_t*>(
        (i % 2) == 0 ? mr.allocate(stream.ref(), bytes, kAlignment)
                     : mr.allocate_sync(bytes, 64));
    LiveBlock block{data, bytes, uint64_t(i) + 1, nullptr};
    fill(block);
    blocks.push_back(block);
  }
  uint64_t corrupted = 0;
  std::thread([&] {
    for (size_t i = 0; i < blocks.size(); ++i) {
      if (!intact(blocks[i])) {
        ++corrupted;
      }
      mr.deallocate_sync(
          blocks[i].data, blocks[i].bytes, (i % 2) == 0 ? kAlignment : 64);
    }
  }).join();
  EXPECT_EQ(corrupted, 0);
}

// libcudf calls that build scalars, device views and staging buffers on every
// call, from many threads at once, each thread on its own stream. The results
// are read back on the host: a missing wait shows up as a wrong sum.
TEST(PinnedHostAllocationTest, libcudfCallsFromManyThreads) {
  constexpr int kThreads = 16;
  constexpr int kIterations = 1'500;
  std::atomic<uint64_t> wrong{0};
  std::vector<std::unique_ptr<TestStream>> streams;
  for (int i = 0; i < kThreads; ++i) {
    streams.push_back(std::make_unique<TestStream>());
  }
  std::vector<std::thread> threads;
  for (int threadIndex = 0; threadIndex < kThreads; ++threadIndex) {
    threads.emplace_back([&, threadIndex] {
      const auto stream = streams[threadIndex]->ref();
      auto mr = cudf::get_current_device_resource_ref();
      std::mt19937_64 rng(31 + threadIndex);
      for (int i = 0; i < kIterations; ++i) {
        const int64_t rows = 1 + rng() % 50'000;
        const int64_t first = rng() % 1'000;
        const cudf::numeric_scalar<int64_t> init(first, true, stream, mr);
        const auto column = cudf::sequence(rows, init, stream, mr);
        const auto sum = cudf::reduce(
            column->view(),
            *cudf::make_sum_aggregation<cudf::reduce_aggregation>(),
            cudf::data_type{cudf::type_id::INT64},
            stream,
            mr);
        const auto value =
            static_cast<const cudf::numeric_scalar<int64_t>&>(*sum).value(
                stream);
        if (value != rows * first + rows * (rows - 1) / 2) {
          ++wrong;
        }
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  EXPECT_EQ(wrong.load(), 0);
}

} // namespace
} // namespace facebook::velox::cudf_velox
