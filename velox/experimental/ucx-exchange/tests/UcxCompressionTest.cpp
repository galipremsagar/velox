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
#include "velox/experimental/ucx-exchange/UcxCompression.h"
#include "velox/experimental/ucx-exchange/UcxColumnCodec.h"
#include "velox/experimental/ucx-exchange/UcxPageValidation.h"
#include "velox/common/base/Exceptions.h"

#include <cudf/filling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/convert/convert_integers.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <chrono>
#include <limits>
#include <random>

#include <cuda_runtime.h>
#include <glog/logging.h>
#include <gtest/gtest.h>
#include <rmm/cuda_stream.hpp>

#include <cudf/column/column.hpp>
#include <cudf/contiguous_split.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/buffer>
#include <cuda/memory_resource>
#include <cuda/stream_ref>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

namespace facebook::velox::ucx_exchange {
namespace {

TEST(UcxCompressionPolicyTest, endpointGate) {
  for (bool allowCudaIpc : {false, true}) {
    EXPECT_FALSE(compressionAllowedForEndpoint(std::nullopt, allowCudaIpc));
    EXPECT_TRUE(compressionAllowedForEndpoint(false, allowCudaIpc));
  }
  EXPECT_FALSE(compressionAllowedForEndpoint(true, false));
  EXPECT_TRUE(compressionAllowedForEndpoint(true, true));
}

// Patch 99-failover: a managed page is judged as the page of a non-IPC
// endpoint whatever the endpoint's lanes; every other page as before.
TEST(UcxCompressionPolicyTest, managedPageEndpointGate) {
  for (bool allowCudaIpc : {false, true}) {
    EXPECT_TRUE(
        compressionAllowedForEndpoint(std::nullopt, allowCudaIpc, true));
    EXPECT_TRUE(compressionAllowedForEndpoint(true, allowCudaIpc, true));
    EXPECT_TRUE(compressionAllowedForEndpoint(false, allowCudaIpc, true));
    EXPECT_FALSE(
        compressionAllowedForEndpoint(std::nullopt, allowCudaIpc, false));
    EXPECT_TRUE(compressionAllowedForEndpoint(false, allowCudaIpc, false));
  }
  EXPECT_FALSE(compressionAllowedForEndpoint(true, false, false));
  EXPECT_TRUE(compressionAllowedForEndpoint(true, true, false));
}

// Patch 99-failover: the detection the gate relies on tells managed memory
// from device, host and null pointers.
TEST(UcxCompressionPolicyTest, managedMemoryDetection) {
  ASSERT_EQ(cudaFree(nullptr), cudaSuccess);
  constexpr std::size_t kBytes = 1 << 20;
  void* managed = nullptr;
  ASSERT_EQ(cudaMallocManaged(&managed, kBytes), cudaSuccess);
  void* device = nullptr;
  ASSERT_EQ(cudaMalloc(&device, kBytes), cudaSuccess);
  std::vector<uint8_t> host(kBytes);

  EXPECT_TRUE(isManagedMemory(managed));
  EXPECT_FALSE(isManagedMemory(device));
  EXPECT_FALSE(isManagedMemory(host.data()));
  EXPECT_FALSE(isManagedMemory(nullptr));

  ASSERT_EQ(cudaFree(managed), cudaSuccess);
  ASSERT_EQ(cudaFree(device), cudaSuccess);
}

// Uploads host bytes, round-trips through compress/decompress, checks
// byte-exactness, and reports {ratio, encode GB/s, decode GB/s}.
struct RoundTripResult {
  bool compressed;
  bool attempted;
  std::size_t inputBytes;
  std::size_t candidateBytes;
  double ratio;
  double encodeGbps;
  double decodeGbps;
};

RoundTripResult roundTrip(const std::vector<uint8_t>& host) {
  rmm::cuda_stream stream;
  rmm::device_buffer input(host.data(), host.size(), stream);
  cudaStreamSynchronize(stream.value());

  auto timedCompress = [&] {
    auto start = std::chrono::steady_clock::now();
    auto result = compressBlob(input.data(), input.size(), stream);
    cudaStreamSynchronize(stream.value());
    auto seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    return std::make_pair(std::move(result), seconds);
  };
  // Warm-up then timed run (kernel JIT + pool warm-up dominate run one).
  timedCompress();
  auto [result, encodeSeconds] = timedCompress();

  RoundTripResult out{};
  out.compressed = result.used;
  out.attempted = result.stats.attempted;
  out.inputBytes = result.stats.inputBytes;
  out.candidateBytes = result.stats.candidateBytes;
  if (!result.used) {
    return out;
  }
  std::size_t compressedBytes = 0;
  for (auto size : result.segSizes) {
    compressedBytes += size;
  }
  out.ratio = static_cast<double>(host.size()) / compressedBytes;
  out.encodeGbps = host.size() / encodeSeconds / 1e9;

  auto start = std::chrono::steady_clock::now();
  auto decoded =
      decompressBlob(result.data.data(), result.segSizes, host.size(), stream);
  cudaStreamSynchronize(stream.value());
  out.decodeGbps = host.size() /
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count() /
      1e9;

  std::vector<uint8_t> back(host.size());
  cudaMemcpy(back.data(), decoded.data(), back.size(), cudaMemcpyDeviceToHost);
  EXPECT_EQ(back, host) << "round-trip not byte-exact";
  return out;
}

std::vector<uint8_t> skewedBytes(std::size_t size, uint32_t seed) {
  // Geometric-ish byte distribution: what packed decimal mantissa planes and
  // dictionary codes look like after transforms.
  std::mt19937 gen(seed);
  std::geometric_distribution<int> dist(0.25);
  std::vector<uint8_t> data(size);
  for (auto& byte : data) {
    byte = static_cast<uint8_t>(std::min(dist(gen), 255));
  }
  return data;
}

TEST(UcxCompressionTest, tinyInputSkipped) {
  std::vector<uint8_t> host(1024, 7);
  auto result = roundTrip(host);
  EXPECT_FALSE(result.compressed);
  EXPECT_FALSE(result.attempted);
  EXPECT_EQ(result.inputBytes, host.size());
  EXPECT_EQ(result.candidateBytes, 0);
}

TEST(UcxCompressionTest, incompressibleSkipped) {
  std::mt19937 gen(42);
  std::vector<uint8_t> host(8u << 20);
  for (auto& byte : host) {
    byte = static_cast<uint8_t>(gen());
  }
  auto result = roundTrip(host);
  EXPECT_FALSE(result.compressed) << "random bytes must not be compressed";
  EXPECT_TRUE(result.attempted);
  EXPECT_EQ(result.inputBytes, host.size());
  EXPECT_GT(result.candidateBytes, 0);
}

TEST(UcxCompressionTest, skewedSingleSegment) {
  auto result = roundTrip(skewedBytes(8u << 20, 1));
  EXPECT_TRUE(result.compressed);
  EXPECT_TRUE(result.attempted);
  EXPECT_GT(result.candidateBytes, 0);
  EXPECT_LT(result.candidateBytes, result.inputBytes);
  EXPECT_GT(result.ratio, 1.5);
}

TEST(UcxCompressionTest, skewedMultiSegmentUnaligned) {
  // Crosses several 32 MiB segments with a ragged tail.
  auto result = roundTrip(skewedBytes((96u << 20) + 12345, 2));
  EXPECT_TRUE(result.compressed);
  EXPECT_GT(result.ratio, 1.5);
  // Report throughput as useful context without making it a hardware-specific
  // test requirement.
  LOG(INFO) << "whole-blob 96MiB: ratio=" << result.ratio
            << " enc=" << result.encodeGbps << " GB/s dec=" << result.decodeGbps
            << " GB/s";
}

TEST(UcxCompressionTest, constantBytes) {
  std::vector<uint8_t> host(40u << 20, 0);
  auto result = roundTrip(host);
  EXPECT_TRUE(result.compressed);
  EXPECT_GT(result.ratio, 25.0); // byte-rANS per-block framing floor
}

TEST(UcxCompressionTest, dictionaryPforDescriptorRoundTrip) {
  PackedCompressResult packed;
  EncodedRegion region;
  region.blobOffset = 128;
  region.rawBytes = 8u << 20;
  region.codec = RegionCodec::kDictPfor;
  region.elemWidth = 8;
  region.base = -9'000;
  region.dictionary = {0, 3, 255, 256, 32'768, 65'535, 42};
  packed.regions.push_back(region);

  std::vector<int64_t> descriptor;
  serializeRegions(packed, 9u << 20, descriptor);
  ASSERT_EQ(descriptor.front(), kPerColumnMagic);

  std::vector<EncodedRegion> decoded;
  std::size_t uncompressedBytes = 0;
  ASSERT_TRUE(deserializeRegions(descriptor, decoded, uncompressedBytes));
  ASSERT_EQ(uncompressedBytes, 9u << 20);
  ASSERT_EQ(decoded.size(), 1);
  EXPECT_EQ(decoded.front().codec, RegionCodec::kDictPfor);
  EXPECT_EQ(decoded.front().base, region.base);
  EXPECT_TRUE(decoded.front().segSizes.empty());
  EXPECT_EQ(decoded.front().dictionary, region.dictionary);
}

TEST(UcxCompressionTest, frequencyPforDescriptorRoundTrip) {
  PackedCompressResult packed;
  EncodedRegion region;
  region.blobOffset = 512;
  region.rawBytes = 16u << 20;
  region.codec = RegionCodec::kFreqPfor;
  region.elemWidth = 8;
  region.base = -32'000;
  region.segSizes = {12'345, 6'789};
  region.dictionarySize = 12'345;
  region.exceptionCount = 17;
  packed.regions.push_back(region);

  std::vector<int64_t> descriptor;
  serializeRegions(packed, 20u << 20, descriptor);
  ASSERT_EQ(descriptor.front(), kPerColumnMagic);

  std::vector<EncodedRegion> decoded;
  std::size_t uncompressedBytes = 0;
  ASSERT_TRUE(deserializeRegions(descriptor, decoded, uncompressedBytes));
  ASSERT_EQ(uncompressedBytes, 20u << 20);
  ASSERT_EQ(decoded.size(), 1);
  EXPECT_EQ(decoded.front().codec, RegionCodec::kFreqPfor);
  EXPECT_EQ(decoded.front().base, region.base);
  EXPECT_EQ(decoded.front().segSizes, region.segSizes);
  EXPECT_EQ(decoded.front().dictionarySize, region.dictionarySize);
  EXPECT_EQ(decoded.front().exceptionCount, region.exceptionCount);
}
TEST(UcxCompressionTest, deltaFrequencyPforDescriptorRoundTrip) {
  PackedCompressResult packed;
  EncodedRegion region;
  region.blobOffset = 1'024;
  region.rawBytes = 32u << 20;
  region.codec = RegionCodec::kDeltaFreqPfor;
  region.elemWidth = 4;
  region.base = -31'991;
  region.first = 9'876'543;
  region.segSizes = {54'321, 9'876};
  region.dictionarySize = 8'765;
  region.exceptionCount = 29;
  packed.regions.push_back(region);

  std::vector<int64_t> descriptor;
  serializeRegions(packed, 40u << 20, descriptor);
  ASSERT_EQ(descriptor.front(), kPerColumnMagic);

  std::vector<EncodedRegion> decoded;
  std::size_t uncompressedBytes = 0;
  ASSERT_TRUE(deserializeRegions(descriptor, decoded, uncompressedBytes));
  ASSERT_EQ(uncompressedBytes, 40u << 20);
  ASSERT_EQ(decoded.size(), 1);
  EXPECT_EQ(decoded.front().codec, RegionCodec::kDeltaFreqPfor);
  EXPECT_EQ(decoded.front().base, region.base);
  EXPECT_EQ(decoded.front().first, region.first);
  EXPECT_EQ(decoded.front().segSizes, region.segSizes);
  EXPECT_EQ(decoded.front().dictionarySize, region.dictionarySize);
  EXPECT_EQ(decoded.front().exceptionCount, region.exceptionCount);
}

TEST(UcxCompressionTest, dictionaryPforGpuDecodeIsByteExact) {
  constexpr uint32_t kValues = 1u << 20;
  constexpr uint32_t kDistinct = 50;
  constexpr int64_t kBase = 100;
  std::vector<uint8_t> ranks(kValues);
  std::vector<int64_t> expected(kValues);
  for (uint32_t i = 0; i < kValues; ++i) {
    ranks[i] = static_cast<uint8_t>(i % kDistinct);
    expected[i] = kBase + static_cast<int64_t>(ranks[i]) * 100;
  }

  EncodedRegion region;
  region.rawBytes = expected.size() * sizeof(int64_t);
  region.codec = RegionCodec::kDictPfor;
  region.elemWidth = sizeof(int64_t);
  region.base = kBase;
  for (uint32_t rank = 0; rank < kDistinct; ++rank) {
    region.dictionary.push_back(static_cast<uint16_t>(rank * 100));
  }

  rmm::cuda_stream stream;
  rmm::device_buffer encoded(ranks.data(), ranks.size(), stream);
  auto decoded =
      decompressPacked(encoded.data(), {region}, region.rawBytes, stream);
  std::vector<int64_t> actual(kValues);
  ASSERT_EQ(
      cudaMemcpyAsync(
          actual.data(),
          decoded.data(),
          region.rawBytes,
          cudaMemcpyDeviceToHost,
          stream.value()),
      cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream.value()), cudaSuccess);
  EXPECT_EQ(actual, expected);
}

TEST(UcxCompressionTest, frequencyPforGpuDecodeAndPatchIsByteExact) {
  constexpr uint32_t kValues = 1u << 20;
  constexpr uint32_t kDistinct = 200;
  constexpr int64_t kBase = -10'000;
  const auto aligned = [](std::size_t bytes) {
    return (bytes + 15) & ~static_cast<std::size_t>(15);
  };

  std::vector<uint16_t> dictionary(kDistinct);
  for (uint32_t rank = 0; rank < kDistinct; ++rank) {
    dictionary[rank] = static_cast<uint16_t>(rank * 251);
  }
  std::vector<uint8_t> ranks(kValues);
  std::vector<int64_t> expected(kValues);
  for (uint32_t i = 0; i < kValues; ++i) {
    ranks[i] = static_cast<uint8_t>((i * 17) % kDistinct);
    expected[i] = kBase + dictionary[ranks[i]];
  }
  std::vector<uint32_t> exceptionPositions{7, 99'999, kValues - 1};
  std::vector<int64_t> exceptionValues{
      std::numeric_limits<int64_t>::min() + 19,
      9'000'000'000LL,
      std::numeric_limits<int64_t>::max() - 23};
  for (std::size_t i = 0; i < exceptionPositions.size(); ++i) {
    ranks[exceptionPositions[i]] = 0;
    expected[exceptionPositions[i]] = exceptionValues[i];
  }

  rmm::cuda_stream stream;
  rmm::device_buffer rankDevice(ranks.data(), ranks.size(), stream);
  auto compressed =
      compressBlob(rankDevice.data(), ranks.size(), stream, 0.0, 1);
  ASSERT_TRUE(compressed.used);
  ASSERT_EQ(compressed.segSizes.size(), 1);

  const std::size_t rankBytes = aligned(compressed.segSizes.front());
  const std::size_t dictionaryBytes = dictionary.size() * sizeof(uint16_t);
  const std::size_t positionBytes =
      exceptionPositions.size() * sizeof(uint32_t);
  const std::size_t valueBytes = exceptionValues.size() * sizeof(int64_t);
  const std::size_t totalBytes = rankBytes + aligned(dictionaryBytes) +
      aligned(positionBytes) + aligned(valueBytes);
  rmm::device_buffer wire(totalBytes, stream);
  std::size_t offset = 0;
  ASSERT_EQ(
      cudaMemcpyAsync(
          wire.data(),
          compressed.data.data(),
          rankBytes,
          cudaMemcpyDeviceToDevice,
          stream.value()),
      cudaSuccess);
  offset += rankBytes;
  ASSERT_EQ(
      cudaMemcpyAsync(
          static_cast<uint8_t*>(wire.data()) + offset,
          dictionary.data(),
          dictionaryBytes,
          cudaMemcpyHostToDevice,
          stream.value()),
      cudaSuccess);
  offset += aligned(dictionaryBytes);
  ASSERT_EQ(
      cudaMemcpyAsync(
          static_cast<uint8_t*>(wire.data()) + offset,
          exceptionPositions.data(),
          positionBytes,
          cudaMemcpyHostToDevice,
          stream.value()),
      cudaSuccess);
  offset += aligned(positionBytes);
  ASSERT_EQ(
      cudaMemcpyAsync(
          static_cast<uint8_t*>(wire.data()) + offset,
          exceptionValues.data(),
          valueBytes,
          cudaMemcpyHostToDevice,
          stream.value()),
      cudaSuccess);

  EncodedRegion region;
  region.rawBytes = expected.size() * sizeof(int64_t);
  region.codec = RegionCodec::kFreqPfor;
  region.elemWidth = sizeof(int64_t);
  region.base = kBase;
  region.segSizes.assign(
      compressed.segSizes.begin(), compressed.segSizes.end());
  region.dictionarySize = dictionary.size();
  region.exceptionCount = exceptionPositions.size();

  auto decoded =
      decompressPacked(wire.data(), {region}, region.rawBytes, stream);
  std::vector<int64_t> actual(kValues);
  ASSERT_EQ(
      cudaMemcpyAsync(
          actual.data(),
          decoded.data(),
          region.rawBytes,
          cudaMemcpyDeviceToHost,
          stream.value()),
      cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream.value()), cudaSuccess);
  EXPECT_EQ(actual, expected);
}

TEST(UcxCompressionTest, deltaFrequencyPforGpuDecodeAndPatchIsByteExact) {
  constexpr uint32_t kValues = 1u << 20;
  constexpr int64_t kFirst = 1'000'000;
  const auto aligned = [](std::size_t bytes) {
    return (bytes + 15) & ~static_cast<std::size_t>(15);
  };

  // Zigzag codes for deltas {0, +1, -1, +2, -2}.
  const std::vector<uint16_t> dictionary{0, 2, 1, 4, 3};
  std::vector<uint8_t> ranks(kValues);
  std::vector<int64_t> zigzags(kValues);
  for (uint32_t i = 0; i < kValues; ++i) {
    ranks[i] = i == 0 ? 0 : static_cast<uint8_t>((i * 17) % dictionary.size());
    zigzags[i] = dictionary[ranks[i]];
  }
  std::vector<uint32_t> exceptionPositions{100'003, 200'007, 700'011, 800'009};
  // Zigzag(+100000), zigzag(-100000), repeated to keep int32 output bounded.
  std::vector<int64_t> exceptionValues{200'000, 199'999, 200'000, 199'999};
  for (std::size_t i = 0; i < exceptionPositions.size(); ++i) {
    ranks[exceptionPositions[i]] = 0;
    zigzags[exceptionPositions[i]] = exceptionValues[i];
  }

  std::vector<int32_t> expected(kValues);
  int64_t current = kFirst;
  for (uint32_t i = 0; i < kValues; ++i) {
    const uint64_t zigzag = static_cast<uint64_t>(zigzags[i]);
    const int64_t delta =
        static_cast<int64_t>((zigzag >> 1) ^ (~(zigzag & 1) + 1));
    current += delta;
    expected[i] = static_cast<int32_t>(current);
  }

  rmm::cuda_stream stream;
  rmm::device_buffer rankDevice(ranks.data(), ranks.size(), stream);
  auto compressed =
      compressBlob(rankDevice.data(), ranks.size(), stream, 0.0, 1);
  ASSERT_TRUE(compressed.used);
  ASSERT_EQ(compressed.segSizes.size(), 1);

  const std::size_t rankBytes = aligned(compressed.segSizes.front());
  const std::size_t dictionaryBytes = dictionary.size() * sizeof(uint16_t);
  const std::size_t positionBytes =
      exceptionPositions.size() * sizeof(uint32_t);
  const std::size_t valueBytes = exceptionValues.size() * sizeof(int64_t);
  const std::size_t totalBytes = rankBytes + aligned(dictionaryBytes) +
      aligned(positionBytes) + aligned(valueBytes);
  rmm::device_buffer wire(totalBytes, stream);
  std::size_t offset = 0;
  ASSERT_EQ(
      cudaMemcpyAsync(
          wire.data(),
          compressed.data.data(),
          rankBytes,
          cudaMemcpyDeviceToDevice,
          stream.value()),
      cudaSuccess);
  offset += rankBytes;
  ASSERT_EQ(
      cudaMemcpyAsync(
          static_cast<uint8_t*>(wire.data()) + offset,
          dictionary.data(),
          dictionaryBytes,
          cudaMemcpyHostToDevice,
          stream.value()),
      cudaSuccess);
  offset += aligned(dictionaryBytes);
  ASSERT_EQ(
      cudaMemcpyAsync(
          static_cast<uint8_t*>(wire.data()) + offset,
          exceptionPositions.data(),
          positionBytes,
          cudaMemcpyHostToDevice,
          stream.value()),
      cudaSuccess);
  offset += aligned(positionBytes);
  ASSERT_EQ(
      cudaMemcpyAsync(
          static_cast<uint8_t*>(wire.data()) + offset,
          exceptionValues.data(),
          valueBytes,
          cudaMemcpyHostToDevice,
          stream.value()),
      cudaSuccess);

  EncodedRegion region;
  region.rawBytes = expected.size() * sizeof(int32_t);
  region.codec = RegionCodec::kDeltaFreqPfor;
  region.elemWidth = sizeof(int32_t);
  region.base = 0;
  region.first = kFirst;
  region.segSizes.assign(
      compressed.segSizes.begin(), compressed.segSizes.end());
  region.dictionarySize = dictionary.size();
  region.exceptionCount = exceptionPositions.size();

  auto decoded =
      decompressPacked(wire.data(), {region}, region.rawBytes, stream);
  std::vector<int32_t> actual(kValues);
  ASSERT_EQ(
      cudaMemcpyAsync(
          actual.data(),
          decoded.data(),
          region.rawBytes,
          cudaMemcpyDeviceToHost,
          stream.value()),
      cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream.value()), cudaSuccess);
  EXPECT_EQ(actual, expected);
}

// SettleStreamOnUnwind waits for the stream only when its scope unwinds with
// an exception; the normal path does not synchronize.
TEST(UcxCompressionTest, settleStreamOnUnwindDrainsTheStreamOnException) {
  rmm::cuda_stream stream;
  constexpr std::size_t kBytes = 64u << 20;
  rmm::device_buffer source(kBytes, stream);
  rmm::device_buffer target(kBytes, stream);
  auto enqueueCopies = [&] {
    for (int i = 0; i < 32; ++i) {
      ASSERT_EQ(
          cudaMemcpyAsync(
              target.data(),
              source.data(),
              kBytes,
              cudaMemcpyDeviceToDevice,
              stream.value()),
          cudaSuccess);
    }
  };

  bool threw = false;
  try {
    SettleStreamOnUnwind settleOnUnwind{stream};
    enqueueCopies();
    throw std::runtime_error("codec failure");
  } catch (const std::runtime_error&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
  // The copies were drained before the exception left the scope.
  EXPECT_EQ(cudaStreamQuery(stream.value()), cudaSuccess);

  {
    SettleStreamOnUnwind settleOnUnwind{stream};
    enqueueCopies();
  }
  ASSERT_EQ(cudaStreamSynchronize(stream.value()), cudaSuccess);
}

// Fails the 'failAt'-th stream-ordered allocation (counting from 1) with
// rmm::out_of_memory, the way an exhausted device reports it, and forwards
// every other call to a pool of its own. Counts the live allocations so a test
// can check that a failing codec call released every temporary it made.
class FailingAsyncDeviceResource {
 public:
  void* allocate(
      cuda::stream_ref stream,
      std::size_t bytes,
      std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) {
    if (++state_->allocations == state_->failAt) {
      throw rmm::out_of_memory("injected codec allocation failure");
    }
    void* ptr = upstream_.allocate(stream, bytes, alignment);
    ++state_->live;
    return ptr;
  }

  void deallocate(
      cuda::stream_ref stream,
      void* ptr,
      std::size_t bytes,
      std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept {
    --state_->live;
    upstream_.deallocate(stream, ptr, bytes, alignment);
  }

  void* allocate_sync(
      std::size_t bytes,
      std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) {
    return upstream_.allocate_sync(bytes, alignment);
  }

  void deallocate_sync(
      void* ptr,
      std::size_t bytes,
      std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept {
    upstream_.deallocate_sync(ptr, bytes, alignment);
  }

  /// Restarts the count and arms the failure of the 'failAt'-th allocation;
  /// 0 disarms it.
  void failAt(std::size_t failAt) {
    state_->allocations = 0;
    state_->failAt = failAt;
  }

  std::size_t allocations() const {
    return state_->allocations;
  }

  long live() const {
    return state_->live;
  }

  bool operator==(const FailingAsyncDeviceResource& other) const noexcept {
    return state_ == other.state_;
  }

 private:
  struct State {
    std::size_t allocations{0};
    std::size_t failAt{0};
    long live{0};
  };
  std::shared_ptr<State> state_{std::make_shared<State>()};
  rmm::mr::cuda_async_memory_resource upstream_;
};

void get_property(
    const FailingAsyncDeviceResource&,
    cuda::mr::device_accessible) noexcept {}

// Installs 'resource' as the current device resource for the scope and puts
// the previous one back.
class CurrentDeviceResourceScope {
 public:
  explicit CurrentDeviceResourceScope(FailingAsyncDeviceResource& resource)
      : previous_{cudf::set_current_device_resource(
            cuda::mr::any_resource<cuda::mr::device_accessible>{
                rmm::to_device_async_resource_ref_checked(&resource)})} {}

  ~CurrentDeviceResourceScope() {
    cudf::set_current_device_resource(std::move(previous_));
  }

  CurrentDeviceResourceScope(const CurrentDeviceResourceScope&) = delete;
  CurrentDeviceResourceScope& operator=(const CurrentDeviceResourceScope&) =
      delete;

 private:
  cuda::mr::any_resource<cuda::mr::device_accessible> previous_;
};

// cudf::pack of a single INT64 column of 'values', complete on 'stream'.
cudf::packed_columns packInt64Column(
    const std::vector<int64_t>& values,
    cuda::stream_ref stream) {
  rmm::device_buffer data(
      values.data(), values.size() * sizeof(int64_t), stream);
  std::vector<std::unique_ptr<cudf::column>> columns;
  // cudf::column keeps its null mask in a cuda::device_buffer; this one is
  // empty, allocated from the resource rmm::device_buffer uses by default.
  columns.push_back(
      std::make_unique<cudf::column>(
          cudf::data_type{cudf::type_id::INT64},
          static_cast<cudf::size_type>(values.size()),
          std::move(data),
          cuda::device_buffer<std::byte>(
              stream,
              rmm::mr::get_current_device_resource_ref(),
              0,
              cuda::no_init),
          0));
  cudf::table table(std::move(columns));
  auto packed =
      cudf::pack(table.view(), stream, cudf::get_current_device_resource_ref());
  stream.sync();
  return packed;
}

// An exception inside the column codec (an allocation failing on an exhausted
// device) must not leave kernels or copies that read the caller's input queued
// on the stream: the UCX server then drops that input, the producer's page,
// which is freed on the producer's stream, unordered against the codec stream.
// Every stream-ordered allocation the codec makes is failed in turn; after each
// failure the stream must be idle and every codec temporary released.
TEST(UcxCompressionTest, codecFailureLeavesNoQueuedReadsOfTheInput) {
  constexpr uint32_t kValues = 4u << 20; // 32 MiB of int64: one typed region
  std::vector<int64_t> values(kValues);
  for (uint32_t i = 0; i < kValues; ++i) {
    // Sorted keys of a small range: the frame-of-reference, delta and
    // frequency codecs all apply, so the failure points cover the zigzag,
    // histogram and plane-split paths.
    values[i] = 1'000 + static_cast<int64_t>(i / 64) * 3 + (i % 7);
  }

  FailingAsyncDeviceResource resource;
  CurrentDeviceResourceScope scope(resource);
  rmm::cuda_stream stream;
  auto packed = packInt64Column(values, stream);
  const auto* metadata = packed.metadata->data();
  const void* blob = packed.gpu_data->data();
  const auto size = packed.gpu_data->size();
  const auto liveBefore = resource.live();

  auto encode = [&] {
    return compressPacked(
        metadata,
        blob,
        size,
        stream,
        /*minGain=*/0.0,
        /*enableAdvancedCodecs=*/true,
        /*advancedCodecMinBytes=*/1);
  };

  // Dry run: how many allocations a complete encode makes.
  resource.failAt(0);
  {
    auto result = encode();
    EXPECT_TRUE(result.stats.attempted);
  }
  ASSERT_EQ(cudaStreamSynchronize(stream.value()), cudaSuccess);
  const auto allocations = resource.allocations();
  ASSERT_GT(allocations, 0);
  EXPECT_EQ(resource.live(), liveBefore);

  // Fail each allocation in turn: every one when there are few, a spread
  // otherwise, so the test stays short.
  const std::size_t step = std::max<std::size_t>(1, allocations / 48);
  std::size_t failures = 0;
  for (std::size_t failAt = 1; failAt <= allocations; failAt += step) {
    resource.failAt(failAt);
    bool threw = false;
    try {
      auto result = encode();
      (void)result;
    } catch (const rmm::out_of_memory&) {
      threw = true;
    }
    ASSERT_TRUE(threw) << "allocation " << failAt << " of " << allocations
                       << " did not fail";
    ++failures;
    // Nothing that reads 'blob' is still queued: the codec settled the stream
    // before the exception left it.
    EXPECT_EQ(cudaStreamQuery(stream.value()), cudaSuccess)
        << "work still queued after the failure of allocation " << failAt;
    // And every temporary the codec made is released again.
    EXPECT_EQ(resource.live(), liveBefore)
        << "temporaries not released after the failure of allocation "
        << failAt;
  }
  EXPECT_GT(failures, 0);
  resource.failAt(0);
  ASSERT_EQ(cudaStreamSynchronize(stream.value()), cudaSuccess);
}

} // namespace
} // namespace facebook::velox::ucx_exchange

// Patch 88b: a received page's string offsets are checked before the page is
// materialised; out-of-range offsets fail with the column and the values.
TEST(UcxPageValidationTest, packedStringsPageIsCheckedBeforeMaterialisation) {
  using namespace facebook::velox;
  rmm::cuda_stream stream;
  auto mr = cudf::get_current_device_resource_ref();
  const cudf::size_type rows = 10'000;
  cudf::numeric_scalar<int32_t> init(1, true, stream, mr);
  auto ints = cudf::sequence(rows, init, stream, mr);
  auto strings = cudf::strings::from_integers(ints->view(), stream, mr);
  auto packed = cudf::pack(cudf::table_view{{ints->view(), strings->view()}}, stream, mr);
  stream.synchronize();
  const auto view = cudf::unpack(packed);
  const auto* buffer = packed.gpu_data->data();
  const auto bytes = packed.gpu_data->size();
  EXPECT_NO_THROW(ucx_exchange::validatePackedPage(view, buffer, bytes, stream, "test page"));

  // The last offset points past the characters: the gather that would follow
  // reads outside the buffer.
  auto* offsets = const_cast<int32_t*>(view.column(1).child(0).head<int32_t>());
  const int32_t huge = 0x7ffffff0;
  ASSERT_EQ(cudaMemcpyAsync(offsets + rows, &huge, sizeof(int32_t), cudaMemcpyHostToDevice, stream.value()), cudaSuccess);
  stream.synchronize();
  try {
    ucx_exchange::validatePackedPage(view, buffer, bytes, stream, "test page");
    FAIL() << "a page with a string offset past its buffer passed validation";
  } catch (const VeloxRuntimeError& e) {
    EXPECT_NE(std::string(e.message()).find("column 1 has string offsets"), std::string::npos) << e.message();
    EXPECT_NE(std::string(e.message()).find("test page"), std::string::npos) << e.message();
  }

  // A negative first offset is not monotone.
  const int32_t negative = -5;
  ASSERT_EQ(cudaMemcpyAsync(offsets + rows, &negative, sizeof(int32_t), cudaMemcpyHostToDevice, stream.value()), cudaSuccess);
  stream.synchronize();
  try {
    ucx_exchange::validatePackedPage(view, buffer, bytes, stream, "test page");
    FAIL() << "a page with decreasing string offsets passed validation";
  } catch (const VeloxRuntimeError& e) {
    EXPECT_NE(std::string(e.message()).find("not monotone"), std::string::npos) << e.message();
  }
}
