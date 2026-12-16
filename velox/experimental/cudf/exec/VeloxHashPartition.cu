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

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/VeloxHashPartitionKernel.h"

#include <cudf/column/column_device_view.cuh>
#include <cudf/strings/string_view.cuh>
#include <cudf/table/table_device_view.cuh>
#include <cudf/utilities/error.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda_runtime.h>

#include <cstring>

namespace facebook::velox::cudf_velox::detail {
namespace {

// velox::bits::kNullHash
constexpr uint64_t kNullHash = 1;
// folly::hasher<facebook::velox::StringView>: bits::hashBytes(1, ...)
constexpr uint64_t kStringSeed = 1;

// folly::hash::twang_mix64 (folly/hash/Hash.h).
__host__ __device__ __forceinline__ uint64_t twangMix64(uint64_t key) {
  key = (~key) + (key << 21);
  key = key ^ (key >> 24);
  key = key + (key << 3) + (key << 8);
  key = key ^ (key >> 14);
  key = key + (key << 2) + (key << 4);
  key = key ^ (key >> 28);
  key = key + (key << 31);
  return key;
}

// folly::hash::jenkins_rev_mix32 (folly/hash/Hash.h).
__host__ __device__ __forceinline__ uint32_t jenkinsRevMix32(uint32_t key) {
  key += (key << 12);
  key ^= (key >> 22);
  key += (key << 4);
  key ^= (key >> 9);
  key += (key << 10);
  key ^= (key >> 2);
  key += (key << 7);
  key += (key << 12);
  return key;
}

// velox::bits::hashMix == folly::hash::hash_128_to_64(upper, lower).
__host__ __device__ __forceinline__ uint64_t
hashMix(uint64_t upper, uint64_t lower) {
  const uint64_t kMul = 0x9ddfea08eb382d69ULL;
  uint64_t a = (lower ^ upper) * kMul;
  a ^= (a >> 47);
  uint64_t b = (upper ^ a) * kMul;
  b ^= (b >> 47);
  b *= kMul;
  return b;
}

// velox::simd::crc32U64 (CRC-32C of the 8 bytes of 'value', the generic
// implementation of SimdUtil-inl.h, bit-identical to _mm_crc32_u64).
__host__ __device__ __forceinline__ uint32_t
crc32cU64(uint32_t checksum, uint64_t value) {
  checksum ^= static_cast<uint32_t>(value);
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    checksum = (checksum >> 1) ^ (0x82F63B78u & (0u - (checksum & 1u)));
  }
  checksum ^= static_cast<uint32_t>(value >> 32);
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    checksum = (checksum >> 1) ^ (0x82F63B78u & (0u - (checksum & 1u)));
  }
  return checksum;
}

// Little-endian load of 'size' (<= 8) bytes, as velox::bits::loadPartialWord
// and an unaligned 8-byte load do on x86.
__host__ __device__ __forceinline__ uint64_t
loadWord(const char* data, int32_t size) {
  uint64_t word = 0;
  for (int32_t i = 0; i < size; ++i) {
    word |= static_cast<uint64_t>(static_cast<unsigned char>(data[i]))
        << (8 * i);
  }
  return word;
}

// velox::bits::hashBytes (BitUtil.cpp), including its narrowing of the
// running values to the 32-bit CRC argument.
__host__ __device__ uint64_t
hashBytes(uint64_t seed, const char* data, int32_t size) {
  const uint64_t kMul = 0x9ddfea08eb382d69ULL;
  if (size < 8) {
    const auto word = loadWord(data, size);
    const uint64_t crc = crc32cU64(static_cast<uint32_t>(seed), word);
    const uint64_t crc2 = crc32cU64(static_cast<uint32_t>(seed), word >> 32);
    return crc | (crc2 << 32);
  }
  uint64_t a0 = seed;
  uint64_t a1 = seed << 32;
  uint64_t a2 = seed >> 16;
  int32_t toGo = size;
  const char* words = data;
  while (toGo >= 24) {
    a0 = crc32cU64(static_cast<uint32_t>(a0), loadWord(words, 8));
    a1 = crc32cU64(static_cast<uint32_t>(a1), loadWord(words + 8, 8));
    a2 = crc32cU64(static_cast<uint32_t>(a2), loadWord(words + 16, 8));
    words += 24;
    toGo -= 24;
  }
  if (toGo > 16) {
    a0 = crc32cU64(static_cast<uint32_t>(a0), loadWord(words, 8));
    a1 = crc32cU64(static_cast<uint32_t>(a1), loadWord(words + 8, 8));
    a2 = crc32cU64(
        static_cast<uint32_t>(a2), loadWord(words + 16, toGo - 16));
  } else if (toGo > 8) {
    a0 = crc32cU64(static_cast<uint32_t>(a0), loadWord(words, 8));
    a1 = crc32cU64(static_cast<uint32_t>(a1), loadWord(words + 8, toGo - 8));
  } else if (toGo > 0) {
    a0 = crc32cU64(static_cast<uint32_t>(a0), loadWord(words, toGo));
  }
  return a0 ^ ((a1 * kMul)) ^ (a2 * kMul);
}

// folly::hasher<double> through velox::util::floating_point::NaNAwareHash:
// every NaN hashes like std::numeric_limits<double>::quiet_NaN(), +0.0 and
// -0.0 hash to 0, anything else is twang_mix64 of the bit pattern.
__device__ __forceinline__ uint64_t hashDouble(double value) {
  if (isnan(value)) {
    return twangMix64(0x7FF8000000000000ULL);
  }
  if (value == 0.0) {
    return 0;
  }
  return twangMix64(static_cast<uint64_t>(__double_as_longlong(value)));
}

// folly::hasher<float> through NaNAwareHash<float>: the 4 bytes of the float
// fill the low half of the 64-bit word folly mixes.
__device__ __forceinline__ uint64_t hashFloat(float value) {
  if (isnan(value)) {
    return twangMix64(0x7FC00000ULL);
  }
  if (value == 0.0f) {
    return 0;
  }
  return twangMix64(static_cast<uint64_t>(__float_as_uint(value)));
}

__device__ __forceinline__ uint64_t hashInt32Like(int32_t value) {
  return static_cast<uint64_t>(
      jenkinsRevMix32(static_cast<uint32_t>(value)));
}

// folly::hasher<facebook::velox::Timestamp>: hashMix(seconds, nanos) with the
// floor split Timestamp::fromMicros & co. perform.
__device__ __forceinline__ uint64_t
hashTimestamp(int64_t ticks, int64_t ticksPerSecond) {
  int64_t seconds = ticks / ticksPerSecond;
  int64_t remainder = ticks - seconds * ticksPerSecond;
  if (remainder < 0) {
    seconds -= 1;
    remainder += ticksPerSecond;
  }
  const uint64_t nanos = static_cast<uint64_t>(remainder) *
      static_cast<uint64_t>(1000000000LL / ticksPerSecond);
  return hashMix(static_cast<uint64_t>(seconds), nanos);
}

__device__ uint64_t hashValue(
    const cudf::column_device_view& column,
    cudf::size_type row,
    const KeyDesc& desc) {
  switch (desc.kind) {
    case HashKind::kBool:
      return column.data<int8_t>()[row] != 0 ? ~0ULL : 0ULL;
    case HashKind::kInt8:
      return hashInt32Like(static_cast<int32_t>(column.data<int8_t>()[row]));
    case HashKind::kInt16:
      return hashInt32Like(static_cast<int32_t>(column.data<int16_t>()[row]));
    case HashKind::kInt32:
      return hashInt32Like(column.data<int32_t>()[row]);
    case HashKind::kInt64:
      return twangMix64(static_cast<uint64_t>(column.data<int64_t>()[row]));
    case HashKind::kDecimal32:
      return twangMix64(static_cast<uint64_t>(
          static_cast<int64_t>(column.data<int32_t>()[row])));
    case HashKind::kInt128: {
      const unsigned __int128 value =
          static_cast<unsigned __int128>(column.data<__int128_t>()[row]);
      return hashMix(
          static_cast<uint64_t>(value >> 64), static_cast<uint64_t>(value));
    }
    case HashKind::kFloat:
      return hashFloat(column.data<float>()[row]);
    case HashKind::kDouble:
      return hashDouble(column.data<double>()[row]);
    case HashKind::kString: {
      const auto view = column.element<cudf::string_view>(row);
      return hashBytes(kStringSeed, view.data(), view.size_bytes());
    }
    case HashKind::kTimestamp:
      return hashTimestamp(column.data<int64_t>()[row], desc.ticksPerSecond);
    case HashKind::kTimestampWithTimeZone:
      // unpackMillisUtc(): an arithmetic shift drops the 12 zone bits.
      return twangMix64(
          static_cast<uint64_t>(column.data<int64_t>()[row] >> 12));
    case HashKind::kNullOnly:
    default:
      return kNullHash;
  }
}

// velox::bits::reverseBits over the 4 bytes of a uint32: each byte keeps its
// position and has its bit order reversed.
__device__ __forceinline__ uint32_t reverseBitsInBytes(uint32_t value) {
  return __byte_perm(__brev(value), 0, 0x0123);
}

// XXH32 of one 32-bit little-endian word with seed 0, as the
// localExchangeHash() of velox/exec/HashPartitionFunction.cpp calls it.
__device__ __forceinline__ uint32_t xxh32Word(uint32_t word, uint32_t seed) {
  constexpr uint32_t kPrime2 = 0x85EBCA77u;
  constexpr uint32_t kPrime3 = 0xC2B2AE3Du;
  constexpr uint32_t kPrime4 = 0x27D4EB2Fu;
  constexpr uint32_t kPrime5 = 0x165667B1u;
  uint32_t h = seed + kPrime5 + 4u;
  h += word * kPrime3;
  h = ((h << 17) | (h >> 15)) * kPrime4;
  h ^= h >> 15;
  h *= kPrime2;
  h ^= h >> 13;
  h *= kPrime3;
  h ^= h >> 16;
  return h;
}

__global__ void veloxHashPartitionKernel(
    cudf::table_device_view keys,
    const KeyDesc* descs,
    int32_t numKeys,
    cudf::size_type numRows,
    uint32_t numPartitions,
    bool localExchange,
    uint32_t* partitions) {
  const auto row = static_cast<cudf::size_type>(
      blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x);
  if (row >= numRows) {
    return;
  }
  uint64_t hash = 0;
  for (int32_t k = 0; k < numKeys; ++k) {
    const KeyDesc& desc = descs[k];
    uint64_t keyHash;
    if (desc.kind == HashKind::kConstant) {
      keyHash = desc.constantHash;
    } else {
      const auto& column = keys.column(desc.columnIndex);
      keyHash =
          column.is_null(row) ? kNullHash : hashValue(column, row, desc);
    }
    hash = (k == 0) ? keyHash : hashMix(hash, keyHash);
  }
  uint32_t partition;
  if (localExchange) {
    const uint32_t raw = reverseBitsInBytes(static_cast<uint32_t>(hash));
    partition = xxh32Word(raw, 0) % numPartitions;
  } else {
    partition = static_cast<uint32_t>(hash % numPartitions);
  }
  partitions[row] = partition;
}

} // namespace

rmm::device_uvector<uint32_t> veloxHashPartitionIdsOnDevice(
    const cudf::table_view& keys,
    const std::vector<KeyDesc>& descs,
    uint32_t numPartitions,
    bool localExchange,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  CUDF_EXPECTS(numPartitions > 0, "numPartitions must be positive");
  for (const auto& desc : descs) {
    CUDF_EXPECTS(
        desc.kind == HashKind::kConstant ||
            (desc.columnIndex >= 0 && desc.columnIndex < keys.num_columns()),
        "KeyDesc column index out of range");
  }
  const auto numRows = keys.num_rows();
  rmm::device_uvector<uint32_t> partitions(numRows, stream, mr);
  if (numRows == 0) {
    return partitions;
  }
  if (descs.empty()) {
    // exec::HashPartitionFunction::partition() with no hashers: partition 0.
    CUDF_CUDA_TRY(cudaMemsetAsync(
        partitions.data(), 0, numRows * sizeof(uint32_t), stream.get()));
    return partitions;
  }
  rmm::device_uvector<KeyDesc> deviceDescs(descs.size(), stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(
      deviceDescs.data(),
      descs.data(),
      descs.size() * sizeof(KeyDesc),
      cudaMemcpyHostToDevice,
      stream.get()));
  // A table of zero columns is legal here (all keys constant): the kernel
  // then never dereferences a column.
  auto deviceKeys = cudf::table_device_view::create(keys, stream, mr);
  constexpr int kBlock = 256;
  const auto numBlocks = (numRows + kBlock - 1) / kBlock;
  veloxHashPartitionKernel<<<numBlocks, kBlock, 0, stream.get()>>>(
      *deviceKeys,
      deviceDescs.data(),
      static_cast<int32_t>(descs.size()),
      numRows,
      numPartitions,
      localExchange,
      partitions.data());
  CUDF_CHECK_CUDA(stream.get());
  // 'descs' is pageable host memory: the copy above completed before
  // cudaMemcpyAsync returned, and the kernel reads only device memory, but
  // deviceDescs must outlive the kernel.
  stream.sync();
  return partitions;
}

uint64_t veloxHashOfInt64ForTesting(int64_t value) {
  return twangMix64(static_cast<uint64_t>(value));
}

} // namespace facebook::velox::cudf_velox::detail
