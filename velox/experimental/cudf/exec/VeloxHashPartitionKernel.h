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

// Device side of VeloxHashPartition: kept free of Velox headers so that nvcc
// compiles only cuDF/RMM code. The host side (VeloxHashPartition.cpp) maps
// Velox types to HashKind and runs the fallback.

#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <cstdint>
#include <vector>

namespace facebook::velox::cudf_velox::detail {

/// Which velox::exec::VectorHasher code path hashes a key column.
enum class HashKind : int32_t {
  kBool = 0, // folly::hasher<bool>: true -> SIZE_MAX, false -> 0
  kInt8, // folly integral hasher: sign-extend to int32, jenkins_rev_mix32
  kInt16,
  kInt32, // INTEGER and DATE (TypeKind::INTEGER)
  kInt64, // BIGINT and short DECIMAL: twang_mix64
  kDecimal32, // a DECIMAL32 cuDF column holding a Velox short decimal
  kInt128, // long DECIMAL: hash_128_to_64(hi, lo)
  kFloat, // util::floating_point::NaNAwareHash<float>
  kDouble, // util::floating_point::NaNAwareHash<double>
  kString, // folly::hasher<StringView>: bits::hashBytes(1, data, size)
  kTimestamp, // folly::hasher<Timestamp>: hashMix(seconds, nanos)
  kTimestampWithTimeZone, // TimestampWithTimeZoneType::hash: twang_mix64 of
                          // the instant (packed value >> 12), patch 65
  kNullOnly, // cuDF EMPTY column (Velox UNKNOWN): every value is null
  kConstant, // a constant key (kConstantChannel): the hash is precomputed
};

struct KeyDesc {
  HashKind kind;
  int32_t columnIndex; // index into the key table; unused for kConstant
  int64_t ticksPerSecond; // kTimestamp only: 1, 1e3, 1e6 or 1e9
  uint64_t constantHash; // kConstant only: VectorHasher hash of the value
};

/// Runs the Velox hash of the keys described by 'descs' (column keys read from
/// 'keys' at their columnIndex, constants from their precomputed hash) on the
/// GPU and returns one partition id per row of 'keys'. With no descs every
/// row goes to partition 0, as exec::HashPartitionFunction does.
rmm::device_uvector<uint32_t> veloxHashPartitionIdsOnDevice(
    const cudf::table_view& keys,
    const std::vector<KeyDesc>& descs,
    uint32_t numPartitions,
    bool localExchange,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Host reference of the device hash of one row, used by the unit test to
/// cross-check the kernel against velox::exec::HashPartitionFunction.
uint64_t veloxHashOfInt64ForTesting(int64_t value);

} // namespace facebook::velox::cudf_velox::detail
