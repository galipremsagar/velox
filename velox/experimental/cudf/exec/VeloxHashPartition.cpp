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

#include "velox/experimental/cudf/exec/VeloxHashPartition.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/exec/VeloxHashPartitionKernel.h"

#include "velox/common/base/Exceptions.h"
#include "velox/exec/HashPartitionFunction.h"
#include "velox/exec/VectorHasher.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
#include "velox/vector/ComplexVector.h"

#include <cudf/column/column_view.hpp>
#include <cudf/partitioning.hpp>
#include <cudf/utilities/error.hpp>


#include <cuda_runtime.h>

#include <numeric>
#include <optional>

#include "velox/vector/ComplexVector.h"

namespace facebook::velox::cudf_velox {
namespace {

using detail::HashKind;
using detail::KeyDesc;

KeyDesc columnKey(HashKind kind, int64_t ticksPerSecond = 0) {
  return KeyDesc{kind, /*columnIndex=*/0, ticksPerSecond, /*constantHash=*/0};
}

std::optional<KeyDesc> describeKey(
    const cudf::column_view& column,
    const TypePtr& type) {
  if (isTimestampWithTimeZoneType(type) &&
      column.type().id() == cudf::type_id::INT64) {
    // Patch 65: TimestampWithTimeZoneType::hash() is the BIGINT hash of the
    // instant, which the kernel unpacks from the packed value.
    return columnKey(HashKind::kTimestampWithTimeZone, 0);
  }
  if (type->providesCustomComparison()) {
    // Other custom-comparison types hash through their own hash().
    return std::nullopt;
  }
  switch (column.type().id()) {
    case cudf::type_id::BOOL8:
      return columnKey(HashKind::kBool, 0);
    // Unsigned integers and durations have no Velox type (they only appear
    // in GPU-only test tables): hash their bit pattern as the signed type of
    // the same width, which every GPU producer of such a column agrees on.
    case cudf::type_id::INT8:
    case cudf::type_id::UINT8:
      return columnKey(HashKind::kInt8, 0);
    case cudf::type_id::INT16:
    case cudf::type_id::UINT16:
      return columnKey(HashKind::kInt16, 0);
    case cudf::type_id::INT32:
    case cudf::type_id::UINT32:
    case cudf::type_id::TIMESTAMP_DAYS: // Velox DATE is TypeKind::INTEGER
    case cudf::type_id::DURATION_DAYS:
      return columnKey(HashKind::kInt32, 0);
    case cudf::type_id::INT64:
    case cudf::type_id::UINT64:
    case cudf::type_id::DECIMAL64:
    case cudf::type_id::DURATION_SECONDS:
    case cudf::type_id::DURATION_MILLISECONDS:
    case cudf::type_id::DURATION_MICROSECONDS:
    case cudf::type_id::DURATION_NANOSECONDS:
      return columnKey(HashKind::kInt64, 0);
    case cudf::type_id::DECIMAL32:
      return columnKey(HashKind::kDecimal32, 0);
    case cudf::type_id::DECIMAL128:
      return columnKey(HashKind::kInt128, 0);
    case cudf::type_id::FLOAT32:
      return columnKey(HashKind::kFloat, 0);
    case cudf::type_id::FLOAT64:
      return columnKey(HashKind::kDouble, 0);
    case cudf::type_id::STRING:
      return columnKey(HashKind::kString, 0);
    case cudf::type_id::TIMESTAMP_SECONDS:
      return columnKey(HashKind::kTimestamp, 1);
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
      return columnKey(HashKind::kTimestamp, 1000);
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
      return columnKey(HashKind::kTimestamp, 1000000);
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
      return columnKey(HashKind::kTimestamp, 1000000000);
    case cudf::type_id::EMPTY:
      return columnKey(HashKind::kNullOnly, 0);
    default:
      return std::nullopt;
  }
}

std::optional<std::vector<KeyDesc>> describeKeys(
    const cudf::table_view& keys,
    const std::vector<TypePtr>& keyTypes) {
  VELOX_CHECK_EQ(
      static_cast<size_t>(keys.num_columns()),
      keyTypes.size(),
      "one Velox type per partition key column");
  std::vector<KeyDesc> descs;
  descs.reserve(keyTypes.size());
  for (cudf::size_type i = 0; i < keys.num_columns(); ++i) {
    auto desc = describeKey(keys.column(i), keyTypes[i]);
    if (!desc.has_value()) {
      return std::nullopt;
    }
    desc->columnIndex = i;
    descs.push_back(*desc);
  }
  return descs;
}

// The hash exec::HashPartitionFunction::init() precomputes for a constant
// key (VectorHasher::precompute: kNullHash for a null constant).
uint64_t constantKeyHash(const VectorPtr& constant) {
  VELOX_CHECK_NOT_NULL(constant);
  auto hasher = exec::VectorHasher::create(constant->type(), 0);
  hasher->precompute(*constant);
  SelectivityVector rows(1);
  raw_vector<uint64_t> hashes(1);
  hasher->hashPrecomputed(rows, false, hashes);
  return hashes[0];
}

// Splits 'keyChannels' into the real key columns of 'input' (in key order)
// and the full KeyDesc list (constants interleaved), or nullopt when a real
// key type has no GPU hash.
struct ResolvedKeys {
  std::vector<cudf::size_type> columnIndices; // into 'input'
  std::vector<TypePtr> columnTypes;
  std::optional<std::vector<KeyDesc>> descs;
};

ResolvedKeys resolveKeys(
    const cudf::table_view& input,
    const std::vector<column_index_t>& keyChannels,
    const std::vector<TypePtr>& keyTypes,
    const std::vector<VectorPtr>& constValues) {
  VELOX_CHECK_EQ(keyChannels.size(), keyTypes.size());
  ResolvedKeys resolved;
  std::vector<KeyDesc> descs;
  descs.reserve(keyChannels.size());
  size_t constIndex = 0;
  bool gpu = true;
  for (size_t i = 0; i < keyChannels.size(); ++i) {
    if (keyChannels[i] == kConstantChannel) {
      VELOX_CHECK_LT(constIndex, constValues.size(), "constant key missing");
      descs.push_back(KeyDesc{
          HashKind::kConstant,
          -1,
          0,
          constantKeyHash(constValues[constIndex++])});
      continue;
    }
    const auto column = static_cast<cudf::size_type>(keyChannels[i]);
    VELOX_CHECK_LT(column, input.num_columns(), "partition key out of range");
    auto desc = describeKey(input.column(column), keyTypes[i]);
    if (desc.has_value()) {
      desc->columnIndex = static_cast<int32_t>(resolved.columnIndices.size());
      descs.push_back(*desc);
    } else {
      gpu = false;
    }
    resolved.columnIndices.push_back(column);
    resolved.columnTypes.push_back(keyTypes[i]);
  }
  VELOX_CHECK_EQ(constIndex, constValues.size(), "unused constant key values");
  if (gpu) {
    resolved.descs = std::move(descs);
  }
  return resolved;
}

// Velox's own partition function over the keys brought to the host: the
// reference for every key type the kernel does not cover (complex types,
// custom-comparison types, dictionary columns).
// 'keys' holds the real key columns in key order; 'keyChannels' is the full
// key list (kConstantChannel for constants) so that the host function sees
// the same key sequence the GPU kernel would.
std::vector<uint32_t> hostPartitionIds(
    const cudf::table_view& keys,
    const std::vector<TypePtr>& columnTypes,
    const std::vector<column_index_t>& keyChannels,
    const std::vector<VectorPtr>& constValues,
    uint32_t numPartitions,
    bool localExchange,
    memory::MemoryPool* pool,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  VELOX_CHECK_NOT_NULL(
      pool, "a memory pool is required to hash these partition keys");
  std::vector<std::string> names;
  names.reserve(columnTypes.size());
  for (size_t i = 0; i < columnTypes.size(); ++i) {
    names.push_back(fmt::format("k{}", i));
  }
  auto rowType = ROW(std::move(names), std::vector<TypePtr>(columnTypes));
  auto rows = with_arrow::toVeloxColumn(keys, pool, rowType, "k", stream, mr);
  // Patch 66: the Arrow import types the columns by their Arrow format (a
  // TIMESTAMP WITH TIME ZONE comes back as BIGINT); the partition function
  // below hashes by the key types, and a hasher built for a type with a custom
  // comparison must see a vector of that type ("Type BIGINT does not provide
  // custom hash" otherwise). CudfToVelox does the same after its conversion.
  rows->setType(rowType);
  std::vector<column_index_t> channels;
  channels.reserve(keyChannels.size());
  column_index_t next = 0;
  for (auto channel : keyChannels) {
    channels.push_back(channel == kConstantChannel ? kConstantChannel : next++);
  }
  exec::HashPartitionFunction function(
      localExchange,
      static_cast<int>(numPartitions),
      rowType,
      channels,
      constValues);
  std::vector<uint32_t> partitions;
  const auto single = function.partition(*rows, partitions);
  if (single.has_value()) {
    partitions.assign(rows->size(), *single);
  }
  return partitions;
}

} // namespace

bool veloxHashSupportsKeyType(const TypePtr& type) {
  if (isTimestampWithTimeZoneType(type)) {
    return true; // Patch 65: hashed by instant, as the CPU does.
  }
  if (type->providesCustomComparison()) {
    return false;
  }
  switch (type->kind()) {
    case TypeKind::BOOLEAN:
    case TypeKind::TINYINT:
    case TypeKind::SMALLINT:
    case TypeKind::INTEGER:
    case TypeKind::BIGINT:
    case TypeKind::HUGEINT:
    case TypeKind::REAL:
    case TypeKind::DOUBLE:
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
    case TypeKind::TIMESTAMP:
    case TypeKind::UNKNOWN:
      return true;
    default:
      return false;
  }
}

rmm::device_uvector<uint32_t> veloxHashPartitionIds(
    const cudf::table_view& keys,
    const std::vector<TypePtr>& keyTypes,
    uint32_t numPartitions,
    bool localExchange,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto descs = describeKeys(keys, keyTypes);
  VELOX_CHECK(
      descs.has_value(),
      "veloxHashPartitionIds: a partition key type has no GPU hash");
  return detail::veloxHashPartitionIdsOnDevice(
      keys, *descs, numPartitions, localExchange, stream, mr);
}

std::optional<uint32_t> veloxConstantKeysPartition(
    const std::vector<column_index_t>& keyChannels,
    const std::vector<VectorPtr>& constValues,
    uint32_t numPartitions,
    bool localExchange) {
  VELOX_CHECK_GT(numPartitions, 0);
  for (auto channel : keyChannels) {
    if (channel != kConstantChannel) {
      return std::nullopt;
    }
  }
  if (keyChannels.empty()) {
    return 0;
  }
  // Same hashing as HashPartitionFunction::partition() over precomputed
  // hashers: mix the constants' hashes in key order.
  exec::HashPartitionFunction function(
      localExchange,
      static_cast<int>(numPartitions),
      ROW({}, {}),
      keyChannels,
      constValues);
  auto rows = std::make_shared<RowVector>(
      constValues[0]->pool(),
      ROW({}, {}),
      nullptr,
      1,
      std::vector<VectorPtr>{});
  std::vector<uint32_t> partitions;
  const auto single = function.partition(*rows, partitions);
  if (single.has_value()) {
    return *single;
  }
  VELOX_CHECK_EQ(partitions.size(), 1);
  return partitions[0];
}

std::pair<std::unique_ptr<cudf::table>, std::vector<cudf::size_type>>
veloxHashPartition(
    const cudf::table_view& input,
    const std::vector<column_index_t>& keyChannels,
    const std::vector<TypePtr>& keyTypes,
    const std::vector<VectorPtr>& constValues,
    uint32_t numPartitions,
    bool localExchange,
    memory::MemoryPool* pool,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  VELOX_CHECK_GT(numPartitions, 0);
  const auto numRows = input.num_rows();
  auto resolved = resolveKeys(input, keyChannels, keyTypes, constValues);
  const auto keys = input.select(resolved.columnIndices);
  rmm::device_uvector<uint32_t> ids(0, stream, mr);
  if (resolved.descs.has_value()) {
    ids = detail::veloxHashPartitionIdsOnDevice(
        keys, *resolved.descs, numPartitions, localExchange, stream, mr);
  } else {
    auto hostIds = hostPartitionIds(
        keys,
        resolved.columnTypes,
        keyChannels,
        constValues,
        numPartitions,
        localExchange,
        pool,
        stream,
        mr);
    VELOX_CHECK_EQ(hostIds.size(), static_cast<size_t>(numRows));
    ids = rmm::device_uvector<uint32_t>(hostIds.size(), stream, mr);
    if (!hostIds.empty()) {
      CUDF_CUDA_TRY(cudaMemcpyAsync(
          ids.data(),
          hostIds.data(),
          hostIds.size() * sizeof(uint32_t),
          cudaMemcpyHostToDevice,
          stream.get()));
      stream.sync();
    }
  }
  cudf::column_view map(
      cudf::data_type{cudf::type_id::UINT32}, numRows, ids.data(), nullptr, 0);
  return cudf::partition(
      input, map, static_cast<cudf::size_type>(numPartitions), stream, mr);
}

} // namespace facebook::velox::cudf_velox
