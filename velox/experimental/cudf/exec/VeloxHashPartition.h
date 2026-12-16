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

#include "velox/common/memory/Memory.h"
#include "velox/type/Type.h"
#include "velox/vector/BaseVector.h"

#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace facebook::velox::cudf_velox {

/// Hash partitioning that assigns every row the partition
/// velox::exec::HashPartitionFunction would assign it.
///
/// A stage with several partitioned inputs (a hash join, a UNION, a grouped
/// aggregation over several remote sources) only works when all of its
/// producers partition with the same function. The Velox PartitionedOutput
/// and LocalPartition operators use exec::HashPartitionFunction (VectorHasher
/// hashes mixed with bits::hashMix, then `hash % numPartitions`; a local
/// exchange first re-mixes the hash with XXH32). The GPU operators used
/// cudf::hash_partition (MurmurHash3), so whenever one input of a stage
/// travelled over the UCX exchange and another over the in-memory exchange
/// (a type UCX cannot carry, a CPU fallback stage), the rows of the two inputs
/// landed on different tasks and the join matched only ~1/numPartitions of
/// its rows. These functions compute Velox's hash on the GPU for the key
/// types cuDF holds, and fall back to Velox's own code on the host for the
/// rest, so GPU and CPU producers always agree.

/// True when the GPU kernel reproduces velox::exec::VectorHasher for a key of
/// this Velox type held in a cuDF column (scalar types without a custom
/// comparison). Other key types take the host fallback.
bool veloxHashSupportsKeyType(const TypePtr& type);

/// Per-row partition ids, exactly as velox::exec::HashPartitionFunction
/// computes them for 'keys' (one cuDF column per key, in key order) with
/// 'localExchange' selecting the local-exchange re-mix. Every key type must
/// satisfy veloxHashSupportsKeyType().
rmm::device_uvector<uint32_t> veloxHashPartitionIds(
    const cudf::table_view& keys,
    const std::vector<TypePtr>& keyTypes,
    uint32_t numPartitions,
    bool localExchange,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Drop-in replacement for cudf::hash_partition: partitions 'input' by the
/// Velox hash of the keys 'keyChannels' (Velox types 'keyTypes', same order)
/// and returns the reordered table with numPartitions + 1 offsets. A key
/// channel equal to velox::kConstantChannel is a constant key whose value is
/// the next entry of 'constValues' (exec::HashPartitionFunctionSpec
/// convention); its hash is the one VectorHasher::precompute() gives. With no
/// keys every row goes to partition 0, as exec::HashPartitionFunction does.
/// Keys the GPU kernel does not cover are hashed on the host through
/// velox::exec::HashPartitionFunction ('pool' holds the converted keys).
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
    rmm::device_async_resource_ref mr);

/// The partition every row of a payload goes to when all keys are constants
/// (or there are none): the Velox hash of the constants % numPartitions, 0
/// without keys. Returns nullopt when a key channel is a real column.
std::optional<uint32_t> veloxConstantKeysPartition(
    const std::vector<column_index_t>& keyChannels,
    const std::vector<VectorPtr>& constValues,
    uint32_t numPartitions,
    bool localExchange);

} // namespace facebook::velox::cudf_velox
