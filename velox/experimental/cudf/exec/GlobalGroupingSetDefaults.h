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

#include "velox/core/PlanNode.h"
#include "velox/experimental/cudf/vector/CudfVector.h"

#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

namespace facebook::velox::cudf_velox {

/// True when 'node' must emit default rows for its global grouping sets on
/// empty input: GROUPING SETS with an empty set, ROLLUP or CUBE planned as
/// GroupId + aggregation (groupId() set, globalGroupingSets() non-empty) on a
/// raw-input step (PARTIAL or SINGLE). Mirrors
/// GroupingSet::hasDefaultGlobalGroupingSetOutput() of the CPU operator.
bool hasDefaultGlobalGroupingSetOutput(const core::AggregationNode& node);

/// The default output of such a node when it saw no input rows, as
/// GroupingSet::getDefaultGlobalGroupingSetOutput() builds it: one row per
/// global grouping set with every grouping key NULL, the group id column set
/// to the set number, count-like aggregates 0 and every other aggregate the
/// NULL of a fresh accumulator (for a PARTIAL step the NULL intermediate
/// state, which the final step treats as the identity). The rows are built on
/// the host and moved to the device.
CudfVectorPtr makeDefaultGlobalGroupingSetOutput(
    const core::AggregationNode& node,
    const RowTypePtr& outputType,
    memory::MemoryPool* pool,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

} // namespace facebook::velox::cudf_velox
