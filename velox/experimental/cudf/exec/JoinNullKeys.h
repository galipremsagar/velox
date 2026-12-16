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

// What the plan node of a hash join says about rows with a NULL join key.
// Reads plan nodes only and includes no cuDF header, so that a test can use
// it without the device headers CudfHashJoin.h brings in. Defined in
// CudfHashJoin.cpp.

#include "velox/core/PlanNode.h"
#include "velox/type/Type.h"

#include <optional>
#include <vector>

namespace facebook::velox::cudf_velox {

/// Patch 142: true when a build row with a NULL join key can neither match a
/// probe row nor be output by 'joinNode' (keys compare as unequal when NULL):
/// inner, left, left semi and anti joins and the right semi filter join,
/// unless the join is null-aware or compares NULL keys as values.
bool nullBuildKeysAreDead(const core::HashJoinNode& joinNode);

/// Patch 148: true when a probe row with a NULL join key can neither match a
/// build row nor be output by 'joinNode': inner and left semi filter joins,
/// unless the join compares NULL keys as values. Every other join type
/// outputs such a row (left, full, anti, left semi project) or is not
/// claimed here.
bool nullProbeKeysAreDead(const core::HashJoinNode& joinNode);

/// Patch 148: the join keys in which a NULL makes a row of a producer dead,
/// as found by findDeadNullJoinKeys().
struct DeadNullJoinKeys {
  /// The hash join the producer's rows feed.
  core::PlanNodeId joinNodeId;
  /// The plan node that takes the producer's rows first: the join itself, or
  /// the first projection or local partition on the way to it.
  core::PlanNodeId consumerNodeId;
  /// True when the rows feed the build side of the join, false for the probe
  /// side.
  bool buildSide{false};
  /// The join keys as column positions of the producer's output type,
  /// without repeats.
  std::vector<column_index_t> keyChannels;
};

/// Patch 148: follows the rows of plan node 'producerId' up the plan under
/// 'planRoot' to the hash join they feed and returns that join's keys as
/// columns of the producer's output, when a row with a NULL in one of them is
/// dead for the join (nullBuildKeysAreDead() for the build side,
/// nullProbeKeysAreDead() for the probe side). Such rows may be dropped at
/// the producer.
///
/// Returns nullopt unless every node between the producer and the join
/// keeps the rows and their columns identifiable: a projection made of plain
/// input columns only (renamed, reordered, dropped or repeated) or a local
/// partition. A filter, a computed projection, any other node, a producer
/// with no or with several consumers and a key that is not a plain column
/// all give nullopt.
std::optional<DeadNullJoinKeys> findDeadNullJoinKeys(
    const core::PlanNodePtr& planRoot,
    const core::PlanNodeId& producerId);

} // namespace facebook::velox::cudf_velox
