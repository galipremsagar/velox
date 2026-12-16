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

#include "velox/experimental/cudf/exec/CudfOperator.h"
#include "velox/experimental/cudf/vector/CudfVector.h"

#include "velox/core/PlanNode.h"

#include <cudf/table/table.hpp>

#include <memory>
#include <string>
#include <vector>

namespace facebook::velox::cudf_velox {

/// Patch 118: UNNEST on the GPU. Each ARRAY (or MAP) of an input row is
/// expanded into one output row per element and the replicated columns are
/// repeated; several unnested columns are zipped by position, the shorter
/// ones padded with NULLs to the longest of the row, as Presto's UNNEST does;
/// a row whose arrays are all empty or NULL produces no output row; the
/// optional ordinality column counts the elements of a row from 1. A MAP
/// gives two columns, key and value, either of which the plan may prune (a
/// MAP is not a type cuDF holds in this build, so such a node stays on the
/// CPU until it is; the code is ready for it). The marker column (an output
/// row for an input row without elements, Spark's form) is not evaluated
/// here: such a node stays on the CPU, as every node this operator declines
/// (the CPU Unnest is always a valid form).
///
/// One list: cudf::explode (explode_position with ordinality). Several
/// lists: a list of the positions 0 .. max count - 1 of each row is exploded
/// together with the row index, and each unnested column is gathered from
/// its list's child at offset + position, NULL past the end of a shorter
/// list.
class CudfUnnest : public CudfOperatorBase {
 public:
  CudfUnnest(
      int32_t operatorId,
      exec::DriverCtx* driverCtx,
      const std::shared_ptr<const core::UnnestNode>& unnestNode);

  /// Whether the GPU evaluates 'node'; otherwise 'reason' says why not.
  static bool canRunOnGpu(const core::UnnestNode& node, std::string& reason);

  bool needsInput() const override {
    return !noMoreInput_ && input_ == nullptr;
  }

  bool isFinished() override {
    return noMoreInput_ && input_ == nullptr;
  }

  exec::BlockingReason isBlocked(ContinueFuture* /*future*/) override {
    return exec::BlockingReason::kNotBlocked;
  }

 protected:
  void doAddInput(RowVectorPtr input) override;
  RowVectorPtr doGetOutput() override;

 private:
  struct UnnestColumn {
    column_index_t channel;
    bool isMap;
    // One output per array (the element), two per map (key, value); false
    // when the plan prunes it.
    std::vector<bool> emitted;
  };

  // Appends the output column(s) of 'unnest' made from 'elements', the
  // exploded or gathered elements of its list.
  void appendUnnested(
      const UnnestColumn& unnest,
      std::unique_ptr<cudf::column> elements,
      std::vector<std::unique_ptr<cudf::column>>& outputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const;

  std::vector<column_index_t> replicateChannels_;
  std::vector<UnnestColumn> unnestColumns_;
  const bool withOrdinality_;
};

} // namespace facebook::velox::cudf_velox
