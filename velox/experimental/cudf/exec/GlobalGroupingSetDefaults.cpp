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

#include "velox/experimental/cudf/exec/GlobalGroupingSetDefaults.h"
#include "velox/experimental/cudf/exec/CudfAggregation.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"

#include "velox/common/base/Exceptions.h"
#include "velox/exec/Aggregate.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/FlatVector.h"

namespace facebook::velox::cudf_velox {

bool hasDefaultGlobalGroupingSetOutput(const core::AggregationNode& node) {
  return !node.globalGroupingSets().empty() && node.groupId().has_value() &&
      exec::isRawInput(node.step());
}

CudfVectorPtr makeDefaultGlobalGroupingSetOutput(
    const core::AggregationNode& node,
    const RowTypePtr& outputType,
    memory::MemoryPool* pool,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  VELOX_CHECK(hasDefaultGlobalGroupingSetOutput(node));
  const auto& sets = node.globalGroupingSets();
  const auto numRows = static_cast<vector_size_t>(sets.size());
  const auto& groupIdName = node.groupId().value()->name();
  const auto numKeys = node.groupingKeys().size();

  std::vector<VectorPtr> children;
  children.reserve(outputType->size());
  for (size_t i = 0; i < outputType->size(); ++i) {
    const auto& type = outputType->childAt(i);
    if (outputType->nameOf(i) == groupIdName) {
      // The group id column names the global grouping set of each row.
      auto ids = BaseVector::create<FlatVector<int64_t>>(type, numRows, pool);
      for (vector_size_t row = 0; row < numRows; ++row) {
        ids->set(row, static_cast<int64_t>(sets[row]));
      }
      children.push_back(std::move(ids));
      continue;
    }
    if (i >= numKeys) {
      const auto& aggregate = node.aggregates()[i - numKeys];
      if (isCountFunctionName(aggregate.call->name())) {
        // count, count_if and the masked count of a COUNT(DISTINCT) rewrite
        // start at 0 (CountAggregate clears the null flag in initialize).
        auto zeros = BaseVector::create<FlatVector<int64_t>>(type, numRows, pool);
        for (vector_size_t row = 0; row < numRows; ++row) {
          zeros->set(row, 0);
        }
        children.push_back(std::move(zeros));
        continue;
      }
    }
    // Grouping keys other than the group id, and every other aggregate (a
    // fresh accumulator is null): all NULL.
    auto column = BaseVector::create(type, numRows, pool);
    for (vector_size_t row = 0; row < numRows; ++row) {
      column->setNull(row, true);
    }
    children.push_back(std::move(column));
  }
  auto rows = std::make_shared<RowVector>(
      pool, outputType, nullptr, numRows, std::move(children));
  auto table = with_arrow::toCudfTable(rows, pool, stream, mr);
  return std::make_shared<CudfVector>(
      pool, outputType, numRows, std::move(table), stream);
}

} // namespace facebook::velox::cudf_velox
