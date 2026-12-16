/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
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

#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"

#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <memory>

namespace facebook::velox::cudf_velox::prestosql {

/// Patch 98-arrays: VARCHAR or a plain integer (no DATE, interval, decimal or
/// TIME over it): the map key types MapElementAtFunction looks up, which
/// cudf::lower_bound compares as the CPU does, and the ones the map-literal
/// rewrites of simplifyForCudf() match as Variants.
bool isMapLookupKeyType(const TypePtr& type);

/// Patch 98-arrays: element_at(MAP literal, key column) with Presto's
/// semantics: the value of the entry whose key equals the row's key, NULL for
/// a key the map lacks and for a NULL key. The telemetry looks up a column in
/// a constant map (element_at({'Deployed' => 0, 'Staged' => 1}, status),
/// element_at({1 => 'streaming'}, max_kind); 118 sampled queries). cuDF holds
/// no MAP column, so the constant's entries become a two-column (key, value)
/// device table sorted by key once; each batch binary-searches its keys in it
/// (cudf::lower_bound), gathers the entries found and nulls the misses. Keys
/// are VARCHAR or plain integers; values any type with a cuDF scalar.
class MapElementAtFunction : public CudfFunction {
 public:
  static bool canEvaluate(const core::TypedExprPtr& expr);

  MapElementAtFunction(const core::TypedExprPtr& expr, memory::MemoryPool* pool);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

 private:
  const cudf::data_type valueType_;
  // The map's entries sorted by key: column 0 the keys, column 1 the values.
  // Null for an empty map.
  std::unique_ptr<cudf::table> entries_;
  cudf::size_type numEntries_{0};
};

} // namespace facebook::velox::cudf_velox::prestosql
