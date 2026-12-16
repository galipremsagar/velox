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

#include "velox/type/Filter.h"
#include "velox/type/Subfield.h"
#include "velox/type/Type.h"

#include <cudf/ast/expressions.hpp>
#include <cudf/scalar/scalar.hpp>

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace cudf {
namespace ast {
class tree;
}
} // namespace cudf

namespace facebook::velox::cudf_velox {

struct SubfieldFilterDecimalType {
  cudf::type_id type;
  int32_t scale;
};

// Physical cuDF storage type and scale for each top-level decimal input field.
using SubfieldFilterDecimalTypes =
    std::unordered_map<std::string, SubfieldFilterDecimalType>;

bool hasDecimalSubfieldFilter(
    const common::SubfieldFilters& subfieldFilters,
    const RowTypePtr& inputRowSchema);

/// Patch 42: returns whether createAstFromSubfieldFilter() converts 'filter':
/// its kind has a case in the conversion and, for a MultiRange, so has every
/// child. Mirrors that switch, so the two cannot drift: a filter this rejects
/// is one the conversion raises VELOX_NYI for, and the cuDF Hive connector
/// keeps a scan that carries one on the CPU data source.
bool isSubfieldFilterSupportedByCudf(const common::Filter& filter);

// Convert subfield filters to cudf AST. 'timestampType' is the cuDF type the
// reader gives TIMESTAMP columns (CudfHiveConfig parquet.reader.timestamp-type,
// TIMESTAMP_MILLISECONDS by default; seconds, milli-, micro- or nanoseconds):
// the literals of a TimestampRange take that unit (patch 42).
cudf::ast::expression const& createAstFromSubfieldFilter(
    const common::Subfield& subfield,
    const common::Filter& filter,
    cudf::ast::tree& tree,
    std::vector<std::unique_ptr<cudf::scalar>>& scalars,
    const RowTypePtr& inputRowSchema,
    const SubfieldFilterDecimalTypes* decimalTypes = nullptr,
    cudf::type_id timestampType = cudf::type_id::TIMESTAMP_MILLISECONDS);

// Build a single AST expression representing logical AND of all filters in
// 'subfieldFilters'. The resulting expression reference is owned by the passed
// 'tree'. See createAstFromSubfieldFilter() for 'timestampType'.
cudf::ast::expression const& createAstFromSubfieldFilters(
    const common::SubfieldFilters& subfieldFilters,
    cudf::ast::tree& tree,
    std::vector<std::unique_ptr<cudf::scalar>>& scalars,
    const RowTypePtr& inputRowSchema,
    const SubfieldFilterDecimalTypes* decimalTypes = nullptr,
    cudf::type_id timestampType = cudf::type_id::TIMESTAMP_MILLISECONDS);

} // namespace facebook::velox::cudf_velox
