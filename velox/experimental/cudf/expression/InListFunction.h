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

#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"

#include <cudf/table/table.hpp>

#include <memory>

namespace facebook::velox::cudf_velox {

/// Patch 145: x IN (c1, ..., cN) over a constant list as one set-membership
/// kernel, cudf::contains(values, x), with the distinct non-NULL list values
/// uploaded once, in the constructor, as a device column the function keeps.
/// A batch then costs a fixed number of device operations whatever N is: the
/// AST and JIT evaluators expand the list into N equalities and N - 1 ORs
/// over N literal scalars, and cuDF pays for every literal on every call
/// (the JIT path builds a one-row column from each scalar and a device view
/// of it, four stream synchronisations per VARCHAR literal; the AST
/// interpreter reads each scalar's validity on the host).
///
/// Presto's three-valued result: NULL for a NULL x; TRUE when x equals a
/// list value; otherwise NULL when the list holds a NULL and FALSE when it
/// does not. The equality chain drops a NULL list element and gives FALSE in
/// its place, so a list with a NULL beside its values takes this function at
/// any length.
///
/// Admitted for VARCHAR and the plain integer types, whose values
/// cudf::contains compares as the chain's EQUAL does. REAL and DOUBLE keep
/// the chain (cudf::contains treats NaN as equal to NaN, the chain's EQUAL
/// is IEEE); BOOLEAN, DATE and the other types the chain takes keep it as
/// well.
class InListFunction : public CudfFunction {
 public:
  /// True for in(x, <constant array>) when 'x' is a non-constant expression
  /// of an admitted type over exactly one input column, the array's elements
  /// have the type of 'x', and the array holds either at least
  /// CudfConfig::inListSetMembershipMinSize values or a NULL beside at least
  /// one value. One input column, so that the node never spans the two sides
  /// of a join filter. A NULL array, an array of NULLs only and an empty
  /// array keep the equality chain's handling.
  static bool canEvaluate(const core::TypedExprPtr& expr);

  InListFunction(const core::TypedExprPtr& expr, memory::MemoryPool* pool);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

 private:
  // The distinct non-NULL list values, one column of at least one row and
  // without a null mask. Read by every batch, never written after the
  // constructor.
  std::unique_ptr<cudf::table> values_;
  // True when the list holds a NULL beside its values: a row that equals no
  // value is then NULL, not FALSE.
  bool hasNullElement_{false};
};

} // namespace facebook::velox::cudf_velox
