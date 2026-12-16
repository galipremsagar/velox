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

#include <cudf/column/column.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/types.hpp>

#include <memory>
#include <vector>

namespace facebook::velox::cudf_velox::prestosql {

/// Patch 84: ARRAY[e1, ..., en] over column expressions (Presto's
/// array_constructor) as a device lists column: the children interleaved
/// (cudf::interleave_columns) under offsets of a fixed n per row. A constant
/// child becomes a column of its scalar. The result is never null, like the
/// CPU ArrayConstructor; null children become null elements. Arrays over
/// types cuDF has no scalar for, over TIMESTAMP WITH TIME ZONE, and ARRAY[]
/// (a constant, folded before it gets here) stay on the CPU.
class ArrayConstructorFunction : public CudfFunction {
 public:
  static bool canEvaluate(const core::TypedExprPtr& expr);

  ArrayConstructorFunction(
      const core::TypedExprPtr& expr,
      memory::MemoryPool* pool);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

 private:
  cudf::data_type elementType_;
  // One entry per input: the scalar of a constant child, else nullptr.
  std::vector<std::unique_ptr<cudf::scalar>> literals_;
  size_t numInputs_{0};
  size_t numLiterals_{0};
};

/// Patch 84: contains(array(T), T) -> boolean with Presto's semantics: true
/// when an element equals the value, NULL for a null array, NULL for a null
/// value, and NULL (not false) when no element matches but the array holds a
/// null element (the match is unknown). cudf::lists::contains plus
/// cudf::lists::contains_nulls.
class ArrayContainsFunction : public CudfFunction {
 public:
  static bool canEvaluate(const core::TypedExprPtr& expr);

  ArrayContainsFunction(
      const core::TypedExprPtr& expr,
      memory::MemoryPool* pool);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

 private:
  // The constant value searched for, else nullptr (the value is a column).
  std::unique_ptr<cudf::scalar> value_;
  bool constantValue_{false};
  bool constantIsNull_{false};
};

/// Patch 98-arrays: a non-null constant of a nested type (an ARRAY or ROW
/// literal) as a one-row device column, for the functions that take such a
/// constant beside a column and repeat it to the row count of a batch.
std::unique_ptr<cudf::column> constantToDeviceColumn(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* pool,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Patch 98-arrays: true for an array expression whose elements the lists
/// algorithms below handle: the scalar kinds cuDF holds, without DECIMAL and
/// TIMESTAMP WITH TIME ZONE.
bool isArrayOfSupportedElements(const TypePtr& type);

/// Patch 98-arrays: array_distinct(array(T)) with Presto's semantics: the first
/// occurrence of every element kept, in order; a null element is one value;
/// NaNs are equal; a NULL array stays NULL (cudf::lists::distinct with
/// KEEP_FIRST). array_except(x, ARRAY[]) is rewritten to it by
/// simplifyForCudf().
class ArrayDistinctFunction : public CudfFunction {
 public:
  static bool canEvaluate(const core::TypedExprPtr& expr);

  explicit ArrayDistinctFunction(const core::TypedExprPtr& expr);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;
};

/// Patch 98-arrays: array_sort(array(T)) of one argument: ascending, nulls
/// last, strings by their bytes as the CPU compares StringViews
/// (cudf::lists::sort_lists). The form with a comparator lambda stays on the
/// CPU.
class ArraySortFunction : public CudfFunction {
 public:
  static bool canEvaluate(const core::TypedExprPtr& expr);

  explicit ArraySortFunction(const core::TypedExprPtr& expr);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;
};

/// Patch 98-arrays: array_except(x, y) and array_intersect(x, y) with Presto's
/// semantics: the distinct elements of x not in (in) y, in x's order of first
/// occurrence; a null element is one value; NULL when x or y is NULL. y is a
/// column or a constant array (the telemetry's array_intersect(coalesce(a,
/// ARRAY[]), ARRAY['sit_critical_takeover', ...])). x is first reduced to its
/// distinct elements (KEEP_FIRST) so that cudf::lists::difference_distinct and
/// intersect_distinct, which keep any one duplicate, give the CPU's order.
class ArraySetFunction : public CudfFunction {
 public:
  enum class Kind { kExcept, kIntersect };

  static bool canEvaluate(const core::TypedExprPtr& expr);

  ArraySetFunction(
      const core::TypedExprPtr& expr,
      Kind kind,
      memory::MemoryPool* pool);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

 private:
  const Kind kind_;
  // The constant y as a one-row lists column, else nullptr (y is a column).
  std::unique_ptr<cudf::column> constantRight_;
};

/// Patch 98-arrays: array_or_empty(x): x, or the empty array where x is NULL.
/// The GPU form simplifyForCudf() gives coalesce(x, ARRAY[]) (25 sampled
/// telemetry queries: COALESCE(tags, CAST(ARRAY[] AS ARRAY(VARCHAR)))); the
/// generic CoalesceFunction has no cuDF scalar for an array. No Presto function
/// of this name exists.
class ArrayOrEmptyFunction : public CudfFunction {
 public:
  static bool canEvaluate(const core::TypedExprPtr& expr);

  explicit ArrayOrEmptyFunction(const core::TypedExprPtr& expr);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;
};

} // namespace facebook::velox::cudf_velox::prestosql
