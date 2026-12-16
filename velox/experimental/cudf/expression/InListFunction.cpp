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

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/InListFunction.h"
#include "velox/experimental/cudf/expression/prestosql/MapFunctions.h"

#include "velox/core/Expressions.h"
#include "velox/vector/BaseVector.h"
#include "velox/vector/ComplexVector.h"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/search.hpp>
#include <cudf/table/table.hpp>
#include <cudf/transform.hpp>
#include <cudf/types.hpp>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

namespace facebook::velox::cudf_velox {

namespace {

// The elements of the constant array of an IN list: the vector that holds
// them and the range of the list in it.
struct ListElements {
  VectorPtr elements;
  vector_size_t offset{0};
  vector_size_t size{0};
};

// Returns the elements of 'wrapper', a one-row vector over an array (the
// value vector of a constant, or the vector made of its Variant); nullopt for
// a NULL array and for a vector that wraps no array.
std::optional<ListElements> listElements(const VectorPtr& wrapper) {
  if (wrapper == nullptr || wrapper->size() == 0 || wrapper->isNullAt(0)) {
    return std::nullopt;
  }
  const auto* base = wrapper->wrappedVector();
  if (base->encoding() != VectorEncoding::Simple::ARRAY) {
    return std::nullopt;
  }
  const auto* array = base->as<ArrayVector>();
  const auto row = wrapper->wrappedIndex(0);
  return ListElements{
      array->elements(),
      array->offsetAt(row),
      array->sizeAt(row),
  };
}

// How many elements of an IN list are values and how many are NULL.
struct ListCounts {
  size_t numValues{0};
  size_t numNulls{0};
};

// Counts the elements of the constant array 'list' without a memory pool
// (canEvaluate() has none): in its value vector, or in its Variant. Nullopt
// for a NULL array and for a constant that holds no array.
std::optional<ListCounts> listCounts(const core::ConstantTypedExpr& list) {
  ListCounts counts;
  if (list.hasValueVector()) {
    const auto elements = listElements(list.valueVector());
    if (!elements.has_value()) {
      return std::nullopt;
    }
    const auto end = elements->offset + elements->size;
    for (auto row = elements->offset; row < end; ++row) {
      if (elements->elements->isNullAt(row)) {
        ++counts.numNulls;
      } else {
        ++counts.numValues;
      }
    }
    return counts;
  }
  const auto& value = list.value();
  if (value.isNull() || value.kind() != TypeKind::ARRAY) {
    return std::nullopt;
  }
  for (const auto& element : value.array()) {
    if (element.isNull()) {
      ++counts.numNulls;
    } else {
      ++counts.numValues;
    }
  }
  return counts;
}

} // namespace

bool InListFunction::canEvaluate(const core::TypedExprPtr& expr) {
  const auto minSize = CudfConfig::getInstance().inListSetMembershipMinSize;
  if (minSize <= 0 || !expr->isCallKind() || expr->inputs().size() != 2 ||
      !expr->type()->isBoolean()) {
    return false;
  }
  const auto& value = expr->inputs()[0];
  const auto& list = expr->inputs()[1];
  if (value->isConstantKind() || !list->isConstantKind() ||
      !list->type()->isArray()) {
    return false;
  }
  const auto& valueType = value->type();
  if (!isPlainType(valueType) || !prestosql::isMapLookupKeyType(valueType) ||
      !list->type()->asArray().elementType()->equivalent(*valueType)) {
    return false;
  }
  if (referencedInputFields(value).size() != 1) {
    return false;
  }
  const auto counts =
      listCounts(*list->asUnchecked<core::ConstantTypedExpr>());
  if (!counts.has_value() || counts->numValues == 0) {
    return false;
  }
  return counts->numNulls > 0 ||
      counts->numValues >= static_cast<size_t>(minSize);
}

InListFunction::InListFunction(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* pool) {
  VELOX_CHECK(
      canEvaluate(expr),
      "IN expression cannot be evaluated by InListFunction: {}",
      expr->toString());
  const auto& valueType = expr->inputs()[0]->type();
  const auto* list = expr->inputs()[1]->asUnchecked<core::ConstantTypedExpr>();
  const auto elements = listElements(
      list->hasValueVector() ? list->valueVector()
                             : list->toConstantVector(pool));
  VELOX_CHECK(
      elements.has_value(),
      "IN list must be a constant array: {}",
      expr->toString());

  // The rows of the distinct values, in list order. A repeated value adds
  // nothing to the set, and the NULLs only decide what a miss means.
  std::vector<vector_size_t> distinctRows;
  distinctRows.reserve(elements->size);
  // The rows taken so far by the hash of their value, the candidates a new
  // row is compared with.
  std::unordered_multimap<uint64_t, vector_size_t> rowsByHash;
  const auto* values = elements->elements.get();
  const auto end = elements->offset + elements->size;
  for (auto row = elements->offset; row < end; ++row) {
    if (values->isNullAt(row)) {
      hasNullElement_ = true;
      continue;
    }
    const auto hash = values->hashValueAt(row);
    const auto [first, last] = rowsByHash.equal_range(hash);
    const bool repeated =
        std::any_of(first, last, [values, row](const auto& taken) {
          return values->equalValueAt(values, row, taken.second);
        });
    if (!repeated) {
      rowsByHash.emplace(hash, row);
      distinctRows.push_back(row);
    }
  }
  VELOX_CHECK(
      !distinctRows.empty(),
      "IN list holds no value for InListFunction: {}",
      expr->toString());

  const auto numValues = static_cast<vector_size_t>(distinctRows.size());
  auto distinctValues = BaseVector::create(valueType, numValues, pool);
  for (vector_size_t i = 0; i < numValues; ++i) {
    distinctValues->copy(values, i, distinctRows[i], 1);
  }
  auto valueRows = std::make_shared<RowVector>(
      pool,
      ROW("value", valueType),
      BufferPtr(nullptr),
      numValues,
      std::vector<VectorPtr>{std::move(distinctValues)});

  // Uploaded once, on the thread's default stream from the current device
  // resource, as the keys of LookupCaseFunction are; the sync completes the
  // upload before any operator stream probes the column.
  auto stream = getDefaultStreamForCurrentThread();
  values_ = with_arrow::toCudfTable(valueRows, pool, stream, get_temp_mr());
  stream.sync();
  VELOX_CHECK_EQ(values_->num_columns(), 1);
  // cudf::contains compares the batch's column with the values and needs
  // identical types.
  VELOX_CHECK(
      values_->view().column(0).type() == veloxToCudfDataType(valueType),
      "IN: the list values' cuDF type {} differs from the value's {}",
      static_cast<int32_t>(values_->view().column(0).type().id()),
      static_cast<int32_t>(veloxToCudfDataType(valueType).id()));
}

ColumnOrView InListFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK_EQ(inputColumns.size(), 1, "IN takes the value column");
  const auto value = asView(inputColumns[0]);
  const auto listValues = values_->view().column(0);
  VELOX_CHECK(
      value.type() == listValues.type(),
      "IN: the value's cuDF type {} differs from the list values' {}",
      static_cast<int32_t>(value.type().id()),
      static_cast<int32_t>(listValues.type().id()));

  // TRUE where the row equals a list value and FALSE where it equals none,
  // under the value's null mask: a NULL row is NULL.
  auto result = cudf::contains(listValues, value, stream, mr);
  if (hasNullElement_) {
    // A row that equals no value compares with the list's NULL: only the
    // TRUE rows are known. bools_to_mask() clears a FALSE and a NULL alike.
    auto [nullMask, nullCount] =
        cudf::bools_to_mask(result->view(), stream, mr);
    if (nullCount > 0) {
      result->set_null_mask(std::move(*nullMask), nullCount);
    }
  }
  return result;
}

} // namespace facebook::velox::cudf_velox
