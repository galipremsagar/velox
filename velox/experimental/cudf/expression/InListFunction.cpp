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

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/InListFunction.h"

#include "velox/vector/ComplexVector.h"

#include <cudf/search.hpp>
#include <cudf/transform.hpp>

#include <folly/container/F14Set.h>

#include <algorithm>
#include <span>

namespace facebook::velox::cudf_velox {
namespace {

// For short lists, keep the equality chain unless a NULL affects misses.
// A set probe avoids creating a scalar and comparison for each literal.
template <typename IsNull>
bool useSet(size_t size, IsNull isNull) {
  constexpr size_t kMinSize = 4;
  bool hasValue = false;
  bool hasNull = false;
  for (size_t i = 0; i < size; ++i) {
    if (isNull(i)) {
      hasNull = true;
    } else {
      hasValue = true;
    }
    if (hasValue && (size >= kMinSize || hasNull)) {
      return true;
    }
  }
  return false;
}

} // namespace

bool InListFunction::canEvaluate(const core::ITypedExpr& expr) {
  if (expr.inputs().size() != 2 || !expr.type()->isBoolean()) {
    return false;
  }
  const auto& value = expr.inputs()[0];
  const auto& list = expr.inputs()[1];
  const auto& type = value->type();
  // Restrict membership to types whose equality matches the AST. In
  // particular, cudf::contains and AST equality disagree on NaNs.
  if ((!type->isIntegral() && type != VARCHAR()) || !list->isConstantKind() ||
      !list->type()->isArray() ||
      !list->type()->childAt(0)->equivalent(*type)) {
    return false;
  }
  // A subexpression in a join filter can be precomputed on one side only.
  if (referencedInputFields(value).size() != 1) {
    return false;
  }
  const auto* constant = list->asUnchecked<core::ConstantTypedExpr>();
  if (constant->isNull()) {
    return false;
  }
  if (!constant->hasValueVector()) {
    const auto& values = constant->value().array();
    return useSet(values.size(), [&](size_t i) { return values[i].isNull(); });
  }
  const auto& vector = constant->valueVector();
  const auto* array = vector->wrappedVector()->as<ArrayVector>();
  if (!array) {
    return false;
  }
  const auto row = vector->wrappedIndex(0);
  const auto offset = array->offsetAt(row);
  return useSet(array->sizeAt(row), [&](size_t i) {
    return array->elements()->isNullAt(offset + i);
  });
}

InListFunction::InListFunction(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* pool) {
  const auto list = expr->inputs()[1]
                        ->asUnchecked<core::ConstantTypedExpr>()
                        ->toConstantVector(pool);
  const auto* array = list->wrappedVector()->asChecked<ArrayVector>();
  const auto row = list->wrappedIndex(0);
  const auto offset = array->offsetAt(row);
  const auto size = array->sizeAt(row);
  const auto& elements = array->elements();

  // Keep indices into the constant vector so that duplicate strings need
  // neither a host copy nor a device transfer.
  const auto hash = [&](vector_size_t i) { return elements->hashValueAt(i); };
  const auto equal = [&](vector_size_t i, vector_size_t j) {
    return elements->equalValueAt(elements.get(), i, j);
  };
  folly::F14FastSet<vector_size_t, decltype(hash), decltype(equal)> distinct(
      size, hash, equal);
  for (auto i = offset; i < offset + size; ++i) {
    if (elements->isNullAt(i)) {
      hasNull_ = true;
    } else {
      distinct.insert(i);
    }
  }
  VELOX_CHECK(!distinct.empty());
  const auto count = static_cast<vector_size_t>(distinct.size());
  auto indices = allocateIndices(count, pool);
  std::copy(
      distinct.begin(), distinct.end(), indices->asMutable<vector_size_t>());
  auto values = BaseVector::wrapInDictionary(
      nullptr, std::move(indices), count, elements);
  auto rows = std::make_shared<RowVector>(
      pool,
      ROW("value", elements->type()),
      nullptr,
      count,
      std::vector<VectorPtr>{std::move(values)});
  // Use a pool stream that stays valid if another thread closes the
  // evaluator. toCudfTable synchronizes the upload before returning.
  ensureCudaContextForThread();
  allocationStream_ = cudfGlobalStreamPool().get_stream();
  auto table =
      with_arrow::toCudfTable(rows, pool, allocationStream_, get_temp_mr());
  values_ = std::move(table->release().front());
}

ColumnOrView InListFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK_EQ(inputColumns.size(), 1);
  // contains preserves NULL probes. If the list includes NULL, a miss is
  // unknown as well, so only the TRUE entries are valid.
  auto result = cudf::contains(
      values_->view(), asView(inputColumns[0]), stream, withTempMr(mr));
  if (allocationStream_.get() != stream.get()) {
    // Order deallocation of the list after the asynchronous probe.
    cudf::detail::join_streams(std::span{&stream, 1}, allocationStream_);
  }
  if (hasNull_) {
    auto [mask, nullCount] =
        cudf::bools_to_mask(result->view(), stream, withTempMr(mr));
    if (nullCount > 0) {
      result->set_null_mask(std::move(*mask), nullCount);
    }
  }
  return result;
}

} // namespace facebook::velox::cudf_velox
