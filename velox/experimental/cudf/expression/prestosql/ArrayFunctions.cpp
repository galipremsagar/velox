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

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/AstUtils.h"
#include "velox/experimental/cudf/expression/prestosql/ArrayFunctions.h"

#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
#include "velox/vector/ComplexVector.h"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/lists/contains.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/lists/set_operations.hpp>
#include <cudf/lists/sorting.hpp>
#include <cudf/lists/stream_compaction.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reshape.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/traits.hpp>

namespace facebook::velox::cudf_velox::prestosql {

namespace {

// A column of the device type cuDF holds 'type' in, or nullopt for a type
// (TIMESTAMP WITH TIME ZONE, nested types without a scalar) kept on the CPU.
std::optional<cudf::data_type> elementDeviceType(const TypePtr& elementType) {
  if (isTimestampWithTimeZoneType(elementType)) {
    return std::nullopt;
  }
  return tryVeloxToCudfDataType(elementType);
}

std::unique_ptr<cudf::column> ownColumn(
    ColumnOrView& holder,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  return std::visit(
      [&](auto& h) -> std::unique_ptr<cudf::column> {
        using T = std::decay_t<decltype(h)>;
        if constexpr (std::is_same_v<T, cudf::column_view>) {
          return std::make_unique<cudf::column>(h, stream, mr);
        } else {
          return std::move(h);
        }
      },
      holder);
}

} // namespace

// ArrayConstructorFunction ---------------------------------------------------

bool ArrayConstructorFunction::canEvaluate(const core::TypedExprPtr& expr) {
  if (!expr->type()->isArray() || expr->inputs().empty()) {
    return false;
  }
  const auto& elementType = expr->type()->asArray().elementType();
  if (!elementDeviceType(elementType).has_value()) {
    return false;
  }
  bool hasColumn = false;
  for (const auto& input : expr->inputs()) {
    if (!input->type()->equivalent(*elementType)) {
      return false;
    }
    if (input->isConstantKind()) {
      if (!hasCudfScalar(input->type())) {
        return false;
      }
    } else {
      hasColumn = true;
    }
  }
  // Without a column there is no row count (Velox folds that case anyway).
  return hasColumn;
}

ArrayConstructorFunction::ArrayConstructorFunction(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* pool)
    : elementType_(*elementDeviceType(expr->type()->asArray().elementType())),
      numInputs_(expr->inputs().size()) {
  VELOX_CHECK(
      canEvaluate(expr),
      "array_constructor expression cannot be evaluated by "
      "ArrayConstructorFunction");
  literals_.reserve(numInputs_);
  for (const auto& input : expr->inputs()) {
    if (input->isConstantKind()) {
      // At the constant's own type; eval() brings it to the element type.
      literals_.push_back(makeScalarFromConstantExpr(input, pool));
      ++numLiterals_;
    } else {
      literals_.push_back(nullptr);
    }
  }
}

ColumnOrView ArrayConstructorFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK_EQ(
      inputColumns.size() + numLiterals_,
      numInputs_,
      "array_constructor: unexpected number of column inputs");
  auto tempMr = get_temp_mr();
  const auto numRows = asView(inputColumns[0]).size();
  // The children in element order, every one at the element type.
  std::vector<std::unique_ptr<cudf::column>> owned(numInputs_);
  std::vector<cudf::column_view> children;
  children.reserve(numInputs_);
  size_t next = 0;
  for (size_t i = 0; i < numInputs_; ++i) {
    cudf::column_view view;
    if (literals_[i] != nullptr) {
      owned[i] = cudf::make_column_from_scalar(
          *literals_[i], numRows, stream, tempMr);
      view = owned[i]->view();
    } else {
      view = asView(inputColumns[next++]);
    }
    if (view.type() != elementType_) {
      VELOX_CHECK(
          cudf::is_fixed_width(view.type()) &&
              cudf::is_fixed_width(elementType_),
          "array_constructor child type does not match the element type: {} vs {}",
          static_cast<int>(view.type().id()),
          static_cast<int>(elementType_.id()));
      owned[i] = cudf::cast(view, elementType_, stream, tempMr);
      view = owned[i]->view();
    }
    children.push_back(view);
  }
  std::unique_ptr<cudf::column> child;
  if (numInputs_ == 1) {
    child = owned[0] != nullptr
        ? std::make_unique<cudf::column>(owned[0]->view(), stream, mr)
        : ownColumn(inputColumns[0], stream, mr);
  } else {
    child = cudf::interleave_columns(cudf::table_view(children), stream, mr);
  }
  // Offsets 0, n, 2n, ...: every row has exactly n elements.
  cudf::numeric_scalar<cudf::size_type> zero(0, true, stream, tempMr);
  cudf::numeric_scalar<cudf::size_type> step(
      static_cast<cudf::size_type>(numInputs_), true, stream, tempMr);
  auto offsets = cudf::sequence(numRows + 1, zero, step, stream, mr);
  return cudf::make_lists_column(
      numRows,
      std::move(offsets),
      std::move(child),
      0,
      cudf::create_null_mask(
          0,
          cudf::mask_state::UNALLOCATED,
          stream,
          cudf::memory_resources{mr, tempMr}));
}

// ArrayContainsFunction ------------------------------------------------------

bool ArrayContainsFunction::canEvaluate(const core::TypedExprPtr& expr) {
  if (expr->inputs().size() != 2 || !expr->type()->isBoolean()) {
    return false;
  }
  const auto& array = expr->inputs()[0];
  const auto& value = expr->inputs()[1];
  if (array->isConstantKind() || !array->type()->isArray()) {
    return false;
  }
  const auto& elementType = array->type()->asArray().elementType();
  return value->type()->equivalent(*elementType) &&
      hasCudfScalar(elementType) &&
      elementDeviceType(elementType).has_value();
}

ArrayContainsFunction::ArrayContainsFunction(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* pool) {
  VELOX_CHECK(
      canEvaluate(expr),
      "contains expression cannot be evaluated by ArrayContainsFunction");
  const auto& value = expr->inputs()[1];
  if (value->isConstantKind()) {
    constantValue_ = true;
    const auto* constExpr = value->asUnchecked<core::ConstantTypedExpr>();
    const bool isNull = constExpr->hasValueVector()
        ? constExpr->valueVector()->isNullAt(0)
        : constExpr->value().isNull();
    if (isNull) {
      constantIsNull_ = true;
    } else {
      // Velox coerces the value to the element type before this point.
      value_ = makeScalarFromConstantExpr(value, pool);
    }
  }
}

ColumnOrView ArrayContainsFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  auto tempMr = get_temp_mr();
  const cudf::lists_column_view lists(asView(inputColumns[0]));
  if (constantIsNull_) {
    // contains(array, NULL) is NULL on every row.
    cudf::numeric_scalar<bool> unknown(false, false, stream, tempMr);
    return cudf::make_column_from_scalar(unknown, lists.size(), stream, mr);
  }
  std::unique_ptr<cudf::column> found = constantValue_
      ? cudf::lists::contains(lists, *value_, stream, tempMr)
      : cudf::lists::contains(lists, asView(inputColumns[1]), stream, tempMr);
  // No match in an array with a null element: unknown, so NULL.
  auto hasNullElement = cudf::lists::contains_nulls(lists, stream, tempMr);
  auto notFound = cudf::unary_operation(
      found->view(), cudf::unary_operator::NOT, stream, tempMr);
  auto unknown = cudf::binary_operation(
      notFound->view(),
      hasNullElement->view(),
      cudf::binary_operator::LOGICAL_AND,
      cudf::data_type{cudf::type_id::BOOL8},
      stream,
      tempMr);
  cudf::numeric_scalar<bool> nullValue(false, false, stream, tempMr);
  return cudf::copy_if_else(
      nullValue, found->view(), unknown->view(), stream, mr);
}

// Patch 98-arrays ------------------------------------------------------------

namespace {

// True for a non-null constant expression (a value vector or a Variant).
bool isNonNullConstant(const core::TypedExprPtr& expr) {
  if (!expr->isConstantKind()) {
    return false;
  }
  const auto* constExpr = expr->asUnchecked<core::ConstantTypedExpr>();
  return constExpr->hasValueVector() ? !constExpr->valueVector()->isNullAt(0)
                                     : !constExpr->value().isNull();
}

// True for a non-constant expression of an array type whose elements the
// lists algorithms handle.
bool isArrayColumnOfSupportedElements(const core::TypedExprPtr& expr) {
  return !expr->isConstantKind() && isArrayOfSupportedElements(expr->type());
}

} // namespace

std::unique_ptr<cudf::column> constantToDeviceColumn(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* pool,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  VELOX_CHECK(expr->isConstantKind(), "Not a constant: {}", expr->toString());
  const auto* constExpr = expr->asUnchecked<core::ConstantTypedExpr>();
  const auto constantVector = constExpr->hasValueVector()
      ? constExpr->valueVector()
      : constExpr->toConstantVector(pool);
  // One flat row of the constant: the Arrow conversion takes a RowVector of
  // flat children, and a ConstantVector wraps its value.
  auto value = BaseVector::create(expr->type(), 1, pool);
  value->copy(constantVector.get(), 0, 0, 1);
  auto row = std::make_shared<RowVector>(
      pool,
      ROW({"value"}, {expr->type()}),
      BufferPtr(nullptr),
      1,
      std::vector<VectorPtr>{std::move(value)});
  auto table = with_arrow::toCudfTable(row, pool, stream, mr);
  auto columns = table->release();
  VELOX_CHECK_EQ(columns.size(), 1);
  return std::move(columns[0]);
}

bool isArrayOfSupportedElements(const TypePtr& type) {
  if (!type->isArray()) {
    return false;
  }
  const auto& elementType = type->asArray().elementType();
  if (isTimestampWithTimeZoneType(elementType) || elementType->isDecimal() ||
      !tryVeloxToCudfDataType(elementType).has_value()) {
    return false;
  }
  switch (elementType->kind()) {
    case TypeKind::BOOLEAN:
    case TypeKind::TINYINT:
    case TypeKind::SMALLINT:
    case TypeKind::INTEGER:
    case TypeKind::BIGINT:
    case TypeKind::REAL:
    case TypeKind::DOUBLE:
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
    case TypeKind::TIMESTAMP:
      return true;
    default:
      return false;
  }
}

// ArrayDistinctFunction ------------------------------------------------------

bool ArrayDistinctFunction::canEvaluate(const core::TypedExprPtr& expr) {
  return expr->inputs().size() == 1 &&
      isArrayColumnOfSupportedElements(expr->inputs()[0]) &&
      expr->type()->equivalent(*expr->inputs()[0]->type());
}

ArrayDistinctFunction::ArrayDistinctFunction(const core::TypedExprPtr& expr) {
  VELOX_CHECK(
      canEvaluate(expr),
      "array_distinct expression cannot be evaluated by ArrayDistinctFunction");
}

ColumnOrView ArrayDistinctFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK_EQ(inputColumns.size(), 1, "array_distinct takes one column");
  const cudf::lists_column_view lists(asView(inputColumns[0]));
  // KEEP_FIRST: the kept occurrence is the first one, and cudf::lists::distinct
  // is stable, so the elements keep the CPU's order.
  return cudf::lists::distinct(
      lists,
      cudf::null_equality::EQUAL,
      cudf::nan_equality::ALL_EQUAL,
      cudf::duplicate_keep_option::KEEP_FIRST,
      stream,
      mr);
}

// ArraySortFunction ----------------------------------------------------------

bool ArraySortFunction::canEvaluate(const core::TypedExprPtr& expr) {
  return expr->inputs().size() == 1 &&
      isArrayColumnOfSupportedElements(expr->inputs()[0]) &&
      expr->type()->equivalent(*expr->inputs()[0]->type());
}

ArraySortFunction::ArraySortFunction(const core::TypedExprPtr& expr) {
  VELOX_CHECK(
      canEvaluate(expr),
      "array_sort expression cannot be evaluated by ArraySortFunction");
}

ColumnOrView ArraySortFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK_EQ(inputColumns.size(), 1, "array_sort takes one column");
  const cudf::lists_column_view lists(asView(inputColumns[0]));
  return cudf::lists::sort_lists(
      lists, cudf::order::ASCENDING, cudf::null_order::AFTER, stream, mr);
}

// ArraySetFunction -----------------------------------------------------------

bool ArraySetFunction::canEvaluate(const core::TypedExprPtr& expr) {
  if (expr->inputs().size() != 2) {
    return false;
  }
  const auto& left = expr->inputs()[0];
  const auto& right = expr->inputs()[1];
  if (!isArrayColumnOfSupportedElements(left) ||
      !right->type()->equivalent(*left->type()) ||
      !expr->type()->equivalent(*left->type())) {
    return false;
  }
  // A constant y must be a non-null array held in a value vector (a Variant
  // would need a pool to materialise); a NULL constant folds the result to
  // NULL on the CPU anyway.
  if (right->isConstantKind()) {
    return isNonNullConstant(right) &&
        right->asUnchecked<core::ConstantTypedExpr>()->hasValueVector();
  }
  return true;
}

ArraySetFunction::ArraySetFunction(
    const core::TypedExprPtr& expr,
    Kind kind,
    memory::MemoryPool* pool)
    : kind_(kind) {
  VELOX_CHECK(
      canEvaluate(expr),
      "array_except/array_intersect expression cannot be evaluated by "
      "ArraySetFunction");
  const auto& right = expr->inputs()[1];
  if (right->isConstantKind()) {
    // Converted once; eval() repeats the row to the batch's row count.
    auto stream = getDefaultStreamForCurrentThread();
    constantRight_ = constantToDeviceColumn(right, pool, stream, get_temp_mr());
    stream.sync();
  }
}

ColumnOrView ArraySetFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK_EQ(
      inputColumns.size(),
      constantRight_ ? 1 : 2,
      "array_except/array_intersect: unexpected number of column inputs");
  auto tempMr = get_temp_mr();
  const auto left = asView(inputColumns[0]);
  const auto numRows = left.size();
  // The distinct elements of x in order of first occurrence: the set
  // operations below keep any one duplicate, the CPU the first.
  auto leftDistinct = cudf::lists::distinct(
      cudf::lists_column_view(left),
      cudf::null_equality::EQUAL,
      cudf::nan_equality::ALL_EQUAL,
      cudf::duplicate_keep_option::KEEP_FIRST,
      stream,
      tempMr);
  std::unique_ptr<cudf::column> repeatedRight;
  cudf::column_view right;
  if (constantRight_) {
    auto repeated = cudf::repeat(
        cudf::table_view{{constantRight_->view()}}, numRows, stream, tempMr);
    auto columns = repeated->release();
    repeatedRight = std::move(columns[0]);
    right = repeatedRight->view();
  } else {
    right = asView(inputColumns[1]);
  }
  const cudf::lists_column_view leftView(leftDistinct->view());
  const cudf::lists_column_view rightView(right);
  if (kind_ == Kind::kExcept) {
    // Keeps the rows of its first argument in order (copy_if, then a stable
    // distinct over elements that are already distinct); NULL where either
    // array is NULL.
    return cudf::lists::difference_distinct(
        leftView,
        rightView,
        cudf::null_equality::EQUAL,
        cudf::nan_equality::ALL_EQUAL,
        stream,
        mr);
  }
  // intersect_distinct keeps the elements of its second argument that its
  // first argument holds, in the second argument's order: x goes second.
  return cudf::lists::intersect_distinct(
      rightView,
      leftView,
      cudf::null_equality::EQUAL,
      cudf::nan_equality::ALL_EQUAL,
      stream,
      mr);
}

// ArrayOrEmptyFunction -------------------------------------------------------

bool ArrayOrEmptyFunction::canEvaluate(const core::TypedExprPtr& expr) {
  return expr->inputs().size() == 1 && !expr->inputs()[0]->isConstantKind() &&
      expr->inputs()[0]->type()->isArray() &&
      tryVeloxToCudfDataType(expr->inputs()[0]->type()).has_value() &&
      expr->type()->equivalent(*expr->inputs()[0]->type());
}

ArrayOrEmptyFunction::ArrayOrEmptyFunction(const core::TypedExprPtr& expr) {
  VELOX_CHECK(
      canEvaluate(expr),
      "array_or_empty expression cannot be evaluated by ArrayOrEmptyFunction");
}

ColumnOrView ArrayOrEmptyFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK_EQ(inputColumns.size(), 1, "array_or_empty takes one column");
  const auto input = asView(inputColumns[0]);
  if (!input.has_nulls()) {
    // Nothing to fill. An owned subexpression result is handed on as such: a
    // view of it would dangle once FunctionExpression drops its temporaries.
    if (std::holds_alternative<std::unique_ptr<cudf::column>>(
            inputColumns[0])) {
      return std::move(std::get<std::unique_ptr<cudf::column>>(inputColumns[0]));
    }
    return input;
  }
  // A null list row may span child elements; purged, every null row is empty,
  // so dropping the null mask leaves it as the empty array.
  auto purged = cudf::purge_nonempty_nulls(input, stream, mr);
  const auto numRows = purged->size();
  auto contents = purged->release();
  VELOX_CHECK_EQ(contents.children.size(), 2, "array_or_empty: not a list");
  return cudf::make_lists_column(
      numRows,
      std::move(contents.children[0]),
      std::move(contents.children[1]),
      0,
      cudf::create_null_mask(
          0,
          cudf::mask_state::UNALLOCATED,
          stream,
          cudf::memory_resources{mr, get_temp_mr()}));
}

} // namespace facebook::velox::cudf_velox::prestosql
