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
#include "velox/experimental/cudf/expression/prestosql/MapFunctions.h"

#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
#include "velox/vector/ComplexVector.h"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/memory_resource.hpp>

namespace facebook::velox::cudf_velox::prestosql {

bool isMapLookupKeyType(const TypePtr& type) {
  if (type->isVarchar()) {
    return true;
  }
  if (type->isDate() || type->isIntervalDayTime() || type->isDecimal()) {
    return false;
  }
  switch (type->kind()) {
    case TypeKind::TINYINT:
    case TypeKind::SMALLINT:
    case TypeKind::INTEGER:
    case TypeKind::BIGINT:
      // Rejects TIME and INTERVAL YEAR TO MONTH over these kinds.
      return tryVeloxToCudfDataType(type).has_value();
    default:
      return false;
  }
}

namespace {

bool isSupportedValueType(const TypePtr& type) {
  return hasCudfScalar(type) && !isTimestampWithTimeZoneType(type) &&
      !type->isDecimal() && tryVeloxToCudfDataType(type).has_value();
}

// The MapVector row a constant MAP expression holds, or nullptr.
const MapVector* constantMapVector(const core::TypedExprPtr& expr) {
  if (!expr->isConstantKind() || !expr->type()->isMap()) {
    return nullptr;
  }
  const auto* constExpr = expr->asUnchecked<core::ConstantTypedExpr>();
  if (!constExpr->hasValueVector() || constExpr->valueVector()->isNullAt(0)) {
    return nullptr;
  }
  const auto* base = constExpr->valueVector()->wrappedVector();
  if (base->encoding() != VectorEncoding::Simple::MAP) {
    return nullptr;
  }
  return base->as<MapVector>();
}

} // namespace

bool MapElementAtFunction::canEvaluate(const core::TypedExprPtr& expr) {
  if (expr->inputs().size() != 2) {
    return false;
  }
  const auto& map = expr->inputs()[0];
  const auto& key = expr->inputs()[1];
  if (constantMapVector(map) == nullptr || key->isConstantKind()) {
    return false;
  }
  const auto& mapType = map->type()->asMap();
  return key->type()->equivalent(*mapType.keyType()) &&
      expr->type()->equivalent(*mapType.valueType()) &&
      isMapLookupKeyType(mapType.keyType()) &&
      isSupportedValueType(mapType.valueType());
}

MapElementAtFunction::MapElementAtFunction(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* pool)
    : valueType_(veloxToCudfDataType(expr->type())) {
  VELOX_CHECK(
      canEvaluate(expr),
      "element_at expression cannot be evaluated by MapElementAtFunction");
  const auto& map = expr->inputs()[0];
  const auto& mapType = map->type()->asMap();
  const auto* mapVector = constantMapVector(map);
  const auto& wrapper = map->asUnchecked<core::ConstantTypedExpr>()->valueVector();
  const auto row = wrapper->wrappedIndex(0);
  const auto offset = mapVector->offsetAt(row);
  numEntries_ = mapVector->sizeAt(row);
  if (numEntries_ == 0) {
    return;
  }
  // The entries as flat (key, value) columns of one RowVector, the shape the
  // Arrow conversion takes.
  auto keys = BaseVector::create(mapType.keyType(), numEntries_, pool);
  keys->copy(mapVector->mapKeys().get(), 0, offset, numEntries_);
  auto values = BaseVector::create(mapType.valueType(), numEntries_, pool);
  values->copy(mapVector->mapValues().get(), 0, offset, numEntries_);
  auto entries = std::make_shared<RowVector>(
      pool,
      ROW({"key", "value"}, {mapType.keyType(), mapType.valueType()}),
      BufferPtr(nullptr),
      numEntries_,
      std::vector<VectorPtr>{std::move(keys), std::move(values)});
  auto stream = getDefaultStreamForCurrentThread();
  auto tempMr = get_temp_mr();
  auto table = with_arrow::toCudfTable(entries, pool, stream, tempMr);
  // Sorted by key for the binary search of eval(). Presto's maps hold no
  // duplicate and no NULL key.
  entries_ = cudf::sort_by_key(
      table->view(),
      cudf::table_view{{table->view().column(0)}},
      {cudf::order::ASCENDING},
      {cudf::null_order::AFTER},
      stream,
      tempMr);
  stream.sync();
}

ColumnOrView MapElementAtFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK_EQ(
      inputColumns.size(), 1, "element_at over a constant map takes one column");
  auto tempMr = get_temp_mr();
  const auto keys = asView(inputColumns[0]);
  auto nullValue = cudf::make_default_constructed_scalar(valueType_, stream, tempMr);
  nullValue->set_valid_async(false, stream);
  if (numEntries_ == 0) {
    return cudf::make_column_from_scalar(*nullValue, keys.size(), stream, mr);
  }
  const auto entries = entries_->view();
  // The first entry whose key is not below the row's key: a NULL key sorts
  // after every entry (an index past the end).
  auto positions = cudf::lower_bound(
      cudf::table_view{{entries.column(0)}},
      cudf::table_view{{keys}},
      {cudf::order::ASCENDING},
      {cudf::null_order::AFTER},
      stream,
      tempMr);
  auto gathered = cudf::gather(
      entries,
      positions->view(),
      cudf::out_of_bounds_policy::NULLIFY,
      stream,
      cudf::memory_resources{tempMr, tempMr});
  // The entry found is the row's only when its key equals the row's key; a
  // NULL on either side compares as NULL, which copy_if_else reads as false.
  auto found = cudf::binary_operation(
      gathered->get_column(0).view(),
      keys,
      cudf::binary_operator::EQUAL,
      cudf::data_type{cudf::type_id::BOOL8},
      stream,
      tempMr);
  return cudf::copy_if_else(
      gathered->get_column(1).view(), *nullValue, found->view(), stream, mr);
}

} // namespace facebook::velox::cudf_velox::prestosql
