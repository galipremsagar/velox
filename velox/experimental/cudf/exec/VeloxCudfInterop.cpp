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
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
#include "velox/vector/SelectivityVector.h"
#include "velox/common/base/BitUtil.h"

#include "velox/common/memory/Memory.h"
#include "velox/type/Type.h"
#include "velox/vector/BaseVector.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/arrow/Bridge.h"

#include <cudf/interop.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>

#include <cuda/stream>

#include <arrow/c/bridge.h>
#include <arrow/io/interfaces.h>
#include <arrow/table.h>

#include <cstdlib>
#include <cstring>
#include <string_view>

namespace facebook::velox::cudf_velox {

std::optional<cudf::data_type> tryVeloxToCudfDataType(const TypePtr& type) {
  if (type->providesCustomComparison()) {
    return std::nullopt;
  }
  switch (type->kind()) {
    case TypeKind::BOOLEAN:
      return cudf::data_type{cudf::type_id::BOOL8};
    case TypeKind::TINYINT:
      return cudf::data_type{cudf::type_id::INT8};
    case TypeKind::SMALLINT:
      return cudf::data_type{cudf::type_id::INT16};
    case TypeKind::INTEGER:
      if (type->isIntervalYearMonth()) {
        return std::nullopt;
      }
      if (type->isDate()) {
        return cudf::data_type{cudf::type_id::TIMESTAMP_DAYS};
      }
      return cudf::data_type{cudf::type_id::INT32};
    case TypeKind::BIGINT:
      if (type->isTime()) {
        return std::nullopt;
      }
      if (type->isDecimal()) {
        auto const decimalType =
            std::dynamic_pointer_cast<const ShortDecimalType>(type);
        if (!decimalType) {
          return std::nullopt;
        }
        auto const cudfScale = numeric::scale_type{-decimalType->scale()};
        return cudf::data_type{cudf::type_id::DECIMAL64, cudfScale};
      }
      return cudf::data_type{cudf::type_id::INT64};
    case TypeKind::HUGEINT: {
      // HUGEINT is used only for DECIMAL128
      // per facebookincubator/velox PR 4434 (May 2, 2023)
      if (!type->isDecimal()) {
        return std::nullopt;
      }
      auto const decimalType =
          std::dynamic_pointer_cast<const LongDecimalType>(type);
      if (!decimalType) {
        return std::nullopt;
      }
      auto const cudfScale = numeric::scale_type{-decimalType->scale()};
      return cudf::data_type{cudf::type_id::DECIMAL128, cudfScale};
    }
    case TypeKind::REAL:
      return cudf::data_type{cudf::type_id::FLOAT32};
    case TypeKind::DOUBLE:
      return cudf::data_type{cudf::type_id::FLOAT64};
    case TypeKind::VARCHAR:
      return cudf::data_type{cudf::type_id::STRING};
    case TypeKind::VARBINARY:
      return cudf::data_type{cudf::type_id::STRING};
    case TypeKind::TIMESTAMP:
      return cudf::data_type{CudfConfig::getInstance().timestampUnit};
    case TypeKind::ARRAY:
      if (!tryVeloxToCudfDataType(type->childAt(0))) {
        return std::nullopt;
      }
      return cudf::data_type{cudf::type_id::LIST};
    case TypeKind::ROW:
      for (size_t i = 0; i < type->size(); ++i) {
        if (!tryVeloxToCudfDataType(type->childAt(i))) {
          return std::nullopt;
        }
      }
      return cudf::data_type{cudf::type_id::STRUCT};
    case TypeKind::MAP:
    case TypeKind::UNKNOWN:
    case TypeKind::FUNCTION:
    case TypeKind::OPAQUE:
    case TypeKind::INVALID:
    default:
      return std::nullopt;
  }
}

cudf::data_type veloxToCudfDataType(const TypePtr& type) {
  if (isTimestampWithTimeZoneType(type)) {
    // Patch 65: held as the packed INT64 of TimestampWithTimeZoneType. Not
    // in tryVeloxToCudfDataType(): isTypeSupportedByCudf() keeps saying no,
    // so that the operators comparing on one keep their gates.
    return cudf::data_type{cudf::type_id::INT64};
  }
  auto result = tryVeloxToCudfDataType(type);
  if (!result) {
    CUDF_FAIL(
        "Unsupported Velox type: " +
        std::string(TypeKindName::toName(type->kind())));
  }
  return *result;
}

bool isTypeSupportedByCudf(const TypePtr& type) {
  return tryVeloxToCudfDataType(type).has_value();
}

bool isTypeHeldByCudf(const TypePtr& type) {
  return isTypeSupportedByCudf(type) || isTimestampWithTimeZoneType(type);
}

bool isRowTypeHeldByCudf(const RowTypePtr& rowType) {
  return std::all_of(
      rowType->children().begin(),
      rowType->children().end(),
      [](const TypePtr& type) { return isTypeHeldByCudf(type); });
}

namespace with_arrow {

namespace {

// The Arrow bridge (exportFlattenedVector in velox/vector/arrow/Bridge.cpp)
// flattens a DICTIONARY/CONSTANT wrapper only when its base is a flat scalar
// vector or absent. A wrapper around an ARRAY/ROW/MAP vector, a complex-typed
// constant and a dictionary over a constant are refused ("An unsupported
// nested encoding was found" / "not a scalar type"). CPU operators that feed
// the GPU produce exactly those shapes: a DISTINCT aggregation, Unnest, a
// filtering FilterProject, HashProbe and LocalPartition dictionary-wrap their
// outputs, and presto_cpp builds every ROW/ARRAY/MAP literal as a constant
// over a one-row base.
bool bridgeCannotFlatten(const BaseVector& vector) {
  switch (vector.encoding()) {
    case VectorEncoding::Simple::DICTIONARY:
    case VectorEncoding::Simple::CONSTANT:
    case VectorEncoding::Simple::SEQUENCE:
      if (vector.type()->isPrimitiveType()) {
        // Dictionary over a constant (and other non-flat bases).
        return vector.valueVector() != nullptr &&
            !vector.wrappedVector()->isFlatEncoding();
      }
      return true;
    default:
      return false;
  }
}

// Returns 'vector' or a materialised copy that the bridge can export:
// refused wrappers are flattened, ROW children, ARRAY elements and MAP keys
// and values are visited because the bridge recurses into them, and the
// children of a ROW are nulled where the ROW itself is null. The last point
// matters because Velox aggregates leave the children of a null intermediate
// ROW (max_by, avg, ...) unwritten: the bridge exports every child row and a
// TIMESTAMP or VARCHAR child then reads recycled memory ("Could not convert
// Timestamp(...) to nanoseconds").
VectorPtr materializeForArrow(VectorPtr vector) {
  if (vector == nullptr) {
    return vector;
  }
  vector = BaseVector::loadedVectorShared(vector);
  if (bridgeCannotFlatten(*vector)) {
    BaseVector::flattenVector(vector);
    // The flat copy may still carry nested encodings in its children.
    if (vector->encoding() == VectorEncoding::Simple::FLAT) {
      return vector;
    }
  }
  switch (vector->encoding()) {
    case VectorEncoding::Simple::ROW: {
      auto* row = vector->asUnchecked<RowVector>();
      const auto size = row->size();
      std::vector<VectorPtr> children = row->children();
      bool changed = false;
      const uint64_t* parentNulls = row->rawNulls();
      const bool parentHasNulls = parentNulls != nullptr &&
          !bits::isAllSet(parentNulls, 0, size, true);
      SelectivityVector live;
      if (parentHasNulls) {
        live.resize(size);
        for (vector_size_t i = 0; i < size; ++i) {
          if (bits::isBitNull(parentNulls, i)) {
            live.setValid(i, false);
          }
        }
        live.updateBounds();
      }
      for (auto& child : children) {
        auto materialized = materializeForArrow(child);
        if (parentHasNulls) {
          bool needsNulls = false;
          for (vector_size_t i = 0; i < size && !needsNulls; ++i) {
            needsNulls = bits::isBitNull(parentNulls, i) &&
                !materialized->isNullAt(i);
          }
          if (needsNulls) {
            // Copy only the rows under a non-null parent; the others stay
            // default-initialised and are marked null.
            auto masked = BaseVector::create(
                materialized->type(), size, materialized->pool());
            masked->copy(materialized.get(), live, nullptr);
            for (vector_size_t i = 0; i < size; ++i) {
              if (bits::isBitNull(parentNulls, i)) {
                masked->setNull(i, true);
              }
            }
            materialized = std::move(masked);
          }
        }
        changed = changed || materialized.get() != child.get();
        child = std::move(materialized);
      }
      if (!changed) {
        return vector;
      }
      return std::make_shared<RowVector>(
          row->pool(), row->type(), row->nulls(), size, std::move(children));
    }
    case VectorEncoding::Simple::ARRAY: {
      auto* array = vector->asUnchecked<ArrayVector>();
      auto elements = materializeForArrow(array->elements());
      if (elements.get() == array->elements().get()) {
        return vector;
      }
      return std::make_shared<ArrayVector>(
          array->pool(),
          array->type(),
          array->nulls(),
          array->size(),
          array->offsets(),
          array->sizes(),
          std::move(elements));
    }
    case VectorEncoding::Simple::MAP: {
      auto* map = vector->asUnchecked<MapVector>();
      auto keys = materializeForArrow(map->mapKeys());
      auto values = materializeForArrow(map->mapValues());
      if (keys.get() == map->mapKeys().get() &&
          values.get() == map->mapValues().get()) {
        return vector;
      }
      return std::make_shared<MapVector>(
          map->pool(),
          map->type(),
          map->nulls(),
          map->size(),
          map->offsets(),
          map->sizes(),
          std::move(keys),
          std::move(values));
    }
    default:
      return vector;
  }
}

// The batch with every column the bridge could not export replaced by a
// materialised copy; the input itself is left untouched.
RowVectorPtr materializeForArrow(const RowVectorPtr& input) {
  std::vector<VectorPtr> children = input->children();
  bool changed = false;
  for (auto& child : children) {
    auto materialized = materializeForArrow(child);
    changed = changed || materialized.get() != child.get();
    child = std::move(materialized);
  }
  if (!changed) {
    return input;
  }
  return std::make_shared<RowVector>(
      input->pool(),
      input->type(),
      input->nulls(),
      input->size(),
      std::move(children));
}

} // namespace

std::unique_ptr<cudf::table> toCudfTable(
    const facebook::velox::RowVectorPtr& veloxTable,
    facebook::velox::memory::MemoryPool* pool,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr,
    std::optional<std::string> timestampTimeZone) {
  return toCudfTable(
      veloxTable,
      pool,
      stream,
      mr,
      std::move(timestampTimeZone),
      CudfConfig::getInstance().timestampUnit);
}

std::unique_ptr<cudf::table> toCudfTable(
    const facebook::velox::RowVectorPtr& veloxTable,
    facebook::velox::memory::MemoryPool* pool,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr,
    std::optional<std::string> timestampTimeZone,
    cudf::type_id timestampType) {
  TimestampUnit unit;
  switch (timestampType) {
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
      unit = TimestampUnit::kNano;
      break;
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
      unit = TimestampUnit::kMicro;
      break;
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
      unit = TimestampUnit::kMilli;
      break;
    case cudf::type_id::TIMESTAMP_SECONDS:
      unit = TimestampUnit::kSecond;
      break;
    default:
      VELOX_UNSUPPORTED();
  }
  // Need to flattenDictionary and flattenConstant, otherwise we observe issues
  // in the null mask. Also, libcudf does not support Arrow binary, so we export
  // VARBINARY as UTF-8.
  ArrowOptions arrowOptions{
      .flattenDictionary = true,
      .flattenConstant = true,
      .timestampUnit = unit,
      .timestampTimeZone = timestampTimeZone,
      .exportVarbinaryAsString = true,
      .useDecimalTypeWidth = true};
  ArrowArray arrowArray;
  arrowArray.release = nullptr;
  ArrowSchema arrowSchema;
  arrowSchema.release = nullptr;
  // Release the exported Arrow structures on every exit path. The ArrowArray
  // release callback is what keeps the Velox vector's buffers (and the
  // buffers exportToArrow allocates from 'pool') alive; if cudf::from_arrow
  // throws (unsupported type, nested encoding) and the release is skipped,
  // those buffers stay reserved in the operator's memory pool for the life
  // of the task and the task's memory pool later fails its reservation check
  // ("pool->reservedBytes() == 0") when it is destroyed.
  //
  // Synchronize before releasing: cudf::from_arrow uses cudaMemcpyBatchAsync
  // (CUDA 13.0+) with cudaMemcpySrcAccessOrderStream, which defers reading
  // the host source buffers until the stream reaches each copy, so the Arrow
  // arrays must stay alive until the stream has executed those copies.
  struct ArrowRelease {
    ArrowArray& array;
    ArrowSchema& schema;
    cuda::stream_ref stream;
    ~ArrowRelease() {
      try {
        stream.sync();
      } catch (...) {
      }
      if (array.release) {
        array.release(&array);
      }
      if (schema.release) {
        schema.release(&schema);
      }
    }
  } releaseArrow{arrowArray, arrowSchema, stream};

  // Encodings the bridge refuses (and the children of null ROWs) are
  // materialised first; 'exportable' is 'veloxTable' when nothing needed it.
  const auto exportable = materializeForArrow(veloxTable);
  exportToArrow(
      std::dynamic_pointer_cast<facebook::velox::BaseVector>(exportable),
      arrowArray,
      pool,
      arrowOptions);
  exportToArrow(
      std::dynamic_pointer_cast<facebook::velox::BaseVector>(exportable),
      arrowSchema,
      arrowOptions);
  return cudf::from_arrow(&arrowSchema, &arrowArray, stream, mr);
}

namespace {

void setArrowFormatBackToVarbinary(ArrowSchema* schema, const TypePtr& type) {
  switch (type->kind()) {
    case TypeKind::ROW: {
      if (schema->n_children != static_cast<int64_t>(type->size())) {
        break;
      }
      for (size_t i = 0; i < type->size(); ++i) {
        setArrowFormatBackToVarbinary(schema->children[i], type->childAt(i));
      }
      break;
    }
    case TypeKind::ARRAY: {
      if (schema->n_children == 1) {
        setArrowFormatBackToVarbinary(schema->children[0], type->childAt(0));
      }
      break;
    }
    case TypeKind::VARBINARY: {
      // Each Arrow string format has a binary twin that uses the same buffers
      // ("u"/"z" for 32-bit offsets, "U"/"Z" for 64-bit offsets and "vu"/"vz"
      // for string views). The importer reads the buffers according to the
      // format, so the offset layout must be preserved when relabelling the
      // string format as binary. Binary formats are accepted as is.
      VELOX_CHECK_NOT_NULL(
          schema->format, "Missing Arrow format for VARBINARY column");
      const std::string_view format{schema->format};
      const char* varbinaryArrowFormat = nullptr;
      if (format == "u" || format == "z") {
        varbinaryArrowFormat = "z";
      } else if (format == "U" || format == "Z") {
        varbinaryArrowFormat = "Z";
      } else if (format == "vu" || format == "vz") {
        varbinaryArrowFormat = "vz";
      } else {
        VELOX_FAIL("Unexpected Arrow format for VARBINARY column: {}", format);
      }
      std::free(const_cast<char*>(schema->format));
      schema->format = nullptr;
      const size_t bufferLen = std::strlen(varbinaryArrowFormat) + 1;
      auto* buffer = static_cast<char*>(std::malloc(bufferLen));
      VELOX_CHECK_NOT_NULL(buffer);
      std::memcpy(buffer, varbinaryArrowFormat, bufferLen);
      schema->format = buffer;
      break;
    }
    default:
      break;
  }
}

RowVectorPtr toVeloxColumn(
    const cudf::table_view& table,
    memory::MemoryPool* pool,
    const std::vector<cudf::column_metadata>& metadata,
    const RowTypePtr* outputType,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  // To avoid ownership issues, we make copies of the Arrow objects
  // returned from cuDF as unique_ptrs, then mark the originals as
  // released so their destructors don't try to free the resources.
  //
  // A better solution would be alternative versions of the cuDF
  // to_arrow_host functions that return Arrow objects by value
  // or populate objects passed by reference, but that would require
  // changes to cuDF.
  //
  // seves 1/17/26

  auto arrowDeviceArray = cudf::to_arrow_host(table, stream, mr);
  ArrowArray arrayCopy = arrowDeviceArray->array;
  arrowDeviceArray->array.release = nullptr;

  auto arrowSchema = cudf::to_arrow_schema(table, metadata);
  ArrowSchema schemaCopy = *arrowSchema;
  arrowSchema->release = nullptr;

  // Override schema type recursively with outputType if provided. This is
  // needed for types like VARBINARY, which cuDF does not have: toCudfTable
  // exports them as strings (exportVarbinaryAsString), so cuDF holds them as
  // STRING columns and to_arrow_schema reports a string format ("u", or "U"
  // for 64-bit offsets). This code implements the other side of that
  // conversion, restoring the matching binary format ("z" or "Z") so that the
  // data re-imports as VARBINARY.
  if (outputType) {
    setArrowFormatBackToVarbinary(&schemaCopy, *outputType);
  }

  auto veloxTable = importFromArrowAsOwner(schemaCopy, arrayCopy, pool);

  // BaseVector to RowVector
  auto castedPtr =
      std::dynamic_pointer_cast<facebook::velox::RowVector>(veloxTable);
  VELOX_CHECK_NOT_NULL(castedPtr);
  return castedPtr;
}

template <typename Iterator>
std::vector<cudf::column_metadata>
getMetadata(Iterator begin, Iterator end, const std::string& namePrefix) {
  std::vector<cudf::column_metadata> metadata;
  int i = 0;
  for (auto c = begin; c < end; c++) {
    metadata.push_back(cudf::column_metadata(namePrefix + std::to_string(i)));
    metadata.back().children_meta = getMetadata(
        c->child_begin(), c->child_end(), namePrefix + std::to_string(i));
    i++;
  }
  return metadata;
}

// Recursively generate metadata using exact names from Velox RowType.
cudf::column_metadata getMetadataWithName(
    const facebook::velox::TypePtr& type,
    const std::string& name) {
  cudf::column_metadata meta(name);
  if (type->kind() == facebook::velox::TypeKind::ROW) {
    auto rowType =
        std::dynamic_pointer_cast<const facebook::velox::RowType>(type);
    for (size_t i = 0; i < rowType->size(); ++i) {
      meta.children_meta.push_back(
          getMetadataWithName(rowType->childAt(i), rowType->nameOf(i)));
    }
  } else if (type->kind() == facebook::velox::TypeKind::ARRAY) {
    // cudf::lists_column_view::child_column_index is 1, the first metadata is
    // offsets
    meta.children_meta.emplace_back(cudf::column_metadata(name + "_offsets"));
    meta.children_meta.push_back(
        getMetadataWithName(type->childAt(0), "element"));
  }
  return meta;
}

std::vector<cudf::column_metadata> getMetadataWithName(
    const RowTypePtr& rowType) {
  std::vector<cudf::column_metadata> metadata;
  for (size_t i = 0; i < rowType->size(); ++i) {
    metadata.push_back(
        getMetadataWithName(rowType->childAt(i), rowType->nameOf(i)));
  }
  return metadata;
}

} // namespace

facebook::velox::RowVectorPtr toVeloxColumn(
    const cudf::table_view& table,
    facebook::velox::memory::MemoryPool* pool,
    std::string namePrefix,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto metadata = getMetadata(table.begin(), table.end(), namePrefix);
  return toVeloxColumn(table, pool, metadata, nullptr, stream, mr);
}

facebook::velox::RowVectorPtr toVeloxColumn(
    const cudf::table_view& table,
    facebook::velox::memory::MemoryPool* pool,
    const facebook::velox::RowTypePtr& outputType,
    std::string namePrefix,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto metadata = getMetadata(table.begin(), table.end(), namePrefix);
  return toVeloxColumn(table, pool, metadata, &outputType, stream, mr);
}

// New overload: Accepts a Velox TypePtr for recursive metadata construction.
RowVectorPtr toVeloxColumn(
    const cudf::table_view& table,
    memory::MemoryPool* pool,
    const TypePtr& type,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  // Recursively generate metadata using Velox type names for all columns.
  // This assumes 'type' is a RowType and its children match the cudf table
  // columns.
  auto rowType =
      std::dynamic_pointer_cast<const facebook::velox::RowType>(type);
  VELOX_CHECK_NOT_NULL(rowType);
  auto metadata = getMetadataWithName(rowType);
  return toVeloxColumn(table, pool, metadata, &rowType, stream, mr);
}

} // namespace with_arrow

} // namespace facebook::velox::cudf_velox
