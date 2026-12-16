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

#include "velox/experimental/cudf/expression/LambdaFunctions.h"

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/Utilities.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluatorRegistry.h"
#include "velox/experimental/cudf/expression/NullMask.h"

#include "velox/common/base/Exceptions.h"
#include "velox/core/Expressions.h"
#include "velox/vector/BaseVector.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/ConstantVector.h"

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/lists/explode.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/lists/stream_compaction.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda_runtime_api.h>

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace facebook::velox::cudf_velox {
namespace {

// The lambda function a call names, by the name without the function prefix.
std::optional<LambdaExpression::Kind> lambdaKind(
    const core::TypedExprPtr& expr) {
  if (!expr->isCallKind()) {
    return std::nullopt;
  }
  const auto& name = expr->asUnchecked<core::CallTypedExpr>()->name();
  const auto& prefix = CudfConfig::getInstance().functionNamePrefix;
  if (name.size() <= prefix.size() ||
      name.compare(0, prefix.size(), prefix) != 0) {
    return std::nullopt;
  }
  const auto base = std::string_view(name).substr(prefix.size());
  if (base == "transform") {
    return LambdaExpression::Kind::kTransform;
  }
  if (base == "filter") {
    return LambdaExpression::Kind::kFilter;
  }
  if (base == "any_match") {
    return LambdaExpression::Kind::kAnyMatch;
  }
  if (base == "all_match") {
    return LambdaExpression::Kind::kAllMatch;
  }
  if (base == "none_match") {
    return LambdaExpression::Kind::kNoneMatch;
  }
  return std::nullopt;
}

// The constant of a non-null constant ARRAY expression, or nullptr for any
// other expression; a NULL array literal is left to the CPU.
const core::ConstantTypedExpr* constantArray(const core::TypedExprPtr& expr) {
  if (!expr->isConstantKind() || !expr->type()->isArray()) {
    return nullptr;
  }
  const auto* constant = expr->asUnchecked<core::ConstantTypedExpr>();
  return constant->isNull() ? nullptr : constant;
}

// The number of elements of the array a non-null constant ARRAY holds: a
// constant vector over a one-row ArrayVector, as the plans of a Presto query
// and the SQL parser carry their array literals, or a Variant.
vector_size_t constantArraySize(const core::ConstantTypedExpr& constant) {
  if (!constant.hasValueVector()) {
    return static_cast<vector_size_t>(constant.value().array().size());
  }
  const auto& vector = constant.valueVector();
  const auto* array = vector->wrappedVector()->as<ArrayVector>();
  VELOX_CHECK_NOT_NULL(
      array,
      "Constant array vector wraps no ArrayVector: {}",
      vector->type()->toString());
  return array->sizeAt(vector->wrappedIndex(0));
}

// A one-row lists column holding the array of 'arrayVector', built as
// ArrayAccessFunctions.cpp builds the constant array of element_at: the one
// Velox value crosses to the device, an Arrow round trip and a
// synchronization, once per operator; eval() repeats it per batch.
std::unique_ptr<cudf::column> constantArrayToDevice(
    const VectorPtr& arrayVector,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto literalArray =
      BaseVector::create(arrayVector->type(), 1, arrayVector->pool());
  SelectivityVector singleRow(1);
  std::vector<vector_size_t> sourceRows(1, 0);
  literalArray->copy(arrayVector.get(), singleRow, sourceRows.data());

  auto rowVector = std::make_shared<RowVector>(
      arrayVector->pool(),
      ROW({"literal_array"}, {arrayVector->type()}),
      BufferPtr(nullptr),
      1,
      std::vector<VectorPtr>{literalArray});

  auto table =
      with_arrow::toCudfTable(rowVector, arrayVector->pool(), stream, mr);
  auto columns = table->release();
  VELOX_CHECK_EQ(columns.size(), 1);
  return std::move(columns[0]);
}

// A lists column holding the one array of 'literal' 'numRows' times.
std::unique_ptr<cudf::column> repeatConstantArray(
    const cudf::column_view& literal,
    cudf::size_type numRows,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto repeated =
      cudf::repeat(cudf::table_view{{literal}}, numRows, stream, mr);
  auto repeatedColumns = repeated->release();
  VELOX_CHECK_EQ(repeatedColumns.size(), 1);
  return std::move(repeatedColumns[0]);
}

std::unique_ptr<cudf::column> ownColumn(
    ColumnOrView& holder,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  return std::visit(
      [&](auto& value) -> std::unique_ptr<cudf::column> {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, cudf::column_view>) {
          return std::make_unique<cudf::column>(value, stream, mr);
        } else {
          return std::move(value);
        }
      },
      holder);
}

// The index in the child of 'lists' of the first element its arrays cover, as
// the host value get_sliced_child() read: the first offset of a sliced view
// (offset() > 0) and 0 otherwise, where cuDF takes the offsets to start at 0
// (get_sliced_child() and cudf::explode do the same).
cudf::size_type firstElementOffset(
    const cudf::lists_column_view& lists,
    const cudf::column_view& slicedChild) {
  return slicedChild.offset() - lists.child().offset();
}

// Patch 100-lambdas: the one offset, 0, of a lists column without rows.
std::unique_ptr<cudf::column> makeZeroOffset(
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  const cudf::numeric_scalar<cudf::size_type> zero(
      0, true, stream, get_temp_mr());
  return cudf::make_column_from_scalar(zero, 1, stream, mr);
}

// Patch 100-lambdas: a column of 'type' without rows, the result of a lambda
// function over an array argument without rows (see eval()). An ARRAY carries
// the one offset 0 (make_lists_column() admits an offsets column without rows
// for a lists column without rows, the form cudf::empty_like() builds, but
// offsets_begin() is then null, which normalizedOffsets() cannot read), a ROW
// its children, each without rows; cudf::make_empty_column() takes the
// scalar types alone.
std::unique_ptr<cudf::column> makeEmptyColumn(
    const TypePtr& type,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto tempMr = get_temp_mr();
  switch (type->kind()) {
    case TypeKind::ARRAY:
      return cudf::make_lists_column(
          0,
          makeZeroOffset(stream, mr),
          makeEmptyColumn(type->childAt(0), stream, mr),
          0,
          cudf::create_null_mask(
              0,
              cudf::mask_state::UNALLOCATED,
              stream,
              cudf::memory_resources{mr, tempMr}));
    case TypeKind::ROW: {
      std::vector<std::unique_ptr<cudf::column>> children;
      children.reserve(type->size());
      for (size_t i = 0; i < type->size(); ++i) {
        children.push_back(makeEmptyColumn(type->childAt(i), stream, mr));
      }
      return cudf::make_structs_column(
          0,
          std::move(children),
          0,
          cudf::create_null_mask(
              0,
              cudf::mask_state::UNALLOCATED,
              stream,
              cudf::memory_resources{mr, tempMr}),
          stream,
          mr);
    }
    default:
      return cudf::make_empty_column(veloxToCudfDataType(type));
  }
}

// The offsets of the arrays 'lists' covers, counted from 0 as the elements the
// body sees are: a copy of the offsets when they start at 0, the offsets less
// 'firstOffset' otherwise, without a device read.
std::unique_ptr<cudf::column> normalizedOffsets(
    const cudf::lists_column_view& lists,
    cudf::size_type firstOffset,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  // Patch 100-lambdas: a lists column without rows may carry an offsets child
  // without rows (cudf::empty_like(), which a gather with an empty map and
  // cudf::repeat() with a count of 0 return), whose offsets_begin() is null:
  // a column_view of one INT32 over it fails cuDF's "Null data pointer" check
  // (column_view.cpp). eval() returns before it gets here for such a column;
  // the one offset keeps this helper total.
  if (lists.size() == 0) {
    return makeZeroOffset(stream, mr);
  }
  const cudf::column_view offsets(
      cudf::data_type{cudf::type_id::INT32},
      lists.size() + 1,
      lists.offsets_begin(),
      nullptr,
      0,
      0);
  if (firstOffset == 0) {
    return std::make_unique<cudf::column>(offsets, stream, mr);
  }
  const cudf::numeric_scalar<cudf::size_type> first(
      firstOffset, true, stream, get_temp_mr());
  return cudf::binary_operation(
      offsets, first, cudf::binary_operator::SUB, offsets.type(), stream, mr);
}

// Patch 102-lambdas: estimated device bytes of one row of the body's input
// over the exploded elements: one element of 'elements' (the child the arrays
// cover) and one row of every captured column, by type and average string
// length (Utilities.h estimateRowBytes, which reads the string columns' sizes
// on 'stream'), measured column by column, the columns having different row
// counts.
int64_t explodedBytesPerElement(
    const cudf::column_view& elements,
    const std::vector<cudf::column_view>& captures,
    cuda::stream_ref stream) {
  int64_t bytes = estimateRowBytes(cudf::table_view{{elements}}, stream);
  for (const auto& capture : captures) {
    bytes += estimateRowBytes(cudf::table_view{{capture}}, stream);
  }
  return bytes;
}

// Patch 102-lambdas: the offsets of the arrays of 'lists' on the host, its
// size() + 1 offsets as stored (a sliced view's start at its first offset),
// waiting for 'stream': the one device-to-host copy of the chunked path, as
// CudfHashJoin.cpp copies its range bounds.
std::vector<cudf::size_type> offsetsToHost(
    const cudf::lists_column_view& lists,
    cuda::stream_ref stream) {
  std::vector<cudf::size_type> host(static_cast<size_t>(lists.size()) + 1);
  const auto status = cudaMemcpyAsync(
      host.data(),
      lists.offsets_begin(),
      host.size() * sizeof(cudf::size_type),
      cudaMemcpyDeviceToHost,
      stream.get());
  VELOX_CHECK(
      status == cudaSuccess,
      "Copy of the array offsets to the host failed: {}",
      cudaGetErrorString(status));
  stream.sync();
  return host;
}

// Patch 102-lambdas: cuts the rows of the arrays with the host 'offsets'
// (their count + 1 values) into ranges whose elements stay within
// 'maxElements' and whose exploded input, the elements times
// 'bytesPerElement', within 'maxBytes', a bound of 0 not applying; a row
// whose array alone exceeds a bound forms a range of its own, as a probe row
// past the join budget does (CudfHashJoin.cpp, Patch 55). Returns the bounds
// 0 = b0 < b1 < ... < bk = rows.
std::vector<cudf::size_type> cutArrayRanges(
    const std::vector<cudf::size_type>& offsets,
    int64_t maxElements,
    int64_t maxBytes,
    int64_t bytesPerElement) {
  const auto numRows = static_cast<cudf::size_type>(offsets.size() - 1);
  std::vector<cudf::size_type> bounds{0};
  int64_t rangeElements = 0;
  for (cudf::size_type row = 0; row < numRows; ++row) {
    const int64_t rowElements =
        static_cast<int64_t>(offsets[row + 1]) - offsets[row];
    const int64_t elements = rangeElements + rowElements;
    const bool exceeds = (maxElements > 0 && elements > maxElements) ||
        (maxBytes > 0 && elements * bytesPerElement > maxBytes);
    if (exceeds && row > bounds.back()) {
      bounds.push_back(row);
      rangeElements = 0;
    }
    rangeElements += rowElements;
  }
  bounds.push_back(numRows);
  return bounds;
}

} // namespace

bool LambdaExpression::canEvaluate(const core::TypedExprPtr& expr) {
  const auto kind = lambdaKind(expr);
  if (!kind.has_value() || expr->inputs().size() != 2) {
    return false;
  }
  const auto& arrayArg = expr->inputs()[0];
  const auto& lambdaArg = expr->inputs()[1];
  if (!arrayArg->type()->isArray() || !lambdaArg->isLambdaKind()) {
    return false;
  }
  const auto* lambda = lambdaArg->asUnchecked<core::LambdaTypedExpr>();
  if (lambda->signature()->size() != 1) {
    return false;
  }
  // cuDF must hold the elements and the result; a constant array must not be
  // NULL.
  if (!tryVeloxToCudfDataType(arrayArg->type()).has_value() ||
      !tryVeloxToCudfDataType(expr->type()).has_value()) {
    return false;
  }
  if (arrayArg->isConstantKind() && constantArray(arrayArg) == nullptr) {
    return false;
  }
  switch (*kind) {
    case Kind::kTransform:
      return expr->type()->isArray();
    case Kind::kFilter:
      return expr->type()->equivalent(*arrayArg->type());
    default:
      return expr->type()->isBoolean() && lambda->body()->type()->isBoolean();
  }
}

std::shared_ptr<LambdaExpression> LambdaExpression::create(
    const core::TypedExprPtr& expr,
    const RowTypePtr& inputRowSchema,
    memory::MemoryPool* pool,
    const core::QueryConfig& config) {
  VELOX_CHECK(
      canEvaluate(expr),
      "Lambda function cannot be evaluated by LambdaExpression: {}",
      expr->toString());
  auto node = std::make_shared<LambdaExpression>();
  node->kind_ = *lambdaKind(expr);
  node->expr_ = expr;

  const auto& arrayArg = expr->inputs()[0];
  if (arrayArg->isConstantKind()) {
    const auto* constant = constantArray(arrayArg);
    VELOX_CHECK_NOT_NULL(constant);
    // The value vector of a Presto plan's literal, or a vector built from a
    // Variant-backed one.
    node->constantArray_ = constant->toConstantVector(pool);
  } else {
    node->array_ = createCudfExpression(arrayArg, inputRowSchema, pool, config);
  }

  const auto* lambda =
      expr->inputs()[1]->asUnchecked<core::LambdaTypedExpr>();
  const auto& parameter = lambda->signature()->nameOf(0);
  std::vector<std::string> names{parameter};
  std::vector<TypePtr> types{lambda->signature()->childAt(0)};
  // The input columns the body reads besides its parameter, in input order.
  // The parameter shadows an input column of its name.
  const auto referenced = referencedInputFields(lambda->body());
  for (size_t i = 0; i < inputRowSchema->size(); ++i) {
    const auto& name = inputRowSchema->nameOf(i);
    if (name != parameter && referenced.count(name) != 0) {
      names.push_back(name);
      types.push_back(inputRowSchema->childAt(i));
      node->captureIndices_.push_back(static_cast<cudf::size_type>(i));
    }
  }
  node->bodySchema_ = ROW(std::move(names), std::move(types));
  node->body_ =
      createCudfExpression(lambda->body(), node->bodySchema_, pool, config);
  return node;
}

ColumnOrView LambdaExpression::eval(
    std::vector<cudf::column_view> inputColumnViews,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr,
    bool /*finalize*/) {
  auto tempMr = get_temp_mr();

  // The array argument: a column, a computed array, or the constant repeated
  // for the batch.
  ColumnOrView arrayHolder;
  if (constantArray_ != nullptr) {
    if (constantArrayColumn_ == nullptr) {
      constantArrayColumn_ = constantArrayToDevice(constantArray_, stream, mr);
    }
    const cudf::size_type numRows =
        inputColumnViews.empty() ? 1 : inputColumnViews[0].size();
    arrayHolder = repeatConstantArray(
        constantArrayColumn_->view(), numRows, stream, tempMr);
  } else {
    arrayHolder =
        array_->eval(inputColumnViews, stream, tempMr, /*finalize=*/true);
  }
  auto listsView = asView(arrayHolder);
  VELOX_CHECK(
      listsView.type().id() == cudf::type_id::LIST,
      "Lambda function expects an array argument: {}",
      expr_->toString());
  // A NULL array may still span elements: the branch masking of if and switch
  // (FunctionExpression) nulls the rows a branch does not take by their mask
  // alone, so the arrays of the rows the CPU never evaluates keep their
  // elements, which get_sliced_child() and cudf::explode would hand the body.
  // A body function that fails on an element (from_base, a CAST from VARCHAR)
  // would then raise for a row the CPU settles without it, so such arrays are
  // emptied first; the purged column starts at offset 0.
  std::unique_ptr<cudf::column> purged;
  if (listsView.null_count() > 0 &&
      cudf::has_nonempty_nulls(listsView, stream)) {
    purged = cudf::purge_nonempty_nulls(listsView, stream, tempMr);
    listsView = purged->view();
  }
  const cudf::lists_column_view lists(listsView);
  const auto numRows = lists.size();
  // Patch 100-lambdas: no array, no result row. The operator evaluates no
  // batch without rows, but the inner call of a nested lambda runs over the
  // outer lambda's exploded elements, and when the outer arrays of the batch
  // hold no element at all (telemetry G02787: keyword arrays a FILTER(...)
  // emptied, under ANY_MATCH(kw, k -> ANY_MATCH(COALESCE(labels, ARRAY[]),
  // l -> ...))) its array argument, a captured column the explode gathered
  // with an empty map, or a constant array repeated 0 times, is a lists
  // column without rows in the form cudf::empty_like() builds: an offsets
  // child without rows, whose offsets_begin() is null. normalizedOffsets()
  // built a column_view of size() + 1 offsets over that pointer and failed
  // cuDF's "Null data pointer" check. The result of a lambda function over no
  // array needs no element, body or offset: a lists column without rows of
  // the declared type for transform and filter, no match for the matches.
  if (numRows == 0) {
    switch (kind_) {
      case Kind::kTransform:
      case Kind::kFilter:
        return makeEmptyColumn(expr_->type(), stream, mr);
      default:
        return cudf::make_empty_column(cudf::data_type{cudf::type_id::BOOL8});
    }
  }
  // Patch 102-lambdas: the captured input columns, in bodySchema_ order.
  std::vector<cudf::column_view> captures;
  captures.reserve(captureIndices_.size());
  for (const auto index : captureIndices_) {
    VELOX_CHECK_LT(static_cast<size_t>(index), inputColumnViews.size());
    captures.push_back(inputColumnViews[index]);
  }

  // Patch 102-lambdas: the exploded intermediate holds one row per element of
  // the batch's arrays (the elements get_sliced_child() covers, which
  // cudf::explode lays end to end), each the element and the captured
  // columns, and the body's temporaries are columns over every element too.
  // A batch past the element bound, or whose exploded input would take more
  // than the byte bound, is evaluated in row chunks within both, cut from the
  // arrays' offsets on the host (the one device-to-host copy of the chunked
  // path); a batch within them runs in one shot, as before, without that
  // copy. The inner call of a nested lambda gets the outer chunk's exploded
  // rows as its batch and chunks them by the same bounds.
  const auto& cudfConfig = CudfConfig::getInstance();
  const int64_t maxElements = cudfConfig.lambdaMaxExplodedElements;
  const int64_t maxBytes = cudfConfig.lambdaMaxExplodedBytes;
  std::vector<cudf::size_type> bounds{0, numRows};
  if (maxElements > 0 || maxBytes > 0) {
    const auto elements = lists.get_sliced_child(stream);
    const int64_t numElements = elements.size();
    const int64_t bytesPerElement = maxBytes > 0
        ? explodedBytesPerElement(elements, captures, stream)
        : 0;
    if ((maxElements > 0 && numElements > maxElements) ||
        (maxBytes > 0 && numElements * bytesPerElement > maxBytes)) {
      bounds = cutArrayRanges(
          offsetsToHost(lists, stream), maxElements, maxBytes, bytesPerElement);
    }
  }
  if (bounds.size() == 2) {
    return evalArrays(listsView, captures, stream, mr);
  }

  // Patch 102-lambdas: the chunks are zero-copy slices of the arrays and of
  // the captured columns (a slice of a lists column keeps its offsets;
  // get_sliced_child() and cudf::explode read the elements it covers from its
  // first offset on, and normalizedOffsets() rebases the result's offsets to
  // 0), one cudf::slice per column, which counts the nulls of every chunk in
  // one pass. Each chunk is exploded, evaluated and regrouped on its own into
  // the temporary resource, and the results, BOOL8 or lists, are concatenated
  // into 'mr'. The body is row-local, so the result is that of the whole
  // batch.
  std::vector<cudf::size_type> indices;
  indices.reserve(2 * (bounds.size() - 1));
  for (size_t i = 0; i + 1 < bounds.size(); ++i) {
    indices.push_back(bounds[i]);
    indices.push_back(bounds[i + 1]);
  }
  const auto listChunks = cudf::slice(listsView, indices, stream);
  std::vector<std::vector<cudf::column_view>> captureChunks;
  captureChunks.reserve(captures.size());
  for (const auto& capture : captures) {
    captureChunks.push_back(cudf::slice(capture, indices, stream));
  }
  std::vector<std::unique_ptr<cudf::column>> chunkResults;
  std::vector<cudf::column_view> chunkResultViews;
  chunkResults.reserve(listChunks.size());
  chunkResultViews.reserve(listChunks.size());
  for (size_t chunk = 0; chunk < listChunks.size(); ++chunk) {
    std::vector<cudf::column_view> chunkCaptures;
    chunkCaptures.reserve(captures.size());
    for (const auto& views : captureChunks) {
      chunkCaptures.push_back(views[chunk]);
    }
    chunkResults.push_back(
        evalArrays(listChunks[chunk], chunkCaptures, stream, tempMr));
    chunkResultViews.push_back(chunkResults.back()->view());
  }
  return cudf::concatenate(chunkResultViews, stream, mr);
}

std::unique_ptr<cudf::column> LambdaExpression::evalArrays(
    const cudf::column_view& listsView,
    const std::vector<cudf::column_view>& captures,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  // Patch 102-lambdas: the explode, the body and the regroup eval() ran over
  // the whole batch, over the batch or one of its row chunks.
  auto tempMr = get_temp_mr();
  const cudf::lists_column_view lists(listsView);
  const auto numRows = lists.size();
  // The elements the arrays cover, which a sliced view reads from its first
  // offset on; the offsets of the result are rebased by that value.
  auto elements = lists.get_sliced_child(stream);
  const auto firstOffset = firstElementOffset(lists, elements);

  // The body's input: the elements end to end, then the captured columns with
  // one row per element.
  std::vector<cudf::column_view> bodyInputs;
  std::unique_ptr<cudf::table> exploded;
  std::unique_ptr<cudf::column> ownedElements;
  if (captures.empty()) {
    if (elements.offset() != 0) {
      // The branch masking of if and switch in the body takes views that
      // start at row 0.
      ownedElements = std::make_unique<cudf::column>(elements, stream, tempMr);
      elements = ownedElements->view();
    }
    bodyInputs.push_back(elements);
  } else {
    // Patch 102-lambdas: the captured columns of the batch or the chunk, in
    // bodySchema_ order.
    std::vector<cudf::column_view> columns{listsView};
    columns.insert(columns.end(), captures.begin(), captures.end());
    // explode reads the elements from the same first offset on.
    exploded = cudf::explode(cudf::table_view(columns), 0, stream, tempMr);
    bodyInputs = tableViewToColumnViews(exploded->view());
  }
  const auto numElements = bodyInputs[0].size();

  // The body, finalized to the type of its Velox expression as the operator
  // finalizes a projection, so the elements of a transform have the declared
  // element type.
  const bool ownsResult = kind_ == Kind::kTransform;
  auto bodyResult = body_->eval(
      bodyInputs, stream, ownsResult ? mr : tempMr, /*finalize=*/true);
  const auto resultView = asView(bodyResult);
  VELOX_CHECK_EQ(
      resultView.size(),
      numElements,
      "Lambda body gave a row per element count mismatch: {}",
      expr_->toString());

  auto offsets =
      normalizedOffsets(lists, firstOffset, stream, ownsResult ? mr : tempMr);
  switch (kind_) {
    case Kind::kTransform:
      return cudf::make_lists_column(
          numRows,
          std::move(offsets),
          ownColumn(bodyResult, stream, mr),
          lists.null_count(),
          cudf::copy_bitmask(
              lists.parent(), stream, cudf::memory_resources{mr, tempMr}));
    case Kind::kFilter: {
      // The elements whose predicate is true stay; a NULL predicate drops its
      // element, and a NULL array stays NULL.
      auto retention = cudf::make_lists_column(
          numRows,
          std::move(offsets),
          ownColumn(bodyResult, stream, tempMr),
          0,
          cudf::create_null_mask(
              0,
              cudf::mask_state::UNALLOCATED,
              stream,
              cudf::memory_resources{tempMr, tempMr}));
      return cudf::lists::apply_retention_mask(
          lists, cudf::lists_column_view(retention->view()), stream, mr);
    }
    default: {
      auto result = matchElements(resultView, offsets->view(), stream, mr);
      // A NULL array gives NULL.
      mergeNullSourceNullsIntoResult(*result, listsView, stream, mr);
      return result;
    }
  }
}

std::unique_ptr<cudf::column> LambdaExpression::matchElements(
    const cudf::column_view& predicate,
    const cudf::column_view& offsets,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  auto tempMr = get_temp_mr();
  const auto boolType = cudf::data_type{cudf::type_id::BOOL8};

  // all_match(a, p) is NOT any_match(a, x -> NOT p(x)); NOT keeps a NULL NULL.
  cudf::column_view matches = predicate;
  std::unique_ptr<cudf::column> negated;
  if (kind_ == Kind::kAllMatch) {
    negated = cudf::unary_operation(
        predicate, cudf::unary_operator::NOT, stream, tempMr);
    matches = negated->view();
  }

  const cudf::device_span<cudf::size_type const> segments(
      offsets.data<cudf::size_type>(),
      static_cast<std::size_t>(offsets.size()));
  const auto anyAggregation =
      cudf::make_any_aggregation<cudf::segmented_reduce_aggregation>();
  // True where an element matches; NULL for an empty array and for one whose
  // predicates are all NULL, which match nothing.
  auto anyTrue = cudf::segmented_reduce(
      matches,
      segments,
      *anyAggregation,
      boolType,
      cudf::null_policy::EXCLUDE,
      stream,
      tempMr);
  const cudf::numeric_scalar<bool> falseValue(false, true, stream, tempMr);
  auto matched =
      cudf::replace_nulls(anyTrue->view(), falseValue, stream, tempMr);

  // Presto: no match beside a NULL predicate is NULL, not false.
  std::unique_ptr<cudf::column> unknown;
  if (matches.has_nulls()) {
    auto isNull = cudf::is_null(matches, stream, tempMr);
    auto anyNull = cudf::segmented_reduce(
        isNull->view(),
        segments,
        *anyAggregation,
        boolType,
        cudf::null_policy::INCLUDE,
        stream,
        tempMr);
    auto hasNull = cudf::replace_nulls(
        anyNull->view(), falseValue, stream, tempMr);
    auto notMatched = cudf::unary_operation(
        matched->view(), cudf::unary_operator::NOT, stream, tempMr);
    unknown = cudf::binary_operation(
        notMatched->view(),
        hasNull->view(),
        cudf::binary_operator::LOGICAL_AND,
        boolType,
        stream,
        tempMr);
  }

  std::unique_ptr<cudf::column> value = std::move(matched);
  if (kind_ != Kind::kAnyMatch) {
    value = cudf::unary_operation(
        value->view(), cudf::unary_operator::NOT, stream, tempMr);
  }
  if (unknown == nullptr) {
    return std::make_unique<cudf::column>(value->view(), stream, mr);
  }
  const cudf::numeric_scalar<bool> nullValue(false, false, stream, tempMr);
  return cudf::copy_if_else(
      nullValue, value->view(), unknown->view(), stream, mr);
}

void LambdaExpression::close() {
  if (array_) {
    array_->close();
  }
  if (body_) {
    body_->close();
  }
  array_.reset();
  body_.reset();
  constantArray_.reset();
  constantArrayColumn_.reset();
}

void LambdaExpression::checkDeviceErrors(bool wait) {
  if (array_) {
    array_->checkDeviceErrors(wait);
  }
  if (body_) {
    body_->checkDeviceErrors(wait);
  }
}

bool CoalesceEmptyArrayFunction::canEvaluate(const core::TypedExprPtr& expr) {
  if (expr->inputs().size() != 2 || !expr->type()->isArray()) {
    return false;
  }
  const auto& array = expr->inputs()[0];
  const auto& fallback = expr->inputs()[1];
  if (array->isConstantKind() || !array->type()->equivalent(*expr->type()) ||
      !tryVeloxToCudfDataType(expr->type()).has_value()) {
    return false;
  }
  const auto* constant = constantArray(fallback);
  return constant != nullptr && constantArraySize(*constant) == 0;
}

CoalesceEmptyArrayFunction::CoalesceEmptyArrayFunction(
    const core::TypedExprPtr& expr) {
  VELOX_CHECK(
      canEvaluate(expr),
      "coalesce cannot be evaluated by CoalesceEmptyArrayFunction: {}",
      expr->toString());
}

ColumnOrView CoalesceEmptyArrayFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK_EQ(
      inputColumns.size(), 1, "coalesce(array, ARRAY[]) takes one column");
  const auto view = asView(inputColumns[0]);
  if (!view.has_nulls()) {
    // Nothing to replace. An owned argument moves out, as CoalesceFunction
    // does, so that no view outlives it.
    if (std::holds_alternative<std::unique_ptr<cudf::column>>(
            inputColumns[0])) {
      return std::move(
          std::get<std::unique_ptr<cudf::column>>(inputColumns[0]));
    }
    return ColumnOrView(view);
  }
  // A NULL array may still span elements; emptied, its row reads as the empty
  // array once the null mask is gone.
  auto purged = cudf::purge_nonempty_nulls(view, stream, mr);
  purged->set_null_mask(
      cudf::create_null_mask(
          0,
          cudf::mask_state::UNALLOCATED,
          stream,
          cudf::memory_resources{mr, get_temp_mr()}),
      0);
  return purged;
}

void registerLambdaEvaluator() {
  // Above the function evaluator's priority; no other evaluator claims a
  // lambda call.
  constexpr int kLambdaPriority = 60;
  registerCudfExpressionEvaluator(
      "lambda",
      kLambdaPriority,
      [](const core::TypedExprPtr& expr) {
        return LambdaExpression::canEvaluate(expr);
      },
      [](const core::TypedExprPtr& expr,
         const RowTypePtr& row,
         memory::MemoryPool* pool,
         const core::QueryConfig& config) {
        return LambdaExpression::create(expr, row, pool, config);
      },
      /*overwrite=*/false);
}

} // namespace facebook::velox::cudf_velox
