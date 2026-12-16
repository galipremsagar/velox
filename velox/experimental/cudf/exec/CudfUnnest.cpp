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
#include "velox/experimental/cudf/exec/CudfUnnest.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/lists/count_elements.hpp>
#include <cudf/lists/explode.hpp>
#include <cudf/lists/filling.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>

#include <fmt/format.h>

namespace facebook::velox::cudf_velox {

namespace {
const cudf::data_type kInt32Type{cudf::type_id::INT32};
const cudf::data_type kInt64Type{cudf::type_id::INT64};
const cudf::data_type kBoolType{cudf::type_id::BOOL8};

// The ordinality: the element's position in its row's lists, from 1, as
// BIGINT.
std::unique_ptr<cudf::column> ordinalityFromPosition(
    const cudf::column_view& position,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto position64 = cudf::cast(position, kInt64Type, stream, get_temp_mr());
  cudf::numeric_scalar<int64_t> one(1, true, stream, get_temp_mr());
  return cudf::binary_operation(
      position64->view(),
      one,
      cudf::binary_operator::ADD,
      kInt64Type,
      stream,
      mr);
}
} // namespace

CudfUnnest::CudfUnnest(
    int32_t operatorId,
    exec::DriverCtx* driverCtx,
    const std::shared_ptr<const core::UnnestNode>& unnestNode)
    : CudfOperatorBase(
          operatorId,
          driverCtx,
          unnestNode->outputType(),
          unnestNode->id(),
          "CudfUnnest",
          nvtx3::rgb{60, 179, 113}, // Medium Sea Green
          NvtxMethodFlag::kAll,
          std::nullopt,
          unnestNode),
      withOrdinality_(unnestNode->hasOrdinality()) {
  const auto& inputType = unnestNode->sources()[0]->outputType();
  for (const auto& variable : unnestNode->replicateVariables()) {
    replicateChannels_.push_back(inputType->getChildIdx(variable->name()));
  }
  const auto& names = unnestNode->unnestNames();
  size_t nameIndex = 0;
  for (const auto& variable : unnestNode->unnestVariables()) {
    UnnestColumn column;
    column.channel = inputType->getChildIdx(variable->name());
    column.isMap = variable->type()->isMap();
    const size_t outputs = column.isMap ? 2 : 1;
    for (size_t i = 0; i < outputs; ++i) {
      VELOX_CHECK_LT(nameIndex, names.size());
      column.emitted.push_back(names[nameIndex++].has_value());
    }
    unnestColumns_.push_back(std::move(column));
  }
}

// static
bool CudfUnnest::canRunOnGpu(
    const core::UnnestNode& node,
    std::string& reason) {
  if (node.markerName().has_value()) {
    reason = "the marker column (an output row for an empty unnest value)";
    return false;
  }
  if (node.unnestVariables().empty()) {
    reason = "no column to unnest";
    return false;
  }
  // The input must be convertible: ToCudf keeps the whole pipeline on the
  // CPU when an operator that takes device input follows a type cuDF cannot
  // hold, even one this Unnest drops. A declined node keeps the CPU Unnest
  // and the GPU resumes after it.
  if (!isRowTypeHeldByCudf(node.sources()[0]->outputType())) {
    reason = "the input type is not held by cuDF";
    return false;
  }
  for (const auto& variable : node.unnestVariables()) {
    const auto& type = variable->type();
    if (!type->isArray() && !type->isMap()) {
      reason = fmt::format("{} is neither ARRAY nor MAP", variable->name());
      return false;
    }
    // A MAP is not held by cuDF in this build (the map path below waits for
    // that), nor is an array of a type it does not hold.
    if (!isTypeHeldByCudf(type)) {
      reason = fmt::format(
          "the type of {} ({}) is not held by cuDF",
          variable->name(),
          type->toString());
      return false;
    }
  }
  if (!isRowTypeHeldByCudf(node.outputType())) {
    reason = "an output type is not held by cuDF";
    return false;
  }
  return true;
}

void CudfUnnest::doAddInput(RowVectorPtr input) {
  VELOX_CHECK_NULL(input_);
  input_ = std::move(input);
}

void CudfUnnest::appendUnnested(
    const UnnestColumn& unnest,
    std::unique_ptr<cudf::column> elements,
    std::vector<std::unique_ptr<cudf::column>>& outputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  if (!unnest.isMap) {
    if (unnest.emitted[0]) {
      outputColumns.push_back(std::move(elements));
    }
    return;
  }
  // A map's elements are STRUCT<key, value>: its children are the two
  // output columns (a NULL element, from a shorter list, has NULL children:
  // cudf keeps the children of a null struct null).
  cudf::structs_column_view structs(elements->view());
  for (cudf::size_type i = 0; i < 2; ++i) {
    if (!unnest.emitted[i]) {
      continue;
    }
    outputColumns.push_back(std::make_unique<cudf::column>(
        structs.get_sliced_child(i, stream), stream, mr));
  }
}

RowVectorPtr CudfUnnest::doGetOutput() {
  if (input_ == nullptr) {
    return nullptr;
  }
  auto cudfInput = std::dynamic_pointer_cast<CudfVector>(input_);
  VELOX_CHECK_NOT_NULL(cudfInput, "CudfUnnest takes device batches");
  auto input = std::move(input_);
  input_.reset();

  const auto stream = cudfInput->stream();
  const auto view = cudfInput->getTableView();
  const auto numRows = view.num_rows();
  if (numRows == 0) {
    return nullptr;
  }
  auto tempMr = get_temp_mr();
  auto outputMr = get_output_mr();

  std::vector<cudf::column_view> replicated;
  replicated.reserve(replicateChannels_.size());
  for (const auto channel : replicateChannels_) {
    replicated.push_back(view.column(channel));
  }

  std::vector<std::unique_ptr<cudf::column>> outputColumns;
  outputColumns.reserve(outputType_->size());
  cudf::size_type outRows = 0;

  if (unnestColumns_.size() == 1) {
    // One list: explode it, with the position of each element when the
    // ordinality is wanted. cudf drops NULL and empty lists, as Presto does.
    const auto& unnest = unnestColumns_[0];
    std::vector<cudf::column_view> columns = replicated;
    // A NULL list whose offsets span elements would explode them: purge
    // such lists first (cudf keeps the elements of a list set to NULL
    // after the fact).
    cudf::column_view listColumn = view.column(unnest.channel);
    std::unique_ptr<cudf::column> purged;
    // may_have_nonempty_nulls() is true for any NULL list; the exact check,
    // one reduction over the offsets, keeps the copy to the lists that span
    // elements.
    if (listColumn.null_count() > 0 &&
        cudf::has_nonempty_nulls(listColumn, stream)) {
      purged = cudf::purge_nonempty_nulls(listColumn, stream, tempMr);
      listColumn = purged->view();
    }
    columns.push_back(listColumn);
    const auto listIndex = static_cast<cudf::size_type>(columns.size() - 1);
    auto exploded = withOrdinality_
        ? cudf::explode_position(
              cudf::table_view(columns), listIndex, stream, outputMr)
        : cudf::explode(cudf::table_view(columns), listIndex, stream, outputMr);
    outRows = exploded->num_rows();
    if (outRows == 0) {
      // Every list of the batch was empty or NULL: no row (a zero-row
      // output is refused by the driver).
      return nullptr;
    }
    auto columnsOut = exploded->release();
    for (size_t i = 0; i < replicated.size(); ++i) {
      outputColumns.push_back(std::move(columnsOut[i]));
    }
    size_t next = replicated.size();
    std::unique_ptr<cudf::column> position;
    if (withOrdinality_) {
      position = std::move(columnsOut[next++]);
    }
    appendUnnested(
        unnest, std::move(columnsOut[next]), outputColumns, stream, outputMr);
    if (withOrdinality_) {
      outputColumns.push_back(
          ordinalityFromPosition(position->view(), stream, outputMr));
    }
  } else {
    // Several lists: the element count of each list per row (0 for a NULL
    // list), the largest of them, and a list of the positions 0 .. max - 1
    // per row, exploded together with the row index. A row with no element
    // in any list has an empty position list and produces no output row.
    cudf::numeric_scalar<int32_t> zero(0, true, stream, tempMr);
    std::vector<std::unique_ptr<cudf::column>> counts;
    counts.reserve(unnestColumns_.size());
    for (const auto& unnest : unnestColumns_) {
      cudf::lists_column_view lists(view.column(unnest.channel));
      auto count = cudf::lists::count_elements(lists, stream, tempMr);
      counts.push_back(cudf::replace_nulls(count->view(), zero, stream, tempMr));
    }
    auto maxCount =
        std::make_unique<cudf::column>(counts[0]->view(), stream, tempMr);
    for (size_t i = 1; i < counts.size(); ++i) {
      maxCount = cudf::binary_operation(
          maxCount->view(),
          counts[i]->view(),
          cudf::binary_operator::NULL_MAX,
          kInt32Type,
          stream,
          tempMr);
    }
    auto zeros = cudf::make_column_from_scalar(zero, numRows, stream, tempMr);
    auto positions =
        cudf::lists::sequences(zeros->view(), maxCount->view(), stream, tempMr);
    auto rowIndex = cudf::sequence(numRows, zero, stream, tempMr);

    std::vector<cudf::column_view> columns = replicated;
    columns.push_back(rowIndex->view());
    columns.push_back(positions->view());
    const auto listIndex = static_cast<cudf::size_type>(columns.size() - 1);
    auto exploded = cudf::explode_position(
        cudf::table_view(columns), listIndex, stream, outputMr);
    outRows = exploded->num_rows();
    if (outRows == 0) {
      return nullptr;
    }
    auto columnsOut = exploded->release();
    // columnsOut: the replicated columns, the row index, the position and
    // the exploded position value (the same as the position).
    for (size_t i = 0; i < replicated.size(); ++i) {
      outputColumns.push_back(std::move(columnsOut[i]));
    }
    const auto rowIndexOut = columnsOut[replicated.size()]->view();
    const auto positionOut = columnsOut[replicated.size() + 1]->view();

    for (size_t u = 0; u < unnestColumns_.size(); ++u) {
      const auto& unnest = unnestColumns_[u];
      cudf::lists_column_view lists(view.column(unnest.channel));
      // The index one past the child's end stands for "no element":
      // cudf::gather with NULLIFY nullifies it, whereas a negative index
      // would wrap around to the child's last element.
      cudf::numeric_scalar<int32_t> outOfRange(
          lists.child().size(), true, stream, tempMr);
      // The first element offset and the count of each row's list, per
      // output row; the element is at offset + position when the position
      // is within the list, NULL otherwise.
      const auto starts = cudf::slice(
          lists.offsets(),
          {lists.offset(), lists.offset() + numRows},
          stream)[0];
      auto perRow = cudf::gather(
          cudf::table_view({starts, counts[u]->view()}),
          rowIndexOut,
          cudf::out_of_bounds_policy::DONT_CHECK,
          stream,
          cudf::memory_resources{tempMr, tempMr});
      auto flat = cudf::binary_operation(
          perRow->get_column(0).view(),
          positionOut,
          cudf::binary_operator::ADD,
          kInt32Type,
          stream,
          tempMr);
      auto inRange = cudf::binary_operation(
          positionOut,
          perRow->get_column(1).view(),
          cudf::binary_operator::LESS,
          kBoolType,
          stream,
          tempMr);
      auto gatherMap = cudf::copy_if_else(
          flat->view(), outOfRange, inRange->view(), stream, tempMr);
      auto elements = cudf::gather(
          cudf::table_view({lists.child()}),
          gatherMap->view(),
          cudf::out_of_bounds_policy::NULLIFY,
          stream,
          cudf::memory_resources{outputMr, tempMr});
      appendUnnested(
          unnest,
          std::move(elements->release()[0]),
          outputColumns,
          stream,
          outputMr);
    }
    if (withOrdinality_) {
      outputColumns.push_back(
          ordinalityFromPosition(positionOut, stream, outputMr));
    }
  }

  VELOX_CHECK_EQ(
      outputColumns.size(),
      outputType_->size(),
      "CudfUnnest produced an unexpected number of columns");
  return std::make_shared<CudfVector>(
      pool(),
      outputType_,
      outRows,
      std::make_unique<cudf::table>(std::move(outputColumns)),
      stream);
}

} // namespace facebook::velox::cudf_velox
