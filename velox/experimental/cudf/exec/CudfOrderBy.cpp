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
#include "velox/experimental/cudf/exec/CudfOrderBy.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/NvtxHelper.h"
#include "velox/experimental/cudf/exec/Utilities.h"

#include "velox/core/PlanNode.h"

#include <cudf/detail/utilities/stream_pool.hpp>
#include <cudf/merge.hpp>
#include <cudf/sorting.hpp>

#include <folly/ScopeGuard.h>

namespace facebook::velox::cudf_velox {

CudfOrderBy::CudfOrderBy(
    int32_t operatorId,
    exec::DriverCtx* driverCtx,
    const std::shared_ptr<const core::OrderByNode>& orderByNode)
    : CudfOperatorBase(
          operatorId,
          driverCtx,
          orderByNode->outputType(),
          orderByNode->id(),
          "CudfOrderBy",
          nvtx3::rgb{64, 224, 208}, // Turquoise
          NvtxMethodFlag::kAll,
          std::nullopt,
          orderByNode),
      planNodeBoundary_{core::PlanNode::Boundary::kBoth} {
  initializeSortKeys(orderByNode->sortingKeys(), orderByNode->sortingOrders());
}

CudfOrderBy::CudfOrderBy(
    int32_t operatorId,
    exec::DriverCtx* driverCtx,
    const std::shared_ptr<const core::MergeExchangeNode>& mergeExchangeNode)
    : CudfOperatorBase(
          operatorId,
          driverCtx,
          mergeExchangeNode->outputType(),
          mergeExchangeNode->id(),
          "CudfOrderBy",
          nvtx3::rgb{64, 224, 208}, // Turquoise
          NvtxMethodFlag::kAll,
          std::nullopt,
          mergeExchangeNode),
      planNodeBoundary_{core::PlanNode::Boundary::kOutput} {
  initializeSortKeys(
      mergeExchangeNode->sortingKeys(), mergeExchangeNode->sortingOrders());
  mergeInputs_ = true;
}

void CudfOrderBy::initializeSortKeys(
    const std::vector<core::FieldAccessTypedExprPtr>& sortingKeys,
    const std::vector<core::SortOrder>& sortingOrders) {
  sortKeys_.reserve(sortingKeys.size());
  columnOrder_.reserve(sortingKeys.size());
  nullOrder_.reserve(sortingKeys.size());
  for (size_t i = 0; i < sortingKeys.size(); ++i) {
    const auto channel = exec::exprToChannel(sortingKeys[i].get(), outputType_);
    VELOX_CHECK(
        channel != kConstantChannel,
        "OrderBy doesn't allow constant sorting keys");
    sortKeys_.push_back(channel);
    const auto& sortingOrder = sortingOrders[i];
    columnOrder_.push_back(
        sortingOrder.isAscending() ? cudf::order::ASCENDING
                                   : cudf::order::DESCENDING);
    nullOrder_.push_back(
        (sortingOrder.isNullsFirst() ^ !sortingOrder.isAscending())
            ? cudf::null_order::BEFORE
            : cudf::null_order::AFTER);
  }
}

void CudfOrderBy::doAddInput(RowVectorPtr input) {
  // Accumulate inputs
  if (input->size() > 0) {
    auto cudfInput = std::dynamic_pointer_cast<CudfVector>(input);
    VELOX_CHECK_NOT_NULL(cudfInput);
    inputs_.push_back(std::move(cudfInput));
  }
}

void CudfOrderBy::doNoMoreInput() {
  Operator::noMoreInput();

  if (inputs_.empty()) {
    return;
  }

  if (mergeInputs_) {
    // Every input of a merge exchange is a contiguous slice of one upstream
    // sorted stream (UcxExchange hands each received page on as one
    // CudfVector), so a k-way merge on the sort keys replaces the
    // concatenate + full sort. A single input is already the answer and
    // passes through on its own stream.
    if (inputs_.size() == 1) {
      outputTable_ = std::move(inputs_.front());
      inputs_.clear();
      return;
    }
    auto stream = cudfGlobalStreamPool().get_stream();
    std::vector<cuda::stream_ref> inputStreams;
    std::vector<cudf::table_view> views;
    inputStreams.reserve(inputs_.size());
    views.reserve(inputs_.size());
    for (const auto& input : inputs_) {
      inputStreams.push_back(input->stream());
      views.push_back(input->getTableView());
    }
    cudf::detail::join_streams(inputStreams, stream);
    // Patch 94: rebind the inputs' deallocation to 'stream' before the merge
    // (host-only; 'stream' waits on their streams already) so that it holds
    // when the merge throws and doClose() frees them; the inputs that could
    // not be rebound are ordered by the guard's event wait, on unwind too.
    const bool allRebound =
        rebindCudfVectorDeallocationsToStream(inputs_, stream);
    std::unique_ptr<cudf::table> merged;
    {
      auto orderUnbound = folly::makeGuard([&]() noexcept {
        if (!allRebound) {
          orderStreamsAfterStreamNoThrow(inputStreams, stream);
        }
      });
      // Using the output memory resource to allow spilling to CPU memory.
      merged = cudf::merge(
          views, sortKeys_, columnOrder_, nullOrder_, stream, get_output_mr());
    }
    inputs_.clear();
    auto const numRows = merged->num_rows();
    outputTable_ = std::make_shared<CudfVector>(
        pool(), outputType_, numRows, std::move(merged), stream);
    return;
  }

  auto stream = cudfGlobalStreamPool().get_stream();
  // Using the output memory resource to allow spilling to CPU memory.
  auto tbl = getConcatenatedTable(
      std::exchange(inputs_, {}), outputType_, stream, get_output_mr());

  VELOX_CHECK_NOT_NULL(tbl);

  auto keys = tbl->view().select(sortKeys_);
  auto values = tbl->view();
  auto result = cudf::sort_by_key(
      values, keys, columnOrder_, nullOrder_, stream, get_output_mr());
  auto const size = result->num_rows();
  outputTable_ = std::make_shared<CudfVector>(
      pool(), outputType_, size, std::move(result), stream);
}

RowVectorPtr CudfOrderBy::doGetOutput() {
  if (finished_ || !noMoreInput_) {
    return nullptr;
  }
  finished_ = true;
  return outputTable_;
}

void CudfOrderBy::doClose() {
  Operator::close();
  // Release stored inputs. close() can run before noMoreInput() (task
  // cancellation), in which case inputs_ still holds CudfVectors and this
  // clear is real work. After noMoreInput(), inputs_ was std::exchange'd
  // away or cleared and this is a no-op.
  //
  // outputTable_ is allocated by sort_by_key or cudf::merge on the same
  // stream its kernels run on; rmm frees on the allocation stream, so the
  // drop is already ordered behind that work. The merge variant's
  // single-input pass-through hands on the input vector itself, whose data
  // was ready on its own stream before it arrived. No host sync.
  inputs_.clear();
  outputTable_.reset();
}
} // namespace facebook::velox::cudf_velox
