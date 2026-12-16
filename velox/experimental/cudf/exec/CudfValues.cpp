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
#include "velox/experimental/cudf/exec/CudfConversion.h"
#include "velox/experimental/cudf/exec/CudfValues.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/vector/CudfVector.h"

#include "velox/core/QueryConfig.h"

#include <cudf/table/table.hpp>

namespace facebook::velox::cudf_velox {

CudfValues::CudfValues(
    int32_t operatorId,
    exec::DriverCtx* driverCtx,
    const std::shared_ptr<const core::ValuesNode>& valuesNode)
    : CudfOperatorBase(
          operatorId,
          driverCtx,
          valuesNode->outputType(),
          valuesNode->id(),
          "CudfValues",
          nvtx3::rgb{255, 140, 0}, // Orange, like CudfFromVelox
          NvtxMethodFlag::kAll,
          std::nullopt,
          valuesNode),
      values_(valuesNode->values()),
      timestampTimeZone_(driverCtx->queryConfig().get<std::string>(
          core::QueryConfig::kSessionTimezone)),
      roundsLeft_(valuesNode->repeatTimes()) {}

void CudfValues::doAddInput(RowVectorPtr /*input*/) {
  VELOX_FAIL("CudfValues takes no input");
}

RowVectorPtr CudfValues::doGetOutput() {
  // The same walk as exec::Values::getOutput() (every vector once per round),
  // but the vectors are merged into device batches of the size the query asks
  // for, as CudfFromVelox merged the CPU operator's vectors: the GPU operators
  // downstream see the batches they saw before, and a partial aggregation or
  // a streaming operator keeps its batch boundaries. Empty vectors are
  // skipped (an operator may not return an empty vector).
  const auto target =
      preferredGpuBatchSizeRows(operatorCtx_->driverCtx()->queryConfig());
  std::vector<RowVectorPtr> batch;
  vector_size_t rows = 0;
  while (true) {
    if (current_ >= values_.size()) {
      if (!batch.empty()) {
        break;
      }
      if (roundsLeft_ > 0) {
        --roundsLeft_;
      }
      current_ = 0;
      if (isFinished()) {
        return nullptr;
      }
      continue;
    }
    const auto& vector = values_[current_++];
    // A CudfVector is a RowVector without children: taken for a host vector
    // it would leave as a table of no columns under a row type that has
    // them, which a consumer indexes out of range.
    VELOX_CHECK_NULL(
        dynamic_cast<const CudfVector*>(vector.get()),
        "CudfValues received a device-resident CudfVector. The vectors of a "
        "Values node must be host vectors, which CudfValues converts to "
        "device tables.");
    if (vector->size() == 0) {
      continue;
    }
    batch.push_back(vector);
    rows += vector->size();
    if (rows >= target) {
      break;
    }
  }
  auto input = mergeRowVectors(batch, pool());
  auto stream = cudfGlobalStreamPool().get_stream();
  // A cuDF table of no columns carries no row count: the vector keeps it (as
  // CudfFromVelox does).
  if (input->childrenSize() == 0) {
    return std::make_shared<CudfVector>(
        pool(),
        outputType_,
        input->size(),
        std::make_unique<cudf::table>(),
        stream);
  }
  // Converted on every round: the consumer may take the table over.
  auto table = with_arrow::toCudfTable(
      input, pool(), stream, get_output_mr(), timestampTimeZone_);
  VELOX_CHECK_NOT_NULL(table);
  const auto size = table->num_rows();
  return std::make_shared<CudfVector>(
      pool(), outputType_, size, std::move(table), stream);
}

void CudfValues::doClose() {
  current_ = values_.size();
  roundsLeft_ = 0;
}

} // namespace facebook::velox::cudf_velox
