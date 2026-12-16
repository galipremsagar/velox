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

#include "velox/experimental/cudf/exec/CudfOperator.h"

#include "velox/core/PlanNode.h"
#include "velox/exec/Operator.h"

#include <optional>
#include <string>
#include <vector>

namespace facebook::velox::cudf_velox {

/// Patch 80: the GPU side of exec::Values. Presto plans every constant table
/// as a Values node: the literal arrays behind the ELEMENT_AT(ARRAY[...], i)
/// idiom, VALUES anchors, constant rows. Kept on the CPU they put a conversion
/// between them and their GPU consumers (100 of 500 sampled telemetry queries,
/// 937k production runs a day). This operator hands out the node's rows as
/// device tables, one vector per getOutput() like exec::Values, repeated
/// repeatTimes() rounds. The node's vectors must be host vectors: a
/// device-resident CudfVector among them is rejected, as CudfFromVelox
/// rejects one from a CPU operator.
class CudfValues : public CudfOperatorBase {
 public:
  CudfValues(
      int32_t operatorId,
      exec::DriverCtx* driverCtx,
      const std::shared_ptr<const core::ValuesNode>& valuesNode);

  bool needsInput() const override {
    return false;
  }

  exec::BlockingReason isBlocked(ContinueFuture* /*future*/) override {
    return exec::BlockingReason::kNotBlocked;
  }

  bool isFinished() override {
    return roundsLeft_ == 0;
  }

 protected:
  void doAddInput(RowVectorPtr input) override;
  RowVectorPtr doGetOutput() override;
  void doClose() override;

 private:
  const std::vector<RowVectorPtr> values_;
  const std::optional<std::string> timestampTimeZone_;
  size_t current_{0};
  size_t roundsLeft_;
};

} // namespace facebook::velox::cudf_velox
