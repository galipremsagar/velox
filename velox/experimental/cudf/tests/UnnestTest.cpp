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

// Patch 118: UNNEST on the GPU (CudfUnnest). The expected results come from
// the CPU Unnest operator run on the same plan with cuDF unregistered.

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/exec/CudfConversion.h"
#include "velox/experimental/cudf/exec/CudfUnnest.h"
#include "velox/experimental/cudf/exec/ToCudf.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"

using namespace facebook::velox;
using namespace facebook::velox::test;
using namespace facebook::velox::exec;
using namespace facebook::velox::exec::test;

class CudfUnnestTest : public HiveConnectorTestBase {
 protected:
  void SetUp() override {
    HiveConnectorTestBase::SetUp();
    savedCpuFallback_ = cudf_velox::CudfConfig::getInstance().allowCpuFallback;
    cudf_velox::CudfConfig::getInstance().allowCpuFallback = false;
    cudf_velox::registerCudf();
  }

  void TearDown() override {
    cudf_velox::unregisterCudf();
    cudf_velox::CudfConfig::getInstance().allowCpuFallback = savedCpuFallback_;
    HiveConnectorTestBase::TearDown();
  }

  // Runs 'plan' on the GPU (cuDF registered) and on the CPU (unregistered)
  // with the query 'configs' and expects the same rows, in any order;
  // returns the GPU task.
  std::shared_ptr<Task> assertSameAsCpu(
      const core::PlanNodePtr& plan,
      const std::unordered_map<std::string, std::string>& configs = {}) {
    std::shared_ptr<Task> gpuTask;
    auto gpuResult =
        AssertQueryBuilder(plan).configs(configs).copyResults(pool(), gpuTask);
    auto planStats = toPlanStats(gpuTask->taskStats());
    bool sawGpuUnnest = false;
    for (const auto& [id, stats] : planStats) {
      if (stats.operatorStats.count("CudfUnnest") > 0) {
        sawGpuUnnest = true;
      }
    }
    EXPECT_TRUE(sawGpuUnnest) << "the plan ran no CudfUnnest";

    cudf_velox::unregisterCudf();
    auto cpuResult =
        AssertQueryBuilder(plan).configs(configs).copyResults(pool());
    cudf_velox::registerCudf();
    assertEqualResults({cpuResult}, {gpuResult});
    return gpuTask;
  }

  // Runs 'plan' with cuDF registered and expects the Unnest to have stayed on
  // the CPU (no CudfUnnest operator ran) with the CPU result.
  void assertRunsOnCpu(const core::PlanNodePtr& plan) {
    std::shared_ptr<Task> task;
    auto result = AssertQueryBuilder(plan).copyResults(pool(), task);
    for (const auto& [id, stats] : toPlanStats(task->taskStats())) {
      EXPECT_EQ(stats.operatorStats.count("CudfUnnest"), 0)
          << "node " << id << " ran a CudfUnnest";
    }
    cudf_velox::unregisterCudf();
    auto cpuResult = AssertQueryBuilder(plan).copyResults(pool());
    cudf_velox::registerCudf();
    assertEqualResults({cpuResult}, {result});
  }

  // The rows the CudfUnnest of plan node 'nodeId' produced. The plan node's
  // own total also counts the CudfToVelox that follows the operator (its
  // stats are attributed to the node it converts for), so it is twice this.
  static int64_t gpuUnnestOutputRows(
      const std::shared_ptr<Task>& task,
      const core::PlanNodeId& nodeId = "1") {
    return toPlanStats(task->taskStats())
        .at(nodeId)
        .operatorStats.at("CudfUnnest")
        ->outputRows;
  }

  bool savedCpuFallback_{true};
};

TEST_F(CudfUnnestTest, arrayWithNullsAndEmptyLists) {
  auto input = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({1, 2, 3, 4, 5}),
       // An empty array (row 2) and a NULL array (row 3) give no row.
       makeArrayVectorFromJson<int32_t>(
           {"[10, null, 30]", "[]", "null", "[40]", "[50, 60]"})});
  auto plan = PlanBuilder().values({input}).unnest({"c0"}, {"c1"}).planNode();
  auto task = assertSameAsCpu(plan);
  // 3 + 0 + 0 + 1 + 2 rows.
  EXPECT_EQ(gpuUnnestOutputRows(task), 6);
}

TEST_F(CudfUnnestTest, twoArraysArePaddedToTheLongest) {
  auto input = makeRowVector(
      {"c0", "c1", "c2"},
      {makeFlatVector<int64_t>({1, 2, 3}),
       makeArrayVector<int32_t>({{1, 2, 3}, {}, {7}}),
       makeNullableArrayVector<std::string>({
           {{"a"}},
           {{"b", "c"}},
           std::nullopt,
       })});
  auto plan =
      PlanBuilder().values({input}).unnest({"c0"}, {"c1", "c2"}).planNode();
  auto task = assertSameAsCpu(plan);
  // max(3, 1) + max(0, 2) + max(1, 0) rows.
  EXPECT_EQ(gpuUnnestOutputRows(task), 6);
}

TEST_F(CudfUnnestTest, withOrdinality) {
  auto input = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({1, 2, 3}),
       makeNullableArrayVector<int64_t>({
           {{100, 200, 300}},
           std::nullopt,
           {{400}},
       })});
  auto plan = PlanBuilder()
                  .values({input})
                  .unnest({"c0"}, {"c1"}, "ordinality")
                  .planNode();
  assertSameAsCpu(plan);

  // Two arrays with ordinality: the position counts to the longest.
  auto input2 = makeRowVector(
      {"c0", "c1", "c2"},
      {makeFlatVector<int64_t>({1, 2}),
       makeArrayVector<int64_t>({{1, 2}, {3}}),
       makeArrayVector<int64_t>({{4}, {5, 6, 7}})});
  auto plan2 = PlanBuilder()
                   .values({input2})
                   .unnest({"c0"}, {"c1", "c2"}, "ordinality")
                   .planNode();
  assertSameAsCpu(plan2);
}

TEST_F(CudfUnnestTest, prunedOutputColumns) {
  auto input = makeRowVector(
      {"c0", "c1", "c2"},
      {makeFlatVector<int64_t>({1, 2}),
       makeArrayVector<int64_t>({{1, 2}, {3}}),
       makeArrayVector<int32_t>({{10}, {20, 30}})});
  // The second array's element is pruned: its length still pads the rows.
  auto plan = PlanBuilder()
                  .values({input})
                  .unnest(
                      {"c0"},
                      {"c1", "c2"},
                      {std::optional<std::string>("e1"), std::nullopt},
                      "ordinality")
                  .planNode();
  assertSameAsCpu(plan);
}

TEST_F(CudfUnnestTest, severalBatches) {
  std::vector<RowVectorPtr> inputs;
  for (int batch = 0; batch < 3; ++batch) {
    inputs.push_back(makeRowVector(
        {"c0", "c1"},
        {makeFlatVector<int64_t>(
             1'000, [batch](auto row) { return batch * 1'000 + row; }),
         makeArrayVector<int64_t>(
             1'000,
             [](auto row) { return row % 4; },
             [](auto row, auto index) { return row * 10 + index; })}));
  }
  auto plan = PlanBuilder().values(inputs).unnest({"c0"}, {"c1"}).planNode();
  auto task = assertSameAsCpu(plan);
  // Rows with 0, 1, 2 and 3 elements in turn: 1,500 per batch.
  EXPECT_EQ(gpuUnnestOutputRows(task), 4'500);
}

// A batch whose arrays are all empty or NULL produces no row (and no
// zero-row output); the batches around it are unaffected.
TEST_F(CudfUnnestTest, batchWithoutElements) {
  // One device batch per vector: CudfValues otherwise merges the vectors
  // into one batch.
  const std::unordered_map<std::string, std::string> oneVectorPerBatch{
      {cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "1"}};
  auto empty = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({1, 2}),
       makeArrayVectorFromJson<int32_t>({"[]", "null"})});
  auto full = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({3, 4}),
       makeArrayVector<int32_t>({{1, 2}, {3}})});
  auto plan = PlanBuilder()
                  .values({empty, full, empty})
                  .unnest({"c0"}, {"c1"})
                  .planNode();
  auto task = assertSameAsCpu(plan, oneVectorPerBatch);
  EXPECT_EQ(gpuUnnestOutputRows(task), 3);

  // The same with two arrays (the positions path).
  auto empty2 = makeRowVector(
      {"c0", "c1", "c2"},
      {makeFlatVector<int64_t>({1}),
       makeArrayVectorFromJson<int32_t>({"null"}),
       makeArrayVectorFromJson<int64_t>({"[]"})});
  auto full2 = makeRowVector(
      {"c0", "c1", "c2"},
      {makeFlatVector<int64_t>({2}),
       makeArrayVector<int32_t>({{1, 2}}),
       makeArrayVector<int64_t>({{3}})});
  auto plan2 = PlanBuilder()
                   .values({empty2, full2})
                   .unnest({"c0"}, {"c1", "c2"}, "ordinality")
                   .planNode();
  auto task2 = assertSameAsCpu(plan2, oneVectorPerBatch);
  EXPECT_EQ(gpuUnnestOutputRows(task2), 2);
}

// A MAP is not a type cuDF holds in this build: the node stays on the CPU
// (the adapter declines it and keeps the CPU Unnest), with the CPU result.
TEST_F(CudfUnnestTest, mapStaysOnTheCpuUntilMapIsHeld) {
  auto input = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({1, 2, 3}),
       makeMapVector<std::string, int64_t>({
           {{"a", 1}, {"b", 2}},
           {},
           {{"c", 3}},
       })});
  auto plan = PlanBuilder().values({input}).unnest({"c0"}, {"c1"}).planNode();
  const auto unnestNode =
      std::dynamic_pointer_cast<const core::UnnestNode>(plan);
  ASSERT_TRUE(unnestNode != nullptr);
  std::string reason;
  EXPECT_FALSE(cudf_velox::CudfUnnest::canRunOnGpu(*unnestNode, reason));
  EXPECT_NE(reason.find("not held"), std::string::npos) << reason;
  // The Values node declines the MAP as well, and Values has no CPU
  // allowance, so the plan needs the CPU fallback (on outside the tests).
  cudf_velox::CudfConfig::getInstance().allowCpuFallback = true;
  assertRunsOnCpu(plan);
}

// The marker column (an output row for an input row without elements) is not
// evaluated on the GPU: the node keeps the CPU Unnest.
TEST_F(CudfUnnestTest, markerColumnStaysOnTheCpu) {
  auto input = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({1, 2}),
       makeArrayVectorFromJson<int32_t>({"[1]", "[]"})});
  auto plan = PlanBuilder()
                  .values({input})
                  .unnest({"c0"}, {"c1"}, "ordinality", "marker")
                  .planNode();
  const auto unnestNode =
      std::dynamic_pointer_cast<const core::UnnestNode>(plan);
  ASSERT_TRUE(unnestNode != nullptr);
  std::string reason;
  EXPECT_FALSE(cudf_velox::CudfUnnest::canRunOnGpu(*unnestNode, reason));
  EXPECT_NE(reason.find("marker"), std::string::npos) << reason;
  assertRunsOnCpu(plan);
}
