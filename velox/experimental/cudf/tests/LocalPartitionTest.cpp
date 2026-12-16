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
#include "velox/experimental/cudf/exec/CudfConversion.h"
#include "velox/experimental/cudf/exec/CudfLocalPartition.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"

#include <cudf/partitioning.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <folly/ScopeGuard.h>

namespace facebook::velox::exec::test {
using namespace facebook::velox::common::testutil;
namespace {

class LocalPartitionTest : public HiveConnectorTestBase {
 protected:
  void SetUp() override {
    HiveConnectorTestBase::SetUp();
    cudf_velox::CudfConfig::getInstance().allowCpuFallback = false;
    cudf_velox::registerCudf();
  }

  void TearDown() override {
    cudf_velox::unregisterCudf();
    HiveConnectorTestBase::TearDown();
  }

  template <typename T>
  FlatVectorPtr<T> makeFlatSequence(T start, vector_size_t size) {
    return makeFlatVector<T>(size, [start](auto row) { return start + row; });
  }

  template <typename T>
  FlatVectorPtr<T> makeFlatSequence(T start, T max, vector_size_t size) {
    return makeFlatVector<T>(
        size, [start, max](auto row) { return (start + row) % max; });
  }

  std::vector<std::shared_ptr<TempFilePath>> writeToFiles(
      const std::vector<RowVectorPtr>& vectors) {
    auto filePaths = makeFilePaths(vectors.size());
    for (auto i = 0; i < vectors.size(); i++) {
      writeToFile(filePaths[i]->getPath(), vectors[i]);
    }
    return filePaths;
  }
};

TEST_F(LocalPartitionTest, gather) {
  std::vector<RowVectorPtr> vectors = {
      makeRowVector({makeFlatSequence<int32_t>(0, 100)}),
      makeRowVector({makeFlatSequence<int32_t>(53, 100)}),
      makeRowVector({makeFlatSequence<int32_t>(-71, 100)}),
  };

  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();

  auto valuesNode = [&](int index) {
    return PlanBuilder(planNodeIdGenerator).values({vectors[index]}).planNode();
  };

  auto op = PlanBuilder(planNodeIdGenerator)
                .localPartition(
                    {},
                    {
                        valuesNode(0),
                        valuesNode(1),
                        valuesNode(2),
                    })
                .singleAggregation({}, {"min(c0)", "max(c0)"})
                .planNode();

  auto task = assertQuery(op, "SELECT -71, 152");

  auto filePaths = writeToFiles(vectors);

  auto rowType = asRowType(vectors[0]->type());

  std::vector<core::PlanNodeId> scanNodeIds;

  auto tableScanNode = [&]() {
    auto node = PlanBuilder(planNodeIdGenerator).tableScan(rowType).planNode();
    scanNodeIds.push_back(node->id());
    return node;
  };

  op = PlanBuilder(planNodeIdGenerator)
           .localPartition(
               {},
               {
                   tableScanNode(),
                   tableScanNode(),
                   tableScanNode(),
               })
           .singleAggregation({}, {"min(c0)", "max(c0)"})
           .planNode();

  AssertQueryBuilder queryBuilder(op);
  for (auto i = 0; i < filePaths.size(); ++i) {
    queryBuilder.split(
        scanNodeIds[i], makeHiveConnectorSplit(filePaths[i]->getPath()));
  }

  task = queryBuilder.assertResults({Variant(-71), Variant(152)});
}

TEST_F(LocalPartitionTest, partition) {
  std::vector<RowVectorPtr> vectors = {
      makeRowVector({makeFlatSequence<int32_t>(0, 100)}),
      makeRowVector({makeFlatSequence<int32_t>(53, 100)}),
      makeRowVector({makeFlatSequence<int32_t>(-71, 100)}),
  };

  auto filePaths = writeToFiles(vectors);

  auto rowType = asRowType(vectors[0]->type());

  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();

  std::vector<core::PlanNodeId> scanNodeIds;

  auto scanAggNode = [&]() {
    auto builder = PlanBuilder(planNodeIdGenerator);
    auto scanNode = builder.tableScan(rowType).planNode();
    scanNodeIds.push_back(scanNode->id());
    return builder.partialAggregation({"c0"}, {"max(c0)"}).planNode();
  };

  auto op = PlanBuilder(planNodeIdGenerator)
                .localPartition(
                    {"c0"},
                    {
                        scanAggNode(),
                        scanAggNode(),
                        scanAggNode(),
                    })
                .finalAggregation()
                .planNode();

  createDuckDbTable(vectors);

  AssertQueryBuilder queryBuilder(op, duckDbQueryRunner_);
  queryBuilder.maxDrivers(2);
  queryBuilder.config(core::QueryConfig::kMaxLocalExchangePartitionCount, "2");

  for (auto i = 0; i < filePaths.size(); ++i) {
    queryBuilder.split(
        scanNodeIds[i], makeHiveConnectorSplit(filePaths[i]->getPath()));
  }

  auto task =
      queryBuilder.assertResults("SELECT c0, max(c0) FROM tmp GROUP BY 1");
}

TEST_F(LocalPartitionTest, joinBuildConsumer) {
  // Patch 142: a hash local partition whose rows only reach the build side
  // of a hash join (through filters and projections) hands whole batches
  // round; one that feeds the probe side or a keyed operator must partition.
  auto data = makeRowVector(
      {"k", "v"},
      {makeFlatSequence<int32_t>(0, 100), makeFlatSequence<int32_t>(7, 100)});
  auto probeData = makeRowVector(
      {"pk", "pv"},
      {makeFlatSequence<int32_t>(0, 100), makeFlatSequence<int32_t>(3, 100)});
  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();

  {
    // Directly under the build side.
    core::PlanNodeId partitionId;
    auto build = PlanBuilder(planNodeIdGenerator)
                     .localPartition(
                         {"k"},
                         {PlanBuilder(planNodeIdGenerator)
                              .values({data})
                              .planNode()})
                     .capturePlanNodeId(partitionId)
                     .planNode();
    auto plan = PlanBuilder(planNodeIdGenerator)
                    .values({probeData})
                    .hashJoin({"pk"}, {"k"}, build, "", {"pk", "v"})
                    .planNode();
    EXPECT_TRUE(cudf_velox::localPartitionFeedsJoinBuild(plan, partitionId));
    EXPECT_FALSE(cudf_velox::localPartitionFeedsJoinBuild(plan, "no-such-id"));
  }
  {
    // Under a projection and a filter of the build side.
    core::PlanNodeId partitionId;
    auto build = PlanBuilder(planNodeIdGenerator)
                     .localPartition(
                         {"k"},
                         {PlanBuilder(planNodeIdGenerator)
                              .values({data})
                              .planNode()})
                     .capturePlanNodeId(partitionId)
                     .filter("v > 10")
                     .project({"k", "v + 1 AS v"})
                     .planNode();
    auto plan = PlanBuilder(planNodeIdGenerator)
                    .values({probeData})
                    .hashJoin({"pk"}, {"k"}, build, "", {"pk", "v"})
                    .planNode();
    EXPECT_TRUE(cudf_velox::localPartitionFeedsJoinBuild(plan, partitionId));
  }
  {
    // A final aggregation between the partition and the build side needs
    // its keys together.
    core::PlanNodeId partitionId;
    auto build = PlanBuilder(planNodeIdGenerator)
                     .localPartition(
                         {"k"},
                         {PlanBuilder(planNodeIdGenerator)
                              .values({data})
                              .partialAggregation({"k"}, {"max(v) AS v"})
                              .planNode()})
                     .capturePlanNodeId(partitionId)
                     .finalAggregation()
                     .planNode();
    auto plan = PlanBuilder(planNodeIdGenerator)
                    .values({probeData})
                    .hashJoin({"pk"}, {"k"}, build, "", {"pk", "v"})
                    .planNode();
    EXPECT_FALSE(cudf_velox::localPartitionFeedsJoinBuild(plan, partitionId));
  }
  {
    // On the probe side.
    core::PlanNodeId partitionId;
    auto build =
        PlanBuilder(planNodeIdGenerator).values({data}).planNode();
    auto plan = PlanBuilder(planNodeIdGenerator)
                    .localPartition(
                        {"pk"},
                        {PlanBuilder(planNodeIdGenerator)
                             .values({probeData})
                             .planNode()})
                    .capturePlanNodeId(partitionId)
                    .hashJoin({"pk"}, {"k"}, build, "", {"pk", "v"})
                    .planNode();
    EXPECT_FALSE(cudf_velox::localPartitionFeedsJoinBuild(plan, partitionId));
  }
}

TEST_F(LocalPartitionTest, joinBuildWholeBatchesGiveTheSameJoin) {
  // Patch 142: the join result does not depend on how the build rows were
  // handed to the build drivers, NULL build keys included.
  auto build = makeRowVector(
      {"k", "v"},
      {makeFlatVector<int32_t>(
           1'000, [](auto row) { return row % 50; }, nullEvery(3)),
       makeFlatSequence<int32_t>(0, 1'000)});
  auto probe = makeRowVector(
      {"pk", "pv"},
      {makeFlatVector<int32_t>(
           2'000, [](auto row) { return row % 80; }, nullEvery(7)),
       makeFlatSequence<int32_t>(0, 2'000)});
  createDuckDbTable("b", {build});
  createDuckDbTable("p", {probe});

  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
  auto buildNode = PlanBuilder(planNodeIdGenerator)
                       .localPartition(
                           {"k"},
                           {PlanBuilder(planNodeIdGenerator)
                                .values({build, build})
                                .planNode()})
                       .planNode();
  auto plan = PlanBuilder(planNodeIdGenerator)
                  .values({probe})
                  .hashJoin({"pk"}, {"k"}, buildNode, "", {"pk", "pv", "v"})
                  .planNode();
  AssertQueryBuilder(plan, duckDbQueryRunner_)
      .maxDrivers(4)
      .assertResults(
          "SELECT pk, pv, v FROM p JOIN (SELECT * FROM b UNION ALL "
          "SELECT * FROM b) b2 ON pk = k");
}

TEST_F(LocalPartitionTest, hashAfterRemoteHashUsesAllLocalDrivers) {
  // Model remote cuDF partitioning before the local exchange. Repeated keys
  // also verify that local routing preserves grouping correctness.
  constexpr vector_size_t kRows = 16384;
  auto input = makeRowVector({makeFlatSequence<int64_t>(0, kRows / 2, kRows)});
  auto stream = cudf_velox::cudfGlobalStreamPool().get_stream();
  auto table = cudf_velox::with_arrow::toCudfTable(
      input, pool(), stream, cudf::get_current_device_resource_ref());
  for (const auto& [remoteCount, localCount] :
       {std::pair{4, 2}, std::pair{8, 2}, std::pair{4, 4}}) {
    auto [partitioned, offsets] = cudf::hash_partition(
        table->view(),
        {0},
        remoteCount,
        cudf::hash_id::HASH_MURMUR3,
        cudf::DEFAULT_HASH_SEED,
        stream,
        cudf::get_current_device_resource_ref());
    std::vector<int64_t> keys(kRows);
    ASSERT_EQ(
        cudaMemcpyAsync(
            keys.data(),
            partitioned->view().column(0).data<int64_t>(),
            keys.size() * sizeof(int64_t),
            cudaMemcpyDeviceToHost,
            stream.get()),
        cudaSuccess);
    stream.sync();
    for (int remote = 0; remote < remoteCount; ++remote) {
      SCOPED_TRACE(
          fmt::format(
              "remoteCount={}, localCount={}, remote={}",
              remoteCount,
              localCount,
              remote));
      std::vector<int64_t> partitionKeys(
          keys.begin() + offsets[remote], keys.begin() + offsets[remote + 1]);
      ASSERT_GT(partitionKeys.size(), 256);
      auto partitionInput =
          makeRowVector({makeFlatVector<int64_t>(partitionKeys)});
      createDuckDbTable({partitionInput});
      core::PlanNodeId localId;
      core::PlanNodeId aggId;
      auto plan = PlanBuilder()
                      .values({partitionInput})
                      .localPartition({"c0"})
                      .capturePlanNodeId(localId)
                      .singleAggregation({"c0"}, {"count(1)"})
                      .capturePlanNodeId(aggId)
                      .planNode();
      auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                      .maxDrivers(localCount)
                      .config(
                          core::QueryConfig::kMaxLocalExchangePartitionCount,
                          std::to_string(localCount))
                      .config(
                          cudf_velox::CudfFromVelox::kGpuBatchSizeRows,
                          std::to_string(kRows))
                      .assertResults("SELECT c0, count(1) FROM tmp GROUP BY 1");

      bool sawLocalPartition = false;
      bool sawAggregation = false;
      for (const auto& pipeline : task->taskStats().pipelineStats) {
        for (const auto& op : pipeline.operatorStats) {
          if (op.planNodeId == localId &&
              op.operatorType == "CudfLocalPartition") {
            sawLocalPartition = true;
            EXPECT_EQ(op.numDrivers, 1);
            EXPECT_EQ(op.inputVectors, 1);
            EXPECT_EQ(op.inputPositions, partitionKeys.size());
          }
          if (op.planNodeId == aggId &&
              op.operatorType == "CudfGroupbySINGLE") {
            sawAggregation = true;
            EXPECT_EQ(op.numDrivers, localCount);
            EXPECT_EQ(op.inputPositions, partitionKeys.size());
            // One producer batch produces at most one batch per local queue.
            // Thus all drivers must be fed to observe localCount input batches.
            EXPECT_EQ(op.inputVectors, localCount);
          }
        }
      }
      EXPECT_TRUE(sawLocalPartition);
      EXPECT_TRUE(sawAggregation);
    }
  }
}

// The hive partition function spec is not one that
// CudfLocalPartition::shouldReplace accepts, so the LocalPartition stays on
// CPU and enqueues host RowVectors. The consuming LocalExchange must report
// host output so that CudfFromVelox is inserted ahead of the GPU TopN.
// Otherwise CudfTopN::doAddInput receives a host RowVector and fails the
// CudfVector cast with INVALID_STATE. This is the mixed GPU/CPU pipeline
// failure seen with Spark/Gluten on TPC-H q18 and q22.
TEST_F(LocalPartitionTest, unsupportedPartitionSpecIntoTopN) {
  cudf_velox::unregisterCudf();
  cudf_velox::CudfConfig::getInstance().allowCpuFallback = true;
  cudf_velox::registerCudf();
  SCOPE_EXIT {
    cudf_velox::unregisterCudf();
    cudf_velox::CudfConfig::getInstance().allowCpuFallback = false;
    cudf_velox::registerCudf();
  };

  std::vector<RowVectorPtr> vectors = {
      makeRowVector({makeFlatSequence<int32_t>(0, 100)}),
      makeRowVector({makeFlatSequence<int32_t>(53, 100)}),
      makeRowVector({makeFlatSequence<int32_t>(-71, 100)}),
  };

  createDuckDbTable(vectors);

  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();

  auto op = PlanBuilder(planNodeIdGenerator)
                .values(vectors)
                .localPartition(4, {0}, {})
                .topN({"c0 DESC NULLS LAST"}, 10, false)
                .planNode();

  AssertQueryBuilder queryBuilder(op, duckDbQueryRunner_);
  queryBuilder.maxDrivers(2);
  queryBuilder.assertResults("SELECT c0 FROM tmp ORDER BY c0 DESC LIMIT 10");
}

// Patch 98-operators: the same rule for a local exchange as for a join
// (pipelineBeforeStaysOnCpu()): a MAP, which cuDF cannot hold, projected for
// an UNNEST in the producer pipeline no longer keeps the LocalPartition on
// the CPU (G01290: 21 local exchanges of the telemetry set). The Unnest takes
// host batches, the GPU resumes after it, and the LocalExchange reports
// device output for the aggregation that follows.
TEST_F(LocalPartitionTest, unnestedUnsupportedTypeBeforeLocalPartition) {
  auto data = makeRowVector(
      {"k", "m"},
      {makeFlatVector<int64_t>({1, 2, 1}),
       makeMapVector<int64_t, int64_t>(
           {{{10, 100}, {11, 110}}, {{20, 200}}, {{12, 120}}})});
  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
  core::PlanNodeId localId;
  core::PlanNodeId aggId;
  auto plan = PlanBuilder(planNodeIdGenerator)
                  .localPartition(
                      {"k"},
                      {PlanBuilder(planNodeIdGenerator)
                           .values({data})
                           .unnest({"k"}, {"m"})
                           .project({"k", "m_v"})
                           .planNode()})
                  .capturePlanNodeId(localId)
                  .singleAggregation({"k"}, {"sum(m_v)", "count(1)"})
                  .capturePlanNodeId(aggId)
                  .planNode();

  auto expected = makeRowVector(
      {"k", "a0", "a1"},
      {makeFlatVector<int64_t>({1, 2}),
       makeFlatVector<int64_t>({330, 200}),
       makeFlatVector<int64_t>({3, 1})});
  auto task = AssertQueryBuilder(plan)
                  .config(cudf_velox::CudfConfig::kCudfAllowCpuFallback, true)
                  .maxDrivers(2)
                  .assertResults(expected);

  bool sawCudfLocalPartition = false;
  bool sawCudfAggregation = false;
  for (const auto& pipeline : task->taskStats().pipelineStats) {
    for (const auto& op : pipeline.operatorStats) {
      if (op.planNodeId == localId) {
        EXPECT_NE(op.operatorType, "LocalPartition") << op.operatorType;
        sawCudfLocalPartition |= op.operatorType == "CudfLocalPartition";
      }
      if (op.planNodeId == aggId) {
        sawCudfAggregation |= op.operatorType == "CudfGroupbySINGLE";
      }
    }
  }
  EXPECT_TRUE(sawCudfLocalPartition);
  EXPECT_TRUE(sawCudfAggregation);
}

// Patch 98-operators: the same with the MAP projected one operator before the
// Unnest (a FilterProject that keeps it, as the telemetry plans do: G01290);
// see HashJoinTest.unnestedUnsupportedTypeTwoOperatorsBeforeHashJoinBuild.
TEST_F(
    LocalPartitionTest,
    unnestedUnsupportedTypeTwoOperatorsBeforeLocalPartition) {
  auto data = makeRowVector(
      {"k", "m"},
      {makeFlatVector<int64_t>({1, 2, 1}),
       makeMapVector<int64_t, int64_t>(
           {{{10, 100}, {11, 110}}, {{20, 200}}, {{12, 120}}})});
  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
  core::PlanNodeId localId;
  core::PlanNodeId aggId;
  auto plan = PlanBuilder(planNodeIdGenerator)
                  .localPartition(
                      {"k"},
                      {PlanBuilder(planNodeIdGenerator)
                           .values({data})
                           .project({"k", "m", "k + 1 AS next_k"})
                           .unnest({"k"}, {"m"})
                           .project({"k", "m_v"})
                           .planNode()})
                  .capturePlanNodeId(localId)
                  .singleAggregation({"k"}, {"sum(m_v)", "count(1)"})
                  .capturePlanNodeId(aggId)
                  .planNode();

  auto expected = makeRowVector(
      {"k", "a0", "a1"},
      {makeFlatVector<int64_t>({1, 2}),
       makeFlatVector<int64_t>({330, 200}),
       makeFlatVector<int64_t>({3, 1})});
  auto task = AssertQueryBuilder(plan)
                  .config(cudf_velox::CudfConfig::kCudfAllowCpuFallback, true)
                  .maxDrivers(2)
                  .assertResults(expected);

  bool sawCudfLocalPartition = false;
  bool sawCudfAggregation = false;
  for (const auto& pipeline : task->taskStats().pipelineStats) {
    for (const auto& op : pipeline.operatorStats) {
      if (op.planNodeId == localId) {
        EXPECT_NE(op.operatorType, "LocalPartition") << op.operatorType;
        sawCudfLocalPartition |= op.operatorType == "CudfLocalPartition";
      }
      if (op.planNodeId == aggId) {
        sawCudfAggregation |= op.operatorType == "CudfGroupbySINGLE";
      }
    }
  }
  EXPECT_TRUE(sawCudfLocalPartition);
  EXPECT_TRUE(sawCudfAggregation);
}

TEST_F(LocalPartitionTest, unionAllLocalExchange) {
  auto data1 = makeRowVector({"d0"}, {makeFlatVector<StringView>({"x"})});
  auto data2 = makeRowVector({"e0"}, {makeFlatVector<StringView>({"y"})});
  for (bool serialExecutionMode : {false, true}) {
    SCOPED_TRACE(fmt::format("serialExecutionMode {}", serialExecutionMode));
    auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
    AssertQueryBuilder queryBuilder(duckDbQueryRunner_);
    // applyTestParameters(queryBuilder);
    queryBuilder.serialExecution(serialExecutionMode)
        .plan(PlanBuilder(planNodeIdGenerator)
                  .localPartitionRoundRobin(
                      {PlanBuilder(planNodeIdGenerator)
                           .values({data1})
                           .project({"d0 as c0"})
                           .planNode(),
                       PlanBuilder(planNodeIdGenerator)
                           .values({data2})
                           .project({"e0 as c0"})
                           .planNode()})
                  .project({"length(c0)"})
                  .planNode())
        .assertResults(
            "SELECT length(c0) FROM ("
            "   SELECT * FROM (VALUES ('x')) as t1(c0) UNION ALL "
            "   SELECT * FROM (VALUES ('y')) as t2(c0)"
            ")");
  }
}

TEST_F(LocalPartitionTest, roundRobinMultipleBatches) {
  // Test round robin with multiple input batches to verify counter continuity
  std::vector<RowVectorPtr> vectors = {
      makeRowVector({makeFlatSequence<int32_t>(0, 5)}), // Batch 1: 5 rows
      makeRowVector({makeFlatSequence<int32_t>(5, 5)}), // Batch 2: 5 rows
      makeRowVector({makeFlatSequence<int32_t>(10, 5)}), // Batch 3: 5 rows
  };

  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();

  auto op =
      PlanBuilder(planNodeIdGenerator)
          .localPartitionRoundRobin(
              {PlanBuilder(planNodeIdGenerator).values(vectors).planNode()})
          .singleAggregation({}, {"count(1)", "min(c0)", "max(c0)"})
          .planNode();

  // Total 15 rows, 3 partitions: each gets 5 rows
  auto task = assertQuery(op, "SELECT 15, 0, 14");

  auto stats = task->taskStats();
  ASSERT_EQ(stats.numTotalDrivers, 2);
}

TEST_F(LocalPartitionTest, roundRobinEmptyInput) {
  // Test with empty input
  std::vector<RowVectorPtr> vectors = {
      makeRowVector({makeFlatVector<int32_t>({})}), // Empty vector
  };

  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();

  auto op =
      PlanBuilder(planNodeIdGenerator)
          .localPartitionRoundRobin(
              {PlanBuilder(planNodeIdGenerator).values(vectors).planNode()})
          .singleAggregation({}, {"count(1)"})
          .planNode();

  // Should handle empty input gracefully
  auto task = assertQuery(op, "SELECT 0");

  auto stats = task->taskStats();
  ASSERT_EQ(stats.numTotalDrivers, 2);
}

TEST_F(LocalPartitionTest, roundRobinMultipleSources) {
  // Test round robin with multiple input sources
  std::vector<RowVectorPtr> vectors1 = {
      makeRowVector({makeFlatSequence<int32_t>(0, 5)}),
  };

  std::vector<RowVectorPtr> vectors2 = {
      makeRowVector({makeFlatSequence<int32_t>(5, 5)}),
  };

  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();

  auto op =
      PlanBuilder(planNodeIdGenerator)
          .localPartitionRoundRobin({
              PlanBuilder(planNodeIdGenerator).values(vectors1).planNode(),
              PlanBuilder(planNodeIdGenerator).values(vectors2).planNode(),
          })
          .singleAggregation({}, {"count(1)", "min(c0)", "max(c0)"})
          .planNode();

  // Total 10 rows from 2 sources, 3 partitions
  auto task = assertQuery(op, "SELECT 10, 0, 9");

  auto stats = task->taskStats();
  ASSERT_EQ(stats.numTotalDrivers, 3);
}

TEST_F(LocalPartitionTest, roundRobinWithAggregation) {
  // Test round robin followed by aggregation
  std::vector<RowVectorPtr> vectors = {
      makeRowVector({
          makeFlatSequence<int32_t>(0, 20), // 20 rows
          makeFlatSequence<int32_t>(0, 4, 20), // Values 0,1,2,3 repeating
      }),
  };

  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();

  auto op =
      PlanBuilder(planNodeIdGenerator)
          .localPartitionRoundRobin(
              {PlanBuilder(planNodeIdGenerator).values(vectors).planNode()})
          .singleAggregation({}, {"count(1)", "sum(c0)"})
          .planNode();

  auto task = assertQuery(op, "SELECT 20, 190");

  auto stats = task->taskStats();
  ASSERT_EQ(stats.numTotalDrivers, 2);
}

TEST_F(LocalPartitionTest, roundRobinWithTableScan) {
  // Test round robin with table scan sources
  std::vector<RowVectorPtr> vectors = {
      makeRowVector({makeFlatSequence<int32_t>(0, 30)}),
      makeRowVector({makeFlatSequence<int32_t>(0, 12)}),
  };

  auto filePaths = writeToFiles(vectors);
  auto rowType = asRowType(vectors[0]->type());

  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
  std::vector<core::PlanNodeId> scanNodeIds;

  auto tableScanNode = [&]() {
    auto node = PlanBuilder(planNodeIdGenerator).tableScan(rowType).planNode();
    scanNodeIds.push_back(node->id());
    return node;
  };

  auto op = PlanBuilder(planNodeIdGenerator)
                .localPartitionRoundRobin({
                    tableScanNode(),
                    tableScanNode(),
                })
                .singleAggregation({}, {"count(1)", "min(c0)", "max(c0)"})
                .planNode();

  createDuckDbTable(vectors);

  AssertQueryBuilder queryBuilder(op, duckDbQueryRunner_);
  queryBuilder.maxDrivers(3); // 3 partitions
  queryBuilder.config(core::QueryConfig::kMaxLocalExchangePartitionCount, "3");

  for (auto i = 0; i < filePaths.size(); ++i) {
    queryBuilder.split(
        scanNodeIds[i], makeHiveConnectorSplit(filePaths[i]->getPath()));
  }

  // 1st partition gets all rows
  // 2nd partition gets zero rows
  // 3rd partition gets zero rows

  auto task = queryBuilder.assertResults(
      "SELECT 42, 0, 29 UNION ALL SELECT 0, NULL, NULL UNION ALL SELECT 0, NULL, NULL");

  auto stats = task->taskStats();
  ASSERT_EQ(stats.numTotalDrivers, 9);
}

TEST_F(LocalPartitionTest, roundRobinAllCombinations) {
  // 6 value vectors in different scenarios.
  // Test all possible round robin distribution configurations:
  for (auto [num_sources, num_partitions] :
       {std::pair{3, 1},
        {2, 3},
        {3, 2},
        {1, 3},
        {2, 2},
        {2, 5},
        {1, 5},
        {5, 2},
        {5, 3}}) {
    // Test to verify actual distribution pattern
    std::vector<RowVectorPtr> vectors = {
        makeRowVector({makeFlatSequence<int32_t>(0, 12)}), // 12 rows
        makeRowVector({makeFlatSequence<int32_t>(0, 4)}), // 4 rows
        makeRowVector({makeFlatSequence<int32_t>(0, 40)}), // 40 rows
        makeRowVector({makeFlatSequence<int32_t>(0, 8)}), // 8 rows
        makeRowVector({makeFlatSequence<int32_t>(0, 6)}), // 6 rows
        makeRowVector({makeFlatSequence<int32_t>(0, 25)}), // 25 rows
    };
    auto expectedTotalRows = std::accumulate(
        vectors.begin(),
        vectors.end(),
        0,
        [](int sum, const RowVectorPtr& vector) {
          return sum + vector->size();
        });
    std::vector<int> expected_partition_counts(num_partitions, 0);
    for (int i = 0; i < vectors.size(); ++i) {
      expected_partition_counts[i % num_partitions] += 1;
    }

    auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();

    auto make_op = [&](int num_sources) {
      std::vector<core::PlanNodePtr> sources;
      for (size_t i = 0; i < num_sources; ++i) {
        auto num_vectors = (vectors.size() + num_sources - 1) / num_sources;
        auto start = std::min(i * num_vectors, vectors.size());
        auto end = std::min(start + num_vectors, vectors.size());
        std::vector<RowVectorPtr> source_vectors(
            vectors.begin() + start, vectors.begin() + end);
        if (source_vectors.empty()) {
          source_vectors.push_back(
              makeRowVector({makeFlatSequence<int32_t>(0, 0)}));
        }
        sources.push_back(
            PlanBuilder(planNodeIdGenerator).values(source_vectors).planNode());
      }
      return PlanBuilder(planNodeIdGenerator)
          .localPartitionRoundRobin(sources)
          .planNode();
    };

    auto op = make_op(num_sources);

    // Use cursor to examine actual distribution
    CursorParameters params;
    params.queryConfigs.insert(
        {cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "1"});
    params.queryConfigs.insert(
        {core::QueryConfig::kMaxLocalExchangePartitionCount,
         std::to_string(num_partitions)});

    params.planNode = op;
    params.maxDrivers = num_partitions;
    params.copyResult = false;

    auto cursor = TaskCursor::create(params);

    std::vector<int> partitionCounts(num_partitions, 0);
    int partition = 0;
    int totalRows = 0;

    while (cursor->moveNext()) {
      auto* batch = cursor->current()->as<RowVector>();
      partitionCounts[partition++ % num_partitions] += 1;
      totalRows += batch->size();
    }

    EXPECT_EQ(totalRows, expectedTotalRows)
        << "for {" << num_sources << ", " << num_partitions << "}";
    // With round robin, each batch should go into separate partitions.
    for (int i = 0; i < num_partitions; ++i) {
      auto expected_count = expected_partition_counts[i];
      ASSERT_EQ(partitionCounts[i], expected_count)
          << "for i " << i << ", {" << num_sources << ", " << num_partitions
          << "}";
    }
  }
}

TEST_F(LocalPartitionTest, roundRobinDistributionVerification) {
  // Test to verify actual distribution pattern
  std::vector<RowVectorPtr> vectors = {
      makeRowVector({makeFlatSequence<int32_t>(0, 12)}), // 12 rows
      makeRowVector({makeFlatSequence<int32_t>(0, 4)}), // 4 rows
      makeRowVector({makeFlatSequence<int32_t>(0, 40)}), // 40 rows
  };

  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();

  auto op =
      PlanBuilder(planNodeIdGenerator)
          .localPartitionRoundRobin(
              {PlanBuilder(planNodeIdGenerator).values(vectors).planNode()})
          .planNode();

  // Use cursor to examine actual distribution
  CursorParameters params;
  params.queryConfigs.insert(
      {cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "1"});
  params.queryConfigs.insert(
      {core::QueryConfig::kMaxLocalExchangePartitionCount, "3"});

  params.planNode = op;
  params.maxDrivers = 3;
  params.copyResult = false;

  auto cursor = TaskCursor::create(params);

  std::vector<int> partitionCounts(3, 0);
  int partition = 0;
  int totalRows = 0;

  while (cursor->moveNext()) {
    auto* batch = cursor->current()->as<RowVector>();
    partitionCounts[partition++ % 3] += 1;
    totalRows += batch->size();
  }

  ASSERT_EQ(totalRows, 56);
  // With round robin, each batch should go into separate partitions.
  ASSERT_EQ(partitionCounts[0], 1);
  ASSERT_EQ(partitionCounts[1], 1);
  ASSERT_EQ(partitionCounts[2], 1);
}

TEST_F(LocalPartitionTest, gpuBytesTriggerBackpressure) {
  std::vector<RowVectorPtr> vectors = {makeRowVector(
      {makeFlatSequence<int64_t>(0, 1'024),
       makeFlatSequence<int64_t>(0, 1'024)})};
  createDuckDbTable(vectors);

  for (const int32_t numDrivers : {1, 2}) {
    SCOPED_TRACE(fmt::format("numDrivers: {}", numDrivers));
    core::PlanNodeId localPartitionId;
    auto plan = PlanBuilder()
                    .values(vectors)
                    .partialAggregation({"c0"}, {"max(c1)"})
                    .localPartition({"c0"})
                    .capturePlanNodeId(localPartitionId)
                    .finalAggregation()
                    .planNode();

    auto task =
        AssertQueryBuilder(plan, duckDbQueryRunner_)
            .maxDrivers(numDrivers)
            .config(
                core::QueryConfig::kMaxLocalExchangePartitionCount, numDrivers)
            .config(core::QueryConfig::kMaxLocalExchangeBufferSize, 4'096)
            .assertResults("SELECT c0, max(c1) FROM tmp GROUP BY c0");

    const auto stats = exec::toPlanStats(task->taskStats());
    ASSERT_GT(
        stats.at(localPartitionId)
            .customStats.at("blockedWaitForConsumerTimes")
            .sum,
        0);
  }
}

// Patch 125: the stats of the operator of type 'operatorType' under plan node
// 'planNodeId' in 'taskStats', or nullptr. The caller keeps 'taskStats'
// alive: the pointer is into it.
const OperatorStats* findOperatorStats(
    const TaskStats& taskStats,
    const core::PlanNodeId& planNodeId,
    const std::string& operatorType) {
  for (const auto& pipeline : taskStats.pipelineStats) {
    for (const auto& op : pipeline.operatorStats) {
      if (op.planNodeId == planNodeId && op.operatorType == operatorType) {
        return &op;
      }
    }
  }
  return nullptr;
}

// Patch 125: both switches of the exchange-fed CudfBatchConcat on for a
// case's duration, with its row target out of reach so that every consumer
// driver flushes at the end of its stream, and the device-memory pressure
// check pinned to "not low", as the BatchConcat and UCX fixtures pin it: the
// operator hands its buffered inputs on unconcatenated while less than
// cudf.batch_flush_free_fraction of the device is free, and a test process
// may share its GPU with a worker whose pool holds most of the device, which
// turns every input into one output batch. The previous values are restored.
class ExchangeBatchConcatOn {
 public:
  ExchangeBatchConcatOn()
      : config_(cudf_velox::CudfConfig::getInstance()),
        savedConcat_(config_.concatOptimizationEnabled),
        savedExchangeConcat_(config_.exchangeBatchConcatEnabled),
        savedRows_(config_.exchangeBatchConcatRows) {
    config_.concatOptimizationEnabled = true;
    config_.exchangeBatchConcatEnabled = true;
    config_.exchangeBatchConcatRows = 1'000'000;
    cudf_velox::setDeviceMemoryLowForTesting(false);
  }

  ~ExchangeBatchConcatOn() {
    cudf_velox::setDeviceMemoryLowForTesting(std::nullopt);
    config_.concatOptimizationEnabled = savedConcat_;
    config_.exchangeBatchConcatEnabled = savedExchangeConcat_;
    config_.exchangeBatchConcatRows = savedRows_;
  }

  ExchangeBatchConcatOn(const ExchangeBatchConcatOn&) = delete;
  ExchangeBatchConcatOn& operator=(const ExchangeBatchConcatOn&) = delete;

 private:
  cudf_velox::CudfConfig& config_;
  const bool savedConcat_;
  const bool savedExchangeConcat_;
  const int64_t savedRows_;
};

// Patch 125: the kept LocalExchange of a CudfLocalPartition feeds a GPU
// projection. CompileState splices a CudfBatchConcat behind it, under the
// LocalPartitionNode id, so each consumer driver's projection receives the
// pieces routed to its queue as one batch at the end of the stream instead of
// one batch per producer input (G02536's stages 9 and 13 ran 87 batches on
// one driver). Every producer batch holds 100 distinct keys, so the hash
// partition gives every queue a piece of each: localCount inputs per batch
// stage-wide, one output per consumer driver. CudfValues merges the Values
// vectors up to velox.cudf.gpu_batch_size_rows, so the key is pinned to one
// vector's rows to keep the eight producer batches apart. The rows are
// DuckDB's.
TEST_F(
    LocalPartitionTest,
    localExchangeFedGpuProjectGetsOneBatchPerConsumerDriver) {
  ExchangeBatchConcatOn switches;
  constexpr int kNumBatches = 8;
  constexpr vector_size_t kRowsPerBatch = 100;
  std::vector<RowVectorPtr> vectors;
  for (int i = 0; i < kNumBatches; ++i) {
    vectors.push_back(makeRowVector(
        {makeFlatSequence<int64_t>(i * kRowsPerBatch, kRowsPerBatch)}));
  }
  createDuckDbTable(vectors);

  for (const int32_t localCount : {2, 4}) {
    SCOPED_TRACE(fmt::format("localCount: {}", localCount));
    core::PlanNodeId localId;
    core::PlanNodeId projectId;
    auto plan = PlanBuilder()
                    .values(vectors)
                    .localPartition({"c0"})
                    .capturePlanNodeId(localId)
                    .project({"c0 + 1 AS c0"})
                    .capturePlanNodeId(projectId)
                    .singleAggregation({"c0"}, {"count(1)"})
                    .planNode();
    auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                    .maxDrivers(localCount)
                    .config(
                        core::QueryConfig::kMaxLocalExchangePartitionCount,
                        std::to_string(localCount))
                    .config(
                        cudf_velox::CudfFromVelox::kGpuBatchSizeRows,
                        std::to_string(kRowsPerBatch))
                    .assertResults(
                        "SELECT c0 + 1, count(1) FROM tmp GROUP BY 1");

    const auto taskStats = task->taskStats();
    const auto* concat =
        findOperatorStats(taskStats, localId, "CudfBatchConcat");
    ASSERT_NE(concat, nullptr)
        << "No CudfBatchConcat under the local partition node";
    const auto* project =
        findOperatorStats(taskStats, projectId, "CudfFilterProject");
    ASSERT_NE(project, nullptr);
    EXPECT_EQ(concat->numDrivers, localCount);
    EXPECT_EQ(concat->inputVectors, localCount * kNumBatches);
    EXPECT_EQ(concat->inputPositions, kNumBatches * kRowsPerBatch);
    EXPECT_EQ(concat->outputVectors, localCount)
        << "One batch per consumer driver";
    EXPECT_EQ(
        concat->runtimeStats.count("cudfBatchConcatPressureFlushes"), 0u)
        << "No pressure pass-through with the device-memory check pinned";
    EXPECT_EQ(project->inputVectors, localCount);
    EXPECT_EQ(project->inputPositions, kNumBatches * kRowsPerBatch);
  }
}

// Patch 125: the shape of G02536's stages 9 and 13: the local hash key is
// constant across the task, so every piece goes to one queue. That consumer
// driver's projection receives all of them as ONE batch; the other drivers
// see noMoreInput() on an empty buffer and finish at once. The aggregation
// groups by c0, every value of which occurs once, so each group lives in one
// driver and a driver without rows emits nothing; a global single
// aggregation would emit its default row on each of the kLocalCount drivers.
TEST_F(
    LocalPartitionTest,
    localExchangeFedGpuProjectWithConstantKeyMakesOneBatch) {
  ExchangeBatchConcatOn switches;
  constexpr int kNumBatches = 8;
  constexpr vector_size_t kRowsPerBatch = 50;
  constexpr int32_t kLocalCount = 4;
  std::vector<RowVectorPtr> vectors;
  for (int i = 0; i < kNumBatches; ++i) {
    vectors.push_back(makeRowVector(
        {makeFlatSequence<int64_t>(i * kRowsPerBatch, kRowsPerBatch)}));
  }
  createDuckDbTable(vectors);

  core::PlanNodeId localId;
  core::PlanNodeId projectId;
  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"c0", "7 AS k"})
                  .localPartition({"k"})
                  .capturePlanNodeId(localId)
                  .project({"c0 + 1 AS c0"})
                  .capturePlanNodeId(projectId)
                  .singleAggregation({"c0"}, {"count(1)"})
                  .planNode();
  auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                  .maxDrivers(kLocalCount)
                  .config(
                      core::QueryConfig::kMaxLocalExchangePartitionCount,
                      std::to_string(kLocalCount))
                  .config(
                      cudf_velox::CudfFromVelox::kGpuBatchSizeRows,
                      std::to_string(kRowsPerBatch))
                  .assertResults(
                      "SELECT c0 + 1, count(1) FROM tmp GROUP BY 1");

  const auto taskStats = task->taskStats();
  const auto* concat = findOperatorStats(taskStats, localId, "CudfBatchConcat");
  ASSERT_NE(concat, nullptr);
  const auto* project =
      findOperatorStats(taskStats, projectId, "CudfFilterProject");
  ASSERT_NE(project, nullptr);
  EXPECT_EQ(concat->numDrivers, kLocalCount);
  EXPECT_EQ(concat->inputVectors, kNumBatches)
      << "A constant key routes every producer input whole to one queue";
  EXPECT_EQ(concat->inputPositions, kNumBatches * kRowsPerBatch);
  EXPECT_EQ(concat->outputVectors, 1)
      << "The one driver with rows hands them on as one batch";
  EXPECT_EQ(
      concat->runtimeStats.count("cudfBatchConcatPressureFlushes"), 0u)
      << "No pressure pass-through with the device-memory check pinned";
  EXPECT_EQ(project->inputVectors, 1);
  EXPECT_EQ(project->inputPositions, kNumBatches * kRowsPerBatch);
}

// Patch 125: a UNION ALL, the planner's round-robin local exchange over two
// sources. The LocalPartitionNode has two sources, so the concat is built
// with the explicit output type; each producer sends every input whole to one
// queue (ROUND ROBIN), and each consumer driver with rows hands them to the
// projection as one batch. The aggregation groups by c0, every value of which
// occurs once across both sources, so no group spans two consumer drivers; a
// global single aggregation would emit one row per consumer driver.
TEST_F(LocalPartitionTest, localExchangeFedGpuProjectAfterUnionAll) {
  ExchangeBatchConcatOn switches;
  constexpr int kBatchesPerSource = 4;
  constexpr vector_size_t kRowsPerBatch = 50;
  constexpr int32_t kLocalCount = 2;
  std::vector<RowVectorPtr> left;
  std::vector<RowVectorPtr> right;
  std::vector<RowVectorPtr> all;
  for (int i = 0; i < kBatchesPerSource; ++i) {
    left.push_back(makeRowVector(
        {makeFlatSequence<int64_t>(i * kRowsPerBatch, kRowsPerBatch)}));
    right.push_back(makeRowVector(
        {makeFlatSequence<int64_t>(1'000 + i * kRowsPerBatch, kRowsPerBatch)}));
  }
  all.insert(all.end(), left.begin(), left.end());
  all.insert(all.end(), right.begin(), right.end());
  createDuckDbTable(all);

  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
  core::PlanNodeId localId;
  core::PlanNodeId projectId;
  auto plan =
      PlanBuilder(planNodeIdGenerator)
          .localPartitionRoundRobin(
              {PlanBuilder(planNodeIdGenerator).values(left).planNode(),
               PlanBuilder(planNodeIdGenerator).values(right).planNode()})
          .capturePlanNodeId(localId)
          .project({"c0 + 1 AS c0"})
          .capturePlanNodeId(projectId)
          .singleAggregation({"c0"}, {"count(1)"})
          .planNode();
  auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                  .maxDrivers(kLocalCount)
                  .config(
                      core::QueryConfig::kMaxLocalExchangePartitionCount,
                      std::to_string(kLocalCount))
                  .config(
                      cudf_velox::CudfFromVelox::kGpuBatchSizeRows,
                      std::to_string(kRowsPerBatch))
                  .assertResults(
                      "SELECT c0 + 1, count(1) FROM tmp GROUP BY 1");

  const auto taskStats = task->taskStats();
  const auto* concat = findOperatorStats(taskStats, localId, "CudfBatchConcat");
  ASSERT_NE(concat, nullptr);
  const auto* project =
      findOperatorStats(taskStats, projectId, "CudfFilterProject");
  ASSERT_NE(project, nullptr);
  EXPECT_EQ(concat->numDrivers, kLocalCount);
  EXPECT_EQ(concat->inputVectors, 2 * kBatchesPerSource);
  EXPECT_EQ(
      concat->inputPositions, 2 * kBatchesPerSource * kRowsPerBatch);
  EXPECT_GE(concat->outputVectors, 1);
  EXPECT_LE(concat->outputVectors, kLocalCount)
      << "At most one batch per consumer driver";
  EXPECT_EQ(
      concat->runtimeStats.count("cudfBatchConcatPressureFlushes"), 0u)
      << "No pressure pass-through with the device-memory check pinned";
  EXPECT_EQ(project->inputVectors, concat->outputVectors);
}

// Patch 125: a LocalExchange whose LocalPartition stayed on the CPU (the hive
// partition spec, see unsupportedPartitionSpecIntoTopN) reports host output,
// so no concat is spliced behind it: CudfFromVelox converts in front of the
// GPU projection as before, and the rows are DuckDB's.
TEST_F(LocalPartitionTest, localExchangeWithHostOutputGetsNoConcat) {
  cudf_velox::unregisterCudf();
  cudf_velox::CudfConfig::getInstance().allowCpuFallback = true;
  cudf_velox::registerCudf();
  SCOPE_EXIT {
    cudf_velox::unregisterCudf();
    cudf_velox::CudfConfig::getInstance().allowCpuFallback = false;
    cudf_velox::registerCudf();
  };
  ExchangeBatchConcatOn switches;

  std::vector<RowVectorPtr> vectors = {
      makeRowVector({makeFlatSequence<int64_t>(0, 100)}),
      makeRowVector({makeFlatSequence<int64_t>(53, 100)}),
      makeRowVector({makeFlatSequence<int64_t>(-71, 100)}),
  };
  createDuckDbTable(vectors);

  core::PlanNodeId localId;
  core::PlanNodeId projectId;
  auto plan = PlanBuilder()
                  .values(vectors)
                  .localPartition(4, {0}, {})
                  .capturePlanNodeId(localId)
                  .project({"c0 + 1 AS c0"})
                  .capturePlanNodeId(projectId)
                  .topN({"c0 DESC NULLS LAST"}, 10, false)
                  .planNode();
  auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                  .maxDrivers(2)
                  .assertResults(
                      "SELECT c0 + 1 FROM tmp ORDER BY c0 DESC LIMIT 10");

  const auto taskStats = task->taskStats();
  EXPECT_EQ(findOperatorStats(taskStats, localId, "CudfBatchConcat"), nullptr)
      << "A local exchange with host output gets no concat";
  EXPECT_NE(findOperatorStats(taskStats, localId, "LocalPartition"), nullptr)
      << "The hive-spec LocalPartition stays on the CPU";
  EXPECT_NE(
      findOperatorStats(taskStats, projectId + "-from-velox", "CudfFromVelox"),
      nullptr)
      << "The conversion in front of the GPU projection stays";
  EXPECT_NE(
      findOperatorStats(taskStats, projectId, "CudfFilterProject"), nullptr);
}

} // namespace
} // namespace facebook::velox::exec::test
