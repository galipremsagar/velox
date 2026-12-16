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
#include "velox/experimental/cudf/exec/CudfOrderBy.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/vector/CudfVector.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/core/QueryConfig.h"
#include "velox/core/QueryCtx.h"
#include "velox/dwio/common/tests/utils/BatchMaker.h"
#include "velox/exec/Driver.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/Task.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/vector/VectorStream.h"

#include <fmt/format.h>

#include <numeric>

using namespace facebook::velox;
using namespace facebook::velox::exec;
using namespace facebook::velox::exec::test;
using namespace facebook::velox::common::testutil;

namespace {

class OrderByTest : public OperatorTestBase {
 protected:
  void SetUp() override {
    OperatorTestBase::SetUp();
    filesystems::registerLocalFileSystem();
    cudf_velox::CudfConfig::getInstance().allowCpuFallback = false;
    cudf_velox::registerCudf();
    rng_.seed(123);

    rowType_ = ROW(
        {{"c0", INTEGER()},
         {"c1", INTEGER()},
         {"c2", VARCHAR()},
         {"c3", VARCHAR()}});
  }

  void TearDown() override {
    cudf_velox::unregisterCudf();
    OperatorTestBase::TearDown();
  }

  void testSingleKey(
      const std::vector<RowVectorPtr>& input,
      const std::string& key) {
    core::PlanNodeId orderById;
    auto keyIndex = input[0]->type()->asRow().getChildIdx(key);
    auto plan = PlanBuilder()
                    .values(input)
                    .orderBy({fmt::format("{} ASC NULLS LAST", key)}, false)
                    .capturePlanNodeId(orderById)
                    .planNode();
    runTest(
        plan,
        orderById,
        fmt::format("SELECT * FROM tmp ORDER BY {} NULLS LAST", key),
        {keyIndex});

    plan = PlanBuilder()
               .values(input)
               .orderBy({fmt::format("{} DESC NULLS FIRST", key)}, false)
               .planNode();
    runTest(
        plan,
        orderById,
        fmt::format("SELECT * FROM tmp ORDER BY {} DESC NULLS FIRST", key),
        {keyIndex});
  }

  void testSingleKey(
      const std::vector<RowVectorPtr>& input,
      const std::string& key,
      const std::string& filter) {
    core::PlanNodeId orderById;
    auto keyIndex = input[0]->type()->asRow().getChildIdx(key);
    auto plan = PlanBuilder()
                    .values(input)
                    .filter(filter)
                    .orderBy({fmt::format("{} ASC NULLS LAST", key)}, false)
                    .capturePlanNodeId(orderById)
                    .planNode();
    runTest(
        plan,
        orderById,
        fmt::format(
            "SELECT * FROM tmp WHERE {} ORDER BY {} NULLS LAST", filter, key),
        {keyIndex});

    plan = PlanBuilder()
               .values(input)
               .filter(filter)
               .orderBy({fmt::format("{} DESC NULLS FIRST", key)}, false)
               .capturePlanNodeId(orderById)
               .planNode();
    runTest(
        plan,
        orderById,
        fmt::format(
            "SELECT * FROM tmp WHERE {} ORDER BY {} DESC NULLS FIRST",
            filter,
            key),
        {keyIndex});
  }

  void testTwoKeys(
      const std::vector<RowVectorPtr>& input,
      const std::string& key1,
      const std::string& key2) {
    auto& rowType = input[0]->type()->asRow();
    auto keyIndices = {rowType.getChildIdx(key1), rowType.getChildIdx(key2)};

    std::vector<core::SortOrder> sortOrders = {
        core::kAscNullsLast, core::kDescNullsFirst};
    std::vector<std::string> sortOrderSqls = {"NULLS LAST", "DESC NULLS FIRST"};

    for (int i = 0; i < sortOrders.size(); i++) {
      for (int j = 0; j < sortOrders.size(); j++) {
        core::PlanNodeId orderById;
        auto plan = PlanBuilder()
                        .values(input)
                        .orderBy(
                            {fmt::format("{} {}", key1, sortOrderSqls[i]),
                             fmt::format("{} {}", key2, sortOrderSqls[j])},
                            false)
                        .capturePlanNodeId(orderById)
                        .planNode();
        runTest(
            plan,
            orderById,
            fmt::format(
                "SELECT * FROM tmp ORDER BY {} {}, {} {}",
                key1,
                sortOrderSqls[i],
                key2,
                sortOrderSqls[j]),
            keyIndices);
      }
    }
  }

  void runTest(
      core::PlanNodePtr planNode,
      const core::PlanNodeId& orderById,
      const std::string& duckDbSql,
      const std::vector<uint32_t>& sortingKeys) {
    {
      SCOPED_TRACE("run without spilling");
      assertQueryOrdered(planNode, duckDbSql, sortingKeys);
    }
  }

  std::vector<RowVectorPtr> makeVectors(
      const RowTypePtr& rowType,
      int32_t numVectors,
      int32_t rowsPerVector) {
    std::vector<RowVectorPtr> vectors;
    for (int32_t i = 0; i < numVectors; ++i) {
      auto vector = std::dynamic_pointer_cast<RowVector>(
          facebook::velox::test::BatchMaker::createBatch(
              rowType, rowsPerVector, *pool_));
      vectors.push_back(vector);
    }
    return vectors;
  }

  folly::Random::DefaultGenerator rng_;
  RowTypePtr rowType_;
};

TEST_F(OrderByTest, selectiveFilter) {
  vector_size_t batchSize = 1000;
  std::vector<RowVectorPtr> vectors;
  for (int32_t i = 0; i < 3; ++i) {
    auto c0 = makeFlatVector<int64_t>(
        batchSize,
        [&](vector_size_t row) { return batchSize * i + row; },
        nullEvery(5));
    auto c1 = makeFlatVector<int64_t>(
        batchSize, [&](vector_size_t row) { return row; }, nullEvery(5));
    auto c2 = makeFlatVector<double>(
        batchSize, [](vector_size_t row) { return row * 0.1; }, nullEvery(11));
    vectors.push_back(makeRowVector({c0, c1, c2}));
  }
  createDuckDbTable(vectors);

  // c0 values are unique across batches
  testSingleKey(vectors, "c0", "c0 % 333 = 0");

  // c1 values are unique only within a batch
  testSingleKey(vectors, "c1", "c1 % 333 = 0");
}

TEST_F(OrderByTest, singleKey) {
  vector_size_t batchSize = 1000;
  std::vector<RowVectorPtr> vectors;
  for (int32_t i = 0; i < 2; ++i) {
    auto c0 = makeFlatVector<int64_t>(
        batchSize, [&](vector_size_t row) { return row; }, nullEvery(5));
    auto c1 = makeFlatVector<double>(
        batchSize, [](vector_size_t row) { return row * 0.1; }, nullEvery(11));
    vectors.push_back(makeRowVector({c0, c1}));
  }
  createDuckDbTable(vectors);

  testSingleKey(vectors, "c0");

  // parser doesn't support "is not null" expression, hence, using c0 % 2 >= 0
  testSingleKey(vectors, "c0", "c0 % 2 >= 0");

  core::PlanNodeId orderById;
  auto plan = PlanBuilder()
                  .values(vectors)
                  .orderBy({"c0 DESC NULLS LAST"}, false)
                  .capturePlanNodeId(orderById)
                  .planNode();
  runTest(
      plan, orderById, "SELECT * FROM tmp ORDER BY c0 DESC NULLS LAST", {0});

  plan = PlanBuilder()
             .values(vectors)
             .orderBy({"c0 ASC NULLS FIRST"}, false)
             .capturePlanNodeId(orderById)
             .planNode();
  runTest(plan, orderById, "SELECT * FROM tmp ORDER BY c0 NULLS FIRST", {0});
}

// A CudfOrderBy built for an OrderByNode is the node's only operator, so it
// counts both the node's input and its output.
TEST_F(OrderByTest, orderByNodeReportsBothPlanNodeBoundaries) {
  auto data = makeRowVector({makeFlatVector<int64_t>(
      100, [](vector_size_t row) { return 100 - row; })});
  createDuckDbTable({data});
  auto plan = PlanBuilder().values({data}).orderBy({"c0"}, false).planNode();

  auto task = assertQueryOrdered(plan, "SELECT * FROM tmp ORDER BY c0", {0});

  int numCudfOrderBy = 0;
  for (const auto& pipeline : task->taskStats().pipelineStats) {
    for (const auto& stats : pipeline.operatorStats) {
      if (stats.operatorType == "CudfOrderBy") {
        ++numCudfOrderBy;
        EXPECT_EQ(stats.planNodeBoundary, core::PlanNode::Boundary::kBoth);
      }
    }
  }
  EXPECT_EQ(numCudfOrderBy, 1);
}

// A CudfOrderBy built for a MergeExchangeNode shares that node with the
// exchange in front of it, which reports the node's input, so the sort reports
// only the node's output.
TEST_F(OrderByTest, mergeExchangeNodeReportsOutputPlanNodeBoundary) {
  auto plan = PlanBuilder()
                  .mergeExchange(
                      rowType_,
                      {"c0"},
                      VectorSerde::kindName(VectorSerde::Kind::kPresto))
                  .planFragment();
  auto mergeExchangeNode =
      std::dynamic_pointer_cast<const core::MergeExchangeNode>(plan.planNode);
  ASSERT_NE(mergeExchangeNode, nullptr);
  auto task = Task::create(
      "test-merge-exchange-order-by",
      std::move(plan),
      /*destination=*/0,
      core::QueryCtx::create(executor_.get()),
      Task::ExecutionMode::kParallel);
  DriverCtx driverCtx(
      task,
      /*driverId=*/0,
      /*pipelineId=*/0,
      kUngroupedGroupId,
      /*partitionId=*/0);

  cudf_velox::CudfOrderBy orderBy(
      /*operatorId=*/0, &driverCtx, mergeExchangeNode);
  EXPECT_EQ(orderBy.planNodeBoundary(), core::PlanNode::Boundary::kOutput);
  orderBy.close();
}

// The sort behind a merge exchange receives sorted slices of the upstream
// streams, one CudfVector per received page, and k-way merges them on the
// sort keys. Several unevenly sized sorted chunks with duplicate and null keys
// must come out in global order; a single chunk passes through untouched.
TEST_F(OrderByTest, mergeExchangeNodeMergesSortedInputs) {
  // Rows in global (c0 ASC NULLS LAST, c1 DESC) order. c0 repeats and ends in
  // nulls, c1 is unique, so the merged order is fully determined.
  constexpr vector_size_t kRows = 1'000;
  constexpr vector_size_t kFirstNullRow = 950;
  auto c0At = [](vector_size_t row) { return row / 7; };
  auto c1At = [](vector_size_t row) { return kRows - row; };
  auto c2At = [](vector_size_t row) {
    return StringView::makeInline(fmt::format("r{}", row));
  };
  auto c3At = [](vector_size_t row) {
    return StringView(row % 2 == 0 ? "even" : "odd");
  };
  auto isNullC0 = [](vector_size_t row) { return row >= kFirstNullRow; };
  auto makeRows = [&](const std::vector<vector_size_t>& rows) {
    const auto n = static_cast<vector_size_t>(rows.size());
    return makeRowVector(
        rowType_->names(),
        {makeFlatVector<int32_t>(
             n,
             [&](auto i) { return c0At(rows[i]); },
             [&](auto i) { return isNullC0(rows[i]); }),
         makeFlatVector<int32_t>(n, [&](auto i) { return c1At(rows[i]); }),
         makeFlatVector<StringView>(n, [&](auto i) { return c2At(rows[i]); }),
         makeFlatVector<StringView>(
             n, [&](auto i) { return c3At(rows[i]); })});
  };
  std::vector<vector_size_t> allRows(kRows);
  std::iota(allRows.begin(), allRows.end(), 0);
  auto expected = makeRows(allRows);

  // Deal the sorted rows into 4 chunks of different sizes; every subsequence
  // of a sorted sequence is sorted, as every page of a sorted stream is.
  constexpr int kChunks = 4;
  std::vector<std::vector<vector_size_t>> chunkRows(kChunks);
  for (vector_size_t row = 0; row < kRows; ++row) {
    chunkRows[row < 600 ? row % kChunks : row % 3].push_back(row);
  }

  auto plan = PlanBuilder()
                  .mergeExchange(
                      rowType_,
                      {"c0 ASC NULLS LAST", "c1 DESC"},
                      VectorSerde::kindName(VectorSerde::Kind::kPresto))
                  .planFragment();
  auto mergeExchangeNode =
      std::dynamic_pointer_cast<const core::MergeExchangeNode>(plan.planNode);
  ASSERT_NE(mergeExchangeNode, nullptr);
  auto task = Task::create(
      "test-merge-exchange-order-by-merge",
      std::move(plan),
      /*destination=*/0,
      core::QueryCtx::create(executor_.get()),
      Task::ExecutionMode::kParallel);
  DriverCtx driverCtx(
      task,
      /*driverId=*/0,
      /*pipelineId=*/0,
      kUngroupedGroupId,
      /*partitionId=*/0);

  auto toCudfVector = [&](const RowVectorPtr& input) {
    // Each chunk arrives on its own stream, as exchange pages do.
    auto stream = cudf_velox::cudfGlobalStreamPool().get_stream();
    auto table = cudf_velox::with_arrow::toCudfTable(
        input, pool(), stream, cudf_velox::get_output_mr());
    return std::make_shared<cudf_velox::CudfVector>(
        pool(), input->type(), input->size(), std::move(table), stream);
  };
  auto toVelox = [&](const RowVectorPtr& output) {
    auto cudfOutput = std::dynamic_pointer_cast<cudf_velox::CudfVector>(output);
    VELOX_CHECK_NOT_NULL(cudfOutput);
    auto result = cudf_velox::with_arrow::toVeloxColumn(
        cudfOutput->getTableView(),
        pool(),
        rowType_,
        cudfOutput->stream(),
        cudf_velox::get_output_mr());
    cudfOutput->stream().sync();
    return result;
  };

  {
    cudf_velox::CudfOrderBy orderBy(
        /*operatorId=*/0, &driverCtx, mergeExchangeNode);
    for (const auto& rows : chunkRows) {
      ASSERT_FALSE(rows.empty());
      orderBy.addInput(toCudfVector(makeRows(rows)));
    }
    orderBy.noMoreInput();
    auto output = orderBy.getOutput();
    ASSERT_NE(output, nullptr);
    ASSERT_EQ(output->size(), kRows);
    facebook::velox::test::assertEqualVectors(expected, toVelox(output));
    EXPECT_TRUE(orderBy.isFinished());
    EXPECT_EQ(orderBy.getOutput(), nullptr);
    orderBy.close();
  }

  {
    // Its own driver: the operator pool is named by plan node, pipeline,
    // driver and operator type, and the first operator's pool stays with the
    // task.
    DriverCtx singleInputDriverCtx(
        task,
        /*driverId=*/1,
        /*pipelineId=*/0,
        kUngroupedGroupId,
        /*partitionId=*/0);
    cudf_velox::CudfOrderBy orderBy(
        /*operatorId=*/0, &singleInputDriverCtx, mergeExchangeNode);
    auto input = toCudfVector(makeRows(chunkRows.front()));
    orderBy.addInput(input);
    orderBy.noMoreInput();
    auto output = orderBy.getOutput();
    EXPECT_EQ(output.get(), input.get());
    facebook::velox::test::assertEqualVectors(
        makeRows(chunkRows.front()), toVelox(output));
    orderBy.close();
  }
}

TEST_F(OrderByTest, multipleKeys) {
  vector_size_t batchSize = 1000;
  std::vector<RowVectorPtr> vectors;
  for (int32_t i = 0; i < 2; ++i) {
    // c0: half of rows are null, a quarter is 0 and remaining quarter is 1
    auto c0 = makeFlatVector<int64_t>(
        batchSize, [](vector_size_t row) { return row % 4; }, nullEvery(2, 1));
    auto c1 = makeFlatVector<int32_t>(
        batchSize, [](vector_size_t row) { return row; }, nullEvery(7));
    auto c2 = makeFlatVector<double>(
        batchSize, [](vector_size_t row) { return row * 0.1; }, nullEvery(11));
    vectors.push_back(makeRowVector({c0, c1, c2}));
  }
  createDuckDbTable(vectors);

  testTwoKeys(vectors, "c0", "c1");

  core::PlanNodeId orderById;
  auto plan = PlanBuilder()
                  .values(vectors)
                  .orderBy({"c0 ASC NULLS FIRST", "c1 ASC NULLS LAST"}, false)
                  .capturePlanNodeId(orderById)
                  .planNode();
  runTest(
      plan,
      orderById,
      "SELECT * FROM tmp ORDER BY c0 NULLS FIRST, c1 NULLS LAST",
      {0, 1});

  plan = PlanBuilder()
             .values(vectors)
             .orderBy({"c0 DESC NULLS LAST", "c1 DESC NULLS FIRST"}, false)
             .capturePlanNodeId(orderById)
             .planNode();
  runTest(
      plan,
      orderById,
      "SELECT * FROM tmp ORDER BY c0 DESC NULLS LAST, c1 DESC NULLS FIRST",
      {0, 1});
}

TEST_F(OrderByTest, multiBatchResult) {
  vector_size_t batchSize = 5000;
  std::vector<RowVectorPtr> vectors;
  for (int32_t i = 0; i < 10; ++i) {
    auto c0 = makeFlatVector<int64_t>(
        batchSize,
        [&](vector_size_t row) { return batchSize * i + row; },
        nullEvery(5));
    auto c1 = makeFlatVector<double>(
        batchSize, [](vector_size_t row) { return row * 0.1; }, nullEvery(11));
    vectors.push_back(makeRowVector({c0, c1, c1, c1, c1, c1}));
  }
  createDuckDbTable(vectors);

  testSingleKey(vectors, "c0");
}

TEST_F(OrderByTest, varfields) {
  vector_size_t batchSize = 1000;
  std::vector<RowVectorPtr> vectors;
  for (int32_t i = 0; i < 5; ++i) {
    auto c0 = makeFlatVector<int64_t>(
        batchSize,
        [&](vector_size_t row) { return batchSize * i + row; },
        nullEvery(5));
    auto c1 = makeFlatVector<double>(
        batchSize, [](vector_size_t row) { return row * 0.1; }, nullEvery(11));
    auto c2 = makeFlatVector<StringView>(
        batchSize,
        [](vector_size_t row) {
          return StringView::makeInline(std::to_string(row));
        },
        nullEvery(17));
    vectors.push_back(makeRowVector({c0, c1, c2}));
  }
  createDuckDbTable(vectors);

  testSingleKey(vectors, "c2");
}

/// Verifies output batch rows of OrderBy
TEST_F(OrderByTest, outputBatchRows) {
  struct {
    int numRowsPerBatch;
    int preferredOutBatchBytes;
    int maxOutBatchRows;
    int expectedOutputVectors;

    // TODO: add output size check with spilling enabled
    std::string debugString() const {
      return fmt::format(
          "numRowsPerBatch:{}, preferredOutBatchBytes:{}, maxOutBatchRows:{}, expectedOutputVectors:{}",
          numRowsPerBatch,
          preferredOutBatchBytes,
          maxOutBatchRows,
          expectedOutputVectors);
    }
  } testSettings[] = {
      {1024, 1, 100, 1024},
      // estimated size per row is ~2092, set preferredOutBatchBytes to 20920,
      // so each batch has 10 rows, so it would return 100 batches
      {1000, 20920, 100, 100},
      // same as above, but maxOutBatchRows is 1, so it would return 1000
      // batches
      {1000, 20920, 1, 1000}};

  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const vector_size_t batchSize = testData.numRowsPerBatch;
    std::vector<RowVectorPtr> rowVectors;
    auto c0 = makeFlatVector<int64_t>(
        batchSize, [&](vector_size_t row) { return row; }, nullEvery(5));
    auto c1 = makeFlatVector<double>(
        batchSize, [&](vector_size_t row) { return row; }, nullEvery(11));
    std::vector<VectorPtr> vectors;
    vectors.push_back(c0);
    for (int i = 0; i < 256; ++i) {
      vectors.push_back(c1);
    }
    rowVectors.push_back(makeRowVector(vectors));
    createDuckDbTable(rowVectors);

    core::PlanNodeId orderById;
    auto plan = PlanBuilder()
                    .values(rowVectors)
                    .orderBy({fmt::format("{} ASC NULLS LAST", "c0")}, false)
                    .capturePlanNodeId(orderById)
                    .planNode();
    auto queryCtx = core::QueryCtx::create(executor_.get());
    queryCtx->testingOverrideConfigUnsafe(
        {{core::QueryConfig::kPreferredOutputBatchBytes,
          std::to_string(testData.preferredOutBatchBytes)},
         {core::QueryConfig::kMaxOutputBatchRows,
          std::to_string(testData.maxOutBatchRows)},
         {facebook::velox::cudf_velox::CudfToVelox::kPassthroughMode,
          "false"}});
    CursorParameters params;
    params.planNode = plan;
    params.queryCtx = queryCtx;
    auto task = assertQueryOrdered(
        params, "SELECT * FROM tmp ORDER BY c0 ASC NULLS LAST", {0});

    EXPECT_EQ(
        testData.expectedOutputVectors,
        toPlanStats(task->taskStats())
            .at(orderById)
            .operatorStats.at("CudfToVelox")
            ->outputVectors);
  }
}

} // namespace
