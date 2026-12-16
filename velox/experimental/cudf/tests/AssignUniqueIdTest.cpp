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
#include "velox/experimental/cudf/exec/ToCudf.h"

#include "velox/common/base/BitUtil.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/exec/tests/utils/QueryAssertions.h"

#include <set>

namespace facebook::velox::exec {

using namespace facebook::velox::test;
using namespace facebook::velox::exec::test;

namespace {

class AssignUniqueIdTest : public HiveConnectorTestBase {
 protected:
  // The unique id the tests give their tasks. An id holds it in its high 24
  // bits, which keeps the ids of the tasks of a query stage apart.
  static constexpr int32_t kTaskUniqueId{5};

  // The number of low bits of an id that hold the row id.
  static constexpr int32_t kNumRowIdBits{40};

  // The number of row ids an operator claims from the pool of its task at a
  // time (kRowIdsPerRequest of CudfAssignUniqueId).
  static constexpr int64_t kRowIdsPerRequest{1L << 20};

  void SetUp() override {
    HiveConnectorTestBase::SetUp();
    cudf_velox::CudfConfig::getInstance().allowCpuFallback = false;
    cudf_velox::registerCudf();
  }

  void TearDown() override {
    cudf_velox::unregisterCudf();
    HiveConnectorTestBase::TearDown();
  }

  // Runs 'plan', an AssignUniqueId over a Values node of 'input', on one
  // driver and verifies the rows, their ids and the stats of the operator.
  void verifyUniqueId(
      const std::shared_ptr<const core::PlanNode>& plan,
      const std::vector<RowVectorPtr>& input) {
    CursorParameters params;
    params.planNode = plan;
    params.taskUniqueId = kTaskUniqueId;
    params.queryConfigs.insert(
        {cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "1"});
    auto result = readCursor(params);
    std::set<int64_t> ids;
    ASSERT_NO_FATAL_FAILURE(verifyRowsAndCollectIds(input, result.second, ids));

    auto task = result.first->task();
    ASSERT_NO_FATAL_FAILURE(verifyIdLayout(ids, *task));
    // One driver claims a range of row ids only when it has used up the
    // previous one, so the pool gave out as many ranges as the rows need.
    EXPECT_EQ(
        task->uniqueRowIdPool()->load(),
        bits::roundUp(static_cast<int64_t>(ids.size()), kRowIdsPerRequest));

    // Verify number of memory allocations. As no memory is allocated for the
    // unique ID vector generation in GPU, the number of memory allocations
    // should be 0. cudf can generate new columns, and cannot reuse the memory.
    auto stats = toPlanStats(task->taskStats());
    ASSERT_EQ(0, stats.at(uniqueNodeId_).numMemoryAllocations);
    // check if CudfAssignUniqueId operator is executed with stats
    ASSERT_EQ(
        1, stats.at(uniqueNodeId_).operatorStats.count("CudfAssignUniqueId"));
  }

  // Verifies that 'vectors' hold the rows of 'input' in the same order, each
  // followed by an id that no other row has, and adds the ids to 'ids'. The
  // rows are compared as one sequence and not batch by batch: CudfToVelox
  // hands a device batch larger than the output batch of a CPU operator
  // (max_output_batch_rows) on in slices of that size, so the batches of
  // 'vectors' need not be those of 'input'.
  void verifyRowsAndCollectIds(
      const std::vector<RowVectorPtr>& input,
      const std::vector<RowVectorPtr>& vectors,
      std::set<int64_t>& ids) {
    ASSERT_FALSE(input.empty());
    ASSERT_FALSE(vectors.empty());
    const auto numColumns =
        static_cast<column_index_t>(vectors[0]->childrenSize());
    ASSERT_EQ(numColumns, input[0]->childrenSize() + 1);

    const auto expected = concatenate(input);
    const auto actual = concatenate(vectors);
    ASSERT_EQ(expected->size(), actual->size());
    for (column_index_t i = 0; i + 1 < numColumns; ++i) {
      ASSERT_NO_FATAL_FAILURE(
          assertEqualVectors(expected->childAt(i), actual->childAt(i)));
    }

    const auto& idColumn = actual->childAt(numColumns - 1);
    ASSERT_EQ(0, BaseVector::countNulls(idColumn->nulls(), idColumn->size()));
    const auto* idVector = idColumn->asFlatVector<int64_t>();
    ASSERT_NE(idVector, nullptr);
    const auto* idValues = idVector->rawValues();
    std::copy(
        idValues, idValues + idColumn->size(), std::inserter(ids, ids.end()));
    ASSERT_EQ(static_cast<size_t>(expected->size()), ids.size());
  }

  // Verifies that every id of 'ids' holds kTaskUniqueId in its high 24 bits
  // and, in its low 40 bits, a row id claimed from the pool of 'task'.
  void verifyIdLayout(const std::set<int64_t>& ids, const Task& task) {
    ASSERT_FALSE(ids.empty());
    const int64_t numClaimedRowIds = task.uniqueRowIdPool()->load();
    ASSERT_LE(numClaimedRowIds, int64_t{1} << kNumRowIdBits);
    // The id of row id 0. The ids are ordered, so the first and the last one
    // bound them all.
    const int64_t firstId = static_cast<int64_t>(kTaskUniqueId)
        << kNumRowIdBits;
    EXPECT_GE(*ids.begin(), firstId);
    EXPECT_LT(*ids.rbegin(), firstId + numClaimedRowIds);
  }

  // Copies the rows of 'vectors', which must not be empty, into one flat
  // RowVector.
  RowVectorPtr concatenate(const std::vector<RowVectorPtr>& vectors) {
    vector_size_t numRows{0};
    for (const auto& vector : vectors) {
      numRows += vector->size();
    }
    auto result =
        BaseVector::create<RowVector>(vectors[0]->type(), numRows, pool());
    vector_size_t numCopied{0};
    for (const auto& vector : vectors) {
      result->copy(vector.get(), numCopied, 0, vector->size());
      numCopied += vector->size();
    }
    return result;
  }

  core::PlanNodeId uniqueNodeId_;
};

TEST_F(AssignUniqueIdTest, multiBatch) {
  vector_size_t batchSize = 1000;
  std::vector<RowVectorPtr> input;
  input.reserve(3);
  for (int i = 0; i < 3; ++i) {
    input.push_back(
        makeRowVector({makeFlatIdentityVector<int32_t>(batchSize)}));
  }

  auto plan = PlanBuilder()
                  .values(input)
                  .assignUniqueId()
                  .capturePlanNodeId(uniqueNodeId_)
                  .planNode();

  verifyUniqueId(plan, input);
}

TEST_F(AssignUniqueIdTest, exceedRequestLimit) {
  // The first batch leaves 10 row ids of the first range the operator claims:
  // the second batch takes them and a second range for its other 90 rows.
  vector_size_t requestLimit = 1 << 20L;
  auto input = {
      makeRowVector({makeFlatIdentityVector<int32_t>(requestLimit - 10)}),
      makeRowVector({makeFlatIdentityVector<int32_t>(100)}),
      makeRowVector({makeFlatIdentityVector<int32_t>(100)}),
  };

  auto plan = PlanBuilder()
                  .values(input)
                  .assignUniqueId()
                  .capturePlanNodeId(uniqueNodeId_)
                  .planNode();

  verifyUniqueId(plan, input);
}

// A device batch larger than the range of row ids the operator claims at a
// time, as a GPU scan or join hands on, takes its ids from several ranges.
TEST_F(AssignUniqueIdTest, batchSpansRequests) {
  const vector_size_t requestLimit = 1 << 20;
  auto input = {
      makeRowVector({makeFlatIdentityVector<int32_t>(2 * requestLimit + 10)}),
  };

  auto plan = PlanBuilder()
                  .values(input)
                  .assignUniqueId()
                  .capturePlanNodeId(uniqueNodeId_)
                  .planNode();

  verifyUniqueId(plan, input);
}

TEST_F(AssignUniqueIdTest, multiThread) {
  for (int i = 0; i < 3; i++) {
    vector_size_t batchSize = 1000;
    auto input = {makeRowVector({makeFlatIdentityVector<int32_t>(batchSize)})};
    auto plan = PlanBuilder()
                    .values(input, true)
                    .assignUniqueId()
                    .capturePlanNodeId(uniqueNodeId_)
                    .planNode();

    std::shared_ptr<exec::Task> task;
    auto result = AssertQueryBuilder(plan)
                      .taskUniqueId(kTaskUniqueId)
                      .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "1")
                      .maxDrivers(8)
                      .copyResults(pool(), task);
    ASSERT_EQ(batchSize * 8, result->size());

    std::set<int64_t> ids;
    auto idValues =
        result->children().back()->asFlatVector<int64_t>()->rawValues();
    std::copy(
        idValues, idValues + result->size(), std::inserter(ids, ids.end()));

    ASSERT_EQ(batchSize * 8, ids.size());
    // Each driver claims a range of its own from the pool of the task.
    ASSERT_NO_FATAL_FAILURE(verifyIdLayout(ids, *task));

    // Verify number of memory allocations. As no memory is allocated for the
    // unique ID vector generation in GPU, the number of memory allocations
    // should be 0. cudf can generate new columns, and cannot reuse the memory.
    auto stats = toPlanStats(task->taskStats());
    ASSERT_EQ(0, stats.at(uniqueNodeId_).numMemoryAllocations);
  }
}

TEST_F(AssignUniqueIdTest, maxRowIdLimit) {
  auto input = {makeRowVector({makeFlatVector<int32_t>({1, 2, 3})})};

  auto plan = PlanBuilder().values(input).assignUniqueId().planNode();

  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan)
          .beforeTaskStart([](Task& task) {
            // Advance the pool to the end of the 40-bit row id space so the
            // next request overflows.
            task.uniqueRowIdPool()->fetch_add(1L << 40);
          })
          .copyResults(pool()),
      "Ran out of unique IDs at 1099511627776");
}

TEST_F(AssignUniqueIdTest, taskUniqueIdLimit) {
  auto input = {makeRowVector({makeFlatVector<int32_t>({1, 2, 3})})};

  auto plan = PlanBuilder().values(input).assignUniqueId().planNode();

  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).taskUniqueId(1L << 24).copyResults(pool()),
      "Unique 24-bit ID specified for AssignUniqueId exceeds the limit");
}

// TODO: Add test for barrier execution, other operators does not support
// draining yet.
} // namespace
} // namespace facebook::velox::exec
