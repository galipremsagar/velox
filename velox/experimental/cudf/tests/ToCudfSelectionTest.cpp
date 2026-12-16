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
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"
#include "velox/experimental/cudf/expression/PrestoFunctions.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/testutil/TestValue.h"
#include "velox/dwio/common/tests/utils/BatchMaker.h"
#include "velox/exec/OperatorType.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
#include "velox/type/Time.h"
#include "velox/type/tz/TimeZoneMap.h"

#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/device_buffer.hpp>
#include "velox/experimental/cudf/exec/GpuResources.h"
#include <fmt/format.h>
#include <gmock/gmock.h>
#include <cctype>
#include <functional>
#include <chrono>
#include <thread>

namespace facebook::velox::exec::test {

using core::QueryConfig;
using facebook::velox::test::BatchMaker;
using namespace common::testutil;

class ToCudfSelectionTest : public OperatorTestBase {
 protected:
  static void SetUpTestCase() {
    OperatorTestBase::SetUpTestCase();
    TestValue::enable();
  }

  void SetUp() override {
    OperatorTestBase::SetUp();
    filesystems::registerLocalFileSystem();
    cudf_velox::CudfConfig::getInstance().allowCpuFallback = true;
    cudf_velox::registerCudf();
    cudf_velox::registerPrestoFunctions(
        cudf_velox::CudfConfig::getInstance().functionNamePrefix);
  }

  void TearDown() override {
    cudf_velox::unregisterCudf();
    OperatorTestBase::TearDown();
  }

  std::vector<RowVectorPtr>
  makeVectors(const RowTypePtr& rowType, size_t size, int numVectors) {
    std::vector<RowVectorPtr> vectors;
    VectorFuzzer fuzzer({.vectorSize = size}, pool());
    for (int32_t i = 0; i < numVectors; ++i) {
      vectors.push_back(fuzzer.fuzzInputRow(rowType));
    }
    return vectors;
  }

  // Patch 170: a task of the query 'queryId' that is created and not
  // started. Task::numRunningQueries() counts it like a started one.
  std::shared_ptr<exec::Task> createUnstartedTask(
      const std::string& taskId,
      const std::string& queryId) {
    core::PlanFragment planFragment;
    planFragment.planNode =
        PlanBuilder()
            .values({makeRowVector({makeFlatVector<int64_t>({1, 2, 3})})})
            .planNode();
    return exec::Task::create(
        taskId,
        std::move(planFragment),
        0,
        core::QueryCtx::Builder()
            .executor(driverExecutor_.get())
            .queryId(queryId)
            .build(),
        exec::Task::ExecutionMode::kParallel);
  }

  bool wasCudfAggregationUsed(const std::shared_ptr<exec::Task>& task) {
    auto stats = task->taskStats();
    for (const auto& pipelineStats : stats.pipelineStats) {
      for (const auto& operatorStats : pipelineStats.operatorStats) {
        if (operatorStats.operatorType.starts_with("CudfAggregation") ||
            operatorStats.operatorType.starts_with("CudfGroupby") ||
            operatorStats.operatorType.starts_with("CudfReduce") ||
            operatorStats.operatorType.starts_with("CudfDistinct")) {
          return true;
        }
      }
    }
    return false;
  }

  bool wasDefaultHashAggregationUsed(const std::shared_ptr<exec::Task>& task) {
    auto stats = task->taskStats();
    for (const auto& pipelineStats : stats.pipelineStats) {
      for (const auto& operatorStats : pipelineStats.operatorStats) {
        if (operatorStats.operatorType == OperatorType::kAggregation) {
          return true;
        }
      }
    }
    return false;
  }

  bool wasCudfFilterProjectUsed(const std::shared_ptr<exec::Task>& task) {
    auto stats = task->taskStats();
    for (const auto& pipelineStats : stats.pipelineStats) {
      for (const auto& operatorStats : pipelineStats.operatorStats) {
        if (operatorStats.operatorType == "CudfFilterProject") {
          return true;
        }
      }
    }
    return false;
  }

  bool wasCudfHashJoinBuildUsed(const std::shared_ptr<exec::Task>& task) {
    auto stats = task->taskStats();
    for (const auto& pipelineStats : stats.pipelineStats) {
      for (const auto& operatorStats : pipelineStats.operatorStats) {
        if (operatorStats.operatorType == "CudfHashJoinBuild") {
          return true;
        }
      }
    }
    return false;
  }

  bool wasDefaultFilterProjectUsed(const std::shared_ptr<exec::Task>& task) {
    auto stats = task->taskStats();
    for (const auto& pipelineStats : stats.pipelineStats) {
      for (const auto& operatorStats : pipelineStats.operatorStats) {
        if (operatorStats.operatorType == OperatorType::kFilterProject) {
          return true;
        }
      }
    }
    return false;
  }

  RowTypePtr rowType_{
      ROW({"c0", "c1", "c2", "c3", "c4", "c5", "c6"},
          {BIGINT(),
           SMALLINT(),
           INTEGER(),
           BIGINT(),
           DOUBLE(),
           DOUBLE(),
           VARCHAR()})};
};

TEST_F(ToCudfSelectionTest, supportedPrestoDateAddDateUsesCudf) {
  auto input = makeRowVector(
      {"amount", "event_date"},
      {makeFlatVector<int64_t>({1, 2, -1, 13}),
       makeFlatVector<int32_t>(
           {DATE()->toDays("2020-01-31"),
            DATE()->toDays("2020-02-29"),
            DATE()->toDays("2020-03-01"),
            DATE()->toDays("2020-12-31")},
           DATE())});

  auto plan = PlanBuilder()
                  .values({input})
                  .project({"date_add('month', amount, event_date) AS result"})
                  .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(task);

  ASSERT_TRUE(wasCudfFilterProjectUsed(task));
  ASSERT_FALSE(wasDefaultFilterProjectUsed(task));
}

TEST_F(ToCudfSelectionTest, prestoDateAddVariableUnitFallsBack) {
  auto input = makeRowVector(
      {"unit", "amount", "event_date"},
      {makeFlatVector<std::string>({"day", "week", "month", "year"}),
       makeFlatVector<int64_t>({1, 2, -1, 13}),
       makeFlatVector<int32_t>(
           {DATE()->toDays("2020-01-31"),
            DATE()->toDays("2020-02-29"),
            DATE()->toDays("2020-03-01"),
            DATE()->toDays("2020-12-31")},
           DATE())});

  auto plan = PlanBuilder()
                  .values({input})
                  .project({"date_add(unit, amount, event_date) AS result"})
                  .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(task);

  ASSERT_FALSE(wasCudfFilterProjectUsed(task));
  ASSERT_TRUE(wasDefaultFilterProjectUsed(task));
}

TEST_F(ToCudfSelectionTest, logicalTypesFallBackBeforeConversion) {
  auto testFallback = [&](const VectorPtr& values, const VectorPtr& expected) {
    SCOPED_TRACE(values->type()->toString());
    auto input = makeRowVector(
        {"id", "value"}, {makeFlatVector<int32_t>({1, -1}), values});
    auto plan = PlanBuilder().values({input}).filter("id > 0").planNode();

    std::shared_ptr<Task> task;
    auto result = AssertQueryBuilder(plan)
                      .config("cudf.enabled", true)
                      .copyResults(pool(), task);
    facebook::velox::test::assertEqualVectors(
        makeRowVector(
            {"id", "value"}, {makeFlatVector<int32_t>({1}), expected}),
        result);
    EXPECT_FALSE(wasCudfFilterProjectUsed(task));
    EXPECT_TRUE(wasDefaultFilterProjectUsed(task));
  };

  testFallback(
      makeFlatVector<int32_t>({12, 24}, INTERVAL_YEAR_MONTH()),
      makeFlatVector<int32_t>({12}, INTERVAL_YEAR_MONTH()));
  testFallback(
      makeFlatVector<int64_t>({1, 2}, TIME()),
      makeFlatVector<int64_t>({1}, TIME()));
  testFallback(
      makeFlatVector<int64_t>({1, 2}, TIME_MICRO_UTC()),
      makeFlatVector<int64_t>({1}, TIME_MICRO_UTC()));
}

TEST_F(ToCudfSelectionTest, timeToVarcharCastFallsBack) {
  auto input = makeRowVector(
      {makeNullableFlatVector<int64_t>({0, 3'661'000, std::nullopt}, TIME())});
  auto plan =
      PlanBuilder().values({input}).project({"cast(c0 as varchar)"}).planNode();

  std::shared_ptr<Task> task;
  auto result = AssertQueryBuilder(plan)
                    .config("cudf.enabled", true)
                    .config(cudf_velox::CudfConfig::kCudfAllowCpuFallback, true)
                    .copyResults(pool(), task);
  auto expected = makeRowVector({makeNullableFlatVector<std::string>(
      {"00:00:00.000", "01:01:01.000", std::nullopt})});
  facebook::velox::test::assertEqualVectors(expected, result);
  EXPECT_FALSE(wasCudfFilterProjectUsed(task));
  EXPECT_TRUE(wasDefaultFilterProjectUsed(task));
  EXPECT_EQ(toOperatorStats(task->taskStats()).count("CudfFromVelox"), 0);
}

// A projection that gives a TIMESTAMP WITH TIME ZONE runs on the GPU in a UTC
// session, where its cast matches the CPU's, and CudfToVelox types the column
// back for the operators that follow; in another session time zone the cast,
// and with it the projection, stays on the CPU.
TEST_F(ToCudfSelectionTest, timestampWithTimeZoneProjection) {
  auto input = makeRowVector(
      {"ts"},
      {makeNullableFlatVector<Timestamp>(
          {Timestamp(0, 0),
           Timestamp(1'700'000'000, 500'000'000),
           std::nullopt})});
  const std::string hongKongProjection =
      "at_timezone(cast(ts as timestamp with time zone), 'Asia/Hong_Kong') "
      "AS hkt";
  auto plan =
      PlanBuilder().values({input}).project({hongKongProjection}).planNode();
  const auto hongKong = tz::getTimeZoneID("Asia/Hong_Kong");
  auto expected = makeNullableFlatVector<int64_t>(
      {pack(0, hongKong), pack(1'700'000'000'500, hongKong), std::nullopt},
      TIMESTAMP_WITH_TIME_ZONE());

  std::shared_ptr<Task> task;
  auto result = AssertQueryBuilder(plan)
                    .config("cudf.enabled", true)
                    .copyResults(pool(), task);
  facebook::velox::test::assertEqualVectors(
      makeRowVector({"hkt"}, {expected}), result);
  // The type compares instants alone, so check the zone keys as well.
  auto* actual = result->childAt(0)->as<SimpleVector<int64_t>>();
  ASSERT_NE(actual, nullptr);
  EXPECT_EQ(result->childAt(0)->type()->toString(), "TIMESTAMP WITH TIME ZONE");
  for (vector_size_t row = 0; row < 2; ++row) {
    EXPECT_EQ(expected->valueAt(row), actual->valueAt(row));
  }
  EXPECT_TRUE(wasCudfFilterProjectUsed(task));
  EXPECT_FALSE(wasDefaultFilterProjectUsed(task));
  EXPECT_EQ(toOperatorStats(task->taskStats()).count("CudfToVelox"), 1);

  AssertQueryBuilder(plan)
      .config("cudf.enabled", true)
      .config(QueryConfig::kSessionTimezone, "Asia/Kolkata")
      .copyResults(pool(), task);
  EXPECT_FALSE(wasCudfFilterProjectUsed(task));
  EXPECT_TRUE(wasDefaultFilterProjectUsed(task));
}

// count, min and max over the TIMESTAMP WITH TIME ZONE a GPU projection gives
// run on the GPU (patch 65: the packed order is the order of the instants);
// grouping by one stays on the CPU, which groups by the instant alone.
TEST_F(ToCudfSelectionTest, aggregateOverTimestampWithTimeZone) {
  auto input = makeRowVector(
      {"ts"},
      {makeNullableFlatVector<Timestamp>(
          {Timestamp(0, 0), Timestamp(0, 0), Timestamp(1, 0), std::nullopt})});
  const std::string hongKongProjection =
      "at_timezone(cast(ts as timestamp with time zone), 'Asia/Hong_Kong') "
      "AS hkt";
  const auto run = [&](const std::string& aggregate,
                       const VectorPtr& expected) {
    auto plan = PlanBuilder()
                    .values({input})
                    .project({hongKongProjection})
                    .singleAggregation({}, {aggregate})
                    .planNode();
    return AssertQueryBuilder(plan)
        .config("cudf.enabled", true)
        .assertResults(makeRowVector({expected}));
  };

  auto countTask =
      run("count(hkt)", makeFlatVector<int64_t>(std::vector<int64_t>{3}));
  EXPECT_TRUE(wasCudfFilterProjectUsed(countTask));
  EXPECT_TRUE(wasCudfAggregationUsed(countTask));

  const auto hongKong = tz::getTimeZoneID("Asia/Hong_Kong");
  auto maxTask =
      run("max(hkt)",
          makeFlatVector<int64_t>(
              std::vector<int64_t>{pack(1'000, hongKong)},
              TIMESTAMP_WITH_TIME_ZONE()));
  EXPECT_TRUE(wasCudfFilterProjectUsed(maxTask));
  EXPECT_TRUE(wasCudfAggregationUsed(maxTask));
  EXPECT_FALSE(wasDefaultHashAggregationUsed(maxTask));

  auto minTask =
      run("min(hkt)",
          makeFlatVector<int64_t>(
              std::vector<int64_t>{pack(0, hongKong)},
              TIMESTAMP_WITH_TIME_ZONE()));
  EXPECT_TRUE(wasCudfAggregationUsed(minTask));

  // Grouping by the zoned timestamp: CPU.
  auto groupPlan = PlanBuilder()
                       .values({input})
                       .project({hongKongProjection})
                       .singleAggregation({"hkt"}, {"count(1)"})
                       .planNode();
  std::shared_ptr<Task> groupTask;
  auto grouped = AssertQueryBuilder(groupPlan)
                     .config("cudf.enabled", true)
                     .copyResults(pool(), groupTask);
  EXPECT_EQ(grouped->size(), 3);
  EXPECT_FALSE(wasCudfAggregationUsed(groupTask));
  EXPECT_TRUE(wasDefaultHashAggregationUsed(groupTask));
}

// Patch 67: a device allocation that fails is retried after short waits for
// up to cudf.device_alloc_retry_max_ms. A limit no allocation can meet ends in
// the out-of-memory after that time; a limit another thread frees up in the
// meantime lets the retried allocation through.
TEST_F(ToCudfSelectionTest, deviceAllocationRetryWaitsForMemory) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto savedMaxMs = config.deviceAllocRetryMaxMs;
  config.deviceAllocRetryMaxMs = 300;
  SCOPE_EXIT {
    config.deviceAllocRetryMaxMs = savedMaxMs;
  };
  constexpr std::size_t kLimit = 8 << 20;
  // The adaptor keeps a reference to its upstream: a named one, not a
  // temporary.
  rmm::mr::cuda_memory_resource cudaMr;
  rmm::mr::limiting_resource_adaptor limited(cudaMr, kLimit);
  auto mr = cudf_velox::withDeviceAllocationRetry(limited);
  auto stream = cudf_velox::cudfGlobalStreamPool().get_stream();

  // Fills the limit; a second buffer of the same size cannot be made.
  auto first = std::make_unique<rmm::device_buffer>(kLimit - 1024, stream, mr);
  const auto start = std::chrono::steady_clock::now();
  EXPECT_THROW(rmm::device_buffer(kLimit - 1024, stream, mr), rmm::out_of_memory);
  const auto waited = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now() - start)
                          .count();
  EXPECT_GE(waited, 300) << "gave up before cudf.device_alloc_retry_max_ms";

  // Freed while the retries wait: the allocation goes through.
  std::thread releaser([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    first.reset();
  });
  rmm::device_buffer second(kLimit - 1024, stream, mr);
  releaser.join();
  EXPECT_EQ(second.size(), kLimit - 1024);
}

// Patch 69: a regexp_like pattern outside the dialect the GPU shares with Java
// (a lazy quantifier, a Unicode or POSIX class), and a date_format specifier
// the GPU does not print (%W, %e), stay on the CPU.
TEST_F(ToCudfSelectionTest, unsupportedRegexAndDateFormatStayOnTheCpu) {
  auto input = makeRowVector(
      {"s", "ts"},
      {makeFlatVector<std::string>({"abc", "aab"}),
       makeFlatVector<Timestamp>({Timestamp(0, 0), Timestamp(86'400, 0)})});
  // Patterns RE2 (the CPU) accepts but the GPU dialect declines: a lazy
  // quantifier, a Unicode class, a POSIX class.
  for (const auto* projection :
       {"regexp_like(s, 'a+?b') AS r",
        "regexp_like(s, '\\pL') AS r",
        "regexp_like(s, '[[:alpha:]]b') AS r",
        "date_format(ts, '%W %Y') AS r",
        "date_format(ts, '%Y %e') AS r"}) {
    SCOPED_TRACE(projection);
    auto plan =
        PlanBuilder().values({input}).project({projection}).planNode();
    std::shared_ptr<Task> task;
    AssertQueryBuilder(plan)
        .config("cudf.enabled", true)
        .copyResults(pool(), task);
    EXPECT_TRUE(wasDefaultFilterProjectUsed(task));
  }
}

// Patch 98-datetime: date_parse reads its text in the session time zone, so a
// session with a zone other than UTC keeps it on the CPU; date_format,
// format_datetime, date_add over a TIMESTAMP and date_diff in a calendar unit
// follow the zone under adjust_timestamp_to_session_timezone only, and a time
// unit of date_diff never does.
TEST_F(ToCudfSelectionTest, dateTimeFunctionsFollowTheSessionTimeZoneOnTheCpu) {
  auto input = makeRowVector(
      {"ts", "s"},
      {makeFlatVector<Timestamp>(
           {Timestamp(1'704'412'800, 0), Timestamp(1'704'499'200, 0)}),
       makeFlatVector<std::string>({"2024-01-05", "2024-01-06"})});
  struct Case {
    std::string projection;
    std::string sessionTimezone;
    bool adjust;
    bool gpu;
  };
  for (const auto& testCase : std::vector<Case>{
           {"date_parse(s, '%Y-%m-%d') AS r", "", false, true},
           {"date_parse(s, '%Y-%m-%d') AS r", "UTC", false, true},
           {"date_parse(s, '%Y-%m-%d') AS r", "Asia/Kolkata", false, false},
           {"date_format(ts, '%m-%d-%Y') AS r", "Asia/Kolkata", false, true},
           {"date_format(ts, '%m-%d-%Y') AS r", "Asia/Kolkata", true, false},
           {"format_datetime(ts, 'yyyy-MM-dd') AS r", "Asia/Kolkata", true, false},
           {"format_datetime(ts, 'yyyy-MM-dd') AS r", "", true, true},
           {"date_add('day', 1, ts) AS r", "Asia/Kolkata", false, true},
           {"date_add('day', 1, ts) AS r", "Asia/Kolkata", true, false},
           {"date_diff('second', ts, ts) AS r", "Asia/Kolkata", true, true},
           {"date_diff('day', ts, ts) AS r", "Asia/Kolkata", true, false},
       }) {
    SCOPED_TRACE(fmt::format(
        "{} zone '{}' adjust {}",
        testCase.projection,
        testCase.sessionTimezone,
        testCase.adjust));
    auto plan = PlanBuilder()
                    .values({input})
                    .project({testCase.projection})
                    .planNode();
    AssertQueryBuilder builder(plan);
    builder.config("cudf.enabled", true);
    if (!testCase.sessionTimezone.empty()) {
      builder.config(
          QueryConfig::kSessionTimezone, testCase.sessionTimezone);
    }
    if (testCase.adjust) {
      builder.config(QueryConfig::kAdjustTimestampToTimezone, "true");
    }
    std::shared_ptr<Task> task;
    builder.copyResults(pool(), task);
    EXPECT_EQ(wasCudfFilterProjectUsed(task), testCase.gpu);
    EXPECT_EQ(wasDefaultFilterProjectUsed(task), !testCase.gpu);
  }
}

// Patch 66: the numeric cast to VARCHAR takes plain integer types only; a
// short DECIMAL is of TypeKind::BIGINT too, and it stays on the CPU (the GPU
// would hand a DECIMAL64 column to cudf::strings::from_integers).
TEST_F(ToCudfSelectionTest, castDecimalToVarcharStaysOnTheCpu) {
  auto input = makeRowVector(
      {"d", "i"},
      {makeFlatVector<int64_t>({150, -275}, DECIMAL(10, 2)),
       makeFlatVector<int64_t>({150, -275})});
  auto plan = PlanBuilder()
                  .values({input})
                  .project({"cast(d as varchar) AS ds", "cast(i as varchar) AS is"})
                  .planNode();
  std::shared_ptr<Task> task;
  auto result = AssertQueryBuilder(plan)
                    .config("cudf.enabled", true)
                    .copyResults(pool(), task);
  auto expected = makeRowVector(
      {"ds", "is"},
      {makeFlatVector<std::string>({"1.50", "-2.75"}),
       makeFlatVector<std::string>({"150", "-275"})});
  facebook::velox::test::assertEqualVectors(expected, result);
  EXPECT_TRUE(wasDefaultFilterProjectUsed(task));
}

// Patch 65: a TIMESTAMP WITH TIME ZONE column is a payload the GPU operators
// carry: a local partition on another key and an order by run on the GPU with
// it, with no conversion to the host, and give the CPU's rows.
TEST_F(ToCudfSelectionTest, timestampWithTimeZonePayloadStaysOnTheGpu) {
  auto input = makeRowVector(
      {"k", "ts"},
      {makeFlatVector<int64_t>({3, 1, 2, 1}),
       makeNullableFlatVector<Timestamp>(
           {Timestamp(10, 0), Timestamp(0, 0), std::nullopt, Timestamp(5, 0)})});
  const std::string hongKongProjection =
      "at_timezone(cast(ts as timestamp with time zone), 'Asia/Hong_Kong') "
      "AS hkt";
  auto plan = PlanBuilder()
                  .values({input})
                  .project({"k", hongKongProjection})
                  .localPartition({"k"})
                  .orderBy({"hkt DESC NULLS LAST"}, false)
                  .planNode();
  const auto hongKong = tz::getTimeZoneID("Asia/Hong_Kong");
  auto expected = makeRowVector(
      {"k", "hkt"},
      {makeFlatVector<int64_t>({3, 1, 1, 2}),
       makeNullableFlatVector<int64_t>(
           {pack(10'000, hongKong),
            pack(5'000, hongKong),
            pack(0, hongKong),
            std::nullopt},
           TIMESTAMP_WITH_TIME_ZONE())});
  std::shared_ptr<Task> task;
  auto result = AssertQueryBuilder(plan)
                    .config("cudf.enabled", true)
                    .maxDrivers(2)
                    .copyResults(pool(), task);
  facebook::velox::test::assertEqualVectors(expected, result);
  // One conversion only: the one in front of the host sink.
  const auto stats = toOperatorStats(task->taskStats());
  EXPECT_EQ(stats.count("CudfToVelox"), 1);
  EXPECT_GT(stats.count("CudfLocalPartition"), 0);
  EXPECT_GT(stats.count("CudfOrderBy"), 0);
}

TEST_F(ToCudfSelectionTest, fallbackDoesNotInsertGpuConversion) {
  auto input = makeRowVector(
      {"k", "m"},
      {makeFlatVector<int64_t>({2, 1}),
       makeMapVector<int64_t, int64_t>({{{20, 200}}, {{10, 100}}})});
  auto plan = PlanBuilder()
                  .values({input})
                  .project({"k"})
                  .rowNumber({})
                  .orderBy({"k ASC"}, false)
                  .planNode();

  std::shared_ptr<Task> task;
  auto result = AssertQueryBuilder(plan)
                    .config("cudf.enabled", true)
                    .config(cudf_velox::CudfConfig::kCudfAllowCpuFallback, true)
                    .maxDrivers(1)
                    .copyResults(pool(), task);
  auto expected = makeRowVector(
      {"k", "row_number"},
      {makeFlatVector<int64_t>({1, 2}), makeFlatVector<int64_t>({2, 1})});
  facebook::velox::test::assertEqualVectors(expected, result);

  const auto stats = toOperatorStats(task->taskStats());
  EXPECT_EQ(stats.count("RowNumber"), 1);
  EXPECT_EQ(stats.count("OrderBy"), 1);
  EXPECT_EQ(stats.count("CudfFromVelox"), 0);
  EXPECT_EQ(stats.count("CudfOrderBy"), 0);
}

TEST_F(ToCudfSelectionTest, unsupportedTypeBeforeLocalBoundary) {
  auto input = makeRowVector(
      {"k", "m"},
      {makeFlatVector<int64_t>({2, 1}),
       makeMapVector<int64_t, int64_t>({{{20, 200}}, {{10, 100}}})});
  auto other = makeRowVector({"k"}, {makeFlatVector<int64_t>({3})});
  auto expected = makeRowVector({"k"}, {makeFlatVector<int64_t>({1, 2, 3})});

  for (bool merge : {false, true}) {
    SCOPED_TRACE(merge ? "LocalMerge" : "LocalPartition");
    auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
    std::vector<core::PlanNodePtr> sources{
        PlanBuilder(planNodeIdGenerator)
            .values({input})
            .project({"k"})
            .orderBy({"k"}, true)
            .planNode(),
        PlanBuilder(planNodeIdGenerator)
            .values({other})
            .orderBy({"k"}, true)
            .planNode()};

    PlanBuilder builder(planNodeIdGenerator);
    if (merge) {
      builder.localMerge({"k"}, sources);
    } else {
      builder.localPartition({}, sources);
    }
    auto plan = builder.orderBy({"k"}, false).planNode();

    AssertQueryBuilder(plan)
        .config("cudf.enabled", true)
        .config(cudf_velox::CudfConfig::kCudfAllowCpuFallback, true)
        .maxDrivers(2)
        .assertResults(expected);
  }
}

// CudfFromVelox converts the batches produced by the CPU operator before it,
// so it must carry that operator's output type, not the type of the GPU
// operator it feeds.
DEBUG_ONLY_TEST_F(ToCudfSelectionTest, fromVeloxUsesInputType) {
  auto input = makeRowVector(
      {"unit", "amount", "event_date"},
      {makeFlatVector<std::string>({"day", "week", "month", "year"}),
       makeFlatVector<int64_t>({1, 2, -1, 13}),
       makeFlatVector<int32_t>(
           {DATE()->toDays("2020-01-31"),
            DATE()->toDays("2020-02-29"),
            DATE()->toDays("2020-03-01"),
            DATE()->toDays("2020-12-31")},
           DATE())});

  // The project falls back to the CPU, and the aggregation runs on the GPU.
  auto plan =
      PlanBuilder()
          .values({input})
          .project({"date_add(unit, amount, event_date) AS result", "amount"})
          .singleAggregation({}, {"count(1) AS cnt", "sum(amount) AS total"})
          .planNode();

  std::vector<TypePtr> fromVeloxTypes;
  SCOPED_TESTVALUE_SET(
      "facebook::velox::cudf_velox::CudfFromVelox::doGetOutput",
      std::function<void(RowVectorPtr*)>([&](RowVectorPtr* output) {
        fromVeloxTypes.push_back((*output)->type());
      }));

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(task);

  ASSERT_TRUE(wasDefaultFilterProjectUsed(task));
  ASSERT_TRUE(wasCudfAggregationUsed(task));
  ASSERT_FALSE(fromVeloxTypes.empty());
  const auto expectedType = ROW({"result", "amount"}, {DATE(), BIGINT()});
  for (const auto& type : fromVeloxTypes) {
    EXPECT_EQ(type->toString(), expectedType->toString());
  }
}

// A join build is fed by the join's second source, so the CudfFromVelox
// before HashBuild must carry the build-side type, not the join output or the
// probe type.
DEBUG_ONLY_TEST_F(ToCudfSelectionTest, fromVeloxUsesBuildSideTypeForJoin) {
  auto probe = makeRowVector(
      {"p_key", "p_name"},
      {makeFlatVector<int64_t>({1, 2, 3, 4}),
       makeFlatVector<std::string>({"a", "b", "c", "d"})});
  auto build = makeRowVector(
      {"unit", "amount", "event_date", "b_key"},
      {makeFlatVector<std::string>({"day", "week", "month", "year"}),
       makeFlatVector<int64_t>({1, 2, -1, 13}),
       makeFlatVector<int32_t>(
           {DATE()->toDays("2020-01-31"),
            DATE()->toDays("2020-02-29"),
            DATE()->toDays("2020-03-01"),
            DATE()->toDays("2020-12-31")},
           DATE()),
       makeFlatVector<int64_t>({1, 2, 3, 4})});

  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
  auto plan =
      PlanBuilder(planNodeIdGenerator)
          .values({probe})
          .hashJoin(
              {"p_key"},
              {"b_key"},
              PlanBuilder(planNodeIdGenerator)
                  .values({build})
                  // Falls back to the CPU, so CudfFromVelox feeds HashBuild.
                  .project({"date_add(unit, amount, event_date) AS d", "b_key"})
                  .planNode(),
              "",
              {"p_name", "d"})
          .planNode();

  // The build and probe pipelines run on different threads.
  std::mutex mutex;
  std::vector<std::string> fromVeloxTypes;
  SCOPED_TESTVALUE_SET(
      "facebook::velox::cudf_velox::CudfFromVelox::doGetOutput",
      std::function<void(RowVectorPtr*)>([&](RowVectorPtr* output) {
        std::lock_guard<std::mutex> lock(mutex);
        fromVeloxTypes.push_back((*output)->type()->toString());
      }));

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(task);

  ASSERT_TRUE(wasDefaultFilterProjectUsed(task));
  ASSERT_TRUE(wasCudfHashJoinBuildUsed(task));

  const auto buildType = ROW({"d", "b_key"}, {DATE(), BIGINT()})->toString();
  const auto probeType =
      ROW({"p_key", "p_name"}, {BIGINT(), VARCHAR()})->toString();
  EXPECT_THAT(fromVeloxTypes, testing::Contains(buildType));
  EXPECT_THAT(fromVeloxTypes, testing::Contains(probeType));
  EXPECT_THAT(
      fromVeloxTypes, testing::Each(testing::AnyOf(buildType, probeType)));
}

// A zero-column CPU batch reaches the empty-table branch of CudfFromVelox,
// which must also carry the input type, not the aggregation's output type.
DEBUG_ONLY_TEST_F(ToCudfSelectionTest, fromVeloxUsesInputTypeForZeroColumns) {
  auto input = std::make_shared<RowVector>(
      pool(), ROW({}, {}), nullptr, 4, std::vector<VectorPtr>{});

  auto plan = PlanBuilder()
                  .values({input})
                  .singleAggregation({}, {"count(1) AS cnt"})
                  .planNode();

  std::vector<std::string> fromVeloxTypes;
  SCOPED_TESTVALUE_SET(
      "facebook::velox::cudf_velox::CudfFromVelox::doGetOutput",
      std::function<void(RowVectorPtr*)>([&](RowVectorPtr* output) {
        fromVeloxTypes.push_back((*output)->type()->toString());
      }));

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(task);

  ASSERT_TRUE(wasCudfAggregationUsed(task));
  ASSERT_THAT(fromVeloxTypes, testing::Not(testing::IsEmpty()));
  EXPECT_THAT(fromVeloxTypes, testing::Each(ROW({}, {})->toString()));
}

// Patch 98-datetime: date_add over a TIMESTAMP runs on the GPU in a UTC
// session (the calendar arithmetic follows the session zone only under
// adjust_timestamp_to_session_timezone, covered by
// dateTimeFunctionsFollowTheSessionTimeZoneOnTheCpu); this used to assert the
// fallback.
TEST_F(ToCudfSelectionTest, prestoDateAddTimestampRunsOnGpu) {
  auto input = makeRowVector(
      {"amount", "event_ts"},
      {makeFlatVector<int64_t>({1, 2, -1, 13}),
       makeFlatVector<Timestamp>(
           {Timestamp(1675209600, 0),
            Timestamp(1677628800, 0),
            Timestamp(1680307200, 0),
            Timestamp(1703980800, 0)},
           TIMESTAMP())});

  auto plan = PlanBuilder()
                  .values({input})
                  .project({"date_add('day', amount, event_ts) AS result"})
                  .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(task);

  ASSERT_TRUE(wasCudfFilterProjectUsed(task));
  ASSERT_FALSE(wasDefaultFilterProjectUsed(task));
}

TEST_F(ToCudfSelectionTest, prestoDateTruncTimestampAdjustTimezoneFallsBack) {
  auto input = makeRowVector(
      {"event_ts"},
      {makeFlatVector<Timestamp>(
          {Timestamp(1767314700, 0), Timestamp(1767318300, 0)}, TIMESTAMP())});

  auto plan = PlanBuilder()
                  .values({input})
                  .project({"date_trunc('hour', event_ts) AS result"})
                  .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan)
      .config("cudf.enabled", true)
      .config(QueryConfig::kSessionTimezone, "Asia/Kolkata")
      .config(QueryConfig::kAdjustTimestampToTimezone, "true")
      .countResults(task);

  ASSERT_FALSE(wasCudfFilterProjectUsed(task));
  ASSERT_TRUE(wasDefaultFilterProjectUsed(task));
}

TEST_F(ToCudfSelectionTest, prestoDateTruncSubHourAdjustTimezoneUsesCudf) {
  auto input = makeRowVector(
      {"event_ts"},
      {makeFlatVector<Timestamp>(
          {Timestamp(1767314700, 0), Timestamp(1767318300, 0)}, TIMESTAMP())});

  auto plan = PlanBuilder()
                  .values({input})
                  .project(
                      {"date_trunc('second', event_ts) AS second",
                       "date_trunc('minute', event_ts) AS minute"})
                  .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan)
      .config("cudf.enabled", true)
      .config(QueryConfig::kSessionTimezone, "Asia/Kolkata")
      .config(QueryConfig::kAdjustTimestampToTimezone, "true")
      .countResults(task);

  ASSERT_TRUE(wasCudfFilterProjectUsed(task));
  ASSERT_FALSE(wasDefaultFilterProjectUsed(task));
}

TEST_F(
    ToCudfSelectionTest,
    nestedPrestoDateTruncTimestampAdjustTimezoneFallsBack) {
  auto input = makeRowVector(
      {"event_ts"},
      {makeFlatVector<Timestamp>(
          {Timestamp(1767314700, 0), Timestamp(1767318300, 0)}, TIMESTAMP())});

  auto plan = PlanBuilder()
                  .values({input})
                  .project({"date_trunc('hour', event_ts) = "
                            "TIMESTAMP '2026-01-02 00:00:00' AS result"})
                  .planNode();

  std::shared_ptr<Task> cudfTask;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(cudfTask);
  ASSERT_TRUE(wasCudfFilterProjectUsed(cudfTask));
  ASSERT_FALSE(wasDefaultFilterProjectUsed(cudfTask));

  std::shared_ptr<Task> fallbackTask;
  AssertQueryBuilder(plan)
      .config("cudf.enabled", true)
      .config(QueryConfig::kSessionTimezone, "Asia/Kolkata")
      .config(QueryConfig::kAdjustTimestampToTimezone, "true")
      .countResults(fallbackTask);

  ASSERT_FALSE(wasCudfFilterProjectUsed(fallbackTask));
  ASSERT_TRUE(wasDefaultFilterProjectUsed(fallbackTask));
}

TEST_F(ToCudfSelectionTest, prestoDateTruncDateAdjustTimezoneUsesCudf) {
  auto input = makeRowVector(
      {"event_date"},
      {makeFlatVector<int32_t>(
          {DATE()->toDays("2026-01-02"), DATE()->toDays("2026-01-03")},
          DATE())});

  auto plan = PlanBuilder()
                  .values({input})
                  .project({"date_trunc('day', event_date) AS result"})
                  .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan)
      .config("cudf.enabled", true)
      .config(QueryConfig::kSessionTimezone, "Asia/Kolkata")
      .config(QueryConfig::kAdjustTimestampToTimezone, "true")
      .countResults(task);

  ASSERT_TRUE(wasCudfFilterProjectUsed(task));
  ASSERT_FALSE(wasDefaultFilterProjectUsed(task));
}

// A TIMESTAMP cast to VARCHAR runs on the GPU in UTC and falls back to the CPU
// when the session prints it in its own time zone or in the legacy form.
TEST_F(ToCudfSelectionTest, castTimestampToVarcharFallsBackToCpu) {
  auto input = makeRowVector(
      {"event_ts"},
      {makeFlatVector<Timestamp>({Timestamp(1'767'314'700, 0)}, TIMESTAMP())});

  auto plan = PlanBuilder()
                  .values({input})
                  .project({"cast(event_ts as varchar) AS result"})
                  .planNode();

  auto cudfTask =
      AssertQueryBuilder(plan)
          .config("cudf.enabled", true)
          .assertResults(makeRowVector(
              {makeFlatVector<std::string>({"2026-01-02 00:45:00.000"})}));
  ASSERT_TRUE(wasCudfFilterProjectUsed(cudfTask));
  ASSERT_FALSE(wasDefaultFilterProjectUsed(cudfTask));

  auto fallbackTask =
      AssertQueryBuilder(plan)
          .config("cudf.enabled", true)
          .config(QueryConfig::kSessionTimezone, "Asia/Kolkata")
          .config(QueryConfig::kAdjustTimestampToTimezone, "true")
          .assertResults(makeRowVector(
              {makeFlatVector<std::string>({"2026-01-02 06:15:00.000"})}));
  ASSERT_FALSE(wasCudfFilterProjectUsed(fallbackTask));
  ASSERT_TRUE(wasDefaultFilterProjectUsed(fallbackTask));

  auto legacyTask =
      AssertQueryBuilder(plan)
          .config("cudf.enabled", true)
          .config(QueryConfig::kLegacyCast, "true")
          .assertResults(makeRowVector(
              {makeFlatVector<std::string>({"2026-01-02T00:45:00.000"})}));
  ASSERT_FALSE(wasCudfFilterProjectUsed(legacyTask));
  ASSERT_TRUE(wasDefaultFilterProjectUsed(legacyTask));
}

TEST_F(ToCudfSelectionTest, replaceConstantSearchUsesCudf) {
  auto input = makeRowVector(
      {"s"}, {makeFlatVector<std::string>({"2021-01-31", "a-b-c", "abc"})});

  auto plan = PlanBuilder()
                  .values({input})
                  .project({"replace(s, '-', '') AS result"})
                  .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(task);

  ASSERT_TRUE(wasCudfFilterProjectUsed(task));
  ASSERT_FALSE(wasDefaultFilterProjectUsed(task));
}

TEST_F(ToCudfSelectionTest, replaceEmptySearchFallsBack) {
  // The empty-search semantics differ from cudf::strings::replace, so the empty
  // constant search is declined and evaluated on CPU.
  auto input = makeRowVector(
      {"s"}, {makeFlatVector<std::string>({"2021-01-31", "a-b-c", "abc"})});

  auto plan = PlanBuilder()
                  .values({input})
                  .project({"replace(s, '', 'x') AS result"})
                  .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(task);

  ASSERT_FALSE(wasCudfFilterProjectUsed(task));
  ASSERT_TRUE(wasDefaultFilterProjectUsed(task));
}

TEST_F(ToCudfSelectionTest, replaceColumnSearchFallsBack) {
  // A column-valued search does not match the constant-argument signature and
  // falls back to CPU.
  auto input = makeRowVector(
      {"s", "search"},
      {makeFlatVector<std::string>({"a-b-c", "abc", "x-y"}),
       makeFlatVector<std::string>({"-", "b", "y"})});

  auto plan = PlanBuilder()
                  .values({input})
                  .project({"replace(s, search, '') AS result"})
                  .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(task);

  ASSERT_FALSE(wasCudfFilterProjectUsed(task));
  ASSERT_TRUE(wasDefaultFilterProjectUsed(task));
}

TEST_F(ToCudfSelectionTest, replaceNullSearchUsesCudf) {
  // A null constant search is offloaded (not declined), so ReplaceFunction's
  // all-null branch runs on the GPU rather than the call being folded to a null
  // constant upstream. Guards that the hand-written null path is actually live.
  auto input = makeRowVector(
      {"s"}, {makeFlatVector<std::string>({"2021-01-31", "a-b-c", "abc"})});

  auto plan = PlanBuilder()
                  .values({input})
                  .project({"replace(s, CAST(NULL AS VARCHAR), 'x') AS result"})
                  .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(task);

  ASSERT_TRUE(wasCudfFilterProjectUsed(task));
  ASSERT_FALSE(wasDefaultFilterProjectUsed(task));
}

// Test supported aggregation should use CUDF
TEST_F(ToCudfSelectionTest, supportedAggregationUsesCudf) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .aggregation(
                      {"c0"},
                      {"sum(c1)", "count(c2)", "min(c3)", "max(c4)", "avg(c5)"},
                      {},
                      core::AggregationNode::Step::kSingle,
                      false)
                  .planNode();

  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config("cudf.enabled", true)
          .plan(plan)
          .assertResults(
              "SELECT c0, sum(c1), count(c2), min(c3), max(c4), avg(c5) FROM tmp GROUP BY c0");

  ASSERT_TRUE(wasCudfAggregationUsed(task));
  ASSERT_FALSE(wasDefaultHashAggregationUsed(task));
}

// Test unsupported aggregation should fall back to CPU
TEST_F(ToCudfSelectionTest, unsupportedAggregationFallsBack) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .aggregation(
                      {"c0"},
                      {"stddev(c1)", "variance(c2)"},
                      {},
                      core::AggregationNode::Step::kSingle,
                      false)
                  .planNode();

  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config("cudf.enabled", true)
          .plan(plan)
          .assertResults(
              "SELECT c0, stddev(c1), variance(c2) FROM tmp GROUP BY c0");

  ASSERT_FALSE(wasCudfAggregationUsed(task));
  ASSERT_TRUE(wasDefaultHashAggregationUsed(task));
}

// A plain array_agg runs on the GPU, which keeps each group's rows in arrival
// order; one with ORDER BY falls back to the CPU, which sorts each group.
TEST_F(ToCudfSelectionTest, arrayAggOrderByFallsBack) {
  auto data = makeRowVector(
      {"k", "v", "position"},
      {
          makeFlatVector<int64_t>({1, 2, 1, 2}),
          makeFlatVector<int64_t>({30, 20, 10, 40}),
          makeFlatVector<int64_t>({0, 1, 2, 3}),
      });
  createDuckDbTable({data});

  auto run = [&](const std::string& aggregate, const std::string& sql) {
    auto plan = PlanBuilder()
                    .values({data})
                    .singleAggregation({"k"}, {aggregate})
                    .planNode();
    return AssertQueryBuilder(duckDbQueryRunner_)
        .config("cudf.enabled", true)
        .plan(plan)
        .assertResults(sql);
  };

  auto gpuTask =
      run("array_agg(v)",
          "SELECT k, array_agg(v ORDER BY position) FROM tmp GROUP BY k");
  ASSERT_TRUE(wasCudfAggregationUsed(gpuTask));
  ASSERT_FALSE(wasDefaultHashAggregationUsed(gpuTask));

  auto cpuTask =
      run("array_agg(v ORDER BY v DESC)",
          "SELECT k, array_agg(v ORDER BY v DESC) FROM tmp GROUP BY k");
  ASSERT_FALSE(wasCudfAggregationUsed(cpuTask));
  ASSERT_TRUE(wasDefaultHashAggregationUsed(cpuTask));
}

// array_agg over an element type cuDF cannot hold, a MAP or a type with a
// custom comparison, runs on the CPU.
TEST_F(ToCudfSelectionTest, arrayAggUnsupportedElementTypeFallsBack) {
  auto keys = makeFlatVector<int64_t>({1, 2});
  const std::vector<std::pair<std::string, VectorPtr>> columns{
      {"m", makeMapVectorFromJson<int64_t, int64_t>({"{1: 10}", "{2: 20}"})},
      {"tz",
       makeFlatVector<int64_t>(
           {pack(0, 0), pack(1, 0)}, TIMESTAMP_WITH_TIME_ZONE())},
  };
  for (const auto& [name, column] : columns) {
    SCOPED_TRACE(name);
    auto plan = PlanBuilder()
                    .values({makeRowVector({"k", name}, {keys, column})})
                    .singleAggregation({"k"}, {"array_agg(" + name + ")"})
                    .planNode();
    // Each key has one row, so its array holds that row's value.
    auto expected =
        makeRowVector({"k", "a0"}, {keys, makeArrayVector({0, 1}, column)});
    auto task = AssertQueryBuilder(plan)
                    .config("cudf.enabled", true)
                    .assertResults(expected);
    ASSERT_FALSE(wasCudfAggregationUsed(task));
    ASSERT_TRUE(wasDefaultHashAggregationUsed(task));
  }
}

// Test mixed supported/unsupported should fall back
TEST_F(ToCudfSelectionTest, mixedSupportFallsBack) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .aggregation(
                      {"c0"},
                      {"sum(c1)", "variance(c2)"},
                      {},
                      core::AggregationNode::Step::kSingle,
                      false)
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config("cudf.enabled", true)
                  .plan(plan)
                  .assertResults(
                      "SELECT c0, sum(c1), variance(c2) FROM tmp GROUP BY c0");

  ASSERT_FALSE(wasCudfAggregationUsed(task));
  ASSERT_TRUE(wasDefaultHashAggregationUsed(task));
}

// Test supported global aggregation should use CUDF
TEST_F(ToCudfSelectionTest, supportedGlobalAggregationUsesCudf) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .aggregation(
                      {},
                      {"sum(c1)", "count(c2)", "max(c3)"},
                      {},
                      core::AggregationNode::Step::kSingle,
                      false)
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config("cudf.enabled", true)
                  .plan(plan)
                  .assertResults("SELECT sum(c1), count(c2), max(c3) FROM tmp");

  ASSERT_TRUE(wasCudfAggregationUsed(task));
  ASSERT_FALSE(wasDefaultHashAggregationUsed(task));
}

// Test unsupported global aggregation should fall back
TEST_F(ToCudfSelectionTest, unsupportedGlobalAggregationFallsBack) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .aggregation(
                      {},
                      {"stddev(c1)"},
                      {},
                      core::AggregationNode::Step::kSingle,
                      false)
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config("cudf.enabled", true)
                  .plan(plan)
                  .assertResults("SELECT stddev(c1) FROM tmp");

  ASSERT_FALSE(wasCudfAggregationUsed(task));
  ASSERT_TRUE(wasDefaultHashAggregationUsed(task));
}

// Test supported grouping key expressions should use CUDF
TEST_F(ToCudfSelectionTest, supportedGroupingKeyExpressionsUsesCudf) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project(
                      {"c0",
                       "c1",
                       "c2",
                       "c3",
                       "c4",
                       "c5",
                       "c6",
                       "c0 + c1 as key1",
                       "length(c6) as key2"})
                  .aggregation(
                      {"key1", "key2"},
                      {"sum(c2)"},
                      {},
                      core::AggregationNode::Step::kSingle,
                      false)
                  .planNode();

  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config("cudf.enabled", true)
          .plan(plan)
          .assertResults(
              "SELECT c0 + c1, length(c6), sum(c2) FROM tmp GROUP BY c0 + c1, length(c6)");

  ASSERT_TRUE(wasCudfAggregationUsed(task));
  ASSERT_FALSE(wasDefaultHashAggregationUsed(task));
}

// Test unsupported aggregation functions should fall back
TEST_F(ToCudfSelectionTest, unsupportedAggregationFunctionsFallsBack) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .aggregation(
                      {"c0"},
                      {"sum(c1)", "variance(c2)"},
                      {},
                      core::AggregationNode::Step::kSingle,
                      false)
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config("cudf.enabled", true)
                  .plan(plan)
                  .assertResults(
                      "SELECT c0, sum(c1), variance(c2) FROM tmp GROUP BY c0");

  ASSERT_FALSE(wasCudfAggregationUsed(task));
  ASSERT_TRUE(wasDefaultHashAggregationUsed(task));
}

// Test complex grouping key expressions should fall back
TEST_F(ToCudfSelectionTest, complexGroupingKeyExpressionsFallsBack) {
  // Use a deterministic input vector.
  // Input: c0=[1,2,1,2], c2=[100,200,300,400]
  // After grouping by to_big_endian_64(c0):
  // - Group 1 (c0=1): sum(c2) = 100 + 300 = 400
  // - Group 2 (c0=2): sum(c2) = 200 + 400 = 600
  auto input = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 1, 2}), // c0
      makeFlatVector<int16_t>({10, 20, 30, 40}), // c1
      makeFlatVector<int32_t>({100, 200, 300, 400}), // c2
  });

  auto plan =
      PlanBuilder()
          .values({input})
          .project({"c0", "c1", "c2", "to_big_endian_64(c0) AS complex_key"})
          .aggregation(
              {"complex_key"},
              {"sum(c2)"},
              {},
              core::AggregationNode::Step::kSingle,
              false)
          .planNode();

  std::shared_ptr<Task> task;
  AssertQueryBuilder(plan).config("cudf.enabled", true).countResults(task);

  ASSERT_FALSE(wasCudfAggregationUsed(task));
  ASSERT_TRUE(wasDefaultHashAggregationUsed(task));
}

// Test supported aggregation input expressions should use CUDF
TEST_F(ToCudfSelectionTest, supportedAggregationInputExpressionsUsesCudf) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .aggregation(
                      {"c0"},
                      {"sum(c1)", "max(c2)"},
                      {},
                      core::AggregationNode::Step::kSingle,
                      false)
                  .planNode();

  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config("cudf.enabled", true)
          .plan(plan)
          .assertResults("SELECT c0, sum(c1), max(c2) FROM tmp GROUP BY c0");

  ASSERT_TRUE(wasCudfAggregationUsed(task));
  ASSERT_FALSE(wasDefaultHashAggregationUsed(task));
}

// Test unsupported aggregation input expressions should fall back
TEST_F(ToCudfSelectionTest, unsupportedAggregationInputExpressionsFallsBack) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .aggregation(
                      {"c0"},
                      {"sum(c1)", "variance(c2)"},
                      {},
                      core::AggregationNode::Step::kSingle,
                      false)
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config("cudf.enabled", true)
                  .plan(plan)
                  .assertResults(
                      "SELECT c0, sum(c1), variance(c2) FROM tmp GROUP BY c0");

  ASSERT_FALSE(wasCudfAggregationUsed(task));
  ASSERT_TRUE(wasDefaultHashAggregationUsed(task));
}

// Non-count constant aggregates are not supported by cuDF aggregation.
TEST_F(ToCudfSelectionTest, nonCountConstantAggregationFallsBack) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto plan =
      PlanBuilder()
          .values(vectors)
          .aggregation(
              {}, {"sum(1)"}, {}, core::AggregationNode::Step::kSingle, false)
          .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config("cudf.enabled", true)
                  .plan(plan)
                  .assertResults("SELECT sum(1) FROM tmp");

  ASSERT_FALSE(wasCudfAggregationUsed(task));
  ASSERT_TRUE(wasDefaultHashAggregationUsed(task));
}

// Test zero-column count(*) should stay on GPU.
TEST_F(ToCudfSelectionTest, zeroColumnCountStarUsesCudf) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3, 4}),
  });
  createDuckDbTable({data});

  auto plan =
      PlanBuilder()
          .values({data})
          .filter("c0 > 0")
          .project({})
          .aggregation(
              {}, {"count(*)"}, {}, core::AggregationNode::Step::kSingle, false)
          .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config("cudf.enabled", true)
                  .plan(plan)
                  .assertResults("SELECT count(*) FROM tmp WHERE c0 > 0");

  ASSERT_TRUE(wasCudfAggregationUsed(task));
  ASSERT_FALSE(wasDefaultHashAggregationUsed(task));
}

// Test zero-column count(constant) should use cudf GPU.
TEST_F(ToCudfSelectionTest, zeroColumnCountConstantUsesGpu) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3, 4}),
  });
  createDuckDbTable({data});

  auto plan =
      PlanBuilder()
          .values({data})
          .filter("c0 > 0")
          .project({})
          .aggregation(
              {}, {"count(1)"}, {}, core::AggregationNode::Step::kSingle, false)
          .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config("cudf.enabled", true)
                  .plan(plan)
                  .assertResults("SELECT count(1) FROM tmp WHERE c0 > 0");

  ASSERT_TRUE(wasCudfAggregationUsed(task));
  ASSERT_FALSE(wasDefaultHashAggregationUsed(task));
}

// Constant projections over a zero-column input run on the GPU, which fills
// them to the row count of each batch.
TEST_F(ToCudfSelectionTest, zeroColumnConstantProjectionsUseCudf) {
  auto data = makeRowVector({makeFlatVector<int64_t>({1, 2, 3, 4})});
  createDuckDbTable({data});

  auto plan = PlanBuilder()
                  .values({data})
                  .filter("c0 > 1")
                  .project({})
                  .project({"'x' AS s", "7 AS n"})
                  .singleAggregation({"s", "n"}, {"count(1)"})
                  .planNode();

  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config("cudf.enabled", true)
          .plan(plan)
          .assertResults("SELECT 'x', 7, count(1) FROM tmp WHERE c0 > 1");

  ASSERT_TRUE(wasCudfFilterProjectUsed(task));
  ASSERT_FALSE(wasDefaultFilterProjectUsed(task));
}

// Patch 98-operators: a filter over a zero-column input has no column to
// evaluate against; it runs on the GPU when it folds to a constant, which
// keeps or drops every row, fused with a projection or on its own. One that
// does not fold (random() is not deterministic) stays on the CPU.
TEST_F(ToCudfSelectionTest, zeroColumnFilterFoldsOrFallsBack) {
  auto data = makeRowVector({makeFlatVector<int64_t>({1, 2, 3, 4})});
  createDuckDbTable({data});

  auto fusedPlan = PlanBuilder()
                       .values({data})
                       .project({})
                       .filter("1 < 2")
                       .project({"'x' AS s"})
                       .singleAggregation({"s"}, {"count(1)"})
                       .planNode();
  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config("cudf.enabled", true)
                  .plan(fusedPlan)
                  .assertResults("SELECT 'x', count(1) FROM tmp");
  ASSERT_TRUE(wasCudfFilterProjectUsed(task));
  ASSERT_FALSE(wasDefaultFilterProjectUsed(task));

  auto filterOnlyPlan = PlanBuilder()
                            .values({data})
                            .project({})
                            .filter("1 < 2")
                            .singleAggregation({}, {"count(1)"})
                            .planNode();
  task = AssertQueryBuilder(duckDbQueryRunner_)
             .config("cudf.enabled", true)
             .plan(filterOnlyPlan)
             .assertResults("SELECT count(1) FROM tmp");
  ASSERT_TRUE(wasCudfFilterProjectUsed(task));
  ASSERT_FALSE(wasDefaultFilterProjectUsed(task));

  auto droppingPlan = PlanBuilder()
                          .values({data})
                          .project({})
                          .filter("1 > 2")
                          .singleAggregation({}, {"count(1)"})
                          .planNode();
  task = AssertQueryBuilder(duckDbQueryRunner_)
             .config("cudf.enabled", true)
             .plan(droppingPlan)
             .assertResults("SELECT count(1) FROM tmp WHERE 1 > 2");
  ASSERT_TRUE(wasCudfFilterProjectUsed(task));
  ASSERT_FALSE(wasDefaultFilterProjectUsed(task));

  auto randomPlan = PlanBuilder()
                        .values({data})
                        .project({})
                        .filter("random() < 2.0")
                        .singleAggregation({}, {"count(1)"})
                        .planNode();
  task = AssertQueryBuilder(duckDbQueryRunner_)
             .config("cudf.enabled", true)
             .plan(randomPlan)
             .assertResults("SELECT count(1) FROM tmp");
  ASSERT_TRUE(wasDefaultFilterProjectUsed(task));
}

// Patch 98-operators: a projection over a zero-column input runs on the GPU
// when it folds to a constant, as every deterministic expression over no
// column does (before, only a plain constant in the plan did); one that does
// not fold stays on the CPU.
TEST_F(ToCudfSelectionTest, zeroColumnFoldedProjectionUsesCudf) {
  auto data = makeRowVector({makeFlatVector<int64_t>({1, 2, 3, 4})});
  createDuckDbTable({data});

  auto plan =
      PlanBuilder()
          .values({data})
          .project({})
          .project(
              {"1 + 2 AS n", "cardinality(array_constructor(1, 2)) AS c"})
          .singleAggregation({"n", "c"}, {"count(1)"})
          .planNode();
  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config("cudf.enabled", true)
                  .plan(plan)
                  .assertResults("SELECT 3, 2, count(1) FROM tmp");
  ASSERT_TRUE(wasCudfFilterProjectUsed(task));
  ASSERT_FALSE(wasDefaultFilterProjectUsed(task));

  auto randomPlan = PlanBuilder()
                        .values({data})
                        .project({})
                        .project({"random() AS r"})
                        .singleAggregation({}, {"count(1)"})
                        .planNode();
  task = AssertQueryBuilder(duckDbQueryRunner_)
             .config("cudf.enabled", true)
             .plan(randomPlan)
             .assertResults("SELECT count(1) FROM tmp");
  ASSERT_TRUE(wasDefaultFilterProjectUsed(task));
}

// Patch 98-operators: a CAST from VARCHAR in one conjunct of a filter's AND
// runs on the GPU beside another conjunct: CudfFilterProject evaluates the
// conjuncts one by one on the rows the others keep when the whole filter
// raises (patch 91), as the CPU's AND masks a conjunct's error; the string
// that spells no number sits in a row the other conjunct drops. The same AND
// as a projection, which has no such retry, stays on the CPU.
TEST_F(ToCudfSelectionTest, castBesideConjunctInFilterUsesCudf) {
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeFlatVector<int64_t>({1, 2, 3, 4, 5}),
       makeNullableFlatVector<std::string>({"x", "5", "7", "5", std::nullopt})});
  createDuckDbTable({data});

  auto filterPlan = PlanBuilder()
                        .values({data})
                        .filter("c0 > 1 AND cast(c1 as bigint) = 5")
                        .project({"c0"})
                        .planNode();
  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config("cudf.enabled", true)
                  .plan(filterPlan)
                  .assertResults(
                      "SELECT c0 FROM tmp WHERE c0 > 1 AND TRY_CAST(c1 AS BIGINT) = 5");
  ASSERT_TRUE(wasCudfFilterProjectUsed(task));
  ASSERT_FALSE(wasDefaultFilterProjectUsed(task));

  auto projectPlan =
      PlanBuilder()
          .values({data})
          .project({"c0", "c0 > 1 AND cast(c1 as bigint) = 5 AS b"})
          .planNode();
  task = AssertQueryBuilder(duckDbQueryRunner_)
             .config("cudf.enabled", true)
             .plan(projectPlan)
             .assertResults(
                 "SELECT c0, c0 > 1 AND TRY_CAST(c1 AS BIGINT) = 5 FROM tmp");
  ASSERT_TRUE(wasDefaultFilterProjectUsed(task));
}

// Count-only aggregation plans (single and partial/final) should use
// CudfAggregation.
TEST_F(ToCudfSelectionTest, countAggregatesOnlyUsesCudf) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto assertCountUsesCudf = [this](
                                 const core::PlanNodePtr& plan,
                                 const std::string& duckSql,
                                 const char* caseLabel) {
    SCOPED_TRACE(caseLabel);
    auto task = AssertQueryBuilder(duckDbQueryRunner_)
                    .config("cudf.enabled", true)
                    .plan(plan)
                    .assertResults(duckSql);
    ASSERT_TRUE(wasCudfAggregationUsed(task));
    ASSERT_FALSE(wasDefaultHashAggregationUsed(task));
  };

  assertCountUsesCudf(
      PlanBuilder()
          .values(vectors)
          .aggregation(
              {}, {"count(*)"}, {}, core::AggregationNode::Step::kSingle, false)
          .planNode(),
      "SELECT count(*) FROM tmp",
      "global count(*) kSingle");

  assertCountUsesCudf(
      PlanBuilder()
          .values(vectors)
          .aggregation(
              {},
              {"count(c0)"},
              {},
              core::AggregationNode::Step::kSingle,
              false)
          .planNode(),
      "SELECT count(c0) FROM tmp",
      "global count(c0) kSingle");

  assertCountUsesCudf(
      PlanBuilder()
          .values(vectors)
          .aggregation(
              {"c0"},
              {"count(c2)"},
              {},
              core::AggregationNode::Step::kSingle,
              false)
          .planNode(),
      "SELECT c0, count(c2) FROM tmp GROUP BY c0",
      "group by c0, count(c2) kSingle");

  assertCountUsesCudf(
      PlanBuilder()
          .values(vectors)
          .partialAggregation({}, {"count(*)"})
          .finalAggregation()
          .planNode(),
      "SELECT count(*) FROM tmp",
      "global count(*) partial+final");

  assertCountUsesCudf(
      PlanBuilder()
          .values(vectors)
          .partialAggregation({"c0"}, {"count(c2)"})
          .finalAggregation()
          .planNode(),
      "SELECT c0, count(c2) FROM tmp GROUP BY c0",
      "group by c0, count(c2) partial+final");

  assertCountUsesCudf(
      PlanBuilder()
          .values(vectors)
          .partialAggregation({"c0"}, {"count(*)"})
          .finalAggregation()
          .planNode(),
      "SELECT c0, count(*) FROM tmp GROUP BY c0",
      "group by c0, count(*) partial+final");
}

// Test count(NULL) runs on cudf GPU (returns 0).
TEST_F(ToCudfSelectionTest, countNullAggregationUsesGpu) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .aggregation(
                      {},
                      {"count(null)"},
                      {},
                      core::AggregationNode::Step::kSingle,
                      false)
                  .planNode();

  auto task = AssertQueryBuilder(duckDbQueryRunner_)
                  .config("cudf.enabled", true)
                  .plan(plan)
                  .assertResults("SELECT count(NULL) FROM tmp");

  ASSERT_TRUE(wasCudfAggregationUsed(task));
  ASSERT_FALSE(wasDefaultHashAggregationUsed(task));
}

// Test CUDF disabled should always use regular aggregation
TEST_F(ToCudfSelectionTest, cudfDisabledUsesRegularAggregation) {
  auto vectors = makeVectors(rowType_, 10, 100);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .aggregation(
                      {"c0"},
                      {"sum(c1)", "count(c2)"},
                      {},
                      core::AggregationNode::Step::kSingle,
                      false)
                  .planNode();

  auto task =
      AssertQueryBuilder(duckDbQueryRunner_)
          .config("cudf.enabled", false)
          .plan(plan)
          .assertResults("SELECT c0, sum(c1), count(c2) FROM tmp GROUP BY c0");

  ASSERT_FALSE(wasCudfAggregationUsed(task));
  ASSERT_TRUE(wasDefaultHashAggregationUsed(task));
}

// Patch 69b: the Presto server fills the cuDF function registry before it
// registers its custom types (TIMESTAMP WITH TIME ZONE among them), and
// FunctionSignatureBuilder::build() throws for a type name it does not find:
// two from_unixtime signatures returning that type aborted every worker at
// start on 2026-11-07. A function over a custom type registers without
// signatures and checks the types in canEvaluate() instead (at_timezone, the
// zoned comparisons, from_unixtime).
TEST_F(ToCudfSelectionTest, prestoRegistrySignaturesNameNoCustomTypes) {
  const auto customTypes = getCustomTypeNames();
  ASSERT_GT(customTypes.count("TIMESTAMP WITH TIME ZONE"), 0);
  const auto upper = [](std::string name) {
    for (auto& c : name) {
      c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    return name;
  };
  std::function<void(const exec::TypeSignature&, const std::string&)> check;
  check = [&](const exec::TypeSignature& type, const std::string& function) {
    EXPECT_EQ(customTypes.count(upper(type.baseName())), 0)
        << function << " registers a signature naming the custom type "
        << type.baseName()
        << ": the Presto server fills the registry before its custom types "
           "exist. Leave the signature out and check the types in "
           "canEvaluate().";
    for (const auto& parameter : type.parameters()) {
      check(parameter, function);
    }
  };
  size_t signatures = 0;
  for (const auto& [name, specs] : cudf_velox::cudfFunctionRegistry()) {
    for (const auto& spec : specs) {
      for (const auto& signature : spec.signatures) {
        ++signatures;
        check(signature->returnType(), name);
        for (const auto& argument : signature->argumentTypes()) {
          check(argument, name);
        }
      }
    }
  }
  EXPECT_GT(signatures, 0);
}

// Patch 76: the memory checks read a snapshot at most 20 ms old instead of
// asking the driver on every call (the DISTINCT asked per input batch and the
// scans per chunk, from hundreds of threads at once), and tests can force the
// answer.
TEST_F(ToCudfSelectionTest, deviceMemoryLowIsCheapAndOverridable) {
  cudf_velox::refreshDeviceMemorySnapshot();
  const auto start = std::chrono::steady_clock::now();
  int lowCount = 0;
  for (int i = 0; i < 20'000; ++i) {
    lowCount += cudf_velox::deviceMemoryLow(0.5) ? 1 : 0;
  }
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - start)
                      .count();
  EXPECT_LT(ms, 300) << "20,000 checks took " << ms << " ms";
  EXPECT_TRUE(lowCount == 0 || lowCount == 20'000) << lowCount;
  EXPECT_GT(cudf_velox::availableDeviceMemoryBytes(), 0);
  // Nothing is low at a fraction of 0 and everything at a fraction above 1.
  EXPECT_FALSE(cudf_velox::deviceMemoryLow(0.0));
  EXPECT_TRUE(cudf_velox::deviceMemoryLow(1.5));

  cudf_velox::setDeviceMemoryLowForTesting(true);
  EXPECT_TRUE(cudf_velox::deviceMemoryLow(0.0));
  cudf_velox::setDeviceMemoryLowForTesting(false);
  EXPECT_FALSE(cudf_velox::deviceMemoryLow(1.5));
  cudf_velox::setDeviceMemoryLowForTesting(std::nullopt);
  EXPECT_TRUE(cudf_velox::deviceMemoryLow(1.5));
}

// Patch 170: the idle limit applies while the number of running queries is
// at most the threshold and is used as given; 0 switches it off.
TEST_F(ToCudfSelectionTest, loadAwareDriverLimit) {
  using cudf_velox::loadAwareDriverLimit;
  // Off: the normal limit whatever the load, "no limit" (0) included.
  EXPECT_EQ(loadAwareDriverLimit(8, 0, 1, 0), 8);
  EXPECT_EQ(loadAwareDriverLimit(8, 0, 1, 1), 8);
  EXPECT_EQ(loadAwareDriverLimit(8, 0, 1, 5), 8);
  EXPECT_EQ(loadAwareDriverLimit(0, 0, 1, 1), 0);
  // Idle: the query of the task being planned is the only one, or no task is
  // listed yet.
  EXPECT_EQ(loadAwareDriverLimit(8, 16, 1, 1), 16);
  EXPECT_EQ(loadAwareDriverLimit(8, 16, 1, 0), 16);
  EXPECT_EQ(loadAwareDriverLimit(0, 16, 1, 1), 16);
  // Busy: another query has a running task.
  EXPECT_EQ(loadAwareDriverLimit(8, 16, 1, 2), 8);
  EXPECT_EQ(loadAwareDriverLimit(8, 16, 1, 9), 8);
  EXPECT_EQ(loadAwareDriverLimit(0, 16, 1, 2), 0);
  // A threshold above 1.
  EXPECT_EQ(loadAwareDriverLimit(8, 16, 3, 3), 16);
  EXPECT_EQ(loadAwareDriverLimit(8, 16, 3, 4), 8);
  // An idle limit below the normal one.
  EXPECT_EQ(loadAwareDriverLimit(8, 4, 1, 1), 4);
  EXPECT_EQ(loadAwareDriverLimit(8, 4, 1, 2), 8);
}

// Patch 170: a task counts from its creation, the tasks of one query count
// once, and a task that has ended does not count while it still exists.
TEST_F(ToCudfSelectionTest, numRunningQueries) {
  ASSERT_EQ(Task::numRunningQueries(), 0);
  auto first = createUnstartedTask("q1.0", "q1");
  EXPECT_EQ(Task::numRunningQueries(), 1);
  auto second = createUnstartedTask("q1.1", "q1");
  EXPECT_EQ(Task::numRunningQueries(), 1);
  auto third = createUnstartedTask("q2.0", "q2");
  EXPECT_EQ(Task::numRunningQueries(), 2);

  third->requestCancel();
  ASSERT_EQ(Task::numRunningTasks(), 3);
  EXPECT_EQ(Task::numRunningQueries(), 1);
  first->requestAbort();
  EXPECT_EQ(Task::numRunningQueries(), 1);
  second.reset();
  EXPECT_EQ(Task::numRunningQueries(), 0);
}

// Patch 170: with cudf.max_drivers_per_pipeline_idle set, a task planned
// while no other query has a running task gets that limit for its pipeline
// and a task planned while another query has one gets
// cudf.max_drivers_per_pipeline.
TEST_F(ToCudfSelectionTest, loadAwareDriverLimitFollowsRunningQueries) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto savedLimit = config.maxDriversPerPipeline;
  const auto savedIdleLimit = config.maxDriversPerPipelineIdle;
  const auto savedIdleQueries = config.maxDriversIdleQueries;
  SCOPE_EXIT {
    config.maxDriversPerPipeline = savedLimit;
    config.maxDriversPerPipelineIdle = savedIdleLimit;
    config.maxDriversIdleQueries = savedIdleQueries;
  };
  config.maxDriversPerPipeline = 2;
  config.maxDriversPerPipelineIdle = 0;
  config.maxDriversIdleQueries = 1;

  const auto data = makeRowVector({makeFlatVector<int64_t>({1, 2, 3})});
  const auto plan = PlanBuilder()
                        .values({data}, /*parallelizable=*/true)
                        .project({"c0 + 1"})
                        .planNode();
  // The tasks that ran 'plan'. They have ended and still exist: none of them
  // may count as running.
  std::vector<std::shared_ptr<Task>> endedTasks;
  // Runs 'plan', which has one pipeline, in a task of a query of its own
  // that may use up to 8 drivers, and returns the drivers of the task.
  const auto numDrivers = [&]() {
    std::shared_ptr<Task> task;
    AssertQueryBuilder(plan).maxDrivers(8).copyResults(pool(), task);
    endedTasks.push_back(task);
    return static_cast<int32_t>(task->numTotalDrivers());
  };

  // Off: the normal limit.
  EXPECT_EQ(numDrivers(), 2);

  // On, and no other query runs.
  config.maxDriversPerPipelineIdle = 5;
  EXPECT_EQ(numDrivers(), 5);

  // The limit chosen for 'plan' on this thread does not reach a node of
  // another plan, for which no task was planned.
  const auto otherPlan = PlanBuilder()
                             .values({data}, /*parallelizable=*/true)
                             .project({"c0 + 2"})
                             .planNode();
  EXPECT_EQ(exec::Operator::maxDrivers(otherPlan).value_or(0), 2);

  // Another query has a running task.
  auto other = createUnstartedTask("other.0", "other");
  EXPECT_EQ(numDrivers(), 2);

  // Two running queries still count as idle.
  config.maxDriversIdleQueries = 2;
  EXPECT_EQ(numDrivers(), 5);
  config.maxDriversIdleQueries = 1;
  EXPECT_EQ(numDrivers(), 2);

  // The other query's task has ended and still exists.
  other->requestCancel();
  EXPECT_EQ(numDrivers(), 5);

  // An idle limit below the normal one is used as given.
  config.maxDriversPerPipeline = 4;
  config.maxDriversPerPipelineIdle = 3;
  EXPECT_EQ(numDrivers(), 3);

  // The limit of the task itself still applies.
  config.maxDriversPerPipelineIdle = 16;
  EXPECT_EQ(numDrivers(), 8);
}

// Patch 72: Presto spells a named tuple as CAST(ROW(a, b) AS ROW(x T, y T))
// and reads its fields with dereferences; CastFunction takes no ROW, so such
// expressions (29 of 500 sampled telemetry queries, 202k production runs)
// kept their FilterProjects and Hive remaining filters on the CPU.
// simplifyForCudf() casts the fields instead, reads a field of a row
// constructor as the field itself, and drops a cast to the input's own type.
TEST_F(ToCudfSelectionTest, simplifyForCudfRewritesRowConstructorCasts) {
  auto c0 = std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
  auto c1 = std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c1");
  auto c2 = std::make_shared<core::FieldAccessTypedExpr>(INTEGER(), "c2");
  // CAST(c1 AS VARCHAR): Presto's varchar(n) to varchar.
  auto c1AsVarchar = std::make_shared<core::CastTypedExpr>(VARCHAR(), c1, false);
  auto rowConstructor = std::make_shared<core::CallTypedExpr>(
      ROW({VARCHAR(), VARCHAR(), INTEGER()}),
      std::vector<core::TypedExprPtr>{c0, c1AsVarchar, c2},
      "row_constructor");
  const auto rowType =
      ROW({"triage_status", "assignee", "n"}, {VARCHAR(), VARCHAR(), BIGINT()});
  auto cast = std::make_shared<core::CastTypedExpr>(rowType, rowConstructor, false);
  auto field0 = std::make_shared<core::DereferenceTypedExpr>(VARCHAR(), cast, 0);
  auto field2 = std::make_shared<core::DereferenceTypedExpr>(BIGINT(), cast, 2);

  const auto simplifiedCast = cudf_velox::simplifyForCudf(cast);
  ASSERT_TRUE(simplifiedCast->isCallKind());
  EXPECT_EQ(
      simplifiedCast->asUnchecked<core::CallTypedExpr>()->name(),
      "row_constructor");
  EXPECT_TRUE(simplifiedCast->type()->equivalent(*rowType));
  ASSERT_EQ(simplifiedCast->inputs().size(), 3);
  EXPECT_EQ(simplifiedCast->inputs()[0], c0);
  EXPECT_EQ(simplifiedCast->inputs()[1], c1) << "the VARCHAR to VARCHAR cast";
  ASSERT_TRUE(simplifiedCast->inputs()[2]->isCastKind());
  EXPECT_TRUE(simplifiedCast->inputs()[2]->type()->isBigint());
  EXPECT_EQ(simplifiedCast->inputs()[2]->inputs()[0], c2);

  EXPECT_EQ(cudf_velox::simplifyForCudf(field0), c0);
  const auto simplifiedField2 = cudf_velox::simplifyForCudf(field2);
  ASSERT_TRUE(simplifiedField2->isCastKind());
  EXPECT_EQ(simplifiedField2->inputs()[0], c2);

  // A comparison over the field: the rewrite reaches into the tree.
  auto kpi = std::make_shared<core::ConstantTypedExpr>(VARCHAR(), variant("kpi"));
  auto eq = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(), std::vector<core::TypedExprPtr>{field0, kpi}, "eq");
  const auto simplifiedEq = cudf_velox::simplifyForCudf(eq);
  // A VARCHAR constant prints without quotes.
  EXPECT_EQ(simplifiedEq->toString(), "eq(\"c0\",kpi)");

  // Nothing to do: the same expression comes back.
  EXPECT_EQ(cudf_velox::simplifyForCudf(c0), c0);

  // Patch 75: a constant the simplification exposes is folded afterwards, so
  // that the eligibility checks and the compile see the same tree:
  // json_extract_scalar(CAST(ROW(c0, '{"id":1}') AS ROW(a, d)).d, '$.id') =
  // '1' is TRUE, not a json_extract_scalar call no evaluator handles.
  {
    auto json = std::make_shared<core::ConstantTypedExpr>(
        VARCHAR(), variant("{\"id\":1}"));
    auto rowCast = std::make_shared<core::CastTypedExpr>(
        ROW({"a", "d"}, {VARCHAR(), VARCHAR()}),
        std::make_shared<core::CallTypedExpr>(
            ROW({VARCHAR(), VARCHAR()}),
            std::vector<core::TypedExprPtr>{c0, json},
            "row_constructor"),
        false);
    auto extracted = std::make_shared<core::CallTypedExpr>(
        VARCHAR(),
        std::vector<core::TypedExprPtr>{
            std::make_shared<core::DereferenceTypedExpr>(VARCHAR(), rowCast, 1),
            std::make_shared<core::ConstantTypedExpr>(
                VARCHAR(), variant("$.id"))},
        "json_extract_scalar");
    auto isOne = std::make_shared<core::CallTypedExpr>(
        BOOLEAN(),
        std::vector<core::TypedExprPtr>{
            extracted,
            std::make_shared<core::ConstantTypedExpr>(VARCHAR(), variant("1"))},
        "eq");
    auto queryCtx = core::QueryCtx::create();
    const auto folded =
        cudf_velox::optimizeForCudf(isOne, queryCtx.get(), pool());
    ASSERT_TRUE(folded->isConstantKind()) << folded->toString();
    EXPECT_EQ(folded->toString(), "true");
  }
  // Patch 73: the token-membership idiom becomes contains_trimmed_token.
  {
    auto s = std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "s");
    auto v = std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "v");
    auto comma =
        std::make_shared<core::ConstantTypedExpr>(VARCHAR(), variant(","));
    auto empty =
        std::make_shared<core::ConstantTypedExpr>(VARCHAR(), variant(""));
    auto x = std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "x");
    auto split = std::make_shared<core::CallTypedExpr>(
        ARRAY(VARCHAR()), std::vector<core::TypedExprPtr>{s, comma}, "split");
    auto trimLambda = std::make_shared<core::LambdaTypedExpr>(
        ROW({"x"}, {VARCHAR()}),
        std::make_shared<core::CallTypedExpr>(
            VARCHAR(), std::vector<core::TypedExprPtr>{x}, "trim"));
    auto transform = std::make_shared<core::CallTypedExpr>(
        ARRAY(VARCHAR()),
        std::vector<core::TypedExprPtr>{split, trimLambda},
        "transform");
    auto nonEmptyLambda = std::make_shared<core::LambdaTypedExpr>(
        ROW({"x"}, {VARCHAR()}),
        std::make_shared<core::CallTypedExpr>(
            BOOLEAN(), std::vector<core::TypedExprPtr>{x, empty}, "neq"));
    auto filter = std::make_shared<core::CallTypedExpr>(
        ARRAY(VARCHAR()),
        std::vector<core::TypedExprPtr>{transform, nonEmptyLambda},
        "filter");
    auto contains = std::make_shared<core::CallTypedExpr>(
        BOOLEAN(), std::vector<core::TypedExprPtr>{filter, v}, "contains");
    const auto rewritten = cudf_velox::simplifyForCudf(contains);
    ASSERT_TRUE(rewritten->isCallKind());
    EXPECT_EQ(
        rewritten->asUnchecked<core::CallTypedExpr>()->name(),
        cudf_velox::CudfConfig::getInstance().functionNamePrefix +
            "contains_trimmed_token");
    ASSERT_EQ(rewritten->inputs().size(), 3);
    EXPECT_EQ(rewritten->inputs()[0], s);
    EXPECT_EQ(rewritten->inputs()[1], comma);
    EXPECT_EQ(rewritten->inputs()[2], v);
  }
  auto plain = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(), std::vector<core::TypedExprPtr>{c0, kpi}, "eq");
  EXPECT_EQ(cudf_velox::simplifyForCudf(plain), plain);
}

} // namespace facebook::velox::exec::test
