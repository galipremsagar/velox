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
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluatorRegistry.h"
#include "velox/experimental/cudf/expression/PrestoFunctions.h"
#include "velox/experimental/cudf/expression/prestosql/FirstMatchCaseExpression.h"
#include "velox/experimental/cudf/tests/CudfFunctionBaseTest.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/core/Expressions.h"
#include "velox/core/QueryCtx.h"
#include "velox/dwio/common/tests/utils/BatchMaker.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/functions/prestosql/aggregates/RegisterAggregateFunctions.h"
#include "velox/functions/prestosql/registration/RegistrationFunctions.h"
#include "velox/functions/prestosql/types/JsonType.h"
#include "velox/experimental/cudf/expression/prestosql/JsonFunctions.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
#include "velox/parse/Expressions.h"
#include "velox/parse/ExpressionsParser.h"
#include "velox/parse/TypeResolver.h"
#include "velox/type/Conversions.h" // Patch 131: the legacy-cast gflag
#include "velox/type/Time.h"
#include "velox/type/tz/TimeZoneMap.h"

#include <cudf/copying.hpp>
#include <cudf/table/table.hpp>
#include <cudf/unary.hpp>

#include <fmt/format.h>
#include <folly/ScopeGuard.h>

#include <atomic>
#include <limits>
#include <string_view>

using namespace facebook::velox;
using namespace facebook::velox::exec;
using namespace facebook::velox::exec::test;
using namespace facebook::velox::common::testutil;

namespace {

template <typename T>
T getColValue(const std::vector<RowVectorPtr>& input, int col, int32_t index) {
  return input[0]->as<RowVector>()->childAt(col)->as<FlatVector<T>>()->valueAt(
      index);
}

// Checks two TIMESTAMP WITH TIME ZONE vectors bit for bit: the type compares
// instants alone, so assertEqualVectors() would pass a wrong zone key.
void assertPackedValuesEqual(
    const VectorPtr& expected,
    const VectorPtr& actual) {
  ASSERT_EQ(expected->size(), actual->size());
  auto* expectedValues = expected->as<SimpleVector<int64_t>>();
  auto* actualValues = actual->as<SimpleVector<int64_t>>();
  ASSERT_NE(expectedValues, nullptr);
  ASSERT_NE(actualValues, nullptr);
  for (vector_size_t row = 0; row < expected->size(); ++row) {
    SCOPED_TRACE(fmt::format("row {}", row));
    ASSERT_EQ(expectedValues->isNullAt(row), actualValues->isNullAt(row));
    if (!expectedValues->isNullAt(row)) {
      EXPECT_EQ(expectedValues->valueAt(row), actualValues->valueAt(row));
    }
  }
}

class CudfFilterProjectTest : public OperatorTestBase {
 protected:
  void SetUp() override {
    OperatorTestBase::SetUp();
    filesystems::registerLocalFileSystem();
    cudf_velox::CudfConfig::getInstance().allowCpuFallback = false;
    cudf_velox::registerCudf();
    cudf_velox::registerPrestoFunctions(
        cudf_velox::CudfConfig::getInstance().functionNamePrefix);
    rng_.seed(123);

    rowType_ = ROW({{"c0", INTEGER()}, {"c1", DOUBLE()}, {"c2", VARCHAR()}});
  }

  void TearDown() override {
    cudf_velox::unregisterFunctions();
    cudf_velox::unregisterCudf();
    OperatorTestBase::TearDown();
  }

  void testMultiplyOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with a multiply operation
    auto plan =
        PlanBuilder().values(input).project({"1.0 * c1 AS result"}).planNode();

    // Run the test
    runTest(plan, "SELECT 1.0 * c1 AS result FROM tmp");
  }

  void testDivideOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with a divide operation
    auto plan =
        PlanBuilder().values(input).project({"c0 / c1 AS result"}).planNode();

    // Run the test
    runTest(plan, "SELECT c0 / c1 AS result FROM tmp");
  }

  void testMultiplyAndMinusOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with a multiply and minus operation
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"c0 * (1.0 - c1) AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT c0 * (1.0 - c1) AS result FROM tmp");
  }

  void testStringEqualOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with a string equal operation
    auto c2Value = input[0]
                       ->as<RowVector>()
                       ->childAt(2)
                       ->as<FlatVector<StringView>>()
                       ->valueAt(1)
                       .str();
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"c2 = '" + c2Value + "' AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT c2 = '" + c2Value + "' AS result FROM tmp");
  }

  void testStringNotEqualOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with a string not equal operation
    auto c2Value = input[0]
                       ->as<RowVector>()
                       ->childAt(2)
                       ->as<FlatVector<StringView>>()
                       ->valueAt(1)
                       .str();
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"c2 <> '" + c2Value + "' AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT c2 <> '" + c2Value + "' AS result FROM tmp");
  }

  void testAndOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with AND operation
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"c0 = 1 AND c1 = 2.0 AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT c0 = 1 AND c1 = 2.0 AS result FROM tmp");
  }

  void testOrOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with OR operation
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"c0 = 1 OR c1 = 2.0 AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT c0 = 1 OR c1 = 2.0 AS result FROM tmp");
  }

  void testLogicalShortCircuitWithLiterals(
      const std::vector<RowVectorPtr>& input) {
    // Constant false as first conjunct: LogicalFunction short-circuits to
    // false.
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"false AND (c0 = 1) AS result"})
                    .planNode();
    runTest(plan, "SELECT false AND (c0 = 1) AS result FROM tmp");

    // Constant true as first disjunct: LogicalFunction short-circuits to true.
    plan = PlanBuilder()
               .values(input)
               .project({"true OR (c0 = 1) AS result"})
               .planNode();
    runTest(plan, "SELECT true OR (c0 = 1) AS result FROM tmp");
  }

  void testLogicalAndOrLiteralsAndMixed(
      const std::vector<RowVectorPtr>& input) {
    // Literal-only (exercises LogicalFunction scalar/scalar and broadcast
    // paths).
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"true AND false AS r1", "true OR false AS r2"})
                    .planNode();
    runTest(plan, "SELECT true AND false AS r1, true OR false AS r2 FROM tmp");

    plan = PlanBuilder()
               .values(input)
               .project(
                   {"false AND true AS r1",
                    "false OR true AS r2",
                    "true AND true AS r3",
                    "false OR false AS r4"})
               .planNode();
    runTest(
        plan,
        "SELECT false AND true AS r1, false OR true AS r2, true AND true AS r3, false OR false AS r4 FROM tmp");

    // Literal on the left or right of a column predicate.
    plan = PlanBuilder()
               .values(input)
               .project(
                   {"(c0 = 1) AND true AS r1",
                    "true AND (c0 = 1) AS r2",
                    "(c0 = 1) OR false AS r3",
                    "false OR (c0 = 1) AS r4"})
               .planNode();
    runTest(
        plan,
        "SELECT (c0 = 1) AND true AS r1, true AND (c0 = 1) AS r2, (c0 = 1) OR false AS r3, false OR (c0 = 1) AS r4 FROM tmp");

    // Three-way mix: literals and columns interleaved.
    plan = PlanBuilder()
               .values(input)
               .project(
                   {"(c0 = 1) AND true AND (c1 = 2.0) AS r1",
                    "false OR (c0 = 1) OR (c1 = 2.0) AS r2"})
               .planNode();
    runTest(
        plan,
        "SELECT (c0 = 1) AND true AND (c1 = 2.0) AS r1, false OR (c0 = 1) OR (c1 = 2.0) AS r2 FROM tmp");
  }

  void testYearFunction(const std::vector<RowVectorPtr>& input) {
    // Create a plan with YEAR function
    auto plan =
        PlanBuilder().values(input).project({"YEAR(c2) AS result"}).planNode();

    // Run the test
    runTest(plan, "SELECT YEAR(c2) AS result FROM tmp");
  }

  void testLengthFunction(const std::vector<RowVectorPtr>& input) {
    // Create a plan with LENGTH function
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"LENGTH(c2) AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT LENGTH(c2) AS result FROM tmp");
  }

  void testCaseWhenOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with a CASE WHEN operation
    auto plan =
        PlanBuilder()
            .values(input)
            .project({"CASE WHEN c0 = 0 THEN 1.0 ELSE 0.0 END AS result"})
            .planNode();

    // Run the test
    runTest(
        plan,
        "SELECT CASE WHEN c0 = 0 THEN 1.0 ELSE 0.0 END AS result FROM tmp");
  }

  void testSubstrOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with a substr operation
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"substr(c2, 1, 3) AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT substr(c2, 1, 3) AS result FROM tmp");
  }

  void testLikeOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with a like operation
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"c2 LIKE '%test%' AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT c2 LIKE '%test%' AS result FROM tmp");
  }

  void testAddOperation(const std::vector<RowVectorPtr>& input) {
    auto plan =
        PlanBuilder().values(input).project({"c0 + c1 AS result"}).planNode();
    runTest(plan, "SELECT c0 + c1 AS result FROM tmp");

    plan =
        PlanBuilder().values(input).project({"1.0 + c1 AS result"}).planNode();
    runTest(plan, "SELECT 1.0 + c1 AS result FROM tmp");
  }

  void testSubtractOperation(const std::vector<RowVectorPtr>& input) {
    auto plan =
        PlanBuilder().values(input).project({"c0 - c1 AS result"}).planNode();
    runTest(plan, "SELECT c0 - c1 AS result FROM tmp");

    plan =
        PlanBuilder().values(input).project({"c1 - 1.0 AS result"}).planNode();
    runTest(plan, "SELECT c1 - 1.0 AS result FROM tmp");
  }

  void testMultiplyColumnColumn(const std::vector<RowVectorPtr>& input) {
    auto plan =
        PlanBuilder().values(input).project({"c0 * c1 AS result"}).planNode();
    runTest(plan, "SELECT c0 * c1 AS result FROM tmp");

    plan =
        PlanBuilder().values(input).project({"c1 * 2.0 AS result"}).planNode();
    runTest(plan, "SELECT c1 * 2.0 AS result FROM tmp");
  }

  void testDivideScalarVariants(const std::vector<RowVectorPtr>& input) {
    auto plan =
        PlanBuilder().values(input).project({"c1 / 2.0 AS result"}).planNode();
    runTest(plan, "SELECT c1 / 2.0 AS result FROM tmp");

    plan = PlanBuilder()
               .values(input)
               .project({"100.0 / c1 AS result"})
               .planNode();
    runTest(plan, "SELECT 100.0 / c1 AS result FROM tmp");
  }

  void testModuloOperation(const std::vector<RowVectorPtr>& input) {
    auto plan =
        PlanBuilder().values(input).project({"c0 % 10 AS result"}).planNode();
    runTest(plan, "SELECT c0 % 10 AS result FROM tmp");
  }

  void testLessThanOperation(const std::vector<RowVectorPtr>& input) {
    auto plan =
        PlanBuilder().values(input).project({"c0 < c1 AS result"}).planNode();
    runTest(plan, "SELECT c0 < c1 AS result FROM tmp");

    plan = PlanBuilder().values(input).project({"c0 < 1 AS result"}).planNode();
    runTest(plan, "SELECT c0 < 1 AS result FROM tmp");

    plan = PlanBuilder().values(input).project({"1 < c0 AS result"}).planNode();
    runTest(plan, "SELECT 1 < c0 AS result FROM tmp");
  }

  void testGreaterThanOperation(const std::vector<RowVectorPtr>& input) {
    auto plan =
        PlanBuilder().values(input).project({"c0 > c1 AS result"}).planNode();
    runTest(plan, "SELECT c0 > c1 AS result FROM tmp");

    plan = PlanBuilder().values(input).project({"c0 > 1 AS result"}).planNode();
    runTest(plan, "SELECT c0 > 1 AS result FROM tmp");

    plan = PlanBuilder().values(input).project({"1 > c0 AS result"}).planNode();
    runTest(plan, "SELECT 1 > c0 AS result FROM tmp");
  }

  void testLessThanEqualOperation(const std::vector<RowVectorPtr>& input) {
    auto plan =
        PlanBuilder().values(input).project({"c0 <= c1 AS result"}).planNode();
    runTest(plan, "SELECT c0 <= c1 AS result FROM tmp");

    plan =
        PlanBuilder().values(input).project({"c0 <= 1 AS result"}).planNode();
    runTest(plan, "SELECT c0 <= 1 AS result FROM tmp");

    plan =
        PlanBuilder().values(input).project({"1 <= c0 AS result"}).planNode();
    runTest(plan, "SELECT 1 <= c0 AS result FROM tmp");
  }

  void testGreaterThanEqualOperation(const std::vector<RowVectorPtr>& input) {
    auto plan =
        PlanBuilder().values(input).project({"c0 >= c1 AS result"}).planNode();
    runTest(plan, "SELECT c0 >= c1 AS result FROM tmp");

    plan =
        PlanBuilder().values(input).project({"c0 >= 1 AS result"}).planNode();
    runTest(plan, "SELECT c0 >= 1 AS result FROM tmp");

    plan =
        PlanBuilder().values(input).project({"1 >= c0 AS result"}).planNode();
    runTest(plan, "SELECT 1 >= c0 AS result FROM tmp");
  }

  void testEqualScalarLeft(const std::vector<RowVectorPtr>& input) {
    auto plan =
        PlanBuilder().values(input).project({"1 = c0 AS result"}).planNode();
    runTest(plan, "SELECT 1 = c0 AS result FROM tmp");
  }

  void testNotEqualScalarLeft(const std::vector<RowVectorPtr>& input) {
    auto plan =
        PlanBuilder().values(input).project({"1 <> c0 AS result"}).planNode();
    runTest(plan, "SELECT 1 <> c0 AS result FROM tmp");
  }

  void testNotOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with a NOT operation
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"NOT (c0 = 1) AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT NOT (c0 = 1) AS result FROM tmp");
  }

  void testBetweenOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with a BETWEEN operation
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"c0 BETWEEN 1 AND 100 AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT c0 BETWEEN 1 AND 100 AS result FROM tmp");
  }

  void testMultiInputAndOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with multiple AND operations
    auto c2Value = getColValue<StringView>(input, 2, 1).str();
    auto plan = PlanBuilder()
                    .values(input)
                    .project(
                        {"c0 > 1000 AND c0 < 20000 AND c2 = '" + c2Value +
                         "' AS result"})
                    .planNode();

    // Run the test
    runTest(
        plan,
        "SELECT c0 > 1000 AND c0 < 20000 AND c2 = '" + c2Value +
            "' AS result FROM tmp");
  }

  void testMultiInputOrOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with multiple OR operations
    auto c2Value = getColValue<StringView>(input, 2, 1).str();
    auto plan = PlanBuilder()
                    .values(input)
                    .project(
                        {"c0 > 16000 OR c0 < 8000 OR c1 = 2.0 OR c2 = '" +
                         c2Value + "' AS result"})
                    .planNode();

    // Run the test
    runTest(
        plan,
        "SELECT c0 > 16000 OR c0 < 8000 OR c1 = 2.0 OR c2 = '" + c2Value +
            "' AS result FROM tmp");
  }

  void testIntegerInOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with an IN operation for integers
    std::vector<int32_t> c0Values;
    for (int32_t i = 0; i < 5; i++) {
      c0Values.push_back(getColValue<int32_t>(input, 0, i));
    }
    std::string c0ValuesStr;
    for (size_t i = 0; i < c0Values.size(); ++i) {
      c0ValuesStr += std::to_string(c0Values[i]) + ",";
    }
    c0ValuesStr.pop_back();
    auto plan = PlanBuilder(pool_.get())
                    .values(input)
                    .project({"c0 IN (" + c0ValuesStr + ") AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT c0 IN (" + c0ValuesStr + ") AS result FROM tmp");
  }

  void testDoubleInOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with an IN operation for doubles
    std::vector<double> c1Values;
    for (int32_t i = 0; i < 4; i++) {
      c1Values.push_back(getColValue<double>(input, 1, i));
    }
    std::string c1ValuesStr;
    for (size_t i = 0; i < c1Values.size(); ++i) {
      c1ValuesStr += std::to_string(c1Values[i]) + ",";
    }
    c1ValuesStr.pop_back();
    auto plan = PlanBuilder(pool_.get())
                    .values(input)
                    .project({"c1 IN (" + c1ValuesStr + ") AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT c1 IN (" + c1ValuesStr + ") AS result FROM tmp");
  }

  void testStringInOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan with an IN operation for strings
    std::vector<StringView> c2Values;
    for (int32_t i = 0; i < 3; i++) {
      c2Values.push_back(getColValue<StringView>(input, 2, i));
    }
    std::string c2ValuesStr;
    for (size_t i = 0; i < c2Values.size(); ++i) {
      c2ValuesStr += "'" + c2Values[i].str() + "',";
    }
    c2ValuesStr.pop_back();
    auto plan = PlanBuilder(pool_.get())
                    .values(input)
                    .project({"c2 IN (" + c2ValuesStr + ") AS result"})
                    .planNode();

    // Run the test
    runTest(plan, "SELECT c2 IN (" + c2ValuesStr + ") AS result FROM tmp");
  }

  void testMixedInOperation(const std::vector<RowVectorPtr>& input) {
    // Create a plan that combines multiple IN operations
    auto plan =
        PlanBuilder(pool_.get())
            .values(input)
            .project(
                {"c0 IN (1, 2, 3) OR c1 IN (1.5, 2.5) OR c2 IN ('test1', 'test2') AS result"})
            .planNode();

    // Run the test
    runTest(
        plan,
        "SELECT c0 IN (1, 2, 3) OR c1 IN (1.5, 2.5) OR c2 IN ('test1', 'test2') AS result FROM tmp");
  }

  // Asserts that 'c0 IN <inListConstant>' evaluates to NULL on every input
  // row. Built directly via TypedExpr because DuckDB cannot serve as the
  // reference for either an in-list of `CAST(NULL AS INTEGER)` or a null
  // array literal.
  void assertInListYieldsAllNull(
      const std::vector<RowVectorPtr>& input,
      const VectorPtr& inListConstant) {
    auto inListExpr = std::make_shared<core::ConstantTypedExpr>(inListConstant);
    auto field = std::make_shared<core::FieldAccessTypedExpr>(INTEGER(), "c0");
    auto inExpr = std::make_shared<core::CallTypedExpr>(
        BOOLEAN(), std::vector<core::TypedExprPtr>{field, inListExpr}, "in");

    auto plan = PlanBuilder(pool_.get())
                    .values(input)
                    .addNode([&](auto id, auto source) {
                      return std::make_shared<core::ProjectNode>(
                          id,
                          std::vector<std::string>{"result"},
                          std::vector<core::TypedExprPtr>{inExpr},
                          source);
                    })
                    .planNode();

    vector_size_t totalRows = 0;
    for (const auto& batch : input) {
      totalRows += batch->size();
    }
    auto expected = makeRowVector(
        {"result"},
        {BaseVector::createNullConstant(BOOLEAN(), totalRows, pool())});
    AssertQueryBuilder(plan).assertResults(expected);
  }

  // Patch 145: four batches of 1'000 rows of (c0 BIGINT, c1 VARCHAR) for the
  // IN list tests. Batches 0 and 2 hold the numbers 0 to 399 and the ids
  // "id-000000" to "id-000299"; batches 1 and 3 hold numbers and ids from
  // 500'000 on, which no test lists. Batches 0 and 1 have a NULL in every
  // seventh c0 and every eleventh c1; batches 2 and 3 have none, so their
  // filter masks have none either.
  std::vector<RowVectorPtr> makeInListBatches() {
    std::vector<RowVectorPtr> batches;
    for (int32_t batch = 0; batch < 4; ++batch) {
      const int64_t base = batch % 2 == 0 ? 0 : 500'000;
      const bool withNulls = batch < 2;
      std::vector<std::optional<int64_t>> numbers;
      std::vector<std::optional<std::string>> ids;
      for (int64_t row = 0; row < 1'000; ++row) {
        if (withNulls && row % 7 == 3) {
          numbers.push_back(std::nullopt);
        } else {
          numbers.push_back(base + row % 400);
        }
        if (withNulls && row % 11 == 5) {
          ids.push_back(std::nullopt);
        } else {
          ids.push_back(fmt::format("id-{:06d}", base + row % 300));
        }
      }
      batches.push_back(
          makeRowVector(
              {"c0", "c1"},
              {makeNullableFlatVector<int64_t>(numbers),
               makeNullableFlatVector<std::string>(ids)}));
    }
    return batches;
  }

  // Patch 145: the text of a SQL IN list of 'values'.
  static std::string inListSql(const std::vector<std::string>& values) {
    std::string list;
    for (const auto& value : values) {
      if (!list.empty()) {
        list += ", ";
      }
      list += value;
    }
    return list;
  }

  // Patch 145: checks 'predicate' over 'input' against DuckDB's table tmp as
  // a projection and as a filter, each also negated.
  void testInListPredicate(
      const std::vector<RowVectorPtr>& input,
      const std::string& predicate) {
    for (const auto& sql : {predicate, "NOT (" + predicate + ")"}) {
      SCOPED_TRACE(sql.substr(0, 60));
      runTest(
          PlanBuilder(pool_.get())
              .values(input)
              .project({sql + " AS result"})
              .planNode(),
          "SELECT " + sql + " AS result FROM tmp");
      runTest(
          PlanBuilder(pool_.get())
              .values(input)
              .filter(sql)
              .project({"c0", "c1"})
              .planNode(),
          "SELECT c0, c1 FROM tmp WHERE " + sql);
    }
  }

  void testStringLiteralExpansion(const std::vector<RowVectorPtr>& input) {
    // Test VARCHAR literal as standalone expression (needs special handling)
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"'literal_value' AS result"})
                    .planNode();

    runTest(plan, "SELECT 'literal_value' AS result FROM tmp");
  }

  void testStringLiteralInComparison(const std::vector<RowVectorPtr>& input) {
    // Test VARCHAR literal within comparison (should work normally)
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"c2 = 'test_value' AS result"})
                    .planNode();

    runTest(plan, "SELECT c2 = 'test_value' AS result FROM tmp");
  }

  void testStringLowerOperation(const std::vector<RowVectorPtr>& input) {
    // Test VARCHAR lower
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"LOWER(c2) = 'test_value' AS result"})
                    .planNode();

    runTest(plan, "SELECT LOWER(c2) = 'test_value' AS result FROM tmp");
  }

  void testStringUpperOperation(const std::vector<RowVectorPtr>& input) {
    // Test VARCHAR upper
    auto plan = PlanBuilder()
                    .values(input)
                    .project({"UPPER(c2) = 'TEST_VALUE' AS result"})
                    .planNode();

    runTest(plan, "SELECT UPPER(c2) = 'TEST_VALUE' AS result FROM tmp");
  }

  void testMixedLiteralProjection(const std::vector<RowVectorPtr>& input) {
    // Test mixing standalone literals with expressions containing literals
    auto plan = PlanBuilder()
                    .values(input)
                    .project(
                        {"'standalone_string' AS str_literal",
                         "42 AS int_literal",
                         "c2 = 'comparison_string' AS bool_result"})
                    .planNode();

    runTest(
        plan,
        "SELECT 'standalone_string' AS str_literal, 42 AS int_literal, c2 = 'comparison_string' AS bool_result FROM tmp");
  }

  void assertFilterIds(
      const std::vector<RowVectorPtr>& input,
      const std::string& filter,
      const std::vector<int32_t>& expectedIds) {
    auto plan = PlanBuilder()
                    .values(input)
                    .filter(filter)
                    .project({"event_id"})
                    .planNode();
    auto expected = makeRowVector({makeFlatVector<int32_t>(expectedIds)});
    assertQuery(plan, expected);
  }

  int32_t toDateDays(const std::string& dateStr) const {
    return DATE()->toDays(dateStr);
  }

  RowVectorPtr runFilterPlan(
      const std::vector<RowVectorPtr>& input,
      const std::string& filter,
      const std::vector<std::string>& projections) {
    auto plan = PlanBuilder()
                    .values(input)
                    .filter(filter)
                    .project(projections)
                    .planNode();
    return AssertQueryBuilder(plan).copyResults(pool());
  }

  void assertFilterMatchesVelox(
      const std::vector<RowVectorPtr>& input,
      const std::string& filter,
      const std::vector<std::string>& projections = {"event_id"}) {
    auto cudfResult = runFilterPlan(input, filter, projections);

    cudf_velox::unregisterCudf();
    auto veloxResult = runFilterPlan(input, filter, projections);
    cudf_velox::registerCudf();
    facebook::velox::test::assertEqualVectors(cudfResult, veloxResult);
  }

  RowVectorPtr runPlan(const core::PlanNodePtr& plan) {
    return AssertQueryBuilder(plan).copyResults(pool());
  }

  void assertPlanMatchesVelox(const core::PlanNodePtr& plan) {
    auto cudfResult = runPlan(plan);
    cudf_velox::unregisterCudf();
    auto veloxResult = runPlan(plan);
    cudf_velox::registerCudf();
    facebook::velox::test::assertEqualVectors(cudfResult, veloxResult);
  }

  void assertProjectMatchesVelox(
      const std::vector<RowVectorPtr>& input,
      const std::vector<std::string>& projections) {
    // Complex literals (ARRAY[...], ROW(...)) are parsed into vectors and need
    // a memory pool.
    auto plan =
        PlanBuilder(pool()).values(input).project(projections).planNode();
    assertPlanMatchesVelox(plan);
  }

  void runTest(core::PlanNodePtr planNode, const std::string& duckDbSql) {
    SCOPED_TRACE("run without spilling");
    assertQuery(planNode, duckDbSql);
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

  std::vector<RowVectorPtr> makeTimestampExtractVectors() {
    std::vector<std::optional<Timestamp>> timestamps = {
        Timestamp(-14400, 0), // 1969-12-31 20:00:00
        Timestamp(1609459199, 0), // 2020-12-31 23:59:59
        Timestamp(1609459200, 0), // 2021-01-01 00:00:00
        Timestamp(1609718400, 0), // 2021-01-04 00:00:00
        Timestamp(1709183167, 0), // 2024-02-29 05:06:07
        Timestamp(1736942461, 123000000), // 2025-01-15 12:01:01.123
        Timestamp(1738367999, 999000000), // 2025-01-31 23:59:59.999
        std::nullopt};

    std::vector<std::optional<int32_t>> dates = {
        toDateDays("1969-12-31"),
        toDateDays("2020-12-31"),
        toDateDays("2021-01-01"),
        toDateDays("2021-01-04"),
        toDateDays("2024-02-29"),
        toDateDays("2025-01-15"),
        toDateDays("2025-01-31"),
        std::nullopt};

    auto data = makeRowVector(
        {"event_id", "event_ts", "event_date"},
        {makeFlatVector<int32_t>({1, 2, 3, 4, 5, 6, 7, 8}),
         makeNullableFlatVector<Timestamp>(timestamps, TIMESTAMP()),
         makeNullableFlatVector<int32_t>(dates, DATE())});
    return {data};
  }

  folly::Random::DefaultGenerator rng_;
  RowTypePtr rowType_;
};

// Patch 80: a Values node runs on the GPU (CudfValues) when cuDF holds its
// types, including the array literals Presto plans for ELEMENT_AT(ARRAY[..]).
TEST_F(CudfFilterProjectTest, valuesRunOnGpu) {
  auto data = makeRowVector(
      {"c0", "c1", "c2"},
      {makeFlatVector<int64_t>({1, 2, 3}),
       makeFlatVector<std::string>({"a", "bb", "ccc"}),
       makeArrayVector<std::string>({{"x", "y"}, {}, {"z"}})});
  core::PlanNodeId valuesId;
  auto plan = PlanBuilder()
                  .values({data, data}, /*parallelizable=*/false, 2)
                  .capturePlanNodeId(valuesId)
                  .project({"c0 * 2 AS d", "c1", "cardinality(c2) AS n"})
                  .planNode();
  auto expected = makeRowVector(
      {"d", "c1", "n"},
      {makeFlatVector<int64_t>({2, 4, 6, 2, 4, 6, 2, 4, 6, 2, 4, 6}),
       makeFlatVector<std::string>(
           {"a", "bb", "ccc", "a", "bb", "ccc", "a", "bb", "ccc", "a", "bb",
            "ccc"}),
       makeFlatVector<int64_t>({2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1})});
  auto task = AssertQueryBuilder(plan).assertResults(expected);
  bool cudfValuesRan = false;
  for (const auto& pipeline : task->taskStats().pipelineStats) {
    for (const auto& operatorStats : pipeline.operatorStats) {
      if (operatorStats.planNodeId == valuesId) {
        EXPECT_EQ(operatorStats.operatorType, "CudfValues");
        EXPECT_EQ(operatorStats.outputPositions, 12);
        cudfValuesRan = true;
      }
    }
  }
  EXPECT_TRUE(cudfValuesRan);
}

TEST_F(CudfFilterProjectTest, multiplyOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testMultiplyOperation(vectors);
}

TEST_F(CudfFilterProjectTest, divideOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testDivideOperation(vectors);
}

TEST_F(CudfFilterProjectTest, multiplyAndMinusOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testMultiplyAndMinusOperation(vectors);
}

TEST_F(CudfFilterProjectTest, addOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testAddOperation(vectors);
}

TEST_F(CudfFilterProjectTest, subtractOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testSubtractOperation(vectors);
}

TEST_F(CudfFilterProjectTest, multiplyColumnColumn) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testMultiplyColumnColumn(vectors);
}

TEST_F(CudfFilterProjectTest, divideScalarVariants) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testDivideScalarVariants(vectors);
}

TEST_F(CudfFilterProjectTest, moduloOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testModuloOperation(vectors);
}

TEST_F(CudfFilterProjectTest, equalScalarLeft) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testEqualScalarLeft(vectors);
}

TEST_F(CudfFilterProjectTest, notEqualScalarLeft) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testNotEqualScalarLeft(vectors);
}

TEST_F(CudfFilterProjectTest, stringEqualOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testStringEqualOperation(vectors);
}

TEST_F(CudfFilterProjectTest, stringNotEqualOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testStringNotEqualOperation(vectors);
}

TEST_F(CudfFilterProjectTest, andOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testAndOperation(vectors);
}

TEST_F(CudfFilterProjectTest, orOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testOrOperation(vectors);
}

TEST_F(CudfFilterProjectTest, logicalShortCircuitWithLiterals) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testLogicalShortCircuitWithLiterals(vectors);
}

TEST_F(CudfFilterProjectTest, logicalAndOrLiteralsAndMixed) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testLogicalAndOrLiteralsAndMixed(vectors);
}

TEST_F(CudfFilterProjectTest, lengthFunction) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testLengthFunction(vectors);
}

TEST_F(CudfFilterProjectTest, yearFunction) {
  // Update row type to use TIMESTAMP directly
  auto rowType =
      ROW({{"c0", INTEGER()}, {"c1", DOUBLE()}, {"c2", TIMESTAMP()}});

  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType, 2, batchSize);

  // Set timestamp values directly
  for (auto& vector : vectors) {
    auto timestampVector = vector->childAt(2)->asFlatVector<Timestamp>();
    for (vector_size_t i = 0; i < batchSize; ++i) {
      // Set to 2024-03-14 12:34:56
      Timestamp ts(1710415496, 0); // seconds, nanos
      timestampVector->set(i, ts);
    }
  }

  createDuckDbTable(vectors);
  testYearFunction(vectors);
}

TEST_F(CudfFilterProjectTest, timestampLiteralFilter) {
  std::vector<Timestamp> timestamps = {
      Timestamp(1735689599, 0), // 2024-12-31 23:59:59
      Timestamp(1735689600, 0), // 2025-01-01 00:00:00
      Timestamp(1736942400, 0), // 2025-01-15 12:00:00
      Timestamp(1738367999, 0), // 2025-01-31 23:59:59
      Timestamp(1738368000, 0), // 2025-02-01 00:00:00
      Timestamp(1738454400, 0) // 2025-02-02 00:00:00
  };

  auto data = makeRowVector(
      {"event_id", "event_ts"},
      {makeFlatVector<int32_t>({1, 2, 3, 4, 5, 6}),
       makeFlatVector<Timestamp>(timestamps, TIMESTAMP())});
  std::vector<RowVectorPtr> vectors{data};

  auto plan =
      PlanBuilder()
          .values(vectors)
          .filter(
              "event_ts >= TIMESTAMP '2025-01-01 00:00:00' AND event_ts < TIMESTAMP '2025-02-01 00:00:00'")
          .project({"event_id"})
          .planNode();

  auto expected = makeRowVector({makeFlatVector<int32_t>({2, 3, 4})});
  assertQuery(plan, expected);
}

TEST_F(CudfFilterProjectTest, timestampLiteralComparisons) {
  std::vector<Timestamp> timestamps = {
      Timestamp(1735689599, 0), // 2024-12-31 23:59:59
      Timestamp(1735689600, 0), // 2025-01-01 00:00:00
      Timestamp(1736942400, 0), // 2025-01-15 12:00:00
      Timestamp(1738367999, 0), // 2025-01-31 23:59:59
      Timestamp(1738368000, 0), // 2025-02-01 00:00:00
      Timestamp(1738454400, 0) // 2025-02-02 00:00:00
  };

  auto data = makeRowVector(
      {"event_id", "event_ts"},
      {makeFlatVector<int32_t>({1, 2, 3, 4, 5, 6}),
       makeFlatVector<Timestamp>(timestamps, TIMESTAMP())});
  std::vector<RowVectorPtr> vectors{data};

  struct Case {
    std::string filter;
    std::vector<int32_t> expectedIds;
  };
  const std::vector<Case> cases{
      {"event_ts = TIMESTAMP '2025-01-01 00:00:00'", {2}},
      {"event_ts <> TIMESTAMP '2025-01-01 00:00:00'", {1, 3, 4, 5, 6}},
      {"event_ts < TIMESTAMP '2025-01-01 00:00:00'", {1}},
      {"event_ts <= TIMESTAMP '2025-01-01 00:00:00'", {1, 2}},
      {"event_ts > TIMESTAMP '2025-01-31 23:59:59'", {5, 6}},
      {"event_ts >= TIMESTAMP '2025-01-31 23:59:59'", {4, 5, 6}}};

  for (const auto& testCase : cases) {
    SCOPED_TRACE(testCase.filter);
    assertFilterIds(vectors, testCase.filter, testCase.expectedIds);
  }
}

// Comparing a timestamp column against a timestamp literal must work under
// every value cudf.timestamp_unit accepts. Regression test for the
// millisecond and second units, whose constant scalars previously fell
// through to VELOX_FAIL("Unsupported timestamp unit").
TEST_F(CudfFilterProjectTest, timestampLiteralComparisonsAcrossUnits) {
  std::vector<Timestamp> timestamps = {
      Timestamp(1735689599, 0), // 2024-12-31 23:59:59
      Timestamp(1735689600, 0), // 2025-01-01 00:00:00
      Timestamp(1736942400, 0), // 2025-01-15 12:00:00
      Timestamp(1738367999, 0), // 2025-01-31 23:59:59
      Timestamp(1738368000, 0), // 2025-02-01 00:00:00
      Timestamp(1738454400, 0) // 2025-02-02 00:00:00
  };

  auto data = makeRowVector(
      {"event_id", "event_ts"},
      {makeFlatVector<int32_t>({1, 2, 3, 4, 5, 6}),
       makeFlatVector<Timestamp>(timestamps, TIMESTAMP())});
  std::vector<RowVectorPtr> vectors{data};

  struct Case {
    std::string filter;
    std::vector<int32_t> expectedIds;
  };
  const std::vector<Case> cases{
      {"event_ts = TIMESTAMP '2025-01-01 00:00:00'", {2}},
      {"event_ts <> TIMESTAMP '2025-01-01 00:00:00'", {1, 3, 4, 5, 6}},
      {"event_ts < TIMESTAMP '2025-01-01 00:00:00'", {1}},
      {"event_ts <= TIMESTAMP '2025-01-01 00:00:00'", {1, 2}},
      {"event_ts > TIMESTAMP '2025-01-31 23:59:59'", {5, 6}},
      {"event_ts >= TIMESTAMP '2025-01-31 23:59:59'", {4, 5, 6}}};

  struct Unit {
    cudf::type_id id;
    std::string name;
  };
  // event_ts and the literals are whole seconds, so the coarsest unit
  // (seconds) is lossless and the expected result is identical for all units.
  const std::vector<Unit> units{
      {cudf::type_id::TIMESTAMP_SECONDS, "s"},
      {cudf::type_id::TIMESTAMP_MILLISECONDS, "ms"},
      {cudf::type_id::TIMESTAMP_MICROSECONDS, "us"},
      {cudf::type_id::TIMESTAMP_NANOSECONDS, "ns"}};

  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };

  for (const auto& unit : units) {
    config.timestampUnit = unit.id;
    for (const auto& testCase : cases) {
      SCOPED_TRACE("unit=" + unit.name + " filter=" + testCase.filter);
      assertFilterIds(vectors, testCase.filter, testCase.expectedIds);
    }
  }
}

TEST_F(CudfFilterProjectTest, dateLiteralComparisons) {
  std::vector<int32_t> dates = {
      toDateDays("2024-12-31"),
      toDateDays("2025-01-01"),
      toDateDays("2025-01-15"),
      toDateDays("2025-01-31"),
      toDateDays("2025-02-01"),
  };

  auto data = makeRowVector(
      {"event_id", "event_date"},
      {makeFlatVector<int32_t>({1, 2, 3, 4, 5}),
       makeFlatVector<int32_t>(dates, DATE())});
  std::vector<RowVectorPtr> vectors{data};

  struct Case {
    std::string filter;
    std::vector<int32_t> expectedIds;
  };
  const std::vector<Case> cases{
      {"event_date = DATE '2025-01-01'", {2}},
      {"event_date <> DATE '2025-01-01'", {1, 3, 4, 5}},
      {"event_date < DATE '2025-01-01'", {1}},
      {"event_date <= DATE '2025-01-01'", {1, 2}},
      {"event_date > DATE '2025-01-31'", {5}},
      {"event_date >= DATE '2025-01-31'", {4, 5}},
      {"event_date >= DATE '2025-01-01' AND event_date < DATE '2025-02-01'",
       {2, 3, 4}}};

  for (const auto& testCase : cases) {
    SCOPED_TRACE(testCase.filter);
    assertFilterIds(vectors, testCase.filter, testCase.expectedIds);
  }
}

TEST_F(CudfFilterProjectTest, timestampBetweenAndNullSemantics) {
  std::vector<std::optional<Timestamp>> timestamps = {
      Timestamp(1735689599, 0), // 2024-12-31 23:59:59
      std::nullopt,
      Timestamp(1735689600, 0), // 2025-01-01 00:00:00
      Timestamp(1736942400, 0), // 2025-01-15 12:00:00
      std::nullopt,
      Timestamp(1738367999, 0) // 2025-01-31 23:59:59
  };

  auto data = makeRowVector(
      {"event_id", "event_ts"},
      {makeFlatVector<int32_t>({1, 2, 3, 4, 5, 6}),
       makeNullableFlatVector<Timestamp>(timestamps, TIMESTAMP())});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> filters{
      "event_ts BETWEEN TIMESTAMP '2025-01-01 00:00:00' AND TIMESTAMP '2025-01-31 23:59:59'",
      "event_ts NOT BETWEEN TIMESTAMP '2025-01-01 00:00:00' AND TIMESTAMP '2025-01-31 23:59:59'",
      "event_ts IS NULL",
      "event_ts IS NOT NULL",
      "event_ts < TIMESTAMP '2025-01-01 00:00:00'",
      "event_ts >= TIMESTAMP '2025-01-15 12:00:00'"};

  for (const auto& filter : filters) {
    SCOPED_TRACE(filter);
    assertFilterMatchesVelox(vectors, filter);
  }
}

TEST_F(CudfFilterProjectTest, dateBetweenAndNullSemantics) {
  std::vector<std::optional<int32_t>> dates = {
      toDateDays("2024-12-31"),
      std::nullopt,
      toDateDays("2025-01-01"),
      toDateDays("2025-01-15"),
      std::nullopt,
      toDateDays("2025-01-31"),
  };

  auto data = makeRowVector(
      {"event_id", "event_date"},
      {makeFlatVector<int32_t>({1, 2, 3, 4, 5, 6}),
       makeNullableFlatVector<int32_t>(dates, DATE())});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> filters{
      "event_date BETWEEN DATE '2025-01-01' AND DATE '2025-01-31'",
      "event_date NOT BETWEEN DATE '2025-01-01' AND DATE '2025-01-31'",
      "event_date IS NULL",
      "event_date IS NOT NULL",
      "event_date < DATE '2025-01-01'",
      "event_date >= DATE '2025-01-15'"};

  for (const auto& filter : filters) {
    SCOPED_TRACE(filter);
    assertFilterMatchesVelox(vectors, filter);
  }
}

TEST_F(CudfFilterProjectTest, datePlusIntervalOneDay) {
  auto data = makeRowVector(
      {"event_date", "interval_val"},
      {makeFlatVector<int32_t>(
           {toDateDays("2025-01-01"),
            toDateDays("2025-02-28"),
            toDateDays("2024-02-29")},
           DATE()),
       makeConstant<int64_t>(kMillisInDay, 3, INTERVAL_DAY_TIME())});
  std::vector<RowVectorPtr> vectors{data};

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"plus(event_date, interval_val) AS result"})
                  .planNode();

  auto expected = makeRowVector({makeFlatVector<int32_t>(
      {toDateDays("2025-01-02"),
       toDateDays("2025-03-01"),
       toDateDays("2024-03-01")},
      DATE())});
  assertQuery(plan, expected);
}

TEST_F(CudfFilterProjectTest, datePlusIntervalMultipleDays) {
  auto data = makeRowVector(
      {"event_date", "interval_val"},
      {makeFlatVector<int32_t>(
           {toDateDays("2025-01-01"), toDateDays("2024-02-29")}, DATE()),
       makeConstant<int64_t>(365 * kMillisInDay, 2, INTERVAL_DAY_TIME())});
  std::vector<RowVectorPtr> vectors{data};

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"plus(event_date, interval_val) AS result"})
                  .planNode();

  auto expected = makeRowVector({makeFlatVector<int32_t>(
      {toDateDays("2026-01-01"), toDateDays("2025-02-28")}, DATE())});
  assertQuery(plan, expected);
}

TEST_F(CudfFilterProjectTest, datePlusIntervalNegative) {
  auto data = makeRowVector(
      {"event_date", "interval_val"},
      {makeFlatVector<int32_t>(
           {toDateDays("2025-01-10"), toDateDays("2025-03-01")}, DATE()),
       makeConstant<int64_t>(-3 * kMillisInDay, 2, INTERVAL_DAY_TIME())});
  std::vector<RowVectorPtr> vectors{data};

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"plus(event_date, interval_val) AS result"})
                  .planNode();

  auto expected = makeRowVector({makeFlatVector<int32_t>(
      {toDateDays("2025-01-07"), toDateDays("2025-02-26")}, DATE())});
  assertQuery(plan, expected);
}

TEST_F(CudfFilterProjectTest, datePlusIntervalZero) {
  auto data = makeRowVector(
      {"event_date", "interval_val"},
      {makeFlatVector<int32_t>({toDateDays("2025-06-15")}, DATE()),
       makeConstant<int64_t>(0, 1, INTERVAL_DAY_TIME())});
  std::vector<RowVectorPtr> vectors{data};

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"plus(event_date, interval_val) AS result"})
                  .planNode();

  auto expected = makeRowVector(
      {makeFlatVector<int32_t>({toDateDays("2025-06-15")}, DATE())});
  assertQuery(plan, expected);
}

TEST_F(CudfFilterProjectTest, datePlusIntervalNullHandling) {
  auto data = makeRowVector(
      {"event_date", "interval_val"},
      {makeNullableFlatVector<int32_t>(
           {toDateDays("2025-01-01"), std::nullopt, toDateDays("2025-03-01")},
           DATE()),
       makeNullableFlatVector<int64_t>(
           {kMillisInDay, kMillisInDay, std::nullopt}, INTERVAL_DAY_TIME())});
  std::vector<RowVectorPtr> vectors{data};

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"plus(event_date, interval_val) AS result"})
                  .planNode();

  auto expected = makeRowVector({makeNullableFlatVector<int32_t>(
      {toDateDays("2025-01-02"), std::nullopt, std::nullopt}, DATE())});
  assertQuery(plan, expected);
}

// Regression test for the literal-null interval path. Constructing
// DatePlusIntervalFunction with a constant-null interval used to silently
// treat it as +0 days (the validity bit was unconditionally set to true), so
// the row-wise output came back as the input dates instead of NULL.
TEST_F(CudfFilterProjectTest, datePlusIntervalNullLiteral) {
  auto data = makeRowVector(
      {"event_date"},
      {makeFlatVector<int32_t>(
          {toDateDays("2020-01-01"), toDateDays("2020-12-31")}, DATE())});
  std::vector<RowVectorPtr> vectors{data};

  auto plan =
      PlanBuilder()
          .values(vectors)
          .project(
              {"plus(event_date, CAST(NULL AS INTERVAL DAY TO SECOND)) AS result"})
          .planNode();

  auto expected = makeRowVector(
      {makeNullableFlatVector<int32_t>({std::nullopt, std::nullopt}, DATE())});
  assertQuery(plan, expected);
}

TEST_F(CudfFilterProjectTest, datePlusIntervalRejectsSubDayInterval) {
  auto data = makeRowVector(
      {"event_date", "interval_val"},
      {makeFlatVector<int32_t>({toDateDays("2025-01-01")}, DATE()),
       makeConstant<int64_t>(
           kMillisInDay + 12 * kMillisInHour, 1, INTERVAL_DAY_TIME())});
  std::vector<RowVectorPtr> vectors{data};

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"plus(event_date, interval_val) AS result"})
                  .planNode();
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).copyResults(pool()),
      "Cannot add hours, minutes, seconds or milliseconds to a date");
}

// Patch 98-datetime: minus(DATE, INTERVAL DAY TO SECOND) subtracts whole days,
// as the CPU does, with a column and with a constant interval.
TEST_F(CudfFilterProjectTest, dateMinusIntervalMatchesVelox) {
  auto data = makeRowVector(
      {"event_date", "interval_val"},
      {makeNullableFlatVector<int32_t>(
           {toDateDays("2025-01-01"),
            toDateDays("2025-03-01"),
            toDateDays("2024-03-01"),
            std::nullopt},
           DATE()),
       makeNullableFlatVector<int64_t>(
           {7 * kMillisInDay, -3 * kMillisInDay, kMillisInDay, kMillisInDay},
           INTERVAL_DAY_TIME())});
  {
    auto plan = PlanBuilder()
                    .values({data})
                    .project({"minus(event_date, interval_val) AS result"})
                    .planNode();
    auto expected = makeRowVector({makeNullableFlatVector<int32_t>(
        {toDateDays("2024-12-25"),
         toDateDays("2025-03-04"),
         toDateDays("2024-02-29"),
         std::nullopt},
        DATE())});
    assertQuery(plan, expected);
  }
  // A constant interval, as a planner delivers date - INTERVAL '7' DAY.
  auto dateField =
      std::make_shared<core::FieldAccessTypedExpr>(DATE(), "event_date");
  {
    auto sevenDays = std::make_shared<core::ConstantTypedExpr>(
        INTERVAL_DAY_TIME(), variant(static_cast<int64_t>(7 * kMillisInDay)));
    auto plan = PlanBuilder()
                    .values({data})
                    .projectExpressions({std::make_shared<core::CallTypedExpr>(
                        DATE(),
                        std::vector<core::TypedExprPtr>{dateField, sevenDays},
                        "minus")})
                    .planNode();
    auto expected = makeRowVector({makeNullableFlatVector<int32_t>(
        {toDateDays("2024-12-25"),
         toDateDays("2025-02-22"),
         toDateDays("2024-02-23"),
         std::nullopt},
        DATE())});
    assertQuery(plan, expected);
    assertPlanMatchesVelox(plan);
  }
  // An interval that is not a whole number of days raises the CPU's error.
  {
    auto halfDay = std::make_shared<core::ConstantTypedExpr>(
        INTERVAL_DAY_TIME(), variant(static_cast<int64_t>(12 * kMillisInHour)));
    auto plan = PlanBuilder()
                    .values({data})
                    .projectExpressions({std::make_shared<core::CallTypedExpr>(
                        DATE(),
                        std::vector<core::TypedExprPtr>{dateField, halfDay},
                        "minus")})
                    .planNode();
    VELOX_ASSERT_THROW(
        AssertQueryBuilder(plan).copyResults(pool()),
        "Cannot subtract hours, minutes, seconds or milliseconds from a date");
  }
}

// Patch 98-datetime: plus and minus of a TIMESTAMP and an INTERVAL DAY TO
// SECOND (a constant or a column, on either side of plus), and the difference
// of two TIMESTAMPs, at the millisecond of the TIMESTAMP as the CPU computes
// them.
TEST_F(CudfFilterProjectTest, timestampIntervalArithmeticMatchesVelox) {
  auto data = makeRowVector(
      {"ts", "iv", "ts2"},
      {makeNullableFlatVector<Timestamp>(
           {Timestamp(1'700'000'000, 123'456'789),
            Timestamp(0, 0),
            Timestamp(-1, 500'000'000),
            Timestamp(1'709'164'800, 999'999'999),
            std::nullopt}),
       makeNullableFlatVector<int64_t>(
           {kMillisInDay, -90 * kMillisInMinute, 1, std::nullopt, kMillisInHour},
           INTERVAL_DAY_TIME()),
       makeNullableFlatVector<Timestamp>(
           {Timestamp(1'700'086'400, 0),
            Timestamp(1, 0),
            Timestamp(0, 0),
            std::nullopt,
            Timestamp(-86'400, 0)})});
  const auto field = [](const TypePtr& type,
                        const std::string& name) -> core::TypedExprPtr {
    return std::make_shared<core::FieldAccessTypedExpr>(type, name);
  };
  const auto interval = [](const Variant& millis) -> core::TypedExprPtr {
    return std::make_shared<core::ConstantTypedExpr>(
        INTERVAL_DAY_TIME(), millis);
  };
  const auto call = [](const TypePtr& type,
                       const std::string& name,
                       const core::TypedExprPtr& left,
                       const core::TypedExprPtr& right) -> core::TypedExprPtr {
    return std::make_shared<core::CallTypedExpr>(
        type, std::vector<core::TypedExprPtr>{left, right}, name);
  };
  auto plan =
      PlanBuilder()
          .values({data})
          .projectExpressions(
              {call(
                   TIMESTAMP(),
                   "plus",
                   field(TIMESTAMP(), "ts"),
                   interval(Variant(static_cast<int64_t>(kMillisInDay)))),
               call(
                   TIMESTAMP(),
                   "minus",
                   field(TIMESTAMP(), "ts"),
                   interval(Variant(static_cast<int64_t>(90 * kMillisInMinute)))),
               call(
                   TIMESTAMP(),
                   "plus",
                   interval(Variant(static_cast<int64_t>(1))),
                   field(TIMESTAMP(), "ts")),
               call(
                   TIMESTAMP(),
                   "plus",
                   field(TIMESTAMP(), "ts"),
                   field(INTERVAL_DAY_TIME(), "iv")),
               call(
                   TIMESTAMP(),
                   "minus",
                   field(TIMESTAMP(), "ts"),
                   field(INTERVAL_DAY_TIME(), "iv")),
               call(
                   TIMESTAMP(),
                   "plus",
                   field(INTERVAL_DAY_TIME(), "iv"),
                   field(TIMESTAMP(), "ts")),
               call(
                   INTERVAL_DAY_TIME(),
                   "minus",
                   field(TIMESTAMP(), "ts"),
                   field(TIMESTAMP(), "ts2")),
               call(
                   INTERVAL_DAY_TIME(),
                   "minus",
                   field(TIMESTAMP(), "ts2"),
                   field(TIMESTAMP(), "ts")),
               call(
                   TIMESTAMP(),
                   "minus",
                   field(TIMESTAMP(), "ts"),
                   interval(Variant::null(TypeKind::BIGINT)))})
          .planNode();
  assertPlanMatchesVelox(plan);
}

// Patch 98-datetime: plus and minus of a TIMESTAMP WITH TIME ZONE and an
// INTERVAL DAY TO SECOND shift the UTC instant and keep the zone key; the
// difference of two zoned values is an INTERVAL DAY TO SECOND.
TEST_F(
    CudfFilterProjectTest,
    timestampWithTimeZoneIntervalArithmeticMatchesVelox) {
  auto data = makeRowVector(
      {"a", "b", "iv"},
      {makeNullableFlatVector<double>(
           {1'700'000'000.123, 0.0, -0.001, std::nullopt, 1'609'459'200.0}),
       makeNullableFlatVector<double>(
           {1'700'086'400.0, 1.0, std::nullopt, 0.0, 1'609'459'199.999}),
       makeNullableFlatVector<int64_t>(
           {kMillisInDay, -90 * kMillisInMinute, 1, std::nullopt, kMillisInHour},
           INTERVAL_DAY_TIME())});
  const auto zonedType = TIMESTAMP_WITH_TIME_ZONE();
  const auto field = [](const TypePtr& type,
                        const std::string& name) -> core::TypedExprPtr {
    return std::make_shared<core::FieldAccessTypedExpr>(type, name);
  };
  const auto zoned = [&](const std::string& name,
                         const std::string& zone) -> core::TypedExprPtr {
    return std::make_shared<core::CallTypedExpr>(
        zonedType,
        std::vector<core::TypedExprPtr>{
            field(DOUBLE(), name),
            std::make_shared<core::ConstantTypedExpr>(VARCHAR(), variant(zone))},
        "from_unixtime");
  };
  const auto interval = [](const Variant& millis) -> core::TypedExprPtr {
    return std::make_shared<core::ConstantTypedExpr>(
        INTERVAL_DAY_TIME(), millis);
  };
  const auto call = [](const TypePtr& type,
                       const std::string& name,
                       const core::TypedExprPtr& left,
                       const core::TypedExprPtr& right) -> core::TypedExprPtr {
    return std::make_shared<core::CallTypedExpr>(
        type, std::vector<core::TypedExprPtr>{left, right}, name);
  };
  auto plan =
      PlanBuilder()
          .values({data})
          .projectExpressions(
              {call(
                   zonedType,
                   "plus",
                   zoned("a", "Asia/Kolkata"),
                   interval(Variant(static_cast<int64_t>(kMillisInDay)))),
               call(
                   zonedType,
                   "minus",
                   zoned("a", "America/Los_Angeles"),
                   interval(Variant(static_cast<int64_t>(90 * kMillisInMinute)))),
               call(
                   zonedType,
                   "plus",
                   interval(Variant(static_cast<int64_t>(1))),
                   zoned("a", "UTC")),
               call(
                   zonedType,
                   "plus",
                   zoned("a", "Asia/Kolkata"),
                   field(INTERVAL_DAY_TIME(), "iv")),
               call(
                   zonedType,
                   "minus",
                   zoned("b", "Europe/Berlin"),
                   field(INTERVAL_DAY_TIME(), "iv")),
               call(
                   INTERVAL_DAY_TIME(),
                   "minus",
                   zoned("a", "Asia/Kolkata"),
                   zoned("b", "UTC")),
               call(
                   INTERVAL_DAY_TIME(),
                   "minus",
                   zoned("b", "UTC"),
                   zoned("a", "America/Los_Angeles"))})
          .planNode();
  auto cudfResult = runPlan(plan);
  cudf_velox::unregisterCudf();
  auto veloxResult = runPlan(plan);
  cudf_velox::registerCudf();
  facebook::velox::test::assertEqualVectors(veloxResult, cudfResult);
  // The shifted values keep the zone key of their input.
  for (auto column : {0, 1, 2, 3, 4}) {
    SCOPED_TRACE(column);
    assertPackedValuesEqual(
        veloxResult->childAt(column), cudfResult->childAt(column));
  }
}

TEST_F(CudfFilterProjectTest, dateAddDateConstantValue) {
  auto data = makeRowVector(
      {"event_date"},
      {makeNullableFlatVector<int32_t>(
          {toDateDays("2019-02-28"),
           toDateDays("2019-01-30"),
           toDateDays("2019-11-30"),
           toDateDays("2020-02-29"),
           std::nullopt},
          DATE())});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "date_add('day', 1, event_date) AS plus_day",
      "date_add('week', 1, event_date) AS plus_week",
      "date_add('month', 13, event_date) AS plus_month",
      "date_add('quarter', 1, event_date) AS plus_quarter",
      "date_add('year', 1, event_date) AS plus_year",
      "date_add('day', -366, event_date) AS minus_day"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, dateAddDateColumnValue) {
  auto data = makeRowVector(
      {"event_date", "amount"},
      {makeNullableFlatVector<int32_t>(
           {toDateDays("2019-02-28"),
            toDateDays("2019-01-30"),
            toDateDays("2020-02-29"),
            std::nullopt,
            toDateDays("2025-01-15")},
           DATE()),
       makeNullableFlatVector<int64_t>({1, 13, -1, 2, std::nullopt})});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "date_add('day', amount, event_date) AS plus_day",
      "date_add('week', amount, event_date) AS plus_week",
      "date_add('month', amount, event_date) AS plus_month",
      "date_add('quarter', amount, event_date) AS plus_quarter",
      "date_add('year', amount, event_date) AS plus_year",
      "date_add('week', amount, DATE '2020-01-31') AS literal_date_week",
      "date_add('month', amount, DATE '2020-01-31') AS literal_date_month"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, dateAddDateNullLiteralValue) {
  auto data = makeRowVector(
      {"event_date"},
      {makeFlatVector<int32_t>(
          {toDateDays("2020-01-01"),
           toDateDays("2020-06-15"),
           toDateDays("2020-12-31")},
          DATE())});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "date_add('day', CAST(NULL AS BIGINT), event_date) AS plus_day",
      "date_add('year', CAST(NULL AS BIGINT), event_date) AS plus_year"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, dateAddDateNullLiteralDate) {
  auto data = makeRowVector({"amount"}, {makeFlatVector<int64_t>({1, 13, -1})});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "date_add('day', amount, CAST(NULL AS DATE)) AS plus_day",
      "date_add('month', amount, CAST(NULL AS DATE)) AS plus_month"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, dateAddDateLiteralValueOutOfRange) {
  // Literal value that exceeds int32 range; checked at eval time by
  // checkedScaleValue -> checkValueInInt32Range.
  auto data = makeRowVector(
      {"event_date"},
      {makeFlatVector<int32_t>({toDateDays("2020-01-01")}, DATE())});
  std::vector<RowVectorPtr> vectors{data};

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"date_add('day', 2147483648, event_date) AS r"})
                  .planNode();
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).copyResults(pool()),
      "date_add value is out of range");
}

TEST_F(CudfFilterProjectTest, dateAddDateColumnValueOutOfRange) {
  // Column value that exceeds int32 range; checked at eval time by
  // checkValueRange on the GPU.
  auto data = makeRowVector(
      {"event_date", "amount"},
      {makeFlatVector<int32_t>(
           {toDateDays("2020-01-01"), toDateDays("2020-12-31")}, DATE()),
       makeFlatVector<int64_t>({1, std::numeric_limits<int64_t>::max()})});
  std::vector<RowVectorPtr> vectors{data};

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"date_add('day', amount, event_date) AS r"})
                  .planNode();
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).copyResults(pool()),
      "date_add value is out of range");
}

TEST_F(CudfFilterProjectTest, dateAddDateNullDateSkipsValueRangeCheck) {
  auto data = makeRowVector(
      {"event_date", "amount"},
      {makeNullableFlatVector<int32_t>(
           {toDateDays("2020-01-01"), std::nullopt, std::nullopt}, DATE()),
       makeFlatVector<int64_t>(
           {1,
            std::numeric_limits<int64_t>::max(),
            std::numeric_limits<int64_t>::min()})});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "date_add('day', amount, event_date) AS plus_day",
      "date_add('month', amount, event_date) AS plus_month"};
  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, dateAddDateScaledOverflowMatchesVelox) {
  constexpr int64_t kPositiveWeekOverflow =
      std::numeric_limits<int32_t>::max() / 7LL + 1;
  constexpr int64_t kNegativeWeekOverflow =
      std::numeric_limits<int32_t>::min() / 7LL - 1;

  auto data = makeRowVector(
      {"event_date", "amount"},
      {makeFlatVector<int32_t>({0, 0}, DATE()),
       makeFlatVector<int64_t>(
           {kPositiveWeekOverflow, kNegativeWeekOverflow})});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "date_add('week', amount, event_date) AS column_value",
      "date_add('week', 306783379, event_date) AS positive_literal",
      "date_add('week', -306783379, event_date) AS negative_literal"};
  assertProjectMatchesVelox(vectors, projections);
}

// Patch 98-datetime: date_add over a TIMESTAMP in every unit, with a constant
// and with a column value: the fixed units shift the ticks, the calendar
// units move the month and clamp the day, as the CPU does without a session
// time zone.
TEST_F(CudfFilterProjectTest, dateAddTimestampMatchesVelox) {
  auto data = makeRowVector(
      {"event_ts", "amount"},
      {makeNullableFlatVector<Timestamp>(
           {Timestamp(1'706'745'599, 999'999'999), // 2024-01-31 23:59:59.999999999
            Timestamp(1'709'164'800, 123'000'000), // 2024-02-29 00:00:00.123
            Timestamp(1'735'689'599, 0), // 2024-12-31 23:59:59
            Timestamp(0, 0),
            Timestamp(-86'400, 1'000), // 1969-12-31 00:00:00.000001
            std::nullopt,
            Timestamp(1'700'000'000, 0)}),
       makeNullableFlatVector<int64_t>({1, -1, 13, 0, 400, 7, std::nullopt})});
  assertProjectMatchesVelox(
      {data},
      {"date_add('millisecond', 1500, event_ts) AS ms",
       "date_add('second', -3661, event_ts) AS s",
       "date_add('minute', 90, event_ts) AS mi",
       "date_add('hour', -36, event_ts) AS h",
       "date_add('day', 1, event_ts) AS d",
       "date_add('DAY', -6, event_ts) AS d6",
       "date_add('week', 2, event_ts) AS w",
       "date_add('month', 1, event_ts) AS mo",
       "date_add('quarter', -1, event_ts) AS q",
       "date_add('year', 1, event_ts) AS y",
       "date_add('day', amount, event_ts) AS dc",
       "date_add('hour', amount, event_ts) AS hc",
       "date_add('month', amount, event_ts) AS moc",
       "date_add('day', amount, TIMESTAMP '2024-02-29 12:34:56') AS dl"});
}

// Patch 98-datetime: date_diff over TIMESTAMPs in the time units and in days
// and weeks, column against column and against a constant on either side:
// the difference of the values at their milliseconds, rounded toward zero.
TEST_F(CudfFilterProjectTest, dateDiffTimestampMatchesVelox) {
  auto data = makeRowVector(
      {"a", "b"},
      {makeNullableFlatVector<Timestamp>(
           {Timestamp(1'700'000'000, 0),
            Timestamp(0, 999'999'999),
            Timestamp(-1, 500'000'000),
            Timestamp(1'609'459'200, 123'000'000),
            Timestamp(1'735'689'599, 0),
            std::nullopt,
            Timestamp(86'400, 0)}),
       makeNullableFlatVector<Timestamp>(
           {Timestamp(1'700'086'400, 1'000'000),
            Timestamp(0, 0),
            Timestamp(0, 0),
            Timestamp(1'609'459'200, 122'000'000),
            std::nullopt,
            Timestamp(0, 0),
            Timestamp(0, 0)})});
  assertProjectMatchesVelox(
      {data},
      {"date_diff('millisecond', a, b) AS ms",
       "date_diff('second', a, b) AS s",
       "date_diff('minute', a, b) AS mi",
       "date_diff('hour', a, b) AS h",
       "date_diff('day', a, b) AS d",
       "date_diff('DAY', b, a) AS d2",
       "date_diff('week', a, b) AS w",
       "date_diff('day', TIMESTAMP '2024-01-01 00:00:00', a) AS dl",
       "date_diff('hour', a, TIMESTAMP '2024-01-01 00:00:00') AS hr",
       "date_diff('second', a, a) AS zero"});
}

// Patch 98-datetime: date_diff over DATEs in days and weeks, with the
// floor(date_diff / 7) * 7 window arithmetic of the workload (floor of an
// integer is the integer, see optimizeForCudf()).
TEST_F(CudfFilterProjectTest, dateDiffDateMatchesVelox) {
  auto data = makeRowVector(
      {"a", "b"},
      {makeNullableFlatVector<int32_t>(
           {toDateDays("2026-10-05"),
            toDateDays("2026-09-30"),
            toDateDays("2026-09-29"),
            toDateDays("1969-12-31"),
            std::nullopt,
            toDateDays("2027-01-01")},
           DATE()),
       makeNullableFlatVector<int32_t>(
           {toDateDays("2026-10-07"),
            toDateDays("2026-10-14"),
            toDateDays("2026-09-30"),
            toDateDays("1970-01-01"),
            toDateDays("2026-10-01"),
            std::nullopt},
           DATE())});
  assertProjectMatchesVelox(
      {data},
      {"date_diff('day', a, b) AS d",
       "date_diff('week', a, b) AS w",
       "date_diff('week', b, a) AS w2",
       "date_diff('day', DATE '2026-09-30', a) AS dl",
       "date_diff('day', a, DATE '2026-09-30') AS dr",
       "floor(date_diff('day', DATE '2026-09-30', a) / 7) AS weeks",
       "cast(floor(date_diff('day', DATE '2026-09-30', a) / 7) * 7 as integer) "
       "AS days7",
       "date_add('day', cast(floor(date_diff('day', DATE '2026-09-30', a) / 7) "
       "* 7 as integer), DATE '2026-09-30') AS window_start",
       "date_add('day', cast(floor(date_diff('day', DATE '2026-09-30', a) / 7) "
       "* 7 + 6 as integer), DATE '2026-09-30') AS window_end"});
}

// Patch 98-datetime: date_diff over TIMESTAMP WITH TIME ZONE values in the
// time units compares the UTC instants, whatever the zones.
TEST_F(CudfFilterProjectTest, dateDiffTimestampWithTimeZoneMatchesVelox) {
  auto data = makeRowVector(
      {"a", "b"},
      {makeNullableFlatVector<double>(
           {1'700'000'000.0, 0.0, 1'609'459'200.5, std::nullopt, 86'400.0}),
       makeNullableFlatVector<double>(
           {1'700'086'400.25, 1.0, 1'609'459'199.0, 0.0, std::nullopt})});
  assertProjectMatchesVelox(
      {data},
      {"date_diff('millisecond', from_unixtime(a, 'UTC'), from_unixtime(b, "
       "'America/Los_Angeles')) AS ms",
       "date_diff('second', from_unixtime(a, 'Asia/Kolkata'), "
       "from_unixtime(b, 'UTC')) AS s",
       "date_diff('minute', from_unixtime(a, 'UTC'), from_unixtime(b, 'UTC')) "
       "AS mi",
       "date_diff('hour', from_unixtime(b, 'UTC'), from_unixtime(a, "
       "'Europe/Berlin')) AS h",
       "date_diff('second', cast(TIMESTAMP '2024-01-01 00:00:00' as timestamp "
       "with time zone), from_unixtime(a, 'Asia/Kolkata')) AS sl",
       "date_diff('millisecond', from_unixtime(a, 'UTC'), cast(TIMESTAMP "
       "'2024-01-01 00:00:00' as timestamp with time zone)) AS msr"});
}

TEST_F(CudfFilterProjectTest, dateTruncTimestampUnits) {
  auto vectors = makeTimestampExtractVectors();
  const std::vector<std::string> projections{
      "date_trunc('second', event_ts) AS second",
      "date_trunc('minute', event_ts) AS minute",
      "date_trunc('hour', event_ts) AS hour",
      "date_trunc('day', event_ts) AS day",
      "date_trunc('week', event_ts) AS week",
      "date_trunc('month', event_ts) AS month",
      "date_trunc('quarter', event_ts) AS quarter",
      "date_trunc('year', event_ts) AS year"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, dateTruncDateUnits) {
  auto vectors = makeTimestampExtractVectors();
  const std::vector<std::string> projections{
      "date_trunc('day', event_date) AS day",
      "date_trunc('week', event_date) AS week",
      "date_trunc('month', event_date) AS month",
      "date_trunc('quarter', event_date) AS quarter",
      "date_trunc('year', event_date) AS year"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, dateTruncGroupByOrderBy) {
  auto vectors = makeTimestampExtractVectors();
  const std::vector<std::string> projections{
      "date_trunc('day', event_ts) AS day",
      "date_trunc('month', event_ts) AS month",
      "date_trunc('year', event_ts) AS year"};
  const std::vector<std::string> groupingKeys{"year", "month", "day"};
  const std::vector<std::string> orderByKeys{
      "year ASC NULLS LAST", "month ASC NULLS LAST", "day ASC NULLS LAST"};

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project(projections)
                  .singleAggregation(groupingKeys, {"count(1) AS events"})
                  .orderBy(orderByKeys, false)
                  .planNode();

  assertPlanMatchesVelox(plan);
}

TEST_F(CudfFilterProjectTest, fromUnixtimeMatchesVelox) {
  // Whole seconds, fractions that round down and up, the half-millisecond,
  // the fraction that rolls into the next second, negatives, NaN and NULL,
  // under every unit that holds a millisecond.
  auto input = makeRowVector(
      {"seconds"},
      {makeNullableFlatVector<double>({
          0.0,
          1.0,
          -1.0,
          1736942461.123,
          0.5,
          0.0005,
          0.9995,
          -0.5,
          -1.0005,
          0.0001,
          std::numeric_limits<double>::quiet_NaN(),
          std::nullopt,
      })});
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  for (const auto unit :
       {cudf::type_id::TIMESTAMP_MILLISECONDS,
        cudf::type_id::TIMESTAMP_MICROSECONDS,
        cudf::type_id::TIMESTAMP_NANOSECONDS}) {
    SCOPED_TRACE("unit=" + std::to_string(static_cast<int32_t>(unit)));
    config.timestampUnit = unit;
    assertProjectMatchesVelox(
        {input},
        {"from_unixtime(seconds) AS ts",
         "to_unixtime(from_unixtime(seconds)) AS round_trip"});
  }
}

TEST_F(CudfFilterProjectTest, fromUnixtimeBeyondRange) {
  // The millisecond unit holds every CPU result. The microsecond and
  // nanosecond units hold less: a row inside the range matches the CPU, and a
  // row past it fails with a user error. The nanosecond rows are the last
  // millisecond in range and the first past it; the microsecond rows sit a
  // second on either side, since doubles there are 2 ms apart.
  constexpr double kInfinity = std::numeric_limits<double>::infinity();
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  auto makeInput = [&](const std::vector<double>& seconds) {
    return makeRowVector({"seconds"}, {makeFlatVector<double>(seconds)});
  };
  // A null row never reaches the kernel, whatever value its slot holds.
  auto nullSlotPastRange = makeFlatVector<double>({1e300, 0.0});
  nullSlotPastRange->setNull(0, true);
  auto nullRowInput = makeRowVector({"seconds"}, {nullSlotPastRange});
  auto assertOutOfRange = [&](double seconds, std::string_view unitName) {
    SCOPED_TRACE(fmt::format("unit={} seconds={}", unitName, seconds));
    auto input = makeRowVector(
        {"seconds"},
        {makeNullableFlatVector<double>({std::nullopt, 0.0, seconds})});
    auto plan = PlanBuilder()
                    .values({input})
                    .project({"from_unixtime(seconds) AS ts"})
                    .planNode();
    VELOX_ASSERT_USER_THROW(
        AssertQueryBuilder(plan).copyResults(pool()),
        fmt::format(
            "from_unixtime result is out of range for the cuDF timestamp "
            "unit set by cudf.timestamp_unit: {}",
            unitName));
  };

  config.timestampUnit = cudf::type_id::TIMESTAMP_MILLISECONDS;
  assertProjectMatchesVelox(
      {makeInput(
           {kInfinity,
            -kInfinity,
            1e300,
            -1e300,
            1e10,
            9'223'372'036'855.0,
            -9'223'372'036'855.0}),
       nullRowInput},
      {"from_unixtime(seconds) AS ts"});

  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
  assertProjectMatchesVelox(
      {makeInput({9'223'372'036'854.0, -9'223'372'036'854.0, 1e10}),
       nullRowInput},
      {"from_unixtime(seconds) AS ts"});
  for (const double seconds :
       {9'223'372'036'855.0,
        -9'223'372'036'855.0,
        1e300,
        -1e300,
        kInfinity,
        -kInfinity}) {
    assertOutOfRange(seconds, "us");
  }

  config.timestampUnit = cudf::type_id::TIMESTAMP_NANOSECONDS;
  assertProjectMatchesVelox(
      {makeInput({9'223'372'036.854, -9'223'372'036.854}), nullRowInput},
      {"from_unixtime(seconds) AS ts"});
  for (const double seconds :
       {9'223'372'036.855,
        -9'223'372'036.855,
        1e10,
        1e300,
        -1e300,
        kInfinity,
        -kInfinity}) {
    assertOutOfRange(seconds, "ns");
  }
}

// Patch 128: try(from_unixtime(x)) runs on the GPU as from_unixtime(x) where
// the kernel cannot fail the batch: the CPU's fromUnixtime(double) raises on
// no row (NaN is the epoch, a value past Timestamp::kMaxSeconds or
// kMinSeconds clamps, so do the infinities), and in the millisecond unit the
// kernel holds every such value. In the microsecond and nanosecond units a
// DOUBLE column keeps its try, and the plan is refused under
// allowCpuFallback=false: a value past the unit's range fails the batch where
// the CPU's try gives the clamped value. A cast of an integer expression the
// interval analysis bounds within the unit (a % 1000000000, inside the
// nanosecond bound of 9,223,372,036 s) runs in every unit. The cast to DATE
// takes in-range values only: the CPU narrows the day to int32 with no range
// check, so the clamped extremes would compare two wraparounds.
TEST_F(CudfFilterProjectTest, fromUnixtimeTotalUnderTry) {
  constexpr double kInfinity = std::numeric_limits<double>::infinity();
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  auto seconds = makeRowVector(
      {"seconds"},
      {makeNullableFlatVector<double>(
          {std::numeric_limits<double>::quiet_NaN(),
           kInfinity,
           -kInfinity,
           1e300,
           -1e300,
           0.0,
           1.5,
           1e10,
           std::nullopt})});
  auto inRange = makeRowVector(
      {"seconds"},
      {makeNullableFlatVector<double>({0.0, 1.5, 1e10, std::nullopt})});
  auto bigints = makeRowVector(
      {"a"},
      {makeNullableFlatVector<int64_t>(
          {std::numeric_limits<int64_t>::min(),
           -1,
           0,
           std::numeric_limits<int64_t>::max(),
           std::nullopt})});
  const std::string boundedCast =
      "try(from_unixtime(cast(a % 1000000000 as double))) AS ts";

  config.timestampUnit = cudf::type_id::TIMESTAMP_MILLISECONDS;
  assertProjectMatchesVelox({seconds}, {"try(from_unixtime(seconds)) AS ts"});
  assertProjectMatchesVelox(
      {inRange}, {"try(cast(from_unixtime(seconds) as date)) AS d"});
  assertProjectMatchesVelox({bigints}, {boundedCast});

  for (const auto unit :
       {cudf::type_id::TIMESTAMP_MICROSECONDS,
        cudf::type_id::TIMESTAMP_NANOSECONDS}) {
    SCOPED_TRACE("unit=" + std::to_string(static_cast<int32_t>(unit)));
    config.timestampUnit = unit;
    auto plan = PlanBuilder()
                    .values({inRange})
                    .project({"try(from_unixtime(seconds)) AS ts"})
                    .planNode();
    VELOX_ASSERT_THROW(runPlan(plan), "Replacement with cuDF operator failed");
    assertProjectMatchesVelox({bigints}, {boundedCast});
  }
}

TEST_F(CudfFilterProjectTest, fromUnixtimeSecondsUnit) {
  // The seconds unit keeps the floor of the seconds of the CPU's millisecond
  // timestamp, so a fraction is dropped after the rounding and the rollover,
  // and the pinned extremes are Timestamp::kMaxSeconds and kMinSeconds.
  constexpr double kInfinity = std::numeric_limits<double>::infinity();
  auto input = makeRowVector(
      {"seconds"},
      {makeNullableFlatVector<double>({
          0.0,
          1.0,
          -1.0,
          1.5,
          -0.5,
          0.9995,
          std::numeric_limits<double>::quiet_NaN(),
          kInfinity,
          -kInfinity,
          1e300,
          std::nullopt,
      })});
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  config.timestampUnit = cudf::type_id::TIMESTAMP_SECONDS;
  auto expected = makeRowVector({makeNullableFlatVector<Timestamp>(
      {Timestamp(0, 0),
       Timestamp(1, 0),
       Timestamp(-1, 0),
       Timestamp(1, 0),
       Timestamp(-1, 0),
       Timestamp(1, 0),
       Timestamp(0, 0),
       Timestamp(Timestamp::kMaxSeconds, 0),
       Timestamp(Timestamp::kMinSeconds, 0),
       Timestamp(Timestamp::kMaxSeconds, 0),
       std::nullopt},
      TIMESTAMP())});
  auto plan = PlanBuilder()
                  .values({input})
                  .project({"from_unixtime(seconds) AS ts"})
                  .planNode();
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(CudfFilterProjectTest, toUnixtimeMatchesVelox) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };

  // Whole seconds, which every unit carries exactly.
  auto wholeSeconds = makeRowVector(
      {"event_ts"},
      {makeNullableFlatVector<Timestamp>(
          {Timestamp(-14400, 0),
           Timestamp(-1, 0),
           Timestamp(0, 0),
           Timestamp(1609459200, 0),
           std::nullopt},
          TIMESTAMP())});
  for (const auto unit :
       {cudf::type_id::TIMESTAMP_SECONDS,
        cudf::type_id::TIMESTAMP_MILLISECONDS,
        cudf::type_id::TIMESTAMP_MICROSECONDS,
        cudf::type_id::TIMESTAMP_NANOSECONDS}) {
    SCOPED_TRACE("unit=" + std::to_string(static_cast<int32_t>(unit)));
    config.timestampUnit = unit;
    assertProjectMatchesVelox(
        {wholeSeconds}, {"to_unixtime(event_ts) AS seconds"});
  }

  // The fixture timestamps are whole milliseconds, which the millisecond and
  // finer units carry exactly.
  auto vectors = makeTimestampExtractVectors();
  for (const auto unit :
       {cudf::type_id::TIMESTAMP_MILLISECONDS,
        cudf::type_id::TIMESTAMP_MICROSECONDS,
        cudf::type_id::TIMESTAMP_NANOSECONDS}) {
    SCOPED_TRACE("unit=" + std::to_string(static_cast<int32_t>(unit)));
    config.timestampUnit = unit;
    assertProjectMatchesVelox(vectors, {"to_unixtime(event_ts) AS seconds"});
  }
}

TEST_F(CudfFilterProjectTest, toUnixtimeNanosecondFractions) {
  // Under the nanosecond unit a sub-millisecond fraction reaches the GPU.
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  config.timestampUnit = cudf::type_id::TIMESTAMP_NANOSECONDS;
  auto input = makeRowVector(
      {"ts"},
      {makeNullableFlatVector<Timestamp>(
          {Timestamp(1, 999'999'999),
           Timestamp(-1, 1),
           Timestamp(0, 1),
           Timestamp(-1, 999'999'999),
           std::nullopt},
          TIMESTAMP())});
  assertProjectMatchesVelox({input}, {"to_unixtime(ts) AS seconds"});
}

// The cast to TIMESTAMP WITH TIME ZONE and at_timezone over it match the CPU
// under every unit that holds a millisecond: the millisecond floors toward
// minus infinity for a negative timestamp and the finer digits drop. The
// packed values are also checked bit for bit, since the type compares
// instants alone.
TEST_F(CudfFilterProjectTest, castToTimestampWithTimeZoneMatchesVelox) {
  const std::vector<std::optional<Timestamp>> timestamps{
      Timestamp(0, 0),
      Timestamp(1, 999'999'999),
      Timestamp(-1, 999'000'000),
      Timestamp(-1, 999'999'999),
      Timestamp(-2, 1),
      Timestamp(1'736'942'461, 123'456'789),
      Timestamp(-2'208'988'800, 0), // 1900-01-01
      Timestamp(7'258'118'400, 0), // 2200-01-01
      std::nullopt,
  };
  auto input =
      makeRowVector({"ts"}, {makeNullableFlatVector<Timestamp>(timestamps)});
  auto plan =
      PlanBuilder()
          .values({input})
          .project(
              {"cast(ts as timestamp with time zone) AS zoned",
               "at_timezone(cast(ts as timestamp with time zone), "
               "'Asia/Hong_Kong') AS hkt",
               "at_timezone(cast(ts as timestamp with time zone), '-08:00') "
               "AS behind"})
          .planNode();
  const auto packAll = [&](TimeZoneKey zone) {
    std::vector<std::optional<int64_t>> packed;
    for (const auto& ts : timestamps) {
      packed.push_back(
          ts.has_value() ? std::make_optional(pack(ts->toMillis(), zone))
                         : std::nullopt);
    }
    return makeNullableFlatVector<int64_t>(packed, TIMESTAMP_WITH_TIME_ZONE());
  };
  const auto hongKong = tz::getTimeZoneID("Asia/Hong_Kong");
  const auto behindUtc = tz::getTimeZoneID("-08:00");

  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  for (const auto unit :
       {cudf::type_id::TIMESTAMP_MILLISECONDS,
        cudf::type_id::TIMESTAMP_MICROSECONDS,
        cudf::type_id::TIMESTAMP_NANOSECONDS}) {
    SCOPED_TRACE("unit=" + std::to_string(static_cast<int32_t>(unit)));
    config.timestampUnit = unit;
    assertPlanMatchesVelox(plan);
    auto result = runPlan(plan);
    assertPackedValuesEqual(packAll(0), result->childAt(0));
    assertPackedValuesEqual(packAll(hongKong), result->childAt(1));
    assertPackedValuesEqual(packAll(behindUtc), result->childAt(2));
  }
}

// Patch 60: the casts from TIMESTAMP WITH TIME ZONE to TIMESTAMP and DATE give
// the local wall time of the value's own zone, as the CPU does: a fixed-offset
// zone, zones with daylight saving on both sides of their transitions, the
// UTC key of the plain cast, and instants before 1900 and after 2100.
TEST_F(CudfFilterProjectTest, castFromTimestampWithTimeZoneMatchesVelox) {
  const std::vector<std::optional<Timestamp>> timestamps{
      Timestamp(0, 0),
      Timestamp(-1, 999'000'000),
      Timestamp(1'609'459'200, 0), // 2021-01-01T00:00:00Z
      Timestamp(1'625'097'600, 123'000'000), // 2021-07-01T00:00:00.123Z
      Timestamp(1'615'712'399, 0), // 2021-03-14T09:59:59Z (LA still PST)
      Timestamp(1'615'712'400, 0), // 2021-03-14T10:00:00Z (LA now PDT)
      Timestamp(1'636'275'599, 0), // 2021-11-07T08:59:59Z (LA still PDT)
      Timestamp(1'636'275'600, 0), // 2021-11-07T09:00:00Z (LA now PST)
      Timestamp(1'616'893'199, 0), // 2021-03-28T00:59:59Z (Berlin CET)
      Timestamp(1'616'893'200, 0), // 2021-03-28T01:00:00Z (Berlin CEST)
      Timestamp(1'609'477'200, 0), // 2021-01-01T05:00:00Z
      Timestamp(1'609'479'000, 0), // 2021-01-01T05:30:00Z (Kolkata midnight)
      Timestamp(-2'208'988'800, 0), // 1900-01-01
      Timestamp(4'133'980'800, 0), // 2101-01-01
      std::nullopt,
  };
  auto input =
      makeRowVector({"ts"}, {makeNullableFlatVector<Timestamp>(timestamps)});
  const std::string zoned = "cast(ts as timestamp with time zone)";
  auto plan = PlanBuilder()
                  .values({input})
                  .project(
                      {"cast(" + zoned + " as timestamp) AS utc_ts",
                       "cast(" + zoned + " as date) AS utc_d",
                       "cast(at_timezone(" + zoned +
                           ", 'America/Los_Angeles') as timestamp) AS la_ts",
                       "cast(at_timezone(" + zoned +
                           ", 'America/Los_Angeles') as date) AS la_d",
                       "cast(at_timezone(" + zoned +
                           ", 'Europe/Berlin') as date) AS berlin_d",
                       "cast(at_timezone(" + zoned +
                           ", 'Asia/Kolkata') as date) AS kolkata_d",
                       "cast(at_timezone(" + zoned +
                           ", 'Asia/Kolkata') as timestamp) AS kolkata_ts",
                       "cast(at_timezone(" + zoned +
                           ", '-08:00') as timestamp) AS behind_ts"})
                  .planNode();

  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  for (const auto unit :
       {cudf::type_id::TIMESTAMP_MILLISECONDS,
        cudf::type_id::TIMESTAMP_MICROSECONDS,
        cudf::type_id::TIMESTAMP_NANOSECONDS}) {
    SCOPED_TRACE("unit=" + std::to_string(static_cast<int32_t>(unit)));
    config.timestampUnit = unit;
    assertPlanMatchesVelox(plan);
  }
}

// Patch 60: comparisons of two TIMESTAMP WITH TIME ZONE values compare the
// instant alone, whatever zones the two sides carry, with a column on both
// sides or a constant on either.
TEST_F(CudfFilterProjectTest, compareTimestampWithTimeZoneMatchesVelox) {
  auto input = makeRowVector(
      {"a", "b"},
      {makeNullableFlatVector<Timestamp>(
           {Timestamp(0, 0),
            Timestamp(1'609'459'200, 0),
            Timestamp(1'609'459'200, 500'000'000),
            Timestamp(-86'400, 0),
            std::nullopt,
            Timestamp(7, 0)}),
       makeNullableFlatVector<Timestamp>(
           {Timestamp(0, 0),
            Timestamp(1'609'459'201, 0),
            Timestamp(1'609'459'200, 0),
            Timestamp(-86'400, 0),
            Timestamp(1, 0),
            std::nullopt})});
  const std::string za = "cast(a as timestamp with time zone)";
  const std::string zb =
      "at_timezone(cast(b as timestamp with time zone), 'Asia/Kolkata')";
  const std::string zc =
      "cast(cast('2021-01-01 00:00:00' as timestamp) as timestamp with time "
      "zone)";
  auto plan = PlanBuilder()
                  .values({input})
                  .project(
                      {za + " = " + zb + " AS eq",
                       za + " <> " + zb + " AS neq",
                       za + " < " + zb + " AS lt",
                       za + " <= " + zb + " AS lte",
                       za + " > " + zb + " AS gt",
                       za + " >= " + zb + " AS gte",
                       "at_timezone(" + za + ", 'America/Los_Angeles') >= " +
                           zc + " AS gte_const",
                       zc + " > " + zb + " AS const_gt"})
                  .planNode();
  assertPlanMatchesVelox(plan);
}

// A millisecond past the packed range fails the cast on the GPU as on the
// CPU. The microsecond unit holds such a TIMESTAMP; the rows at the edge of
// the range match the CPU and the rows one millisecond past it fail.
TEST_F(CudfFilterProjectTest, castToTimestampWithTimeZoneOverflow) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
  const auto makePlan = [&](const VectorPtr& timestamps) {
    return PlanBuilder()
        .values({makeRowVector({"ts"}, {timestamps})})
        .project({"cast(ts as timestamp with time zone) AS zoned"})
        .planNode();
  };

  // kMaxMillisUtc and kMinMillisUtc, and a null row whose slot holds a value
  // past the range, which neither side evaluates. The slot is written
  // directly: set() clears the null bit, and setNull() on a vector built
  // without nulls leaves its cached null count at 0, which the Arrow export
  // under CudfFromVelox trusts, so the row would reach the GPU as a value.
  auto edgeOfRange = makeNullableFlatVector<Timestamp>(
      {Timestamp(2'251'799'813'685, 247'000'000),
       Timestamp(-2'251'799'813'686, 752'000'000),
       std::nullopt});
  edgeOfRange->mutableRawValues()[2] = Timestamp(3'000'000'000'000, 0);
  assertPlanMatchesVelox(makePlan(edgeOfRange));

  for (const auto& pastRange :
       {Timestamp(2'251'799'813'685, 248'000'000),
        Timestamp(-2'251'799'813'686, 751'000'000),
        Timestamp(3'000'000'000'000, 0)}) {
    SCOPED_TRACE(pastRange.toString());
    auto plan =
        makePlan(makeFlatVector<Timestamp>({Timestamp(0, 0), pastRange}));
    VELOX_ASSERT_USER_THROW(runPlan(plan), "TimestampWithTimeZone overflow");
    cudf_velox::unregisterCudf();
    SCOPE_EXIT {
      cudf_velox::registerCudf();
    };
    VELOX_ASSERT_USER_THROW(runPlan(plan), "TimestampWithTimeZone overflow");
  }
}

// Patch 39: the precompiled kernels of from_unixtime and of the cast to
// TIMESTAMP WITH TIME ZONE raise an out-of-range row through a device flag
// that CudfFilterProject reads without waiting after each batch and waits for
// once at the end of its input, so the error reaches the query whichever
// batch holds the row, with the text of the per-call check it replaces; rows
// all in range over several batches raise nothing and match the CPU.
TEST_F(CudfFilterProjectTest, fromUnixtimeOutOfRangeAcrossBatches) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
  const auto makeBatch =
      [&](const std::vector<std::optional<double>>& seconds) {
        return makeRowVector(
            {"seconds"}, {makeNullableFlatVector<double>(seconds)});
      };
  const auto inRange =
      makeBatch({0.0, 1.5, std::nullopt, -1.0, 1'736'942'461.123});
  const auto pastRange = makeBatch({0.0, 1e300, std::nullopt});
  const auto runBatches = [&](const std::vector<RowVectorPtr>& batches) {
    auto plan = PlanBuilder()
                    .values(batches)
                    .project({"from_unixtime(seconds) AS ts"})
                    .planNode();
    // Each Values batch reaches the GPU on its own.
    return AssertQueryBuilder(plan)
        .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "1")
        .copyResults(pool());
  };
  for (size_t position = 0; position < 3; ++position) {
    SCOPED_TRACE(fmt::format("row past the range in batch {}", position));
    std::vector<RowVectorPtr> batches{inRange, inRange, inRange};
    batches[position] = pastRange;
    VELOX_ASSERT_USER_THROW(
        runBatches(batches),
        "from_unixtime result is out of range for the cuDF timestamp unit "
        "set by cudf.timestamp_unit: us");
  }
  auto cudfResult = runBatches({inRange, inRange, inRange});
  cudf_velox::unregisterCudf();
  auto veloxResult = runBatches({inRange, inRange, inRange});
  cudf_velox::registerCudf();
  facebook::velox::test::assertEqualVectors(veloxResult, cudfResult);
}

TEST_F(
    CudfFilterProjectTest,
    castToTimestampWithTimeZoneOverflowAcrossBatches) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
  const auto makeBatch =
      [&](const std::vector<std::optional<Timestamp>>& timestamps) {
        return makeRowVector(
            {"ts"}, {makeNullableFlatVector<Timestamp>(timestamps)});
      };
  const auto inRange = makeBatch(
      {Timestamp(0, 0),
       Timestamp(-1, 999'999'999),
       std::nullopt,
       Timestamp(1'736'942'461, 123'456'789)});
  const auto pastRange = makeBatch(
      {Timestamp(0, 0), Timestamp(3'000'000'000'000, 0), std::nullopt});
  const auto runBatches = [&](const std::vector<RowVectorPtr>& batches) {
    auto plan = PlanBuilder()
                    .values(batches)
                    .project(
                        {"cast(ts as timestamp with time zone) AS zoned",
                         "at_timezone(cast(ts as timestamp with time zone), "
                         "'Asia/Hong_Kong') AS hkt"})
                    .planNode();
    return AssertQueryBuilder(plan)
        .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "1")
        .copyResults(pool());
  };
  for (size_t position = 0; position < 3; ++position) {
    SCOPED_TRACE(fmt::format("row past the range in batch {}", position));
    std::vector<RowVectorPtr> batches{inRange, inRange, inRange};
    batches[position] = pastRange;
    VELOX_ASSERT_USER_THROW(
        runBatches(batches), "TimestampWithTimeZone overflow");
  }
  auto cudfResult = runBatches({inRange, inRange, inRange});
  cudf_velox::unregisterCudf();
  auto veloxResult = runBatches({inRange, inRange, inRange});
  cudf_velox::registerCudf();
  facebook::velox::test::assertEqualVectors(veloxResult, cudfResult);
  for (auto column = 0; column < 2; ++column) {
    assertPackedValuesEqual(
        veloxResult->childAt(column), cudfResult->childAt(column));
  }
}

// The flag is read through an AST parent too: the comparison is an AST node
// over the precomputed to_unixtime(from_unixtime(seconds)); and through the
// filter of the operator.
TEST_F(CudfFilterProjectTest, fromUnixtimeOutOfRangeUnderAstParent) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
  auto input = makeRowVector(
      {"seconds"},
      {makeNullableFlatVector<double>({0.0, 1e300, std::nullopt, 2.5})});
  const auto* message =
      "from_unixtime result is out of range for the cuDF timestamp unit set "
      "by cudf.timestamp_unit: us";
  auto plan =
      PlanBuilder()
          .values({input})
          .project({"to_unixtime(from_unixtime(seconds)) > 0.0 AS positive"})
          .planNode();
  VELOX_ASSERT_USER_THROW(runPlan(plan), message);
  plan = PlanBuilder()
             .values({input})
             .filter("to_unixtime(from_unixtime(seconds)) > 0.0")
             .project({"seconds"})
             .planNode();
  VELOX_ASSERT_USER_THROW(runPlan(plan), message);
}

// Many blocks of the kernels, with nulls and more than one GPU batch, under
// every unit that holds a millisecond.
TEST_F(CudfFilterProjectTest, fromUnixtimeManyBlocksMatchesVelox) {
  auto input = makeRowVector(
      {"seconds"},
      {makeFlatVector<double>(
          200'000,
          [](auto row) { return (row - 100'000) * 1'234.567891; },
          nullEvery(7))});
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  for (const auto unit :
       {cudf::type_id::TIMESTAMP_MILLISECONDS,
        cudf::type_id::TIMESTAMP_MICROSECONDS,
        cudf::type_id::TIMESTAMP_NANOSECONDS}) {
    SCOPED_TRACE("unit=" + std::to_string(static_cast<int32_t>(unit)));
    config.timestampUnit = unit;
    assertProjectMatchesVelox(
        {input},
        {"from_unixtime(seconds) AS ts",
         "cast(from_unixtime(seconds) as timestamp with time zone) AS zoned",
         "at_timezone(cast(from_unixtime(seconds) as timestamp with time "
         "zone), 'America/Los_Angeles') AS la"});
  }
}

TEST_F(CudfFilterProjectTest, extractTimestampComponents) {
  auto vectors = makeTimestampExtractVectors();
  const std::vector<std::string> projections{
      "year(event_ts) AS year",
      "quarter(event_ts) AS quarter",
      "month(event_ts) AS month",
      "week(event_ts) AS week",
      "week_of_year(event_ts) AS week_of_year",
      "day(event_ts) AS day",
      "day_of_week(event_ts) AS day_of_week",
      "dow(event_ts) AS dow",
      "day_of_year(event_ts) AS day_of_year",
      "doy(event_ts) AS doy",
      "year_of_week(event_ts) AS year_of_week",
      "yow(event_ts) AS yow",
      "hour(event_ts) AS hour",
      "minute(event_ts) AS minute",
      "second(event_ts) AS second",
      "millisecond(event_ts) AS millisecond"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, extractDateComponents) {
  auto vectors = makeTimestampExtractVectors();
  const std::vector<std::string> projections{
      "year(event_date) AS year",
      "quarter(event_date) AS quarter",
      "month(event_date) AS month",
      "week(event_date) AS week",
      "week_of_year(event_date) AS week_of_year",
      "day(event_date) AS day",
      "day_of_week(event_date) AS day_of_week",
      "dow(event_date) AS dow",
      "day_of_year(event_date) AS day_of_year",
      "doy(event_date) AS doy",
      "year_of_week(event_date) AS year_of_week",
      "yow(event_date) AS yow",
      "hour(event_date) AS hour",
      "minute(event_date) AS minute",
      "second(event_date) AS second",
      "millisecond(event_date) AS millisecond"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, extractGroupByOrderBy) {
  auto vectors = makeTimestampExtractVectors();
  const std::vector<std::string> projections{
      "year(event_ts) AS year",
      "quarter(event_ts) AS quarter",
      "month(event_ts) AS month",
      "week(event_ts) AS week",
      "day(event_ts) AS day",
      "day_of_week(event_ts) AS dow",
      "day_of_year(event_ts) AS doy",
      "year_of_week(event_ts) AS yow",
      "hour(event_ts) AS hour",
      "minute(event_ts) AS minute",
      "second(event_ts) AS second",
      "millisecond(event_ts) AS millisecond"};

  const std::vector<std::string> groupingKeys{
      "year",
      "quarter",
      "month",
      "week",
      "day",
      "dow",
      "doy",
      "yow",
      "hour",
      "minute",
      "second",
      "millisecond"};

  std::vector<std::string> orderByKeys;
  orderByKeys.reserve(groupingKeys.size());
  for (const auto& key : groupingKeys) {
    orderByKeys.push_back(key + " ASC NULLS LAST");
  }

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project(projections)
                  .singleAggregation(groupingKeys, {"count(1) AS events"})
                  .orderBy(orderByKeys, false)
                  .planNode();

  assertPlanMatchesVelox(plan);
}

// The result mismatches.
TEST_F(CudfFilterProjectTest, caseWhenOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testCaseWhenOperation(vectors);
}

TEST_F(CudfFilterProjectTest, substrOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testSubstrOperation(vectors);
}

TEST_F(CudfFilterProjectTest, likeOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testLikeOperation(vectors);
}

TEST_F(CudfFilterProjectTest, lessThanOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testLessThanOperation(vectors);
}

TEST_F(CudfFilterProjectTest, greaterThanOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testGreaterThanOperation(vectors);
}

TEST_F(CudfFilterProjectTest, lessThanEqualOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testLessThanEqualOperation(vectors);
}

TEST_F(CudfFilterProjectTest, greaterThanEqualOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testGreaterThanEqualOperation(vectors);
}

TEST_F(CudfFilterProjectTest, notOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testNotOperation(vectors);
}

TEST_F(CudfFilterProjectTest, betweenOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testBetweenOperation(vectors);
}

TEST_F(CudfFilterProjectTest, betweenLiteralAndColumnBounds) {
  auto input = makeRowVector(
      {"value", "lower_bound", "upper_bound"},
      {makeNullableFlatVector<double>({0, 1, 5, 9, 10, std::nullopt, 5, 5}),
       makeNullableFlatVector<double>({1, 1, 1, 1, 1, 1, std::nullopt, 1}),
       makeNullableFlatVector<double>({9, 9, 9, 9, 9, 9, 9, std::nullopt})});
  // Exercise BetweenFunction rather than the AST or JIT evaluator.
  cudf_velox::ensureBuiltinExpressionEvaluatorsRegistered();
  auto& registry = cudf_velox::getCudfExpressionEvaluatorRegistry();
  auto& functionEntry = registry.at("function");
  const auto previousEntry = functionEntry;
  std::atomic<size_t> betweenCreations{0};
  SCOPE_EXIT {
    functionEntry = previousEntry;
  };
  functionEntry.create = [create = previousEntry.create, &betweenCreations](
                             const core::TypedExprPtr& expr,
                             const RowTypePtr& rowType,
                             memory::MemoryPool* pool,
                             const core::QueryConfig& config) {
    auto evaluator = create(expr, rowType, pool, config);
    if (expr->isCallKind() &&
        expr->asUnchecked<core::CallTypedExpr>()->name() == "between") {
      ++betweenCreations;
    }
    return evaluator;
  };
  auto highestPriority = functionEntry.priority;
  for (const auto& [name, entry] : registry) {
    if (entry.priority > highestPriority) {
      highestPriority = entry.priority;
    }
  }
  ASSERT_LT(highestPriority, std::numeric_limits<int>::max());
  functionEntry.priority = highestPriority + 1;

  for (const bool literalLower : {true, false}) {
    for (const bool literalUpper : {true, false}) {
      const auto sql = fmt::format(
          "value BETWEEN {} AND {}",
          literalLower ? "1.0" : "lower_bound",
          literalUpper ? "9.0" : "upper_bound");
      SCOPED_TRACE(sql);
      auto plan = PlanBuilder().values({input}).project({sql}).planNode();
      std::vector<std::optional<bool>> expected{
          false, true, true, true, false, std::nullopt, true, true};
      if (!literalLower) {
        expected[6] = std::nullopt;
      }
      if (!literalUpper) {
        expected[7] = std::nullopt;
      }
      betweenCreations = 0;
      AssertQueryBuilder(plan).assertResults(
          makeRowVector({makeNullableFlatVector<bool>(expected)}));
      ASSERT_GT(betweenCreations.load(), 0);
    }
  }
}

TEST_F(CudfFilterProjectTest, multiInputAndOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testMultiInputAndOperation(vectors);
}

TEST_F(CudfFilterProjectTest, multiInputOrOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testMultiInputOrOperation(vectors);
}

TEST_F(CudfFilterProjectTest, integerInOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testIntegerInOperation(vectors);
}

TEST_F(CudfFilterProjectTest, doubleInOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testDoubleInOperation(vectors);
}

TEST_F(CudfFilterProjectTest, stringInOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testStringInOperation(vectors);
}

TEST_F(CudfFilterProjectTest, mixedInOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testMixedInOperation(vectors);
}

// Patch 145: x IN (<constant list>) of at least
// cudf.in_list_set_membership_min_size values (4), over a VARCHAR or plain
// integer x that reads one input column, is taken by the function evaluator
// as one set-membership kernel (InListFunction) and declined by the AST and
// the JIT. A shorter list, a DOUBLE value and a value over two columns keep
// the equalities, as does every list with the key at 0.
TEST_F(CudfFilterProjectTest, inListSetMembershipSelection) {
  const auto rowType = ROW({
      {"c0", BIGINT()},
      {"c1", VARCHAR()},
      {"c2", DOUBLE()},
      {"c3", BIGINT()},
  });
  auto queryCtx = core::QueryCtx::create();
  const auto isSetMembership = [&](const std::string& sql) {
    auto untyped =
        parse::DuckSqlExpressionsParser(parse::ParseOptions{}).parseExpr(sql);
    return cudf_velox::isInListSetMembership(
        cudf_velox::optimizeForCudf(
            core::Expressions::inferTypes(untyped, rowType, pool()),
            queryCtx.get(),
            pool()));
  };

  EXPECT_TRUE(isSetMembership("c0 IN (1, 2, 3, 4)"));
  EXPECT_TRUE(isSetMembership("c1 IN ('a', 'b', 'c', 'd', 'e')"));
  EXPECT_TRUE(isSetMembership("(c0 + 1) IN (1, 2, 3, 4)"));
  EXPECT_TRUE(isSetMembership("lower(c1) IN ('a', 'b', 'c', 'd')"));
  // Repeated values count: the equalities would compare with each of them.
  EXPECT_TRUE(isSetMembership("c0 IN (7, 7, 7, 7)"));

  EXPECT_FALSE(isSetMembership("c0 IN (1, 2, 3)"));
  EXPECT_FALSE(isSetMembership("c1 IN ('a', 'b')"));
  EXPECT_FALSE(isSetMembership("c2 IN (1.5, 2.5, 3.5, 4.5, 5.5)"));
  EXPECT_FALSE(isSetMembership("(c0 + c3) IN (1, 2, 3, 4)"));
  EXPECT_FALSE(isSetMembership("c0 = 1"));

  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto savedMinSize = config.inListSetMembershipMinSize;
  SCOPE_EXIT {
    config.inListSetMembershipMinSize = savedMinSize;
  };
  config.inListSetMembershipMinSize = 0;
  EXPECT_FALSE(isSetMembership("c0 IN (1, 2, 3, 4)"));
  config.inListSetMembershipMinSize = 2;
  EXPECT_TRUE(isSetMembership("c1 IN ('a', 'b')"));
}

// Patch 145: a long VARCHAR list (150 ids of the table, ten of them twice,
// and 20 ids no row holds) as a projection and as a filter, plain and
// negated, over batches with and without NULL inputs, with and without a
// matching row.
TEST_F(CudfFilterProjectTest, inListSetMembershipStrings) {
  auto data = makeInListBatches();
  createDuckDbTable(data);

  std::vector<std::string> values;
  for (int32_t i = 0; i < 150; ++i) {
    values.push_back(fmt::format("'id-{:06d}'", 2 * i));
  }
  for (int32_t i = 0; i < 10; ++i) {
    values.push_back(fmt::format("'id-{:06d}'", 2 * i));
  }
  for (int32_t i = 0; i < 20; ++i) {
    values.push_back(fmt::format("'absent-{}'", i));
  }
  testInListPredicate(data, "c1 IN (" + inListSql(values) + ")");

  // A list no row matches: every batch is emptied, or kept whole when
  // negated.
  testInListPredicate(
      data, "c1 IN ('absent-0', 'absent-1', 'absent-2', 'absent-3')");

  // The value as an expression over one column.
  testInListPredicate(
      data,
      "substr(c1, 4, 6) IN ('000000', '000007', '000123', '000299', 'x')");
}

// Patch 145: a long BIGINT list, as inListSetMembershipStrings, and the
// lists on both sides of the threshold.
TEST_F(CudfFilterProjectTest, inListSetMembershipIntegers) {
  auto data = makeInListBatches();
  createDuckDbTable(data);

  std::vector<std::string> values;
  for (int32_t i = 0; i < 150; ++i) {
    values.push_back(std::to_string(3 * i));
  }
  for (int32_t i = 0; i < 10; ++i) {
    values.push_back(std::to_string(3 * i));
  }
  for (int32_t i = 0; i < 20; ++i) {
    values.push_back(std::to_string(-1 - i));
  }
  testInListPredicate(data, "c0 IN (" + inListSql(values) + ")");

  testInListPredicate(data, "c0 IN (-1, -2, -3, -4)");
  testInListPredicate(data, "c0 IN (7, 7, 7, 7, 7)");
  testInListPredicate(data, "(c0 + 1) IN (1, 2, 3, 4, 500001)");
  // Three values keep the equalities, four take the kernel.
  testInListPredicate(data, "c0 IN (5, 399, 500000)");
  testInListPredicate(data, "c0 IN (5, 399, 500000, 500399)");
}

// Patch 145: the kernel's result under a larger expression, where the AST
// or JIT tree around it takes it as a precomputed column.
TEST_F(CudfFilterProjectTest, inListSetMembershipInLargerExpressions) {
  auto data = makeInListBatches();
  createDuckDbTable(data);

  const std::string ids =
      "c1 IN ('id-000001', 'id-000002', 'id-000003', 'id-000250', 'nope')";
  const std::string numbers = "c0 IN (10, 20, 30, 40, 500010)";
  testInListPredicate(data, "c0 > 100 AND " + ids);
  testInListPredicate(data, ids + " OR " + numbers);
  testInListPredicate(data, "c0 < 300 AND (" + ids + " OR " + numbers + ")");

  runTest(
      PlanBuilder(pool_.get())
          .values(data)
          .project({"CASE WHEN " + ids + " THEN c0 ELSE -1 END AS result"})
          .planNode(),
      "SELECT CASE WHEN " + ids + " THEN c0 ELSE -1 END AS result FROM tmp");
}

// Patch 145: a list with a NULL beside its values takes the kernel at any
// length and gives Presto's result: TRUE on a match, NULL otherwise, so the
// negated predicate keeps no row. The parser has no typed NULL list element;
// the trees are built by hand and compared with the CPU operators.
TEST_F(CudfFilterProjectTest, inListSetMembershipNullElement) {
  auto data = makeInListBatches();

  const auto inList = [&](const std::string& column,
                          const VectorPtr& elements) -> core::TypedExprPtr {
    auto list = std::make_shared<core::ConstantTypedExpr>(
        BaseVector::wrapInConstant(1, 0, makeArrayVector({0}, elements)));
    auto field =
        std::make_shared<core::FieldAccessTypedExpr>(elements->type(), column);
    return std::make_shared<core::CallTypedExpr>(
        BOOLEAN(), std::vector<core::TypedExprPtr>{field, list}, "in");
  };
  const auto negated =
      [](const core::TypedExprPtr& expr) -> core::TypedExprPtr {
    return std::make_shared<core::CallTypedExpr>(
        BOOLEAN(), std::vector<core::TypedExprPtr>{expr}, "not");
  };
  const auto projectPlan = [&](const core::TypedExprPtr& expr) {
    return PlanBuilder(pool_.get())
        .values(data)
        .addNode([&](auto id, auto source) {
          return std::make_shared<core::ProjectNode>(
              id,
              std::vector<std::string>{"result"},
              std::vector<core::TypedExprPtr>{expr},
              source);
        })
        .planNode();
  };
  const auto filterPlan = [&](const core::TypedExprPtr& expr) {
    return PlanBuilder(pool_.get())
        .values(data)
        .addNode([&](auto id, auto source) {
          return std::make_shared<core::FilterNode>(id, expr, source);
        })
        .planNode();
  };
  const auto testPredicate = [&](const core::TypedExprPtr& expr) {
    EXPECT_TRUE(cudf_velox::isInListSetMembership(expr));
    assertPlanMatchesVelox(projectPlan(expr));
    assertPlanMatchesVelox(projectPlan(negated(expr)));
    assertPlanMatchesVelox(filterPlan(expr));
    assertPlanMatchesVelox(filterPlan(negated(expr)));
  };

  {
    SCOPED_TRACE("long VARCHAR list");
    std::vector<std::optional<std::string>> ids;
    for (int32_t i = 0; i < 150; ++i) {
      if (i == 75) {
        ids.push_back(std::nullopt);
      }
      ids.push_back(fmt::format("id-{:06d}", 2 * i));
    }
    ids.push_back(std::nullopt);
    testPredicate(inList("c1", makeNullableFlatVector<std::string>(ids)));
  }
  {
    SCOPED_TRACE("short BIGINT list");
    testPredicate(
        inList("c0", makeNullableFlatVector<int64_t>({1, std::nullopt, 2})));
  }
  {
    SCOPED_TRACE("no value matches");
    testPredicate(
        inList(
            "c0",
            makeNullableFlatVector<int64_t>({-1, -2, -3, -4, std::nullopt})));
  }

  // The projected values, spelled out for the short list over one batch.
  auto batch = makeRowVector(
      {"c0", "c1"},
      {makeNullableFlatVector<int64_t>({1, 5, std::nullopt, 2}),
       makeNullableFlatVector<std::string>({"a", "b", "c", "d"})});
  data = {batch};
  const auto shortList =
      inList("c0", makeNullableFlatVector<int64_t>({1, std::nullopt, 2}));
  AssertQueryBuilder(projectPlan(shortList))
      .assertResults(
          makeRowVector(
              {"result"},
              {makeNullableFlatVector<bool>(
                  {true, std::nullopt, std::nullopt, true})}));
  AssertQueryBuilder(projectPlan(negated(shortList)))
      .assertResults(
          makeRowVector(
              {"result"},
              {makeNullableFlatVector<bool>(
                  {false, std::nullopt, std::nullopt, false})}));
}

TEST_F(CudfFilterProjectTest, nullOnlyInList) {
  auto vectors = makeVectors(rowType_, 2, 1000);
  auto elements = makeNullableFlatVector<int32_t>(
      std::vector<std::optional<int32_t>>{std::nullopt});
  auto inListConstant =
      BaseVector::wrapInConstant(1, 0, makeArrayVector({0}, elements));
  assertInListYieldsAllNull(vectors, inListConstant);
}

TEST_F(CudfFilterProjectTest, nullArrayInList) {
  auto vectors = makeVectors(rowType_, 2, 1000);
  assertInListYieldsAllNull(
      vectors, BaseVector::createNullConstant(ARRAY(INTEGER()), 1, pool()));
}

TEST_F(CudfFilterProjectTest, nullInListDownstreamAggregation) {
  auto vectors = makeVectors(rowType_, 2, 1000);

  auto elements = makeNullableFlatVector<int32_t>(
      std::vector<std::optional<int32_t>>{std::nullopt});
  auto inListConstant =
      BaseVector::wrapInConstant(1, 0, makeArrayVector({0}, elements));
  auto inListExpr = std::make_shared<core::ConstantTypedExpr>(inListConstant);
  auto field = std::make_shared<core::FieldAccessTypedExpr>(INTEGER(), "c0");
  auto inExpr = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(), std::vector<core::TypedExprPtr>{field, inListExpr}, "in");

  auto plan = PlanBuilder(pool_.get())
                  .values(vectors)
                  .addNode([&](auto id, auto source) {
                    return std::make_shared<core::ProjectNode>(
                        id,
                        std::vector<std::string>{"result"},
                        std::vector<core::TypedExprPtr>{inExpr},
                        source);
                  })
                  .singleAggregation({}, {"count(result)"})
                  .planNode();

  auto expected =
      makeRowVector({"a0"}, {makeFlatVector<int64_t>(std::vector<int64_t>{0})});
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(CudfFilterProjectTest, untypedNullInList) {
  auto vectors = makeVectors(rowType_, 2, 1000);
  // `c0 IN (NULL)` parses to an in-list of type ARRAY<UNKNOWN> because the NULL
  // is untyped. This is a null-only list and must yield NULL on every row, the
  // same as an explicitly typed all-null list.
  auto plan = PlanBuilder(pool_.get())
                  .values(vectors)
                  .project({"c0 IN (NULL) AS result"})
                  .planNode();

  vector_size_t totalRows = 0;
  for (const auto& batch : vectors) {
    totalRows += batch->size();
  }
  auto expected = makeRowVector(
      {"result"},
      {BaseVector::createNullConstant(BOOLEAN(), totalRows, pool())});
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(CudfFilterProjectTest, emptyInList) {
  auto vectors = makeVectors(rowType_, 2, 1000);
  // A genuinely empty in-list is a user error on the CPU path
  // (InPredicate::create). The cuDF path must reject it the same way rather
  // than silently returning NULL.
  auto emptyElements = makeFlatVector<int32_t>(std::vector<int32_t>{});
  auto inListConstant =
      BaseVector::wrapInConstant(1, 0, makeArrayVector({0}, emptyElements));
  auto inListExpr = std::make_shared<core::ConstantTypedExpr>(inListConstant);
  auto field = std::make_shared<core::FieldAccessTypedExpr>(INTEGER(), "c0");
  auto inExpr = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(), std::vector<core::TypedExprPtr>{field, inListExpr}, "in");

  auto plan = PlanBuilder(pool_.get())
                  .values(vectors)
                  .addNode([&](auto id, auto source) {
                    return std::make_shared<core::ProjectNode>(
                        id,
                        std::vector<std::string>{"result"},
                        std::vector<core::TypedExprPtr>{inExpr},
                        source);
                  })
                  .planNode();

  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).copyResults(pool()),
      "IN list must not be empty");
}

TEST_F(CudfFilterProjectTest, round) {
  auto data = makeRowVector({makeFlatVector<int64_t>({4123, 456789098})});
  parse::ParseOptions options;
  options.parseIntegerAsBigint = false;
  auto plan = PlanBuilder()
                  .setParseOptions(options)
                  .values({data})
                  .project({"round(c0, 2) as c1"})
                  .planNode();
  AssertQueryBuilder(plan).assertResults(data);
  plan = PlanBuilder()
             .setParseOptions(options)
             .values({data})
             .project({"round(c0) as c1"})
             .planNode();
  AssertQueryBuilder(plan).assertResults(data);

  plan = PlanBuilder()
             .setParseOptions(options)
             .values({data})
             .project({"round(c0, -3) as c1"})
             .planNode();
  auto expected = makeRowVector({makeFlatVector<int64_t>({4000, 456789000})});
  AssertQueryBuilder(plan).assertResults(expected);
}

// round(DECIMAL(p, s), n) inside a CASE: the branch column must carry the
// Velox result type (DECIMAL(p + 1, s)) so that cudf::copy_if_else accepts it
// next to the typed NULL of the ELSE branch; before, round_decimal's own
// scale met the scalar's scale ("Both inputs must be of the same type").
TEST_F(CudfFilterProjectTest, roundDecimalInsideCase) {
  parse::ParseOptions options;
  options.parseIntegerAsBigint = false;
  auto data = makeRowVector(
      {makeFlatVector<int64_t>({1, 0, 2, -1}),
       makeFlatVector<int64_t>({412389, -456789, 10000, 5}, DECIMAL(10, 4))});
  auto plan = PlanBuilder()
                  .setParseOptions(options)
                  .values({data})
                  .project({"CASE WHEN c0 > 0 THEN round(c1, 2) END AS r"})
                  .planNode();
  auto expected = makeRowVector({makeNullableFlatVector<int64_t>(
      {412400, std::nullopt, 10000, std::nullopt}, DECIMAL(11, 4))});
  AssertQueryBuilder(plan).assertResults(expected);

  // n >= s leaves the value unchanged (Velox semantics), still at the
  // result type.
  plan = PlanBuilder()
             .setParseOptions(options)
             .values({data})
             .project({"CASE WHEN c0 > 0 THEN round(c1, 6) END AS r"})
             .planNode();
  expected = makeRowVector({makeNullableFlatVector<int64_t>(
      {412389, std::nullopt, 10000, std::nullopt}, DECIMAL(11, 4))});
  AssertQueryBuilder(plan).assertResults(expected);
}

// Patch 59: from_base over a constant radix runs on the GPU with the CPU's
// parse: one leading '+', an optional '-', digits of the radix in either case,
// nothing else; a value past BIGINT or an invalid string fails the query.
TEST_F(CudfFilterProjectTest, fromBase) {
  auto data = makeRowVector({makeNullableFlatVector<std::string>(
      {"ff",
       "FF",
       "+1a",
       "-1a",
       "0",
       "7fffffffffffffff",
       "-8000000000000000",
       std::nullopt})});
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"from_base(c0, 16) AS v"})
                  .planNode();
  auto expected = makeRowVector({makeNullableFlatVector<int64_t>(
      {255,
       255,
       26,
       -26,
       0,
       std::numeric_limits<int64_t>::max(),
       std::numeric_limits<int64_t>::min(),
       std::nullopt})});
  AssertQueryBuilder(plan).assertResults(expected);

  plan = PlanBuilder()
             .values({makeRowVector(
                 {makeFlatVector<std::string>({"123", "-0", "+9"})})})
             .project({"from_base(c0, 10) AS d"})
             .planNode();
  AssertQueryBuilder(plan).assertResults(
      makeRowVector({makeFlatVector<int64_t>({123, 0, 9})}));
  plan = PlanBuilder()
             .values({makeRowVector(
                 {makeFlatVector<std::string>({"1010", "zz", "Zz"})})})
             .project({"from_base(c0, 2) AS b", "from_base(c0, 36) AS z"})
             .planNode();
  // "zz" is not a base-2 number: the batch fails as a whole.
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).copyResults(pool()),
      "Not a valid base-2 number");
  plan = PlanBuilder()
             .values({makeRowVector(
                 {makeFlatVector<std::string>({"1010", "zz", "Zz"})})})
             .project({"from_base(c0, 36) AS z"})
             .planNode();
  AssertQueryBuilder(plan).assertResults(
      makeRowVector({makeFlatVector<int64_t>({46692, 1295, 1295})}));

  for (const auto& [input, message] :
       std::vector<std::pair<std::string, std::string>>{
           {"g1", "Not a valid base-16 number"},
           {"", "Not a valid base-16 number"},
           {"-", "Not a valid base-16 number"},
           {"1a ", "Not a valid base-16 number"},
           {"8000000000000000", "out of range"},
           {"-8000000000000001", "out of range"}}) {
    plan = PlanBuilder()
               .values({makeRowVector(
                   {makeFlatVector<std::string>({"1", input})})})
               .project({"from_base(c0, 16) AS v"})
               .planNode();
    VELOX_ASSERT_THROW(AssertQueryBuilder(plan).copyResults(pool()), message);
  }
}

// Patch 59: one-argument trim/ltrim/rtrim strip white space on the GPU.
// Patch 69: from_unixtime with a constant zone gives the TIMESTAMP WITH TIME
// ZONE the CPU gives (the millisecond packed with the zone's key).
TEST_F(CudfFilterProjectTest, fromUnixtimeWithZoneMatchesVelox) {
  auto data = makeRowVector({makeNullableFlatVector<double>(
      {0.0,
       1'700'000'000.5,
       -1.25,
       1'261'890'688.0,
       1'616'893'199.999,
       std::nullopt})});
  assertProjectMatchesVelox(
      {data},
      {"from_unixtime(c0, 'UTC') AS a",
       "from_unixtime(c0, 'Asia/Kolkata') AS b",
       "from_unixtime(c0, 'America/Los_Angeles') AS c",
       "from_unixtime(c0, 5, 30) AS d",
       "from_unixtime(c0, -8, 0) AS e"});
}

// Patch 69: the cast from DATE to TIMESTAMP WITH TIME ZONE (midnight UTC in
// the UTC session of these tests).
TEST_F(CudfFilterProjectTest, castDateToTimestampWithTimeZoneMatchesVelox) {
  auto data = makeRowVector({makeNullableFlatVector<int32_t>(
      {0, 18'628, -1, 19'000, std::nullopt}, DATE())});
  assertProjectMatchesVelox(
      {data}, {"cast(c0 as timestamp with time zone) AS z"});
}

// Patch 98-datetime: to_unixtime over a TIMESTAMP WITH TIME ZONE divides the
// UTC millisecond by 1000, as the CPU does.
TEST_F(CudfFilterProjectTest, toUnixtimeTimestampWithTimeZoneMatchesVelox) {
  auto data = makeRowVector({makeNullableFlatVector<double>(
      {0.0,
       1'700'000'000.5,
       -1.25,
       1'261'890'688.0,
       1'616'893'199.999,
       std::nullopt})});
  assertProjectMatchesVelox(
      {data},
      {"to_unixtime(from_unixtime(c0, 'UTC')) AS a",
       "to_unixtime(from_unixtime(c0, 'Asia/Kolkata')) AS b",
       "to_unixtime(at_timezone(from_unixtime(c0, 'UTC'), "
       "'America/Los_Angeles')) AS c",
       "to_unixtime(from_unixtime(c0, -8, 0)) AS d"});
}

// Patch 98-datetime: between, if, CASE, coalesce and IS NULL over TIMESTAMP
// WITH TIME ZONE values evaluate on the UTC instant or copy the packed value
// as it is, zone key included, from a constant branch as well.
TEST_F(CudfFilterProjectTest, timestampWithTimeZoneConditionalsMatchVelox) {
  auto data = makeRowVector(
      {makeNullableFlatVector<double>(
           {1'609'459'200.0,
            1'700'000'000.5,
            1'500'000'000.0,
            std::nullopt,
            0.0}),
       makeNullableFlatVector<double>(
           {1'609'459'200.0,
            1'600'000'000.0,
            std::nullopt,
            1'700'000'000.0,
            1.0})});
  auto plan =
      PlanBuilder()
          .values({data})
          .project(
              {"from_unixtime(c0, 'UTC') between cast(TIMESTAMP '2021-01-01 "
               "00:00:00' as timestamp with time zone) and cast(TIMESTAMP "
               "'2024-01-01 00:00:00' as timestamp with time zone) AS b1",
               "from_unixtime(c0, 'UTC') between from_unixtime(c1, "
               "'Asia/Kolkata') and cast(TIMESTAMP '2030-01-01 00:00:00' as "
               "timestamp with time zone) AS b2",
               "if(from_unixtime(c0, 'UTC') > from_unixtime(c1, "
               "'Asia/Kolkata'), from_unixtime(c0, 'UTC'), from_unixtime(c1, "
               "'Asia/Kolkata')) AS latest",
               "case when c0 > 1.0 then from_unixtime(c0, "
               "'America/Los_Angeles') end AS maybe",
               "coalesce(from_unixtime(c0, 'UTC'), from_unixtime(c1, "
               "'Asia/Kolkata')) AS first_valid",
               "from_unixtime(c0, 'UTC') is null AS n1",
               "from_unixtime(c0, 'UTC') is not null AS n2",
               "if(c0 > 1.0, from_unixtime(c0, 'UTC'), cast(TIMESTAMP "
               "'2000-01-01 00:00:00' as timestamp with time zone)) AS "
               "or_default",
               "coalesce(from_unixtime(c1, 'Asia/Kolkata'), cast(TIMESTAMP "
               "'2030-01-01 00:00:00' as timestamp with time zone)) AS "
               "with_default"})
          .planNode();
  auto cudfResult = runPlan(plan);
  cudf_velox::unregisterCudf();
  auto veloxResult = runPlan(plan);
  cudf_velox::registerCudf();
  facebook::velox::test::assertEqualVectors(veloxResult, cudfResult);
  // The zoned results carry the zone key of the value they copied, the
  // constant branches included.
  for (auto column : {2, 3, 4, 7, 8}) {
    SCOPED_TRACE(column);
    assertPackedValuesEqual(
        veloxResult->childAt(column), cudfResult->childAt(column));
  }
}

// Patch 98-datetime: a TIMESTAMP WITH TIME ZONE rendered in its own zone
// (date_format, format_datetime, the casts of a date_trunc of it to TIMESTAMP
// and DATE) runs on the GPU as the local wall time, cast(z as TIMESTAMP),
// rendered or truncated: instants around the daylight-saving changes of
// America/Los_Angeles and Europe/Berlin, the half-hour offset of Asia/Kolkata
// and the turns of the year.
TEST_F(
    CudfFilterProjectTest,
    timestampWithTimeZoneRenderedInOwnZoneMatchesVelox) {
  auto data = makeRowVector({makeNullableFlatVector<double>(
      {1'710'064'800.0, // 2024-03-10 10:00:00 UTC: 02:00 PST becomes 03:00 PDT.
       1'730'626'200.0, // 2024-11-03 09:30:00 UTC: 01:30 PST, the repeated hour.
       1'711'846'800.0, // 2024-03-31 01:00:00 UTC: Berlin moves to CEST.
       1'704'067'199.5, // 2023-12-31 23:59:59.5 UTC.
       1'704'067'200.0, // 2024-01-01 00:00:00 UTC.
       1'735'603'200.0, // 2024-12-31 00:00:00 UTC, ISO week 1 of 2025.
       946'684'799.0, // 1999-12-31 23:59:59 UTC.
       -1.0, // 1969-12-31 23:59:59 UTC.
       std::nullopt})});
  for (const auto* zone :
       {"UTC", "America/Los_Angeles", "Asia/Kolkata", "Europe/Berlin"}) {
    SCOPED_TRACE(zone);
    const auto zoned =
        fmt::format("at_timezone(from_unixtime(c0, 'UTC'), '{}')", zone);
    assertProjectMatchesVelox(
        {data},
        {fmt::format("format_datetime({}, 'yyyy-MM-dd') AS a", zoned),
         fmt::format(
             "format_datetime(date_trunc('week', {}), 'YYYY-ww') AS b", zoned),
         fmt::format("date_format({}, '%Y-%m-%d %H:%i:%s') AS c", zoned),
         fmt::format("cast(date_trunc('day', {}) as date) AS d", zoned),
         fmt::format("cast(date_trunc('hour', {}) as timestamp) AS e", zoned),
         fmt::format(
             "format_datetime(date_trunc('month', from_unixtime(c0, '{}')), "
             "'yyyy-MM-dd HH:mm:ss') AS f",
             zone),
         fmt::format(
             "date_format(date_trunc('minute', {}), '%Y-%m-%dT%TZ') AS g",
             zoned)});
  }
}

// Patch 69: date_format with the MySQL specifiers the GPU prints, the format
// starting with the year.
TEST_F(CudfFilterProjectTest, dateFormat) {
  auto data = makeRowVector({makeNullableFlatVector<Timestamp>(
      {Timestamp(1'700'000'000, 0),
       Timestamp(0, 0),
       Timestamp(-86'400, 0),
       Timestamp(1'609'459'200, 123'000'000),
       std::nullopt})});
  auto plan = PlanBuilder()
                  .values({data})
                  .project(
                      {"date_format(c0, '%Y/%m/%d') AS a",
                       "date_format(c0, '%Y-%m-%d %H:%i:%s') AS b",
                       "date_format(c0, '%Y%%%j %p %h %y %T') AS c"})
                  .planNode();
  auto expected = makeRowVector(
      {makeNullableFlatVector<std::string>(
           {"2023/11/14", "1970/01/01", "1969/12/31", "2021/01/01", std::nullopt}),
       makeNullableFlatVector<std::string>(
           {"2023-11-14 22:13:20",
            "1970-01-01 00:00:00",
            "1969-12-31 00:00:00",
            "2021-01-01 00:00:00",
            std::nullopt}),
       makeNullableFlatVector<std::string>(
           {"2023%318 PM 10 23 22:13:20",
            "1970%001 AM 12 70 00:00:00",
            "1969%365 AM 12 69 00:00:00",
            "2021%001 AM 12 21 00:00:00",
            std::nullopt})});
  auto result = AssertQueryBuilder(plan).config("cudf.enabled", true).copyResults(pool());
  facebook::velox::test::assertEqualVectors(expected, result);
  assertPlanMatchesVelox(plan);
}

// Patch 98-datetime: date_format with a format that does not start with the
// year, the ISO week-year and week (%x, %v) and the other specifiers cuDF
// prints; such a format prints with from_timestamps after a check that every
// year of the batch prints alike on cuDF and the CPU.
TEST_F(CudfFilterProjectTest, dateFormatSpecifiersMatchVelox) {
  auto data = makeRowVector({makeNullableFlatVector<Timestamp>(
      {Timestamp(1'700'000'000, 0), // 2023-11-14 22:13:20
       Timestamp(0, 0),
       Timestamp(-86'400, 0), // 1969-12-31
       Timestamp(1'609'459'200, 123'000'000), // 2021-01-01 00:00:00.123
       Timestamp(1'704'067'199, 999'999'999), // 2023-12-31 23:59:59.999999999
       Timestamp(1'735'603'200, 0), // 2024-12-31, ISO week 1 of 2025
       Timestamp(1'735'732'800, 0), // 2025-01-01 12:00:00
       std::nullopt})});
  assertProjectMatchesVelox(
      {data},
      {"date_format(c0, '%m-%d-%Y') AS a",
       "date_format(c0, '%x/%v') AS b",
       "date_format(c0, '%Y/%m') AS c",
       "date_format(c0, '%v') AS d",
       "date_format(c0, '%Y-%m-%d %T') AS e",
       "date_format(c0, '%Y-%m-%dT%TZ') AS f",
       "date_format(c0, '%Y-%m-%d ') AS g",
       "date_format(c0, '%m/%d') AS h",
       "date_format(c0, '%x-%v') AS i",
       "date_format(c0, '%H:%i:%s %p %h %I %j') AS j",
       "date_format(c0, '%d.%m.%y') AS k",
       "date_format(c0, '%Y') AS l",
       "format_datetime(c0, 'yyyy') AS m"});
}

// Patch 98-datetime: a format that does not start with the year prints with
// cuDF's %Y, four digits, so a year outside 0 to 9999 raises instead of
// printing a wrong year; a format starting with the year prints such a year
// as the CPU does, the year alone included. Joda's year of era (YYYY) is the
// calendar year from the year 1 on only, so it raises outside 1 to 9999
// wherever it stands in the format.
TEST_F(CudfFilterProjectTest, dateFormatYearOutOfRangeIsUnsupported) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  // The years 10000, 0 and -1 lie past the range of the nanosecond unit.
  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
  const std::vector<RowVectorPtr> batches{
      makeRowVector({makeFlatVector<Timestamp>(
          {Timestamp(253'402'300'800, 0), // 10000-01-01
           Timestamp(0, 0)})}),
      makeRowVector({makeFlatVector<Timestamp>(
          {Timestamp(-62'167'219'200, 0), // 0000-01-01
           Timestamp(-62'198'755'200, 0), // -0001-01-01
           Timestamp(0, 0)})})};
  for (size_t i = 0; i < batches.size(); ++i) {
    SCOPED_TRACE(i == 0 ? "year 10000" : "years 0 and -1");
    const auto& data = batches[i];
    assertProjectMatchesVelox(
        {data},
        {"date_format(c0, '%Y-%m-%d') AS a",
         "format_datetime(c0, 'yyyy-MM-dd') AS b",
         "date_format(c0, '%Y') AS c",
         "format_datetime(c0, 'yyyy') AS d"});
    for (const auto* projection :
         {"date_format(c0, '%m-%d-%Y') AS r",
          "date_format(c0, '%x/%v') AS r",
          "format_datetime(c0, 'MM/dd/yyyy') AS r",
          "format_datetime(c0, 'YYYY-MM-dd') AS r",
          "format_datetime(c0, 'YYYY') AS r"}) {
      SCOPED_TRACE(projection);
      auto plan =
          PlanBuilder().values({data}).project({projection}).planNode();
      VELOX_ASSERT_THROW(
          AssertQueryBuilder(plan).copyResults(pool()),
          "is not supported on the GPU");
    }
  }
}

// Patch 98-datetime: format_datetime with the Joda patterns of the workload
// (quoted literals, the ISO week-year and week, the day of week, the half
// day and the fraction).
TEST_F(CudfFilterProjectTest, formatDatetimeJodaMatchesVelox) {
  auto data = makeRowVector({makeNullableFlatVector<Timestamp>(
      {Timestamp(1'700'000'000, 0), // 2023-11-14 22:13:20
       Timestamp(0, 0),
       Timestamp(-86'400, 0), // 1969-12-31
       Timestamp(1'609'459'200, 123'456'789), // 2021-01-01 00:00:00.123456789
       Timestamp(1'704'067'199, 999'999'999), // 2023-12-31 23:59:59.999999999
       Timestamp(1'735'603'200, 0), // 2024-12-31, ISO week 1 of 2025
       Timestamp(1'735'732'800, 0), // 2025-01-01 12:00:00
       std::nullopt})});
  assertProjectMatchesVelox(
      {data},
      {"format_datetime(c0, 'yyyy-MM-dd') AS a",
       "format_datetime(c0, 'yyyy/MM/dd') AS b",
       "format_datetime(c0, 'YYYY-ww') AS c",
       "format_datetime(c0, 'yyyy-MM-dd HH:mm:ss') AS d",
       "format_datetime(c0, 'yyyy-MM') AS e",
       "format_datetime(c0, 'MM-dd HH:mm') AS f",
       "format_datetime(c0, 'yyyy-MM-dd''T''HH:mm:ss.SSS''Z''') AS g",
       "format_datetime(c0, 'xxxx-ww-e a hh:mm') AS h",
       "format_datetime(c0, 'DDD yy') AS i"});
}

// Patch 98-datetime: date_parse with the MySQL formats of the workload: the
// fields of one or two digits (%c, %e and the padded %m, %d, %H, %i, %s), the
// year of up to four digits, %T and literal text, in the UTC session.
TEST_F(CudfFilterProjectTest, dateParseMysqlFormatsMatchVelox) {
  auto data = makeRowVector(
      {makeNullableFlatVector<std::string>(
           {"2023-11-14",
            "1970-01-01",
            "1969-12-31",
            "2024-2-9",
            "1900-01-01",
            "2099-12-31",
            std::nullopt}),
       makeNullableFlatVector<std::string>(
           {"2023-11-14 22:13:20",
            "1970-01-01 00:00:00",
            "2024-02-29 23:59:59",
            "2021-1-1 1:2:3",
            "1969-12-31 23:59:59",
            std::nullopt,
            "2000-06-15 12:00:00"}),
       makeNullableFlatVector<std::string>(
           {"20231114",
            "19700101",
            "2024022",
            "19000101",
            std::nullopt,
            "20991231",
            "2024123"}),
       makeNullableFlatVector<std::string>(
           {"11-14-2023",
            "01-01-1970",
            "2-9-2024",
            "12-31-1969",
            "6-5-2000",
            std::nullopt,
            "02-29-2024"}),
       makeNullableFlatVector<std::string>(
           {"2024-1-5",
            "2024-12-31",
            "1999-9-9",
            std::nullopt,
            "2024-02-29",
            "1970-1-1",
            "2023-11-14"}),
       makeNullableFlatVector<std::string>(
           {"2023-11-14T22:13:20Z",
            "1970-01-01T00:00:00Z",
            std::nullopt,
            "2024-02-29T23:59:59Z",
            "1969-12-31T23:59:59Z",
            "2000-06-15T12:00:00Z",
            "2024-01-05T00:00:00Z"}),
       makeNullableFlatVector<std::string>(
           {"2023.11.14-2213",
            "2024.01.05-0005",
            "1970.01.01-0000",
            std::nullopt,
            "2024.2.9-2359",
            "1999.12.31-1200",
            "2000.06.15-0130"})});
  assertProjectMatchesVelox(
      {data},
      {"date_parse(c0, '%Y-%m-%d') AS a",
       "date_parse(c1, '%Y-%m-%d %H:%i:%s') AS b",
       "date_parse(c2, '%Y%m%d') AS c",
       "date_parse(c3, '%m-%d-%Y') AS d",
       "date_parse(c4, '%Y-%c-%e') AS e",
       "date_parse(c5, '%Y-%m-%dT%TZ') AS f",
       "date_parse(c6, '%Y.%m.%d-%H%i') AS g",
       "cast(date_parse(c0, '%Y-%m-%d') as date) AS h",
       "date_parse(c1, '%Y-%m-%d %T') AS i"});
}

// Patch 98-datetime: a string the CPU's parser rejects fails the batch: a
// literal missing, too few or too many digits, text left over (a newline
// included), a field out of its range or a day the month does not have.
TEST_F(CudfFilterProjectTest, dateParseRejectsMalformedStrings) {
  struct Case {
    std::string format;
    std::string valid;
    std::string malformed;
  };
  for (const auto& testCase : std::vector<Case>{
           {"%Y-%m-%d", "2024-01-05", ""},
           {"%Y-%m-%d", "2024-01-05", "2024-13-01"},
           {"%Y-%m-%d", "2024-01-05", "2024-00-10"},
           {"%Y-%m-%d", "2024-01-05", "2024-01-00"},
           {"%Y-%m-%d", "2024-01-05", "2024-02-30"},
           {"%Y-%m-%d", "2024-01-05", "2023-02-29"},
           {"%Y-%m-%d", "2024-01-05", "2024-04-31"},
           {"%Y-%m-%d", "2024-01-05", "2024-1-5x"},
           {"%Y-%m-%d", "2024-01-05", "2024-01-05 "},
           {"%Y-%m-%d", "2024-01-05", " 2024-01-05"},
           {"%Y-%m-%d", "2024-01-05", "2024-01-05\n"},
           {"%Y-%m-%d", "2024-01-05", "\n2024-01-05"},
           {"%Y-%m-%d", "2024-01-05", "2024/01/05"},
           {"%Y-%m-%d", "2024-01-05", "12024-01-05"},
           {"%Y-%m-%d", "2024-01-05", "2024-123-05"},
           {"%Y%m%d", "20240105", "20240"},
           {"%Y%m%d", "20240105", "202401"},
           {"%Y%m%d", "20240105", "202401050"},
           {"%Y-%m-%d %H:%i:%s", "2024-01-05 12:00:00", "2024-01-05 24:00:00"},
           {"%Y-%m-%d %H:%i:%s", "2024-01-05 12:00:00", "2024-01-05 23:60:00"},
           {"%Y-%m-%d %H:%i:%s", "2024-01-05 12:00:00", "2024-01-05 23:59:60"},
           {"%Y-%m-%d %H:%i:%s", "2024-01-05 12:00:00", "2024-01-05"},
       }) {
    SCOPED_TRACE(testCase.format + " <- '" + testCase.malformed + "'");
    auto data = makeRowVector({makeFlatVector<std::string>(
        {testCase.valid, testCase.malformed})});
    auto plan = PlanBuilder()
                    .values({data})
                    .project({fmt::format(
                        "date_parse(c0, '{}') AS r", testCase.format)})
                    .planNode();
    VELOX_ASSERT_THROW(
        AssertQueryBuilder(plan).copyResults(pool()), "Invalid date format");
  }
}

// Patch 98-datetime: a year the configured cuDF unit cannot hold wraps
// silently in cudf::strings::to_timestamps (int64 nanoseconds reach from
// 1677-09-21 to 2262-04-11), so date_parse raises for it in the nanosecond
// unit rather than return a plausible timestamp; the wider units parse the
// sentinel dates of the workload as the CPU does.
TEST_F(CudfFilterProjectTest, dateParseYearOutsideUnitRangeIsUnsupported) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  auto sentinels = makeRowVector(
      {makeNullableFlatVector<std::string>(
           {"9999-12-31",
            "0001-01-01",
            "1677-09-21",
            "2262-04-11",
            "2024-01-05",
            std::nullopt}),
       makeNullableFlatVector<std::string>(
           {"99991231",
            "00010101",
            "16770921",
            "22620411",
            std::nullopt,
            "20240105"})});
  for (const auto unit :
       {cudf::type_id::TIMESTAMP_SECONDS,
        cudf::type_id::TIMESTAMP_MILLISECONDS,
        cudf::type_id::TIMESTAMP_MICROSECONDS}) {
    SCOPED_TRACE(static_cast<int>(unit));
    config.timestampUnit = unit;
    assertProjectMatchesVelox(
        {sentinels},
        {"date_parse(c0, '%Y-%m-%d') AS a",
         "date_parse(c1, '%Y%m%d') AS b",
         "cast(date_parse(c0, '%Y-%m-%d') as date) AS c"});
  }

  config.timestampUnit = cudf::type_id::TIMESTAMP_NANOSECONDS;
  // Every day of the years 1678 to 2261 lies inside the unit.
  auto inRange = makeRowVector({makeNullableFlatVector<std::string>(
      {"1678-01-01", "2261-12-31", "2024-01-05", std::nullopt})});
  assertProjectMatchesVelox({inRange}, {"date_parse(c0, '%Y-%m-%d') AS a"});
  // A year outside them raises, whether or not its day would have fit.
  for (const auto* sentinel :
       {"9999-12-31", "0001-01-01", "1677-12-31", "2262-01-01"}) {
    SCOPED_TRACE(sentinel);
    auto data = makeRowVector({makeFlatVector<std::string>(
        std::vector<std::string>{"2024-01-05", sentinel})});
    auto plan = PlanBuilder()
                    .values({data})
                    .project({"date_parse(c0, '%Y-%m-%d') AS r"})
                    .planNode();
    VELOX_ASSERT_THROW(
        AssertQueryBuilder(plan).copyResults(pool()),
        "is not supported on the GPU");
  }
  // Such a year is reported ahead of a malformed string in the same batch:
  // its wrapped value would fail the day check as malformed otherwise.
  auto mixed = makeRowVector({makeFlatVector<std::string>(
      std::vector<std::string>{"9999-12-31", "2024-13-01"})});
  auto plan = PlanBuilder()
                  .values({mixed})
                  .project({"date_parse(c0, '%Y-%m-%d') AS r"})
                  .planNode();
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).copyResults(pool()),
      "is not supported on the GPU");
}

// Patch 98-datetime: date_parse(date_format(x, f), f) truncates x to the
// precision of f (a date_trunc on the GPU, see optimizeForCudf()); the
// composed form and the consumers the workload wraps it in.
TEST_F(CudfFilterProjectTest, dateParseDateFormatRoundTripTruncates) {
  auto data = makeRowVector({makeNullableFlatVector<Timestamp>(
      {Timestamp(1'700'000'000, 123'456'789),
       Timestamp(0, 0),
       Timestamp(-86'400, 500'000'000),
       Timestamp(1'609'459'199, 999'999'999),
       Timestamp(1'735'689'599, 0),
       std::nullopt})});
  assertProjectMatchesVelox(
      {data},
      {"date_parse(date_format(c0, '%m-%d-%Y'), '%m-%d-%Y') AS day",
       "date_parse(date_format(c0, '%Y-%m-%d %H:%i:%s'), "
       "'%Y-%m-%d %H:%i:%s') AS second",
       "date_parse(date_format(c0, '%Y-%m-%d %T'), '%Y-%m-%d %T') AS second2",
       "date_parse(date_format(c0, '%Y-%m-%d %H:%i'), '%Y-%m-%d %H:%i') AS "
       "minute",
       "date_parse(date_format(c0, '%Y-%m-%d %H'), '%Y-%m-%d %H') AS hour",
       "date_parse(date_format(c0, '%Y-%m'), '%Y-%m') AS month",
       "date_parse(date_format(c0, '%Y'), '%Y') AS year",
       "cast(date_parse(date_format(c0, '%m-%d-%Y'), '%m-%d-%Y') as date) AS d",
       "date_parse(date_format(c0, '%m-%d-%Y'), '%m-%d-%Y') >= TIMESTAMP "
       "'2021-01-01 00:00:00' AS after",
       "date_parse(date_format(c0, '%Y/%m/%d'), '%Y/%m/%d') AS slashes"});
}

// Patch 121: try(date_parse(..)) runs on the GPU as the lenient twin
// try_date_parse, NULL on the rows the format rejects, as the try gives on
// the CPU for the row's error: the telemetry's G02231 chain
// TRY(DATE(DATE_PARSE(REGEXP_EXTRACT(TRIM(x), '^([0-9]{4}-[0-9]{1,2}-
// [0-9]{1,2})', 1), '%Y-%c-%d'))), the coalesce over such a try and a try
// over the cast to DATE included; a year with a sign parses as on the CPU,
// and a far year on a row the format rejects is NULL like any other. A year
// the nanosecond unit cannot hold on a row that is a date raises for the
// batch under a try too, since the CPU returns the exact value and no value
// of the unit represents it; the microsecond unit parses it.
TEST_F(CudfFilterProjectTest, dateParseLenientUnderTry) {
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeNullableFlatVector<std::string>(
           {"2024-1-5",
            "2024-13-01",
            "2024-02-30",
            "2024-01-05x",
            "",
            "abc",
            std::nullopt,
            "2024-01-05\n",
            "2023-12-31",
            "+2024-12-31",
            "9999-13-01"}),
       makeNullableFlatVector<std::string>(
           {"  2024-1-5 rest",
            "2024-02-30",
            "no date",
            std::nullopt,
            "2000-02-29T00:00",
            " 1999-12-31",
            "2024-1-5",
            "x2024-01-05",
            "2024-01-05",
            "2024-02-29",
            "2023-02-29"})});
  assertProjectMatchesVelox(
      {data},
      {"try(date_parse(c0, '%Y-%c-%d')) AS a",
       "try(cast(date_parse(c0, '%Y-%c-%d') as date)) AS b",
       "try(cast(date_parse(regexp_extract(trim(c1), "
       "'^([0-9]{4}-[0-9]{1,2}-[0-9]{1,2})', 1), '%Y-%c-%d') as date)) AS c",
       "coalesce(try(cast(date_parse(c0, '%Y-%c-%d') as date)), "
       "cast('1970-01-01' as date)) AS d",
       "try(date_parse(c0, '%Y%m%d')) AS e",
       "try(date_parse(c0, '%Y-%c-%d')) IS NULL AS f"});

  // The CPU parses the years 24, -2024 and 9999 as dates; the nanosecond
  // unit holds none of them.
  for (const auto* text : {"24-01-05", "-2024-01-05", "9999-12-31"}) {
    SCOPED_TRACE(text);
    auto rows = makeRowVector({makeFlatVector<std::string>(
        std::vector<std::string>{"2024-01-05", text})});
    auto plan = PlanBuilder()
                    .values({rows})
                    .project({"try(date_parse(c0, '%Y-%m-%d')) AS r"})
                    .planNode();
    VELOX_ASSERT_THROW(runPlan(plan), "is not supported on the GPU");
  }

  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
  auto early = makeRowVector({makeNullableFlatVector<std::string>(
      {"24-01-05",
       "-2024-01-05",
       "+2024-01-05",
       "-0-01-05",
       "9999-12-31",
       "2024-01-05",
       "abc",
       std::nullopt})});
  assertProjectMatchesVelox(
      {early},
      {"try(date_parse(c0, '%Y-%c-%d')) AS a",
       "try(cast(date_parse(c0, '%Y-%c-%d') as date)) AS b"});
}

// Patch 128: try(from_base(x, 16)) runs on the GPU as the lenient twin
// try_from_base, NULL on exactly the rows the CPU's from_base raises on (no
// digit, a character outside the radix or trailing text, a value past
// BIGINT), the value otherwise and NULL for a NULL string, as the try gives
// on the CPU for the row's error: the coalesce over such a try, the
// telemetry's class-A arithmetic over the twin (proven total by the interval
// of a 7-character substr, [-(16^7 - 1), 16^7 - 1]), the from_unixtime chain
// over it and the whole G02536 filter between two DATE constants included.
// The plain from_base under coalesce keeps the try on the CPU, and the plan
// is refused under allowCpuFallback=false.
TEST_F(CudfFilterProjectTest, fromBaseLenientUnderTry) {
  auto data = makeRowVector({makeNullableFlatVector<std::string>(
      {"ff",
       "FF",
       "+1a",
       "-1a",
       "+-5",
       "0",
       "",
       "+",
       "-",
       "-+5",
       "++5",
       " 5",
       "1a ",
       "g1",
       "zz",
       "7fffffffffffffff",
       "-8000000000000000",
       "8000000000000000",
       "-8000000000000001",
       "ffffffffffffffffzz",
       "1\xc3\xa9",
       std::nullopt,
       "fc7a22b1-0000-4000-8000-000000000000"})});
  assertProjectMatchesVelox(
      {data},
      {"try(from_base(c0, 16)) AS a",
       "coalesce(try(from_base(c0, 16)), -1) AS b",
       "try(from_base(substr(c0, 1, 7), 16) * 2 + 1261890688 + 873) AS c",
       "try(cast(from_unixtime(cast(1261890688 + 2 * from_base(substr(c0, 1, "
       "7), 16) + 873 as double)) as date)) AS d",
       "try(from_base(c0, 16)) IS NULL AS e"});

  // The G02536 filter over session_id-like strings. With seconds =
  // 1261891561 + 2 * v, the prefix fc2b08c is 2026-09-30 00:00:01 and
  // fcc93cb is 2026-10-14 23:59:59, the first and last inside the window;
  // fc2b08b and fcc93cc fall just outside it, so do 2021, 2009 and 2027; the
  // bad strings are NULL and dropped on both sides, the 16-digit overflow's
  // 7-character prefix is a number, and a NULL row is dropped.
  auto sessions = makeRowVector(
      {"c0"},
      {makeNullableFlatVector<std::string>(
          {"fc2b08c0-0000-4000-8000-000000000000",
           "fc2b08b1-0000-4000-8000-000000000000",
           "fc7a22b2-0000-4000-8000-000000000000",
           "FC7A22B3-0000-4000-8000-000000000000",
           "fcc93cb4-0000-4000-8000-000000000000",
           "fcc93cc5-0000-4000-8000-000000000000",
           "abcdef06-0000-4000-8000-000000000000",
           "00000007-0000-4000-8000-000000000000",
           "fffffff8-0000-4000-8000-000000000000",
           "ffffffffffffffff",
           "fc80000",
           "+fc7a22b",
           "-fc7a22b",
           "g1234567",
           "zz",
           "",
           "-",
           std::nullopt})});
  assertFilterMatchesVelox(
      {sessions},
      "try(cast(date_parse(regexp_extract(trim(cast(cast(from_unixtime(cast("
      "1261890688 + 2 * from_base(substr(c0, 1, 7), 16) + 873 as double)) as "
      "date) as varchar)), '^([0-9]{4}-[0-9]{1,2}-[0-9]{1,2})', 1), "
      "'%Y-%c-%d') as date)) between date '2026-09-30' and date '2026-10-14'",
      {"c0"});

  // The plain from_base under coalesce keeps the try on the CPU.
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"try(coalesce(from_base(c0, 16), 0)) AS r"})
                  .planNode();
  VELOX_ASSERT_THROW(runPlan(plan), "Replacement with cuDF operator failed");
}

// Patch 121: a sign before the year parses as the CPU's parser takes it, a
// '-' always and a '+' when no specifier follows %Y; the forms it rejects (a
// '+' before a run of fields, two signs, a sign alone, a sign before another
// field) are rejected on both sides and NULL under a try. The microsecond
// unit, which holds a negative year.
TEST_F(CudfFilterProjectTest, dateParseSignedYearMatchesVelox) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeNullableFlatVector<std::string>(
           {"+2024-01-05",
            "-2024-01-05",
            "-0-01-05",
            "2024-01-05",
            "-0001-12-31",
            "+2000-02-29",
            std::nullopt}),
       makeNullableFlatVector<std::string>(
           {"-20240105",
            "20240105",
            "-00010101",
            std::nullopt,
            "20000229",
            "-20000229",
            "-9999123"})});
  assertProjectMatchesVelox(
      {data},
      {"date_parse(c0, '%Y-%m-%d') AS a",
       "date_parse(c1, '%Y%m%d') AS b",
       "cast(date_parse(c0, '%Y-%m-%d') as date) AS c",
       "try(date_parse(c0, '%Y-%m-%d')) AS d"});

  struct Case {
    std::string format;
    std::string valid;
    std::string malformed;
  };
  for (const auto& testCase : std::vector<Case>{
           {"%Y%m%d", "20240105", "+20240105"},
           {"%Y-%m-%d", "2024-01-05", "++2024-01-05"},
           {"%Y-%m-%d", "2024-01-05", "+-2024-01-05"},
           {"%Y-%m-%d", "2024-01-05", "-"},
           {"%Y-%m-%d", "2024-01-05", "+"},
           {"%Y-%m-%d", "2024-01-05", "2024-+1-05"},
       }) {
    SCOPED_TRACE(testCase.format + " <- '" + testCase.malformed + "'");
    auto rows = makeRowVector({makeFlatVector<std::string>(
        {testCase.valid, testCase.malformed})});
    auto plan = PlanBuilder()
                    .values({rows})
                    .project({fmt::format(
                        "date_parse(c0, '{}') AS r", testCase.format)})
                    .planNode();
    VELOX_ASSERT_THROW(runPlan(plan), "Invalid date format");
    assertProjectMatchesVelox(
        {rows},
        {fmt::format("try(date_parse(c0, '{}')) AS r", testCase.format)});
  }
}

// Patch 121: in the nanosecond unit try(date_parse(date_format(x, f), f)) is
// the date_trunc the plain round trip is (every TIMESTAMP of the unit prints
// a four-digit year, which date_parse reads back); in a wider unit the twin
// stays, since the CPU's date_parse rejects the five-digit year date_format
// prints past 9999 and the try gives NULL there, which the GPU gives too.
TEST_F(CudfFilterProjectTest, dateParseRoundTripUnderTryInWiderUnit) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
  auto data = makeRowVector({makeNullableFlatVector<Timestamp>(
      {Timestamp(1'700'000'000, 123'456'789),
       Timestamp(0, 0),
       Timestamp(-86'400, 500'000'000),
       // 9999-12-31T23:59:59, the last second of a four-digit year.
       Timestamp(253'402'300'799, 0),
       // 10000-01-01T00:00:00, printed with five digits.
       Timestamp(253'402'300'800, 0),
       std::nullopt})});
  assertProjectMatchesVelox(
      {data},
      {"try(date_parse(date_format(c0, '%Y-%m-%d'), '%Y-%m-%d')) AS day",
       "try(date_parse(date_format(c0, '%Y-%m-%d %H:%i:%s'), "
       "'%Y-%m-%d %H:%i:%s')) AS second",
       "try(cast(date_parse(date_format(c0, '%Y-%m-%d'), '%Y-%m-%d') as "
       "date)) AS d"});
}

// Patch 121: TRY(CAST(x AS DATE)) runs on the GPU as the TRY_CAST of the new
// DATE target, NULL on the rows that spell no date, as the try gives on the
// CPU (the telemetry's TRY(CAST(TRIM(x) AS DATE)) and TRY_CAST(x AS DATE)).
TEST_F(CudfFilterProjectTest, tryCastVarcharToDateRunsOnGpu) {
  auto data = makeRowVector({makeNullableFlatVector<std::string>(
      {"2024-01-05",
       " 2024-1-5 ",
       "2024-02-30",
       "abc",
       "",
       std::nullopt,
       "2024-01-05T00:00:00",
       "+2024-12-31"})});
  assertProjectMatchesVelox(
      {data},
      {"try(cast(c0 as date)) AS a",
       "try_cast(c0 as date) AS b",
       "try(cast(trim(c0) as date)) AS c",
       "coalesce(try(cast(c0 as date)), cast('1970-01-01' as date)) AS d",
       "try(cast(c0 as date) > cast('2024-01-01' as date)) AS e"});
}

// Patch 121: outside a try, date_parse keeps failing the batch on a string
// the format rejects.
TEST_F(CudfFilterProjectTest, dateParseStrictStillRaises) {
  auto data = makeRowVector({makeFlatVector<std::string>(
      std::vector<std::string>{"2024-1-5", "2024-13-01"})});
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"date_parse(c0, '%Y-%c-%d') AS r"})
                  .planNode();
  VELOX_ASSERT_THROW(runPlan(plan), "Invalid date format");
}

// Patch 121: from_iso8601_timestamp runs on the GPU as one precompiled kernel
// with the grammar of the CPU's ISO 8601 parser (every date, time, fraction
// and zone form it accepts; telemetry G13488, G09429, G14884 and the TRY
// families G05235, G05398), the result packed with the zone's key, which the
// consumers the workload wraps it in read: the casts to DATE and TIMESTAMP,
// to_unixtime, a comparison and a date_diff with a folded literal. The packed
// values are compared bit for bit, since the type compares instants alone.
TEST_F(CudfFilterProjectTest, fromIso8601TimestampMatchesVelox) {
  auto data = makeRowVector({makeNullableFlatVector<std::string>(
      {"1970-01-02T11:38:56.123-05:00",
       "1970-01-02T11:38:56.123+08:00",
       "2024-02-29T23:59:59.999999Z",
       "2024-02-29T23:59:59,5Z",
       "2023-11-14T22:13:20Z",
       "2023-11-14T22:13:20",
       "2023-11-14T22:13",
       "2023-11-14T22",
       "2023-11-14",
       "2023-11",
       "2023",
       "2023-11-14T",
       "2023-11T",
       "2023T",
       "2023-11-14T+01:00",
       "2023T+14:00",
       "T11:38:56.123",
       "T11:38:56,123",
       "T11",
       "T11-08:00",
       "TZ",
       "2023-1-5",
       "+2023-01-05",
       "2023-11-14T22:13:60",
       "2023-11-14T22:13:20.1234567Z",
       "2023-11-14T22:13:205Z",
       "2023-11-14T22:13:20+0530",
       "2023-11-14T22:13:20+05",
       "2023-11-14T22:13:20-00:00",
       "2023-11-14T22:13:20+00:00",
       "2023-11-14T22:13:20.Z",
       "2023-11-14T22:13:20Zulu",
       "2023-11-14T22:13:20ZULU",
       "2023-11-14T1:5:7.8-14:00",
       "1969-12-31T23:59:59.9995",
       "2262-04-11T00:00:00Z",
       std::nullopt})});
  auto plan =
      PlanBuilder()
          .values({data})
          .project(
              {"from_iso8601_timestamp(c0) AS z",
               "cast(from_iso8601_timestamp(c0) as date) AS d",
               "cast(from_iso8601_timestamp(c0) as timestamp) AS t",
               "to_unixtime(from_iso8601_timestamp(c0)) AS u",
               "from_iso8601_timestamp(c0) >= "
               "from_iso8601_timestamp('2020-01-01T00:00:00Z') AS after",
               "date_diff('hour', from_iso8601_timestamp(c0), "
               "from_iso8601_timestamp('2024-01-01')) AS hours"})
          .planNode();
  auto cudfResult = runPlan(plan);
  cudf_velox::unregisterCudf();
  auto veloxResult = runPlan(plan);
  cudf_velox::registerCudf();
  facebook::velox::test::assertEqualVectors(veloxResult, cudfResult);
  assertPackedValuesEqual(veloxResult->childAt(0), cudfResult->childAt(0));
}

// Patch 121: the instants at the ends of the packed range and the years the
// nanosecond TIMESTAMP cannot hold parse as on the CPU (the cast to TIMESTAMP
// is left out: in that unit it is out of range on the GPU for them).
TEST_F(CudfFilterProjectTest, fromIso8601TimestampFarYearsMatchVelox) {
  auto data = makeRowVector({makeNullableFlatVector<std::string>(
      {"73326-09-11T20:14:45.247",
       "-69387-04-22T03:45:14.752",
       "-0001-01-01",
       "0000-02-29T12:00:00+05:30",
       "9999-12-31T23:59:59.999Z",
       "1000-01-01T00:00:00+14:00",
       "0000000002023-01-05",
       "2023-11-14T22:13:20Z",
       std::nullopt})});
  auto plan = PlanBuilder()
                  .values({data})
                  .project(
                      {"from_iso8601_timestamp(c0) AS z",
                       "cast(from_iso8601_timestamp(c0) as date) AS d",
                       "to_unixtime(from_iso8601_timestamp(c0)) AS u",
                       "from_iso8601_timestamp(c0) < "
                       "from_iso8601_timestamp('1970-01-01') AS early"})
                  .planNode();
  auto cudfResult = runPlan(plan);
  cudf_velox::unregisterCudf();
  auto veloxResult = runPlan(plan);
  cudf_velox::registerCudf();
  facebook::velox::test::assertEqualVectors(veloxResult, cudfResult);
  assertPackedValuesEqual(veloxResult->childAt(0), cudfResult->childAt(0));
}

// Patch 121: a string the CPU's parser rejects (a space anywhere, a lower-case
// z, a zone name, an offset outside -14:00..+14:00 or in another form, a year
// of fewer than four digits, a day the month does not have, a field out of
// its range, a separator as the last byte, text after the zone, an instant
// past the packed range) gives NULL on the GPU, the lenient default, while a
// row that parses keeps its value and key; under a try the GPU and the CPU
// agree row for row, through the consumers the telemetry wraps it in.
TEST_F(CudfFilterProjectTest, fromIso8601TimestampLenientGivesNull) {
  auto data = makeRowVector({makeNullableFlatVector<std::string>(
      {"2023-11-14T22:13:20+05:30",
       "",
       " 2023-11-14",
       "2023-11-14 ",
       "2023-11-14 22:13:20",
       "2023-11-14T22:13:20 Z",
       "2023-11-14T22:13:20z",
       "2023-11-14T22:13:20 America/New_York",
       "2023-11-14T22:13:20+16:00:01",
       "2023-11-14T22:13:20+15:00",
       "2023-11-14T22:13:20+14:01",
       "2023-11-14T22:13:20+5",
       "2023-11-14T22:13:20+05:60",
       "2023-11-14T22:13:20+05:3",
       "999-01-01T00:00:00",
       "2023-02-30",
       "2023-13-01",
       "2023-00-01",
       "2023-11-00",
       "2023-11-14T24:00",
       "2023-11-14T22:60",
       "2023-11-14T22:13:61",
       "2023-11-14T22:13:20.",
       "2023-11-14T22:13:20,",
       "T",
       "TT11",
       "2023-11-14Z",
       "2023-11-14Tjunk",
       "2023/11/14",
       "2023-11-14T22:13:20.123Zjunk",
       "2023-11-14T22:13:20Zulus",
       "99999-01-01T00:00:00Z",
       "73326-09-11T20:14:45.248",
       "-69387-04-22T03:45:14.751",
       "abc",
       "-",
       "+",
       "2023-",
       "2023-11-",
       std::nullopt})});
  // 2023-11-14T22:13:20 is the epoch second 1'700'000'000; in +05:30 the
  // instant is 19'800 seconds earlier.
  std::vector<std::optional<int64_t>> expected(data->size(), std::nullopt);
  expected[0] = pack(1'699'980'200'000LL, tz::getTimeZoneID("+05:30"));
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"from_iso8601_timestamp(c0) AS z"})
                  .planNode();
  assertPackedValuesEqual(
      makeNullableFlatVector<int64_t>(expected, TIMESTAMP_WITH_TIME_ZONE()),
      runPlan(plan)->childAt(0));

  assertProjectMatchesVelox(
      {data},
      {"try(from_iso8601_timestamp(c0)) AS z",
       "try(cast(from_iso8601_timestamp(c0) as date)) AS d",
       "try(cast(from_iso8601_timestamp(c0) as timestamp)) AS t",
       "coalesce(try(to_unixtime(from_iso8601_timestamp(c0))), -1.0) AS u",
       "try(from_iso8601_timestamp(c0)) IS NULL AS missing",
       "try(from_iso8601_timestamp(c0) >= "
       "from_iso8601_timestamp('2020-01-01')) AS after"});
}

// Patch 121: strict (cudf.iso8601_lenient_enabled=false), the plain function
// fails the batch with the CPU parser's text on a string that spells no
// timestamp, while the strings that parse keep matching the CPU; under a try
// the twin is lenient whatever the switch.
TEST_F(CudfFilterProjectTest, fromIso8601TimestampStrictRaises) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalLenient = config.iso8601LenientEnabled;
  SCOPE_EXIT {
    config.iso8601LenientEnabled = originalLenient;
  };
  config.iso8601LenientEnabled = false;
  auto valid = makeRowVector({makeNullableFlatVector<std::string>(
      {"2023-11-14T22:13:20Z", "2023-11-14", "T11-08:00", std::nullopt})});
  assertProjectMatchesVelox(
      {valid},
      {"from_iso8601_timestamp(c0) AS z",
       "cast(from_iso8601_timestamp(c0) as date) AS d"});
  auto mixed = makeRowVector({makeFlatVector<std::string>(
      std::vector<std::string>{"2023-11-14", "abc"})});
  auto plan = PlanBuilder()
                  .values({mixed})
                  .project({"from_iso8601_timestamp(c0) AS z"})
                  .planNode();
  VELOX_ASSERT_THROW(runPlan(plan), "Unable to parse timestamp value");
  assertProjectMatchesVelox({mixed}, {"try(from_iso8601_timestamp(c0)) AS z"});
}

// Patch 98-datetime: the cast of a TIMESTAMP to VARCHAR prints Presto's
// 'yyyy-MM-dd HH:mm:ss.SSS', the fraction cut to milliseconds, which the
// regexp_extract(cast(from_unixtime(..) as varchar), ..) idiom of the
// workload relies on.
TEST_F(CudfFilterProjectTest, castTimestampToVarcharMatchesPresto) {
  auto data = makeRowVector(
      {makeNullableFlatVector<Timestamp>(
           {Timestamp(1'700'000'000, 0),
            Timestamp(0, 999'999'999),
            Timestamp(-1, 500'000'000),
            Timestamp(1'609'459'200, 123'456'789),
            Timestamp(-86'400, 1'000'000),
            std::nullopt}),
       makeNullableFlatVector<double>(
           {1'700'000'000.5,
            0.0,
            -0.5,
            1'609'459'200.1234,
            -86'400.001,
            std::nullopt})});
  auto plan = PlanBuilder()
                  .values({data})
                  .project(
                      {"cast(c0 as varchar) AS s",
                       "substr(cast(from_unixtime(c1) as varchar), 1, 10) AS d",
                       "cast(from_unixtime(c1) as varchar) AS f"})
                  .planNode();
  auto expected = makeRowVector(
      {makeNullableFlatVector<std::string>(
           {"2023-11-14 22:13:20.000",
            "1970-01-01 00:00:00.999",
            "1969-12-31 23:59:59.500",
            "2021-01-01 00:00:00.123",
            "1969-12-31 00:00:00.001",
            std::nullopt}),
       makeNullableFlatVector<std::string>(
           {"2023-11-14",
            "1970-01-01",
            "1969-12-31",
            "2021-01-01",
            "1969-12-30",
            std::nullopt}),
       makeNullableFlatVector<std::string>(
           {"2023-11-14 22:13:20.500",
            "1970-01-01 00:00:00.000",
            "1969-12-31 23:59:59.500",
            "2021-01-01 00:00:00.123",
            "1969-12-30 23:59:59.999",
            std::nullopt})});
  AssertQueryBuilder(plan).assertResults(expected);
  assertPlanMatchesVelox(plan);
}

// Patch 69: regexp_like with the constant patterns cuDF's regex engine
// evaluates as Java's.
TEST_F(CudfFilterProjectTest, regexpLike) {
  auto data = makeRowVector({makeNullableFlatVector<std::string>(
      {"s0_partner",
       "labels-j0-keep",
       "release-m5-pipeline",
       "ABC123",
       "abc",
       "x abc9",
       "",
       std::nullopt,
       // Patch 131: the class-escaped hyphen rows, ASCII subjects without a
       // vertical tab (cuDF's \s takes \v, RE2's does not).
       "Severity - Correct",
       "severity_correct",
       "2026-01-01",
       "foo-bar@nvidia.com",
       "b",
       "-"})});
  assertProjectMatchesVelox(
      {data},
      {"regexp_like(c0, '_partn') AS a",
       "regexp_like(c0, 'ls\\-j0\\-') AS b",
       "regexp_like(c0, '^(?:rel|lab)[a-z]+-m?[0-9]') AS c",
       "regexp_like(c0, '(?i)abc\\d*$') AS d",
       "regexp_like(c0, '\\bj0\\b|^$') AS e",
       "regexp_like(c0, '[^a-z0-9_-]') AS f",
       "regexp_like(c0, 'e{2}p|pip(e|er)') AS g",
       // Patch 131: an escaped hyphen inside a bracket class is the literal
       // hyphen (G14868's pattern, the e-mail class, no range through it).
       "regexp_like(c0, '(?i)severity[\\s_\\-]*correct') AS h",
       "regexp_like(c0, '[a-z\\-]+@nvidia.com') AS i",
       "regexp_like(c0, '[a\\-z]') AS j",
       "regexp_like(c0, '[\\-a]') AS k",
       "regexp_like(c0, '[^\\-]') AS l"});
}

TEST_F(CudfFilterProjectTest, trim) {
  auto data = makeRowVector({makeNullableFlatVector<std::string>(
      {"  a b  ", "\t x\n", "", "   ", "noop", std::nullopt})});
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"trim(c0) AS t", "ltrim(c0) AS l", "rtrim(c0) AS r"})
                  .planNode();
  auto expected = makeRowVector(
      {makeNullableFlatVector<std::string>(
           {"a b", "x", "", "", "noop", std::nullopt}),
       makeNullableFlatVector<std::string>(
           {"a b  ", "x\n", "", "", "noop", std::nullopt}),
       makeNullableFlatVector<std::string>(
           {"  a b", "\t x", "", "", "noop", std::nullopt})});
  AssertQueryBuilder(plan).assertResults(expected);
}

// Patch 59: to_iso8601 of a DATE and of a TIMESTAMP (printed in UTC).
TEST_F(CudfFilterProjectTest, toIso8601) {
  auto data = makeRowVector(
      {makeNullableFlatVector<Timestamp>(
           {Timestamp(1609459199, 0),
            Timestamp(1609459200, 123'000'000),
            Timestamp(-14400, 0),
            Timestamp(0, 999'999'999),
            std::nullopt}),
       makeNullableFlatVector<int32_t>(
           {18628, 0, -1, 2932896, std::nullopt}, DATE())});
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"to_iso8601(c0) AS ts", "to_iso8601(c1) AS d"})
                  .planNode();
  auto expected = makeRowVector(
      {makeNullableFlatVector<std::string>(
           {"2020-12-31T23:59:59.000Z",
            "2021-01-01T00:00:00.123Z",
            "1969-12-31T20:00:00.000Z",
            "1970-01-01T00:00:00.999Z",
            std::nullopt}),
       makeNullableFlatVector<std::string>(
           {"2021-01-01", "1970-01-01", "1969-12-31", "9999-12-31", std::nullopt})});
  AssertQueryBuilder(plan).assertResults(expected);
}

// Patch 59: the casts of the integral types and BOOLEAN to VARCHAR.
TEST_F(CudfFilterProjectTest, castNumericToVarchar) {
  auto data = makeRowVector(
      {makeNullableFlatVector<int64_t>(
           {1,
            -42,
            std::numeric_limits<int64_t>::max(),
            std::numeric_limits<int64_t>::min(),
            std::nullopt}),
       makeNullableFlatVector<int32_t>({7, -8, 0, 2147483647, std::nullopt}),
       makeNullableFlatVector<int16_t>({7, -8, 0, 32767, std::nullopt}),
       makeNullableFlatVector<int8_t>({7, -8, 0, 127, std::nullopt}),
       makeNullableFlatVector<bool>({true, false, true, false, std::nullopt})});
  auto plan = PlanBuilder()
                  .values({data})
                  .project(
                      {"cast(c0 as varchar) AS a",
                       "cast(c1 as varchar) AS b",
                       "cast(c2 as varchar) AS c",
                       "cast(c3 as varchar) AS d",
                       "cast(c4 as varchar) AS e"})
                  .planNode();
  auto expected = makeRowVector(
      {makeNullableFlatVector<std::string>(
           {"1",
            "-42",
            "9223372036854775807",
            "-9223372036854775808",
            std::nullopt}),
       makeNullableFlatVector<std::string>(
           {"7", "-8", "0", "2147483647", std::nullopt}),
       makeNullableFlatVector<std::string>(
           {"7", "-8", "0", "32767", std::nullopt}),
       makeNullableFlatVector<std::string>(
           {"7", "-8", "0", "127", std::nullopt}),
       makeNullableFlatVector<std::string>(
           {"true", "false", "true", "false", std::nullopt})});
  AssertQueryBuilder(plan).assertResults(expected);
}

// Patch 131: cast(DOUBLE AS VARCHAR) prints Presto's text on the GPU
// (aot::prestoDoubleToVarchar behind cudf.double_to_varchar_cast_enabled):
// NaN, Infinity and -Infinity; 0.0 and -0.0; the shortest round-trip digits
// in fixed notation with .0 appended to an integer for 0.001 <= |v| < 1e7;
// otherwise 17 significant digits, correctly rounded with ties to even, as
// d.dddE-5 with no + and no leading exponent zeros. The CPU is the oracle for
// every projection (the telemetry's speed-limit k / 65535 * 130 and result
// -1.5 + k / 65535 * 3 arithmetic cast to text, lower, the string compares
// and length among them), and the GPU strings are also pinned to the
// literals of the design's proof table (Python repr and '%.16E' under Velox's
// window and normalisation), so a shared wrong oracle cannot pass: both
// window edges, the exact tie 10000000.0009765625 (an 18th digit 5 after an
// even 2, rounded down), the subnormal, the largest double, the infinities
// and both NaNs. No GPU round trip through cast(varchar as double): that
// parse is Patch 39's to_floats, not correctly rounded beyond 15 digits; the
// REAL compare over c2 reads the sign alone. REAL has no GPU form ({:.7E}, a
// later item). With the process gflag experimental_enable_legacy_cast set
// the CPU appends no .0, so the cast is declined at plan time and the plan is
// refused under allowCpuFallback=false.
TEST_F(CudfFilterProjectTest, castDoubleToVarcharMatchesPresto) {
  constexpr double kInfinity = std::numeric_limits<double>::infinity();
  constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
  const std::vector<std::optional<double>> doubles{
      0.0,
      -0.0,
      130.0,
      0.0019836728465705347,
      64.99900816357672,
      -1.5,
      -2.288853284504455e-05,
      2.288853284504455e-05,
      -0.0009842069123369157,
      0.001,
      0.00099,
      0.000999,
      1e7,
      9999999.999999998,
      12345.0,
      123456789.01234567,
      1.2345678901234567e19,
      0.00012,
      -1e7,
      1e16,
      2.5e-5,
      1e23,
      5e-324,
      1.7976931348623157e308,
      10000000.0009765625,
      0.1 + 0.2,
      kInfinity,
      -kInfinity,
      kNaN,
      -kNaN,
      std::nullopt};
  // c2: the values of c0 inside REAL's range, the subnormal and the largest
  // double replaced by one value of either sign; c1: the same values as REAL.
  auto inRealRange = doubles;
  inRealRange[22] = -1e30;
  inRealRange[23] = 1e30;
  std::vector<std::optional<float>> reals;
  for (const auto& value : inRealRange) {
    reals.push_back(
        value.has_value() ? std::optional<float>(static_cast<float>(*value))
                          : std::nullopt);
  }
  auto data = makeRowVector(
      {"c0", "c1", "c2"},
      {makeNullableFlatVector<double>(doubles),
       makeNullableFlatVector<float>(reals),
       makeNullableFlatVector<double>(inRealRange)});
  assertProjectMatchesVelox(
      {data},
      {"cast(c0 as varchar)",
       "try_cast(c0 as varchar)",
       "cast(c0 / 65535.0 * 130.0 as varchar)",
       "cast(-1.5 + c0 / 65535.0 * 3.0 as varchar)",
       "lower(cast(c0 as varchar))",
       "cast(c0 as varchar) = '130.0'",
       "cast(c0 as varchar) <> '-63'",
       "cast(cast(c2 as varchar) as real) < cast(0 as real)",
       "length(cast(c0 as varchar))"});

  // The GPU strings against the literals, in the order of c0.
  auto pinned = runPlan(PlanBuilder(pool())
                            .values({data})
                            .project({"cast(c0 as varchar)"})
                            .planNode());
  facebook::velox::test::assertEqualVectors(
      makeNullableFlatVector<std::string>(
          {"0.0",
           "-0.0",
           "130.0",
           "0.0019836728465705347",
           "64.99900816357672",
           "-1.5",
           "-2.2888532845044551E-5",
           "2.2888532845044551E-5",
           "-9.8420691233691571E-4",
           "0.001",
           "9.8999999999999999E-4",
           "9.990000000000001E-4",
           "1.0E7",
           "9999999.999999998",
           "12345.0",
           "1.2345678901234567E8",
           "1.2345678901234567E19",
           "1.2E-4",
           "-1.0E7",
           "1.0E16",
           "2.5000000000000001E-5",
           "9.9999999999999992E22",
           "4.9406564584124654E-324",
           "1.7976931348623157E308",
           "1.0000000000976562E7",
           "0.30000000000000004",
           "Infinity",
           "-Infinity",
           "NaN",
           "NaN",
           std::nullopt}),
      pinned->childAt(0));

  // REAL is not admitted.
  VELOX_ASSERT_THROW(
      runPlan(PlanBuilder(pool())
                  .values({data})
                  .project({"cast(c1 as varchar)"})
                  .planNode()),
      "Replacement with cuDF operator failed");

  // The legacy gflag: the CPU prints 130 for 130.0, so the cast stays there.
  const bool savedLegacyCast = FLAGS_experimental_enable_legacy_cast;
  SCOPE_EXIT {
    FLAGS_experimental_enable_legacy_cast = savedLegacyCast;
  };
  FLAGS_experimental_enable_legacy_cast = true;
  VELOX_ASSERT_THROW(
      runPlan(PlanBuilder(pool())
                  .values({data})
                  .project({"cast(c0 as varchar)"})
                  .planNode()),
      "Replacement with cuDF operator failed");
}

TEST_F(CudfFilterProjectTest, roundDecimal) {
  parse::ParseOptions options;
  options.parseIntegerAsBigint = false;

  // Note that the underlying cudf::round_decimal function returns
  // a value with the specified scale, and rounds the internal integer
  // value accordingly, e.g. rounding 41.2389 to 2 decimal places
  // results in an internal integer value of 4124 with a scale of 2.
  //
  // When the specified scale is non-zero, Velox inserts extra casts
  // to restore the original scale. However, when the specified scale
  // is zero, Velox does NOT do that, and the result has a scale of 0.

  // Input values 41.2389 and -45.6789 as DECIMAL(10, 4).
  auto decimalData = makeRowVector(
      {makeFlatVector<int64_t>({412389, -456789}, DECIMAL(10, 4))});

  // Round to 2 decimal places.
  // Expected values are 41.24 and -45.68 as DECIMAL(10, 4).
  auto plan = PlanBuilder()
                  .setParseOptions(options)
                  .values({decimalData})
                  .project({"round(c0, 2) as c1"})
                  .planNode();
  auto decimalExpected = makeRowVector(
      {makeFlatVector<int64_t>({412400, -456800}, DECIMAL(10, 4))});
  AssertQueryBuilder(plan).assertResults(decimalExpected);

  // Round to 0 decimal places.
  // Expected values are 41.0 and -46.0 as DECIMAL(10, 0).
  plan = PlanBuilder()
             .setParseOptions(options)
             .values({decimalData})
             .project({"round(c0) as c1"})
             .planNode();
  decimalExpected =
      makeRowVector({makeFlatVector<int64_t>({41, -46}, DECIMAL(10, 0))});
  AssertQueryBuilder(plan).assertResults(decimalExpected);

  // Round to -1 decimal places.
  // Expected values are 40.0 and -50.0 as DECIMAL(10, 4).
  plan = PlanBuilder()
             .setParseOptions(options)
             .values({decimalData})
             .project({"round(c0, -1) as c1"})
             .planNode();
  decimalExpected = makeRowVector(
      {makeFlatVector<int64_t>({400000, -500000}, DECIMAL(10, 4))});
  AssertQueryBuilder(plan).assertResults(decimalExpected);
}

TEST_F(CudfFilterProjectTest, simpleFilter) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  // Create a plan with a simple filter
  auto plan = PlanBuilder()
                  .values(vectors)
                  .filter("c0 > 500")
                  .project({"c0", "c1", "c2"})
                  .planNode();

  // Run the test
  assertQuery(plan, "SELECT c0, c1, c2 FROM tmp WHERE c0 > 500");
}

TEST_F(CudfFilterProjectTest, filterWithProject) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  // Create a plan with filter and project
  auto plan =
      PlanBuilder()
          .values(vectors)
          .filter("c0 > 500")
          .project({"c0 + 2 as doubled", "c1 + 1.0 as incremented", "c2"})
          .planNode();

  // Run the test
  assertQuery(
      plan,
      "SELECT c0 + 2 as doubled, c1 + 1.0 as incremented, c2 FROM tmp WHERE c0 > 500");
}

TEST_F(CudfFilterProjectTest, complexFilter) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  // Create a plan with a complex filter condition
  auto plan = PlanBuilder()
                  .values(vectors)
                  .filter("c0 > 500 AND c1 < 0.5 AND c2 LIKE '%test%'")
                  .project({"c0", "c1", "c2"})
                  .planNode();

  // Run the test
  assertQuery(
      plan,
      "SELECT c0, c1, c2 FROM tmp WHERE c0 > 500 AND c1 < 0.5 AND c2 LIKE '%test%'");
}

TEST_F(CudfFilterProjectTest, filterWithNullValues) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);

  // Add some null values to the vectors
  for (auto& vector : vectors) {
    auto c0Vector = vector->childAt(0)->asFlatVector<int32_t>();
    auto c1Vector = vector->childAt(1)->asFlatVector<double>();
    for (vector_size_t i = 0; i < batchSize; i += 10) {
      c0Vector->setNull(i, true);
      c1Vector->setNull(i, true);
    }
  }

  createDuckDbTable(vectors);

  // Create a plan with filter that handles null values
  auto plan = PlanBuilder()
                  .values(vectors)
                  .filter("c0 IS NOT NULL AND c1 IS NOT NULL")
                  .project({"c0", "c1", "c2"})
                  .planNode();

  // Run the test
  assertQuery(
      plan,
      "SELECT c0, c1, c2 FROM tmp WHERE c0 IS NOT NULL AND c1 IS NOT NULL");
}

TEST_F(CudfFilterProjectTest, filterWithOrCondition) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  // Create a plan with OR condition in filter
  auto plan = PlanBuilder()
                  .values(vectors)
                  .filter("c0 > 500 OR c1 < 0.5")
                  .project({"c0", "c1", "c2"})
                  .planNode();

  // Run the test
  assertQuery(plan, "SELECT c0, c1, c2 FROM tmp WHERE c0 > 500 OR c1 < 0.5");
}

TEST_F(CudfFilterProjectTest, filterWithInCondition) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  // Create a plan with IN condition in filter
  auto plan = PlanBuilder(pool_.get())
                  .values(vectors)
                  .filter("c0 IN (100, 200, 300, 400, 500)")
                  .project({"c0", "c1", "c2"})
                  .planNode();

  // Run the test
  assertQuery(
      plan, "SELECT c0, c1, c2 FROM tmp WHERE c0 IN (100, 200, 300, 400, 500)");
}

TEST_F(CudfFilterProjectTest, filterWithBetweenCondition) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  // Create a plan with BETWEEN condition in filter
  auto plan = PlanBuilder()
                  .values(vectors)
                  .filter("c0 BETWEEN 100 AND 500")
                  .project({"c0", "c1", "c2"})
                  .planNode();

  // Run the test
  assertQuery(plan, "SELECT c0, c1, c2 FROM tmp WHERE c0 BETWEEN 100 AND 500");
}

TEST_F(CudfFilterProjectTest, filterWithStringOperations) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  // Create a plan with string operations in filter
  auto plan = PlanBuilder()
                  .values(vectors)
                  .filter("LENGTH(c2) > 5")
                  .project({"c0", "c1", "c2"})
                  .planNode();

  // Run the test
  assertQuery(plan, "SELECT c0, c1, c2 FROM tmp WHERE LENGTH(c2) > 5");
}

TEST_F(CudfFilterProjectTest, filterWithoutProject) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  // Create a plan with only filter (no projection)
  auto plan =
      PlanBuilder().values(vectors).filter("c0 > 500 AND c1 < 0.5").planNode();

  // Run the test - should return all columns without modification
  assertQuery(plan, "SELECT c0, c1, c2 FROM tmp WHERE c0 > 500 AND c1 < 0.5");
}

TEST_F(CudfFilterProjectTest, filterWithEmptyResult) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  // Create a plan with a filter that should return no rows
  auto plan = PlanBuilder()
                  .values(vectors)
                  .filter("c0 < 0 AND c0 > 1000") // Impossible condition
                  .planNode();

  // Run the test - should return empty result
  assertQuery(plan, "SELECT c0, c1, c2 FROM tmp WHERE c0 < 0 AND c0 > 1000");
}

TEST_F(CudfFilterProjectTest, stringLiteralExpansion) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testStringLiteralExpansion(vectors);
}

TEST_F(CudfFilterProjectTest, stringLiteralInComparison) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testStringLiteralInComparison(vectors);
}

TEST_F(CudfFilterProjectTest, stringLowerOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testStringLowerOperation(vectors);
}

TEST_F(CudfFilterProjectTest, stringUpperOperation) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testStringUpperOperation(vectors);
}

TEST_F(CudfFilterProjectTest, replaceConstantSearchAndReplacement) {
  // Column string with constant search and replacement, including the
  // replace(s, '-', '') shape: matches present, absent, repeated, an empty
  // string row, and a null string row.
  auto data = makeRowVector(
      {"s"},
      {makeNullableFlatVector<std::string>(
          {"2021-01-31",
           "no dashes here",
           "a-b-c-d",
           "-leading-and-trailing-",
           "",
           std::nullopt})});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "replace(s, '-', '') AS removed",
      "replace(s, '-', '/') AS slashed",
      "replace(s, 'zzz', 'x') AS absent"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, replaceTwoArgumentRemovesSearch) {
  // The 2-argument form removes every occurrence of the search.
  auto data = makeRowVector(
      {"s"},
      {makeNullableFlatVector<std::string>(
          {"a-b-c", "abc", "---", std::nullopt})});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{"replace(s, '-') AS result"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, replaceNullSearchOrReplacement) {
  // A null constant search or replacement yields an all-null result.
  auto data = makeRowVector(
      {"s"},
      {makeNullableFlatVector<std::string>({"a-b-c", "abc", std::nullopt})});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "replace(s, CAST(NULL AS VARCHAR), 'x') AS null_search",
      "replace(s, '-', CAST(NULL AS VARCHAR)) AS null_replacement",
      "replace(s, CAST(NULL AS VARCHAR)) AS null_search_two_arg"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, replaceMultiByteUtf8) {
  // Multi-byte (UTF-8) search and replacement, including a replacement that
  // changes the byte length and a null string row.
  auto data = makeRowVector(
      {"s"},
      {makeNullableFlatVector<std::string>(
          {"café-au-lait",
           "a€b€c",
           "naïve",
           "no multibyte here",
           std::nullopt})});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "replace(s, 'é', 'e') AS deaccent",
      "replace(s, '€', 'EUR') AS money",
      "replace(s, 'ï', 'i') AS naive"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, replaceReplacementContainsSearch) {
  // The replacement contains the search: a single left-to-right pass must not
  // re-scan the inserted text.
  auto data = makeRowVector(
      {"s"},
      {makeNullableFlatVector<std::string>(
          {"aaa", "banana", "a", std::nullopt})});
  std::vector<RowVectorPtr> vectors{data};

  const std::vector<std::string> projections{
      "replace(s, 'a', 'aa') AS doubled", "replace(s, 'ana', 'anana') AS grow"};

  assertProjectMatchesVelox(vectors, projections);
}

TEST_F(CudfFilterProjectTest, mixedLiteralProjection) {
  vector_size_t batchSize = 1000;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  testMixedLiteralProjection(vectors);
}

TEST_F(CudfFilterProjectTest, dereference) {
  auto rowType = ROW(
      {"c0", "c1", "c2", "c3"}, {BIGINT(), INTEGER(), SMALLINT(), DOUBLE()});
  auto vectors = makeVectors(rowType, 10, 100);
  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"row_constructor(c1, c2) AS c1_c2"})
                  .project({"c1_c2.c1", "c1_c2.c2"})
                  .planNode();
  assertQuery(plan, "SELECT c1, c2 FROM tmp");

  plan = PlanBuilder()
             .values(vectors)
             .project({"row_constructor(c1, c2) AS c1_c2"})
             .filter("c1_c2.c1 % 10 = 5")
             .project({"c1_c2.c1", "c1_c2.c2"})
             .planNode();
  assertQuery(plan, "SELECT c1, c2 FROM tmp WHERE c1 % 10 = 5");
}

TEST_F(CudfFilterProjectTest, dereferenceWithLiteralAndNullFields) {
  vector_size_t batchSize = 128;
  auto vectors = makeVectors(rowType_, 2, batchSize);
  createDuckDbTable(vectors);

  auto plan =
      PlanBuilder()
          .values(vectors)
          .project({"row_constructor(c0, cast(null as integer), 'x') AS r"})
          .project({"r.c1", "r.c2", "r.c3"})
          .planNode();

  assertQuery(plan, "SELECT c0, CAST(NULL AS INTEGER), 'x' FROM tmp");
}

TEST_F(CudfFilterProjectTest, cardinality) {
  auto input = makeArrayVector<int64_t>({{1, 2, 3}, {1, 2}, {}});
  auto data = makeRowVector({input});
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"cardinality(c0) AS result"})
                  .planNode();
  auto expected = makeRowVector({makeFlatVector<int64_t>({3, 2, 0})});
  AssertQueryBuilder(plan).assertResults({expected});
}

TEST_F(CudfFilterProjectTest, split) {
  auto input = makeFlatVector<std::string>(
      {"hello world", "hello world2", "hello hello"});
  auto data = makeRowVector({input});
  createDuckDbTable({data});
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"split(c0, 'hello', 2) AS result"})
                  .planNode();
  auto splitResults = AssertQueryBuilder(plan).copyResults(pool());

  auto calculatedSplitResults = makeRowVector({
      makeArrayVector<std::string>({
          {"", " world"},
          {"", " world2"},
          {"", " hello"},
      }),
  });
  facebook::velox::test::assertEqualVectors(
      splitResults, calculatedSplitResults);
}

TEST_F(CudfFilterProjectTest, cardinalityAndSplitOneByOne) {
  auto input = makeFlatVector<std::string>(
      {"hello world", "hello world2", "hello hello", "does not contain it"});
  auto data = makeRowVector({input});
  auto splitPlan = PlanBuilder()
                       .values({data})
                       .project({"split(c0, 'hello', 2) AS c0"})
                       .planNode();
  auto splitResults = AssertQueryBuilder(splitPlan).copyResults(pool());

  auto calculatedSplitResults = makeRowVector({
      makeArrayVector<std::string>({
          {"", " world"},
          {"", " world2"},
          {"", " hello"},
          {"does not contain it"},
      }),
  });
  facebook::velox::test::assertEqualVectors(
      splitResults, calculatedSplitResults);
  auto cardinalityPlan = PlanBuilder()
                             .values({splitResults})
                             .project({"cardinality(c0) AS result"})
                             .planNode();
  auto expected = makeRowVector({makeFlatVector<int64_t>({2, 2, 2, 1})});
  AssertQueryBuilder(cardinalityPlan).assertResults({expected});
}

// TODO: Requires a fix for the expression evaluator to handle function nesting.
TEST_F(CudfFilterProjectTest, cardinalityAndSplitFused) {
  auto input = makeFlatVector<std::string>(
      {"hello world", "hello world2", "hello hello", "does not contain it"});
  auto data = makeRowVector({input});
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"cardinality(split(c0, 'hello', 2)) AS c0"})
                  .planNode();
  auto expected = makeRowVector({makeFlatVector<int64_t>({2, 2, 2, 1})});
  AssertQueryBuilder(plan).assertResults({expected});
}

// array_join runs inside CudfFilterProject on an array column; CPU fallback
// is off, so the GPU has to produce the rows.
TEST_F(CudfFilterProjectTest, arrayJoin) {
  using Elements = std::vector<std::optional<std::string>>;
  auto input = makeRowVector({makeNullableArrayVector<std::string>({
      Elements{"a", "b", "c"},
      Elements{},
      Elements{"", "d"},
      Elements{"e", std::nullopt},
      std::nullopt,
  })});
  auto plan = PlanBuilder()
                  .values({input})
                  .project({"array_join(c0, ', ') AS joined"})
                  .planNode();
  auto expected = makeRowVector({makeNullableFlatVector<std::string>(
      {"a, b, c", "", ", d", "e", std::nullopt})});
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(CudfFilterProjectTest, negativeSubstr) {
  auto input =
      makeFlatVector<std::string>({"hellobutlonghello", "secondstring"});
  auto data = makeRowVector({input});
  auto negativeSubstrPlan =
      PlanBuilder().values({data}).project({"substr(c0, -2) AS c0"}).planNode();
  auto negativeSubstrResults =
      AssertQueryBuilder(negativeSubstrPlan).copyResults(pool());

  auto calculatedNegativeSubstrResults = makeRowVector({
      makeFlatVector<std::string>({
          "lo",
          "ng",
      }),
  });
  facebook::velox::test::assertEqualVectors(
      negativeSubstrResults, calculatedNegativeSubstrResults);
}

TEST_F(CudfFilterProjectTest, negativeSubstrWithLength) {
  auto input =
      makeFlatVector<std::string>({"hellobutlonghello", "secondstring"});
  auto data = makeRowVector({input});
  auto negativeSubstrWithLengthPlan = PlanBuilder()
                                          .values({data})
                                          .project({"substr(c0, -6, 3) AS c0"})
                                          .planNode();
  auto negativeSubstrWithLengthResults =
      AssertQueryBuilder(negativeSubstrWithLengthPlan).copyResults(pool());

  auto calculatedNegativeSubstrWithLengthResults = makeRowVector({
      makeFlatVector<std::string>({
          "ghe",
          "str",
      }),
  });
  facebook::velox::test::assertEqualVectors(
      negativeSubstrWithLengthResults,
      calculatedNegativeSubstrWithLengthResults);
}

TEST_F(CudfFilterProjectTest, substrWithLength) {
  auto input =
      makeFlatVector<std::string>({"hellobutlonghello", "secondstring"});
  auto data = makeRowVector({input});
  auto substrPlan = PlanBuilder()
                        .values({data})
                        .project({"substr(c0, 1, 3) AS c0"})
                        .planNode();
  auto substrResults = AssertQueryBuilder(substrPlan).copyResults(pool());

  auto calculatedSubstrResults = makeRowVector({
      makeFlatVector<std::string>({
          "hel",
          "sec",
      }),
  });
  facebook::velox::test::assertEqualVectors(
      substrResults, calculatedSubstrResults);
}

// Patch 120: substr with a start, and a length, that are columns (the
// telemetry's substr(trim(x), strpos(trim(x), ',') + 1)), with Presto's rules:
// a start of 0 or past the end gives the empty string, a negative start
// counts from the end, the length is clamped, NULL in gives NULL out.
TEST_F(CudfFilterProjectTest, substrWithColumnStartAndLength) {
  auto data = makeRowVector(
      {"c0", "c1", "c2"},
      {makeNullableFlatVector<std::string>(
           {"hellobutlonghello",
            "secondstring",
            "abc",
            "abc",
            "abc",
            std::nullopt,
            "xyz"}),
       makeNullableFlatVector<int64_t>({6, -3, 0, 4, 2, 1, std::nullopt}),
       makeNullableFlatVector<int64_t>({3, 2, 1, 1, 10, 1, 1})});

  auto plan =
      PlanBuilder().values({data}).project({"substr(c0, c1) AS s"}).planNode();
  AssertQueryBuilder(plan).assertResults(
      makeRowVector({makeNullableFlatVector<std::string>(
          {"butlonghello", "ing", "", "", "bc", std::nullopt, std::nullopt})}));

  plan = PlanBuilder()
             .values({data})
             .project({"substr(c0, c1, c2) AS s"})
             .planNode();
  AssertQueryBuilder(plan).assertResults(
      makeRowVector({makeNullableFlatVector<std::string>(
          {"but", "in", "", "", "bc", std::nullopt, std::nullopt})}));

  // A column start with a constant length, and a constant start with a
  // column length.
  plan = PlanBuilder()
             .values({data})
             .project({"substr(c0, c1, 2) AS s"})
             .planNode();
  AssertQueryBuilder(plan).assertResults(
      makeRowVector({makeNullableFlatVector<std::string>(
          {"bu", "in", "", "", "bc", std::nullopt, std::nullopt})}));
  plan = PlanBuilder()
             .values({data})
             .project({"substr(c0, 2, c2) AS s"})
             .planNode();
  AssertQueryBuilder(plan).assertResults(
      makeRowVector({makeNullableFlatVector<std::string>(
          {"ell", "ec", "b", "b", "bc", std::nullopt, "y"})}));

  // The telemetry form: the start computed from strpos.
  plan = PlanBuilder()
             .values({data})
             .project({"substr(c0, strpos(c0, 'b') + 1) AS s"})
             .planNode();
  AssertQueryBuilder(plan).assertResults(
      makeRowVector({makeNullableFlatVector<std::string>(
          {"utlonghello", "secondstring", "c", "c", "c", std::nullopt, "xyz"})}));
}

// Patch 120: constant positions follow Presto's rules too (a start of 0 or
// before the first character, a length of 0, a length past cudf::size_type),
// and a NULL constant keeps the CPU result through the fallback.
TEST_F(CudfFilterProjectTest, substrConstantEdges) {
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeNullableFlatVector<std::string>(
           {"hellobutlonghello", "secondstring", "abc", std::nullopt, "xyz"}),
       makeNullableFlatVector<int64_t>({6, -3, 0, 1, std::nullopt})});
  const auto assertProjection =
      [&](const std::string& projection,
          const std::vector<std::optional<std::string>>& expected) {
        SCOPED_TRACE(projection);
        auto plan = PlanBuilder()
                        .values({data})
                        .project({projection + " AS s"})
                        .planNode();
        AssertQueryBuilder(plan).assertResults(
            makeRowVector({makeNullableFlatVector<std::string>(expected)}));
      };
  // A start of 0, a start before the first character and a length of 0 give
  // the empty string.
  assertProjection("substr(c0, 0, 3)", {"", "", "", std::nullopt, ""});
  assertProjection("substr(c0, -100)", {"", "", "", std::nullopt, ""});
  assertProjection("substr(c0, 1, 0)", {"", "", "", std::nullopt, ""});
  // A negative start counts from the end.
  assertProjection("substr(c0, -2)", {"lo", "ng", "bc", std::nullopt, "yz"});
  // A length past cudf::size_type reaches the end, constant or column.
  assertProjection(
      "substr(c0, 2, 9223372036854775807)",
      {"ellobutlonghello", "econdstring", "bc", std::nullopt, "yz"});
  assertProjection(
      "substr(c0, 3, 2147483647)",
      {"llobutlonghello", "condstring", "c", std::nullopt, "z"});
  assertProjection(
      "substr(c0, c1, 9223372036854775807)",
      {"butlonghello", "ing", "", std::nullopt, std::nullopt});

  // A NULL constant start keeps the CPU, whose result is NULL throughout.
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto previousFallback = config.allowCpuFallback;
  SCOPE_EXIT {
    config.allowCpuFallback = previousFallback;
  };
  config.allowCpuFallback = true;
  assertProjection(
      "substr(c0, CAST(NULL AS BIGINT))",
      {std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt});
}

// Patch 120: regexp_split(string, constant pattern) with Presto's pieces: the
// text between the matches and the text after the last one, an empty piece
// included; the empty string gives one empty piece; NULL gives NULL.
TEST_F(CudfFilterProjectTest, regexpSplit) {
  auto data = makeRowVector({makeNullableFlatVector<std::string>(
      {"a, b;c", "one", "", "x,", std::nullopt, " lead,trail "})});
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"regexp_split(c0, '\\s*[,;]\\s*') AS parts"})
                  .planNode();
  auto expected = makeRowVector({makeNullableArrayVector<std::string>({
      {{"a", "b", "c"}},
      {{"one"}},
      {{""}},
      {{"x", ""}},
      std::nullopt,
      {{" lead", "trail "}},
  })});
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(CudfFilterProjectTest, coalesceColumnWithLiteral) {
  vector_size_t batchSize = 100;
  auto vectors = makeVectors(rowType_, 1, batchSize);
  // Introduce nulls into c0 to exercise replacement
  auto& vec = vectors[0];
  auto c0Vector = vec->childAt(0)->asFlatVector<int32_t>();
  for (vector_size_t i = 0; i < batchSize; i += 3) {
    c0Vector->setNull(i, true);
  }

  createDuckDbTable(vectors);

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"coalesce(c0, 5::INTEGER) AS result"})
                  .planNode();

  runTest(plan, "SELECT coalesce(c0, 5) AS result FROM tmp");
}

TEST_F(CudfFilterProjectTest, coalesceLiteralFirst) {
  vector_size_t batchSize = 100;
  auto vectors = makeVectors(rowType_, 1, batchSize);
  createDuckDbTable(vectors);

  // Literal appears before any column; result should be a constant column.
  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"coalesce(5::INTEGER, c0) AS result"})
                  .planNode();

  runTest(plan, "SELECT coalesce(5, c0) AS result FROM tmp");
}

TEST_F(CudfFilterProjectTest, coalesceStopsAtFirstLiteral) {
  // Use two integer columns to validate that columns after the literal are
  // ignored.
  auto rowType = ROW({{"c0", INTEGER()}, {"c1", INTEGER()}});
  auto vectors = makeVectors(rowType, 1, 50);
  // Make some c0 nulls to exercise the GPU replace_nulls path.
  auto& vec = vectors[0];
  auto c0 = vec->childAt(0)->asFlatVector<int32_t>();
  for (vector_size_t i = 1; i < vec->size(); i += 4) {
    c0->setNull(i, true);
  }

  createDuckDbTable(vectors);

  // With expression coalesce(c0, 100, c1), rows with null c0 should become 100,
  // regardless of c1. This also verifies we stop at the first literal.
  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"coalesce(c0, 100::INTEGER, c1) AS result"})
                  .planNode();

  runTest(plan, "SELECT coalesce(c0, 100, c1) AS result FROM tmp");
}

TEST_F(CudfFilterProjectTest, datePlusIntervalColumn) {
  auto data = makeRowVector(
      {"event_date", "interval_val"},
      {makeFlatVector<int32_t>(
           {toDateDays("2025-01-01"),
            toDateDays("2025-02-28"),
            toDateDays("2024-02-29")},
           DATE()),
       makeFlatVector<int64_t>(
           {1 * kMillisInDay, 5 * kMillisInDay, 30 * kMillisInDay},
           INTERVAL_DAY_TIME())});
  std::vector<RowVectorPtr> vectors{data};

  auto plan = PlanBuilder()
                  .values(vectors)
                  .project({"plus(event_date, interval_val) AS result"})
                  .planNode();

  auto expected = makeRowVector({makeFlatVector<int32_t>(
      {toDateDays("2025-01-02"),
       toDateDays("2025-03-05"),
       toDateDays("2024-03-30")},
      DATE())});
  assertQuery(plan, expected);
}

TEST_F(CudfFilterProjectTest, datePlusIntervalConstantLiteral) {
  auto data = makeRowVector(
      {"event_date"},
      {makeFlatVector<int32_t>(
          {toDateDays("2025-01-01"),
           toDateDays("2025-02-28"),
           toDateDays("2024-02-29")},
          DATE())});
  std::vector<RowVectorPtr> vectors{data};

  // Build expression tree programmatically with a constant interval literal,
  // matching how a query planner delivers date + INTERVAL '1' DAY.
  auto dateField =
      std::make_shared<core::FieldAccessTypedExpr>(DATE(), "event_date");
  auto intervalConst = std::make_shared<core::ConstantTypedExpr>(
      INTERVAL_DAY_TIME(), variant(static_cast<int64_t>(kMillisInDay)));
  auto plusExpr = std::make_shared<core::CallTypedExpr>(
      DATE(),
      std::vector<core::TypedExprPtr>{dateField, intervalConst},
      "plus");

  auto plan = PlanBuilder()
                  .values(vectors)
                  .addNode([&](auto nodeId, auto source) {
                    return std::make_shared<core::ProjectNode>(
                        nodeId,
                        std::vector<std::string>{"result"},
                        std::vector<core::TypedExprPtr>{plusExpr},
                        source);
                  })
                  .planNode();

  auto expected = makeRowVector({makeFlatVector<int32_t>(
      {toDateDays("2025-01-02"),
       toDateDays("2025-03-01"),
       toDateDays("2024-03-01")},
      DATE())});
  assertQuery(plan, expected);
}

TEST_F(CudfFilterProjectTest, switchExpr) {
  auto data = makeRowVector(
      {makeFlatVector<double>({45676567.78, 6789098767.90876, -2.34}),
       makeFlatVector<double>({123.4, 124.5, 1678})});
  auto plan =
      PlanBuilder()
          .values({data})
          .project(
              {"CASE WHEN c0 > 0.0 THEN c0 / c1 ELSE cast(null as double) END AS result"})
          .planNode();
  auto result = AssertQueryBuilder(plan).copyResults(pool());

  auto expected = makeRowVector({
      makeNullableFlatVector<double>(
          {45676567.78 / 123.4, 6789098767.90876 / 124.5, std::nullopt}),
  });
  facebook::velox::test::assertEqualVectors(expected, result);
}

TEST_F(CudfFilterProjectTest, switchWithoutElse) {
  // The fixture disables CPU fallback, so these projections must run on GPU.
  auto data = makeRowVector(
      {"flag", "value", "string_value", "decimal_value"},
      {makeNullableFlatVector<bool>({true, false, std::nullopt, true}),
       makeNullableFlatVector<int64_t>({10, 20, 30, std::nullopt}),
       makeNullableFlatVector<std::string>(
           {"one", "two", "three", std::nullopt}),
       makeNullableFlatVector<int64_t>(
           {123, 456, 789, std::nullopt}, DECIMAL(7, 2))});
  auto assertWithoutElse =
      [&](const std::string& thenSql,
          const core::TypedExprPtr& thenExpr,
          const std::vector<std::optional<int64_t>>& values) {
        SCOPED_TRACE(thenSql);
        auto expected =
            makeRowVector({makeNullableFlatVector<int64_t>(values)});
        auto casePlan =
            PlanBuilder()
                .values({data})
                .project({fmt::format("CASE WHEN flag THEN {} END", thenSql)})
                .planNode();
        AssertQueryBuilder(casePlan).assertResults(expected);

        // DuckDB's SQL parser rejects two-argument IF; construct the typed
        // call.
        auto ifExpr = std::make_shared<core::CallTypedExpr>(
            BIGINT(),
            std::vector<core::TypedExprPtr>{
                std::make_shared<core::FieldAccessTypedExpr>(BOOLEAN(), "flag"),
                thenExpr},
            "if");
        auto ifPlan = PlanBuilder()
                          .values({data})
                          .addNode([&](auto nodeId, auto source) {
                            return std::make_shared<core::ProjectNode>(
                                nodeId,
                                std::vector<std::string>{"result"},
                                std::vector<core::TypedExprPtr>{ifExpr},
                                source);
                          })
                          .planNode();
        AssertQueryBuilder(ifPlan).assertResults(expected);
      };

  assertWithoutElse(
      "value",
      std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "value"),
      {10, std::nullopt, std::nullopt, std::nullopt});
  assertWithoutElse(
      "CAST(7 AS BIGINT)",
      std::make_shared<core::ConstantTypedExpr>(BIGINT(), variant(int64_t{7})),
      {7, std::nullopt, std::nullopt, 7});
  assertWithoutElse(
      "CAST(NULL AS BIGINT)",
      std::make_shared<core::ConstantTypedExpr>(
          BIGINT(), variant::null(TypeKind::BIGINT)),
      {std::nullopt, std::nullopt, std::nullopt, std::nullopt});

  auto typedPlan = PlanBuilder()
                       .values({data})
                       .project({
                           "CASE WHEN flag THEN string_value END",
                           "CASE WHEN flag THEN decimal_value END",
                       })
                       .planNode();
  auto typedExpected = makeRowVector({
      makeNullableFlatVector<std::string>(
          {"one", std::nullopt, std::nullopt, std::nullopt}),
      makeNullableFlatVector<int64_t>(
          {123, std::nullopt, std::nullopt, std::nullopt}, DECIMAL(7, 2)),
  });
  AssertQueryBuilder(typedPlan).assertResults(typedExpected);

  auto plan =
      PlanBuilder()
          .values({data})
          .project({"CASE WHEN flag THEN value ELSE CAST(NULL AS BIGINT) END"})
          .planNode();
  auto expected = makeRowVector({makeNullableFlatVector<int64_t>(
      {10, std::nullopt, std::nullopt, std::nullopt})});
  AssertQueryBuilder(plan).assertResults(expected);
}

// Patch 98-rewrites: the ARRAY projection runs on the GPU (its implicit NULL
// ELSE is a NULL list scalar); the ROW one still falls back to the CPU.
TEST_F(CudfFilterProjectTest, switchWithoutElseNestedTypes) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto previousFallback = config.allowCpuFallback;
  SCOPE_EXIT {
    config.allowCpuFallback = previousFallback;
  };
  config.allowCpuFallback = true;

  auto data = makeRowVector(
      {"flag", "values", "pair"},
      {makeNullableFlatVector<bool>({true, false, std::nullopt}),
       makeArrayVector<int64_t>({{1, 2}, {3}, {}}),
       makeRowVector({makeFlatVector<int64_t>({10, 20, 30})})});
  auto plan = PlanBuilder()
                  .values({data})
                  .project({
                      "CASE WHEN flag THEN values END AS a",
                      "CASE WHEN flag THEN pair END AS r",
                  })
                  .planNode();

  cudf_velox::unregisterCudf();
  auto cpuResult = AssertQueryBuilder(plan).copyResults(pool());
  cudf_velox::registerCudf();
  auto fallbackResult = AssertQueryBuilder(plan).copyResults(pool());
  facebook::velox::test::assertEqualVectors(cpuResult, fallbackResult);
}

// cast_string_to_floating_point_lenient_inf_nan admits inf and nan in any
// letter case. CastFunction parses the Presto spellings only, so the project
// runs on the CPU under the config, unless
// cudf.varchar_cast_lenient_inf_nan_enabled has the GPU parse them too
// (castFromVarcharLenientInfNanEnabledOnGpu, patch 41).
TEST_F(CudfFilterProjectTest, castFromVarcharLenientInfNanFallsBackToCpu) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto previousFallback = config.allowCpuFallback;
  SCOPE_EXIT {
    config.allowCpuFallback = previousFallback;
  };
  config.allowCpuFallback = true;

  auto data = makeRowVector(
      {makeFlatVector<std::string>({"inf", "-Infinity", "nan", "1.5"})});
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"cast(c0 as double) AS result"})
                  .planNode();
  VELOX_ASSERT_USER_THROW(
      AssertQueryBuilder(plan).copyResults(pool()),
      "Cannot cast VARCHAR 'inf' to DOUBLE.");

  constexpr double kInfinity = std::numeric_limits<double>::infinity();
  auto expected = makeRowVector({makeFlatVector<double>(
      {kInfinity, -kInfinity, std::numeric_limits<double>::quiet_NaN(), 1.5})});
  AssertQueryBuilder(plan)
      .config(
          core::QueryConfig::kCastStringToFloatingPointLenientInfNan, "true")
      .assertResults(expected);
}

// Patch 41: with cudf.varchar_cast_lenient_inf_nan_enabled the GPU cast
// accepts the spellings of the config itself, so the project stays on the
// GPU (this fixture allows no CPU fallback) and gives the lenient values
// whether or not the session sets
// cast_string_to_floating_point_lenient_inf_nan. A string that spells no
// value in either mode still fails CAST and is NULL under TRY_CAST.
TEST_F(CudfFilterProjectTest, castFromVarcharLenientInfNanEnabledOnGpu) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto original = config.varcharCastLenientInfNanEnabled;
  SCOPE_EXIT {
    config.varcharCastLenientInfNanEnabled = original;
  };
  config.varcharCastLenientInfNanEnabled = true;

  constexpr double kInfinity = std::numeric_limits<double>::infinity();
  constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
  auto data = makeRowVector({makeNullableFlatVector<std::string>(
      {"inf", "-Infinity", "nan", "1.5", "+INF", " -inf ", std::nullopt})});
  auto expected = makeRowVector({makeNullableFlatVector<double>(
      {kInfinity,
       -kInfinity,
       kNaN,
       1.5,
       kInfinity,
       -kInfinity,
       std::nullopt})});
  for (const auto* expr :
       {"cast(c0 as double) AS result", "try_cast(c0 as double) AS result"}) {
    SCOPED_TRACE(expr);
    auto plan = PlanBuilder().values({data}).project({expr}).planNode();
    AssertQueryBuilder(plan).assertResults(expected);
    AssertQueryBuilder(plan)
        .config(
            core::QueryConfig::kCastStringToFloatingPointLenientInfNan, "true")
        .assertResults(expected);
  }

  auto unparsable =
      makeRowVector({makeFlatVector<std::string>({"inf", "abc"})});
  VELOX_ASSERT_USER_THROW(
      runPlan(
          PlanBuilder()
              .values({unparsable})
              .project({"cast(c0 as double) AS result"})
              .planNode()),
      "Cannot cast VARCHAR 'abc' to DOUBLE.");
  AssertQueryBuilder(
      PlanBuilder()
          .values({unparsable})
          .project({"try_cast(c0 as double) AS result"})
          .planNode())
      .assertResults(makeRowVector(
          {makeNullableFlatVector<double>({kInfinity, std::nullopt})}));
}

TEST_F(CudfFilterProjectTest, greatestLeastAllColumns) {
  auto data = makeRowVector({
      makeFlatVector<double>({1.0, 5.0, -3.0}),
      makeFlatVector<double>({4.0, 2.0, -1.0}),
      makeFlatVector<double>({3.0, 3.0, -2.0}),
  });
  createDuckDbTable({data});
  auto plan =
      PlanBuilder()
          .values({data})
          .project({"greatest(c0, c1, c2) AS g", "least(c0, c1, c2) AS l"})
          .planNode();
  assertQuery(plan, "SELECT greatest(c0, c1, c2), least(c0, c1, c2) FROM tmp");
}

TEST_F(CudfFilterProjectTest, greatestLeastMixed) {
  auto data = makeRowVector({
      makeFlatVector<double>({1.0, 10.0, -3.0}),
      makeFlatVector<double>({4.0, 2.0, -1.0}),
  });
  createDuckDbTable({data});
  auto plan =
      PlanBuilder()
          .values({data})
          .project({"greatest(c0, 5.0, c1) AS g", "least(c0, 0.0, c1) AS l"})
          .planNode();
  assertQuery(
      plan, "SELECT greatest(c0, 5.0, c1), least(c0, 0.0, c1) FROM tmp");
}

TEST_F(CudfFilterProjectTest, greatestLeastAllLiterals) {
  auto data = makeRowVector({makeFlatVector<double>({0.0})});
  auto plan =
      PlanBuilder()
          .values({data})
          .project(
              {"greatest(1.0, 3.0, 2.0) AS g", "least(1.0, 3.0, 2.0) AS l"})
          .planNode();
  auto expected = makeRowVector({
      makeFlatVector<double>({3.0}),
      makeFlatVector<double>({1.0}),
  });
  AssertQueryBuilder(plan).assertResults(expected);
}

TEST_F(CudfFilterProjectTest, greatestLeastWithNulls) {
  auto data = makeRowVector({
      makeNullableFlatVector<double>({1.0, std::nullopt, std::nullopt, 4.0}),
      makeNullableFlatVector<double>({std::nullopt, 2.0, std::nullopt, 5.0}),
      makeNullableFlatVector<double>({3.0, std::nullopt, std::nullopt, 6.0}),
  });
  // Patch 98-rewrites: NULL where any argument is NULL, as on the CPU (DuckDB,
  // the reference before, skips a NULL argument).
  assertProjectMatchesVelox(
      {data}, {"greatest(c0, c1, c2) AS g", "least(c0, c1, c2) AS l"});
}

TEST_F(CudfFilterProjectTest, betweenDouble) {
  auto data = makeRowVector({
      makeFlatVector<double>({-1.0, 0.5, 1.5, 3.0}),
  });
  createDuckDbTable({data});
  auto plan = PlanBuilder()
                  .values({data})
                  .project({"c0 BETWEEN 0.0 AND 2.0 AS result"})
                  .planNode();
  assertQuery(plan, "SELECT c0 BETWEEN 0.0 AND 2.0 AS result FROM tmp");
}

class CudfSimpleFilterProjectTest : public cudf_velox::CudfFunctionBaseTest {
 protected:
  static void SetUpTestCase() {
    parse::registerTypeResolver();
    functions::prestosql::registerAllScalarFunctions();
    aggregate::prestosql::registerAllAggregateFunctions();
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
    cudf_velox::CudfConfig::getInstance().allowCpuFallback = false;
    cudf_velox::registerCudf();
  }

  static void TearDownTestCase() {
    cudf_velox::unregisterCudf();
  }

  void assertExpressionMatchesCpu(
      const std::string& expr,
      const RowVectorPtr& input,
      const RowTypePtr& rowType) {
    auto exprSet = compileExpression(expr, rowType);
    auto expected =
        functions::test::FunctionBaseTest::evaluate(*exprSet, input);
    // Evaluate the typed expression directly (no exec::Expr SQL round-trip) so
    // computed-ROW dereferences and unnamed ROW fields are preserved.
    auto actual = evaluate(makeTypedExpr(expr, rowType), input);
    facebook::velox::test::assertEqualVectors(expected, actual);
  }

  // Checks that the GPU agrees with the CPU on CAST and TRY_CAST to 'target'
  // of a VARCHAR column holding 'values'.
  void assertCastFromVarcharMatchesCpu(
      const std::string& target,
      const std::vector<std::optional<std::string>>& values) {
    const auto rowType = ROW({{"c0", VARCHAR()}});
    const auto input =
        makeRowVector({makeNullableFlatVector<std::string>(values)});
    assertExpressionMatchesCpu(
        fmt::format("cast(c0 as {})", target), input, rowType);
    assertExpressionMatchesCpu(
        fmt::format("try_cast(c0 as {})", target), input, rowType);
  }

  // Checks that no string in 'values' is a 'target' value: CAST fails on the
  // CPU and on the GPU with an error naming the string, and TRY_CAST gives
  // NULL on both.
  void assertCastFromVarcharRejects(
      const std::string& target,
      const std::vector<std::string>& values) {
    const auto rowType = ROW({{"c0", VARCHAR()}});
    const auto castExpr = fmt::format("cast(c0 as {})", target);
    const auto targetName =
        makeTypedExpr(castExpr, rowType)->type()->toString();
    for (const auto& value : values) {
      SCOPED_TRACE(value);
      const auto input = makeRowVector({makeFlatVector<std::string>({value})});
      const auto message =
          fmt::format("Cannot cast VARCHAR '{}' to {}.", value, targetName);
      auto exprSet = compileExpression(castExpr, rowType);
      VELOX_ASSERT_USER_THROW(
          functions::test::FunctionBaseTest::evaluate(*exprSet, input),
          message);
      VELOX_ASSERT_USER_THROW(
          evaluate(makeTypedExpr(castExpr, rowType), input), message);
    }
    assertExpressionMatchesCpu(
        fmt::format("try_cast(c0 as {})", target),
        makeRowVector({makeNullableFlatVector<std::string>(
            std::vector<std::optional<std::string>>(
                values.begin(), values.end()))}),
        rowType);
  }
};

// Registers the Presto functions on top of the built-in ones for the suite
// and clears them afterwards, so the registry of the next suite starts clean.
class CudfPrestoFunctionTest : public CudfSimpleFilterProjectTest {
 protected:
  static void SetUpTestCase() {
    CudfSimpleFilterProjectTest::SetUpTestCase();
    cudf_velox::registerPrestoFunctions("");
  }

  static void TearDownTestCase() {
    cudf_velox::unregisterFunctions();
    CudfSimpleFilterProjectTest::TearDownTestCase();
  }
};

// Every shape of an array row, joined by a plain, an empty and a multi-byte
// separator, must match the CPU: a null element is skipped, an empty or
// all-null array joins to an empty string and a null array stays null.
TEST_F(CudfPrestoFunctionTest, arrayJoinMatchesCpu) {
  using Elements = std::vector<std::optional<std::string>>;
  auto rowType = ROW({{"c0", ARRAY(VARCHAR())}});
  auto input = makeRowVector({makeNullableArrayVector<std::string>({
      Elements{"a", "b", "c"},
      Elements{},
      Elements{"", "d"},
      Elements{"e", std::nullopt},
      Elements{std::nullopt, "f"},
      Elements{std::nullopt},
      std::nullopt,
      Elements{"g"},
      Elements{"h", "", std::nullopt, "i"},
      Elements{"héllo", std::nullopt, std::nullopt, "longer than twelve bytes"},
  })});
  for (const auto* expr :
       {"array_join(c0, ', ')",
        "array_join(c0, '')",
        "array_join(c0, ' — ')"}) {
    SCOPED_TRACE(expr);
    assertExpressionMatchesCpu(expr, input, rowType);
  }
}

// at_timezone keys the packed value with the constant zone and keeps the
// instant, whatever zone the input carries, for a region, UTC and an offset.
TEST_F(CudfPrestoFunctionTest, atTimezoneMatchesCpu) {
  const auto rowType = ROW({{"c0", TIMESTAMP_WITH_TIME_ZONE()}});
  const auto input = makeRowVector({makeNullableFlatVector<int64_t>(
      {pack(0, 0),
       pack(1'700'000'000'123, tz::getTimeZoneID("America/New_York")),
       pack(-1, tz::getTimeZoneID("Asia/Tokyo")),
       pack(kMaxMillisUtc, tz::getTimeZoneID("+14:00")),
       pack(kMinMillisUtc, tz::getTimeZoneID("-14:00")),
       std::nullopt},
      TIMESTAMP_WITH_TIME_ZONE())});
  for (const auto* zone :
       {"UTC", "Asia/Hong_Kong", "America/Los_Angeles", "+05:30", "-08:00"}) {
    SCOPED_TRACE(zone);
    const auto expr = fmt::format("at_timezone(c0, '{}')", zone);
    auto exprSet = compileExpression(expr, rowType);
    auto expected =
        functions::test::FunctionBaseTest::evaluate(*exprSet, input);
    assertPackedValuesEqual(
        expected, evaluate(makeTypedExpr(expr, rowType), input));
  }
}

TEST_F(CudfSimpleFilterProjectTest, castToSmallInt) {
  auto castValue = evaluateOnce<int16_t, int32_t>("cast(c0 as smallint)", 12);
  EXPECT_EQ(castValue, 12);
  auto tryCast =
      evaluateOnce<int16_t, int32_t>("try_cast(c0 as smallint)", -214);
  EXPECT_EQ(tryCast, -214);
}

// The GPU casts that follow Presto's rules, from VARCHAR and from TIMESTAMP to
// VARCHAR, are on in a session with the Presto functions registered, and off
// again for the suites that follow once this one unregisters them.
class CudfPrestoCastTest : public CudfSimpleFilterProjectTest {
 protected:
  static void SetUpTestCase() {
    CudfSimpleFilterProjectTest::SetUpTestCase();
    cudf_velox::registerPrestoFunctions(
        cudf_velox::CudfConfig::getInstance().functionNamePrefix);
  }

  static void TearDownTestCase() {
    cudf_velox::unregisterFunctions();
    CudfSimpleFilterProjectTest::TearDownTestCase();
  }

  // Evaluates 'expr' over 'input', a TIMESTAMP column, with the column stored
  // at day resolution, cuDF's TIMESTAMP_DAYS, the way a reader set to that
  // unit stores it.
  VectorPtr evaluateOverDays(
      const std::string& expr,
      const RowVectorPtr& input) {
    auto& config = cudf_velox::CudfConfig::getInstance();
    const auto originalUnit = config.timestampUnit;
    SCOPE_EXIT {
      config.timestampUnit = originalUnit;
    };
    config.timestampUnit = cudf::type_id::TIMESTAMP_SECONDS;
    auto stream = cudf_velox::cudfGlobalStreamPool().get_stream();
    auto mr = cudf_velox::get_output_mr();
    auto columns =
        cudf_velox::with_arrow::toCudfTable(input, pool_.get(), stream, mr)
            ->release();
    columns.front() = cudf::cast(
        columns.front()->view(),
        cudf::data_type{cudf::type_id::TIMESTAMP_DAYS},
        stream,
        mr);
    return evaluate(
        makeTypedExpr(expr, input->rowType()),
        input->rowType(),
        std::make_unique<cudf::table>(std::move(columns)),
        stream);
  }
};

// A DATE or TIMESTAMP cast to VARCHAR prints as the CPU prints it. cuDF's %Y
// covers the years 0 to 9999, so a batch holding a year outside that range,
// negative or five digits long, takes the path that formats the year apart,
// and a day past the calendar cuDF places a day on fails the cast.
TEST_F(CudfPrestoCastTest, castTemporalToVarchar) {
  const auto check = [&](const VectorPtr& values) {
    const auto rowType = ROW("c0", values->type());
    for (const auto* expr :
         {"cast(c0 as varchar)", "try_cast(c0 as varchar)"}) {
      SCOPED_TRACE(expr);
      assertExpressionMatchesCpu(expr, makeRowVector({values}), rowType);
    }
  };

  // Under the default nanosecond unit: 1970-01-01 00:00:00.000, 1969-12-31
  // 23:59:59.999 and 2026-01-02 00:45:00.123, the fraction cut to
  // milliseconds.
  check(
      makeNullableFlatVector<Timestamp>(
          {
              Timestamp(0, 0),
              Timestamp(-1, 999'999'999),
              Timestamp(1'767'314'700, 123'456'789),
              std::nullopt,
          },
          TIMESTAMP()));

  // The years past the nanosecond range take the coarser units the cuDF
  // Parquet reader and cudf.timestamp_unit produce.
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  for (const auto unit : {
           cudf::type_id::TIMESTAMP_SECONDS,
           cudf::type_id::TIMESTAMP_MILLISECONDS,
           cudf::type_id::TIMESTAMP_MICROSECONDS,
       }) {
    SCOPED_TRACE(static_cast<int>(unit));
    config.timestampUnit = unit;
    // 0000-01-01, 0001-01-01 and 9999-12-31 23:59:59 all fit %Y.
    check(
        makeNullableFlatVector<Timestamp>(
            {
                Timestamp(-62'167'219'200, 0),
                Timestamp(-62'135'596'800, 0),
                std::nullopt,
                Timestamp(253'402'300'799, 0),
            },
            TIMESTAMP()));
    // 10000-01-01 and -0001-01-01 beside an ordinary row.
    check(
        makeNullableFlatVector<Timestamp>(
            {
                Timestamp(253'402'300'800, 0),
                Timestamp(0, 0),
                std::nullopt,
                Timestamp(-62'198'755'200, 0),
            },
            TIMESTAMP()));
    // 10000-01-01 beside 0001-01-01 leaves the %Y range at the top alone, and
    // -0001-12-31 23:59:59 beside an ordinary row at the bottom alone.
    check(
        makeNullableFlatVector<Timestamp>(
            {
                Timestamp(253'402'300'800, 0),
                Timestamp(-62'135'596'800, 0),
                Timestamp(0, 0),
                std::nullopt,
            },
            TIMESTAMP()));
    check(
        makeNullableFlatVector<Timestamp>(
            {
                Timestamp(-62'167'219'201, 0),
                Timestamp(0, 0),
                std::nullopt,
            },
            TIMESTAMP()));
    // -32768-01-01 and 32767-12-31 are the first and last days of cuDF's
    // 16-bit calendar year; -32769-12-31 23:59:59 and 32768-01-01 lie past it.
    check(
        makeNullableFlatVector<Timestamp>(
            {
                Timestamp(-1'096'225'401'600, 0),
                Timestamp(0, 0),
                std::nullopt,
                Timestamp(971'890'876'800, 0),
                Timestamp(-1'096'225'401'601, 0),
                Timestamp(971'890'963'200, 0),
            },
            TIMESTAMP()));
  }

  // The seconds and milliseconds units reach the edges of the calendar cuDF
  // places a day on: -5877641-06-23, day -2^31, and 5879610-09-09 23:59:59,
  // the last second of day 2^31 - 719469, print as on the CPU, and the second
  // before the first and the day after the last fail the cast.
  for (const auto unit :
       {cudf::type_id::TIMESTAMP_SECONDS,
        cudf::type_id::TIMESTAMP_MILLISECONDS}) {
    SCOPED_TRACE(static_cast<int>(unit));
    config.timestampUnit = unit;
    check(
        makeNullableFlatVector<Timestamp>(
            {
                Timestamp(-185'542'587'187'200, 0),
                Timestamp(0, 0),
                std::nullopt,
                Timestamp(185'480'425'151'999, 0),
            },
            TIMESTAMP()));
    for (const int64_t seconds : {-185'542'587'187'201, 185'480'425'152'000}) {
      SCOPED_TRACE(seconds);
      VELOX_ASSERT_UNSUPPORTED_THROW(
          evaluate(
              makeTypedExpr("cast(c0 as varchar)", ROW("c0", TIMESTAMP())),
              makeRowVector({makeFlatVector<Timestamp>(
                  {Timestamp(seconds, 0), Timestamp(0, 0)})})),
          "Cast to VARCHAR of a TIMESTAMP before day -2147483648 or after "
          "day 2146764179 of 1970-01-01 is not supported on the GPU "
          "(https://github.com/facebookincubator/velox/issues/19785)");
    }
  }

  // Under the microsecond unit the fraction is cut to milliseconds as well:
  // 2026-01-02 00:45:00.123 and 1970-01-01 00:00:00.999.
  config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
  check(
      makeNullableFlatVector<Timestamp>(
          {
              Timestamp(1'767'314'700, 123'456'000),
              Timestamp(0, 999'999'000),
              std::nullopt,
          },
          TIMESTAMP()));

  // 1970-01-01, 1969-12-31, 2026-01-02, 0000-01-01, 0001-01-01 and 9999-12-31.
  const auto dates = makeNullableFlatVector<int32_t>(
      {
          0,
          -1,
          DATE()->toDays("2026-01-02"),
          std::nullopt,
          -719'528,
          -719'162,
          2'932'896,
      },
      DATE());
  check(dates);
  // A batch of nulls spans no year.
  check(makeNullableFlatVector<int32_t>({std::nullopt, std::nullopt}, DATE()));
  // 10000-01-01 and -0001-01-01 beside an ordinary row.
  check(
      makeNullableFlatVector<int32_t>(
          {
              2'932'897,
              0,
              std::nullopt,
              -719'893,
          },
          DATE()));
  // 10000-01-01 beside 0001-01-01 leaves the %Y range at the top alone, and
  // -0001-12-31 beside an ordinary row at the bottom alone.
  check(
      makeNullableFlatVector<int32_t>(
          {2'932'897, -719'162, 0, std::nullopt}, DATE()));
  check(makeNullableFlatVector<int32_t>({-719'529, 0, std::nullopt}, DATE()));
  // -32768-01-01 and 32767-12-31 are the first and last days of cuDF's 16-bit
  // calendar year; -32769-12-31, 32768-01-01 and 33000-01-01 lie past it.
  check(
      makeNullableFlatVector<int32_t>(
          {
              -12'687'794,
              0,
              std::nullopt,
              11'248'737,
              -12'687'795,
              11'248'738,
              11'333'475,
          },
          DATE()));
  // The first day a DATE can hold, -5877641-06-23, and the last day cuDF
  // places on the calendar, 5879610-09-09, print as on the CPU; the day after
  // the latter and the last day a DATE can hold fail the cast.
  check(
      makeNullableFlatVector<int32_t>(
          {
              std::numeric_limits<int32_t>::min(),
              0,
              std::nullopt,
              2'146'764'179,
          },
          DATE()));
  for (const int32_t day :
       {2'146'764'180, std::numeric_limits<int32_t>::max()}) {
    SCOPED_TRACE(day);
    VELOX_ASSERT_UNSUPPORTED_THROW(
        evaluate(
            makeTypedExpr("cast(c0 as varchar)", ROW("c0", DATE())),
            makeRowVector({makeFlatVector<int32_t>({day, 0}, DATE())})),
        "Cast to VARCHAR of a DATE before day -2147483648 or after day "
        "2146764179 of 1970-01-01 is not supported on the GPU "
        "(https://github.com/facebookincubator/velox/issues/19785)");
  }

  // A DATE prints the same under legacy_cast and under a session time zone.
  setLegacyCast(true);
  check(dates);
  setTimezone("Asia/Kolkata");
  check(dates);
}

// A TIMESTAMP column a reader stores at day resolution shares cuDF's
// TIMESTAMP_DAYS with DATE and still prints as a TIMESTAMP.
TEST_F(CudfPrestoCastTest, castTimestampStoredAsDaysToVarchar) {
  // 2026-01-02, 1969-12-31, 0000-01-01 and 10000-01-01 at midnight: whole
  // days, which day resolution holds exactly.
  const auto input = makeRowVector({makeNullableFlatVector<Timestamp>(
      {Timestamp(1'767'312'000, 0),
       Timestamp(-86'400, 0),
       std::nullopt,
       Timestamp(-62'167'219'200, 0),
       Timestamp(253'402'300'800, 0)},
      TIMESTAMP())});
  for (const auto* expr : {"cast(c0 as varchar)", "try_cast(c0 as varchar)"}) {
    SCOPED_TRACE(expr);
    auto exprSet = compileExpression(expr, input->rowType());
    facebook::velox::test::assertEqualVectors(
        functions::test::FunctionBaseTest::evaluate(*exprSet, input),
        evaluateOverDays(expr, input));
  }
}

// A TIMESTAMP column a reader stores at day or at second resolution casts to
// TIMESTAMP WITH TIME ZONE from that unit.
TEST_F(CudfPrestoCastTest, castTimestampStoredAsDaysToTimestampWithTimeZone) {
  const auto rowType = ROW({{"c0", TIMESTAMP()}});
  // Whole days: 1970-01-01, 1969-12-31 and 2026-01-02, and a null.
  const auto input = makeRowVector({makeNullableFlatVector<Timestamp>(
      {Timestamp(0, 0),
       Timestamp(-86'400, 0),
       Timestamp(1'767'312'000, 0),
       std::nullopt})});
  const std::string expr = "cast(c0 as timestamp with time zone)";
  auto exprSet = compileExpression(expr, rowType);
  const auto expected =
      functions::test::FunctionBaseTest::evaluate(*exprSet, input);
  assertPackedValuesEqual(expected, evaluateOverDays(expr, input));

  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalUnit = config.timestampUnit;
  SCOPE_EXIT {
    config.timestampUnit = originalUnit;
  };
  config.timestampUnit = cudf::type_id::TIMESTAMP_SECONDS;
  assertPackedValuesEqual(
      expected, evaluate(makeTypedExpr(expr, rowType), input));
}

// The DATE and TIMESTAMP casts to VARCHAR run on the GPU unless the session
// changes the TIMESTAMP's text: legacy_cast prints it with a 'T' separator and
// an unpadded year, and adjust_timestamp_to_session_timezone with a session
// time zone prints it in that zone. A DATE prints the same under both.
TEST_F(CudfPrestoCastTest, castTemporalToVarcharRunsOnGpu) {
  const auto rowType = ROW(
      {{"ts", TIMESTAMP()},
       {"d", DATE()},
       {"zoned", TIMESTAMP_WITH_TIME_ZONE()}});
  const auto runsOnGpu = [&](const std::string& expr,
                             core::QueryCtx* queryCtx) {
    return cudf_velox::canExprRunOnGpu(
        makeTypedExpr(expr, rowType), queryCtx, execCtx_.pool());
  };

  auto* defaults = execCtx_.queryCtx();
  EXPECT_TRUE(runsOnGpu("cast(ts as varchar)", defaults));
  EXPECT_TRUE(runsOnGpu("try_cast(ts as varchar)", defaults));
  EXPECT_TRUE(runsOnGpu("cast(d as varchar)", defaults));
  EXPECT_TRUE(runsOnGpu("length(cast(ts as varchar)) = 23", defaults));
  // JSON is a VARCHAR under another name with its own cast, which quotes the
  // text.
  EXPECT_FALSE(runsOnGpu("cast(ts as json)", defaults));
  EXPECT_FALSE(runsOnGpu("cast(d as json)", defaults));
  // TIMESTAMP WITH TIME ZONE has no cuDF type, so its cast stays on the CPU
  // before any rule below applies.
  EXPECT_FALSE(runsOnGpu("cast(zoned as varchar)", defaults));

  const auto legacy = core::QueryCtx::create(
      nullptr, core::QueryConfig({{core::QueryConfig::kLegacyCast, "true"}}));
  EXPECT_FALSE(runsOnGpu("cast(ts as varchar)", legacy.get()));
  EXPECT_FALSE(runsOnGpu("length(cast(ts as varchar)) = 23", legacy.get()));
  EXPECT_TRUE(runsOnGpu("cast(d as varchar)", legacy.get()));

  const auto zoned = core::QueryCtx::create(
      nullptr,
      core::QueryConfig(
          {{core::QueryConfig::kAdjustTimestampToTimezone, "true"},
           {core::QueryConfig::kSessionTimezone, "Asia/Kolkata"}}));
  EXPECT_FALSE(runsOnGpu("cast(ts as varchar)", zoned.get()));
  EXPECT_TRUE(runsOnGpu("cast(d as varchar)", zoned.get()));

  // Without a session time zone there is nothing to adjust to.
  const auto unzoned = core::QueryCtx::create(
      nullptr,
      core::QueryConfig(
          {{core::QueryConfig::kAdjustTimestampToTimezone, "true"}}));
  EXPECT_TRUE(runsOnGpu("cast(ts as varchar)", unzoned.get()));
}

// A cast from VARCHAR runs on the GPU for the targets CastFunction parses and
// stays on the CPU for the others.
TEST_F(CudfPrestoCastTest, castFromVarcharRunsOnGpu) {
  const auto rowType = ROW({{"c0", VARCHAR()}});
  const auto runsOnGpu = [&](const std::string& expr) {
    return cudf_velox::canExprRunOnGpu(
        makeTypedExpr(expr, rowType), execCtx_.queryCtx(), execCtx_.pool());
  };
  for (const auto* target :
       {"tinyint",
        "smallint",
        "integer",
        "bigint",
        "real",
        "double",
        "boolean",
        // Patch 121.
        "date"}) {
    SCOPED_TRACE(target);
    EXPECT_TRUE(runsOnGpu(fmt::format("cast(c0 as {})", target)));
    EXPECT_TRUE(runsOnGpu(fmt::format("try_cast(c0 as {})", target)));
    EXPECT_TRUE(runsOnGpu(fmt::format("cast(c0 as {}) is null", target)));
  }
  for (const auto* target :
       {"timestamp", "decimal(10, 2)", "interval day to second"}) {
    SCOPED_TRACE(target);
    EXPECT_FALSE(runsOnGpu(fmt::format("cast(c0 as {})", target)));
  }
  // A cast of a constant folds to a literal unless it fails; a failing one is
  // left to the CPU, which raises its error.
  EXPECT_TRUE(runsOnGpu("cast('1.5' as real)"));
  EXPECT_FALSE(runsOnGpu("cast('abc' as real)"));

  // On the CPU a CAST error never surfaces on a row the rest of the expression
  // settles without the cast, so a CAST beside another non-constant argument
  // stays on the CPU, whichever argument holds the cast, a branch of if or
  // switch included. A TRY_CAST there and a CAST with only non-null constants
  // beside it run on the GPU.
  const auto twoColumns = ROW({{"c0", VARCHAR()}, {"c1", DOUBLE()}});
  const auto runsOnGpuWith = [&](const std::string& expr) {
    return cudf_velox::canExprRunOnGpu(
        makeTypedExpr(expr, twoColumns), execCtx_.queryCtx(), execCtx_.pool());
  };
  EXPECT_FALSE(runsOnGpu("c0 <> '' and cast(c0 as integer) > 0"));
  EXPECT_FALSE(runsOnGpu("cast(c0 as integer) > 0 or c0 = ''"));
  EXPECT_FALSE(
      runsOnGpu("coalesce(try_cast(c0 as integer), cast(c0 as integer))"));
  EXPECT_FALSE(runsOnGpuWith("cast(c0 as double) > c1"));
  EXPECT_FALSE(runsOnGpuWith("cast(c0 as double) + c1 > 0.0"));
  EXPECT_FALSE(runsOnGpuWith("if(cast(c0 as boolean), c1, 0.0)"));
  EXPECT_FALSE(runsOnGpu("if(c0 <> '', cast(c0 as bigint), 0)"));
  EXPECT_FALSE(runsOnGpuWith("if(c1 > 0.0, cast(c0 as double), c1)"));
  EXPECT_FALSE(
      runsOnGpu("if(c0 is null, 0, cast(coalesce(c0, 'x') as bigint))"));
  // DuckDB's parser turns a CASE with one WHEN into if, so the switch node is
  // built by hand.
  const auto parsedIf =
      makeTypedExpr("if(c0 = '', 0, cast(c0 as bigint))", rowType);
  EXPECT_FALSE(
      cudf_velox::canExprRunOnGpu(
          std::make_shared<core::CallTypedExpr>(
              parsedIf->type(), parsedIf->inputs(), "switch"),
          execCtx_.queryCtx(),
          execCtx_.pool()));
  EXPECT_TRUE(runsOnGpu("cast(c0 as double) > 0.0"));
  EXPECT_TRUE(runsOnGpu("cast(c0 as double) is null"));
  EXPECT_TRUE(runsOnGpu("if(cast(c0 as boolean), 1, 0)"));
  EXPECT_TRUE(runsOnGpu("c0 <> '' and try_cast(c0 as integer) > 0"));
  EXPECT_TRUE(runsOnGpuWith("try_cast(c0 as double) > c1"));
  EXPECT_TRUE(runsOnGpu("if(c0 <> '', try_cast(c0 as bigint), 0)"));

  // Patch 98-operators: the filter of a FilterProject is checked conjunct by
  // conjunct (canFilterRunOnGpu()) and the AND over them without the rule,
  // as CudfFilterProject masks a conjunct's error on the rows another
  // conjunct drops; an OR and a cast beside another argument within a
  // conjunct keep it.
  const auto filterRunsOnGpu = [&](const std::string& expr,
                                   const RowTypePtr& type) {
    return cudf_velox::canFilterRunOnGpu(
        makeTypedExpr(expr, type), execCtx_.queryCtx(), execCtx_.pool());
  };
  EXPECT_TRUE(
      filterRunsOnGpu("c0 <> '' and cast(c0 as integer) > 0", rowType));
  EXPECT_TRUE(filterRunsOnGpu(
      "c1 > 0.0 and c0 <> '' and cast(c0 as double) > 1.0", twoColumns));
  EXPECT_TRUE(filterRunsOnGpu("cast(c0 as double) > 0.0", rowType));
  EXPECT_FALSE(
      filterRunsOnGpu("cast(c0 as integer) > 0 or c0 = ''", rowType));
  EXPECT_FALSE(
      filterRunsOnGpu("c1 > 0.0 and cast(c0 as double) > c1", twoColumns));
  EXPECT_FALSE(filterRunsOnGpu(
      "c1 > 0.0 and if(c0 <> '', cast(c0 as bigint), 0) > 0", twoColumns));

  // A NULL constant beside the cast keeps it on the CPU as well: a default-null
  // function returns NULL there and drops any error the cast raised. A non-null
  // constant does not.
  EXPECT_FALSE(runsOnGpu("cast(null as bigint) + cast(c0 as bigint) > 0"));
  EXPECT_FALSE(runsOnGpu("cast(c0 as bigint) + cast(null as bigint) > 0"));
  EXPECT_TRUE(runsOnGpu("cast(c0 as bigint) + 1 > 0"));
  EXPECT_TRUE(runsOnGpu("1 + cast(c0 as bigint) > 0"));

  // A join filter is optimized before its check, so a cast of a literal folds
  // away; a CAST of a column keeps the join on the CPU and a TRY_CAST does not.
  const auto joinFilterRunsOnGpu = [&](const std::string& expr) {
    return cudf_velox::canJoinFilterRunOnGpu(
        makeTypedExpr(expr, twoColumns), execCtx_.queryCtx(), execCtx_.pool());
  };
  EXPECT_TRUE(joinFilterRunsOnGpu("c1 > cast('1.5' as double)"));
  EXPECT_FALSE(joinFilterRunsOnGpu("cast(c0 as double) > c1"));
  EXPECT_TRUE(joinFilterRunsOnGpu("try_cast(c0 as double) > c1"));

  // JSON is of VARCHAR kind but has its own cast operator on the CPU.
  const auto jsonRowType = ROW({{"c0", JSON()}});
  for (const auto* target : {"bigint", "double", "boolean"}) {
    SCOPED_TRACE(target);
    EXPECT_FALSE(
        cudf_velox::canExprRunOnGpu(
            makeTypedExpr(fmt::format("cast(c0 as {})", target), jsonRowType),
            execCtx_.queryCtx(),
            execCtx_.pool()));
  }

  // legacy_cast selects rules CastFunction does not implement.
  auto legacyQueryCtx = core::QueryCtx::create(
      nullptr, core::QueryConfig({{core::QueryConfig::kLegacyCast, "true"}}));
  EXPECT_FALSE(
      cudf_velox::canExprRunOnGpu(
          makeTypedExpr("cast(c0 as integer)", rowType),
          legacyQueryCtx.get(),
          execCtx_.pool()));

  // cast_string_to_floating_point_lenient_inf_nan admits spellings of infinity
  // and NaN that CastFunction rejects; it changes only the casts to REAL and
  // DOUBLE.
  auto lenientQueryCtx = core::QueryCtx::create(
      nullptr,
      core::QueryConfig(
          {{core::QueryConfig::kCastStringToFloatingPointLenientInfNan,
            "true"}}));
  const auto runsOnGpuLenient = [&](const std::string& expr) {
    return cudf_velox::canExprRunOnGpu(
        makeTypedExpr(expr, rowType), lenientQueryCtx.get(), execCtx_.pool());
  };
  EXPECT_FALSE(runsOnGpuLenient("cast(c0 as real)"));
  EXPECT_FALSE(runsOnGpuLenient("cast(c0 as double)"));
  EXPECT_FALSE(runsOnGpuLenient("try_cast(c0 as double) is null"));
  EXPECT_TRUE(runsOnGpuLenient("cast(c0 as integer)"));
  EXPECT_TRUE(runsOnGpuLenient("try_cast(c0 as boolean)"));
}

// cudf.join_filter_varchar_cast_enabled lets a join filter with a CAST from
// VARCHAR run on the GPU, which casts every row of a side and raises on a
// string that spells no value, where the CPU casts only the pairs the join
// matches and drops an error the rest of the filter settles. The key covers
// join filters alone and lifts no other check.
TEST_F(CudfPrestoCastTest, joinFilterCastFromVarcharEnabled) {
  const auto rowType =
      ROW({{"c0", VARCHAR()}, {"c1", DOUBLE()}, {"c2", VARCHAR()}});
  const auto joinFilterRunsOnGpu = [&](const std::string& expr) {
    return cudf_velox::canJoinFilterRunOnGpu(
        makeTypedExpr(expr, rowType), execCtx_.queryCtx(), execCtx_.pool());
  };
  const auto runsOnGpu = [&](const std::string& expr) {
    return cudf_velox::canExprRunOnGpu(
        makeTypedExpr(expr, rowType), execCtx_.queryCtx(), execCtx_.pool());
  };
  // The shape of the Kratos join filters: a cast of a column of each side
  // under and and or.
  const std::string castsOfBothSides =
      "(cast(c0 as double) < 0.0 and cast(c2 as double) >= 0.0) or c1 > 1.0";

  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto original = config.joinFilterVarcharCastEnabled;
  SCOPE_EXIT {
    config.joinFilterVarcharCastEnabled = original;
  };

  config.joinFilterVarcharCastEnabled = false;
  EXPECT_FALSE(joinFilterRunsOnGpu("cast(c0 as double) > c1"));
  EXPECT_FALSE(joinFilterRunsOnGpu(castsOfBothSides));
  EXPECT_TRUE(joinFilterRunsOnGpu("try_cast(c0 as double) > c1"));

  config.joinFilterVarcharCastEnabled = true;
  EXPECT_TRUE(joinFilterRunsOnGpu("cast(c0 as double) > c1"));
  EXPECT_TRUE(joinFilterRunsOnGpu(castsOfBothSides));
  EXPECT_TRUE(joinFilterRunsOnGpu("try_cast(c0 as double) > c1"));
  // The structural check stays: no evaluator casts VARCHAR to TIMESTAMP.
  // Patch 121 added the DATE target, which the key governs like the others.
  EXPECT_FALSE(joinFilterRunsOnGpu("cast(c0 as timestamp) is null"));
  EXPECT_TRUE(joinFilterRunsOnGpu("cast(c0 as date) is null"));
  // The session cast settings stay.
  auto lenientQueryCtx = core::QueryCtx::create(
      nullptr,
      core::QueryConfig(
          {{core::QueryConfig::kCastStringToFloatingPointLenientInfNan,
            "true"}}));
  EXPECT_FALSE(
      cudf_velox::canJoinFilterRunOnGpu(
          makeTypedExpr("cast(c0 as double) > c1", rowType),
          lenientQueryCtx.get(),
          execCtx_.pool()));
  // A filter or projection keeps its check: a CAST beside another argument
  // stays on the CPU there.
  EXPECT_FALSE(runsOnGpu("cast(c0 as double) > c1"));
  EXPECT_FALSE(runsOnGpu(castsOfBothSides));
}

// Patch 41: with cudf.varchar_cast_lenient_inf_nan_enabled the GPU cast from
// VARCHAR to REAL or DOUBLE accepts exactly the spellings the CPU accepts
// under cast_string_to_floating_point_lenient_inf_nan, inf, infinity and nan
// in any letter case after an optional sign, besides the strict grammar, and
// does so whether or not the session sets that config; the strings both modes
// reject stay rejected. The CPU under the session config is the reference;
// without it the CPU is strict while the GPU is not, which is the divergence
// the key buys. With the key off the GPU is strict as before.
TEST_F(CudfPrestoCastTest, castFromVarcharLenientInfNanEnabled) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto original = config.varcharCastLenientInfNanEnabled;
  SCOPE_EXIT {
    config.varcharCastLenientInfNanEnabled = original;
    setCastStringToFloatingPointLenientInfNan(false);
  };
  config.varcharCastLenientInfNanEnabled = true;

  constexpr double kInfinity = std::numeric_limits<double>::infinity();
  constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
  const auto rowType = ROW({{"c0", VARCHAR()}});
  // The lenient spellings, the strict ones, overflow, numbers a REAL holds
  // exactly, and NULL. The whitespace is the one the cast trims.
  const auto input = makeRowVector({makeNullableFlatVector<std::string>(
      {"inf",      "+inf",     "-inf",      "Inf",       "INF",
       "infinity", "INFINITY", "InfiNiTy",  "-infinity", "nan",
       "NAN",      "nAn",      "-nan",      "+nan",      " inf ",
       "\t-NAN\n", "Infinity", "-Infinity", "NaN",       "1e400",
       "-1e400",   "1.5",      "-2.5",      "0",         std::nullopt})});
  const std::vector<std::optional<double>> expected = {
      kInfinity,  kInfinity, -kInfinity, kInfinity,  kInfinity,
      kInfinity,  kInfinity, kInfinity,  -kInfinity, kNaN,
      kNaN,       kNaN,      kNaN,       kNaN,       kInfinity,
      kNaN,       kInfinity, -kInfinity, kNaN,       kInfinity,
      -kInfinity, 1.5,       -2.5,       0.0,        std::nullopt};
  std::vector<std::optional<float>> expectedReals;
  for (const auto& value : expected) {
    expectedReals.push_back(
        value.has_value() ? std::optional<float>(static_cast<float>(*value))
                          : std::nullopt);
  }

  // The session config is off: the key alone decides on the GPU.
  for (const auto* expr : {"cast(c0 as double)", "try_cast(c0 as double)"}) {
    SCOPED_TRACE(expr);
    facebook::velox::test::assertEqualVectors(
        makeNullableFlatVector<double>(expected),
        evaluate(makeTypedExpr(expr, rowType), input));
  }
  for (const auto* expr : {"cast(c0 as real)", "try_cast(c0 as real)"}) {
    SCOPED_TRACE(expr);
    facebook::velox::test::assertEqualVectors(
        makeNullableFlatVector<float>(expectedReals),
        evaluate(makeTypedExpr(expr, rowType), input));
  }
  // The CPU without the config is strict: the divergence the key buys.
  VELOX_ASSERT_USER_THROW(
      functions::test::FunctionBaseTest::evaluate(
          *compileExpression("cast(c0 as double)", rowType), input),
      "Cannot cast VARCHAR 'inf' to DOUBLE.");

  // Under the config the CPU accepts the same spellings with the same values
  // and rejects what the GPU rejects.
  setCastStringToFloatingPointLenientInfNan(true);
  for (const auto* expr :
       {"cast(c0 as double)",
        "try_cast(c0 as double)",
        "cast(c0 as real)",
        "try_cast(c0 as real)"}) {
    SCOPED_TRACE(expr);
    assertExpressionMatchesCpu(expr, input, rowType);
  }
  const std::vector<std::string> rejected = {
      "abc",
      "",
      "infinite",
      "infinityy",
      "inf inity",
      "in",
      "i",
      "n",
      "nans",
      "nan(123)",
      "+-inf",
      "--nan",
      "1inf",
      "inf1",
      "1e"};
  assertCastFromVarcharRejects("double", rejected);
  assertCastFromVarcharRejects("real", rejected);

  // Key off: the GPU is strict again, as the CPU without the config.
  config.varcharCastLenientInfNanEnabled = false;
  setCastStringToFloatingPointLenientInfNan(false);
  VELOX_ASSERT_USER_THROW(
      evaluate(makeTypedExpr("cast(c0 as double)", rowType), input),
      "Cannot cast VARCHAR 'inf' to DOUBLE.");
  assertExpressionMatchesCpu("try_cast(c0 as double)", input, rowType);
  assertExpressionMatchesCpu("try_cast(c0 as real)", input, rowType);
}

// Patch 41: a session that sets cast_string_to_floating_point_lenient_inf_nan
// keeps its casts from VARCHAR to REAL and DOUBLE on the CPU unless
// cudf.varchar_cast_lenient_inf_nan_enabled is on, which makes the GPU
// implement the config. The key lifts that one fallback: the structural
// checks, legacy_cast and the join filter guard stay.
TEST_F(CudfPrestoCastTest, castFromVarcharLenientInfNanEnabledRunsOnGpu) {
  const auto rowType = ROW({{"c0", VARCHAR()}, {"c1", DOUBLE()}});
  auto lenientQueryCtx = core::QueryCtx::create(
      nullptr,
      core::QueryConfig(
          {{core::QueryConfig::kCastStringToFloatingPointLenientInfNan,
            "true"}}));
  const auto runsOnGpuLenient = [&](const std::string& expr) {
    return cudf_velox::canExprRunOnGpu(
        makeTypedExpr(expr, rowType), lenientQueryCtx.get(), execCtx_.pool());
  };
  const auto joinFilterRunsOnGpuLenient = [&](const std::string& expr) {
    return cudf_velox::canJoinFilterRunOnGpu(
        makeTypedExpr(expr, rowType), lenientQueryCtx.get(), execCtx_.pool());
  };

  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto original = config.varcharCastLenientInfNanEnabled;
  const auto originalJoinFilterCast = config.joinFilterVarcharCastEnabled;
  SCOPE_EXIT {
    config.varcharCastLenientInfNanEnabled = original;
    config.joinFilterVarcharCastEnabled = originalJoinFilterCast;
  };
  // The patch-37 key stays off: a CAST in a join filter keeps its guard
  // whatever this key says.
  config.joinFilterVarcharCastEnabled = false;

  config.varcharCastLenientInfNanEnabled = false;
  EXPECT_FALSE(runsOnGpuLenient("cast(c0 as real)"));
  EXPECT_FALSE(runsOnGpuLenient("cast(c0 as double)"));
  EXPECT_FALSE(runsOnGpuLenient("try_cast(c0 as double) is null"));
  EXPECT_FALSE(runsOnGpuLenient("try_cast(c0 as double) > c1"));
  EXPECT_FALSE(joinFilterRunsOnGpuLenient("try_cast(c0 as double) > c1"));
  EXPECT_TRUE(runsOnGpuLenient("cast(c0 as integer)"));

  config.varcharCastLenientInfNanEnabled = true;
  EXPECT_TRUE(runsOnGpuLenient("cast(c0 as real)"));
  EXPECT_TRUE(runsOnGpuLenient("cast(c0 as double)"));
  EXPECT_TRUE(runsOnGpuLenient("try_cast(c0 as double) is null"));
  EXPECT_TRUE(runsOnGpuLenient("try_cast(c0 as double) > c1"));
  EXPECT_TRUE(joinFilterRunsOnGpuLenient("try_cast(c0 as double) > c1"));
  EXPECT_TRUE(runsOnGpuLenient("cast(c0 as integer)"));
  // A CAST beside another argument, a target no evaluator parses (Patch 121
  // parses DATE; TIMESTAMP stays) and a CAST in a join filter keep their
  // checks.
  EXPECT_FALSE(runsOnGpuLenient("cast(c0 as double) > c1"));
  EXPECT_FALSE(runsOnGpuLenient("cast(c0 as timestamp)"));
  EXPECT_FALSE(joinFilterRunsOnGpuLenient("cast(c0 as double) > c1"));
  // legacy_cast selects rules CastFunction does not implement, key or not.
  auto legacyQueryCtx = core::QueryCtx::create(
      nullptr,
      core::QueryConfig(
          {{core::QueryConfig::kLegacyCast, "true"},
           {core::QueryConfig::kCastStringToFloatingPointLenientInfNan,
            "true"}}));
  EXPECT_FALSE(
      cudf_velox::canExprRunOnGpu(
          makeTypedExpr("cast(c0 as double)", rowType),
          legacyQueryCtx.get(),
          execCtx_.pool()));
}

TEST_F(CudfPrestoCastTest, castFromVarcharToIntegral) {
  // An optional sign and digits, around which Velox trims ASCII whitespace and
  // control characters.
  const std::vector<std::optional<std::string>> values = {
      "7",
      "-8",
      "+5",
      "0",
      "-0",
      "00012",
      "127",
      "-128",
      " 12 ",
      "\t7\n",
      "\x01"
      "9"
      "\x1f",
      std::nullopt};
  for (const auto* target : {"tinyint", "smallint", "integer", "bigint"}) {
    SCOPED_TRACE(target);
    assertCastFromVarcharMatchesCpu(target, values);
  }
  assertCastFromVarcharMatchesCpu("smallint", {"128", "32767", "-32768"});
  assertCastFromVarcharMatchesCpu(
      "integer", {"32768", "2147483647", "-2147483648"});
  assertCastFromVarcharMatchesCpu(
      "bigint", {"2147483648", "9223372036854775807", "-9223372036854775808"});

  // Fractions and exponents, other characters, nothing but whitespace, and
  // anything non-ASCII, Unicode spaces included.
  const std::vector<std::string> rejected = {
      "1.5",
      "1.",
      "1e3",
      "abc",
      "",
      " ",
      "12abc",
      "1 2",
      "+",
      "-",
      "++5",
      "0x1A",
      "1,000",
      "1_000",
      "\u00a0"
      "12",
      "\u2003"
      "42"
      "\u2029",
      "１２",
      "12 "
      "\x80",
      "12\t"
      "\x80",
      "12 "
      "\x80"
      " "};
  for (const auto* target : {"tinyint", "smallint", "integer", "bigint"}) {
    SCOPED_TRACE(target);
    assertCastFromVarcharRejects(target, rejected);
  }
  // Out of range, including a magnitude that begins with the type's minimum.
  assertCastFromVarcharRejects("tinyint", {"128", "-129", "-1280", "-1281"});
  assertCastFromVarcharRejects("smallint", {"32768", "-32769", "-327681"});
  assertCastFromVarcharRejects(
      "integer", {"2147483648", "-2147483649", "-21474836481"});
  assertCastFromVarcharRejects(
      "bigint",
      {"9223372036854775808", "-9223372036854775809", "-92233720368547758081"});
}

TEST_F(CudfPrestoCastTest, castFromVarcharToFloatingPoint) {
  // Decimal and scientific literals with the ASCII whitespace Presto skips
  // around them, the exact spellings Infinity and NaN, and values beyond the
  // range of the type.
  const std::vector<std::optional<std::string>> values = {
      "1.5",
      "-2",
      "0",
      "-0",
      "+5",
      "1.",
      ".5",
      "+.5",
      "1.e2",
      "007.5",
      "0.1",
      "2.675",
      "123456.789",
      "1e3",
      "1E3",
      "1e-3",
      "1.25E+2",
      "-100",
      " 1.5 ",
      "\t2\n",
      "\x1c"
      "3"
      "\x1f",
      "1e400",
      "-1e400",
      "1e-400",
      "Infinity",
      "+Infinity",
      "-Infinity",
      "NaN",
      "+NaN",
      "-NaN",
      std::nullopt};
  assertCastFromVarcharMatchesCpu("real", values);
  assertCastFromVarcharMatchesCpu("double", values);
  // Beyond the range of REAL.
  assertCastFromVarcharMatchesCpu("real", {"1.7E308", "4e38", "-4e38"});

  // Other spellings of infinity and NaN, letters, missing digits, and the
  // control characters and Unicode spaces that only the integral cast trims.
  const std::vector<std::string> rejected = {
      "abc",
      "",
      " ",
      "1.2f",
      "1.2d",
      "1.2.3",
      "1e",
      "1e+",
      "e5",
      ".e5",
      ".",
      "+",
      "-",
      "+-1",
      "0x1A",
      "1,000",
      "1_000",
      "1 2",
      "12abc",
      "inf",
      "-inf",
      "Inf",
      "infinity",
      "INFINITY",
      "InfiNiTy",
      "nan",
      "NAN",
      "\u00a0"
      "1.5",
      "\x01"
      "1.5",
      "\u2003"
      "1.5",
      "１.５",
      "1.5 "
      "\x80",
      "1.5\t"
      "\x80"};
  assertCastFromVarcharRejects("real", rejected);
  assertCastFromVarcharRejects("double", rejected);
}

// Patch 39: the validity check of the cast is a precompiled kernel; a column
// of many blocks mixing numbers, the accepted and the rejected spellings and
// nulls must match the CPU under TRY_CAST. The REAL rows are halves, which a
// float holds exactly, so that the parse cannot differ in the last bit.
TEST_F(CudfPrestoCastTest, castFromVarcharToFloatingPointManyBlocks) {
  const std::vector<std::string> spellings = {
      "1.5",
      " -2 ",
      "1e3",
      "NaN",
      "-Infinity",
      "abc",
      "",
      "1e",
      "inf",
      "+.5",
      "1.e2",
      "\t3\n",
      "1,000",
      "007.5",
      ".",
      "1.2.3"};
  const auto rowType = ROW({{"c0", VARCHAR()}});
  const auto makeInput = [&](bool halves) {
    std::vector<std::optional<std::string>> values;
    values.reserve(100'000);
    for (int32_t i = 0; i < 100'000; ++i) {
      if (i % 13 == 0) {
        values.push_back(std::nullopt);
      } else if (i % 5 == 0) {
        values.push_back(spellings[i % spellings.size()]);
      } else if (halves) {
        values.push_back(fmt::format("{}.5", i - 50'000));
      } else {
        values.push_back(fmt::format("{}.{}", i - 50'000, i % 1'000));
      }
    }
    return makeRowVector({makeNullableFlatVector<std::string>(values)});
  };
  assertExpressionMatchesCpu(
      "try_cast(c0 as double)", makeInput(/*halves=*/false), rowType);
  assertExpressionMatchesCpu(
      "try_cast(c0 as real)", makeInput(/*halves=*/true), rowType);
}

// CAST names the first string, in row order, that spells no value.
TEST_F(CudfPrestoCastTest, castFromVarcharNamesFirstOffendingRow) {
  const auto rowType = ROW({{"c0", VARCHAR()}});
  const auto input = makeRowVector({makeNullableFlatVector<std::string>(
      {"1", std::nullopt, "abc", "xyz", "0"})});
  for (const auto& [target, name] :
       {std::pair{"double", "DOUBLE"},
        std::pair{"bigint", "BIGINT"},
        std::pair{"boolean", "BOOLEAN"}}) {
    SCOPED_TRACE(target);
    const auto castExpr = fmt::format("cast(c0 as {})", target);
    const auto message = fmt::format("Cannot cast VARCHAR 'abc' to {}.", name);
    auto exprSet = compileExpression(castExpr, rowType);
    VELOX_ASSERT_USER_THROW(
        functions::test::FunctionBaseTest::evaluate(*exprSet, input), message);
    VELOX_ASSERT_USER_THROW(
        evaluate(makeTypedExpr(castExpr, rowType), input), message);
  }
}

// The evaluator hands a branch of if its inputs with the other rows nulled, so
// a cast of a column in a branch raises on no string the condition excludes.
// The validator keeps such an if on the CPU all the same, see
// castFromVarcharRunsOnGpu.
TEST_F(CudfPrestoCastTest, castFromVarcharUnderIf) {
  const auto rowType = ROW({{"c0", VARCHAR()}});
  const auto input = makeRowVector(
      {makeNullableFlatVector<std::string>({"1", "x", std::nullopt, "3", ""})});
  assertExpressionMatchesCpu(
      "if(c0 <> 'x' and c0 <> '', cast(c0 as bigint), 0)", input, rowType);
  assertExpressionMatchesCpu(
      "if(c0 = 'x' or c0 = '', 0, cast(c0 as bigint))", input, rowType);
}

TEST_F(CudfPrestoCastTest, castFromVarcharToBoolean) {
  // t, f, 1, 0, true and false in any case; nothing is trimmed.
  assertCastFromVarcharMatchesCpu(
      "boolean",
      {"t",
       "T",
       "f",
       "F",
       "1",
       "0",
       "true",
       "TRUE",
       "True",
       "tRuE",
       "false",
       "FALSE",
       "False",
       std::nullopt});
  assertCastFromVarcharRejects(
      "boolean",
      {" true",
       "true ",
       "tru",
       "truee",
       "yes",
       "no",
       "on",
       "off",
       "y",
       "n",
       "2",
       "-1",
       "01",
       "",
       "nan"});
}

// Patch 121: the cast from VARCHAR to DATE, one precompiled kernel with the
// grammar of the Presto cast (whitespace dropped from either end, an optional
// sign, the year's digits, '-', a month and a day of one or two digits, a
// valid calendar date whose days fit int32); TRY_CAST gives NULL for anything
// else and CAST raises naming the string, as for the other targets. The
// telemetry's TRY_CAST(.. AS DATE) and TRY(CAST(TRIM(x) AS DATE)) shapes run
// on the GPU through it.
TEST_F(CudfPrestoCastTest, castFromVarcharToDate) {
  assertCastFromVarcharMatchesCpu(
      "date",
      {"2024-01-05",
       " 2024-01-05",
       "2024-01-05 ",
       "\t2024-01-05\n",
       "2024-1-5",
       "+2024-01-05",
       "-0001-01-01",
       "0001-01-01",
       "0000-02-29",
       "9999-12-31",
       "-9999-12-31",
       "12024-01-05",
       "0000000002024-01-05",
       "1970-01-01",
       "1969-12-31",
       "2024-02-29",
       std::nullopt});
  assertCastFromVarcharRejects(
      "date",
      {"",
       " ",
       "2024-01-05T",
       "2024-01-05T00:00:00",
       "2024-01-05 00:00:00",
       "2024/01/05",
       "2024-01",
       "2024",
       "2024-02-30",
       "2023-02-29",
       "2024-13-01",
       "2024-00-01",
       "2024-01-00",
       "2024-01-05x",
       "20240105",
       "abc",
       "2024-01-05\t2",
       "-",
       "+",
       "2024-",
       "2024-01-",
       "--2024-01-05",
       "6000000-01-01",
       "99999999999-01-01"});
}

// A cast from VARCHAR inside an expression the AST evaluates is precomputed by
// CastFunction, since the AST has no cast from strings.
TEST_F(CudfPrestoCastTest, castFromVarcharInsideAstExpression) {
  const auto rowType = ROW({{"c0", VARCHAR()}, {"c1", DOUBLE()}});
  const auto input = makeRowVector(
      {makeNullableFlatVector<std::string>(
           {"1.5", "-2", "0", "1e3", std::nullopt, "x"}),
       makeFlatVector<double>({1.0, -3.0, 0.5, 999.0, 2.0, 3.0})});
  assertExpressionMatchesCpu("try_cast(c0 as double) < 0.0", input, rowType);
  assertExpressionMatchesCpu("try_cast(c0 as double) > c1", input, rowType);
  assertExpressionMatchesCpu("try_cast(c0 as double) + c1", input, rowType);
  assertExpressionMatchesCpu("try_cast(c0 as bigint) < 0", input, rowType);
  assertExpressionMatchesCpu(
      "try_cast(c0 as real) is null and c1 > 0.0", input, rowType);

  const auto valid = makeRowVector(
      {makeNullableFlatVector<std::string>({"1.5", "-2", std::nullopt, "1e3"}),
       makeFlatVector<double>({1.0, -3.0, 0.5, 999.0})});
  assertExpressionMatchesCpu("cast(c0 as double) < 0.0", valid, rowType);
  assertExpressionMatchesCpu("cast(c0 as double) > c1", valid, rowType);
}

TEST_F(CudfSimpleFilterProjectTest, rowConstructorAndDereference) {
  auto rowType = ROW({{"c0", INTEGER()}, {"c1", VARCHAR()}});
  auto c0 = makeNullableFlatVector<int32_t>({1, std::nullopt, 3});
  auto c1 = makeNullableFlatVector<std::string>({"x", "y", std::nullopt});
  auto input = makeRowVector({c0, c1});

  assertExpressionMatchesCpu("row_constructor(c0, c1).c1", input, rowType);
  assertExpressionMatchesCpu("row_constructor(c0, c1).c2", input, rowType);
  assertExpressionMatchesCpu("row_constructor(c0, 1).c2", input, rowType);
  assertExpressionMatchesCpu(
      "row_constructor(c0, cast(null as varchar)).c1", input, rowType);
  assertExpressionMatchesCpu(
      "row_constructor(c0, cast(null as varchar)).c2", input, rowType);
  assertExpressionMatchesCpu(
      "row_constructor(cast(null as integer), c1).c1", input, rowType);
  assertExpressionMatchesCpu(
      "row_constructor(cast(null as integer), c1).c2", input, rowType);
  assertExpressionMatchesCpu("row_constructor(c0, 'z').c2", input, rowType);
  assertExpressionMatchesCpu(
      "row_constructor(row_constructor(c0, c1), cast(null as integer)).c1.c1",
      input,
      rowType);
  assertExpressionMatchesCpu(
      "row_constructor(row_constructor(c0, c1), cast(null as integer)).c1.c2",
      input,
      rowType);
  assertExpressionMatchesCpu(
      "row_constructor(row_constructor(c0, cast(null as varchar)), 1).c1.c2",
      input,
      rowType);
}

TEST_F(CudfSimpleFilterProjectTest, nullableStructDereference) {
  auto rowType = ROW({{"r", ROW({{"a", INTEGER()}, {"b", VARCHAR()}})}});
  auto a = makeNullableFlatVector<int32_t>({1, 2, std::nullopt, 4});
  auto b = makeNullableFlatVector<std::string>({"x", std::nullopt, "z", "w"});
  auto nullableStruct = makeRowVector({"a", "b"}, {a, b}, nullEvery(2));
  auto input = makeRowVector({"r"}, {nullableStruct});

  assertExpressionMatchesCpu("r.a", input, rowType);
  assertExpressionMatchesCpu("r.b", input, rowType);
}

TEST_F(CudfSimpleFilterProjectTest, rowConstructorDereferenceByIndex) {
  auto c0 = makeNullableFlatVector<int32_t>({1, std::nullopt, 3});
  auto c1 = makeNullableFlatVector<std::string>({"x", "y", std::nullopt});
  auto input = makeRowVector({c0, c1});

  auto unnamedRowType = ROW({{"", INTEGER()}, {"", VARCHAR()}});
  auto typed = std::make_shared<core::DereferenceTypedExpr>(
      VARCHAR(),
      std::make_shared<core::CallTypedExpr>(
          unnamedRowType,
          std::vector<core::TypedExprPtr>{
              std::make_shared<core::FieldAccessTypedExpr>(INTEGER(), "c0"),
              std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c1"),
          },
          "row_constructor"),
      1);
  exec::ExprSet exprSet({typed}, &execCtx_, /*enableConstantFolding*/ false);

  auto expected = functions::test::FunctionBaseTest::evaluate(exprSet, input);
  auto actual = evaluate(typed, input);
  facebook::velox::test::assertEqualVectors(expected, actual);
}

TEST_F(CudfSimpleFilterProjectTest, rowConstructorDereferenceByName) {
  auto c0 = makeNullableFlatVector<int32_t>({1, std::nullopt, 3});
  auto c1 = makeNullableFlatVector<std::string>({"x", "y", std::nullopt});
  auto input = makeRowVector({c0, c1});

  auto namedRowType = ROW({{"left", INTEGER()}, {"right", VARCHAR()}});
  auto typed = std::make_shared<core::FieldAccessTypedExpr>(
      VARCHAR(),
      std::make_shared<core::CallTypedExpr>(
          namedRowType,
          std::vector<core::TypedExprPtr>{
              std::make_shared<core::FieldAccessTypedExpr>(INTEGER(), "c0"),
              std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c1"),
          },
          "row_constructor"),
      "right");
  exec::ExprSet exprSet({typed}, &execCtx_, /*enableConstantFolding*/ false);

  auto expected = functions::test::FunctionBaseTest::evaluate(exprSet, input);
  auto actual = evaluate(typed, input);
  facebook::velox::test::assertEqualVectors(expected, actual);
}

// Test unary math functions
TEST_F(CudfSimpleFilterProjectTest, unaryMathFunctions) {
  auto testUnaryFunction =
      [&](std::string expr, double input, double expected) {
        auto valueOpt = evaluateOnce<double, double>(expr, input);
        EXPECT_DOUBLE_EQ(valueOpt.value(), expected);
      };
  // Trigonometric functions (use 0.0 where stable/clean)
  testUnaryFunction("sin(c0)", 0.0, 0.0);
  testUnaryFunction("cos(c0)", 0.0, 1.0);
  testUnaryFunction("tan(c0)", 0.0, 0.0);

  // Inverse trig (use stable inputs)
  testUnaryFunction("asin(c0)", 0.0, 0.0);
  testUnaryFunction("acos(c0)", 1.0, 0.0);
  testUnaryFunction("atan(c0)", 0.0, 0.0);

  // Hyperbolic functions
  testUnaryFunction("cosh(c0)", 0.0, 1.0);
  testUnaryFunction("tanh(c0)", 0.0, 0.0);

  // Exponential / log / roots
  testUnaryFunction("exp(c0)", 0.0, 1.0);
  testUnaryFunction("ln(c0)", 1.0, 0.0);
  testUnaryFunction("sqrt(c0)", 4.0, 2.0);
  testUnaryFunction("cbrt(c0)", 8.0, 2.0);

  // Absolute value
  testUnaryFunction("abs(c0)", -5.5, 5.5);
}

TEST_F(CudfSimpleFilterProjectTest, nullLogicalAnd) {
  const auto rowType = ROW({{"c0", BOOLEAN()}, {"c1", BOOLEAN()}});
  // All 9 combinations of {true, false, null} x {true, false, null}.
  auto c0 = makeNullableFlatVector<bool>({
      true,
      true,
      true,
      false,
      false,
      false,
      std::nullopt,
      std::nullopt,
      std::nullopt,
  });
  auto c1 = makeNullableFlatVector<bool>({
      true,
      false,
      std::nullopt,
      true,
      false,
      std::nullopt,
      true,
      false,
      std::nullopt,
  });
  auto input = makeRowVector({c0, c1});
  assertExpressionMatchesCpu("c0 AND c1", input, rowType);
}

TEST_F(CudfSimpleFilterProjectTest, nullLogicalOr) {
  const auto rowType = ROW({{"c0", BOOLEAN()}, {"c1", BOOLEAN()}});
  auto c0 = makeNullableFlatVector<bool>({
      true,
      true,
      true,
      false,
      false,
      false,
      std::nullopt,
      std::nullopt,
      std::nullopt,
  });
  auto c1 = makeNullableFlatVector<bool>({
      true,
      false,
      std::nullopt,
      true,
      false,
      std::nullopt,
      true,
      false,
      std::nullopt,
  });
  auto input = makeRowVector({c0, c1});
  assertExpressionMatchesCpu("c0 OR c1", input, rowType);
}

TEST_F(CudfSimpleFilterProjectTest, nullLogicalAndThreeArg) {
  const auto rowType =
      ROW({{"c0", BOOLEAN()}, {"c1", BOOLEAN()}, {"c2", BOOLEAN()}});
  // (true AND null) AND false -> false; (null AND true) AND false -> false.
  auto c0 = makeNullableFlatVector<bool>({true, std::nullopt, false});
  auto c1 = makeNullableFlatVector<bool>({std::nullopt, true, true});
  auto c2 = makeNullableFlatVector<bool>({false, false, true});
  auto input = makeRowVector({c0, c1, c2});
  assertExpressionMatchesCpu("c0 AND c1 AND c2", input, rowType);
}

TEST_F(CudfSimpleFilterProjectTest, nullLogicalOrThreeArg) {
  const auto rowType =
      ROW({{"c0", BOOLEAN()}, {"c1", BOOLEAN()}, {"c2", BOOLEAN()}});
  // (false OR null) OR true -> true; (null OR false) OR true -> true.
  auto c0 = makeNullableFlatVector<bool>({false, std::nullopt, std::nullopt});
  auto c1 = makeNullableFlatVector<bool>({std::nullopt, false, false});
  auto c2 = makeNullableFlatVector<bool>({true, true, true});
  auto input = makeRowVector({c0, c1, c2});
  assertExpressionMatchesCpu("c0 OR c1 OR c2", input, rowType);
}

TEST_F(CudfSimpleFilterProjectTest, logicalAndAllLiterals) {
  const auto rowType = ROW({{"c0", BOOLEAN()}});
  auto input = makeRowVector({makeFlatVector<bool>({true})});
  for (const auto& expr :
       {"true AND true",
        "true AND false",
        "false AND true",
        "false AND false"}) {
    assertExpressionMatchesCpu(expr, input, rowType);
  }
}

TEST_F(CudfSimpleFilterProjectTest, logicalOrAllLiterals) {
  const auto rowType = ROW({{"c0", BOOLEAN()}});
  auto input = makeRowVector({makeFlatVector<bool>({true})});
  for (const auto& expr :
       {"true OR true", "true OR false", "false OR true", "false OR false"}) {
    assertExpressionMatchesCpu(expr, input, rowType);
  }
}

TEST_F(CudfSimpleFilterProjectTest, logicalAndColumnWithLiteral) {
  const auto rowType = ROW({{"c0", BOOLEAN()}});
  auto c0 =
      makeNullableFlatVector<bool>({true, false, std::nullopt, std::nullopt});
  auto input = makeRowVector({c0});
  for (const auto& expr :
       {"c0 AND true", "true AND c0", "c0 AND false", "false AND c0"}) {
    assertExpressionMatchesCpu(expr, input, rowType);
  }
}

TEST_F(CudfSimpleFilterProjectTest, logicalOrColumnWithLiteral) {
  const auto rowType = ROW({{"c0", BOOLEAN()}});
  auto c0 =
      makeNullableFlatVector<bool>({true, false, std::nullopt, std::nullopt});
  auto input = makeRowVector({c0});
  for (const auto& expr :
       {"c0 OR true", "true OR c0", "c0 OR false", "false OR c0"}) {
    assertExpressionMatchesCpu(expr, input, rowType);
  }
}

TEST_F(CudfSimpleFilterProjectTest, logicalAndThreeArgLiteralsMixed) {
  const auto rowType = ROW({{"c0", BOOLEAN()}, {"c1", BOOLEAN()}});
  auto c0 = makeNullableFlatVector<bool>({true, false, std::nullopt});
  auto c1 = makeNullableFlatVector<bool>({false, true, true});
  auto input = makeRowVector({c0, c1});
  for (const auto& expr :
       {"c0 AND true AND c1",
        "true AND c0 AND c1",
        "c0 AND c1 AND false",
        "false AND c0 AND c1"}) {
    assertExpressionMatchesCpu(expr, input, rowType);
  }
}

TEST_F(CudfSimpleFilterProjectTest, logicalOrThreeArgLiteralsMixed) {
  const auto rowType = ROW({{"c0", BOOLEAN()}, {"c1", BOOLEAN()}});
  auto c0 = makeNullableFlatVector<bool>({false, true, std::nullopt});
  auto c1 = makeNullableFlatVector<bool>({false, false, true});
  auto input = makeRowVector({c0, c1});
  for (const auto& expr :
       {"c0 OR false OR c1",
        "false OR c0 OR c1",
        "c0 OR c1 OR true",
        "true OR c0 OR c1"}) {
    assertExpressionMatchesCpu(expr, input, rowType);
  }
}

TEST_F(CudfFilterProjectTest, andAndAndExpr) {
  auto data = makeRowVector(
      {makeFlatVector<int64_t>({100, 100, 100, 100}, DECIMAL(17, 2)),
       makeFlatVector<int64_t>({100, -100, 100, 100}, DECIMAL(17, 2)),
       makeFlatVector<int64_t>({100, -100, -100, 100}, DECIMAL(17, 2)),
       makeFlatVector<int64_t>({100, -100, -100, -100}, DECIMAL(17, 2))});
  auto plan =
      PlanBuilder()
          .values({data})
          .project(
              {"(c0 > CAST(0.0 AS DECIMAL(17, 2))) AND (c1 > CAST(0.0 AS DECIMAL(17, 2))) AND (c2 > CAST(0.0 AS DECIMAL(17, 2))) AND (c3 > CAST(0.0 AS DECIMAL(17, 2))) AS result"})
          .planNode();
  auto result = AssertQueryBuilder(plan).copyResults(pool());

  auto expected = makeRowVector({
      makeNullableFlatVector<bool>({true, false, false, false}),
  });
  facebook::velox::test::assertEqualVectors(expected, result);
}

TEST_F(CudfFilterProjectTest, andAndAndWithDecimalDivideBelowExpr) {
  auto data = makeRowVector(
      {makeFlatVector<int64_t>({100, 100, 100, 100}, DECIMAL(17, 2)),
       makeFlatVector<int64_t>({100, -100, 100, 100}, DECIMAL(17, 2)),
       makeFlatVector<int64_t>({100, -100, -100, 100}, DECIMAL(17, 2)),
       makeFlatVector<int64_t>({100, -100, -100, -100}, DECIMAL(17, 2))});
  auto plan =
      PlanBuilder()
          .values({data})
          .project(
              {"(CAST((c0 / CAST(3.0 AS DECIMAL(17,2))) AS DECIMAL(17, 2)) > CAST(0.0 AS DECIMAL(17, 2))) AND (c1 > CAST(0.0 AS DECIMAL(17, 2))) AND (c2 > CAST(0.0 AS DECIMAL(17, 2))) AND (c3 > CAST(0.0 AS DECIMAL(17, 2))) AS result"})
          .planNode();
  auto result = AssertQueryBuilder(plan).copyResults(pool());

  auto expected = makeRowVector({
      makeNullableFlatVector<bool>({true, false, false, false}),
  });
  facebook::velox::test::assertEqualVectors(expected, result);
}

TEST_F(CudfSimpleFilterProjectTest, roundDouble) {
  parse::ParseOptions options;
  options.parseIntegerAsBigint = false;

  // round(double) with no scale (defaults to 0)
  auto data = makeRowVector(
      {makeFlatVector<double>({3.14159, 2.71828, -1.5, 0.5, 100.999})});
  auto plan = PlanBuilder()
                  .setParseOptions(options)
                  .values({data})
                  .project({"round(c0) as c1"})
                  .planNode();
  auto expected =
      makeRowVector({makeFlatVector<double>({3.0, 3.0, -2.0, 1.0, 101.0})});
  AssertQueryBuilder(plan).assertResults(expected);

  // round(double, 2)
  plan = PlanBuilder()
             .setParseOptions(options)
             .values({data})
             .project({"round(c0, 2) as c1"})
             .planNode();
  expected =
      makeRowVector({makeFlatVector<double>({3.14, 2.72, -1.5, 0.5, 101.0})});
  AssertQueryBuilder(plan).assertResults(expected);

  // round(double, -1) — round to nearest 10
  data =
      makeRowVector({makeFlatVector<double>({123.456, -987.654, 55.0, 5.0})});
  plan = PlanBuilder()
             .setParseOptions(options)
             .values({data})
             .project({"round(c0, -1) as c1"})
             .planNode();
  expected =
      makeRowVector({makeFlatVector<double>({120.0, -990.0, 60.0, 10.0})});
  AssertQueryBuilder(plan).assertResults(expected);

  // round(double, -3) — round to nearest 1000
  data = makeRowVector({makeFlatVector<double>({4123.0, 456789098.0})});
  plan = PlanBuilder()
             .setParseOptions(options)
             .values({data})
             .project({"round(c0, -3) as c1"})
             .planNode();
  expected = makeRowVector({makeFlatVector<double>({4000.0, 456789000.0})});
  AssertQueryBuilder(plan).assertResults(expected);

  // Large values
  data = makeRowVector({makeFlatVector<double>({1e15 + 0.5, -1e15 - 0.5})});
  plan = PlanBuilder()
             .setParseOptions(options)
             .values({data})
             .project({"round(c0) as c1"})
             .planNode();
  expected = makeRowVector({makeFlatVector<double>({1e15 + 1.0, -1e15 - 1.0})});
  AssertQueryBuilder(plan).assertResults(expected);

  // Corner cases: IEEE-754 half-way values and representation artifacts.
  // The FLOAT64 round path JIT-compiles Velox CPU's round algorithm
  // (std::round(x * factor) / factor), so the result depends on the actual
  // binary value of the input and on any rounding introduced by the factor
  // multiply. For example, 2.675 is stored as 2.6749999999999998 but
  // multiplied by 100 lands on the exactly-representable 267.5 tie, which
  // std::round rounds away from zero to 268 -> 2.68. By contrast, 1.005 is
  // stored as 1.0049999999999999 and multiplied by 100 falls just below
  // 100.5, which rounds down to 100 -> 1.00.
  data = makeRowVector({makeFlatVector<double>({
      // HALF_UP ties at integer magnitudes.
      2.5,
      3.5,
      -2.5,
      -3.5,
      2.675,
      0.1,
      0.3,
      1.005,
      1.0000000000000002,
      0.0,
      0.5,
      -0.5,
      -1.5,
      -2.675,
      -1.6,
      -1.645,
      0.125,
      1e-10,
      999999999999999.5,
  })});
  plan = PlanBuilder()
             .setParseOptions(options)
             .values({data})
             .project({"round(c0) as c1"})
             .planNode();
  expected = makeRowVector({makeFlatVector<double>({
      3.0, 4.0,  -3.0, -4.0, 3.0,  0.0,  0.0, 1.0, 1.0,  0.0,
      1.0, -1.0, -2.0, -3.0, -2.0, -2.0, 0.0, 0.0, 1e15,
  })});
  AssertQueryBuilder(plan).assertResults(expected);

  plan = PlanBuilder()
             .setParseOptions(options)
             .values({data})
             .project({"round(c0, 2) as c1"})
             .planNode();
  expected = makeRowVector({makeFlatVector<double>({
      2.5,
      3.5,
      -2.5,
      -3.5,
      2.68,
      0.1,
      0.3,
      1.0,
      1.0,
      0.0,
      0.5,
      -0.5,
      -1.5,
      -2.68,
      -1.6,
      -1.65,
      0.13,
      0.0,
      999999999999999.5,
  })});
  AssertQueryBuilder(plan).assertResults(expected);
}

// Patch 39: round(DOUBLE) is a precompiled kernel with the arithmetic of the
// CPU's round(): NaN and the infinities pass through, ties round away from
// zero on both signs, a scale beyond the range of a double's power of ten
// saturates as the CPU's factor does, a null stays null, and a column of many
// blocks exercises the grid stride. The values in [17592186044415,
// 17592186044416), between the threshold literal of the replaced UDF and the
// CPU's float literal 17592186044415.F (2^44), take the CPU's factor path on
// both sides: round(x, 300) is infinity for them on the CPU, and the UDF gave
// the value back.
TEST_F(CudfSimpleFilterProjectTest, roundDoubleSpecialValuesMatchCpu) {
  // round(DOUBLE, INTEGER): the scale literals must not parse as BIGINT.
  options_.parseIntegerAsBigint = false;
  constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
  constexpr double kInfinity = std::numeric_limits<double>::infinity();
  const auto rowType = ROW({{"c0", DOUBLE()}});
  const auto input = makeRowVector({makeNullableFlatVector<double>({
      kNaN,
      kInfinity,
      -kInfinity,
      2.5,
      -2.5,
      3.5,
      -3.5,
      0.5,
      -0.5,
      1.005,
      2.675,
      -2.675,
      -1.645,
      1e300,
      -1e300,
      123'456'789.987654321,
      17'592'186'044'414.5,
      17'592'186'044'415.25,
      17'592'186'044'415.5,
      -17'592'186'044'415.75,
      17'592'186'044'416.5,
      -17'592'186'044'416.5,
      1e-10,
      0.0,
      -0.0,
      std::nullopt,
  })});
  for (const auto* expr :
       {"round(c0)",
        "round(c0, 1)",
        "round(c0, 2)",
        "round(c0, 3)",
        "round(c0, 15)",
        "round(c0, 300)",
        "round(c0, 400)",
        "round(c0, -1)",
        "round(c0, -5)",
        "round(c0, -400)"}) {
    SCOPED_TRACE(expr);
    assertExpressionMatchesCpu(expr, input, rowType);
  }
  const auto manyBlocks = makeRowVector({makeFlatVector<double>(
      200'000,
      [](auto row) { return (row - 100'000) * 1.2345678901; },
      nullEvery(11))});
  for (const auto* expr : {"round(c0)", "round(c0, 2)", "round(c0, -2)"}) {
    SCOPED_TRACE(expr);
    assertExpressionMatchesCpu(expr, manyBlocks, rowType);
  }
}

// Constant projections over a zero-column input are filled to the row count of
// each batch: here the first and third batches, which the filter cuts to 3 and
// 2 rows. The second batch, which the filter empties, never reaches the
// projection.
TEST_F(CudfFilterProjectTest, constantProjectionsOverZeroColumns) {
  const std::vector<RowVectorPtr> batches = {
      makeRowVector({makeFlatVector<int64_t>({1, 2, 3, 4})}),
      makeRowVector({makeFlatVector<int64_t>({0, 1})}),
      makeRowVector({makeFlatVector<int64_t>({5, 0, 6})}),
  };
  const auto constant = [](const TypePtr& type,
                           const Variant& value) -> core::TypedExprPtr {
    return std::make_shared<core::ConstantTypedExpr>(type, value);
  };
  auto plan =
      PlanBuilder()
          .values(batches)
          .filter("c0 > 1")
          .project({})
          .projectExpressions(
              {constant(VARCHAR(), "abc"),
               constant(BIGINT(), int64_t(42)),
               constant(DOUBLE(), 1.5),
               constant(BOOLEAN(), true),
               constant(DATE(), int32_t(20'454)),
               constant(INTERVAL_DAY_TIME(), int64_t(86'400'000)),
               constant(BIGINT(), Variant::null(TypeKind::BIGINT)),
               constant(VARCHAR(), Variant::null(TypeKind::VARCHAR)),
               constant(INTERVAL_DAY_TIME(), Variant::null(TypeKind::BIGINT))})
          .planNode();

  const vector_size_t numRows = 5;
  auto expected = makeRowVector(
      {makeConstant(StringView("abc"), numRows),
       makeConstant<int64_t>(42, numRows),
       makeConstant(1.5, numRows),
       makeConstant(true, numRows),
       makeConstant<int32_t>(20'454, numRows, DATE()),
       makeConstant<int64_t>(86'400'000, numRows, INTERVAL_DAY_TIME()),
       makeNullConstant(TypeKind::BIGINT, numRows),
       makeNullConstant(TypeKind::VARCHAR, numRows),
       BaseVector::createNullConstant(INTERVAL_DAY_TIME(), numRows, pool())});
  // Each Values batch reaches the GPU on its own.
  AssertQueryBuilder(plan)
      .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "1")
      .assertResults(expected);
}


// Patch 98-operators: ARRAY and ROW constants fill to the row count of each
// batch as cudf list and struct scalars, over a zero-column input (the shape
// Presto leaves when a WHERE clause pins the only column to a literal and
// every projection over it folds, ARRAY[ROW(..)] among them: G00018) and
// beside the columns of a non-empty input. Element nulls, a null struct
// field, an empty string element and a NULL ARRAY constant included.
TEST_F(CudfFilterProjectTest, complexConstantProjectionsFill) {
  const std::vector<RowVectorPtr> batches = {
      makeRowVector({makeFlatVector<int64_t>({1, 2, 3, 4})}),
      makeRowVector({makeFlatVector<int64_t>({0, 1})}),
      makeRowVector({makeFlatVector<int64_t>({5, 0, 6})}),
  };
  auto numbers = makeArrayVector<int64_t>({{1, 2, 3}});
  const std::vector<std::vector<std::optional<int64_t>>> withNulls = {
      {7, std::nullopt, 9}};
  auto numbersWithNulls = makeNullableArrayVector<int64_t>(withNulls);
  auto strings = makeArrayVector<std::string>({{"x", "", "yz"}});
  auto row = makeRowVector(
      {"name", "n", "s"},
      {makeFlatVector<std::string>({"kpi"}),
       makeFlatVector<int64_t>({7}),
       makeNullableFlatVector<std::string>({std::nullopt})});
  auto arrayOfRows = makeArrayVector(
      {0},
      makeRowVector(
          {"sensor", "frame"},
          {makeFlatVector<std::string>({"labels-j0-keep", ""}),
           makeFlatVector<int64_t>({10, 20})}));
  auto nullArray = BaseVector::createNullConstant(ARRAY(VARCHAR()), 1, pool());
  const auto constant = [](const VectorPtr& value) -> core::TypedExprPtr {
    return std::make_shared<core::ConstantTypedExpr>(value);
  };

  // Over a zero-column input: the first and third batches reach the
  // projection with 3 and 2 rows.
  auto plan = PlanBuilder()
                  .values(batches)
                  .filter("c0 > 1")
                  .project({})
                  .projectExpressions(
                      {constant(numbers),
                       constant(numbersWithNulls),
                       constant(strings),
                       constant(row),
                       constant(arrayOfRows),
                       constant(nullArray)})
                  .planNode();
  const vector_size_t numRows = 5;
  auto expected = makeRowVector(
      {BaseVector::wrapInConstant(numRows, 0, numbers),
       BaseVector::wrapInConstant(numRows, 0, numbersWithNulls),
       BaseVector::wrapInConstant(numRows, 0, strings),
       BaseVector::wrapInConstant(numRows, 0, row),
       BaseVector::wrapInConstant(numRows, 0, arrayOfRows),
       BaseVector::createNullConstant(ARRAY(VARCHAR()), numRows, pool())});
  AssertQueryBuilder(plan)
      .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "1")
      .assertResults(expected);

  // Beside a column, over a non-empty input; the CPU is the reference.
  auto data = makeRowVector({"c0"}, {makeFlatVector<int64_t>({1, 2, 3})});
  assertPlanMatchesVelox(
      PlanBuilder()
          .values({data})
          .projectExpressions(
              {std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "c0"),
               constant(numbers),
               constant(strings),
               constant(row),
               constant(arrayOfRows),
               constant(nullArray)})
          .planNode());
}

// Patch 98-operators: a batch the filter empties never reaches the fill of a
// ROW constant: cudf refuses a 0-row struct column (make_column_from_scalar),
// so CudfFilterProject ends such a batch before project(). Beside a column
// whose filter rejects every row of the first and third batches, and over a
// zero-column input whose folded filter drops (FALSE) or keeps (TRUE) every
// row, fused with the constant projections.
TEST_F(CudfFilterProjectTest, complexConstantProjectionOverEmptiedBatch) {
  const std::vector<RowVectorPtr> batches = {
      makeRowVector({makeFlatVector<int64_t>({1, 2, 3, 4})}),
      makeRowVector({makeFlatVector<int64_t>({11, 12})}),
      makeRowVector({makeFlatVector<int64_t>({5, 0, 6})}),
  };
  auto row = makeRowVector(
      {"name", "n"},
      {makeFlatVector<std::string>({"kpi"}), makeFlatVector<int64_t>({7})});
  auto numbers = makeArrayVector<int64_t>({{1, 2, 3}});
  const auto constant = [](const VectorPtr& value) -> core::TypedExprPtr {
    return std::make_shared<core::ConstantTypedExpr>(value);
  };

  auto plan = PlanBuilder()
                  .values(batches)
                  .filter("c0 > 10")
                  .projectExpressions(
                      {std::make_shared<core::FieldAccessTypedExpr>(
                           BIGINT(), "c0"),
                       constant(row),
                       constant(numbers)})
                  .planNode();
  auto expected = makeRowVector(
      {makeFlatVector<int64_t>({11, 12}),
       BaseVector::wrapInConstant(2, 0, row),
       BaseVector::wrapInConstant(2, 0, numbers)});
  AssertQueryBuilder(plan)
      .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "1")
      .assertResults(expected);

  auto droppingPlan =
      PlanBuilder()
          .values(batches)
          .project({})
          .filter("1 > 2")
          .projectExpressions({constant(row), constant(numbers)})
          .planNode();
  AssertQueryBuilder(droppingPlan)
      .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "1")
      .assertEmptyResults();

  auto keepingPlan =
      PlanBuilder()
          .values(batches)
          .project({})
          .filter("1 < 2")
          .projectExpressions({constant(row), constant(numbers)})
          .planNode();
  const vector_size_t numRows = 9;
  AssertQueryBuilder(keepingPlan)
      .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "1")
      .assertResults(makeRowVector(
          {BaseVector::wrapInConstant(numRows, 0, row),
           BaseVector::wrapInConstant(numRows, 0, numbers)}));
}

// Patch 98-operators: a filter over a zero-column input folds to a constant
// that keeps or drops every row of a batch: TRUE keeps the 5 rows the first
// filter leaves, FALSE and NULL drop them. Fused with a constant projection
// and on its own (this fixture allows no CPU fallback).
TEST_F(CudfFilterProjectTest, zeroColumnConstantFilterKeepsOrDropsRows) {
  const std::vector<RowVectorPtr> batches = {
      makeRowVector({makeFlatVector<int64_t>({1, 2, 3, 4})}),
      makeRowVector({makeFlatVector<int64_t>({0, 1})}),
      makeRowVector({makeFlatVector<int64_t>({5, 0, 6})}),
  };
  const std::vector<std::pair<std::string, int64_t>> filters = {
      {"1 < 2", 5},
      {"1 > 2", 0},
      {"cast(null as boolean)", 0},
      {"length('abc') = 3 AND NOT false", 5},
  };
  for (const auto& [filter, rows] : filters) {
    SCOPED_TRACE(filter);
    auto expected = makeRowVector({makeFlatVector<int64_t>({rows})});
    auto fusedPlan = PlanBuilder()
                         .values(batches)
                         .filter("c0 > 1")
                         .project({})
                         .filter(filter)
                         .project({"'x' AS s"})
                         .singleAggregation({}, {"count(s)"})
                         .planNode();
    AssertQueryBuilder(fusedPlan)
        .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "1")
        .assertResults(expected);

    auto filterOnlyPlan = PlanBuilder()
                              .values(batches)
                              .filter("c0 > 1")
                              .project({})
                              .filter(filter)
                              .singleAggregation({}, {"count(1)"})
                              .planNode();
    AssertQueryBuilder(filterOnlyPlan)
        .config(cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "1")
        .assertResults(expected);
  }
}

// Patch 98-operators: a Values node with a TIMESTAMP WITH TIME ZONE column
// runs on the GPU as CudfValues (the column is held as its packed INT64,
// patch 65, and typed back by CudfToVelox), beside DATE, DECIMAL, ARRAY and
// ROW columns; the zone keys survive bit for bit.
TEST_F(CudfFilterProjectTest, valuesWithTimestampWithTimeZoneRunOnGpu) {
  auto zoned = makeNullableFlatVector<int64_t>(
      {pack(0, 0),
       pack(1'700'000'000'123, tz::getTimeZoneID("America/New_York")),
       std::nullopt,
       pack(-1, tz::getTimeZoneID("+05:30"))},
      TIMESTAMP_WITH_TIME_ZONE());
  auto dates = makeNullableFlatVector<int32_t>(
      {20'454, std::nullopt, 0, -1}, DATE());
  auto decimals = makeNullableFlatVector<int64_t>(
      {12345, -1, std::nullopt, 0}, DECIMAL(10, 2));
  auto arrays = makeArrayVector<std::string>({{"x", ""}, {}, {"z"}, {"a", "b"}});
  auto rows = makeRowVector(
      {"k", "v"},
      {makeFlatVector<std::string>({"a", "", "c", "d"}),
       makeNullableFlatVector<int64_t>({1, std::nullopt, 3, 4})});
  auto data = makeRowVector(
      {"zoned", "d", "dec", "arr", "r"}, {zoned, dates, decimals, arrays, rows});
  core::PlanNodeId valuesId;
  auto plan = PlanBuilder()
                  .values({data})
                  .capturePlanNodeId(valuesId)
                  .project({"zoned", "d", "dec", "cardinality(arr) AS n", "r"})
                  .planNode();
  std::shared_ptr<Task> task;
  auto result = AssertQueryBuilder(plan).copyResults(pool(), task);
  auto expected = makeRowVector(
      {"zoned", "d", "dec", "n", "r"},
      {zoned, dates, decimals, makeFlatVector<int64_t>({2, 0, 1, 2}), rows});
  facebook::velox::test::assertEqualVectors(expected, result);
  assertPackedValuesEqual(zoned, result->childAt(0));
  bool cudfValuesRan = false;
  for (const auto& pipeline : task->taskStats().pipelineStats) {
    for (const auto& operatorStats : pipeline.operatorStats) {
      if (operatorStats.planNodeId == valuesId) {
        EXPECT_EQ(operatorStats.operatorType, "CudfValues");
        cudfValuesRan = true;
      }
    }
  }
  EXPECT_TRUE(cudfValuesRan);
}


// Patch 72: CAST(ROW(a, b, c) AS ROW(x VARCHAR, y VARCHAR, n BIGINT)) and the
// dereferences of its fields run on the GPU, as a struct column and as the
// fields themselves (this fixture allows no CPU fallback).
TEST_F(CudfFilterProjectTest, rowConstructorCastAndDereferencesRunOnGpu) {
  auto data = makeRowVector(
      {"c0", "c1", "c2"},
      {makeFlatVector<StringView>({"kpi", "ingest", "kpi", "stats"}),
       makeFlatVector<StringView>({"a@x", "b@x", "c@x", "d@x"}),
       makeFlatVector<int32_t>({1, 2, 3, 4})});
  auto c0 = std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
  auto c1 = std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c1");
  auto c2 = std::make_shared<core::FieldAccessTypedExpr>(INTEGER(), "c2");
  auto rowConstructor = std::make_shared<core::CallTypedExpr>(
      ROW({VARCHAR(), VARCHAR(), INTEGER()}),
      std::vector<core::TypedExprPtr>{
          c0, std::make_shared<core::CastTypedExpr>(VARCHAR(), c1, false), c2},
      "row_constructor");
  const auto rowType =
      ROW({"triage_status", "assignee", "n"}, {VARCHAR(), VARCHAR(), BIGINT()});
  auto cast =
      std::make_shared<core::CastTypedExpr>(rowType, rowConstructor, false);
  auto field0 = std::make_shared<core::DereferenceTypedExpr>(VARCHAR(), cast, 0);
  auto field2 = std::make_shared<core::DereferenceTypedExpr>(BIGINT(), cast, 2);
  auto isKpi = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(),
      std::vector<core::TypedExprPtr>{
          field0,
          std::make_shared<core::ConstantTypedExpr>(VARCHAR(), variant("kpi"))},
      "eq");

  assertPlanMatchesVelox(PlanBuilder()
                             .values({data})
                             .projectExpressions({field0, field2, isKpi, cast})
                             .planNode());
  // The fields as a filter.
  assertPlanMatchesVelox(PlanBuilder()
                             .values({data})
                             .projectExpressions({isKpi, field2, c1})
                             .filter("p0")
                             .planNode());
}

// Patch 72: a constant projection of any type with a cuDF scalar is filled to
// the batch's row count over any input; a TIMESTAMP constant (the AST declines
// the type) kept 10 sampled telemetry queries on the CPU.
TEST_F(CudfFilterProjectTest, constantProjectionsOverColumns) {
  auto data = makeRowVector(
      {"c0"}, {makeFlatVector<int64_t>({1, 2, 3, 4, 5})});
  assertProjectMatchesVelox(
      {data},
      {"c0",
       "timestamp '2023-10-24 18:54:37' AS ts",
       "cast('2023-10-24 18:54:37.250' as timestamp) AS ts2",
       "123 AS n",
       "'partition' AS s",
       "1.5 AS d",
       "true AS b",
       "cast(null as bigint) AS nothing"});
}


// Patch 73: the token-membership idiom of the telemetry queries runs on the
// GPU as contains_trimmed_token(): entries split at the separator and
// stripped, empty ones left out; NULL for a NULL string or value.
// Patch 82: split_part with a constant delimiter and index runs on the GPU
// with Presto's semantics (1-based field, NULL past the last field, empty
// fields kept, the empty string's first field empty).
TEST_F(CudfFilterProjectTest, splitPartRunsOnGpu) {
  auto data = makeRowVector(
      {"c0"},
      {makeNullableFlatVector<StringView>(
          {"alpha_beta_gamma",
           "a__b",
           "_lead",
           "trail_",
           "",
           std::nullopt,
           "nodelim",
           "x/y/z",
           "k:v",
           "a.b.c.d"})});
  assertProjectMatchesVelox(
      {data},
      {"split_part(c0, '_', 1)",
       "split_part(c0, '_', 2)",
       "split_part(c0, '_', 3)",
       "split_part(c0, '_', 7)",
       "split_part(c0, '/', 2)",
       "split_part(c0, ':', 2)",
       "split_part(c0, '.', 3)",
       "coalesce(split_part(c0, '/', 2), '')"});
}

// Patch 83: a CASE with several WHEN branches is rewritten for the GPU as
// nested single-branch switches, so first-match-wins and the null-condition
// rule come from the existing SwitchFunction and its branch masking.
TEST_F(CudfFilterProjectTest, multiBranchCaseRunsOnGpu) {
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeNullableFlatVector<int64_t>({1, 2, 3, 7, std::nullopt, 12, 5, 0}),
       makeNullableFlatVector<StringView>(
           {"motorway",
            "trunk",
            "urban",
            std::nullopt,
            "residential",
            "other",
            "trunk ",
            ""})});
  // Heterogeneous conditions, so the parser keeps the searched form.
  assertProjectMatchesVelox(
      {data},
      {"CASE WHEN c0 = 1 THEN 'one' WHEN c0 > 5 THEN 'big' WHEN c0 < 3 "
       "THEN 'small' ELSE 'other' END",
       "CASE WHEN c0 = 1 THEN 'one' WHEN c0 > 5 THEN 'big' WHEN c0 < 3 "
       "THEN 'small' END",
       "CASE WHEN c1 = 'motorway' THEN 1 WHEN c1 LIKE 'trunk%' THEN 2 "
       "WHEN c1 = 'urban' OR c1 = 'residential' THEN 3 ELSE 0 END",
       "CASE WHEN c0 > 10 THEN c0 * 2 WHEN c0 > 2 THEN c0 + 100 "
       "WHEN c1 = '' THEN -1 END"});
}

// Patch 89: a CASE whose ELSE casts a number to VARCHAR, compared with a
// string (telemetry G02644/G02678/G04052: "An AST expression was provided
// non-matching operand types" from cudf's expression parser). presto_cpp makes
// switch(eq(operand, INTEGER key), value, ..., cast(x AS VARCHAR)) of the SQL
// simple CASE; this parser makes if(...) of one branch and switch(...) of
// branches with different conditions (its own simple form case(x, k, v, ...)
// is not a GPU expression and is not tested).
TEST_F(CudfFilterProjectTest, caseWithStringCastElseRunsOnGpu) {
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeNullableFlatVector<int64_t>({0, 1, 2, 3, 4, std::nullopt, 7, 1}),
       makeNullableFlatVector<StringView>(
           {"a", "b", std::nullopt, "2", "x", "a", "8", "1"})});
  // One branch: if(eq(try_cast(...), 1), 'a', cast(... AS VARCHAR)).
  assertProjectMatchesVelox(
      {data},
      {"CASE WHEN TRY_CAST(c0 + 1 AS INTEGER) = CAST(1 AS INTEGER) THEN 'a' "
       "ELSE CAST(c0 + 1 AS VARCHAR) END",
       "CASE WHEN TRY_CAST(c0 + 1 AS INTEGER) = CAST(1 AS INTEGER) THEN 'a' "
       "ELSE CAST(c0 + 1 AS VARCHAR) END = 'a'"});
  // Several branches with different conditions: nested switches.
  assertProjectMatchesVelox(
      {data},
      {"CASE WHEN TRY_CAST(c0 + 1 AS INTEGER) = CAST(1 AS INTEGER) THEN 'a' "
       "WHEN TRY_CAST(c0 + 2 AS INTEGER) = CAST(2 AS INTEGER) THEN 'b' "
       "WHEN c1 = 'x' THEN 'c' "
       "ELSE CAST(c0 + 1 AS VARCHAR) END = 'a'",
       "CASE WHEN TRY_CAST(c0 + 1 AS INTEGER) = CAST(1 AS INTEGER) THEN 'a' "
       "WHEN TRY_CAST(c0 + 2 AS INTEGER) = CAST(2 AS INTEGER) THEN 'b' "
       "ELSE CAST(c0 + 1 AS VARCHAR) END = c1"});
}

// Patch 91: a conjunct's error on rows another conjunct rejects is masked, as
// Velox's ConjunctExpr does (telemetry G01595: a predicate pushed into
// UNNEST(SPLIT('', ',')) WHERE TRIM(value) <> '' evaluated from_base('')).
TEST_F(CudfFilterProjectTest, conjunctErrorsAreMaskedLikeVelox) {
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeNullableFlatVector<StringView>(
           {"ff", "", "1a", std::nullopt, " ", "zz", "7"}),
       makeFlatVector<int64_t>({1, 2, 3, 4, 5, 6, 7})});
  // from_base fails on '', ' ' and 'zz'; TRIM(c0) <> '' rejects '' and ' ',
  // c1 <> 6 rejects 'zz': every failing row is rejected by another conjunct.
  auto plan = PlanBuilder()
                  .values({data})
                  .filter("TRIM(c0) <> '' AND c1 <> 6 AND FROM_BASE(c0, 16) > 0")
                  .project({"c0", "c1"})
                  .planNode();
  assertPlanMatchesVelox(plan);
  // The conjunct order does not matter.
  plan = PlanBuilder()
             .values({data})
             .filter("FROM_BASE(c0, 16) > 0 AND c1 <> 6 AND TRIM(c0) <> ''")
             .project({"c1"})
             .planNode();
  assertPlanMatchesVelox(plan);
  // An error on a row every other conjunct keeps still surfaces.
  plan = PlanBuilder()
             .values({data})
             .filter("c1 <> 6 AND FROM_BASE(c0, 16) > 0")
             .project({"c1"})
             .planNode();
  EXPECT_THROW(runPlan(plan), VeloxUserError);
}

// Patch 126: a conjunct whose error is raised from the host during its
// evaluation (CastFunction's CAST from VARCHAR reports a string that spells
// no value after a reduction over the rows, not through a device flag) is
// deferred by the conjunct-by-conjunct retry like a flagged one, whatever its
// position: ahead of the conjunct that drops the failing row it raises
// nothing, as Velox's AND settles the row; on a row every other conjunct
// keeps its error fails the query. The cuDF Hive data source's post-read and
// filter-first filters share this class.
TEST_F(CudfFilterProjectTest, conjunctCastErrorRaisedFromHostIsMasked) {
  const auto makeData = [&](const std::vector<int64_t>& c1) {
    return makeRowVector(
        {"c0", "c1"},
        {makeFlatVector<StringView>({"3", "x", "7"}),
         makeFlatVector<int64_t>(c1)});
  };
  // c1 <> 6 drops the 'x' row: {"3", "7"} on both sides and no error, with
  // the cast first in the AND.
  auto plan = PlanBuilder()
                  .values({makeData({1, 6, 7})})
                  .filter("cast(c0 as bigint) > 1 and c1 <> 6")
                  .project({"c0", "c1"})
                  .planNode();
  assertPlanMatchesVelox(plan);
  // c1 <> 6 keeps the 'x' row: the cast's error surfaces.
  plan = PlanBuilder()
             .values({makeData({1, 5, 7})})
             .filter("cast(c0 as bigint) > 1 and c1 <> 6")
             .project({"c0", "c1"})
             .planNode();
  EXPECT_THROW(runPlan(plan), VeloxUserError);
}

// Patch 90: IN over non-constant elements runs on the GPU as a chain of
// equalities (telemetry G03851: job_id IN (base_id, change_id) failed the
// AST's constant-list check at run time). This parser refuses a non-constant
// IN list, so the expression is built by hand: in(c0, array_constructor(c1,
// c2)), the shape the Presto plan converter makes.
TEST_F(CudfFilterProjectTest, inListOfColumnsRunsOnGpu) {
  auto data = makeRowVector(
      {"c0", "c1", "c2"},
      {makeNullableFlatVector<int64_t>({1, 2, std::nullopt, 4, 5, 6, 7}),
       makeNullableFlatVector<int64_t>({1, 3, 3, std::nullopt, 5, 0, 7}),
       makeNullableFlatVector<int64_t>({9, 2, 3, 4, std::nullopt, 6, 1})});
  auto field = [](const std::string& name) -> core::TypedExprPtr {
    return std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), name);
  };
  core::TypedExprPtr inExpr = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(),
      std::vector<core::TypedExprPtr>{
          field("c0"),
          std::make_shared<core::CallTypedExpr>(
              ARRAY(BIGINT()),
              std::vector<core::TypedExprPtr>{field("c1"), field("c2")},
              "array_constructor")},
      "in");
  const auto simplified = cudf_velox::simplifyForCudf(inExpr);
  EXPECT_EQ(
      simplified->toString(),
      "or(eq(\"c0\",\"c1\"),eq(\"c0\",\"c2\"))");
  createDuckDbTable({data});
  auto values = PlanBuilder().values({data}).planNode();
  auto plan = std::make_shared<core::ProjectNode>(
      "p",
      std::vector<std::string>{"p0"},
      std::vector<core::TypedExprPtr>{inExpr},
      values);
  assertQuery(plan, "SELECT c0 = c1 OR c0 = c2 FROM tmp");
}

// Patch 84: ARRAY[...] over columns and contains(array, value) run on the GPU
// with Presto's null semantics; coalesce over a constructor folds away.
TEST_F(CudfFilterProjectTest, arrayConstructorAndContainsRunOnGpu) {
  auto data = makeRowVector(
      {"c0", "c1", "c2", "c3"},
      {makeNullableFlatVector<StringView>(
           {"mlops", "infra", std::nullopt, "data", "x", ""}),
       makeNullableFlatVector<StringView>(
           {"alpha", std::nullopt, "mlops", "data", "y", "z"}),
       makeNullableFlatVector<StringView>(
           {"mlops", "infra", "k", "data", std::nullopt, "q"}),
       makeNullableFlatVector<int64_t>({1, 2, std::nullopt, 4, 5, 6})});
  assertProjectMatchesVelox(
      {data},
      {"ARRAY[c0, c1, c2]",
       "ARRAY[c3, 7, c3 * 2]",
       "cardinality(ARRAY[c0, 'x', c1])",
       "contains(ARRAY[c0, c1, c2], 'mlops')",
       "contains(ARRAY[c0, c1], c2)",
       "contains(ARRAY[c3, 7], 7)",
       "contains(ARRAY[c0, c1], c2) AND c3 > 1",
       // A constant array literal needs a pool in this fixture's parser, so
       // the fallback arm is another constructor over a column.
       "coalesce(ARRAY[c0, c1], ARRAY[c2])",
       "contains(coalesce(ARRAY[c0, c1, c2], ARRAY[c2]), 'infra')"});
  // The coalesce over a constructor is dropped on the parsed tree.
  auto untyped = parse::DuckSqlExpressionsParser(parse::ParseOptions{})
                     .parseExpr("coalesce(ARRAY[c0, c1], ARRAY[c2])");
  auto typed =
      core::Expressions::inferTypes(untyped, asRowType(data->type()), pool());
  const auto simplified = cudf_velox::simplifyForCudf(typed);
  EXPECT_EQ(simplified->toString().find("coalesce"), std::string::npos)
      << simplified->toString();
}

// Patch 129: arrays_overlap(ARRAY[e1, .., en], constant array) runs on the GPU
// as an OR of per-element IN lists over the distinct constants
// (simplifyForCudf), in both operand orders, with Presto's three-valued
// result: true at a match whatever the other elements hold, NULL for no match
// beside a NULL element, false otherwise. Over ARRAY[c0, c1, c2] against
// ARRAY['mlops', 'alpamayo'] the rows below give, in order, true (c0 =
// mlops), NULL (infra, NULL, infra), true (NULL, mlops, k: the match wins over
// the NULL), false (data three times), NULL (x, y, NULL), false ('', z, q)
// and NULL (every element NULL). A constant array with a NULL element, a
// floating-point element type, cudf.set_membership_rewrites_enabled=false and
// a term count above cudf.set_membership_rewrite_max_terms keep the node,
// which has no GPU evaluator, and the plan is refused under
// allowCpuFallback=false.
TEST_F(CudfFilterProjectTest, arraysOverlapOfConstructorRunsOnGpu) {
  auto data = makeRowVector(
      {"c0", "c1", "c2", "c3", "c4"},
      {makeNullableFlatVector<StringView>(
           {"mlops", "infra", std::nullopt, "data", "x", "", std::nullopt}),
       makeNullableFlatVector<StringView>(
           {"alpha", std::nullopt, "mlops", "data", "y", "z", std::nullopt}),
       makeNullableFlatVector<StringView>(
           {"mlops", "infra", "k", "data", std::nullopt, "q", std::nullopt}),
       makeNullableFlatVector<int64_t>(
           {1, 2, std::nullopt, 4, 5, 6, std::nullopt}),
       makeNullableFlatVector<double>(
           {1.5, 2.5, std::nullopt, 1.5, 0.0, 3.5, std::nullopt})});
  const std::string overlapThree =
      "arrays_overlap(ARRAY[c0, c1, c2], ARRAY['mlops', 'alpamayo'])";
  // The stated vector, against the GPU alone: the comparison with the CPU
  // below would pass a mistake both sides share.
  auto plan =
      PlanBuilder(pool()).values({data}).project({overlapThree}).planNode();
  facebook::velox::test::assertEqualVectors(
      makeNullableFlatVector<bool>(
          {true,
           std::nullopt,
           true,
           false,
           std::nullopt,
           false,
           std::nullopt}),
      runPlan(plan)->childAt(0));
  assertProjectMatchesVelox(
      {data},
      {overlapThree,
       // The mirror order with a duplicate constant: the CPU swaps a constant
       // left side, the rewrite de-duplicates the list.
       "arrays_overlap(ARRAY['mlops', 'mlops'], ARRAY[c0])",
       "arrays_overlap(ARRAY[c0], ARRAY['x'])",
       "arrays_overlap(ARRAY[c3, 7], ARRAY[7, 8])",
       "arrays_overlap(ARRAY[c3, c3 + 1], ARRAY[2, 5])",
       "arrays_overlap(ARRAY[c0, c1], ARRAY['mlops']) AND c3 > 1",
       "arrays_overlap(ARRAY[c0, c1], ARRAY['mlops']) OR c3 > 5"});
  // Two rewritten conjuncts in one filter (the G04597 shape): the mlops and
  // data rows pass, the (NULL, mlops, k) row is NULL AND true and is dropped.
  // The parser needs a pool for the array literals.
  assertPlanMatchesVelox(
      PlanBuilder(pool())
          .values({data})
          .filter(
              "arrays_overlap(ARRAY[c0], ARRAY['mlops', 'data']) AND "
              "arrays_overlap(ARRAY[c1, c2], ARRAY['alpha', 'data', 'k'])")
          .project({"c0", "c3"})
          .planNode());

  // The rewritten shapes, on the parsed tree: an OR of INs, one IN for one
  // element; a declined shape keeps arrays_overlap.
  const auto rowType = asRowType(data->type());
  const auto simplifiedSql = [&](const std::string& sql) {
    auto untyped =
        parse::DuckSqlExpressionsParser(parse::ParseOptions{}).parseExpr(sql);
    auto typed = core::Expressions::inferTypes(untyped, rowType, pool());
    return cudf_velox::simplifyForCudf(typed)->toString();
  };
  {
    const auto simplified = simplifiedSql(overlapThree);
    EXPECT_EQ(simplified.find("arrays_overlap"), std::string::npos)
        << simplified;
    EXPECT_EQ(simplified.rfind("or(", 0), 0) << simplified;
    EXPECT_NE(simplified.find("in(ROW[\"c2\"]"), std::string::npos)
        << simplified;
  }
  EXPECT_EQ(
      simplifiedSql("arrays_overlap(ARRAY['mlops', 'mlops'], ARRAY[c0])")
          .rfind("in(ROW[\"c0\"]", 0),
      0);
  for (const auto* sql :
       {"arrays_overlap(ARRAY[c0, c1], ARRAY['x', CAST(NULL AS VARCHAR)])",
        "arrays_overlap(ARRAY[c4, 1.5], ARRAY[1.5])"}) {
    SCOPED_TRACE(sql);
    EXPECT_EQ(simplifiedSql(sql).rfind("arrays_overlap(", 0), 0)
        << simplifiedSql(sql);
    auto declined =
        PlanBuilder(pool()).values({data}).project({sql}).planNode();
    VELOX_ASSERT_THROW(
        runPlan(declined), "Replacement with cuDF operator failed");
  }

  // The switch off keeps every shape; the term cap at 1 declines the six
  // terms of the three-element form and admits the one-term form.
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto savedEnabled = config.setMembershipRewritesEnabled;
  const auto savedMaxTerms = config.setMembershipRewriteMaxTerms;
  SCOPE_EXIT {
    config.setMembershipRewritesEnabled = savedEnabled;
    config.setMembershipRewriteMaxTerms = savedMaxTerms;
  };
  config.setMembershipRewritesEnabled = false;
  EXPECT_EQ(simplifiedSql(overlapThree).rfind("arrays_overlap(", 0), 0);
  VELOX_ASSERT_THROW(runPlan(plan), "Replacement with cuDF operator failed");
  config.setMembershipRewritesEnabled = true;
  config.setMembershipRewriteMaxTerms = 1;
  EXPECT_EQ(simplifiedSql(overlapThree).rfind("arrays_overlap(", 0), 0);
  VELOX_ASSERT_THROW(runPlan(plan), "Replacement with cuDF operator failed");
  assertProjectMatchesVelox({data}, {"arrays_overlap(ARRAY[c0], ARRAY['x'])"});
}

// Patch 129: IN over a row_constructor and a constant list of rows runs on the
// GPU as an OR over the distinct rows of the AND over the field equalities
// (simplifyForCudf), with the CPU's three-valued result: true on a match,
// NULL when a NULL field leaves some row undecided (every other field of that
// row agrees), false when every row differs on a non-NULL field. The one-row
// list Presto plans as eq(row_constructor(..), ROW(..)) is the AND alone, in
// either order; a list whose second field is an expression (the telemetry's
// element_at over a constant array, a lower) is grouped by that field's
// distinct constants, with an IN over the other field per group; the
// telemetry's (gcid, vid) shape names one column in both fields with
// duplicate rows. The list arrives as a constant ARRAY(ROW) vector: flat,
// with a dictionary-wrapped elements vector and with a constant-wrapped
// field. The parser cannot spell an IN list of rows, so the trees are built
// by hand. A constant row with a NULL field, a NULL list,
// cudf.set_membership_rewrites_enabled=false and a term cap below the list's
// terms keep the node, whose only GPU form takes a scalar left side, and the
// plan is refused under allowCpuFallback=false.
TEST_F(CudfFilterProjectTest, rowConstructorInRunsOnGpu) {
  auto data = makeRowVector(
      {"c0", "c1", "c2"},
      {makeNullableFlatVector<StringView>(
           {"mlops",
            "data",
            "x",
            std::nullopt,
            std::nullopt,
            "data",
            std::nullopt,
            "data",
            "x"}),
       makeNullableFlatVector<StringView>(
           {"alpha",
            "data",
            "z",
            "alpha",
            "zz",
            std::nullopt,
            std::nullopt,
            "alpha",
            "Y"}),
       makeNullableFlatVector<int64_t>(
           {1, 2, 1, 1, 2, std::nullopt, 1, 2, 3})});
  const auto pairType = ROW({"c0", "c1"}, {VARCHAR(), VARCHAR()});
  const auto c0 = std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
  const auto c1 = std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c1");
  const auto rowConstructor =
      [&](const core::TypedExprPtr& first,
          const core::TypedExprPtr& second) -> core::TypedExprPtr {
    return std::make_shared<core::CallTypedExpr>(
        pairType,
        std::vector<core::TypedExprPtr>{first, second},
        "row_constructor");
  };
  using Strings = std::vector<std::optional<StringView>>;
  const auto rows = [&](const Strings& firsts, const Strings& seconds) {
    return makeRowVector(
        {"c0", "c1"},
        {makeNullableFlatVector<StringView>(firsts),
         makeNullableFlatVector<StringView>(seconds)});
  };
  // The list as the planner folds it: a constant ARRAY(ROW) vector.
  const auto constantList =
      [&](const VectorPtr& rowsVector) -> core::TypedExprPtr {
    return std::make_shared<core::ConstantTypedExpr>(
        BaseVector::wrapInConstant(1, 0, makeArrayVector({0}, rowsVector)));
  };
  const auto call = [](const std::string& name,
                       const core::TypedExprPtr& left,
                       const core::TypedExprPtr& right) -> core::TypedExprPtr {
    return std::make_shared<core::CallTypedExpr>(
        BOOLEAN(), std::vector<core::TypedExprPtr>{left, right}, name);
  };
  // Projects 'expr' over 'data': the GPU rows equal 'expected', then the
  // CPU's.
  const auto assertRows =
      [&](const core::TypedExprPtr& expr,
          const std::vector<std::optional<bool>>& expected) {
    SCOPED_TRACE(expr->toString());
    auto plan = std::make_shared<core::ProjectNode>(
        "p",
        std::vector<std::string>{"p0"},
        std::vector<core::TypedExprPtr>{expr},
        PlanBuilder().values({data}).planNode());
    facebook::velox::test::assertEqualVectors(
        makeNullableFlatVector<bool>(expected), runPlan(plan)->childAt(0));
    assertPlanMatchesVelox(plan);
  };
  const auto simplified = [](const core::TypedExprPtr& expr) {
    return cudf_velox::simplifyForCudf(expr)->toString();
  };

  // The plain form over the distinct rows (mlops, alpha), (data, data) and
  // (x, y), the NULL cases of the design's table 4.2 among the rows: (NULL,
  // alpha) is undecided against the first row, (NULL, zz) differs from every
  // row on c1, (data, NULL) is undecided against the second row, (NULL, NULL)
  // against every row; (x, z), (data, alpha) and (x, Y) differ on a field of
  // every row.
  const auto plainIn = call(
      "in",
      rowConstructor(c0, c1),
      constantList(rows({"mlops", "data", "x"}, {"alpha", "data", "y"})));
  // An OR (left-deep over the three rows) of ANDs of equalities, no IN
  // and no row_constructor left.
  {
    const auto text = simplified(plainIn);
    EXPECT_EQ(text.rfind("or(", 0), 0) << text;
    EXPECT_NE(text.find("and(eq("), std::string::npos) << text;
    EXPECT_EQ(text.find("in("), std::string::npos) << text;
    EXPECT_EQ(text.find("row_constructor"), std::string::npos) << text;
  }
  const std::vector<std::optional<bool>> plainExpected{
      true,
      true,
      false,
      std::nullopt,
      false,
      std::nullopt,
      std::nullopt,
      false,
      false};
  assertRows(plainIn, plainExpected);
  // The same rows behind a dictionary-wrapped elements vector (a permutation
  // of a base in another order), which the reader decodes.
  assertRows(
      call(
          "in",
          rowConstructor(c0, c1),
          constantList(BaseVector::wrapInDictionary(
              nullptr,
              makeIndices({1, 2, 0}),
              3,
              rows({"x", "mlops", "data"}, {"y", "alpha", "data"})))),
      plainExpected);
  // One constant-wrapped field: the rows (mlops, alpha), (data, alpha) and
  // (x, alpha), the same list flat beside it.
  const std::vector<std::optional<bool>> sharedFieldExpected{
      true,
      false,
      false,
      std::nullopt,
      false,
      std::nullopt,
      std::nullopt,
      true,
      false};
  assertRows(
      call(
          "in",
          rowConstructor(c0, c1),
          constantList(makeRowVector(
              {"c0", "c1"},
              {makeFlatVector<StringView>({"mlops", "data", "x"}),
               makeConstant(StringView("alpha"), 3)}))),
      sharedFieldExpected);
  assertRows(
      call(
          "in",
          rowConstructor(c0, c1),
          constantList(
              rows({"mlops", "data", "x"}, {"alpha", "alpha", "alpha"}))),
      sharedFieldExpected);

  // The grouped form, the telemetry's shape: the second field is
  // element_at(ARRAY['alpha', 'beta'], c2), an expression whose rows share
  // constants, so the lookup is tested once per distinct constant and c0 with
  // an IN per group. The index 3 is out of range and NULL, as the NULL index
  // is: (x, NULL) and (data, NULL) are undecided against the row that holds
  // their c0.
  const auto lookup = std::make_shared<core::CallTypedExpr>(
      VARCHAR(),
      std::vector<core::TypedExprPtr>{
          std::make_shared<core::ConstantTypedExpr>(BaseVector::wrapInConstant(
              1, 0, makeArrayVector<std::string>({{"alpha", "beta"}}))),
          std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "c2")},
      "element_at");
  const auto groupedIn = call(
      "in",
      rowConstructor(c0, lookup),
      constantList(rows({"mlops", "data", "x"}, {"alpha", "alpha", "beta"})));
  EXPECT_EQ(simplified(groupedIn).rfind("or(and(eq(", 0), 0)
      << simplified(groupedIn);
  EXPECT_NE(simplified(groupedIn).find("in("), std::string::npos)
      << simplified(groupedIn);
  assertRows(
      groupedIn,
      {true,
       false,
       false,
       std::nullopt,
       std::nullopt,
       std::nullopt,
       std::nullopt,
       false,
       std::nullopt});
  // The same over lower(c1): (x, Y) matches through the lower.
  const auto loweredIn = call(
      "in",
      rowConstructor(
          c0,
          std::make_shared<core::CallTypedExpr>(
              VARCHAR(), std::vector<core::TypedExprPtr>{c1}, "lower")),
      constantList(rows({"mlops", "data", "x"}, {"alpha", "alpha", "y"})));
  EXPECT_EQ(simplified(loweredIn).rfind("or(and(eq(", 0), 0)
      << simplified(loweredIn);
  EXPECT_NE(simplified(loweredIn).find("in("), std::string::npos)
      << simplified(loweredIn);
  assertRows(
      loweredIn,
      {true,
       false,
       false,
       std::nullopt,
       false,
       std::nullopt,
       std::nullopt,
       true,
       true});

  // The one-row list, eq(row_constructor(..), ROW(..)) in both orders: (data,
  // data) matches, (data, NULL) and (NULL, NULL) are undecided, a row that
  // differs on a non-NULL field is false, (NULL, alpha) among them.
  const core::TypedExprPtr dataRow = std::make_shared<core::ConstantTypedExpr>(
      BaseVector::wrapInConstant(1, 0, rows({"data"}, {"data"})));
  for (const auto& eqRow :
       {call("eq", rowConstructor(c0, c1), dataRow),
        call("eq", dataRow, rowConstructor(c0, c1))}) {
    EXPECT_EQ(simplified(eqRow).rfind("and(eq(", 0), 0) << simplified(eqRow);
    assertRows(
        eqRow,
        {false,
         true,
         false,
         false,
         false,
         std::nullopt,
         std::nullopt,
         false,
         false});
  }

  // The (gcid, vid) shape: one column in both fields and duplicate rows, which
  // the rewrite de-duplicates to (mlops, mlops), (x, x) and (a, b); a NULL c0
  // is undecided against every row.
  assertRows(
      call(
          "in",
          rowConstructor(c0, c0),
          constantList(rows(
              {"mlops", "x", "mlops", "a"}, {"mlops", "x", "mlops", "b"}))),
      {true,
       false,
       true,
       std::nullopt,
       std::nullopt,
       false,
       std::nullopt,
       false,
       true});

  // Declined shapes keep in(), and the plan is refused.
  const auto expectRefused = [&](const core::TypedExprPtr& expr) {
    SCOPED_TRACE(expr->toString());
    EXPECT_EQ(simplified(expr).rfind("in(", 0), 0) << simplified(expr);
    auto plan = std::make_shared<core::ProjectNode>(
        "p",
        std::vector<std::string>{"p0"},
        std::vector<core::TypedExprPtr>{expr},
        PlanBuilder().values({data}).planNode());
    VELOX_ASSERT_THROW(runPlan(plan), "Replacement with cuDF operator failed");
  };
  expectRefused(call(
      "in",
      rowConstructor(c0, c1),
      constantList(rows({"mlops", "data"}, {"alpha", std::nullopt}))));
  expectRefused(call(
      "in",
      rowConstructor(c0, c1),
      std::make_shared<core::ConstantTypedExpr>(
          ARRAY(pairType), Variant::null(TypeKind::ARRAY))));
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto savedEnabled = config.setMembershipRewritesEnabled;
  const auto savedMaxTerms = config.setMembershipRewriteMaxTerms;
  SCOPE_EXIT {
    config.setMembershipRewritesEnabled = savedEnabled;
    config.setMembershipRewriteMaxTerms = savedMaxTerms;
  };
  config.setMembershipRewritesEnabled = false;
  expectRefused(plainIn);
  config.setMembershipRewritesEnabled = true;
  // Six terms (three rows of two fields) against a cap of one.
  config.setMembershipRewriteMaxTerms = 1;
  expectRefused(plainIn);
}

// Patch 98-lambdas: transform, filter, any_match, all_match and none_match
// over arrays run on the GPU: the lambda body is evaluated over the elements
// of every array of the batch end to end, the captured columns replicated per
// element, and the results are regrouped by the arrays' offsets. NULL arrays,
// empty arrays, NULL elements and empty strings follow Presto's semantics.
TEST_F(CudfFilterProjectTest, lambdaFunctionsRunOnGpu) {
  using Strings = std::vector<std::optional<std::string>>;
  using Numbers = std::vector<std::optional<int64_t>>;
  auto data = makeRowVector(
      {"c0", "c1", "c2", "c3", "c4", "c5"},
      {makeNullableArrayVector<std::string>({
           Strings{"Perception", "Association", std::nullopt, ""},
           Strings{"reactive agents vru", "Perception/Association"},
           Strings{},
           std::nullopt,
           Strings{std::nullopt},
           Strings{"", "x"},
       }),
       makeNullableArrayVector<int64_t>({
           Numbers{1, 2, std::nullopt},
           Numbers{5},
           Numbers{},
           std::nullopt,
           Numbers{std::nullopt},
           Numbers{-1, 0},
       }),
       makeFlatVector<std::string>({"perception", "agents", "x", "y", "p", ""}),
       makeNullableFlatVector<int64_t>({1, 4, 0, 2, std::nullopt, -1}),
       makeNullableFlatVector<std::string>(
           {"a,b, c", "x", std::nullopt, " d , e ", "f,,g", "h"}),
       makeNullableFlatVector<std::string>(
           {"Perception", std::nullopt, "x", "", "y", "x"})});
  // The plan takes a memory pool: the IN list of a body is an array literal.
  assertPlanMatchesVelox(
      PlanBuilder(pool())
          .values({data})
          .project(
              {// transform: the identity, functions of other result types, a
               // captured column, arithmetic, and if and a simple CASE in the
               // body.
               "transform(c0, x -> upper(x))",
               "transform(c0, x -> x)",
               "transform(c0, x -> length(x))",
               "transform(c0, x -> lower(x) = c2)",
               "transform(c1, x -> x * 2 + c3)",
               "transform(c1, x -> x > 1)",
               "transform(c0, x -> if(x = '', 'empty', x))",
               "transform(c0, x -> CASE x WHEN 'Perception' THEN 'P' "
               "WHEN 'Association' THEN 'A' ELSE lower(x) END)",
               // filter: a NULL predicate drops its element.
               "filter(c0, x -> x <> '')",
               "filter(c0, x -> x is not null)",
               "filter(c0, x -> lower(x) like '%perception%')",
               "filter(c0, x -> x in ('Perception', 'Association'))",
               "filter(c1, x -> x > c3)",
               "filter(ARRAY[c2, 'fixed', c5], x -> x is not null)",
               "filter(transform(split(c4, ',', 10), x -> trim(x)), "
               "x -> x <> '')",
               // The matches: no match beside a NULL predicate is NULL; an
               // empty array matches as in Presto, any false, all and none
               // true.
               "any_match(c0, x -> lower(x) like '%perception%')",
               "any_match(c0, x -> x = c5)",
               "any_match(c1, x -> x > 1)",
               "all_match(c1, x -> x > 0)",
               "all_match(c0, x -> x is not null)",
               "none_match(c0, x -> x = '')",
               "none_match(c1, x -> x < c3)",
               "cardinality(filter(c0, x -> x like 'P%')) > 0",
               "coalesce(any_match(c0, x -> x like '%x%'), false)",
               // Nested lambdas: the inner body captures the outer element.
               "filter(c0, x -> any_match(c0, y -> y <> x))",
               "any_match(c0, x -> none_match(c1, n -> n > length(x)))"})
          .planNode());

  // The rewrites reach a lambda body: the simple CASE in it, which the parser
  // gives as case(x, 'a', 'A', 'b', 'B', x), becomes one lookup (Patch 123:
  // lookup_case_self, the ELSE being the subject) and, with the lookup off,
  // single-branch switches of eq(x, value) conditions, nested.
  auto untyped =
      parse::DuckSqlExpressionsParser(parse::ParseOptions{})
          .parseExpr(
              "transform(c0, x -> CASE x WHEN 'a' THEN 'A' WHEN 'b' THEN 'B' "
              "ELSE x END)");
  auto typed =
      core::Expressions::inferTypes(untyped, asRowType(data->type()), pool());
  const auto lambdaBody =
      [](const core::TypedExprPtr& simplified) -> core::TypedExprPtr {
    const auto* lambda =
        simplified->inputs()[1]->asUnchecked<core::LambdaTypedExpr>();
    return lambda->body();
  };
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto original = config.lookupCaseEnabled;
  const auto originalFirstMatch = config.firstMatchCaseEnabled;
  SCOPE_EXIT {
    config.lookupCaseEnabled = original;
    config.firstMatchCaseEnabled = originalFirstMatch;
  };
  config.lookupCaseEnabled = true;
  {
    const auto body = lambdaBody(cudf_velox::simplifyForCudf(typed));
    ASSERT_TRUE(body->isCallKind()) << body->toString();
    EXPECT_EQ(
        body->asUnchecked<core::CallTypedExpr>()->name(),
        config.functionNamePrefix + "lookup_case_self");
    EXPECT_EQ(body->inputs().size(), 5u) << body->toString();
  }
  config.lookupCaseEnabled = false;
  // Patch 124: with the lookup off the switch of eq(x, value) conditions is
  // total and becomes first_match_case; both off give the nested switches.
  {
    const auto body = lambdaBody(cudf_velox::simplifyForCudf(typed));
    ASSERT_TRUE(body->isCallKind()) << body->toString();
    EXPECT_EQ(
        body->asUnchecked<core::CallTypedExpr>()->name(),
        config.functionNamePrefix + "first_match_case");
    EXPECT_EQ(body->inputs().size(), 5u) << body->toString();
  }
  config.firstMatchCaseEnabled = false;
  const auto body = lambdaBody(cudf_velox::simplifyForCudf(typed));
  ASSERT_TRUE(body->isCallKind()) << body->toString();
  EXPECT_EQ(body->asUnchecked<core::CallTypedExpr>()->name(), "switch");
  ASSERT_EQ(body->inputs().size(), 3u) << body->toString();
  const auto& condition = body->inputs()[0];
  ASSERT_TRUE(condition->isCallKind()) << condition->toString();
  EXPECT_EQ(condition->asUnchecked<core::CallTypedExpr>()->name(), "eq");
  const auto& inner = body->inputs()[2];
  ASSERT_TRUE(inner->isCallKind()) << inner->toString();
  EXPECT_EQ(inner->asUnchecked<core::CallTypedExpr>()->name(), "switch");
  EXPECT_EQ(inner->inputs().size(), 3u) << inner->toString();
}

// Patch 98-lambdas: lambdas over ARRAY(ROW(...)): the body dereferences the
// fields of the exploded struct, a NULL element giving NULL fields, and may
// build a ROW of them.
TEST_F(CudfFilterProjectTest, lambdaFunctionsOverRowElementsRunOnGpu) {
  auto names = makeNullableFlatVector<std::string>(
      {"alpha", "bb", std::nullopt, "dddd", "e", "ff", "g"});
  auto numbers =
      makeNullableFlatVector<int64_t>({1, 2, 3, std::nullopt, 5, 6, 7});
  // Element 4 is a NULL row.
  auto elements = makeRowVector(
      {"name", "n"}, {names, numbers}, [](vector_size_t row) {
        return row == 4;
      });
  // The arrays [0, 2), [2, 2) (empty), [2, 5), [5, 5) (NULL) and [5, 7).
  auto arrays = makeArrayVector({0, 2, 2, 5, 5}, elements, {3});
  auto data = makeRowVector(
      {"c0", "c1"},
      {arrays,
       makeNullableFlatVector<int64_t>({10, 20, std::nullopt, 40, 50})});
  assertProjectMatchesVelox(
      {data},
      {"transform(c0, r -> r.name)",
       "transform(c0, r -> r.n)",
       "transform(c0, r -> r.n * 2 + c1)",
       "transform(c0, r -> row_constructor(r.n, upper(r.name)))",
       "filter(c0, r -> r.n > 1)",
       "filter(c0, r -> r.name is not null)",
       "any_match(c0, r -> r.name = 'bb')",
       "all_match(c0, r -> r.n > 0)",
       "none_match(c0, r -> r.name like 'd%')",
       "cardinality(filter(c0, r -> r.n > c1))"});
}

// Patch 98-lambdas: a constant array argument is repeated for the batch, the
// shape of Presto's filter(ARRAY['Perception', ...], e -> any_match(c0, x ->
// ...)), and coalesce(array, ARRAY[]) makes a NULL array the empty one on the
// GPU, under a lambda function or alone.
TEST_F(
    CudfFilterProjectTest,
    lambdaFunctionsOverConstantAndCoalescedArraysRunOnGpu) {
  using Strings = std::vector<std::optional<std::string>>;
  auto data = makeRowVector(
      {"c0"},
      {makeNullableArrayVector<std::string>({
          Strings{"Perception", "Association", std::nullopt, ""},
          Strings{"reactive agents vru", "Perception/Association"},
          Strings{},
          std::nullopt,
          Strings{std::nullopt},
      })});
  const auto field = [](const TypePtr& type,
                        const std::string& name) -> core::TypedExprPtr {
    return std::make_shared<core::FieldAccessTypedExpr>(type, name);
  };
  const auto call = [](const TypePtr& type,
                       const std::string& name,
                       std::vector<core::TypedExprPtr> inputs)
      -> core::TypedExprPtr {
    return std::make_shared<core::CallTypedExpr>(type, std::move(inputs), name);
  };
  const auto text = [](const std::string& value) -> core::TypedExprPtr {
    return std::make_shared<core::ConstantTypedExpr>(VARCHAR(), variant(value));
  };
  const auto lambda = [](const std::string& parameter,
                         core::TypedExprPtr body) -> core::TypedExprPtr {
    return std::make_shared<core::LambdaTypedExpr>(
        ROW({parameter}, {VARCHAR()}), std::move(body));
  };
  const auto constantArray =
      [&](const std::vector<std::vector<std::string>>& values)
      -> core::TypedExprPtr {
    return std::make_shared<core::ConstantTypedExpr>(BaseVector::wrapInConstant(
        1, 0, makeArrayVector<std::string>(values)));
  };
  const auto names = field(ARRAY(VARCHAR()), "c0");

  // filter(ARRAY['Perception', 'agents', 'missing'],
  //        e -> any_match(c0, x -> lower(x) like '%' || lower(e) || '%'))
  auto pattern = call(
      VARCHAR(),
      "concat",
      {text("%"),
       call(VARCHAR(), "lower", {field(VARCHAR(), "e")}),
       text("%")});
  auto configured = call(
      ARRAY(VARCHAR()),
      "filter",
      {constantArray({{"Perception", "agents", "missing"}}),
       lambda(
           "e",
           call(
               BOOLEAN(),
               "any_match",
               {names,
                lambda(
                    "x",
                    call(
                        BOOLEAN(),
                        "like",
                        {call(VARCHAR(), "lower", {field(VARCHAR(), "x")}),
                         pattern}))}))});

  // coalesce(c0, ARRAY[]) under any_match, transform and cardinality.
  auto arrayOrEmpty = call(
      ARRAY(VARCHAR()),
      "coalesce",
      {names, constantArray({std::vector<std::string>{}})});
  auto anyOrEmpty = call(
      BOOLEAN(),
      "any_match",
      {arrayOrEmpty,
       lambda(
           "x",
           call(
               BOOLEAN(),
               "like",
               {field(VARCHAR(), "x"), text("%Perception%")}))});
  auto upperOrEmpty = call(
      ARRAY(VARCHAR()),
      "transform",
      {arrayOrEmpty,
       lambda("x", call(VARCHAR(), "upper", {field(VARCHAR(), "x")}))});
  auto sizeOrEmpty = call(BIGINT(), "cardinality", {arrayOrEmpty});

  assertPlanMatchesVelox(
      PlanBuilder()
          .values({data})
          .projectExpressions(
              {configured, anyOrEmpty, upperOrEmpty, sizeOrEmpty})
          .planNode());
}

// Patch 98-lambdas: a lambda in a branch of if or switch runs its body over
// the rows the branch takes alone. The evaluator hands a branch its inputs
// with the other rows nulled by their mask, which leaves an array row a NULL
// that still spans elements, and the body must not run over them: from_base
// raises on a string that spells no number, and the rows the condition
// discards hold such strings here, which the CPU never evaluates.
TEST_F(CudfFilterProjectTest, lambdaFunctionsUnderBranchSkipDiscardedRows) {
  using Strings = std::vector<std::optional<std::string>>;
  using Numbers = std::vector<std::optional<int64_t>>;
  auto data = makeRowVector(
      {"c0", "c1", "c2"},
      {makeNullableArrayVector<std::string>({
           Strings{"1", "2", std::nullopt},
           Strings{"x", "y"},
           Strings{"30"},
           std::nullopt,
           Strings{"zz", "4"},
           Strings{},
           Strings{"", "5"},
       }),
       makeNullableArrayVector<int64_t>({
           Numbers{-1},
           Numbers{-2, -3},
           Numbers{},
           Numbers{-4},
           std::nullopt,
           Numbers{-5},
           Numbers{std::nullopt},
       }),
       // The rows 0, 2 and 3 take the branch; 1, 5 and 6 do not; 4 is NULL.
       makeNullableFlatVector<int64_t>({1, 0, 2, 1, std::nullopt, 0, -1})});
  assertProjectMatchesVelox(
      {data},
      {"if(c2 > 0, transform(c0, x -> from_base(x, 10)), c1)",
       "if(c2 > 0, filter(c0, x -> from_base(x, 10) > 1), c0)",
       "if(c2 > 0, any_match(c0, x -> from_base(x, 10) > 1), false)",
       "if(c2 > 0, cardinality(filter(c0, x -> from_base(x, 10) > 1)), -1)",
       // The inner switch of a multi-branch CASE sees the rows the first
       // branch left.
       "CASE WHEN c2 > 1 THEN all_match(c0, x -> from_base(x, 10) > 1) "
       "WHEN c2 > 0 THEN none_match(c0, x -> from_base(x, 10) > 1) END"});
}

// Patch 100-lambdas: a nested lambda whose outer arrays hold no element in the
// batch. The inner lambda runs over the outer lambda's exploded elements, so
// its array argument is a lists column without rows, which cuDF hands out as
// cudf::empty_like() builds it, with an offsets child without rows: the
// regroup built a column_view of one INT32 over its null offsets_begin() and
// failed with "Null data pointer" (telemetry G02787, whose keyword arrays are
// FILTER(...) results that keep nothing, under ANY_MATCH(kw, k ->
// ANY_MATCH(COALESCE(labels, ARRAY[]), l -> ...)); the CPU never evaluates
// them, the CARDINALITY(kw) = 0 before the OR settles every row). The arrays
// are built as the query builds them (array_constructor over element_at of a
// literal, the one-element arrays; a filter that keeps nothing) and consumed
// with the shapes of its WHERE clause, as a filter and as projections, over
// NULL, empty and non-empty arrays: the nested matches over no outer element
// (the crash), transform, filter and a constant array in a body over no row,
// the non-nested body over no element with a captured column and a pattern
// column, and the nested forms with elements.
TEST_F(
    CudfFilterProjectTest,
    lambdaFunctionsOverArraysWithoutElementsRunOnGpu) {
  using Strings = std::vector<std::optional<std::string>>;
  auto data = makeRowVector(
      {"c0", "c1", "c2"},
      {makeFlatVector<int64_t>({0, 1, 2, 3, 4, 5, 6}),
       makeNullableArrayVector<std::string>({
           Strings{"a"},
           std::nullopt,
           Strings{},
           Strings{"b", std::nullopt},
           Strings{std::nullopt, "z"},
           Strings{"c", "a"},
           std::nullopt,
       }),
       makeNullableFlatVector<std::string>(
           {"Alpha", std::nullopt, "", "b", "a", "x", "B"})});

  const auto strings = ARRAY(VARCHAR());
  const auto field = [](const TypePtr& type,
                        const std::string& name) -> core::TypedExprPtr {
    return std::make_shared<core::FieldAccessTypedExpr>(type, name);
  };
  const auto call = [](const TypePtr& type,
                       const std::string& name,
                       std::vector<core::TypedExprPtr> inputs)
      -> core::TypedExprPtr {
    return std::make_shared<core::CallTypedExpr>(type, std::move(inputs), name);
  };
  const auto text = [](const std::string& value) -> core::TypedExprPtr {
    return std::make_shared<core::ConstantTypedExpr>(VARCHAR(), variant(value));
  };
  const auto bigint = [](int64_t value) -> core::TypedExprPtr {
    return std::make_shared<core::ConstantTypedExpr>(BIGINT(), variant(value));
  };
  const auto lambda = [](const std::string& parameter,
                         core::TypedExprPtr body) -> core::TypedExprPtr {
    return std::make_shared<core::LambdaTypedExpr>(
        ROW({parameter}, {VARCHAR()}), std::move(body));
  };
  // ARRAY[] and ARRAY['q'] as Presto plans them, constants over a value
  // vector: the parser has no empty array literal.
  const auto constantArray =
      [&](const std::vector<std::vector<std::string>>& values)
      -> core::TypedExprPtr {
    return std::make_shared<core::ConstantTypedExpr>(BaseVector::wrapInConstant(
        1, 0, makeArrayVector<std::string>(values)));
  };
  const auto x = field(VARCHAR(), "x");
  const auto y = field(VARCHAR(), "y");
  // The keyword arrays, [] on every row, and the one-element arrays.
  const auto kw = field(strings, "kw");
  const auto arr1 = field(strings, "arr1");
  // COALESCE(labels, CAST(ARRAY[] AS ARRAY(VARCHAR)))
  const auto arr2OrEmpty = call(
      strings,
      "coalesce",
      {field(strings, "arr2"), constantArray({std::vector<std::string>{}})});
  // y -> y = x, the inner body over the outer element.
  const auto equalsOuter = lambda("y", call(BOOLEAN(), "eq", {y, x}));
  // any_match(coalesce(arr2, ARRAY[]), y -> y = x)
  const auto anyEqualsOuter =
      call(BOOLEAN(), "any_match", {arr2OrEmpty, equalsOuter});
  // lower(coalesce(value, ''))
  const auto lowerOrEmpty = [&](const core::TypedExprPtr& value) {
    return call(
        VARCHAR(), "lower", {call(VARCHAR(), "coalesce", {value, text("")})});
  };

  std::vector<core::TypedExprPtr> projections = {
      // The query's note filter: the body over no element, with a captured
      // column and a pattern built per element.
      call(
          BOOLEAN(),
          "any_match",
          {kw,
           lambda(
               "x",
               call(
                   BOOLEAN(),
                   "like",
                   {lowerOrEmpty(field(VARCHAR(), "s")),
                    call(
                        VARCHAR(),
                        "concat",
                        {text("%"),
                         call(VARCHAR(), "lower", {x}),
                         text("%")})}))}),
      // The query's label filter: the inner match over no outer element, its
      // array a lists column without rows.
      call(BOOLEAN(), "any_match", {kw, lambda("x", anyEqualsOuter)}),
      call(BOOLEAN(), "all_match", {kw, lambda("x", anyEqualsOuter)}),
      call(BOOLEAN(), "none_match", {kw, lambda("x", anyEqualsOuter)}),
      // The same over arrays with elements: true, false and NULL.
      call(BOOLEAN(), "any_match", {arr1, lambda("x", anyEqualsOuter)}),
      call(strings, "filter", {arr1, lambda("x", anyEqualsOuter)}),
      // transform, filter and a constant array in a body over no row.
      call(
          BOOLEAN(),
          "any_match",
          {kw,
           lambda(
               "x",
               call(
                   BOOLEAN(),
                   "gt",
                   {call(
                        BIGINT(),
                        "cardinality",
                        {call(
                            strings,
                            "transform",
                            {arr2OrEmpty,
                             lambda(
                                 "y", call(VARCHAR(), "concat", {y, x}))})}),
                    bigint(0)}))}),
      call(
          BOOLEAN(),
          "any_match",
          {kw,
           lambda(
               "x",
               call(
                   BOOLEAN(),
                   "gt",
                   {call(
                        BIGINT(),
                        "cardinality",
                        {call(
                            strings,
                            "filter",
                            {arr2OrEmpty,
                             lambda("y", call(BOOLEAN(), "neq", {y, x}))})}),
                    bigint(0)}))}),
      call(
          BOOLEAN(),
          "any_match",
          {kw,
           lambda(
               "x",
               call(
                   BOOLEAN(),
                   "any_match",
                   {constantArray({std::vector<std::string>{"q"}}),
                    equalsOuter}))}),
      // The inner match over the keyword arrays, one per outer element.
      call(
          BOOLEAN(),
          "any_match",
          {arr2OrEmpty,
           lambda("x", call(BOOLEAN(), "any_match", {kw, equalsOuter}))}),
      // transform and filter over no element: the empty array on every row.
      call(
          strings,
          "transform",
          {kw, lambda("x", call(VARCHAR(), "upper", {x}))}),
      call(
          BIGINT(),
          "cardinality",
          {call(
              strings,
              "filter",
              {kw, lambda("x", call(BOOLEAN(), "neq", {x, text("a")}))})}),
  };

  // The WHERE clause: CARDINALITY(kw) = 0 OR ANY_MATCH(kw, k ->
  // ANY_MATCH(COALESCE(labels, ARRAY[]), l -> ...)), true on the CPU by its
  // first side, which never evaluates the lambda, while the GPU evaluates it
  // over no element; and a match over the labels that keeps rows 0 and 5.
  const auto filter = call(
      BOOLEAN(),
      "and",
      {call(
           BOOLEAN(),
           "or",
           {call(
                BOOLEAN(),
                "eq",
                {call(BIGINT(), "cardinality", {kw}), bigint(0)}),
            call(BOOLEAN(), "any_match", {kw, lambda("x", anyEqualsOuter)})}),
       call(
           BOOLEAN(),
           "any_match",
           {arr2OrEmpty,
            lambda(
                "x",
                call(BOOLEAN(), "like", {lowerOrEmpty(x), text("%a%")}))})});

  // The arrays as the query builds them: CAST(ARRAY[ELEMENT_AT(ARRAY[...],
  // 1 + FROM_BASE(...) % 13)] AS ARRAY(VARCHAR)), one element per row (the
  // cast to the array's own type disappears in simplifyForCudf()), and
  // FILTER(TRANSFORM(SPLIT('None', ','), x -> TRIM(x)), x -> x <> '' AND
  // LOWER(x) <> 'none'), the keyword arrays, which keep nothing.
  const auto arrays = [&]() {
    return PlanBuilder(pool())
        .values({data})
        .project(
            {"array_constructor(element_at(ARRAY['a', 'b'], 1 + c0 % 2)) "
             "AS arr1",
             "filter(array_constructor(element_at(ARRAY['a', 'b'], "
             "1 + c0 % 2)), x -> x <> 'a' AND x <> 'b') AS kw",
             "c1 AS arr2",
             "c2 AS s"});
  };
  // As projections over every row.
  assertPlanMatchesVelox(arrays().projectExpressions(projections).planNode());
  // As the filter of a FilterProject, with the projections over the rows it
  // keeps.
  assertPlanMatchesVelox(
      arrays()
          .addNode([&](auto nodeId, auto source) {
            return std::make_shared<core::FilterNode>(nodeId, filter, source);
          })
          .projectExpressions(projections)
          .planNode());
}

// Patch 102-lambdas: a batch whose arrays hold more elements than
// cudf.lambda_max_exploded_elements, or whose exploded input (the elements
// and the captured columns repeated per element) would take more than
// cudf.lambda_max_exploded_bytes, is evaluated in row chunks within the
// bounds: zero-copy slices of the arrays and the captured columns, each
// exploded, evaluated and regrouped on its own, the results concatenated. The
// chunking must not change the results: the bounds set tiny cut the batch at
// arbitrary rows, around NULL arrays, empty arrays and NULL elements, with an
// array longer than the whole bound (a chunk of its own) and chunks of empty
// and NULL arrays alone (a body over no element), and the inner call of a
// nested lambda chunks the outer chunk's exploded rows. transform, filter,
// the three matches, bodies with a captured column, a nested any_match inside
// filter and a nested match over a computed outer array are compared with the
// CPU and with the unchunked GPU run under the element bound, the byte bound
// and no bound at all, and the GPU operator must produce every row.
TEST_F(CudfFilterProjectTest, lambdaFunctionsRunInExplodedElementChunks) {
  using Strings = std::vector<std::optional<std::string>>;
  using Numbers = std::vector<std::optional<int64_t>>;
  // 12 rows; the string arrays hold 29 elements in all, the number arrays 20.
  auto data = makeRowVector(
      {"c0", "c1", "c2", "c3"},
      {makeNullableArrayVector<std::string>({
           Strings{"Perception", "Association", std::nullopt, ""},
           Strings{},
           std::nullopt,
           // Nine elements: more than the bound of 7, a chunk of its own.
           Strings{
               "reactive agents vru",
               "Perception/Association",
               "x",
               "gt",
               "other",
               "Perception",
               "y",
               "Association",
               "zz"},
           Strings{std::nullopt},
           Strings{"", "x"},
           // Exactly the bound of 7.
           Strings{"a", "b", "c", "d", "e", "f", "g"},
           Strings{"Perception"},
           Strings{},
           std::nullopt,
           Strings{"p", std::nullopt, "Perception", "q", "r"},
           Strings{},
       }),
       makeNullableArrayVector<int64_t>({
           Numbers{1, 2, std::nullopt},
           Numbers{5},
           Numbers{},
           std::nullopt,
           Numbers{std::nullopt},
           Numbers{-1, 0},
           Numbers{3, 4, 5, 6, 7, 8, 9, 10},
           Numbers{},
           Numbers{11},
           Numbers{12, std::nullopt, 14},
           std::nullopt,
           Numbers{0},
       }),
       makeFlatVector<std::string>(
           {"perception",
            "agents",
            "x",
            "y",
            "p",
            "",
            "c",
            "d",
            "e",
            "f",
            "g",
            "h"}),
       makeNullableFlatVector<int64_t>(
           {1, 4, 0, 2, std::nullopt, -1, 5, 6, 7, std::nullopt, 9, 10})});
  // The plan takes a memory pool: the IN list of a body is an array literal.
  core::PlanNodeId projectId;
  auto plan =
      PlanBuilder(pool())
          .values({data})
          .project(
              {// transform, with a captured column and a branch in the body.
               "transform(c0, x -> upper(x))",
               "transform(c1, x -> x * 2 + c3)",
               "transform(c0, x -> if(x = '', 'empty', x))",
               // filter, with a captured column and an IN list.
               "filter(c0, x -> x <> '')",
               "filter(c1, x -> x > c3)",
               "filter(c0, x -> x in ('Perception', 'Association'))",
               // The matches, with captured columns.
               "any_match(c0, x -> lower(x) like '%perception%')",
               "any_match(c0, x -> x = c2)",
               "all_match(c1, x -> x > 0)",
               "all_match(c0, x -> x is not null)",
               "none_match(c0, x -> x = '')",
               "none_match(c1, x -> x < c3)",
               "cardinality(filter(c0, x -> x like 'P%')) > 0",
               // Nested lambdas: the inner body captures the outer element,
               // and an input column; the inner call runs over the outer
               // chunk's exploded rows, its array a captured column.
               "filter(c0, x -> any_match(c0, y -> y <> x))",
               "filter(c0, x -> any_match(c1, n -> n > length(x) + c3))",
               "any_match(c0, x -> none_match(c1, n -> n > length(x)))",
               // A computed outer array, the shape of the telemetry queries'
               // configured labels.
               "filter(ARRAY['Perception', 'agents', 'missing'], e -> "
               "any_match(c0, x -> lower(x) like concat('%', lower(e), '%')))"})
          .capturePlanNodeId(projectId)
          .planNode();

  // The GPU run: the projection runs as CudfFilterProject (this fixture allows
  // no CPU fallback) and gives every row.
  const auto runOnGpu = [&]() {
    std::shared_ptr<Task> task;
    auto result = AssertQueryBuilder(plan).copyResults(pool(), task);
    bool projectRan = false;
    for (const auto& pipeline : task->taskStats().pipelineStats) {
      for (const auto& operatorStats : pipeline.operatorStats) {
        if (operatorStats.planNodeId == projectId) {
          EXPECT_EQ(operatorStats.operatorType, "CudfFilterProject");
          EXPECT_EQ(operatorStats.outputPositions, 12);
          projectRan = true;
        }
      }
    }
    EXPECT_TRUE(projectRan);
    EXPECT_EQ(result->size(), 12);
    return result;
  };
  RowVectorPtr expected;
  {
    cudf_velox::unregisterCudf();
    SCOPE_EXIT {
      cudf_velox::registerCudf();
    };
    expected = runPlan(plan);
  }

  // The whole batch in one shot: 29 and 20 elements fit the default bounds.
  auto whole = runOnGpu();
  facebook::velox::test::assertEqualVectors(expected, whole);

  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto originalElements = config.lambdaMaxExplodedElements;
  const auto originalBytes = config.lambdaMaxExplodedBytes;
  SCOPE_EXIT {
    config.lambdaMaxExplodedElements = originalElements;
    config.lambdaMaxExplodedBytes = originalBytes;
  };

  // The element bound alone: 7 elements per chunk (the nine-element array a
  // chunk of its own, the seven-element one exactly a chunk), 3, and 1, which
  // makes every non-empty array a chunk and the empty and NULL arrays between
  // them chunks without an element.
  for (const int64_t maxElements : {7, 3, 1}) {
    SCOPED_TRACE(fmt::format("max elements {}", maxElements));
    config.lambdaMaxExplodedElements = maxElements;
    config.lambdaMaxExplodedBytes = 0;
    auto chunked = runOnGpu();
    facebook::velox::test::assertEqualVectors(expected, chunked);
    facebook::velox::test::assertEqualVectors(whole, chunked);
  }

  // The byte bound alone: 100 bytes hold a few VARCHAR elements (4 B offset
  // plus the characters, at least 8 B) or a dozen BIGINTs, fewer with a
  // captured column, and one or two outer elements of the nested calls,
  // whose captured array weighs its elements.
  config.lambdaMaxExplodedElements = 0;
  config.lambdaMaxExplodedBytes = 100;
  auto byBytes = runOnGpu();
  facebook::velox::test::assertEqualVectors(expected, byBytes);

  // No bound at all: one shot, whatever the batch.
  config.lambdaMaxExplodedElements = 0;
  config.lambdaMaxExplodedBytes = 0;
  auto unbounded = runOnGpu();
  facebook::velox::test::assertEqualVectors(expected, unbounded);
}

// Patch 86: json_extract_scalar with a constant path runs on the GPU with
// Presto's semantics: strings decoded, numbers and booleans as written, NULL
// for a missing path, an object or array, the JSON null and malformed input.
TEST_F(CudfFilterProjectTest, jsonExtractScalarRunsOnGpu) {
  using cudf_velox::prestosql::translateJsonPath;
  EXPECT_EQ(translateJsonPath("$.a.b"), std::string("$.a.b"));
  EXPECT_EQ(
      translateJsonPath("$.SensorResult[\"data.bin\"]"),
      std::string("$.SensorResult['data.bin']"));
  EXPECT_EQ(
      translateJsonPath("$[0][\"resolution\"]"), std::string("$[0].resolution"));
  EXPECT_EQ(translateJsonPath("$.a[1].b"), std::string("$.a[1].b"));
  EXPECT_FALSE(translateJsonPath("$.a.*").has_value());
  EXPECT_FALSE(translateJsonPath("$..a").has_value());
  EXPECT_FALSE(translateJsonPath("").has_value());

  auto data = makeRowVector(
      {"c0"},
      {makeNullableFlatVector<StringView>(
          {R"({"name": "kpi", "n": 12, "ok": true, "nested": {"id": "x1", "arr": [1, "two", null]}, "esc": "a\"b\\cé😀", "nul": null, "neg": -1.5e3})",
           R"({"name": "ingest", "n": 0})",
           R"({"other": 1})",
           std::nullopt,
           "not json at all",
           R"({"name": ["array"], "n": {"obj": 1}})",
           R"([{"name": "first"}, {"name": "second"}])",
           R"({"name": ""})"})});
  assertProjectMatchesVelox(
      {data},
      {"json_extract_scalar(c0, '$.name')",
       "json_extract_scalar(c0, '$.n')",
       "json_extract_scalar(c0, '$.ok')",
       "json_extract_scalar(c0, '$.nested.id')",
       "json_extract_scalar(c0, '$.nested.arr[1]')",
       "json_extract_scalar(c0, '$.nested.arr[2]')",
       "json_extract_scalar(c0, '$.esc')",
       "json_extract_scalar(c0, '$.nul')",
       "json_extract_scalar(c0, '$.neg')",
       "json_extract_scalar(c0, '$.missing')",
       "json_extract_scalar(c0, '$[0].name')",
       "coalesce(json_extract_scalar(c0, '$.name'), 'none')"});
}

// Patch 94: a string token whose escapes are malformed (a lone UTF-16
// surrogate, the one shape cudf's tokenizer lets through) is NULL on both
// engines. Pass 2 of the GPU kernel used to write the decoded prefix of such a
// row at an offset the row does not own: into the next row's characters, or
// past the end of the characters buffer when the row came last.
TEST_F(
    CudfFilterProjectTest,
    jsonExtractScalarLoneSurrogateDoesNotTouchNeighbours) {
  auto data = makeRowVector(
      {"c0"},
      {makeNullableFlatVector<StringView>(
          {R"({"a":"\uD83D"})",
           R"({"a":"ok"})",
           // A prefix before the lone surrogate: the bytes the kernel wrote
           // over the next row's "fine".
           R"({"a":"xy\uD83D"})",
           R"({"a":"fine"})",
           R"({"a":"\uD83DA"})",
           std::nullopt,
           R"({"a":"😀 paired"})"})});
  assertProjectMatchesVelox({data}, {"json_extract_scalar(c0, '$.a')"});

  // A 2 KiB prefix on the last row: written past the end of the characters
  // buffer before the fix (an invalid global write under compute-sanitizer).
  const std::string longPrefix(2048, 'x');
  auto tail = makeRowVector(
      {"c0"},
      {makeFlatVector<std::string>(
          {R"({"a":"first"})",
           R"({"a":"second"})",
           fmt::format(R"({{"a":"{}\uD83D"}})", longPrefix)})});
  assertProjectMatchesVelox({tail}, {"json_extract_scalar(c0, '$.a')"});
}

TEST_F(CudfFilterProjectTest, containsTrimmedTokenRunsOnGpu) {
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeNullableFlatVector<StringView>(
           {"kpi, ingest ,stats",
            "a,,b",
            "",
            " kpi ",
            std::nullopt,
            "Training-Roadnet,KPI",
            ",,"}),
       makeNullableFlatVector<StringView>(
           {"ingest", "", "", "kpi", "kpi", "kpi", std::nullopt})});
  // The rewrite itself, on the parsed trees (the message shows the shape the
  // matcher saw when it does not fire).
  for (const auto& sql :
       {"contains(filter(transform(split(lower(trim(c0)), ','), x -> trim(x)), "
        "x -> x <> ''), c1)",
        "contains(filter(transform(split(c0, ', '), x -> trim(x)), "
        "x -> x <> ''), 'ingest')"}) {
    auto untyped =
        parse::DuckSqlExpressionsParser(parse::ParseOptions{}).parseExpr(sql);
    auto typed =
        core::Expressions::inferTypes(untyped, asRowType(data->type()), pool());
    const auto simplified = cudf_velox::simplifyForCudf(typed);
    EXPECT_NE(
        simplified->toString().find("contains_trimmed_token"),
        std::string::npos)
        << "not rewritten: " << typed->toString();
  }
  assertProjectMatchesVelox(
      {data},
      {"contains(filter(transform(split(lower(trim(c0)), ','), x -> trim(x)), "
       "x -> x <> ''), c1)",
       "contains(filter(transform(split(c0, ','), x -> trim(x)), "
       "x -> x <> ''), cast(c1 as varchar))",
       "contains(filter(transform(split(c0, ', '), x -> trim(x)), "
       "x -> x <> ''), 'ingest')"});
}

// Patch 98-rewrites: floor and ceil of an integer are the integer itself
// (Presto's division of two integers is an integer, so FLOOR(timestamp /
// 1000000) and FLOOR(DATE_DIFF('day', d, ts) / 7) take the floor of a
// BIGINT: telemetry G03227, G02231), which neither the function registry nor
// the AST evaluates; the simplification lets the project run on the GPU.
TEST_F(CudfFilterProjectTest, floorOfIntegerDivisionRunsOnGpu) {
  auto data = makeRowVector(
      {"c0", "c1", "c2"},
      {makeNullableFlatVector<int64_t>(
           {1434515927955841,
            -7,
            0,
            std::nullopt,
            999999,
            1000000,
            1000001,
            -1000001}),
       makeNullableFlatVector<int32_t>(
           {5, -5, 0, 7, std::nullopt, 12, -1, 100}),
       makeNullableFlatVector<double>(
           {1.5, -1.5, 0.0, std::nullopt, 2.0, -0.5, 1e10, -7.25})});
  // The rewrite itself: the floor goes, and with it the cast to the type the
  // division already has.
  auto untyped = parse::DuckSqlExpressionsParser(parse::ParseOptions{})
                     .parseExpr("CAST(floor(c0 / 1000000) AS BIGINT)");
  auto typed =
      core::Expressions::inferTypes(untyped, asRowType(data->type()), pool());
  const auto simplified = cudf_velox::simplifyForCudf(typed);
  EXPECT_EQ(simplified->toString().find("floor"), std::string::npos)
      << simplified->toString();
  EXPECT_TRUE(simplified->toString().rfind("divide(", 0) == 0)
      << simplified->toString();
  // A floor of a DOUBLE is left alone.
  untyped = parse::DuckSqlExpressionsParser(parse::ParseOptions{})
                .parseExpr("floor(c2 / 3.0)");
  typed =
      core::Expressions::inferTypes(untyped, asRowType(data->type()), pool());
  EXPECT_EQ(cudf_velox::simplifyForCudf(typed), typed);

  assertProjectMatchesVelox(
      {data},
      {"floor(c0 / 1000000)",
       "CAST(floor(c0 / 100000) AS BIGINT)",
       "ceil(c0 / 7)",
       "floor(c0)",
       "ceil(c0)",
       "floor(c1 / 3)",
       "ceil(c1)",
       "floor(c2 / 3.0)",
       "ceil(c2)",
       "CAST(floor(c2 / 3.0) AS BIGINT) + floor(c0 / 10)"});
}

// Patch 98-rewrites: is_finite(x) runs as -DBL_MAX <= x <= DBL_MAX and
// is_nan(x) as x <> x (telemetry G02584: IS_FINITE(CAST(x AS DOUBLE)) under
// COUNT_IF and CASE), with the CPU's results for NaN, the infinities and NULL.
TEST_F(CudfFilterProjectTest, isFiniteAndIsNanRunOnGpu) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
  constexpr float kInfF = std::numeric_limits<float>::infinity();
  constexpr float kNaNF = std::numeric_limits<float>::quiet_NaN();
  auto data = makeRowVector(
      {"c0", "c1", "c2"},
      {makeNullableFlatVector<double>(
           {1.5,
            kInf,
            -kInf,
            kNaN,
            std::nullopt,
            0.0,
            std::numeric_limits<double>::max(),
            std::numeric_limits<double>::lowest(),
            -0.0}),
       makeNullableFlatVector<int64_t>(
           {1, 2, 3, 4, 5, std::nullopt, 7, 8, 9}),
       makeNullableFlatVector<float>(
           {1.5f,
            kInfF,
            -kInfF,
            kNaNF,
            std::nullopt,
            0.0f,
            std::numeric_limits<float>::max(),
            std::numeric_limits<float>::lowest(),
            -0.0f})});
  // The rewrites on the parsed trees.
  for (const auto& sql : {"is_finite(c0)", "is_nan(c0)", "is_finite(c2)"}) {
    auto untyped =
        parse::DuckSqlExpressionsParser(parse::ParseOptions{}).parseExpr(sql);
    auto typed =
        core::Expressions::inferTypes(untyped, asRowType(data->type()), pool());
    const auto simplified = cudf_velox::simplifyForCudf(typed);
    EXPECT_EQ(simplified->toString().find("is_"), std::string::npos)
        << sql << " -> " << simplified->toString();
  }
  assertProjectMatchesVelox(
      {data},
      {"is_finite(c0)",
       "NOT is_finite(c0)",
       "is_finite(CAST(c1 AS DOUBLE))",
       "CASE WHEN is_finite(c0) THEN c0 END",
       "is_finite(c0) AND c0 > 0.0",
       "is_nan(c0)",
       "CASE WHEN is_nan(c0) THEN CAST(NULL AS DOUBLE) ELSE c0 END",
       "is_finite(c2)",
       "is_nan(c2)"});
}

// Patch 98-rewrites: IS DISTINCT FROM (presto.default.distinct_from, 30
// telemetry queries) runs as special forms and comparisons: never NULL, true
// when one side alone is NULL, a <> b otherwise.
TEST_F(CudfFilterProjectTest, distinctFromRunsOnGpu) {
  auto data = makeRowVector(
      {"c0", "c1", "c2", "c3", "c4"},
      {makeNullableFlatVector<int64_t>(
           {1, 2, std::nullopt, 4, std::nullopt, 6, 4}),
       makeNullableFlatVector<int64_t>(
           {1, 3, std::nullopt, std::nullopt, 5, 6, 5}),
       makeNullableFlatVector<StringView>(
           {"tracker-probe",
            "lidar",
            std::nullopt,
            "",
            "tracker-probe",
            "x",
            "y"}),
       makeNullableFlatVector<StringView>(
           {"tracker-probe",
            "lidar ",
            "",
            std::nullopt,
            std::nullopt,
            "x",
            "y"}),
       makeNullableFlatVector<bool>(
           {true, false, std::nullopt, true, std::nullopt, false, true})});
  // The rewrites on the parsed trees: no distinct_from is left, and the
  // boolean constants take the coalesce forms. The trees are compared, not
  // their text: toString() prints a field as ROW["c4"] and labels a subtree
  // the rewrite shares ("as #1").
  auto infer = [&](const std::string& sql) {
    auto untyped =
        parse::DuckSqlExpressionsParser(parse::ParseOptions{}).parseExpr(sql);
    return core::Expressions::inferTypes(
        untyped, asRowType(data->type()), pool());
  };
  auto expectSimplifiesTo = [&](const std::string& sql,
                                const std::string& expectedSql) {
    SCOPED_TRACE(sql);
    const auto simplified = cudf_velox::simplifyForCudf(infer(sql));
    const auto expected = infer(expectedSql);
    EXPECT_TRUE(*simplified == *expected)
        << simplified->toString() << " vs " << expected->toString();
  };
  expectSimplifiesTo("c4 IS DISTINCT FROM true", "NOT coalesce(c4, false)");
  expectSimplifiesTo("c4 IS DISTINCT FROM false", "coalesce(c4, true)");
  expectSimplifiesTo("false IS DISTINCT FROM c4", "coalesce(c4, true)");
  expectSimplifiesTo(
      "c2 IS DISTINCT FROM 'tracker-probe'",
      "c2 IS NULL OR c2 <> 'tracker-probe'");
  expectSimplifiesTo("c0 IS DISTINCT FROM 4", "c0 IS NULL OR c0 <> 4");
  expectSimplifiesTo("4 IS DISTINCT FROM c0", "c0 IS NULL OR c0 <> 4");
  expectSimplifiesTo(
      "c0 IS DISTINCT FROM CAST(NULL AS BIGINT)", "c0 IS NOT NULL");
  expectSimplifiesTo(
      "c0 IS DISTINCT FROM c1",
      "coalesce(c0 <> c1, NOT (c0 IS NULL AND c1 IS NULL))");
  assertProjectMatchesVelox(
      {data},
      {"c0 IS DISTINCT FROM c1",
       "NOT (c0 IS DISTINCT FROM c1)",
       "c0 IS DISTINCT FROM 4",
       "4 IS DISTINCT FROM c0",
       "c0 IS DISTINCT FROM CAST(NULL AS BIGINT)",
       "c2 IS DISTINCT FROM 'tracker-probe'",
       "c2 IS DISTINCT FROM ''",
       "c2 IS DISTINCT FROM c3",
       "c4 IS DISTINCT FROM true",
       "c4 IS DISTINCT FROM false",
       "coalesce(c4, false) IS DISTINCT FROM true",
       "CASE WHEN c2 IS DISTINCT FROM c3 THEN 'diff' ELSE 'same' END",
       "(c0 IS DISTINCT FROM c1) AND c4"});
}

// Patch 98-rewrites: IS DISTINCT FROM over DOUBLE or REAL keeps its call and
// runs on the CPU: Velox compares NaN equal to NaN (DistinctFromFunction's
// kNullAsValue compare), cuDF's NOT_EQUAL is IEEE, so the rewrite would make
// NaN IS DISTINCT FROM NaN true.
TEST_F(CudfFilterProjectTest, distinctFromDoubleStaysOnCpu) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto previousFallback = config.allowCpuFallback;
  SCOPE_EXIT {
    config.allowCpuFallback = previousFallback;
  };
  config.allowCpuFallback = true;

  constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
  constexpr float kNaNF = std::numeric_limits<float>::quiet_NaN();
  auto data = makeRowVector(
      {"d0", "d1", "r0", "r1"},
      {makeNullableFlatVector<double>(
           {kNaN, kNaN, 1.5, std::nullopt, kNaN, 0.0, 2.0}),
       makeNullableFlatVector<double>(
           {kNaN, 1.5, 1.5, kNaN, std::nullopt, -0.0, 3.0}),
       makeNullableFlatVector<float>(
           {kNaNF, kNaNF, 1.5f, std::nullopt, kNaNF, 0.0f, 2.0f}),
       makeNullableFlatVector<float>(
           {kNaNF, 1.5f, 1.5f, kNaNF, std::nullopt, -0.0f, 3.0f})});
  // The rewrite leaves the trees alone.
  for (const auto& sql :
       {"d0 IS DISTINCT FROM d1",
        "d0 IS DISTINCT FROM 1.5",
        "r0 IS DISTINCT FROM r1",
        "CAST(NULL AS DOUBLE) IS DISTINCT FROM d1"}) {
    auto untyped =
        parse::DuckSqlExpressionsParser(parse::ParseOptions{}).parseExpr(sql);
    auto typed =
        core::Expressions::inferTypes(untyped, asRowType(data->type()), pool());
    EXPECT_EQ(cudf_velox::simplifyForCudf(typed), typed) << sql;
  }
  // With cuDF registered the project falls back to the CPU, whose rows it
  // gives: false on the NaN, NaN row.
  auto plan = PlanBuilder()
                  .values({data})
                  .project(
                      {"d0 IS DISTINCT FROM d1",
                       "d0 IS DISTINCT FROM 1.5",
                       "r0 IS DISTINCT FROM r1",
                       "NOT (d0 IS DISTINCT FROM d1)"})
                  .planNode();
  assertPlanMatchesVelox(plan);
  auto result = runPlan(plan);
  EXPECT_FALSE(result->childAt(0)->as<SimpleVector<bool>>()->valueAt(0));
}

// Patch 98-rewrites: Presto's starts_with and ends_with (telemetry:
// STARTS_WITH(LOWER(TRIM(x)), 'behavior__'), STARTS_WITH(COALESCE(x, ''),
// 'Longer than 24 Hours'), 17 queries) are the registered startswith and
// endswith.
TEST_F(CudfFilterProjectTest, startsWithAndEndsWithRunOnGpu) {
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeNullableFlatVector<StringView>(
           {"behavior__lane",
            " Behavior__X ",
            "other",
            "",
            std::nullopt,
            "Longer than 24 Hours since last file received",
            "b"}),
       makeNullableFlatVector<StringView>(
           {"beh", "", "oth", "x", "b", std::nullopt, "behavior"})});
  assertProjectMatchesVelox(
      {data},
      {"starts_with(c0, 'behavior__')",
       "starts_with(lower(trim(c0)), 'behavior__')",
       "starts_with(coalesce(c0, ''), 'Longer than 24 Hours')",
       "starts_with(c0, '')",
       "starts_with(c0, c1)",
       "starts_with('behavior__x', c1)",
       "ends_with(c0, 'lane')",
       "ends_with(c0, '')",
       "ends_with(c0, c1)",
       "CASE WHEN starts_with(c0, 'b') THEN 1 ELSE 0 END",
       "NOT starts_with(c0, 'b') AND ends_with(c0, 'e')"});
}

// Patch 98-rewrites: least and greatest over the integral types, DATE and
// doubles (telemetry: LEAST(5, count), LEAST(ABS(a - b), ABS(b - a)),
// GREATEST(1, bigint), LEAST(IF(..., x, 999), IF(..., y, 999))), NULL where
// any argument is NULL, as on the CPU.
TEST_F(CudfFilterProjectTest, greatestLeastIntegralAndNullsMatchVelox) {
  auto data = makeRowVector(
      {"c0", "c1", "c2", "d0", "d1", "t0", "t1", "r0", "r1", "ts0", "ts1"},
      {makeNullableFlatVector<int64_t>({1, 20, std::nullopt, 4, 7, -3, 0}),
       makeNullableFlatVector<int64_t>({5, 2, 3, std::nullopt, 7, 9, 0}),
       makeNullableFlatVector<int32_t>({1, -2, 3, 4, std::nullopt, 6, 0}),
       makeNullableFlatVector<double>(
           {1.5, std::nullopt, 3.5, 4.5, std::nullopt, -1.0, 0.0}),
       makeNullableFlatVector<double>(
           {2.5, 2.0, std::nullopt, 0.5, std::nullopt, -2.0, 0.0}),
       makeNullableFlatVector<int32_t>(
           {toDateDays("2024-01-01"),
            toDateDays("2024-06-30"),
            std::nullopt,
            toDateDays("1969-12-31"),
            toDateDays("2025-01-15"),
            toDateDays("2000-02-29"),
            toDateDays("2024-01-01")},
           DATE()),
       makeNullableFlatVector<int32_t>(
           {toDateDays("2024-02-01"),
            toDateDays("2024-05-31"),
            toDateDays("2024-01-01"),
            std::nullopt,
            toDateDays("2025-01-15"),
            toDateDays("1999-12-31"),
            toDateDays("2024-01-01")},
           DATE()),
       makeNullableFlatVector<float>(
           {1.5f, std::nullopt, 3.5f, -4.5f, 0.0f, 2.25f, 1e10f}),
       makeNullableFlatVector<float>(
           {2.5f, 2.0f, std::nullopt, -0.5f, 0.0f, -2.0f, 1e-10f}),
       makeNullableFlatVector<Timestamp>(
           {Timestamp(1704067200, 0), // 2024-01-01 00:00:00
            Timestamp(1719705600, 0), // 2024-06-30 00:00:00
            std::nullopt,
            Timestamp(-86400, 0), // 1969-12-31 00:00:00
            Timestamp(1736899200, 0), // 2025-01-15 00:00:00
            Timestamp(951782400, 0), // 2000-02-29 00:00:00
            Timestamp(1704067200, 123000000)}, // 2024-01-01 00:00:00.123
           TIMESTAMP()),
       makeNullableFlatVector<Timestamp>(
           {Timestamp(1706745600, 0), // 2024-02-01 00:00:00
            Timestamp(1717113600, 0), // 2024-05-31 00:00:00
            Timestamp(1704067200, 0), // 2024-01-01 00:00:00
            std::nullopt,
            Timestamp(1736899200, 0), // 2025-01-15 00:00:00
            Timestamp(946598400, 0), // 1999-12-31 00:00:00
            Timestamp(1704067200, 0)}, // 2024-01-01 00:00:00
           TIMESTAMP())});
  assertProjectMatchesVelox(
      {data},
      {"least(5, c0)",
       "greatest(1, c0)",
       "least(c0, c1)",
       "greatest(c0, c1)",
       "least(abs(c0 - c1), abs(c1 - c0))",
       "greatest(c0, c1, 3)",
       "least(c0, c1, c0 + c1)",
       "least(c2, 2)",
       "greatest(c2, c2 * 2)",
       "least(d0, d1)",
       "greatest(d0, 0.0, d1)",
       "least(c0, CAST(NULL AS BIGINT))",
       "greatest(CAST(NULL AS BIGINT), c0, c1)",
       "least(t0, t1)",
       "greatest(t0, t1)",
       "least(IF(c0 >= 4, c0, 999), IF(c1 >= 5, c1, 999))",
       // A NULL constant beside a non-null one: NULL on every row (the
       // folding of the constants must not drop it).
       "least(c0, CAST(NULL AS BIGINT), 5)",
       "greatest(3, CAST(NULL AS BIGINT), c0)",
       "greatest(c0, 1, CAST(NULL AS BIGINT), c1, 2)",
       // DATE and TIMESTAMP constants (a timestamp_D scalar against the
       // TIMESTAMP_DAYS column), TIMESTAMP and REAL columns.
       "greatest(t0, DATE '2024-01-01')",
       "least(t0, DATE '2024-01-01', t1)",
       "least(ts0, ts1)",
       "greatest(ts0, ts1)",
       "greatest(ts0, TIMESTAMP '2024-03-01 00:00:00')",
       "least(ts0, CAST(NULL AS TIMESTAMP), ts1)",
       "least(r0, r1)",
       "greatest(r0, r1)",
       "greatest(r0, CAST(1.5 AS REAL))",
       "least(r0, CAST(NULL AS REAL), r1)"});
}

// Patch 98-rewrites: a constant ARRAY operand of CASE, IF and COALESCE (NULL,
// ARRAY[] or a literal list) is a cudf::list_scalar, so CASE WHEN ... THEN
// NULL ELSE CAST(ARRAY[] AS ARRAY(VARCHAR)) END (telemetry G00564, 29
// queries), THEN NULL ELSE ARRAY[x] (G02058, 15), CASE WHEN CARDINALITY(a) =
// 0 THEN ARRAY['Code not reported'] ELSE a END, IF(CARDINALITY(a) > 0, a,
// NULL) and COALESCE(a, ARRAY[]) (G02231, 25) run on the GPU. The parser has
// no empty array literal, so the trees are built as the Presto plan converter
// builds them: constants over a value vector, or a typed NULL.
TEST_F(CudfFilterProjectTest, caseAndCoalesceWithArrayConstantsRunOnGpu) {
  using Strings = std::vector<std::optional<StringView>>;
  using Ints = std::vector<std::optional<int64_t>>;
  std::vector<std::optional<Strings>> arr = {
      Strings{StringView("a"), StringView("b")},
      Strings{},
      std::nullopt,
      Strings{StringView("c")},
      Strings{std::nullopt, StringView("d")},
      Strings{}};
  std::vector<std::optional<Strings>> arr2 = {
      Strings{StringView("z")},
      std::nullopt,
      Strings{StringView("y")},
      Strings{},
      std::nullopt,
      Strings{StringView("w"), StringView("v")}};
  std::vector<std::optional<Ints>> ints = {
      Ints{1, 2}, Ints{}, std::nullopt, Ints{3}, Ints{std::nullopt}, Ints{}};
  auto data = makeRowVector(
      {"c0", "s", "arr", "arr2", "ints"},
      {makeNullableFlatVector<int64_t>({1, 5, std::nullopt, 7, 2, 9}),
       makeNullableFlatVector<StringView>(
           {"mlops", std::nullopt, "infra", "", "x", "y"}),
       makeNullableArrayVector<StringView>(arr),
       makeNullableArrayVector<StringView>(arr2),
       makeNullableArrayVector<int64_t>(ints)});

  const auto strings = ARRAY(VARCHAR());
  const auto bigints = ARRAY(BIGINT());
  auto field = [](const std::string& name,
                  const TypePtr& type) -> core::TypedExprPtr {
    return std::make_shared<core::FieldAccessTypedExpr>(type, name);
  };
  auto call = [](const TypePtr& type,
                 const std::string& name,
                 std::vector<core::TypedExprPtr> inputs) -> core::TypedExprPtr {
    return std::make_shared<core::CallTypedExpr>(type, std::move(inputs), name);
  };
  auto bigint = [](int64_t value) -> core::TypedExprPtr {
    return std::make_shared<core::ConstantTypedExpr>(BIGINT(), variant(value));
  };
  // ARRAY[], ARRAY['Code not reported'] and NULL as Presto plans them.
  core::TypedExprPtr emptyStrings = std::make_shared<core::ConstantTypedExpr>(
      makeArrayVector<std::string>({std::vector<std::string>{}}));
  core::TypedExprPtr codeNotReported =
      std::make_shared<core::ConstantTypedExpr>(
          makeArrayVector<std::string>(
              {std::vector<std::string>{"Code not reported"}}));
  core::TypedExprPtr nullStrings = std::make_shared<core::ConstantTypedExpr>(
      strings, variant::null(TypeKind::ARRAY));
  core::TypedExprPtr emptyInts = std::make_shared<core::ConstantTypedExpr>(
      makeArrayVector<int64_t>({std::vector<int64_t>{}}));
  core::TypedExprPtr nullInts = std::make_shared<core::ConstantTypedExpr>(
      bigints, variant::null(TypeKind::ARRAY));

  auto lt4 = call(BOOLEAN(), "lt", {field("c0", BIGINT()), bigint(4)});
  auto cardinality = call(BIGINT(), "cardinality", {field("arr", strings)});
  std::vector<core::TypedExprPtr> projections = {
      // CASE WHEN c0 < 4 THEN NULL ELSE CAST(ARRAY[] AS ARRAY(VARCHAR)) END
      call(strings, "switch", {lt4, nullStrings, emptyStrings}),
      // CASE WHEN c0 < 4 THEN NULL ELSE ARRAY[s] END
      call(
          strings,
          "switch",
          {lt4,
           nullStrings,
           call(strings, "array_constructor", {field("s", VARCHAR())})}),
      // CASE WHEN CARDINALITY(arr) = 0 THEN ARRAY['Code not reported'] ELSE
      // arr END
      call(
          strings,
          "switch",
          {call(BOOLEAN(), "eq", {cardinality, bigint(0)}),
           codeNotReported,
           field("arr", strings)}),
      // IF(CARDINALITY(arr) > 0, arr, NULL)
      call(
          strings,
          "if",
          {call(BOOLEAN(), "gt", {cardinality, bigint(0)}),
           field("arr", strings),
           nullStrings}),
      // CASE WHEN c0 < 4 THEN arr END
      call(strings, "switch", {lt4, field("arr", strings)}),
      // CASE WHEN c0 < 4 THEN ARRAY[] ELSE ARRAY['Code not reported'] END
      call(strings, "switch", {lt4, emptyStrings, codeNotReported}),
      // COALESCE(arr, ARRAY[])
      call(strings, "coalesce", {field("arr", strings), emptyStrings}),
      // COALESCE(arr, ARRAY['Code not reported'])
      call(strings, "coalesce", {field("arr", strings), codeNotReported}),
      // CARDINALITY(COALESCE(arr, ARRAY[]))
      call(
          BIGINT(),
          "cardinality",
          {call(strings, "coalesce", {field("arr", strings), emptyStrings})}),
      // COALESCE(arr, arr2)
      call(
          strings,
          "coalesce",
          {field("arr", strings), field("arr2", strings)}),
      // COALESCE(arr, arr2, ARRAY[])
      call(
          strings,
          "coalesce",
          {field("arr", strings), field("arr2", strings), emptyStrings}),
      // CASE WHEN c0 < 4 THEN NULL ELSE CAST(ARRAY[] AS ARRAY(BIGINT)) END
      call(bigints, "switch", {lt4, nullInts, emptyInts}),
      // COALESCE(ints, ARRAY[])
      call(bigints, "coalesce", {field("ints", bigints), emptyInts}),
      // CARDINALITY(CASE WHEN c0 < 4 THEN ints END)
      call(
          BIGINT(),
          "cardinality",
          {call(bigints, "switch", {lt4, field("ints", bigints)})}),
  };
  std::vector<std::string> names;
  for (size_t i = 0; i < projections.size(); ++i) {
    names.push_back(fmt::format("p{}", i));
  }
  auto plan = PlanBuilder()
                  .values({data})
                  .addNode([&](auto nodeId, auto source) {
                    return std::make_shared<core::ProjectNode>(
                        nodeId, names, projections, source);
                  })
                  .planNode();
  // The fixture allows no CPU fallback: the project runs on the GPU.
  assertPlanMatchesVelox(plan);
}

// Patch 98-rewrites: the SQL shapes CudfExpressionSelectionTest.
// complexConstantsFallBack declined before, against the CPU: a literal ARRAY
// (folded from its array_constructor) as a branch of IF beside another
// literal or a computed array, as the THEN of a CASE without ELSE (the ELSE a
// NULL list scalar), as the fallback of COALESCE, and COALESCE over two
// computed arrays.
TEST_F(CudfFilterProjectTest, conditionalsWithArrayLiteralsRunOnGpu) {
  auto data = makeRowVector(
      {"c0", "s"},
      {makeNullableFlatVector<int64_t>({1, -5, std::nullopt, 7, 0, 9}),
       makeNullableFlatVector<StringView>(
           {"a-b", std::nullopt, "x_y", "", "p-q_r", "z"})});
  assertProjectMatchesVelox(
      {data},
      {"if(c0 > 0, ARRAY[0], ARRAY[-1, 0, 1])",
       "if(c0 > 0, split(s, '-'), ARRAY['x'])",
       "if(c0 > 0, ARRAY['x'], split(s, '-'))",
       "case when c0 > 0 then ARRAY[0] end",
       "case when c0 > 0 then ARRAY['x', 'y'] end",
       "coalesce(split(s, '-'), ARRAY['x', 'y'])",
       "coalesce(split(s, '-'), split(s, '_'))",
       "cardinality(if(c0 > 0, ARRAY[0], ARRAY[-1, 0, 1]))",
       "cardinality(coalesce(split(s, '-'), ARRAY['x', 'y']))"});
}

// Patch 98-strings: strpos with a constant or a column substring runs on the
// GPU as cudf::strings::find + 1: the 1-based code point position, 0 when
// absent, 1 for an empty substring, NULL when either side is.
TEST_F(CudfFilterProjectTest, strposRunsOnGpu) {
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeNullableFlatVector<StringView>(
           {"storage_partitions",
            "a,b,,c",
            "",
            "h\xc3\xa9llo w\xc3\xb6rld",
            std::nullopt,
            "no match here",
            ",x,",
            "aaa"}),
       makeNullableFlatVector<StringView>(
           {"partitions",
            ",",
            "",
            "w\xc3\xb6rld",
            "x",
            std::nullopt,
            ",",
            "aa"})});
  assertProjectMatchesVelox(
      {data},
      {"strpos(c0, c1)",
       "strpos(c0, 'a')",
       "strpos(c0, '')",
       "strpos(c0, ',') > 0",
       "strpos(lower(c0), 'storage')",
       "coalesce(strpos(c0, 'x'), -1)",
       "strpos(concat(',', coalesce(c0, ''), ','), "
       "concat(',', coalesce(c1, ''), ','))"});
}

// Patch 98-strings: regexp_extract with a constant pattern, without a group
// (the whole match) or with a constant group every match captures, runs on
// the GPU through the Java-to-cuDF translation of regexp_like: NULL for a
// NULL string and for no match.
TEST_F(CudfFilterProjectTest, regexpExtractRunsOnGpu) {
  auto data = makeRowVector(
      {"c0"},
      {makeNullableFlatVector<StringView>(
          {"123abc",
           "ardnet-v12",
           "2024-06-01 rest",
           "",
           std::nullopt,
           "no digits",
           "MMA 456 x",
           "see AVDRIS-77 and avdris-78",
           "r12.3 release",
           "abc",
           // A final newline, before which cuDF's '$' would match where RE2's
           // does not; the translation emits \Z.
           "ardnet-v12\n",
           "v7\n"})});
  assertProjectMatchesVelox(
      {data},
      {"regexp_extract(c0, '^(\\d{3})', 1)",
       "regexp_extract(c0, '(ardnet)', 1)",
       "regexp_extract(c0, '^([0-9]{4}-[0-9]{1,2}-[0-9]{1,2})', 1)",
       "regexp_extract(c0, '^[a-z]+')",
       "regexp_extract(c0, '\\d+', 0)",
       "regexp_extract(c0, '(?i)(avdris-\\d+)', 1)",
       "regexp_extract(c0, '^r(\\d+)[._]\\d', 1)",
       "regexp_extract(c0, 'v\\d+$')",
       "regexp_extract(c0, '^(\\w+)\\s(\\d+)', 2)",
       "coalesce(regexp_extract(c0, '(ardnet)', 1), 'none')",
       "regexp_extract(replace(c0, 'MMA ', ''), '^(\\d{3})', 1)",
       "length(regexp_extract(c0, '(abc)', 1)) > 0"});
}

// Patch 131: regexp_extract_all(string, constant pattern[, constant group])
// runs on the GPU through cudf::strings::findall: every match of the pattern
// (group 0: two arguments or ', 0') or the capture of a one-group pattern
// every match takes (group 1); an EMPTY array for a string without a match
// and NULL for a NULL string, as re2ExtractAll gives on the CPU. The
// telemetry's shapes: '(athnet)', '(\-partn)' and '(net_sa)' with group 1
// under cardinality(..) > 0 and CROSS JOIN UNNEST, and the two-argument
// '(safety)' over upper(coalesce(x, '')) under contains(.., 'DAT-15936'),
// which never matches. The CPU is the oracle for every projection and the
// GPU arrays are pinned for the two telemetry forms. Declined, and so
// refused under allowCpuFallback=false: two or more groups with a group
// asked for (no strided gather), an optional group (NULL on the CPU, '' in
// cuDF), a pattern that can match the empty string (the engines advance
// differently past one) and a counted repeat above cuDF's limit of 999,
// which the translator copies and cuDF rejects at the plan-time compile
// (RE2 takes {1000}, so this row is placement only).
TEST_F(CudfFilterProjectTest, regexpExtractAllRunsOnGpu) {
  auto data = makeRowVector(
      {"c0"},
      {makeNullableFlatVector<std::string>(
          {"s0_partner",
           "labels-partner",
           "athnet-x athnet",
           "release-m5-pipeline",
           "SAFETY-X",
           "safety-x",
           "  123a   2b   14m  ",
           "no digits",
           "",
           std::nullopt,
           "see AVDRIS-77 and avdris-78",
           "v7\n",
           "ardnet-v12\n"})});
  assertProjectMatchesVelox(
      {data},
      {"regexp_extract_all(c0, '(athnet)', 1)",
       "regexp_extract_all(c0, '(\\-partn)', 1)",
       "regexp_extract_all(c0, '(net_sa)', 1)",
       "regexp_extract_all(c0, '(safety)')",
       "regexp_extract_all(upper(coalesce(c0, '')), '(safety)')",
       "contains(regexp_extract_all(upper(coalesce(c0, '')), '(safety)'), "
       "'DAT-15936')",
       "cardinality(regexp_extract_all(c0, '(athnet)', 1)) > 0",
       "regexp_extract_all(c0, '(\\d+)([a-z]+)')",
       "regexp_extract_all(c0, '[0-9]+')",
       "regexp_extract_all(c0, '\\d+', 0)",
       "regexp_extract_all(c0, '(?i)(avdris-\\d+)', 1)",
       "regexp_extract_all(c0, 'v\\d+$')",
       "regexp_extract_all(c0, '^([a-z]+)', 1)",
       "element_at(regexp_extract_all(c0, '([0-9]+)', 1), 1)"});

  // The GPU arrays of the two telemetry forms: '(athnet)' matches twice on
  // one row and nowhere else (an empty array, NULL for the NULL row); the
  // upper-cased subject never matches '(safety)', so every row is an empty
  // array (the NULL row is '' after coalesce) and contains() is false.
  using Elements = std::vector<std::optional<std::string>>;
  std::vector<std::optional<Elements>> athnet(13, Elements{});
  athnet[2] = Elements{"athnet", "athnet"};
  athnet[9] = std::nullopt;
  const std::vector<std::optional<Elements>> noMatch(13, Elements{});
  auto pinned = runPlan(
      PlanBuilder(pool())
          .values({data})
          .project(
              {"regexp_extract_all(c0, '(athnet)', 1)",
               "regexp_extract_all(upper(coalesce(c0, '')), '(safety)')",
               "contains(regexp_extract_all(upper(coalesce(c0, '')), "
               "'(safety)'), 'DAT-15936')"})
          .planNode());
  ASSERT_EQ(pinned->childrenSize(), 3);
  facebook::velox::test::assertEqualVectors(
      makeNullableArrayVector<std::string>(athnet), pinned->childAt(0));
  facebook::velox::test::assertEqualVectors(
      makeNullableArrayVector<std::string>(noMatch), pinned->childAt(1));
  facebook::velox::test::assertEqualVectors(
      makeFlatVector<bool>(13, [](vector_size_t) { return false; }),
      pinned->childAt(2));

  // The G14605 shape: the array feeds CudfUnnest.
  assertPlanMatchesVelox(
      PlanBuilder(pool())
          .values({data})
          .project({"regexp_extract_all(c0, '(athnet)', 1) AS a", "c0"})
          .unnest({"c0"}, {"a"})
          .planNode());

  // The declined shapes stay on the CPU.
  for (const auto* sql :
       {"regexp_extract_all(c0, '(\\d+)([a-z]+)', 1)",
        "regexp_extract_all(c0, '(a)?b', 1)",
        "regexp_extract_all(c0, 'a*')",
        "regexp_extract_all(c0, '(a){1000}', 1)"}) {
    SCOPED_TRACE(sql);
    auto plan = PlanBuilder(pool()).values({data}).project({sql}).planNode();
    VELOX_ASSERT_THROW(runPlan(plan), "Replacement with cuDF operator failed");
  }
}

// Patch 131: try_cast(from_unixtime(cast(e as double)) as timestamp with time
// zone) runs on the GPU as the plain cast when the integer expression e has
// an interval within 9,223,372,036 s (the year 2262, the nanosecond unit's
// bound, below pack()'s range and toGMT()'s year range): on such rows the
// CPU's TRY_CAST and CAST agree, since no check can fail in a UTC session,
// and the GPU takes the cast in a UTC session alone (an unset session zone
// reads as UTC on both sides). The telemetry's shape (G12150's predicate with
// its America/Los_Angeles window) over session-id-like strings: the try and
// the plain cast equal bit for bit, the compares equal the CPU and are
// pinned. The four strings from_base rejects are left out (the raise path is
// the Patch 128 tests' matter).
TEST_F(
    CudfFilterProjectTest,
    tryCastFromUnixtimeToTimestampWithTimeZoneRunsOnGpu) {
  auto data = makeRowVector(
      {"c0"},
      {makeNullableFlatVector<std::string>(
          {"fc2b08c0-0000-4000-8000-000000000000",
           "fc2b08b1-0000-4000-8000-000000000000",
           "fc7a22b2-0000-4000-8000-000000000000",
           "FC7A22B3-0000-4000-8000-000000000000",
           "fcc93cb4-0000-4000-8000-000000000000",
           "fcc93cc5-0000-4000-8000-000000000000",
           "abcdef06-0000-4000-8000-000000000000",
           "00000007-0000-4000-8000-000000000000",
           "fffffff8-0000-4000-8000-000000000000",
           "ffffffffffffffff",
           "fc80000",
           "+fc7a22b",
           "-fc7a22b",
           std::nullopt})});
  const std::string instant =
      "from_unixtime(cast(1261890688 + 2 * from_base(substr(c0, 1, 7), 16) + "
      "194 as double))";
  const std::string tryCast =
      "try_cast(" + instant + " as timestamp with time zone)";
  const std::string plainCast =
      "cast(" + instant + " as timestamp with time zone)";
  const std::vector<std::string> projections{
      tryCast + " AS t",
      plainCast + " AS c",
      tryCast +
          " >= cast('2011-07-13 16:23:58 America/Los_Angeles' as timestamp "
          "with time zone) AS ge",
      tryCast +
          " < cast('2011-08-04 16:23:58 America/Los_Angeles' as timestamp "
          "with time zone) AS lt"};
  assertProjectMatchesVelox({data}, projections);
  auto result = runPlan(
      PlanBuilder(pool()).values({data}).project(projections).planNode());
  ASSERT_EQ(result->childrenSize(), 4);
  assertPackedValuesEqual(result->childAt(1), result->childAt(0));
  // The instants are 1261890882 + 2 * from_base(prefix, 16) seconds:
  // 2009-12-27 for 0000000, 2011-01-14 for +fc7a22, 2008-12-09 for -fc7a22
  // and 2021 to 2027 for the rest; the window's edges are 2011-07-13 and
  // 2011-08-04, 23:23:58 UTC.
  facebook::velox::test::assertEqualVectors(
      makeNullableFlatVector<bool>(
          {true,
           true,
           true,
           true,
           true,
           true,
           true,
           false,
           true,
           true,
           true,
           false,
           false,
           std::nullopt}),
      result->childAt(2));
  facebook::velox::test::assertEqualVectors(
      makeNullableFlatVector<bool>(
          {false,
           false,
           false,
           false,
           false,
           false,
           false,
           true,
           false,
           false,
           false,
           true,
           true,
           std::nullopt}),
      result->childAt(3));
}

// Patch 131: Presto's m['k'] is subscript(m, 'k'); over a constant-key MAP
// constructor it is the lookup element_at folds to (Patch 98-arrays): the
// value's expression for a key the map holds, a typed NULL for one it lacks
// (NULL on the Velox CPU too, SubscriptUtil.cpp, where Presto Java would
// raise). G15601's forms: the lookup compared with a constant and under
// json_extract_scalar(.., '$.TestStudioJobID') IS NULL over program names
// that are no JSON; the element_at form beside it.
TEST_F(CudfFilterProjectTest, mapSubscriptFoldRunsOnGpu) {
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeNullableFlatVector<std::string>(
           {"maglev.nvda.ai:443",
            std::nullopt,
            "{\"TestStudioJobID\": \"j-17\"}",
            "",
            "mlops"}),
       makeNullableFlatVector<std::string>(
           {"alpamayo", "mlops", std::nullopt, "p", ""})});
  const std::string twoKeys =
      "map(ARRAY['program', 'project'], ARRAY[c0, c1])";
  const std::string oneKey = "map(ARRAY['program'], ARRAY[c0])";
  assertProjectMatchesVelox(
      {data},
      {twoKeys + "['program']",
       twoKeys + "['project']",
       twoKeys + "['missing']",
       twoKeys + "['program'] = 'maglev.nvda.ai:443'",
       "json_extract_scalar(" + oneKey +
           "['program'], '$.TestStudioJobID') is null",
       "element_at(" + oneKey + ", 'program')"});
}

// Patch 131: each of the five switches keeps its shape on the CPU as before
// Patch 131, so a projection over it is refused under allowCpuFallback=false
// (the connector's reason text is the selection and scan tests' matter);
// back on, the same projections run and equal the CPU.
TEST_F(CudfFilterProjectTest, patch131SwitchesOffStayOnCpu) {
  auto data = makeRowVector(
      {"d", "s"},
      {makeNullableFlatVector<double>({1.5, 130.0, -1.5, std::nullopt}),
       makeNullableFlatVector<std::string>(
           {"fc2b08c0-0000-4000-8000-000000000000",
            "fc80000",
            "-fc7a22b",
            std::nullopt})});
  auto& config = cudf_velox::CudfConfig::getInstance();
  const std::vector<std::pair<bool*, std::string>> shapes{
      {&config.doubleToVarcharCastEnabled, "cast(d as varchar)"},
      {&config.regexpExtractAllEnabled, "regexp_extract_all(s, '(a)', 1)"},
      {&config.regexClassEscapedHyphenEnabled, "regexp_like(s, '[a\\-z]')"},
      {&config.mapSubscriptRewriteEnabled, "map(ARRAY['p'], ARRAY[s])['p']"},
      {&config.tryCastToTimestampWithTimeZoneRewriteEnabled,
       "try_cast(from_unixtime(cast(1261890688 + 2 * from_base(substr(s, 1, "
       "7), 16) + 194 as double)) as timestamp with time zone)"}};
  std::vector<std::string> projections;
  for (const auto& shape : shapes) {
    bool* flag = shape.first;
    const std::string& sql = shape.second;
    SCOPED_TRACE(sql);
    projections.push_back(sql);
    const bool saved = *flag;
    SCOPE_EXIT {
      *flag = saved;
    };
    *flag = false;
    auto plan = PlanBuilder(pool()).values({data}).project({sql}).planNode();
    VELOX_ASSERT_THROW(runPlan(plan), "Replacement with cuDF operator failed");
  }
  // Every switch is restored above: the same shapes run on the GPU.
  assertProjectMatchesVelox({data}, projections);
}

// Patch 98-strings: regexp_replace with a constant pattern that cannot match
// the empty string and a constant replacement (none removes the matches; "$d"
// refers to a group) runs on the GPU: every match replaced, NULL for a NULL
// string.
TEST_F(CudfFilterProjectTest, regexpReplaceRunsOnGpu) {
  auto data = makeRowVector(
      {"c0"},
      {makeNullableFlatVector<StringView>(
          {"ssr/front_camera.mp4",
           "rear.mcap",
           "00000000000000af",
           "a  b   c",
           "",
           std::nullopt,
           " Test: some title",
           "trail___",
           "url=\"https://x.y/z\" ok",
           "no change",
           "SEH_ERROR_CODE_FOO SEH_ERROR_CODE_BAR",
           "v12",
           // A final newline, before which cuDF's '$' would match where RE2's
           // does not; the translation emits \Z.
           "ssr/x.mp4\n",
           "trail___\n",
           "v12\n"})});
  assertProjectMatchesVelox(
      {data},
      {"regexp_replace(regexp_replace(c0, '^ssr/', ''), '\\.(mp4|mcap)$', '')",
       "regexp_replace(c0, '^0+', '')",
       "regexp_replace(c0, '\\s+', '')",
       "regexp_replace(c0, ' {2,}', ' ')",
       "regexp_replace(trim(c0), '(?i)^test\\s*:\\s*', '')",
       "regexp_replace(c0, '_+$')",
       "regexp_replace(c0, '^_+|_+$', '')",
       "regexp_replace(c0, '[^a-z0-9]+', '_')",
       "regexp_replace(c0, 'SEH_ERROR_CODE_', '')",
       "regexp_replace(c0, '^v', '')",
       "regexp_replace(c0, '(\"https?://[^\"]*\")', '<$1>')",
       "regexp_replace(c0, '^(\\w+)=(.*)$', '$2 is $1')",
       "regexp_replace(c0, '(\\d+)', '[$0]')",
       "coalesce(regexp_replace(c0, '^ssr/', ''), 'none')",
       "length(regexp_replace(c0, '\\s+', '')) > 0"});
}

// Patch 98-strings: the two-argument split runs on the GPU
// (cudf::strings::split_record without a limit): empty fields kept, the
// empty string one empty field, NULL for a NULL string.
TEST_F(CudfFilterProjectTest, splitWithoutLimitRunsOnGpu) {
  auto data = makeRowVector(
      {"c0"},
      {makeNullableFlatVector<StringView>(
          {"a,b,c",
           "a,,b",
           ",lead",
           "trail,",
           "",
           std::nullopt,
           "nodelim",
           " a|B|c ",
           "x__y__z",
           ",,"})});
  assertProjectMatchesVelox(
      {data},
      {"split(c0, ',')",
       "split(upper(trim(c0)), '|')",
       "split(c0, '__')",
       "element_at(split(c0, ','), 2)",
       "split(coalesce(c0, ''), ';')"});
}

// Patch 98-strings: to_hex(to_big_endian_64(x)), the 16 upper-case hex digits
// of a BIGINT's big-endian bytes, runs on the GPU as the one function
// to_hex_big_endian_64(x) that simplifyForCudf() rewrites it to (the
// VARBINARY between the two Presto functions has no GPU form).
// Patch 130: to_hex(VARBINARY) and the digests have GPU forms now; this fused
// function stays for the integers_to_hex path (hashingFunctionsRunOnGpu).
TEST_F(CudfFilterProjectTest, toHexBigEndian64RunsOnGpu) {
  auto data = makeRowVector(
      {"c0"},
      {makeNullableFlatVector<int64_t>(
          {0,
           1,
           175,
           4096,
           -1,
           std::numeric_limits<int64_t>::max(),
           std::numeric_limits<int64_t>::min(),
           std::nullopt,
           0x0123456789abcdefLL,
           -256})});
  // The rewrite itself, on the parsed tree.
  {
    auto untyped = parse::DuckSqlExpressionsParser(parse::ParseOptions{})
                       .parseExpr("to_hex(to_big_endian_64(c0))");
    auto typed =
        core::Expressions::inferTypes(untyped, asRowType(data->type()), pool());
    const auto simplified = cudf_velox::simplifyForCudf(typed);
    EXPECT_NE(
        simplified->toString().find("to_hex_big_endian_64"), std::string::npos)
        << "not rewritten: " << simplified->toString();
  }
  assertProjectMatchesVelox(
      {data},
      {"to_hex(to_big_endian_64(c0))",
       "lower(to_hex(to_big_endian_64(c0)))",
       "regexp_replace(lower(to_hex(to_big_endian_64(c0))), '^0+', '')",
       // NULL for the NULL row: concat propagates a NULL input.
       "concat('0x', regexp_replace(lower(to_hex(to_big_endian_64(c0))), "
       "'^0+', ''))",
       "length(to_hex(to_big_endian_64(c0)))"});
}

// Patch 130: to_utf8, md5, sha256, to_hex and crc32 over Presto's types run on
// the GPU (prestosql/HashFunctions.h): the telemetry's digest chains
// to_hex(sha256|md5(to_utf8(x))) compared with a constant or prefix-compared
// after substr (classes S and M2), the bare md5 grouping key (M1) and the
// crc32(to_utf8(coalesce(x, ''))) % 128 bucket (C). The CPU is the oracle for
// every projection, and the GPU rows are also pinned to literal digests from
// Python's hashlib and zlib (the CPU test's own vectors hashme, Infinity and
// '' among them), so a shared wrong oracle cannot pass. The rows cover NULL,
// '', a two-byte UTF-8 character, an embedded NUL, 65 and 100 bytes (past one
// 64-byte block), bytes that are no UTF-8 at all, and the kit's session id.
TEST_F(CudfFilterProjectTest, hashingFunctionsRunOnGpu) {
  const std::string sessionId = "cedf3830-185d-4085-87d4-2ec01b87cf90";
  // c0: the VARCHAR arguments of to_utf8. c1: the same bytes as VARBINARY,
  // with the raw bytes FF 00 E9 C3 A9 in slot 1 (c0's NULL) and NULL in slot
  // 3 (c0's Infinity), so that the VARBINARY-input functions see a NULL row
  // and a non-UTF-8 row.
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeNullableFlatVector<std::string>(
           {"",
            std::nullopt,
            "hashme",
            "Infinity",
            "\xc3\xa9",
            std::string("\0\x01", 2),
            std::string(65, 'a'),
            std::string(100, 'x'),
            sessionId,
            "mlops",
            "123456789"}),
       makeNullableFlatVector<std::string>(
           {"",
            std::string("\xff\x00\xe9\xc3\xa9", 5),
            "hashme",
            std::nullopt,
            "\xc3\xa9",
            std::string("\0\x01", 2),
            std::string(65, 'a'),
            std::string(100, 'x'),
            sessionId,
            "mlops",
            "123456789"},
           VARBINARY())});
  assertProjectMatchesVelox(
      {data},
      {"to_utf8(c0)",
       "md5(to_utf8(c0))",
       "sha256(to_utf8(c0))",
       "to_hex(md5(to_utf8(c0)))",
       "to_hex(sha256(to_utf8(c0)))",
       "crc32(to_utf8(c0))",
       "crc32(to_utf8(coalesce(c0, ''))) % 128",
       "substr(to_hex(md5(to_utf8(c0))), 1, 2) < '16'",
       "substr(to_hex(sha256(to_utf8(c0))), 1, 1) < '4'",
       "length(to_hex(sha256(to_utf8(c0))))",
       "lower(to_hex(md5(to_utf8(c0))))",
       // The former CPU pin of the selection test.
       "to_hex(to_utf8(c0))",
       // The M1 outer compare's shape.
       "concat(c0, ':', to_hex(md5(to_utf8(c0))))",
       "md5(c1)",
       "sha256(c1)",
       "to_hex(c1)",
       "crc32(c1)",
       "to_hex(md5(c1))"});

  // The literal digests: Python hashlib.md5 / sha256 hexdigest() upper-cased,
  // zlib.crc32, bytes.hex() upper-cased. The GPU rows, not the oracle's.
  const auto hexRepeat = [](const std::string& pair, int count) {
    std::string out;
    for (int i = 0; i < count; ++i) {
      out += pair;
    }
    return out;
  };
  // The 36 bytes of the session id, two hex digits each.
  const std::string sessionIdHex =
      "63656466333833302D313835642D343038352D38"
      "3764342D326563303162383763663930";
  auto pinned = runPlan(
      PlanBuilder(pool())
          .values({data})
          .project(
              {"to_hex(md5(to_utf8(c0)))",
               "to_hex(sha256(to_utf8(c0)))",
               "crc32(to_utf8(c0))",
               "to_hex(to_utf8(c0))",
               "to_hex(c1)",
               "crc32(c1)",
               "to_hex(md5(c1))"})
          .planNode());
  ASSERT_EQ(pinned->childrenSize(), 7);
  facebook::velox::test::assertEqualVectors(
      makeNullableFlatVector<std::string>(
          {"D41D8CD98F00B204E9800998ECF8427E",
           std::nullopt,
           "533F6357E0210E67D91F651BC49E1278",
           "EB2AC5B04180D8D6011A016AEB8F75B3",
           "66DDCD97CFDEABB2F6FB8A999B4BC76F",
           "441077CC9E57554DD476BDFB8B8B8102",
           "C743A45E0D2E6A95CB859ADAE0248435",
           "AED563ECAFB4BCC5654C597A421547B2",
           "BD97CF43C82A16A17789B0F6B550EE3F",
           "C08C77D395FCE7A6AB3B241BD57A3939",
           "25F9E794323B453885F5181F1B624D0B"}),
      pinned->childAt(0));
  facebook::velox::test::assertEqualVectors(
      makeNullableFlatVector<std::string>(
          {"E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855",
           std::nullopt,
           "02208B9403A87DF9F4ED6B2EE2657EFAA589026B4CCE9ACCC8E8A5BF3D693C86",
           "D0067CAD9A63E0813759A2BB841051CA73570C0DA2E08E840A8EB45DB6A7A010",
           "4A99557E4033C3539DE2EB65472017CAD5F9557F7A0625A09F1C3F6E2BA69C4C",
           "B413F47D13EE2FE6C845B2EE141AF81DE858DF4EC549A58B7970BB96645BC8D2",
           "635361C48BB9EAB14198E76EA8AB7F1A41685D6AD62AA9146D301D4F17EB0AE0",
           "09ECB6EBC8BCEFC733F6F2EC44F791ABEED6A99EDF0CC31519637898AEBD52D8",
           "7C7F7DDF1B37A3123D3774A4D6A0B8373DB14F9B2760AC34B82E66DEC4642CF0",
           "DE75F24335D8115EECA6B04B0FC32F68F6ADE13D7C6305BE2FE347EBF7F5BF04",
           "15E2B0D3C33891EBB0F1EF609EC419420C20E320CE94C65FBC8C3312448EB225"}),
      pinned->childAt(1));
  facebook::velox::test::assertEqualVectors(
      makeNullableFlatVector<int64_t>(
          {0,
           std::nullopt,
           603'088'830,
           1'015'270'809,
           235'179'326,
           920'527'465,
           4'081'037'149,
           1'577'999'759,
           3'823'556'897,
           1'942'542'647,
           3'421'780'262}),
      pinned->childAt(2));
  facebook::velox::test::assertEqualVectors(
      makeNullableFlatVector<std::string>(
          {"",
           std::nullopt,
           "686173686D65",
           "496E66696E697479",
           "C3A9",
           "0001",
           hexRepeat("61", 65),
           hexRepeat("78", 100),
           sessionIdHex,
           "6D6C6F7073",
           "313233343536373839"}),
      pinned->childAt(3));
  facebook::velox::test::assertEqualVectors(
      makeNullableFlatVector<std::string>(
          {"",
           "FF00E9C3A9",
           "686173686D65",
           std::nullopt,
           "C3A9",
           "0001",
           hexRepeat("61", 65),
           hexRepeat("78", 100),
           sessionIdHex,
           "6D6C6F7073",
           "313233343536373839"}),
      pinned->childAt(4));
  facebook::velox::test::assertEqualVectors(
      makeNullableFlatVector<int64_t>(
          {0,
           3'853'010'047,
           603'088'830,
           std::nullopt,
           235'179'326,
           920'527'465,
           4'081'037'149,
           1'577'999'759,
           3'823'556'897,
           1'942'542'647,
           3'421'780'262}),
      pinned->childAt(5));
  facebook::velox::test::assertEqualVectors(
      makeNullableFlatVector<std::string>(
          {"D41D8CD98F00B204E9800998ECF8427E",
           "B9E30D5C9710AC83CDA7650BA20AE203",
           "533F6357E0210E67D91F651BC49E1278",
           std::nullopt,
           "66DDCD97CFDEABB2F6FB8A999B4BC76F",
           "441077CC9E57554DD476BDFB8B8B8102",
           "C743A45E0D2E6A95CB859ADAE0248435",
           "AED563ECAFB4BCC5654C597A421547B2",
           "BD97CF43C82A16A17789B0F6B550EE3F",
           "C08C77D395FCE7A6AB3B241BD57A3939",
           "25F9E794323B453885F5181F1B624D0B"}),
      pinned->childAt(6));
}

// Patch 130: the M1 shape (G02125 G03201 G04419), GROUP BY c_type,
// MD5(TO_UTF8(c_codec_data)) with TO_HEX of the key after the aggregation: a
// bare md5(to_utf8(x)) as a VARBINARY grouping key computed in one
// FilterProject, hashed by the aggregation, then to_hex applied to the key.
// The 16 digest bytes hold NUL bytes and invalid UTF-8; they flow as a cuDF
// STRING column through CudfGroupby and the Arrow re-import, which relabels
// the format to binary and does not validate UTF-8. One group per distinct
// digest; the NULL inputs are one group with a NULL key, whose to_hex is
// NULL. Equal to the CPU.
TEST_F(CudfFilterProjectTest, md5GroupingKeyRunsOnGpu) {
  auto data = makeRowVector(
      {"c0", "c2"},
      {makeNullableFlatVector<std::string>(
           {"mlops",
            "",
            std::nullopt,
            "alpamayo",
            "mlops",
            std::nullopt,
            "",
            "\xc3\xa9",
            "cedf3830-185d-4085-87d4-2ec01b87cf90",
            "hashme"}),
       makeFlatVector<int64_t>({1, 1, 1, 2, 2, 2, 1, 2, 1, 2})});
  // The key alone: seven groups, the NULL key (two rows) sorted last.
  auto byKey =
      PlanBuilder(pool())
          .values({data})
          .project({"md5(to_utf8(c0)) AS k", "c0", "c2"})
          .singleAggregation({"k"}, {"count(1) AS n", "arbitrary(c0) AS v"})
          .project({"to_hex(k) AS d", "n", "v"})
          .orderBy({"d ASC NULLS LAST"}, false)
          .planNode();
  auto grouped = runPlan(byKey);
  ASSERT_EQ(grouped->size(), 7);
  EXPECT_TRUE(grouped->childAt(0)->isNullAt(6));
  EXPECT_EQ(grouped->childAt(1)->as<SimpleVector<int64_t>>()->valueAt(6), 2);
  assertPlanMatchesVelox(byKey);
  // The key beside a column, GROUP BY c2, k: nine groups.
  auto byTypeAndKey =
      PlanBuilder(pool())
          .values({data})
          .project({"md5(to_utf8(c0)) AS k", "c0", "c2"})
          .singleAggregation(
              {"c2", "k"}, {"count(1) AS n", "arbitrary(c0) AS v"})
          .project({"c2", "to_hex(k) AS d", "n", "v"})
          .orderBy({"c2 ASC NULLS LAST", "d ASC NULLS LAST"}, false)
          .planNode();
  EXPECT_EQ(runPlan(byTypeAndKey)->size(), 9);
  assertPlanMatchesVelox(byTypeAndKey);
}

// Patch 130: cudf.hashing_functions_enabled=false keeps the five functions on
// the CPU as before Patch 130, so a projection over any of them is refused
// under allowCpuFallback=false; back on, the same projections run.
TEST_F(CudfFilterProjectTest, hashingFunctionsSwitchOffStaysOnCpu) {
  auto data = makeRowVector(
      {"c0"},
      {makeNullableFlatVector<std::string>({"hashme", std::nullopt, ""})});
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto saved = config.hashingFunctionsEnabled;
  SCOPE_EXIT {
    config.hashingFunctionsEnabled = saved;
  };
  config.hashingFunctionsEnabled = false;
  for (const auto* sql :
       {"to_hex(md5(to_utf8(c0)))",
        "to_hex(sha256(to_utf8(c0)))",
        "crc32(to_utf8(c0))",
        "to_utf8(c0)"}) {
    SCOPED_TRACE(sql);
    auto plan = PlanBuilder(pool()).values({data}).project({sql}).planNode();
    VELOX_ASSERT_THROW(runPlan(plan), "Replacement with cuDF operator failed");
  }
  config.hashingFunctionsEnabled = true;
  assertProjectMatchesVelox(
      {data}, {"to_hex(md5(to_utf8(c0)))", "crc32(to_utf8(c0))"});
}

// Patch 98-strings: concat gives NULL for a NULL input, as Presto and the CPU
// do; the GPU form used to concatenate nulls as empty strings, which turned
// the telemetry's concat('0x', regexp_replace(lower(to_hex(to_big_endian_64(
// code))), '^0+', '')) into '0x' for a NULL code.
TEST_F(CudfFilterProjectTest, concatOfNullInputIsNull) {
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeNullableFlatVector<StringView>({"a", std::nullopt, "", "d", "e"}),
       makeNullableFlatVector<StringView>(
           {"x", "y", std::nullopt, std::nullopt, ""})});
  assertProjectMatchesVelox(
      {data},
      {"concat(c0, c1)",
       "concat('0x', c0)",
       "concat(c0, '-', c1, '!')",
       "coalesce(concat(c0, c1), 'none')",
       // A NULL constant argument: NULL on every row (ConcatFunction keeps
       // it apart from the literal strings).
       "concat(c0, CAST(NULL AS VARCHAR))",
       "concat(CAST(NULL AS VARCHAR), c0, '!')"});
}

// Patch 98-strings: the split_part shapes of the fallback inventory of
// 2026-11-08 (the ',' and '[' delimiters, fields 1 to 3) run on the GPU
// through patch 82's SplitPartFunction; the inventory's build predates that
// patch, so the shapes are pinned here.
TEST_F(CudfFilterProjectTest, splitPartInventoryShapesRunOnGpu) {
  auto data = makeRowVector(
      {"c0"},
      {makeNullableFlatVector<StringView>(
          {"alice@x.test, Bob@y.test",
           "name[3][4]",
           "",
           std::nullopt,
           "single",
           ",,",
           "[lead"})});
  assertProjectMatchesVelox(
      {data},
      {"split_part(c0, ',', 1)",
       "split_part(c0, '[', 1)",
       "split_part(c0, '[', 2)",
       "split_part(c0, '[', 3)",
       "trim(lower(split_part(c0, ',', 1)))"});
}

// Patch 98-arrays: contains() over an array constructor of columns is a chain
// of equalities and over a constant array an IN list (simplifyForCudf), both
// with Presto's three-valued result: true on a match, NULL for a NULL value
// and for no match beside a NULL element, false otherwise. A constant array
// with a NULL element keeps its shape (the AST IN would drop the element).
TEST_F(CudfFilterProjectTest, containsRewritesRunOnGpu) {
  constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
  auto data = makeRowVector(
      {"c0", "c1", "c2", "c3", "c4"},
      {makeNullableFlatVector<StringView>(
           {"mlops", "infra", std::nullopt, "data", "x", "", "MLOPS"}),
       makeNullableFlatVector<StringView>(
           {"alpha", std::nullopt, "mlops", "data", "y", "z", "infra"}),
       makeNullableFlatVector<StringView>(
           {"mlops", "infra", "k", "data", std::nullopt, "q", ""}),
       makeNullableFlatVector<int64_t>({1, 2, std::nullopt, 4, 5, 6, 7}),
       makeNullableFlatVector<double>(
           {kNaN, 1.5, std::nullopt, 2.5, 3.5, 1.5, 0.0})});
  const auto rowType = asRowType(data->type());
  auto c0 = std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
  const auto simplifiedSql = [&](const std::string& sql) {
    auto untyped =
        parse::DuckSqlExpressionsParser(parse::ParseOptions{}).parseExpr(sql);
    auto typed = core::Expressions::inferTypes(untyped, rowType, pool());
    return cudf_velox::simplifyForCudf(typed)->toString();
  };
  // The constructor shape, on the parsed tree.
  {
    const auto simplified =
        simplifiedSql("contains(ARRAY[c0, c1, c2], 'mlops')");
    EXPECT_EQ(simplified.find("contains"), std::string::npos) << simplified;
    EXPECT_NE(simplified.find("or(eq("), std::string::npos) << simplified;
  }
  // A floating-point array keeps contains(), which is NaN-aware where the
  // AST's equality is not.
  EXPECT_EQ(
      simplifiedSql("contains(ARRAY[c4, 1.5], c4)").rfind("contains(", 0), 0);
  // The constant-array shape, built by hand (the constant is a folded
  // ARRAY['a', 'b'] in a plan): an IN list, except with a NULL element.
  const auto constantArray = [&](const std::vector<std::optional<std::string>>&
                                     elements) -> core::TypedExprPtr {
    // One row, its type spelled out for the overloads of
    // makeNullableArrayVector.
    const std::vector<std::vector<std::optional<std::string>>> rows{elements};
    return std::make_shared<core::ConstantTypedExpr>(
        BaseVector::wrapInConstant(
            1, 0, makeNullableArrayVector<std::string>(rows)));
  };
  const auto containsOf = [&](const core::TypedExprPtr& array) {
    return std::make_shared<core::CallTypedExpr>(
        BOOLEAN(), std::vector<core::TypedExprPtr>{array, c0}, "contains");
  };
  EXPECT_EQ(
      cudf_velox::simplifyForCudf(containsOf(constantArray({"a", "b"})))
          ->toString()
          .rfind("in(", 0),
      0);
  EXPECT_EQ(
      cudf_velox::simplifyForCudf(containsOf(constantArray({"a", std::nullopt})))
          ->toString()
          .rfind("contains(", 0),
      0);
  // The results, against the CPU. The parser needs a pool for the array
  // literals.
  assertPlanMatchesVelox(
      PlanBuilder(pool())
          .values({data})
          .project(
              {"contains(ARRAY[c0, c1, c2], 'mlops')",
               "contains(ARRAY[c0, c1], c2)",
               "contains(ARRAY[c0], c2)",
               "contains(ARRAY[c3, 7], c3)",
               "contains(ARRAY[c3, 7], 7)",
               "contains(ARRAY['mlops', 'infra', ''], c0)",
               "contains(ARRAY['mlops'], c1)",
               "contains(ARRAY[1, 2, 3], c3)",
               // A floating-point array keeps the ArrayContainsFunction, which
               // finds a NaN.
               "contains(ARRAY[c4, 1.5], c4)",
               "contains(ARRAY[c4, 2.5], 1.5)",
               // An x that is an expression keeps the ArrayContainsFunction.
               "contains(ARRAY[c0, c1], lower(c2))",
               "contains(ARRAY['x', 'q'], c2) AND c3 > 1"})
          .planNode());
}

// Patch 98-arrays: element_at(ARRAY[...], index) over a constant array keeps
// its GPU path for every index: 1-based from the front, negative from the end,
// NULL out of range and for a NULL index.
TEST_F(CudfFilterProjectTest, elementAtConstantArrayIndices) {
  auto data = makeRowVector(
      {"c0"},
      {makeNullableFlatVector<int64_t>({1, 3, -1, -3, 4, -4, std::nullopt, 2})});
  assertPlanMatchesVelox(PlanBuilder(pool())
                             .values({data})
                             .project(
                                 {"element_at(ARRAY['x', 'y', 'z'], c0)",
                                  "element_at(ARRAY[10, 20], c0)",
                                  "element_at(ARRAY['x', 'y', 'z'], c0 * 2)"})
                             .planNode());
}

// Patch 113: element_at over a constant array gathers the array's K elements
// by the row's index; the array is not repeated for every row. The gather and
// the repeated array (cudf.constant_array_gather_enabled=false) agree with
// Velox for INTEGER and BIGINT indices from the front, from the end, out of
// range on either side, beyond the INTEGER range and NULL, over arrays of 2
// to 24 elements (24 is the telemetry texts' usual array).
//
// Velox's CPU subscript narrows a BIGINT index to INTEGER before its bounds
// check (SubscriptImpl::adjustIndex returns vector_size_t), so an index whose
// low 32 bits are a valid position reads an element there: 4294967296 reads
// the last one. Presto returns NULL for such an index and so do both GPU
// paths. The comparison with Velox therefore keeps to indices whose narrowed
// value is out of range as well (c0 * 3 for the derived index: c0 * 2 turns
// INT_MAX into 4294967294, which narrows to -3), and the indices Velox wraps
// are checked against NULL at the end.
TEST_F(CudfFilterProjectTest, elementAtConstantArrayGather) {
  const auto intMax = std::numeric_limits<int32_t>::max();
  const auto intMin = std::numeric_limits<int32_t>::min();
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeNullableFlatVector<int64_t>(
           {1,  3,  -1, -3,  4,  -4,  std::nullopt,   2,
            24, 13, 25, -24, -25, -16, 5'000'000'000LL, -5'000'000'000LL,
            intMax, intMin}),
       makeNullableFlatVector<int32_t>(
           {1,  3,  -1, -3,  4,  -4,  std::nullopt, 2,
            24, 13, 25, -24, -25, -16, intMax,       intMin,
            7,  -7})});

  std::string wide = "ARRAY[";
  for (int i = 0; i < 24; ++i) {
    wide += fmt::format("{}'hour_{:02d}'", i == 0 ? "" : ", ", i);
  }
  wide += "]";

  auto plan =
      PlanBuilder(pool())
          .values({data, data})
          .project(
              {fmt::format("element_at({}, c0)", wide),
               fmt::format("element_at({}, c1)", wide),
               fmt::format("element_at({}, c0 * 3)", wide),
               "element_at(ARRAY['x', 'y', 'z'], c0)",
               "element_at(ARRAY['x', 'y', 'z'], c1)",
               "element_at(ARRAY['', 'a string longer than the inline size'], "
               "c1)",
               "element_at(ARRAY[10, 20], c0)",
               "element_at(ARRAY[10, 20, 30, 40], c1)",
               // Two of them over one index, as the telemetry texts have.
               fmt::format(
                   "coalesce(element_at({}, c0), element_at(ARRAY['p', 'q'], "
                   "c0))",
                   wide)})
          .planNode();

  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto original = config.constantArrayGatherEnabled;
  SCOPE_EXIT {
    config.constantArrayGatherEnabled = original;
  };
  for (const bool gather : {true, false}) {
    SCOPED_TRACE(fmt::format("gather {}", gather));
    config.constantArrayGatherEnabled = gather;
    assertPlanMatchesVelox(plan);
  }

  // Index 0 is an error on both paths.
  auto zero = makeRowVector({"c0"}, {makeFlatVector<int64_t>({1, 0, 2})});
  auto zeroPlan = PlanBuilder(pool())
                      .values({zero})
                      .project({"element_at(ARRAY['x', 'y', 'z'], c0)"})
                      .planNode();
  for (const bool gather : {true, false}) {
    SCOPED_TRACE(fmt::format("gather {}", gather));
    config.constantArrayGatherEnabled = gather;
    VELOX_ASSERT_THROW(runPlan(zeroPlan), "SQL array indices start at 1");
  }

  // The BIGINT indices Velox's CPU subscript wraps into the array are NULL on
  // both GPU paths, as they are in Presto.
  auto beyond = makeRowVector(
      {"c0"},
      {makeFlatVector<int64_t>(
          {4'294'967'296LL,
           -4'294'967'296LL,
           4'294'967'294LL,
           8'589'934'592LL,
           4'294'967'297LL,
           -4'294'967'297LL})});
  auto beyondPlan =
      PlanBuilder(pool())
          .values({beyond})
          .project(
              {fmt::format("element_at({}, c0)", wide),
               "element_at(ARRAY['x', 'y', 'z'], c0)"})
          .planNode();
  const std::vector<std::optional<std::string>> allNull(
      beyond->size(), std::nullopt);
  auto beyondExpected = makeRowVector(
      {makeNullableFlatVector<std::string>(allNull),
       makeNullableFlatVector<std::string>(allNull)});
  for (const bool gather : {true, false}) {
    SCOPED_TRACE(fmt::format("gather {}", gather));
    config.constantArrayGatherEnabled = gather;
    facebook::velox::test::assertEqualVectors(
        beyondExpected, runPlan(beyondPlan));
  }
}

// Patch 113: a NULL element of the constant array is the row's NULL, an
// array of DOUBLEs and one of arrays gather like any other, and a constant
// array without an element or a NULL one keeps the repeated array. The
// constants are vectors: DuckDB does not parse all of these literals.
TEST_F(CudfFilterProjectTest, elementAtConstantArrayGatherElements) {
  auto data = makeRowVector(
      {"c0"},
      {makeNullableFlatVector<int64_t>(
          {1, 2, 3, -1, -2, -3, 4, -4, std::nullopt})});
  auto index = std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "c0");
  const auto elementAt = [&](const VectorPtr& array) -> core::TypedExprPtr {
    return std::make_shared<core::CallTypedExpr>(
        array->type()->childAt(0),
        std::vector<core::TypedExprPtr>{
            std::make_shared<core::ConstantTypedExpr>(
                BaseVector::wrapInConstant(1, 0, array)),
            index},
        "element_at");
  };

  using Strings = std::vector<std::optional<std::string>>;
  using Numbers = std::vector<std::optional<int64_t>>;
  auto strings = makeNullableArrayVector<std::string>(
      std::vector<Strings>{Strings{"alpha", std::nullopt, "gamma"}});
  auto numbers = makeNullableArrayVector<int64_t>(
      std::vector<Numbers>{Numbers{std::nullopt, 20, 30}});
  auto doubles = makeArrayVector<double>(
      std::vector<std::vector<double>>{std::vector<double>{1.5, -2.5, 3.25}});
  // One array of three arrays.
  auto nested = makeArrayVector(
      {0},
      makeNullableArrayVector<int64_t>(std::vector<Numbers>{
          Numbers{1, 2}, Numbers{}, Numbers{3, std::nullopt}}));
  auto empty = makeArrayVector<int64_t>(
      std::vector<std::vector<int64_t>>{std::vector<int64_t>{}});
  auto nullArray = BaseVector::createNullConstant(ARRAY(BIGINT()), 1, pool());

  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto original = config.constantArrayGatherEnabled;
  SCOPE_EXIT {
    config.constantArrayGatherEnabled = original;
  };
  for (const bool gather : {true, false}) {
    config.constantArrayGatherEnabled = gather;
    for (const auto& [name, array] :
         std::vector<std::pair<std::string, VectorPtr>>{
             {"strings", strings},
             {"numbers", numbers},
             {"doubles", doubles},
             {"nested", nested},
             {"empty", empty}}) {
      SCOPED_TRACE(fmt::format("gather {} {}", gather, name));
      assertPlanMatchesVelox(PlanBuilder(pool())
                                 .values({data})
                                 .projectExpressions({elementAt(array)})
                                 .planNode());
    }

    SCOPED_TRACE(fmt::format("gather {} NULL array", gather));
    auto nullPlan =
        PlanBuilder(pool())
            .values({data})
            .projectExpressions({std::make_shared<core::CallTypedExpr>(
                BIGINT(),
                std::vector<core::TypedExprPtr>{
                    std::make_shared<core::ConstantTypedExpr>(nullArray),
                    index},
                "element_at")})
            .planNode();
    assertPlanMatchesVelox(nullPlan);
  }
}

// Patch 113: subscript over a constant array gathers too and keeps its
// errors: an index of 0, a negative one and one past the array's end.
TEST_F(CudfFilterProjectTest, subscriptConstantArrayGather) {
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeNullableFlatVector<int64_t>({1, 3, 2, std::nullopt, 3}),
       makeNullableFlatVector<int32_t>({3, 1, std::nullopt, 2, 2})});
  auto plan = PlanBuilder(pool())
                  .values({data})
                  .project(
                      {"subscript(ARRAY['x', 'y', 'z'], c0)",
                       "subscript(ARRAY[10, 20, 30], c1)",
                       "subscript(ARRAY['x', 'y', 'z'], c1)"})
                  .planNode();

  const auto failing = [&](int64_t index) {
    auto rows = makeRowVector({"c0"}, {makeFlatVector<int64_t>({1, index, 2})});
    return PlanBuilder(pool())
        .values({rows})
        .project({"subscript(ARRAY['x', 'y', 'z'], c0)"})
        .planNode();
  };

  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto original = config.constantArrayGatherEnabled;
  SCOPE_EXIT {
    config.constantArrayGatherEnabled = original;
  };
  for (const bool gather : {true, false}) {
    SCOPED_TRACE(fmt::format("gather {}", gather));
    config.constantArrayGatherEnabled = gather;
    assertPlanMatchesVelox(plan);
    VELOX_ASSERT_THROW(runPlan(failing(0)), "SQL array indices start at 1");
    VELOX_ASSERT_THROW(
        runPlan(failing(-1)), "Array subscript index cannot be negative");
    VELOX_ASSERT_THROW(
        runPlan(failing(4)), "Array subscript index out of bounds");
  }
}

// Patch 98-arrays: element_at over a MAP literal keyed by a column looks the
// key up on the GPU (MapElementAtFunction): NULL for a key the map lacks, a
// NULL key and a NULL value. element_at(map(ARRAY[k...], ARRAY[v...]), 'k')
// with constant keys picks the value's expression and cardinality(map(...))
// its count (simplifyForCudf).
TEST_F(CudfFilterProjectTest, elementAtConstantMapRunsOnGpu) {
  auto data = makeRowVector(
      {"c0", "c1", "c3"},
      {makeNullableFlatVector<StringView>(
           {"Deployed", "Staged", "x", std::nullopt, "", "avar", "Deployed"}),
       makeNullableFlatVector<StringView>(
           {"p1", std::nullopt, "p3", "p4", "p5", "p6", "p7"}),
       makeNullableFlatVector<int64_t>({1, 2, 3, std::nullopt, 1, 0, -1})});
  assertPlanMatchesVelox(
      PlanBuilder(pool())
          .values({data})
          .project(
              {"element_at(map(ARRAY['Deployed', 'Staged'], ARRAY[0, 1]), c0)",
               "element_at(map(ARRAY[1, 2], ARRAY['a', 'b']), c3)",
               "element_at(map(ARRAY['avar', 'actuated-replay'], "
               "ARRAY['<div class=\"bg-danger\">YES</div>', '<div>NO</div>']), "
               "c0)",
               "element_at(map(ARRAY['a', 'Staged'], "
               "ARRAY[cast(null as bigint), 7]), c0)",
               "element_at(map(ARRAY[1], ARRAY['streaming']), c3)",
               "element_at(map(ARRAY['Deployed', 'Staged'], ARRAY[0, 1]), c0) "
               "IS NULL",
               "element_at(map(ARRAY['program', 'project'], ARRAY[c0, c1]), "
               "'project')",
               "element_at(map(ARRAY['program', 'project'], ARRAY[c0, c1]), "
               "'version')",
               "cardinality(map(ARRAY['program', 'project'], ARRAY[c0, c1]))"})
          .planNode());
  // An empty map literal, built by hand: NULL for every key.
  using Entries = std::vector<std::pair<std::string, std::optional<int64_t>>>;
  const std::vector<Entries> noEntries{Entries{}};
  core::TypedExprPtr emptyMap = std::make_shared<core::ConstantTypedExpr>(
      BaseVector::wrapInConstant(
          1, 0, makeMapVector<std::string, int64_t>(noEntries)));
  core::TypedExprPtr c0Field =
      std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
  core::TypedExprPtr lookupInEmpty = std::make_shared<core::CallTypedExpr>(
      BIGINT(), std::vector<core::TypedExprPtr>{emptyMap, c0Field}, "element_at");
  assertPlanMatchesVelox(PlanBuilder()
                             .values({data})
                             .projectExpressions({lookupInEmpty, c0Field})
                             .planNode());
  // The constructor lookups on the optimized tree: the keys fold to a
  // constant array, the lookup to the value or a NULL. The trees are
  // compared, not their text: toString() prints a field as ROW["c1"].
  auto queryCtx = core::QueryCtx::create();
  const auto rowType = asRowType(data->type());
  const auto infer = [&](const std::string& sql) {
    auto untyped =
        parse::DuckSqlExpressionsParser(parse::ParseOptions{}).parseExpr(sql);
    return core::Expressions::inferTypes(untyped, rowType, pool());
  };
  const auto expectOptimizesTo = [&](const std::string& sql,
                                     const core::TypedExprPtr& expected) {
    SCOPED_TRACE(sql);
    const auto optimized =
        cudf_velox::optimizeForCudf(infer(sql), queryCtx.get(), pool());
    EXPECT_TRUE(*optimized == *expected)
        << optimized->toString() << " vs " << expected->toString();
  };
  expectOptimizesTo(
      "element_at(map(ARRAY['program', 'project'], ARRAY[c0, c1]), 'project')",
      infer("c1"));
  expectOptimizesTo(
      "cardinality(map(ARRAY['program', 'project'], ARRAY[c0, c1]))",
      std::make_shared<core::ConstantTypedExpr>(
          BIGINT(), Variant(static_cast<int64_t>(2))));
  expectOptimizesTo(
      "element_at(map(ARRAY['program', 'project'], ARRAY[c0, c1]), 'version')",
      core::ConstantTypedExpr::makeNull(VARCHAR()));
}

// Patch 98-arrays: array_distinct, array_sort, array_except and
// array_intersect run on the GPU with Presto's semantics: the first occurrence
// kept in order, nulls one value sorted last, NULL for a NULL array; y a
// column or an array literal. array_except(x, ARRAY[]) is array_distinct(x)
// and coalesce(x, ARRAY[]) array_or_empty(x).
TEST_F(CudfFilterProjectTest, arrayDistinctSortExceptIntersectRunOnGpu) {
  using Elements = std::vector<std::optional<std::string>>;
  using Numbers = std::vector<std::optional<int64_t>>;
  // The rows' types spelled out for the overloads of makeNullableArrayVector.
  const std::vector<std::optional<Elements>> c0Rows{
      Elements{"b", "a", "b", "", std::nullopt, "a"},
      Elements{},
      Elements{"z"},
      std::nullopt,
      Elements{std::nullopt, std::nullopt, "x"},
      Elements{"c", "b", "a", "a"}};
  // Without a NULL row: array_or_empty over a function of it hands the
  // result on.
  const std::vector<std::optional<Elements>> c1Rows{
      Elements{"a", "q"},
      Elements{"x"},
      Elements{"z", std::nullopt},
      Elements{"a"},
      Elements{std::nullopt},
      Elements{}};
  const std::vector<std::optional<Numbers>> c2Rows{
      Numbers{3, 1, 2, 1, std::nullopt, 3},
      Numbers{},
      std::nullopt,
      Numbers{7},
      Numbers{std::nullopt, 2},
      Numbers{-1, 0, -1}};
  const std::vector<std::string> names{"c0", "c1", "c2"};
  const std::vector<VectorPtr> columns{
      makeNullableArrayVector<std::string>(c0Rows),
      makeNullableArrayVector<std::string>(c1Rows),
      makeNullableArrayVector<int64_t>(c2Rows)};
  auto data = makeRowVector(names, columns);
  assertPlanMatchesVelox(
      PlanBuilder(pool())
          .values({data})
          .project(
              {"array_distinct(c0)",
               "array_sort(c0)",
               "array_sort(array_distinct(c0))",
               "array_except(c0, c1)",
               "array_intersect(c0, c1)",
               "array_except(c0, ARRAY['a', 'z'])",
               "array_intersect(c0, ARRAY['b', 'x', ''])",
               // A literal y with a NULL element, one value as on the CPU.
               "array_except(c0, ARRAY['a', cast(null as varchar)])",
               "array_intersect(c0, ARRAY['x', cast(null as varchar)])",
               "cardinality(array_distinct(c0))",
               "array_distinct(c2)",
               "array_sort(c2)",
               "array_except(c2, ARRAY[1, 3])",
               "array_intersect(c2, c2)"})
          .planNode());
  // array_except(x, ARRAY[]) and coalesce(x, ARRAY[]), with the empty constant
  // built by hand (the parser types ARRAY[] as unknown).
  auto c0 = std::make_shared<core::FieldAccessTypedExpr>(ARRAY(VARCHAR()), "c0");
  core::TypedExprPtr empty = std::make_shared<core::ConstantTypedExpr>(
      BaseVector::wrapInConstant(
          1, 0, makeArrayVector<std::string>({std::vector<std::string>{}})));
  auto exceptEmpty = std::make_shared<core::CallTypedExpr>(
      ARRAY(VARCHAR()), std::vector<core::TypedExprPtr>{c0, empty}, "array_except");
  auto coalesceEmpty = std::make_shared<core::CallTypedExpr>(
      ARRAY(VARCHAR()), std::vector<core::TypedExprPtr>{c0, empty}, "coalesce");
  auto sizeOfCoalesce = std::make_shared<core::CallTypedExpr>(
      BIGINT(), std::vector<core::TypedExprPtr>{coalesceEmpty}, "cardinality");
  // Over the owned result of a function of c1, which has no NULL row:
  // array_or_empty hands it on as it is.
  auto c1 = std::make_shared<core::FieldAccessTypedExpr>(ARRAY(VARCHAR()), "c1");
  auto distinctC1 = std::make_shared<core::CallTypedExpr>(
      ARRAY(VARCHAR()), std::vector<core::TypedExprPtr>{c1}, "array_distinct");
  auto coalesceOwned = std::make_shared<core::CallTypedExpr>(
      ARRAY(VARCHAR()),
      std::vector<core::TypedExprPtr>{distinctC1, empty},
      "coalesce");
  EXPECT_EQ(
      cudf_velox::simplifyForCudf(exceptEmpty)->toString(),
      "array_distinct(\"c0\")");
  EXPECT_EQ(
      cudf_velox::simplifyForCudf(coalesceEmpty)->toString(),
      "array_or_empty(\"c0\")");
  EXPECT_EQ(
      cudf_velox::simplifyForCudf(coalesceOwned)->toString(),
      "array_or_empty(array_distinct(\"c1\"))");
  assertPlanMatchesVelox(
      PlanBuilder()
          .values({data})
          .projectExpressions(
              {exceptEmpty, coalesceEmpty, sizeOfCoalesce, coalesceOwned, empty})
          .planNode());
}

// Patch 98-arrays: sequence() over BIGINT, DATE and TIMESTAMP runs on the GPU
// with Velox's semantics: 1 or -1 without a step, NULL for a NULL argument,
// the CPU's errors for a zero step, a stop on the wrong side and more than
// 10,000 entries.
TEST_F(CudfFilterProjectTest, sequenceRunsOnGpu) {
  const auto day = int64_t(86'400'000);
  // Each domain's rows agree with its step column, so that no row raises on
  // either side: ascending with a positive step, descending with a negative
  // one, equal, and NULLs.
  auto ints = makeRowVector(
      {"c0", "c1", "c2"},
      {makeNullableFlatVector<int64_t>({1, 5, 3, std::nullopt, 0, 10, -2}),
       makeNullableFlatVector<int64_t>({3, 1, 3, 4, std::nullopt, 10, 2}),
       makeNullableFlatVector<int64_t>({1, -2, 1, 1, 1, 5, std::nullopt})});
  assertProjectMatchesVelox(
      {ints},
      {"sequence(c0, c1)",
       "sequence(c0, c1, c2)",
       "sequence(1, c1)",
       "sequence(c0, 4)",
       "sequence(0, c1 - 1)",
       "cardinality(sequence(c0, c1))"});
  auto dates = makeRowVector(
      {"d0", "d1", "s"},
      {makeNullableFlatVector<int32_t>(
           {20'000, 20'010, 20'005, std::nullopt, 20'000, 20'003, 20'001},
           DATE()),
       makeNullableFlatVector<int32_t>(
           {20'003, 20'000, 20'005, 20'004, std::nullopt, 20'003, 20'000},
           DATE()),
       makeNullableFlatVector<int64_t>(
           {day, -2 * day, day, day, day, 3 * day, std::nullopt},
           INTERVAL_DAY_TIME())});
  assertProjectMatchesVelox(
      {dates}, {"sequence(d0, d1)", "sequence(d0, d1, s)"});
  auto times = makeRowVector(
      {"t0", "t1", "m"},
      {makeNullableFlatVector<Timestamp>(
           {Timestamp(1'700'000'000, 123'000'000),
            Timestamp(1'700'000'900, 0),
            Timestamp(1'700'000'000, 0),
            std::nullopt,
            Timestamp(1'700'000'000, 0),
            Timestamp(1'700'000'000, 999'000'000),
            Timestamp(1'700'000'000, 0)},
           TIMESTAMP()),
       makeNullableFlatVector<Timestamp>(
           {Timestamp(1'700'000'900, 0),
            Timestamp(1'700'000'000, 0),
            Timestamp(1'700'000'000, 0),
            Timestamp(1'700'000'900, 0),
            std::nullopt,
            Timestamp(1'700'001'000, 0),
            Timestamp(1'700'000'600, 0)},
           TIMESTAMP()),
       makeNullableFlatVector<int64_t>(
           {300'000, -300'000, 60'000, 300'000, 300'000, 500'000, std::nullopt},
           INTERVAL_DAY_TIME())});
  assertProjectMatchesVelox({times}, {"sequence(t0, t1, m)"});
  // A constant interval step (the SQL parser has no INTERVAL literal), over
  // ascending rows.
  auto d0 = std::make_shared<core::FieldAccessTypedExpr>(DATE(), "d0");
  auto d1 = std::make_shared<core::FieldAccessTypedExpr>(DATE(), "d1");
  auto t0 = std::make_shared<core::FieldAccessTypedExpr>(TIMESTAMP(), "t0");
  auto t1 = std::make_shared<core::FieldAccessTypedExpr>(TIMESTAMP(), "t1");
  const auto interval = [](int64_t millis) -> core::TypedExprPtr {
    return std::make_shared<core::ConstantTypedExpr>(
        INTERVAL_DAY_TIME(), Variant(millis));
  };
  const auto sequenceOf = [](const TypePtr& elementType,
                             std::vector<core::TypedExprPtr> inputs) {
    return std::make_shared<core::CallTypedExpr>(
        ARRAY(elementType), std::move(inputs), "sequence");
  };
  auto ascending = makeRowVector(
      {"d0", "d1", "t0", "t1"},
      {makeNullableFlatVector<int32_t>(
           {20'000, 20'005, std::nullopt, 20'000}, DATE()),
       makeNullableFlatVector<int32_t>(
           {20'003, 20'005, 20'004, 20'031}, DATE()),
       makeNullableFlatVector<Timestamp>(
           {Timestamp(1'700'000'000, 0),
            Timestamp(1'700'000'000, 0),
            std::nullopt,
            Timestamp(1'700'000'000, 123'000'000)},
           TIMESTAMP()),
       makeNullableFlatVector<Timestamp>(
           {Timestamp(1'700'000'900, 0),
            Timestamp(1'700'000'000, 0),
            Timestamp(1'700'000'900, 0),
            Timestamp(1'700'001'000, 0)},
           TIMESTAMP())});
  assertPlanMatchesVelox(
      PlanBuilder()
          .values({ascending})
          .projectExpressions(
              {sequenceOf(DATE(), {d0, d1, interval(day)}),
               sequenceOf(TIMESTAMP(), {t0, t1, interval(300'000)})})
          .planNode());
  // The errors.
  const auto failing = [&](const std::vector<int64_t>& start,
                           const std::vector<int64_t>& stop,
                           const std::vector<int64_t>& step,
                           const std::string& message) {
    auto input = makeRowVector(
        {"c0", "c1", "c2"},
        {makeFlatVector<int64_t>(start),
         makeFlatVector<int64_t>(stop),
         makeFlatVector<int64_t>(step)});
    auto plan = PlanBuilder()
                    .values({input})
                    .project({"sequence(c0, c1, c2)"})
                    .planNode();
    VELOX_ASSERT_USER_THROW(runPlan(plan), message);
  };
  failing({1, 2}, {3, 4}, {1, 0}, "step must not be zero");
  failing(
      {1, 5}, {3, 1}, {1, 1}, "sequence stop value should be greater than");
  failing(
      {0, 0},
      {5, 20'000},
      {1, 1},
      "result of sequence function must not have more than 10000 entries");
  // A step that is not a whole number of days over dates.
  VELOX_ASSERT_USER_THROW(
      runPlan(PlanBuilder()
                  .values({ascending})
                  .projectExpressions(
                      {sequenceOf(DATE(), {d0, d1, interval(3'600'000)})})
                  .planNode()),
      "sequence step must be a day interval");
}

// Patch 98-arrays: an ARRAY or ROW literal projected beside columns (the
// telemetry's CROSS JOIN UNNEST(ARRAY[1, 3, 6])) runs on the GPU as a column
// repeated to the batch; a NULL and an empty array literal too.
TEST_F(CudfFilterProjectTest, nestedConstantProjectionsRunOnGpu) {
  auto data = makeRowVector(
      {"c0"}, {makeFlatVector<int64_t>({1, 2, 3, 4, 5})});
  assertPlanMatchesVelox(
      PlanBuilder(pool())
          .values({data})
          .project(
              {"ARRAY[1, 3, 6] AS months",
               "ARRAY['triage', 'failure_mode'] AS dimension",
               "ARRAY[c0, 2] AS pair",
               "cardinality(ARRAY['a', 'b', 'c']) AS n",
               "c0"})
          .planNode());
  // An empty, a NULL and a ROW constant, built by hand.
  core::TypedExprPtr empty = std::make_shared<core::ConstantTypedExpr>(
      BaseVector::wrapInConstant(
          1, 0, makeArrayVector<std::string>({std::vector<std::string>{}})));
  core::TypedExprPtr nullArray = std::make_shared<core::ConstantTypedExpr>(
      BaseVector::createNullConstant(ARRAY(BIGINT()), 1, pool()));
  core::TypedExprPtr tuple = std::make_shared<core::ConstantTypedExpr>(
      BaseVector::wrapInConstant(
          1,
          0,
          makeRowVector(
              {"n", "s"},
              {makeFlatVector<int64_t>({1}),
               makeFlatVector<StringView>({"a"})})));
  core::TypedExprPtr c0 =
      std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "c0");
  assertPlanMatchesVelox(PlanBuilder()
                             .values({data})
                             .projectExpressions({empty, nullArray, tuple, c0})
                             .planNode());
}

// Patch 109b: try(e) runs on the GPU as e when every node of e gives a value
// or NULL on every row, with a CAST from VARCHAR under it as the TRY_CAST the
// GPU has: try(cast(x AS DOUBLE)) is try_cast(x AS DOUBLE), and a cast beside
// another argument of or, gt or lt is lifted the same way, since on the CPU
// the cast's error reaches the try through them as a NULL would (telemetry
// G00685, G00726, G01135, G01137: COALESCE(TRY(result < 0.08 OR result >
// CAST(threshold AS DOUBLE)), TRUE); TRY(CAST(JSON_EXTRACT_SCALAR(..) AS
// DOUBLE)); TRY(JSON_EXTRACT_SCALAR(..))). Rows that succeed, rows that are
// NULL and, for the casts, rows that fail: among them rows another argument
// of the or/and decides while the cast fails (row 8: result 0.01 with "abc",
// the OR is TRUE; rows 2 and 4 under result > 100.0 AND .., the AND is FALSE),
// where the CPU clears the error (ConjunctExpr::finalizeErrors) and the try
// gives the decision, as the GPU's Kleene or/and over the TRY_CAST's NULL do;
// rows the other argument leaves open while the cast fails (row 9: 150.0 with
// "xyz" under result > 100.0 AND ..; row 10: a NULL result beside "nope"),
// NULL on both.
TEST_F(CudfFilterProjectTest, tryRunsOnGpu) {
  auto data = makeRowVector(
      {"result", "threshold", "text", "doc"},
      {makeNullableFlatVector<double>(
           {0.05,
            2.5,
            std::nullopt,
            0.5,
            9.0,
            -1.0,
            0.07,
            0.01,
            150.0,
            std::nullopt}),
       makeNullableFlatVector<int64_t>(
           {1, 2, 3, std::nullopt, 5, 6, 7, 8, std::nullopt, 10}),
       makeNullableFlatVector<StringView>(
           {"1.5",
            "abc",
            std::nullopt,
            "",
            " 42 ",
            "1e3",
            "-7",
            "abc",
            "xyz",
            "nope"}),
       makeNullableFlatVector<StringView>(
           {R"({"a": 1})",
            "not json",
            std::nullopt,
            R"({"a": "x"})",
            R"({"b": 2})",
            "",
            R"({"a": 2.5})",
            R"({"a": 3})",
            R"({"a": "y"})",
            R"({"c": 1})"})});
  // The rewrites on the parsed trees: the try is gone, the casts from VARCHAR
  // under it are TRY_CASTs, a cast that cannot fail stays a cast, and a cast
  // under coalesce keeps the try (coalesce would take its default where the
  // CPU gives NULL). The trees are compared, not their text.
  auto infer = [&](const std::string& sql) {
    auto untyped =
        parse::DuckSqlExpressionsParser(parse::ParseOptions{}).parseExpr(sql);
    return core::Expressions::inferTypes(
        untyped, asRowType(data->type()), pool());
  };
  auto expectSimplifiesTo = [&](const std::string& sql,
                                const std::string& expectedSql) {
    SCOPED_TRACE(sql);
    const auto simplified = cudf_velox::simplifyForCudf(infer(sql));
    const auto expected = infer(expectedSql);
    EXPECT_TRUE(*simplified == *expected)
        << simplified->toString() << " vs " << expected->toString();
  };
  expectSimplifiesTo("try(cast(text as double))", "try_cast(text as double)");
  expectSimplifiesTo(
      "try(result < 0.08 OR result > cast(text as double))",
      "result < 0.08 OR result > try_cast(text as double)");
  expectSimplifiesTo(
      "try(result < 0.08 OR result > cast(threshold as double))",
      "result < 0.08 OR result > cast(threshold as double)");
  expectSimplifiesTo(
      "try(result > 100.0 AND cast(text as double) > 0.0)",
      "result > 100.0 AND try_cast(text as double) > 0.0");
  expectSimplifiesTo(
      "try(not (cast(text as double) > 0.0))",
      "not (try_cast(text as double) > 0.0)");
  expectSimplifiesTo(
      "try(json_extract_scalar(doc, '$.a'))",
      "json_extract_scalar(doc, '$.a')");
  expectSimplifiesTo(
      "try(cast(json_extract_scalar(doc, '$.a') as double))",
      "try_cast(json_extract_scalar(doc, '$.a') as double)");
  expectSimplifiesTo(
      "try(coalesce(cast(text as double), 0.0))",
      "try(coalesce(cast(text as double), 0.0))");
  expectSimplifiesTo("try(threshold + 1)", "try(threshold + 1)");

  assertProjectMatchesVelox(
      {data},
      {"try(result < 0.08 OR result > cast(threshold as double))",
       "coalesce(try(result < 0.08 OR result > cast(threshold as double)), "
       "true)",
       "try(result < 0.08 OR result > cast(text as double))",
       // The lifted cast first, the deciding argument second, and the and
       // forms: decided FALSE, left open (NULL) and the cast first.
       "try(result > cast(text as double) OR result < 0.08)",
       "try(result > 100.0 AND cast(text as double) > 0.0)",
       "try(result > 0.0 AND cast(text as double) > 0.0)",
       "try(cast(text as double) > 0.0 AND result > 100.0)",
       "coalesce(try(result > 100.0 AND cast(text as double) > 0.0), false)",
       "try(not (cast(text as double) > 0.0))",
       "try(cast(text as double) between 0.0 and 100.0)",
       "try(cast(text as double))",
       "try(cast(text as bigint))",
       "try(cast(text as double) * 2.0)",
       "try(cast(text as bigint) > threshold)",
       "coalesce(try(cast(text as bigint)), threshold)",
       "try(try_cast(text as double))",
       "try(json_extract_scalar(doc, '$.a'))",
       "try(cast(json_extract_scalar(doc, '$.a') as double))",
       "try(upper(text))",
       "try(length(text) > 2 AND result IS NOT NULL)",
       "try(if(result > 1.0, text, 'small'))",
       "result"});
}

// Patch 128: try(e) over integer arithmetic runs on the GPU as e when the
// interval analysis over the operands proves the CPU's checked form raises on
// no row: the sum, difference or product fits the result type, no divisor
// interval holds 0 and no minimum is divided or reduced by -1 (a BIGINT plus
// and multiply over the INTEGER range, a mod over an unbounded BIGINT, a
// divide whose divisor lies in [2, 6] over the row holding INT64_MIN, the
// negate and the abs of a bounded operand, and x % -1 over the INTEGER range
// inside BIGINT, 0 on every row on both sides); the extremes of every width
// are in the input, NULL rows too. An unbounded operand, the INTEGER width,
// a divisor of -1 over an unbounded dividend and the INTEGER minimum under
// % -1 keep the try, and the plan is refused under allowCpuFallback=false.
TEST_F(CudfFilterProjectTest, boundedIntegerArithmeticUnderTry) {
  auto data = makeRowVector(
      {"a", "c", "s"},
      {makeNullableFlatVector<int64_t>(
           {std::numeric_limits<int64_t>::min(),
            -1,
            0,
            std::numeric_limits<int64_t>::max(),
            std::nullopt}),
       makeNullableFlatVector<int32_t>(
           {std::numeric_limits<int32_t>::min(),
            -1,
            0,
            std::numeric_limits<int32_t>::max(),
            std::nullopt}),
       makeNullableFlatVector<int16_t>(
           {std::numeric_limits<int16_t>::min(),
            -1,
            0,
            std::numeric_limits<int16_t>::max(),
            std::nullopt})});
  assertProjectMatchesVelox(
      {data},
      {"try(cast(c as bigint) + 1)",
       "try(cast(c as bigint) * cast(c as bigint))",
       "try(a % 24 + 1)",
       "try(a / (a % 3 + 4))",
       "try(cast(c as bigint) % -1)"});
  for (const auto* sql :
       {"try(a + 1)",
        "try(c * c)",
        "try(a / -1)",
        "try(c % cast(-1 as integer))",
        // Patch 128 (review): no integer negate or abs on the GPU.
        "try(negate(a % 10))",
        "try(abs(cast(s as bigint)))"}) {
    SCOPED_TRACE(sql);
    auto plan = PlanBuilder().values({data}).project({sql}).planNode();
    VELOX_ASSERT_THROW(runPlan(plan), "Replacement with cuDF operator failed");
  }
}

// Patch 123: a simple CASE over constant WHEN values and THEN results runs as
// one lookup of the subject in a constant device table (LookupCaseFunction;
// lookup_case in the optimized tree) instead of one nested switch per
// branch. VARCHAR keys, compared byte for byte as the CPU's eq compares them;
// a NULL subject and a value no WHEN has take the ELSE, NULL without one; a
// NULL THEN stays NULL.
TEST_F(CudfFilterProjectTest, constantCaseLookupVarcharKeysRunOnGpu) {
  auto data = makeRowVector(
      {"c0", "c1"},
      {makeNullableFlatVector<int64_t>({1, 2, 3, 7, std::nullopt, 12, 5, 0}),
       makeNullableFlatVector<StringView>(
           {"motorway",
            "trunk",
            "urban",
            std::nullopt,
            "residential",
            "other",
            "trunk ",
            ""})});
  const std::string branches =
      "WHEN 'motorway' THEN 1 WHEN 'trunk' THEN 2 WHEN 'urban' THEN 3 "
      "WHEN 'residential' THEN 4 WHEN 'other' THEN 5 WHEN 'service' THEN 6 "
      "WHEN 'living' THEN 7 WHEN 'track' THEN 8";
  assertProjectMatchesVelox(
      {data},
      {"CASE c1 " + branches + " ELSE 0 END",
       "CASE c1 " + branches + " END",
       // The parser drops a NULL ELSE: the same as none.
       "CASE c1 " + branches + " ELSE NULL END",
       // A NULL THEN (typed: the CPU's case rejects the parser's untyped
       // NULL) stays NULL and does not take the ELSE.
       "CASE c1 WHEN 'motorway' THEN 1 WHEN 'trunk' THEN CAST(NULL AS BIGINT) "
       "WHEN 'urban' THEN 3 ELSE 7 END",
       "CASE c1 WHEN 'motorway' THEN 'M' WHEN 'trunk' THEN 'T' "
       "WHEN 'urban' THEN 'U' ELSE 'other' END",
       "CASE c1 WHEN 'motorway' THEN 'M' WHEN 'trunk' THEN 'T' END",
       "CASE c1 WHEN 'motorway' THEN true WHEN 'trunk' THEN false "
       "WHEN 'urban' THEN true ELSE false END",
       // A NULL subject is not the empty string: 0, not 5 (the probe equates
       // a NULL with no key).
       "CASE c1 WHEN '' THEN 5 WHEN 'x' THEN 6 ELSE 0 END",
       // Byte for byte: 'trunk ' is not 'trunk'.
       "CASE c1 WHEN 'trunk ' THEN 1 WHEN 'trunk' THEN 2 ELSE 0 END"});
}

// Patch 123: integer and BOOLEAN keys. The telemetry's enum maps (CASE
// state_int WHEN 0 THEN 'INVALID' ... 29 branches ELSE concat('UNKNOWN_',
// cast(state_int AS VARCHAR)) END) take the guard form: the ELSE may raise on
// the rows a WHEN value takes, so switch(in(s, ARRAY[..]), lookup_case(..),
// e) masks it as before, once instead of per branch. The parser's integer
// literals are BIGINT; an INTEGER subject needs them cast (folded before the
// rewrite).
TEST_F(CudfFilterProjectTest, constantCaseLookupIntegerAndBooleanKeysRunOnGpu) {
  auto data = makeRowVector(
      {"c0", "c2", "c3"},
      {makeNullableFlatVector<int64_t>(
           {0, 1, 2, 3, 4, std::nullopt, 7, 28, -1, 100}),
       makeNullableFlatVector<int32_t>(
           {-1, 0, 1, 2, std::nullopt, 1, 0, -1, 5, 1}),
       makeNullableFlatVector<bool>(
           {true,
            false,
            std::nullopt,
            true,
            true,
            false,
            std::nullopt,
            false,
            true,
            false})});
  std::string stateMap = "CASE c0";
  for (int state = 0; state < 29; ++state) {
    stateMap += fmt::format(" WHEN {} THEN 'STATE_{}'", state, state);
  }
  assertProjectMatchesVelox(
      {data},
      {stateMap + " ELSE concat('UNKNOWN_', cast(c0 AS VARCHAR)) END",
       stateMap + " END",
       "CASE c0 WHEN 0 THEN 'INVALID' WHEN 1 THEN 'MANUAL' "
       "WHEN 2 THEN 'MANUAL_LOW_SPEED' ELSE 'UNKNOWN' END",
       "CASE c0 WHEN 7 THEN 70 WHEN 28 THEN 280 WHEN -1 THEN -10 END",
       "CASE c2 WHEN CAST(-1 AS INTEGER) THEN 'neg' WHEN CAST(0 AS INTEGER) "
       "THEN 'zero' WHEN CAST(1 AS INTEGER) THEN 'one' END",
       "CASE c3 WHEN true THEN 'tp' WHEN false THEN 'not' ELSE 'unknown' END",
       "CASE c3 WHEN false THEN 1 WHEN true THEN 2 END"});
}

// Patch 123: a WHEN value repeated takes its first THEN (the lookup table
// keeps the first of equal values), a NULL WHEN value never matches (the
// branch is dropped, a bare NULL or a typed one), and a CASE left with one
// distinct value keeps the nested path.
TEST_F(
    CudfFilterProjectTest,
    constantCaseLookupDuplicateAndNullLiteralsRunOnGpu) {
  auto data = makeRowVector(
      {"c1"},
      {makeNullableFlatVector<StringView>(
          {"motorway",
           "trunk",
           "urban",
           std::nullopt,
           "residential",
           "other",
           "trunk ",
           ""})});
  assertProjectMatchesVelox(
      {data},
      {"CASE c1 WHEN 'trunk' THEN 1 WHEN 'urban' THEN 2 WHEN 'trunk' THEN 3 "
       "ELSE 0 END",
       "CASE c1 WHEN NULL THEN 9 WHEN 'trunk' THEN 1 WHEN 'urban' THEN 2 "
       "ELSE 0 END",
       "CASE c1 WHEN CAST(NULL AS VARCHAR) THEN 9 WHEN 'trunk' THEN 1 "
       "WHEN 'urban' THEN 2 ELSE 0 END",
       "CASE c1 WHEN 'trunk' THEN 1 WHEN 'trunk' THEN 2 ELSE 0 END",
       "CASE c1 WHEN 'trunk' THEN 1 WHEN 'urban' THEN 2 WHEN 'trunk' THEN 3 "
       "WHEN 'urban' THEN 4 WHEN 'other' THEN 5 END"});
}

// Patch 123: the ELSE as the subject itself (lookup_case_self: the subject is
// evaluated once, for the lookup and for the misses), as another input column
// (evaluated over every row, taken on a miss) and as an expression that would
// raise on the rows a WHEN value takes (the guard form masks it, as the CPU
// never evaluates it there).
TEST_F(
    CudfFilterProjectTest,
    constantCaseLookupElseColumnSubjectAndExpressionRunOnGpu) {
  auto data = makeRowVector(
      {"c0", "c1", "c4"},
      {makeNullableFlatVector<int64_t>({0, 1, 2, 3, std::nullopt, 0, 2, 1}),
       makeNullableFlatVector<StringView>(
           {" trunk",
            "urban ",
            "motorway",
            std::nullopt,
            "trunk",
            " urban ",
            "",
            "x"}),
       makeNullableFlatVector<int64_t>(
           {10, 20, 30, 40, 50, std::nullopt, 70, 80})});
  assertProjectMatchesVelox(
      {data},
      {"CASE c0 WHEN 1 THEN 10 WHEN 2 THEN 20 ELSE c0 END",
       "CASE c0 WHEN 1 THEN 10 WHEN 2 THEN 20 ELSE c4 END",
       "CASE c1 WHEN 'trunk' THEN 'T' WHEN 'urban' THEN 'U' ELSE c1 END",
       "CASE trim(c1) WHEN 'trunk' THEN 'T' WHEN 'urban' THEN 'U' "
       "ELSE trim(c1) END",
       "CASE trim(c1) WHEN 'trunk' THEN 'T' WHEN 'urban' THEN 'U' END",
       // element_at(ARRAY[..], 0) raises on both paths; the rows with 0 take
       // 'zero' and never reach it.
       "CASE c0 WHEN 0 THEN 'zero' WHEN 3 THEN 'three' "
       "ELSE element_at(ARRAY['a', 'b'], c0) END",
       "CASE c0 WHEN 0 THEN 'zero' WHEN 3 THEN 'three' "
       "ELSE concat('n', cast(c0 AS VARCHAR)) END",
       "CASE c1 WHEN 'x' THEN 'X' WHEN 'motorway' THEN 'M' "
       "ELSE upper(c1) END"});
}

// Patch 123: the lookup under other expressions: the precomputed child of an
// AST comparison or arithmetic, a function's argument, under the branch mask
// of an outer CASE (its masked rows miss, take the ELSE and are discarded), a
// lambda body and a filter.
TEST_F(CudfFilterProjectTest, constantCaseLookupNestedInExpressionsRunOnGpu) {
  using Strings = std::vector<std::optional<std::string>>;
  auto data = makeRowVector(
      {"c0", "c1", "c4"},
      {makeNullableFlatVector<int64_t>({1, 2, 3, 7, std::nullopt, 12, 5, 0}),
       makeNullableFlatVector<StringView>(
           {"motorway",
            "trunk",
            "urban",
            std::nullopt,
            "residential",
            "other",
            "trunk ",
            ""}),
       makeNullableArrayVector<std::string>({
           Strings{"a", "b", std::nullopt, "c"},
           Strings{"b"},
           Strings{},
           std::nullopt,
           Strings{std::nullopt},
           Strings{"a", "a"},
           Strings{"", "x"},
           Strings{"c", "b", "a"},
       })});
  assertPlanMatchesVelox(
      PlanBuilder(pool())
          .values({data})
          .project(
              {"CASE c1 WHEN 'trunk' THEN 1 WHEN 'urban' THEN 2 ELSE 0 END = 2",
               "CASE c1 WHEN 'trunk' THEN 1 WHEN 'urban' THEN 2 ELSE 0 END "
               "+ c0",
               "concat(CASE c1 WHEN 'trunk' THEN 'a' WHEN 'urban' THEN 'b' "
               "ELSE 'c' END, '_x')",
               "CASE WHEN c0 > 2 THEN CASE c1 WHEN 'trunk' THEN 1 "
               "WHEN 'urban' THEN 2 ELSE 0 END ELSE -1 END",
               "CASE WHEN c0 > 2 THEN CASE c1 WHEN 'trunk' THEN 'T' "
               "WHEN 'urban' THEN 'U' ELSE c1 END END",
               "coalesce(CASE c1 WHEN 'trunk' THEN 1 WHEN 'urban' THEN 2 END, "
               "-1)",
               "transform(c4, x -> CASE x WHEN 'a' THEN 1 WHEN 'b' THEN 2 "
               "ELSE 0 END)",
               "transform(c4, x -> CASE x WHEN 'a' THEN 'A' WHEN 'b' THEN 'B' "
               "ELSE x END)",
               "filter(c4, x -> CASE x WHEN 'a' THEN true WHEN 'b' THEN false "
               "END)"})
          .planNode());
  assertFilterMatchesVelox(
      {data},
      "CASE c1 WHEN 'trunk' THEN 1 WHEN 'urban' THEN 2 ELSE 0 END > 1",
      {"c0", "c1"});
}

// Patch 123: many branches (the telemetry's largest CASE has 33) over two
// batches, VARCHAR to BIGINT and BIGINT to VARCHAR, every key hit, misses and
// NULLs; with cudf.lookup_case_enabled off the nested switches give the same.
TEST_F(CudfFilterProjectTest, constantCaseLookupHundredBranchesRunOnGpu) {
  constexpr int kKeys = 100;
  constexpr int kRows = 1000;
  std::vector<std::optional<std::string>> words;
  std::vector<std::optional<int64_t>> numbers;
  for (int row = 0; row < kRows; ++row) {
    if (row % 17 == 0) {
      words.push_back(std::nullopt);
      numbers.push_back(std::nullopt);
    } else if (row % 13 == 0) {
      words.push_back(fmt::format("miss{}", row));
      numbers.push_back(1000 + row);
    } else {
      words.push_back(fmt::format("k{}", row % kKeys));
      numbers.push_back(row % kKeys);
    }
  }
  const auto batch = [&](int begin, int end) {
    return makeRowVector(
        {"c0", "c1"},
        {makeNullableFlatVector<int64_t>(std::vector<std::optional<int64_t>>(
             numbers.begin() + begin, numbers.begin() + end)),
         makeNullableFlatVector<std::string>(
             std::vector<std::optional<std::string>>(
                 words.begin() + begin, words.begin() + end))});
  };
  std::string varcharKeys = "CASE c1";
  std::string bigintKeys = "CASE c0";
  for (int key = 0; key < kKeys; ++key) {
    varcharKeys += fmt::format(" WHEN 'k{}' THEN {}", key, key);
    bigintKeys += fmt::format(" WHEN {} THEN 'v{}'", key, key);
  }
  auto plan = PlanBuilder()
                  .values({batch(0, kRows / 2), batch(kRows / 2, kRows)})
                  .project(
                      {varcharKeys + " ELSE -1 END",
                       varcharKeys + " END",
                       bigintKeys + " ELSE 'none' END",
                       bigintKeys + " END"})
                  .planNode();

  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto original = config.lookupCaseEnabled;
  SCOPE_EXIT {
    config.lookupCaseEnabled = original;
  };
  for (const bool lookup : {true, false}) {
    SCOPED_TRACE(fmt::format("lookup {}", lookup));
    config.lookupCaseEnabled = lookup;
    assertPlanMatchesVelox(plan);
  }
}

// Patch 123: the optimized trees. The parser's case() and the planner's
// switch(eq(..)) (built by hand: the parser never gives it for one subject)
// both become lookup_case; a repeated or NULL WHEN value is dropped; the ELSE
// as the subject gives lookup_case_self and an expression ELSE the guard form;
// a one-branch CASE stays if, a DECIMAL-keyed one the nested switches, a
// constant subject folds; with the lookup off the nested switches remain. The
// trees are compared, not their text (toString() prints a field as
// ROW["c1"]).
TEST_F(CudfFilterProjectTest, constantCaseLookupOptimizedTree) {
  auto data = makeRowVector(
      {"c0", "c1", "c2", "c3", "c4"},
      {makeNullableFlatVector<int64_t>({1, 2, 3, 7, std::nullopt, 12, 5, 0}),
       makeNullableFlatVector<StringView>(
           {"a", "b", "c", std::nullopt, "a", "", "b", "x"}),
       makeNullableFlatVector<int32_t>({-1, 0, 1, std::nullopt, 2, 0, -1, 5}),
       makeNullableFlatVector<bool>(
           {true, false, std::nullopt, true, false, true, false, true}),
       makeNullableFlatVector<int64_t>(
           {10, 20, 30, 40, std::nullopt, 60, 70, 80})});
  auto queryCtx = core::QueryCtx::create();
  const auto rowType = asRowType(data->type());
  const auto infer = [&](const std::string& sql) {
    auto untyped =
        parse::DuckSqlExpressionsParser(parse::ParseOptions{}).parseExpr(sql);
    return core::Expressions::inferTypes(untyped, rowType, pool());
  };
  const auto optimize = [&](const core::TypedExprPtr& expr) {
    return cudf_velox::optimizeForCudf(expr, queryCtx.get(), pool());
  };
  const auto callName = [](const core::TypedExprPtr& expr) -> std::string {
    return expr->isCallKind()
        ? expr->asUnchecked<core::CallTypedExpr>()->name()
        : expr->toString();
  };
  const auto call = [](const TypePtr& type,
                       std::vector<core::TypedExprPtr> inputs,
                       const std::string& name) -> core::TypedExprPtr {
    return std::make_shared<core::CallTypedExpr>(
        type, std::move(inputs), name);
  };
  const auto expectOptimizesTo = [&](const core::TypedExprPtr& expr,
                                     const core::TypedExprPtr& expected) {
    SCOPED_TRACE(expr->toString());
    const auto optimized = optimize(expr);
    EXPECT_TRUE(*optimized == *expected)
        << optimized->toString() << " vs " << expected->toString();
  };
  const auto& prefix = cudf_velox::CudfConfig::getInstance().functionNamePrefix;
  const auto c0 = infer("c0");
  const auto c1 = infer("c1");
  const auto lookup = call(
      BIGINT(),
      {c1, infer("'a'"), infer("1"), infer("'b'"), infer("2"), infer("0")},
      prefix + "lookup_case");
  // The parser form.
  expectOptimizesTo(
      infer("CASE c1 WHEN 'a' THEN 1 WHEN 'b' THEN 2 ELSE 0 END"), lookup);
  // The planner form: eq conditions over distinct but equal subject copies,
  // the literal on either side.
  expectOptimizesTo(
      call(
          BIGINT(),
          {call(BOOLEAN(), {infer("c1"), infer("'a'")}, "eq"),
           infer("1"),
           call(BOOLEAN(), {infer("'b'"), infer("c1")}, "eq"),
           infer("2"),
           infer("0")},
          "switch"),
      lookup);
  // A repeated WHEN value is dropped, a NULL one too.
  expectOptimizesTo(
      infer("CASE c1 WHEN 'a' THEN 1 WHEN 'b' THEN 2 WHEN 'a' THEN 3 "
            "WHEN NULL THEN 4 ELSE 0 END"),
      lookup);
  // Without an ELSE, and with the parser's NULL ELSE, which it drops.
  const auto lookupNoElse = call(
      BIGINT(),
      {c1, infer("'a'"), infer("1"), infer("'b'"), infer("2")},
      prefix + "lookup_case");
  expectOptimizesTo(
      infer("CASE c1 WHEN 'a' THEN 1 WHEN 'b' THEN 2 END"), lookupNoElse);
  expectOptimizesTo(
      infer("CASE c1 WHEN 'a' THEN 1 WHEN 'b' THEN 2 ELSE NULL END"),
      lookupNoElse);
  // The ELSE as the subject.
  expectOptimizesTo(
      infer("CASE c1 WHEN 'a' THEN 'A' WHEN 'b' THEN 'B' ELSE c1 END"),
      call(
          VARCHAR(),
          {c1, infer("'a'"), infer("'A'"), infer("'b'"), infer("'B'")},
          prefix + "lookup_case_self"));
  // INTEGER keys (the parser's BIGINT literals cast, folded before the
  // rewrite), BOOLEAN keys and the column ELSE forms, so that the run tests
  // cannot pass through the nested path unnoticed.
  const auto integerKey = [](int32_t value) -> core::TypedExprPtr {
    return std::make_shared<core::ConstantTypedExpr>(
        INTEGER(), Variant(value));
  };
  expectOptimizesTo(
      infer("CASE c2 WHEN CAST(-1 AS INTEGER) THEN 'neg' "
            "WHEN CAST(0 AS INTEGER) THEN 'zero' ELSE 'other' END"),
      call(
          VARCHAR(),
          {infer("c2"),
           integerKey(-1),
           infer("'neg'"),
           integerKey(0),
           infer("'zero'"),
           infer("'other'")},
          prefix + "lookup_case"));
  expectOptimizesTo(
      infer("CASE c3 WHEN true THEN 'tp' WHEN false THEN 'not' "
            "ELSE 'unknown' END"),
      call(
          VARCHAR(),
          {infer("c3"),
           infer("true"),
           infer("'tp'"),
           infer("false"),
           infer("'not'"),
           infer("'unknown'")},
          prefix + "lookup_case"));
  expectOptimizesTo(
      infer("CASE c0 WHEN 1 THEN 10 WHEN 2 THEN 20 ELSE c0 END"),
      call(
          BIGINT(),
          {c0, infer("1"), infer("10"), infer("2"), infer("20")},
          prefix + "lookup_case_self"));
  expectOptimizesTo(
      infer("CASE c0 WHEN 1 THEN 10 WHEN 2 THEN 20 ELSE c4 END"),
      call(
          BIGINT(),
          {c0, infer("1"), infer("10"), infer("2"), infer("20"), infer("c4")},
          prefix + "lookup_case"));
  // The guard form for an expression ELSE.
  core::TypedExprPtr keyList = std::make_shared<core::ConstantTypedExpr>(
      ARRAY(BIGINT()),
      Variant::array(
          {Variant(static_cast<int64_t>(1)),
           Variant(static_cast<int64_t>(2))}));
  expectOptimizesTo(
      infer("CASE c0 WHEN 1 THEN 'a' WHEN 2 THEN 'b' "
            "ELSE concat('u', cast(c0 AS VARCHAR)) END"),
      call(
          VARCHAR(),
          {call(BOOLEAN(), {c0, keyList}, "in"),
           call(
               VARCHAR(),
               {c0, infer("1"), infer("'a'"), infer("2"), infer("'b'")},
               prefix + "lookup_case"),
           optimize(infer("concat('u', cast(c0 AS VARCHAR))"))},
          "switch"));
  // One branch stays if; a DECIMAL subject keeps the nested switches; a
  // constant subject folds.
  EXPECT_EQ(
      callName(optimize(infer("CASE c1 WHEN 'a' THEN 1 ELSE 0 END"))), "if");
  EXPECT_EQ(
      callName(optimize(infer(
          "CASE CAST(c0 AS DECIMAL(10, 2)) WHEN CAST(1 AS DECIMAL(10, 2)) "
          "THEN 1 WHEN CAST(2 AS DECIMAL(10, 2)) THEN 2 ELSE 0 END"))),
      "switch");
  const core::TypedExprPtr one = std::make_shared<core::ConstantTypedExpr>(
      BIGINT(), Variant(static_cast<int64_t>(1)));
  expectOptimizesTo(
      infer("CASE 'x' WHEN 'x' THEN 1 WHEN 'y' THEN 2 ELSE 0 END"), one);
  // A subject that references no input column folds only once the
  // simplification exposes its constant (Patch 75: the dereference of a
  // constant field of CAST(ROW(..)), here plain and under lower()): the CASE
  // keeps the nested switches and folds to a constant with the lookup on as
  // with it off; a lookup_case over it would fold its subject in the next
  // round and have no evaluator. Built by hand, as the parser gives no
  // dereference of a cast.
  const auto rowFieldCase = [&](const char* literal,
                                bool underLower) -> core::TypedExprPtr {
    core::TypedExprPtr rowConstructor = std::make_shared<core::CallTypedExpr>(
        ROW({BIGINT(), VARCHAR()}),
        std::vector<core::TypedExprPtr>{
            c0,
            std::make_shared<core::ConstantTypedExpr>(
                VARCHAR(), Variant(literal))},
        "row_constructor");
    core::TypedExprPtr cast = std::make_shared<core::CastTypedExpr>(
        ROW({"a", "b"}, {VARCHAR(), VARCHAR()}), rowConstructor, false);
    core::TypedExprPtr subject =
        std::make_shared<core::DereferenceTypedExpr>(VARCHAR(), cast, 1);
    if (underLower) {
      subject = call(VARCHAR(), {subject}, "lower");
    }
    return call(
        BIGINT(),
        {subject,
         infer("'x'"),
         infer("1"),
         infer("'y'"),
         infer("2"),
         infer("0")},
        "case");
  };
  expectOptimizesTo(rowFieldCase("x", false), one);
  expectOptimizesTo(rowFieldCase("X", true), one);
  // With the lookup off, the nested switches as before, and the same folds
  // (Patch 124: the first-match rewrite off too, which would otherwise take
  // the total switch of eq conditions; its own tests cover that form).
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto original = config.lookupCaseEnabled;
  const auto originalFirstMatch = config.firstMatchCaseEnabled;
  SCOPE_EXIT {
    config.lookupCaseEnabled = original;
    config.firstMatchCaseEnabled = originalFirstMatch;
  };
  config.lookupCaseEnabled = false;
  config.firstMatchCaseEnabled = false;
  const auto nested =
      optimize(infer("CASE c1 WHEN 'a' THEN 1 WHEN 'b' THEN 2 ELSE 0 END"));
  EXPECT_EQ(callName(nested), "switch");
  ASSERT_EQ(nested->inputs().size(), 3u) << nested->toString();
  EXPECT_EQ(callName(nested->inputs()[0]), "eq");
  EXPECT_EQ(callName(nested->inputs()[2]), "switch");
  expectOptimizesTo(rowFieldCase("x", false), one);
  expectOptimizesTo(rowFieldCase("X", true), one);
}

// Patch 123: the planner's form runs: a typed NULL ELSE (the parser drops
// ELSE NULL), BOOLEAN keys and the literal on the left of eq, built by hand
// as presto_cpp plans them; and a batch without rows probes an empty table.
TEST_F(
    CudfFilterProjectTest,
    constantCaseLookupPlannerFormAndEmptyBatchRunOnGpu) {
  auto data = makeRowVector(
      {"c0", "c1", "c3"},
      {makeNullableFlatVector<int64_t>({1, 2, 3, 7, std::nullopt, 12, 5, 0}),
       makeNullableFlatVector<StringView>(
           {"a", "b", "c", std::nullopt, "a", "", "b", "x"}),
       makeNullableFlatVector<bool>(
           {true,
            false,
            std::nullopt,
            true,
            false,
            true,
            std::nullopt,
            false})});
  const auto field = [](const std::string& name,
                        const TypePtr& type) -> core::TypedExprPtr {
    return std::make_shared<core::FieldAccessTypedExpr>(type, name);
  };
  const auto constant = [](const TypePtr& type,
                           Variant value) -> core::TypedExprPtr {
    return std::make_shared<core::ConstantTypedExpr>(type, std::move(value));
  };
  const auto call = [](const TypePtr& type,
                       std::vector<core::TypedExprPtr> inputs,
                       const std::string& name) -> core::TypedExprPtr {
    return std::make_shared<core::CallTypedExpr>(
        type, std::move(inputs), name);
  };
  const auto eq = [&](core::TypedExprPtr left, core::TypedExprPtr right) {
    return call(BOOLEAN(), {std::move(left), std::move(right)}, "eq");
  };
  // switch(eq(c1, 'a'), 1, eq('b', c1), 2, CAST(NULL AS BIGINT))
  const auto nullElse = call(
      BIGINT(),
      {eq(field("c1", VARCHAR()), constant(VARCHAR(), "a")),
       constant(BIGINT(), static_cast<int64_t>(1)),
       eq(constant(VARCHAR(), "b"), field("c1", VARCHAR())),
       constant(BIGINT(), static_cast<int64_t>(2)),
       core::ConstantTypedExpr::makeNull(BIGINT())},
      "switch");
  // switch(eq(c3, true), 'tp', eq(c3, false), 'not', 'unknown')
  const auto booleanKeys = call(
      VARCHAR(),
      {eq(field("c3", BOOLEAN()), constant(BOOLEAN(), true)),
       constant(VARCHAR(), "tp"),
       eq(field("c3", BOOLEAN()), constant(BOOLEAN(), false)),
       constant(VARCHAR(), "not"),
       constant(VARCHAR(), "unknown")},
      "switch");
  // switch(eq(c0, 1), 'one', eq(c0, 2), 'two'): no ELSE.
  const auto noElse = call(
      VARCHAR(),
      {eq(field("c0", BIGINT()), constant(BIGINT(), static_cast<int64_t>(1))),
       constant(VARCHAR(), "one"),
       eq(field("c0", BIGINT()), constant(BIGINT(), static_cast<int64_t>(2))),
       constant(VARCHAR(), "two")},
      "switch");
  assertPlanMatchesVelox(
      PlanBuilder()
          .values({data})
          .projectExpressions({nullElse, booleanKeys, noElse})
          .planNode());
  // No row reaches the lookup.
  assertPlanMatchesVelox(
      PlanBuilder()
          .values({data})
          .filter("c0 > 1000")
          .project(
              {"CASE c1 WHEN 'a' THEN 1 WHEN 'b' THEN 2 ELSE 0 END",
               "CASE c1 WHEN 'a' THEN 'A' WHEN 'b' THEN 'B' ELSE c1 END"})
          .planNode());
}

// Patch 124 ------------------------------------------------------------------

// The strings of the G02463-shaped REGEXP_LIKE chain: rows that several
// branches match (the first wins), raw case against lower case, the FP diff
// prefix with and without a remainder, whitespace, the empty string, NULL and
// multibyte characters.
std::vector<std::optional<std::string>> regexpChainStrings() {
  return {
      "Test : alpha",
      "test : x",
      "Windowing issue",
      "Uncontrollable Oversteer in a turn while lane keep",
      "uncontrollable oversteer in a turn",
      "Uncontrollable oversteer",
      "Reactive Agents non VRU",
      "reactive agents VRU",
      "FP DIFF  abc",
      "fp diff",
      "  gt  ",
      "",
      "   ",
      std::nullopt,
      "héllo wörld categorization",
      "Sim: categorization",
      "Sim : reactive agents vru",
  };
}

// The nine WHEN branches of that chain over c2: the first over the raw
// column, the others over lower(c2), two ANDs sharing a term with a third
// plain branch, three column-valued THENs (the (?i) replace among them);
// 'elseClause' is " ELSE <expression>" or "".
std::string regexpChainSql(const std::string& elseClause) {
  return "CASE"
         " WHEN regexp_like(c2, '^(Test|Sim|Eval)\\s*:') THEN trim(c2)"
         " WHEN regexp_like(lower(c2), 'windowing') THEN 'Sim : Windowing'"
         " WHEN regexp_like(lower(c2), 'categorization')"
         " THEN 'Sim : Categorization'"
         " WHEN regexp_like(lower(c2), 'uncontrollable oversteer')"
         " AND regexp_like(lower(c2), 'lane keep') THEN 'Eval : Oversteer LKA'"
         " WHEN regexp_like(lower(c2), 'uncontrollable oversteer')"
         " AND regexp_like(lower(c2), 'turn') THEN 'Eval : Oversteer turn'"
         " WHEN regexp_like(lower(c2), 'uncontrollable oversteer')"
         " THEN concat('Sim : ', trim(c2))"
         " WHEN regexp_like(lower(c2), 'reactive agents')"
         " AND regexp_like(lower(c2), 'non vru|non-vru')"
         " THEN 'Sim : Reactive non-VRU'"
         " WHEN regexp_like(lower(c2), 'reactive agents') THEN 'Sim : Reactive'"
         " WHEN regexp_like(lower(c2), '^fp diff')"
         " THEN concat('Eval : FP diff ',"
         " trim(regexp_replace(c2, '(?i)^fp diff\\s*', '')))" +
      elseClause + " END";
}

// The name of the call optimizeForCudf() leaves at the root of 'sql' over
// 'rowType', or its text for a non-call.
std::string optimizedCallName(
    const std::string& sql,
    const RowTypePtr& rowType,
    memory::MemoryPool* pool) {
  auto queryCtx = core::QueryCtx::create();
  auto untyped =
      parse::DuckSqlExpressionsParser(parse::ParseOptions{}).parseExpr(sql);
  const auto optimized = cudf_velox::optimizeForCudf(
      core::Expressions::inferTypes(untyped, rowType, pool),
      queryCtx.get(),
      pool);
  return optimized->isCallKind()
      ? optimized->asUnchecked<core::CallTypedExpr>()->name()
      : optimized->toString();
}

// The evaluator the operators compile for 'sql' over 'rowType' when its root
// is a first_match_case, nullptr when another evaluator takes the root.
std::shared_ptr<cudf_velox::prestosql::FirstMatchCaseExpression>
compileFirstMatchCase(
    const std::string& sql,
    const RowTypePtr& rowType,
    memory::MemoryPool* pool) {
  auto queryCtx = core::QueryCtx::create();
  auto untyped =
      parse::DuckSqlExpressionsParser(parse::ParseOptions{}).parseExpr(sql);
  const auto optimized = cudf_velox::optimizeForCudf(
      core::Expressions::inferTypes(untyped, rowType, pool),
      queryCtx.get(),
      pool);
  return std::dynamic_pointer_cast<
      cudf_velox::prestosql::FirstMatchCaseExpression>(
      cudf_velox::createCudfExpression(
          optimized, rowType, pool, queryCtx->queryConfig()));
}

// Patch 124: a searched CASE of two or more WHEN branches whose conditions and
// column-valued branches cannot raise on any row runs as one first_match_case
// (FirstMatchCaseExpression): every condition term and column branch is
// evaluated once, unmasked, and the first TRUE condition in WHEN order is
// selected by one kernel and one gather. The chain of G02463 with a column
// ELSE, without an ELSE, with a constant ELSE and with a typed NULL ELSE, and
// under another function; the first matching branch wins over the later ones,
// the raw-column branch over the lower-case ones, a NULL subject gives NULL
// through the column ELSE, lower(c2) and trim(c2) are shared.
TEST_F(CudfFilterProjectTest, firstMatchCaseRegexpChainMatchesCpu) {
  const auto strings = regexpChainStrings();
  auto data = makeRowVector(
      {"c0", "c2"},
      {makeFlatVector<int64_t>(
           strings.size(), [](auto row) { return static_cast<int64_t>(row); }),
       makeNullableFlatVector<std::string>(strings)});
  const auto columnElse = regexpChainSql(" ELSE concat('Test : ', trim(c2))");
  assertProjectMatchesVelox(
      {data},
      {columnElse,
       regexpChainSql(""),
       regexpChainSql(" ELSE 'Test : other'"),
       regexpChainSql(" ELSE CAST(NULL AS VARCHAR)"),
       "concat('<', " + columnElse + ", '>')",
       "length(" + regexpChainSql("") + ")"});
  const auto rowType = asRowType(data->type());
  const auto& prefix = cudf_velox::CudfConfig::getInstance().functionNamePrefix;
  EXPECT_EQ(
      optimizedCallName(columnElse, rowType, pool()),
      prefix + "first_match_case");
  auto evaluator = compileFirstMatchCase(columnElse, rowType, pool());
  ASSERT_NE(evaluator, nullptr);
  EXPECT_EQ(evaluator->numBranches(), 9);
  // Nine conditions, three of them ANDs of two terms.
  EXPECT_EQ(evaluator->numTerms(), 12);
  // trim(c2), concat('Sim : ', ..), concat('Eval : FP diff ', ..), the ELSE.
  EXPECT_EQ(evaluator->numColumnBranches(), 4);
  // lower(c2), trim(c2), and the two terms shared by three and two
  // conditions (uncontrollable oversteer, reactive agents).
  EXPECT_EQ(evaluator->numHoisted(), 4u);
  // The THEN trim(c2) is itself hoisted (it occurs in two concats too), so
  // that column branch is a bare reference to the second hoisted column
  // (lower(c2) is seen first, in W02; the two shared terms are larger) and
  // the byte bound measures that column's allocation on the host; the three
  // concats are owned results, measured the same way, so the bound reads
  // nothing back from the device for this chain.
  EXPECT_EQ(evaluator->hoistedColumnOfBranch(0), 1);
  EXPECT_EQ(evaluator->hoistedColumnOfBranch(1), -1);
  EXPECT_EQ(evaluator->hoistedColumnOfBranch(2), -1);
  EXPECT_EQ(evaluator->hoistedColumnOfBranch(3), -1);
}

// Patch 124: constant THENs alone (the G00132 and G01453 shapes, 97% of the
// telemetry's string CASEs): the single gather from the constants table, over
// LIKE and comparison conditions, with a constant ELSE, without one and with
// a typed NULL THEN that stays NULL; BIGINT, BOOLEAN, DOUBLE, DATE and
// TIMESTAMP results, and under arithmetic. A DECIMAL result has no constant
// table row and keeps the nested switches, which still equal the CPU.
TEST_F(CudfFilterProjectTest, firstMatchCaseConstantBranchesMatchCpu) {
  auto data = makeRowVector(
      {"c0", "c2"},
      {makeNullableFlatVector<int32_t>(
           {1, 2, 3, 6, 9, std::nullopt, 0, -4, 7, 2}),
       makeNullableFlatVector<std::string>(
           {"alpha",
            "abc",
            "xbx",
            "b",
            std::nullopt,
            "A",
            "",
            "ab",
            "zz",
            "about"})});
  const std::string like =
      "CASE WHEN c2 LIKE 'a%' THEN 1 WHEN c2 LIKE '%b%' THEN 2 "
      "WHEN c0 > 5 THEN 3 WHEN c0 = 2 THEN 4";
  const std::string decimal =
      "CASE WHEN c0 > 5 THEN CAST(1.25 AS DECIMAL(10, 2)) "
      "WHEN c0 > 2 THEN CAST(2.5 AS DECIMAL(10, 2)) "
      "ELSE CAST(0 AS DECIMAL(10, 2)) END";
  const std::string dates =
      "CASE WHEN c0 > 5 THEN CAST('2024-01-01' AS DATE) "
      "WHEN c0 > 2 THEN CAST('2023-06-30' AS DATE) "
      "ELSE CAST('2020-02-29' AS DATE) END";
  assertProjectMatchesVelox(
      {data},
      {like + " ELSE 0 END",
       like + " END",
       "CASE WHEN c2 LIKE 'a%' THEN 1 WHEN c2 LIKE '%b%' THEN "
       "CAST(NULL AS BIGINT) WHEN c0 > 5 THEN 3 ELSE 9 END",
       "CASE WHEN c0 > 5 THEN true WHEN c0 > 2 THEN false "
       "WHEN c2 = '' THEN true END",
       "CASE WHEN c0 > 5 THEN 1.5 WHEN c0 > 2 THEN 2.5 "
       "WHEN c2 LIKE 'a%' THEN -0.25 ELSE 0.0 END",
       dates,
       "CASE WHEN c0 > 5 THEN TIMESTAMP '2024-01-01 00:00:00' "
       "WHEN c0 > 2 THEN TIMESTAMP '2023-06-30 12:34:56' END",
       decimal,
       "(" + like + " ELSE 0 END) * 10 + c0"});
  const auto rowType = asRowType(data->type());
  const auto& prefix = cudf_velox::CudfConfig::getInstance().functionNamePrefix;
  EXPECT_EQ(
      optimizedCallName(like + " ELSE 0 END", rowType, pool()),
      prefix + "first_match_case");
  EXPECT_EQ(
      optimizedCallName(dates, rowType, pool()), prefix + "first_match_case");
  EXPECT_EQ(optimizedCallName(decimal, rowType, pool()), "switch");
  auto evaluator = compileFirstMatchCase(like + " END", rowType, pool());
  ASSERT_NE(evaluator, nullptr);
  EXPECT_EQ(evaluator->numBranches(), 4);
  EXPECT_EQ(evaluator->numColumnBranches(), 0);
}

// Patch 124: a NULL condition is not TRUE and does not stop the scan: a
// regexp_like over a NULL string, a comparison over a NULL integer, a
// nullable BOOLEAN column as a bare condition, and the AND-terms NULL AND
// TRUE, TRUE AND NULL and NULL AND FALSE, folded into the kernel, interleaved
// with TRUE and FALSE conditions; a row with every condition NULL takes the
// ELSE, NULL without one.
TEST_F(
    CudfFilterProjectTest,
    firstMatchCaseNullConditionsTakeLaterBranchOrElse) {
  auto data = makeRowVector(
      {"c0", "c2", "c3"},
      {makeNullableFlatVector<int32_t>(
           {7, std::nullopt, 3, std::nullopt, -1, 9, std::nullopt, 4}),
       makeNullableFlatVector<std::string>(
           {"alpha",
            std::nullopt,
            "beta",
            "abc",
            std::nullopt,
            "gamma",
            std::nullopt,
            "a"}),
       makeNullableFlatVector<bool>(
           {std::nullopt,
            true,
            false,
            std::nullopt,
            true,
            std::nullopt,
            std::nullopt,
            false})});
  assertProjectMatchesVelox(
      {data},
      {"CASE WHEN regexp_like(c2, '^a') THEN 1 WHEN c0 > 5 THEN 2 "
       "WHEN c3 THEN 3 WHEN c0 < 0 THEN 4 ELSE 0 END",
       "CASE WHEN regexp_like(c2, '^a') THEN 1 WHEN c0 > 5 THEN 2 "
       "WHEN c3 THEN 3 WHEN c0 < 0 THEN 4 END",
       "CASE WHEN c3 AND c0 > 5 THEN 1 WHEN c0 > 5 AND c3 THEN 2 "
       "WHEN c3 AND c0 <= 5 THEN 3 WHEN c0 IS NULL AND c3 IS NULL THEN 4 "
       "ELSE 0 END",
       "CASE WHEN c3 THEN 'yes' WHEN NOT c3 THEN 'no' "
       "WHEN c0 IS NULL THEN 'null-int' ELSE 'unknown' END",
       "CASE WHEN c0 > 5 AND c3 THEN 1 WHEN c3 OR c0 > 100 THEN 2 "
       "WHEN c0 IS NOT NULL THEN 3 END",
       // A chain of three terms, flattened recursively.
       "CASE WHEN c3 AND regexp_like(c2, 'a') AND c0 > 0 THEN 'all' "
       "WHEN c3 AND regexp_like(c2, 'a') THEN 'two' WHEN c3 THEN 'one' "
       "ELSE 'none' END"});
}

// Patch 124: column-valued THENs and ELSEs: an input column, a concat of two,
// upper and lower, trim as the ELSE (the lookup_case_self sibling shape),
// every branch a column; rows where the selected branch is NULL stay NULL.
TEST_F(CudfFilterProjectTest, firstMatchCaseColumnBranchesAndElse) {
  // c0 is a BIGINT: with an INTEGER column the parser's BIGINT literals make
  // the type inference cast c0 in every condition, and that shared cast is
  // (rightly) hoisted once, which the white-box counts below do not expect.
  auto data = makeRowVector(
      {"c0", "c2", "c3"},
      {makeNullableFlatVector<int64_t>({7, 3, 1, 9, std::nullopt, 4, 0, 8}),
       makeNullableFlatVector<std::string>(
           {"x", std::nullopt, "one", "y", "n", std::nullopt, "e", "x"}),
       makeNullableFlatVector<std::string>(
           {std::nullopt, "y", "t", "y", "u", "v", std::nullopt, " pad "})});
  assertProjectMatchesVelox(
      {data},
      {"CASE WHEN c0 > 5 THEN c2 WHEN c0 > 2 THEN concat(c2, c3) "
       "WHEN c0 = 1 THEN 'one' ELSE c3 END",
       "CASE WHEN c0 > 5 THEN c2 WHEN c0 > 2 THEN 'two-plus' ELSE trim(c3) END",
       "CASE WHEN c0 > 5 THEN upper(c2) WHEN c0 > 2 THEN lower(c3) END",
       "CASE WHEN c2 = 'x' THEN c3 WHEN c3 = 'y' THEN c2 "
       "ELSE concat(c2, '/', c3) END",
       "CASE WHEN c0 > 5 THEN c2 WHEN c0 > 2 THEN c3 ELSE concat(c3, c2) END"});
  // A bare input column as a THEN or ELSE (c2, c3) is no hoisted column: the
  // byte bound measures its view (its character count is not read back in a
  // batch below kFirstMatchByteBoundMinRows rows); the concat is owned.
  auto evaluator = compileFirstMatchCase(
      "CASE WHEN c0 > 5 THEN c2 WHEN c0 > 2 THEN concat(c2, c3) "
      "WHEN c0 = 1 THEN 'one' ELSE c3 END",
      asRowType(data->type()),
      pool());
  ASSERT_NE(evaluator, nullptr);
  EXPECT_EQ(evaluator->numColumnBranches(), 3);
  EXPECT_EQ(evaluator->numHoisted(), 0u);
  EXPECT_EQ(evaluator->hoistedColumnOfBranch(0), -1);
  EXPECT_EQ(evaluator->hoistedColumnOfBranch(1), -1);
  EXPECT_EQ(evaluator->hoistedColumnOfBranch(2), -1);
}

// Patch 124: nested CASEs: an inner multi-branch CASE in a THEN, in the ELSE
// and in a condition is its own first_match_case under the outer one (the
// kTotal entry admits it); an if() in a THEN keeps its single SwitchFunction;
// a constant simple CASE in a THEN keeps its lookup_case.
TEST_F(CudfFilterProjectTest, firstMatchCaseNestedCases) {
  auto data = makeRowVector(
      {"c0", "c2"},
      {makeNullableFlatVector<int32_t>({7, 3, 1, 9, std::nullopt, 4, 0, 8}),
       makeNullableFlatVector<std::string>(
           {"apple",
            "banana",
            "cherry",
            "avocado",
            "b",
            std::nullopt,
            "a",
            "zzz"})});
  const std::string inner =
      "(CASE WHEN c2 LIKE 'a%' THEN 'x' WHEN c2 LIKE 'b%' THEN 'y' "
      "ELSE 'z' END)";
  const auto innerInThen = "CASE WHEN c0 > 5 THEN " + inner +
      " WHEN c0 > 2 THEN 'mid' ELSE 'low' END";
  assertProjectMatchesVelox(
      {data},
      {innerInThen,
       "CASE WHEN c0 > 5 THEN 'high' WHEN c0 > 2 THEN 'mid' ELSE " + inner +
           " END",
       "CASE WHEN " + inner + " = 'x' THEN 1 WHEN c0 > 2 THEN 2 ELSE 3 END",
       "CASE WHEN c0 > 5 THEN if(c2 LIKE 'a%', 'A', 'other') "
       "WHEN c0 > 2 THEN 'mid' ELSE 'low' END",
       "CASE WHEN c0 > 5 THEN (CASE c2 WHEN 'apple' THEN 'fruit' "
       "WHEN 'zzz' THEN 'last' ELSE 'other' END) WHEN c0 > 2 THEN 'mid' "
       "ELSE 'low' END"});
  auto evaluator =
      compileFirstMatchCase(innerInThen, asRowType(data->type()), pool());
  ASSERT_NE(evaluator, nullptr);
  EXPECT_EQ(evaluator->numBranches(), 2);
  EXPECT_EQ(evaluator->numColumnBranches(), 1);
}

// Patch 124: a CASE with a node that may raise on a row keeps the masked
// nested switches, whose branches see only their rows: an integer divide, an
// element_at over an array (index 0 raises) and, by the optimized tree alone,
// a CAST from VARCHAR in a THEN and a date_parse condition; a TRY_CAST, which
// gives NULL instead, is admitted.
TEST_F(
    CudfFilterProjectTest,
    firstMatchCaseKeepsNestedSwitchWhenABranchMayRaise) {
  auto data = makeRowVector(
      {"c0", "c2"},
      {makeNullableFlatVector<int64_t>({3, 0, -2, 7, std::nullopt, 1, 2, 0}),
       makeNullableFlatVector<std::string>(
           {"1", "x", "22", "y", "3", "n", "n", "x"})});
  const auto rowType = asRowType(data->type());
  const auto& prefix = cudf_velox::CudfConfig::getInstance().functionNamePrefix;
  const std::string divide =
      "CASE WHEN c0 > 0 THEN 100 / c0 WHEN c0 = 0 THEN -1 ELSE 0 END";
  const std::string elementAt =
      "CASE WHEN c2 = 'n' THEN element_at(ARRAY[10, 20], c0) "
      "WHEN c2 = 'y' THEN 7 ELSE 0 END";
  // Conditions over two columns, so that Patch 123's constant-keyed rewrite
  // (which takes eq conditions over one subject with constant THENs first and
  // leaves a 3-input guard switch) does not claim the shape.
  const std::string tryCast =
      "CASE WHEN c0 > 5 THEN -1 WHEN c2 = 'y' THEN -2 "
      "ELSE TRY_CAST(c2 AS BIGINT) END";
  assertProjectMatchesVelox({data}, {divide, elementAt, tryCast});
  EXPECT_EQ(optimizedCallName(divide, rowType, pool()), "switch");
  EXPECT_EQ(optimizedCallName(elementAt, rowType, pool()), "switch");
  EXPECT_EQ(
      optimizedCallName(
          "CASE WHEN c2 = 'x' THEN -1 WHEN c2 = 'y' THEN -2 "
          "ELSE CAST(c2 AS BIGINT) END",
          rowType,
          pool()),
      "switch");
  EXPECT_EQ(
      optimizedCallName(
          "CASE WHEN date_parse(c2, '%Y-%m-%d') IS NOT NULL THEN 1 "
          "WHEN c0 > 0 THEN 2 ELSE 3 END",
          rowType,
          pool()),
      "switch");
  EXPECT_EQ(
      optimizedCallName(tryCast, rowType, pool()), prefix + "first_match_case");
}

// Patch 124: the G04756 shape, twelve conditions over lower(trim(c2)), two
// ANDs sharing a term with a third plain condition, trim(c2) in two branches
// and the ELSE: equal to the CPU with the sharing on and off; with it on,
// trim(c2), lower(trim(c2)) and the shared term are hoisted into synthetic
// columns, evaluated once each.
TEST_F(CudfFilterProjectTest, firstMatchCaseSharedSubexpressions) {
  auto data = makeRowVector(
      {"c2"},
      {makeNullableFlatVector<std::string>(
          {" Alpha one ",
           "BETA one",
           "beta two",
           "beta three",
           "p7 here",
           "P12",
           "nothing",
           std::nullopt,
           "",
           "  ",
           "alpha beta",
           "p5p6"})});
  const std::string subject = "lower(trim(c2))";
  std::string sql = "CASE";
  sql += " WHEN regexp_like(" + subject + ", 'alpha') THEN trim(c2)";
  sql += " WHEN regexp_like(" + subject + ", 'beta') AND regexp_like(" +
      subject + ", 'one') THEN 'B1'";
  sql += " WHEN regexp_like(" + subject + ", 'beta') AND regexp_like(" +
      subject + ", 'two') THEN 'B2'";
  sql += " WHEN regexp_like(" + subject +
      ", 'beta') THEN concat('b: ', trim(c2))";
  for (int i = 5; i <= 12; ++i) {
    sql += fmt::format(
        " WHEN regexp_like({}, 'p{}') THEN 'P{}'", subject, i, i);
  }
  sql += " ELSE concat('e: ', trim(c2)) END";
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto original = config.firstMatchCaseCseEnabled;
  SCOPE_EXIT {
    config.firstMatchCaseCseEnabled = original;
  };
  for (const bool cse : {true, false}) {
    SCOPED_TRACE(fmt::format("cse {}", cse));
    config.firstMatchCaseCseEnabled = cse;
    assertProjectMatchesVelox({data}, {sql});
    auto evaluator =
        compileFirstMatchCase(sql, asRowType(data->type()), pool());
    ASSERT_NE(evaluator, nullptr);
    EXPECT_EQ(evaluator->numBranches(), 12);
    EXPECT_EQ(evaluator->numTerms(), 14);
    EXPECT_EQ(evaluator->numColumnBranches(), 3);
    EXPECT_EQ(evaluator->numHoisted(), cse ? 3u : 0u);
  }
}

// Patch 124: many branches over two batches, so that the evaluator and its
// constants table serve more than one batch: a 40-branch LIKE chain (the
// pattern 'k1%' also matches k10 to k19: the first branch wins), one of 64,
// the most the kernel's parameter block holds, and one of 65, which keeps the
// nested switches and gives the same.
TEST_F(CudfFilterProjectTest, firstMatchCaseManyBranches) {
  constexpr int kRows = 1000;
  std::vector<std::optional<std::string>> words;
  for (int row = 0; row < kRows; ++row) {
    if (row % 17 == 0) {
      words.push_back(std::nullopt);
    } else if (row % 13 == 0) {
      words.push_back(fmt::format("miss{}", row));
    } else {
      words.push_back(fmt::format("k{}x", row % 70));
    }
  }
  const auto batch = [&](int begin, int end) {
    return makeRowVector(
        {"c1"},
        {makeNullableFlatVector<std::string>(
            std::vector<std::optional<std::string>>(
                words.begin() + begin, words.begin() + end))});
  };
  const auto chain = [](int numBranches, const std::string& elseClause) {
    std::string sql = "CASE";
    for (int key = 0; key < numBranches; ++key) {
      sql += fmt::format(" WHEN c1 LIKE 'k{}%' THEN {}", key, key);
    }
    return sql + elseClause + " END";
  };
  assertPlanMatchesVelox(
      PlanBuilder()
          .values({batch(0, kRows / 2), batch(kRows / 2, kRows)})
          .project(
              {chain(40, " ELSE -1"),
               chain(40, ""),
               chain(64, ""),
               chain(65, " ELSE -1"),
               chain(65, "")})
          .planNode());
  const auto rowType = ROW({{"c1", VARCHAR()}});
  const auto& prefix = cudf_velox::CudfConfig::getInstance().functionNamePrefix;
  EXPECT_EQ(
      optimizedCallName(chain(40, " ELSE -1"), rowType, pool()),
      prefix + "first_match_case");
  EXPECT_EQ(
      optimizedCallName(chain(64, ""), rowType, pool()),
      prefix + "first_match_case");
  EXPECT_EQ(
      optimizedCallName(chain(65, " ELSE -1"), rowType, pool()), "switch");
}

// Patch 124: the chain in a filter and a projection of one FilterProject (the
// Patch 91 conjunct path compiles the same optimized tree): G02536's node 83,
// the family of the canonical name selecting the rows, and G02463's node
// 422, the chain under lower() and a regex in the filter.
TEST_F(CudfFilterProjectTest, firstMatchCaseInFilterAndProjection) {
  const auto strings = regexpChainStrings();
  auto data = makeRowVector(
      {"c0", "c2"},
      {makeFlatVector<int64_t>(
           strings.size(), [](auto row) { return static_cast<int64_t>(row); }),
       makeNullableFlatVector<std::string>(strings)});
  const auto chain = regexpChainSql(" ELSE concat('Test : ', trim(c2))");
  assertPlanMatchesVelox(
      PlanBuilder(pool())
          .values({data})
          .filter(
              "trim(split_part(" + chain + ", ' : ', 1)) IN ('Test', 'Sim')")
          .project({chain, "c0"})
          .planNode());
  assertPlanMatchesVelox(
      PlanBuilder(pool())
          .values({data})
          .filter("NOT regexp_like(lower(" + chain + "), '@nvidia\\.com$')")
          .project({chain, "c0"})
          .planNode());
}

// Patch 124: the rewrite reaches a lambda body (a CASE over the element in a
// transform and an any_match, compiled against the body's schema), and the
// G00132 template, ten any_match conditions whose bodies share lower(x)
// structurally: the sharing never enters a lambda body, so nothing is hoisted
// and the outer CASE equals the CPU.
TEST_F(CudfFilterProjectTest, firstMatchCaseInsideLambdaBody) {
  using Strings = std::vector<std::optional<std::string>>;
  auto data = makeRowVector(
      {"c0", "c4"},
      {makeNullableFlatVector<int32_t>({1, 2, 3, 4, 5, 6}),
       makeNullableArrayVector<std::string>({
           Strings{"alpha", "beta", std::nullopt, ""},
           Strings{"P", "q"},
           Strings{},
           std::nullopt,
           Strings{std::nullopt},
           Strings{"zz", "p5 and p1"},
       })});
  std::string outer = "CASE";
  for (int i = 0; i < 10; ++i) {
    outer += fmt::format(
        " WHEN any_match(c4, x -> lower(x) LIKE '%p{}%') THEN 'g{}'", i, i);
  }
  outer += " ELSE 'none' END";
  assertProjectMatchesVelox(
      {data},
      {"transform(c4, x -> CASE WHEN x LIKE '%a%' THEN 'A' "
       "WHEN x LIKE '%b%' THEN 'B' ELSE x END)",
       "any_match(c4, x -> CASE WHEN lower(x) = 'p' THEN true "
       "WHEN lower(x) = 'q' THEN false END)",
       outer});
  auto evaluator =
      compileFirstMatchCase(outer, asRowType(data->type()), pool());
  ASSERT_NE(evaluator, nullptr);
  EXPECT_EQ(evaluator->numBranches(), 10);
  EXPECT_EQ(evaluator->numHoisted(), 0u);
}

// Patch 124: cudf.first_match_case_enabled=false restores the nested switches
// (the chain and a constant-branch CASE still equal the CPU through them);
// on again, the chain is one first_match_case.
TEST_F(CudfFilterProjectTest, firstMatchCaseSwitchOffRestoresNestedPath) {
  const auto strings = regexpChainStrings();
  auto data = makeRowVector(
      {"c0", "c2"},
      {makeFlatVector<int32_t>(
           strings.size(), [](auto row) { return static_cast<int32_t>(row); }),
       makeNullableFlatVector<std::string>(strings)});
  auto& config = cudf_velox::CudfConfig::getInstance();
  const auto original = config.firstMatchCaseEnabled;
  SCOPE_EXIT {
    config.firstMatchCaseEnabled = original;
  };
  config.firstMatchCaseEnabled = false;
  const auto chain = regexpChainSql(" ELSE concat('Test : ', trim(c2))");
  assertProjectMatchesVelox(
      {data},
      {chain,
       "CASE WHEN c2 LIKE 'T%' THEN 1 WHEN c0 > 5 THEN 2 WHEN c0 = 2 THEN 3 "
       "ELSE 0 END"});
  const auto rowType = asRowType(data->type());
  auto queryCtx = core::QueryCtx::create();
  auto untyped =
      parse::DuckSqlExpressionsParser(parse::ParseOptions{}).parseExpr(chain);
  const auto nested = cudf_velox::optimizeForCudf(
      core::Expressions::inferTypes(untyped, rowType, pool()),
      queryCtx.get(),
      pool());
  ASSERT_TRUE(nested->isCallKind()) << nested->toString();
  EXPECT_EQ(nested->asUnchecked<core::CallTypedExpr>()->name(), "switch");
  ASSERT_EQ(nested->inputs().size(), 3u) << nested->toString();
  const auto& inner = nested->inputs()[2];
  ASSERT_TRUE(inner->isCallKind()) << inner->toString();
  EXPECT_EQ(inner->asUnchecked<core::CallTypedExpr>()->name(), "switch");
  EXPECT_EQ(nested->toString().find("first_match_case"), std::string::npos);
  config.firstMatchCaseEnabled = true;
  EXPECT_EQ(
      optimizedCallName(chain, rowType, pool()),
      config.functionNamePrefix + "first_match_case");
}

// Patch 124: the column branches concatenated behind the constants would
// exceed the byte bound (lowered here to one byte): the kernel writes the
// table row, the constants are gathered beside the branch flags and the
// branches are merged one copy_if_else at a time; the same rows as the single
// gather and the CPU. A CASE without a column branch is unaffected.
TEST_F(
    CudfFilterProjectTest,
    firstMatchCaseLargeBatchFallsBackToIncrementalMerge) {
  const auto strings = regexpChainStrings();
  auto data = makeRowVector(
      {"c0", "c2", "c3"},
      {makeFlatVector<int32_t>(
           strings.size(), [](auto row) { return static_cast<int32_t>(row); }),
       makeNullableFlatVector<std::string>(strings),
       makeFlatVector<std::string>(
           strings.size(),
           [](auto row) { return fmt::format("s{}", row); },
           nullEvery(5))});
  auto& bound =
      cudf_velox::prestosql::FirstMatchCaseExpression::concatMaxBytes();
  const auto original = bound;
  SCOPE_EXIT {
    bound = original;
  };
  bound = 1;
  assertProjectMatchesVelox(
      {data},
      {regexpChainSql(" ELSE concat('Test : ', trim(c2))"),
       regexpChainSql(""),
       "CASE WHEN c0 > 5 THEN c2 WHEN c0 > 2 THEN c3 WHEN c0 = 1 THEN 'one' "
       "ELSE concat(c2, c3) END",
       "CASE WHEN c0 > 5 THEN 1 WHEN c0 > 2 THEN 2 ELSE 0 END"});
}

// Patch 124: a batch without rows: no kernel launch, an empty column of the
// result type.
TEST_F(CudfFilterProjectTest, firstMatchCaseEmptyBatch) {
  const auto strings = regexpChainStrings();
  auto data = makeRowVector(
      {"c0", "c2"},
      {makeFlatVector<int32_t>(
           strings.size(), [](auto row) { return static_cast<int32_t>(row); }),
       makeNullableFlatVector<std::string>(strings)});
  assertPlanMatchesVelox(
      PlanBuilder(pool())
          .values({data})
          .filter("c0 > 1000")
          .project(
              {regexpChainSql(" ELSE concat('Test : ', trim(c2))"),
               regexpChainSql(""),
               "CASE WHEN c0 > 5 THEN 1 WHEN c0 > 2 THEN 2 ELSE 0 END"})
          .planNode());
}

// Patch 124: the evaluator over sliced input views, as a reader or a later
// operator may hand them: a bare BOOLEAN column condition and a bare column
// THEN arrive with the slice's offset, which the kernel applies to the data
// and the null mask of every term (the masked nested path refuses a non-zero
// offset). Each slice equals the CPU's rows.
TEST_F(CudfPrestoFunctionTest, firstMatchCaseSlicedInputViews) {
  const auto rowType =
      ROW({{"c0", INTEGER()}, {"c2", VARCHAR()}, {"c3", BOOLEAN()}});
  auto input = makeRowVector(
      {"c0", "c2", "c3"},
      {makeNullableFlatVector<int32_t>(
           {7, 3, 1, 9, std::nullopt, 4, 0, 8, 6, std::nullopt, 2, 5}),
       makeNullableFlatVector<std::string>(
           {"abc",
            std::nullopt,
            "b",
            "Bee",
            "x",
            std::nullopt,
            "bb",
            "y",
            "B",
            "zz",
            "b2",
            ""}),
       makeNullableFlatVector<bool>(
           {true,
            std::nullopt,
            false,
            true,
            std::nullopt,
            false,
            true,
            std::nullopt,
            false,
            true,
            std::nullopt,
            false})});
  const std::string sql =
      "CASE WHEN c3 THEN c2 WHEN regexp_like(lower(c2), 'b') AND c0 > 2 "
      "THEN 'B' WHEN c0 > 5 THEN concat('x', c2) ELSE 'none' END";
  const auto typed = makeTypedExpr(sql, rowType);
  exec::ExprSet exprSet({typed}, &execCtx_);
  const auto expected =
      functions::test::FunctionBaseTest::evaluate(exprSet, input);
  const auto optimized = cudf_velox::optimizeForCudf(
      typed, execCtx_.queryCtx(), execCtx_.pool());
  ASSERT_TRUE(optimized->isCallKind()) << optimized->toString();
  EXPECT_EQ(
      optimized->asUnchecked<core::CallTypedExpr>()->name(),
      cudf_velox::CudfConfig::getInstance().functionNamePrefix +
          "first_match_case");
  auto evaluator = cudf_velox::createCudfExpression(
      optimized, rowType, pool_.get(), execCtx_.queryCtx()->queryConfig());
  auto stream = cudf_velox::cudfGlobalStreamPool().get_stream();
  auto mr = cudf_velox::get_output_mr();
  auto table =
      cudf_velox::with_arrow::toCudfTable(input, pool_.get(), stream, mr);
  for (const auto& [begin, end] :
       std::vector<std::pair<int32_t, int32_t>>{
           {0, 12}, {3, 9}, {5, 12}, {0, 4}, {11, 12}}) {
    SCOPED_TRACE(fmt::format("rows {} to {}", begin, end));
    std::vector<cudf::column_view> views;
    for (cudf::size_type i = 0; i < table->num_columns(); ++i) {
      views.push_back(
          cudf::slice(table->view().column(i), {begin, end}, stream)[0]);
    }
    auto result = evaluator->eval(views, stream, mr);
    const auto resultView = cudf_velox::asView(result);
    ASSERT_EQ(resultView.size(), end - begin);
    auto actual = cudf_velox::with_arrow::toVeloxColumn(
        cudf::table_view({resultView}),
        pool_.get(),
        ROW({{"c0", typed->type()}}),
        "",
        stream,
        mr);
    facebook::velox::test::assertEqualVectors(
        expected->slice(begin, end - begin), actual->childAt(0));
  }
}

// Patch 127: a 15-branch CASE of regexp_like over lower() across 20
// exchange-shaped batches with the batched deferred-free fence on. The rows
// equal the CPU's; the temporaries of the chain are same-call same-stream
// buffers that skip the fence and outnumber the fenced frees (the input
// columns, the outputs and the conversions around the operator); no free is
// classified as unwinding or cross-stream; and with the scopes switched off
// nothing is exempt while the rows stay equal.
TEST_F(
    CudfFilterProjectTest,
    caseChainUnderScopedFenceMatchesCpuAndSkipsTemporaryFences) {
  auto& config = cudf_velox::CudfConfig::getInstance();
  const bool savedFence = config.deferredFreeFence;
  const auto savedBatchCount = config.deferredFreeFenceBatchCount;
  const bool savedScopes = config.deferredFreeFenceSameStreamScopes;
  const auto savedOperators = config.deferredFreeFenceScopeOperators;
  SCOPE_EXIT {
    cudf_velox::unregisterCudf();
    config.deferredFreeFence = savedFence;
    config.deferredFreeFenceBatchCount = savedBatchCount;
    config.deferredFreeFenceSameStreamScopes = savedScopes;
    config.deferredFreeFenceScopeOperators = savedOperators;
    cudf_velox::registerCudf();
  };

  constexpr int32_t kBatches = 20;
  constexpr vector_size_t kRows = 3'800;
  const std::vector<std::string> words = {
      "alpha12",
      "BETA-7",
      "gamma",
      "delta_x",
      "epsilon",
      "zeta",
      "etaxy",
      "theta",
      "kappa3",
      "Lambda",
      "muuu",
      "nu_42",
      "xi",
      "omicron",
      "pi9",
      "rho",
      "sigma"};
  std::vector<RowVectorPtr> batches;
  batches.reserve(kBatches);
  for (int32_t batch = 0; batch < kBatches; ++batch) {
    batches.push_back(makeRowVector(
        {"c0", "c1"},
        {makeFlatVector<std::string>(
             kRows,
             [&words, batch](vector_size_t row) {
               const auto& word =
                   words[static_cast<std::size_t>(row + batch) % words.size()];
               return row % 3 == 0 ? word + std::to_string(row % 10) : word;
             },
             nullEvery(17)),
         makeFlatVector<int64_t>(kRows, [batch](vector_size_t row) {
           return static_cast<int64_t>(row) * kBatches + batch;
         })}));
  }
  const std::string caseChain =
      "CASE"
      " WHEN regexp_like(lower(c0), '^alpha[0-9]+$') THEN 'a'"
      " WHEN regexp_like(lower(c0), '^beta-') THEN 'b'"
      " WHEN regexp_like(lower(c0), 'gam+a') THEN 'g'"
      " WHEN regexp_like(lower(c0), '^delta_') THEN 'd'"
      " WHEN regexp_like(lower(c0), 'eps(i|y)lon') THEN 'e'"
      " WHEN regexp_like(lower(c0), '^zeta') THEN 'z'"
      " WHEN regexp_like(lower(c0), '^eta[a-z]{2}') THEN 'h'"
      " WHEN regexp_like(lower(c0), 'theta|iota') THEN 't'"
      " WHEN regexp_like(lower(c0), 'kappa[0-9]') THEN 'k'"
      " WHEN regexp_like(lower(c0), '^lambda') THEN 'l'"
      " WHEN regexp_like(lower(c0), '^mu+') THEN 'm'"
      " WHEN regexp_like(lower(c0), 'nu_[0-9]+') THEN 'n'"
      " WHEN regexp_like(lower(c0), '^xi') THEN 'x'"
      " WHEN regexp_like(lower(c0), 'omicron') THEN 'o'"
      " WHEN regexp_like(lower(c0), '^pi[0-9]?') THEN 'p'"
      " ELSE 'other' END AS tag";
  auto plan =
      PlanBuilder().values(batches).project({caseChain, "c1"}).planNode();

  using Fence = cudf_velox::StreamFencedResource;
  // Runs the plan under the batched fence with the scopes on or off and
  // reports the counts of the run.
  const auto runUnderFence = [&](bool scopes,
                                 Fence::ScopeCounters& scopeDelta,
                                 Fence::FenceCounters& fenceCounts) {
    cudf_velox::unregisterCudf();
    config.deferredFreeFence = true;
    config.deferredFreeFenceBatchCount = 256;
    config.deferredFreeFenceSameStreamScopes = scopes;
    config.deferredFreeFenceScopeOperators = "filter_project";
    cudf_velox::registerCudf();
    const auto before = Fence::processScopeCounters();
    auto result = runPlan(plan);
    const auto after = Fence::processScopeCounters();
    fenceCounts = Fence::processFenceCounters();
    scopeDelta.sameStreamFrees = after.sameStreamFrees - before.sameStreamFrees;
    scopeDelta.scopedAllocations =
        after.scopedAllocations - before.scopedAllocations;
    scopeDelta.escapedAllocations =
        after.escapedAllocations - before.escapedAllocations;
    scopeDelta.unwindFencedFrees =
        after.unwindFencedFrees - before.unwindFencedFrees;
    scopeDelta.scopeStreamMismatch =
        after.scopeStreamMismatch - before.scopeStreamMismatch;
    scopeDelta.inertScopes = after.inertScopes - before.inertScopes;
    return result;
  };

  Fence::ScopeCounters scoped;
  Fence::FenceCounters scopedFence;
  auto cudfResult = runUnderFence(/*scopes=*/true, scoped, scopedFence);
  EXPECT_GT(scoped.sameStreamFrees, 0);
  EXPECT_GE(scoped.scopedAllocations, scoped.sameStreamFrees);
  // Output columns that were allocated through the fenced resource escape
  // their scope; with a separate output memory resource configured most
  // outputs never enter the fenced resource at all (the box run saw 3
  // escapes over 20 batches), so the count is only known to be positive.
  EXPECT_GE(scoped.escapedAllocations, 1);
  EXPECT_EQ(scoped.unwindFencedFrees, 0);
  EXPECT_EQ(scoped.scopeStreamMismatch, 0);
  EXPECT_EQ(scoped.inertScopes, 0);
  // The fenced frees: the ones parked plus the one that fills each batch.
  const auto fencedFrees = scopedFence.deferredFrees + scopedFence.fences;
  EXPECT_GT(scoped.sameStreamFrees, fencedFrees)
      << "sameStreamFrees=" << scoped.sameStreamFrees
      << " fencedFrees=" << fencedFrees
      << ": the CASE chain's temporaries should outnumber the fenced frees";

  cudf_velox::unregisterCudf();
  auto veloxResult = runPlan(plan);
  cudf_velox::registerCudf();
  facebook::velox::test::assertEqualVectors(veloxResult, cudfResult);

  Fence::ScopeCounters unscoped;
  Fence::FenceCounters unscopedFence;
  auto fencedResult = runUnderFence(/*scopes=*/false, unscoped, unscopedFence);
  EXPECT_EQ(unscoped.sameStreamFrees, 0);
  EXPECT_EQ(unscoped.scopedAllocations, 0);
  EXPECT_EQ(unscoped.escapedAllocations, 0);
  EXPECT_GT(
      unscopedFence.deferredFrees + unscopedFence.fences,
      scopedFence.deferredFrees + scopedFence.fences)
      << "with the scopes off every temporary should reach the fence";
  facebook::velox::test::assertEqualVectors(veloxResult, fencedResult);
}

} // namespace
