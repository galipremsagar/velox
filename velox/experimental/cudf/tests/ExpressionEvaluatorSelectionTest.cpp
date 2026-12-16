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
#include "velox/experimental/cudf/expression/AstExpression.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluatorRegistry.h"
#include "velox/experimental/cudf/expression/JitExpression.h"
#include "velox/experimental/cudf/expression/LambdaFunctions.h"
#include "velox/experimental/cudf/expression/PrestoFunctions.h"
#include "velox/experimental/cudf/expression/prestosql/FirstMatchCaseExpression.h"
#include "velox/experimental/cudf/expression/prestosql/StringFunctions.h"
#include "velox/experimental/cudf/tests/utils/ExpressionTestUtil.h"

#include "velox/common/memory/Memory.h"
#include "velox/core/Expressions.h"
#include "velox/core/QueryCtx.h"
#include "velox/expression/Expr.h"
#include "velox/functions/prestosql/registration/RegistrationFunctions.h"
#include "velox/functions/prestosql/types/JsonType.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
#include "velox/type/Type.h"

#include <folly/ScopeGuard.h>
#include <gtest/gtest.h>

#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace facebook::velox;
using namespace facebook::velox::cudf_velox;
using namespace facebook::velox::cudf_velox::test_utils;

namespace {

class CudfExpressionSelectionTest : public ::testing::Test {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
    facebook::velox::functions::prestosql::registerAllScalarFunctions();
  }

  void SetUp() override {
    pool_ = memory::memoryManager()->addLeafPool("", false);
    queryCtx_ = core::QueryCtx::create();
    execCtx_ = std::make_unique<core::ExecCtx>(pool_.get(), queryCtx_.get());
    cudf_velox::CudfConfig::getInstance().allowCpuFallback = false;
    cudf_velox::registerCudf();
    cudf_velox::registerPrestoFunctions("");
    rowType_ = ROW({
        {"a", BIGINT()},
        {"b", BIGINT()},
        {"c", INTEGER()},
        {"name", VARCHAR()},
        {"date", DATE()},
        {"c", INTEGER()},
    });

    parse::registerTypeResolver();
  }

  void TearDown() override {
    cudf_velox::unregisterFunctions();
    cudf_velox::unregisterCudf();
    execCtx_.reset();
    queryCtx_.reset();
    pool_.reset();
  }

  std::shared_ptr<memory::MemoryPool> pool_;
  std::shared_ptr<core::QueryCtx> queryCtx_;
  std::unique_ptr<core::ExecCtx> execCtx_;
  RowTypePtr rowType_;
};

TEST_F(CudfExpressionSelectionTest, astRoot) {
  auto prevAst = CudfConfig::getInstance().astExpressionEnabled;
  auto prevJit = CudfConfig::getInstance().jitExpressionEnabled;
  SCOPE_EXIT {
    CudfConfig::getInstance().astExpressionEnabled = prevAst;
    CudfConfig::getInstance().jitExpressionEnabled = prevJit;
  };
  CudfConfig::getInstance().astExpressionEnabled = true;
  CudfConfig::getInstance().jitExpressionEnabled = true;
  auto expr =
      optimizeTypedExpr("a + c", rowType_, queryCtx_.get(), execCtx_.get());
  auto cudfExpr = createCudfExpression(
      expr, rowType_, pool_.get(), queryCtx_->queryConfig());
  auto* ast = dynamic_cast<ASTExpression*>(cudfExpr.get());
  auto* jit = dynamic_cast<JitExpression*>(cudfExpr.get());
  ASSERT_TRUE(ast != nullptr || jit != nullptr);
}

TEST_F(CudfExpressionSelectionTest, functionRoot) {
  auto expr = optimizeTypedExpr(
      "lower(name)", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  auto cudfExpr = createCudfExpression(
      expr, rowType_, pool_.get(), queryCtx_->queryConfig());
  auto* functionExpr = dynamic_cast<FunctionExpression*>(cudfExpr.get());
  ASSERT_NE(functionExpr, nullptr);
}

TEST_F(CudfExpressionSelectionTest, astTopLevelWithFunctionPrecompute) {
  auto prevAst = CudfConfig::getInstance().astExpressionEnabled;
  auto prevJit = CudfConfig::getInstance().jitExpressionEnabled;
  SCOPE_EXIT {
    CudfConfig::getInstance().astExpressionEnabled = prevAst;
    CudfConfig::getInstance().jitExpressionEnabled = prevJit;
  };
  CudfConfig::getInstance().astExpressionEnabled = true;
  CudfConfig::getInstance().jitExpressionEnabled = true;
  auto expr = optimizeTypedExpr(
      "(year(date) > 2020) AND (length(name) < 10)",
      rowType_,
      queryCtx_.get(),
      execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  auto cudfExpr = createCudfExpression(
      expr, rowType_, pool_.get(), queryCtx_->queryConfig());
  auto* ast = dynamic_cast<ASTExpression*>(cudfExpr.get());
  auto* jit = dynamic_cast<JitExpression*>(cudfExpr.get());
  ASSERT_TRUE(ast != nullptr || jit != nullptr);
}

TEST_F(CudfExpressionSelectionTest, functionTopLevelWithNestedFunction) {
  auto expr = optimizeTypedExpr(
      "lower(substr(name, 1, 5))", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  auto cudfExpr = createCudfExpression(
      expr, rowType_, pool_.get(), queryCtx_->queryConfig());

  // Top level should be Function
  auto* functionExpr = dynamic_cast<FunctionExpression*>(cudfExpr.get());
  ASSERT_NE(functionExpr, nullptr);
}

TEST_F(
    CudfExpressionSelectionTest,
    signatureAllowsRowConstructorAndDereference) {
  auto row =
      parseAndInferTypedExpr("row_constructor(a, b)", rowType_, execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(row, queryCtx_.get(), pool_.get()));

  auto firstField = parseAndInferTypedExpr(
      "row_constructor(a, b).c1", rowType_, execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(firstField, queryCtx_.get(), pool_.get()));

  auto secondField = parseAndInferTypedExpr(
      "row_constructor(a, 1).c2", rowType_, execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(secondField, queryCtx_.get(), pool_.get()));

  auto nullLiteralField = parseAndInferTypedExpr(
      "row_constructor(a, cast(null as bigint)).c2", rowType_, execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(nullLiteralField, queryCtx_.get(), pool_.get()));

  auto leadingNullField = parseAndInferTypedExpr(
      "row_constructor(cast(null as bigint), b).c1", rowType_, execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(leadingNullField, queryCtx_.get(), pool_.get()));

  auto nestedField = parseAndInferTypedExpr(
      "row_constructor(row_constructor(a, cast(null as bigint)), b).c1.c2",
      rowType_,
      execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(nestedField, queryCtx_.get(), pool_.get()));
}

TEST_F(CudfExpressionSelectionTest, nestedRowDereferenceUsesFunctionEvaluator) {
  auto prevAst = CudfConfig::getInstance().astExpressionEnabled;
  auto prevJit = CudfConfig::getInstance().jitExpressionEnabled;
  SCOPE_EXIT {
    CudfConfig::getInstance().astExpressionEnabled = prevAst;
    CudfConfig::getInstance().jitExpressionEnabled = prevJit;
  };
  CudfConfig::getInstance().astExpressionEnabled = true;
  CudfConfig::getInstance().jitExpressionEnabled = true;

  auto expr = parseAndInferTypedExpr(
      "row_constructor(row_constructor(a, b), cast(null as bigint)).c1.c1",
      rowType_,
      execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));

  auto cudfExpr = createCudfExpression(
      expr, rowType_, pool_.get(), queryCtx_->queryConfig());
  auto* functionExpr = dynamic_cast<FunctionExpression*>(cudfExpr.get());
  ASSERT_NE(functionExpr, nullptr);
}

TEST_F(
    CudfExpressionSelectionTest,
    signatureAllowsRowConstructorDereferenceByIndex) {
  auto unnamedRowType = ROW({{"", BIGINT()}, {"", BIGINT()}});
  core::TypedExprPtr expr = std::make_shared<core::DereferenceTypedExpr>(
      BIGINT(),
      std::make_shared<core::CallTypedExpr>(
          unnamedRowType,
          std::vector<core::TypedExprPtr>{
              std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "a"),
              std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "b"),
          },
          "row_constructor"),
      1);

  ASSERT_TRUE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  ASSERT_NE(
      createCudfExpression(
          expr, rowType_, pool_.get(), queryCtx_->queryConfig()),
      nullptr);
}

TEST_F(
    CudfExpressionSelectionTest,
    signatureAllowsRowConstructorDereferenceByName) {
  auto namedRowType = ROW({{"left", BIGINT()}, {"right", BIGINT()}});
  core::TypedExprPtr expr = std::make_shared<core::FieldAccessTypedExpr>(
      BIGINT(),
      std::make_shared<core::CallTypedExpr>(
          namedRowType,
          std::vector<core::TypedExprPtr>{
              std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "a"),
              std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "b"),
          },
          "row_constructor"),
      "right");

  ASSERT_TRUE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  ASSERT_NE(
      createCudfExpression(
          expr, rowType_, pool_.get(), queryCtx_->queryConfig()),
      nullptr);
}

// Constant MAP/ROW operands of if/switch and coalesce, and a constant ARRAY
// operand of row_constructor, have no cuDF scalar; such expressions must be
// declined at plan time (CPU fallback) instead of failing with "not a scalar
// type! kind: ARRAY" when the operator is created. element_at over a constant
// array keeps its GPU path. Patch 98-rewrites: a constant ARRAY operand of
// if/switch and coalesce (NULL, ARRAY[] or a literal list of a plain scalar
// element type) is a cudf::list_scalar, and coalesce over array columns
// replaces its nulls through copy_if_else, so those shapes run on the GPU now
// (CudfFilterProjectTest.caseAndCoalesceWithArrayConstantsRunOnGpu and
// conditionalsWithArrayLiteralsRunOnGpu compare them with the CPU).
TEST_F(CudfExpressionSelectionTest, complexConstantsFallBack) {
  auto parse = [&](const std::string& sql) {
    return optimizeTypedExpr(
        sql,
        rowType_,
        queryCtx_.get(),
        execCtx_.get(),
        {.parseIntegerAsBigint = false, .functionPrefix = ""});
  };
  for (const auto& sql :
       {"row_constructor(ARRAY[1], a)",
        "if(a > 0, row_constructor(1, 2), row_constructor(3, 4))"}) {
    SCOPED_TRACE(sql);
    ASSERT_FALSE(canExprRunOnGpu(parse(sql), queryCtx_.get(), pool_.get()));
  }
  for (const auto& sql :
       {"if(a > 0, ARRAY[0], ARRAY[-1, 0, 1])",
        "if(a > 0, split(name, '-'), ARRAY['x'])",
        "case when a > 0 then ARRAY[0] end",
        "coalesce(split(name, '-'), ARRAY['x', 'y'])",
        "coalesce(split(name, '-'), split(name, '_'))",
        "element_at(ARRAY['x', 'y'], c)",
        "if(a > 0, name, 'none')",
        "coalesce(name, 'none')",
        "if(a > 0, 1, 2)"}) {
    SCOPED_TRACE(sql);
    ASSERT_TRUE(canExprRunOnGpu(parse(sql), queryCtx_.get(), pool_.get()));
  }
}

// The cuDF AST requires both operands of an operation to share a type:
// DATE - INTERVAL (TIMESTAMP_DAYS vs the INT64 interval) has no AST form, so
// it takes its registered GPU function, as DATE + INTERVAL does (patch
// 98-datetime: minus(DATE, INTERVAL) is DatePlusIntervalFunction with the
// subtraction). (Built as typed expressions: the SQL parser has no INTERVAL
// literal.)
TEST_F(CudfExpressionSelectionTest, dateIntervalArithmeticTakesItsFunctions) {
  auto dateField = std::make_shared<core::FieldAccessTypedExpr>(DATE(), "date");
  auto sevenDays = std::make_shared<core::ConstantTypedExpr>(
      INTERVAL_DAY_TIME(), Variant(static_cast<int64_t>(7 * 86400000LL)));
  auto minus = std::make_shared<core::CallTypedExpr>(
      DATE(), std::vector<core::TypedExprPtr>{dateField, sevenDays}, "minus");
  auto plus = std::make_shared<core::CallTypedExpr>(
      DATE(), std::vector<core::TypedExprPtr>{dateField, sevenDays}, "plus");
  ASSERT_TRUE(canExprRunOnGpu(minus, queryCtx_.get(), pool_.get()));
  ASSERT_TRUE(canExprRunOnGpu(plus, queryCtx_.get(), pool_.get()));
  // Patch 98-datetime: TIMESTAMP and TIMESTAMP WITH TIME ZONE arithmetic with
  // an INTERVAL DAY TO SECOND, and the difference of two such values, run as
  // TemporalIntervalFunction; the INTERVAL YEAR TO MONTH forms stay on the
  // CPU.
  auto tsField = std::make_shared<core::FieldAccessTypedExpr>(TIMESTAMP(), "ts");
  auto zonedField = std::make_shared<core::FieldAccessTypedExpr>(
      TIMESTAMP_WITH_TIME_ZONE(), "zoned");
  for (const auto& [name, left, right, type] :
       std::vector<std::tuple<
           std::string,
           core::TypedExprPtr,
           core::TypedExprPtr,
           TypePtr>>{
           {"plus", tsField, sevenDays, TIMESTAMP()},
           {"minus", tsField, sevenDays, TIMESTAMP()},
           {"plus", sevenDays, tsField, TIMESTAMP()},
           {"plus", zonedField, sevenDays, TIMESTAMP_WITH_TIME_ZONE()},
           {"minus", zonedField, sevenDays, TIMESTAMP_WITH_TIME_ZONE()},
           {"minus", tsField, tsField, INTERVAL_DAY_TIME()},
           {"minus", zonedField, zonedField, INTERVAL_DAY_TIME()}}) {
    SCOPED_TRACE(name + " " + type->toString());
    auto call = std::make_shared<core::CallTypedExpr>(
        type, std::vector<core::TypedExprPtr>{left, right}, name);
    ASSERT_TRUE(canExprRunOnGpu(call, queryCtx_.get(), pool_.get()));
  }
  auto twoMonths = std::make_shared<core::ConstantTypedExpr>(
      INTERVAL_YEAR_MONTH(), Variant(static_cast<int32_t>(2)));
  auto plusMonths = std::make_shared<core::CallTypedExpr>(
      TIMESTAMP(), std::vector<core::TypedExprPtr>{tsField, twoMonths}, "plus");
  ASSERT_FALSE(canExprRunOnGpu(plusMonths, queryCtx_.get(), pool_.get()));
}

// Patch 98-datetime: the rewrites of optimizeForCudf() for the date/time
// idioms, and the session time zone gate of the functions they produce.
TEST_F(CudfExpressionSelectionTest, dateTimeRewritesAndSessionZoneGate) {
  auto rowType = ROW({
      {"ts", TIMESTAMP()},
      {"zoned", TIMESTAMP_WITH_TIME_ZONE()},
      {"n", BIGINT()},
      {"s", VARCHAR()},
  });
  const auto optimize = [&](const std::string& sql, core::QueryCtx* queryCtx) {
    return cudf_velox::optimizeForCudf(
        parseAndInferTypedExpr(sql, rowType, execCtx_.get()),
        queryCtx,
        pool_.get());
  };
  const auto runsOnGpu = [&](const std::string& sql, core::QueryCtx* queryCtx) {
    return canExprRunOnGpu(
        parseAndInferTypedExpr(sql, rowType, execCtx_.get()),
        queryCtx,
        pool_.get());
  };
  const auto kolkata = core::QueryCtx::create(
      nullptr,
      core::QueryConfig(
          {{core::QueryConfig::kSessionTimezone, "Asia/Kolkata"}}));
  const auto adjusted = core::QueryCtx::create(
      nullptr,
      core::QueryConfig(
          {{core::QueryConfig::kAdjustTimestampToTimezone, "true"},
           {core::QueryConfig::kSessionTimezone, "Asia/Kolkata"}}));

  // date_parse(date_format(x, f), f) is the truncation of x in a UTC session.
  {
    const std::string roundTrip =
        "date_parse(date_format(ts, '%m-%d-%Y'), '%m-%d-%Y')";
    const auto utc = optimize(roundTrip, queryCtx_.get())->toString();
    EXPECT_NE(utc.find("date_trunc"), std::string::npos) << utc;
    EXPECT_EQ(utc.find("date_parse"), std::string::npos) << utc;
    EXPECT_TRUE(runsOnGpu(roundTrip, queryCtx_.get()));
    const auto zoned = optimize(roundTrip, kolkata.get())->toString();
    EXPECT_NE(zoned.find("date_parse"), std::string::npos) << zoned;
    // date_parse reads its text in the session zone: the CPU's.
    EXPECT_FALSE(runsOnGpu(roundTrip, kolkata.get()));
    EXPECT_TRUE(runsOnGpu("date_parse(s, '%Y-%m-%d')", queryCtx_.get()));
    EXPECT_FALSE(runsOnGpu("date_parse(s, '%Y-%m-%d')", kolkata.get()));
    // A format the GPU does not parse (a two-digit year) stays on the CPU.
    EXPECT_FALSE(runsOnGpu("date_parse(s, '%d_%m_%y')", queryCtx_.get()));
    // Patch 121: so does a year after another field of its run, whose width
    // the CPU shortens before the sign the year admits.
    EXPECT_FALSE(runsOnGpu("date_parse(s, '%m%Y')", queryCtx_.get()));
    EXPECT_EQ(
        optimize("date_parse(date_format(ts, '%Y-%v'), '%Y-%v')", queryCtx_.get())
            ->toString()
            .find("date_trunc"),
        std::string::npos);
  }
  // A TIMESTAMP WITH TIME ZONE rendered in its own zone is its cast to
  // TIMESTAMP, and a date_trunc of it the truncation of that cast.
  {
    const std::string weekly =
        "format_datetime(date_trunc('week', at_timezone(zoned, "
        "'Europe/Berlin')), 'YYYY-ww')";
    const auto rewritten = optimize(weekly, queryCtx_.get())->toString();
    EXPECT_NE(rewritten.find("as TIMESTAMP"), std::string::npos) << rewritten;
    EXPECT_TRUE(runsOnGpu(weekly, queryCtx_.get()));
    EXPECT_TRUE(runsOnGpu(
        "date_format(at_timezone(zoned, 'Asia/Shanghai'), '%Y-%m-%d')",
        queryCtx_.get()));
    EXPECT_TRUE(runsOnGpu(
        "cast(date_trunc('day', at_timezone(zoned, 'Asia/Kolkata')) as date)",
        queryCtx_.get()));
    // The zone tokens of Joda, and a date_trunc that is not rendered, stay
    // on the CPU; so does a session that renders another zone.
    EXPECT_FALSE(runsOnGpu(
        "format_datetime(zoned, 'yyyy-MM-dd HH:mm:ss ZZZ')", queryCtx_.get()));
    EXPECT_FALSE(runsOnGpu("date_trunc('day', zoned)", queryCtx_.get()));
    EXPECT_FALSE(runsOnGpu(weekly, adjusted.get()));
  }
  // floor and ceil of an integral value are the value.
  {
    const auto floored = optimize("floor(n / 7)", queryCtx_.get())->toString();
    EXPECT_EQ(floored.find("floor"), std::string::npos) << floored;
    EXPECT_TRUE(runsOnGpu("floor(n / 7) * 7", queryCtx_.get()));
    EXPECT_NE(
        optimize("floor(cast(n as double) / 7.0)", queryCtx_.get())
            ->toString()
            .find("floor"),
        std::string::npos);
  }
  // The session gate of the functions that follow the zone under
  // adjust_timestamp_to_session_timezone.
  {
    for (const auto* sql :
         {"date_format(ts, '%m-%d-%Y')",
          "format_datetime(ts, 'yyyy-MM-dd')",
          "date_add('day', 1, ts)",
          "date_diff('day', ts, ts)"}) {
      SCOPED_TRACE(sql);
      EXPECT_TRUE(runsOnGpu(sql, queryCtx_.get()));
      EXPECT_TRUE(runsOnGpu(sql, kolkata.get()));
      EXPECT_FALSE(runsOnGpu(sql, adjusted.get()));
    }
    // A time unit of date_diff does not depend on the zone.
    EXPECT_TRUE(runsOnGpu("date_diff('second', ts, ts)", adjusted.get()));
  }
}

TEST_F(CudfExpressionSelectionTest, signatureEnforcesConstantArgsSplit) {
  // OK: delimiter and limit are constants
  auto ok = optimizeTypedExpr(
      "split(name, ',', 3)",
      rowType_,
      queryCtx_.get(),
      execCtx_.get(),
      {.parseIntegerAsBigint = false, .functionPrefix = ""});
  ASSERT_TRUE(canExprRunOnGpu(ok, queryCtx_.get(), pool_.get()));

  // Bad: delimiter is not a constant
  auto bad = optimizeTypedExpr(
      "split(name, name, 3)",
      rowType_,
      queryCtx_.get(),
      execCtx_.get(),
      {.parseIntegerAsBigint = false, .functionPrefix = ""});
  ASSERT_FALSE(canExprRunOnGpu(bad, queryCtx_.get(), pool_.get()));
}

TEST_F(CudfExpressionSelectionTest, signatureAllowsColumnPatternLike) {
  // OK: pattern is a constant
  auto ok = optimizeTypedExpr(
      "like(name, '%abc%')", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(ok, queryCtx_.get(), pool_.get()));

  // OK: pattern can also come from a column.
  auto okColumn = optimizeTypedExpr(
      "like(name, name)", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(okColumn, queryCtx_.get(), pool_.get()));

  // OK: constant input still works when pattern comes from a column.
  auto okConstantInput = optimizeTypedExpr(
      "like('abc', name)", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(okConstantInput, queryCtx_.get(), pool_.get()));

  // OK: constant null input should also remain on the cuDF path.
  auto okNullInput = optimizeTypedExpr(
      "like(cast(null as varchar), name)",
      rowType_,
      queryCtx_.get(),
      execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(okNullInput, queryCtx_.get(), pool_.get()));

  // OK: escape can be a constant too.
  auto okWithEscape = optimizeTypedExpr(
      "like(name, '%#_%', '#')", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(okWithEscape, queryCtx_.get(), pool_.get()));

  // OK: pattern column + constant escape is supported.
  auto okColumnWithEscape = optimizeTypedExpr(
      "like(name, name, '#')", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(
      canExprRunOnGpu(okColumnWithEscape, queryCtx_.get(), pool_.get()));

  // OK: constant input + pattern column + constant escape is supported.
  auto okConstantInputWithEscape = optimizeTypedExpr(
      "like('a_c', name, '#')", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(
      canExprRunOnGpu(okConstantInputWithEscape, queryCtx_.get(), pool_.get()));

  // OK: constant null input + pattern column + constant escape is supported.
  auto okNullInputWithEscape = optimizeTypedExpr(
      "like(cast(null as varchar), name, '#')",
      rowType_,
      queryCtx_.get(),
      execCtx_.get());
  ASSERT_TRUE(
      canExprRunOnGpu(okNullInputWithEscape, queryCtx_.get(), pool_.get()));

  // OK: null constants should remain on the cuDF path.
  auto okNullPattern = optimizeTypedExpr(
      "like(name, cast(null as varchar))",
      rowType_,
      queryCtx_.get(),
      execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(okNullPattern, queryCtx_.get(), pool_.get()));

  auto okNullEscape = optimizeTypedExpr(
      "like(name, '%#_%', cast(null as varchar))",
      rowType_,
      queryCtx_.get(),
      execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(okNullEscape, queryCtx_.get(), pool_.get()));

  // Bad: escape is not a constant.
  auto badEscape = optimizeTypedExpr(
      "like(name, '%#_%', name)", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_FALSE(canExprRunOnGpu(badEscape, queryCtx_.get(), pool_.get()));

  // Bad: escape column is still unsupported when pattern comes from a column.
  auto badColumnEscape = optimizeTypedExpr(
      "like(name, name, name)", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_FALSE(canExprRunOnGpu(badColumnEscape, queryCtx_.get(), pool_.get()));
}

TEST_F(CudfExpressionSelectionTest, signatureArityAndConstantsSubstr) {
  // The default parser keeps integer literals as BIGINT, which exercises the
  // Presto-compatible `substr` candidate. The Spark candidate, which takes
  // INTEGER positions, is covered in tests/sparksql.

  // OK: 2-arg substr with constant start
  auto ok2 = optimizeTypedExpr(
      "substr(name, 1)", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(ok2, queryCtx_.get(), pool_.get()));

  // OK: 3-arg substr with constant start and length
  auto ok3 = optimizeTypedExpr(
      "substr(name, 1, 5)", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(ok3, queryCtx_.get(), pool_.get()));

  // OK: the start and the length may be columns. SubstrFunction computes the
  // positions of each row with Presto's rules;
  // CudfFilterProjectTest.substrWithColumnStartAndLength checks the values of
  // these four shapes.
  for (const auto* ok :
       {"substr(name, a)",
        "substr(name, a, b)",
        "substr(name, a, 5)",
        "substr(name, 1, b)"}) {
    SCOPED_TRACE(ok);
    auto expr =
        optimizeTypedExpr(ok, rowType_, queryCtx_.get(), execCtx_.get());
    ASSERT_TRUE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  }

  // Bad: SubstrFunction takes no NULL constant position and no constant
  // string; the CPU evaluates these.
  for (const auto* bad :
       {"substr(name, cast(null as bigint))",
        "substr(name, 1, cast(null as bigint))",
        "substr('abcdef', a)"}) {
    SCOPED_TRACE(bad);
    auto expr =
        optimizeTypedExpr(bad, rowType_, queryCtx_.get(), execCtx_.get());
    ASSERT_FALSE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  }
}

TEST_F(CudfExpressionSelectionTest, signatureArrayAccess) {
  auto arrayRowType = ROW({
      {"arr", ARRAY(INTEGER())},
      {"idx_bigint", BIGINT()},
      {"idx_integer", INTEGER()},
  });

  for (const auto& functionName : {"element_at", "subscript"}) {
    SCOPED_TRACE(functionName);

    auto bigintExpr = parseAndInferTypedExpr(
        std::string(functionName) + "(arr, idx_bigint)",
        arrayRowType,
        execCtx_.get());
    ASSERT_TRUE(canExprRunOnGpu(bigintExpr, queryCtx_.get(), pool_.get()));

    auto integerExpr = parseAndInferTypedExpr(
        std::string(functionName) + "(arr, idx_integer)",
        arrayRowType,
        execCtx_.get());
    ASSERT_TRUE(canExprRunOnGpu(integerExpr, queryCtx_.get(), pool_.get()));
  }
}

TEST_F(CudfExpressionSelectionTest, signatureArrayJoin) {
  auto arrayRowType = ROW({
      {"names", ARRAY(VARCHAR())},
      {"documents", ARRAY(JSON())},
      {"ids", ARRAY(BIGINT())},
      {"sep", VARCHAR()},
  });

  for (const auto* ok : {"array_join(names, ', ')", "array_join(names, '')"}) {
    SCOPED_TRACE(ok);
    auto expr =
        optimizeTypedExpr(ok, arrayRowType, queryCtx_.get(), execCtx_.get());
    ASSERT_TRUE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  }

  // Stays on the CPU: a separator column or a null separator, the null
  // replacement form, elements that are not plain VARCHAR.
  for (const auto* bad :
       {"array_join(names, sep)",
        "array_join(names, cast(null as varchar))",
        "array_join(names, ', ', 'n/a')",
        "array_join(ids, ', ')",
        "array_join(documents, ', ')"}) {
    SCOPED_TRACE(bad);
    auto expr =
        optimizeTypedExpr(bad, arrayRowType, queryCtx_.get(), execCtx_.get());
    ASSERT_FALSE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  }
}

// Patch 98-lambdas: transform, filter, any_match, all_match and none_match
// with a lambda of one parameter run on the GPU when the body does, over a
// column, a computed array or a constant array; a body with a function the GPU
// lacks, the lambdas of more than one parameter and the map functions stay on
// the CPU.
TEST_F(CudfExpressionSelectionTest, lambdaFunctions) {
  auto rowType = ROW({
      {"names", ARRAY(VARCHAR())},
      {"ids", ARRAY(BIGINT())},
      {"items", ARRAY(ROW({{"name", VARCHAR()}, {"n", BIGINT()}}))},
      {"tag", VARCHAR()},
      {"cap", BIGINT()},
      {"pairs", MAP(VARCHAR(), BIGINT())},
      {"stamps", ARRAY(TIMESTAMP())},
  });
  const auto runsOnGpu = [&](const std::string& sql) {
    return canExprRunOnGpu(
        optimizeTypedExpr(sql, rowType, queryCtx_.get(), execCtx_.get()),
        queryCtx_.get(),
        pool_.get());
  };
  for (const auto* ok :
       {"transform(names, x -> upper(x))",
        "transform(items, r -> r.name)",
        "transform(items, r -> r.n * cap)",
        "transform(split(tag, ',', 10), x -> trim(x))",
        "filter(names, x -> x <> '')",
        "filter(items, r -> r.n > 1 and r.name like 'a%')",
        "any_match(names, x -> lower(x) like '%a%')",
        "all_match(ids, x -> x > 0)",
        "none_match(names, x -> x = tag)",
        "cardinality(filter(names, x -> x in ('a', 'b'))) > 0",
        "filter(names, x -> any_match(ids, i -> i > length(x)))",
        "transform(names, x -> CASE x WHEN 'a' THEN 'A' WHEN 'b' THEN 'B' "
        "ELSE x END)"}) {
    SCOPED_TRACE(ok);
    EXPECT_TRUE(runsOnGpu(ok));
  }
  for (const auto* bad :
       {"transform(names, x -> levenshtein_distance(x, 'a'))",
        "reduce(ids, 0, (s, x) -> s + x, s -> s)",
        "zip_with(ids, ids, (x, y) -> x + y)",
        "map_filter(pairs, (k, v) -> v > 0)",
        "transform_values(pairs, (k, v) -> v + 1)"}) {
    SCOPED_TRACE(bad);
    EXPECT_FALSE(runsOnGpu(bad));
  }

  // The failing-cast guard sees into a body. The CPU evaluates the body of
  // transform and filter on every element and raises as the GPU does; the
  // matches hold an element's error until another element decides them, and
  // a branch of if evaluates its lambda on the rows it takes alone, so a cast
  // in those bodies keeps the tree on the CPU.
  for (const auto* ok :
       {"filter(names, x -> cast(x as bigint) > 0)",
        "transform(names, x -> cast(x as double))"}) {
    SCOPED_TRACE(ok);
    EXPECT_TRUE(runsOnGpu(ok));
  }
  for (const auto* bad :
       {"any_match(names, x -> cast(x as bigint) > 0)",
        "all_match(names, x -> cast(x as bigint) > 0)",
        "none_match(names, x -> cast(x as bigint) > 0)",
        "if(cap > 0, transform(names, x -> cast(x as bigint)), ids)"}) {
    SCOPED_TRACE(bad);
    EXPECT_FALSE(runsOnGpu(bad));
  }

  // The session-dependent fallbacks see into a body as well: the cast from
  // TIMESTAMP to VARCHAR and date_trunc under
  // adjust_timestamp_to_session_timezone with a session time zone, the casts
  // from VARCHAR and from TIMESTAMP to VARCHAR under legacy_cast.
  const auto runsOnGpuWith = [&](const std::string& sql,
                                 core::QueryCtx* queryCtx) {
    return canExprRunOnGpu(
        parseAndInferTypedExpr(sql, rowType, execCtx_.get()),
        queryCtx,
        pool_.get());
  };
  const auto zoned = core::QueryCtx::create(
      nullptr,
      core::QueryConfig(
          {{core::QueryConfig::kAdjustTimestampToTimezone, "true"},
           {core::QueryConfig::kSessionTimezone, "Asia/Kolkata"}}));
  const auto legacy = core::QueryCtx::create(
      nullptr, core::QueryConfig({{core::QueryConfig::kLegacyCast, "true"}}));
  for (const auto* sql :
       {"transform(stamps, t -> cast(t as varchar))",
        "transform(stamps, t -> date_trunc('day', t))"}) {
    SCOPED_TRACE(sql);
    EXPECT_TRUE(runsOnGpuWith(sql, queryCtx_.get()));
    EXPECT_FALSE(runsOnGpuWith(sql, zoned.get()));
  }
  for (const auto* sql :
       {"transform(stamps, t -> cast(t as varchar))",
        "transform(names, x -> cast(x as double))"}) {
    SCOPED_TRACE(sql);
    EXPECT_TRUE(runsOnGpuWith(sql, queryCtx_.get()));
    EXPECT_FALSE(runsOnGpuWith(sql, legacy.get()));
  }

  auto expr = optimizeTypedExpr(
      "any_match(names, x -> lower(x) like '%a%')",
      rowType,
      queryCtx_.get(),
      execCtx_.get());
  auto cudfExpr = createCudfExpression(
      expr, rowType, pool_.get(), queryCtx_->queryConfig());
  EXPECT_NE(dynamic_cast<LambdaExpression*>(cudfExpr.get()), nullptr);
}

TEST_F(CudfExpressionSelectionTest, signatureUnixtime) {
  auto unixtimeRowType = ROW({
      {"seconds", DOUBLE()},
      {"ts", TIMESTAMP()},
      {"zoned", TIMESTAMP_WITH_TIME_ZONE()},
      {"count", BIGINT()},
  });

  for (const auto* ok :
       {"from_unixtime(seconds)",
        "to_unixtime(ts)",
        "to_unixtime(from_unixtime(seconds))",
        "from_unixtime(cast(count as double))"}) {
    SCOPED_TRACE(ok);
    auto expr =
        optimizeTypedExpr(ok, unixtimeRowType, queryCtx_.get(), execCtx_.get());
    ASSERT_TRUE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  }

  // Patch 69: the forms that return TIMESTAMP WITH TIME ZONE with a constant
  // zone; patch 98-datetime: the form that takes one.
  for (const auto* ok :
       {"from_unixtime(seconds, 'UTC')",
        "from_unixtime(seconds, 8, 0)",
        "to_unixtime(zoned)"}) {
    SCOPED_TRACE(ok);
    auto expr =
        optimizeTypedExpr(ok, unixtimeRowType, queryCtx_.get(), execCtx_.get());
    ASSERT_TRUE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  }

  // Stays on the CPU: a zone that is not a constant.
  for (const auto* bad :
       {"from_unixtime(seconds, cast(count as varchar))",
        "from_unixtime(seconds, count, 0)"}) {
    SCOPED_TRACE(bad);
    auto expr = optimizeTypedExpr(
        bad, unixtimeRowType, queryCtx_.get(), execCtx_.get());
    ASSERT_FALSE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  }
}

// The GPU takes or gives a TIMESTAMP WITH TIME ZONE in two expressions, the
// cast from TIMESTAMP and at_timezone with a constant zone, over a column or
// over each other; every other use of one stays on the CPU.
TEST_F(CudfExpressionSelectionTest, timestampWithTimeZone) {
  auto rowType = ROW({
      {"ts", TIMESTAMP()},
      {"zoned", TIMESTAMP_WITH_TIME_ZONE()},
      {"zone", VARCHAR()},
      {"seconds", DOUBLE()},
      {"d", DATE()},
  });
  const auto runsOnGpu = [&](const std::string& sql, core::QueryCtx* queryCtx) {
    return canExprRunOnGpu(
        parseAndInferTypedExpr(sql, rowType, execCtx_.get()),
        queryCtx,
        pool_.get());
  };

  for (const auto* ok :
       {"cast(ts as timestamp with time zone)",
        "at_timezone(cast(ts as timestamp with time zone), 'Asia/Hong_Kong')",
        "at_timezone(cast(from_unixtime(seconds) as timestamp with time zone), "
        "'+05:30')",
        "at_timezone(zoned, 'UTC')",
        "zoned",
        // Patch 60: the casts to TIMESTAMP and DATE and the comparisons.
        "cast(zoned as timestamp)",
        "cast(zoned as date)",
        "cast(at_timezone(zoned, 'America/Los_Angeles') as date)",
        "zoned = zoned",
        "zoned < cast(ts as timestamp with time zone)",
        "at_timezone(zoned, 'Asia/Kolkata') >= cast(cast('2021-01-01' as "
        "timestamp) as timestamp with time zone)",
        // Patch 69: the cast from DATE.
        "cast(d as timestamp with time zone)",
        // Patch 98-datetime: the special forms that copy the packed value,
        // and the functions that evaluate on the UTC instant.
        "coalesce(zoned, cast(ts as timestamp with time zone))",
        "if(seconds > 0.0, zoned, at_timezone(zoned, 'UTC'))",
        "case when seconds > 0.0 then zoned end",
        "zoned is null",
        "zoned is not null",
        "to_unixtime(zoned)",
        "date_diff('second', zoned, at_timezone(zoned, 'Asia/Kolkata'))",
        "date_diff('millisecond', zoned, cast(ts as timestamp with time zone))",
        "zoned between cast(ts as timestamp with time zone) and "
        "at_timezone(zoned, 'UTC')",
        "zoned between cast(cast('2021-01-01' as timestamp) as timestamp "
        "with time zone) and cast(cast('2022-01-01' as timestamp) as "
        "timestamp with time zone)"}) {
    SCOPED_TRACE(ok);
    ASSERT_TRUE(runsOnGpu(ok, queryCtx_.get()));
  }

  // Stays on the CPU: a zone column, at_timezone over a TIMESTAMP, a
  // TRY_CAST, the casts to the other types and any other function over the
  // packed value, even one whose inputs each pass alone: greatest and least
  // (which return the first of two equal instants), the calendar arithmetic
  // (date_add, date_diff in a day or longer unit, a date_trunc that is not
  // rendered), which needs the zone's transitions from local time to UTC.
  for (const auto* bad :
       {"at_timezone(zoned, zone)",
        "at_timezone(ts, 'Asia/Hong_Kong')",
        "try_cast(ts as timestamp with time zone)",
        "try_cast(zoned as timestamp)",
        "cast(zoned as varchar)",
        "greatest(zoned, zoned)",
        "least(zoned, zoned)",
        "date_add('day', 1, zoned)",
        "date_diff('day', zoned, zoned)",
        "date_trunc('day', zoned)"}) {
    SCOPED_TRACE(bad);
    ASSERT_FALSE(runsOnGpu(bad, queryCtx_.get()));
  }

  // The cast reads the TIMESTAMP in the session time zone and keys the result
  // with it, which the GPU does for UTC alone; at_timezone over a column does
  // not depend on the session.
  const auto kolkata = core::QueryCtx::create(
      nullptr,
      core::QueryConfig(
          {{core::QueryConfig::kSessionTimezone, "Asia/Kolkata"}}));
  ASSERT_FALSE(
      runsOnGpu("cast(ts as timestamp with time zone)", kolkata.get()));
  ASSERT_FALSE(runsOnGpu(
      "at_timezone(cast(ts as timestamp with time zone), 'UTC')",
      kolkata.get()));
  ASSERT_TRUE(runsOnGpu("at_timezone(zoned, 'Asia/Kolkata')", kolkata.get()));

  const auto adjusted = core::QueryCtx::create(
      nullptr,
      core::QueryConfig(
          {{core::QueryConfig::kAdjustTimestampToTimezone, "true"},
           {core::QueryConfig::kSessionTimezone, "America/New_York"}}));
  ASSERT_FALSE(
      runsOnGpu("cast(ts as timestamp with time zone)", adjusted.get()));
  // Patch 60: the cast from TIMESTAMP WITH TIME ZONE renders the value's zone;
  // the sessions that make the CPU render another one keep it on the CPU.
  ASSERT_FALSE(runsOnGpu("cast(zoned as timestamp)", adjusted.get()));
  ASSERT_TRUE(runsOnGpu("cast(zoned as date)", kolkata.get()));
  const auto ignoreLabel = core::QueryCtx::create(
      nullptr,
      core::QueryConfig(
          {{core::QueryConfig::kIgnoreTimeZoneLabel, "true"}}));
  ASSERT_FALSE(runsOnGpu("cast(zoned as date)", ignoreLabel.get()));

  const auto utc = core::QueryCtx::create(
      nullptr,
      core::QueryConfig({{core::QueryConfig::kSessionTimezone, "UTC"}}));
  ASSERT_TRUE(runsOnGpu("cast(ts as timestamp with time zone)", utc.get()));
}

TEST_F(CudfExpressionSelectionTest, signatureCastsInDivide) {
  // OK: numeric args are castable to double
  auto ok = optimizeTypedExpr(
      "divide(a, b)", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(ok, queryCtx_.get(), pool_.get()));
}

TEST_F(CudfExpressionSelectionTest, signatureTypeVariableCoalesce) {
  // OK: same type BIGINT
  auto ok1 = optimizeTypedExpr(
      "coalesce(a, b)", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(ok1, queryCtx_.get(), pool_.get()));

  // OK: VARCHAR with literal
  auto ok2 = optimizeTypedExpr(
      "coalesce(name, 'x')", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(ok2, queryCtx_.get(), pool_.get()));
}

TEST_F(CudfExpressionSelectionTest, signatureTypeVariableSwitchIf) {
  // OK: boolean + same type BIGINT
  auto ok1 = optimizeTypedExpr(
      "if(true, a, b)", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(ok1, queryCtx_.get(), pool_.get()));
}

TEST_F(CudfExpressionSelectionTest, switchWithoutElseResultTypes) {
  // Patch 98-rewrites: an ARRAY of a plain scalar element type too, whose
  // implicit NULL ELSE is a NULL cudf::list_scalar (makeNullListScalar());
  // CudfFilterProjectTest.caseAndCoalesceWithArrayConstantsRunOnGpu compares
  // CASE WHEN c0 < 4 THEN arr END with the CPU. An ARRAY of a logical type
  // (DATE) or of a nested type stays on the CPU.
  const std::vector<TypePtr> supported{
      BOOLEAN(),
      TINYINT(),
      SMALLINT(),
      INTEGER(),
      BIGINT(),
      REAL(),
      DOUBLE(),
      VARCHAR(),
      VARBINARY(),
      TIMESTAMP(),
      DATE(),
      DECIMAL(7, 2),
      DECIMAL(20, 2),
      ARRAY(BIGINT()),
      ARRAY(VARCHAR())};
  const std::vector<TypePtr> unsupported{
      ARRAY(DATE()),
      ARRAY(ARRAY(BIGINT())),
      ROW("x", BIGINT()),
      MAP(BIGINT(), BIGINT()),
      UNKNOWN(),
      HUGEINT(),
      INTERVAL_DAY_TIME(),
      INTERVAL_YEAR_MONTH()};
  for (const auto& name : {"switch", "if"}) {
    for (const bool expected : {false, true}) {
      for (const auto& type : expected ? supported : unsupported) {
        SCOPED_TRACE(fmt::format("{}: {}", name, type->toString()));
        auto expr = std::make_shared<core::CallTypedExpr>(
            type,
            std::vector<core::TypedExprPtr>{
                std::make_shared<core::FieldAccessTypedExpr>(BOOLEAN(), "flag"),
                std::make_shared<core::FieldAccessTypedExpr>(type, "value")},
            name);
        EXPECT_EQ(
            canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()), expected);
      }
    }
  }
}

TEST_F(CudfExpressionSelectionTest, switchConstantCondition) {
  for (const auto& sql :
       {"CASE WHEN true THEN a END",
        "CASE WHEN false THEN a END",
        "if(true, a, b)",
        "if(false, a, b)"}) {
    SCOPED_TRACE(sql);
    auto expr = parseAndInferTypedExpr(sql, rowType_, execCtx_.get());
    const auto* call = expr->asUnchecked<core::CallTypedExpr>();
    EXPECT_EQ(createCudfFunction(call->name(), expr, pool_.get()), nullptr);
    auto optimized =
        optimizeTypedExpr(sql, rowType_, queryCtx_.get(), execCtx_.get());
    EXPECT_TRUE(canExprRunOnGpu(optimized, queryCtx_.get(), pool_.get()));
  }
}

TEST_F(CudfExpressionSelectionTest, switchWithElseRetainsNestedTypes) {
  auto rowType = ROW({
      {"flag", BOOLEAN()},
      {"values", ARRAY(BIGINT())},
      {"others", ARRAY(BIGINT())},
      {"pair", ROW("x", BIGINT())},
      {"other_pair", ROW("x", BIGINT())},
  });
  for (const auto& sql :
       {"CASE WHEN flag THEN values ELSE others END",
        "CASE WHEN flag THEN pair ELSE other_pair END",
        "if(flag, values, others)",
        "if(flag, pair, other_pair)"}) {
    SCOPED_TRACE(sql);
    auto expr =
        optimizeTypedExpr(sql, rowType, queryCtx_.get(), execCtx_.get());
    EXPECT_TRUE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  }
}

TEST_F(CudfExpressionSelectionTest, castAndTryCast) {
  // OK: cast bigint -> double (supported by cuDF)
  auto okCast = optimizeTypedExpr(
      "cast(a AS double)", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(okCast, queryCtx_.get(), pool_.get()));

  // OK: try_cast bigint -> double (supported by cuDF)
  auto okTryCast = optimizeTypedExpr(
      "try_cast(a AS double)", rowType_, queryCtx_.get(), execCtx_.get());
  ASSERT_TRUE(canExprRunOnGpu(okTryCast, queryCtx_.get(), pool_.get()));

  // BAD: cast boolean -> date (expected unsupported by cuDF)
  auto badCast = optimizeTypedExpr(
      "cast(length(name) < 10 AS date)",
      rowType_,
      queryCtx_.get(),
      execCtx_.get());
  ASSERT_FALSE(canExprRunOnGpu(badCast, queryCtx_.get(), pool_.get()));

  // Patch 121: the cast from VARCHAR to DATE, CAST and TRY_CAST.
  for (const auto* sql : {"cast(name AS date)", "try_cast(name AS date)"}) {
    SCOPED_TRACE(sql);
    auto expr =
        optimizeTypedExpr(sql, rowType_, queryCtx_.get(), execCtx_.get());
    ASSERT_TRUE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  }
}

TEST_F(CudfExpressionSelectionTest, constantFoldingStringAllocatesOnCompile) {
  auto optimized = optimizeTypedExpr(
      "lower('ABCDEF')", rowType_, queryCtx_.get(), execCtx_.get());

  ASSERT_TRUE(optimized->isConstantKind());
  auto* constant = optimized->asUnchecked<core::ConstantTypedExpr>();
  auto value = constant->toConstantVector(execCtx_->pool());
  ASSERT_EQ(value->toString(0), "abcdef");
  if (constant->hasValueVector()) {
    ASSERT_EQ(constant->valueVector()->pool(), execCtx_->pool());
  }
}

// ---------------------------------------------------------------------------
// createCudfExpression tests — verify the pure-function compilation API
// and expression optimization.
// ---------------------------------------------------------------------------

TEST_F(CudfExpressionSelectionTest, compilerPureAstNoBoundaries) {
  // A simple arithmetic expression handled entirely by AST should compile
  // successfully.
  auto expr = parseAndInferTypedExpr("a + b", rowType_, execCtx_.get());
  auto result = createCudfExpression(
      expr, rowType_, pool_.get(), queryCtx_->queryConfig());
  ASSERT_NE(result, nullptr);
}

TEST_F(CudfExpressionSelectionTest, compilerFunctionBoundaryInAst) {
  // An expression like "a + b > cardinality(names)" where the top-level
  // comparison is AST but cardinality is only supported as a CudfFunction.
  // The compiler should handle mixed evaluators transparently.
  auto arrayType = ROW({
      {"a", BIGINT()},
      {"b", BIGINT()},
      {"names", ARRAY(VARCHAR())},
  });

  auto expr = parseAndInferTypedExpr(
      "a + b > cardinality(names)", arrayType, execCtx_.get());
  auto result = createCudfExpression(
      expr, arrayType, pool_.get(), queryCtx_->queryConfig());
  ASSERT_NE(result, nullptr);
}

TEST_F(CudfExpressionSelectionTest, compilerOptimizesConstantExpr) {
  // expression::optimize folds constant subtrees; "a + (1 + 2)" optimizes to
  // "a + 3".
  auto expr = parseAndInferTypedExpr("a + (1 + 2)", rowType_, execCtx_.get());

  const auto optimized =
      expression::optimize(expr, queryCtx_.get(), pool_.get());
  ASSERT_NE(optimized, nullptr);

  auto result = createCudfExpression(
      optimized, rowType_, pool_.get(), queryCtx_->queryConfig());
  ASSERT_NE(result, nullptr);

  // The optimized tree should have a constant child for the folded value.
  // It should be "a + 3" which has one FieldAccess child and one Constant.
  bool hasConstant = false;
  for (const auto& child : optimized->inputs()) {
    if (child->isConstantKind()) {
      hasConstant = true;
    }
  }
  EXPECT_TRUE(hasConstant)
      << "Constant folding should produce a constant child in 'a + (1+2)'";
}

TEST_F(CudfExpressionSelectionTest, compilerSimpleExpressionCompiles) {
  auto expr = parseAndInferTypedExpr("a + b", rowType_, execCtx_.get());
  auto result = createCudfExpression(
      expr, rowType_, pool_.get(), queryCtx_->queryConfig());
  ASSERT_NE(result, nullptr);
}


// Patch 98-strings: strpos, regexp_extract, regexp_replace, the two-argument
// split and to_hex(to_big_endian_64(x)) run on the GPU.
TEST_F(CudfExpressionSelectionTest, stringFunctionsRunOnGpu) {
  auto rowType = ROW({{"s", VARCHAR()}, {"t", VARCHAR()}, {"n", BIGINT()}});
  for (const auto* ok :
       {"strpos(s, t)",
        "strpos(s, 'abc')",
        "strpos(s, '') > 0",
        "strpos(lower(s), 'storage_partitions')",
        "regexp_extract(s, '^(\\d{3})', 1)",
        "regexp_extract(s, '(ardnet)', 1)",
        "regexp_extract(s, '^[a-z]+')",
        "regexp_extract(s, '^([0-9]{4}-[0-9]{1,2}-[0-9]{1,2})', 1)",
        "regexp_extract(s, '((?:vla-)?(?:sft|rl)-[0-9]{3,5}[a-z0-9-]*)', 1)",
        "regexp_extract(s, '(?i)(avdris-\\d+)', 1)",
        "regexp_replace(s, '^ssr/', '')",
        "regexp_replace(regexp_replace(s, '^ssr/', ''), '\\.(mp4|mcap)$', '')",
        "regexp_replace(s, '\\s+')",
        "regexp_replace(s, '^_+|_+$', '')",
        "regexp_replace(trim(s), '(?i)^test\\s*:\\s*', '')",
        "regexp_replace(s, '(\"https?://[^\"]*\")', '$1')",
        "regexp_replace(s, '(\"[^\"]*\": )([^\",]+)', '$1\"$2\"')",
        "split(s, ',')",
        "split(upper(trim(s)), '|')",
        "split(coalesce(s, ''), ';')",
        "to_hex(to_big_endian_64(n))",
        "regexp_replace(lower(to_hex(to_big_endian_64(n))), '^0+', '')",
        // Patch 131: an escaped hyphen inside a bracket class is the literal
        // hyphen, in every function that compiles through the translator.
        "regexp_like(s, '(?i)severity[\\s_\\-]*correct')",
        "regexp_extract(s, '([a-z\\-]+)', 1)",
        "regexp_split(s, '[\\s\\-]+')"}) {
    SCOPED_TRACE(ok);
    auto expr = optimizeTypedExpr(ok, rowType, queryCtx_.get(), execCtx_.get());
    ASSERT_TRUE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  }
}

// Patch 98-strings: the shapes the GPU would evaluate differently from the
// CPU, or whose errors the CPU raises, stay on the CPU.
TEST_F(CudfExpressionSelectionTest, stringFunctionShapesStayOnTheCpu) {
  auto rowType = ROW({{"s", VARCHAR()}, {"t", VARCHAR()}, {"n", BIGINT()}});
  for (const auto* bad :
       {// The instance form of strpos.
        "strpos(s, t, 2)",
        // A pattern column.
        "regexp_extract(s, t)",
        "regexp_replace(s, t, '')",
        // A group not every match captures: NULL here, '' on the CPU.
        "regexp_extract(s, '(a)|b', 1)",
        "regexp_extract(s, '(a)?b', 1)",
        "regexp_extract(s, '(a)*b', 1)",
        // No such group: the CPU raises.
        "regexp_extract(s, '(a)', 2)",
        "regexp_extract(s, 'abc', -1)",
        "regexp_replace(s, '(a)', '$2')",
        // Outside the regex dialect the GPU shares with Java.
        "regexp_extract(s, 'a+?', 0)",
        "regexp_replace(s, '\\pL', '')",
        // A pattern that can match the empty string: the engines place the
        // empty matches differently.
        "regexp_replace(s, 'x*', '-')",
        "regexp_replace(s, '^', 'x')",
        "regexp_replace(s, 'a|', 'x')",
        "regexp_replace(s, '\xc3\xa9?', '-')",
        // A backslash or a bare '$' in the replacement.
        "regexp_replace(s, '(a)', '\\$1')",
        "regexp_replace(s, 'a', '$x')",
        "regexp_replace(s, 'a', 'cost: $')",
        // An empty or non-constant delimiter.
        "split(s, '')",
        // Patch 130: to_hex(to_utf8(s)) left this list; to_hex(VARBINARY)
        // runs on the GPU (hashingFunctionsRunOnGpu).
        "split(s, t)",
        // Patch 131: the regexp_extract_all shapes the GPU does not give
        // exactly (regexpExtractAllShapes has the admitted ones): two or
        // more groups with a group asked for, an alternation or an optional
        // group, no such group, a pattern that can match the empty string, a
        // pattern or a group column, a lazy quantifier, a counted repeat
        // past cuDF's 999.
        "regexp_extract_all(s, '(\\d+)([a-z]+)', 1)",
        "regexp_extract_all(s, '(a)|b', 1)",
        "regexp_extract_all(s, '(a)?b', 1)",
        "regexp_extract_all(s, '(a)', 2)",
        "regexp_extract_all(s, 'a*')",
        "regexp_extract_all(s, t)",
        "regexp_extract_all(s, '(a)', n)",
        "regexp_extract_all(s, 'a+?')",
        "regexp_extract_all(s, '(a){1000}', 1)"}) {
    SCOPED_TRACE(bad);
    auto expr =
        optimizeTypedExpr(bad, rowType, queryCtx_.get(), execCtx_.get());
    ASSERT_FALSE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  }
}

// Patch 130: to_utf8, md5, sha256, to_hex and crc32 over Presto's types run on
// the GPU (prestosql/HashFunctions.h): the telemetry's digest chains compared
// with a constant or prefix-compared after substr, the bare md5 grouping key,
// the crc32 bucket, and to_hex(to_utf8(s)), the former CPU pin of
// stringFunctionShapesStayOnTheCpu. A chain whose inner or outer function has
// no GPU form stays on the CPU: xxhash64, sha1, from_utf8, from_base64, and
// length over a VARBINARY (the GPU length binds bigint(varchar) only and
// counts characters where the CPU's length(varbinary) counts bytes; the
// binder has no VARBINARY coercion). With cudf.hashing_functions_enabled=
// false every admitted shape is refused.
TEST_F(CudfExpressionSelectionTest, hashingFunctionsRunOnGpu) {
  auto rowType = ROW({{"s", VARCHAR()}, {"t", VARCHAR()}, {"n", BIGINT()}});
  const std::vector<std::string> onGpu{
      "to_utf8(s)",
      "md5(to_utf8(s))",
      "sha256(to_utf8(s))",
      "to_hex(md5(to_utf8(s)))",
      "to_hex(sha256(to_utf8(substr(s, 1, 2))))",
      // The class S compare against a folded constant.
      "to_hex(sha256(to_utf8(s))) = "
      "'5029289F76BCDF50D489B0B2636855B41959011F164BABBEDD006A49972396B7'",
      // The class M2 prefix compares.
      "substr(to_hex(md5(to_utf8(s))), 1, 1) < '4'",
      "substr(to_hex(md5(to_utf8(s))), 1, 2) < '16'",
      // The class C bucket.
      "crc32(to_utf8(coalesce(s, ''))) % 128 = 22",
      "to_hex(to_utf8(s))",
      // The M1 outer compare's shape.
      "concat(s, ':', to_hex(md5(to_utf8(s))))"};
  for (const auto& ok : onGpu) {
    SCOPED_TRACE(ok);
    auto expr = optimizeTypedExpr(ok, rowType, queryCtx_.get(), execCtx_.get());
    ASSERT_TRUE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  }
  for (const auto* bad :
       {"xxhash64(to_utf8(s))",
        "sha1(to_utf8(s))",
        "from_utf8(to_utf8(s))",
        "to_hex(from_base64(s))",
        "length(to_utf8(s))"}) {
    SCOPED_TRACE(bad);
    auto expr =
        optimizeTypedExpr(bad, rowType, queryCtx_.get(), execCtx_.get());
    ASSERT_FALSE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  }
  // The switch: off, every admitted shape stays on the CPU.
  auto& config = CudfConfig::getInstance();
  const auto previous = config.hashingFunctionsEnabled;
  SCOPE_EXIT {
    config.hashingFunctionsEnabled = previous;
  };
  config.hashingFunctionsEnabled = false;
  for (const auto& sql : onGpu) {
    SCOPED_TRACE(sql);
    auto expr =
        optimizeTypedExpr(sql, rowType, queryCtx_.get(), execCtx_.get());
    ASSERT_FALSE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  }
}

// Patch 131: cast(DOUBLE AS VARCHAR) runs on the GPU (the formatter kernel
// aot::prestoDoubleToVarchar behind isDoubleToVarcharCastEnabled()): the
// telemetry's speed-limit arithmetic cast to text, the text lower-cased in a
// NOT IN, compared with a constant and read back as a REAL. REAL and DECIMAL
// sources keep the CPU (their formats are later items). With
// cudf.double_to_varchar_cast_enabled=false every admitted shape is refused.
TEST_F(CudfExpressionSelectionTest, doubleToVarcharCastRunsOnGpu) {
  auto rowType = ROW({{"d", DOUBLE()}, {"r", REAL()}, {"s", VARCHAR()}});
  const std::vector<std::string> onGpu{
      "cast(d as varchar)",
      "try_cast(d as varchar)",
      "cast(d / 65535.0 * 130.0 as varchar)",
      "not lower(cast(d as varchar)) in ('pnc', 'mlops')",
      "cast(cast(d as varchar) as real) < cast(0 as real)",
      "cast(d as varchar) <> '-63'"};
  for (const auto& ok : onGpu) {
    SCOPED_TRACE(ok);
    auto expr = optimizeTypedExpr(ok, rowType, queryCtx_.get(), execCtx_.get());
    ASSERT_TRUE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  }
  for (const auto* bad :
       {"cast(r as varchar)", "cast(cast(d as decimal(10, 2)) as varchar)"}) {
    SCOPED_TRACE(bad);
    auto expr =
        optimizeTypedExpr(bad, rowType, queryCtx_.get(), execCtx_.get());
    ASSERT_FALSE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  }
  // The switch: off, every admitted shape stays on the CPU.
  auto& config = CudfConfig::getInstance();
  const auto previous = config.doubleToVarcharCastEnabled;
  SCOPE_EXIT {
    config.doubleToVarcharCastEnabled = previous;
  };
  config.doubleToVarcharCastEnabled = false;
  for (const auto& sql : onGpu) {
    SCOPED_TRACE(sql);
    auto expr =
        optimizeTypedExpr(sql, rowType, queryCtx_.get(), execCtx_.get());
    ASSERT_FALSE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  }
}

// Patch 131: regexp_extract_all over cudf::strings::findall runs on the GPU
// for group 0 (two arguments, or a third of 0) and for a one-group pattern
// every match captures (group 1) of a constant pattern the translator takes
// that cannot match the empty string: the telemetry's '(athnet)' under
// cardinality(..) > 0, the two-argument '(safety)' under contains over
// upper(coalesce(..)), and the two-argument class patterns of the wider
// class. Declined, and kept on the CPU: two or more groups with a group asked
// for (no strided gather), an alternation or an optional group (NULL on the
// CPU, '' in cuDF), a group the CPU rejects, a pattern that can match the
// empty string, a pattern or a group column, a lazy quantifier (outside the
// shared dialect) and a counted repeat past cuDF's 999 (the group-0 and the
// group-1 compiles both decline on nullptr). With
// cudf.regexp_extract_all_enabled=false every admitted shape is refused.
TEST_F(CudfExpressionSelectionTest, regexpExtractAllShapes) {
  auto rowType = ROW({{"s", VARCHAR()}, {"t", VARCHAR()}, {"n", BIGINT()}});
  const std::vector<std::string> onGpu{
      "regexp_extract_all(s, '(athnet)', 1)",
      "regexp_extract_all(s, '(safety)')",
      "cardinality(regexp_extract_all(s, '(athnet)', 1)) > 0",
      "contains(regexp_extract_all(upper(coalesce(s, '')), '(safety)'), "
      "'DAT-15936')",
      "regexp_extract_all(s, '[A-Za-z0-9_-]+')",
      "regexp_extract_all(s, 'AVDRIS-[0-9]+')"};
  for (const auto& ok : onGpu) {
    SCOPED_TRACE(ok);
    auto expr = optimizeTypedExpr(ok, rowType, queryCtx_.get(), execCtx_.get());
    ASSERT_TRUE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  }
  for (const auto* bad :
       {"regexp_extract_all(s, '(\\d+)([a-z]+)', 1)",
        "regexp_extract_all(s, '(a)|b', 1)",
        "regexp_extract_all(s, '(a)?b', 1)",
        "regexp_extract_all(s, '(a)', 2)",
        "regexp_extract_all(s, 'a*')",
        "regexp_extract_all(s, t)",
        "regexp_extract_all(s, '(a)', n)",
        "regexp_extract_all(s, 'a+?')",
        "regexp_extract_all(s, '(a){1000}', 1)"}) {
    SCOPED_TRACE(bad);
    auto expr =
        optimizeTypedExpr(bad, rowType, queryCtx_.get(), execCtx_.get());
    ASSERT_FALSE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  }
  // The switch: off, every admitted shape stays on the CPU.
  auto& config = CudfConfig::getInstance();
  const auto previous = config.regexpExtractAllEnabled;
  SCOPE_EXIT {
    config.regexpExtractAllEnabled = previous;
  };
  config.regexpExtractAllEnabled = false;
  for (const auto& sql : onGpu) {
    SCOPED_TRACE(sql);
    auto expr =
        optimizeTypedExpr(sql, rowType, queryCtx_.get(), execCtx_.get());
    ASSERT_FALSE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
  }
}

// Patch 98-strings: the shape analysis of a translated pattern that decides
// what regexp_replace (no empty match) and regexp_extract (a group every
// match captures) run on the GPU.
TEST_F(CudfExpressionSelectionTest, translatedRegexShape) {
  using cudf_velox::prestosql::analyzeTranslatedRegex;
  struct Case {
    const char* pattern;
    bool canMatchEmpty;
    std::vector<bool> groupMandatory;
  };
  const std::vector<Case> cases = {
      {"^0+", false, {true}},
      {"\\s+", false, {true}},
      {"^_+|_+$", false, {true}},
      {"\\.(mp4|mcap)$", false, {true, true}},
      {"^(\\d{3})", false, {true, true}},
      {"(a)|b", false, {true, false}},
      {"(a)?b", false, {true, false}},
      {"(a)*", true, {true, false}},
      {"(a){0,3}b", false, {true, false}},
      {"(a){1,}b", false, {true, true}},
      {"((?:vla-)?(?:sft|rl)-[0-9]{3,5}[a-z0-9-]*)", false, {true, true}},
      {"(\"[^\"]*\": )([^\",]+)", false, {true, true, true}},
      {"x*", true, {true}},
      {"^", true, {true}},
      {"\\b", true, {true}},
      {"(?:a|)", true, {true}},
      {"a?b?", true, {true}},
      {"(a(b))", false, {true, true, true}},
      {"(a(b)?)", false, {true, true, false}},
      {"[\\]a-z]+\\{", false, {true}},
      // A quantified multi-byte literal is one atom.
      {"\xc3\xa9?", true, {true}},
      {"a\xc3\xa9*", false, {true}},
      {"(\xc3\xa9)?x", false, {true, false}},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.pattern);
    const auto shape = analyzeTranslatedRegex(c.pattern);
    ASSERT_TRUE(shape.parsed);
    EXPECT_EQ(shape.canMatchEmpty, c.canMatchEmpty);
    ASSERT_EQ(shape.groupMandatory.size(), c.groupMandatory.size());
    for (size_t g = 0; g < c.groupMandatory.size(); ++g) {
      EXPECT_EQ(
          static_cast<bool>(shape.groupMandatory[g]),
          static_cast<bool>(c.groupMandatory[g]))
          << "group " << g;
    }
  }
  // Outside the shapes analyzed: the expression stays on the CPU.
  for (const auto* bad : {"(a", "a)", "*a", "a{,2}", "[a-z", "a{2", "a}"}) {
    SCOPED_TRACE(bad);
    EXPECT_FALSE(analyzeTranslatedRegex(bad).parsed);
  }
}

// Patch 98-strings: the translation's end anchors. '$' becomes cuDF's \Z (the
// end of the text only, as RE2 on the CPU reads '$'; cuDF's own '$' also
// matches before a final newline), \z becomes \Z, and an escaped '$' or one
// in a class stays literal.
TEST_F(CudfExpressionSelectionTest, translatedRegexEndAnchor) {
  using cudf_velox::prestosql::translateJavaRegex;
  struct Case {
    const char* java;
    const char* translated;
  };
  const std::vector<Case> cases = {
      {"v\\d+$", "v\\d+\\Z"},
      {"^_+|_+$", "^_+|_+\\Z"},
      {"\\.(mp4|mcap)$", "\\.(mp4|mcap)\\Z"},
      {"(?i)abc\\d*$", "abc\\d*\\Z"},
      {"a\\z", "a\\Z"},
      {"\\$$", "\\$\\Z"},
      {"[$]+", "[$]+"},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.java);
    const auto translated = translateJavaRegex(c.java);
    ASSERT_TRUE(translated.has_value());
    EXPECT_EQ(translated->pattern, c.translated);
  }
}

// Patch 98-arrays: the array and map shapes of the telemetry run on the GPU:
// element_at over a MAP literal keyed by a column, contains over a constant
// array (an IN list) and over a constructor (equalities), array_distinct,
// array_sort, array_except, array_intersect, sequence, and an ARRAY literal
// projected on its own. A constant array with a NULL element keeps contains on
// the CPU (the AST IN would drop the element), and a MAP result has no cuDF
// column.
TEST_F(CudfExpressionSelectionTest, arrayAndMapShapes) {
  auto parse = [&](const std::string& sql) {
    return optimizeTypedExpr(
        sql,
        rowType_,
        queryCtx_.get(),
        execCtx_.get(),
        {.parseIntegerAsBigint = false, .functionPrefix = ""});
  };
  for (const auto& sql :
       {"element_at(map(ARRAY['Deployed', 'Staged'], ARRAY[0, 1]), name)",
        "element_at(map(ARRAY[1, 2], ARRAY['a', 'b']), c)",
        "element_at(map(ARRAY['k'], ARRAY[cast(null as bigint)]), name)",
        "contains(ARRAY['x', 'y'], name)",
        "contains(ARRAY[name, 'x', name], 'y')",
        "contains(ARRAY[name, 'x'], name)",
        // The GPU split takes a limit.
        "array_distinct(split(name, ',', 10))",
        "array_sort(array_distinct(split(name, ',', 10)))",
        "array_except(split(name, ',', 10), ARRAY['x'])",
        "array_except(split(name, ',', 10), split(name, ';', 10))",
        "array_intersect(split(name, ',', 10), ARRAY['x', 'y'])",
        "sequence(a, b)",
        "sequence(cast(1 as bigint), a)",
        "sequence(a, b, cast(2 as bigint))",
        "sequence(date, date)",
        "cardinality(sequence(a, b))",
        "ARRAY['x', 'y']",
        "ARRAY[1, 2, 3]"}) {
    SCOPED_TRACE(sql);
    ASSERT_TRUE(canExprRunOnGpu(parse(sql), queryCtx_.get(), pool_.get()));
  }
  for (const auto& sql :
       {"contains(ARRAY['x', cast(null as varchar)], name)",
        "map(ARRAY['a'], ARRAY[name])",
        "element_at(map(ARRAY['a'], ARRAY[name]), name)"}) {
    SCOPED_TRACE(sql);
    ASSERT_FALSE(canExprRunOnGpu(parse(sql), queryCtx_.get(), pool_.get()));
  }
  // The rewrites, on the optimized trees. The lookups' trees are compared,
  // not their text: toString() prints a field as ROW["name"].
  const auto simplified = [&](const std::string& sql) {
    return cudf_velox::optimizeForCudf(
        parse(sql), queryCtx_.get(), pool_.get());
  };
  EXPECT_EQ(
      simplified("contains(ARRAY[name, 'x'], name)")
          ->toString()
          .rfind("or(eq(", 0),
      0);
  EXPECT_EQ(
      simplified("contains(ARRAY['x', 'y'], name)")
          ->toString()
          .rfind("in(", 0),
      0);
  const auto expectSimplifiesTo = [&](const std::string& sql,
                                      const core::TypedExprPtr& expected) {
    SCOPED_TRACE(sql);
    const auto actual = simplified(sql);
    EXPECT_TRUE(*actual == *expected)
        << actual->toString() << " vs " << expected->toString();
  };
  expectSimplifiesTo(
      "element_at(map(ARRAY['p', 'q'], ARRAY[name, 'v']), 'p')", parse("name"));
  expectSimplifiesTo(
      "cardinality(map(ARRAY['p', 'q'], ARRAY[name, 'v']))",
      std::make_shared<core::ConstantTypedExpr>(
          BIGINT(), Variant(static_cast<int64_t>(2))));
}

// Patch 131: Presto's m['k'] is subscript(m, 'k'); over a constant-key MAP
// constructor with a constant key, rewriteMapConstructorLookup() folds it as
// it folds element_at (Patch 98-arrays): the value's expression for a key
// the map holds, a typed NULL for one it lacks (NULL on the Velox CPU too,
// SubscriptUtil.cpp). G15601's forms run on the GPU: the lookup compared
// with a constant and under json_extract_scalar(..) IS NULL. A MAP column, a
// constructor with duplicate keys (the CPU raises) or a column key keeps the
// node, and the switch keeps every subscript as it is parsed.
TEST_F(CudfExpressionSelectionTest, mapSubscriptRewrite) {
  auto rowType = ROW({{"name", VARCHAR()}, {"m", MAP(VARCHAR(), VARCHAR())}});
  auto parse = [&](const std::string& sql) {
    return optimizeTypedExpr(sql, rowType, queryCtx_.get(), execCtx_.get());
  };
  const auto simplified = [&](const std::string& sql) {
    return cudf_velox::optimizeForCudf(
        parse(sql), queryCtx_.get(), pool_.get());
  };
  const auto expectSimplifiesTo = [&](const std::string& sql,
                                      const core::TypedExprPtr& expected) {
    SCOPED_TRACE(sql);
    const auto actual = simplified(sql);
    EXPECT_TRUE(*actual == *expected)
        << actual->toString() << " vs " << expected->toString();
  };
  const std::string lookup = "map(ARRAY['p', 'q'], ARRAY[name, 'v'])";
  expectSimplifiesTo(lookup + "['p']", parse("name"));
  expectSimplifiesTo(
      lookup + "['q']",
      std::make_shared<core::ConstantTypedExpr>(VARCHAR(), Variant("v")));
  expectSimplifiesTo(
      lookup + "['z']", core::ConstantTypedExpr::makeNull(VARCHAR()));
  for (const auto* ok :
       {"map(ARRAY['program', 'project'], ARRAY[name, 'v'])['program'] = 'x'",
        "json_extract_scalar(map(ARRAY['program'], ARRAY[name])['program'], "
        "'$.k') is null"}) {
    SCOPED_TRACE(ok);
    ASSERT_TRUE(canExprRunOnGpu(parse(ok), queryCtx_.get(), pool_.get()));
  }
  for (const auto* bad :
       {"m['p']",
        "map(ARRAY['p', 'p'], ARRAY[name, 'v'])['p']",
        "map(ARRAY['p'], ARRAY[name])[name]"}) {
    SCOPED_TRACE(bad);
    ASSERT_FALSE(canExprRunOnGpu(parse(bad), queryCtx_.get(), pool_.get()));
  }
  // The switch: off, the subscript stays as parsed and on the CPU.
  auto& config = CudfConfig::getInstance();
  const auto previous = config.mapSubscriptRewriteEnabled;
  SCOPE_EXIT {
    config.mapSubscriptRewriteEnabled = previous;
  };
  config.mapSubscriptRewriteEnabled = false;
  expectSimplifiesTo(lookup + "['p']", parse(lookup + "['p']"));
  ASSERT_FALSE(
      canExprRunOnGpu(parse(lookup + "['p']"), queryCtx_.get(), pool_.get()));
}

// Patch 129: the trees the SQL parser cannot spell (an ARRAY literal or an IN
// list takes constants and casts of constants only, and IN is no function
// name), built by hand for the set-membership tests: a call over its inputs,
// a constant ARRAY(rowType) list of Variant rows (a Presto plan carries the
// list as a value vector, which the FilterProject test pins) and a NULL
// constant of a type.
core::TypedExprPtr setMembershipCall(
    const TypePtr& type,
    const std::string& name,
    std::vector<core::TypedExprPtr> inputs) {
  return std::make_shared<core::CallTypedExpr>(type, std::move(inputs), name);
}

core::TypedExprPtr constantRows(
    const TypePtr& rowType,
    const std::vector<std::vector<Variant>>& rows) {
  std::vector<Variant> elements;
  elements.reserve(rows.size());
  for (const auto& row : rows) {
    elements.push_back(Variant::row(row));
  }
  return std::make_shared<core::ConstantTypedExpr>(
      ARRAY(rowType), Variant::array(std::move(elements)));
}

core::TypedExprPtr nullConstant(const TypePtr& type) {
  return std::make_shared<core::ConstantTypedExpr>(
      type, Variant::null(type->kind()));
}

// Patch 129: the set-membership shapes of the telemetry run on the GPU as the
// equalities the AST evaluates: arrays_overlap(ARRAY[e1, ..], constant array),
// in either order, becomes the OR of in(ei, distinct constants), and
// in(row_constructor(e1, e2), constant rows) the OR over the distinct rows of
// the AND over the field equalities, grouped by a non-column field when there
// are two fields; eq(row_constructor(..), ROW constant), Presto's plan of a
// one-row IN, is the AND alone. A NULL constant, a NULL element or field, an
// element or field type the AST does not compare, an empty list, a type
// mismatch or a list over the term cap keeps the node with a reason that
// names the cause (no colon inside it: the connector's attribution splits the
// category from the expression at the first one), and the switch keeps every
// shape as it is parsed.
TEST_F(CudfExpressionSelectionTest, setMembershipRewrites) {
  auto parse = [&](const std::string& sql) {
    return optimizeTypedExpr(
        sql,
        rowType_,
        queryCtx_.get(),
        execCtx_.get(),
        {.parseIntegerAsBigint = false, .functionPrefix = ""});
  };
  const auto optimized = [&](const core::TypedExprPtr& expr) {
    return cudf_velox::optimizeForCudf(expr, queryCtx_.get(), pool_.get());
  };
  // The category remainingFilterCpuReason() names for the optimized tree, or
  // "<gpu>"; canFilterRunOnGpu() must agree with it.
  const auto reasonOf = [&](const core::TypedExprPtr& expr) {
    const auto result =
        remainingFilterCpuReason(optimized(expr), queryCtx_.get());
    EXPECT_EQ(canFilterRunOnGpu(expr, queryCtx_.get(), pool_.get()), !result)
        << expr->toString();
    return result.value_or("<gpu>");
  };
  const auto reason = [&](const std::string& sql) {
    return reasonOf(parse(sql));
  };
  // The optimized tree's text starts with 'prefix' (a field prints as
  // ROW["name"], so the shapes are checked by their operator spine).
  const auto optimizedStartsWith = [&](const core::TypedExprPtr& expr,
                                       const std::string& prefix) {
    const auto text = optimized(expr)->toString();
    EXPECT_EQ(text.rfind(prefix, 0), 0) << text << " vs " << prefix;
  };
  // Tree equality against an expected tree, and against itself for a shape
  // the rewrite must leave alone, through optimizeForCudf() and through
  // simplifyForCudf() on its own.
  const auto expectSimplifiesTo = [&](const core::TypedExprPtr& expr,
                                      const core::TypedExprPtr& expected) {
    SCOPED_TRACE(expr->toString());
    const auto actual = optimized(expr);
    EXPECT_TRUE(*actual == *expected)
        << actual->toString() << " vs " << expected->toString();
  };
  const auto expectUnchanged = [&](const core::TypedExprPtr& expr) {
    expectSimplifiesTo(expr, expr);
    const auto simplified = cudf_velox::simplifyForCudf(expr);
    EXPECT_TRUE(*simplified == *expr)
        << simplified->toString() << " vs " << expr->toString();
  };

  // Rewrite A, admitted: a two-element constructor (one element a call), the
  // mirror order (the CPU swaps a constant left side too), duplicates in the
  // constant array, plain integers, and a conjunct beside another.
  const std::string twoElements =
      "arrays_overlap(ARRAY[name, substr(name, 1, 2)], ARRAY['y', 'z'])";
  const std::string duplicates =
      "arrays_overlap(ARRAY[name], ARRAY['y', 'y', 'z'])";
  const std::string threeConstants =
      "arrays_overlap(ARRAY[name], ARRAY['x', 'y', 'z'])";
  const std::vector<std::string> overlapOnGpu{
      twoElements,
      "arrays_overlap(ARRAY['y', 'z'], ARRAY[name])",
      duplicates,
      threeConstants,
      "arrays_overlap(ARRAY[c, 7], ARRAY[1, 2])",
      "arrays_overlap(ARRAY[name, 'y'], ARRAY['x']) and a > cast(1 as bigint)",
  };
  for (const auto& sql : overlapOnGpu) {
    SCOPED_TRACE(sql);
    ASSERT_TRUE(canExprRunOnGpu(parse(sql), queryCtx_.get(), pool_.get()));
    EXPECT_EQ(reason(sql), "<gpu>");
  }
  optimizedStartsWith(
      parse("arrays_overlap(ARRAY['y', 'z'], ARRAY[name])"), "in(");
  optimizedStartsWith(parse(twoElements), "or(in(");
  // De-duplication: the distinct constants, in their first order, as a new
  // list; the left operand is the constructor's input as it was.
  expectSimplifiesTo(
      parse(duplicates),
      setMembershipCall(
          BOOLEAN(),
          "in",
          {parse("name"),
           std::make_shared<core::ConstantTypedExpr>(
               ARRAY(VARCHAR()),
               Variant::array(
                   std::vector<Variant>{Variant("y"), Variant("z")}))}));

  // Rewrite A, declined, each with its reason: a NULL element (the AST IN
  // would drop it and turn Presto's NULL into FALSE) and a DOUBLE element
  // (the CPU's compare is NaN-aware, the AST's is not).
  for (const auto& [sql, expectedReason] :
       std::vector<std::pair<std::string, std::string>>{
           {"arrays_overlap(ARRAY[name], ARRAY['x', cast(null as varchar)])",
            "set membership stays on the CPU: constant array has a NULL "
            "element"},
           {"arrays_overlap(ARRAY[cast(a as double)], ARRAY[1.5])",
            "set membership stays on the CPU: element type DOUBLE is not an "
            "AST equality type"},
       }) {
    SCOPED_TRACE(sql);
    ASSERT_FALSE(canExprRunOnGpu(parse(sql), queryCtx_.get(), pool_.get()));
    EXPECT_EQ(reason(sql), expectedReason);
    expectUnchanged(parse(sql));
  }
  // DATE is no AST equality type either; the reason renders the kind's
  // physical name (Type::kindName()), so only the clause is pinned.
  {
    const std::string sql =
        "arrays_overlap(ARRAY[date], ARRAY[date '2020-01-01'])";
    ASSERT_FALSE(canExprRunOnGpu(parse(sql), queryCtx_.get(), pool_.get()));
    const auto text = reason(sql);
    EXPECT_EQ(
        text.rfind("set membership stays on the CPU: element type ", 0), 0)
        << text;
    EXPECT_NE(text.find(" is not an AST equality type"), std::string::npos)
        << text;
  }
  // A left side that is no constructor (a split, an ARRAY column) is not a
  // Patch 129 shape and keeps today's generic text.
  {
    const std::string sql = "arrays_overlap(split(name, ',', 10), ARRAY['x'])";
    ASSERT_FALSE(canExprRunOnGpu(parse(sql), queryCtx_.get(), pool_.get()));
    const auto text = reason(sql);
    EXPECT_EQ(text.rfind("no cuDF evaluator for ", 0), 0) << text;
    EXPECT_NE(text.find("arrays_overlap("), std::string::npos) << text;
  }
  // The trees the parser cannot spell: a NULL constant array (an ARRAY
  // literal of NULL has no element type), an empty one (ARRAY[] has none),
  // a constructor whose elements are not of the constant's element type (no
  // planner gives one) and a ROW element.
  const auto nameArray = setMembershipCall(
      ARRAY(VARCHAR()), "array_constructor", {parse("name")});
  const auto varcharList = [](std::vector<Variant> values) {
    return std::make_shared<core::ConstantTypedExpr>(
        ARRAY(VARCHAR()), Variant::array(std::move(values)));
  };
  const auto overlapOf = [&](const core::TypedExprPtr& array,
                             const core::TypedExprPtr& constant) {
    return setMembershipCall(BOOLEAN(), "arrays_overlap", {array, constant});
  };
  const auto rowOf = [&](const std::string& sql) {
    return parseAndInferTypedExpr(sql, rowType_, execCtx_.get());
  };
  const auto namePair = rowOf("row_constructor(name, name)");
  // Patch 129 (review): VARBINARY is an AST string, but its constants read
  // back as VARCHAR Variants, which ConstantTypedExpr rejects for a
  // VARBINARY type, so both rewrites decline it with the typed reason. No
  // column of rowType_ is VARBINARY: the field is built by hand (the walk
  // reads its type only).
  const auto bytes =
      std::make_shared<core::FieldAccessTypedExpr>(VARBINARY(), "bytes");
  for (const auto& [expr, expectedReason] :
       std::vector<std::pair<core::TypedExprPtr, std::string>>{
           {overlapOf(nameArray, nullConstant(ARRAY(VARCHAR()))),
            "set membership stays on the CPU: constant array is NULL"},
           {overlapOf(nameArray, varcharList({})),
            "set membership stays on the CPU: constant array is empty"},
           {overlapOf(
                setMembershipCall(
                    ARRAY(BIGINT()), "array_constructor", {parse("a")}),
                varcharList({Variant("x")})),
            "set membership stays on the CPU: array elements are not of the "
            "constant array's element type"},
           {overlapOf(
                setMembershipCall(
                    ARRAY(namePair->type()), "array_constructor", {namePair}),
                constantRows(namePair->type(), {{Variant("a"), Variant("b")}})),
            "set membership stays on the CPU: element type ROW is not an AST "
            "equality type"},
           // Patch 129 (review): a VARBINARY element; the repeat would have
           // made the rewrite build the constant that throws.
           {overlapOf(
                setMembershipCall(
                    ARRAY(VARBINARY()), "array_constructor", {bytes}),
                std::make_shared<core::ConstantTypedExpr>(
                    ARRAY(VARBINARY()),
                    Variant::array(std::vector<Variant>{
                        Variant::binary("x"), Variant::binary("x")}))),
            "set membership stays on the CPU: element type VARBINARY is not "
            "an AST equality type"},
       }) {
    SCOPED_TRACE(expr->toString());
    ASSERT_FALSE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
    EXPECT_EQ(reasonOf(expr), expectedReason);
    expectUnchanged(expr);
  }

  // Rewrite B, built by hand (the parser folds an IN list of constants only
  // and takes no ROW in it): the plain form over two column fields (the I3
  // shape), the grouped form over a non-column field with fewer distinct
  // constants (evaluated once per constant, the other field as an IN, or one
  // eq, over the rows that share it), and Rule B' in both orders.
  const auto inList = [&](const core::TypedExprPtr& row,
                          const std::vector<std::vector<Variant>>& rows) {
    return setMembershipCall(
        BOOLEAN(), "in", {row, constantRows(row->type(), rows)});
  };
  const auto bigint = [](int64_t value) { return Variant(value); };
  const auto columnPair = rowOf("row_constructor(a, name)");
  const auto plainIn = inList(
      columnPair, {{bigint(1), Variant("x")}, {bigint(2), Variant("y")}});
  const auto groupedIn = inList(
      rowOf("row_constructor(a, substr(name, 1, 2))"),
      {{bigint(1), Variant("x")},
       {bigint(2), Variant("x")},
       {bigint(3), Variant("y")}});
  const auto rowConstant = std::make_shared<core::ConstantTypedExpr>(
      columnPair->type(),
      Variant::row(std::vector<Variant>{bigint(1), Variant("x")}));
  const auto rowEq =
      setMembershipCall(BOOLEAN(), "eq", {columnPair, rowConstant});
  const auto rowEqMirror =
      setMembershipCall(BOOLEAN(), "eq", {rowConstant, columnPair});
  for (const auto& expr : {plainIn, groupedIn, rowEq, rowEqMirror}) {
    SCOPED_TRACE(expr->toString());
    ASSERT_TRUE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
    EXPECT_EQ(reasonOf(expr), "<gpu>");
  }
  optimizedStartsWith(plainIn, "or(and(eq(");
  optimizedStartsWith(groupedIn, "or(and(eq(");
  EXPECT_NE(optimized(groupedIn)->toString().find("in("), std::string::npos)
      << optimized(groupedIn)->toString();
  optimizedStartsWith(rowEq, "and(eq(");
  optimizedStartsWith(rowEqMirror, "and(eq(");

  // Rewrite B, declined, each with its reason: a NULL field and a NULL row
  // (the CPU's indeterminate match), a DOUBLE field, a field that is not of
  // the constant row's type (no planner gives one), an empty list, a NULL
  // list and a ROW field.
  const auto nestedPair =
      rowOf("row_constructor(row_constructor(name, name), a)");
  const auto nestedRow =
      Variant::row(std::vector<Variant>{Variant("a"), Variant("b")});
  const auto nullRowList = std::make_shared<core::ConstantTypedExpr>(
      ARRAY(columnPair->type()),
      Variant::array(std::vector<Variant>{
          Variant::row(std::vector<Variant>{bigint(1), Variant("x")}),
          Variant::null(TypeKind::ROW)}));
  for (const auto& [expr, expectedReason] :
       std::vector<std::pair<core::TypedExprPtr, std::string>>{
           {inList(
                columnPair,
                {{bigint(1), Variant("x")},
                 {bigint(2), Variant::null(TypeKind::VARCHAR)}}),
            "set membership stays on the CPU: a constant row is NULL or "
            "holds a NULL field"},
           {setMembershipCall(BOOLEAN(), "in", {columnPair, nullRowList}),
            "set membership stays on the CPU: a constant row is NULL or "
            "holds a NULL field"},
           {inList(
                rowOf("row_constructor(cast(a as double), name)"),
                {{Variant(1.5), Variant("x")}}),
            "set membership stays on the CPU: field 1 of type DOUBLE is not "
            "an AST equality type"},
           {setMembershipCall(
                BOOLEAN(),
                "in",
                {columnPair,
                 constantRows(
                     ROW({VARCHAR(), VARCHAR()}),
                     {{Variant("1"), Variant("x")}})}),
            "set membership stays on the CPU: field 1 is not of the constant "
            "row's type"},
           {inList(columnPair, {}),
            "set membership stays on the CPU: the list is empty"},
           {setMembershipCall(
                BOOLEAN(),
                "in",
                {columnPair, nullConstant(ARRAY(columnPair->type()))}),
            "set membership stays on the CPU: the list is not a constant "
            "ARRAY(ROW) literal"},
           {inList(nestedPair, {{nestedRow, bigint(1)}}),
            "set membership stays on the CPU: field 1 of type ROW is not an "
            "AST equality type"},
           // Patch 129 (review): a VARBINARY field, declined the same way.
           {inList(
                setMembershipCall(
                    ROW({BIGINT(), VARBINARY()}),
                    "row_constructor",
                    {parse("a"), bytes}),
                {{bigint(1), Variant::binary("x")}}),
            "set membership stays on the CPU: field 2 of type VARBINARY is "
            "not an AST equality type"},
       }) {
    SCOPED_TRACE(expr->toString());
    ASSERT_FALSE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
    EXPECT_EQ(reasonOf(expr), expectedReason);
    expectUnchanged(expr);
  }

  // The switch: off, every admitted shape keeps its node, the reason names
  // the key, and the tree comes back as it was.
  {
    auto& config = CudfConfig::getInstance();
    const auto previous = config.setMembershipRewritesEnabled;
    SCOPE_EXIT {
      config.setMembershipRewritesEnabled = previous;
    };
    config.setMembershipRewritesEnabled = false;
    const std::string off =
        "set membership stays on the CPU: "
        "cudf.set_membership_rewrites_enabled=false";
    for (const auto& sql : overlapOnGpu) {
      SCOPED_TRACE(sql);
      ASSERT_FALSE(canExprRunOnGpu(parse(sql), queryCtx_.get(), pool_.get()));
      EXPECT_EQ(reason(sql), off);
      expectUnchanged(parse(sql));
    }
    for (const auto& expr : {plainIn, groupedIn, rowEq, rowEqMirror}) {
      SCOPED_TRACE(expr->toString());
      ASSERT_FALSE(canExprRunOnGpu(expr, queryCtx_.get(), pool_.get()));
      EXPECT_EQ(reasonOf(expr), off);
      expectUnchanged(expr);
    }
  }

  // The cap counts the terms after de-duplication (n x K* for arrays_overlap,
  // m* x k for the rows) and names both numbers when it declines.
  {
    auto& config = CudfConfig::getInstance();
    const auto previous = config.setMembershipRewriteMaxTerms;
    SCOPE_EXIT {
      config.setMembershipRewriteMaxTerms = previous;
    };
    config.setMembershipRewriteMaxTerms = 3;
    ASSERT_FALSE(
        canExprRunOnGpu(parse(twoElements), queryCtx_.get(), pool_.get()));
    EXPECT_EQ(
        reason(twoElements),
        "set membership stays on the CPU: 4 equality terms exceed "
        "cudf.set_membership_rewrite_max_terms=3");
    expectUnchanged(parse(twoElements));
    EXPECT_EQ(reason(threeConstants), "<gpu>");
    EXPECT_EQ(
        reasonOf(plainIn),
        "set membership stays on the CPU: 4 equality terms exceed "
        "cudf.set_membership_rewrite_max_terms=3");
    // The I3 shape's duplicate rows are one row of two terms.
    EXPECT_EQ(
        reasonOf(inList(
            columnPair,
            {{bigint(1), Variant("x")}, {bigint(1), Variant("x")}})),
        "<gpu>");
    config.setMembershipRewriteMaxTerms = 2;
    EXPECT_EQ(reason(duplicates), "<gpu>");
    EXPECT_EQ(
        reason(threeConstants),
        "set membership stays on the CPU: 3 equality terms exceed "
        "cudf.set_membership_rewrite_max_terms=2");
  }
}

// Patch 109b / Patch 128: try(e) runs on the GPU as e when every node of e is
// row-total, with the CASTs from VARCHAR under it as TRY_CASTs; a try over a
// node that may raise on a row (integer arithmetic (Patch 128: the nodes the
// interval analysis over their operands proves total run as they are), a cast
// under coalesce or if, a cast the GPU has no NULL-on-failure form for,
// from_base (Patch 128: under a null-handling node or with a non-constant
// radix; elsewhere it runs as try_from_base), from_unixtime over an argument
// the cuDF unit may not hold (Patch 128), the array element_at, date_parse
// with a format the GPU does not parse (Patch 121: the formats it parses run
// as try_date_parse), split with a limit that is not a positive constant, a
// nested try that stayed) stays on the CPU with a reason that names the
// node, as does every try with cudf.try_enabled=false.
TEST_F(CudfExpressionSelectionTest, tryShapes) {
  auto parse = [&](const std::string& sql) {
    return optimizeTypedExpr(sql, rowType_, queryCtx_.get(), execCtx_.get());
  };
  // The blocker text of the fallback log line "try() stays on the CPU,
  // <reason>: <expr>", or "<gpu>" when no try is left after the rewrite.
  const auto reason = [&](const std::string& sql) {
    return firstTryFallbackReason(parse(sql), queryCtx_.get(), pool_.get())
        .value_or("<gpu>");
  };
  for (const auto& sql :
       {"try(cast(name as double))",
        "try(cast(name as bigint) > a)",
        "try(a < 1 OR a > cast(name as bigint))",
        "try(a > 1 AND cast(name as bigint) > 0)",
        "try(a < b)",
        "try(cast(c as double) / cast(a as double))",
        "try(json_extract_scalar(name, '$.k'))",
        "try(cast(json_extract_scalar(name, '$.k') as double))",
        "try(lower(name) = 'x')",
        "try(substr(name, 1, 2))",
        "try(split(name, ','))",
        "try(split(name, ',', 2))",
        "try(hour(date))",
        "try(year(date) > 2020)",
        "try(try_cast(name as double))",
        "coalesce(try(cast(name as double)), 0.5)",
        "try(coalesce(a, b) < 3)",
        "try(if(a > 1, name, 'x'))",
        "try(date_parse(name, '%Y-%m-%d'))",
        "try(cast(name as date))",
        // Patch 128: from_unixtime over an argument bounded within every cuDF
        // unit (the INTEGER range, a mod interval, and the zoned form over a
        // mod interval within the packed range), integer arithmetic the
        // interval analysis proves total (the clamp of an unbounded dividend
        // over a divisor in [2, 6] included), and from_base as its lenient
        // twin try_from_base.
        "try(from_unixtime(cast(c as double)))",
        "try(from_unixtime(cast(a % 1000000000 as double)))",
        "try(cast(from_unixtime(cast(a % 1000000000 as double)) as date) > "
        "date)",
        "try(from_unixtime(cast(a % 1000000 as double), "
        "'America/Los_Angeles'))",
        "try(cast(c as bigint) + 1)",
        "try(cast(c as bigint) * cast(c as bigint))",
        "try(a % 24 + 1)",
        "try(a / (b % 3 + 4))",
        "try(cast(c as bigint) % -1)",
        "try(from_base(substr(name, 1, 7), 16) * 2 + 1261890688 + 873)",
        "try(from_base(name, 16))",
        "coalesce(try(from_base(name, 16)), -1)",
        // Patch 130: the hashing functions are row-total (kTotal), so a try
        // over the digest chain or the crc32 bucket is erased.
        "try(to_hex(md5(to_utf8(name))))",
        "try(crc32(to_utf8(coalesce(name, ''))) % 128)",
        // Patch 131: regexp_extract_all with constant arguments is row-total
        // (the Patch 121 regexp branch of kTotal), so the try over the
        // telemetry's cardinality(..) > 0 is erased; regexp_like with a
        // constant pattern was total already, the class hyphen included.
        "try(cardinality(regexp_extract_all(name, '(a)', 1)) > 0)",
        "try(regexp_like(name, '[a\\-z]'))"}) {
    SCOPED_TRACE(sql);
    EXPECT_EQ(reason(sql), "<gpu>");
    ASSERT_TRUE(canExprRunOnGpu(parse(sql), queryCtx_.get(), pool_.get()));
  }
  for (const auto& [sql, expectedReason] :
       std::vector<std::pair<std::string, std::string>>{
           {"try(a / b)",
            "divide over BIGINT may overflow or divide by zero on a row"},
           {"try(a + b)",
            "plus over BIGINT may overflow or divide by zero on a row"},
           {"try(coalesce(cast(name as double), 0.0))",
            "CAST from VARCHAR to DOUBLE may fail on a row"},
           {"try(if(a > 1, cast(name as double), 0.0))",
            "CAST from VARCHAR to DOUBLE may fail on a row"},
           {"try(cast(name as timestamp))",
            "CAST from VARCHAR to TIMESTAMP may fail on a row"},
           // Patch 128: try(from_base(name, 16)) runs on the GPU as
           // try_from_base (the list above).
           {"try(element_at(split(name, ','), 1))",
            "element_at over an array may raise on a row (index 0)"},
           {"try(date_parse(name, '%d_%m_%y'))",
            "date_parse with a format the GPU does not parse may raise on a "
            "row"},
           {"try(split(name, ',', 0))",
            "split with a limit that is not a positive constant may raise on "
            "a row"},
           {"try(split(name, ',', c))",
            "split with a limit that is not a positive constant may raise on "
            "a row"},
           {"try(try(a / b) > 0)",
            "nested try: divide over BIGINT may overflow or divide by zero on "
            "a row"},
           // Patch 128: the from_unixtime forms the rule keeps: an unbounded
           // argument in the default nanosecond unit (the kernel fails the
           // batch past the unit's range where the CPU's try gives the
           // clamped value), a zone the GPU does not resolve, and a zone over
           // an unbounded argument (pack() raises past 2^51 - 1 ms).
           {"try(from_unixtime(cast(a as double)))",
            "from_unixtime over an unbounded argument may fail the batch past "
            "the cuDF unit range"},
           {"try(from_unixtime(cast(a as double), name))",
            "from_unixtime with a zone the GPU does not resolve may raise on a "
            "row"},
           {"try(from_unixtime(cast(a as double), 'America/Los_Angeles'))",
            "from_unixtime with a zone may raise on a row"},
           // Patch 128: integer arithmetic the interval analysis cannot prove
           // total, the texts unchanged: an unbounded operand, the INTEGER
           // width, a divisor interval holding 0 (b % 3 lies in [-2, 2], and
           // [-4, 0] after - 2), the minimum divided by -1 (a divisor of
           // [-1, -1] excludes 0, the unbounded a holds INT64_MIN) or reduced
           // by it at the INTEGER width, and a from_base no substr bounds (no
           // substr, a non-constant or missing length, 16 hex digits past
           // int64).
           {"try(a * 2)",
            "multiply over BIGINT may overflow or divide by zero on a row"},
           {"try(c * c)",
            "multiply over INTEGER may overflow or divide by zero on a row"},
           // Patch 128 (review): the GPU has no integer negate or abs, so a
           // bounded operand does not admit them either.
           {"try(negate(a % 10))",
            "negate over BIGINT may overflow or divide by zero on a row"},
           {"try(abs(cast(c as bigint)))",
            "abs over BIGINT may overflow or divide by zero on a row"},
           {"try(negate(a))",
            "negate over BIGINT may overflow or divide by zero on a row"},
           {"try(abs(c))",
            "abs over INTEGER may overflow or divide by zero on a row"},
           {"try(a / (b % 3))",
            "divide over BIGINT may overflow or divide by zero on a row"},
           {"try(a / (b % 3 - 2))",
            "divide over BIGINT may overflow or divide by zero on a row"},
           {"try(a / -1)",
            "divide over BIGINT may overflow or divide by zero on a row"},
           {"try(c % cast(-1 as integer))",
            "mod over INTEGER may overflow or divide by zero on a row"},
           {"try(from_base(name, 16) + 1)",
            "plus over BIGINT may overflow or divide by zero on a row"},
           {"try(from_base(substr(name, 1, cast(c as bigint)), 16) + 1)",
            "plus over BIGINT may overflow or divide by zero on a row"},
           {"try(from_base(substr(name, 1), 16) + 1)",
            "plus over BIGINT may overflow or divide by zero on a row"},
           {"try(from_base(substr(name, 1, 16), 16) * 2)",
            "multiply over BIGINT may overflow or divide by zero on a row"},
           // Patch 128: the plain from_base under a null-handling node, where
           // the twin's NULL would take another value than the CPU's try, and
           // a radix the GPU does not take.
           {"try(coalesce(from_base(name, 16), 0))",
            "from_base may raise on a row"},
           {"try(if(a > 1, from_base(name, 16), 0))",
            "from_base may raise on a row"},
           {"try(from_base(name, 16) IS NULL)", "from_base may raise on a row"},
           {"try(from_base(name, a))",
            "from_base with a non-constant radix may raise on a row"}}) {
    SCOPED_TRACE(sql);
    ASSERT_FALSE(canExprRunOnGpu(parse(sql), queryCtx_.get(), pool_.get()));
    EXPECT_EQ(reason(sql), expectedReason);
  }
  // The rewrites, on the optimized trees (compared as trees, not text).
  const auto simplified = [&](const std::string& sql) {
    return cudf_velox::optimizeForCudf(
        parse(sql), queryCtx_.get(), pool_.get());
  };
  const auto expectSimplifiesTo = [&](const std::string& sql,
                                      const std::string& expectedSql) {
    SCOPED_TRACE(sql);
    const auto actual = simplified(sql);
    const auto expected = parse(expectedSql);
    EXPECT_TRUE(*actual == *expected)
        << actual->toString() << " vs " << expected->toString();
  };
  expectSimplifiesTo("try(cast(name as double))", "try_cast(name as double)");
  // Patch 121: the DATE target has a TRY_CAST too.
  expectSimplifiesTo("try(cast(name as date))", "try_cast(name as date)");
  expectSimplifiesTo(
      "try(a < 1 OR a > cast(name as bigint))",
      "a < 1 OR a > try_cast(name as bigint)");
  expectSimplifiesTo(
      "try(a > 1 AND cast(name as bigint) > 0)",
      "a > 1 AND try_cast(name as bigint) > 0");
  expectSimplifiesTo(
      "try(coalesce(cast(name as double), 0.0))",
      "try(coalesce(cast(name as double), 0.0))");
  expectSimplifiesTo("try(a / b)", "try(a / b)");
  expectSimplifiesTo("try(split(name, ',', 0))", "try(split(name, ',', 0))");
  // Patch 128: the arithmetic the intervals prove total loses its try (a
  // divisor in [2, 6] over an unbounded dividend takes the clamp path), the
  // unbounded form keeps it, and from_base under a try is its lenient twin
  // with no try left.
  expectSimplifiesTo("try(cast(c as bigint) + 1)", "cast(c as bigint) + 1");
  expectSimplifiesTo("try(a / (b % 3 + 4))", "a / (b % 3 + 4)");
  expectSimplifiesTo("try(a + b)", "try(a + b)");
  {
    const auto tree = simplified("try(from_base(name, 16))")->toString();
    EXPECT_NE(tree.find("try_from_base"), std::string::npos) << tree;
    EXPECT_EQ(tree.find("try("), std::string::npos) << tree;
  }
  // Patch 130: a try over the hashing functions is erased, the body kept.
  expectSimplifiesTo(
      "try(to_hex(md5(to_utf8(name))))", "to_hex(md5(to_utf8(name)))");
  expectSimplifiesTo(
      "try(crc32(to_utf8(coalesce(name, ''))) % 128)",
      "crc32(to_utf8(coalesce(name, ''))) % 128");
  // Patch 131: a try over regexp_extract_all or over a class-hyphen
  // regexp_like is erased, the body kept, with the two switches on and off
  // alike (kTotal is switch-blind); off, the body then stays on the CPU and
  // the fallback line names the switch (remainingFilterCpuReasonNamesThe-
  // Category).
  const std::string tryExtractAll =
      "try(cardinality(regexp_extract_all(name, '(a)', 1)) > 0)";
  const std::string extractAll =
      "cardinality(regexp_extract_all(name, '(a)', 1)) > 0";
  const std::string tryHyphen = "try(regexp_like(name, '[a\\-z]'))";
  const std::string hyphen = "regexp_like(name, '[a\\-z]')";
  expectSimplifiesTo(tryExtractAll, extractAll);
  expectSimplifiesTo(tryHyphen, hyphen);
  {
    auto& config = CudfConfig::getInstance();
    const auto previous = config.regexpExtractAllEnabled;
    SCOPE_EXIT {
      config.regexpExtractAllEnabled = previous;
    };
    config.regexpExtractAllEnabled = false;
    expectSimplifiesTo(tryExtractAll, extractAll);
    EXPECT_EQ(reason(tryExtractAll), "<gpu>");
    ASSERT_FALSE(
        canExprRunOnGpu(parse(tryExtractAll), queryCtx_.get(), pool_.get()));
  }
  {
    auto& config = CudfConfig::getInstance();
    const auto previous = config.regexClassEscapedHyphenEnabled;
    SCOPE_EXIT {
      config.regexClassEscapedHyphenEnabled = previous;
    };
    config.regexClassEscapedHyphenEnabled = false;
    expectSimplifiesTo(tryHyphen, hyphen);
    EXPECT_EQ(reason(tryHyphen), "<gpu>");
    ASSERT_FALSE(
        canExprRunOnGpu(parse(tryHyphen), queryCtx_.get(), pool_.get()));
  }

  // Patch 109b (review): coalesce(x, ARRAY[]) is array_or_empty(x) on the GPU
  // (Patch 98-arrays) and, like coalesce, settles a NULL row itself: the try
  // over it goes when its body is row-total, and no cast under it is lifted.
  // (Typed: the SQL parser gives ARRAY[] no type.)
  const auto strings = ARRAY(VARCHAR());
  auto splitName = std::make_shared<core::CallTypedExpr>(
      strings,
      std::vector<core::TypedExprPtr>{
          std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "name"),
          std::make_shared<core::ConstantTypedExpr>(VARCHAR(), Variant(","))},
      "split");
  auto splitOrEmpty = std::make_shared<core::CallTypedExpr>(
      strings,
      std::vector<core::TypedExprPtr>{
          splitName,
          std::make_shared<core::ConstantTypedExpr>(
              strings, Variant::array(std::vector<Variant>{}))},
      "coalesce");
  core::TypedExprPtr tryOfSplitOrEmpty = std::make_shared<core::CallTypedExpr>(
      strings, std::vector<core::TypedExprPtr>{splitOrEmpty}, "try");
  ASSERT_TRUE(canExprRunOnGpu(tryOfSplitOrEmpty, queryCtx_.get(), pool_.get()));
  EXPECT_FALSE(
      firstTryFallbackReason(tryOfSplitOrEmpty, queryCtx_.get(), pool_.get())
          .has_value());

  // Patch 128: in the millisecond unit no from_unixtime(DOUBLE) can fail the
  // batch, so the unbounded argument is row-total there and loses its try.
  {
    auto& config = CudfConfig::getInstance();
    const auto originalUnit = config.timestampUnit;
    SCOPE_EXIT {
      config.timestampUnit = originalUnit;
    };
    config.timestampUnit = cudf::type_id::TIMESTAMP_MILLISECONDS;
    const std::string unbounded = "try(from_unixtime(cast(a as double)))";
    EXPECT_TRUE(
        canExprRunOnGpu(parse(unbounded), queryCtx_.get(), pool_.get()));
    EXPECT_EQ(reason(unbounded), "<gpu>");
    expectSimplifiesTo(unbounded, "from_unixtime(cast(a as double))");
  }
  // Patch 128: cudf.integer_range_analysis_enabled=false keeps every integer
  // arithmetic node a blocker, the plus first in the walk; the from_base twin
  // and the from_unixtime bound, a fact about types, are not behind it.
  {
    auto& config = CudfConfig::getInstance();
    const auto previous = config.integerRangeAnalysisEnabled;
    SCOPE_EXIT {
      config.integerRangeAnalysisEnabled = previous;
    };
    config.integerRangeAnalysisEnabled = false;
    for (const auto* sql :
         {"try(cast(c as bigint) + 1)",
          "try(from_base(substr(name, 1, 7), 16) * 2 + 1)"}) {
      SCOPED_TRACE(sql);
      ASSERT_FALSE(canExprRunOnGpu(parse(sql), queryCtx_.get(), pool_.get()));
      EXPECT_EQ(
          reason(sql),
          "plus over BIGINT may overflow or divide by zero on a row");
    }
    EXPECT_EQ(reason("try(from_base(name, 16))"), "<gpu>");
    EXPECT_EQ(reason("try(from_unixtime(cast(c as double)))"), "<gpu>");
  }

  // The switch: off, every try stays as it is and on the CPU.
  auto& config = CudfConfig::getInstance();
  const auto previous = config.tryEnabled;
  SCOPE_EXIT {
    config.tryEnabled = previous;
  };
  config.tryEnabled = false;
  expectSimplifiesTo("try(cast(name as double))", "try(cast(name as double))");
  ASSERT_FALSE(canExprRunOnGpu(
      parse("try(cast(name as double))"), queryCtx_.get(), pool_.get()));
  EXPECT_EQ(reason("try(cast(name as double))"), "cudf.try_enabled=false");
}

// Patch 131: try_cast(x AS TIMESTAMP WITH TIME ZONE) is rewritten to the
// plain cast when x is the one-argument from_unixtime over a cast to DOUBLE
// of an integer expression whose interval lies within
// kTryCastRewriteMaxSeconds = 9,223,372,036 s (the year 2262): below that
// bound no check of the CPU's cast can fail in a UTC session (pack()'s
// 2^51 - 1 ms, toGMT()'s year range -32767..32767 and every cuDF unit's
// range), so TRY_CAST and CAST agree on every row and the Patch 39/60/69
// evaluators take the tree. The bound does not depend on the unit: the
// microsecond and millisecond units give the same verdicts. Kept as a
// try_cast, and on the CPU: a BIGINT column (no interval), a sum over one, an
// interval past the bound by its upper half, the year 33658 (past the
// calendar range, inside pack()'s) and a TIMESTAMP column. The zoned
// from_unixtime gives TIMESTAMP WITH TIME ZONE already, not this shape: its
// same-type cast is elided by the cast block, never turned into a plain cast
// by this rewrite. The switch keeps the bounded shape as parsed and refused.
TEST_F(CudfExpressionSelectionTest, tryCastToTimestampWithTimeZoneRewrite) {
  auto rowType = ROW({
      {"a", BIGINT()},
      {"name", VARCHAR()},
      {"ts", TIMESTAMP()},
  });
  auto parse = [&](const std::string& sql) {
    return optimizeTypedExpr(sql, rowType, queryCtx_.get(), execCtx_.get());
  };
  const auto simplified = [&](const std::string& sql) {
    return cudf_velox::optimizeForCudf(
        parse(sql), queryCtx_.get(), pool_.get());
  };
  // The optimized tree of 'sql' against the parsed 'expectedSql', as trees,
  // and the try flag of a cast root as 'tryCast'.
  const auto expectSimplifiesTo = [&](const std::string& sql,
                                      const std::string& expectedSql,
                                      bool tryCast) {
    SCOPED_TRACE(sql);
    const auto actual = simplified(sql);
    const auto expected = parse(expectedSql);
    EXPECT_TRUE(*actual == *expected)
        << actual->toString() << " vs " << expected->toString();
    ASSERT_TRUE(actual->isCastKind()) << actual->toString();
    EXPECT_EQ(
        actual->asUnchecked<core::CastTypedExpr>()->isTryCast(), tryCast);
  };
  const std::string zoned = " as timestamp with time zone)";
  const std::string telemetry =
      "from_unixtime(cast(1261890688 + 2 * from_base(substr(name, 1, 7), 16) "
      "+ 194 as double))";
  const std::string bounded = "try_cast(" + telemetry + zoned;
  const std::vector<std::string> kept{
      "try_cast(from_unixtime(cast(a as double))" + zoned,
      "try_cast(from_unixtime(cast(1261890688 + a as double))" + zoned,
      "try_cast(from_unixtime(cast(9223372036 + from_base(substr(name, 1, 7), "
      "16) as double))" + zoned,
      "try_cast(from_unixtime(cast(1000000000000 + from_base(substr(name, 1, "
      "7), 16) as double))" + zoned,
      "try_cast(ts" + zoned};
  const std::string zonedFromUnixtime =
      "try_cast(from_unixtime(cast(from_base(substr(name, 1, 7), 16) as "
      "double), 'UTC')" + zoned;
  const auto checkVerdicts = [&]() {
    expectSimplifiesTo(bounded, "cast(" + telemetry + zoned, false);
    for (const auto& sql : kept) {
      expectSimplifiesTo(sql, sql, true);
      EXPECT_FALSE(canExprRunOnGpu(parse(sql), queryCtx_.get(), pool_.get()));
    }
    const auto tree = simplified(zonedFromUnixtime);
    EXPECT_FALSE(
        tree->isCastKind() &&
        !tree->asUnchecked<core::CastTypedExpr>()->isTryCast())
        << tree->toString();
  };
  checkVerdicts();
  {
    auto& config = CudfConfig::getInstance();
    const auto originalUnit = config.timestampUnit;
    SCOPE_EXIT {
      config.timestampUnit = originalUnit;
    };
    for (const auto unit :
         {cudf::type_id::TIMESTAMP_MICROSECONDS,
          cudf::type_id::TIMESTAMP_MILLISECONDS}) {
      SCOPED_TRACE("unit=" + std::to_string(static_cast<int32_t>(unit)));
      config.timestampUnit = unit;
      checkVerdicts();
    }
  }
  // The telemetry's compares run on the GPU: the Patch 60 compare over the
  // rewritten cast, in the UTC session an unset zone reads as.
  for (const auto& sql :
       {bounded +
            " >= cast('2011-07-13 16:23:58 America/Los_Angeles' as timestamp "
            "with time zone)",
        bounded +
            " < cast('2011-08-04 16:23:58 America/Los_Angeles' as timestamp "
            "with time zone)"}) {
    SCOPED_TRACE(sql);
    ASSERT_TRUE(canExprRunOnGpu(parse(sql), queryCtx_.get(), pool_.get()));
  }
  // The switch: off, the bounded shape stays a try_cast and on the CPU.
  auto& config = CudfConfig::getInstance();
  const auto previous = config.tryCastToTimestampWithTimeZoneRewriteEnabled;
  SCOPE_EXIT {
    config.tryCastToTimestampWithTimeZoneRewriteEnabled = previous;
  };
  config.tryCastToTimestampWithTimeZoneRewriteEnabled = false;
  expectSimplifiesTo(bounded, bounded, true);
  ASSERT_FALSE(canExprRunOnGpu(parse(bounded), queryCtx_.get(), pool_.get()));
}

// Patch 121: date_parse and from_iso8601_timestamp under a try run on the GPU
// as their lenient twins try_date_parse and try_from_iso8601_timestamp, down
// the error-transparent nodes and through the casts the CPU cannot fail
// (TIMESTAMP to DATE, TIMESTAMP WITH TIME ZONE to DATE and TIMESTAMP); the
// round trip date_parse(date_format(x, f), f) under a try is the date_trunc
// it is without one. The plain names stay blockers under a null-handling node
// (coalesce, if, is_null), where the CPU's try gives NULL and the node would
// give another value over the twin's NULL; so do a format the GPU does not
// parse or print, json_parse, parse_datetime and the DOUBLE to BIGINT cast.
// A session whose zone is not UTC keeps both twins on the CPU, as it keeps
// their originals.
TEST_F(CudfExpressionSelectionTest, tryLenientTwins) {
  auto rowType = ROW({
      {"s", VARCHAR()},
      {"n", BIGINT()},
      {"d", DOUBLE()},
      {"ts", TIMESTAMP()},
      {"zoned", TIMESTAMP_WITH_TIME_ZONE()},
  });
  auto parse = [&](const std::string& sql) {
    return optimizeTypedExpr(sql, rowType, queryCtx_.get(), execCtx_.get());
  };
  const auto reason = [&](const std::string& sql) {
    return firstTryFallbackReason(parse(sql), queryCtx_.get(), pool_.get())
        .value_or("<gpu>");
  };
  const auto simplified = [&](const std::string& sql) {
    return cudf_velox::optimizeForCudf(
               parse(sql), queryCtx_.get(), pool_.get())
        ->toString();
  };
  // Patch 128: the telemetry's class-A body (G02536): from_base as
  // try_from_base, the arithmetic over it proven total by the interval of a
  // 7-character substr, from_unixtime over the bounded cast, down to
  // try_date_parse.
  const char* const classABody =
      "try(cast(date_parse(regexp_extract(trim(cast(cast(from_unixtime(cast("
      "1261890688 + 2 * from_base(substr(s, 1, 7), 16) + 873 as double)) as "
      "date) as varchar)), '^([0-9]{4}-[0-9]{1,2}-[0-9]{1,2})', 1), "
      "'%Y-%c-%d') as date))";
  for (const auto& sql :
       {"try(date_parse(s, '%Y-%c-%d'))",
        "try(cast(date_parse(s, '%Y-%c-%d') as date))",
        "try(cast(date_parse(regexp_extract(trim(s), "
        "'^([0-9]{4}-[0-9]{1,2}-[0-9]{1,2})', 1), '%Y-%c-%d') as date))",
        "coalesce(try(cast(date_parse(s, '%Y-%c-%d') as date)), "
        "cast('1970-01-01' as date))",
        "try(coalesce(try(date_parse(s, '%Y-%c-%d')), ts))",
        "try(date_parse(date_format(ts, '%m-%d-%Y'), '%m-%d-%Y'))",
        "try(from_iso8601_timestamp(s))",
        "try(cast(from_iso8601_timestamp(s) as date))",
        "try(cast(from_iso8601_timestamp(s) as timestamp))",
        "try(to_unixtime(from_iso8601_timestamp(s)))",
        "try(from_iso8601_timestamp(s) > zoned)",
        "try(from_iso8601_timestamp(s)) IS NULL",
        "coalesce(try(from_iso8601_timestamp(s)), zoned)",
        "try(cast(s as date))",
        "try(cast(trim(s) as date) > cast('2024-01-01' as date))",
        classABody}) { // Patch 128
    SCOPED_TRACE(sql);
    EXPECT_EQ(reason(sql), "<gpu>");
    ASSERT_TRUE(canExprRunOnGpu(parse(sql), queryCtx_.get(), pool_.get()));
  }
  // The rewritten trees: the twin in place of the call, no try left, and the
  // round trip a date_trunc.
  {
    const auto tree = simplified("try(date_parse(s, '%Y-%c-%d'))");
    EXPECT_NE(tree.find("try_date_parse"), std::string::npos) << tree;
    EXPECT_EQ(tree.find("try("), std::string::npos) << tree;
  }
  {
    const auto tree = simplified("try(from_iso8601_timestamp(s))");
    EXPECT_NE(tree.find("try_from_iso8601_timestamp"), std::string::npos)
        << tree;
    EXPECT_EQ(tree.find("try("), std::string::npos) << tree;
  }
  {
    const auto tree = simplified(
        "try(date_parse(date_format(ts, '%m-%d-%Y'), '%m-%d-%Y'))");
    EXPECT_NE(tree.find("date_trunc"), std::string::npos) << tree;
    EXPECT_EQ(tree.find("date_parse"), std::string::npos) << tree;
    EXPECT_EQ(tree.find("try("), std::string::npos) << tree;
  }
  // Patch 128: the class-A body: both twins in place of their calls and no
  // try left.
  {
    const auto tree = simplified(classABody);
    EXPECT_NE(tree.find("try_from_base"), std::string::npos) << tree;
    EXPECT_NE(tree.find("try_date_parse"), std::string::npos) << tree;
    EXPECT_EQ(tree.find("try("), std::string::npos) << tree;
  }
  for (const auto& [sql, expectedReason] :
       std::vector<std::pair<std::string, std::string>>{
           {"try(coalesce(from_iso8601_timestamp(s), zoned))",
            "from_iso8601_timestamp may raise on a row"},
           {"try(if(n > 1, from_iso8601_timestamp(s), zoned))",
            "from_iso8601_timestamp may raise on a row"},
           {"try(from_iso8601_timestamp(s) IS NULL)",
            "from_iso8601_timestamp may raise on a row"},
           {"try(coalesce(date_parse(s, '%Y-%c-%d'), ts))",
            "date_parse may raise on a row"},
           {"try(date_parse(s, '%d_%m_%y'))",
            "date_parse with a format the GPU does not parse may raise on a "
            "row"},
           {"try(date_parse(s, '%m%Y'))",
            "date_parse with a format the GPU does not parse may raise on a "
            "row"},
           {"coalesce(try(cast(to_unixtime(from_iso8601_timestamp(s)) * "
            "1000.0 as bigint)), -1)",
            "CAST from DOUBLE to BIGINT may fail on a row"},
           {"try(json_extract_scalar(json_parse(s), '$.a'))",
            "json_parse may raise on a row"},
           {"try(parse_datetime(s, 'yyyy-MM-dd'))",
            "parse_datetime may raise on a row"},
           {"try(cast(s as timestamp))",
            "CAST from VARCHAR to TIMESTAMP may fail on a row"},
           {"try(date_format(ts, '%W'))",
            "date_format with a format the GPU does not print may raise on a "
            "row"}}) {
    SCOPED_TRACE(sql);
    ASSERT_FALSE(canExprRunOnGpu(parse(sql), queryCtx_.get(), pool_.get()));
    EXPECT_EQ(reason(sql), expectedReason);
  }
  // The session gate: the twins read the session zone as their originals do.
  const auto kolkata = core::QueryCtx::create(
      nullptr,
      core::QueryConfig(
          {{core::QueryConfig::kSessionTimezone, "Asia/Kolkata"}}));
  for (const auto* sql :
       {"try(date_parse(s, '%Y-%c-%d'))", "try(from_iso8601_timestamp(s))"}) {
    SCOPED_TRACE(sql);
    EXPECT_FALSE(canExprRunOnGpu(parse(sql), kolkata.get(), pool_.get()));
  }
  // In a wider unit the round trip under a try keeps the twin: the CPU's try
  // gives NULL for the five-digit year date_format prints past 9999.
  {
    auto& config = CudfConfig::getInstance();
    const auto originalUnit = config.timestampUnit;
    SCOPE_EXIT {
      config.timestampUnit = originalUnit;
    };
    config.timestampUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
    const std::string roundTrip =
        "try(date_parse(date_format(ts, '%Y-%m-%d'), '%Y-%m-%d'))";
    const auto tree = simplified(roundTrip);
    EXPECT_NE(tree.find("try_date_parse"), std::string::npos) << tree;
    EXPECT_EQ(tree.find("date_trunc"), std::string::npos) << tree;
    EXPECT_TRUE(canExprRunOnGpu(parse(roundTrip), queryCtx_.get(), pool_.get()));
    EXPECT_EQ(reason(roundTrip), "<gpu>");
  }
}

// Patch 121: from_iso8601_timestamp over a column runs on the GPU with the
// consumers of its TIMESTAMP WITH TIME ZONE; a literal folds on the CPU and
// one the CPU rejects stays there; a session whose zone is not UTC keeps the
// function on the CPU (a string without a zone is keyed with the session
// zone); strict, it counts as a failing cast beside another argument.
TEST_F(CudfExpressionSelectionTest, fromIso8601Timestamp) {
  auto rowType = ROW({
      {"s", VARCHAR()},
      {"zoned", TIMESTAMP_WITH_TIME_ZONE()},
  });
  const auto runsOnGpu = [&](const std::string& sql, core::QueryCtx* queryCtx) {
    return canExprRunOnGpu(
        parseAndInferTypedExpr(sql, rowType, execCtx_.get()),
        queryCtx,
        pool_.get());
  };
  for (const auto* sql :
       {"from_iso8601_timestamp(s)",
        "cast(from_iso8601_timestamp(s) as date)",
        "cast(from_iso8601_timestamp(s) as timestamp)",
        "to_unixtime(from_iso8601_timestamp(s))",
        "date_diff('hour', from_iso8601_timestamp(s), zoned)",
        "from_iso8601_timestamp(s) >= from_iso8601_timestamp('2024-01-01')",
        "coalesce(from_iso8601_timestamp(s), zoned)",
        "from_iso8601_timestamp(s) IS NULL"}) {
    SCOPED_TRACE(sql);
    EXPECT_TRUE(runsOnGpu(sql, queryCtx_.get()));
  }
  EXPECT_TRUE(cudf_velox::optimizeForCudf(
                  parseAndInferTypedExpr(
                      "from_iso8601_timestamp('2024-01-01')",
                      rowType,
                      execCtx_.get()),
                  queryCtx_.get(),
                  pool_.get())
                  ->isConstantKind());
  EXPECT_FALSE(runsOnGpu("from_iso8601_timestamp('bad')", queryCtx_.get()));

  const auto kolkata = core::QueryCtx::create(
      nullptr,
      core::QueryConfig(
          {{core::QueryConfig::kSessionTimezone, "Asia/Kolkata"}}));
  EXPECT_FALSE(runsOnGpu("from_iso8601_timestamp(s)", kolkata.get()));
  EXPECT_FALSE(
      runsOnGpu("cast(from_iso8601_timestamp(s) as date)", kolkata.get()));
  const auto utc = core::QueryCtx::create(
      nullptr,
      core::QueryConfig({{core::QueryConfig::kSessionTimezone, "UTC"}}));
  EXPECT_TRUE(runsOnGpu("from_iso8601_timestamp(s)", utc.get()));

  auto& config = CudfConfig::getInstance();
  const auto previous = config.iso8601LenientEnabled;
  SCOPE_EXIT {
    config.iso8601LenientEnabled = previous;
  };
  config.iso8601LenientEnabled = false;
  EXPECT_TRUE(runsOnGpu("from_iso8601_timestamp(s)", queryCtx_.get()));
  EXPECT_FALSE(
      runsOnGpu("coalesce(from_iso8601_timestamp(s), zoned)", queryCtx_.get()));
  // Under a try the twin is lenient whatever the switch.
  EXPECT_TRUE(runsOnGpu("try(from_iso8601_timestamp(s))", queryCtx_.get()));
  EXPECT_TRUE(runsOnGpu(
      "coalesce(try(from_iso8601_timestamp(s)), zoned)", queryCtx_.get()));
}

// Patch 124: the optimized tree of a multi-branch searched CASE over row-total
// conditions is one first_match_case call with the CASE's conditions and
// branches as its inputs, in order (compared as trees: toString() prints a
// field as ROW["name"]), for constant THENs, a column THEN, an ELSE
// expression and no ELSE; a one-branch CASE stays if, a constant-keyed simple
// CASE keeps its lookup_case (Patch 123 runs first) and the guard form of an
// expression ELSE is left alone (three inputs).
TEST_F(CudfExpressionSelectionTest, firstMatchCaseRewriteShape) {
  const auto parse = [&](const std::string& sql) {
    return parseAndInferTypedExpr(sql, rowType_, execCtx_.get());
  };
  const auto optimize = [&](const std::string& sql) {
    return cudf_velox::optimizeForCudf(
        parse(sql), queryCtx_.get(), pool_.get());
  };
  const auto callName = [](const core::TypedExprPtr& expr) -> std::string {
    return expr->isCallKind()
        ? expr->asUnchecked<core::CallTypedExpr>()->name()
        : expr->toString();
  };
  const auto& prefix = CudfConfig::getInstance().functionNamePrefix;
  const auto firstMatch = [&](std::vector<core::TypedExprPtr> inputs,
                              const TypePtr& type) -> core::TypedExprPtr {
    return std::make_shared<core::CallTypedExpr>(
        type, std::move(inputs), prefix + "first_match_case");
  };
  const auto expectOptimizesTo = [&](const std::string& sql,
                                     const core::TypedExprPtr& expected) {
    SCOPED_TRACE(sql);
    const auto optimized = optimize(sql);
    EXPECT_TRUE(*optimized == *expected)
        << optimized->toString() << " vs " << expected->toString();
    EXPECT_TRUE(canExprRunOnGpu(parse(sql), queryCtx_.get(), pool_.get()));
  };
  const std::string branches =
      "WHEN regexp_like(name, 'a') THEN 1 "
      "WHEN regexp_like(lower(name), 'b') THEN 2 "
      "WHEN regexp_like(name, 'c') AND regexp_like(name, 'd') THEN 3 "
      "WHEN regexp_like(name, 'e') THEN 4";
  const std::vector<core::TypedExprPtr> pairs{
      parse("regexp_like(name, 'a')"),
      parse("1"),
      parse("regexp_like(lower(name), 'b')"),
      parse("2"),
      parse("regexp_like(name, 'c') AND regexp_like(name, 'd')"),
      parse("3"),
      parse("regexp_like(name, 'e')"),
      parse("4"),
  };
  const auto withElse = [&](const core::TypedExprPtr& elseExpr) {
    auto inputs = pairs;
    inputs.push_back(elseExpr);
    return inputs;
  };
  expectOptimizesTo(
      "CASE " + branches + " ELSE 0 END",
      firstMatch(withElse(parse("0")), BIGINT()));
  expectOptimizesTo("CASE " + branches + " END", firstMatch(pairs, BIGINT()));
  expectOptimizesTo(
      "CASE " + branches + " ELSE length(name) END",
      firstMatch(withElse(parse("length(name)")), BIGINT()));
  // An ELSE that may raise on a row (BIGINT plus) keeps the nested switches.
  EXPECT_EQ(
      callName(optimize("CASE " + branches + " ELSE a + b END")), "switch");
  // Patch 128: an ELSE the interval analysis proves total (a BIGINT plus over
  // the INTEGER range) is admitted.
  expectOptimizesTo(
      "CASE " + branches + " ELSE cast(c as bigint) + 1 END",
      firstMatch(withElse(parse("cast(c as bigint) + 1")), BIGINT()));
  expectOptimizesTo(
      "CASE WHEN regexp_like(name, 'a') THEN trim(name) "
      "WHEN regexp_like(lower(name), 'b') THEN 'B' ELSE name END",
      firstMatch(
          {parse("regexp_like(name, 'a')"),
           parse("trim(name)"),
           parse("regexp_like(lower(name), 'b')"),
           parse("'B'"),
           parse("name")},
          VARCHAR()));
  EXPECT_EQ(
      callName(optimize("CASE WHEN regexp_like(name, 'a') THEN 1 ELSE 0 END")),
      "if");
  EXPECT_EQ(
      callName(optimize("CASE name WHEN 'a' THEN 1 WHEN 'b' THEN 2 END")),
      prefix + "lookup_case");
  const auto guard =
      optimize("CASE name WHEN 'a' THEN 1 WHEN 'b' THEN 2 ELSE a + b END");
  EXPECT_EQ(callName(guard), "switch");
  ASSERT_EQ(guard->inputs().size(), 3u) << guard->toString();
  EXPECT_EQ(callName(guard->inputs()[1]), prefix + "lookup_case");
}

// Patch 124: a CASE with a node that may raise on a row keeps the nested
// switches: a CAST from VARCHAR in a THEN, a date_parse or strict
// from_iso8601_timestamp condition, the array element_at and an integer
// divide in a THEN; with cudf.first_match_case_enabled=false a total chain
// keeps them too.
TEST_F(
    CudfExpressionSelectionTest,
    firstMatchCaseKeepsNestedSwitchForRaisingNodes) {
  const auto optimizedText = [&](const std::string& sql) {
    return cudf_velox::optimizeForCudf(
               parseAndInferTypedExpr(sql, rowType_, execCtx_.get()),
               queryCtx_.get(),
               pool_.get())
        ->toString();
  };
  for (const auto* sql :
       {"CASE WHEN regexp_like(name, 'a') THEN cast(name AS BIGINT) "
        "WHEN regexp_like(name, 'b') THEN 2 ELSE 0 END",
        "CASE WHEN date_parse(name, '%d_%m_%y') IS NOT NULL THEN 1 "
        "WHEN regexp_like(name, 'b') THEN 2 ELSE 0 END",
        "CASE WHEN date_parse(name, '%Y-%m-%d') IS NOT NULL THEN 1 "
        "WHEN regexp_like(name, 'b') THEN 2 ELSE 0 END",
        "CASE WHEN from_iso8601_timestamp(name) IS NOT NULL THEN 1 "
        "WHEN regexp_like(name, 'b') THEN 2 ELSE 0 END",
        "CASE WHEN regexp_like(name, 'a') THEN element_at(split(name, ','), 1) "
        "WHEN regexp_like(name, 'b') THEN 'x' ELSE 'y' END",
        "CASE WHEN regexp_like(name, 'a') THEN a / b "
        "WHEN regexp_like(name, 'b') THEN 2 ELSE 0 END"}) {
    SCOPED_TRACE(sql);
    const auto text = optimizedText(sql);
    EXPECT_EQ(text.rfind("switch(", 0), 0u) << text;
    EXPECT_EQ(text.find("first_match_case"), std::string::npos) << text;
  }
  const std::string total =
      "CASE WHEN regexp_like(name, 'a') THEN 1 WHEN regexp_like(name, 'b') "
      "THEN 2 ELSE 0 END";
  EXPECT_NE(optimizedText(total).find("first_match_case"), std::string::npos);
  auto& config = CudfConfig::getInstance();
  const auto original = config.firstMatchCaseEnabled;
  SCOPE_EXIT {
    config.firstMatchCaseEnabled = original;
  };
  config.firstMatchCaseEnabled = false;
  const auto text = optimizedText(total);
  EXPECT_EQ(text.rfind("switch(", 0), 0u) << text;
  EXPECT_EQ(text.find("first_match_case"), std::string::npos) << text;
}

// Patch 124: first_match_case, lookup_case and lookup_case_self are row-total
// (a try over a total CASE runs on the GPU as its body) and settle a NULL
// argument themselves, so the try rewrite does not lift a CAST under them: a
// try over a CASE with a CAST from VARCHAR in a THEN, or over a constant-keyed
// CASE whose subject is such a CAST, names the cast as its blocker and stays
// on the CPU, where the CPU's try gives NULL on a failing row (a lookup over a
// TRY_CAST would give the ELSE).
TEST_F(CudfExpressionSelectionTest, firstMatchCaseIsRowTotalUnderTry) {
  const auto reason = [&](const std::string& sql) {
    return firstTryFallbackReason(
               optimizeTypedExpr(
                   sql, rowType_, queryCtx_.get(), execCtx_.get()),
               queryCtx_.get(),
               pool_.get())
        .value_or("<gpu>");
  };
  const auto runsOnGpu = [&](const std::string& sql) {
    return canExprRunOnGpu(
        optimizeTypedExpr(sql, rowType_, queryCtx_.get(), execCtx_.get()),
        queryCtx_.get(),
        pool_.get());
  };
  for (const auto* sql :
       {"try(CASE WHEN regexp_like(lower(name), 'a') THEN 1 "
        "WHEN regexp_like(name, 'b') THEN 2 ELSE 3 END > 1)",
        "try(CASE WHEN regexp_like(name, 'a') THEN trim(name) "
        "WHEN regexp_like(name, 'b') THEN 'B' ELSE name END)",
        "try(CASE name WHEN 'a' THEN 1 WHEN 'b' THEN 2 ELSE 0 END)",
        "try(CASE name WHEN 'a' THEN 'A' WHEN 'b' THEN 'B' ELSE name END)"}) {
    SCOPED_TRACE(sql);
    EXPECT_TRUE(runsOnGpu(sql));
    EXPECT_EQ(reason(sql), "<gpu>");
  }
  for (const auto* sql :
       {"try(CASE WHEN regexp_like(name, 'a') THEN cast(name AS BIGINT) "
        "WHEN regexp_like(name, 'b') THEN 2 ELSE 3 END)",
        "try(CASE cast(name AS BIGINT) WHEN 1 THEN 'a' WHEN 2 THEN 'b' "
        "ELSE 'z' END)",
        "try(CASE cast(name AS BIGINT) WHEN 1 THEN 'a' WHEN 2 THEN 'b' "
        "ELSE name END)"}) {
    SCOPED_TRACE(sql);
    EXPECT_FALSE(runsOnGpu(sql));
    EXPECT_EQ(reason(sql), "CAST from VARCHAR to BIGINT may fail on a row");
  }
}

// Patch 124: the first_match_case call is taken by FirstMatchCaseExpression
// alone (neither the function evaluator nor the AST claims it), and without
// the registration the rewrite leaves the nested switches in place rather
// than emit a name nothing evaluates.
TEST_F(CudfExpressionSelectionTest, firstMatchCaseEvaluatorSelection) {
  const std::string sql =
      "CASE WHEN regexp_like(lower(name), 'a') THEN 1 "
      "WHEN regexp_like(name, 'b') AND regexp_like(name, 'c') THEN 2 "
      "WHEN length(name) > 3 THEN 3 ELSE 0 END";
  const auto optimize = [&]() {
    return cudf_velox::optimizeForCudf(
        parseAndInferTypedExpr(sql, rowType_, execCtx_.get()),
        queryCtx_.get(),
        pool_.get());
  };
  const auto optimized = optimize();
  ASSERT_TRUE(optimized->isCallKind()) << optimized->toString();
  EXPECT_EQ(
      optimized->asUnchecked<core::CallTypedExpr>()->name(),
      CudfConfig::getInstance().functionNamePrefix + "first_match_case");
  EXPECT_FALSE(FunctionExpression::canEvaluate(optimized));
  EXPECT_FALSE(ASTExpression::canEvaluate(optimized));
  EXPECT_TRUE(prestosql::FirstMatchCaseExpression::canEvaluate(optimized));
  auto cudfExpr = createCudfExpression(
      optimized, rowType_, pool_.get(), queryCtx_->queryConfig());
  auto* firstMatch =
      dynamic_cast<prestosql::FirstMatchCaseExpression*>(cudfExpr.get());
  ASSERT_NE(firstMatch, nullptr);
  EXPECT_EQ(firstMatch->numBranches(), 3);
  EXPECT_EQ(firstMatch->numTerms(), 4);
  EXPECT_EQ(firstMatch->numColumnBranches(), 0);

  auto& registry = getCudfExpressionEvaluatorRegistry();
  const auto entry = registry.find(prestosql::kFirstMatchCaseName);
  ASSERT_NE(entry, registry.end());
  const auto saved = entry->second;
  registry.erase(entry);
  SCOPE_EXIT {
    registry[prestosql::kFirstMatchCaseName] = saved;
  };
  const auto unregistered = optimize();
  ASSERT_TRUE(unregistered->isCallKind()) << unregistered->toString();
  EXPECT_EQ(
      unregistered->asUnchecked<core::CallTypedExpr>()->name(), "switch");
  EXPECT_EQ(
      unregistered->toString().find("first_match_case"), std::string::npos);
}

// Patch 126: remainingFilterCpuReason() names why canFilterRunOnGpu() keeps a
// filter on the CPU, the category first, and agrees with it on every case (the
// cuDF Hive connector's remaining-filter check and the FilterProject adapter
// share the rule).
TEST_F(CudfExpressionSelectionTest, remainingFilterCpuReasonNamesTheCategory) {
  auto rowType = ROW({
      {"c0", VARCHAR()},
      {"c1", VARCHAR()},
      {"c2", BIGINT()},
      {"ts", TIMESTAMP()},
  });
  // The category of 'sql' under 'queryCtx', or "<gpu>".
  const auto reason = [&](const std::string& sql, core::QueryCtx* queryCtx) {
    const auto filter = parseAndInferTypedExpr(sql, rowType, execCtx_.get());
    const auto optimized =
        cudf_velox::optimizeForCudf(filter, queryCtx, pool_.get());
    const auto result = remainingFilterCpuReason(optimized, queryCtx);
    EXPECT_EQ(canFilterRunOnGpu(filter, queryCtx, pool_.get()), !result)
        << sql;
    return result.value_or("<gpu>");
  };
  // Starts-with, for the categories that end in an expression.
  const auto startsWith = [](const std::string& text,
                             const std::string& prefix) {
    return text.rfind(prefix, 0) == 0;
  };

  // The G13747 shape and the casts from VARCHAR Patch 42 refused by text.
  EXPECT_EQ(
      reason(
          "try_cast(substr(cast(from_unixtime(cast(1261890688 + 2 * "
          "from_base(substr(c0, 1, 7), 16) + 194 as double)) as varchar), 1, "
          "10) as date) between date '2026-10-01' and date '2026-10-29'",
          queryCtx_.get()),
      "<gpu>");
  // Patch 128: the class-A try (G02536) runs on the GPU as its body: from_base
  // as try_from_base, the arithmetic over it proven total by its interval,
  // from_unixtime over the bounded cast; with the interval analysis off the
  // plus is the first blocker in the walk, and with the try off the switch is
  // named.
  const std::string classATry =
      "try(cast(date_parse(regexp_extract(trim(cast(cast(from_unixtime(cast("
      "1261890688 + 2 * from_base(substr(c0, 1, 7), 16) + 873 as double)) as "
      "date) as varchar)), '^([0-9]{4}-[0-9]{1,2}-[0-9]{1,2})', 1), "
      "'%Y-%c-%d') as date)) between date '2026-09-30' and date '2026-10-14'";
  EXPECT_EQ(reason(classATry, queryCtx_.get()), "<gpu>");
  {
    auto& config = CudfConfig::getInstance();
    const auto previous = config.integerRangeAnalysisEnabled;
    SCOPE_EXIT {
      config.integerRangeAnalysisEnabled = previous;
    };
    config.integerRangeAnalysisEnabled = false;
    EXPECT_EQ(
        reason(classATry, queryCtx_.get()),
        "try() stays on the CPU: plus over BIGINT may overflow or divide by "
        "zero on a row");
  }
  {
    auto& config = CudfConfig::getInstance();
    const auto previous = config.tryEnabled;
    SCOPE_EXIT {
      config.tryEnabled = previous;
    };
    config.tryEnabled = false;
    EXPECT_EQ(
        reason(classATry, queryCtx_.get()),
        "try() stays on the CPU: cudf.try_enabled=false");
  }
  EXPECT_EQ(reason("try_cast(c0 as double) > 1.0", queryCtx_.get()), "<gpu>");
  EXPECT_EQ(
      reason("cast(c0 as double) > 1.0 and c2 > 1", queryCtx_.get()), "<gpu>");
  EXPECT_EQ(
      reason("cast(ts as varchar) like '2026-%'", queryCtx_.get()), "<gpu>");

  // The cast settings.
  const auto legacyCast = core::QueryCtx::create(
      nullptr,
      core::QueryConfig({{core::QueryConfig::kLegacyCast, "true"}}));
  EXPECT_EQ(
      reason("try_cast(c0 as double) > 1.0", legacyCast.get()),
      "legacy_cast is on");
  EXPECT_EQ(
      reason("cast(ts as varchar) like '2026-%'", legacyCast.get()),
      "legacy_cast is on");
  const auto lenient = core::QueryCtx::create(
      nullptr,
      core::QueryConfig(
          {{core::QueryConfig::kCastStringToFloatingPointLenientInfNan,
            "true"}}));
  {
    auto& config = CudfConfig::getInstance();
    const auto previous = config.varcharCastLenientInfNanEnabled;
    SCOPE_EXIT {
      config.varcharCastLenientInfNanEnabled = previous;
    };
    config.varcharCastLenientInfNanEnabled = false;
    EXPECT_EQ(
        reason("try_cast(c0 as double) > 1.0", lenient.get()),
        "cast_string_to_floating_point_lenient_inf_nan is on and "
        "cudf.varchar_cast_lenient_inf_nan_enabled is off");
    config.varcharCastLenientInfNanEnabled = true;
    EXPECT_EQ(reason("try_cast(c0 as double) > 1.0", lenient.get()), "<gpu>");
  }

  // The session zone.
  const auto losAngeles = core::QueryCtx::create(
      nullptr,
      core::QueryConfig(
          {{core::QueryConfig::kAdjustTimestampToTimezone, "true"},
           {core::QueryConfig::kSessionTimezone, "America/Los_Angeles"}}));
  EXPECT_EQ(
      reason("cast(ts as varchar) like '2026-%'", losAngeles.get()),
      "cast(TIMESTAMP AS VARCHAR) under adjust_timestamp_to_session_timezone "
      "with session zone America/Los_Angeles");
  EXPECT_EQ(
      reason("date_trunc('day', ts) = ts", losAngeles.get()),
      "date_trunc(timestamp) under adjust_timestamp_to_session_timezone");
  // The CPU reads the day of a TIMESTAMP in the session zone under the
  // adjustment, the GPU in UTC.
  EXPECT_EQ(
      reason("cast(ts as date) >= date '2018-02-28'", losAngeles.get()),
      "cast between TIMESTAMP and DATE under "
      "adjust_timestamp_to_session_timezone with session zone "
      "America/Los_Angeles");
  EXPECT_EQ(
      reason("cast(ts as date) >= date '2018-02-28'", queryCtx_.get()),
      "<gpu>");
  EXPECT_EQ(
      reason("date_parse(c0, '%Y-%m-%d') > ts", losAngeles.get()),
      "date_parse reads its text in the session time zone, which the GPU does "
      "not: America/Los_Angeles");

  // The nodes no evaluator takes, a try that stays, and a CAST from VARCHAR
  // beside another argument of one call, named with its conjunct.
  // The first node without an evaluator is the call itself under a comparison
  // the AST takes; a comparison the AST refuses names the comparison.
  const auto noEvaluatorFor = [&](const std::string& sql,
                                  const std::string& call) {
    const auto text = reason(sql, queryCtx_.get());
    return startsWith(text, "no cuDF evaluator for ") &&
        text.find(call) != std::string::npos;
  };
  EXPECT_TRUE(noEvaluatorFor(
      "levenshtein_distance(c0, 'x') < 2", "levenshtein_distance("));
  EXPECT_TRUE(noEvaluatorFor("strpos(c0, 'a', 2) > 0", "strpos("));
  EXPECT_TRUE(startsWith(
      reason("try(c2 + 1) > 2", queryCtx_.get()), "try() stays on the CPU: "));
  EXPECT_TRUE(startsWith(
      reason(
          "cast(c0 as double) > cast(c1 as double) and c2 > 1",
          queryCtx_.get()),
      "CAST from VARCHAR beside another argument in conjunct 1 of 2: "));
  EXPECT_TRUE(startsWith(
      reason("cast(c0 as double) > cast(c1 as double)", queryCtx_.get()),
      "CAST from VARCHAR beside another argument: "));

  // Patch 129: the set-membership shapes run on the GPU as the AST's
  // equalities, alone, as a conjunct and inside an OR conjunct (the G15268
  // position, one conjunct); a declined shape names its cause as the
  // category, one clause without a colon; a left side that is no constructor
  // keeps today's text.
  const std::string overlap = "arrays_overlap(ARRAY[c0, c1], ARRAY['x', 'y'])";
  const std::string orConjunct =
      "arrays_overlap(ARRAY[c0], ARRAY['x']) or c2 > 1";
  EXPECT_EQ(reason(overlap, queryCtx_.get()), "<gpu>");
  EXPECT_EQ(reason(overlap + " and c2 > 1", queryCtx_.get()), "<gpu>");
  EXPECT_EQ(reason(orConjunct, queryCtx_.get()), "<gpu>");
  {
    auto& config = CudfConfig::getInstance();
    const auto previous = config.setMembershipRewritesEnabled;
    SCOPE_EXIT {
      config.setMembershipRewritesEnabled = previous;
    };
    config.setMembershipRewritesEnabled = false;
    EXPECT_EQ(
        reason(overlap, queryCtx_.get()),
        "set membership stays on the CPU: "
        "cudf.set_membership_rewrites_enabled=false");
    EXPECT_EQ(
        reason(overlap + " and c2 > 1", queryCtx_.get()),
        "set membership stays on the CPU: "
        "cudf.set_membership_rewrites_enabled=false");
  }
  EXPECT_EQ(
      reason(
          "arrays_overlap(ARRAY[c0], ARRAY['x', cast(null as varchar)])",
          queryCtx_.get()),
      "set membership stays on the CPU: constant array has a NULL element");
  {
    auto& config = CudfConfig::getInstance();
    const auto previous = config.setMembershipRewriteMaxTerms;
    SCOPE_EXIT {
      config.setMembershipRewriteMaxTerms = previous;
    };
    config.setMembershipRewriteMaxTerms = 1;
    EXPECT_EQ(
        reason(overlap, queryCtx_.get()),
        "set membership stays on the CPU: 4 equality terms exceed "
        "cudf.set_membership_rewrite_max_terms=1");
  }
  EXPECT_TRUE(noEvaluatorFor(
      "arrays_overlap(split(c0, ',', 10), ARRAY['x'])", "arrays_overlap("));
  // The four trees the parser cannot spell (an ARRAY literal or an IN list
  // takes constants and casts of constants only, and a NULL array literal has
  // no element type), judged by the lambda's own two steps: a NULL constant
  // array, a NULL list, a ROW element and a ROW field, the kind rendered by
  // kindName() so that no colon enters the category.
  const auto reasonOf = [&](const core::TypedExprPtr& filter) {
    const auto optimized =
        cudf_velox::optimizeForCudf(filter, queryCtx_.get(), pool_.get());
    const auto result = remainingFilterCpuReason(optimized, queryCtx_.get());
    EXPECT_EQ(canFilterRunOnGpu(filter, queryCtx_.get(), pool_.get()), !result)
        << filter->toString();
    return result.value_or("<gpu>");
  };
  const auto c0 = std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0");
  const auto pair = parseAndInferTypedExpr(
      "row_constructor(c0, c1)", rowType, execCtx_.get());
  const auto nested = parseAndInferTypedExpr(
      "row_constructor(row_constructor(c0, c1), c2)",
      rowType,
      execCtx_.get());
  const auto nestedRow =
      Variant::row(std::vector<Variant>{Variant("a"), Variant("b")});
  EXPECT_EQ(
      reasonOf(setMembershipCall(
          BOOLEAN(),
          "arrays_overlap",
          {setMembershipCall(ARRAY(VARCHAR()), "array_constructor", {c0}),
           nullConstant(ARRAY(VARCHAR()))})),
      "set membership stays on the CPU: constant array is NULL");
  EXPECT_EQ(
      reasonOf(setMembershipCall(
          BOOLEAN(), "in", {pair, nullConstant(ARRAY(pair->type()))})),
      "set membership stays on the CPU: the list is not a constant ARRAY(ROW) "
      "literal");
  EXPECT_EQ(
      reasonOf(setMembershipCall(
          BOOLEAN(),
          "arrays_overlap",
          {setMembershipCall(ARRAY(pair->type()), "array_constructor", {pair}),
           constantRows(pair->type(), {{Variant("a"), Variant("b")}})})),
      "set membership stays on the CPU: element type ROW is not an AST "
      "equality type");
  EXPECT_EQ(
      reasonOf(setMembershipCall(
          BOOLEAN(),
          "in",
          {nested,
           constantRows(
               nested->type(),
               {{nestedRow, Variant(static_cast<int64_t>(1))}})})),
      "set membership stays on the CPU: field 1 of type ROW is not an AST "
      "equality type");

  // Patch 130: the hashing chains run on the GPU: the class S compare against
  // a constant and the class C bucket as a conjunct. Under
  // cudf.hashing_functions_enabled=false the switch is the category, named
  // only for a shape the switch alone keeps. A function outside Patch 130
  // keeps today's text on both arms: xxhash64 (no GPU form), length over a
  // VARBINARY (the byte-counting length(varbinary) has no GPU form; the GPU
  // length binds bigint(varchar) only), and to_hex over from_base64, where
  // the ON arm claims the to_hex node and the walk refuses its child, while
  // the OFF arm names the parent, since its argument is a node no evaluator
  // claims.
  const std::string digestCompare = "to_hex(md5(to_utf8(c0))) = 'AB'";
  const std::string crc32Bucket =
      "crc32(to_utf8(coalesce(c0, ''))) % 128 = 5 and c2 > 1";
  const std::string hexOfBase64 = "to_hex(from_base64(c0)) = 'AB'";
  EXPECT_EQ(reason(digestCompare, queryCtx_.get()), "<gpu>");
  EXPECT_EQ(reason(crc32Bucket, queryCtx_.get()), "<gpu>");
  EXPECT_TRUE(
      noEvaluatorFor("xxhash64(to_utf8(c0)) = to_utf8('a')", "xxhash64("));
  EXPECT_TRUE(noEvaluatorFor("length(to_utf8(c0)) > 1", "length("));
  EXPECT_TRUE(noEvaluatorFor(hexOfBase64, "from_base64("));
  {
    const auto onArm = reason(hexOfBase64, queryCtx_.get());
    EXPECT_EQ(onArm.find("to_hex("), std::string::npos) << onArm;
  }
  {
    auto& config = CudfConfig::getInstance();
    const auto previous = config.hashingFunctionsEnabled;
    SCOPE_EXIT {
      config.hashingFunctionsEnabled = previous;
    };
    config.hashingFunctionsEnabled = false;
    const std::string off =
        "hashing functions stay on the CPU: "
        "cudf.hashing_functions_enabled=false";
    EXPECT_EQ(reason(digestCompare, queryCtx_.get()), off);
    EXPECT_EQ(reason(crc32Bucket, queryCtx_.get()), off);
    EXPECT_TRUE(
        noEvaluatorFor("xxhash64(to_utf8(c0)) = to_utf8('a')", "xxhash64("));
    EXPECT_TRUE(noEvaluatorFor("length(to_utf8(c0)) > 1", "length("));
    EXPECT_TRUE(noEvaluatorFor(hexOfBase64, "to_hex("));
    const auto offArm = reason(hexOfBase64, queryCtx_.get());
    EXPECT_TRUE(startsWith(offArm, "no cuDF evaluator for to_hex(")) << offArm;
    EXPECT_FALSE(startsWith(offArm, "hashing functions stay on the CPU"));
  }

  // Patch 131: the five admitted shapes run on the GPU (the cast of the
  // speed-limit arithmetic compared with a constant, the telemetry's
  // regexp_extract_all under cardinality, the bounded TRY_CAST compared with
  // a zoned constant in the UTC session an unset zone reads as, the map
  // subscript fold and G14868's class-hyphen pattern). Under each switch the
  // switch is the category, verbatim; a try over the regexp_extract_all
  // shape names the switch too, not a try text, since the try is erased
  // first (kTotal is switch-blind). The declined shapes keep today's text:
  // two groups with a group asked for, power, great_circle_distance and
  // REAL to VARCHAR.
  const std::string doubleCast =
      "cast(cast(c2 as double) / 65535.0 * 130.0 as varchar) <> '-63'";
  const std::string extractAll =
      "cardinality(regexp_extract_all(c0, '(athnet)', 1)) > 0";
  const std::string tryCastTstz =
      "try_cast(from_unixtime(cast(1261890688 + 2 * from_base(substr(c0, 1, "
      "7), 16) as double)) as timestamp with time zone) >= cast('2017-12-08 "
      "09:46:10 America/Los_Angeles' as timestamp with time zone)";
  const std::string mapSubscript =
      "map(ARRAY['program'], ARRAY[c0])['program'] = 'x'";
  const std::string classHyphen =
      "regexp_like(c0, '(?i)severity[\\s_\\-]*correct')";
  for (const auto& sql :
       {doubleCast, extractAll, tryCastTstz, mapSubscript, classHyphen}) {
    SCOPED_TRACE(sql);
    EXPECT_EQ(reason(sql, queryCtx_.get()), "<gpu>");
  }
  auto& config = CudfConfig::getInstance();
  // 'sql' under 'flag' off names 'text' as the category.
  const auto expectSwitchText = [&](bool& flag,
                                    const std::string& sql,
                                    const std::string& text) {
    SCOPED_TRACE(sql);
    const bool saved = flag;
    SCOPE_EXIT {
      flag = saved;
    };
    flag = false;
    EXPECT_EQ(reason(sql, queryCtx_.get()), text);
  };
  expectSwitchText(
      config.doubleToVarcharCastEnabled,
      doubleCast,
      "cast(DOUBLE AS VARCHAR) stays on the CPU: "
      "cudf.double_to_varchar_cast_enabled=false");
  const std::string extractAllOff =
      "regexp_extract_all stays on the CPU: "
      "cudf.regexp_extract_all_enabled=false";
  expectSwitchText(config.regexpExtractAllEnabled, extractAll, extractAllOff);
  expectSwitchText(
      config.regexpExtractAllEnabled, "try(" + extractAll + ")", extractAllOff);
  expectSwitchText(
      config.tryCastToTimestampWithTimeZoneRewriteEnabled,
      tryCastTstz,
      "TRY_CAST to TIMESTAMP WITH TIME ZONE stays on the CPU: "
      "cudf.try_cast_to_timestamp_with_time_zone_rewrite_enabled=false");
  expectSwitchText(
      config.mapSubscriptRewriteEnabled,
      mapSubscript,
      "map subscript stays on the CPU: "
      "cudf.map_subscript_rewrite_enabled=false");
  expectSwitchText(
      config.regexClassEscapedHyphenEnabled,
      classHyphen,
      "regexp class hyphen stays on the CPU: "
      "cudf.regex_class_escaped_hyphen_enabled=false");
  EXPECT_TRUE(noEvaluatorFor(
      "cardinality(regexp_extract_all(c0, '(\\d+)([a-z]+)', 1)) > 0",
      "regexp_extract_all("));
  EXPECT_TRUE(noEvaluatorFor("power(cast(c2 as double), 2.0) > 1.0", "power("));
  EXPECT_TRUE(noEvaluatorFor(
      "great_circle_distance(1.0, 2.0, cast(c2 as double), 4.0) < 1.0",
      "great_circle_distance("));
  EXPECT_TRUE(
      noEvaluatorFor("cast(cast(c2 as real) as varchar) = '1.0'", "cast("));
}

} // namespace
