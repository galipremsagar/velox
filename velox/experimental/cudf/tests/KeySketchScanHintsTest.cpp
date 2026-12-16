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

#include "velox/experimental/cudf/connectors/hive/KeySketchScanHints.h"

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/connectors/hive/ParquetKeySketch.h"

#include "velox/core/Expressions.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"

#include <fmt/format.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {

using ::facebook::velox::exec::test::HiveConnectorTestBase;
using ::facebook::velox::exec::test::PlanBuilder;
using testing::ElementsAre;
using testing::IsEmpty;
using testing::Pair;
using testing::UnorderedElementsAre;

// The hints of a filter as pairs of column and value hashes.
using Hints = std::vector<std::pair<std::string, std::vector<uint64_t>>>;

uint64_t hashOf(const std::string& value) {
  return KeySketch::hash(value);
}

class KeySketchScanHintsTest
    : public ::facebook::velox::exec::test::OperatorTestBase {
 protected:
  static constexpr size_t kMaxLiterals = 1'000;

  // A scan of the regular columns of 'rowType_'.
  core::PlanNodePtr scanNode() {
    return PlanBuilder(pool_.get())
        .startTableScan()
        .outputType(rowType_)
        .assignments(HiveConnectorTestBase::allRegularColumns(rowType_))
        .endTableScan()
        .planNode();
  }

  static Hints toHints(
      const std::shared_ptr<const KeySketchScanHints>& hints) {
    Hints result;
    if (hints != nullptr) {
      for (const auto& column : hints->columns) {
        result.emplace_back(column.name, column.literalHashes);
      }
    }
    return result;
  }

  static Hints hintsOfNode(
      const core::PlanNodePtr& filter,
      size_t maxLiterals = kMaxLiterals) {
    const auto filterNode =
        std::dynamic_pointer_cast<const core::FilterNode>(filter);
    VELOX_CHECK_NOT_NULL(filterNode);
    return toHints(KeySketchScanHints::fromFilter(*filterNode, maxLiterals));
  }

  // The hints of the SQL filter 'filter' directly above a scan.
  Hints hintsOf(const std::string& filter, size_t maxLiterals = kMaxLiterals) {
    return hintsOfNode(
        PlanBuilder(pool_.get())
            .startTableScan()
            .outputType(rowType_)
            .assignments(HiveConnectorTestBase::allRegularColumns(rowType_))
            .endTableScan()
            .filter(filter)
            .planNode(),
        maxLiterals);
  }

  // The hints of the expression 'filter' directly above a scan.
  Hints hintsOfExpr(const core::TypedExprPtr& filter) {
    return hintsOfNode(
        std::make_shared<core::FilterNode>("filter", filter, scanNode()));
  }

  static core::TypedExprPtr column(const std::string& name, TypePtr type) {
    return std::make_shared<core::FieldAccessTypedExpr>(std::move(type), name);
  }

  static core::TypedExprPtr literal(const std::string& value) {
    return std::make_shared<core::ConstantTypedExpr>(VARCHAR(), Variant(value));
  }

  static core::TypedExprPtr
  call(const std::string& name, std::vector<core::TypedExprPtr> inputs) {
    return std::make_shared<core::CallTypedExpr>(
        BOOLEAN(), std::move(inputs), name);
  }

  const RowTypePtr rowType_{
      ROW({"c0", "c1", "c2", "c3"},
          {BIGINT(), VARCHAR(), VARCHAR(), VARBINARY()})};
};

TEST_F(KeySketchScanHintsTest, listAndEqualityGiveHints) {
  EXPECT_THAT(
      hintsOf("c1 IN ('a', 'b', 'c')"),
      ElementsAre(Pair(
          "c1", UnorderedElementsAre(hashOf("a"), hashOf("b"), hashOf("c")))));
  EXPECT_THAT(
      hintsOf("c1 = 'a'"), ElementsAre(Pair("c1", ElementsAre(hashOf("a")))));
  EXPECT_THAT(
      hintsOf("'a' = c1"), ElementsAre(Pair("c1", ElementsAre(hashOf("a")))));
  // The bytes as they are: an empty value, blanks and upper case.
  EXPECT_THAT(
      hintsOf("c2 IN ('', ' a ', 'A')"),
      ElementsAre(Pair(
          "c2", UnorderedElementsAre(hashOf(""), hashOf(" a "), hashOf("A")))));
}

TEST_F(KeySketchScanHintsTest, everyTermOfAnAndCounts) {
  // A row passes only when every term is true, so each term that names
  // values rules out row groups by itself. Terms of other kinds are left to
  // the filter.
  EXPECT_THAT(
      hintsOf("c1 IN ('a', 'b') AND c0 > 5 AND c2 = 'x' AND length(c1) = 1"),
      ElementsAre(
          Pair("c1", UnorderedElementsAre(hashOf("a"), hashOf("b"))),
          Pair("c2", ElementsAre(hashOf("x")))));
  // Two terms on one column are two hints.
  EXPECT_THAT(
      hintsOf("c1 = 'a' AND c1 IN ('a', 'b')"),
      ElementsAre(
          Pair("c1", ElementsAre(hashOf("a"))),
          Pair("c1", UnorderedElementsAre(hashOf("a"), hashOf("b")))));
}

TEST_F(KeySketchScanHintsTest, otherTermsGiveNoHint) {
  for (const auto* filter : {
           // A row passes without holding one of the values.
           "c1 NOT IN ('a', 'b')",
           "NOT (c1 = 'a')",
           "c1 <> 'a'",
           "c1 = 'a' OR c2 = 'b'",
           "c1 IN ('a') OR c0 = 1",
           "c1 IS NULL",
           // Not the bytes of the column.
           "upper(c1) = 'A'",
           "concat(c1, 'x') = 'ax'",
           "cast(c0 as varchar) = '1'",
           "substr(c1, 1, 1) IN ('a')",
           // Ranges and patterns.
           "c1 > 'a'",
           "c1 BETWEEN 'a' AND 'b'",
           "c1 LIKE 'a%'",
           // Two columns.
           "c1 = c2",
           // Not a string column.
           "c0 = 5",
           "c0 IN (1, 2, 3)",
       }) {
    SCOPED_TRACE(filter);
    EXPECT_THAT(hintsOf(filter), IsEmpty());
  }
}

TEST_F(KeySketchScanHintsTest, listsAreBounded) {
  EXPECT_THAT(hintsOf("c1 IN ('a', 'b', 'c')", 3), ElementsAre(testing::_));
  EXPECT_THAT(hintsOf("c1 IN ('a', 'b', 'c')", 2), IsEmpty());
  // The limit is per term.
  EXPECT_THAT(
      hintsOf("c1 IN ('a', 'b', 'c') AND c2 = 'x'", 2),
      ElementsAre(Pair("c2", ElementsAre(hashOf("x")))));
  // No more terms than the limit give hints.
  std::string filter = "c1 = 'v0'";
  for (int i = 1; i < 12; ++i) {
    filter += fmt::format(" AND c1 = 'v{}'", i);
  }
  EXPECT_EQ(hintsOf(filter).size(), KeySketchScanHints::kMaxColumns);
}

TEST_F(KeySketchScanHintsTest, formsOfTheWorkerPlan) {
  const auto c1 = column("c1", VARCHAR());
  // The plan conversion of the worker gives IN as the column and one
  // constant array held in a vector.
  const auto arrayConstant = std::make_shared<core::ConstantTypedExpr>(
      makeConstantArray<std::string>(1, {"a", "b"}));
  EXPECT_THAT(
      hintsOfExpr(call("in", {c1, arrayConstant})),
      ElementsAre(Pair("c1", ElementsAre(hashOf("a"), hashOf("b")))));
  // Or, when it could not fold the list, as the column and the values.
  EXPECT_THAT(
      hintsOfExpr(call("in", {c1, literal("a"), literal("b")})),
      ElementsAre(Pair("c1", ElementsAre(hashOf("a"), hashOf("b")))));
  // Functions carry the prefix the engine registers them with.
  auto& config = CudfConfig::getInstance();
  const auto prefix = config.functionNamePrefix;
  config.functionNamePrefix = "presto.default.";
  EXPECT_THAT(
      hintsOfExpr(call("presto.default.eq", {c1, literal("a")})),
      ElementsAre(Pair("c1", ElementsAre(hashOf("a")))));
  EXPECT_THAT(
      hintsOfExpr(call(
          "and",
          {call("presto.default.eq", {literal("a"), c1}),
           call("in", {column("c2", VARCHAR()), arrayConstant})})),
      ElementsAre(
          Pair("c1", ElementsAre(hashOf("a"))),
          Pair("c2", ElementsAre(hashOf("a"), hashOf("b")))));
  // Another function of that name space is not the equality.
  EXPECT_THAT(
      hintsOfExpr(call("presto.default.neq", {c1, literal("a")})), IsEmpty());
  EXPECT_THAT(
      hintsOfExpr(call("other.eq", {c1, literal("a")})), IsEmpty());
  config.functionNamePrefix = prefix;

  // VARBINARY values are hashed as their bytes.
  const std::string bytes("\x00\xff\x01", 3);
  EXPECT_THAT(
      hintsOfExpr(call(
          "eq",
          {column("c3", VARBINARY()),
           std::make_shared<core::ConstantTypedExpr>(
               VARBINARY(), Variant::binary(bytes))})),
      ElementsAre(Pair("c3", ElementsAre(hashOf(bytes)))));
}

TEST_F(KeySketchScanHintsTest, nullsAndMismatchedConstantsGiveNoHint) {
  const auto c1 = column("c1", VARCHAR());
  const auto null = std::make_shared<core::ConstantTypedExpr>(
      VARCHAR(), Variant::null(TypeKind::VARCHAR));
  // A NULL among the values, as a Variant and in a vector.
  EXPECT_THAT(hintsOfExpr(call("in", {c1, literal("a"), null})), IsEmpty());
  EXPECT_THAT(
      hintsOfExpr(call(
          "in",
          {c1,
           std::make_shared<core::ConstantTypedExpr>(
               ARRAY(VARCHAR()),
               Variant::array(
                   {Variant("a"), Variant::null(TypeKind::VARCHAR)}))})),
      IsEmpty());
  const std::vector<std::vector<std::optional<std::string>>> withNull{
      {"a", std::nullopt}};
  EXPECT_THAT(
      hintsOfExpr(call(
          "in",
          {c1,
           std::make_shared<core::ConstantTypedExpr>(
               BaseVector::wrapInConstant(
                   1, 0, makeNullableArrayVector<std::string>(withNull)))})),
      IsEmpty());
  EXPECT_THAT(hintsOfExpr(call("eq", {c1, null})), IsEmpty());
  // No value at all: nothing passes, which is the filter's to say.
  EXPECT_THAT(
      hintsOfExpr(call(
          "in",
          {c1,
           std::make_shared<core::ConstantTypedExpr>(
               makeConstantArray<std::string>(1, {}))})),
      IsEmpty());
  // A constant of another type than the column.
  EXPECT_THAT(
      hintsOfExpr(call(
          "eq",
          {c1,
           std::make_shared<core::ConstantTypedExpr>(
               VARBINARY(), Variant::binary("a"))})),
      IsEmpty());
  EXPECT_THAT(
      hintsOfExpr(call(
          "eq",
          {c1,
           std::make_shared<core::ConstantTypedExpr>(
               BIGINT(), Variant(int64_t{1}))})),
      IsEmpty());
  // A value that is no constant.
  EXPECT_THAT(
      hintsOfExpr(call("in", {c1, literal("a"), column("c2", VARCHAR())})),
      IsEmpty());
  // A field of a struct and a cast of the column are not the column.
  EXPECT_THAT(
      hintsOfExpr(call(
          "eq",
          {std::make_shared<core::CastTypedExpr>(VARCHAR(), c1, false),
           literal("a")})),
      IsEmpty());
}

TEST_F(KeySketchScanHintsTest, columnMustBeReadFromTheFileAsItIs) {
  const auto scanOf = [&](velox::connector::ColumnHandleMap assignments) {
    return PlanBuilder(pool_.get())
        .startTableScan()
        .outputType(ROW({"a", "p"}, {VARCHAR(), VARCHAR()}))
        .assignments(std::move(assignments))
        .endTableScan()
        .filter("a = 'x' AND p = 'y'")
        .planNode();
  };
  // The name of the table column, not of the scan's output column. A
  // partition key is not in the file.
  EXPECT_THAT(
      hintsOfNode(scanOf(
          {{"a", HiveConnectorTestBase::regularColumn("c1", VARCHAR())},
           {"p", HiveConnectorTestBase::partitionKey("ds", VARCHAR())}})),
      ElementsAre(Pair("c1", ElementsAre(hashOf("x")))));
  // A synthesized column is not in the file either.
  EXPECT_THAT(
      hintsOfNode(scanOf(
          {{"a", HiveConnectorTestBase::synthesizedColumn("$path", VARCHAR())},
           {"p", HiveConnectorTestBase::partitionKey("ds", VARCHAR())}})),
      IsEmpty());
  // A column of another type than VARCHAR or VARBINARY that the filter still
  // compares with a string: the term is no call this code reads.
  EXPECT_THAT(hintsOf("cast(c0 as varchar) IN ('1', '2')"), IsEmpty());
}

TEST_F(KeySketchScanHintsTest, onlyTheFilterDirectlyAboveTheScanCounts) {
  // A projection between the scan and the filter: the filter sees what the
  // projection made of the rows.
  const auto projected = PlanBuilder(pool_.get())
                             .startTableScan()
                             .outputType(rowType_)
                             .assignments(
                                 HiveConnectorTestBase::allRegularColumns(
                                     rowType_))
                             .endTableScan()
                             .project({"c2 AS c1", "c1 AS c2"})
                             .filter("c1 = 'a'")
                             .planNode();
  EXPECT_THAT(hintsOfNode(projected), IsEmpty());
  // A filter above a filter.
  const auto second = PlanBuilder(pool_.get())
                          .startTableScan()
                          .outputType(rowType_)
                          .assignments(
                              HiveConnectorTestBase::allRegularColumns(
                                  rowType_))
                          .endTableScan()
                          .filter("c0 > 1")
                          .filter("c1 = 'a'")
                          .planNode();
  EXPECT_THAT(hintsOfNode(second), IsEmpty());
}

TEST_F(KeySketchScanHintsTest, publishedHintsAreFoundByTheScanOfTheirTask) {
  const auto plan = PlanBuilder(pool_.get())
                        .startTableScan()
                        .outputType(rowType_)
                        .assignments(
                            HiveConnectorTestBase::allRegularColumns(rowType_))
                        .endTableScan()
                        .filter("c1 IN ('a', 'b')")
                        .planNode();
  const auto filter = std::dynamic_pointer_cast<const core::FilterNode>(plan);
  const auto scan = std::dynamic_pointer_cast<const core::TableScanNode>(
      filter->sources()[0]);
  const auto* tableHandle = scan->tableHandle().get();
  const std::string taskId = "KeySketchScanHintsTest.task";

  // Something that stands for the task.
  auto task = std::make_shared<const int>(1);
  EXPECT_EQ(KeySketchScanHints::find(taskId, scan->id(), tableHandle), nullptr);
  KeySketchScanHints::publish(taskId, task, *scan, *filter, kMaxLiterals);
  const auto hints = KeySketchScanHints::find(taskId, scan->id(), tableHandle);
  EXPECT_THAT(
      toHints(hints),
      ElementsAre(Pair("c1", UnorderedElementsAre(hashOf("a"), hashOf("b")))));
  // The drivers of a task publish again and again: the first one counts.
  KeySketchScanHints::publish(taskId, task, *scan, *filter, kMaxLiterals);
  EXPECT_EQ(KeySketchScanHints::find(taskId, scan->id(), tableHandle), hints);

  // Not for another task, another scan or another table handle.
  EXPECT_EQ(
      KeySketchScanHints::find("other", scan->id(), tableHandle), nullptr);
  EXPECT_EQ(KeySketchScanHints::find(taskId, "other", tableHandle), nullptr);
  const auto otherScan = std::dynamic_pointer_cast<const core::TableScanNode>(
      scanNode());
  EXPECT_EQ(
      KeySketchScanHints::find(
          taskId, scan->id(), otherScan->tableHandle().get()),
      nullptr);

  // A filter that is not the scan's own gives the scan no hints.
  auto otherTask = std::make_shared<const int>(2);
  KeySketchScanHints::publish(
      "other", otherTask, *otherScan, *filter, kMaxLiterals);
  EXPECT_EQ(
      KeySketchScanHints::find(
          "other", otherScan->id(), otherScan->tableHandle().get()),
      nullptr);

  // A later task of the same name replaces the entry, here with a filter
  // that gives no hints.
  auto laterTask = std::make_shared<const int>(3);
  const auto noHints = std::make_shared<core::FilterNode>(
      "filter", call("neq", {column("c1", VARCHAR()), literal("a")}), scan);
  KeySketchScanHints::publish(taskId, laterTask, *scan, *noHints, kMaxLiterals);
  EXPECT_EQ(KeySketchScanHints::find(taskId, scan->id(), tableHandle), nullptr);

  // Hints are gone with their task.
  KeySketchScanHints::publish(taskId, task, *scan, *filter, kMaxLiterals);
  EXPECT_NE(KeySketchScanHints::find(taskId, scan->id(), tableHandle), nullptr);
  task.reset();
  EXPECT_EQ(KeySketchScanHints::find(taskId, scan->id(), tableHandle), nullptr);
}

// The table of published hints must not keep the plan of a task alive: the
// table handle of a scan can hold constants of the task's memory.
TEST_F(KeySketchScanHintsTest, publishedHintsDoNotKeepTheTableHandle) {
  auto plan = PlanBuilder(pool_.get())
                  .startTableScan()
                  .outputType(rowType_)
                  .assignments(
                      HiveConnectorTestBase::allRegularColumns(rowType_))
                  .endTableScan()
                  .filter("c1 = 'a'")
                  .planNode();
  auto filter = std::dynamic_pointer_cast<const core::FilterNode>(plan);
  auto scan = std::dynamic_pointer_cast<const core::TableScanNode>(
      filter->sources()[0]);
  const std::weak_ptr<const velox::connector::ConnectorTableHandle>
      tableHandle = scan->tableHandle();
  const auto* address = scan->tableHandle().get();
  const auto scanId = scan->id();
  const std::string taskId = "KeySketchScanHintsTest.tableHandle";
  const auto task = std::make_shared<const int>(1);
  KeySketchScanHints::publish(taskId, task, *scan, *filter, kMaxLiterals);
  EXPECT_NE(KeySketchScanHints::find(taskId, scanId, address), nullptr);

  // The plan goes while its task is still there: so does the handle, and
  // nothing is found under the address it had.
  plan.reset();
  filter.reset();
  scan.reset();
  EXPECT_TRUE(tableHandle.expired());
  EXPECT_EQ(KeySketchScanHints::find(taskId, scanId, address), nullptr);
}

} // namespace
} // namespace facebook::velox::cudf_velox::connector::hive
