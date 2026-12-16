/*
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
#include "velox/experimental/cudf/connectors/hive/CudfHiveConfig.h"
#include "velox/experimental/cudf/exec/CudfConversion.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/tests/utils/CudfHiveConnectorTestBase.h"

#include "velox/dwio/parquet/RegisterParquetReader.h"
#include "velox/exec/Task.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/exec/tests/utils/QueryAssertions.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

#include <cudf/table/table.hpp>
#include <folly/ScopeGuard.h>
#include <fmt/format.h>

#include <unordered_map>

using namespace facebook::velox;
using namespace facebook::velox::exec::test;
using namespace facebook::velox::cudf_velox;
using facebook::velox::cudf_velox::connector::hive::CudfHiveConfig;
using facebook::velox::cudf_velox::exec::test::CudfHiveConnectorTestBase;

namespace {

class ScanHostDirectPackTest : public CudfHiveConnectorTestBase {
 protected:
  static void SetUpTestCase() {
    CudfHiveConnectorTestBase::SetUpTestCase();
    parquet::registerParquetReaderFactory();
  }

  static void TearDownTestCase() {
    parquet::unregisterParquetReaderFactory();
    CudfHiveConnectorTestBase::TearDownTestCase();
  }

  static BufferedHostBatch batch(const RowVectorPtr& rows) {
    BufferedHostBatch result;
    result.vector = rows;
    result.numRows = rows->size();
    return result;
  }

  void roundTrip(const std::vector<RowVectorPtr>& rows) {
    auto expected = mergeRowVectors(rows, pool());
    const auto stream = cudfGlobalStreamPool().get_stream();
    std::vector<BufferedHostBatch> input;
    for (const auto& row : rows) {
      input.push_back(batch(row));
    }
    auto packed = tryPackScanRows(
        input,
        *asRowType(expected->type()),
        expected->size(),
        1 << 20,
        pool(),
        stream);
    ASSERT_NE(packed.table, nullptr);
    EXPECT_EQ(packed.table->num_rows(), expected->size());
    EXPECT_GT(packed.bytes, 0);
    auto back = with_arrow::toVeloxColumn(
        packed.table->view(), pool(), expected->type(), stream, get_output_mr());
    stream.sync();
    facebook::velox::test::assertEqualVectors(expected, back);
  }
};

TEST_F(ScanHostDirectPackTest, mixedEncodingsAndUnalignedNullMasks) {
  auto text = makeFlatVector<std::string>(
      35,
      [](auto row) {
        if (row % 3 == 0) {
          return std::string();
        }
        return std::string(row % 2 == 0 ? 3 : 53, 'a') +
            std::string("\0b", 2);
      },
      nullEvery(11));
  auto first = makeRowVector(
      {text,
       makeFlatVector<int64_t>(35, [](auto row) { return row - 17; }),
       makeConstant<double>(-2.5, 35)});
  auto ids = makeIndices(73, [](auto row) { return (row * 13) % 35; });
  auto second = makeRowVector(
      {BaseVector::wrapInDictionary(makeNulls(73, nullEvery(7)), ids, 73, text),
       BaseVector::wrapInDictionary(
           makeNulls(73, nullEvery(9)), ids, 73, first->childAt(1)),
       makeFlatVector<double>(
           73, [](auto row) { return row * 0.25; }, nullEvery(3))});
  auto third = makeRowVector(
      {makeConstant<StringView>("repeated"_sv, 9),
       makeNullConstant(TypeKind::BIGINT, 9),
       makeNullConstant(TypeKind::DOUBLE, 9)});
  roundTrip({first, second, third});
  roundTrip({second});
}

TEST_F(ScanHostDirectPackTest, emptyStringsAndNullConstants) {
  auto empty = makeRowVector(
      {makeConstant<StringView>(""_sv, 65),
       makeNullConstant(TypeKind::VARCHAR, 65),
       makeNullConstant(TypeKind::BIGINT, 65)});
  roundTrip({empty, empty});
}

TEST_F(ScanHostDirectPackTest, rejectedBatchesStayIntact) {
  const auto stream = cudfGlobalStreamPool().get_stream();
  const auto refused = [&](const RowVectorPtr& input, uint64_t limit) {
    const std::vector<BufferedHostBatch> batches{batch(input)};
    const auto packed = tryPackScanRows(
        batches,
        *asRowType(input->type()),
        input->size(),
        limit,
        pool(),
        stream);
    EXPECT_EQ(packed.table, nullptr);
    EXPECT_EQ(batches.front().vector, input);
  };
  refused(makeRowVector({makeConstant<int32_t>(2, 3)}), 1024);
  refused(makeRowVector({makeConstant<int64_t>(1, 3, DECIMAL(12, 2))}), 1024);
  refused(makeRowVector(
              {makeConstant<int64_t>(1, 3)}, [](auto row) { return row == 1; }),
          1024);
  refused(makeRowVector(ROW(std::vector<TypePtr>{}), vector_size_t{3}), 1024);
  auto input = makeRowVector({makeConstant<StringView>("three"_sv, 3)});
  refused(input, 16); // Enough for the offsets, no room for the bytes.
  std::vector<BufferedHostBatch> batches{batch(input)};
  batches.front().keptRanges.push_back({0, 0, 3});
  EXPECT_EQ(
      tryPackScanRows(
          batches, *asRowType(input->type()), 3, 1024, pool(), stream)
          .table,
      nullptr);
  EXPECT_EQ(batches.front().keptRanges.front().targetIndex, 0);
}

TEST_F(ScanHostDirectPackTest, onlyHostScanBatchesUseTheWorkerSetting) {
  auto& config = facebook::velox::cudf_velox::CudfConfig::getInstance();
  const auto saved = config.scanHostDirectPackEnabled;
  SCOPE_EXIT {
    config.scanHostDirectPackEnabled = saved;
  };
  std::unordered_map<std::string, std::string> properties{
      {CudfHiveConfig::kSmallSplitCpuRead, "true"},
      {CudfHiveConfig::kSmallSplitCpuReadCoalesce, "true"}};
  resetCudfHiveConnector(
      std::make_shared<facebook::velox::config::ConfigBase>(
          std::move(properties)));
  auto files = makeFilePaths(4);
  std::vector<RowVectorPtr> vectors;
  for (size_t i = 0; i < files.size(); ++i) {
    vectors.push_back(makeRowVector(
        {"c0", "c1", "c2"},
        {makeFlatVector<int64_t>(
             101, [i](auto row) { return i * 101 + row; }, nullEvery(7)),
         makeFlatVector<std::string>(
             101,
             [](auto row) { return fmt::format("group-{}", row % 9); },
             nullEvery(5)),
         makeFlatVector<double>(
             101, [](auto row) { return row * 0.5; }, nullEvery(13))}));
    writeToFile(files[i]->getPath(), vectors.back());
  }
  createDuckDbTable(vectors);
  const auto type = asRowType(vectors.front()->type());
  const auto plan = PlanBuilder()
                        .startTableScan()
                        .outputType(type)
                        .tableHandle(makeTableHandle())
                        .assignments(HiveConnectorTestBase::allRegularColumns(type))
                        .endTableScan()
                        .singleAggregation({"c1"}, {"sum(c0)", "max(c2)"})
                        .planNode();
  for (const bool enabled : {false, true}) {
    config.scanHostDirectPackEnabled = enabled;
    auto task = AssertQueryBuilder(plan, duckDbQueryRunner_)
                    .splits(makeCudfHiveConnectorSplits(files))
                    .assertResults("SELECT c1, sum(c0), max(c2) FROM tmp GROUP BY c1");
    const auto stats = toOperatorStats(task->taskStats());
    ASSERT_EQ(stats.count("CudfFromVelox"), 1);
    const auto& counters = stats.at("CudfFromVelox").runtimeStats;
    const auto sum = [&](const char* name) -> int64_t {
      const auto it = counters.find(name);
      return it == counters.end() ? 0 : it->second.sum;
    };
    EXPECT_EQ(sum(CudfFromVelox::kScanHostRows), 404);
    EXPECT_EQ(sum(CudfFromVelox::kDirectPackRows), enabled ? 404 : 0);
    EXPECT_EQ(sum(CudfFromVelox::kDirectPackFallbacks), 0);
  }
}
} // namespace
