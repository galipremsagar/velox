/*
 * SPDX-License-Identifier: Apache-2.0
 */

#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/tests/utils/CudfHiveConnectorTestBase.h"

#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

#include <cudf/io/datasource.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/table/table.hpp>

#include <fmt/format.h>
#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

namespace facebook::velox::cudf_velox::exec::test {
namespace {

// Run this suite normally and with LIBCUDF_PARQUET_FAST_STRING_DECODE=ON.
// Check public cuDF reads in row order, then the Hive scan against DuckDB.
class ScanStringDecodeTest : public CudfHiveConnectorTestBase {
 protected:
  static constexpr vector_size_t kRows = 2 * 4096 + 65;
  using Encoding = cudf::io::column_encoding;

  void check(
      const RowVectorPtr& input,
      const std::vector<Encoding>& encodings) {
    const auto file = TempFilePath::create();
    const auto& path = file->getPath();
    const auto stream = cudfGlobalStreamPool().get_stream();
    auto mr = get_output_mr();
    auto gpu = with_arrow::toCudfTable(input, pool(), stream, mr);
    stream.sync();
    cudf::io::table_input_metadata metadata(gpu->view());
    ASSERT_EQ(metadata.column_metadata.size(), encodings.size());
    for (size_t i = 0; i < encodings.size(); ++i) {
      metadata.column_metadata[i]
          .set_name(input->rowType()->nameOf(i))
          .set_encoding(encodings[i]);
    }
    const auto options =
        cudf::io::parquet_writer_options::builder(
            cudf::io::sink_info(path), gpu->view())
            .metadata(metadata)
            .compression(cudf::io::compression_type::NONE)
            .write_v2_headers(false)
            .row_group_size_rows(10'000)
            .max_page_fragment_size(1024)
            .max_page_size_rows(4096)
            .build();
    cudf::io::write_parquet(options, stream);

    // A writer fallback to PLAIN would leave the dictionary branch untested.
    std::vector<std::unique_ptr<cudf::io::datasource>> sources;
    sources.push_back(cudf::io::datasource::create(path));
    const auto footers = cudf::io::read_parquet_footers(sources);
    ASSERT_EQ(footers.size(), 1);
    ASSERT_EQ(footers.front().row_groups.size(), 1);
    const auto& columns = footers.front().row_groups.front().columns;
    ASSERT_EQ(columns.size(), encodings.size());
    for (size_t i = 0; i < columns.size(); ++i) {
      ASSERT_EQ(
          columns[i].meta_data.dictionary_page_offset > 0,
          encodings[i] == Encoding::DICTIONARY)
          << "column " << i;
    }

    const auto read = [&](vector_size_t skip, vector_size_t rows) {
      SCOPED_TRACE(fmt::format("skip {} rows {}", skip, rows));
      const auto opts =
          cudf::io::parquet_reader_options::builder(cudf::io::source_info(path))
              .skip_rows(skip)
              .num_rows(rows)
              .build();
      const auto result = cudf::io::read_parquet(opts, stream, mr);
      ASSERT_EQ(result.tbl->num_rows(), rows);
      const auto host = with_arrow::toVeloxColumn(
          result.tbl->view(), pool(), input->type(), stream, mr);
      stream.sync();
      facebook::velox::test::assertEqualVectors(input->slice(skip, rows), host);
    };
    read(0, kRows);
    read(4096 - 9, 37); // Partial pages across a boundary.
    read(kRows - 65, 65); // One lane beyond two whole warps.

    createDuckDbTable({input});
    const auto plan = facebook::velox::exec::test::PlanBuilder(pool())
                          .startTableScan()
                          .outputType(input->rowType())
                          .tableHandle(makeTableHandle())
                          .endTableScan()
                          .planNode();
    assertQuery(plan, std::vector<std::shared_ptr<TempFilePath>>{file},
                "SELECT * FROM tmp");
  }
};

TEST_F(ScanStringDecodeTest, dictionaryOnlyWithNulls) {
  // The dictionary has 257 distinct 36-byte entries. A dictionary-only
  // read must not depend on PLAIN offsets when the optimization is on.
  const auto data = makeRowVector(
      {"session_id"},
      {makeFlatVector<std::string>(
          kRows,
          [](auto row) { return fmt::format("{:036}", row % 257); },
          nullEvery(7))});
  check(data, {Encoding::DICTIONARY});
}

TEST_F(ScanStringDecodeTest, mixedEncodingsAndLateMismatch) {
  const auto data = makeRowVector(
      {"clip_id", "session_id", "variable_id", "nullable_id"},
      {makeFlatVector<std::string>(
           kRows, [](auto row) { return fmt::format("{:036}", row); }),
       makeFlatVector<std::string>(
           kRows,
           [](auto row) { return fmt::format("{:036}", row % 257); },
           nullEvery(7)),
       makeFlatVector<std::string>(kRows, [](auto row) {
         // Preserve average length 36. Only the last two prefixes differ.
         auto value = fmt::format("{:036}", row);
         if (row == kRows - 2) {
           value.pop_back();
         } else if (row == kRows - 1) {
           value.push_back('x');
         }
         return value;
       }),
       makeFlatVector<std::string>(
           kRows,
           [](auto row) {
             return row % 11 == 0 ? std::string{} : fmt::format("{:035}", row);
           },
           nullEvery(13))});
  check(
      data,
      {Encoding::PLAIN, Encoding::DICTIONARY, Encoding::PLAIN, Encoding::PLAIN});
}

} // namespace
} // namespace facebook::velox::cudf_velox::exec::test
