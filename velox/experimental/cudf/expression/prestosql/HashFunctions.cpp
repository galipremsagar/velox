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
#include "velox/experimental/cudf/expression/prestosql/HashFunctions.h"

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/expression/prestosql/AotFunctionKernels.h"

#include "velox/common/base/Exceptions.h"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/hashing.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <memory>
#include <utility>
#include <variant>
#include <vector>

// Patch 130: see HashFunctions.h. The four eval() bodies: a relabel, two
// precompiled kernels and libcudf's digests followed by a decode kernel.

namespace facebook::velox::cudf_velox::prestosql {

// Patch 130: one non-constant argument of exactly 'argKind' (plain VARCHAR or
// VARBINARY) and a plain result of 'resultKind'. Velox folds a call over a
// constant, so a constant argument never reaches an evaluator (the
// CastFunction / ToHexBigEndian64Function rule). The switch is the callers':
// the five canEvaluate checks AND it in; hashingFunctionDeclineReason() in
// ExpressionEvaluator.cpp reads the shape alone to name the switch.
bool hashingFunctionShape(
    const core::TypedExprPtr& expr,
    TypeKind argKind,
    TypeKind resultKind) {
  if (expr->inputs().size() != 1) {
    return false;
  }
  const auto& input = expr->inputs()[0];
  return !input->isConstantKind() && input->type()->kind() == argKind &&
      isPlainType(input->type()) && expr->type()->kind() == resultKind &&
      isPlainType(expr->type());
}

namespace {

// Patch 130: the switch every canEvaluate() here reads first. A process
// setting, not a session property: the plan-time check and the compile must
// agree (CudfConfig.h).
bool hashingFunctionsEnabled() {
  return CudfConfig::getInstance().hashingFunctionsEnabled;
}

} // namespace

// ToUtf8Function --------------------------------------------------------------

// Patch 130: see the header.
bool ToUtf8Function::canEvaluate(const core::TypedExprPtr& expr) {
  return hashingFunctionsEnabled() &&
      hashingFunctionShape(expr, TypeKind::VARCHAR, TypeKind::VARBINARY);
}

// Patch 130: see the header.
ToUtf8Function::ToUtf8Function(const core::TypedExprPtr& expr) {
  VELOX_CHECK(
      canEvaluate(expr),
      "to_utf8 expression cannot be evaluated by prestosql::ToUtf8Function");
}

// Patch 130: the bytes are the result. An owned argument moves out, as
// CoalesceFunction does, so that no view outlives it; a view of a batch
// column lives for the batch.
ColumnOrView ToUtf8Function::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref /*stream*/,
    rmm::device_async_resource_ref /*mr*/) const {
  VELOX_CHECK_EQ(inputColumns.size(), 1, "to_utf8 takes one column input");
  if (std::holds_alternative<std::unique_ptr<cudf::column>>(inputColumns[0])) {
    return std::move(std::get<std::unique_ptr<cudf::column>>(inputColumns[0]));
  }
  return ColumnOrView(asView(inputColumns[0]));
}

// DigestFunction --------------------------------------------------------------

// Patch 130: see the header.
bool DigestFunction::canEvaluate(const core::TypedExprPtr& expr) {
  return hashingFunctionsEnabled() &&
      hashingFunctionShape(expr, TypeKind::VARBINARY, TypeKind::VARBINARY);
}

// Patch 130: see the header.
DigestFunction::DigestFunction(const core::TypedExprPtr& expr, DigestKind kind)
    : kind_(kind) {
  VELOX_CHECK(
      canEvaluate(expr),
      "md5 / sha256 expression cannot be evaluated by "
      "prestosql::DigestFunction");
}

// Patch 130: libcudf's hex text over the bytes, then the decode to Presto's
// raw digest bytes.
ColumnOrView DigestFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK_EQ(
      inputColumns.size(), 1, "md5 and sha256 take one column input");
  const auto bytes = asView(inputColumns[0]);
  // libcudf's zero-row paths are never reached (md5's returns a corrupted
  // literal of the empty message's digest): an empty batch is an empty
  // column.
  if (bytes.is_empty()) {
    return cudf::make_empty_column(cudf::type_id::STRING);
  }
  // The hex text is a temporary, as the integers_to_hex result of
  // ToHexBigEndian64Function is: 32 / 64 lower-case characters per row, no
  // null mask, the empty message's digest on a NULL row. The one-column
  // table_view is the sparksql::HashFunction form; a sliced view reads its
  // own rows, libcudf hashes through a column_device_view.
  auto tempMr = get_temp_mr();
  const std::vector<cudf::column_view> columns{bytes};
  const cudf::table_view input(columns);
  const bool isMd5 = kind_ == DigestKind::kMd5;
  auto hex = isMd5
      ? cudf::hashing::md5(input, stream, tempMr)
      : cudf::hashing::sha256(input, stream, tempMr);
  // The 16 / 32 raw bytes with the input's null mask; the digest libcudf
  // wrote for a NULL row is dropped.
  return aot::hexDigestToBytes(hex->view(), bytes, isMd5 ? 16 : 32, stream, mr);
}

// ToHexFunction ---------------------------------------------------------------

// Patch 130: see the header.
bool ToHexFunction::canEvaluate(const core::TypedExprPtr& expr) {
  return hashingFunctionsEnabled() &&
      hashingFunctionShape(expr, TypeKind::VARBINARY, TypeKind::VARCHAR);
}

// Patch 130: see the header.
ToHexFunction::ToHexFunction(const core::TypedExprPtr& expr) {
  VELOX_CHECK(
      canEvaluate(expr),
      "to_hex expression cannot be evaluated by prestosql::ToHexFunction");
}

// Patch 130: one precompiled two-pass kernel; no row can fail, so there is no
// error flag. The builder reads the output size back once per batch.
ColumnOrView ToHexFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK_EQ(inputColumns.size(), 1, "to_hex takes one column input");
  return aot::bytesToUpperHex(asView(inputColumns[0]), stream, mr);
}

// Crc32Function ---------------------------------------------------------------

// Patch 130: see the header.
bool Crc32Function::canEvaluate(const core::TypedExprPtr& expr) {
  return hashingFunctionsEnabled() &&
      hashingFunctionShape(expr, TypeKind::VARBINARY, TypeKind::BIGINT);
}

// Patch 130: see the header.
Crc32Function::Crc32Function(const core::TypedExprPtr& expr) {
  VELOX_CHECK(
      canEvaluate(expr),
      "crc32 expression cannot be evaluated by prestosql::Crc32Function");
}

// Patch 130: one precompiled kernel; no row can fail, so there is no error
// flag, and nothing waits.
ColumnOrView Crc32Function::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK_EQ(inputColumns.size(), 1, "crc32 takes one column input");
  return aot::crc32(asView(inputColumns[0]), stream, mr);
}

} // namespace facebook::velox::cudf_velox::prestosql
