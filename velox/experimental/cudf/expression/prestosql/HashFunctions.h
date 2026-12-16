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
#pragma once

#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"

#include <vector>

// Patch 130: to_utf8, md5, sha256, to_hex and crc32 over the types Presto
// gives them (varbinary(varchar), varbinary(varbinary) twice,
// varchar(varbinary), bigint(varbinary)), so that the telemetry's digest
// chains to_hex(sha256|md5(to_utf8(x))) and crc32(to_utf8(x)) run on the GPU
// in the scans, the projections and the md5 grouping key alike. Each class is
// one CudfFunction over one column; the kernels are in AotFunctionKernels.cu.
// Every function is byte-exact per row and NULL for NULL, and none raises on
// any row, so the five names are row-total for try (ExpressionEvaluator.cpp).
// One switch, cudf.hashing_functions_enabled (CudfConfig.h), read by every
// canEvaluate() here; off, the five stay on the CPU as before Patch 130.

namespace facebook::velox::cudf_velox::prestosql {

/// Patch 130: to_utf8(VARCHAR) -> VARBINARY. The CPU relabels the input's
/// bytes (velox/functions/prestosql/ToUtf8.cpp); VARCHAR and VARBINARY are
/// both cuDF STRING, so eval() returns its input: an owned subexpression
/// result moves out, a view of a batch column is returned as a view (the
/// CoalesceFunction rule in ExpressionEvaluator.cpp). No kernel.
class ToUtf8Function : public CudfFunction {
 public:
  /// Patch 130: one non-constant plain VARCHAR argument and a plain VARBINARY
  /// result, with cudf.hashing_functions_enabled on.
  static bool canEvaluate(const core::TypedExprPtr& expr);

  /// Patch 130: builds the function for expr, which must satisfy
  /// canEvaluate().
  explicit ToUtf8Function(const core::TypedExprPtr& expr);

  /// Patch 130: the input column itself, owned when the argument was.
  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;
};

/// Patch 130: the digest a DigestFunction computes.
enum class DigestKind { kMd5, kSha256 };

/// Patch 130: md5(VARBINARY) and sha256(VARBINARY) -> VARBINARY, the 16 / 32
/// raw digest bytes Presto returns (velox/functions/prestosql/
/// BinaryFunctions.h): cudf::hashing::md5 / sha256 over the one-column table
/// (32 / 64 lower-case hex characters per row, no null mask, the empty
/// message's digest on a NULL row), decoded to bytes with the input's null
/// mask by aot::hexDigestToBytes(). An empty batch gives an empty column
/// without a libcudf call.
class DigestFunction : public CudfFunction {
 public:
  /// Patch 130: one non-constant plain VARBINARY argument and a plain
  /// VARBINARY result, with cudf.hashing_functions_enabled on.
  static bool canEvaluate(const core::TypedExprPtr& expr);

  /// Patch 130: builds the function for expr, which must satisfy
  /// canEvaluate(); 'kind' is fixed by the registration (md5 or sha256).
  DigestFunction(const core::TypedExprPtr& expr, DigestKind kind);

  /// Patch 130: the raw digest bytes of each row, NULL for a NULL row.
  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

 private:
  // Patch 130: which of the two digests, fixed by the registration.
  const DigestKind kind_;
};

/// Patch 130: to_hex(VARBINARY) -> VARCHAR, two upper-case hex characters per
/// byte (velox/functions/lib/ToHex.h), aot::bytesToUpperHex(). The
/// to_hex(to_big_endian_64(x)) shape is rewritten to to_hex_big_endian_64
/// before this class is asked (StringFunctions.h).
class ToHexFunction : public CudfFunction {
 public:
  /// Patch 130: one non-constant plain VARBINARY argument and a plain VARCHAR
  /// result, with cudf.hashing_functions_enabled on.
  static bool canEvaluate(const core::TypedExprPtr& expr);

  /// Patch 130: builds the function for expr, which must satisfy
  /// canEvaluate().
  explicit ToHexFunction(const core::TypedExprPtr& expr);

  /// Patch 130: the hex characters of each row's bytes, NULL for a NULL row.
  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;
};

/// Patch 130: crc32(VARBINARY) -> BIGINT, zlib's CRC-32 (folly::crc32_type on
/// the CPU, BinaryFunctions.h) zero-extended to INT64, aot::crc32().
class Crc32Function : public CudfFunction {
 public:
  /// Patch 130: one non-constant plain VARBINARY argument and a plain BIGINT
  /// result, with cudf.hashing_functions_enabled on.
  static bool canEvaluate(const core::TypedExprPtr& expr);

  /// Patch 130: builds the function for expr, which must satisfy
  /// canEvaluate().
  explicit Crc32Function(const core::TypedExprPtr& expr);

  /// Patch 130: the checksum of each row's bytes, 0 to 4294967295, NULL for a
  /// NULL row.
  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;
};

/// Patch 130: Presto's exact shape of one of the five, blind to the switch: one
/// non-constant argument of plain 'argKind' and a plain result of 'resultKind'.
/// The five canEvaluate checks AND it with cudf.hashing_functions_enabled;
/// ExpressionEvaluator.cpp's hashingFunctionDeclineReason() reads it alone.
bool hashingFunctionShape(
    const core::TypedExprPtr& expr,
    TypeKind argKind,
    TypeKind resultKind);

} // namespace facebook::velox::cudf_velox::prestosql
