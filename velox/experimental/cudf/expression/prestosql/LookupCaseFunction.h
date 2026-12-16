/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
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

#include <cudf/join/distinct_hash_join.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <memory>

namespace facebook::velox::cudf_velox::prestosql {

/// Patch 123: the subject types lookup_case looks up: VARCHAR, a plain
/// integer (isMapLookupKeyType()) or BOOLEAN. cudf::distinct_hash_join
/// compares them as the CPU's eq does, and the rewrite in simplifyForCudf()
/// compares their literals as Variants when it drops the repeated ones.
bool isLookupCaseKeyType(const TypePtr& type);

/// Patch 123: the result types lookup_case gives: a type with a cuDF scalar
/// and a cuDF column type, except TIMESTAMP WITH TIME ZONE (a packed INT64 on
/// the GPU), decimals (the Arrow conversion's scale) and intervals. The
/// gathered values are the result as they are; no cast follows the lookup.
bool isLookupCaseValueType(const TypePtr& type);

/// Patch 123: lookup_case(s, c1, r1, ..., cK, rK[, e]) and
/// lookup_case_self(s, c1, r1, ..., cK, rK), the forms simplifyForCudf()
/// gives a simple CASE whose WHEN values c_i and THEN results r_i are
/// constants: the r_i of the c_i equal to s, else e (a constant, an input
/// column, or the subject itself under the _self name), NULL without an ELSE
/// and for a NULL subject. The telemetry's enum maps (CASE state_int WHEN 0
/// THEN 'INVALID' ... up to 33 branches) and string buckets ran as one
/// nested switch per branch, each evaluating the subject again, masking
/// every input column of the operator and selecting with copy_if_else: 4 to
/// 6 cuDF calls per branch. The constants go once, in the constructor, into
/// a K-row key table with a cudf::distinct_hash_join over it and a K + 1-row
/// value table whose row K is the ELSE constant or NULL, beside a flag
/// column that is false in that row alone; a batch is one probe (the key
/// row each subject value equals, or no match), one replacement of the
/// no-match index by K over a one-row remap table and one gather of the
/// values (with the flags beside them when a column ELSE selects). No
/// scalar takes part in a batch: cuDF reads a scalar's validity on the host
/// at every use. The c_i are distinct and not NULL: the rewrite keeps the
/// first of equal values, as the CASE takes the first match, and the hash
/// join is undefined over duplicates.
class LookupCaseFunction : public CudfFunction {
 public:
  static bool canEvaluate(const core::TypedExprPtr& expr);

  /// 'elseIsSubject' for the lookup_case_self name: the subject column itself
  /// is the value of the rows no WHEN value equals.
  LookupCaseFunction(
      const core::TypedExprPtr& expr,
      memory::MemoryPool* pool,
      bool elseIsSubject);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

 private:
  const bool elseIsSubject_;
  // An ELSE input follows the pairs: a constant (row K of the value table)
  // or an input column (the second column eval() receives).
  bool hasElseInput_{false};
  bool elseIsConstant_{false};
  cudf::size_type numKeys_{0};
  cudf::data_type keyType_{cudf::type_id::EMPTY};
  cudf::data_type valueType_{cudf::type_id::EMPTY};
  // The K WHEN values as one column. The hash join below reads it on every
  // probe, so it is declared before the join and outlives it.
  std::unique_ptr<cudf::table> keys_;
  // Column 0: the K THEN results and, in row K, the ELSE constant or a NULL.
  // Column 1: BOOL8, true in rows 0 to K - 1 and false in row K, the flag a
  // column ELSE selects with.
  std::unique_ptr<cudf::table> values_;
  // One row of the join's index type: the no-match index and K, the two
  // arguments of cudf::find_and_replace_all in eval().
  std::unique_ptr<cudf::table> remap_;
  // Held by pointer: cudf::distinct_hash_join is neither copyable nor
  // movable.
  std::unique_ptr<cudf::distinct_hash_join> join_;
};

} // namespace facebook::velox::cudf_velox::prestosql
