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

#include <cudf/types.hpp>

#include <memory>
#include <vector>

namespace facebook::velox::cudf_velox {

/// Patch 98-lambdas: Presto's lambda functions over arrays on the GPU:
/// transform(a, x -> f(x)), filter(a, x -> p(x)), any_match, all_match and
/// none_match(a, x -> p(x)). The body is an ordinary cuDF expression over the
/// elements of every array of the batch laid end to end (the child column of
/// the lists column): the lambda parameter is the first column of the body's
/// input and each outer column the body captures follows it, replicated per
/// element by cudf::explode. The results are regrouped with the arrays'
/// offsets: transform makes them the elements of the result, filter keeps the
/// elements whose predicate is true (lists::apply_retention_mask) and the
/// matches reduce the predicate per array (cudf::segmented_reduce) with
/// Presto's semantics: any_match is true when an element matches, NULL when
/// none does and a predicate is NULL, false otherwise and for an empty array;
/// all_match(a, p) is NOT any_match(a, x -> NOT p(x)) and none_match is NOT
/// any_match. A NULL array gives NULL, and the elements it may still span
/// (the branch masking of if and switch nulls the rows a branch does not take
/// by their mask alone) are not evaluated. The array may be a column, a
/// computed array (split, array_constructor, another lambda call) or a
/// constant array, repeated for the batch. Lambdas of more than one parameter
/// (reduce, zip_with) and the functions over maps stay on the CPU.
///
/// Patch 100-lambdas: an array argument without rows gives a result without
/// rows at once, before the elements, the body or the offsets are touched. It
/// is the inner call of a nested lambda when the outer arrays of the batch
/// hold no element at all (telemetry G02787: ANY_MATCH(kw, k ->
/// ANY_MATCH(COALESCE(labels, ARRAY[]), l -> ...)) over keyword arrays a
/// FILTER(...) emptied): the inner array is a captured column exploded to no
/// row, which cuDF hands out as cudf::empty_like() builds it, with an offsets
/// child without rows whose offsets_begin() is null, and a column_view of
/// size() + 1 offsets over that pointer failed cuDF's "Null data pointer"
/// check.
///
/// Patch 102-lambdas: the exploded intermediate holds one row per element of
/// the batch's arrays, each the element and the captured columns, and the
/// body's temporaries are columns over every element too; a 512 MiB batch
/// (Patch 99 batching) of many-element arrays makes that tens of GB, and the
/// inner call of a nested lambda explodes the outer elements again (telemetry
/// G07321 and G09179, 48 to 50 s on the CPU before Patch 98, ran 250 to 340 s
/// on the GPU and died out of memory past the device cap and the host
/// failover). A batch whose arrays hold more elements in all than
/// CudfConfig::lambdaMaxExplodedElements, or whose exploded input would take
/// more than lambdaMaxExplodedBytes, is evaluated in row chunks cut from the
/// arrays' offsets on the host so that each chunk stays within both bounds (a
/// row whose array alone exceeds them forms a chunk of its own): every chunk
/// is a zero-copy cudf::slice of the arrays and of the captured columns,
/// exploded, evaluated and regrouped on its own (evalArrays()), and the chunk
/// results, BOOL8 or lists, are concatenated. The body is row-local, so the
/// results are those of the whole batch; a batch within the bounds runs in
/// one shot as before, and the inner call of a nested lambda chunks the outer
/// chunk's exploded rows by the same bounds.
class LambdaExpression : public CudfExpression {
 public:
  /// The lambda functions this evaluator runs.
  enum class Kind { kTransform, kFilter, kAnyMatch, kAllMatch, kNoneMatch };

  LambdaExpression() = default;

  /// True for a call of one of the five functions over an array, or a
  /// non-null constant array, and a lambda of one parameter, whose element
  /// type and result type cuDF holds. The body is checked on its own by
  /// canBeEvaluatedByCudf(), which descends into lambdas.
  static bool canEvaluate(const core::TypedExprPtr& expr);

  /// Compiles the array argument over 'inputRowSchema' and the body over the
  /// element and the captured input columns.
  static std::shared_ptr<LambdaExpression> create(
      const core::TypedExprPtr& expr,
      const RowTypePtr& inputRowSchema,
      memory::MemoryPool* pool,
      const core::QueryConfig& config);

  ColumnOrView eval(
      std::vector<cudf::column_view> inputColumnViews,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr,
      bool finalize = false) override;

  void close() override;

  void checkDeviceErrors(bool wait) override;

 private:
  // Patch 102-lambdas: the function over the arrays of 'listsView' (at least
  // one row, the elements of NULL arrays purged) with the captured input
  // columns 'captures' in bodySchema_ order, of the same row count: the
  // explode, the body and the regroup of a whole batch, or of one row chunk
  // of it, a cudf::slice of the batch's columns, whose results eval()
  // concatenates. The result is allocated from 'mr'.
  std::unique_ptr<cudf::column> evalArrays(
      const cudf::column_view& listsView,
      const std::vector<cudf::column_view>& captures,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr);

  // Reduces the predicate the body gave over the elements per array into the
  // match result, over the arrays' 'offsets'.
  std::unique_ptr<cudf::column> matchElements(
      const cudf::column_view& predicate,
      const cudf::column_view& offsets,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const;

  Kind kind_{Kind::kTransform};
  core::TypedExprPtr expr_;
  // The array argument compiled over the operator's input, or null for a
  // constant array, which constantArray_ then holds as a one-row vector and
  // constantArrayColumn_ on the device from the first batch on, until close().
  std::shared_ptr<CudfExpression> array_;
  VectorPtr constantArray_;
  std::unique_ptr<cudf::column> constantArrayColumn_;
  // The lambda body, compiled over bodySchema_: the lambda parameter first,
  // then the captured input columns in input order.
  std::shared_ptr<CudfExpression> body_;
  RowTypePtr bodySchema_;
  // Indices into the operator's input of the captured columns, in bodySchema_
  // order.
  std::vector<cudf::size_type> captureIndices_;
};

/// Patch 98-lambdas: coalesce(array, ARRAY[]), the form the telemetry queries
/// give an array that may be NULL before a lambda function, as in
/// any_match(coalesce(labels, CAST(ARRAY[] AS ARRAY(VARCHAR))), x -> ...): a
/// NULL array becomes the empty array. CoalesceFunction takes scalar results
/// only.
class CoalesceEmptyArrayFunction : public CudfFunction {
 public:
  /// True for coalesce(array expression, constant non-null empty array).
  static bool canEvaluate(const core::TypedExprPtr& expr);

  explicit CoalesceEmptyArrayFunction(const core::TypedExprPtr& expr);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;
};

/// Registers LambdaExpression with the expression evaluator registry; called
/// by ensureBuiltinExpressionEvaluatorsRegistered().
void registerLambdaEvaluator();

} // namespace facebook::velox::cudf_velox
