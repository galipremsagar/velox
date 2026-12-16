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

#include <optional>
#include <string>
#include <string_view>

namespace facebook::velox::cudf_velox::prestosql {

/// Patch 86: Presto's JSONPath dialect translated for cudf::get_json_object:
/// the CPU tokenizer (JsonPathTokenizer) reads the path, each key becomes
/// '.name' or "['name']" and each numeric index '[n]', after a leading '$'.
/// nullopt for paths the GPU cannot take: empty, wildcards, recursive
/// descent, a key with a quote or a backslash, a signed or oversized index,
/// anything the tokenizer rejects (the CPU raises or evaluates them).
std::optional<std::string> translateJsonPath(std::string_view prestoPath);

/// Patch 86: json_extract_scalar(json, constant path) -> VARCHAR with
/// Presto's semantics over cudf::get_json_object and jsonScalarFromTokens:
/// NULL for a missing path, an object or array value, the literal null, a
/// malformed document or escape; a string with its escapes decoded; a number
/// or boolean as written. 1,372 of the 15,809 telemetry queries (19.9k
/// production runs a day) kept their FilterProject on the CPU for it.
class JsonExtractScalarFunction : public CudfFunction {
 public:
  static bool canEvaluate(const core::TypedExprPtr& expr);

  explicit JsonExtractScalarFunction(const core::TypedExprPtr& expr);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

 private:
  std::string cudfPath_;
};

} // namespace facebook::velox::cudf_velox::prestosql
