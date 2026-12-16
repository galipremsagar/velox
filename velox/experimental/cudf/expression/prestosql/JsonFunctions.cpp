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

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/expression/AstUtils.h"
#include "velox/experimental/cudf/expression/prestosql/AotFunctionKernels.h"
#include "velox/experimental/cudf/expression/prestosql/JsonFunctions.h"

#include "velox/functions/prestosql/json/JsonPathTokenizer.h"

#include <cudf/json/json.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/strings_column_view.hpp>

#include <folly/String.h>

namespace facebook::velox::cudf_velox::prestosql {

namespace {

bool isIdentifier(std::string_view name) {
  if (name.empty()) {
    return false;
  }
  for (size_t i = 0; i < name.size(); ++i) {
    const unsigned char c = name[i];
    const bool alpha =
        (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
    const bool digit = c >= '0' && c <= '9';
    if (!(alpha || (digit && i > 0))) {
      return false;
    }
  }
  return true;
}

bool allDigits(std::string_view s) {
  if (s.empty() || s.size() > 9) {
    return false;
  }
  for (const char c : s) {
    if (c < '0' || c > '9') {
      return false;
    }
  }
  return true;
}

} // namespace

std::optional<std::string> translateJsonPath(std::string_view prestoPath) {
  const auto trimmed = folly::trimWhitespace(prestoPath);
  if (trimmed.empty()) {
    return std::nullopt;
  }
  functions::JsonPathTokenizer tokenizer;
  if (!tokenizer.reset(std::string_view(trimmed.data(), trimmed.size()))) {
    return std::nullopt;
  }
  std::string out = "$";
  size_t tokens = 0;
  while (tokenizer.hasNext()) {
    const auto token = tokenizer.getNext();
    if (!token.has_value()) {
      return std::nullopt;
    }
    ++tokens;
    using Selector = functions::JsonPathTokenizer::Selector;
    switch (token->selector) {
      case Selector::WILDCARD:
      case Selector::RECURSIVE:
        return std::nullopt;
      case Selector::KEY_OR_INDEX:
        if (allDigits(token->value)) {
          out += "[" + token->value + "]";
          break;
        }
        [[fallthrough]];
      case Selector::KEY: {
        const std::string& name = token->value;
        if (name == "*" || name.find('\'') != std::string::npos ||
            name.find('\\') != std::string::npos ||
            name.find('"') != std::string::npos) {
          return std::nullopt;
        }
        if (isIdentifier(name)) {
          out += "." + name;
        } else {
          out += "['" + name + "']";
        }
        break;
      }
    }
  }
  if (tokens == 0) {
    return std::nullopt;
  }
  return out;
}

bool JsonExtractScalarFunction::canEvaluate(const core::TypedExprPtr& expr) {
  if (expr->inputs().size() != 2 || !expr->type()->isVarchar()) {
    return false;
  }
  const auto& json = expr->inputs()[0];
  // JSON is a VARCHAR-kinded type; a constant document is folded on the CPU.
  if (json->isConstantKind() || json->type()->kind() != TypeKind::VARCHAR) {
    return false;
  }
  const auto path = constantVarcharValue(expr->inputs()[1]);
  if (!path.has_value()) {
    return false;
  }
  return translateJsonPath(std::string_view(path->data(), path->size()))
      .has_value();
}

JsonExtractScalarFunction::JsonExtractScalarFunction(
    const core::TypedExprPtr& expr) {
  VELOX_CHECK(
      canEvaluate(expr),
      "json_extract_scalar expression cannot be evaluated by "
      "JsonExtractScalarFunction");
  const auto path = constantVarcharValue(expr->inputs()[1]);
  cudfPath_ = *translateJsonPath(std::string_view(path->data(), path->size()));
}

ColumnOrView JsonExtractScalarFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK_EQ(
      inputColumns.size(), 1, "json_extract_scalar takes one column input");
  auto tempMr = get_temp_mr();
  cudf::string_scalar path(cudfPath_, true, stream, tempMr);
  cudf::get_json_object_options options;
  options.set_allow_single_quotes(false);
  // Keep the quotes and escapes: the kernel tells the JSON null from the
  // string "null" and decodes the escapes the way Presto does.
  options.set_strip_quotes_from_single_strings(false);
  options.set_missing_fields_as_nulls(false);
  auto tokens = cudf::get_json_object(
      cudf::strings_column_view(asView(inputColumns[0])),
      path,
      options,
      stream,
      tempMr);
  return aot::jsonScalarFromTokens(tokens->view(), stream, mr);
}

} // namespace facebook::velox::cudf_velox::prestosql
