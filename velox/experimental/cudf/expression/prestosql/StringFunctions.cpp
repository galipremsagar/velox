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

#include "velox/experimental/cudf/CudfConfig.h" // Patch 131
#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/expression/AstUtils.h"
#include "velox/experimental/cudf/expression/prestosql/StringFunctions.h"

#include "velox/common/base/Exceptions.h"
#include "velox/vector/SimpleVector.h"

#include <cudf/binaryop.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/convert/convert_integers.hpp>
#include <cudf/strings/extract.hpp>
#include <cudf/strings/find.hpp>
#include <cudf/strings/findall.hpp> // Patch 131
#include <cudf/strings/padding.hpp>
#include <cudf/strings/replace_re.hpp>
#include <cudf/strings/split/split.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>

#include <algorithm>
#include <cstring>
#include <exception>

namespace facebook::velox::cudf_velox::prestosql {

// Patch 131: the one-argument form reads the class-hyphen switch.
std::optional<TranslatedRegex> translateJavaRegex(std::string_view in) {
  return translateJavaRegex(
      in, CudfConfig::getInstance().regexClassEscapedHyphenEnabled);
}

// Patch 69, moved here by patch 98-strings (see the header). Patch 131: the
// 'classHyphen' rule of the escape branch.
std::optional<TranslatedRegex> translateJavaRegex(
    std::string_view in,
    bool classHyphen) {
  TranslatedRegex out;
  size_t i = 0;
  if (in.rfind("(?i)", 0) == 0) {
    out.flags = cudf::strings::regex_flags::IGNORECASE;
    i = 4;
  }
  bool inClass = false;
  for (; i < in.size(); ++i) {
    const char c = in[i];
    if (c == '\\') {
      if (++i >= in.size()) {
        return std::nullopt;
      }
      const char e = in[i];
      if (std::strchr("dDwWsS", e) != nullptr) {
        out.pattern += '\\';
        out.pattern += e;
      } else if (!inClass && std::strchr("bBA", e) != nullptr) {
        out.pattern += '\\';
        out.pattern += e;
      } else if (!inClass && e == 'z') {
        out.pattern += "\\Z";
      } else if (std::strchr(".*+?()[]{}|^$\\", e) != nullptr) {
        out.pattern += '\\';
        out.pattern += e;
      } else if (classHyphen && inClass && e == '-') { // Patch 131
        // Patch 131: cuDF reads an escaped '-' inside a class as the literal
        // Patch 131: hyphen (regcomp.cpp build_cclass), as RE2 does.
        out.pattern += "\\-"; // Patch 131
      } else if (
          (!inClass && e == '-') ||
          std::strchr("_/@:,=!#%&'\"<>~` ", e) != nullptr) {
        out.pattern += e; // Java: an escaped punctuation character is itself.
      } else {
        return std::nullopt;
      }
      continue;
    }
    if (inClass) {
      if (c == '[') {
        return std::nullopt; // nested or POSIX class
      }
      if (c == '&' && i + 1 < in.size() && in[i + 1] == '&') {
        return std::nullopt; // class intersection
      }
      if (c == ']') {
        inClass = false;
      }
      out.pattern += c;
      continue;
    }
    switch (c) {
      case '[':
        inClass = true;
        out.pattern += c;
        if (i + 1 < in.size() && in[i + 1] == '^') {
          out.pattern += '^';
          ++i;
        }
        if (i + 1 < in.size() && in[i + 1] == ']') {
          return std::nullopt; // a literal ']' first: not in cuDF's dialect
        }
        break;
      case '(':
        if (i + 1 < in.size() && in[i + 1] == '?') {
          if (i + 2 < in.size() && in[i + 2] == ':') {
            out.pattern += "(?:";
            i += 2;
          } else {
            return std::nullopt; // look-around, flags, named groups
          }
        } else {
          out.pattern += c;
        }
        break;
      case '*':
      case '+':
      case '?':
      case '}':
        out.pattern += c;
        if (i + 1 < in.size() && (in[i + 1] == '+' || in[i + 1] == '?')) {
          return std::nullopt; // possessive or lazy quantifier
        }
        break;
      case '$':
        // Patch 98-strings: cuDF's '$' also matches before a final newline
        // (as Java's does); RE2 on the CPU matches '$' at the end of the text
        // only, which is cuDF's \Z.
        out.pattern += "\\Z";
        break;
      default:
        out.pattern += c;
    }
  }
  if (inClass || out.pattern.empty()) {
    return std::nullopt;
  }
  return out;
}

namespace {

// Patch 98-strings: a recursive-descent reader of the dialect
// translateJavaRegex() emits, for analyzeTranslatedRegex(). Each method
// returns whether what it read can match the empty string; anything it does
// not expect sets failed_, and the caller keeps the expression on the CPU.
class RegexAnalyzer {
 public:
  explicit RegexAnalyzer(std::string_view pattern) : pattern_(pattern) {}

  RegexShape run() {
    RegexShape shape;
    shape.groupMandatory.push_back(true); // the whole match
    const bool nullable = alternation(shape);
    if (failed_ || pos_ != pattern_.size()) {
      return RegexShape{};
    }
    shape.parsed = true;
    shape.canMatchEmpty = nullable;
    return shape;
  }

 private:
  // The groups opened since 'firstGroup' are not captured by every match.
  static void markOptional(RegexShape& shape, size_t firstGroup) {
    for (size_t g = firstGroup; g < shape.groupMandatory.size(); ++g) {
      shape.groupMandatory[g] = false;
    }
  }

  bool alternation(RegexShape& shape) {
    const size_t firstGroup = shape.groupMandatory.size();
    bool nullable = false;
    size_t branches = 0;
    while (true) {
      const bool branchNullable = sequence(shape);
      if (failed_) {
        return true;
      }
      nullable = nullable || branchNullable;
      ++branches;
      if (pos_ < pattern_.size() && pattern_[pos_] == '|') {
        ++pos_;
        continue;
      }
      break;
    }
    if (branches > 1) {
      markOptional(shape, firstGroup);
    }
    return nullable;
  }

  bool sequence(RegexShape& shape) {
    bool nullable = true; // the empty sequence
    while (pos_ < pattern_.size() && pattern_[pos_] != '|' &&
           pattern_[pos_] != ')') {
      const size_t firstGroup = shape.groupMandatory.size();
      const bool atomNullable = atom(shape);
      if (failed_) {
        return true;
      }
      bool zeroRepetitions = false;
      if (pos_ < pattern_.size()) {
        const char q = pattern_[pos_];
        if (q == '*' || q == '?') {
          zeroRepetitions = true;
          ++pos_;
        } else if (q == '+') {
          ++pos_;
        } else if (q == '{') {
          // {n}, {n,} or {n,m}; anything else is not a quantifier here.
          size_t j = pos_ + 1;
          int64_t minimum = 0;
          bool digits = false;
          while (j < pattern_.size() && isDigit(pattern_[j])) {
            minimum = std::min<int64_t>(
                minimum * 10 + (pattern_[j] - '0'), 1'000'000);
            digits = true;
            ++j;
          }
          if (!digits) {
            failed_ = true;
            return true;
          }
          if (j < pattern_.size() && pattern_[j] == ',') {
            ++j;
            while (j < pattern_.size() && isDigit(pattern_[j])) {
              ++j;
            }
          }
          if (j >= pattern_.size() || pattern_[j] != '}') {
            failed_ = true;
            return true;
          }
          pos_ = j + 1;
          zeroRepetitions = minimum == 0;
        }
      }
      if (zeroRepetitions) {
        markOptional(shape, firstGroup);
      }
      nullable = nullable && (atomNullable || zeroRepetitions);
    }
    return nullable;
  }

  bool atom(RegexShape& shape) {
    const char c = pattern_[pos_];
    switch (c) {
      case '(': {
        ++pos_;
        if (pos_ + 1 < pattern_.size() && pattern_[pos_] == '?' &&
            pattern_[pos_ + 1] == ':') {
          pos_ += 2;
        } else {
          shape.groupMandatory.push_back(true);
        }
        const bool inner = alternation(shape);
        if (failed_) {
          return true;
        }
        if (pos_ >= pattern_.size() || pattern_[pos_] != ')') {
          failed_ = true;
          return true;
        }
        ++pos_;
        return inner;
      }
      case '[': {
        // The translation admits no nested class and no leading ']'.
        ++pos_;
        if (pos_ < pattern_.size() && pattern_[pos_] == '^') {
          ++pos_;
        }
        while (pos_ < pattern_.size() && pattern_[pos_] != ']') {
          if (pattern_[pos_] == '\\') {
            ++pos_;
          }
          ++pos_;
        }
        if (pos_ >= pattern_.size()) {
          failed_ = true;
          return true;
        }
        ++pos_;
        return false;
      }
      case '\\': {
        ++pos_;
        if (pos_ >= pattern_.size()) {
          failed_ = true;
          return true;
        }
        const char e = pattern_[pos_++];
        // The zero-width assertions; every other escape takes a character.
        return e == 'b' || e == 'B' || e == 'A' || e == 'Z' || e == 'z';
      }
      case '^':
      case '$':
        ++pos_;
        return true;
      case '*':
      case '+':
      case '?':
      case '{':
      case '}':
      case ')':
        // A quantifier without an atom, a brace outside a quantifier, an
        // unbalanced parenthesis.
        failed_ = true;
        return true;
      default: {
        // A literal character or '.'. Patch 98-strings: a multi-byte UTF-8
        // literal is one atom, so that a quantifier after it applies to the
        // whole character ("\xc3\xa9?" can match the empty string).
        const bool multiByte = (static_cast<unsigned char>(c) & 0xC0) == 0xC0;
        ++pos_;
        while (multiByte && pos_ < pattern_.size() &&
               (static_cast<unsigned char>(pattern_[pos_]) & 0xC0) == 0x80) {
          ++pos_;
        }
        return false;
      }
    }
  }

  static bool isDigit(char c) {
    return c >= '0' && c <= '9';
  }

  std::string_view pattern_;
  size_t pos_{0};
  bool failed_{false};
};

// Patch 82's constantIntegralValue() of PrestoFunctions.cpp, private there:
// the non-null value of a constant BIGINT, INTEGER, SMALLINT or TINYINT.
std::optional<int64_t> constantIntegerValue(const core::TypedExprPtr& expr) {
  if (expr == nullptr || !expr->isConstantKind()) {
    return std::nullopt;
  }
  const auto* constExpr = expr->asUnchecked<core::ConstantTypedExpr>();
  const auto kind = constExpr->type()->kind();
  if (constExpr->hasValueVector()) {
    const auto& vector = constExpr->valueVector();
    if (vector->isNullAt(0)) {
      return std::nullopt;
    }
    switch (kind) {
      case TypeKind::BIGINT:
        return vector->as<SimpleVector<int64_t>>()->valueAt(0);
      case TypeKind::INTEGER:
        return vector->as<SimpleVector<int32_t>>()->valueAt(0);
      case TypeKind::SMALLINT:
        return vector->as<SimpleVector<int16_t>>()->valueAt(0);
      case TypeKind::TINYINT:
        return vector->as<SimpleVector<int8_t>>()->valueAt(0);
      default:
        return std::nullopt;
    }
  }
  const auto& value = constExpr->value();
  if (value.isNull()) {
    return std::nullopt;
  }
  switch (kind) {
    case TypeKind::BIGINT:
      return value.value<TypeKind::BIGINT>();
    case TypeKind::INTEGER:
      return value.value<TypeKind::INTEGER>();
    case TypeKind::SMALLINT:
      return value.value<TypeKind::SMALLINT>();
    case TypeKind::TINYINT:
      return value.value<TypeKind::TINYINT>();
    default:
      return std::nullopt;
  }
}

// True for a plain VARCHAR expression that is not a constant: the string
// argument the functions here take a column for.
bool isVarcharColumn(const core::TypedExprPtr& expr) {
  return !expr->isConstantKind() && expr->type()->isVarchar();
}

// The regex program for 'pattern', or nullptr when cuDF rejects what the
// translation produced (the CPU evaluates the expression then).
std::unique_ptr<cudf::strings::regex_program> tryCreateRegexProgram(
    const std::string& pattern,
    cudf::strings::regex_flags flags,
    cudf::strings::capture_groups capture) {
  try {
    return cudf::strings::regex_program::create(pattern, flags, capture);
  } catch (const std::exception&) {
    return nullptr;
  }
}

// The translated constant pattern of 'expr' (inputs()[1]) with its shape,
// or nullopt when the pattern is not a non-null constant, is outside the
// dialect or is not understood by the analyzer.
struct AnalyzedPattern {
  TranslatedRegex regex;
  RegexShape shape;
};

std::optional<AnalyzedPattern> analyzeConstantPattern(
    const core::TypedExprPtr& patternExpr) {
  const auto pattern = constantVarcharValue(patternExpr);
  if (!pattern.has_value()) {
    return std::nullopt;
  }
  auto translated =
      translateJavaRegex(std::string_view(pattern->data(), pattern->size()));
  if (!translated.has_value()) {
    return std::nullopt;
  }
  auto shape = analyzeTranslatedRegex(translated->pattern);
  if (!shape.parsed) {
    return std::nullopt;
  }
  return AnalyzedPattern{std::move(*translated), std::move(shape)};
}

// What RegexpExtractFunction compiles and extracts: the pattern (wrapped in
// a group of its own for Presto's group 0) and the 0-based group of it.
struct ExtractPlan {
  TranslatedRegex regex;
  cudf::size_type group{0};
};

std::optional<ExtractPlan> planRegexpExtract(const core::TypedExprPtr& expr) {
  const auto& inputs = expr->inputs();
  if ((inputs.size() != 2 && inputs.size() != 3) ||
      !expr->type()->isVarchar() || !isVarcharColumn(inputs[0])) {
    return std::nullopt;
  }
  auto analyzed = analyzeConstantPattern(inputs[1]);
  if (!analyzed.has_value()) {
    return std::nullopt;
  }
  int64_t group = 0;
  if (inputs.size() == 3) {
    const auto value = constantIntegerValue(inputs[2]);
    if (!value.has_value()) {
      return std::nullopt;
    }
    group = *value;
  }
  const int64_t groupCount =
      static_cast<int64_t>(analyzed->shape.groupMandatory.size()) - 1;
  if (group < 0 || group > groupCount) {
    return std::nullopt; // the CPU raises "No group N in regex"
  }
  if (group > 0 &&
      !analyzed->shape.groupMandatory[static_cast<size_t>(group)]) {
    return std::nullopt; // NULL on the GPU, '' on the CPU when not captured
  }
  ExtractPlan plan;
  plan.regex = std::move(analyzed->regex);
  int64_t expectedGroups = groupCount;
  if (group == 0) {
    plan.regex.pattern = "(" + plan.regex.pattern + ")";
    plan.group = 0;
    ++expectedGroups;
  } else {
    plan.group = static_cast<cudf::size_type>(group - 1);
  }
  // cuDF must count the groups as the analyzer did.
  auto program = tryCreateRegexProgram(
      plan.regex.pattern,
      plan.regex.flags,
      cudf::strings::capture_groups::EXTRACT);
  if (program == nullptr ||
      static_cast<int64_t>(program->groups_count()) != expectedGroups) {
    return std::nullopt;
  }
  return plan;
}

// Java's replacement template (prepareRegexpReplaceReplacement() on the CPU)
// in cuDF's: "$d" (one digit, as RE2 reads it, d at most 'groupCount')
// becomes "${d}", every other character is itself. A backslash (an escape
// with different rules on each side), a "${...}" reference (the CPU knows
// named groups only, and the translation takes no named group) and a "$"
// before anything else give nullopt.
std::optional<std::string> translateJavaReplacement(
    std::string_view in,
    int64_t groupCount,
    bool& hasBackrefs) {
  std::string out;
  hasBackrefs = false;
  for (size_t i = 0; i < in.size(); ++i) {
    const char c = in[i];
    if (c == '\\') {
      return std::nullopt;
    }
    if (c != '$') {
      out += c;
      continue;
    }
    if (i + 1 >= in.size() || in[i + 1] < '0' || in[i + 1] > '9') {
      return std::nullopt;
    }
    const int64_t group = in[i + 1] - '0';
    if (group > groupCount) {
      // RE2::GlobalReplace on the CPU makes no replacement at all for a
      // template that refers to a group the pattern lacks (the string stays
      // as it is, no error); the CPU keeps that case.
      return std::nullopt;
    }
    out += "${";
    out += in[i + 1];
    out += '}';
    hasBackrefs = true;
    ++i;
  }
  return out;
}

struct ReplacePlan {
  TranslatedRegex regex;
  std::string replacement;
  bool hasBackrefs{false};
};

std::optional<ReplacePlan> planRegexpReplace(const core::TypedExprPtr& expr) {
  const auto& inputs = expr->inputs();
  if ((inputs.size() != 2 && inputs.size() != 3) ||
      !expr->type()->isVarchar() || !isVarcharColumn(inputs[0])) {
    return std::nullopt;
  }
  auto analyzed = analyzeConstantPattern(inputs[1]);
  if (!analyzed.has_value() || analyzed->shape.canMatchEmpty) {
    return std::nullopt;
  }
  const int64_t groupCount =
      static_cast<int64_t>(analyzed->shape.groupMandatory.size()) - 1;
  ReplacePlan plan;
  plan.regex = std::move(analyzed->regex);
  if (inputs.size() == 3) {
    const auto replacement = constantVarcharValue(inputs[2]);
    if (!replacement.has_value()) {
      return std::nullopt;
    }
    auto translated = translateJavaReplacement(
        std::string_view(replacement->data(), replacement->size()),
        groupCount,
        plan.hasBackrefs);
    if (!translated.has_value()) {
      return std::nullopt;
    }
    plan.replacement = std::move(*translated);
  }
  auto program = tryCreateRegexProgram(
      plan.regex.pattern,
      plan.regex.flags,
      plan.hasBackrefs ? cudf::strings::capture_groups::EXTRACT
                       : cudf::strings::capture_groups::NON_CAPTURE);
  if (program == nullptr ||
      (plan.hasBackrefs &&
       static_cast<int64_t>(program->groups_count()) != groupCount)) {
    return std::nullopt;
  }
  return plan;
}

} // namespace

// Patch 131: see the header; the helpers above are the anonymous
// namespace's, visible here in the same translation unit.
std::optional<ExtractAllPlan> planRegexpExtractAll(
    const core::TypedExprPtr& expr,
    bool ignoreSwitch) {
  if (!ignoreSwitch && !CudfConfig::getInstance().regexpExtractAllEnabled) {
    return std::nullopt;
  }
  const auto& inputs = expr->inputs();
  if ((inputs.size() != 2 && inputs.size() != 3) ||
      !expr->type()->isArray() ||
      !expr->type()->asArray().elementType()->isVarchar() ||
      !isVarcharColumn(inputs[0])) {
    return std::nullopt;
  }
  auto analyzed = analyzeConstantPattern(inputs[1]);
  if (!analyzed.has_value() || analyzed->shape.canMatchEmpty) {
    return std::nullopt; // the empty-match advance differs
  }
  int64_t group = 0;
  if (inputs.size() == 3) {
    const auto value = constantIntegerValue(inputs[2]);
    if (!value.has_value()) {
      return std::nullopt; // a group column: the CPU raises per row
    }
    group = *value;
  }
  const int64_t groupCount =
      static_cast<int64_t>(analyzed->shape.groupMandatory.size()) - 1;
  if (group < 0 || group > groupCount) {
    return std::nullopt; // the CPU raises "No group N in regex"
  }
  ExtractAllPlan plan;
  plan.regex = std::move(analyzed->regex);
  if (group == 0) {
    // The whole matches: findall takes a program without captures. A
    // pattern cuDF rejects (a counted repeat above 999) stays on the CPU.
    plan.program = tryCreateRegexProgram(
        plan.regex.pattern,
        plan.regex.flags,
        cudf::strings::capture_groups::NON_CAPTURE);
    if (plan.program == nullptr) {
      return std::nullopt;
    }
    return plan;
  }
  // One group that every match captures: findall with one capture group
  // returns it per match (one_capture_fn). An optional group would be ''
  // there and NULL on the CPU; two or more groups need a strided gather
  // (a later item).
  if (groupCount != 1 || !analyzed->shape.groupMandatory[1]) {
    return std::nullopt;
  }
  plan.program = tryCreateRegexProgram(
      plan.regex.pattern,
      plan.regex.flags,
      cudf::strings::capture_groups::EXTRACT);
  // cuDF must count the group as the analyzer did.
  if (plan.program == nullptr || plan.program->groups_count() != 1) {
    return std::nullopt;
  }
  return plan;
}

RegexShape analyzeTranslatedRegex(std::string_view pattern) {
  return RegexAnalyzer(pattern).run();
}

// StrposFunction -------------------------------------------------------------

bool StrposFunction::canEvaluate(const core::TypedExprPtr& expr) {
  if (expr->inputs().size() != 2 || !expr->type()->isBigint() ||
      expr->type()->isDecimal()) {
    return false;
  }
  const auto& string = expr->inputs()[0];
  const auto& substring = expr->inputs()[1];
  if (!isVarcharColumn(string) || !substring->type()->isVarchar()) {
    return false;
  }
  // A NULL constant substring gives NULL on every row; the CPU keeps it.
  return !substring->isConstantKind() ||
      constantVarcharValue(substring).has_value();
}

StrposFunction::StrposFunction(const core::TypedExprPtr& expr) {
  VELOX_CHECK(
      canEvaluate(expr),
      "strpos expression cannot be evaluated by prestosql::StrposFunction");
  const auto& substring = expr->inputs()[1];
  if (substring->isConstantKind()) {
    constantSubstring_ = true;
    substring_ = std::string(*constantVarcharValue(substring));
  }
}

ColumnOrView StrposFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  // The constant substring is not among the input columns.
  VELOX_CHECK_EQ(
      inputColumns.size(),
      constantSubstring_ ? 1 : 2,
      "strpos: unexpected number of column inputs");
  auto tempMr = get_temp_mr();
  const cudf::strings_column_view strings(asView(inputColumns[0]));
  // The 0-based code point position, -1 when absent (0 for an empty
  // substring, as Presto's 1 after the shift); NULL where either side is.
  std::unique_ptr<cudf::column> found;
  if (constantSubstring_) {
    cudf::string_scalar target(substring_, true, stream, tempMr);
    found = cudf::strings::find(strings, target, 0, -1, stream, tempMr);
  } else {
    found = cudf::strings::find(
        strings,
        cudf::strings_column_view(asView(inputColumns[1])),
        0,
        stream,
        tempMr);
  }
  // Presto's position is 1-based and BIGINT.
  auto wide = cudf::cast(
      found->view(), cudf::data_type{cudf::type_id::INT64}, stream, tempMr);
  cudf::numeric_scalar<int64_t> one(1, true, stream, tempMr);
  return cudf::binary_operation(
      wide->view(),
      one,
      cudf::binary_operator::ADD,
      cudf::data_type{cudf::type_id::INT64},
      stream,
      mr);
}

// RegexpExtractFunction ------------------------------------------------------

bool RegexpExtractFunction::canEvaluate(const core::TypedExprPtr& expr) {
  return planRegexpExtract(expr).has_value();
}

RegexpExtractFunction::RegexpExtractFunction(const core::TypedExprPtr& expr) {
  auto plan = planRegexpExtract(expr);
  VELOX_CHECK(
      plan.has_value(),
      "regexp_extract expression cannot be evaluated by "
      "prestosql::RegexpExtractFunction");
  program_ = cudf::strings::regex_program::create(
      plan->regex.pattern,
      plan->regex.flags,
      cudf::strings::capture_groups::EXTRACT);
  group_ = plan->group;
}

ColumnOrView RegexpExtractFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK_EQ(
      inputColumns.size(), 1, "regexp_extract takes one column input");
  // NULL where the string is NULL or has no match.
  return cudf::strings::extract_single(
      cudf::strings_column_view(asView(inputColumns[0])),
      *program_,
      group_,
      stream,
      mr);
}

// RegexpExtractAllFunction ---------------------------------------------------
// Patch 131.

bool RegexpExtractAllFunction::canEvaluate(const core::TypedExprPtr& expr) {
  return planRegexpExtractAll(expr, /*ignoreSwitch=*/false).has_value();
}

RegexpExtractAllFunction::RegexpExtractAllFunction(
    const core::TypedExprPtr& expr) {
  auto plan = planRegexpExtractAll(expr, /*ignoreSwitch=*/false);
  VELOX_CHECK(
      plan.has_value(),
      "regexp_extract_all expression cannot be evaluated by "
      "prestosql::RegexpExtractAllFunction");
  // Compiled once, in the plan.
  program_ = std::move(plan->program);
}

ColumnOrView RegexpExtractAllFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK_EQ(
      inputColumns.size(), 1, "regexp_extract_all takes one column input");
  // An empty list for a row without a match, NULL for a NULL row (findall.cu
  // make_lists_column with the input's null mask).
  return cudf::strings::findall(
      cudf::strings_column_view(asView(inputColumns[0])),
      *program_,
      stream,
      mr);
}

// RegexpReplaceFunction ------------------------------------------------------

bool RegexpReplaceFunction::canEvaluate(const core::TypedExprPtr& expr) {
  return planRegexpReplace(expr).has_value();
}

RegexpReplaceFunction::RegexpReplaceFunction(const core::TypedExprPtr& expr) {
  auto plan = planRegexpReplace(expr);
  VELOX_CHECK(
      plan.has_value(),
      "regexp_replace expression cannot be evaluated by "
      "prestosql::RegexpReplaceFunction");
  hasBackrefs_ = plan->hasBackrefs;
  replacement_ = std::move(plan->replacement);
  program_ = cudf::strings::regex_program::create(
      plan->regex.pattern,
      plan->regex.flags,
      hasBackrefs_ ? cudf::strings::capture_groups::EXTRACT
                   : cudf::strings::capture_groups::NON_CAPTURE);
}

ColumnOrView RegexpReplaceFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK_EQ(
      inputColumns.size(), 1, "regexp_replace takes one column input");
  const cudf::strings_column_view strings(asView(inputColumns[0]));
  if (hasBackrefs_) {
    return cudf::strings::replace_with_backrefs(
        strings, *program_, replacement_, stream, mr);
  }
  auto tempMr = get_temp_mr();
  cudf::string_scalar replacement(replacement_, true, stream, tempMr);
  // Every match (no count), as Presto replaces.
  return cudf::strings::replace_re(
      strings, *program_, replacement, std::nullopt, stream, mr);
}

// ToHexBigEndian64Function ---------------------------------------------------

bool ToHexBigEndian64Function::canEvaluate(const core::TypedExprPtr& expr) {
  if (expr->inputs().size() != 1 || !expr->type()->isVarchar()) {
    return false;
  }
  const auto& value = expr->inputs()[0];
  // The plain BIGINT only: Type::isBigint() is true for every BIGINT-kind
  // type (a short DECIMAL, TIME, the intervals, TIMESTAMP WITH TIME ZONE), as
  // patch 66 gates the casts.
  return !value->isConstantKind() && value->type()->isBigint() &&
      isPlainType(value->type());
}

ToHexBigEndian64Function::ToHexBigEndian64Function(
    const core::TypedExprPtr& expr) {
  VELOX_CHECK(
      canEvaluate(expr),
      "to_hex_big_endian_64 expression cannot be evaluated by "
      "prestosql::ToHexBigEndian64Function");
}

ColumnOrView ToHexBigEndian64Function::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK_EQ(
      inputColumns.size(), 1, "to_hex_big_endian_64 takes one column input");
  auto tempMr = get_temp_mr();
  // Upper-case hex digits of the big-endian bytes, the leading zero bytes
  // dropped ('1B' for 27, 'FFFFFFFFFFFFFFFF' for -1); Presto prints all 8.
  auto hex = cudf::strings::integers_to_hex(
      asView(inputColumns[0]), stream, tempMr);
  return cudf::strings::zfill(
      cudf::strings_column_view(hex->view()), 16, stream, mr);
}

// SplitToArrayFunction -------------------------------------------------------

bool SplitToArrayFunction::canEvaluate(const core::TypedExprPtr& expr) {
  if (expr->inputs().size() != 2 || !expr->type()->isArray() ||
      !expr->type()->asArray().elementType()->isVarchar()) {
    return false;
  }
  if (!isVarcharColumn(expr->inputs()[0])) {
    return false;
  }
  const auto delimiter = constantVarcharValue(expr->inputs()[1]);
  return delimiter.has_value() && delimiter->size() > 0;
}

SplitToArrayFunction::SplitToArrayFunction(const core::TypedExprPtr& expr) {
  VELOX_CHECK(
      canEvaluate(expr),
      "split expression cannot be evaluated by "
      "prestosql::SplitToArrayFunction");
  delimiter_ = std::string(*constantVarcharValue(expr->inputs()[1]));
}

ColumnOrView SplitToArrayFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK_EQ(inputColumns.size(), 1, "split takes one column input");
  auto tempMr = get_temp_mr();
  cudf::string_scalar delimiter(delimiter_, true, stream, tempMr);
  // No limit: every field, the empty string one empty field.
  return cudf::strings::split_record(
      cudf::strings_column_view(asView(inputColumns[0])),
      delimiter,
      -1,
      stream,
      mr);
}

} // namespace facebook::velox::cudf_velox::prestosql
