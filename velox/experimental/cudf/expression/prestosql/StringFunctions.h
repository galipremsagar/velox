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

#include <cudf/strings/regex/flags.hpp>
#include <cudf/strings/regex/regex_program.hpp>
#include <cudf/types.hpp>

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace facebook::velox::cudf_velox::prestosql {

/// Patch 69: a Java regular expression translated for cuDF's engine, which
/// evaluates these patterns as Java does: literal characters and escaped
/// punctuation, the classes \d \w \s and their negations, bracket classes with
/// ranges, the quantifiers * + ? {n,m}, alternation, plain and non-capturing
/// groups, the anchors ^ $ \b \B \A \z, and a leading (?i). Back-references,
/// look-around, lazy and possessive quantifiers, \p{...}, \Q...\E, POSIX
/// classes, class intersections and other flags stay on the CPU (nullopt).
/// Patch 98-strings: moved here from PrestoFunctions.cpp so that
/// regexp_extract and regexp_replace share it with regexp_like; '$' is
/// emitted as cuDF's \Z, the end of the text only, as RE2 on the CPU reads
/// '$' (cuDF's own '$' also matches before a final newline).
struct TranslatedRegex {
  std::string pattern;
  cudf::strings::regex_flags flags{cudf::strings::regex_flags::DEFAULT};
};

/// Patch 131: the one-argument form follows the process switch
/// cudf.regex_class_escaped_hyphen_enabled (CudfConfig.h) for the rule
/// below; the two-argument form sets it: with 'classHyphen' an escaped
/// hyphen inside a bracket class ("[\s_\-]") is emitted as "\-", which
/// cuDF's class parser (regcomp.cpp build_cclass) reads as the literal
/// hyphen, as RE2 does on the CPU; without it the pattern is refused as
/// before Patch 131. patch131DeclineReason() (ExpressionEvaluator.cpp)
/// calls both forms to tell the switch's refusal from the dialect's.
std::optional<TranslatedRegex> translateJavaRegex(std::string_view in);
/// Patch 131 (review): the two-argument form (the rule above).
std::optional<TranslatedRegex> translateJavaRegex(
    std::string_view in,
    bool classHyphen);

/// Patch 98-strings: the structure of a translated pattern that decides
/// whether the GPU gives the CPU's result for regexp_replace and
/// regexp_extract. cuDF's engine takes an empty match right after a
/// non-empty one where RE2 (the CPU) skips it, so regexp_replace declines a
/// pattern that can match the empty string; and cuDF gives NULL for a
/// capture group a match did not take where the CPU gives '', so
/// regexp_extract takes a group only when every match captures it.
struct RegexShape {
  /// False when the pattern is outside the shapes analyzed; the other fields
  /// are then meaningless and the caller keeps the expression on the CPU.
  bool parsed{false};
  /// True when some match of the pattern can be the empty string.
  bool canMatchEmpty{true};
  /// One entry per capture group in the order of its opening parenthesis,
  /// entry 0 standing for the whole match: true when every match of the
  /// pattern makes the group participate (it is under no alternation and no
  /// quantifier that allows zero repetitions).
  std::vector<bool> groupMandatory;
};

RegexShape analyzeTranslatedRegex(std::string_view pattern);

/// Patch 98-strings: strpos(string, substring) -> BIGINT, the 1-based code
/// point position of the first occurrence of substring, 0 when absent, 1 for
/// an empty substring, NULL when either side is (cudf::strings::find + 1).
/// The substring may be a column or a non-null constant; the three-argument
/// instance form stays on the CPU. 30 of the 15,809 telemetry queries kept
/// their FilterProject on the CPU for it.
class StrposFunction : public CudfFunction {
 public:
  static bool canEvaluate(const core::TypedExprPtr& expr);

  explicit StrposFunction(const core::TypedExprPtr& expr);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

 private:
  bool constantSubstring_{false};
  std::string substring_;
};

/// Patch 98-strings: regexp_extract(string, constant pattern[, constant
/// group]) -> VARCHAR with Presto's semantics: the first match's capture
/// group (the whole match without a group or for group 0), NULL for a NULL
/// string or no match. The pattern goes through translateJavaRegex(); the
/// group must exist (the CPU raises otherwise) and be one every match
/// captures (see RegexShape). 83 telemetry queries kept their FilterProject
/// on the CPU for it.
class RegexpExtractFunction : public CudfFunction {
 public:
  static bool canEvaluate(const core::TypedExprPtr& expr);

  explicit RegexpExtractFunction(const core::TypedExprPtr& expr);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

 private:
  std::unique_ptr<cudf::strings::regex_program> program_;
  // The 0-based index of the group in program_ (the whole pattern is wrapped
  // in a group of its own for Presto's group 0).
  cudf::size_type group_{0};
};

/// Patch 131: what RegexpExtractAllFunction runs: the translated pattern and
/// the program compiled from it, NON_CAPTURE for group 0 (the whole matches)
/// or EXTRACT for group 1 (the capture per match). The program moves into
/// the function, so nothing is compiled twice and the constructor cannot
/// throw.
struct ExtractAllPlan {
  TranslatedRegex regex;
  std::unique_ptr<cudf::strings::regex_program> program;
};

/// Patch 131: the plan of a regexp_extract_all node, nullopt for a shape the
/// GPU does not give exactly or a pattern cuDF rejects (the rules in the
/// class comment below). 'ignoreSwitch' skips the line that reads
/// cudf.regexp_extract_all_enabled and nothing else: the switch-blind probe
/// of patch131DeclineReason() (ExpressionEvaluator.cpp).
std::optional<ExtractAllPlan> planRegexpExtractAll(
    const core::TypedExprPtr& expr,
    bool ignoreSwitch);

/// Patch 131: regexp_extract_all(string, constant pattern[, constant group])
/// -> ARRAY(VARCHAR): every match of the pattern in the string (group 0: two
/// arguments or ", 0"), or the capture of a one-group pattern every match
/// takes (group 1); an EMPTY array for a string without a match and NULL for
/// a NULL string, as Re2Functions.cpp re2ExtractAll gives;
/// cudf::strings::findall has exactly these list semantics. The pattern goes
/// through translateJavaRegex() and may not match the empty string (see
/// RegexShape: the engines advance differently past one); a group the CPU
/// would reject stays on the CPU and raises there; a pattern with two or
/// more groups asked for a group stays on the CPU (no strided gather here);
/// a pattern cuDF rejects stays on the CPU (compiled at plan time).
/// cudf.regexp_extract_all_enabled.
class RegexpExtractAllFunction : public CudfFunction {
 public:
  static bool canEvaluate(const core::TypedExprPtr& expr);

  explicit RegexpExtractAllFunction(const core::TypedExprPtr& expr);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

 private:
  // NON_CAPTURE for group 0, EXTRACT for group 1; moved from the plan.
  std::unique_ptr<cudf::strings::regex_program> program_;
};

/// Patch 98-strings: regexp_replace(string, constant pattern[, constant
/// replacement]) -> VARCHAR: every match replaced (removed without a
/// replacement), NULL for a NULL string. The pattern goes through
/// translateJavaRegex() and may not match the empty string (see RegexShape);
/// the replacement is literal text with "$d" references to the groups the
/// pattern has (one digit, as RE2 reads them on the CPU); a backslash, a
/// "${...}" reference or a "$" before anything else stays on the CPU. 82
/// telemetry queries kept their FilterProject on the CPU for it.
class RegexpReplaceFunction : public CudfFunction {
 public:
  static bool canEvaluate(const core::TypedExprPtr& expr);

  explicit RegexpReplaceFunction(const core::TypedExprPtr& expr);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

 private:
  std::unique_ptr<cudf::strings::regex_program> program_;
  // Literal text, or cuDF's template with ${d} references when
  // hasBackrefs_.
  std::string replacement_;
  bool hasBackrefs_{false};
};

/// Patch 98-strings: to_hex_big_endian_64(BIGINT) -> VARCHAR, the GPU form
/// simplifyForCudf() gives to_hex(to_big_endian_64(x)): the 16 upper-case hex
/// digits of the value's big-endian bytes (cudf::strings::integers_to_hex,
/// which drops leading zero bytes, padded back to 16 with zfill). The
/// VARBINARY between the two Presto functions has no GPU form of its own. 16
/// telemetry queries spell an error code as
/// regexp_replace(lower(to_hex(to_big_endian_64(code))), '^0+', '').
/// Patch 130 (review): to_hex(VARBINARY) and the digests have GPU forms now;
/// this fused function stays for the integers_to_hex path (HashFunctions.h).
class ToHexBigEndian64Function : public CudfFunction {
 public:
  static bool canEvaluate(const core::TypedExprPtr& expr);

  explicit ToHexBigEndian64Function(const core::TypedExprPtr& expr);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;
};

/// Patch 98-strings: split(string, constant delimiter) -> ARRAY(VARCHAR), the
/// form without a limit (registerBuiltinFunctions() takes the limited one):
/// cudf::strings::split_record on the literal delimiter, empty fields kept,
/// the empty string one empty field, NULL for a NULL string. An empty
/// delimiter (the CPU splits into characters; cuDF would split on white
/// space) stays on the CPU. 23 telemetry queries kept their FilterProject on
/// the CPU for it (UNNEST(SPLIT(x, ',')) and the like).
class SplitToArrayFunction : public CudfFunction {
 public:
  static bool canEvaluate(const core::TypedExprPtr& expr);

  explicit SplitToArrayFunction(const core::TypedExprPtr& expr);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

 private:
  std::string delimiter_;
};

} // namespace facebook::velox::cudf_velox::prestosql
