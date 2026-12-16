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

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/Validation.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/AstUtils.h"
#include "velox/experimental/cudf/expression/prestosql/AotFunctionKernels.h"
#include "velox/experimental/cudf/expression/prestosql/DateTimeFormatFunctions.h"
#include "velox/experimental/cudf/expression/prestosql/TimestampWithTimeZoneFunctions.h"

#include "velox/common/base/Exceptions.h"
#include "velox/functions/lib/TimeUtils.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/datetime.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/strings/convert/convert_datetime.hpp>
#include <cudf/strings/convert/convert_integers.hpp>
#include <cudf/strings/extract.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/std/chrono>

#include <cuda_runtime.h>

#include <fmt/format.h>

#include <cctype>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace facebook::velox::cudf_velox::prestosql {
namespace {

// The function name of a call without the function prefix; "" for any other
// expression.
std::string callBaseName(const core::TypedExprPtr& expr) {
  if (expr == nullptr || !expr->isCallKind()) {
    return "";
  }
  const auto& name = expr->asUnchecked<core::CallTypedExpr>()->name();
  const auto& prefix = CudfConfig::getInstance().functionNamePrefix;
  return (!prefix.empty() && name.rfind(prefix, 0) == 0)
      ? name.substr(prefix.size())
      : name;
}

std::string_view asStringView(const StringView& value) {
  return std::string_view(value.data(), value.size());
}

// Appends 'text' to a cudf::strings::from_timestamps or to_timestamps format
// as literal text: '%' introduces a specifier there, so it doubles.
void appendFormatLiteral(std::string& format, std::string_view text) {
  for (const char c : text) {
    if (c == '%') {
      format += "%%";
    } else {
      format.push_back(c);
    }
  }
}

} // namespace

std::optional<TranslatedPrintFormat> translateMysqlPrintFormat(
    std::string_view format) {
  if (format.empty()) {
    // The CPU rejects an empty format; its error stays there.
    return std::nullopt;
  }
  TranslatedPrintFormat out;
  for (size_t i = 0; i < format.size(); ++i) {
    const char c = format[i];
    if (c != '%') {
      out.strftime.push_back(c);
      continue;
    }
    if (++i >= format.size()) {
      // The CPU's format builder stops at a trailing '%'.
      break;
    }
    switch (format[i]) {
      case 'Y':
        out.strftime += "%Y";
        out.printsYear = true;
        break;
      case 'y':
        out.strftime += "%y";
        out.printsYear = true;
        break;
      case 'm':
        out.strftime += "%m";
        break;
      case 'd':
        out.strftime += "%d";
        break;
      case 'H':
        out.strftime += "%H";
        break;
      case 'h':
      case 'I':
        out.strftime += "%I";
        break;
      case 'i':
        out.strftime += "%M";
        break;
      case 's':
      case 'S':
        out.strftime += "%S";
        break;
      case 'T':
        out.strftime += "%H:%M:%S";
        break;
      case 'j':
        out.strftime += "%j";
        break;
      case 'p':
        out.strftime += "%p";
        break;
      case 'v':
        out.strftime += "%V";
        break;
      case 'x':
        out.strftime += "%G";
        out.printsWeekYear = true;
        break;
      case '%':
        out.strftime += "%%";
        break;
      default:
        return std::nullopt;
    }
  }
  out.startsWithYear = out.strftime.rfind("%Y", 0) == 0;
  return out;
}

std::optional<TranslatedPrintFormat> translateJodaPrintFormat(
    std::string_view format) {
  if (format.empty()) {
    return std::nullopt;
  }
  TranslatedPrintFormat out;
  size_t i = 0;
  while (i < format.size()) {
    const char c = format[i];
    if (c == '\'') {
      // Two quotes are one literal quote; otherwise the text up to the
      // closing quote is literal, with two quotes inside it one quote.
      if (i + 1 < format.size() && format[i + 1] == '\'') {
        out.strftime.push_back('\'');
        i += 2;
        continue;
      }
      std::string literal;
      size_t j = i + 1;
      bool closed = false;
      while (j < format.size()) {
        if (format[j] == '\'') {
          if (j + 1 < format.size() && format[j + 1] == '\'') {
            literal.push_back('\'');
            j += 2;
            continue;
          }
          closed = true;
          break;
        }
        literal.push_back(format[j]);
        ++j;
      }
      if (!closed) {
        // The CPU raises "No closing single quote for literal".
        return std::nullopt;
      }
      appendFormatLiteral(out.strftime, literal);
      i = j + 1;
      continue;
    }
    if (!std::isalpha(static_cast<unsigned char>(c))) {
      appendFormatLiteral(out.strftime, std::string_view(&c, 1));
      ++i;
      continue;
    }
    size_t count = 1;
    while (i + count < format.size() && format[i + count] == c) {
      ++count;
    }
    switch (c) {
      case 'y':
        if (count == 4) {
          out.strftime += "%Y";
        } else if (count == 2) {
          out.strftime += "%y";
        } else {
          return std::nullopt;
        }
        out.printsYear = true;
        break;
      case 'Y':
        // The year of era, the calendar year from year 1 on.
        if (count == 4) {
          out.strftime += "%Y";
        } else if (count == 2) {
          out.strftime += "%y";
        } else {
          return std::nullopt;
        }
        out.printsYear = true;
        out.printsYearOfEra = true;
        break;
      case 'M':
        if (count != 2) {
          return std::nullopt;
        }
        out.strftime += "%m";
        break;
      case 'd':
        if (count != 2) {
          return std::nullopt;
        }
        out.strftime += "%d";
        break;
      case 'H':
        if (count != 2) {
          return std::nullopt;
        }
        out.strftime += "%H";
        break;
      case 'h':
        if (count != 2) {
          return std::nullopt;
        }
        out.strftime += "%I";
        break;
      case 'm':
        if (count != 2) {
          return std::nullopt;
        }
        out.strftime += "%M";
        break;
      case 's':
        if (count != 2) {
          return std::nullopt;
        }
        out.strftime += "%S";
        break;
      case 'S':
        if (count == 3) {
          out.strftime += "%3f";
        } else if (count == 6) {
          out.strftime += "%6f";
        } else if (count == 9) {
          out.strftime += "%9f";
        } else {
          return std::nullopt;
        }
        break;
      case 'a':
        out.strftime += "%p";
        break;
      case 'w':
        if (count != 2) {
          return std::nullopt;
        }
        out.strftime += "%V";
        break;
      case 'x':
        if (count != 4) {
          return std::nullopt;
        }
        out.strftime += "%G";
        out.printsWeekYear = true;
        break;
      case 'e':
        if (count != 1) {
          return std::nullopt;
        }
        out.strftime += "%u";
        break;
      case 'D':
        if (count != 3) {
          return std::nullopt;
        }
        out.strftime += "%j";
        break;
      default:
        return std::nullopt;
    }
    i += count;
  }
  out.startsWithYear = out.strftime.rfind("%Y", 0) == 0;
  return out;
}

namespace {

// The first days, counted from 1970-01-01, of the years 0, 1, 9999 and 10000:
// cuDF prints %Y as the CPU does for the years 0 to 9999, and the ISO
// week-year of a day is its calendar year or a neighbour of it.
constexpr int64_t kFirstDayOfYear0{-719'528};
constexpr int64_t kFirstDayOfYear1{-719'162};
constexpr int64_t kFirstDayOfYear9999{2'932'532};
constexpr int64_t kFirstDayOfYear10000{2'932'897};

// A count of days wide enough for the ticks of any timestamp type.
using Days = cuda::std::chrono::duration<int64_t, cuda::std::ratio<86'400>>;

// Finds the first and last day, counted from 1970-01-01, that the valid rows
// of a timestamp column fall on, from the column's minimum and maximum, as
// the cast to VARCHAR of ExpressionEvaluator.cpp does: the two values are
// copied to the host and read after one stream.sync().
struct DaySpanOf {
  template <typename T, CUDF_ENABLE_IF(cudf::is_timestamp<T>())>
  std::pair<int64_t, int64_t> operator()(
      cudf::column_view input,
      cuda::stream_ref stream) const {
    using Rep = typename T::rep;
    auto tempMr = get_temp_mr();
    auto [minimum, maximum] = cudf::minmax(input, stream, tempMr);
    Rep ticks[2];
    CUDF_CUDA_TRY(cudaMemcpyAsync(
        &ticks[0],
        static_cast<cudf::timestamp_scalar<T>&>(*minimum).data(),
        sizeof(Rep),
        cudaMemcpyDeviceToHost,
        stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(
        &ticks[1],
        static_cast<cudf::timestamp_scalar<T>&>(*maximum).data(),
        sizeof(Rep),
        cudaMemcpyDeviceToHost,
        stream.get()));
    stream.sync();
    const auto dayOf = [](Rep rep) {
      return cuda::std::chrono::floor<Days>(typename T::duration{rep}).count();
    };
    return {dayOf(ticks[0]), dayOf(ticks[1])};
  }

  template <typename T, CUDF_ENABLE_IF(!cudf::is_timestamp<T>())>
  std::pair<int64_t, int64_t> operator()(cudf::column_view, cuda::stream_ref)
      const {
    VELOX_UNREACHABLE("Not a timestamp column");
  }
};

// Raises VELOX_UNSUPPORTED when a year of 'input' prints differently on cuDF
// and on the CPU with 'format': outside 0 to 9999 for the calendar year, 1 to
// 9999 for the year of era, and 1 to 9998 around an ISO week-year. A format
// that prints no year, a nanosecond column (whose years lie inside those
// ranges), and an empty or all-null column print alike.
void checkPrintableYears(
    cudf::column_view input,
    const TranslatedPrintFormat& format,
    std::string_view functionName,
    cuda::stream_ref stream) {
  if (!format.printsYear && !format.printsWeekYear) {
    return;
  }
  if (input.type().id() == cudf::type_id::TIMESTAMP_NANOSECONDS) {
    // int64 nanoseconds reach from 1677-09-21 to 2262-04-11, inside every
    // range below; the check would cost the batch a stream.sync().
    return;
  }
  if (input.size() == input.null_count()) {
    return;
  }
  int64_t firstDay = kFirstDayOfYear0;
  int64_t lastDay = kFirstDayOfYear10000 - 1;
  if (format.printsYearOfEra || format.printsWeekYear) {
    firstDay = kFirstDayOfYear1;
  }
  if (format.printsWeekYear) {
    lastDay = kFirstDayOfYear9999 - 1;
  }
  const auto [first, last] =
      cudf::type_dispatcher(input.type(), DaySpanOf{}, input, stream);
  if (first < firstDay || last > lastDay) {
    VELOX_UNSUPPORTED(
        "{} of a TIMESTAMP before day {} or after day {} of 1970-01-01 with "
        "a format that does not start with the year is not supported on the "
        "GPU: {}",
        functionName,
        firstDay,
        lastDay,
        format.strftime);
  }
}

std::optional<TranslatedPrintFormat> translatePrintFormat(
    const core::TypedExprPtr& formatExpr,
    TimestampFormatFunction::Dialect dialect) {
  const auto format = constantVarcharValue(formatExpr);
  if (!format.has_value()) {
    return std::nullopt;
  }
  return dialect == TimestampFormatFunction::Dialect::kMysql
      ? translateMysqlPrintFormat(asStringView(*format))
      : translateJodaPrintFormat(asStringView(*format));
}

} // namespace

bool TimestampFormatFunction::canEvaluate(
    const core::TypedExprPtr& expr,
    Dialect dialect) {
  if (expr->inputs().size() != 2 || !expr->type()->isVarchar()) {
    return false;
  }
  const auto& value = expr->inputs()[0];
  if (value->isConstantKind() || !value->type()->isTimestamp()) {
    return false;
  }
  return translatePrintFormat(expr->inputs()[1], dialect).has_value();
}

TimestampFormatFunction::TimestampFormatFunction(
    const core::TypedExprPtr& expr,
    Dialect dialect)
    : functionName_(
          dialect == Dialect::kMysql ? "date_format" : "format_datetime") {
  VELOX_CHECK(
      canEvaluate(expr, dialect),
      "{} expression cannot be evaluated by "
      "prestosql::TimestampFormatFunction",
      functionName_);
  format_ = *translatePrintFormat(expr->inputs()[1], dialect);
}

ColumnOrView TimestampFormatFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK_EQ(
      inputColumns.size(), 1, "{} takes one column input", functionName_);
  const auto input = asView(inputColumns[0]);
  if (format_.startsWithYear) {
    // The calendar year printed exactly for every year, the rest by
    // from_timestamps; an ISO week-year printed later in the text, or a year
    // of era (Joda Y, which the CPU prints as 1 - year before the year 1)
    // still needs the check.
    if (format_.printsWeekYear || format_.printsYearOfEra) {
      checkPrintableYears(input, format_, functionName_, stream);
    }
    return formatTemporalAsVarchar(
        input,
        std::string_view(format_.strftime).substr(2),
        functionName_,
        "TIMESTAMP",
        stream,
        mr);
  }
  checkPrintableYears(input, format_, functionName_, stream);
  return cudf::strings::from_timestamps(
      input, format_.strftime, cudf::strings_column_view{}, stream, mr);
}

namespace {

// A parse format token: a field (one of Y m d H i s) or a literal character.
struct ParseToken {
  char field{0};
  char literal{0};
};

// Expands a MySQL date_parse format into fields and literals, with %c and %e
// read as %m and %d (the parser takes one or two digits for all four), %S as
// %s and %T as %H:%i:%s. Returns nullopt for a specifier the GPU does not
// parse.
std::optional<std::vector<ParseToken>> tokenizeParseFormat(
    std::string_view format) {
  std::vector<ParseToken> tokens;
  for (size_t i = 0; i < format.size(); ++i) {
    const char c = format[i];
    if (c != '%') {
      tokens.push_back({0, c});
      continue;
    }
    if (++i >= format.size()) {
      break;
    }
    switch (format[i]) {
      case 'Y':
        tokens.push_back({'Y', 0});
        break;
      case 'm':
      case 'c':
        tokens.push_back({'m', 0});
        break;
      case 'd':
      case 'e':
        tokens.push_back({'d', 0});
        break;
      case 'H':
        tokens.push_back({'H', 0});
        break;
      case 'i':
        tokens.push_back({'i', 0});
        break;
      case 's':
      case 'S':
        tokens.push_back({'s', 0});
        break;
      case 'T':
        tokens.push_back({'H', 0});
        tokens.push_back({0, ':'});
        tokens.push_back({'i', 0});
        tokens.push_back({0, ':'});
        tokens.push_back({'s', 0});
        break;
      case '%':
        tokens.push_back({0, '%'});
        break;
      default:
        return std::nullopt;
    }
  }
  return tokens;
}

// Appends 'c' to a cuDF regular expression as a literal character.
void appendRegexLiteral(std::string& regex, char c) {
  if (std::strchr(".^$|()[]{}*+?\\", c) != nullptr) {
    regex.push_back('\\');
  }
  regex.push_back(c);
}

} // namespace

std::optional<DateParseFunction::Translation> DateParseFunction::translate(
    std::string_view format) {
  if (format.empty()) {
    return std::nullopt;
  }
  const auto tokens = tokenizeParseFormat(format);
  if (!tokens.has_value()) {
    return std::nullopt;
  }
  Translation out;
  int32_t numGroups = 0;
  const auto groupOf = [&out](char field) -> int32_t& {
    switch (field) {
      case 'Y':
        return out.yearGroup;
      case 'm':
        return out.monthGroup;
      case 'd':
        return out.dayGroup;
      case 'H':
        return out.hourGroup;
      case 'i':
        return out.minuteGroup;
      default:
        return out.secondGroup;
    }
  };
  const auto strptimeOf = [](char field) -> const char* {
    switch (field) {
      case 'Y':
        return "%Y";
      case 'm':
        return "%m";
      case 'd':
        return "%d";
      case 'H':
        return "%H";
      case 'i':
        return "%M";
      default:
        return "%S";
    }
  };
  for (size_t i = 0; i < tokens->size();) {
    const auto& token = (*tokens)[i];
    if (token.field == 0) {
      appendRegexLiteral(out.regex, token.literal);
      appendFormatLiteral(out.strptime, std::string_view(&token.literal, 1));
      ++i;
      continue;
    }
    // A run of fields with no literal between them: the CPU's parser gives
    // every field but the last of the run exactly its width (four digits for
    // the year, two otherwise) and the last one to that many.
    size_t end = i;
    while (end < tokens->size() && (*tokens)[end].field != 0) {
      ++end;
    }
    for (size_t k = i; k < end; ++k) {
      const char field = (*tokens)[k].field;
      int32_t& group = groupOf(field);
      if (group >= 0) {
        // A field named twice.
        return std::nullopt;
      }
      if (field == 'Y' && k != i) {
        // Patch 121: the CPU reads the field before the year up to the sign
        // the year admits ('%m%Y' takes '5+2024' as May 2024), a width no
        // regular expression without lookahead gives that field; such a
        // format stays on the CPU.
        return std::nullopt;
      }
      group = numGroups++;
      const int32_t maxDigits = field == 'Y' ? 4 : 2;
      const bool lastOfRun = k + 1 == end;
      std::string digits = lastOfRun
          ? fmt::format("[0-9]{{1,{}}}", maxDigits)
          : fmt::format("[0-9]{{{}}}", maxDigits);
      if (field == 'Y') {
        // Patch 121: the sign the CPU's parser takes before the year: a '-'
        // always, a '+' only when no specifier follows (DateTimeFormatter.cpp,
        // specAllowsNegative() and specAllowsPlusSign()); the digits are
        // counted after it there too.
        digits = (lastOfRun ? "[+-]?" : "-?") + digits;
      }
      out.regex += "(" + digits + ")";
      out.strptime += strptimeOf(field);
    }
    i = end;
  }
  if (out.yearGroup < 0) {
    // Without a year the CPU fills 2000 in for a date and 1970 for a time;
    // cuDF fills 1970 in for both.
    return std::nullopt;
  }
  // Anchored at the true ends of the string: cuDF's '$' also matches before a
  // final newline, which the CPU's parser rejects as text left over, while
  // '\Z' matches at the end only ('^' matches at the start only without the
  // MULTILINE flag).
  out.regex = "^" + out.regex + "\\Z";
  return out;
}

bool DateParseFunction::canEvaluate(const core::TypedExprPtr& expr) {
  if (expr->inputs().size() != 2 || !expr->type()->isTimestamp()) {
    return false;
  }
  const auto& value = expr->inputs()[0];
  if (value->isConstantKind() || !value->type()->isVarchar()) {
    return false;
  }
  const auto format = constantVarcharValue(expr->inputs()[1]);
  return format.has_value() && translate(asStringView(*format)).has_value();
}

DateParseFunction::DateParseFunction(
    const core::TypedExprPtr& expr,
    bool lenient)
    : lenient_(lenient) {
  VELOX_CHECK(
      canEvaluate(expr),
      "date_parse expression cannot be evaluated by "
      "prestosql::DateParseFunction");
  translation_ =
      *translate(asStringView(*constantVarcharValue(expr->inputs()[1])));
  program_ = cudf::strings::regex_program::create(
      translation_.regex,
      cudf::strings::regex_flags::DEFAULT,
      cudf::strings::capture_groups::EXTRACT);
  timestampType_ = veloxToCudfDataType(TIMESTAMP());
  switch (timestampType_.id()) {
    case cudf::type_id::TIMESTAMP_SECONDS:
      ticksPerSecond_ = 1;
      break;
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
      ticksPerSecond_ = 1'000;
      break;
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
      ticksPerSecond_ = 1'000'000;
      break;
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
      ticksPerSecond_ = 1'000'000'000;
      break;
    default:
      VELOX_FAIL(
          "Unsupported cuDF timestamp type for date_parse: {}",
          cudf::type_to_name(timestampType_));
  }
  // int64 nanoseconds reach from 1677-09-21 to 2262-04-11; the wider units
  // hold every year the regular expression's four digits spell.
  if (timestampType_.id() == cudf::type_id::TIMESTAMP_NANOSECONDS) {
    minYear_ = 1678;
    maxYear_ = 2261;
  }
}

ColumnOrView DateParseFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK_EQ(inputColumns.size(), 1, "date_parse takes one column input");
  const auto strings = asView(inputColumns[0]);
  const cudf::strings_column_view stringsView(strings);
  auto tempMr = get_temp_mr();
  const auto boolType = cudf::data_type{cudf::type_id::BOOL8};
  const auto int32Type = cudf::data_type{cudf::type_id::INT32};

  // The digits of each field, one column per capture group; a string the
  // format does not match (and a null string) gives null captures.
  auto captures = cudf::strings::extract(stringsView, *program_, stream, tempMr);
  const auto capturesView = captures->view();
  // Patch 121: each field as an integer (to_integers takes the sign the year
  // may carry), null where its capture is; the range checks and the instant
  // are one precompiled kernel over them.
  const auto fieldValues =
      [&](int32_t group) -> std::unique_ptr<cudf::column> {
    if (group < 0) {
      return nullptr;
    }
    return cudf::strings::to_integers(
        cudf::strings_column_view(capturesView.column(group)),
        int32Type,
        stream,
        tempMr);
  };
  const auto optionalView = [](const std::unique_ptr<cudf::column>& column)
      -> std::optional<cudf::column_view> {
    if (column == nullptr) {
      return std::nullopt;
    }
    return column->view();
  };
  auto years = fieldValues(translation_.yearGroup);
  auto months = fieldValues(translation_.monthGroup);
  auto days = fieldValues(translation_.dayGroup);
  auto hours = fieldValues(translation_.hourGroup);
  auto minutes = fieldValues(translation_.minuteGroup);
  auto seconds = fieldValues(translation_.secondGroup);
  auto columns = aot::timestampFromCalendarFields(
      aot::CalendarFieldViews{
          years->view(),
          optionalView(months),
          optionalView(days),
          optionalView(hours),
          optionalView(minutes),
          optionalView(seconds)},
      ticksPerSecond_,
      stream,
      mr);

  // A year the unit cannot hold, on a row that is otherwise a date: its ticks
  // overflow int64 where the CPU returns the exact value, which no value or
  // NULL of the unit represents, so the batch raises in both modes. A row
  // the fields reject is left to the tails below whatever its year.
  if (minYear_ > 0 || maxYear_ < 9999) {
    cudf::numeric_scalar<int32_t> minYear(minYear_, true, stream, tempMr);
    cudf::numeric_scalar<int32_t> maxYear(maxYear_, true, stream, tempMr);
    auto tooEarly = cudf::binary_operation(
        years->view(),
        minYear,
        cudf::binary_operator::LESS,
        boolType,
        stream,
        tempMr);
    auto tooLate = cudf::binary_operation(
        years->view(),
        maxYear,
        cudf::binary_operator::GREATER,
        boolType,
        stream,
        tempMr);
    auto outside = cudf::binary_operation(
        tooEarly->view(),
        tooLate->view(),
        cudf::binary_operator::LOGICAL_OR,
        boolType,
        stream,
        tempMr);
    // Null where the year is (a rejected string), which the reduction skips.
    auto outsideDate = cudf::binary_operation(
        outside->view(),
        columns.valid->view(),
        cudf::binary_operator::LOGICAL_AND,
        boolType,
        stream,
        tempMr);
    auto anyOutside = cudf::reduce(
        outsideDate->view(),
        *cudf::make_any_aggregation<cudf::reduce_aggregation>(),
        boolType,
        stream,
        tempMr);
    const auto* anyOutsideScalar =
        static_cast<const cudf::numeric_scalar<bool>*>(anyOutside.get());
    if (anyOutsideScalar->is_valid(stream) && anyOutsideScalar->value(stream)) {
      VELOX_UNSUPPORTED(
          "date_parse of a year before {} or after {} is not supported on "
          "the GPU with {} timestamps: {}",
          minYear_,
          maxYear_,
          cudf::type_to_name(timestampType_),
          translation_.strptime);
    }
  }

  // The ticks as a column of the unit, taking over the INT64 buffers as
  // FromUnixtimeFunction does.
  const auto numRows = columns.ticks->size();
  const auto nullCount = columns.ticks->null_count();
  auto contents = columns.ticks->release();
  auto parsed = std::make_unique<cudf::column>(
      timestampType_,
      numRows,
      std::move(*contents.data),
      std::move(*contents.null_mask),
      nullCount);

  if (lenient_) {
    // Patch 121: the try's NULL for a rejected row. 'valid' is false for a
    // rejected string and for a null string, and bools_to_mask() clears both;
    // a count of zero means every row parsed, and 'parsed' stays as it is.
    auto [nullMask, maskedCount] =
        cudf::bools_to_mask(columns.valid->view(), stream, mr);
    if (maskedCount > 0) {
      parsed->set_null_mask(std::move(*nullMask), maskedCount);
    }
    return parsed;
  }

  // The rows whose string the format rejects; a null string is not one.
  auto notValid = cudf::unary_operation(
      columns.valid->view(), cudf::unary_operator::NOT, stream, tempMr);
  auto present = cudf::is_valid(strings, stream, tempMr);
  auto invalid = cudf::binary_operation(
      notValid->view(),
      present->view(),
      cudf::binary_operator::LOGICAL_AND,
      boolType,
      stream,
      tempMr);
  auto anyInvalid = cudf::reduce(
      invalid->view(),
      *cudf::make_any_aggregation<cudf::reduce_aggregation>(),
      boolType,
      stream,
      tempMr);
  const auto* anyInvalidScalar =
      static_cast<const cudf::numeric_scalar<bool>*>(anyInvalid.get());
  if (anyInvalidScalar->is_valid(stream) && anyInvalidScalar->value(stream)) {
    // Name the first offending string, as the CPU does.
    auto rejected = cudf::apply_retention_mask(
        cudf::table_view({strings}), invalid->view(), stream, tempMr);
    auto first =
        cudf::get_element(rejected->view().column(0), 0, stream, tempMr);
    const auto text =
        static_cast<const cudf::string_scalar*>(first.get())->to_string(stream);
    VELOX_USER_FAIL(
        "Invalid date format: '{}' is malformed at '{}'", text, text);
  }
  return parsed;
}

std::optional<std::string> dateParseRoundTripUnit(std::string_view format) {
  const auto tokens = tokenizeParseFormat(format);
  if (!tokens.has_value()) {
    return std::nullopt;
  }
  // The fields the format prints and parses back as they are: zero-padded
  // numbers that read back to the same value. %c and %e print without the
  // padding, so a run like %c%d does not read back; they are not accepted.
  if (format.find("%c") != std::string_view::npos ||
      format.find("%e") != std::string_view::npos) {
    return std::nullopt;
  }
  bool year = false;
  bool month = false;
  bool day = false;
  bool hour = false;
  bool minute = false;
  bool second = false;
  for (const auto& token : *tokens) {
    if (token.field == 0) {
      continue;
    }
    bool* field = nullptr;
    switch (token.field) {
      case 'Y':
        field = &year;
        break;
      case 'm':
        field = &month;
        break;
      case 'd':
        field = &day;
        break;
      case 'H':
        field = &hour;
        break;
      case 'i':
        field = &minute;
        break;
      default:
        field = &second;
    }
    if (*field) {
      return std::nullopt;
    }
    *field = true;
  }
  // The fields present must be the calendar hierarchy from the year down.
  std::optional<std::string> unit;
  if (!year) {
    return unit;
  }
  if (!month) {
    if (!(day || hour || minute || second)) {
      unit = "year";
    }
  } else if (!day) {
    if (!(hour || minute || second)) {
      unit = "month";
    }
  } else if (!hour) {
    if (!(minute || second)) {
      unit = "day";
    }
  } else if (!minute) {
    if (!second) {
      unit = "hour";
    }
  } else {
    unit = second ? "second" : "minute";
  }
  return unit;
}

namespace {

// True if 'type' is a plain integer type: not a DATE, an interval, a DECIMAL
// or a TIMESTAMP WITH TIME ZONE, which share its kinds.
bool isPlainIntegral(const TypePtr& type) {
  switch (type->kind()) {
    case TypeKind::TINYINT:
    case TypeKind::SMALLINT:
    case TypeKind::INTEGER:
    case TypeKind::BIGINT:
      return std::string_view(type->name()) == type->kindName();
    default:
      return false;
  }
}

// True for date_trunc(unit, z) over a TIMESTAMP WITH TIME ZONE z with a
// constant unit.
bool isZonedDateTrunc(const core::TypedExprPtr& expr) {
  return callBaseName(expr) == "date_trunc" && expr->inputs().size() == 2 &&
      isTimestampWithTimeZoneType(expr->type()) &&
      isTimestampWithTimeZoneType(expr->inputs()[1]->type()) &&
      constantVarcharValue(expr->inputs()[0]).has_value();
}

core::TypedExprPtr castToTimestamp(const core::TypedExprPtr& zoned) {
  return std::make_shared<core::CastTypedExpr>(TIMESTAMP(), zoned, false);
}

// The local wall time of a TIMESTAMP WITH TIME ZONE expression in its own
// zone, as a TIMESTAMP: the cast, or for a date_trunc the truncation of the
// cast of its argument (the CPU truncates the local time and converts it back
// to an instant, which rendering in the zone undoes).
core::TypedExprPtr renderedInOwnZone(const core::TypedExprPtr& zoned) {
  if (isZonedDateTrunc(zoned)) {
    return std::make_shared<core::CallTypedExpr>(
        TIMESTAMP(),
        std::vector<core::TypedExprPtr>{
            zoned->inputs()[0], castToTimestamp(zoned->inputs()[1])},
        zoned->asUnchecked<core::CallTypedExpr>()->name());
  }
  return castToTimestamp(zoned);
}

core::TypedExprPtr rewriteNode(
    const core::TypedExprPtr& expr,
    bool utcSession) {
  const auto name = callBaseName(expr);
  const auto& inputs = expr->inputs();
  // Patch 121: the lenient twin too, which rewriteTry() has put in place by
  // the time this rewrite sees the round trip, in the nanosecond unit alone:
  // every TIMESTAMP of that unit (1677 to 2262) prints a four-digit year that
  // date_parse reads back, so the try has nothing to null. In a wider unit the
  // CPU's try gives NULL for the five-digit year date_format prints past
  // 9999, where the truncation would give a value, so the twin stays.
  const bool roundTripTwin = name == "try_date_parse" &&
      CudfConfig::getInstance().timestampUnit ==
          cudf::type_id::TIMESTAMP_NANOSECONDS;
  if (utcSession && (name == "date_parse" || roundTripTwin) &&
      inputs.size() == 2 && expr->type()->isTimestamp()) {
    const auto& inner = inputs[0];
    if (callBaseName(inner) == "date_format" && inner->inputs().size() == 2 &&
        inner->inputs()[0]->type()->isTimestamp()) {
      const auto outerFormat = constantVarcharValue(inputs[1]);
      const auto innerFormat = constantVarcharValue(inner->inputs()[1]);
      if (outerFormat.has_value() && innerFormat.has_value() &&
          asStringView(*outerFormat) == asStringView(*innerFormat)) {
        if (const auto unit = dateParseRoundTripUnit(asStringView(*outerFormat))) {
          return std::make_shared<core::CallTypedExpr>(
              TIMESTAMP(),
              std::vector<core::TypedExprPtr>{
                  std::make_shared<core::ConstantTypedExpr>(
                      VARCHAR(), variant(*unit)),
                  inner->inputs()[0]},
              CudfConfig::getInstance().functionNamePrefix + "date_trunc");
        }
      }
    }
  }
  if ((name == "date_format" || name == "format_datetime") &&
      inputs.size() == 2 && isTimestampWithTimeZoneType(inputs[0]->type())) {
    return std::make_shared<core::CallTypedExpr>(
        expr->type(),
        std::vector<core::TypedExprPtr>{
            renderedInOwnZone(inputs[0]), inputs[1]},
        expr->asUnchecked<core::CallTypedExpr>()->name());
  }
  if (expr->isCastKind() && inputs.size() == 1 &&
      !expr->asUnchecked<core::CastTypedExpr>()->isTryCast() &&
      isZonedDateTrunc(inputs[0])) {
    if (expr->type()->isTimestamp()) {
      return renderedInOwnZone(inputs[0]);
    }
    if (expr->type()->isDate()) {
      return std::make_shared<core::CastTypedExpr>(
          DATE(), renderedInOwnZone(inputs[0]), false);
    }
  }
  if ((name == "floor" || name == "ceil" || name == "ceiling") &&
      inputs.size() == 1 && isPlainIntegral(inputs[0]->type()) &&
      inputs[0]->type()->equivalent(*expr->type())) {
    return inputs[0];
  }
  return expr;
}

} // namespace

core::TypedExprPtr rewriteDateTimeExpressions(
    const core::TypedExprPtr& expr,
    bool utcSession) {
  if (expr == nullptr || !(expr->isCallKind() || expr->isCastKind())) {
    return expr;
  }
  std::vector<core::TypedExprPtr> inputs;
  inputs.reserve(expr->inputs().size());
  bool changed = false;
  for (const auto& input : expr->inputs()) {
    auto rewritten = rewriteDateTimeExpressions(input, utcSession);
    changed |= rewritten != input;
    inputs.push_back(std::move(rewritten));
  }
  core::TypedExprPtr rebuilt = expr;
  if (changed) {
    if (expr->isCallKind()) {
      rebuilt = std::make_shared<core::CallTypedExpr>(
          expr->type(),
          std::move(inputs),
          expr->asUnchecked<core::CallTypedExpr>()->name());
    } else {
      rebuilt = std::make_shared<core::CastTypedExpr>(
          expr->type(),
          std::move(inputs),
          expr->asUnchecked<core::CastTypedExpr>()->isTryCast());
    }
  }
  return rewriteNode(rebuilt, utcSession);
}

namespace {

// Finds a call of 'expr' whose CPU result follows the session time zone:
// date_parse always, and with 'adjust' (adjust_timestamp_to_session_timezone)
// the functions that render or shift a TIMESTAMP in the session zone. Names
// the call in 'reason'.
bool findSessionZoneSensitiveCall(
    const core::TypedExprPtr& expr,
    bool adjust,
    std::string& reason) {
  if (expr == nullptr) {
    return false;
  }
  const auto name = callBaseName(expr);
  const auto& inputs = expr->inputs();
  // Patch 121: the lenient twins read the session zone as their originals do.
  if (name == "date_parse" || name == "try_date_parse") {
    reason = "date_parse reads its text in the session time zone";
    return true;
  }
  if (name == "from_iso8601_timestamp" ||
      name == "try_from_iso8601_timestamp") {
    reason =
        "from_iso8601_timestamp keys a string without a zone with the "
        "session time zone";
    return true;
  }
  if (adjust) {
    const auto overTimestamp = [&](size_t index) {
      return inputs.size() > index && inputs[index]->type()->isTimestamp();
    };
    if ((name == "date_format" || name == "format_datetime" ||
         name == "to_iso8601") &&
        overTimestamp(0)) {
      reason = name + " renders a TIMESTAMP in the session time zone";
      return true;
    }
    if (name == "date_add" && inputs.size() == 3 && overTimestamp(2)) {
      reason = "date_add shifts a TIMESTAMP in the session time zone";
      return true;
    }
    if (name == "date_diff" && inputs.size() == 3 && overTimestamp(1)) {
      const auto unitString = constantVarcharValue(inputs[0]);
      std::optional<functions::DateTimeUnit> unit;
      if (unitString.has_value()) {
        unit = functions::fromDateTimeUnitString(*unitString, false);
      }
      if (!unit.has_value() || !functions::isTimeUnit(*unit)) {
        reason =
            "date_diff counts calendar units of TIMESTAMPs in the session "
            "time zone";
        return true;
      }
    }
  }
  for (const auto& input : inputs) {
    if (findSessionZoneSensitiveCall(input, adjust, reason)) {
      return true;
    }
  }
  return false;
}

} // namespace

std::optional<std::string> sessionTimeZoneCpuReason(
    const core::TypedExprPtr& expr,
    const core::QueryConfig& config) {
  const auto sessionTimeZone = config.sessionTimezone();
  if (isUtcSessionTimeZone(sessionTimeZone)) {
    // The GPU reads and renders every TIMESTAMP in UTC, as the CPU does in
    // this session.
    return std::nullopt;
  }
  std::string reason;
  if (findSessionZoneSensitiveCall(
          expr, config.adjustTimestampToTimezone(), reason)) {
    return fmt::format(
        "{}, which the GPU does not: {}", reason, sessionTimeZone);
  }
  return std::nullopt;
}

bool requiresCpuForSessionTimeZone(
    const core::TypedExprPtr& expr,
    const core::QueryConfig& config) {
  // Patch 126: the reason is computed once, here, and named again by
  // remainingFilterCpuReason() through sessionTimeZoneCpuReason().
  if (const auto reason = sessionTimeZoneCpuReason(expr, config)) {
    LOG_FALLBACK("{}", reason.value());
    return true;
  }
  return false;
}

} // namespace facebook::velox::cudf_velox::prestosql
