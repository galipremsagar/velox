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

// Patch 98-datetime: the GPU forms of Presto's date_format, format_datetime
// and date_parse, the rewrites that turn the telemetry workload's date/time
// idioms into the functions the GPU evaluates, and the session time zone gate
// those functions share. The semantics repeated here are those of
// velox/functions/prestosql/DateTimeFunctions.h (DateFormatFunction,
// FormatDateTimeFunction, DateParseFunction) in a UTC session.

#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"

#include "velox/core/QueryConfig.h"

#include <cudf/strings/regex/regex_program.hpp>
#include <cudf/types.hpp>

#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace facebook::velox::cudf_velox::prestosql {

/// The cudf::strings::from_timestamps text of a constant MySQL (date_format)
/// or Joda (format_datetime) pattern, with what the GPU must check before it
/// prints: cuDF writes the low four digits of a year (and nothing for a
/// negative one), so a year outside 0 to 9999 prints wrong unless the text
/// starts with the year, which formatTemporalAsVarchar() prints exactly for
/// every year.
struct TranslatedPrintFormat {
  /// The from_timestamps format.
  std::string strftime;
  /// True when strftime starts with "%Y": formatTemporalAsVarchar() prints
  /// the year itself and the rest after it.
  bool startsWithYear{false};
  /// True when the text prints the calendar year (%Y or %y) anywhere.
  bool printsYear{false};
  /// True when the year printed is Joda's year of era (Y), which the CPU
  /// prints as the calendar year for the years from 1 on only.
  bool printsYearOfEra{false};
  /// True when the text prints the ISO week-year (%G, MySQL %x, Joda xxxx),
  /// which is the calendar year or one of its neighbours.
  bool printsWeekYear{false};
};

/// Translates a MySQL date_format pattern: the specifiers %Y %y %m %d %H %h %I
/// %i %s %S %T %j %p %v %x and %%, with every other character printed as it
/// is. Returns nullopt for a specifier the GPU does not print: the names %M %b
/// %a %W, the unpadded %c %e %k %l, %D, the fraction %f, the 12-hour time %r,
/// and %U %u %V %w %X (which the CPU rejects as well).
std::optional<TranslatedPrintFormat> translateMysqlPrintFormat(
    std::string_view format);

/// Translates a Joda format_datetime pattern: yyyy yy YYYY YY MM dd HH hh mm
/// ss SSS SSSSSS SSSSSSSSS ww xxxx e DDD a, quoted literals ('T', '' for a
/// quote) and the non-letter characters, which Joda prints as they are.
/// Returns nullopt for anything else (unpadded fields, names, zones, eras).
std::optional<TranslatedPrintFormat> translateJodaPrintFormat(
    std::string_view format);

/// date_format(TIMESTAMP, constant MySQL format) -> VARCHAR and
/// format_datetime(TIMESTAMP, constant Joda format) -> VARCHAR, printed as the
/// CPU prints them in a UTC session (requiresCpuForSessionTimeZone() keeps a
/// session that renders another zone on the CPU). A format starting with the
/// year is printed by formatTemporalAsVarchar(), which prints the calendar
/// year exactly for every year; any other format prints with
/// cudf::strings::from_timestamps after a check that every year of the batch
/// lies where cuDF prints it as the CPU does (0 to 9999; 1 to 9999 for Joda's
/// year of era, which is checked wherever it stands; 1 to 9998 around an ISO
/// week-year), raising VELOX_UNSUPPORTED otherwise.
class TimestampFormatFunction : public CudfFunction {
 public:
  enum class Dialect { kMysql, kJoda };

  /// Returns true if expr is a VARCHAR call over a non-constant TIMESTAMP and
  /// a constant format the dialect's translation accepts.
  static bool canEvaluate(const core::TypedExprPtr& expr, Dialect dialect);

  /// Builds the function for expr, which must satisfy canEvaluate().
  TimestampFormatFunction(const core::TypedExprPtr& expr, Dialect dialect);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

 private:
  TranslatedPrintFormat format_;
  // The function's name for the errors.
  std::string functionName_;
};

/// date_parse(VARCHAR, constant MySQL format) -> TIMESTAMP with the CPU's
/// rules in a UTC session: the specifiers %Y (1 to 4 digits, after a '-'
/// always and a '+' when no specifier follows, the signs the CPU's parser
/// takes) %m %c %d %e %H %i %s %S (1 or 2 digits) and %T, with every other
/// character a literal the string must spell. A string the CPU rejects (a
/// literal missing, too many or too few digits, text after the format, a
/// month, day, hour, minute or second out of its range, a day the month does
/// not have) fails the batch with the CPU's "Invalid date format" error.
/// cuDF: a regular expression over the string (the structure and the digits
/// of each field), the fields' digits as integers, and one precompiled kernel
/// (aot::timestampFromCalendarFields) that checks the fields' ranges and the
/// day against the month and computes the instant. A year the configured
/// cuDF unit cannot hold (int64 nanoseconds reach from 1677-09-21 to
/// 2262-04-11, so the years 1678 to 2261 in that unit) on a row that is
/// otherwise a date raises VELOX_UNSUPPORTED: the CPU returns the exact
/// value, which no value of the unit represents.
///
/// Patch 121: lenient, the function is the GPU-only twin try_date_parse that
/// rewriteTry() (ExpressionEvaluator.cpp) puts under a try: a string the
/// format rejects gives NULL, as the try gives on the CPU for the row's
/// error. The year-range VELOX_UNSUPPORTED stays in both modes (the CPU
/// returns the exact value there, so NULL would be wrong).
class DateParseFunction : public CudfFunction {
 public:
  /// Returns true if expr is a TIMESTAMP call over a non-constant VARCHAR and
  /// a constant format of the supported specifiers that names a year.
  static bool canEvaluate(const core::TypedExprPtr& expr);

  /// Builds the function for expr, which must satisfy canEvaluate(); 'lenient'
  /// selects NULL over the batch error for a string the format rejects.
  DateParseFunction(const core::TypedExprPtr& expr, bool lenient);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

  /// The parts of a translated parse format; public for the tests.
  struct Translation {
    /// The format in the strptime spelling of cudf::strings::to_timestamps,
    /// printed in the errors.
    std::string strptime;
    /// The anchored regular expression with one capture group per field, in
    /// the order of the format; the year's group takes the sign the CPU's
    /// parser admits before it.
    std::string regex;
    /// The capture group (0-based) of each field, -1 when the format has
    /// none.
    int32_t yearGroup{-1};
    int32_t monthGroup{-1};
    int32_t dayGroup{-1};
    int32_t hourGroup{-1};
    int32_t minuteGroup{-1};
    int32_t secondGroup{-1};
  };

  /// Translates a MySQL date_parse format, or returns nullopt for one the GPU
  /// does not parse.
  static std::optional<Translation> translate(std::string_view format);

 private:
  Translation translation_;
  std::unique_ptr<cudf::strings::regex_program> program_;
  // Patch 121: NULL for a rejected string instead of the batch error.
  bool lenient_{false};
  // The configured cuDF timestamp type of the result.
  cudf::data_type timestampType_;
  // Patch 121: ticks of timestampType_ in one second, for the kernel.
  int64_t ticksPerSecond_{1};
  // The years whose every instant timestampType_ holds; a parsed year outside
  // them raises rather than wraps.
  int32_t minYear_{0};
  int32_t maxYear_{9999};
};

/// Returns the date_trunc unit that date_parse(date_format(x, 'format'),
/// 'format') amounts to in a UTC session: the format prints the calendar
/// fields from the year down to some unit (%Y, then %m or %c, %d or %e, %H,
/// %i, %s or %S, or %T) and nothing else that parses back, so the round trip
/// is x truncated to that unit. nullopt for any other format.
std::optional<std::string> dateParseRoundTripUnit(std::string_view format);

/// The rewrites of optimizeForCudf() for the date/time idioms, applied to the
/// tree bottom-up; the result is 'expr' itself when none applies.
///  - date_parse(date_format(x, f), f) over a TIMESTAMP x becomes
///    date_trunc(unit, x) (dateParseRoundTripUnit()), in a UTC session only,
///    since date_parse reads the text in the session zone. The CPU's
///    date_parse rejects the five-digit or signed year date_format prints for
///    an x past 9999 or before 0; the rewrite truncates such an x instead (a
///    TIMESTAMP in the nanosecond unit never reaches those years).
///  - date_format(z, f) and format_datetime(z, f) over a TIMESTAMP WITH TIME
///    ZONE z render z in its own zone, which cast(z as TIMESTAMP) gives, so
///    they become date_format(cast(z as TIMESTAMP), f) and
///    format_datetime(cast(z as TIMESTAMP), f); a date_trunc(u, z) rendered
///    this way, or cast to TIMESTAMP or DATE, becomes date_trunc(u, cast(z as
///    TIMESTAMP)), the truncation of the same local time. The CPU converts
///    the truncated local time back to an instant with the zone's rules and
///    raises when that local time does not exist: a zone whose daylight-saving
///    switch falls at midnight (America/Santiago, America/Havana, Asia/Beirut,
///    America/Asuncion) has no local midnight on its spring-forward day,
///    where the GPU renders the truncated local time as it is.
///  - floor(x) and ceil(x) over an integral x are x.
core::TypedExprPtr rewriteDateTimeExpressions(
    const core::TypedExprPtr& expr,
    bool utcSession);

/// Returns true if 'expr' holds a date/time function whose CPU result follows
/// the session time zone of 'config' in a way the GPU does not: date_parse in
/// a session whose zone is not UTC, and date_format, format_datetime and
/// to_iso8601 over a TIMESTAMP, date_add over a TIMESTAMP and date_diff over
/// TIMESTAMPs in a day or longer unit under adjust_timestamp_to_session_timezone
/// with a zone other than UTC. Logs the reason.
bool requiresCpuForSessionTimeZone(
    const core::TypedExprPtr& expr,
    const core::QueryConfig& config);

/// Patch 126: the reason requiresCpuForSessionTimeZone() logs, as a value
/// ("<call> ..., which the GPU does not: <session zone>"), or nullopt when it
/// returns false. For remainingFilterCpuReason().
std::optional<std::string> sessionTimeZoneCpuReason(
    const core::TypedExprPtr& expr,
    const core::QueryConfig& config);

} // namespace facebook::velox::cudf_velox::prestosql
