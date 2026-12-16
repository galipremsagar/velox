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

// Patch 39: ahead-of-time compiled CUDA kernels for the Presto functions that
// velox-cudf evaluated as runtime-compiled cudf::transform UDFs: from_unixtime,
// CAST(TIMESTAMP AS TIMESTAMP WITH TIME ZONE), at_timezone, round(DOUBLE) and
// the validity check of CAST/TRY_CAST(VARCHAR AS REAL/DOUBLE). Every
// cudf::transform call JIT-dispatches (hash, lock, kernel cache, an NVRTC
// compile on first use per process) and synchronizes the stream to read back
// its error code; with 29 drivers per GPU those waits serialized the
// projections of Q001 and Q008 (87 s and 13 s against 0.7 s and 0.3 s on the
// campaign tree). The kernels here are compiled by nvcc with the tree, launch
// once per call and never wait: a row the UDF reported through cudf::errc sets
// a bit in a DeviceErrorFlag that the operator reads back without waiting
// after each batch and waits for once at the end of its input.
//
// This header is included by nvcc and by the host compiler: cudf, rmm and
// CUDA runtime headers only, no Velox headers.

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/types.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <cstdint>
#include <memory>
#include <optional>

namespace facebook::velox::cudf_velox::aot {

/// The bit the kernels OR into a DeviceErrorFlag for a row the UDF reported as
/// cudf::errc::ARITHMETIC_OVERFLOW.
constexpr int32_t kArithmeticOverflowBit = 1;
/// Error bit of fromBase(): a string that is not a number of the radix.
constexpr int32_t kInvalidArgumentBit = 2;

/// One int32 in device memory that a kernel's threads OR their error bits
/// into, with a pinned host mirror and an event. After each launch the owner
/// enqueues a copy of the word to the mirror and records the event behind it
/// on the stream of that launch. The batches of one driver arrive on different
/// streams of the pool and a GPU consumer does not wait for a batch before the
/// next one is produced, so each copy is first made to wait for the previous
/// record (cudaStreamWaitEvent on its stream): the one event then always
/// covers every launch recorded so far, and the word being never cleared, the
/// mirror only ever gains bits in host order, so a value read after any
/// completed copy is the state of every batch recorded up to it. poll() reads
/// the mirror without waiting once the last copy has landed and wait() waits
/// for it. One flag per function instance, i.e. per driver; all calls come
/// from that driver's thread, on the stream of each batch, which differs
/// between batches.
class DeviceErrorFlag {
 public:
  /// Allocates the word from 'mr' on 'stream', zeroes it and synchronizes
  /// 'stream' once, so that the kernels of every later batch, on any stream,
  /// see it zeroed. Built when the function is, not per batch.
  DeviceErrorFlag(cuda::stream_ref stream, rmm::device_async_resource_ref mr);

  /// Waits for the last record, behind which every earlier copy is chained,
  /// before the word and the mirror are freed.
  ~DeviceErrorFlag();

  DeviceErrorFlag(const DeviceErrorFlag&) = delete;
  DeviceErrorFlag& operator=(const DeviceErrorFlag&) = delete;

  /// The device word, for the kernels.
  int32_t* data();

  /// Enqueues on 'stream' a wait for the previous record, when there is one,
  /// then the copy of the word to the host mirror, and records the event
  /// behind it. Called right after a launch on 'stream'; the launch itself is
  /// not delayed, only the copy and what follows it on 'stream'.
  void recordAfterLaunch(cuda::stream_ref stream);

  /// Without waiting: the word as of every recorded launch when the last copy
  /// has landed, nullopt while that copy is in flight or when nothing was
  /// recorded.
  std::optional<int32_t> poll();

  /// Waits for every recorded launch and returns the word; 0 when nothing was
  /// recorded.
  int32_t wait();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// from_unixtime(DOUBLE) as the ticks of the timestamp unit, INT64, with the
/// semantics of fromUnixtime() in velox/functions/prestosql/DateTimeImpl.h:
/// NaN gives 0; a value at or past the seconds of Timestamp::kMaxSeconds or
/// kMinSeconds pins to the extreme millisecond; otherwise the millisecond is
/// floor(seconds) * 1000 + llround(fraction * 1000), with 1000 rolling into the
/// next second. 'ticksPerSecond' 1 keeps the floor of the seconds. A
/// millisecond past the range of a finer unit sets kArithmeticOverflowBit in
/// 'errorFlag' and writes the pinned extreme. A null row stays null and is not
/// evaluated.
std::unique_ptr<cudf::column> fromUnixtime(
    cudf::column_view unixtime,
    int64_t ticksPerSecond,
    int32_t* errorFlag,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// CAST(TIMESTAMP AS TIMESTAMP WITH TIME ZONE) over 'ticks', the INT64 view of
/// the timestamp column: pack(Timestamp::toMillis(), UTC) of
/// TimestampWithTimeZoneType.h, the millisecond floored toward minus infinity
/// and shifted over the 12-bit zone key, 0 for UTC. One of 'ticksPerMilli' and
/// 'millisPerTick' is 1. A millisecond outside the packed range sets
/// kArithmeticOverflowBit in 'errorFlag' and writes the pinned extreme. A null
/// row stays null and is not evaluated.
std::unique_ptr<cudf::column> timestampToTimestampWithTimeZone(
    cudf::column_view ticks,
    int64_t ticksPerMilli,
    int64_t millisPerTick,
    int32_t* errorFlag,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Patch 128: the two outputs of fromBase().
struct FromBaseColumns {
  /// INT64, the parsed value of each row, 0 where 'valid' is false.
  std::unique_ptr<cudf::column> value;
  /// BOOL8 with no null mask, from get_temp_mr(): false for a string that is
  /// no number of the radix, for a value past INT64 and for a null row;
  /// both paths drop it before eval() returns.
  std::unique_ptr<cudf::column> valid;
};

/// from_base(VARCHAR, radix) over 'strings' with the semantics of
/// FromBaseFunction in velox/functions/prestosql/Arithmetic.h: one optional
/// leading '+', then what std::from_chars accepts in 'radix' (an optional '-',
/// at least one digit of the radix, letters of either case) up to the end of
/// the string. A string that is not such a number sets kInvalidArgumentBit, a
/// number past INT64 sets kArithmeticOverflowBit; both write 0 to their row,
/// which the error that the flag raises then discards. A null row stays null
/// and is not evaluated.
///
/// Patch 128: 'value' is that column, byte for byte, from 'mr'. 'valid' is
/// written on every row, the strict path included (one byte store per row,
/// noise next to the parse; a flag that skips the store was considered and
/// not taken, so the kernel stays one struct): the lenient twin try_from_base
/// (FromBaseFunction) builds its null mask from it with cudf::bools_to_mask,
/// NULL on exactly the rows the CPU raises on.
FromBaseColumns fromBase(
    cudf::column_view strings,
    int32_t radix,
    int32_t* errorFlag,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Patch 121: the two outputs of iso8601ToTimestampWithTimeZone().
struct Iso8601Columns {
  /// INT64, the packed TIMESTAMP WITH TIME ZONE of each row.
  std::unique_ptr<cudf::column> packed;
  /// BOOL8, false where the string spells no timestamp.
  std::unique_ptr<cudf::column> valid;
};

/// Patch 121: from_iso8601_timestamp(VARCHAR) over 'strings' with the grammar
/// of util::fromTimestampWithTimezoneString() in TimestampParseMode::kIso8601
/// (velox/type/TimestampConversion.cpp) in a UTC session: an optional date
/// ([+-]yyyy* with four or more digits, then -[m]m and -[d]d, each optional,
/// a valid calendar date), 'T' and an optional time ([h]h, :[m]m, :[s]s with
/// 60 rolling over, a fraction after '.' or ',' or right after the seconds,
/// the digits past the sixth ignored), then an optional zone: 'Z' or 'Zulu'
/// in any letter case of the last three, or +hh, +hhmm, +hh:mm within
/// -14:00 and +14:00 (the fixed-offset zones of Velox's database); a string
/// without a zone is keyed with UTC, the session zone. 'packed' is the
/// INT64 of TIMESTAMP WITH TIME ZONE (the UTC millisecond shifted over the
/// 12-bit zone key, pack() of TimestampWithTimeZoneType.h); 'valid' is false
/// for a string the CPU rejects, the instants pack() refuses included, and
/// such a row also sets kInvalidArgumentBit in 'errorFlag' and writes 0.
/// Both outputs carry the input's null mask; a null row is not evaluated.
Iso8601Columns iso8601ToTimestampWithTimeZone(
    cudf::column_view strings,
    int32_t* errorFlag,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Patch 121: the two outputs of prestoDateFromVarchar().
struct DateColumns {
  /// TIMESTAMP_DAYS, the days since the epoch of each row.
  std::unique_ptr<cudf::column> days;
  /// BOOL8, false where the string spells no date.
  std::unique_ptr<cudf::column> valid;
};

/// Patch 121: CAST(VARCHAR AS DATE) over 'strings' with the grammar of the
/// Presto cast (PrestoCastHooks::castStringToDate(), util::fromDateString()
/// in ParseMode::kPrestoCast): ASCII whitespace dropped from either end, an
/// optional sign, the year's digits (any count), '-', a month and '-' and a
/// day of one or two digits each, a valid calendar date whose days since the
/// epoch fit int32. 'valid' is false for any other string, the case the CPU
/// raises "Cannot cast VARCHAR" for; such a row writes 0. Both outputs carry
/// the input's null mask; a null row is not evaluated. The host decides
/// between the cast's error and the NULL of TRY_CAST, so there is no error
/// flag.
DateColumns prestoDateFromVarchar(
    cudf::column_view strings,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Patch 124: the most WHEN branches and the most AND-terms over all of them
/// that firstMatchGatherMap() reads; the parameter block below is sized by
/// them, and the rewrite in ExpressionEvaluator.cpp keeps a larger CASE on
/// the nested switch path (the telemetry's largest has 21 branches).
constexpr int32_t kMaxFirstMatchBranches = 64;
constexpr int32_t kMaxFirstMatchTerms = 64;

/// Patch 124: the inputs of firstMatchGatherMap(), passed by value to the
/// kernel (about 1.8 KB, within the 4 KB a launch takes), so that no device
/// view is created and nothing is copied or synchronized per batch beyond
/// the launch itself. Term t is a BOOL8 column_view: its base data pointer
/// (head(), before the offset), its null mask (nullptr when it has no null)
/// and its offset, applied to both in the kernel, so a sliced view reads
/// right. The terms of condition i are termBegin[i] to termBegin[i + 1] - 1,
/// in WHEN order; termBegin[numConditions] == numTerms. target[i] for i <
/// numConditions is the row of the constants table that holds THEN_i when it
/// is a constant, or -(slot + 1) for the column-valued branch in slot 'slot'
/// (0-based, in branch order, the ELSE last); target[numConditions] the same
/// for the ELSE, the table's row numConditions when it is a constant or
/// absent. constRows is the row count of the constants table, numConditions
/// + 1.
struct FirstMatchArgs {
  int32_t numConditions;
  int32_t numTerms;
  int32_t constRows;
  uint8_t const* termData[kMaxFirstMatchTerms];
  cudf::bitmask_type const* termMask[kMaxFirstMatchTerms];
  int32_t termOffset[kMaxFirstMatchTerms];
  int32_t termBegin[kMaxFirstMatchBranches + 1];
  int32_t target[kMaxFirstMatchBranches + 1];
};
static_assert(
    sizeof(FirstMatchArgs) <= 4096,
    "FirstMatchArgs must fit the kernel parameter space");

/// Patch 124: the selection of first_match_case (FirstMatchCaseExpression):
/// INT32 without nulls, one entry per row of the batch. Row r's entry is
/// decided by idx(r), the first condition whose terms are all valid and true
/// at r (a NULL term is not true; a NULL condition does not stop the scan),
/// numConditions when none is. With 'writeConstantRowIndex' the entry is
/// idx(r), the row of the constants table whose values and branch flags the
/// caller gathers; otherwise it is the gather index into the constants table
/// concatenated with the column branches: target[idx] when that is a table
/// row, else constRows + slot * numRows + r for the column branch in 'slot'.
/// One launch per batch, none for an empty one; nothing waits.
std::unique_ptr<cudf::column> firstMatchGatherMap(
    FirstMatchArgs const& args,
    cudf::size_type numRows,
    bool writeConstantRowIndex,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Patch 121: the calendar fields date_parse parsed from its strings, INT32
/// columns over the same rows that each start at their first row (fresh
/// columns): 'year' always, its null mask marking the strings the format
/// rejected; the others absent when the format has no specifier for them.
struct CalendarFieldViews {
  cudf::column_view year;
  std::optional<cudf::column_view> month;
  std::optional<cudf::column_view> day;
  std::optional<cudf::column_view> hour;
  std::optional<cudf::column_view> minute;
  std::optional<cudf::column_view> second;
};

/// Patch 121: the two outputs of timestampFromCalendarFields().
struct TimestampColumns {
  /// INT64, the ticks of each row's instant, with the year's null mask.
  std::unique_ptr<cudf::column> ticks;
  /// BOOL8 without nulls, false for a null row and where the fields spell no
  /// date or time.
  std::unique_ptr<cudf::column> valid;
};

/// Patch 121: the instant of date_parse's parsed fields (DateParseFunction):
/// a field the format lacks takes the CPU parser's default, 1 for the month
/// and the day and 0 for the time; a row is valid when its month lies in
/// 1..12, its day in 1..the length of that month of that year, its hour
/// below 24 and its minute and second below 60, the checks of the CPU's
/// DateTimeFormatter; 'ticks' is then the UTC instant in 'ticksPerSecond'
/// ticks per second, computed through days_from_civil in int64 (a negative or
/// five-digit year included), and 0 for an instant the ticks cannot hold,
/// which the caller's year-range check raises for before any use.
TimestampColumns timestampFromCalendarFields(
    CalendarFieldViews const& fields,
    int64_t ticksPerSecond,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Patch 86: Presto's json_extract_scalar result from the raw JSON tokens
/// cudf::get_json_object returns (quotes kept, no escape decoding): a NULL
/// or empty token, an object or array token, the literal null, a malformed
/// string escape or a token that is not a JSON string, number, true or false
/// gives NULL; a string gives its characters with the JSON escapes decoded
/// (\uXXXX and surrogate pairs to UTF-8); a number or boolean is kept as is.
std::unique_ptr<cudf::column> jsonScalarFromTokens(
    cudf::column_view tokens,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Patch 60: device layout of the time zone transition tables that
/// castTimestampWithTimeZone() reads: for the zone key k (0 <= k < numKeys) the
/// entries [keyStart[k], keyStart[k + 1]) of 'beginSeconds' (ascending UTC
/// seconds at which an offset period starts) and 'offsetSeconds' (the zone's
/// UTC offset in that period). A key without entries is UTC. Built by
/// prestosql::ZoneTransitions (TimestampWithTimeZoneFunctions.cpp).
struct ZoneTransitionsView {
  int32_t const* keyStart;
  int64_t const* beginSeconds;
  int32_t const* offsetSeconds;
  int32_t numKeys;
};

enum class TimestampWithTimeZoneCastTarget : int32_t {
  kTimestamp = 0,
  kDate = 1,
};

/// CAST(TIMESTAMP WITH TIME ZONE AS TIMESTAMP | DATE) over 'packed', the
/// INT64 of the type: the UTC millisecond of the value plus the offset of the
/// value's own zone (its key) at that instant, as the CPU's
/// Timestamp::toTimezone() gives it, then either the TIMESTAMP of that local
/// wall time in the unit named by 'timestampType' (one of 'ticksPerMilli' and
/// 'millisPerTick' is 1; a tick past INT64 sets kArithmeticOverflowBit) or
/// the DATE of it (TIMESTAMP_DAYS, the floor of the local millisecond over a
/// day, util::toDate()). A null row stays null and is not evaluated.
std::unique_ptr<cudf::column> castTimestampWithTimeZone(
    cudf::column_view packed,
    ZoneTransitionsView zones,
    TimestampWithTimeZoneCastTarget target,
    cudf::data_type timestampType,
    int64_t ticksPerMilli,
    int64_t millisPerTick,
    int32_t* errorFlag,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// The UTC millisecond of each packed TIMESTAMP WITH TIME ZONE value, INT64:
/// the value shifted over its zone key, which is what the type compares and
/// hashes by. A null row stays null.
std::unique_ptr<cudf::column> unpackMillisUtc(
    cudf::column_view packed,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// at_timezone(TIMESTAMP WITH TIME ZONE, constant zone) over 'packed', the
/// INT64 of the type: the same instant keyed with 'zoneKey' in the low 12
/// bits. A null row stays null.
std::unique_ptr<cudf::column> atTimezone(
    cudf::column_view packed,
    int64_t zoneKey,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// round(DOUBLE [, decimals]) with the arithmetic of round() in
/// velox/functions/prestosql/ArithmeticImpl.h: NaN and the infinities pass
/// through; 'factor' is 10^decimals, computed once by the caller; the
/// magnitude threshold between the factor path and the truncate path is the
/// CPU's effective one, 2^44. A null row stays null.
std::unique_ptr<cudf::column> roundDouble(
    cudf::column_view number,
    int32_t decimals,
    double factor,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Whether each string of 'strings' spells a REAL or DOUBLE to the Presto cast
/// (PrestoCastHooks::doCastToFloatingPoint()): after ASCII whitespace is
/// dropped from both ends, an optional sign, then digits with an optional
/// fraction or a fraction alone, then an optional exponent with digits; or NaN
/// or Infinity in exactly that case; with 'lenient' (patch 41) also inf,
/// infinity and nan in any letter case, the spellings the CPU admits under
/// cast_string_to_floating_point_lenient_inf_nan. A BOOL8 column with the
/// input's nulls.
std::unique_ptr<cudf::column> prestoFloatingPointValid(
    cudf::column_view strings,
    bool lenient,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Patch 130: to_hex(VARBINARY): two upper-case hex characters per byte of
/// each row of 'bytes' (a STRING column of arbitrary bytes), a STRING column
/// with the input's null mask; a null row has no characters. The characters of
/// one batch must stay below 2 GiB (INT32 offsets, checked).
std::unique_ptr<cudf::column> bytesToUpperHex(
    cudf::column_view bytes,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Patch 130: the raw bytes of fixed-width hex digests: row i of 'digests' (a
/// STRING column of 2 * digestBytes hex characters per row, either case, no
/// null mask, as cudf::hashing::md5 / sha256 return) decoded to digestBytes
/// bytes, with the null mask of 'nullSource' (the digest's input, as many
/// rows); a null row has no bytes. Presto's md5 and sha256 return these bytes.
std::unique_ptr<cudf::column> hexDigestToBytes(
    cudf::column_view digests,
    cudf::column_view nullSource,
    cudf::size_type digestBytes,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Patch 130: crc32(VARBINARY): zlib's CRC-32 (CRC-32/IEEE, polynomial
/// 0xEDB88320 reflected, initial 0xFFFFFFFF, final complement) over the bytes
/// of each row of 'bytes', zero-extended into an INT64 column with the input's
/// null mask; crc32('') is 0. No error flag: no row can fail.
std::unique_ptr<cudf::column> crc32(
    cudf::column_view bytes,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Patch 131: cast(DOUBLE AS VARCHAR) as Presto prints it (velox/type/
/// Conversions.h with the Presto cast policy, legacy_cast off and the gflag
/// experimental_enable_legacy_cast off): "NaN", "Infinity", "-Infinity";
/// "0.0" and "-0.0"; the shortest round-trip digits in fixed notation with
/// ".0" appended to an integer for 0.001 <= |v| < 1e7; otherwise 17
/// significant digits, correctly rounded with ties to even, as "d.dddE-5"
/// with no "+" and no leading exponent zeros. A STRING column with the
/// input's null mask; at most 24 bytes per row; the bytes of one batch must
/// stay below 2 GiB (INT32 offsets, checked). No error flag: no row can
/// fail. The arithmetic is PrestoDoubleFormatter.h's.
/// Patch 131 (review): that header is host-compilable for an offline harness
/// (the Mac clang scratch harness); no in-tree test includes it.
std::unique_ptr<cudf::column> prestoDoubleToVarchar(
    cudf::column_view doubles,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

} // namespace facebook::velox::cudf_velox::aot
