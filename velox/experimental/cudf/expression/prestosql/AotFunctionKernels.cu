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

// Patch 39: see AotFunctionKernels.h. The row functions repeat, line for line,
// the bodies of the cudf::transform UDFs they replace (UnixtimeFunctions.cpp,
// TimestampWithTimeZoneFunctions.cpp and ExpressionEvaluator.cpp at 12c6a1790),
// so that every value and every error case is the same, with one exception
// noted at RoundDoubleRow (the magnitude threshold, now the CPU's); only the
// launch, the null stencil and the error reporting differ. The device math
// (isnan, isfinite, floor, round, trunc, fabs) is the CUDA math API the UDF
// text used, declared through <cuda_runtime.h>. Velox headers cannot be
// included in this translation unit (nvcc), as in
// DecimalExpressionKernelsGpu.cu.

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/expression/prestosql/AotFunctionKernels.h"
// Patch 131 (review): the formatter core (host-compilable, offline harness).
#include "velox/experimental/cudf/expression/prestosql/PrestoDoubleFormatter.h"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/grid_1d.cuh>
#include <cudf/detail/utilities/host_vector.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf/transform.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <thrust/reduce.h>
#include <thrust/scan.h>

#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <utility>

namespace facebook::velox::cudf_velox::aot {
namespace {

constexpr int32_t kBlockSize = 256;

// The host copies the input's null mask onto the output, so the bit of row
// 'idx' is bit 'idx'; nullptr means every row is valid. A null row is not
// evaluated, as under cudf::transform: it raises no error whatever its slot
// holds, and its output slot takes a zero.
__device__ inline bool isRowValid(
    cudf::bitmask_type const* nullMask,
    cudf::size_type idx) {
  return nullMask == nullptr || cudf::bit_is_set(nullMask, idx);
}

// Grid-stride loop over the rows: each thread ORs the error bits of its rows
// into a register and performs at most one atomicOr when it finishes, as the
// decimal kernels of DecimalExpressionKernelsGpu.cu do.
template <typename RowOp>
__global__ void
rowKernel(cudf::size_type size, RowOp rowOp, int32_t* errorFlag) {
  int32_t localStatus = 0;
  auto idx = cudf::detail::grid_1d::global_thread_id();
  auto const stride = cudf::detail::grid_1d::grid_stride();
  for (; idx < static_cast<cudf::thread_index_type>(size); idx += stride) {
    rowOp(static_cast<cudf::size_type>(idx), localStatus);
  }
  if (localStatus != 0 && errorFlag != nullptr) {
    atomicOr(errorFlag, localStatus);
  }
}

// One launch per call, none for an empty column. Nothing here waits.
template <typename RowOp>
void launch(
    cudf::size_type size,
    RowOp rowOp,
    int32_t* errorFlag,
    cuda::stream_ref stream) {
  if (size == 0) {
    return;
  }
  cudf::detail::grid_1d const grid{size, kBlockSize};
  rowKernel<<<grid.num_blocks, kBlockSize, 0, stream.get()>>>(
      size, rowOp, errorFlag);
  CUDF_CUDA_TRY(cudaGetLastError());
}

// An output of 'type' with the rows of 'input' and a copy of its null mask,
// the stencil the kernels skip by, as output_nullability::PRESERVE of
// cudf::transform gives. The copy and the allocation are asynchronous; the
// null count is the input's, which the host knows.
std::unique_ptr<cudf::column> makeOutputLike(
    cudf::column_view input,
    cudf::data_type type,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto nullMask = cudf::copy_bitmask(
      input, stream, cudf::memory_resources{mr, get_temp_mr()});
  return cudf::make_fixed_width_column(
      type, input.size(), std::move(nullMask), input.null_count(), stream, mr);
}

// velox_from_unixtime of UnixtimeFunctions.cpp: fromUnixtime() of
// velox/functions/prestosql/DateTimeImpl.h, scaled to the unit.
struct FromUnixtimeRow {
  double const* unixtime;
  int64_t* out;
  cudf::bitmask_type const* nullMask;
  int64_t ticksPerSecond;

  __device__ void operator()(cudf::size_type idx, int32_t& localStatus) const {
    if (!isRowValid(nullMask, idx)) {
      out[idx] = 0;
      return;
    }
    constexpr int64_t kMaxMillis = 9'223'372'036'854'775'807LL;
    constexpr int64_t kMinMillis = -kMaxMillis - 1;
    constexpr int64_t kMaxSeconds = kMaxMillis / 1'000;
    constexpr int64_t kMinSeconds = kMinMillis / 1'000 - 1;
    const double value = unixtime[idx];
    int64_t millis;
    if (isnan(value)) {
      millis = 0;
    } else if (value >= static_cast<double>(kMaxSeconds)) {
      millis = kMaxMillis;
    } else if (value <= static_cast<double>(kMinSeconds)) {
      millis = kMinMillis;
    } else {
      double seconds = floor(value);
      // llround() of the CPU: the argument lies in [0, 1000), where rounding
      // half away from zero and converting is the same.
      long long fraction =
          static_cast<long long>(round((value - seconds) * 1'000.0));
      if (fraction == 1'000) {
        seconds += 1.0;
        fraction = 0;
      }
      millis = static_cast<int64_t>(seconds) * 1'000 + fraction;
    }
    if (ticksPerSecond == 1) {
      out[idx] = millis / 1'000 - (millis % 1'000 < 0 ? 1 : 0);
      return;
    }
    const int64_t ticksPerMilli = ticksPerSecond / 1'000;
    if (millis > kMaxMillis / ticksPerMilli ||
        millis < kMinMillis / ticksPerMilli) {
      // The UDF returned cudf::errc::ARITHMETIC_OVERFLOW here and the call
      // failed; the flag fails the batch once the host reads it, and the slot
      // holds the pinned extreme until then.
      localStatus |= kArithmeticOverflowBit;
      out[idx] = millis > 0 ? kMaxMillis : kMinMillis;
      return;
    }
    out[idx] = millis * ticksPerMilli;
  }
};

// velox_timestamp_to_timestamp_with_time_zone of
// TimestampWithTimeZoneFunctions.cpp: pack(Timestamp::toMillis(), 0) of
// TimestampWithTimeZoneType.h over the ticks of the column. The product takes
// the place of the shift, which C++17 leaves undefined for a negative value;
// the bounds keep it in range.
struct TimestampToTimestampWithTimeZoneRow {
  int64_t const* ticks;
  int64_t* out;
  cudf::bitmask_type const* nullMask;
  int64_t ticksPerMilli;
  int64_t millisPerTick;

  __device__ void operator()(cudf::size_type idx, int32_t& localStatus) const {
    if (!isRowValid(nullMask, idx)) {
      out[idx] = 0;
      return;
    }
    constexpr int64_t kMaxMillisUtc = 2'251'799'813'685'247LL;
    constexpr int64_t kMinMillisUtc = -kMaxMillisUtc - 1;
    const int64_t value = ticks[idx];
    int64_t millis = value / ticksPerMilli;
    if (value % ticksPerMilli < 0) {
      millis -= 1;
    }
    if (millis > kMaxMillisUtc / millisPerTick ||
        millis < kMinMillisUtc / millisPerTick) {
      localStatus |= kArithmeticOverflowBit;
      out[idx] = (millis > 0 ? kMaxMillisUtc : kMinMillisUtc) * 4'096LL;
      return;
    }
    out[idx] = millis * millisPerTick * 4'096LL;
  }
};

// velox_at_timezone of TimestampWithTimeZoneFunctions.cpp:
// pack(unpackMillisUtc(value), zoneKey), the low 12 bits take the key.
struct AtTimezoneRow {
  int64_t const* packed;
  int64_t* out;
  cudf::bitmask_type const* nullMask;
  int64_t zoneKey;

  __device__ void operator()(cudf::size_type idx, int32_t& /*localStatus*/)
      const {
    if (!isRowValid(nullMask, idx)) {
      out[idx] = 0;
      return;
    }
    out[idx] = (packed[idx] & ~4'095LL) | zoneKey;
  }
};

// velox_round_double of ExpressionEvaluator.cpp: round() of
// velox/functions/prestosql/ArithmeticImpl.h for a double, so that
// round(2.675, 2) is 2.68 on the GPU as on the CPU, by the same
// round(x * factor) / factor arithmetic.
struct RoundDoubleRow {
  double const* number;
  double* out;
  cudf::bitmask_type const* nullMask;
  int32_t decimals;
  double factor;

  __device__ void operator()(cudf::size_type idx, int32_t& /*localStatus*/)
      const {
    if (!isRowValid(nullMask, idx)) {
      out[idx] = 0.0;
      return;
    }
    const double value = number[idx];
    if (!isfinite(value)) {
      out[idx] = value;
      return;
    }
    if (decimals == 0) {
      out[idx] = round(value);
      return;
    }
    if (decimals < 0) {
      out[idx] = round(value * factor) / factor;
      return;
    }
    const double truncated = trunc(value);
    const double fraction = value - truncated;
    if (fraction == 0.0) {
      out[idx] = value;
      return;
    }
    // Threshold of the CPU: below it the factor multiply loses less than the
    // truncate-and-add path. ArithmeticImpl.h spells it 17592186044415.F, a
    // float, which is 2^44 = 17592186044416 once promoted for the comparison;
    // the UDF compared against the double 17592186044415.0 and so sent |x| in
    // [17592186044415, 17592186044416) down the other path, where
    // round(17592186044415.25, 300) was the value on the GPU and infinity on
    // the CPU. The CPU's effective threshold, so that both agree everywhere.
    if (fabs(value) < 17592186044416.0) {
      out[idx] = round(value * factor) / factor;
      return;
    }
    const double roundedFractions = round(fraction * factor) / factor;
    out[idx] = truncated + roundedFractions;
  }
};

// Whether the 'length' bytes at 'text' spell 'word', a lower-case ASCII
// word of 'wordLength' bytes, in any letter case: the CPU's
// equalsIgnoreAsciiCase() of PrestoCastHooks.cpp (patch 41).
__device__ inline bool equalsIgnoreAsciiCase(
    unsigned char const* text,
    int length,
    char const* word,
    int wordLength) {
  if (length != wordLength) {
    return false;
  }
  for (int k = 0; k < length; ++k) {
    unsigned char c = text[k];
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<unsigned char>(c + ('a' - 'A'));
    }
    if (c != static_cast<unsigned char>(word[k])) {
      return false;
    }
  }
  return true;
}

// presto_floating_point_valid of ExpressionEvaluator.cpp: whether 's' is a
// REAL or DOUBLE literal to PrestoCastHooks::doCastToFloatingPoint(). ASCII
// whitespace, bytes 9 to 13 and 28 to 32, is dropped from both ends. With
// 'lenient' (patch 41) the C-style spellings inf, infinity and nan pass in
// any letter case after the optional sign, as isAcceptedInfNanLiteral() of
// PrestoCastHooks.cpp admits them under
// cast_string_to_floating_point_lenient_inf_nan; the nan(...) form and
// every other string keep the strict grammar in both modes.
__device__ inline bool isPrestoFloatingPointLiteral(
    cudf::string_view const& s,
    bool lenient) {
  unsigned char const* d = reinterpret_cast<unsigned char const*>(s.data());
  int n = s.size_bytes();
  int i = 0;
  auto isSpace = [](unsigned char c) {
    return (c >= 9 && c <= 13) || (c >= 28 && c <= 32);
  };
  while (i < n && isSpace(d[i])) {
    ++i;
  }
  while (n > i && isSpace(d[n - 1])) {
    --n;
  }
  if (i < n && (d[i] == '+' || d[i] == '-')) {
    ++i;
  }
  int const rest = n - i;
  if (rest == 3 && d[i] == 'N' && d[i + 1] == 'a' && d[i + 2] == 'N') {
    return true;
  }
  if (rest == 8 && d[i] == 'I' && d[i + 1] == 'n' && d[i + 2] == 'f' &&
      d[i + 3] == 'i' && d[i + 4] == 'n' && d[i + 5] == 'i' &&
      d[i + 6] == 't' && d[i + 7] == 'y') {
    return true;
  }
  if (lenient &&
      (equalsIgnoreAsciiCase(d + i, rest, "nan", 3) ||
       equalsIgnoreAsciiCase(d + i, rest, "inf", 3) ||
       equalsIgnoreAsciiCase(d + i, rest, "infinity", 8))) {
    return true;
  }
  int digits = 0;
  for (; i < n && d[i] >= '0' && d[i] <= '9'; ++i) {
    ++digits;
  }
  if (i < n && d[i] == '.') {
    for (++i; i < n && d[i] >= '0' && d[i] <= '9'; ++i) {
      ++digits;
    }
  }
  if (digits == 0) {
    return false;
  }
  if (i < n && (d[i] == 'e' || d[i] == 'E')) {
    ++i;
    if (i < n && (d[i] == '+' || d[i] == '-')) {
      ++i;
    }
    int exponentDigits = 0;
    for (; i < n && d[i] >= '0' && d[i] <= '9'; ++i) {
      ++exponentDigits;
    }
    if (exponentDigits == 0) {
      return false;
    }
  }
  return i == n;
}

struct PrestoFloatingPointValidRow {
  cudf::column_device_view strings;
  bool* out;
  cudf::bitmask_type const* nullMask;
  bool lenient;

  __device__ void operator()(cudf::size_type idx, int32_t& /*localStatus*/)
      const {
    if (!isRowValid(nullMask, idx)) {
      out[idx] = false;
      return;
    }
    out[idx] = isPrestoFloatingPointLiteral(
        strings.element<cudf::string_view>(idx), lenient);
  }
};

} // namespace

struct DeviceErrorFlag::Impl {
  Impl(cuda::stream_ref stream, rmm::device_async_resource_ref mr)
      : word(1, stream, mr),
        mirror(cudf::detail::make_pinned_vector<int32_t>(1, stream)) {
    CUDF_CUDA_TRY(
        cudaMemsetAsync(word.data(), 0, sizeof(int32_t), stream.get()));
    mirror[0] = 0;
    CUDF_CUDA_TRY(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    // The zero must precede the kernels of every later batch, whatever stream
    // they run on. Once, when the function is built, like the scalars the
    // function constructors synchronize.
    CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
  }

  ~Impl() {
    if (recorded) {
      // Every recorded copy into 'mirror', and the kernels before them, must
      // finish before the buffers are freed: the copies are chained in
      // recordAfterLaunch(), so the last record covers them all. After wait()
      // this returns at once.
      cudaEventSynchronize(event);
    }
    if (event != nullptr) {
      cudaEventDestroy(event);
    }
  }

  rmm::device_uvector<int32_t> word;
  cudf::detail::host_vector<int32_t> mirror;
  cudaEvent_t event{nullptr};
  bool recorded{false};
};

DeviceErrorFlag::DeviceErrorFlag(
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr)
    : impl_(std::make_unique<Impl>(stream, mr)) {}

DeviceErrorFlag::~DeviceErrorFlag() = default;

int32_t* DeviceErrorFlag::data() {
  return impl_->word.data();
}

void DeviceErrorFlag::recordAfterLaunch(cuda::stream_ref stream) {
  if (impl_->recorded) {
    // The batches of a driver run on different streams of the pool, and a GPU
    // consumer does not wait for a batch before the next one is produced, so
    // the copy of the previous batch may still be pending on its stream. The
    // copy of this batch is made to follow it: the one event then covers every
    // launch recorded so far, and the mirror only ever gains bits in host
    // order. The kernel of this batch is already enqueued ahead of this wait;
    // only the 4-byte copy and what follows it on 'stream' wait.
    CUDF_CUDA_TRY(cudaStreamWaitEvent(stream.get(), impl_->event, 0));
  }
  cudf::detail::cuda_memcpy_async<int32_t>(
      impl_->mirror,
      cudf::device_span<int32_t const>{impl_->word.data(), 1},
      stream);
  CUDF_CUDA_TRY(cudaEventRecord(impl_->event, stream.get()));
  impl_->recorded = true;
}

std::optional<int32_t> DeviceErrorFlag::poll() {
  if (!impl_->recorded) {
    return std::nullopt;
  }
  // Named queryStatus: CUDF_CUDA_TRY declares its own `status`, so passing a
  // variable called status would self-initialize it (nvcc warning #549-D).
  auto const queryStatus = cudaEventQuery(impl_->event);
  if (queryStatus == cudaErrorNotReady) {
    // Not an error, but the runtime keeps it as the last error; clear it.
    (void)cudaGetLastError();
    return std::nullopt;
  }
  CUDF_CUDA_TRY(queryStatus);
  return impl_->mirror[0];
}

int32_t DeviceErrorFlag::wait() {
  if (!impl_->recorded) {
    return 0;
  }
  CUDF_CUDA_TRY(cudaEventSynchronize(impl_->event));
  return impl_->mirror[0];
}

std::unique_ptr<cudf::column> fromUnixtime(
    cudf::column_view unixtime,
    int64_t ticksPerSecond,
    int32_t* errorFlag,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  CUDF_EXPECTS(
      unixtime.type().id() == cudf::type_id::FLOAT64,
      "from_unixtime takes a FLOAT64 column");
  auto result = makeOutputLike(
      unixtime, cudf::data_type{cudf::type_id::INT64}, stream, mr);
  launch(
      unixtime.size(),
      FromUnixtimeRow{
          unixtime.data<double>(),
          result->mutable_view().data<int64_t>(),
          result->view().null_mask(),
          ticksPerSecond},
      errorFlag,
      stream);
  result->set_null_count(unixtime.null_count());
  return result;
}

namespace {

// Patch 59: from_base() of FromBaseFunction.cpp. The parse of
// FromBaseFunction in velox/functions/prestosql/Arithmetic.h: one leading '+'
// is skipped, then std::from_chars(begin, end, result, radix) must accept the
// whole rest: an optional '-', then at least one digit of the radix ('0'-'9',
// then 'a'-'z' or 'A'-'Z' as 10-35), and nothing else. A character outside the
// radix, or no digit at all, is "not a valid base-N number"; a value past
// INT64 (2^63 - 1, or 2^63 with the '-') is "out of range", which from_chars
// reports only after every digit was consumed, so an invalid character wins.
struct FromBaseRow {
  cudf::column_device_view strings;
  int64_t* out;
  // Patch 128: false where the row gets no value (a null row, an invalid
  // string, an overflow), true otherwise; the lenient twin's null mask.
  bool* valid;
  int32_t radix;

  __device__ void operator()(cudf::size_type idx, int32_t& localStatus) const {
    if (strings.is_null(idx)) {
      out[idx] = 0;
      valid[idx] = false; // Patch 128
      return;
    }
    auto const s = strings.element<cudf::string_view>(idx);
    auto const* d = reinterpret_cast<unsigned char const*>(s.data());
    int const n = s.size_bytes();
    int i = 0;
    if (i < n && d[i] == '+') {
      ++i;
    }
    bool const negative = i < n && d[i] == '-';
    if (negative) {
      ++i;
    }
    unsigned long long const limit =
        9'223'372'036'854'775'807ULL + (negative ? 1ULL : 0ULL);
    unsigned long long magnitude = 0;
    bool isNumber = i < n; // Patch 128
    bool overflow = false;
    for (; isNumber && i < n; ++i) { // Patch 128
      unsigned char const c = d[i];
      int digit;
      if (c >= '0' && c <= '9') {
        digit = c - '0';
      } else if (c >= 'a' && c <= 'z') {
        digit = c - 'a' + 10;
      } else if (c >= 'A' && c <= 'Z') {
        digit = c - 'A' + 10;
      } else {
        isNumber = false; // Patch 128
        break;
      }
      if (digit >= radix) {
        isNumber = false; // Patch 128
        break;
      }
      if (!overflow) {
        if (magnitude > (limit - digit) / radix) {
          overflow = true;
        } else {
          magnitude = magnitude * radix + digit;
        }
      }
    }
    if (!isNumber) { // Patch 128
      localStatus |= kInvalidArgumentBit;
      out[idx] = 0;
      valid[idx] = false; // Patch 128
      return;
    }
    if (overflow) {
      localStatus |= kArithmeticOverflowBit;
      out[idx] = 0;
      valid[idx] = false; // Patch 128
      return;
    }
    out[idx] = negative ? static_cast<int64_t>(0ULL - magnitude)
                        : static_cast<int64_t>(magnitude);
    valid[idx] = true; // Patch 128
  }
};

} // namespace

// Patch 128: the value column and the per-row validity beside it, see
// AotFunctionKernels.h.
FromBaseColumns fromBase(
    cudf::column_view strings,
    int32_t radix,
    int32_t* errorFlag,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  CUDF_EXPECTS(
      strings.type().id() == cudf::type_id::STRING,
      "from_base takes a STRING column");
  CUDF_EXPECTS(radix >= 2 && radix <= 36, "from_base radix must be in 2..36");
  FromBaseColumns result; // Patch 128
  result.value = makeOutputLike( // Patch 128: today's column, byte for byte
      strings, cudf::data_type{cudf::type_id::INT64}, stream, mr);
  // Patch 128: a plain BOOL8 column with no null mask, from get_temp_mr() as
  // the device view below is: the strict path never reads it and the lenient
  // path consumes it in bools_to_mask(), so both drop it before eval()
  // returns, and the scan filter's hot path keeps one output allocation.
  result.valid = cudf::make_fixed_width_column(
      cudf::data_type{cudf::type_id::BOOL8},
      strings.size(),
      cudf::mask_state::UNALLOCATED,
      stream,
      get_temp_mr());
  // The device view's child (the offsets) lives in memory create() allocates
  // on 'stream' and frees stream-ordered, so it outlives the kernel.
  auto dStrings = cudf::column_device_view::create(strings, stream, get_temp_mr());
  launch(
      strings.size(),
      FromBaseRow{
          *dStrings,
          result.value->mutable_view().data<int64_t>(), // Patch 128
          result.valid->mutable_view().data<bool>(), // Patch 128
          radix},
      errorFlag,
      stream);
  result.value->set_null_count(strings.null_count()); // Patch 128
  return result;
}

// Patch 121 --------------------------------------------------------------------
namespace {

__device__ inline bool isAsciiDigit(unsigned char c) {
  return c >= '0' && c <= '9';
}

// Reads one or two digits at 'pos', as parseDoubleDigit() of
// velox/type/TimestampConversion.cpp does; false when none is there.
__device__ inline bool readOneOrTwoDigits(
    unsigned char const* bytes,
    int size,
    int& pos,
    int& value) {
  if (pos < size && isAsciiDigit(bytes[pos])) {
    value = bytes[pos++] - '0';
    if (pos < size && isAsciiDigit(bytes[pos])) {
      value = value * 10 + (bytes[pos++] - '0');
    }
    return true;
  }
  return false;
}

// isValidDate() of velox/type/TimestampConversion.cpp for a year within the
// range the caller admits.
__device__ inline bool isValidCalendarDate(int64_t year, int month, int day) {
  if (month < 1 || month > 12 || day < 1) {
    return false;
  }
  bool const leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
  int daysInMonth;
  switch (month) {
    case 2:
      daysInMonth = leap ? 29 : 28;
      break;
    case 4:
    case 6:
    case 9:
    case 11:
      daysInMonth = 30;
      break;
    default:
      daysInMonth = 31;
  }
  return day <= daysInMonth;
}

// Days since 1970-01-01 of a proleptic Gregorian date, the arithmetic of
// Howard Hinnant's days_from_civil in int64: cuda::std::chrono::year holds a
// short and would wrap silently for the years the pack bound admits.
__device__ inline int64_t daysFromCivil(int64_t year, int month, int day) {
  year -= month <= 2 ? 1 : 0;
  int64_t const era = (year >= 0 ? year : year - 399) / 400;
  int64_t const yearOfEra = year - era * 400;
  int64_t const dayOfYear =
      (153 * (month + (month > 2 ? -3 : 9)) + 2) / 5 + day - 1;
  int64_t const dayOfEra =
      yearOfEra * 365 + yearOfEra / 4 - yearOfEra / 100 + dayOfYear;
  return era * 146'097 + dayOfEra - 719'468;
}

// from_iso8601_timestamp of Iso8601Functions.cpp: the parse of
// util::fromTimestampWithTimezoneString(kIso8601) in
// velox/type/TimestampConversion.cpp (tryParseTimestampString,
// tryParseDateString in ParseMode::kSparkCast, tryParseTimeString, the zone
// token resolved by tz::locateZone) followed by Timestamp::toGMT() and pack()
// in a UTC session, branch for branch. Writes the packed value and returns
// true, or returns false where the CPU raises a user error: a parser
// rejection, an unknown zone or an instant outside the packed range. Any year
// past a million is rejected up front: its instant lies far beyond that range
// on either side, and the CPU rejects it too, by pack(), by its parser's year
// bound or by an arithmetic overflow, every one a user error.
__device__ inline bool parseIso8601Timestamp(
    cudf::string_view const& text,
    int64_t& packed) {
  auto const* bytes = reinterpret_cast<unsigned char const*>(text.data());
  int const size = text.size_bytes();
  if (size == 0) {
    return false;
  }
  int pos = 0;
  int64_t year = 1970;
  int month = 1;
  int day = 1;
  bool dateGiven = true;
  if (bytes[0] == 'T') {
    // No date: 1970-01-01. The bare "T" is rejected, and the 'T' is the time
    // separator, consumed once ("TT11" fails on the CPU).
    if (size == 1) {
      return false;
    }
    dateGiven = false;
    pos = 1;
  } else {
    bool negativeYear = false;
    if (bytes[pos] == '-') {
      negativeYear = true;
      ++pos;
    } else if (bytes[pos] == '+') {
      ++pos;
    }
    if (pos >= size || !isAsciiDigit(bytes[pos])) {
      return false;
    }
    int const yearStart = pos;
    int64_t yearMagnitude = 0;
    for (; pos < size && isAsciiDigit(bytes[pos]); ++pos) {
      // Saturates: a year this large is rejected below whatever its digits.
      if (yearMagnitude <= 1'000'000) {
        yearMagnitude = yearMagnitude * 10 + (bytes[pos] - '0');
      }
    }
    // ParseMode::kSparkCast: at least four digits of year.
    if (pos - yearStart < 4) {
      return false;
    }
    if (yearMagnitude > 1'000'000) {
      return false;
    }
    year = negativeYear ? -yearMagnitude : yearMagnitude;
    if (pos < size && bytes[pos] != 'T') {
      // The month, then the day, each after a '-'; the year alone and the
      // year and month end the date before the end or a 'T'.
      if (bytes[pos] != '-') {
        return false;
      }
      ++pos;
      if (!readOneOrTwoDigits(bytes, size, pos, month)) {
        return false;
      }
      if (pos < size && bytes[pos] != 'T') {
        if (bytes[pos] != '-') {
          return false;
        }
        ++pos;
        if (pos >= size) {
          return false;
        }
        if (!readOneOrTwoDigits(bytes, size, pos, day)) {
          return false;
        }
        // A full date is followed by the end, a 'T' or a space; the space
        // then fails the zone check, so it fails here.
        if (pos < size && bytes[pos] != 'T') {
          return false;
        }
      }
    }
    if (!isValidCalendarDate(year, month, day)) {
      return false;
    }
  }

  int64_t timeMicros = 0;
  int32_t offsetMinutes = 0;
  int32_t zoneKey = 0;
  if (pos < size) {
    if (dateGiven) {
      // parseTimeSeparator(): the 'T' after the date.
      ++pos;
    }
    // tryParseTimeString(): a time starts with a digit; without one the rest
    // is the zone. A time that starts with a digit and is malformed leaves a
    // digit where the zone must start, which the CPU then rejects.
    if (pos < size && isAsciiDigit(bytes[pos])) {
      int hour = 0;
      int minute = 0;
      int second = 0;
      int32_t micros = 0;
      readOneOrTwoDigits(bytes, size, pos, hour);
      if (hour >= 24) {
        return false;
      }
      if (pos < size && bytes[pos] == ':') {
        ++pos;
        if (!readOneOrTwoDigits(bytes, size, pos, minute) || minute >= 60) {
          return false;
        }
        if (pos < size && bytes[pos] == ':') {
          ++pos;
          if (!readOneOrTwoDigits(bytes, size, pos, second) || second > 60) {
            return false;
          }
          if (pos < size) {
            // The fraction: a '.' or ',' is skipped when present, and the
            // digits that follow are read either way, the first six weighted,
            // the rest ignored. A separator as the last byte fails.
            if (bytes[pos] == '.' || bytes[pos] == ',') {
              ++pos;
            }
            if (pos >= size) {
              return false;
            }
            for (int32_t weight = 100'000;
                 pos < size && isAsciiDigit(bytes[pos]);
                 ++pos, weight /= 10) {
              if (weight > 0) {
                micros += (bytes[pos] - '0') * weight;
              }
            }
          }
        }
      }
      timeMicros = ((hour * 60LL + minute) * 60LL + second) * 1'000'000LL +
          micros;
    }
    if (pos < size) {
      // The zone: 'Z' or an offset, the token being the rest of the string
      // (a space anywhere fails on the CPU, as text after the token).
      unsigned char const first = bytes[pos];
      int const rest = size - pos - 1;
      unsigned char const* token = bytes + pos + 1;
      if (first == 'Z') {
        // tz::locateZone() lowercases the token and maps "z" and "zulu" to
        // UTC (isUtcEquivalentName); the first byte must be the capital 'Z'.
        if (rest != 0 && !equalsIgnoreAsciiCase(token, rest, "ulu", 3)) {
          return false;
        }
      } else if (first == '+' || first == '-') {
        // normalizeTimeZoneOffset(): +hh, +hhmm and +hh:mm, then the index of
        // the fixed-offset zones, which holds every minute of -14:00..+14:00.
        int hours = 0;
        int minutes = 0;
        if (rest == 2 && isAsciiDigit(token[0]) && isAsciiDigit(token[1])) {
          hours = (token[0] - '0') * 10 + (token[1] - '0');
        } else if (
            rest == 4 && isAsciiDigit(token[0]) && isAsciiDigit(token[1]) &&
            isAsciiDigit(token[2]) && isAsciiDigit(token[3])) {
          hours = (token[0] - '0') * 10 + (token[1] - '0');
          minutes = (token[2] - '0') * 10 + (token[3] - '0');
        } else if (
            rest == 5 && isAsciiDigit(token[0]) && isAsciiDigit(token[1]) &&
            token[2] == ':' && isAsciiDigit(token[3]) &&
            isAsciiDigit(token[4])) {
          hours = (token[0] - '0') * 10 + (token[1] - '0');
          minutes = (token[3] - '0') * 10 + (token[4] - '0');
        } else {
          return false;
        }
        if (minutes > 59) {
          return false;
        }
        offsetMinutes = hours * 60 + minutes;
        if (first == '-') {
          offsetMinutes = -offsetMinutes;
        }
        if (offsetMinutes < -840 || offsetMinutes > 840) {
          return false;
        }
        // getTimeZoneID(offsetMinutes) of velox/type/tz/TimeZoneMap.cpp.
        zoneKey = offsetMinutes == 0 ? 0
            : offsetMinutes < 0       ? offsetMinutes + 841
                                      : offsetMinutes + 840;
      } else {
        return false;
      }
    }
  }

  // fromDatetime(), Timestamp::toGMT() for a fixed offset (the seconds shift,
  // the nanoseconds stay) and Timestamp::toMillis(), then the bound of
  // pack(). The year bound above keeps every product within int64.
  int64_t const days = daysFromCivil(year, month, day);
  int64_t const localSeconds = days * 86'400 + timeMicros / 1'000'000;
  int64_t const utcSeconds = localSeconds - offsetMinutes * 60LL;
  int64_t const millis =
      utcSeconds * 1'000 + (timeMicros % 1'000'000) / 1'000;
  constexpr int64_t kMaxMillisUtc = 2'251'799'813'685'247LL;
  constexpr int64_t kMinMillisUtc = -kMaxMillisUtc - 1;
  if (millis > kMaxMillisUtc || millis < kMinMillisUtc) {
    return false;
  }
  // The product takes the place of the shift, as in
  // TimestampToTimestampWithTimeZoneRow; the low 12 bits are the key.
  packed = millis * 4'096LL + zoneKey;
  return true;
}

struct Iso8601TimestampRow {
  cudf::column_device_view strings;
  int64_t* packed;
  bool* valid;
  cudf::bitmask_type const* nullMask;

  __device__ void operator()(cudf::size_type idx, int32_t& localStatus) const {
    if (!isRowValid(nullMask, idx)) {
      packed[idx] = 0;
      valid[idx] = false;
      return;
    }
    int64_t value = 0;
    if (parseIso8601Timestamp(strings.element<cudf::string_view>(idx), value)) {
      packed[idx] = value;
      valid[idx] = true;
      return;
    }
    // The flag lets the lenient function log once that a string gave NULL;
    // the strict one raises from the 'valid' column before it reads the flag.
    localStatus |= kInvalidArgumentBit;
    packed[idx] = 0;
    valid[idx] = false;
  }
};

// CAST(VARCHAR AS DATE) of CastFunction (ExpressionEvaluator.cpp):
// tryParseDateString() of velox/type/TimestampConversion.cpp in
// ParseMode::kPrestoCast, then validDate(), branch for branch. Writes the days
// since the epoch and returns true, or returns false where the CPU raises a
// user error: a parser rejection, a year outside kMinYear..kMaxYear or past
// the int32 arithmetic of its digits (an overflow error there), or a day
// count outside int32.
__device__ inline bool parsePrestoDate(
    cudf::string_view const& text,
    int32_t& days) {
  auto const* bytes = reinterpret_cast<unsigned char const*>(text.data());
  int const size = text.size_bytes();
  auto const isSpace = [](unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' ||
        c == '\r';
  };
  int pos = 0;
  while (pos < size && isSpace(bytes[pos])) {
    ++pos;
  }
  if (pos >= size) {
    return false;
  }
  bool negativeYear = false;
  if (bytes[pos] == '-') {
    negativeYear = true;
    ++pos;
  } else if (bytes[pos] == '+') {
    ++pos;
  }
  if (pos >= size || !isAsciiDigit(bytes[pos])) {
    return false;
  }
  int64_t yearMagnitude = 0;
  for (; pos < size && isAsciiDigit(bytes[pos]); ++pos) {
    // Saturates: a year this large is rejected below whatever its digits.
    if (yearMagnitude <= 1'000'000'000) {
      yearMagnitude = yearMagnitude * 10 + (bytes[pos] - '0');
    }
  }
  // kMaxYear and kMinYear of velox/type/TimestampConversion.h.
  if (yearMagnitude > 292'278'994) {
    return false;
  }
  int64_t const year = negativeYear ? -yearMagnitude : yearMagnitude;
  if (year < -292'275'055) {
    return false;
  }
  if (pos >= size || bytes[pos] != '-') {
    return false;
  }
  ++pos;
  int month = 0;
  int day = 0;
  if (!readOneOrTwoDigits(bytes, size, pos, month)) {
    return false;
  }
  if (pos >= size || bytes[pos] != '-') {
    return false;
  }
  ++pos;
  if (pos >= size) {
    return false;
  }
  if (!readOneOrTwoDigits(bytes, size, pos, day)) {
    return false;
  }
  if (!isValidCalendarDate(year, month, day)) {
    return false;
  }
  while (pos < size && isSpace(bytes[pos])) {
    ++pos;
  }
  if (pos != size) {
    return false;
  }
  int64_t const value = daysFromCivil(year, month, day);
  if (value < -2'147'483'648LL || value > 2'147'483'647LL) {
    return false;
  }
  days = static_cast<int32_t>(value);
  return true;
}

struct PrestoDateRow {
  cudf::column_device_view strings;
  int32_t* days;
  bool* valid;
  cudf::bitmask_type const* nullMask;

  __device__ void operator()(cudf::size_type idx, int32_t& /*localStatus*/)
      const {
    if (!isRowValid(nullMask, idx)) {
      days[idx] = 0;
      valid[idx] = false;
      return;
    }
    int32_t value = 0;
    if (parsePrestoDate(strings.element<cudf::string_view>(idx), value)) {
      days[idx] = value;
      valid[idx] = true;
      return;
    }
    days[idx] = 0;
    valid[idx] = false;
  }
};

// One calendar field of timestampFromCalendarFields() on the device; null
// 'values' for a field the format lacks.
struct CalendarFieldData {
  int32_t const* values;
  cudf::bitmask_type const* nullMask;
};

// date_parse of DateTimeFormatFunctions.cpp, the instant of the parsed
// fields: the range checks of the CPU's DateTimeFormatter (the month in
// 1..12, the day in 1..the month's length for the year, the hour below 24,
// the minute and second below 60; a field the format lacks is 1 for the
// month and day and 0 for the time), then the UTC seconds through
// daysFromCivil and the unit's ticks. 'valid' is written for every row, so
// the column needs no null mask; 'ticks' carries the year's.
struct TimestampFromCalendarRow {
  CalendarFieldData year;
  CalendarFieldData month;
  CalendarFieldData day;
  CalendarFieldData hour;
  CalendarFieldData minute;
  CalendarFieldData second;
  int64_t* ticks;
  bool* valid;
  cudf::bitmask_type const* nullMask;
  int64_t ticksPerSecond;

  __device__ bool readField(
      CalendarFieldData const& field,
      cudf::size_type idx,
      int32_t fallback,
      int32_t& value) const {
    if (field.values == nullptr) {
      value = fallback;
      return true;
    }
    if (field.nullMask != nullptr && !cudf::bit_is_set(field.nullMask, idx)) {
      return false;
    }
    value = field.values[idx];
    return true;
  }

  __device__ void operator()(cudf::size_type idx, int32_t& /*localStatus*/)
      const {
    ticks[idx] = 0;
    valid[idx] = false;
    if (!isRowValid(nullMask, idx)) {
      return;
    }
    int32_t yearValue = 1970;
    int32_t monthValue = 1;
    int32_t dayValue = 1;
    int32_t hourValue = 0;
    int32_t minuteValue = 0;
    int32_t secondValue = 0;
    if (!readField(year, idx, 1970, yearValue) ||
        !readField(month, idx, 1, monthValue) ||
        !readField(day, idx, 1, dayValue) ||
        !readField(hour, idx, 0, hourValue) ||
        !readField(minute, idx, 0, minuteValue) ||
        !readField(second, idx, 0, secondValue)) {
      return;
    }
    if (!isValidCalendarDate(yearValue, monthValue, dayValue) ||
        hourValue < 0 || hourValue > 23 || minuteValue < 0 ||
        minuteValue > 59 || secondValue < 0 || secondValue > 59) {
      return;
    }
    valid[idx] = true;
    int64_t const seconds = daysFromCivil(yearValue, monthValue, dayValue) *
            86'400 +
        hourValue * 3'600LL + minuteValue * 60LL + secondValue;
    // An instant the ticks cannot hold: the caller's year-range check raises
    // for this row before anything reads it.
    constexpr int64_t kMaxValue = 9'223'372'036'854'775'807LL;
    if (seconds > kMaxValue / ticksPerSecond ||
        seconds < (-kMaxValue - 1) / ticksPerSecond) {
      return;
    }
    ticks[idx] = seconds * ticksPerSecond;
  }
};

} // namespace

Iso8601Columns iso8601ToTimestampWithTimeZone(
    cudf::column_view strings,
    int32_t* errorFlag,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  CUDF_EXPECTS(
      strings.type().id() == cudf::type_id::STRING,
      "from_iso8601_timestamp takes a STRING column");
  Iso8601Columns result;
  result.packed =
      makeOutputLike(strings, cudf::data_type{cudf::type_id::INT64}, stream, mr);
  result.valid =
      makeOutputLike(strings, cudf::data_type{cudf::type_id::BOOL8}, stream, mr);
  if (strings.is_empty()) {
    return result;
  }
  // The device view's child (the offsets) lives in memory create() allocates
  // on 'stream' and frees stream-ordered, so it outlives the kernel.
  auto device =
      cudf::column_device_view::create(strings, stream, get_temp_mr());
  launch(
      strings.size(),
      Iso8601TimestampRow{
          *device,
          result.packed->mutable_view().data<int64_t>(),
          result.valid->mutable_view().data<bool>(),
          result.packed->view().null_mask()},
      errorFlag,
      stream);
  result.packed->set_null_count(strings.null_count());
  result.valid->set_null_count(strings.null_count());
  return result;
}

DateColumns prestoDateFromVarchar(
    cudf::column_view strings,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  CUDF_EXPECTS(
      strings.type().id() == cudf::type_id::STRING,
      "The cast from VARCHAR to DATE takes a STRING column");
  DateColumns result;
  result.days = makeOutputLike(
      strings, cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}, stream, mr);
  result.valid =
      makeOutputLike(strings, cudf::data_type{cudf::type_id::BOOL8}, stream, mr);
  if (strings.is_empty()) {
    return result;
  }
  auto device =
      cudf::column_device_view::create(strings, stream, get_temp_mr());
  launch(
      strings.size(),
      PrestoDateRow{
          *device,
          result.days->mutable_view().data<int32_t>(),
          result.valid->mutable_view().data<bool>(),
          result.days->view().null_mask()},
      /*errorFlag=*/nullptr,
      stream);
  result.days->set_null_count(strings.null_count());
  result.valid->set_null_count(strings.null_count());
  return result;
}

TimestampColumns timestampFromCalendarFields(
    CalendarFieldViews const& fields,
    int64_t ticksPerSecond,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  CUDF_EXPECTS(ticksPerSecond > 0, "The ticks per second must be positive");
  const auto fieldData =
      [&](std::optional<cudf::column_view> const& view) -> CalendarFieldData {
    if (!view.has_value()) {
      return CalendarFieldData{nullptr, nullptr};
    }
    CUDF_EXPECTS(
        view->type().id() == cudf::type_id::INT32,
        "A calendar field must be an INT32 column");
    CUDF_EXPECTS(
        view->offset() == 0, "A calendar field must start at its first row");
    CUDF_EXPECTS(
        view->size() == fields.year.size(),
        "A calendar field must have the rows of the year");
    return CalendarFieldData{view->data<int32_t>(), view->null_mask()};
  };
  const auto yearData = fieldData(fields.year);
  TimestampColumns result;
  result.ticks = makeOutputLike(
      fields.year, cudf::data_type{cudf::type_id::INT64}, stream, mr);
  result.valid = cudf::make_fixed_width_column(
      cudf::data_type{cudf::type_id::BOOL8},
      fields.year.size(),
      cudf::mask_state::UNALLOCATED,
      stream,
      mr);
  if (fields.year.is_empty()) {
    return result;
  }
  launch(
      fields.year.size(),
      TimestampFromCalendarRow{
          yearData,
          fieldData(fields.month),
          fieldData(fields.day),
          fieldData(fields.hour),
          fieldData(fields.minute),
          fieldData(fields.second),
          result.ticks->mutable_view().data<int64_t>(),
          result.valid->mutable_view().data<bool>(),
          result.ticks->view().null_mask(),
          ticksPerSecond},
      /*errorFlag=*/nullptr,
      stream);
  result.ticks->set_null_count(fields.year.null_count());
  return result;
}

// Patch 86 ---------------------------------------------------------------------
namespace {

// The size of the UTF-8 encoding of a code point.
__device__ inline int utf8Size(uint32_t cp) {
  return cp < 0x80 ? 1 : cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4;
}

__device__ inline void writeUtf8(char* out, uint32_t cp) {
  if (cp < 0x80) {
    out[0] = static_cast<char>(cp);
  } else if (cp < 0x800) {
    out[0] = static_cast<char>(0xC0 | (cp >> 6));
    out[1] = static_cast<char>(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    out[0] = static_cast<char>(0xE0 | (cp >> 12));
    out[1] = static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out[2] = static_cast<char>(0x80 | (cp & 0x3F));
  } else {
    out[0] = static_cast<char>(0xF0 | (cp >> 18));
    out[1] = static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
    out[2] = static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out[3] = static_cast<char>(0x80 | (cp & 0x3F));
  }
}

__device__ inline int hexValue(unsigned char c) {
  if (c >= '0' && c <= '9') {
    return c - '0';
  }
  if (c >= 'a' && c <= 'f') {
    return c - 'a' + 10;
  }
  if (c >= 'A' && c <= 'F') {
    return c - 'A' + 10;
  }
  return -1;
}

// The 4 hex digits at d[i..i+3] within d[0..n); -1 when malformed or short.
__device__ inline int32_t hex4(unsigned char const* d, int n, int i) {
  if (i + 4 > n) {
    return -1;
  }
  int32_t v = 0;
  for (int k = 0; k < 4; ++k) {
    int const h = hexValue(d[i + k]);
    if (h < 0) {
      return -1;
    }
    v = (v << 4) | h;
  }
  return v;
}

// Decodes the JSON string token d[0..n) (quotes included) into 'out' when it
// is not null and returns the decoded size, or -1 when the escapes are
// malformed (a lone surrogate, an unknown escape, an unterminated string):
// simdjson rejects such a document and the CPU returns NULL.
__device__ int32_t
decodeJsonString(unsigned char const* d, int n, char* out) {
  if (n < 2 || d[0] != '"' || d[n - 1] != '"') {
    return -1;
  }
  int32_t size = 0;
  int const end = n - 1;
  for (int i = 1; i < end; ++i) {
    unsigned char const c = d[i];
    if (c != '\\') {
      if (out != nullptr) {
        out[size] = static_cast<char>(c);
      }
      ++size;
      continue;
    }
    if (i + 1 >= end) {
      return -1;
    }
    unsigned char const e = d[++i];
    char plain = 0;
    switch (e) {
      case '"':
        plain = '"';
        break;
      case '\\':
        plain = '\\';
        break;
      case '/':
        plain = '/';
        break;
      case 'b':
        plain = '\b';
        break;
      case 'f':
        plain = '\f';
        break;
      case 'n':
        plain = '\n';
        break;
      case 'r':
        plain = '\r';
        break;
      case 't':
        plain = '\t';
        break;
      case 'u': {
        int32_t cp = hex4(d, end, i + 1);
        if (cp < 0) {
          return -1;
        }
        i += 4;
        if (cp >= 0xD800 && cp <= 0xDBFF) {
          // A high surrogate must be followed by \uDC00..\uDFFF.
          if (i + 2 < end && d[i + 1] == '\\' && d[i + 2] == 'u') {
            int32_t const low = hex4(d, end, i + 3);
            if (low < 0xDC00 || low > 0xDFFF) {
              return -1;
            }
            cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
            i += 6;
          } else {
            return -1;
          }
        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
          return -1;
        }
        if (out != nullptr) {
          writeUtf8(out + size, static_cast<uint32_t>(cp));
        }
        size += utf8Size(static_cast<uint32_t>(cp));
        continue;
      }
      default:
        return -1;
    }
    if (out != nullptr) {
      out[size] = plain;
    }
    ++size;
  }
  return size;
}

// RFC 8259 number: -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?
__device__ bool isJsonNumber(unsigned char const* d, int n) {
  int i = 0;
  if (i < n && d[i] == '-') {
    ++i;
  }
  if (i >= n) {
    return false;
  }
  if (d[i] == '0') {
    ++i;
  } else if (d[i] >= '1' && d[i] <= '9') {
    while (i < n && d[i] >= '0' && d[i] <= '9') {
      ++i;
    }
  } else {
    return false;
  }
  if (i < n && d[i] == '.') {
    ++i;
    int const start = i;
    while (i < n && d[i] >= '0' && d[i] <= '9') {
      ++i;
    }
    if (i == start) {
      return false;
    }
  }
  if (i < n && (d[i] == 'e' || d[i] == 'E')) {
    ++i;
    if (i < n && (d[i] == '+' || d[i] == '-')) {
      ++i;
    }
    int const start = i;
    while (i < n && d[i] >= '0' && d[i] <= '9') {
      ++i;
    }
    if (i == start) {
      return false;
    }
  }
  return i == n;
}

__device__ bool equalsLiteral(unsigned char const* d, int n, char const* lit) {
  int k = 0;
  for (; lit[k] != 0; ++k) {
    if (k >= n || d[k] != static_cast<unsigned char>(lit[k])) {
      return false;
    }
  }
  return k == n;
}

// The scalar value of a raw JSON token: pass 1 (chars == nullptr) writes the
// output size and validity of every row, pass 2 writes the characters at the
// row's offset.
struct JsonScalarRow {
  cudf::column_device_view tokens;
  cudf::size_type* sizes;
  bool* valid;
  int32_t const* offsets;
  char* chars;

  __device__ void operator()(cudf::size_type idx, int32_t& /*localStatus*/)
      const {
    if (chars == nullptr) {
      sizes[idx] = 0;
      valid[idx] = false;
    }
    if (tokens.is_null(idx)) {
      return;
    }
    // Patch 94: a row pass 1 rejected owns no bytes, but decodeJsonString
    // writes the decoded prefix before it finds the malformed escape (a lone
    // surrogate), so pass 2 would write it into the next rows' characters or
    // past the end of 'chars': skip the row.
    if (chars != nullptr && !valid[idx]) {
      return;
    }
    auto const token = tokens.element<cudf::string_view>(idx);
    auto const* d = reinterpret_cast<unsigned char const*>(token.data());
    int const n = token.size_bytes();
    if (n == 0 || d[0] == '{' || d[0] == '[' || equalsLiteral(d, n, "null")) {
      return;
    }
    char* out = chars == nullptr ? nullptr : chars + offsets[idx];
    if (d[0] == '"') {
      int32_t const size = decodeJsonString(d, n, out);
      if (size < 0) {
        return;
      }
      if (chars == nullptr) {
        sizes[idx] = size;
        valid[idx] = true;
      }
      return;
    }
    if (equalsLiteral(d, n, "true") || equalsLiteral(d, n, "false") ||
        isJsonNumber(d, n)) {
      if (chars == nullptr) {
        sizes[idx] = n;
        valid[idx] = true;
      } else {
        for (int k = 0; k < n; ++k) {
          out[k] = static_cast<char>(d[k]);
        }
      }
    }
  }
};

} // namespace

std::unique_ptr<cudf::column> jsonScalarFromTokens(
    cudf::column_view tokens,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  CUDF_EXPECTS(
      tokens.type().id() == cudf::type_id::STRING,
      "jsonScalarFromTokens takes a STRING column");
  auto const numRows = tokens.size();
  if (numRows == 0) {
    return cudf::make_empty_column(cudf::type_id::STRING);
  }
  auto tempMr = get_temp_mr();
  auto dTokens = cudf::column_device_view::create(tokens, stream, tempMr);
  rmm::device_uvector<cudf::size_type> sizes(numRows, stream, tempMr);
  rmm::device_uvector<bool> valid(numRows, stream, tempMr);
  // Pass 1: sizes and validity.
  launch(
      numRows,
      JsonScalarRow{*dTokens, sizes.data(), valid.data(), nullptr, nullptr},
      nullptr,
      stream);
  // The offsets are the inclusive scan of the sizes behind a leading zero
  // (INT32: the characters of one batch stay far below 2 GiB, checked).
  auto const bytes = thrust::reduce(
      rmm::exec_policy(stream), sizes.begin(), sizes.end(), int64_t{0});
  CUDF_EXPECTS(
      bytes <= std::numeric_limits<int32_t>::max(),
      "json_extract_scalar output exceeds 2 GiB in one batch");
  auto offsetsColumn = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT32},
      numRows + 1,
      cudf::mask_state::UNALLOCATED,
      stream,
      mr);
  auto* offsets = offsetsColumn->mutable_view().data<int32_t>();
  CUDF_CUDA_TRY(cudaMemsetAsync(offsets, 0, sizeof(int32_t), stream.get()));
  thrust::inclusive_scan(
      rmm::exec_policy(stream), sizes.begin(), sizes.end(), offsets + 1);
  rmm::device_uvector<char> chars(static_cast<std::size_t>(bytes), stream, mr);
  // Pass 2: the characters.
  if (bytes > 0) {
    launch(
        numRows,
        JsonScalarRow{
            *dTokens,
            sizes.data(),
            valid.data(),
            offsets,
            chars.data()},
        nullptr,
        stream);
  }
  // The validity of each row (false where the result is NULL).
  cudf::column_view validView(
      cudf::data_type{cudf::type_id::BOOL8}, numRows, valid.data(), nullptr, 0);
  auto [nullMask, nullCount] = cudf::bools_to_mask(validView, stream, mr);
  auto result = cudf::make_strings_column(
      numRows,
      std::move(offsetsColumn),
      chars.release(),
      nullCount,
      std::move(*nullMask));
  // 'sizes', 'valid' and the device view are freed stream-ordered after this
  // returns; the kernels that read them are queued before.
  return result;
}

namespace {

__device__ inline int64_t floorDiv(int64_t value, int64_t divisor) {
  int64_t q = value / divisor;
  if ((value % divisor) < 0) {
    --q;
  }
  return q;
}

// Patch 60: CAST(TIMESTAMP WITH TIME ZONE AS TIMESTAMP | DATE) of
// TimestampWithTimeZoneFunctions.cpp. unpackMillisUtc(), then
// Timestamp::toTimezone(zone of the key): the zone's offset at the instant's
// whole second is added, so the millisecond within the second is kept. The
// offset is the entry of the key's transition table whose period holds the
// second (the first entry before the first period, the last one after the
// tabulated range). TIMESTAMP: the local millisecond in the unit's ticks;
// DATE: the floor of the local millisecond over a day.
struct CastTimestampWithTimeZoneRow {
  int64_t const* packed;
  void* out;
  cudf::bitmask_type const* nullMask;
  ZoneTransitionsView zones;
  int32_t target;
  int64_t ticksPerMilli;
  int64_t millisPerTick;

  __device__ int64_t offsetSecondsAt(int32_t key, int64_t utcSeconds) const {
    if (key < 0 || key >= zones.numKeys) {
      return 0;
    }
    int32_t const lo = zones.keyStart[key];
    int32_t const hi = zones.keyStart[key + 1];
    if (lo == hi) {
      return 0;
    }
    // First entry whose period begins after utcSeconds.
    int32_t l = lo;
    int32_t r = hi;
    while (l < r) {
      int32_t const m = l + (r - l) / 2;
      if (zones.beginSeconds[m] <= utcSeconds) {
        l = m + 1;
      } else {
        r = m;
      }
    }
    return zones.offsetSeconds[l == lo ? lo : l - 1];
  }

  __device__ void operator()(cudf::size_type idx, int32_t& localStatus) const {
    bool const isDate =
        target == static_cast<int32_t>(TimestampWithTimeZoneCastTarget::kDate);
    if (!isRowValid(nullMask, idx)) {
      if (isDate) {
        static_cast<int32_t*>(out)[idx] = 0;
      } else {
        static_cast<int64_t*>(out)[idx] = 0;
      }
      return;
    }
    int64_t const value = packed[idx];
    int64_t const millisUtc = value >> 12; // kMillisShift, arithmetic
    int32_t const key = static_cast<int32_t>(value & 4'095); // kTimezoneMask
    int64_t const localMillis =
        millisUtc + offsetSecondsAt(key, floorDiv(millisUtc, 1'000)) * 1'000;
    if (isDate) {
      static_cast<int32_t*>(out)[idx] =
          static_cast<int32_t>(floorDiv(localMillis, 86'400'000));
      return;
    }
    int64_t ticks;
    if (millisPerTick > 1) {
      ticks = floorDiv(localMillis, millisPerTick);
    } else if (
        localMillis > 9'223'372'036'854'775'807LL / ticksPerMilli ||
        localMillis < (-9'223'372'036'854'775'807LL - 1) / ticksPerMilli) {
      localStatus |= kArithmeticOverflowBit;
      ticks = 0;
    } else {
      ticks = localMillis * ticksPerMilli;
    }
    static_cast<int64_t*>(out)[idx] = ticks;
  }
};

struct UnpackMillisUtcRow {
  int64_t const* packed;
  int64_t* out;
  cudf::bitmask_type const* nullMask;

  __device__ void operator()(cudf::size_type idx, int32_t& /*localStatus*/)
      const {
    out[idx] = isRowValid(nullMask, idx) ? (packed[idx] >> 12) : 0;
  }
};

} // namespace

std::unique_ptr<cudf::column> castTimestampWithTimeZone(
    cudf::column_view packed,
    ZoneTransitionsView zones,
    TimestampWithTimeZoneCastTarget target,
    cudf::data_type timestampType,
    int64_t ticksPerMilli,
    int64_t millisPerTick,
    int32_t* errorFlag,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  CUDF_EXPECTS(
      packed.type().id() == cudf::type_id::INT64,
      "The cast from TIMESTAMP WITH TIME ZONE takes the packed INT64 column");
  bool const isDate = target == TimestampWithTimeZoneCastTarget::kDate;
  auto result = makeOutputLike(
      packed,
      isDate ? cudf::data_type{cudf::type_id::TIMESTAMP_DAYS} : timestampType,
      stream,
      mr);
  launch(
      packed.size(),
      CastTimestampWithTimeZoneRow{
          packed.data<int64_t>(),
          result->mutable_view().head<void>(),
          result->view().null_mask(),
          zones,
          static_cast<int32_t>(target),
          ticksPerMilli,
          millisPerTick},
      errorFlag,
      stream);
  result->set_null_count(packed.null_count());
  return result;
}

std::unique_ptr<cudf::column> unpackMillisUtc(
    cudf::column_view packed,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  CUDF_EXPECTS(
      packed.type().id() == cudf::type_id::INT64,
      "unpackMillisUtc takes the packed INT64 column");
  auto result =
      makeOutputLike(packed, cudf::data_type{cudf::type_id::INT64}, stream, mr);
  launch(
      packed.size(),
      UnpackMillisUtcRow{
          packed.data<int64_t>(),
          result->mutable_view().data<int64_t>(),
          result->view().null_mask()},
      nullptr,
      stream);
  result->set_null_count(packed.null_count());
  return result;
}

std::unique_ptr<cudf::column> timestampToTimestampWithTimeZone(
    cudf::column_view ticks,
    int64_t ticksPerMilli,
    int64_t millisPerTick,
    int32_t* errorFlag,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  CUDF_EXPECTS(
      ticks.type().id() == cudf::type_id::INT64,
      "The cast to TIMESTAMP WITH TIME ZONE takes the INT64 view of the "
      "timestamp column");
  auto result =
      makeOutputLike(ticks, cudf::data_type{cudf::type_id::INT64}, stream, mr);
  launch(
      ticks.size(),
      TimestampToTimestampWithTimeZoneRow{
          ticks.data<int64_t>(),
          result->mutable_view().data<int64_t>(),
          result->view().null_mask(),
          ticksPerMilli,
          millisPerTick},
      errorFlag,
      stream);
  result->set_null_count(ticks.null_count());
  return result;
}

std::unique_ptr<cudf::column> atTimezone(
    cudf::column_view packed,
    int64_t zoneKey,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  CUDF_EXPECTS(
      packed.type().id() == cudf::type_id::INT64,
      "at_timezone takes the packed INT64 of TIMESTAMP WITH TIME ZONE");
  auto result =
      makeOutputLike(packed, cudf::data_type{cudf::type_id::INT64}, stream, mr);
  launch(
      packed.size(),
      AtTimezoneRow{
          packed.data<int64_t>(),
          result->mutable_view().data<int64_t>(),
          result->view().null_mask(),
          zoneKey},
      /*errorFlag=*/nullptr,
      stream);
  result->set_null_count(packed.null_count());
  return result;
}

std::unique_ptr<cudf::column> roundDouble(
    cudf::column_view number,
    int32_t decimals,
    double factor,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  CUDF_EXPECTS(
      number.type().id() == cudf::type_id::FLOAT64,
      "round takes a FLOAT64 column here");
  auto result = makeOutputLike(
      number, cudf::data_type{cudf::type_id::FLOAT64}, stream, mr);
  launch(
      number.size(),
      RoundDoubleRow{
          number.data<double>(),
          result->mutable_view().data<double>(),
          result->view().null_mask(),
          decimals,
          factor},
      /*errorFlag=*/nullptr,
      stream);
  result->set_null_count(number.null_count());
  return result;
}

std::unique_ptr<cudf::column> prestoFloatingPointValid(
    cudf::column_view strings,
    bool lenient,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  CUDF_EXPECTS(
      strings.type().id() == cudf::type_id::STRING,
      "The floating-point validity check takes a STRING column");
  auto result = makeOutputLike(
      strings, cudf::data_type{cudf::type_id::BOOL8}, stream, mr);
  if (strings.is_empty()) {
    return result;
  }
  auto device =
      cudf::column_device_view::create(strings, stream, get_temp_mr());
  launch(
      strings.size(),
      PrestoFloatingPointValidRow{
          *device,
          result->mutable_view().data<bool>(),
          result->view().null_mask(),
          lenient},
      /*errorFlag=*/nullptr,
      stream);
  result->set_null_count(strings.null_count());
  return result;
}

// Patch 130 -------------------------------------------------------------------
namespace {

// One upper-case hex digit: kHexTable of velox/functions/lib/ToHex.h read per
// nibble, pair b of that table being the two digits of byte b.
__device__ inline char upperHexDigit(unsigned int nibble) {
  return static_cast<char>(nibble < 10u ? '0' + nibble : 'A' + nibble - 10u);
}

// The value of one hex character of either letter case; the digest text that
// cudf::hashing writes is ASCII.
__device__ inline unsigned int hexNibble(unsigned char c) {
  return c <= '9'
      ? static_cast<unsigned int>(c - '0')
      : (c | 0x20u) - static_cast<unsigned int>('a') + 10u;
}

// to_hex(VARBINARY) of HashFunctions.cpp, ToHexUtil::toHex() of
// velox/functions/lib/ToHex.h: pass 1 (chars == nullptr) writes the output
// size of every row, two characters per byte and none for a null row; pass 2
// writes the digits at the row's offset. The bytes are read unsigned, as the
// CPU reads them: a char index is negative at or above 0x80. The string is
// read through the device view, so a sliced input reads its own rows.
struct BytesToUpperHexRow {
  cudf::column_device_view bytes;
  cudf::size_type* sizes;
  int32_t const* offsets;
  char* chars;

  __device__ void operator()(cudf::size_type idx, int32_t& /*localStatus*/)
      const {
    if (bytes.is_null(idx)) {
      if (chars == nullptr) {
        sizes[idx] = 0;
      }
      return;
    }
    auto const s = bytes.element<cudf::string_view>(idx);
    int const n = s.size_bytes();
    if (chars == nullptr) {
      // Patch 130 (review): a row of 1 GiB or more saturates its size, so
      // that the host's strict INT32 check fails the batch; 2 * n would wrap
      // negative there and could pass it.
      constexpr int32_t kMaxSize = 2'147'483'647;
      sizes[idx] = n <= kMaxSize / 2 ? 2 * n : kMaxSize;
      return;
    }
    auto const* d = reinterpret_cast<unsigned char const*>(s.data());
    char* out = chars + offsets[idx];
    for (int i = 0; i < n; ++i) {
      unsigned int const b = d[i];
      out[2 * i] = upperHexDigit(b >> 4);
      out[2 * i + 1] = upperHexDigit(b & 15u);
    }
  }
};

// The raw bytes of md5 / sha256 (DigestFunction of HashFunctions.cpp) from
// the fixed-width hex text cudf::hashing writes: pass 1 (bytes == nullptr)
// writes the output size of every row, digestBytes where the digest's input
// is valid and 0 where it is null (libcudf wrote the empty message's digest
// there, with no null mask); pass 2 decodes two characters per byte at the
// row's offset.
struct HexDigestToBytesRow {
  cudf::column_device_view digests;
  cudf::column_device_view nullSource;
  cudf::size_type digestBytes;
  cudf::size_type* sizes;
  int32_t const* offsets;
  char* bytes;

  __device__ void operator()(cudf::size_type idx, int32_t& /*localStatus*/)
      const {
    if (nullSource.is_null(idx)) {
      if (bytes == nullptr) {
        sizes[idx] = 0;
      }
      return;
    }
    if (bytes == nullptr) {
      sizes[idx] = digestBytes;
      return;
    }
    auto const hex = digests.element<cudf::string_view>(idx);
    auto const* h = reinterpret_cast<unsigned char const*>(hex.data());
    auto* out = reinterpret_cast<unsigned char*>(bytes + offsets[idx]);
    for (cudf::size_type j = 0; j < digestBytes; ++j) {
      out[j] = static_cast<unsigned char>(
          (hexNibble(h[2 * j]) << 4) | hexNibble(h[2 * j + 1]));
    }
  }
};

// crc32(VARBINARY) of HashFunctions.cpp: zlib's crc32, folly::crc32_type on
// the CPU (velox/functions/prestosql/BinaryFunctions.h), CRC-32/IEEE in the
// reflected form: polynomial 0xEDB88320, the register all ones at the start,
// each byte folded least significant bit first, the final complement. The
// uint32 is zero-extended into the INT64 slot as the CPU's static_cast is;
// crc32('') is 0. Eight shift / xor steps per byte and no table: a table
// read at data-dependent indices would serialise within a warp.
struct Crc32Row {
  cudf::column_device_view bytes;
  int64_t* out;
  cudf::bitmask_type const* nullMask;

  __device__ void operator()(cudf::size_type idx, int32_t& /*localStatus*/)
      const {
    if (!isRowValid(nullMask, idx)) {
      out[idx] = 0;
      return;
    }
    auto const s = bytes.element<cudf::string_view>(idx);
    auto const* d = reinterpret_cast<unsigned char const*>(s.data());
    int const n = s.size_bytes();
    uint32_t crc = 0xFFFFFFFFu;
    for (int i = 0; i < n; ++i) {
      crc ^= d[i];
      for (int k = 0; k < 8; ++k) {
        crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
      }
    }
    out[idx] = static_cast<int64_t>(crc ^ 0xFFFFFFFFu);
  }
};

// The sum of the per-row sizes of a strings builder, in int64, so that the
// caller checks the INT32 bound of the offsets before the characters are
// allocated. Reads the sum back: the one wait of each builder per batch, as
// jsonScalarFromTokens() has it.
int64_t sumOfSizes(
    rmm::device_uvector<cudf::size_type> const& sizes,
    cuda::stream_ref stream) {
  return thrust::reduce(
      rmm::exec_policy(stream), sizes.begin(), sizes.end(), int64_t{0});
}

// The INT32 offsets column of a strings column from its per-row sizes: the
// inclusive scan behind a leading zero, as jsonScalarFromTokens() builds it.
// The caller has checked the sum against INT32.
std::unique_ptr<cudf::column> offsetsFromSizes(
    rmm::device_uvector<cudf::size_type> const& sizes,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto const numRows = static_cast<cudf::size_type>(sizes.size());
  auto offsetsColumn = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT32},
      numRows + 1,
      cudf::mask_state::UNALLOCATED,
      stream,
      mr);
  auto* offsets = offsetsColumn->mutable_view().data<int32_t>();
  CUDF_CUDA_TRY(cudaMemsetAsync(offsets, 0, sizeof(int32_t), stream.get()));
  thrust::inclusive_scan(
      rmm::exec_policy(stream), sizes.begin(), sizes.end(), offsets + 1);
  return offsetsColumn;
}

} // namespace

std::unique_ptr<cudf::column> bytesToUpperHex(
    cudf::column_view bytes,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  CUDF_EXPECTS(
      bytes.type().id() == cudf::type_id::STRING,
      "to_hex takes a STRING column of bytes");
  auto const numRows = bytes.size();
  if (numRows == 0) {
    return cudf::make_empty_column(cudf::type_id::STRING);
  }
  auto tempMr = get_temp_mr();
  auto dBytes = cudf::column_device_view::create(bytes, stream, tempMr);
  rmm::device_uvector<cudf::size_type> sizes(numRows, stream, tempMr);
  // Pass 1: the sizes.
  launch(
      numRows,
      BytesToUpperHexRow{*dBytes, sizes.data(), nullptr, nullptr},
      /*errorFlag=*/nullptr,
      stream);
  auto const total = sumOfSizes(sizes, stream);
  // Patch 130 (review): strict, so that a saturated row (BytesToUpperHexRow,
  // pass 1) always fails the batch.
  CUDF_EXPECTS(
      total < std::numeric_limits<int32_t>::max(),
      "to_hex output exceeds 2 GiB in one batch");
  auto offsetsColumn = offsetsFromSizes(sizes, stream, mr);
  rmm::device_uvector<char> chars(static_cast<std::size_t>(total), stream, mr);
  // Pass 2: the characters.
  if (total > 0) {
    launch(
        numRows,
        BytesToUpperHexRow{
            *dBytes,
            nullptr,
            offsetsColumn->view().data<int32_t>(),
            chars.data()},
        /*errorFlag=*/nullptr,
        stream);
  }
  // The input's null mask: a null row has no characters, so the column holds
  // no non-empty null. 'sizes' and the device view are freed stream-ordered
  // after this returns; the kernels that read them are queued before.
  auto nullMask = cudf::copy_bitmask(
      bytes, stream, cudf::memory_resources{mr, get_temp_mr()});
  return cudf::make_strings_column(
      numRows,
      std::move(offsetsColumn),
      chars.release(),
      bytes.null_count(),
      std::move(nullMask));
}

std::unique_ptr<cudf::column> hexDigestToBytes(
    cudf::column_view digests,
    cudf::column_view nullSource,
    cudf::size_type digestBytes,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  CUDF_EXPECTS(
      digests.type().id() == cudf::type_id::STRING,
      "The digest decode takes a STRING column of hex digests");
  CUDF_EXPECTS(
      digests.size() == nullSource.size(),
      "The digest decode takes one digest per row of the digest's input");
  CUDF_EXPECTS(digestBytes > 0, "The digest decode takes a positive width");
  auto const numRows = digests.size();
  if (numRows == 0) {
    return cudf::make_empty_column(cudf::type_id::STRING);
  }
  auto tempMr = get_temp_mr();
  auto dDigests = cudf::column_device_view::create(digests, stream, tempMr);
  auto dNullSource =
      cudf::column_device_view::create(nullSource, stream, tempMr);
  rmm::device_uvector<cudf::size_type> sizes(numRows, stream, tempMr);
  // Pass 1: the sizes, digestBytes for a valid input row and 0 for a null one.
  launch(
      numRows,
      HexDigestToBytesRow{
          *dDigests,
          *dNullSource,
          digestBytes,
          sizes.data(),
          nullptr,
          nullptr},
      /*errorFlag=*/nullptr,
      stream);
  auto const total = sumOfSizes(sizes, stream);
  CUDF_EXPECTS(
      total <= std::numeric_limits<int32_t>::max(),
      "A digest output exceeds 2 GiB in one batch");
  auto offsetsColumn = offsetsFromSizes(sizes, stream, mr);
  rmm::device_uvector<char> bytes(static_cast<std::size_t>(total), stream, mr);
  // Pass 2: the bytes.
  if (total > 0) {
    launch(
        numRows,
        HexDigestToBytesRow{
            *dDigests,
            *dNullSource,
            digestBytes,
            nullptr,
            offsetsColumn->view().data<int32_t>(),
            bytes.data()},
        /*errorFlag=*/nullptr,
        stream);
  }
  // The input's null mask, not libcudf's maskless text: a null row has no
  // bytes. 'sizes' and the device views are freed stream-ordered after this
  // returns; the kernels that read them are queued before.
  auto nullMask = cudf::copy_bitmask(
      nullSource, stream, cudf::memory_resources{mr, get_temp_mr()});
  return cudf::make_strings_column(
      numRows,
      std::move(offsetsColumn),
      bytes.release(),
      nullSource.null_count(),
      std::move(nullMask));
}

std::unique_ptr<cudf::column> crc32(
    cudf::column_view bytes,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  CUDF_EXPECTS(
      bytes.type().id() == cudf::type_id::STRING,
      "crc32 takes a STRING column of bytes");
  auto result =
      makeOutputLike(bytes, cudf::data_type{cudf::type_id::INT64}, stream, mr);
  if (bytes.is_empty()) {
    return result;
  }
  auto device = cudf::column_device_view::create(bytes, stream, get_temp_mr());
  launch(
      bytes.size(),
      Crc32Row{
          *device,
          result->mutable_view().data<int64_t>(),
          result->view().null_mask()},
      /*errorFlag=*/nullptr,
      stream);
  result->set_null_count(bytes.null_count());
  return result;
}

// Patch 131 -------------------------------------------------------------------
namespace {

// cast(DOUBLE AS VARCHAR) (CastFunction in ExpressionEvaluator.cpp): pass 1
// (chars == nullptr) writes the size of every row's text, 0 for a null row;
// pass 2 writes the text at the row's offset. Both passes format the row
// into a register buffer with formatPrestoDouble() of
// PrestoDoubleFormatter.h over the __constant__ Dragonbox cache; the value
// is read through the device view, so a sliced input reads its own rows.
struct PrestoDoubleToVarcharRow {
  cudf::column_device_view doubles;
  cudf::size_type* sizes;
  int32_t const* offsets;
  char* chars;

  __device__ void operator()(cudf::size_type idx, int32_t& /*localStatus*/)
      const {
    if (doubles.is_null(idx)) {
      if (chars == nullptr) {
        sizes[idx] = 0;
      }
      return;
    }
    char text[kMaxPrestoDoubleChars];
    int32_t const n = formatPrestoDouble(
        doubles.element<double>(idx), kDragonboxCache, text);
    if (chars == nullptr) {
      sizes[idx] = n;
      return;
    }
    char* out = chars + offsets[idx];
    for (int32_t i = 0; i < n; ++i) {
      out[i] = text[i];
    }
  }
};

} // namespace

std::unique_ptr<cudf::column> prestoDoubleToVarchar(
    cudf::column_view doubles,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  CUDF_EXPECTS(
      doubles.type().id() == cudf::type_id::FLOAT64,
      "cast(DOUBLE AS VARCHAR) takes a FLOAT64 column");
  auto const numRows = doubles.size();
  if (numRows == 0) {
    return cudf::make_empty_column(cudf::type_id::STRING);
  }
  auto tempMr = get_temp_mr();
  auto dDoubles = cudf::column_device_view::create(doubles, stream, tempMr);
  rmm::device_uvector<cudf::size_type> sizes(numRows, stream, tempMr);
  // Pass 1: the sizes.
  launch(
      numRows,
      PrestoDoubleToVarcharRow{*dDoubles, sizes.data(), nullptr, nullptr},
      /*errorFlag=*/nullptr,
      stream);
  auto const total = sumOfSizes(sizes, stream);
  CUDF_EXPECTS(
      total <= std::numeric_limits<int32_t>::max(),
      "cast(DOUBLE AS VARCHAR) output exceeds 2 GiB in one batch");
  auto offsetsColumn = offsetsFromSizes(sizes, stream, mr);
  rmm::device_uvector<char> chars(static_cast<std::size_t>(total), stream, mr);
  // Pass 2: the text.
  if (total > 0) {
    launch(
        numRows,
        PrestoDoubleToVarcharRow{
            *dDoubles,
            nullptr,
            offsetsColumn->view().data<int32_t>(),
            chars.data()},
        /*errorFlag=*/nullptr,
        stream);
  }
  // The input's null mask: a null row has no characters. 'sizes' and the
  // device view are freed stream-ordered after this returns; the kernels
  // that read them are queued before.
  auto nullMask = cudf::copy_bitmask(
      doubles, stream, cudf::memory_resources{mr, get_temp_mr()});
  return cudf::make_strings_column(
      numRows,
      std::move(offsetsColumn),
      chars.release(),
      doubles.null_count(),
      std::move(nullMask));
}

// Patch 124 --------------------------------------------------------------------
namespace {

// The row function of firstMatchGatherMap(): the first condition, in WHEN
// order, whose terms are all valid and true, numConditions when none is. A
// term is read through its column's offset, so a sliced view needs no copy.
struct FirstMatchRow {
  FirstMatchArgs args;
  int32_t* out;
  cudf::size_type numRows;
  bool writeConstantRowIndex;

  __device__ void operator()(cudf::size_type idx, int32_t& /*localStatus*/)
      const {
    int32_t match = args.numConditions;
    for (int32_t i = 0; i < args.numConditions; ++i) {
      bool all = true;
      for (int32_t t = args.termBegin[i]; all && t < args.termBegin[i + 1];
           ++t) {
        auto const row = args.termOffset[t] + idx;
        bool const valid = args.termMask[t] == nullptr ||
            cudf::bit_is_set(args.termMask[t], row);
        all = valid && args.termData[t][row] != 0;
      }
      if (all) {
        match = i;
        break;
      }
    }
    if (writeConstantRowIndex) {
      out[idx] = match;
      return;
    }
    int32_t const target = args.target[match];
    out[idx] = target >= 0
        ? target
        : args.constRows + (-target - 1) * numRows + idx;
  }
};

} // namespace

std::unique_ptr<cudf::column> firstMatchGatherMap(
    FirstMatchArgs const& args,
    cudf::size_type numRows,
    bool writeConstantRowIndex,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  CUDF_EXPECTS(
      args.numConditions >= 1 && args.numConditions <= kMaxFirstMatchBranches,
      "first_match_case takes 1 to kMaxFirstMatchBranches conditions");
  CUDF_EXPECTS(
      args.numTerms >= args.numConditions &&
          args.numTerms <= kMaxFirstMatchTerms,
      "first_match_case takes one term per condition at least and "
      "kMaxFirstMatchTerms at most");
  CUDF_EXPECTS(
      args.termBegin[0] == 0 &&
          args.termBegin[args.numConditions] == args.numTerms,
      "first_match_case: the term ranges must cover the terms");
  auto result = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT32},
      numRows,
      cudf::mask_state::UNALLOCATED,
      stream,
      mr);
  if (numRows == 0) {
    return result;
  }
  launch(
      numRows,
      FirstMatchRow{
          args,
          result->mutable_view().data<int32_t>(),
          numRows,
          writeConstantRowIndex},
      /*errorFlag=*/nullptr,
      stream);
  return result;
}

} // namespace facebook::velox::cudf_velox::aot
