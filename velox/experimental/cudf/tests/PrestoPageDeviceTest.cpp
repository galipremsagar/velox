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

#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/serializers/PrestoPageDevice.h"

#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/device_uvector.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <vector>

namespace facebook::velox::cudf_velox {
namespace {

using detail::StringOffsets;

constexpr int64_t kNoRowCap = std::numeric_limits<int64_t>::max();
constexpr cudf::data_type kInt32{cudf::type_id::INT32};
constexpr cudf::data_type kInt64{cudf::type_id::INT64};

// Checks the device primitives on hand-built, sliced inputs: offsets children
// that start before the column's first row and masks whose first bit is not
// word aligned, which operator-level tests do not reach.
class PrestoPageDeviceTest : public testing::Test {
 protected:
  template <typename T>
  rmm::device_uvector<T> toDevice(const std::vector<T>& values) {
    return cudf::detail::make_device_uvector(
        cudf::host_span<const T>{values.data(), values.size()}, stream_, mr_);
  }

  template <typename T>
  std::vector<T> toHost(const rmm::device_uvector<T>& values) {
    return cudf::detail::make_std_vector(
        cudf::device_span<const T>{values.data(), values.size()}, stream_);
  }

  // Patch 152: the Presto null bytes of 'numRows' rows: bit (7 - k) of byte
  // j is set when row 8 * j + k is null.
  static std::vector<uint8_t> makeNullBytes(
      int32_t numRows,
      const std::function<bool(int32_t)>& isNull) {
    std::vector<uint8_t> bytes((numRows + 7) / 8, 0);
    for (int32_t row = 0; row < numRows; ++row) {
      if (isNull(row)) {
        bytes[row / 8] |= 0x80 >> (row % 8);
      }
    }
    return bytes;
  }

  // Patch 152: appends the bytes of 'value' to 'bytes'.
  template <typename T>
  static void appendValue(std::vector<uint8_t>& bytes, const T& value) {
    const auto* begin = reinterpret_cast<const uint8_t*>(&value);
    bytes.insert(bytes.end(), begin, begin + sizeof(T));
  }

  // Validity mask over 'numBits' bits.
  static std::vector<cudf::bitmask_type> makeMask(
      int64_t numBits,
      const std::function<bool(int64_t)>& valid) {
    std::vector<cudf::bitmask_type> words(
        cudf::util::div_rounding_up_safe<int64_t>(numBits, 32), 0);
    for (int64_t i = 0; i < numBits; ++i) {
      if (valid(i)) {
        cudf::set_bit_unsafe(words.data(), static_cast<cudf::size_type>(i));
      }
    }
    return words;
  }

  std::vector<int64_t> bounds(
      int32_t numRows,
      int64_t fixedBitsPerRow,
      const std::vector<StringOffsets>& strings,
      int64_t pageBytes,
      int64_t maxRows) {
    return detail::prestoPageBoundaries(
        numRows, fixedBitsPerRow, strings, pageBytes, maxRows, stream_, mr_);
  }

  // The pages of ranges whose last page is cut off whatever it holds.
  std::vector<int64_t> boundsInRanges(
      int32_t numRows,
      int64_t fixedBitsPerRow,
      const std::vector<StringOffsets>& strings,
      const std::vector<int64_t>& rangeBounds,
      int64_t pageBytes,
      int64_t maxRows) {
    return boundsInRangesWithMinLastPage(
        numRows, fixedBitsPerRow, strings, rangeBounds, pageBytes, 0, maxRows);
  }

  std::vector<int64_t> boundsInRangesWithMinLastPage(
      int32_t numRows,
      int64_t fixedBitsPerRow,
      const std::vector<StringOffsets>& strings,
      const std::vector<int64_t>& rangeBounds,
      int64_t pageBytes,
      int64_t minLastPageBytes,
      int64_t maxRows) {
    return detail::prestoPageBoundariesInRanges(
        numRows,
        fixedBitsPerRow,
        strings,
        rangeBounds,
        pageBytes,
        minLastPageBytes,
        maxRows,
        stream_,
        mr_);
  }

  // Offsets of 8 strings that start at index 2: the strings are 3, 0, 10, 1,
  // 1, 40, 2 and 2 bytes long, 59 bytes in all.
  const std::vector<int32_t>
      offsets32_{0, 5, 9, 12, 12, 22, 23, 24, 64, 66, 68};
  const std::vector<int64_t> offsets64_{offsets32_.begin(), offsets32_.end()};
  static constexpr int64_t kFirstIndex = 2;
  static constexpr int32_t kNumStrings = 8;

  cuda::stream_ref stream_{cudfGlobalStreamPool().get_stream()};
  rmm::device_async_resource_ref mr_{cudf::get_current_device_resource_ref()};
};

TEST_F(PrestoPageDeviceTest, pageBoundariesWithoutStrings) {
  using Bounds = std::vector<int64_t>;
  // Equal rows make equal pages: 64-bit rows, 16-byte pages.
  EXPECT_EQ(bounds(10, 64, {}, 16, kNoRowCap), (Bounds{0, 2, 4, 6, 8, 10}));
  EXPECT_EQ(bounds(9, 64, {}, 16, kNoRowCap), (Bounds{0, 2, 4, 6, 8, 9}));
  // A row larger than a page is a page.
  EXPECT_EQ(bounds(3, 64, {}, 1, kNoRowCap), (Bounds{0, 1, 2, 3}));
  // The row cap bounds pages that bytes would not.
  EXPECT_EQ(bounds(12, 8, {}, 1024, 5), (Bounds{0, 5, 10, 12}));
  // Rows without columns are split by the row cap alone.
  EXPECT_EQ(bounds(7, 0, {}, 1024, 3), (Bounds{0, 3, 6, 7}));
  EXPECT_EQ(bounds(1, 0, {}, 1024, 3), (Bounds{0, 1}));
  EXPECT_EQ(bounds(0, 64, {}, 16, kNoRowCap), (Bounds{0}));
  // Pages need a positive size and row cap, and rows a non-negative cost.
  EXPECT_THROW(bounds(3, 64, {}, 0, kNoRowCap), cudf::logic_error);
  EXPECT_THROW(
      bounds(3, 64, {}, std::numeric_limits<int64_t>::max(), kNoRowCap),
      cudf::logic_error);
  EXPECT_THROW(bounds(3, 64, {}, 16, 0), cudf::logic_error);
  EXPECT_THROW(bounds(3, -1, {}, 16, kNoRowCap), cudf::logic_error);
}

TEST_F(PrestoPageDeviceTest, pageBoundariesWithStrings) {
  using Bounds = std::vector<int64_t>;
  auto offsets32 = toDevice(offsets32_);
  auto offsets64 = toDevice(offsets64_);
  const StringOffsets strings32{offsets32.data(), kInt32, kFirstIndex};
  const StringOffsets strings64{offsets64.data(), kInt64, kFirstIndex};
  for (const auto& strings : {strings32, strings64}) {
    SCOPED_TRACE(
        testing::Message() << "int64 offsets = "
                           << (strings.offsetsType == kInt64));
    // 8-byte pages and only the string bytes: the cumulative bytes are 3, 3,
    // 13, 14, 15, 55, 57, 59, so the pages end before rows 2 and 5, and the
    // 40-byte row 5 is a page by itself.
    EXPECT_EQ(
        bounds(kNumStrings, 0, {strings}, 8, kNoRowCap),
        (Bounds{0, 2, 5, 6, 8}));
    // The same with the row cap splitting the three-row page.
    EXPECT_EQ(
        bounds(kNumStrings, 0, {strings}, 8, 2), (Bounds{0, 2, 4, 5, 6, 8}));
    // With 32 bits per row besides: cumulative bits 56, 88, 200, 240, 280,
    // 632, 680, 728 against 64-bit pages.
    EXPECT_EQ(
        bounds(kNumStrings, 32, {strings}, 8, kNoRowCap),
        (Bounds{0, 1, 2, 4, 5, 6, 7, 8}));
    // One page when everything fits.
    EXPECT_EQ(
        bounds(kNumStrings, 32, {strings}, 1 << 20, kNoRowCap),
        (Bounds{0, kNumStrings}));
    EXPECT_EQ(bounds(1, 32, {strings}, 1, kNoRowCap), (Bounds{0, 1}));
  }
  // Two string columns; the second starts at index 0, so its rows are 5, 4,
  // 3, 0, 10, 1, 1, 40 bytes long and the rows cost 8, 4, 13, 1, 11, 41, 3,
  // 42 bytes in all.
  const StringOffsets second{offsets32.data(), kInt32, 0};
  EXPECT_EQ(
      bounds(kNumStrings, 0, {strings32, second}, 8, kNoRowCap),
      (Bounds{0, 1, 2, 4, 5, 6, 7, 8}));
  // One-byte strings in one-byte pages cut before every row, filling the cut
  // capacity sized from the last cumulative bit; empty strings in rows that
  // cost nothing make one page.
  auto ones = toDevice(std::vector<int32_t>{0, 1, 2, 3, 4, 5});
  const StringOffsets oneByteEach{ones.data(), kInt32, 0};
  EXPECT_EQ(
      bounds(5, 0, {oneByteEach}, 1, kNoRowCap), (Bounds{0, 1, 2, 3, 4, 5}));
  auto empty = toDevice(std::vector<int32_t>{7, 7, 7, 7});
  const StringOffsets emptyStrings{empty.data(), kInt32, 0};
  EXPECT_EQ(bounds(3, 0, {emptyStrings}, 1, kNoRowCap), (Bounds{0, 3}));
}

// Patch 150: the pages of consecutive row ranges, the destinations of a
// partitioned output. No page holds rows of two ranges, the bytes of a page
// count from the first row of its range, and a range without rows has no
// page.
TEST_F(PrestoPageDeviceTest, pageBoundariesInRangesWithoutStrings) {
  using Bounds = std::vector<int64_t>;
  // 64-bit rows in 16-byte pages: two rows per page inside every range.
  EXPECT_EQ(
      boundsInRanges(10, 64, {}, {0, 10}, 16, kNoRowCap),
      (Bounds{0, 2, 4, 6, 8, 10}));
  EXPECT_EQ(
      boundsInRanges(10, 64, {}, {0, 3, 10}, 16, kNoRowCap),
      (Bounds{0, 2, 3, 5, 7, 9, 10}));
  // Ranges without rows at the start, in the middle and at the end.
  EXPECT_EQ(
      boundsInRanges(10, 64, {}, {0, 0, 4, 4, 10, 10}, 16, kNoRowCap),
      (Bounds{0, 2, 4, 6, 8, 10}));
  // Every range fits a page: one page per range with rows.
  EXPECT_EQ(
      boundsInRanges(10, 64, {}, {0, 1, 1, 7, 10}, 1 << 20, kNoRowCap),
      (Bounds{0, 1, 7, 10}));
  // The row cap bounds the pages of a range, also for rows without columns.
  EXPECT_EQ(
      boundsInRanges(12, 8, {}, {0, 7, 12}, 1024, 5),
      (Bounds{0, 5, 7, 12}));
  EXPECT_EQ(
      boundsInRanges(7, 0, {}, {0, 4, 7}, 1024, 3), (Bounds{0, 3, 4, 7}));
  // Without a row cap rows without columns make one page per range.
  EXPECT_EQ(
      boundsInRanges(7, 0, {}, {0, 4, 7}, 1024, kNoRowCap), (Bounds{0, 4, 7}));
  EXPECT_EQ(boundsInRanges(0, 64, {}, {0, 0, 0}, 16, kNoRowCap), (Bounds{0}));
  // A last page below the minimum stays in the page before it: the fifth row
  // of a range of five is under a 16-byte page and under 9 bytes, but not
  // under 8.
  EXPECT_EQ(
      boundsInRangesWithMinLastPage(10, 64, {}, {0, 5, 10}, 16, 16, kNoRowCap),
      (Bounds{0, 2, 5, 7, 10}));
  EXPECT_EQ(
      boundsInRangesWithMinLastPage(10, 64, {}, {0, 5, 10}, 16, 9, kNoRowCap),
      (Bounds{0, 2, 5, 7, 10}));
  EXPECT_EQ(
      boundsInRangesWithMinLastPage(10, 64, {}, {0, 5, 10}, 16, 8, kNoRowCap),
      (Bounds{0, 2, 4, 5, 7, 9, 10}));
  // Ranges of whole pages keep their cuts, and a range of one page has none.
  EXPECT_EQ(
      boundsInRangesWithMinLastPage(10, 64, {}, {0, 4, 10}, 16, 16, kNoRowCap),
      (Bounds{0, 2, 4, 6, 8, 10}));
  EXPECT_EQ(
      boundsInRangesWithMinLastPage(
          10, 64, {}, {0, 1, 1, 7, 10}, 1 << 20, 1 << 18, kNoRowCap),
      (Bounds{0, 1, 7, 10}));
  // The row cap holds: it cuts a page that kept its last rows again, and
  // pages that the cap alone bounds stay as they are.
  EXPECT_EQ(
      boundsInRangesWithMinLastPage(9, 64, {}, {0, 9}, 32, 9, kNoRowCap),
      (Bounds{0, 4, 9}));
  EXPECT_EQ(
      boundsInRangesWithMinLastPage(9, 64, {}, {0, 9}, 32, 9, 4),
      (Bounds{0, 4, 8, 9}));
  EXPECT_EQ(
      boundsInRangesWithMinLastPage(12, 8, {}, {0, 7, 12}, 1024, 256, 5),
      (Bounds{0, 5, 7, 12}));
  EXPECT_EQ(
      boundsInRangesWithMinLastPage(7, 0, {}, {0, 4, 7}, 1024, 256, 3),
      (Bounds{0, 3, 4, 7}));
  // The minimum is between nothing and a page.
  EXPECT_THROW(
      boundsInRangesWithMinLastPage(10, 64, {}, {0, 10}, 16, -1, kNoRowCap),
      cudf::logic_error);
  EXPECT_THROW(
      boundsInRangesWithMinLastPage(10, 64, {}, {0, 10}, 16, 17, kNoRowCap),
      cudf::logic_error);
  // The range bounds run from 0 to the row count and never decrease.
  EXPECT_THROW(
      boundsInRanges(10, 64, {}, {0, 5}, 16, kNoRowCap), cudf::logic_error);
  EXPECT_THROW(
      boundsInRanges(10, 64, {}, {1, 10}, 16, kNoRowCap), cudf::logic_error);
  EXPECT_THROW(
      boundsInRanges(10, 64, {}, {0, 6, 4, 10}, 16, kNoRowCap),
      cudf::logic_error);
  EXPECT_THROW(
      boundsInRanges(10, 64, {}, {10}, 16, kNoRowCap), cudf::logic_error);
  EXPECT_THROW(
      boundsInRanges(10, 64, {}, {0, 10}, 0, kNoRowCap), cudf::logic_error);
  EXPECT_THROW(boundsInRanges(10, 64, {}, {0, 10}, 16, 0), cudf::logic_error);
}

TEST_F(PrestoPageDeviceTest, pageBoundariesInRangesWithStrings) {
  using Bounds = std::vector<int64_t>;
  auto offsets32 = toDevice(offsets32_);
  auto offsets64 = toDevice(offsets64_);
  const StringOffsets strings32{offsets32.data(), kInt32, kFirstIndex};
  const StringOffsets strings64{offsets64.data(), kInt64, kFirstIndex};
  for (const auto& strings : {strings32, strings64}) {
    SCOPED_TRACE(
        testing::Message() << "int64 offsets = "
                           << (strings.offsetsType == kInt64));
    // One range is prestoPageBoundaries().
    EXPECT_EQ(
        boundsInRanges(kNumStrings, 0, {strings}, {0, 8}, 8, kNoRowCap),
        bounds(kNumStrings, 0, {strings}, 8, kNoRowCap));
    EXPECT_EQ(
        boundsInRanges(kNumStrings, 32, {strings}, {0, 8}, 8, kNoRowCap),
        bounds(kNumStrings, 32, {strings}, 8, kNoRowCap));
    // 8-byte pages and only the string bytes, 3, 0, 10, 1, 1, 40, 2 and 2
    // per row, in the ranges [0, 3), [3, 3) and [3, 8). The first range has
    // 3, 3 and 13 cumulative bytes, so its page ends before row 2. The last
    // has 1, 2, 42, 44 and 46, so the 40-byte row 5 starts a page, which
    // rows 6 and 7 still fit.
    EXPECT_EQ(
        boundsInRanges(kNumStrings, 0, {strings}, {0, 3, 3, 8}, 8, kNoRowCap),
        (Bounds{0, 2, 3, 5, 8}));
    // The same with the row cap splitting the three-row page.
    EXPECT_EQ(
        boundsInRanges(kNumStrings, 0, {strings}, {0, 3, 3, 8}, 8, 2),
        (Bounds{0, 2, 3, 5, 7, 8}));
    // A range per row: every row is a page whatever the page size.
    EXPECT_EQ(
        boundsInRanges(
            kNumStrings,
            32,
            {strings},
            {0, 1, 2, 3, 4, 5, 6, 7, 8},
            1 << 20,
            kNoRowCap),
        (Bounds{0, 1, 2, 3, 4, 5, 6, 7, 8}));
    // Ranges that fit a page each.
    EXPECT_EQ(
        boundsInRanges(
            kNumStrings, 32, {strings}, {0, 0, 5, 8, 8}, 1 << 20, kNoRowCap),
        (Bounds{0, 5, 8}));
    // One range of 8-byte pages cuts before rows 2, 5 and 6. The last page
    // holds the 4 bytes of rows 6 and 7: it stays in the page of row 5 when
    // the minimum is above 4 bytes, and the 44-byte page that row 5 then
    // starts is cut off as before.
    EXPECT_EQ(
        boundsInRangesWithMinLastPage(
            kNumStrings, 0, {strings}, {0, 8}, 8, 4, kNoRowCap),
        (Bounds{0, 2, 5, 6, 8}));
    EXPECT_EQ(
        boundsInRangesWithMinLastPage(
            kNumStrings, 0, {strings}, {0, 8}, 8, 5, kNoRowCap),
        (Bounds{0, 2, 5, 8}));
    EXPECT_EQ(
        boundsInRangesWithMinLastPage(
            kNumStrings, 0, {strings}, {0, 8}, 8, 8, kNoRowCap),
        (Bounds{0, 2, 5, 8}));
    // The row cap cuts the pages that kept their last rows again.
    EXPECT_EQ(
        boundsInRangesWithMinLastPage(
            kNumStrings, 0, {strings}, {0, 8}, 8, 8, 2),
        (Bounds{0, 2, 4, 5, 7, 8}));
    // Last pages of 10 and 44 bytes are no less than a page.
    EXPECT_EQ(
        boundsInRangesWithMinLastPage(
            kNumStrings, 0, {strings}, {0, 3, 3, 8}, 8, 8, kNoRowCap),
        (Bounds{0, 2, 3, 5, 8}));
    // With 32 bits per row besides, in the ranges [0, 4) and [4, 8): the
    // last page of the first range holds rows 2 and 3, 152 bits, and the
    // last page of the second holds row 7, 48 bits against 64-bit pages.
    EXPECT_EQ(
        boundsInRangesWithMinLastPage(
            kNumStrings, 32, {strings}, {0, 4, 8}, 8, 0, kNoRowCap),
        (Bounds{0, 1, 2, 4, 5, 7, 8}));
    EXPECT_EQ(
        boundsInRangesWithMinLastPage(
            kNumStrings, 32, {strings}, {0, 4, 8}, 8, 6, kNoRowCap),
        (Bounds{0, 1, 2, 4, 5, 7, 8}));
    EXPECT_EQ(
        boundsInRangesWithMinLastPage(
            kNumStrings, 32, {strings}, {0, 4, 8}, 8, 8, kNoRowCap),
        (Bounds{0, 1, 2, 4, 5, 8}));
  }
  // Two string columns; the second starts at index 0, so the rows cost 8, 4,
  // 13, 1, 11, 41, 3 and 42 bytes. In the ranges [0, 4) and [4, 8) the
  // cumulative bytes are 8, 12, 25, 26 and 11, 52, 55, 97 against 8-byte
  // pages.
  const StringOffsets second{offsets32.data(), kInt32, 0};
  EXPECT_EQ(
      boundsInRanges(
          kNumStrings, 0, {strings32, second}, {0, 4, 8}, 8, kNoRowCap),
      (Bounds{0, 1, 2, 4, 5, 7, 8}));
}

// The copies land where their tasks say, a zero-byte task among them.
TEST_F(PrestoPageDeviceTest, batchedDeviceCopy) {
  const std::vector<uint8_t> bytes{1, 2, 3, 4, 5, 6, 7, 8, 9};
  auto src = toDevice(bytes);
  rmm::device_uvector<uint8_t> dst(8, stream_, mr_);
  CUDF_CUDA_TRY(cudaMemsetAsync(dst.data(), 0, dst.size(), stream_.get()));
  const std::vector<detail::CopyTask> tasks = {
      {src.data() + 6, dst.data(), 3},
      {src.data(), dst.data() + 3, 0},
      {src.data() + 1, dst.data() + 4, 4},
  };
  detail::batchedDeviceCopy(tasks, stream_, mr_);
  EXPECT_EQ(toHost(dst), (std::vector<uint8_t>{7, 8, 9, 0, 2, 3, 4, 5}));
  detail::batchedDeviceCopy({}, stream_, mr_);
}

TEST_F(PrestoPageDeviceTest, nullBytes) {
  auto valid = [](int64_t bit) { return bit % 3 != 0 && bit != 77; };
  auto mask = toDevice(makeMask(200, valid));
  rmm::device_uvector<uint8_t> out(9 + 1 + 2, stream_, mr_);
  const std::vector<detail::NullBytesTask> tasks = {
      // Crosses two mask words and ends with a partial byte.
      {mask.data(), 37, 70, out.data()},
      {mask.data(), 0, 8, out.data() + 9},
      // The last bits of the mask.
      {mask.data(), 191, 9, out.data() + 10},
  };
  detail::fillPrestoNullBytes(tasks, stream_, mr_);
  const auto result = toHost(out);

  size_t position = 0;
  for (const auto& task : tasks) {
    SCOPED_TRACE(testing::Message() << "firstBit = " << task.firstBit);
    const size_t numBytes = cudf::util::div_rounding_up_safe(task.numRows, 8);
    std::vector<uint8_t> expected(numBytes, 0);
    for (int32_t row = 0; row < task.numRows; ++row) {
      if (!valid(task.firstBit + row)) {
        expected[row / 8] |= 0x80 >> (row % 8);
      }
    }
    const std::vector<uint8_t> actual(
        result.begin() + position, result.begin() + position + numBytes);
    EXPECT_EQ(actual, expected);
    position += numBytes;
  }
}

TEST_F(PrestoPageDeviceTest, stringOffsets) {
  auto offsets32 = toDevice(offsets32_);
  auto offsets64 = toDevice(offsets64_);
  const StringOffsets strings32{offsets32.data(), kInt32, kFirstIndex};
  const StringOffsets strings64{offsets64.data(), kInt64, kFirstIndex};
  for (const auto& strings : {strings32, strings64}) {
    SCOPED_TRACE(
        testing::Message() << "int64 offsets = "
                           << (strings.offsetsType == kInt64));
    rmm::device_uvector<uint8_t> out(5 * sizeof(int32_t), stream_, mr_);
    const std::vector<detail::StringOffsetsTask> tasks = {
        // Rows 2 to 5 start at offset 12 and end at 22, 23, 24 and 64.
        {strings, 2, 4, out.data()},
        // Row 0 alone.
        {strings, 0, 1, out.data() + 4 * sizeof(int32_t)},
    };
    EXPECT_TRUE(detail::fillPrestoStringOffsets(tasks, stream_, mr_));
    const auto bytes = toHost(out);
    std::vector<int32_t> actual(5);
    std::memcpy(actual.data(), bytes.data(), bytes.size());
    EXPECT_EQ(actual, (std::vector<int32_t>{10, 11, 12, 52, 3}));

    const std::vector<int64_t> rows = {0, 2, 5, kNumStrings};
    EXPECT_EQ(
        detail::gatherStringOffsets(strings, rows, stream_, mr_),
        (std::vector<int64_t>{9, 12, 24, 68}));
  }
}

TEST_F(PrestoPageDeviceTest, stringOffsetsBeyondInt32) {
  // A row of 2^31 - 1 bytes, which only int64 offsets can describe, is the
  // most an int32 Presto offset holds; a range with one byte more is refused.
  constexpr int64_t kLimit = std::numeric_limits<int32_t>::max();
  auto offsets = toDevice(std::vector<int64_t>{0, 4, 4 + kLimit, 5 + kLimit});
  const StringOffsets strings{offsets.data(), kInt64, 0};
  rmm::device_uvector<uint8_t> out(2 * sizeof(int32_t), stream_, mr_);
  EXPECT_TRUE(
      detail::fillPrestoStringOffsets(
          std::vector<detail::StringOffsetsTask>{{strings, 1, 1, out.data()}},
          stream_,
          mr_));
  EXPECT_FALSE(
      detail::fillPrestoStringOffsets(
          std::vector<detail::StringOffsetsTask>{{strings, 0, 2, out.data()}},
          stream_,
          mr_));
  EXPECT_FALSE(
      detail::fillPrestoStringOffsets(
          std::vector<detail::StringOffsetsTask>{{strings, 1, 2, out.data()}},
          stream_,
          mr_));
}

TEST_F(PrestoPageDeviceTest, compactValid) {
  constexpr int32_t kNumRows = 50;
  constexpr int64_t kFirstBit = 33;
  auto valid = [](int64_t bit) { return bit % 2 == 0 || bit % 5 == 0; };
  auto mask = toDevice(makeMask(kFirstBit + kNumRows, valid));

  auto check = [&](auto zero) {
    using T = decltype(zero);
    SCOPED_TRACE(testing::Message() << "width = " << sizeof(T));
    std::vector<T> values;
    std::vector<T> expected;
    for (int32_t row = 0; row < kNumRows; ++row) {
      const T value = static_cast<T>(row * 2'654'435'761LL + 1);
      values.push_back(value);
      if (valid(kFirstBit + row)) {
        expected.push_back(value);
      }
    }
    auto src = toDevice(values);
    rmm::device_uvector<T> dst(kNumRows, stream_, mr_);
    const auto copied = detail::compactValid(
        reinterpret_cast<const uint8_t*>(src.data()),
        sizeof(T),
        mask.data(),
        kFirstBit,
        kNumRows,
        reinterpret_cast<uint8_t*>(dst.data()),
        stream_);
    ASSERT_EQ(copied, expected.size());
    auto actual = toHost(dst);
    actual.resize(copied);
    EXPECT_TRUE(actual == expected);
  };
  check(uint8_t{});
  check(uint16_t{});
  check(uint32_t{});
  check(uint64_t{});
  check(__int128_t{});
}

TEST_F(PrestoPageDeviceTest, alignmentAndArgumentChecks) {
  // Values follow the null bitmap in a Presto page, so a destination inside
  // a page is generally unaligned; the primitives work on aligned scratch
  // buffers and refuse anything else.
  rmm::device_uvector<uint8_t> buffer(64, stream_, mr_);
  auto mask = toDevice(makeMask(8, [](int64_t) { return true; }));
  auto* aligned = buffer.data();
  auto* shifted = buffer.data() + 1;
  for (int32_t width : {2, 4, 8, 16}) {
    SCOPED_TRACE(testing::Message() << "width = " << width);
    EXPECT_THROW(
        detail::compactValid(
            aligned, width, mask.data(), 0, 2, shifted, stream_),
        cudf::logic_error);
    EXPECT_THROW(
        detail::compactValid(
            shifted, width, mask.data(), 0, 2, aligned, stream_),
        cudf::logic_error);
  }
  EXPECT_EQ(
      detail::compactValid(shifted, 1, mask.data(), 0, 2, aligned, stream_), 2);
  EXPECT_THROW(
      detail::compactValid(aligned, 3, mask.data(), 0, 2, aligned, stream_),
      cudf::logic_error);

  auto* const i64 = reinterpret_cast<int64_t*>(aligned);
  auto* const i64Shifted = reinterpret_cast<int64_t*>(buffer.data() + 4);
  EXPECT_THROW(
      detail::timestampsToMillis(i64, 2, 1'000, 1, i64Shifted, stream_, mr_),
      cudf::logic_error);
  EXPECT_THROW(
      detail::timestampsToMillis(i64Shifted, 2, 1'000, 1, i64, stream_, mr_),
      cudf::logic_error);
  // mul and div: positive, and at most one of them differs from 1.
  EXPECT_THROW(
      detail::timestampsToMillis(i64, 2, 0, 1, i64, stream_, mr_),
      cudf::logic_error);
  EXPECT_THROW(
      detail::timestampsToMillis(i64, 2, 1, 0, i64, stream_, mr_),
      cudf::logic_error);
  EXPECT_THROW(
      detail::timestampsToMillis(i64, 2, 1'000, 1'000, i64, stream_, mr_),
      cudf::logic_error);

  auto* const i128 = reinterpret_cast<__int128_t*>(aligned);
  auto* const i128Shifted = reinterpret_cast<__int128_t*>(buffer.data() + 8);
  EXPECT_THROW(
      detail::decimalsToJava(i128, 2, i128Shifted, stream_), cudf::logic_error);
  EXPECT_THROW(
      detail::decimalsToJava(i128Shifted, 2, i128, stream_), cudf::logic_error);
}

TEST_F(PrestoPageDeviceTest, timestampsToMillis) {
  auto convert = [&](const std::vector<int64_t>& values,
                     int64_t mul,
                     int64_t div,
                     std::vector<int64_t>* result) {
    auto src = toDevice(values);
    rmm::device_uvector<int64_t> dst(values.size(), stream_, mr_);
    const bool ok = detail::timestampsToMillis(
        src.data(), values.size(), mul, div, dst.data(), stream_, mr_);
    *result = toHost(dst);
    return ok;
  };
  std::vector<int64_t> result;

  // Seconds, up to the last values whose milliseconds fit in int64.
  constexpr int64_t kMaxSeconds = std::numeric_limits<int64_t>::max() / 1'000;
  constexpr int64_t kMinSeconds = std::numeric_limits<int64_t>::min() / 1'000;
  EXPECT_TRUE(convert({0, 1, -1, kMaxSeconds, kMinSeconds}, 1'000, 1, &result));
  EXPECT_EQ(
      result,
      (std::vector<int64_t>{
          0, 1'000, -1'000, kMaxSeconds * 1'000, kMinSeconds * 1'000}));
  EXPECT_FALSE(convert({0, kMinSeconds - 1}, 1'000, 1, &result));
  EXPECT_FALSE(convert({kMaxSeconds + 1}, 1'000, 1, &result));

  // Microseconds and nanoseconds round down.
  EXPECT_TRUE(
      convert({-1, -1'000, -1'001, 1'999, 0, 1'000}, 1, 1'000, &result));
  EXPECT_EQ(result, (std::vector<int64_t>{-1, -1, -2, 1, 0, 1}));
  EXPECT_TRUE(convert({-1, 1'999'999, -1'000'000}, 1, 1'000'000, &result));
  EXPECT_EQ(result, (std::vector<int64_t>{-1, 1, -1}));

  // Milliseconds pass through.
  EXPECT_TRUE(convert({5, -5}, 1, 1, &result));
  EXPECT_EQ(result, (std::vector<int64_t>{5, -5}));

  // In place.
  auto values = toDevice(std::vector<int64_t>{7, -7, 1'001});
  EXPECT_TRUE(
      detail::timestampsToMillis(
          values.data(), 3, 1'000, 1, values.data(), stream_, mr_));
  EXPECT_EQ(toHost(values), (std::vector<int64_t>{7'000, -7'000, 1'001'000}));
}

TEST_F(PrestoPageDeviceTest, decimalsToJava) {
  const auto kTopBit = static_cast<unsigned __int128>(1) << 127;
  const auto kBig = static_cast<__int128_t>(1) << 70;
  const std::vector<__int128_t> values = {0, 5, -1, -kBig, kBig};
  const std::vector<unsigned __int128> expected = {
      0, 5, 1 | kTopBit, static_cast<unsigned __int128>(kBig) | kTopBit, kBig};
  auto check = [&](const std::vector<__int128_t>& actual) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_TRUE(static_cast<unsigned __int128>(actual[i]) == expected[i])
          << "value " << i;
    }
  };
  auto src = toDevice(values);
  rmm::device_uvector<__int128_t> dst(values.size(), stream_, mr_);
  detail::decimalsToJava(src.data(), values.size(), dst.data(), stream_);
  check(toHost(dst));
  // In place.
  detail::decimalsToJava(src.data(), values.size(), src.data(), stream_);
  check(toHost(src));
}

// Patch 152: the decode of received pages, on hand-built page bytes whose
// null bytes, values and offsets lie at odd offsets and whose pages end
// inside mask words, which the exchange-level tests do not control.

TEST_F(PrestoPageDeviceTest, runDeviceCopyTasks) {
  const std::vector<uint8_t> bytes{1, 2, 3, 4, 5, 6, 7, 8, 9};
  auto src = toDevice(bytes);
  rmm::device_uvector<uint8_t> dst(8, stream_, mr_);
  CUDF_CUDA_TRY(cudaMemsetAsync(dst.data(), 0, dst.size(), stream_.get()));
  auto tasks = toDevice(
      std::vector<detail::CopyTask>{
          {src.data() + 6, dst.data(), 3},
          {src.data(), dst.data() + 3, 0},
          {src.data() + 1, dst.data() + 4, 4},
      });
  detail::runDeviceCopyTasks(tasks.data(), tasks.size(), stream_, mr_);
  EXPECT_EQ(toHost(dst), (std::vector<uint8_t>{7, 8, 9, 0, 2, 3, 4, 5}));
  detail::runDeviceCopyTasks(nullptr, 0, stream_, mr_);
}

TEST_F(PrestoPageDeviceTest, decodeNulls) {
  // Pages of 10, 37 and 70 rows; the second one has no null bytes. The pages
  // end inside mask words, and the last word has pad bits.
  auto isNull = [](int64_t row) {
    return row % 3 == 0 || row == 46 || row == 116;
  };
  std::vector<uint8_t> bytes(5, 0xff);
  std::vector<detail::PageColumnSlice> slices;
  int64_t firstRow = 0;
  for (const auto& [numPageRows, hasNulls] :
       std::vector<std::pair<int32_t, bool>>{
           {10, true}, {37, false}, {70, true}}) {
    detail::PageColumnSlice slice{};
    slice.firstRow = firstRow;
    slice.numRows = numPageRows;
    slice.nullsOffset = -1;
    if (hasNulls) {
      slice.nullsOffset = static_cast<int64_t>(bytes.size());
      const auto nulls = makeNullBytes(
          numPageRows, [&](int32_t row) { return isNull(firstRow + row); });
      bytes.insert(bytes.end(), nulls.begin(), nulls.end());
      bytes.push_back(0xff);
    }
    slices.push_back(slice);
    firstRow += numPageRows;
  }
  const auto numRows = static_cast<int32_t>(firstRow);
  auto deviceBytes = toDevice(bytes);
  auto deviceSlices = toDevice(slices);
  // Starts as all valid plus pad bits, which the decode must clear.
  auto mask = toDevice(
      std::vector<cudf::bitmask_type>(
          cudf::num_bitmask_words(numRows), ~cudf::bitmask_type{0}));
  detail::decodePrestoNulls(
      deviceBytes.data(),
      deviceSlices.data(),
      static_cast<int32_t>(slices.size()),
      numRows,
      mask.data(),
      stream_);
  EXPECT_EQ(toHost(mask), makeMask(numRows, [&](int64_t row) {
              return (row >= 10 && row < 47) || !isNull(row);
            }));

  // One row.
  auto oneNull = toDevice(std::vector<uint8_t>{0x80});
  auto oneSlice = toDevice(
      std::vector<detail::PageColumnSlice>{{0, 1, 0, 0, 0, 0}});
  auto oneMask = toDevice(std::vector<cudf::bitmask_type>{~0u});
  detail::decodePrestoNulls(
      oneNull.data(), oneSlice.data(), 1, 1, oneMask.data(), stream_);
  EXPECT_EQ(toHost(oneMask), (std::vector<cudf::bitmask_type>{0}));
}

TEST_F(PrestoPageDeviceTest, expandValues) {
  // Pages of 30, 25 and 45 rows. The first and the last have null rows, the
  // last one a whole byte of them; the values of the valid rows lie back to
  // back at offsets that are not aligned.
  constexpr int32_t kNumRows = 100;
  auto isNull = [](int64_t row) {
    return row < 30 ? row % 4 == 1 : row >= 55 && (row % 5 == 0 || row >= 88);
  };
  auto check = [&](auto zero) {
    using T = decltype(zero);
    SCOPED_TRACE(testing::Message() << "width = " << sizeof(T));
    std::vector<uint8_t> bytes(3, 0xee);
    std::vector<detail::PageColumnSlice> slices;
    std::vector<T> expected(kNumRows, T{});
    int64_t firstRow = 0;
    int64_t firstValue = 0;
    for (int32_t numPageRows : {30, 25, 45}) {
      detail::PageColumnSlice slice{};
      slice.firstRow = firstRow;
      slice.numRows = numPageRows;
      slice.firstValue = firstValue;
      slice.nullsOffset = -1;
      if (firstRow != 30) {
        slice.nullsOffset = static_cast<int64_t>(bytes.size());
        const auto nulls = makeNullBytes(
            numPageRows, [&](int32_t row) { return isNull(firstRow + row); });
        bytes.insert(bytes.end(), nulls.begin(), nulls.end());
      }
      bytes.push_back(0xee);
      slice.dataOffset = static_cast<int64_t>(bytes.size());
      for (int64_t row = firstRow; row < firstRow + numPageRows; ++row) {
        if (!isNull(row)) {
          const T value = static_cast<T>(row * 2'654'435'761LL + 1);
          expected[row] = value;
          appendValue(bytes, value);
          ++firstValue;
        }
      }
      slices.push_back(slice);
      firstRow += numPageRows;
    }
    auto deviceBytes = toDevice(bytes);
    auto deviceSlices = toDevice(slices);
    const auto numSlices = static_cast<int32_t>(slices.size());
    rmm::device_uvector<cudf::bitmask_type> mask(
        cudf::num_bitmask_words(kNumRows), stream_, mr_);
    detail::decodePrestoNulls(
        deviceBytes.data(),
        deviceSlices.data(),
        numSlices,
        kNumRows,
        mask.data(),
        stream_);
    rmm::device_uvector<T> dst(kNumRows, stream_, mr_);
    detail::expandPrestoValues(
        deviceBytes.data(),
        deviceSlices.data(),
        numSlices,
        sizeof(T),
        mask.data(),
        kNumRows,
        reinterpret_cast<uint8_t*>(dst.data()),
        stream_,
        mr_);
    EXPECT_TRUE(toHost(dst) == expected);
  };
  check(uint8_t{});
  check(uint16_t{});
  check(uint32_t{});
  check(uint64_t{});
  check(__int128_t{});

  // The destination must be aligned to the width, which must be a value
  // width.
  rmm::device_uvector<uint8_t> buffer(64, stream_, mr_);
  EXPECT_THROW(
      detail::expandPrestoValues(
          buffer.data(),
          nullptr,
          0,
          8,
          nullptr,
          0,
          buffer.data() + 1,
          stream_,
          mr_),
      cudf::logic_error);
  EXPECT_THROW(
      detail::expandPrestoValues(
          buffer.data(),
          nullptr,
          0,
          3,
          nullptr,
          0,
          buffer.data(),
          stream_,
          mr_),
      cudf::logic_error);
}

TEST_F(PrestoPageDeviceTest, decodeStringOffsets) {
  // Decodes pages of 3, 1 and 2 strings whose end offsets are 'ends' and
  // returns the cuDF offsets and the flag.
  auto decode = [&](const std::vector<int32_t>& firstPageEnds,
                    int64_t firstPageBytes,
                    std::vector<int32_t>* offsets) {
    // One byte in front leaves the offsets unaligned.
    std::vector<uint8_t> bytes(1, 0xee);
    std::vector<detail::PageColumnSlice> slices;
    auto addPage = [&](const std::vector<int32_t>& ends,
                       int64_t firstRow,
                       int64_t firstChar,
                       int64_t numBytes) {
      detail::PageColumnSlice slice{};
      slice.firstRow = firstRow;
      slice.numRows = static_cast<int64_t>(ends.size());
      slice.nullsOffset = -1;
      slice.dataOffset = static_cast<int64_t>(bytes.size());
      slice.firstValue = firstChar;
      slice.numBytes = numBytes;
      for (const auto end : ends) {
        appendValue(bytes, end);
      }
      slices.push_back(slice);
    };
    addPage(firstPageEnds, 0, 0, firstPageBytes);
    addPage({0}, 3, 7, 0);
    addPage({4, 9}, 4, 7, 9);
    auto deviceBytes = toDevice(bytes);
    auto deviceSlices = toDevice(slices);
    auto flag = toDevice(std::vector<int32_t>{0});
    rmm::device_uvector<int32_t> dst(7, stream_, mr_);
    detail::decodePrestoStringOffsets(
        deviceBytes.data(),
        deviceSlices.data(),
        static_cast<int32_t>(slices.size()),
        6,
        dst.data(),
        flag.data(),
        stream_);
    *offsets = toHost(dst);
    return toHost(flag)[0];
  };

  // The second string of the first page is empty, or null: its end repeats.
  std::vector<int32_t> offsets;
  EXPECT_EQ(decode({2, 2, 7}, 7, &offsets), 0);
  EXPECT_EQ(offsets, (std::vector<int32_t>{0, 2, 2, 7, 7, 11, 16}));

  // An offset that decreases, one past the string bytes of its page and a
  // negative one are flagged, and no offset leaves the bytes of the batch.
  for (const auto& ends : std::vector<std::vector<int32_t>>{
           {5, 2, 7}, {2, 2, 8}, {-1, 2, 7}}) {
    EXPECT_EQ(decode(ends, 7, &offsets), 1);
    for (const auto offset : offsets) {
      EXPECT_GE(offset, 0);
      EXPECT_LE(offset, 16);
    }
  }
}

TEST_F(PrestoPageDeviceTest, scaleTimestamps) {
  auto scale = [&](const std::vector<int64_t>& values,
                   int64_t mul,
                   int64_t div,
                   std::vector<int64_t>* result) {
    auto src = toDevice(values);
    auto flag = toDevice(std::vector<int32_t>{0});
    detail::scaleTimestamps(
        src.data(),
        static_cast<int32_t>(values.size()),
        mul,
        div,
        src.data(),
        flag.data(),
        stream_);
    *result = toHost(src);
    return toHost(flag)[0];
  };
  std::vector<int64_t> result;

  // Milliseconds to nanoseconds, up to the last value that fits.
  constexpr int64_t kMaxMillis =
      std::numeric_limits<int64_t>::max() / 1'000'000;
  EXPECT_EQ(scale({0, 1, -1, kMaxMillis}, 1'000'000, 1, &result), 0);
  EXPECT_EQ(
      result,
      (std::vector<int64_t>{
          0, 1'000'000, -1'000'000, kMaxMillis * 1'000'000}));
  EXPECT_EQ(scale({0, kMaxMillis + 1}, 1'000'000, 1, &result), 1);

  // Milliseconds to seconds round down, and milliseconds stay as they are.
  EXPECT_EQ(scale({-1, -1'000, -1'001, 1'999}, 1, 1'000, &result), 0);
  EXPECT_EQ(result, (std::vector<int64_t>{-1, -1, -2, 1}));
  EXPECT_EQ(scale({5, -5}, 1, 1, &result), 0);
  EXPECT_EQ(result, (std::vector<int64_t>{5, -5}));
}

TEST_F(PrestoPageDeviceTest, decimalsFromJava) {
  const auto kBig = static_cast<__int128_t>(1) << 70;
  const std::vector<__int128_t> values = {0, 5, -1, -kBig, kBig, -kBig - 7};
  auto device = toDevice(values);
  // There and back, in place.
  detail::decimalsToJava(device.data(), values.size(), device.data(), stream_);
  EXPECT_FALSE(toHost(device) == values);
  detail::decimalsFromJava(
      device.data(), values.size(), device.data(), stream_);
  EXPECT_TRUE(toHost(device) == values);
}

TEST_F(PrestoPageDeviceTest, bytesToBooleans) {
  auto values = toDevice(std::vector<uint8_t>{0, 1, 2, 0xff, 0});
  detail::bytesToBooleans(values.data(), 5, stream_);
  EXPECT_EQ(toHost(values), (std::vector<uint8_t>{0, 1, 1, 1, 0}));
}

} // namespace
} // namespace facebook::velox::cudf_velox
