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

// Device primitives for laying out Presto SerializedPage bytes on the GPU.
// Needs only cuDF, RMM and CUDA headers.

#include <cudf/types.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace facebook::velox::cudf_velox::detail {

/// The offsets of one strings column, addressed the way cuDF stores them: an
/// int32 or int64 offsets child, never decreasing, that the column's slice
/// offset indexes into.
struct StringOffsets {
  const void* offsets;
  /// INT32 or INT64.
  cudf::data_type offsetsType;
  /// Offsets index of the column's first row.
  int64_t firstIndex;
};

/// Writes the Presto null bitmap of a row range: bit (7 - k) of byte j is set
/// when row 8 * j + k of the range is null. The pad bits of the last byte are
/// zero.
struct NullBytesTask {
  /// cuDF validity mask (1 = valid).
  const cudf::bitmask_type* mask;
  /// Mask bit of the first row of the range.
  int64_t firstBit;
  int32_t numRows;
  /// Receives ceil(numRows / 8) bytes.
  uint8_t* dst;
};

/// Writes the Presto VARIABLE_WIDTH offsets of a row range: the end offset of
/// each row relative to the start of the range, as little-endian int32.
struct StringOffsetsTask {
  StringOffsets offsets;
  /// First row of the range, counted from the column's first row.
  int64_t firstRow;
  int32_t numRows;
  /// Receives numRows int32 offsets.
  uint8_t* dst;
};

/// One device-to-device byte copy.
struct CopyTask {
  const uint8_t* src;
  uint8_t* dst;
  size_t size;
};

/// Splits 'numRows' rows into pages and returns the row boundaries, numPages +
/// 1 values from 0 to numRows, or {0} without rows. A row costs
/// 'fixedBitsPerRow' bits, which is not negative, plus the bytes of its
/// strings. A page holds at least one row and at most 'maxRows' rows, and
/// exceeds 'pageBytes' by less than one row. 'pageBytes', at most INT64_MAX /
/// 8, and 'maxRows' are positive.
std::vector<int64_t> prestoPageBoundaries(
    int32_t numRows,
    int64_t fixedBitsPerRow,
    std::span<const StringOffsets> strings,
    int64_t pageBytes,
    int64_t maxRows,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Splits each of the consecutive row ranges that 'rangeBounds' delimits into
/// pages the way prestoPageBoundaries splits all rows, counting the bytes of
/// a page from the first row of its range, and returns the row boundaries of
/// all pages in row order, from 0 to numRows, or {0} without rows. Every
/// bound of a range with rows is a boundary, so no page holds rows of two
/// ranges, and a range without rows has no page. 'rangeBounds' holds
/// numRanges + 1 values from 0 to numRows that never decrease. The device
/// work does not grow with the number of ranges.
///
/// The last page of a range that would hold less than 'minLastPageBytes' is
/// not cut off: its rows stay in the page before it, which then exceeds
/// 'pageBytes' by less than 'minLastPageBytes' and one row, so that a range
/// just over a page is one page instead of a page and a sliver. The row cap
/// still holds and splits such a page again. 'minLastPageBytes' is between 0,
/// which cuts every range as prestoPageBoundaries cuts all rows, and
/// 'pageBytes'.
std::vector<int64_t> prestoPageBoundariesInRanges(
    int32_t numRows,
    int64_t fixedBitsPerRow,
    std::span<const StringOffsets> strings,
    std::span<const int64_t> rangeBounds,
    int64_t pageBytes,
    int64_t minLastPageBytes,
    int64_t maxRows,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Runs every NullBytesTask.
void fillPrestoNullBytes(
    std::span<const NullBytesTask> tasks,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Runs every StringOffsetsTask. Returns false when the strings of a range
/// take more bytes than an int32 offset holds, so that no Presto page can
/// carry the range; 'dst' is unspecified in that case.
bool fillPrestoStringOffsets(
    std::span<const StringOffsetsTask> tasks,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Runs all copies with one batched device memcpy.
void batchedDeviceCopy(
    std::span<const CopyTask> tasks,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Returns the offset at which each of 'rows' starts, rows counted from the
/// column's first row. A row equal to the row count yields the end offset.
std::vector<int64_t> gatherStringOffsets(
    const StringOffsets& offsets,
    std::span<const int64_t> rows,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// dst[i] = floor(src[i] * mul / div). 'mul' and 'div' are positive and one
/// of them is 1; 'src' and 'dst' are 8-byte aligned and may be the same.
/// Returns false when a product does not fit in int64, as
/// Timestamp::toMillis() fails then; 'dst' is unspecified in that case.
bool timestampsToMillis(
    const int64_t* src,
    int32_t numRows,
    int64_t mul,
    int64_t div,
    int64_t* dst,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Rewrites two's complement decimals as the sign-magnitude values Presto Java
/// reads from an INT128_ARRAY block: a negative value becomes its magnitude
/// with the top bit set. 'src' and 'dst' are 16-byte aligned and may be the
/// same.
void decimalsToJava(
    const __int128_t* src,
    int32_t numRows,
    __int128_t* dst,
    cuda::stream_ref stream);

/// Copies the values of the valid rows into 'dst' back to back. 'width' is
/// the element size in bytes, one of 1, 2, 4, 8, 16, and 'src' and 'dst' are
/// aligned to it. Returns the number of values copied.
int32_t compactValid(
    const uint8_t* src,
    int32_t width,
    const cudf::bitmask_type* mask,
    int64_t firstBit,
    int32_t numRows,
    uint8_t* dst,
    cuda::stream_ref stream);

// Patch 152: the inverse primitives, which build cuDF columns from the bytes
// of a batch of received Presto pages. The page bytes, the slices and the copy
// tasks are on the device already: none of the functions below copies from
// the host or waits for the stream.

/// The share of one Presto page in one column of a batch of pages. Offsets
/// count from the start of the device copy of the page bytes. The slices of
/// a column are ordered by 'firstRow', cover the rows of the batch without a
/// gap and hold at least one row each.
struct PageColumnSlice {
  /// Row of the batch at which the rows of the page start.
  int64_t firstRow;
  /// Rows of the page.
  int64_t numRows;
  /// Offset of the page's Presto null bytes (bit (7 - k) of byte j set = row
  /// 8 * j + k of the page is null), or -1 when every row of the page is
  /// valid.
  int64_t nullsOffset;
  /// Fixed width: offset of the values of the page's valid rows, back to
  /// back and not aligned. Strings: offset of the page's int32 end offsets,
  /// one per row, relative to the page's string bytes.
  int64_t dataOffset;
  /// Fixed width: valid rows of the batch before this page. Strings: string
  /// bytes of the batch before this page.
  int64_t firstValue;
  /// Strings: string bytes of the page. Fixed width: unused.
  int64_t numBytes;
};

/// Runs every copy of 'deviceTasks' with one batched device memcpy. The
/// tasks are read on the device when the stream reaches the copy.
void runDeviceCopyTasks(
    const CopyTask* deviceTasks,
    size_t numTasks,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Writes the cuDF validity mask of the 'numRows' rows of a column (bit i %
/// 32 of word i / 32 set = row i is valid) from the Presto null bytes of its
/// pages: cudf::num_bitmask_words(numRows) words, the bits past the last row
/// cleared.
void decodePrestoNulls(
    const uint8_t* pageBytes,
    const PageColumnSlice* slices,
    int32_t numSlices,
    int32_t numRows,
    cudf::bitmask_type* mask,
    cuda::stream_ref stream);

/// Writes the 'numRows' values of a fixed-width column with null rows: the
/// value of a valid row comes from the values its page holds back to back, a
/// null row gets zero. 'mask' is the mask decodePrestoNulls() wrote for the
/// same slices. 'width' is the value size in bytes, one of 1, 2, 4, 8, 16,
/// and 'dst' is aligned to it.
void expandPrestoValues(
    const uint8_t* pageBytes,
    const PageColumnSlice* slices,
    int32_t numSlices,
    int32_t width,
    const cudf::bitmask_type* mask,
    int32_t numRows,
    uint8_t* dst,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Writes the numRows + 1 int32 offsets of a cuDF strings column from the
/// Presto end offsets of its pages, moved to where the string bytes of each
/// page lie in the column. Sets '*invalid' to 1 when an offset of a page is
/// negative, decreases or lies past the page's string bytes; the offsets
/// written are then unspecified, but none lies outside the string bytes of
/// the batch.
void decodePrestoStringOffsets(
    const uint8_t* pageBytes,
    const PageColumnSlice* slices,
    int32_t numSlices,
    int32_t numRows,
    int32_t* dst,
    int32_t* invalid,
    cuda::stream_ref stream);

/// dst[i] = floor(src[i] * mul / div), as timestampsToMillis() computes it,
/// with the overflow flagged on the device: '*overflow' is set to 1 when a
/// product does not fit in int64 and is left alone otherwise.
void scaleTimestamps(
    const int64_t* src,
    int32_t numRows,
    int64_t mul,
    int64_t div,
    int64_t* dst,
    int32_t* overflow,
    cuda::stream_ref stream);

/// The inverse of decimalsToJava(): rewrites the sign-magnitude values of an
/// INT128_ARRAY block as two's complement decimals. 'src' and 'dst' are
/// 16-byte aligned and may be the same.
void decimalsFromJava(
    const __int128_t* src,
    int32_t numRows,
    __int128_t* dst,
    cuda::stream_ref stream);

/// Rewrites the values of a BYTE_ARRAY block as cuDF booleans in place:
/// every byte other than 0 becomes 1.
void bytesToBooleans(
    uint8_t* values,
    int32_t numRows,
    cuda::stream_ref stream);

} // namespace facebook::velox::cudf_velox::detail
