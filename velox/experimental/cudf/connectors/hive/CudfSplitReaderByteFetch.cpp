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

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/connectors/hive/BufferedInputDataSource.h"
#include "velox/experimental/cudf/connectors/hive/CudfSplitReaderByteFetch.h"

#include "velox/common/base/Exceptions.h"

#include <cudf/io/parquet_io_utils.hpp>
#include <cudf/utilities/error.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <functional>
#include <future>
#include <iterator>
#include <limits>
#include <numeric>
#include <tuple>
#include <utility>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {

namespace {

// Keeps the datasource alive while cuDF drains its completion future. The
// explicit destructor is important when the outer deferred future is
// discarded: lambda-capture destruction order alone cannot provide this
// lifetime rule, and a read still in flight would otherwise write through a
// datasource, or into buffers, released before it finishes.
class RetainedReadCompletion {
 public:
  RetainedReadCompletion(
      std::shared_ptr<cudf::io::datasource> dataSource,
      std::future<void> completion)
      : dataSource_(std::move(dataSource)),
        completion_(std::move(completion)) {}

  RetainedReadCompletion(RetainedReadCompletion&& other) noexcept
      : dataSource_(std::move(other.dataSource_)),
        completion_(std::move(other.completion_)) {}

  RetainedReadCompletion(const RetainedReadCompletion&) = delete;
  RetainedReadCompletion& operator=(const RetainedReadCompletion&) = delete;
  RetainedReadCompletion& operator=(RetainedReadCompletion&&) = delete;

  ~RetainedReadCompletion() noexcept {
    if (completion_.valid()) {
      try {
        completion_.get();
      } catch (...) {
      }
    }
  }

  void get() {
    completion_.get();
  }

 private:
  std::shared_ptr<cudf::io::datasource> dataSource_;
  std::future<void> completion_;
};

// Same lifetime rule for a whole-batch buffered read, which additionally
// checks that every request was read in full.
class BufferedReadCompletion {
 public:
  BufferedReadCompletion(
      std::shared_ptr<cudf::io::datasource> dataSource,
      std::future<std::vector<size_t>> completion,
      std::vector<size_t> expectedSizes)
      : dataSource_(std::move(dataSource)),
        completion_(std::move(completion)),
        expectedSizes_(std::move(expectedSizes)) {}

  BufferedReadCompletion(BufferedReadCompletion&& other) noexcept
      : dataSource_(std::move(other.dataSource_)),
        completion_(std::move(other.completion_)),
        expectedSizes_(std::move(other.expectedSizes_)) {}

  BufferedReadCompletion(const BufferedReadCompletion&) = delete;
  BufferedReadCompletion& operator=(const BufferedReadCompletion&) = delete;
  BufferedReadCompletion& operator=(BufferedReadCompletion&&) = delete;

  ~BufferedReadCompletion() noexcept {
    if (completion_.valid()) {
      try {
        std::ignore = completion_.get();
      } catch (...) {
      }
    }
  }

  void get() {
    const auto actualSizes = completion_.get();
    VELOX_CHECK_EQ(
        actualSizes.size(),
        expectedSizes_.size(),
        "Buffered device batch returned the wrong number of results");
    for (size_t index = 0; index < actualSizes.size(); ++index) {
      VELOX_CHECK_EQ(
          actualSizes[index],
          expectedSizes_[index],
          "Buffered device read was unexpectedly short");
    }
  }

 private:
  std::shared_ptr<cudf::io::datasource> dataSource_;
  std::future<std::vector<size_t>> completion_;
  std::vector<size_t> expectedSizes_;
};

// Wraps a completion state in a deferred future: waiting on the fetch drains
// the reads and rethrows their failure, and discarding it still drains them
// through the state's destructor before the destination buffers go away.
template <typename Completion>
std::future<void> deferCompletion(Completion completion) {
  return std::async(
      std::launch::deferred,
      [completion = std::move(completion)]() mutable { completion.get(); });
}

// Stages all ranges of a BufferedInput-backed source as one batch so that
// cached fragments share the pinned staging transfer and completion lifetime,
// instead of being copied one range at a time through cuDF's per-range
// device_read_async path.
ByteRangeFetch fetchBufferedByteRangesAsync(
    std::shared_ptr<cudf::io::datasource> dataSource,
    BufferedInputDataSource& bufferedInput,
    cudf::host_span<const cudf::io::text::byte_range_info> byteRanges,
    cuda::stream_ref stream,
    cudf::memory_resources mr) {
  // Pad the buffer to a multiple of 8 bytes, as cuDF pads its own column
  // chunk buffers (cudf::io::detail::BUFFER_PADDING_MULTIPLE, an internal
  // constant): the Parquet decode kernels read in 8-byte words.
  constexpr size_t kBufferPaddingMultiple = 8;

  // Validate before arithmetic or allocation. byte_range_info uses signed
  // fields, so accumulating an invalid negative size into size_t would
  // otherwise underflow before the request builder rejected it.
  std::vector<size_t> rangeOffsets;
  std::vector<size_t> rangeSizes;
  rangeOffsets.reserve(byteRanges.size());
  rangeSizes.reserve(byteRanges.size());
  size_t totalSize = 0;
  for (const auto& byteRange : byteRanges) {
    const auto offset = byteRange.offset();
    const auto size = byteRange.size();
    VELOX_CHECK_GE(offset, 0, "Device read offset must be nonnegative");
    VELOX_CHECK_GE(size, 0, "Device read size must be nonnegative");
    VELOX_CHECK_LE(
        static_cast<uint64_t>(offset),
        std::numeric_limits<size_t>::max(),
        "Device read offset does not fit size_t");
    VELOX_CHECK_LE(
        static_cast<uint64_t>(size),
        std::numeric_limits<size_t>::max(),
        "Device read size does not fit size_t");
    const auto requestSize = static_cast<size_t>(size);
    VELOX_CHECK_LE(
        requestSize,
        std::numeric_limits<size_t>::max() - totalSize,
        "Total device read size overflows size_t");
    rangeOffsets.push_back(static_cast<size_t>(offset));
    rangeSizes.push_back(requestSize);
    totalSize += requestSize;
  }
  VELOX_CHECK_LE(
      totalSize,
      std::numeric_limits<size_t>::max() - (kBufferPaddingMultiple - 1),
      "Padded device read size overflows size_t");
  const auto paddedSize = (totalSize + kBufferPaddingMultiple - 1) /
      kBufferPaddingMultiple * kBufferPaddingMultiple;

  // Allocate one device buffer for all column chunks.
  std::vector<rmm::device_buffer> columnChunkBuffers;
  columnChunkBuffers.emplace_back(paddedSize, stream, mr.get_output_mr());
  auto* bufferData = static_cast<uint8_t*>(columnChunkBuffers.back().data());
  if (const auto paddingSize = paddedSize - totalSize; paddingSize != 0) {
    CUDF_CUDA_TRY(
        cudaMemsetAsync(bufferData + totalSize, 0, paddingSize, stream.get()));
  }

  std::vector<cudf::device_span<const uint8_t>> columnChunkData;
  columnChunkData.reserve(byteRanges.size());
  std::ignore = std::accumulate(
      rangeSizes.begin(),
      rangeSizes.end(),
      std::size_t{0},
      [&](auto offset, auto rangeSize) {
        // A nonempty list of empty ranges has a zero-byte allocation, whose
        // data pointer is null. Even adding zero to null is undefined.
        auto* rangeData = bufferData == nullptr ? nullptr : bufferData + offset;
        columnChunkData.emplace_back(rangeData, rangeSize);
        return offset + rangeSize;
      });

  // Submit one immutable batch so cached fragments share the pinned staging
  // transfer and completion lifetime.
  std::vector<DeviceReadRequest> requests;
  std::vector<size_t> expectedSizes;
  requests.reserve(byteRanges.size());
  expectedSizes.reserve(byteRanges.size());
  for (size_t index = 0; index < byteRanges.size(); ++index) {
    requests.push_back(
        {rangeOffsets[index],
         rangeSizes[index],
         const_cast<uint8_t*>(columnChunkData[index].data())});
    expectedSizes.push_back(rangeSizes[index]);
  }

  auto batchCompletion = bufferedInput.deviceReadBatchAsync(
      cudf::host_span<DeviceReadRequest const>{
          requests.data(), requests.size()},
      stream);
  return {
      .buffers = std::move(columnChunkBuffers),
      .data = std::move(columnChunkData),
      .pending = deferCompletion(
          BufferedReadCompletion{
              std::move(dataSource),
              std::move(batchCompletion),
              std::move(expectedSizes)})};
}

} // namespace

void ByteRangeFetch::wait() {
  if (pending.valid()) {
    pending.get();
  }
}

std::pair<
    std::vector<std::unique_ptr<cudf::io::datasource::buffer>>,
    std::vector<cudf::host_span<const uint8_t>>>
fetchPageIndexes(
    const std::shared_ptr<cudf::io::datasource>& dataSource,
    cudf::host_span<const cudf::io::text::byte_range_info>
        pageIndexByteRanges) {
  std::vector<std::reference_wrapper<cudf::io::datasource>> dataSources{
      std::ref(*dataSource)};
  auto buffers = cudf::io::parquet::fetch_page_indexes_to_host(
      dataSources, pageIndexByteRanges);

  std::vector<cudf::host_span<const uint8_t>> spans;
  spans.reserve(buffers.size());
  std::transform(
      buffers.begin(),
      buffers.end(),
      std::back_inserter(spans),
      [](const auto& buffer) {
        return buffer->size() == 0 ? cudf::host_span<const uint8_t>{}
                                   : cudf::host_span<const uint8_t>{*buffer};
      });

  return {std::move(buffers), std::move(spans)};
}

ByteRangeFetch fetchByteRangesAsync(
    std::shared_ptr<cudf::io::datasource> dataSource,
    cudf::host_span<const cudf::io::text::byte_range_info> byteRanges,
    bool serializeSubmissions,
    cuda::stream_ref stream,
    cudf::memory_resources mr) {
  if (auto* bufferedInput =
          dynamic_cast<BufferedInputDataSource*>(dataSource.get())) {
    return fetchBufferedByteRangesAsync(
        std::move(dataSource), *bufferedInput, byteRanges, stream, mr);
  }

  // cuDF owns the generic KvikIO/host implementation. Delegating avoids a
  // second copy of its coalescing, short-read validation, failure draining,
  // and host-buffer lifetime rules at the Velox boundary.
  auto const ioSubmissionPolicy = serializeSubmissions
      ? cudf::io::parquet::io_submission_policy::SERIALIZE
      : cudf::io::parquet::io_submission_policy::INTERLEAVE;
  auto [buffers, data, pending] =
      cudf::io::parquet::fetch_byte_ranges_to_device_async(
          *dataSource,
          {byteRanges.data(), byteRanges.size()},
          ioSubmissionPolicy,
          stream,
          mr);
  return {
      .buffers = std::move(buffers),
      .data = std::move(data),
      .pending = deferCompletion(
          RetainedReadCompletion{std::move(dataSource), std::move(pending)})};
}

} // namespace facebook::velox::cudf_velox::connector::hive
