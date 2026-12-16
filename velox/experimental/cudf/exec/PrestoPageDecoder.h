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

#include "velox/experimental/cudf/exec/ExchangeStagingArena.h"
#include "velox/experimental/cudf/serializers/PrestoPageDevice.h"

#include "velox/common/compression/Compression.h"
#include "velox/common/memory/MemoryPool.h"
#include "velox/serializers/PrestoSerializer.h"
#include "velox/type/Type.h"

#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <folly/compression/Compression.h>
#include <folly/io/IOBuf.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace facebook::velox::cudf_velox {

/// Decodes a batch of Presto pages whose columns are flat blocks into one
/// cuDF table (Patch 152).
///
/// The host reads the header of every page and of every column block,
/// verifies the checksum of a page that carries one, decompresses a
/// compressed page and gathers the page bodies in one buffer. decode() copies
/// that buffer to the device once and builds each column there with a number
/// of kernels that does not depend on the number of pages.
///
/// A page is refused, and left to the Presto deserializer, when anything in
/// it is not what the flat encoding of the row type gives: a dictionary, RLE
/// or nested block, a block of another type, sizes that do not add up to the
/// page, a checksum that does not match. Every size is checked against the
/// page on the host before the device reads a byte.
class PrestoPageDecoder {
 public:
  /// Why a page or a batch is left to the Presto deserializer.
  enum class Refusal {
    kNone,
    /// A column block is not the flat block of its type: a dictionary, RLE or
    /// nested encoding, or the block of another type.
    kEncoding,
    /// A header, the checksum, the compression or the sizes of the page do
    /// not parse as a page of the row type.
    kFormat,
    /// The page alone exceeds what one device batch holds.
    kSize,
    /// The device found string offsets out of order or a timestamp outside
    /// the range of the cuDF unit.
    kDevice,
  };

  /// What stage() did with a page.
  enum class StageResult {
    /// The page is part of the batch.
    kStaged,
    /// The batch has no room for the page, which starts the next batch.
    kBatchFull,
    /// The page is refused; see refusal().
    kRefused,
  };

  /// What the headers of the Presto pages inside one serialized page say.
  struct PageSummary {
    int64_t numRows{0};
    /// Uncompressed bytes of the page bodies.
    int64_t numBytes{0};
    /// False when a header does not parse; the counts then cover the pages
    /// before it.
    bool valid{true};
  };

  /// Page bodies a batch holds at most. Keeps the string bytes of a column
  /// within the int32 offsets of a cuDF strings column.
  static constexpr int64_t kMaxBatchBytes{int64_t{1} << 30};

  /// Rows a batch holds at most: a cuDF column and its offsets.
  static constexpr int64_t kMaxBatchRows{
      std::numeric_limits<int32_t>::max() - 1};

  /// Returns why pages of 'rowType' serialized with 'options' cannot be
  /// decoded on the device, or nullopt when they can.
  static std::optional<std::string> unsupportedReason(
      const RowTypePtr& rowType,
      const serializer::presto::PrestoVectorSerde::PrestoOptions& options);

  /// Reads the page headers of 'page' without touching the page bodies.
  static PageSummary summarize(const folly::IOBuf& page);

  /// The host buffer the page bodies are gathered in is a buffer of
  /// 'stagingArena', pinned memory, while the arena has room for it, and
  /// comes from 'pool' otherwise. nullptr never uses pinned memory.
  PrestoPageDecoder(
      RowTypePtr rowType,
      const serializer::presto::PrestoVectorSerde::PrestoOptions& options,
      memory::MemoryPool* pool,
      ExchangeStagingArena* stagingArena);

  ~PrestoPageDecoder();

  PrestoPageDecoder(const PrestoPageDecoder&) = delete;
  PrestoPageDecoder& operator=(const PrestoPageDecoder&) = delete;

  /// Starts a batch. 'expectedBytes' sizes the host buffer for the page
  /// bodies to come.
  void clear(int64_t expectedBytes);

  /// Adds the Presto pages inside 'page' to the batch. Leaves the batch as
  /// it was unless the result is kStaged.
  StageResult stage(const folly::IOBuf& page);

  /// Why the last stage() or decode() refused.
  Refusal refusal() const {
    return refusal_;
  }

  /// The reason of refusal() in words, for the log.
  const std::string& refusalMessage() const {
    return refusalMessage_;
  }

  /// Rows of the batch.
  int64_t numRows() const {
    return numRows_;
  }

  /// Bytes of the page bodies of the batch.
  int64_t numBytes() const {
    return static_cast<int64_t>(stagedBytes_);
  }

  /// Presto pages of the batch.
  int64_t numPages() const {
    return numPages_;
  }

  /// Builds the columns of the batch on 'stream' and waits for them. Returns
  /// a table without columns for a row type without columns or a batch
  /// without rows, and nullptr when the device refuses the batch (see
  /// refusal()), which stays staged. Copies to the device once. Leaves no
  /// work queued on 'stream', also when it throws.
  std::unique_ptr<cudf::table> decode(
      cuda::stream_ref stream,
      rmm::device_async_resource_ref outputMr,
      rmm::device_async_resource_ref temporaryMr);

  /// True when the host buffer of the batch is pinned memory, from which the
  /// device copies without a copy inside the CUDA driver.
  bool stagingPinned() const {
    return stagingPinned_;
  }

  /// Frees the host buffer. Not while a decode() is under way: the device
  /// reads the buffer until decode() has waited for its stream.
  void releaseMemory();

 private:
  enum class ColumnKind { kFixed, kBoolean, kTimestamp, kLongDecimal, kString };

  // How the blocks of one column are decoded.
  struct ColumnSpec {
    ColumnKind kind{ColumnKind::kFixed};
    // Bytes of a value in the block, 0 for strings.
    int32_t width{0};
    std::string_view encoding;
    cudf::data_type type;
    // Timestamps: from the unit of the block to the unit of 'type'.
    int64_t timestampMul{1};
    int64_t timestampDiv{1};
  };

  // The blocks of one column in the batch.
  struct ColumnBatch {
    std::vector<cudf_velox::detail::PageColumnSlice> slices;
    // Strings: where the string bytes of each slice lie in the host buffer.
    std::vector<int64_t> charsOffsets;
    int64_t numNulls{0};
    // Fixed width: valid rows. Strings: string bytes.
    int64_t numValues{0};
  };

  static std::optional<ColumnSpec> columnSpec(
      const TypePtr& type,
      const serializer::presto::PrestoVectorSerde::PrestoOptions& options);

  struct ParsedBlock;

  // Copies the bodies of the Presto pages inside 'page' to the host buffer
  // and parses them: one block per column and page with rows is appended to
  // 'blocks', and the rows and pages are added to 'numRows' and 'numPages'.
  StageResult stagePages(
      const folly::IOBuf& page,
      std::vector<ParsedBlock>& blocks,
      int64_t& numRows,
      int64_t& numPages);

  // Parses the body of one page, 'size' bytes at 'offset' of the host buffer,
  // whose rows start at row 'firstRow' of the batch. Returns false, with the
  // refusal set, when the body is not the flat blocks of the row type.
  bool parseBody(
      size_t offset,
      size_t size,
      int32_t numRows,
      int64_t firstRow,
      std::vector<ParsedBlock>& blocks);

  // Records why a page or the batch is refused. Returns false.
  bool refuse(Refusal refusal, std::string message);

  // Grows the host buffer to 'bytes', keeping its first 'stagedBytes_'.
  void reserve(size_t bytes);

  // Allocates a host buffer of at least 'capacity' bytes. Sets 'capacity' to
  // its size and 'pinned' to whether it is a buffer of the arena.
  uint8_t* allocateStaging(size_t& capacity, bool& pinned);

  // Frees a buffer of allocateStaging(). The device must not be reading it.
  void freeStaging(uint8_t* data, size_t capacity, bool pinned);

  const RowTypePtr rowType_;
  const common::CompressionKind compressionKind_;
  memory::MemoryPool* const pool_;
  ExchangeStagingArena* const stagingArena_;
  std::vector<ColumnSpec> specs_;

  // Decompresses the pages; made for the first compressed page.
  std::unique_ptr<folly::compression::Codec> codec_;

  // The page bodies of the batch back to back, followed in decode() by what
  // the device needs besides.
  uint8_t* staging_{nullptr};
  size_t stagingCapacity_{0};
  size_t stagedBytes_{0};
  bool stagingPinned_{false};

  std::vector<ColumnBatch> columns_;
  int64_t numRows_{0};
  int64_t numPages_{0};

  Refusal refusal_{Refusal::kNone};
  std::string refusalMessage_;
};

} // namespace facebook::velox::cudf_velox
