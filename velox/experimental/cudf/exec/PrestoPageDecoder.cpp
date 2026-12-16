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
#include "velox/experimental/cudf/exec/PrestoPageDecoder.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"

#include "velox/common/base/Crc.h"
#include "velox/common/base/Exceptions.h"
#include "velox/common/compression/Compression.h"
#include "velox/serializers/PrestoSerializerSerializationUtils.h"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda_runtime.h>

#include <fmt/format.h>
#include <folly/io/Cursor.h>
#include <folly/lang/Bits.h>

#include <algorithm>
#include <bit>
#include <cstring>

namespace facebook::velox::cudf_velox {
namespace {

using serializer::presto::detail::kCheckSumBitMask;
using serializer::presto::detail::kCompressedBitMask;
using serializer::presto::detail::kEncryptedBitMask;

constexpr size_t kHeaderBytes{
    static_cast<size_t>(serializer::presto::detail::kHeaderSize)};

// The flags the kernels raise, in the order they follow the copy tasks.
constexpr size_t kInvalidOffsetsFlag{0};
constexpr size_t kTimestampOverflowFlag{1};
constexpr size_t kNumFlags{2};

// The header of a Presto page.
struct PageHeader {
  int32_t numRows{0};
  int8_t codecMarker{0};
  int32_t uncompressedSize{0};
  int32_t compressedSize{0};
  int64_t checksum{0};

  bool compressed() const {
    return (codecMarker & kCompressedBitMask) != 0;
  }

  // Bytes of the body as the page carries it.
  size_t wireSize() const {
    return static_cast<size_t>(
        compressed() ? compressedSize : uncompressedSize);
  }
};

// Reads the header at 'cursor', which has 'remaining' bytes left, and takes
// its bytes off 'remaining'. Returns false when there is no header or the
// body it announces is not there.
bool readHeader(
    folly::io::Cursor& cursor,
    size_t& remaining,
    PageHeader& header) {
  if (remaining < kHeaderBytes) {
    return false;
  }
  header.numRows = cursor.readLE<int32_t>();
  header.codecMarker = cursor.read<int8_t>();
  header.uncompressedSize = cursor.readLE<int32_t>();
  header.compressedSize = cursor.readLE<int32_t>();
  header.checksum = cursor.readLE<int64_t>();
  remaining -= kHeaderBytes;
  if (header.numRows < 0 || header.uncompressedSize < 0 ||
      header.compressedSize < 0) {
    return false;
  }
  return header.wireSize() <= remaining;
}

// The null rows among the first 'numRows' rows of a Presto null bitmap, whose
// rows run from the top bit of each byte down.
int64_t countNullRows(const uint8_t* bytes, int32_t numRows) {
  const int32_t numFullBytes = numRows / 8;
  int64_t numNulls{0};
  int32_t i{0};
  for (; i + 8 <= numFullBytes; i += 8) {
    numNulls += std::popcount(folly::loadUnaligned<uint64_t>(bytes + i));
  }
  for (; i < numFullBytes; ++i) {
    numNulls += std::popcount(static_cast<uint32_t>(bytes[i]));
  }
  const int32_t numTailRows = numRows % 8;
  if (numTailRows > 0) {
    numNulls += std::popcount(
        static_cast<uint32_t>(bytes[numFullBytes]) >> (8 - numTailRows));
  }
  return numNulls;
}

// Ticks per second of a cuDF timestamp type, 0 for any other type.
int64_t ticksPerSecond(cudf::type_id id) {
  switch (id) {
    case cudf::type_id::TIMESTAMP_SECONDS:
      return 1;
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
      return 1'000;
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
      return 1'000'000;
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
      return 1'000'000'000;
    default:
      return 0;
  }
}

constexpr size_t alignUp(size_t value, size_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

} // namespace

// One column block of one page, as parseBody() found it.
struct PrestoPageDecoder::ParsedBlock {
  detail::PageColumnSlice slice{};
  int64_t numNulls{0};
  // Fixed width: valid rows. Strings: string bytes.
  int64_t numValues{0};
  // Strings: where the string bytes lie in the host buffer.
  int64_t charsOffset{0};
};

// static
std::optional<PrestoPageDecoder::ColumnSpec> PrestoPageDecoder::columnSpec(
    const TypePtr& type,
    const serializer::presto::PrestoVectorSerde::PrestoOptions& options) {
  if (!isTypeHeldByCudf(type)) {
    return std::nullopt;
  }
  ColumnSpec spec;
  switch (type->kind()) {
    case TypeKind::BOOLEAN:
      spec.kind = ColumnKind::kBoolean;
      spec.width = 1;
      break;
    case TypeKind::TINYINT:
      spec.width = 1;
      break;
    case TypeKind::SMALLINT:
      spec.width = 2;
      break;
    case TypeKind::INTEGER:
    case TypeKind::REAL:
      spec.width = 4;
      break;
    case TypeKind::BIGINT:
    case TypeKind::DOUBLE:
      spec.width = 8;
      break;
    case TypeKind::HUGEINT:
      // The other HUGEINT types (UUID, IPADDRESS) have block formats of
      // their own.
      if (!type->isLongDecimal()) {
        return std::nullopt;
      }
      spec.kind = ColumnKind::kLongDecimal;
      spec.width = 16;
      break;
    case TypeKind::TIMESTAMP:
      // A lossless timestamp is 16 bytes of seconds and nanoseconds.
      if (options.useLosslessTimestamp) {
        return std::nullopt;
      }
      spec.kind = ColumnKind::kTimestamp;
      spec.width = 8;
      break;
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
      spec.kind = ColumnKind::kString;
      spec.width = 0;
      break;
    default:
      return std::nullopt;
  }
  spec.encoding = serializer::presto::detail::typeToEncodingName(type);
  spec.type = veloxToCudfDataType(type);
  if (spec.kind == ColumnKind::kString) {
    if (spec.type.id() != cudf::type_id::STRING) {
      return std::nullopt;
    }
    return spec;
  }
  // The values go to the column as they are in the block, converted in place.
  if (cudf::size_of(spec.type) != static_cast<size_t>(spec.width)) {
    return std::nullopt;
  }
  if (spec.kind == ColumnKind::kTimestamp) {
    const int64_t blockTicks =
        options.useMicrosecondPrecision ? 1'000'000 : 1'000;
    const int64_t columnTicks = ticksPerSecond(spec.type.id());
    if (columnTicks == 0) {
      return std::nullopt;
    }
    if (columnTicks >= blockTicks) {
      spec.timestampMul = columnTicks / blockTicks;
    } else {
      spec.timestampDiv = blockTicks / columnTicks;
    }
  }
  return spec;
}

// static
std::optional<std::string> PrestoPageDecoder::unsupportedReason(
    const RowTypePtr& rowType,
    const serializer::presto::PrestoVectorSerde::PrestoOptions& options) {
  for (size_t i = 0; i < rowType->size(); ++i) {
    if (!columnSpec(rowType->childAt(i), options).has_value()) {
      return fmt::format(
          "column {} has no flat Presto block the device decodes: {}",
          rowType->nameOf(i),
          rowType->childAt(i)->toString());
    }
  }
  return std::nullopt;
}

// static
PrestoPageDecoder::PageSummary PrestoPageDecoder::summarize(
    const folly::IOBuf& page) {
  PageSummary summary;
  folly::io::Cursor cursor(&page);
  size_t remaining = cursor.totalLength();
  while (remaining > 0) {
    PageHeader header;
    if (!readHeader(cursor, remaining, header)) {
      summary.valid = false;
      return summary;
    }
    cursor.skip(header.wireSize());
    remaining -= header.wireSize();
    summary.numRows += header.numRows;
    summary.numBytes += header.uncompressedSize;
  }
  return summary;
}

PrestoPageDecoder::PrestoPageDecoder(
    RowTypePtr rowType,
    const serializer::presto::PrestoVectorSerde::PrestoOptions& options,
    memory::MemoryPool* pool,
    ExchangeStagingArena* stagingArena)
    : rowType_(std::move(rowType)),
      compressionKind_(options.compressionKind),
      pool_(pool),
      stagingArena_(stagingArena) {
  VELOX_CHECK_NOT_NULL(pool_);
  specs_.reserve(rowType_->size());
  for (size_t i = 0; i < rowType_->size(); ++i) {
    auto spec = columnSpec(rowType_->childAt(i), options);
    VELOX_CHECK(
        spec.has_value(),
        "Presto pages of this type cannot be decoded on the device: {}",
        rowType_->childAt(i)->toString());
    specs_.push_back(*spec);
  }
  columns_.resize(specs_.size());
}

PrestoPageDecoder::~PrestoPageDecoder() {
  releaseMemory();
}

uint8_t* PrestoPageDecoder::allocateStaging(size_t& capacity, bool& pinned) {
  pinned = false;
  if (stagingArena_ != nullptr) {
    const auto buffer = stagingArena_->allocate(capacity);
    if (buffer.data != nullptr) {
      capacity = buffer.bytes;
      pinned = true;
      return buffer.data;
    }
  }
  return static_cast<uint8_t*>(pool_->allocate(static_cast<int64_t>(capacity)));
}

void PrestoPageDecoder::freeStaging(
    uint8_t* data,
    size_t capacity,
    bool pinned) {
  if (data == nullptr) {
    return;
  }
  if (pinned) {
    // decode() has waited for the copy that read the buffer, so the next
    // batch that gets it may write to it at once.
    stagingArena_->free(data);
  } else {
    pool_->free(data, static_cast<int64_t>(capacity));
  }
}

void PrestoPageDecoder::releaseMemory() {
  freeStaging(staging_, stagingCapacity_, stagingPinned_);
  staging_ = nullptr;
  stagingCapacity_ = 0;
  stagedBytes_ = 0;
  stagingPinned_ = false;
}

void PrestoPageDecoder::reserve(size_t bytes) {
  if (bytes <= stagingCapacity_) {
    return;
  }
  // Grows by half at least, so that a batch whose size the headers did not
  // announce is copied a few times at most.
  size_t capacity = std::max(bytes, stagingCapacity_ + stagingCapacity_ / 2);
  bool pinned{false};
  auto* grown = allocateStaging(capacity, pinned);
  if (stagedBytes_ > 0) {
    std::memcpy(grown, staging_, stagedBytes_);
  }
  freeStaging(staging_, stagingCapacity_, stagingPinned_);
  staging_ = grown;
  stagingCapacity_ = capacity;
  stagingPinned_ = pinned;
}

void PrestoPageDecoder::clear(int64_t expectedBytes) {
  stagedBytes_ = 0;
  numRows_ = 0;
  numPages_ = 0;
  for (auto& column : columns_) {
    column.slices.clear();
    column.charsOffsets.clear();
    column.numNulls = 0;
    column.numValues = 0;
  }
  refusal_ = Refusal::kNone;
  refusalMessage_.clear();
  // Some room behind the page bodies for what decode() adds, so that it
  // seldom has to move them.
  const auto bodyBytes = static_cast<size_t>(
      std::clamp<int64_t>(expectedBytes, 0, kMaxBatchBytes));
  const size_t capacity = bodyBytes + bodyBytes / 8 + (size_t{64} << 10);
  if (staging_ != nullptr && !stagingPinned_ && stagingArena_ != nullptr) {
    // The buffer is pool memory kept from a batch that found the arena
    // full. It would hold every later batch that fits in it, so the arena
    // is asked again; the pool buffer stays when the arena is still full.
    const auto buffer = stagingArena_->allocate(capacity);
    if (buffer.data != nullptr) {
      freeStaging(staging_, stagingCapacity_, false);
      staging_ = buffer.data;
      stagingCapacity_ = buffer.bytes;
      stagingPinned_ = true;
    }
  }
  reserve(capacity);
}

bool PrestoPageDecoder::refuse(Refusal refusal, std::string message) {
  refusal_ = refusal;
  refusalMessage_ = std::move(message);
  return false;
}

PrestoPageDecoder::StageResult PrestoPageDecoder::stage(
    const folly::IOBuf& page) {
  refusal_ = Refusal::kNone;
  refusalMessage_.clear();

  // What the page adds is kept aside until all of it is known to be good.
  const size_t stagedBefore = stagedBytes_;
  std::vector<ParsedBlock> blocks;
  int64_t numRows{0};
  int64_t numPages{0};
  const auto result = stagePages(page, blocks, numRows, numPages);
  if (result != StageResult::kStaged) {
    stagedBytes_ = stagedBefore;
    return result;
  }

  const size_t numColumns = specs_.size();
  for (size_t i = 0; i < blocks.size(); ++i) {
    const auto& block = blocks[i];
    auto& column = columns_[i % numColumns];
    auto slice = block.slice;
    slice.firstValue = column.numValues;
    column.slices.push_back(slice);
    if (specs_[i % numColumns].kind == ColumnKind::kString) {
      column.charsOffsets.push_back(block.charsOffset);
    }
    column.numNulls += block.numNulls;
    column.numValues += block.numValues;
  }
  numRows_ += numRows;
  numPages_ += numPages;
  return StageResult::kStaged;
}

PrestoPageDecoder::StageResult PrestoPageDecoder::stagePages(
    const folly::IOBuf& page,
    std::vector<ParsedBlock>& blocks,
    int64_t& numRows,
    int64_t& numPages) {
  const auto refused = [&](Refusal refusal, std::string message) {
    refuse(refusal, std::move(message));
    return StageResult::kRefused;
  };

  folly::io::Cursor cursor(&page);
  size_t remaining = cursor.totalLength();
  while (remaining > 0) {
    PageHeader header;
    if (!readHeader(cursor, remaining, header)) {
      return refused(
          Refusal::kFormat, "a page header that does not match the page");
    }
    if ((header.codecMarker & kEncryptedBitMask) != 0) {
      return refused(Refusal::kFormat, "an encrypted page");
    }
    const bool checksummed = (header.codecMarker & kCheckSumBitMask) != 0;
    // The Presto deserializer takes neither of these.
    if (!checksummed && header.checksum != 0) {
      return refused(
          Refusal::kFormat, "a checksum on a page without the checksum bit");
    }
    if (checksummed && header.compressed() &&
        header.compressedSize >= header.uncompressedSize) {
      return refused(
          Refusal::kFormat, "a compressed page that is not smaller");
    }

    const auto bodyBytes = static_cast<size_t>(header.uncompressedSize);
    if (numRows_ + numRows + header.numRows > kMaxBatchRows ||
        stagedBytes_ + bodyBytes > static_cast<size_t>(kMaxBatchBytes)) {
      if (numPages_ > 0) {
        return StageResult::kBatchFull;
      }
      return refused(
          Refusal::kSize,
          fmt::format(
              "a page of {} rows and {} bytes, more than a device batch holds",
              numRows + header.numRows,
              stagedBytes_ + bodyBytes));
    }

    reserve(stagedBytes_ + bodyBytes);
    uint8_t* const body = staging_ + stagedBytes_;
    bits::Crc32 crc;
    if (header.compressed()) {
      const auto compressedBytes = static_cast<size_t>(header.compressedSize);
      auto compressed = folly::IOBuf::create(compressedBytes);
      cursor.pull(compressed->writableData(), compressedBytes);
      compressed->append(compressedBytes);
      if (checksummed) {
        crc.process_bytes(compressed->data(), header.compressedSize);
      }
      std::unique_ptr<folly::IOBuf> uncompressed;
      try {
        if (codec_ == nullptr) {
          codec_ = common::compressionKindToCodec(compressionKind_);
        }
        uncompressed = codec_->uncompress(
            compressed.get(), static_cast<uint64_t>(header.uncompressedSize));
      } catch (const std::exception& e) {
        return refused(
            Refusal::kFormat,
            fmt::format("a page that does not decompress: {}", e.what()));
      }
      if (uncompressed == nullptr ||
          uncompressed->computeChainDataLength() != bodyBytes) {
        return refused(
            Refusal::kFormat,
            "a page that decompresses to another size than its header says");
      }
      size_t numCopied{0};
      for (const auto& range : *uncompressed) {
        std::memcpy(body + numCopied, range.data(), range.size());
        numCopied += range.size();
      }
    } else {
      cursor.pull(body, bodyBytes);
      if (checksummed) {
        crc.process_bytes(body, header.uncompressedSize);
      }
    }
    remaining -= header.wireSize();

    if (checksummed) {
      // As the Presto deserializer computes it: the body as the page carries
      // it, then the codec marker, the rows and the uncompressed size.
      crc.process_bytes(&header.codecMarker, 1);
      crc.process_bytes(&header.numRows, 4);
      crc.process_bytes(&header.uncompressedSize, 4);
      if (static_cast<int64_t>(crc.checksum()) != header.checksum) {
        return refused(
            Refusal::kFormat, "a page whose checksum does not match");
      }
    }

    if (!parseBody(
            stagedBytes_,
            bodyBytes,
            header.numRows,
            numRows_ + numRows,
            blocks)) {
      return StageResult::kRefused;
    }
    stagedBytes_ += bodyBytes;
    numRows += header.numRows;
    ++numPages;
  }
  return StageResult::kStaged;
}

bool PrestoPageDecoder::parseBody(
    size_t offset,
    size_t size,
    int32_t numRows,
    int64_t firstRow,
    std::vector<ParsedBlock>& blocks) {
  const uint8_t* const base = staging_;
  const size_t end = offset + size;
  size_t position = offset;
  const auto readInt32 = [&](int32_t& value) {
    if (end - position < sizeof(int32_t)) {
      return false;
    }
    value = folly::loadUnaligned<int32_t>(base + position);
    position += sizeof(int32_t);
    return true;
  };
  const auto truncated = [&]() {
    return refuse(
        Refusal::kFormat, "a column block that runs past the end of its page");
  };

  int32_t numColumns{0};
  if (!readInt32(numColumns)) {
    return truncated();
  }
  if (numColumns < 0 || static_cast<size_t>(numColumns) != specs_.size()) {
    return refuse(
        Refusal::kFormat,
        fmt::format(
            "a page of {} columns where {} are expected",
            numColumns,
            specs_.size()));
  }

  const auto numPageRows = static_cast<size_t>(numRows);
  for (const auto& spec : specs_) {
    int32_t nameSize{0};
    if (!readInt32(nameSize) || nameSize < 0 ||
        end - position < static_cast<size_t>(nameSize)) {
      return truncated();
    }
    const std::string_view name(
        reinterpret_cast<const char*>(base + position),
        static_cast<size_t>(nameSize));
    position += static_cast<size_t>(nameSize);
    if (name != spec.encoding) {
      // Keeps a name of any length out of the message.
      return refuse(
          Refusal::kEncoding,
          fmt::format(
              "a {} block where {} is expected",
              name.substr(0, 32),
              spec.encoding));
    }
    int32_t numPositions{0};
    if (!readInt32(numPositions)) {
      return truncated();
    }
    if (numPositions != numRows) {
      return refuse(
          Refusal::kFormat,
          fmt::format(
              "a block of {} rows in a page of {}", numPositions, numRows));
    }

    ParsedBlock block;
    block.slice.firstRow = firstRow;
    block.slice.numRows = numRows;
    block.slice.nullsOffset = -1;
    if (spec.kind == ColumnKind::kString) {
      // One int32 end offset per row comes before the null flags.
      const size_t offsetsBytes = numPageRows * sizeof(int32_t);
      if (end - position < offsetsBytes) {
        return truncated();
      }
      block.slice.dataOffset = static_cast<int64_t>(position);
      position += offsetsBytes;
    }

    if (end - position < 1) {
      return truncated();
    }
    const bool hasNulls = base[position] != 0;
    ++position;
    if (hasNulls) {
      const size_t nullBytes = (numPageRows + 7) / 8;
      if (end - position < nullBytes) {
        return truncated();
      }
      block.numNulls = countNullRows(base + position, numRows);
      // A bitmap without a null row is as good as none.
      if (block.numNulls > 0) {
        block.slice.nullsOffset = static_cast<int64_t>(position);
      }
      position += nullBytes;
    }

    if (spec.kind == ColumnKind::kString) {
      int32_t numChars{0};
      if (!readInt32(numChars) || numChars < 0 ||
          end - position < static_cast<size_t>(numChars)) {
        return truncated();
      }
      // The device checks every offset against its neighbour and the string
      // bytes; the last one must also end where the bytes end.
      const int32_t lastEnd = numRows == 0
          ? 0
          : folly::loadUnaligned<int32_t>(
                base + block.slice.dataOffset +
                (numPageRows - 1) * sizeof(int32_t));
      if (lastEnd != numChars) {
        return refuse(
            Refusal::kFormat,
            fmt::format(
                "string offsets that end at {} of {} string bytes",
                lastEnd,
                numChars));
      }
      block.charsOffset = static_cast<int64_t>(position);
      block.slice.numBytes = numChars;
      block.numValues = numChars;
      position += static_cast<size_t>(numChars);
    } else {
      // The block holds the values of the valid rows only.
      const int64_t numValid = numRows - block.numNulls;
      const size_t valueBytes =
          static_cast<size_t>(numValid) * static_cast<size_t>(spec.width);
      if (end - position < valueBytes) {
        return truncated();
      }
      block.slice.dataOffset = static_cast<int64_t>(position);
      block.numValues = numValid;
      position += valueBytes;
    }
    // A page without rows adds nothing to a column.
    if (numRows > 0) {
      blocks.push_back(block);
    }
  }
  if (position != end) {
    return refuse(
        Refusal::kFormat,
        fmt::format(
            "{} bytes after the last column block of a page", end - position));
  }
  return true;
}

std::unique_ptr<cudf::table> PrestoPageDecoder::decode(
    cuda::stream_ref stream,
    rmm::device_async_resource_ref outputMr,
    rmm::device_async_resource_ref temporaryMr) {
  refusal_ = Refusal::kNone;
  refusalMessage_.clear();
  if (specs_.empty() || numRows_ == 0) {
    return std::make_unique<cudf::table>();
  }
  VELOX_CHECK_LE(numRows_, kMaxBatchRows);
  const auto numRows = static_cast<cudf::size_type>(numRows_);
  const size_t numColumns = specs_.size();

  // A string column and a column without a null row are copied from the
  // pages range by range; a fixed-width column with null rows is gathered.
  const auto copiesRanges = [&](size_t c) {
    return specs_[c].kind == ColumnKind::kString || columns_[c].numNulls == 0;
  };

  // What the device needs besides the page bodies follows them in the host
  // buffer, so that one copy takes everything: the slices of every column,
  // the copy tasks and the flags the kernels raise.
  size_t numSlices{0};
  size_t numTasks{0};
  for (size_t c = 0; c < numColumns; ++c) {
    numSlices += columns_[c].slices.size();
    if (copiesRanges(c)) {
      numTasks += columns_[c].slices.size();
    }
  }
  const size_t slicesOffset = alignUp(stagedBytes_, 8);
  const size_t tasksOffset =
      slicesOffset + numSlices * sizeof(detail::PageColumnSlice);
  const size_t flagsOffset = tasksOffset + numTasks * sizeof(detail::CopyTask);
  const size_t blobBytes = flagsOffset + kNumFlags * sizeof(int32_t);
  reserve(blobBytes);

  // Every device buffer is allocated before the copy tasks are written: they
  // name the buffers.
  rmm::device_buffer blob(blobBytes, stream, temporaryMr);
  auto* const deviceBase = static_cast<uint8_t*>(blob.data());
  struct ColumnOutput {
    // The values, or the string bytes.
    rmm::device_buffer data;
    // Strings: numRows + 1 int32 offsets.
    rmm::device_buffer offsets;
  };
  std::vector<ColumnOutput> outputs(numColumns);
  std::vector<cuda::device_buffer<std::byte>> masks;
  masks.reserve(numColumns);
  const auto noMask = [&]() {
    return cudf::create_null_mask(
        0,
        cudf::mask_state::UNALLOCATED,
        stream,
        cudf::memory_resources{outputMr, temporaryMr});
  };
  for (size_t c = 0; c < numColumns; ++c) {
    const auto& spec = specs_[c];
    const auto& column = columns_[c];
    if (spec.kind == ColumnKind::kString) {
      outputs[c].offsets = rmm::device_buffer(
          (static_cast<size_t>(numRows) + 1) * sizeof(int32_t),
          stream,
          outputMr);
      outputs[c].data = rmm::device_buffer(
          static_cast<size_t>(column.numValues), stream, outputMr);
    } else {
      outputs[c].data = rmm::device_buffer(
          static_cast<size_t>(numRows) * static_cast<size_t>(spec.width),
          stream,
          outputMr);
    }
    if (column.numNulls > 0) {
      masks.push_back(
          cudf::create_null_mask(
              numRows,
              cudf::mask_state::UNINITIALIZED,
              stream,
              cudf::memory_resources{outputMr, temporaryMr}));
    } else {
      masks.push_back(noMask());
    }
  }

  std::vector<size_t> firstSlices(numColumns);
  std::vector<detail::CopyTask> tasks;
  tasks.reserve(numTasks);
  size_t numSlicesWritten{0};
  for (size_t c = 0; c < numColumns; ++c) {
    const auto& spec = specs_[c];
    const auto& column = columns_[c];
    firstSlices[c] = numSlicesWritten;
    if (!column.slices.empty()) {
      std::memcpy(
          staging_ + slicesOffset +
              numSlicesWritten * sizeof(detail::PageColumnSlice),
          column.slices.data(),
          column.slices.size() * sizeof(detail::PageColumnSlice));
    }
    numSlicesWritten += column.slices.size();
    if (!copiesRanges(c)) {
      continue;
    }
    auto* const data = static_cast<uint8_t*>(outputs[c].data.data());
    for (size_t i = 0; i < column.slices.size(); ++i) {
      const auto& slice = column.slices[i];
      if (spec.kind == ColumnKind::kString) {
        tasks.push_back(
            {deviceBase + column.charsOffsets[i],
             data + slice.firstValue,
             static_cast<size_t>(slice.numBytes)});
      } else {
        tasks.push_back(
            {deviceBase + slice.dataOffset,
             data + slice.firstRow * spec.width,
             static_cast<size_t>(slice.numRows) *
                 static_cast<size_t>(spec.width)});
      }
    }
  }
  VELOX_CHECK_EQ(tasks.size(), numTasks);
  if (!tasks.empty()) {
    std::memcpy(
        staging_ + tasksOffset,
        tasks.data(),
        tasks.size() * sizeof(detail::CopyTask));
  }
  std::memset(staging_ + flagsOffset, 0, kNumFlags * sizeof(int32_t));

  // Waits for the stream when an exception leaves between the copy and the
  // wait of the batch. The queued copy and kernels use 'staging_', 'blob' and
  // the output buffers, which unwinding and the operator's close() release.
  // Declared after those buffers, so that it runs before they are freed.
  struct WaitOnUnwind {
    cuda::stream_ref stream;
    bool armed;
    ~WaitOnUnwind() {
      if (!armed) {
        return;
      }
      try {
        stream.sync();
      } catch (...) {
      }
    }
  } waitOnUnwind{stream, true};

  // The one host-to-device copy of the batch. The host buffer outlives it:
  // nothing touches the buffer before the stream has been waited for. From a
  // buffer of the arena the copy is queued and the device reads the buffer
  // later; from pool memory the CUDA driver copies the bytes before it
  // returns.
  CUDF_CUDA_TRY(
      cudaMemcpyAsync(
          deviceBase,
          staging_,
          blobBytes,
          cudaMemcpyHostToDevice,
          stream.get()));

  const auto* const deviceSlices =
      reinterpret_cast<const detail::PageColumnSlice*>(
          deviceBase + slicesOffset);
  auto* const deviceFlags =
      reinterpret_cast<int32_t*>(deviceBase + flagsOffset);
  detail::runDeviceCopyTasks(
      reinterpret_cast<const detail::CopyTask*>(deviceBase + tasksOffset),
      numTasks,
      stream,
      temporaryMr);
  for (size_t c = 0; c < numColumns; ++c) {
    const auto& spec = specs_[c];
    const auto& column = columns_[c];
    const auto* const slices = deviceSlices + firstSlices[c];
    const auto numColumnSlices = static_cast<int32_t>(column.slices.size());
    auto* const mask = reinterpret_cast<cudf::bitmask_type*>(masks[c].data());
    auto* const data = static_cast<uint8_t*>(outputs[c].data.data());
    if (column.numNulls > 0) {
      detail::decodePrestoNulls(
          deviceBase, slices, numColumnSlices, numRows, mask, stream);
    }
    if (spec.kind == ColumnKind::kString) {
      detail::decodePrestoStringOffsets(
          deviceBase,
          slices,
          numColumnSlices,
          numRows,
          static_cast<int32_t*>(outputs[c].offsets.data()),
          deviceFlags + kInvalidOffsetsFlag,
          stream);
      continue;
    }
    if (column.numNulls > 0) {
      detail::expandPrestoValues(
          deviceBase,
          slices,
          numColumnSlices,
          spec.width,
          mask,
          numRows,
          data,
          stream,
          temporaryMr);
    }
    if (spec.kind == ColumnKind::kBoolean) {
      detail::bytesToBooleans(data, numRows, stream);
    } else if (spec.kind == ColumnKind::kLongDecimal) {
      detail::decimalsFromJava(
          reinterpret_cast<const __int128_t*>(data),
          numRows,
          reinterpret_cast<__int128_t*>(data),
          stream);
    } else if (
        spec.kind == ColumnKind::kTimestamp &&
        (spec.timestampMul != 1 || spec.timestampDiv != 1)) {
      detail::scaleTimestamps(
          reinterpret_cast<const int64_t*>(data),
          numRows,
          spec.timestampMul,
          spec.timestampDiv,
          reinterpret_cast<int64_t*>(data),
          deviceFlags + kTimestampOverflowFlag,
          stream);
    }
  }

  // The one wait of the batch: the columns are complete after it, and the
  // flags say whether they may be used.
  int32_t flags[kNumFlags] = {0, 0};
  CUDF_CUDA_TRY(
      cudaMemcpyAsync(
          flags,
          deviceFlags,
          sizeof(flags),
          cudaMemcpyDeviceToHost,
          stream.get()));
  stream.sync();
  waitOnUnwind.armed = false;
  if (flags[kInvalidOffsetsFlag] != 0) {
    refuse(Refusal::kDevice, "string offsets that are out of order");
    return nullptr;
  }
  if (flags[kTimestampOverflowFlag] != 0) {
    refuse(
        Refusal::kDevice,
        "a timestamp outside the range of the cuDF timestamp unit");
    return nullptr;
  }

  std::vector<std::unique_ptr<cudf::column>> result;
  result.reserve(numColumns);
  for (size_t c = 0; c < numColumns; ++c) {
    const auto& spec = specs_[c];
    const auto numNulls = static_cast<cudf::size_type>(columns_[c].numNulls);
    if (spec.kind == ColumnKind::kString) {
      auto offsets = std::make_unique<cudf::column>(
          cudf::data_type{cudf::type_id::INT32},
          numRows + 1,
          std::move(outputs[c].offsets),
          noMask(),
          0);
      result.push_back(
          cudf::make_strings_column(
              numRows,
              std::move(offsets),
              std::move(outputs[c].data),
              numNulls,
              std::move(masks[c])));
    } else {
      result.push_back(
          std::make_unique<cudf::column>(
              spec.type,
              numRows,
              std::move(outputs[c].data),
              std::move(masks[c]),
              numNulls));
    }
  }
  return std::make_unique<cudf::table>(std::move(result));
}

} // namespace facebook::velox::cudf_velox
