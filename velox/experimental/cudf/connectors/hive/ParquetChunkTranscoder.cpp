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

#include "velox/experimental/cudf/connectors/hive/ParquetChunkTranscoder.h"

// Host decoders. zstd is required. The others are compiled in by default
// where Velox always links their library; a build without one sets its
// macro to 0 and the codec is then refused as unsupported.
#ifndef VELOX_CUDF_TRANSCODE_SNAPPY
#define VELOX_CUDF_TRANSCODE_SNAPPY 1
#endif
#ifndef VELOX_CUDF_TRANSCODE_GZIP
#define VELOX_CUDF_TRANSCODE_GZIP 1
#endif
#ifndef VELOX_CUDF_TRANSCODE_LZ4
#define VELOX_CUDF_TRANSCODE_LZ4 0
#endif

#include <zstd.h>
#if VELOX_CUDF_TRANSCODE_SNAPPY
#include <snappy.h>
#endif
#if VELOX_CUDF_TRANSCODE_GZIP
#include <zlib.h>
#endif
#if VELOX_CUDF_TRANSCODE_LZ4
#include <lz4.h>
#endif

#include <array>
#include <cstring>
#include <limits>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {

using Codec = ParquetChunkTranscoder::Codec;
using Refusal = ParquetChunkTranscoder::Refusal;
using Layout = ParquetChunkTranscoder::Layout;
using Page = ParquetChunkTranscoder::Page;

// Type codes of the Thrift compact protocol.
constexpr uint8_t kCompactTrue = 1;
constexpr uint8_t kCompactFalse = 2;
constexpr uint8_t kCompactByte = 3;
constexpr uint8_t kCompactI16 = 4;
constexpr uint8_t kCompactI32 = 5;
constexpr uint8_t kCompactI64 = 6;
constexpr uint8_t kCompactDouble = 7;
constexpr uint8_t kCompactBinary = 8;
constexpr uint8_t kCompactList = 9;
constexpr uint8_t kCompactSet = 10;
constexpr uint8_t kCompactMap = 11;
constexpr uint8_t kCompactStruct = 12;
constexpr uint8_t kCompactUuid = 13;

// Field ids of the Parquet PageHeader struct.
constexpr int32_t kFieldType = 1;
constexpr int32_t kFieldUncompressedSize = 2;
constexpr int32_t kFieldCompressedSize = 3;
constexpr int32_t kFieldCrc = 4;
constexpr int32_t kFieldDataPageHeader = 5;
constexpr int32_t kFieldIndexPageHeader = 6;
constexpr int32_t kFieldDictionaryPageHeader = 7;
constexpr int32_t kFieldDataPageHeaderV2 = 8;

// Values of the Parquet PageType enum.
constexpr int32_t kPageTypeData = 0;
constexpr int32_t kPageTypeIndex = 1;
constexpr int32_t kPageTypeDictionary = 2;
constexpr int32_t kPageTypeDataV2 = 3;

// Nesting bound for skipped values; a page header nests three structs.
constexpr int kMaxSkipDepth = 32;

// Reads Thrift compact protocol values from a byte range. Any read past the
// end, any unknown type and any value out of range clears ok(), after which
// every read returns zero and consumes nothing.
class CompactReader {
 public:
  CompactReader(const uint8_t* begin, const uint8_t* end)
      : cur_(begin), end_(end) {}

  bool ok() const {
    return ok_;
  }

  const uint8_t* position() const {
    return cur_;
  }

  uint8_t readByte() {
    if (!ok_ || cur_ >= end_) {
      ok_ = false;
      return 0;
    }
    return *cur_++;
  }

  uint64_t readVarint() {
    uint64_t value{0};
    for (int shift = 0; shift < 64; shift += 7) {
      const auto byte = readByte();
      if (!ok_) {
        return 0;
      }
      value |= static_cast<uint64_t>(byte & 0x7f) << shift;
      if ((byte & 0x80) == 0) {
        return value;
      }
    }
    ok_ = false;
    return 0;
  }

  int64_t readZigzag() {
    const auto value = readVarint();
    return static_cast<int64_t>(value >> 1) ^ -static_cast<int64_t>(value & 1);
  }

  // Reads a zigzag varint that must fit an int32.
  int32_t readInt32() {
    const auto value = readZigzag();
    if (value < std::numeric_limits<int32_t>::min() ||
        value > std::numeric_limits<int32_t>::max()) {
      ok_ = false;
      return 0;
    }
    return static_cast<int32_t>(value);
  }

  // Reads a field header of a struct whose previous field was 'lastId'.
  // Returns false at the struct's stop byte and on error; ok() tells the two
  // apart.
  bool readFieldHeader(int32_t lastId, int32_t& id, uint8_t& type) {
    const auto byte = readByte();
    if (!ok_ || byte == 0) {
      return false;
    }
    type = byte & 0x0f;
    const int32_t delta = byte >> 4;
    if (delta != 0) {
      // Field ids are 16 bits wide. Without the bound the running id of a
      // struct with very many fields overflows.
      if (lastId > std::numeric_limits<int16_t>::max() - delta) {
        ok_ = false;
        return false;
      }
      id = lastId + delta;
    } else {
      const auto longId = readZigzag();
      if (longId < std::numeric_limits<int16_t>::min() ||
          longId > std::numeric_limits<int16_t>::max()) {
        ok_ = false;
        return false;
      }
      id = static_cast<int32_t>(longId);
    }
    return ok_;
  }

  // Skips the value of a struct field of 'type'.
  void skipValue(uint8_t type, int depth) {
    if (depth > kMaxSkipDepth) {
      ok_ = false;
      return;
    }
    switch (type) {
      case kCompactTrue:
      case kCompactFalse:
        // The field header holds the value.
        break;
      case kCompactByte:
        skipBytes(1);
        break;
      case kCompactI16:
      case kCompactI32:
      case kCompactI64:
        readVarint();
        break;
      case kCompactDouble:
        skipBytes(8);
        break;
      case kCompactBinary:
        skipBytes(readVarint());
        break;
      case kCompactList:
      case kCompactSet: {
        const auto header = readByte();
        uint64_t numElements = header >> 4;
        if (numElements == 15) {
          numElements = readVarint();
        }
        const uint8_t elementType = header & 0x0f;
        // cuDF's page header parser (skip_struct_field() in page_hdr.cu)
        // takes no byte for a boolean element and does not follow a list,
        // set or map inside a list. A header with one of these is read
        // differently by the two parsers, so its chunk stays as it is.
        if (elementType == kCompactTrue || elementType == kCompactFalse ||
            elementType == kCompactList || elementType == kCompactSet ||
            elementType == kCompactMap || elementType == kCompactUuid) {
          ok_ = false;
          break;
        }
        for (uint64_t i = 0; i < numElements && ok_; ++i) {
          skipValue(elementType, depth + 1);
        }
        break;
      }
      case kCompactMap:
      case kCompactUuid:
        // Not skipped by cuDF's page header parser either: see above.
        ok_ = false;
        break;
      case kCompactStruct: {
        int32_t lastId{0};
        int32_t id{0};
        uint8_t fieldType{0};
        while (readFieldHeader(lastId, id, fieldType)) {
          skipValue(fieldType, depth + 1);
          lastId = id;
        }
        break;
      }
      default:
        ok_ = false;
        break;
    }
  }

 private:
  void skipBytes(uint64_t numBytes) {
    if (!ok_ || numBytes > static_cast<uint64_t>(end_ - cur_)) {
      ok_ = false;
      return;
    }
    cur_ += numBytes;
  }

  const uint8_t* cur_;
  const uint8_t* const end_;
  bool ok_{true};
};

// One top-level field of a page header, as it lies in the source bytes.
struct HeaderField {
  int32_t id{0};
  uint8_t type{0};
  // Id of the field before this one, which a short field header's delta
  // counts from.
  int32_t previousId{0};
  // Whether the field header spells the id out instead of a delta.
  bool longHeader{false};
  const uint8_t* header{nullptr};
  const uint8_t* value{nullptr};
  const uint8_t* end{nullptr};
};

// A parsed Parquet PageHeader.
struct PageHeader {
  // More top-level fields than any known writer emits (the struct has 8).
  static constexpr size_t kMaxFields = 16;

  std::array<HeaderField, kMaxFields> fields;
  size_t numFields{0};
  // Bytes of the header, stop byte included.
  uint32_t size{0};
  int32_t type{-1};
  int32_t uncompressedSize{-1};
  int32_t compressedSize{-1};
  // num_values of the data or dictionary page header, -1 when absent.
  int32_t numValues{-1};
  bool hasDataHeader{false};
  bool hasDictionaryHeader{false};
  // A header struct of another kind of page than the header's own (fields
  // 5 to 8). cuDF parses every such struct into the same page state, so the
  // page would not be read the way this class rewrites it.
  bool hasIndexHeader{false};
  bool hasDataHeaderV2{false};
};

// Reads num_values (field 1) of a DataPageHeader or DictionaryPageHeader
// struct and skips its other fields.
int32_t readNumValues(CompactReader& reader) {
  int32_t numValues{-1};
  int32_t lastId{0};
  int32_t id{0};
  uint8_t type{0};
  while (reader.readFieldHeader(lastId, id, type)) {
    if (id == 1 && type == kCompactI32) {
      numValues = reader.readInt32();
    } else {
      reader.skipValue(type, 1);
    }
    lastId = id;
  }
  return numValues;
}

// Parses the page header that starts at 'begin'. Returns false when the
// bytes up to 'end' hold no well-formed header with its three required
// fields, or when a known field has the wrong type or occurs twice.
bool parsePageHeader(
    const uint8_t* begin,
    const uint8_t* end,
    PageHeader& header) {
  CompactReader reader(begin, end);
  uint32_t seen{0};
  int32_t lastId{0};
  for (;;) {
    HeaderField field;
    field.header = reader.position();
    field.previousId = lastId;
    if (!reader.readFieldHeader(lastId, field.id, field.type)) {
      break;
    }
    field.value = reader.position();
    field.longHeader = (*field.header >> 4) == 0;
    if (field.id >= kFieldType && field.id <= kFieldDataPageHeaderV2) {
      const uint32_t bit = 1u << field.id;
      if ((seen & bit) != 0) {
        return false;
      }
      seen |= bit;
    }
    switch (field.id) {
      case kFieldType:
      case kFieldUncompressedSize:
      case kFieldCompressedSize:
      case kFieldCrc: {
        if (field.type != kCompactI32) {
          return false;
        }
        const auto value = reader.readInt32();
        if (field.id == kFieldType) {
          header.type = value;
        } else if (field.id == kFieldUncompressedSize) {
          header.uncompressedSize = value;
        } else if (field.id == kFieldCompressedSize) {
          header.compressedSize = value;
        }
        break;
      }
      case kFieldDataPageHeader:
      case kFieldDictionaryPageHeader:
        if (field.type != kCompactStruct) {
          return false;
        }
        header.numValues = readNumValues(reader);
        if (field.id == kFieldDataPageHeader) {
          header.hasDataHeader = true;
        } else {
          header.hasDictionaryHeader = true;
        }
        break;
      case kFieldIndexPageHeader:
      case kFieldDataPageHeaderV2:
        if (field.type != kCompactStruct) {
          return false;
        }
        reader.skipValue(field.type, 0);
        if (field.id == kFieldIndexPageHeader) {
          header.hasIndexHeader = true;
        } else {
          header.hasDataHeaderV2 = true;
        }
        break;
      default:
        reader.skipValue(field.type, 0);
        break;
    }
    if (!reader.ok()) {
      return false;
    }
    field.end = reader.position();
    if (header.numFields == PageHeader::kMaxFields) {
      return false;
    }
    header.fields[header.numFields++] = field;
    lastId = field.id;
  }
  if (!reader.ok()) {
    return false;
  }
  constexpr uint32_t kRequired = (1u << kFieldType) |
      (1u << kFieldUncompressedSize) | (1u << kFieldCompressedSize);
  if ((seen & kRequired) != kRequired) {
    return false;
  }
  header.size = static_cast<uint32_t>(reader.position() - begin);
  return true;
}

uint32_t zigzag32(int32_t value) {
  return (static_cast<uint32_t>(value) << 1) ^
      static_cast<uint32_t>(value >> 31);
}

size_t varintSize(uint32_t value) {
  size_t size{1};
  while (value >= 0x80) {
    value >>= 7;
    ++size;
  }
  return size;
}

uint8_t* writeVarint(uint8_t* out, uint32_t value) {
  while (value >= 0x80) {
    *out++ = static_cast<uint8_t>(value) | 0x80;
    value >>= 7;
  }
  *out++ = static_cast<uint8_t>(value);
  return out;
}

// Whether a field header of 'id' after a field of 'lastId' takes the short
// form: one byte with the id delta and the type.
bool shortFieldHeader(int32_t id, int32_t lastId) {
  return id > lastId && id - lastId <= 15;
}

// The crc field is dropped: it is the checksum of the compressed page bytes,
// which the rewritten page no longer holds. The field is optional and cuDF
// never reads it.
bool keepsField(const HeaderField& field) {
  return field.id != kFieldCrc;
}

// A kept field keeps its header bytes, unless the header holds an id delta
// and the field before it was dropped; then the delta is counted from the
// last kept field.
bool keepsFieldHeader(const HeaderField& field, int32_t lastWrittenId) {
  return field.longHeader || field.previousId == lastWrittenId;
}

// Bytes of the header rewriteHeader() writes for 'header'.
size_t rewrittenHeaderSize(const PageHeader& header) {
  // The stop byte.
  size_t size{1};
  int32_t lastWrittenId{0};
  for (size_t i = 0; i < header.numFields; ++i) {
    const auto& field = header.fields[i];
    if (!keepsField(field)) {
      continue;
    }
    if (keepsFieldHeader(field, lastWrittenId)) {
      size += field.value - field.header;
    } else if (shortFieldHeader(field.id, lastWrittenId)) {
      size += 1;
    } else {
      size += 1 + varintSize(zigzag32(field.id));
    }
    if (field.id == kFieldCompressedSize) {
      size += varintSize(zigzag32(header.uncompressedSize));
    } else {
      size += field.end - field.value;
    }
    lastWrittenId = field.id;
  }
  return size;
}

// Writes the header of the rewritten page: the source header with
// compressed_page_size set to uncompressed_page_size and without crc.
// Returns the bytes written, rewrittenHeaderSize(header).
size_t rewriteHeader(const PageHeader& header, uint8_t* out) {
  auto* cur = out;
  int32_t lastWrittenId{0};
  for (size_t i = 0; i < header.numFields; ++i) {
    const auto& field = header.fields[i];
    if (!keepsField(field)) {
      continue;
    }
    if (keepsFieldHeader(field, lastWrittenId)) {
      const size_t numBytes = field.value - field.header;
      std::memcpy(cur, field.header, numBytes);
      cur += numBytes;
    } else if (shortFieldHeader(field.id, lastWrittenId)) {
      *cur++ =
          static_cast<uint8_t>(((field.id - lastWrittenId) << 4) | field.type);
    } else {
      *cur++ = field.type;
      cur = writeVarint(cur, zigzag32(field.id));
    }
    if (field.id == kFieldCompressedSize) {
      cur = writeVarint(cur, zigzag32(header.uncompressedSize));
    } else {
      const size_t numBytes = field.end - field.value;
      std::memcpy(cur, field.value, numBytes);
      cur += numBytes;
    }
    lastWrittenId = field.id;
  }
  *cur++ = 0;
  return cur - out;
}

// Frees the calling thread's zstd context when the thread exits.
struct ZstdContext {
  ZSTD_DCtx* const context{ZSTD_createDCtx()};

  ~ZstdContext() {
    ZSTD_freeDCtx(context);
  }
};

Refusal decompressZstd(
    const uint8_t* source,
    size_t sourceSize,
    uint8_t* out,
    size_t outSize) {
  // A context holds the decoder's tables; reusing one per thread saves an
  // allocation per page.
  static thread_local ZstdContext threadContext;
  const auto written = threadContext.context != nullptr
      ? ZSTD_decompressDCtx(
            threadContext.context, out, outSize, source, sourceSize)
      : ZSTD_decompress(out, outSize, source, sourceSize);
  if (ZSTD_isError(written)) {
    return Refusal::kDecoderError;
  }
  return written == outSize ? Refusal::kNone : Refusal::kSizeMismatch;
}

#if VELOX_CUDF_TRANSCODE_SNAPPY
Refusal decompressSnappy(
    const uint8_t* source,
    size_t sourceSize,
    uint8_t* out,
    size_t outSize) {
  const auto* input = reinterpret_cast<const char*>(source);
  size_t length{0};
  if (!snappy::GetUncompressedLength(input, sourceSize, &length)) {
    return Refusal::kDecoderError;
  }
  if (length != outSize) {
    return Refusal::kSizeMismatch;
  }
  return snappy::RawUncompress(input, sourceSize, reinterpret_cast<char*>(out))
      ? Refusal::kNone
      : Refusal::kDecoderError;
}
#endif

#if VELOX_CUDF_TRANSCODE_GZIP
Refusal decompressGzip(
    const uint8_t* source,
    size_t sourceSize,
    uint8_t* out,
    size_t outSize) {
  z_stream stream;
  std::memset(&stream, 0, sizeof(stream));
  // 15 window bits, + 32 to accept a zlib or a gzip wrapper.
  if (inflateInit2(&stream, 15 + 32) != Z_OK) {
    return Refusal::kDecoderError;
  }
  // inflate() needs room to make progress even when nothing is expected.
  uint8_t none{0};
  stream.next_in = const_cast<Bytef*>(source);
  stream.avail_in = static_cast<uInt>(sourceSize);
  stream.next_out = outSize == 0 ? &none : out;
  stream.avail_out = outSize == 0 ? 1 : static_cast<uInt>(outSize);
  int status = inflate(&stream, Z_FINISH);
  // A gzip page may hold several members, one after the other.
  while (status == Z_STREAM_END && stream.avail_in > 0) {
    if (inflateReset(&stream) != Z_OK) {
      status = Z_DATA_ERROR;
      break;
    }
    status = inflate(&stream, Z_FINISH);
  }
  const size_t written =
      outSize == 0 ? 1 - stream.avail_out : outSize - stream.avail_out;
  inflateEnd(&stream);
  if (status != Z_STREAM_END) {
    return Refusal::kDecoderError;
  }
  return written == outSize ? Refusal::kNone : Refusal::kSizeMismatch;
}
#endif

#if VELOX_CUDF_TRANSCODE_LZ4
Refusal decompressLz4Raw(
    const uint8_t* source,
    size_t sourceSize,
    uint8_t* out,
    size_t outSize) {
  const auto written = LZ4_decompress_safe(
      reinterpret_cast<const char*>(source),
      reinterpret_cast<char*>(out),
      static_cast<int>(sourceSize),
      static_cast<int>(outSize));
  if (written < 0) {
    return Refusal::kDecoderError;
  }
  return static_cast<size_t>(written) == outSize ? Refusal::kNone
                                                 : Refusal::kSizeMismatch;
}
#endif

// Decompresses one page body of 'codec' into exactly 'outSize' bytes.
Refusal decompressPage(
    Codec codec,
    const uint8_t* source,
    size_t sourceSize,
    uint8_t* out,
    size_t outSize) {
  switch (codec) {
    case Codec::kZstd:
      return decompressZstd(source, sourceSize, out, outSize);
#if VELOX_CUDF_TRANSCODE_SNAPPY
    case Codec::kSnappy:
      return decompressSnappy(source, sourceSize, out, outSize);
#endif
#if VELOX_CUDF_TRANSCODE_GZIP
    case Codec::kGzip:
      return decompressGzip(source, sourceSize, out, outSize);
#endif
#if VELOX_CUDF_TRANSCODE_LZ4
    case Codec::kLz4Raw:
      return decompressLz4Raw(source, sourceSize, out, outSize);
#endif
    default:
      return Refusal::kUnsupportedCodec;
  }
}

Layout refuse(Refusal refusal) {
  Layout layout;
  layout.refusal = refusal;
  return layout;
}

// Walks the pages of a chunk. 'rewritten' says that the chunk is the output
// of transcode() and not its input.
Layout walkPages(
    const uint8_t* chunk,
    size_t size,
    int64_t numValues,
    bool rewritten) {
  if (chunk == nullptr || size == 0) {
    return refuse(Refusal::kEmptyChunk);
  }
  Layout layout;
  uint64_t sourceOffset{0};
  uint64_t offset{0};
  int64_t numDataValues{0};
  size_t numDataPages{0};
  while (sourceOffset < size) {
    PageHeader header;
    if (!parsePageHeader(chunk + sourceOffset, chunk + size, header)) {
      return refuse(Refusal::kMalformedHeader);
    }
    const bool dictionary = header.type == kPageTypeDictionary;
    switch (header.type) {
      case kPageTypeData:
        if (!header.hasDataHeader || header.hasDictionaryHeader ||
            header.hasIndexHeader || header.hasDataHeaderV2 ||
            header.numValues < 0) {
          return refuse(Refusal::kMalformedHeader);
        }
        break;
      case kPageTypeDictionary:
        if (!header.hasDictionaryHeader || header.hasDataHeader ||
            header.hasIndexHeader || header.hasDataHeaderV2) {
          return refuse(Refusal::kMalformedHeader);
        }
        break;
      case kPageTypeIndex:
        return refuse(Refusal::kIndexPage);
      case kPageTypeDataV2:
        return refuse(Refusal::kDataPageV2);
      default:
        return refuse(Refusal::kUnknownPageType);
    }
    if (header.compressedSize < 0 || header.uncompressedSize < 0) {
      return refuse(Refusal::kMalformedHeader);
    }
    const uint64_t remaining = size - sourceOffset - header.size;
    if (static_cast<uint64_t>(header.compressedSize) > remaining) {
      return refuse(Refusal::kSizeMismatch);
    }
    if (dictionary) {
      if (!layout.pages.empty()) {
        return refuse(Refusal::kMisplacedDictionary);
      }
    } else {
      // cuDF takes a data page without bytes for an invalid header.
      if (header.compressedSize == 0 || header.uncompressedSize == 0) {
        return refuse(Refusal::kEmptyDataPage);
      }
      numDataValues += header.numValues;
      ++numDataPages;
    }
    // A rewritten page holds its body as it is. A compressed page with a body
    // must have bytes to decompress it from.
    const bool sizesDisagree = rewritten
        ? header.compressedSize != header.uncompressedSize
        : header.compressedSize == 0 && header.uncompressedSize != 0;
    if (sizesDisagree) {
      return refuse(Refusal::kSizeMismatch);
    }

    Page page;
    page.dictionary = dictionary;
    page.numValues = header.numValues < 0 ? 0 : header.numValues;
    page.sourceOffset = sourceOffset;
    page.sourceHeaderSize = header.size;
    page.sourceBodySize = static_cast<uint32_t>(header.compressedSize);
    page.offset = offset;
    page.headerSize = rewritten
        ? header.size
        : static_cast<uint32_t>(rewrittenHeaderSize(header));
    page.bodySize = static_cast<uint32_t>(header.uncompressedSize);
    layout.pages.push_back(page);

    sourceOffset += page.sourceSize();
    offset += page.size();
  }
  if (numDataPages == 0) {
    return refuse(Refusal::kEmptyChunk);
  }
  if (numDataValues != numValues) {
    return refuse(Refusal::kValueCountMismatch);
  }
  if (offset > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    return refuse(Refusal::kTooLarge);
  }
  layout.size = offset;
  return layout;
}

} // namespace

// static
bool ParquetChunkTranscoder::readEncodings(
    const uint8_t* header,
    const Page& page,
    Encodings& encodings) noexcept {
  PageHeader parsed;
  if (!header || page.dictionary ||
      !parsePageHeader(header, header + page.headerSize, parsed) ||
      parsed.size != page.headerSize || parsed.type != kPageTypeData ||
      parsed.numValues != page.numValues ||
      parsed.compressedSize != static_cast<int64_t>(page.bodySize) ||
      parsed.uncompressedSize != parsed.compressedSize) {
    return false;
  }
  for (size_t i = 0; i < parsed.numFields; ++i) {
    const auto& field = parsed.fields[i];
    if (field.id != kFieldDataPageHeader) {
      continue;
    }
    CompactReader reader(field.value, field.end);
    // num_values, encoding, definition_level_encoding, repetition_level_encoding.
    std::array<int32_t, 4> fields{-1, -1, -1, -1};
    int32_t lastId{0};
    int32_t id{0};
    uint8_t type{0};
    while (reader.readFieldHeader(lastId, id, type)) {
      if (id >= 1 && id <= 4) {
        auto& value = fields[static_cast<size_t>(id - 1)];
        if (type != kCompactI32 || value != -1) {
          return false;
        }
        value = reader.readInt32();
        if (value < 0) {
          return false;
        }
      } else {
        reader.skipValue(type, 1);
      }
      lastId = id;
    }
    if (!reader.ok() || reader.position() != field.end ||
        fields[0] != page.numValues || fields[1] < 0 || fields[2] < 0 ||
        fields[3] < 0) {
      return false;
    }
    encodings = {fields[1], fields[2], fields[3]};
    return true;
  }
  return false;
}

// static
std::string_view ParquetChunkTranscoder::refusalName(Refusal refusal) {
  switch (refusal) {
    case Refusal::kNone:
      return "None";
    case Refusal::kUncompressed:
      return "Uncompressed";
    case Refusal::kUnsupportedCodec:
      return "UnsupportedCodec";
    case Refusal::kEmptyChunk:
      return "EmptyChunk";
    case Refusal::kDataPageV2:
      return "DataPageV2";
    case Refusal::kIndexPage:
      return "IndexPage";
    case Refusal::kUnknownPageType:
      return "UnknownPageType";
    case Refusal::kMalformedHeader:
      return "MalformedHeader";
    case Refusal::kSizeMismatch:
      return "SizeMismatch";
    case Refusal::kValueCountMismatch:
      return "ValueCountMismatch";
    case Refusal::kEmptyDataPage:
      return "EmptyDataPage";
    case Refusal::kMisplacedDictionary:
      return "MisplacedDictionary";
    case Refusal::kTooLarge:
      return "TooLarge";
    case Refusal::kDecoderError:
      return "DecoderError";
    case Refusal::kMetadataMismatch:
      return "MetadataMismatch";
    case Refusal::kNoCacheSpace:
      return "NoCacheSpace";
  }
  return "Unknown";
}

// static
bool ParquetChunkTranscoder::isSupported(Codec codec) {
  switch (codec) {
    case Codec::kZstd:
      return true;
    case Codec::kSnappy:
      return VELOX_CUDF_TRANSCODE_SNAPPY != 0;
    case Codec::kGzip:
      return VELOX_CUDF_TRANSCODE_GZIP != 0;
    case Codec::kLz4Raw:
      return VELOX_CUDF_TRANSCODE_LZ4 != 0;
    default:
      return false;
  }
}

// static
ParquetChunkTranscoder::Layout ParquetChunkTranscoder::plan(
    const uint8_t* chunk,
    size_t size,
    Codec codec,
    int64_t numValues) {
  if (codec == Codec::kUncompressed) {
    return refuse(Refusal::kUncompressed);
  }
  if (!isSupported(codec)) {
    return refuse(Refusal::kUnsupportedCodec);
  }
  return walkPages(chunk, size, numValues, /*rewritten=*/false);
}

// static
ParquetChunkTranscoder::Refusal ParquetChunkTranscoder::transcode(
    const uint8_t* chunk,
    size_t size,
    Codec codec,
    const Layout& layout,
    uint8_t* out) {
  if (!layout.ok()) {
    return layout.refusal;
  }
  if (!isSupported(codec)) {
    return Refusal::kUnsupportedCodec;
  }
  for (const auto& page : layout.pages) {
    // A layout of other bytes must not make this read or write out of
    // bounds.
    if (page.sourceOffset > size ||
        page.sourceSize() > size - page.sourceOffset ||
        page.offset > layout.size || page.size() > layout.size - page.offset) {
      return Refusal::kSizeMismatch;
    }
    const auto* source = chunk + page.sourceOffset;
    PageHeader header;
    if (!parsePageHeader(source, source + page.sourceHeaderSize, header) ||
        header.size != page.sourceHeaderSize) {
      return Refusal::kMalformedHeader;
    }
    if (static_cast<uint32_t>(header.compressedSize) != page.sourceBodySize ||
        static_cast<uint32_t>(header.uncompressedSize) != page.bodySize ||
        rewrittenHeaderSize(header) != page.headerSize) {
      return Refusal::kSizeMismatch;
    }
    auto* target = out + page.offset;
    rewriteHeader(header, target);
    if (page.bodySize == 0 && page.sourceBodySize == 0) {
      continue;
    }
    const auto refusal = decompressPage(
        codec,
        source + page.sourceHeaderSize,
        page.sourceBodySize,
        target + page.headerSize,
        page.bodySize);
    if (refusal != Refusal::kNone) {
      return refusal;
    }
  }
  return Refusal::kNone;
}

// static
ParquetChunkTranscoder::Layout ParquetChunkTranscoder::describe(
    const uint8_t* chunk,
    size_t size,
    int64_t numValues) {
  return walkPages(chunk, size, numValues, /*rewritten=*/true);
}

} // namespace facebook::velox::cudf_velox::connector::hive
