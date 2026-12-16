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

#include "velox/experimental/cudf/connectors/hive/ParquetByteArrayChunkWalker.h"

#include "velox/common/base/XxHashInline.h"

#include <algorithm>
#include <bit>
#include <cstring>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {

// Values of the Parquet PageType enum.
constexpr int32_t kDataPage = 0;
constexpr int32_t kIndexPage = 1;
constexpr int32_t kDictionaryPage = 2;
constexpr int32_t kDataPageV2 = 3;

// Values of the Parquet Encoding enum.
constexpr int32_t kPlain = 0;
constexpr int32_t kPlainDictionary = 2;
constexpr int32_t kRle = 3;
constexpr int32_t kRleDictionary = 8;

// Field types of the Thrift compact protocol.
constexpr uint8_t kThriftTrue = 1;
constexpr uint8_t kThriftFalse = 2;
constexpr uint8_t kThriftByte = 3;
constexpr uint8_t kThriftI16 = 4;
constexpr uint8_t kThriftI32 = 5;
constexpr uint8_t kThriftI64 = 6;
constexpr uint8_t kThriftDouble = 7;
constexpr uint8_t kThriftBinary = 8;
constexpr uint8_t kThriftList = 9;
constexpr uint8_t kThriftSet = 10;
constexpr uint8_t kThriftMap = 11;
constexpr uint8_t kThriftStruct = 12;
constexpr uint8_t kThriftUuid = 13;

// Structs, lists, sets and maps nested deeper than this are not walked: a
// page header nests two structs. The skipper recurses once per level, so the
// bound is also the bound of its stack.
constexpr int kMaxThriftDepth = 8;

// Reads an unsigned LEB128 integer at 'cur' and moves 'cur' behind it.
// Returns false when the bytes end early or the integer is longer than 64
// bits.
bool readVarint(const uint8_t*& cur, const uint8_t* end, uint64_t& value) {
  value = 0;
  for (int shift = 0; shift < 64; shift += 7) {
    if (cur == end) {
      return false;
    }
    const uint8_t byte = *cur++;
    value |= static_cast<uint64_t>(byte & 0x7f) << shift;
    if ((byte & 0x80) == 0) {
      return true;
    }
  }
  return false;
}

// Reads Thrift compact protocol values from a byte range. Every method
// returns false when the bytes end early or do not follow the protocol; the
// reader must not be used afterwards.
class ThriftCompactReader {
 public:
  ThriftCompactReader(const uint8_t* begin, const uint8_t* end)
      : cur_(begin), end_(end) {}

  const uint8_t* position() const {
    return cur_;
  }

  bool readI32(int32_t& value) {
    uint64_t raw;
    if (!readVarint(cur_, end_, raw)) {
      return false;
    }
    const auto decoded =
        static_cast<int64_t>(raw >> 1) ^ -static_cast<int64_t>(raw & 1);
    if (decoded < INT32_MIN || decoded > INT32_MAX) {
      return false;
    }
    value = static_cast<int32_t>(decoded);
    return true;
  }

  // Reads the header of the next field of a struct. 'type' is 0 at the end
  // of the struct. 'id' holds the id of the previous field of the struct on
  // entry (0 before the first) and the id of this field on return.
  bool readFieldHeader(int32_t& id, uint8_t& type) {
    if (cur_ == end_) {
      return false;
    }
    const uint8_t byte = *cur_++;
    type = byte & 0x0f;
    if (byte == 0) {
      return true;
    }
    const int32_t delta = byte >> 4;
    if (delta != 0) {
      id += delta;
      return true;
    }
    return readI32(id);
  }

  // Skips a struct field of type 'type'.
  bool skipField(uint8_t type, int depth) {
    // The value of a boolean field is its type.
    if (type == kThriftTrue || type == kThriftFalse) {
      return true;
    }
    return skipValue(type, depth);
  }

 private:
  bool skipBytes(uint64_t numBytes) {
    if (numBytes > static_cast<uint64_t>(end_ - cur_)) {
      return false;
    }
    cur_ += numBytes;
    return true;
  }

  // Skips a value of type 'type' as a list, set or map holds it.
  bool skipValue(uint8_t type, int depth) {
    uint64_t raw;
    switch (type) {
      case kThriftTrue:
      case kThriftFalse:
      case kThriftByte:
        return skipBytes(1);
      case kThriftI16:
      case kThriftI32:
      case kThriftI64:
        return readVarint(cur_, end_, raw);
      case kThriftDouble:
        return skipBytes(8);
      case kThriftBinary:
        return readVarint(cur_, end_, raw) && skipBytes(raw);
      case kThriftUuid:
        return skipBytes(16);
      case kThriftList:
      case kThriftSet: {
        if (depth >= kMaxThriftDepth || cur_ == end_) {
          return false;
        }
        const uint8_t header = *cur_++;
        uint64_t numElements = header >> 4;
        if (numElements == 15 && !readVarint(cur_, end_, numElements)) {
          return false;
        }
        return skipValues(header & 0x0f, numElements, depth + 1);
      }
      case kThriftMap: {
        if (depth >= kMaxThriftDepth) {
          return false;
        }
        uint64_t numEntries;
        if (!readVarint(cur_, end_, numEntries)) {
          return false;
        }
        if (numEntries == 0) {
          return true;
        }
        if (cur_ == end_) {
          return false;
        }
        const uint8_t types = *cur_++;
        // Every entry takes two bytes or more.
        if (numEntries > static_cast<uint64_t>(end_ - cur_) / 2) {
          return false;
        }
        for (uint64_t i = 0; i < numEntries; ++i) {
          if (!skipValue(types >> 4, depth + 1) ||
              !skipValue(types & 0x0f, depth + 1)) {
            return false;
          }
        }
        return true;
      }
      case kThriftStruct:
        return skipStruct(depth + 1);
      default:
        return false;
    }
  }

  bool skipValues(uint8_t type, uint64_t numElements, int depth) {
    // Every element takes a byte or more, which bounds the loop.
    if (numElements > static_cast<uint64_t>(end_ - cur_)) {
      return false;
    }
    for (uint64_t i = 0; i < numElements; ++i) {
      if (!skipValue(type, depth)) {
        return false;
      }
    }
    return true;
  }

  bool skipStruct(int depth) {
    if (depth > kMaxThriftDepth) {
      return false;
    }
    int32_t id{0};
    for (;;) {
      uint8_t type;
      if (!readFieldHeader(id, type)) {
        return false;
      }
      if (type == 0) {
        return true;
      }
      if (!skipField(type, depth)) {
        return false;
      }
    }
  }

  const uint8_t* cur_;
  const uint8_t* const end_;
};

// The fields of a Parquet page header that the walk needs.
struct PageHeader {
  int32_t type{-1};
  int32_t uncompressedSize{-1};
  int32_t compressedSize{-1};
  // DataPageHeader.
  bool hasDataHeader{false};
  int32_t numValues{-1};
  int32_t encoding{-1};
  int32_t definitionLevelEncoding{-1};
  // DictionaryPageHeader.
  bool hasDictionaryHeader{false};
  int32_t dictionaryNumValues{-1};
  int32_t dictionaryEncoding{-1};
  // Bytes of the header.
  size_t size{0};
};

// Reads the fields 'first' to 'first' + 'numFields' - 1 of a struct, all of
// type i32, into 'fields' and skips every other field. A field that occurs
// twice or has another type fails.
bool readI32Fields(
    ThriftCompactReader& reader,
    int32_t first,
    int32_t numFields,
    int32_t* fields,
    bool* seen) {
  int32_t id{0};
  for (;;) {
    uint8_t type;
    if (!reader.readFieldHeader(id, type)) {
      return false;
    }
    if (type == 0) {
      return true;
    }
    if (id >= first && id < first + numFields) {
      const auto index = id - first;
      if (type != kThriftI32 || seen[index] ||
          !reader.readI32(fields[index])) {
        return false;
      }
      seen[index] = true;
    } else if (!reader.skipField(type, 1)) {
      return false;
    }
  }
}

// Parses the page header at 'begin'. Returns false when it does not parse
// or lacks what its page type needs.
bool parsePageHeader(
    const uint8_t* begin,
    const uint8_t* end,
    PageHeader& header) {
  ThriftCompactReader reader(begin, end);
  bool seenSize[3] = {false, false, false};
  int32_t sizes[3] = {-1, -1, -1};
  int32_t id{0};
  for (;;) {
    uint8_t type;
    if (!reader.readFieldHeader(id, type)) {
      return false;
    }
    if (type == 0) {
      break;
    }
    if (id >= 1 && id <= 3) {
      // type, uncompressed_page_size, compressed_page_size.
      if (type != kThriftI32 || seenSize[id - 1] ||
          !reader.readI32(sizes[id - 1])) {
        return false;
      }
      seenSize[id - 1] = true;
    } else if (id == 5 && type == kThriftStruct) {
      // DataPageHeader: num_values, encoding, definition_level_encoding,
      // repetition_level_encoding.
      if (header.hasDataHeader) {
        return false;
      }
      bool seen[4] = {false, false, false, false};
      int32_t fields[4] = {-1, -1, -1, -1};
      if (!readI32Fields(reader, 1, 4, fields, seen) || !seen[0] ||
          !seen[1] || !seen[2]) {
        return false;
      }
      header.hasDataHeader = true;
      header.numValues = fields[0];
      header.encoding = fields[1];
      header.definitionLevelEncoding = fields[2];
    } else if (id == 7 && type == kThriftStruct) {
      // DictionaryPageHeader: num_values, encoding.
      if (header.hasDictionaryHeader) {
        return false;
      }
      bool seen[2] = {false, false};
      int32_t fields[2] = {-1, -1};
      if (!readI32Fields(reader, 1, 2, fields, seen) || !seen[0] ||
          !seen[1]) {
        return false;
      }
      header.hasDictionaryHeader = true;
      header.dictionaryNumValues = fields[0];
      header.dictionaryEncoding = fields[1];
    } else if (!reader.skipField(type, 0)) {
      return false;
    }
  }
  if (!seenSize[0] || !seenSize[1] || !seenSize[2]) {
    return false;
  }
  header.type = sizes[0];
  header.uncompressedSize = sizes[1];
  header.compressedSize = sizes[2];
  header.size = static_cast<size_t>(reader.position() - begin);
  return header.uncompressedSize >= 0 && header.compressedSize >= 0;
}

uint32_t loadLittleEndian32(const uint8_t* bytes) {
  uint32_t value;
  std::memcpy(&value, bytes, sizeof(value));
  return value;
}

// Hashes 'numValues' PLAIN BYTE_ARRAY values, each a 4-byte length and its
// bytes, and appends the hashes to 'hashes'. Returns false unless the values
// fill [cur, end) exactly.
bool hashPlainValues(
    const uint8_t* cur,
    const uint8_t* end,
    int64_t numValues,
    std::vector<uint64_t>& hashes) {
  for (int64_t i = 0; i < numValues; ++i) {
    if (end - cur < 4) {
      return false;
    }
    const auto length = loadLittleEndian32(cur);
    cur += 4;
    if (length > static_cast<size_t>(end - cur)) {
      return false;
    }
    hashes.push_back(XXH64(cur, length, 0));
    cur += length;
  }
  return cur == end;
}

// Decodes 'numLevels' definition levels of a column whose largest level is 1
// from the RLE and bit-packed hybrid runs in [cur, end) and counts those
// that are 1 in 'numDefined'. Returns false unless the runs are well formed,
// hold 'numLevels' levels and fill the range.
bool countDefinedLevels(
    const uint8_t* cur,
    const uint8_t* end,
    int64_t numLevels,
    int64_t& numDefined) {
  numDefined = 0;
  int64_t remaining = numLevels;
  while (remaining > 0) {
    uint64_t runHeader;
    if (!readVarint(cur, end, runHeader)) {
      return false;
    }
    const uint64_t count = runHeader >> 1;
    if (count == 0) {
      return false;
    }
    if ((runHeader & 1) != 0) {
      // 'count' groups of eight levels of one bit each, the first level in
      // the lowest bit. The last group of a page is padded.
      if (count > static_cast<uint64_t>(end - cur)) {
        return false;
      }
      const auto numRunLevels = static_cast<int64_t>(
          std::min<uint64_t>(count * 8, static_cast<uint64_t>(remaining)));
      const int64_t numWholeBytes = numRunLevels / 8;
      for (int64_t i = 0; i < numWholeBytes; ++i) {
        numDefined += std::popcount(cur[i]);
      }
      if (const auto numTailLevels = numRunLevels % 8; numTailLevels != 0) {
        const auto mask = static_cast<uint8_t>((1U << numTailLevels) - 1);
        numDefined +=
            std::popcount(static_cast<uint8_t>(cur[numWholeBytes] & mask));
      }
      remaining -= numRunLevels;
      cur += count;
    } else {
      // 'count' repeats of one level, stored in one byte.
      if (cur == end) {
        return false;
      }
      const uint8_t level = *cur++;
      if (level > 1) {
        return false;
      }
      const auto numRunLevels = static_cast<int64_t>(
          std::min<uint64_t>(count, static_cast<uint64_t>(remaining)));
      if (level == 1) {
        numDefined += numRunLevels;
      }
      remaining -= numRunLevels;
    }
  }
  return cur == end;
}

} // namespace

ParquetByteArrayChunkWalker::Result ParquetByteArrayChunkWalker::walk(
    const uint8_t* chunk,
    size_t size,
    int64_t numValues,
    int32_t maxDefinitionLevel,
    std::vector<uint64_t>& hashes) {
  Result result;
  const auto refuse = [&](KeySketchRefusal refusal) {
    result.refusal = refusal;
    return result;
  };
  hashes.clear();
  if (maxDefinitionLevel < 0 || maxDefinitionLevel > 1) {
    return refuse(KeySketchRefusal::kNestedColumn);
  }
  if (numValues < 0) {
    return refuse(KeySketchRefusal::kValueCountMismatch);
  }
  // A PLAIN value takes four bytes or more, which bounds the reservation for
  // a chunk whose metadata overstates its values.
  hashes.reserve(
      static_cast<size_t>(
          std::min<uint64_t>(static_cast<uint64_t>(numValues), size / 4)));

  const uint8_t* cur = chunk;
  const uint8_t* const end = chunk + size;
  int64_t numPageValues{0};
  bool firstPage{true};
  while (cur < end) {
    PageHeader header;
    if (!parsePageHeader(cur, end, header)) {
      return refuse(KeySketchRefusal::kMalformedHeader);
    }
    cur += header.size;
    switch (header.type) {
      case kDataPage:
        if (!header.hasDataHeader || header.numValues < 0) {
          return refuse(KeySketchRefusal::kMalformedHeader);
        }
        break;
      case kDictionaryPage:
        if (!header.hasDictionaryHeader || header.dictionaryNumValues < 0) {
          return refuse(KeySketchRefusal::kMalformedHeader);
        }
        break;
      case kDataPageV2:
        return refuse(KeySketchRefusal::kDataPageV2);
      case kIndexPage:
        return refuse(KeySketchRefusal::kIndexPage);
      default:
        return refuse(KeySketchRefusal::kUnknownPageType);
    }
    if (header.compressedSize != header.uncompressedSize) {
      return refuse(KeySketchRefusal::kCompressedPage);
    }
    if (static_cast<size_t>(header.uncompressedSize) >
        static_cast<size_t>(end - cur)) {
      return refuse(KeySketchRefusal::kSizeMismatch);
    }
    const uint8_t* const pageEnd = cur + header.uncompressedSize;

    if (header.type == kDictionaryPage) {
      if (!firstPage) {
        return refuse(KeySketchRefusal::kMisplacedDictionary);
      }
      if (header.dictionaryEncoding != kPlain &&
          header.dictionaryEncoding != kPlainDictionary) {
        return refuse(KeySketchRefusal::kUnsupportedEncoding);
      }
      if (!hashPlainValues(cur, pageEnd, header.dictionaryNumValues, hashes)) {
        return refuse(KeySketchRefusal::kSizeMismatch);
      }
      result.hasDictionary = true;
    } else {
      int64_t numDefined = header.numValues;
      const uint8_t* values = cur;
      if (maxDefinitionLevel == 1) {
        // The levels of a V1 page: a 4-byte length, then the runs.
        if (header.definitionLevelEncoding != kRle) {
          return refuse(KeySketchRefusal::kUnsupportedLevelEncoding);
        }
        if (pageEnd - cur < 4) {
          return refuse(KeySketchRefusal::kMalformedLevels);
        }
        const auto numLevelBytes = loadLittleEndian32(cur);
        if (numLevelBytes > static_cast<size_t>(pageEnd - cur - 4)) {
          return refuse(KeySketchRefusal::kMalformedLevels);
        }
        values = cur + 4 + numLevelBytes;
        if (!countDefinedLevels(
                cur + 4, values, header.numValues, numDefined)) {
          return refuse(KeySketchRefusal::kMalformedLevels);
        }
      }
      switch (header.encoding) {
        case kPlain:
          if (!hashPlainValues(values, pageEnd, numDefined, hashes)) {
            return refuse(KeySketchRefusal::kSizeMismatch);
          }
          break;
        case kPlainDictionary:
        case kRleDictionary:
          // Every index names an entry of the dictionary page, whose values
          // are all hashed, so the indexes are not decoded: only the byte
          // that gives their width is checked.
          if (!result.hasDictionary) {
            return refuse(KeySketchRefusal::kMissingDictionary);
          }
          if (numDefined > 0 && (values == pageEnd || *values > 32)) {
            return refuse(KeySketchRefusal::kSizeMismatch);
          }
          break;
        default:
          return refuse(KeySketchRefusal::kUnsupportedEncoding);
      }
      numPageValues += header.numValues;
      result.numValues += numDefined;
      result.numNulls += header.numValues - numDefined;
      ++result.numDataPages;
    }
    cur = pageEnd;
    firstPage = false;
  }
  if (numPageValues != numValues) {
    return refuse(KeySketchRefusal::kValueCountMismatch);
  }
  return result;
}

} // namespace facebook::velox::cudf_velox::connector::hive
