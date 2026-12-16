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

#include "velox/experimental/cudf/tests/ParquetPageBuilder.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

/// Builds the pages of Parquet column chunks of BYTE_ARRAY values for the
/// tests of the key sketches: V1 data pages with PLAIN values or dictionary
/// indexes, with and without definition levels, and dictionary pages.
namespace facebook::velox::cudf_velox::connector::hive::test {

inline constexpr int32_t kEncodingPlain = 0;
inline constexpr int32_t kEncodingPlainDictionary = 2;
inline constexpr int32_t kEncodingRle = 3;
inline constexpr int32_t kEncodingBitPacked = 4;
inline constexpr int32_t kEncodingDeltaByteArray = 7;
inline constexpr int32_t kEncodingRleDictionary = 8;

inline void appendLittleEndian32(std::string& out, uint32_t value) {
  for (int shift = 0; shift < 32; shift += 8) {
    out.push_back(static_cast<char>((value >> shift) & 0xff));
  }
}

inline void appendVarint(std::string& out, uint64_t value) {
  while (value >= 0x80) {
    out.push_back(static_cast<char>((value & 0x7f) | 0x80));
    value >>= 7;
  }
  out.push_back(static_cast<char>(value));
}

/// Returns 'values' in the PLAIN encoding of BYTE_ARRAY: a 4-byte length and
/// the bytes of each.
inline std::string plainValues(const std::vector<std::string>& values) {
  std::string out;
  for (const auto& value : values) {
    appendLittleEndian32(out, static_cast<uint32_t>(value.size()));
    out += value;
  }
  return out;
}

/// Returns the definition levels of a V1 data page of an optional top-level
/// column, 'defined[i]' saying whether row i has a value: the 4-byte length
/// and the runs. 'bitPacked' writes groups of eight levels, the last one
/// padded; otherwise one RLE run per stretch of equal levels.
inline std::string
definitionLevels(const std::vector<bool>& defined, bool bitPacked) {
  std::string runs;
  if (bitPacked) {
    const auto numGroups = (defined.size() + 7) / 8;
    appendVarint(runs, (numGroups << 1) | 1);
    for (size_t group = 0; group < numGroups; ++group) {
      uint8_t byte = 0;
      for (size_t bit = 0; bit < 8; ++bit) {
        const auto row = group * 8 + bit;
        if (row < defined.size() && defined[row]) {
          byte |= static_cast<uint8_t>(1U << bit);
        }
      }
      runs.push_back(static_cast<char>(byte));
    }
  } else {
    size_t row = 0;
    while (row < defined.size()) {
      size_t end = row;
      while (end < defined.size() && defined[end] == defined[row]) {
        ++end;
      }
      appendVarint(runs, (end - row) << 1);
      runs.push_back(defined[row] ? 1 : 0);
      row = end;
    }
  }
  std::string out;
  appendLittleEndian32(out, static_cast<uint32_t>(runs.size()));
  return out + runs;
}

/// Returns 'indexes' as the body of a dictionary-encoded data page: the bit
/// width and one bit-packed run.
inline std::string
dictionaryIndexes(const std::vector<uint32_t>& indexes, uint8_t bitWidth) {
  std::string out;
  out.push_back(static_cast<char>(bitWidth));
  const auto numGroups = (indexes.size() + 7) / 8;
  appendVarint(out, (numGroups << 1) | 1);
  uint64_t buffer = 0;
  int numBits = 0;
  for (size_t i = 0; i < numGroups * 8; ++i) {
    const uint64_t index = i < indexes.size() ? indexes[i] : 0;
    buffer |= index << numBits;
    numBits += bitWidth;
    while (numBits >= 8) {
      out.push_back(static_cast<char>(buffer & 0xff));
      buffer >>= 8;
      numBits -= 8;
    }
  }
  if (numBits > 0) {
    out.push_back(static_cast<char>(buffer & 0xff));
  }
  return out;
}

/// One page of a test chunk of BYTE_ARRAY values.
struct ByteArrayPage {
  int32_t type{kDataPage};
  /// The uncompressed body.
  std::string body;
  /// Values of a data page, NULLs included; entries of a dictionary page.
  int32_t numValues{0};
  int32_t encoding{kEncodingPlain};
  int32_t definitionLevelEncoding{kEncodingRle};
};

inline ByteArrayPage plainPage(
    const std::vector<std::string>& values,
    const std::string& levels = {},
    int32_t numRows = -1) {
  return ByteArrayPage{
      .type = kDataPage,
      .body = levels + plainValues(values),
      .numValues =
          numRows >= 0 ? numRows : static_cast<int32_t>(values.size()),
      .encoding = kEncodingPlain,
      .definitionLevelEncoding = kEncodingRle};
}

inline ByteArrayPage dictionaryPage(const std::vector<std::string>& values) {
  return ByteArrayPage{
      .type = kDictionaryPage,
      .body = plainValues(values),
      .numValues = static_cast<int32_t>(values.size()),
      .encoding = kEncodingPlainDictionary,
      .definitionLevelEncoding = kEncodingRle};
}

inline ByteArrayPage indexPage(
    const std::vector<uint32_t>& indexes,
    uint8_t bitWidth,
    const std::string& levels = {},
    int32_t numRows = -1) {
  return ByteArrayPage{
      .type = kDataPage,
      .body = levels + dictionaryIndexes(indexes, bitWidth),
      .numValues =
          numRows >= 0 ? numRows : static_cast<int32_t>(indexes.size()),
      .encoding = kEncodingRleDictionary,
      .definitionLevelEncoding = kEncodingRle};
}

/// Returns the header of 'page' for a body of 'compressedSize' bytes.
inline std::string
byteArrayPageHeader(const ByteArrayPage& page, int32_t compressedSize) {
  CompactStruct header;
  header.i32(1, page.type)
      .i32(2, static_cast<int32_t>(page.body.size()))
      .i32(3, compressedSize);
  switch (page.type) {
    case kDataPage:
      header.begin(5)
          .i32(1, page.numValues)
          .i32(2, page.encoding)
          .i32(3, page.definitionLevelEncoding)
          .i32(4, kEncodingRle)
          .end();
      break;
    case kIndexPage:
      header.begin(6).end();
      break;
    case kDictionaryPage:
      header.begin(7)
          .i32(1, page.numValues)
          .i32(2, page.encoding)
          .boolean(3, false)
          .end();
      break;
    case kDataPageV2:
      header.begin(8)
          .i32(1, page.numValues)
          .i32(2, 0)
          .i32(3, page.numValues)
          .i32(4, page.encoding)
          .i32(5, 0)
          .i32(6, 0)
          .end();
      break;
    default:
      break;
  }
  return header.finish();
}

/// Returns the chunk of 'pages' as a file holds it under 'codec'.
/// Codec::kUncompressed gives the pages as they are, which is also the form
/// of a decompressed chunk in the KvikIO host cache.
inline std::string
byteArrayChunk(Codec codec, const std::vector<ByteArrayPage>& pages) {
  std::string chunk;
  for (const auto& page : pages) {
    const auto body = codec == Codec::kUncompressed
        ? page.body
        : compress(codec, page.body);
    chunk += byteArrayPageHeader(page, static_cast<int32_t>(body.size()));
    chunk += body;
  }
  return chunk;
}

} // namespace facebook::velox::cudf_velox::connector::hive::test
