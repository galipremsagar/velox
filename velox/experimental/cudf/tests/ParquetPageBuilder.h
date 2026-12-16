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

#include "velox/experimental/cudf/connectors/hive/ParquetChunkTranscoder.h"

#include <gtest/gtest.h>
#include <snappy.h>
#include <zstd.h>
// Set by CMake for the test targets that link the library.
#ifdef VELOX_CUDF_TEST_PAGES_GZIP
#include <zlib.h>
#endif
#ifdef VELOX_CUDF_TEST_PAGES_LZ4
#include <lz4.h>
#endif

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

/// Builds Parquet column chunks page by page for the tests of
/// ParquetChunkTranscoder and of the decompressed chunks of the KvikIO host
/// cache: page headers in the Thrift compact protocol, bodies compressed
/// with zstd or snappy, and the chunk the transcoder must make of them.
namespace facebook::velox::cudf_velox::connector::hive::test {

using Codec = ParquetChunkTranscoder::Codec;

inline constexpr int32_t kDataPage = 0;
inline constexpr int32_t kIndexPage = 1;
inline constexpr int32_t kDictionaryPage = 2;
inline constexpr int32_t kDataPageV2 = 3;

/// Writes a Thrift compact struct in canonical form.
class CompactStruct {
 public:
  CompactStruct& i32(int id, int32_t value) {
    fieldHeader(id, 5);
    varint(
        (static_cast<uint32_t>(value) << 1) ^
        static_cast<uint32_t>(value >> 31));
    return *this;
  }

  CompactStruct& i64(int id, int64_t value) {
    fieldHeader(id, 6);
    varint(
        (static_cast<uint64_t>(value) << 1) ^
        static_cast<uint64_t>(value >> 63));
    return *this;
  }

  CompactStruct& boolean(int id, bool value) {
    fieldHeader(id, value ? 1 : 2);
    return *this;
  }

  CompactStruct& binary(int id, std::string_view value) {
    fieldHeader(id, 8);
    varint(value.size());
    bytes_.append(value);
    return *this;
  }

  /// Appends a list of i32 values.
  CompactStruct& list(int id, const std::vector<int32_t>& values) {
    fieldHeader(id, 9);
    if (values.size() < 15) {
      bytes_.push_back(static_cast<char>((values.size() << 4) | 5));
    } else {
      bytes_.push_back(static_cast<char>(0xF0 | 5));
      varint(values.size());
    }
    for (const auto value : values) {
      varint(
          (static_cast<uint32_t>(value) << 1) ^
          static_cast<uint32_t>(value >> 31));
    }
    return *this;
  }

  CompactStruct& begin(int id) {
    fieldHeader(id, 12);
    lastIds_.push_back(0);
    return *this;
  }

  CompactStruct& end() {
    bytes_.push_back(0);
    lastIds_.pop_back();
    return *this;
  }

  /// Appends bytes as they are, for headers no canonical writer makes.
  /// 'lastId' is the id of the last field in them.
  CompactStruct& raw(std::string_view bytes, int lastId) {
    bytes_.append(bytes);
    lastIds_.back() = lastId;
    return *this;
  }

  std::string finish() {
    bytes_.push_back(0);
    return bytes_;
  }

 private:
  void fieldHeader(int id, uint8_t type) {
    const int delta = id - lastIds_.back();
    if (delta > 0 && delta <= 15) {
      bytes_.push_back(static_cast<char>((delta << 4) | type));
    } else {
      bytes_.push_back(static_cast<char>(type));
      varint(
          (static_cast<uint32_t>(id) << 1) ^ static_cast<uint32_t>(id >> 31));
    }
    lastIds_.back() = id;
  }

  void varint(uint64_t value) {
    while (value >= 0x80) {
      bytes_.push_back(static_cast<char>((value & 0x7f) | 0x80));
      value >>= 7;
    }
    bytes_.push_back(static_cast<char>(value));
  }

  std::string bytes_;
  std::vector<int> lastIds_{0};
};

/// Returns whether compress() can make a body of 'codec' in this build.
inline bool canCompress(Codec codec) {
  switch (codec) {
    case Codec::kZstd:
    case Codec::kSnappy:
      return true;
#ifdef VELOX_CUDF_TEST_PAGES_GZIP
    case Codec::kGzip:
      return true;
#endif
#ifdef VELOX_CUDF_TEST_PAGES_LZ4
    case Codec::kLz4Raw:
      return true;
#endif
    default:
      return false;
  }
}

inline std::string compress(Codec codec, const std::string& body) {
  if (codec == Codec::kSnappy) {
    std::string out;
    snappy::Compress(body.data(), body.size(), &out);
    return out;
  }
#ifdef VELOX_CUDF_TEST_PAGES_GZIP
  if (codec == Codec::kGzip) {
    // A gzip member, as parquet-mr and Arrow write GZIP pages.
    z_stream stream{};
    EXPECT_EQ(
        deflateInit2(
            &stream,
            Z_DEFAULT_COMPRESSION,
            Z_DEFLATED,
            15 + 16,
            8,
            Z_DEFAULT_STRATEGY),
        Z_OK);
    std::string out(deflateBound(&stream, body.size()), '\0');
    stream.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(body.data()));
    stream.avail_in = static_cast<uInt>(body.size());
    stream.next_out = reinterpret_cast<Bytef*>(out.data());
    stream.avail_out = static_cast<uInt>(out.size());
    EXPECT_EQ(deflate(&stream, Z_FINISH), Z_STREAM_END);
    out.resize(out.size() - stream.avail_out);
    deflateEnd(&stream);
    return out;
  }
#endif
#ifdef VELOX_CUDF_TEST_PAGES_LZ4
  if (codec == Codec::kLz4Raw) {
    std::string out(LZ4_compressBound(static_cast<int>(body.size())), '\0');
    const auto size = LZ4_compress_default(
        body.data(),
        out.data(),
        static_cast<int>(body.size()),
        static_cast<int>(out.size()));
    EXPECT_GT(size, 0);
    out.resize(size);
    return out;
  }
#endif
  std::string out(ZSTD_compressBound(body.size()), '\0');
  const auto size =
      ZSTD_compress(out.data(), out.size(), body.data(), body.size(), 1);
  EXPECT_FALSE(ZSTD_isError(size));
  out.resize(size);
  return out;
}

/// One page of a test chunk.
struct TestPage {
  int32_t type{kDataPage};
  std::string body;
  int32_t numValues{0};
  /// Written as the crc field when set.
  std::optional<int32_t> crc;
  /// Adds fields that PageHeader does not define, behind the known ones.
  bool unknownFields{false};
};

/// Returns the header of 'page'. 'compressedSize' is what the header says the
/// body takes in the chunk; 'rewritten' leaves out what the transcoder drops.
inline std::string
pageHeader(const TestPage& page, int32_t compressedSize, bool rewritten) {
  CompactStruct header;
  header.i32(1, page.type)
      .i32(2, static_cast<int32_t>(page.body.size()))
      .i32(3, compressedSize);
  if (page.crc.has_value() && !rewritten) {
    header.i32(4, *page.crc);
  }
  switch (page.type) {
    case kDataPage:
      header.begin(5)
          .i32(1, page.numValues)
          .i32(2, 0)
          .i32(3, 3)
          .i32(4, 3)
          .end();
      break;
    case kIndexPage:
      header.begin(6).end();
      break;
    case kDictionaryPage:
      header.begin(7).i32(1, page.numValues).i32(2, 2).boolean(3, false).end();
      break;
    case kDataPageV2:
      header.begin(8)
          .i32(1, page.numValues)
          .i32(2, 0)
          .i32(3, page.numValues)
          .i32(4, 0)
          .i32(5, 0)
          .i32(6, 0)
          .end();
      break;
    default:
      break;
  }
  if (page.unknownFields) {
    header.boolean(9, true)
        .binary(12, "not a PageHeader field")
        .i64(40, -123'456'789'012LL)
        .list(41, {1, -2, 3})
        .begin(300)
        .i32(1, 7)
        .begin(2)
        .binary(1, "nested")
        .end()
        .end();
  }
  return header.finish();
}

inline std::string makeChunk(Codec codec, const std::vector<TestPage>& pages) {
  std::string chunk;
  for (const auto& page : pages) {
    const auto body = compress(codec, page.body);
    chunk += pageHeader(page, static_cast<int32_t>(body.size()), false);
    chunk += body;
  }
  return chunk;
}

/// Returns what the transcoder must write for 'pages'.
inline std::string expectedChunk(const std::vector<TestPage>& pages) {
  std::string chunk;
  for (const auto& page : pages) {
    chunk += pageHeader(page, static_cast<int32_t>(page.body.size()), true);
    chunk += page.body;
  }
  return chunk;
}

inline int64_t numDataValues(const std::vector<TestPage>& pages) {
  int64_t numValues{0};
  for (const auto& page : pages) {
    if (page.type == kDataPage || page.type == kDataPageV2) {
      numValues += page.numValues;
    }
  }
  return numValues;
}

} // namespace facebook::velox::cudf_velox::connector::hive::test
