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

#include <folly/Varint.h>
#include <folly/io/IOBufQueue.h>
#include <gtest/gtest.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/memory/Memory.h"
#include "velox/dwio/parquet/thrift/ParquetThrift.h"
#include "velox/experimental/wave/dwio/parquet/ParquetPageStream.h"

namespace facebook::velox::wave {
namespace {
namespace thrift = parquet::thrift;

std::string serializePage(
    const thrift::PageHeader& header,
    const std::string& body) {
  folly::IOBufQueue serialized;
  thrift::serialize(header, &serialized);
  std::string page;
  serialized.appendToString(page);
  page += body;
  return page;
}

std::string makeDataPage(
    thrift::Encoding encoding,
    int32_t numValues,
    const std::string& body) {
  thrift::PageHeader header;
  header.type() = thrift::PageType::DATA_PAGE;
  header.compressed_page_size() = body.size();
  header.uncompressed_page_size() = body.size();
  auto& dataHeader = header.data_page_header().emplace();
  dataHeader.num_values() = numValues;
  dataHeader.encoding() = encoding;
  dataHeader.definition_level_encoding() = thrift::Encoding::RLE;
  dataHeader.repetition_level_encoding() = thrift::Encoding::RLE;
  return serializePage(header, body);
}

std::string makeDeltaPage(
    uint64_t blockSize,
    uint64_t numEncodedValues,
    int32_t numPageRows) {
  constexpr uint64_t kNumMiniblocks = 4;
  constexpr uint64_t kFirstValue = 0;
  std::string body;
  for (const auto value :
       {blockSize, kNumMiniblocks, numEncodedValues, kFirstValue}) {
    uint8_t encoded[folly::kMaxVarintLength64];
    const auto size = folly::encodeVarint(value, encoded);
    body.append(reinterpret_cast<const char*>(encoded), size);
  }
  // Each block has a minimum delta of zero and zero-width miniblocks.
  for (uint64_t first = 1; first < numEncodedValues; first += blockSize) {
    body.append(1 + kNumMiniblocks, '\0');
  }
  return makeDataPage(thrift::Encoding::DELTA_BINARY_PACKED, numPageRows, body);
}

parquet::ParquetTypeWithId
makeLeafType(TypePtr type, thrift::Type physical, bool nullable = false) {
  return parquet::ParquetTypeWithId(
      std::move(type),
      {},
      0,
      0,
      0,
      "a",
      physical,
      std::nullopt,
      std::nullopt,
      0,
      nullable ? 1 : 0,
      nullable,
      false);
}

TEST(ParquetPageStreamTest, deltaBlockSizeMustDivideIntoMiniblocks) {
  const auto type = makeLeafType(INTEGER(), thrift::Type::INT32);
  ParquetColumn column;
  column.type = &type;
  memory::MemoryManager manager;
  const auto pool = manager.addLeafPool();
  const auto valid = makeDeltaPage(128, 1, 1);
  EXPECT_NO_THROW(
      makeDeviceChunk(column, valid, 1, common::CompressionKind_NONE, *pool));
  const auto uneven = makeDeltaPage(129, 1, 1);
  VELOX_ASSERT_THROW(
      makeDeviceChunk(column, uneven, 1, common::CompressionKind_NONE, *pool),
      "Parquet delta block size must be divisible by its miniblock count");
}

TEST(ParquetPageStreamTest, deltaMultipleBlocks) {
  const auto type = makeLeafType(INTEGER(), thrift::Type::INT32);
  ParquetColumn column;
  column.type = &type;
  memory::MemoryManager manager;
  const auto pool = manager.addLeafPool();
  constexpr int32_t kNumValues = 130;
  const auto page = makeDeltaPage(128, kNumValues, kNumValues);
  EXPECT_NO_THROW(makeDeviceChunk(
      column, page, kNumValues, common::CompressionKind_NONE, *pool));
}

TEST(ParquetPageStreamTest, deltaValueCount) {
  const auto type = makeLeafType(INTEGER(), thrift::Type::INT32);
  ParquetColumn column;
  column.type = &type;
  memory::MemoryManager manager;
  const auto pool = manager.addLeafPool();
  const auto page = makeDeltaPage(128, 2, 1);
  VELOX_ASSERT_THROW(
      makeDeviceChunk(column, page, 1, common::CompressionKind_NONE, *pool),
      "Parquet delta value count exceeds the page row count");
}

TEST(ParquetPageStreamTest, plainStringPageBounds) {
  const auto type = makeLeafType(VARCHAR(), thrift::Type::BYTE_ARRAY);
  ParquetColumn column;
  column.type = &type;
  memory::MemoryManager manager;
  const auto pool = manager.addLeafPool();
  const std::string body{"\x01\0\0\0a", 5};
  const auto valid = makeDataPage(thrift::Encoding::PLAIN, 1, body);
  EXPECT_NO_THROW(
      makeDeviceChunk(column, valid, 1, common::CompressionKind_NONE, *pool));
  const auto trailing = makeDataPage(thrift::Encoding::PLAIN, 1, body + 'b');
  VELOX_ASSERT_THROW(
      makeDeviceChunk(column, trailing, 1, common::CompressionKind_NONE, *pool),
      "Unexpected trailing bytes in Parquet PLAIN BYTE_ARRAY page");
}

TEST(ParquetPageStreamTest, nullablePlainFixedWidth) {
  const auto type = makeLeafType(INTEGER(), thrift::Type::INT32, true);
  ParquetColumn column;
  column.type = &type;
  memory::MemoryManager manager;
  const auto pool = manager.addLeafPool();
  const std::string levelSize{"\x02\0\0\0", 4};
  // The first row is defined and the second is null.
  const std::string levels{"\x03\x01", 2};
  const std::string values{"\x01\0\0\0", 4};
  const auto page =
      makeDataPage(thrift::Encoding::PLAIN, 2, levelSize + levels + values);
  EXPECT_NO_THROW(
      makeDeviceChunk(column, page, 2, common::CompressionKind_NONE, *pool));
}

TEST(ParquetPageStreamTest, nullablePlainStrings) {
  const auto type = makeLeafType(VARCHAR(), thrift::Type::BYTE_ARRAY, true);
  ParquetColumn column;
  column.type = &type;
  memory::MemoryManager manager;
  const auto pool = manager.addLeafPool();
  // One bit-packed group: first row defined, second row null, then padding.
  const std::string levels{"\x03\x01", 2};
  const std::string values{"\x01\0\0\0a", 5};
  {
    const std::string levelSize{"\x02\0\0\0", 4};
    const auto page =
        makeDataPage(thrift::Encoding::PLAIN, 2, levelSize + levels + values);
    EXPECT_NO_THROW(
        makeDeviceChunk(column, page, 2, common::CompressionKind_NONE, *pool));
  }
  {
    const auto body = levels + values;
    thrift::PageHeader header;
    header.type() = thrift::PageType::DATA_PAGE_V2;
    header.compressed_page_size() = body.size();
    header.uncompressed_page_size() = body.size();
    auto& dataHeader = header.data_page_header_v2().emplace();
    dataHeader.num_values() = 2;
    dataHeader.num_rows() = 2;
    dataHeader.num_nulls() = 1;
    dataHeader.encoding() = thrift::Encoding::PLAIN;
    dataHeader.definition_levels_byte_length() = levels.size();
    dataHeader.repetition_levels_byte_length() = 0;
    dataHeader.is_compressed() = false;
    const auto page = serializePage(header, body);
    EXPECT_NO_THROW(
        makeDeviceChunk(column, page, 2, common::CompressionKind_NONE, *pool));
  }
}
} // namespace
} // namespace facebook::velox::wave
