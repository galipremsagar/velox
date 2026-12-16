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

#include "velox/experimental/cudf/tests/ParquetByteArrayPages.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {

using namespace facebook::velox::cudf_velox::connector::hive::test;
using Walker = ParquetByteArrayChunkWalker;

struct Walked {
  Walker::Result result;
  std::vector<uint64_t> hashes;
};

// Walks the uncompressed pages 'pages' of a column whose values that are not
// NULL have the definition level 'maxDefinitionLevel'.
Walked walkPages(
    const std::vector<ByteArrayPage>& pages,
    int64_t numValues,
    int32_t maxDefinitionLevel) {
  const auto chunk = byteArrayChunk(Codec::kUncompressed, pages);
  Walked walked;
  walked.result = Walker::walk(
      reinterpret_cast<const uint8_t*>(chunk.data()),
      chunk.size(),
      numValues,
      maxDefinitionLevel,
      walked.hashes);
  return walked;
}

KeySketchRefusal refusalOf(
    const std::vector<ByteArrayPage>& pages,
    int64_t numValues,
    int32_t maxDefinitionLevel = 0) {
  return walkPages(pages, numValues, maxDefinitionLevel).result.refusal;
}

std::vector<uint64_t> hashesOf(const std::vector<std::string>& values) {
  std::vector<uint64_t> hashes;
  for (const auto& value : values) {
    hashes.push_back(KeySketch::hash(value));
  }
  return hashes;
}

std::vector<std::string> ids(int first, int count) {
  std::vector<std::string> values;
  for (int i = first; i < first + count; ++i) {
    values.push_back("id-" + std::to_string(i * 7'919));
  }
  return values;
}

} // namespace

TEST(ParquetByteArrayChunkWalkerTest, plainPagesOfARequiredColumn) {
  // The shape of a clip id chunk: PLAIN pages, no levels. Empty and long
  // values and bytes that are no text are values like any other.
  auto first = ids(0, 100);
  first.push_back("");
  first.push_back(std::string(100'000, 'x'));
  first.push_back(std::string("\0\xff\x00", 3));
  const auto second = ids(100, 50);
  const auto walked = walkPages(
      {plainPage(first), plainPage(second), plainPage({})}, 153, 0);
  ASSERT_TRUE(walked.result.ok());
  EXPECT_EQ(walked.result.numValues, 153);
  EXPECT_EQ(walked.result.numNulls, 0);
  EXPECT_EQ(walked.result.numDataPages, 3);
  EXPECT_FALSE(walked.result.hasDictionary);
  auto expected = hashesOf(first);
  const auto more = hashesOf(second);
  expected.insert(expected.end(), more.begin(), more.end());
  EXPECT_THAT(walked.hashes, testing::ElementsAreArray(expected));
}

TEST(ParquetByteArrayChunkWalkerTest, nullsAreCountedAndNotHashed) {
  // Rows 0, 3, 4 and 9 to 19 have a value; the others are NULL.
  std::vector<bool> defined(20, false);
  for (const auto row : {0, 3, 4, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19}) {
    defined[row] = true;
  }
  const auto values = ids(0, 14);
  for (const bool bitPacked : {false, true}) {
    SCOPED_TRACE(bitPacked);
    const auto walked = walkPages(
        {plainPage(values, definitionLevels(defined, bitPacked), 20),
         // A page of NULLs only and a page without a NULL.
         plainPage({}, definitionLevels({false, false, false}, bitPacked), 3),
         plainPage({"a", "b"}, definitionLevels({true, true}, bitPacked), 2)},
        25,
        1);
    ASSERT_TRUE(walked.result.ok());
    EXPECT_EQ(walked.result.numValues, 16);
    EXPECT_EQ(walked.result.numNulls, 9);
    auto expected = hashesOf(values);
    expected.push_back(KeySketch::hash("a"));
    expected.push_back(KeySketch::hash("b"));
    EXPECT_THAT(walked.hashes, testing::ElementsAreArray(expected));
  }
}

TEST(ParquetByteArrayChunkWalkerTest, dictionaryChunkHashesItsDictionary) {
  const std::vector<std::string> dictionary{"red", "green", "blue", ""};
  const auto walked = walkPages(
      {dictionaryPage(dictionary),
       indexPage({0, 1, 1, 3, 0, 0, 1, 1, 1}, 2),
       indexPage({1, 1, 1}, 2)},
      12,
      0);
  ASSERT_TRUE(walked.result.ok());
  EXPECT_TRUE(walked.result.hasDictionary);
  EXPECT_EQ(walked.result.numValues, 12);
  EXPECT_EQ(walked.result.numDataPages, 2);
  // Every entry of the dictionary, also "blue", which no row uses: a
  // superset of the values of the chunk.
  EXPECT_THAT(walked.hashes, testing::ElementsAreArray(hashesOf(dictionary)));

  // With NULLs: the levels say how many indexes a page holds.
  const auto nullable = walkPages(
      {dictionaryPage(dictionary),
       indexPage(
           {2, 2, 0},
           2,
           definitionLevels({true, false, true, false, true}, false),
           5)},
      5,
      1);
  ASSERT_TRUE(nullable.result.ok());
  EXPECT_EQ(nullable.result.numValues, 3);
  EXPECT_EQ(nullable.result.numNulls, 2);
}

TEST(ParquetByteArrayChunkWalkerTest, dictionaryFallbackToPlainPages) {
  // A writer that gives up on a dictionary that grew too large goes on with
  // PLAIN pages: their values are in no dictionary and must be hashed too.
  const std::vector<std::string> dictionary{"a", "b"};
  const auto plain = ids(0, 40);
  const auto walked = walkPages(
      {dictionaryPage(dictionary), indexPage({0, 1, 0}, 1), plainPage(plain)},
      43,
      0);
  ASSERT_TRUE(walked.result.ok());
  EXPECT_EQ(walked.result.numValues, 43);
  auto expected = hashesOf(dictionary);
  const auto more = hashesOf(plain);
  expected.insert(expected.end(), more.begin(), more.end());
  EXPECT_THAT(walked.hashes, testing::ElementsAreArray(expected));
}

TEST(ParquetByteArrayChunkWalkerTest, pagesItDoesNotReadAreRefused) {
  const auto values = ids(0, 10);
  const auto page = plainPage(values);

  auto v2 = page;
  v2.type = kDataPageV2;
  EXPECT_EQ(refusalOf({page, v2}, 20), KeySketchRefusal::kDataPageV2);

  auto index = page;
  index.type = kIndexPage;
  EXPECT_EQ(refusalOf({page, index}, 10), KeySketchRefusal::kIndexPage);

  auto unknown = page;
  unknown.type = 9;
  EXPECT_EQ(refusalOf({unknown}, 10), KeySketchRefusal::kUnknownPageType);

  auto delta = page;
  delta.encoding = kEncodingDeltaByteArray;
  EXPECT_EQ(refusalOf({delta}, 10), KeySketchRefusal::kUnsupportedEncoding);

  // Levels in the old bit-packed encoding.
  auto oldLevels = plainPage(
      values, definitionLevels(std::vector<bool>(10, true), false), 10);
  oldLevels.definitionLevelEncoding = kEncodingBitPacked;
  EXPECT_EQ(
      refusalOf({oldLevels}, 10, 1),
      KeySketchRefusal::kUnsupportedLevelEncoding);

  // A column inside a list or a struct: its levels go above 1.
  EXPECT_EQ(refusalOf({page}, 10, 2), KeySketchRefusal::kNestedColumn);
  EXPECT_EQ(refusalOf({page}, 10, -1), KeySketchRefusal::kNestedColumn);

  // A dictionary page that is not the first page, and indexes without one.
  EXPECT_EQ(
      refusalOf({page, dictionaryPage({"a"})}, 10),
      KeySketchRefusal::kMisplacedDictionary);
  EXPECT_EQ(
      refusalOf({dictionaryPage({"a"}), dictionaryPage({"b"})}, 0),
      KeySketchRefusal::kMisplacedDictionary);
  EXPECT_EQ(
      refusalOf({indexPage({0, 0}, 1)}, 2),
      KeySketchRefusal::kMissingDictionary);
  auto deltaDictionary = dictionaryPage({"a"});
  deltaDictionary.encoding = kEncodingDeltaByteArray;
  EXPECT_EQ(
      refusalOf({deltaDictionary}, 0), KeySketchRefusal::kUnsupportedEncoding);
}

TEST(ParquetByteArrayChunkWalkerTest, countsThatDoNotAddUpAreRefused) {
  const auto values = ids(0, 10);
  const auto page = plainPage(values);
  ASSERT_EQ(refusalOf({page}, 10), KeySketchRefusal::kNone);

  // The footer says another number of values than the pages hold.
  EXPECT_EQ(refusalOf({page}, 11), KeySketchRefusal::kValueCountMismatch);
  EXPECT_EQ(refusalOf({page, page}, 10), KeySketchRefusal::kValueCountMismatch);
  EXPECT_EQ(refusalOf({page}, -1), KeySketchRefusal::kValueCountMismatch);
  EXPECT_EQ(refusalOf({}, 1), KeySketchRefusal::kValueCountMismatch);

  // The page says another number of values than its bytes hold.
  auto fewer = page;
  fewer.numValues = 9;
  EXPECT_EQ(refusalOf({fewer}, 9), KeySketchRefusal::kSizeMismatch);
  auto more = page;
  more.numValues = 11;
  EXPECT_EQ(refusalOf({more}, 11), KeySketchRefusal::kSizeMismatch);

  // A value that runs past the page.
  auto cut = page;
  cut.body.resize(cut.body.size() - 1);
  EXPECT_EQ(refusalOf({cut}, 10), KeySketchRefusal::kSizeMismatch);
  auto longLength = page;
  longLength.body[0] = static_cast<char>(0xff);
  EXPECT_EQ(refusalOf({longLength}, 10), KeySketchRefusal::kSizeMismatch);

  // Levels that hold another number of rows than the page, or run past it.
  EXPECT_EQ(
      refusalOf(
          {plainPage(
              values, definitionLevels(std::vector<bool>(9, true), false), 10)},
          10,
          1),
      KeySketchRefusal::kMalformedLevels);
  auto shortLevels =
      plainPage(values, definitionLevels(std::vector<bool>(10, true), false));
  shortLevels.body[0] = static_cast<char>(0x7f);
  shortLevels.body[3] = static_cast<char>(0x7f);
  EXPECT_EQ(
      refusalOf({shortLevels}, 10, 1), KeySketchRefusal::kMalformedLevels);
  // A level above 1 in a run.
  auto highLevel =
      plainPage(values, definitionLevels(std::vector<bool>(10, true), false));
  highLevel.body[5] = 2;
  EXPECT_EQ(refusalOf({highLevel}, 10, 1), KeySketchRefusal::kMalformedLevels);
  // A required column whose pages carry levels all the same: the level
  // bytes are taken for values and do not add up.
  EXPECT_EQ(
      refusalOf(
          {plainPage(
              values, definitionLevels(std::vector<bool>(10, true), false))},
          10,
          0),
      KeySketchRefusal::kSizeMismatch);
}

TEST(ParquetByteArrayChunkWalkerTest, damagedChunksAreRefused) {
  const auto page = plainPage(ids(0, 10));
  const auto chunk = byteArrayChunk(Codec::kUncompressed, {page, page});
  std::vector<uint64_t> hashes;
  const auto walk = [&](const std::string& bytes, int64_t numValues) {
    return Walker::walk(
               reinterpret_cast<const uint8_t*>(bytes.data()),
               bytes.size(),
               numValues,
               0,
               hashes)
        .refusal;
  };
  ASSERT_EQ(walk(chunk, 20), KeySketchRefusal::kNone);
  // Cut anywhere, the chunk is refused: never walked as if it were whole.
  for (size_t size = 1; size < chunk.size(); ++size) {
    EXPECT_NE(walk(chunk.substr(0, size), 20), KeySketchRefusal::kNone)
        << size;
  }
  // Bytes that are no page header.
  EXPECT_EQ(
      walk(std::string(64, '\xff'), 20), KeySketchRefusal::kMalformedHeader);
  // A header field of lists nested far deeper than any page header is
  // refused at the depth limit, not followed level by level.
  {
    // Field 15 of type list, 100'000 lists of one list each, an empty list
    // of bytes, the end of the struct.
    std::string nested(1, '\xf9');
    nested.append(100'000, '\x19');
    nested.append("\x03", 1);
    nested.append(1, '\0');
    EXPECT_EQ(walk(nested, 20), KeySketchRefusal::kMalformedHeader);
  }
  // A page whose header gives a compressed size other than the uncompressed
  // one is not an uncompressed page.
  const auto compressed = byteArrayChunk(Codec::kSnappy, {page});
  EXPECT_EQ(walk(compressed, 10), KeySketchRefusal::kCompressedPage);
  // An empty chunk has no value: fine when the footer says so.
  EXPECT_EQ(walk(std::string(), 0), KeySketchRefusal::kNone);
  EXPECT_TRUE(hashes.empty());
}

} // namespace facebook::velox::cudf_velox::connector::hive
