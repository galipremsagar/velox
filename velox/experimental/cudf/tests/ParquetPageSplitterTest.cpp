/*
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
#include "velox/experimental/cudf/connectors/hive/ParquetPageSplitter.h"
#include "velox/experimental/cudf/tests/ParquetByteArrayPages.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <string>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {
using namespace facebook::velox::cudf_velox::connector::hive::test;
using Split = ParquetPageSplitter;
using Transcoder = ParquetChunkTranscoder;
using Walker = ParquetByteArrayChunkWalker;

const uint8_t* raw(const std::string& bytes) {
  return reinterpret_cast<const uint8_t*>(bytes.data());
}

Split::Options options(uint32_t rows, bool optional = false) {
  return Split::Options{
      .physicalType = 6,
      .maxDefinitionLevel = optional ? 1 : 0,
      .targetRows = rows,
      .verify = true};
}

Split::Result rewrite(
    const std::string& chunk,
    int32_t rows,
    const Split::Options& opts) {
  const auto layout = Transcoder::describe(raw(chunk), chunk.size(), rows);
  EXPECT_TRUE(layout.ok());
  auto out = Split::split(raw(chunk), chunk.size(), layout, opts);
  EXPECT_EQ(out.stats.verifyFailures, 0);
  if (out.changed()) {
    EXPECT_TRUE(Split::verify(raw(chunk), chunk.size(), out, opts));
    const auto parsed =
        Transcoder::describe(out.bytes.data(), out.bytes.size(), rows);
    EXPECT_TRUE(parsed.ok());
    EXPECT_EQ(parsed.numDataPages(), out.layout.numDataPages());
    EXPECT_EQ(parsed.size, out.bytes.size());
    int64_t count = 0;
    for (const auto& page : parsed.pages) {
      if (!page.dictionary) {
        EXPECT_GT(page.numValues, 0);
        EXPECT_GT(page.bodySize, 0);
        count += page.numValues;
      }
    }
    EXPECT_EQ(count, rows);
  }
  return out;
}

// Check the output with a parser independent of the splitter and verifier.
void compareWalk(
    const std::string& chunk,
    const Split::Result& split,
    int32_t rows,
    int32_t definition) {
  std::vector<uint64_t> before;
  std::vector<uint64_t> after;
  const auto a = Walker::walk(
      raw(chunk), chunk.size(), rows, definition, before);
  const auto b = Walker::walk(
      split.bytes.data(), split.bytes.size(), rows, definition, after);
  ASSERT_TRUE(a.ok());
  ASSERT_TRUE(b.ok());
  EXPECT_EQ(a.numValues, b.numValues);
  EXPECT_EQ(a.numNulls, b.numNulls);
  EXPECT_EQ(before, after);
}

TEST(ParquetPageSplitterTest, plainNullPatternsAndBoundaries) {
  constexpr int n = 211;
  for (int pattern = 0; pattern < 4; ++pattern) {
    std::vector<bool> valid;
    std::vector<std::string> values;
    for (int i = 0; i < n; ++i) {
      const bool ok = pattern == 0 || (pattern == 2 && i % 2 == 0) ||
          (pattern == 3 && (i < 17 || i >= 137));
      valid.push_back(ok);
      if (ok) {
        values.push_back(i % 3 == 0 ? "" : std::string(i, char(i)));
      }
    }
    for (const auto packed : {false, true}) {
      const auto chunk = byteArrayChunk(
          Codec::kUncompressed,
          {plainPage(values, definitionLevels(valid, packed), n)});
      for (const auto target : {1, 7, 8, 9, 100, 211, 4096, 0}) {
        SCOPED_TRACE(target);
        const auto out = rewrite(chunk, n, options(target, true));
        if (target == 0 || target >= n) {
          EXPECT_FALSE(out.changed());
        } else {
          ASSERT_TRUE(out.changed());
          EXPECT_EQ(out.layout.numDataPages(), (n + target - 1) / target);
          compareWalk(chunk, out, n, 1);
        }
      }
    }
  }
}

TEST(ParquetPageSplitterTest, mixedDictionaryAndPlain) {
  std::vector<uint32_t> ids;
  std::vector<bool> valid;
  for (int i = 0; i < 99; ++i) {
    valid.push_back(i % 5 != 0);
    if (valid.back()) {
      ids.push_back(i % 3);
    }
  }
  for (auto encoding : {kEncodingPlainDictionary, kEncodingRleDictionary}) {
    for (int width : {2, 8, 17, 32}) {
      auto data = indexPage(ids, width, definitionLevels(valid, true), 99);
      data.encoding = encoding;
      const auto chunk = byteArrayChunk(
          Codec::kUncompressed,
          {dictionaryPage({"x", "y", "z"}), data,
           plainPage({"tail"}, definitionLevels({true}, false), 1)});
      const auto out = rewrite(chunk, 100, options(17, true));
      ASSERT_TRUE(out.changed());
      ASSERT_TRUE(out.layout.hasDictionary());
      EXPECT_GT(out.layout.numDataPages(), 2);
      compareWalk(chunk, out, 100, 1);
    }
  }
}

TEST(ParquetPageSplitterTest, repeatedIndexAndZeroBitWidth) {
  for (int width : {0, 1, 9, 32}) {
    auto data = indexPage({}, width);
    data.numValues = 111;
    data.body.assign(1, char(width));
    appendVarint(data.body, 111 * 2);
    data.body.append((width + 7) / 8, '\0');
    const auto chunk = byteArrayChunk(
        Codec::kUncompressed, {dictionaryPage({"one"}), data});
    const auto out = rewrite(chunk, 111, options(13));
    ASSERT_TRUE(out.changed());
    EXPECT_TRUE(out.layout.hasDictionary());
    EXPECT_GT(out.layout.numDataPages(), 1);
  }
}

TEST(ParquetPageSplitterTest, plainPhysicalTypes) {
  constexpr std::array<int, 8> widths{0, 4, 8, 12, 4, 8, -1, 19};
  for (int type : {0, 1, 2, 3, 4, 5, 7}) {
    SCOPED_TRACE(type);
    auto opts = options(16);
    opts.physicalType = type;
    opts.typeLength = widths[type];
    ByteArrayPage page;
    page.numValues = 77;
    page.body.resize(type == 0 ? 10 : 77 * widths[type]);
    for (size_t i = 0; i < page.body.size(); ++i) {
      page.body[i] = static_cast<char>(i);
    }
    const auto chunk = byteArrayChunk(Codec::kUncompressed, {page});
    const auto out = rewrite(chunk, 77, opts);
    ASSERT_TRUE(out.changed());
    std::string actual;
    for (const auto& piece : out.layout.pages) {
      actual.append(
          reinterpret_cast<const char*>(
              out.bytes.data() + piece.offset + piece.headerSize),
          piece.bodySize);
    }
    EXPECT_EQ(actual, page.body);
  }
}

TEST(ParquetPageSplitterTest, invalidAndUnknownPages) {
  auto page = plainPage({"abc", "def", "ghi", "jkl"});
  const auto opts = options(2);
  const auto original = byteArrayChunk(Codec::kUncompressed, {page});
  auto nested = opts;
  nested.maxRepetitionLevel = 1;
  EXPECT_FALSE(rewrite(original, 4, nested).changed());
  nested.maxRepetitionLevel = 0;
  nested.maxDefinitionLevel = 2;
  EXPECT_FALSE(rewrite(original, 4, nested).changed());
  page.encoding = kEncodingDeltaByteArray;
  EXPECT_FALSE(rewrite(byteArrayChunk(Codec::kUncompressed, {page}), 4, opts)
                   .changed());
  page.encoding = kEncodingPlain;
  page.body[3] = static_cast<char>(0xff);
  EXPECT_FALSE(rewrite(byteArrayChunk(Codec::kUncompressed, {page}), 4, opts)
                   .changed());
  auto bad = indexPage({0, 0, 0, 0}, 1);
  bad.body[0] = 33;
  EXPECT_FALSE(rewrite(
                   byteArrayChunk(Codec::kUncompressed,
                                  {dictionaryPage({"x"}), bad}),
                   4,
                   opts)
                   .changed());
}

TEST(ParquetPageSplitterTest, compactDictionaryRunsStayCompact) {
  // A 14-bit index stream can represent a run of 256 IDs in four bytes.
  // The pieces should need just one extra width byte between them.
  auto page = indexPage({}, 14);
  page.body.assign(1, char(14));
  page.numValues = 8192;
  for (int run = 0; run < 32; ++run) {
    appendVarint(page.body, 256 * 2);
    page.body.push_back(static_cast<char>(run % 3));
    page.body.push_back(0);
  }
  const auto chunk = byteArrayChunk(
      Codec::kUncompressed, {dictionaryPage({"a", "b", "c"}), page});
  const auto split = rewrite(chunk, page.numValues, options(4096));
  ASSERT_EQ(split.layout.pages.size(), 3);
  EXPECT_EQ(split.layout.pages[1].bodySize, 65);
  EXPECT_EQ(split.layout.pages[2].bodySize, 65);
  compareWalk(chunk, split, page.numValues, 0);
}

TEST(ParquetPageSplitterTest, packedPrefixThenRepeatThenPaddedTail) {
  // The first five IDs are literals. The next three twos must complete
  // their packed group before the 72-value repeated run starts.
  const std::vector<uint32_t> head{0, 1, 0, 1, 0, 2, 2, 2};
  const std::vector<uint32_t> tail{1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1};
  auto ids = head;
  ids.insert(ids.end(), 72, 2);
  ids.insert(ids.end(), tail.begin(), tail.end());
  ids.push_back(0);
  const auto chunk = byteArrayChunk(
      Codec::kUncompressed,
      {dictionaryPage({"a", "b", "c"}), indexPage(ids, 4)});
  const auto split = rewrite(chunk, 92, options(91));
  ASSERT_EQ(split.layout.pages.size(), 3);
  std::string expected = dictionaryIndexes(head, 4);
  appendVarint(expected, 72 * 2);
  expected.push_back(2);
  expected += dictionaryIndexes(tail, 4).substr(1);
  const auto& page = split.layout.pages[1];
  const auto* body = split.bytes.data() + page.offset + page.headerSize;
  EXPECT_EQ(
      std::string(reinterpret_cast<const char*>(body), page.bodySize), expected);
}

TEST(ParquetPageSplitterTest, compactAndIncompressibleDefinitionLevels) {
  for (const int block : {8, 128}) {
    std::vector<bool> present;
    for (int i = 0; i < 2048; ++i) {
      present.push_back((i / block) % 2 == 0);
    }
    const auto chunk = byteArrayChunk(
        Codec::kUncompressed,
        {plainPage(
            std::vector<std::string>(1024, ""),
            definitionLevels(present, block == 8),
            2048)});
    const auto split = rewrite(chunk, 2048, options(1024, true));
    ASSERT_EQ(split.layout.pages.size(), 2);
    // 512 empty strings, a four-byte length and either one packed run
    // (two-byte header and 128 bytes) or eight three-byte RLE runs.
    for (const auto& page : split.layout.pages) {
      EXPECT_EQ(page.bodySize, 512 * 4 + 4 + (block == 8 ? 130 : 24));
    }
    compareWalk(chunk, split, 2048, 1);
  }
}

TEST(ParquetPageSplitterTest, repeatedStringSizeFitsSignedInt) {
  // At 4096 repetitions of this string a 32-bit signed product overflows.
  // Only the dictionary entry and its indices are materialized in this test.
  const auto chunk = byteArrayChunk(
      Codec::kUncompressed,
      {dictionaryPage({std::string(524288, 'a')}),
       indexPage(std::vector<uint32_t>(4097, 0), 1)});
  const auto split = rewrite(chunk, 4097, options(4096));
  ASSERT_EQ(split.layout.pages.size(), 3);
  const auto& page = split.layout.pages[1];
  const auto* body = split.bytes.data() + page.offset + page.headerSize;
  std::string expected(1, char(1));
  for (const int length : {4095, 1}) {
    appendVarint(expected, length * 2);
    expected.push_back(0);
  }
  EXPECT_EQ(
      std::string(reinterpret_cast<const char*>(body), page.bodySize), expected);
}

TEST(ParquetPageSplitterTest, verifierDetectsValueCorruption) {
  const auto opts = options(2);
  const auto original = byteArrayChunk(
      Codec::kUncompressed, {plainPage({"alpha", "", "gamma", "delta"})});
  auto result = rewrite(original, 4, opts);
  ASSERT_TRUE(result.changed());
  result.bytes.back() ^= 1;
  EXPECT_FALSE(Split::verify(raw(original), original.size(), result, opts));
}

} // namespace
} // namespace facebook::velox::cudf_velox::connector::hive
