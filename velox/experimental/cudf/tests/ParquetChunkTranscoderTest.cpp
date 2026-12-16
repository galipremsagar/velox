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
#include "velox/experimental/cudf/tests/ParquetPageBuilder.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstring>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {

using namespace facebook::velox::cudf_velox::connector::hive::test;
using Refusal = ParquetChunkTranscoder::Refusal;
using Layout = ParquetChunkTranscoder::Layout;

Layout plan(const std::string& chunk, Codec codec, int64_t numValues) {
  return ParquetChunkTranscoder::plan(
      reinterpret_cast<const uint8_t*>(chunk.data()),
      chunk.size(),
      codec,
      numValues);
}

Refusal planRefusal(Codec codec, const std::vector<TestPage>& pages) {
  return plan(makeChunk(codec, pages), codec, numDataValues(pages)).refusal;
}

// Plans and transcodes 'chunk'. Returns the rewritten chunk, or the name of
// the refusal in angle brackets.
std::string
transcode(const std::string& chunk, Codec codec, int64_t numValues) {
  const auto layout = plan(chunk, codec, numValues);
  if (!layout.ok()) {
    return "<" +
        std::string(ParquetChunkTranscoder::refusalName(layout.refusal)) + ">";
  }
  std::string out(layout.size, '\xA5');
  const auto refusal = ParquetChunkTranscoder::transcode(
      reinterpret_cast<const uint8_t*>(chunk.data()),
      chunk.size(),
      codec,
      layout,
      reinterpret_cast<uint8_t*>(out.data()));
  if (refusal != Refusal::kNone) {
    return "<" + std::string(ParquetChunkTranscoder::refusalName(refusal)) +
        ">";
  }
  return out;
}

std::string repeated(std::string_view text, size_t count) {
  std::string out;
  for (size_t i = 0; i < count; ++i) {
    out += text;
    out += std::to_string(i % 17);
  }
  return out;
}

std::vector<TestPage> samplePages() {
  return {
      {.type = kDictionaryPage,
       .body = repeated("dictionary", 50),
       .numValues = 50},
      {.type = kDataPage, .body = repeated("first", 400), .numValues = 400},
      {.type = kDataPage, .body = repeated("second", 9), .numValues = 9},
      {.type = kDataPage, .body = std::string(70'000, 'x'), .numValues = 1'000},
  };
}

// The codecs this build decompresses on the host, as far as the tests can
// make their pages.
std::vector<Codec> testCodecs() {
  std::vector<Codec> codecs;
  for (const auto codec :
       {Codec::kZstd, Codec::kSnappy, Codec::kGzip, Codec::kLz4Raw}) {
    if (ParquetChunkTranscoder::isSupported(codec) && canCompress(codec)) {
      codecs.push_back(codec);
    }
  }
  return codecs;
}

const std::vector<Codec> kCodecs = testCodecs();

std::string codecName(Codec codec) {
  switch (codec) {
    case Codec::kZstd:
      return "zstd";
    case Codec::kSnappy:
      return "snappy";
    case Codec::kGzip:
      return "gzip";
    case Codec::kLz4Raw:
      return "lz4_raw";
    default:
      return "other";
  }
}

void rewritesPages(Codec codec) {
  ASSERT_TRUE(ParquetChunkTranscoder::isSupported(codec));
  const auto pages = samplePages();
  const auto chunk = makeChunk(codec, pages);
  const auto numValues = numDataValues(pages);

  const auto layout = plan(chunk, codec, numValues);
  ASSERT_EQ(layout.refusal, Refusal::kNone);
  ASSERT_EQ(layout.pages.size(), pages.size());
  EXPECT_TRUE(layout.hasDictionary());
  EXPECT_EQ(layout.numDataPages(), 3u);

  const auto expected = expectedChunk(pages);
  EXPECT_EQ(layout.size, expected.size());
  EXPECT_EQ(transcode(chunk, codec, numValues), expected);

  // The pages lie back to back in both forms.
  uint64_t sourceOffset{0};
  uint64_t offset{0};
  for (size_t i = 0; i < pages.size(); ++i) {
    SCOPED_TRACE(i);
    const auto& page = layout.pages[i];
    EXPECT_EQ(page.dictionary, pages[i].type == kDictionaryPage);
    EXPECT_EQ(page.numValues, pages[i].numValues);
    EXPECT_EQ(page.sourceOffset, sourceOffset);
    EXPECT_EQ(page.offset, offset);
    EXPECT_EQ(page.bodySize, pages[i].body.size());
    sourceOffset += page.sourceSize();
    offset += page.size();
  }
  EXPECT_EQ(sourceOffset, chunk.size());
  EXPECT_EQ(offset, layout.size);
  EXPECT_EQ(layout.dictionarySize(), layout.pages.front().size());
  EXPECT_EQ(layout.sourceDictionarySize(), layout.pages.front().sourceSize());
}

TEST(ParquetChunkTranscoderTest, rewritesPages) {
  for (const auto codec : kCodecs) {
    SCOPED_TRACE(codecName(codec));
    rewritesPages(codec);
  }
}

void dropsCrcAndKeepsOtherFields(Codec codec) {
  auto pages = samplePages();
  // A crc on every page, and fields the transcoder does not know on two. The
  // field after the crc gets a new id delta; every other byte must stay.
  for (auto& page : pages) {
    page.crc = -1'234'567;
  }
  pages[0].unknownFields = true;
  pages[2].unknownFields = true;
  const auto chunk = makeChunk(codec, pages);
  const auto numValues = numDataValues(pages);

  const auto expected = expectedChunk(pages);
  EXPECT_EQ(transcode(chunk, codec, numValues), expected);
  // Without the crc a rewritten header is shorter than its source, or as
  // long when the size takes more bytes.
  const auto layout = plan(chunk, codec, numValues);
  ASSERT_EQ(layout.refusal, Refusal::kNone);
  for (const auto& page : layout.pages) {
    EXPECT_LE(page.headerSize, page.sourceHeaderSize);
  }
}

TEST(ParquetChunkTranscoderTest, dropsCrcAndKeepsOtherFields) {
  for (const auto codec : kCodecs) {
    SCOPED_TRACE(codecName(codec));
    dropsCrcAndKeepsOtherFields(codec);
  }
}

void describeMatchesPlan(Codec codec) {
  const auto pages = samplePages();
  const auto chunk = makeChunk(codec, pages);
  const auto numValues = numDataValues(pages);
  const auto layout = plan(chunk, codec, numValues);
  ASSERT_EQ(layout.refusal, Refusal::kNone);
  const auto rewritten = transcode(chunk, codec, numValues);

  const auto described = ParquetChunkTranscoder::describe(
      reinterpret_cast<const uint8_t*>(rewritten.data()),
      rewritten.size(),
      numValues);
  ASSERT_EQ(described.refusal, Refusal::kNone);
  EXPECT_EQ(described.size, layout.size);
  ASSERT_EQ(described.pages.size(), layout.pages.size());
  for (size_t i = 0; i < layout.pages.size(); ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(described.pages[i].dictionary, layout.pages[i].dictionary);
    EXPECT_EQ(described.pages[i].numValues, layout.pages[i].numValues);
    EXPECT_EQ(described.pages[i].offset, layout.pages[i].offset);
    EXPECT_EQ(described.pages[i].headerSize, layout.pages[i].headerSize);
    EXPECT_EQ(described.pages[i].bodySize, layout.pages[i].bodySize);
    EXPECT_EQ(described.pages[i].sourceOffset, layout.pages[i].offset);
  }

  // The compressed chunk is not what describe() reads.
  EXPECT_NE(
      ParquetChunkTranscoder::describe(
          reinterpret_cast<const uint8_t*>(chunk.data()),
          chunk.size(),
          numValues)
          .refusal,
      Refusal::kNone);
  // Another value count than the pages hold.
  EXPECT_EQ(
      ParquetChunkTranscoder::describe(
          reinterpret_cast<const uint8_t*>(rewritten.data()),
          rewritten.size(),
          numValues + 1)
          .refusal,
      Refusal::kValueCountMismatch);
}

TEST(ParquetChunkTranscoderTest, describeMatchesPlan) {
  for (const auto codec : kCodecs) {
    SCOPED_TRACE(codecName(codec));
    describeMatchesPlan(codec);
  }
}

void emptyDictionary(Codec codec) {
  // A column of nulls only: a dictionary without entries and one data page.
  const std::vector<TestPage> pages{
      {.type = kDictionaryPage, .body = "", .numValues = 0},
      {.type = kDataPage, .body = std::string(6, '\0'), .numValues = 100},
  };
  const auto chunk = makeChunk(codec, pages);
  EXPECT_EQ(transcode(chunk, codec, 100), expectedChunk(pages));
}

TEST(ParquetChunkTranscoderTest, emptyDictionary) {
  for (const auto codec : kCodecs) {
    SCOPED_TRACE(codecName(codec));
    emptyDictionary(codec);
  }
}

void refusals(Codec codec) {
  const TestPage dictionary{
      .type = kDictionaryPage, .body = repeated("d", 10), .numValues = 10};
  const TestPage data{
      .type = kDataPage, .body = repeated("v", 100), .numValues = 100};

  EXPECT_EQ(planRefusal(codec, {dictionary, data}), Refusal::kNone);
  EXPECT_EQ(
      planRefusal(
          codec,
          {data, {.type = kDataPageV2, .body = "v2 body", .numValues = 5}}),
      Refusal::kDataPageV2);
  EXPECT_EQ(
      planRefusal(codec, {{.type = kIndexPage, .body = "index"}, data}),
      Refusal::kIndexPage);
  EXPECT_EQ(
      planRefusal(codec, {data, {.type = 7, .body = "unknown"}}),
      Refusal::kUnknownPageType);
  EXPECT_EQ(
      planRefusal(codec, {data, dictionary}), Refusal::kMisplacedDictionary);
  EXPECT_EQ(
      planRefusal(codec, {dictionary, dictionary, data}),
      Refusal::kMisplacedDictionary);
  EXPECT_EQ(
      planRefusal(
          codec, {data, {.type = kDataPage, .body = "", .numValues = 0}}),
      Refusal::kEmptyDataPage);
  EXPECT_EQ(planRefusal(codec, {dictionary}), Refusal::kEmptyChunk);
  EXPECT_EQ(plan("", codec, 0).refusal, Refusal::kEmptyChunk);

  const auto chunk = makeChunk(codec, {dictionary, data});
  EXPECT_EQ(plan(chunk, codec, 99).refusal, Refusal::kValueCountMismatch);
  EXPECT_EQ(plan(chunk, codec, 101).refusal, Refusal::kValueCountMismatch);
  EXPECT_EQ(
      plan(chunk, Codec::kUncompressed, 100).refusal, Refusal::kUncompressed);
  EXPECT_EQ(plan(chunk, Codec::kLzo, 100).refusal, Refusal::kUnsupportedCodec);
  EXPECT_EQ(
      plan(chunk, Codec::kBrotli, 100).refusal, Refusal::kUnsupportedCodec);
  EXPECT_EQ(plan(chunk, Codec::kLz4, 100).refusal, Refusal::kUnsupportedCodec);
  EXPECT_EQ(
      plan(chunk, static_cast<Codec>(42), 100).refusal,
      Refusal::kUnsupportedCodec);

  // A chunk cut short: in a body, then in a header.
  EXPECT_EQ(
      plan(chunk.substr(0, chunk.size() - 1), codec, 100).refusal,
      Refusal::kSizeMismatch);
  EXPECT_EQ(
      plan(chunk.substr(0, 3), codec, 100).refusal, Refusal::kMalformedHeader);
  // Bytes behind the last page.
  EXPECT_EQ(
      plan(chunk + std::string(1, '\x7f'), codec, 100).refusal,
      Refusal::kMalformedHeader);
}

TEST(ParquetChunkTranscoderTest, refusals) {
  for (const auto codec : kCodecs) {
    SCOPED_TRACE(codecName(codec));
    refusals(codec);
  }
}

void malformedHeaders(Codec codec) {
  const std::string body = compress(codec, "body");
  const auto size = static_cast<int32_t>(body.size());
  const auto refusal = [&](CompactStruct& header) {
    return plan(header.finish() + body, codec, 1).refusal;
  };
  {
    // The control: a header with every required field.
    CompactStruct header;
    header.i32(1, kDataPage).i32(2, 4).i32(3, size).begin(5).i32(1, 1).end();
    EXPECT_EQ(refusal(header), Refusal::kNone);
  }
  {
    // No compressed_page_size.
    CompactStruct header;
    header.i32(1, kDataPage).i32(2, 4).begin(5).i32(1, 1).end();
    EXPECT_EQ(refusal(header), Refusal::kMalformedHeader);
  }
  {
    // A data page without its data page header.
    CompactStruct header;
    header.i32(1, kDataPage).i32(2, 4).i32(3, size);
    EXPECT_EQ(refusal(header), Refusal::kMalformedHeader);
  }
  {
    // compressed_page_size twice. The second one has a long field header.
    CompactStruct header;
    header.i32(1, kDataPage)
        .i32(2, 4)
        .i32(3, size)
        .raw(
            std::string("\x05\x06", 2) +
                std::string(1, static_cast<char>(size * 2)),
            3);
    header.begin(5).i32(1, 1).end();
    EXPECT_EQ(refusal(header), Refusal::kMalformedHeader);
  }
  {
    // A size field of the wrong type.
    CompactStruct header;
    header.i32(1, kDataPage).i64(2, 4).i32(3, size).begin(5).i32(1, 1).end();
    EXPECT_EQ(refusal(header), Refusal::kMalformedHeader);
  }
  {
    // A negative size.
    CompactStruct header;
    header.i32(1, kDataPage).i32(2, -4).i32(3, size).begin(5).i32(1, 1).end();
    EXPECT_EQ(refusal(header), Refusal::kMalformedHeader);
  }
  {
    // A field of a type the compact protocol does not have.
    CompactStruct header;
    header.i32(1, kDataPage).i32(2, 4).i32(3, size).begin(5).i32(1, 1).end();
    header.raw(std::string(1, '\x4f'), 9);
    EXPECT_EQ(refusal(header), Refusal::kMalformedHeader);
  }
}

TEST(ParquetChunkTranscoderTest, malformedHeaders) {
  for (const auto codec : kCodecs) {
    SCOPED_TRACE(codecName(codec));
    malformedHeaders(codec);
  }
}

// Page headers that are well-formed Thrift but that cuDF's page header parser
// (skip_struct_field() and parse_page_header_fn in page_hdr.cu) does not read
// the way the compact protocol defines. The two parsers disagree about where
// such a header ends, so its chunk keeps its compressed form.
void headersCudfReadsDifferently(Codec codec) {
  const std::string body = compress(codec, "body");
  const auto size = static_cast<int32_t>(body.size());
  // A data page header with 'extra' behind its known fields. 'lastId' is the
  // id of the last field in 'extra'.
  const auto withExtra = [&](std::string_view extra, int lastId) {
    CompactStruct header;
    header.i32(1, kDataPage).i32(2, 4).i32(3, size).begin(5).i32(1, 1).end();
    header.raw(extra, lastId);
    return plan(header.finish() + body, codec, 1).refusal;
  };

  // The control: unknown fields of the kinds cuDF skips the same way, an i32
  // and a list of two i32.
  EXPECT_EQ(withExtra(std::string("\x45\x02", 2), 9), Refusal::kNone);
  EXPECT_EQ(withExtra(std::string("\x49\x25\x02\x04", 4), 9), Refusal::kNone);

  // An empty map: one zero byte, which cuDF takes for the end of the header.
  EXPECT_EQ(
      withExtra(std::string("\x4b\x00", 2), 9), Refusal::kMalformedHeader);
  // A map of i32 to i32 with one entry.
  EXPECT_EQ(
      withExtra(std::string("\x4b\x01\x55\x02\x04", 5), 9),
      Refusal::kMalformedHeader);
  // A uuid.
  EXPECT_EQ(
      withExtra(std::string("\x4d", 1) + std::string(16, '\x11'), 9),
      Refusal::kMalformedHeader);
  // A list of three booleans: a byte per element, which cuDF does not take.
  EXPECT_EQ(
      withExtra(std::string("\x49\x31\x01\x02\x01", 5), 9),
      Refusal::kMalformedHeader);
  // A list of one list of i32.
  EXPECT_EQ(
      withExtra(std::string("\x49\x19\x15\x02", 4), 9),
      Refusal::kMalformedHeader);
  // A set of one map.
  EXPECT_EQ(
      withExtra(std::string("\x4a\x1b\x00", 3), 9), Refusal::kMalformedHeader);

  // A data page that also carries the header struct of another kind of page:
  // cuDF parses each of them into the same page. A dictionary page header
  // (field 7), a data page header V2 (field 8), an index page header
  // (field 6).
  EXPECT_EQ(
      withExtra(std::string("\x2c\x15\x06\x00", 4), 7),
      Refusal::kMalformedHeader);
  EXPECT_EQ(
      withExtra(std::string("\x3c\x15\x02\x45\x0c\x00", 6), 8),
      Refusal::kMalformedHeader);
  EXPECT_EQ(
      withExtra(std::string("\x1c\x00", 2), 6), Refusal::kMalformedHeader);

  {
    // A dictionary page that also carries a data page header.
    CompactStruct dictionary;
    dictionary.i32(1, kDictionaryPage)
        .i32(2, 4)
        .i32(3, size)
        .begin(5)
        .i32(1, 1)
        .end()
        .begin(7)
        .i32(1, 1)
        .i32(2, 0)
        .end();
    CompactStruct data;
    data.i32(1, kDataPage).i32(2, 4).i32(3, size).begin(5).i32(1, 1).end();
    EXPECT_EQ(
        plan(dictionary.finish() + body + data.finish() + body, codec, 1)
            .refusal,
        Refusal::kMalformedHeader);
  }
  {
    // A struct with more fields than a 16-bit field id can count.
    CompactStruct header;
    header.i32(1, kDataPage).i32(2, 4).i32(3, size).begin(5).i32(1, 1);
    // Boolean fields with an id delta of 15 each.
    header.raw(std::string(2'200, '\xf1'), 1 + 15 * 2'200).end();
    EXPECT_EQ(
        plan(header.finish() + body, codec, 1).refusal,
        Refusal::kMalformedHeader);
  }
}

TEST(ParquetChunkTranscoderTest, headersCudfReadsDifferently) {
  for (const auto codec : kCodecs) {
    SCOPED_TRACE(codecName(codec));
    headersCudfReadsDifferently(codec);
  }
}

void longFieldHeaders(Codec codec) {
  // A writer may spell every field header in the long form (a zero id delta
  // and the id as a varint). Such headers are kept byte for byte, except for
  // the dropped crc and the size.
  const std::string plainBody = repeated("long form", 20);
  const auto body = compress(codec, plainBody);
  const auto zigzag = [](int32_t value) {
    std::string out;
    auto encoded = (static_cast<uint32_t>(value) << 1) ^
        static_cast<uint32_t>(value >> 31);
    while (encoded >= 0x80) {
      out.push_back(static_cast<char>((encoded & 0x7f) | 0x80));
      encoded >>= 7;
    }
    out.push_back(static_cast<char>(encoded));
    return out;
  };
  const auto longField = [&](int id, int32_t value) {
    return std::string(1, '\x05') + zigzag(id) + zigzag(value);
  };
  const std::string dataHeader = std::string(1, '\x0c') + zigzag(5) +
      longField(1, 20) + std::string(1, '\0');
  const auto header = [&](int32_t compressedSize, bool withCrc) {
    return longField(1, kDataPage) +
        longField(2, static_cast<int32_t>(plainBody.size())) +
        longField(3, compressedSize) + (withCrc ? longField(4, 99) : "") +
        dataHeader + std::string(1, '\0');
  };
  const auto chunk = header(static_cast<int32_t>(body.size()), true) + body;
  EXPECT_EQ(
      transcode(chunk, codec, 20),
      header(static_cast<int32_t>(plainBody.size()), false) + plainBody);
}

TEST(ParquetChunkTranscoderTest, longFieldHeaders) {
  for (const auto codec : kCodecs) {
    SCOPED_TRACE(codecName(codec));
    longFieldHeaders(codec);
  }
}

void decoderFailures(Codec codec) {
  const TestPage data{
      .type = kDataPage, .body = repeated("payload", 200), .numValues = 200};
  const auto body = compress(codec, data.body);

  {
    // The header promises more bytes than the body decompresses to.
    auto wrong = data;
    wrong.body += "more";
    const auto chunk =
        pageHeader(wrong, static_cast<int32_t>(body.size()), false) + body;
    EXPECT_THAT(
        transcode(chunk, codec, 200),
        testing::AnyOf("<SizeMismatch>", "<DecoderError>"));
  }
  {
    // And fewer.
    auto wrong = data;
    wrong.body.resize(wrong.body.size() - 5);
    const auto chunk =
        pageHeader(wrong, static_cast<int32_t>(body.size()), false) + body;
    EXPECT_THAT(
        transcode(chunk, codec, 200),
        testing::AnyOf("<SizeMismatch>", "<DecoderError>"));
  }
  {
    // A body that is not a stream of the codec.
    const std::string garbage(body.size(), '\xff');
    const auto chunk =
        pageHeader(data, static_cast<int32_t>(garbage.size()), false) + garbage;
    EXPECT_THAT(
        transcode(chunk, codec, 200),
        testing::AnyOf("<SizeMismatch>", "<DecoderError>"));
  }
  {
    // The chunk of another codec.
    const auto other = codec == Codec::kZstd ? Codec::kSnappy : Codec::kZstd;
    const auto chunk = makeChunk(other, {data});
    EXPECT_THAT(
        transcode(chunk, codec, 200),
        testing::AnyOf("<SizeMismatch>", "<DecoderError>"));
  }
}

TEST(ParquetChunkTranscoderTest, decoderFailures) {
  for (const auto codec : kCodecs) {
    SCOPED_TRACE(codecName(codec));
    decoderFailures(codec);
  }
}

void layoutOfOtherBytes(Codec codec) {
  const auto pages = samplePages();
  const auto chunk = makeChunk(codec, pages);
  const auto layout = plan(chunk, codec, numDataValues(pages));
  ASSERT_EQ(layout.refusal, Refusal::kNone);

  // The layout of one chunk over the bytes of another must be refused, not
  // followed out of bounds.
  const std::vector<TestPage> otherPages{
      {.type = kDataPage, .body = repeated("other", 3), .numValues = 3}};
  const auto other = makeChunk(codec, otherPages);
  std::string out(layout.size, '\0');
  EXPECT_NE(
      ParquetChunkTranscoder::transcode(
          reinterpret_cast<const uint8_t*>(other.data()),
          other.size(),
          codec,
          layout,
          reinterpret_cast<uint8_t*>(out.data())),
      Refusal::kNone);

  // A refused layout is passed back.
  const auto refused = plan(chunk, Codec::kLzo, 0);
  EXPECT_EQ(
      ParquetChunkTranscoder::transcode(
          reinterpret_cast<const uint8_t*>(chunk.data()),
          chunk.size(),
          codec,
          refused,
          reinterpret_cast<uint8_t*>(out.data())),
      Refusal::kUnsupportedCodec);
}

TEST(ParquetChunkTranscoderTest, layoutOfOtherBytes) {
  for (const auto codec : kCodecs) {
    SCOPED_TRACE(codecName(codec));
    layoutOfOtherBytes(codec);
  }
}

TEST(ParquetChunkTranscoderTest, refusalNames) {
  std::set<std::string> names;
  for (size_t i = 0; i < ParquetChunkTranscoder::kNumRefusals; ++i) {
    const auto name =
        ParquetChunkTranscoder::refusalName(static_cast<Refusal>(i));
    EXPECT_FALSE(name.empty());
    EXPECT_NE(name, "Unknown");
    names.emplace(name);
  }
  EXPECT_EQ(names.size(), ParquetChunkTranscoder::kNumRefusals);
  EXPECT_EQ(
      ParquetChunkTranscoder::refusalName(
          static_cast<Refusal>(ParquetChunkTranscoder::kNumRefusals)),
      "Unknown");
  EXPECT_EQ(
      ParquetChunkTranscoder::refusalName(Refusal::kDataPageV2), "DataPageV2");
}

TEST(ParquetChunkTranscoderTest, supportedCodecs) {
  // A decoder that is compiled in must be covered by the tests above.
  for (const auto codec :
       {Codec::kZstd, Codec::kSnappy, Codec::kGzip, Codec::kLz4Raw}) {
    SCOPED_TRACE(codecName(codec));
    EXPECT_EQ(ParquetChunkTranscoder::isSupported(codec), canCompress(codec));
  }
  EXPECT_THAT(kCodecs, testing::IsSupersetOf({Codec::kZstd, Codec::kSnappy}));
  EXPECT_TRUE(ParquetChunkTranscoder::isSupported(Codec::kZstd));
  EXPECT_FALSE(ParquetChunkTranscoder::isSupported(Codec::kUncompressed));
  EXPECT_FALSE(ParquetChunkTranscoder::isSupported(Codec::kLzo));
  EXPECT_FALSE(ParquetChunkTranscoder::isSupported(Codec::kBrotli));
  EXPECT_FALSE(ParquetChunkTranscoder::isSupported(Codec::kLz4));
}

} // namespace
} // namespace facebook::velox::cudf_velox::connector::hive
