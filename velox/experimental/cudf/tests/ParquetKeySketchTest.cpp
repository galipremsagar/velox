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

#include "velox/experimental/cudf/connectors/hive/ParquetKeySketch.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {

// Ids of the shape of a clip id, all different.
std::string testId(uint64_t i) {
  return "clip-" + std::to_string(i * 2'654'435'761ULL) + "-" +
      std::to_string(i);
}

std::vector<uint64_t> hashesOf(uint64_t first, uint64_t count) {
  std::vector<uint64_t> hashes;
  hashes.reserve(count);
  for (uint64_t i = 0; i < count; ++i) {
    hashes.push_back(KeySketch::hash(testId(first + i)));
  }
  return hashes;
}

std::vector<uint8_t> bitsetOf(const KeySketch& sketch) {
  return std::vector<uint8_t>(sketch.data(), sketch.data() + sketch.numBytes());
}

// A file column of one row group with the sketch of 'hashes'.
FileColumnKeySketch oneRowGroup(const std::vector<uint64_t>& hashes) {
  auto sketch = std::make_shared<KeySketch>(hashes.size(), 26.4);
  sketch->insert(hashes);
  FileColumnKeySketch file;
  file.rowGroups.emplace_back();
  file.rowGroups.back().sketch = std::move(sketch);
  return file;
}

} // namespace

TEST(ParquetKeySketchTest, hashIsXxh64WithSeedZero) {
  // The published vectors of XXH64 with seed 0, the hash of Parquet bloom
  // filters.
  EXPECT_EQ(KeySketch::hash(""), 0xEF46DB3751D8E999ULL);
  EXPECT_EQ(KeySketch::hash("a"), 0xD24EC4F1A98C6E5BULL);
  EXPECT_EQ(KeySketch::hash("abc"), 0x44BC2CF5AD770999ULL);
  // The bytes as they are: no trimming, no case folding, embedded zeros.
  EXPECT_NE(KeySketch::hash("abc "), KeySketch::hash("abc"));
  EXPECT_NE(KeySketch::hash("ABC"), KeySketch::hash("abc"));
  EXPECT_NE(
      KeySketch::hash(std::string("a\0b", 3)), KeySketch::hash("a"));
}

TEST(ParquetKeySketchTest, sizeFollowsTheKeys) {
  // Whole blocks of 32 bytes, rounded up, at least one.
  EXPECT_EQ(KeySketch::numBytesFor(0, 26.4), 32U);
  EXPECT_EQ(KeySketch::numBytesFor(1, 26.4), 32U);
  EXPECT_EQ(KeySketch::numBytesFor(10, 25.6), 32U);
  EXPECT_EQ(KeySketch::numBytesFor(11, 25.6), 64U);
  // A row group of the clip table.
  EXPECT_EQ(KeySketch::numBytesFor(548'599, 26.4), 1'810'400U);
  // The limit of a Parquet bloom filter.
  EXPECT_EQ(KeySketch::numBytesFor(1ULL << 40, 26.4), KeySketch::kMaxBytes);
  EXPECT_EQ(
      KeySketch::numBytesFor(std::numeric_limits<uint64_t>::max(), 1e300),
      KeySketch::kMaxBytes);
  // A size that is no size gives one block: every test is then positive
  // sooner or later and nothing is skipped wrongly.
  EXPECT_EQ(KeySketch::numBytesFor(1'000, 0.0), 32U);
  EXPECT_EQ(KeySketch::numBytesFor(1'000, -1.0), 32U);
  EXPECT_EQ(KeySketch::numBytesFor(1'000, std::nan("")), 32U);
  EXPECT_EQ(KeySketch(1'000, 26.4).numBytes(), 3'328U);
}

TEST(ParquetKeySketchTest, bitsetHasTheParquetLayout) {
  // One block with the keys "a", "b" and "c": the bitset Arrow's
  // parquet::BlockSplitBloomFilter of 32 bytes holds after the same inserts.
  KeySketch sketch(1, 256.0);
  ASSERT_EQ(sketch.numBytes(), 32U);
  const std::vector<uint64_t> hashes{
      KeySketch::hash("a"), KeySketch::hash("b"), KeySketch::hash("c")};
  sketch.insert(hashes);
  EXPECT_THAT(
      bitsetOf(sketch),
      testing::ElementsAreArray(std::vector<uint8_t>{
          0x00, 0x80, 0x04, 0x10, 0x00, 0x00, 0x02, 0x09, 0x83, 0x00, 0x00,
          0x00, 0x02, 0x10, 0x00, 0x01, 0x00, 0x00, 0x0a, 0x20, 0x40, 0x80,
          0x00, 0x01, 0x01, 0x00, 0x80, 0x08, 0x00, 0x20, 0x20, 0x80}));
  // Two blocks: the upper half of the hash picks the block. Arrow's filter of
  // 64 bytes holds the same after the same inserts.
  KeySketch twoBlocks(1, 512.0);
  ASSERT_EQ(twoBlocks.numBytes(), 64U);
  const std::vector<uint64_t> more{
      KeySketch::hash("clip-1"),
      KeySketch::hash("clip-2"),
      KeySketch::hash("")};
  twoBlocks.insert(more);
  EXPECT_THAT(
      bitsetOf(twoBlocks),
      testing::ElementsAreArray(std::vector<uint8_t>{
          0x02, 0x20, 0x00, 0x00, 0x40, 0x20, 0x00, 0x00, 0x00, 0x40, 0x20,
          0x00, 0x20, 0x00, 0x80, 0x00, 0x00, 0x00, 0x50, 0x00, 0x01, 0x00,
          0x10, 0x00, 0x02, 0x00, 0x00, 0x20, 0x08, 0x00, 0x20, 0x00, 0x00,
          0x00, 0x00, 0x20, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02,
          0x00, 0x00, 0x00, 0x10, 0x00, 0x40, 0x00, 0x00, 0x00, 0x00, 0x40,
          0x00, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x40}));
  // Eight bits per key, one in each word of the block.
  for (uint32_t word = 0; word < 8; ++word) {
    uint32_t bits = 0;
    for (uint32_t byte = 0; byte < 4; ++byte) {
      bits |= static_cast<uint32_t>(sketch.data()[word * 4 + byte])
          << (8 * byte);
    }
    EXPECT_LE(std::popcount(bits), 3) << word;
    EXPECT_GE(std::popcount(bits), 1) << word;
  }
}

TEST(ParquetKeySketchTest, neverDeniesAnInsertedValue) {
  for (const double bitsPerKey : {0.01, 1.0, 8.0, 16.9, 26.4, 41.0}) {
    SCOPED_TRACE(bitsPerKey);
    constexpr uint64_t kKeys = 200'000;
    const auto hashes = hashesOf(0, kKeys);
    KeySketch sketch(kKeys, bitsPerKey);
    sketch.insert(hashes);
    uint64_t numDenied = 0;
    for (const auto hash : hashes) {
      numDenied += sketch.mayContain(hash) ? 0 : 1;
    }
    EXPECT_EQ(numDenied, 0U);
    EXPECT_TRUE(sketch.mayContainAny(hashes));
  }
}

TEST(ParquetKeySketchTest, falsePositiveRate) {
  constexpr uint64_t kKeys = 200'000;
  constexpr uint64_t kProbes = 1'000'000;
  const auto probes = hashesOf(kKeys, kProbes);
  const auto rate = [&](double bitsPerKey) {
    KeySketch sketch(kKeys, bitsPerKey);
    sketch.insert(hashesOf(0, kKeys));
    uint64_t numPositive = 0;
    for (const auto hash : probes) {
      numPositive += sketch.mayContain(hash) ? 1 : 0;
    }
    return static_cast<double>(numPositive) / kProbes;
  };
  // 9.9e-5 and 9.9e-4 by the closed form for these sizes.
  EXPECT_GT(rate(26.4), 3e-5);
  EXPECT_LT(rate(26.4), 3e-4);
  EXPECT_GT(rate(16.9), 5e-4);
  EXPECT_LT(rate(16.9), 2e-3);
  // One block for every key: a test says next to nothing.
  EXPECT_GT(rate(0.001), 0.9);
}

TEST(ParquetKeySketchTest, emptySketchDeniesEverything) {
  const KeySketch sketch(0, 26.4);
  EXPECT_FALSE(sketch.mayContain(KeySketch::hash("a")));
  EXPECT_FALSE(sketch.mayContainAny(hashesOf(0, 100)));
  EXPECT_FALSE(sketch.mayContainAny({}));
}

TEST(ParquetKeySketchTest, rulesOutOnlyWhenNoValueCanBeThere) {
  const auto file = oneRowGroup(hashesOf(0, 10'000));

  // A value of the row group, alone and among values that are not there.
  EXPECT_FALSE(keySketchRulesOut(file, 0, hashesOf(17, 1)));
  auto mixed = hashesOf(1'000'000, 150);
  mixed.push_back(KeySketch::hash(testId(9'999)));
  EXPECT_FALSE(keySketchRulesOut(file, 0, mixed));

  // Values that are not there. At 26.4 bits per key one test in 10,000 is
  // positive, so 150 of them rule the row group out in all but one run in
  // 70; these 150 do.
  EXPECT_TRUE(keySketchRulesOut(file, 0, hashesOf(1'000'000, 150)));

  // No values: a caller that failed to translate its filter reads.
  EXPECT_FALSE(keySketchRulesOut(file, 0, {}));
  // A row group the file column has no entry for.
  EXPECT_FALSE(keySketchRulesOut(file, 1, hashesOf(1'000'000, 1)));

  // A row group without a sketch is always read.
  auto without = file;
  without.rowGroups[0].sketch = nullptr;
  without.rowGroups[0].refusal = KeySketchRefusal::kDataPageV2;
  EXPECT_FALSE(keySketchRulesOut(without, 0, hashesOf(1'000'000, 150)));

  // A row group without a value (all NULL, or no rows) holds none.
  FileColumnKeySketch empty;
  empty.rowGroups.emplace_back();
  empty.rowGroups.back().sketch = std::make_shared<KeySketch>(0, 26.4);
  EXPECT_TRUE(keySketchRulesOut(empty, 0, hashesOf(0, 1)));
}

TEST(ParquetKeySketchTest, crowdedSketchRulesNothingOut) {
  // 2,000 keys in one block: nearly every test is positive. The answers are
  // still never wrong, only useless.
  KeySketch crowded(1, 1.0);
  crowded.insert(hashesOf(0, 2'000));
  FileColumnKeySketch file;
  file.rowGroups.emplace_back();
  file.rowGroups.back().sketch = std::make_shared<KeySketch>(crowded);
  EXPECT_FALSE(keySketchRulesOut(file, 0, hashesOf(1'000'000, 150)));
}

TEST(ParquetKeySketchTest, bytesCountTheSketches) {
  FileColumnKeySketch file;
  const auto emptyBytes = file.bytes();
  file.rowGroups.resize(3);
  file.rowGroups[0].sketch = std::make_shared<KeySketch>(1'000, 26.4);
  file.rowGroups[2].sketch = std::make_shared<KeySketch>(10, 26.4);
  EXPECT_GE(file.bytes(), emptyBytes + 3'328 + 64);
  EXPECT_LT(file.bytes(), emptyBytes + 3'328 + 64 + 1'024);
}

TEST(ParquetKeySketchTest, refusalNames) {
  EXPECT_EQ(keySketchRefusalName(KeySketchRefusal::kNone), "None");
  EXPECT_EQ(keySketchRefusalName(KeySketchRefusal::kDataPageV2), "DataPageV2");
  EXPECT_EQ(
      keySketchRefusalName(KeySketchRefusal::kRowCountMismatch),
      "RowCountMismatch");
  // Every reason has a name of its own: the names are metric suffixes.
  std::vector<std::string_view> names;
  for (size_t i = 0; i < kNumKeySketchRefusals; ++i) {
    names.push_back(keySketchRefusalName(static_cast<KeySketchRefusal>(i)));
  }
  EXPECT_THAT(names, testing::Not(testing::Contains("Unknown")));
  std::sort(names.begin(), names.end());
  EXPECT_EQ(std::adjacent_find(names.begin(), names.end()), names.end());
}

} // namespace facebook::velox::cudf_velox::connector::hive
