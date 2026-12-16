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

#include "velox/common/base/XxHashInline.h"

#include <algorithm>
#include <bit>

namespace facebook::velox::cudf_velox::connector::hive {

// The bitset is kept as host words and handed out as bytes. Both equal the
// Parquet layout on a little-endian host only.
static_assert(
    std::endian::native == std::endian::little,
    "KeySketch needs a little-endian host");

namespace {

// The odd constants of the Parquet split-block bloom filter, one per word of
// a block.
constexpr uint32_t kSalt[8] = {
    0x47b6137bU,
    0x44974d91U,
    0x8824ad5bU,
    0xa2b7289dU,
    0x705495c7U,
    0x2df1424bU,
    0x9efc4947U,
    0x5c6bfb31U,
};

// The bit a key sets in word 'word' of its block.
uint32_t blockMask(uint32_t key, uint32_t word) {
  return UINT32_C(1) << ((key * kSalt[word]) >> 27);
}

} // namespace

std::string_view keySketchRefusalName(KeySketchRefusal refusal) {
  switch (refusal) {
    case KeySketchRefusal::kNone:
      return "None";
    case KeySketchRefusal::kNestedColumn:
      return "NestedColumn";
    case KeySketchRefusal::kDataPageV2:
      return "DataPageV2";
    case KeySketchRefusal::kIndexPage:
      return "IndexPage";
    case KeySketchRefusal::kUnknownPageType:
      return "UnknownPageType";
    case KeySketchRefusal::kMalformedHeader:
      return "MalformedHeader";
    case KeySketchRefusal::kCompressedPage:
      return "CompressedPage";
    case KeySketchRefusal::kSizeMismatch:
      return "SizeMismatch";
    case KeySketchRefusal::kValueCountMismatch:
      return "ValueCountMismatch";
    case KeySketchRefusal::kRowCountMismatch:
      return "RowCountMismatch";
    case KeySketchRefusal::kUnsupportedEncoding:
      return "UnsupportedEncoding";
    case KeySketchRefusal::kUnsupportedLevelEncoding:
      return "UnsupportedLevelEncoding";
    case KeySketchRefusal::kMalformedLevels:
      return "MalformedLevels";
    case KeySketchRefusal::kMisplacedDictionary:
      return "MisplacedDictionary";
    case KeySketchRefusal::kMissingDictionary:
      return "MissingDictionary";
    case KeySketchRefusal::kTooLarge:
      return "TooLarge";
    case KeySketchRefusal::kUnsupportedCodec:
      return "UnsupportedCodec";
    case KeySketchRefusal::kNotDecompressed:
      return "NotDecompressed";
    case KeySketchRefusal::kReadError:
      return "ReadError";
    case KeySketchRefusal::kShutdown:
      return "Shutdown";
  }
  return "Unknown";
}

uint64_t KeySketch::hash(std::string_view value) {
  return XXH64(value.data(), value.size(), 0);
}

uint32_t KeySketch::numBytesFor(uint64_t numKeys, double bitsPerKey) {
  constexpr uint64_t kMaxBlocks = kMaxBytes / kBytesPerBlock;
  constexpr double kBitsPerBlock = 8.0 * kBytesPerBlock;
  // Also true for a value that is not a number, for which the cast below
  // would be undefined.
  if (!(bitsPerKey > 0.0)) {
    return kBytesPerBlock;
  }
  const double bits = static_cast<double>(numKeys) * bitsPerKey;
  if (bits >= kBitsPerBlock * static_cast<double>(kMaxBlocks)) {
    return kMaxBytes;
  }
  auto numBlocks = static_cast<uint64_t>(bits / kBitsPerBlock);
  if (static_cast<double>(numBlocks) * kBitsPerBlock < bits) {
    ++numBlocks;
  }
  numBlocks = std::clamp<uint64_t>(numBlocks, 1, kMaxBlocks);
  return static_cast<uint32_t>(numBlocks * kBytesPerBlock);
}

KeySketch::KeySketch(uint64_t numKeys, double bitsPerKey)
    : numBlocks_(numBytesFor(numKeys, bitsPerKey) / kBytesPerBlock),
      words_(static_cast<size_t>(numBlocks_) * kWordsPerBlock, 0) {}

void KeySketch::insert(std::span<const uint64_t> hashes) {
  for (const auto hash : hashes) {
    uint32_t* block = &words_[blockIndex(hash) * kWordsPerBlock];
    const auto key = static_cast<uint32_t>(hash);
    for (uint32_t word = 0; word < kWordsPerBlock; ++word) {
      block[word] |= blockMask(key, word);
    }
  }
}

bool KeySketch::mayContain(uint64_t hash) const {
  const uint32_t* block = &words_[blockIndex(hash) * kWordsPerBlock];
  const auto key = static_cast<uint32_t>(hash);
  for (uint32_t word = 0; word < kWordsPerBlock; ++word) {
    if ((block[word] & blockMask(key, word)) == 0) {
      return false;
    }
  }
  return true;
}

bool KeySketch::mayContainAny(std::span<const uint64_t> hashes) const {
  return std::any_of(hashes.begin(), hashes.end(), [&](uint64_t hash) {
    return mayContain(hash);
  });
}

uint64_t FileColumnKeySketch::bytes() const {
  uint64_t total = sizeof(FileColumnKeySketch) +
      rowGroups.capacity() * sizeof(RowGroupKeySketch);
  for (const auto& rowGroup : rowGroups) {
    if (rowGroup.sketch != nullptr) {
      total += sizeof(KeySketch) + rowGroup.sketch->numBytes();
    }
  }
  return total;
}

bool keySketchRulesOut(
    const FileColumnKeySketch& file,
    size_t rowGroup,
    std::span<const uint64_t> literalHashes) {
  // A filter without a literal would rule out every row group here; a caller
  // that failed to translate its filter must read, not skip.
  if (literalHashes.empty() || rowGroup >= file.rowGroups.size()) {
    return false;
  }
  const auto& sketch = file.rowGroups[rowGroup].sketch;
  return sketch != nullptr && !sketch->mayContainAny(literalHashes);
}

} // namespace facebook::velox::cudf_velox::connector::hive
