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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {

/// Why a column chunk has no key sketch, or why a build of sketches ended
/// without a result. A chunk without a sketch is always read.
enum class KeySketchRefusal : uint8_t {
  kNone = 0,
  /// The column is repeated or nested: its pages carry repetition levels or
  /// definition levels above 1.
  kNestedColumn,
  kDataPageV2,
  kIndexPage,
  kUnknownPageType,
  /// A page header does not parse or misses a required field.
  kMalformedHeader,
  /// A page of a chunk that is said to be uncompressed has a compressed size
  /// other than its uncompressed size.
  kCompressedPage,
  /// The pages do not add up to the chunk, or the values of a page do not
  /// add up to the page.
  kSizeMismatch,
  /// The data pages hold another number of values than the footer says.
  kValueCountMismatch,
  /// The values and NULLs found differ from the row count of the row group,
  /// or the NULLs found differ from the null count of the footer.
  kRowCountMismatch,
  /// A data page whose values are neither PLAIN nor dictionary indexes.
  kUnsupportedEncoding,
  /// Definition levels in another encoding than RLE.
  kUnsupportedLevelEncoding,
  /// The definition levels of a page do not decode to its number of values.
  kMalformedLevels,
  /// A dictionary page that is not the first page of the chunk, or a second
  /// one.
  kMisplacedDictionary,
  /// A page of dictionary indexes in a chunk without a dictionary page.
  kMissingDictionary,
  /// The decompressed chunk is larger than the limit of a build.
  kTooLarge,
  /// No host decoder for the codec of the chunk.
  kUnsupportedCodec,
  /// The chunk was not decompressed for another reason: the decoder failed,
  /// or the chunk has a form that is never decompressed on the host.
  kNotDecompressed,
  /// The bytes of the chunk could not be read. Not a property of the file:
  /// the build is tried again.
  kReadError,
  /// The builder was shut down while the build ran.
  kShutdown,
};

/// Number of KeySketchRefusal values.
inline constexpr size_t kNumKeySketchRefusals = 20;

// Counters are kept in arrays of that size, indexed by the enumerator.
static_assert(
    static_cast<size_t>(KeySketchRefusal::kShutdown) + 1 ==
    kNumKeySketchRefusals);

/// Returns a short CamelCase name of 'refusal' for logs and metric names.
std::string_view keySketchRefusalName(KeySketchRefusal refusal);

/// Holds the set of the values of one column chunk as a split-block bloom
/// filter in the layout of the Parquet format: 256-bit blocks of eight 32-bit
/// words, one bit set per word, the block picked by the upper 32 bits of the
/// hash and the bits by the lower 32. Values are hashed with XXH64, seed 0,
/// over the bytes the file stores for them (a BYTE_ARRAY without its length
/// prefix). A test that answers "no" proves that the value was never
/// inserted: bits are only ever set.
///
/// The number of blocks follows the number of keys and need not be a power
/// of two. The format allows that; Arrow, parquet-mr and the Velox class in
/// velox/dwio/parquet/common size their own filters to a power of two and
/// Arrow refuses to read any other, so a sketch is for this engine only.
///
/// Not thread-safe while values are inserted. Immutable afterwards.
class KeySketch {
 public:
  static constexpr uint32_t kBytesPerBlock{32};

  /// The limit the Parquet readers put on one bloom filter.
  static constexpr uint32_t kMaxBytes{128U << 20};

  /// Returns the hash of a value: XXH64 with seed 0 over its bytes as they
  /// are, with no trimming, case folding or normalization.
  static uint64_t hash(std::string_view value);

  /// Returns the bytes of a sketch for 'numKeys' values at 'bitsPerKey':
  /// whole blocks, at least one and at most kMaxBytes. A 'bitsPerKey' that
  /// is zero, negative or not a number gives one block, which makes nearly
  /// every test positive and so skips next to nothing.
  static uint32_t numBytesFor(uint64_t numKeys, double bitsPerKey);

  /// Creates an empty sketch of numBytesFor('numKeys', 'bitsPerKey') bytes.
  KeySketch(uint64_t numKeys, double bitsPerKey);

  /// Adds the values with the hashes 'hashes'.
  void insert(std::span<const uint64_t> hashes);

  /// Returns false only when no inserted value has the hash 'hash'.
  bool mayContain(uint64_t hash) const;

  /// Returns false only when none of 'hashes' is the hash of an inserted
  /// value.
  bool mayContainAny(std::span<const uint64_t> hashes) const;

  uint32_t numBytes() const {
    return numBlocks_ * kBytesPerBlock;
  }

  /// Returns the bitset, numBytes() long, as a Parquet file stores the
  /// bitset of a bloom filter.
  const uint8_t* data() const {
    return reinterpret_cast<const uint8_t*>(words_.data());
  }

 private:
  static constexpr uint32_t kWordsPerBlock{8};

  // The block of 'hash'. The multiply-shift needs the number of blocks below
  // 2^32, which kMaxBytes guarantees.
  size_t blockIndex(uint64_t hash) const {
    return static_cast<size_t>(((hash >> 32) * numBlocks_) >> 32);
  }

  const uint32_t numBlocks_;
  std::vector<uint32_t> words_;
};

/// The sketch of one row group of a column and what it must agree on with
/// the footer of the file it is used for.
struct RowGroupKeySketch {
  /// File offset of the row group as the readers define it: the first page
  /// of its first column chunk.
  int64_t fileOffset{0};
  /// Rows of the row group.
  int64_t numRows{0};
  /// Compressed bytes of the sketched column chunk.
  int64_t chunkCompressedBytes{0};
  /// Rows whose value is NULL. They are not in the sketch.
  int64_t numNulls{0};
  /// Why 'sketch' is null.
  KeySketchRefusal refusal{KeySketchRefusal::kNone};
  /// Null when the builder made no sketch for the row group. Such a row
  /// group is always read.
  std::shared_ptr<const KeySketch> sketch;
};

/// The sketches of one column of one version of a file, one per row group of
/// the file, in the order of the footer.
struct FileColumnKeySketch {
  std::vector<RowGroupKeySketch> rowGroups;

  /// Returns the host bytes held, for the bound of the cache.
  uint64_t bytes() const;
};

/// Returns whether row group 'rowGroup' of 'file' can hold no row whose value
/// is one of the values with the hashes 'literalHashes'. False when the row
/// group has no sketch, when 'literalHashes' is empty and when any of the
/// values may be in the row group. NULLs are not in a sketch: the caller's
/// filter must not pass a NULL.
bool keySketchRulesOut(
    const FileColumnKeySketch& file,
    size_t rowGroup,
    std::span<const uint64_t> literalHashes);

} // namespace facebook::velox::cudf_velox::connector::hive
