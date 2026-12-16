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
#include <string_view>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {

/// Rewrites a compressed Parquet column chunk as the same chunk with
/// uncompressed pages, on the host: every page keeps its header and gets its
/// body decompressed. A reader that is told the chunk's codec is UNCOMPRESSED
/// then decodes the result without a decompression step.
///
/// Only DATA_PAGE (V1) and DICTIONARY_PAGE are rewritten. A chunk that holds
/// anything else, or that fails any check, is refused as a whole and stays as
/// it is. In a rewritten page header, compressed_page_size is set to
/// uncompressed_page_size and the optional crc field is dropped (it covered
/// the compressed bytes); every other field keeps its bytes and its place.
///
/// A field that PageHeader does not define is kept byte for byte when cuDF's
/// page header parser skips it by the rules of the Thrift compact protocol:
/// a boolean, an integer, a double, a binary, a struct of such fields, and a
/// list or set of integers, doubles, binaries or structs. A header with a
/// field of any other kind (a map, a uuid, a list or set of booleans, lists,
/// sets, maps or uuids), or with the header struct of another kind of page
/// beside its own, is refused: cuDF would not read it the way it is
/// rewritten here.
///
/// Depends on the C++ standard library and the host codec libraries only, so
/// that it also builds outside of Velox.
class ParquetChunkTranscoder {
 public:
  /// Values of the Parquet CompressionCodec enum.
  enum class Codec : int32_t {
    kUncompressed = 0,
    kSnappy = 1,
    kGzip = 2,
    kLzo = 3,
    kBrotli = 4,
    kLz4 = 5,
    kZstd = 6,
    kLz4Raw = 7,
  };

  /// Why a chunk is left as it is.
  enum class Refusal : uint8_t {
    kNone = 0,
    /// The chunk's codec is UNCOMPRESSED already.
    kUncompressed,
    /// No host decoder for the chunk's codec in this build.
    kUnsupportedCodec,
    /// The chunk has no bytes or no data page.
    kEmptyChunk,
    kDataPageV2,
    kIndexPage,
    kUnknownPageType,
    /// A page header does not parse, misses a required field, repeats one,
    /// or holds a field cuDF's page header parser reads differently.
    kMalformedHeader,
    /// The page sizes do not add up to the chunk, or a page decompresses to
    /// another size than its header says.
    kSizeMismatch,
    /// The data pages hold another number of values than the chunk's
    /// metadata says.
    kValueCountMismatch,
    /// A data page without bytes, which cuDF's page header check rejects.
    kEmptyDataPage,
    /// A dictionary page that is not the chunk's first page.
    kMisplacedDictionary,
    /// The rewritten chunk would not fit a cache entry (2 GiB).
    kTooLarge,
    /// The host decoder failed on a page.
    kDecoderError,
    /// The footer's offsets or its offset index disagree with the pages.
    /// Set by the caller that holds the footer, not by this class.
    kMetadataMismatch,
    /// The cache has no room for the rewritten chunk. Set by the caller.
    kNoCacheSpace,
  };

  /// Number of Refusal values.
  static constexpr size_t kNumRefusals = 16;

  /// Returns a short CamelCase name of 'refusal' for logs and metric names.
  static std::string_view refusalName(Refusal refusal);

  /// One page of a chunk, before and after the rewrite. Offsets count from
  /// the first byte of the chunk to the first byte of the page header.
  struct Page {
    bool dictionary{false};
    /// num_values of the page header.
    int32_t numValues{0};
    uint64_t sourceOffset{0};
    uint32_t sourceHeaderSize{0};
    /// compressed_page_size of the source header.
    uint32_t sourceBodySize{0};
    uint64_t offset{0};
    uint32_t headerSize{0};
    /// uncompressed_page_size of the source header.
    uint32_t bodySize{0};

    /// Bytes of the rewritten page, header included.
    uint64_t size() const {
      return static_cast<uint64_t>(headerSize) + bodySize;
    }

    /// Bytes of the source page, header included.
    uint64_t sourceSize() const {
      return static_cast<uint64_t>(sourceHeaderSize) + sourceBodySize;
    }
  };

  /// Encodings from the nested V1 DataPageHeader. Reading these fields is
  /// optional and independent of the normal decompression path.
  struct Encodings {
    int32_t values{-1};
    int32_t definition{-1};
    int32_t repetition{-1};
    bool operator==(const Encodings&) const = default;
  };

  /// header points to page.headerSize bytes of a decompressed data page.
  static bool readEncodings(
      const uint8_t* header,
      const Page& page,
      Encodings& encodings) noexcept;

  /// The pages of a chunk and the size of its rewritten form.
  struct Layout {
    Refusal refusal{Refusal::kNone};
    /// Bytes of the rewritten chunk.
    uint64_t size{0};
    /// Pages in file order: the dictionary page first when there is one.
    std::vector<Page> pages;

    bool ok() const {
      return refusal == Refusal::kNone;
    }

    bool hasDictionary() const {
      return !pages.empty() && pages.front().dictionary;
    }

    /// Bytes of the rewritten dictionary page, header included, or 0.
    uint64_t dictionarySize() const {
      return hasDictionary() ? pages.front().size() : 0;
    }

    /// Bytes of the source dictionary page, header included, or 0.
    uint64_t sourceDictionarySize() const {
      return hasDictionary() ? pages.front().sourceSize() : 0;
    }

    size_t numDataPages() const {
      return pages.size() - (hasDictionary() ? 1 : 0);
    }
  };

  /// Returns whether this build can decompress 'codec' on the host.
  static bool isSupported(Codec codec);

  /// Parses the page headers of the compressed column chunk
  /// [chunk, chunk + size) and returns where each page goes in the rewritten
  /// chunk. Decompresses nothing. 'numValues' is num_values of the chunk's
  /// metadata. The result's refusal says why the chunk cannot be rewritten.
  static Layout
  plan(const uint8_t* chunk, size_t size, Codec codec, int64_t numValues);

  /// Writes the rewritten chunk to [out, out + layout.size). 'layout' must
  /// come from plan() over the same bytes and codec. Returns kNone on
  /// success; on any other value the bytes of 'out' are unspecified. Safe to
  /// call from several threads.
  static Refusal transcode(
      const uint8_t* chunk,
      size_t size,
      Codec codec,
      const Layout& layout,
      uint8_t* out);

  /// Returns the layout of a chunk that transcode() wrote: the same pages
  /// plan() returned for its source, with the source fields describing the
  /// rewritten chunk itself. Refuses a chunk whose pages are not all
  /// uncompressed V1 data or dictionary pages with equal compressed and
  /// uncompressed sizes.
  static Layout describe(const uint8_t* chunk, size_t size, int64_t numValues);
};

} // namespace facebook::velox::cudf_velox::connector::hive
