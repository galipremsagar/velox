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

#include "velox/experimental/cudf/connectors/hive/ParquetPageSplitter.h"

#include <algorithm>
#include <bit>
#include <limits>
#include <span>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {

using Transcoder = ParquetChunkTranscoder;
using Options = ParquetPageSplitter::Options;
using Result = ParquetPageSplitter::Result;
using Bytes = std::vector<uint8_t>;
using View = std::span<const uint8_t>;
using Values = std::span<const uint32_t>;

// Parquet physical types and encodings, as serialized in the footer/header.
constexpr int32_t kBoolean = 0;
constexpr int32_t kByteArray = 6;
constexpr int32_t kPlain = 0;
constexpr int32_t kPlainDictionary = 2;
constexpr int32_t kRle = 3;
constexpr int32_t kRleDictionary = 8;

// Limit scratch memory for highly compressed runs, and the number of page
// descriptors a small target could otherwise create. These are fast-path
// limits only. Falling back leaves the original decompressed chunk intact.
constexpr size_t kMaxPageRows = 4U << 20;
constexpr size_t kMaxPages = 65536;
constexpr size_t kMaxBytes = std::numeric_limits<int32_t>::max();

bool supported(const Options& opts) {
  return opts.maxRepetitionLevel == 0 &&
      (opts.maxDefinitionLevel == 0 || opts.maxDefinitionLevel == 1) &&
      opts.physicalType >= 0 && opts.physicalType <= 7 &&
      (opts.physicalType != 7 || opts.typeLength > 0);
}

uint32_t load32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
      (static_cast<uint32_t>(p[2]) << 16) |
      (static_cast<uint32_t>(p[3]) << 24);
}

bool readRunHeader(View& input, uint32_t& value) {
  value = 0;
  for (unsigned shift = 0; shift <= 28 && !input.empty(); shift += 7) {
    const uint8_t byte = input.front();
    input = input.subspan(1);
    if (shift == 28 && byte > 15) {
      return false;
    }
    value |= static_cast<uint32_t>(byte & 127) << shift;
    if ((byte & 128) == 0) {
      return value >= 2; // Never accept a run of length zero.
    }
  }
  return false;
}

void writeVarint(Bytes& out, uint32_t value) {
  while (value >= 128) {
    out.push_back(static_cast<uint8_t>(value | 128));
    value >>= 7;
  }
  out.push_back(static_cast<uint8_t>(value));
}

// Decode a bounded stream of definition levels or dictionary indices. A
// packed group is always eight values, with padding only at the very end.
bool decodeHybrid(
    View input,
    unsigned width,
    size_t count,
    std::vector<uint32_t>& out) {
  if (width > 32 || count > kMaxPageRows) {
    return false;
  }
  out.reserve(count);
  const uint64_t mask = (uint64_t{1} << width) - 1;
  while (out.size() < count) {
    uint32_t header;
    if (!readRunHeader(input, header)) {
      return false;
    }
    const size_t n = header >> 1;
    const size_t left = count - out.size();
    if ((header & 1) == 0) {
      const size_t bytes = (width + 7) / 8;
      if (n > left || bytes > input.size()) {
        return false;
      }
      uint32_t value = 0;
      for (size_t i = 0; i < bytes; ++i) {
        value |= static_cast<uint32_t>(input[i]) << (8 * i);
      }
      if (value > mask) {
        return false;
      }
      input = input.subspan(bytes);
      out.insert(out.end(), n, value);
      continue;
    }
    if (n > (left + 7) / 8 || n * width > input.size()) {
      return false;
    }
    uint64_t buffer = 0;
    unsigned bits = 0;
    size_t pos = 0;
    for (size_t i = 0; i < std::min(n * 8, left); ++i) {
      while (bits < width) {
        buffer |= static_cast<uint64_t>(input[pos++]) << bits;
        bits += 8;
      }
      out.push_back(static_cast<uint32_t>(buffer & mask));
      buffer >>= width;
      bits -= width;
    }
    input = input.subspan(n * width);
  }
  return input.empty();
}

// Only the last literal run of a page may end in a padded group.
void writeLiterals(Bytes& out, unsigned width, Values values) {
  if (values.empty()) {
    return;
  }
  const auto groups = static_cast<uint32_t>((values.size() + 7) / 8);
  writeVarint(out, (groups << 1) | 1);
  const size_t begin = out.size();
  uint64_t buffer = 0;
  unsigned bits = 0;
  for (const auto value : values) {
    buffer |= static_cast<uint64_t>(value) << bits;
    bits += width;
    while (bits >= 8) {
      out.push_back(static_cast<uint8_t>(buffer));
      buffer >>= 8;
      bits -= 8;
    }
  }
  if (bits) {
    out.push_back(static_cast<uint8_t>(buffer));
  }
  out.resize(begin + static_cast<size_t>(groups) * width, 0);
}

// A session ID can repeat thousands of times between short stretches of
// different IDs. Keep literal groups whole up to the next long repetition.
// After an RLE run the next literal starts a fresh group of eight.
void encodeHybrid(
    Bytes& out,
    unsigned width,
    Values values,
    size_t maxRepeat = kMaxPageRows) {
  const size_t start = out.size();
  size_t literal = 0;
  size_t pos = 0;
  while (pos < values.size()) {
    size_t end = pos + 1;
    while (end < values.size() && values[end] == values[pos]) {
      ++end;
    }
    if (end - pos < 8 && !(pos == 0 && end == values.size())) {
      pos += 8;
      continue;
    }
    writeLiterals(out, width, values.subspan(literal, pos - literal));
    while (pos < end) {
      const size_t n = std::min(end - pos, maxRepeat);
      writeVarint(out, static_cast<uint32_t>(n) << 1);
      for (unsigned i = 0; i < width; i += 8) {
        out.push_back(static_cast<uint8_t>(values[pos] >> i));
      }
      pos += n;
    }
    literal = pos;
  }
  writeLiterals(out, width, values.subspan(literal));

  // Frequent short repetitions can cost more than one packed run, in
  // particular for one-bit definition levels. Never exceed that encoding.
  const size_t groups = (values.size() + 7) / 8;
  const size_t packedBytes =
      groups * width + (std::bit_width(2 * groups + 1) + 6) / 7;
  if (out.size() - start > packedBytes) {
    out.resize(start);
    writeLiterals(out, width, values);
  }
}

// The V1 header contains just the required i32 fields (compact delta 1,
// zigzag varint) and field 5 (delta 2, struct). No old statistics or CRC.
void writeHeader(
    Bytes& out,
    uint32_t rows,
    uint32_t bytes,
    const Transcoder::Encodings& enc) {
  auto field = [&](uint32_t value) {
    out.push_back(0x15);
    writeVarint(out, value << 1);
  };
  field(0); // DATA_PAGE
  field(bytes);
  field(bytes);
  out.push_back(0x2c);
  field(rows);
  field(static_cast<uint32_t>(enc.values));
  field(static_cast<uint32_t>(enc.definition));
  field(static_cast<uint32_t>(enc.repetition));
  out.push_back(0);
  out.push_back(0);
}

enum class Status { kOk, kUnsupported, kMalformed };

struct Data {
  Transcoder::Encodings encoding;
  std::vector<uint32_t> levels; // Empty for required columns.
  std::vector<uint32_t> indices;
  std::vector<uint32_t> offsets; // Boundaries of PLAIN byte arrays.
  View plain;
  unsigned storedWidth{0};
  unsigned indexWidth{0};
  size_t valueCount{0};
  size_t stride{0};
  bool boolean{false};

  size_t defined(size_t first, size_t rows) const {
    if (levels.empty()) {
      return rows;
    }
    const auto piece = Values(levels).subspan(first, rows);
    return static_cast<size_t>(std::count(piece.begin(), piece.end(), 1U));
  }

  // For BOOLEAN, all interior boundaries fall on a byte boundary.
  View slice(size_t first, size_t count) const {
    if (boolean) {
      return plain.subspan(first / 8, (count + 7) / 8);
    }
    if (offsets.empty()) {
      return plain.subspan(first * stride, count * stride);
    }
    return plain.subspan(
        offsets[first], offsets[first + count] - offsets[first]);
  }
};

Status decode(
    const uint8_t* chunk,
    const Transcoder::Page& page,
    const Options& opts,
    int32_t dictionarySize,
    Data& result) {
  const auto* header = chunk + page.offset;
  auto& enc = result.encoding;
  if (!Transcoder::readEncodings(header, page, enc)) {
    return Status::kMalformed;
  }
  const bool dictionary =
      enc.values == kPlainDictionary || enc.values == kRleDictionary;
  if ((enc.values != kPlain && !dictionary) ||
      (opts.maxDefinitionLevel == 1 && enc.definition != kRle) ||
      page.numValues <= 0 || static_cast<size_t>(page.numValues) > kMaxPageRows) {
    return Status::kUnsupported;
  }
  View payload(header + page.headerSize, page.bodySize);
  const size_t rows = static_cast<size_t>(page.numValues);
  if (opts.maxDefinitionLevel == 1) {
    if (payload.size() < 4) {
      return Status::kMalformed;
    }
    const size_t length = load32(payload.data());
    if (length > payload.size() - 4 ||
        !decodeHybrid(payload.subspan(4, length), 1, rows, result.levels)) {
      return Status::kMalformed;
    }
    payload = payload.subspan(4 + length);
  }
  const size_t count = result.defined(0, rows);
  result.valueCount = count;
  if (dictionary) {
    if (dictionarySize < 0 || (count > 0 && payload.empty())) {
      return Status::kMalformed;
    }
    if (!payload.empty()) {
      result.storedWidth = payload.front();
      result.indexWidth = result.storedWidth;
      payload = payload.subspan(1);
    }
    if (!decodeHybrid(payload, result.indexWidth, count, result.indices) ||
        std::any_of(result.indices.begin(), result.indices.end(), [&](auto i) {
          return i >= static_cast<uint32_t>(dictionarySize);
        })) {
      return Status::kMalformed;
    }
    // cuDF's string prescan reads a byte even for zero-width repeated
    // values and uses a 32-bit shift for the mask. Its packed path reads
    // at most four bytes per index, including the leading partial byte.
    // Preserve common widths, normalize uncommon ones by value, and
    // leave genuinely wide indices on their original path.
    if (result.indexWidth == 0 || result.indexWidth > 24) {
      const uint32_t largest = result.indices.empty()
          ? 0
          : *std::max_element(result.indices.begin(), result.indices.end());
      result.indexWidth =
          std::max(1U, static_cast<unsigned>(std::bit_width(largest)));
      if (result.indexWidth > 24) {
        return Status::kUnsupported;
      }
    }
    return Status::kOk;
  }
  result.plain = payload;
  if (opts.physicalType == kByteArray) {
    if (count > payload.size() / 4) {
      return Status::kMalformed;
    }
    auto& offsets = result.offsets;
    offsets.reserve(count + 1);
    offsets.push_back(0);
    size_t pos = 0;
    for (size_t i = 0; i < count; ++i) {
      if (payload.size() - pos < 4) {
        return Status::kMalformed;
      }
      const size_t length = load32(payload.data() + pos);
      pos += 4;
      if (length > payload.size() - pos) {
        return Status::kMalformed;
      }
      pos += length;
      offsets.push_back(static_cast<uint32_t>(pos));
    }
    return pos == payload.size() ? Status::kOk : Status::kMalformed;
  }
  if (opts.physicalType == kBoolean) {
    result.boolean = true;
    return payload.size() == (count + 7) / 8 ? Status::kOk : Status::kMalformed;
  }
  // INT32, INT64, INT96, FLOAT, DOUBLE and FIXED_LEN_BYTE_ARRAY.
  constexpr size_t kWidths[] = {0, 4, 8, 12, 4, 8, 0};
  result.stride = opts.physicalType == 7
      ? static_cast<size_t>(opts.typeLength)
      : kWidths[opts.physicalType];
  return payload.size() % result.stride == 0 &&
          payload.size() / result.stride == count
      ? Status::kOk
      : Status::kMalformed;
}

// Find the last legal cut at or before the target. BOOLEAN needs a whole
// number of bytes of present values, except in the final piece.
size_t pieceRows(
    const Data& page,
    size_t row,
    size_t remaining,
    size_t target) {
  size_t rows = std::min(remaining, target);
  if (!page.boolean || rows == remaining) {
    return rows;
  }
  if (page.levels.empty()) {
    return std::min(remaining, std::max(size_t{8}, rows & ~size_t{7}));
  }
  size_t count = page.defined(row, rows);
  while (rows > 0 && count % 8 != 0) {
    count -= page.levels[row + --rows];
  }
  if (rows != 0) {
    return rows;
  }
  do {
    count += page.levels[row + rows++];
  } while (rows < remaining && count % 8 != 0);
  return rows;
}

bool appendPieces(
    const Data& page,
    const Transcoder::Page& original,
    size_t target,
    size_t maxRepeat,
    Result& result) {
  Bytes prefix;
  const size_t total = static_cast<size_t>(original.numValues);
  size_t bodyBytes = 0;
  const size_t start = result.bytes.size();
  size_t pieces = 0;
  size_t row = 0;
  size_t value = 0;
  while (row < total) {
    const size_t rows = pieceRows(page, row, total - row, target);
    if (rows == total) {
      // A BOOLEAN page with no interior byte boundary.
      return false;
    }
    ++pieces;
    if (result.stats.piecesWritten + pieces > kMaxPages) {
      result.bytes.resize(start);
      return false;
    }
    const size_t count = page.defined(row, rows);
    prefix.clear();
    if (!page.levels.empty()) {
      prefix.resize(4);
      encodeHybrid(prefix, 1, Values(page.levels).subspan(row, rows));
      const auto length = static_cast<uint32_t>(prefix.size() - 4);
      for (unsigned i = 0; i != 4; ++i) {
        prefix[i] = static_cast<uint8_t>(length >> (8 * i));
      }
    }
    View plain;
    if (page.encoding.values == kPlain) {
      plain = page.slice(value, count);
    } else {
      // Include the width byte even when every row in a piece is NULL.
      prefix.push_back(static_cast<uint8_t>(page.indexWidth));
      encodeHybrid(
          prefix,
          page.indexWidth,
          Values(page.indices).subspan(value, count),
          maxRepeat);
    }
    const size_t body = prefix.size() + plain.size();
    bodyBytes += body;
    // 8 fields (at most 6 bytes each), two stops and one struct marker.
    if (body == 0 || body + 51 > kMaxBytes - result.bytes.size()) {
      result.bytes.resize(start);
      return false;
    }
    writeHeader(
        result.bytes,
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(body),
        page.encoding);
    result.bytes.insert(result.bytes.end(), prefix.begin(), prefix.end());
    if (!plain.empty()) {
      result.bytes.insert(result.bytes.end(), plain.begin(), plain.end());
    }
    row += rows;
    value += count;
  }
  // A split adds framing and possibly one padded group per stream at
  // each cut. Keep a more compact source page if recoding costs more.
  const size_t extraLevels = page.levels.empty() ? 0 : 4 + 4 + 1;
  const size_t extraIndices =
      page.encoding.values == kPlain ? 0 : 1 + 4 + page.indexWidth;
  if (bodyBytes > original.bodySize +
          (pieces - 1) * (extraLevels + extraIndices)) {
    result.bytes.resize(start);
    return false;
  }
  ++result.stats.pagesSplit;
  result.stats.piecesWritten += pieces;
  return true;
}

bool sameLayout(
    const Transcoder::Layout& a,
    const Transcoder::Layout& b) {
  if (!a.ok() || !b.ok() || a.size != b.size ||
      a.pages.size() != b.pages.size()) {
    return false;
  }
  for (size_t i = 0; i < a.pages.size(); ++i) {
    const auto& x = a.pages[i];
    const auto& y = b.pages[i];
    if (x.offset != y.offset || x.headerSize != y.headerSize ||
        x.bodySize != y.bodySize || x.numValues != y.numValues ||
        x.dictionary != y.dictionary) {
      return false;
    }
  }
  return true;
}

int64_t totalRows(const Transcoder::Layout& layout) {
  int64_t count = 0;
  for (const auto& page : layout.pages) {
    if (!page.dictionary) {
      count += page.numValues;
    }
  }
  return count;
}

bool verifyPieces(
    View input,
    const Transcoder::Layout& original,
    const Result& result,
    const Options& opts) {
  const View output(result.bytes);
  const auto& pieces = result.layout.pages;
  size_t next = 0;
  const int32_t dictionarySize =
      original.hasDictionary() ? original.pages.front().numValues : -1;
  for (const auto& page : original.pages) {
    if (next >= pieces.size()) {
      return false;
    }
    const auto& first = pieces[next];
    if (first.dictionary != page.dictionary) {
      return false;
    }
    if (first.numValues == page.numValues) {
      // This also checks the dictionary page and any opaque encoding.
      if (!std::ranges::equal(
              input.subspan(page.offset, page.size()),
              output.subspan(first.offset, first.size()))) {
        return false;
      }
      ++next;
      continue;
    }
    Data source;
    if (page.dictionary ||
        decode(input.data(), page, opts, dictionarySize, source) != Status::kOk) {
      return false;
    }
    const size_t rows = static_cast<size_t>(page.numValues);
    size_t row = 0;
    size_t value = 0;
    while (row < rows) {
      if (next >= pieces.size()) {
        return false;
      }
      const auto& piece = pieces[next++];
      Data decoded;
      if (piece.dictionary || piece.numValues <= 0 ||
          static_cast<size_t>(piece.numValues) > rows - row ||
          decode(output.data(), piece, opts, dictionarySize, decoded) !=
              Status::kOk ||
          decoded.encoding != source.encoding) {
        return false;
      }
      const size_t length = static_cast<size_t>(piece.numValues);
      if (!source.levels.empty() &&
          !std::ranges::equal(
              Values(source.levels).subspan(row, length), decoded.levels)) {
        return false;
      }
      const size_t count = decoded.valueCount;
      if (count > source.valueCount - value) {
        return false;
      }
      if (source.encoding.values == kPlain) {
        if ((source.boolean && value % 8 != 0) ||
            !std::ranges::equal(source.slice(value, count), decoded.plain)) {
          return false;
        }
      } else if (source.indexWidth != decoded.storedWidth ||
                 !std::ranges::equal(
                     Values(source.indices).subspan(value, count),
                     decoded.indices)) {
        return false;
      }
      row += length;
      value += count;
    }
    if (value != source.valueCount) {
      return false;
    }
  }
  return next == pieces.size();
}

Result fallback(bool verifyFailure = false) {
  Result result;
  result.stats.fallbacks = 1;
  result.stats.verifyFailures = verifyFailure ? 1 : 0;
  return result;
}

} // namespace

ParquetPageSplitter::Result ParquetPageSplitter::split(
    const uint8_t* data,
    size_t size,
    const ParquetChunkTranscoder::Layout& layout,
    const Options& options) noexcept {
  if (!options.targetRows) {
    return {};
  }
  try {
    if (!data || !layout.ok() || size == 0 || size > kMaxBytes ||
        layout.size != size || layout.pages.size() > kMaxPages) {
      return fallback();
    }
    Result result;
    if (!supported(options)) {
      result.stats.keptUnsupported = layout.numDataPages();
      return result;
    }
    const int64_t rows = totalRows(layout);
    if (!sameLayout(layout, Transcoder::describe(data, size, rows))) {
      return fallback();
    }
    const int32_t dictionarySize =
        layout.hasDictionary() ? layout.pages.front().numValues : -1;
    // cuDF totalDictEntriesSize multiplies run length by string length
    // in signed 32-bit arithmetic. A string cannot exceed its dictionary
    // page body. Cap the product without another walk of the dictionary.
    const size_t maxRepeat = layout.hasDictionary() &&
            (options.physicalType == kByteArray || options.physicalType == 7)
        ? kMaxBytes / std::max<uint32_t>(1, layout.pages.front().bodySize)
        : kMaxPageRows;
    // Defer copying even the first byte until a split is possible.
    size_t copiedThrough = 0;
    for (const auto& page : layout.pages) {
      if (page.dictionary) {
        continue;
      }
      if (static_cast<uint32_t>(page.numValues) <= options.targetRows) {
        ++result.stats.keptSmall;
        continue;
      }
      Data decoded;
      const auto status = decode(data, page, options, dictionarySize, decoded);
      if (status != Status::kOk) {
        if (status == Status::kMalformed) {
          ++result.stats.keptMalformed;
        } else {
          ++result.stats.keptUnsupported;
        }
        continue;
      }
      if (result.bytes.empty()) {
        result.bytes.reserve(size + std::min(kMaxBytes - size, size_t{8192}));
      }
      if (page.offset - copiedThrough > kMaxBytes - result.bytes.size()) {
        return fallback();
      }
      result.bytes.insert(
          result.bytes.end(), data + copiedThrough, data + page.offset);
      copiedThrough = page.offset;
      if (appendPieces(decoded, page, options.targetRows, maxRepeat, result)) {
        copiedThrough += page.size();
      } else {
        ++result.stats.keptUnsupported;
      }
    }
    if (result.stats.pagesSplit == 0) {
      result.bytes.clear();
      return result;
    }
    if (size - copiedThrough > kMaxBytes - result.bytes.size()) {
      return fallback();
    }
    result.bytes.insert(
        result.bytes.end(), data + copiedThrough, data + size);
    result.layout = Transcoder::describe(
        result.bytes.data(), result.bytes.size(), rows);
    if (!result.layout.ok() || result.layout.pages.size() > kMaxPages) {
      return fallback();
    }
    if (options.verify && !verify(data, size, result, options)) {
      return fallback(true);
    }
    return result;
  } catch (...) {
    return fallback();
  }
}

bool ParquetPageSplitter::verify(
    const uint8_t* data,
    size_t size,
    const Result& result,
    const Options& options) noexcept {
  try {
    if (!data || size == 0 || size > kMaxBytes || !supported(options) ||
        !result.changed() || result.bytes.size() > kMaxBytes ||
        result.layout.pages.size() > kMaxPages) {
      return false;
    }
    const int64_t rows = totalRows(result.layout);
    const auto source = Transcoder::describe(data, size, rows);
    return source.ok() &&
        sameLayout(
            result.layout,
            Transcoder::describe(
                result.bytes.data(), result.bytes.size(), rows)) &&
        verifyPieces(View(data, size), source, result, options);
  } catch (...) {
    return false;
  }
}

} // namespace facebook::velox::cudf_velox::connector::hive
