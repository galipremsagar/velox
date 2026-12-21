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
#include "velox/exec/sort/KeyNormalizer.h"

#include <string>

#include "velox/common/memory/HashStringAllocator.h"
#include "velox/exec/RowContainer.h"

namespace facebook::velox::exec {

namespace {

// Reads key 'index' of 'row' and encodes it into 'entry'.
template <typename T>
FOLLY_ALWAYS_INLINE void normalizeRowKey(
    const KeyNormalizer& normalizer,
    const NormalizedKeyLayout& layout,
    uint32_t index,
    const RowColumn& rowColumn,
    char* row,
    char* entry) {
  std::optional<T> value;
  if (!layout.normalizedKeyHasNullByte[index] ||
      !RowContainer::isNullAt(row, rowColumn)) {
    value = *(reinterpret_cast<T*>(row + rowColumn.offset()));
  } else {
    value = std::nullopt;
  }
  normalizer.encodeKey(index, value, entry);
}

// Reads string key 'index' of 'row' and encodes it into 'entry'. The encoder
// reads strings as one piece of memory, so the first bytes of a string the
// container stores in pieces are copied into one piece first.
template <>
FOLLY_ALWAYS_INLINE void normalizeRowKey<StringView>(
    const KeyNormalizer& normalizer,
    const NormalizedKeyLayout& layout,
    uint32_t index,
    const RowColumn& rowColumn,
    char* row,
    char* entry) {
  // A null.
  if (layout.normalizedKeyHasNullByte[index] &&
      RowContainer::isNullAt(row, rowColumn)) {
    normalizer.encodeKey<StringView>(index, std::nullopt, entry);
    return;
  }

  // A string inline or in one piece.
  const auto value =
      *reinterpret_cast<const StringView*>(row + rowColumn.offset());
  if (value.isInline() ||
      HashStringAllocator::headerOf(value.data())->size() >= value.size()) {
    normalizer.encodeKey<StringView>(index, value, entry);
    return;
  }

  // A string in pieces: copy as many bytes as the key holds.
  const auto prefixSize =
      std::min<uint32_t>(value.size(), layout.encodeSizes[index]);
  std::string prefix(prefixSize, '\0');
  HashStringAllocator::InputStream stream(
      HashStringAllocator::headerOf(value.data()));
  stream.ByteInputStream::readBytes(prefix.data(), prefixSize);
  normalizer.encodeKey<StringView>(
      index, StringView(prefix.data(), prefixSize), entry);
}

FOLLY_ALWAYS_INLINE void normalizeRowKey(
    TypeKind typeKind,
    const KeyNormalizer& normalizer,
    const NormalizedKeyLayout& layout,
    uint32_t index,
    const RowColumn& rowColumn,
    char* row,
    char* entry) {
  switch (typeKind) {
    case TypeKind::SMALLINT: {
      normalizeRowKey<int16_t>(
          normalizer, layout, index, rowColumn, row, entry);
      return;
    }
    case TypeKind::INTEGER: {
      normalizeRowKey<int32_t>(
          normalizer, layout, index, rowColumn, row, entry);
      return;
    }
    case TypeKind::BIGINT: {
      normalizeRowKey<int64_t>(
          normalizer, layout, index, rowColumn, row, entry);
      return;
    }
    case TypeKind::REAL: {
      normalizeRowKey<float>(normalizer, layout, index, rowColumn, row, entry);
      return;
    }
    case TypeKind::DOUBLE: {
      normalizeRowKey<double>(normalizer, layout, index, rowColumn, row, entry);
      return;
    }
    case TypeKind::TIMESTAMP: {
      normalizeRowKey<Timestamp>(
          normalizer, layout, index, rowColumn, row, entry);
      return;
    }
    case TypeKind::HUGEINT: {
      normalizeRowKey<int128_t>(
          normalizer, layout, index, rowColumn, row, entry);
      return;
    }
    case TypeKind::VARCHAR:
      [[fallthrough]];
    case TypeKind::VARBINARY: {
      normalizeRowKey<StringView>(
          normalizer, layout, index, rowColumn, row, entry);
      return;
    }
    default:
      VELOX_UNSUPPORTED("Cannot normalize keys of type kind: {}", typeKind);
  }
}

} // namespace

void KeyNormalizer::normalizeRows(
    const RowContainer& container,
    std::span<char* const> rows,
    char* entries) const {
  const auto entrySize = layout_.entrySize;
  for (size_t i = 0; i < rows.size(); ++i) {
    char* row = rows[i];
    char* entry = entries + entrySize * i;

    // Encode the normalized keys of the row.
    for (uint32_t key = 0; key < layout_.numNormalizedKeys; ++key) {
      normalizeRowKey(
          container.keyTypes()[key]->kind(),
          *this,
          layout_,
          key,
          container.columnAt(key),
          row,
          entry);
    }
    finishEntry(entry);

    // Store the row pointer after the normalized keys.
    *reinterpret_cast<char**>(entry + layout_.normalizedBufferSize) = row;
  }
}

} // namespace facebook::velox::exec
