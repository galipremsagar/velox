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

#include <optional>
#include <vector>

#include "velox/common/base/CompareFlags.h"
#include "velox/common/base/IdentityProjection.h"
#include "velox/exec/sort/PrefixSortEncoder.h"
#include "velox/type/Type.h"

namespace facebook::velox::exec {

/// The layout of an entry of normalized keys. Each entry holds:
/// 1. The normalized keys, each at its offset, padded to a multiple of
///    kAlignment bytes.
/// 2. A pointer to the row of the container the keys come from.
///
/// The keys are normalized in order, up to the first key that does not
/// normalize or does not fit. A string key may be normalized only up to a
/// prefix of its values.
struct NormalizedKeyLayout {
  /// Normalized keys are padded to a multiple of this many bytes, so they
  /// compare word by word.
  static constexpr int32_t kAlignment = 8;

  /// Number of bytes of an entry: the normalized keys, padding included, and
  /// the row pointer.
  uint64_t entrySize{0};

  /// Number of bytes of the normalized keys of an entry, padding included.
  uint32_t normalizedBufferSize{0};

  uint32_t numNormalizedKeys{0};

  /// Number of sort keys, normalized or not.
  uint32_t numKeys{0};

  /// CompareFlags of all sort keys.
  std::vector<CompareFlags> compareFlags;

  /// Whether at least one key is normalized. Same as 'numNormalizedKeys != 0'.
  bool hasNormalizedKeys{false};

  /// Whether at least one key is not normalized.
  bool hasNonNormalizedKey{false};

  /// The first key to compare in the container when the normalized keys of
  /// two entries tie: 'numNormalizedKeys - 1' if the last normalized key holds
  /// only a prefix of its values, 'numNormalizedKeys' otherwise.
  uint32_t firstTieBreakKey{0};

  /// Whether each normalized key has a byte for null.
  std::vector<bool> normalizedKeyHasNullByte;

  /// Offset of each normalized key in an entry.
  std::vector<uint32_t> keyOffsets;

  /// Number of bytes of each normalized key.
  std::vector<uint32_t> encodeSizes;

  /// The encoder of each normalized key.
  std::vector<prefixsort::PrefixSortEncoder> encoders;

  /// Number of bytes that pad the normalized keys to a multiple of kAlignment.
  int32_t numPaddingBytes{0};

  static NormalizedKeyLayout generate(
      const std::vector<TypePtr>& types,
      const std::vector<bool>& columnHasNulls,
      const std::vector<CompareFlags>& compareFlags,
      uint32_t maxNormalizedKeySize,
      uint32_t maxStringPrefixLength,
      const std::vector<std::optional<uint32_t>>& maxStringLengths);

  /// Optimizes the order of sort key columns to maximize the number of
  /// normalized keys. This only applies to uses that do not need a total
  /// order, such as the spill sort of hash aggregation.
  /// 'keyColumnProjections' maps the original key column order to the
  /// channels of 'rowType'. Reorders 'keyColumnProjections' by the encoded
  /// size of each key column type, smaller first.
  static void optimizeSortKeysOrder(
      const RowTypePtr& rowType,
      std::vector<IdentityProjection>& keyColumnProjections);
};

} // namespace facebook::velox::exec
