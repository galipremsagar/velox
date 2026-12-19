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
#include "velox/exec/sort/NormalizedKeyLayout.h"

#include <algorithm>
#include <climits>

using namespace facebook::velox::exec::prefixsort;

namespace facebook::velox::exec {

namespace {

FOLLY_ALWAYS_INLINE int32_t alignmentPadding(int32_t size, int32_t alignment) {
  const auto extra = size % alignment;
  return extra == 0 ? 0 : alignment - extra;
}

} // namespace

// static.
NormalizedKeyLayout NormalizedKeyLayout::generate(
    const std::vector<TypePtr>& types,
    const std::vector<bool>& columnHasNulls,
    const std::vector<CompareFlags>& compareFlags,
    uint32_t maxNormalizedKeySize,
    uint32_t maxStringPrefixLength,
    const std::vector<std::optional<uint32_t>>& maxStringLengths) {
  const uint32_t numKeys = types.size();
  std::vector<bool> normalizedKeyHasNullByte;
  normalizedKeyHasNullByte.reserve(numKeys);
  std::vector<uint32_t> keyOffsets;
  keyOffsets.reserve(numKeys);
  std::vector<uint32_t> encodeSizes;
  encodeSizes.reserve(numKeys);
  std::vector<PrefixSortEncoder> encoders;
  encoders.reserve(numKeys);

  // Calculate encoders and key offsets, and stop the loop if a key that
  // cannot be normalized is encountered or only partial data of a key is
  // normalized.
  uint32_t normalizedKeySize{0};
  uint32_t numNormalizedKeys{0};

  bool lastPrefixKeyPartial{false};
  for (auto i = 0; i < numKeys; ++i) {
    const std::optional<uint32_t> encodedSize = PrefixSortEncoder::encodedSize(
        types[i]->kind(),
        maxStringLengths[i].has_value()
            ? std::min(maxStringLengths[i].value(), maxStringPrefixLength)
            : maxStringPrefixLength,
        columnHasNulls[i]);
    if (!encodedSize.has_value() ||
        normalizedKeySize + encodedSize.value() > maxNormalizedKeySize) {
      break;
    }
    keyOffsets.push_back(normalizedKeySize);
    encoders.push_back({compareFlags[i].ascending, compareFlags[i].nullsFirst});
    encodeSizes.push_back(encodedSize.value());
    normalizedKeyHasNullByte.push_back(columnHasNulls[i]);
    normalizedKeySize += encodedSize.value();
    ++numNormalizedKeys;
    if ((types[i]->kind() == TypeKind::VARCHAR ||
         types[i]->kind() == TypeKind::VARBINARY) &&
        (!maxStringLengths[i].has_value() ||
         maxStringPrefixLength < maxStringLengths[i].value())) {
      lastPrefixKeyPartial = true;
      break;
    }
  }

  const auto numPaddingBytes = alignmentPadding(normalizedKeySize, kAlignment);
  normalizedKeySize += numPaddingBytes;

  return NormalizedKeyLayout{
      .entrySize = normalizedKeySize + sizeof(char*),
      .normalizedBufferSize = normalizedKeySize,
      .numNormalizedKeys = numNormalizedKeys,
      .numKeys = numKeys,
      .compareFlags = compareFlags,
      .hasNormalizedKeys = numNormalizedKeys != 0,
      .hasNonNormalizedKey = numNormalizedKeys < numKeys,
      .firstTieBreakKey =
          lastPrefixKeyPartial ? numNormalizedKeys - 1 : numNormalizedKeys,
      .normalizedKeyHasNullByte = std::move(normalizedKeyHasNullByte),
      .keyOffsets = std::move(keyOffsets),
      .encodeSizes = std::move(encodeSizes),
      .encoders = std::move(encoders),
      .numPaddingBytes = numPaddingBytes,
  };
}

// static.
void NormalizedKeyLayout::optimizeSortKeysOrder(
    const RowTypePtr& rowType,
    std::vector<IdentityProjection>& keyColumnProjections) {
  std::vector<std::optional<uint32_t>> encodedKeySizes(
      rowType->size(), std::nullopt);
  for (const auto& projection : keyColumnProjections) {
    // Set maxStringPrefixLength to UINT_MAX - 1 to ensure VARCHAR columns are
    // placed after all other supported types and before un-supported types.
    encodedKeySizes[projection.inputChannel] = PrefixSortEncoder::encodedSize(
        rowType->childAt(projection.inputChannel)->kind(), UINT_MAX - 1, true);
  }

  std::sort(
      keyColumnProjections.begin(),
      keyColumnProjections.end(),
      [&](const IdentityProjection& lhs, const IdentityProjection& rhs) {
        const auto& lhsEncodedSize = encodedKeySizes[lhs.inputChannel];
        const auto& rhsEncodedSize = encodedKeySizes[rhs.inputChannel];
        if (lhsEncodedSize.has_value() && !rhsEncodedSize.has_value()) {
          return true;
        }
        if (!lhsEncodedSize.has_value() && rhsEncodedSize.has_value()) {
          return false;
        }
        if (lhsEncodedSize.has_value() && rhsEncodedSize.has_value()) {
          if (lhsEncodedSize.value() < rhsEncodedSize.value()) {
            return true;
          }
          if (lhsEncodedSize.value() > rhsEncodedSize.value()) {
            return false;
          }
        }
        // Tie breaks with the original key column order.
        return lhs.outputChannel < rhs.outputChannel;
      });
}

} // namespace facebook::velox::exec
