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
#include "velox/exec/sort/PrefixSort.h"

#include "velox/exec/sort/RowSorter.h"

using namespace facebook::velox::exec::prefixsort;

namespace facebook::velox::exec {

namespace {

template <typename T>
FOLLY_ALWAYS_INLINE void encodeRowColumn(
    const NormalizedKeyLayout& layout,
    column_index_t index,
    const RowColumn& rowColumn,
    char* row,
    char* prefixBuffer) {
  std::optional<T> value;
  if (!layout.normalizedKeyHasNullByte[index] ||
      !RowContainer::isNullAt(row, rowColumn)) {
    value = *(reinterpret_cast<T*>(row + rowColumn.offset()));
  } else {
    value = std::nullopt;
  }
  layout.encoders[index].encode(
      value,
      prefixBuffer + layout.keyOffsets[index],
      layout.encodeSizes[index],
      layout.normalizedKeyHasNullByte[index]);
}

FOLLY_ALWAYS_INLINE void extractRowColumnToPrefix(
    TypeKind typeKind,
    const NormalizedKeyLayout& layout,
    uint32_t index,
    const RowColumn& rowColumn,
    char* row,
    char* prefixBuffer) {
  switch (typeKind) {
    case TypeKind::SMALLINT: {
      encodeRowColumn<int16_t>(layout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::INTEGER: {
      encodeRowColumn<int32_t>(layout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::BIGINT: {
      encodeRowColumn<int64_t>(layout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::REAL: {
      encodeRowColumn<float>(layout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::DOUBLE: {
      encodeRowColumn<double>(layout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::TIMESTAMP: {
      encodeRowColumn<Timestamp>(layout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::HUGEINT: {
      encodeRowColumn<int128_t>(layout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::VARCHAR:
      [[fallthrough]];
    case TypeKind::VARBINARY: {
      encodeRowColumn<StringView>(layout, index, rowColumn, row, prefixBuffer);
      return;
    }
    default:
      VELOX_UNSUPPORTED(
          "prefix-sort does not support type kind: {}",
          TypeKindName::toName(typeKind));
  }
}

FOLLY_ALWAYS_INLINE void bitsSwapByWord(uint64_t* address, int32_t bytes) {
  while (bytes != 0) {
    *address = __builtin_bswap64(*address);
    ++address;
    bytes -= NormalizedKeyLayout::kAlignment;
  }
}

FOLLY_ALWAYS_INLINE int
compareByWord(uint64_t* left, uint64_t* right, int32_t bytes) {
  while (bytes != 0) {
    if (*left == *right) {
      ++left;
      ++right;
      bytes -= NormalizedKeyLayout::kAlignment;
      continue;
    }
    if (*left > *right) {
      return 1;
    } else {
      return -1;
    }
  }
  return 0;
}

} // namespace

FOLLY_ALWAYS_INLINE int PrefixSort::compareAllNormalizedKeys(
    char* left,
    char* right) {
  return compareByWord(
      (uint64_t*)left, (uint64_t*)right, sortLayout_.normalizedBufferSize);
}

FOLLY_ALWAYS_INLINE int PrefixSort::comparePartNormalizedKeys(
    char* left,
    char* right) {
  int result = compareAllNormalizedKeys(left, right);
  if (result != 0) {
    return result;
  }

  // If prefixes are equal, compare the remaining sort keys with rowContainer.
  char* leftRow = getRowAddrFromPrefixBuffer(left);
  char* rightRow = getRowAddrFromPrefixBuffer(right);
  for (auto i = sortLayout_.firstTieBreakKey; i < sortLayout_.numKeys; ++i) {
    result = rowContainer_->compare(
        leftRow, rightRow, i, sortLayout_.compareFlags[i]);
    if (result != 0) {
      return result;
    }
  }
  return result;
}

PrefixSort::PrefixSort(
    const RowContainer* rowContainer,
    const NormalizedKeyLayout& sortLayout,
    memory::MemoryPool* pool)
    : rowContainer_(rowContainer), sortLayout_(sortLayout), pool_(pool) {
  VELOX_CHECK(
      sortLayout_.hasNormalizedKeys,
      "The prefix sort layout must normalize at least one key");
}

void PrefixSort::extractRowAndEncodePrefixKeys(char* row, char* prefixBuffer) {
  for (auto i = 0; i < sortLayout_.numNormalizedKeys; ++i) {
    extractRowColumnToPrefix(
        rowContainer_->keyTypes()[i]->kind(),
        sortLayout_,
        i,
        rowContainer_->columnAt(i),
        row,
        prefixBuffer);
  }

  simd::memset(
      prefixBuffer + sortLayout_.normalizedBufferSize -
          sortLayout_.numPaddingBytes,
      0,
      sortLayout_.numPaddingBytes);

  // When comparing in std::memcmp, each byte is compared. If it is changed to
  // compare every 8 bytes, the number of comparisons will be reduced and the
  // performance will be improved.
  // Use uint64_t compare to implement the above-mentioned comparison of every 8
  // bytes, assuming the system is little-endian, need to reverse bytes for
  // every 8 bytes.
  bitsSwapByWord((uint64_t*)prefixBuffer, sortLayout_.normalizedBufferSize);

  // Set row address.
  getRowAddrFromPrefixBuffer(prefixBuffer) = row;
}

// static.
void PrefixSort::sort(
    const RowContainer* rowContainer,
    const std::vector<CompareFlags>& compareFlags,
    const velox::common::PrefixSortConfig& config,
    memory::MemoryPool* pool,
    std::span<char*> rows,
    const folly::CancellationToken& cancellationToken) {
  RowSorter(
      rowContainer,
      {.compareFlags = compareFlags, .prefixSortConfig = config},
      pool)
      .sort(rows, cancellationToken);
}

// static.
uint64_t PrefixSort::maxRequiredBytes(
    const RowContainer* rowContainer,
    const std::vector<CompareFlags>& compareFlags,
    const velox::common::PrefixSortConfig& config,
    memory::MemoryPool* pool) {
  return RowSorter(
             rowContainer,
             {.compareFlags = compareFlags, .prefixSortConfig = config},
             pool)
      .maxRequiredBytes();
}

uint64_t PrefixSort::maxRequiredBytes() const {
  const auto numRows = rowContainer_->numRows();
  const auto numPages =
      memory::AllocationTraits::numPages(numRows * sortLayout_.entrySize);
  // Prefix data size + swap buffer size.
  return memory::AllocationTraits::pageBytes(numPages) +
      pool_->preferredSize(
          checkedPlus<size_t>(
              sortLayout_.entrySize, AlignedBuffer::kPaddedSize)) +
      2 * pool_->alignment();
}

void PrefixSort::sort(
    std::span<char*> rows,
    const folly::CancellationToken& cancellationToken) {
  // Fewer than two rows are in order, and no buffer can be allocated for no
  // rows.
  if (rows.size() < 2) {
    return;
  }

  const auto numRows = rows.size();
  const auto entrySize = sortLayout_.entrySize;
  memory::ContiguousAllocation prefixBufferAlloc;
  // Allocates prefix sort buffer.
  {
    const auto numPages =
        memory::AllocationTraits::numPages(numRows * entrySize);
    pool_->allocateContiguous(numPages, prefixBufferAlloc);
  }
  char* prefixBuffer = prefixBufferAlloc.data<char>();
  const auto checkCancellation = [&](size_t row) {
    static constexpr size_t kCancellationCheckRowInterval{1 << 16};
    if (cancellationToken.canBeCancelled() &&
        row % kCancellationCheckRowInterval == 0 &&
        FOLLY_UNLIKELY(cancellationToken.isCancellationRequested())) {
      VELOX_USER_FAIL("Task cancelled");
    }
  };

  // Extracts rows, and stores the serialized normalized keys plus the row
  // address (in row container) to prefix sort buffer.
  for (auto i = 0; i < rows.size(); ++i) {
    checkCancellation(i);
    extractRowAndEncodePrefixKeys(rows[i], prefixBuffer + entrySize * i);
  }

  // Sort rows with the normalized prefix keys.
  {
    const auto swapBuffer = AlignedBuffer::allocate<char>(entrySize, pool_);
    PrefixSortRunner sortRunner(entrySize, swapBuffer->asMutable<char>());
    auto* prefixBufferStart = prefixBuffer;
    auto* prefixBufferEnd = prefixBuffer + numRows * entrySize;
    if (sortLayout_.numNormalizedKeys > 0) {
      addThreadLocalRuntimeStat(
          PrefixSort::kNumPrefixSortKeys,
          RuntimeCounter(
              sortLayout_.numNormalizedKeys, RuntimeCounter::Unit::kNone));
    }
    const auto quickSort = [&](auto compare) {
      if (!cancellationToken.canBeCancelled()) {
        sortRunner.quickSort(prefixBufferStart, prefixBufferEnd, compare);
        return;
      }
      detail::CancellationChecker cancellationChecker{cancellationToken};
      sortRunner.quickSort(
          prefixBufferStart, prefixBufferEnd, [&](char* lhs, char* rhs) {
            cancellationChecker.tick();
            return compare(lhs, rhs);
          });
    };
    if (sortLayout_.hasNonNormalizedKey ||
        sortLayout_.firstTieBreakKey < sortLayout_.numNormalizedKeys) {
      quickSort([&](char* lhs, char* rhs) {
        return comparePartNormalizedKeys(lhs, rhs);
      });
    } else {
      quickSort([&](char* lhs, char* rhs) {
        return compareAllNormalizedKeys(lhs, rhs);
      });
    }
  }

  // Output sorted row addresses.
  for (auto i = 0; i < rows.size(); ++i) {
    checkCancellation(i);
    rows[i] = getRowAddrFromPrefixBuffer(prefixBuffer + i * entrySize);
  }
}

} // namespace facebook::velox::exec
