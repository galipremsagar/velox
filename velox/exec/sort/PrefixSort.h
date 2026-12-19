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

#include <folly/CancellationToken.h>

#include <optional>
#include <span>

#include "velox/common/base/PrefixSortConfig.h"
#include "velox/exec/Operator.h"
#include "velox/exec/RowContainer.h"
#include "velox/exec/sort/NormalizedKeyLayout.h"
#include "velox/exec/sort/PrefixSortAlgorithm.h"

namespace facebook::velox::exec {

namespace detail {
/// Throws once a sort is cancelled. A sort calls tick() on every comparison,
/// and tick() checks the token once every kCheckInterval calls.
class CancellationChecker {
 public:
  static constexpr uint32_t kCheckInterval{1 << 16};

  explicit CancellationChecker(const folly::CancellationToken& token)
      : token_{token} {}

  FOLLY_ALWAYS_INLINE void tick() {
    if (FOLLY_UNLIKELY(--countdown_ == 0)) {
      countdown_ = kCheckInterval;
      if (FOLLY_UNLIKELY(token_.isCancellationRequested())) {
        VELOX_USER_FAIL("Task cancelled");
      }
    }
  }

 private:
  const folly::CancellationToken& token_;
  uint32_t countdown_{kCheckInterval};
};
} // namespace detail

/// Sorts rows of a RowContainer by keys normalized into a buffer of fixed-size
/// entries. The layout decides which keys are normalized: the rest are
/// compared in the container when the normalized keys tie.
class PrefixSort {
 public:
  /// 'sortLayout' must normalize at least one key, and outlive the PrefixSort.
  PrefixSort(
      const RowContainer* rowContainer,
      const NormalizedKeyLayout& sortLayout,
      memory::MemoryPool* pool);

  /// Same as RowSorter with 'config'. Kept for the callers that do not use
  /// RowSorter yet.
  static void sort(
      const RowContainer* rowContainer,
      const std::vector<CompareFlags>& compareFlags,
      const velox::common::PrefixSortConfig& config,
      memory::MemoryPool* pool,
      std::span<char*> rows,
      const folly::CancellationToken& cancellationToken = {});

  /// Same as RowSorter::maxRequiredBytes() with 'config'. Kept for the
  /// callers that do not use RowSorter yet.
  static uint64_t maxRequiredBytes(
      const RowContainer* rowContainer,
      const std::vector<CompareFlags>& compareFlags,
      const velox::common::PrefixSortConfig& config,
      memory::MemoryPool* pool);

  /// The runtime stats name collected for prefix sort.
  /// The number of prefix sort keys.
  static constexpr std::string_view kNumPrefixSortKeys{"numPrefixSortKeys"};

  /// Sorts 'rows', pointers to rows of the container:
  /// 1. Writes the normalized keys and the row pointer of each row into one
  ///    entry of a contiguous buffer.
  /// 2. Sorts the entries, comparing the normalized keys word by word and
  ///    the remaining keys in the container on ties.
  /// 3. Writes the row pointers back to 'rows' in entry order.
  /// Throws if 'cancellationToken' is cancelled during the sort.
  void sort(
      std::span<char*> rows,
      const folly::CancellationToken& cancellationToken = {});

  /// Returns the most bytes sort() allocates to sort all rows of the
  /// container: the entry buffer and the swap buffer.
  uint64_t maxRequiredBytes() const;

 private:
  int compareAllNormalizedKeys(char* left, char* right);

  int comparePartNormalizedKeys(char* left, char* right);

  void extractRowAndEncodePrefixKeys(char* row, char* prefixBuffer);

  // Return the row address refenence in the prefix encoded buffer.
  FOLLY_ALWAYS_INLINE char*& getRowAddrFromPrefixBuffer(
      char* prefixBuffer) const {
    return *reinterpret_cast<char**>(
        prefixBuffer + sortLayout_.normalizedBufferSize);
  }

  const RowContainer* const rowContainer_;
  const NormalizedKeyLayout& sortLayout_;
  memory::MemoryPool* const pool_;
};
} // namespace facebook::velox::exec
