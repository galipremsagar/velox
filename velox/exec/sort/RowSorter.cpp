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

#include "velox/exec/sort/RowSorter.h"

#include <algorithm>

#include "velox/common/base/RuntimeMetrics.h"
#include "velox/exec/sort/PrefixSort.h"
#include "velox/external/timsort/TimSort.hpp"

namespace facebook::velox::exec {

RowSorter::RowSorter(
    const RowContainer* rowContainer,
    Options options,
    memory::MemoryPool* pool)
    : rowContainer_(rowContainer), options_(std::move(options)), pool_(pool) {
  VELOX_CHECK_EQ(
      rowContainer_->keyTypes().size(), options_.compareFlags.size());
}

namespace {

// Returns true if 'rows' are in the order of 'compareFlags'. Ties may be in any
// order.
bool isSorted(
    const RowContainer& data,
    const std::vector<CompareFlags>& compareFlags,
    std::span<char* const> rows) {
  // Compares rows spread across 'rows' before comparing every neighbor, so
  // that most input that is not in order is rejected after a few comparisons.
  // Any small number works. 10 costs 9 comparisons, which is little next to a
  // sort or a full scan.
  constexpr size_t kNumSamples{10};
  if (rows.size() > kNumSamples) {
    for (size_t i = 1; i < kNumSamples; ++i) {
      if (data.compareRows(
              rows[rows.size() * (i - 1) / kNumSamples],
              rows[rows.size() * i / kNumSamples],
              compareFlags) > 0) {
        return false;
      }
    }
  }

  // Compare every row with the next.
  for (size_t i = 1; i < rows.size(); ++i) {
    if (data.compareRows(rows[i - 1], rows[i], compareFlags) > 0) {
      return false;
    }
  }
  return true;
}

// Returns the layout that normalizes the keys of 'data' within the limits of
// 'config'.
NormalizedKeyLayout makeLayout(
    const RowContainer& data,
    const std::vector<CompareFlags>& compareFlags,
    const common::PrefixSortConfig& config) {
  // Strings are normalized up to their longest value in the container.
  const auto& keyTypes = data.keyTypes();
  std::vector<std::optional<uint32_t>> maxStringLengths;
  maxStringLengths.reserve(keyTypes.size());
  std::vector<bool> columnHasNulls;
  columnHasNulls.reserve(keyTypes.size());
  for (auto i = 0; i < keyTypes.size(); ++i) {
    std::optional<uint32_t> maxStringLength;
    if (keyTypes[i]->kind() == TypeKind::VARBINARY ||
        keyTypes[i]->kind() == TypeKind::VARCHAR) {
      maxStringLength = data.columnStats(i).maxBytes();
    }
    maxStringLengths.emplace_back(maxStringLength);
    columnHasNulls.emplace_back(data.columnHasNulls(i));
  }

  return NormalizedKeyLayout::generate(
      keyTypes,
      columnHasNulls,
      compareFlags,
      config.maxNormalizedKeyBytes,
      config.maxStringPrefixLength,
      maxStringLengths);
}

} // namespace

bool RowSorter::mayNormalizeKeys() const {
  return options_.prefixSortConfig.has_value() &&
      rowContainer_->numRows() >= options_.prefixSortConfig->minNumRows;
}

void RowSorter::sort(
    std::span<char*> rows,
    const folly::CancellationToken& cancellationToken) const {
  // Rows already in order stay as they are.
  if (options_.checkPresorted &&
      isSorted(*rowContainer_, options_.compareFlags, rows)) {
    addThreadLocalRuntimeStat(
        kNumPresortedRows,
        RuntimeCounter(
            static_cast<int64_t>(rows.size()), RuntimeCounter::Unit::kNone));
    return;
  }

  // Fewer than two rows are in order, and prefix sort cannot allocate a buffer
  // for no rows.
  if (rows.size() < 2) {
    return;
  }

  // Normalized keys, when the config allows them and the first key normalizes.
  if (mayNormalizeKeys()) {
    const auto layout = makeLayout(
        *rowContainer_, options_.compareFlags, *options_.prefixSortConfig);
    if (layout.hasNormalizedKeys) {
      PrefixSort(rowContainer_, layout, pool_).sort(rows, cancellationToken);
      return;
    }
  }

  // Otherwise compare rows directly, key by key.
  const auto lessThan = [&](const char* left, const char* right) {
    for (auto i = 0; i < options_.compareFlags.size(); ++i) {
      if (const auto result = rowContainer_->compare(
              left, right, i, options_.compareFlags[i])) {
        return result < 0;
      }
    }
    return false;
  };
  const auto sortRows = [&](const auto& compare) {
    switch (options_.compareAlgorithm) {
      case RowCompareAlgorithm::kStdSort:
        std::sort(rows.begin(), rows.end(), compare);
        return;
      case RowCompareAlgorithm::kTimSort:
        gfx::timsort(rows.begin(), rows.end(), compare);
        return;
    }
    VELOX_UNREACHABLE();
  };
  if (!cancellationToken.canBeCancelled()) {
    sortRows(lessThan);
    return;
  }

  // A sort that can be cancelled checks the token as it compares.
  detail::CancellationChecker cancellationChecker{cancellationToken};
  sortRows([&](const char* left, const char* right) {
    cancellationChecker.tick();
    return lessThan(left, right);
  });
}

uint64_t RowSorter::maxRequiredBytes() const {
  // Only normalized keys need a buffer.
  if (!mayNormalizeKeys()) {
    return 0;
  }
  const auto layout = makeLayout(
      *rowContainer_, options_.compareFlags, *options_.prefixSortConfig);
  if (!layout.hasNormalizedKeys) {
    return 0;
  }
  return PrefixSort(rowContainer_, layout, pool_).maxRequiredBytes();
}

} // namespace facebook::velox::exec
