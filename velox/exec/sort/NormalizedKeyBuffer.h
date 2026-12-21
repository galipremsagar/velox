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

#include "velox/common/memory/Memory.h"
#include "velox/exec/sort/NormalizedKeyLayout.h"

namespace facebook::velox::exec {

/// A contiguous array of entries laid out by a NormalizedKeyLayout, one entry
/// per row: the normalized keys of the row, then the row pointer.
class NormalizedKeyBuffer {
 public:
  /// Allocates entries for 'numRows' rows from 'pool'. Allocates nothing for
  /// no rows. 'layout' must outlive the buffer.
  NormalizedKeyBuffer(
      const NormalizedKeyLayout& layout,
      size_t numRows,
      memory::MemoryPool* pool);

  /// Returns the number of bytes the constructor allocates for 'numRows' rows.
  static uint64_t requiredBytes(
      const NormalizedKeyLayout& layout,
      size_t numRows);

  /// Returns the first entry.
  char* begin() const {
    return entries_;
  }

  /// Returns the end of the last entry.
  char* end() const {
    return entries_ + numRows_ * layout_.entrySize;
  }

  /// Returns entry 'index'.
  char* entryAt(size_t index) const {
    return entries_ + index * layout_.entrySize;
  }

  /// Returns the row pointer stored in 'entry'.
  FOLLY_ALWAYS_INLINE char* rowAt(const char* entry) const {
    return *reinterpret_cast<char* const*>(
        entry + layout_.normalizedBufferSize);
  }

  /// Compares the normalized keys of two entries word by word as unsigned
  /// integers. Returns a negative number, 0 or a positive number if 'left' is
  /// less than, equal to or greater than 'right'.
  FOLLY_ALWAYS_INLINE int compareKeys(const char* left, const char* right)
      const {
    const auto* leftWord = reinterpret_cast<const uint64_t*>(left);
    const auto* rightWord = reinterpret_cast<const uint64_t*>(right);
    uint32_t bytes = layout_.normalizedBufferSize;
    while (bytes != 0) {
      if (*leftWord == *rightWord) {
        ++leftWord;
        ++rightWord;
        bytes -= NormalizedKeyLayout::kAlignment;
        continue;
      }
      if (*leftWord > *rightWord) {
        return 1;
      } else {
        return -1;
      }
    }
    return 0;
  }

 private:
  const NormalizedKeyLayout& layout_;
  const size_t numRows_;
  memory::ContiguousAllocation allocation_;
  char* entries_{nullptr};
};

} // namespace facebook::velox::exec
