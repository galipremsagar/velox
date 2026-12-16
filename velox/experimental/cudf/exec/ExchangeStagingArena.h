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
#include <map>
#include <mutex>
#include <optional>
#include <unordered_map>

namespace facebook::velox::cudf_velox {

/// Hands out ranges of one region by first fit and merges a freed range with
/// its free neighbours. Holds no memory: it deals in offsets, so that it is
/// tested without a device. Not thread-safe.
class HostRangeAllocator {
 public:
  /// A range of the region.
  struct Range {
    size_t offset{0};
    size_t bytes{0};
  };

  /// A region of 'bytes' bytes, rounded down to a multiple of 'granule', the
  /// unit every range is a multiple of.
  HostRangeAllocator(size_t bytes, size_t granule);

  /// Returns a free range of at least 'bytes' bytes, the lowest one that is
  /// large enough, or nullopt when no free range is.
  std::optional<Range> allocate(size_t bytes);

  /// Frees the range that allocate() returned at 'offset'.
  void free(size_t offset);

  /// Bytes of the region.
  size_t regionBytes() const {
    return regionBytes_;
  }

  /// Bytes of the ranges in use.
  size_t usedBytes() const {
    return usedBytes_;
  }

  /// Number of free ranges: 1 for a region that is free or in use from its
  /// start without a gap.
  size_t numFreeRanges() const {
    return free_.size();
  }

 private:
  const size_t granule_;
  const size_t regionBytes_;
  // The free ranges by offset, none adjacent to another, and the bytes of the
  // ranges in use by offset.
  std::map<size_t, size_t> free_;
  std::unordered_map<size_t, size_t> used_;
  size_t usedBytes_{0};
};

/// One region of pinned host memory that the exchange operators of the
/// process share for the page bodies of their batches in flight
/// (PrestoPageDecoder). The region is pinned once, by the first allocate(),
/// and never grows: a batch that finds no room is gathered in pageable
/// memory, as every batch was. It is not taken from cuDF's pinned pool, which
/// grows by gigabytes under its lock when it runs out and keeps freed blocks
/// per size class.
///
/// A buffer is a range of the region. The caller frees it only once nothing
/// queued on the device reads it any more, so the next caller may write to it
/// at once. Thread-safe.
class ExchangeStagingArena {
 public:
  /// Every buffer is a multiple of this many bytes, and aligned to it within
  /// the region.
  static constexpr size_t kGranuleBytes{size_t{1} << 20};

  /// A buffer of the arena; 'data' is nullptr when there is none.
  struct Buffer {
    uint8_t* data{nullptr};
    size_t bytes{0};
  };

  /// Counts since construction, and the state now.
  struct Counters {
    /// Buffers handed out, and requests that found no room.
    int64_t numAllocations{0};
    int64_t numRefusals{0};
    /// Bytes of the buffers in use, the most there ever were, and the bytes
    /// of the region (0 before it is pinned or when pinning failed).
    int64_t usedBytes{0};
    int64_t peakUsedBytes{0};
    int64_t regionBytes{0};
  };

  /// Sets the bytes of the region of instance(), 0 for none. Takes effect
  /// only before the first use of instance(): called at startup.
  static void configure(int64_t bytes);

  /// The arena of the process. Never destroyed, so that no CUDA call is made
  /// while the process exits.
  static ExchangeStagingArena& instance();

  /// An arena with a region of 'bytes' bytes, rounded down to a multiple of
  /// kGranuleBytes. Pins nothing yet.
  explicit ExchangeStagingArena(size_t bytes);

  /// Unpins the region. No buffer may be in use.
  ~ExchangeStagingArena();

  ExchangeStagingArena(const ExchangeStagingArena&) = delete;
  ExchangeStagingArena& operator=(const ExchangeStagingArena&) = delete;

  /// Returns a buffer of at least 'bytes' bytes, or one without data when the
  /// region has no free range that large, has no bytes or could not be
  /// pinned. The first call pins the region on the calling thread, which
  /// must have a CUDA context.
  Buffer allocate(size_t bytes);

  /// Returns a buffer of allocate(). The device must not be reading it.
  void free(uint8_t* data) noexcept;

  Counters counters() const;

 private:
  // Pins the region. The caller holds 'mutex_'.
  void pinRegionLocked();

  const size_t configuredBytes_;
  mutable std::mutex mutex_;
  // True once pinning was tried; a failure is not tried again.
  bool pinAttempted_{false};
  uint8_t* region_{nullptr};
  std::optional<HostRangeAllocator> ranges_;
  int64_t numAllocations_{0};
  int64_t numRefusals_{0};
  int64_t peakUsedBytes_{0};
};

} // namespace facebook::velox::cudf_velox
