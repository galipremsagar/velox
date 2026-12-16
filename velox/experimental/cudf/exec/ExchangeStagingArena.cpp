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

#include "velox/experimental/cudf/exec/ExchangeStagingArena.h"

#include "velox/common/base/Exceptions.h"

#include <cuda_runtime.h>

#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <iterator>

namespace facebook::velox::cudf_velox {

HostRangeAllocator::HostRangeAllocator(size_t bytes, size_t granule)
    : granule_(granule),
      regionBytes_(granule == 0 ? 0 : bytes / granule * granule) {
  VELOX_CHECK_GT(granule_, 0);
  if (regionBytes_ > 0) {
    free_.emplace(0, regionBytes_);
  }
}

std::optional<HostRangeAllocator::Range> HostRangeAllocator::allocate(
    size_t bytes) {
  if (bytes > regionBytes_) {
    return std::nullopt;
  }
  // At least one granule, so that every range has an offset of its own.
  const size_t size =
      std::max<size_t>(1, (bytes + granule_ - 1) / granule_) * granule_;
  for (auto it = free_.begin(); it != free_.end(); ++it) {
    if (it->second < size) {
      continue;
    }
    const size_t offset = it->first;
    const size_t rest = it->second - size;
    free_.erase(it);
    if (rest > 0) {
      free_.emplace(offset + size, rest);
    }
    used_.emplace(offset, size);
    usedBytes_ += size;
    return Range{offset, size};
  }
  return std::nullopt;
}

void HostRangeAllocator::free(size_t offset) {
  const auto used = used_.find(offset);
  VELOX_CHECK(
      used != used_.end(), "Not the offset of a range in use: {}", offset);
  size_t size = used->second;
  used_.erase(used);
  usedBytes_ -= size;

  // The free range behind this one, then the one before it.
  auto next = free_.lower_bound(offset);
  if (next != free_.end() && offset + size == next->first) {
    size += next->second;
    next = free_.erase(next);
  }
  if (next != free_.begin()) {
    const auto previous = std::prev(next);
    if (previous->first + previous->second == offset) {
      previous->second += size;
      return;
    }
  }
  free_.emplace(offset, size);
}

namespace {

// The bytes configure() set for the arena of the process.
std::atomic<int64_t>& processArenaBytes() {
  static std::atomic<int64_t> bytes{0};
  return bytes;
}

} // namespace

// static
void ExchangeStagingArena::configure(int64_t bytes) {
  processArenaBytes().store(std::max<int64_t>(bytes, 0));
}

// static
ExchangeStagingArena& ExchangeStagingArena::instance() {
  static auto* const arena = new ExchangeStagingArena(
      static_cast<size_t>(processArenaBytes().load()));
  return *arena;
}

ExchangeStagingArena::ExchangeStagingArena(size_t bytes)
    : configuredBytes_(bytes / kGranuleBytes * kGranuleBytes) {}

ExchangeStagingArena::~ExchangeStagingArena() {
  if (region_ != nullptr) {
    (void)cudaFreeHost(region_);
  }
}

void ExchangeStagingArena::pinRegionLocked() {
  pinAttempted_ = true;
  if (configuredBytes_ == 0) {
    return;
  }
  const auto start = std::chrono::steady_clock::now();
  void* region{nullptr};
  if (cudaHostAlloc(&region, configuredBytes_, cudaHostAllocDefault) !=
      cudaSuccess) {
    (void)cudaGetLastError();
    LOG(WARNING) << "ExchangeStagingArena: could not pin "
                 << (configuredBytes_ >> 20)
                 << " MiB of host memory; the exchange gathers its pages in "
                 << "pageable memory";
    return;
  }
  region_ = static_cast<uint8_t*>(region);
  ranges_.emplace(configuredBytes_, kGranuleBytes);
  const auto millis = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now() - start)
                          .count();
  LOG(INFO) << "ExchangeStagingArena: pinned " << (configuredBytes_ >> 20)
            << " MiB of host memory in " << millis << " ms";
}

ExchangeStagingArena::Buffer ExchangeStagingArena::allocate(size_t bytes) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!pinAttempted_) {
    pinRegionLocked();
  }
  if (!ranges_.has_value()) {
    return {};
  }
  const auto range = ranges_->allocate(bytes);
  if (!range.has_value()) {
    ++numRefusals_;
    return {};
  }
  ++numAllocations_;
  peakUsedBytes_ = std::max<int64_t>(
      peakUsedBytes_, static_cast<int64_t>(ranges_->usedBytes()));
  return {region_ + range->offset, range->bytes};
}

void ExchangeStagingArena::free(uint8_t* data) noexcept {
  if (data == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  try {
    VELOX_CHECK(ranges_.has_value(), "The arena has no region");
    VELOX_CHECK(data >= region_, "Not a buffer of the arena");
    ranges_->free(static_cast<size_t>(data - region_));
  } catch (const std::exception& e) {
    // A pointer the arena did not hand out. The range it may belong to stays
    // in use: handing it out again could give one buffer to two batches.
    LOG(ERROR) << "ExchangeStagingArena: " << e.what();
  }
}

ExchangeStagingArena::Counters ExchangeStagingArena::counters() const {
  std::lock_guard<std::mutex> lock(mutex_);
  Counters counters;
  counters.numAllocations = numAllocations_;
  counters.numRefusals = numRefusals_;
  counters.peakUsedBytes = peakUsedBytes_;
  if (ranges_.has_value()) {
    counters.usedBytes = static_cast<int64_t>(ranges_->usedBytes());
    counters.regionBytes = static_cast<int64_t>(ranges_->regionBytes());
  }
  return counters;
}

} // namespace facebook::velox::cudf_velox
