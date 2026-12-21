/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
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

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace facebook::nimble {

/// Remembers the (exponent, factor) pairs that ALP parameter searches selected
/// while one stream is encoded, so that a search of the same input returns the
/// remembered pair instead of searching again.
///
/// Encoding one floating-point stream searches the same input several times.
/// For example, when RLE wins for a stream of 100 floats with 60 runs, the
/// writer searches the 60 run values to estimate RLE's size, again to select
/// the encoding of the run values, and again when ALP encodes them. A search's
/// result depends only on its sample values and on the estimated bits of one
/// exception, which together form the key, so a remembered pair is the pair
/// the search would select.
///
/// Holds the last kCapacity searches. Not thread-safe: one stream encode uses
/// it at a time.
class AlpParameterCache {
 public:
  /// An ALP (exponent, factor) pair.
  struct Parameters {
    uint8_t exponent{0};
    uint8_t factor{0};

    bool operator==(const Parameters& other) const = default;
  };

  /// Returns the pair a search of 'sample', the bytes of its sample values,
  /// with 'exceptionBits' per exception selected, if remembered.
  std::optional<Parameters> find(
      std::span<const std::byte> sample,
      uint64_t exceptionBits) const;

  /// Remembers that a search of 'sample' with 'exceptionBits' selected
  /// 'parameters', replacing the oldest search when full.
  void add(
      std::span<const std::byte> sample,
      uint64_t exceptionBits,
      Parameters parameters);

  /// Forgets every search.
  void clear();

 private:
  // One remembered search.
  struct Search {
    // Estimated bits of one exception.
    uint64_t exceptionBits{0};
    // Bytes of the sample values.
    std::string sample;
    // Selected pair.
    Parameters parameters;
  };

  // Searches remembered. A stream encode searches a handful of distinct
  // inputs: the values, the dictionary alphabet and the run values, and those
  // of their children.
  static constexpr size_t kCapacity{8};

  std::vector<Search> searches_;
  // Slot add() replaces next once 'searches_' is full.
  size_t nextSlot_{0};
};

} // namespace facebook::nimble
