/*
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

#include "velox/experimental/cudf/connectors/hive/ParquetChunkTranscoder.h"

namespace facebook::velox::cudf_velox::connector::hive {

/// Optional host rewrite of decompressed V1 pages. An empty result means
/// the caller should keep the original bytes and layout.
class ParquetPageSplitter {
 public:
  struct Options {
    int32_t physicalType{-1}; // parquet::Type ordinal
    int32_t typeLength{0};
    int32_t maxDefinitionLevel{0};
    int32_t maxRepetitionLevel{0};
    uint32_t targetRows{0};
    bool verify{false};
  };

  struct Stats {
    uint64_t pagesSplit{0};
    uint64_t piecesWritten{0};
    uint64_t keptSmall{0};
    uint64_t keptUnsupported{0};
    uint64_t keptMalformed{0};
    uint64_t verifyFailures{0};
    uint64_t fallbacks{0};
  };

  struct Result {
    std::vector<uint8_t> bytes;
    ParquetChunkTranscoder::Layout layout;
    Stats stats;

    bool changed() const {
      return !bytes.empty();
    }
  };

  /// data holds the output of transcode(). Accepts either its plan or the
  /// layout returned by describe(). The new layout describes bytes itself.
  static Result split(
      const uint8_t* data,
      size_t size,
      const ParquetChunkTranscoder::Layout& layout,
      const Options& options) noexcept;

  /// Reparse both chunks, comparing each source page to its pieces. Exposed
  /// separately so tests can deliberately corrupt a rewritten chunk.
  static bool verify(
      const uint8_t* data,
      size_t size,
      const Result& result,
      const Options& options) noexcept;
};

} // namespace facebook::velox::cudf_velox::connector::hive
