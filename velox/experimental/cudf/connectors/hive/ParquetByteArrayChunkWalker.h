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

#include "velox/experimental/cudf/connectors/hive/ParquetKeySketch.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {

/// Reads the values of a Parquet column chunk of physical type BYTE_ARRAY
/// from its uncompressed pages, on the host, for a key sketch: every value
/// that is not NULL is hashed, or the chunk is refused as a whole.
///
/// Understands a top-level column (definition level at most 1, no repetition
/// level) in V1 data pages: PLAIN pages, and dictionary encoding, where the
/// values of the dictionary page are hashed and the index pages are only
/// counted. A chunk that falls back to PLAIN pages after its dictionary grew
/// too large has both. Everything else is refused: a V2 data page, an index
/// page, another value or level encoding, a page whose bytes or counts do not
/// add up. The hashes of a refused chunk must not be used.
///
/// Depends on the C++ standard library and the vendored xxhash only, so that
/// it also builds outside of Velox.
class ParquetByteArrayChunkWalker {
 public:
  /// What a walk found.
  struct Result {
    KeySketchRefusal refusal{KeySketchRefusal::kNone};
    /// Values of the data pages that are not NULL.
    int64_t numValues{0};
    /// NULLs of the data pages.
    int64_t numNulls{0};
    int32_t numDataPages{0};
    bool hasDictionary{false};

    bool ok() const {
      return refusal == KeySketchRefusal::kNone;
    }
  };

  /// Walks the uncompressed column chunk [chunk, chunk + size): pages whose
  /// headers give equal compressed and uncompressed sizes, as a file holds
  /// them for an uncompressed chunk and as ParquetChunkTranscoder writes
  /// them. 'numValues' is num_values of the chunk's metadata and
  /// 'maxDefinitionLevel' the definition level of a value that is not NULL: 0
  /// for a required column, 1 for an optional one. Replaces the contents of
  /// 'hashes' with KeySketch::hash() of every value of a PLAIN data page and
  /// of every entry of the dictionary page. That is a superset of the hashes
  /// of the values the chunk holds: a dictionary may have entries no row
  /// uses.
  static Result walk(
      const uint8_t* chunk,
      size_t size,
      int64_t numValues,
      int32_t maxDefinitionLevel,
      std::vector<uint64_t>& hashes);
};

} // namespace facebook::velox::cudf_velox::connector::hive
