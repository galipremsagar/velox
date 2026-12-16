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

#include "velox/experimental/cudf/connectors/hive/KeySketchScanHints.h"
#include "velox/experimental/cudf/connectors/hive/ParquetFooterCache.h"
#include "velox/experimental/cudf/connectors/hive/ParquetKeySketchBuilder.h"

#include "velox/type/Filter.h"
#include "velox/type/Type.h"

#include <cudf/io/parquet_schema.hpp>
#include <cudf/types.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {

/// Host-side Parquet row-group pruning for the cuDF split reader.
///
/// cuDF's filter_row_groups_with_stats evaluates the pushed-down filter over
/// a device table built from the column-chunk statistics: device allocations,
/// H2D copies, an AST kernel and a D2H sync per split, which cost tens of
/// milliseconds per split when many drivers share a GPU and prune nothing for
/// most splits. This makes the same decision on the host from the Parquet
/// footer with the Velox subfield filters and common::testFilter, exactly
/// what the CPU Parquet reader does, so the GPU statistics pass can be
/// skipped.
///
/// Returns, per source file, the subset of 'rowGroupIndices' whose
/// column-chunk statistics do not rule out every row for all top-level
/// subfield filters in 'filters'. Conservative: row groups without usable
/// statistics, nested subfields, unsupported types and filters the statistics
/// cannot decide are kept; the pushed-down filter still runs on the GPU for
/// the rows that are read. 'tableType' maps column names to Velox types. When
/// 'caseInsensitiveColumnNames' is set, file column names are lower-cased
/// before they are matched against the (lower-case) table column names.
/// 'prunedRowGroups', when given, is incremented by the number of dropped row
/// groups. 'files' is a view so that a footer shared with the parsed-footer
/// cache is tested in place.
std::vector<std::vector<cudf::size_type>> pruneRowGroupsWithStatistics(
    std::span<const cudf::io::parquet::FileMetaData> files,
    const std::vector<std::vector<cudf::size_type>>& rowGroupIndices,
    const common::SubfieldFilters& filters,
    const RowType& tableType,
    bool caseInsensitiveColumnNames,
    int64_t* prunedRowGroups = nullptr);

/// What a table scan needs to rule out row groups with key sketches
/// (cudf.hive.key-sketch-enabled): the values the filter directly above the
/// scan asks for, and how the sketches of a file it finds none for are built.
struct KeySketchPruning {
  /// Never null.
  std::shared_ptr<const KeySketchScanHints> hints;
  /// Builds the sketches a split finds missing. Null when the scan reads in
  /// a way the builder cannot: nothing is built then, and sketches other
  /// scans had built are still used.
  std::shared_ptr<ParquetKeySketchBuilder> builder;
  /// Size of the sketches this scan asks for.
  double bitsPerKey{0};
  /// Bound of the sketch cache.
  uint64_t cacheBytes{0};
  /// A column chunk with more uncompressed bytes gets no sketch.
  uint64_t maxChunkBytes{0};
  /// Whether the scan reads decompressed column chunks from the KvikIO host
  /// cache: a build looks for the chunks there first.
  bool decompressedCache{false};
  /// In single-copy mode a sketch can use a matching split cache entry.
  uint32_t splitPageRows{0};
  bool verifySplitPages{false};
  /// Whether file column names are matched in lower case.
  bool caseInsensitiveColumnNames{false};
};

/// A hinted column of a file whose sketches a split did not find in the
/// cache: what requestKeySketchBuilds() asks the builder for.
struct KeySketchMiss {
  KeySketchKey key;
  /// The definition level of a value of the file column that is not NULL.
  int32_t maxDefinitionLevel{0};
  /// Preserve even a non-default BYTE_ARRAY type length in the cache key.
  int32_t typeLength{0};
};

/// What one call of pruneRowGroupsWithKeySketches() did.
struct KeySketchPruneStats {
  /// Row groups tested against a sketch, and those among them that the
  /// sketch ruled out.
  int64_t numTested{0};
  int64_t numSkipped{0};
  /// Row groups of a file column with sketches that have none themselves.
  int64_t numWithoutSketch{0};
  /// Hinted columns whose sketches were found in the cache, were not, and
  /// were found for another file than the footer describes.
  int64_t numHits{0};
  int64_t numMisses{0};
  int64_t numStale{0};
  /// Hinted columns the file does not hold as a top-level BYTE_ARRAY column
  /// of strings.
  int64_t numUnsupportedColumns{0};
  /// The hinted columns whose sketches were not found, one per miss.
  std::vector<KeySketchMiss> misses;
};

/// Returns the row groups among 'rowGroups' (indices into file.row_groups)
/// that may hold a row passing the filter above the scan, by the key
/// sketches cached for 'fileVersion': a row group is left out only when the
/// sketch of a hinted column proves that it holds none of that column's
/// values. A hinted column whose sketches are not cached rules nothing out
/// and is listed in stats.misses; nothing is built or waited for here.
///
/// Conservative in every other case too: a column the file does not hold as
/// one top-level BYTE_ARRAY column of strings, a row group without a sketch
/// and cached sketches that were built from another file than 'file'
/// describes (they are dropped) rule nothing out.
std::vector<cudf::size_type> pruneRowGroupsWithKeySketches(
    const cudf::io::parquet::FileMetaData& file,
    const std::vector<cudf::size_type>& rowGroups,
    const KeySketchPruning& pruning,
    const ParquetFooterKey& fileVersion,
    KeySketchPruneStats& stats);

/// What one call of requestKeySketchBuilds() did.
struct KeySketchRequestStats {
  /// Builds queued, and builds not queued because the queue was full, the
  /// file column failed before, or building is off.
  int64_t numRequested{0};
  int64_t numRefusedQueueFull{0};
  int64_t numRefusedFailedBefore{0};
  int64_t numRefusedDisabled{0};
  /// The first column a build was queued for, for the log.
  std::string firstColumn;
};

/// Asks pruning.builder for the sketches of the file columns 'misses' of the
/// file 'file' describes, with the chunks of each column as the footer lists
/// them. Returns at once: a build runs in the background and is never waited
/// for. 'cacheable' says whether the bytes of the split that asks may go
/// through the host cache; a build looks for decompressed chunks there only
/// then.
///
/// Called apart from the test, when the split that missed the sketches has
/// put its own column chunks into the host cache or ends without reading: a
/// build that starts before that would read from storage what the split is
/// about to read.
KeySketchRequestStats requestKeySketchBuilds(
    const cudf::io::parquet::FileMetaData& file,
    const KeySketchPruning& pruning,
    bool cacheable,
    std::span<const KeySketchMiss> misses);

} // namespace facebook::velox::cudf_velox::connector::hive
