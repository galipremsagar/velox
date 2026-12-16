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

#include "velox/experimental/cudf/connectors/hive/ParquetChunkTranscoder.h"
#include "velox/experimental/cudf/connectors/hive/ParquetKeySketch.h"
#include "velox/experimental/cudf/connectors/hive/ParquetKeySketchCache.h"
#include "velox/experimental/cudf/connectors/hive/ParquetPageSplitter.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {

/// One column chunk as the footer of its file describes it, and the row
/// group it belongs to.
struct KeySketchChunk {
  /// File offset of the row group: the first page of its first column chunk.
  int64_t rowGroupFileOffset{0};
  /// num_rows of the row group.
  int64_t numRows{0};
  /// File offset of the chunk's first page: the smaller of the dictionary
  /// and the data page offset.
  uint64_t offset{0};
  /// total_compressed_size.
  uint64_t compressedSize{0};
  /// total_uncompressed_size.
  uint64_t uncompressedSize{0};
  /// Value of the Parquet CompressionCodec enum; 0 is UNCOMPRESSED.
  int32_t codec{0};
  /// num_values.
  int64_t numValues{0};
  /// dictionary_page_offset, 0 when the footer has none.
  int64_t dictionaryPageOffset{0};
  /// data_page_offset.
  int64_t dataPageOffset{0};
  /// null_count of the chunk's statistics, when the footer has one.
  std::optional<int64_t> numNulls;
  /// A reason the footer itself gives for making no sketch, such as encoding
  /// statistics that list a V2 data page, or kNone. The bytes of such a
  /// chunk are not read.
  KeySketchRefusal knownRefusal{KeySketchRefusal::kNone};
};

/// Returns the reason a chunk has no sketch when ParquetChunkTranscoder
/// refuses it with 'refusal'; kNone for kNone.
KeySketchRefusal keySketchRefusal(ParquetChunkTranscoder::Refusal refusal);

/// Asks for the sketches of one column of one file version.
struct KeySketchBuildRequest {
  KeySketchKey key;
  /// The chunk of the column in every row group of the file, in the order of
  /// the footer.
  std::vector<KeySketchChunk> chunks;
  /// Definition level of a value that is not NULL: 0 for a required column,
  /// 1 for an optional one.
  int32_t maxDefinitionLevel{0};
  /// Size of the sketches.
  double bitsPerKey{0};
  /// Bound of the cache the sketches go to.
  uint64_t cacheBytes{0};
  /// A chunk with more uncompressed bytes than this gets no sketch: the
  /// build holds a chunk's decompressed bytes and eight bytes per value.
  uint64_t maxChunkBytes{0};
  /// Whether the scan that asks reads decompressed column chunks from the
  /// KvikIO host cache, where the build then looks for them first.
  bool decompressedCache{false};
  /// One schema and page policy for all row groups of this file column.
  /// A zero target uses only the original decompressed representation.
  ParquetPageSplitter::Options splitOptions{};
};

/// Gives a build the decompressed pages of the column chunks of one file.
/// Made for one build and used by one thread.
class KeySketchChunkReader {
 public:
  /// Receives the uncompressed pages of a chunk, valid during the call, and
  /// returns what the caller of read() gets back.
  using Use = std::function<KeySketchRefusal(const uint8_t* data, size_t size)>;

  /// Where the bytes of the chunks came from.
  struct ReadStats {
    /// Chunks taken from the decompressed column chunks of the KvikIO host
    /// cache, and chunks read from storage.
    uint64_t numDecompressedCacheChunks{0};
    /// Of the decompressed hits, how many used the split representation.
    uint64_t numSplitCacheChunks{0};
    uint64_t numStorageChunks{0};
    /// Bytes read from storage.
    uint64_t storageBytes{0};
  };

  virtual ~KeySketchChunkReader() = default;

  /// Calls 'use' with the uncompressed pages of 'chunk' and returns its
  /// answer, or returns why the chunk has no such form without calling
  /// 'use'. kReadError says that the bytes could not be read now. May throw
  /// for the same.
  virtual KeySketchRefusal
  read(const KeySketchChunk& chunk, const Use& use) = 0;

  /// Calls 'use' with the uncompressed pages of 'chunk' given the bytes
  /// 'bytes' the file holds for it, chunk.compressedSize long: the bytes
  /// themselves when the chunk is not compressed, otherwise their
  /// decompressed form (ParquetChunkTranscoder) in a temporary buffer. For
  /// implementations of read().
  static KeySketchRefusal useFileBytes(
      const KeySketchChunk& chunk,
      const uint8_t* bytes,
      const Use& use);

  /// Returns what read() has read so far.
  const ReadStats& readStats() const {
    return readStats_;
  }

 protected:
  ReadStats readStats_;
};

/// Builds key sketches in the background. A scan that finds no sketches for
/// a file column asks for them and reads on as before; a later scan finds
/// them in the cache.
///
/// Requests wait in a bounded queue and are built by a bounded number of
/// tasks on the executor given at construction. A task builds one request
/// and then, while requests wait, hands itself to the executor again, so
/// that other work the executor has queued for the same thread gets its
/// turn between two builds. A build reads every chunk of the column through a
/// KeySketchChunkReader, hashes its values (ParquetByteArrayChunkWalker) and
/// caches one sketch per row group. A row group whose chunk is not fully
/// understood, or whose values and NULLs do not add up to its rows, gets no
/// sketch and is always read; a build that fails for a reason that may pass
/// is tried again by a later request, a few times.
///
/// Nothing waits for a build. shutdown() returns when no build runs and none
/// can start; it must be called before anything the readers use goes away.
/// A task the executor still holds then finds nothing to do, whenever it
/// runs.
///
/// Depends on the C++ standard library only, so that it also builds outside
/// of Velox. Thread-safe.
class ParquetKeySketchBuilder {
 public:
  /// Runs a function on another thread, some time later. May run it never,
  /// when the executor goes away first; must destroy it then. Called by
  /// submit() and by the tasks themselves, never after shutdown() returned.
  using Schedule = std::function<void(std::function<void()>)>;

  /// Makes the reader of the chunks of a request. May throw; the build then
  /// counts as failed.
  using ReaderFactory = std::function<
      std::unique_ptr<KeySketchChunkReader>(const KeySketchBuildRequest&)>;

  /// Told about a row group that gets no sketch: the file column, the index
  /// of the row group and the reason. Called on a build task.
  using RefusalListener = std::function<
      void(const KeySketchKey&, size_t rowGroup, KeySketchRefusal)>;

  struct Options {
    /// Empty: no executor, every request is refused.
    Schedule schedule;
    ReaderFactory readerFactory;
    /// May be empty.
    RefusalListener onRefusal;
    /// The cache the sketches go to. Must outlive the builder.
    ParquetKeySketchCache* cache{nullptr};
    /// Tasks that build at once; 0 refuses every request.
    uint32_t maxThreads{2};
    /// Requests that wait or run.
    uint32_t maxPending{1'024};
    /// Failed builds of one file column before no more are started.
    uint32_t maxFailures{3};
  };

  /// What became of a request.
  enum class Submit : uint8_t {
    /// Queued; the sketches will be in the cache some time later.
    kQueued,
    /// A build of the same file column runs or waits, or its sketches were
    /// cached meanwhile.
    kAlreadyRequested,
    kQueueFull,
    /// Builds of the file column failed too often.
    kFailedBefore,
    /// No executor, no build threads, a cache bound of 0, or shut down.
    kDisabled,
  };

  /// Counters of the builds that ended, by all tasks.
  struct Stats {
    /// Builds that cached their sketches.
    uint64_t numBuilds{0};
    /// Builds that ended without a result and may be tried again.
    uint64_t numFailedBuilds{0};
    /// Sketches made, one per row group.
    uint64_t numSketches{0};
    /// Bytes of those sketches.
    uint64_t sketchBytes{0};
    /// Hashes inserted into them.
    uint64_t numInsertedValues{0};
    /// Wall time of the builds, on their tasks.
    uint64_t buildNanos{0};
    /// Entries the cache dropped to make room for the builds' sketches.
    uint64_t numEvictions{0};
    /// Where the builds took the bytes of their chunks from.
    KeySketchChunkReader::ReadStats read;
    /// Row groups left without a sketch, by reason.
    std::array<uint64_t, kNumKeySketchRefusals> numRefusedChunks{};
  };

  explicit ParquetKeySketchBuilder(Options options);

  /// Calls shutdown().
  ~ParquetKeySketchBuilder();

  ParquetKeySketchBuilder(const ParquetKeySketchBuilder&) = delete;
  ParquetKeySketchBuilder& operator=(const ParquetKeySketchBuilder&) = delete;

  /// Queues a build of the sketches of 'key' for a cache bounded by
  /// 'cacheBytes', unless the file column is being built, is cached, has
  /// failed too often or the queue is full. 'makeRequest' is called only for
  /// a build that is queued and returns its request, whose key and cache
  /// bound are then set to 'key' and 'cacheBytes'. Never blocks on a build.
  Submit submit(
      const KeySketchKey& key,
      uint64_t cacheBytes,
      const std::function<KeySketchBuildRequest()>& makeRequest);

  /// Returns the counters of the builds that ended since the last call and
  /// zeroes them, so that every build is reported once.
  Stats takeStats();

  /// Drops the waiting requests, makes the running builds stop at their next
  /// chunk and returns when no build runs and no task is handing itself to
  /// the executor. No build starts afterwards, later requests are refused
  /// and the executor is not used again. Does not wait for the executor: a
  /// task it has not run yet holds the builder's state alone and ends at
  /// once. Waits without a bound for a build whose read does not return.
  /// Must not be called from one of the tasks.
  void shutdown();

  /// Returns when no request waits or runs, or after 'timeoutMs'
  /// milliseconds; true in the first case. For tests.
  bool waitUntilIdle(uint64_t timeoutMs);

 private:
  struct State;

  // Shared with the tasks, which may outlive the builder object but not its
  // shutdown().
  const std::shared_ptr<State> state_;
};

} // namespace facebook::velox::cudf_velox::connector::hive
