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

#include "velox/experimental/cudf/connectors/hive/ParquetKeySketchBuilder.h"

#include "velox/experimental/cudf/connectors/hive/ParquetByteArrayChunkWalker.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <optional>
#include <utility>

namespace facebook::velox::cudf_velox::connector::hive {

KeySketchRefusal keySketchRefusal(ParquetChunkTranscoder::Refusal refusal) {
  using Refusal = ParquetChunkTranscoder::Refusal;
  switch (refusal) {
    case Refusal::kNone:
      return KeySketchRefusal::kNone;
    case Refusal::kUnsupportedCodec:
      return KeySketchRefusal::kUnsupportedCodec;
    case Refusal::kDataPageV2:
      return KeySketchRefusal::kDataPageV2;
    case Refusal::kIndexPage:
      return KeySketchRefusal::kIndexPage;
    case Refusal::kUnknownPageType:
      return KeySketchRefusal::kUnknownPageType;
    case Refusal::kMalformedHeader:
      return KeySketchRefusal::kMalformedHeader;
    case Refusal::kSizeMismatch:
      return KeySketchRefusal::kSizeMismatch;
    case Refusal::kValueCountMismatch:
      return KeySketchRefusal::kValueCountMismatch;
    case Refusal::kMisplacedDictionary:
      return KeySketchRefusal::kMisplacedDictionary;
    case Refusal::kTooLarge:
      return KeySketchRefusal::kTooLarge;
    case Refusal::kNoCacheSpace:
      // The cache may have room for the next build.
      return KeySketchRefusal::kReadError;
    case Refusal::kUncompressed:
    case Refusal::kEmptyChunk:
    case Refusal::kEmptyDataPage:
    case Refusal::kDecoderError:
    case Refusal::kMetadataMismatch:
      return KeySketchRefusal::kNotDecompressed;
  }
  return KeySketchRefusal::kNotDecompressed;
}

KeySketchRefusal KeySketchChunkReader::useFileBytes(
    const KeySketchChunk& chunk,
    const uint8_t* bytes,
    const Use& use) {
  if (chunk.codec == 0) {
    return use(bytes, chunk.compressedSize);
  }
  const auto codec = static_cast<ParquetChunkTranscoder::Codec>(chunk.codec);
  if (!ParquetChunkTranscoder::isSupported(codec)) {
    return KeySketchRefusal::kUnsupportedCodec;
  }
  const auto layout = ParquetChunkTranscoder::plan(
      bytes, chunk.compressedSize, codec, chunk.numValues);
  if (!layout.ok()) {
    return keySketchRefusal(layout.refusal);
  }
  // Not zeroed: transcode() writes every byte.
  const std::unique_ptr<uint8_t[]> pages(new uint8_t[layout.size]);
  const auto refusal = ParquetChunkTranscoder::transcode(
      bytes, chunk.compressedSize, codec, layout, pages.get());
  if (refusal != ParquetChunkTranscoder::Refusal::kNone) {
    return keySketchRefusal(refusal);
  }
  return use(pages.get(), layout.size);
}

namespace {

// Makes the sketch of the row group of 'chunk' in 'rowGroup'. Returns why
// there is none.
KeySketchRefusal sketchChunk(
    KeySketchChunkReader& reader,
    const KeySketchBuildRequest& request,
    const KeySketchChunk& chunk,
    std::vector<uint64_t>& hashes,
    RowGroupKeySketch& rowGroup) {
  if (chunk.knownRefusal != KeySketchRefusal::kNone) {
    return chunk.knownRefusal;
  }
  // The storage read holds the compressed bytes, the walk the uncompressed
  // ones: a footer may state either too large.
  if (chunk.uncompressedSize > request.maxChunkBytes ||
      chunk.compressedSize > request.maxChunkBytes) {
    return KeySketchRefusal::kTooLarge;
  }
  ParquetByteArrayChunkWalker::Result walked;
  bool used{false};
  const auto refusal =
      reader.read(chunk, [&](const uint8_t* data, size_t size) {
        used = true;
        walked = ParquetByteArrayChunkWalker::walk(
            data, size, chunk.numValues, request.maxDefinitionLevel, hashes);
        return walked.refusal;
      });
  if (refusal != KeySketchRefusal::kNone) {
    return refusal;
  }
  if (!used) {
    return KeySketchRefusal::kReadError;
  }
  // Every row of a top-level column has one value or is NULL. A walk that
  // found another number of them has not seen every value, and a sketch
  // that misses a value would rule out a row group that holds it.
  if (walked.numValues + walked.numNulls != chunk.numRows) {
    return KeySketchRefusal::kRowCountMismatch;
  }
  if (chunk.numNulls.has_value() && *chunk.numNulls != walked.numNulls) {
    return KeySketchRefusal::kRowCountMismatch;
  }
  auto sketch = std::make_shared<KeySketch>(hashes.size(), request.bitsPerKey);
  sketch->insert(hashes);
  rowGroup.numNulls = walked.numNulls;
  rowGroup.sketch = std::move(sketch);
  return KeySketchRefusal::kNone;
}

} // namespace

struct ParquetKeySketchBuilder::State {
  class TaskSlot;

  explicit State(Options builderOptions) : options(std::move(builderOptions)) {}

  // Builds and caches the sketches of 'request', adds the counters of the
  // build to 'stats' and then ends the build in the cache. Never throws.
  void build(const KeySketchBuildRequest& request);

  const Options options;

  std::mutex mutex;
  // Signalled when a build ends and when a task ends.
  std::condition_variable changed;
  // Requests that wait for a task.
  std::deque<KeySketchBuildRequest> queue;
  // Task slots in use: tasks the executor holds or runs, each of which
  // builds one request and then takes its slot along to the next task.
  uint32_t numTasks{0};
  // Builds that run, each counted until its task has returned.
  uint32_t numRunning{0};
  // Set by shutdown(): no request is accepted and no build is started.
  bool stopped{false};
  // The same for the builds that run, which read it without the mutex.
  std::atomic<bool> stopRequested{false};
  // Counters of the builds that ended since takeStats().
  Stats stats;
  // Whether 'stats' holds anything, readable without the mutex.
  std::atomic<bool> hasStats{false};
};

void ParquetKeySketchBuilder::State::build(
    const KeySketchBuildRequest& request) {
  const auto start = std::chrono::steady_clock::now();
  auto& cache = *options.cache;
  Stats built;
  std::shared_ptr<FileColumnKeySketch> sketches;
  bool failed{false};
  KeySketchChunkReader::ReadStats read;
  try {
    sketches = std::make_shared<FileColumnKeySketch>();
    sketches->rowGroups.reserve(request.chunks.size());
    const auto reader = options.readerFactory(request);
    failed = reader == nullptr;
    std::vector<uint64_t> hashes;
    for (size_t i = 0; !failed && i < request.chunks.size(); ++i) {
      if (stopRequested.load(std::memory_order_relaxed)) {
        // Not a failure of the file: the build is simply not done.
        cache.finishBuild(request.key, false);
        return;
      }
      const auto& chunk = request.chunks[i];
      RowGroupKeySketch rowGroup{
          .fileOffset = chunk.rowGroupFileOffset,
          .numRows = chunk.numRows,
          .chunkCompressedBytes = static_cast<int64_t>(chunk.compressedSize),
          .numNulls = 0,
          .refusal = KeySketchRefusal::kNone,
          .sketch = nullptr,
      };
      rowGroup.refusal = sketchChunk(*reader, request, chunk, hashes, rowGroup);
      if (rowGroup.refusal == KeySketchRefusal::kReadError) {
        failed = true;
        break;
      }
      if (rowGroup.sketch != nullptr) {
        ++built.numSketches;
        built.sketchBytes += rowGroup.sketch->numBytes();
        built.numInsertedValues += hashes.size();
      } else {
        ++built.numRefusedChunks[static_cast<size_t>(rowGroup.refusal)];
        if (options.onRefusal) {
          options.onRefusal(request.key, i, rowGroup.refusal);
        }
      }
      sketches->rowGroups.push_back(std::move(rowGroup));
    }
    if (reader != nullptr) {
      read = reader->readStats();
    }
  } catch (...) {
    // Whatever a reader throws: the build ends here and the task goes on.
    failed = true;
  }
  // Sketches the cache has no room for count as a failed build, so that they
  // are not built again for every scan.
  failed = failed || sketches == nullptr ||
      sketches->bytes() > request.cacheBytes;

  uint64_t numEvictions{0};
  if (!failed) {
    try {
      // Cached before the build ends: a scan that found neither the sketches
      // nor the build would ask for the same build again.
      numEvictions =
          cache.insert(request.key, std::move(sketches), request.cacheBytes);
    } catch (...) {
      // No memory for the entry of the cache.
      failed = true;
    }
  }
  Stats ended;
  if (failed) {
    ended.numFailedBuilds = 1;
  } else {
    ended = built;
    ended.numBuilds = 1;
    ended.numEvictions = numEvictions;
  }
  ended.read = read;
  ended.buildNanos = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - start)
          .count());
  {
    std::lock_guard<std::mutex> lock(mutex);
    stats.numBuilds += ended.numBuilds;
    stats.numFailedBuilds += ended.numFailedBuilds;
    stats.numSketches += ended.numSketches;
    stats.sketchBytes += ended.sketchBytes;
    stats.numInsertedValues += ended.numInsertedValues;
    stats.buildNanos += ended.buildNanos;
    stats.numEvictions += ended.numEvictions;
    stats.read.numDecompressedCacheChunks +=
        ended.read.numDecompressedCacheChunks;
    stats.read.numSplitCacheChunks += ended.read.numSplitCacheChunks;
    stats.read.numStorageChunks += ended.read.numStorageChunks;
    stats.read.storageBytes += ended.read.storageBytes;
    for (size_t i = 0; i < ended.numRefusedChunks.size(); ++i) {
      stats.numRefusedChunks[i] += ended.numRefusedChunks[i];
    }
    hasStats.store(true, std::memory_order_relaxed);
  }
  // Last: whoever finds no build of the key pending also finds the counters
  // of the build in takeStats().
  cache.finishBuild(request.key, failed);
}

// One of a builder's task slots, taken when the task is handed to the
// executor. Given back when the task finds nothing to build, or when the
// executor destroys the task without running it.
class ParquetKeySketchBuilder::State::TaskSlot {
 public:
  explicit TaskSlot(std::shared_ptr<State> state) : state_(std::move(state)) {}

  ~TaskSlot() {
    if (!released_) {
      std::lock_guard<std::mutex> lock(state_->mutex);
      releaseLocked();
    }
  }

  TaskSlot(const TaskSlot&) = delete;
  TaskSlot& operator=(const TaskSlot&) = delete;

  // Builds one request with the task that holds 'slot' and, while requests
  // wait, hands the slot to the executor again as a new task. One build per
  // task: an executor that binds a task to a thread (folly's
  // IOThreadPoolExecutor) runs the other work it has queued for that thread
  // between two builds, where a task that built until the queue is empty
  // would hold the thread for all of them.
  static void run(const std::shared_ptr<TaskSlot>& slot) {
    auto& state = *slot->state_;
    std::optional<KeySketchBuildRequest> request;
    {
      std::lock_guard<std::mutex> lock(state.mutex);
      if (slot->nothingToBuildLocked()) {
        return;
      }
      request = std::move(state.queue.front());
      state.queue.pop_front();
      ++state.numRunning;
    }
    // Counted until this call returns, the hand-over below included:
    // shutdown() waits for the count, and the executor may go away once
    // shutdown() has returned.
    const RunningBuild running(state);
    state.build(*request);
    request.reset();
    {
      std::lock_guard<std::mutex> lock(state.mutex);
      if (slot->nothingToBuildLocked()) {
        return;
      }
    }
    // Outside the mutex: an executor may run the task right here.
    try {
      state.options.schedule([slot]() { run(slot); });
    } catch (const std::exception&) {
      // An executor that takes no more work. The slot is given back as the
      // last reference to it goes; the requests wait for the task a later
      // request starts, or for shutdown().
    }
  }

 private:
  // Counts one build as running for as long as it lives.
  class RunningBuild {
   public:
    // The caller has counted the build in 'state.numRunning'.
    explicit RunningBuild(State& state) : state_(state) {}

    ~RunningBuild() {
      {
        std::lock_guard<std::mutex> lock(state_.mutex);
        --state_.numRunning;
      }
      state_.changed.notify_all();
    }

    RunningBuild(const RunningBuild&) = delete;
    RunningBuild& operator=(const RunningBuild&) = delete;

   private:
    State& state_;
  };

  // Gives the slot back and returns true when the builder is shut down or no
  // request waits. The caller holds the state's mutex.
  bool nothingToBuildLocked() {
    if (!state_->stopped && !state_->queue.empty()) {
      return false;
    }
    releaseLocked();
    return true;
  }

  // The caller holds the state's mutex.
  void releaseLocked() {
    released_ = true;
    --state_->numTasks;
    state_->changed.notify_all();
  }

  const std::shared_ptr<State> state_;
  bool released_{false};
};

ParquetKeySketchBuilder::ParquetKeySketchBuilder(Options options)
    : state_(std::make_shared<State>(std::move(options))) {}

ParquetKeySketchBuilder::~ParquetKeySketchBuilder() {
  shutdown();
}

ParquetKeySketchBuilder::Submit ParquetKeySketchBuilder::submit(
    const KeySketchKey& key,
    uint64_t cacheBytes,
    const std::function<KeySketchBuildRequest()>& makeRequest) {
  auto& state = *state_;
  const auto& options = state.options;
  if (!options.schedule || !options.readerFactory || options.cache == nullptr ||
      options.maxThreads == 0 || cacheBytes == 0) {
    return Submit::kDisabled;
  }
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.stopped) {
      return Submit::kDisabled;
    }
  }
  switch (options.cache->tryStartBuild(
      key, options.maxPending, options.maxFailures)) {
    case ParquetKeySketchCache::BuildStart::kStarted:
      break;
    case ParquetKeySketchCache::BuildStart::kPending:
    case ParquetKeySketchCache::BuildStart::kCached:
      return Submit::kAlreadyRequested;
    case ParquetKeySketchCache::BuildStart::kQueueFull:
      return Submit::kQueueFull;
    case ParquetKeySketchCache::BuildStart::kFailed:
      return Submit::kFailedBefore;
  }
  // The build of 'key' is this call's from here on: every way out queues it
  // or ends it in the cache.
  KeySketchBuildRequest request;
  try {
    request = makeRequest();
  } catch (...) {
    options.cache->finishBuild(key, false);
    throw;
  }
  request.key = key;
  request.cacheBytes = cacheBytes;
  bool startTask{false};
  {
    std::unique_lock<std::mutex> lock(state.mutex);
    if (state.stopped) {
      lock.unlock();
      options.cache->finishBuild(key, false);
      return Submit::kDisabled;
    }
    state.queue.push_back(std::move(request));
    if (state.numTasks < options.maxThreads) {
      ++state.numTasks;
      startTask = true;
    }
  }
  if (startTask) {
    // Outside the mutex: an executor may run the task right here.
    auto slot = std::make_shared<State::TaskSlot>(state_);
    try {
      options.schedule([slot]() { State::TaskSlot::run(slot); });
    } catch (const std::exception&) {
      // An executor that takes no more work. The slot is given back as
      // 'slot' goes; the request waits for the task a later request starts,
      // or for shutdown().
    }
  }
  return Submit::kQueued;
}

ParquetKeySketchBuilder::Stats ParquetKeySketchBuilder::takeStats() {
  auto& state = *state_;
  if (!state.hasStats.load(std::memory_order_relaxed)) {
    return {};
  }
  std::lock_guard<std::mutex> lock(state.mutex);
  state.hasStats.store(false, std::memory_order_relaxed);
  return std::exchange(state.stats, Stats{});
}

void ParquetKeySketchBuilder::shutdown() {
  auto& state = *state_;
  std::deque<KeySketchBuildRequest> dropped;
  {
    std::unique_lock<std::mutex> lock(state.mutex);
    state.stopped = true;
    state.stopRequested.store(true, std::memory_order_relaxed);
    dropped.swap(state.queue);
    // Not for the tasks the executor has not run yet: they take no request
    // once 'stopped' is set, and an executor that is itself shutting down
    // may never run them. A build that runs is counted until its task has
    // returned or has handed itself to the executor again.
    state.changed.wait(lock, [&]() { return state.numRunning == 0; });
  }
  if (state.options.cache != nullptr) {
    for (const auto& request : dropped) {
      state.options.cache->finishBuild(request.key, false);
    }
  }
}

bool ParquetKeySketchBuilder::waitUntilIdle(uint64_t timeoutMs) {
  auto& state = *state_;
  std::unique_lock<std::mutex> lock(state.mutex);
  return state.changed.wait_for(
      lock, std::chrono::milliseconds(timeoutMs), [&]() {
        return state.queue.empty() && state.numRunning == 0;
      });
}

} // namespace facebook::velox::cudf_velox::connector::hive
