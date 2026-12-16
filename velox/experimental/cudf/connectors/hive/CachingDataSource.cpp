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

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/connectors/hive/CacheHostRegistration.h"
#include "velox/experimental/cudf/connectors/hive/CachingDataSource.h"

#include "velox/common/caching/FileIds.h"

#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/pinned_memory.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda/stream_ref>

#include <fmt/format.h>
#include <folly/Conv.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/executors/QueuedImmediateExecutor.h>
#include <folly/executors/thread_factory/NamedThreadFactory.h>
#include <folly/small_vector.h>
#include <folly/system/HardwareConcurrency.h>
#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <future>
#include <limits>
#include <list>
#include <map>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {

// Keep remote cache fills out of the connector I/O executor, as in #18941.
// The launcher supplies KVIKIO_NTHREADS for an explicitly sized experiment.
folly::Executor* remoteReadExecutor() {
  static auto* executor = [] {
    size_t threads = 5 * std::max<size_t>(1, folly::available_concurrency());
    if (const auto* value = std::getenv("KVIKIO_NTHREADS")) {
      threads = folly::to<size_t>(value);
      VELOX_USER_CHECK_GT(threads, 0, "KVIKIO_NTHREADS must be positive");
    }
    return new folly::CPUThreadPoolExecutor(
        threads, std::make_shared<folly::NamedThreadFactory>("CudfRemoteIO"));
  }();
  return executor;
}

// cuDF exposes std::future, not a completion callback. Keep outstanding host
// reads off the executor while their futures are pending. The single readiness
// thread never performs I/O, CUDA work, or a blocking future get. Deferred
// delegates are supported, but their get must still run on the executor.
// Admission precedes cache allocation, so a large pass cannot allocate host
// buffers for every queued request at once. This does not change GPU
// preloading.
class CacheReadScheduler {
 public:
  struct Read {
    virtual ~Read() = default;
    virtual bool ready() noexcept = 0;
    virtual void run() noexcept = 0;
    virtual void fail(std::exception_ptr error) noexcept = 0;
  };

  static CacheReadScheduler& instance() {
    // Like remoteReadExecutor, outlive CUDA/static teardown. No buffers are
    // retained once reads finish; callers must quiesce before cache shutdown.
    static auto* scheduler = new CacheReadScheduler;
    return *scheduler;
  }

  void add(std::shared_ptr<Read> read) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (admitted_ == limit_) {
        queued_.push_back(std::move(read));
        return;
      }
      ++admitted_;
    }
    dispatch(std::move(read));
  }

  void await(std::shared_ptr<Read> read) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      waiting_.push_back(std::move(read));
    }
    condition_.notify_one();
  }

  void finished() noexcept {
    std::shared_ptr<Read> next;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (queued_.empty()) {
        --admitted_;
      } else {
        next = std::move(queued_.front());
        queued_.pop_front();
      }
    }
    if (next) {
      dispatch(std::move(next));
    }
  }

 private:
  CacheReadScheduler() : executor_(remoteReadExecutor()) {
    // Reuse the existing remote-I/O window. "Unlimited" transport admission
    // must not imply unbounded cache allocations; absent/zero uses 64 here.
    if (const auto* value =
            std::getenv("KVIKIO_REMOTE_IO_MAX_CONCURRENT_REQUESTS")) {
      const auto configured = folly::to<size_t>(value);
      if (configured != 0) {
        limit_ = configured;
      }
    }
    std::thread([this] { poll(); }).detach();
  }

  void dispatch(std::shared_ptr<Read> read) noexcept {
    try {
      executor_->add([read] { read->run(); });
    } catch (...) {
      read->fail(std::current_exception());
    }
  }

  void poll() {
    for (;;) {
      std::list<std::shared_ptr<Read>> ready;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        condition_.wait(lock, [&] { return !waiting_.empty(); });
        for (auto it = waiting_.begin(); it != waiting_.end();) {
          auto current = it++;
          if ((*current)->ready()) {
            ready.splice(ready.end(), waiting_, current);
          }
        }
        if (ready.empty()) {
          condition_.wait_for(lock, std::chrono::microseconds(100));
        }
      }
      for (auto& read : ready) {
        dispatch(std::move(read));
      }
    }
  }

  folly::Executor* const executor_;
  size_t limit_{64};
  size_t admitted_{0};
  std::mutex mutex_;
  std::condition_variable condition_;
  std::deque<std::shared_ptr<Read>> queued_;
  std::list<std::shared_ptr<Read>> waiting_;
};

std::atomic<int64_t> activeCacheFills{0};

int streamDevice(cuda::stream_ref stream) {
  int device{};
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
  CUDF_CUDA_TRY(cudaStreamGetDevice(stream.get(), &device));
#else
  CUDF_CUDA_TRY(cudaGetDevice(&device));
#endif
  return device;
}

void finishDeviceRead(cuda::stream_ref stream, int device) {
  const rmm::cuda_set_device_raii scope{rmm::cuda_device_id{device}};
  try {
    CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
  } catch (...) {
    // Do not release a destination while a failed stream may still reference
    // it. This is the same last-resort fence as BufferedInputDataSource.
    if (cudaDeviceSynchronize() != cudaSuccess) {
      std::terminate();
    }
    throw;
  }
}

class PinnedStagingBuffer {
 public:
  explicit PinnedStagingBuffer(size_t size)
      : mr_(cudf::get_pinned_memory_resource()),
        size_(size),
        data_(static_cast<uint8_t*>(mr_.allocate_sync(size, 64))) {}
  ~PinnedStagingBuffer() {
    mr_.deallocate_sync(data_, size_, 64);
  }
  uint8_t* data() const {
    return data_;
  }

 private:
  rmm::host_device_async_resource_ref mr_;
  size_t size_;
  uint8_t* data_;
};

struct PinnedStagingSlot {
  PinnedStagingBuffer* buffer{nullptr};
  size_t capacity{0};
  cudaEvent_t event{nullptr};

  uint8_t* reserve(size_t size) {
    if (event != nullptr) {
      // Not named 'status': CUDF_CUDA_TRY declares a local of that name, and
      // its argument would then read that local, not this value.
      if (const auto syncStatus = cudaEventSynchronize(event);
          syncStatus != cudaSuccess) {
        // The block cannot be shown unused: abandon the slot so that it is
        // neither reused here nor parked for another thread.
        buffer = nullptr;
        capacity = 0;
        event = nullptr;
        CUDF_CUDA_TRY(syncStatus);
      }
    }
    if (capacity < size) {
      delete std::exchange(buffer, nullptr);
      capacity = 0;
      // Leave an empty, reusable slot if allocation throws.
      buffer = new PinnedStagingBuffer(size);
      capacity = size;
    }
    return buffer->data();
  }

  void recordCopy(cudaStream_t stream) {
    if (event == nullptr) {
      CUDF_CUDA_TRY(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    }
    CUDF_CUDA_TRY(cudaEventRecord(event, stream));
  }
};

// Holds the staging slots of exited threads for threads that start later.
// The executor retires idle threads, and releasing a slot needs CUDA calls
// that are unsafe at thread exit. Never destroyed: a thread can exit during
// static teardown.
class ParkedStagingSlots {
 public:
  static ParkedStagingSlots& instance() {
    static auto* const parked = new ParkedStagingSlots();
    return *parked;
  }

  // Keeps the block and the event of an exiting thread. Makes no CUDA call:
  // the runtime may already be gone.
  void park(int device, const PinnedStagingSlot& slot) {
    if (slot.buffer == nullptr && slot.event == nullptr) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    slots_[device].push_back(slot);
  }

  // Returns the parked slot of 'device' with the largest block, or an empty
  // slot. The taker waits for the slot's last copy in reserve().
  PinnedStagingSlot take(int device) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = slots_.find(device);
    if (it == slots_.end() || it->second.empty()) {
      return {};
    }
    auto& parked = it->second;
    auto largest = std::max_element(
        parked.begin(),
        parked.end(),
        [](const PinnedStagingSlot& lhs, const PinnedStagingSlot& rhs) {
          return lhs.capacity < rhs.capacity;
        });
    auto slot = *largest;
    parked.erase(largest);
    return slot;
  }

 private:
  // Guards 'slots_'.
  std::mutex mutex_;
  // Parked slots by CUDA device.
  std::unordered_map<int, std::vector<PinnedStagingSlot>> slots_;
};

// Parks the calling thread's staging slots when the thread exits.
struct ThreadStagingSlots {
  // Slots by CUDA device.
  std::unordered_map<int, PinnedStagingSlot> slots;

  ~ThreadStagingSlots() {
    for (const auto& [device, slot] : slots) {
      try {
        ParkedStagingSlots::instance().park(device, slot);
      } catch (...) {
        // The block stays allocated: a thread-exit destructor must not throw.
      }
    }
  }
};

// Returns the calling thread's slot for 'device', taking a parked slot before
// creating one. A thread keeps its high-water staging capacity while it lives.
// This is not the bounded BufferedInput arena.
PinnedStagingSlot& stagingSlot(int device) {
  static thread_local ThreadStagingSlots threadSlots;
  auto [it, inserted] = threadSlots.slots.try_emplace(device);
  if (inserted) {
    it->second = ParkedStagingSlots::instance().take(device);
  }
  return it->second;
}

// WXD's cuDF batch API permits destination destruction when its future is
// consumed or discarded. The executor's future alone only marks H2D
// submission, so the outer completion also fences the copy. Wait outside the
// remote executor rather than occupying an I/O thread during H2D completion.
struct SubmittedDeviceRead {
  struct RegisteredSource {
    // End the registration lease before releasing its cache pin.
    cache::CachePin pin;
    CacheHostRegistration::Lease registration;
  };

  size_t bytes{0};
  // Keep the common one-entry read inline. A logical read may consume several
  // smaller cached entries; each registered source must survive the final H2D
  // fence, even while a later fragment is still being fetched.
  folly::small_vector<RegisteredSource, 1> sources;
};

struct DeviceReadCompletion {
  std::future<SubmittedDeviceRead> submitted;
  cuda::stream_ref stream;
  int device;
  std::shared_ptr<IoStats> stats;
  std::shared_ptr<std::atomic<bool>> published;

  DeviceReadCompletion(
      std::future<SubmittedDeviceRead> f,
      cuda::stream_ref s,
      int d,
      std::shared_ptr<IoStats> ioStats,
      std::shared_ptr<std::atomic<bool>> ioPublished)
      : submitted(std::move(f)),
        stream(s),
        device(d),
        stats(std::move(ioStats)),
        published(std::move(ioPublished)) {}
  DeviceReadCompletion(DeviceReadCompletion&&) = default;
  DeviceReadCompletion(const DeviceReadCompletion&) = delete;
  ~DeviceReadCompletion() {
    if (submitted.valid() && published->load()) {
      try {
        get();
      } catch (...) {
      }
    }
  }
  static size_t finish(
      SubmittedDeviceRead result,
      cuda::stream_ref stream,
      int device,
      const std::shared_ptr<IoStats>& stats) {
    const auto start = std::chrono::steady_clock::now();
    finishDeviceRead(stream, device);
    if (!result.sources.empty() && stats) {
      // Host completion wait, not GPU event elapsed time; work may already
      // have completed before the caller consumes its future.
      const auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now() - start)
                             .count();
      stats->addCounter(
          "cudfCacheRegisteredH2DWaitNanos",
          RuntimeCounter(nanos, RuntimeCounter::Unit::kNanos));
    }
    return result.bytes;
  }
  size_t get() {
    return finish(submitted.get(), stream, device, stats);
  }
};

using Transcoder = ParquetChunkTranscoder;

// Remembers the column chunks that cannot be cached decompressed, by the file
// ID of the decompressed form and the chunk's file offset. Without it every
// read of such a chunk would fetch its compressed bytes just to refuse them
// again. Never destroyed, like the cache it describes.
class RefusedChunks {
 public:
  static RefusedChunks& instance() {
    static auto* const refused = new RefusedChunks();
    return *refused;
  }

  std::optional<Transcoder::Refusal> find(uint64_t fileId, uint64_t offset) {
    if (numChunks_.load(std::memory_order_relaxed) == 0) {
      return std::nullopt;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = chunks_.find({fileId, offset});
    if (it == chunks_.end()) {
      return std::nullopt;
    }
    return it->second.refusal;
  }

  void
  add(const StringIdLease& file, uint64_t offset, Transcoder::Refusal refusal) {
    std::lock_guard<std::mutex> lock(mutex_);
    // A full table starts over: a forgotten chunk is fetched and refused
    // once more.
    if (chunks_.size() >= kMaxChunks) {
      chunks_.clear();
    }
    chunks_.insert_or_assign(
        std::pair<uint64_t, uint64_t>{file.id(), offset}, Chunk{file, refusal});
    numChunks_.store(chunks_.size(), std::memory_order_relaxed);
  }

 private:
  struct Chunk {
    // Keeps the file ID from being given to another file.
    StringIdLease file;
    Transcoder::Refusal refusal;
  };

  static constexpr size_t kMaxChunks = 1 << 20;

  std::mutex mutex_;
  std::map<std::pair<uint64_t, uint64_t>, Chunk> chunks_;
  // Size of 'chunks_', readable without the mutex.
  std::atomic<size_t> numChunks_{0};
};

// Serializes the fills of one decompressed chunk for as long as it lives, so
// that concurrent readers of a chunk that is not cached yet fetch its
// compressed bytes once. The cache entry cannot do that: its size is known
// only after the fetch. Only the readers of the same chunk wait for each
// other.
class DecompressedFillLock {
  // The fill of one chunk.
  struct Fill {
    std::mutex mutex;
    // Threads that hold or wait for 'mutex'. Guarded by the table's mutex.
    int32_t numUsers{0};
  };

  // The fills in flight. Never destroyed, like the cache they fill.
  struct Table {
    static Table& instance() {
      static auto* const table = new Table();
      return *table;
    }

    std::mutex mutex;
    // A node stays where it is until its last user erases it.
    std::map<std::pair<uint64_t, uint64_t>, Fill> fills;
  };

 public:
  // Waits for the fill of the chunk that is in flight, if any.
  explicit DecompressedFillLock(const cache::RawFileCacheKey& key)
      : DecompressedFillLock(key, /*wait=*/true) {}

  // Takes the lock only when no other thread holds it; owns() tells. A
  // thread that fills several chunks at once takes their locks this way, so
  // that it never waits for one chunk while it holds another.
  DecompressedFillLock(const cache::RawFileCacheKey& key, std::try_to_lock_t)
      : DecompressedFillLock(key, /*wait=*/false) {}

  ~DecompressedFillLock() {
    if (owns_) {
      fill_->mutex.unlock();
    }
    auto& table = Table::instance();
    std::lock_guard<std::mutex> lock(table.mutex);
    if (--fill_->numUsers == 0) {
      table.fills.erase(key_);
    }
  }

  DecompressedFillLock(const DecompressedFillLock&) = delete;
  DecompressedFillLock& operator=(const DecompressedFillLock&) = delete;

  bool owns() const {
    return owns_;
  }

 private:
  DecompressedFillLock(const cache::RawFileCacheKey& key, bool wait)
      : key_{key.fileNum, key.offset} {
    auto& table = Table::instance();
    {
      std::lock_guard<std::mutex> lock(table.mutex);
      fill_ = &table.fills.try_emplace(key_).first->second;
      ++fill_->numUsers;
    }
    if (wait) {
      fill_->mutex.lock();
      owns_ = true;
    } else {
      owns_ = fill_->mutex.try_lock();
    }
  }

  const std::pair<uint64_t, uint64_t> key_;
  Fill* fill_{nullptr};
  // Whether this object holds the mutex of 'fill_'.
  bool owns_{false};
};

// Returns the number the environment variable 'name' holds, if it is set.
std::optional<size_t> fillBoundFromEnvironment(const char* name) {
  const auto* value = std::getenv(name);
  if (value == nullptr) {
    return std::nullopt;
  }
  size_t bound{0};
  try {
    bound = folly::to<size_t>(value);
  } catch (const std::exception&) {
    VELOX_USER_FAIL(
        "Environment variable must hold a non-negative integer: {}={}",
        name,
        value);
  }
  return bound;
}

// The bounds of the fills prepareDecompressedChunks() makes, with the
// overrides of the environment. Never destroyed.
class DecompressedFillBounds {
 public:
  static DecompressedFillBounds& instance() {
    static auto* const bounds = new DecompressedFillBounds();
    return *bounds;
  }

  CachingDataSource::DecompressedFillLimits get() {
    std::lock_guard<std::mutex> lock(mutex_);
    return limits_;
  }

  void set(const CachingDataSource::DecompressedFillLimits& limits) {
    std::lock_guard<std::mutex> lock(mutex_);
    limits_ = limits;
  }

 private:
  DecompressedFillBounds() {
    constexpr size_t kMaxHelpers = std::numeric_limits<int32_t>::max();
    size_t maxHelpers{static_cast<size_t>(folly::available_concurrency()) / 4};
    // The helper tasks run on remoteReadExecutor(), which has
    // KVIKIO_NTHREADS threads when that is set. They take at most a quarter
    // of them, so that the reads the executor is there for keep the rest.
    if (const auto threads = fillBoundFromEnvironment("KVIKIO_NTHREADS")) {
      maxHelpers = std::min(maxHelpers, *threads / 4);
    }
    maxHelpers = std::max<size_t>(1, maxHelpers);
    if (const auto bytes = fillBoundFromEnvironment(
            "CUDF_KVIKIO_DECOMPRESSED_FILL_MAX_BYTES")) {
      limits_.maxBytesInFlight = *bytes;
    }
    if (const auto bytes = fillBoundFromEnvironment(
            "CUDF_KVIKIO_DECOMPRESSED_FILL_BATCH_BYTES")) {
      limits_.maxBatchBytes = *bytes;
    }
    if (const auto bytes = fillBoundFromEnvironment(
            "CUDF_KVIKIO_DECOMPRESSED_FILL_GAP_BYTES")) {
      limits_.maxJoinGapBytes = *bytes;
    }
    if (const auto helpers = fillBoundFromEnvironment(
            "CUDF_KVIKIO_DECOMPRESSED_FILL_HELPERS")) {
      maxHelpers = *helpers;
    }
    limits_.maxHelpers =
        static_cast<int32_t>(std::min(maxHelpers, kMaxHelpers));
  }

  std::mutex mutex_;
  CachingDataSource::DecompressedFillLimits limits_;
};

// Bounds the compressed bytes that the fills of prepareDecompressedChunks()
// hold in fetch buffers at a time. The bytes are plain heap memory that no
// memory pool accounts for. Never destroyed.
class DecompressedFillBytes {
 public:
  static DecompressedFillBytes& instance() {
    static auto* const bytes = new DecompressedFillBytes();
    return *bytes;
  }

  // Waits until 'bytes' fit under 'limit' next to the bytes in flight, or
  // until nothing is in flight. Callers are served in the order they arrive,
  // so that small requests cannot pass a large one forever. A caller must
  // release its bytes before it asks again: a caller that waited while it
  // held bytes could wait for another one doing the same. Returns the bytes
  // in flight, the caller's included.
  uint64_t acquire(uint64_t bytes, uint64_t limit) {
    std::unique_lock<std::mutex> lock(mutex_);
    const auto ticket = nextTicket_++;
    condition_.wait(lock, [&] {
      return ticket == servingTicket_ &&
          (inFlight_ == 0 || inFlight_ + bytes <= limit);
    });
    inFlight_ += bytes;
    ++servingTicket_;
    const auto total = inFlight_;
    lock.unlock();
    // The next caller in line may fit as well.
    condition_.notify_all();
    return total;
  }

  // The last task of a joined fill may split its output before publishing
  // it. It already holds fill bytes and locks, so it must never wait for
  // additional scratch space. Defer to the ordinary two-copy path if busy.
  bool tryAcquire(uint64_t bytes, uint64_t limit) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (inFlight_ >= limit || bytes > limit - inFlight_ ||
        nextTicket_ != servingTicket_) {
      return false;
    }
    inFlight_ += bytes;
    return true;
  }

  void release(uint64_t bytes) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      inFlight_ -= bytes;
    }
    condition_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable condition_;
  uint64_t inFlight_{0};
  // The place in line the next caller gets.
  uint64_t nextTicket_{0};
  // The place in line that may take bytes now.
  uint64_t servingTicket_{0};
};

// Returns the bytes a fill took from DecompressedFillBytes when the fill
// ends, also when it fails.
class DecompressedFillBytesGuard {
 public:
  explicit DecompressedFillBytesGuard(uint64_t bytes) : bytes_(bytes) {}

  ~DecompressedFillBytesGuard() {
    DecompressedFillBytes::instance().release(bytes_);
  }

  DecompressedFillBytesGuard(const DecompressedFillBytesGuard&) = delete;
  DecompressedFillBytesGuard& operator=(const DecompressedFillBytesGuard&) =
      delete;

 private:
  const uint64_t bytes_;
};

// The decompression tasks of prepareDecompressedChunks() that are queued on
// or run on the remote I/O executor, for all calls together.
std::atomic<int32_t> numDecompressedFillHelpers{0};

int64_t nanosSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now() - start)
      .count();
}

// Whether the footer's description of 'chunk' agrees with the pages found in
// its bytes. cuDF locates the dictionary page and, with an offset index,
// every data page from these footer fields, so a chunk whose footer and
// pages disagree keeps the read path it has.
Transcoder::Refusal checkChunkMetadata(
    const CachingDataSource::ColumnChunk& chunk,
    const Transcoder::Layout& layout) {
  const auto start = static_cast<int64_t>(chunk.offset);
  if (chunk.dictionaryPageOffset != 0) {
    if (!layout.hasDictionary() || chunk.dictionaryPageOffset != start ||
        chunk.dataPageOffset !=
            start + static_cast<int64_t>(layout.sourceDictionarySize())) {
      return Transcoder::Refusal::kMetadataMismatch;
    }
  } else if (chunk.dataPageOffset != start) {
    return Transcoder::Refusal::kMetadataMismatch;
  }
  if (chunk.pageLocations.has_value()) {
    const auto& locations = *chunk.pageLocations;
    if (locations.size() != layout.numDataPages()) {
      return Transcoder::Refusal::kMetadataMismatch;
    }
    const size_t firstDataPage = layout.hasDictionary() ? 1 : 0;
    for (size_t i = 0; i < locations.size(); ++i) {
      const auto& page = layout.pages[firstDataPage + i];
      if (locations[i].first !=
              start + static_cast<int64_t>(page.sourceOffset) ||
          static_cast<uint64_t>(locations[i].second) != page.sourceSize()) {
        return Transcoder::Refusal::kMetadataMismatch;
      }
    }
  }
  return Transcoder::Refusal::kNone;
}

// The same for a chunk found in the cache, whose entry no longer tells where
// the pages lay in the file: the entry was made after checkChunkMetadata()
// passed for the same file, so only the counts are compared.
Transcoder::Refusal checkCachedChunkMetadata(
    const CachingDataSource::ColumnChunk& chunk,
    const Transcoder::Layout& layout) {
  if (chunk.dictionaryPageOffset != 0 && !layout.hasDictionary()) {
    return Transcoder::Refusal::kMetadataMismatch;
  }
  if (chunk.pageLocations.has_value() &&
      chunk.pageLocations->size() != layout.numDataPages()) {
    return Transcoder::Refusal::kMetadataMismatch;
  }
  return Transcoder::Refusal::kNone;
}

} // namespace

struct CachingDataSource::State {
  struct AsyncRead;
  struct DecompressedRead;
  std::unique_ptr<cudf::io::datasource> delegate;
  cache::AsyncDataCache* cache;
  StringIdLease fileNum;
  std::shared_ptr<IoStats> ioStats;
  // The path the file IDs are made from.
  const std::string filePath;
  // The modification time of the file, when the split carries one. Part of
  // the name of 'decompressedFileNum'.
  const std::optional<int64_t> modificationTime;
  // Guards 'decompressedFileNum' and 'decompressedRanges'.
  std::mutex decompressedMutex;
  // File ID of the cache entries that hold decompressed column chunks. Made
  // on first use, so that a source that never asks for one leases no ID.
  std::optional<StringIdLease> decompressedFileNum;
  // The ranges setDecompressedRanges() installed, by offset.
  std::shared_ptr<const std::vector<DecompressedRange>> decompressedRanges;
  // End of the last range, 0 while no range is installed.
  std::atomic<uint64_t> decompressedEnd{0};

  State(
      std::unique_ptr<cudf::io::datasource> source,
      std::string_view path,
      cache::AsyncDataCache* dataCache,
      std::shared_ptr<IoStats> stats,
      std::optional<int64_t> fileModificationTime)
      : delegate(std::move(source)),
        cache(dataCache),
        fileNum(fileIds(), std::string(path)),
        ioStats(std::move(stats)),
        filePath(path),
        modificationTime(fileModificationTime) {
    VELOX_CHECK_NOT_NULL(delegate);
    VELOX_CHECK_NOT_NULL(cache);
  }

  void addBytes(const std::string& name, size_t bytes) {
    if (ioStats) {
      ioStats->addCounter(
          name, RuntimeCounter(bytes, RuntimeCounter::Unit::kBytes));
    }
  }

  size_t clamp(size_t offset, size_t size) const {
    const auto fileSize = delegate->size();
    if (offset < fileSize) {
      return std::min(size, fileSize - offset);
    }
    // Offsets above the file belong to decompressed column chunks, if any.
    // The bytes between the end of the file and the first range do not
    // exist.
    const auto end = decompressedEnd.load(std::memory_order_acquire);
    if (end == 0 || offset < decompressedBase()) {
      return 0;
    }
    return offset < end ? std::min<size_t>(size, end - offset) : 0;
  }

  void addCount(const std::string& name, int64_t value = 1) {
    if (ioStats) {
      ioStats->addCounter(name, RuntimeCounter(value));
    }
  }

  void addTime(
      const std::string& name,
      std::chrono::steady_clock::time_point start) {
    if (ioStats) {
      const auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now() - start)
                             .count();
      ioStats->addCounter(
          name, RuntimeCounter(nanos, RuntimeCounter::Unit::kNanos));
    }
  }

  void addNanos(const std::string& name, int64_t nanos) {
    if (ioStats) {
      ioStats->addCounter(
          name, RuntimeCounter(nanos, RuntimeCounter::Unit::kNanos));
    }
  }

  static size_t fragmentSize(const cache::CachePin& pin, size_t requested) {
    const auto size = pin.checkedEntry()->size();
    VELOX_CHECK_GT(size, 0, "Cache fragments must make progress");
    return std::min<size_t>(requested, size);
  }

  void recordHit(size_t bytes, size_t requested) {
    addBytes("cudfKvikioCacheHitBytes", bytes);
    if (bytes < requested) {
      addCount("cudfKvikioCacheReusedPrefixes");
      addBytes("cudfKvikioCacheReusedPrefixBytes", bytes);
    }
  }

  cache::CachePin pinFragment(size_t offset, size_t size) {
    // AsyncDataCache stores entry lengths in an int32_t. Large individual
    // reads remain legal datasource requests, but must bypass that cache.
    if (size > std::numeric_limits<int32_t>::max()) {
      return {};
    }
    const cache::RawFileCacheKey key{fileNum.id(), offset};
    for (int attempt = 0; attempt < 32; ++attempt) {
      folly::SemiFuture<bool> wait = folly::SemiFuture<bool>::makeEmpty();
      cache::CachePin pin;
      try {
        pin = cache->findOrCreate(
            key,
            size,
            /*contiguous=*/true,
            &wait,
            cache::CacheEntrySizePolicy::kAllowSmaller);
      } catch (const VeloxRuntimeError& error) {
        if (error.errorCode() != error_code::kNoCacheSpace) {
          throw;
        }
        return {};
      }
      if (pin.empty()) {
        if (!wait.valid()) {
          return {};
        }
        std::move(wait).via(&folly::QueuedImmediateExecutor::instance()).wait();
        continue;
      }
      auto* entry = pin.checkedEntry();
      entry->getAndClearFirstUseFlag();
      if (!entry->isExclusive()) {
        recordHit(fragmentSize(pin, size), size);
        return pin;
      }
      if (!entry->hasContiguousData()) {
        return {};
      }
      const auto actual = delegate->host_read(
          offset, size, reinterpret_cast<uint8_t*>(entry->contiguousData()));
      // Do not publish uninitialized tail bytes after a short read. An
      // exception releases the exclusive pin and abandons the incomplete fill.
      VELOX_CHECK_EQ(actual, size, "Short KvikIO read while filling cache");
      entry->setExclusiveToShared();
      addBytes("cudfKvikioCacheMissBytes", size);
      return pin;
    }
    return {};
  }

  size_t readHost(size_t offset, size_t size, uint8_t* dst) {
    const auto bytes = clamp(offset, size);
    if (bytes == 0) {
      return 0;
    }
    VELOX_CHECK_NOT_NULL(dst);
    if (isDecompressedOffset(offset)) {
      return readDecompressedHost(offset, bytes, dst);
    }
    size_t copied = 0;
    while (copied < bytes) {
      const auto remaining = bytes - copied;
      auto pin = pinFragment(offset + copied, remaining);
      if (pin.empty()) {
        // Already consumed prefixes remain useful, even when the remaining
        // suffix cannot be cached. Never bypass/refetch the whole request.
        const auto actual =
            delegate->host_read(offset + copied, remaining, dst + copied);
        addBytes("cudfKvikioCacheBypassBytes", actual);
        return copied + actual;
      }
      const auto fragmentBytes = fragmentSize(pin, remaining);
      copyCached(pin, fragmentBytes, dst + copied);
      copied += fragmentBytes;
    }
    return copied;
  }

  static void
  copyCached(const cache::CachePin& pin, size_t bytes, uint8_t* dst) {
    auto* entry = pin.checkedEntry();
    if (entry->hasContiguousData()) {
      std::memcpy(dst, entry->contiguousData(), bytes);
      return;
    }
    // Another reader may have populated this key using page-run allocation.
    // contiguous=true controls new allocations, not the layout of cache hits.
    for (const auto& range : entry->dataRanges(bytes)) {
      std::memcpy(dst, range.data(), range.size());
      dst += range.size();
    }
  }

  std::unique_ptr<cudf::io::datasource::buffer> readHost(
      size_t offset,
      size_t size) {
    std::vector<uint8_t> bytes(clamp(offset, size));
    bytes.resize(readHost(offset, bytes.size(), bytes.data()));
    return cudf::io::datasource::buffer::create(std::move(bytes));
  }

  SubmittedDeviceRead submitDeviceRead(
      size_t offset,
      size_t bytes,
      uint8_t* dst,
      cuda::stream_ref stream,
      int device) {
    const rmm::cuda_set_device_raii scope{rmm::cuda_device_id{device}};
    SubmittedDeviceRead result;
    try {
      while (result.bytes < bytes) {
        const auto position = result.bytes;
        const auto remaining = bytes - position;
        auto pin = pinFragment(offset + position, remaining);
        const auto fragmentBytes =
            pin.empty() ? remaining : fragmentSize(pin, remaining);
        const auto actual = submitReadyDeviceRead(
            std::move(pin),
            offset + position,
            fragmentBytes,
            dst + position,
            stream,
            device,
            result);
        if (actual < fragmentBytes) {
          break;
        }
      }
      return result;
    } catch (...) {
      // A later lookup/read can fail while an earlier prefix is still in
      // flight. Fence before result releases any registered source.
      finishDeviceRead(stream, device);
      throw;
    }
  }

  size_t submitReadyDeviceRead(
      cache::CachePin pin,
      size_t offset,
      size_t bytes,
      uint8_t* dst,
      cuda::stream_ref stream,
      int device,
      SubmittedDeviceRead& result) {
    const rmm::cuda_set_device_raii scope{rmm::cuda_device_id{device}};
    const bool registrationEnabled = CacheHostRegistration::enabled();
    if (registrationEnabled) {
      if (!pin.empty()) {
        const auto ranges = pin.checkedEntry()->dataRanges(bytes);
        auto lease = CacheHostRegistration::tryAcquire(
            std::span<const cache::CachePin>(&pin, 1), ioStats);
        if (lease) {
          // Retain ownership before submitting any copy. If growing this
          // list fails, no DMA references the new source yet; callers fence
          // any previously submitted fragments before destroying result.
          result.sources.push_back({std::move(pin), std::move(*lease)});
          try {
            size_t copied = 0;
            for (const auto& range : ranges) {
              CUDF_CUDA_TRY(cudaMemcpyAsync(
                  dst + copied,
                  range.data(),
                  range.size(),
                  cudaMemcpyHostToDevice,
                  stream.get()));
              copied += range.size();
            }
            result.bytes += copied;
            addBytes("cudfCacheRegisteredH2DBytes", copied);
            addBytes("cudfKvikioCacheHostToDeviceBytes", copied);
          } catch (...) {
            // A failed call may have submitted a prefix. Fence before result
            // releases its registration and cache pin during unwinding.
            finishDeviceRead(stream, device);
            throw;
          }
          return bytes;
        }
        addBytes("cudfCacheHostRegistrationFallbackBytes", bytes);
      }
    }
    auto& slot = stagingSlot(device);
    auto* staging = slot.reserve(bytes);
    size_t actual;
    if (!pin.empty()) {
      // A registration fallback must not look up/refetch the range again.
      copyCached(pin, bytes, staging);
      actual = bytes;
      pin.clear();
    } else {
      actual = delegate->host_read(offset, bytes, staging);
      addBytes("cudfKvikioCacheBypassBytes", actual);
    }
    try {
      CUDF_CUDA_TRY(cudaMemcpyAsync(
          dst, staging, actual, cudaMemcpyHostToDevice, stream.get()));
      slot.recordCopy(stream.get());
      result.bytes += actual;
      addBytes("cudfKvikioCacheHostToDeviceBytes", actual);
    } catch (...) {
      finishDeviceRead(stream, device);
      throw;
    }
    return actual;
  }

  // Decompressed column chunks ----------------------------------------------

  uint64_t decompressedBase() const {
    constexpr uint64_t kAlignment = 4'096;
    return (delegate->size() + kAlignment - 1) / kAlignment * kAlignment;
  }

  // Whether a read at 'offset' is one of decompressed chunks. False for
  // every offset until ranges are installed.
  bool isDecompressedOffset(size_t offset) const {
    return decompressedEnd.load(std::memory_order_acquire) != 0 &&
        offset >= decompressedBase();
  }

  // The file ID of the decompressed chunks of this file. The size and, when
  // known, the modification time are part of the name, as in the key of the
  // parsed footers: a file replaced under its path starts over.
  const StringIdLease& decompressedFile() {
    std::lock_guard<std::mutex> lock(decompressedMutex);
    if (!decompressedFileNum.has_value()) {
      decompressedFileNum.emplace(
          fileIds(),
          fmt::format(
              "{}#cudf-decompressed-v1#{}#{}",
              filePath,
              delegate->size(),
              modificationTime.has_value() ? std::to_string(*modificationTime)
                                           : std::string()));
    }
    return *decompressedFileNum;
  }

  void countRefusal(Transcoder::Refusal refusal) {
    addCount("cudfKvikioDecompressedRefusedChunks");
    addCount(
        fmt::format(
            "cudfKvikioDecompressedRefused{}",
            Transcoder::refusalName(refusal)));
  }

  // Returns a shared pin of the entry of 'key', an empty pin when there is
  // none. Waits for an entry that another thread is filling.
  cache::CachePin findDecompressed(const cache::RawFileCacheKey& key) {
    for (int attempt = 0; attempt < 32; ++attempt) {
      folly::SemiFuture<bool> wait = folly::SemiFuture<bool>::makeEmpty();
      auto found = cache->find(key, &wait);
      if (!found.has_value()) {
        return {};
      }
      if (!found->empty()) {
        found->checkedEntry()->getAndClearFirstUseFlag();
        return std::move(*found);
      }
      if (!wait.valid()) {
        return {};
      }
      std::move(wait).via(&folly::QueuedImmediateExecutor::instance()).wait();
    }
    return {};
  }

  // The memory of bytes [begin, begin + length) of a cache entry.
  static std::vector<folly::Range<char*>>
  entryRanges(cache::AsyncDataCacheEntry* entry, size_t begin, size_t length) {
    VELOX_CHECK_LE(begin + length, static_cast<size_t>(entry->size()));
    std::vector<folly::Range<char*>> result;
    for (const auto& range : entry->dataRanges(begin + length)) {
      if (length == 0) {
        break;
      }
      if (begin >= range.size()) {
        begin -= range.size();
        continue;
      }
      const auto numBytes = std::min(length, range.size() - begin);
      result.emplace_back(range.data() + begin, numBytes);
      length -= numBytes;
      begin = 0;
    }
    VELOX_CHECK_EQ(length, 0, "Cache entry is shorter than its size");
    return result;
  }

  // Returns the pages of the decompressed chunk in 'pin'.
  static Transcoder::Layout describeCached(
      const cache::CachePin& pin,
      const ColumnChunk& chunk) {
    auto* entry = pin.checkedEntry();
    const auto size = static_cast<size_t>(entry->size());
    Transcoder::Layout layout;
    if (entry->hasContiguousData()) {
      layout = Transcoder::describe(
          reinterpret_cast<const uint8_t*>(entry->contiguousData()),
          size,
          chunk.numValues);
    } else {
      // An entry another allocator laid out in page runs.
      std::vector<uint8_t> bytes(size);
      copyCached(pin, size, bytes.data());
      layout = Transcoder::describe(bytes.data(), size, chunk.numValues);
    }
    if (layout.ok()) {
      layout.refusal = checkCachedChunkMetadata(chunk, layout);
    }
    return layout;
  }

  // The compressed bytes of a column chunk and the plan of its pages. A fill
  // that finds no room in the cache leaves them to the read it was made for,
  // which then decompresses the chunk without fetching it a second time.
  struct FetchedChunk {
    std::unique_ptr<uint8_t[]> bytes;
    Transcoder::Layout planned;
  };

  // Reads the compressed bytes of 'chunk' from storage.
  std::unique_ptr<uint8_t[]> fetchCompressed(const ColumnChunk& chunk) {
    const auto start = std::chrono::steady_clock::now();
    auto compressed = std::make_unique_for_overwrite<uint8_t[]>(chunk.size);
    const auto actual =
        delegate->host_read(chunk.offset, chunk.size, compressed.get());
    VELOX_CHECK_EQ(
        actual, chunk.size, "Short KvikIO read of a compressed column chunk");
    addTime("cudfKvikioDecompressedFetchNanos", start);
    addCount("cudfKvikioDecompressedStorageReads");
    addBytes("cudfKvikioCacheMissBytes", chunk.size);
    return compressed;
  }

  // Plans the rewrite of the fetched bytes of 'chunk' and compares the plan
  // with the footer.
  static Transcoder::Layout planFetchedChunk(
      const ColumnChunk& chunk,
      const uint8_t* compressed) {
    auto planned =
        Transcoder::plan(compressed, chunk.size, chunk.codec, chunk.numValues);
    if (planned.ok()) {
      planned.refusal = checkChunkMetadata(chunk, planned);
    }
    return planned;
  }

  // Returns a pin of a cache entry of 'size' bytes under 'key': exclusive
  // when this call made the entry, shared when another thread filled it
  // meanwhile, empty when the cache has no room for it.
  cache::CachePin createDecompressedEntry(
      const cache::RawFileCacheKey& key,
      uint64_t size,
      bool waitForFill = true) {
    cache::CachePin pin;
    for (int attempt = 0; attempt < 32 && pin.empty(); ++attempt) {
      folly::SemiFuture<bool> wait = folly::SemiFuture<bool>::makeEmpty();
      try {
        pin = cache->findOrCreate(
            key,
            size,
            /*contiguous=*/true,
            waitForFill ? &wait : nullptr,
            cache::CacheEntrySizePolicy::kRequireAtLeast);
      } catch (const VeloxRuntimeError& error) {
        if (error.errorCode() != error_code::kNoCacheSpace) {
          throw;
        }
        break;
      }
      if (pin.empty()) {
        if (!wait.valid()) {
          break;
        }
        std::move(wait).via(&folly::QueuedImmediateExecutor::instance()).wait();
      }
    }
    return pin;
  }

  // Why 'chunk' cannot be decompressed whatever its bytes are, or kNone.
  Transcoder::Refusal refusalFromMetadata(const ColumnChunk& chunk) const {
    if (chunk.codec == Transcoder::Codec::kUncompressed) {
      return Transcoder::Refusal::kUncompressed;
    }
    if (chunk.knownRefusal != Transcoder::Refusal::kNone) {
      return chunk.knownRefusal;
    }
    if (!Transcoder::isSupported(chunk.codec)) {
      return Transcoder::Refusal::kUnsupportedCodec;
    }
    if (chunk.size == 0) {
      return Transcoder::Refusal::kEmptyChunk;
    }
    if (chunk.size > std::numeric_limits<int32_t>::max()) {
      return Transcoder::Refusal::kTooLarge;
    }
    const auto fileSize = delegate->size();
    if (chunk.offset >= fileSize || chunk.size > fileSize - chunk.offset) {
      return Transcoder::Refusal::kMetadataMismatch;
    }
    return Transcoder::Refusal::kNone;
  }

  StringIdLease splitFile(
      const ColumnChunk& chunk,
      const ParquetPageSplitter::Options& options) const {
    // A verified scan must never hit an entry made without verification.
    // Use the file version itself, not the transient ID of the unsplit key.
    return StringIdLease(
        fileIds(),
        fmt::format(
            "{}#cudf-split-v1#{}#{}#{}#{}#{}#{}#{}#{}#{}#{}#{}",
            filePath,
            delegate->size(),
            modificationTime.has_value()
                ? std::to_string(*modificationTime)
                : std::string(),
            chunk.size,
            chunk.numValues,
            static_cast<int32_t>(chunk.codec),
            options.physicalType,
            options.typeLength,
            options.maxDefinitionLevel,
            options.maxRepetitionLevel,
            options.targetRows,
            options.verify));
  }

  bool splitFallback() noexcept {
    try {
      addCount("cudfKvikioDecompressedPageSplitFallbacks");
    } catch (...) {
      // Even recording the fallback can allocate under memory pressure.
    }
    return false;
  }

  // Both forms of fill publish the very same representation. If another
  // writer won the race, 'pin' is shared and the caller must describe those
  // bytes, or fall back to the original. Never use our plan with their pin.
  bool publishSplit(
      const ColumnChunk& chunk,
      const cache::RawFileCacheKey& key,
      const Transcoder::Layout& layout,
      const ParquetPageSplitter::Options& options,
      ParquetPageSplitter::Result& result,
      cache::CachePin& pin,
      Transcoder::Layout& rewritten,
      bool waitForFill) {
    const auto& stats = result.stats;
    const auto count = [&](const char* name, uint64_t value) {
      if (value != 0) {
        addCount(name, value);
      }
    };
    count("cudfKvikioDecompressedPagesKeptSmall", stats.keptSmall);
    count(
        "cudfKvikioDecompressedPagesKeptUnsupported", stats.keptUnsupported);
    count("cudfKvikioDecompressedPagesKeptMalformed", stats.keptMalformed);
    if (stats.verifyFailures != 0) {
      count(
          "cudfKvikioDecompressedPageSplitVerifyFailures",
          stats.verifyFailures);
      LOG_FIRST_N(WARNING, 1)
          << "cuDF page split verification failed at chunk offset "
          << chunk.offset << ". Keeping the original pages.";
      return splitFallback();
    }
    if (!result.changed()) {
      count("cudfKvikioDecompressedPageSplitFallbacks", stats.fallbacks);
      return false;
    }
    const auto size = result.bytes.size();
    if (!result.layout.ok() || result.layout.size != size ||
        size > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
        result.layout.numDataPages() <= layout.numDataPages() ||
        result.layout.dictionarySize() != layout.dictionarySize()) {
      return splitFallback();
    }
    pin = createDecompressedEntry(key, size, waitForFill);
    if (pin.empty()) {
      return splitFallback();
    }
    auto* entry = pin.checkedEntry();
    entry->getAndClearFirstUseFlag();
    if (entry->isExclusive()) {
      if (!entry->hasContiguousData() ||
          static_cast<size_t>(entry->size()) != size) {
        return splitFallback();
      }
      std::memcpy(entry->contiguousData(), result.bytes.data(), size);
      entry->setExclusiveToShared();
      rewritten = std::move(result.layout);
      count("cudfKvikioDecompressedPagesSplit", stats.pagesSplit);
      count("cudfKvikioDecompressedPiecesWritten", stats.piecesWritten);
      count("cudfKvikioDecompressedPageSplitChunks", 1);
      count("cudfKvikioDecompressedPageSplitVerifiedChunks", options.verify);
      addBytes("cudfKvikioDecompressedPageSplitBytes", size);
    }
    return true;
  }

  // Take a nonblocking, exact-key hit before looking for the original, and
  // check again after taking the original fill lock. Only a validated source
  // can have produced this versioned entry. Its page count is greater than
  // the count in the original offset index, if there is one.
  bool findSplit(
      const ColumnChunk& chunk,
      SingleCopy* copy,
      Transcoder::Layout& layout) noexcept {
    if (!copy || copy->options.targetRows == 0) {
      return false;
    }
    try {
      const auto file = splitFile(chunk, copy->options);
      auto found = cache->find({file.id(), chunk.offset});
      if (!found || found->empty()) {
        return false;
      }
      auto* entry = found->checkedEntry();
      if (!entry->hasContiguousData()) {
        return splitFallback();
      }
      auto parsed = Transcoder::describe(
          reinterpret_cast<const uint8_t*>(entry->contiguousData()),
          entry->size(),
          chunk.numValues);
      if (!parsed.ok() || parsed.size != static_cast<uint64_t>(entry->size()) ||
          (chunk.dictionaryPageOffset != 0 && !parsed.hasDictionary()) ||
          (chunk.pageLocations &&
           parsed.numDataPages() <= chunk.pageLocations->size())) {
        return splitFallback();
      }
      entry->getAndClearFirstUseFlag();
      auto owner = std::make_shared<cache::CachePin>(std::move(*found));
      addCount("cudfKvikioDecompressedPageSplitHits");
      copy->pin = std::move(owner);
      layout = std::move(parsed);
      return true;
    } catch (...) {
      return splitFallback();
    }
  }

  // Returns a shared pin of the decompressed form of 'chunk', filling the
  // cache when it is absent. An empty pin comes with a 'refusal' other than
  // kNone. The prepare step passes 'layout', which receives the pages of the
  // chunk, and no 'fetched'; a read passes no 'layout' and a 'fetched', which
  // receives the chunk's compressed bytes when the cache has no room for the
  // decompressed ones.
  cache::CachePin pinDecompressed(
      const ColumnChunk& chunk,
      Transcoder::Refusal& refusal,
      Transcoder::Layout* layout,
      FetchedChunk* fetched,
      SingleCopy* copy = nullptr) {
    refusal = refusalFromMetadata(chunk);
    if (refusal != Transcoder::Refusal::kNone) {
      return {};
    }
    const auto& file = decompressedFile();
    // Only the prepare step takes an earlier refusal for an answer. A read
    // of a chunk that was accepted when its split was prepared must find the
    // chunk or make it again.
    if (layout != nullptr) {
      if (const auto refused =
              RefusedChunks::instance().find(file.id(), chunk.offset)) {
        refusal = *refused;
        return {};
      }
    }
    const cache::RawFileCacheKey key{file.id(), chunk.offset};
    auto pin = findDecompressed(key);
    if (pin.empty()) {
      const auto lockStart = std::chrono::steady_clock::now();
      const DecompressedFillLock fill(key);
      addTime("cudfKvikioDecompressedFillWaitNanos", lockStart);
      if (layout && findSplit(chunk, copy, *layout)) {
        return *copy->pin;
      }
      // Another thread may have filled the entry while this one waited, or
      // refused the chunk.
      pin = findDecompressed(key);
      if (pin.empty()) {
        if (layout != nullptr) {
          if (const auto refused =
                  RefusedChunks::instance().find(file.id(), chunk.offset)) {
            refusal = *refused;
            return {};
          }
        }
        return fillDecompressed(chunk, file, key, refusal, layout, fetched);
      }
    }
    if (layout != nullptr) {
      *layout = describeCached(pin, chunk);
      if (!layout->ok()) {
        refusal = layout->refusal;
        return {};
      }
    }
    return pin;
  }

  // Fetches the compressed bytes of 'chunk', decompresses them into a new
  // cache entry and returns its pin. The caller holds the chunk's fill lock.
  // 'layout' and 'fetched' are those of pinDecompressed().
  cache::CachePin fillDecompressed(
      const ColumnChunk& chunk,
      const StringIdLease& file,
      const cache::RawFileCacheKey& key,
      Transcoder::Refusal& refusal,
      Transcoder::Layout* layout,
      FetchedChunk* fetched) {
    auto compressed = fetchCompressed(chunk);
    const auto start = std::chrono::steady_clock::now();
    auto planned = planFetchedChunk(chunk, compressed.get());
    if (!planned.ok()) {
      RefusedChunks::instance().add(file, chunk.offset, planned.refusal);
      refusal = planned.refusal;
      return {};
    }

    const auto allocStart = std::chrono::steady_clock::now();
    auto pin = createDecompressedEntry(key, planned.size);
    const auto allocNanos = nanosSince(allocStart);
    // Not remembered: the cache may have room for the next read.
    const auto noCacheSpace = [&]() -> cache::CachePin {
      refusal = Transcoder::Refusal::kNoCacheSpace;
      if (fetched != nullptr) {
        fetched->bytes = std::move(compressed);
        fetched->planned = std::move(planned);
      }
      return {};
    };
    if (pin.empty()) {
      return noCacheSpace();
    }
    auto* entry = pin.checkedEntry();
    entry->getAndClearFirstUseFlag();
    if (entry->isExclusive()) {
      if (!entry->hasContiguousData()) {
        return noCacheSpace();
      }
      // A failure below releases the exclusive pin, which drops the entry.
      const auto decodeStart = std::chrono::steady_clock::now();
      const auto result = Transcoder::transcode(
          compressed.get(),
          chunk.size,
          chunk.codec,
          planned,
          reinterpret_cast<uint8_t*>(entry->contiguousData()));
      const auto decodeNanos = nanosSince(decodeStart);
      if (result != Transcoder::Refusal::kNone) {
        RefusedChunks::instance().add(file, chunk.offset, result);
        refusal = result;
        return {};
      }
      entry->setExclusiveToShared();
      addTime("cudfKvikioDecompressedTranscodeNanos", start);
      addNanos("cudfKvikioDecompressedAllocNanos", allocNanos);
      addNanos("cudfKvikioDecompressedDecodeNanos", decodeNanos);
      addCount("cudfKvikioDecompressedChunks");
      addBytes("cudfKvikioDecompressedInputBytes", chunk.size);
      addBytes("cudfKvikioDecompressedOutputBytes", planned.size);
    } else {
      VELOX_CHECK_EQ(
          static_cast<uint64_t>(entry->size()),
          planned.size,
          "A cached decompressed column chunk has an unexpected size");
    }
    if (layout != nullptr) {
      *layout = std::move(planned);
    }
    return pin;
  }

  // Writes the decompressed form of 'chunk', 'size' bytes, to 'dst' without
  // the cache, for a read whose chunk the cache cannot hold. 'fetched' holds
  // the chunk's compressed bytes when pinForRead() left them; otherwise they
  // are fetched here.
  void decompressUncached(
      const ColumnChunk& chunk,
      uint64_t size,
      uint8_t* dst,
      FetchedChunk fetched) {
    auto start = std::chrono::steady_clock::now();
    if (fetched.bytes == nullptr) {
      fetched.bytes = fetchCompressed(chunk);
      start = std::chrono::steady_clock::now();
      fetched.planned = Transcoder::plan(
          fetched.bytes.get(), chunk.size, chunk.codec, chunk.numValues);
    }
    const auto& planned = fetched.planned;
    VELOX_CHECK(
        planned.ok(),
        "A column chunk that was decompressed when its split was prepared is now refused ({}): {}",
        Transcoder::refusalName(planned.refusal),
        filePath);
    VELOX_CHECK_EQ(
        planned.size,
        size,
        "A decompressed column chunk changed size after its split was prepared");
    const auto result = Transcoder::transcode(
        fetched.bytes.get(), chunk.size, chunk.codec, planned, dst);
    VELOX_CHECK(
        result == Transcoder::Refusal::kNone,
        "Failed to decompress a column chunk: {}",
        filePath);
    addTime("cudfKvikioDecompressedTranscodeNanos", start);
    addBytes("cudfKvikioDecompressedBypassBytes", size);
  }

  // Group fills: the chunks of one prepareDecompressedChunks() call that are
  // not cached yet ---------------------------------------------------------

  // One chunk of a group fill. The preparing thread makes the item and reads
  // its results after the last task of the group has finished; in between
  // the item belongs to the tasks, and the fields marked so are guarded by
  // the mutex of the group.
  struct FillItem {
    const ColumnChunk* chunk{nullptr};
    SingleCopy* copy{nullptr};
    uint64_t originalSize{0};
    // Place of the chunk's result in the list of the call.
    size_t index{0};
    cache::RawFileCacheKey key{0, 0};
    // The chunk's compressed bytes inside the buffer of its storage read.
    // Null when the read failed.
    const uint8_t* compressed{nullptr};
    // The failure of the chunk's storage read, or of one of its tasks
    // (guarded).
    std::exception_ptr error;
    Transcoder::Layout planned;
    // The entry the pages are written to. Exclusive until the chunk's last
    // task publishes or drops it.
    cache::CachePin pin;
    // Tasks of the chunk that are queued or run (guarded).
    int32_t numPendingTasks{0};
    // Set by the first task that cannot go on; the tasks that follow do
    // nothing (guarded).
    bool failed{false};
    // Why the chunk stays compressed, kNone with an 'error' (guarded).
    Transcoder::Refusal refusal{Transcoder::Refusal::kNone};
    // Whether this fill made and published the entry.
    bool filled{false};
    // Decompression tasks the pages of the chunk were cut into.
    int32_t numPageTasks{0};
    // Thread time in the tasks of the chunk, in getting the cache entry, in
    // the transcoder, and the part of the first that ran on helper tasks
    // (guarded).
    int64_t transcodeNanos{0};
    int64_t allocNanos{0};
    int64_t decodeNanos{0};
    int64_t helperNanos{0};
  };

  // A unit of work of a group fill: the plan and the cache entry of a chunk
  // ('open'), or the decompression of its pages [firstPage, endPage).
  struct FillTask {
    FillItem* item{nullptr};
    bool open{false};
    size_t firstPage{0};
    size_t endPage{0};
  };

  // The work of one prepareDecompressedChunks() call, shared with its helper
  // tasks on the remote I/O executor. A helper that starts after the call
  // has returned finds no task and touches nothing else.
  struct FillGroup {
    // Keeps the source alive for a helper that runs a task.
    std::shared_ptr<State> state;
    DecompressedFillLimits limits;
    // Guards the fields below and the guarded fields of the items.
    std::mutex mutex;
    // Signalled when a task is queued or has finished.
    std::condition_variable progress;
    std::vector<FillTask> queue;
    // Tasks taken from 'queue' that have not finished.
    int32_t numRunning{0};
    // Helper tasks of this call that are queued on or run on the executor.
    int32_t numHelpers{0};
    // Helper tasks this call gave to the executor in all.
    int64_t numHelperTasks{0};
    // Time the preparing thread waited for helpers with nothing to do.
    int64_t helperWaitNanos{0};
    // The chunks of the part of the call that is being filled.
    std::vector<FillItem> items;
    // The memory the compressed bytes of 'items' lie in.
    std::vector<std::unique_ptr<uint8_t[]>> buffers;
  };

  // Counts a task of a group fill as finished when the thread that took it
  // leaves it, on every way out, and tells the threads that wait for that.
  struct RunningFillTask {
    explicit RunningFillTask(FillGroup& fillGroup) : group(fillGroup) {}

    ~RunningFillTask() {
      {
        std::lock_guard<std::mutex> lock(group.mutex);
        --group.numRunning;
      }
      group.progress.notify_all();
    }

    FillGroup& group;
  };

  // Ends the work on a part of a group fill on every way out of fillPart():
  // no task is queued or runs any more, and the items and their buffers go
  // before the chunk descriptions and the fill locks they belong to. Without
  // a failure nothing is left to wait for.
  struct FillPartEnd {
    explicit FillPartEnd(FillGroup& fillGroup) : group(fillGroup) {}

    ~FillPartEnd() {
      {
        std::unique_lock<std::mutex> lock(group.mutex);
        // Emptied at every look: a task that still runs may queue the page
        // tasks of its chunk. Only a running task queues tasks, under this
        // mutex, so the queue stays empty once none runs.
        group.progress.wait(lock, [&] {
          group.queue.clear();
          return group.numRunning == 0;
        });
      }
      group.items.clear();
      group.buffers.clear();
    }

    FillGroup& group;
  };

  // Marks 'item' as failed with 'refusal' or 'error', unless it has failed
  // before.
  static void failFillItem(
      FillGroup& group,
      FillItem& item,
      Transcoder::Refusal refusal,
      std::exception_ptr error) {
    std::lock_guard<std::mutex> lock(group.mutex);
    if (item.failed) {
      return;
    }
    item.failed = true;
    item.refusal = refusal;
    item.error = std::move(error);
  }

  // Whether the chunk at 'offset' may share a storage read with the chunks
  // before it that end at 'end': it touches them, the rule by which cuDF
  // joins the byte ranges of a pass, or it starts at most 'maxGapBytes'
  // behind them. Chunks that overlap are never joined.
  static bool
  joinsStorageRead(uint64_t end, uint64_t offset, uint64_t maxGapBytes) {
    return offset >= end && offset - end <= maxGapBytes;
  }

  // Reads the compressed bytes of the items of 'group', which are sorted by
  // file offset: one storage read per run of chunks that joinsStorageRead()
  // accepts, and all reads of the part in flight at the same time. A read of
  // several chunks that fails is repeated chunk by chunk, so that one failed
  // request does not fail a split whose chunks can be read. The first chunk
  // that cannot be read alone either ends that: the chunks read before it
  // are filled, no further chunk of a failed read is asked for. An item
  // whose bytes were not read keeps the failure.
  void fetchFillItems(FillGroup& group) {
    struct JoinedRead {
      uint64_t offset{0};
      uint64_t size{0};
      size_t firstItem{0};
      size_t numItems{0};
      uint8_t* bytes{nullptr};
      std::future<size_t> pending;
      std::exception_ptr error;
      bool complete{false};
    };
    auto& items = group.items;
    std::vector<JoinedRead> reads;
    uint64_t numGapBytes{0};
    for (size_t i = 0; i < items.size(); ++i) {
      const auto& chunk = *items[i].chunk;
      if (!reads.empty() &&
          joinsStorageRead(
              reads.back().offset + reads.back().size,
              chunk.offset,
              group.limits.maxJoinGapBytes)) {
        // The bytes between two chunks of a read are fetched with them.
        numGapBytes += chunk.offset - (reads.back().offset + reads.back().size);
        reads.back().size = chunk.offset + chunk.size - reads.back().offset;
        ++reads.back().numItems;
        continue;
      }
      auto& read = reads.emplace_back();
      read.offset = chunk.offset;
      read.size = chunk.size;
      read.firstItem = i;
      read.numItems = 1;
    }

    const auto start = std::chrono::steady_clock::now();
    for (auto& read : reads) {
      group.buffers.push_back(
          std::make_unique_for_overwrite<uint8_t[]>(read.size));
      read.bytes = group.buffers.back().get();
    }
    if (reads.size() == 1) {
      auto& read = reads.front();
      try {
        const auto actual =
            delegate->host_read(read.offset, read.size, read.bytes);
        VELOX_CHECK_EQ(
            actual,
            read.size,
            "Short KvikIO read of a compressed column chunk");
        read.complete = true;
      } catch (...) {
        read.error = std::current_exception();
      }
    } else {
      for (auto& read : reads) {
        try {
          read.pending =
              delegate->host_read_async(read.offset, read.size, read.bytes);
          VELOX_CHECK(
              read.pending.valid(), "KvikIO returned an invalid read future");
        } catch (...) {
          read.error = std::current_exception();
        }
      }
      // Every read is waited for, also after a failure of another one: a
      // read in flight writes to its buffer.
      for (auto& read : reads) {
        if (!read.pending.valid()) {
          continue;
        }
        try {
          const auto actual = read.pending.get();
          VELOX_CHECK_EQ(
              actual,
              read.size,
              "Short KvikIO read of a compressed column chunk");
          read.complete = true;
        } catch (...) {
          read.error = std::current_exception();
        }
      }
    }
    addTime("cudfKvikioDecompressedFetchNanos", start);
    if (numGapBytes > 0) {
      addBytes("cudfKvikioDecompressedJoinGapBytes", numGapBytes);
    }

    // Set when a chunk of a failed read could not be read alone either: the
    // store fails, and no further chunk of a failed read is asked for.
    bool storeFails{false};
    for (const auto& read : reads) {
      if (read.complete) {
        // Counted like the reads of single chunks: the ones that brought
        // their bytes.
        addCount("cudfKvikioDecompressedStorageReads");
        addBytes("cudfKvikioCacheMissBytes", read.size);
        if (read.numItems > 1) {
          addCount(
              "cudfKvikioDecompressedJoinedChunks",
              static_cast<int64_t>(read.numItems));
        }
        for (size_t i = 0; i < read.numItems; ++i) {
          auto& item = items[read.firstItem + i];
          item.compressed = read.bytes + (item.chunk->offset - read.offset);
        }
        continue;
      }
      if (read.numItems == 1 || storeFails) {
        for (size_t i = 0; i < read.numItems; ++i) {
          items[read.firstItem + i].error = read.error;
        }
        continue;
      }
      addCount("cudfKvikioDecompressedReadFallbacks");
      for (size_t i = 0; i < read.numItems; ++i) {
        auto& item = items[read.firstItem + i];
        try {
          group.buffers.push_back(fetchCompressed(*item.chunk));
          item.compressed = group.buffers.back().get();
        } catch (...) {
          // The split fails with this error. The chunks behind this one are
          // not asked for: every further read would hold the fill locks and
          // the bytes in flight of the part for the time the store takes to
          // fail again.
          const auto error = std::current_exception();
          for (size_t j = i; j < read.numItems; ++j) {
            items[read.firstItem + j].error = error;
          }
          storeFails = true;
          break;
        }
      }
    }
  }

  // Plans the rewrite of 'item', gets its cache entry and cuts its pages
  // into 'tasks' of about limits.taskBytes of decompressed bytes each.
  void
  openFillItem(FillGroup& group, FillItem& item, std::vector<FillTask>& tasks) {
    item.planned = planFetchedChunk(*item.chunk, item.compressed);
    if (!item.planned.ok()) {
      failFillItem(group, item, item.planned.refusal, nullptr);
      return;
    }
    const auto allocStart = std::chrono::steady_clock::now();
    auto pin = createDecompressedEntry(item.key, item.planned.size);
    const auto allocNanos = nanosSince(allocStart);
    {
      std::lock_guard<std::mutex> lock(group.mutex);
      item.allocNanos += allocNanos;
    }
    if (pin.empty()) {
      // Not remembered: the cache may have room for the next read.
      failFillItem(group, item, Transcoder::Refusal::kNoCacheSpace, nullptr);
      return;
    }
    auto* entry = pin.checkedEntry();
    entry->getAndClearFirstUseFlag();
    if (!entry->isExclusive()) {
      VELOX_CHECK_EQ(
          static_cast<uint64_t>(entry->size()),
          item.planned.size,
          "A cached decompressed column chunk has an unexpected size");
      return;
    }
    if (!entry->hasContiguousData()) {
      // The exclusive pin goes away here and takes the entry along.
      failFillItem(group, item, Transcoder::Refusal::kNoCacheSpace, nullptr);
      return;
    }
    item.pin = std::move(pin);
    const auto& pages = item.planned.pages;
    size_t firstPage{0};
    uint64_t numBytes{0};
    for (size_t page = 0; page < pages.size(); ++page) {
      numBytes += pages[page].size();
      if (numBytes >= group.limits.taskBytes || page + 1 == pages.size()) {
        tasks.push_back(
            FillTask{
                .item = &item,
                .open = false,
                .firstPage = firstPage,
                .endPage = page + 1,
            });
        firstPage = page + 1;
        numBytes = 0;
      }
    }
    item.numPageTasks = static_cast<int32_t>(tasks.size());
  }

  // Decompresses the pages [firstPage, endPage) of 'item' into its cache
  // entry. Each page has its place in the entry, so that the tasks of a
  // chunk may run in any order and at the same time.
  void decodeFillPages(
      FillGroup& group,
      FillItem& item,
      size_t firstPage,
      size_t endPage) {
    const auto& chunk = *item.chunk;
    // The transcoder writes the pages a layout lists, each at its offset.
    Transcoder::Layout pages;
    pages.size = item.planned.size;
    pages.pages.assign(
        item.planned.pages.begin() + firstPage,
        item.planned.pages.begin() + endPage);
    const auto start = std::chrono::steady_clock::now();
    const auto result = Transcoder::transcode(
        item.compressed,
        chunk.size,
        chunk.codec,
        pages,
        reinterpret_cast<uint8_t*>(item.pin.checkedEntry()->contiguousData()));
    const auto decodeNanos = nanosSince(start);
    {
      std::lock_guard<std::mutex> lock(group.mutex);
      item.decodeNanos += decodeNanos;
    }
    if (result != Transcoder::Refusal::kNone) {
      failFillItem(group, item, result, nullptr);
    }
  }

  // The source is still exclusive and contains the complete original.
  // Never wait here for a pin, another fill lock or another budget ticket.
  // The ordinary entry remains available to publish on every failure.
  bool trySingleCopy(FillItem& item, const DecompressedFillLimits& limits)
      noexcept {
    if (!item.copy || item.copy->options.targetRows == 0) {
      return false;
    }
    try {
      auto& copy = *item.copy;
      const auto& options = copy.options;
      const auto& chunk = *item.chunk;
      const auto file = splitFile(chunk, options);
      const cache::RawFileCacheKey key{file.id(), chunk.offset};
      const DecompressedFillLock fill(key, std::try_to_lock);
      if (!fill.owns() ||
          !DecompressedFillBytes::instance().tryAcquire(
              item.originalSize, limits.maxBytesInFlight)) {
        return false;
      }
      const DecompressedFillBytesGuard guard(item.originalSize);
      copy.attempted = true;
      const auto* bytes = reinterpret_cast<const uint8_t*>(
          item.pin.checkedEntry()->contiguousData());
      auto result = ParquetPageSplitter::split(
          bytes, item.originalSize, item.planned, options);
      cache::CachePin pin;
      Transcoder::Layout rewritten;
      if (!publishSplit(
              chunk, key, item.planned, options, result, pin, rewritten, false) ||
          rewritten.pages.empty()) {
        return false;
      }
      auto owner = std::make_shared<cache::CachePin>(std::move(pin));
      addCount("cudfKvikioDecompressedSingleCopyChunks");
      addBytes("cudfKvikioDecompressedSingleCopyBytes", item.originalSize);
      copy.pin = std::move(owner);
      item.planned = std::move(rewritten);
      return true;
    } catch (...) {
      return splitFallback();
    }
  }

  // Publishes the entry of 'item' when every page was written and drops it
  // otherwise. Called by the thread that ran the last task of the chunk, so
  // no other thread writes to the entry any more.
  void finishFillItem(FillGroup& group, FillItem& item) {
    bool failed{false};
    auto refusal = Transcoder::Refusal::kNone;
    {
      std::lock_guard<std::mutex> lock(group.mutex);
      failed = item.failed;
      refusal = item.refusal;
    }
    try {
      if (failed) {
        // An exclusive pin that goes away takes its entry along.
        item.pin.clear();
        if (refusal != Transcoder::Refusal::kNone &&
            refusal != Transcoder::Refusal::kNoCacheSpace) {
          RefusedChunks::instance().add(
              decompressedFile(), item.key.offset, refusal);
        }
        return;
      }
      if (item.pin.empty()) {
        // The entry of another thread; nothing was written here.
        return;
      }
      item.originalSize = item.planned.size;
      if (!trySingleCopy(item, group.limits)) {
        item.pin.checkedEntry()->setExclusiveToShared();
      }
      // Releasing an exclusive original discards it and wakes its waiters.
      // The split pin above already owns the layout this reader will use.
      item.pin.clear();
      item.filled = true;
    } catch (...) {
      item.pin.clear();
      failFillItem(
          group, item, Transcoder::Refusal::kNone, std::current_exception());
    }
  }

  // Runs 'task' of 'group' and queues the tasks it makes. 'skip' says that
  // the chunk of the task has failed and the task has nothing to do.
  void runFillTask(
      const std::shared_ptr<FillGroup>& group,
      const FillTask& task,
      bool helper,
      bool skip) {
    const RunningFillTask running(*group);
    auto& item = *task.item;
    std::vector<FillTask> tasks;
    const auto start = std::chrono::steady_clock::now();
    try {
      if (task.open) {
        openFillItem(*group, item, tasks);
      } else if (!skip) {
        decodeFillPages(*group, item, task.firstPage, task.endPage);
      }
    } catch (...) {
      tasks.clear();
      failFillItem(
          *group, item, Transcoder::Refusal::kNone, std::current_exception());
    }
    const auto nanos = nanosSince(start);
    bool last{false};
    {
      std::lock_guard<std::mutex> lock(group->mutex);
      item.transcodeNanos += nanos;
      if (helper) {
        item.helperNanos += nanos;
      }
      // Counted before this task leaves, so that the chunk is not taken for
      // finished in between.
      item.numPendingTasks += static_cast<int32_t>(tasks.size());
      group->queue.insert(group->queue.end(), tasks.begin(), tasks.end());
      last = --item.numPendingTasks == 0;
    }
    if (!tasks.empty()) {
      group->progress.notify_all();
      // This thread goes on with one of the tasks itself.
      addFillHelpers(group, tasks.size() - 1);
    }
    if (last) {
      finishFillItem(*group, item);
    }
  }

  // Runs queued tasks of 'group'. The preparing thread ('helper' false)
  // returns when no task is queued and none runs: it takes every task no
  // helper has started and waits only for tasks that run on a thread, which
  // end without anything the preparing thread or the executor has to do. A
  // helper returns as soon as no task is queued.
  static void runFillTasks(
      const std::shared_ptr<FillGroup>& group,
      bool helper) {
    for (;;) {
      FillTask task;
      bool skip{false};
      {
        std::unique_lock<std::mutex> lock(group->mutex);
        if (!helper && group->queue.empty() && group->numRunning > 0) {
          const auto waitStart = std::chrono::steady_clock::now();
          group->progress.wait(lock, [&] {
            return !group->queue.empty() || group->numRunning == 0;
          });
          group->helperWaitNanos += nanosSince(waitStart);
        }
        if (group->queue.empty()) {
          return;
        }
        task = group->queue.back();
        group->queue.pop_back();
        ++group->numRunning;
        skip = task.item->failed;
      }
      group->state->runFillTask(group, task, helper, skip);
    }
  }

  // Asks the remote I/O executor for up to 'numWanted' more helper tasks for
  // 'group', within the bounds per call and per process. A helper that the
  // executor never starts costs nothing but its place in the bound.
  static void addFillHelpers(
      const std::shared_ptr<FillGroup>& group,
      size_t numWanted) {
    for (size_t i = 0; i < numWanted; ++i) {
      {
        std::lock_guard<std::mutex> lock(group->mutex);
        if (group->queue.empty() ||
            group->numHelpers >= group->limits.maxHelpersPerCall) {
          return;
        }
        ++group->numHelpers;
      }
      const auto giveUp = [&] {
        numDecompressedFillHelpers.fetch_sub(1);
        std::lock_guard<std::mutex> lock(group->mutex);
        --group->numHelpers;
      };
      if (numDecompressedFillHelpers.fetch_add(1) >= group->limits.maxHelpers) {
        giveUp();
        return;
      }
      try {
        remoteReadExecutor()->add([group] {
          try {
            runFillTasks(group, /*helper=*/true);
          } catch (...) {
            // Tasks keep their failures; nothing else can be done here.
          }
          {
            std::lock_guard<std::mutex> lock(group->mutex);
            --group->numHelpers;
          }
          numDecompressedFillHelpers.fetch_sub(1);
        });
      } catch (...) {
        // Without a helper the preparing thread does the work itself.
        giveUp();
        return;
      }
      std::lock_guard<std::mutex> lock(group->mutex);
      ++group->numHelperTasks;
    }
  }

  // Fills the chunks 'missing[begin, end)' of 'chunks', 'numBytes' of
  // compressed bytes in all, which are sorted by file offset and were not
  // cached when the call looked. Takes the fill lock of every chunk that no
  // other thread is filling, fetches those chunks, decompresses them and
  // writes their layouts, refusals and failures to 'layouts' and 'errors'.
  // A chunk whose lock another thread holds, and a chunk that is listed
  // twice, goes to 'later'.
  void fillPart(
      const std::shared_ptr<FillGroup>& group,
      const std::vector<ColumnChunk>& chunks,
      const std::vector<size_t>& missing,
      size_t begin,
      size_t end,
      uint64_t numBytes,
      std::vector<Transcoder::Layout>& layouts,
      std::vector<std::exception_ptr>& errors,
      std::vector<size_t>& later,
      std::span<SingleCopy> copies) {
    // The bound on bytes in flight comes before the fill locks: a call that
    // waits for room holds nothing another call waits for.
    const auto waitStart = std::chrono::steady_clock::now();
    const auto numBytesInFlight = DecompressedFillBytes::instance().acquire(
        numBytes, group->limits.maxBytesInFlight);
    const DecompressedFillBytesGuard bytesGuard(numBytes);
    addTime("cudfKvikioDecompressedBudgetWaitNanos", waitStart);
    addBytes("cudfKvikioDecompressedBytesInFlight", numBytesInFlight);

    const auto fileId = decompressedFile().id();
    std::vector<std::unique_ptr<DecompressedFillLock>> locks;
    const FillPartEnd partEnd(*group);
    auto& items = group->items;
    items.clear();
    // The tasks point at the items.
    items.reserve(end - begin);
    for (size_t i = begin; i < end; ++i) {
      const auto index = missing[i];
      const auto& chunk = chunks[index];
      if (i > begin && chunks[missing[i - 1]].offset == chunk.offset) {
        // The same chunk again: this thread may hold its lock already.
        later.push_back(index);
        continue;
      }
      const cache::RawFileCacheKey key{fileId, chunk.offset};
      auto lock = std::make_unique<DecompressedFillLock>(key, std::try_to_lock);
      if (!lock->owns()) {
        later.push_back(index);
        continue;
      }
      auto* copy = copies.empty() ? nullptr : &copies[index];
      if (findSplit(chunk, copy, layouts[index])) {
        continue;
      }
      // Another thread may have filled the entry since the lookup, or
      // refused the chunk.
      const auto pin = findDecompressed(key);
      if (!pin.empty()) {
        layouts[index] = describeCached(pin, chunk);
        continue;
      }
      if (const auto refused =
              RefusedChunks::instance().find(fileId, chunk.offset)) {
        layouts[index].refusal = *refused;
        continue;
      }
      locks.push_back(std::move(lock));
      auto& item = items.emplace_back();
      item.chunk = &chunk;
      item.copy = copy;
      item.index = index;
      item.key = key;
    }
    if (items.empty()) {
      return;
    }

    fetchFillItems(*group);
    size_t numTasks{0};
    {
      std::lock_guard<std::mutex> lock(group->mutex);
      for (auto& item : items) {
        if (item.compressed == nullptr) {
          continue;
        }
        item.numPendingTasks = 1;
        group->queue.push_back(
            FillTask{
                .item = &item,
                .open = true,
                .firstPage = 0,
                .endPage = 0,
            });
        ++numTasks;
      }
    }
    if (numTasks > 0) {
      // This thread takes one of the tasks itself.
      addFillHelpers(group, numTasks - 1);
      runFillTasks(group, /*helper=*/false);
    }

    for (auto& item : items) {
      VELOX_CHECK(
          item.compressed != nullptr || item.error != nullptr,
          "A column chunk was neither fetched nor failed");
      if (item.error == nullptr && !item.pin.empty()) {
        // A finished chunk has given up its pin. A task of this one ended
        // without its bookkeeping, so nothing was published: the exclusive
        // entry goes, and the call fails rather than answer for a chunk the
        // cache does not hold.
        item.pin.clear();
        try {
          VELOX_FAIL(
              "A decompression task of a column chunk did not finish: {}",
              filePath);
        } catch (...) {
          item.error = std::current_exception();
        }
      }
      if (item.error != nullptr) {
        errors[item.index] = item.error;
        continue;
      }
      if (item.failed) {
        layouts[item.index].refusal = item.refusal;
        continue;
      }
      if (item.filled) {
        addNanos("cudfKvikioDecompressedTranscodeNanos", item.transcodeNanos);
        addNanos("cudfKvikioDecompressedAllocNanos", item.allocNanos);
        addNanos("cudfKvikioDecompressedDecodeNanos", item.decodeNanos);
        if (item.helperNanos > 0) {
          addNanos("cudfKvikioDecompressedHelperNanos", item.helperNanos);
        }
        addCount("cudfKvikioDecompressedPageTasks", item.numPageTasks);
        addCount("cudfKvikioDecompressedChunks");
        addBytes("cudfKvikioDecompressedInputBytes", item.chunk->size);
        addBytes("cudfKvikioDecompressedOutputBytes", item.originalSize);
      }
      layouts[item.index] = std::move(item.planned);
    }
  }

  // The work of prepareDecompressedChunks(). 'self' owns this state.
  std::vector<Transcoder::Layout> prepareChunks(
      const std::shared_ptr<State>& self,
      const std::vector<ColumnChunk>& chunks,
      std::span<SingleCopy> copies) {
    VELOX_CHECK(copies.empty() || copies.size() == chunks.size());
    for (auto& copy : copies) {
      copy.pin.reset();
      copy.attempted = false;
    }
    std::vector<Transcoder::Layout> layouts(chunks.size());
    // What needs no storage read is answered as for a single chunk: a
    // refusal the footer or the refusal memory gives, and a chunk the cache
    // holds.
    std::vector<size_t> missing;
    for (size_t i = 0; i < chunks.size(); ++i) {
      const auto& chunk = chunks[i];
      layouts[i].refusal = refusalFromMetadata(chunk);
      if (!layouts[i].ok()) {
        continue;
      }
      const auto& file = decompressedFile();
      if (const auto refused =
              RefusedChunks::instance().find(file.id(), chunk.offset)) {
        layouts[i].refusal = *refused;
        continue;
      }
      if (!copies.empty() && findSplit(chunk, &copies[i], layouts[i])) {
        continue;
      }
      const auto pin = findDecompressed({file.id(), chunk.offset});
      if (pin.empty()) {
        missing.push_back(i);
        continue;
      }
      layouts[i] = describeCached(pin, chunk);
    }

    std::vector<std::exception_ptr> errors;
    if (!missing.empty()) {
      const auto start = std::chrono::steady_clock::now();
      errors.resize(chunks.size());
      std::stable_sort(
          missing.begin(), missing.end(), [&](size_t left, size_t right) {
            return chunks[left].offset < chunks[right].offset;
          });
      auto group = std::make_shared<FillGroup>();
      group->state = self;
      group->limits = DecompressedFillBounds::instance().get();
      // Chunks that another thread is filling, and chunks listed twice.
      std::vector<size_t> later;
      for (size_t begin = 0; begin < missing.size();) {
        // A part of the call: chunks in file order up to maxBatchBytes of
        // compressed bytes, at least one. The bytes between two chunks that
        // one storage read would cover count as well.
        auto end = begin + 1;
        auto numBytes = chunks[missing[begin]].size;
        while (end < missing.size()) {
          const auto& previous = chunks[missing[end - 1]];
          const auto& chunk = chunks[missing[end]];
          auto numMoreBytes = chunk.size;
          if (joinsStorageRead(
                  previous.offset + previous.size,
                  chunk.offset,
                  group->limits.maxJoinGapBytes)) {
            numMoreBytes += chunk.offset - (previous.offset + previous.size);
          }
          if (numBytes + numMoreBytes > group->limits.maxBatchBytes) {
            break;
          }
          numBytes += numMoreBytes;
          ++end;
        }
        fillPart(
            group,
            chunks,
            missing,
            begin,
            end,
            numBytes,
            layouts,
            errors,
            later,
            copies);
        begin = end;
      }
      // The fills of other threads are waited for last, when this call
      // holds no lock and no bytes: the single-chunk path waits for the
      // fill, finds the entry, or fills the chunk if that fill failed.
      for (const auto index : later) {
        try {
          auto refusal = Transcoder::Refusal::kNone;
          Transcoder::Layout layout;
          const auto pin = pinDecompressed(
              chunks[index],
              refusal,
              &layout,
              nullptr,
              copies.empty() ? nullptr : &copies[index]);
          if (pin.empty()) {
            layout = {};
            layout.refusal = refusal;
          }
          layouts[index] = std::move(layout);
        } catch (...) {
          errors[index] = std::current_exception();
        }
      }
      int64_t numHelperTasks{0};
      int64_t helperWaitNanos{0};
      {
        std::lock_guard<std::mutex> lock(group->mutex);
        numHelperTasks = group->numHelperTasks;
        helperWaitNanos = group->helperWaitNanos;
      }
      if (numHelperTasks > 0) {
        addCount("cudfKvikioDecompressedHelperTasks", numHelperTasks);
      }
      if (helperWaitNanos > 0) {
        addNanos("cudfKvikioDecompressedHelperWaitNanos", helperWaitNanos);
      }
      addTime("cudfKvikioDecompressedPrepareNanos", start);
    }

    for (auto& layout : layouts) {
      if (!layout.ok()) {
        // A refused chunk has no pages to show.
        const auto refusal = layout.refusal;
        layout = {};
        layout.refusal = refusal;
      }
    }
    for (size_t i = 0; i < layouts.size(); ++i) {
      if ((errors.empty() || errors[i] == nullptr) && !layouts[i].ok()) {
        countRefusal(layouts[i].refusal);
      }
    }
    for (const auto& error : errors) {
      if (error != nullptr) {
        std::rethrow_exception(error);
      }
    }
    return layouts;
  }

  // Calls 'read' for every piece of [offset, offset + bytes) with the range
  // that holds it, the piece's first byte inside the range, its length and
  // its place in the read.
  template <typename Read>
  void forEachDecompressedPiece(size_t offset, size_t bytes, Read&& read) {
    std::shared_ptr<const std::vector<DecompressedRange>> ranges;
    {
      std::lock_guard<std::mutex> lock(decompressedMutex);
      ranges = decompressedRanges;
    }
    VELOX_CHECK_NOT_NULL(ranges);
    size_t done{0};
    while (done < bytes) {
      const auto position = offset + done;
      // The last range that starts at or before 'position'.
      auto it = std::upper_bound(
          ranges->begin(),
          ranges->end(),
          position,
          [](uint64_t value, const DecompressedRange& range) {
            return value < range.offset;
          });
      VELOX_CHECK(
          it != ranges->begin(),
          "Read below the decompressed column chunks: {}",
          position);
      --it;
      VELOX_CHECK_LT(
          position - it->offset,
          it->size,
          "Read between decompressed column chunks");
      const auto begin = position - it->offset;
      const auto numBytes = std::min<size_t>(bytes - done, it->size - begin);
      read(*it, begin, numBytes, done);
      done += numBytes;
    }
  }

  // Pins the decompressed chunk of 'range' for a read. An empty pin means
  // the cache cannot hold the chunk now; 'fetched' then holds the chunk's
  // compressed bytes for decompressUncached().
  cache::CachePin pinForRead(
      const DecompressedRange& range,
      FetchedChunk& fetched) {
    // The range keeps the split representation pinned. Take another shared
    // pin so a registered device copy owns its source through the H2D fence.
    if (range.chunk.splitPin) {
      return *range.chunk.splitPin;
    }
    auto refusal = Transcoder::Refusal::kNone;
    auto pin = pinDecompressed(range.chunk, refusal, nullptr, &fetched);
    if (pin.empty()) {
      VELOX_CHECK(
          refusal == Transcoder::Refusal::kNoCacheSpace,
          "A column chunk that was decompressed when its split was prepared is now refused ({}): {}",
          Transcoder::refusalName(refusal),
          filePath);
      return {};
    }
    VELOX_CHECK_EQ(
        static_cast<uint64_t>(pin.checkedEntry()->size()),
        range.size,
        "A decompressed column chunk changed size after its split was prepared");
    return pin;
  }

  size_t readDecompressedHost(size_t offset, size_t bytes, uint8_t* dst) {
    addCount("cudfKvikioDecompressedReads");
    forEachDecompressedPiece(
        offset,
        bytes,
        [&](const DecompressedRange& range,
            size_t begin,
            size_t numBytes,
            size_t position) {
          FetchedChunk fetched;
          auto pin = pinForRead(range, fetched);
          if (pin.empty()) {
            std::vector<uint8_t> chunk(range.size);
            decompressUncached(
                range.chunk, range.size, chunk.data(), std::move(fetched));
            std::memcpy(dst + position, chunk.data() + begin, numBytes);
            return;
          }
          auto* out = dst + position;
          for (const auto& piece :
               entryRanges(pin.checkedEntry(), begin, numBytes)) {
            std::memcpy(out, piece.data(), piece.size());
            out += piece.size();
          }
          addBytes("cudfKvikioDecompressedHitBytes", numBytes);
        });
    return bytes;
  }

  // Copies bytes [begin, begin + numBytes) of the decompressed chunk in 'pin'
  // to the device, from registered cache memory when it is registered and
  // through the thread's staging slot otherwise, as submitReadyDeviceRead()
  // does for compressed bytes.
  void submitDecompressedCopy(
      cache::CachePin pin,
      size_t begin,
      size_t numBytes,
      uint8_t* dst,
      cuda::stream_ref stream,
      int device,
      SubmittedDeviceRead& result) {
    const auto pieces = entryRanges(pin.checkedEntry(), begin, numBytes);
    if (CacheHostRegistration::enabled()) {
      auto lease = CacheHostRegistration::tryAcquire(
          std::span<const cache::CachePin>(&pin, 1), ioStats);
      if (lease) {
        // Owned by 'result' before any copy is submitted; the caller fences
        // the stream before 'result' goes away on a failure.
        result.sources.push_back({std::move(pin), std::move(*lease)});
        size_t copied{0};
        for (const auto& piece : pieces) {
          CUDF_CUDA_TRY(cudaMemcpyAsync(
              dst + copied,
              piece.data(),
              piece.size(),
              cudaMemcpyHostToDevice,
              stream.get()));
          copied += piece.size();
        }
        result.bytes += copied;
        addBytes("cudfCacheRegisteredH2DBytes", copied);
        addBytes("cudfKvikioCacheHostToDeviceBytes", copied);
        return;
      }
      addBytes("cudfCacheHostRegistrationFallbackBytes", numBytes);
    }
    auto& slot = stagingSlot(device);
    auto* staging = slot.reserve(numBytes);
    auto* out = staging;
    for (const auto& piece : pieces) {
      std::memcpy(out, piece.data(), piece.size());
      out += piece.size();
    }
    pin.clear();
    CUDF_CUDA_TRY(cudaMemcpyAsync(
        dst, staging, numBytes, cudaMemcpyHostToDevice, stream.get()));
    slot.recordCopy(stream.get());
    result.bytes += numBytes;
    addBytes("cudfKvikioCacheHostToDeviceBytes", numBytes);
  }

  // Serves a device read of decompressed chunks. Every source the copies
  // read from stays owned by the result until the caller has fenced the
  // stream.
  SubmittedDeviceRead submitDecompressedDeviceRead(
      size_t offset,
      size_t bytes,
      uint8_t* dst,
      cuda::stream_ref stream,
      int device) {
    const rmm::cuda_set_device_raii scope{rmm::cuda_device_id{device}};
    addCount("cudfKvikioDecompressedReads");
    SubmittedDeviceRead result;
    try {
      forEachDecompressedPiece(
          offset,
          bytes,
          [&](const DecompressedRange& range,
              size_t begin,
              size_t numBytes,
              size_t position) {
            FetchedChunk fetched;
            auto pin = pinForRead(range, fetched);
            if (pin.empty()) {
              // The whole chunk goes through the staging slot; the copy
              // takes the bytes the read asked for.
              auto& slot = stagingSlot(device);
              auto* staging = slot.reserve(range.size);
              decompressUncached(
                  range.chunk, range.size, staging, std::move(fetched));
              CUDF_CUDA_TRY(cudaMemcpyAsync(
                  dst + position,
                  staging + begin,
                  numBytes,
                  cudaMemcpyHostToDevice,
                  stream.get()));
              slot.recordCopy(stream.get());
              result.bytes += numBytes;
              addBytes("cudfKvikioCacheHostToDeviceBytes", numBytes);
              return;
            }
            submitDecompressedCopy(
                std::move(pin),
                begin,
                numBytes,
                dst + position,
                stream,
                device,
                result);
            addBytes("cudfKvikioDecompressedHitBytes", numBytes);
          });
      return result;
    } catch (...) {
      // An earlier piece may still be copying from a source that 'result'
      // releases while unwinding.
      finishDeviceRead(stream, device);
      throw;
    }
  }
};

struct CachingDataSource::State::AsyncRead final
    : CacheReadScheduler::Read,
      std::enable_shared_from_this<AsyncRead> {
  std::shared_ptr<State> state;
  std::shared_ptr<std::promise<SubmittedDeviceRead>> promise;
  size_t offset;
  size_t bytes;
  uint8_t* dst;
  cuda::stream_ref stream;
  int device;
  CacheReadScheduler& scheduler;
  cache::CachePin pin;
  SubmittedDeviceRead result;
  size_t fragmentBytes{0};
  folly::SemiFuture<bool> cacheWait = folly::SemiFuture<bool>::makeEmpty();
  std::future<size_t> hostRead;
  const std::chrono::steady_clock::time_point queued =
      std::chrono::steady_clock::now();
  std::chrono::steady_clock::time_point fillStart;
  std::chrono::steady_clock::time_point cacheWaitStart;
  int attempts{0};
  bool activeFill{false};
  bool started{false};

  AsyncRead(
      std::shared_ptr<State> s,
      std::shared_ptr<std::promise<SubmittedDeviceRead>> p,
      size_t o,
      size_t b,
      uint8_t* d,
      cuda::stream_ref st,
      int dev,
      CacheReadScheduler& sched)
      : state(std::move(s)),
        promise(std::move(p)),
        offset(o),
        bytes(b),
        dst(d),
        stream(st),
        device(dev),
        scheduler(sched) {}

  bool ready() noexcept override {
    if (cacheWait.valid()) {
      return cacheWait.isReady();
    }
    return hostRead.wait_for(std::chrono::seconds(0)) !=
        std::future_status::timeout;
  }

  void endFill() {
    if (std::exchange(activeFill, false)) {
      --activeCacheFills;
      state->addTime("cudfKvikioCacheAsyncFillReadNanos", fillStart);
    }
  }

  void fail(std::exception_ptr error) noexcept override {
    // A std::future destructor need not wait for external writes. Even if
    // scheduling/allocation fails after dispatch, drain before abandoning the
    // exclusive cache allocation or allowing destination destruction.
    if (hostRead.valid()) {
      try {
        hostRead.get();
      } catch (...) {
      }
    }
    if (result.bytes != 0) {
      try {
        finishDeviceRead(stream, device);
      } catch (...) {
      }
    }
    result.sources.clear();
    try {
      endFill();
      state->addCount("cudfKvikioCacheAsyncReadFailures");
    } catch (...) {
    }
    pin.clear();
    promise->set_exception(error);
    scheduler.finished();
  }

  void run() noexcept override {
    try {
      const rmm::cuda_set_device_raii scope{rmm::cuda_device_id{device}};
      if (!std::exchange(started, true)) {
        state->addTime("cudfKvikioCacheAsyncReadQueueNanos", queued);
      }
      if (hostRead.valid()) {
        const auto actual = hostRead.get();
        endFill();
        VELOX_CHECK_EQ(
            actual, fragmentBytes, "Short KvikIO read while filling cache");
        pin.checkedEntry()->setExclusiveToShared();
        state->addBytes("cudfKvikioCacheMissBytes", fragmentBytes);
        copyFragment();
      }
      if (cacheWait.valid()) {
        std::move(cacheWait).get();
        cacheWait = folly::SemiFuture<bool>::makeEmpty();
        state->addTime("cudfKvikioCacheExclusiveWaitNanos", cacheWaitStart);
      }
      while (result.bytes < bytes) {
        const auto remaining = bytes - result.bytes;
        if (++attempts > 32 ||
            remaining > std::numeric_limits<int32_t>::max()) {
          bypass();
          return;
        }
        try {
          pin = state->cache->findOrCreate(
              {state->fileNum.id(), offset + result.bytes},
              remaining,
              true,
              &cacheWait,
              cache::CacheEntrySizePolicy::kAllowSmaller);
        } catch (const VeloxRuntimeError& error) {
          if (error.errorCode() != error_code::kNoCacheSpace) {
            throw;
          }
          bypass();
          return;
        }
        if (pin.empty()) {
          if (cacheWait.valid()) {
            cacheWaitStart = std::chrono::steady_clock::now();
            scheduler.await(shared_from_this());
          } else {
            bypass();
          }
          return;
        }
        auto* entry = pin.checkedEntry();
        entry->getAndClearFirstUseFlag();
        fragmentBytes = State::fragmentSize(pin, remaining);
        if (!entry->isExclusive()) {
          state->recordHit(fragmentBytes, remaining);
          copyFragment();
          continue;
        }
        if (!entry->hasContiguousData()) {
          pin.clear();
          bypass();
          return;
        }
        fillStart = std::chrono::steady_clock::now();
        activeFill = true;
        const auto active = ++activeCacheFills;
        state->addCount("cudfKvikioCacheAsyncFillInFlightSamples", active);
        hostRead = state->delegate->host_read_async(
            offset + result.bytes,
            fragmentBytes,
            reinterpret_cast<uint8_t*>(entry->contiguousData()));
        VELOX_CHECK(hostRead.valid(), "KvikIO returned an invalid read future");
        state->addCount("cudfKvikioCacheAsyncFillSubmitted");
        if (hostRead.wait_for(std::chrono::seconds(0)) ==
            std::future_status::deferred) {
          state->addCount("cudfKvikioCacheDeferredHostReads");
        }
        scheduler.await(shared_from_this());
        return;
      }
      complete();
    } catch (...) {
      fail(std::current_exception());
    }
  }

  void copyFragment() {
    const auto position = result.bytes;
    state->submitReadyDeviceRead(
        std::move(pin),
        offset + position,
        fragmentBytes,
        dst + position,
        stream,
        device,
        result);
    attempts = 0;
  }

  void bypass() {
    state->addCount("cudfKvikioCacheAsyncReadSynchronousFallbacks");
    fragmentBytes = bytes - result.bytes;
    copyFragment();
    complete();
  }

  void complete() {
    promise->set_value(std::move(result));
    scheduler.finished();
  }
};

// A device read of decompressed column chunks. Runs on the remote executor
// under the scheduler's admission, like AsyncRead. A chunk the cache lost
// since the split was prepared is fetched and decompressed again by run(),
// on the executor thread.
struct CachingDataSource::State::DecompressedRead final
    : CacheReadScheduler::Read {
  std::shared_ptr<State> state;
  std::shared_ptr<std::promise<SubmittedDeviceRead>> promise;
  size_t offset;
  size_t bytes;
  uint8_t* dst;
  cuda::stream_ref stream;
  int device;
  CacheReadScheduler& scheduler;

  DecompressedRead(
      std::shared_ptr<State> s,
      std::shared_ptr<std::promise<SubmittedDeviceRead>> p,
      size_t o,
      size_t b,
      uint8_t* d,
      cuda::stream_ref st,
      int dev,
      CacheReadScheduler& sched)
      : state(std::move(s)),
        promise(std::move(p)),
        offset(o),
        bytes(b),
        dst(d),
        stream(st),
        device(dev),
        scheduler(sched) {}

  bool ready() noexcept override {
    // Never parked: run() completes the read.
    return true;
  }

  void fail(std::exception_ptr error) noexcept override {
    try {
      state->addCount("cudfKvikioCacheAsyncReadFailures");
    } catch (...) {
    }
    promise->set_exception(error);
    scheduler.finished();
  }

  void run() noexcept override {
    try {
      // submitDecompressedDeviceRead() fences the stream itself before it
      // lets a failure out.
      promise->set_value(state->submitDecompressedDeviceRead(
          offset, bytes, dst, stream, device));
      scheduler.finished();
    } catch (...) {
      fail(std::current_exception());
    }
  }
};

CachingDataSource::CachingDataSource(
    std::unique_ptr<cudf::io::datasource> delegate,
    std::string_view path,
    cache::AsyncDataCache* cache,
    std::shared_ptr<IoStats> ioStats,
    std::optional<int64_t> modificationTime)
    : state_(
          std::make_shared<State>(
              std::move(delegate),
              path,
              cache,
              std::move(ioStats),
              modificationTime)) {}
CachingDataSource::~CachingDataSource() = default;

size_t CachingDataSource::size() const {
  // The ranges of decompressed column chunks lie above the file.
  return std::max<size_t>(
      state_->delegate->size(),
      state_->decompressedEnd.load(std::memory_order_acquire));
}

ParquetChunkTranscoder::Layout CachingDataSource::prepareDecompressedChunk(
    const ColumnChunk& chunk) {
  auto refusal = ParquetChunkTranscoder::Refusal::kNone;
  ParquetChunkTranscoder::Layout layout;
  const auto pin = state_->pinDecompressed(chunk, refusal, &layout, nullptr);
  if (pin.empty()) {
    VELOX_CHECK(refusal != ParquetChunkTranscoder::Refusal::kNone);
    state_->countRefusal(refusal);
    layout = {};
    layout.refusal = refusal;
  }
  return layout;
}

namespace {

// Calls 'use' with the first 'size' bytes of the entry of 'pin'.
void useCachedBytes(
    const cache::CachePin& pin,
    size_t size,
    const std::function<void(const uint8_t* data, size_t size)>& use) {
  auto* entry = pin.checkedEntry();
  if (entry->hasContiguousData()) {
    use(reinterpret_cast<const uint8_t*>(entry->contiguousData()), size);
    return;
  }
  // An entry another allocator laid out in page runs.
  std::vector<uint8_t> bytes(size);
  auto* dst = bytes.data();
  for (const auto& range : entry->dataRanges(size)) {
    std::memcpy(dst, range.data(), range.size());
    dst += range.size();
  }
  use(bytes.data(), size);
}

} // namespace

bool CachingDataSource::withCachedDecompressedChunk(
    const ColumnChunk& chunk,
    const std::function<void(const uint8_t* data, size_t size)>& use) {
  if (state_->refusalFromMetadata(chunk) !=
      ParquetChunkTranscoder::Refusal::kNone) {
    return false;
  }
  const cache::RawFileCacheKey key{
      state_->decompressedFile().id(), chunk.offset};
  // The pin keeps the entry in the cache until 'use' returns.
  const auto pin = state_->findDecompressed(key);
  if (pin.empty()) {
    return false;
  }
  useCachedBytes(pin, static_cast<size_t>(pin.checkedEntry()->size()), use);
  return true;
}

bool CachingDataSource::withCachedSplitChunk(
    const ColumnChunk& chunk,
    const ParquetPageSplitter::Options& options,
    const std::function<void(const uint8_t* data, size_t size)>& use) {
  if (state_->refusalFromMetadata(chunk) != Transcoder::Refusal::kNone) {
    return false;
  }
  SingleCopy copy;
  copy.options = options;
  Transcoder::Layout layout;
  if (!state_->findSplit(chunk, &copy, layout)) {
    return false;
  }
  useCachedBytes(*copy.pin, layout.size, use);
  return true;
}

size_t CachingDataSource::readUncached(
    uint64_t offset,
    uint64_t size,
    uint8_t* dst) {
  return state_->delegate->host_read(offset, size, dst);
}

uint64_t CachingDataSource::decompressedBaseOffset() const {
  return state_->decompressedBase();
}

void CachingDataSource::setDecompressedRanges(
    std::vector<DecompressedRange> ranges) {
  if (ranges.empty()) {
    return;
  }
  std::sort(
      ranges.begin(),
      ranges.end(),
      [](const DecompressedRange& left, const DecompressedRange& right) {
        return left.offset < right.offset;
      });
  uint64_t end = state_->decompressedBase();
  for (const auto& range : ranges) {
    VELOX_CHECK_GE(
        range.offset, end, "Decompressed column chunk ranges must not overlap");
    VELOX_CHECK_GT(range.size, 0, "Decompressed column chunk range is empty");
    if (range.chunk.splitPin) {
      VELOX_CHECK_EQ(
          range.size,
          static_cast<uint64_t>(range.chunk.splitPin->checkedEntry()->size()),
          "Split column chunk and its virtual range must have the same size");
    }
    end = range.offset + range.size;
  }
  auto installed =
      std::make_shared<const std::vector<DecompressedRange>>(std::move(ranges));
  {
    std::lock_guard<std::mutex> lock(state_->decompressedMutex);
    VELOX_CHECK_NULL(
        state_->decompressedRanges,
        "Decompressed column chunk ranges are set once per data source");
    state_->decompressedRanges = std::move(installed);
  }
  state_->decompressedEnd.store(end, std::memory_order_release);
}

std::vector<ParquetChunkTranscoder::Layout>
CachingDataSource::prepareDecompressedChunks(
    const std::vector<ColumnChunk>& chunks,
    std::span<SingleCopy> copies) {
  return state_->prepareChunks(state_, chunks, copies);
}

bool CachingDataSource::trySplitDecompressedChunk(
    ColumnChunk& chunk,
    Transcoder::Layout& layout,
    const ParquetPageSplitter::Options& options) noexcept {
  if (options.targetRows == 0 || !layout.ok() || chunk.splitPin) {
    return false;
  }
  try {
    if (std::all_of(
            layout.pages.begin(), layout.pages.end(), [&](const auto& page) {
              return page.dictionary ||
                  static_cast<uint32_t>(page.numValues) <= options.targetRows;
            })) {
      state_->addCount(
          "cudfKvikioDecompressedPagesKeptSmall", layout.numDataPages());
      return false;
    }

    const auto file = state_->splitFile(chunk, options);
    const cache::RawFileCacheKey key{file.id(), chunk.offset};
    auto pin = state_->findDecompressed(key);
    Transcoder::Layout rewritten;
    if (pin.empty()) {
      // No new storage read for this optimization. Take the source pin
      // before waiting for scratch space, so that we never wait for an
      // original fill while holding any of its budget or locks.
      auto source = state_->findDecompressed(
          {state_->decompressedFile().id(), chunk.offset});
      if (source.empty() ||
          static_cast<uint64_t>(source.checkedEntry()->size()) != layout.size) {
        return state_->splitFallback();
      }
      const auto limits = decompressedFillLimits();
      DecompressedFillBytes::instance().acquire(
          layout.size, limits.maxBytesInFlight);
      const DecompressedFillBytesGuard bytesGuard(layout.size);
      const DecompressedFillLock fill(key);
      pin = state_->findDecompressed(key);
      if (pin.empty()) {
        ParquetPageSplitter::Result result;
        useCachedBytes(source, layout.size, [&](const uint8_t* bytes, size_t n) {
          result = ParquetPageSplitter::split(bytes, n, layout, options);
        });
        source.clear();
        if (!state_->publishSplit(
                chunk, key, layout, options, result, pin, rewritten, true)) {
          return false;
        }
      }
    }
    if (rewritten.pages.empty()) {
      // On every hit describe the pinned bytes, including when another
      // reader won a race to fill. The file's original offset index no
      // longer describes this representation.
      auto* entry = pin.checkedEntry();
      if (!entry->hasContiguousData()) {
        return state_->splitFallback();
      }
      rewritten = Transcoder::describe(
          reinterpret_cast<const uint8_t*>(entry->contiguousData()),
          entry->size(),
          chunk.numValues);
      if (!rewritten.ok() || rewritten.numDataPages() <= layout.numDataPages() ||
          rewritten.dictionarySize() != layout.dictionarySize() ||
          rewritten.size != static_cast<uint64_t>(entry->size())) {
        return state_->splitFallback();
      }
      state_->addCount("cudfKvikioDecompressedPageSplitHits");
    }
    // Neither assignment can throw after the shared owner is allocated.
    // A later eviction cannot make a reader switch layouts under its footer.
    chunk.splitPin = std::make_shared<cache::CachePin>(std::move(pin));
    layout = std::move(rewritten);
    return true;
  } catch (...) {
    // Optional work, including its scratch allocations and cache fills,
    // must never turn a valid original chunk into a failed read.
    return state_->splitFallback();
  }
}

// static
CachingDataSource::DecompressedFillLimits
CachingDataSource::decompressedFillLimits() {
  return DecompressedFillBounds::instance().get();
}

// static
void CachingDataSource::setDecompressedFillLimitsForTesting(
    const DecompressedFillLimits& limits) {
  DecompressedFillBounds::instance().set(limits);
}

bool CachingDataSource::supports_device_read() const {
  return true;
}
bool CachingDataSource::is_device_read_preferred(size_t bytes) const {
  return state_->delegate->is_device_read_preferred(bytes);
}

std::unique_ptr<cudf::io::datasource::buffer> CachingDataSource::host_read(
    size_t offset,
    size_t bytes) {
  return state_->readHost(offset, bytes);
}
size_t CachingDataSource::host_read(size_t offset, size_t bytes, uint8_t* dst) {
  return state_->readHost(offset, bytes, dst);
}
std::future<std::unique_ptr<cudf::io::datasource::buffer>>
CachingDataSource::host_read_async(size_t offset, size_t bytes) {
  return std::async(std::launch::deferred, [state = state_, offset, bytes] {
    return state->readHost(offset, bytes);
  });
}
std::future<size_t>
CachingDataSource::host_read_async(size_t offset, size_t bytes, uint8_t* dst) {
  return std::async(
      std::launch::deferred, [state = state_, offset, bytes, dst] {
        return state->readHost(offset, bytes, dst);
      });
}

std::future<size_t> CachingDataSource::device_read_async(
    size_t offset,
    size_t bytes,
    uint8_t* dst,
    cuda::stream_ref stream) {
  bytes = state_->clamp(offset, bytes);
  if (bytes == 0) {
    std::promise<size_t> ready;
    ready.set_value(0);
    return ready.get_future();
  }
  VELOX_CHECK_NOT_NULL(dst);
  const auto device = streamDevice(stream);
  auto& scheduler = CacheReadScheduler::instance();
  auto promise = std::make_shared<std::promise<SubmittedDeviceRead>>();
  auto submitted = promise->get_future();
  std::shared_ptr<CacheReadScheduler::Read> read;
  if (state_->isDecompressedOffset(offset)) {
    read = std::make_shared<State::DecompressedRead>(
        state_, promise, offset, bytes, dst, stream, device, scheduler);
  } else {
    read = std::make_shared<State::AsyncRead>(
        state_, promise, offset, bytes, dst, stream, device, scheduler);
  }
  auto published = std::make_shared<std::atomic<bool>>(false);
  // Construct the destination-lifetime fence before publishing any I/O.
  auto completion = std::async(
      std::launch::deferred,
      [completion = DeviceReadCompletion(
           std::move(submitted),
           stream,
           device,
           state_->ioStats,
           published)]() mutable { return completion.get(); });
  published->store(true);
  try {
    scheduler.add(std::move(read));
  } catch (...) {
    promise->set_exception(std::current_exception());
    throw;
  }
  return completion;
}
size_t CachingDataSource::device_read(
    size_t offset,
    size_t bytes,
    uint8_t* dst,
    cuda::stream_ref stream) {
  bytes = state_->clamp(offset, bytes);
  if (bytes == 0) {
    return 0;
  }
  VELOX_CHECK_NOT_NULL(dst);
  const auto device = streamDevice(stream);
  // A synchronous caller may already occupy the connector executor. Queuing
  // the read back to that executor and waiting would deadlock when all its
  // threads are occupied by such callers. Keep scheduling in the async API;
  // perform synchronous reads inline, including the destination-lifetime fence.
  return DeviceReadCompletion::finish(
      state_->isDecompressedOffset(offset)
          ? state_->submitDecompressedDeviceRead(
                offset, bytes, dst, stream, device)
          : state_->submitDeviceRead(offset, bytes, dst, stream, device),
      stream,
      device,
      state_->ioStats);
}
std::unique_ptr<cudf::io::datasource::buffer> CachingDataSource::device_read(
    size_t offset,
    size_t bytes,
    cuda::stream_ref stream) {
  const auto readSize = state_->clamp(offset, bytes);
  rmm::device_buffer result(readSize, stream, get_temp_mr());
  const auto actual = device_read(
      offset, readSize, static_cast<uint8_t*>(result.data()), stream);
  result.resize(actual, stream);
  return datasource::buffer::create(std::move(result));
}

std::unique_ptr<cudf::io::datasource> maybeCacheKvikioDataSource(
    std::unique_ptr<cudf::io::datasource> delegate,
    std::string_view path,
    cache::AsyncDataCache* cache,
    bool cacheable,
    std::shared_ptr<IoStats> ioStats,
    std::optional<int64_t> modificationTime) {
  if (cache == nullptr || !cacheable) {
    return delegate;
  }
  return std::make_unique<CachingDataSource>(
      std::move(delegate), path, cache, std::move(ioStats), modificationTime);
}

} // namespace facebook::velox::cudf_velox::connector::hive
