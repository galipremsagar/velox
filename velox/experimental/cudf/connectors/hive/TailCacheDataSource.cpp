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
#include "velox/experimental/cudf/connectors/hive/TailCacheDataSource.h"

#include "velox/common/base/Exceptions.h"
#include "velox/common/base/RuntimeMetrics.h"

#include <fmt/format.h>
#include <glog/logging.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <unordered_map>
#include <utility>

namespace facebook::velox::cudf_velox::connector::hive {

namespace {

using TailPtr = std::shared_ptr<const std::vector<uint8_t>>;

constexpr const char* kTailCacheHits = "cudfTailCacheHits";
constexpr const char* kTailCacheMisses = "cudfTailCacheMisses";
constexpr const char* kTailCacheFillBytes = "cudfTailCacheFillBytes";
constexpr const char* kTailCacheServedBytes = "cudfTailCacheServedBytes";
constexpr const char* kTailCacheForwardedReads = "cudfTailCacheForwardedReads";

// A temporary file older than this was left by a writer that died between
// the write and the rename; a live writer finishes within milliseconds.
constexpr auto kStaleTemporaryFileAge = std::chrono::minutes(10);

// The tails this process has loaded, so that a later split of the same file
// does not read the shared directory again. Bounded in bytes: beyond the
// bound the oldest entries are dropped, and a dropped tail is reloaded from
// the directory when needed.
class TailMemoryCache {
 public:
  TailPtr get(const std::string& key) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(key);
    return it == entries_.end() ? nullptr : it->second;
  }

  void put(const std::string& key, TailPtr value, std::size_t maxBytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (const auto it = entries_.find(key); it != entries_.end()) {
      bytes_ -= it->second->size();
      bytes_ += value->size();
      it->second = std::move(value);
      return;
    }
    bytes_ += value->size();
    entries_.emplace(key, std::move(value));
    order_.push_back(key);
    while (bytes_ > maxBytes && !order_.empty()) {
      const auto oldest = entries_.find(order_.front());
      order_.pop_front();
      if (oldest != entries_.end()) {
        bytes_ -= oldest->second->size();
        entries_.erase(oldest);
      }
    }
  }

  void clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    entries_.clear();
    order_.clear();
    bytes_ = 0;
  }

 private:
  std::mutex mutex_;
  std::unordered_map<std::string, TailPtr> entries_;
  // The keys in insertion order, the oldest first.
  std::deque<std::string> order_;
  std::size_t bytes_{0};
};

TailMemoryCache& memoryCache() {
  static TailMemoryCache cache;
  return cache;
}

// Misses of this process, counted to schedule the directory scan.
std::atomic<uint64_t> missCounter{0};

// Temporary file names of this process, unique by this counter and the pid.
std::atomic<uint64_t> temporaryNameCounter{0};

uint64_t fnv1a64(std::string_view s) {
  uint64_t hash = 1469598103934665603ULL;
  for (const unsigned char c : s) {
    hash ^= c;
    hash *= 1099511628211ULL;
  }
  return hash;
}

void addCounter(
    const std::shared_ptr<IoStats>& ioStats,
    const char* name,
    int64_t value,
    RuntimeCounter::Unit unit = RuntimeCounter::Unit::kNone) {
  if (ioStats) {
    ioStats->addCounter(name, RuntimeCounter(value, unit));
  }
}

// The size of the wrapped datasource, which must exist.
size_t checkedSize(const std::unique_ptr<cudf::io::datasource>& delegate) {
  VELOX_CHECK_NOT_NULL(delegate, "TailCacheDataSource needs a datasource");
  return delegate->size();
}

// Removes the stale temporary files of the directory and, when it holds more
// than 'maxFiles' tail files, the oldest tails down to 90% of the cap. Other
// files are left alone. Best effort: an error ends the scan and is logged.
void enforceMaxFiles(const std::filesystem::path& dir, std::size_t maxFiles) {
  try {
    std::error_code ec;
    std::vector<
        std::pair<std::filesystem::file_time_type, std::filesystem::path>>
        tails;
    std::vector<std::filesystem::path> staleTemporaries;
    const auto now = std::filesystem::file_time_type::clock::now();
    const std::filesystem::directory_iterator end;
    for (auto it = std::filesystem::directory_iterator(dir, ec);
         !ec && it != end;
         it.increment(ec)) {
      std::error_code entryEc;
      if (!it->is_regular_file(entryEc) || entryEc) {
        continue;
      }
      const auto extension = it->path().extension();
      if (extension == ".tail") {
        tails.emplace_back(it->last_write_time(entryEc), it->path());
      } else if (extension == ".tmp") {
        const auto written = it->last_write_time(entryEc);
        if (!entryEc && now - written > kStaleTemporaryFileAge) {
          staleTemporaries.push_back(it->path());
        }
      }
    }
    for (const auto& file : staleTemporaries) {
      std::filesystem::remove(file, ec);
    }
    if (!staleTemporaries.empty()) {
      LOG(INFO) << "Parquet tail cache: removed " << staleTemporaries.size()
                << " stale temporary file(s) from " << dir.string();
    }
    if (tails.size() <= maxFiles) {
      return;
    }
    std::sort(tails.begin(), tails.end());
    const auto toRemove = tails.size() - (maxFiles * 9) / 10;
    for (std::size_t i = 0; i < toRemove && i < tails.size(); ++i) {
      std::filesystem::remove(tails[i].second, ec);
    }
    LOG(INFO) << "Parquet tail cache: removed " << toRemove
              << " oldest entries of " << tails.size() << " from "
              << dir.string();
  } catch (const std::exception& e) {
    LOG_FIRST_N(WARNING, 3) << "Parquet tail cache: scan of " << dir.string()
                            << " failed: " << e.what();
  }
}

// The tail stored in 'file', or null when the file is missing or does not
// hold exactly 'expectedLength' bytes.
TailPtr readTailFile(const std::filesystem::path& file, size_t expectedLength) {
  std::error_code ec;
  const auto fileSize = std::filesystem::file_size(file, ec);
  if (ec || fileSize != expectedLength) {
    return nullptr;
  }
  std::ifstream in(file, std::ios::binary);
  if (!in) {
    return nullptr;
  }
  auto data = std::make_shared<std::vector<uint8_t>>(expectedLength);
  in.read(reinterpret_cast<char*>(data->data()), expectedLength);
  if (static_cast<size_t>(in.gcount()) != expectedLength) {
    return nullptr;
  }
  return data;
}

// Writes 'data' to a temporary name in 'dir' and renames it to 'file', so
// that a reader never sees a partial file. Best effort: a failure leaves the
// cache to the in-process copies and is reported once.
void writeTailFile(
    const std::filesystem::path& dir,
    const std::filesystem::path& file,
    const std::vector<uint8_t>& data) {
  try {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    // Unique within the process by the counter and across the processes of
    // the host by the pid; the rename publishes the file atomically.
    const auto tmpName = fmt::format(
        ".{}.{}.{}.tmp",
        file.filename().string(),
        ::getpid(),
        temporaryNameCounter.fetch_add(1));
    const auto tmp = dir / tmpName;
    {
      std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
      if (!out) {
        LOG_FIRST_N(WARNING, 3)
            << "Parquet tail cache: cannot create " << tmp.string()
            << "; tails are kept in memory only";
        return;
      }
      out.write(reinterpret_cast<const char*>(data.data()), data.size());
      if (!out) {
        LOG_FIRST_N(WARNING, 3)
            << "Parquet tail cache: cannot write " << tmp.string();
        std::filesystem::remove(tmp, ec);
        return;
      }
    }
    std::filesystem::rename(tmp, file, ec);
    if (ec) {
      LOG_FIRST_N(WARNING, 3)
          << "Parquet tail cache: cannot rename " << tmp.string() << " to "
          << file.string() << ": " << ec.message();
      std::filesystem::remove(tmp, ec);
    }
  } catch (const std::exception& e) {
    LOG_FIRST_N(WARNING, 3) << "Parquet tail cache: cannot store "
                            << file.string() << ": " << e.what();
  }
}

// A read answered from the tail: a view of the cached bytes that keeps the
// tail alive for as long as the caller holds the buffer.
class TailBuffer final : public cudf::io::datasource::buffer {
 public:
  TailBuffer(TailPtr tail, size_t offset, size_t size)
      : tail_(std::move(tail)), data_(tail_->data() + offset), size_(size) {}

  size_t size() const override {
    return size_;
  }

  const uint8_t* data() const override {
    return data_;
  }

 private:
  TailPtr tail_;
  const uint8_t* data_;
  size_t size_;
};

} // namespace

TailCacheDataSource::TailCacheDataSource(
    std::unique_ptr<cudf::io::datasource> delegate,
    std::string path,
    TailCacheOptions options,
    std::shared_ptr<IoStats> ioStats)
    : delegate_(std::move(delegate)),
      path_(std::move(path)),
      options_(std::move(options)),
      ioStats_(std::move(ioStats)),
      size_(checkedSize(delegate_)),
      tailOffset_(size_ > options_.tailBytes ? size_ - options_.tailBytes : 0),
      tailLength_(size_ - tailOffset_) {}

size_t TailCacheDataSource::size() const {
  return size_;
}

bool TailCacheDataSource::supports_device_read() const {
  return delegate_->supports_device_read();
}

bool TailCacheDataSource::is_device_read_preferred(size_t size) const {
  return delegate_->is_device_read_preferred(size);
}

// static
std::string TailCacheDataSource::cacheFileName(
    std::string_view path,
    size_t fileSize,
    size_t tailLength,
    std::optional<int64_t> modificationTime) {
  auto name = fmt::format("{:016x}-{}-{}", fnv1a64(path), fileSize, tailLength);
  if (modificationTime.has_value()) {
    name += fmt::format("-{}", *modificationTime);
  }
  return name + ".tail";
}

// static
void TailCacheDataSource::clearMemoryCacheForTesting() {
  memoryCache().clear();
}

bool TailCacheDataSource::inTail(size_t offset, size_t size) const {
  // A read past the end of the file is left to the wrapped datasource, which
  // clamps it; so is an empty read, which loads nothing.
  return tailLength_ > 0 && size > 0 && offset >= tailOffset_ &&
      offset <= size_ && size <= size_ - offset;
}

void TailCacheDataSource::noteForwarded(size_t offset, size_t size) {
  // Counts a read that overlaps [tailOffset_, size_) but is forwarded: one
  // crossing the tail boundary (cuDF's speculative read when
  // LIBCUDF_PARQUET_METADATA_SIZE_HINT exceeds the tail, a footer or a page
  // index longer than the tail) or one past the end of the file.
  if (tailLength_ == 0 || size == 0 || offset >= size_) {
    return;
  }
  if (offset >= tailOffset_ || size > tailOffset_ - offset) {
    addCounter(ioStats_, kTailCacheForwardedReads, 1);
  }
}

std::shared_ptr<const std::vector<uint8_t>> TailCacheDataSource::tail() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (tail_) {
    return tail_;
  }
  const auto fileName =
      cacheFileName(path_, size_, tailLength_, options_.modificationTime);
  auto& memory = memoryCache();
  if (auto cached = memory.get(fileName)) {
    tail_ = std::move(cached);
    addCounter(ioStats_, kTailCacheHits, 1);
    return tail_;
  }
  const std::filesystem::path dir(options_.directory);
  const auto file = dir / fileName;
  if (auto fromDisk = readTailFile(file, tailLength_)) {
    tail_ = std::move(fromDisk);
    memory.put(fileName, tail_, options_.memoryCacheBytes);
    addCounter(ioStats_, kTailCacheHits, 1);
    return tail_;
  }
  // Miss: one ranged read of the whole tail from the wrapped datasource.
  auto buffer = delegate_->host_read(tailOffset_, tailLength_);
  VELOX_CHECK_NOT_NULL(
      buffer, "Parquet tail read returned no buffer for {}", path_);
  VELOX_CHECK_EQ(
      buffer->size(),
      tailLength_,
      "Short Parquet tail read for {} at offset {}",
      path_,
      tailOffset_);
  auto data = std::make_shared<std::vector<uint8_t>>(
      buffer->data(), buffer->data() + buffer->size());
  tail_ = data;
  memory.put(fileName, tail_, options_.memoryCacheBytes);
  writeTailFile(dir, file, *data);
  addCounter(ioStats_, kTailCacheMisses, 1);
  addCounter(
      ioStats_,
      kTailCacheFillBytes,
      static_cast<int64_t>(tailLength_),
      RuntimeCounter::Unit::kBytes);
  const auto interval =
      std::max<std::size_t>(options_.evictionCheckInterval, 1);
  if ((missCounter.fetch_add(1) + 1) % interval == 0) {
    enforceMaxFiles(dir, options_.maxFiles);
  }
  return tail_;
}

std::unique_ptr<cudf::io::datasource::buffer> TailCacheDataSource::host_read(
    size_t offset,
    size_t size) {
  if (!inTail(offset, size)) {
    noteForwarded(offset, size);
    return delegate_->host_read(offset, size);
  }
  auto cached = tail();
  addCounter(
      ioStats_,
      kTailCacheServedBytes,
      static_cast<int64_t>(size),
      RuntimeCounter::Unit::kBytes);
  const auto* begin = cached->data() + (offset - tailOffset_);
  // cuDF reads the footer length word through a struct pointer at the end of
  // the buffer, so a buffer must start as aligned as a fresh allocation; a
  // view that would start at an unaligned address is copied instead.
  if (reinterpret_cast<std::uintptr_t>(begin) % alignof(std::max_align_t) !=
      0) {
    return cudf::io::datasource::buffer::create(
        std::vector<uint8_t>(begin, begin + size));
  }
  return std::make_unique<TailBuffer>(
      std::move(cached), offset - tailOffset_, size);
}

size_t
TailCacheDataSource::host_read(size_t offset, size_t size, uint8_t* dst) {
  if (!inTail(offset, size)) {
    noteForwarded(offset, size);
    return delegate_->host_read(offset, size, dst);
  }
  auto cached = tail();
  std::memcpy(dst, cached->data() + (offset - tailOffset_), size);
  addCounter(
      ioStats_,
      kTailCacheServedBytes,
      static_cast<int64_t>(size),
      RuntimeCounter::Unit::kBytes);
  return size;
}

std::future<std::unique_ptr<cudf::io::datasource::buffer>>
TailCacheDataSource::host_read_async(size_t offset, size_t size) {
  if (!inTail(offset, size)) {
    noteForwarded(offset, size);
    return delegate_->host_read_async(offset, size);
  }
  return std::async(std::launch::deferred, [this, offset, size] {
    return host_read(offset, size);
  });
}

std::future<size_t>
TailCacheDataSource::host_read_async(size_t offset, size_t size, uint8_t* dst) {
  if (!inTail(offset, size)) {
    noteForwarded(offset, size);
    return delegate_->host_read_async(offset, size, dst);
  }
  return std::async(std::launch::deferred, [this, offset, size, dst] {
    return host_read(offset, size, dst);
  });
}

std::future<size_t> TailCacheDataSource::device_read_async(
    size_t offset,
    size_t size,
    uint8_t* dst,
    cuda::stream_ref stream) {
  return delegate_->device_read_async(offset, size, dst, stream);
}

size_t TailCacheDataSource::device_read(
    size_t offset,
    size_t size,
    uint8_t* dst,
    cuda::stream_ref stream) {
  return delegate_->device_read(offset, size, dst, stream);
}

std::unique_ptr<cudf::io::datasource::buffer> TailCacheDataSource::device_read(
    size_t offset,
    size_t size,
    cuda::stream_ref stream) {
  return delegate_->device_read(offset, size, stream);
}

std::unique_ptr<cudf::io::datasource> maybeTailCacheDataSource(
    std::unique_ptr<cudf::io::datasource> delegate,
    std::string_view path,
    const TailCacheOptions& options,
    std::shared_ptr<IoStats> ioStats) {
  if (options.directory.empty() || options.tailBytes == 0 || !delegate) {
    return delegate;
  }
  return std::make_unique<TailCacheDataSource>(
      std::move(delegate), std::string(path), options, std::move(ioStats));
}

} // namespace facebook::velox::cudf_velox::connector::hive
