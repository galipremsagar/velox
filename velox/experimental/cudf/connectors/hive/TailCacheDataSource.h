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

#include "velox/common/file/File.h"

#include <cudf/io/datasource.hpp>

#include <cuda/stream_ref>

#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {

/// Settings of the per-host Parquet tail cache, from the connector properties
/// cudf.hive.footer-cache-dir, cudf.hive.footer-cache-tail-bytes and
/// cudf.hive.footer-cache-max-files (CudfHiveConfig) and from the split.
struct TailCacheOptions {
  /// Directory holding one small file per cached tail; empty disables the
  /// cache. On a filesystem shared by every worker process of the host (the
  /// deployment uses /dev/shm, which the worker containers share under
  /// ipc: host) one worker's first touch of a file serves the others.
  std::string directory;

  /// Bytes from the end of the file that are cached. Must cover the footer
  /// length word, the footer and, when the file has one, the page index, and
  /// must be at least cuDF's speculative footer read
  /// (LIBCUDF_PARQUET_METADATA_SIZE_HINT, default 64 KiB): a read that
  /// crosses the tail boundary is forwarded, not served.
  std::size_t tailBytes{256 << 10};

  /// Soft cap on the number of tail files in 'directory'. When a scan of the
  /// directory finds more, the oldest are removed down to 90% of the cap.
  std::size_t maxFiles{65536};

  /// Modification time of the file when the split carries one (Presto's
  /// $file_modified_time info column, or FileProperties::modificationTime).
  /// It is part of the cache file name, so that a file rewritten with the
  /// same size under the same path is a new key. Without it the name holds
  /// the path hash, the file size and the tail length only.
  std::optional<int64_t> modificationTime{};

  /// The directory is scanned, against the cap and for stale temporary
  /// files, every this many misses of the process; a scan lists every file
  /// of the directory. Tests set 1.
  std::size_t evictionCheckInterval{512};

  /// Bytes of tails the process keeps in memory across instances, so that a
  /// later split of a file this process has seen does not read the directory
  /// again. Beyond the bound the oldest tails are dropped; a dropped tail is
  /// reloaded from the directory. 1024 tails of 256 KiB at the default.
  std::size_t memoryCacheBytes{256 << 20};
};

/// Wraps a cudf::io::datasource and answers host reads that lie inside the
/// last 'tailBytes' of the file from a cached copy of that tail. cuDF reads
/// the Parquet footer length word and the footer in one speculative host read
/// of the last 64 KiB (LIBCUDF_PARQUET_METADATA_SIZE_HINT) and the page index
/// in a second host read, so with the tail cached a split of an already seen
/// file sends no request to the storage before its column chunks.
///
/// The first instance to touch a file reads the whole tail from the wrapped
/// datasource with one ranged read and stores it as one file in the shared
/// directory, written to a temporary name and renamed into place; later
/// instances, in this process or in another worker of the host, read that
/// file instead, and a process also keeps the tails it loaded in memory. The
/// file name holds a hash of the path, the file size, the tail length and,
/// when the split carries one, the file's modification time, so an object
/// rewritten with a different size or a different modification time never
/// serves a stale tail.
///
/// Every other read - reads that cross the tail boundary, reads past the end
/// of the file and in particular all device reads of column chunks - is
/// forwarded to the wrapped datasource unchanged, as are supports_device_read
/// and is_device_read_preferred. Instances are thread-safe; different
/// instances of one file may each fill the cache once. Cache maintenance
/// (the directory file, the directory scan) is best effort and never fails a
/// read: a directory that cannot be written leaves the cache in memory.
///
/// Counters (IoStats): cudfTailCacheHits and cudfTailCacheMisses count
/// instances whose tail came from the cache or from the wrapped datasource,
/// cudfTailCacheFillBytes the bytes read to fill it, cudfTailCacheServedBytes
/// the bytes of host reads answered from it, and cudfTailCacheForwardedReads
/// the host reads that touched the tail but had to be forwarded (a tail too
/// short for the footer, the page index or cuDF's speculative read).
class TailCacheDataSource final : public cudf::io::datasource {
 public:
  TailCacheDataSource(
      std::unique_ptr<cudf::io::datasource> delegate,
      std::string path,
      TailCacheOptions options,
      std::shared_ptr<IoStats> ioStats);
  ~TailCacheDataSource() override = default;

  size_t size() const override;
  bool supports_device_read() const override;
  bool is_device_read_preferred(size_t size) const override;

  std::unique_ptr<datasource::buffer> host_read(size_t offset, size_t size)
      override;
  size_t host_read(size_t offset, size_t size, uint8_t* dst) override;
  std::future<std::unique_ptr<datasource::buffer>> host_read_async(
      size_t offset,
      size_t size) override;
  std::future<size_t> host_read_async(size_t offset, size_t size, uint8_t* dst)
      override;

  std::future<size_t> device_read_async(
      size_t offset,
      size_t size,
      uint8_t* dst,
      cuda::stream_ref stream) override;
  size_t device_read(
      size_t offset,
      size_t size,
      uint8_t* dst,
      cuda::stream_ref stream) override;
  std::unique_ptr<datasource::buffer>
  device_read(size_t offset, size_t size, cuda::stream_ref stream) override;

  /// Offset of the first cached byte of the file.
  size_t tailOffset() const {
    return tailOffset_;
  }

  /// Number of cached bytes: 'tailBytes', or the file size when smaller.
  size_t tailLength() const {
    return tailLength_;
  }

  /// Name of the file in the cache directory that holds the last
  /// 'tailLength' bytes of the object at 'path' whose size is 'fileSize' and
  /// whose modification time, when known, is 'modificationTime'.
  static std::string cacheFileName(
      std::string_view path,
      size_t fileSize,
      size_t tailLength,
      std::optional<int64_t> modificationTime = std::nullopt);

  /// Drops the tails this process keeps in memory, so that the next instance
  /// reads the shared directory again. For tests.
  static void clearMemoryCacheForTesting();

 private:
  // Whether [offset, offset + size) lies inside the cached tail.
  bool inTail(size_t offset, size_t size) const;

  // Counts a forwarded host read that overlaps the cached tail.
  void noteForwarded(size_t offset, size_t size);

  // The cached tail, loaded from memory, from the shared directory or from
  // the wrapped datasource on first use.
  std::shared_ptr<const std::vector<uint8_t>> tail();

  std::unique_ptr<cudf::io::datasource> delegate_;
  const std::string path_;
  const TailCacheOptions options_;
  std::shared_ptr<IoStats> ioStats_;
  const size_t size_;
  const size_t tailOffset_;
  const size_t tailLength_;
  std::mutex mutex_;
  std::shared_ptr<const std::vector<uint8_t>> tail_;
};

/// Wraps 'delegate' in a TailCacheDataSource when 'options.directory' is
/// non-empty and 'options.tailBytes' is positive; otherwise returns it as is.
std::unique_ptr<cudf::io::datasource> maybeTailCacheDataSource(
    std::unique_ptr<cudf::io::datasource> delegate,
    std::string_view path,
    const TailCacheOptions& options,
    std::shared_ptr<IoStats> ioStats = nullptr);

} // namespace facebook::velox::cudf_velox::connector::hive
