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
#include "velox/dwio/common/BufferedInput.h"

#include <cudf/io/datasource.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/stream>

#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {

/**
 * @brief Converts Hive-compatible S3 URI schemes to the scheme KvikIO accepts
 *
 * Velox continues to use the original split path for filesystem and metadata
 * operations. This conversion is only for constructing a cuDF/KvikIO data
 * source.
 */
std::string normalizeKvikioUri(std::string_view path);

/// One read of a device read batch: the bytes at [offset, offset + size) of
/// the file are copied to 'dst'. A request that starts at or past the end of
/// the file reads nothing and one that crosses it reads short, like the
/// cudf::io::datasource read contract. 'dst' may be null only when 'size' is
/// zero.
struct DeviceReadRequest {
  size_t offset;
  size_t size;
  uint8_t* dst;
};

// A cudf::io::datasource that serves bytes via Velox BufferedInput so that
// reads benefit from AsyncDataCache / SSD cache and are always returned as
// contiguous buffers.
class BufferedInputDataSource : public cudf::io::datasource {
 public:
  explicit BufferedInputDataSource(
      std::shared_ptr<facebook::velox::dwio::common::BufferedInput> input,
      std::shared_ptr<facebook::velox::IoStats> ioStats = nullptr);

  [[nodiscard]] size_t size() const override;

  std::unique_ptr<datasource::buffer> host_read(size_t offset, size_t size)
      override;

  size_t host_read(size_t offset, size_t size, uint8_t* dst) override;

  std::future<std::unique_ptr<datasource::buffer>> host_read_async(
      size_t offset,
      size_t size) override;

  std::future<size_t> host_read_async(size_t offset, size_t size, uint8_t* dst)
      override;

  [[nodiscard]] bool supports_device_read() const override;

  [[nodiscard]] bool is_device_read_preferred(size_t size) const override;

  std::unique_ptr<datasource::buffer> device_read(
      size_t offset,
      size_t size,
      cuda::stream_ref stream) override;

  size_t device_read(
      size_t offset,
      size_t size,
      uint8_t* dst,
      cuda::stream_ref stream) override;

  std::future<size_t> device_read_async(
      size_t offset,
      size_t size,
      uint8_t* dst,
      cuda::stream_ref stream) override;

  /// Reads one immutable batch of requests, so that cache-backed, retained and
  /// copied host sources of the whole batch share one staged (or direct)
  /// host-to-device transfer and one completion. 'requests' is copied before
  /// return. The result holds the bytes read per request, in request order.
  /// The future completes once every destination has been written on
  /// 'stream'; discarding it without waiting still drains the batch first, so
  /// destinations and retained host sources may be released afterwards.
  /// Velox-side replacement for the batch read interface of the cuDF fork;
  /// device_read_async() routes a one-element batch through it.
  std::future<std::vector<size_t>> deviceReadBatchAsync(
      cudf::host_span<DeviceReadRequest const> requests,
      cuda::stream_ref stream);

 private:
  void readContiguous(size_t offset, size_t size, uint8_t* dst);

  std::shared_ptr<facebook::velox::dwio::common::BufferedInput> input_;
  std::shared_ptr<facebook::velox::IoStats> ioStats_;
  const size_t fileSize_;
  // BufferedInput enqueue/load state is mutable and must not be interleaved by
  // concurrent datasource reads. The shared ownership lets asynchronous work
  // finish safely after the datasource itself is released.
  std::shared_ptr<std::mutex> inputMutex_{std::make_shared<std::mutex>()};
};

} // namespace facebook::velox::cudf_velox::connector::hive
