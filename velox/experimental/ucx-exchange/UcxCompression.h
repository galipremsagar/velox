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

#include <cstdint>
#include <exception>
#include <optional>
#include <vector>

#include <cuda_runtime_api.h>
#include <rmm/device_buffer.hpp>
#include <cuda/stream_ref>

/// Whole-blob GPU compression for the UCX exchange payload.
/// Wraps the DietGPU byte-rANS codec. The blob is split into
/// fixed-size segments compressed as one batch (intra-blob parallelism);
/// the compressed buffer is the plain concatenation of the segments and the
/// per-segment sizes travel in the wire metadata (MetadataMsg
/// remainingBytes), so decode needs no device-side header parsing.
namespace facebook::velox::ucx_exchange {

/// Endpoint transport lists describe available lanes, not the protocol chosen
/// for a particular payload. Preserve the conservative veto on unknown
/// endpoints; the opt-in only allows known IPC/mixed endpoints through to the
/// ordinary codec size/gain/adaptive checks.
inline bool compressionAllowedForEndpoint(
    std::optional<bool> usesCudaIpc,
    bool allowCudaIpc) {
  return usesCudaIpc.has_value() && (!*usesCudaIpc || allowCudaIpc);
}

/// Patch 99-failover: true when 'ptr' is managed (unified) memory, which the
/// cudf.managed_failover_enabled fallback hands out once the device is full.
/// False for device, host and unknown pointers; a failed query is cleared.
inline bool isManagedMemory(const void* ptr) {
  if (ptr == nullptr) {
    return false;
  }
  cudaPointerAttributes attributes{};
  if (cudaPointerGetAttributes(&attributes, ptr) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return attributes.type == cudaMemoryTypeManaged;
}

/// Patch 99-failover: the gate above for a page that may be managed memory.
/// UCX moves a managed page through cuda_copy whatever lanes the endpoint
/// has (cuda_ipc serves plain device memory only), so the IPC veto, there
/// because the codec cannot beat an IPC copy, does not apply to it: it is
/// judged as the page of a non-IPC endpoint.
inline bool compressionAllowedForEndpoint(
    std::optional<bool> usesCudaIpc,
    bool allowCudaIpc,
    bool managedPage) {
  return compressionAllowedForEndpoint(
      managedPage ? std::optional<bool>{false} : usesCudaIpc, allowCudaIpc);
}

/// Settles 'stream' when the enclosing scope unwinds with an exception. The
/// codecs enqueue kernels and copies that read the caller's input and then
/// allocate temporaries (an allocation throws rmm::out_of_memory on an
/// exhausted device), so without this a caller that frees its input on another
/// stream after the throw would free memory those reads are still queued on.
/// Declared first in a codec function it is destroyed last, after the
/// function's rmm temporaries have enqueued their stream-ordered frees, and
/// waits for all of it. The status of the wait is ignored: the function is
/// already failing. On the normal path it does nothing.
class SettleStreamOnUnwind {
 public:
  explicit SettleStreamOnUnwind(cuda::stream_ref stream)
      : stream_{stream}, uncaughtOnEntry_{std::uncaught_exceptions()} {}

  SettleStreamOnUnwind(const SettleStreamOnUnwind&) = delete;
  SettleStreamOnUnwind& operator=(const SettleStreamOnUnwind&) = delete;

  ~SettleStreamOnUnwind() {
    if (std::uncaught_exceptions() > uncaughtOnEntry_) {
      (void)cudaStreamSynchronize(stream_.get());
    }
  }

 private:
  cuda::stream_ref stream_;
  int uncaughtOnEntry_;
};

/// Codec identifiers carried on the wire.
enum class ExchangeCodec : int64_t {
  kNone = 0,
  kByteRans = 1, // DietGPU order-0 byte-rANS, precision 10
};

/// Segment size for batched whole-blob compression.
constexpr std::size_t kCompressSegmentBytes = 32u << 20; // 32 MiB

struct CompressResult {
  /// False when compression would not pay (incompressible or tiny input);
  /// the caller must send the original buffer uncompressed.
  bool used{false};
  rmm::device_buffer data; // concatenated compressed segments
  std::vector<uint32_t> segSizes; // compressed bytes per segment

  /// Cheap telemetry retained even when the candidate is rejected. This lets
  /// callers distinguish "not attempted" from "attempted but did not pay"
  /// without adding CUDA events or synchronization.
  struct Stats {
    bool attempted{false};
    std::size_t inputBytes{0};
    std::size_t candidateBytes{0}; // 16-byte-padded bytes if transmitted
  } stats;
};

/// Compresses `size` bytes at `src` (device memory) on `stream`.
/// Synchronizes `stream` once (to compact segments); the result is ready to
/// hand to UCX after the caller's usual pre-send synchronize.
CompressResult compressBlob(
    const void* src,
    std::size_t size,
    cuda::stream_ref stream,
    double minGain = 0.02,
    std::size_t minBytes = 1u << 16);

/// Decompresses a kByteRans blob (concatenated segments of `segSizes`
/// compressed bytes each, `uncompressedBytes` total output) into a new
/// device buffer on `stream`. Byte-exact; throws on decode failure.

rmm::device_buffer decompressBlob(
    const void* src,
    const std::vector<uint32_t>& segSizes,
    std::size_t uncompressedBytes,
    cuda::stream_ref stream);

} // namespace facebook::velox::ucx_exchange
