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

#include <cerrno>
#include <cstdlib>
#include <system_error>

namespace facebook::velox::cudf_velox {

/// Opt-in WXD/IBM GPU runtime profile (CudfConfig::wxdGpuDefaultsEnabled,
/// key cudf.wxd_gpu_defaults_enabled, default false). Called by registerCudf()
/// during single-threaded GPU registration, before UCXX or KvikIO start, so
/// both read these values as their environment defaults. See
/// WXD_IBM_DEFAULTS.md for the deployment this profile was measured on.
///
/// Only variables that stock UCX 1.22 and stock KvikIO 26.12 understand are
/// set here. It does not set NIC addresses, NUMA bindings, credentials or host
/// kernel tuning. Existing environment values (including explicit empty
/// values) always win.
///
/// @param exchange Supply the UCX transport/rendezvous defaults; pass
///        CudfConfig::exchange so a worker without the GPU exchange leaves UCX
///        alone.
/// @param kvikio Supply the KvikIO remote-I/O defaults used by the KvikIO
///        (cudf.hive.use-buffered-input=false) scan path.
inline void applyWxdGpuEnvironmentDefaults(bool exchange, bool kvikio) {
  const auto setDefault = [](const char* key, const char* value) {
    if (::setenv(key, value, 0) != 0) {
      throw std::system_error(errno, std::generic_category(), key);
    }
  };
  if (exchange) {
    setDefault("UCX_TLS", "tcp,srd,cuda_copy,cuda_ipc");
    setDefault("UCX_MAX_RNDV_RAILS", "1");
    setDefault("UCX_RNDV_PIPELINE_ERROR_HANDLING", "n");
    setDefault("UCX_RNDV_FRAG_SIZE", "cuda:32M");
    setDefault("UCX_RNDV_FRAG_MEM_TYPES", "cuda");
    setDefault("UCX_RNDV_FRAG_ALLOC_COUNT", "host:128,cuda:32");
    setDefault("UCX_SOCKADDR_TLS_PRIORITY", "tcp");
    setDefault("UCX_CUDA_IPC_CACHE", "y");
    setDefault("UCX_CUDA_IPC_CACHE_MAX_REGIONS", "inf");
    setDefault("UCX_CUDA_IPC_CACHE_MAX_SIZE", "16G");
    // Deliberately do not force GET_ZCOPY or private-async local access:
    // those belong to the parked raw/PULL experiment, not this baseline.
  }
  if (kvikio) {
    // KvikIO accepts NUM_THREADS as an alias when NTHREADS is absent.
    if (::getenv("KVIKIO_NUM_THREADS") == nullptr) {
      setDefault("KVIKIO_NTHREADS", "16");
    }
    setDefault("KVIKIO_TASK_SIZE", "33554432");
    // Stock KvikIO stages MULTI_POLL device reads through a bounce buffer and
    // rejects a task larger than it (default 16 MiB), so keep the two equal.
    // The WXD fork received directly into pinned slots and had no such bound.
    setDefault("KVIKIO_BOUNCE_BUFFER_SIZE", "33554432");
    setDefault("KVIKIO_REMOTE_IO_BACKEND", "MULTI_POLL");
    setDefault("KVIKIO_REMOTE_IO_MAX_CONCURRENT_REQUESTS", "128");
    setDefault("KVIKIO_REMOTE_IO_NUM_REACTORS", "4");
    setDefault("KVIKIO_REMOTE_IO_REACTOR_DISPATCH", "PER_CHUNK");
    // The fork-only KVIKIO_REMOTE_DIRECT_RECEIVE and
    // KVIKIO_REMOTE_ADAPTIVE_TCP_MSS knobs are not set: this branch builds
    // against stock KvikIO, which ignores them.
  }
}

} // namespace facebook::velox::cudf_velox
