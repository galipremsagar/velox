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

namespace facebook::velox::cudf_velox {

/// Patch 167: counts of the hybrid stream wait since the process started.
struct HybridStreamWaitCounters {
  /// Waits for a stream.
  int64_t numWaits{0};
  /// Waits that outlasted the spin phase and slept.
  int64_t numSleptWaits{0};
  /// Sleeps of those waits.
  int64_t numSleeps{0};
  /// Time in the spin phase and in the sleep phase, over all threads.
  int64_t spinNanos{0};
  int64_t sleepNanos{0};
  /// Waits that returned a CUDA error.
  int64_t numErrors{0};
  /// The longest wait.
  int64_t maxWaitNanos{0};
};

/// Patch 167: makes every wait for a CUDA stream in this process a hybrid
/// one. The CUDA driver waits for a stream either spinning (the "spin" and
/// "yield" policies), which holds a CPU for the whole wait, or sleeping until
/// an interrupt ("blocking_sync"), which pays a wake-up delay on every wait.
/// The hybrid wait polls the stream with sched_yield() for 'spinMicros', so a
/// short wait returns as fast as under "yield", and then sleeps between polls,
/// 'sleepMicros' at first and 'sleepMicros' longer after every poll up to
/// 'maxSleepMicros', so a long wait holds no CPU. Like the driver's wait, the
/// sleep phase waits for the work queued on the stream before it (an event
/// recorded when the phase starts marks it), not for what other threads
/// queue on the stream meanwhile; the spin phase ends when the stream is
/// empty.
///
/// The waits are issued inside libcudf, the CUDA runtime and other libraries,
/// which offer no hook, so the entry of the driver's cuStreamSynchronize is
/// overwritten with a jump to the hybrid wait: every caller takes it and the
/// driver's own wait is not used again. Waits the driver makes inside other
/// calls (synchronous copies, cudaDeviceSynchronize, event waits) keep the
/// context's policy. The driver's stream wait no longer runs, so what it
/// does besides waiting is left to those calls: a release threshold of the
/// stream-ordered memory pool (CudfConfig::asyncPoolReleaseThresholdPercent)
/// is applied at event and device waits only.
///
/// Must be called while no thread waits for a stream, i.e. at registration.
/// A later call only changes the timings. Returns false, with a warning in
/// the log and the driver's wait left in place, when the platform is not
/// x86-64 Linux or the driver's entry points cannot be found or patched.
bool installHybridStreamWait(
    int64_t spinMicros,
    int64_t sleepMicros,
    int64_t maxSleepMicros);

/// Puts the driver's wait back. For tests: no thread may be inside a wait.
/// Returns false when the hybrid wait was not installed.
bool removeHybridStreamWait();

/// True while the hybrid wait is installed.
bool hybridStreamWaitInstalled();

/// The counts so far.
HybridStreamWaitCounters hybridStreamWaitCounters();

} // namespace facebook::velox::cudf_velox
