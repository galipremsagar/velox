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
#include "velox/experimental/cudf/exec/StreamWait.h"

#include <glog/logging.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <mutex>

#if defined(__x86_64__) && defined(__linux__)
#include <dlfcn.h>
#include <link.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <time.h>
#include <unistd.h>
#endif

namespace facebook::velox::cudf_velox {
namespace {

// The driver's stream and event handles (CUstream and CUevent in cuda.h).
using DriverStream = void*;
using DriverEvent = void*;

// movabs rax, imm64; jmp rax.
constexpr size_t kJumpBytes = 12;

struct WaitState {
  // Serializes install and remove.
  std::mutex mutex;
  // The driver's cuStreamQuery, cuEventCreate, cuEventRecord and
  // cuEventQuery.
  int (*query)(DriverStream){nullptr};
  int (*eventCreate)(DriverEvent*, unsigned){nullptr};
  int (*eventRecord)(DriverEvent, DriverStream){nullptr};
  int (*eventQuery)(DriverEvent){nullptr};
  // Where the jump was written and what it replaced.
  uint8_t* patch{nullptr};
  std::array<uint8_t, kJumpBytes> saved{};
  std::atomic<bool> installed{false};
  std::atomic<int64_t> spinMicros{200};
  std::atomic<int64_t> sleepMicros{50};
  std::atomic<int64_t> maxSleepMicros{200};
  std::atomic<int64_t> numWaits{0};
  std::atomic<int64_t> numSleptWaits{0};
  std::atomic<int64_t> numSleeps{0};
  std::atomic<int64_t> spinNanos{0};
  std::atomic<int64_t> sleepNanos{0};
  std::atomic<int64_t> numErrors{0};
  std::atomic<int64_t> maxWaitNanos{0};
};

// Never destroyed: a wait can run while the process exits.
WaitState& waitState() {
  static auto* const state = new WaitState();
  return *state;
}

#if defined(__x86_64__) && defined(__linux__)

// The driver's result for a stream that still has work queued
// (CUDA_ERROR_NOT_READY in cuda.h).
constexpr int kNotReady = 600;

int64_t nowNanos() {
  timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  return static_cast<int64_t>(now.tv_sec) * 1'000'000'000 + now.tv_nsec;
}

// CU_EVENT_DISABLE_TIMING in cuda.h.
constexpr unsigned kEventDisableTiming = 0x2;

// The calling thread's marker event, created on first use and kept for the
// life of the thread; nullptr when the driver refused one.
DriverEvent threadMarkerEvent() {
  static thread_local DriverEvent event = nullptr;
  static thread_local bool tried = false;
  if (!tried) {
    tried = true;
    if (waitState().eventCreate(&event, kEventDisableTiming) != 0) {
      event = nullptr;
    }
  }
  return event;
}

// Stands in for the driver's cuStreamSynchronize: same argument, same result.
int hybridStreamWait(DriverStream stream) noexcept {
  auto& state = waitState();
  const auto spinNanos =
      state.spinMicros.load(std::memory_order_relaxed) * 1'000;
  const auto start = nowNanos();
  int result;
  while (true) {
    result = state.query(stream);
    if (result != kNotReady || nowNanos() - start >= spinNanos) {
      break;
    }
    sched_yield();
  }
  const auto spinEnd = nowNanos();
  auto end = spinEnd;
  state.numWaits.fetch_add(1, std::memory_order_relaxed);
  state.spinNanos.fetch_add(spinEnd - start, std::memory_order_relaxed);
  if (result == kNotReady) {
    // A sleep of tens of microseconds needs a timer slack below the default
    // 50 microseconds; the slack is the thread's.
    static thread_local bool slackSet = false;
    if (!slackSet) {
      prctl(PR_SET_TIMERSLACK, 1'000UL, 0, 0, 0);
      slackSet = true;
    }
    // The driver's wait ends when the work queued before the call is done. A
    // poll of the stream ends only when the stream is empty, so on a stream
    // other threads keep queuing on, a poll every sleep would also wait for
    // their later work. An event recorded now marks the work to wait for.
    const auto marker = threadMarkerEvent();
    const bool marked =
        marker != nullptr && state.eventRecord(marker, stream) == 0;
    const auto step = state.sleepMicros.load(std::memory_order_relaxed);
    const auto longest = std::max<int64_t>(
        step, state.maxSleepMicros.load(std::memory_order_relaxed));
    auto sleepMicros = step;
    int64_t numSleeps = 0;
    while (result == kNotReady) {
      const timespec pause{0, static_cast<long>(sleepMicros * 1'000)};
      nanosleep(&pause, nullptr);
      ++numSleeps;
      result = marked ? state.eventQuery(marker) : state.query(stream);
      sleepMicros = std::min(sleepMicros + step, longest);
    }
    if (marked && result == 0) {
      // An error of the stream's earlier work is reported by the stream;
      // work queued since the marker is not waited for.
      const auto streamResult = state.query(stream);
      if (streamResult != kNotReady) {
        result = streamResult;
      }
    }
    end = nowNanos();
    state.numSleptWaits.fetch_add(1, std::memory_order_relaxed);
    state.numSleeps.fetch_add(numSleeps, std::memory_order_relaxed);
    state.sleepNanos.fetch_add(end - spinEnd, std::memory_order_relaxed);
  }
  if (result != 0) {
    state.numErrors.fetch_add(1, std::memory_order_relaxed);
  }
  const auto waited = end - start;
  auto longestWait = state.maxWaitNanos.load(std::memory_order_relaxed);
  while (waited > longestWait &&
         !state.maxWaitNanos.compare_exchange_weak(
             longestWait, waited, std::memory_order_relaxed)) {
  }
  return result;
}

// Makes the pages of [address, address + kJumpBytes) writable, or read-only
// and executable again.
bool protectJump(uint8_t* address, bool writable) {
  const auto pageBytes = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
  const auto begin = reinterpret_cast<uintptr_t>(address) & ~(pageBytes - 1);
  const auto end =
      (reinterpret_cast<uintptr_t>(address) + kJumpBytes + pageBytes - 1) &
      ~(pageBytes - 1);
  return mprotect(
             reinterpret_cast<void*>(begin),
             end - begin,
             PROT_READ | PROT_EXEC | (writable ? PROT_WRITE : 0)) == 0;
}

#endif

} // namespace

bool installHybridStreamWait(
    int64_t spinMicros,
    int64_t sleepMicros,
    int64_t maxSleepMicros) {
  auto& state = waitState();
  std::lock_guard<std::mutex> lock(state.mutex);
  state.spinMicros.store(std::max<int64_t>(spinMicros, 0));
  state.sleepMicros.store(std::clamp<int64_t>(sleepMicros, 1, 999'999));
  state.maxSleepMicros.store(std::clamp<int64_t>(maxSleepMicros, 1, 999'999));
  if (state.installed.load()) {
    return true;
  }
#if defined(__x86_64__) && defined(__linux__)
  void* driver = dlopen("libcuda.so.1", RTLD_NOW);
  if (driver == nullptr) {
    LOG(WARNING) << "hybrid stream wait: libcuda.so.1 is not loadable ("
                 << dlerror() << "); the driver's wait stays";
    return false;
  }
  auto* entry = static_cast<uint8_t*>(dlsym(driver, "cuStreamSynchronize"));
  state.query =
      reinterpret_cast<int (*)(DriverStream)>(dlsym(driver, "cuStreamQuery"));
  state.eventCreate = reinterpret_cast<int (*)(DriverEvent*, unsigned)>(
      dlsym(driver, "cuEventCreate"));
  state.eventRecord = reinterpret_cast<int (*)(DriverEvent, DriverStream)>(
      dlsym(driver, "cuEventRecord"));
  state.eventQuery =
      reinterpret_cast<int (*)(DriverEvent)>(dlsym(driver, "cuEventQuery"));
  if (entry == nullptr || state.query == nullptr ||
      state.eventCreate == nullptr || state.eventRecord == nullptr ||
      state.eventQuery == nullptr) {
    LOG(WARNING) << "hybrid stream wait: the driver does not export "
                 << "cuStreamSynchronize, cuStreamQuery or the event calls; "
                 << "the driver's wait stays";
    return false;
  }
  // An entry that starts with endbr64 keeps it: indirect calls land on it.
  static constexpr uint8_t kEndbr64[4] = {0xF3, 0x0F, 0x1E, 0xFA};
  auto* patch = entry + (std::memcmp(entry, kEndbr64, 4) == 0 ? 4 : 0);
  // The jump must not run into the next function.
  Dl_info info;
  const ElfW(Sym)* symbol = nullptr;
  if (dladdr1(
          entry,
          &info,
          reinterpret_cast<void**>(const_cast<ElfW(Sym)**>(&symbol)),
          RTLD_DL_SYMENT) != 0 &&
      symbol != nullptr && symbol->st_size != 0 &&
      symbol->st_size < static_cast<size_t>(patch - entry) + kJumpBytes) {
    LOG(WARNING) << "hybrid stream wait: cuStreamSynchronize is only "
                 << symbol->st_size << " bytes; the driver's wait stays";
    return false;
  }
  if (!protectJump(patch, true)) {
    LOG(WARNING) << "hybrid stream wait: the driver's code cannot be made "
                 << "writable (" << std::strerror(errno)
                 << "); the driver's wait stays";
    return false;
  }
  std::memcpy(state.saved.data(), patch, kJumpBytes);
  std::array<uint8_t, kJumpBytes> jump{
      0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xE0};
  const auto target = reinterpret_cast<uintptr_t>(&hybridStreamWait);
  std::memcpy(jump.data() + 2, &target, sizeof(target));
  std::memcpy(patch, jump.data(), kJumpBytes);
  protectJump(patch, false);
  state.patch = patch;
  state.installed.store(true);
  LOG(INFO) << "hybrid stream wait installed: spin " << state.spinMicros.load()
            << " us, sleep " << state.sleepMicros.load() << " to "
            << state.maxSleepMicros.load() << " us";
  return true;
#else
  LOG(WARNING) << "hybrid stream wait: only on x86-64 Linux; the driver's "
               << "wait stays";
  return false;
#endif
}

bool removeHybridStreamWait() {
  auto& state = waitState();
  std::lock_guard<std::mutex> lock(state.mutex);
  if (!state.installed.load()) {
    return false;
  }
#if defined(__x86_64__) && defined(__linux__)
  if (!protectJump(state.patch, true)) {
    return false;
  }
  std::memcpy(state.patch, state.saved.data(), kJumpBytes);
  protectJump(state.patch, false);
#endif
  state.installed.store(false);
  return true;
}

bool hybridStreamWaitInstalled() {
  return waitState().installed.load();
}

HybridStreamWaitCounters hybridStreamWaitCounters() {
  const auto& state = waitState();
  HybridStreamWaitCounters counters;
  counters.numWaits = state.numWaits.load(std::memory_order_relaxed);
  counters.numSleptWaits = state.numSleptWaits.load(std::memory_order_relaxed);
  counters.numSleeps = state.numSleeps.load(std::memory_order_relaxed);
  counters.spinNanos = state.spinNanos.load(std::memory_order_relaxed);
  counters.sleepNanos = state.sleepNanos.load(std::memory_order_relaxed);
  counters.numErrors = state.numErrors.load(std::memory_order_relaxed);
  counters.maxWaitNanos = state.maxWaitNanos.load(std::memory_order_relaxed);
  return counters;
}

} // namespace facebook::velox::cudf_velox
