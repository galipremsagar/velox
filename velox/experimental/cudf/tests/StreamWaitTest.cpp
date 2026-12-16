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

#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

#include <cstdint>

namespace facebook::velox::cudf_velox {
namespace {

// A stream and a device buffer of its own; the hybrid wait is removed again
// when the test ends.
class StreamWaitTest : public testing::Test {
 protected:
  static constexpr size_t kBytes{256UL << 20};

  void SetUp() override {
    ASSERT_EQ(cudaSuccess, cudaFree(nullptr));
    ASSERT_EQ(
        cudaSuccess, cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&device_, kBytes));
  }

  void TearDown() override {
    removeHybridStreamWait();
    if (device_ != nullptr) {
      cudaFree(device_);
    }
    if (stream_ != nullptr) {
      cudaStreamDestroy(stream_);
    }
  }

  // Queues 'numFills' fills of the whole buffer, the last one with 'value'.
  void queueFills(int numFills, uint8_t value) {
    for (int i = 0; i < numFills; ++i) {
      ASSERT_EQ(
          cudaSuccess,
          cudaMemsetAsync(
              device_, i + 1 == numFills ? value : 0, kBytes, stream_));
    }
  }

  // The last byte of the buffer, read with a synchronous copy.
  uint8_t lastByte() {
    uint8_t byte{0};
    EXPECT_EQ(
        cudaSuccess,
        cudaMemcpy(
            &byte,
            static_cast<uint8_t*>(device_) + kBytes - 1,
            1,
            cudaMemcpyDeviceToHost));
    return byte;
  }

  cudaStream_t stream_{nullptr};
  void* device_{nullptr};
};

TEST_F(StreamWaitTest, waitReturnsWhenTheStreamIsDone) {
  ASSERT_FALSE(hybridStreamWaitInstalled());
  const auto before = hybridStreamWaitCounters();
  ASSERT_TRUE(installHybridStreamWait(200, 50, 200));
  EXPECT_TRUE(hybridStreamWaitInstalled());

  queueFills(8, 0x5A);
  EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream_));
  // The last fill is in the buffer.
  EXPECT_EQ(lastByte(), 0x5A);

  const auto after = hybridStreamWaitCounters();
  EXPECT_EQ(after.numWaits, before.numWaits + 1);
  EXPECT_EQ(after.numErrors, before.numErrors);
  EXPECT_GT(after.maxWaitNanos, 0);
}

TEST_F(StreamWaitTest, waitOnAnIdleStreamDoesNotSleep) {
  ASSERT_TRUE(installHybridStreamWait(200, 50, 200));
  const auto before = hybridStreamWaitCounters();
  EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream_));
  const auto after = hybridStreamWaitCounters();
  EXPECT_EQ(after.numWaits, before.numWaits + 1);
  EXPECT_EQ(after.numSleptWaits, before.numSleptWaits);
}

TEST_F(StreamWaitTest, waitWithoutSpinSleeps) {
  ASSERT_TRUE(installHybridStreamWait(0, 50, 200));
  const auto before = hybridStreamWaitCounters();

  // Fills of 256 MiB take the device far longer than the host takes to reach
  // the wait.
  queueFills(64, 0xC3);
  EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream_));
  const auto after = hybridStreamWaitCounters();
  EXPECT_EQ(lastByte(), 0xC3);

  EXPECT_EQ(after.numSleptWaits, before.numSleptWaits + 1);
  EXPECT_GT(after.numSleeps, before.numSleeps);
  EXPECT_GT(after.sleepNanos, before.sleepNanos);
  // Without a spin phase the wait asks the stream once before it sleeps.
  EXPECT_LT(after.spinNanos - before.spinNanos, 5'000'000);
}

TEST_F(StreamWaitTest, laterInstallChangesTheTimingsOnly) {
  ASSERT_TRUE(installHybridStreamWait(0, 50, 200));
  // A spin phase longer than any wait here: with the first timings the wait
  // below would sleep.
  ASSERT_TRUE(installHybridStreamWait(60'000'000, 50, 200));
  EXPECT_TRUE(hybridStreamWaitInstalled());

  queueFills(64, 0x11);
  const auto before = hybridStreamWaitCounters();
  EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream_));
  const auto after = hybridStreamWaitCounters();
  EXPECT_EQ(lastByte(), 0x11);
  EXPECT_EQ(after.numWaits, before.numWaits + 1);
  EXPECT_EQ(after.numSleptWaits, before.numSleptWaits);
}

TEST_F(StreamWaitTest, removePutsTheDriversWaitBack) {
  ASSERT_TRUE(installHybridStreamWait(200, 50, 200));
  ASSERT_TRUE(removeHybridStreamWait());
  EXPECT_FALSE(hybridStreamWaitInstalled());
  EXPECT_FALSE(removeHybridStreamWait());

  const auto before = hybridStreamWaitCounters();
  queueFills(8, 0x77);
  EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(stream_));
  EXPECT_EQ(lastByte(), 0x77);
  EXPECT_EQ(hybridStreamWaitCounters().numWaits, before.numWaits);
}

// A stream whose only pending item is a wait for another stream's event is
// not done until that event is: the wait on it returns after the other
// stream's work, in the sleep phase, in the spin phase and with the driver's
// own wait.
TEST_F(StreamWaitTest, waitFollowsAnEventOfAnotherStream) {
  cudaStream_t follower{nullptr};
  ASSERT_EQ(
      cudaSuccess, cudaStreamCreateWithFlags(&follower, cudaStreamNonBlocking));
  cudaEvent_t event{nullptr};
  ASSERT_EQ(
      cudaSuccess, cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
  const auto waitOnFollower = [&](uint8_t value) {
    queueFills(64, value);
    ASSERT_EQ(cudaSuccess, cudaEventRecord(event, stream_));
    ASSERT_EQ(cudaSuccess, cudaStreamWaitEvent(follower, event, 0));
    EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(follower));
    EXPECT_EQ(lastByte(), value);
  };
  {
    SCOPED_TRACE("sleep phase");
    ASSERT_TRUE(installHybridStreamWait(0, 50, 200));
    waitOnFollower(0x21);
  }
  {
    SCOPED_TRACE("spin phase");
    ASSERT_TRUE(installHybridStreamWait(60'000'000, 50, 200));
    waitOnFollower(0x22);
  }
  {
    SCOPED_TRACE("driver");
    ASSERT_TRUE(removeHybridStreamWait());
    waitOnFollower(0x23);
  }
  EXPECT_EQ(cudaSuccess, cudaEventDestroy(event));
  EXPECT_EQ(cudaSuccess, cudaStreamDestroy(follower));
}

TEST_F(StreamWaitTest, waitOnTheDefaultStream) {
  ASSERT_TRUE(installHybridStreamWait(0, 50, 200));
  const auto before = hybridStreamWaitCounters();
  for (int i = 0; i < 64; ++i) {
    ASSERT_EQ(
        cudaSuccess,
        cudaMemsetAsync(device_, i + 1 == 64 ? 0x3C : 0, kBytes, nullptr));
  }
  EXPECT_EQ(cudaSuccess, cudaStreamSynchronize(nullptr));
  EXPECT_EQ(lastByte(), 0x3C);
  const auto after = hybridStreamWaitCounters();
  EXPECT_EQ(after.numWaits, before.numWaits + 1);
  EXPECT_EQ(after.numErrors, before.numErrors);
}

} // namespace
} // namespace facebook::velox::cudf_velox
