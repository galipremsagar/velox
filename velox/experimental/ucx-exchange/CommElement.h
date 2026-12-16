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

#include <chrono>
#include <cstdint>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>

// The CommElement is the abstract base class of both the
// per-client context on the exchange server side as well as the
// exchange source side.
namespace facebook::velox::ucx_exchange {

class Communicator;
class EndpointRef;

/// Nanoseconds of the steady clock, for the state timestamps that the stall
/// report reads from another thread.
inline int64_t steadyClockNanos() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

class CommElement {
 public:
  CommElement(
      const std::shared_ptr<Communicator> communicator,
      std::shared_ptr<EndpointRef> endpointRef)
      : communicator_{communicator}, endpointRef_{endpointRef} {}

  CommElement(const std::shared_ptr<Communicator> communicator)
      : communicator_{communicator}, endpointRef_{nullptr} {}

  virtual ~CommElement() = default;

  /// @brief Advance the communication by executing the communication elements
  /// specific communication pattern.
  virtual void process() = 0;

  // Called when the underlying endpoint was closed
  // or the communicator is finished.
  virtual void close() = 0;

  /// Called by the Communicator when process() threw. The default closes the
  /// element; the exchange server and source override it to fail the owning
  /// task, so the query ends with the error instead of the worker aborting
  /// on an exception nobody catches on the communicator thread.
  virtual void onProcessError(const std::exception_ptr& /*error*/) {
    close();
  }

  /// Called by the Communicator when the endpoint this element communicates
  /// over was closed underneath it. The default closes the element; the
  /// exchange source overrides it to fail its consumer when the stream had not
  /// ended, since close() alone would hand the consumer an end-of-stream
  /// marker over an incomplete stream.
  virtual void onEndpointClosed() {
    close();
  }

  /// One line describing this element when it has been in its current,
  /// non-terminal state for at least 'threshold', for the Communicator's
  /// periodic stall report; empty otherwise.
  virtual std::string stallDescription(
      std::chrono::steady_clock::time_point /*now*/,
      std::chrono::seconds /*threshold*/) const {
    return {};
  }

  /// Patch 107: called by the Communicator's heartbeat beside the stall
  /// report (every kStallReportInterval, elemMutex_ held, communicator
  /// thread), so an element can end a wait that has lasted too long. The
  /// default does nothing; the exchange source ends a drain whose producer
  /// never answers.
  virtual void onStallScan(std::chrono::steady_clock::time_point /*now*/) {}

 protected:
  const std::shared_ptr<Communicator> communicator_;
  std::shared_ptr<EndpointRef> endpointRef_;
};
} // namespace facebook::velox::ucx_exchange
