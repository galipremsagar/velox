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

#include <algorithm>
#include <thread>

#include <cudf/contiguous_split.hpp>
#include <fmt/format.h>
#include <folly/String.h>
#include <folly/Uri.h>
#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/Utilities.h"
#include "velox/experimental/ucx-exchange/IntraNodeTransferRegistry.h"
#include "velox/experimental/ucx-exchange/UcxCodecPipeline.h"
#include "velox/experimental/ucx-exchange/UcxColumnCodec.h"
#include "velox/experimental/ucx-exchange/UcxCompression.h"
#include "velox/experimental/ucx-exchange/UcxCompressionCostModel.h"
#include "velox/experimental/ucx-exchange/UcxExchangeSource.h"

using namespace facebook::velox::exec;
namespace facebook::velox::ucx_exchange {

namespace {
const folly::F14FastMap<UcxExchangeSource::ReceiverState, std::string_view>&
receiverStateNames() {
  static const folly::F14FastMap<
      UcxExchangeSource::ReceiverState,
      std::string_view>
      kNames = {
          {UcxExchangeSource::ReceiverState::Created, "Created"},
          {UcxExchangeSource::ReceiverState::WaitingForHandshakeComplete,
           "WaitingForHandshakeComplete"},
          {UcxExchangeSource::ReceiverState::WaitingForHandshakeResponse,
           "WaitingForHandshakeResponse"},
          {UcxExchangeSource::ReceiverState::ReadyToReceive, "ReadyToReceive"},
          {UcxExchangeSource::ReceiverState::WaitingForMetadata,
           "WaitingForMetadata"},
          {UcxExchangeSource::ReceiverState::WaitingForMemory,
           "WaitingForMemory"},
          {UcxExchangeSource::ReceiverState::WaitingForData, "WaitingForData"},
          {UcxExchangeSource::ReceiverState::WaitingForDecompression,
           "WaitingForDecompression"},
          {UcxExchangeSource::ReceiverState::WaitingForIntraNodeData,
           "WaitingForIntraNodeData"},
          {UcxExchangeSource::ReceiverState::Done, "Done"},
      };
  return kNames;
}

UcxCompressionCostModel& compressionCostModel() {
  return UcxCompressionCostModel::instance(
      cudf_velox::CudfConfig::getInstance().exchangeCompressionSafetyMargin);
}

bool isAdaptiveCompressionMode(std::string_view mode) {
  return mode == "column-adaptive" || mode == "column-adaptive-dict-pfor" ||
      mode == "column-adaptive-freq-pfor" ||
      mode == "column-adaptive-freq-pfor-min128";
}
} // namespace

VELOX_DEFINE_EMBEDDED_ENUM_NAME(
    UcxExchangeSource,
    ReceiverState,
    receiverStateNames)

std::atomic<uint64_t> UcxExchangeSource::totalMemoryWaits_{0};

void UcxExchangeSource::setState(ReceiverState newState) {
  auto oldState = state_.exchange(newState, std::memory_order_seq_cst);
  stateSinceNs_.store(steadyClockNanos(), std::memory_order_relaxed);
  VLOG(2) << (isIntraNodeTransfer_ ? "[INTRA]" : "[REMOTE]") << " [ExSrc "
          << toString() << " seq=" << sequenceNumber_ << "] "
          << toName(oldState) << " -> " << toName(newState);
}

std::string UcxExchangeSource::statusString() const {
  const auto state = state_.load(std::memory_order_relaxed);
  const auto inStateS =
      (steadyClockNanos() - stateSinceNs_.load(std::memory_order_relaxed)) /
      1'000'000'000;
  // sequenceNumber_ is written on the progress thread only; a stale value in
  // a report is acceptable.
  return fmt::format(
      "[ExSrc {} {} seq={} in {}{}{} for {} s]",
      isIntraNodeTransfer_ ? "intra" : "remote",
      toString(),
      sequenceNumber_,
      toName(state),
      draining_.load(std::memory_order_relaxed) ? " (draining)" : "",
      state == ReceiverState::WaitingForMemory
          ? fmt::format(
                " ({} allocation attempts)",
                allocationRetries_.load(std::memory_order_relaxed))
          : std::string(),
      inStateS);
}

std::string UcxExchangeSource::stallDescription(
    std::chrono::steady_clock::time_point now,
    std::chrono::seconds threshold) const {
  if (state_.load(std::memory_order_relaxed) == ReceiverState::Done) {
    return {};
  }
  const auto nowNs = std::chrono::duration_cast<std::chrono::nanoseconds>(
                         now.time_since_epoch())
                         .count();
  const std::chrono::nanoseconds inState{
      nowNs - stateSinceNs_.load(std::memory_order_relaxed)};
  if (inState < threshold) {
    return {};
  }
  return statusString();
}

void UcxExchangeSource::onEndpointClosed() {
  endpointClosed_.store(true, std::memory_order_release);
  if (closed_.load(std::memory_order_acquire)) {
    // A drain in progress ends here: with the endpoint gone the producer's
    // sends fail on its side (UcxExchangeServer::failProducerSend) and
    // nothing more arrives for this source to match. Called on the
    // communicator thread, like the rest of the drain.
    if (draining_.load(std::memory_order_acquire) &&
        getState() != ReceiverState::Done) {
      finishDraining();
    }
    return;
  }
  // The endpoint died under a stream that had not ended: the pages still to
  // come are lost, so the consumer must fail instead of taking what it has
  // for the whole stream, which is what close() alone would tell it through
  // the end-of-stream marker.
  if (!atEnd_ && !endMarkerDelivered_.load(std::memory_order_acquire)) {
    const auto message = fmt::format(
        "UCX endpoint to task {} closed before the end of its stream: {}",
        partitionKey_.taskId,
        statusString());
    LOG(WARNING) << message;
    queue_->setError(message);
  }
  close();
}

// This constructor is private.
UcxExchangeSource::UcxExchangeSource(
    const std::shared_ptr<Communicator> communicator,
    std::string_view taskId,
    std::string_view host,
    uint16_t port,
    const PartitionKey& partitionKey,
    const std::shared_ptr<UcxExchangeQueue> queue)
    : CommElement(communicator),
      host_(host),
      port_(port),
      taskId_(taskId),
      partitionKey_(partitionKey),
      partitionKeyHash_(fnv1a_32(partitionKey_.toString())),
      queue_(std::move(queue)) {
  setState(ReceiverState::Created);
}

/*static*/
std::shared_ptr<UcxExchangeSource> UcxExchangeSource::create(
    std::string_view taskId,
    std::string_view url,
    const std::shared_ptr<UcxExchangeQueue>& queue) {
  folly::Uri uri(url);
  // Note that there is no distinct schema for the UCXX exchange.
  // The approach is to ignore the schema and not check for HTTP or HTTPS.
  // FIXME: Can't use the HTTP port as this conflicts with Prestissimo!
  // For the time being, there's an ugly hack that just increases the port by 3.
  const std::string host = uri.host();
  int port = uri.port() + 3;
  std::shared_ptr<Communicator> communicator = Communicator::getInstance();
  auto key = extractTaskAndDestinationId(uri.path());
  auto source = std::shared_ptr<UcxExchangeSource>(
      new UcxExchangeSource(communicator, taskId, host, port, key, queue));
  // register the exchange source with the communicator. This makes sure that
  // "progress" is called.
  communicator->registerCommElement(source);
  VLOG(3) << source->toString()
          << " creating UcxExchangeSource for url: " << url;
  return source;
}

void UcxExchangeSource::onProcessError(const std::exception_ptr& error) {
  std::string message = "UCX exchange source failed";
  try {
    std::rethrow_exception(error);
  } catch (const std::exception& e) {
    message += ": ";
    message += e.what();
  }
  LOG(ERROR) << message;
  // Same error path as a failed pipelined decompression: the consuming
  // task's exchange queue gets the error and the source is closed.
  failDecompression(message);
}

void UcxExchangeSource::process() {
  if (closed_) {
    // Driver thread called close(): clean up, unless the source is still
    // matching the producer's sends.
    if (draining_.load(std::memory_order_acquire)) {
      drainProcess();
    } else {
      cleanUp();
    }
    return;
  }

  switch (state_) {
    case ReceiverState::Created: {
      // Get the endpoint.
      HostPort hp{host_, port_};
      std::shared_ptr<UcxExchangeSource> selfPtr = getSelfPtr();
      auto epRef = communicator_->assocEndpointRef(selfPtr, hp);
      if (epRef) {
        setEndpoint(epRef);
        setStateIf(
            ReceiverState::Created, ReceiverState::WaitingForHandshakeComplete);
        sendHandshake();
      } else {
        // connection failed.
        VLOG(0) << toString() << " Failed to connect to " << host_ << ":"
                << std::to_string(port_);
        deliverEndMarker();
        setState(ReceiverState::Done);
      }
      communicator_->addToWorkQueue(getSelfPtr());
    } break;
    case ReceiverState::WaitingForHandshakeComplete:
      // Waiting for handshake send completion is handled by callback.
      break;
    case ReceiverState::WaitingForHandshakeResponse:
      // Waiting for HandshakeResponse is handled by callback.
      break;
    case ReceiverState::ReadyToReceive: {
      // Backpressure: don't post the next receive if the consumer queue is
      // overloaded. The source goes dormant (not in work queue) and will be
      // woken by UcxExchangeClient::next() calling resumeFromBackpressure()
      // when the queue drains below the low water mark.
      //
      // This creates natural backpressure: the server's tagSend for data
      // will block at rendezvous until we post a matching tagRecv. For
      // intra-node: the server's publish future won't resolve until we poll.
      int32_t queueSize = queue_->size();
      if (queueSize > kBackpressureHighWaterMark) {
        if (!backpressureActive_.exchange(true, std::memory_order_acq_rel)) {
          VLOG(1) << "[BACKPRESSURE] [ExSrc " << toString()
                  << "] pausing, queueSize=" << queueSize
                  << " > highWater=" << kBackpressureHighWaterMark;
        }
        // Go dormant — do NOT re-enqueue into work queue.
        // UcxExchangeClient::next() will call resumeFromBackpressure().
        break;
      }

      if (isIntraNodeTransfer_) {
        // INTRA-NODE TRANSFER: Use registry instead of UCXX
        setStateIf(
            ReceiverState::ReadyToReceive,
            ReceiverState::WaitingForIntraNodeData);
        waitForIntraNodeData();
      } else {
        // REMOTE EXCHANGE: Use UCXX for metadata and data
        setStateIf(
            ReceiverState::ReadyToReceive, ReceiverState::WaitingForMetadata);
        getMetadata();
      }
    } break;
    case ReceiverState::WaitingForMetadata:
      // Waiting for metadata is handled by an upcall from UCXX. Nothing to do
      break;
    case ReceiverState::WaitingForMemory:
      // Patch 70: polled from the work queue until the receive buffer of the
      // pending page is allocated or the wait budget is spent.
      retryPendingAllocation();
      break;
    case ReceiverState::WaitingForData:
      // Waiting for data is handled by an upcall from UCXX. Nothing to do.
      break;
    case ReceiverState::WaitingForDecompression:
      // Completion is published by the codec executor.
      break;
    case ReceiverState::WaitingForIntraNodeData:
      // Poll for intra-node transfer data
      waitForIntraNodeData();
      break;
    case ReceiverState::Done:
      // We need to call clean-up in this thread to remove any state
      cleanUp();
      break;
  }
}

void UcxExchangeSource::cleanUp() {
  pendingPage_.reset();
  uint32_t value = static_cast<uint32_t>(getState());
  if (value != static_cast<uint32_t>(ReceiverState::Done)) {
    // Unexpected cleanup
    VLOG(3) << toString()
            << " In UcxExchangeSource::cleanUp state == " << value;
  }

  // Cancel any outstanding request. With weak_ptr callbacks, the callback
  // will safely no-op if we're destroyed before it completes.
  if (request_ && !request_->isCompleted()) {
    // The Task has failed and we may need to cancel outstanding requests
    request_->cancel();
  }

  // Move all requests to the Communicator's deferred list so the GPU
  // buffers they reference (via their arg shared_ptr) stay alive until
  // UCX has fully processed any in-flight operations.
  if (communicator_) {
    if (request_) {
      communicator_->deferRequestCleanup(std::move(request_));
    }
    for (auto& req : completedRequests_) {
      communicator_->deferRequestCleanup(std::move(req));
    }
    completedRequests_.clear();
  }

  if (endpointRef_) {
    endpointRef_->removeCommElem(getSelfPtr());
    endpointRef_ = nullptr;
  }
  if (communicator_) {
    communicator_->unregister(getSelfPtr());
  }
}

void UcxExchangeSource::close() {
  // This is called by the driver thread so we need to be careful to
  // indicate to the process thread that we are closing and
  // let it do the actual cleaning up.

  // Use memory_order_acq_rel to ensure proper synchronization with callbacks
  // that check closed_ with memory_order_acquire.
  bool expected = false;
  bool desired = true;
  if (!closed_.compare_exchange_strong(
          expected, desired, std::memory_order_acq_rel)) {
    return; // already closed.
  }

  VLOG(1) << toString() << " UcxExchangeSource::close called.";

  // Guarantee the end marker is delivered before transitioning to Done.
  deliverEndMarker();

  if (mustDrainOnClose()) {
    // The stream had not ended: keep matching the producer's sends until it
    // does, so that the page send it may have in flight for this source
    // completes and the page is released (see drainProcess()). This thread
    // may not post UCX operations; the communicator thread picks the drain
    // up in process().
    draining_.store(true, std::memory_order_release);
    VLOG(1) << toString() << " closed before the end of its stream, draining: "
            << statusString();
    communicator_->addToWorkQueue(getSelfPtr());
    return;
  }

  // Let the Communicator progress thread do the actual clean-up.
  setState(ReceiverState::Done);
  communicator_->addToWorkQueue(getSelfPtr());
}

bool UcxExchangeSource::mustDrainOnClose() const {
  if (!cudf_velox::CudfConfig::getInstance().exchangeDrainOnClose ||
      endpointClosed_.load(std::memory_order_acquire)) {
    return false;
  }
  // Done is reached only once the stream has ended (the end marker or the
  // producer failure was received) or the source failed, in which cases the
  // producer has nothing in flight for it. Any other state, Created included
  // (process() may be sending the handshake on the communicator thread right
  // now), is decided on the communicator thread by drainProcess().
  return state_.load(std::memory_order_acquire) != ReceiverState::Done;
}

void UcxExchangeSource::resumeFromBackpressure() {
  bool expected = true;
  if (backpressureActive_.compare_exchange_strong(
          expected, false, std::memory_order_acq_rel)) {
    VLOG(1) << "[BACKPRESSURE] [ExSrc " << toString()
            << "] resumed by consumer, queueSize=" << queue_->size();
    communicator_->addToWorkQueue(getSelfPtr());
  }
}

folly::F14FastMap<std::string, int64_t> UcxExchangeSource::stats() const {
  VELOX_UNREACHABLE();
}

folly::F14FastMap<std::string, RuntimeMetric> UcxExchangeSource::metrics()
    const {
  folly::F14FastMap<std::string, RuntimeMetric> map;

  // these metrics will be aggregated over all exchange sources of the same
  // exchange client.
  map["ucxExchangeSource.numPackedColumns"] = metrics_.numPackedColumns_;
  map["ucxExchangeSource.totalBytes"] = metrics_.totalBytes_;
  map["ucxExchangeSource.rttPerRequest"] = metrics_.rttPerRequest_;
  return map;
}

// private methods ---
PartitionKey UcxExchangeSource::extractTaskAndDestinationId(
    std::string_view path) {
  // The URL path has the form: /v1/task/<taskId>/results/<destinationId>"
  std::vector<folly::StringPiece> components;
  folly::split('/', path, components, true);

  VELOX_CHECK_EQ(components[0], "v1");
  VELOX_CHECK_EQ(components[1], "task");
  VELOX_CHECK_EQ(components[3], "results");

  uint32_t destinationId;
  try {
    destinationId = static_cast<uint32_t>(std::stoul(components[4].str()));
  } catch (const std::exception& e) {
    VELOX_UNSUPPORTED("Illegal destination in task URL: {}", path);
  }

  return PartitionKey{components[2].str(), destinationId};
}

std::shared_ptr<UcxExchangeSource> UcxExchangeSource::getSelfPtr() {
  std::shared_ptr<UcxExchangeSource> ptr;
  try {
    ptr = shared_from_this();
  } catch (std::bad_weak_ptr& exp) {
    ptr = nullptr;
  }
  return ptr;
}

void UcxExchangeSource::enqueue(PackedTableWithStreamPtr data) {
  std::vector<velox::ContinuePromise> queuePromises;
  {
    std::lock_guard<std::mutex> l(queue_->mutex());

    queue_->enqueueLocked(std::move(data), queuePromises);
  }
  // wake up consumers of the UcxExchangeQueue
  for (auto& promise : queuePromises) {
    promise.setValue();
  }
}

void UcxExchangeSource::deliverEndMarker() {
  if (!registered_.load(std::memory_order_acquire)) {
    // Never registered with queue -- don't deliver end marker to avoid
    // spurious numCompleted_ increments.
    return;
  }
  bool expected = false;
  if (!endMarkerDelivered_.compare_exchange_strong(
          expected, true, std::memory_order_acq_rel)) {
    // Already delivered by another thread/path.
    return;
  }
  VLOG(3) << toString() << " delivering end-of-stream marker to queue";
  enqueue(nullptr);
}

void UcxExchangeSource::setEndpoint(std::shared_ptr<EndpointRef> endpointRef) {
  endpointRef_ = std::move(endpointRef);
}

void UcxExchangeSource::sendHandshake() {
  // Patch 101: the failure cleanup (cleanUp(), after a scan or exchange
  // error elsewhere in the query) releases the endpoint reference while the
  // communicator thread may still schedule this source's next step: with no
  // endpoint there is nothing to post, and dereferencing the released
  // reference took worker 4 down (SIGSEGV at 0x10 in getMetadata, 2026-11-09
  // 00:07, the same shape patches 88f/88g guarded in drainData). End the
  // stream instead: the end marker is idempotent and skips a source that
  // was never registered.
  if (endpointRef_ == nullptr || endpointRef_->endpoint_ == nullptr) {
    VLOG(1) << toString()
            << " sendHandshake with the endpoint already released; ending the stream";
    deliverEndMarker();
    setState(ReceiverState::Done);
    return;
  }
  std::shared_ptr<HandshakeMsg> handshakeReq = std::make_shared<HandshakeMsg>();
  handshakeReq->destination = partitionKey_.destination;
  // Use sizeof(...) - 1 and explicitly null-terminate to prevent buffer
  // overread if taskId is longer than the destination buffer.
  strncpy(
      handshakeReq->taskId,
      partitionKey_.taskId.c_str(),
      sizeof(handshakeReq->taskId) - 1);
  handshakeReq->taskId[sizeof(handshakeReq->taskId) - 1] = '\0';
  handshakeReq->workerId = communicator_->getWorkerId();

  VLOG(3) << toString() << " Sending handshake with initial value: "
          << partitionKey_.toString() << " to server";

  // Create the handshake which will register client's existence with the server
  ucxx::AmReceiverCallbackInfo info(
      communicator_->kAmCallbackOwner, communicator_->kAmCallbackId);
  // Use weak_ptr to prevent use-after-free if close() is called during callback
  std::weak_ptr<UcxExchangeSource> weak = weak_from_this();
  if (request_) {
    completedRequests_.push_back(std::move(request_));
  }
  // Pass handshakeReq as the callback arg to keep the send buffer alive until
  // the async amSend completes. UCXX stores it as shared_ptr<void> but the
  // type-erased deleter still calls ~HandshakeMsg correctly.
  request_ =
      endpointRef_->endpoint_
          ->amSendBuilder(
              handshakeReq.get(), sizeof(*handshakeReq), UCS_MEMORY_TYPE_HOST)
          .receiverCallbackInfo(info)
          .callbackFunction(
              [weak](ucs_status_t status, std::shared_ptr<void> arg) {
                if (auto self = weak.lock()) {
                  self->onHandshake(status, arg);
                }
              })
          .callbackData(handshakeReq)
          .build();
}

void UcxExchangeSource::onHandshake(
    ucs_status_t status,
    std::shared_ptr<void> /*arg*/) {
  // arg holds the HandshakeMsg that was sent — it is unused here because this
  // is a send completion callback (the outgoing data has already been
  // transmitted). The parameter exists only because UCXX uses it as a lifetime
  // handle; letting it go out of scope releases the send buffer.

  // Check if close() was called - avoid processing if we're shutting down
  if (closed_.load(std::memory_order_acquire)) {
    if (draining_.load(std::memory_order_acquire)) {
      onDrainHandshake(status);
      return;
    }
    VLOG(3) << toString() << " onHandshake called after close, ignoring";
    deliverEndMarker();
    return;
  }
  // Guard against replayed callbacks from UCP wireup replay.
  if (getState() != ReceiverState::WaitingForHandshakeComplete) {
    VLOG(2) << toString() << " onHandshake called in state "
            << toName(getState()) << ", ignoring (possible UCXX replay)";
    return;
  }
  if (status != UCS_OK) {
    std::string errorMsg = fmt::format(
        "Failed to send handshake to host {}:{}, task {}: {}",
        host_,
        port_,
        partitionKey_.toString(),
        ucs_status_string(status));
    VLOG(0) << errorMsg;
    queue_->setError(errorMsg);
    deliverEndMarker();
    setState(ReceiverState::Done);
    communicator_->addToWorkQueue(getSelfPtr());
  } else {
    VLOG(3) << toString() << "+ onHandshake " << ucs_status_string(status);
    // Now wait for the HandshakeResponse from the server
    setStateIf(
        ReceiverState::WaitingForHandshakeComplete,
        ReceiverState::WaitingForHandshakeResponse);
    receiveHandshakeResponse();
  }
}

void UcxExchangeSource::getMetadata() {
  // Patch 101: the failure cleanup (cleanUp(), after a scan or exchange
  // error elsewhere in the query) releases the endpoint reference while the
  // communicator thread may still schedule this source's next step: with no
  // endpoint there is nothing to post, and dereferencing the released
  // reference took worker 4 down (SIGSEGV at 0x10 in getMetadata, 2026-11-09
  // 00:07, the same shape patches 88f/88g guarded in drainData). End the
  // stream instead: the end marker is idempotent and skips a source that
  // was never registered.
  if (endpointRef_ == nullptr || endpointRef_->endpoint_ == nullptr) {
    VLOG(1) << toString()
            << " getMetadata with the endpoint already released; ending the stream";
    deliverEndMarker();
    setState(ReceiverState::Done);
    return;
  }
  // Use kMaxMetaBufSize to support tables with many columns.
  // The sender allocates exact size needed; receiver pre-allocates max.
  // The buffer is allocated once and reused for every chunk: no per-chunk
  // 1 MB allocation and zero-fill, and UCX keeps its registration instead of
  // re-registering fresh memory on the progress thread. onMetadata() has
  // consumed the previous chunk's metadata before this receive is posted.
  if (!metaRecvBuf_) {
    metaRecvBuf_ = std::make_shared<std::vector<uint8_t>>(kMaxMetaBufSize);
  }
  auto metadataReq = metaRecvBuf_;
  uint64_t metadataTag = getMetadataTag(partitionKeyHash_, sequenceNumber_);

  VLOG(3) << toString()
          << " waiting for metadata for chunk: " << sequenceNumber_
          << " using tag: " << std::hex << metadataTag << std::dec;

  // Use weak_ptr to prevent use-after-free if close() is called during callback
  std::weak_ptr<UcxExchangeSource> weak = weak_from_this();
  if (request_) {
    completedRequests_.push_back(std::move(request_));
  }
  request_ = endpointRef_->endpoint_
                 ->tagRecvBuilder(
                     reinterpret_cast<void*>(metadataReq->data()),
                     kMaxMetaBufSize,
                     ucxx::Tag{metadataTag},
                     ucxx::TagMaskFull)
                 .callbackFunction(
                     [weak](ucs_status_t status, std::shared_ptr<void> arg) {
                       if (auto self = weak.lock()) {
                         self->onMetadata(status, arg);
                       }
                     })
                 .callbackData(metadataReq)
                 .build();
}

void UcxExchangeSource::onMetadata(
    ucs_status_t status,
    std::shared_ptr<void> arg) {
  // Check if close() was called - avoid processing if we're shutting down
  if (closed_.load(std::memory_order_acquire)) {
    if (draining_.load(std::memory_order_acquire)) {
      onDrainMetadata(status, arg);
      return;
    }
    VLOG(3) << toString() << " onMetadata called after close, ignoring";
    deliverEndMarker();
    return;
  }
  // Guard against replayed callbacks from UCP wireup replay.
  if (getState() != ReceiverState::WaitingForMetadata) {
    VLOG(2) << toString() << " onMetadata called in state "
            << toName(getState()) << ", ignoring (possible UCXX replay)";
    return;
  }
  VLOG(3) << toString() << " + onMetadata " << ucs_status_string(status);

  if (status != UCS_OK) {
    std::string errorMsg = fmt::format(
        "Failed to receive metadata from host {}:{}, task {}: {}",
        host_,
        port_,
        partitionKey_.toString(),
        ucs_status_string(status));
    VLOG(0) << errorMsg;
    queue_->setError(errorMsg);
    deliverEndMarker();
    setState(ReceiverState::Done);
    communicator_->addToWorkQueue(getSelfPtr());
  } else {
    VELOX_CHECK_NOT_NULL(arg, "Didn't get metadata");

    // arg contains the actual serialized metadata, deserialize the metadata
    std::shared_ptr<std::vector<uint8_t>> metadataMsg =
        std::static_pointer_cast<std::vector<uint8_t>>(arg);

    auto ptr = std::make_shared<DataAndMetadata>();

    ptr->metadata =
        std::move(MetadataMsg::deserializeMetadataMsg(metadataMsg->data()));

    VLOG(3) << toString()
            << " Datasize bytes == " << ptr->metadata.dataSizeBytes;

    if (ptr->metadata.producerFailed) {
      // Checked before atEnd: a failure message does not claim the end of the
      // stream, but the order keeps that independent of what the sender set.
      failUpstream(ptr->metadata.producerError);
      return;
    }

    if (ptr->metadata.atEnd) {
      // It seems that all data has been transferred
      atEnd_ = true;
      // enqueue a nullpointer to mark the end for this source.
      VLOG(3) << "There is no more data to transfer for " << toString();
      deliverEndMarker();
      setStateIf(ReceiverState::WaitingForMetadata, ReceiverState::Done);
      communicator_->addToWorkQueue(getSelfPtr());
      // jump out of this function.
      return;
    }

    // REMOTE EXCHANGE PATH: allocate the buffer and receive the data via
    // UCXX; without device memory the source waits for it (patch 70).
    receivePage(std::move(ptr), ReceiverState::WaitingForMetadata);
  }
}

// Patch 70: see receivePage().
bool UcxExchangeSource::allocatePageBuffer(
    DataAndMetadata& page,
    std::string& error,
    bool& outOfMemory) {
  // A stream from the global pool, kept in the page: onData() creates the
  // PackedTableWithStream on it.
  auto stream =
      facebook::velox::cudf_velox::cudfGlobalStreamPool().get_stream();
  page.stream = stream;
  // This runs inside a UCXX completion callback or process() on the
  // communicator thread, so nothing may escape: an exception would unwind
  // through UCX and terminate the process. A sticky CUDA error (e.g. a device
  // fault elsewhere in the process) surfaces here as cuda::cuda_error or
  // rmm::cuda_error rather than rmm::bad_alloc, from the allocation or from
  // the sync that follows it; either fails this source through its queue.
  try {
    page.dataBuf = std::make_unique<rmm::device_buffer>(
        page.metadata.dataSizeBytes,
        stream,
        cudf::get_current_device_resource_ref());
    // sync after allocating.
    stream.sync();
    return true;
  } catch (const rmm::bad_alloc& e) {
    outOfMemory = true;
    error = e.what();
  } catch (const std::exception& e) {
    outOfMemory = false;
    error = fmt::format(
        "Failed to allocate or synchronize the {} byte receive buffer for "
        "host {}:{}, task {}: {}",
        page.metadata.dataSizeBytes,
        host_,
        port_,
        partitionKey_.toString(),
        e.what());
  }
  return false;
}

// Patch 70: a receive buffer that cannot be allocated used to fail the query
// at once ("Failed to alloc GPU memory", G13770 on 2026-11-07: a 203 MB page
// while the scans and joins of the same query held the device). The drivers'
// allocations wait for memory (GpuResources, patch 67) but that wait blocks
// its thread, which the communicator thread must never do: this source
// instead keeps the page, goes to WaitingForMemory and is polled from the
// work queue until the allocation goes through or the budget is spent. The
// producer's send waits at the rendezvous meanwhile, as it does under
// backpressure.
bool UcxExchangeSource::waitForDeviceMemory(
    std::shared_ptr<DataAndMetadata> page,
    ReceiverState from,
    const std::string& error) {
  const int64_t now = steadyClockNanos();
  if (from != ReceiverState::WaitingForMemory) {
    // The first failure for this page.
    memoryWaitStartNs_ = now;
    allocationRetries_.store(0, std::memory_order_relaxed);
    const int64_t budgetMs = facebook::velox::cudf_velox::CudfConfig::getInstance()
                                 .deviceAllocRetryMaxMs;
    if (budgetMs <= 0) {
      return false;
    }
    memoryWaitDeadlineNs_ = now + budgetMs * 1'000'000;
    allocationRetryDelayMs_ = 5;
    totalMemoryWaits_.fetch_add(1, std::memory_order_relaxed);
    VLOG(1) << toString() << " waiting for device memory for the "
            << page->metadata.dataSizeBytes << " byte receive buffer of chunk "
            << sequenceNumber_ << " (up to " << budgetMs << " ms): " << error;
    if (!setStateIf(from, ReceiverState::WaitingForMemory)) {
      return false;
    }
  } else if (now >= memoryWaitDeadlineNs_) {
    return false;
  } else {
    allocationRetryDelayMs_ =
        std::min<int64_t>(allocationRetryDelayMs_ * 2, 200);
  }
  allocationRetries_.fetch_add(1, std::memory_order_relaxed);
  nextAllocationAttemptNs_ = now + allocationRetryDelayMs_ * 1'000'000;
  pendingPage_ = std::move(page);
  communicator_->addToWorkQueue(getSelfPtr());
  return true;
}

// Patch 70: fails the consumer with 'error' once the receive buffer of the
// page whose metadata was taken cannot be had. The producer's send of that
// page waits at the rendezvous for a receive: leaving the source (Done) would
// leave the send, and its page's device memory, pending for the life of the
// worker (patch 63's leak: on 2026-11-07 a server sat "in
// WaitingForSendComplete for 358 s" after such a failure). The source closes
// itself and drains as close() would, from the state in which the data of
// chunk sequenceNumber_ is what comes next.
void UcxExchangeSource::failPage(const std::string& error) {
  VLOG(0) << toString() << " *** " << error;
  queue_->setError(error); // Let the operator know via the queue
  deliverEndMarker();
  pendingPage_.reset();
  setState(ReceiverState::WaitingForMemory);
  bool expected = false;
  if (!closed_.compare_exchange_strong(
          expected, true, std::memory_order_acq_rel)) {
    // close() got in first: its drain (or clean-up) is queued and picks the
    // source up in this state.
    communicator_->addToWorkQueue(getSelfPtr());
    return;
  }
  if (mustDrainOnClose()) {
    draining_.store(true, std::memory_order_release);
    VLOG(1) << toString() << " failed before the end of its stream, draining: "
            << statusString();
  } else {
    setState(ReceiverState::Done);
  }
  communicator_->addToWorkQueue(getSelfPtr());
}

void UcxExchangeSource::retryPendingAllocation() {
  if (!pendingPage_) {
    return;
  }
  if (steadyClockNanos() < nextAllocationAttemptNs_) {
    // Not due yet: stay in the work queue; the communicator thread polls UCX
    // between its passes over the queue.
    communicator_->addToWorkQueue(getSelfPtr());
    return;
  }
  auto page = std::move(pendingPage_);
  receivePage(std::move(page), ReceiverState::WaitingForMemory);
}

void UcxExchangeSource::receivePage(
    std::shared_ptr<DataAndMetadata> ptr,
    ReceiverState from) {
  std::string error;
  bool outOfMemory = false;
  if (!allocatePageBuffer(*ptr, error, outOfMemory)) {
    if (outOfMemory && waitForDeviceMemory(ptr, from, error)) {
      return;
    }
    if (outOfMemory) {
      error = fmt::format(
          "Failed to alloc GPU memory: {} bytes for the data of chunk {} from "
          "{}:{} ({} attempts over {} ms): {}",
          ptr->metadata.dataSizeBytes,
          sequenceNumber_,
          host_,
          port_,
          allocationRetries_.load(std::memory_order_relaxed),
          (steadyClockNanos() - memoryWaitStartNs_) / 1'000'000,
          error);
    }
    failPage(error);
    return;
  }
  if (const auto attempts = allocationRetries_.load(std::memory_order_relaxed);
      attempts > 0) {
    VLOG(1) << toString() << " device memory for the "
            << ptr->metadata.dataSizeBytes << " byte receive buffer of chunk "
            << sequenceNumber_ << " came after "
            << (steadyClockNanos() - memoryWaitStartNs_) / 1'000'000
            << " ms and " << attempts << " attempts";
    allocationRetries_.store(0, std::memory_order_relaxed);
  }
VLOG(3) << toString() << " Allocated " << ptr->metadata.dataSizeBytes
        << " bytes of device memory";

// Initiate the transfer of the actual data from GPU-2-GPU
uint64_t dataTag = getDataTag(partitionKeyHash_, sequenceNumber_);
VLOG(3) << toString() << " waiting for data for chunk: " << sequenceNumber_
        << " using tag: " << std::hex << dataTag << std::dec;

if (!setStateIf(from, ReceiverState::WaitingForData)) {
  VLOG(1) << toString() << " onMetadata Invalid previous state ";
  return;
}
// Patch 101: the failure cleanup (cleanUp(), after a scan or exchange
// error elsewhere in the query) releases the endpoint reference while the
// communicator thread may still schedule this source's next step: with no
// endpoint there is nothing to post, and dereferencing the released
// reference took worker 4 down (SIGSEGV at 0x10 in getMetadata, 2026-11-09
// 00:07, the same shape patches 88f/88g guarded in drainData). End the
// stream instead: the end marker is idempotent and skips a source that
// was never registered.
if (endpointRef_ == nullptr || endpointRef_->endpoint_ == nullptr) {
  VLOG(1) << toString()
          << " the data receive with the endpoint already released; ending the stream";
  deliverEndMarker();
  setState(ReceiverState::Done);
  return;
}
// Use weak_ptr to prevent use-after-free if close() is called during
// callback
std::weak_ptr<UcxExchangeSource> weak = weak_from_this();
if (request_) {
  completedRequests_.push_back(std::move(request_));
}
request_ = endpointRef_->endpoint_
               ->tagRecvBuilder(
                   ptr->dataBuf->data(),
                   ptr->metadata.dataSizeBytes,
                   ucxx::Tag{dataTag},
                   ucxx::TagMaskFull)
               .callbackFunction(
                   [weak](ucs_status_t status, std::shared_ptr<void> arg) {
                     if (auto self = weak.lock()) {
                       self->onData(status, arg);
                     }
                   })
               .callbackData(ptr)
               .build();
}

void UcxExchangeSource::onData(ucs_status_t status, std::shared_ptr<void> arg) {
  // Check if close() was called - avoid processing if we're shutting down
  if (closed_.load(std::memory_order_acquire)) {
    if (draining_.load(std::memory_order_acquire)) {
      onDrainData(status, arg);
      return;
    }
    VLOG(3) << toString() << " onData called after close, ignoring";
    deliverEndMarker();
    return;
  }
  // Guard against replayed callbacks from UCP wireup replay.
  if (getState() != ReceiverState::WaitingForData) {
    VLOG(2) << toString() << " onData called in state " << toName(getState())
            << ", ignoring (possible UCXX replay)";
    return;
  }
  VLOG(3) << toString() << " + onData " << ucs_status_string(status);

  if (status != UCS_OK) {
    std::string errorMsg = fmt::format(
        "Failed to receive data from host {}:{}, task {}: {}",
        host_,
        port_,
        partitionKey_.toString(),
        ucs_status_string(status));
    VLOG(0) << toString() << errorMsg;
    queue_->setError(errorMsg);
    deliverEndMarker();
    setState(ReceiverState::Done);
  } else {
    VLOG(3) << toString() << "+ onData " << ucs_status_string(status)
            << " got chunk: " << sequenceNumber_;

    this->sequenceNumber_++;

    std::shared_ptr<DataAndMetadata> ptr =
        std::static_pointer_cast<DataAndMetadata>(arg);

    metrics_.numPackedColumns_.addValue(1);
    metrics_.totalBytes_.addValue(ptr->metadata.dataSizeBytes);

    if (shouldPipelineDecompression(*ptr)) {
      if (!setStateIf(
              ReceiverState::WaitingForData,
              ReceiverState::WaitingForDecompression)) {
        return;
      }
      startDecompression(std::move(ptr));
      return;
    }

    try {
      decodeAndEnqueue(std::move(ptr));
    } catch (const std::exception& e) {
      failDecompression(e.what());
      return;
    }
    setStateIf(ReceiverState::WaitingForData, ReceiverState::ReadyToReceive);
  }
  communicator_->addToWorkQueue(getSelfPtr());
}

bool UcxExchangeSource::shouldPipelineDecompression(
    const DataAndMetadata& data) const {
  if (!codecPipelineEnabled() || data.metadata.remainingBytes.size() <= 2) {
    return false;
  }
  const auto codec = data.metadata.remainingBytes[0];
  return codec == kPerColumnMagic ||
      codec == static_cast<int64_t>(ExchangeCodec::kByteRans);
}

void UcxExchangeSource::startDecompression(
    std::shared_ptr<DataAndMetadata> data) {
  int device = 0;
  auto cudaStatus = cudaGetDevice(&device);
  VELOX_CHECK(
      cudaStatus == cudaSuccess,
      "Failed to get decode CUDA device: {}",
      cudaGetErrorString(cudaStatus));

  std::weak_ptr<UcxExchangeSource> weak = weak_from_this();
  submitCodecTask([weak, data = std::move(data), device]() mutable {
    auto self = weak.lock();
    if (!self || self->closed_.load(std::memory_order_acquire)) {
      return;
    }
    try {
      auto status = cudaSetDevice(device);
      VELOX_CHECK(
          status == cudaSuccess,
          "Failed to set decode CUDA device {}: {}",
          device,
          cudaGetErrorString(status));
      self->decodeAndEnqueue(std::move(data));
    } catch (const std::exception& e) {
      self->failDecompression(e.what());
      return;
    }

    if (self->closed_.load(std::memory_order_acquire)) {
      return;
    }
    self->setStateIf(
        ReceiverState::WaitingForDecompression, ReceiverState::ReadyToReceive);
    self->communicator_->addToWorkQueue(self);
  });
}

void UcxExchangeSource::decodeAndEnqueue(std::shared_ptr<DataAndMetadata> ptr) {
  // Descriptor layout: [codecId, uncompressedBytes, segSize0, ...].
  // ptr->stream also travels with the downstream CudfVector, preserving
  // ordering after this method returns.
  if (ptr->metadata.remainingBytes.size() > 2 &&
      ptr->metadata.remainingBytes[0] == kPerColumnMagic) {
    std::vector<EncodedRegion> regions;
    std::size_t uncompressedBytes = 0;
    if (!deserializeRegions(
            ptr->metadata.remainingBytes, regions, uncompressedBytes)) {
      throw std::runtime_error("bad per-column descriptor");
    }
    auto decodeStart = std::chrono::steady_clock::now();
    auto blob = decompressPacked(
        ptr->dataBuf->data(), regions, uncompressedBytes, ptr->stream);
    const double decodeSeconds =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - decodeStart)
            .count();
    if (isAdaptiveCompressionMode(
            cudf_velox::CudfConfig::getInstance().exchangeCompression)) {
      compressionCostModel().recordDecode(
          partitionKey_.taskId, uncompressedBytes, decodeSeconds);
    }
    VLOG(1) << toString()
            << " decodeGBps=" << uncompressedBytes / decodeSeconds / 1e9
            << " pipelined=" << codecPipelineEnabled();
    VLOG(1) << "[UCX-CODEC-DECODE] worker=" << communicator_->getWorkerId()
            << " localTask=" << taskId_
            << " remoteTask=" << partitionKey_.taskId
            << " destination=" << partitionKey_.destination
            << " seq=" << sequenceNumber_ - 1 << " mode="
            << cudf_velox::CudfConfig::getInstance().exchangeCompression
            << " rawBytes=" << uncompressedBytes
            << " wireBytes=" << ptr->metadata.dataSizeBytes
            << " seconds=" << decodeSeconds;
    ptr->dataBuf = std::make_unique<rmm::device_buffer>(std::move(blob));
    VLOG(1) << toString() << " column-decompressed chunk "
            << sequenceNumber_ - 1 << ": " << ptr->metadata.dataSizeBytes
            << " -> " << uncompressedBytes << " bytes";
  } else if (
      ptr->metadata.remainingBytes.size() > 2 &&
      ptr->metadata.remainingBytes[0] ==
          static_cast<int64_t>(ExchangeCodec::kByteRans)) {
    const auto& descriptor = ptr->metadata.remainingBytes;
    const auto uncompressedBytes = static_cast<std::size_t>(descriptor[1]);
    std::vector<uint32_t> segSizes;
    segSizes.reserve(descriptor.size() - 2);
    for (std::size_t i = 2; i < descriptor.size(); ++i) {
      segSizes.push_back(static_cast<uint32_t>(descriptor[i]));
    }
    auto decodeStart = std::chrono::steady_clock::now();
    auto decompressed = decompressBlob(
        ptr->dataBuf->data(), segSizes, uncompressedBytes, ptr->stream);
    const double decodeSeconds =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - decodeStart)
            .count();
    ptr->dataBuf =
        std::make_unique<rmm::device_buffer>(std::move(decompressed));
    VLOG(1) << "[UCX-CODEC-DECODE] worker=" << communicator_->getWorkerId()
            << " localTask=" << taskId_
            << " remoteTask=" << partitionKey_.taskId
            << " destination=" << partitionKey_.destination
            << " seq=" << sequenceNumber_ - 1 << " mode=ans"
            << " rawBytes=" << uncompressedBytes
            << " wireBytes=" << ptr->metadata.dataSizeBytes
            << " seconds=" << decodeSeconds;
    VLOG(1) << toString() << " decompressed chunk " << sequenceNumber_ - 1
            << ": " << ptr->metadata.dataSizeBytes << " -> "
            << uncompressedBytes << " bytes";
  }

  cudf::packed_columns packedCols(
      std::move(ptr->metadata.cudfMetadata), std::move(ptr->dataBuf));
  cudf::table_view tableView = cudf::unpack(packedCols);
  auto packedTable = std::make_unique<cudf::packed_table>(
      cudf::packed_table{tableView, std::move(packedCols)});
  auto output = std::make_unique<PackedTableWithStream>(
      std::move(packedTable), ptr->stream, ptr->metadata.numRows);
  enqueue(std::move(output));
}

void UcxExchangeSource::failDecompression(const std::string& message) {
  VLOG(0) << toString() << " exchange decompression failed: " << message;
  queue_->setError(std::string("exchange decompression failed: ") + message);
  deliverEndMarker();
  setState(ReceiverState::Done);
  communicator_->addToWorkQueue(getSelfPtr());
}

void UcxExchangeSource::failUpstream(const std::string& producerError) {
  std::string errorMsg =
      fmt::format("Upstream task {} failed", partitionKey_.taskId);
  if (!producerError.empty()) {
    errorMsg += ": ";
    errorMsg += producerError;
  }
  VLOG(0) << toString() << " " << errorMsg;
  // The queue keeps the first error it is given, so when several producers of
  // one consumer fail, the consuming task fails once, with the first message.
  // The source is done: it neither reconnects to nor retries a failed
  // producer.
  queue_->setError(errorMsg);
  deliverEndMarker();
  setState(ReceiverState::Done);
  communicator_->addToWorkQueue(getSelfPtr());
}

void UcxExchangeSource::receiveHandshakeResponse() {
  // Patch 101: the failure cleanup (cleanUp(), after a scan or exchange
  // error elsewhere in the query) releases the endpoint reference while the
  // communicator thread may still schedule this source's next step: with no
  // endpoint there is nothing to post, and dereferencing the released
  // reference took worker 4 down (SIGSEGV at 0x10 in getMetadata, 2026-11-09
  // 00:07, the same shape patches 88f/88g guarded in drainData). End the
  // stream instead: the end marker is idempotent and skips a source that
  // was never registered.
  if (endpointRef_ == nullptr || endpointRef_->endpoint_ == nullptr) {
    VLOG(1) << toString()
            << " receiveHandshakeResponse with the endpoint already released; ending the stream";
    deliverEndMarker();
    setState(ReceiverState::Done);
    return;
  }
  auto responseBuffer = std::make_shared<HandshakeResponse>();
  uint64_t responseTag = getHandshakeResponseTag(partitionKeyHash_);

  VLOG(3) << toString()
          << " waiting for HandshakeResponse with tag: " << std::hex
          << responseTag << std::dec;

  // Use weak_ptr to prevent use-after-free if close() is called during callback
  std::weak_ptr<UcxExchangeSource> weak = weak_from_this();
  if (request_) {
    completedRequests_.push_back(std::move(request_));
  }
  request_ = endpointRef_->endpoint_
                 ->tagRecvBuilder(
                     responseBuffer.get(),
                     sizeof(*responseBuffer),
                     ucxx::Tag{responseTag},
                     ucxx::TagMaskFull)
                 .callbackFunction(
                     [weak](ucs_status_t status, std::shared_ptr<void> arg) {
                       if (auto self = weak.lock()) {
                         self->onHandshakeResponse(status, arg);
                       }
                     })
                 .callbackData(responseBuffer)
                 .build();
}

void UcxExchangeSource::onHandshakeResponse(
    ucs_status_t status,
    std::shared_ptr<void> arg) {
  // Check if close() was called - avoid processing if we're shutting down
  if (closed_.load(std::memory_order_acquire)) {
    if (draining_.load(std::memory_order_acquire)) {
      onDrainHandshakeResponse(status, arg);
      return;
    }
    VLOG(3) << toString()
            << " onHandshakeResponse called after close, ignoring";
    deliverEndMarker();
    return;
  }
  // Guard against replayed callbacks from UCP wireup replay.
  if (getState() != ReceiverState::WaitingForHandshakeResponse) {
    VLOG(2) << toString() << " onHandshakeResponse called in state "
            << toName(getState()) << ", ignoring (possible UCXX replay)";
    return;
  }

  if (status != UCS_OK) {
    std::string errorMsg = fmt::format(
        "Failed to receive HandshakeResponse from host {}:{}, task {}: {}",
        host_,
        port_,
        partitionKey_.toString(),
        ucs_status_string(status));
    VLOG(0) << errorMsg;
    queue_->setError(errorMsg);
    deliverEndMarker();
    setState(ReceiverState::Done);
    communicator_->addToWorkQueue(getSelfPtr());
    return;
  }

  std::shared_ptr<HandshakeResponse> response =
      std::static_pointer_cast<HandshakeResponse>(arg);

  isIntraNodeTransfer_ = response->isIntraNodeTransfer;

  VLOG(3) << toString() << " + onHandshakeResponse isIntraNodeTransfer="
          << isIntraNodeTransfer_;

  setStateIf(
      ReceiverState::WaitingForHandshakeResponse,
      ReceiverState::ReadyToReceive);
  communicator_->addToWorkQueue(getSelfPtr());
}

void UcxExchangeSource::waitForIntraNodeData() {
  // Check if close() was called
  if (closed_.load(std::memory_order_acquire)) {
    if (draining_.load(std::memory_order_acquire)) {
      drainIntraNode();
      return;
    }
    VLOG(3) << toString()
            << " waitForIntraNodeData called after close, ignoring";
    deliverEndMarker();
    return;
  }

  IntraNodeTransferKey key{
      partitionKey_.taskId, partitionKey_.destination, sequenceNumber_};

  auto result = IntraNodeTransferRegistry::getInstance()->poll(key);

  if (!result.has_value()) {
    // Data not ready yet, re-queue to try again
    ++intraNodePollCount_;
    if (intraNodePollCount_ % 100 == 0) {
      VLOG(2) << "[INTRA] [ExSrc " << toString() << " seq=" << sequenceNumber_
              << "] still polling for data, polls=" << intraNodePollCount_;
    }
    communicator_->addToWorkQueue(getSelfPtr());
    return;
  }

  intraNodePollCount_ = 0;
  if (result->failure.has_value()) {
    failUpstream(*result->failure);
    return;
  }
  onIntraNodeData(std::move(result->data), result->numRows, result->atEnd);
}

void UcxExchangeSource::onIntraNodeData(
    std::shared_ptr<cudf::packed_columns> data,
    vector_size_t numRows,
    bool atEnd) {
  // Check if close() was called
  if (closed_.load(std::memory_order_acquire)) {
    VLOG(3) << toString() << " onIntraNodeData called after close, ignoring";
    deliverEndMarker();
    return;
  }

  if (atEnd) {
    // End of stream
    atEnd_ = true;
    VLOG(3) << toString() << " Intra-node transfer: end of stream";
    deliverEndMarker();
    setState(ReceiverState::Done);

    communicator_->addToWorkQueue(getSelfPtr());
    return;
  }

  if (!data) {
    // Error - should not happen if atEnd is false
    std::string errorMsg = fmt::format(
        "Intra-node transfer data is null for task {}, dest {}, seq {}",
        partitionKey_.taskId,
        partitionKey_.destination,
        sequenceNumber_);
    VLOG(0) << toString() << " " << errorMsg;
    queue_->setError(errorMsg);
    deliverEndMarker();
    setState(ReceiverState::Done);
    communicator_->addToWorkQueue(getSelfPtr());
    return;
  }

  VLOG(3) << toString()
          << " Intra-node transfer: received data for seq=" << sequenceNumber_
          << " size=" << data->gpu_data->size();

  metrics_.numPackedColumns_.addValue(1);
  metrics_.totalBytes_.addValue(data->gpu_data->size());

  // Get a stream from the pool so downstream cuDF operations on this data
  // run on a dedicated stream, not the default stream. The producer already
  // synchronized before enqueuing, so the GPU data is ready. This matches
  // the inter-node (UCX) receive path which also allocates a pool stream.
  auto stream =
      facebook::velox::cudf_velox::cudfGlobalStreamPool().get_stream();

  // Convert packed_columns to PackedTableWithStream for the queue.
  // Create packed_columns from the shared data.
  cudf::packed_columns packedCols(
      std::move(data->metadata), std::move(data->gpu_data));
  // The buffer was allocated by cudf::contiguous_split / cudf::pack on the
  // producer driver's stream (UcxPartitionedOutput) and its rmm::device_buffer
  // still deallocates on that stream. The producer synchronized it before
  // publishing and keeps no reference (the registry entry was moved out), so
  // the buffer is complete and exclusively ours. Consumers compute on 'stream'
  // and drop the CudfVector without a host wait, so its stream-ordered free
  // must be issued on 'stream' as well, behind their kernels: rebind it here,
  // which puts this path on a par with the inter-node path, whose receive
  // buffer is allocated on the stream it travels with. Freed on the producer's
  // stream instead, the buffer could be reused or unmapped (idle pool trimmer)
  // while a consumer kernel still reads it.
  packedCols.gpu_data->set_stream(stream);

  // Unpack to get the table_view and create a packed_table
  cudf::table_view tableView = cudf::unpack(packedCols);
  auto packedTable = std::make_unique<cudf::packed_table>(
      cudf::packed_table{tableView, std::move(packedCols)});

  auto tableWithStream = std::make_unique<PackedTableWithStream>(
      std::move(packedTable), stream, numRows);

  enqueue(std::move(tableWithStream));

  this->sequenceNumber_++;
  setStateIf(
      ReceiverState::WaitingForIntraNodeData, ReceiverState::ReadyToReceive);
  communicator_->addToWorkQueue(getSelfPtr());
}

// ---- draining (patch 63) ----

void UcxExchangeSource::drainProcess() {
  const auto state = getState();
  if (state == ReceiverState::Done) {
    cleanUp();
    return;
  }
  if (drainStarted_) {
    if (state == ReceiverState::WaitingForIntraNodeData) {
      // Polled from the work queue, like waitForIntraNodeData().
      drainIntraNode();
    }
    // Otherwise the completion of the pending request drives the drain.
    return;
  }
  drainStarted_ = true;
  VLOG(1) << toString() << " draining from " << toName(state) << " seq="
          << sequenceNumber_;
  switch (state) {
    case ReceiverState::Created:
      // No handshake was sent: the producer knows nothing of this source.
      finishDraining();
      break;
    case ReceiverState::WaitingForHandshakeComplete:
    case ReceiverState::WaitingForHandshakeResponse:
    case ReceiverState::WaitingForMetadata:
      // The pending request completes into onDrain...(). The handshake and
      // metadata receives take host memory only, so they are left to land.
      break;
    case ReceiverState::WaitingForData:
      // The pending receive holds a device buffer for the page. Cancel it: if
      // the rendezvous has not matched yet, the buffer goes now and
      // onDrainData() posts a receive that takes nothing in its place; if it
      // has, the page lands and is dropped there.
      if (request_ && !request_->isCompleted()) {
        request_->cancel();
      }
      break;
    case ReceiverState::ReadyToReceive:
    case ReceiverState::WaitingForDecompression:
      // Nothing is posted (under backpressure the source was dormant), and the
      // producer's next message, if any, is the metadata of sequenceNumber_.
      // A codec task still running sees closed_ and drops its page. Patch 70:
      // an intra-node producer publishes to the registry and sends no
      // metadata; a UCX receive posted for it never completed (six sources of
      // one failed query sat "in WaitingForMetadata (draining)" for minutes
      // on 2026-11-07, their producers' pages with them).
      if (isIntraNodeTransfer_) {
        drainIntraNode();
      } else {
        drainMetadata();
      }
      break;
    case ReceiverState::WaitingForIntraNodeData:
      drainIntraNode();
      break;
    case ReceiverState::WaitingForMemory:
      // Patch 70: the metadata of chunk sequenceNumber_ was taken and the
      // producer's send of its data waits for a receive; the page needs no
      // buffer any more.
      pendingPage_.reset();
      drainData();
      break;
    case ReceiverState::Done:
      break;
  }
}

void UcxExchangeSource::drainMetadata() {
  if (endpointClosed_.load(std::memory_order_acquire)) {
    finishDraining();
    return;
  }
  setState(ReceiverState::WaitingForMetadata);
  // The same receive as the live path posts; onMetadata() routes its
  // completion to onDrainMetadata() while closed_.
  getMetadata();
}

void UcxExchangeSource::drainData() {
  if (endpointClosed_.load(std::memory_order_acquire)) {
    finishDraining();
    return;
  }
  // Patch 88f: the endpoint reference is released by the cleanup after a
  // failure (a scan out-of-memory upstream, 2026-11-08 01:01 and 00:19) while
  // a cancelled receive's callback still asks for a drain on the communicator
  // thread: with no endpoint there is nothing to match, and dereferencing the
  // released reference took the worker down (SIGSEGV at 0x10 in drainData).
  if (endpointRef_ == nullptr || endpointRef_->endpoint_ == nullptr) {
    // The cleanup that released the endpoint already queued this source's
    // tear-down (cleanUp() is what nulls endpointRef_), so there is nothing
    // to finish here either: finishDraining() would call getSelfPtr() on an
    // object being destroyed (std::bad_weak_ptr -> abort).
    VLOG(1) << toString()
            << " drainData with the endpoint already released; nothing to drain";
    return;
  }
  setState(ReceiverState::WaitingForData);
  if (!metaRecvBuf_) {
    metaRecvBuf_ = std::make_shared<std::vector<uint8_t>>(kMaxMetaBufSize);
  }
  const uint64_t dataTag = getDataTag(partitionKeyHash_, sequenceNumber_);
  VLOG(2) << toString() << " draining the data of chunk " << sequenceNumber_
          << " with a receive that takes nothing, tag " << std::hex << dataTag
          << std::dec;
  std::weak_ptr<UcxExchangeSource> weak = weak_from_this();
  if (request_) {
    completedRequests_.push_back(std::move(request_));
  }
  // Zero length: the sender's rendezvous completes on the ATS that UCX
  // answers a too-small receive with, and the page does not move; an eager
  // message is dropped as truncated. The buffer only gives UCX a valid host
  // address, and the callback carries no page to release.
  request_ = endpointRef_->endpoint_
                 ->tagRecvBuilder(
                     metaRecvBuf_->data(),
                     /*length=*/0,
                     ucxx::Tag{dataTag},
                     ucxx::TagMaskFull)
                 .callbackFunction(
                     [weak](ucs_status_t status, std::shared_ptr<void>) {
                       if (auto self = weak.lock()) {
                         self->onData(status, nullptr);
                       }
                     })
                 .callbackData(metaRecvBuf_)
                 .build();
}

void UcxExchangeSource::onDrainHandshake(ucs_status_t status) {
  drainStarted_ = true;
  if (getState() != ReceiverState::WaitingForHandshakeComplete) {
    VLOG(2) << toString() << " onDrainHandshake in state "
            << toName(getState()) << ", ignoring (possible UCXX replay)";
    return;
  }
  if (status != UCS_OK || endpointClosed_.load(std::memory_order_acquire)) {
    finishDraining();
    return;
  }
  // The producer answers the handshake and then sends its pages.
  setState(ReceiverState::WaitingForHandshakeResponse);
  receiveHandshakeResponse();
}

void UcxExchangeSource::onDrainHandshakeResponse(
    ucs_status_t status,
    const std::shared_ptr<void>& arg) {
  drainStarted_ = true;
  if (getState() != ReceiverState::WaitingForHandshakeResponse) {
    VLOG(2) << toString() << " onDrainHandshakeResponse in state "
            << toName(getState()) << ", ignoring (possible UCXX replay)";
    return;
  }
  if (status != UCS_OK || arg == nullptr) {
    finishDraining();
    return;
  }
  isIntraNodeTransfer_ =
      std::static_pointer_cast<HandshakeResponse>(arg)->isIntraNodeTransfer;
  if (isIntraNodeTransfer_) {
    setState(ReceiverState::WaitingForIntraNodeData);
    drainIntraNode();
  } else {
    drainMetadata();
  }
}

void UcxExchangeSource::onDrainMetadata(
    ucs_status_t status,
    const std::shared_ptr<void>& arg) {
  drainStarted_ = true;
  if (getState() != ReceiverState::WaitingForMetadata) {
    VLOG(2) << toString() << " onDrainMetadata in state " << toName(getState())
            << ", ignoring (possible UCXX replay)";
    return;
  }
  if (status != UCS_OK || arg == nullptr) {
    // Cancelled by the endpoint closing, or failed: nothing more arrives.
    finishDraining();
    return;
  }
  bool finalMessage = true;
  try {
    const auto bytes = std::static_pointer_cast<std::vector<uint8_t>>(arg);
    const auto metadata = MetadataMsg::deserializeMetadataMsg(bytes->data());
    finalMessage = metadata.producerFailed || metadata.atEnd;
  } catch (const std::exception& e) {
    VLOG(1) << toString() << " draining: metadata of chunk " << sequenceNumber_
            << " not deserializable (" << e.what() << "), ending the drain";
  }
  if (finalMessage) {
    // The end of the stream, or the producer failure: the producer has
    // nothing more in flight for this source.
    finishDraining();
    return;
  }
  drainData();
}

void UcxExchangeSource::onDrainData(
    ucs_status_t status,
    const std::shared_ptr<void>& arg) {
  drainStarted_ = true;
  if (getState() != ReceiverState::WaitingForData) {
    VLOG(2) << toString() << " onDrainData in state " << toName(getState())
            << ", ignoring (possible UCXX replay)";
    return;
  }
  if (arg != nullptr) {
    // The receive posted before close() landed, or was cancelled: release the
    // page's device buffer now rather than with this source's requests.
    std::static_pointer_cast<DataAndMetadata>(arg)->dataBuf.reset();
  }
  if (status == UCS_ERR_CANCELED &&
      !endpointClosed_.load(std::memory_order_acquire)) {
    // drainProcess() cancelled the receive posted before close() and it had
    // not matched yet: match the page with a receive that takes nothing.
    drainData();
    return;
  }
  if (status != UCS_OK && status != UCS_ERR_MESSAGE_TRUNCATED) {
    finishDraining();
    return;
  }
  // The page was received, or declined (truncated), either of which
  // completed the producer's send. On to the next message of the stream.
  ++sequenceNumber_;
  drainMetadata();
}

void UcxExchangeSource::drainIntraNode() {
  drainStarted_ = true;
  if (getState() != ReceiverState::WaitingForIntraNodeData) {
    setState(ReceiverState::WaitingForIntraNodeData);
  }
  // The producer publishes each page and waits for it to be taken: take and
  // drop them until the end of the stream or the producer failure.
  IntraNodeTransferKey key{
      partitionKey_.taskId, partitionKey_.destination, sequenceNumber_};
  auto result = IntraNodeTransferRegistry::getInstance()->poll(key);
  if (!result.has_value()) {
    communicator_->addToWorkQueue(getSelfPtr());
    return;
  }
  if (result->failure.has_value() || result->atEnd || result->data == nullptr) {
    finishDraining();
    return;
  }
  ++sequenceNumber_;
  communicator_->addToWorkQueue(getSelfPtr());
}

void UcxExchangeSource::finishDraining() {
  VLOG(1) << toString() << " drained: " << statusString();
  setState(ReceiverState::Done);
  // process() -> drainProcess() -> cleanUp() on the communicator thread.
  communicator_->addToWorkQueue(getSelfPtr());
}

// Patch 107: see the header.
void UcxExchangeSource::onStallScan(std::chrono::steady_clock::time_point now) {
  const auto timeoutMs =
      cudf_velox::CudfConfig::getInstance().exchangeDrainTimeoutMs;
  if (timeoutMs <= 0 || !draining_.load(std::memory_order_acquire)) {
    return;
  }
  const auto state = getState();
  if (state != ReceiverState::WaitingForMetadata &&
      state != ReceiverState::WaitingForHandshakeResponse &&
      state != ReceiverState::WaitingForHandshakeComplete) {
    return;
  }
  const auto nowNs = std::chrono::duration_cast<std::chrono::nanoseconds>(
                         now.time_since_epoch())
                         .count();
  const auto inStateMs =
      (nowNs - stateSinceNs_.load(std::memory_order_relaxed)) / 1'000'000;
  if (inStateMs < timeoutMs) {
    return;
  }
  if (request_ && !request_->isCompleted()) {
    LOG(WARNING) << toString() << " draining in " << toName(state) << " for "
                 << inStateMs << " ms (cudf.exchange_drain_timeout_ms="
                 << timeoutMs << "): the producer is gone, cancelling the "
                 << "pending receive to end the drain";
    request_->cancel();
    return;
  }
  // Nothing posted to cancel (or already completed): end the drain here.
  LOG(WARNING) << toString() << " draining in " << toName(state) << " for "
               << inStateMs << " ms with no pending receive: ending the drain";
  finishDraining();
}

bool UcxExchangeSource::setStateIf(
    UcxExchangeSource::ReceiverState expected,
    UcxExchangeSource::ReceiverState desired) {
  ReceiverState exp = expected;
  // since spurious failures can happen even if state_ == expected, we need
  // to do this in a loop.
  while (!state_.compare_exchange_strong(
      exp, desired, std::memory_order_acq_rel, std::memory_order_relaxed)) {
    if (exp != expected) {
      // no spurious failure, state isn't what we've expected.
      return false;
    }
    // spurious failure.
    exp = expected; // reset for the next try
  }
  VLOG(2) << (isIntraNodeTransfer_ ? "[INTRA]" : "[REMOTE]") << " [ExSrc "
          << toString() << " seq=" << sequenceNumber_ << "] "
          << toName(expected) << " -> " << toName(desired);
  return true;
}

} // namespace facebook::velox::ucx_exchange
