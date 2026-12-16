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

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/CudfPrestoOutput.h"
#include "velox/experimental/cudf/exec/Utilities.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/exec/VeloxHashPartition.h"
#include "velox/experimental/cudf/serializers/PrestoPageDevice.h"

#include "velox/common/compression/Compression.h"
#include "velox/common/time/Timer.h"
#include "velox/exec/HashPartitionFunction.h"
#include "velox/exec/OutputTransportRegistry.h"
#include "velox/exec/RoundRobinPartitionFunction.h"
#include "velox/exec/SerializedPage.h"
#include "velox/exec/Task.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
#include "velox/serializers/PrestoSerializer.h"
#include "velox/serializers/PrestoSerializerSerializationUtils.h"
#include "velox/vector/VectorStream.h"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/aligned.hpp>

#include <cuda_runtime.h>

#include <folly/io/IOBuf.h>
#include <nvcomp/lz4.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <numeric>

namespace facebook::velox::cudf_velox {
namespace {

using serializer::presto::PrestoOutputStreamListener;
using serializer::presto::detail::kCheckSumBitMask;
using serializer::presto::detail::kCompressedBitMask;
using serializer::presto::detail::kHeaderSize;

// Header fields set on the host when the pages are compressed or checksummed.
constexpr int32_t kCodecMarkerOffset = sizeof(int32_t);
constexpr int32_t kUncompressedSizeOffset = kCodecMarkerOffset + 1;
constexpr int32_t kCompressedSizeOffset =
    kUncompressedSizeOffset + sizeof(int32_t);
constexpr int32_t kChecksumOffset = kHeaderSize - sizeof(int64_t);
// A wave of pages is laid out on the device at once and copied to the host in
// batches. Both are a number of pages, bounded in bytes. nvcomp compresses
// the pages of a wave in parallel, one chunk each, so a compressed wave holds
// more of its smaller pages.
constexpr int64_t kPagesPerWave = 32;
constexpr int64_t kPagesPerCompressedWave = 256;
constexpr int64_t kMaxWaveBytes = 256LL << 20;
constexpr int64_t kPagesPerHostBatch = 8;
constexpr int64_t kMaxHostBatchBytes = 64LL << 20;
constexpr size_t kPinnedAlignment = rmm::CUDA_ALLOCATION_ALIGNMENT;
// Page bodies start at this alignment inside a wave buffer. It covers the
// input, output and workspace alignment of nvcomp's LZ4, which compressWave()
// checks, and device allocations are aligned to it.
constexpr size_t kBodyAlignment = rmm::CUDA_ALLOCATION_ALIGNMENT;

/// Size in bytes of a value of 'type' in its Presto block, 0 for the
/// VARIABLE_WIDTH encoding, nullopt when the type has no flat encoding.
std::optional<int32_t> flatWidth(const TypePtr& type) {
  switch (type->kind()) {
    case TypeKind::BOOLEAN:
    case TypeKind::TINYINT:
      return 1;
    case TypeKind::SMALLINT:
      return 2;
    case TypeKind::INTEGER:
    case TypeKind::REAL:
      return 4;
    case TypeKind::BIGINT:
    case TypeKind::DOUBLE:
    case TypeKind::TIMESTAMP:
      return 8;
    case TypeKind::HUGEINT:
      return 16;
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
      return 0;
    default:
      return std::nullopt;
  }
}

// Scale from the cuDF timestamp unit to Presto milliseconds.
bool timestampScale(cudf::type_id id, int64_t& mul, int64_t& div) {
  mul = 1;
  div = 1;
  switch (id) {
    case cudf::type_id::TIMESTAMP_SECONDS:
      mul = 1'000;
      return true;
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
      return true;
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
      div = 1'000;
      return true;
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
      div = 1'000'000;
      return true;
    default:
      return false;
  }
}

int64_t pageBytesFor(const core::QueryConfig& config, bool lz4) {
  const char* key = lz4 ? CudfConfig::kCudfPrestoOutputLz4PageBytes
                        : CudfConfig::kCudfPrestoOutputPageBytes;
  const auto pageBytes = config.get<int64_t>(
      key,
      lz4 ? CudfConfig::getInstance().prestoOutputLz4PageBytes
          : CudfConfig::getInstance().prestoOutputPageBytes);
  VELOX_USER_CHECK_GT(pageBytes, 0, "{} must be positive", key);
  VELOX_USER_CHECK_LE(
      pageBytes,
      std::numeric_limits<int32_t>::max() / 2,
      "{} must fit a Presto page",
      key);
  return pageBytes;
}

double minCompressionRatioFor(const core::QueryConfig& config) {
  const auto ratio = config.get<double>(
      CudfConfig::kCudfPrestoOutputMinCompressionRatio,
      CudfConfig::getInstance().prestoOutputMinCompressionRatio);
  VELOX_USER_CHECK(
      ratio > 0 && ratio <= 1,
      "{} must be in (0, 1], got {}",
      CudfConfig::kCudfPrestoOutputMinCompressionRatio,
      ratio);
  return ratio;
}

void checkNvcomp(nvcompStatus_t status, const char* what) {
  VELOX_CHECK_EQ(
      static_cast<int>(status),
      static_cast<int>(nvcompSuccess),
      "nvcomp LZ4 {} failed",
      what);
}

constexpr size_t alignUp(size_t value, size_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

// Frees a page's pinned memory once the IOBuf is released, which happens on
// the consumer's thread long after the operator may be gone. Holds the task
// meanwhile, as the bufferReleaseFn of exec::PartitionedOutput does.
struct PageRelease {
  size_t bytes;
  rmm::host_device_async_resource_ref mr;
  std::shared_ptr<exec::Task> task;
};

void releasePage(void* data, void* userData) {
  auto* release = static_cast<PageRelease*>(userData);
  try {
    release->mr.deallocate_sync(data, release->bytes, kPinnedAlignment);
  } catch (const std::exception& e) {
    LOG(ERROR) << "Failed to free a pinned Presto page: " << e.what();
  }
  delete release;
}

int64_t nowNanos() {
  return static_cast<int64_t>(SteadyTime::now<std::chrono::nanoseconds>());
}

template <typename T>
void putValue(std::vector<uint8_t>& out, T value) {
  uint8_t bytes[sizeof(T)];
  std::memcpy(bytes, &value, sizeof(T));
  out.insert(out.end(), bytes, bytes + sizeof(T));
}

// Marks a page of rows that stay pending for the next partition pass instead
// of going to a destination.
constexpr int32_t kCarriedPage = -1;

// Whether the device hash of a column of the cuDF type 'id' is the hash
// exec::VectorHasher gives the values of the Velox 'type' the column holds.
// The kernel of exec/VeloxHashPartition picks the hash by the cuDF type of
// the column (the Velox type only tells a TIMESTAMP WITH TIME ZONE apart), so
// a key held in another representation than these, a count that cuDF returns
// as INT32 for a BIGINT say, would hash as the wrong type.
bool deviceHashMatchesVeloxHash(cudf::type_id id, const TypePtr& type) {
  if (isTimestampWithTimeZoneType(type)) {
    return id == cudf::type_id::INT64;
  }
  switch (type->kind()) {
    case TypeKind::BOOLEAN:
      return id == cudf::type_id::BOOL8;
    case TypeKind::TINYINT:
    case TypeKind::SMALLINT:
    case TypeKind::INTEGER:
      // The three widths hash the sign-extended 32-bit value, a day count
      // included.
      return id == cudf::type_id::INT8 || id == cudf::type_id::INT16 ||
          id == cudf::type_id::INT32 || id == cudf::type_id::TIMESTAMP_DAYS ||
          id == cudf::type_id::DURATION_DAYS;
    case TypeKind::BIGINT:
      // 64-bit values hash as they are, the ticks of a duration included. A
      // short decimal may be held in 32 bits, which the kernel widens.
      return id == cudf::type_id::INT64 || id == cudf::type_id::DECIMAL64 ||
          id == cudf::type_id::DURATION_SECONDS ||
          id == cudf::type_id::DURATION_MILLISECONDS ||
          id == cudf::type_id::DURATION_MICROSECONDS ||
          id == cudf::type_id::DURATION_NANOSECONDS ||
          (id == cudf::type_id::DECIMAL32 && type->isDecimal());
    case TypeKind::HUGEINT:
      return id == cudf::type_id::DECIMAL128;
    case TypeKind::REAL:
      return id == cudf::type_id::FLOAT32;
    case TypeKind::DOUBLE:
      return id == cudf::type_id::FLOAT64;
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
      return id == cudf::type_id::STRING;
    case TypeKind::TIMESTAMP:
      return id == cudf::type_id::TIMESTAMP_SECONDS ||
          id == cudf::type_id::TIMESTAMP_MILLISECONDS ||
          id == cudf::type_id::TIMESTAMP_MICROSECONDS ||
          id == cudf::type_id::TIMESTAMP_NANOSECONDS;
    default:
      return false;
  }
}

// Why the several destinations of 'node' stay with exec::PartitionedOutput,
// or nullopt when the GPU assigns every row the destination that operator
// assigns it: a hash function over keys whose device hash is the Velox hash,
// or a round-robin function, which promises no destination to any row.
std::optional<std::string> partitionedFallbackReason(
    const core::PartitionedOutputNode& node) {
  if (node.isReplicateNullsAndAny()) {
    return "rows with null keys replicated to every destination";
  }
  const auto& spec = node.partitionFunctionSpecPtr();
  if (spec == nullptr) {
    return "no partition function";
  }
  if (dynamic_cast<const exec::RoundRobinPartitionFunctionSpec*>(spec.get()) !=
      nullptr) {
    return std::nullopt;
  }
  const auto* hashSpec =
      dynamic_cast<const exec::HashPartitionFunctionSpec*>(spec.get());
  if (hashSpec == nullptr) {
    return fmt::format("partition function {}", spec->toString());
  }
  const auto& inputType = node.inputType();
  const auto& specType = hashSpec->inputType();
  size_t numConstants = 0;
  for (const auto channel : hashSpec->keyChannels()) {
    if (channel == kConstantChannel) {
      ++numConstants;
      continue;
    }
    if (specType == nullptr || channel >= specType->size() ||
        channel >= inputType->size()) {
      return fmt::format("partition key channel {} outside the input", channel);
    }
    const auto& type = specType->childAt(channel);
    if (!type->equivalent(*inputType->childAt(channel))) {
      return fmt::format(
          "partition key of type {} over an input column of type {}",
          type->toString(),
          inputType->childAt(channel)->toString());
    }
    if (!veloxHashSupportsKeyType(type) || !isTypeHeldByCudf(type)) {
      return fmt::format("partition key of type {}", type->toString());
    }
  }
  if (numConstants != hashSpec->constValues().size()) {
    return "constant partition keys without their values";
  }
  for (const auto& value : hashSpec->constValues()) {
    if (value == nullptr) {
      return "constant partition key without a value";
    }
  }
  return std::nullopt;
}

} // namespace

// Device layout of one output column of the table being serialized.
struct CudfPrestoOutput::Column {
  std::string_view encodingName;
  // Value size in bytes, 0 for strings.
  int32_t width{0};
  // Fixed width: values of row 0 on the device; dense valid rows when
  // 'compacted'.
  const uint8_t* values{nullptr};
  bool compacted{false};
  // Strings: chars addressed by the absolute cuDF offsets.
  const char* chars{nullptr};
  detail::StringOffsets offsets{};
  // Null handling; 'mask' is null when the column has no nulls.
  const cudf::bitmask_type* mask{nullptr};
  int64_t firstBit{0};
  std::vector<int32_t> pageNulls;
  std::vector<int64_t> validBefore;
  // Strings: absolute chars offset at each page boundary (numPages + 1).
  std::vector<int64_t> charsBounds;
  // Owned conversions: a cast or purged column, and dense value buffers.
  std::unique_ptr<cudf::column> owned;
  rmm::device_buffer dense;

  bool isString() const {
    return width == 0;
  }
};

// Serialization state of one table.
struct CudfPrestoOutput::Serializer {
  explicit Serializer(cuda::stream_ref stream_) : stream(stream_) {}

  cuda::stream_ref stream;
  // At most one of the two owns the table; neither does for zero columns.
  CudfVectorPtr input;
  std::unique_ptr<cudf::table> table;
  int32_t numRows{0};
  std::vector<Column> columns;
  // Row boundaries of the pages (numPages + 1).
  std::vector<int64_t> bounds;
  std::vector<int64_t> pageSizes;
  // Partitioned output: the destination of each page, kCarriedPage for a
  // page of rows that stay pending. Empty when every page goes to
  // destination 0.
  std::vector<int32_t> pageDestinations;
  size_t nextPage{0};

  size_t numPages() const {
    return pageSizes.size();
  }

  bool done() const {
    return nextPage >= pageSizes.size();
  }

  bool carried(size_t page) const {
    return !pageDestinations.empty() && pageDestinations[page] == kCarriedPage;
  }

  int32_t destination(size_t page) const {
    return pageDestinations.empty() ? 0 : pageDestinations[page];
  }

  // Moves 'nextPage' to the next page that goes to a destination.
  void skipCarriedPages() {
    while (nextPage < pageSizes.size() && carried(nextPage)) {
      ++nextPage;
    }
  }
};

CudfPrestoOutput::CudfPrestoOutput(
    int32_t operatorId,
    exec::DriverCtx* ctx,
    const std::shared_ptr<const core::PartitionedOutputNode>& planNode,
    bool eagerFlush,
    const std::shared_ptr<exec::DefaultOutputBufferManager>& bufferManager)
    : CudfOperatorBase(
          operatorId,
          ctx,
          planNode->outputType(),
          planNode->id(),
          "CudfPrestoOutput",
          nvtx3::rgb{148, 0, 211}, // Purple
          NvtxMethodFlag::kAll,
          std::nullopt,
          planNode),
      bufferManager_(bufferManager),
      inputType_(planNode->inputType()),
      outputChannels_(
          exec::calculateOutputChannels(
              planNode->inputType(),
              planNode->outputType(),
              planNode->outputType())),
      // Patch 95: LZ4 pages only when the consumer decodes LZ4 (see
      // shuffleCompressionIsLz4()); under shuffle compression NONE the
      // deserializer would feed a compressed body to the no-op codec
      // ("NoCompressionCodec: invalid uncompressed length").
      lz4_(compressesWithLz4(ctx->queryConfig()) &&
           shuffleCompressionIsLz4(ctx->queryConfig())),
      minCompressionRatio_(minCompressionRatioFor(ctx->queryConfig())),
      pageBytes_(pageBytesFor(ctx->queryConfig(), lz4_)),
      waveBytes_(
          std::min(
              kMaxWaveBytes,
              (lz4_ ? kPagesPerCompressedWave : kPagesPerWave) * pageBytes_)),
      hostBatchBytes_(
          std::min(kMaxHostBatchBytes, kPagesPerHostBatch * pageBytes_)),
      eagerFlush_(eagerFlush),
      listener_(
          bufferManager == nullptr ? nullptr : bufferManager->newListener()),
      checksumListener_(
          dynamic_cast<PrestoOutputStreamListener*>(listener_.get())),
      pinnedMr_(cudf::get_pinned_memory_resource()) {
  VELOX_CHECK_NOT_NULL(
      bufferManager, "CudfPrestoOutput requires an output buffer manager");
  initPartitioning(*planNode, *ctx);
}

void CudfPrestoOutput::initPartitioning(
    const core::PartitionedOutputNode& node,
    const exec::DriverCtx& ctx) {
  numDestinations_ = node.numPartitions();
  if (numDestinations_ == 1) {
    return;
  }
  VELOX_CHECK(
      node.isPartitioned(),
      "CudfPrestoOutput serves several destinations of a partitioned output "
      "only");
  VELOX_CHECK(
      !node.isReplicateNullsAndAny(),
      "CudfPrestoOutput does not replicate rows to every destination");
  // The keys come from the spec object, as they do for CudfLocalPartition
  // and the UCX output: its channels (kConstantChannel for a constant key)
  // and constant values are what exec::HashPartitionFunction hashes. They
  // index the node's input layout, which is the layout the rows are
  // partitioned in, before the output layout drops or reorders columns.
  const auto& spec = node.partitionFunctionSpec();
  if (const auto* hashSpec =
          dynamic_cast<const exec::HashPartitionFunctionSpec*>(&spec)) {
    partitioning_ = Partitioning::kHash;
    const auto& constants = hashSpec->constValues();
    size_t constIndex = 0;
    for (const auto channel : hashSpec->keyChannels()) {
      if (channel == kConstantChannel) {
        VELOX_CHECK_LT(
            constIndex,
            constants.size(),
            "Constant partition key value is missing");
        const auto& value = constants[constIndex++];
        hashKeyChannels_.push_back(kConstantChannel);
        hashKeyTypes_.push_back(value->type());
        hashKeyConstants_.push_back(value);
        continue;
      }
      VELOX_CHECK_LT(channel, inputType_->size());
      hashKeyChannels_.push_back(channel);
      hashKeyTypes_.push_back(hashSpec->inputType()->childAt(channel));
    }
    VELOX_CHECK_EQ(
        constIndex,
        constants.size(),
        "Constant partition key values are unused");
    // Without a key column every row has the hash of the constants, 0
    // without keys, as exec::HashPartitionFunction::partition() returns.
    constantDestination_ = veloxConstantKeysPartition(
        hashKeyChannels_,
        hashKeyConstants_,
        static_cast<uint32_t>(numDestinations_),
        /*localExchange=*/false);
  } else {
    VELOX_CHECK_NOT_NULL(
        dynamic_cast<const exec::RoundRobinPartitionFunctionSpec*>(&spec),
        "CudfPrestoOutput partitions by a hash or a round-robin function only");
    partitioning_ = Partitioning::kRoundRobin;
    // Drivers start at different destinations, so that their remainders and
    // their small outputs do not all feed the same ones.
    roundRobinStart_ = static_cast<uint32_t>(ctx.driverId) %
        static_cast<uint32_t>(numDestinations_);
  }

  const auto& config = ctx.queryConfig();
  const auto pendingBytes = config.get<int64_t>(
      CudfConfig::kCudfPrestoOutputPartitionPendingBytes,
      CudfConfig::getInstance().prestoOutputPartitionPendingBytes);
  VELOX_USER_CHECK_GT(
      pendingBytes,
      0,
      "{} must be positive",
      CudfConfig::kCudfPrestoOutputPartitionPendingBytes);
  // A pass is due at about a page per destination that receives rows.
  const int64_t numTargets =
      constantDestination_.has_value() ? 1 : numDestinations_;
  partitionBatchBytes_ = std::min(pendingBytes, numTargets * pageBytes_);
  partitionBatchRows_ =
      std::min<int64_t>(numTargets * kMaxPageRows, int64_t{1} << 30);
  minDestinationBytes_ = partitionBatchBytes_ / numTargets / 4;
  // A pass costs device calls and device memory of its own, so low device
  // memory starts one only over input that is worth it: a quarter of a
  // batch, which is at most four times the passes and never a pass per
  // small input batch.
  partitionPressureBytes_ = std::max<int64_t>(1, partitionBatchBytes_ / 4);
  // A destination's share is often just over a page, since a pass gathers
  // about a page per destination. Its last quarter page at most stays in the
  // page before, unless LZ4 could not take the larger page as one chunk.
  const int64_t lastPageBytes = pageBytes_ / 4;
  const bool fitsLz4Chunk = pageBytes_ + lastPageBytes <=
      static_cast<int64_t>(nvcompLZ4CompressionMaxAllowedChunkSize);
  minLastPageBytes_ = (!lz4_ || fitsLz4Chunk) ? lastPageBytes : 0;
  flushFreeFraction_ = config.get<double>(
      CudfConfig::kCudfBatchFlushFreeFraction,
      CudfConfig::getInstance().batchFlushFreeFraction);
}

CudfPrestoOutput::~CudfPrestoOutput() = default;

// static
std::shared_ptr<exec::DefaultOutputBufferManager>
CudfPrestoOutput::bufferManagerFor(
    const core::PartitionedOutputNode& node,
    const core::QueryCtx& queryCtx) {
  auto entry =
      exec::OutputTransportRegistry::tryGet(queryCtx, node.transportKind());
  if (entry == nullptr) {
    return nullptr;
  }
  return std::dynamic_pointer_cast<exec::DefaultOutputBufferManager>(
      entry->manager);
}

// static
bool CudfPrestoOutput::isEnabled(const core::QueryConfig& config) {
  return config.get<bool>(
      CudfConfig::kCudfPrestoOutputEnabled,
      CudfConfig::getInstance().prestoOutputEnabled);
}

// static
bool CudfPrestoOutput::isPartitionedEnabled(const core::QueryConfig& config) {
  return config.get<bool>(
      CudfConfig::kCudfPrestoOutputPartitionedEnabled,
      CudfConfig::getInstance().prestoOutputPartitionedEnabled);
}

// static
bool CudfPrestoOutput::compressesWithLz4(const core::QueryConfig& config) {
  const auto compression = config.get<std::string>(
      CudfConfig::kCudfPrestoOutputCompression,
      CudfConfig::getInstance().prestoOutputCompression);
  if (compression == "lz4") {
    return true;
  }
  VELOX_USER_CHECK_EQ(
      compression,
      "none",
      "{} must be none or lz4",
      CudfConfig::kCudfPrestoOutputCompression);
  return false;
}

// static
bool CudfPrestoOutput::shuffleCompressionIsLz4(const core::QueryConfig& config) {
  return common::stringToCompressionKind(config.shuffleCompressionKind()) ==
      common::CompressionKind::CompressionKind_LZ4;
}

// static
std::optional<std::string> CudfPrestoOutput::cpuFallbackReason(
    const core::PartitionedOutputNode& node,
    const core::QueryCtx& queryCtx) {
  const auto& config = queryCtx.queryConfig();
  if (!isEnabled(config)) {
    return fmt::format("disabled by {}", CudfConfig::kCudfPrestoOutputEnabled);
  }
  if (node.numPartitions() != 1 || !node.keys().empty()) {
    // Patch 150: several destinations are served for a partitioned output
    // whose partition function the GPU reproduces. The reason of an output
    // that is switched off is the one from before the switch existed.
    if (node.numPartitions() == 1 || !node.isPartitioned() ||
        !isPartitionedEnabled(config)) {
      return fmt::format(
          "output partitioned across {} destinations", node.numPartitions());
    }
    if (auto reason = partitionedFallbackReason(node)) {
      return reason;
    }
  }
  if (node.serdeKind() != VectorSerde::kindName(VectorSerde::Kind::kPresto)) {
    return fmt::format("{} serde", node.serdeKind());
  }
  // Pages compressed on the GPU satisfy an LZ4 shuffle compression; any
  // other compression is the CPU serializer's. Under NONE the operator runs
  // too, writing uncompressed pages (Patch 95: it used to compress them when
  // cudf.presto_output_compression was lz4, which the NONE codec rejects).
  const auto compression = config.shuffleCompressionKind();
  const auto compressionKind = common::stringToCompressionKind(compression);
  if (compressionKind != common::CompressionKind::CompressionKind_NONE &&
      !(compressionKind == common::CompressionKind::CompressionKind_LZ4 &&
        compressesWithLz4(config))) {
    return fmt::format("shuffle compression {}", compression);
  }
  if (bufferManagerFor(node, queryCtx) == nullptr) {
    return fmt::format(
        "output transport {} without the default output buffer manager",
        node.transportKind());
  }
  for (const auto& type : node.outputType()->children()) {
    // Patch 65: a TIMESTAMP WITH TIME ZONE goes out as the packed INT64 it is
    // held in, which is its Presto page encoding (LONG_ARRAY).
    if (!isTypeHeldByCudf(type)) {
      return fmt::format("cuDF cannot hold {}", type->toString());
    }
    if (!flatWidth(type).has_value()) {
      return fmt::format("{} has no flat Presto encoding", type->toString());
    }
  }
  return std::nullopt;
}

void CudfPrestoOutput::doAddInput(RowVectorPtr input) {
  VELOX_CHECK_EQ(
      blockingReason_,
      exec::BlockingReason::kNotBlocked,
      "addInput while blocked on the consumer");
  if (input->size() == 0) {
    return;
  }
  auto cudfInput = std::dynamic_pointer_cast<CudfVector>(input);
  VELOX_CHECK_NOT_NULL(cudfInput, "CudfPrestoOutput expects GPU input");
  pendingRows_ += cudfInput->size();
  pendingBytes_ += cudfInput->estimateFlatSize();
  pendingInputs_.push_back(std::move(cudfInput));
  hasFreshInput_ = true;
}

RowVectorPtr CudfPrestoOutput::doGetOutput() {
  drain();
  return nullptr;
}

exec::BlockingReason CudfPrestoOutput::isBlocked(ContinueFuture* future) {
  if (blockingReason_ != exec::BlockingReason::kNotBlocked) {
    *future = std::move(future_);
    blockingReason_ = exec::BlockingReason::kNotBlocked;
    return exec::BlockingReason::kWaitForConsumer;
  }
  return exec::BlockingReason::kNotBlocked;
}

void CudfPrestoOutput::startSerializer() {
  VELOX_CHECK(!pendingInputs_.empty());
  auto serializer =
      std::make_unique<Serializer>(pendingInputs_.front()->stream());
  auto mr = get_temp_mr();
  const auto numColumns = outputType_->size();

  VELOX_CHECK_LE(
      pendingRows_,
      std::numeric_limits<int32_t>::max(),
      "Presto output batch exceeds the cuDF row limit");
  serializer->numRows = static_cast<int32_t>(pendingRows_);

  cudf::table_view view;
  if (numColumns == 0) {
    // The pages carry only row counts.
  } else if (pendingInputs_.size() == 1) {
    serializer->input = std::move(pendingInputs_.front());
    view = serializer->input->getTableView();
  } else {
    serializer->table = getConcatenatedTable(
        std::move(pendingInputs_), inputType_, serializer->stream, mr);
    view = serializer->table->view();
  }
  pendingInputs_.clear();
  pendingRows_ = 0;
  pendingBytes_ = 0;
  if (numColumns > 0 && !outputChannels_.empty()) {
    view = view.select(outputChannels_.begin(), outputChannels_.end());
  }

  layoutPages(serializer.get(), view, {});
  serializer_ = std::move(serializer);
}

void CudfPrestoOutput::layoutPages(
    Serializer* serializer,
    cudf::table_view view,
    std::span<const int64_t> rangeBounds) {
  auto mr = get_temp_mr();
  const auto numColumns = outputType_->size();
  auto stream = serializer->stream;
  const int32_t numRows = serializer->numRows;
  VELOX_CHECK_EQ(static_cast<size_t>(view.num_columns()), numColumns);
  serializer->columns.resize(numColumns);

  // Serialized bits per row apart from string bytes: values, offsets and null
  // bits. Page boundaries follow from them and the string lengths.
  int64_t fixedBitsPerRow = 0;
  std::vector<detail::StringOffsets> stringOffsets;
  for (size_t i = 0; i < numColumns; ++i) {
    auto col = view.column(i);
    auto& column = serializer->columns[i];
    const auto& type = outputType_->childAt(i);
    const auto width = flatWidth(type);
    VELOX_CHECK(
        width.has_value(), "No flat Presto encoding for {}", type->toString());
    column.width = *width;
    column.encodingName = serializer::presto::detail::typeToEncodingName(type);
    VELOX_CHECK_EQ(col.size(), numRows);

    if (column.isString()) {
      VELOX_CHECK_EQ(
          static_cast<int32_t>(col.type().id()),
          static_cast<int32_t>(cudf::type_id::STRING),
          "Expected a cuDF STRING column for {}",
          type->toString());
      // Presto repeats the previous offset for a null string, so the bytes of
      // null rows must go.
      if (col.null_count() > 0 && cudf::may_have_nonempty_nulls(col) &&
          cudf::has_nonempty_nulls(col, stream)) {
        column.owned = cudf::purge_nonempty_nulls(col, stream, mr);
        col = column.owned->view();
      }
      cudf::strings_column_view strings(col);
      auto offsetsView = strings.offsets();
      column.offsets = {offsetsView.head(), offsetsView.type(), col.offset()};
      column.chars = strings.chars_begin(stream);
      stringOffsets.push_back(column.offsets);
      fixedBitsPerRow += 8 * sizeof(int32_t);
    } else {
      // Bring the values to the representation cuDF uses for the Velox type,
      // e.g. a compact DECIMAL32 reader column to DECIMAL64.
      if (type->kind() != TypeKind::TIMESTAMP &&
          static_cast<int32_t>(cudf::size_of(col.type())) != column.width) {
        column.owned = cudf::cast(col, veloxToCudfDataType(type), stream, mr);
        col = column.owned->view();
      }
      VELOX_CHECK_EQ(
          static_cast<int32_t>(cudf::size_of(col.type())),
          column.width,
          "Unexpected cuDF value width for {}",
          type->toString());
      const uint8_t* raw = col.head<uint8_t>() +
          static_cast<int64_t>(col.offset()) * column.width;
      int32_t numValues = numRows;
      if (col.null_count() > 0) {
        // Presto blocks hold the values of the non-null rows only. The values
        // of null rows are undefined, so nothing below may read them.
        numValues = numRows - col.null_count();
        rmm::device_buffer dense(
            static_cast<size_t>(numValues) * column.width, stream, mr);
        const auto copied = detail::compactValid(
            raw,
            column.width,
            col.null_mask(),
            col.offset(),
            numRows,
            static_cast<uint8_t*>(dense.data()),
            stream);
        VELOX_CHECK_EQ(copied, numValues);
        column.dense = std::move(dense);
        raw = static_cast<const uint8_t*>(column.dense.data());
        column.compacted = true;
      }
      // Converted values go into the compacted copy in place, or into a copy
      // of their own.
      auto converted = [&]() -> uint8_t* {
        if (!column.compacted) {
          column.dense = rmm::device_buffer(
              static_cast<size_t>(numValues) * column.width, stream, mr);
        }
        return static_cast<uint8_t*>(column.dense.data());
      };
      if (type->kind() == TypeKind::TIMESTAMP) {
        int64_t mul;
        int64_t div;
        VELOX_CHECK(
            timestampScale(col.type().id(), mul, div),
            "Expected a cuDF timestamp column for {}",
            type->toString());
        if (mul != 1 || div != 1) {
          auto* millis = reinterpret_cast<int64_t*>(converted());
          VELOX_USER_CHECK(
              detail::timestampsToMillis(
                  reinterpret_cast<const int64_t*>(raw),
                  numValues,
                  mul,
                  div,
                  millis,
                  stream,
                  mr),
              "Could not convert the TIMESTAMP values of {} to milliseconds",
              outputType_->nameOf(i));
          raw = reinterpret_cast<const uint8_t*>(millis);
        }
      } else if (type->kind() == TypeKind::HUGEINT) {
        auto* java = reinterpret_cast<__int128_t*>(converted());
        detail::decimalsToJava(
            reinterpret_cast<const __int128_t*>(raw), numValues, java, stream);
        raw = reinterpret_cast<const uint8_t*>(java);
      }
      fixedBitsPerRow += 8 * column.width;
      column.values = raw;
    }

    if (col.null_count() > 0) {
      column.mask = col.null_mask();
      column.firstBit = col.offset();
      fixedBitsPerRow += 1;
    }
  }

  serializer->bounds = rangeBounds.empty()
      ? detail::prestoPageBoundaries(
            numRows,
            fixedBitsPerRow,
            stringOffsets,
            pageBytes_,
            kMaxPageRows,
            stream,
            mr)
      : detail::prestoPageBoundariesInRanges(
            numRows,
            fixedBitsPerRow,
            stringOffsets,
            rangeBounds,
            pageBytes_,
            minLastPageBytes_,
            kMaxPageRows,
            stream,
            mr);
  const auto& bounds = serializer->bounds;
  const size_t numPages = bounds.size() - 1;

  for (auto& column : serializer->columns) {
    if (column.mask != nullptr) {
      std::vector<cudf::size_type> ranges;
      ranges.reserve(2 * numPages);
      for (size_t p = 0; p < numPages; ++p) {
        ranges.push_back(
            static_cast<cudf::size_type>(column.firstBit + bounds[p]));
        ranges.push_back(
            static_cast<cudf::size_type>(column.firstBit + bounds[p + 1]));
      }
      column.pageNulls =
          cudf::segmented_null_count(column.mask, ranges, stream);
      VELOX_CHECK_EQ(column.pageNulls.size(), numPages);
      if (!column.isString()) {
        column.validBefore.resize(numPages);
        int64_t valid = 0;
        for (size_t p = 0; p < numPages; ++p) {
          column.validBefore[p] = valid;
          valid += (bounds[p + 1] - bounds[p]) - column.pageNulls[p];
        }
      }
    }
    if (column.isString()) {
      column.charsBounds =
          detail::gatherStringOffsets(column.offsets, bounds, stream, mr);
    }
  }

  serializer->pageSizes.resize(numPages);
  for (size_t p = 0; p < numPages; ++p) {
    const int64_t rows = bounds[p + 1] - bounds[p];
    int64_t size = kHeaderSize + sizeof(int32_t);
    for (const auto& column : serializer->columns) {
      const int32_t nulls = column.mask != nullptr ? column.pageNulls[p] : 0;
      // Encoding name, position count and the has-nulls byte.
      size +=
          sizeof(int32_t) + column.encodingName.size() + sizeof(int32_t) + 1;
      if (nulls > 0) {
        size += (rows + 7) / 8;
      }
      if (column.isString()) {
        size += sizeof(int32_t) * rows + sizeof(int32_t) +
            (column.charsBounds[p + 1] - column.charsBounds[p]);
      } else {
        size += (rows - nulls) * column.width;
      }
    }
    VELOX_CHECK_LE(
        size,
        std::numeric_limits<int32_t>::max(),
        "A Presto page of {} rows exceeds the int32 size limit; lower {}",
        rows,
        lz4_ ? CudfConfig::kCudfPrestoOutputLz4PageBytes
             : CudfConfig::kCudfPrestoOutputPageBytes);
    serializer->pageSizes[p] = size;
  }
}

std::pair<std::unique_ptr<cudf::table>, std::vector<int64_t>>
CudfPrestoOutput::hashPartition(
    const cudf::table_view& input,
    cuda::stream_ref stream,
    bool& keysCast) {
  auto mr = get_temp_mr();
  // A key column held in another representation than the ones whose device
  // hash is the hash of its Velox values is cast to the representation of
  // its Velox type first. The cast takes the place of the column in the
  // partitioned rows, which the pages are cut from.
  std::vector<cudf::column_view> columns(input.begin(), input.end());
  std::vector<std::unique_ptr<cudf::column>> casts;
  for (size_t i = 0; i < hashKeyChannels_.size(); ++i) {
    const auto channel = hashKeyChannels_[i];
    if (channel == kConstantChannel) {
      continue;
    }
    VELOX_CHECK_LT(channel, columns.size());
    auto& column = columns[channel];
    const auto& type = hashKeyTypes_[i];
    if (deviceHashMatchesVeloxHash(column.type().id(), type)) {
      continue;
    }
    const auto target = veloxToCudfDataType(type);
    VELOX_CHECK(
        deviceHashMatchesVeloxHash(target.id(), type),
        "The cuDF type of a partition key type has no Velox hash: {}",
        type->toString());
    VELOX_CHECK(
        cudf::is_supported_cast(column.type(), target),
        "The cuDF column of a partition key cannot be cast to its type: {} "
        "of type {}",
        inputType_->nameOf(channel),
        type->toString());
    casts.push_back(cudf::cast(column, target, stream, mr));
    column = casts.back()->view();
  }
  keysCast = !casts.empty();

  auto [table, offsets] = veloxHashPartition(
      cudf::table_view(columns),
      hashKeyChannels_,
      hashKeyTypes_,
      hashKeyConstants_,
      static_cast<uint32_t>(numDestinations_),
      /*localExchange=*/false,
      pool(),
      stream,
      mr);
  // The casts are freed in stream order, after the pass that read them.
  const int64_t numRows = input.num_rows();
  const auto numDestinations = static_cast<size_t>(numDestinations_);
  VELOX_CHECK_EQ(static_cast<int64_t>(table->num_rows()), numRows);
  std::vector<int64_t> bounds(offsets.begin(), offsets.end());
  if (bounds.size() == numDestinations) {
    bounds.push_back(numRows);
  }
  VELOX_CHECK_EQ(bounds.size(), numDestinations + 1);
  VELOX_CHECK_EQ(bounds.front(), 0);
  VELOX_CHECK_EQ(bounds.back(), numRows);
  return {std::move(table), std::move(bounds)};
}

void CudfPrestoOutput::startPartitionedSerializer(bool carrySmallDestinations) {
  VELOX_CHECK(!pendingInputs_.empty());
  auto serializer =
      std::make_unique<Serializer>(pendingInputs_.front()->stream());
  const auto stream = serializer->stream;
  auto mr = get_temp_mr();
  VELOX_CHECK_LE(
      pendingRows_,
      std::numeric_limits<int32_t>::max(),
      "Presto output batch exceeds the cuDF row limit");
  const auto numRows = static_cast<int32_t>(pendingRows_);
  serializer->numRows = numRows;

  // The pending rows as one table in the input layout, which holds the keys.
  // Without input columns only the row count goes on.
  cudf::table_view input;
  if (inputType_->size() == 0) {
    // The rows are counted per destination.
  } else if (pendingInputs_.size() == 1) {
    serializer->input = std::move(pendingInputs_.front());
    input = serializer->input->getTableView();
  } else {
    serializer->table = getConcatenatedTable(
        std::move(pendingInputs_), inputType_, stream, mr);
    input = serializer->table->view();
  }
  pendingInputs_.clear();
  pendingRows_ = 0;
  pendingBytes_ = 0;
  hasFreshInput_ = false;

  // Range i holds the rows [rangeBounds[i], rangeBounds[i + 1]) of the table,
  // which go to destination rangeDestinations[i].
  std::vector<int64_t> rangeBounds;
  std::vector<int32_t> rangeDestinations;
  // Whether rows of this pass may stay pending: rows of a hash pass that are
  // still in the representation the next input has. A carried cast column
  // could not be concatenated with the column it was cast from.
  bool carriable = false;
  if (constantDestination_.has_value()) {
    rangeBounds = {0, numRows};
    rangeDestinations = {static_cast<int32_t>(*constantDestination_)};
  } else if (partitioning_ == Partitioning::kRoundRobin) {
    // Equal consecutive shares need no device work. The first destination
    // advances with every split, which spreads the remainders and the rows
    // of splits smaller than the number of destinations.
    const auto numDestinations = static_cast<uint32_t>(numDestinations_);
    for (uint32_t i = 0; i < numDestinations; ++i) {
      rangeBounds.push_back(
          static_cast<int64_t>(numRows) * i / numDestinations);
      rangeDestinations.push_back(
          static_cast<int32_t>((roundRobinStart_ + i) % numDestinations));
    }
    rangeBounds.push_back(numRows);
    roundRobinStart_ = (roundRobinStart_ + 1) % numDestinations;
  } else {
    const auto start = nowNanos();
    bool keysCast = false;
    auto [table, offsets] = hashPartition(input, stream, keysCast);
    // The rows live on in the partitioned copy. Their source is freed in
    // stream order, after the pass that read it.
    serializer->input.reset();
    serializer->table = std::move(table);
    input = serializer->table->view();
    rangeBounds = std::move(offsets);
    rangeDestinations.resize(static_cast<size_t>(numDestinations_));
    std::iota(rangeDestinations.begin(), rangeDestinations.end(), 0);
    carriable = !keysCast;
    ++numPartitionPasses_;
    partitionNanos_ += nowNanos() - start;
  }

  const auto numColumns = outputType_->size();
  cudf::table_view view;
  if (numColumns > 0) {
    view = outputChannels_.empty()
        ? input
        : input.select(outputChannels_.begin(), outputChannels_.end());
  }
  layoutPages(serializer.get(), view, rangeBounds);

  // The pages follow the ranges in row order and none spans two ranges.
  const auto& bounds = serializer->bounds;
  const size_t numPages = serializer->numPages();
  const size_t numRanges = rangeDestinations.size();
  std::vector<size_t> pageRanges(numPages);
  std::vector<int64_t> rangeBytes(numRanges, 0);
  size_t range = 0;
  for (size_t p = 0; p < numPages; ++p) {
    while (rangeBounds[range + 1] <= bounds[p]) {
      ++range;
    }
    VELOX_CHECK_LE(
        bounds[p + 1],
        rangeBounds[range + 1],
        "A Presto page holds rows of two destinations");
    pageRanges[p] = range;
    rangeBytes[range] += serializer->pageSizes[p];
  }

  // Rows of the destinations that got the fewest bytes stay pending until
  // they are worth a page: the smallest destinations first, and a quarter of
  // the rows at most, so that every pass sends most of what it gathered.
  std::vector<bool> carried(numRanges, false);
  if (carrySmallDestinations && carriable) {
    std::vector<size_t> order(numRanges);
    std::iota(order.begin(), order.end(), size_t{0});
    std::sort(order.begin(), order.end(), [&](size_t left, size_t right) {
      return rangeBytes[left] < rangeBytes[right];
    });
    const int64_t maxCarriedRows = numRows / 4;
    int64_t carriedRows = 0;
    for (const auto candidate : order) {
      const int64_t rows = rangeBounds[candidate + 1] - rangeBounds[candidate];
      if (rows == 0) {
        continue;
      }
      if (rangeBytes[candidate] >= minDestinationBytes_ ||
          carriedRows + rows > maxCarriedRows) {
        break;
      }
      carried[candidate] = true;
      carriedRows += rows;
    }
    if (carriedRows > 0) {
      // One copy of the carried ranges, whatever their number. It is the
      // first pending input of the next pass, which hashes its rows again
      // and so finds the same destinations.
      std::vector<cudf::size_type> slices;
      for (size_t i = 0; i < numRanges; ++i) {
        if (carried[i]) {
          slices.push_back(static_cast<cudf::size_type>(rangeBounds[i]));
          slices.push_back(static_cast<cudf::size_type>(rangeBounds[i + 1]));
        }
      }
      const auto pieces = cudf::slice(input, slices, stream);
      auto carry = std::make_shared<CudfVector>(
          pool(),
          inputType_,
          static_cast<vector_size_t>(carriedRows),
          concatenateBounded(pieces, stream, get_output_mr()),
          stream);
      pendingRows_ = carriedRows;
      pendingBytes_ = static_cast<int64_t>(carry->estimateFlatSize());
      pendingInputs_.push_back(std::move(carry));
      numCarriedRows_ += carriedRows;
    }
  }

  serializer->pageDestinations.resize(numPages);
  for (size_t p = 0; p < numPages; ++p) {
    const auto pageRange = pageRanges[p];
    serializer->pageDestinations[p] =
        carried[pageRange] ? kCarriedPage : rangeDestinations[pageRange];
  }
  serializer->skipCarriedPages();
  serializer_ = std::move(serializer);
}

CudfPrestoOutput::Wave CudfPrestoOutput::buildWave() {
  auto& serializer = *serializer_;
  auto stream = serializer.stream;
  auto mr = get_temp_mr();

  // Each page starts where its body, after the header, is aligned for nvcomp.
  const size_t first = serializer.nextPage;
  size_t last = first;
  std::vector<size_t> pageOffsets;
  size_t total = 0;
  while (last < serializer.numPages()) {
    if (serializer.carried(last)) {
      // Not laid out; keeps 'pageOffsets' indexed by page. The first page of
      // a wave is never one of these.
      pageOffsets.push_back(0);
      ++last;
      continue;
    }
    const size_t offset =
        alignUp(total + kHeaderSize, kBodyAlignment) - kHeaderSize;
    const size_t end = offset + serializer.pageSizes[last];
    if (last != first && end > static_cast<size_t>(waveBytes_)) {
      break;
    }
    pageOffsets.push_back(offset);
    total = end;
    ++last;
  }

  Wave wave;
  wave.data = rmm::device_buffer(total, stream, mr);
  auto* base = static_cast<uint8_t*>(wave.data.data());

  // Small fields are assembled on the host, copied to the device once and
  // scattered by the batched copy together with the chars and value ranges.
  struct BlobCopy {
    size_t blobOffset;
    size_t dstOffset;
    size_t size;
  };
  std::vector<uint8_t> blob;
  std::vector<BlobCopy> blobCopies;
  std::vector<detail::CopyTask> copies;
  std::vector<detail::NullBytesTask> nullTasks;
  std::vector<detail::StringOffsetsTask> offsetTasks;
  const auto numColumns = static_cast<int32_t>(serializer.columns.size());
  blob.reserve((last - first) * (32 + 32 * numColumns));

  for (size_t p = first; p < last; ++p) {
    if (serializer.carried(p)) {
      continue;
    }
    const size_t waveOffset = pageOffsets[p - first];
    const auto begin = serializer.bounds[p];
    const auto rows =
        static_cast<int32_t>(serializer.bounds[p + 1] - serializer.bounds[p]);
    const int64_t pageSize = serializer.pageSizes[p];
    uint8_t* page = base + waveOffset;
    size_t pos = 0;

    size_t blobStart = blob.size();
    putValue<int32_t>(blob, rows);
    // The header of an uncompressed page. The codec marker and the checksum
    // stay zero unless checksumPage() sets them on the host, and a compressed
    // page gets its header from writeCompressedHeader() instead.
    putValue<int8_t>(blob, 0);
    putValue<int32_t>(blob, static_cast<int32_t>(pageSize - kHeaderSize));
    putValue<int32_t>(blob, static_cast<int32_t>(pageSize - kHeaderSize));
    putValue<int64_t>(blob, 0);
    putValue<int32_t>(blob, numColumns);
    blobCopies.push_back({blobStart, waveOffset, blob.size() - blobStart});
    pos += blob.size() - blobStart;

    for (const auto& column : serializer.columns) {
      const auto& name = column.encodingName;
      blobStart = blob.size();
      putValue<int32_t>(blob, static_cast<int32_t>(name.size()));
      blob.insert(blob.end(), name.begin(), name.end());
      putValue<int32_t>(blob, rows);
      blobCopies.push_back(
          {blobStart, waveOffset + pos, blob.size() - blobStart});
      pos += blob.size() - blobStart;

      if (column.isString()) {
        offsetTasks.push_back({column.offsets, begin, rows, page + pos});
        pos += sizeof(int32_t) * static_cast<size_t>(rows);
      }

      const int32_t nulls = column.mask != nullptr ? column.pageNulls[p] : 0;
      blobStart = blob.size();
      putValue<int8_t>(blob, nulls > 0 ? 1 : 0);
      blobCopies.push_back({blobStart, waveOffset + pos, 1});
      pos += 1;
      if (nulls > 0) {
        nullTasks.push_back(
            {column.mask, column.firstBit + begin, rows, page + pos});
        pos += (rows + 7) / 8;
      }

      if (column.isString()) {
        const int64_t bytes = column.charsBounds[p + 1] - column.charsBounds[p];
        blobStart = blob.size();
        putValue<int32_t>(blob, static_cast<int32_t>(bytes));
        blobCopies.push_back({blobStart, waveOffset + pos, sizeof(int32_t)});
        pos += sizeof(int32_t);
        if (bytes > 0) {
          copies.push_back(
              {reinterpret_cast<const uint8_t*>(column.chars) +
                   column.charsBounds[p],
               page + pos,
               static_cast<size_t>(bytes)});
        }
        pos += bytes;
      } else {
        const int64_t bytes = static_cast<int64_t>(rows - nulls) * column.width;
        if (bytes > 0) {
          const uint8_t* src = column.compacted
              ? column.values + column.validBefore[p] * column.width
              : column.values + begin * column.width;
          copies.push_back({src, page + pos, static_cast<size_t>(bytes)});
        }
        pos += bytes;
      }
    }
    VELOX_CHECK_EQ(pos, static_cast<size_t>(pageSize));
    wave.pages.push_back({waveOffset, static_cast<size_t>(pageSize), rows});
    wave.pages.back().destination = serializer.destination(p);
  }

  rmm::device_buffer deviceBlob(blob.size(), stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(
      deviceBlob.data(),
      blob.data(),
      blob.size(),
      cudaMemcpyHostToDevice,
      stream.get()));
  for (const auto& blobCopy : blobCopies) {
    copies.push_back(
        {static_cast<const uint8_t*>(deviceBlob.data()) + blobCopy.blobOffset,
         base + blobCopy.dstOffset,
         blobCopy.size});
  }
  detail::batchedDeviceCopy(copies, stream, mr);
  detail::fillPrestoNullBytes(nullTasks, stream, mr);
  VELOX_USER_CHECK(
      detail::fillPrestoStringOffsets(offsetTasks, stream, mr),
      "The strings of one page exceed what Presto's int32 offsets hold");
  // The pageable blob was staged by cudaMemcpyAsync before it returned, and
  // 'deviceBlob' is freed in stream order after the batched copy.

  if (lz4_) {
    compressWave(wave);
  }
  serializer.nextPage = last;
  serializer.skipCarriedPages();
  return wave;
}

void CudfPrestoOutput::compressWave(Wave& wave) {
  auto stream = serializer_->stream;
  auto mr = get_temp_mr();
  auto* base = static_cast<uint8_t*>(wave.data.data());

  // The pages whose body fits an nvcomp chunk.
  std::vector<size_t> candidates;
  size_t maxBody = 0;
  size_t totalBody = 0;
  for (size_t i = 0; i < wave.pages.size(); ++i) {
    const size_t body = wave.pages[i].size - kHeaderSize;
    if (body > nvcompLZ4CompressionMaxAllowedChunkSize) {
      compressionSkippedBytes_ += body;
      continue;
    }
    candidates.push_back(i);
    maxBody = std::max(maxBody, body);
    totalBody += body;
  }
  if (candidates.empty()) {
    return;
  }
  const size_t numChunks = candidates.size();

  const auto options = nvcompBatchedLZ4CompressDefaultOpts;
  nvcompAlignmentRequirements_t alignments{};
  checkNvcomp(
      nvcompBatchedLZ4CompressGetRequiredAlignments(options, &alignments),
      "alignment query");
  VELOX_CHECK(
      alignments.input <= kBodyAlignment &&
          alignments.output <= kBodyAlignment &&
          alignments.temp <= kBodyAlignment,
      "nvcomp LZ4 needs buffers aligned to {}, {} and {} bytes",
      alignments.input,
      alignments.output,
      alignments.temp);
  size_t maxCompressed = 0;
  checkNvcomp(
      nvcompBatchedLZ4CompressGetMaxOutputChunkSize(
          maxBody, options, &maxCompressed),
      "output size query");
  size_t workspaceBytes = 0;
  checkNvcomp(
      nvcompBatchedLZ4CompressGetTempSize(
          numChunks,
          maxBody,
          options,
          &workspaceBytes,
          totalBody,
          stream.get()),
      "workspace size query");

  wave.stride = alignUp(maxCompressed, kBodyAlignment);
  wave.compressed = rmm::device_buffer(wave.stride * numChunks, stream, mr);
  wave.workspace = rmm::device_buffer(workspaceBytes, stream, mr);
  wave.results = rmm::device_buffer(
      numChunks * (sizeof(size_t) + sizeof(nvcompStatus_t)), stream, mr);
  auto* compressed = static_cast<uint8_t*>(wave.compressed.data());

  // nvcomp reads the chunk arguments from the device: the input pointers, the
  // input sizes and the output pointers, one array each.
  static_assert(sizeof(void*) == sizeof(size_t));
  std::vector<size_t> arguments(3 * numChunks);
  for (size_t k = 0; k < numChunks; ++k) {
    const auto& page = wave.pages[candidates[k]];
    arguments[k] = reinterpret_cast<size_t>(base + page.offset + kHeaderSize);
    arguments[numChunks + k] = page.size - kHeaderSize;
    arguments[2 * numChunks + k] =
        reinterpret_cast<size_t>(compressed + k * wave.stride);
  }
  rmm::device_buffer deviceArguments(
      arguments.size() * sizeof(size_t), stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(
      deviceArguments.data(),
      arguments.data(),
      arguments.size() * sizeof(size_t),
      cudaMemcpyHostToDevice,
      stream.get()));
  auto* deviceArgs = static_cast<uint8_t*>(deviceArguments.data());
  const auto* inputPtrs = reinterpret_cast<const void* const*>(deviceArgs);
  const auto* inputSizes =
      reinterpret_cast<const size_t*>(deviceArgs + numChunks * sizeof(size_t));
  auto* outputPtrs = reinterpret_cast<void* const*>(
      deviceArgs + 2 * numChunks * sizeof(size_t));
  auto* sizes = static_cast<size_t*>(wave.results.data());
  auto* statuses = reinterpret_cast<nvcompStatus_t*>(sizes + numChunks);
  checkNvcomp(
      nvcompBatchedLZ4CompressAsync(
          inputPtrs,
          inputSizes,
          maxBody,
          numChunks,
          wave.workspace.data(),
          workspaceBytes,
          outputPtrs,
          sizes,
          options,
          statuses,
          stream.get()),
      "launch");
  // The pageable 'arguments' were staged by cudaMemcpyAsync before it
  // returned, and 'deviceArguments' is freed in stream order after the launch.
  wave.candidates = std::move(candidates);
}

void CudfPrestoOutput::finishWave(Wave& wave) {
  auto stream = serializer_->stream;
  const size_t numChunks = wave.candidates.size();
  std::vector<size_t> sizes(numChunks);
  std::vector<nvcompStatus_t> statuses(numChunks);
  if (numChunks > 0) {
    const auto* results = static_cast<const uint8_t*>(wave.results.data());
    CUDF_CUDA_TRY(cudaMemcpyAsync(
        sizes.data(),
        results,
        numChunks * sizeof(size_t),
        cudaMemcpyDeviceToHost,
        stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(
        statuses.data(),
        results + numChunks * sizeof(size_t),
        numChunks * sizeof(nvcompStatus_t),
        cudaMemcpyDeviceToHost,
        stream.get()));
  }
  // The layout and the compression of the wave are complete after this, so
  // the copy stream may read the pages.
  CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));

  for (size_t k = 0; k < numChunks; ++k) {
    auto& page = wave.pages[wave.candidates[k]];
    const size_t body = page.size - kHeaderSize;
    compressionInputBytes_ += body;
    // Strictly below the ratio: the Presto deserializer rejects a
    // checksummed page whose compressed body is not smaller.
    if (statuses[k] == nvcompSuccess &&
        static_cast<double>(sizes[k]) <
            minCompressionRatio_ * static_cast<double>(body)) {
      page.compressed = true;
      page.compressedOffset = k * wave.stride;
      page.compressedSize = sizes[k];
      compressedBytes_ += sizes[k];
    } else {
      compressedBytes_ += body;
    }
  }
  wave.workspace = rmm::device_buffer();
  wave.results = rmm::device_buffer();
  wave.candidates.clear();
}

cuda::stream_ref CudfPrestoOutput::copyStream() {
  if (!copyStream_.has_value()) {
    copyStream_.emplace(rmm::cuda_stream::flags::non_blocking);
  }
  return *copyStream_;
}

void CudfPrestoOutput::copyPagesToHost() {
  auto& wave = *wave_;
  const auto stream = copyStream();
  const auto* base = static_cast<const uint8_t*>(wave.data.data());
  const auto* compressed = static_cast<const uint8_t*>(wave.compressed.data());
  std::vector<HostPage> batch;
  int64_t batchBytes = 0;
  try {
    while (wave.next < wave.pages.size() &&
           (batch.empty() ||
            batchBytes + static_cast<int64_t>(wave.pages[wave.next].size) <=
                hostBatchBytes_)) {
      const auto& range = wave.pages[wave.next];
      // On the wire: the header and the compressed body when compressed.
      const size_t size = range.compressed
          ? static_cast<size_t>(kHeaderSize) + range.compressedSize
          : range.size;
      HostPage page{
          nullptr,
          size,
          range.numRows,
          static_cast<int32_t>(range.size) - kHeaderSize,
          range.compressed,
          range.destination};
      // Allocated in stream order: a block recycled from another stream is
      // free of that stream's work before the copy writes it.
      page.data = pinnedMr_.allocate(stream, page.size, kPinnedAlignment);
      batch.push_back(page);
      batchBytes += range.size;
      if (range.compressed) {
        // The compressed body; the header is written on the host once the
        // copy is done.
        CUDF_CUDA_TRY(cudaMemcpyAsync(
            static_cast<uint8_t*>(page.data) + kHeaderSize,
            compressed + range.compressedOffset,
            range.compressedSize,
            cudaMemcpyDeviceToHost,
            stream.get()));
      } else {
        CUDF_CUDA_TRY(cudaMemcpyAsync(
            page.data,
            base + range.offset,
            range.size,
            cudaMemcpyDeviceToHost,
            stream.get()));
      }
      ++wave.next;
    }
    CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
  } catch (...) {
    cudaStreamSynchronize(stream.get());
    for (auto& page : batch) {
      releaseHostPage(page);
    }
    throw;
  }
  for (auto& page : batch) {
    if (page.compressed) {
      writeCompressedHeader(page);
    }
    if (checksumListener_ != nullptr) {
      checksumPage(page);
    }
    ready_.push_back(page);
  }
}

// static
void CudfPrestoOutput::writeCompressedHeader(const HostPage& page) {
  auto* bytes = static_cast<uint8_t*>(page.data);
  const int32_t compressedSize = static_cast<int32_t>(page.size) - kHeaderSize;
  const int64_t checksum = 0;
  std::memcpy(bytes, &page.numRows, sizeof(int32_t));
  bytes[kCodecMarkerOffset] = kCompressedBitMask;
  std::memcpy(
      bytes + kUncompressedSizeOffset, &page.uncompressedSize, sizeof(int32_t));
  std::memcpy(bytes + kCompressedSizeOffset, &compressedSize, sizeof(int32_t));
  std::memcpy(bytes + kChecksumOffset, &checksum, sizeof(int64_t));
}

void CudfPrestoOutput::checksumPage(HostPage& page) {
  // The CRC32 that exec::PartitionedOutput computes through the listener:
  // over the bytes after the header, compressed when the page is, then the
  // codec marker, the row count and the uncompressed size.
  auto* bytes = static_cast<char*>(page.data);
  const auto dataSize = static_cast<int32_t>(page.size) - kHeaderSize;
  const auto codecMarker = static_cast<int8_t>(
      kCheckSumBitMask | (page.compressed ? kCompressedBitMask : 0));
  checksumListener_->reset();
  checksumListener_->onWrite(bytes + kHeaderSize, dataSize);
  const int64_t checksum = serializer::presto::detail::computeChecksum(
      checksumListener_, codecMarker, page.numRows, page.uncompressedSize);
  bytes[kCodecMarkerOffset] = codecMarker;
  std::memcpy(bytes + kChecksumOffset, &checksum, sizeof(checksum));
}

bool CudfPrestoOutput::enqueueReadyPages(
    exec::DefaultOutputBufferManager& bufferManager) {
  while (!ready_.empty()) {
    HostPage page = ready_.front();
    ready_.pop_front();
    auto* release = new PageRelease{page.size, pinnedMr_, operatorCtx_->task()};
    auto iobuf = folly::IOBuf::takeOwnership(
        page.data, page.size, page.size, releasePage, release);
    auto serialized = std::make_unique<exec::PrestoSerializedPage>(
        std::move(iobuf), nullptr, page.numRows);
    // Once a page blocked, the pages already copied to the host for the
    // other destinations are handed over without waiting, as
    // exec::PartitionedOutput flushes its other destinations when one blocks:
    // their consumers need not wait for the consumer that is behind.
    const bool wasBlocked =
        blockingReason_ != exec::BlockingReason::kNotBlocked;
    const bool blocked = bufferManager.enqueue(
        taskId(),
        page.destination,
        std::move(serialized),
        wasBlocked ? nullptr : &future_);
    {
      auto lockedStats = stats_.wlock();
      lockedStats->addOutputVector(page.size, page.numRows);
    }
    if (blocked) {
      blockingReason_ = exec::BlockingReason::kWaitForConsumer;
      if (numDestinations_ == 1) {
        return true;
      }
    }
  }
  return blockingReason_ != exec::BlockingReason::kNotBlocked;
}

void CudfPrestoOutput::drain() {
  auto bufferManager = bufferManager_.lock();
  VELOX_CHECK_NOT_NULL(
      bufferManager, "DefaultOutputBufferManager was already destructed");
  while (blockingReason_ == exec::BlockingReason::kNotBlocked) {
    if (!ready_.empty()) {
      if (enqueueReadyPages(*bufferManager)) {
        return;
      }
      continue;
    }
    if (wave_.has_value()) {
      if (wave_->next < wave_->pages.size()) {
        const auto start = nowNanos();
        copyPagesToHost();
        copyNanos_ += nowNanos() - start;
        continue;
      }
      // Every copy of the wave has completed: the device buffers can go.
      wave_.reset();
      continue;
    }
    if (nextWave_.has_value()) {
      // Wait for the wave in flight, make it current, and put the next one in
      // flight so that the device works while the current one is copied out
      // and enqueued.
      auto start = nowNanos();
      finishWave(*nextWave_);
      (lz4_ ? compressionNanos_ : layoutNanos_) += nowNanos() - start;
      wave_.emplace(std::move(*nextWave_));
      nextWave_.reset();
      if (serializer_ != nullptr && !serializer_->done()) {
        start = nowNanos();
        nextWave_.emplace(buildWave());
        layoutNanos_ += nowNanos() - start;
      }
      continue;
    }
    if (serializer_ != nullptr) {
      if (!serializer_->done()) {
        const auto start = nowNanos();
        nextWave_.emplace(buildWave());
        layoutNanos_ += nowNanos() - start;
        continue;
      }
      serializer_.reset();
      continue;
    }
    // Fill a page before serializing, unless the output is flushed eagerly or
    // complete.
    if (!pendingInputs_.empty() && numDestinations_ == 1 &&
        (noMoreInput_ || eagerFlush_ || pendingBytes_ >= pageBytes_ ||
         pendingRows_ >= kMaxPageRows)) {
      const auto start = nowNanos();
      startSerializer();
      layoutNanos_ += nowNanos() - start;
      continue;
    }
    if (!pendingInputs_.empty() && numDestinations_ > 1) {
      // Gather about a page per destination before a partition pass, unless
      // the output is flushed eagerly or complete. While the device is low on
      // memory a quarter of that is sent, which releases it early without a
      // pass per small input batch. Only a pass that fills its batch carries
      // small destinations over, and it needs input that no pass has seen:
      // after the others nothing stays pending.
      const bool flushAll = noMoreInput_ || eagerFlush_;
      const bool full = hasFreshInput_ &&
          (pendingBytes_ >= partitionBatchBytes_ ||
           pendingRows_ >= partitionBatchRows_);
      const bool pressure = !flushAll &&
          pendingBytes_ >= partitionPressureBytes_ && flushFreeFraction_ > 0 &&
          deviceMemoryLow(flushFreeFraction_);
      if (flushAll || full || pressure) {
        if (pressure) {
          ++numPressureFlushes_;
        }
        const auto start = nowNanos();
        const auto partitionNanos = partitionNanos_;
        startPartitionedSerializer(!flushAll && !pressure);
        layoutNanos_ +=
            nowNanos() - start - (partitionNanos_ - partitionNanos);
        continue;
      }
    }
    break;
  }

  if (blockingReason_ == exec::BlockingReason::kNotBlocked && noMoreInput_ &&
      pendingInputs_.empty() && serializer_ == nullptr && !wave_.has_value() &&
      !nextWave_.has_value() && ready_.empty() && !finished_) {
    bufferManager->noMoreData(taskId());
    finished_ = true;
  }
}

void CudfPrestoOutput::releaseDeviceState() {
  // Pending layout, compression and device-to-host copies must finish before
  // their buffers go away. The waves were built on the serializer's stream.
  if (serializer_ != nullptr) {
    cudaStreamSynchronize(serializer_->stream.get());
  }
  if (copyStream_.has_value()) {
    cudaStreamSynchronize(copyStream_->value());
  }
  wave_.reset();
  nextWave_.reset();
  serializer_.reset();
  pendingInputs_.clear();
}

void CudfPrestoOutput::releaseHostPage(HostPage& page) {
  if (page.data != nullptr) {
    pinnedMr_.deallocate_sync(page.data, page.size, kPinnedAlignment);
    page.data = nullptr;
  }
}

void CudfPrestoOutput::doClose() {
  Operator::close();
  {
    auto lockedStats = stats_.wlock();
    lockedStats->addRuntimeStat(
        exec::Operator::kShuffleSerdeKind,
        RuntimeCounter(static_cast<int64_t>(VectorSerde::Kind::kPresto)));
    lockedStats->addRuntimeStat(
        exec::Operator::kShuffleCompressionKind,
        RuntimeCounter(
            static_cast<int64_t>(
                lz4_ ? common::CompressionKind::CompressionKind_LZ4
                     : common::CompressionKind::CompressionKind_NONE)));
    lockedStats->addRuntimeStat(
        "pageLayoutNanos",
        RuntimeCounter(layoutNanos_, RuntimeCounter::Unit::kNanos));
    lockedStats->addRuntimeStat(
        "deviceToHostNanos",
        RuntimeCounter(copyNanos_, RuntimeCounter::Unit::kNanos));
    if (numDestinations_ > 1) {
      // Hash partition passes and their time, which pageLayoutNanos leaves
      // out; rows that waited for a later pass; passes started by low device
      // memory.
      lockedStats->addRuntimeStat(
          "partitionPasses", RuntimeCounter(numPartitionPasses_));
      lockedStats->addRuntimeStat(
          "partitionNanos",
          RuntimeCounter(partitionNanos_, RuntimeCounter::Unit::kNanos));
      if (numCarriedRows_ != 0) {
        lockedStats->addRuntimeStat(
            "partitionCarriedRows", RuntimeCounter(numCarriedRows_));
      }
      if (numPressureFlushes_ != 0) {
        lockedStats->addRuntimeStat(
            "partitionPressureFlushes", RuntimeCounter(numPressureFlushes_));
      }
    }
    if (lz4_) {
      // Time waited for the device to finish the waves, and the counters of
      // the Presto serializer: bytes given to LZ4, the bytes they went out
      // as, and bytes sent uncompressed without trying.
      lockedStats->addRuntimeStat(
          "pageCompressionNanos",
          RuntimeCounter(compressionNanos_, RuntimeCounter::Unit::kNanos));
      if (compressionInputBytes_ != 0) {
        lockedStats->addRuntimeStat(
            IterativeVectorSerializer::kCompressionInputBytes,
            RuntimeCounter(
                compressionInputBytes_, RuntimeCounter::Unit::kBytes));
      }
      if (compressedBytes_ != 0) {
        lockedStats->addRuntimeStat(
            IterativeVectorSerializer::kCompressedBytes,
            RuntimeCounter(compressedBytes_, RuntimeCounter::Unit::kBytes));
      }
      if (compressionSkippedBytes_ != 0) {
        lockedStats->addRuntimeStat(
            IterativeVectorSerializer::kCompressionSkippedBytes,
            RuntimeCounter(
                compressionSkippedBytes_, RuntimeCounter::Unit::kBytes));
      }
    }
  }
  releaseDeviceState();
  for (auto& page : ready_) {
    releaseHostPage(page);
  }
  ready_.clear();
}

} // namespace facebook::velox::cudf_velox
