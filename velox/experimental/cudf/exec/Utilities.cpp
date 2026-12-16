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
#include "velox/experimental/cudf/exec/Utilities.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"

#include "velox/common/testutil/TestValue.h"

#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/detail/utilities/stream_pool.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda_runtime_api.h>

#include <folly/ScopeGuard.h>
#include <glog/logging.h>

#include <algorithm>
#include <limits>
#include <vector>

namespace facebook::velox::cudf_velox {
namespace {

int getNumCudaDevices() {
  int numDevices{};
  CUDF_CUDA_TRY(cudaGetDeviceCount(&numDevices));
  return numDevices;
}

int getCurrentCudaDevice() {
  int device{};
  CUDF_CUDA_TRY(cudaGetDevice(&device));
  return device;
}

CudaEvent& eventForThread() {
  // Intentionally leak per-thread, per-device events to avoid CUDA calls from
  // thread-local destructors after CUDA context teardown.
  thread_local static std::vector<CudaEvent*> events(getNumCudaDevices());
  auto const device = getCurrentCudaDevice();
  VELOX_CHECK_GE(device, 0);
  auto const deviceIndex = static_cast<size_t>(device);
  VELOX_CHECK_LT(deviceIndex, events.size());

  if (events[deviceIndex] == nullptr) {
    events[deviceIndex] = new CudaEvent(cudaEventDisableTiming);
  }
  return *events[deviceIndex];
}

vector_size_t checkedVectorSize(size_t rowCount) {
  VELOX_CHECK_LE(
      rowCount,
      static_cast<size_t>(std::numeric_limits<vector_size_t>::max()),
      "cuDF vector row count exceeds Velox vector size limit");
  return static_cast<vector_size_t>(rowCount);
}
} // namespace

namespace {
// The largest row count a cuDF column with an offsets child can be gathered
// to: libcudf sizes the offsets column as rows + 1 in cudf::size_type.
constexpr size_t kMaxGatherRows =
    static_cast<size_t>(std::numeric_limits<cudf::size_type>::max()) - 1;
} // namespace

size_t maxBatchRows() {
  const auto& cudfConfig = CudfConfig::getInstance();
  if (cudfConfig.batchSizeMaxThreshold) {
    VELOX_CHECK_GT(
        cudfConfig.batchSizeMaxThreshold.value(),
        0,
        "cuDF max batch size must be positive");
    return std::min(
        static_cast<size_t>(cudfConfig.batchSizeMaxThreshold.value()),
        kMaxGatherRows);
  }
  return kMaxGatherRows;
}

size_t joinMaxPairsPerBatch() {
  const auto& cudfConfig = CudfConfig::getInstance();
  VELOX_CHECK_GT(
      cudfConfig.joinMaxPairsPerBatch,
      0,
      "cuDF join pairs budget per batch must be positive");
  return std::min(
      static_cast<size_t>(cudfConfig.joinMaxPairsPerBatch), kMaxGatherRows);
}

size_t joinOutputBatchBytes() {
  const auto& cudfConfig = CudfConfig::getInstance();
  VELOX_CHECK_GT(
      cudfConfig.joinOutputBatchBytes,
      0,
      "cuDF join output batch bytes must be positive");
  return static_cast<size_t>(cudfConfig.joinOutputBatchBytes);
}

namespace {
int64_t estimateColumnRowBytes(
    const cudf::column_view& column,
    cuda::stream_ref stream) {
  // Average over the rows present; an empty column is estimated by type.
  const auto numRows = std::max<int64_t>(column.size(), 1);
  const auto type = column.type();
  if (cudf::is_fixed_width(type)) {
    return static_cast<int64_t>(cudf::size_of(type));
  }
  constexpr int64_t kOffsetBytes = sizeof(cudf::size_type);
  constexpr int64_t kMinVariableRowBytes = 8;
  switch (type.id()) {
    case cudf::type_id::STRING: {
      const int64_t chars = column.size() == 0
          ? 0
          : cudf::strings_column_view(column).chars_size(stream);
      return std::max(kMinVariableRowBytes, kOffsetBytes + chars / numRows);
    }
    case cudf::type_id::LIST: {
      // The unsliced child over-estimates a sliced column's lists, which only
      // makes the batches smaller.
      auto child = cudf::lists_column_view(column).child();
      const int64_t childRows = child.size();
      const int64_t childBytes = childRows == 0
          ? 0
          : (childRows * estimateColumnRowBytes(child, stream)) / numRows;
      return kOffsetBytes + childBytes;
    }
    case cudf::type_id::STRUCT: {
      int64_t bytes = 1;
      for (cudf::size_type i = 0; i < column.num_children(); ++i) {
        bytes += estimateColumnRowBytes(column.child(i), stream);
      }
      return bytes;
    }
    default:
      return kMinVariableRowBytes;
  }
}
} // namespace

int64_t estimateRowBytes(
    const cudf::table_view& table,
    cuda::stream_ref stream) {
  int64_t bytes = 1;
  for (cudf::size_type i = 0; i < table.num_columns(); ++i) {
    bytes += estimateColumnRowBytes(table.column(i), stream);
  }
  return bytes;
}

namespace {

// Patch 140: the most inputs one cudf::concatenate call gets. cuDF 26.12
// before 3b8bc1a copies the characters of a strings column with a kernel that
// takes their total as a 32-bit value whenever the inputs average under
// 1'572'864 bytes, so thousands of small batches totalling 2 GiB or more came
// out with the right offsets and the wrong characters. 1'024 inputs cannot
// reach 2^31 bytes on that path.
constexpr size_t kMaxConcatenateInputs = 1'024;

} // namespace

namespace {

// True when 'column' is, or contains, a strings column.
bool holdsStrings(const cudf::column_view& column) {
  if (column.type().id() == cudf::type_id::STRING) {
    return true;
  }
  for (cudf::size_type i = 0; i < column.num_children(); ++i) {
    if (holdsStrings(column.child(i))) {
      return true;
    }
  }
  return false;
}

} // namespace

std::unique_ptr<cudf::table> concatenateBounded(
    const std::vector<cudf::table_view>& views,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  // Only strings are copied by the kernel in question; everything else keeps
  // the single call and its single copy.
  if (views.size() <= kMaxConcatenateInputs ||
      std::ranges::none_of(views.front(), holdsStrings)) {
    return cudf::concatenate(views, stream, mr);
  }
  // Two levels: groups of at most kMaxConcatenateInputs inputs, then the
  // groups. A group of small inputs is far below 2 GiB, and the second level
  // has few inputs.
  std::vector<std::unique_ptr<cudf::table>> groups;
  std::vector<cudf::table_view> groupViews;
  groups.reserve(views.size() / kMaxConcatenateInputs + 1);
  groupViews.reserve(views.size() / kMaxConcatenateInputs + 1);
  for (size_t begin = 0; begin < views.size();
       begin += kMaxConcatenateInputs) {
    const auto end = std::min(views.size(), begin + kMaxConcatenateInputs);
    const std::vector<cudf::table_view> group(
        views.begin() + begin, views.begin() + end);
    groups.push_back(cudf::concatenate(group, stream, get_temp_mr()));
    groupViews.push_back(groups.back()->view());
  }
  return concatenateBounded(groupViews, stream, mr);
}

std::unique_ptr<cudf::table> concatenateTables(
    std::vector<std::unique_ptr<cudf::table>> tables,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  // Check for empty vector
  VELOX_CHECK_GT(tables.size(), 0);

  if (tables.size() == 1) {
    return std::move(tables[0]);
  }
  std::vector<cudf::table_view> tableViews;
  tableViews.reserve(tables.size());
  std::transform(
      tables.begin(),
      tables.end(),
      std::back_inserter(tableViews),
      [&](const auto& tbl) { return tbl->view(); });
  return concatenateBounded(tableViews, stream, mr);
}

std::vector<std::unique_ptr<cudf::table>> concatenateTablesBatched(
    std::vector<std::unique_ptr<cudf::table>> tables,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  VELOX_CHECK_GT(tables.size(), 0);

  std::vector<std::unique_ptr<cudf::table>> outputTables;
  if (tables.size() == 1) {
    outputTables.push_back(std::move(tables[0]));
    return outputTables;
  }

  // Group consecutive tables into batches of at most maxRows rows. A batch
  // always holds at least one table, so a single oversized table is emitted
  // as-is rather than split.
  auto const maxRows = maxBatchRows();
  size_t start = 0;
  while (start < tables.size()) {
    size_t end = start;
    size_t runningRows = 0;
    std::vector<cudf::table_view> tableViews;
    while (end < tables.size()) {
      VELOX_CHECK_NOT_NULL(tables[end]);
      auto const numRows = static_cast<size_t>(tables[end]->num_rows());
      if (runningRows > 0 && runningRows + numRows > maxRows) {
        break;
      }
      runningRows += numRows;
      tableViews.push_back(tables[end]->view());
      ++end;
    }
    if (tableViews.size() == 1) {
      outputTables.push_back(std::move(tables[start]));
    } else {
      outputTables.push_back(concatenateBounded(tableViews, stream, mr));
      // Release this batch's inputs before concatenating the next one so the
      // peak footprint is the inputs plus one output batch.
      for (size_t i = start; i < end; ++i) {
        tables[i].reset();
      }
    }
    start = end;
  }
  return outputTables;
}

namespace {

std::unique_ptr<cudf::table> makeEmptyTable(
    const TypePtr& type,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  std::vector<std::unique_ptr<cudf::column>> emptyColumns;
  emptyColumns.reserve(type->size());
  for (size_t i = 0; i < type->size(); ++i) {
    emptyColumns.push_back(makeAllNullColumn(type->childAt(i), 0, stream, mr));
  }
  return std::make_unique<cudf::table>(std::move(emptyColumns));
}

} // namespace

std::unique_ptr<cudf::table> getConcatenatedTable(
    std::vector<CudfVectorPtr> tables,
    const TypePtr& tableType,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  // Check for empty vector
  if (tables.size() == 0) {
    return makeEmptyTable(tableType, stream, mr);
  }

  auto inputStreams = std::vector<cuda::stream_ref>();
  auto tableViews = std::vector<cudf::table_view>();

  inputStreams.reserve(tables.size());
  tableViews.reserve(tables.size());

  for (const auto& table : tables) {
    VELOX_CHECK_NOT_NULL(table);
    tableViews.push_back(table->getTableView());
    inputStreams.push_back(table->stream());
  }

  cudf::detail::join_streams(inputStreams, stream);

  // Patch 94: bind the inputs' deallocation to 'stream' before the copy is
  // enqueued (host-only; 'stream' already waits on every input stream), so
  // that a concatenate that throws cannot leave the inputs to be freed on
  // their producer streams under its queued kernels; the inputs that could
  // not be rebound are ordered by the guard's event wait, on unwind too.
  const bool allRebound = rebindCudfVectorDeallocationsToStream(tables, stream);
  auto orderUnbound = folly::makeGuard([&]() noexcept {
    if (!allRebound) {
      orderStreamsAfterStreamNoThrow(inputStreams, stream);
    }
  });

  // Even for a single input table we must concatenate (copy) rather than
  // release in-place: the output is owned by `stream` but the input buffer was
  // allocated on a different stream, so releasing it would bind deallocation to
  // the wrong stream.
  auto output = concatenateBounded(tableViews, stream, mr);

  // Input tables are deallocated here when 'tables' goes out of scope.
  return output;
}

std::vector<std::unique_ptr<cudf::table>> getConcatenatedTableBatched(
    std::vector<CudfVectorPtr> tables,
    const TypePtr& tableType,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  std::vector<std::unique_ptr<cudf::table>> concatTables;
  // Check for empty vector
  if (tables.size() == 0) {
    concatTables.push_back(makeEmptyTable(tableType, stream, mr));
    return concatTables;
  }

  std::vector<std::unique_ptr<cudf::table>> outputTables;
  auto const maxRows = maxBatchRows();
  size_t start = 0;
  while (start < tables.size()) {
    size_t end = start;
    size_t runningRows = 0;
    std::vector<cudf::table_view> tableViews;
    tableViews.reserve(tables.size() - start);
    while (end < tables.size()) {
      VELOX_CHECK_NOT_NULL(tables[end]);
      auto const tableView = tables[end]->getTableView();
      auto const numRows = static_cast<size_t>(tableView.num_rows());
      if (runningRows > 0 && runningRows + numRows > maxRows) {
        break;
      }
      runningRows += numRows;
      tableViews.push_back(tableView);
      ++end;
    }

    std::vector<CudfVectorPtr> batch;
    std::vector<cuda::stream_ref> inputStreams;
    batch.reserve(end - start);
    inputStreams.reserve(end - start);
    for (size_t i = start; i < end; ++i) {
      batch.push_back(std::move(tables[i]));
      inputStreams.push_back(batch.back()->stream());
    }

    cudf::detail::join_streams(inputStreams, stream);
    // Patch 94: rebind before the copy, as in getConcatenatedTable(), so that
    // the inputs' frees follow it also when it throws; the guard orders the
    // inputs that could not be rebound before 'batch' releases them.
    const bool allRebound =
        rebindCudfVectorDeallocationsToStream(batch, stream);
    {
      auto orderUnbound = folly::makeGuard([&]() noexcept {
        if (!allRebound) {
          orderStreamsAfterStreamNoThrow(inputStreams, stream);
        }
      });
      outputTables.push_back(concatenateBounded(tableViews, stream, mr));
    }

    // Release this group's inputs. Each completed output replaces its source
    // inputs, so peak memory is approximately the original input footprint
    // plus the largest output batch instead of the full input and output
    // footprints.
    batch.clear();

    size_t retainedInputBatches =
        std::count_if(tables.begin(), tables.end(), [](const auto& table) {
          return table != nullptr;
        });
    common::testutil::TestValue::adjust(
        "facebook::velox::cudf_velox::getConcatenatedTableBatched::retainedInputBatchesAfterBatchRelease",
        &retainedInputBatches);
    start = end;
  }
  return outputTables;
}

std::vector<CudfVectorPtr> getConcatenatedCudfVectorsBatched(
    memory::MemoryPool* pool,
    std::vector<CudfVectorPtr>&& vectors,
    const TypePtr& tableType,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  VELOX_CHECK_NOT_NULL(pool);

  std::vector<CudfVectorPtr> outputVectors;
  if (tableType->size() > 0) {
    auto tables =
        getConcatenatedTableBatched(std::move(vectors), tableType, stream, mr);
    outputVectors.reserve(tables.size());
    for (auto& table : tables) {
      VELOX_CHECK_NOT_NULL(table);
      const auto rowCount =
          checkedVectorSize(static_cast<size_t>(table->num_rows()));
      outputVectors.push_back(
          std::make_shared<CudfVector>(
              pool, tableType, rowCount, std::move(table), stream));
    }
    return outputVectors;
  }

  size_t remainingRows = 0;
  for (const auto& vector : vectors) {
    VELOX_CHECK_NOT_NULL(vector);
    VELOX_CHECK_EQ(vector->getTableView().num_columns(), 0);
    const auto rowCount = static_cast<size_t>(vector->size());
    VELOX_CHECK_LE(
        rowCount,
        std::numeric_limits<size_t>::max() - remainingRows,
        "zero-column cuDF vector row count overflow");
    remainingRows += rowCount;
  }

  const auto maxRows = maxBatchRows();
  do {
    const auto chunkRows = std::min(remainingRows, maxRows);
    outputVectors.push_back(
        std::make_shared<CudfVector>(
            pool,
            tableType,
            checkedVectorSize(chunkRows),
            makeEmptyTable(tableType, stream, mr),
            stream));
    remainingRows -= chunkRows;
  } while (remainingRows > 0);

  return outputVectors;
}

void streamsWaitForStream(
    CudaEvent& event,
    std::span<const cuda::stream_ref> streams,
    cuda::stream_ref stream) {
  event.recordFrom(stream);
  for (const auto& strm : streams) {
    event.waitOn(strm);
  }
}

CudaEvent::CudaEvent(unsigned int flags) {
  cudaEvent_t ev{};
  CUDF_CUDA_TRY(cudaEventCreateWithFlags(&ev, flags));
  event_ = ev;
}

CudaEvent::~CudaEvent() {
  if (event_ != nullptr) {
    cudaEventDestroy(event_);
    event_ = nullptr;
  }
}

CudaEvent::CudaEvent(CudaEvent&& other) noexcept : event_(other.event_) {
  other.event_ = nullptr;
}

const CudaEvent& CudaEvent::recordFrom(cuda::stream_ref stream) const {
  CUDF_CUDA_TRY(cudaEventRecord(event_, stream.get()));
  return *this;
}

const CudaEvent& CudaEvent::waitOn(cuda::stream_ref stream) const {
  CUDF_CUDA_TRY(cudaStreamWaitEvent(stream.get(), event_, 0));
  return *this;
}

const CudaEvent& CudaEvent::synchronize() const {
  CUDF_CUDA_TRY(cudaEventSynchronize(event_));
  return *this;
}

std::string getBaseFunctionName(const std::string& fullName) {
  auto pos = fullName.rfind('.');
  return pos == std::string::npos ? fullName : fullName.substr(pos + 1);
}

std::string stripFunctionPrefix(
    const std::string& name,
    const std::string& prefix) {
  auto base = getBaseFunctionName(name);
  if (!prefix.empty() && base.find(prefix) == 0) {
    return base.substr(prefix.size());
  }
  return base;
}

void orderCudfVectorDeallocationsAfterStream(
    std::span<const CudfVectorPtr> vectors,
    std::span<const cuda::stream_ref> inputStreams,
    cuda::stream_ref stream) {
  // Patch 94: in two halves, so that a consumer whose work may throw rebinds
  // before it and orders the rest from a scope guard.
  if (!rebindCudfVectorDeallocationsToStream(vectors, stream)) {
    streamsWaitForStream(eventForThread(), inputStreams, stream);
  }
}

bool rebindCudfVectorDeallocationsToStream(
    std::span<const CudfVectorPtr> vectors,
    cuda::stream_ref stream) {
  bool allRebound = true;
  for (const auto& vector : vectors) {
    VELOX_CHECK_NOT_NULL(vector);
    allRebound &= vector->rebindStream(stream);
  }
  return allRebound;
}

void orderStreamsAfterStreamNoThrow(
    std::span<const cuda::stream_ref> streams,
    cuda::stream_ref stream) noexcept {
  try {
    streamsWaitForStream(eventForThread(), streams, stream);
  } catch (const std::exception& e) {
    // Patch 94: runs from scope guards, on unwind too; a host wait orders the
    // frees as well, and its own failure is left in the CUDA error state.
    LOG(WARNING) << "Ordering the input streams after the consumer stream "
                 << "failed, waiting for the stream instead: " << e.what();
    (void)cudaStreamSynchronize(stream.get());
  }
}

std::unique_ptr<cudf::column> makeAllNullColumn(
    const TypePtr& type,
    cudf::size_type numRows,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  switch (type->kind()) {
    case TypeKind::ARRAY: {
      // LIST: zeroed offsets (numRows + 1 zeros) + empty child + ALL_NULL mask.
      cudf::numeric_scalar<int32_t> zeroScalar{0, true, stream, get_temp_mr()};
      auto offsets =
          cudf::make_column_from_scalar(zeroScalar, numRows + 1, stream, mr);
      auto child = makeAllNullColumn(type->childAt(0), 0, stream, mr);
      auto nullMask = cudf::create_null_mask(
          numRows,
          cudf::mask_state::ALL_NULL,
          stream,
          cudf::memory_resources{mr, get_temp_mr()});
      return cudf::make_lists_column(
          numRows,
          std::move(offsets),
          std::move(child),
          numRows,
          std::move(nullMask));
    }
    case TypeKind::ROW: {
      // STRUCT: recursively create all-null children + ALL_NULL mask.
      std::vector<std::unique_ptr<cudf::column>> children;
      children.reserve(type->size());
      for (size_t i = 0; i < type->size(); ++i) {
        children.push_back(
            makeAllNullColumn(type->childAt(i), numRows, stream, mr));
      }
      auto nullMask = cudf::create_null_mask(
          numRows,
          cudf::mask_state::ALL_NULL,
          stream,
          cudf::memory_resources{mr, get_temp_mr()});
      return cudf::make_structs_column(
          numRows,
          std::move(children),
          numRows,
          std::move(nullMask),
          stream,
          mr);
    }
    default: {
      // Flat types (including STRING): use the scalar approach. Patch 66: a
      // TIMESTAMP WITH TIME ZONE is held as INT64 (see veloxToCudfDataType).
      auto cudfType = isTimestampWithTimeZoneType(type)
          ? std::optional<cudf::data_type>{cudf::data_type{cudf::type_id::INT64}}
          : tryVeloxToCudfDataType(type);
      VELOX_NYI_CHECK(
          cudfType,
          "All-null column creation is not implemented for type {}",
          type->toString());
      auto nullScalar = cudf::make_default_constructed_scalar(
          *cudfType, stream, get_temp_mr());
      return cudf::make_column_from_scalar(*nullScalar, numRows, stream, mr);
    }
  }
}

} // namespace facebook::velox::cudf_velox
