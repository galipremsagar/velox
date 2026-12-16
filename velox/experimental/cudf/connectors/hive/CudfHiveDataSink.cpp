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

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveConfig.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveDataSink.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveTableHandle.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/vector/CudfVector.h"

#include "velox/common/base/Counters.h"
#include "velox/common/base/Fs.h"
#include "velox/common/base/StatsReporter.h"
#include "velox/dwio/common/Options.h"
#include "velox/exec/OperatorUtils.h"

#include <cudf/copying.hpp>
#include <cudf/io/data_sink.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/types.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include <boost/lexical_cast.hpp>
#include <boost/uuid/uuid_generators.hpp>
#include <boost/uuid/uuid_io.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>

using facebook::velox::common::testutil::TestValue;

namespace facebook::velox::cudf_velox::connector::hive {

namespace {

std::unordered_map<LocationHandle::TableType, std::string> tableTypeNames() {
  return {
      {LocationHandle::TableType::kNew, "kNew"},
      {LocationHandle::TableType::kExisting, "kExisting"},
  };
}

template <typename K, typename V>
std::unordered_map<V, K> invertMap(const std::unordered_map<K, V>& mapping) {
  std::unordered_map<V, K> inverted;
  for (const auto& [key, value] : mapping) {
    inverted.emplace(value, key);
  }
  return inverted;
}

uint64_t getFinishTimeSliceLimitMsFromCudfHiveConfig(
    const std::shared_ptr<const CudfHiveConfig>& config,
    const config::ConfigBase* sessions) {
  const uint64_t flushTimeSliceLimitMsFromConfig =
      config->sortWriterFinishTimeSliceLimitMs(sessions);
  // NOTE: if the flush time slice limit is set to 0, then we treat it as no
  // limit.
  return flushTimeSliceLimitMsFromConfig == 0
      ? std::numeric_limits<uint64_t>::max()
      : flushTimeSliceLimitMsFromConfig;
}

std::string makeUuid() {
  return boost::lexical_cast<std::string>(boost::uuids::random_generator()());
}

// Patch 31: strips a 'file:' scheme so the path can be opened directly;
// patch 31b: 'file://<authority>/path' keeps only the absolute path part (the
// connector only admits an empty or 'localhost' authority).
std::string localPath(const std::string& path) {
  if (path.rfind("file://", 0) == 0) {
    const auto rest = path.substr(7);
    const auto slash = rest.find('/');
    return slash == std::string::npos ? std::string("/") : rest.substr(slash);
  }
  if (path.rfind("file:", 0) == 0) {
    return path.substr(5);
  }
  return path;
}

// Patch 31: cudf data sink over a local file that counts the bytes and the
// time spent in writes so the data sink can report them (TableWriter stats,
// PartitionUpdate.fileSize); cudf's own file sink exposes neither.
class CountingFileSink : public cudf::io::data_sink {
 public:
  explicit CountingFileSink(const std::string& path)
      : path_(path), out_(path, std::ios::binary | std::ios::trunc) {
    VELOX_CHECK(out_.is_open(), "Cannot open {} for writing", path);
  }

  void host_write(const void* data, size_t size) override {
    const auto start = std::chrono::steady_clock::now();
    out_.write(
        static_cast<const char*>(data), static_cast<std::streamsize>(size));
    VELOX_CHECK(out_.good(), "Write of {} bytes failed", size);
    bytes_ += size;
    ioTimeUs_ += std::chrono::duration_cast<std::chrono::microseconds>(
                     std::chrono::steady_clock::now() - start)
                     .count();
  }

  void flush() override {
    out_.flush();
    // Patch 31b: the footer and trailer sit in the stream buffer until here.
    VELOX_CHECK(out_.good(), "Flush of {} failed", path_);
  }

  size_t bytes_written() override {
    return bytes_;
  }

  int64_t ioTimeUs() const {
    return ioTimeUs_;
  }

  void close() {
    out_.close();
    VELOX_CHECK(!out_.fail(), "Close of {} failed", path_);
  }

 private:
  const std::string path_;
  std::ofstream out_;
  size_t bytes_{0};
  int64_t ioTimeUs_{0};
};

cudf::io::compression_type getCompressionType(
    facebook::velox::common::CompressionKind name) {
  using CompressionType = cudf::io::compression_type;

  static std::unordered_map<
      facebook::velox::common::CompressionKind,
      CompressionType> const kMap = {
      {facebook::velox::common::CompressionKind::CompressionKind_NONE,
       CompressionType::NONE},
      {facebook::velox::common::CompressionKind::CompressionKind_SNAPPY,
       CompressionType::SNAPPY},
      {facebook::velox::common::CompressionKind::CompressionKind_LZ4,
       CompressionType::LZ4},
      {facebook::velox::common::CompressionKind::CompressionKind_ZSTD,
       CompressionType::ZSTD}};

  VELOX_CHECK(
      kMap.find(name) != kMap.end(),
      "Unsupported compression type requested. Supported compression types are: "
      "NONE, SNAPPY, LZ4, ZSTD");

  return kMap.at(name);
}

std::shared_ptr<memory::MemoryPool> createSinkPool(
    const std::shared_ptr<memory::MemoryPool>& writerPool) {
  return writerPool->addLeafChild(fmt::format("{}.sink", writerPool->name()));
}

std::shared_ptr<memory::MemoryPool> createSortPool(
    const std::shared_ptr<memory::MemoryPool>& writerPool) {
  return writerPool->addLeafChild(fmt::format("{}.sort", writerPool->name()));
}

} // namespace

const std::string LocationHandle::tableTypeName(
    LocationHandle::TableType type) {
  static const auto kTableTypes = tableTypeNames();
  return kTableTypes.at(type);
}

LocationHandle::TableType LocationHandle::tableTypeFromName(
    const std::string& name) {
  static const auto kNameTableTypes = invertMap(tableTypeNames());
  return kNameTableTypes.at(name);
}

CudfHiveDataSink::CudfHiveDataSink(
    RowTypePtr inputType,
    std::shared_ptr<const CudfHiveInsertTableHandle> insertTableHandle,
    const ConnectorQueryCtx* connectorQueryCtx,
    CommitStrategy commitStrategy,
    const std::shared_ptr<const CudfHiveConfig>& parquetConfig)
    : inputType_(std::move(inputType)),
      insertTableHandle_(std::move(insertTableHandle)),
      connectorQueryCtx_(connectorQueryCtx),
      commitStrategy_(commitStrategy),
      parquetConfig_(parquetConfig),
      spillConfig_(connectorQueryCtx->spillConfig()),
      sortWriterFinishTimeSliceLimitMs_(
          getFinishTimeSliceLimitMsFromCudfHiveConfig(
              parquetConfig_,
              connectorQueryCtx->sessionProperties())) {
  VELOX_USER_CHECK(
      (commitStrategy_ == CommitStrategy::kNoCommit) ||
          (commitStrategy_ == CommitStrategy::kTaskCommit),
      "Unsupported commit strategy: {}",
      CommitStrategyName::toName(commitStrategy_));

  const auto& writerOptions = dynamic_cast<CudfHiveWriterOptions*>(
      insertTableHandle_->writerOptions().get());

  if (writerOptions != nullptr) {
    sortingColumns_ = std::move(writerOptions->sortingColumns);
  }
}

CudfHiveDataSink::~CudfHiveDataSink() {
  // Patch 31d: reached only when the sink was neither closed nor aborted
  // (task torn down while the writer was open). cudf's writer destructor
  // would finalise the file through fileSink_ on its own; do it here while
  // the sink is alive, and leak the writer if finalising fails - destroying
  // it would call close() again from a destructor and abort the process.
  if (writer_ == nullptr) {
    return;
  }
  LOG(WARNING) << "CudfHiveDataSink destroyed with an open writer ("
               << writeFilePath_ << "); finalising and removing the file";
  try {
    writer_->close();
    writer_.reset();
  } catch (...) {
    (void)writer_.release();
    (void)fileSink_.release();
    return;
  }
  try {
    if (fileSink_ != nullptr) {
      fileSink_->flush();
    }
  } catch (...) {
  }
  fileSink_.reset();
  if (!writeFilePath_.empty()) {
    std::error_code ec;
    std::filesystem::remove(writeFilePath_, ec);
  }
}

void CudfHiveDataSink::appendData(RowVectorPtr input) {
  checkRunning();
  if (input->size() == 0) {
    return;
  }

  // Patch 31: a device-resident batch (CudfVector, handed over unchanged by
  // exec::TableWriter when the GPU operator adapter accepted this write) is
  // written as is; a host batch is converted first (the original path).
  auto cudfInput = std::dynamic_pointer_cast<CudfVector>(input);
  cuda::stream_ref stream = cudfInput != nullptr
      ? cudfInput->stream()
      : cuda::stream_ref(cudfGlobalStreamPool().get_stream());
  std::unique_ptr<cudf::table> converted;
  cudf::table_view view;
  if (cudfInput != nullptr) {
    view = cudfInput->getTableView();
  } else {
    // Patch 31c: host batches from CPU (fallback) operators may be lazy,
    // dictionary- or constant-encoded; the Arrow bridge wants flat vectors.
    input->loadedVector();
    VectorPtr flat = input;
    BaseVector::flattenVector(flat);
    auto flatInput = std::dynamic_pointer_cast<RowVector>(flat);
    VELOX_CHECK_NOT_NULL(flatInput, "Flattened input is not a RowVector");
    converted = with_arrow::toCudfTable(
        flatInput, flatInput->pool(), stream, get_temp_mr());
    VELOX_CHECK_NOT_NULL(
        converted, "Failed to convert input RowVectorPtr to cudf::table");
    view = converted->view();
  }
  writeTable(view, stream, input->estimateFlatSize(), input->size());
}

void CudfHiveDataSink::appendDeviceData(
    RowVectorPtr input,
    const std::vector<column_index_t>& inputMapping) {
  checkRunning();
  if (input->size() == 0) {
    return;
  }
  auto cudfInput = std::dynamic_pointer_cast<CudfVector>(input);
  VELOX_CHECK_NOT_NULL(
      cudfInput,
      "appendDeviceData expects a device-resident (CudfVector) input");
  const auto view = cudfInput->getTableView();
  // Patch 31e: select the columns in target order (no copy).
  std::vector<cudf::column_view> columns;
  columns.reserve(inputMapping.size());
  for (const auto idx : inputMapping) {
    VELOX_CHECK_LT(
        static_cast<int32_t>(idx),
        view.num_columns(),
        "Writer input mapping out of range");
    columns.push_back(view.column(idx));
  }
  writeTable(
      cudf::table_view(columns),
      cudfInput->stream(),
      input->estimateFlatSize(),
      input->size());
}

void CudfHiveDataSink::writeTable(
    const cudf::table_view& view,
    cuda::stream_ref stream,
    uint64_t inputBytes,
    vector_size_t numRows) {
  // The writer runs on the stream it was created with; make the batch visible
  // to it before writing.
  stream.sync();

  // Check if the writer doesn't already exist
  if (writer_ == nullptr) {
    writer_ = createCudfWriter(view, stream);
  }

  // Write the table to the sink
  writer_->write(view);
  writerInfo_->inputSizeInBytes += inputBytes;
  writerInfo_->numWrittenRows += numRows;
}

std::unique_ptr<cudf::io::chunked_parquet_writer>
CudfHiveDataSink::createCudfWriter(
    cudf::table_view cudfTable,
    cuda::stream_ref stream) {
  // Create a table_input_metadata from the input
  auto tableInputMetadata = createCudfTableInputMetadata(cudfTable);

  auto compressionKind =
      getCompressionType(insertTableHandle_->compressionKind().value_or(
          facebook::velox::common::CompressionKind::CompressionKind_NONE));

  // Create a sink and writer
  const auto& locationHandle = insertTableHandle_->locationHandle();
  const auto targetFileName = locationHandle->targetFileName().empty()
      ? fmt::format("{}{}", makeUuid(), ".parquet")
      : locationHandle->targetFileName();

  // Patch 31: append when Presto writes into an existing table directory, and
  // write into the staging directory (writePath) when one is in use.
  const auto updateMode =
      locationHandle->tableType() == LocationHandle::TableType::kExisting
      ? CudfHiveWriterParameters::UpdateMode::kAppend
      : CudfHiveWriterParameters::UpdateMode::kNew;
  auto writerParameters = CudfHiveWriterParameters(
      updateMode,
      targetFileName,
      locationHandle->targetPath(),
      std::nullopt,
      locationHandle->writePath());

  makeWriterOptions(writerParameters);

  // Create writer options for the given sink
  // Patch 31: write through a byte-counting local file sink (only local
  // locations reach this data sink, see CudfHiveConnector::canUseCudfDataSink).
  const auto writeDirectory = localPath(writerParameters.writeDirectory());
  std::filesystem::create_directories(writeDirectory);
  writeFilePath_ =
      (std::filesystem::path(writeDirectory) / writerParameters.writeFileName())
          .string();
  fileSink_ = std::make_unique<CountingFileSink>(writeFilePath_);
  const auto sinkInfo = cudf::io::sink_info(fileSink_.get());
  auto cudfWriterOptions =
      cudf::io::chunked_parquet_writer_options::builder(sinkInfo)
          .metadata(tableInputMetadata)
          .utc_timestamps(parquetConfig_->writeTimestampsAsUTC())
          .write_arrow_schema(parquetConfig_->writeArrowSchema())
          .write_v2_headers(parquetConfig_->writev2PageHeaders())
          .compression(compressionKind)
          .build();

  const auto& writerOptions = dynamic_cast<CudfHiveWriterOptions*>(
      insertTableHandle_->writerOptions().get());

  // If non-null writerOptions were passed, pass them to the chunked parquet
  // writer options
  if (writerOptions != nullptr) {
    // Set encoding for all columns
    std::for_each(
        tableInputMetadata.column_metadata.begin(),
        tableInputMetadata.column_metadata.end(),
        [=](auto& colMeta) { colMeta.set_encoding(writerOptions->encoding); });

    cudfWriterOptions.set_row_group_size_bytes(
        writerOptions->rowGroupSizeBytes);
    cudfWriterOptions.set_row_group_size_rows(writerOptions->rowGroupSizeRows);
    cudfWriterOptions.set_max_page_size_bytes(writerOptions->maxPageSizeBytes);
    cudfWriterOptions.set_max_page_size_rows(writerOptions->maxPageSizeRows);
    cudfWriterOptions.set_dictionary_policy(writerOptions->dictionaryPolicy);
    cudfWriterOptions.set_max_dictionary_size(writerOptions->maxDictionarySize);
    cudfWriterOptions.enable_int96_timestamps(
        writerOptions->writeTimestampsAsInt96);

    // Enable if enabled in the session or the writerOptions
    cudfWriterOptions.enable_utc_timestamps(
        parquetConfig_->writeTimestampsAsUTC() or
        writerOptions->writeTimestampsAsUTC);
    cudfWriterOptions.enable_write_arrow_schema(
        parquetConfig_->writeArrowSchema() or writerOptions->writeArrowSchema);
    cudfWriterOptions.enable_write_v2_headers(
        parquetConfig_->writev2PageHeaders() or writerOptions->v2PageHeaders);
    cudfWriterOptions.set_stats_level(writerOptions->statsLevel);

    if (writerOptions->maxPageFragmentSize.has_value()) {
      cudfWriterOptions.set_max_page_fragment_size(
          writerOptions->maxPageFragmentSize.value());
    }
    // Get compression stats if needed
    if (writerOptions->compressionStats != nullptr) {
      cudfWriterOptions.set_compression_statistics(
          writerOptions->compressionStats);
    }
    // Write sorting columns if available
    if (sortingColumns_.empty()) {
      cudfWriterOptions.set_sorting_columns(sortingColumns_);
    }
  }

  return std::make_unique<cudf::io::chunked_parquet_writer>(
      cudfWriterOptions, stream);
}

cudf::io::table_input_metadata CudfHiveDataSink::createCudfTableInputMetadata(
    cudf::table_view cudfTable) {
  auto tableInputMetadata = cudf::io::table_input_metadata(cudfTable);
  auto inputColumns = insertTableHandle_->inputColumns();

  // Check if equal number of columns in the input and
  // CudfHiveInsertTableHandle
  VELOX_CHECK_EQ(
      tableInputMetadata.column_metadata.size(),
      inputColumns.size(),
      "Unequal number of columns in the input and CudfHiveInsertTableHandle");

  std::function<void(
      cudf::io::column_in_metadata&, const CudfHiveColumnHandle&)>
      setColumnName = [&](cudf::io::column_in_metadata& colMeta,
                          const CudfHiveColumnHandle& columnHandle) {
        // Check if equal number of children
        const auto& childrenHandles = columnHandle.children();

        // Warn if the mismatch in the number of child cols in CudfHive
        // table_metadata and columnHandles
        // Patch 31d: cudf leaf columns such as strings carry an offsets child
        // that has no counterpart in the handle; only nested handles are
        // expected to match.
        if (!childrenHandles.empty() &&
            colMeta.num_children() != childrenHandles.size()) {
          LOG(WARNING) << fmt::format(
              "({} vs {}): Unequal number of child columns in CudfHive table_metadata and ColumnHandles",
              colMeta.num_children(),
              childrenHandles.size());
        }

        // Set children's names
        for (int32_t i = 0; i <
             std::min<int32_t>(colMeta.num_children(), childrenHandles.size());
             ++i) {
          setColumnName(colMeta.child(i), childrenHandles[i]);
        }
        // Set this column's name
        colMeta.set_name(columnHandle.name());
        // Patch 31b: a Velox MAP arrives as a cudf LIST<STRUCT<key, value>>;
        // mark it so the Parquet writer emits the MAP logical type.
        if (columnHandle.type() != nullptr &&
            columnHandle.type()->kind() == TypeKind::MAP) {
          colMeta.set_list_column_as_map();
        }
      };

  // Set names for all columns and their children
  for (int32_t i = 0; i < tableInputMetadata.column_metadata.size(); ++i) {
    setColumnName(tableInputMetadata.column_metadata[i], *inputColumns[i]);
  }

  return tableInputMetadata;
}

std::string CudfHiveDataSink::stateString(State state) {
  switch (state) {
    case State::kRunning:
      return "RUNNING";
    case State::kFinishing:
      return "FLUSHING";
    case State::kClosed:
      return "CLOSED";
    case State::kAborted:
      return "ABORTED";
    default:
      VELOX_UNREACHABLE("BAD STATE: {}", static_cast<int>(state));
  }
}

DataSink::Stats CudfHiveDataSink::stats() const {
  Stats stats;
  if (state_ == State::kAborted) {
    return stats;
  }

  // Patch 31: the counting file sink is the source of truth for bytes and
  // time; ioStatistics_ only exists once rows were appended.
  refreshIoStats();
  stats.numWrittenBytes = writtenBytes_ +
      (ioStatistics_ != nullptr ? ioStatistics_->rawBytesWritten() : 0);
  stats.writeIOTimeUs = writeIoTimeUs_ +
      (ioStatistics_ != nullptr ? ioStatistics_->writeIOTimeUs() : 0);

  if (state_ != State::kClosed) {
    return stats;
  }

  // Patch 31: a sink that never received rows wrote no file.
  if (writerInfo_ == nullptr) {
    return stats;
  }
  stats.numWrittenFiles = 1;
  if (!writerInfo_->spillStats->empty()) {
    stats.spillStats += *writerInfo_->spillStats;
  }

  return stats;
}

void CudfHiveDataSink::setState(State newState) {
  checkStateTransition(state_, newState);
  state_ = newState;
}

/// Validates the state transition from 'oldState' to 'newState'.
void CudfHiveDataSink::checkStateTransition(State oldState, State newState) {
  switch (oldState) {
    case State::kRunning:
      if (newState == State::kAborted || newState == State::kFinishing) {
        return;
      }
      break;
    case State::kFinishing:
      if (newState == State::kAborted || newState == State::kClosed ||
          // The finishing state is reentry state if we yield in the
          // middle of finish processing if a single run takes too long.
          newState == State::kFinishing) {
        return;
      }
      [[fallthrough]];
    case State::kAborted:
    case State::kClosed:
    default:
      break;
  }
  VELOX_FAIL("Unexpected state transition from {} to {}", oldState, newState);
}

bool CudfHiveDataSink::finish() {
  // Patch 31: the writer only exists once rows were appended; a writer task
  // that received no rows finishes without a file.
  setState(State::kFinishing);
  return true;
}

std::vector<std::string> CudfHiveDataSink::close() {
  setState(State::kClosed);
  closeInternal();

  std::vector<std::string> partitionUpdates{};
  // Patch 31: no rows appended -> no file -> nothing to commit.
  if (writerInfo_ == nullptr) {
    return partitionUpdates;
  }

  partitionUpdates.reserve(1);
  const auto& parameters = writerInfo_->writerParameters;
  // clang-format off
    // Patch 31: Presto's PartitionUpdate needs 'name' and 'updateMode'; the
    // sizes come from the counting file sink.
    auto partitionUpdateJson = folly::toJson(
     folly::dynamic::object
        ("name", "")
        ("updateMode",
          CudfHiveWriterParameters::updateModeToString(parameters.updateMode()))
        ("writePath", parameters.writeDirectory())
        ("targetPath", parameters.targetDirectory())
        ("fileWriteInfos", folly::dynamic::array(
          folly::dynamic::object
            ("writeFileName", parameters.writeFileName())
            ("targetFileName", parameters.targetFileName())
            ("fileSize", writtenBytes_)))
        ("rowCount", writerInfo_->numWrittenRows)
        ("inMemoryDataSizeInBytes", writerInfo_->inputSizeInBytes)
        ("onDiskDataSizeInBytes", writtenBytes_)
        ("containsNumberedFileNames", true));
  // clang-format on
  partitionUpdates.emplace_back(partitionUpdateJson);

  return partitionUpdates;
}

void CudfHiveDataSink::abort() {
  // Patch 31d: abort is terminal; it never throws and never destroys a writer
  // whose close() failed (closeInternal leaked it already).
  state_ = State::kAborted;
  // Patch 31b: finalising the cudf writer may itself fail (the abort is often
  // the consequence of a CUDA error or an out-of-memory); the partial file
  // must go regardless.
  try {
    closeInternal();
  } catch (const std::exception& e) {
    LOG(WARNING) << "CudfHiveDataSink::abort: closing the writer failed: "
                 << e.what();
    (void)writer_.release();
    (void)fileSink_.release();
  } catch (...) {
    (void)writer_.release();
    (void)fileSink_.release();
  }
  // Patch 31: drop the partially written file.
  if (!writeFilePath_.empty()) {
    std::error_code ec;
    std::filesystem::remove(writeFilePath_, ec);
  }
}

void CudfHiveDataSink::closeInternal() {
  VELOX_CHECK_NE(state_, State::kRunning);
  VELOX_CHECK_NE(state_, State::kFinishing);
  TestValue::adjust(
      "facebook::velox::connector::hive::CudfHiveDataSink::closeInternal",
      this);

  // Patch 31: the writer and the file sink only exist once rows were
  // appended; keep the IO totals before the sink goes away.
  if (writer_ != nullptr) {
    // Close cudf writer (writes the footer). Patch 31d: a writer whose close()
    // failed is leaked on purpose - destroying it would call close() again
    // from its destructor and abort the worker.
    try {
      writer_->close();
    } catch (...) {
      (void)writer_.release();
      (void)fileSink_.release();
      throw;
    }
    writer_.reset();
  }
  if (fileSink_ != nullptr) {
    fileSink_->flush();
    refreshIoStats();
    if (auto* counting = dynamic_cast<CountingFileSink*>(fileSink_.get())) {
      counting->close();
    }
    fileSink_.reset();
  }
}

void CudfHiveDataSink::refreshIoStats() const {
  if (fileSink_ == nullptr) {
    return;
  }
  writtenBytes_ = static_cast<int64_t>(fileSink_->bytes_written());
  if (auto* counting = dynamic_cast<const CountingFileSink*>(fileSink_.get())) {
    writeIoTimeUs_ = counting->ioTimeUs();
  }
}

std::shared_ptr<memory::MemoryPool> CudfHiveDataSink::createWriterPool() {
  auto* connectorPool = connectorQueryCtx_->connectorMemoryPool();
  return connectorPool->addAggregateChild(
      fmt::format("{}.{}", connectorPool->name(), "parquet-writer"));
}

void CudfHiveDataSink::makeWriterOptions(
    CudfHiveWriterParameters writerParameters) {
  auto writerPool = createWriterPool();
  auto sinkPool = createSinkPool(writerPool);
  std::shared_ptr<memory::MemoryPool> sortPool{nullptr};
  if (sortWrite()) {
    sortPool = createSortPool(writerPool);
  }

  writerInfo_ = std::make_shared<CudfHiveWriterInfo>(
      std::move(writerParameters),
      std::move(writerPool),
      std::move(sinkPool),
      std::move(sortPool));

  ioStatistics_ = std::make_shared<io::IoStatistics>();

  // Take the writer options provided by the user as a starting point,
  // or allocate a new one.
  auto options = insertTableHandle_->writerOptions();
  if (!options) {
    options = std::make_unique<CudfHiveWriterOptions>();
  }

  const auto* connectorSessionProperties =
      connectorQueryCtx_->sessionProperties();

  if (options->memoryPool == nullptr) {
    options->memoryPool = writerInfo_->writerPool.get();
  }

  if (!options->compressionKind) {
    options->compressionKind = insertTableHandle_->compressionKind();
  }

  const auto& sessionTimeZoneName = connectorQueryCtx_->sessionTimezone();
  if (!sessionTimeZoneName.empty()) {
    options->sessionTimezoneName = sessionTimeZoneName;
  }
  options->adjustTimestampToTimezone =
      connectorQueryCtx_->adjustTimestampToTimezone();
}

folly::dynamic CudfHiveInsertTableHandle::serialize() const {
  folly::dynamic obj = folly::dynamic::object;
  obj["name"] = "CudfHiveInsertTableHandle";
  folly::dynamic arr = folly::dynamic::array;
  for (const auto& ic : inputColumns_) {
    arr.push_back(ic->serialize());
  }

  obj["inputColumns"] = arr;
  obj["locationHandle"] = locationHandle_->serialize();
  obj["tableStorageFormat"] =
      dwio::common::FileFormatName::toName(storageFormat_);

  if (compressionKind_.has_value()) {
    obj["compressionKind"] = common::compressionKindToString(*compressionKind_);
  }

  return obj;
}

CudfHiveInsertTableHandlePtr CudfHiveInsertTableHandle::create(
    const folly::dynamic& obj) {
  auto inputColumns =
      ISerializable::deserialize<std::vector<CudfHiveColumnHandle>>(
          obj["inputColumns"]);
  auto locationHandle =
      ISerializable::deserialize<LocationHandle>(obj["locationHandle"]);
  std::optional<common::CompressionKind> compressionKind = std::nullopt;
  if (obj.count("compressionKind") > 0) {
    compressionKind =
        common::stringToCompressionKind(obj["compressionKind"].asString());
  }
  std::unordered_map<std::string, std::string> serdeParameters;
  for (const auto& pair : obj["serdeParameters"].items()) {
    serdeParameters.emplace(pair.first.asString(), pair.second.asString());
  }
  return std::make_shared<CudfHiveInsertTableHandle>(
      inputColumns, locationHandle, compressionKind, serdeParameters);
}

std::string CudfHiveInsertTableHandle::toString() const {
  std::ostringstream out;
  out << "CudfHiveInsertTableHandle ["
      << dwio::common::FileFormatName::toName(storageFormat_);
  if (compressionKind_.has_value()) {
    out << " " << common::compressionKindToString(compressionKind_.value());
  } else {
    out << " none";
  }
  out << "], [inputColumns: [";
  for (const auto& i : inputColumns_) {
    out << " " << i->toString();
  }
  out << " ], locationHandle: " << locationHandle_->toString();

  out << "]";
  return out.str();
}

void CudfHiveInsertTableHandle::registerSerDe() {
  auto& registry = DeserializationRegistryForSharedPtr();
  registry.Register("HiveInsertTableHandle", CudfHiveInsertTableHandle::create);
}

std::string LocationHandle::toString() const {
  return fmt::format(
      "LocationHandle [targetPath: {}, writePath: {}, tableType: {},",
      targetPath_,
      writePath_,
      tableTypeName(tableType_));
}

folly::dynamic LocationHandle::serialize() const {
  folly::dynamic obj = folly::dynamic::object;
  obj["name"] = "LocationHandle";
  obj["targetPath"] = targetPath_;
  obj["writePath"] = writePath_;
  obj["tableType"] = tableTypeName(tableType_);
  return obj;
}

LocationHandlePtr LocationHandle::create(const folly::dynamic& obj) {
  auto targetPath = obj["targetPath"].asString();
  auto tableType = tableTypeFromName(obj["tableType"].asString());
  // Patch 31: writePath defaults to targetPath for older serialized handles.
  const std::string writePath =
      obj.count("writePath") > 0 ? obj["writePath"].asString() : targetPath;
  return std::make_shared<LocationHandle>(targetPath, tableType, "", writePath);
}

} // namespace facebook::velox::cudf_velox::connector::hive
