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
#include "velox/experimental/cudf/connectors/hive/CudfHiveConnector.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveDataSink.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveDataSource.h"
#include "velox/experimental/cudf/connectors/hive/KeySketchScanHints.h"
#include "velox/experimental/cudf/connectors/hive/ParquetKeySketchCache.h"
#include "velox/experimental/cudf/connectors/hive/ParquetKeySketchSource.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"
#include "velox/experimental/cudf/expression/SubfieldFiltersToAst.h"

#include "velox/common/memory/Memory.h"
#include "velox/connectors/common/FileConnectorUtil.h"
#include "velox/connectors/hive/HiveDataSink.h"
#include "velox/connectors/hive/HiveDataSource.h"
#include "velox/connectors/hive/TableHandle.h"
#include "velox/core/QueryCtx.h"
#include "velox/expression/Expr.h"
#include "velox/expression/ExprOptimizer.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"

#include <boost/lexical_cast.hpp>
#include <boost/uuid/uuid_generators.hpp>
#include <boost/uuid/uuid_io.hpp>

#include <unordered_set>

namespace facebook::velox::cudf_velox::connector::hive {

using namespace facebook::velox::connector;

namespace {

// The builder of the key sketches of one connector: its builds run on
// 'executor', the connector's I/O executor, and read through KvikIO. Without
// an executor nothing is built.
std::shared_ptr<ParquetKeySketchBuilder> makeKeySketchBuilder(
    const CudfHiveConfig& config,
    folly::Executor* executor) {
  ParquetKeySketchBuilder::Options options;
  if (executor != nullptr) {
    options.schedule = [executor](std::function<void()> build) {
      executor->add(std::move(build));
    };
  }
  options.readerFactory = [](const KeySketchBuildRequest& request) {
    return makeKvikioKeySketchChunkReader(request);
  };
  options.onRefusal = [](const KeySketchKey& key,
                         size_t rowGroup,
                         KeySketchRefusal refusal) {
    LOG_FIRST_N(WARNING, 20)
        << "cuDF table scan: a row group gets no key sketch ("
        << keySketchRefusalName(refusal) << ") and is always read: column "
        << key.column << ", row group " << rowGroup << ", " << key.path;
  };
  options.cache = &ParquetKeySketchCache::instance();
  options.maxThreads = config.keySketchBuildThreads();
  options.maxPending = config.keySketchMaxPendingBuilds();
  return std::make_shared<ParquetKeySketchBuilder>(std::move(options));
}

} // namespace

CudfHiveConnector::CudfHiveConnector(
    const std::string& id,
    std::shared_ptr<const facebook::velox::config::ConfigBase> config,
    folly::Executor* executor)
    : ::facebook::velox::connector::hive::HiveConnector(id, config, executor),
      cudfHiveConfig_(std::make_shared<CudfHiveConfig>(config)),
      keySketchBuilder_(makeKeySketchBuilder(*cudfHiveConfig_, executor)) {
  VLOG(1) << "cuDF Hive connector created";
}

CudfHiveConnector::~CudfHiveConnector() {
  keySketchBuilder_->shutdown();
}

namespace {

using HiveColumnHandle = ::facebook::velox::connector::hive::HiveColumnHandle;
using HiveTableHandle = ::facebook::velox::connector::hive::HiveTableHandle;

// Patch 42: returns why the cuDF reader cannot apply the filters of
// 'tableHandle', or nullopt when it can. Follows the construction of
// CudfHiveDataSource: every pushed-down filter, of the handle or extracted
// from its remaining filter, needs an AST conversion
// (isSubfieldFilterSupportedByCudf) of a top-level column that is no
// TIMESTAMP WITH TIME ZONE, unless it is on one of 'partitionKeys', which the
// data source tests per split with common::Filter instead; and what is left
// of the remaining filter, folded as the data source folds it, must be an
// expression a cuDF evaluator compiles. The data source otherwise fails its
// task, which the coordinator has been seen to finish with no rows
// (synth200m, regexp_like(result, 'inf') and a TimestampRange filter,
// 2026-11-05).
//
// Patch 126: 'sessionConfig' is the session's QueryConfig, the settings the
// data source folds and compiles the remaining filter with
// (remainingFilterQueryCtx() builds the same local QueryCtx at both sites).
// The TableScan adapter and createDataSource() pass the same QueryConfig (the
// driver's, through ConnectorQueryCtx::queryConfig()), so the plan-time
// decision and the data source built for it agree: a scan the plan keeps on
// the GPU gets the cuDF data source and a scan it keeps on the CPU the CPU
// one. The check is otherwise a function of the table handle alone. Patch 42
// refused every remaining filter with a cast from VARCHAR or from TIMESTAMP
// to VARCHAR by its text, because the data source saw only two of the
// session's settings and would have compiled such a cast under defaults
// (legacy_cast prints a 'T' separator and an unpadded year;
// cast_string_to_floating_point_lenient_inf_nan admits strings a strict
// TRY_CAST turns NULL); with the whole QueryConfig the session gates of
// remainingFilterCpuReason() judge those casts exactly, and the textual
// guards are kept only under cudf.scan_remaining_filter_casts_enabled=false,
// for a same-image comparison.
std::optional<std::string> unsupportedGpuFilterReason(
    const HiveTableHandle& tableHandle,
    const ColumnHandleMap& assignments,
    const std::unordered_set<std::string>& partitionKeys,
    const core::QueryConfig& sessionConfig) {
  // The type of the table column 'name', resolved as the data source
  // resolves it, or null when nothing describes the column.
  const auto columnType = [&](const std::string& name) -> TypePtr {
    if (const auto& dataColumns = tableHandle.dataColumns();
        dataColumns != nullptr && dataColumns->containsChild(name)) {
      return dataColumns->findChild(name);
    }
    for (const auto& handle : tableHandle.hiveFilterColumnHandles()) {
      if (handle->name() == name) {
        return handle->dataType();
      }
    }
    for (const auto& [_, handle] : assignments) {
      const auto* hiveHandle =
          dynamic_cast<const HiveColumnHandle*>(handle.get());
      if (hiveHandle != nullptr && hiveHandle->name() == name) {
        return hiveHandle->dataType();
      }
    }
    return nullptr;
  };
  // Why the data source cannot apply the pushed-down 'filter' on 'subfield',
  // or nullopt.
  const auto unsupportedPushdown =
      [&](const common::Subfield& subfield,
          const common::Filter& filter) -> std::optional<std::string> {
    // The AST conversion and the data source's read columns address a
    // top-level column; the CPU reader applies a filter on a nested field.
    if (subfield.path().size() != 1 ||
        subfield.path()[0]->kind() != common::SubfieldKind::kNestedField) {
      return fmt::format(
          "cuDF Hive reader supports pushed-down filters on top-level columns "
          "only, not on '{}'",
          subfield.toString());
    }
    const auto& name = subfield.baseName();
    // A filter on a partition key is tested per split against the split's
    // value with common::Filter, which handles every kind.
    if (partitionKeys.contains(name)) {
      return std::nullopt;
    }
    // The reader filters the raw Parquet timestamps before a TIMESTAMP WITH
    // TIME ZONE column is packed, so the data source refuses every filter on
    // one that inspects a value.
    if (const auto type = columnType(name);
        type != nullptr && isTimestampWithTimeZoneType(type)) {
      switch (filter.kind()) {
        case common::FilterKind::kAlwaysTrue:
        case common::FilterKind::kAlwaysFalse:
        case common::FilterKind::kIsNull:
        case common::FilterKind::kIsNotNull:
          break;
        default:
          return fmt::format(
              "cuDF Hive reader does not support the pushed-down filter {} on "
              "TIMESTAMP WITH TIME ZONE column '{}'",
              filter.toString(),
              name);
      }
    }
    if (!isSubfieldFilterSupportedByCudf(filter)) {
      return fmt::format(
          "cuDF Hive reader does not support the pushed-down filter {} on '{}'",
          filter.toString(),
          subfield.toString());
    }
    return std::nullopt;
  };

  common::SubfieldFilters subfieldFilters;
  for (const auto& [subfield, filter] : tableHandle.subfieldFilters()) {
    if (auto reason = unsupportedPushdown(subfield, *filter)) {
      return reason;
    }
    subfieldFilters.emplace(subfield.clone(), filter->clone());
  }

  const auto& remainingFilter = tableHandle.remainingFilter();
  if (remainingFilter == nullptr) {
    return std::nullopt;
  }
  try {
    // Patch 126: the QueryCtx CudfHiveDataSource folds and compiles with, a
    // copy of the session's QueryConfig (remainingFilterQueryCtx()). The fold
    // allocates from a leaf of the memory manager's default root, which no
    // arbitration governs; the QueryCtx's own root pool, like the data
    // source's, is never allocated from.
    auto queryCtx = remainingFilterQueryCtx(sessionConfig);
    // Unnamed leaf pool: the manager generates a unique name per call.
    auto pool = ::facebook::velox::memory::memoryManager()->addLeafPool();
    ::facebook::velox::exec::SimpleExpressionEvaluator evaluator(
        queryCtx.get(), pool.get());
    double sampleRate = tableHandle.sampleRate();
    const auto extracted =
        ::facebook::velox::connector::extractFiltersFromRemainingFilter(
            remainingFilter, &evaluator, subfieldFilters, sampleRate);
    for (const auto& [subfield, filter] : subfieldFilters) {
      if (auto reason = unsupportedPushdown(subfield, *filter)) {
        return reason;
      }
    }
    if (extracted == nullptr) {
      return std::nullopt;
    }
    // Patch 42's textual cast guards, kept verbatim for the OFF arm of
    // cudf.scan_remaining_filter_casts_enabled: the cast from TIMESTAMP to
    // VARCHAR is looked for before folding, so that a constant cast under an
    // OR is not folded away before it is seen.
    const bool patch42CastGuards =
        !CudfConfig::getInstance().scanRemainingFilterCastsEnabled;
    if (patch42CastGuards && containsTimestampToVarcharCast(extracted)) {
      return fmt::format(
          "cuDF Hive reader cannot evaluate a remaining filter with a cast "
          "from TIMESTAMP to VARCHAR: {}",
          extracted->toString());
    }
    // Patch 126: the fold applies the session's legacy_cast and zone, so a
    // constant cast is rendered exactly as the CPU renders it.
    const auto optimized =
        optimizeForCudf(extracted, queryCtx.get(), pool.get());
    // A filter that folds to a constant keeps every row or none without
    // being evaluated.
    if (optimized->isConstantKind()) {
      return std::nullopt;
    }
    if (patch42CastGuards &&
        containsCastFromVarchar(optimized, /*floatingPointOnly=*/false)) {
      return fmt::format(
          "cuDF Hive reader cannot evaluate a remaining filter with a cast "
          "from VARCHAR: {}",
          optimized->toString());
    }
    if (referencedInputFields(optimized).empty()) {
      return fmt::format(
          "cuDF Hive reader cannot evaluate a remaining filter that "
          "references no column: {}",
          optimized->toString());
    }
    // Patch 126: the conjunct-wise rule of canFilterRunOnGpu(), which the data
    // source's ConjunctMaskedFilter (Patch 91) justifies: a conjunct that
    // raises is re-run on the rows the other conjuncts keep, as the CPU's AND
    // settles a conjunct's error. The category comes before the expression:
    // the campaign's fallback attribution keeps the first 400 characters.
    if (const auto reason =
            remainingFilterCpuReason(optimized, queryCtx.get())) {
      return fmt::format(
          "cuDF Hive reader cannot evaluate the remaining filter ({}): {}",
          reason.value(),
          optimized->toString());
    }
  } catch (const VeloxUserError& e) {
    // An error of the filter itself (a function it does not resolve, a
    // constant it does not fold), the same for every call with this handle
    // and session, so both callers see it; the CPU data source raises it as
    // the query's error or evaluates the filter the way the user asked. Any
    // other exception propagates: a transient failure must not route one
    // caller differently from the other.
    return fmt::format(
        "cuDF Hive reader cannot check the remaining filter {}: {}",
        remainingFilter->toString(),
        e.what());
  }
  return std::nullopt;
}

} // namespace

std::optional<std::string> CudfHiveConnector::unsupportedGpuScanReason(
    const ConnectorTableHandlePtr& tableHandle,
    const ColumnHandleMap& assignments,
    const core::QueryConfig& sessionConfig) const {
  const auto hiveTableHandle = std::dynamic_pointer_cast<
      const ::facebook::velox::connector::hive::HiveTableHandle>(tableHandle);
  if (hiveTableHandle == nullptr) {
    return std::nullopt;
  }
  const auto unsupportedColumn = [](const std::string& name) {
    return fmt::format("cuDF Hive reader cannot resolve column '{}'", name);
  };

  std::unordered_set<std::string> regularColumns;
  // Patch 42: the partition keys the data source resolves per split.
  std::unordered_set<std::string> partitionKeys;
  for (const auto& [_, columnHandle] : assignments) {
    const auto* handle =
        dynamic_cast<const HiveColumnHandle*>(columnHandle.get());
    if (handle == nullptr) {
      continue;
    }
    if (handle->columnType() != HiveColumnHandle::ColumnType::kRegular &&
        handle->columnType() != HiveColumnHandle::ColumnType::kPartitionKey) {
      return unsupportedColumn(handle->name());
    }
    if (handle->columnType() == HiveColumnHandle::ColumnType::kPartitionKey) {
      partitionKeys.insert(handle->name());
    }
    regularColumns.insert(handle->name());
  }

  for (const auto& handle : hiveTableHandle->hiveFilterColumnHandles()) {
    if (handle->columnType() == HiveColumnHandle::ColumnType::kPartitionKey) {
      regularColumns.insert(handle->name());
      partitionKeys.insert(handle->name());
    }
  }

  // Patch 42: the filters, checked once the columns resolve.
  const auto filterReason = [&]() {
    return unsupportedGpuFilterReason(
        *hiveTableHandle, assignments, partitionKeys, sessionConfig);
  };

  // Without dataColumns a missing filter column cannot be told apart from a
  // data column, so only the assignments above can be checked.
  const auto& dataColumns = hiveTableHandle->dataColumns();
  if (dataColumns == nullptr) {
    return filterReason();
  }
  const auto isFileColumn = [&](const std::string& name) {
    return regularColumns.contains(name) || dataColumns->containsChild(name);
  };
  for (const auto& [subfield, _] : hiveTableHandle->subfieldFilters()) {
    if (!isFileColumn(subfield.baseName())) {
      return unsupportedColumn(subfield.baseName());
    }
  }
  if (const auto& remainingFilter = hiveTableHandle->remainingFilter()) {
    for (const auto& name : referencedInputFields(remainingFilter)) {
      if (!isFileColumn(name)) {
        return unsupportedColumn(name);
      }
    }
  }
  return filterReason();
}

std::optional<cudf::type_id> CudfHiveConnector::hostBatchTimestampType(
    const config::ConfigBase* session) const {
  if (!cudfHiveConfig_->smallSplitCpuReadSession(session) ||
      !cudfHiveConfig_->smallSplitCpuReadCoalesceSession(session)) {
    return std::nullopt;
  }
  return CudfHiveDataSource::cpuReadTimestampType(
      cudfHiveConfig_->timestampTypeSession(session).id());
}

void CudfHiveConnector::noteFilterAboveScan(
    const core::TableScanNode& scan,
    const core::FilterNode& filter,
    const std::shared_ptr<const void>& task,
    const std::string& taskId,
    const config::ConfigBase* session) const {
  if (!cudfHiveConfig_->keySketchEnabledSession(session)) {
    return;
  }
  KeySketchScanHints::publish(
      taskId,
      task,
      scan,
      filter,
      cudfHiveConfig_->keySketchMaxValuesSession(session));
}

std::unique_ptr<DataSource> CudfHiveConnector::createDataSource(
    const RowTypePtr& outputType,
    const ConnectorTableHandlePtr& tableHandle,
    const ColumnHandleMap& columnHandles,
    ConnectorQueryCtx* connectorQueryCtx) {
  // If it's parquet then return CudfHiveDataSource
  // If it's not parquet then return HiveDataSource
  // TODO (dm): Make this ^^^ happen
  // Problem: this information is in split, not table handle

  // A scan the cuDF reader cannot produce runs as a CPU TableScan (see
  // CudfTableScanSupport) and needs the CPU data source.
  if (cudfIsRegistered() && isTypeSupportedByCudf(outputType)) {
    // Patch 42 / Patch 126: the session QueryConfig the data source folds and
    // compiles its remaining filter with; the TableScan adapter passed the
    // driver's at plan time, which is the one the context carries. A context
    // without one (built past OperatorCtx::createConnectorQueryCtx()) is
    // judged with the two settings it exposes, which the plan-time check was
    // not: said once, so that it is visible when the fallback reasons of an
    // A/B are read.
    if (connectorQueryCtx->queryConfig() == nullptr) {
      LOG_FIRST_N(WARNING, 1)
          << "cuDF Hive connector: ConnectorQueryCtx without a QueryConfig; "
             "judging the remaining filter with the session time zone and the "
             "adjustment only";
    }
    const auto reason = unsupportedGpuScanReason(
        tableHandle, columnHandles, sessionQueryConfig(*connectorQueryCtx));
    if (!reason.has_value()) {
      // Patch 146: with the Hive config the data source builds the Velox
      // data source it reads small splits with.
      return std::make_unique<CudfHiveDataSource>(
          outputType,
          tableHandle,
          columnHandles,
          &fileHandleFactory_,
          ioExecutor_,
          connectorQueryCtx,
          cudfHiveConfig_,
          hiveConfig_,
          keySketchBuilder_);
    }
    // The adapter logs the same reason at plan time.
    VLOG(1) << "cuDF Hive connector: CPU HiveDataSource for "
            << tableHandle->name() << ": " << reason.value();
  }

  return std::make_unique<::facebook::velox::connector::hive::HiveDataSource>(
      outputType,
      tableHandle,
      columnHandles,
      &fileHandleFactory_,
      ioExecutor_,
      connectorQueryCtx,
      hiveConfig_);
}

// Patch 126: see CudfTableScanSupport.h.
core::QueryConfig sessionQueryConfig(const ConnectorQueryCtx& ctx) {
  if (const auto* config = ctx.queryConfig()) {
    return core::QueryConfig(config->rawConfigsCopy());
  }
  // A context built without the driver's QueryConfig: the two settings it
  // exposes and defaults for the rest, as Patch 42 had it. An empty time zone
  // is not a valid setting; leaving it unset means UTC.
  std::unordered_map<std::string, std::string> sessionSettings{
      {core::QueryConfig::kAdjustTimestampToTimezone,
       ctx.adjustTimestampToTimezone() ? "true" : "false"}};
  if (!ctx.sessionTimezone().empty()) {
    sessionSettings.emplace(
        core::QueryConfig::kSessionTimezone, ctx.sessionTimezone());
  }
  return core::QueryConfig(std::move(sessionSettings));
}

std::shared_ptr<core::QueryCtx> remainingFilterQueryCtx(
    const core::QueryConfig& sessionConfig) {
  return core::QueryCtx::create(
      nullptr, core::QueryConfig(sessionConfig.rawConfigsCopy()));
}

namespace {

using HiveInsertTableHandle =
    ::facebook::velox::connector::hive::HiveInsertTableHandle;
using HiveLocationHandle = ::facebook::velox::connector::hive::LocationHandle;

// Patch 31: a path this process can open directly: a plain absolute path,
// 'file:/path', 'file:///path' or 'file://localhost/path' (patch 31b: any
// other authority is not a local path).
bool isLocalPath(const std::string& path) {
  if (path.rfind("file://", 0) == 0) {
    const auto rest = path.substr(7);
    const auto slash = rest.find('/');
    if (slash == std::string::npos) {
      return false;
    }
    const auto authority = rest.substr(0, slash);
    return authority.empty() || authority == "localhost";
  }
  if (path.rfind("file:", 0) == 0) {
    return path.size() > 5 && path[5] == '/';
  }
  return !path.empty() && path.front() == '/' &&
      path.find("://") == std::string::npos;
}

// Patch 31: column handle tree (names for nested children) for the cuDF
// writer's table metadata; the cudf data type is informational.
CudfHiveColumnHandle makeCudfColumnHandle(
    const std::string& name,
    const TypePtr& type) {
  std::vector<CudfHiveColumnHandle> children;
  switch (type->kind()) {
    case TypeKind::ROW: {
      const auto& rowType = type->asRow();
      for (auto i = 0; i < rowType.size(); ++i) {
        children.push_back(
            makeCudfColumnHandle(rowType.nameOf(i), rowType.childAt(i)));
      }
      break;
    }
    case TypeKind::ARRAY:
      // Patch 31b: cudf's table_input_metadata gives a LIST column the
      // children [offsets, element]; mirror that layout so names land on the
      // element (and on struct fields inside it).
      children.emplace_back(
          "offsets", INTEGER(), cudf::data_type{cudf::type_id::INT32});
      children.push_back(makeCudfColumnHandle("element", type->childAt(0)));
      break;
    case TypeKind::MAP: {
      // cudf stores a map as LIST<STRUCT<key, value>>: [offsets, key_value];
      // the sink marks the column as a map (Parquet MAP logical type).
      std::vector<CudfHiveColumnHandle> keyValue;
      keyValue.push_back(makeCudfColumnHandle("key", type->childAt(0)));
      keyValue.push_back(makeCudfColumnHandle("value", type->childAt(1)));
      children.emplace_back(
          "offsets", INTEGER(), cudf::data_type{cudf::type_id::INT32});
      children.emplace_back(
          "key_value",
          ROW({"key", "value"}, {type->childAt(0), type->childAt(1)}),
          cudf::data_type{cudf::type_id::STRUCT},
          std::move(keyValue));
      break;
    }
    default:
      break;
  }
  cudf::data_type cudfType{cudf::type_id::EMPTY};
  try {
    cudfType = veloxToCudfDataType(type);
  } catch (const std::exception&) {
    // Unmapped Velox type: the writer takes the type from the data anyway.
  }
  return CudfHiveColumnHandle(name, type, cudfType, std::move(children));
}

} // namespace

bool CudfHiveConnector::canUseCudfDataSink(
    const ConnectorInsertTableHandlePtr& handle,
    const RowTypePtr& inputType) const {
  if (!cudfIsRegistered()) {
    return false;
  }
  // A CudfHiveInsertTableHandle asks for the cuDF writer explicitly (direct
  // users of CudfHiveDataSink and the test fixtures); no CPU sink can serve
  // it, so 'cudf.hive.table-writer-enabled' only governs Hive handles.
  if (std::dynamic_pointer_cast<const CudfHiveInsertTableHandle>(handle) !=
      nullptr) {
    return true;
  }
  if (!cudfHiveConfig_->tableWriterEnabled()) {
    return false;
  }
  auto hiveHandle =
      std::dynamic_pointer_cast<const HiveInsertTableHandle>(handle);
  if (hiveHandle == nullptr) {
    return false;
  }
  if (hiveHandle->storageFormat() != dwio::common::FileFormat::PARQUET) {
    return false;
  }
  if (hiveHandle->isPartitioned() || hiveHandle->isBucketed() ||
      hiveHandle->ensureFiles() || hiveHandle->writerOptions() != nullptr) {
    return false;
  }
  // Patch 31b: appending to an existing unpartitioned table is a policy
  // decision of the Hive connector (hive.immutable-partitions); leave it to
  // the CPU sink, which raises the proper user error.
  if (hiveHandle->isExistingTable() && hiveConfig_->immutablePartitions()) {
    return false;
  }
  const auto& location = hiveHandle->locationHandle();
  if (location == nullptr || !isLocalPath(location->writePath()) ||
      !isLocalPath(location->targetPath())) {
    return false;
  }
  if (hiveHandle->compressionKind().has_value()) {
    switch (hiveHandle->compressionKind().value()) {
      case common::CompressionKind::CompressionKind_NONE:
      case common::CompressionKind::CompressionKind_SNAPPY:
      case common::CompressionKind::CompressionKind_LZ4:
      case common::CompressionKind::CompressionKind_ZSTD:
        break;
      default:
        return false;
    }
  }
  // Every written column is converted (host input, through Arrow) or handed
  // over (device input) as a cudf column; a type cuDF cannot represent keeps
  // the write on the CPU sink, which handles it.
  if (inputType != nullptr && !isTypeSupportedByCudf(inputType)) {
    return false;
  }
  return true;
}

std::unique_ptr<DataSink> CudfHiveConnector::createDataSink(
    RowTypePtr inputType,
    ConnectorInsertTableHandlePtr connectorInsertTableHandle,
    ConnectorQueryCtx* connectorQueryCtx,
    CommitStrategy commitStrategy) {
  // A CudfHiveInsertTableHandle goes straight to the cuDF writer.
  if (auto cudfHandle =
          std::dynamic_pointer_cast<const CudfHiveInsertTableHandle>(
              connectorInsertTableHandle)) {
    return std::make_unique<CudfHiveDataSink>(
        std::move(inputType),
        std::move(cudfHandle),
        connectorQueryCtx,
        commitStrategy,
        cudfHiveConfig_);
  }
  if (!canUseCudfDataSink(connectorInsertTableHandle, inputType)) {
    VLOG(1) << "cuDF Hive connector: CPU HiveDataSink for "
            << (connectorInsertTableHandle != nullptr
                    ? connectorInsertTableHandle->toString()
                    : std::string("null insert handle"));
    return HiveConnector::createDataSink(
        std::move(inputType),
        std::move(connectorInsertTableHandle),
        connectorQueryCtx,
        commitStrategy);
  }
  auto hiveHandle = std::dynamic_pointer_cast<const HiveInsertTableHandle>(
      connectorInsertTableHandle);
  VELOX_CHECK_NOT_NULL(hiveHandle);
  std::vector<std::shared_ptr<const CudfHiveColumnHandle>> columns;
  columns.reserve(hiveHandle->inputColumns().size());
  for (const auto& column : hiveHandle->inputColumns()) {
    columns.push_back(
        std::make_shared<const CudfHiveColumnHandle>(
            makeCudfColumnHandle(column->name(), column->dataType())));
  }
  const auto& location = hiveHandle->locationHandle();
  // Patch 31b: name the file like the CPU sink does
  // (<taskId>_<driverId>_<planNodeId>_<uuid>.parquet, i.e. starting with the
  // Presto query id) so the coordinator's rollback of a failed or cancelled
  // query recognises and removes it; a user-provided target file name wins.
  std::string targetFileName = location->targetFileName();
  if (targetFileName.empty()) {
    const auto& generator = hiveHandle->fileNameGenerator();
    if (generator != nullptr) {
      targetFileName = generator
                           ->gen(
                               std::nullopt,
                               hiveHandle,
                               *connectorQueryCtx,
                               0 /*maxNumBuckets, unused without bucket*/,
                               false /*commitRequired*/)
                           .first;
    } else {
      targetFileName = fmt::format(
          "{}_{}_{}_{}.parquet",
          connectorQueryCtx->taskId(),
          connectorQueryCtx->driverId(),
          connectorQueryCtx->planNodeId(),
          boost::lexical_cast<std::string>(boost::uuids::random_generator()()));
    }
  }
  auto cudfLocation = std::make_shared<LocationHandle>(
      location->targetPath(),
      location->tableType() == HiveLocationHandle::TableType::kNew
          ? LocationHandle::TableType::kNew
          : LocationHandle::TableType::kExisting,
      targetFileName,
      location->writePath());
  auto cudfHandle = std::make_shared<CudfHiveInsertTableHandle>(
      std::move(columns),
      std::move(cudfLocation),
      hiveHandle->compressionKind(),
      hiveHandle->serdeParameters());
  VLOG(1) << "cuDF Hive connector: GPU Parquet writer for "
          << cudfHandle->toString();
  return std::make_unique<CudfHiveDataSink>(
      std::move(inputType),
      std::move(cudfHandle),
      connectorQueryCtx,
      commitStrategy,
      cudfHiveConfig_);
}

std::shared_ptr<Connector> CudfHiveConnectorFactory::newConnector(
    const std::string& id,
    std::shared_ptr<const facebook::velox::config::ConfigBase> config,
    folly::Executor* ioExecutor,
    folly::Executor* cpuExecutor) {
  return std::make_shared<CudfHiveConnector>(id, config, ioExecutor);
}

} // namespace facebook::velox::cudf_velox::connector::hive
