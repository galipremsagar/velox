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

#include "velox/experimental/cudf/connectors/hive/CudfHiveConfig.h"
#include "velox/experimental/cudf/connectors/hive/CudfTableScanSupport.h"
#include "velox/experimental/cudf/connectors/hive/ParquetKeySketchBuilder.h"

#include "velox/connectors/hive/HiveConnector.h"

#include <cudf/io/parquet.hpp>
#include <cudf/io/types.hpp>
#include <cudf/types.hpp>

#include <optional>
#include <string>

namespace facebook::velox::cudf_velox::connector::hive {

using namespace facebook::velox::connector;
using namespace facebook::velox::config;

class CudfHiveConnector final
    : public ::facebook::velox::connector::hive::HiveConnector,
      public CudfTableScanSupport {
 public:
  CudfHiveConnector(
      const std::string& id,
      std::shared_ptr<const ConfigBase> config,
      folly::Executor* executor);

  /// Stops the builds of key sketches and waits for the ones that run: they
  /// read through this connector's sources.
  ~CudfHiveConnector() override;

  /// The plain Hive cuDF reader only reads columns stored in the Parquet
  /// file; unlike the Delta and Iceberg cuDF readers it does not synthesize
  /// partition or info column values. Unsupported scans have:
  ///  - An output column whose handle is not a regular (file) column, e.g. a
  ///    partition key or a synthesized column such as $path.
  ///  - A subfield or remaining filter on a column that is neither a data
  ///    column nor a regular output column. Presto's Hive connector sends no
  ///    handles for filter-only columns, so a filter-only partition column is
  ///    only recognizable as a name missing from dataColumns. The coordinator
  ///    usually enforces partition filters by pruning, but e.g.
  ///    `part = 'a' OR x > 5` reaches the worker.
  ///  - Patch 42: a pushed-down filter, of the handle or extracted from its
  ///    remaining filter, that the cuDF AST conversion does not handle
  ///    (isSubfieldFilterSupportedByCudf), one on a nested field, or one that
  ///    inspects the value of a TIMESTAMP WITH TIME ZONE column. A filter on
  ///    a partition key is tested per split and needs none of this.
  ///  - Patch 42 / Patch 126: a remaining filter that, folded the way
  ///    CudfHiveDataSource folds it under the session's QueryConfig
  ///    ('sessionConfig'), references no column or holds a conjunct the GPU
  ///    cannot evaluate as the CPU would (remainingFilterCpuReason(): a
  ///    function without a cuDF evaluator such as three-argument strpos or
  ///    levenshtein_distance, a try() over a node that may raise, a CAST from
  ///    VARCHAR beside another argument of the same call, legacy_cast or
  ///    cast_string_to_floating_point_lenient_inf_nan on, a cast from
  ///    TIMESTAMP to VARCHAR, a cast between TIMESTAMP and DATE or a
  ///    time-zone-sensitive date_trunc under
  ///    adjust_timestamp_to_session_timezone with a session zone, a cast to or
  ///    from TIMESTAMP WITH TIME ZONE under a zone or setting the GPU does not
  ///    apply). The CPU HiveDataSource evaluates these with the session's
  ///    settings. The hazards the casts pose are of config fidelity, not of
  ///    missing kernels: with the whole QueryConfig in hand the session gates
  ///    judge them exactly, so the casts from VARCHAR and from TIMESTAMP to
  ///    VARCHAR Patch 42 refused by their text alone run in the reader
  ///    (cudf.scan_remaining_filter_casts_enabled=false restores the Patch 42
  ///    texts and routing).
  std::optional<std::string> unsupportedGpuScanReason(
      const ConnectorTableHandlePtr& tableHandle,
      const ColumnHandleMap& assignments,
      const core::QueryConfig& sessionConfig =
          core::QueryConfig{{}}) const override;

  /// Patch 151: the type the cuDF Parquet reader gives TIMESTAMP columns
  /// under 'session' when small splits are read by the Velox CPU reader
  /// (cudf.hive.small-split-cpu-read) and their rows may leave the data
  /// source as host batches (cudf.hive.small-split-cpu-read-coalesce);
  /// std::nullopt when either is off.
  std::optional<cudf::type_id> hostBatchTimestampType(
      const config::ConfigBase* session) const override;

  /// With cudf.hive.key-sketch-enabled: records the values 'filter' asks of
  /// the columns of 'scan' (KeySketchScanHints), for the data sources of the
  /// scan to rule out row groups with.
  void noteFilterAboveScan(
      const core::TableScanNode& scan,
      const core::FilterNode& filter,
      const std::shared_ptr<const void>& task,
      const std::string& taskId,
      const config::ConfigBase* session) const override;

  std::unique_ptr<DataSource> createDataSource(
      const RowTypePtr& outputType,
      const ConnectorTableHandlePtr& tableHandle,
      const ColumnHandleMap& columnHandles,
      ConnectorQueryCtx* connectorQueryCtx) override final;

  bool canAddDynamicFilter() const override {
    return false;
  }

  bool supportsSplitPreload() const override {
    return true;
  }

  /// Patch 31: Parquet writes the GPU writer supports go to CudfHiveDataSink
  /// (cuDF Parquet writer), everything else to the CPU HiveDataSink.
  std::unique_ptr<DataSink> createDataSink(
      RowTypePtr inputType,
      ConnectorInsertTableHandlePtr connectorInsertTableHandle,
      ConnectorQueryCtx* connectorQueryCtx,
      CommitStrategy commitStrategy) override;

  /// Patch 31: true when 'handle' is a write this connector routes to the cuDF
  /// Parquet writer: cuDF registered and 'cudf.hive.table-writer-enabled',
  /// Hive Parquet table, unpartitioned, unbucketed, no CPU writer options, no
  /// ensureFiles, local-file write and target locations, compression NONE /
  /// SNAPPY / LZ4 / ZSTD or unset, and every written column ('inputType',
  /// the target columns in target order; may be null to skip the type check)
  /// representable in cuDF. A CudfHiveInsertTableHandle always qualifies
  /// (nothing else can serve it). The GPU operator adapter
  /// (TableWriterAdapter) asks the same question before letting
  /// device-resident batches reach exec::TableWriter, so both sides always
  /// agree.
  bool canUseCudfDataSink(
      const ConnectorInsertTableHandlePtr& handle,
      const RowTypePtr& inputType) const;

 protected:
  // TODO (dm): rename parquetconfig
  const std::shared_ptr<CudfHiveConfig> cudfHiveConfig_;

 private:
  // Builds the key sketches the scans of this connector find missing, on the
  // connector's I/O executor. Idle unless cudf.hive.key-sketch-enabled is on
  // for a scan with a qualifying filter above it.
  const std::shared_ptr<ParquetKeySketchBuilder> keySketchBuilder_;
};

class CudfHiveConnectorFactory
    : public ::facebook::velox::connector::hive::HiveConnectorFactory {
 public:
  CudfHiveConnectorFactory()
      : ::facebook::velox::connector::hive::HiveConnectorFactory() {}

  explicit CudfHiveConnectorFactory(const char* connectorName)
      : ::facebook::velox::connector::hive::HiveConnectorFactory(
            connectorName) {}

  std::shared_ptr<Connector> newConnector(
      const std::string& id,
      std::shared_ptr<const ConfigBase> config,
      folly::Executor* ioExecutor = nullptr,
      folly::Executor* cpuExecutor = nullptr) override;
};

} // namespace facebook::velox::cudf_velox::connector::hive
