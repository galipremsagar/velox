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

#include "velox/common/config/Config.h"
#include "velox/connectors/Connector.h"
#include "velox/core/PlanNode.h"
#include "velox/core/QueryCtx.h"

#include <cudf/types.hpp>

#include <memory>
#include <optional>
#include <string>

namespace facebook::velox::cudf_velox::connector::hive {

/// Implemented by every cuDF connector to say whether its cuDF reader can
/// produce a table scan.
///
/// The cuDF table scan adapter and the connector's createDataSource() must make
/// the same decision: a scan kept on the CPU runs as a CPU TableScan and needs
/// a CPU data source. Both call this one method so they cannot disagree.
class CudfTableScanSupport {
 public:
  virtual ~CudfTableScanSupport() = default;

  /// Returns why the cuDF reader cannot produce the scan, or std::nullopt when
  /// it can. The reason is logged when the scan falls back to the CPU.
  ///
  /// Patch 42 / Patch 126: 'sessionConfig' is the session's QueryConfig, the
  /// settings the cuDF Hive data source folds and compiles its remaining
  /// filter with (the session time zone, adjust_timestamp_to_session_timezone,
  /// legacy_cast, cast_string_to_floating_point_lenient_inf_nan, ...). The
  /// TableScan adapter passes the driver's QueryConfig whole and
  /// createDataSource() the one sessionQueryConfig() reads from its
  /// ConnectorQueryCtx (the same object, through
  /// ConnectorQueryCtx::queryConfig(); a context built without one falls back
  /// to the two settings it exposes), so both check the filter the data source
  /// would compile and reach the same answer.
  virtual std::optional<std::string> unsupportedGpuScanReason(
      const velox::connector::ConnectorTableHandlePtr& tableHandle,
      const velox::connector::ColumnHandleMap& assignments,
      const core::QueryConfig& sessionConfig = core::QueryConfig{{}}) const = 0;

  /// Patch 151: whether the data source of a scan of this connector may hand
  /// rows it read on the CPU on as host batches, to an operator that
  /// registered for them with ScanHostBatchConsumers
  /// (exec/CudfConversion.h), under the connector session properties
  /// 'session'. Returns the cuDF type the scan's own device batches carry
  /// TIMESTAMP columns in, which that operator exports the host batches in,
  /// or std::nullopt when the data source returns device batches only. The
  /// operator is placed behind the TableScan exactly when this returns a
  /// type.
  virtual std::optional<cudf::type_id> hostBatchTimestampType(
      const config::ConfigBase* /*session*/) const {
    return std::nullopt;
  }

  /// Tells the connector that the plan applies 'filter' directly to the rows
  /// of 'scan', a table scan of this connector that starts a pipeline of the
  /// task 'task' named 'taskId', under the connector session properties
  /// 'session'. Called by the cuDF driver adapter for every driver of that
  /// pipeline before the driver runs, so before a data source of the scan
  /// exists. A connector may use the filter to leave out data in which no
  /// row can pass it, and for nothing else: the filter stays in the plan and
  /// drops the rows. 'task' identifies the task and must not be kept alive.
  virtual void noteFilterAboveScan(
      const core::TableScanNode& /*scan*/,
      const core::FilterNode& /*filter*/,
      const std::shared_ptr<const void>& /*task*/,
      const std::string& /*taskId*/,
      const config::ConfigBase* /*session*/) const {}
};

/// Patch 126: the session QueryConfig of 'ctx' as the cuDF Hive connector and
/// data source judge and compile a remaining filter with: a copy of the
/// driver's whole QueryConfig when the context carries one
/// (ConnectorQueryCtx::queryConfig(), which
/// OperatorCtx::createConnectorQueryCtx() sets), otherwise one holding exactly
/// the two settings the context exposes, sessionTimezone() and
/// adjustTimestampToTimezone() (Patch 42's behaviour for a hand-built
/// context). The agreement contract above needs both decision points to see
/// the same settings: the TableScan adapter judges with the driver's whole
/// QueryConfig, so a data source whose context carries none is judged with
/// less than the plan was. Every context on the operator path carries one;
/// CudfHiveConnector::createDataSource() logs a context without one once.
core::QueryConfig sessionQueryConfig(
    const velox::connector::ConnectorQueryCtx& ctx);

/// Patch 126: the local QueryCtx the cuDF Hive connector (plan time) and the
/// cuDF Hive data source (split time) fold, extract and compile a remaining
/// filter with: a copy of 'sessionConfig' and defaults for nothing else. Both
/// build theirs from the same QueryConfig, so the two folds are identical and
/// the Patch 42 agreement holds by construction. The QueryCtx has no root
/// pool of its own that is allocated from; a fold allocates from an unnamed
/// leaf of the memory manager's default root, outside arbitration.
std::shared_ptr<core::QueryCtx> remainingFilterQueryCtx(
    const core::QueryConfig& sessionConfig);

} // namespace facebook::velox::cudf_velox::connector::hive
