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

#include "velox/connectors/Connector.h"
#include "velox/core/PlanNode.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {

/// Says which values the rows of a table scan must hold to pass the filter
/// that sits directly above the scan in the plan. A scan may leave out any
/// row group in which no row holds such a value: the filter stays in the
/// plan and drops every row the scan still returns that does not pass, so
/// the hints never decide about a row, only about row groups without one.
///
/// The hints are taken from that filter on the worker and from nothing else,
/// so they are the filter's own values by construction. A top-level AND term
/// of the filter gives a hint when it is one of
///   column IN (constant, ...)      the call "in" with the column and either
///                                  one constant array or the constants
///   column = constant              the call "eq", under the function name
///                                  prefix of the engine or without it, in
///                                  either operand order
/// with a column the scan reads from the file as it is (a regular column
/// whose handle and table schema both give it the type VARCHAR or VARBINARY,
/// read whole, with no extraction and no post processing) and constants of
/// exactly that type, none of them NULL. Such a term is true only for a row
/// whose value in the column is not NULL and has the bytes of one of the
/// constants, and a row passes the filter only when every term is true.
/// Every other term (a NOT, an OR, a range, a cast or any other function of
/// the column, a list with a NULL or without a value, a list longer than the
/// limit) gives no hint and costs nothing.
struct KeySketchScanHints {
  /// The values of one column.
  struct Column {
    /// Name of the table column, as the scan's column handle gives it.
    std::string name;
    /// KeySketch::hash() of every value. Never empty.
    std::vector<uint64_t> literalHashes;
  };

  /// No more conjuncts than this give a hint, to bound the work per split.
  static constexpr size_t kMaxColumns = 8;

  /// A row passes the filter only when, for every one of these, its value
  /// in the column is one of the column's values. Never empty.
  std::vector<Column> columns;

  /// Returns the hints 'filter' gives for the table scan that is its source,
  /// or nullptr when it gives none or its source is no table scan. A conjunct
  /// with more than 'maxLiterals' values gives none.
  static std::shared_ptr<const KeySketchScanHints>
  fromFilter(const core::FilterNode& filter, size_t maxLiterals);

  /// Records the hints 'filter' gives for 'scan', its source, for the data
  /// sources of that scan in the task 'task' named 'taskId' to find. Called
  /// for every driver of the scan's pipeline before the driver runs; all but
  /// the first call for a task return at once. 'task' identifies the task;
  /// neither it nor the table handle of 'scan' is kept alive. A filter whose
  /// source is not 'scan', and a filter the extraction fails on, record that
  /// the scan has no hints. Never throws for the filter's sake.
  static void publish(
      const std::string& taskId,
      const std::shared_ptr<const void>& task,
      const core::TableScanNode& scan,
      const core::FilterNode& filter,
      size_t maxLiterals);

  /// Returns the hints published for the table scan 'scanNodeId' of the task
  /// 'taskId', or nullptr: when there are none, when the task is gone, or
  /// when they were published for a scan of another table handle than
  /// 'tableHandle'.
  ///
  /// The caller is trusted to be a data source of the task 'taskId': the
  /// lookup cannot tell which task asks. It relies on task ids naming one
  /// live task at a time and on every task having plan nodes of its own, as
  /// in Presto, where each task converts its own plan fragment. Two live
  /// tasks of one id that share one TableScanNode object under different
  /// filters would get the hints of whichever published last; only a test
  /// that reuses plan nodes under one task id can build that.
  static std::shared_ptr<const KeySketchScanHints> find(
      const std::string& taskId,
      const core::PlanNodeId& scanNodeId,
      const velox::connector::ConnectorTableHandle* tableHandle);
};

} // namespace facebook::velox::cudf_velox::connector::hive
