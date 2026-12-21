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

#include <folly/CppAttributes.h>
#include <string>
#include <vector>

#include "velox/dwio/common/ScanSpec.h"
#include "velox/dwio/common/TypeWithId.h"
#include "velox/dwio/parquet/reader/ParquetTypeWithId.h"

namespace facebook::velox::wave {

/// A column of a Parquet file schema.
struct ParquetColumn {
  const parquet::ParquetTypeWithId* type{nullptr};
  /// Index of the parent in ParquetSchema::columns(), -1 for the root.
  int32_t parent{-1};
  /// Indices of the children in ParquetSchema::columns().
  std::vector<int32_t> children;

  bool isLeaf() const {
    return children.empty();
  }
};

/// The leaf column chunks that a scan reads in each row group and the streams
/// that it makes from them. The same for all row groups of a file.
struct ParquetStreamPlan {
  /// A leaf column to read.
  struct Leaf {
    /// Index of the leaf in ParquetSchema::columns().
    int32_t column;
  };

  std::vector<Leaf> leaves;
  /// The streams to make. The id of a stream is the index of its column in
  /// ParquetSchema::columns().
  std::vector<uint32_t> streamIds;
};

/// The columns of the schema of a Parquet file and their streams. The columns
/// of the ParquetTypeWithId tree are numbered depth first, and
/// column i has stream i: the nulls of a struct, the lengths of an array or
/// map or the values of a scalar. The reader reads a row group laid out as
/// these streams. See ParquetDeviceChunk.
class ParquetSchema {
 public:
  /// 'fileType' is the ParquetTypeWithId tree of the file.
  explicit ParquetSchema(
      const std::shared_ptr<const dwio::common::TypeWithId>& fileType);

  const std::vector<ParquetColumn>& columns() const {
    return columns_;
  }

  /// Returns the index of the child 'name' of struct column 'column', -1 if
  /// it has no such child.
  int32_t child(int32_t column, const std::string& name) const;

  /// Appends the ids of the streams of column 'column' that the scan reads to
  /// 'streamIds'. 'scanSpec' selects the struct fields to read. nullptr
  /// selects all.
  void addStreamIds(
      int32_t column,
      const common::ScanSpec* FOLLY_NULLABLE scanSpec,
      std::vector<uint32_t>& streamIds) const;

  /// Returns the leaves that make the streams 'streamIds'. Throws if one is a
  /// struct, array or map.
  ParquetStreamPlan plan(const std::vector<uint32_t>& streamIds) const;

 private:
  // Adds 'type' and the columns below it with parent 'parent'. Returns the
  // index of the column.
  int32_t addColumn(const parquet::ParquetTypeWithId& type, int32_t parent);

  std::vector<ParquetColumn> columns_;
};

} // namespace facebook::velox::wave
