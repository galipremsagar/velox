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

#include <optional>

#include "velox/experimental/wave/dwio/ColumnReader.h"
#include "velox/experimental/wave/dwio/EncodedFormatData.h"
#include "velox/experimental/wave/dwio/HostStripe.h"
#include "velox/experimental/wave/dwio/parquet/ParquetSchema.h"
#include "velox/type/Subfield.h"

namespace facebook::velox::wave {

/// FormatSlot of a column of a Parquet file: its stream in the row groups,
/// see ParquetSchema, and what a row group without the stream has.
struct ParquetSlot : public FormatSlot {
  ColumnRole role{ColumnRole::kValues};
  /// Type of the values of a kValues column.
  WaveTypeKind kind{WaveTypeKind::UNKNOWN};
  const common::Filter* filter{nullptr};
  /// The stream of the column, nullopt for a column that is not in the file.
  std::optional<uint32_t> streamId;
  /// True if a row group without the stream has a stream made on the host
  /// where all values are null. False if the FormatData then has no rows,
  /// e.g. the nulls of the root struct.
  bool nullIfMissing{false};
};

/// Makes the slots of a Parquet reader tree and binds them to row groups.
class ParquetFormatParams : public FormatParams {
 public:
  /// Makes the slots of a tree.
  ParquetFormatParams(
      memory::MemoryPool& pool,
      dwio::common::ColumnRuntimeStats& stats)
      : FormatParams(pool, stats) {}

  /// Binds the slots of a tree to the streams of a row group in 'stripe'.
  ParquetFormatParams(
      memory::MemoryPool& pool,
      dwio::common::ColumnRuntimeStats& stats,
      HostStripe& stripe)
      : FormatParams(pool, stats), stripe_(&stripe) {}

  /// Sets the index in ParquetSchema::columns() of the column of the next
  /// addSlot(). -1 for a column that is not in the file. Its rows are null.
  void setColumn(int32_t column) {
    column_ = column;
  }

  void bindSlot(
      const FormatSlot& slot,
      std::vector<const FormatData*> levels,
      const FormatData* nestedLengths,
      std::unique_ptr<FormatData>& data) override;

 protected:
  std::unique_ptr<FormatSlot> makeSlot(
      const std::shared_ptr<const dwio::common::TypeWithId>& type,
      const velox::common::ScanSpec& scanSpec,
      OperandId operand) override;

 private:
  // Returns the stream of 'slot' in the row group, or a stream made on the
  // host where all rows are null for a column without it.
  std::optional<StreamBytes> stripeStream(const ParquetSlot& slot);

  HostStripe* const stripe_{nullptr};
  // Column of the next addSlot(), -1 if not in the file.
  int32_t column_{-1};
};

class ParquetFormatReader {
 public:
  /// Makes the reader tree for the row groups of a file with 'schema'.
  /// 'column' is the index in ParquetSchema::columns() of the column of
  /// 'fileType', -1 for a column that is not in the file. Its rows are null.
  static std::unique_ptr<ColumnReader> build(
      const TypePtr& requestedType,
      const std::shared_ptr<const dwio::common::TypeWithId>& fileType,
      int32_t column,
      const ParquetSchema& schema,
      ParquetFormatParams& params,
      common::ScanSpec& scanSpec,
      std::vector<std::unique_ptr<common::Subfield::PathElement>>& path,
      const DefinesMap& defines,
      bool isRoot = false);
};

} // namespace facebook::velox::wave
