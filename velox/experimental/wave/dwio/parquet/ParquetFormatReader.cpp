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

#include "velox/experimental/wave/dwio/parquet/ParquetFormatReader.h"

#include <algorithm>

#include "velox/experimental/wave/dwio/StructColumnReader.h"

namespace facebook::velox::wave {

std::unique_ptr<FormatSlot> ParquetFormatParams::makeSlot(
    const std::shared_ptr<const dwio::common::TypeWithId>& type,
    const velox::common::ScanSpec& scanSpec,
    OperandId /*operand*/) {
  auto slot = std::make_unique<ParquetSlot>();
  if (column_ >= 0) {
    slot->streamId = static_cast<uint32_t>(column_);
  }
  const auto kind = type->type()->kind();
  if (kind == TypeKind::ROW) {
    // The struct has no nulls stream in a row group.
    slot->role = ColumnRole::kStructNulls;
    return slot;
  }
  slot->kind = static_cast<WaveTypeKind>(kind);
  slot->filter = scanSpec.filter();
  // The column is not in the file.
  slot->nullIfMissing = true;
  return slot;
}

std::optional<StreamBytes> ParquetFormatParams::stripeStream(
    const ParquetSlot& slot) {
  std::optional<StreamBytes> stream;
  if (slot.streamId.has_value()) {
    stream = stripe_->stream(*slot.streamId);
  }
  if (stream || !slot.nullIfMissing) {
    return stream;
  }
  // A stream of 0 rows has no chunks. 1 row makes a chunk that is never read.
  const int32_t numRows = std::max<int32_t>(1, stripe_->numRows);
  // The nodes read no bytes. The padding is readable.
  const auto& bytes = stripe_->nullStreams.emplace_back(
      static_cast<size_t>(HostStripe::kStreamPadding), '\0');
  return StreamBytes{
      .data = std::string_view(bytes.data(), 0),
      .encoded = std::make_shared<const EncodedStream>(EncodedStream::allNull(
          EncodedStream::nullDataType(static_cast<TypeKind>(slot.kind)),
          /*isNulls=*/false,
          numRows))};
}

void ParquetFormatParams::bindSlot(
    const FormatSlot& slot,
    std::vector<const FormatData*> levels,
    const FormatData* /*nestedLengths*/,
    std::unique_ptr<FormatData>& data) {
  VELOX_CHECK_NOT_NULL(stripe_);
  const auto& parquetSlot = static_cast<const ParquetSlot&>(slot);
  if (!data) {
    data = std::make_unique<EncodedFormatData>(
        parquetSlot.kind,
        parquetSlot.filter,
        parquetSlot.role,
        /*isNested=*/false);
  }
  static_cast<EncodedFormatData&>(*data).bind(
      stripe_->numRows,
      stripeStream(parquetSlot),
      std::move(levels),
      std::nullopt,
      pool());
}

namespace {

class ParquetStructColumnReader : public StructColumnReader {
 public:
  ParquetStructColumnReader(
      const TypePtr& requestedType,
      const std::shared_ptr<const dwio::common::TypeWithId>& fileType,
      int32_t column,
      const ParquetSchema& schema,
      ParquetFormatParams& params,
      common::ScanSpec& scanSpec,
      Path& path,
      const DefinesMap& defines,
      bool isRoot)
      : StructColumnReader(
            requestedType,
            fileType,
            structOperand(defines, path, isRoot, params.isNested()),
            withColumn(params, column),
            scanSpec,
            isRoot),
        column_(column),
        schema_(schema),
        params_(params) {
    params.pushLevel(formatIndex_, LevelRule::kIfNulls);
    addChildren(scanSpec, path, defines);
    params.popLevel();
  }

 protected:
  std::unique_ptr<ColumnReader> makeChild(
      common::ScanSpec& childSpec,
      int32_t fileChildIdx,
      const TypePtr& requestedType,
      const std::shared_ptr<const dwio::common::TypeWithId>& fileType,
      Path& path,
      const DefinesMap& defines) override {
    const auto childColumn = column_ < 0 || fileChildIdx < 0
        ? -1
        : schema_.columns()[column_].children[fileChildIdx];
    return ParquetFormatReader::build(
        requestedType,
        fileType,
        childColumn,
        schema_,
        params_,
        childSpec,
        path,
        defines);
  }

 private:
  static ParquetFormatParams& withColumn(
      ParquetFormatParams& params,
      int32_t column) {
    params.setColumn(column);
    return params;
  }

  // Index of the struct in ParquetSchema::columns(), -1 if not in the file.
  const int32_t column_;
  const ParquetSchema& schema_;
  ParquetFormatParams& params_;
};

} // namespace

// static
std::unique_ptr<ColumnReader> ParquetFormatReader::build(
    const TypePtr& requestedType,
    const std::shared_ptr<const dwio::common::TypeWithId>& fileType,
    int32_t column,
    const ParquetSchema& schema,
    ParquetFormatParams& params,
    common::ScanSpec& scanSpec,
    std::vector<std::unique_ptr<common::Subfield::PathElement>>& path,
    const DefinesMap& defines,
    bool isRoot) {
  switch (fileType->type()->kind()) { // NOLINT(clang-diagnostic-switch-enum)
    case TypeKind::BOOLEAN:
    case TypeKind::TIMESTAMP:
    case TypeKind::HUGEINT:
    case TypeKind::TINYINT:
    case TypeKind::SMALLINT:
    case TypeKind::INTEGER:
    case TypeKind::BIGINT:
    case TypeKind::REAL:
    case TypeKind::DOUBLE:
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
      checkScalarType(*requestedType, *fileType->type(), scanSpec);
      params.setColumn(column);
      return std::make_unique<ColumnReader>(
          requestedType,
          fileType,
          ColumnReader::scalarOperand(defines, path, params),
          params,
          scanSpec);
    case TypeKind::ROW:
      if (isRoot) {
        return std::make_unique<ParquetStructColumnReader>(
            requestedType,
            fileType,
            column,
            schema,
            params,
            scanSpec,
            path,
            defines,
            isRoot);
      }
      [[fallthrough]];
    default:
      VELOX_NYI(
          "Parquet structs, arrays and maps are not supported in the Wave Parquet reader: {}",
          scanSpec.fieldName());
  }
}

} // namespace facebook::velox::wave
