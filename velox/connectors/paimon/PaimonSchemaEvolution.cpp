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
#include "velox/connectors/paimon/PaimonSchemaEvolution.h"

#include <folly/container/F14Map.h>

namespace facebook::velox::connector::paimon {
namespace {

// Returns the rank of 'type' among the integer types from the narrowest, or
// nullopt for other types.
std::optional<int32_t> integerRank(const Type& type) {
  if (type == *TINYINT()) {
    return 0;
  }
  if (type == *SMALLINT()) {
    return 1;
  }
  if (type == *INTEGER()) {
    return 2;
  }
  if (type == *BIGINT()) {
    return 3;
  }
  return std::nullopt;
}

// Returns whether the readers of every file format read values of type 'from'
// as values of type 'to', which Paimon Java casts the same way: integer
// widening and REAL to DOUBLE.
bool widens(const Type& from, const Type& to) {
  const auto fromRank = integerRank(from);
  const auto toRank = integerRank(to);
  if (fromRank.has_value() && toRank.has_value()) {
    return *fromRank < *toRank;
  }
  return from == *REAL() && to == *DOUBLE();
}

// Returns the indexes of the fields of a row by field ID, given the field IDs
// 'fieldId' of the row.
folly::F14FastMap<int32_t, column_index_t> fieldIndexes(
    const PaimonFieldId& fieldId) {
  folly::F14FastMap<int32_t, column_index_t> indexes;
  indexes.reserve(fieldId.children.size());
  for (column_index_t i = 0; i < fieldId.children.size(); ++i) {
    indexes.emplace(fieldId.children[i].id, i);
  }
  return indexes;
}

// Returns whether the scan of a row that 'spec' describes reads field 'name'.
// A scan gives the fields of a row that it does not read constant ScanSpecs. A
// null 'spec', or one without children, reads every field.
bool readsField(const common::ScanSpec* spec, const std::string& name) {
  if (spec == nullptr || spec->children().empty()) {
    return true;
  }
  const auto* child = spec->childByName(name);
  return child != nullptr && !child->isConstant();
}

// Returns the ScanSpec of child 'name' of 'spec': a field of a row, the
// elements of an array, or the keys or values of a map. Returns nullptr, which
// reads all of the child, if 'spec' is null or lacks the child.
const common::ScanSpec* childSpec(
    const common::ScanSpec* spec,
    const std::string& name) {
  return spec == nullptr ? nullptr : spec->childByName(name);
}

// Checks that readers can read the fields of 'tableType', with field IDs
// 'tableId', that 'spec' reads from a field of 'fileType', with field IDs
// 'fileId', of file 'filePath'. Fields of rows match by field ID, as in Paimon
// Java's SchemaEvolutionUtil. 'path' names the table field in errors.
void checkField(
    const std::string& path,
    const Type& tableType,
    const PaimonFieldId& tableId,
    const Type& fileType,
    const PaimonFieldId& fileId,
    const common::ScanSpec* spec,
    const std::string& filePath) {
  if (tableType.isRow() && fileType.isRow()) {
    const auto& tableRow = tableType.asRow();
    const auto fileFields = fieldIndexes(fileId);
    for (column_index_t i = 0; i < tableRow.size(); ++i) {
      const auto& name = tableRow.nameOf(i);
      if (!readsField(spec, name)) {
        continue;
      }
      const auto it = fileFields.find(tableId.children[i].id);
      if (it == fileFields.end()) {
        continue;
      }
      checkField(
          fmt::format("{}.{}", path, name),
          *tableRow.childAt(i),
          tableId.children[i],
          *fileType.childAt(it->second),
          fileId.children[it->second],
          childSpec(spec, name),
          filePath);
    }
    return;
  }
  if (tableType.isArray() && fileType.isArray()) {
    checkField(
        path + ".element",
        *tableType.childAt(0),
        tableId.children[0],
        *fileType.childAt(0),
        fileId.children[0],
        childSpec(spec, common::ScanSpec::kArrayElementsFieldName),
        filePath);
    return;
  }
  if (tableType.isMap() && fileType.isMap()) {
    // Paimon Java casts no map keys.
    const auto& tableKey = *tableType.childAt(0);
    const auto& fileKey = *fileType.childAt(0);
    if (tableKey != fileKey || tableId.children[0] != fileId.children[0]) {
      VELOX_USER_FAIL(
          "Cannot read a Paimon map whose key type changed: column {}, {} to "
          "{}, file {}",
          path,
          fileKey.toString(),
          tableKey.toString(),
          filePath);
    }
    checkField(
        path + ".value",
        *tableType.childAt(1),
        tableId.children[1],
        *fileType.childAt(1),
        fileId.children[1],
        childSpec(spec, common::ScanSpec::kMapValuesFieldName),
        filePath);
    return;
  }
  if (tableType == fileType || widens(fileType, tableType)) {
    return;
  }
  VELOX_NYI(
      "Paimon reader does not support this column type change yet: column "
      "{}, {} to {}, file {}",
      path,
      fileType.toString(),
      tableType.toString(),
      filePath);
}

} // namespace

PaimonSchemaEvolution::PaimonSchemaEvolution(
    const PaimonTableHandle& tableHandle,
    const PaimonDataFile& dataFile)
    : filePath_(dataFile.path) {
  if (!dataFile.schemaId.has_value() ||
      *dataFile.schemaId == tableHandle.schemaId()) {
    return;
  }
  const auto& schemas = tableHandle.schemas();
  const auto it = schemas.find(*dataFile.schemaId);
  VELOX_USER_CHECK(
      it != schemas.end(),
      "Paimon table handle lacks the schema of a data file: schema {}, "
      "file {}",
      *dataFile.schemaId,
      dataFile.path);
  // The table handle holds the current schema with the others.
  const auto& tableSchema = schemas.at(tableHandle.schemaId());
  const auto& [_, fileSchema] = *it;
  // Every ALTER TABLE makes a new schema, including those that change only
  // table options or comments. Such a schema has the columns of the table.
  if (*fileSchema.rowType == *tableSchema.rowType &&
      fileSchema.fieldIds == tableSchema.fieldIds) {
    return;
  }
  tableSchema_ = &tableSchema;
  fileSchema_ = &fileSchema;
  for (column_index_t i = 0; i < fileSchema.fieldIds.size(); ++i) {
    fileColumns_.emplace(fileSchema.fieldIds[i].id, i);
  }
}

void PaimonSchemaEvolution::checkColumns(
    const common::ScanSpec& scanSpec) const {
  if (!columnsChanged()) {
    return;
  }
  for (const auto& child : scanSpec.children()) {
    if (child->columnType() != common::ScanSpec::ColumnType::kRegular) {
      continue;
    }
    const auto& name = child->fieldName();
    const auto tableIndex = tableSchema_->rowType->getChildIdxIfExists(name);
    if (!tableIndex.has_value()) {
      continue;
    }
    const auto fileIndex = fileColumn(*tableIndex);
    if (!fileIndex.has_value()) {
      continue;
    }
    checkField(
        name,
        *tableSchema_->rowType->childAt(*tableIndex),
        tableSchema_->fieldIds[*tableIndex],
        *fileSchema_->rowType->childAt(*fileIndex),
        fileSchema_->fieldIds[*fileIndex],
        child.get(),
        filePath_);
  }
}

std::optional<column_index_t> PaimonSchemaEvolution::fileColumn(
    column_index_t tableColumn) const {
  const auto it = fileColumns_.find(tableSchema_->fieldIds[tableColumn].id);
  if (it == fileColumns_.end()) {
    return std::nullopt;
  }
  return it->second;
}

} // namespace facebook::velox::connector::paimon
