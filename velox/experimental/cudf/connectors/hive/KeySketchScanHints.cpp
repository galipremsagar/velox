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

#include "velox/experimental/cudf/connectors/hive/KeySketchScanHints.h"

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/connectors/hive/ParquetKeySketch.h"

#include "velox/connectors/common/FileColumnHandle.h"
#include "velox/core/Expressions.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/ConstantVector.h"
#include "velox/vector/SimpleVector.h"

#include <glog/logging.h>

#include <exception>
#include <map>
#include <mutex>
#include <optional>
#include <utility>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {

// Adds the top-level AND terms of 'expr' to 'conjuncts': 'expr' itself when
// it is no AND.
void collectConjuncts(
    const core::TypedExprPtr& expr,
    std::vector<core::TypedExprPtr>& conjuncts) {
  if (expr->isCallKind() &&
      expr->asUnchecked<core::CallTypedExpr>()->name() == "and") {
    for (const auto& input : expr->inputs()) {
      collectConjuncts(input, conjuncts);
    }
    return;
  }
  conjuncts.push_back(expr);
}

// Whether a column of 'type' holds its values as the bytes the file stores:
// plain VARCHAR or VARBINARY, not a type that only shares their kind (JSON
// and the like, which compare by other rules).
bool isKeyType(const TypePtr& type) {
  return *type == *VARCHAR() || *type == *VARBINARY();
}

// The table column 'expr' names when 'expr' is an output column of 'scan'
// that the scan reads from the file unchanged, else null.
const velox::connector::FileColumnHandle* keyColumn(
    const core::ITypedExpr& expr,
    const core::TableScanNode& scan) {
  if (!expr.isFieldAccessKind()) {
    return nullptr;
  }
  const auto* field = expr.asUnchecked<core::FieldAccessTypedExpr>();
  // A field of a struct column is not a column.
  if (!field->isInputColumn() || !isKeyType(field->type())) {
    return nullptr;
  }
  const auto it = scan.assignments().find(field->name());
  if (it == scan.assignments().end()) {
    return nullptr;
  }
  const auto* handle =
      dynamic_cast<const velox::connector::FileColumnHandle*>(
          it->second.get());
  if (handle == nullptr ||
      handle->columnType() !=
          velox::connector::FileColumnHandle::ColumnType::kRegular ||
      handle->dataType() == nullptr || handle->schemaType() == nullptr) {
    return nullptr;
  }
  // The filter sees the column as the scan outputs it. That is the file's
  // value only when the handle asks for the column whole, in the type the
  // table declares, and changes nothing after the read.
  if (!(*handle->dataType() == *field->type()) ||
      !(*handle->schemaType() == *field->type()) ||
      !handle->requiredSubfields().empty() || !handle->extractions().empty() ||
      handle->postProcessor()) {
    return nullptr;
  }
  return handle;
}

// The bytes of 'expr' when it is a constant of 'type' that is not NULL.
std::optional<std::string> literalBytes(
    const core::ITypedExpr& expr,
    const TypePtr& type) {
  if (!expr.isConstantKind()) {
    return std::nullopt;
  }
  const auto* constant = expr.asUnchecked<core::ConstantTypedExpr>();
  if (!(*constant->type() == *type) || constant->isNull()) {
    return std::nullopt;
  }
  if (constant->hasValueVector()) {
    const auto* values =
        constant->valueVector()->as<SimpleVector<StringView>>();
    if (values == nullptr) {
      return std::nullopt;
    }
    const auto value = values->valueAt(0);
    return std::string(value.data(), value.size());
  }
  if (constant->value().kind() != type->kind()) {
    return std::nullopt;
  }
  return type->kind() == TypeKind::VARCHAR
      ? constant->value().value<TypeKind::VARCHAR>()
      : constant->value().value<TypeKind::VARBINARY>();
}

// Appends the bytes of the elements of the constant array 'expr' to
// 'literals'. Returns false unless 'expr' is a constant array of 'type'
// elements that is not NULL and has no NULL element. The plan conversion of
// the worker gives the array as a vector, a plan built from SQL text as a
// Variant.
bool arrayLiteralBytes(
    const core::ITypedExpr& expr,
    const TypePtr& type,
    std::vector<std::string>& literals) {
  if (!expr.isConstantKind() || !expr.type()->isArray() ||
      !(*expr.type()->childAt(0) == *type)) {
    return false;
  }
  const auto* constant = expr.asUnchecked<core::ConstantTypedExpr>();
  if (constant->isNull()) {
    return false;
  }
  if (!constant->hasValueVector()) {
    const auto& value = constant->value();
    if (value.kind() != TypeKind::ARRAY) {
      return false;
    }
    for (const auto& element : value.array()) {
      if (element.isNull() || element.kind() != type->kind()) {
        return false;
      }
      literals.push_back(
          type->kind() == TypeKind::VARCHAR
              ? element.value<TypeKind::VARCHAR>()
              : element.value<TypeKind::VARBINARY>());
    }
    return true;
  }
  const auto* wrapper =
      constant->valueVector()->as<ConstantVector<ComplexType>>();
  if (wrapper == nullptr || wrapper->valueVector() == nullptr) {
    return false;
  }
  const auto* array = wrapper->valueVector()->as<ArrayVector>();
  if (array == nullptr || array->elements() == nullptr) {
    return false;
  }
  const auto* elements = array->elements()->as<SimpleVector<StringView>>();
  if (elements == nullptr) {
    return false;
  }
  const auto offset = array->offsetAt(wrapper->index());
  const auto size = array->sizeAt(wrapper->index());
  for (vector_size_t i = offset; i < offset + size; ++i) {
    if (elements->isNullAt(i)) {
      return false;
    }
    const auto value = elements->valueAt(i);
    literals.emplace_back(value.data(), value.size());
  }
  return true;
}

// Whether 'name' is the equality function of the engine: as the tests name
// it, or under the prefix the worker registers its functions with.
bool isEqualityName(const std::string& name) {
  static const std::string kName{"eq"};
  if (name == kName) {
    return true;
  }
  const auto& prefix = CudfConfig::getInstance().functionNamePrefix;
  return !prefix.empty() && name.size() == prefix.size() + kName.size() &&
      name.compare(0, prefix.size(), prefix) == 0 &&
      name.compare(prefix.size(), kName.size(), kName) == 0;
}

// The hint 'conjunct' gives for 'scan', if any.
std::optional<KeySketchScanHints::Column> columnHint(
    const core::ITypedExpr& conjunct,
    const core::TableScanNode& scan,
    size_t maxLiterals) {
  if (!conjunct.isCallKind()) {
    return std::nullopt;
  }
  const auto* call = conjunct.asUnchecked<core::CallTypedExpr>();
  const auto& inputs = call->inputs();
  const velox::connector::FileColumnHandle* column{nullptr};
  std::vector<std::string> literals;
  if (call->name() == "in") {
    if (inputs.size() < 2) {
      return std::nullopt;
    }
    column = keyColumn(*inputs[0], scan);
    if (column == nullptr) {
      return std::nullopt;
    }
    const auto& type = inputs[0]->type();
    if (inputs.size() == 2 && inputs[1]->type()->isArray()) {
      if (!arrayLiteralBytes(*inputs[1], type, literals)) {
        return std::nullopt;
      }
    } else {
      for (size_t i = 1; i < inputs.size(); ++i) {
        auto literal = literalBytes(*inputs[i], type);
        if (!literal.has_value()) {
          return std::nullopt;
        }
        literals.push_back(std::move(*literal));
      }
    }
  } else if (isEqualityName(call->name())) {
    if (inputs.size() != 2) {
      return std::nullopt;
    }
    const bool columnFirst = inputs[0]->isFieldAccessKind();
    const auto& columnExpr = inputs[columnFirst ? 0 : 1];
    column = keyColumn(*columnExpr, scan);
    if (column == nullptr) {
      return std::nullopt;
    }
    auto literal =
        literalBytes(*inputs[columnFirst ? 1 : 0], columnExpr->type());
    if (!literal.has_value()) {
      return std::nullopt;
    }
    literals.push_back(std::move(*literal));
  } else {
    return std::nullopt;
  }
  // A list without a value passes no row; it is left to the filter.
  if (literals.empty() || literals.size() > maxLiterals) {
    return std::nullopt;
  }
  KeySketchScanHints::Column hint;
  hint.name = column->name();
  hint.literalHashes.reserve(literals.size());
  for (const auto& literal : literals) {
    hint.literalHashes.push_back(KeySketch::hash(literal));
  }
  return hint;
}

// The hints of the table scans of the tasks that run, by task and scan.
// Never destroyed: data sources may look hints up while the process exits.
class PublishedHints {
 public:
  using Key = std::pair<std::string, core::PlanNodeId>;

  static PublishedHints& instance() {
    static auto* const published = new PublishedHints();
    return *published;
  }

  // Whether 'task' has published for 'key', with or without hints.
  bool has(const Key& key, const std::shared_ptr<const void>& task) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(key);
    // The same task object: neither owner comes before the other. No
    // reference to the entry's task is taken, so that a task never ends
    // under this mutex.
    return it != entries_.end() && !it->second.task.owner_before(task) &&
        !task.owner_before(it->second.task);
  }

  void put(
      const Key& key,
      const std::shared_ptr<const void>& task,
      const velox::connector::ConnectorTableHandlePtr& tableHandle,
      std::shared_ptr<const KeySketchScanHints> hints) {
    std::lock_guard<std::mutex> lock(mutex_);
    // The entries of the tasks that are gone, here, so that the table holds
    // little more than the scans of the tasks that run.
    std::erase_if(entries_, [](const auto& entry) {
      return entry.second.task.expired();
    });
    entries_.insert_or_assign(
        key,
        Entry{
            .task = task,
            .tableHandle = tableHandle,
            .tableHandleAddress = tableHandle.get(),
            .hints = std::move(hints),
        });
  }

  std::shared_ptr<const KeySketchScanHints> find(
      const Key& key,
      const velox::connector::ConnectorTableHandle* tableHandle) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(key);
    if (it == entries_.end() || it->second.task.expired()) {
      return nullptr;
    }
    // A handle that is gone matches nothing, also not a later handle that
    // was given its address. A handle that is still there and has the
    // address of the caller's handle is the caller's handle.
    if (it->second.tableHandle.expired() ||
        it->second.tableHandleAddress != tableHandle) {
      return nullptr;
    }
    return it->second.hints;
  }

 private:
  struct Entry {
    // The task the entry was published for. A later task of the same name
    // publishes again before any of its data sources looks.
    std::weak_ptr<const void> task;
    // The table handle of the scan the hints are for and its address. Not
    // kept alive: the handle and the constants of its filters belong to the
    // plan of the task, whose memory may go with the task.
    std::weak_ptr<const velox::connector::ConnectorTableHandle> tableHandle;
    const velox::connector::ConnectorTableHandle* tableHandleAddress{nullptr};
    // Null when the scan has no hints.
    std::shared_ptr<const KeySketchScanHints> hints;
  };

  std::mutex mutex_;
  std::map<Key, Entry> entries_;
};

} // namespace

std::shared_ptr<const KeySketchScanHints> KeySketchScanHints::fromFilter(
    const core::FilterNode& filter,
    size_t maxLiterals) {
  if (filter.sources().size() != 1 || filter.filter() == nullptr) {
    return nullptr;
  }
  const auto* scan =
      dynamic_cast<const core::TableScanNode*>(filter.sources()[0].get());
  if (scan == nullptr) {
    return nullptr;
  }
  std::vector<core::TypedExprPtr> conjuncts;
  collectConjuncts(filter.filter(), conjuncts);
  auto hints = std::make_shared<KeySketchScanHints>();
  for (const auto& conjunct : conjuncts) {
    if (hints->columns.size() == kMaxColumns) {
      break;
    }
    if (auto hint = columnHint(*conjunct, *scan, maxLiterals)) {
      hints->columns.push_back(std::move(*hint));
    }
  }
  if (hints->columns.empty()) {
    return nullptr;
  }
  return hints;
}

void KeySketchScanHints::publish(
    const std::string& taskId,
    const std::shared_ptr<const void>& task,
    const core::TableScanNode& scan,
    const core::FilterNode& filter,
    size_t maxLiterals) {
  if (task == nullptr) {
    return;
  }
  auto& published = PublishedHints::instance();
  const PublishedHints::Key key{taskId, scan.id()};
  if (published.has(key, task)) {
    return;
  }
  // Only a filter of the scan's own rows counts: a filter further up sees
  // rows that another node has already changed.
  std::shared_ptr<const KeySketchScanHints> hints;
  if (filter.sources().size() == 1 && filter.sources()[0].get() == &scan) {
    try {
      hints = fromFilter(filter, maxLiterals);
    } catch (const std::exception& e) {
      // A filter in a form the extraction does not handle gives no hints.
      // The scan then reads as it does without key sketches, where an error
      // from here would fail the query while its driver is created.
      LOG_FIRST_N(WARNING, 1)
          << "cuDF table scan: no key sketch hints from the filter above scan "
          << scan.id() << " of task " << taskId << ": " << e.what();
    }
  }
  // Also without hints: an entry of an earlier task of the same name must
  // not be found by this one, and the next driver need not look again.
  published.put(key, task, scan.tableHandle(), std::move(hints));
}

std::shared_ptr<const KeySketchScanHints> KeySketchScanHints::find(
    const std::string& taskId,
    const core::PlanNodeId& scanNodeId,
    const velox::connector::ConnectorTableHandle* tableHandle) {
  return PublishedHints::instance().find({taskId, scanNodeId}, tableHandle);
}

} // namespace facebook::velox::cudf_velox::connector::hive
