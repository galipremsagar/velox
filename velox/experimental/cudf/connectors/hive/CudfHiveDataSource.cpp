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
#include "velox/experimental/cudf/connectors/hive/CudfHiveConfig.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveConnectorSplit.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveDataSource.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveTableHandle.h"
#include "velox/experimental/cudf/connectors/hive/CudfRowGroupPruning.h"
#include "velox/experimental/cudf/connectors/hive/CudfTableScanSupport.h"
#include "velox/experimental/cudf/exec/CudfConversion.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/AstUtils.h"
#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"
#include "velox/experimental/cudf/expression/SubfieldFiltersToAst.h"
#include "velox/experimental/cudf/vector/CudfVector.h"
#include "velox/expression/Expr.h"

#include "velox/common/Casts.h"
#include "velox/common/io/IoStatisticsRuntimeStats.h"
#include "velox/common/time/Timer.h"
#include "velox/connectors/common/FileColumnHandle.h"
#include "velox/connectors/common/FileConnectorUtil.h"
#include "velox/connectors/common/FileSplitReader.h"
#include "velox/connectors/common/PartitionValue.h"
#include "velox/connectors/hive/FileHandle.h"
#include "velox/connectors/hive/HiveConfig.h"
#include "velox/connectors/hive/HiveConnectorSplit.h"
#include "velox/connectors/hive/HiveDataSource.h"
#include "velox/connectors/hive/TableHandle.h"
#include "velox/core/Expressions.h"
#include "velox/core/QueryCtx.h"
#include "velox/expression/ExprOptimizer.h"
#include "velox/functions/lib/string/StringImpl.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
#include "velox/type/Filter.h"
#include "velox/vector/FlatVector.h"

#include <cudf/aggregation.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <folly/futures/Future.h>

#include <algorithm>
#include <mutex>

#include <cuda_runtime_api.h>
#include <chrono>
#include <limits>
#include <numeric>
#include <span>
#include <utility>

namespace facebook::velox::cudf_velox::connector::hive {

using namespace facebook::velox::connector;
using namespace facebook::velox::connector::hive;

// Patch 117: see CudfHiveDataSource.h. The subfield filters are compared
// structurally (Filter::testingEquals), the remaining filter as a multiset of
// top-level conjuncts with the two sides of an equality interchangeable: a
// plan repeats one CTE's scan with its predicate in varying orders.
struct SharedScanKey {
  std::string queryId;
  std::string filePath;
  uint64_t start{0};
  uint64_t length{0};
  std::vector<std::string> readColumns;
  std::vector<std::string> outputColumns;
  std::vector<TypePtr> outputTypes;
  // The subfield filters by subfield text, in that order.
  std::vector<std::pair<std::string, std::unique_ptr<common::Filter>>>
      subfieldFilters;
  // The optimized remaining filter with its constants over Variants
  // (withoutConstantVectors()), or null.
  core::TypedExprPtr filter;

  // The scan's identity across the splits of the query: the part of the key
  // that does not name the split.
  std::string signature() const {
    std::string text = queryId;
    for (const auto& name : readColumns) {
      text += '|';
      text += name;
    }
    text += '#';
    for (const auto& name : outputColumns) {
      text += '|';
      text += name;
    }
    for (const auto& [subfield, subfieldFilter] : subfieldFilters) {
      text += '#';
      text += subfield;
      text += ':';
      text += subfieldFilter->toString();
    }
    text += '#';
    text += filter ? filter->toString() : std::string();
    return text;
  }
};

namespace {

std::optional<cudf::type_id> parquetIntegerType(
    const cudf::io::parquet::SchemaElement& schema) {
  using LogicalType = cudf::io::parquet::LogicalType;
  using ParquetType = cudf::io::parquet::Type;

  if (schema.logical_type.has_value()) {
    if (schema.logical_type->type != LogicalType::INTEGER) {
      return std::nullopt;
    }
    const auto isSigned = schema.logical_type->is_signed();
    switch (schema.logical_type->bit_width()) {
      case 8:
        return isSigned ? cudf::type_id::INT8 : cudf::type_id::UINT8;
      case 16:
        return isSigned ? cudf::type_id::INT16 : cudf::type_id::UINT16;
      case 32:
        return isSigned ? cudf::type_id::INT32 : cudf::type_id::UINT32;
      case 64:
        return isSigned ? cudf::type_id::INT64 : cudf::type_id::UINT64;
      default:
        VELOX_FAIL(
            "Invalid Parquet integer bit width: {}",
            schema.logical_type->bit_width());
    }
  }
  switch (schema.type) {
    case ParquetType::INT32:
      return cudf::type_id::INT32;
    case ParquetType::INT64:
      return cudf::type_id::INT64;
    default:
      return std::nullopt;
  }
}

std::optional<SubfieldFilterDecimalType> parquetDecimalType(
    const cudf::io::parquet::SchemaElement& schema) {
  using ParquetType = cudf::io::parquet::Type;

  if (!schema.logical_type.has_value() ||
      schema.logical_type->type != cudf::io::parquet::LogicalType::DECIMAL) {
    if (const auto integerType = parquetIntegerType(schema)) {
      return SubfieldFilterDecimalType{*integerType, 0};
    }
    return std::nullopt;
  }

  const auto scale = schema.decimal_scale;
  VELOX_CHECK_EQ(
      schema.logical_type->scale(),
      scale,
      "Parquet decimal logical type and schema element scales differ");
  auto decimalType = [&]() -> cudf::type_id {
    switch (schema.type) {
      case ParquetType::INT32:
        return cudf::type_id::DECIMAL32;
      case ParquetType::INT64:
        return cudf::type_id::DECIMAL64;
      case ParquetType::FIXED_LEN_BYTE_ARRAY:
        VELOX_CHECK_GT(
            schema.type_length,
            0,
            "Invalid fixed-length Parquet decimal width");
        if (std::cmp_less_equal(schema.type_length, sizeof(int32_t))) {
          return cudf::type_id::DECIMAL32;
        }
        if (std::cmp_less_equal(schema.type_length, sizeof(int64_t))) {
          return cudf::type_id::DECIMAL64;
        }
        if (std::cmp_less_equal(schema.type_length, sizeof(int128_t))) {
          return cudf::type_id::DECIMAL128;
        }
        VELOX_FAIL(
            "Unsupported fixed-length Parquet decimal width: {}",
            schema.type_length);
      case ParquetType::BYTE_ARRAY: {
        const auto precision = schema.logical_type->precision();
        VELOX_CHECK_GT(
            precision, 0, "Parquet decimal is missing a valid precision");
        VELOX_CHECK_LE(
            precision,
            LongDecimalType::kMaxPrecision,
            "Parquet decimal precision exceeds the maximum supported precision");
        if (precision <= std::numeric_limits<int32_t>::digits10) {
          return cudf::type_id::DECIMAL32;
        }
        if (precision <= std::numeric_limits<int64_t>::digits10) {
          return cudf::type_id::DECIMAL64;
        }
        return cudf::type_id::DECIMAL128;
      }
      default:
        VELOX_FAIL(
            "Unsupported physical Parquet type for decimal column: {}",
            static_cast<int32_t>(schema.type));
    }
  }();
  return SubfieldFilterDecimalType{decimalType, scale};
}

SubfieldFilterDecimalTypes parquetDecimalTypes(
    std::span<const cudf::io::parquet::SchemaElement> metadataSchema,
    const RowTypePtr& readerSchema,
    bool fileColumnNamesReadAsLowerCase) {
  VELOX_CHECK(
      !metadataSchema.empty(), "Cannot build a filter from an empty schema");

  SubfieldFilterDecimalTypes decimalTypes;
  for (const auto childIndex : metadataSchema.front().children_idx) {
    VELOX_CHECK_LT(
        childIndex,
        metadataSchema.size(),
        "Parquet schema child index out of range");
    const auto& child = metadataSchema[childIndex];
    const auto name = fileColumnNamesReadAsLowerCase
        ? functions::stringImpl::utf8StrToLowerCopy(child.name)
        : child.name;
    if (!readerSchema->containsChild(name)) {
      continue;
    }
    const auto& logicalType = readerSchema->findChild(name);
    if (logicalType->isDecimal()) {
      if (auto decimalType = parquetDecimalType(child)) {
        if (cudf::is_fixed_point(cudf::data_type{decimalType->type})) {
          const auto [_, tableScale] = getDecimalPrecisionScale(*logicalType);
          VELOX_CHECK_LE(
              decimalType->scale,
              tableScale,
              "Parquet decimal scale of '{}' exceeds the table scale",
              name);
        }
        decimalTypes.emplace(name, *decimalType);
      }
    }
  }
  return decimalTypes;
}

// Returns whether a constant-folded filter keeps every row. A null constant
// keeps none, matching SQL three-valued logic.
bool isTrueConstant(
    const core::ConstantTypedExpr& constant,
    memory::MemoryPool* pool) {
  VELOX_USER_CHECK_EQ(
      constant.type()->kind(),
      TypeKind::BOOLEAN,
      "Remaining filter must be a boolean expression: {}",
      constant.toString());
  return !constant.isNull() &&
      constant.toConstantVector(pool)->as<ConstantVector<bool>>()->valueAt(0);
}

// Returns whether a pushed-down filter accepts a partition key value, which
// is NULL when absent.
bool testPartitionKeyFilter(
    const common::Filter& filter,
    const TypePtr& type,
    const std::optional<std::string>& value,
    bool dateValueDaysSinceEpoch,
    bool timestampValueAsLocalTime) {
  if (!value.has_value()) {
    return filter.testNull();
  }
  return common::applyFilter(
      filter,
      ::facebook::velox::connector::PartitionValue::fromString(
          *value,
          *type,
          timestampValueAsLocalTime
              ? ::facebook::velox::connector::PartitionValue::TimestampMode::
                    kLocalTime
              : ::facebook::velox::connector::PartitionValue::TimestampMode::
                    kUtc,
          dateValueDaysSinceEpoch
              ? ::facebook::velox::connector::PartitionValue::DateMode::
                    kDaysSinceEpoch
              : ::facebook::velox::connector::PartitionValue::DateMode::
                    kIsoString));
}

namespace {
bool isEqualityCall(const core::TypedExprPtr& expr) {
  if (!expr->isCallKind() || expr->inputs().size() != 2) {
    return false;
  }
  const auto& name = expr->asUnchecked<core::CallTypedExpr>()->name();
  return name == "eq" ||
      (name.size() > 3 && name.compare(name.size() - 3, 3, ".eq") == 0);
}

bool sameConjunct(const core::TypedExprPtr& a, const core::TypedExprPtr& b) {
  if (*a == *b) {
    return true;
  }
  return isEqualityCall(a) && isEqualityCall(b) &&
      *a->inputs()[0] == *b->inputs()[1] && *a->inputs()[1] == *b->inputs()[0];
}

bool sameFilter(const core::TypedExprPtr& a, const core::TypedExprPtr& b) {
  if (a == nullptr || b == nullptr) {
    return a == nullptr && b == nullptr;
  }
  const auto conjunctsA =
      cudf_velox::ConjunctMaskedFilter::topLevelConjuncts(a);
  const auto conjunctsB =
      cudf_velox::ConjunctMaskedFilter::topLevelConjuncts(b);
  if (conjunctsA.size() != conjunctsB.size()) {
    return false;
  }
  std::vector<bool> matched(conjunctsB.size(), false);
  for (const auto& conjunct : conjunctsA) {
    bool found = false;
    for (std::size_t i = 0; i < conjunctsB.size(); ++i) {
      if (!matched[i] && sameConjunct(conjunct, conjunctsB[i])) {
        matched[i] = true;
        found = true;
        break;
      }
    }
    if (!found) {
      return false;
    }
  }
  return true;
}

struct SharedScanKeyHash {
  std::size_t operator()(const SharedScanKey& key) const {
    std::size_t hash = std::hash<std::string>{}(key.queryId);
    const auto mix = [&hash](std::size_t value) {
      hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
    };
    mix(std::hash<std::string>{}(key.filePath));
    mix(std::hash<uint64_t>{}(key.start));
    mix(std::hash<uint64_t>{}(key.length));
    for (const auto& name : key.readColumns) {
      mix(std::hash<std::string>{}(name));
    }
    for (const auto& name : key.outputColumns) {
      mix(std::hash<std::string>{}(name));
    }
    for (const auto& type : key.outputTypes) {
      mix(std::hash<std::string>{}(type->toString()));
    }
    for (const auto& [subfield, filter] : key.subfieldFilters) {
      mix(std::hash<std::string>{}(subfield));
    }
    // The remaining filter takes no part: equal filters may differ in text.
    return hash;
  }
};

struct SharedScanKeyEqual {
  bool operator()(const SharedScanKey& a, const SharedScanKey& b) const {
    if (a.queryId != b.queryId || a.filePath != b.filePath ||
        a.start != b.start || a.length != b.length ||
        a.readColumns != b.readColumns ||
        a.outputColumns != b.outputColumns ||
        a.outputTypes.size() != b.outputTypes.size() ||
        a.subfieldFilters.size() != b.subfieldFilters.size()) {
      return false;
    }
    for (std::size_t i = 0; i < a.outputTypes.size(); ++i) {
      if (*a.outputTypes[i] != *b.outputTypes[i]) {
        return false;
      }
    }
    for (std::size_t i = 0; i < a.subfieldFilters.size(); ++i) {
      if (a.subfieldFilters[i].first != b.subfieldFilters[i].first ||
          !a.subfieldFilters[i].second->testingEquals(
              *b.subfieldFilters[i].second)) {
        return false;
      }
    }
    return sameFilter(a.filter, b.filter);
  }
};

// Patch 126: 'expr' with every constant that carries a vector rebuilt over the
// same value as a Variant; the other nodes are shared. A constant that
// optimizeForCudf() folded (the text of cast(TIMESTAMP '...' AS VARCHAR), the
// value of a date_parse()) comes out of the fold as a ConstantTypedExpr over a
// vector of the data source's memory pool, and a ConstantVector<StringView>
// owns its string buffer there, while SharedScanResults keeps a copy of the
// key, its filter included, for a published result's TTL, past the task that
// owns the pool. ConstantTypedExpr compares a Variant-backed constant with a
// vector-backed one by value, so sameFilter() is unchanged. Called once per
// data source (the constructor keeps the copy as sharedScanFilter_).
core::TypedExprPtr withoutConstantVectors(const core::TypedExprPtr& expr) {
  if (expr == nullptr) {
    return expr;
  }
  if (expr->isConstantKind()) {
    const auto* constant = expr->asUnchecked<core::ConstantTypedExpr>();
    if (!constant->hasValueVector()) {
      return expr;
    }
    return std::make_shared<core::ConstantTypedExpr>(
        constant->type(), constant->valueVector()->variantAt(0));
  }
  if (expr->isLambdaKind()) {
    const auto* lambda = expr->asUnchecked<core::LambdaTypedExpr>();
    auto body = withoutConstantVectors(lambda->body());
    if (body == lambda->body()) {
      return expr;
    }
    return std::make_shared<core::LambdaTypedExpr>(
        lambda->signature(), std::move(body));
  }
  std::vector<core::TypedExprPtr> inputs;
  inputs.reserve(expr->inputs().size());
  bool changed = false;
  for (const auto& input : expr->inputs()) {
    inputs.push_back(withoutConstantVectors(input));
    changed = changed || inputs.back() != input;
  }
  if (!changed) {
    return expr;
  }
  switch (expr->kind()) {
    case core::ExprKind::kCall: {
      const auto* call = expr->asUnchecked<core::CallTypedExpr>();
      return std::make_shared<core::CallTypedExpr>(
          call->type(), std::move(inputs), call->name());
    }
    case core::ExprKind::kCast: {
      const auto* cast = expr->asUnchecked<core::CastTypedExpr>();
      return std::make_shared<core::CastTypedExpr>(
          cast->type(), std::move(inputs[0]), cast->isTryCast());
    }
    case core::ExprKind::kNullIf: {
      const auto* nullIf = expr->asUnchecked<core::NullIfTypedExpr>();
      return std::make_shared<core::NullIfTypedExpr>(
          std::move(inputs[0]), std::move(inputs[1]), nullIf->commonType());
    }
    case core::ExprKind::kConcat:
      return std::make_shared<core::ConcatTypedExpr>(
          expr->type()->asRow().names(), inputs);
    case core::ExprKind::kFieldAccess: {
      const auto* field = expr->asUnchecked<core::FieldAccessTypedExpr>();
      return std::make_shared<core::FieldAccessTypedExpr>(
          field->type(), std::move(inputs[0]), field->name());
    }
    case core::ExprKind::kDereference: {
      const auto* dereference =
          expr->asUnchecked<core::DereferenceTypedExpr>();
      return std::make_shared<core::DereferenceTypedExpr>(
          dereference->type(), std::move(inputs[0]), dereference->index());
    }
    default:
      // Inputs, constants and lambdas were returned above.
      return expr;
  }
}

SharedScanKey copySharedScanKey(const SharedScanKey& key) {
  SharedScanKey copy;
  copy.queryId = key.queryId;
  copy.filePath = key.filePath;
  copy.start = key.start;
  copy.length = key.length;
  copy.readColumns = key.readColumns;
  copy.outputColumns = key.outputColumns;
  copy.outputTypes = key.outputTypes;
  for (const auto& [subfield, filter] : key.subfieldFilters) {
    copy.subfieldFilters.emplace_back(subfield, filter->clone());
  }
  copy.filter = key.filter;
  return copy;
}

// Patch 117: the process-wide registry of the split reads being shared. The
// mutex covers the maps only, never device work. A published table stays
// until its TTL or the total cap (not until the query's scans are gone): a
// scan of the query that starts after the others finished, in a later
// pipeline or a later stage, still finds it.
class SharedScanResults {
 public:
  enum class Role { kProducer, kFollower, kBypass };
  enum class Poll { kProducing, kReady, kGone };

  static SharedScanResults& instance() {
    static auto* const results = new SharedScanResults();
    return *results;
  }

  // Registers a scan's read of a split: the first registration of a key
  // produces, the next ones follow; a scan whose signature was found
  // unshareable in this query bypasses the sharing.
  Role join(const SharedScanKey& key, uint64_t ownerId) {
    Dropped dropped;
    std::lock_guard<std::mutex> lock(mutex_);
    dropExpiredLocked(dropped);
    if (unshareable_.count(key.signature()) > 0) {
      return Role::kBypass;
    }
    if (entries_.find(key) != entries_.end()) {
      return Role::kFollower;
    }
    Entry entry;
    entry.ownerId = ownerId;
    entries_.emplace(copySharedScanKey(key), std::move(entry));
    return Role::kProducer;
  }

  Poll poll(
      const SharedScanKey& key,
      std::shared_ptr<const cudf::table>& out) {
    Dropped dropped;
    std::lock_guard<std::mutex> lock(mutex_);
    dropExpiredLocked(dropped);
    const auto it = entries_.find(key);
    if (it == entries_.end()) {
      return Poll::kGone;
    }
    if (it->second.table == nullptr) {
      return Poll::kProducing;
    }
    out = it->second.table;
    return Poll::kReady;
  }

  // The producer's result. False when the worker's published results would
  // pass the total cap (the entry is left for giveUp()).
  bool publish(
      const SharedScanKey& key,
      uint64_t ownerId,
      std::shared_ptr<const cudf::table> table,
      std::size_t bytes,
      std::size_t totalCapBytes) {
    Dropped dropped;
    std::lock_guard<std::mutex> lock(mutex_);
    dropExpiredLocked(dropped);
    const auto it = entries_.find(key);
    if (it == entries_.end() || it->second.ownerId != ownerId ||
        it->second.table != nullptr) {
      return false;
    }
    if (totalCapBytes > 0 && totalBytes_ + bytes > totalCapBytes) {
      return false;
    }
    it->second.table = std::move(table);
    it->second.bytes = bytes;
    it->second.publishedAt = std::chrono::steady_clock::now();
    totalBytes_ += bytes;
    return true;
  }

  // The producer gives the split back: its followers read it themselves.
  // With 'unshareable' the scan's other splits in the query bypass the
  // sharing too.
  void giveUp(const SharedScanKey& key, uint64_t ownerId, bool unshareable) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(key);
    if (it != entries_.end() && it->second.ownerId == ownerId &&
        it->second.table == nullptr) {
      entries_.erase(it);
    }
    if (unshareable) {
      unshareable_.emplace(key.signature());
    }
  }

  void scanCreated(const std::string& queryId) {
    std::lock_guard<std::mutex> lock(mutex_);
    ++scansPerQuery_[queryId];
  }

  // The last scan data source of a query on this worker drops the query's
  // unshareable signatures, and its published tables only without a TTL (a
  // TTL of 0 or less), which otherwise expire on their own.
  void scanDestroyed(const std::string& queryId) {
    Dropped dropped;
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = scansPerQuery_.find(queryId);
    if (it == scansPerQuery_.end()) {
      return;
    }
    if (--it->second > 0) {
      return;
    }
    scansPerQuery_.erase(it);
    if (cudf_velox::CudfConfig::getInstance().scanSharedResultTtlMs <= 0) {
      for (auto entry = entries_.begin(); entry != entries_.end();) {
        if (entry->first.queryId == queryId) {
          totalBytes_ -= std::min(entry->second.bytes, totalBytes_);
          if (entry->second.table != nullptr) {
            dropped.push_back(std::move(entry->second.table));
          }
          entry = entries_.erase(entry);
        } else {
          ++entry;
        }
      }
    }
    for (auto signature = unshareable_.begin();
         signature != unshareable_.end();) {
      if (signature->size() > queryId.size() &&
          signature->compare(0, queryId.size(), queryId) == 0 &&
          (*signature)[queryId.size()] == '|') {
        signature = unshareable_.erase(signature);
      } else {
        ++signature;
      }
    }
  }

  // Test and log use.
  std::size_t publishedBytes() {
    std::lock_guard<std::mutex> lock(mutex_);
    return totalBytes_;
  }

 private:
  struct Entry {
    uint64_t ownerId{0};
    std::shared_ptr<const cudf::table> table;
    std::size_t bytes{0};
    std::chrono::steady_clock::time_point publishedAt;
  };

  // The tables of the entries dropped under the mutex are handed back in
  // 'dropped' and freed by the caller after the mutex is released: a free is
  // device work (a stream-ordered free, or a park under the deferred-free
  // fence), which the mutex must not cover.
  using Dropped = std::vector<std::shared_ptr<const cudf::table>>;

  void dropExpiredLocked(Dropped& dropped) {
    const auto ttlMs =
        cudf_velox::CudfConfig::getInstance().scanSharedResultTtlMs;
    if (ttlMs <= 0) {
      return;
    }
    const auto now = std::chrono::steady_clock::now();
    for (auto it = entries_.begin(); it != entries_.end();) {
      if (it->second.table != nullptr &&
          now - it->second.publishedAt > std::chrono::milliseconds(ttlMs)) {
        totalBytes_ -= std::min(it->second.bytes, totalBytes_);
        dropped.push_back(std::move(it->second.table));
        it = entries_.erase(it);
      } else {
        ++it;
      }
    }
  }

  std::mutex mutex_;
  std::unordered_map<
      SharedScanKey,
      Entry,
      SharedScanKeyHash,
      SharedScanKeyEqual>
      entries_;
  std::unordered_set<std::string> unshareable_;
  std::unordered_map<std::string, int64_t> scansPerQuery_;
  std::size_t totalBytes_{0};
};

std::atomic<uint64_t>& nextSharedScanOwnerId() {
  static std::atomic<uint64_t> next{0};
  return next;
}
} // namespace

} // namespace

CudfHiveDataSource::CudfHiveDataSource(
    const RowTypePtr& outputType,
    const ConnectorTableHandlePtr& tableHandle,
    const ColumnHandleMap& columnHandles,
    facebook::velox::FileHandleFactory* fileHandleFactory,
    folly::Executor* executor,
    const ConnectorQueryCtx* connectorQueryCtx,
    const std::shared_ptr<CudfHiveConfig>& cudfHiveConfig,
    const std::shared_ptr<HiveConfig>& hiveConfig,
    std::shared_ptr<ParquetKeySketchBuilder> keySketchBuilder)
    : CudfHiveDataSource(
          outputType,
          tableHandle,
          columnHandles,
          fileHandleFactory,
          executor,
          connectorQueryCtx,
          cudfHiveConfig,
          PartitionKeySource::kDataSource) {
  setUpCpuSplitRead(columnHandles, hiveConfig);
  setUpKeySketchPruning(tableHandle, std::move(keySketchBuilder));
}

void CudfHiveDataSource::setUpKeySketchPruning(
    const ConnectorTableHandlePtr& tableHandle,
    std::shared_ptr<ParquetKeySketchBuilder> builder) {
  const auto* session = connectorQueryCtx_->sessionProperties();
  if (!cudfHiveConfig_->keySketchEnabledSession(session)) {
    return;
  }
  auto hints = KeySketchScanHints::find(
      connectorQueryCtx_->taskId(),
      connectorQueryCtx_->planNodeId(),
      tableHandle.get());
  if (hints == nullptr) {
    return;
  }
  auto pruning = std::make_shared<KeySketchPruning>();
  pruning->hints = std::move(hints);
  // A build reads the file through KvikIO, as the cuDF reader of this scan
  // does unless it reads through the buffered input. A scan of the latter
  // kind builds nothing and still uses the sketches other scans had built.
  if (!cudfHiveConfig_->useBufferedInputSession(session)) {
    pruning->builder = std::move(builder);
  }
  pruning->bitsPerKey = cudfHiveConfig_->keySketchBitsPerKeySession(session);
  pruning->cacheBytes = cudfHiveConfig_->keySketchCacheBytes();
  pruning->maxChunkBytes =
      cudfHiveConfig_->keySketchMaxChunkBytesSession(session);
  pruning->decompressedCache =
      cudfHiveConfig_->kvikioHostCacheEnabledSession(session) &&
      cudfHiveConfig_->kvikioHostCacheDecompressedSession(session);
  if (pruning->decompressedCache &&
      cudfHiveConfig_->kvikioHostCacheDecompressedSingleCopySession(session)) {
    pruning->splitPageRows =
        cudfHiveConfig_->kvikioHostCacheDecompressedMaxPageRowsSession(session);
    pruning->verifySplitPages = pruning->splitPageRows != 0 &&
        cudfHiveConfig_->kvikioHostCacheDecompressedPageSplitVerifySession(
            session);
  }
  const HiveConfig hiveConfig(cudfHiveConfig_->config());
  pruning->caseInsensitiveColumnNames =
      hiveConfig.isFileColumnNamesReadAsLowerCase(session);
  keySketchPruning_ = std::move(pruning);
}

CudfHiveDataSource::CudfHiveDataSource(
    const RowTypePtr& outputType,
    const ConnectorTableHandlePtr& tableHandle,
    const ColumnHandleMap& columnHandles,
    facebook::velox::FileHandleFactory* fileHandleFactory,
    folly::Executor* executor,
    const ConnectorQueryCtx* connectorQueryCtx,
    const std::shared_ptr<CudfHiveConfig>& cudfHiveConfig,
    PartitionKeySource partitionKeySource)
    : NvtxHelper(
          nvtx3::rgb{80, 171, 241}, // CudfHive blue,
          std::nullopt,
          fmt::format("[{}]", tableHandle->name())),
      cudfHiveConfig_(cudfHiveConfig),
      fileHandleFactory_(fileHandleFactory),
      executor_(executor),
      connectorQueryCtx_(connectorQueryCtx),
      outputType_(outputType),
      pool_(connectorQueryCtx->memoryPool()),
      expressionEvaluator_(connectorQueryCtx->expressionEvaluator()),
      partitionKeySource_(partitionKeySource) {
  tableHandle_ =
      std::dynamic_pointer_cast<const hive::HiveTableHandle>(tableHandle);
  VELOX_CHECK_NOT_NULL(
      tableHandle_, "TableHandle must be an instance of HiveTableHandle");

  // Column handles by table column name, including those of the columns only
  // the filters read.
  std::unordered_map<
      std::string,
      const ::facebook::velox::connector::FileColumnHandle*>
      columnHandlesByName;
  for (const auto& [_, handle] : columnHandles) {
    const auto* fileColumnHandle =
        checkedPointerCast<
            const ::facebook::velox::connector::FileColumnHandle>(handle)
            .get();
    columnHandlesByName.emplace(fileColumnHandle->name(), fileColumnHandle);
  }
  for (const auto& handle : tableHandle_->hiveFilterColumnHandles()) {
    columnHandlesByName.emplace(handle->name(), handle.get());
  }

  // Delta resolves partition columns in its split reader, including columns
  // referenced only by a filter. Preserve their types in the shared schema.
  for (const auto& [name, handle] : columnHandlesByName) {
    columnTypes_.emplace(name, handle->dataType());
  }

  // Returns the handle of a partition key the data source resolves, or null.
  const auto partitionKeyHandle = [&](const std::string& name)
      -> const ::facebook::velox::connector::FileColumnHandle* {
    if (partitionKeySource_ != PartitionKeySource::kDataSource) {
      return nullptr;
    }
    const auto it = columnHandlesByName.find(name);
    return it != columnHandlesByName.end() && it->second->isPartitionKey()
        ? it->second
        : nullptr;
  };
  const auto addPartitionKey =
      [&](const std::string& name,
          const TypePtr& type,
          const ::facebook::velox::connector::FileColumnHandle& handle) {
        if (partitionKeys_
                .emplace(
                    name,
                    PartitionKey{
                        type, handle.isPartitionDateValueDaysSinceEpoch()})
                .second) {
          columnTypes_.emplace(name, type);
        }
      };
  const auto materializePartitionKey = [&](const std::string& name) {
    if (std::find(partitionKeyNames_.begin(), partitionKeyNames_.end(), name) ==
        partitionKeyNames_.end()) {
      partitionKeyNames_.push_back(name);
    }
  };

  std::vector<std::string> scanColumnNames;
  std::vector<TypePtr> scanColumnTypes;
  // Set up column projection if needed. A partition key is not in the data
  // file, so it is materialized per split instead of being read.
  for (uint32_t i = 0; i < outputType_->size(); ++i) {
    const auto& outputName = outputType_->nameOf(i);
    auto it = columnHandles.find(outputName);
    VELOX_CHECK(
        it != columnHandles.end(),
        "ColumnHandle is missing for output column: {}",
        outputName);

    auto* handle = static_cast<const hive::HiveColumnHandle*>(it->second.get());
    scanColumnNames.emplace_back(handle->name());
    scanColumnTypes.emplace_back(handle->dataType());
    const auto& name = handle->name();
    outputSourceNames_.push_back(name);
    if (const auto* partitionKey = partitionKeyHandle(name)) {
      addPartitionKey(name, outputType_->childAt(i), *partitionKey);
      materializePartitionKey(name);
      continue;
    }
    columnTypes_.emplace(name, outputType_->childAt(i));
    readColumnSet_.emplace(name);
    readColumnNames_.emplace_back(name);
  }
  // Types of the scan's own columns, keyed by table column name. Used as the
  // last resort when resolving read column types, so that a projected
  // partition column (not a data column) still resolves for Delta.
  scanColumnsType_ =
      ROW(std::move(scanColumnNames), std::move(scanColumnTypes));

  // Copy subfield filters.
  for (const auto& [k, v] : tableHandle_->subfieldFilters()) {
    subfieldFilters_.emplace(k.clone(), v->clone());
  }

  // Extract additional simple filters from remainingFilter (same as CPU path).
  // This extracts single-column filters like "col = 'X'" or "col <> 'Y'" from
  // complex expressions and adds them to subfieldFilters_ for pushdown.
  double sampleRate = tableHandle_->sampleRate();
  auto remainingFilter =
      facebook::velox::connector::extractFiltersFromRemainingFilter(
          tableHandle_->remainingFilter(),
          expressionEvaluator_,
          subfieldFilters_,
          sampleRate);
  sampleRate_ = sampleRate;

  // A filter on a partition key decides for the whole split, so it is tested
  // per split instead of being compiled into the reader's filter.
  for (auto it = subfieldFilters_.begin(); it != subfieldFilters_.end();) {
    const auto& subfield = it->first;
    const auto* partitionKey = subfield.path().size() == 1
        ? partitionKeyHandle(subfield.baseName())
        : nullptr;
    if (partitionKey == nullptr) {
      ++it;
      continue;
    }
    addPartitionKey(
        subfield.baseName(), partitionKey->dataType(), *partitionKey);
    partitionKeyFilters_.emplace(subfield.clone(), std::move(it->second));
    it = subfieldFilters_.erase(it);
  }

  // The cuDF reader evaluates pushed-down filters against the raw Parquet
  // timestamps, before TIMESTAMP WITH TIME ZONE columns are packed, so only
  // filters that never inspect a value are safe. Mirrors the CPU Parquet
  // reader, which rejects the same filters (TimestampColumnReader).
  for (const auto& [field, filter] : subfieldFilters_) {
    // Only top-level columns can be zoned timestamps here; nested ones are
    // rejected by the split reader before any data is read.
    if (field.path().size() != 1) {
      continue;
    }
    const auto& name = field.baseName();
    if (!isTimestampWithTimeZoneType(
            resolveScanColumnType(*tableHandle_, name, scanColumnsType_))) {
      continue;
    }
    switch (filter->kind()) {
      case common::FilterKind::kAlwaysTrue:
      case common::FilterKind::kAlwaysFalse:
      case common::FilterKind::kIsNull:
      case common::FilterKind::kIsNotNull:
        break;
      default:
        VELOX_NYI(
            "Filter pushdown on TIMESTAMP WITH TIME ZONE is not supported by the cuDF Parquet reader: {} {}",
            name,
            filter->toString());
    }
  }

  // Add fields in the filter to the columns to read if not there
  for (const auto& [field, _] : subfieldFilters_) {
    if (readColumnSet_.count(field.toString()) == 0) {
      readColumnSet_.emplace(field.toString());
      readColumnNames_.emplace_back(field.toString());
    }
  }
  // Patch 42's textual guard against a cast from TIMESTAMP to VARCHAR, kept
  // verbatim for the OFF arm of cudf.scan_remaining_filter_casts_enabled. The
  // data source then saw two of the session's settings only, so a cast it
  // compiled followed the default rules where the CPU follows legacy_cast (a
  // 'T' separator, an unpadded year) or the session zone under
  // adjust_timestamp_to_session_timezone, and a constant cast under an OR
  // would have been folded with the default rules before any check saw it;
  // hence the check on the filter as it stands here (a constant beside a
  // column became a subfield filter above, through the session's evaluator).
  // Patch 126: with the session's whole QueryConfig in hand (below) the
  // session gates of remainingFilterCpuReason() judge these casts exactly and
  // the fold renders a constant as the CPU does, so the guard is off by
  // default; CudfHiveConnector::unsupportedGpuScanReason() keeps a scan the
  // gates refuse on the CPU data source.
  const bool patch42CastGuards =
      !CudfConfig::getInstance().scanRemainingFilterCastsEnabled;
  if (patch42CastGuards && remainingFilter &&
      containsTimestampToVarcharCast(remainingFilter)) {
    VELOX_UNSUPPORTED(
        "Remaining filter with a cast from TIMESTAMP to VARCHAR is not "
        "supported: {}",
        remainingFilter->toString());
  }
  // Optimize (rewrites + constant folding) the remaining filter before
  // evaluator selection so CudfFunctions never see scalar-only operand sets.
  // Patch 126: folding, and the initialize() of the evaluators built from the
  // folded filter, run against a local QueryCtx carrying a copy of the
  // session's QueryConfig (ConnectorQueryCtx::queryConfig(), the driver's; a
  // context built without one gives the session time zone and whether to
  // apply it, as before), so they see the session's cast and zone settings.
  // Folding touches only deterministic functions, so start_time, read by
  // current_date, now and localtime, cannot change a fold.
  // TODO: Fold through the session's evaluator once expression::optimize has
  // an ExpressionEvaluator overload (facebookincubator/velox#17898).
  optimizeQueryCtx_ =
      remainingFilterQueryCtx(sessionQueryConfig(*connectorQueryCtx));
  optimizedRemainingFilter_ = remainingFilter
      ? optimizeForCudf(remainingFilter, optimizeQueryCtx_.get(), pool_)
      : nullptr;
  if (const auto constantFilter =
          std::dynamic_pointer_cast<const core::ConstantTypedExpr>(
              optimizedRemainingFilter_)) {
    // A filter that folds to a constant keeps every row or none, so it needs
    // no columns and no evaluation.
    remainingFilterRejectsAllRows_ = !isTrueConstant(*constantFilter, pool_);
    optimizedRemainingFilter_ = nullptr;
  }
  if (optimizedRemainingFilter_) {
    // Patch 42's textual guard against a cast from VARCHAR (the OFF arm, see
    // above): compiled against a config without the cast settings, such a
    // cast followed Presto's strict rules in a session that sets legacy_cast
    // or cast_string_to_floating_point_lenient_inf_nan, and a TRY_CAST would
    // have dropped the rows those settings accept. Checked on the folded
    // filter so that a cast of a VARCHAR constant, the form a plan gives a
    // DECIMAL constant, keeps folding to that constant.
    if (patch42CastGuards &&
        containsCastFromVarchar(
            optimizedRemainingFilter_, /*floatingPointOnly=*/false)) {
      VELOX_UNSUPPORTED(
          "Remaining filter with a cast from VARCHAR is not supported: {}",
          optimizedRemainingFilter_->toString());
    }
    // Add fields referenced by the filter to the columns to read. Collect from
    // the optimized expression since folding may drop branches and the columns
    // they reference. Read-column order does not affect results: the data
    // source projects its output to the requested output type.
    const auto filterFields = referencedInputFields(optimizedRemainingFilter_);
    // The filter is evaluated over the columns read for it, so a filter that
    // reads none has no rows to be evaluated over.
    VELOX_USER_CHECK(
        !filterFields.empty(),
        "Remaining filter that references no column is not supported: {}",
        optimizedRemainingFilter_->toString());
    // Patch 126: the rule CudfHiveConnector::unsupportedGpuScanReason() keeps
    // a scan on the CPU data source by (canFilterRunOnGpu()'s conjunct-wise
    // rule under the session's QueryConfig, which the ConjunctMaskedFilter
    // below and the filter-first wrapper justify), as a guard for a data
    // source built without that check (the Delta and Iceberg connectors, a
    // direct construction): it fails here, naming the category, rather than
    // in createCudfExpression() or on the first batch.
    if (const auto reason = remainingFilterCpuReason(
            optimizedRemainingFilter_, optimizeQueryCtx_.get())) {
      VELOX_UNSUPPORTED(
          "Remaining filter cannot be evaluated by the cuDF reader ({}): {}",
          reason.value(),
          optimizedRemainingFilter_->toString());
    }
    for (const auto& name : filterFields) {
      // A partition key is materialized before the filter runs.
      if (const auto* partitionKey = partitionKeyHandle(name)) {
        addPartitionKey(name, partitionKey->dataType(), *partitionKey);
        materializePartitionKey(name);
        continue;
      }
      if (readColumnSet_.count(name) == 0) {
        readColumnSet_.emplace(name);
        readColumnNames_.emplace_back(name);
      }
    }

    // TODO: Prune struct columns to the subfields referenced by the remaining
    // filter; currently the whole column is read even if only one field is
    // used.

    // The filter is already optimized and constant folded above, so compile it
    // directly.
    auto const remainingFilterType = getTableRowType();
    cudfRemainingFilterExpression_ = createCudfExpression(
        optimizedRemainingFilter_,
        remainingFilterType,
        pool_,
        optimizeQueryCtx_->queryConfig());
    // Patch 91: per-row conjunct error masking on a retry.
    maskedRemainingFilter_ =
        std::make_unique<cudf_velox::ConjunctMaskedFilter>(
            optimizedRemainingFilter_,
            cudfRemainingFilterExpression_,
            [this, remainingFilterType](const core::TypedExprPtr& conjunct) {
              return createCudfExpression(
                  conjunct,
                  remainingFilterType,
                  pool_,
                  optimizeQueryCtx_->queryConfig());
            });

    // Patch 81: when the filter touches file columns only and leaves payload
    // columns to read, compile it a second time over its own columns (in
    // read order) for the reader's filter-first pass. The session setting
    // cudf.hive.filter_first_scan turns it on.
    if (cudfHiveConfig_->filterFirstScanSession(
            connectorQueryCtx_->sessionProperties())) {
      bool fileColumnsOnly = true;
      for (const auto& name : filterFields) {
        if (partitionKeyHandle(name) != nullptr) {
          fileColumnsOnly = false;
        }
      }
      std::vector<std::string> filterColumns;
      std::vector<TypePtr> filterTypes;
      for (size_t i = 0; i < readColumnNames_.size(); ++i) {
        if (filterFields.count(readColumnNames_[i]) > 0) {
          filterColumns.push_back(readColumnNames_[i]);
          filterTypes.push_back(remainingFilterType->findChild(readColumnNames_[i]));
        }
      }
      if (fileColumnsOnly && !filterColumns.empty() &&
          filterColumns.size() < readColumnNames_.size()) {
        auto filterColumnNames = filterColumns;
        const RowTypePtr filterRowType =
            ROW(std::move(filterColumnNames), std::move(filterTypes));
        auto filterFirstExpression = createCudfExpression(
            optimizedRemainingFilter_,
            filterRowType,
            pool_,
            optimizeQueryCtx_->queryConfig());
        // Patch 126: the same per-row conjunct error masking as the post-read
        // filter above. The reader evaluates the whole filter once per chunk
        // (CudfSplitReader::runFilterPass); a conjunct that raises on a row
        // another conjunct drops, such as a CAST from VARCHAR of a string that
        // spells no value, now reachable through the conjunct-wise admission,
        // would otherwise fail the split read where the CPU's AND settles the
        // row. The compile lambda captures what it needs by value: the reader
        // may outlive this data source (a preloaded split's reader is adopted
        // by another one), and the QueryCtx keeps the config the compiled
        // evaluators borrow alive.
        filterFirstMaskedFilter_ =
            std::make_shared<cudf_velox::ConjunctMaskedFilter>(
                optimizedRemainingFilter_,
                std::move(filterFirstExpression),
                [pool = pool_, queryCtx = optimizeQueryCtx_, filterRowType](
                    const core::TypedExprPtr& conjunct) {
                  return createCudfExpression(
                      conjunct, filterRowType, pool, queryCtx->queryConfig());
                });
        filterFirstColumns_ = std::move(filterColumns);
      }
    }
  }

  // Keep a logical-width AST for filters that must run after the Parquet read.
  // A second AST with split-specific physical widths is built after reading
  // each Parquet footer.
  if (!subfieldFilters_.empty()) {
    auto const readerFilterType = getTableRowType();
    hasDecimalSubfieldFilter_ =
        hasDecimalSubfieldFilter(subfieldFilters_, readerFilterType);
    // Patch 42: a TimestampRange literal takes the type the split reader
    // gives TIMESTAMP columns.
    const auto readerTimestampType =
        cudfHiveConfig_
            ->timestampTypeSession(connectorQueryCtx->sessionProperties())
            .id();
    subfieldFilterAst_ = &createAstFromSubfieldFilters(
        subfieldFilters_,
        subfieldTree_,
        subfieldScalars_,
        readerFilterType,
        /*decimalTypes=*/nullptr,
        readerTimestampType);
  }

  {
    std::vector<std::string> names;
    std::vector<TypePtr> types;
    names.reserve(readColumnNames_.size());
    types.reserve(readColumnNames_.size());
    for (const auto& name : readColumnNames_) {
      names.push_back(name);
      types.push_back(columnType(name));
    }
    readerOutputType_ = ROW(std::move(names), std::move(types));
  }

  VELOX_CHECK_NOT_NULL(fileHandleFactory_, "No FileHandleFactory present");

  // Create empty IOStats and FsStats for later use
  ioStatistics_ = std::make_shared<io::IoStatistics>();
  ioStats_ = std::make_shared<facebook::velox::IoStats>();

  // Patch 117: the identity of this data source's shared-read registrations,
  // and whether its remaining filter may be shared at all.
  sharedScanOwnerId_ = nextSharedScanOwnerId().fetch_add(1) + 1;
  sharedQueryId_ = connectorQueryCtx_->queryId();
  if (optimizedRemainingFilter_) {
    try {
      // Patch 123: compiled from the filter as the connector gave it, not
      // from the optimized one: simplifyForCudf() may have put a function
      // only the GPU has (lookup_case, and first_match_case since Patch 124)
      // into the optimized tree, which the CPU evaluator cannot compile, and
      // that would have taken the scan's shared reads away. The rewrites
      // change no function's determinism.
      auto exprSet = expressionEvaluator_->compile(remainingFilter);
      remainingFilterDeterministic_ = exprSet != nullptr &&
          !exprSet->exprs().empty() && exprSet->exprs()[0]->isDeterministic();
    } catch (const std::exception& e) {
      remainingFilterDeterministic_ = false;
    }
    // Patch 126: the key's copy of the filter, free of this data source's
    // pool (withoutConstantVectors()), built once here rather than on every
    // split in joinSharedScan(). The registry is an optimization: a filter
    // the rebuild cannot represent keeps this scan's splits out of it rather
    // than failing the scan on its first split.
    try {
      sharedScanFilter_ = withoutConstantVectors(optimizedRemainingFilter_);
    } catch (const std::exception& e) {
      sharedScanDisabled_ = true;
      LOG_FIRST_N(WARNING, 1)
          << "cuDF table scan: the remaining filter is not filed in the "
             "shared-read registry ("
          << e.what() << "); its splits are read by every scan: "
          << optimizedRemainingFilter_->toString();
    }
  }
  SharedScanResults::instance().scanCreated(sharedQueryId_);
}

CudfHiveDataSource::~CudfHiveDataSource() {
  if (sharedScanKey_ && sharedProducer_) {
    SharedScanResults::instance().giveUp(
        *sharedScanKey_, sharedScanOwnerId_, /*unshareable=*/false);
  }
  SharedScanResults::instance().scanDestroyed(sharedQueryId_);
}

void CudfHiveDataSource::joinSharedScan() {
  sharedScanKey_.reset();
  sharedProducer_ = false;
  sharedWaitedMs_ = 0;
  const auto& config = cudf_velox::CudfConfig::getInstance();
  // A scan that leaves out row groups by the filter above it (key sketches)
  // may return fewer rows than another scan of the same split and columns
  // needs. The key does not name that filter, so such a scan neither
  // publishes its rows nor takes those of another.
  if (keySketchPruning_ != nullptr) {
    return;
  }
  // A scan that reads no column (count(*) with the row count from the
  // footer) has nothing worth sharing; a scan without a query id could share
  // across queries; a split whose rows are not its data file range's alone
  // (delete files) is not described by the key; nor is a remaining filter
  // the key's copy could not be built from (sharedScanDisabled_).
  if (config.scanSharedResultMaxBytes <= 0 || !cudfIsRegistered() ||
      sharedScanDisabled_ || splitSkipped_ || remainingFilterRejectsAllRows_ ||
      !remainingFilterDeterministic_ || !partitionKeyNames_.empty() ||
      readColumnNames_.empty() || sharedQueryId_.empty() ||
      cudfSplitReader_ == nullptr || cudfSplitReader_->nothingToRead() ||
      cudfSplitReader_->filterApplied() ||
      !cudfSplitReader_->readIsShareable()) {
    return;
  }
  // Every output column is a file column that is read: no info column, no
  // synthesized column.
  for (const auto& name : outputSourceNames_) {
    if (readColumnSet_.count(name) == 0) {
      return;
    }
  }
  auto key = std::make_shared<SharedScanKey>();
  key->queryId = sharedQueryId_;
  key->filePath = split_->filePath;
  key->start = split_->start;
  key->length = split_->length;
  key->readColumns = readColumnNames_;
  key->outputColumns = outputSourceNames_;
  key->outputTypes = outputType_->children();
  for (const auto& [subfield, filter] : subfieldFilters_) {
    if (filter == nullptr) {
      return;
    }
    key->subfieldFilters.emplace_back(subfield.toString(), filter->clone());
  }
  std::sort(
      key->subfieldFilters.begin(),
      key->subfieldFilters.end(),
      [](const auto& a, const auto& b) { return a.first < b.first; });
  // Patch 126: the constructor's copy, free of the data source's pool, as the
  // registry keeps the key.
  key->filter = sharedScanFilter_;
  switch (SharedScanResults::instance().join(*key, sharedScanOwnerId_)) {
    case SharedScanResults::Role::kProducer:
      sharedProducer_ = true;
      sharedScanKey_ = std::move(key);
      break;
    case SharedScanResults::Role::kFollower:
      sharedScanKey_ = std::move(key);
      break;
    case SharedScanResults::Role::kBypass:
      break;
  }
}

RowVectorPtr CudfHiveDataSource::consumeSharedScanResult(
    std::shared_ptr<const cudf::table> shared) {
  auto stream = cudfSplitReader_->stream();
  auto copy =
      std::make_unique<cudf::table>(shared->view(), stream, get_output_mr());
  const auto numRows = copy->num_rows();
  cudfSplitReader_->skipSplit();
  sharedResultHits_.fetch_add(1, std::memory_order_relaxed);
  // wrapScanOutput() synchronises the stream: the copy has read 'shared'
  // when this returns and the reference goes.
  return wrapScanOutput(std::move(copy), numRows, stream);
}

RowVectorPtr CudfHiveDataSource::wrapScanOutput(
    std::unique_ptr<cudf::table> cudfTable,
    cudf::size_type nRows,
    cuda::stream_ref stream) {
  // TODO (dm): Should we only enable table scan if cudf is registered?
  // Earlier we could enable cudf table scans without using other cudf
  // operators. We still can, but I'm wondering if this is the right thing
  // to do.
  RowVectorPtr output;
  if (cudfIsRegistered()) {
    output = std::make_shared<CudfVector>(
        pool_, outputType_, nRows, std::move(cudfTable), stream);
  } else if (cudfTable->num_columns() == 0) {
    // There is no device data to convert, only the row count.
    output = std::make_shared<RowVector>(
        pool_, outputType_, nullptr, nRows, std::vector<VectorPtr>{});
  } else {
    output = with_arrow::toVeloxColumn(
        cudfTable->view(), pool_, outputType_, stream, get_temp_mr());
  }
  stream.sync();

  VELOX_CHECK_NOT_NULL(output, "Cudf to Velox conversion yielded a nullptr");

  completedRows_ += output->size();

  // TODO: Update `completedBytes_` here instead of in `addSplit()`

  return output;
}

std::unique_ptr<CudfSplitReader> CudfHiveDataSource::createCudfSplitReader() {
  auto reader = std::make_unique<CudfSplitReader>(
      split_,
      tableHandle_,
      readerOutputType_,
      readColumnNames_,
      fileHandleFactory_,
      executor_,
      connectorQueryCtx_,
      cudfHiveConfig_,
      ioStatistics_,
      ioStats_,
      subfieldFilterAst_);
  // Host-side row-group pruning uses the subfield filters the pushed-down AST
  // was built from, against the table row type they were resolved on. Hive
  // matches file columns by name, which is what the host test does too.
  reader->setHostRowGroupPruning(&subfieldFilters_, getTableRowType());
  reader->setKeySketchPruning(keySketchPruning_);
  if (filterFirstMaskedFilter_ != nullptr) {
    // Patch 81: the reader keeps only the rows the remaining filter selects
    // and reads the other columns for them alone. The reader may outlive this
    // data source (a preloaded split's reader is adopted by another one), so
    // the closure owns the filter and captures nothing else. Patch 126: the
    // filter is the ConjunctMaskedFilter over the filter-first expression,
    // so a conjunct's error is masked by the other conjuncts as in next().
    auto masked = filterFirstMaskedFilter_;
    reader->setFilterFirst(
        filterFirstColumns_,
        [masked](
            const cudf::table_view& filterColumns, cuda::stream_ref stream) {
          std::vector<cudf::column_view> views(
              filterColumns.begin(), filterColumns.end());
          auto result = masked->eval(views, stream, get_temp_mr());
          if (std::holds_alternative<std::unique_ptr<cudf::column>>(result)) {
            return std::move(std::get<std::unique_ptr<cudf::column>>(result));
          }
          return std::make_unique<cudf::column>(
              std::get<cudf::column_view>(result), stream, get_temp_mr());
        });
  }
  return reader;
}

void CudfHiveDataSource::convertSplit(std::shared_ptr<ConnectorSplit> split) {
  // Dynamic cast split to `CudfHiveConnectorSplit`
  if (std::dynamic_pointer_cast<CudfHiveConnectorSplit>(split)) {
    split_ = std::dynamic_pointer_cast<CudfHiveConnectorSplit>(split);
    return;
  }

  // Convert `HiveConnectorSplit` to `CudfHiveConnectorSplit`
  auto hiveSplit = checkedPointerCast<hive::HiveConnectorSplit>(split);

  VELOX_CHECK_EQ(
      hiveSplit->fileFormat,
      dwio::common::FileFormat::PARQUET,
      "Unsupported file format for conversion from HiveConnectorSplit to CudfHiveConnectorSplit");

  // Remove "file:" prefix from the file path if present. Other schemes are
  // kept as the connector sent them: the buffered path resolves s3a:// and
  // s3n:// through the registered S3 filesystem, and a KvikIO open normalizes
  // them to s3:// itself (see normalizeKvikioUri), so the split keeps the
  // identity the Iceberg delete files and the file handle cache compare on.
  std::string cleanedPath = hiveSplit->filePath;
  constexpr std::string_view kFilePrefix = "file:";
  if (cleanedPath.compare(0, kFilePrefix.size(), kFilePrefix) == 0) {
    cleanedPath = cleanedPath.substr(kFilePrefix.size());
  }

  auto cudfHiveSplitBuilder = CudfHiveConnectorSplitBuilder(cleanedPath)
                                  .start(hiveSplit->start)
                                  .length(hiveSplit->length)
                                  .connectorId(hiveSplit->connectorId)
                                  .splitWeight(hiveSplit->splitWeight)
                                  .cacheable(hiveSplit->cacheable);
  for (auto const& infoColumn : hiveSplit->infoColumns) {
    cudfHiveSplitBuilder.infoColumn(infoColumn.first, infoColumn.second);
  }
  for (const auto& [name, value] : hiveSplit->partitionKeys) {
    cudfHiveSplitBuilder.partitionKey(name, value);
  }
  if (hiveSplit->properties.has_value()) {
    cudfHiveSplitBuilder.fileProperties(hiveSplit->properties.value());
  }
  split_ = cudfHiveSplitBuilder.build();

  VLOG(1) << "Adding split " << split_->toString();
}

namespace {

// Patch 146: whether a column of 'type' may be read by either reader of one
// scan: a scalar type for which the Arrow export of a Velox vector
// (with_arrow::toCudfTable) and the cuDF Parquet reader produce the same cuDF
// type. Nested types, TIMESTAMP WITH TIME ZONE and the interval and time
// types stay with the cuDF reader.
bool cpuReadSupportsType(const TypePtr& type) {
  if (!type->isPrimitiveType() || isTimestampWithTimeZoneType(type) ||
      !isTypeSupportedByCudf(type)) {
    return false;
  }
  switch (type->kind()) {
    case TypeKind::BOOLEAN:
    case TypeKind::TINYINT:
    case TypeKind::SMALLINT:
    case TypeKind::REAL:
    case TypeKind::DOUBLE:
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
    case TypeKind::TIMESTAMP:
      return true;
    case TypeKind::INTEGER:
      return !type->isIntervalYearMonth();
    case TypeKind::BIGINT:
      return !type->isIntervalDayTime() && !type->isTime();
    case TypeKind::HUGEINT:
      return type->isLongDecimal();
    default:
      return false;
  }
}

// Patch 146: the decimal digits of a second a cuDF timestamp type keeps, the
// measure reader.timestamp-unit is given in; nullopt for a type that is no
// timestamp of seconds or finer.
std::optional<uint8_t> timestampFractionDigits(cudf::type_id type) {
  switch (type) {
    case cudf::type_id::TIMESTAMP_SECONDS:
      return uint8_t{0};
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
      return uint8_t{3};
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
      return uint8_t{6};
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
      return uint8_t{9};
    default:
      return std::nullopt;
  }
}

// Patch 146: the file offset by which the cuDF reader assigns a row group to
// a split (rowGroupFileOffset() of CudfSplitReader.cpp, which follows cuDF's
// filter_row_groups_with_byte_range()).
int64_t gpuReaderRowGroupOffset(const cudf::io::parquet::RowGroup& rowGroup) {
  if (rowGroup.file_offset.has_value()) {
    return rowGroup.file_offset.value();
  }
  if (rowGroup.columns.front().file_offset != 0) {
    return rowGroup.columns.front().file_offset;
  }
  const auto& column = rowGroup.columns.front().meta_data;
  return column.dictionary_page_offset != 0
      ? std::min(column.dictionary_page_offset, column.data_page_offset)
      : column.data_page_offset;
}

// Patch 146: the file offset by which the Velox Parquet reader assigns a row
// group to a split (ParquetReader::filterRowGroups()). The footer cuDF
// decodes does not say whether a dictionary page offset of 0 was written or
// left out; 0 is taken as left out.
int64_t cpuReaderRowGroupOffset(const cudf::io::parquet::RowGroup& rowGroup) {
  if (rowGroup.file_offset.has_value() && rowGroup.file_offset.value() != 0) {
    return rowGroup.file_offset.value();
  }
  const auto& column = rowGroup.columns.front().meta_data;
  return column.dictionary_page_offset != 0 ? column.dictionary_page_offset
                                            : column.data_page_offset;
}

// Returns whether a row group at 'offset' belongs to the split of 'size'
// bytes at 'start', the test both readers make.
bool offsetInSplit(int64_t offset, uint64_t start, uint64_t size) {
  return !std::cmp_less(offset, start) &&
      static_cast<uint64_t>(offset) - start < size;
}

// Patch 146: whether the Velox Parquet reader and the cuDF Parquet reader
// return the same values for the top-level file column 'column' read as
// 'type', in the same cuDF type once the Velox ones are exported. True only
// for a leaf stored in the canonical form of its table type: the two readers
// do not share their coercions (an INT32 without annotation read as TINYINT
// stays INT32 in cuDF, a decimal of another precision or scale is rescaled by
// one and refused by the other), so a column stored any other way keeps its
// split on the cuDF reader. Follows to_type_id() of cuDF's Parquet reader,
// including that the deprecated converted type counts only without a logical
// type.
bool readersAgreeOnColumn(
    const cudf::io::parquet::SchemaElement& column,
    const Type& type) {
  using ConvertedType = cudf::io::parquet::ConvertedType;
  using LogicalType = cudf::io::parquet::LogicalType;
  using ParquetType = cudf::io::parquet::Type;

  if (column.num_children != 0 || !column.children_idx.empty() ||
      column.repetition_type ==
          cudf::io::parquet::FieldRepetitionType::REPEATED) {
    return false;
  }
  const bool hasLogicalType = column.logical_type.has_value();
  const auto logical =
      hasLogicalType ? column.logical_type->type : LogicalType::UNDEFINED;
  if (hasLogicalType && logical == LogicalType::UNDEFINED &&
      column.converted_type.has_value()) {
    // cuDF goes by the physical type, the Velox reader may go by the
    // converted type.
    return false;
  }
  const auto converted = !hasLogicalType && column.converted_type.has_value()
      ? column.converted_type.value()
      : ConvertedType::UNKNOWN;
  const bool annotated =
      logical != LogicalType::UNDEFINED || converted != ConvertedType::UNKNOWN;

  const auto signedInteger = [&](int8_t bitWidth, ConvertedType convertedType) {
    return hasLogicalType
        ? logical == LogicalType::INTEGER &&
            column.logical_type->is_signed() &&
            column.logical_type->bit_width() == bitWidth
        : converted == convertedType;
  };
  const auto decimal = [&]() {
    int32_t precision{0};
    int32_t scale{0};
    if (hasLogicalType) {
      if (logical != LogicalType::DECIMAL) {
        return false;
      }
      precision = column.logical_type->precision();
      scale = column.logical_type->scale();
    } else {
      if (converted != ConvertedType::DECIMAL) {
        return false;
      }
      precision = column.decimal_precision;
      scale = column.decimal_scale;
    }
    const auto [tablePrecision, tableScale] = getDecimalPrecisionScale(type);
    return precision == tablePrecision && scale == tableScale &&
        (column.type == ParquetType::INT32 ||
         column.type == ParquetType::INT64 ||
         column.type == ParquetType::FIXED_LEN_BYTE_ARRAY);
  };

  switch (type.kind()) {
    case TypeKind::BOOLEAN:
      return column.type == ParquetType::BOOLEAN && !annotated;
    case TypeKind::TINYINT:
      return column.type == ParquetType::INT32 &&
          signedInteger(8, ConvertedType::INT_8);
    case TypeKind::SMALLINT:
      return column.type == ParquetType::INT32 &&
          signedInteger(16, ConvertedType::INT_16);
    case TypeKind::INTEGER:
      if (type.isDate()) {
        return column.type == ParquetType::INT32 &&
            (hasLogicalType ? logical == LogicalType::DATE
                            : converted == ConvertedType::DATE);
      }
      return column.type == ParquetType::INT32 &&
          (!annotated || signedInteger(32, ConvertedType::INT_32));
    case TypeKind::BIGINT:
      if (type.isShortDecimal()) {
        return decimal();
      }
      return column.type == ParquetType::INT64 &&
          (!annotated || signedInteger(64, ConvertedType::INT_64));
    case TypeKind::HUGEINT:
      return type.isLongDecimal() && decimal();
    case TypeKind::REAL:
      return column.type == ParquetType::FLOAT && !annotated;
    case TypeKind::DOUBLE:
      return column.type == ParquetType::DOUBLE && !annotated;
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
      if (column.type != ParquetType::BYTE_ARRAY) {
        return false;
      }
      if (hasLogicalType) {
        return logical == LogicalType::UNDEFINED ||
            logical == LogicalType::STRING || logical == LogicalType::ENUM ||
            logical == LogicalType::JSON || logical == LogicalType::BSON;
      }
      return converted == ConvertedType::UNKNOWN ||
          converted == ConvertedType::UTF8 ||
          converted == ConvertedType::ENUM ||
          converted == ConvertedType::JSON || converted == ConvertedType::BSON;
    case TypeKind::TIMESTAMP:
      if (column.type == ParquetType::INT96) {
        return !annotated;
      }
      return column.type == ParquetType::INT64 &&
          (hasLogicalType ? logical == LogicalType::TIMESTAMP
                          : converted == ConvertedType::TIMESTAMP_MILLIS ||
                              converted == ConvertedType::TIMESTAMP_MICROS);
    default:
      return false;
  }
}

// Patch 146: whether 'e' says that the Velox reader does not take a file (an
// unsupported schema, encoding or option), in which case the split is left
// to the cuDF reader. A failed read, an exhausted memory pool or an internal
// error is the query's error with either reader.
bool isRefusalByCpuReader(const VeloxException& e) {
  const auto& code = e.errorCode();
  return code == error_code::kUnsupported ||
      code == error_code::kNotImplemented ||
      code == error_code::kSchemaMismatch ||
      code == error_code::kInvalidArgument;
}

// Returns whether 'e' reports exhausted or reclaimed memory, which no other
// reader can make up for.
bool isMemoryError(const VeloxException& e) {
  const auto& code = e.errorCode();
  return code == error_code::kMemCapExceeded ||
      code == error_code::kMemAborted || code == error_code::kMemAllocError ||
      code == error_code::kMemArbitrationFailure ||
      code == error_code::kMemArbitrationTimeout;
}

// Patch 146: whether the Velox data source reads the column of 'handle' the
// way this data source does, which goes by the handle's name and type alone:
// a handle that prunes subfields, extracts from the column or post-processes
// its values asks the Velox reader for more.
bool isPlainColumnHandle(
    const ::facebook::velox::connector::FileColumnHandle& handle) {
  return handle.requiredSubfields().empty() && handle.extractions().empty() &&
      !handle.postProcessor();
}

} // namespace

cudf::type_id CudfHiveDataSource::cpuReadTimestampType(
    cudf::type_id readerType) {
  return timestampFractionDigits(readerType).has_value()
      ? readerType
      : cudf::type_id::TIMESTAMP_MILLISECONDS;
}

void CudfHiveDataSource::setUpCpuSplitRead(
    const ColumnHandleMap& columnHandles,
    const std::shared_ptr<HiveConfig>& hiveConfig) {
  const auto* session = connectorQueryCtx_->sessionProperties();
  if (hiveConfig == nullptr || !cudfIsRegistered() ||
      !cudfHiveConfig_->smallSplitCpuReadSession(session)) {
    return;
  }
  // A scan that reads no file column takes its row counts from the footers
  // and one whose filter folded to false reads nothing: neither has a reader
  // to replace. A scan that samples rows or filters with a non-deterministic
  // function returns different rows from each reader by nature.
  if (readColumnNames_.empty() || remainingFilterRejectsAllRows_ ||
      sampleRate_ != 1 || !remainingFilterDeterministic_) {
    return;
  }
  // The Velox data source refuses a table column projected twice, and gives
  // a column handle's subfield pruning, extractions and post-processing a
  // meaning this data source does not.
  if (std::unordered_set<std::string>(
          outputSourceNames_.begin(), outputSourceNames_.end())
          .size() != outputSourceNames_.size()) {
    return;
  }
  for (const auto& [_, handle] : columnHandles) {
    const auto fileColumnHandle = std::dynamic_pointer_cast<
        const ::facebook::velox::connector::FileColumnHandle>(handle);
    if (fileColumnHandle == nullptr ||
        !isPlainColumnHandle(*fileColumnHandle)) {
      return;
    }
  }
  for (const auto& handle : tableHandle_->hiveFilterColumnHandles()) {
    if (!isPlainColumnHandle(*handle)) {
      return;
    }
  }
  // Every column read from the file, the filter-only ones included (their
  // values decide which rows pass), and every column handed on.
  bool readsTimestamp{false};
  for (const auto& name : readColumnNames_) {
    const auto& type = columnType(name);
    if (!cpuReadSupportsType(type)) {
      return;
    }
    readsTimestamp = readsTimestamp || type->isTimestamp();
  }
  for (const auto& type : outputType_->children()) {
    if (!cpuReadSupportsType(type)) {
      return;
    }
  }
  // The Velox reader shifts a TIMESTAMP partition value read as local time by
  // the session zone (FileSplitReader::timestampValueTimezone()), which the
  // constants of this data source do not follow.
  for (const auto& [_, partitionKey] : partitionKeys_) {
    if (partitionKey.type->isTimestamp()) {
      return;
    }
  }
  // The cuDF reader returns timestamps in the unit of
  // parquet.reader.timestamp_type, floored; the Velox reader floors to
  // reader.timestamp-unit and the export floors once more to the cuDF unit.
  // The two agree when the Velox unit is at least as fine as the cuDF one.
  const auto timestampType =
      cudfHiveConfig_->timestampTypeSession(session).id();
  const auto gpuDigits = timestampFractionDigits(timestampType);
  if (readsTimestamp &&
      (!gpuDigits.has_value() ||
       hiveConfig->readTimestampUnit(session) < gpuDigits.value())) {
    return;
  }

  // The order the Velox data source is asked for the output columns in: the
  // file columns, then the partition keys (see 'cpuOutputType_').
  std::vector<std::string> cpuOutputNames;
  std::vector<TypePtr> cpuOutputTypes;
  std::vector<column_index_t> cpuOutputChannels(outputType_->size());
  bool sameOrder{true};
  for (const bool fileColumns : {true, false}) {
    for (column_index_t i = 0; i < outputType_->size(); ++i) {
      if ((partitionKeys_.count(outputSourceNames_[i]) == 0) != fileColumns) {
        continue;
      }
      cpuOutputChannels[i] = static_cast<column_index_t>(cpuOutputNames.size());
      sameOrder = sameOrder && cpuOutputChannels[i] == i;
      cpuOutputNames.push_back(outputType_->nameOf(i));
      cpuOutputTypes.push_back(outputType_->childAt(i));
    }
    if (fileColumns) {
      numCpuOutputFileColumns_ = static_cast<uint32_t>(cpuOutputNames.size());
    }
  }
  if (sameOrder) {
    cpuOutputType_ = outputType_;
  } else {
    cpuOutputType_ = ROW(std::move(cpuOutputNames), std::move(cpuOutputTypes));
    cpuOutputChannels_ = std::move(cpuOutputChannels);
  }
  // The Velox data source compiles what is left of the table handle's
  // remaining filter once the filters on single columns are taken out of it,
  // and reads the columns of that rest the scan does not output after the
  // output columns. The columns the whole filter names bound them.
  if (const auto& tableRemainingFilter = tableHandle_->remainingFilter()) {
    const std::unordered_set<std::string> outputColumns(
        outputSourceNames_.begin(), outputSourceNames_.end());
    for (const auto& name : referencedInputFields(tableRemainingFilter)) {
      if (outputColumns.count(name) > 0) {
        continue;
      }
      ++numCpuFilterOnlyColumns_;
      if (partitionKeys_.count(name) == 0) {
        cpuFilterOnlyFileColumn_ = true;
      }
    }
  }

  hiveConfig_ = hiveConfig;
  columnHandles_ = columnHandles;
  // Without a timestamp column the export's unit goes unused, but has to be
  // one the export knows.
  readerTimestampType_ = cpuReadTimestampType(timestampType);
  smallSplitMaxRows_ = cudfHiveConfig_->smallSplitMaxRowsSession(session);
  smallSplitMaxBytes_ = cudfHiveConfig_->smallSplitMaxBytesSession(session);
  const auto& queryConfig = optimizeQueryCtx_->queryConfig();
  timestampTimeZone_ =
      queryConfig.get<std::string>(core::QueryConfig::kSessionTimezone);
  cpuReadBatchRows_ = preferredGpuBatchSizeRows(queryConfig);
  cpuSplitRead_ = true;

  // Patch 151: host batches leave this data source only for an operator that
  // registered for those of this task's scan: CompileState::compile() places
  // one behind the TableScan when the connector says its data source may hand
  // them on (CudfHiveConnector::hostBatchTimestampType()), and every other
  // consumer of a cuDF table scan takes device batches only. A data source
  // built outside a driver (a test, a tool) finds no registration.
  if (!cudfHiveConfig_->smallSplitCpuReadCoalesceSession(session)) {
    return;
  }
  const auto consumer = ScanHostBatchConsumers::find(
      connectorQueryCtx_->taskId(), connectorQueryCtx_->planNodeId());
  if (!consumer.has_value()) {
    return;
  }
  // Rows that go to a CPU operator as host batches skip the device, where a
  // timestamp is cut to the cuDF reader's unit. They keep the Velox reader's
  // unit instead, so they take that way only when the two units are one:
  // with a finer Velox unit the rows of the small splits would differ from
  // those the cuDF reader returns for the large ones.
  if (!consumer->copiesToDevice && readsTimestamp &&
      hiveConfig->readTimestampUnit(session) != gpuDigits.value()) {
    return;
  }
  cpuReadHostBatches_ = true;
  cpuReadRowsGoToDevice_ = consumer->copiesToDevice;
  projectedCpuBatches_ = cpuReadRowsGoToDevice_ &&
      cudfHiveConfig_->smallSplitProjectedBatchSizeSession(session);
  if (consumer->maxBatchRows > 0) {
    cpuReadBatchRows_ = std::min(cpuReadBatchRows_, consumer->maxBatchRows);
  }
}

CudfHiveDataSource::SplitRead CudfHiveDataSource::chooseSplitRead() {
  const auto* session = connectorQueryCtx_->sessionProperties();
  // A dynamic filter is applied by the Velox reader alone, so with one every
  // split it can read goes to it, whatever its size.
  const bool anySize = !dynamicFilters_.empty();

  // What the cuDF reader does not take from a Hive split: such a split keeps
  // the reader it has today.
  const auto hiveSplit =
      std::dynamic_pointer_cast<const HiveConnectorSplit>(connectorSplit_);
  if (hiveSplit != nullptr &&
      (hiveSplit->bucketConversion.has_value() ||
       hiveSplit->rowIdProperties.has_value() ||
       hiveSplit->columnMappingMode.has_value() ||
       !hiveSplit->physicalFilePath.empty())) {
    return SplitRead::kGpu;
  }
  // A partition key the split does not carry is NULL here; the Velox reader
  // looks for it in the file.
  for (const auto& [name, _] : partitionKeys_) {
    if (split_->partitionKeys.find(name) == split_->partitionKeys.end()) {
      return SplitRead::kGpu;
    }
  }

  // The footer is read here whichever reader the split gets (the cuDF reader
  // needs it to open), so the decision costs no I/O of its own. An ignored
  // missing file has none and ends in the cuDF reader's empty split.
  const auto* footerPtr = cudfSplitReader_->footer();
  if (footerPtr == nullptr || cudfSplitReader_->emptySplit()) {
    return SplitRead::kGpu;
  }
  const auto& footer = *footerPtr;
  if (footer.schema.empty()) {
    return SplitRead::kGpu;
  }

  // The row groups that start in the split's byte range. Both readers must
  // assign the same ones to the split: a row group that one of them counts
  // into this split and the other into its neighbor would be read twice or
  // not at all by a scan that reads the two splits with different readers.
  std::vector<cudf::size_type> rowGroups;
  for (size_t i = 0; i < footer.row_groups.size(); ++i) {
    const auto& rowGroup = footer.row_groups[i];
    if (rowGroup.columns.empty()) {
      return SplitRead::kGpu;
    }
    const auto cpuOffset = cpuReaderRowGroupOffset(rowGroup);
    const bool inSplit = offsetInSplit(
        gpuReaderRowGroupOffset(rowGroup), split_->start, split_->size());
    if (cpuOffset <= 0 ||
        inSplit != offsetInSplit(cpuOffset, split_->start, split_->size())) {
      return SplitRead::kGpu;
    }
    if (inSplit) {
      rowGroups.push_back(static_cast<cudf::size_type>(i));
    }
  }

  const bool caseInsensitiveColumnNames =
      hiveConfig_->isFileColumnNamesReadAsLowerCase(session);
  const auto assignedGroups = rowGroups.size();
  // The statistics test the cuDF split reader prunes row groups with, under
  // the same switch.
  if (!rowGroups.empty() && !subfieldFilters_.empty() &&
      cudfHiveConfig_->hostRowGroupPruningSession(session)) {
    auto kept = pruneRowGroupsWithStatistics(
        std::span<const cudf::io::parquet::FileMetaData>(footerPtr, 1),
        std::vector<std::vector<cudf::size_type>>{rowGroups},
        subfieldFilters_,
        *getTableRowType(),
        caseInsensitiveColumnNames,
        nullptr);
    VELOX_CHECK_EQ(kept.size(), 1);
    rowGroups = std::move(kept.front());
  }
  // Key sketches: a split ends here when a sketch ruled out every row group
  // the statistics left: no row of it holds a value the filter above the
  // scan asks for. A row group the sketch test did not judge keeps the split.
  // A split that keeps a row group is sized below by all the row groups the
  // statistics left, as before: the Velox reader, which does not know the
  // sketches, would read them all. The cuDF reader leaves the others out
  // itself.
  if (!rowGroups.empty() && keySketchPruning_ != nullptr &&
      cudfSplitReader_->testKeySketches() &&
      std::ranges::all_of(rowGroups, [&](auto rowGroup) {
        return cudfSplitReader_->keySketchRuledOut(rowGroup);
      })) {
    ioStats_->addCounter("cudfKeySketchSplitsSkipped", RuntimeCounter(1));
    return SplitRead::kNone;
  }
  if (rowGroups.empty()) {
    return SplitRead::kNone;
  }

  const auto fileColumnName = [&](const std::string& name) {
    return caseInsensitiveColumnNames
        ? functions::stringImpl::utf8StrToLowerCopy(name)
        : name;
  };

  // Small: the rows of the kept row groups and the uncompressed bytes of
  // their chunks of the read columns. A nested column counts every leaf under
  // it.
  if (!anySize) {
    uint64_t numRows{0};
    uint64_t readColumnBytes{0};
    for (const auto index : rowGroups) {
      const auto& rowGroup = footer.row_groups[index];
      numRows += static_cast<uint64_t>(std::max<int64_t>(0, rowGroup.num_rows));
      if (numRows > smallSplitMaxRows_) {
        return SplitRead::kGpu;
      }
      for (const auto& chunk : rowGroup.columns) {
        const auto& path = chunk.meta_data.path_in_schema;
        if (!path.empty() &&
            readColumnSet_.count(fileColumnName(path.front())) > 0) {
          readColumnBytes += static_cast<uint64_t>(std::max<int64_t>(
              0, chunk.meta_data.total_uncompressed_size));
        }
      }
      if (readColumnBytes > smallSplitMaxBytes_) {
        return SplitRead::kGpu;
      }
    }
  }

  // An Arrow schema stored in the file may change the types cuDF returns.
  if (cudfHiveConfig_->isUseArrowSchemaSession(session)) {
    for (const auto& keyValue : footer.key_value_metadata) {
      if (keyValue.key == "ARROW:schema") {
        return SplitRead::kGpu;
      }
    }
  }

  // Every read column is a top-level column of the file that both readers
  // find and read alike. The cuDF reader finds a column by its name; the
  // Velox reader, unless use_column_names is set, by the position the table
  // schema gives it, so the two must name the same file column.
  const auto& root = footer.schema.front();
  std::vector<std::string> fileColumnNames;
  fileColumnNames.reserve(root.children_idx.size());
  for (const auto childIndex : root.children_idx) {
    if (childIndex < 0 ||
        static_cast<size_t>(childIndex) >= footer.schema.size()) {
      return SplitRead::kGpu;
    }
    fileColumnNames.push_back(fileColumnName(footer.schema[childIndex].name));
  }
  const auto& dataColumns = tableHandle_->dataColumns();
  const bool byPosition =
      dataColumns != nullptr && !hiveConfig_->useColumnNames(session);
  for (const auto& name : readColumnNames_) {
    const auto first =
        std::find(fileColumnNames.begin(), fileColumnNames.end(), name);
    if (first == fileColumnNames.end() ||
        std::find(first + 1, fileColumnNames.end(), name) !=
            fileColumnNames.end()) {
      return SplitRead::kGpu;
    }
    const auto fileIndex =
        static_cast<size_t>(std::distance(fileColumnNames.begin(), first));
    if (byPosition) {
      const auto tableIndex = dataColumns->getChildIdxIfExists(name);
      if (!tableIndex.has_value() || tableIndex.value() != fileIndex) {
        return SplitRead::kGpu;
      }
    }
    if (!readersAgreeOnColumn(
            footer.schema[root.children_idx[fileIndex]], *columnType(name))) {
      return SplitRead::kGpu;
    }
  }

  // Mapping by position, the Velox Parquet reader returns NULL for a
  // top-level column whose output channel is not below the number of file
  // columns it follows, no more than the table schema lists (see
  // 'cpuOutputType_'). The file columns the scan outputs lead the Velox data
  // source's output, so they stay below it unless they outnumber the file's.
  // A file column that data source reads for its remaining filter alone
  // comes after every output column, the partition keys included, and may
  // not: the filter would see NULLs and drop rows.
  if (!hiveConfig_->useColumnNames(session)) {
    const auto numFileColumns = dataColumns != nullptr
        ? std::min<size_t>(fileColumnNames.size(), dataColumns->size())
        : fileColumnNames.size();
    if (numCpuOutputFileColumns_ > numFileColumns) {
      return SplitRead::kGpu;
    }
    if (cpuFilterOnlyFileColumn_ &&
        cpuOutputType_->size() + numCpuFilterOnlyColumns_ > numFileColumns) {
      return SplitRead::kGpu;
    }
  }
  if (projectedCpuBatches_ && !anySize && rowGroups.size() == assignedGroups) {
    projectedGroups_ = projectedCpuGroups(footer, rowGroups);
  }
  return SplitRead::kCpu;
}

namespace {
constexpr uint64_t kCpuReadBytes = 64ULL << 20;
constexpr uint64_t kProjectedReadRows = 8'192;
} // namespace

std::vector<CudfHiveDataSource::CpuProjectedGroup>
CudfHiveDataSource::projectedCpuGroups(
    const cudf::io::parquet::FileMetaData& footer,
    const std::vector<cudf::size_type>& rowGroups) const {
  namespace pq = cudf::io::parquet;
  // Only ordinary flat reads, in the verified file mapping above. Do not
  // assume which groups or rows the CPU reader will skip for a filter.
  if (!partitionKeys_.empty() || optimizedRemainingFilter_ ||
      readColumnNames_ != outputSourceNames_ || rowGroups.size() > 64 ||
      outputSourceNames_.size() > 16 ||
      std::none_of(rowGroups.begin(), rowGroups.end(), [&](auto i) {
        return footer.row_groups[i].total_byte_size >
            static_cast<int64_t>(kCpuReadBytes);
      })) {
    return {};
  }
  for (const auto& [field, filter] : subfieldFilters_) {
    if (field.path().size() != 1 ||
        filter->kind() != common::FilterKind::kIsNotNull ||
        !readColumnSet_.contains(field.baseName())) {
      return {};
    }
  }
  std::vector<CpuProjectedGroup> groups;
  groups.reserve(rowGroups.size());
  for (const auto i : rowGroups) {
    const auto& group = footer.row_groups[i];
    if (group.num_rows <= 0 || group.num_rows > 131'072) {
      return {};
    }
    auto& plan = groups.emplace_back();
    plan.remainingRows = static_cast<uint64_t>(group.num_rows);
    plan.spareBytes = kCpuReadBytes;
    for (column_index_t col = 0; col < outputSourceNames_.size(); ++col) {
      const auto& name = outputSourceNames_[col];
      const pq::ColumnChunkMetaData* meta = nullptr;
      for (const auto& chunk : group.columns) {
        const auto& path = chunk.meta_data.path_in_schema;
        if (path.size() != 1 || path.front() != name) {
          continue;
        }
        if (meta || chunk.schema_idx <= 0 ||
            static_cast<size_t>(chunk.schema_idx) >= footer.schema.size()) {
          return {};
        }
        const auto& field = footer.schema[chunk.schema_idx];
        if (field.parent_idx != 0 || field.name != name ||
            field.max_repetition_level != 0 || field.max_definition_level > 1 ||
            field.type != chunk.meta_data.type) {
          return {};
        }
        meta = &chunk.meta_data;
      }
      if (!meta || meta->num_values != group.num_rows ||
          meta->total_uncompressed_size <= 0 ||
          meta->total_compressed_size <= 0 ||
          meta->total_uncompressed_size > static_cast<int64_t>(kCpuReadBytes)) {
        return {};
      }
      // IS NOT NULL is a no-op only if the footer proves that it is.
      for (const auto& [field, filter] : subfieldFilters_) {
        if (field.baseName() == name && meta->statistics.null_count != 0) {
          return {};
        }
      }
      // Charge the whole selected chunk plus space for its scalar values,
      // indices, validity and offsets. PLAIN strings store every character
      // in the chunk. A dictionary needs a separate bound on expansion.
      const auto bytes = static_cast<uint64_t>(meta->total_uncompressed_size) +
          64 * plan.remainingRows;
      if (bytes > plan.spareBytes) {
        return {};
      }
      plan.spareBytes -= bytes;
      if (meta->type != pq::Type::BYTE_ARRAY) {
        continue;
      }
      const auto kind = outputType_->childAt(col)->kind();
      if ((kind != TypeKind::VARCHAR && kind != TypeKind::VARBINARY) ||
          !meta->encoding_stats.has_value()) {
        return {};
      }
      const bool dictionary = meta->dictionary_page_offset > 0;
      bool hasData = false;
      for (const auto& stat : *meta->encoding_stats) {
        if (stat.page_type == pq::PageType::DICTIONARY_PAGE) {
          continue;
        }
        if (stat.page_type != pq::PageType::DATA_PAGE || stat.count <= 0) {
          return {};
        }
        const bool dictPage = stat.encoding == pq::Encoding::PLAIN_DICTIONARY ||
            stat.encoding == pq::Encoding::RLE_DICTIONARY;
        if (dictionary ? !dictPage : stat.encoding != pq::Encoding::PLAIN) {
          return {};
        }
        hasData = true;
      }
      if (!hasData) {
        return {};
      }
      if (dictionary) {
        plan.dictionaryChannels.push_back(col);
      }
    }
  }
  std::reverse(groups.begin(), groups.end());
  return groups;
}

void CudfHiveDataSource::advanceProjectedCpuRead(
    const RowVector& rows,
    uint64_t requested) {
  auto& group = projectedGroups_.back();
  const auto count = static_cast<uint64_t>(rows.size());
  const auto abandon = [&] {
    projectedGroups_.clear();
    ioStats_->addCounter("cudfScanCpuProjectedAbandoned", RuntimeCounter(1));
  };
  // ParquetRowReader::next never crosses a row group. A short read or an
  // unexpected filter invalidates the plan for all subsequent groups.
  if (count != std::min(requested, group.remainingRows)) {
    abandon();
    return;
  }
  group.remainingRows -= count;
  if (group.remainingRows == 0) {
    projectedGroups_.pop_back();
    return;
  }
  // The first read of a dictionary group always used the original cap.
  // Parquet StringColumnReader returns the indices over the complete
  // PageReader dictionary, even if this batch references only a few keys.
  // Bound the remaining rows by its largest value, never an average.
  for (const auto col : group.dictionaryChannels) {
    const auto* child = rows.childAt(col)->loadedVector();
    if (child->encoding() != VectorEncoding::Simple::DICTIONARY) {
      abandon();
      return;
    }
    const auto* dict = child->valueVector()->as<FlatVector<StringView>>();
    if (dict == nullptr || dict->mayHaveNulls() || dict->size() <= 0 ||
        dict->size() > 131'072) {
      abandon();
      return;
    }
    uint64_t largest = 0;
    for (vector_size_t i = 0; i < dict->size(); ++i) {
      largest = std::max<uint64_t>(largest, dict->valueAtFast(i).size());
    }
    if (largest > group.spareBytes / group.remainingRows) {
      abandon();
      return;
    }
    group.spareBytes -= largest * group.remainingRows;
  }
  group.dictionaryChannels.clear();
}

void CudfHiveDataSource::ensureCpuDataSource() {
  if (cpuDataSource_ != nullptr) {
    return;
  }
  cpuDataSource_ =
      std::make_unique<::facebook::velox::connector::hive::HiveDataSource>(
          cpuOutputType_,
          tableHandle_,
          columnHandles_,
          fileHandleFactory_,
          executor_,
          connectorQueryCtx_,
          hiveConfig_);
  for (const auto& [channel, filter] : dynamicFilters_) {
    cpuDataSource_->addDynamicFilter(cpuOutputChannel(channel), filter);
  }
}

column_index_t CudfHiveDataSource::cpuOutputChannel(
    column_index_t outputChannel) const {
  if (cpuOutputChannels_.empty()) {
    return outputChannel;
  }
  VELOX_CHECK_LT(outputChannel, cpuOutputChannels_.size());
  return cpuOutputChannels_[outputChannel];
}

bool CudfHiveDataSource::startCpuSplitRead() {
  // The Velox data source reads Hive splits. A Hive split goes to it as the
  // scan received it; a cuDF split is spelled out as one.
  std::shared_ptr<ConnectorSplit> cpuSplit = connectorSplit_;
  if (std::dynamic_pointer_cast<HiveConnectorSplit>(connectorSplit_) ==
      nullptr) {
    cpuSplit = std::make_shared<HiveConnectorSplit>(
        split_->connectorId,
        split_->filePath,
        dwio::common::FileFormat::PARQUET,
        split_->start,
        split_->length,
        split_->partitionKeys,
        std::nullopt,
        std::unordered_map<std::string, std::string>{},
        std::shared_ptr<std::string>{},
        std::unordered_map<std::string, std::string>{},
        split_->splitWeight,
        split_->cacheable,
        split_->infoColumns,
        split_->properties);
  }
  // Counts and logs a split the Velox reader did not take.
  const auto refused = [&](const VeloxException& e) {
    cpuReadRefusedSplits_.fetch_add(1, std::memory_order_relaxed);
    LOG_FIRST_N(WARNING, 10)
        << "cuDF table scan: the Velox reader refused "
        << connectorSplit_->toString() << " (" << e.message()
        << "); the split is read by the cuDF reader";
  };
  if (cpuDataSource_ == nullptr) {
    try {
      ensureCpuDataSource();
    } catch (const VeloxException& e) {
      // The constructor reads nothing, so what it raises is about the scan:
      // the Velox data source does not take it, and no later split of this
      // data source is offered to it. With a dynamic filter the cuDF reader
      // cannot stand in.
      if (!dynamicFilters_.empty() || isMemoryError(e)) {
        throw;
      }
      cpuSplitRead_ = false;
      refused(e);
      return false;
    }
  }
  try {
    cpuDataSource_->addSplit(std::move(cpuSplit));
  } catch (const VeloxException& e) {
    if (!dynamicFilters_.empty() || !isRefusalByCpuReader(e)) {
      throw;
    }
    // A data source that refused a split may be left holding it.
    cpuDataSource_.reset();
    refused(e);
    return false;
  }
  cpuReadRows_.clear();
  numCpuReadRows_ = 0;
  cpuReadSplitDone_ = false;
  preloadedCpuRows_.clear();
  nextPreloadedCpuRows_ = 0;
  preloadedCpuSplitDone_ = false;
  cpuReadSplits_.fetch_add(1, std::memory_order_relaxed);
  if (projectedCpuBatches_) {
    ioStats_->addCounter(
        projectedGroups_.empty() ? "cudfScanCpuProjectedFallbackSplits"
                                 : "cudfScanCpuProjectedBatchSplits",
        RuntimeCounter(1));
  }
  return true;
}

std::optional<RowVectorPtr> CudfHiveDataSource::nextCpuSplitRead(
    velox::ContinueFuture& future) {
  VELOX_CHECK_NOT_NULL(cpuDataSource_, "No Velox data source for the split.");
  {
    // Patch 62 holds for these splits too: under device memory pressure the
    // operators downstream drain before this leaf copies another batch to the
    // device, with the same bound per batch. No chunk-read slot and no byte
    // budget is involved: the batch is a few megabytes and nothing is decoded
    // on the device.
    // Patch 151: not for rows that go to a CPU operator as host batches.
    const auto& config = cudf_velox::CudfConfig::getInstance();
    if (!cpuReadSplitDone_ && cpuReadRowsGoToDevice_ &&
        config.scanMemoryWaitFraction > 0 &&
        memoryWaitedMs_ < config.scanMemoryWaitMaxMs &&
        !cudf_velox::currentTaskCancelled() &&
        deviceMemoryLow(config.scanMemoryWaitFraction)) {
      const auto delayMs = std::min<int64_t>(200, 20 + memoryWaitedMs_ / 4);
      memoryWaitedMs_ += delayMs;
      totalMemoryWaits_.fetch_add(1, std::memory_order_relaxed);
      totalMemoryWaitMs_.fetch_add(delayMs, std::memory_order_relaxed);
      future = folly::futures::sleep(std::chrono::milliseconds(delayMs));
      return std::nullopt;
    }
    memoryWaitedMs_ = 0;
  }
  // The batch size TableScan asks for follows the device batches this scan
  // returned (after one of 100,000 rows it asks for a handful), so the Velox
  // reader is asked for what is left of a device batch instead, bounded by
  // the bytes its footer estimate gives a row.
  while (!cpuReadSplitDone_ && numCpuReadRows_ < cpuReadBatchRows_) {
    RowVectorPtr rows;
    if (nextPreloadedCpuRows_ < preloadedCpuRows_.size()) {
      // Patch 161: read ahead by the thread that prepared the split. A batch
      // that would take the device batch past its size waits for the next.
      auto& preloaded = preloadedCpuRows_[nextPreloadedCpuRows_];
      if (numCpuReadRows_ > 0 &&
          numCpuReadRows_ + preloaded->size() > cpuReadBatchRows_) {
        break;
      }
      rows = std::move(preloaded);
      ++nextPreloadedCpuRows_;
    } else if (preloadedCpuSplitDone_) {
      cpuReadSplitDone_ = true;
      break;
    } else {
      auto batch = readCpuSplitBatch(
          static_cast<uint64_t>(cpuReadBatchRows_ - numCpuReadRows_), future);
      if (!batch.has_value()) {
        return std::nullopt;
      }
      rows = std::move(batch).value();
      if (rows == nullptr) {
        cpuReadSplitDone_ = true;
        break;
      }
    }
    if (cpuReadHostBatches_) {
      // Patch 151: the operator behind the TableScan merges the host batches
      // of this and the other CPU-read splits, or hands them to a CPU
      // operator. Nothing is collected here and nothing goes to the device.
      const auto numRows = static_cast<uint64_t>(rows->size());
      completedRows_ += numRows;
      cpuReadOutputRows_.fetch_add(numRows, std::memory_order_relaxed);
      cpuReadBatches_.fetch_add(1, std::memory_order_relaxed);
      numCpuReadHostBatches_.fetch_add(1, std::memory_order_relaxed);
      return rows;
    }
    numCpuReadRows_ += rows->size();
    cpuReadRows_.push_back(std::move(rows));
  }
  if (cpuReadRows_.empty()) {
    // The end of the split with nothing left to hand on.
    return nullptr;
  }
  return cpuReadRowsToDevice();
}

std::optional<RowVectorPtr> CudfHiveDataSource::readCpuSplitBatch(
    uint64_t maxRows,
    velox::ContinueFuture& future) {
  for (;;) {
    auto numRowsToRead = maxRows;
    if (const auto rowBytes = cpuDataSource_->estimatedRowSize();
        rowBytes > 0) {
      numRowsToRead = std::min<uint64_t>(
          numRowsToRead, std::max<uint64_t>(1, kCpuReadBytes / rowBytes));
    }
    const auto original = numRowsToRead;
    if (!projectedGroups_.empty()) {
      const auto& group = projectedGroups_.back();
      if (group.dictionaryChannels.empty()) {
        numRowsToRead = std::max(
            original,
            std::min({maxRows, group.remainingRows, kProjectedReadRows}));
      }
    }
    auto batch = cpuDataSource_->next(numRowsToRead, future);
    if (!batch.has_value()) {
      return std::nullopt;
    }
    auto rows = std::move(batch).value();
    if (rows == nullptr || rows->size() == 0) {
      projectedGroups_.clear();
      if (rows == nullptr) {
        return nullptr;
      }
      continue;
    }
    // The reader fills a lazy column from the state of this read, so it is
    // loaded before the reader moves on, as CudfFromVelox loads its input.
    for (auto& child : rows->children()) {
      child->loadedVector();
    }
    rows->loadedVector();
    if (!projectedGroups_.empty()) {
      if (numRowsToRead > original) {
        ioStats_->addCounter("cudfScanCpuProjectedLargerReads", RuntimeCounter(1));
        ioStats_->addCounter(
            "cudfScanCpuProjectedReadRows",
            RuntimeCounter(static_cast<int64_t>(numRowsToRead)));
      }
      advanceProjectedCpuRead(*rows, numRowsToRead);
    }
    if (!cpuOutputChannels_.empty()) {
      // Back to the order of the scan's output.
      std::vector<VectorPtr> children;
      children.reserve(cpuOutputChannels_.size());
      for (const auto channel : cpuOutputChannels_) {
        children.push_back(rows->childAt(channel));
      }
      rows = std::make_shared<RowVector>(
          pool_, outputType_, nullptr, rows->size(), std::move(children));
    }
    return rows;
  }
}

void CudfHiveDataSource::preloadCpuSplitRows() {
  // The whole split: a small split is at most cudf.hive.small-split-max-rows
  // rows. A reader that waits (nothing does today) leaves the rest to the
  // driver, whose data source adopts the reader where this one stopped.
  uint64_t numRows{0};
  while (!preloadedCpuSplitDone_) {
    velox::ContinueFuture future{velox::ContinueFuture::makeEmpty()};
    auto batch =
        readCpuSplitBatch(static_cast<uint64_t>(cpuReadBatchRows_), future);
    if (!batch.has_value()) {
      break;
    }
    auto rows = std::move(batch).value();
    if (rows == nullptr) {
      preloadedCpuSplitDone_ = true;
      break;
    }
    numRows += rows->size();
    preloadedCpuRows_.push_back(std::move(rows));
  }
  cpuReadPreloadedSplits_.fetch_add(1, std::memory_order_relaxed);
  cpuReadPreloadedRows_.fetch_add(numRows, std::memory_order_relaxed);
}

RowVectorPtr CudfHiveDataSource::cpuReadRowsToDevice() {
  uint64_t convertNanos{0};
  RowVectorPtr output;
  {
    NanosecondWallTimer timer(&convertNanos);
    ensureCudaContextForThread();
    // One flat host batch on a stream of this thread's pool, converted with
    // the output memory resource: what CudfFromVelox does with the batches of
    // a CPU table scan.
    auto rows = mergeRowVectors(cpuReadRows_, pool_);
    cpuReadRows_.clear();
    numCpuReadRows_ = 0;
    const auto numRows = rows->size();
    auto stream = cudfGlobalStreamPool().get_stream();
    std::unique_ptr<cudf::table> table;
    if (rows->childrenSize() == 0) {
      // A cuDF table without columns carries no row count; the CudfVector
      // does.
      table = std::make_unique<cudf::table>();
    } else {
      table = with_arrow::toCudfTable(
          rows,
          pool_,
          stream,
          get_output_mr(),
          timestampTimeZone_,
          readerTimestampType_);
      VELOX_CHECK_NOT_NULL(table);
      VELOX_CHECK_EQ(
          static_cast<size_t>(table->num_columns()), outputType_->size());
      // The operators downstream concatenate the batches of the two readers,
      // which takes equal column types.
      for (cudf::size_type i = 0; i < table->num_columns(); ++i) {
        const auto& type = outputType_->childAt(i);
        const auto expected = type->isTimestamp()
            ? cudf::data_type{readerTimestampType_}
            : veloxToCudfDataType(type);
        VELOX_CHECK(
            table->get_column(i).type() == expected,
            "A split read by the Velox reader gave a column another cuDF type "
            "than the cuDF reader gives it; set {} to false: {}",
            CudfHiveConfig::kSmallSplitCpuReadSession,
            outputType_->nameOf(i));
      }
    }
    output = wrapScanOutput(std::move(table), numRows, stream);
    cpuReadOutputRows_.fetch_add(numRows, std::memory_order_relaxed);
  }
  cpuReadBatches_.fetch_add(1, std::memory_order_relaxed);
  cpuReadConvertNanos_.fetch_add(convertNanos, std::memory_order_relaxed);
  return output;
}

void CudfHiveDataSource::addDynamicFilter(
    column_index_t outputChannel,
    const std::shared_ptr<facebook::velox::common::Filter>& filter) {
  if (!cpuSplitRead_) {
    VELOX_NYI(
        "Dynamic filters not yet implemented by cudf::CudfHiveConnector.");
  }
  // The filter of a channel replaces the one before it: TableScan merges what
  // it pushes down with the channel's earlier filters.
  projectedGroups_.clear();
  dynamicFilters_[outputChannel] = filter;
  if (cpuDataSource_ != nullptr) {
    cpuDataSource_->addDynamicFilter(cpuOutputChannel(outputChannel), filter);
  }
}

void CudfHiveDataSource::cancel() {
  if (cpuDataSource_ != nullptr) {
    cpuDataSource_->cancel();
  }
}

void CudfHiveDataSource::accountSplitBytes() {
  // TODO: `completedBytes_` should be updated in `next()` as we read more and
  // more table bytes. cuDF doesn't expose consistent per-read byte accounting
  // for every data source yet, so report the nominal file range covered by
  // this split, clamped to the file boundary. In particular, don't charge the
  // whole file for each bounded split.
  const auto accountBytes = [&](uint64_t fileSize) {
    if (split_->start < fileSize) {
      completedBytes_ += std::min(split_->size(), fileSize - split_->start);
    }
  };
  if (const auto fileSize = split_->fileSize()) {
    // fileSize() only reports non-negative sizes.
    accountBytes(static_cast<uint64_t>(*fileSize));
    return;
  }
  // The split does not carry the size, so open the file for it. On S3 the
  // open costs a HEAD request.
  try {
    const auto fileHandleKey = FileHandleKey{
        .filename = split_->filePath,
        .tokenProvider = connectorQueryCtx_->fsTokenProvider()};
    auto fileProperties = FileProperties{};
    auto const fileHandleCachePtr = fileHandleFactory_->generate(
        fileHandleKey, &fileProperties, ioStats_ ? ioStats_.get() : nullptr);
    if (fileHandleCachePtr.get() and fileHandleCachePtr.get()->file) {
      accountBytes(fileHandleCachePtr->file->size());
    }
  } catch (const std::exception& e) {
    // Unable to get the file size, log a warning and continue
    LOG(WARNING) << "Failed to get file size for " << split_->filePath << ": "
                 << e.what();
  }
}

void CudfHiveDataSource::addSplit(std::shared_ptr<ConnectorSplit> split) {
  ensureCudaContextForThread();
  // Virtual method for class-specific conversion of the split
  convertSplit(split);
  partitionKeyScalars_.clear();
  adaptiveLimitsDecided_ = false;
  splitRead_ = SplitRead::kGpu;
  projectedGroups_.clear();
  if (cpuSplitRead_) {
    connectorSplit_ = split;
  }

  // A partition key filter the split fails rejects every row of it, so open
  // nothing.
  splitSkipped_ = !partitionKeyFiltersAcceptSplit();
  if (splitSkipped_) {
    cudfSplitReader_.reset();
    recordSkippedSplit();
    return;
  }

  cudfSplitReader_ = createCudfSplitReader();

  // No row of the split can pass the filter, so open nothing.
  if (remainingFilterRejectsAllRows_) {
    recordSkippedSplit();
    return;
  }

  // Patch 146: the footer decides which reader the split gets. A small split
  // goes to the Velox reader and one without a row group to read ends here;
  // neither opens a cuDF reader, starts a fetch, joins a shared read or takes
  // part in the chunk-read admission of next().
  if (cpuSplitRead_) {
    splitRead_ = chooseSplitRead();
    if (splitRead_ == SplitRead::kCpu && !startCpuSplitRead()) {
      projectedGroups_.clear();
      splitRead_ = SplitRead::kGpu;
    }
    if (splitRead_ != SplitRead::kGpu) {
      // Patch 144: the footer came through the parsed-footer cache here too.
      const auto& footerCacheStats = cudfSplitReader_->footerCacheStats();
      footerCacheHits_.fetch_add(
          footerCacheStats.hits, std::memory_order_relaxed);
      footerCacheMisses_.fetch_add(
          footerCacheStats.misses, std::memory_order_relaxed);
      footerCacheEvictions_.fetch_add(
          footerCacheStats.evictions, std::memory_order_relaxed);
      // The cuDF reader reads nothing of this split, so the sketches its
      // test found missing are asked for now.
      cudfSplitReader_->requestMissingKeySketches();
      cudfSplitReader_.reset();
      if (splitRead_ == SplitRead::kNone) {
        ++runtimeStats_.processedSplits;
        footerOnlySplits_.fetch_add(1, std::memory_order_relaxed);
      }
      accountSplitBytes();
      // Patch 161: a split prepared ahead of its driver is read here, on the
      // thread that prepares it.
      if (splitRead_ == SplitRead::kCpu && split->dataSource != nullptr &&
          cudfHiveConfig_->smallSplitCpuReadPreloadRowsSession(
              connectorQueryCtx_->sessionProperties())) {
        preloadCpuSplitRows();
      }
      return;
    }
    // An ignored missing file has no row for a filter to drop.
    if (!dynamicFilters_.empty() && !cudfSplitReader_->emptySplit()) {
      VELOX_NYI(
          "A dynamic filter cannot be applied to a split only the cuDF reader reads: {}",
          split_->filePath);
    }
  }

  // An empty split has no footer to build the filter from.
  if (const auto* fileFooter =
          hasDecimalSubfieldFilter_ ? cudfSplitReader_->footer() : nullptr) {
    const auto readerFilterType = getTableRowType();
    const HiveConfig hiveConfig(cudfHiveConfig_->config());
    const auto fileColumnNamesReadAsLowerCase =
        hiveConfig.isFileColumnNamesReadAsLowerCase(
            connectorQueryCtx_->sessionProperties());
    pushdownFilterTree_ = cudf::ast::tree{};
    pushdownFilterScalars_.clear();
    const auto decimalTypes = parquetDecimalTypes(
        fileFooter->schema, readerFilterType, fileColumnNamesReadAsLowerCase);
    const auto& filter = createAstFromSubfieldFilters(
        subfieldFilters_,
        pushdownFilterTree_,
        pushdownFilterScalars_,
        readerFilterType,
        &decimalTypes,
        cudfHiveConfig_
            ->timestampTypeSession(connectorQueryCtx_->sessionProperties())
            .id());
    cudfSplitReader_->setPushdownFilter(&filter);
  }
  cudfSplitReader_->prepareSplit(runtimeStats_);

  // Patch 144: what the parsed-footer cache did for the split, and whether
  // its footer left it nothing to read. A preloaded split is prepared by
  // another data source, whose counters setFromDataSource() carries over.
  const auto& footerCacheStats = cudfSplitReader_->footerCacheStats();
  footerCacheHits_.fetch_add(footerCacheStats.hits, std::memory_order_relaxed);
  footerCacheMisses_.fetch_add(
      footerCacheStats.misses, std::memory_order_relaxed);
  footerCacheEvictions_.fetch_add(
      footerCacheStats.evictions, std::memory_order_relaxed);
  if (cudfSplitReader_->nothingToRead()) {
    splitsWithoutRowGroups_.fetch_add(1, std::memory_order_relaxed);
  }

  // An ignored missing file leaves nothing to read.
  if (cudfSplitReader_->emptySplit()) {
    return;
  }

  // Parse the split's partition values once, on the stream next() expands
  // them into columns on. Patch 144: not for a split with nothing to read,
  // which produces no batch to expand them into (each scalar is a device
  // allocation).
  if (!cudfSplitReader_->nothingToRead()) {
    partitionKeyScalars_ = makePartitionKeyScalars(cudfSplitReader_->stream());
  }

  // Patch 117: the first scan of this split in the query reads it for the
  // others, which fetch nothing until they know whether it published.
  joinSharedScan();

  // Check if preloaded splits should start pre-fetching the first pass of
  // column chunks.
  const bool isPreloadedSplit = split->dataSource != nullptr;
  if (isPreloadedSplit && !sharedFollower() &&
      cudfHiveConfig_->preloadColumnChunksSession(
          connectorQueryCtx_->sessionProperties())) {
    cudfSplitReader_->startColumnChunkFetch();
  }

  accountSplitBytes();
}

void CudfHiveDataSource::setFromDataSource(std::unique_ptr<DataSource> source) {
  ensureCudaContextForThread();
  auto* preparedSource = checkedPointerCast<CudfHiveDataSource>(source.get());

  split_ = std::move(preparedSource->split_);
  splitSkipped_ = preparedSource->splitSkipped_;
  runtimeStats_.skippedSplits += preparedSource->runtimeStats_.skippedSplits;
  runtimeStats_.processedSplits +=
      preparedSource->runtimeStats_.processedSplits;
  runtimeStats_.skippedSplitBytes +=
      preparedSource->runtimeStats_.skippedSplitBytes;
  completedBytes_ += preparedSource->completedBytes_;
  completedRows_ += preparedSource->completedRows_;
  // Patch 144: the split's footer was looked up while 'source' prepared it.
  footerCacheHits_.fetch_add(
      preparedSource->footerCacheHits_.load(std::memory_order_relaxed),
      std::memory_order_relaxed);
  footerCacheMisses_.fetch_add(
      preparedSource->footerCacheMisses_.load(std::memory_order_relaxed),
      std::memory_order_relaxed);
  footerCacheEvictions_.fetch_add(
      preparedSource->footerCacheEvictions_.load(std::memory_order_relaxed),
      std::memory_order_relaxed);
  splitsWithoutRowGroups_.fetch_add(
      preparedSource->splitsWithoutRowGroups_.load(std::memory_order_relaxed),
      std::memory_order_relaxed);

  // Patch 146: the reader 'source' chose for the split, and what it counted
  // while preparing it.
  splitRead_ = preparedSource->splitRead_;
  projectedGroups_.clear();
  if (splitRead_ == SplitRead::kCpu && projectedCpuBatches_ &&
      dynamicFilters_.empty()) {
    projectedGroups_ = std::move(preparedSource->projectedGroups_);
  }
  connectorSplit_ = std::move(preparedSource->connectorSplit_);
  cpuReadSplits_.fetch_add(
      preparedSource->cpuReadSplits_.load(std::memory_order_relaxed),
      std::memory_order_relaxed);
  footerOnlySplits_.fetch_add(
      preparedSource->footerOnlySplits_.load(std::memory_order_relaxed),
      std::memory_order_relaxed);
  cpuReadRefusedSplits_.fetch_add(
      preparedSource->cpuReadRefusedSplits_.load(std::memory_order_relaxed),
      std::memory_order_relaxed);
  cpuReadRows_.clear();
  numCpuReadRows_ = 0;
  cpuReadSplitDone_ = false;
  // Patch 161: the rows 'source' read ahead. They live in the scan's pool,
  // which both data sources allocate from.
  preloadedCpuRows_ = std::move(preparedSource->preloadedCpuRows_);
  nextPreloadedCpuRows_ = 0;
  preloadedCpuSplitDone_ = preparedSource->preloadedCpuSplitDone_;
  cpuReadPreloadedSplits_.fetch_add(
      preparedSource->cpuReadPreloadedSplits_.load(std::memory_order_relaxed),
      std::memory_order_relaxed);
  cpuReadPreloadedRows_.fetch_add(
      preparedSource->cpuReadPreloadedRows_.load(std::memory_order_relaxed),
      std::memory_order_relaxed);
  if (splitRead_ == SplitRead::kCpu) {
    // The Velox data source of 'source' reads with the query context of
    // 'source', which goes with it; this one's adopts the prepared split the
    // way TableScan hands a prepared CPU data source to the driver's, and
    // keeps its own dynamic filters.
    VELOX_CHECK_NOT_NULL(
        hiveConfig_,
        "A split prepared for the Velox reader was handed to a data source that reads none");
    VELOX_CHECK_NOT_NULL(preparedSource->cpuDataSource_);
    ensureCpuDataSource();
    cpuDataSource_->setFromDataSource(
        std::move(preparedSource->cpuDataSource_));
  }

  // Drop the reader of the previous split before replacing the AST storage it
  // references below.
  cudfSplitReader_.reset();

  // The reader's Parquet filter references the AST expressions and literal
  // scalars owned by 'source', which is freed right after this call. Adopt that
  // storage so the reader keeps pointing at live expressions; the nodes are
  // heap-allocated, so moving the owners does not move the expressions.
  subfieldScalars_ = std::move(preparedSource->subfieldScalars_);
  subfieldTree_ = std::move(preparedSource->subfieldTree_);
  subfieldFilterAst_ = preparedSource->subfieldFilterAst_;
  pushdownFilterScalars_ = std::move(preparedSource->pushdownFilterScalars_);
  pushdownFilterTree_ = std::move(preparedSource->pushdownFilterTree_);

  cudfSplitReader_ = std::move(preparedSource->cudfSplitReader_);
  partitionKeyScalars_ = std::move(preparedSource->partitionKeyScalars_);
  // Patch 87c: the adopted split has not had its adaptive-limit decision yet
  // (addSplit() ran on 'source', whose flag we take over).
  adaptiveLimitsDecided_ = preparedSource->adaptiveLimitsDecided_;
  // Patch 117: the split's shared-read registration moves over with it, so
  // that the prepared source's destructor does not give it up.
  if (sharedScanKey_ && sharedProducer_) {
    SharedScanResults::instance().giveUp(
        *sharedScanKey_, sharedScanOwnerId_, /*unshareable=*/false);
  }
  sharedScanKey_ = std::move(preparedSource->sharedScanKey_);
  preparedSource->sharedScanKey_.reset();
  sharedProducer_ = preparedSource->sharedProducer_;
  preparedSource->sharedProducer_ = false;
  sharedWaitedMs_ = 0;
  if (sharedScanKey_) {
    sharedScanOwnerId_ = preparedSource->sharedScanOwnerId_;
  }

  // A split a partition key filter rejected has no reader, nor has one the
  // Velox reader reads or the footer ended (Patch 146).
  if (!splitSkipped_ && splitRead_ == SplitRead::kGpu) {
    VELOX_CHECK_NOT_NULL(cudfSplitReader_);

    // 'source' owns the query context the reader was prepared with and is
    // freed right after this call.
    cudfSplitReader_->setConnectorQueryCtx(connectorQueryCtx_);

    // Patch 115/117: the batched fence waits for the pool streams of the
    // thread that frees, so a reader prepared on an I/O thread (a preloaded
    // split) moves onto a stream of this driver's pool first, ordered behind
    // the work queued on its previous stream.
    cudfSplitReader_->adoptCurrentThreadStream();
    // Start column chunk fetch if it is not already started (Patch 117: a
    // follower of a shared read fetches nothing until the producer is done).
    if (!sharedFollower()) {
      cudfSplitReader_->startColumnChunkFetch();
    }
  }

  // The adopted reader keeps writing I/O statistics to the objects of
  // 'source', so carry the balance accumulated here over to those.
  preparedSource->ioStatistics_->merge(*ioStatistics_);
  ioStatistics_ = std::move(preparedSource->ioStatistics_);
  preparedSource->ioStats_->merge(*ioStats_);
  ioStats_ = std::move(preparedSource->ioStats_);
}

namespace {
// Patch 64: the chunk reads in flight on this worker's GPU table scans. At
// most cudf.scan_max_concurrent_chunks of them read, decompress and filter at
// once, and together they reserve no more than cudf.scan_memory_budget_fraction
// of the device (twice each chunk's estimated decompressed size: the chunk and
// the copy its remaining filter makes); the rest wait their turn in next().
// One worker serves one device.
class ScanChunkSlots {
 public:
  static ScanChunkSlots& instance() {
    static ScanChunkSlots slots;
    return slots;
  }

  /// Admits a read reserving 'bytes' when fewer than 'countLimit' counted
  /// reads are in flight (0: no count limit) and the bytes in flight stay
  /// within 'budgetBytes' (0: no budget). A read is always admitted when none
  /// is in flight, so a chunk larger than the budget still proceeds.
  ///
  /// Patch 141: an 'exclusive' read (one that must run alone) that is refused
  /// keeps new ordinary reads out for kExclusivePendingWindow, renewed by each
  /// of its polls, so that it is admitted as soon as the reads in flight are
  /// through instead of starving behind a steady stream of them. A read that
  /// is not 'counted' (a small one) takes no count slot: the byte budget alone
  /// bounds it.
  bool tryAcquire(
      int32_t countLimit,
      std::size_t bytes,
      std::size_t budget,
      bool exclusive,
      bool counted) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto now = std::chrono::steady_clock::now();
    if (!exclusive && now < exclusivePendingUntil_) {
      return false;
    }
    const bool countFull =
        counted && countLimit > 0 && inFlightCounted_ >= countLimit;
    const bool bytesFull =
        budget > 0 && inFlight_ > 0 && inFlightBytes_ + bytes > budget;
    if (countFull || bytesFull) {
      if (exclusive) {
        exclusivePendingUntil_ = now + kExclusivePendingWindow;
      }
      return false;
    }
    ++inFlight_;
    if (counted) {
      ++inFlightCounted_;
    }
    inFlightBytes_ += bytes;
    return true;
  }

  /// The release of an 'exclusive' read opens the gate it and its fellow
  /// waiters shut: its measurement made them ordinary reads, and one that is
  /// still exclusive shuts the gate again at its next poll.
  void release(std::size_t bytes, bool counted, bool exclusive) {
    std::lock_guard<std::mutex> lock(mutex_);
    --inFlight_;
    if (counted) {
      --inFlightCounted_;
    }
    inFlightBytes_ -= std::min(bytes, inFlightBytes_);
    if (exclusive) {
      exclusivePendingUntil_ = {};
    }
  }

  /// Patch 110: the reads in flight and their reserved bytes (for the
  /// admission log and the runtime stats).
  std::pair<int32_t, std::size_t> inFlight() {
    std::lock_guard<std::mutex> lock(mutex_);
    return {inFlight_, inFlightBytes_};
  }

  /// The device's total memory, read once; 0 when it cannot be read (the
  /// budget is then disabled).
  static std::size_t deviceTotalBytes() {
    static const std::size_t total = [] {
      size_t freeBytes = 0, totalBytes = 0;
      if (cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess) {
        return std::size_t{0};
      }
      return static_cast<std::size_t>(totalBytes);
    }();
    return total;
  }

 private:
  // Longer than the longest poll interval of a waiting read (20 ms), so that
  // a waiting exclusive read keeps the gate shut between two of its polls.
  static constexpr std::chrono::milliseconds kExclusivePendingWindow{60};

  std::mutex mutex_;
  int32_t inFlight_{0};
  int32_t inFlightCounted_{0};
  std::size_t inFlightBytes_{0};
  std::chrono::steady_clock::time_point exclusivePendingUntil_{};
};

// Patch 112: a read's device peak is plausible up to this many times its
// decoded output (or footer bytes), plus a scratch allowance.
constexpr std::size_t kPeakPlausibleFactor = 6;
constexpr std::size_t kPeakScratchAllowanceBytes = std::size_t{2} << 30;

// The directory of a split's file: the table (or partition) it belongs to.
std::string chunkBytesKey(const std::string& filePath) {
  const auto slash = filePath.rfind('/');
  return slash == std::string::npos ? filePath : filePath.substr(0, slash);
}

std::size_t columnDeviceBytes(
    const cudf::column_view& column,
    cuda::stream_ref stream) {
  std::size_t bytes = column.nullable()
      ? cudf::bitmask_allocation_size_bytes(column.size())
      : 0;
  switch (column.type().id()) {
    case cudf::type_id::STRING: {
      cudf::strings_column_view strings(column);
      bytes += static_cast<std::size_t>(strings.chars_size(stream));
      if (column.size() > 0) {
        bytes += static_cast<std::size_t>(column.size() + 1) *
            cudf::size_of(strings.offsets().type());
      }
      return bytes;
    }
    case cudf::type_id::LIST: {
      cudf::lists_column_view lists(column);
      bytes += static_cast<std::size_t>(lists.offsets().size()) *
          cudf::size_of(lists.offsets().type());
      return bytes + columnDeviceBytes(lists.child(), stream);
    }
    case cudf::type_id::STRUCT: {
      for (cudf::size_type i = 0; i < column.num_children(); ++i) {
        bytes += columnDeviceBytes(column.child(i), stream);
      }
      return bytes;
    }
    case cudf::type_id::DICTIONARY32:
    case cudf::type_id::EMPTY:
      for (cudf::size_type i = 0; i < column.num_children(); ++i) {
        bytes += columnDeviceBytes(column.child(i), stream);
      }
      return bytes;
    default:
      return bytes +
          static_cast<std::size_t>(column.size()) *
          cudf::size_of(column.type());
  }
}

// The device bytes of 'column', whose view is 'view', from the sizes of the
// buffers it owns. Per column and per nested child, the larger of what its
// data and mask buffers are allocated with and what columnDeviceBytes()
// counts for it without a device read: the null mask, and the values of a
// fixed-width column (the offsets of strings and lists are such children).
// What columnDeviceBytes() reads from the device, the chars of a string
// column up to its last offset, lies inside the column's data buffer, so the
// allocation covers it. The mask and width terms keep a buffer allocated
// below its formula from lowering a learned size, except for a string
// column: alloc_size() gives its chars and its mask as one sum, so a mask
// shorter than cuDF allocates one counts there with the bytes it has. The
// nullability is the view's and the types are told apart as
// columnDeviceBytes() tells them, so that the two count the same terms.
std::size_t ownedColumnDeviceBytes(
    const cudf::column& column,
    const cudf::column_view& view) {
  std::size_t childBytes{0};
  std::size_t childAllocatedBytes{0};
  for (cudf::size_type i = 0; i < column.num_children(); ++i) {
    childBytes += ownedColumnDeviceBytes(column.child(i), view.child(i));
    childAllocatedBytes += column.child(i).alloc_size();
  }
  std::size_t formulaBytes =
      view.nullable() ? cudf::bitmask_allocation_size_bytes(view.size()) : 0;
  switch (view.type().id()) {
    case cudf::type_id::STRING:
    case cudf::type_id::LIST:
    case cudf::type_id::STRUCT:
    case cudf::type_id::DICTIONARY32:
    case cudf::type_id::EMPTY:
      break;
    default:
      formulaBytes +=
          static_cast<std::size_t>(view.size()) * cudf::size_of(view.type());
  }
  // alloc_size() includes the children.
  const auto allocatedBytes = column.alloc_size() - childAllocatedBytes;
  return std::max(allocatedBytes, formulaBytes) + childBytes;
}

} // namespace

std::size_t cudfTableDeviceBytes(
    const cudf::table_view& table,
    cuda::stream_ref stream) {
  std::size_t bytes = 0;
  for (const auto& column : table) {
    bytes += columnDeviceBytes(column, stream);
  }
  return bytes;
}

std::size_t cudfTableDeviceBytes(const cudf::table& table) {
  std::size_t bytes{0};
  for (cudf::size_type i = 0; i < table.num_columns(); ++i) {
    const auto& column = table.get_column(i);
    bytes += ownedColumnDeviceBytes(column, column.view());
  }
  return bytes;
}

std::size_t scanChunkBudgetBytes(
    std::size_t notionalBudgetBytes,
    std::size_t availableBytes) {
  if (notionalBudgetBytes == 0 || availableBytes == 0) {
    return notionalBudgetBytes;
  }
  return std::max<std::size_t>(
      1, std::min(notionalBudgetBytes, availableBytes));
}

LearnedChunkBytes& LearnedChunkBytes::instance() {
  static auto* const learned = new LearnedChunkBytes();
  return *learned;
}

std::size_t LearnedChunkBytes::observe(
    const std::string& table,
    const std::vector<std::string>& names,
    const cudf::table_view& chunk,
    cuda::stream_ref stream) {
  const auto numColumns = static_cast<std::size_t>(chunk.num_columns());
  std::vector<std::size_t> columnBytes(numColumns);
  for (std::size_t i = 0; i < numColumns; ++i) {
    columnBytes[i] = columnDeviceBytes(chunk.column(i), stream);
  }
  return recordColumnBytes(table, names, chunk.num_rows(), columnBytes);
}

std::size_t LearnedChunkBytes::observe(
    const std::string& table,
    const std::vector<std::string>& names,
    const cudf::table& chunk) {
  const auto numColumns = static_cast<std::size_t>(chunk.num_columns());
  std::vector<std::size_t> columnBytes(numColumns);
  for (std::size_t i = 0; i < numColumns; ++i) {
    const auto& column = chunk.get_column(static_cast<cudf::size_type>(i));
    columnBytes[i] = ownedColumnDeviceBytes(column, column.view());
  }
  return recordColumnBytes(table, names, chunk.num_rows(), columnBytes);
}

std::size_t LearnedChunkBytes::recordColumnBytes(
    const std::string& table,
    const std::vector<std::string>& names,
    cudf::size_type numRows,
    const std::vector<std::size_t>& columnBytes) {
  const auto numColumns = columnBytes.size();
  const auto total =
      std::accumulate(columnBytes.begin(), columnBytes.end(), std::size_t{0});
  if (names.empty() || names.size() > numColumns) {
    return total;
  }
  if (numRows <= 0) {
    observeEmpty(table, names);
    return total;
  }
  const auto rows = static_cast<std::size_t>(numRows);
  const auto first = numColumns - names.size();
  std::lock_guard<std::mutex> lock(mutex_);
  auto& columns = columns_[table];
  for (std::size_t i = 0; i < names.size(); ++i) {
    auto& column = columns[names[i]];
    const auto bytes = columnBytes[first + i];
    // Rounded up: a reservation may be large, never short.
    const auto bytesPerRow = (bytes + rows - 1) / rows;
    ++column.observations;
    if (bytesPerRow > column.bytesPerRow) {
      if (bytes > (std::size_t{64} << 20) &&
          bytesPerRow > column.bytesPerRow + column.bytesPerRow / 4) {
        LOG(INFO) << "cuDF table scan: column " << names[i] << " of " << table
                  << " takes " << bytesPerRow
                  << " bytes of device memory per row (" << (bytes >> 20)
                  << " MiB for " << rows << " rows; was "
                  << column.bytesPerRow << "); reservations follow it";
      }
      column.bytesPerRow = bytesPerRow;
    }
  }
  return total;
}

void LearnedChunkBytes::observeEmpty(
    const std::string& table,
    const std::vector<std::string>& names) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto& columns = columns_[table];
  for (const auto& name : names) {
    ++columns[name].observations;
  }
}

std::string LearnedChunkBytes::setKey(const std::vector<std::string>& names) {
  auto sorted = names;
  std::sort(sorted.begin(), sorted.end());
  std::string key;
  for (const auto& name : sorted) {
    if (!key.empty()) {
      key += ',';
    }
    key += name;
  }
  return key;
}

LearnedChunkBytes::PeakOutcome LearnedChunkBytes::observePeak(
    const std::string& table,
    const std::vector<std::string>& names,
    std::size_t rows,
    std::size_t peakBytes,
    std::size_t outputBytes) {
  if (names.empty()) {
    return PeakOutcome::kIgnored;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  auto& set = sets_[table][setKey(names)];
  // Patch 99-scan: the peak is the maximum of (allocated minus freed) by
  // every thread of the process within the window, and the read's output is
  // allocated in the window and alive at its end: a peak below the output
  // means that frees elsewhere (a build side or a concat buffer released
  // during the read) hid the read's own allocations. Recording it would keep
  // the set from ever being measured again (a measured set is not read
  // alone), with a reservation of nothing for a read that takes gigabytes,
  // so the first masked measurement of a set is discarded and the set reads
  // alone once more. On a busy worker frees during a read window are the
  // norm, and every exclusive read serializes the worker's scans, so the
  // retries are capped: the second masked measurement records the chunk's
  // output, a lower bound of what the read allocated (the admission's 2x
  // learned factor covers the copy), and the set is measured.
  // A read that kept no row has no output to hold its peak against, so a
  // measurement masked by frees elsewhere cannot be told from a real one: the
  // first one of an unmeasured set only raises the floor and the set reads
  // alone once more; the second is recorded.
  if (rows == 0 && outputBytes == 0 && set.observations == 0) {
    ++set.maskedObservations;
    if (set.maskedObservations < kMaskedPeakRetries) {
      set.peakFloorBytes = std::max(set.peakFloorBytes, peakBytes);
      return PeakOutcome::kMasked;
    }
  }
  if (peakBytes < outputBytes) {
    ++set.maskedObservations;
    if (set.maskedObservations < kMaskedPeakRetries) {
      LOG(INFO) << "cuDF table scan: the measured peak of " << setKey(names)
                << " of " << table << " (" << (peakBytes >> 20)
                << " MiB) is below the chunk's own output ("
                << (outputBytes >> 20)
                << " MiB): masked by frees elsewhere, not recorded; the set "
                   "is measured once more";
      return PeakOutcome::kMasked;
    }
    if (set.maskedObservations == kMaskedPeakRetries) {
      LOG(INFO) << "cuDF table scan: the peak of " << setKey(names) << " of "
                << table << " was masked " << set.maskedObservations
                << " times; the chunk's output (" << (outputBytes >> 20)
                << " MiB for " << rows
                << " rows) is recorded as its peak; reservations follow it";
    }
    peakBytes = outputBytes;
  }
  ++set.observations;
  const bool floorRose = peakBytes > set.peakFloorBytes;
  set.peakFloorBytes = std::max(set.peakFloorBytes, peakBytes);
  // Rounded up: a reservation may be large, never short. Only a large chunk
  // says anything about the bytes per row (patch 87b).
  const auto peakPerRow =
      rows >= kPeakPerRowMinRows ? (peakBytes + rows - 1) / rows : 0;
  const bool perRowRose = peakPerRow > set.peakBytesPerRow;
  if ((floorRose || perRowRose) && peakBytes > (std::size_t{64} << 20)) {
    LOG(INFO) << "cuDF table scan: the first read of " << setKey(names)
              << " of " << table << " peaked at " << (peakBytes >> 20)
              << " MiB of device memory for " << rows << " rows (output "
              << (outputBytes >> 20) << " MiB"
              << (peakPerRow > 0 ? ", " + std::to_string(peakPerRow) +
                       " bytes per row"
                                 : std::string())
              << "); reservations follow it";
  }
  if (perRowRose) {
    set.peakBytesPerRow = peakPerRow;
  }
  return PeakOutcome::kRecorded;
}

std::size_t LearnedChunkBytes::chunkRows(
    std::size_t rows,
    std::size_t bytes,
    std::size_t chunkLimitBytes) {
  if (rows == 0 || bytes == 0 || chunkLimitBytes == 0) {
    return rows;
  }
  // Rounded up: a reservation may be large, never short.
  const auto bytesPerRow = (bytes + rows - 1) / rows;
  return std::max<std::size_t>(
      1, std::min(rows, chunkLimitBytes / bytesPerRow));
}

std::optional<std::size_t> LearnedChunkBytes::peakEstimate(
    const std::string& table,
    const std::vector<std::string>& names,
    std::size_t rows) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto it = sets_.find(table);
  if (it == sets_.end()) {
    return std::nullopt;
  }
  const auto set = it->second.find(setKey(names));
  // Patch 99-scan: an entry with masked measurements only is not measured.
  if (set == it->second.end() || set->second.observations == 0) {
    return std::nullopt;
  }
  return std::max(set->second.peakFloorBytes, set->second.peakBytesPerRow * rows);
}

int64_t LearnedChunkBytes::peakObservations(
    const std::string& table,
    const std::vector<std::string>& names) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto it = sets_.find(table);
  if (it == sets_.end()) {
    return 0;
  }
  const auto set = it->second.find(setKey(names));
  return set == it->second.end() ? 0 : set->second.observations;
}

std::optional<std::size_t> LearnedChunkBytes::estimate(
    const std::string& table,
    const std::vector<std::string>& names,
    std::size_t rows) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto it = columns_.find(table);
  if (it == columns_.end()) {
    return std::nullopt;
  }
  std::size_t bytesPerRow = 0;
  for (const auto& name : names) {
    const auto column = it->second.find(name);
    if (column == it->second.end()) {
      return std::nullopt;
    }
    bytesPerRow += column->second.bytesPerRow;
  }
  return bytesPerRow * rows;
}

int64_t LearnedChunkBytes::observations(
    const std::string& table,
    const std::string& name) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto it = columns_.find(table);
  if (it == columns_.end()) {
    return 0;
  }
  const auto column = it->second.find(name);
  return column == it->second.end() ? 0 : column->second.observations;
}

void LearnedChunkBytes::clearForTesting() {
  std::lock_guard<std::mutex> lock(mutex_);
  columns_.clear();
  sets_.clear();
}

namespace {

// Releases the admission taken with ScanChunkSlots::tryAcquire() when the
// chunk has been read and filtered (or the read threw).
class ScanChunkSlotGuard {
 public:
  ScanChunkSlotGuard() = default;
  ScanChunkSlotGuard(const ScanChunkSlotGuard&) = delete;
  ScanChunkSlotGuard& operator=(const ScanChunkSlotGuard&) = delete;

  void hold(std::size_t bytes, bool counted, bool exclusive) {
    held_ = true;
    bytes_ = bytes;
    counted_ = counted;
    exclusive_ = exclusive;
  }

  ~ScanChunkSlotGuard() {
    if (held_) {
      ScanChunkSlots::instance().release(bytes_, counted_, exclusive_);
    }
  }

 private:
  bool held_{false};
  bool counted_{true};
  bool exclusive_{false};
  std::size_t bytes_{0};
};

// Patch 99-scan: true the first time 'table' with the read columns 'names'
// is given to it in the process: one log line per table and projection for
// the adaptive-limit decision (keyed by the table alone, the first projection
// near the threshold took the slot of every later one).
bool logAdaptiveDecisionOnce(
    const std::string& table,
    const std::vector<std::string>& names) {
  static std::mutex mutex;
  static std::unordered_set<std::string> logged;
  std::lock_guard<std::mutex> lock(mutex);
  return logged.insert(table + '|' + LearnedChunkBytes::setKey(names)).second;
}

// Patch 99-scan: whether 'mask' (BOOL8, one value per row of a chunk of
// 'rows' rows) keeps every row: the count of its true values, nulls excluded
// (apply_retention_mask drops a null row), equals 'rows'. One reduction and
// one read of its result from the device, and the scan thread waits for its
// stream on every device read. A mask with a NULL keeps fewer than 'rows'
// rows whatever its values, which its null count tells on the host, and the
// sum over a mask without a NULL is always valid (cuDF sets the validity of
// a reduction from the null count of its input): a mask with a NULL is not
// reduced and the validity of a sum is not read.
bool maskKeepsEveryRow(
    const cudf::column_view& mask,
    cudf::size_type rows,
    cuda::stream_ref stream) {
  if (rows <= 0 || mask.size() != rows ||
      mask.type().id() != cudf::type_id::BOOL8 || mask.has_nulls()) {
    return false;
  }
  auto trueCount = cudf::reduce(
      mask,
      *cudf::make_sum_aggregation<cudf::reduce_aggregation>(),
      cudf::data_type{cudf::type_id::INT32},
      stream,
      get_temp_mr());
  const auto* scalar =
      static_cast<const cudf::numeric_scalar<int32_t>*>(trueCount.get());
  return scalar->value(stream) == rows;
}
} // namespace

std::optional<RowVectorPtr> CudfHiveDataSource::next(
    uint64_t size,
    velox::ContinueFuture& future) {
  VELOX_CHECK_NOT_NULL(split_, "No split present. Call addSplit() first.");
  if (splitSkipped_) {
    return nullptr;
  }
  // Patch 146: a split the footer ended has nothing to return, and one the
  // Velox reader reads waits for no device memory and no chunk-read slot.
  if (splitRead_ == SplitRead::kNone) {
    return nullptr;
  }
  if (splitRead_ == SplitRead::kCpu) {
    return nextCpuSplitRead(future);
  }
  VELOX_CHECK_NOT_NULL(cudfSplitReader_, "No split to process.");
  // Patch 144: a split whose footer left it nothing to read ends here as
  // well: it joined no shared read, needs no chunk-read slot and touches no
  // stream.
  if (remainingFilterRejectsAllRows_ or cudfSplitReader_->emptySplit() or
      cudfSplitReader_->nothingToRead()) {
    cudfSplitReader_->resetSplit();
    return nullptr;
  }
  // Patch 146: the cuDF reader applies no dynamic filter, and an operator
  // that pushed one down may rely on it. A filter that arrives while this
  // reader still has rows of the split to return cannot be honored.
  if (!dynamicFilters_.empty() && !cudfSplitReader_->exhausted()) {
    VELOX_NYI(
        "A dynamic filter arrived while the cuDF reader was reading a split: {}",
        split_->filePath);
  }
  ensureCudaContextForThread();

  // Patch 117: a follower of a shared read takes the producer's published
  // table instead of reading; while the producer reads it waits (bounded as
  // the memory waits are), and when the producer gave the split up it reads
  // the split itself, starting the fetch it had skipped.
  if (sharedFollower()) {
    std::shared_ptr<const cudf::table> shared;
    switch (SharedScanResults::instance().poll(*sharedScanKey_, shared)) {
      case SharedScanResults::Poll::kReady:
        sharedScanKey_.reset();
        return consumeSharedScanResult(std::move(shared));
      case SharedScanResults::Poll::kProducing: {
        // Bounded: a producer that is not reading yet (its driver busy with
        // other splits) must not hold its followers for long; past the cap
        // the follower reads the split itself.
        const auto& config = cudf_velox::CudfConfig::getInstance();
        const auto capMs = std::min<int64_t>(
            config.scanSharedResultWaitMs, config.scanMemoryWaitMaxMs);
        if (sharedWaitedMs_ < capMs && !cudf_velox::currentTaskCancelled()) {
          sharedWaitedMs_ += 5;
          sharedResultWaitMs_.fetch_add(5, std::memory_order_relaxed);
          future = folly::futures::sleep(std::chrono::milliseconds(5));
          return std::nullopt;
        }
        sharedResultWaitTimeouts_.fetch_add(1, std::memory_order_relaxed);
        [[fallthrough]];
      }
      case SharedScanResults::Poll::kGone:
        sharedScanKey_.reset();
        cudfSplitReader_->startColumnChunkFetch();
        break;
    }
  }

  // Patch 62: under device memory pressure let the operators downstream drain
  // before this leaf reads, decompresses and filters another chunk. The
  // TableScan operator blocks on 'future' and calls again when it completes.
  // The wait is bounded per chunk (cudf.scan_memory_wait_max_ms): memory that
  // never frees (held by a build side this scan feeds, for one) ends in the
  // read proceeding and failing as it would have, not in a hang.
  // Patch 64: the same bounded wait also queues the scans of this worker for
  // one of cudf.scan_max_concurrent_chunks chunk-read slots, so that a query
  // with dozens of scans does not have every driver allocate its chunk in the
  // same instant between two checks of the free memory.
  // Patch 87c: a wide split (its decoded bytes estimated above the
  // threshold) is read in chunks with bounded decompression passes, when the
  // catalog leaves the chunk and pass read limits at 0; decided once per
  // split, before the admission reserves for its first read.
  if (!adaptiveLimitsDecided_) {
    const auto& config = cudf_velox::CudfConfig::getInstance();
    const auto rows = cudfSplitReader_->estimatedChunkRows();
    if (config.scanAdaptiveChunkThresholdBytes == 1) {
      // Test diagnostics (threshold 1 is only ever set by a test).
      LOG(INFO) << "cuDF table scan: adaptive-limit decision for "
                << split_->filePath << ": rows " << rows << " parquet bytes "
                << cudfSplitReader_->estimatedChunkBytes();
    }
    // Decided once the split's footer is known (rows > 0; a split with no
    // row group kept decides nothing and reads nothing).
    adaptiveLimitsDecided_ = rows > 0;
    if (adaptiveLimitsDecided_ && config.scanAdaptiveChunkThresholdBytes > 0 &&
        config.scanAdaptiveChunkBytes > 0) {
      // Patch 87e: the footer's uncompressed sizes under-predict decoded
      // strings several times over (a 14-column split: 600 MB in the footer,
      // 4.9 GB decoded, G04191/G04300 failed to allocate 4.86 GB), so a
      // type-based bound per row is the floor of the estimate.
      const auto footerBytes = cudfSplitReader_->estimatedChunkBytes();
      const auto floorBytesPerRow =
          cudfSplitReader_->estimatedDecodedBytesPerRow();
      std::size_t estimate =
          std::max(2 * footerBytes, rows * floorBytesPerRow);
      const auto learned = LearnedChunkBytes::instance().estimate(
          chunkBytesKey(split_->filePath), readColumnNames_, rows);
      if (learned.has_value()) {
        estimate = std::max(estimate, *learned);
      }
      const auto threshold =
          static_cast<std::size_t>(config.scanAdaptiveChunkThresholdBytes);
      // Patch 99-scan: a large split with a string column is read in chunks
      // whatever the estimate says. The estimate of a column's first read in
      // the process has nothing learned and goes by the footer (dictionary
      // plus indices for an RLE_DICTIONARY column) and the type floor, which
      // for a pruned split of a few million rows stays under the threshold
      // while the decoded column is gigabytes (telemetry: 20 queries failed
      // on 4.97 GB allocations of one file's set_description, ~578 B/row,
      // in the reader or in the remaining filter's copy). Chunking a split
      // whose output turns out small costs one string-size pass in the
      // reader and nothing else: the chunk limit does not bite.
      const bool readsString = cudfSplitReader_->readsStringColumn();
      const bool stringRule = config.scanStringChunkMinRows > 0 &&
          rows >= static_cast<std::size_t>(config.scanStringChunkMinRows) &&
          readsString;
      const bool chunked = stringRule || estimate > threshold;
      VLOG(1) << "cuDF table scan: split " << split_->filePath << " rows "
              << rows << " estimated decoded bytes " << estimate
              << " threshold " << config.scanAdaptiveChunkThresholdBytes
              << (stringRule ? ", string column rule" : "");
      // Patch 99-scan: the inputs of the decision, once per table and
      // projection per process, for a split read in chunks or one near the
      // threshold (within 2x either way), so that a wrong call can be read
      // off the worker log without VLOG; with the page granularity of the
      // read columns from the footer's encoding stats, since the chunk limit
      // splits a row group at data page boundaries only: a page spanning a
      // whole row group comes out as one chunk whatever the limit.
      if ((chunked ||
           (estimate >= threshold / 2 && estimate <= 2 * threshold)) &&
          logAdaptiveDecisionOnce(
              chunkBytesKey(split_->filePath), readColumnNames_)) {
        LOG(INFO) << "cuDF table scan: adaptive-limit decision for "
                  << split_->filePath << ": rows " << rows
                  << ", parquet bytes " << footerBytes << ", type floor "
                  << floorBytesPerRow << " B/row, learned "
                  << (learned.has_value() ? std::to_string(*learned)
                                          : std::string("none"))
                  << ", string column " << (readsString ? "yes" : "no")
                  << ", estimate " << estimate << " vs threshold "
                  << threshold << ": "
                  << (chunked ? (stringRule ? "read in chunks (string rule)"
                                            : "read in chunks")
                              : "whole split")
                  << "; pages: " << cudfSplitReader_->pageGranularity();
      }
      if (chunked) {
        cudfSplitReader_->setSplitReadLimits(
            static_cast<std::size_t>(config.scanAdaptiveChunkBytes),
            static_cast<std::size_t>(config.scanAdaptivePassBytes));
        if (totalAdaptiveChunkedSplits_.fetch_add(
                1, std::memory_order_relaxed) == 0) {
          LOG(INFO) << "cuDF table scan: " << readColumnNames_.size()
                    << " columns of " << chunkBytesKey(split_->filePath)
                    << " read in chunks of "
                    << (config.scanAdaptiveChunkBytes >> 20)
                    << " MiB with passes of "
                    << (config.scanAdaptivePassBytes >> 20)
                    << " MiB: a split is estimated at " << (estimate >> 20)
                    << " MiB decoded (threshold "
                    << (config.scanAdaptiveChunkThresholdBytes >> 20)
                    << " MiB)" << (stringRule ? ", string column rule" : "");
        }
      }
    }
  }
  ScanChunkSlotGuard slot;
  bool measurePeak = false;
  {
    const auto& config = cudf_velox::CudfConfig::getInstance();
    // Patch 106: a cancelled task's scan does not wait for memory or a slot;
    // its read fails at once (no retries for a cancelled task) and the driver
    // closes.
    // Patch 117: the call that finds the split read (every pass done) takes
    // no slot and waits for no memory: the reader returns no chunk without
    // touching the device.
    const bool mayWait = !cudfSplitReader_->exhausted() &&
        memoryWaitedMs_ < config.scanMemoryWaitMaxMs &&
        !cudf_velox::currentTaskCancelled();
    int64_t delayMs = 0;
    // Patch 110: the admission figures of this call, for the wait log below.
    std::size_t lastReserveBytes = 0;
    std::size_t lastBudgetBytes = 0;
    bool lastExclusive = false;
    bool lastLearned = false;
    bool lastPeak = false;
    const char* waitReason = nullptr;
    if (mayWait && config.scanMemoryWaitFraction > 0 &&
        deviceMemoryLow(config.scanMemoryWaitFraction)) {
      // 20 ms at first, growing to 200 ms while the pressure lasts.
      delayMs = std::min<int64_t>(200, 20 + memoryWaitedMs_ / 4);
      totalMemoryWaits_.fetch_add(1, std::memory_order_relaxed);
      waitReason = "device memory low";
      totalMemoryWaitMs_.fetch_add(delayMs, std::memory_order_relaxed);
    } else if (
        mayWait &&
        (config.scanMaxConcurrentChunks > 0 ||
         config.scanMemoryBudgetFraction > 0)) {
      // The chunk and the copy its remaining filter makes of the rows kept:
      // twice the Parquet estimate, or twice what the chunks of this table
      // took per row and read column so far in the process, for the rows of
      // this split (patches 74, 77, 78). A column never seen in the process
      // makes this read the only one in flight (it takes the whole budget) so
      // that what it takes is known before the other drivers read theirs.
      const std::size_t notionalBudgetBytes =
          config.scanMemoryBudgetFraction > 0
          ? static_cast<std::size_t>(
                config.scanMemoryBudgetFraction *
                static_cast<double>(ScanChunkSlots::deviceTotalBytes()))
          : 0;
      // Patch 99-scan: the budget is bounded by the free device memory of
      // the latest snapshot (at most 20 ms old, Patch 76): the notional one
      // never saw what other operators hold, and with reservations of one
      // chunk instead of a whole split (below) more reads fit into it.
      const std::size_t budgetBytes = notionalBudgetBytes > 0
          ? scanChunkBudgetBytes(
                notionalBudgetBytes, cudf_velox::availableDeviceMemoryBytes())
          : 0;
      std::size_t reserveBytes = 2 * cudfSplitReader_->estimatedChunkBytes();
      bool exclusive = false;
      bool small = false;
      {
        // Patch 87: the reader allocates more than it returns (G01662: a
        // 4.9 GB allocation inside a session_id-only read whose chunk is
        // 329 MiB), so the reservation also follows the device-memory peak
        // that the exclusive first read of this column set measured, and a
        // set not measured yet in the process reads alone once more.
        const auto& learnedBytes = LearnedChunkBytes::instance();
        const auto key = chunkBytesKey(split_->filePath);
        const auto rows = cudfSplitReader_->estimatedChunkRows();
        auto learned = learnedBytes.estimate(key, readColumnNames_, rows);
        // Patch 99-scan: a split read in chunks (Patch 87c, or the catalog's
        // chunk read limit) produces one chunk's worth of output at a time,
        // so the learned and measured figures are taken for the rows of one
        // chunk, not of the whole split: a 512 MiB chunk of an 8.6M-row
        // split otherwise reserved 2 x 5.4 GB, two such reads filled the
        // 28.8 GB budget and every other scan of the worker waited (41k-68k
        // slot waits per telemetry query).
        auto reserveRows = rows;
        if (learned.has_value()) {
          reserveRows = LearnedChunkBytes::chunkRows(
              rows, *learned, cudfSplitReader_->effectiveChunkReadLimit());
          if (reserveRows < rows) {
            learned =
                learnedBytes.estimate(key, readColumnNames_, reserveRows);
            totalChunkScaledReservations_.fetch_add(
                1, std::memory_order_relaxed);
          }
        }
        const auto peak =
            learnedBytes.peakEstimate(key, readColumnNames_, reserveRows);
        if (learned.has_value()) {
          reserveBytes = std::max(reserveBytes, 2 * *learned);
        }
        // Patch 112: the measured peak is a process-wide counter's net high
        // water mark during the exclusive read, which the allocations of
        // the other operators running at the time inflate: on 2026-11-09
        // one-column reads of 64 MB splits reserved 13 to 37 GB against a
        // 29 GB budget, so one read ran at a time while 65 GB sat free. A
        // peak above the plausible footprint of the read (its decoded output
        // or footer bytes times kPeakPlausibleFactor, plus a scratch
        // allowance) is contaminated and ignored; the reservation is also
        // capped at cudf.scan_reserve_max_bytes.
        const std::size_t footerBytes = cudfSplitReader_->estimatedChunkBytes();
        const std::size_t plausibleBase = std::max<std::size_t>(
            {learned.has_value() ? *learned : 0,
             footerBytes,
             static_cast<std::size_t>(reserveRows) *
                 cudfSplitReader_->estimatedDecodedBytesPerRow()});
        const std::size_t plausiblePeak = plausibleBase * kPeakPlausibleFactor +
            kPeakScratchAllowanceBytes;
        bool usePeak = peak.has_value();
        if (usePeak) {
          if (*peak > plausiblePeak) {
            totalImplausiblePeaks_.fetch_add(1, std::memory_order_relaxed);
            static std::atomic<int64_t> lastPeakLogNs{0};
            const auto nowNs =
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch())
                    .count();
            auto last = lastPeakLogNs.load(std::memory_order_relaxed);
            if (nowNs - last > 30'000'000'000 &&
                lastPeakLogNs.compare_exchange_strong(last, nowNs)) {
              LOG(WARNING) << "GPU table scan admission: the measured peak of "
                           << readColumnNames_.size() << " column(s) of "
                           << key << " (" << (*peak >> 20)
                           << " MiB for " << reserveRows
                           << " rows) exceeds the plausible footprint ("
                           << (plausiblePeak >> 20)
                           << " MiB): contaminated by other allocations, "
                           << "ignored for the reservation";
            }
            usePeak = false;
          } else {
            reserveBytes = std::max(reserveBytes, *peak + *peak / 4);
          }
        }
        if (config.scanReserveMaxBytes > 0 &&
            reserveBytes >
                static_cast<std::size_t>(config.scanReserveMaxBytes)) {
          totalCappedReservations_.fetch_add(1, std::memory_order_relaxed);
          reserveBytes = static_cast<std::size_t>(config.scanReserveMaxBytes);
        }
        lastLearned = learned.has_value();
        lastPeak = usePeak;
        const bool unmeasured = !learned.has_value() ||
            (!peak.has_value() && cudf_velox::cudfAllocatedBytes() >= 0);
        // Patch 99-scan: the exclusive read reserves the notional budget,
        // which no bounded budget exceeds, so that nothing is admitted next
        // to it when the free memory grows while it runs.
        // Patch 141: a read bounded by cudf.scan_small_read_bytes (twice the
        // footer's bytes of its row groups, the decoded type floor of its
        // rows, and whatever was learned or measured for it) is small: it
        // reserves that bound, never reads alone and takes no count slot. A
        // lookup over hundreds of small files otherwise read every file
        // alone (a read that keeps no row measured nothing) and held one of
        // the worker's 16 slots per file.
        const std::size_t readBoundBytes = std::max<std::size_t>(
            2 * footerBytes,
            static_cast<std::size_t>(reserveRows) *
                cudfSplitReader_->estimatedDecodedBytesPerRow());
        small = config.scanSmallReadBytes > 0 &&
            std::max(reserveBytes, readBoundBytes) <=
                static_cast<std::size_t>(config.scanSmallReadBytes);
        if (small) {
          reserveBytes = std::max(reserveBytes, readBoundBytes);
        } else if (
            unmeasured && notionalBudgetBytes > 0 &&
            !readColumnNames_.empty()) {
          reserveBytes = std::max(reserveBytes, notionalBudgetBytes);
          exclusive = true;
        }
      }
      // Patch 110: what this read asks for, in the runtime stats.
      lastReserveBytes = reserveBytes;
      lastBudgetBytes = budgetBytes;
      lastExclusive = exclusive;
      totalReserveBytes_.fetch_add(reserveBytes, std::memory_order_relaxed);
      {
        auto current = maxReserveBytes_.load(std::memory_order_relaxed);
        while (reserveBytes > current &&
               !maxReserveBytes_.compare_exchange_weak(current, reserveBytes)) {
        }
      }
      if (budgetBytes > 0) {
        auto current = minBudgetBytes_.load(std::memory_order_relaxed);
        while ((current == 0 || budgetBytes < current) &&
               !minBudgetBytes_.compare_exchange_weak(current, budgetBytes)) {
        }
      }
      if (lastLearned) {
        totalLearnedReservations_.fetch_add(1, std::memory_order_relaxed);
      }
      if (lastPeak) {
        totalPeakReservations_.fetch_add(1, std::memory_order_relaxed);
      }
      if (small) {
        totalSmallReads_.fetch_add(1, std::memory_order_relaxed);
      }
      // Without a byte budget the count limit is the only bound, so small
      // reads take a slot then.
      const bool counted = !small || budgetBytes == 0;
      if (ScanChunkSlots::instance().tryAcquire(
              config.scanMaxConcurrentChunks,
              reserveBytes,
              budgetBytes,
              exclusive,
              counted)) {
        slot.hold(reserveBytes, counted, exclusive);
        if (exclusive) {
          totalExclusiveChunkReads_.fetch_add(1, std::memory_order_relaxed);
          measurePeak = cudf_velox::beginDeviceBytesPeakMeasurement();
        }
      } else if (mayWait) {
        // Short and staggered: a slot frees as soon as a chunk is through.
        delayMs = 5 +
            static_cast<int64_t>(
                totalSlotWaits_.fetch_add(1, std::memory_order_relaxed) % 16);
        totalMemoryWaitMs_.fetch_add(delayMs, std::memory_order_relaxed);
        waitReason = "chunk slot or byte budget";
      }
    }
    if (delayMs > 0) {
      memoryWaitedMs_ += delayMs;
      // Patch 110: every 5 s of waiting on this data source, one WARNING with
      // the admission figures (at most one per 5 s in the process): what the
      // read asked for, the budget, the reads in flight, the device's free
      // memory. The telemetry's wide queries waited 365 driver-seconds per
      // 22k-row scan stage on 2026-11-09 without a line saying why.
      if (memoryWaitedMs_ / 5000 > admissionLogBucket_) {
        admissionLogBucket_ = memoryWaitedMs_ / 5000;
        static std::atomic<int64_t> lastAdmissionLogNs{0};
        const auto nowNs =
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count();
        auto last = lastAdmissionLogNs.load(std::memory_order_relaxed);
        if (nowNs - last > 5'000'000'000 &&
            lastAdmissionLogNs.compare_exchange_strong(last, nowNs)) {
          const auto [inFlight, inFlightBytes] =
              ScanChunkSlots::instance().inFlight();
          const auto& path = split_->filePath;
          LOG(WARNING) << "GPU table scan admission: waited " << memoryWaitedMs_
                       << " ms so far on " << (waitReason ? waitReason : "?")
                       << " for "
                       << path.substr(path.size() > 48 ? path.size() - 48 : 0)
                       << " (" << readColumnNames_.size() << " columns): reserve "
                       << (lastReserveBytes >> 20) << " MiB, budget "
                       << (lastBudgetBytes >> 20) << " MiB, in flight "
                       << inFlight << " reads / " << (inFlightBytes >> 20)
                       << " MiB, device available "
                       << (cudf_velox::availableDeviceMemoryBytes() >> 20)
                       << " MiB, exclusive " << lastExclusive << ", learned "
                       << lastLearned << ", peak " << lastPeak;
        }
      }
      if (memoryWaitedMs_ >= config.scanMemoryWaitMaxMs) {
        LOG(WARNING) << "GPU table scan waited " << memoryWaitedMs_
                     << " ms for device memory or a chunk-read slot before a "
                        "chunk; reading on";
      }
      future = folly::futures::sleep(std::chrono::milliseconds(delayMs));
      return std::nullopt;
    }
    memoryWaitedMs_ = 0;
    admissionLogBucket_ = 0;
  }

  // Patch 117: a producer that returns without publishing (no chunk, an
  // error) hands the split back; its followers then read it themselves.
  struct SharedScanGuard {
    CudfHiveDataSource* self;
    bool dismissed{false};
    ~SharedScanGuard() {
      if (!dismissed && self->sharedScanKey_ && self->sharedProducer_) {
        SharedScanResults::instance().giveUp(
            *self->sharedScanKey_,
            self->sharedScanOwnerId_,
            /*unshareable=*/false);
        self->sharedScanKey_.reset();
        self->sharedProducer_ = false;
      }
    }
  } sharedGuard{this};

  // Patch 87: the device-memory peak of this read when it is the measured
  // one; ended whatever way the read returns.
  struct PeakMeasurement {
    bool active;
    std::optional<int64_t> finish() {
      if (!active) {
        return std::nullopt;
      }
      active = false;
      return cudf_velox::endDeviceBytesPeakMeasurement();
    }
    ~PeakMeasurement() {
      finish();
    }
  } peakMeasurement{measurePeak};
  std::optional<CudfSplitReader::TableChunk> chunkOpt;
  {
    // Patch 127: the reader works on one stream per split (stream(),
    // re-pointed once by adoptCurrentThreadStream()), so the buffers it
    // allocates and frees on it inside this call skip the deferred-free
    // fence: the chunk's decode temporaries and the fetch buffers of a pass
    // that begins and ends inside this call (their writers are on stream()
    // or host-complete at ByteRangeFetch::wait(), their readers on stream()
    // or on cuDF fork streams joined back to it). The fetch buffers of a pass
    // that spans calls (prefetched on the I/O thread, or fetched at the end
    // of the previous pass), the pass state that survives into a later chunk
    // and the chunk's table (handed on) escape and stay fenced, as does
    // everything cuDF's reader puts on a fork stream. Per reader
    // (nextUsesOneStream(): the Iceberg and Delta readers stay fenced) and
    // list-gated: cudf.deferred_free_fence_scope_operators must name
    // table_scan.
    std::optional<cudf_velox::StreamFencedResource::SameStreamScope>
        sameStreamScope;
    if (cudfSplitReader_->nextUsesOneStream()) {
      sameStreamScope.emplace(
          cudfSplitReader_->stream(),
          cudf_velox::StreamFencedResource::ScopeOperator::kTableScan);
    }
    chunkOpt = cudfSplitReader_->next(size);
  }
  const auto measuredPeak = peakMeasurement.finish();
  if (!chunkOpt.has_value()) {
    // Patch 81: the filter-first figures of the split, before they go.
    const auto& ff = cudfSplitReader_->filterFirstStats();
    filterFirstSplits_.fetch_add(ff.splits, std::memory_order_relaxed);
    filterFirstRowsIn_.fetch_add(ff.rowsIn, std::memory_order_relaxed);
    filterFirstRowsOut_.fetch_add(ff.rowsOut, std::memory_order_relaxed);
    filterFirstPayloadRanges_.fetch_add(
        ff.payloadRanges, std::memory_order_relaxed);
    cudfSplitReader_->resetSplit();
    return nullptr;
  }
  auto nRows = chunkOpt.value().numRows;
  auto cudfTable = std::move(chunkOpt.value().table);
  auto stream = cudfSplitReader_->stream();
  {
    // Patches 74, 77 and 78: what this chunk took, per row and read column,
    // for the reservations of the next ones. From the buffers the chunk
    // owns: a size read from the device here would make the scan thread wait
    // for its stream after every chunk with a string column.
    const auto chunkBytes = LearnedChunkBytes::instance().observe(
        chunkBytesKey(split_->filePath), readColumnNames_, *cudfTable);
    if (chunkBytes > maxChunkBytes_.load(std::memory_order_relaxed)) {
      maxChunkBytes_.store(chunkBytes, std::memory_order_relaxed);
    }
    if (measuredPeak.has_value()) {
      // Patch 99-scan: a peak below the chunk's own output is a masked
      // measurement (see observePeak): the first of a set is discarded and
      // the set reads alone once more, the second records the output.
      switch (LearnedChunkBytes::instance().observePeak(
          chunkBytesKey(split_->filePath),
          readColumnNames_,
          static_cast<std::size_t>(nRows),
          static_cast<std::size_t>(std::max<int64_t>(*measuredPeak, 0)),
          chunkBytes)) {
        case LearnedChunkBytes::PeakOutcome::kRecorded:
          totalPeakMeasuredReads_.fetch_add(1, std::memory_order_relaxed);
          break;
        case LearnedChunkBytes::PeakOutcome::kMasked:
          totalPeakMaskedReads_.fetch_add(1, std::memory_order_relaxed);
          break;
        case LearnedChunkBytes::PeakOutcome::kIgnored:
          break;
      }
    }
  }

  if (!partitionKeyNames_.empty()) {
    // The partition key columns follow the read columns, the layout the
    // remaining filter was compiled against. They are temporaries when that
    // filter copies the rows it keeps.
    auto columns = cudfTable->release();
    VELOX_CHECK_EQ(
        columns.size(),
        readColumnNames_.size(),
        "cuDF table scan read an unexpected number of columns");
    auto partitionKeyColumns = makePartitionKeyColumns(
        nRows,
        stream,
        optimizedRemainingFilter_ ? get_temp_mr() : get_output_mr());
    std::move(
        partitionKeyColumns.begin(),
        partitionKeyColumns.end(),
        std::back_inserter(columns));
    cudfTable = std::make_unique<cudf::table>(std::move(columns));
  }

  uint64_t filterTimeUs{0};
  // Patch 81: a filter-first read hands out filtered chunks already.
  if (optimizedRemainingFilter_ && !cudfSplitReader_->filterApplied()) {
    MicrosecondWallTimer filterTimer(&filterTimeUs);
    auto cudfTableColumns = cudfTable->release();
    std::vector<cudf::column_view> inputViews;
    inputViews.reserve(cudfTableColumns.size());
    for (auto& col : cudfTableColumns) {
      inputViews.push_back(col->view());
    }
    auto filterResult =
        maskedRemainingFilter_->eval(inputViews, stream, get_temp_mr());
    const auto maskView = asView(filterResult);
    auto originalTable =
        std::make_unique<cudf::table>(std::move(cudfTableColumns));
    // Patch 99-scan: a mask that keeps every row passes the chunk through.
    // apply_retention_mask gathers a full copy of the table on the output
    // resource while the input is still alive, a second allocation of the
    // chunk's size (for a chunk of the telemetry table's long strings up to
    // 5 GB: the gather.cuh cudaErrorMemoryAllocation site), and the
    // telemetry filters often keep every row of a chunk. One reduction over
    // the mask decides; a NULL counts as a dropped row. Only without
    // partition key columns: those were built on the temporary resource for
    // the copy to take from, and stay there if passed through.
    if (partitionKeyNames_.empty() &&
        maskKeepsEveryRow(maskView, nRows, stream)) {
      cudfTable = std::move(originalTable);
      totalRemainingFilterKeepAllChunks_.fetch_add(
          1, std::memory_order_relaxed);
    } else {
      cudfTable = cudf::apply_retention_mask(
          *originalTable, maskView, stream, get_output_mr());
      nRows = cudfTable->num_rows();
    }
  }
  totalRemainingFilterTime_.fetch_add(
      filterTimeUs * 1000, std::memory_order_relaxed);

  if (!partitionKeyNames_.empty()) {
    // Project to the output columns by name: the table holds the read columns
    // and then the partition keys, while the output interleaves them. A
    // partition key may be projected under several names.
    auto columns = cudfTable->release();
    std::unordered_map<std::string, size_t> columnIndices;
    for (size_t i = 0; i < readColumnNames_.size(); ++i) {
      columnIndices.emplace(readColumnNames_[i], i);
    }
    for (size_t i = 0; i < partitionKeyNames_.size(); ++i) {
      columnIndices.emplace(partitionKeyNames_[i], readColumnNames_.size() + i);
    }
    std::vector<size_t> outputIndices;
    outputIndices.reserve(outputSourceNames_.size());
    std::vector<size_t> remainingUses(columns.size(), 0);
    for (const auto& name : outputSourceNames_) {
      const auto it = columnIndices.find(name);
      VELOX_CHECK(
          it != columnIndices.end(),
          "Output column {} was neither read nor materialized",
          name);
      outputIndices.push_back(it->second);
      ++remainingUses[it->second];
    }
    std::vector<std::unique_ptr<cudf::column>> outputColumns;
    outputColumns.reserve(outputIndices.size());
    for (const auto index : outputIndices) {
      auto& column = columns[index];
      outputColumns.push_back(
          --remainingUses[index] == 0 ? std::move(column)
                                      : std::make_unique<cudf::column>(
                                            *column, stream, get_output_mr()));
    }
    cudfTable =
        std::make_unique<cudf::table>(std::move(outputColumns), nRows);
  } else if (outputType_->size() < cudfTable->num_columns()) {
    auto cudfTableColumns = cudfTable->release();
    std::vector<std::unique_ptr<cudf::column>> outputColumns;
    outputColumns.reserve(outputType_->size());
    std::move(
        cudfTableColumns.begin(),
        cudfTableColumns.begin() + outputType_->size(),
        std::back_inserter(outputColumns));
    cudfTable =
        std::make_unique<cudf::table>(std::move(outputColumns), nRows);
  }

  // Patch 117: the producer of a shared read publishes a copy of its result
  // when the whole split came out in this chunk and the result is small; a
  // split read in several chunks or a large result is read by every scan.
  // The projected table above is built with its row count, which a result
  // without a column (count(*) with a filter) carries to its followers.
  std::shared_ptr<const cudf::table> toShare;
  std::size_t shareBytes = 0;
  const bool producing = sharedScanKey_ && sharedProducer_;
  if (producing && cudfSplitReader_->exhausted()) {
    const auto& config = cudf_velox::CudfConfig::getInstance();
    shareBytes = cudfTableDeviceBytes(*cudfTable);
    if (shareBytes <=
        static_cast<std::size_t>(config.scanSharedResultMaxBytes)) {
      toShare = std::make_shared<cudf::table>(
          cudfTable->view(), stream, get_output_mr());
    }
  }
  auto output = wrapScanOutput(std::move(cudfTable), nRows, stream);
  if (producing) {
    // The stream is synchronised: the copy is complete.
    const auto& config = cudf_velox::CudfConfig::getInstance();
    const bool published = toShare != nullptr &&
        SharedScanResults::instance().publish(
            *sharedScanKey_,
            sharedScanOwnerId_,
            std::move(toShare),
            shareBytes,
            static_cast<std::size_t>(
                std::max<int64_t>(config.scanSharedResultTotalBytes, 0)));
    if (published) {
      sharedResultsPublished_.fetch_add(1, std::memory_order_relaxed);
      sharedResultBytes_.fetch_add(shareBytes, std::memory_order_relaxed);
    } else {
      SharedScanResults::instance().giveUp(
          *sharedScanKey_, sharedScanOwnerId_, /*unshareable=*/true);
      sharedResultUnshareable_.fetch_add(1, std::memory_order_relaxed);
    }
    sharedScanKey_.reset();
    sharedProducer_ = false;
    sharedGuard.dismissed = true;
  }
  return output;
}

std::unordered_map<std::string, RuntimeMetric>
CudfHiveDataSource::getRuntimeStats() {
  auto result = runtimeStats_.toRuntimeMetricMap();
  io::addIoStatsToRuntimeStats(*ioStatistics_, "", result);
  if (const auto it = result.find(std::string(io::kStorageReadBytes));
      it != result.end()) {
    // Preserve the DWIO value before a ReadFile-layer value overrides it.
    // Overread bytes are defined relative to this counter.
    result.emplace(kDwioStorageReadBytes, it->second);
  }
  // Preserve a zero-valued totalScanTime before scan timing is recorded.
  result.insert({
      {std::string(io::kTotalScanTime),
       RuntimeMetric(
           ioStatistics_->totalScanTimeNs(), RuntimeCounter::Unit::kNanos)},
      {std::string(Connector::kTotalRemainingFilterTime),
       RuntimeMetric(
           totalRemainingFilterTime_.load(std::memory_order_relaxed),
           RuntimeCounter::Unit::kNanos)},
      {"cudfScanMemoryWaits",
       RuntimeMetric(totalMemoryWaits_.load(std::memory_order_relaxed))},
      {"cudfScanMemoryWaitMs",
       RuntimeMetric(totalMemoryWaitMs_.load(std::memory_order_relaxed))},
      {"cudfScanSlotWaits",
       RuntimeMetric(totalSlotWaits_.load(std::memory_order_relaxed))},
      {"cudfScanChunkBytesMax",
       RuntimeMetric(
           maxChunkBytes_.load(std::memory_order_relaxed),
           RuntimeCounter::Unit::kBytes)},
      {"cudfScanExclusiveChunkReads",
       RuntimeMetric(
           totalExclusiveChunkReads_.load(std::memory_order_relaxed))},
      // Patch 141.
      {"cudfScanSmallReads",
       RuntimeMetric(totalSmallReads_.load(std::memory_order_relaxed))},
      {"cudfScanPeakMeasuredReads",
       RuntimeMetric(
           totalPeakMeasuredReads_.load(std::memory_order_relaxed))},
      // Patch 99-scan.
      {"cudfScanPeakMaskedReads",
       RuntimeMetric(totalPeakMaskedReads_.load(std::memory_order_relaxed))},
      {"cudfScanChunkScaledReservations",
       RuntimeMetric(
           totalChunkScaledReservations_.load(std::memory_order_relaxed))},
      // Patch 110: the admission's figures.
      {"cudfScanReserveBytesSum",
       RuntimeMetric(
           totalReserveBytes_.load(std::memory_order_relaxed),
           RuntimeCounter::Unit::kBytes)},
      {"cudfScanReserveBytesMax",
       RuntimeMetric(
           maxReserveBytes_.load(std::memory_order_relaxed),
           RuntimeCounter::Unit::kBytes)},
      {"cudfScanBudgetBytesMin",
       RuntimeMetric(
           minBudgetBytes_.load(std::memory_order_relaxed),
           RuntimeCounter::Unit::kBytes)},
      {"cudfScanLearnedReservations",
       RuntimeMetric(
           totalLearnedReservations_.load(std::memory_order_relaxed))},
      {"cudfScanPeakReservations",
       RuntimeMetric(totalPeakReservations_.load(std::memory_order_relaxed))},
      // Patch 112.
      {"cudfScanImplausiblePeaks",
       RuntimeMetric(totalImplausiblePeaks_.load(std::memory_order_relaxed))},
      {"cudfScanCappedReservations",
       RuntimeMetric(
           totalCappedReservations_.load(std::memory_order_relaxed))},
      {"cudfScanRemainingFilterKeepAllChunks",
       RuntimeMetric(totalRemainingFilterKeepAllChunks_.load(
           std::memory_order_relaxed))},
      {"cudfScanAdaptiveChunkedSplits",
       RuntimeMetric(
           totalAdaptiveChunkedSplits_.load(std::memory_order_relaxed))},
      {"cudfScanFilterFirstSplits",
       RuntimeMetric(filterFirstSplits_.load(std::memory_order_relaxed))},
      {"cudfScanFilterFirstRowsIn",
       RuntimeMetric(filterFirstRowsIn_.load(std::memory_order_relaxed))},
      {"cudfScanFilterFirstRowsOut",
       RuntimeMetric(filterFirstRowsOut_.load(std::memory_order_relaxed))},
      {"cudfScanFilterFirstPayloadRanges",
       RuntimeMetric(
           filterFirstPayloadRanges_.load(std::memory_order_relaxed))},
      // Patch 117.
      {"cudfScanSharedResultPublished",
       RuntimeMetric(
           sharedResultsPublished_.load(std::memory_order_relaxed))},
      {"cudfScanSharedResultHits",
       RuntimeMetric(sharedResultHits_.load(std::memory_order_relaxed))},
      {"cudfScanSharedResultWaitMs",
       RuntimeMetric(sharedResultWaitMs_.load(std::memory_order_relaxed))},
      {"cudfScanSharedResultUnshareable",
       RuntimeMetric(
           sharedResultUnshareable_.load(std::memory_order_relaxed))},
      {"cudfScanSharedResultWaitTimeouts",
       RuntimeMetric(
           sharedResultWaitTimeouts_.load(std::memory_order_relaxed))},
      {"cudfScanSharedResultBytes",
       RuntimeMetric(
           sharedResultBytes_.load(std::memory_order_relaxed),
           RuntimeCounter::Unit::kBytes)},
      // Patch 144.
      {"cudfScanFooterCacheHits",
       RuntimeMetric(footerCacheHits_.load(std::memory_order_relaxed))},
      {"cudfScanFooterCacheMisses",
       RuntimeMetric(footerCacheMisses_.load(std::memory_order_relaxed))},
      {"cudfScanFooterCacheEvictions",
       RuntimeMetric(footerCacheEvictions_.load(std::memory_order_relaxed))},
      {"cudfScanSplitsWithoutRowGroups",
       RuntimeMetric(splitsWithoutRowGroups_.load(std::memory_order_relaxed))},
  });
  if (hiveConfig_ != nullptr) {
    // Patch 146: reported by a scan that may read splits with the Velox
    // reader; any other scan's statistics are what they were.
    result.insert({
        {"cudfScanCpuReadSplits",
         RuntimeMetric(cpuReadSplits_.load(std::memory_order_relaxed))},
        {"cudfScanCpuReadRows",
         RuntimeMetric(cpuReadOutputRows_.load(std::memory_order_relaxed))},
        {"cudfScanCpuReadBatches",
         RuntimeMetric(cpuReadBatches_.load(std::memory_order_relaxed))},
        {"cudfScanCpuReadConvertNanos",
         RuntimeMetric(
             cpuReadConvertNanos_.load(std::memory_order_relaxed),
             RuntimeCounter::Unit::kNanos)},
        {"cudfScanFooterOnlySplits",
         RuntimeMetric(footerOnlySplits_.load(std::memory_order_relaxed))},
        {"cudfScanCpuReadRefusedSplits",
         RuntimeMetric(
             cpuReadRefusedSplits_.load(std::memory_order_relaxed))},
        {"cudfScanCpuReadPreloadedSplits",
         RuntimeMetric(
             cpuReadPreloadedSplits_.load(std::memory_order_relaxed))},
        {"cudfScanCpuReadPreloadedRows",
         RuntimeMetric(
             cpuReadPreloadedRows_.load(std::memory_order_relaxed))},
    });
    if (cpuReadHostBatches_) {
      // Patch 151: the batches among cudfScanCpuReadBatches handed on as host
      // batches, which took none of cudfScanCpuReadConvertNanos: the operator
      // behind the TableScan copies them to the device, or none does.
      result.emplace(
          "cudfScanCpuReadHostBatches",
          RuntimeMetric(
              numCpuReadHostBatches_.load(std::memory_order_relaxed)));
    }
  }
  const auto& ioStats = ioStats_->stats();
  for (const auto& [key, value] : ioStats) {
    // Keep the ReadFile-layer value under the established key.
    if (key == io::kStorageReadBytes) {
      result[std::string(key)] = value;
    } else {
      result.emplace(key, value);
    }
  }
  if (cpuDataSource_ != nullptr) {
    // Patch 146: what the Velox data source counted for the splits it read
    // (I/O, split and row group counts, its remaining filter's time), added
    // to this scan's figures of the same name. A name the two report in
    // different units keeps this scan's figure and gets the Velox one under
    // a prefix.
    for (const auto& [name, metric] : cpuDataSource_->getRuntimeStats()) {
      const auto it = result.find(name);
      if (it == result.end()) {
        result.emplace(name, metric);
      } else if (it->second.unit == metric.unit) {
        it->second.merge(metric);
      } else {
        result.emplace("cudfScanCpuRead." + name, metric);
      }
    }
  }
  return result;
}

const TypePtr& CudfHiveDataSource::columnType(const std::string& name) const {
  if (const auto it = columnTypes_.find(name); it != columnTypes_.end()) {
    return it->second;
  }
  const auto& dataColumns = tableHandle_->dataColumns();
  VELOX_USER_CHECK_NOT_NULL(
      dataColumns,
      "Table schema is required to resolve the type of filter-only column {}",
      name);
  return dataColumns->findChild(name);
}

std::optional<std::string> CudfHiveDataSource::partitionKeyValue(
    const std::string& name) const {
  const auto it = split_->partitionKeys.find(name);
  return it == split_->partitionKeys.end() ? std::nullopt : it->second;
}

bool CudfHiveDataSource::readTimestampPartitionValueAsLocalTime() const {
  const HiveConfig hiveConfig(cudfHiveConfig_->config());
  return hiveConfig.readTimestampPartitionValueAsLocalTime(
      connectorQueryCtx_->sessionProperties());
}

bool CudfHiveDataSource::partitionKeyFiltersAcceptSplit() const {
  if (partitionKeyFilters_.empty()) {
    return true;
  }
  const bool timestampValueAsLocalTime =
      readTimestampPartitionValueAsLocalTime();
  for (const auto& [subfield, filter] : partitionKeyFilters_) {
    const auto& name = subfield.baseName();
    const auto& partitionKey = partitionKeys_.at(name);
    if (!testPartitionKeyFilter(
            *filter,
            partitionKey.type,
            partitionKeyValue(name),
            partitionKey.dateValueDaysSinceEpoch,
            timestampValueAsLocalTime)) {
      VLOG(1) << "Skipping split " << split_->toString()
              << " because the filter on partition key " << name
              << " rejects its value";
      return false;
    }
  }
  return true;
}

std::vector<std::unique_ptr<cudf::scalar>>
CudfHiveDataSource::makePartitionKeyScalars(cuda::stream_ref stream) const {
  const bool timestampValueAsLocalTime =
      readTimestampPartitionValueAsLocalTime();
  // A TIMESTAMP key takes the type the split reader gives file timestamps
  // rather than the unit cuDF expressions default to, so that an expression
  // can combine the two.
  const auto timestampType = constantTimestampType(
      *cudfHiveConfig_, connectorQueryCtx_->sessionProperties());
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  scalars.reserve(partitionKeyNames_.size());
  for (const auto& name : partitionKeyNames_) {
    const auto& partitionKey = partitionKeys_.at(name);
    const auto constant = ::facebook::velox::connector::newConstantFromString(
        partitionKey.type,
        partitionKeyValue(name),
        pool_,
        timestampValueAsLocalTime,
        partitionKey.dateValueDaysSinceEpoch);
    scalars.push_back(makeScalarFromConstantExpr(
        std::make_shared<core::ConstantTypedExpr>(constant),
        pool_,
        partitionKey.type->isTimestamp() ? timestampType : std::nullopt,
        stream));
  }
  return scalars;
}

std::vector<std::unique_ptr<cudf::column>>
CudfHiveDataSource::makePartitionKeyColumns(
    cudf::size_type numRows,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) const {
  VELOX_CHECK_EQ(
      partitionKeyScalars_.size(),
      partitionKeyNames_.size(),
      "The partition key scalars of the split are missing");
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.reserve(partitionKeyScalars_.size());
  for (const auto& scalar : partitionKeyScalars_) {
    columns.push_back(
        cudf::make_column_from_scalar(*scalar, numRows, stream, mr));
  }
  return columns;
}

void CudfHiveDataSource::recordSkippedSplit() {
  runtimeStats_.skippedSplits++;
  // An unbounded length means the whole file, whose size the split does not
  // carry, so it contributes no byte count.
  if (split_->length != std::numeric_limits<uint64_t>::max()) {
    runtimeStats_.skippedSplitBytes += static_cast<int64_t>(split_->length);
  }
}

const RowTypePtr CudfHiveDataSource::getTableRowType() {
  if (cachedTableRowType_) {
    return cachedTableRowType_;
  }
  // The read columns and then the materialized partition keys: the layout of
  // the table the remaining filter is evaluated on.
  std::vector<std::string> names;
  std::vector<TypePtr> types;
  names.reserve(readColumnNames_.size() + partitionKeyNames_.size());
  types.reserve(readColumnNames_.size() + partitionKeyNames_.size());
  for (const auto& name : readColumnNames_) {
    names.push_back(name);
    types.push_back(columnType(name));
  }
  for (const auto& name : partitionKeyNames_) {
    names.push_back(name);
    types.push_back(partitionKeys_.at(name).type);
  }
  cachedTableRowType_ = ROW(std::move(names), std::move(types));
  return cachedTableRowType_;
}

} // namespace facebook::velox::cudf_velox::connector::hive
