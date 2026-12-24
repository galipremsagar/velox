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
#include "velox/connectors/paimon/PaimonFileIndexWriter.h"

#include <algorithm>
#include <bit>
#include <limits>
#include <numeric>
#include <span>
#include <string_view>
#include <utility>

#include <fmt/format.h>
#include <folly/container/F14Map.h>

#include "velox/buffer/Buffer.h"
#include "velox/common/base/Exceptions.h"
#include "velox/common/base/XxHashInline.h"
#include "velox/connectors/paimon/PaimonBloomFilter64.h"
#include "velox/connectors/paimon/PaimonHashMap.h"
#include "velox/connectors/paimon/PaimonJava.h"
#include "velox/connectors/paimon/PaimonRoaringBitmap.h"
#include "velox/connectors/paimon/aggregate/PaimonValues.h"
#include "velox/vector/FlatVector.h"

namespace facebook::velox::connector::paimon {
namespace {

using FileIndex = PaimonInsertTableHandle::WriteOptions::FileIndex;

// Row of a value that ColumnIndex::add() takes as a null. Only the rows of the
// values of a map key have it: PaimonFileIndexWriter::add() gives it to a null
// map and to a map without the key, where Paimon Java's MapFileIndexMaintainer
// writes a null.
constexpr vector_size_t kNullRow{-1};

// Returns the value that Paimon Java's file indexes take of a timestamp of
// Paimon precision 'precision': its milliseconds up to precision 3, and its
// microseconds above.
int64_t timestampValue(const Timestamp& timestamp, int32_t precision) {
  return precision <= 3 ? timestamp.toMillis() : timestamp.toMicros();
}

// Returns the kind of the keys that Paimon Java's bitmap and range-bitmap
// indexes make of values of 'kind': the values themselves, except timestamps,
// which they key by their milliseconds or microseconds as longs.
TypeKind keyKindOf(TypeKind kind) {
  switch (kind) {
    case TypeKind::BOOLEAN:
    case TypeKind::TINYINT:
    case TypeKind::SMALLINT:
    case TypeKind::INTEGER:
    case TypeKind::BIGINT:
    case TypeKind::REAL:
    case TypeKind::DOUBLE:
    case TypeKind::VARCHAR:
      return kind;
    case TypeKind::TIMESTAMP:
      return TypeKind::BIGINT;
    default:
      VELOX_UNREACHABLE("Paimon file indexes do not key: {}", kind);
  }
}

// Keys of a bitmap index, the distinct non-null values of its column as Java's
// boxed primitives or BinaryString in 'values', which Java keeps in a HashMap.
// Java tells none of them apart by identity, and all are Comparable.
class IndexKeys final : public PaimonHashMap::Keys {
 public:
  explicit IndexKeys(VectorPtr values) : values_(std::move(values)) {}

  bool isNull(int32_t /*key*/) const override {
    return false;
  }

  int32_t hashCode(int32_t key) const override {
    return aggregate::javaHashCode(*values_->type(), valueOf(key));
  }

  bool equals(int32_t left, int32_t right) const override {
    return aggregate::javaEquals(
        *values_->type(), valueOf(left), valueOf(right));
  }

  bool comparable() const override {
    return true;
  }

  int32_t compareTo(int32_t left, int32_t right) const override {
    return aggregate::compareValues(*values_, left, *values_, right);
  }

 private:
  aggregate::ValueRef valueOf(int32_t key) const {
    return {.vector = values_.get(), .index = key};
  }

  const VectorPtr values_;
};

// Sizes 'buffer' for at least 'numValues' values of T, doubling its size as
// it grows, and keeps its values: reallocate() keeps the bytes within the size
// of a buffer.
template <typename T>
void reserveValues(
    size_t numValues,
    memory::MemoryPool* pool,
    BufferPtr& buffer) {
  const auto size = buffer == nullptr ? 0 : buffer->size() / sizeof(T);
  if (numValues <= size) {
    return;
  }
  const auto newSize = std::max<size_t>(numValues, 2 * size);
  if (buffer == nullptr) {
    buffer = AlignedBuffer::allocate<T>(newSize, pool);
  } else {
    AlignedBuffer::reallocate<T>(&buffer, newSize);
  }
}

// Keys of the rows of an index, as Paimon Java's bitmap and range-bitmap
// indexes key their maps of rows by value: values that Java's equals() of
// their class tells apart have different keys, so NaNs have one key, and -0.0
// and 0.0 have two. Numbers the keys in the order of their first rows, and
// keeps the value of the first row of each, as Java's maps keep their first
// keys.
class RowKeys {
 public:
  // Key of the row of a null.
  static constexpr uint32_t kNullKey{std::numeric_limits<uint32_t>::max()};

  // Keys of values of 'type', of Paimon precision 'timestampPrecision' for a
  // TIMESTAMP.
  RowKeys(
      const Type& type,
      int32_t timestampPrecision,
      memory::MemoryPool* pool)
      : kind_(type.kind()),
        keyKind_(keyKindOf(kind_)),
        timestampPrecision_(timestampPrecision),
        pool_(pool) {}

  // Adds the keys of the values of 'rows' of 'values', in order, after the
  // rows it added before. A row of kNullRow adds a null.
  void add(const DecodedVector& values, std::span<const vector_size_t> rows) {
    if (rows.empty()) {
      return;
    }
    reserveValues<uint32_t>(numRows_ + rows.size(), pool_, rowKeys_);
    switch (kind_) {
      case TypeKind::BOOLEAN:
        addKeys<bool>(values, rows, [](bool value) { return int64_t{value}; });
        break;
      case TypeKind::TINYINT:
        addKeys<int8_t>(
            values, rows, [](int8_t value) { return int64_t{value}; });
        break;
      case TypeKind::SMALLINT:
        addKeys<int16_t>(
            values, rows, [](int16_t value) { return int64_t{value}; });
        break;
      case TypeKind::INTEGER:
        addKeys<int32_t>(
            values, rows, [](int32_t value) { return int64_t{value}; });
        break;
      case TypeKind::BIGINT:
        addKeys<int64_t>(values, rows, [](int64_t value) { return value; });
        break;
      case TypeKind::REAL:
        addKeys<float>(values, rows, [](float value) {
          return int64_t{std::bit_cast<uint32_t>(value)};
        });
        break;
      case TypeKind::DOUBLE:
        addKeys<double>(values, rows, [](double value) {
          return std::bit_cast<int64_t>(value);
        });
        break;
      case TypeKind::TIMESTAMP:
        addKeys<Timestamp>(values, rows, [this](const Timestamp& value) {
          return timestampValue(value, timestampPrecision_);
        });
        break;
      case TypeKind::VARCHAR:
        // Takes the value by reference: a StringView holds a short string in
        // itself, so a view of a copy would outlive the copy.
        addKeys<StringView>(values, rows, [](const StringView& value) {
          return std::string_view(value.data(), value.size());
        });
        break;
      default:
        VELOX_UNREACHABLE("Paimon file indexes do not key: {}", kind_);
    }
  }

  TypeKind keyKind() const {
    return keyKind_;
  }

  uint32_t numRows() const {
    return numRows_;
  }

  uint32_t numKeys() const {
    return static_cast<uint32_t>(
        keyKind_ == TypeKind::VARCHAR ? stringKeys_.size() : fixedKeys_.size());
  }

  // Returns the key of row 'row', or kNullKey.
  uint32_t keyOf(uint32_t row) const {
    return rowKeys_->as<uint32_t>()[row];
  }

  // Returns the value of 'key' of a type other than VARCHAR as a long: a
  // boolean as 0 or 1, the milliseconds or microseconds of a timestamp, and
  // the bits of a floating-point number.
  int64_t fixedKey(uint32_t key) const {
    return fixedKeys_[key];
  }

  float floatKey(uint32_t key) const {
    return std::bit_cast<float>(static_cast<uint32_t>(fixedKeys_[key]));
  }

  double doubleKey(uint32_t key) const {
    return std::bit_cast<double>(fixedKeys_[key]);
  }

  std::string_view stringKey(uint32_t key) const {
    return *stringKeys_[key];
  }

  // Returns the order of Java's comparator of the values of keys 'left' and
  // 'right'.
  int32_t compareKeys(uint32_t left, uint32_t right) const {
    switch (keyKind_) {
      case TypeKind::VARCHAR:
        return stringKeys_[left]->compare(*stringKeys_[right]);
      case TypeKind::REAL:
        return PaimonJava::compare(floatKey(left), floatKey(right));
      case TypeKind::DOUBLE:
        return PaimonJava::compare(doubleKey(left), doubleKey(right));
      default:
        return PaimonJava::compare(fixedKeys_[left], fixedKeys_[right]);
    }
  }

  // Returns the number of bytes of the value of 'key' as Java's DataOutput and
  // ByteBuffer write it.
  int32_t keySize(uint32_t key) const {
    switch (keyKind_) {
      case TypeKind::BOOLEAN:
      case TypeKind::TINYINT:
        return 1;
      case TypeKind::SMALLINT:
        return 2;
      case TypeKind::INTEGER:
      case TypeKind::REAL:
        return 4;
      case TypeKind::BIGINT:
      case TypeKind::DOUBLE:
        return 8;
      case TypeKind::VARCHAR:
        return 4 + static_cast<int32_t>(stringKeys_[key]->size());
      default:
        VELOX_UNREACHABLE("Paimon file indexes do not key: {}", keyKind_);
    }
  }

  // Appends the value of 'key' as Java's ByteBuffer writes it: a string as its
  // size and bytes, and a floating-point number with its bits.
  void appendKey(uint32_t key, std::string& bytes) const {
    switch (keyKind_) {
      case TypeKind::BOOLEAN:
      case TypeKind::TINYINT:
        bytes.push_back(static_cast<char>(fixedKeys_[key]));
        break;
      case TypeKind::SMALLINT:
        PaimonJava::appendBigEndian(
            static_cast<int16_t>(fixedKeys_[key]), bytes);
        break;
      case TypeKind::INTEGER:
      case TypeKind::REAL:
        PaimonJava::appendBigEndian(
            static_cast<int32_t>(fixedKeys_[key]), bytes);
        break;
      case TypeKind::BIGINT:
      case TypeKind::DOUBLE:
        PaimonJava::appendBigEndian(fixedKeys_[key], bytes);
        break;
      case TypeKind::VARCHAR:
        PaimonJava::appendBigEndian(
            static_cast<int32_t>(stringKeys_[key]->size()), bytes);
        bytes += *stringKeys_[key];
        break;
      default:
        VELOX_UNREACHABLE("Paimon file indexes do not key: {}", keyKind_);
    }
  }

  // Returns whether the last non-null row repeats an earlier key, as the
  // second 'a' of 'a, b, a' does. Paimon Java looks the key of each non-null
  // row up with HashMap.computeIfAbsent, which resizes the map at the start of
  // a call once the map holds more keys than its threshold. So the lookup of
  // such a row can still resize the map, and change the order of its keys.
  bool endsWithRepeatedKey() const {
    return numKeyedRows_ > lastNewKeyRow_;
  }

 private:
  // Adds the key of the value that 'toKey' makes of the value of each of
  // 'rows', and records the key of each row.
  template <typename T, typename ToKey>
  void addKeys(
      const DecodedVector& values,
      std::span<const vector_size_t> rows,
      const ToKey& toKey) {
    auto* rowKeys = rowKeys_->asMutable<uint32_t>();
    for (const auto row : rows) {
      if (row == kNullRow || values.isNullAt(row)) {
        rowKeys[numRows_++] = kNullKey;
        continue;
      }
      const auto value = values.valueAt<T>(row);
      rowKeys[numRows_++] = addKey(toKey(value));
    }
  }

  // Returns the key of the value of a type other than VARCHAR whose long is
  // 'value', which it adds unless an earlier row has it.
  uint32_t addKey(int64_t value) {
    ++numKeyedRows_;
    const auto [it, inserted] = fixedIds_.try_emplace(
        javaBits(value), static_cast<uint32_t>(fixedKeys_.size()));
    if (inserted) {
      fixedKeys_.push_back(value);
      lastNewKeyRow_ = numKeyedRows_;
    }
    return it->second;
  }

  uint32_t addKey(std::string_view value) {
    ++numKeyedRows_;
    if (const auto it = stringIds_.find(value); it != stringIds_.end()) {
      return it->second;
    }
    const auto key = static_cast<uint32_t>(stringKeys_.size());
    const auto [it, _] = stringIds_.emplace(std::string(value), key);
    stringKeys_.push_back(&it->first);
    lastNewKeyRow_ = numKeyedRows_;
    return key;
  }

  // Returns the long 'value' of a value as the bits that Java's equals() of
  // its class compares: those of the canonical NaN for each NaN.
  int64_t javaBits(int64_t value) const {
    switch (keyKind_) {
      case TypeKind::REAL:
        return int64_t{static_cast<uint32_t>(PaimonJava::floatToIntBits(
            std::bit_cast<float>(static_cast<uint32_t>(value))))};
      case TypeKind::DOUBLE:
        return PaimonJava::doubleToLongBits(std::bit_cast<double>(value));
      default:
        return value;
    }
  }

  const TypeKind kind_;
  // Kind of the keys: that of the values, or BIGINT for timestamps.
  const TypeKind keyKind_;
  const int32_t timestampPrecision_;
  memory::MemoryPool* const pool_;

  // Key of each row, or kNullKey.
  BufferPtr rowKeys_;
  uint32_t numRows_{0};

  // Keys of values of types other than VARCHAR by the bits that Java's
  // equals() compares, and the long of the value of each key.
  folly::F14FastMap<int64_t, uint32_t> fixedIds_;
  std::vector<int64_t> fixedKeys_;

  // Keys of strings by value, and the value of each key.
  folly::F14NodeMap<std::string, uint32_t> stringIds_;
  std::vector<const std::string*> stringKeys_;

  // Number of non-null rows, and of those up to the first row of the last
  // new key.
  int64_t numKeyedRows_{0};
  int64_t lastNewKeyRow_{0};
};

} // namespace

class PaimonFileIndexWriter::BloomFilterIndex : public ColumnIndex {
 public:
  // Bloom filter of 'index' of values of 'type', of Paimon precision
  // 'timestampPrecision' for a TIMESTAMP. Paimon Java's BloomFilter64 sizes
  // the filter.
  BloomFilterIndex(
      const FileIndex& index,
      const Type& type,
      int32_t timestampPrecision,
      memory::MemoryPool* pool)
      : kind_(type.kind()),
        timestampPrecision_(timestampPrecision),
        numBits_(index.bloomFilterBits()),
        numHashFunctions_(index.bloomFilterHashFunctions()),
        bits_(
            AlignedBuffer::allocate<uint8_t>(numBits_ / 8, pool, uint8_t{0})) {
    VELOX_CHECK_GT(numBits_, 0);
  }

  void add(const DecodedVector& values, std::span<const vector_size_t> rows)
      override {
    // FastHash: Thomas Wang's hash of integers, the bits of floating-point
    // numbers and timestamps, and XXH64 of strings and binaries.
    switch (kind_) {
      case TypeKind::TINYINT:
        addHashes<int8_t>(values, rows, PaimonJava::longHash);
        break;
      case TypeKind::SMALLINT:
        addHashes<int16_t>(values, rows, PaimonJava::longHash);
        break;
      case TypeKind::INTEGER:
        addHashes<int32_t>(values, rows, PaimonJava::longHash);
        break;
      case TypeKind::BIGINT:
        addHashes<int64_t>(values, rows, PaimonJava::longHash);
        break;
      case TypeKind::REAL:
        addHashes<float>(values, rows, [](float value) {
          return PaimonJava::longHash(PaimonJava::floatToIntBits(value));
        });
        break;
      case TypeKind::DOUBLE:
        addHashes<double>(values, rows, [](double value) {
          return PaimonJava::longHash(PaimonJava::doubleToLongBits(value));
        });
        break;
      case TypeKind::VARCHAR:
      case TypeKind::VARBINARY:
        addHashes<StringView>(values, rows, [](StringView value) {
          return static_cast<int64_t>(XXH64(value.data(), value.size(), 0));
        });
        break;
      case TypeKind::TIMESTAMP:
        addHashes<Timestamp>(values, rows, [this](const Timestamp& value) {
          return PaimonJava::longHash(
              timestampValue(value, timestampPrecision_));
        });
        break;
      default:
        VELOX_UNREACHABLE("Paimon bloom filters do not take: {}", kind_);
    }
  }

  // The number of hash functions as a big-endian int, then the bits.
  std::string serialize() override {
    std::string bytes;
    PaimonJava::appendBigEndian(numHashFunctions_, bytes);
    bytes.append(bits_->as<char>(), numBits_ / 8);
    return bytes;
  }

 private:
  template <typename T, typename Hash>
  void addHashes(
      const DecodedVector& values,
      std::span<const vector_size_t> rows,
      const Hash& hash) {
    auto* bits = bits_->asMutable<uint8_t>();
    for (const auto row : rows) {
      if (row != kNullRow && !values.isNullAt(row)) {
        PaimonBloomFilter64::addHash(
            hash(values.valueAt<T>(row)), numHashFunctions_, numBits_, bits);
      }
    }
  }

  const TypeKind kind_;
  const int32_t timestampPrecision_;
  const int32_t numBits_;
  const int32_t numHashFunctions_;
  const BufferPtr bits_;
};

class PaimonFileIndexWriter::BitmapIndex : public ColumnIndex {
 public:
  // Bitmap index 'index', named 'name', of values of 'type', of Paimon
  // precision 'timestampPrecision' for a TIMESTAMP.
  BitmapIndex(
      const FileIndex& index,
      const Type& type,
      int32_t timestampPrecision,
      std::string name,
      memory::MemoryPool* pool)
      : version_(index.bitmapVersion),
        blockSize_(index.bitmapIndexBlockSize),
        name_(std::move(name)),
        pool_(pool),
        keys_(type, timestampPrecision, pool) {}

  void add(const DecodedVector& values, std::span<const vector_size_t> rows)
      override {
    keys_.add(values, rows);
  }

  // BitmapFileIndex.Writer.serializedBytes: the version, the meta of the
  // version, then the bitmap of the nulls unless a meta holds its one row,
  // and the bitmaps of the values that the meta does not hold the one row of,
  // in the order of Java's HashMap of the values.
  std::string serialize() override {
    // TODO: Allocate the vectors here, which hold a value for each key or row,
    // from the memory pool as Velox buffers, so that the pool tracks their
    // memory.
    const auto numRows = keys_.numRows();
    const auto numKeys = keys_.numKeys();
    // The rows of each value in ascending order, grouped by key with a counting
    // sort, and the rows of nulls.
    std::vector<uint32_t> keyRowOffsets(numKeys + 1, 0);
    std::vector<uint32_t> nullRows;
    for (uint32_t row = 0; row < numRows; ++row) {
      const auto key = keys_.keyOf(row);
      if (key == RowKeys::kNullKey) {
        nullRows.push_back(row);
      } else {
        ++keyRowOffsets[key + 1];
      }
    }
    // Turns the number of rows of each key into the offset of its rows in
    // 'keyRows': the rows of key k go from 'keyRowOffsets[k]' up to
    // 'keyRowOffsets[k + 1]'. The loop below then puts each row at the next
    // offset of its key, which keeps the rows of a key in ascending order.
    std::partial_sum(
        keyRowOffsets.begin(), keyRowOffsets.end(), keyRowOffsets.begin());
    std::vector<uint32_t> keyRows(keyRowOffsets.back());
    auto nextRows = keyRowOffsets;
    for (uint32_t row = 0; row < numRows; ++row) {
      const auto key = keys_.keyOf(row);
      if (key != RowKeys::kNullKey) {
        keyRows[nextRows[key]++] = row;
      }
    }
    const auto rowsOf = [&](uint32_t key) {
      return std::span<const uint32_t>(
          keyRows.data() + keyRowOffsets[key],
          keyRowOffsets[key + 1] - keyRowOffsets[key]);
    };

    const auto orderedKeys = javaOrder(numKeys);
    const auto nullBitmap = PaimonRoaringBitmap::serialize32(nullRows);
    // The offset of the bitmap of each value in the body, or -1 - its row if
    // it has one.
    std::vector<int32_t> offsets(numKeys);
    std::vector<std::string> bitmaps(numKeys);
    // The body starts with the bitmap of the nulls only if more than one row is
    // null: the meta holds the row of a single null as -1 - row, as it holds
    // the row of a value of one row, and no nulls have no bitmap.
    int32_t bodySize =
        nullRows.size() <= 1 ? 0 : static_cast<int32_t>(nullBitmap.size());
    for (const auto key : orderedKeys) {
      const auto rows = rowsOf(key);
      if (rows.size() == 1) {
        offsets[key] = -1 - static_cast<int32_t>(rows[0]);
        continue;
      }
      bitmaps[key] = PaimonRoaringBitmap::serialize32(rows);
      offsets[key] = bodySize;
      bodySize += static_cast<int32_t>(bitmaps[key].size());
    }

    std::string bytes;
    bytes.push_back(static_cast<char>(version_));
    PaimonJava::appendBigEndian(static_cast<int32_t>(numRows), bytes);
    PaimonJava::appendBigEndian(static_cast<int32_t>(numKeys), bytes);
    bytes.push_back(nullRows.empty() ? 0 : 1);
    if (!nullRows.empty()) {
      PaimonJava::appendBigEndian(
          nullRows.size() == 1 ? -1 - static_cast<int32_t>(nullRows[0]) : 0,
          bytes);
      // Version 2 also writes the size of the bitmap of the nulls. Version 1
      // writes the bitmap too, but not its size: its readers take the size of
      // a bitmap from the offset of the next one, or read the roaring bitmap,
      // which holds its own size.
      if (version_ == 2) {
        PaimonJava::appendBigEndian(
            static_cast<int32_t>(nullBitmap.size()), bytes);
      }
    }
    if (version_ == 1) {
      // BitmapFileIndexMeta: each value with its offset.
      for (const auto key : orderedKeys) {
        appendKey(key, bytes);
        PaimonJava::appendBigEndian(offsets[key], bytes);
      }
    } else {
      appendIndexBlocks(orderedKeys, offsets, bitmaps, bytes);
    }
    if (nullRows.size() > 1) {
      bytes += nullBitmap;
    }
    for (const auto key : orderedKeys) {
      bytes += bitmaps[key];
    }
    return bytes;
  }

 private:
  // Returns the keys in the order of Java's HashMap of them. Java looks each
  // key of a non-null row up with computeIfAbsent, which resizes the map in a
  // call after the call that fills it.
  //
  // PaimonHashMap takes a key by its index in 'keys', which holds the Java
  // value of key i at index i, and hashes and compares the values there. So
  // computeIfAbsent(key) adds the value of 'key', and adding keys 0 to
  // 'numKeys' - 1 adds the values in the order of their first rows.
  std::vector<uint32_t> javaOrder(uint32_t numKeys) const {
    if (numKeys == 0) {
      return {};
    }
    const IndexKeys keys(javaKeys(numKeys));
    PaimonHashMap map(keys);
    for (int32_t key = 0; key < static_cast<int32_t>(numKeys); ++key) {
      map.computeIfAbsent(key);
    }
    // Only resizes the map, as the lookup of the repeated key of the last row
    // does in Java: key 0 is in the map, so the call inserts nothing. For
    // example, 13 keys stay in 16 bins unless a row follows the first row of
    // the 13th, which resizes the map to 32 bins. One call is enough, as a
    // resize doubles the threshold.
    if (keys_.endsWithRepeatedKey()) {
      map.computeIfAbsent(0);
    }
    std::vector<uint32_t> orderedKeys;
    orderedKeys.reserve(numKeys);
    for (const auto node : map.nodes()) {
      orderedKeys.push_back(static_cast<uint32_t>(map.keyOf(node)));
    }
    return orderedKeys;
  }

  // Returns the keys as Java's values: a vector of the type that holds them.
  VectorPtr javaKeys(uint32_t numKeys) const {
    switch (keys_.keyKind()) {
      case TypeKind::BOOLEAN:
        return makeKeys<bool>(BOOLEAN(), numKeys, [&](uint32_t key) {
          return keys_.fixedKey(key) != 0;
        });
      case TypeKind::TINYINT:
        return makeKeys<int8_t>(TINYINT(), numKeys, [&](uint32_t key) {
          return static_cast<int8_t>(keys_.fixedKey(key));
        });
      case TypeKind::SMALLINT:
        return makeKeys<int16_t>(SMALLINT(), numKeys, [&](uint32_t key) {
          return static_cast<int16_t>(keys_.fixedKey(key));
        });
      case TypeKind::INTEGER:
        return makeKeys<int32_t>(INTEGER(), numKeys, [&](uint32_t key) {
          return static_cast<int32_t>(keys_.fixedKey(key));
        });
      case TypeKind::BIGINT:
        return makeKeys<int64_t>(BIGINT(), numKeys, [&](uint32_t key) {
          return keys_.fixedKey(key);
        });
      case TypeKind::REAL:
        return makeKeys<float>(
            REAL(), numKeys, [&](uint32_t key) { return keys_.floatKey(key); });
      case TypeKind::DOUBLE:
        return makeKeys<double>(DOUBLE(), numKeys, [&](uint32_t key) {
          return keys_.doubleKey(key);
        });
      case TypeKind::VARCHAR:
        return makeKeys<StringView>(VARCHAR(), numKeys, [&](uint32_t key) {
          return StringView(keys_.stringKey(key));
        });
      default:
        VELOX_UNREACHABLE(
            "Paimon file indexes do not key: {}", keys_.keyKind());
    }
  }

  // Returns a vector of 'type' of the 'numKeys' values that 'toValue' makes of
  // the keys.
  template <typename T, typename ToValue>
  VectorPtr makeKeys(
      const TypePtr& type,
      uint32_t numKeys,
      const ToValue& toValue) const {
    auto keys = BaseVector::create<FlatVector<T>>(type, numKeys, pool_);
    for (uint32_t key = 0; key < numKeys; ++key) {
      keys->set(key, toValue(key));
    }
    return keys;
  }

  // Appends the value of 'key' as Java's DataOutput writes it, with the bits
  // of the canonical NaN for a NaN.
  void appendKey(uint32_t key, std::string& bytes) const {
    switch (keys_.keyKind()) {
      case TypeKind::REAL:
        PaimonJava::appendBigEndian(
            PaimonJava::floatToIntBits(keys_.floatKey(key)), bytes);
        break;
      case TypeKind::DOUBLE:
        PaimonJava::appendBigEndian(
            PaimonJava::doubleToLongBits(keys_.doubleKey(key)), bytes);
        break;
      default:
        keys_.appendKey(key, bytes);
        break;
    }
  }

  // BitmapFileIndexMetaV2.serialize after the null bitmap: the entries of the
  // values sorted by Java's comparator, in blocks of at most 'blockSize_'
  // bytes: the number of blocks, the first value and offset of each block, the
  // size of the blocks, then each block: its number of entries and the value,
  // offset and length of each entry, with -1 as the length of a value of one
  // row.
  void appendIndexBlocks(
      const std::vector<uint32_t>& orderedKeys,
      const std::vector<int32_t>& offsets,
      const std::vector<std::string>& bitmaps,
      std::string& bytes) const {
    // The blocks list the entries sorted by value, as Java's
    // BitmapFileIndexMetaV2 does, for readers to find the block of a value by
    // the first values of the blocks. The bitmaps stay in the order of Java's
    // HashMap of the values.
    std::vector<uint32_t> sorted = orderedKeys;
    std::stable_sort(
        sorted.begin(), sorted.end(), [&](uint32_t left, uint32_t right) {
          return keys_.compareKeys(left, right) < 0;
        });
    struct Block {
      int32_t offset{0};
      // Bytes of the block: the number of entries and the entries.
      int32_t size{4};
      std::vector<uint32_t> keys{};
    };
    std::vector<Block> blocks;
    for (const auto key : sorted) {
      const auto entrySize = 8 + keys_.keySize(key);
      if (blocks.empty() || blocks.back().size + entrySize > blockSize_) {
        // Paimon Java fails the write too when an entry, such as one of a long
        // string, does not fit an empty block.
        VELOX_USER_CHECK_LE(
            4 + entrySize,
            blockSize_,
            "Paimon bitmap index must have an 'index-block-size' that fits each "
            "entry: {}",
            name_);
        const auto offset =
            blocks.empty() ? 0 : blocks.back().offset + blocks.back().size;
        blocks.push_back({.offset = offset, .size = 4, .keys = {}});
      }
      blocks.back().size += entrySize;
      blocks.back().keys.push_back(key);
    }
    PaimonJava::appendBigEndian(static_cast<int32_t>(blocks.size()), bytes);
    int32_t blocksSize{0};
    for (const auto& block : blocks) {
      appendKey(block.keys.front(), bytes);
      PaimonJava::appendBigEndian(block.offset, bytes);
      blocksSize += block.size;
    }
    PaimonJava::appendBigEndian(blocksSize, bytes);
    for (const auto& block : blocks) {
      PaimonJava::appendBigEndian(
          static_cast<int32_t>(block.keys.size()), bytes);
      for (const auto key : block.keys) {
        appendKey(key, bytes);
        PaimonJava::appendBigEndian(offsets[key], bytes);
        PaimonJava::appendBigEndian(
            offsets[key] < 0 ? -1 : static_cast<int32_t>(bitmaps[key].size()),
            bytes);
      }
    }
  }

  const int32_t version_;
  const int64_t blockSize_;
  const std::string name_;
  memory::MemoryPool* const pool_;
  RowKeys keys_;
};

class PaimonFileIndexWriter::BsiIndex : public ColumnIndex {
 public:
  // Bit-sliced index, named 'name', of values of 'type', of Paimon precision
  // 'timestampPrecision' for a TIMESTAMP.
  BsiIndex(
      const Type& type,
      int32_t timestampPrecision,
      std::string name,
      memory::MemoryPool* pool)
      : kind_(type.kind()),
        timestampPrecision_(timestampPrecision),
        name_(std::move(name)),
        pool_(pool) {}

  void add(const DecodedVector& values, std::span<const vector_size_t> rows)
      override {
    if (rows.empty()) {
      return;
    }
    reserveValues<int64_t>(numRows_ + rows.size(), pool_, values_);
    // The value mapper of BitSliceIndexBitmapFileIndex: integers and the
    // unscaled values of decimals as longs, and timestamps as their
    // milliseconds or microseconds.
    switch (kind_) {
      case TypeKind::TINYINT:
        addValues<int8_t>(
            values, rows, [](int8_t value) { return int64_t{value}; });
        break;
      case TypeKind::SMALLINT:
        addValues<int16_t>(
            values, rows, [](int16_t value) { return int64_t{value}; });
        break;
      case TypeKind::INTEGER:
        addValues<int32_t>(
            values, rows, [](int32_t value) { return int64_t{value}; });
        break;
      case TypeKind::BIGINT:
        addValues<int64_t>(values, rows, [](int64_t value) { return value; });
        break;
      case TypeKind::HUGEINT:
        // Decimal.toUnscaledLong of a decimal of a precision above 18 fails
        // unless its unscaled value fits in a long.
        addValues<int128_t>(values, rows, [this](int128_t value) {
          VELOX_USER_CHECK_GE(
              value,
              std::numeric_limits<int64_t>::min(),
              "Paimon bsi index must have DECIMAL values whose unscaled "
              "values fit in a BIGINT: {}",
              name_);
          VELOX_USER_CHECK_LE(
              value,
              std::numeric_limits<int64_t>::max(),
              "Paimon bsi index must have DECIMAL values whose unscaled "
              "values fit in a BIGINT: {}",
              name_);
          return static_cast<int64_t>(value);
        });
        break;
      case TypeKind::TIMESTAMP:
        addValues<Timestamp>(values, rows, [this](const Timestamp& value) {
          return timestampValue(value, timestampPrecision_);
        });
        break;
      default:
        VELOX_UNREACHABLE("Paimon bsi indexes do not take: {}", kind_);
    }
  }

  // BitSliceIndexBitmapFileIndex.Writer.serializedBytes: version 1, the
  // number of rows, then whether a value is not negative and the bit-sliced
  // index of those values, and whether a value is negative and the bit-sliced
  // index of the magnitudes of those values.
  std::string serialize() override {
    std::string bytes;
    bytes.push_back(kVersion);
    PaimonJava::appendBigEndian(static_cast<int32_t>(numRows_), bytes);
    appendSlices(/*negative=*/false, bytes);
    appendSlices(/*negative=*/true, bytes);
    return bytes;
  }

 private:
  // Version of the index, BitSliceIndexBitmapFileIndex.VERSION_1.
  static constexpr char kVersion{1};

  // Version of the bit-sliced index of the values of a sign,
  // BitSliceIndexRoaringBitmap.VERSION_1.
  static constexpr char kSlicesVersion{1};

  // Value of the row of a null. Values do not have it, as Paimon Java fails to
  // negate it.
  static constexpr int64_t kNullValue{std::numeric_limits<int64_t>::min()};

  // Adds the value that 'toValue' makes of the value of each of 'rows'.
  template <typename T, typename ToValue>
  void addValues(
      const DecodedVector& values,
      std::span<const vector_size_t> rows,
      const ToValue& toValue) {
    auto* rowValues = values_->asMutable<int64_t>();
    for (const auto row : rows) {
      if (row == kNullRow || values.isNullAt(row)) {
        rowValues[numRows_++] = kNullValue;
        continue;
      }
      const auto value = toValue(values.valueAt<T>(row));
      // StatsCollectList takes the magnitude of the smallest long, which
      // Math.abs leaves negative, as the smallest magnitude, and the appender
      // of the negative values rejects it.
      VELOX_USER_CHECK_NE(
          value,
          kNullValue,
          "Paimon bsi index must not have the smallest BIGINT value: {}",
          name_);
      rowValues[numRows_++] = value;
      if (value < 0) {
        maxNegative_ = std::max(maxNegative_, -value);
      } else {
        maxPositive_ = std::max(maxPositive_, value);
      }
    }
  }

  // Appends whether a value has the sign 'negative', and if one has,
  // BitSliceIndexRoaringBitmap.Appender.serialize of the magnitudes of those
  // values: version 1, the smallest magnitude 0 and the largest magnitude as
  // longs, the bitmap of the rows of the values, the number of bits of the
  // largest magnitude, then the bitmap of the rows of each bit, lowest first.
  //
  // TODO: Write the index into a buffer preallocated for its size, as Nimble's
  // writers do, to avoid reallocating 'bytes' as it grows, and allocate the
  // vectors of rows from the memory pool as Velox buffers, so that the pool
  // tracks their memory.
  void appendSlices(bool negative, std::string& bytes) const {
    const auto* rowValues =
        values_ == nullptr ? nullptr : values_->as<int64_t>();
    std::vector<uint32_t> rows;
    rows.reserve(numRows_);
    for (uint32_t row = 0; row < numRows_; ++row) {
      if (rowValues[row] != kNullValue && (rowValues[row] < 0) == negative) {
        rows.push_back(row);
      }
    }
    bytes.push_back(rows.empty() ? 0 : 1);
    if (rows.empty()) {
      return;
    }
    const auto maxMagnitude = negative ? maxNegative_ : maxPositive_;
    bytes.push_back(kSlicesVersion);
    PaimonJava::appendBigEndian(int64_t{0}, bytes);
    PaimonJava::appendBigEndian(maxMagnitude, bytes);
    bytes += PaimonRoaringBitmap::serialize32(rows);
    const auto numSlices = static_cast<int32_t>(
        std::bit_width(static_cast<uint64_t>(maxMagnitude)));
    PaimonJava::appendBigEndian(numSlices, bytes);
    std::vector<uint32_t> sliceRows;
    sliceRows.reserve(rows.size());
    for (int32_t bit = 0; bit < numSlices; ++bit) {
      sliceRows.clear();
      for (const auto row : rows) {
        const auto magnitude =
            static_cast<uint64_t>(negative ? -rowValues[row] : rowValues[row]);
        if (((magnitude >> bit) & 1) != 0) {
          sliceRows.push_back(row);
        }
      }
      bytes += PaimonRoaringBitmap::serialize32(sliceRows);
    }
  }

  const TypeKind kind_;
  const int32_t timestampPrecision_;
  const std::string name_;
  memory::MemoryPool* const pool_;

  // Value of each row as a long, or kNullValue.
  BufferPtr values_;
  uint32_t numRows_{0};

  // The largest value that is not negative, and the largest magnitude of a
  // negative value.
  int64_t maxPositive_{0};
  int64_t maxNegative_{0};
};

class PaimonFileIndexWriter::RangeBitmapIndex : public ColumnIndex {
 public:
  // Range bitmap index 'index' of values of 'type', of Paimon precision
  // 'timestampPrecision' for a TIMESTAMP.
  RangeBitmapIndex(
      const FileIndex& index,
      const Type& type,
      int32_t timestampPrecision,
      memory::MemoryPool* pool)
      : chunkSize_(index.rangeBitmapChunkSize),
        keys_(type, timestampPrecision, pool) {
    VELOX_CHECK_GE(chunkSize_, 0);
  }

  void add(const DecodedVector& values, std::span<const vector_size_t> rows)
      override {
    keys_.add(values, rows);
  }

  // RangeBitmap.Appender.serialize. Numbers are big endian, with their sizes in
  // bytes below:
  //
  //   +----------------------------------------------------------+
  //   | size of the header (4)                                   |
  //   | version 1 (1) | number of rows (4)                       |  header
  //   | number of values (4)                                     |
  //   | smallest value | largest value, unless there are none    |
  //   | size of the dictionary (4)                               |
  //   +----------------------------------------------------------+
  //   | dictionary of the values in the order of Java's          |
  //   |   comparator: serializeDictionary()                      |
  //   +----------------------------------------------------------+
  //   | bit-sliced index of the position in the dictionary of    |
  //   |   the value of each row: serializeCodes()                |
  //   +----------------------------------------------------------+
  std::string serialize() override {
    // TODO: Allocate the vectors here and in serializeCodes(), which hold a
    // value for each key or row, from the memory pool as Velox buffers, so
    // that the pool tracks their memory.
    const auto numKeys = keys_.numKeys();
    std::vector<uint32_t> sorted(numKeys);
    std::iota(sorted.begin(), sorted.end(), 0);
    std::sort(sorted.begin(), sorted.end(), [&](uint32_t left, uint32_t right) {
      return keys_.compareKeys(left, right) < 0;
    });
    // The position of each key in 'sorted'.
    std::vector<uint32_t> codes(numKeys);
    for (uint32_t code = 0; code < numKeys; ++code) {
      codes[sorted[code]] = code;
    }
    const auto dictionary = serializeDictionary(sorted);
    std::string header;
    header.push_back(kVersion);
    PaimonJava::appendBigEndian(static_cast<int32_t>(keys_.numRows()), header);
    PaimonJava::appendBigEndian(static_cast<int32_t>(numKeys), header);
    if (numKeys > 0) {
      keys_.appendKey(sorted.front(), header);
      keys_.appendKey(sorted.back(), header);
    }
    PaimonJava::appendBigEndian(
        static_cast<int32_t>(dictionary.size()), header);
    std::string bytes;
    PaimonJava::appendBigEndian(static_cast<int32_t>(header.size()), bytes);
    bytes += header;
    bytes += dictionary;
    bytes += serializeCodes(codes);
    return bytes;
  }

 private:
  // Version of the index, RangeBitmap.CURRENT_VERSION.
  static constexpr char kVersion{1};

  // Version of the dictionary, ChunkedDictionary.CURRENT_VERSION.
  static constexpr char kDictionaryVersion{1};

  // Version of a chunk of the dictionary, the CURRENT_VERSION of
  // FixedLengthChunk and VariableLengthChunk.
  static constexpr char kChunkVersion{1};

  // Version of the bit-sliced index of the codes of the rows,
  // BitSliceIndexBitmap.CURRENT_VERSION.
  static constexpr char kCodesVersion{1};

  // A chunk of the dictionary: FixedLengthChunk, or VariableLengthChunk of
  // strings, which has the offset of each value after the first.
  struct Chunk {
    // Position of the first value of the chunk in the dictionary.
    uint32_t firstCode{0};
    // Number of the values after the first, and their offsets and bytes.
    int32_t numValues{0};
    std::string offsets{};
    std::string values{};
  };

  // Adds the value of 'key' to 'chunk' unless its values after the first would
  // take more than 'chunkSize_' bytes, as tryAdd of FixedLengthChunk and
  // VariableLengthChunk does. Returns whether it added the value.
  // VariableLengthChunk also limits the offsets of the values to 'chunkSize_'
  // bytes, which the limit of the values implies: each value takes at least
  // the 4 bytes of its offset.
  bool tryAdd(uint32_t key, Chunk& chunk) const {
    if (keys_.keySize(key) >
        int64_t{chunkSize_} - static_cast<int64_t>(chunk.values.size())) {
      return false;
    }
    if (keys_.keyKind() == TypeKind::VARCHAR) {
      PaimonJava::appendBigEndian(
          static_cast<int32_t>(chunk.values.size()), chunk.offsets);
    }
    keys_.appendKey(key, chunk.values);
    ++chunk.numValues;
    return true;
  }

  // ChunkedDictionary.Appender.serialize of the keys 'sorted'. Numbers are big
  // endian, with their sizes in bytes below:
  //
  //   +----------------------------------------------------------+
  //   | size of the header (4)                                   |
  //   | version 1 (1) | number of chunks (4)                     |  header
  //   | size of the chunk offsets (4) | size of the chunks (4)   |
  //   +----------------------------------------------------------+
  //   | offset of each chunk in the chunks (4)                   |
  //   +----------------------------------------------------------+
  //   | chunks: the head of each chunk, below                    |
  //   +----------------------------------------------------------+
  //   | the values after the first of each chunk, below          |
  //   +----------------------------------------------------------+
  //
  // A chunk of strings, VariableLengthChunk, finds its values after the first
  // by their offsets, as strings differ in size:
  //
  //   +----------------------------------------------------------+
  //   | version 1 (1) | first value | position of the value (4)  |  head
  //   | offset of its values after the first in the values (4)   |
  //   | number of its values after the first (4)                 |
  //   | size of their offsets (4) | size of the values (4)       |
  //   +----------------------------------------------------------+
  //   | offset of each value in the values (4) | the values      |  values
  //   +----------------------------------------------------------+
  //
  // A chunk of other values, FixedLengthChunk, holds values of one size, so it
  // finds its value i after the first at i times the size of a value:
  //
  //   +----------------------------------------------------------+
  //   | version 1 (1) | first value | position of the value (4)  |  head
  //   | offset of its values after the first in the values (4)   |
  //   | number of its values after the first (4)                 |
  //   | size of the values (4) | size of a value (4)             |
  //   +----------------------------------------------------------+
  //   | the values                                               |  values
  //   +----------------------------------------------------------+
  std::string serializeDictionary(const std::vector<uint32_t>& sorted) const {
    int32_t numChunks{0};
    std::string offsets;
    std::string chunks;
    std::string values;
    Chunk chunk;
    // Appends the head of 'chunk' to 'chunks', and its values after the first
    // to 'values'.
    const auto appendChunk = [&]() {
      const auto firstKey = sorted[chunk.firstCode];
      PaimonJava::appendBigEndian(static_cast<int32_t>(chunks.size()), offsets);
      chunks.push_back(kChunkVersion);
      keys_.appendKey(firstKey, chunks);
      PaimonJava::appendBigEndian(
          static_cast<int32_t>(chunk.firstCode), chunks);
      PaimonJava::appendBigEndian(static_cast<int32_t>(values.size()), chunks);
      PaimonJava::appendBigEndian(chunk.numValues, chunks);
      if (keys_.keyKind() == TypeKind::VARCHAR) {
        PaimonJava::appendBigEndian(
            static_cast<int32_t>(chunk.offsets.size()), chunks);
        PaimonJava::appendBigEndian(
            static_cast<int32_t>(chunk.values.size()), chunks);
      } else {
        PaimonJava::appendBigEndian(
            static_cast<int32_t>(chunk.values.size()), chunks);
        PaimonJava::appendBigEndian(keys_.keySize(firstKey), chunks);
      }
      values += chunk.offsets;
      values += chunk.values;
      ++numChunks;
    };
    // As ChunkedDictionary.Appender.append does: a chunk keeps its first value
    // in its head and the values after it in 'values'. The first value, of
    // code 0, starts the first chunk. Each later value, of a code above 0,
    // goes after the values of the open chunk if they still fit 'chunkSize_'
    // bytes, or else closes that chunk and starts the next one. A chunk size
    // of 0 makes each value start its own chunk.
    for (uint32_t code = 0; code < sorted.size(); ++code) {
      if (code > 0) {
        if (tryAdd(sorted[code], chunk)) {
          continue;
        }
        appendChunk();
      }
      chunk = {.firstCode = code, .numValues = 0, .offsets = {}, .values = {}};
    }
    if (!sorted.empty()) {
      appendChunk();
    }
    // The version, the number of chunks, and the sizes of the chunk offsets
    // and of the chunks.
    constexpr int32_t kHeaderSize{1 + 4 + 4 + 4};
    std::string bytes;
    PaimonJava::appendBigEndian(kHeaderSize, bytes);
    bytes.push_back(kDictionaryVersion);
    PaimonJava::appendBigEndian(numChunks, bytes);
    PaimonJava::appendBigEndian(static_cast<int32_t>(offsets.size()), bytes);
    PaimonJava::appendBigEndian(static_cast<int32_t>(chunks.size()), bytes);
    bytes += offsets;
    bytes += chunks;
    bytes += values;
    return bytes;
  }

  // BitSliceIndexBitmap.Appender.serialize of the code of each row: the
  // position in the dictionary of the value of the row, 'codes' of its key.
  // Numbers are big endian, with their sizes in bytes below:
  //
  //   +----------------------------------------------------------+
  //   | size of the header (4)                                   |
  //   | version 1 (1) | number of slices (1)                     |  header
  //   | size of the bitmap of the rows of values (4)             |
  //   | size of the slice starts and sizes (4)                   |
  //   | start (4) and size (4) of each slice in the slices       |
  //   +----------------------------------------------------------+
  //   | bitmap of the rows of values, the non-null rows          |
  //   +----------------------------------------------------------+
  //   | slices: the bitmap of the rows of each bit of the codes, |
  //   |   lowest first                                           |
  //   +----------------------------------------------------------+
  //
  // Java makes a slice of each bit of the largest code as a long, and at least
  // one, so 64 when there are no values.
  std::string serializeCodes(const std::vector<uint32_t>& codes) const {
    const auto maxCode = static_cast<int64_t>(codes.size()) - 1;
    const auto numSlices = std::max<int32_t>(
        static_cast<int32_t>(std::bit_width(static_cast<uint64_t>(maxCode))),
        1);
    std::vector<uint32_t> rows;
    rows.reserve(keys_.numRows());
    for (uint32_t row = 0; row < keys_.numRows(); ++row) {
      if (keys_.keyOf(row) != RowKeys::kNullKey) {
        rows.push_back(row);
      }
    }
    std::string indexes;
    std::string slices;
    std::vector<uint32_t> sliceRows;
    sliceRows.reserve(rows.size());
    for (int32_t bit = 0; bit < numSlices; ++bit) {
      sliceRows.clear();
      for (const auto row : rows) {
        if (((uint64_t{codes[keys_.keyOf(row)]} >> bit) & 1) != 0) {
          sliceRows.push_back(row);
        }
      }
      const auto slice = PaimonRoaringBitmap::serialize32(sliceRows);
      PaimonJava::appendBigEndian(static_cast<int32_t>(slices.size()), indexes);
      PaimonJava::appendBigEndian(static_cast<int32_t>(slice.size()), indexes);
      slices += slice;
    }
    const auto valueRows = PaimonRoaringBitmap::serialize32(rows);
    // The version, the number of slices, the sizes of the bitmap of the rows
    // of values and of the slice starts and sizes, then those starts and sizes.
    const auto headerSize =
        static_cast<int32_t>(1 + 1 + 4 + 4 + indexes.size());
    std::string bytes;
    PaimonJava::appendBigEndian(headerSize, bytes);
    bytes.push_back(kCodesVersion);
    bytes.push_back(static_cast<char>(numSlices));
    PaimonJava::appendBigEndian(static_cast<int32_t>(valueRows.size()), bytes);
    PaimonJava::appendBigEndian(static_cast<int32_t>(indexes.size()), bytes);
    bytes += indexes;
    bytes += valueRows;
    bytes += slices;
    return bytes;
  }

  const int32_t chunkSize_;
  RowKeys keys_;
};

PaimonFileIndexWriter::PaimonFileIndexWriter(
    const PaimonInsertTableHandle& handle,
    memory::MemoryPool* pool) {
  VELOX_CHECK_NOT_NULL(pool);
  const auto& indexes = handle.writeOptions().fileIndexes;
  VELOX_CHECK(!indexes.empty(), "Paimon table must have file indexes");
  const auto& rowType = *handle.rowType();
  for (const auto& index : indexes) {
    const auto channel = rowType.getChildIdx(index.column);
    const auto* type = rowType.childAt(channel).get();
    auto name = index.column;
    // The handle rejects indexes of TIMESTAMP map values, so only indexes of
    // columns take a precision.
    int32_t timestampPrecision{0};
    if (index.mapKey.has_value()) {
      type = type->childAt(1).get();
      name = fmt::format("{}[{}]", index.column, *index.mapKey);
    } else if (type->kind() == TypeKind::TIMESTAMP) {
      timestampPrecision = handle.timestampPrecision(index.column);
    }
    IndexColumn indexColumn{
        .channel = channel,
        .mapKey = index.mapKey,
        .name = name,
        .type = "",
        .index = nullptr,
    };
    switch (index.kind) {
      case FileIndex::Kind::kBloomFilter:
        indexColumn.type = "bloom-filter";
        indexColumn.index = std::make_unique<BloomFilterIndex>(
            index, *type, timestampPrecision, pool);
        break;
      case FileIndex::Kind::kBitmap:
        indexColumn.type = "bitmap";
        indexColumn.index = std::make_unique<BitmapIndex>(
            index, *type, timestampPrecision, std::move(name), pool);
        break;
      case FileIndex::Kind::kBsi:
        indexColumn.type = "bsi";
        indexColumn.index = std::make_unique<BsiIndex>(
            *type, timestampPrecision, std::move(name), pool);
        break;
      case FileIndex::Kind::kRangeBitmap:
        indexColumn.type = "range-bitmap";
        indexColumn.index = std::make_unique<RangeBitmapIndex>(
            index, *type, timestampPrecision, pool);
        break;
    }
    indexColumns_.emplace_back(std::move(indexColumn));
  }
}

PaimonFileIndexWriter::~PaimonFileIndexWriter() = default;

void PaimonFileIndexWriter::add(const RowVector& rows) {
  const auto numRows = rows.size();
  if (rowNumbers_.size() < static_cast<size_t>(numRows)) {
    const auto oldSize = static_cast<vector_size_t>(rowNumbers_.size());
    rowNumbers_.resize(numRows);
    std::iota(rowNumbers_.begin() + oldSize, rowNumbers_.end(), oldSize);
  }
  for (auto& indexColumn : indexColumns_) {
    decoded_.decode(*rows.childAt(indexColumn.channel));
    if (!indexColumn.mapKey.has_value()) {
      indexColumn.index->add(
          decoded_,
          std::span<const vector_size_t>(rowNumbers_.data(), numRows));
      continue;
    }
    // MapFileIndexMaintainer: the value of the key in each map, or a null for
    // a map without the key. A map that repeats the key gives its first value,
    // as subscripts read it, where Paimon Java adds a row for each value and
    // so shifts the rows after the map.
    const auto* map = decoded_.base()->asUnchecked<MapVector>();
    decodedKeys_.decode(*map->mapKeys());
    decodedValues_.decode(*map->mapValues());
    const std::string_view mapKey{*indexColumn.mapKey};
    valueRows_.clear();
    for (vector_size_t row = 0; row < numRows; ++row) {
      const auto numValueRows = valueRows_.size();
      if (!decoded_.isNullAt(row)) {
        const auto index = decoded_.index(row);
        const auto offset = map->offsetAt(index);
        const auto end = offset + map->sizeAt(index);
        for (auto element = offset; element < end; ++element) {
          if (decodedKeys_.isNullAt(element)) {
            continue;
          }
          // Paimon Java indexes only keys of maps with CHAR or VARCHAR keys,
          // and the handle rejects indexes of map keys of other types.
          const auto key = decodedKeys_.valueAt<StringView>(element);
          if (std::string_view(key.data(), key.size()) == mapKey) {
            valueRows_.push_back(element);
            break;
          }
        }
      }
      if (valueRows_.size() == numValueRows) {
        valueRows_.push_back(kNullRow);
      }
    }
    indexColumn.index->add(decodedValues_, valueRows_);
  }
}

std::string PaimonFileIndexWriter::serialize() {
  // Paimon Java's FileIndexFormat.Writer writes a head, then the body of the
  // indexes. Numbers are big endian, with their sizes in bytes below, and names
  // and types are in Java's writeUTF bytes: a 2-byte size, then modified UTF-8.
  //
  //   +-----------------------------------------------------+
  //   | magic (8) | version 1 (4) | head size (4)           |  head
  //   | number of columns (4)                               |
  //   | column name | number of indexes of the column (4)   |  each column
  //   |   index type | start (4) | size (4)                 |  each index
  //   | size of the redundant bytes, 0 (4)                  |
  //   +-----------------------------------------------------+
  //   | bytes of each index, in the order of the head       |  body
  //   +-----------------------------------------------------+
  //
  // The start of an index is its offset in the file.
  constexpr int64_t kMagic{1'493'475'289'347'502};
  // A column in the format, with its name in Java's writeUTF bytes.
  struct Column {
    std::string name{};
    // Type, in Java's writeUTF bytes, and bytes of each index of the column.
    std::vector<std::pair<std::string, std::string>> indexes{};
  };
  std::vector<Column> columns;
  // The magic, version, head size, number of columns and redundant size.
  int64_t headSize{8 + 4 + 4 + 4 + 4};
  for (const auto& indexColumn : indexColumns_) {
    auto name = PaimonJava::writeUtf(indexColumn.name);
    // A column can have indexes of several types, but only one of each, as
    // Paimon Java's FileIndexOptions keeps them. The indexes of a column are
    // next to each other, and go under one column of the format.
    if (columns.empty() || columns.back().name != name) {
      // The column name and its number of indexes.
      headSize += static_cast<int64_t>(name.size()) + 4;
      columns.push_back({.name = std::move(name), .indexes = {}});
    }
    auto& index = columns.back().indexes.emplace_back(
        PaimonJava::writeUtf(indexColumn.type), indexColumn.index->serialize());
    // The index type, start and size.
    headSize += static_cast<int64_t>(index.first.size()) + 8;
  }
  std::string bytes;
  PaimonJava::appendBigEndian(kMagic, bytes);
  PaimonJava::appendBigEndian(int32_t{1}, bytes);
  PaimonJava::appendBigEndian(static_cast<int32_t>(headSize), bytes);
  PaimonJava::appendBigEndian(static_cast<int32_t>(columns.size()), bytes);
  auto start = headSize;
  for (const auto& column : columns) {
    bytes += column.name;
    PaimonJava::appendBigEndian(
        static_cast<int32_t>(column.indexes.size()), bytes);
    for (const auto& [type, index] : column.indexes) {
      bytes += type;
      PaimonJava::appendBigEndian(static_cast<int32_t>(start), bytes);
      PaimonJava::appendBigEndian(static_cast<int32_t>(index.size()), bytes);
      start += static_cast<int64_t>(index.size());
    }
  }
  PaimonJava::appendBigEndian(int32_t{0}, bytes);
  for (const auto& column : columns) {
    for (const auto& [_, index] : column.indexes) {
      bytes += index;
    }
  }
  return bytes;
}

} // namespace facebook::velox::connector::paimon
