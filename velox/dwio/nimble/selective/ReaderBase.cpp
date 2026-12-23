/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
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

#include "velox/dwio/nimble/selective/ReaderBase.h"

#include <algorithm>
#include <charconv>
#include <cstring>
#include <optional>
#include <string_view>
#include <vector>

#include "velox/buffer/Buffer.h"
#include "velox/common/file/File.h"
#include "velox/dwio/common/DirectBufferedInput.h"
#include "velox/dwio/common/InputStream.h"
#include "velox/dwio/common/Reader.h"
#include "velox/dwio/nimble/common/SchemaSerialization.h"
#include "velox/dwio/nimble/common/SchemaUtils.h"
#include "velox/dwio/nimble/encodings/SharedDictionaryEncoding.h"
#include "velox/dwio/nimble/tablet/Constants.h"
#include "velox/functions/lib/string/StringImpl.h"

namespace facebook::nimble {

using namespace facebook::velox;

namespace {
const std::string kSchemaSectionString(kSchemaSection);

class SeekableStreamLoader final : public StreamLoader {
 public:
  SeekableStreamLoader(
      std::unique_ptr<dwio::common::SeekableInputStream> input,
      uint64_t size,
      memory::MemoryPool* pool)
      : input_{std::move(input)} {
    const void* data;
    int32_t length;
    const bool hasData = input_->Next(&data, &length);
    NIMBLE_CHECK(hasData, "Shared dictionary stream ended early.");
    NIMBLE_CHECK_GT(length, 0);
    const auto contiguousSize = static_cast<uint64_t>(length);
    NIMBLE_CHECK_LE(contiguousSize, size);
    if (contiguousSize == size) {
      stream_ = {static_cast<const char*>(data), size};
      return;
    }

    buffer_ = AlignedBuffer::allocateExact<char>(size, pool);
    std::memcpy(buffer_->asMutable<char>(), data, contiguousSize);
    uint64_t copied{contiguousSize};
    while (copied < size) {
      const bool hasMoreData = input_->Next(&data, &length);
      NIMBLE_CHECK(hasMoreData, "Shared dictionary stream ended early.");
      NIMBLE_CHECK_GT(length, 0);
      const auto chunkSize = static_cast<uint64_t>(length);
      NIMBLE_CHECK_LE(copied + chunkSize, size);
      std::memcpy(buffer_->asMutable<char>() + copied, data, chunkSize);
      copied += chunkSize;
    }
    stream_ = {buffer_->as<char>(), buffer_->size()};
  }

  const std::string_view getStream() const final {
    return stream_;
  }

 private:
  // Keeps a contiguous range returned by Next() alive.
  const std::unique_ptr<dwio::common::SeekableInputStream> input_;
  // Allocated only when the input spans multiple ranges.
  BufferPtr buffer_;
  std::string_view stream_;
};

std::shared_ptr<const facebook::nimble::Type> loadSchema(
    const TabletReader& tablet,
    memory::MemoryPool& pool) {
  auto section = tablet.loadOptionalSection(kSchemaSectionString);
  NIMBLE_CHECK(section.has_value());
  return SchemaDeserializer::deserialize(section->content().data(), &pool);
}

// Returns the field ID in the attribute 'key' of 'type', or std::nullopt if
// 'type' has no such attribute or its value is not an integer.
std::optional<int32_t> getFieldId(const Type& type, std::string_view key) {
  for (const auto& [attributeKey, value] : type.attributes()) {
    if (attributeKey != key) {
      continue;
    }
    int32_t fieldId{0};
    const auto* end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, fieldId);
    if (result.ec == std::errc{} && result.ptr == end) {
      return fieldId;
    }
  }
  return std::nullopt;
}

// Sets the field ID in the attribute 'key' of each node of 'nimbleType' into
// 'fieldIds' at the ID of the matching node of 'veloxType', the type that
// convertToVeloxType() returns for 'nimbleType'. The nodes match as in
// convertToVeloxType(): the values of a flat map match the values of its first
// key, and its keys match no node.
void collectFieldIds(
    const Type& nimbleType,
    const dwio::common::TypeWithId& veloxType,
    std::string_view key,
    std::vector<std::optional<int32_t>>& fieldIds) {
  fieldIds[veloxType.id()] = getFieldId(nimbleType, key);
  switch (nimbleType.kind()) {
    case Kind::Scalar:
    case Kind::TimestampMicroNano:
      return;
    case Kind::Row: {
      const auto& row = nimbleType.asRow();
      for (uint32_t i = 0; i < row.childrenCount(); ++i) {
        collectFieldIds(*row.childAt(i), *veloxType.childAt(i), key, fieldIds);
      }
      return;
    }
    case Kind::Array:
      collectFieldIds(
          *nimbleType.asArray().elements(),
          *veloxType.childAt(0),
          key,
          fieldIds);
      return;
    case Kind::ArrayWithOffsets:
      collectFieldIds(
          *nimbleType.asArrayWithOffsets().elements(),
          *veloxType.childAt(0),
          key,
          fieldIds);
      return;
    case Kind::SlidingWindowArray:
      collectFieldIds(
          *nimbleType.asSlidingWindowArray().elements(),
          *veloxType.childAt(0),
          key,
          fieldIds);
      return;
    case Kind::Map: {
      const auto& map = nimbleType.asMap();
      collectFieldIds(*map.keys(), *veloxType.childAt(0), key, fieldIds);
      collectFieldIds(*map.values(), *veloxType.childAt(1), key, fieldIds);
      return;
    }
    case Kind::MapWithOffsets: {
      const auto& map = nimbleType.asMapWithOffsets();
      collectFieldIds(*map.keys(), *veloxType.childAt(0), key, fieldIds);
      collectFieldIds(*map.values(), *veloxType.childAt(1), key, fieldIds);
      return;
    }
    case Kind::FlatMap:
      collectFieldIds(
          *nimbleType.asFlatMap().childAt(0),
          *veloxType.childAt(1),
          key,
          fieldIds);
      return;
    case Kind::HybridFlatMap:
      collectFieldIds(
          nimbleType.asHybridFlatMap().valueType(),
          *veloxType.childAt(1),
          key,
          fieldIds);
      return;
  }
  NIMBLE_UNREACHABLE("Unknown type kind {}.", nimbleType.kind());
}

// Renames the fields of 'fileSchema', the type that convertToVeloxType()
// returns for 'nimbleSchema', to the names of the fields of
// options.fileSchema() with their field IDs, which the file has in the
// attribute options.fieldIdAttributeKey(). Renames them by position, as the
// DWRF reader does, when no node of the file has a field ID, unless
// options.requireFieldIds(). 'fileName' names the file in the errors.
TypePtr renameColumnsByFieldId(
    const Type& nimbleSchema,
    const TypePtr& fileSchema,
    std::string_view fileName,
    const dwio::common::ReaderOptions& options) {
  const auto fileSchemaWithId = dwio::common::TypeWithId::create(fileSchema);
  std::vector<std::optional<int32_t>> fieldIds(fileSchemaWithId->maxId() + 1);
  collectFieldIds(
      nimbleSchema, *fileSchemaWithId, options.fieldIdAttributeKey(), fieldIds);
  if (!options.requireFieldIds() &&
      std::none_of(fieldIds.begin(), fieldIds.end(), [](const auto& fieldId) {
        return fieldId.has_value();
      })) {
    return dwio::common::Reader::updateColumnNames(
        fileSchema, options.fileSchema());
  }
  return dwio::common::Reader::renameColumnsByFieldId(
      *fileSchemaWithId,
      [&](uint32_t nodeId) { return fieldIds[nodeId]; },
      options.fileSchema(),
      options.fieldIds(),
      options.requireFieldIds(),
      fileName);
}

// Returns 'type' with the field names of every ROW in it in lowercase, as the
// DWRF reader reads file column names when ReaderOptions asks for it. Map keys
// are data, not names, so they keep their case.
TypePtr lowerCaseFieldNames(const TypePtr& type) {
  switch (type->kind()) {
    case TypeKind::ROW: {
      const auto& rowType = type->asRow();
      std::vector<std::string> names;
      std::vector<TypePtr> children;
      names.reserve(rowType.size());
      children.reserve(rowType.size());
      for (column_index_t i = 0; i < rowType.size(); ++i) {
        names.push_back(
            functions::stringImpl::utf8StrToLowerCopy(rowType.nameOf(i)));
        children.push_back(lowerCaseFieldNames(rowType.childAt(i)));
      }
      return ROW(std::move(names), std::move(children));
    }
    case TypeKind::ARRAY:
      return ARRAY(lowerCaseFieldNames(type->childAt(0)));
    case TypeKind::MAP:
      return MAP(
          lowerCaseFieldNames(type->childAt(0)),
          lowerCaseFieldNames(type->childAt(1)));
    default:
      return type;
  }
}

TypePtr getFileSchema(
    const Type& nimbleSchema,
    const TypePtr& convertedSchema,
    std::string_view fileName,
    const dwio::common::ReaderOptions& options) {
  // Lowercases before renaming by position or field ID, as the DWRF reader
  // does.
  const auto fileSchema = options.fileColumnNamesReadAsLowerCase()
      ? lowerCaseFieldNames(convertedSchema)
      : convertedSchema;
  if (options.columnMappingMode() == dwio::common::ColumnMappingMode::kName ||
      !options.fileSchema()) {
    return fileSchema;
  }
  if (options.columnMappingMode() ==
      dwio::common::ColumnMappingMode::kFieldId) {
    return renameColumnsByFieldId(nimbleSchema, fileSchema, fileName, options);
  }
  return dwio::common::Reader::updateColumnNames(
      fileSchema, options.fileSchema());
}

// Reads a small file fully in one storage round trip and returns a
// BufferedInput that serves footer and stripe reads from memory. Returns the
// original input unchanged when the file is empty, over the threshold,
// already preloaded, or an AsyncDataCache is present.
//
// A DirectBufferedInput with zero-copy IOBuf reads preloads itself and keeps
// the file's IOBufs. Other inputs are replaced by an owning in-memory ReadFile.
std::unique_ptr<velox::dwio::common::BufferedInput> maybePreloadInput(
    std::unique_ptr<velox::dwio::common::BufferedInput> input,
    const velox::dwio::common::ReaderOptions& options) {
  const auto readFile = input->getReadFile();
  const auto fileSize = readFile->size();
  if (fileSize == 0 || fileSize > options.filePreloadThreshold() ||
      options.cache() != nullptr || input->preloaded()) {
    return input;
  }
  if (auto* direct =
          dynamic_cast<velox::dwio::common::DirectBufferedInput*>(input.get());
      direct != nullptr && direct->zeroCopyIOBufReads()) {
    direct->preload();
    return input;
  }
  auto buffer = velox::AlignedBuffer::allocateExact<char>(
      fileSize, &options.memoryPool());
  const auto& inputContext = input->getInputStream()->fileIoContext();
  velox::dwio::common::ReadFileInputStream(
      readFile,
      velox::dwio::common::MetricsLog::voidLog(),
      options.dataIoStats().get(),
      velox::FileIoContext{
          .ioStats = inputContext.ioStats,
          .fileOpts = inputContext.fileOpts,
          .cancellationToken = inputContext.cancellationToken})
      .read(
          buffer->asMutable<char>(),
          fileSize,
          /*offset=*/0,
          velox::dwio::common::LogType::FILE);
  return std::make_unique<velox::dwio::common::BufferedInput>(
      std::make_shared<velox::InMemoryReadFile>(std::move(buffer)),
      velox::FileIoContext{.pool = &options.memoryPool()});
}

// Returns the file the tablet reads its metadata from: the preloaded bytes when
// 'input' kept them, else the input's file.
std::shared_ptr<ReadFile> tabletReadFile(
    const velox::dwio::common::BufferedInput& input) {
  if (const auto* direct =
          dynamic_cast<const velox::dwio::common::DirectBufferedInput*>(
              &input)) {
    if (auto preloaded = direct->preloadedReadFile()) {
      return preloaded;
    }
  }
  return input.getReadFile();
}
} // namespace

std::shared_ptr<ReaderBase> ReaderBase::create(
    std::unique_ptr<velox::dwio::common::BufferedInput> input,
    const velox::dwio::common::ReaderOptions& options) {
  // Preloading replaces the input with one in memory, which has another name.
  const std::string fileName{input->getName()};
  input = maybePreloadInput(std::move(input), options);

  auto tabletOptions = TabletReader::configureOptions(options);
  tabletOptions.fileIoContext = input->getInputStream()->fileIoContext();

  auto tablet = TabletReader::create(
      tabletReadFile(*input), &options.memoryPool(), tabletOptions);

  auto* pool = &options.memoryPool();
  const auto& randomSkip = options.randomSkip();
  const auto& scanSpec = options.scanSpec();
  const auto nimbleSchema = loadSchema(*tablet, *pool);
  auto fileSchema = asRowType(getFileSchema(
      *nimbleSchema, convertToVeloxType(*nimbleSchema), fileName, options));

  return std::shared_ptr<ReaderBase>(new ReaderBase(
      std::move(input),
      std::move(tablet),
      /*sharedTablet=*/false,
      randomSkip,
      scanSpec,
      nimbleSchema,
      std::move(fileSchema),
      options.nimbleLazyFileStats(),
      pool,
      options));
}

std::shared_ptr<ReaderBase> ReaderBase::create(
    std::unique_ptr<velox::dwio::common::BufferedInput> input,
    const std::shared_ptr<CachedTabletReader>& cachedTablet,
    const velox::dwio::common::ReaderOptions& options) {
  NIMBLE_CHECK_NOT_NULL(cachedTablet);
  auto* pool = &options.memoryPool();
  const auto& randomSkip = options.randomSkip();
  const auto& scanSpec = options.scanSpec();
  auto fileSchema = asRowType(getFileSchema(
      *cachedTablet->nimbleSchema(),
      cachedTablet->veloxSchema(),
      input->getName(),
      options));

  // Aliased onto the entry so this ReaderBase owns it, not just the tablet.
  // The entry owns the IoStatistics the tablet writes its metadata and index
  // reads into, and retiring it stops those totals being watched, so an entry
  // that retired while this reader was still going would lose the rest.
  auto tablet =
      std::shared_ptr<TabletReader>(cachedTablet, cachedTablet->tablet().get());

  return std::shared_ptr<ReaderBase>(new ReaderBase(
      std::move(input),
      std::move(tablet),
      /*sharedTablet=*/true,
      randomSkip,
      scanSpec,
      cachedTablet->nimbleSchema(),
      std::move(fileSchema),
      options.nimbleLazyFileStats(),
      pool,
      options));
}

ReaderBase::ReaderBase(
    std::unique_ptr<velox::dwio::common::BufferedInput> input,
    std::shared_ptr<TabletReader> tablet,
    bool sharedTablet,
    const std::shared_ptr<velox::random::RandomSkipTracker>& randomSkip,
    const std::shared_ptr<velox::common::ScanSpec>& scanSpec,
    std::shared_ptr<const Type> nimbleSchema,
    velox::RowTypePtr fileSchema,
    bool lazyFileStats,
    velox::memory::MemoryPool* pool,
    const velox::dwio::common::ReaderOptions& options)
    : input_{std::move(input)},
      tablet_{std::move(tablet)},
      pool_{pool},
      randomSkip_{randomSkip},
      scanSpec_{scanSpec},
      nimbleSchema_{std::move(nimbleSchema)},
      fileSchema_{std::move(fileSchema)},
      fileColumnStats_{[&]() -> std::vector<std::unique_ptr<ColumnStatistics>> {
        if (lazyFileStats) {
          return {};
        }
        auto statsSection = tablet_->loadOptionalSection(
            std::string(kVectorizedStatsSection), /*keepCache=*/sharedTablet);
        if (!statsSection.has_value()) {
          return {};
        }
        auto fileStats =
            VectorizedFileStats::deserialize(statsSection->content(), *pool_);
        if (!fileStats) {
          return {};
        }
        return fileStats->toColumnStatistics(fileSchema_, nimbleSchema_);
      }()},
      lazyStats_{[&]() -> std::unique_ptr<VectorizedFileStats> {
        if (!lazyFileStats) {
          return nullptr;
        }
        auto statsSection = tablet_->loadOptionalSection(
            std::string(kVectorizedStatsSection), /*keepCache=*/sharedTablet);
        if (!statsSection.has_value()) {
          return nullptr;
        }
        auto section =
            std::make_shared<const Section>(std::move(*statsSection));
        const auto payload = section->content();
        return VectorizedFileStats::deserialize(
            payload, std::move(section), fileSchema_, *pool_);
      }()},
      options_{options} {}

bool ReaderBase::hasFileColumnStatistics() const {
  return lazyStats_ != nullptr || !fileColumnStats_.empty();
}

const ColumnStatistics* ReaderBase::fileColumnStatistics(
    uint32_t nodeId) const {
  if (lazyStats_ != nullptr) {
    return lazyStats_->columnStatistics(nodeId);
  }
  return nodeId < fileColumnStats_.size() ? fileColumnStats_[nodeId].get()
                                          : nullptr;
}

std::optional<uint64_t> ReaderBase::fileColumnLogicalSize(
    uint32_t nodeId) const {
  if (lazyStats_ != nullptr) {
    return lazyStats_->logicalSize(nodeId);
  }
  const auto* stats = fileColumnStatistics(nodeId);
  if (stats == nullptr) {
    return std::nullopt;
  }
  return stats->getLogicalSize();
}

void LazyInput::load() {
  if (!loaded_) {
    input_->load(velox::dwio::common::LogType::STREAM_BUNDLE);
    loaded_ = true;
  }
}

LazyInput* StripeStreams::createLazyInput() {
  NIMBLE_CHECK_NULL(lazyInput_);
  lazyInput_ = std::make_unique<LazyInput>(readerBase_->input().clone());
  return lazyInput_.get();
}

std::optional<common::Region> StripeStreams::streamRegion(
    uint32_t streamId) const {
  NIMBLE_CHECK(stripeIdentifier_.has_value());
  const auto& tablet = readerBase_->tablet();
  const TabletReader::StreamMetadata location =
      tablet.streamLocation(*stripeIdentifier_, streamId);
  if (location.size == 0) {
    return std::nullopt;
  }
  common::Region region;
  region.offset = tablet.stripeOffset(stripe_) + location.offset;
  region.length = location.size;
  return region;
}

std::unique_ptr<dwio::common::SeekableInputStream> StripeStreams::enqueue(
    uint32_t streamId,
    bool lazyColumnIo) {
  const auto region = streamRegion(streamId);
  if (!region.has_value()) {
    return nullptr;
  }
  dwio::common::StreamIdentifier streamIdentifier(
      static_cast<int32_t>(streamId));
  auto& input =
      lazyColumnIo ? *lazyInput_->bufferedInput() : readerBase_->input();
  auto valueInput = input.enqueue(*region, &streamIdentifier);

  const auto dictionaryStreamId =
      readerBase_->tablet().stripeDictionaryStreamId(streamId);
  if (!dictionaryStreamId.has_value()) {
    return valueInput;
  }
  const auto dictionaryStreamOffset = dictionaryStreamId.value();
  const auto dictionaryStreamRegion = streamRegion(dictionaryStreamOffset);
  // A value stream can use a stripe dictionary in some stripes and direct
  // encoding in others. Direct-encoded stripes omit the dictionary stream.
  if (!dictionaryStreamRegion.has_value()) {
    return valueInput;
  }
  // Each projected value stream is enqueued once and owns a distinct stripe
  // dictionary stream.
  NIMBLE_DCHECK(
      !dictionaryInputs_.contains(streamId),
      "Stripe dictionary stream is already enqueued.");
  dwio::common::StreamIdentifier dictionaryStreamIdentifier{
      static_cast<int32_t>(dictionaryStreamOffset)};
  dictionaryInputs_.emplace(
      streamId,
      DictionaryInput{
          input.enqueue(*dictionaryStreamRegion, &dictionaryStreamIdentifier),
          dictionaryStreamRegion->length});
  return valueInput;
}

DictionaryAlphabetLoader StripeStreams::dictionaryAlphabetLoader(
    uint32_t valueStreamId) {
  NIMBLE_CHECK(stripeIdentifier_.has_value());
  auto inputIt = dictionaryInputs_.find(valueStreamId);
  if (inputIt != dictionaryInputs_.end()) {
    auto dictionaryInput = std::move(inputIt->second);
    dictionaryInputs_.erase(inputIt);
    return [_dictionaryInput = std::move(dictionaryInput),
            readerBase = readerBase_]() mutable {
      std::shared_ptr<const StreamLoader> dictionaryStreamOwner =
          std::make_shared<SeekableStreamLoader>(
              std::move(_dictionaryInput.input),
              _dictionaryInput.size,
              readerBase->pool());
      return SharedDictionaryAlphabet::create(
          dictionaryStreamOwner->getStream(),
          dictionaryStreamOwner,
          readerBase->pool());
    };
  }
  auto dictionaryAlphabet =
      readerBase_->tablet().resolveDictionaryAlphabet(valueStreamId);
  if (dictionaryAlphabet == nullptr) {
    return nullptr;
  }
  return [_dictionaryAlphabet = std::move(dictionaryAlphabet)] {
    return _dictionaryAlphabet;
  };
}

std::vector<std::optional<StreamLocation>> StripeStreams::locateStreams(
    std::span<const uint32_t> streamIds) const {
  NIMBLE_CHECK(stripeIdentifier_.has_value());

  const auto& tablet = readerBase_->tablet();
  // File offset where this stripe's data begins.
  const auto stripeOffset = tablet.stripeOffset(stripe_);

  std::vector<TabletReader::StreamMetadata> locations(streamIds.size());
  tablet.streamLocations(*stripeIdentifier_, streamIds, locations);
  std::vector<std::optional<StreamLocation>> fileLocations(streamIds.size());
  for (size_t i = 0; i < streamIds.size(); ++i) {
    // @lint-ignore CLANGTIDY facebook-hte-LocalUncheckedArrayBounds
    const TabletReader::StreamMetadata& location = locations[i];
    if (location.size == 0) {
      continue;
    }
    fileLocations[i] = StreamLocation{
        streamIds[i],
        common::Region{stripeOffset + location.offset, location.size}};
  }
  return fileLocations;
}

std::shared_ptr<index::StreamIndex> StripeStreams::streamIndex(
    uint32_t streamId) const {
  NIMBLE_CHECK(stripeIdentifier_.has_value());

  const auto& chunkStats = stripeIdentifier_->chunkStats();
  if (chunkStats == nullptr) {
    return nullptr;
  }
  // A stream absent from this stripe group (e.g. added by later schema
  // evolution or a flat-map feature not present in this group) has no chunk
  // index. Gate on streamCount, so an out-of-range stream id does not reach
  // streamSize(), which check-fails on it.
  if (streamId >= readerBase_->tablet().streamCount(*stripeIdentifier_)) {
    return nullptr;
  }
  const uint32_t streamSize =
      readerBase_->tablet().streamSize(*stripeIdentifier_, streamId);
  return chunkStats->createStreamIndex(stripe_, streamId, streamSize);
}

} // namespace facebook::nimble
