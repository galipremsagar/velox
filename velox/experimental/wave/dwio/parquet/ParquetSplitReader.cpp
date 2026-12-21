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

#include "velox/experimental/wave/dwio/parquet/ParquetSplitReader.h"

#include <atomic>

#include "velox/common/Casts.h"
#include "velox/connectors/common/BufferedInputBuilder.h"
#include "velox/connectors/common/FileSplitReader.h"
#include "velox/connectors/hive/HiveConnectorSplit.h"
#include "velox/dwio/common/ScanSpec.h"
#include "velox/dwio/parquet/thrift/ParquetThrift.h"
#include "velox/experimental/wave/dwio/StructColumnReader.h"
#include "velox/experimental/wave/dwio/parquet/ParquetFormatReader.h"
#include "velox/experimental/wave/dwio/parquet/ParquetPageStream.h"

namespace facebook::velox::wave {

using common::Subfield;
namespace thrift = parquet::thrift;

namespace {

std::atomic<int64_t> numDeviceChunksRead{0};
std::atomic<int64_t> numRowGroupsPruned{0};

std::atomic<int64_t> numRowsSkipped{0};

std::atomic<int64_t> numRowGroupsReadDirect{0};

// A top level leaf with a filter.
struct LeafFilter {
  const common::Filter* filter;
  const parquet::ParquetTypeWithId* type;
};

// True if 'filter' on a column of 'type' passes NaN. Parquet statistics leave
// out NaN, so they cannot show that no row passes such a filter.
// common::testFilter() does not know this.
bool passesUncountedNan(const common::Filter& filter, const Type& type) {
  if (type.isDouble()) {
    return filter.testDouble(std::numeric_limits<double>::quiet_NaN());
  }
  if (type.isReal()) {
    return filter.testFloat(std::numeric_limits<float>::quiet_NaN());
  }
  return false;
}

// Adds the leaves of struct 'type' with filters of 'spec' to 'filters'. The
// leaves below a struct, array or map are not added.
void addLeafFilters(
    const common::ScanSpec& spec,
    const parquet::ParquetTypeWithId& type,
    std::vector<LeafFilter>& filters) {
  const auto& rowType = type.type()->asRow();
  for (const auto& child : spec.children()) {
    if (child->isConstant()) {
      continue;
    }
    const auto index = rowType.getChildIdxIfExists(child->fieldName());
    if (!index.has_value()) {
      continue;
    }
    const auto& childType =
        static_cast<const parquet::ParquetTypeWithId&>(*type.childAt(*index));
    if (child->filter() != nullptr && childType.size() == 0 &&
        !passesUncountedNan(*child->filter(), *childType.type())) {
      filters.push_back({child->filter(), &childType});
    }
  }
}

// Returns false if 'stats' of 'numRows' rows of the leaf of 'leafFilter'
// show that no row passes its filter.
bool mayPass(
    const LeafFilter& leafFilter,
    const thrift::Statistics& stats,
    int64_t numRows) {
  const auto& type = *leafFilter.type;
  const auto columnStats = parquet::buildColumnStatisticsFromThrift(
      stats,
      *type.type(),
      numRows,
      *type.parquetType_,
      type.convertedType_,
      type.logicalType_);
  return common::testFilter(
      leafFilter.filter, columnStats.get(), numRows, type.type());
}

// Returns false if the statistics of 'rowGroup' show that no row passes
// 'filters'.
bool rowGroupMatches(
    const std::vector<LeafFilter>& filters,
    const parquet::RowGroupMetaDataPtr& rowGroup) {
  for (const auto& leafFilter : filters) {
    auto chunk =
        rowGroup.columnChunk(static_cast<int32_t>(leafFilter.type->column()));
    if (!chunk.hasStatistics()) {
      continue;
    }
    const auto stats = chunk.getColumnStatistics(
        leafFilter.type->type(),
        rowGroup.numRows(),
        leafFilter.type->convertedType_,
        leafFilter.type->logicalType_);
    if (!common::testFilter(
            leafFilter.filter,
            stats.get(),
            rowGroup.numRows(),
            leafFilter.type->type())) {
      return false;
    }
  }
  return true;
}

// Reads the thrift struct of 'range' of 'file' into 'result'.
template <typename T>
void readIndex(
    ReadFile& file,
    const std::pair<int64_t, int32_t>& range,
    T& result) {
  const auto [offset, length] = range;
  const auto fileSize = file.size();
  VELOX_USER_CHECK_GE(offset, 0, "Invalid Parquet page index offset");
  VELOX_USER_CHECK_GT(length, 0, "Invalid Parquet page index length");
  const auto fileOffset = static_cast<uint64_t>(offset);
  VELOX_USER_CHECK_LE(
      fileOffset, fileSize, "Invalid Parquet page index offset");
  VELOX_USER_CHECK_LE(
      static_cast<uint64_t>(length),
      fileSize - fileOffset,
      "Truncated Parquet page index");
  std::string bytes(length, '\0');
  file.pread(fileOffset, length, bytes.data());
  thrift::deserialize(&result, bytes);
}

using RowRanges = std::vector<std::pair<int32_t, int32_t>>;

// Returns the rows that are in both 'left' and 'right'.
RowRanges intersect(const RowRanges& left, const RowRanges& right) {
  RowRanges result;
  size_t i = 0;
  size_t j = 0;
  while (i < left.size() && j < right.size()) {
    const auto begin = std::max(left[i].first, right[j].first);
    const auto end = std::min(left[i].second, right[j].second);
    if (begin < end) {
      result.emplace_back(begin, end);
    }
    if (left[i].second < right[j].second) {
      ++i;
    } else {
      ++j;
    }
  }
  return result;
}

// Returns the rows of 'rowGroup' in the pages of which the column index shows
// that rows may pass 'filters'. All rows if no filter has a page index.
RowRanges selectRows(
    const std::vector<LeafFilter>& filters,
    const parquet::RowGroupMetaDataPtr& rowGroup,
    ReadFile& file) {
  const auto numRows = static_cast<int32_t>(rowGroup.numRows());
  RowRanges selected = {{0, numRows}};
  for (const auto& leafFilter : filters) {
    const auto chunk =
        rowGroup.columnChunk(static_cast<int32_t>(leafFilter.type->column()));
    const auto columnIndexRange = chunk.columnIndexRange();
    const auto offsetIndexRange = chunk.offsetIndexRange();
    if (!columnIndexRange.has_value() || !offsetIndexRange.has_value()) {
      continue;
    }
    thrift::ColumnIndex columnIndex;
    thrift::OffsetIndex offsetIndex;
    readIndex(file, *columnIndexRange, columnIndex);
    readIndex(file, *offsetIndexRange, offsetIndex);
    const auto& pages = *offsetIndex.page_locations();
    const auto& nullPages = *columnIndex.null_pages();
    VELOX_USER_CHECK_EQ(
        nullPages.size(),
        pages.size(),
        "Bad Parquet page index: the column index must have a null flag per page");
    VELOX_USER_CHECK_EQ(
        columnIndex.min_values()->size(),
        pages.size(),
        "Bad Parquet page index: the column index must have a min value per page");
    VELOX_USER_CHECK_EQ(
        columnIndex.max_values()->size(),
        pages.size(),
        "Bad Parquet page index: the column index must have a max value per page");
    if (columnIndex.null_counts().has_value()) {
      VELOX_USER_CHECK_EQ(
          columnIndex.null_counts()->size(),
          pages.size(),
          "Bad Parquet page index: the column index must have a null count per page");
    }
    RowRanges passing;
    for (auto i = 0; i < pages.size(); ++i) {
      const auto begin = static_cast<int32_t>(*pages[i].first_row_index());
      const auto end = i + 1 < pages.size()
          ? static_cast<int32_t>(*pages[i + 1].first_row_index())
          : numRows;
      VELOX_USER_CHECK_GE(
          begin, 0, "Bad Parquet page index: negative first row of a page");
      VELOX_USER_CHECK_LE(
          begin,
          end,
          "Bad Parquet page index: the first rows of pages must not decrease");
      VELOX_USER_CHECK_LE(
          end,
          numRows,
          "Bad Parquet page index: a page starts after the row group");
      bool pass;
      if (nullPages[i]) {
        pass = leafFilter.filter->testNull();
      } else {
        thrift::Statistics stats;
        stats.min_value() = (*columnIndex.min_values())[i];
        stats.max_value() = (*columnIndex.max_values())[i];
        if (columnIndex.null_counts().has_value()) {
          stats.null_count() = (*columnIndex.null_counts())[i];
        }
        pass = mayPass(leafFilter, stats, end - begin);
      }
      if (!pass) {
        continue;
      }
      if (!passing.empty() && passing.back().second == begin) {
        passing.back().second = end;
      } else {
        passing.emplace_back(begin, end);
      }
    }
    selected = intersect(selected, passing);
  }
  return selected;
}

// Offset of the first page of 'chunk' in the file.
int64_t chunkStart(const parquet::ColumnChunkMetaDataPtr& chunk) {
  if (chunk.hasDictionaryPageOffset() && chunk.dictionaryPageOffset() > 0) {
    return std::min(chunk.dictionaryPageOffset(), chunk.dataPageOffset());
  }
  return chunk.dataPageOffset();
}

} // namespace

ParquetSplitReader::ParquetSplitReader(
    const std::shared_ptr<connector::ConnectorSplit>& split,
    const SplitReaderParams& params,
    const DefinesMap* defines)
    : StagedStripeSplitReader(params, defines) {
  auto hiveSplit =
      std::dynamic_pointer_cast<connector::hive::HiveConnectorSplit>(split);
  VELOX_CHECK_NOT_NULL(hiveSplit);
  const auto* queryCtx = params_.connectorQueryCtx;
  fileHandle_ = params_.fileHandleFactory->generate(
      FileHandleKey{
          .filename = hiveSplit->readPath(),
          .tokenProvider = queryCtx->fsTokenProvider()},
      hiveSplit->properties.has_value() ? &*hiveSplit->properties : nullptr,
      params_.ioStats.get());
  // The same options and BufferedInput as a CPU reader of the split, e.g. a
  // CachedBufferedInput if there is a cache.
  dwio::common::ReaderOptions readerOptions(
      queryCtx->memoryPool(), params_.scanSpec);
  connector::FileSplitReader::configureReaderOptions(
      params_.hiveConfig,
      queryCtx,
      hiveSplit,
      params_.hiveTableHandle->dataColumns(),
      params_.hiveTableHandle->tableParameters(),
      hiveSplit->serdeParameters,
      readerOptions);
  readerOptions.setFileFormat(dwio::common::FileFormat::PARQUET);
  readerOptions.setDataIoStats(params_.ioStatistics);
  if (auto* cache = queryCtx->cache()) {
    readerOptions.setFileHandle(fileHandle_.get());
    readerOptions.setCache(cache);
  }
  auto input = connector::BufferedInputBuilder::getInstance()->create(
      *fileHandle_,
      readerOptions,
      queryCtx,
      params_.ioStatistics,
      params_.ioStats,
      params_.executor);
  input_ = input->clone();
  reader_ =
      std::make_unique<parquet::ParquetReader>(std::move(input), readerOptions);
  schema_ = std::make_unique<ParquetSchema>(reader_->typeWithId());
  std::vector<LeafFilter> filters;
  addLeafFilters(
      *params_.scanSpec,
      *static_cast<const parquet::ParquetTypeWithId*>(
          reader_->typeWithId().get()),
      filters);
  const auto metadata = reader_->fileMetaData();
  const uint64_t splitEnd = hiveSplit->start + hiveSplit->length;
  for (auto i = 0; i < metadata.numRowGroups(); ++i) {
    const auto rowGroup = metadata.rowGroup(i);
    if (rowGroup.numRows() == 0 || rowGroup.numColumns() == 0) {
      continue;
    }
    const uint64_t offset = chunkStart(rowGroup.columnChunk(0));
    if (offset < hiveSplit->start || offset >= splitEnd) {
      continue;
    }
    if (!rowGroupMatches(filters, rowGroup)) {
      ++numRowGroupsPruned;
      continue;
    }
    auto rows = selectRows(filters, rowGroup, *fileHandle_->file);
    if (rows.empty()) {
      ++numRowGroupsPruned;
      continue;
    }
    int32_t numSelected = 0;
    for (const auto& [begin, end] : rows) {
      numSelected += end - begin;
    }
    numRowsSkipped += rowGroup.numRows() - numSelected;
    rowGroups_.push_back(i);
    rowRanges_.push_back(std::move(rows));
  }
  fileInfo_.file = fileHandle_->file.get();
  fileInfo_.fileId = &fileHandle_->uuid;
  fileInfo_.cache = queryCtx->cache();
}

ParquetSplitReader::~ParquetSplitReader() {
  // The read uses the schema and input of 'this'.
  waitForPrefetch();
}

const std::vector<uint32_t>& ParquetSplitReader::streamIds() {
  if (streamIdsInitialized_) {
    return streamIds_;
  }
  const auto children = params_.scanSpec->stableChildren();
  for (const auto& childSpec : *children) {
    const auto column = schema_->child(0, childSpec->fieldName());
    if (column < 0 || childSpec->isConstant()) {
      // The column is not in the file.
      continue;
    }
    schema_->addStreamIds(column, childSpec.get(), streamIds_);
  }
  streamIdsInitialized_ = true;
  return streamIds_;
}

const ParquetStreamPlan& ParquetSplitReader::plan() {
  if (!plan_.has_value()) {
    plan_ = schema_->plan(streamIds());
    for (const auto& leaf : plan_->leaves) {
      const auto& type = *schema_->columns()[leaf.column].type;
      if (!isDeviceLeaf(*schema_, leaf.column)) {
        VELOX_NYI(
            "Parquet column not supported in the Wave Parquet reader: {} {}",
            type.name_,
            type.type()->toString());
      }
    }
  }
  return *plan_;
}

namespace {

// A column chunk of a row group to read.
struct ChunkRead {
  ParquetStreamPlan::Leaf leaf;
  // The chunk in the BufferedInput, nullptr for a read from the file.
  std::unique_ptr<dwio::common::SeekableInputStream> input;
  uint64_t fileOffset;
  int64_t size;
  int64_t numEntries;
  common::CompressionKind codec;
};

// Reads all of 'input' into 'out'.
void readAll(
    dwio::common::SeekableInputStream& input,
    int64_t size,
    raw_vector<char>& out) {
  out.resize(size);
  int64_t copied = 0;
  const void* data;
  int32_t numBytes;
  while (copied < size && input.Next(&data, &numBytes)) {
    const auto toCopy = std::min<int64_t>(numBytes, size - copied);
    memcpy(out.data() + copied, data, toCopy);
    copied += toCopy;
  }
  VELOX_CHECK_EQ(copied, size, "Short read of Parquet column chunk");
}

// Bytes of a stream of 'size' bytes in the pinned buffer: the stream, then
// padding to a multiple of 8 bytes.
int64_t slotSize(int64_t size) {
  return static_cast<int64_t>(
      bits::roundUp(size + HostStripe::kStreamPadding, sizeof(int64_t)));
}

// Lays out 'reads' as the streams of 'plan' and returns them in a
// HostStripe, in one pinned buffer that goes to the device in one transfer.
// If 'file' is set, the column chunks, which are not compressed, are read from
// it to the pinned buffer and are the streams of the leaves. Otherwise the
// column chunks are read through their input streams and the streams are
// copied to the pinned buffer after they are made.
std::unique_ptr<HostStripe> makeRowGroupStripe(
    const ParquetSchema& schema,
    const ParquetStreamPlan& plan,
    std::vector<ChunkRead>& reads,
    int32_t numRows,
    const ReadFile* file,
    memory::MemoryPool& pool) {
  auto stripe = std::make_unique<HostStripe>();
  stripe->numRows = numRows;
  // Offset of the chunk of each leaf in the pinned buffer if read from 'file'.
  folly::F14FastMap<int32_t, int64_t> leafOffsets;
  int64_t leafBytes = 0;
  int64_t capacity = 0;
  char* data = nullptr;
  if (file != nullptr && !reads.empty()) {
    for (const auto& read : reads) {
      leafOffsets[read.leaf.column] = leafBytes;
      leafBytes += slotSize(read.size);
    }
    capacity = leafBytes;
    stripe->pinned = getTransferArena().allocate<char>(capacity);
    data = stripe->pinned->as<char>();
    std::vector<DirectRead> directReads;
    directReads.reserve(reads.size());
    for (const auto& read : reads) {
      directReads.push_back(
          {read.fileOffset,
           read.size,
           data + leafOffsets.at(read.leaf.column)});
    }
    readDirect(*file, directReads);
    ++numRowGroupsReadDirect;
    for (const auto& read : reads) {
      const auto offset = leafOffsets.at(read.leaf.column);
      memset(data + offset + read.size, 0, slotSize(read.size) - read.size);
    }
  }
  std::vector<raw_vector<char>> bytes(file != nullptr ? 0 : reads.size());
  folly::F14FastMap<int32_t, ParquetDeviceChunk> deviceChunks;
  for (auto i = 0; i < reads.size(); ++i) {
    auto& read = reads[i];
    std::string_view chunkBytes;
    if (file != nullptr) {
      chunkBytes =
          std::string_view(data + leafOffsets.at(read.leaf.column), read.size);
    } else {
      readAll(*read.input, read.size, bytes[i]);
      chunkBytes = std::string_view(bytes[i].data(), bytes[i].size());
    }
    deviceChunks[read.leaf.column] = makeDeviceChunk(
        schema.columns()[read.leaf.column],
        chunkBytes,
        read.numEntries,
        read.codec,
        pool);
    ++numDeviceChunksRead;
  }
  if (file == nullptr) {
    for (const auto id : plan.streamIds) {
      if (const auto size = deviceChunks.at(static_cast<int32_t>(id)).size();
          size > 0) {
        capacity += slotSize(size);
      }
    }
    if (capacity == 0) {
      return stripe;
    }
    stripe->pinned = getTransferArena().allocate<char>(capacity);
    data = stripe->pinned->as<char>();
  }
  // The stream id, offset and size of each stream in the pinned buffer.
  struct Placed {
    uint32_t id;
    int64_t offset;
    int64_t size;
  };
  std::vector<Placed> placed;
  int64_t end = leafBytes;
  for (const auto id : plan.streamIds) {
    auto& chunk = deviceChunks.at(static_cast<int32_t>(id));
    const auto size = chunk.size();
    if (size == 0) {
      continue;
    }
    if (auto it = leafOffsets.find(static_cast<int32_t>(id));
        it != leafOffsets.end()) {
      VELOX_CHECK(chunk.appended.empty());
      placed.push_back({id, it->second, size});
      continue;
    }
    VELOX_CHECK_LE(end + slotSize(size), capacity);
    chunk.copyTo(data + end);
    memset(data + end + size, 0, slotSize(size) - size);
    placed.push_back({id, end, size});
    end += slotSize(size);
  }
  if (end == 0) {
    return stripe;
  }
  Staging stripeStaging(data, static_cast<int32_t>(end), common::Region{});
  stripeStaging.pinned = true;
  auto stripeBuffers = std::make_shared<StagedBuffers>();
  stripeBuffers->add(stripeStaging);
  for (const auto& [id, offset, size] : placed) {
    stripe->streams[id] = StreamBytes{
        .data = std::string_view(data + offset, size),
        .pinned = true,
        .stripeBuffers = stripeBuffers,
        .stripeOffset = offset,
        .encoded = std::move(deviceChunks.at(static_cast<int32_t>(id)).stream)};
  }
  return stripe;
}

} // namespace

folly::Future<std::unique_ptr<HostStripe>> ParquetSplitReader::readStripe(
    int32_t index) {
  const auto& plan = this->plan();
  const auto rowGroup = reader_->fileMetaData().rowGroup(rowGroups_[index]);
  // Without a cache, uncompressed column chunks are read from the file
  // directly to pinned memory. Otherwise they are read through a
  // BufferedInput of the row group.
  bool direct = fileInfo_.cache == nullptr && fileInfo_.file != nullptr;
  for (const auto& leaf : plan.leaves) {
    const auto chunk = rowGroup.columnChunk(
        static_cast<int32_t>(schema_->columns()[leaf.column].type->column()));
    direct = direct && chunk.compression() == common::CompressionKind_NONE;
  }
  std::shared_ptr<dwio::common::BufferedInput> input;
  if (!direct) {
    input = input_->clone();
    VELOX_CHECK_NOT_NULL(input);
  }
  std::vector<ChunkRead> reads;
  for (const auto& leaf : plan.leaves) {
    const auto& column = schema_->columns()[leaf.column];
    const auto chunk =
        rowGroup.columnChunk(static_cast<int32_t>(column.type->column()));
    const auto offset = static_cast<uint64_t>(chunkStart(chunk));
    const auto size = static_cast<uint64_t>(chunk.totalCompressedSize());
    std::unique_ptr<dwio::common::SeekableInputStream> stream;
    if (!direct) {
      dwio::common::StreamIdentifier streamId(leaf.column);
      stream = input->enqueue({offset, size}, &streamId);
    }
    reads.push_back(
        {leaf,
         std::move(stream),
         offset,
         static_cast<int64_t>(size),
         chunk.numValues(),
         chunk.compression()});
  }
  const auto numRows = static_cast<int32_t>(rowGroup.numRows());
  auto load = [input = std::move(input),
               reads = std::move(reads),
               schema = schema_.get(),
               &plan,
               numRows,
               file = direct ? fileInfo_.file : nullptr,
               pool = pool_]() mutable {
    if (input != nullptr) {
      input->load(dwio::common::LogType::STREAM);
    }
    return makeRowGroupStripe(*schema, plan, reads, numRows, file, *pool);
  };
  if (params_.executor == nullptr) {
    return folly::makeFutureWith(std::move(load));
  }
  return folly::via(params_.executor, std::move(load));
}

std::string ParquetSplitReader::treeKey() {
  // The tree depends on the streams the scan reads and on the file schema.
  const auto& ids = streamIds();
  std::string key(
      reinterpret_cast<const char*>(ids.data()), ids.size() * sizeof(uint32_t));
  const size_t typeHash = reader_->typeWithId()->type()->hash();
  key.append(reinterpret_cast<const char*>(&typeHash), sizeof(typeHash));
  return key;
}

std::shared_ptr<const ReaderTree> ParquetSplitReader::makeTree() {
  // Throws for columns that the reader does not decode before the readers
  // are made.
  plan();
  ParquetFormatParams formatParams(*pool_, readerStats_);
  std::vector<std::unique_ptr<Subfield::PathElement>> path;
  auto root = ParquetFormatReader::build(
      params_.readerOutputType,
      reader_->typeWithId(),
      0,
      *schema_,
      formatParams,
      *params_.scanSpec,
      path,
      *defines_,
      true);
  return std::make_shared<const ReaderTree>(
      checkedPointerCast<StructColumnReader>(std::move(root)),
      formatParams.releaseSlots(),
      params_.scanSpec);
}

std::unique_ptr<FormatParams> ParquetSplitReader::makeStripeParams(
    HostStripe& stripe) {
  return std::make_unique<ParquetFormatParams>(*pool_, readerStats_, stripe);
}

namespace {

class ParquetSplitReaderFactory : public WaveSplitReaderFactory {
 public:
  std::shared_ptr<WaveSplitReader> create(
      const std::shared_ptr<connector::ConnectorSplit>& split,
      const SplitReaderParams& params,
      const DefinesMap* defines) override {
    auto* hiveSplit =
        dynamic_cast<connector::hive::HiveConnectorSplit*>(split.get());
    if (!hiveSplit ||
        hiveSplit->fileFormat != dwio::common::FileFormat::PARQUET) {
      return nullptr;
    }
    return std::make_shared<ParquetSplitReader>(split, params, defines);
  }
};

} // namespace

// static
int64_t ParquetSplitReader::numDeviceChunks() {
  return numDeviceChunksRead;
}

int64_t ParquetSplitReader::numPrunedRowGroups() {
  return numRowGroupsPruned;
}

int64_t ParquetSplitReader::numSkippedRows() {
  return numRowsSkipped;
}

int64_t ParquetSplitReader::numDirectRowGroups() {
  return numRowGroupsReadDirect;
}

std::pair<int32_t, int32_t> ParquetSplitReader::rowRange(
    int32_t index,
    int32_t row,
    int32_t numRows) const {
  for (const auto& [begin, end] : rowRanges_[index]) {
    if (row < end) {
      return {std::max(row, begin), end};
    }
  }
  return {numRows, numRows};
}

// static
void ParquetSplitReader::registerFactory() {
  static bool registered = false;
  if (registered) {
    return;
  }
  registered = true;
  WaveSplitReader::registerFactory(
      std::make_unique<ParquetSplitReaderFactory>());
}

} // namespace facebook::velox::wave
