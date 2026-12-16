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

#include "velox/experimental/cudf/connectors/hive/ParquetKeySketchSource.h"

#include "velox/experimental/cudf/connectors/hive/BufferedInputDataSource.h"
#include "velox/experimental/cudf/connectors/hive/CachingDataSource.h"

#include "velox/common/caching/AsyncDataCache.h"

#include <cudf/io/datasource.hpp>
#include <cudf/io/types.hpp>

#include <utility>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {

class KvikioKeySketchChunkReader final : public KeySketchChunkReader {
 public:
  explicit KvikioKeySketchChunkReader(const KeySketchBuildRequest& request)
      : splitOptions_(request.splitOptions),
        maxChunkBytes_(request.maxChunkBytes) {
    cudf::io::filepath_source file{
        .path = normalizeKvikioUri(request.key.path),
        .size = static_cast<std::size_t>(request.key.fileSize)};
    auto source = std::move(
        cudf::io::make_datasources(
            cudf::io::source_info{
                std::vector<cudf::io::filepath_source>{std::move(file)}})
            .front());
    auto* cache = cache::AsyncDataCache::getInstance();
    if (request.decompressedCache && cache != nullptr) {
      // Only for the decompressed chunks, whose cache entries are named by
      // the path, the size and the modification time of the file, as the
      // sketches are: this source finds the entries the scans of the same
      // file version made. The file bytes the cache holds are named by the
      // path alone and may be those of an earlier file under that path, so
      // they are never used here.
      auto cachingSource = std::make_unique<CachingDataSource>(
          std::move(source),
          request.key.path,
          cache,
          nullptr,
          request.key.modificationTime);
      cachingSource_ = cachingSource.get();
      source_ = std::move(cachingSource);
    } else {
      source_ = std::move(source);
    }
  }

  KeySketchRefusal read(const KeySketchChunk& chunk, const Use& use) override {
    if (cachingSource_ != nullptr) {
      auto refusal = KeySketchRefusal::kNone;
      CachingDataSource::ColumnChunk cached;
      cached.offset = chunk.offset;
      cached.size = chunk.compressedSize;
      cached.codec = static_cast<ParquetChunkTranscoder::Codec>(chunk.codec);
      cached.numValues = chunk.numValues;
      cached.dictionaryPageOffset = chunk.dictionaryPageOffset;
      cached.dataPageOffset = chunk.dataPageOffset;
      // The split layout has the same dictionary and values. Read its
      // V1 headers directly while the entry is pinned. Its size may exceed
      // the original footer size even after the builder checked that size.
      if (splitOptions_.targetRows != 0 &&
          cachingSource_->withCachedSplitChunk(
              cached, splitOptions_, [&](const uint8_t* data, size_t size) {
                refusal = size > maxChunkBytes_ ? KeySketchRefusal::kTooLarge
                                                : use(data, size);
              })) {
        ++readStats_.numDecompressedCacheChunks;
        ++readStats_.numSplitCacheChunks;
        return refusal;
      }
      if (cachingSource_->withCachedDecompressedChunk(
              cached, [&](const uint8_t* data, size_t size) {
                refusal = use(data, size);
              })) {
        ++readStats_.numDecompressedCacheChunks;
        return refusal;
      }
    }
    const uint64_t fileSize = source_->size();
    if (chunk.compressedSize == 0 || chunk.offset >= fileSize ||
        chunk.compressedSize > fileSize - chunk.offset) {
      return KeySketchRefusal::kSizeMismatch;
    }
    // Not zeroed: the read fills it or the chunk is given up.
    const std::unique_ptr<uint8_t[]> bytes(new uint8_t[chunk.compressedSize]);
    const uint64_t numRead = cachingSource_ != nullptr
        ? cachingSource_->readUncached(
              chunk.offset, chunk.compressedSize, bytes.get())
        : source_->host_read(chunk.offset, chunk.compressedSize, bytes.get());
    if (numRead != chunk.compressedSize) {
      return KeySketchRefusal::kReadError;
    }
    ++readStats_.numStorageChunks;
    readStats_.storageBytes += numRead;
    return useFileBytes(chunk, bytes.get(), use);
  }

 private:
  const ParquetPageSplitter::Options splitOptions_;
  const uint64_t maxChunkBytes_;
  std::unique_ptr<cudf::io::datasource> source_;
  // 'source_' when it is the host cache's, else null.
  CachingDataSource* cachingSource_{nullptr};
};

} // namespace

std::unique_ptr<KeySketchChunkReader> makeKvikioKeySketchChunkReader(
    const KeySketchBuildRequest& request) {
  return std::make_unique<KvikioKeySketchChunkReader>(request);
}

} // namespace facebook::velox::cudf_velox::connector::hive
