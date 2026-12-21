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

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "velox/common/base/BitUtil.h"
#include "velox/common/compression/Compression.h"
#include "velox/common/memory/MemoryPool.h"
#include "velox/experimental/wave/dwio/EncodedStream.h"
#include "velox/experimental/wave/dwio/parquet/ParquetSchema.h"

namespace facebook::velox::wave {

/// The column chunk of a leaf laid out for decoding on the device, and the
/// encoding trees of its pages over these bytes. The host validates page
/// headers and PLAIN string bounds. The device decodes values from the pages
/// as written or, for compressed pages, from their decompressed bodies.
struct ParquetDeviceChunk {
  /// The column chunk as read, not owned. The bytes of the stream are
  /// 'source', then 'appended' at appendedOffset(). The offsets in the nodes
  /// of 'stream' are relative to the start of 'source'.
  std::string_view source;
  /// The decompressed bodies of compressed pages at 8 byte aligned offsets.
  std::string appended;

  int64_t appendedOffset() const {
    return static_cast<int64_t>(bits::roundUp(source.size(), 8));
  }

  /// Size of the bytes of the stream.
  int64_t size() const {
    return appended.empty()
        ? static_cast<int64_t>(source.size())
        : appendedOffset() + static_cast<int64_t>(appended.size());
  }

  /// Copies the size() bytes of the stream to 'out'.
  void copyTo(char* out) const;

  /// One chunk per data page: Trivial for PLAIN values, Dictionary over the
  /// dictionary page with kRleBp indices, in a Nullable over the kRleBp def
  /// levels if the column is optional.
  std::shared_ptr<const EncodedStream> stream;
};

/// Returns true if the values of leaf 'column' of 'schema' can be decoded on
/// the device from the page bytes: a column of a fixed-width or string type.
bool isDeviceLeaf(const ParquetSchema& schema, int32_t column);

/// Makes the ParquetDeviceChunk of 'data', the column chunk of leaf 'column'
/// with 'numEntries' values. Compressed pages are decompressed with codec
/// 'codec' and memory from 'pool'. Throws for page encodings without a device
/// implementation.
ParquetDeviceChunk makeDeviceChunk(
    const ParquetColumn& column,
    std::string_view data,
    int64_t numEntries,
    common::CompressionKind codec,
    memory::MemoryPool& pool);

} // namespace facebook::velox::wave
