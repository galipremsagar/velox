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

#include "velox/experimental/cudf/connectors/hive/ParquetKeySketchBuilder.h"

#include <memory>

namespace facebook::velox::cudf_velox::connector::hive {

/// Returns the reader a build of key sketches takes the column chunks of the
/// file of 'request' from, through KvikIO as the table scans of the cuDF
/// reader read the file (cudf.hive.use-buffered-input=false). For every chunk
/// the first of these that has it:
///   1. the decompressed form of the chunk in the KvikIO host cache
///      (cudf.hive.kvikio-host-cache-decompressed), when the scan that asked
///      reads that way. These entries are named by the version of the file
///      (path, size, modification time), as the sketches are;
///   2. the bytes of the chunk in storage, decompressed into a temporary
///      buffer unless the file holds the chunk uncompressed.
/// The file bytes the host cache holds are not a source: they are named by
/// the path alone, so after a file was replaced under its path they can be
/// those of the earlier file, and a sketch built from them would rule out
/// row groups of the new one. The reader only looks the cache up: it caches
/// nothing and so takes no cache memory from the scans.
///
/// Opening the file sends no request to storage, because the request names
/// its size. May throw when KvikIO cannot open the file.
std::unique_ptr<KeySketchChunkReader> makeKvikioKeySketchChunkReader(
    const KeySketchBuildRequest& request);

} // namespace facebook::velox::cudf_velox::connector::hive
