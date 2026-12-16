# Copyright (c) Facebook, Inc. and its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

add_library(
  velox_cudf_hive_connector
  BufferedInputDataSource.cpp
  CacheHostRegistration.cpp
  CachingDataSource.cpp
  CudfHiveConfig.cpp
  CudfHiveConnector.cpp
  CudfHiveConnectorSplit.cpp
  CudfHiveDataSink.cpp
  CudfHiveDataSource.cpp
  CudfHiveTableHandle.cpp
  CudfRowGroupPruning.cpp
  CudfSplitReader.cpp
  CudfSplitReaderByteFetch.cpp
  KeySketchScanHints.cpp
  ParquetByteArrayChunkWalker.cpp
  ParquetChunkTranscoder.cpp
  ParquetFooterCache.cpp
  ParquetPageSplitter.cpp
  ParquetKeySketch.cpp
  ParquetKeySketchBuilder.cpp
  ParquetKeySketchCache.cpp
  ParquetKeySketchSource.cpp
  PinnedStagingArena.cpp
  TailCacheDataSource.cpp
)

target_link_libraries(
  velox_cudf_hive_connector
  PRIVATE velox_common_io velox_dwio_common velox_hive_connector
  PUBLIC cudf::cudf nvtx3::nvtx3-cpp velox_cudf_expression
)

# Host decoders of ParquetChunkTranscoder: zstd, snappy and zlib, which Velox
# finds whenever the Hive connector is built and which velox_dwio_common
# already brings to the link.
foreach(codec_library zstd::zstd Snappy::snappy ZLIB::ZLIB)
  if(TARGET ${codec_library})
    target_link_libraries(velox_cudf_hive_connector PRIVATE ${codec_library})
  endif()
endforeach()

# LZ4_RAW chunks are decompressed on the host only when Velox is built with
# lz4 (VELOX_ENABLE_COMPRESSION_LZ4, which a build with the Hive connector
# turns on); otherwise they stay compressed.
if(TARGET lz4::lz4)
  target_link_libraries(velox_cudf_hive_connector PRIVATE lz4::lz4)
  set_source_files_properties(
    ParquetChunkTranscoder.cpp
    PROPERTIES COMPILE_DEFINITIONS VELOX_CUDF_TRANSCODE_LZ4=1
  )
endif()

if(VELOX_ENABLE_ABFS)
  target_link_libraries(velox_cudf_hive_connector PRIVATE velox_abfs)
endif()

add_subdirectory(delta)
add_subdirectory(iceberg)
