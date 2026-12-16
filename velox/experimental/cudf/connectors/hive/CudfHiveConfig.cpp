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

#include "velox/experimental/cudf/connectors/hive/CudfHiveConfig.h"

#include "velox/common/base/Exceptions.h"
#include "velox/common/config/Config.h"

#include <cudf/types.hpp>

#include <cmath>
#include <optional>

namespace facebook::velox::cudf_velox::connector::hive {

std::size_t CudfHiveConfig::maxChunkReadLimit() const {
  // chunk read limit = 0 means no limit
  return config_->get<std::size_t>(kMaxChunkReadLimit, 0);
}

std::size_t CudfHiveConfig::maxChunkReadLimitSession(
    const config::ConfigBase* session) const {
  // pass read limit = 0 means no limit
  return session->get<std::size_t>(
      kMaxChunkReadLimitSession,
      config_->get<std::size_t>(kMaxChunkReadLimit, 0));
}

std::size_t CudfHiveConfig::maxPassReadLimit() const {
  // pass read limit = 0 means no limit
  return config_->get<std::size_t>(kMaxPassReadLimit, 0);
}

std::size_t CudfHiveConfig::maxPassReadLimitSession(
    const config::ConfigBase* session) const {
  // pass read limit = 0 means no limit
  return session->get<std::size_t>(
      kMaxPassReadLimitSession,
      config_->get<std::size_t>(kMaxPassReadLimit, 0));
}

bool CudfHiveConfig::isConvertStringsToCategories() const {
  return config_->get<bool>(kConvertStringsToCategories, false);
}

bool CudfHiveConfig::isConvertStringsToCategoriesSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kConvertStringsToCategoriesSession,
      config_->get<bool>(kConvertStringsToCategories, false));
}

bool CudfHiveConfig::isUsePandasMetadata() const {
  return config_->get<bool>(kUsePandasMetadata, true);
}

bool CudfHiveConfig::isUsePandasMetadataSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kUsePandasMetadataSession, config_->get<bool>(kUsePandasMetadata, true));
}

bool CudfHiveConfig::isUseArrowSchema() const {
  return config_->get<bool>(kUseArrowSchema, true);
}

bool CudfHiveConfig::isUseArrowSchemaSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kUseArrowSchemaSession, config_->get<bool>(kUseArrowSchema, true));
}

bool CudfHiveConfig::isAllowMismatchedCudfHiveSchemas() const {
  return config_->get<bool>(kAllowMismatchedCudfHiveSchemas, false);
}

bool CudfHiveConfig::isAllowMismatchedCudfHiveSchemasSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kAllowMismatchedCudfHiveSchemasSession,
      config_->get<bool>(kAllowMismatchedCudfHiveSchemas, false));
}

cudf::data_type CudfHiveConfig::timestampType() const {
  const auto unit = config_->get<cudf::type_id>(
      kTimestampType, cudf::type_id::TIMESTAMP_MILLISECONDS /*milli*/);
  VELOX_CHECK(
      unit == cudf::type_id::TIMESTAMP_DAYS /*days*/ ||
          unit == cudf::type_id::TIMESTAMP_SECONDS /*seconds*/ ||
          unit == cudf::type_id::TIMESTAMP_MILLISECONDS /*milli*/ ||
          unit == cudf::type_id::TIMESTAMP_MICROSECONDS /*micro*/ ||
          unit == cudf::type_id::TIMESTAMP_NANOSECONDS /*nano*/,
      "Invalid timestamp unit.");
  return cudf::data_type(cudf::type_id{unit});
}

cudf::data_type CudfHiveConfig::timestampTypeSession(
    const config::ConfigBase* session) const {
  const auto unit = session->get<cudf::type_id>(
      kTimestampTypeSession,
      config_->get<cudf::type_id>(
          kTimestampType, cudf::type_id::TIMESTAMP_MILLISECONDS /*milli*/));
  VELOX_CHECK(
      unit == cudf::type_id::TIMESTAMP_DAYS /*days*/ ||
          unit == cudf::type_id::TIMESTAMP_SECONDS /*seconds*/ ||
          unit == cudf::type_id::TIMESTAMP_MILLISECONDS /*milli*/ ||
          unit == cudf::type_id::TIMESTAMP_MICROSECONDS /*micro*/ ||
          unit == cudf::type_id::TIMESTAMP_NANOSECONDS /*nano*/,
      "Invalid timestamp unit.");
  return cudf::data_type(cudf::type_id{unit});
}

bool CudfHiveConfig::useBufferedInput() const {
  return config_->get<bool>(kUseBufferedInput, true);
}

bool CudfHiveConfig::useBufferedInputSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kUseBufferedInputSession, config_->get<bool>(kUseBufferedInput, true));
}

bool CudfHiveConfig::preloadColumnChunks() const {
  return config_->get<bool>(kPreloadColumnChunks, false);
}

bool CudfHiveConfig::preloadColumnChunksSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kPreloadColumnChunksSession,
      config_->get<bool>(kPreloadColumnChunks, false));
}

bool CudfHiveConfig::serializeIoRequests() const {
  return config_->get<bool>(kSerializeIoRequests, false);
}

bool CudfHiveConfig::serializeIoRequestsSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kSerializeIoRequestsSession,
      config_->get<bool>(kSerializeIoRequests, false));
}

bool CudfHiveConfig::kvikioHostCacheEnabled() const {
  return config_->get<bool>(kKvikioHostCacheEnabled, false);
}

bool CudfHiveConfig::kvikioHostCacheEnabledSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kKvikioHostCacheEnabledSession,
      config_->get<bool>(kKvikioHostCacheEnabled, false));
}

bool CudfHiveConfig::kvikioHostCacheDecompressedSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kKvikioHostCacheDecompressedSession,
      config_->get<bool>(kKvikioHostCacheDecompressed, false));
}

uint32_t CudfHiveConfig::kvikioHostCacheDecompressedMaxPageRowsSession(
    const config::ConfigBase* session) const {
  const auto rows = session->get<int32_t>(
      kKvikioHostCacheDecompressedMaxPageRowsSession,
      config_->get<int32_t>(kKvikioHostCacheDecompressedMaxPageRows, 0));
  VELOX_USER_CHECK_GE(rows, 0, "Negative Parquet page row limit");
  return static_cast<uint32_t>(rows);
}

bool CudfHiveConfig::kvikioHostCacheDecompressedPageSplitVerifySession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kKvikioHostCacheDecompressedPageSplitVerifySession,
      config_->get<bool>(kKvikioHostCacheDecompressedPageSplitVerify, false));
}

bool CudfHiveConfig::kvikioHostCacheDecompressedSingleCopySession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kKvikioHostCacheDecompressedSingleCopySession,
      config_->get<bool>(kKvikioHostCacheDecompressedSingleCopy, false));
}

bool CudfHiveConfig::kvikioHostCacheDecompressedStringsOnlySession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kKvikioHostCacheDecompressedStringsOnlySession,
      config_->get<bool>(kKvikioHostCacheDecompressedStringsOnly, false));
}

bool CudfHiveConfig::hostRowGroupPruning() const {
  return config_->get<bool>(kHostRowGroupPruning, true);
}

bool CudfHiveConfig::hostRowGroupPruningSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kHostRowGroupPruningSession,
      config_->get<bool>(kHostRowGroupPruning, true));
}

bool CudfHiveConfig::filterFirstScanSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kFilterFirstScanSession, config_->get<bool>(kFilterFirstScan, false));
}

bool CudfHiveConfig::smallSplitCpuReadSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kSmallSplitCpuReadSession, config_->get<bool>(kSmallSplitCpuRead, true));
}

uint64_t CudfHiveConfig::smallSplitMaxRowsSession(
    const config::ConfigBase* session) const {
  // Three times the rows of the largest file the Velox reader is known to
  // read faster than the cuDF reader's fixed cost per split (41,876 rows), and
  // a quarter of the smallest file known to decode faster on the device
  // (552,640 rows).
  constexpr uint64_t kDefaultRows = 131'072;
  return session->get<uint64_t>(
      kSmallSplitMaxRowsSession,
      config_->get<uint64_t>(kSmallSplitMaxRows, kDefaultRows));
}

uint64_t CudfHiveConfig::smallSplitMaxBytesSession(
    const config::ConfigBase* session) const {
  // Bounds the host memory of one split's rows and of the batch copied to the
  // device; a split of the row bound with wide strings stays on the device.
  constexpr uint64_t kDefaultBytes = 32ULL << 20;
  return session->get<uint64_t>(
      kSmallSplitMaxBytesSession,
      config_->get<uint64_t>(kSmallSplitMaxBytes, kDefaultBytes));
}

bool CudfHiveConfig::smallSplitCpuReadCoalesceSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kSmallSplitCpuReadCoalesceSession,
      config_->get<bool>(kSmallSplitCpuReadCoalesce, true));
}

bool CudfHiveConfig::smallSplitProjectedBatchSizeSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kSmallSplitProjectedBatchSizeSession,
      config_->get<bool>(kSmallSplitProjectedBatchSize, false));
}

bool CudfHiveConfig::smallSplitCpuReadPreloadRowsSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kSmallSplitCpuReadPreloadRowsSession,
      config_->get<bool>(kSmallSplitCpuReadPreloadRows, false));
}

std::string CudfHiveConfig::footerCacheDir() const {
  return config_->get<std::string>(kFooterCacheDir, "");
}

std::size_t CudfHiveConfig::footerCacheTailBytes() const {
  return config_->get<std::size_t>(kFooterCacheTailBytes, 256 << 10);
}

std::size_t CudfHiveConfig::footerCacheMaxFiles() const {
  return config_->get<std::size_t>(kFooterCacheMaxFiles, 65536);
}

uint64_t CudfHiveConfig::parsedFooterCacheBytesSession(
    const config::ConfigBase* session) const {
  // Room for the footers and page indexes of several thousand files (a wide
  // or many-paged file takes 100 to 250 KB decoded). The memory is plain heap
  // that no Velox pool accounts for, and it is used only as files are seen.
  constexpr uint64_t kDefaultBytes = 2ULL << 30;
  return session->get<uint64_t>(
      kParsedFooterCacheBytesSession,
      config_->get<uint64_t>(kParsedFooterCacheBytes, kDefaultBytes));
}

bool CudfHiveConfig::keySketchEnabledSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kKeySketchEnabledSession, config_->get<bool>(kKeySketchEnabled, false));
}

double CudfHiveConfig::keySketchBitsPerKeySession(
    const config::ConfigBase* session) const {
  // One false answer in about 10,000 tests: a list of 150 values then reads
  // one row group in 70 for nothing.
  constexpr double kDefaultBitsPerKey = 26.4;
  const auto bitsPerKey = session->get<double>(
      kKeySketchBitsPerKeySession,
      config_->get<double>(kKeySketchBitsPerKey, kDefaultBitsPerKey));
  VELOX_USER_CHECK_GT(
      bitsPerKey, 0.0, "{} must be positive", kKeySketchBitsPerKey);
  VELOX_USER_CHECK(
      std::isfinite(bitsPerKey), "{} must be finite", kKeySketchBitsPerKey);
  return bitsPerKey;
}

uint64_t CudfHiveConfig::keySketchMaxValuesSession(
    const config::ConfigBase* session) const {
  constexpr uint64_t kDefaultValues = 10'000;
  return session->get<uint64_t>(
      kKeySketchMaxValuesSession,
      config_->get<uint64_t>(kKeySketchMaxValues, kDefaultValues));
}

uint64_t CudfHiveConfig::keySketchMaxChunkBytesSession(
    const config::ConfigBase* session) const {
  constexpr uint64_t kDefaultBytes = 256ULL << 20;
  return session->get<uint64_t>(
      kKeySketchMaxChunkBytesSession,
      config_->get<uint64_t>(kKeySketchMaxChunkBytes, kDefaultBytes));
}

uint64_t CudfHiveConfig::keySketchCacheBytes() const {
  // Room for the sketches of 600 million values at the default size. The
  // memory is plain heap that no Velox pool accounts for, and it is used
  // only as sketches are built.
  constexpr uint64_t kDefaultBytes = 2ULL << 30;
  return config_->get<uint64_t>(kKeySketchCacheBytes, kDefaultBytes);
}

uint32_t CudfHiveConfig::keySketchBuildThreads() const {
  return config_->get<uint32_t>(kKeySketchBuildThreads, 2);
}

uint32_t CudfHiveConfig::keySketchMaxPendingBuilds() const {
  // Bounds what a worker that shuts down still builds: the connector's I/O
  // executor runs its queued tasks before the connector goes.
  return config_->get<uint32_t>(kKeySketchMaxPendingBuilds, 1'024);
}

bool CudfHiveConfig::immutableFiles() const {
  return config_->get<bool>(kImmutableFiles, false);
}

uint64_t CudfHiveConfig::sortWriterFinishTimeSliceLimitMs(
    const config::ConfigBase* session) const {
  return session->get<uint64_t>(
      kSortWriterFinishTimeSliceLimitMsSession,
      config_->get<uint64_t>(kSortWriterFinishTimeSliceLimitMs, 5'000));
}

bool CudfHiveConfig::writeTimestampsAsUTC() const {
  return config_->get<bool>(kWriteTimestampsAsUTC, true);
}

bool CudfHiveConfig::writeTimestampsAsUTCSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kWriteTimestampsAsUTCSession,
      config_->get<bool>(kWriteTimestampsAsUTC, true));
}

bool CudfHiveConfig::writeArrowSchema() const {
  return config_->get<bool>(kWriteArrowSchema, false);
}

bool CudfHiveConfig::writeArrowSchemaSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kWriteArrowSchemaSession, config_->get<bool>(kWriteArrowSchema, false));
}

bool CudfHiveConfig::writev2PageHeaders() const {
  return config_->get<bool>(kWritev2PageHeaders, false);
}

bool CudfHiveConfig::writev2PageHeadersSession(
    const config::ConfigBase* session) const {
  return session->get<bool>(
      kWritev2PageHeadersSession,
      config_->get<bool>(kWritev2PageHeaders, false));
}

bool CudfHiveConfig::tableWriterEnabled() const {
  return config_->get<bool>(kTableWriterEnabled, true);
}

} // namespace facebook::velox::cudf_velox::connector::hive
