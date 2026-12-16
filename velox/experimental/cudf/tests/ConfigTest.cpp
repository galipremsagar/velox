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

#include "velox/common/base/Exceptions.h"
#include "velox/common/base/tests/GTestUtils.h"

#include <gtest/gtest.h>

namespace facebook::velox::cudf_velox::test {

TEST(ConfigTest, batchConcatThresholdDefaults) {
  CudfConfig config;
  EXPECT_EQ(config.batchSizeMinThreshold, 1'000'000); // Patch 149
  // Patch 99-batching: still unset here; an unset value means the operator's
  // own default (CudfBatchConcat::kDefaultTargetBytes), not rows only.
  EXPECT_FALSE(config.batchSizeMinBytes);
  EXPECT_DOUBLE_EQ(config.batchFlushFreeFraction, 0.35);
}

// Patch 45: cudf.memory_statistics_enabled is on by default, so a
// configuration that does not name it keeps the statistics adaptor and the
// live-bytes report; false turns both off, and the key parses like the other
// bool keys.
TEST(ConfigTest, memoryStatisticsOptOut) {
  CudfConfig config;
  EXPECT_TRUE(config.memoryStatisticsEnabled);
  config.initialize({{CudfConfig::kCudfMemoryPercent, "25"}});
  EXPECT_TRUE(config.memoryStatisticsEnabled);
  config.initialize({{CudfConfig::kCudfMemoryStatisticsEnabled, "false"}});
  EXPECT_FALSE(config.memoryStatisticsEnabled);
  config.initialize({{CudfConfig::kCudfMemoryStatisticsEnabled, "true"}});
  EXPECT_TRUE(config.memoryStatisticsEnabled);
  EXPECT_ANY_THROW(config.initialize(
      {{CudfConfig::kCudfMemoryStatisticsEnabled, "sometimes"}}));
  EXPECT_TRUE(config.memoryStatisticsEnabled);
}

// Patch 128: cudf.integer_range_analysis_enabled is on by default (integer
// arithmetic the interval analysis over its operands proves total counts as
// row-total under a try and in a first_match_case); false restores the
// blanket blocker of Patch 109b, and the key parses like the other bool keys.
TEST(ConfigTest, integerRangeAnalysisOptOut) {
  CudfConfig config;
  EXPECT_TRUE(config.integerRangeAnalysisEnabled);
  config.initialize({{CudfConfig::kCudfIntegerRangeAnalysisEnabled, "false"}});
  EXPECT_FALSE(config.integerRangeAnalysisEnabled);
  config.initialize({{CudfConfig::kCudfIntegerRangeAnalysisEnabled, "true"}});
  EXPECT_TRUE(config.integerRangeAnalysisEnabled);
  EXPECT_ANY_THROW(config.initialize(
      {{CudfConfig::kCudfIntegerRangeAnalysisEnabled, "sometimes"}}));
  EXPECT_TRUE(config.integerRangeAnalysisEnabled);
}

// Patch 129: cudf.set_membership_rewrites_enabled is on by default
// (arrays_overlap over a constructor and IN over a row_constructor are
// rewritten into the equalities the AST evaluates); false keeps both shapes
// on the CPU as before Patch 129, and the key parses like the other bool
// keys. cudf.set_membership_rewrite_max_terms caps the equality terms one
// rewrite may build, 4096 by default (kMaxLookupCaseKeys), at least 1.
TEST(ConfigTest, setMembershipRewritesOptOut) {
  CudfConfig config;
  EXPECT_TRUE(config.setMembershipRewritesEnabled);
  EXPECT_EQ(config.setMembershipRewriteMaxTerms, 4'096);
  config.initialize(
      {{CudfConfig::kCudfSetMembershipRewritesEnabled, "false"}});
  EXPECT_FALSE(config.setMembershipRewritesEnabled);
  config.initialize({{CudfConfig::kCudfSetMembershipRewritesEnabled, "true"}});
  EXPECT_TRUE(config.setMembershipRewritesEnabled);
  EXPECT_ANY_THROW(config.initialize(
      {{CudfConfig::kCudfSetMembershipRewritesEnabled, "sometimes"}}));
  EXPECT_TRUE(config.setMembershipRewritesEnabled);
  config.initialize({{CudfConfig::kCudfSetMembershipRewriteMaxTerms, "1"}});
  EXPECT_EQ(config.setMembershipRewriteMaxTerms, 1);
  config.initialize({{CudfConfig::kCudfSetMembershipRewriteMaxTerms, "1068"}});
  EXPECT_EQ(config.setMembershipRewriteMaxTerms, 1'068);
}

// Patch 145: cudf.in_list_set_membership_min_size is the fewest values of a
// constant IN list that run as one set-membership kernel (InListFunction), 4
// by default; 0 keeps every IN on the AST's equalities, and a negative value
// is refused.
TEST(ConfigTest, inListSetMembershipMinSize) {
  CudfConfig config;
  EXPECT_EQ(config.inListSetMembershipMinSize, 4);
  config.initialize({{CudfConfig::kCudfInListSetMembershipMinSize, "0"}});
  EXPECT_EQ(config.inListSetMembershipMinSize, 0);
  config.initialize({{CudfConfig::kCudfInListSetMembershipMinSize, "150"}});
  EXPECT_EQ(config.inListSetMembershipMinSize, 150);
  VELOX_ASSERT_USER_THROW(
      config.initialize(
          {{CudfConfig::kCudfInListSetMembershipMinSize, "-1"}}),
      "cudf.in_list_set_membership_min_size must not be negative");
  EXPECT_ANY_THROW(config.initialize(
      {{CudfConfig::kCudfInListSetMembershipMinSize, "many"}}));
}

// Patch 130: cudf.hashing_functions_enabled is on by default (to_utf8, md5,
// sha256, to_hex and crc32 over Presto's types run on the GPU); false keeps
// the five functions on the CPU as before Patch 130, and the key parses like
// the other bool keys.
TEST(ConfigTest, hashingFunctionsOptOut) {
  CudfConfig config;
  EXPECT_TRUE(config.hashingFunctionsEnabled);
  config.initialize({{CudfConfig::kCudfHashingFunctionsEnabled, "false"}});
  EXPECT_FALSE(config.hashingFunctionsEnabled);
  config.initialize({{CudfConfig::kCudfHashingFunctionsEnabled, "true"}});
  EXPECT_TRUE(config.hashingFunctionsEnabled);
  EXPECT_ANY_THROW(config.initialize(
      {{CudfConfig::kCudfHashingFunctionsEnabled, "sometimes"}}));
  EXPECT_TRUE(config.hashingFunctionsEnabled);
}

// Patch 131: the five switches of the remaining R6 expression shapes are on
// by default (cast(DOUBLE AS VARCHAR) through the Presto formatter kernel,
// regexp_extract_all through cudf::strings::findall, the bounded TRY_CAST to
// TIMESTAMP WITH TIME ZONE as the plain cast, the map subscript fold and the
// class-escaped hyphen in the regex translator); false keeps each shape on
// the CPU as before Patch 131, and the keys parse like the other bool keys.
TEST(ConfigTest, doubleToVarcharCastOptOut) {
  CudfConfig config;
  EXPECT_TRUE(config.doubleToVarcharCastEnabled);
  config.initialize(
      {{CudfConfig::kCudfDoubleToVarcharCastEnabled, "false"}});
  EXPECT_FALSE(config.doubleToVarcharCastEnabled);
  config.initialize({{CudfConfig::kCudfDoubleToVarcharCastEnabled, "true"}});
  EXPECT_TRUE(config.doubleToVarcharCastEnabled);
  EXPECT_ANY_THROW(config.initialize(
      {{CudfConfig::kCudfDoubleToVarcharCastEnabled, "sometimes"}}));
  EXPECT_TRUE(config.doubleToVarcharCastEnabled);
}

// Patch 131: see doubleToVarcharCastOptOut.
TEST(ConfigTest, regexpExtractAllOptOut) {
  CudfConfig config;
  EXPECT_TRUE(config.regexpExtractAllEnabled);
  config.initialize({{CudfConfig::kCudfRegexpExtractAllEnabled, "false"}});
  EXPECT_FALSE(config.regexpExtractAllEnabled);
  config.initialize({{CudfConfig::kCudfRegexpExtractAllEnabled, "true"}});
  EXPECT_TRUE(config.regexpExtractAllEnabled);
  EXPECT_ANY_THROW(config.initialize(
      {{CudfConfig::kCudfRegexpExtractAllEnabled, "sometimes"}}));
  EXPECT_TRUE(config.regexpExtractAllEnabled);
}

// Patch 131: see doubleToVarcharCastOptOut.
TEST(ConfigTest, tryCastToTimestampWithTimeZoneRewriteOptOut) {
  CudfConfig config;
  EXPECT_TRUE(config.tryCastToTimestampWithTimeZoneRewriteEnabled);
  config.initialize(
      {{CudfConfig::kCudfTryCastToTimestampWithTimeZoneRewriteEnabled,
        "false"}});
  EXPECT_FALSE(config.tryCastToTimestampWithTimeZoneRewriteEnabled);
  config.initialize(
      {{CudfConfig::kCudfTryCastToTimestampWithTimeZoneRewriteEnabled,
        "true"}});
  EXPECT_TRUE(config.tryCastToTimestampWithTimeZoneRewriteEnabled);
  EXPECT_ANY_THROW(config.initialize(
      {{CudfConfig::kCudfTryCastToTimestampWithTimeZoneRewriteEnabled,
        "sometimes"}}));
  EXPECT_TRUE(config.tryCastToTimestampWithTimeZoneRewriteEnabled);
}

// Patch 131: see doubleToVarcharCastOptOut.
TEST(ConfigTest, mapSubscriptRewriteOptOut) {
  CudfConfig config;
  EXPECT_TRUE(config.mapSubscriptRewriteEnabled);
  config.initialize({{CudfConfig::kCudfMapSubscriptRewriteEnabled, "false"}});
  EXPECT_FALSE(config.mapSubscriptRewriteEnabled);
  config.initialize({{CudfConfig::kCudfMapSubscriptRewriteEnabled, "true"}});
  EXPECT_TRUE(config.mapSubscriptRewriteEnabled);
  EXPECT_ANY_THROW(config.initialize(
      {{CudfConfig::kCudfMapSubscriptRewriteEnabled, "sometimes"}}));
  EXPECT_TRUE(config.mapSubscriptRewriteEnabled);
}

// Patch 131: see doubleToVarcharCastOptOut.
TEST(ConfigTest, regexClassEscapedHyphenOptOut) {
  CudfConfig config;
  EXPECT_TRUE(config.regexClassEscapedHyphenEnabled);
  config.initialize(
      {{CudfConfig::kCudfRegexClassEscapedHyphenEnabled, "false"}});
  EXPECT_FALSE(config.regexClassEscapedHyphenEnabled);
  config.initialize(
      {{CudfConfig::kCudfRegexClassEscapedHyphenEnabled, "true"}});
  EXPECT_TRUE(config.regexClassEscapedHyphenEnabled);
  EXPECT_ANY_THROW(config.initialize(
      {{CudfConfig::kCudfRegexClassEscapedHyphenEnabled, "sometimes"}}));
  EXPECT_TRUE(config.regexClassEscapedHyphenEnabled);
}

// Every opt-in feature carried from the WXD branch is off by default, so a
// configuration that names none of these keys behaves as plain Velox-cuDF.
TEST(ConfigTest, defaults) {
  CudfConfig config;
  ASSERT_FALSE(config.exchange);
  ASSERT_TRUE(config.ucxxErrorHandling);
  ASSERT_TRUE(config.ucxxBlockingProgress);
  ASSERT_FALSE(config.intraNodeExchange);
  ASSERT_EQ(config.partitionedOutputBatchRows, 10'000);
  // Patch 99-batching: byte cap on the pending UCX output inputs, the same
  // figure as CudfBatchConcat::kDefaultTargetBytes. Patch 99: 512 MiB, the
  // value the box measured, not the 1 GiB of the batching track's review.
  ASSERT_EQ(config.partitionedOutputBatchBytes, 512LL << 20);
  // Patch 99 made the managed-memory failover opt-in; Patch 104 turned it on.
  // Patch 104: on by default (see CudfConfig.h).
  ASSERT_TRUE(config.managedFailoverEnabled);
  // Patch 99d: no device memory cap unless configured (the box runs 92).
  ASSERT_EQ(config.deviceMemoryLimitPercent, 0);
  // Patch 99e: large failover requests bypass the fallback pool from 1 GiB.
  ASSERT_EQ(config.managedFailoverDirectBytes, 1); // Patch 104: all direct
  // Patch 147: the device allocation cache is opt-in until its A/B on the
  // box; blocks of up to 4 MiB, 64 MiB per stream, 8 GiB in all, a stream is
  // trimmed after 10 s without a use.
  ASSERT_FALSE(config.deviceAllocCacheEnabled);
  ASSERT_EQ(config.deviceAllocCacheMaxBlockBytes, 4LL << 20);
  ASSERT_EQ(config.deviceAllocCacheStreamBytes, 64LL << 20);
  ASSERT_EQ(config.deviceAllocCacheTotalBytes, 8LL << 30);
  ASSERT_EQ(config.deviceAllocCacheIdleMs, 10'000);
  ASSERT_DOUBLE_EQ(config.scanMemoryWaitFraction, 0.08); // Patch 104
  // Patch 105: the per-thread stream pool is grown up front, 60 s wait.
  ASSERT_TRUE(config.streamPoolPregrowEnabled);
  ASSERT_EQ(config.streamPoolWaitMaxMs, 60'000);
  ASSERT_EQ(config.setMembershipRewriteMaxTerms, 4'096); // Patch 129
  // Patch 97/115: the deferred-free fence is opt-in (the kit pins it on),
  // batched by 256 frees or 256 MiB.
  ASSERT_TRUE(config.deferredFreeFence); // Patch 149
  ASSERT_EQ(config.streamPoolSize, 4); // Patch 149
  ASSERT_EQ(config.pinnedPoolBytes, int64_t{4} << 30); // Patch 154
  ASSERT_EQ(config.deferredFreeFenceBatchCount, 256);
  ASSERT_EQ(config.deferredFreeFenceBatchBytes, 268'435'456);
  // Patch 127: the same-stream scopes are on for filter_project alone, the
  // large frees go alone, no dry run, no poison.
  ASSERT_TRUE(config.deferredFreeFenceSameStreamScopes);
  ASSERT_EQ(config.deferredFreeFenceScopeOperators, "filter_project");
  ASSERT_TRUE(config.deferredFreeFenceLargeFreeAlone);
  // Patch 159: a free on a pool stream of its thread records no event.
  ASSERT_FALSE(config.deferredFreeFenceOwnStreamEvents);
  ASSERT_FALSE(config.deferredFreeFenceScopesTrackOnly);
  ASSERT_FALSE(config.deferredFreeFencePoisonOnFree);
  ASSERT_EQ(config.exchangeDrainTimeoutMs, 60'000); // Patch 107
  ASSERT_EQ(config.exchangeServerStallTimeoutMs, 60'000); // Patch 111
  ASSERT_EQ(config.scanReserveMaxBytes, 8LL << 30); // Patch 112
  ASSERT_EQ(config.scanSmallReadBytes, 256LL << 20); // Patch 141
  ASSERT_EQ(config.cudaDeviceSchedule, "yield"); // Patch 143, 149, 163
  ASSERT_EQ(config.streamWait, "hybrid"); // Patch 167
  ASSERT_EQ(config.streamWaitSpinMicros, 200); // Patch 167
  ASSERT_EQ(config.streamWaitSleepMicros, 50); // Patch 167
  ASSERT_EQ(config.streamWaitMaxSleepMicros, 200); // Patch 167
  ASSERT_EQ(config.hostToGpuBatchRows, 1'000'000); // Patch 143, 149
  ASSERT_EQ(config.localExchangeConsumerMaxDrivers, 4); // Patch 143, 149
  ASSERT_EQ(config.maxDriversPerPipeline, 8); // Patch 155
  // Patch 170: the load-aware driver limit is off unless configured; the
  // worker counts as idle while only one query has a running task.
  ASSERT_EQ(config.maxDriversPerPipelineIdle, 0);
  ASSERT_EQ(config.maxDriversIdleQueries, 1);
  ASSERT_EQ(config.hostToGpuBatchBytes, 256LL << 20); // Patch 143, 149
  ASSERT_EQ(config.scanHostBatchFirstRows, 100'000); // Patch 151
  ASSERT_TRUE(config.joinBuildDropNullKeys); // Patch 142
  ASSERT_TRUE(config.joinBuildLocalPartitionPassThrough); // Patch 142
  ASSERT_TRUE(config.joinHostDropNullKeys); // Patch 148
  ASSERT_TRUE(config.joinProbeDropNullKeys); // Patch 148
  // Patch 103: the GPU lambda family is on unless switched off.
  ASSERT_TRUE(config.lambdaFunctionsEnabled);
  // Patch 109b: try() runs on the GPU unless switched off.
  ASSERT_TRUE(config.tryEnabled);
  // Patch 121: from_iso8601_timestamp gives NULL for a string that spells no
  // timestamp unless switched to strict.
  ASSERT_TRUE(config.iso8601LenientEnabled);
  // Patch 123: a constant-keyed simple CASE is one lookup unless switched off.
  ASSERT_TRUE(config.lookupCaseEnabled);
  // Patch 124: a total multi-branch CASE is one first_match_case, with its
  // shared subexpressions hoisted, unless switched off.
  ASSERT_TRUE(config.firstMatchCaseEnabled);
  ASSERT_TRUE(config.firstMatchCaseCseEnabled);
  ASSERT_EQ(config.exchangeCompression, "none");
  ASSERT_FALSE(config.exchangeCompressionPipeline);
  ASSERT_EQ(config.exchangeCompressionPipelineThreads, 1);
  ASSERT_EQ(config.exchangeCompressionMinBytes, 0);
  ASSERT_DOUBLE_EQ(config.exchangeCompressionSafetyMargin, 1.10);
  ASSERT_FALSE(config.exchangeCompressionAllowCudaIpc);
  ASSERT_TRUE(config.hostToDeviceStagingEnabled); // Patch 157
  ASSERT_EQ(config.hostToDeviceStagingWindowBytes, 128ULL << 20);
  ASSERT_EQ(config.hostToDeviceStagingPackThreads, 4);
  ASSERT_EQ(config.hostToDeviceStagingWindowSets, 2);
  ASSERT_FALSE(config.cacheHostRegistrationEnabled);
  ASSERT_EQ(config.cacheHostRegistrationMaxBytes, 32ULL << 30);
  ASSERT_FALSE(config.wxdGpuDefaultsEnabled);
  ASSERT_EQ(config.memoryResource, "async");
  ASSERT_TRUE(config.outputMemoryResource.empty());
  ASSERT_TRUE(config.concatOptimizationEnabled); // Patch 149
  // Patch 125: the exchange-fed CudfBatchConcat is on (behind
  // cudf.concat_optimization_enabled), inherits the row target and caps the
  // bytes at 256 MiB.
  ASSERT_TRUE(config.exchangeBatchConcatEnabled);
  ASSERT_EQ(config.exchangeBatchConcatRows, 0);
  ASSERT_EQ(config.exchangeBatchConcatBytes, 256LL << 20);
  // Patch 152: received Presto pages are deserialized on the CPU unless the
  // GPU decode is switched on.
  ASSERT_TRUE(config.prestoExchangeGpuDecodeEnabled); // Patch 152, 154
  // Patch 162: the exchange operators gather the pages of their batches in
  // a pinned region of 2 GiB.
  ASSERT_EQ(config.prestoExchangePinnedStagingBytes, int64_t{2} << 30);
  ASSERT_FALSE(config.streamingGroupbyEnabled);
  ASSERT_TRUE(config.jitExpressionEnabled);
  ASSERT_FALSE(config.joinFilterVarcharCastEnabled);
  ASSERT_FALSE(config.varcharCastLenientInfNanEnabled);
  ASSERT_TRUE(config.scanRemainingFilterCastsEnabled); // Patch 126
  ASSERT_TRUE(config.integerRangeAnalysisEnabled); // Patch 128
  ASSERT_TRUE(config.setMembershipRewritesEnabled); // Patch 129
  ASSERT_TRUE(config.hashingFunctionsEnabled); // Patch 130
  ASSERT_TRUE(config.doubleToVarcharCastEnabled); // Patch 131
  ASSERT_TRUE(config.regexpExtractAllEnabled); // Patch 131
  // Patch 131
  ASSERT_TRUE(config.tryCastToTimestampWithTimeZoneRewriteEnabled);
  ASSERT_TRUE(config.mapSubscriptRewriteEnabled); // Patch 131
  ASSERT_TRUE(config.regexClassEscapedHyphenEnabled); // Patch 131
}

TEST(ConfigTest, cudfConfig) {
  std::unordered_map<std::string, std::string> options = {
      {CudfConfig::kCudfEnabled, "false"},
      {CudfConfig::kCudfDebugEnabled, "true"},
      {CudfConfig::kCudfMemoryResource, "arena"},
      {CudfConfig::kCudfMemoryPercent, "25"},
      {CudfConfig::kCudfHostToDeviceStagingEnabled, "false"}, // Patch 157
      {CudfConfig::kCudfHostToDeviceStagingWindowBytes, "67108864"},
      {CudfConfig::kCudfHostToDeviceStagingPackThreads, "3"},
      {CudfConfig::kCudfHostToDeviceStagingWindowSets, "5"},
      {CudfConfig::kCudfCacheHostRegistrationEnabled, "true"},
      {CudfConfig::kCudfCacheHostRegistrationMaxBytes, "68719476736"},
      {CudfConfig::kCudfFunctionNamePrefix, "presto"},
      {CudfConfig::kCudfStreamingGroupbyEnabled, "true"},
      {CudfConfig::kCudfStreamingGroupbyCapacityMultiplier, "3.5"},
      {CudfConfig::kCudfAllowCpuFallback, "false"},
      {CudfConfig::kCudfJoinFilterVarcharCastEnabled, "true"},
      {CudfConfig::kCudfVarcharCastLenientInfNanEnabled, "true"},
      {CudfConfig::kCudfBatchSizeMinThreshold, "123456"},
      {CudfConfig::kCudfBatchSizeMinBytes, "2147483648"},
      {CudfConfig::kCudfBatchFlushFreeFraction, "0.5"}, // Patch 99-batching
      {CudfConfig::kCudfDeviceMemoryLimitPercent, "92"}, // Patch 99d
      {CudfConfig::kCudfManagedFailoverDirectBytes, "0"}, // Patch 99e
      // Patch 147
      {CudfConfig::kCudfDeviceAllocCacheEnabled, "true"},
      {CudfConfig::kCudfDeviceAllocCacheMaxBlockBytes, "1048576"},
      {CudfConfig::kCudfDeviceAllocCacheStreamBytes, "33554432"},
      {CudfConfig::kCudfDeviceAllocCacheTotalBytes, "2147483648"},
      {CudfConfig::kCudfDeviceAllocCacheIdleMs, "2500"},
      {CudfConfig::kCudfLambdaFunctionsEnabled, "false"}, // Patch 103
      {CudfConfig::kCudfTryEnabled, "false"}, // Patch 109b
      {CudfConfig::kCudfIso8601LenientEnabled, "false"}, // Patch 121
      {CudfConfig::kCudfLookupCaseEnabled, "false"}, // Patch 123
      {CudfConfig::kCudfFirstMatchCaseEnabled, "false"}, // Patch 124
      {CudfConfig::kCudfFirstMatchCaseCseEnabled, "false"}, // Patch 124
      {CudfConfig::kCudfScanRemainingFilterCastsEnabled, "false"}, // Patch 126
      {CudfConfig::kCudfIntegerRangeAnalysisEnabled, "false"}, // Patch 128
      {CudfConfig::kCudfSetMembershipRewritesEnabled, "false"}, // Patch 129
      {CudfConfig::kCudfHashingFunctionsEnabled, "false"}, // Patch 130
      {CudfConfig::kCudfDoubleToVarcharCastEnabled, "false"}, // Patch 131
      {CudfConfig::kCudfRegexpExtractAllEnabled, "false"}, // Patch 131
      // Patch 131
      {CudfConfig::kCudfTryCastToTimestampWithTimeZoneRewriteEnabled,
       "false"},
      {CudfConfig::kCudfMapSubscriptRewriteEnabled, "false"}, // Patch 131
      {CudfConfig::kCudfRegexClassEscapedHyphenEnabled, "false"}, // Patch 131
      {CudfConfig::kCudfStreamPoolPregrowEnabled, "false"}, // Patch 105
      {CudfConfig::kCudfStreamPoolWaitMaxMs, "1234"}, // Patch 105
      {CudfConfig::kCudfSetMembershipRewriteMaxTerms, "12"}, // Patch 129
      {CudfConfig::kUcxExchangeDrainTimeoutMs, "4321"}, // Patch 107
      {CudfConfig::kUcxExchangeServerStallTimeoutMs, "5432"}, // Patch 111
      {CudfConfig::kCudfScanReserveMaxBytes, "1073741824"}, // Patch 112
      {CudfConfig::kCudfScanSmallReadBytes, "1048576"}, // Patch 141
      {CudfConfig::kCudfCudaDeviceSchedule, "blocking_sync"}, // Patch 143
      {CudfConfig::kCudfStreamWait, "driver"}, // Patch 167
      {CudfConfig::kCudfStreamWaitSpinMicros, "100"}, // Patch 167
      {CudfConfig::kCudfStreamWaitSleepMicros, "25"}, // Patch 167
      {CudfConfig::kCudfStreamWaitMaxSleepMicros, "300"}, // Patch 167
      {CudfConfig::kCudfHostToGpuBatchRows, "2000000"}, // Patch 143
      {CudfConfig::kCudfLocalExchangeConsumerMaxDrivers, "4"}, // Patch 143
      {CudfConfig::kCudfMaxDriversPerPipeline, "3"}, // Patch 155
      {CudfConfig::kCudfMaxDriversPerPipelineIdle, "16"}, // Patch 170
      {CudfConfig::kCudfMaxDriversIdleQueries, "2"}, // Patch 170
      {CudfConfig::kCudfHostToGpuBatchBytes, "268435456"}, // Patch 143
      {CudfConfig::kCudfScanHostBatchFirstRows, "250000"}, // Patch 151
      {CudfConfig::kCudfJoinBuildDropNullKeys, "false"}, // Patch 142
      {CudfConfig::kCudfJoinBuildLocalPartitionPassThrough,
       "false"}, // Patch 142
      {CudfConfig::kCudfJoinHostDropNullKeys, "false"}, // Patch 148
      {CudfConfig::kCudfJoinProbeDropNullKeys, "false"}, // Patch 148
      {CudfConfig::kCudfExchangeBatchConcatEnabled, "false"}, // Patch 125
      {CudfConfig::kCudfExchangeBatchConcatRows, "200000"}, // Patch 125
      {CudfConfig::kCudfExchangeBatchConcatBytes, "134217728"}, // Patch 125
      {CudfConfig::kCudfPrestoExchangeGpuDecodeEnabled, "false"}, // Patch 152
      {CudfConfig::kCudfPrestoExchangePinnedStagingBytes,
       "268435456"}, // Patch 162
      {CudfConfig::kCudfPinnedPoolBytes, "1073741824"}, // Patch 154
      {CudfConfig::kUcxExchange, "true"},
      {CudfConfig::kUcxxErrorHandling, "false"},
      {CudfConfig::kUcxIntraNodeExchange, "true"},
      {CudfConfig::kUcxxBlockingProgress, "false"},
      {CudfConfig::kUcxExchangeLogLevel, "2"},
      {CudfConfig::kUcxPartitionedOutputBatchRows, "100000"},
      {CudfConfig::kUcxPartitionedOutputBatchBytes,
       "268435456"}, // Patch 99-batching
      {CudfConfig::kUcxExchangeCompression, "column-adaptive-freq-pfor-min128"},
      {CudfConfig::kUcxExchangeCompressionAllowCudaIpc, "true"},
      {CudfConfig::kUcxExchangeCompressionPipeline, "true"},
      {CudfConfig::kUcxExchangeCompressionPipelineThreads, "2"},
      {CudfConfig::kUcxExchangeCompressionMinBytes, "268435456"},
      {CudfConfig::kUcxExchangeCompressionSafetyMargin, "1.5"},
      {CudfConfig::kCudfWxdGpuDefaultsEnabled, "true"},
      {CudfConfig::kCudfPrestoOutputCompression, "lz4"},
      {CudfConfig::kCudfPrestoOutputMinCompressionRatio, "0.5"},
      {CudfConfig::kCudfPrestoOutputLz4PageBytes, "262144"}};

  CudfConfig config;
  ASSERT_FALSE(config.streamingGroupbyEnabled);
  ASSERT_EQ(config.streamingGroupbyCapacityMultiplier, 2.0);
  ASSERT_EQ(config.prestoOutputCompression, "none");
  ASSERT_EQ(config.prestoOutputMinCompressionRatio, 0.8);
  ASSERT_EQ(config.prestoOutputLz4PageBytes, 1 << 20);
  config.initialize(std::move(options));
  ASSERT_EQ(config.enabled, false);
  ASSERT_EQ(config.debugEnabled, true);
  ASSERT_EQ(config.memoryResource, "arena");
  ASSERT_EQ(config.memoryPercent, 25);
  ASSERT_FALSE(config.hostToDeviceStagingEnabled);
  ASSERT_EQ(config.hostToDeviceStagingWindowBytes, 67'108'864);
  ASSERT_EQ(config.hostToDeviceStagingPackThreads, 3);
  ASSERT_EQ(config.hostToDeviceStagingWindowSets, 5);
  ASSERT_TRUE(config.cacheHostRegistrationEnabled);
  ASSERT_EQ(config.cacheHostRegistrationMaxBytes, 64ULL << 30);
  ASSERT_EQ(config.functionNamePrefix, "presto");
  ASSERT_EQ(config.streamingGroupbyEnabled, true);
  ASSERT_EQ(config.streamingGroupbyCapacityMultiplier, 3.5);
  ASSERT_EQ(config.allowCpuFallback, false);
  ASSERT_TRUE(config.joinFilterVarcharCastEnabled);
  ASSERT_TRUE(config.varcharCastLenientInfNanEnabled);
  ASSERT_EQ(config.batchSizeMinThreshold, 123'456);
  ASSERT_EQ(config.batchSizeMinBytes.value(), 2'147'483'648);
  ASSERT_DOUBLE_EQ(config.batchFlushFreeFraction, 0.5); // Patch 99-batching
  ASSERT_EQ(config.deviceMemoryLimitPercent, 92); // Patch 99d
  ASSERT_EQ(config.managedFailoverDirectBytes, 0); // Patch 99e
  // Patch 147
  ASSERT_TRUE(config.deviceAllocCacheEnabled);
  ASSERT_EQ(config.deviceAllocCacheMaxBlockBytes, 1'048'576);
  ASSERT_EQ(config.deviceAllocCacheStreamBytes, 33'554'432);
  ASSERT_EQ(config.deviceAllocCacheTotalBytes, 2'147'483'648);
  ASSERT_EQ(config.deviceAllocCacheIdleMs, 2'500);
  ASSERT_FALSE(config.lambdaFunctionsEnabled); // Patch 103
  ASSERT_FALSE(config.tryEnabled); // Patch 109b
  ASSERT_FALSE(config.iso8601LenientEnabled); // Patch 121
  ASSERT_FALSE(config.lookupCaseEnabled); // Patch 123
  ASSERT_FALSE(config.firstMatchCaseEnabled); // Patch 124
  ASSERT_FALSE(config.firstMatchCaseCseEnabled); // Patch 124
  ASSERT_FALSE(config.scanRemainingFilterCastsEnabled); // Patch 126
  ASSERT_FALSE(config.integerRangeAnalysisEnabled); // Patch 128
  ASSERT_FALSE(config.setMembershipRewritesEnabled); // Patch 129
  ASSERT_FALSE(config.hashingFunctionsEnabled); // Patch 130
  ASSERT_FALSE(config.doubleToVarcharCastEnabled); // Patch 131
  ASSERT_FALSE(config.regexpExtractAllEnabled); // Patch 131
  // Patch 131
  ASSERT_FALSE(config.tryCastToTimestampWithTimeZoneRewriteEnabled);
  ASSERT_FALSE(config.mapSubscriptRewriteEnabled); // Patch 131
  ASSERT_FALSE(config.regexClassEscapedHyphenEnabled); // Patch 131
  ASSERT_FALSE(config.streamPoolPregrowEnabled); // Patch 105
  ASSERT_EQ(config.streamPoolWaitMaxMs, 1234); // Patch 105
  ASSERT_EQ(config.setMembershipRewriteMaxTerms, 12); // Patch 129
  ASSERT_EQ(config.exchangeDrainTimeoutMs, 4321); // Patch 107
  ASSERT_EQ(config.exchangeServerStallTimeoutMs, 5432); // Patch 111
  ASSERT_EQ(config.scanReserveMaxBytes, 1073741824); // Patch 112
  ASSERT_EQ(config.scanSmallReadBytes, 1048576); // Patch 141
  ASSERT_EQ(config.cudaDeviceSchedule, "blocking_sync"); // Patch 143
  ASSERT_EQ(config.streamWait, "driver"); // Patch 167
  ASSERT_EQ(config.streamWaitSpinMicros, 100); // Patch 167
  ASSERT_EQ(config.streamWaitSleepMicros, 25); // Patch 167
  ASSERT_EQ(config.streamWaitMaxSleepMicros, 300); // Patch 167
  ASSERT_EQ(config.hostToGpuBatchRows, 2000000); // Patch 143
  ASSERT_EQ(config.localExchangeConsumerMaxDrivers, 4); // Patch 143
  ASSERT_EQ(config.maxDriversPerPipeline, 3); // Patch 155
  ASSERT_EQ(config.maxDriversPerPipelineIdle, 16); // Patch 170
  ASSERT_EQ(config.maxDriversIdleQueries, 2); // Patch 170
  ASSERT_EQ(config.hostToGpuBatchBytes, 268435456); // Patch 143
  ASSERT_EQ(config.scanHostBatchFirstRows, 250'000); // Patch 151
  ASSERT_FALSE(config.joinBuildDropNullKeys); // Patch 142
  ASSERT_FALSE(config.joinBuildLocalPartitionPassThrough); // Patch 142
  ASSERT_FALSE(config.joinHostDropNullKeys); // Patch 148
  ASSERT_FALSE(config.joinProbeDropNullKeys); // Patch 148
  ASSERT_FALSE(config.exchangeBatchConcatEnabled); // Patch 125
  ASSERT_EQ(config.exchangeBatchConcatRows, 200'000); // Patch 125
  ASSERT_EQ(config.exchangeBatchConcatBytes, 134'217'728); // Patch 125
  ASSERT_FALSE(config.prestoExchangeGpuDecodeEnabled); // Patch 152
  ASSERT_EQ(config.prestoExchangePinnedStagingBytes, 268'435'456); // Patch 162
  ASSERT_EQ(config.pinnedPoolBytes, int64_t{1} << 30); // Patch 154
  ASSERT_TRUE(config.exchange);
  ASSERT_FALSE(config.ucxxErrorHandling);
  ASSERT_TRUE(config.intraNodeExchange);
  ASSERT_FALSE(config.ucxxBlockingProgress);
  ASSERT_EQ(config.exchangeLogLevel, 2);
  ASSERT_EQ(config.partitionedOutputBatchRows, 100000);
  ASSERT_EQ(
      config.partitionedOutputBatchBytes, 268'435'456); // Patch 99-batching
  ASSERT_EQ(config.exchangeCompression, "column-adaptive-freq-pfor-min128");
  ASSERT_TRUE(config.exchangeCompressionAllowCudaIpc);
  ASSERT_TRUE(config.exchangeCompressionPipeline);
  ASSERT_EQ(config.exchangeCompressionPipelineThreads, 2);
  ASSERT_EQ(config.exchangeCompressionMinBytes, 268435456);
  ASSERT_DOUBLE_EQ(config.exchangeCompressionSafetyMargin, 1.5);
  ASSERT_TRUE(config.wxdGpuDefaultsEnabled);
  ASSERT_EQ(config.prestoOutputCompression, "lz4");
  ASSERT_EQ(config.prestoOutputMinCompressionRatio, 0.5);
  ASSERT_EQ(config.prestoOutputLz4PageBytes, 262'144);
}

// Patch 127: the keys of the same-stream scopes parse, the operator list
// takes the four names with spaces around them and an empty list, and an
// unknown operator is refused without changing the list.
TEST(ConfigTest, deferredFreeFenceScopeKeys) {
  CudfConfig config;
  config.initialize(
      {{CudfConfig::kCudfDeferredFreeFenceSameStreamScopes, "false"},
       {CudfConfig::kCudfDeferredFreeFenceScopeOperators,
        "filter_project, table_scan"},
       {CudfConfig::kCudfDeferredFreeFenceLargeFreeAlone, "false"},
       {CudfConfig::kCudfDeferredFreeFenceOwnStreamEvents, "true"},
       {CudfConfig::kCudfDeferredFreeFenceScopesTrackOnly, "true"},
       {CudfConfig::kCudfDeferredFreeFencePoisonOnFree, "true"}});
  EXPECT_FALSE(config.deferredFreeFenceSameStreamScopes);
  EXPECT_EQ(
      config.deferredFreeFenceScopeOperators, "filter_project, table_scan");
  EXPECT_FALSE(config.deferredFreeFenceLargeFreeAlone);
  EXPECT_TRUE(config.deferredFreeFenceOwnStreamEvents);
  EXPECT_TRUE(config.deferredFreeFenceScopesTrackOnly);
  EXPECT_TRUE(config.deferredFreeFencePoisonOnFree);
  config.initialize(
      {{CudfConfig::kCudfDeferredFreeFenceScopeOperators,
        "local_partition,partitioned_output"}});
  EXPECT_EQ(
      config.deferredFreeFenceScopeOperators,
      "local_partition,partitioned_output");
  config.initialize({{CudfConfig::kCudfDeferredFreeFenceScopeOperators, ""}});
  EXPECT_TRUE(config.deferredFreeFenceScopeOperators.empty());
  VELOX_ASSERT_USER_THROW(
      config.initialize(
          {{CudfConfig::kCudfDeferredFreeFenceScopeOperators,
            "filter_project,hash_join"}}),
      "unknown operator 'hash_join'");
  EXPECT_TRUE(config.deferredFreeFenceScopeOperators.empty());
  EXPECT_ANY_THROW(config.initialize(
      {{CudfConfig::kCudfDeferredFreeFenceSameStreamScopes, "sometimes"}}));
  EXPECT_FALSE(config.deferredFreeFenceSameStreamScopes);
}

TEST(ConfigTest, exchangeCompressionCudaIpcOptIn) {
  CudfConfig config;
  config.initialize(
      {{CudfConfig::kUcxExchangeCompressionAllowCudaIpc, "true"}});
  EXPECT_TRUE(config.exchangeCompressionAllowCudaIpc);
  config.initialize(
      {{CudfConfig::kUcxExchangeCompressionAllowCudaIpc, "false"}});
  EXPECT_FALSE(config.exchangeCompressionAllowCudaIpc);
  EXPECT_ANY_THROW(config.initialize(
      {{CudfConfig::kUcxExchangeCompressionAllowCudaIpc, "invalid"}}));
  EXPECT_FALSE(config.exchangeCompressionAllowCudaIpc);
}

TEST(ConfigTest, rejectsInvalidExchangeAndCacheSettings) {
  auto initialize = [](const char* key, const char* value) {
    CudfConfig config;
    config.initialize({{key, value}});
  };

  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kUcxPartitionedOutputBatchRows, "-1"),
      "must not be negative");
  // Patch 99-batching: 0 is "off", a negative cap is an error like the rows.
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kUcxPartitionedOutputBatchBytes, "-1"),
      "must not be negative");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kUcxExchangeCompressionPipelineThreads, "0"),
      "must be greater than zero");
  // Patch 99d: a percentage.
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfDeviceMemoryLimitPercent, "101"),
      "must be between 0 and 100");
  // Patch 99e: 0 is "all through the pool", a negative threshold an error.
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfManagedFailoverDirectBytes, "-1"),
      "must not be negative");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfStreamPoolWaitMaxMs, "-1"),
      "must not be negative"); // Patch 105
  // Patch 151: 0 holds rows up to the batch targets from the first row.
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfScanHostBatchFirstRows, "-1"),
      "cudf.scan_host_batch_first_rows must not be negative");
  // Patch 147: the largest cached block is between the smallest block and
  // 1 GiB; the caps and the idle time may be 0 (nothing is kept, no stream is
  // trimmed) but not negative; the switch is a bool.
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfDeviceAllocCacheMaxBlockBytes, "255"),
      "cudf.device_alloc_cache_max_block_bytes must be at least 256");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfDeviceAllocCacheMaxBlockBytes, "1073741825"),
      "cudf.device_alloc_cache_max_block_bytes must be at most 1 GiB");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfDeviceAllocCacheStreamBytes, "-1"),
      "cudf.device_alloc_cache_stream_bytes must not be negative");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfDeviceAllocCacheTotalBytes, "-1"),
      "cudf.device_alloc_cache_total_bytes must not be negative");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfDeviceAllocCacheIdleMs, "-1"),
      "cudf.device_alloc_cache_idle_ms must not be negative");
  EXPECT_ANY_THROW(
      initialize(CudfConfig::kCudfDeviceAllocCacheEnabled, "sometimes"));
  {
    CudfConfig config;
    config.initialize(
        {{CudfConfig::kCudfDeviceAllocCacheStreamBytes, "0"},
         {CudfConfig::kCudfDeviceAllocCacheTotalBytes, "0"},
         {CudfConfig::kCudfDeviceAllocCacheIdleMs, "0"}});
    EXPECT_EQ(config.deviceAllocCacheStreamBytes, 0);
    EXPECT_EQ(config.deviceAllocCacheTotalBytes, 0);
    EXPECT_EQ(config.deviceAllocCacheIdleMs, 0);
  }
  // Patch 129: the term cap is at least one (0 would decline every rewrite,
  // which is the switch's job) and an integer.
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfSetMembershipRewriteMaxTerms, "0"),
      "cudf.set_membership_rewrite_max_terms must be at least 1");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfSetMembershipRewriteMaxTerms, "-1"),
      "cudf.set_membership_rewrite_max_terms must be at least 1");
  EXPECT_ANY_THROW(
      initialize(CudfConfig::kCudfSetMembershipRewriteMaxTerms, "many"));
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kUcxExchangeDrainTimeoutMs, "-1"),
      "must not be negative"); // Patch 107
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kUcxExchangeCompressionMinBytes, "-5"),
      "must not be negative");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kUcxExchangeCompressionSafetyMargin, "0.5"),
      "must be at least one");

  CudfConfig config;
  VELOX_ASSERT_USER_THROW(
      config.initialize(
          {{CudfConfig::kCudfCacheHostRegistrationEnabled, "true"},
           {CudfConfig::kCudfCacheHostRegistrationMaxBytes, "0"}}),
      "Cache host registration requires a positive byte limit");
}

// Patch 170: the keys of the load-aware driver limit. 0 switches the idle
// limit off and is accepted; the idle limit may be below
// cudf.max_drivers_per_pipeline. A negative limit, a query count below 1 and
// a value that is no integer are refused.
TEST(ConfigTest, loadAwareDriverLimitKeys) {
  auto initialize = [](const char* key, const char* value) {
    CudfConfig config;
    config.initialize({{key, value}});
  };

  {
    CudfConfig config;
    config.initialize(
        {{CudfConfig::kCudfMaxDriversPerPipeline, "8"},
         {CudfConfig::kCudfMaxDriversPerPipelineIdle, "4"},
         {CudfConfig::kCudfMaxDriversIdleQueries, "1"}});
    EXPECT_EQ(config.maxDriversPerPipeline, 8);
    EXPECT_EQ(config.maxDriversPerPipelineIdle, 4);
    EXPECT_EQ(config.maxDriversIdleQueries, 1);
    config.initialize({{CudfConfig::kCudfMaxDriversPerPipelineIdle, "0"}});
    EXPECT_EQ(config.maxDriversPerPipelineIdle, 0);
    // The other keys keep their values.
    EXPECT_EQ(config.maxDriversPerPipeline, 8);
    EXPECT_EQ(config.maxDriversIdleQueries, 1);
  }
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfMaxDriversPerPipelineIdle, "-1"),
      "cudf.max_drivers_per_pipeline_idle must not be negative");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfMaxDriversIdleQueries, "0"),
      "cudf.max_drivers_idle_queries must be at least 1");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfMaxDriversIdleQueries, "-1"),
      "cudf.max_drivers_idle_queries must be at least 1");
  EXPECT_ANY_THROW(
      initialize(CudfConfig::kCudfMaxDriversPerPipelineIdle, "many"));
  EXPECT_ANY_THROW(initialize(CudfConfig::kCudfMaxDriversIdleQueries, "1.5"));
}

TEST(ConfigTest, wxdGpuDefaultsOptIn) {
  CudfConfig config;
  config.initialize({{CudfConfig::kCudfWxdGpuDefaultsEnabled, "true"}});
  EXPECT_TRUE(config.wxdGpuDefaultsEnabled);
  // Enabling the environment profile flips no CudfConfig default; the
  // profile's property values are set explicitly by the deployment.
  EXPECT_FALSE(config.exchange);
  EXPECT_EQ(config.exchangeCompression, "none");
  EXPECT_FALSE(config.cacheHostRegistrationEnabled);
  config.initialize({{CudfConfig::kCudfWxdGpuDefaultsEnabled, "false"}});
  EXPECT_FALSE(config.wxdGpuDefaultsEnabled);
  EXPECT_ANY_THROW(
      config.initialize({{CudfConfig::kCudfWxdGpuDefaultsEnabled, "maybe"}}));
}

TEST(ConfigTest, rejectsInvalidPrestoOutputCompression) {
  auto initialize = [](const char* key, const char* value) {
    CudfConfig config;
    config.initialize({{key, value}});
  };

  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfPrestoOutputCompression, "zstd"),
      "cudf.presto_output_compression must be none or lz4, got zstd");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfPrestoOutputMinCompressionRatio, "0"),
      "cudf.presto_output_min_compression_ratio must be in (0, 1], got 0");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfPrestoOutputMinCompressionRatio, "1.5"),
      "cudf.presto_output_min_compression_ratio must be in (0, 1], got 1.5");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfPrestoOutputLz4PageBytes, "0"),
      "cudf.presto_output_lz4_page_bytes must be positive");
}

// Patch 150: cudf.presto_output_partitioned_enabled is on by default (hash
// and round-robin partitioned task outputs are partitioned and serialized on
// the GPU); false keeps them on the CPU as before Patch 150, and the key
// parses like the other bool keys. cudf.presto_output_partition_pending_bytes
// is the input gathered before one partition pass, 256 MiB by default; a
// value that is not positive is refused and leaves the setting alone.
TEST(ConfigTest, prestoOutputPartitioned) {
  CudfConfig config;
  EXPECT_TRUE(config.prestoOutputPartitionedEnabled);
  EXPECT_EQ(config.prestoOutputPartitionPendingBytes, 256LL << 20);
  config.initialize(
      {{CudfConfig::kCudfPrestoOutputPartitionedEnabled, "false"}});
  EXPECT_FALSE(config.prestoOutputPartitionedEnabled);
  config.initialize(
      {{CudfConfig::kCudfPrestoOutputPartitionedEnabled, "true"}});
  EXPECT_TRUE(config.prestoOutputPartitionedEnabled);
  EXPECT_ANY_THROW(config.initialize(
      {{CudfConfig::kCudfPrestoOutputPartitionedEnabled, "sometimes"}}));
  EXPECT_TRUE(config.prestoOutputPartitionedEnabled);
  config.initialize(
      {{CudfConfig::kCudfPrestoOutputPartitionPendingBytes, "1048576"}});
  EXPECT_EQ(config.prestoOutputPartitionPendingBytes, 1LL << 20);
  VELOX_ASSERT_USER_THROW(
      config.initialize(
          {{CudfConfig::kCudfPrestoOutputPartitionPendingBytes, "0"}}),
      "cudf.presto_output_partition_pending_bytes must be positive");
  EXPECT_EQ(config.prestoOutputPartitionPendingBytes, 1LL << 20);
}

// Patch 99-batching: renamed from rejectsNonPositiveBatchConcatTargets, as 0
// bytes is now accepted (byte target off, rows only).
TEST(ConfigTest, validatesBatchConcatTargets) {
  auto initialize = [](const char* key, const char* value) {
    CudfConfig config;
    config.initialize({{key, value}});
  };

  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfBatchSizeMinThreshold, "0"),
      "cuDF BatchConcat minimum row target must be positive");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfBatchSizeMinThreshold, "-5"),
      "cuDF BatchConcat minimum row target must be positive");
  {
    CudfConfig config;
    config.initialize({{CudfConfig::kCudfBatchSizeMinBytes, "0"}});
    ASSERT_TRUE(config.batchSizeMinBytes.has_value());
    EXPECT_EQ(config.batchSizeMinBytes.value(), 0u);
  }
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfBatchSizeMinBytes, "-1"),
      "cuDF BatchConcat minimum byte target must be a non-negative integer "
      "(0 turns it off): -1");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfBatchSizeMinBytes, "many"),
      "cuDF BatchConcat minimum byte target must be a non-negative integer "
      "(0 turns it off): many");
  // The pressure fraction: 0 (off) and 1 (always) are valid, outside is not.
  for (const char* fraction : {"0", "1", "0.35"}) {
    CudfConfig config;
    config.initialize({{CudfConfig::kCudfBatchFlushFreeFraction, fraction}});
    EXPECT_DOUBLE_EQ(config.batchFlushFreeFraction, std::stod(fraction));
  }
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfBatchFlushFreeFraction, "1.5"),
      "cudf.batch_flush_free_fraction must be in [0, 1]");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfBatchFlushFreeFraction, "-0.1"),
      "cudf.batch_flush_free_fraction must be in [0, 1]");
}

// Patch 125: the exchange-fed concat's keys. 0 rows is "inherit
// cudf.batch_size_min_threshold" and 0 bytes is "rows only", so both are
// accepted; a negative value, or a row target no cudf::size_type holds, is
// a user error that names the key.
TEST(ConfigTest, validatesExchangeBatchConcatTargets) {
  auto initialize = [](const char* key, const char* value) {
    CudfConfig config;
    config.initialize({{key, value}});
  };

  {
    CudfConfig config;
    config.initialize(
        {{CudfConfig::kCudfExchangeBatchConcatRows, "0"},
         {CudfConfig::kCudfExchangeBatchConcatBytes, "0"},
         {CudfConfig::kCudfExchangeBatchConcatEnabled, "false"}});
    EXPECT_EQ(config.exchangeBatchConcatRows, 0);
    EXPECT_EQ(config.exchangeBatchConcatBytes, 0);
    EXPECT_FALSE(config.exchangeBatchConcatEnabled);
    config.initialize(
        {{CudfConfig::kCudfExchangeBatchConcatRows, "2147483647"},
         {CudfConfig::kCudfExchangeBatchConcatEnabled, "true"}});
    EXPECT_EQ(config.exchangeBatchConcatRows, 2'147'483'647);
    EXPECT_TRUE(config.exchangeBatchConcatEnabled);
  }
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfExchangeBatchConcatRows, "-1"),
      "cudf.exchange_batch_concat_rows must not be negative");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfExchangeBatchConcatRows, "2147483648"),
      "cudf.exchange_batch_concat_rows must fit a cudf::size_type");
  VELOX_ASSERT_USER_THROW(
      initialize(CudfConfig::kCudfExchangeBatchConcatBytes, "-1"),
      "cudf.exchange_batch_concat_bytes must not be negative");
  EXPECT_ANY_THROW(
      initialize(CudfConfig::kCudfExchangeBatchConcatEnabled, "maybe"));
}

} // namespace facebook::velox::cudf_velox::test
