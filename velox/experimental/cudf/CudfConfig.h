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

#include <cudf/types.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>

namespace facebook::velox::cudf_velox {

struct CudfConfig {
  /// Keys used by the initialize() method.
  static constexpr const char* kCudfEnabled{"cudf.enabled"};
  static constexpr const char* kCudfDebugEnabled{"cudf.debug_enabled"};
  static constexpr const char* kCudfMemoryResource{"cudf.memory_resource"};
  static constexpr const char* kCudfMemoryPercent{"cudf.memory_percent"};
  static constexpr const char* kCudfDeviceAllocRetryMaxMs{
      "cudf.device_alloc_retry_max_ms"};
  static constexpr const char* kCudfMemoryStatisticsEnabled{
      "cudf.memory_statistics_enabled"};
  static constexpr const char* kCudfOperatorCloseSyncsStreams{
      "cudf.operator_close_syncs_streams"};
  static constexpr const char* kCudfFunctionNamePrefix{
      "cudf.function_name_prefix"};
  static constexpr const char* kCudfAstExpressionEnabled{
      "cudf.ast_expression_enabled"};
  static constexpr const char* kCudfAstExpressionPriority{
      "cudf.ast_expression_priority"};
  static constexpr const char* kCudfJitExpressionEnabled{
      "cudf.jit_expression_enabled"};
  static constexpr const char* kCudfJitExpressionPriority{
      "cudf.jit_expression_priority"};
  static constexpr const char* kCudfOutputMr{"cudf.output_mr"};
  static constexpr const char* kCudfHostToDeviceStagingEnabled{
      "cudf.host_to_device_staging_enabled"};
  static constexpr const char* kCudfHostToDeviceStagingWindowBytes{
      "cudf.host_to_device_staging_window_bytes"};
  static constexpr const char* kCudfHostToDeviceStagingPackThreads{
      "cudf.host_to_device_staging_pack_threads"};
  static constexpr const char* kCudfHostToDeviceStagingWindowSets{
      "cudf.host_to_device_staging_window_sets"};
  static constexpr const char* kCudfCacheHostRegistrationEnabled{
      "cudf.cache_host_registration_enabled"};
  static constexpr const char* kCudfCacheHostRegistrationMaxBytes{
      "cudf.cache_host_registration_max_bytes"};
  static constexpr const char* kCudfAllowCpuFallback{"cudf.allow_cpu_fallback"};
  static constexpr const char* kCudfLogFallback{"cudf.log_fallback"};
  static constexpr const char* kCudfJoinFilterVarcharCastEnabled{
      "cudf.join_filter_varchar_cast_enabled"};
  static constexpr const char* kCudfVarcharCastLenientInfNanEnabled{
      "cudf.varchar_cast_lenient_inf_nan_enabled"};
  static constexpr const char* kCudfBatchSizeMinThreshold{
      "cudf.batch_size_min_threshold"};
  static constexpr const char* kCudfBatchSizeMinBytes{
      "cudf.batch_size_min_bytes"};
  static constexpr const char* kCudfBatchSizeMaxThreshold{
      "cudf.batch_size_max_threshold"};
  static constexpr const char* kCudfBatchFlushFreeFraction{
      "cudf.batch_flush_free_fraction"};
  static constexpr const char* kCudfJoinMaxPairsPerBatch{
      "cudf.join_max_pairs_per_batch"};
  static constexpr const char* kCudfJoinOutputBatchBytes{
      "cudf.join_output_batch_bytes"};
  static constexpr const char* kCudfDistinctCompactionBytes{
      "cudf.distinct_compaction_bytes"};
  static constexpr const char* kCudfDistinctSpillMaxBytes{
      "cudf.distinct_spill_max_bytes"};
  static constexpr const char* kCudfDistinctFinalDirectMaxBytes{
      "cudf.distinct_final_direct_max_bytes"};
  static constexpr const char* kCudfScanMemoryWaitFraction{
      "cudf.scan_memory_wait_fraction"};
  static constexpr const char* kCudfScanMaxConcurrentChunks{
      "cudf.scan_max_concurrent_chunks"};
  static constexpr const char* kCudfScanMemoryBudgetFraction{
      "cudf.scan_memory_budget_fraction"};
  static constexpr const char* kCudfScanMemoryWaitMaxMs{
      "cudf.scan_memory_wait_max_ms"};
  static constexpr const char* kCudfScanAdaptiveChunkThresholdBytes{
      "cudf.scan_adaptive_chunk_threshold_bytes"};
  static constexpr const char* kCudfScanAdaptiveChunkBytes{
      "cudf.scan_adaptive_chunk_bytes"};
  static constexpr const char* kCudfScanAdaptivePassBytes{
      "cudf.scan_adaptive_pass_bytes"};
  static constexpr const char* kCudfScanReserveMaxBytes{
      "cudf.scan_reserve_max_bytes"};
  static constexpr const char* kCudfScanSmallReadBytes{
      "cudf.scan_small_read_bytes"};
  /// Patch 155: see maxDriversPerPipeline.
  static constexpr const char* kCudfMaxDriversPerPipeline{
      "cudf.max_drivers_per_pipeline"};
  /// Patch 170: see maxDriversPerPipelineIdle and maxDriversIdleQueries.
  static constexpr const char* kCudfMaxDriversPerPipelineIdle{
      "cudf.max_drivers_per_pipeline_idle"};
  static constexpr const char* kCudfMaxDriversIdleQueries{
      "cudf.max_drivers_idle_queries"};
  static constexpr const char* kCudfLocalExchangeConsumerMaxDrivers{
      "cudf.local_exchange_consumer_max_drivers"};
  static constexpr const char* kCudfHostToGpuBatchRows{
      "cudf.host_to_gpu_batch_rows"};
  static constexpr const char* kCudfHostToGpuBatchBytes{
      "cudf.host_to_gpu_batch_bytes"};
  /// Patch 151: see scanHostBatchFirstRows.
  static constexpr const char* kCudfScanHostBatchFirstRows{
      "cudf.scan_host_batch_first_rows"};
  static constexpr const char* kCudfScanHostDirectPackEnabled{
      "cudf.scan_host_direct_pack_enabled"};
  static constexpr const char* kCudfCudaDeviceSchedule{
      "cudf.cuda_device_schedule"};
  /// Patch 167: see streamWait and the fields after it.
  static constexpr const char* kCudfStreamWait{"cudf.stream_wait"};
  static constexpr const char* kCudfStreamWaitSpinMicros{
      "cudf.stream_wait_spin_us"};
  static constexpr const char* kCudfStreamWaitSleepMicros{
      "cudf.stream_wait_sleep_us"};
  static constexpr const char* kCudfStreamWaitMaxSleepMicros{
      "cudf.stream_wait_max_sleep_us"};
  static constexpr const char* kCudfJoinBuildDropNullKeys{
      "cudf.join_build_drop_null_keys"};
  static constexpr const char* kCudfJoinBuildLocalPartitionPassThrough{
      "cudf.join_build_local_partition_pass_through"};
  static constexpr const char* kCudfJoinHostDropNullKeys{
      "cudf.join_host_drop_null_keys"};
  static constexpr const char* kCudfJoinProbeDropNullKeys{
      "cudf.join_probe_drop_null_keys"};
  static constexpr const char* kCudfScanStringChunkMinRows{
      "cudf.scan_string_chunk_min_rows"};
  /// Patch 118: see unnestEnabled.
  static constexpr const char* kCudfUnnestEnabled{"cudf.unnest_enabled"};
  /// Patch 117: see scanSharedResultMaxBytes.
  static constexpr const char* kCudfScanSharedResultMaxBytes{
      "cudf.scan_shared_result_max_bytes"};
  static constexpr const char* kCudfScanSharedResultTotalBytes{
      "cudf.scan_shared_result_total_bytes"};
  static constexpr const char* kCudfScanSharedResultTtlMs{
      "cudf.scan_shared_result_ttl_ms"};
  static constexpr const char* kCudfScanSharedResultWaitMs{
      "cudf.scan_shared_result_wait_ms"};
  /// Patch 103: see lambdaFunctionsEnabled.
  static constexpr const char* kCudfLambdaFunctionsEnabled{
      "cudf.lambda_functions_enabled"};
  /// Patch 109b: see tryEnabled.
  static constexpr const char* kCudfTryEnabled{"cudf.try_enabled"};
  /// Patch 121: see iso8601LenientEnabled.
  static constexpr const char* kCudfIso8601LenientEnabled{
      "cudf.iso8601_lenient_enabled"};
  /// Patch 128: see integerRangeAnalysisEnabled.
  static constexpr const char* kCudfIntegerRangeAnalysisEnabled{
      "cudf.integer_range_analysis_enabled"};
  /// Patch 129: see setMembershipRewritesEnabled.
  static constexpr const char* kCudfSetMembershipRewritesEnabled{
      "cudf.set_membership_rewrites_enabled"};
  /// Patch 130: see hashingFunctionsEnabled.
  static constexpr const char* kCudfHashingFunctionsEnabled{
      "cudf.hashing_functions_enabled"};
  /// Patch 131: see doubleToVarcharCastEnabled.
  static constexpr const char* kCudfDoubleToVarcharCastEnabled{
      "cudf.double_to_varchar_cast_enabled"};
  /// Patch 131: see regexpExtractAllEnabled.
  static constexpr const char* kCudfRegexpExtractAllEnabled{
      "cudf.regexp_extract_all_enabled"};
  /// Patch 131: see tryCastToTimestampWithTimeZoneRewriteEnabled.
  static constexpr const char*
      kCudfTryCastToTimestampWithTimeZoneRewriteEnabled{
          "cudf.try_cast_to_timestamp_with_time_zone_rewrite_enabled"};
  /// Patch 131: see mapSubscriptRewriteEnabled.
  static constexpr const char* kCudfMapSubscriptRewriteEnabled{
      "cudf.map_subscript_rewrite_enabled"};
  /// Patch 131: see regexClassEscapedHyphenEnabled.
  static constexpr const char* kCudfRegexClassEscapedHyphenEnabled{
      "cudf.regex_class_escaped_hyphen_enabled"};
  static constexpr const char* kCudfConcatOptimizationEnabled{
      "cudf.concat_optimization_enabled"};
  static constexpr const char* kCudfStreamingGroupbyEnabled{
      "cudf.streaming_groupby_enabled"};
  static constexpr const char* kCudfStreamingGroupbyCapacityMultiplier{
      "cudf.streaming_groupby_capacity_multiplier"};
  static constexpr const char* kCudfTimestampUnit{"cudf.timestamp_unit"};
  static constexpr const char* kUcxExchange{"cudf.exchange"};
  static constexpr const char* kUcxxErrorHandling{"ucxx.error_handling"};
  static constexpr const char* kUcxIntraNodeExchange{
      "cudf.intra_node_exchange"};
  static constexpr const char* kUcxxBlockingProgress{"ucxx.blocking_progress"};
  static constexpr const char* kUcxExchangeLogLevel{"cudf.exchange_log_level"};
  static constexpr const char* kUcxPartitionedOutputBatchRows{
      "cudf.partitioned_output_batch_rows"};
  static constexpr const char* kUcxPartitionedOutputBatchBytes{
      "cudf.partitioned_output_batch_bytes"};
  static constexpr const char* kCudfExchangeOutputBatchRows{
      "cudf.exchange_output_batch_rows"};
  static constexpr const char* kCudfExchangeOutputBatchBytes{
      "cudf.exchange_output_batch_bytes"};
  /// Patch 125: see exchangeBatchConcatEnabled, exchangeBatchConcatRows and
  /// exchangeBatchConcatBytes.
  static constexpr const char* kCudfExchangeBatchConcatEnabled{
      "cudf.exchange_batch_concat_enabled"};
  static constexpr const char* kCudfExchangeBatchConcatRows{
      "cudf.exchange_batch_concat_rows"};
  static constexpr const char* kCudfExchangeBatchConcatBytes{
      "cudf.exchange_batch_concat_bytes"};
  /// Patch 152: see prestoExchangeGpuDecodeEnabled.
  static constexpr const char* kCudfPrestoExchangeGpuDecodeEnabled{
      "cudf.presto_exchange_gpu_decode_enabled"};
  /// Patch 162: see prestoExchangePinnedStagingBytes.
  static constexpr const char* kCudfPrestoExchangePinnedStagingBytes{
      "cudf.presto_exchange_pinned_staging_bytes"};
  static constexpr const char* kUcxExchangeStallTimeoutS{
      "cudf.exchange_stall_timeout_s"};
  static constexpr const char* kUcxExchangeDrainTimeoutMs{
      "cudf.exchange_drain_timeout_ms"};
  static constexpr const char* kUcxExchangeServerStallTimeoutMs{
      "cudf.exchange_server_stall_timeout_ms"};
  static constexpr const char* kUcxExchangeDrainOnClose{
      "cudf.exchange_drain_on_close"};
  static constexpr const char* kUcxExchangeCompression{
      "cudf.exchange_compression"};
  static constexpr const char* kUcxExchangeCompressionPipeline{
      "cudf.exchange_compression_pipeline"};
  static constexpr const char* kUcxExchangePageValidation{
      "cudf.exchange_page_validation"};
  static constexpr const char* kCudfAsyncPoolIdleTrimEnabled{
      "cudf.async_pool_idle_trim_enabled"};
  static constexpr const char* kCudfAsyncPoolReleaseThresholdPercent{
      "cudf.async_pool_release_threshold_percent"};
  static constexpr const char* kCudfStreamPoolPregrowEnabled{
      "cudf.stream_pool_pregrow_enabled"};
  static constexpr const char* kCudfStreamPoolWaitMaxMs{
      "cudf.stream_pool_wait_max_ms"};
  /// Patch 149: see streamPoolSize.
  static constexpr const char* kCudfStreamPoolSize{"cudf.stream_pool_size"};
  /// Patch 154: see pinnedPoolBytes.
  static constexpr const char* kCudfPinnedPoolBytes{"cudf.pinned_pool_bytes"};
  /// Patch 129: see setMembershipRewriteMaxTerms.
  static constexpr const char* kCudfSetMembershipRewriteMaxTerms{
      "cudf.set_membership_rewrite_max_terms"};
  /// Patch 145: see inListSetMembershipMinSize.
  static constexpr const char* kCudfInListSetMembershipMinSize{
      "cudf.in_list_set_membership_min_size"};
  static constexpr const char* kCudfDeferredFreeFence{
      "cudf.deferred_free_fence"};
  static constexpr const char* kCudfDeferredFreeFenceBatchCount{
      "cudf.deferred_free_fence_batch_count"};
  static constexpr const char* kCudfDeferredFreeFenceBatchBytes{
      "cudf.deferred_free_fence_batch_bytes"};
  /// Patch 127: see deferredFreeFenceSameStreamScopes and the fields after
  /// it.
  static constexpr const char* kCudfDeferredFreeFenceSameStreamScopes{
      "cudf.deferred_free_fence_same_stream_scopes"};
  static constexpr const char* kCudfDeferredFreeFenceScopeOperators{
      "cudf.deferred_free_fence_scope_operators"};
  static constexpr const char* kCudfDeferredFreeFenceLargeFreeAlone{
      "cudf.deferred_free_fence_large_free_alone"};
  static constexpr const char* kCudfDeferredFreeFenceOwnStreamEvents{
      "cudf.deferred_free_fence_own_stream_events"};
  static constexpr const char* kCudfDeferredFreeFenceScopesTrackOnly{
      "cudf.deferred_free_fence_scopes_track_only"};
  static constexpr const char* kCudfDeferredFreeFencePoisonOnFree{
      "cudf.deferred_free_fence_poison_on_free"};
  static constexpr const char* kCudfManagedFailoverEnabled{
      "cudf.managed_failover_enabled"};
  static constexpr const char* kCudfManagedFailoverWaitMs{
      "cudf.managed_failover_wait_ms"};
  static constexpr const char* kCudfManagedFailoverImmediateBytes{
      "cudf.managed_failover_immediate_bytes"};
  static constexpr const char* kCudfManagedFailoverMaxBytes{
      "cudf.managed_failover_max_bytes"};
  /// Patch 99d: see deviceMemoryLimitPercent.
  static constexpr const char* kCudfDeviceMemoryLimitPercent{
      "cudf.device_memory_limit_percent"};
  static constexpr const char* kCudfManagedFailoverPreferredLocation{
      "cudf.managed_failover_preferred_location"};
  /// Patch 99e: see managedFailoverDirectBytes.
  static constexpr const char* kCudfManagedFailoverDirectBytes{
      "cudf.managed_failover_direct_bytes"};
  /// Patch 147: see deviceAllocCacheEnabled and the fields after it.
  static constexpr const char* kCudfDeviceAllocCacheEnabled{
      "cudf.device_alloc_cache_enabled"};
  static constexpr const char* kCudfDeviceAllocCacheMaxBlockBytes{
      "cudf.device_alloc_cache_max_block_bytes"};
  static constexpr const char* kCudfDeviceAllocCacheStreamBytes{
      "cudf.device_alloc_cache_stream_bytes"};
  static constexpr const char* kCudfDeviceAllocCacheTotalBytes{
      "cudf.device_alloc_cache_total_bytes"};
  static constexpr const char* kCudfDeviceAllocCacheIdleMs{
      "cudf.device_alloc_cache_idle_ms"};
  /// Patch 102-lambdas: see lambdaMaxExplodedElements and
  /// lambdaMaxExplodedBytes.
  static constexpr const char* kCudfLambdaMaxExplodedElements{
      "cudf.lambda_max_exploded_elements"};
  static constexpr const char* kCudfLambdaMaxExplodedBytes{
      "cudf.lambda_max_exploded_bytes"};
  /// Patch 113: see constantArrayGatherEnabled.
  static constexpr const char* kCudfConstantArrayGatherEnabled{
      "cudf.constant_array_gather_enabled"};
  /// Patch 123: see lookupCaseEnabled.
  static constexpr const char* kCudfLookupCaseEnabled{
      "cudf.lookup_case_enabled"};
  /// Patch 124: see firstMatchCaseEnabled and firstMatchCaseCseEnabled.
  static constexpr const char* kCudfFirstMatchCaseEnabled{
      "cudf.first_match_case_enabled"};
  static constexpr const char* kCudfFirstMatchCaseCseEnabled{
      "cudf.first_match_case_cse_enabled"};
  /// Patch 126: see scanRemainingFilterCastsEnabled.
  static constexpr const char* kCudfScanRemainingFilterCastsEnabled{
      "cudf.scan_remaining_filter_casts_enabled"};
  static constexpr const char* kUcxExchangeCompressionPipelineThreads{
      "cudf.exchange_compression_pipeline_threads"};
  static constexpr const char* kUcxExchangeCompressionMinBytes{
      "cudf.exchange_compression_min_bytes"};
  static constexpr const char* kUcxExchangeCompressionSafetyMargin{
      "cudf.exchange_compression_safety_margin"};
  static constexpr const char* kUcxExchangeCompressionAllowCudaIpc{
      "cudf.exchange_compression_allow_cuda_ipc"};
  static constexpr const char* kCudfWxdGpuDefaultsEnabled{
      "cudf.wxd_gpu_defaults_enabled"};
  static constexpr const char* kCudfPrestoOutputEnabled{
      "cudf.presto_output_enabled"};
  static constexpr const char* kCudfPrestoOutputPageBytes{
      "cudf.presto_output_page_bytes"};
  static constexpr const char* kCudfPrestoOutputCompression{
      "cudf.presto_output_compression"};
  static constexpr const char* kCudfPrestoOutputMinCompressionRatio{
      "cudf.presto_output_min_compression_ratio"};
  static constexpr const char* kCudfPrestoOutputLz4PageBytes{
      "cudf.presto_output_lz4_page_bytes"};
  static constexpr const char* kCudfPrestoOutputPartitionedEnabled{
      "cudf.presto_output_partitioned_enabled"};
  static constexpr const char* kCudfPrestoOutputPartitionPendingBytes{
      "cudf.presto_output_partition_pending_bytes"};
  /// Query session configs for the cuDF Operators.
  static constexpr const char* kCudfTopNBatchSize{"cudf.topk_batch_size"};

  /// Singleton CudfConfig instance.
  /// Clients must set the configs below before invoking registerCudf().
  static CudfConfig& getInstance();

  /// Initialize from a map with the above keys.
  void initialize(std::unordered_map<std::string, std::string>&&);

  /// Enable cudf by default.
  /// Clients can disable here and enable it via the QueryConfig as well.
  bool enabled{true};

  /// Enable debug printing.
  bool debugEnabled{false};

  /// Allow fallback to CPU operators if GPU operator replacement fails.
  bool allowCpuFallback{true};

  /// Enable GPU exchange operators (UcxExchange / UcxPartitionedOutput). This
  /// is a capability, not a request: it is read once at registerCudf() to
  /// decide whether the UCX transports are registered in this process at all.
  /// Which transport a given edge uses is named per node in the plan, so
  /// different edges of one plan may differ. Naming a transport nothing
  /// registered -- kUcx while this is false, or on a worker built without the
  /// UCX exchange -- is a user error from exec::Task, never a silent fallback.
  bool exchange{false};

  /// Whether to enable error handling in UCXX endpoints.
  bool ucxxErrorHandling{true};

  /// Whether intra-node exchange optimization is enabled.
  bool intraNodeExchange{false};

  /// Whether the UCX worker is set up for UCXX blocking progress mode: the
  /// wakeup feature on the context plus an epoll file descriptor on the worker,
  /// which is also what lets enqueueing work signal it. False creates a
  /// tag/active-message-only worker that the progress loop polls.
  ///
  /// Requesting a feature the fabric cannot provide removes that transport from
  /// UCX's selection instead of failing, so setting this on a fabric without
  /// wakeup support silently costs RDMA. Tested with this and
  /// kUcxxErrorHandling both true on InfiniBand / A100, and both false on AWS
  /// SRD, which supports neither and otherwise stops using RDMA.
  bool ucxxBlockingProgress{true};

  /// VLOG level for ucx-exchange source files.
  int32_t exchangeLogLevel{0};

  /// Minimum number of rows to accumulate in UCX partitioned output before
  /// flushing. Small inputs are buffered and concatenated when this threshold
  /// is reached, avoiding pathologically small exchange chunks. Set to 0 to
  /// disable accumulation. Patch 99-batching: the byte cap below flushes
  /// earlier when it is reached first.
  int64_t partitionedOutputBatchRows{10'000};

  /// Patch 99-batching: estimated device bytes (CudfVector::estimateFlatSize)
  /// of the inputs pending in UCX partitioned output at which they are
  /// flushed, whichever of this and partitionedOutputBatchRows is reached
  /// first. 0 turns the byte cap off (the rows alone decide, as before). The
  /// rows-only target let 10M rows of long strings, 5 to 20 GB of device
  /// memory, pend per driver, and the flush then needed about three times
  /// that: the concatenate, the hash partition's copy and the packs. Patch
  /// 99: 512 MiB, matching CudfBatchConcat::kDefaultTargetBytes, the value
  /// the box measured (the pin cudf.batch_size_min_bytes=536870912 made 19
  /// of the 20 out-of-memory telemetry queries finish, and the second full
  /// pass over 800+ telemetry queries with it ran at a median wall ratio of
  /// 1.026 against the previous 10M-row batches). At the worker's 10M-row
  /// target, tables narrower than about 54 B per row still flush by rows,
  /// 14 BIGINT columns reach the cap at about 4.8M rows and long-string
  /// tables flush at 0.25M to 1M rows. Independently of both targets, the
  /// pending inputs are flushed as they arrive while less than
  /// batchFlushFreeFraction of the device memory is free. A session may
  /// override it under the same key.
  int64_t partitionedOutputBatchBytes{536'870'912};

  /// Patch 122: a UcxExchange operator hands on the pages its driver finds
  /// already received as one batch of up to this many rows (and of up to
  /// exchangeOutputBatchBytes of device data), merged with one
  /// cudf::concatenate. It never waits for a page that has not arrived, so
  /// the pipelining of the producer's pages is kept. The producer flushes
  /// pages of partitionedOutputBatchRows (10k) rows and partitions them per
  /// destination: after a selective scan a page carries a few thousand rows,
  /// and every GPU operator downstream ran hundreds of small cuDF calls per
  /// page at about a millisecond of host time each (G02463: 149 s of
  /// CudfFilterProject wall over 32 drivers for 1.3M rows, the GPU 4% busy).
  /// A larger producer target does not help: with 32 producer drivers and 8
  /// destinations the pages of a 1.3M-row shuffle stay at ~5k rows, because
  /// a producer driver that holds fewer rows than the target flushes once,
  /// at its end of input, and that one flush is cut into one page per
  /// destination (Patch 125 names this structural reason; the claim that
  /// stood here before, that the wide queries lose their pipelining under a
  /// larger target, rested on a mis-set run). A batch never exceeds the
  /// targets unless a single page does (that page goes out alone, uncopied);
  /// a merge holds the pages and the merged table at once, about twice the
  /// batch's bytes, on the output memory resource. 0 hands every page on as
  /// it is.
  int64_t exchangeOutputBatchRows{200'000};
  /// Patch 122: the device bytes at which a batch of received pages stops
  /// growing, whichever of this and exchangeOutputBatchRows is reached first.
  /// 0 turns the byte cap off (the rows alone decide), as for
  /// partitionedOutputBatchBytes. 256 MiB.
  int64_t exchangeOutputBatchBytes{256LL << 20};

  /// Patch 125: CompileState::compile() splices a CudfBatchConcat behind an
  /// exchange source that emits device batches (a UcxExchange on a plain
  /// exchange node, or the kept LocalExchange of a CudfLocalPartition) when
  /// the next operator is a GPU FilterProject or Unnest and no Limit follows
  /// in the pipeline, so that the projection receives the exchange's stream
  /// as whole batches: one per consumer driver at the pinned targets. The
  /// pages behind such a projection are small for a structural reason the
  /// producer target cannot change: a producer driver of a selective shuffle
  /// holds a few thousand rows, far below partitionedOutputBatchRows, so it
  /// flushes once at its end of input and that flush is cut into one page
  /// per destination (ROUND_ROBIN: its rows / 8), the pages trickle in one
  /// producer flush at a time, the four drivers of a consumer task share one
  /// queue and are woken one per page, and a CudfLocalPartition partitions
  /// every input at once while LocalExchange pops one vector per call. The
  /// per-batch cost of a REGEXP_LIKE CASE chain is flat in rows (G02536 node
  /// 187: 280/245/252/275 ms per batch at 20.5k/28k/3.1k/0.54k rows), so the
  /// wall is batches x cost: 80 to 124 batches per stage today against the
  /// 32 (one per driver) of pass 2, whose CudfFromVelox behind a CPU unnest
  /// accumulated to the end of input by accident. The concat holds vectors
  /// the exchange has already dequeued, is never blocked and needs input
  /// until a target, memory pressure or the end of the stream, so the UCX
  /// and local-exchange backpressure are driven by exactly today's dequeues
  /// and the Driver parks on the exchange's future as it does now. Gated on
  /// concatOptimizationEnabled like the other two insertion sites. false
  /// restores today's operator chain byte for byte (the A/B kill switch).
  bool exchangeBatchConcatEnabled{true};
  /// Patch 125: the row target of the exchange-fed CudfBatchConcat; 0 (the
  /// default) inherits batchSizeMinThreshold (pinned to 10M on the cluster,
  /// never reached, so the batch is the driver's whole stream unless the byte
  /// target or memory pressure flushes it first; 100k rows upstream). Must
  /// fit a cudf::size_type.
  int64_t exchangeBatchConcatRows{0};
  /// Patch 125: the byte target (CudfVector::estimateFlatSize()) of the
  /// exchange-fed CudfBatchConcat, whichever of this and the row target is
  /// reached first flushes; 0 = rows only; a zero-column output has no byte
  /// target. 256 MiB, as exchangeOutputBatchBytes and half the aggregation
  /// site's default: on the 16 protocol keys an exchange-fed driver holds at
  /// most 42 MB (G02724), so this bounds a pathological case, not the
  /// measured ones. Independently of both targets, the buffered inputs are
  /// handed on one by one while less than batchFlushFreeFraction of the
  /// device memory is free.
  int64_t exchangeBatchConcatBytes{256LL << 20};
  /// Patch 152: the Presto pages a GPU pipeline receives over the HTTP
  /// exchange are decoded on the device by CudfPrestoExchange, which takes
  /// the place of exec::Exchange and the CudfFromVelox behind it: the host
  /// reads the page and block headers, verifies the checksum and decompresses,
  /// copies the pages of a batch to the device in one piece and the device
  /// builds the columns. Applies to a plain exchange (not a merge exchange)
  /// with the Presto serde whose columns all have a flat Presto encoding and
  /// whose next operator takes device batches; pages with any other encoding
  /// are deserialized on the CPU as before. A batch is
  /// hostToGpuBatchRows / hostToGpuBatchBytes large, as the CudfFromVelox it
  /// replaces. false keeps exec::Exchange + CudfFromVelox, operator for
  /// operator. Also a query config key.
  /// Patch 154: on by default (38.2 s against 41.1 s for the replay at 8
  /// queries in flight, every result right, 2026-12-02).
  bool prestoExchangeGpuDecodeEnabled{true};
  /// Patch 162: CudfPrestoExchange gathers the page bodies of a batch in
  /// pinned host memory, so that the one host-to-device copy of the batch is
  /// a transfer the device makes on its own. From pageable memory the CUDA
  /// driver first copies the bytes on the calling thread: 2.5 % of a worker's
  /// CPU, and 1.1 % more for the first touches of a buffer that large (perf,
  /// 16 queries in flight, 2026-12-03). The value is the size of the region
  /// all exchange operators of the process share for the batches they are
  /// decoding (ExchangeStagingArena): pinned once, by the first batch, never
  /// grown and not taken from cuDF's pinned pool. A batch that finds no room
  /// in it is gathered in the operator's memory pool, as every batch was. 0:
  /// no region. As a query config key, 0 keeps the batches of the query out
  /// of the region; any other value leaves them in.
  int64_t prestoExchangePinnedStagingBytes{int64_t{2} << 30};

  /// Seconds a UcxExchange operator waits for a page, or for the end of the
  /// stream, before it fails its task with the state of every source it reads
  /// from, naming the producer that never answered. 0 disables the check. A
  /// producer that is alive but slow to emit its first page counts as stalled
  /// too, so set this well above the longest legitimate gap between pages of
  /// the workload: it turns a hang into a diagnosable failure, not a retry.
  int32_t exchangeStallTimeoutS{0};

  /// A UCX exchange source closed before the end of its stream (its task
  /// failed, was aborted or finished early) keeps matching the producer's
  /// sends with receives that take nothing until the stream ends, so that the
  /// page send the producer has in flight for it completes and the page's
  /// device buffer is released. A UCX tag send cannot be cancelled by its
  /// sender: without the drain that page stayed allocated for the life of the
  /// worker. false restores the old behaviour, for comparison only.
  bool exchangeDrainOnClose{true};
  /// Patch 107: a drain that waits for the producer's metadata or handshake
  /// longer than this (checked by the communicator's 60 s heartbeat) is ended
  /// by cancelling its host-side receive; 0 keeps waiting for the endpoint to
  /// close. The producers of a failed query are gone, and their consumers'
  /// drains otherwise last 271 to 711 s (2026-11-09).
  int64_t exchangeDrainTimeoutMs{60'000};
  /// Patch 111: an exchange server waiting for data longer than this from a
  /// producer that has ended (or a placeholder queue nobody initializes) ends
  /// the wait by removing the queue (checked by the 60 s heartbeat); 0 off.
  int64_t exchangeServerStallTimeoutMs{60'000};

  /// GPU codec for the UCX exchange payload. "none" sends the raw device
  /// buffers. "column-adaptive" runs the same per-column codec as "column",
  /// but uses fused real encode/send/decode samples to bypass work for query
  /// stages where it does not pay. "column-adaptive-freq-pfor-min128"
  /// additionally enables dictionary-PFOR, frequency-PFOR, and
  /// delta-frequency-PFOR candidates for numeric regions of at least 128 MiB.
  /// Non-adaptive and legacy policy names remain available for controlled
  /// comparisons. See velox/experimental/ucx-exchange/COMPRESSION.md.
  std::string exchangeCompression{"none"};

  /// Run exchange compression/decompression away from the single UCXX
  /// communicator thread so transport progress can overlap the GPU codec.
  /// Disabled by default to preserve the synchronous baseline for A/B testing.
  bool exchangeCompressionPipeline{false};
  /// Patch 88b: every received exchange page is checked (columns inside the
  /// buffer, string and list offsets in range) before it is materialised;
  /// a corrupt page fails the query with its identity instead of faulting a
  /// worker. A few small device-to-host reads and one stream sync per page.
  bool exchangePageValidation{true};
  /// Patch 92: the idle trimmer of the async pool (patch 71) can be switched
  /// off. A trim unmaps the pool's free pages, so a kernel still reading a
  /// buffer that was freed too early faults (Xid 13) instead of reading stale
  /// memory; switching the trimmer off tells the two apart (experiment D2,
  /// 2026-11-08) at the price of a pool that keeps what it once reserved.
  bool asyncPoolIdleTrimEnabled{true};
  /// Patch 97: every stream-ordered deallocation of the device memory
  /// resources is ordered after the work queued on every stream of the cudf
  /// stream pool at the time of the free (StreamFencedResource). A kernel on
  /// another pool stream that still reads the buffer (a hand-off whose
  /// ordering was missed) finishes before the pool can hand the memory on.
  /// Mitigation and diagnostic for the 2026-11 string-gather faults; costs an
  /// event record and a stream wait per pool stream per free.
  /// Patch 149: on by default. Without it a worker with one stream per thread
  /// failed 11 of 45 queries with cudaErrorIllegalAddress (2026-12-02); with
  /// it the same run finished 45 of 45. Its cost follows the number of pool
  /// streams, see streamPoolSize.
  bool deferredFreeFence{true};
  /// Patch 115: the fence is taken once per this many frees, or once this
  /// many freed bytes are parked, whichever comes first; the parked frees are
  /// then enqueued together on a release stream behind that one fence, which
  /// waits for each buffer's own stream as of its free and for the pool
  /// streams of every thread that freed one of them (see
  /// StreamFencedResource). A count of 1 fences every free on its own, as
  /// Patch 97 did. The parked frees hold less than
  /// deferredFreeFenceBatchBytes of device memory.
  int32_t deferredFreeFenceBatchCount{256};
  int64_t deferredFreeFenceBatchBytes{268'435'456};
  /// Patch 127: an audited single-stream operator call declares its stream
  /// (StreamFencedResource::SameStreamScope), and a buffer it allocates and
  /// frees on that stream inside the call, on the same thread with no
  /// exception in flight, is freed on its own stream without the fence (the
  /// per-free event record and wait pair cost 1.2-1.7x of the wall time on
  /// the expression-heavy telemetry queries, 2026-11-10). Every other free
  /// keeps Patch 115. False: Patch 115 byte for byte, the rollback.
  bool deferredFreeFenceSameStreamScopes{true};
  /// Patch 127: the operator calls that open a scope, comma-separated out of
  /// filter_project, table_scan, local_partition and partitioned_output (the
  /// first two have a scope site). The default stays filter_project until
  /// the table_scan arm is validated on the box; an unknown name is refused.
  std::string deferredFreeFenceScopeOperators{"filter_project"};
  /// Patch 127: a free of deferredFreeFenceBatchBytes or more is released on
  /// its own (its own stream's event, the freeing thread's pool streams, one
  /// free) and leaves the parked frees of other threads to the count cap,
  /// instead of dragging them, and their threads' fences, with it.
  bool deferredFreeFenceLargeFreeAlone{true};
  /// Patch 159: a parked free on one of the pool streams of the thread that
  /// frees records no event of its own. The release of its batch orders the
  /// frees behind every pool stream of that thread as of the release, which
  /// is later than the free, so the event added nothing; cudaEventRecord
  /// takes the CUDA driver's lock exclusively, and at 8 queries in flight
  /// nine driver threads at a time waited for that lock (2026-12-02). True:
  /// one event per parked free, as before.
  bool deferredFreeFenceOwnStreamEvents{false};
  /// Patch 127: count what the scopes would exempt but fence everything (a
  /// dry run that reads the counters without changing a single free).
  bool deferredFreeFenceScopesTrackOnly{false};
  /// Patch 127, debug only: an exempt buffer is filled with 0xDD on its
  /// stream right before it is freed, so a missed ordering turns into
  /// deterministic garbage instead of a rare fault. Never in production.
  bool deferredFreeFencePoisonOnFree{false};
  /// Patch 99-failover: a device allocation the memory resource refuses with
  /// an out-of-memory is served from managed (unified) memory instead of
  /// failing the query (ManagedFailoverResource), once the calling thread's
  /// refusals have lasted managedFailoverWaitMs (the retry adaptor re-enters
  /// the failover after each of its sleeps), at once for a request of
  /// managedFailoverImmediateBytes or more and on a thread that never waits
  /// (the UCX communicator thread). 20 of the 15,809 telemetry queries failed
  /// with a device out-of-memory even alone on the box (2026-11-08): their
  /// whole-column string reads of a 95.8 M row table, 6 to 192 times per
  /// query, exceed the device. Opt-in: a failure becomes a slow success that
  /// takes host memory, and the affected exchange pages leave cuda_ipc for
  /// cuda_copy.
  /// Patch 104: on by default after the campaign's second full pass (15,794 of
  /// 15,809 telemetry queries, 0 failures over the last 9,958) and the regime
  /// bisection of 2026-11-09: the failover is what makes the wide multi-scan
  /// queries reliable; without it they fail by coin flip at the device's edge.
  bool managedFailoverEnabled{true};
  /// Patch 99-failover: milliseconds a thread's refusals are rethrown for the
  /// retry adaptor before they fall over; 0 falls over at the first one.
  int64_t managedFailoverWaitMs{1'000};
  /// Patch 99-failover: a request of this many bytes or more falls over at
  /// once: a whole-column request never fits into what the other drivers are
  /// about to free, and waiting for it only held their buffered data longer.
  int64_t managedFailoverImmediateBytes{1'073'741'824};
  /// Patch 99-failover: the most managed bytes the failover may hold per
  /// worker; a request past it raises the device out-of-memory as before.
  /// Eight workers' caps plus the pinned pools must fit the host memory.
  int64_t managedFailoverMaxBytes{68'719'476'736};

  /// Patch 99d: device allocations through the cudf memory resource are
  /// capped at this percentage of the device's memory (an rmm limiting
  /// adaptor below the managed failover, so a request past the cap falls
  /// over to managed memory when the failover is on, or fails as a device
  /// out-of-memory when it is off). The async pool's release threshold only
  /// trims at synchronisation points; it does not stop the pool growing to
  /// the whole device, and a device at 100% fails what RMM never sees: the
  /// 20 telemetry queries that survived the failover died on cuStreamCreate
  /// ("Failed to create a stream") and strings gather kernel launches
  /// (cudaErrorMemoryAllocation) with 3 to 35 MiB free. 0 disables the cap;
  /// the box runs 92 (about 8 GB of headroom on a 96 GB device).
  int32_t deviceMemoryLimitPercent{0};
  /// Patch 99-failover: where the failover's pages are advised to live.
  /// "host": they stay in host memory, mapped for the device, no migration
  /// and the device's free memory untouched. "device": they migrate into
  /// whatever is free, which is the runtime's own headroom when the failover
  /// triggers (more kernel-launch and stream-creation failures to expect).
  std::string managedFailoverPreferredLocation{"host"};

  /// Patch 99e: a failover request of this many bytes or more is allocated
  /// straight from the driver (cudaMallocManaged / cudaFree) instead of the
  /// fallback pool: the pool grows in large steps and multi-GB blocks
  /// fragment it, so its 64 GiB maximum refused requests with 40 GB live
  /// (G15697, G00059 on 2026-11-08), and every refusal costs the retry
  /// adaptor's 20 s. The cap (managedFailoverMaxBytes) applies to the live
  /// bytes of both paths. 0: everything through the pool.
  /// Patch 104: 1 = every failover request straight from the driver; the pool
  /// path retained freed managed blocks (914 GB of host memory at idle on the
  /// 8-worker box) and refused at its maximum with 40 GB live.
  int64_t managedFailoverDirectBytes{1};

  /// Patch 147: device allocations of up to deviceAllocCacheMaxBlockBytes on
  /// a stream of the cuDF stream pools are served from the blocks freed on
  /// that stream before, and their frees are kept for the next ones, without
  /// a CUDA driver call (CachingDeviceResource). One worker spent 728 of its
  /// 1,229 CUDA API thread-seconds in cudaMallocFromPoolAsync and
  /// cudaFreeAsync, 2.4 million calls in a 138 s replay at 8 in flight, with
  /// the GPU 5 % busy (2026-12-02). A block is reused on the stream it was
  /// freed on only, the order a stream-ordered free gives. Off until the A/B
  /// on the box: a request is served with a block of its size class (256 B,
  /// then every power of two and the step halfway to the next), so the
  /// device holds up to a half more than the callers asked for in small
  /// blocks, a fifth on average, which cudfAllocatedBytes() does not show.
  bool deviceAllocCacheEnabled{false};
  /// Patch 147: the largest block that is cached; a larger request goes to
  /// the memory resource as before. 4 MiB holds what the many-small-batches
  /// regime allocates by the million: scalars and one-row columns, null
  /// masks (125 KiB per million rows), the offsets and 4-byte columns of a
  /// million rows, the 8-byte columns of half a million, kernel temporaries.
  /// A batch large enough for larger blocks makes few allocations per row.
  /// Between 256 and 1 GiB; the effective limit is the largest class size
  /// not above it.
  int64_t deviceAllocCacheMaxBlockBytes{int64_t{4} << 20};
  /// Patch 147: the most bytes one stream's free lists hold; a free past it
  /// goes to the memory resource. 64 MiB is sixteen of the largest blocks:
  /// room for what one operator call frees on its stream, small enough that
  /// a thread's 32 streams hold 2 GiB at the very most.
  int64_t deviceAllocCacheStreamBytes{int64_t{64} << 20};
  /// Patch 147: the most bytes all free lists of the process hold, and an
  /// eighth of the device at most. 8 GiB is 4 MiB for each of the 2,038
  /// streams the worker used, 8 % of a 96 GB device, and below the tenth of
  /// the device under which the pool counts as idle. The scan admission and
  /// the low-memory checks count the cached bytes as available: an
  /// allocation the device refuses flushes the caches before it is retried
  /// or fails over (for the UCX communicator thread, which must not wait,
  /// the caches' thread flushes within a second instead), and they then
  /// keep nothing for five seconds.
  int64_t deviceAllocCacheTotalBytes{int64_t{8} << 30};
  /// Patch 147: a stream whose free lists were not used for this long is
  /// trimmed: its blocks go back to the memory resource, on that stream. A
  /// thread comes back to a stream after 31 other operator calls (its pool
  /// hands the streams out in turn), so the time must cover 32 calls: 10 s
  /// is 300 ms per call. 0 never trims.
  int64_t deviceAllocCacheIdleMs{10'000};
  /// Patch 93: the async pool's release threshold as a percentage of the
  /// device memory; 0 keeps RMM's default (unbounded: the pool never gives
  /// memory back by itself). With the pool holding nearly the whole device,
  /// the CUDA runtime's own allocations fail: kernel launches inside cuDF's
  /// strings gather reported cudaErrorMemoryAllocation (8 telemetry queries
  /// on 2026-11-08) although the pool had free blocks. A threshold below 100
  /// leaves that headroom at the price of map/unmap churn only above it.
  int32_t asyncPoolReleaseThresholdPercent{0};

  /// Patch 105: cuDF's stream pool is per thread and grows on demand (32
  /// streams at most, LIBCUDF_STREAM_POOL_SIZE), so a thread's first cuDF
  /// call, or its first larger fork_streams request, creates CUDA streams on
  /// the spot, and cuStreamCreate needs driver memory that a device filled to
  /// 100% by the async pool does not have ("__driver_fn out of memory(2):
  /// Failed to create a stream", 409 lines in the P104 probe of 2026-11-09,
  /// the queries after a failed monster). With this on, the thread's pool is
  /// grown to its maximum once, from ensureCudaContextForThread(), before the
  /// operator's work; when the creation fails the thread synchronises the
  /// device (which releases the pool's reserve above its threshold), trims
  /// the idle pools and waits up to streamPoolWaitMaxMs for the memory.
  bool streamPoolPregrowEnabled{true};
  /// Patch 105: the longest wait for the device memory that the thread's
  /// stream pool growth needs, in milliseconds; after it the thread goes on
  /// with the streams it has (the next operator call tries again).
  int64_t streamPoolWaitMaxMs{60'000};
  /// Patch 149: the streams of a thread's cuDF stream pool. registerCudf()
  /// exports it as LIBCUDF_STREAM_POOL_SIZE unless the environment already
  /// sets that variable; 0 leaves cuDF's own default (32). Every stream is
  /// one more queue the deferred free fence waits for and one more key of
  /// the device allocation cache. 1, 2, 4, 8 and 32 streams ran the same
  /// batch within 2 s of each other (2026-12-02).
  int32_t streamPoolSize{4};
  /// Patch 154: the bytes of cuDF's pool of pinned host memory. registerCudf()
  /// exports it as LIBCUDF_PINNED_POOL_SIZE unless the environment already
  /// sets that variable; 0 leaves cuDF's own default (0.5% of the device
  /// memory, 100 MiB at most). cuDF takes the pool once, at its first pinned
  /// allocation, and serves what does not fit from cudaHostAlloc and
  /// cudaFreeHost, which cost milliseconds each and hold up the other
  /// threads' driver calls meanwhile. The 8 MiB pages of the GPU page output
  /// alone outgrow 100 MiB: with 4 GiB the same replay at 8 queries in flight
  /// took 33.5 s against 38.2 s (2026-12-02).
  int64_t pinnedPoolBytes{int64_t{4} << 30};

  /// Patch 129: the most equality terms the set-membership rewrites
  /// (setMembershipRewritesEnabled) may build for one predicate, counted
  /// after de-duplication: the array elements times the distinct constants
  /// for arrays_overlap, the distinct rows times the fields for an IN over a
  /// row_constructor. A larger list keeps the predicate on the CPU with the
  /// reason "<terms> equality terms exceed
  /// cudf.set_membership_rewrite_max_terms=<limit>". 4096 is the lookup_case
  /// key cap; the box lowers it by a pin, without a rebuild, when a large
  /// AST fails its compile.
  int64_t setMembershipRewriteMaxTerms{4096};

  /// Patch 145: the fewest list values for which x IN (<constant list>) over
  /// a VARCHAR or plain integer x runs as one set-membership kernel over the
  /// list uploaded once (InListFunction) instead of the AST's or JIT's
  /// equality per value: with fewer values the equalities stay. 0 keeps
  /// every IN on the equalities, as before this patch. A list with a NULL
  /// beside its values takes the kernel at any length unless this is 0: the
  /// equalities drop the NULL and give FALSE where Presto gives NULL. 4: per
  /// batch the equalities cost cuDF about four stream synchronisations per
  /// VARCHAR value under the JIT and one under the AST, the kernel about
  /// three for the whole list.
  int32_t inListSetMembershipMinSize{4};

  /// Maximum number of codec tasks executing concurrently per worker process.
  /// Start with one because individual codec kernels already approach full-SM
  /// occupancy and excess concurrency can reduce overall efficiency.
  int32_t exchangeCompressionPipelineThreads{1};

  /// Send smaller exchange chunks without attempting the GPU codec. Zero
  /// preserves the existing behavior. This is an absolute-size complement to
  /// the codec's post-encode percentage-gain check.
  int64_t exchangeCompressionMinBytes{0};

  /// Require estimated transfer savings to exceed measured codec cost by this
  /// factor before adaptive compression is selected. Values above one reserve
  /// headroom for the codec's opportunity cost on concurrent query kernels.
  double exchangeCompressionSafetyMargin{1.10};

  /// Allow the configured codec on endpoints with a CUDA IPC lane. This only
  /// lifts the endpoint veto: size, gain, and adaptive cost checks still apply.
  /// False preserves the existing veto on endpoints with a CUDA IPC lane.
  bool exchangeCompressionAllowCudaIpc{false};

  /// Serialize a single-destination task output into Presto pages on the GPU
  /// with CudfPrestoOutput instead of CudfToVelox + PartitionedOutput. Also a
  /// query config key.
  bool prestoOutputEnabled{true};

  /// Serialized bytes per Presto page built on the GPU; a page exceeds it by
  /// less than one row. CudfPrestoOutput gathers input until it fills a page,
  /// unless the output flushes eagerly. Also a query config key.
  int64_t prestoOutputPageBytes{8LL << 20};

  /// Compression of the Presto pages built on the GPU: "none" or "lz4",
  /// nvcomp's batched LZ4 in the LZ4 block format. A page is sent compressed
  /// when its compressed body is below prestoOutputMinCompressionRatio of the
  /// uncompressed one and the body fits nvcomp's 16 MiB chunk; the other
  /// pages go out uncompressed. The consumer must decompress LZ4 pages, e.g.
  /// a Presto coordinator with exchange.compression-codec=LZ4: Patch 95, LZ4
  /// pages are written only when the query's shuffle compression is LZ4 (the
  /// codec the consumer decodes with); under NONE every page goes out
  /// uncompressed. Also a query config key.
  std::string prestoOutputCompression{"none"};

  /// A page is sent compressed only when its compressed body is below this
  /// fraction of the uncompressed body, in (0, 1]. Also a query config key.
  double prestoOutputMinCompressionRatio{0.8};

  /// Serialized bytes per Presto page in place of prestoOutputPageBytes when
  /// the pages are compressed: nvcomp compresses the pages of a wave in
  /// parallel, so smaller pages compress faster. Also a query config key.
  int64_t prestoOutputLz4PageBytes{1LL << 20};

  /// Patch 150: serialize a hash-partitioned or round-robin task output (a
  /// PartitionedOutputNode of kind kPartitioned with several destinations)
  /// into Presto pages on the GPU with CudfPrestoOutput, instead of
  /// CudfToVelox + PartitionedOutput: the partition ids are computed on the
  /// device with the hash of exec::HashPartitionFunction, one partition pass
  /// reorders the rows into one range per destination, and the pages of each
  /// destination are cut from its range. Needs prestoOutputEnabled. Applies
  /// behind an operator that produces GPU batches; behind a CPU operator
  /// PartitionedOutput stays, with no conversion in front of it. False keeps
  /// every output with several destinations on the CPU, as before Patch 150.
  /// Also a query config key.
  bool prestoOutputPartitionedEnabled{true};

  /// Patch 150: device bytes of input a partitioned CudfPrestoOutput gathers
  /// before one partition pass. The pass runs at this many bytes or at
  /// prestoOutputPageBytes per destination, whichever is less, so that every
  /// destination has about a page of rows; rows of a destination with less
  /// than a quarter of that stay pending for the next pass, at most a quarter
  /// of the rows of a pass, and the last quarter page of a destination goes
  /// out with the page before it. While less than batchFlushFreeFraction of
  /// the device memory is free the pass runs at a quarter of these bytes and
  /// nothing stays pending. Positive. Also a query config key.
  int64_t prestoOutputPartitionPendingBytes{256LL << 20};

  /// Memory resource for cuDF.
  /// Possible values are (cuda, pool, async, arena, managed, managed_pool).
  std::string memoryResource{"async"};

  /// The initial percent of GPU memory to allocate for pool or arena memory
  /// resources.
  int32_t memoryPercent{50};

  /// Wrap the memory resource (and the separate output resource, when one is
  /// configured) in an rmm::mr::statistics_resource_adaptor so that
  /// cudfAllocatedBytes() reports the live allocated bytes. Each adaptor
  /// takes its one lock on every allocate and deallocate, so every driver
  /// thread and the exchange thread allocating through the wrapped resource
  /// contend for it. When false the resources are installed directly, no
  /// statistics are kept and cudfAllocatedBytes() reports -1 (statistics
  /// unavailable).
  bool memoryStatisticsEnabled{true};

  /// Patch 85: a GPU operator's close() waits for the streams of the batches
  /// it received and produced before its state (constant scalars, AST
  /// literals, buffered buckets, join build state) is released, so no
  /// stream-ordered free can run ahead of a kernel still reading that state
  /// on another stream (the Xid 13 worker crashes of 2026-11-05..07).
  bool operatorCloseSyncsStreams{true};

  /// Patch 67: a device allocation that fails with an out-of-memory is retried
  /// after a short wait (5 ms, doubling to 200 ms) for up to this long before
  /// the error is raised, so that memory other queries are releasing at that
  /// moment (stream-ordered frees of a query that just ended, a neighbour's
  /// batch going out) is waited for instead of failing the query. The UCX
  /// communicator thread never waits. 0 disables the retries.
  int64_t deviceAllocRetryMaxMs{20'000};

  /// Memory resource for output vectors. When set to a value different from
  /// memoryResource, a separate MR is created for output allocations.
  /// When empty, the main memoryResource is used.
  std::string outputMemoryResource;

  /// Whether pageable or fragmented host input should use bounded pinned
  /// staging before asynchronous host-to-device copies. When false, buffered
  /// GPU reads copy from pageable host memory. It lazily allocates
  /// hostToDeviceStagingWindowSets x 2 x hostToDeviceStagingWindowBytes of
  /// pinned host memory per process. Patch 157: on by default (29.5 s against
  /// 30.9 s for the replay at 8 queries in flight, 2026-12-02).
  bool hostToDeviceStagingEnabled{true};

  /// Bytes in each process-global pinned staging window.
  uint64_t hostToDeviceStagingWindowBytes{128ULL << 20};

  /// Persistent host copy threads per staging window set. Total persistent
  /// pack threads are this value multiplied by hostToDeviceStagingWindowSets.
  uint32_t hostToDeviceStagingPackThreads{4};

  /// Concurrent two-window sets in the process-global staging arena.
  uint32_t hostToDeviceStagingWindowSets{2};

  /// Register all the functions with the functionNamePrefix.
  std::string functionNamePrefix;

  /// Enable AST in expression evaluation.
  bool astExpressionEnabled{true};

  /// Enable JIT in expression evaluation.
  bool jitExpressionEnabled{true};

  /// Priority of AST expression. Expression with higher priority is chosen for
  /// a given root expression.
  /// Example:
  /// Priority of expression that uses individual cuDF functions is 50.
  /// If AST priority is 100 then for a velox expression node that is supported
  /// by both, AST will be chosen as replacement for cudf execution, if AST
  /// priority is 25 then standalone cudf function is chosen.
  int astExpressionPriority{100};

  /// Priority of JIT expression.
  int jitExpressionPriority{101};

  /// Whether to log a reason for falling back to Velox CPU execution.
  bool logFallback{true};

  /// Let a join filter that holds a CAST from VARCHAR run on the GPU. The GPU
  /// casts every row of a side, where the CPU casts only the pairs the join
  /// matches and drops a cast error the rest of the filter settles, so a
  /// string that spells no value in a row the join never matches, or in a
  /// pair the rest of the filter decides, fails the query on the GPU alone.
  /// Opt-in for data known to hold valid values; a TRY_CAST, which gives NULL
  /// instead, runs on the GPU without it.
  bool joinFilterVarcharCastEnabled{false};

  /// Let the GPU CAST and TRY_CAST from VARCHAR to REAL or DOUBLE accept
  /// inf, infinity and nan in any letter case after an optional sign, the
  /// spellings the CPU accepts under the session config
  /// cast_string_to_floating_point_lenient_inf_nan, whether or not a session
  /// sets that config, and keep the casts of a session that sets it on the
  /// GPU instead of falling back to the CPU. Off, the GPU accepts NaN and
  /// Infinity in exactly that case, as Presto does, and such a session falls
  /// back. The CPU paths are unchanged either way: a cast that falls back
  /// stays strict unless the session config is set. Opt-in for data whose
  /// writer printed the C-style spellings.
  bool varcharCastLenientInfNanEnabled{false};

  /// Whether to insert CudfBatchConcat operators before supported Cudf
  /// operators.
  /// This can improve performance by reducing the number of cuda kernel
  /// launches on addInput of certain operators. Inputs are collected until
  /// batchSizeMinBytes (512 MiB unless set, 0 = rows only) or
  /// batchSizeMinThreshold is reached, whichever comes first (Patch
  /// 99-batching), or handed on one by one while less than
  /// batchFlushFreeFraction of the device memory is free.
  /// batchSizeMaxThreshold limits the rows in a concatenated batch.
  bool concatOptimizationEnabled{true};

  /// Use libcudf's persistent streaming_groupby for eligible final grouped
  /// aggregations. This is opt-in while it supports only a subset of the
  /// aggregation combinations supported by the regular cuDF groupby path.
  bool streamingGroupbyEnabled{false};

  /// Multiplier used to derive streaming_groupby's initial logical capacity
  /// from the first batch and to grow capacity when it is exhausted.
  double streamingGroupbyCapacityMultiplier{2.0};

  /// Minimum rows to accumulate before GPU-side concatenation (default 1M:
  /// the time of a batch follows the number of driver calls, not its rows).
  /// Patch 99-batching: applies next to the byte target, whichever is reached
  /// first flushes (before, a set byte target made the rows irrelevant). The
  /// only target for zero-column vectors, which have no GPU buffers to measure.
  int32_t batchSizeMinThreshold{1'000'000};

  /// Estimated GPU bytes (CudfVector::estimateFlatSize()) to accumulate before
  /// concatenation. Patch 99-batching: unset means the operator's default of
  /// 512 MiB (CudfBatchConcat::kDefaultTargetBytes), not rows only as before;
  /// the row target still flushes first when it is reached first (at the
  /// worker's 10M-row target that is every table narrower than about 54 B
  /// per row; 14 BIGINT columns flush by bytes at about 4.8M rows, long
  /// strings of 500 to 2000 B per row at 0.25M to 1M rows). 0 turns the byte
  /// target off and restores the rows-only behaviour. Without a byte target
  /// the worker's 10M-row target let a buffer of long strings grow to 5 to
  /// 20 GB per driver, and the concatenate at the flush then needed as much
  /// again (the telemetry queries' device out-of-memory signature: 4.6 to
  /// 5.1 GB allocations failing after 20 s of retries). Patch 99: 512 MiB is
  /// the value the box measured, pinned as cudf.batch_size_min_bytes=536870912
  /// (19 of those 20 queries finished, and the second full pass over 800+
  /// telemetry queries with the pin ran at a median wall ratio of 1.026
  /// against the previous 10M-row batches, so no fast-path regression).
  ///
  /// This is a flush threshold, not a bound: inputs are buffered whole, so the
  /// buffer can exceed it by up to one input. Peak GPU usage is about twice the
  /// buffered bytes while cudf::concatenate builds the output, plus any
  /// batchSizeMaxThreshold splits not yet drained downstream. While less than
  /// batchFlushFreeFraction of the device memory is free, a buffer that can
  /// still take input is instead handed on input by input, without
  /// concatenating, whether or not its targets are reached, so that nothing
  /// is allocated under pressure.
  ///
  /// With string columns, keep this well under 2 GiB unless
  /// LIBCUDF_LARGE_STRINGS_ENABLED is set; cuDF rejects strings columns whose
  /// character data overflows 32-bit offsets.
  std::optional<uint64_t> batchSizeMinBytes;

  /// Patch 99-batching: fraction of the device memory below which the two
  /// batching buffers yield instead of accumulating to their targets:
  /// CudfBatchConcat hands its inputs on one at a time without concatenating
  /// them, UcxPartitionedOutput flushes each pending input as it arrives (a
  /// session may override it for the latter under the same key). 0.35 sits
  /// above the scans' scanMemoryWaitFraction (0.25), so the buffers yield
  /// before the scans start waiting, and below the 0.40 at which a final
  /// DISTINCT compacts. 0 turns the pressure flush off; 1 flushes every input.
  double batchFlushFreeFraction{0.35};

  /// Maximum rows allowed in a concatenated batch (user configurable).
  /// When not set, cuDF's own `size_type::max() - 1` is used: a strings or
  /// lists gather of exactly `size_type::max()` rows overflows its offsets
  /// column. Also splits a hash join's build side into several hash tables,
  /// each probed separately; the join budgets below are the intended knobs
  /// for large join outputs.
  std::optional<int32_t> batchSizeMaxThreshold;

  /// Patch 55: index pairs a join may produce per step. A hash probe batch is
  /// joined in probe-row ranges whose match counts stay within this budget (a
  /// single probe row with more matches forms a range of its own); a nested
  /// loop join iterates the probe batch in slices of at most this many
  /// probe x build pairs. Bounds the two index vectors to 8 bytes per pair.
  /// Capped at cudf::size_type::max() - 1.
  int64_t joinMaxPairsPerBatch{268'435'456};

  /// Patch 55: estimated device bytes of one materialized join output batch
  /// (hash and nested loop joins): the gathered rows of a step are split into
  /// batches of at most this many bytes, estimated from the output columns'
  /// types and average string lengths, and never more than
  /// batchSizeMaxThreshold rows.
  int64_t joinOutputBatchBytes{1'073'741'824};

  /// Patch 61: a single or final DISTINCT step deduplicates the keys it has
  /// buffered (and the keys deduplicated before) once the buffered raw keys
  /// take this many device bytes, or more than the deduplicated keys take, so
  /// that its footprint follows the distinct result rather than the input.
  int64_t distinctCompactionBytes{1'073'741'824};

  /// Patch 114: a single or final DISTINCT step whose whole input stays within
  /// this many device bytes (and within cudf.distinct_compaction_bytes) keeps
  /// its input batches as they arrive and deduplicates them in one pass at
  /// the end, instead of hash-partitioning every batch into buckets and
  /// deduplicating bucket by bucket. The buckets bound the peak memory of a
  /// large DISTINCT; on a small one they are pure overhead (G04680: 130,509
  /// rows in 14,171 batches of 13 rows cost 1,134 s of operator time, and the
  /// stream synchronisations held up the scans sharing the device). 0 turns
  /// the direct path off.
  int64_t distinctFinalDirectMaxBytes{67'108'864};

  /// Patch 61: the most pinned host memory one DISTINCT operator may hold in
  /// spilled buckets. A spill past it fails the query with a user error
  /// instead of exhausting the host (the kernel's OOM killer took down 7 of 8
  /// workers on a 13.6-billion-row join output in the 2026-11-07 campaign).
  int64_t distinctSpillMaxBytes{17'179'869'184};

  /// Patch 62: a GPU table scan waits before reading its next chunk while less
  /// than this fraction of the device memory is free, so that the operators
  /// downstream drain before the reader allocates (the scan is the leaf that
  /// fills the device; a batch read, decompressed and filtered under
  /// pressure is the usual out-of-memory of a query with many concurrent
  /// scans and large join builds). 0 disables the wait. Patch 64 raised the
  /// default from 0.1 to 0.25: with a few chunk reads allowed past the check
  /// at once (scanMaxConcurrentChunks), the headroom covers what they take.
  /// Patch 104: 0.08 (was 0.25). With the managed failover on, a device near
  /// full is served from host memory rather than failing, and waiting at 25%
  /// free throttled every chunk read of the wide multi-scan queries (74,425
  /// waits, 16,800 s cumulative on G04680; 2-3 min per TableScan operator
  /// instead of 7 s). Scans now wait only inside the last 8% of the device.
  double scanMemoryWaitFraction{0.08};

  /// Patch 64: at most this many chunks are read, decompressed and filtered
  /// at once by the GPU table scans of one worker; a scan whose turn has not
  /// come waits (bounded by scanMemoryWaitMaxMs, then it reads anyway). A
  /// query with dozens of scans of a wide table otherwise has every driver
  /// allocate its 3 GB chunk in the same instant and fails in the reader or
  /// the remaining filter with an out-of-memory. 0 disables the limit. The
  /// byte budget below is the main bound; this caps the count of small ones.
  int32_t scanMaxConcurrentChunks{16};

  /// Patch 64: the chunks being read by the GPU table scans of one worker
  /// may together take this fraction of the device memory. A read reserves
  /// twice the chunk's decompressed size estimated from the Parquet footer
  /// (the chunk and the copy its remaining filter makes) and waits, bounded
  /// as above, while the reservation does not fit; a read is admitted
  /// whenever none is in flight. 0 disables the budget.
  double scanMemoryBudgetFraction{0.3};

  /// Patch 62: the longest a scan waits for device memory before one chunk,
  /// in milliseconds; past it the read proceeds and may fail as before, so a
  /// pipeline whose memory never frees does not hang.
  int64_t scanMemoryWaitMaxMs{30'000};

  /// Patch 87c: a split whose decoded bytes are estimated above this (what
  /// the table's chunks took per row and column so far, else twice the
  /// Parquet footer estimate) is read in chunks of scanAdaptiveChunkBytes
  /// with decompression passes of scanAdaptivePassBytes when the catalog's
  /// chunk and pass read limits are 0 (whole-split chunks). A 14-column read
  /// of an 8.6M-row split otherwise decodes 4.9 GB at once (telemetry
  /// G03285, G01662: out-of-memory inside the reader). 0 disables.
  int64_t scanAdaptiveChunkThresholdBytes{1LL << 30};
  int64_t scanAdaptiveChunkBytes{512LL << 20};
  int64_t scanAdaptivePassBytes{1LL << 30};

  /// Patch 99-scan: a split that reads a VARCHAR or VARBINARY column and has
  /// at least this many rows is read in chunks whatever its estimate says.
  /// The estimate of a column's first read in the process has nothing
  /// learned and goes by the footer, which counts a dictionary-encoded string
  /// column as dictionary plus indices, and by the type floor; for a split of
  /// a few million rows that stays under the threshold while the decoded
  /// column is gigabytes (telemetry: 20 queries failed on 4.97 GB
  /// allocations of one file's set_description, ~578 B/row, in the reader or
  /// the remaining filter). 0 keeps the estimate-only decision;
  /// scanAdaptiveChunkThresholdBytes = 0 disables adaptive chunking
  /// altogether, this rule included.
  int64_t scanStringChunkMinRows{1LL << 20};
  /// Patch 112: a GPU table scan read never reserves more than this against
  /// the scan byte budget, whatever the learned bytes or the measured peak
  /// say (contaminated peaks had one-column reads reserve 37 GB); 0 = no
  /// cap. 8 GiB: three such reads fit the default 30% budget of a 96 GB
  /// device.
  int64_t scanReserveMaxBytes{8LL << 30};
  /// Patch 141: a GPU table scan read whose bound (twice the footer bytes of
  /// its row groups, the decoded type floor of its rows, and what was learned
  /// or measured for its columns) is at most this is small: it reserves that
  /// bound against the byte budget, is never read alone to be measured and
  /// takes none of the scanMaxConcurrentChunks slots. 0 = no read is small.
  /// 256 MiB: over a hundred such reads fit the default 30% budget of a
  /// 96 GB device.
  int64_t scanSmallReadBytes{256LL << 20};
  /// Patch 143: the most drivers of a pipeline whose keyed operator (final or
  /// single aggregation, top-N row number, window, row number, mark distinct)
  /// consumes a repartitioning local exchange; 0 = no limit. Every consumer
  /// driver is one more piece the producers cut each batch into, and one more
  /// host thread issuing small device operations on the same GPU.
  int32_t localExchangeConsumerMaxDrivers{4};
  /// Patch 155: the most drivers of any pipeline of a task while cuDF is
  /// registered; 0 = no limit beyond the task's own (Presto's
  /// task.max-drivers-per-task, 16 by default). One GPU serves all drivers of
  /// a worker, and the device is idle most of the time (5% busy in the
  /// profiled replay): what a query waits for is the latency of each small
  /// device operation, which grows with the number of drivers issuing them.
  /// With 8 drivers per task the replay at 8 queries in flight took 30.8 s
  /// against 38.2 s with 16 (2026-12-02); 4 was no better than 8 with several
  /// queries in flight and 18% slower for a query running alone.
  int32_t maxDriversPerPipeline{8};
  /// Patch 170: the most drivers of any pipeline of a task that is planned
  /// while the worker is idle, in place of maxDriversPerPipeline; 0 = off,
  /// every task gets maxDriversPerPipeline. The worker is idle while at most
  /// maxDriversIdleQueries distinct queries have a running task on it. The
  /// limit is chosen once, when the task is planned, for all of its
  /// pipelines, and stays for the life of the task. The value is used as
  /// given, also when it is below maxDriversPerPipeline. The task's own limit
  /// (Presto's task.max-drivers-per-task, the session's
  /// max_drivers_per_task) and localExchangeConsumerMaxDrivers apply as
  /// before. The best driver count depends on the load on the worker: on
  /// workers of 32 vCPUs and one GPU (2026-12-10) the 18 statements run alone
  /// took 8.5 s with 16 drivers against 9.4 to 9.7 s with 8 (the seven that
  /// scan the wide table gained 8 to 21% each), but the replay at 8 queries
  /// in flight took 20.3 s against 18.6 s: the scan drivers queue for the
  /// scanMaxConcurrentChunks slots and the vCPUs are oversubscribed. With 16
  /// on the worker and max_drivers_per_task=8 sent by the concurrent client
  /// the two runs took 8.5 s and 18.5 s; this key lets the worker choose
  /// instead of the client.
  int32_t maxDriversPerPipelineIdle{0};
  /// Patch 170: the most distinct queries with a running task on this worker
  /// for which a task being planned gets maxDriversPerPipelineIdle; at least
  /// 1. Counted are the query ids of the tasks that have been created and
  /// have not ended (exec::Task::numRunningQueries()): a task that has
  /// finished, failed or been cancelled is not counted, although the worker
  /// keeps it for a while. A task that only waits for its output to be
  /// fetched has not ended: one stuck task, or one client that stops
  /// fetching, keeps every later task at maxDriversPerPipeline. The task
  /// being planned is one of the counted tasks, so 1 means that no other
  /// query has a running task. (A task of serial execution is planned before
  /// it is listed; it runs one driver per pipeline whatever the limit.) The
  /// tasks of one query share its id: all stages of the only query on the
  /// worker get the idle limit. Tasks without a query id count as one query.
  int32_t maxDriversIdleQueries{1};
  /// Patch 143: the rows CudfFromVelox collects from host batches (the output
  /// of an exchange, of a CPU operator) before it copies them to the device
  /// as one batch; 0 = the built-in default (100'000). The query config
  /// velox.cudf.gpu_batch_size_rows overrides it per query.
  int32_t hostToGpuBatchRows{1'000'000};
  /// Patch 143: CudfFromVelox also hands on a batch once the collected host
  /// batches reach this many bytes (estimated flat size); 0 = rows only.
  int64_t hostToGpuBatchBytes{int64_t{256} << 20};
  /// Patch 151: the CudfFromVelox behind a cuDF table scan, which merges the
  /// host batches of the splits the scan reads on the CPU
  /// (cudf.hive.small-split-cpu-read-coalesce), makes each device batch once
  /// it holds twice the rows it has handed on, up to the two targets above.
  /// This is the rows of the first device batch in a pipeline where an
  /// operator takes every row of the scan before it gives one on (a join
  /// build, a sort, a top-N, an aggregation that computes aggregates), so
  /// that nothing waits for the rows held: three device batches instead of
  /// one for 409,000 rows in 4,090-row host batches. 100,000 rows is the
  /// device batch size the operators ran with before the targets were
  /// raised. In any other pipeline the rows leave as they come and an
  /// operator elsewhere may have enough before the scan ends: there the
  /// first host batch goes to the device at once whatever this value (six
  /// device batches for the same rows), so N rows are handed on once the
  /// driver's scan has read at most 3 N rows and one batch; behind a Limit
  /// nothing is held. 1 = the first host batch goes to the device at once in
  /// every pipeline; 0 = hold up to the targets from the first row in every
  /// pipeline without a Limit. Changes where batches end, never the rows.
  /// Whatever this value, the host batches held behind a scan are counted
  /// by the memory they keep alive and bounded by hostToGpuBatchBytes, or by
  /// 256 MiB when that is 0 (CudfFromVelox::kScanHeldBytesWithoutTarget).
  int32_t scanHostBatchFirstRows{100'000};
  /// Pack supported CPU-read scan batches directly into the final string
  /// and numeric buffers. Selection, batching limits and device input stay
  /// unchanged. Other types still use the Arrow exporter.
  bool scanHostDirectPackEnabled{false};
  /// Patch 143: how a host thread waits for the device in a synchronizing
  /// CUDA call (a stream sync, a scalar read-back): "auto" (CUDA's default:
  /// spin while there are fewer contexts than cores), "spin", "yield" or
  /// "blocking_sync" (sleep until the device is done). Applied once, before
  /// the CUDA context is created.
  /// Patch 163: "yield". The Parquet reader waits for its stream about 25
  /// times per chunk read, and with "blocking_sync" one wait in sixteen took
  /// 2 to 12 ms while the device executed kernels a twentieth of the time:
  /// 16.4 s against 18.2 s for the replay at 8 queries in flight, and no
  /// worse while the workers were CPU-bound (2026-12-03). "spin" loses in
  /// both cases: more threads wait than there are cores.
  std::string cudaDeviceSchedule{"yield"};
  /// Patch 167: how a thread waits for a CUDA stream. "driver": as the
  /// driver does under cudaDeviceSchedule. "hybrid": poll with sched_yield()
  /// for streamWaitSpinMicros, then sleep between polls (see
  /// installHybridStreamWait() in exec/StreamWait.h). A worker makes about
  /// 890,000 stream waits per 45-query replay; one in eight outlasts 200
  /// microseconds and those hold nine tenths of the waiting time (2.6 ms on
  /// average), which under "yield" is 300 of the 440 CPU-seconds a worker
  /// spends, with 64 or more scan drivers on 30 CPUs at 8 queries in flight.
  /// "blocking_sync" frees the CPUs but pays a wake-up delay on every wait
  /// (26.0 s against 20.0 s). Under "hybrid" the release threshold of the
  /// async pool (asyncPoolReleaseThresholdPercent) is applied at event and
  /// device waits only.
  std::string streamWait{"hybrid"};
  /// Patch 167: the spin phase of the hybrid wait, in microseconds; 0 sleeps
  /// at once.
  int32_t streamWaitSpinMicros{200};
  /// Patch 167: the first sleep of the hybrid wait and the step by which the
  /// sleeps grow, in microseconds. 100 with a 500 limit loses a second.
  int32_t streamWaitSleepMicros{50};
  /// Patch 167: the longest sleep of the hybrid wait, in microseconds.
  int32_t streamWaitMaxSleepMicros{200};
  /// Patch 142: the GPU hash join build drops the build rows with a NULL key
  /// on arrival for the join types where such a row can neither match nor be
  /// output (see nullBuildKeysAreDead()).
  bool joinBuildDropNullKeys{true};
  /// Patch 142: a hash local partition whose rows only feed the build side of
  /// a hash join hands whole batches round instead of partitioning them by
  /// key.
  bool joinBuildLocalPartitionPassThrough{true};
  /// Patch 148: CudfFromVelox drops the host rows with a NULL join key before
  /// it copies a batch to the device, when its rows reach a hash join through
  /// plain column projections and local partitions only and the join can
  /// neither match nor output such a row (see findDeadNullJoinKeys()). The
  /// build side also needs joinBuildDropNullKeys, the probe side
  /// joinProbeDropNullKeys. false converts every row, and the build drops
  /// its NULL keys on the device as before.
  bool joinHostDropNullKeys{true};
  /// Patch 148: the host drop of joinHostDropNullKeys also applies to the
  /// probe rows of inner and left semi filter joins (see
  /// nullProbeKeysAreDead()).
  bool joinProbeDropNullKeys{true};
  /// Patch 117: within one query on one worker, GPU table scans that read the
  /// same split with the same columns and the same filters read it once: the
  /// first to register the split reads it as before and, when the filtered
  /// result is the whole split and at most this many bytes, publishes a copy
  /// that the other scans of the split take instead of reading (a telemetry
  /// query's plan held 40 scans of one table with one predicate: 440 reads
  /// of 11 files per query, 55 per worker, each holding a chunk-read slot
  /// for about 1.3 s for 40 ms of kernels). 0 turns the sharing off. A
  /// result above the cap, or a split read in several chunks, is read by
  /// every scan as before.
  int64_t scanSharedResultMaxBytes{16LL << 20};
  /// Patch 117: the published results a worker holds at once, in bytes; a
  /// result that would take the total over it is not published.
  int64_t scanSharedResultTotalBytes{256LL << 20};
  /// Patch 117: a published result is dropped this long after it was
  /// published, whether or not every scan took it (a scan of the query that
  /// starts later still finds it). 0 or less drops the query's results when
  /// its last scan on the worker goes instead.
  int64_t scanSharedResultTtlMs{30'000};
  /// Patch 117: how long a scan waits for the producer of its split before it
  /// reads the split itself (also bounded by scanMemoryWaitMaxMs).
  int64_t scanSharedResultWaitMs{2'000};
  /// Patch 118: whether UNNEST runs on the GPU (CudfUnnest). false keeps every
  /// Unnest on the CPU, with a device-to-host conversion before it and a
  /// host-to-device one after it, as before.
  bool unnestEnabled{true};

  /// Patch 103: whether the Patch 98 lambda functions (transform, filter,
  /// any_match, all_match, none_match over arrays, through explode and
  /// regroup) are registered for GPU evaluation. false keeps every lambda
  /// expression on the CPU (the pre-Patch-98 behaviour: the FilterProject
  /// that holds it falls back). An operational switch: on the telemetry plans
  /// with ~100 lambda FilterProjects x 4 drivers the GPU path's exploded
  /// temporaries exceed the device plus the host failover even with the
  /// Patch 102 chunking (G07321, G09179: 48 s on the CPU, out of memory on
  /// the GPU), while the single-lambda plans run fine on the GPU.
  bool lambdaFunctionsEnabled{true};

  /// Patch 109b / Patch 128: whether try(e) runs on the GPU. On, try(e) is
  /// evaluated as e, with the casts from VARCHAR under it as TRY_CASTs,
  /// date_parse and from_iso8601_timestamp under it as their lenient twins
  /// (Patch 121) and from_base under it as try_from_base (Patch 128), when
  /// every node of e gives a value or NULL on every row on the CPU (the
  /// whitelist in ExpressionEvaluator.cpp, rewriteTry()); a try over anything
  /// else stays on the CPU either way. Off, every try() stays on the CPU, as
  /// before Patch 109b (an operational switch, like lambdaFunctionsEnabled).
  bool tryEnabled{true};

  /// Patch 128: whether the integer plus, minus, multiply, divide, mod,
  /// negate and abs count as row-total when an interval analysis over their
  /// operands proves the CPU's checked form raises on no row (no overflow at
  /// the result width, no divisor interval holding 0, no minimum divided or
  /// reduced by -1). Read by every row-total check: the try rewrite
  /// (rewriteTry()) and the first_match_case admission (rowTotalBlocker()).
  /// Off, integer arithmetic is a blocker as before Patch 128; the interval
  /// bounds the from_unixtime rules read stay available. A process setting,
  /// not a session property: the plan-time check and the compile must agree.
  bool integerRangeAnalysisEnabled{true};

  /// Patch 129: whether arrays_overlap(ARRAY[e1, ..], constant array) and
  /// (e1, e2) IN (constant rows) are rewritten by simplifyForCudf() into the
  /// equalities the AST evaluates (an OR of per-element INs; an OR of ANDs
  /// over the fields), exact under Presto's three-valued semantics for
  /// constants without NULLs. Read by simplifyForCudf(), so the FilterProject
  /// admission and the cuDF Hive scan admission see it alike. Off, both
  /// shapes stay on the CPU as before Patch 129, for comparisons. A process
  /// setting, not a session property: the plan-time check and the compile
  /// must agree.
  bool setMembershipRewritesEnabled{true};

  /// Patch 130: whether to_utf8, md5, sha256, to_hex and crc32 over Presto's
  /// types run on the GPU (prestosql/HashFunctions.h: a type relabel,
  /// libcudf's md5 / sha256 decoded to Presto's raw bytes, and two
  /// precompiled kernels), exact per row including NULL. Read by their
  /// canEvaluate checks, so the FilterProject admission, the aggregation
  /// admission and the cuDF Hive scan admission see it alike. Off, the five
  /// functions stay on the CPU as before Patch 130, for comparisons. A
  /// process setting, not a session property: the plan-time check and the
  /// compile must agree.
  /// Patch 130 (review): off, a try over one of the five is still erased
  /// (kTotal is switch-blind), so its fallback line names this switch where
  /// it named the try before Patch 130; the placement is the same.
  bool hashingFunctionsEnabled{true};

  /// Patch 131: whether cast(DOUBLE AS VARCHAR) runs on the GPU (one
  /// precompiled kernel, aot::prestoDoubleToVarchar, printing Presto's text:
  /// the shortest round-trip digits in fixed notation with ".0" appended to
  /// an integer for 0.001 <= |v| < 1e7, 17 correctly rounded significant
  /// digits as "d.dddE-5" otherwise, "NaN", "Infinity", "-Infinity" and
  /// "-0.0"), exact per row including NULL. Read by
  /// isDoubleToVarcharCastEnabled() (ExpressionEvaluator.cpp), so the
  /// FilterProject admission and the cuDF Hive scan admission see it alike.
  /// Off, the cast stays on the CPU as before Patch 131, for comparisons. A
  /// process setting, not a session property: the plan-time check and the
  /// compile must agree. The kernel prints the CPU's default form: a session
  /// with legacy_cast is a CPU gate already, and the process gflag
  /// experimental_enable_legacy_cast keeps the cast on the CPU too.
  bool doubleToVarcharCastEnabled{true};

  /// Patch 131: whether regexp_extract_all(string, constant pattern[,
  /// constant group]) runs on the GPU (prestosql/StringFunctions.h
  /// RegexpExtractAllFunction over cudf::strings::findall: the whole matches
  /// for group 0, the capture per match for a mandatory single group; an
  /// empty array without a match, NULL for a NULL string), exact per row
  /// including NULL. Read by RegexpExtractAllFunction::canEvaluate, so the
  /// FilterProject admission and the cuDF Hive scan admission see it alike.
  /// Off, the function stays on the CPU as before Patch 131, for
  /// comparisons. A process setting, not a session property: the plan-time
  /// check and the compile must agree. Off, a try over the shape is still
  /// erased (kTotal is switch-blind: the Patch 121 regexp branch of
  /// isRowTotalCall() takes any constant pattern). Its fallback line then
  /// names this switch where it named the try before Patch 131; the
  /// placement is the same.
  bool regexpExtractAllEnabled{true};

  /// Patch 131: whether try_cast(from_unixtime(cast(e AS DOUBLE)) AS
  /// TIMESTAMP WITH TIME ZONE) runs on the GPU as the plain cast when the
  /// integer expression e has an interval within kTryCastRewriteMaxSeconds
  /// (ExpressionEvaluator.cpp: 9,223,372,036 s, below pack()'s range, the
  /// calendar's year range and every cuDF unit's range, so the two casts
  /// agree on every row), exact per row including NULL. Read by
  /// rewriteBoundedTryCastToTimestampWithTimeZone() in simplifyForCudf(), so
  /// the FilterProject admission and the cuDF Hive scan admission see it
  /// alike. Off, the try_cast stays on the CPU as before Patch 131, for
  /// comparisons. A process setting, not a session property: the plan-time
  /// check and the compile must agree.
  bool tryCastToTimestampWithTimeZoneRewriteEnabled{true};

  /// Patch 131: whether subscript(map(ARRAY[k..], ARRAY[v..]), k), Presto's
  /// m['k'] over a constant-key map constructor, runs on the GPU folded to
  /// the value of the key as element_at is (rewriteMapConstructorLookup(); a
  /// missing key is NULL on the Velox CPU too, SubscriptUtil.cpp), exact per
  /// row including NULL. Read by that rewrite in simplifyForCudf(), so the
  /// FilterProject admission and the cuDF Hive scan admission see it alike.
  /// Off, the subscript stays on the CPU as before Patch 131, for
  /// comparisons. A process setting, not a session property: the plan-time
  /// check and the compile must agree.
  bool mapSubscriptRewriteEnabled{true};

  /// Patch 131: whether the regexp functions run on the GPU with an escaped
  /// hyphen inside a bracket class, '[\s_\-]' (translateJavaRegex() emits
  /// cuDF's '\-', the literal hyphen as RE2 reads it;
  /// prestosql/StringFunctions.cpp), exact per row including NULL. Read by
  /// the translator, so the FilterProject admission and the cuDF Hive scan
  /// admission see it alike. Off, such a pattern stays on the CPU as before
  /// Patch 131, for comparisons. A process setting, not a session property:
  /// the plan-time check and the compile must agree. Off, a try over a
  /// regexp_like with such a constant pattern is still erased (kTotal is
  /// switch-blind: the Patch 121 regexp branch of isRowTotalCall() takes any
  /// constant pattern). Its fallback line then names this switch where it
  /// named the try before Patch 131; the placement is the same.
  bool regexClassEscapedHyphenEnabled{true};

  /// Patch 121: whether from_iso8601_timestamp outside a try gives NULL on
  /// the GPU for a string that spells no ISO 8601 timestamp (lenient), where
  /// the CPU raises a user error on that row. Lenient changes no result the
  /// CPU finishes: on a row the CPU evaluates the function it either agrees
  /// or fails the query, and on a row the CPU's and, or, coalesce or if skips
  /// the GPU's NULL is dropped by the same masking. Off (strict), the GPU
  /// fails the batch with the CPU's parser error, as CAST from VARCHAR does,
  /// and the function counts as such a cast for the admission rules that
  /// keep a failing cast beside another argument on the CPU. Under a try the
  /// function is always lenient, which is what the try gives on the CPU.
  bool iso8601LenientEnabled{true};

  /// Patch 102-lambdas: the lambda functions over arrays (transform, filter,
  /// any_match, all_match and none_match; LambdaExpression) evaluate their
  /// body over the elements of every array of the batch laid end to end, the
  /// captured columns repeated per element (cudf::explode), and regroup the
  /// results by the arrays' offsets. The exploded intermediate of a 512 MiB
  /// batch (Patch 99 batching) whose arrays hold many elements is tens of GB
  /// (elements x (element column + captured columns) plus the body's
  /// temporaries, each a column over every element), and the inner call of a
  /// nested lambda explodes the outer elements again: telemetry G07321 and
  /// G09179, 48 to 50 s with those shapes on the CPU before Patch 98, ran 250
  /// to 340 s on the GPU and died out of memory past the 84 GB device cap and
  /// the 160 GiB of host failover (2026-11-09); G04680 and G04118 slowed 3 to
  /// 7x. A batch whose arrays hold more than this many elements in all is
  /// evaluated in row chunks whose elements stay within it (a row whose array
  /// alone exceeds it forms a chunk of its own), each chunk exploded,
  /// evaluated and regrouped on its own over zero-copy slices of the arrays
  /// and the captured columns, and the chunk results concatenated; the inner
  /// call of a nested lambda chunks the outer chunk's exploded rows by the
  /// same bound, so it applies per nesting level. A batch within both bounds
  /// runs in one shot as before. 16 Mi elements. 0 turns the element bound
  /// off.
  int64_t lambdaMaxExplodedElements{16'777'216};

  /// Patch 102-lambdas: the exploded input of a lambda body (one element of
  /// the element column plus one row of every captured column per exploded
  /// row, estimated by type and average string length as
  /// Utilities.h estimateRowBytes does, which reads the string columns' sizes
  /// once per batch) may take this many bytes per chunk; whichever of this
  /// and lambdaMaxExplodedElements is reached first cuts the chunk. It bounds
  /// the chunks of long elements and of captured arrays, which a nested
  /// lambda repeats per outer element (its inner array is a captured column).
  /// 2 GiB. 0 turns the byte bound off.
  int64_t lambdaMaxExplodedBytes{2'147'483'648};

  /// Patch 113: element_at, subscript and Spark get over a constant array and
  /// a per-row index gather the array's elements by the index
  /// (ArrayAccessFunctions.cpp gatherFromConstantArray()). False restores the
  /// form that repeats the constant array once per row and extracts one
  /// element of each copy, for comparisons.
  bool constantArrayGatherEnabled{true};

  /// Patch 123: a simple CASE whose WHEN values and THEN results are all
  /// constants (CASE s WHEN 'a' THEN 1 WHEN 'b' THEN 2 ELSE 0 END, the
  /// parser's case(s, ..) or the planner's switch(eq(s, 'a'), 1, ..)) runs as
  /// one lookup of the subject in a constant device table
  /// (prestosql/LookupCaseFunction.h) instead of one nested switch per
  /// branch. False restores the nested switches, for comparisons.
  bool lookupCaseEnabled{true};

  /// Patch 124: a searched CASE of two or more WHEN branches whose conditions
  /// and column-valued branches cannot raise on any row (the Patch 121
  /// whitelist) runs as one first_match_case
  /// (prestosql/FirstMatchCaseExpression.h): every condition term and
  /// column branch evaluated once, unmasked, and the rows selected by one
  /// kernel and one gather, instead of one nested masked switch per branch.
  /// False restores the nested switches, for comparisons.
  bool firstMatchCaseEnabled{true};

  /// Patch 124: first_match_case evaluates a call or cast subtree that occurs
  /// twice or more among its conditions and branches once, as a synthetic
  /// input column (lower(x) once instead of 20 times in the 17-branch
  /// REGEXP_LIKE chains). False evaluates every occurrence, to attribute the
  /// gain between the unmasked selection and the sharing.
  bool firstMatchCaseCseEnabled{true};
  /// Patch 126: the cuDF Hive reader evaluates a remaining filter with a cast
  /// from VARCHAR or from TIMESTAMP to VARCHAR (TRY_CAST included) when the
  /// session gates, judged with the session's whole QueryConfig, admit it;
  /// Patch 42 refused every such filter by its text, because the data source
  /// saw two of the session's settings only. False restores Patch 42's
  /// textual guards, in the connector ("cuDF Hive reader cannot evaluate a
  /// remaining filter with a cast from TIMESTAMP to VARCHAR: ..", ".. with a
  /// cast from VARCHAR: ..") and in the data source, verbatim, so that a
  /// same-image comparison routes those scans to the CPU data source as
  /// before. A process setting, not a session property: the plan-time check
  /// and the data source built for it must read the same value.
  bool scanRemainingFilterCastsEnabled{true};
  // Query config key for the TopN batch size in the cuDF TopN operator.
  int32_t topNBatchSize{5};

  /// Timestamp unit for cuDF timestamp types.
  /// Can be configured via kCudfTimestampUnit with string values:
  /// "s" (seconds), "ms" (milliseconds), "us" (microseconds), "ns"
  /// (nanoseconds).
  cudf::type_id timestampUnit = cudf::type_id::TIMESTAMP_NANOSECONDS;

  /// Opt-in registered slab backing for AsyncDataCache in both GPU readers.
  /// Cache entry eviction reuses slices; memory pressure frees empty slabs.
  bool cacheHostRegistrationEnabled{false};

  /// Process-wide limit on full registered slab capacity, including unused
  /// slices and pending registrations. Admission failures use ordinary cache
  /// memory and staging; root allocator accounting includes all slab backing.
  /// This does not include other CUDA/UCX/staging host registrations.
  uint64_t cacheHostRegistrationMaxBytes{32ULL << 30};

  /// Opt-in WXD/IBM GPU runtime profile: when true, registerCudf() supplies
  /// the UCX and KvikIO environment defaults of the measured WXD deployment
  /// (see WxdGpuDefaults.h and WXD_IBM_DEFAULTS.md) before UCXX or KvikIO
  /// initialize. Existing environment values always win, and no CudfConfig
  /// default changes; the profile's property values must be set explicitly.
  bool wxdGpuDefaultsEnabled{false};
};

} // namespace facebook::velox::cudf_velox
