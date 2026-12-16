/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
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

#include "velox/experimental/cudf/expression/ExpressionEvaluator.h"

#include <cudf/types.hpp>

#include <cstdint>
#include <optional>

namespace facebook::velox::cudf_velox::prestosql {

/// Patch 98-arrays: sequence(start, stop[, step]) with Velox's semantics
/// (velox/functions/lib/Sequence.cpp) over BIGINT, DATE (a step of whole days
/// as an INTERVAL DAY TO SECOND, or one day) and TIMESTAMP (an INTERVAL DAY TO
/// SECOND step, the values at millisecond precision as the CPU computes them):
/// without a step, 1 or -1 by the order of start and stop; a zero step, a stop
/// on the wrong side of the start and more than 10,000 entries raise the CPU's
/// errors; NULL for a NULL argument. 25 sampled telemetry queries (sequence(0,
/// week_count - 1), sequence(CAST(created_at AS DATE), CAST(updated_at AS
/// DATE)), sequence(bucket_start, bucket_end, INTERVAL '5' MINUTE)) kept their
/// FilterProject on the CPU for it. cudf::lists::sequences over the integer
/// representation (a DATE's days, a TIMESTAMP's ticks), read from and returned
/// to the timestamp as the cuDF duration since the epoch, the only path
/// cudf::cast has between a timestamp and an integer; the session's
/// max_elements_size_in_repeat_and_sequence is not consulted (its default,
/// 10,000, applies). A step of INTERVAL YEAR TO MONTH stays on the CPU.
class SequenceFunction : public CudfFunction {
 public:
  static bool canEvaluate(const core::TypedExprPtr& expr);

  explicit SequenceFunction(const core::TypedExprPtr& expr);

  ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const override;

 private:
  enum class Domain { kBigint, kDate, kTimestamp };

  Domain domain_{Domain::kBigint};
  // The constant arguments as the integers the domain computes with (a
  // BIGINT, a DATE's days, a TIMESTAMP's and an interval's milliseconds),
  // nullopt for a column argument.
  std::optional<int64_t> constantStart_;
  std::optional<int64_t> constantStop_;
  std::optional<int64_t> constantStep_;
  bool hasStep_{false};
  // The device type of the result's elements.
  cudf::data_type elementType_;
  // Ticks of the timestamp unit per millisecond.
  int64_t ticksPerMilli_{1};
};

} // namespace facebook::velox::cudf_velox::prestosql
