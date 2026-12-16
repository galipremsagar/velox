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

#include <cudf/table/table_view.hpp>
#include <cuda/stream_ref>

#include <cstddef>
#include <string>

namespace facebook::velox::ucx_exchange {

/// Patch 88b: checks that every column of a received packed exchange page
/// lies inside the page's device buffer and that the offsets of every string
/// and list column are in range (0 <= offsets[first] <= offsets[last], the
/// characters or child rows they address inside the buffer or the child).
/// A page that fails is reported with VELOX_FAIL naming the column, the
/// values and 'context' (the page's identity), so that the query fails
/// instead of the worker faulting in a gather or copy kernel that follows
/// garbage offsets (eleven Xid-13 worker crashes on 2026-11-07). Costs a few
/// small device-to-host reads and one stream synchronisation per page.
void validatePackedPage(
    const cudf::table_view& table,
    const void* bufferBegin,
    std::size_t bufferBytes,
    cuda::stream_ref stream,
    const std::string& context);

} // namespace facebook::velox::ucx_exchange
