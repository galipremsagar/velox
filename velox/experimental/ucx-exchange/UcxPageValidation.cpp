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

#include "velox/experimental/ucx-exchange/UcxPageValidation.h"

#include "velox/common/base/Exceptions.h"

#include <cudf/column/column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda_runtime.h>
#include <fmt/format.h>

#include <cstdint>
#include <vector>

namespace facebook::velox::ucx_exchange {
namespace {

// One string or list offsets column whose first and last offset are read.
struct OffsetsRead {
  std::string path;
  const char* chars{nullptr};
  std::size_t childRows{0};
  bool list{false};
  const void* firstPtr{nullptr};
  const void* lastPtr{nullptr};
  int width{4};
};

class Walker {
 public:
  Walker(
      const void* bufferBegin,
      std::size_t bufferBytes,
      const std::string& context,
      cuda::stream_ref stream)
      : begin_(static_cast<const uint8_t*>(bufferBegin)),
        end_(begin_ + bufferBytes),
        bytes_(bufferBytes),
        context_(context),
        stream_(stream) {}

  bool inside(const void* p, std::size_t n) const {
    const auto* q = static_cast<const uint8_t*>(p);
    return q != nullptr && q >= begin_ && n <= bytes_ && q + n <= end_;
  }

  [[noreturn]] void fail(const std::string& path, const std::string& what)
      const {
    VELOX_FAIL(
        "UCX exchange page validation failed ({}): column {} {}; page buffer "
        "{} bytes",
        context_,
        path,
        what,
        bytes_);
  }

  void walk(const cudf::column_view& c, const std::string& path) {
    if (c.size() == 0) {
      return;
    }
    const auto rows = static_cast<std::size_t>(c.offset()) + c.size();
    if (c.nullable()) {
      const auto maskBytes = cudf::bitmask_allocation_size_bytes(
          static_cast<cudf::size_type>(rows));
      if (!inside(c.null_mask(), maskBytes)) {
        fail(path, fmt::format("null mask of {} rows is outside", rows));
      }
    }
    const auto type = c.type();
    if (cudf::is_fixed_width(type)) {
      const auto width = cudf::size_of(type);
      if (!inside(c.head(), rows * width)) {
        fail(path, fmt::format("{} rows of {} bytes are outside", rows, width));
      }
      return;
    }
    if (type.id() == cudf::type_id::STRING) {
      if (c.num_children() != 1) {
        fail(path, "is a string column without an offsets child");
      }
      queueOffsets(c, c.child(0), path, false, c.head<char>(), 0);
      return;
    }
    if (type.id() == cudf::type_id::LIST) {
      if (c.num_children() != 2) {
        fail(path, "is a list column without offsets and child");
      }
      queueOffsets(c, c.child(0), path, true, nullptr, c.child(1).size());
      walk(c.child(1), path + ".child");
      return;
    }
    if (type.id() == cudf::type_id::STRUCT) {
      const cudf::structs_column_view structs(c);
      for (int i = 0; i < c.num_children(); ++i) {
        walk(structs.get_sliced_child(i, stream_), fmt::format("{}.{}", path, i));
      }
      return;
    }
    // Dictionaries and the rest: nothing to check here.
  }

  void queueOffsets(
      const cudf::column_view& parent,
      const cudf::column_view& offsets,
      const std::string& path,
      bool list,
      const char* chars,
      std::size_t childRows) {
    const auto id = offsets.type().id();
    if (id != cudf::type_id::INT32 && id != cudf::type_id::INT64) {
      fail(path, "has offsets that are neither INT32 nor INT64");
    }
    const int width = id == cudf::type_id::INT64 ? 8 : 4;
    const auto n = static_cast<std::size_t>(parent.offset()) + parent.size() + 1;
    if (!inside(offsets.head(), n * width)) {
      fail(path, fmt::format("{} offsets of {} bytes are outside", n, width));
    }
    const auto* base = static_cast<const uint8_t*>(offsets.head());
    reads_.push_back(OffsetsRead{
        path,
        chars,
        childRows,
        list,
        base + static_cast<std::size_t>(parent.offset()) * width,
        base + (static_cast<std::size_t>(parent.offset()) + parent.size()) * width,
        width});
  }

  void checkOffsets() {
    if (reads_.empty()) {
      return;
    }
    // Raw bytes land in the low bytes of zeroed 8-byte slots (little endian).
    std::vector<int64_t> values(reads_.size() * 2, 0);
    for (std::size_t i = 0; i < reads_.size(); ++i) {
      const auto& r = reads_[i];
      cudaMemcpyAsync(
          &values[2 * i], r.firstPtr, r.width, cudaMemcpyDeviceToHost, stream_.get());
      cudaMemcpyAsync(
          &values[2 * i + 1], r.lastPtr, r.width, cudaMemcpyDeviceToHost, stream_.get());
    }
    const auto rc = cudaStreamSynchronize(stream_.get());
    VELOX_CHECK(
        rc == cudaSuccess,
        "UCX exchange page validation ({}): stream synchronisation failed: {}",
        context_,
        cudaGetErrorString(rc));
    for (std::size_t i = 0; i < reads_.size(); ++i) {
      const auto& r = reads_[i];
      int64_t first = values[2 * i];
      int64_t last = values[2 * i + 1];
      if (r.width == 4) {
        first = static_cast<int32_t>(static_cast<uint32_t>(first));
        last = static_cast<int32_t>(static_cast<uint32_t>(last));
      }
      if (first < 0 || last < first) {
        fail(r.path, fmt::format("has offsets [{}, {}] that are not monotone", first, last));
      }
      if (r.list) {
        if (static_cast<std::size_t>(last) > r.childRows) {
          fail(
              r.path,
              fmt::format(
                  "has list offsets ending at {} but {} child rows", last, r.childRows));
        }
      } else if (last > first) {
        if (!inside(r.chars + first, static_cast<std::size_t>(last - first))) {
          fail(
              r.path,
              fmt::format(
                  "has string offsets [{}, {}] whose characters are outside",
                  first,
                  last));
        }
      }
    }
  }

 private:
  const uint8_t* begin_;
  const uint8_t* end_;
  std::size_t bytes_;
  const std::string& context_;
  cuda::stream_ref stream_;
  std::vector<OffsetsRead> reads_;
};

} // namespace

void validatePackedPage(
    const cudf::table_view& table,
    const void* bufferBegin,
    std::size_t bufferBytes,
    cuda::stream_ref stream,
    const std::string& context) {
  Walker walker(bufferBegin, bufferBytes, context, stream);
  for (int i = 0; i < table.num_columns(); ++i) {
    walker.walk(table.column(i), fmt::format("{}", i));
  }
  walker.checkOffsets();
}

} // namespace facebook::velox::ucx_exchange
