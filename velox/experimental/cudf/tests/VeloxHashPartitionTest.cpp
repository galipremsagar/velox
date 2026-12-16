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

#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/exec/VeloxHashPartition.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"
#include "velox/type/tz/TimeZoneMap.h"

#include "velox/exec/HashPartitionFunction.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/type/Timestamp.h"

#include <cudf/table/table.hpp>

#include <cuda_runtime_api.h>

#include <folly/Utility.h>

#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <string>

using namespace facebook::velox;
using namespace facebook::velox::exec::test;

namespace facebook::velox::cudf_velox {
namespace {

// The GPU partitioner must assign every row the partition that
// velox::exec::HashPartitionFunction assigns it, for a remote exchange and for
// a local exchange, so that GPU and CPU producers of one consumer stage agree.
class VeloxHashPartitionTest : public OperatorTestBase {
 protected:
  static constexpr std::array<uint32_t, 4> kNumPartitions{2, 3, 8, 64};

  void SetUp() override {
    OperatorTestBase::SetUp();
    // Initializes the GPU memory resources behind get_output_mr().
    cudf_velox::registerCudf();
  }

  void TearDown() override {
    cudf_velox::unregisterCudf();
    OperatorTestBase::TearDown();
  }

  std::vector<uint32_t> expectedPartitions(
      const RowVectorPtr& rows,
      uint32_t numPartitions,
      bool localExchange) {
    std::vector<column_index_t> channels(rows->childrenSize());
    std::iota(channels.begin(), channels.end(), 0);
    exec::HashPartitionFunction function(
        localExchange,
        static_cast<int>(numPartitions),
        asRowType(rows->type()),
        channels);
    std::vector<uint32_t> partitions;
    auto single = function.partition(*rows, partitions);
    if (single.has_value()) {
      partitions.assign(rows->size(), *single);
    }
    return partitions;
  }

  std::vector<uint32_t> toHost(
      const rmm::device_uvector<uint32_t>& ids,
      cuda::stream_ref stream) {
    std::vector<uint32_t> host(ids.size());
    if (!host.empty()) {
      CUDF_CUDA_TRY(cudaMemcpyAsync(
          host.data(),
          ids.data(),
          ids.size() * sizeof(uint32_t),
          cudaMemcpyDeviceToHost,
          stream.get()));
    }
    stream.sync();
    return host;
  }

  // Checks the per-row ids of the kernel and the full partition API.
  // 'checkKeyTypes' false: the keys mix types the kernel covers with ones it
  // does not (the host fallback case), so no per-type expectation.
  void checkAgainstVelox(
      const RowVectorPtr& rows,
      bool expectGpuKernel,
      bool checkKeyTypes = true) {
    auto stream = cudfGlobalStreamPool().get_stream();
    auto mr = get_output_mr();
    auto table = with_arrow::toCudfTable(rows, pool_.get(), stream, mr);
    const auto& keyTypes = asRowType(rows->type())->children();
    std::vector<column_index_t> keyIndices(rows->childrenSize());
    std::iota(keyIndices.begin(), keyIndices.end(), 0);
    if (checkKeyTypes) {
      for (auto keyType : keyTypes) {
        EXPECT_EQ(veloxHashSupportsKeyType(keyType), expectGpuKernel)
            << keyType->toString();
      }
    }
    for (bool localExchange : {false, true}) {
      for (auto numPartitions : kNumPartitions) {
        SCOPED_TRACE(fmt::format(
            "type {} local {} partitions {}",
            rows->type()->toString(),
            localExchange,
            numPartitions));
        const auto expected =
            expectedPartitions(rows, numPartitions, localExchange);
        if (expectGpuKernel) {
          auto ids = veloxHashPartitionIds(
              table->view(), keyTypes, numPartitions, localExchange, stream, mr);
          EXPECT_EQ(toHost(ids, stream), expected);
        }
        auto [partitioned, offsets] = veloxHashPartition(
            table->view(),
            keyIndices,
            keyTypes,
            {},
            numPartitions,
            localExchange,
            pool_.get(),
            stream,
            mr);
        ASSERT_EQ(offsets.size(), numPartitions + 1);
        EXPECT_EQ(offsets.front(), 0);
        EXPECT_EQ(offsets.back(), rows->size());
        std::vector<cudf::size_type> histogram(numPartitions, 0);
        for (auto p : expected) {
          ++histogram[p];
        }
        for (uint32_t p = 0; p < numPartitions; ++p) {
          EXPECT_EQ(offsets[p + 1] - offsets[p], histogram[p]) << "partition " << p;
        }
        EXPECT_EQ(partitioned->num_rows(), rows->size());
      }
    }
  }

  template <typename T>
  std::vector<std::optional<T>> withNulls(std::vector<T> values) {
    std::vector<std::optional<T>> result;
    result.reserve(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
      if (i % 7 == 3) {
        result.push_back(std::nullopt);
      } else {
        result.push_back(values[i]);
      }
    }
    return result;
  }

  std::mt19937_64 rng_{42};
};

TEST_F(VeloxHashPartitionTest, integers) {
  constexpr int kRows = 2000;
  std::vector<int64_t> bigints;
  std::vector<int32_t> ints;
  std::vector<int16_t> smallints;
  std::vector<int8_t> tinyints;
  for (int i = 0; i < kRows; ++i) {
    const auto r = static_cast<int64_t>(rng_());
    bigints.push_back(i < 8 ? std::vector<int64_t>{0, 1, -1, std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::min(), 4096, -4096, 1234567890123}[i] : r);
    ints.push_back(static_cast<int32_t>(r));
    smallints.push_back(static_cast<int16_t>(r));
    tinyints.push_back(static_cast<int8_t>(r));
  }
  checkAgainstVelox(
      makeRowVector({makeNullableFlatVector<int64_t>(withNulls(bigints))}),
      true);
  checkAgainstVelox(
      makeRowVector({makeNullableFlatVector<int32_t>(withNulls(ints))}), true);
  checkAgainstVelox(
      makeRowVector({makeNullableFlatVector<int16_t>(withNulls(smallints))}),
      true);
  checkAgainstVelox(
      makeRowVector({makeNullableFlatVector<int8_t>(withNulls(tinyints))}),
      true);
  // Several keys: the hashes are mixed in key order.
  checkAgainstVelox(
      makeRowVector(
          {makeNullableFlatVector<int64_t>(withNulls(bigints)),
           makeFlatVector<int32_t>(ints),
           makeNullableFlatVector<int8_t>(withNulls(tinyints))}),
      true);
}

TEST_F(VeloxHashPartitionTest, booleansAndDates) {
  constexpr int kRows = 1000;
  std::vector<bool> bools;
  std::vector<int32_t> days;
  for (int i = 0; i < kRows; ++i) {
    bools.push_back((rng_() & 1) != 0);
    days.push_back(static_cast<int32_t>(rng_() % 40000) - 10000);
  }
  checkAgainstVelox(
      makeRowVector({makeNullableFlatVector<bool>(withNulls(bools))}), true);
  checkAgainstVelox(
      makeRowVector({makeNullableFlatVector<int32_t>(withNulls(days), DATE())}),
      true);
  checkAgainstVelox(
      makeRowVector(
          {makeFlatVector<int32_t>(days, DATE()), makeFlatVector<bool>(bools)}),
      true);
}

TEST_F(VeloxHashPartitionTest, strings) {
  // Every length class of bits::hashBytes: < 8, exactly 8/16/24, the tails
  // after a 24-byte block, long strings, and empty strings.
  std::vector<std::string> values;
  const std::string alphabet =
      "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_";
  for (int length = 0; length <= 70; ++length) {
    for (int repeat = 0; repeat < 20; ++repeat) {
      std::string s;
      for (int i = 0; i < length; ++i) {
        s.push_back(alphabet[rng_() % alphabet.size()]);
      }
      values.push_back(s);
    }
  }
  values.push_back("f6ba51b1-fbe9-49fe-b065-2780cc7aec76");
  values.push_back(std::string("\0\0\0\0\0\0\0\0", 8));
  values.push_back(std::string("\xff\xfe\x80\x7f", 4));
  checkAgainstVelox(
      makeRowVector({makeNullableFlatVector<StringView>(
          withNulls(std::vector<StringView>(values.begin(), values.end())))}),
      true);
  checkAgainstVelox(
      makeRowVector({makeFlatVector<StringView>(
          std::vector<StringView>(values.begin(), values.end()), VARBINARY())}),
      true);
  // String + integer keys, as a join on (id, name) partitions.
  std::vector<int64_t> ids;
  for (size_t i = 0; i < values.size(); ++i) {
    ids.push_back(static_cast<int64_t>(i * 977));
  }
  checkAgainstVelox(
      makeRowVector(
          {makeFlatVector<StringView>(
               std::vector<StringView>(values.begin(), values.end())),
           makeNullableFlatVector<int64_t>(withNulls(ids))}),
      true);
}

TEST_F(VeloxHashPartitionTest, floatingPoint) {
  std::vector<double> doubles{
      0.0,
      -0.0,
      1.0,
      -1.0,
      std::numeric_limits<double>::quiet_NaN(),
      -std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::signaling_NaN(),
      std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity(),
      std::numeric_limits<double>::denorm_min(),
      1e300,
      3.14159};
  std::vector<float> floats;
  for (int i = 0; i < 500; ++i) {
    const double d = std::ldexp(
        static_cast<double>(static_cast<int64_t>(rng_())), -20);
    doubles.push_back(d);
    floats.push_back(static_cast<float>(d));
  }
  floats.push_back(0.0f);
  floats.push_back(-0.0f);
  floats.push_back(std::numeric_limits<float>::quiet_NaN());
  floats.push_back(std::numeric_limits<float>::infinity());
  checkAgainstVelox(
      makeRowVector({makeNullableFlatVector<double>(withNulls(doubles))}),
      true);
  checkAgainstVelox(
      makeRowVector({makeNullableFlatVector<float>(withNulls(floats))}), true);
}

TEST_F(VeloxHashPartitionTest, timestampsAndDecimals) {
  std::vector<Timestamp> timestamps;
  std::vector<int64_t> shortDecimals;
  std::vector<int128_t> longDecimals;
  for (int i = 0; i < 1000; ++i) {
    const auto seconds = static_cast<int64_t>(rng_() % 4000000000LL) - 2000000000LL;
    const auto micros = static_cast<int64_t>(rng_() % 1000000);
    timestamps.push_back(Timestamp(seconds, micros * 1000));
    shortDecimals.push_back(static_cast<int64_t>(rng_()) % 1000000000000LL);
    longDecimals.push_back(
        (static_cast<int128_t>(static_cast<int64_t>(rng_())) << 40) +
        static_cast<int64_t>(rng_() % 1000));
  }
  timestamps[0] = Timestamp(0, 0);
  timestamps[1] = Timestamp(-1, 999999000);
  timestamps[2] = Timestamp(1700000000, 0);
  checkAgainstVelox(
      makeRowVector({makeNullableFlatVector<Timestamp>(withNulls(timestamps))}),
      true);
  checkAgainstVelox(
      makeRowVector({makeNullableFlatVector<int64_t>(
          withNulls(shortDecimals), DECIMAL(18, 3))}),
      true);
  checkAgainstVelox(
      makeRowVector({makeNullableFlatVector<int128_t>(
          withNulls(longDecimals), DECIMAL(38, 6))}),
      true);
}

// Patch 65: a TIMESTAMP WITH TIME ZONE key hashes by its instant, as
// TimestampWithTimeZoneType::hash() does, whatever zone the packed value
// carries.
TEST_F(VeloxHashPartitionTest, timestampsWithTimeZone) {
  std::vector<int64_t> packed;
  const std::array<int16_t, 4> zones{
      0,
      tz::getTimeZoneID("Asia/Hong_Kong"),
      tz::getTimeZoneID("America/Los_Angeles"),
      tz::getTimeZoneID("Europe/Berlin")};
  for (int i = 0; i < 1000; ++i) {
    const auto millis =
        static_cast<int64_t>(rng_() % 4000000000000LL) - 2000000000000LL;
    packed.push_back(pack(millis, zones[i % zones.size()]));
  }
  packed[0] = pack(0, 0);
  packed[1] = pack(-1, zones[1]);
  auto zoned = makeNullableFlatVector<int64_t>(
      withNulls(packed), TIMESTAMP_WITH_TIME_ZONE());
  checkAgainstVelox(makeRowVector({zoned}), true);

  // Patch 66: beside a key the kernel does not cover the zoned timestamp goes
  // through the host fallback, which must hash it as its own type.
  std::vector<std::vector<int64_t>> arrays;
  for (int i = 0; i < 1000; ++i) {
    arrays.push_back({i % 7, i % 3});
  }
  auto arrayKey = makeArrayVector<int64_t>(arrays);
  checkAgainstVelox(
      makeRowVector({zoned, arrayKey}), false, /*checkKeyTypes=*/false);
}

TEST_F(VeloxHashPartitionTest, hostFallbackForComplexKeys) {
  // An ARRAY key has no GPU hash: the partitioner must bring the keys to the
  // host and still produce Velox's partitions.
  std::vector<std::vector<int64_t>> arrays;
  for (int i = 0; i < 300; ++i) {
    std::vector<int64_t> a;
    for (int j = 0; j < i % 5; ++j) {
      a.push_back(static_cast<int64_t>(rng_() % 100));
    }
    arrays.push_back(a);
  }
  checkAgainstVelox(makeRowVector({makeArrayVector<int64_t>(arrays)}), false);
}

TEST_F(VeloxHashPartitionTest, emptyInput) {
  auto rows = makeRowVector({makeFlatVector<int64_t>(std::vector<int64_t>{})});
  auto stream = cudfGlobalStreamPool().get_stream();
  auto mr = get_output_mr();
  auto table = with_arrow::toCudfTable(rows, pool_.get(), stream, mr);
  auto [partitioned, offsets] = veloxHashPartition(
      table->view(), {0}, {BIGINT()}, {}, 8, false, pool_.get(), stream, mr);
  EXPECT_EQ(partitioned->num_rows(), 0);
  EXPECT_EQ(offsets, (std::vector<cudf::size_type>(9, 0)));
}

// Constant keys (HashPartitionFunctionSpec::kConstantChannel) take part in the
// hash exactly as exec::HashPartitionFunction precomputes them, so a stage
// partitioned on (c0, 'literal') lands its rows where a partner stage
// partitioned on (c0, col = 'literal') lands them.
TEST_F(VeloxHashPartitionTest, constantKeys) {
  constexpr int kRows = 1500;
  std::vector<std::string> ids;
  for (int i = 0; i < kRows; ++i) {
    ids.push_back(fmt::format("{:08x}-session-{}", rng_(), i));
  }
  auto idVector = makeFlatVector<StringView>(
      std::vector<StringView>(ids.begin(), ids.end()));
  auto rows = makeRowVector({idVector});
  auto stream = cudfGlobalStreamPool().get_stream();
  auto mr = get_output_mr();
  auto table = with_arrow::toCudfTable(rows, pool_.get(), stream, mr);

  struct Case {
    std::vector<column_index_t> channels;
    std::vector<VectorPtr> constants;
  };
  std::vector<Case> cases{
      {{0, kConstantChannel}, {makeConstant<StringView>("ingest", 1)}},
      {{kConstantChannel, 0}, {makeConstant<int64_t>(1, 1)}},
      {{0, kConstantChannel, kConstantChannel},
       {makeConstant<StringView>("a", 1), makeNullConstant(TypeKind::VARCHAR, 1)}},
      {{0, kConstantChannel}, {makeConstant<int32_t>(7, 1, DATE())}},
  };
  for (auto& c : cases) {
    std::vector<TypePtr> keyTypes;
    size_t constIndex = 0;
    for (auto channel : c.channels) {
      keyTypes.push_back(
          channel == kConstantChannel ? c.constants[constIndex++]->type()
                                      : VARCHAR());
    }
    for (bool localExchange : {false, true}) {
      for (auto numPartitions : kNumPartitions) {
        SCOPED_TRACE(fmt::format(
            "constants {} local {} partitions {}",
            c.constants.size(),
            localExchange,
            numPartitions));
        exec::HashPartitionFunction function(
            localExchange,
            static_cast<int>(numPartitions),
            asRowType(rows->type()),
            c.channels,
            c.constants);
        std::vector<uint32_t> expected;
        auto single = function.partition(*rows, expected);
        ASSERT_FALSE(single.has_value());
        std::vector<cudf::size_type> histogram(numPartitions, 0);
        for (auto p : expected) {
          ++histogram[p];
        }
        auto [partitioned, offsets] = veloxHashPartition(
            table->view(),
            c.channels,
            keyTypes,
            c.constants,
            numPartitions,
            localExchange,
            pool_.get(),
            stream,
            mr);
        ASSERT_EQ(offsets.size(), numPartitions + 1);
        for (uint32_t p = 0; p < numPartitions; ++p) {
          EXPECT_EQ(offsets[p + 1] - offsets[p], histogram[p]) << "partition " << p;
        }
        EXPECT_FALSE(veloxConstantKeysPartition(
                         c.channels, c.constants, numPartitions, localExchange)
                         .has_value());
      }
    }
  }
}

// HASH() without keys sends every row to partition 0; constant-only keys send
// every row to the constants' hash. Both must match exec::HashPartitionFunction.
TEST_F(VeloxHashPartitionTest, zeroAndConstantOnlyKeys) {
  auto rows = makeRowVector({makeFlatVector<int64_t>(100, folly::identity)});
  auto stream = cudfGlobalStreamPool().get_stream();
  auto mr = get_output_mr();
  auto table = with_arrow::toCudfTable(rows, pool_.get(), stream, mr);
  for (bool localExchange : {false, true}) {
    for (auto numPartitions : kNumPartitions) {
      // No keys.
      EXPECT_EQ(
          veloxConstantKeysPartition({}, {}, numPartitions, localExchange),
          std::optional<uint32_t>(0));
      auto [partitioned, offsets] = veloxHashPartition(
          table->view(), {}, {}, {}, numPartitions, localExchange, pool_.get(), stream, mr);
      ASSERT_EQ(offsets.size(), numPartitions + 1);
      EXPECT_EQ(offsets[1], rows->size());
      EXPECT_EQ(offsets.back(), rows->size());
      // Constant keys only.
      std::vector<VectorPtr> constants{
          makeConstant<StringView>("gt-factory", 1), makeConstant<int64_t>(42, 1)};
      std::vector<column_index_t> channels{kConstantChannel, kConstantChannel};
      exec::HashPartitionFunction function(
          localExchange,
          static_cast<int>(numPartitions),
          asRowType(rows->type()),
          channels,
          constants);
      std::vector<uint32_t> expected;
      ASSERT_FALSE(function.partition(*rows, expected).has_value());
      ASSERT_EQ(expected.size(), rows->size());
      const auto destination = veloxConstantKeysPartition(
          channels, constants, numPartitions, localExchange);
      ASSERT_TRUE(destination.has_value());
      EXPECT_EQ(*destination, expected[0]);
      EXPECT_EQ(*destination, expected.back());
    }
  }
}

} // namespace
} // namespace facebook::velox::cudf_velox
