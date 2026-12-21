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

#include "velox/exec/sort/RowSorter.h"

#include <fmt/format.h>
#include <gtest/gtest.h>

#include "velox/common/base/ConcurrentRuntimeStatWriter.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/vector/DecodedVector.h"
#include "velox/vector/fuzzer/VectorFuzzer.h"

namespace facebook::velox::exec {
namespace {

class RowSorterTest : public test::OperatorTestBase {
 protected:
  // Frees the rows before the test base frees their pool.
  void TearDown() override {
    data_.reset();
    OperatorTestBase::TearDown();
  }

  // Stores the rows of 'input' in a new container whose keys are the first
  // 'numKeys' columns, and lists them in input order into 'rows_'.
  void store(const RowVectorPtr& input, size_t numKeys) {
    const auto& type = input->type()->asRow();
    data_ = std::make_unique<RowContainer>(
        std::vector<TypePtr>{
            type.children().begin(), type.children().begin() + numKeys},
        std::vector<TypePtr>{
            type.children().begin() + numKeys, type.children().end()},
        pool());
    rows_.resize(input->size());
    for (auto& row : rows_) {
      row = data_->newRow();
    }
    const SelectivityVector allRows(input->size());
    for (column_index_t column = 0; column < input->childrenSize(); ++column) {
      DecodedVector decoded(*input->childAt(column), allRows);
      data_->store(decoded, folly::Range(rows_.data(), rows_.size()), column);
    }
  }

  // Returns the rows of 'rows_', in their order, as a vector of the type of
  // the stored input.
  RowVectorPtr extract(const RowTypePtr& type) {
    const auto numRows = static_cast<vector_size_t>(rows_.size());
    auto result = std::static_pointer_cast<RowVector>(
        BaseVector::create(type, numRows, pool()));
    for (column_index_t column = 0; column < type->size(); ++column) {
      data_->extractColumn(
          rows_.data(), numRows, column, result->childAt(column));
    }
    return result;
  }

  // Returns a sorter of the stored rows in ascending key order.
  RowSorter makeSorter(
      std::optional<common::PrefixSortConfig> prefixSortConfig,
      RowCompareAlgorithm compareAlgorithm,
      bool checkPresorted) {
    return RowSorter(
        data_.get(),
        {
            .compareFlags = {CompareFlags{}},
            .prefixSortConfig = prefixSortConfig,
            .compareAlgorithm = compareAlgorithm,
            .checkPresorted = checkPresorted,
        },
        pool());
  }

  // Sorts 'input' by its first 'compareFlags.size()' columns with normalized
  // keys. Checks the keys against std::sort comparing the rows, and the
  // allocated bytes against maxRequiredBytes(). Rows that tie on the keys may
  // be in any order, so only the keys are compared.
  void assertNormalizedKeysSort(
      const std::vector<CompareFlags>& compareFlags,
      const RowVectorPtr& input) {
    const auto numKeys = compareFlags.size();
    const auto& inputType = input->type()->asRow();
    const auto keyType =
        ROW(std::vector<std::string>(
                inputType.names().begin(), inputType.names().begin() + numKeys),
            std::vector<TypePtr>(
                inputType.children().begin(),
                inputType.children().begin() + numKeys));

    // Expected keys: std::sort comparing the rows key by key.
    store(input, numKeys);
    std::sort(
        rows_.begin(), rows_.end(), [&](const char* left, const char* right) {
          for (column_index_t i = 0; i < numKeys; ++i) {
            if (const auto result =
                    data_->compare(left, right, i, compareFlags[i])) {
              return result < 0;
            }
          }
          return false;
        });
    const auto expected = extract(keyType);

    // Sort with normalized keys, allocating from a pool of its own. 12-byte
    // string prefixes make longer strings tie on the prefix and compare in the
    // container.
    store(input, numKeys);
    const auto sortPool = rootPool_->addLeafChild("normalizedKeys");
    const RowSorter sorter(
        data_.get(),
        {
            .compareFlags = compareFlags,
            .prefixSortConfig = common::PrefixSortConfig{1024, 0, 12},
        },
        sortPool.get());
    const auto maxBytes = sorter.maxRequiredBytes();
    sorter.sort(rows_);
    EXPECT_GE(maxBytes, sortPool->peakBytes());
    velox::test::assertEqualVectors(expected, extract(keyType));
  }

  static constexpr CompareFlags kAsc{
      true,
      true,
      false,
      CompareFlags::NullHandlingMode::kNullAsValue};

  static constexpr CompareFlags kDesc{
      true,
      false,
      false,
      CompareFlags::NullHandlingMode::kNullAsValue};

  // Prefix sort config that normalizes keys at any input size.
  const common::PrefixSortConfig alwaysNormalize_{128, 0, 16};

  std::unique_ptr<RowContainer> data_;
  std::vector<char*> rows_;
};

TEST_F(RowSorterTest, sort) {
  const auto input = makeRowVector({
      makeFlatVector<int64_t>({30, 10, 40, 20}),
      makeFlatVector<std::string>({"c", "a", "d", "b"}),
  });
  const auto expected = makeRowVector({
      makeFlatVector<int64_t>({10, 20, 30, 40}),
      makeFlatVector<std::string>({"a", "b", "c", "d"}),
  });

  // Normalized keys, then each algorithm that compares rows directly.
  struct {
    std::optional<common::PrefixSortConfig> prefixSortConfig;
    RowCompareAlgorithm compareAlgorithm{RowCompareAlgorithm::kStdSort};
  } testSettings[] = {
      {alwaysNormalize_, RowCompareAlgorithm::kStdSort},
      {std::nullopt, RowCompareAlgorithm::kStdSort},
      {std::nullopt, RowCompareAlgorithm::kTimSort},
  };
  for (const auto& testData : testSettings) {
    store(input, 1);
    makeSorter(testData.prefixSortConfig, testData.compareAlgorithm, false)
        .sort(rows_);
    velox::test::assertEqualVectors(
        expected, extract(asRowType(input->type())));
  }
}

TEST_F(RowSorterTest, normalizedKeys) {
  // Vectors without nulls.
  const std::vector<VectorPtr> testData = {
      makeFlatVector<int64_t>({5, 4, 3, 2, 1}),
      makeFlatVector<int32_t>({5, 4, 3, 2, 1}),
      makeFlatVector<int16_t>({5, 4, 3, 2, 1}),
      makeFlatVector<int128_t>(
          {5,
           HugeInt::parse("1234567"),
           HugeInt::parse("12345678901234567890"),
           HugeInt::parse("12345679"),
           HugeInt::parse("-12345678901234567890")}),
      makeFlatVector<float>({5.5, 4.4, 3.3, 2.2, 1.1}),
      makeFlatVector<double>({5.5, 4.4, 3.3, 2.2, 1.1}),
      makeFlatVector<Timestamp>(
          {Timestamp(5, 5),
           Timestamp(4, 4),
           Timestamp(3, 3),
           Timestamp(2, 2),
           Timestamp(1, 1)}),
      makeFlatVector<std::string_view>({"eee", "ddd", "ccc", "bbb", "aaa"}),
      makeFlatVector<std::string_view>({"e", "dddddd", "bbb", "ddd", "aaa"}),
      makeFlatVector<std::string_view>(
          {"ddd_not_inline",
           "aaa_is_not_inline",
           "aaa_is_not_inline_a",
           "ddd_is_not_inline",
           "aaa_is_not_inline_b"}),
      makeNullableFlatVector<std::string_view>(
          {"\u7231",
           "\u671B\u5E0C\u2014\u5FF5\u4FE1",
           "\u671B\u5E0C",
           "\u7231\u2014",
           "\u4FE1 \u7231"},
          VARBINARY())};
  for (int i = 0; i < testData.size(); ++i) {
    const auto data = makeRowVector({testData[i]});

    assertNormalizedKeysSort({kAsc}, data);
    assertNormalizedKeysSort({kDesc}, data);
  }
}

TEST_F(RowSorterTest, normalizedKeysWithNulls) {
  // Vectors with nulls.
  const std::vector<VectorPtr> testData = {
      makeNullableFlatVector<int64_t>({5, 4, std::nullopt, 2, 1}),
      makeNullableFlatVector<int32_t>({5, 4, std::nullopt, 2, 1}),
      makeNullableFlatVector<int16_t>({5, 4, std::nullopt, 2, 1}),
      makeNullableFlatVector<int128_t>(
          {5,
           HugeInt::parse("1234567"),
           std::nullopt,
           HugeInt::parse("12345679"),
           HugeInt::parse("-12345678901234567890")}),
      makeNullableFlatVector<float>({5.5, 4.4, std::nullopt, 2.2, 1.1}),
      makeNullableFlatVector<double>({5.5, 4.4, std::nullopt, 2.2, 1.1}),
      makeNullableFlatVector<Timestamp>(
          {Timestamp(5, 5),
           Timestamp(4, 4),
           std::nullopt,
           Timestamp(2, 2),
           Timestamp(1, 1)}),
      makeNullableFlatVector<std::string_view>(
          {"eee", "ddd", std::nullopt, "bbb", "aaa"}),
      makeNullableFlatVector<std::string_view>(
          {"ee", "aaa", std::nullopt, "d", "aaaaaaaaaaaaaa"}),
      makeNullableFlatVector<std::string_view>(
          {"aaa_is_not_inline",
           "aaa_is_not_inline_2",
           std::nullopt,
           "aaa_is_not_inline_1",
           "aaaaaaaaaaaaaa"}),
      makeNullableFlatVector<std::string_view>(
          {"\u7231",
           "\u671B\u5E0C\u2014\u5FF5\u4FE1",
           std::nullopt,
           "\u7231\u2014",
           "\u4FE1 \u7231"},
          VARBINARY())};

  for (int i = 0; i < testData.size(); ++i) {
    const auto data = makeRowVector({testData[i]});

    assertNormalizedKeysSort({kAsc}, data);
    assertNormalizedKeysSort({kDesc}, data);
  }
}

TEST_F(RowSorterTest, normalizedKeysMultipleKeys) {
  // Test all keys normalized : bigint, integer
  {
    const auto data = makeRowVector({
        makeNullableFlatVector<int64_t>({5, 2, std::nullopt, 2, 1}),
        makeNullableFlatVector<int32_t>({5, 4, std::nullopt, 2, 1}),
    });

    assertNormalizedKeysSort({kAsc, kAsc}, data);
    assertNormalizedKeysSort({kDesc, kDesc}, data);
  }

  // Test keys with semi-normalized : bigint, varchar
  {
    const auto data = makeRowVector({
        makeNullableFlatVector<int64_t>({5, 2, std::nullopt, 2, 1}),
        makeNullableFlatVector<std::string_view>(
            {"eee", "aaa", std::nullopt, "bbb", "aaaa"}),
    });

    assertNormalizedKeysSort({kAsc, kAsc}, data);
    assertNormalizedKeysSort({kDesc, kDesc}, data);
  }
}

TEST_F(RowSorterTest, normalizedKeysFuzz) {
  std::vector<TypePtr> keyTypes = {
      INTEGER(),
      BOOLEAN(),
      TINYINT(),
      SMALLINT(),
      BIGINT(),
      DECIMAL(12, 2),
      DECIMAL(25, 6),
      REAL(),
      DOUBLE(),
      TIMESTAMP(),
      VARCHAR(),
      VARBINARY()};

  auto runFuzzTest = [&](double nullRatio) {
    for (const auto& type : keyTypes) {
      SCOPED_TRACE(fmt::format("{}", type->toString()));
      VectorFuzzer fuzzer(
          {.vectorSize = 10'240, .nullRatio = nullRatio}, pool());
      RowVectorPtr data = fuzzer.fuzzRow(ROW({type}));

      assertNormalizedKeysSort({kAsc}, data);
      assertNormalizedKeysSort({kDesc}, data);
    }
  };

  runFuzzTest(0.1);
  runFuzzTest(0.0);
}

TEST_F(RowSorterTest, normalizedKeysFuzzMultipleKeys) {
  std::vector<TypePtr> keyTypes = {
      INTEGER(),
      BOOLEAN(),
      TINYINT(),
      SMALLINT(),
      BIGINT(),
      DECIMAL(12, 2),
      DECIMAL(25, 6),
      REAL(),
      DOUBLE(),
      TIMESTAMP(),
      VARCHAR(),
      VARBINARY()};
  auto runFuzzTest = [&](double nullRatio) {
    VectorFuzzer fuzzer({.vectorSize = 10'240, .nullRatio = nullRatio}, pool());

    for (auto i = 0; i < 20; ++i) {
      auto type1 = fuzzer.randType(keyTypes, 0);
      auto type2 = fuzzer.randType(keyTypes, 0);

      SCOPED_TRACE(fmt::format("{}, {}", type1->toString(), type2->toString()));
      auto data = fuzzer.fuzzRow(ROW({type1, type2, VARCHAR()}));

      assertNormalizedKeysSort({kAsc, kAsc}, data);
      assertNormalizedKeysSort({kDesc, kDesc}, data);
    }
  };

  runFuzzTest(0.1);
  runFuzzTest(0.0);
}

TEST_F(RowSorterTest, presortedInputKeepsTiesInOrder) {
  ConcurrentRuntimeStatWriter statWriter;
  setThreadLocalRunTimeStatWriter(&statWriter);
  SCOPE_EXIT {
    setThreadLocalRunTimeStatWriter(nullptr);
  };
  const auto input = makeRowVector({
      makeFlatVector<int64_t>({1, 1, 2, 2}),
      makeFlatVector<std::string>({"x", "y", "z", "w"}),
  });
  store(input, 1);

  makeSorter(alwaysNormalize_, RowCompareAlgorithm::kStdSort, true).sort(rows_);

  velox::test::assertEqualVectors(input, extract(asRowType(input->type())));
  EXPECT_EQ(
      statWriter.runtimeStats()
          .at(std::string(RowSorter::kNumPresortedRows))
          .sum,
      4);
}

TEST_F(RowSorterTest, fewRows) {
  // No rows of a non-empty container.
  store(makeRowVector({makeFlatVector<int64_t>({2, 1})}), 1);
  makeSorter(alwaysNormalize_, RowCompareAlgorithm::kStdSort, false)
      .sort(std::span<char*>{});

  // An empty container.
  const auto empty = makeRowVector({makeFlatVector<int64_t>({})});
  store(empty, 1);
  makeSorter(alwaysNormalize_, RowCompareAlgorithm::kStdSort, false)
      .sort(rows_);
  velox::test::assertEqualVectors(empty, extract(asRowType(empty->type())));

  // One row.
  const auto one = makeRowVector({makeFlatVector<int64_t>({7})});
  store(one, 1);
  makeSorter(alwaysNormalize_, RowCompareAlgorithm::kStdSort, false)
      .sort(rows_);
  velox::test::assertEqualVectors(one, extract(asRowType(one->type())));
}

TEST_F(RowSorterTest, normalizesKeysOnlyWhenConfigAllows) {
  const auto bigintInput = makeRowVector({
      makeFlatVector<int64_t>({3, 1, 2}),
  });
  const auto booleanInput = makeRowVector({
      makeFlatVector<bool>({true, false, true}),
  });

  // Rows that normalize, rows below the minimum and keys that do not
  // normalize. Each sorts.
  struct {
    RowVectorPtr input;
    common::PrefixSortConfig config;
    bool normalizes;
  } testSettings[] = {
      {bigintInput, alwaysNormalize_, true},
      {bigintInput, common::PrefixSortConfig{128, 4, 16}, false},
      {booleanInput, alwaysNormalize_, false},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(
        fmt::format(
            "{}, minNumRows {}",
            testData.input->childAt(0)->type()->toString(),
            testData.config.minNumRows));
    ConcurrentRuntimeStatWriter statWriter;
    setThreadLocalRunTimeStatWriter(&statWriter);
    SCOPE_EXIT {
      setThreadLocalRunTimeStatWriter(nullptr);
    };
    store(testData.input, 1);
    const auto sorter = makeSorter(
        testData.config,
        RowCompareAlgorithm::kStdSort,
        /*checkPresorted=*/false);

    EXPECT_EQ(sorter.maxRequiredBytes() > 0, testData.normalizes);
    sorter.sort(rows_);
    EXPECT_EQ(
        statWriter.runtimeStats().contains(
            std::string(RowSorter::kNumPrefixSortKeys)),
        testData.normalizes);
    const auto sorted = extract(asRowType(testData.input->type()));
    for (vector_size_t i = 1; i < sorted->size(); ++i) {
      EXPECT_LE(sorted->compare(sorted.get(), i - 1, i, CompareFlags{}), 0);
    }
  }
}

TEST_F(RowSorterTest, timSortBelowMinNumRowsKeepsTiesInOrder) {
  // Few distinct keys over enough rows that std::sort would reorder ties.
  constexpr vector_size_t kNumRows{1'000};
  const auto input = makeRowVector({
      makeFlatVector<int64_t>(kNumRows, [](auto row) { return row * 7 % 3; }),
      makeFlatVector<int32_t>(kNumRows, [](auto row) { return row; }),
  });
  store(input, 1);

  // A config whose minimum the rows do not reach, so rows compare directly.
  makeSorter(
      common::PrefixSortConfig{128, 2 * kNumRows, 16},
      RowCompareAlgorithm::kTimSort,
      /*checkPresorted=*/false)
      .sort(rows_);

  // Keys ascend, and rows with equal keys keep their input order.
  const auto sorted = extract(asRowType(input->type()));
  const auto* keys = sorted->childAt(0)->asFlatVector<int64_t>();
  const auto* order = sorted->childAt(1)->asFlatVector<int32_t>();
  for (vector_size_t i = 1; i < kNumRows; ++i) {
    ASSERT_LE(keys->valueAt(i - 1), keys->valueAt(i));
    if (keys->valueAt(i - 1) == keys->valueAt(i)) {
      ASSERT_LT(order->valueAt(i - 1), order->valueAt(i));
    }
  }
}

TEST_F(RowSorterTest, makePlan) {
  const auto bigintInput = makeRowVector({
      makeFlatVector<int64_t>({3, 1, 2}),
  });
  const auto booleanInput = makeRowVector({
      makeFlatVector<bool>({true, false, true}),
  });

  // Normalized keys when the config allows them and the key normalizes.
  // Otherwise the algorithm that compares rows.
  struct {
    RowVectorPtr input;
    std::optional<common::PrefixSortConfig> config;
    RowCompareAlgorithm compareAlgorithm;
    RowSortMethod expectedMethod;
  } testSettings[] = {
      {bigintInput,
       alwaysNormalize_,
       RowCompareAlgorithm::kTimSort,
       RowSortMethod::kNormalizedKeysQuickSort},
      {bigintInput,
       common::PrefixSortConfig{128, 4, 16},
       RowCompareAlgorithm::kStdSort,
       RowSortMethod::kCompareRowsStdSort},
      {booleanInput,
       alwaysNormalize_,
       RowCompareAlgorithm::kTimSort,
       RowSortMethod::kCompareRowsTimSort},
      {bigintInput,
       std::nullopt,
       RowCompareAlgorithm::kTimSort,
       RowSortMethod::kCompareRowsTimSort},
  };
  for (const auto& testData : testSettings) {
    store(testData.input, 1);
    const auto plan =
        makeSorter(testData.config, testData.compareAlgorithm, false)
            .makePlan();

    EXPECT_EQ(plan.method, testData.expectedMethod);
    EXPECT_EQ(
        plan.layout.has_value(),
        testData.expectedMethod == RowSortMethod::kNormalizedKeysQuickSort);
  }
}

TEST_F(RowSorterTest, maxRequiredBytes) {
  store(
      makeRowVector({
          makeFlatVector<int64_t>({3, 1, 2}),
          makeFlatVector<std::string>({"c", "a", "b"}),
      }),
      1);

  // Only normalized keys need a buffer.
  EXPECT_GT(
      makeSorter(alwaysNormalize_, RowCompareAlgorithm::kStdSort, false)
          .maxRequiredBytes(),
      0);
  EXPECT_EQ(
      makeSorter(std::nullopt, RowCompareAlgorithm::kTimSort, false)
          .maxRequiredBytes(),
      0);
}

} // namespace
} // namespace facebook::velox::exec
