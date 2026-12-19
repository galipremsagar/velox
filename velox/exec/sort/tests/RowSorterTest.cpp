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

#include <gtest/gtest.h>

#include "velox/common/base/ConcurrentRuntimeStatWriter.h"
#include "velox/exec/sort/PrefixSort.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/vector/DecodedVector.h"

namespace facebook::velox::exec {
namespace {

class RowSorterTest : public test::OperatorTestBase {
 protected:
  // Frees the rows before the test base frees their pool.
  void TearDown() override {
    data_.reset();
    OperatorTestBase::TearDown();
  }

  // Stores the rows of 'input' in a new container whose key is the first
  // column, and lists them in input order into 'rows_'.
  void store(const RowVectorPtr& input) {
    const auto& type = input->type()->asRow();
    data_ = std::make_unique<RowContainer>(
        std::vector<TypePtr>{type.childAt(0)},
        std::vector<TypePtr>{
            type.children().begin() + 1, type.children().end()},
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
    store(input);
    makeSorter(testData.prefixSortConfig, testData.compareAlgorithm, false)
        .sort(rows_);
    velox::test::assertEqualVectors(
        expected, extract(asRowType(input->type())));
  }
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
  store(input);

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
  store(makeRowVector({makeFlatVector<int64_t>({2, 1})}));
  makeSorter(alwaysNormalize_, RowCompareAlgorithm::kStdSort, false)
      .sort(std::span<char*>{});

  // An empty container.
  const auto empty = makeRowVector({makeFlatVector<int64_t>({})});
  store(empty);
  makeSorter(alwaysNormalize_, RowCompareAlgorithm::kStdSort, false)
      .sort(rows_);
  velox::test::assertEqualVectors(empty, extract(asRowType(empty->type())));

  // One row.
  const auto one = makeRowVector({makeFlatVector<int64_t>({7})});
  store(one);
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
    store(testData.input);
    const auto sorter = makeSorter(
        testData.config,
        RowCompareAlgorithm::kStdSort,
        /*checkPresorted=*/false);

    EXPECT_EQ(sorter.maxRequiredBytes() > 0, testData.normalizes);
    sorter.sort(rows_);
    EXPECT_EQ(
        statWriter.runtimeStats().contains(
            std::string(PrefixSort::kNumPrefixSortKeys)),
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
  store(input);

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

TEST_F(RowSorterTest, maxRequiredBytes) {
  store(makeRowVector({
      makeFlatVector<int64_t>({3, 1, 2}),
      makeFlatVector<std::string>({"c", "a", "b"}),
  }));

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
