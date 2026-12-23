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
#include "velox/connectors/paimon/PaimonTableOptions.h"

#include <fmt/format.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <limits>

#include "velox/common/base/Exceptions.h"
#include "velox/common/base/tests/GTestUtils.h"

namespace facebook::velox::connector::paimon {
namespace {

TEST(PaimonTableOptionsTest, parseBoolean) {
  EXPECT_TRUE(PaimonTableOptions::parseBoolean("k", "true"));
  EXPECT_TRUE(PaimonTableOptions::parseBoolean("k", "TRUE"));
  EXPECT_FALSE(PaimonTableOptions::parseBoolean("k", "False"));
  for (const auto* value : {"", "yes", "1", " true"}) {
    SCOPED_TRACE(value);
    VELOX_ASSERT_THROW(
        PaimonTableOptions::parseBoolean("k", value),
        "Paimon table option must be true or false: k");
  }
}

TEST(PaimonTableOptionsTest, parseInteger) {
  EXPECT_EQ(PaimonTableOptions::parseInteger("k", "42"), 42);
  EXPECT_EQ(PaimonTableOptions::parseInteger("k", "+7"), 7);
  EXPECT_EQ(PaimonTableOptions::parseInteger("k", "-1"), -1);
  EXPECT_EQ(
      PaimonTableOptions::parseInteger("k", "2147483647"),
      std::numeric_limits<int32_t>::max());
  EXPECT_EQ(
      PaimonTableOptions::parseInteger("k", "-2147483648"),
      std::numeric_limits<int32_t>::min());
  for (const auto* value :
       {"", "-", "1.5", " 1", "1 ", "2147483648", "-2147483649"}) {
    SCOPED_TRACE(value);
    VELOX_ASSERT_THROW(
        PaimonTableOptions::parseInteger("k", value),
        "Paimon table option must be an integer: k");
  }
}

TEST(PaimonTableOptionsTest, parseMemorySize) {
  struct TestParam {
    std::string value;
    int64_t bytes;

    std::string debugString() const {
      return fmt::format("value '{}', bytes {}", value, bytes);
    }
  };
  // Units take any capitalization, and Java's String.trim() removes the
  // whitespace around a value.
  const std::vector<TestParam> testSettings = {
      {"0", 0},
      {"1234", 1'234},
      {"1234b", 1'234},
      {"1234 bytes", 1'234},
      {"1k", 1'024},
      {"1 KB", 1'024},
      {"1kibibytes", 1'024},
      {"256 mb", 268'435'456},
      {"1 Mebibytes", 1 << 20},
      {"1g", int64_t{1} << 30},
      {"2 gibibytes", int64_t{2} << 30},
      {"1 TB", int64_t{1} << 40},
      {"1 tebibytes", int64_t{1} << 40},
      {"\t 64 m \n", 64 << 20},
      {"9223372036854775807", std::numeric_limits<int64_t>::max()},
      {"8388607 t", int64_t{8'388'607} << 40},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    EXPECT_EQ(
        PaimonTableOptions::parseMemorySize("k", testData.value),
        testData.bytes);
  }

  for (const auto* value :
       {"",
        " ",
        "mb",
        "-1",
        "1.5 mb",
        "1 pb",
        "1 m b",
        "9223372036854775808",
        "8388608 t"}) {
    SCOPED_TRACE(value);
    VELOX_ASSERT_THROW(
        PaimonTableOptions::parseMemorySize("k", value),
        "Paimon table option must be a memory size: k");
  }
}

TEST(PaimonTableOptionsTest, splitList) {
  EXPECT_THAT(
      PaimonTableOptions::splitList("a,b , c"),
      testing::ElementsAre("a", "b ", " c"));
  // A value without commas stays whole, even when empty.
  EXPECT_THAT(PaimonTableOptions::splitList(""), testing::ElementsAre(""));
  EXPECT_THAT(
      PaimonTableOptions::splitList(" a "), testing::ElementsAre(" a "));
  // Trailing empty fields are dropped, but not leading or inner ones.
  EXPECT_THAT(
      PaimonTableOptions::splitList(",a,,b,,"),
      testing::ElementsAre("", "a", "", "b"));
  EXPECT_THAT(PaimonTableOptions::splitList(",,"), testing::IsEmpty());
}

} // namespace
} // namespace facebook::velox::connector::paimon
