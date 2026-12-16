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
#include "velox/experimental/cudf/exec/CudfConversion.h"
#include "velox/experimental/cudf/exec/CudfPrestoExchange.h"
#include "velox/experimental/cudf/exec/ToCudf.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/compression/Compression.h"
#include "velox/core/QueryCtx.h"
#include "velox/exec/DefaultOutputBufferManager.h"
#include "velox/exec/Exchange.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/exec/SerializedPage.h"
#include "velox/exec/Task.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/LocalExchangeSource.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/exec/tests/utils/QueryAssertions.h"
#include "velox/exec/tests/utils/SerializedPageUtil.h"
#include "velox/serializers/PrestoSerializer.h"
#include "velox/serializers/PrestoSerializerSerializationUtils.h"
#include "velox/vector/VectorStream.h"

#include <cudf/types.hpp>

#include <fmt/format.h>
#include <folly/io/IOBuf.h>

#include <atomic>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

using namespace facebook::velox;
using namespace facebook::velox::exec;
using namespace facebook::velox::exec::test;
using facebook::velox::cudf_velox::CudfConfig;
using facebook::velox::cudf_velox::CudfPrestoExchange;
using facebook::velox::test::assertEqualVectors;

namespace {

using Config = std::unordered_map<std::string, std::string>;

// A GPU pipeline that receives Presto pages over the in-process exchange:
// the pages are decoded on the device by CudfPrestoExchange, or by
// exec::Exchange and CudfFromVelox when the switch is off, and both must hand
// on the rows the producer sent.
class PrestoExchangeTest : public OperatorTestBase {
 protected:
  void SetUp() override {
    OperatorTestBase::SetUp();
    exec::ExchangeSource::factories().clear();
    exec::ExchangeSource::registerFactory(createLocalExchangeSource);
    savedCpuFallback_ = CudfConfig::getInstance().allowCpuFallback;
    savedTimestampUnit_ = CudfConfig::getInstance().timestampUnit;
    // exec::Exchange has no GPU form, so the pipelines of the switched-off
    // runs need the fallback.
    CudfConfig::getInstance().allowCpuFallback = true;
    cudf_velox::registerCudf();
  }

  void TearDown() override {
    bufferManager_->setListenerFactory(nullptr);
    releaseTasks();
    cudf_velox::unregisterCudf();
    CudfConfig::getInstance().allowCpuFallback = savedCpuFallback_;
    CudfConfig::getInstance().timestampUnit = savedTimestampUnit_;
    OperatorTestBase::TearDown();
  }

  // Cancels every task that is still alive, takes its output buffer out of
  // the buffer manager and waits until the tasks are deleted. Every task of
  // the process is one a test of this fixture made. A test that stops half
  // way can leave a producer waiting for its consumer, or a producer that
  // never ran, which the buffer manager keeps alive and which cancelling
  // alone does not take out of it. OperatorTestBase throws from TearDown()
  // and from its destructor over a task that outlives the test, and the
  // second throw ends the process with the tests that have not run yet.
  void releaseTasks() {
    for (const auto& task : Task::getRunningTasks()) {
      task->requestCancel();
      bufferManager_->removeTask(task->taskId());
    }
    fedTasks_.clear();
    producers_.clear();
    // The drivers of a cancelled task leave it on their own threads, and the
    // device memory of their operators has to be gone before the memory
    // resources are.
    try {
      waitForAllTasksToBeDeleted(kMaxTaskReleaseWaitUs);
    } catch (const VeloxException& e) {
      ADD_FAILURE() << "Tasks outlive the test: " << e.message();
    }
  }

  // Task ids are unique within the process: a finished task removes the
  // output buffer of its id.
  static std::string makeTaskId() {
    static std::atomic<int> taskCounter{0};
    return fmt::format("local://presto-exchange-test-{}", ++taskCounter);
  }

  static exec::Split remoteSplit(const std::string& taskId) {
    return exec::Split(std::make_shared<RemoteConnectorSplit>(taskId));
  }

  std::shared_ptr<Task> makeTask(
      const std::string& taskId,
      const core::PlanNodePtr& plan,
      Config config) {
    return Task::create(
        taskId,
        core::PlanFragment{plan},
        0,
        core::QueryCtx::create(
            executor_.get(), core::QueryConfig(std::move(config))),
        Task::ExecutionMode::kParallel);
  }

  // Starts a task that sends 'inputs' to one consumer and returns its id.
  // The pages come from CudfPrestoOutput unless 'config' says otherwise.
  std::string startProducer(
      const std::vector<RowVectorPtr>& inputs,
      Config config = {}) {
    const auto taskId = makeTaskId();
    auto plan =
        PlanBuilder().values(inputs).partitionedOutput({}, 1).planNode();
    auto task = makeTask(taskId, plan, std::move(config));
    producers_.push_back(task);
    task->start(1);
    return taskId;
  }

  // The config of a producer that serializes its pages on the CPU.
  static Config cpuProducer() {
    return {{CudfConfig::kCudfEnabled, "false"}};
  }

  // Makes the output buffer of a producer that never runs, fills it with
  // 'pages' and returns the producer's task id. An output buffer counts the
  // rows it holds, so every page carries its row count, as the pages of a
  // producer do; the pages an exchange receives carry none.
  std::string feedPages(
      std::vector<std::unique_ptr<SerializedPageBase>> pages) {
    for (const auto& page : pages) {
      VELOX_CHECK(
          page->numRows().has_value(),
          "A page fed to an output buffer must carry its row count");
    }
    const auto taskId = makeTaskId();
    auto plan = PlanBuilder().values(std::vector<RowVectorPtr>{}).planNode();
    auto task = makeTask(taskId, plan, {});
    fedTasks_.push_back(task);
    bufferManager_->initializeTask(
        task, core::PartitionedOutputNode::Kind::kPartitioned, 1, 1);
    for (auto& page : pages) {
      ContinueFuture unused;
      bufferManager_->enqueue(taskId, 0, std::move(page), &unused);
    }
    bufferManager_->noMoreData(taskId);
    return taskId;
  }

  // 'vector' as one page of the iterative Presto serializer, which writes
  // flat blocks whatever the encoding of the vector.
  std::unique_ptr<SerializedPageBase> flatPage(const RowVectorPtr& vector) {
    return toSerializedPage(vector, "Presto", bufferManager_, pool());
  }

  // 'vector' as one page of the batch Presto serializer, which keeps a
  // dictionary as a DICTIONARY block.
  std::unique_ptr<SerializedPageBase> encodedPage(const RowVectorPtr& vector) {
    serializer::presto::PrestoVectorSerde::PrestoOptions options;
    options.preserveEncodings = true;
    auto batchSerializer =
        getNamedVectorSerde("Presto")->createBatchSerializer(pool(), &options);
    IOBufOutputStream stream(*pool());
    batchSerializer->serialize(vector, &stream);
    return std::make_unique<PrestoSerializedPage>(
        stream.getIOBuf(), nullptr, vector->size());
  }

  // A Presto page of 'rowType', whose columns all have a flat block,
  // without a row.
  static std::unique_ptr<SerializedPageBase> emptyPage(
      const RowTypePtr& rowType) {
    std::string body;
    auto append = [](std::string& bytes, auto value) {
      bytes.append(reinterpret_cast<const char*>(&value), sizeof(value));
    };
    append(body, static_cast<int32_t>(rowType->size()));
    for (const auto& type : rowType->children()) {
      const auto name = serializer::presto::detail::typeToEncodingName(type);
      append(body, static_cast<int32_t>(name.size()));
      body.append(name);
      // No row, no null flags and, for strings, no bytes.
      append(body, int32_t{0});
      append(body, int8_t{0});
      if (type->kind() == TypeKind::VARCHAR ||
          type->kind() == TypeKind::VARBINARY) {
        append(body, int32_t{0});
      }
    }
    std::string page;
    append(page, int32_t{0});
    append(page, int8_t{0});
    append(page, static_cast<int32_t>(body.size()));
    append(page, static_cast<int32_t>(body.size()));
    append(page, int64_t{0});
    page.append(body);
    return std::make_unique<PrestoSerializedPage>(
        folly::IOBuf::copyBuffer(page.data(), page.size()), nullptr, 0);
  }

  // The bytes of 'pages' back to back as one serialized page of all their
  // rows.
  static std::unique_ptr<SerializedPageBase> joinPages(
      const std::vector<std::unique_ptr<SerializedPageBase>>& pages) {
    std::string bytes;
    int64_t numRows{0};
    for (const auto& page : pages) {
      auto iobuf = page->getIOBuf();
      iobuf->coalesce();
      bytes.append(
          reinterpret_cast<const char*>(iobuf->data()), iobuf->length());
      const auto numPageRows = page->numRows();
      VELOX_CHECK(
          numPageRows.has_value(), "A page to join must carry its row count");
      numRows += *numPageRows;
    }
    return std::make_unique<PrestoSerializedPage>(
        folly::IOBuf::copyBuffer(bytes.data(), bytes.size()),
        nullptr,
        numRows);
  }

  struct Run {
    // The rows the pipeline handed on.
    RowVectorPtr rows;
    std::shared_ptr<Task> task;
    core::PlanNodeId exchangeId;

    // The operators that ran the exchange plan node.
    std::set<std::string> exchangeOperators() const {
      const auto planStats = toPlanStats(task->taskStats());
      std::set<std::string> types;
      for (const auto& [type, stats] :
           planStats.at(exchangeId).operatorStats) {
        types.insert(type);
      }
      return types;
    }

    // The sum of a runtime stat of CudfPrestoExchange, 0 when it has none.
    int64_t stat(const char* name) const {
      const auto planStats = toPlanStats(task->taskStats());
      const auto& operators = planStats.at(exchangeId).operatorStats;
      const auto it = operators.find(CudfPrestoExchange::kOperatorType);
      if (it == operators.end()) {
        return 0;
      }
      const auto metric = it->second->customStats.find(name);
      return metric == it->second->customStats.end() ? 0 : metric->second.sum;
    }
  };

  // Runs an exchange of 'rowType' rows from 'producerTaskId' behind a GPU
  // projection of every column, with one driver.
  Run consume(
      const RowTypePtr& rowType,
      const std::string& producerTaskId,
      bool gpuDecode,
      Config config = {}) {
    Run run;
    PlanBuilder builder;
    builder.exchange(rowType, "Presto").capturePlanNodeId(run.exchangeId);
    auto plan = builder.project(rowType->names()).planNode();
    config[CudfConfig::kCudfPrestoExchangeGpuDecodeEnabled] =
        gpuDecode ? "true" : "false";
    run.rows = AssertQueryBuilder(plan)
                   .configs(config)
                   .split(remoteSplit(producerTaskId))
                   .copyResults(pool(), run.task);
    return run;
  }

  // Sends 'inputs' through the exchange twice, decoded on the device and on
  // the CPU, and checks that both runs hand on the rows of 'inputs' in their
  // order. Returns the device run.
  Run assertRoundTrip(
      const std::vector<RowVectorPtr>& inputs,
      const Config& producerConfig = {},
      const Config& consumerConfig = {}) {
    const auto rowType = asRowType(inputs.front()->type());
    const auto expected = concat(inputs);

    auto gpu = consume(
        rowType, startProducer(inputs, producerConfig), true, consumerConfig);
    EXPECT_EQ(
        gpu.exchangeOperators(),
        std::set<std::string>{CudfPrestoExchange::kOperatorType});
    assertEqualVectors(expected, gpu.rows);

    auto cpu = consume(
        rowType, startProducer(inputs, producerConfig), false, consumerConfig);
    EXPECT_EQ(cpu.exchangeOperators(), std::set<std::string>{"Exchange"});
    assertEqualVectors(expected, cpu.rows);
    return gpu;
  }

  RowVectorPtr concat(const std::vector<RowVectorPtr>& vectors) {
    VELOX_CHECK(!vectors.empty());
    vector_size_t total = 0;
    for (const auto& vector : vectors) {
      total += vector->size();
    }
    auto result =
        BaseVector::create<RowVector>(vectors.front()->type(), total, pool());
    vector_size_t offset = 0;
    for (const auto& vector : vectors) {
      result->copy(vector.get(), offset, 0, vector->size());
      offset += vector->size();
    }
    return result;
  }

  // Rows of every type with a flat Presto block the device decodes, with
  // nulls in every column when 'withNulls'. Timestamps are whole
  // milliseconds, which the Presto serde carries exactly.
  RowVectorPtr makeFlatRows(vector_size_t size, int seed, bool withNulls) {
    auto nulls = [&](int n) -> std::function<bool(vector_size_t)> {
      if (!withNulls) {
        return nullptr;
      }
      return nullEvery(n, seed % n);
    };
    return makeRowVector(
        {"b",
         "t",
         "s",
         "i",
         "l",
         "r",
         "d",
         "v",
         "vb",
         "ts",
         "dt",
         "sd",
         "ld",
         "iv"},
        {
            makeFlatVector<bool>(
                size,
                [&](auto row) { return (row + seed) % 3 == 0; },
                nulls(2)),
            makeFlatVector<int8_t>(
                size, [&](auto row) { return row * 7 + seed; }, nulls(3)),
            makeFlatVector<int16_t>(
                size, [&](auto row) { return row * 31 - seed; }, nulls(5)),
            makeFlatVector<int32_t>(
                size,
                [&](auto row) { return row * 1001 - 500 * seed; },
                nulls(7)),
            makeFlatVector<int64_t>(
                size,
                [&](auto row) { return row * 1'000'000'007LL - seed; },
                nulls(11)),
            makeFlatVector<float>(
                size, [&](auto row) { return row * 0.5f - seed; }, nulls(13)),
            makeFlatVector<double>(
                size, [&](auto row) { return row * 1e-3 + seed; }, nulls(17)),
            makeFlatVector<StringView>(
                size,
                [&](auto row) {
                  // Inline and long strings, and empty strings.
                  if ((row + seed) % 4 == 0) {
                    return StringView();
                  }
                  stringBuffer_ = fmt::format(
                      "{}-{}-{}",
                      row,
                      seed,
                      std::string((row + seed) % 29, 'x'));
                  return StringView(stringBuffer_);
                },
                nulls(4)),
            makeFlatVector<StringView>(
                size,
                [&](auto row) {
                  stringBuffer_ = fmt::format("{:02x}{}", row % 256, seed);
                  return StringView(stringBuffer_);
                },
                nulls(6),
                VARBINARY()),
            makeFlatVector<Timestamp>(
                size,
                [&](auto row) {
                  return Timestamp::fromMillis(
                      (row - size / 2) * 86'400'123LL + seed);
                },
                nulls(8)),
            makeFlatVector<int32_t>(
                size,
                [&](auto row) { return row - 10'000 + seed; },
                nulls(9),
                DATE()),
            makeFlatVector<int64_t>(
                size,
                [&](auto row) { return (row - size / 3) * 12'345LL + seed; },
                nulls(10),
                DECIMAL(10, 2)),
            makeFlatVector<int128_t>(
                size,
                [&](auto row) {
                  return (static_cast<int128_t>(row - size / 2) << 70) +
                      row * 99'999LL - seed;
                },
                nulls(12),
                DECIMAL(30, 5)),
            makeFlatVector<int64_t>(
                size,
                [&](auto row) { return row * 3'600'000LL - seed; },
                nulls(14),
                INTERVAL_DAY_TIME()),
        });
  }

  // The time TearDown() gives cancelled tasks to be deleted, ten times what
  // OperatorTestBase waits before it throws.
  static constexpr uint64_t kMaxTaskReleaseWaitUs{30'000'000};

  const std::shared_ptr<DefaultOutputBufferManager> bufferManager_{
      DefaultOutputBufferManager::getInstanceRef()};
  // The producers the test started and the ones that never run, kept until
  // TearDown().
  std::vector<std::shared_ptr<Task>> producers_;
  std::vector<std::shared_ptr<Task>> fedTasks_;
  std::string stringBuffer_;
  bool savedCpuFallback_{true};
  cudf::type_id savedTimestampUnit_{cudf::type_id::TIMESTAMP_NANOSECONDS};
};

TEST_F(PrestoExchangeTest, flatTypes) {
  for (bool withNulls : {false, true}) {
    SCOPED_TRACE(fmt::format("withNulls = {}", withNulls));
    // Row counts that are not multiples of 8 or 32 leave partial null bytes
    // and mask words at the page ends.
    const std::vector<RowVectorPtr> inputs = {
        makeFlatRows(1'000, 1, withNulls),
        makeFlatRows(777, 2, withNulls),
        makeFlatRows(1'493, 3, withNulls)};

    // Pages of CudfPrestoOutput.
    auto run = assertRoundTrip(inputs);
    EXPECT_GT(run.stat(CudfPrestoExchange::kDevicePages), 0);
    EXPECT_GT(run.stat(CudfPrestoExchange::kDeviceBytes), 0);
    EXPECT_EQ(run.stat(CudfPrestoExchange::kHostPages), 0);

    // Pages of the CPU serializer.
    run = assertRoundTrip(inputs, cpuProducer());
    EXPECT_GT(run.stat(CudfPrestoExchange::kDevicePages), 0);
    EXPECT_EQ(run.stat(CudfPrestoExchange::kHostPages), 0);
  }
}

TEST_F(PrestoExchangeTest, allNullAndEmptyStrings) {
  // Columns without a single value: the blocks hold null bytes only, and the
  // string blocks no bytes.
  constexpr vector_size_t kSize = 100;
  auto input = makeRowVector(
      {"l", "v", "e", "ld"},
      {
          makeFlatVector<int64_t>(
              kSize, [](auto row) { return row; }, nullEvery(1)),
          makeFlatVector<StringView>(
              kSize,
              [](auto /*row*/) { return StringView("x"); },
              nullEvery(1)),
          makeFlatVector<StringView>(
              kSize, [](auto /*row*/) { return StringView(); }),
          makeFlatVector<int128_t>(
              kSize,
              [](auto row) { return -static_cast<int128_t>(row); },
              nullEvery(1),
              DECIMAL(30, 5)),
      });
  assertRoundTrip({input});
  assertRoundTrip({input}, cpuProducer());
}

TEST_F(PrestoExchangeTest, manySmallPagesInOneBatch) {
  // Pages of about a kilobyte: hundreds of pages, one device batch and one
  // host-to-device copy.
  const std::vector<RowVectorPtr> inputs = {
      makeFlatRows(4'000, 4, true), makeFlatRows(4'001, 5, false)};
  auto run = assertRoundTrip(
      inputs, {{CudfConfig::kCudfPrestoOutputPageBytes, "1024"}});
  EXPECT_GT(run.stat(CudfPrestoExchange::kDevicePages), 100);
  EXPECT_EQ(run.stat(CudfPrestoExchange::kHostToDeviceCopies), 1);
  EXPECT_EQ(run.stat(CudfPrestoExchange::kHostPages), 0);

  // Batches that end with the page that takes them to 500 rows: several
  // batches, a copy each.
  run = assertRoundTrip(
      inputs,
      {{CudfConfig::kCudfPrestoOutputPageBytes, "1024"}},
      {{cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "500"}});
  EXPECT_GT(run.stat(CudfPrestoExchange::kHostToDeviceCopies), 2);
}

TEST_F(PrestoExchangeTest, pinnedStaging) {
  // The page bodies of a batch are gathered in a buffer of the pinned arena,
  // and in pool memory when the query keeps out of the arena. The rows are
  // the same either way.
  const std::vector<RowVectorPtr> inputs = {
      makeFlatRows(4'000, 4, true), makeFlatRows(4'001, 5, false)};
  {
    auto run = assertRoundTrip(inputs);
    EXPECT_GT(run.stat(CudfPrestoExchange::kPinnedStagingBatches), 0);
    EXPECT_EQ(
        run.stat(CudfPrestoExchange::kPinnedStagingBatches),
        run.stat(CudfPrestoExchange::kHostToDeviceCopies));
  }
  {
    // Several batches: each takes its buffer and gives it back.
    auto run = assertRoundTrip(
        inputs,
        {{CudfConfig::kCudfPrestoOutputPageBytes, "1024"}},
        {{cudf_velox::CudfFromVelox::kGpuBatchSizeRows, "500"}});
    EXPECT_GT(run.stat(CudfPrestoExchange::kPinnedStagingBatches), 2);
    EXPECT_EQ(
        run.stat(CudfPrestoExchange::kPinnedStagingBatches),
        run.stat(CudfPrestoExchange::kHostToDeviceCopies));
  }
  {
    // Switched off for the query.
    auto run = assertRoundTrip(
        inputs,
        {},
        {{CudfConfig::kCudfPrestoExchangePinnedStagingBytes, "0"}});
    EXPECT_GT(run.stat(CudfPrestoExchange::kHostToDeviceCopies), 0);
    EXPECT_EQ(run.stat(CudfPrestoExchange::kPinnedStagingBatches), 0);
  }
}

TEST_F(PrestoExchangeTest, checksummedPages) {
  // With the Presto listener installed, as Prestissimo installs it, every
  // page carries the CRC32 the decoder verifies.
  bufferManager_->setListenerFactory([]() {
    return std::make_unique<serializer::presto::PrestoOutputStreamListener>();
  });
  const std::vector<RowVectorPtr> inputs = {makeFlatRows(3'000, 6, true)};
  auto run = assertRoundTrip(inputs);
  EXPECT_EQ(run.stat(CudfPrestoExchange::kHostPages), 0);
  run = assertRoundTrip(inputs, cpuProducer());
  EXPECT_EQ(run.stat(CudfPrestoExchange::kHostPages), 0);

  // A damaged page is left to the Presto deserializer, which rejects it as
  // it does without the device decode.
  auto page = flatPage(inputs.front());
  auto bytes = page->getIOBuf();
  bytes->coalesce();
  // The codec marker follows the row count. With its checksum bit set, the
  // damage below is what the CRC is there to find.
  constexpr size_t kCodecMarkerOffset{sizeof(int32_t)};
  ASSERT_GT(bytes->length(), kCodecMarkerOffset);
  ASSERT_NE(
      bytes->data()[kCodecMarkerOffset] &
          serializer::presto::detail::kCheckSumBitMask,
      0);
  auto damaged = folly::IOBuf::copyBuffer(bytes->data(), bytes->length());
  damaged->writableData()[damaged->length() / 2] ^= 0x5a;
  const auto rowType = asRowType(inputs.front()->type());
  for (bool gpuDecode : {true, false}) {
    SCOPED_TRACE(fmt::format("gpuDecode = {}", gpuDecode));
    std::vector<std::unique_ptr<SerializedPageBase>> pages;
    // The row count is the one of the page as it was serialized: an output
    // buffer takes no page without one.
    pages.push_back(
        std::make_unique<PrestoSerializedPage>(
            damaged->clone(), nullptr, inputs.front()->size()));
    VELOX_ASSERT_THROW(
        consume(rowType, feedPages(std::move(pages)), gpuDecode), "corrupted");
  }
}

TEST_F(PrestoExchangeTest, compressedPages) {
  // Under an LZ4 shuffle compression the CPU serializer compresses the pages
  // that shrink, and CudfPrestoOutput does with its LZ4 switched on.
  const Config lz4{{core::QueryConfig::kShuffleCompressionKind, "lz4"}};
  const std::vector<RowVectorPtr> inputs = {
      makeRowVector(
          {"l", "v"},
          {
              makeFlatVector<int64_t>(
                  20'000, [](auto row) { return row / 64; }, nullEvery(5)),
              makeFlatVector<StringView>(
                  20'000,
                  [](auto row) {
                    return StringView(row % 3 == 0 ? "alpha" : "beta-gamma");
                  },
                  nullEvery(7)),
          }),
  };

  Config cpuLz4 = lz4;
  cpuLz4[CudfConfig::kCudfEnabled] = "false";
  auto run = assertRoundTrip(inputs, cpuLz4, lz4);
  EXPECT_GT(run.stat(CudfPrestoExchange::kDevicePages), 0);
  EXPECT_EQ(run.stat(CudfPrestoExchange::kHostPages), 0);

  Config gpuLz4 = lz4;
  gpuLz4[CudfConfig::kCudfPrestoOutputCompression] = "lz4";
  run = assertRoundTrip(inputs, gpuLz4, lz4);
  EXPECT_GT(run.stat(CudfPrestoExchange::kDevicePages), 0);
  EXPECT_EQ(run.stat(CudfPrestoExchange::kHostPages), 0);
}

TEST_F(PrestoExchangeTest, severalPagesInOneSerializedPage) {
  // The exchange may hand on several Presto pages as one serialized page; a
  // page without rows among them adds nothing.
  const auto first = makeFlatRows(100, 7, true);
  const auto second = makeFlatRows(33, 8, false);
  const auto rowType = asRowType(first->type());
  const auto expected = concat({first, second});
  std::vector<std::unique_ptr<SerializedPageBase>> parts;
  parts.push_back(flatPage(first));
  parts.push_back(emptyPage(rowType));
  parts.push_back(flatPage(second));

  // The Presto deserializer reads the same bytes with the switch off: the
  // page without rows, which no serializer of this tree wrote, is a page to
  // it as well.
  for (bool gpuDecode : {true, false}) {
    SCOPED_TRACE(fmt::format("gpuDecode = {}", gpuDecode));
    std::vector<std::unique_ptr<SerializedPageBase>> pages;
    pages.push_back(joinPages(parts));
    auto run = consume(rowType, feedPages(std::move(pages)), gpuDecode);
    assertEqualVectors(expected, run.rows);
    if (gpuDecode) {
      EXPECT_EQ(
          run.exchangeOperators(),
          std::set<std::string>{CudfPrestoExchange::kOperatorType});
      EXPECT_EQ(run.stat(CudfPrestoExchange::kDevicePages), 3);
      EXPECT_EQ(run.stat(CudfPrestoExchange::kHostPages), 0);
    }
  }
}

TEST_F(PrestoExchangeTest, dictionaryPageFallsBackToCpu) {
  // A DICTIONARY block has no device decode: the flat pages before it are
  // decoded on the device, the page and what follows it in the batch on the
  // CPU, and the rows keep the order of the pages.
  auto makeRows = [&](int seed) {
    return makeRowVector(
        {"l", "v"},
        {
            makeFlatVector<int64_t>(
                50, [&](auto row) { return row * 10 + seed; }, nullEvery(6)),
            makeFlatVector<StringView>(
                50,
                [&](auto row) {
                  stringBuffer_ = fmt::format("string-{}-{}", seed, row);
                  return StringView(stringBuffer_);
                },
                nullEvery(4)),
        });
  };
  const auto flat = makeRows(1);
  const auto base = makeRows(2);
  auto indices = makeIndices(50, [](auto row) { return 49 - row; });
  const auto dictionary = makeRowVector(
      {"l", "v"},
      {base->childAt(0), wrapInDictionary(indices, 50, base->childAt(1))});
  const auto last = makeRows(3);
  const auto rowType = asRowType(flat->type());
  const auto expected = concat({flat, dictionary, last});

  for (bool gpuDecode : {true, false}) {
    SCOPED_TRACE(fmt::format("gpuDecode = {}", gpuDecode));
    std::vector<std::unique_ptr<SerializedPageBase>> pages;
    pages.push_back(flatPage(flat));
    pages.push_back(encodedPage(dictionary));
    pages.push_back(flatPage(last));
    auto run = consume(rowType, feedPages(std::move(pages)), gpuDecode);
    assertEqualVectors(expected, run.rows);
    if (gpuDecode) {
      EXPECT_EQ(run.stat(CudfPrestoExchange::kDevicePages), 1);
      EXPECT_EQ(run.stat(CudfPrestoExchange::kHostPages), 2);
      EXPECT_EQ(run.stat(CudfPrestoExchange::kHostPagesEncoding), 2);
    }
  }
}

TEST_F(PrestoExchangeTest, timestampUnits) {
  // The pages carry milliseconds; the device scales them to the unit cuDF
  // holds timestamps in, as the host conversion does.
  const std::vector<RowVectorPtr> inputs = {
      makeRowVector({makeFlatVector<Timestamp>(
          1'000,
          [](auto row) {
            return Timestamp::fromMillis((row - 500) * 86'400'123LL);
          },
          nullEvery(9))}),
  };
  for (const auto unit :
       {cudf::type_id::TIMESTAMP_SECONDS,
        cudf::type_id::TIMESTAMP_MILLISECONDS,
        cudf::type_id::TIMESTAMP_MICROSECONDS,
        cudf::type_id::TIMESTAMP_NANOSECONDS}) {
    SCOPED_TRACE(fmt::format("unit = {}", static_cast<int>(unit)));
    CudfConfig::getInstance().timestampUnit = unit;
    const auto rowType = asRowType(inputs.front()->type());
    auto gpu = consume(rowType, startProducer(inputs, cpuProducer()), true);
    auto cpu = consume(rowType, startProducer(inputs, cpuProducer()), false);
    EXPECT_EQ(
        gpu.exchangeOperators(),
        std::set<std::string>{CudfPrestoExchange::kOperatorType});
    EXPECT_EQ(gpu.stat(CudfPrestoExchange::kHostPages), 0);
    // Seconds drop the milliseconds on both paths.
    assertEqualVectors(cpu.rows, gpu.rows);
  }
}

TEST_F(PrestoExchangeTest, timestampOutOfRangeFallsBackToCpu) {
  // A timestamp that nanoseconds cannot hold: the device gives the batch
  // up, and the host conversion reports it as it does without the device
  // decode.
  CudfConfig::getInstance().timestampUnit =
      cudf::type_id::TIMESTAMP_NANOSECONDS;
  auto input = makeRowVector({makeFlatVector<Timestamp>(
      10, [](auto row) { return Timestamp(row * 100'000'000'000LL, 0); })});
  const auto rowType = asRowType(input->type());
  for (bool gpuDecode : {true, false}) {
    VELOX_ASSERT_THROW(
        consume(rowType, startProducer({input}, cpuProducer()), gpuDecode),
        "Could not convert Timestamp");
  }
}

TEST_F(PrestoExchangeTest, emptyExchange) {
  auto input = makeFlatRows(100, 10, true);
  const auto rowType = asRowType(input->type());
  std::vector<std::unique_ptr<SerializedPageBase>> pages;
  auto run = consume(rowType, feedPages(std::move(pages)), true);
  EXPECT_EQ(run.rows->size(), 0);
  EXPECT_EQ(
      run.exchangeOperators(),
      std::set<std::string>{CudfPrestoExchange::kOperatorType});
}

TEST_F(PrestoExchangeTest, nestedTypeKeepsCpuExchange) {
  // An ARRAY column has no flat block: the exchange stays exec::Exchange
  // with the switch on.
  auto input = makeRowVector(
      {"l", "a"},
      {
          makeFlatVector<int64_t>(100, [](auto row) { return row; }),
          makeArrayVector<int64_t>(
              100,
              [](auto row) { return row % 4; },
              [](auto row) { return row; }),
      });
  const auto rowType = asRowType(input->type());
  auto run = consume(rowType, startProducer({input}, cpuProducer()), true);
  EXPECT_EQ(run.exchangeOperators(), std::set<std::string>{"Exchange"});
  assertEqualVectors(input, run.rows);
}

TEST_F(PrestoExchangeTest, deadNullJoinKeysAreDroppedOnDevice) {
  // The build side of an inner join arrives over the exchange with a NULL in
  // most keys: those rows never match, so the exchange drops them right
  // after the decode, as CudfFromVelox drops them on the host.
  auto build = makeRowVector(
      {"bk", "bv"},
      {
          makeFlatVector<int64_t>(
              2'000,
              [](auto row) { return row % 100; },
              [](auto row) { return row % 4 != 0; }),
          makeFlatVector<StringView>(
              2'000,
              [&](auto row) {
                stringBuffer_ = fmt::format("build-{}", row);
                return StringView(stringBuffer_);
              }),
      });
  auto probe = makeRowVector(
      {"pk"},
      {makeFlatVector<int64_t>(
          300, [](auto row) { return row % 150; }, nullEvery(11))});
  const auto buildType = asRowType(build->type());

  RowVectorPtr reference;
  for (bool gpuDecode : {false, true}) {
    SCOPED_TRACE(fmt::format("gpuDecode = {}", gpuDecode));
    auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
    core::PlanNodeId exchangeId;
    auto plan = PlanBuilder(planNodeIdGenerator)
                    .values({probe})
                    .hashJoin(
                        {"pk"},
                        {"bk"},
                        PlanBuilder(planNodeIdGenerator)
                            .exchange(buildType, "Presto")
                            .capturePlanNodeId(exchangeId)
                            .planNode(),
                        "",
                        {"pk", "bv"})
                    .planNode();
    std::shared_ptr<Task> task;
    auto rows =
        AssertQueryBuilder(plan)
            .config(
                CudfConfig::kCudfPrestoExchangeGpuDecodeEnabled,
                gpuDecode ? "true" : "false")
            .split(exchangeId, remoteSplit(startProducer({build})))
            .copyResults(pool(), task);
    if (!gpuDecode) {
      reference = rows;
      continue;
    }
    EXPECT_TRUE(assertEqualResults({reference}, {rows}));
    const auto planStats = toPlanStats(task->taskStats());
    const auto& operators = planStats.at(exchangeId).operatorStats;
    ASSERT_EQ(operators.count(CudfPrestoExchange::kOperatorType), 1);
    const auto& stats =
        operators.at(CudfPrestoExchange::kOperatorType)->customStats;
    ASSERT_EQ(stats.count(cudf_velox::CudfFromVelox::kDroppedNullKeyRows), 1);
    EXPECT_EQ(
        stats.at(cudf_velox::CudfFromVelox::kDroppedNullKeyRows).sum, 1'500);
  }
}

// Stays the last test of the file: if TearDown() leaves the task behind, the
// base class ends the process here, and no other test is lost with it.
TEST_F(PrestoExchangeTest, abandonedProducerIsReleased) {
  // What a test leaves behind when it throws between making an output buffer
  // and consuming it: a producer that never ran, with a page nobody fetches,
  // that the buffer manager alone keeps alive. TearDown() cancels it and
  // takes its buffer away.
  const auto taskId = makeTaskId();
  auto plan = PlanBuilder().values(std::vector<RowVectorPtr>{}).planNode();
  auto task = makeTask(taskId, plan, {});
  bufferManager_->initializeTask(
      task, core::PartitionedOutputNode::Kind::kPartitioned, 1, 1);
  ContinueFuture unused;
  bufferManager_->enqueue(
      taskId, 0, flatPage(makeFlatRows(10, 11, false)), &unused);
  task.reset();

  const auto tasks = Task::getRunningTasks();
  ASSERT_EQ(tasks.size(), 1);
  EXPECT_EQ(tasks.front()->taskId(), taskId);
  EXPECT_TRUE(tasks.front()->isRunning());
}

} // namespace
