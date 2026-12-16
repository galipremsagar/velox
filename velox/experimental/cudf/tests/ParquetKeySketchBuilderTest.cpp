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

#include "velox/experimental/cudf/connectors/hive/ParquetKeySketchBuilder.h"

#include "velox/experimental/cudf/tests/ParquetByteArrayPages.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <atomic>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {

using namespace facebook::velox::cudf_velox::connector::hive::test;
using Submit = ParquetKeySketchBuilder::Submit;

constexpr uint64_t kCacheBytes = 64ULL << 20;

// The column chunks of test files, by path and chunk offset, as the files
// hold them.
struct TestFiles {
  std::mutex mutex;
  std::map<std::string, std::map<uint64_t, std::string>> chunks;
  // Reads of chunk bytes, and what the next reads do instead of reading.
  std::atomic<int> numReads{0};
  std::atomic<int> numFailingReads{0};
  std::atomic<bool> throwOnRead{false};
  // Set while a read is held back, and what releases it.
  std::atomic<bool> holdReads{false};
  std::atomic<int> numHeldReads{0};
};

class TestChunkReader : public KeySketchChunkReader {
 public:
  TestChunkReader(TestFiles& files, std::string path)
      : files_(files), path_(std::move(path)) {}

  KeySketchRefusal read(const KeySketchChunk& chunk, const Use& use) override {
    ++files_.numReads;
    if (files_.holdReads) {
      ++files_.numHeldReads;
      while (files_.holdReads) {
        std::this_thread::yield();
      }
    }
    if (files_.throwOnRead) {
      throw std::runtime_error("storage is away");
    }
    if (files_.numFailingReads > 0) {
      --files_.numFailingReads;
      return KeySketchRefusal::kReadError;
    }
    std::string bytes;
    {
      std::lock_guard<std::mutex> lock(files_.mutex);
      bytes = files_.chunks.at(path_).at(chunk.offset);
    }
    ++readStats_.numStorageChunks;
    readStats_.storageBytes += bytes.size();
    return useFileBytes(
        chunk, reinterpret_cast<const uint8_t*>(bytes.data()), use);
  }

 private:
  TestFiles& files_;
  const std::string path_;
};

// Runs the tasks it is given when the test says so, on the test's thread.
class ManualExecutor {
 public:
  void add(std::function<void()> task) {
    std::lock_guard<std::mutex> lock(mutex_);
    tasks_.push_back(std::move(task));
  }

  size_t numTasks() {
    std::lock_guard<std::mutex> lock(mutex_);
    return tasks_.size();
  }

  // Runs the task that waits longest, if any, and returns whether one ran.
  // The task is destroyed before the call returns, as an executor does.
  bool runOne() {
    std::function<void()> task;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (tasks_.empty()) {
        return false;
      }
      task = std::move(tasks_.front());
      tasks_.pop_front();
    }
    task();
    return true;
  }

  // Runs the waiting tasks and those they add.
  void run() {
    while (runOne()) {
    }
  }

  // Drops the waiting tasks without running them, as an executor that shuts
  // down may.
  void drop() {
    std::deque<std::function<void()>> dropped;
    std::lock_guard<std::mutex> lock(mutex_);
    dropped.swap(tasks_);
  }

 private:
  std::mutex mutex_;
  std::deque<std::function<void()>> tasks_;
};

std::vector<std::string> ids(int file, int rowGroup, int count) {
  std::vector<std::string> values;
  for (int i = 0; i < count; ++i) {
    values.push_back(
        "id-" + std::to_string(file) + "-" + std::to_string(rowGroup) + "-" +
        std::to_string(i * 7'919));
  }
  return values;
}

class ParquetKeySketchBuilderTest : public testing::Test {
 protected:
  // Adds a chunk of 'pages' under 'codec' to the file 'path' as its next row
  // group of 'numRows' rows and returns what the footer says about it.
  KeySketchChunk addChunk(
      const std::string& path,
      Codec codec,
      const std::vector<ByteArrayPage>& pages,
      int64_t numRows) {
    const auto bytes = byteArrayChunk(codec, pages);
    std::lock_guard<std::mutex> lock(files_.mutex);
    auto& chunks = files_.chunks[path];
    const uint64_t offset = 4 + 100'000 * chunks.size();
    KeySketchChunk chunk;
    chunk.rowGroupFileOffset = static_cast<int64_t>(offset);
    chunk.numRows = numRows;
    chunk.offset = offset;
    chunk.compressedSize = bytes.size();
    chunk.codec = static_cast<int32_t>(codec);
    for (const auto& page : pages) {
      chunk.uncompressedSize +=
          byteArrayPageHeader(page, 0).size() + page.body.size();
      if (page.type == kDataPage || page.type == kDataPageV2) {
        chunk.numValues += page.numValues;
      }
    }
    chunk.dataPageOffset = static_cast<int64_t>(offset);
    chunks.emplace(offset, bytes);
    return chunk;
  }

  static KeySketchKey keyOf(const std::string& path) {
    return KeySketchKey{
        .path = path,
        .fileSize = 1'000'000,
        .modificationTime = 1,
        .column = "id"};
  }

  static KeySketchBuildRequest requestOf(
      std::vector<KeySketchChunk> chunks,
      int32_t maxDefinitionLevel = 0) {
    KeySketchBuildRequest request;
    request.chunks = std::move(chunks);
    request.maxDefinitionLevel = maxDefinitionLevel;
    request.bitsPerKey = 26.4;
    request.maxChunkBytes = 16 << 20;
    return request;
  }

  ParquetKeySketchBuilder::Options options() {
    ParquetKeySketchBuilder::Options options;
    options.schedule = [this](std::function<void()> task) {
      executor_.add(std::move(task));
    };
    options.readerFactory = [this](const KeySketchBuildRequest& request) {
      return std::make_unique<TestChunkReader>(files_, request.key.path);
    };
    options.onRefusal =
        [this](const KeySketchKey&, size_t rowGroup, KeySketchRefusal refusal) {
          refused_.emplace_back(rowGroup, refusal);
        };
    options.cache = &cache_;
    return options;
  }

  Submit submit(
      ParquetKeySketchBuilder& builder,
      const std::string& path,
      const KeySketchBuildRequest& request,
      uint64_t cacheBytes = kCacheBytes) {
    return builder.submit(keyOf(path), cacheBytes, [&]() { return request; });
  }

  // The cached sketches of 'path' for the chunks of 'request'.
  ParquetKeySketchCache::SketchPtr
  cached(const std::string& path, const KeySketchBuildRequest& request) {
    std::vector<KeySketchRowGroupIdentity> identity;
    for (const auto& chunk : request.chunks) {
      identity.push_back(
          {.fileOffset = chunk.rowGroupFileOffset,
           .numRows = chunk.numRows,
           .chunkCompressedBytes =
               static_cast<int64_t>(chunk.compressedSize)});
    }
    return cache_.find(keyOf(path), identity).sketches;
  }

  static bool
  holds(const RowGroupKeySketch& rowGroup, const std::string& value) {
    return rowGroup.sketch != nullptr &&
        rowGroup.sketch->mayContain(KeySketch::hash(value));
  }

  TestFiles files_;
  ManualExecutor executor_;
  ParquetKeySketchCache cache_;
  std::vector<std::pair<size_t, KeySketchRefusal>> refused_;
};

TEST_F(ParquetKeySketchBuilderTest, buildsOneSketchPerRowGroup) {
  // Row groups in the forms a file can hold them: compressed PLAIN pages,
  // uncompressed PLAIN pages, a dictionary with a fallback to PLAIN.
  const auto first = ids(1, 0, 3'000);
  const auto second = ids(1, 1, 500);
  const auto third = ids(1, 2, 40);
  const auto request = requestOf(
      {addChunk("f", Codec::kZstd, {plainPage(first)}, 3'000),
       addChunk("f", Codec::kUncompressed, {plainPage(second)}, 500),
       addChunk(
           "f",
           Codec::kSnappy,
           {dictionaryPage({"a", "b"}), indexPage({0, 1, 1}, 1),
            plainPage(third)},
           43)});
  ParquetKeySketchBuilder builder(options());
  EXPECT_EQ(submit(builder, "f", request), Submit::kQueued);
  // Nothing is built by the request itself.
  EXPECT_EQ(cached("f", request), nullptr);
  EXPECT_EQ(files_.numReads, 0);
  executor_.run();
  ASSERT_TRUE(builder.waitUntilIdle(0));

  const auto sketches = cached("f", request);
  ASSERT_NE(sketches, nullptr);
  ASSERT_EQ(sketches->rowGroups.size(), 3U);
  // Every value tests positive in the sketch of its row group.
  const std::vector<std::vector<std::string>> values{first, second, third};
  for (size_t rowGroup = 0; rowGroup < 3; ++rowGroup) {
    SCOPED_TRACE(rowGroup);
    const auto& sketch = sketches->rowGroups[rowGroup];
    EXPECT_EQ(sketch.refusal, KeySketchRefusal::kNone);
    EXPECT_EQ(sketch.numNulls, 0);
    size_t numDenied = 0;
    for (const auto& value : values[rowGroup]) {
      numDenied += holds(sketch, value) ? 0 : 1;
    }
    EXPECT_EQ(numDenied, 0U);
  }
  EXPECT_TRUE(holds(sketches->rowGroups[2], "a"));
  EXPECT_TRUE(holds(sketches->rowGroups[2], "b"));
  // The values of another row group are ruled out.
  std::vector<uint64_t> others;
  for (const auto& value : second) {
    others.push_back(KeySketch::hash(value));
  }
  EXPECT_TRUE(keySketchRulesOut(*sketches, 2, others));
  EXPECT_FALSE(keySketchRulesOut(*sketches, 1, others));

  auto stats = builder.takeStats();
  EXPECT_EQ(stats.numBuilds, 1U);
  EXPECT_EQ(stats.numFailedBuilds, 0U);
  EXPECT_EQ(stats.numSketches, 3U);
  EXPECT_EQ(stats.numInsertedValues, 3'000U + 500U + 42U);
  EXPECT_EQ(
      stats.sketchBytes,
      KeySketch::numBytesFor(3'000, 26.4) + KeySketch::numBytesFor(500, 26.4) +
          KeySketch::numBytesFor(42, 26.4));
  EXPECT_EQ(stats.read.numStorageChunks, 3U);
  EXPECT_GT(stats.read.storageBytes, 0U);
  EXPECT_TRUE(refused_.empty());
  // Reported once.
  stats = builder.takeStats();
  EXPECT_EQ(stats.numBuilds, 0U);
  EXPECT_EQ(stats.numSketches, 0U);

  // The file column is built: a second request does nothing.
  EXPECT_EQ(submit(builder, "f", request), Submit::kAlreadyRequested);
  EXPECT_EQ(executor_.numTasks(), 0U);
}

TEST_F(ParquetKeySketchBuilderTest, nullsAreNotInTheSketch) {
  const auto values = ids(2, 0, 6);
  const std::vector<bool> defined{
      true, false, true, true, false, false, true, true, true, false};
  auto chunk = addChunk(
      "f",
      Codec::kZstd,
      {plainPage(values, definitionLevels(defined, false), 10)},
      10);
  chunk.numNulls = 4;
  // A row group of NULLs only.
  auto allNull = addChunk(
      "f",
      Codec::kZstd,
      {plainPage({}, definitionLevels({false, false, false}, false), 3)},
      3);
  allNull.numNulls = 3;
  const auto request = requestOf({chunk, allNull}, 1);
  ParquetKeySketchBuilder builder(options());
  ASSERT_EQ(submit(builder, "f", request), Submit::kQueued);
  executor_.run();

  const auto sketches = cached("f", request);
  ASSERT_NE(sketches, nullptr);
  EXPECT_EQ(sketches->rowGroups[0].numNulls, 4);
  EXPECT_TRUE(holds(sketches->rowGroups[0], values[5]));
  EXPECT_EQ(sketches->rowGroups[1].numNulls, 3);
  ASSERT_NE(sketches->rowGroups[1].sketch, nullptr);
  // Nothing was inserted: the sketch of a row group without a value rules
  // every value out.
  const std::vector<uint64_t> someValue{KeySketch::hash(values[0])};
  EXPECT_TRUE(keySketchRulesOut(*sketches, 1, someValue));
  EXPECT_EQ(builder.takeStats().numInsertedValues, 6U);
}

TEST_F(ParquetKeySketchBuilderTest, rowGroupsThatDoNotAddUpGetNoSketch) {
  const auto values = ids(3, 0, 10);
  // The footer's rows or value count disagree with the pages; a V2 page; a
  // chunk above the size limit; a chunk the footer says holds a page no
  // sketch is made of. The last row group is fine. A second file has a NULL
  // count that disagrees.
  auto wrongRows = addChunk("f", Codec::kZstd, {plainPage(values)}, 11);
  auto wrongNulls = addChunk(
      "g",
      Codec::kZstd,
      {plainPage(
          values, definitionLevels(std::vector<bool>(10, true), false), 10)},
      10);
  wrongNulls.numNulls = 1;
  auto wrongValues = addChunk("f", Codec::kZstd, {plainPage(values)}, 10);
  wrongValues.numValues = 9;
  auto v2Page = plainPage(values);
  v2Page.type = kDataPageV2;
  const auto v2 = addChunk("f", Codec::kUncompressed, {v2Page}, 10);
  auto large = addChunk(
      "f", Codec::kUncompressed, {plainPage({std::string(1 << 20, 'x')})}, 1);
  auto known = addChunk("f", Codec::kZstd, {plainPage(values)}, 10);
  known.knownRefusal = KeySketchRefusal::kIndexPage;
  const auto good = addChunk("f", Codec::kZstd, {plainPage(values)}, 10);

  auto request =
      requestOf({wrongRows, wrongValues, v2, large, known, good}, 0);
  request.maxChunkBytes = 1 << 19;
  ParquetKeySketchBuilder builder(options());
  ASSERT_EQ(submit(builder, "f", request), Submit::kQueued);
  executor_.run();

  auto sketches = cached("f", request);
  ASSERT_NE(sketches, nullptr);
  std::vector<KeySketchRefusal> refusals;
  for (const auto& rowGroup : sketches->rowGroups) {
    refusals.push_back(rowGroup.refusal);
    EXPECT_EQ(
        rowGroup.sketch == nullptr,
        rowGroup.refusal != KeySketchRefusal::kNone);
  }
  EXPECT_THAT(
      refusals,
      testing::ElementsAre(
          KeySketchRefusal::kRowCountMismatch,
          KeySketchRefusal::kValueCountMismatch,
          KeySketchRefusal::kDataPageV2,
          KeySketchRefusal::kTooLarge,
          KeySketchRefusal::kIndexPage,
          KeySketchRefusal::kNone));
  // A row group without a sketch is never ruled out.
  const std::vector<uint64_t> absent{KeySketch::hash("absent")};
  for (size_t rowGroup = 0; rowGroup < 5; ++rowGroup) {
    EXPECT_FALSE(keySketchRulesOut(*sketches, rowGroup, absent)) << rowGroup;
  }
  EXPECT_TRUE(keySketchRulesOut(*sketches, 5, absent));
  // The chunks the footer rules out and the one above the limit were not
  // read.
  EXPECT_EQ(files_.numReads, 4);
  auto stats = builder.takeStats();
  EXPECT_EQ(stats.numBuilds, 1U);
  EXPECT_EQ(stats.numSketches, 1U);
  EXPECT_EQ(
      stats.numRefusedChunks[static_cast<size_t>(
          KeySketchRefusal::kRowCountMismatch)],
      1U);
  EXPECT_EQ(
      stats.numRefusedChunks[static_cast<size_t>(KeySketchRefusal::kTooLarge)],
      1U);
  EXPECT_THAT(
      refused_,
      testing::ElementsAre(
          testing::Pair(0, KeySketchRefusal::kRowCountMismatch),
          testing::Pair(1, KeySketchRefusal::kValueCountMismatch),
          testing::Pair(2, KeySketchRefusal::kDataPageV2),
          testing::Pair(3, KeySketchRefusal::kTooLarge),
          testing::Pair(4, KeySketchRefusal::kIndexPage)));
  // The verdicts are cached with the sketches: the file column is not built
  // again for the row groups without one.
  EXPECT_EQ(submit(builder, "f", request), Submit::kAlreadyRequested);

  // An optional column whose NULL count differs from the footer's.
  const auto nullable = requestOf({wrongNulls}, 1);
  ASSERT_EQ(submit(builder, "g", nullable), Submit::kQueued);
  executor_.run();
  sketches = cached("g", nullable);
  ASSERT_NE(sketches, nullptr);
  EXPECT_EQ(
      sketches->rowGroups[0].refusal, KeySketchRefusal::kRowCountMismatch);
}

TEST_F(ParquetKeySketchBuilderTest, failedBuildsAreTriedAgainAFewTimes) {
  const auto request = requestOf(
      {addChunk("f", Codec::kZstd, {plainPage(ids(4, 0, 10))}, 10),
       addChunk("f", Codec::kZstd, {plainPage(ids(4, 1, 10))}, 10)});
  auto builderOptions = options();
  builderOptions.maxFailures = 2;
  ParquetKeySketchBuilder builder(std::move(builderOptions));

  // The bytes cannot be read: nothing is cached, not even the row groups
  // that were read, and a later scan asks again.
  files_.numFailingReads = 1;
  ASSERT_EQ(submit(builder, "f", request), Submit::kQueued);
  executor_.run();
  EXPECT_EQ(cached("f", request), nullptr);
  EXPECT_EQ(builder.takeStats().numFailedBuilds, 1U);

  // A reader that throws fails the build the same way.
  files_.throwOnRead = true;
  ASSERT_EQ(submit(builder, "f", request), Submit::kQueued);
  executor_.run();
  files_.throwOnRead = false;
  EXPECT_EQ(cached("f", request), nullptr);
  EXPECT_EQ(builder.takeStats().numFailedBuilds, 1U);

  // Twice is the limit here.
  EXPECT_EQ(submit(builder, "f", request), Submit::kFailedBefore);
  EXPECT_EQ(executor_.numTasks(), 0U);

  // Another file is built.
  const auto other = requestOf(
      {addChunk("g", Codec::kZstd, {plainPage(ids(4, 2, 10))}, 10)});
  ASSERT_EQ(submit(builder, "g", other), Submit::kQueued);
  executor_.run();
  EXPECT_NE(cached("g", other), nullptr);
}

TEST_F(ParquetKeySketchBuilderTest, requestsAreBounded) {
  std::vector<KeySketchBuildRequest> requests;
  for (int file = 0; file < 5; ++file) {
    requests.push_back(requestOf(
        {addChunk(
            "f" + std::to_string(file),
            Codec::kZstd,
            {plainPage(ids(5, file, 10))},
            10)}));
  }
  auto builderOptions = options();
  builderOptions.maxThreads = 2;
  builderOptions.maxPending = 3;
  ParquetKeySketchBuilder builder(std::move(builderOptions));

  EXPECT_EQ(submit(builder, "f0", requests[0]), Submit::kQueued);
  // The same file column while its build waits.
  EXPECT_EQ(submit(builder, "f0", requests[0]), Submit::kAlreadyRequested);
  EXPECT_EQ(submit(builder, "f1", requests[1]), Submit::kQueued);
  EXPECT_EQ(submit(builder, "f2", requests[2]), Submit::kQueued);
  EXPECT_EQ(submit(builder, "f3", requests[3]), Submit::kQueueFull);
  // No more tasks than build threads, whatever waits.
  EXPECT_EQ(executor_.numTasks(), 2U);
  EXPECT_FALSE(builder.waitUntilIdle(0));

  executor_.run();
  EXPECT_TRUE(builder.waitUntilIdle(0));
  for (int file = 0; file < 3; ++file) {
    EXPECT_NE(cached("f" + std::to_string(file), requests[file]), nullptr);
  }
  // The refused request is made again by a later scan.
  EXPECT_EQ(submit(builder, "f3", requests[3]), Submit::kQueued);
  executor_.run();
  EXPECT_NE(cached("f3", requests[3]), nullptr);
  EXPECT_EQ(builder.takeStats().numBuilds, 4U);
}

// A task builds one request and then, while requests wait, goes back to the
// executor as a new task: an executor that binds a task to a thread runs its
// other work for that thread between two builds.
TEST_F(ParquetKeySketchBuilderTest, taskBuildsOneRequestAtATime) {
  constexpr int kFiles = 4;
  std::vector<KeySketchBuildRequest> requests;
  for (int file = 0; file < kFiles; ++file) {
    requests.push_back(requestOf(
        {addChunk(
            "f" + std::to_string(file),
            Codec::kZstd,
            {plainPage(ids(11, file, 10))},
            10)}));
  }
  const auto numCached = [&]() {
    int count = 0;
    for (int file = 0; file < kFiles; ++file) {
      count +=
          cached("f" + std::to_string(file), requests[file]) != nullptr ? 1 : 0;
    }
    return count;
  };
  auto builderOptions = options();
  builderOptions.maxThreads = 1;
  ParquetKeySketchBuilder builder(std::move(builderOptions));
  for (int file = 0; file < kFiles; ++file) {
    ASSERT_EQ(
        submit(builder, "f" + std::to_string(file), requests[file]),
        Submit::kQueued);
  }
  EXPECT_EQ(executor_.numTasks(), 1U);
  for (int numBuilt = 1; numBuilt <= kFiles; ++numBuilt) {
    SCOPED_TRACE(numBuilt);
    ASSERT_TRUE(executor_.runOne());
    EXPECT_EQ(numCached(), numBuilt);
    // Back at the executor while a request waits, and not after the last.
    EXPECT_EQ(executor_.numTasks(), numBuilt < kFiles ? 1U : 0U);
    EXPECT_EQ(builder.waitUntilIdle(0), numBuilt == kFiles);
  }
  EXPECT_EQ(builder.takeStats().numBuilds, static_cast<uint64_t>(kFiles));

  // The slot went back with the last task: a later request starts a task.
  const auto later = requestOf(
      {addChunk("g", Codec::kZstd, {plainPage(ids(11, kFiles, 10))}, 10)});
  ASSERT_EQ(submit(builder, "g", later), Submit::kQueued);
  EXPECT_EQ(executor_.numTasks(), 1U);
  executor_.run();
  EXPECT_NE(cached("g", later), nullptr);
}

// An executor that takes no more work when a task wants to go back to it:
// the requests wait, the slot is free again and a later request starts the
// task that builds them.
TEST_F(ParquetKeySketchBuilderTest, executorThatRefusesTheNextTask) {
  std::vector<KeySketchBuildRequest> requests;
  for (int file = 0; file < 3; ++file) {
    requests.push_back(requestOf(
        {addChunk(
            "f" + std::to_string(file),
            Codec::kZstd,
            {plainPage(ids(12, file, 10))},
            10)}));
  }
  std::atomic<bool> refuse{false};
  auto builderOptions = options();
  builderOptions.maxThreads = 1;
  builderOptions.schedule = [&](std::function<void()> task) {
    if (refuse) {
      throw std::runtime_error("the executor is shut down");
    }
    executor_.add(std::move(task));
  };
  ParquetKeySketchBuilder builder(std::move(builderOptions));
  ASSERT_EQ(submit(builder, "f0", requests[0]), Submit::kQueued);
  ASSERT_EQ(submit(builder, "f1", requests[1]), Submit::kQueued);
  refuse = true;
  ASSERT_TRUE(executor_.runOne());
  EXPECT_NE(cached("f0", requests[0]), nullptr);
  EXPECT_EQ(cached("f1", requests[1]), nullptr);
  EXPECT_EQ(executor_.numTasks(), 0U);
  EXPECT_FALSE(builder.waitUntilIdle(0));
  // A request while the executor refuses is queued all the same.
  ASSERT_EQ(submit(builder, "f2", requests[2]), Submit::kQueued);
  EXPECT_EQ(executor_.numTasks(), 0U);

  refuse = false;
  const auto later = requestOf(
      {addChunk("g", Codec::kZstd, {plainPage(ids(12, 3, 10))}, 10)});
  ASSERT_EQ(submit(builder, "g", later), Submit::kQueued);
  EXPECT_EQ(executor_.numTasks(), 1U);
  executor_.run();
  EXPECT_TRUE(builder.waitUntilIdle(0));
  EXPECT_NE(cached("f1", requests[1]), nullptr);
  EXPECT_NE(cached("f2", requests[2]), nullptr);
  EXPECT_NE(cached("g", later), nullptr);
}

TEST_F(ParquetKeySketchBuilderTest, disabledBuilderRefusesEveryRequest) {
  const auto request = requestOf(
      {addChunk("f", Codec::kZstd, {plainPage(ids(6, 0, 10))}, 10)});
  bool madeRequest{false};
  const auto submitTo = [&](ParquetKeySketchBuilder& builder,
                            uint64_t cacheBytes = kCacheBytes) {
    return builder.submit(keyOf("f"), cacheBytes, [&]() {
      madeRequest = true;
      return request;
    });
  };
  {
    auto noExecutor = options();
    noExecutor.schedule = nullptr;
    ParquetKeySketchBuilder builder(std::move(noExecutor));
    EXPECT_EQ(submitTo(builder), Submit::kDisabled);
  }
  {
    auto noThreads = options();
    noThreads.maxThreads = 0;
    ParquetKeySketchBuilder builder(std::move(noThreads));
    EXPECT_EQ(submitTo(builder), Submit::kDisabled);
  }
  {
    // A cache without room.
    ParquetKeySketchBuilder builder(options());
    EXPECT_EQ(submitTo(builder, 0), Submit::kDisabled);
  }
  {
    ParquetKeySketchBuilder builder(options());
    builder.shutdown();
    EXPECT_EQ(submitTo(builder), Submit::kDisabled);
  }
  EXPECT_FALSE(madeRequest);
  EXPECT_EQ(executor_.numTasks(), 0U);
  EXPECT_EQ(cache_.stats().numPending, 0U);
}

TEST_F(ParquetKeySketchBuilderTest, sketchesTheCacheHasNoRoomForCountAsFailed) {
  const auto request = requestOf(
      {addChunk("f", Codec::kZstd, {plainPage(ids(7, 0, 5'000))}, 5'000)});
  auto builderOptions = options();
  builderOptions.maxFailures = 1;
  ParquetKeySketchBuilder builder(std::move(builderOptions));
  // 5,000 values take 16,500 bytes of sketch.
  ASSERT_EQ(submit(builder, "f", request, 1'000), Submit::kQueued);
  executor_.run();
  EXPECT_EQ(cached("f", request), nullptr);
  EXPECT_EQ(builder.takeStats().numFailedBuilds, 1U);
  EXPECT_EQ(submit(builder, "f", request, 1'000), Submit::kFailedBefore);
}

TEST_F(ParquetKeySketchBuilderTest, shutdownEndsWaitingAndRunningBuilds) {
  std::vector<KeySketchBuildRequest> requests;
  for (int file = 0; file < 4; ++file) {
    std::vector<KeySketchChunk> chunks;
    for (int rowGroup = 0; rowGroup < 3; ++rowGroup) {
      chunks.push_back(addChunk(
          "f" + std::to_string(file),
          Codec::kZstd,
          {plainPage(ids(8 + file, rowGroup, 10))},
          10));
    }
    requests.push_back(requestOf(std::move(chunks)));
  }
  auto builderOptions = options();
  builderOptions.maxThreads = 1;
  auto builder =
      std::make_unique<ParquetKeySketchBuilder>(std::move(builderOptions));
  for (int file = 0; file < 4; ++file) {
    ASSERT_EQ(
        submit(*builder, "f" + std::to_string(file), requests[file]),
        Submit::kQueued);
  }

  // The first build is held in its first read while the builder shuts down.
  files_.holdReads = true;
  std::thread worker([&]() { executor_.run(); });
  while (files_.numHeldReads == 0) {
    std::this_thread::yield();
  }
  std::atomic<bool> shutDown{false};
  std::thread stopper([&]() {
    builder->shutdown();
    shutDown = true;
  });
  // shutdown() has stopped the builder once it refuses a request; until then
  // the request finds its file column being built. It then waits for the
  // build that runs.
  while (submit(*builder, "f0", requests[0]) != Submit::kDisabled) {
    std::this_thread::yield();
  }
  EXPECT_FALSE(shutDown);
  files_.holdReads = false;
  stopper.join();
  worker.join();
  EXPECT_TRUE(shutDown);

  // The running build stopped after the chunk it was reading and the
  // waiting ones never started: one read, nothing cached, nothing pending,
  // nothing counted as failed.
  EXPECT_EQ(files_.numReads, 1);
  for (int file = 0; file < 4; ++file) {
    EXPECT_EQ(cached("f" + std::to_string(file), requests[file]), nullptr);
  }
  EXPECT_EQ(cache_.stats().numPending, 0U);
  EXPECT_EQ(cache_.stats().numFailedKeys, 0U);
  EXPECT_EQ(submit(*builder, "f0", requests[0]), Submit::kDisabled);
  builder.reset();
}

TEST_F(ParquetKeySketchBuilderTest, shutdownDoesNotWaitForTheExecutor) {
  const auto request = requestOf(
      {addChunk("f", Codec::kZstd, {plainPage(ids(9, 0, 10))}, 10)});
  auto builder = std::make_unique<ParquetKeySketchBuilder>(options());
  ASSERT_EQ(submit(*builder, "f", request), Submit::kQueued);
  ASSERT_EQ(executor_.numTasks(), 1U);
  // The executor never ran the task. The builder goes all the same, and the
  // task finds nothing to do when it runs after the builder is gone.
  builder.reset();
  EXPECT_EQ(cache_.stats().numPending, 0U);
  executor_.run();
  EXPECT_EQ(files_.numReads, 0);
  EXPECT_EQ(cached("f", request), nullptr);

  // The same for a task the executor drops without running it.
  builder = std::make_unique<ParquetKeySketchBuilder>(options());
  ASSERT_EQ(submit(*builder, "f", request), Submit::kQueued);
  executor_.drop();
  // A later request starts a new task, which builds what waits.
  const auto other = requestOf(
      {addChunk("g", Codec::kZstd, {plainPage(ids(9, 1, 10))}, 10)});
  ASSERT_EQ(submit(*builder, "g", other), Submit::kQueued);
  executor_.run();
  EXPECT_NE(cached("f", request), nullptr);
  EXPECT_NE(cached("g", other), nullptr);
}

TEST_F(ParquetKeySketchBuilderTest, concurrentScansBuildAFileColumnOnce) {
  constexpr int kFiles = 24;
  constexpr int kThreads = 8;
  std::vector<KeySketchBuildRequest> requests;
  for (int file = 0; file < kFiles; ++file) {
    requests.push_back(requestOf(
        {addChunk(
            "f" + std::to_string(file),
            Codec::kZstd,
            {plainPage(ids(10, file, 200))},
            200)}));
  }
  // Tasks run on threads of their own here.
  std::mutex threadsMutex;
  std::vector<std::thread> buildThreads;
  auto builderOptions = options();
  builderOptions.schedule = [&](std::function<void()> task) {
    std::lock_guard<std::mutex> lock(threadsMutex);
    buildThreads.emplace_back(std::move(task));
  };
  builderOptions.maxThreads = 3;
  builderOptions.onRefusal = nullptr;
  ParquetKeySketchBuilder builder(std::move(builderOptions));

  std::atomic<int> numQueued{0};
  std::vector<std::thread> scans;
  for (int thread = 0; thread < kThreads; ++thread) {
    scans.emplace_back([&]() {
      for (int file = 0; file < kFiles; ++file) {
        if (submit(builder, "f" + std::to_string(file), requests[file]) ==
            Submit::kQueued) {
          ++numQueued;
        }
      }
    });
  }
  for (auto& scan : scans) {
    scan.join();
  }
  ASSERT_TRUE(builder.waitUntilIdle(60'000));
  builder.shutdown();
  {
    std::lock_guard<std::mutex> lock(threadsMutex);
    for (auto& thread : buildThreads) {
      thread.join();
    }
  }
  // A file column may be asked for again after its build ended and before
  // the asking scan looked into the cache, but it is never built twice at
  // once and every one ends up cached.
  const auto stats = builder.takeStats();
  EXPECT_EQ(stats.numBuilds, static_cast<uint64_t>(numQueued));
  EXPECT_GE(numQueued, kFiles);
  EXPECT_EQ(stats.numFailedBuilds, 0U);
  for (int file = 0; file < kFiles; ++file) {
    EXPECT_NE(cached("f" + std::to_string(file), requests[file]), nullptr);
  }
  EXPECT_EQ(cache_.stats().numPending, 0U);
}

// The counters of a build are there as soon as the cache no longer lists the
// build as pending: a scan that waits for the builds it asked for and then
// reads the counters must not find them missing.
TEST_F(ParquetKeySketchBuilderTest, countersAreThereWhenNoBuildIsPending) {
  constexpr int kTrials = 5'000;
  // Tasks run on threads of their own here.
  std::mutex threadsMutex;
  std::vector<std::thread> buildThreads;
  auto builderOptions = options();
  builderOptions.schedule = [&](std::function<void()> task) {
    std::lock_guard<std::mutex> lock(threadsMutex);
    buildThreads.emplace_back(std::move(task));
  };
  builderOptions.maxThreads = 1;
  builderOptions.onRefusal = nullptr;
  ParquetKeySketchBuilder builder(std::move(builderOptions));
  int numMissing = 0;
  for (int trial = 0; trial < kTrials; ++trial) {
    const auto path = "f" + std::to_string(trial);
    const auto request = requestOf(
        {addChunk(
            path, Codec::kUncompressed, {plainPage(ids(13, trial, 10))}, 10)});
    ASSERT_EQ(submit(builder, path, request), Submit::kQueued);
    while (cache_.stats().numPending > 0) {
      std::this_thread::yield();
    }
    if (builder.takeStats().numBuilds != 1) {
      ++numMissing;
      // The late counters, so that the next trial starts clean.
      while (builder.takeStats().numBuilds != 1) {
        std::this_thread::yield();
      }
    }
  }
  builder.shutdown();
  for (auto& thread : buildThreads) {
    thread.join();
  }
  EXPECT_EQ(numMissing, 0);
}

TEST_F(ParquetKeySketchBuilderTest, transcoderRefusalsBecomeSketchRefusals) {
  using Refusal = ParquetChunkTranscoder::Refusal;
  EXPECT_EQ(keySketchRefusal(Refusal::kNone), KeySketchRefusal::kNone);
  EXPECT_EQ(
      keySketchRefusal(Refusal::kDataPageV2), KeySketchRefusal::kDataPageV2);
  EXPECT_EQ(
      keySketchRefusal(Refusal::kUnsupportedCodec),
      KeySketchRefusal::kUnsupportedCodec);
  EXPECT_EQ(
      keySketchRefusal(Refusal::kDecoderError),
      KeySketchRefusal::kNotDecompressed);
  // A chunk under a codec without a host decoder gets no sketch.
  auto chunk = addChunk("f", Codec::kUncompressed, {plainPage({"a"})}, 1);
  chunk.codec = static_cast<int32_t>(Codec::kBrotli);
  const auto request = requestOf({chunk});
  ParquetKeySketchBuilder builder(options());
  ASSERT_EQ(submit(builder, "f", request), Submit::kQueued);
  executor_.run();
  const auto sketches = cached("f", request);
  ASSERT_NE(sketches, nullptr);
  EXPECT_EQ(
      sketches->rowGroups[0].refusal, KeySketchRefusal::kUnsupportedCodec);
}

} // namespace
} // namespace facebook::velox::cudf_velox::connector::hive
