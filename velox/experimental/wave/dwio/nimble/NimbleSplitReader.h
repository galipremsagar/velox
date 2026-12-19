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

#include <folly/container/F14Map.h>
#include <folly/futures/Future.h>

#include "velox/dwio/nimble/selective/ReaderBase.h"
#include "velox/experimental/wave/dwio/ColumnReader.h"
#include "velox/experimental/wave/dwio/StripedSplitReader.h"
#include "velox/experimental/wave/dwio/nimble/NimbleFormatReader.h"

namespace facebook::velox::wave {

/// A StripedSplitReader of a format whose stripes are read into a NimbleStripe
/// in host memory: Nimble files, or Parquet row groups laid out as Nimble
/// streams. Reads the next stripe on the executor of the split while the
/// current one is scanned and, once the driver is set, also binds it there. The
/// decoding runs on the device.
class NimbleStripeSplitReader : public StripedSplitReader {
 public:
  NimbleStripeSplitReader(
      const SplitReaderParams& params,
      const DefinesMap* defines);

  ~NimbleStripeSplitReader() override;

  bool emptySplit() override {
    return numStripes() == 0;
  }

  /// Starts reading the first stripe. A preloaded split calls this on the IO
  /// executor, so the read overlaps the scan of the previous split.
  void prepareSplit(
      std::shared_ptr<common::MetadataFilter> metadataFilter,
      dwio::common::RuntimeStats& runtimeStats) override;

 protected:
  /// Reads stripe 'index' of the split into host memory, on params_.executor
  /// or on the calling thread if there is no executor.
  virtual folly::Future<std::unique_ptr<NimbleStripe>> readStripe(
      int32_t index) = 0;

  std::shared_ptr<StripeBinding> bindStripe(int32_t index, int32_t& numRows)
      override;

  /// Reads the stripe on the executor. If the driver is set, also binds it
  /// there.
  void prefetchStripe(int32_t index) override;

  void driverSet() override;

  /// Makes a ReadStream that does not count the bytes copied to the device.
  /// The BufferedInput counts the bytes read from the file.
  std::unique_ptr<ReadStream> makeReadStream(
      std::shared_ptr<StripeBinding> binding,
      WaveStream& waveStream) override;

  /// Waits for the read of a stripe in the background. A subclass whose
  /// readStripe() uses its members calls this in its destructor.
  void waitForPrefetch();

  // Memory pool of the query for host memory of the reader trees. A preloaded
  // split outlives the ConnectorQueryCtx it is made with, the pool does not.
  memory::MemoryPool* const pool_;
  dwio::common::ColumnRuntimeStats readerStats_{TypeKind::ROW};

 private:
  // A stripe read in the background and, if bound there, its binding.
  struct Prefetch {
    std::shared_ptr<NimbleStripe> stripe;
    std::shared_ptr<StripeBinding> binding;
  };

  // Makes 'prefetch_' also bind the stripe on the executor.
  void bindAhead();

  // Binds 'binding' to 'stripe'.
  void bindTo(
      StripeBinding& binding,
      const std::shared_ptr<NimbleStripe>& stripe);

  // Read of stripe 'prefetchIndex_', if valid().
  folly::Future<Prefetch> prefetch_{folly::Future<Prefetch>::makeEmpty()};
  int32_t prefetchIndex_{-1};
};

/// A WaveSplitReader that decodes Nimble files on the GPU. Reads the stripes
/// that start in the split, one stripe at a time. The encoded streams of a
/// stripe are read through a BufferedInput of the stripe and parsed on the
/// host.
class NimbleSplitReader : public NimbleStripeSplitReader {
 public:
  NimbleSplitReader(
      const std::shared_ptr<connector::ConnectorSplit>& split,
      const SplitReaderParams& params,
      const DefinesMap* defines);

  NimbleSplitReader(const NimbleSplitReader&) = delete;
  NimbleSplitReader& operator=(const NimbleSplitReader&) = delete;
  NimbleSplitReader(NimbleSplitReader&&) = delete;
  NimbleSplitReader& operator=(NimbleSplitReader&&) = delete;

  ~NimbleSplitReader() override;

  /// Registers a factory for splits of Nimble files.
  static void registerFactory();

 protected:
  int32_t numStripes() const override {
    return static_cast<int32_t>(stripes_.size());
  }

  std::string treeKey() override;

  std::shared_ptr<const ReaderTree> makeTree() override;

  // Reads the streams of the scanned columns of stripe 'index' with a new
  // BufferedInput. Finds the stream locations on the calling thread and loads
  // the streams on params_.executor, or on the calling thread if there is no
  // executor.
  folly::Future<std::unique_ptr<NimbleStripe>> readStripe(
      int32_t index) override;

 private:
  // Returns the ids of the streams of the scanned columns. They are the same
  // for all stripes.
  const std::vector<uint32_t>& streamIds();

  FileHandleCachedPtr fileHandle_;
  std::shared_ptr<nimble::ReaderBase> readerBase_;
  // Stripes that start in the split.
  std::vector<uint32_t> stripes_;
  std::vector<uint32_t> streamIds_;
  bool streamIdsInitialized_{false};
};

} // namespace facebook::velox::wave
