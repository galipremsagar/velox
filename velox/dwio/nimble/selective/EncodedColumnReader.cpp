/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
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

#include "velox/dwio/nimble/selective/EncodedColumnReader.h"

#include "velox/dwio/common/SelectiveColumnReaderInternal.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/selective/EncodedStreamReader.h"
#include "velox/dwio/nimble/selective/NullColumnReader.h"
#include "velox/dwio/nimble/selective/ReaderBase.h"

namespace facebook::nimble {

using namespace facebook::velox;

namespace {

// Returns options to decode chunks with after the reader is gone: drops the
// pools and statistics the reader owns, and the shared dictionary, which each
// stream supplies itself.
Encoding::Options detachedOptions(Encoding::Options options) {
  options.bufferPool = nullptr;
  options.encodingBufferPool = nullptr;
  options.decodingStats = nullptr;
  options.sharedDictionaryAlphabet = nullptr;
  return options;
}

// Returns the schema of a column of 'nimbleType' with its streams numbered
// from 0, as EncodedBatch has them.
std::shared_ptr<const Type> renumberStreams(const Type& nimbleType) {
  const auto scalar = [](const Type& type, offset_size offset) {
    return std::make_shared<ScalarType>(StreamDescriptor{
        offset, type.asScalar().scalarDescriptor().scalarKind()});
  };
  switch (nimbleType.kind()) {
    case Kind::Scalar:
      return scalar(nimbleType, 0);
    default:
      NIMBLE_UNREACHABLE(
          "Unsupported encoded column: {}", toString(nimbleType.kind()));
  }
}

// Returns the streams of a column of 'nimbleType', in the order of the stream
// offsets renumberStreams() gives them.
std::vector<const StreamDescriptor*> streamDescriptors(const Type& nimbleType) {
  switch (nimbleType.kind()) {
    case Kind::Scalar:
      return {&nimbleType.asScalar().scalarDescriptor()};
    default:
      NIMBLE_UNREACHABLE(
          "Unsupported encoded column: {}", toString(nimbleType.kind()));
  }
}

// Returns the stream of a column of 'nimbleType' that has a value per row.
const StreamDescriptor& rowsStream(const Type& nimbleType) {
  switch (nimbleType.kind()) {
    case Kind::Scalar:
      return nimbleType.asScalar().scalarDescriptor();
    default:
      NIMBLE_UNREACHABLE(
          "Unsupported encoded column: {}", toString(nimbleType.kind()));
  }
}

// Reads a column without decoding it, and makes the output vector of each
// batch with a user-defined decoder. Reads each stream of the column as
// chunks.
class EncodedColumnReader : public dwio::common::SelectiveColumnReader {
 public:
  EncodedColumnReader(
      const TypePtr& requestedType,
      const std::shared_ptr<const dwio::common::TypeWithId>& fileType,
      NimbleParams& params,
      common::ScanSpec& scanSpec,
      CustomColumnDecoder decoder);

  uint64_t skip(uint64_t numValues) override;

  void read(int64_t offset, const RowSet& rows, const uint64_t* incomingNulls)
      override;

  void getValues(const RowSet& rows, VectorPtr* result) override;

  void seekToRowGroup(int64_t /*index*/) override {
    NIMBLE_UNREACHABLE("Nimble has no row groups");
  }

  // Nulls come from the streams, which a nulls-only read would not advance.
  bool readsNullsOnly() const override {
    return false;
  }

 private:
  // Reads the next 'numRows' rows of the streams. Keeps their chunks in
  // 'batch_' if 'keep' is true.
  void readStreamRows(uint32_t numRows, bool keep);

  const CustomColumnDecoder decoder_;
  const TypePtr outputType_;
  const Kind kind_;
  const Encoding::Options encodingOptions_;
  const std::shared_ptr<const Type> schema_;

  // Readers of the streams, by offset in 'schema_'.
  std::vector<std::unique_ptr<EncodedStreamReader>> streams_;

  // The chunks of the rows the last read covered.
  EncodedBatch batch_;
  uint32_t numStreamRows_{0};
};

EncodedColumnReader::EncodedColumnReader(
    const TypePtr& requestedType,
    const std::shared_ptr<const dwio::common::TypeWithId>& fileType,
    NimbleParams& params,
    common::ScanSpec& scanSpec,
    CustomColumnDecoder decoder)
    : SelectiveColumnReader{requestedType, fileType, params, scanSpec},
      decoder_{std::move(decoder)},
      outputType_{requestedType},
      kind_{params.nimbleType()->kind()},
      encodingOptions_{detachedOptions(params.encodingFactory().options())},
      schema_{renumberStreams(*params.nimbleType())} {
  // A reader for each stream.
  for (const auto* descriptor : streamDescriptors(*params.nimbleType())) {
    const auto streamId = descriptor->offset();
    streams_.push_back(
        std::make_unique<EncodedStreamReader>(
            params.streams().enqueue(streamId, params.lazyColumnIo()),
            params.streams().dictionaryAlphabetLoader(streamId),
            encodingOptions_.useVarintRowCount,
            *pool_));
  }
}

void EncodedColumnReader::readStreamRows(uint32_t numRows, bool keep) {
  batch_ = EncodedBatch{};
  numStreamRows_ = numRows;
  switch (kind_) {
    case Kind::Scalar:
      if (keep) {
        batch_.streams.push_back(streams_[0]->read(numRows));
      } else {
        streams_[0]->skipTo(streams_[0]->position() + numRows);
      }
      break;
    default:
      NIMBLE_UNREACHABLE("Unsupported encoded column: {}", toString(kind_));
  }

  // The batch's schema and options.
  if (keep) {
    batch_.schema = schema_;
    batch_.encodingOptions = encodingOptions_;
  }
}

uint64_t EncodedColumnReader::skip(uint64_t numValues) {
  // Rows of a flat map without the key have no rows in the streams.
  const auto numStreamRows = SelectiveColumnReader::skip(numValues);
  readStreamRows(static_cast<uint32_t>(numStreamRows), /*keep=*/false);
  return numStreamRows;
}

void EncodedColumnReader::read(
    int64_t offset,
    const RowSet& rows,
    const uint64_t* incomingNulls) {
  // Skip to 'offset', and read the nulls of rows without rows in the streams.
  prepareRead<char>(offset, rows, incomingNulls);
  const vector_size_t numRows = rows.back() + 1;
  const auto numStreamRows = nullsInReadRange_ != nullptr
      ? bits::countNonNulls(nullsInReadRange_->as<uint64_t>(), 0, numRows)
      : numRows;
  readStreamRows(static_cast<uint32_t>(numStreamRows), /*keep=*/true);
  readOffset_ = offset + numRows;
  anyNulls_ = nullsInReadRange_ != nullptr;
  numValues_ = static_cast<vector_size_t>(rows.size());
}

void EncodedColumnReader::getValues(const RowSet& rows, VectorPtr* result) {
  // The decoder makes a value per stream row.
  const auto decoded =
      decoder_(std::move(batch_), {.targetType = outputType_, .pool = pool_});
  batch_ = EncodedBatch{};
  NIMBLE_CHECK_EQ(decoded->size(), numStreamRows_);

  // All the rows have stream rows: the decoded vector is the result.
  const auto numRows = static_cast<vector_size_t>(rows.size());
  const auto* parentNulls = nullsInReadRange_ != nullptr
      ? nullsInReadRange_->as<uint64_t>()
      : nullptr;
  if (parentNulls == nullptr &&
      static_cast<uint32_t>(numRows) == numStreamRows_) {
    *result = decoded;
    return;
  }

  // No row has a stream row: all are null.
  if (numStreamRows_ == 0) {
    *result = BaseVector::createNullConstant(outputType_, numRows, pool_);
    return;
  }

  // Index each row's stream row, or null the rows without one.
  auto indices = allocateIndices(numRows, pool_);
  auto* rawIndices = indices->asMutable<vector_size_t>();
  BufferPtr nulls =
      parentNulls != nullptr ? allocateNulls(numRows, pool_) : nullptr;
  vector_size_t row{0};
  vector_size_t streamRow{0};
  for (vector_size_t i = 0; i < numRows; ++i) {
    for (; row < rows[i]; ++row) {
      streamRow += parentNulls == nullptr || !bits::isBitNull(parentNulls, row);
    }
    if (parentNulls != nullptr && bits::isBitNull(parentNulls, rows[i])) {
      bits::setNull(nulls->asMutable<uint64_t>(), i);
      rawIndices[i] = 0;
    } else {
      rawIndices[i] = streamRow;
    }
  }

  // Wrap the decoded values rather than copy them.
  *result = BaseVector::wrapInDictionary(
      std::move(nulls), std::move(indices), numRows, decoded);
}

} // namespace

std::unique_ptr<dwio::common::SelectiveColumnReader> createEncodedColumnReader(
    const TypePtr& requestedType,
    const std::shared_ptr<const dwio::common::TypeWithId>& fileType,
    NimbleParams& params,
    common::ScanSpec& scanSpec,
    CustomColumnDecoder decoder) {
  NIMBLE_CHECK(decoder != nullptr, "Custom column decoder is empty");

  // Check the column before choosing its reader, so that a stripe of only
  // nulls fails as the stripes with values do.
  const auto& nimbleType = *params.nimbleType();
  NIMBLE_USER_CHECK(
      nimbleType.isScalar(),
      "Encoded reads of non-scalar columns are not supported: {}",
      fileType->type()->toString());

  // Nulls stay inside the encodings, so filters can't apply to them.
  if (const auto* filter = scanSpec.filter()) {
    NIMBLE_USER_CHECK(
        filter->kind() == common::FilterKind::kAlwaysTrue,
        "Filters on encoded columns are not supported: {}",
        filter->toString());
  }

  // A stripe without the stream that has a value per row has only null rows.
  if (!params.streams().hasStream(rowsStream(nimbleType).offset())) {
    return std::make_unique<NullColumnReader>(
        requestedType, fileType, params, scanSpec);
  }
  return std::make_unique<EncodedColumnReader>(
      requestedType, fileType, params, scanSpec, std::move(decoder));
}

} // namespace facebook::nimble
