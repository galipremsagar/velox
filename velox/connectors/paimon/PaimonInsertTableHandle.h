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

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "velox/common/compression/Compression.h"
#include "velox/connectors/Connector.h"
#include "velox/connectors/paimon/PaimonBucketFunction.h"
#include "velox/connectors/paimon/PaimonConstants.h"
#include "velox/connectors/paimon/PaimonSpecialFields.h"
#include "velox/dwio/common/Options.h"

namespace facebook::velox::connector::paimon {

/// Tells a Paimon write about the existing files of the buckets it writes, as
/// Paimon Java's WriteRestore does. The engine implements it from the latest
/// snapshot of the table, as Flink's write coordinator does for Paimon Java's
/// writers, and passes it in the PaimonInsertTableHandle. An implementation
/// registers a deserializer under the "name" that its serialize() returns.
class PaimonWriteRestore : public ISerializable {
 public:
  /// What a write needs to know about the existing files of a bucket.
  struct Bucket {
    /// Number of buckets that the existing files of the bucket were written
    /// with, or nullopt if the bucket has none. A bucket has no files when no
    /// commit has written to it yet, e.g. the first write to a new partition,
    /// or a bucket that no row of earlier writes hashed to, or when an
    /// overwrite or a partition drop removed all its files.
    std::optional<int32_t> totalBuckets;

    /// Largest sequence number of the existing files of the bucket, or -1 if
    /// the bucket has none. New files take the next sequence numbers.
    int64_t maxSequenceNumber{-1};
  };

  virtual ~PaimonWriteRestore() = default;

  /// Returns what a write needs to know about bucket 'bucket' of the partition
  /// whose BinaryRow is 'partition', as PaimonPartitionComputer::partitionRow()
  /// returns it, or a BinaryRow of no fields for an unpartitioned table. A
  /// write calls it once for each bucket that it writes, before it writes the
  /// first file of the bucket. The writes of a query call it concurrently.
  virtual Bucket restore(std::string_view partition, int32_t bucket) const = 0;

  virtual std::string toString() const = 0;
};

/// Insert table handle for writes to a Paimon table. Holds the schema of the
/// table and its options, which it parses with Paimon Java's defaults and
/// checks. Writes support append-only tables with unaware or fixed buckets,
/// in Parquet and Nimble files.
///
/// The engine checks NOT NULL columns, which core::InsertTableHandle takes, and
/// replaces nulls with the default values of columns, as Paimon Java's
/// TableWriteImpl does.
class PaimonInsertTableHandle final : public ConnectorInsertTableHandle {
 public:
  /// Write settings, parsed from the table options as Paimon Java's
  /// CoreOptions does.
  struct WriteOptions {
    /// The 'bucket' option: -1 for unaware buckets, where all files of a
    /// partition are in bucket 0, or the number of fixed buckets, which rows
    /// go to by their bucket key.
    int32_t numBuckets{-1};

    /// Columns of the bucket key of fixed buckets, as paimonBucketKeys()
    /// resolves them. Empty for unaware buckets.
    std::vector<std::string> bucketKeys;

    /// The 'bucket-function.type' option.
    PaimonBucketFunctionType bucketFunctionType{
        PaimonBucketFunctionType::kDefault};

    /// Format of the data files, from the 'file.format' option: PARQUET or
    /// NIMBLE.
    dwio::common::FileFormat fileFormat{dwio::common::FileFormat::PARQUET};

    /// Compression of Parquet files, from the 'parquet.compression' option, or
    /// else the 'file.compression' option. Nimble files pick their own.
    common::CompressionKind compressionKind{kDefaultCompressionKind};

    /// The 'data-file.prefix' option, which starts the name of a data file.
    std::string dataFilePrefix{kDefaultDataFilePrefix};

    /// End of the name of a data file, as Paimon Java's DataFilePathFactory
    /// makes it: '.' and the format, e.g. '.parquet', or with the
    /// 'file.suffix.include.compression' option the extension of the
    /// 'file.compression' option first, e.g. '.zst.parquet'.
    std::string dataFileExtension{".parquet"};

    /// The 'data-file.path-directory' option, if set: a subdirectory of the
    /// table path that holds the partition and bucket directories of the data
    /// files, e.g. 'data' puts them at '<tablePath>/data/dt=1/bucket-0/'
    /// instead of '<tablePath>/dt=1/bucket-0/'. The table path also holds the
    /// 'snapshot', 'manifest', 'schema' and 'index' directories, which
    /// this option does not move.
    std::optional<std::string> dataFilePathDirectory;

    /// Size in bytes at which a data file rolls over to the next, from the
    /// 'target-file-size' option, which defaults to 256 MB for append-only
    /// tables.
    int64_t targetFileSize{kDefaultTargetFileSize};

    /// The 'partition.default-name' option: the partition value of a path for
    /// a null or blank value.
    std::string partitionDefaultName{kDefaultPartitionName};

    /// The 'partition.legacy-name' option. See PaimonPartitionComputer.
    bool partitionLegacyName{true};

    /// The 'metadata.stats-dense-store' option: whether the metadata of a data
    /// file leaves out the statistics of columns it collects none for, rather
    /// than holding nulls for them.
    bool statsDenseStore{true};

    /// The 'data-evolution.enabled' option: whether the sequence numbers of
    /// the rows of each data file start from 0. With data evolution, a later
    /// commit can write new columns of existing rows to files of their own,
    /// and readers stitch the columns of a row together by its row ID rather
    /// than merge the files by sequence number, so Paimon Java's
    /// AppendOnlyWriter does not continue the sequence numbers of the bucket:
    /// each file numbers its rows from 0. The commit then sets the sequence
    /// numbers of each new file to the snapshot ID and assigns its first row
    /// ID, as Paimon Java's RowTrackingCommitUtils does.
    bool dataEvolution{false};

    /// Whether a write asks the PaimonWriteRestore about the buckets it
    /// writes, as Paimon Java's BucketedAppendFileStoreWrite restores them.
    /// With the 'bucket-append-ordered' option true, the default, each
    /// fixed bucket is an ordered log whose new files continue the sequence
    /// numbers of its existing files, so writes to fixed buckets restore them
    /// unless they overwrite. With it false, the order of the files of a
    /// bucket does not matter, and writes restore them unless the
    /// 'write-only' option is true, overwrites included.
    bool restoreBuckets{false};
  };

  /// @param tablePath The root directory of the table, e.g.
  /// 'file:/warehouse/db.db/table'.
  /// @param schemaId ID of the schema of the table that the data files are
  /// written with.
  /// @param rowType The columns of the table, which are the columns that the
  /// write takes, in order. Data files store them all, partition columns
  /// included.
  /// @param fieldIds Field IDs of the columns of 'rowType', in order.
  /// @param timestampPrecisions Paimon precision of each TIMESTAMP column of
  /// 'rowType', from 0 to 9, by column name. Velox's TIMESTAMP type does not
  /// have one.
  /// @param charLengths Length 'n' of each CHAR(n) column of 'rowType', by
  /// column name: every CHAR column, data columns as well as partition and
  /// bucket key columns, since data files store the padded values. Velox reads
  /// CHAR as VARCHAR, without the padding to 'n' characters that Paimon Java
  /// stores, so a write pads the values of these columns with padPaimonChars()
  /// before it computes their buckets, partitions, keys and statistics and
  /// writes them.
  /// @param partitionKeys The partition columns, in order.
  /// @param primaryKeys The primary key columns of a primary-key table.
  /// @param options The table options.
  /// @param overwrite Whether the write overwrites partitions, which Paimon
  /// Java's writers learn from withIgnorePreviousFiles(). The engine commits
  /// the overwrite.
  /// @param restore Tells the write about the existing files of the buckets
  /// it writes. Must be set if WriteOptions::restoreBuckets is true.
  PaimonInsertTableHandle(
      std::string tablePath,
      int64_t schemaId,
      RowTypePtr rowType,
      std::vector<PaimonFieldId> fieldIds,
      std::unordered_map<std::string, int32_t> timestampPrecisions,
      std::unordered_map<std::string, int32_t> charLengths,
      std::vector<std::string> partitionKeys,
      std::vector<std::string> primaryKeys,
      std::unordered_map<std::string, std::string> options,
      bool overwrite,
      std::shared_ptr<const PaimonWriteRestore> restore);

  const std::string& tablePath() const {
    return tablePath_;
  }

  int64_t schemaId() const {
    return schemaId_;
  }

  const RowTypePtr& rowType() const {
    return rowType_;
  }

  const std::vector<PaimonFieldId>& fieldIds() const {
    return fieldIds_;
  }

  /// Returns the Paimon precision of the TIMESTAMP column 'name'.
  int32_t timestampPrecision(const std::string& name) const;

  /// Returns the length 'n' of the CHAR(n) column 'name', or 0 if the column
  /// is not a CHAR column.
  int32_t charLength(const std::string& name) const;

  const std::vector<std::string>& partitionKeys() const {
    return partitionKeys_;
  }

  const std::vector<std::string>& primaryKeys() const {
    return primaryKeys_;
  }

  const std::unordered_map<std::string, std::string>& options() const {
    return options_;
  }

  bool overwrite() const {
    return overwrite_;
  }

  /// Returns the PaimonWriteRestore, or nullptr if there is none.
  const std::shared_ptr<const PaimonWriteRestore>& restore() const {
    return restore_;
  }

  const WriteOptions& writeOptions() const {
    return writeOptions_;
  }

  /// Returns true: each writer of a query writes its own data files. The
  /// writers of a table with fixed buckets must get the rows of a bucket of a
  /// partition all in one writer, which an exchange with a
  /// PaimonPartitionFunctionSpec does, so that the sequence numbers of the
  /// files of the bucket do not overlap.
  bool supportsMultiThreading() const override {
    return true;
  }

  std::string toString() const override;

  folly::dynamic serialize() const override;

  static std::shared_ptr<const PaimonInsertTableHandle> create(
      const folly::dynamic& obj,
      void* context);

  static void registerSerDe();

 private:
  // Root directory of the table, which holds its data files and metadata.
  const std::string tablePath_;
  // ID of the schema that the data files are written with, which their
  // metadata records.
  const int64_t schemaId_;
  // Columns that the write takes and the data files store, in order.
  const RowTypePtr rowType_;
  // Paimon field IDs of the columns of 'rowType_', which data files carry.
  const std::vector<PaimonFieldId> fieldIds_;
  // Paimon precision of each TIMESTAMP column, by column name.
  const std::unordered_map<std::string, int32_t> timestampPrecisions_;
  // Length of each CHAR column, by column name.
  const std::unordered_map<std::string, int32_t> charLengths_;
  // Partition columns, in the order of the partition path.
  const std::vector<std::string> partitionKeys_;
  // Primary key columns. Empty for an append-only table.
  const std::vector<std::string> primaryKeys_;
  // Table options as the engine passes them, which 'writeOptions_' parses.
  const std::unordered_map<std::string, std::string> options_;
  // Whether the write overwrites the partitions it writes.
  const bool overwrite_;
  // Existing state of the buckets the write writes, or nullptr.
  const std::shared_ptr<const PaimonWriteRestore> restore_;
  // Write settings parsed from 'options_'.
  const WriteOptions writeOptions_;
};

} // namespace facebook::velox::connector::paimon
