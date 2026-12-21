#include "database/database.h"

#include <gtest/gtest.h>

#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <vector>

#include "common/constants.h"

namespace music_search {
namespace {
TEST(Database, RoundTripsPackedRecordingsInGalleryOrder) {
  Database db(":memory:", Database::Mode::kReadWrite);
  db.Query("CREATE TABLE embeddings(recording_id VARCHAR PRIMARY KEY, embedding BLOB NOT NULL)");
  std::vector<PackedFrame> first(kFrames), second(2111), out;
  first.front().scales[1] = 0x3000;
  first.back().codes[511] = 0x42;
  second[2049].codes[511] = 0x7e;
  db.WriteFrames("second", second);
  db.WriteFrames("first", first);
  db.ReadFrames({"first", "second"}, {0, kFrames, kFrames + 2111}, out);
  first.insert(first.end(), second.begin(), second.end());
  ASSERT_EQ(out.size(), first.size());
  EXPECT_EQ(std::memcmp(first.data(), out.data(), out.size() * sizeof(PackedFrame)), 0);
  EXPECT_EQ(db.Scalar("SELECT sum(octet_length(embedding)) FROM embeddings"),
            std::to_string(out.size() * 544));
  EXPECT_THROW(db.ReadFrames({"first", "first"}, {0, kFrames, kFrames + 2111}, out),
               std::runtime_error);
  EXPECT_THROW(db.ReadFrames({"first", "second"}, {0, kFrames, kFrames + 2110}, out),
               std::runtime_error);
  EXPECT_THROW(db.WriteFrames("bad", std::vector<PackedFrame>(1)), std::invalid_argument);
}

TEST(Database, RejectsInvalidCodesScalesAndDamagedBlobs) {
  Database db(":memory:", Database::Mode::kReadWrite);
  db.Query("CREATE TABLE embeddings(recording_id VARCHAR, embedding BLOB)");
  std::vector<PackedFrame> data(kFrames), out;
  db.WriteFrames("song", data);
  data[1].scales[0] = 0x7c00;
  EXPECT_THROW(db.WriteFrames("bad", data), std::runtime_error);
  data[1].scales[0] = 0;
  data[0].codes[2] = 0x7f;
  EXPECT_THROW(db.WriteFrames("bad", data), std::runtime_error);
  for (auto statement :
       {"UPDATE embeddings SET embedding=NULL", "UPDATE embeddings SET embedding='A'::BLOB",
        "DELETE FROM embeddings", "UPDATE embeddings SET recording_id='wrong'",
        "INSERT INTO embeddings SELECT * FROM embeddings"}) {
    db.Query("BEGIN TRANSACTION");
    db.Query(statement);
    EXPECT_THROW(db.ReadFrames({"song"}, {0, kFrames}, out), std::runtime_error);
    db.Query("ROLLBACK");
  }
}

TEST(Database, ReadsOnlySelectedAudioFromParquet) {
  Database db(":memory:", Database::Mode::kReadWrite);
  const std::filesystem::path shard = "test-shard.parquet";
  db.Query(
      "COPY (SELECT id, struct_pack(bytes := payload::BLOB) AS audio "
      "FROM (VALUES ('1__0', 'selected'), ('2__1', ''), ('3__1', 'other')) "
      "AS clips(id, payload)) TO 'test-shard.parquet' (FORMAT PARQUET)");
  EXPECT_TRUE(db.AudioShard(shard, {}).empty());
  EXPECT_TRUE(db.AudioShard(shard, {"missing"}).empty());
  EXPECT_EQ(db.AudioShard(shard, {"1__0", "missing"}), (std::vector<Row>{{"1__0", "selected"}}));
  EXPECT_THROW(db.AudioShard(shard, {"2__1"}), std::runtime_error);
  std::filesystem::remove(shard);
}

TEST(Database, UsesBoundParametersAndRollsBackUncommittedUpdates) {
  Database db(":memory:", Database::Mode::kReadWrite);
  db.Query("CREATE TABLE names(title VARCHAR)");
  db.Query("INSERT INTO names VALUES (?)", {"A singer's song"});
  db.Query("BEGIN TRANSACTION");
  db.Query("UPDATE names SET title = ?", {"Replacement"});
  db.Query("ROLLBACK");
  EXPECT_EQ(db.Scalar("SELECT title FROM names"), "A singer's song");
}

}  // namespace
}  // namespace music_search
