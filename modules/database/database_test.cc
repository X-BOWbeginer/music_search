#include "database/database.h"

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <vector>

#include "common/constants.h"

namespace music_search {
namespace {

TEST(Database, RestoresFrameOrderAcrossDifferentStorageAndGalleryOrders) {
  Database db(":memory:", Database::Mode::kReadWrite);
  db.Query(
      "CREATE TABLE embeddings(recording_id VARCHAR NOT NULL, frame_index INTEGER NOT NULL, "
      "embedding FLOAT[1024] NOT NULL)");
  std::vector<float> first(kElements);
  std::vector<float> second(2111 * kDim);
  first[0] = 0.5f;
  first.back() = -0.25f;
  second[2049 * kDim + 20] = -0.125f;
  second.back() = 0.625f;
  db.WriteFrames("second", second);
  db.WriteFrames("first", first);
  std::vector<float> frames;
  db.ReadFrames({"first", "second"}, {0, kFrames, kFrames + 2111}, frames);
  first.insert(first.end(), second.begin(), second.end());
  EXPECT_EQ(frames, first);
  EXPECT_THROW(db.ReadFrames({"first", "second"}, {0, kFrames, kFrames + 2110}, frames),
               std::runtime_error);
}

TEST(Database, RejectsShortAndNonfiniteSequences) {
  Database db(":memory:", Database::Mode::kReadWrite);
  EXPECT_THROW(db.WriteFrames("short", std::vector<float>(kDim)), std::invalid_argument);
  std::vector<float> invalid(kElements);
  invalid[3] = std::numeric_limits<float>::infinity();
  EXPECT_THROW(db.WriteFrames("invalid", invalid), std::runtime_error);
}

TEST(Database, RejectsWrongFrameShapesAndTypesBeforeCopying) {
  for (const auto* type : {"FLOAT[16]", "DOUBLE[1024]", "FLOAT[]"}) {
    Database db(":memory:", Database::Mode::kReadWrite);
    db.Query(std::string(
                 "CREATE TABLE embeddings(recording_id VARCHAR, frame_index INTEGER, embedding ") +
             type + ")");
    std::vector<float> data(kElements);
    EXPECT_THROW(db.WriteFrames("wrong", data), std::runtime_error);
    EXPECT_THROW(db.ReadFrames({"wrong"}, {0, kFrames}, data), std::runtime_error);
  }
}

TEST(Database, RejectsNullCoordinatesMissingAndDuplicateFrames) {
  Database db(":memory:", Database::Mode::kReadWrite);
  db.Query(
      "CREATE TABLE embeddings(recording_id VARCHAR, frame_index INTEGER, embedding FLOAT[1024])");
  std::vector<float> data(kElements);
  db.WriteFrames("song", data);
  for (const auto* mutation : {"UPDATE embeddings SET embedding = array_resize([NULL]::FLOAT[], "
                               "1024, 0) WHERE frame_index = 2",
                               "UPDATE embeddings SET frame_index = NULL WHERE frame_index = 2",
                               "UPDATE embeddings SET frame_index = 3 WHERE frame_index = 2",
                               "DELETE FROM embeddings WHERE frame_index = 2"}) {
    db.Query("BEGIN TRANSACTION");
    db.Query(mutation);
    EXPECT_THROW(db.ReadFrames({"song"}, {0, kFrames}, data), std::runtime_error) << mutation;
    db.Query("ROLLBACK");
  }
  EXPECT_NO_THROW(db.ReadFrames({"song"}, {0, kFrames}, data));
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
