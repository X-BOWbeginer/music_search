#include "library/library.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "audio/audio.h"
#include "audio/encoder.h"
#include "audio/test_wav.h"
#include "common/constants.h"
#include "common/paths.h"
#include "database/database.h"
#include "io/npz.h"

namespace fs = std::filesystem;

namespace music_search {
namespace {

class TemporaryLibrary : public testing::Test {
 protected:
  void SetUp() override {
    auto pattern = (fs::temp_directory_path() / "music-search-XXXXXX").string();
    ASSERT_NE(mkdtemp(pattern.data()), nullptr);
    path = pattern;
  }

  void TearDown() override {
    if (!path.empty()) fs::remove_all(path);
  }

  fs::path path;
};

TEST_F(TemporaryLibrary, OnlyOwnsDedicatedDirectoriesAndManagedAudio) {
  fs::create_directory(path / "originals");
  std::ofstream(path / "originals" / "song.wav") << "original";
  EXPECT_THROW(Storage(path / "originals", path / "seed.duckdb", {}), std::runtime_error);
  Storage storage(path / "library", path / "seed.duckdb", {});
  EXPECT_THROW(Storage(path / "library", path / "seed.duckdb", {}), std::runtime_error);
  std::ofstream(storage.Incoming(".wav")) << "partial";
  std::ofstream(storage.Audio() / "private.mp3") << "private";
  auto unused = storage.Audio() / (std::string(64, 'a') + ".webm");
  std::ofstream(unused) << "unreferenced";
  fs::create_symlink(path / "originals" / "song.wav", storage.Audio() / "external.wav");
  EXPECT_TRUE(AudioPath({"x", "external.wav", {}}, storage.Audio()).empty());
  EXPECT_TRUE(AudioPath({"x", "../../originals/song.wav", {}}, storage.Audio()).empty());
  storage.Collect({});
  EXPECT_TRUE(fs::is_regular_file(path / "originals" / "song.wav"));
  EXPECT_TRUE(fs::is_regular_file(storage.Audio() / "private.mp3"));
  EXPECT_FALSE(fs::exists(storage.Incoming(".wav")));
  EXPECT_FALSE(fs::exists(unused));
  EXPECT_EQ(AudioExtension("Two.WAV"), ".wav");
  for (const auto* ext : {".mp3", ".wav", ".flac", ".ogg", ".oga", ".opus", ".webm"})
    EXPECT_EQ(AudioExtension(std::string("song") + ext), ext);
  for (const auto* ext : {".m4a", ".aac", ".aiff", ".aif", ".exe"})
    EXPECT_THROW(AudioExtension(std::string("song") + ext), std::invalid_argument);
}

TEST_F(TemporaryLibrary, DownmixesBeforeCroppingAndChecksTheContainer) {
  constexpr int rate = 44100;
  auto stereo = TestWav(rate, 6 * rate, 2);
  stereo[44 + 4 * rate + 1] = 64;
  std::ofstream(path / "track.wav", std::ios::binary) << stereo;
  const auto audio = ReadUpload(path / "track.wav");
  ASSERT_EQ(audio.samples.size(), 6 * rate);
  EXPECT_FLOAT_EQ(audio.samples[rate], 0.25f);
  auto clip = ReadAudio(path / "track.wav", 1);
  ASSERT_EQ(clip.samples.size(), 5 * rate);
  EXPECT_FLOAT_EQ(clip.samples.front(), 0.25f);
  EXPECT_THROW(ReadAudio(path / "track.wav", 1.1), std::runtime_error);
  std::ofstream(path / "track.ogg", std::ios::binary) << stereo;
  EXPECT_THROW(ReadUpload(path / "track.ogg"), std::invalid_argument);
}

std::string Contents(const fs::path& file) {
  std::ifstream input(file, std::ios::binary);
  return {std::istreambuf_iterator<char>(input), {}};
}

TEST_F(TemporaryLibrary, PreservesEmptyAndEditedLibrariesAndRestoresSeed) {
  const auto project = fs::path(MUSIC_SEARCH_TEST_ASSETS).parent_path();
  const auto model = project / paths::kEncoder;
  if (!fs::is_regular_file(model)) GTEST_SKIP() << "Install the encoder for the GPU library test";
  const auto source = path / "source";
  auto track = Catalog(project / "assets").front();
  track.root = source.string();
  const auto relative = track.name + ".mp3";
  const auto song = source / relative;
  const auto sample = project / paths::kAudio / relative;
  if (!fs::is_regular_file(sample)) GTEST_SKIP() << "Install data.zip for the library test";
  const auto seed = path / "seed.duckdb";
  const auto dir = path / "library";
  fs::create_directories(song.parent_path());
  fs::copy_file(sample, song);
  auto tone = TestWav(kRate, kRate * 7);
  for (int i = 0; i < kRate * 7; ++i)
    tone[45 + i * 2] = static_cast<char>(64 * std::sin(i * 330 * 6.283185307 / kRate));
  std::ofstream(path / "new.wav", std::ios::binary) << tone;
  const auto original = Contents(song);
  const auto upload = Contents(path / "new.wav");
  const auto metric = path / "identity.npz";
  std::vector<float> weights(kDim * kDim);
  for (int i = 0; i < kDim; ++i) weights[i * kDim + i] = 1;
  WriteMetric(metric, std::vector<float>(kDim), std::vector<float>(kDim, 1), weights);
  const auto excerpt = ReadAudio(song, 0);
  WriteFeatures(path / (track.id + ".npz"), Encoder(model).Views(excerpt), kFrames);
  BuildIndex(seed, metric, path, model, {track});
  {
    Database db(seed, Database::Mode::kReadOnly);
    EXPECT_EQ(db.Scalar("SELECT source_hash FROM recordings"), db.FileHash(song));
    EXPECT_THROW(LoadIndex(db, ""), std::runtime_error);
  }
  EXPECT_THROW(Library(dir, seed, path / "missing", model), std::invalid_argument);
  const auto seed_bytes = Contents(seed);
  const auto clip = ReadAudio(path / "new.wav", 0);
  std::string first, added;
  {
    Library library(dir, seed, source, model);
    ASSERT_EQ(library.Tracks().size(), 1u);
    const auto track = library.Tracks().front();
    first = track.id;
    EXPECT_EQ(library.Status().recordings, 1u);
    EXPECT_EQ(library.FindTrack(first).value().name, track.name);
    EXPECT_FALSE(library.FindTrack("unknown").has_value());
    auto copy = AudioPath(track);
    EXPECT_EQ(Contents(copy), original);
    EXPECT_FALSE(fs::equivalent(copy, song));
    const auto revision = library.Status().revision;
    EXPECT_FALSE(library.Remove("unknown"));
    EXPECT_EQ(library.Status().revision, revision);
    EXPECT_TRUE(library.Remove(first));
    EXPECT_GT(library.Status().revision, revision);
    EXPECT_FALSE(fs::exists(copy));
    EXPECT_EQ(library.Status().recordings, 0u);
    EXPECT_FALSE(library.FindTrack(first).has_value());
    EXPECT_TRUE(library.Search(clip).empty());
  }
  {
    Library library(dir, seed, source, model);
    EXPECT_EQ(library.Stats().recordings, 0u);
    EXPECT_EQ(library.Stats().audio_bytes, 0u);
    size_t progress = 0;
    auto result = library.Import({{"Test.wav", upload}, {"Also.wav", upload}, {"Bad.mp3", "bad"}},
                                 [&](size_t count) { progress = count; });
    EXPECT_EQ(progress, 3u);
    EXPECT_EQ(result.added, 1u);
    EXPECT_EQ(result.duplicates, 1u);
    EXPECT_EQ(result.errors.size(), 1u);
    auto hits = library.Search(clip);
    ASSERT_EQ(hits.size(), 1u);
    added = hits.front().track.id;
    const auto revision = library.Status().revision;
    EXPECT_TRUE(library.Rename(added, " My title ", "Artist"));
    EXPECT_GT(library.Status().revision, revision);
    EXPECT_THROW(library.Rename(added, " ", ""), std::invalid_argument);
    EXPECT_EQ(library.FindTrack(added).value().title, "My title");
  }
  {
    Library library(dir, seed, source, model);
    auto hits = library.Search(clip);
    ASSERT_EQ(hits.size(), 1u);
    EXPECT_EQ(hits.front().track.id, added);
    EXPECT_EQ(hits.front().track.title, "My title");
    EXPECT_EQ(hits.front().track.artist, "Artist");
    auto copy = AudioPath(hits.front().track);
    EXPECT_EQ(Contents(copy), upload);
    fs::copy_file(seed, path / "bad.duckdb");
    {
      Database db(path / "bad.duckdb", Database::Mode::kReadWrite);
      db.Query("UPDATE settings SET encoder_hash = 'incompatible'");
    }
    fs::rename(seed, path / "saved.duckdb");
    fs::rename(path / "bad.duckdb", seed);
    EXPECT_THROW(library.Reset(), std::runtime_error);
    EXPECT_EQ(library.Search(clip).at(0).track.id, added);
    fs::remove(seed);
    EXPECT_THROW(library.Reset(), std::runtime_error);
    EXPECT_EQ(Contents(copy), upload);
    EXPECT_EQ(library.Search(clip).at(0).track.id, added);
    fs::rename(path / "saved.duckdb", seed);
    fs::rename(song, path / "saved.mp3");
    EXPECT_THROW(library.Reset(), std::invalid_argument);
    EXPECT_EQ(Contents(copy), upload);
    fs::rename(path / "saved.mp3", song);
    library.Reset();
    EXPECT_FALSE(fs::exists(copy));
    ASSERT_EQ(library.Tracks().size(), 1u);
    EXPECT_EQ(library.Tracks().front().id, first);
    EXPECT_EQ(Contents(AudioPath(library.Tracks().front())), original);
    EXPECT_EQ(Contents(seed), seed_bytes);
    EXPECT_EQ(Contents(song), original);
  }
}

}  // namespace
}  // namespace music_search
