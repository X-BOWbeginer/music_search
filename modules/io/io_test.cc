#include <gtest/gtest.h>

#include <filesystem>
#include <vector>

#include "common/constants.h"
#include "io/catalog.h"
#include "io/npz.h"

namespace music_search {

TEST(Storage, ReadsAllCovers80QueriesInOrder) {
  auto tracks = Catalog(MUSIC_SEARCH_TEST_ASSETS);
  ASSERT_EQ(tracks.size(), 160u);
  EXPECT_EQ(tracks.front().id, "00_1");
  EXPECT_EQ(tracks.back().id, "79_2");
  EXPECT_EQ(tracks.front().offsets.at(0), 38089);
  for (const auto& track : tracks) EXPECT_EQ(track.offsets.size(), 10u);
}

TEST(Storage, RoundTripsFeaturesAndSkipsReferenceViews) {
  const std::filesystem::path path = "test-features.npz";
  std::vector<float> views(5 * kElements, 0.25f), clips(kElements, -0.5f);
  std::vector<int64_t> offsets{250};
  WriteFeatures(path, views, kFrames, clips, offsets);
  const auto cached = ReadNpz(path);
  const auto partial = ReadNpz(path, false);
  std::filesystem::remove(path);
  EXPECT_EQ(cached.values.at("views"), views);
  EXPECT_EQ(partial.values.count("views"), 0u);
  EXPECT_EQ(cached.integers.at("frames").at(0), kFrames);
  EXPECT_EQ(partial.integers.at("offsets"), offsets);
  EXPECT_EQ(partial.values.at("queries"), clips);
}

}  // namespace music_search
