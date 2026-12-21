#include <gtest/gtest.h>

#include <algorithm>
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
  auto queries = Covers80Queries(MUSIC_SEARCH_TEST_ASSETS);
  EXPECT_EQ(queries.at(tracks.front().id).front(), 38089);
  for (const auto& track : tracks) {
    auto& offsets = queries.at(track.id);
    ASSERT_EQ(offsets.size(), 10u);
    std::sort(offsets.begin(), offsets.end());
    for (size_t i = 1; i < offsets.size(); ++i)
      EXPECT_GE(offsets[i] - offsets[i - 1], 16000 * kSeconds);
  }
}

TEST(Storage, ReferenceCacheContainsOnlyWindowsAndFrameCount) {
  const std::filesystem::path path = "test-features.npz";
  std::vector<float> views(kSeconds * kElements, 0.25f);
  WriteFeatures(path, views, kFrames);
  const auto cached = ReadNpz(path);
  std::filesystem::remove(path);
  ASSERT_EQ(cached.values.size(), 1u);
  EXPECT_EQ(cached.values.at("views"), views);
  ASSERT_EQ(cached.integers.size(), 1u);
  EXPECT_EQ(cached.integers.at("frames").at(0), kFrames);
}

}  // namespace music_search
