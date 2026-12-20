#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "retrieval/search.h"

namespace music_search {
namespace {

TEST(Retrieval, TopKMatchesFullStableRankingIncludingBoundaryTies) {
  std::vector<Match> matches(257);
  std::vector<size_t> reference(matches.size());
  std::iota(reference.begin(), reference.end(), 0);
  for (size_t i : reference) matches[i].score = (i * 17) % 31;
  std::stable_sort(reference.begin(), reference.end(),
                   [&](size_t a, size_t b) { return matches[a].score > matches[b].score; });
  for (size_t k : {0, 1, 5, 10, 256, 257, 300}) {
    std::vector<size_t> expected(reference.begin(),
                                 reference.begin() + std::min(k, matches.size()));
    EXPECT_EQ(RankMatches(matches.data(), matches.size(), k), expected);
  }
  matches.back().score = std::numeric_limits<double>::infinity();
  EXPECT_THROW(RankMatches(matches.data(), matches.size(), 1), std::runtime_error);
}

TEST(Retrieval, RanksTiesStablyAndRejectsInvalidScores) {
  Match matches[] = {{0.1, 0, 5}, {0.8, 2, 7}, {0.8, 1, 6}};
  EXPECT_EQ(RankMatches(matches, 3), (std::vector<size_t>{1, 2, 0}));
  matches[0].score = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(RankMatches(matches, 3), std::runtime_error);
}

}  // namespace
}  // namespace music_search
