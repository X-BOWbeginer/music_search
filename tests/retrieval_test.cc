#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "music/constants.h"
#include "music/retrieval/gpu.h"
#include "music/retrieval/search.h"

namespace music {
namespace {

Metric Identity() { return {std::vector<float>(kDim, 0), std::vector<float>(kDim, 1), {}}; }

TEST(Retrieval, FusesOffsetsAndPartialTail) {
  auto metric = Identity();
  metric.mean[0] = 1;
  metric.stddev[0] = 2;
  std::vector<float> views(6 * kElements);
  for (int w = 0; w < 6; ++w) {
    for (int i = 0; i < kFrames; ++i) {
      float* frame = views.data() + w * kElements + i * kDim;
      frame[0] = 1;
      frame[w] += w + 1;
    }
  }
  SearchGpu gpu(metric);
  const auto fused = gpu.Fuse(views, 29);
  for (int t = 0; t < 29; ++t) {
    int last = t / kFps, first = std::max(0, last - 4);
    for (int w = 0; w < 6; ++w) {
      double expected = w < first || w > last ? 0 : 1.0 / std::sqrt(1 + last - first);
      EXPECT_NEAR(fused[t * kDim + w], expected, 1e-6) << "Frame " << t;
    }
  }
  EXPECT_THROW(gpu.Fuse(views, 25), std::invalid_argument);
  metric.stddev[0] = 0;
  EXPECT_THROW({ SearchGpu invalid(metric); }, std::invalid_argument);
}

TEST(Retrieval, AppliesDiagonalAndDenseMetrics) {
  auto metric = Identity();
  metric.mean[0] = 1;
  metric.stddev[0] = 2;
  metric.weights.resize(kDim, 1);
  metric.weights[0] = 2;
  std::vector<float> views(5 * kElements);
  for (int i = 0; i < 5 * kFrames; ++i) {
    views[i * kDim] = 5;
    views[i * kDim + 1] = 3;
  }
  auto diagonal = SearchGpu(metric).Fuse(views, kFrames);
  EXPECT_NEAR(diagonal[0], 0.8f, 1e-6);
  EXPECT_NEAR(diagonal[1], 0.6f, 1e-6);
  metric.weights.assign(kDim * kDim, 0);
  metric.weights[1] = 2;
  metric.weights[kDim] = 1;
  auto dense = SearchGpu(metric).Fuse(views, kFrames);
  EXPECT_NEAR(dense[0], 0.6f, 1e-6);
  EXPECT_NEAR(dense[1], 0.8f, 1e-6);
}

TEST(Retrieval, FindsBatchedDtwMatchesAcrossTileBoundaries) {
  SearchGpu gpu(Identity());
  std::vector<float> queries(2 * kElements), bank(620 * kDim);
  for (int i = 0; i < kFrames; ++i) {
    queries[i * kDim + i] = 1;
    queries[kElements + i * kDim + 100 + i] = 1;
    // The first match straddles the CUDA tile boundary.
    bank[(502 + i) * kDim + i] = 1;
    for (int start : {550, 580}) bank[(start + i) * kDim + 100 + i] = 1;
  }
  EXPECT_THROW(gpu.Search(queries.data(), 1), std::invalid_argument);
  EXPECT_THROW(gpu.SetGallery(bank, {0, 619}), std::invalid_argument);
  gpu.SetGallery(bank, {0, 550, 620});
  auto matches = gpu.Search(queries.data(), 2);
  ASSERT_EQ(matches.size(), 4u);
  EXPECT_EQ(matches[0].score, 1);
  EXPECT_EQ(matches[0].begin, 502);
  EXPECT_EQ(matches[0].end, 527);
  EXPECT_EQ(matches[1].score, 0);
  EXPECT_EQ(matches[2].score, 0);
  EXPECT_EQ(matches[3].score, 1);
  EXPECT_EQ(matches[3].begin, 0);
  EXPECT_EQ(matches[3].end, 25);
}

TEST(Retrieval, RanksTiesStablyAndRejectsInvalidScores) {
  Match matches[] = {{0.1, 0, 5}, {0.8, 2, 7}, {0.8, 1, 6}};
  EXPECT_EQ(RankMatches(matches, 3), (std::vector<size_t>{1, 2, 0}));
  matches[0].score = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(RankMatches(matches, 3), std::runtime_error);
}

}  // namespace
}  // namespace music
