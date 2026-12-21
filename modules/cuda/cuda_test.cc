#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "common/constants.h"
#include "cuda/gpu.h"

namespace music_search {
namespace {

Metric Identity() {
  Metric metric{std::vector<float>(kDim, 0), std::vector<float>(kDim, 1),
                std::vector<float>(kDim * kDim)};
  for (int i = 0; i < kDim; ++i) metric.weights[i * kDim + i] = 1;
  return metric;
}

float Value(const PackedFrame& frame, int d) {
  _Float16 scale;
  std::memcpy(&scale, &frame.scales[d / kGroup], sizeof(scale));
  int code = (frame.codes[d / 2] >> (4 * (d % 2))) & 15;
  return (code - 7) * static_cast<float>(scale);
}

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
  const int length = 6 * kFps - 1;
  const auto fused = gpu.Fuse(views, length);
  ASSERT_EQ(fused.size(), length);
  for (int t = 0; t < length; ++t) {
    int last = t / kFps, first = std::max(0, last - 4);
    for (int w = 0; w < 6; ++w) {
      double expected = w < first || w > last ? 0 : 1.0 / std::sqrt(1 + last - first);
      EXPECT_NEAR(Value(fused[t], w), expected, 0.0005) << "Frame " << t;
    }
  }
  EXPECT_THROW(gpu.Fuse(views, kFrames), std::invalid_argument);
  metric.weights.assign(kDim, 1);
  EXPECT_THROW({ SearchGpu invalid(metric); }, std::invalid_argument);
  metric.weights.clear();
  EXPECT_THROW({ SearchGpu invalid(metric); }, std::invalid_argument);
  metric = Identity();
  metric.stddev[0] = 0;
  EXPECT_THROW({ SearchGpu invalid(metric); }, std::invalid_argument);
}

TEST(Retrieval, UsesSignedNibblesAndIndependentScalesAfterDense) {
  auto metric = Identity();
  metric.weights.assign(kDim * kDim, 0);
  metric.weights[0] = -7;
  metric.weights[1] = 3;
  metric.weights[64] = 0.01f;
  std::vector<float> views(kSeconds * kElements);
  for (int i = 0; i < kSeconds * kFrames; ++i) views[i * kDim] = 1;
  auto dense = SearchGpu(metric).Fuse(views, kFrames);
  auto& frame = dense.front();
  EXPECT_EQ(frame.codes[0], 0xa0);
  EXPECT_EQ(frame.codes[32], 0x7e);
  EXPECT_EQ(frame.codes[100], 0x77);
  EXPECT_EQ(frame.scales[3], 0);
  EXPECT_NEAR(Value(frame, 0), -7 / std::sqrt(58.), 0.0005);
  EXPECT_NEAR(Value(frame, 1), 3 / std::sqrt(58.), 0.0005);
  EXPECT_NEAR(Value(frame, 64), 0.01 / std::sqrt(58.), 0.000005);
}

TEST(Retrieval, FindsBatchedDtwMatchesAcrossTileBoundaries) {
  SearchGpu gpu(Identity());
  constexpr int kSplit = 16500;
  constexpr int kEnd = kSplit + 2 * kFrames;
  std::vector<float> queries(2 * kElements);
  std::vector<PackedFrame> bank(kEnd);
  auto set = [&](int row, int d) {
    auto& frame = bank[row];
    std::fill_n(frame.codes, kDim / 2, 0x77);
    frame.scales[d / kGroup] = 0x3000;  // 0.125
    frame.codes[d / 2] = d % 2 ? 0xe7 : 0x7e;
  };
  for (int i = 0; i < kFrames; ++i) {
    queries[i * kDim + i] = 1;
    queries[kElements + i * kDim + 100 + i] = 1;
    set(16350 + i, i);
    for (int start : {kSplit, kSplit + kFrames}) set(start + i, 100 + i);
  }
  EXPECT_THROW(gpu.Search(queries.data(), 1), std::invalid_argument);
  EXPECT_THROW(gpu.SetGallery(bank, {0, kEnd - 1}), std::invalid_argument);
  gpu.SetGallery(bank, {0, kSplit, kEnd});
  auto matches = gpu.Search(queries.data(), 2);
  ASSERT_EQ(matches.size(), 4u);
  EXPECT_EQ(matches[0].score, 1);
  EXPECT_EQ(matches[0].begin, 16350);
  EXPECT_EQ(matches[0].end, 16350 + kFrames);
  EXPECT_EQ(matches[1].score, 0);
  EXPECT_EQ(matches[2].score, 0);
  EXPECT_EQ(matches[3].score, 1);
  EXPECT_EQ(matches[3].begin, 0);
  EXPECT_EQ(matches[3].end, kFrames);
}

TEST(Retrieval, QuantizesBothSidesBeforeScoring) {
  SearchGpu gpu(Identity());
  std::vector<float> views(kSeconds * kElements);
  for (int i = 0; i < kSeconds * kFrames; ++i) {
    views[i * kDim] = 1;
    views[i * kDim + 1] = 0.05f;
  }
  auto bank = gpu.Fuse(views, kFrames);
  ASSERT_EQ(Value(bank[0], 1), 0);
  gpu.SetGallery(bank, {0, kFrames});
  EXPECT_EQ(gpu.Search(views.data(), 1).front().score, 1.);
}
}  // namespace
}  // namespace music_search
