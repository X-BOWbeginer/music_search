#include <gtest/gtest.h>

#include <algorithm>
#include <set>
#include <stdexcept>

#include "common/constants.h"
#include "training/train.h"

namespace music_search {

TEST(Training, SamplesEachWorkOncePerBatchWithADifferentVersion) {
  Works works(kBatch);
  for (int i = 0; i < kBatch; ++i) {
    for (int j = 0; j < 2; ++j) {
      works[i].push_back({std::to_string(j), std::vector<PackedFrame>(kFrames), {0}});
      works[i].back().frames.front().codes[0] = 2 * i + j;
    }
  }
  std::mt19937 rng(42);
  auto examples = SampleEpoch(works, rng);
  ASSERT_EQ(examples.size(), 2 * kBatch);
  std::set<int> sources;
  for (int batch = 0; batch < 2; ++batch) {
    std::set<int> selected;
    for (int i = 0; i < kBatch; ++i) {
      const auto& example = examples[batch * kBatch + i];
      int source = example.clip[0].codes[0];
      sources.insert(source);
      EXPECT_TRUE(selected.insert(source / 2).second);
      EXPECT_EQ(example.reference->front().codes[0], source ^ 1);
    }
  }
  EXPECT_EQ(sources.size(), 2 * kBatch);
  EXPECT_THROW(SampleEpoch({}, rng), std::invalid_argument);
}

TEST(Training, UpdatesIdentityOnPackedInputs) {
  TrainingData data;
  data.metric.mean.resize(kDim);
  data.metric.stddev.assign(kDim, 1.f);
  data.works.resize(kBatch);
  std::mt19937 rng(7);
  for (auto& work : data.works) {
    for (int i = 0; i < 2; ++i) {
      Recording track{std::to_string(i), std::vector<PackedFrame>(kFrames), {0}};
      for (auto& frame : track.frames) {
        std::fill_n(frame.scales, kDim / kGroup, 0x2000);
        for (auto& byte : frame.codes) byte = (rng() % 15) | ((rng() % 15) << 4);
      }
      work.push_back(std::move(track));
    }
  }
  auto fitted = Refit(std::move(data), 1, 42);
  ASSERT_EQ(fitted.weights.size(), kDim * kDim);
  EXPECT_NEAR(fitted.weights[0], 1., 0.002);
  EXPECT_NE(fitted.weights[1], 0.f);
}

}  // namespace music_search
