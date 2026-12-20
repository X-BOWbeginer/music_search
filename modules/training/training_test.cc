#include <gtest/gtest.h>

#include <set>
#include <stdexcept>

#include "common/constants.h"
#include "training/train.h"

namespace music_search {

TEST(Training, SamplesEachWorkOncePerBatchWithADifferentVersion) {
  Works works(kBatch);
  for (int i = 0; i < kBatch; ++i) {
    for (int j = 0; j < 2; ++j) {
      works[i].push_back({std::to_string(j), std::vector<uint16_t>(kElements, 2 * i + j), {0}});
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
      int source = example.clip[0];
      sources.insert(source);
      EXPECT_TRUE(selected.insert(source / 2).second);
      EXPECT_EQ(example.reference->front(), source ^ 1);
    }
  }
  EXPECT_EQ(sources.size(), 2 * kBatch);
  EXPECT_THROW(SampleEpoch({}, rng), std::invalid_argument);
}

}  // namespace music_search
