#include "music/audio/audio.h"

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "music/constants.h"

namespace music {

TEST(Audio, ResamplesFiveSecondsToModelRate) {
  std::vector<float> clip(16000 * kSeconds, 0.2f);
  auto result = Resample(clip.data(), clip.size(), 16000);
  ASSERT_EQ(result.size(), kRate * kSeconds);
  EXPECT_NEAR(result[kRate], 0.2f, 1e-5);
}

TEST(Audio, RejectsInvalidInputs) {
  const float sample = 0;
  EXPECT_THROW(Resample(&sample, 1, 0), std::invalid_argument);
  EXPECT_THROW(Resample(nullptr, 1, kRate), std::invalid_argument);
  EXPECT_THROW(Resample(&sample, 0, kRate), std::invalid_argument);
}

}  // namespace music
