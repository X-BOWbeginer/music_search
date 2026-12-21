#include "audio/audio.h"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "audio/test_wav.h"
#include "common/constants.h"

namespace music_search {

TEST(Audio, ResamplesFiveSecondsToModelRate) {
  for (int rate : {8000, 16000, 22050, 24000, 44100, 48000, 96000, 192000}) {
    SCOPED_TRACE(rate);
    std::vector<float> clip(rate * kSeconds, 0.2f);
    auto result = Resample(clip.data(), clip.size(), rate);
    ASSERT_EQ(result.size(), kRate * kSeconds);
    EXPECT_NEAR(result[kRate], 0.2f, 1e-5);
  }
}

TEST(Audio, DecodesAnExactFiveSecondMemoryClip) {
  constexpr int rate = 24000;
  auto clip = TestWav(rate, rate * kSeconds);
  clip[45] = 64;
  auto audio = ReadQueryWav(clip);
  EXPECT_EQ(audio.rate, rate);
  ASSERT_EQ(audio.samples.size(), rate * kSeconds);
  EXPECT_FLOAT_EQ(audio.samples.front(), 0.5f);
  clip.resize(clip.size() - 4);
  EXPECT_THROW(ReadQueryWav(clip), std::invalid_argument);
  EXPECT_THROW(ReadQueryWav("not audio"), std::invalid_argument);
}

TEST(Audio, RequiresAnExactMonoPcmQuery) {
  constexpr int frames = kRate * kSeconds;
  EXPECT_THROW(ReadQueryWav(TestWav(kRate, frames - 1)), std::invalid_argument);
  EXPECT_THROW(ReadQueryWav(TestWav(kRate, frames + 1)), std::invalid_argument);
  EXPECT_THROW(ReadQueryWav(TestWav(kRate, frames, 2)), std::invalid_argument);
  EXPECT_THROW(ReadQueryWav(TestWav(4000, 4000 * kSeconds)), std::invalid_argument);
}

TEST(Audio, RejectsInvalidInputs) {
  const float sample = 0;
  EXPECT_THROW(Resample(&sample, 1, 0), std::invalid_argument);
  EXPECT_THROW(Resample(nullptr, 1, kRate), std::invalid_argument);
  EXPECT_THROW(Resample(&sample, 0, kRate), std::invalid_argument);
}

}  // namespace music_search
