#include "audio/audio.h"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "common/constants.h"

namespace music_search {

TEST(Audio, ResamplesFiveSecondsToModelRate) {
  std::vector<float> clip(16000 * kSeconds, 0.2f);
  auto result = Resample(clip.data(), clip.size(), 16000);
  ASSERT_EQ(result.size(), kRate * kSeconds);
  EXPECT_NEAR(result[kRate], 0.2f, 1e-5);
}

TEST(Audio, DecodesAnExactFiveSecondMemoryClip) {
  constexpr int rate = 24000;
  constexpr int bytes = rate * 5 * 2;
  std::string clip(44 + bytes, 0);
  auto put = [&](int at, int value) {
    for (int i = 0; i < 4; ++i) clip[at + i] = static_cast<char>(value >> (8 * i));
  };
  clip.replace(0, 4, "RIFF");
  put(4, 36 + bytes);
  clip.replace(8, 8, "WAVEfmt ");
  put(16, 16);
  put(20, 1 | (1 << 16));
  put(24, rate);
  put(28, rate * 2);
  put(32, 2 | (16 << 16));
  clip.replace(36, 4, "data");
  put(40, bytes);
  clip[45] = 64;
  auto audio = ReadQueryWav(clip);
  EXPECT_EQ(audio.rate, rate);
  ASSERT_EQ(audio.samples.size(), rate * kSeconds);
  EXPECT_FLOAT_EQ(audio.samples.front(), 0.5f);
  clip.resize(clip.size() - 4);
  EXPECT_THROW(ReadQueryWav(clip), std::invalid_argument);
  EXPECT_THROW(ReadQueryWav("not audio"), std::invalid_argument);
}

TEST(Audio, RejectsInvalidInputs) {
  const float sample = 0;
  EXPECT_THROW(Resample(&sample, 1, 0), std::invalid_argument);
  EXPECT_THROW(Resample(nullptr, 1, kRate), std::invalid_argument);
  EXPECT_THROW(Resample(&sample, 0, kRate), std::invalid_argument);
}

}  // namespace music_search
