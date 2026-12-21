#pragma once

#include <string>

namespace music_search {

// Produce independent PCM fixtures for the decoder and library tests.
inline std::string TestWav(int rate, int frames, int channels = 1) {
  const int bytes = frames * channels * 2;
  std::string clip(44 + bytes, 0);
  auto put = [&](int at, int value) {
    for (int i = 0; i < 4; ++i) clip[at + i] = static_cast<char>(value >> (8 * i));
  };
  clip.replace(0, 4, "RIFF");
  put(4, 36 + bytes);
  clip.replace(8, 8, "WAVEfmt ");
  put(16, 16);
  put(20, 1 | (channels << 16));
  put(24, rate);
  put(28, rate * channels * 2);
  put(32, 2 * channels | (16 << 16));
  clip.replace(36, 4, "data");
  put(40, bytes);
  return clip;
}

}  // namespace music_search
