#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace music {

struct Audio {
  int rate;
  std::vector<float> samples;
};

Audio ReadAudio(const std::filesystem::path& path, double start_seconds = -1);
std::vector<float> Resample(const float* samples, size_t count, int rate);

}  // namespace music
