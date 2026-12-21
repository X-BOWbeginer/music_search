#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace music_search {

struct Audio {
  int rate;
  std::vector<float> samples;
  std::string title{}, artist{};
};

const char* AudioMimeType(std::string_view extension);
std::string PreviewWav(const std::filesystem::path& path);
Audio DecodeM4a(std::string_view bytes);
Audio ReadAudio(const std::filesystem::path& path, double start_seconds = -1);
Audio ReadUpload(const std::filesystem::path& path);
Audio ReadQueryWav(std::string_view bytes);
std::vector<float> Resample(const float* samples, size_t count, int rate);

}  // namespace music_search
