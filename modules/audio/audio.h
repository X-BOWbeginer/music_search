#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace music_search {

struct Audio {
  int rate;
  std::vector<float> samples;
  std::string title{}, artist{};
  int FrameCount() const;
};

const char* AudioMimeType(std::string_view extension);
Audio DecodeM4a(std::string_view bytes);
Audio ReadAudio(const std::filesystem::path& path,
                std::optional<double> start_seconds = std::nullopt);
Audio ReadUpload(const std::filesystem::path& path);
Audio ReadQueryWav(std::string_view bytes);
std::vector<float> Resample(const float* samples, size_t count, int rate);

}  // namespace music_search
