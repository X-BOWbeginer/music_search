#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "music/io/catalog.h"
#include "music/metric.h"

namespace music {

struct Index {
  Metric metric;
  std::vector<Track> tracks;
  std::vector<int> offsets{0};
  std::vector<float> frames;
};

void BuildIndex(const std::filesystem::path& path, const std::string& method,
                const std::filesystem::path& features, const std::filesystem::path& folder,
                const std::filesystem::path& model);
Index LoadIndex(const std::filesystem::path& path);

}  // namespace music
