#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace music {

struct Track {
  std::string id;
  std::string name;
  std::vector<int64_t> offsets;
};

std::vector<Track> Catalog(const std::filesystem::path& assets = "assets");

}  // namespace music
