#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace music_search {

struct Track {
  std::string id;
  std::string name;
  std::vector<int64_t> offsets;
  std::string title{};
  std::string artist{};
  std::string root{};
  bool covers80 = false;
  double duration = 0;
};

std::vector<Track> Catalog(const std::filesystem::path& assets = "assets");

}  // namespace music_search
