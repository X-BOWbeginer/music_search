#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace music_search {

struct Track {
  std::string id;
  std::string name;
  std::string title{};
  std::string artist{};
  std::string root{};
  bool covers80 = false;
  double duration = 0;
};

using QueryOffsets = std::map<std::string, std::vector<int64_t>>;
QueryOffsets Covers80Queries(const std::filesystem::path& assets = "assets");
std::vector<Track> Catalog(const std::filesystem::path& assets = "assets");

}  // namespace music_search
