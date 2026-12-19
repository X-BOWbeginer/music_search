#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace music {

struct Track {
  std::string id;
  std::string name;
  std::vector<int64_t> offsets;
};

std::vector<Track> Catalog();

struct Arrays {
  std::map<std::string, std::vector<float>> values;
  std::map<std::string, std::vector<int64_t>> integers;
};

Arrays ReadNpz(const std::filesystem::path& path, bool load_views = true);
void WriteFeatures(const std::filesystem::path& path, const std::vector<float>& views,
                   int64_t frames, const std::vector<float>& queries,
                   const std::vector<int64_t>& offsets);

}  // namespace music
