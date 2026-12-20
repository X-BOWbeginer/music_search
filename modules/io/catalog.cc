#include "io/catalog.h"

#include <rapidcsv.h>

#include <map>
#include <stdexcept>
#include <utility>

namespace music_search {

std::vector<Track> Catalog(const std::filesystem::path& assets) {
  const rapidcsv::Document manifest((assets / "covers80.csv").string());
  const rapidcsv::Document grid((assets / "queries.csv").string());
  std::map<std::string, Track> tracks;
  for (size_t i = 0; i < manifest.GetRowCount(); ++i) {
    auto id = manifest.GetCell<std::string>("track", i);
    auto name = manifest.GetCell<std::string>("name", i);
    if (id.size() != 4 || id.substr(0, 2).find_first_not_of("0123456789") != std::string::npos ||
        id[2] != '_' || (id[3] != '1' && id[3] != '2') || name.empty() || name[0] == '/' ||
        name.find("..") != std::string::npos || !tracks.emplace(id, Track{id, name, {}}).second) {
      throw std::runtime_error("Invalid track in Covers80 manifest");
    }
  }
  if (tracks.size() != 160) throw std::runtime_error("Incomplete Covers80 manifest");
  for (size_t i = 0; i < grid.GetRowCount(); ++i) {
    auto& track = tracks.at(grid.GetCell<std::string>("track", i));
    const auto start = grid.GetCell<int64_t>("start_sample", i);
    if (grid.GetCell<size_t>("region", i) != track.offsets.size() || start < 0) {
      throw std::runtime_error("Invalid query region for " + track.id);
    }
    track.offsets.push_back(start);
  }
  std::vector<Track> result;
  for (auto& [id, track] : tracks) {
    if (track.offsets.size() != 10) throw std::runtime_error("Incomplete query grid for " + id);
    result.push_back(std::move(track));
  }
  return result;
}

}  // namespace music_search
