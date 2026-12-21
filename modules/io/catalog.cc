#include "io/catalog.h"

#include <rapidcsv.h>

#include <map>
#include <stdexcept>
#include <utility>

#include "common/paths.h"

namespace music_search {

std::vector<Track> Catalog(const std::filesystem::path& assets) {
  const rapidcsv::Document manifest((assets / "covers80.csv").string());
  std::map<std::string, std::string> names;
  for (size_t i = 0; i < manifest.GetRowCount(); ++i) {
    auto id = manifest.GetCell<std::string>("track", i);
    auto name = manifest.GetCell<std::string>("name", i);
    if (id.size() != 4 || id.substr(0, 2).find_first_not_of("0123456789") != std::string::npos ||
        id[2] != '_' || (id[3] != '1' && id[3] != '2') || name.empty() || name[0] == '/' ||
        name.find("..") != std::string::npos || !names.emplace(id, name).second) {
      throw std::runtime_error("Invalid track in Covers80 manifest");
    }
  }
  if (names.size() != 160) throw std::runtime_error("Incomplete Covers80 manifest");
  std::vector<Track> tracks;
  for (const auto& [id, name] : names) {
    Track track{id, name};
    track.root = paths::kAudio;
    track.covers80 = true;
    tracks.push_back(std::move(track));
  }
  return tracks;
}

QueryOffsets Covers80Queries(const std::filesystem::path& assets) {
  const rapidcsv::Document grid((assets / "queries.csv").string());
  QueryOffsets offsets;
  for (size_t i = 0; i < grid.GetRowCount(); ++i) {
    const auto id = grid.GetCell<std::string>("track", i);
    auto& starts = offsets[id];
    const auto start = grid.GetCell<int64_t>("start_sample", i);
    if (grid.GetCell<size_t>("region", i) != starts.size() || start < 0)
      throw std::runtime_error("Invalid query region for " + id);
    starts.push_back(start);
  }
  if (offsets.size() != 160) throw std::runtime_error("Incomplete query grid");
  for (const auto& [id, starts] : offsets) {
    if (starts.size() != 10) throw std::runtime_error("Incomplete query grid for " + id);
  }
  return offsets;
}

}  // namespace music_search
