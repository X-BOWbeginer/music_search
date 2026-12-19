#include <rapidcsv.h>

#include <iostream>
#include <map>
#include <stdexcept>
#include <utility>

#include "music/constants.h"
#include "music/io/npz.h"
#include "music/training/train.h"

namespace music {

Works LoadWorks(bool all) {
  const rapidcsv::Document manifest("assets/shs_split.csv");
  std::map<int, std::vector<Recording>> groups;
  int count = 0;
  for (size_t row = 0; row < manifest.GetRowCount(); ++row) {
    auto key = manifest.GetCell<std::string>("key", row);
    auto split = manifest.GetCell<std::string>("split", row);
    if (split == "unused" || (split == "overlap" && !all)) continue;
    if (key.empty() || key.find_first_not_of("0123456789_") != std::string::npos ||
        (split != "train" && split != "validation" && split != "overlap")) {
      throw std::runtime_error("Invalid SHS key or split");
    }
    auto data = ReadNpz("data/shs/l9/" + key + ".npz");
    Recording track{manifest.GetCell<std::string>("artist", row), std::move(data.half_frames), {}};
    for (size_t i = 0; i < data.active.size(); ++i) {
      if (data.active[i]) track.active.push_back(i);
    }
    if (track.active.empty() || track.active.size() != manifest.GetCell<size_t>("active", row) ||
        track.frames.size() != data.active.size() * kElements) {
      throw std::runtime_error("Unexpected SHS feature grid for " + key);
    }
    groups[manifest.GetCell<int>("work", row)].push_back(std::move(track));
    ++count;
  }
  if (groups.size() != (all ? 116 : 50) || count != (all ? 2400 : 1165)) {
    throw std::runtime_error("Incomplete SHS pool");
  }
  Works works;
  for (auto& [id, versions] : groups) {
    if (versions.size() < 2) throw std::runtime_error("Missing positive recording");
    works.push_back(std::move(versions));
  }
  std::cout << "Loaded " << count << " tracks from " << works.size() << " works\n";
  return works;
}

}  // namespace music
