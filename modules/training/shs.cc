#include <rapidcsv.h>
#include <spdlog/spdlog.h>

#include <filesystem>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

#include "common/paths.h"
#include "io/npz.h"
#include "training/train.h"

namespace music_search {

std::vector<ShsTrack> ShsCatalog() {
  const rapidcsv::Document manifest("assets/shs_split.csv");
  std::vector<ShsTrack> tracks;
  std::set<std::string> keys, videos;
  std::map<int, int> works;
  for (size_t row = 0; row < manifest.GetRowCount(); ++row) {
    auto split = manifest.GetCell<std::string>("split", row);
    if (split == "unused") continue;
    auto key = manifest.GetCell<std::string>("key", row);
    auto video = manifest.GetCell<std::string>("video", row);
    if (key.empty() || key.find_first_not_of("0123456789_") != std::string::npos ||
        !keys.insert(key).second || !videos.insert(video).second ||
        (split != "train" && split != "validation" && split != "overlap")) {
      throw std::runtime_error("Invalid SHS input " + key);
    }
    int id = manifest.GetCell<int>("work", row);
    ++works[id];
    tracks.push_back({key, id, manifest.GetCell<std::string>("artist", row)});
  }
  if (works.size() != 116 || tracks.size() != 2400) throw std::runtime_error("Incomplete SHS pool");
  for (const auto& [work, count] : works) {
    if (count < 2) throw std::runtime_error("Missing SHS positive recording");
  }
  return tracks;
}

TrainingData LoadWorks() {
  auto stats = ReadNpz(std::filesystem::path(paths::kShsPacked) / "stats.npz");
  TrainingData data;
  data.metric.mean = std::move(stats.values.at("mean"));
  data.metric.stddev = std::move(stats.values.at("std"));
  if (stats.integers.at("query_frames").at(0) != kFrames || data.metric.mean.size() != kDim ||
      data.metric.stddev.size() != kDim)
    throw std::runtime_error("Incompatible calibration");
  std::map<int, std::vector<Recording>> groups;
  size_t frames = 0, active = 0;
  for (const auto& track : ShsCatalog()) {
    auto arrays = ReadNpz(std::filesystem::path(paths::kShsPacked) / (track.key + ".npz"));
    Recording example{track.artist, std::move(arrays.packed), {}};
    for (auto i : arrays.integers.at("eligible")) {
      if (i < 0 || size_t(i) >= example.frames.size() / kFrames ||
          (!example.active.empty() && i <= example.active.back()))
        throw std::runtime_error("Invalid query offset for " + track.key);
      example.active.push_back(i);
    }
    if (example.active.empty() || example.frames.size() % kFrames)
      throw std::runtime_error("Invalid packed SHS grid for " + track.key);
    frames += example.frames.size();
    active += example.active.size();
    groups[track.work].push_back(std::move(example));
  }
  for (auto& [id, versions] : groups) data.works.push_back(std::move(versions));
  spdlog::info("{} works, {} frames, {} eligible queries, {} packed bytes", data.works.size(),
               frames, active, frames * sizeof(PackedFrame));
  return data;
}

}  // namespace music_search
