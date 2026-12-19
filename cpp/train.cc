#include "train.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>

#include "catalog.h"
#include "constants.h"

namespace music {
namespace {

std::vector<std::string> ParseRow(const std::string& row) {
  std::vector<std::string> fields(1);
  bool quoted = false;
  for (size_t i = 0; i < row.size(); ++i) {
    if (row[i] == '"') {
      if (quoted && i + 1 < row.size() && row[i + 1] == '"') {
        fields.back() += '"';
        ++i;
      } else {
        quoted = !quoted;
      }
    } else if (!quoted && row[i] == ',') {
      fields.emplace_back();
    } else {
      fields.back() += row[i];
    }
  }
  if (quoted || fields.size() != 7) throw std::runtime_error("Invalid SHS manifest");
  return fields;
}

Works LoadWorks(bool all) {
  std::ifstream manifest("results/shs_split.csv");
  std::string line;
  if (!std::getline(manifest, line)) throw std::runtime_error("Missing SHS split");
  std::map<int, std::vector<Recording>> groups;
  int count = 0;
  while (std::getline(manifest, line)) {
    auto f = ParseRow(line);
    if (f[5] == "unused" || (f[5] == "overlap" && !all)) continue;
    if (f[0].find_first_not_of("0123456789_") != std::string::npos ||
        (f[5] != "train" && f[5] != "validation" && f[5] != "overlap")) {
      throw std::runtime_error("Invalid SHS key or split");
    }
    auto data = ReadNpz("data/shs/l9/" + f[0] + ".npz");
    Recording track{f[4], std::move(data.half_frames), {}};
    for (size_t i = 0; i < data.active.size(); ++i) {
      if (data.active[i]) track.active.push_back(i);
    }
    if (track.active.empty() || track.active.size() != std::stoul(f[6]) ||
        track.frames.size() != data.active.size() * kElements) {
      throw std::runtime_error("Unexpected SHS feature grid for " + f[0]);
    }
    groups[std::stoi(f[1])].push_back(std::move(track));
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

}  // namespace

std::vector<Example> SampleEpoch(const Works& works, std::mt19937& rng) {
  auto pick = [&](size_t count) { return std::uniform_int_distribution<int>(0, count - 1)(rng); };
  std::vector<std::vector<int>> remaining(works.size());
  std::vector<int> order(works.size());
  std::iota(order.begin(), order.end(), 0);
  for (size_t i = 0; i < works.size(); ++i) {
    remaining[i].resize(works[i].size());
    std::iota(remaining[i].begin(), remaining[i].end(), 0);
    std::shuffle(remaining[i].begin(), remaining[i].end(), rng);
  }
  std::vector<Example> examples;
  while (true) {
    // Balance work coverage and break equal queue lengths at random.
    std::shuffle(order.begin(), order.end(), rng);
    std::stable_sort(order.begin(), order.end(), [&](int i, int j) {
      return remaining[i].size() > remaining[j].size();
    });
    if (remaining[order.front()].empty()) return examples;
    for (int j = 0; j < kBatch; ++j) {
      int id = order[j];
      const auto& versions = works[id];
      auto& queue = remaining[id];
      int i = queue.empty() ? pick(versions.size()) : queue.back();
      if (!queue.empty()) queue.pop_back();
      const auto& source = versions[i];
      std::vector<int> candidates;
      for (size_t k = 0; k < versions.size(); ++k) {
        if (versions[k].artist != source.artist) candidates.push_back(k);
      }
      int other = candidates.empty() ? (i + 1 + pick(versions.size() - 1)) % versions.size()
                                     : candidates[pick(candidates.size())];
      int block = source.active[pick(source.active.size())];
      examples.push_back({source.frames.data() + size_t(block) * kElements,
                          &versions[other].frames});
    }
  }
}

}  // namespace music

int main(int argc, char** argv) try {
  namespace fs = std::filesystem;
  std::string pool = argc > 1 ? argv[1] : "filtered";
  if (argc > 5 || (pool != "filtered" && pool != "all")) {
    std::cout << "music-train [filtered|all] [new-file.npz] [epochs=7] [seed=42]\n";
    return pool == "--help" ? 0 : 1;
  }
  fs::path output = argc > 2 ? argv[2] : "data/native/refit_" + pool + ".npz";
  int epochs = argc > 3 ? std::stoi(argv[3]) : 7;
  unsigned seed = argc > 4 ? std::stoul(argv[4]) : 42;
  if (epochs < 1 || output.extension() != ".npz" || fs::exists(output)) {
    throw std::invalid_argument("Choose positive epochs and a new .npz output path");
  }
  if (output.has_parent_path()) fs::create_directories(output.parent_path());
  auto metric = music::Refit(music::LoadWorks(pool == "all"), epochs, seed);
  music::WriteMetric(output, metric.mean, metric.stddev, metric.weights);
  std::cout << "Saved " << output << '\n';
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
