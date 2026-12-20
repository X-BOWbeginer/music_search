#include <algorithm>
#include <numeric>
#include <stdexcept>

#include "common/constants.h"
#include "training/train.h"

namespace music_search {

std::vector<Example> SampleEpoch(const Works& works, std::mt19937& rng) {
  if (works.size() < kBatch) throw std::invalid_argument("Insufficient SHS works");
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
    std::stable_sort(order.begin(), order.end(),
                     [&](int i, int j) { return remaining[i].size() > remaining[j].size(); });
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
      examples.push_back(
          {source.frames.data() + size_t(block) * kElements, &versions[other].frames});
    }
  }
}

}  // namespace music_search
