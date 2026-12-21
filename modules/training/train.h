#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "common/metric.h"
#include "common/packed.h"

namespace music_search {

constexpr int kBatch = 24;

struct Recording {
  std::string artist;
  std::vector<PackedFrame> frames;
  std::vector<int> active;
};

using Works = std::vector<std::vector<Recording>>;

struct Example {
  const PackedFrame* clip;
  const std::vector<PackedFrame>* reference;
};

struct TrainingData {
  Metric metric;
  Works works;
};

struct ShsTrack {
  std::string key;
  int work;
  std::string artist;
};

std::vector<ShsTrack> ShsCatalog();
void PackTraining(bool discard);
TrainingData LoadWorks();
std::vector<Example> SampleEpoch(const Works& works, std::mt19937& rng);
Metric Refit(TrainingData data, int epochs, unsigned seed);

}  // namespace music_search
