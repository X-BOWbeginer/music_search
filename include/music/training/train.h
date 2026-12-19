#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "music/metric.h"

namespace music {

constexpr int kBatch = 24;

struct Recording {
  std::string artist;
  std::vector<uint16_t> frames;
  std::vector<int> active;
};

using Works = std::vector<std::vector<Recording>>;

struct Example {
  const uint16_t* clip;
  const std::vector<uint16_t>* reference;
};

Works LoadWorks(bool all);
std::vector<Example> SampleEpoch(const Works& works, std::mt19937& rng);
Metric Refit(const Works& works, int epochs, unsigned seed);

}  // namespace music
