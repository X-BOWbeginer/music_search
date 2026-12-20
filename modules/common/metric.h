#pragma once

#include <vector>

namespace music_search {

struct Metric {
  std::vector<float> mean;
  std::vector<float> stddev;
  std::vector<float> weights;
};

}  // namespace music_search
