#pragma once

#include <vector>

namespace music {

struct Metric {
  std::vector<float> mean;
  std::vector<float> stddev;
  std::vector<float> weights;
};

}  // namespace music
