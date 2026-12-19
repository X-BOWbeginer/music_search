#pragma once

#include <memory>
#include <vector>

#include "music/metric.h"

namespace music {

struct Match {
  double score;
  double begin;
  double end;
};

class SearchGpu {
 public:
  explicit SearchGpu(const Metric& metric);
  ~SearchGpu();
  std::vector<float> Fuse(const std::vector<float>& views, int frames);
  void SetGallery(const std::vector<float>& features, const std::vector<int>& offsets);
  std::vector<Match> Search(const float* clips, int count);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace music
