#pragma once

#include <memory>
#include <vector>

namespace music {

struct Metric {
  std::vector<float> mean;
  std::vector<float> stddev;
  std::vector<float> weights;
};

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
