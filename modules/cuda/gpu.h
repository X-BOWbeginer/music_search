#pragma once

#include <memory>
#include <vector>

#include "common/metric.h"
#include "common/packed.h"

namespace music_search {

struct Match {
  double score;
  double begin;
  double end;
};

class SearchGpu {
 public:
  explicit SearchGpu(const Metric& metric);
  ~SearchGpu();
  std::vector<PackedFrame> Fuse(const std::vector<float>& views, int frames);
  static void CheckCapacity(int frames);
  void SetGallery(const std::vector<PackedFrame>& features, const std::vector<int>& offsets);
  std::vector<Match> Search(const float* clips, int count);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace music_search
