#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "audio.h"
#include "catalog.h"
#include "gpu.h"

namespace music {
namespace {

void Check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

template <class F>
void ExpectError(F run) {
  try {
    run();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("Invalid input was accepted");
}

Metric Identity() {
  return {std::vector<float>(kDim, 0), std::vector<float>(kDim, 1), {}};
}

void TestAudio() {
  std::vector<float> clip(16000 * kSeconds, 0.2f);
  auto result = Resample(clip.data(), clip.size(), 16000);
  Check(result.size() == kRate * kSeconds, "Incorrect resampled length");
  Check(std::abs(result[kRate] - 0.2f) < 1e-5, "Incorrect resampled amplitude");
}

void TestCache() {
  const std::filesystem::path path = "test-features.npz";
  std::vector<float> views(5 * kElements, 0.25f), clips(kElements, -0.5f);
  std::vector<int64_t> offsets{250};
  WriteFeatures(path, views, kFrames, clips, offsets);
  const auto cached = ReadNpz(path);
  const auto partial = ReadNpz(path, false);
  std::filesystem::remove(path);
  Check(cached.values.at("views") == views && partial.values.count("views") == 0,
        "Unexpected reference features");
  Check(cached.integers.at("frames").at(0) == kFrames &&
            partial.integers.at("offsets") == offsets && partial.values.at("queries") == clips,
        "Unexpected query features");
}

void TestFusion() {
  auto metric = Identity();
  metric.mean[0] = 1;
  metric.stddev[0] = 2;
  std::vector<float> views(6 * kElements);
  for (int w = 0; w < 6; ++w) {
    for (int i = 0; i < kFrames; ++i) {
      float* frame = views.data() + w * kElements + i * kDim;
      frame[0] = 1;
      frame[w] += w + 1;
    }
  }
  SearchGpu gpu(metric);
  const auto fused = gpu.Fuse(views, 29);
  for (int t = 0; t < 29; ++t) {
    int last = t / kFps, first = std::max(0, last - 4);
    for (int w = 0; w < 6; ++w) {
      double expected = w < first || w > last ? 0 : 1.0 / std::sqrt(1 + last - first);
      Check(std::abs(fused[t * kDim + w] - expected) < 1e-6, "Incorrect overlap or tail");
    }
  }
  ExpectError([&] { gpu.Fuse(views, 25); });
  metric.stddev[0] = 0;
  ExpectError([&] { SearchGpu invalid(metric); });
}

void TestWeights() {
  auto metric = Identity();
  metric.mean[0] = 1;
  metric.stddev[0] = 2;
  metric.weights.resize(kDim, 1);
  metric.weights[0] = 2;
  std::vector<float> views(5 * kElements);
  for (int i = 0; i < 5 * kFrames; ++i) {
    views[i * kDim] = 5;
    views[i * kDim + 1] = 3;
  }
  auto diagonal = SearchGpu(metric).Fuse(views, kFrames);
  Check(std::abs(diagonal[0] - 0.8f) < 1e-6 && std::abs(diagonal[1] - 0.6f) < 1e-6,
        "Incorrect diagonal weights");
  metric.weights.assign(kDim * kDim, 0);
  metric.weights[1] = 2;
  metric.weights[kDim] = 1;
  auto dense = SearchGpu(metric).Fuse(views, kFrames);
  Check(std::abs(dense[0] - 0.6f) < 1e-6 && std::abs(dense[1] - 0.8f) < 1e-6,
        "Incorrect dense orientation");
}

void TestAlignment() {
  SearchGpu gpu(Identity());
  std::vector<float> queries(2 * kElements), bank(620 * kDim);
  for (int i = 0; i < kFrames; ++i) {
    queries[i * kDim + i] = 1;
    queries[kElements + i * kDim + 100 + i] = 1;
    // The first match straddles the CUDA tile boundary.
    bank[(502 + i) * kDim + i] = 1;
    for (int start : {550, 580}) bank[(start + i) * kDim + 100 + i] = 1;
  }
  ExpectError([&] { gpu.Search(queries.data(), 1); });
  ExpectError([&] { gpu.SetGallery(bank, {0, 619}); });
  gpu.SetGallery(bank, {0, 550, 620});
  auto matches = gpu.Search(queries.data(), 2);
  Check(matches.size() == 4 && matches[0].score == 1 && matches[0].begin == 502 &&
            matches[0].end == 527 && matches[1].score == 0 && matches[2].score == 0,
        "Incorrect batched DTW match");
  Check(matches[3].score == 1 && matches[3].begin == 0 && matches[3].end == 25,
        "DTW did not return the earliest equal match");
}

}  // namespace
}  // namespace music

int main() try {
  music::TestAudio();
  music::TestCache();
  music::TestFusion();
  music::TestWeights();
  music::TestAlignment();
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
