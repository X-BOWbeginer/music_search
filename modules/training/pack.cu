#include <cstring>
#include <filesystem>
#include <iostream>

#include "common/paths.h"
#include "cuda/quantize.cuh"
#include "io/npz.h"
#include "training/train.h"

namespace music_search {
namespace {
namespace fs = std::filesystem;
const fs::path kRaw = paths::kShsRaw;
const fs::path kPacked = paths::kShsPacked;

__global__ void Accumulate(const uint16_t* frames, int rows, double* sum) {
  int d = blockIdx.x * blockDim.x + threadIdx.x;
  double first = 0, second = 0;
  for (int i = 0; i < rows; ++i) {
    double x = __half2float(__ushort_as_half(frames[i * kDim + d]));
    first += x;
    second += x * x;
  }
  sum[d] += first;
  sum[d + kDim] += second;
}

__global__ void Convert(const uint16_t* input, float* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  output[i] = __half2float(__ushort_as_half(input[i]));
}

Metric FitStatistics(const std::vector<ShsTrack>& tracks) {
  Buffer<uint16_t> raw;
  Buffer<double> sum(std::vector<double>(2 * kDim, 0));
  int64_t count = 0;
  for (const auto& track : tracks) {
    auto arrays = ReadNpz(kRaw / (track.key + ".npz"));
    auto& frames = arrays.half_frames;
    if (frames.empty() || frames.size() % kElements || arrays.integers.at("eligible").empty())
      throw std::runtime_error("Invalid SHS grid for " + track.key);
    raw.Upload(frames.data(), frames.size());
    int rows = frames.size() / kDim;
    Accumulate<<<kDim / kThreads, kThreads>>>(raw.data(), rows, sum.data());
    Check(cudaGetLastError());
    count += rows;
  }
  auto moments = sum.Download(2 * kDim);
  Metric metric;
  for (int d = 0; d < kDim; ++d) {
    double mean = moments[d] / count;
    double sd = std::sqrt(moments[kDim + d] / count - mean * mean);
    if (!std::isfinite(sd) || sd < 1e-6) throw std::runtime_error("Invalid SHS variance");
    metric.mean.push_back(mean);
    metric.stddev.push_back(sd);
  }
  std::cout << "Fitted statistics on " << count << " frames" << std::endl;
  return metric;
}
}  // namespace

void PackTraining(bool discard) {
  if (fs::exists(kPacked / "stats.npz"))
    throw std::runtime_error("Packed SHS cache already exists");
  const auto tracks = ShsCatalog();
  fs::create_directories(kPacked);
  const auto pending = kPacked / "pending.npz";
  // A pending calibration allows the second pass to resume after an interruption.
  if (!fs::exists(pending)) {
    auto metric = FitStatistics(tracks);
    WriteMetric(pending, metric.mean, metric.stddev, {});
  }
  auto stats = ReadNpz(pending);
  if (stats.integers.at("query_frames").at(0) != kFrames ||
      stats.values.at("mean").size() != kDim || stats.values.at("std").size() != kDim)
    throw std::runtime_error("Invalid SHS calibration");
  Buffer<float> mean(stats.values.at("mean")), sd(stats.values.at("std")), standardized;
  Buffer<uint16_t> raw;
  Buffer<PackedFrame> packed;
  size_t completed = 0, frame_count = 0, eligible = 0;
  for (const auto& track : tracks) {
    const auto source = kRaw / (track.key + ".npz");
    const auto output = kPacked / (track.key + ".npz");
    if (fs::exists(source)) {
      auto data = ReadNpz(source);
      const auto& samples = data.half_frames;
      const int rows = samples.size() / kDim;
      if (samples.empty() || samples.size() % kElements)
        throw std::runtime_error("Invalid SHS features");
      raw.Upload(samples.data(), samples.size());
      standardized.Reserve(samples.size());
      Convert<<<samples.size() / kThreads, kThreads>>>(raw.data(), standardized.data());
      Normalize<<<rows, kThreads>>>(standardized.data(), mean.data(), sd.data());
      Check(cudaGetLastError());
      Quantize(standardized.data(), rows, packed);
      auto host = packed.Download(rows);
      const auto& active = data.integers.at("eligible");
      WritePacked(output, host, active);
      auto check = ReadNpz(output);
      if (check.packed.size() != host.size() || check.integers.at("eligible") != active ||
          std::memcmp(host.data(), check.packed.data(), host.size() * sizeof(PackedFrame)))
        throw std::runtime_error("Training cache verification failed for " + track.key);
      if (discard) fs::remove(source);
      frame_count += host.size();
      eligible += active.size();
    } else {
      auto saved = ReadNpz(output);
      if (saved.packed.empty() || saved.packed.size() % kFrames)
        throw std::runtime_error("Incomplete packed features");
      frame_count += saved.packed.size();
      eligible += saved.integers.at("eligible").size();
    }
    if (++completed % 200 == 0) std::cout << completed << " packed recordings" << std::endl;
  }
  fs::rename(pending, kPacked / "stats.npz");
  std::cout << frame_count << " frames, " << eligible << " eligible, "
            << frame_count * sizeof(PackedFrame) << " bytes" << std::endl;
}

}  // namespace music_search
