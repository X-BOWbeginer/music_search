#include "cuda/quantize.cuh"

namespace music_search {

std::vector<Match> Dtw::Run(Blas& blas, const float* query, int count, const float* gallery,
                            const std::vector<int>& boundaries) {
  const int frames = boundaries.back();
  const int rows = count * kFrames;
  similarities.Reserve(size_t(rows) * frames);
  blas.Multiply(CUBLAS_OP_T, frames, rows, gallery, query, similarities.data());
  return Score(count, boundaries);
}

std::vector<Match> Dtw::Score(int count, const std::vector<int>& boundaries) {
  const int frames = boundaries.back(), songs = boundaries.size() - 1;
  offsets.Upload(boundaries.data(), boundaries.size());
  std::vector<int> positions(count + 1);
  for (int i = 0; i <= count; ++i) positions[i] = i * kFrames;
  starts.Upload(positions.data(), positions.size());
  matches.Reserve(size_t(count) * songs);
  static_assert(sizeof(Match) == 3 * sizeof(double));
  Align<<<dim3(count, songs), kAlignmentThreads>>>(similarities.data(), starts.data(),
                                                   offsets.data(), frames,
                                                   reinterpret_cast<double*>(matches.data()));
  Check(cudaGetLastError());
  return matches.Download(size_t(count) * songs);
}

__global__ void Normalize(float* values, const float* mean, const float* stddev, float* lengths) {
  __shared__ float sums[kThreads];
  float* row = values + blockIdx.x * kDim;
  int t = threadIdx.x;
  float sum = 0;
  for (int i = t; i < kDim; i += kThreads) {
    float x = row[i];
    if (mean) x = (x - mean[i]) / stddev[i];
    row[i] = x;
    sum += x * x;
  }
  sums[t] = sum;
  for (int stride = kThreads / 2; stride; stride /= 2) {
    __syncthreads();
    if (t < stride) sums[t] += sums[t + stride];
  }
  __syncthreads();
  float length = fmaxf(sqrtf(sums[0]), 1e-12f);
  if (lengths && t == 0) lengths[blockIdx.x] = length;
  for (int i = t; i < kDim; i += kThreads) row[i] /= length;
}

namespace {

// Method C preserves the five one-second offsets and the original addition order.
__global__ void Merge(const float* views, float* sequence, int windows) {
  int frame = blockIdx.x;
  for (int i = threadIdx.x; i < kDim; i += kThreads) {
    float sum = 0;
    for (int shift = 0; shift < kSeconds; ++shift) {
      int relative = frame - shift * kFps;
      if (relative < 0) break;
      int window = shift + (relative / kFrames) * kSeconds;
      if (window < windows) {
        sum += views[(window * kFrames + relative % kFrames) * kDim + i];
      }
    }
    sequence[frame * kDim + i] = sum;
  }
}

}  // namespace

struct SearchGpu::Impl {
  explicit Impl(const Metric& metric)
      : mean(metric.mean),
        stddev(metric.stddev),
        weights(metric.weights),
        weight_count(metric.weights.size()) {
    const auto finite = [](float x) { return std::isfinite(x); };
    if (!std::all_of(metric.mean.begin(), metric.mean.end(), finite) ||
        !std::all_of(metric.weights.begin(), metric.weights.end(), finite) ||
        metric.mean.size() != kDim || metric.stddev.size() != kDim ||
        (weight_count != 0 && weight_count != kDim * kDim) ||
        !std::all_of(metric.stddev.begin(), metric.stddev.end(),
                     [](float x) { return x > 0 && std::isfinite(x); })) {
      throw std::invalid_argument("Invalid metric");
    }
  }

  void Standardize(const float* host, int rows) {
    raw.Upload(host, size_t(rows) * kDim);
    Normalize<<<rows, kThreads>>>(raw.data(), mean.data(), stddev.data());
    Check(cudaGetLastError());
  }

  Buffer<float>& Transform(Buffer<float>& input, int rows) {
    if (!weight_count) return input;
    transformed.Reserve(size_t(rows) * kDim);
    blas.Multiply(CUBLAS_OP_N, kDim, rows, weights.data(), input.data(), transformed.data());
    Normalize<<<rows, kThreads>>>(transformed.data(), nullptr, nullptr);
    Check(cudaGetLastError());
    return transformed;
  }

  Blas blas;
  Dtw dtw;
  Buffer<float> mean, stddev, weights, raw, merged, transformed;
  Buffer<PackedFrame> packed, gallery;
  Buffer<__half> tile, query;
  std::vector<int> offsets;
  size_t weight_count;
  int frames = 0;
  int songs = 0;
};

SearchGpu::SearchGpu(const Metric& metric) : impl_(std::make_unique<Impl>(metric)) {}
SearchGpu::~SearchGpu() = default;

std::vector<PackedFrame> SearchGpu::Fuse(const std::vector<float>& views, int frames) {
  if (frames < kFrames || views.size() % kElements != 0 || views.size() > INT_MAX ||
      views.size() / kElements != (size_t(frames) + kFps - 1) / kFps) {
    throw std::invalid_argument("Invalid reference view grid");
  }
  auto& gpu = *impl_;
  gpu.Standardize(views.data(), views.size() / kDim);
  gpu.merged.Reserve(size_t(frames) * kDim);
  Merge<<<frames, kThreads>>>(gpu.raw.data(), gpu.merged.data(), views.size() / kElements);
  Check(cudaGetLastError());
  Normalize<<<frames, kThreads>>>(gpu.merged.data(), nullptr, nullptr);
  Check(cudaGetLastError());
  Quantize(gpu.Transform(gpu.merged, frames).data(), frames, gpu.packed);
  return gpu.packed.Download(frames);
}

void SearchGpu::CheckCapacity(int frames) {
  size_t free, total;
  Check(cudaMemGetInfo(&free, &total));
  // Allow for the next gallery, one DTW query and runtime workspace.
  constexpr size_t margin = 128 * 1024 * 1024;
  if (size_t(frames) * (sizeof(PackedFrame) + kFrames * sizeof(float)) + margin > free)
    throw std::length_error("Not enough free GPU memory to refresh the library.");
}

void SearchGpu::SetGallery(const std::vector<PackedFrame>& features,
                           const std::vector<int>& offsets) {
  if (offsets.size() < 2 || offsets.size() > 65536 || offsets.front() != 0 ||
      size_t(offsets.back()) != features.size()) {
    throw std::invalid_argument("Invalid gallery offsets");
  }
  for (size_t i = 1; i < offsets.size(); ++i) {
    if (offsets[i] - offsets[i - 1] < kFrames) throw std::invalid_argument("Short track");
  }
  auto& gpu = *impl_;
  gpu.gallery.Upload(features.data(), features.size());
  gpu.offsets = offsets;
  gpu.frames = offsets.back();
  gpu.songs = offsets.size() - 1;
}

std::vector<Match> SearchGpu::Search(const float* clips, int count) {
  auto& gpu = *impl_;
  if (!clips || count < 1 || !gpu.songs || int64_t(count) * kFrames * gpu.frames > INT_MAX) {
    throw std::invalid_argument("Invalid query batch or gallery size");
  }
  const int rows = count * kFrames;
  gpu.Standardize(clips, rows);
  Quantize(gpu.Transform(gpu.raw, rows).data(), rows, gpu.packed);
  gpu.query.Reserve(size_t(rows) * kDim);
  Unpack<<<rows, kThreads>>>(gpu.packed.data(), gpu.query.data());
  Check(cudaGetLastError());
  // The whole index stays resident. Reuse a 32 MiB scratch buffer for FP16 operands.
  constexpr int kTile = 16384;
  gpu.tile.Reserve(size_t(std::min(gpu.frames, kTile)) * kDim);
  gpu.dtw.similarities.Reserve(size_t(gpu.frames) * rows);
  for (int first = 0; first < gpu.frames; first += kTile) {
    int n = std::min(kTile, gpu.frames - first);
    Unpack<<<n, kThreads>>>(gpu.gallery.data() + first, gpu.tile.data());
    Check(cudaGetLastError());
    gpu.blas.Similarities(gpu.tile.data(), gpu.query.data(), gpu.dtw.similarities.data() + first, n,
                          rows, gpu.frames);
  }
  return gpu.dtw.Score(count, gpu.offsets);
}

}  // namespace music_search
