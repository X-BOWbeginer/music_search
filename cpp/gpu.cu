#include "gpu.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "constants.h"

extern "C" __global__ void align(const float*, const int*, const int*, int, double*);

namespace music {
namespace {

void Check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void Check(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("cuBLAS error " + std::to_string(static_cast<int>(status)));
  }
}

template <class T>
class Buffer {
 public:
  Buffer() = default;
  explicit Buffer(const std::vector<T>& values) { Upload(values.data(), values.size()); }
  ~Buffer() { cudaFree(ptr_); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;

  T* data() const { return ptr_; }

  void Reserve(size_t count) {
    if (count <= capacity_) return;
    T* next;
    Check(cudaMalloc(&next, count * sizeof(T)));
    cudaFree(ptr_);
    ptr_ = next;
    capacity_ = count;
  }

  void Upload(const T* values, size_t count) {
    if (count == 0) return;
    Reserve(count);
    Check(cudaMemcpy(ptr_, values, count * sizeof(T), cudaMemcpyHostToDevice));
  }

  std::vector<T> Download(size_t count) const {
    std::vector<T> result(count);
    Check(cudaMemcpy(result.data(), ptr_, count * sizeof(T), cudaMemcpyDeviceToHost));
    return result;
  }

 private:
  T* ptr_ = nullptr;
  size_t capacity_ = 0;
};

constexpr int kThreads = 256;

__global__ void Normalize(float* values, const float* mean, const float* stddev,
                          const float* gains) {
  __shared__ float sums[kThreads];
  float* row = values + blockIdx.x * kDim;
  int t = threadIdx.x;
  float sum = 0;
  for (int i = t; i < kDim; i += kThreads) {
    float x = row[i];
    if (mean) x = (x - mean[i]) / stddev[i];
    if (gains) x *= gains[i];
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
  for (int i = t; i < kDim; i += kThreads) row[i] /= length;
}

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
      : mean(metric.mean), stddev(metric.stddev), weights(metric.weights),
        weight_count(metric.weights.size()) {
    const auto finite = [](float x) { return std::isfinite(x); };
    if (!std::all_of(metric.mean.begin(), metric.mean.end(), finite) ||
        !std::all_of(metric.weights.begin(), metric.weights.end(), finite) ||
        metric.mean.size() != kDim || metric.stddev.size() != kDim ||
        (weight_count != 0 && weight_count != kDim && weight_count != kDim * kDim) ||
        !std::all_of(metric.stddev.begin(), metric.stddev.end(),
                     [](float x) { return x > 0 && std::isfinite(x); })) {
      throw std::invalid_argument("Invalid metric");
    }
    Check(cublasCreate(&blas));
    Check(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH));
  }

  ~Impl() { cublasDestroy(blas); }

  // cuBLAS interprets our row-major buffers as transposed column-major matrices.
  void Multiply(cublasOperation_t op, int rows, int cols, const float* left,
                const float* right, float* out) {
    const float one = 1, zero = 0;
    Check(cublasSgemm(blas, op, CUBLAS_OP_N, rows, cols, kDim, &one, left, kDim,
                      right, kDim, &zero, out, rows));
  }

  void Standardize(const float* host, int rows) {
    raw.Upload(host, size_t(rows) * kDim);
    Normalize<<<rows, kThreads>>>(raw.data(), mean.data(), stddev.data(), nullptr);
    Check(cudaGetLastError());
  }

  Buffer<float>& Transform(Buffer<float>& input, int rows) {
    if (!weight_count) return input;
    if (weight_count == kDim) {
      Normalize<<<rows, kThreads>>>(input.data(), nullptr, nullptr, weights.data());
      Check(cudaGetLastError());
      return input;
    }
    transformed.Reserve(size_t(rows) * kDim);
    Multiply(CUBLAS_OP_N, kDim, rows, weights.data(), input.data(), transformed.data());
    Normalize<<<rows, kThreads>>>(transformed.data(), nullptr, nullptr, nullptr);
    Check(cudaGetLastError());
    return transformed;
  }

  cublasHandle_t blas{};
  Buffer<float> mean, stddev, weights, raw, merged, transformed, gallery, similarities;
  Buffer<int> offsets, starts;
  Buffer<Match> matches;
  size_t weight_count;
  int frames = 0;
  int songs = 0;
};

SearchGpu::SearchGpu(const Metric& metric) : impl_(std::make_unique<Impl>(metric)) {}
SearchGpu::~SearchGpu() = default;

std::vector<float> SearchGpu::Fuse(const std::vector<float>& views, int frames) {
  if (frames < kFrames || views.size() % kElements != 0 || views.size() > INT_MAX ||
      views.size() / kElements != (size_t(frames) + kFps - 1) / kFps) {
    throw std::invalid_argument("Invalid reference view grid");
  }
  auto& gpu = *impl_;
  gpu.Standardize(views.data(), views.size() / kDim);
  gpu.merged.Reserve(size_t(frames) * kDim);
  Merge<<<frames, kThreads>>>(gpu.raw.data(), gpu.merged.data(), views.size() / kElements);
  Check(cudaGetLastError());
  Normalize<<<frames, kThreads>>>(gpu.merged.data(), nullptr, nullptr, nullptr);
  Check(cudaGetLastError());
  return gpu.Transform(gpu.merged, frames).Download(size_t(frames) * kDim);
}

void SearchGpu::SetGallery(const std::vector<float>& features, const std::vector<int>& offsets) {
  if (offsets.size() < 2 || offsets.size() > 65536 || offsets.front() != 0 ||
      size_t(offsets.back()) * kDim != features.size()) {
    throw std::invalid_argument("Invalid gallery offsets");
  }
  for (size_t i = 1; i < offsets.size(); ++i) {
    if (offsets[i] - offsets[i - 1] < kFrames) throw std::invalid_argument("Short track");
  }
  auto& gpu = *impl_;
  gpu.gallery.Upload(features.data(), features.size());
  gpu.offsets.Upload(offsets.data(), offsets.size());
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
  auto& query = gpu.Transform(gpu.raw, rows);
  gpu.similarities.Reserve(size_t(rows) * gpu.frames);
  gpu.Multiply(CUBLAS_OP_T, gpu.frames, rows, gpu.gallery.data(), query.data(),
               gpu.similarities.data());
  std::vector<int> starts(count + 1);
  for (int i = 0; i <= count; ++i) starts[i] = i * kFrames;
  gpu.starts.Upload(starts.data(), starts.size());
  gpu.matches.Reserve(size_t(count) * gpu.songs);
  static_assert(sizeof(Match) == 3 * sizeof(double));
  ::align<<<dim3(count, gpu.songs), 512>>>(
      gpu.similarities.data(), gpu.starts.data(), gpu.offsets.data(), gpu.frames,
      reinterpret_cast<double*>(gpu.matches.data()));
  Check(cudaGetLastError());
  return gpu.matches.Download(size_t(count) * gpu.songs);
}

}  // namespace music
