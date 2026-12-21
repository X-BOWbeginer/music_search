#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "common/constants.h"
#include "cuda/gpu.h"

namespace music_search {

constexpr int kAlignmentThreads = 512;
__global__ void Align(const float* sim, const int* queries, const int* songs, int stride,
                      double* out);

inline void Check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

inline void Check(cublasStatus_t status) {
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
                          float* lengths = nullptr);

class Blas {
 public:
  Blas() {
    Check(cublasCreate(&handle_));
    Check(cublasSetMathMode(handle_, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
  }
  ~Blas() { cublasDestroy(handle_); }
  Blas(const Blas&) = delete;
  Blas& operator=(const Blas&) = delete;

  // cuBLAS sees each row-major input as a transposed column-major matrix.
  void Multiply(cublasOperation_t op, int rows, int cols, const float* left, const float* right,
                float* out, int inner = kDim, cublasOperation_t right_op = CUBLAS_OP_N) {
    const float one = 1, zero = 0;
    Check(cublasGemmEx(handle_, op, right_op, rows, cols, inner, &one, left, CUDA_R_32F, kDim,
                       right, CUDA_R_32F, kDim, &zero, out, CUDA_R_32F, rows,
                       CUBLAS_COMPUTE_32F_FAST_16F, CUBLAS_GEMM_DEFAULT));
  }

  void Similarities(const __half* gallery, const __half* query, float* output, int rows,
                    int queries, int stride) {
    const float one = 1, zero = 0;
    Check(cublasGemmEx(handle_, CUBLAS_OP_T, CUBLAS_OP_N, rows, queries, kDim, &one, gallery,
                       CUDA_R_16F, kDim, query, CUDA_R_16F, kDim, &zero, output, CUDA_R_32F, stride,
                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  }

 private:
  cublasHandle_t handle_{};
};

struct Dtw {
  Buffer<float> similarities;
  Buffer<int> starts, offsets;
  Buffer<Match> matches;
  std::vector<Match> Score(int count, const std::vector<int>& boundaries);
  std::vector<Match> Run(Blas& blas, const float* query, int count, const float* gallery,
                         const std::vector<int>& boundaries);
};

}  // namespace music_search
