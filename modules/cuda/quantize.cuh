#pragma once

#include <cuda_fp16.h>

#include "common/packed.h"
#include "cuda/device.cuh"

namespace music_search {

// Each warp quantizes one group of 64. Its 32 lanes write disjoint bytes.
static __global__ void Pack(const float* input, PackedFrame* dest) {
  const int pair = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = threadIdx.x % 32;
  auto& row = dest[pair / (kDim / 2)];
  const int offset = pair % (kDim / 2);
  float a = input[2 * pair], b = input[2 * pair + 1];
  float peak = fmaxf(fabsf(a), fabsf(b));
  for (int i = 16; i > 0; i >>= 1) {
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, i));
  }
  const __half scale = __float2half_rn(peak / 7.f);
  if (lane == 0) row.scales[offset / 32] = __half_as_ushort(scale);
  const float step = __half2float(scale);
  const int x = step ? max(-7, min(7, __float2int_rn(a / step))) : 0;
  const int y = step ? max(-7, min(7, __float2int_rn(b / step))) : 0;
  row.codes[offset] = (x + 7) | ((y + 7) << 4);
}

inline void Quantize(const float* input, int rows, Buffer<PackedFrame>& packed) {
  static_assert(kDim == 4 * kThreads && kGroup == 64);
  packed.Reserve(rows);
  Pack<<<2 * rows, kThreads>>>(input, packed.data());
  Check(cudaGetLastError());
}

// Unit length must be restored after rounding before taking a cosine similarity.
template <typename T>
__global__ void Unpack(const PackedFrame* input, T* output) {
  __shared__ float sums[kThreads];
  const auto& frame = input[blockIdx.x];
  const int t = threadIdx.x;
  float values[4];
  float sum = 0;
  for (int i = 0; i < 2; ++i) {
    const int pair = t + i * kThreads;
    const int code = frame.codes[pair];
    const float scale = __half2float(__ushort_as_half(frame.scales[pair / 32]));
    values[2 * i] = ((code & 15) - 7) * scale;
    values[2 * i + 1] = ((code >> 4) - 7) * scale;
    sum += values[2 * i] * values[2 * i] + values[2 * i + 1] * values[2 * i + 1];
  }
  sums[t] = sum;
  for (int stride = kThreads / 2; stride; stride >>= 1) {
    __syncthreads();
    if (t < stride) sums[t] += sums[t + stride];
  }
  __syncthreads();
  const float norm = fmaxf(sqrtf(sums[0]), 1e-12f);
  for (int i = 0; i < 2; ++i) {
    const size_t start = size_t(blockIdx.x) * kDim + 2 * (t + i * kThreads);
    output[start] = values[2 * i] / norm;
    output[start + 1] = values[2 * i + 1] / norm;
  }
}

}  // namespace music_search
