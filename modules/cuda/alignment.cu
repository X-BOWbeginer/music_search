#include "cuda/device.cuh"

namespace music_search {

// One block per query and candidate. Each lane evaluates a possible endpoint.
__global__ void Align(const float* sim, const int* songs, int stride, Match* out) {
  __shared__ double cost[3][kAlignmentThreads];
  __shared__ int start[3][kAlignmentThreads], length[3][kAlignmentThreads];
  int q = blockIdx.x, song = blockIdx.y, t = threadIdx.x;
  const int n = songs[song + 1] - songs[song];
  const float* base = sim + size_t(q) * kFrames * stride + songs[song];
  double best = -1e30;
  int begin = 0, end = 0;

  // The widest path advances two columns per query step.
  constexpr int overlap = 2 * (kFrames - 1);
  static_assert(overlap < kAlignmentThreads);
  for (int left = 0; left < n; left += kAlignmentThreads - overlap) {
    int j = left + t;
    const float* x = base + j;
    double previous = j < n ? fmax(0., 1. - x[0]) : 1e30;
    cost[0][t] = previous;
    start[0][t] = j;
    length[0][t] = 1;
    __syncthreads();
    for (int i = 1; i < kFrames; ++i) {
      int cur = i % 3, prev = (i - 1) % 3, older = (i + 1) % 3;
      double cell = j < n ? fmax(0., 1. - x[i * stride]) : 1e30;
      double value = 1e30;
      int origin = 0, count = 1;
      if (t > 0 && j < n) {
        int row = prev, col = t - 1;
        value = cost[prev][col];
        if (t >= 2) {
          double wide = cost[prev][t - 2] + fmax(0., 1. - x[i * stride - 1]);
          if (wide < value) {
            value = wide;
            col = t - 2;
          }
        }
        if (i >= 2 && cost[older][t - 1] + previous < value) {
          value = cost[older][t - 1] + previous;
          row = older;
          col = t - 1;
        }
        origin = start[row][col];
        count = length[row][col] + ((row == prev && col == t - 1) ? 1 : 2);
      }
      cost[cur][t] = value + cell;
      start[cur][t] = origin;
      length[cur][t] = count;
      previous = cell;
      __syncthreads();
    }
    constexpr int last = (kFrames - 1) % 3;
    if (j < n && (left == 0 || t >= overlap)) {
      double score = 1. - cost[last][t] / length[last][t];
      if (score > best) {
        best = score;
        begin = start[last][t];
        end = j + 1;
      }
    }
    __syncthreads();
    if (left + kAlignmentThreads >= n) break;
  }

  // Break ties by the earliest exclusive endpoint.
  cost[0][t] = best;
  start[0][t] = begin;
  length[0][t] = end;
  for (int step = kAlignmentThreads / 2; step > 0; step /= 2) {
    __syncthreads();
    if (t < step) {
      int k = t + step;
      if (cost[0][k] > cost[0][t] || (cost[0][k] == cost[0][t] && length[0][k] < length[0][t])) {
        cost[0][t] = cost[0][k];
        start[0][t] = start[0][k];
        length[0][t] = length[0][k];
      }
    }
  }
  if (t == 0) {
    out[q * gridDim.y + song] = {cost[0][0], double(start[0][0]), double(length[0][0])};
  }
}

}  // namespace music_search
