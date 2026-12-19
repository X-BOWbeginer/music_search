// One block per pair. A three-row workspace accommodates full recordings.
extern "C" __global__ void score(const float* sim, const int* a, const int* b,
                                 int stride, int width, double* costs,
                                 int* lengths, double* output) {
  int pair = blockIdx.x * gridDim.y + blockIdx.y;
  int x = a[blockIdx.x], y = b[blockIdx.y];
  int m = a[blockIdx.x + 1] - x, n = b[blockIdx.y + 1] - y;
  int row = stride, col = 1;
  if (m > n) {
    int tmp = m;
    m = n;
    n = tmp;
    row = 1;
    col = stride;
  }
  sim += x * stride + y;
  costs += pair * 3 * width;
  lengths += pair * 3 * width;
  int t = threadIdx.x;
  for (int j = t; j < n; j += blockDim.x) {
    costs[j] = fmax(0., 1. - sim[j * col]);
    lengths[j] = 1;
  }
  __syncthreads();
  for (int i = 1; i < m; ++i) {
    int cur = (i % 3) * width, prev = ((i - 1) % 3) * width;
    int older = ((i + 1) % 3) * width;
    for (int j = t; j < n; j += blockDim.x) {
      if (j == 0) {
        costs[cur] = 1e30;
        lengths[cur] = 1;
        continue;
      }
      int index = i * row + j * col;
      double best = costs[prev + j - 1];
      int count = lengths[prev + j - 1] + 1;
      if (j > 1) {
        double wide = costs[prev + j - 2] + fmax(0., 1. - sim[index - col]);
        if (wide < best) {
          best = wide;
          count = lengths[prev + j - 2] + 2;
        }
      }
      if (i > 1) {
        double tall = costs[older + j - 1] + fmax(0., 1. - sim[index - row]);
        if (tall < best) {
          best = tall;
          count = lengths[older + j - 1] + 2;
        }
      }
      costs[cur + j] = best + fmax(0., 1. - sim[index]);
      lengths[cur + j] = count;
    }
    __syncthreads();
  }
  __shared__ double best[256];
  double value = -1e20;
  for (int j = t; j < n; j += blockDim.x) {
    int pos = ((m - 1) % 3) * width + j;
    value = fmax(value, 1. - costs[pos] / lengths[pos]);
  }
  best[t] = value;
  for (int step = 128; step; step >>= 1) {
    __syncthreads();
    if (t < step) best[t] = fmax(best[t], best[t + step]);
  }
  if (!t) output[pair] = best[0];
}
