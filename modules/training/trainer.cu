#include <cuda_fp16.h>

#include <array>
#include <iostream>
#include <numeric>

#include "cuda/device.cuh"
#include "training/train.h"

namespace music_search {
namespace {

constexpr int kParameters = kDim * kDim;
constexpr int kCandidates = 6;  // One positive and five hard negatives.
constexpr int kWidth = 2 * kFrames - 1;
constexpr int kAnchors = kBatch * kFrames;
constexpr double kTemperature = 0.05;

__global__ void Accumulate(const uint16_t* frames, int rows, double* sum) {
  int d = blockIdx.x * blockDim.x + threadIdx.x;
  double first = 0, second = 0;
  for (int i = 0; i < rows; ++i) {
    float x = __half2float(__ushort_as_half(frames[i * kDim + d]));
    first += x;
    second += x * x;
  }
  sum[d] += first;
  sum[d + kDim] += second;
}

Metric Initialize(const Works& works) {
  Buffer<uint16_t> raw;
  Buffer<double> sum(std::vector<double>(2 * kDim, 0));
  int64_t count = 0;
  for (const auto& work : works) {
    for (const auto& track : work) {
      raw.Upload(track.frames.data(), track.frames.size());
      int rows = track.frames.size() / kDim;
      Accumulate<<<kDim / kThreads, kThreads>>>(raw.data(), rows, sum.data());
      Check(cudaGetLastError());
      count += rows;
    }
  }
  auto moments = sum.Download(2 * kDim);
  Metric result;
  result.weights.resize(kParameters);
  for (int d = 0; d < kDim; ++d) {
    double mean = moments[d] / count;
    double deviation = std::sqrt(moments[d + kDim] / count - mean * mean);
    if (!std::isfinite(deviation) || deviation < 1e-6) throw std::runtime_error("Bad variance");
    result.mean.push_back(mean);
    result.stddev.push_back(deviation);
    result.weights[d * kDim + d] = 1;
  }
  return result;
}

__global__ void Convert(const uint16_t* input, float* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  output[i] = __half2float(__ushort_as_half(input[i]));
}

struct Cell {
  int query;
  int reference;
  float similarity;
  float derivative;
};

// Recover only the winning path. Its last 49 reference frames contain all legal starts.
void Trace(const float* similarities, int stride, int query, int offset, const Match& match,
           double derivative, std::vector<Cell>& cells) {
  int end = static_cast<int>(match.end), width = std::min(kWidth, end);
  int first = offset + end - width;
  auto value = [&](int i, int j) {
    return similarities[(query * kFrames + i) * stride + first + j];
  };
  auto cost = [&](int i, int j) { return std::max(0.0, 1.0 - value(i, j)); };
  double dp[kFrames][kWidth];
  int step[kFrames][kWidth];
  for (int j = 0; j < width; ++j) dp[0][j] = cost(0, j);
  for (int i = 1; i < kFrames; ++i) {
    dp[i][0] = 1e30;
    for (int j = 1; j < width; ++j) {
      double best = dp[i - 1][j - 1];
      step[i][j] = 0;
      if (j >= 2 && dp[i - 1][j - 2] + cost(i, j - 1) < best) {
        best = dp[i - 1][j - 2] + cost(i, j - 1);
        step[i][j] = 1;
      }
      if (i >= 2 && dp[i - 2][j - 1] + cost(i - 1, j) < best) {
        best = dp[i - 2][j - 1] + cost(i - 1, j);
        step[i][j] = 2;
      }
      dp[i][j] = best + cost(i, j);
    }
  }
  size_t start = cells.size();
  int i = kFrames - 1, j = width - 1;
  auto append = [&] {
    cells.push_back({query * kFrames + i, kAnchors + first + j, value(i, j), 0});
  };
  while (true) {
    append();
    if (!i) break;
    int extra = step[i][j];
    if (extra == 1) --j;
    if (extra == 2) --i;
    if (extra) append();
    --i;
    --j;
  }
  auto length = cells.size() - start;
  double replay = 1 - dp[kFrames - 1][width - 1] / length;
  if (first + j != offset + match.begin || std::abs(replay - match.score) > 1e-8) {
    throw std::runtime_error("Training path disagrees with CUDA search");
  }
  for (size_t k = start; k < cells.size(); ++k) {
    if (cells[k].similarity <= 1) cells[k].derivative = derivative / length;
  }
}

double Mine(const std::vector<Match>& matches, const std::vector<int>& offsets,
            const float* similarity, std::vector<Cell>& cells) {
  double loss = 0;
  for (int i = 0; i < kBatch; ++i) {
    const auto* row = matches.data() + i * kBatch;
    std::array<int, kBatch> ids;
    std::iota(ids.begin(), ids.end(), 0);
    std::swap(ids[0], ids[i]);
    std::partial_sort(ids.begin() + 1, ids.begin() + kCandidates, ids.end(),
                      [&](int a, int b) { return row[a].score > row[b].score; });
    double logits[kCandidates], total = 0;
    for (int j = 0; j < kCandidates; ++j) {
      logits[j] = std::exp(row[ids[j]].score / kTemperature);
      total += logits[j];
    }
    loss += std::log(total / logits[0]);
    for (int j = 0; j < kCandidates; ++j) {
      double derivative = (logits[j] / total - (j == 0)) / (kTemperature * kBatch);
      Trace(similarity, offsets.back(), i, offsets[ids[j]], row[ids[j]], derivative, cells);
    }
  }
  if (!std::isfinite(loss)) throw std::runtime_error("Non-finite training loss");
  return loss / kBatch;
}

// For y = normalize(xW), d(y dot z)/d(xW) = (z - (y dot z)y) / |xW|.
__global__ void PathGradients(const Cell* cells, const float* x, const float* y, const float* norms,
                              float* inputs, float* deltas) {
  const auto cell = cells[blockIdx.x / 2];
  const int a = blockIdx.x % 2 ? cell.query : cell.reference;
  const int b = blockIdx.x % 2 ? cell.reference : cell.query;
  const float factor = cell.derivative / norms[a];
  for (int d = threadIdx.x; d < kDim; d += kThreads) {
    int out = blockIdx.x * kDim + d;
    inputs[out] = x[a * kDim + d];
    deltas[out] = factor * (y[b * kDim + d] - cell.similarity * y[a * kDim + d]);
  }
}

__global__ void Adam(float* weights, const float* gradient, float* m, float* v, float correction1,
                     float correction2) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float g = gradient[i];
  m[i] = 0.9f * m[i] + 0.1f * g;
  v[i] = 0.999f * v[i] + 0.001f * g * g;
  weights[i] -= 0.0005f * (m[i] / correction1) / (sqrtf(v[i] / correction2) + 1e-8f);
}

class Trainer {
 public:
  explicit Trainer(const Metric& metric)
      : mean_(metric.mean),
        stddev_(metric.stddev),
        weights_(metric.weights),
        moment_(std::vector<float>(kParameters)),
        variance_(std::vector<float>(kParameters)) {
    gradient_.Reserve(kParameters);
  }

  double Update(const Example* batch) {
    std::vector<int> offsets{0};
    for (int i = 0; i < kBatch; ++i) {
      offsets.push_back(offsets.back() + batch[i].reference->size() / kDim);
    }
    const int rows = kAnchors + offsets.back();
    if (rows > INT_MAX / kDim) throw std::runtime_error("Training batch too large");
    const int elements = rows * kDim;
    host_.resize(elements);
    for (int i = 0; i < kBatch; ++i) {
      std::copy_n(batch[i].clip, kElements, host_.data() + i * kElements);
      const auto& ref = *batch[i].reference;
      std::copy(ref.begin(), ref.end(), host_.data() + (kAnchors + offsets[i]) * kDim);
    }
    raw_.Upload(host_.data(), elements);
    x_.Reserve(elements);
    y_.Reserve(elements);
    norms_.Reserve(rows);
    Convert<<<elements / kThreads, kThreads>>>(raw_.data(), x_.data());
    Normalize<<<rows, kThreads>>>(x_.data(), mean_.data(), stddev_.data(), nullptr);
    Check(cudaGetLastError());
    blas_.Multiply(CUBLAS_OP_N, kDim, rows, weights_.data(), x_.data(), y_.data());
    Normalize<<<rows, kThreads>>>(y_.data(), nullptr, nullptr, nullptr, norms_.data());
    Check(cudaGetLastError());

    auto matches = dtw_.Run(blas_, y_.data(), kBatch, y_.data() + kAnchors * kDim, offsets);
    auto similarities = dtw_.similarities.Download(size_t(kAnchors) * offsets.back());
    std::vector<Cell> cells;
    double loss = Mine(matches, offsets, similarities.data(), cells);
    cells_.Upload(cells.data(), cells.size());
    int pairs = 2 * cells.size();
    inputs_.Reserve(pairs * kDim);
    deltas_.Reserve(pairs * kDim);
    PathGradients<<<pairs, kThreads>>>(cells_.data(), x_.data(), y_.data(), norms_.data(),
                                       inputs_.data(), deltas_.data());
    Check(cudaGetLastError());
    blas_.Multiply(CUBLAS_OP_N, kDim, kDim, deltas_.data(), inputs_.data(), gradient_.data(), pairs,
                   CUBLAS_OP_T);
    ++step_;
    Adam<<<kParameters / kThreads, kThreads>>>(weights_.data(), gradient_.data(), moment_.data(),
                                               variance_.data(), 1 - std::pow(0.9, step_),
                                               1 - std::pow(0.999, step_));
    Check(cudaGetLastError());
    return loss;
  }

  std::vector<float> Weights() const { return weights_.Download(kParameters); }

 private:
  Blas blas_;
  Dtw dtw_;
  int step_ = 0;
  std::vector<uint16_t> host_;
  Buffer<uint16_t> raw_;
  Buffer<Cell> cells_;
  Buffer<float> mean_, stddev_, weights_, moment_, variance_, gradient_;
  Buffer<float> x_, y_, norms_, inputs_, deltas_;
};

}  // namespace

Metric Refit(const Works& works, int epochs, unsigned seed) {
  if (works.size() < kBatch) throw std::invalid_argument("Insufficient SHS works");
  std::mt19937 rng(seed);
  auto metric = Initialize(works);
  Trainer trainer(metric);
  for (int epoch = 1; epoch <= epochs; ++epoch) {
    auto examples = SampleEpoch(works, rng);
    double loss = 0;
    for (size_t i = 0; i < examples.size(); i += kBatch) {
      loss += trainer.Update(examples.data() + i);
    }
    int updates = examples.size() / kBatch;
    std::cout << "Epoch " << epoch << ", updates " << updates << ", loss " << loss / updates
              << std::endl;
  }
  metric.weights = trainer.Weights();
  for (float w : metric.weights) {
    if (!std::isfinite(w)) throw std::runtime_error("Non-finite metric");
  }
  return metric;
}

}  // namespace music_search
