#include "audio/encoder.h"

#include <onnxruntime_cxx_api.h>

#include <stdexcept>

#include "common/constants.h"

namespace music_search {

struct Encoder::Impl {
  Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "music_search"};
  Ort::Session session{nullptr};
  Ort::MemoryInfo cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
};

Encoder::Encoder(const std::filesystem::path& path) : impl_(std::make_unique<Impl>()) {
  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(1);
  OrtCUDAProviderOptions cuda{};
  cuda.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
  options.AppendExecutionProvider_CUDA(cuda);
  impl_->session = Ort::Session(impl_->env, path.c_str(), options);
  if (impl_->session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape() !=
          std::vector<int64_t>{1, kInput} ||
      impl_->session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape() !=
          std::vector<int64_t>{1, kFrames, kDim}) {
    throw std::runtime_error("Expected the 5-second MERT layer 9 export");
  }
}

Encoder::~Encoder() = default;

void Encoder::Encode(float* signal, float* output) {
  constexpr int64_t input_shape[] = {1, kInput};
  constexpr int64_t output_shape[] = {1, kFrames, kDim};
  const char* inputs[] = {"audio"};
  const char* outputs[] = {"frames"};
  auto input = Ort::Value::CreateTensor<float>(impl_->cpu, signal, kInput, input_shape, 2);
  auto result = Ort::Value::CreateTensor<float>(impl_->cpu, output, kElements, output_shape, 3);
  impl_->session.Run(Ort::RunOptions{nullptr}, inputs, &input, 1, outputs, &result, 1);
}

void Encoder::Query(const Audio& audio, int64_t offset, float* output) {
  const int64_t length = int64_t{kSeconds} * audio.rate;
  if (offset < 0 || offset > int64_t(audio.samples.size()) - length) {
    throw std::runtime_error("Query outside recording");
  }
  auto signal = Resample(audio.samples.data() + offset, length, audio.rate);
  if (signal.size() != kSeconds * kRate) throw std::runtime_error("Wrong crop length");
  signal.resize(kInput);
  Encode(signal.data(), output);
}

std::vector<float> Encoder::Views(const Audio& audio) {
  auto signal = Resample(audio.samples.data(), audio.samples.size(), audio.rate);
  const size_t frames = audio.samples.size() * kFps / audio.rate;
  const size_t count = (frames + kFps - 1) / kFps;
  signal.resize(signal.size() + kInput);
  std::vector<float> views(count * kElements);
  for (size_t i = 0; i < count; ++i) {
    Encode(signal.data() + i * kRate, views.data() + i * kElements);
  }
  return views;
}

}  // namespace music_search
