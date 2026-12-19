#pragma once

#include <onnxruntime_cxx_api.h>

#include <cstdint>
#include <filesystem>
#include <vector>

#include "constants.h"

namespace music {

struct Audio {
  int rate;
  std::vector<float> samples;
};

Audio ReadAudio(const std::filesystem::path& path, double start_seconds = -1);
std::vector<float> Resample(const float* samples, size_t count, int rate);

class Encoder {
 public:
  explicit Encoder(const std::filesystem::path& path);
  void Encode(const float* signal, float* output);
  void Query(const Audio& audio, int64_t offset, float* output);
  std::vector<float> Views(const Audio& audio);

 private:
  Ort::Env env_{ORT_LOGGING_LEVEL_ERROR, "music"};
  Ort::Session session_{nullptr};
  Ort::MemoryInfo cpu_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
};

}  // namespace music
