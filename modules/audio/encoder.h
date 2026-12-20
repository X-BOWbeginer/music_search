#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

#include "audio/audio.h"

namespace music_search {

class Encoder {
 public:
  explicit Encoder(const std::filesystem::path& path);
  ~Encoder();
  void Query(const Audio& audio, int64_t offset, float* output);
  std::vector<float> Views(const Audio& audio);

 private:
  void Encode(float* signal, float* output);

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace music_search
