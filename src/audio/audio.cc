#include "music/audio/audio.h"

#include <sndfile.h>
#include <soxr.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>

#include "music/constants.h"

namespace music {

Audio ReadAudio(const std::filesystem::path& path, double start_seconds) {
  SF_INFO info{};
  std::unique_ptr<SNDFILE, decltype(&sf_close)> file(sf_open(path.c_str(), SFM_READ, &info),
                                                     sf_close);
  if (!file || info.channels < 1 || info.samplerate <= 0 || info.frames <= 0) {
    throw std::runtime_error("Cannot decode " + path.string());
  }
  const int64_t length = int64_t{kSeconds} * info.samplerate;
  int64_t begin = 0;
  int64_t count = info.frames;
  if (start_seconds != -1) {
    if (!std::isfinite(start_seconds) || start_seconds < 0 ||
        start_seconds > double(info.frames) / info.samplerate) {
      throw std::runtime_error("Invalid query start");
    }
    begin = std::llround(start_seconds * info.samplerate);
    if (begin + length > info.frames) throw std::runtime_error("Need five seconds of audio");
    count = length;
  }
  // Decode the prefix in one pass so MP3 bit-reservoir state matches the benchmark.
  std::vector<float> buffer(8192 * info.channels);
  Audio audio{info.samplerate, std::vector<float>(count)};
  for (int64_t i = 0; i < begin + count;) {
    const int64_t n = std::min<int64_t>(8192, begin + count - i);
    if (sf_readf_float(file.get(), buffer.data(), n) != n) {
      throw std::runtime_error("Truncated audio in " + path.string());
    }
    for (int64_t j = std::max<int64_t>(0, begin - i); j < n; ++j) {
      float sum = 0;
      for (int c = 0; c < info.channels; ++c) sum += buffer[j * info.channels + c];
      audio.samples[i + j - begin] = sum / info.channels;
    }
    i += n;
  }
  return audio;
}

std::vector<float> Resample(const float* samples, size_t count, int rate) {
  if (rate <= 0 || !samples || !count) throw std::invalid_argument("Invalid audio input");
  if (rate == kRate) return {samples, samples + count};
  std::vector<float> result((count * kRate + rate - 1) / rate + 64);
  auto quality = soxr_quality_spec(SOXR_HQ, 0);
  size_t consumed = 0, produced = 0;
  auto error = soxr_oneshot(rate, kRate, 1, samples, count, &consumed, result.data(), result.size(),
                            &produced, nullptr, &quality, nullptr);
  if (error || consumed != count) {
    throw std::runtime_error(error ? error : "Incomplete resampling");
  }
  result.resize(produced);
  return result;
}

}  // namespace music
