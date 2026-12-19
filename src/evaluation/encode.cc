#include <chrono>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "music/audio/encoder.h"
#include "music/constants.h"
#include "music/evaluation/covers80.h"
#include "music/io/catalog.h"
#include "music/io/npz.h"

namespace music {
namespace fs = std::filesystem;

void EncodeCovers80(const fs::path& input, const fs::path& output, const fs::path& model) {
  const auto tracks = Catalog();
  fs::create_directories(output);
  Encoder encoder(model);
  auto start = std::chrono::steady_clock::now();
  size_t completed = 0;
  for (const auto& track : tracks) {
    ++completed;
    auto dest = output / (track.id + ".npz");
    if (fs::exists(dest)) {
      auto cached = ReadNpz(dest, false);
      if (cached.integers.at("offsets") != track.offsets ||
          cached.values.at("queries").size() != track.offsets.size() * kElements) {
        throw std::runtime_error("Incompatible query grid in " + dest.string());
      }
      continue;
    }
    auto audio = ReadAudio(input / (track.name + ".mp3"));
    if (audio.rate != 16000) throw std::runtime_error("Expected the 16 kHz Covers80 release");
    auto views = encoder.Views(audio);
    std::vector<float> queries(track.offsets.size() * kElements);
    for (size_t i = 0; i < track.offsets.size(); ++i) {
      encoder.Query(audio, track.offsets[i], queries.data() + i * kElements);
    }
    auto frames = audio.samples.size() * kFps / audio.rate;
    WriteFeatures(dest, views, frames, queries, track.offsets);
    auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start);
    std::cout << completed << "/" << tracks.size() << " " << track.id << " " << elapsed.count()
              << " s" << std::endl;
  }
}

}  // namespace music
