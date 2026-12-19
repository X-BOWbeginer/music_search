#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "audio.h"
#include "catalog.h"

namespace fs = std::filesystem;

int main(int argc, char** argv) try {
  if (argc > 4 || (argc > 1 && std::string(argv[1]) == "--help")) {
    std::cout << "music-encode [covers32k-directory] [output-directory] [onnx-file]\n";
    return argc > 4 ? 1 : 0;
  }
  const fs::path input = argc > 1 ? argv[1] : "data/audio/coversongs/covers32k";
  const fs::path output = argc > 2 ? argv[2] : "data/native/features";
  const auto tracks = music::Catalog();
  fs::create_directories(output);
  music::Encoder encoder(argc > 3 ? argv[3] : "data/onnx/mert-l9.onnx");
  auto start = std::chrono::steady_clock::now();
  size_t completed = 0;
  for (const auto& track : tracks) {
    ++completed;
    auto dest = output / (track.id + ".npz");
    if (fs::exists(dest)) {
      auto cached = music::ReadNpz(dest, false);
      if (cached.integers.at("offsets") != track.offsets ||
          cached.values.at("queries").size() != track.offsets.size() * music::kElements) {
        throw std::runtime_error("Incompatible query grid in " + dest.string());
      }
      continue;
    }
    auto audio = music::ReadAudio(input / (track.name + ".mp3"));
    if (audio.rate != 16000) throw std::runtime_error("Expected the 16 kHz Covers80 release");
    auto views = encoder.Views(audio);
    std::vector<float> queries(track.offsets.size() * music::kElements);
    for (size_t i = 0; i < track.offsets.size(); ++i) {
      encoder.Query(audio, track.offsets[i], queries.data() + i * music::kElements);
    }
    auto frames = audio.samples.size() * music::kFps / audio.rate;
    music::WriteFeatures(dest, views, frames, queries, track.offsets);
    auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start);
    std::cout << completed << "/" << tracks.size() << " " << track.id << " "
              << elapsed.count() << " s" << std::endl;
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
