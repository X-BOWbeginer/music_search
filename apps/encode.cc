#include <CLI/CLI.hpp>
#include <chrono>
#include <filesystem>

#include "audio/encoder.h"
#include "common/logging.h"
#include "common/paths.h"
#include "io/catalog.h"
#include "io/npz.h"

namespace fs = std::filesystem;

namespace music_search {
namespace {

void EncodeCovers80() {
  const auto tracks = Catalog();
  const fs::path output = paths::kFeatures;
  fs::create_directories(output);
  Encoder encoder(paths::kEncoder);
  auto start = std::chrono::steady_clock::now();
  size_t completed = 0;
  for (const auto& track : tracks) {
    ++completed;
    auto dest = output / (track.id + ".npz");
    if (fs::exists(dest)) continue;
    auto audio = ReadAudio(fs::path(track.root) / (track.name + ".mp3"));
    WriteFeatures(dest, encoder.Views(audio), audio.FrameCount());
    auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start);
    spdlog::info("{}/{} {} {:.1f} s", completed, tracks.size(), track.id, elapsed.count());
  }
}

}  // namespace
}  // namespace music_search

int main(int argc, char** argv) try {
  music_search::InitLogging();
  CLI::App app{"Encode overlapping reference windows for the Covers80 index."};
  CLI11_PARSE(app, argc, argv);
  music_search::EncodeCovers80();
  return 0;
} catch (const std::exception& e) {
  spdlog::error("{}", e.what());
  return 1;
}
