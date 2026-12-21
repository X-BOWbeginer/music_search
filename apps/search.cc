#include "retrieval/search.h"

#include <CLI/CLI.hpp>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "audio/audio.h"
#include "common/logging.h"
#include "common/paths.h"
#include "evaluation/covers80.h"
#include "retrieval/index.h"

namespace fs = std::filesystem;

int main(int argc, char** argv) try {
  music_search::InitLogging();
  CLI::App app{"Find other performances of a song from five seconds of audio."};
  app.require_subcommand(1, 1);
  auto* build =
      app.add_subcommand("build", "Build a research index from Covers80 reference windows");
  auto* search = app.add_subcommand("search", "Rank recordings and suggest playback intervals");
  auto* benchmark = app.add_subcommand("benchmark", "Evaluate the two Covers80 galleries");

  fs::path index, output, checkpoint;
  std::vector<std::string> audio;
  double start = 0;
  int top = 5;
  for (auto* command : {build, search, benchmark}) {
    command->add_option("--database", index, "DuckDB library path");
  }
  build->add_option("--checkpoint", checkpoint, "Refitted Dense weights (.npz)");
  search->add_option("audio", audio, "One or more audio files")->required();
  search->add_option("--start", start, "Start time in seconds")->check(CLI::NonNegativeNumber);
  search->add_option("--top", top, "Number of hits")
      ->check(CLI::PositiveNumber)
      ->capture_default_str();
  benchmark->add_option("--output", output, "Write one CSV row per query");
  CLI11_PARSE(app, argc, argv);

  if (index.empty()) {
    if (!checkpoint.empty()) {
      throw std::invalid_argument("Choose a separate --database for custom checkpoints");
    }
    index = *build ? "local/research/covers80/music.duckdb" : music_search::paths::kSeed;
  }
  if (*build) {
    if (checkpoint.empty()) checkpoint = music_search::paths::kMetric;
    music_search::BuildIndex(index, checkpoint, music_search::paths::kFeatures,
                             music_search::paths::kEncoder, music_search::Catalog());
  } else if (*benchmark) {
    auto m = music_search::BenchmarkCovers80(index, output);
    std::cout << "Queries " << m.queries << ", hits " << m.hits << std::fixed
              << std::setprecision(6) << ", R@1 " << m.recall1 << ", R@5 " << m.recall5 << ", R@10 "
              << m.recall10 << ", MRR " << m.mrr << '\n';
  } else {
    music_search::SearchEngine engine(index, music_search::paths::kEncoder);
    for (const auto& file : audio) {
      auto hits = engine.Search(music_search::ReadAudio(file, start), top);
      if (audio.size() > 1) std::cout << fs::path(file) << '\n';
      std::cout << "rank\ttrack\tscore\tstart_s\tend_s\tname\n";
      for (size_t i = 0; i < hits.size(); ++i) {
        const auto& hit = hits[i];
        std::cout << i + 1 << '\t' << hit.track.id << '\t' << hit.score << '\t' << hit.start_seconds
                  << '\t' << hit.end_seconds << '\t' << hit.track.name << '\n';
      }
    }
  }
  return 0;
} catch (const std::exception& e) {
  spdlog::error("{}", e.what());
  return 1;
}
