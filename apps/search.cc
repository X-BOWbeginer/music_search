#include "retrieval/search.h"

#include <CLI/CLI.hpp>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/logging.h"
#include "common/paths.h"
#include "evaluation/covers80.h"
#include "retrieval/index.h"

namespace fs = std::filesystem;

int main(int argc, char** argv) try {
  music_search::InitLogging();
  CLI::App app{"Find other performances of a song from five seconds of audio."};
  app.require_subcommand(1, 1);
  auto* build = app.add_subcommand("build", "Build a Covers80 index from cached features");
  auto* search = app.add_subcommand("search", "Rank recordings and suggest playback intervals");
  auto* benchmark = app.add_subcommand("benchmark", "Evaluate the two Covers80 galleries");

  fs::path index, output;
  fs::path model = music_search::paths::kEncoder;
  fs::path features;
  std::string method = "pool5_int4";
  std::vector<std::string> audio;
  double start = 0;
  int top = 5;
  for (auto* command : {build, search, benchmark}) {
    command->add_option("--database", index, "DuckDB library path");
  }
  for (auto* command : {build, search, benchmark}) {
    command->add_option("--model", model, "MERT layer 9 ONNX file")->capture_default_str();
  }
  for (auto* command : {build, benchmark}) {
    command
        ->add_option("--features", features,
                     "Covers80 feature directory (benchmark defaults to original MP3s)")
        ->capture_default_str();
  }
  build->add_option("--method", method, "Metric name or checkpoint.npz")->capture_default_str();
  search->add_option("audio", audio, "One or more audio files")->required();
  search->add_option("--start", start, "Start time in seconds")->check(CLI::NonNegativeNumber);
  search->add_option("--top", top, "Number of hits")
      ->check(CLI::PositiveNumber)
      ->capture_default_str();
  benchmark->add_option("--output", output, "Write one CSV row per query");
  CLI11_PARSE(app, argc, argv);

  if (index.empty()) {
    if (method != "pool5_int4") {
      throw std::invalid_argument("Choose a separate --database for custom checkpoints");
    }
    index = *build ? "local/research/covers80/music.duckdb" : music_search::paths::kSeed;
  }
  if (*build) {
    if (features.empty()) features = music_search::paths::kFeatures;
    music_search::BuildIndex(index, method, features, model, music_search::Catalog());
  } else if (*benchmark) {
    auto m = music_search::BenchmarkCovers80(index, features, output, model);
    std::cout << "Queries " << m.queries << ", hits " << m.hits << std::fixed
              << std::setprecision(6) << ", R@1 " << m.recall1 << ", R@5 " << m.recall5 << ", R@10 "
              << m.recall10 << ", MRR " << m.mrr << '\n';
  } else {
    music_search::SearchEngine engine(index, model);
    for (const auto& file : audio) {
      auto hits = engine.Search(file, start, top);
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
