#include "retrieval/search.h"

#include <CLI/CLI.hpp>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/logging.h"
#include "evaluation/covers80.h"
#include "retrieval/index.h"

namespace fs = std::filesystem;

int main(int argc, char** argv) try {
  music_search::InitLogging();
  CLI::App app{"Find other performances of a song from five seconds of audio."};
  app.require_subcommand(1, 1);
  auto* build = app.add_subcommand("build", "Build a Covers80 or custom audio index");
  auto* search = app.add_subcommand("search", "Rank recordings and suggest playback intervals");
  auto* benchmark = app.add_subcommand("benchmark", "Evaluate the two Covers80 galleries");

  fs::path index, folder, output;
  fs::path model = "data/onnx/mert-l9-pool5.onnx";
  fs::path features;
  std::string method = "pool5_int4";
  std::vector<std::string> audio;
  double start = 0;
  int top = 5;
  bool prune = false;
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
  build->add_option("--folder", folder, "Index a custom audio directory")
      ->excludes("--features")
      ->needs("--database");
  build->add_flag("--prune", prune, "Remove recordings absent from the selected folder")
      ->needs("--folder");
  search->add_option("audio", audio, "One or more audio files")->required();
  search->add_option("--start", start, "Start time in seconds")->check(CLI::NonNegativeNumber);
  search->add_option("--top", top, "Number of hits")
      ->check(CLI::PositiveNumber)
      ->capture_default_str();
  benchmark->add_option("--output", output, "Write one CSV row per query");
  CLI11_PARSE(app, argc, argv);

  if (index.empty()) {
    if (!folder.empty() || fs::path(method).has_extension()) {
      throw std::invalid_argument("Choose a separate --database for custom audio or checkpoints");
    }
    index = method == "pool5_int4" ? fs::path("data/music.duckdb")
                                   : fs::path("data/native") / (method + ".duckdb");
  }
  if (*build) {
    if (features.empty()) features = "data/native/features";
    music_search::BuildIndex(index, method, features, folder, model, prune);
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
