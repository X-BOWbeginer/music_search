#include "music/training/train.h"

#include <CLI/CLI.hpp>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#include "music/io/npz.h"

int main(int argc, char** argv) try {
  namespace fs = std::filesystem;
  CLI::App app{"Refit a Dense metric from the frozen SHS split"};
  std::string pool = "filtered";
  fs::path output;
  int epochs = 7;
  unsigned seed = 42;
  app.add_option("pool", pool, "Training pool")
      ->check(CLI::IsMember({"filtered", "all"}))
      ->capture_default_str();
  app.add_option("output", output, "New .npz checkpoint")->check(CLI::NonexistentPath);
  app.add_option("epochs", epochs, "Training epochs")
      ->check(CLI::PositiveNumber)
      ->capture_default_str();
  app.add_option("seed", seed, "Sampler seed")->capture_default_str();
  CLI11_PARSE(app, argc, argv);

  if (output.empty()) output = "data/native/refit_" + pool + ".npz";
  if (output.extension() != ".npz" || fs::exists(output)) {
    throw std::invalid_argument("Choose a new .npz output path");
  }
  if (output.has_parent_path()) fs::create_directories(output.parent_path());
  auto metric = music::Refit(music::LoadWorks(pool == "all"), epochs, seed);
  music::WriteMetric(output, metric.mean, metric.stddev, metric.weights);
  std::cout << "Saved " << output << '\n';
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
