#include <CLI/CLI.hpp>

#include "common/logging.h"
#include "training/train.h"

int main(int argc, char** argv) try {
  music_search::InitLogging();
  CLI::App app{"Fit SHS statistics and pack standardized frames into INT4."};
  bool discard = false;
  app.add_flag("--discard-intermediate", discard,
               "Remove each temporary FP16 file after verifying its INT4 replacement");
  CLI11_PARSE(app, argc, argv);
  music_search::PackTraining(discard);
  return 0;
} catch (const std::exception& e) {
  spdlog::error("{}", e.what());
  return 1;
}
