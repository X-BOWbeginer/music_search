#include <CLI/CLI.hpp>
#include <filesystem>
#include <iostream>

#include "common/logging.h"
#include "evaluation/covers80.h"

int main(int argc, char** argv) try {
  music_search::InitLogging();
  CLI::App app{"Encode Covers80 recordings and five-second queries."};
  std::filesystem::path input = "data/audio/coversongs/covers32k";
  std::filesystem::path output = "data/native/features";
  std::filesystem::path model = "data/onnx/mert-l9-pool5.onnx";
  app.add_option("input", input, "Covers80 audio directory")->capture_default_str();
  app.add_option("output", output, "Feature directory")->capture_default_str();
  app.add_option("model", model, "MERT layer 9 ONNX file")->capture_default_str();
  CLI11_PARSE(app, argc, argv);
  music_search::EncodeCovers80(input, output, model);
  return 0;
} catch (const std::exception& e) {
  spdlog::error("{}", e.what());
  return 1;
}
