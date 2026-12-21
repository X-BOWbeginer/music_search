#include "server/server.h"

#include <CLI/CLI.hpp>
#include <filesystem>
#include <string>

#include "common/logging.h"

int main(int argc, char** argv) try {
  music_search::InitLogging();
  CLI::App app{"Serve the Music Search web app and search API."};
  std::filesystem::path database = "data/music.duckdb";
  std::filesystem::path model = "data/onnx/mert-l9-pool5.onnx";
  std::filesystem::path web = "web/dist", audio_root, library;
  std::string host = "127.0.0.1";
  int port = 8080;
  app.add_option("--database", database, "Read-only DuckDB seed")->capture_default_str();
  app.add_option("--library", library, "Persistent working directory (default data/library)");
  app.add_option("--model", model, "MERT L9 ONNX file")->capture_default_str();
  app.add_option("--web", web, "Static web directory")->capture_default_str();
  app.add_option("--audio-root", audio_root, "Override the library's original audio directory");
  app.add_option("--host", host, "Listen address")->capture_default_str();
  app.add_option("--port", port, "Listen port")->check(CLI::Range(1, 65535))->capture_default_str();
  CLI11_PARSE(app, argc, argv);
  if (library.empty()) {
    library = database.lexically_normal() == "data/music.duckdb"
                  ? std::filesystem::path("data/library")
                  : database.parent_path() / (database.stem().string() + ".library");
  }
  spdlog::info("Using {} with seed {}", library.string(), database.string());
  music_search::Library collection(library, database, audio_root, model);
  music_search::Serve(collection, host, port, web);
  return 0;
} catch (const std::exception& e) {
  spdlog::error("{}", e.what());
  return 1;
}
