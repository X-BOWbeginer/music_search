#include "server/server.h"

#include <CLI/CLI.hpp>
#include <filesystem>
#include <string>

#include "common/logging.h"
#include "common/paths.h"

int main(int argc, char** argv) try {
  music_search::InitLogging();
  CLI::App app{"Serve the Music Search web app and search API."};
  std::filesystem::path web = "web/dist";
  std::filesystem::path library = music_search::paths::kLibrary;
  std::string host = "127.0.0.1";
  int port = 8080;
  app.add_option("--library", library, "Persistent working directory")->capture_default_str();
  app.add_option("--web", web, "Static web directory")->capture_default_str();
  app.add_option("--host", host, "Listen address")->capture_default_str();
  app.add_option("--port", port, "Listen port")->check(CLI::Range(1, 65535))->capture_default_str();
  CLI11_PARSE(app, argc, argv);
  spdlog::info("Using {} with seed {}", library.string(), music_search::paths::kSeed);
  music_search::Library collection(library, music_search::paths::kSeed, music_search::paths::kAudio,
                                   music_search::paths::kEncoder);
  music_search::Serve(collection, host, port, web);
  return 0;
} catch (const std::exception& e) {
  spdlog::error("{}", e.what());
  return 1;
}
