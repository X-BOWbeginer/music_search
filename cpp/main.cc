#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "audio.h"
#include "index.h"

namespace music {
namespace {

namespace fs = std::filesystem;

constexpr char kHelp[] = R"(Five-second cross-version music search

  music-search build [--method rank_filtered] [--features DIR | --folder DIR]
  music-search search AUDIO [AUDIO ...] [--start SECONDS] [--top N]
  music-search benchmark [--features DIR] [--output FILE]

Build defaults to data/native/METHOD.idx. Search and benchmark default to rank_filtered.
Use --index FILE for other indexes, including --folder DIR or --method FILE.npz.
Use --model FILE to select the MERT layer 9 ONNX export.
Build reads Covers80 features by default. --folder indexes your own recordings.
Benchmark uses the fixed 80-candidate opposite-side galleries.
)";

struct Options {
  std::string command;
  fs::path index;
  fs::path model = "data/onnx/mert-l9.onnx";
  fs::path features = "data/covers";
  fs::path folder;
  fs::path output;
  std::string method = "rank_filtered";
  double start = 0;
  int top = 5;
  std::vector<fs::path> audio;
};

Options Parse(int argc, char** argv) {
  Options options;
  options.command = argv[1];
  bool has_features = false;
  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    auto value = [&]() -> std::string {
      if (++i >= argc) throw std::invalid_argument("Missing value for " + arg);
      return argv[i];
    };
    if (arg == "--index") options.index = value();
    else if (arg == "--model") options.model = value();
    else if (arg == "--features" && options.command != "search") {
      options.features = value();
      has_features = true;
    } else if (arg == "--folder" && options.command == "build") options.folder = value();
    else if (arg == "--method" && options.command == "build") options.method = value();
    else if (arg == "--output" && options.command == "benchmark") options.output = value();
    else if (arg == "--start" && options.command == "search") options.start = std::stod(value());
    else if (arg == "--top" && options.command == "search") options.top = std::stoi(value());
    else if (arg.rfind("--", 0) != 0 && options.command == "search") options.audio.emplace_back(arg);
    else throw std::invalid_argument("Unsupported argument " + arg);
  }
  if (options.command == "search" && (options.audio.empty() || !std::isfinite(options.start) ||
                                      options.start < 0 || options.top < 1)) {
    throw std::invalid_argument("Provide audio, a nonnegative start time and a positive top K");
  }
  if (!options.folder.empty() && has_features) {
    throw std::invalid_argument("Choose either --folder or --features");
  }
  if (options.index.empty()) {
    if (!options.folder.empty() || fs::path(options.method).has_extension()) {
      throw std::invalid_argument("Choose a separate --index for custom recordings or weights");
    }
    options.index = fs::path("data/native") / (options.method + ".idx");
  }
  return options;
}

std::vector<size_t> Order(const Match* matches, size_t count) {
  std::vector<size_t> indices(count);
  std::iota(indices.begin(), indices.end(), 0);
  for (size_t i = 0; i < count; ++i) {
    if (!std::isfinite(matches[i].score)) throw std::runtime_error("Non-finite search score");
  }
  std::stable_sort(indices.begin(), indices.end(),
                   [&](size_t a, size_t b) { return matches[a].score > matches[b].score; });
  return indices;
}

void Search(const Options& options) {
  auto index = LoadIndex(options.index);
  SearchGpu gpu(index.metric);
  gpu.SetGallery(index.frames, index.offsets);
  std::vector<float>().swap(index.frames);
  Encoder encoder(options.model);
  std::vector<float> query(kElements);
  for (const auto& file : options.audio) {
    encoder.Query(ReadAudio(file, options.start), 0, query.data());
    auto matches = gpu.Search(query.data(), 1);
    auto order = Order(matches.data(), matches.size());
    if (options.audio.size() > 1) std::cout << file << '\n';
    std::cout << "rank\ttrack\tscore\tstart_s\tend_s\tname\n";
    for (size_t i = 0; i < std::min(order.size(), size_t(options.top)); ++i) {
      const auto& hit = matches[order[i]];
      const auto& track = index.tracks[order[i]];
      std::cout << i + 1 << '\t' << track.id << '\t' << hit.score << '\t'
                << hit.begin / kFps << '\t' << hit.end / kFps << '\t' << track.name << '\n';
    }
  }
}

void Benchmark(const Options& options) {
  auto index = LoadIndex(options.index);
  const auto catalog = Catalog();
  if (index.tracks.size() != catalog.size()) throw std::runtime_error("Need a Covers80 index");
  for (size_t i = 0; i < catalog.size(); ++i) {
    if (catalog[i].id != index.tracks[i].id || catalog[i].name != index.tracks[i].name) {
      throw std::runtime_error("Covers80 catalog does not match the index");
    }
  }
  std::ofstream csv;
  if (!options.output.empty()) {
    if (options.output.has_parent_path()) fs::create_directories(options.output.parent_path());
    csv.exceptions(std::ios::failbit | std::ios::badbit);
    csv.open(options.output);
    csv << "track,region,target,winner,rank,score,target_score,start,end\n";
  }
  SearchGpu gpu(index.metric);
  int total = 0, top1 = 0, top5 = 0, top10 = 0;
  double reciprocal = 0;
  for (char side : {'1', '2'}) {
    std::vector<float> bank;
    std::vector<int> offsets{0};
    std::vector<std::string> gallery;
    for (size_t i = 0; i < catalog.size(); ++i) {
      if (catalog[i].id.back() == side) continue;
      gallery.push_back(catalog[i].id);
      bank.insert(bank.end(), index.frames.begin() + size_t(index.offsets[i]) * kDim,
                  index.frames.begin() + size_t(index.offsets[i + 1]) * kDim);
      offsets.push_back(bank.size() / kDim);
    }
    if (gallery.size() != 80) throw std::runtime_error("Expected 80 candidate tracks");
    gpu.SetGallery(bank, offsets);
    for (const auto& track : catalog) {
      if (track.id.back() != side) continue;
      std::string target = track.id.substr(0, 3) + (side == '1' ? '2' : '1');
      auto pos = std::find(gallery.begin(), gallery.end(), target);
      if (pos == gallery.end()) throw std::runtime_error("Missing target " + target);
      size_t correct = pos - gallery.begin();
      auto data = ReadNpz(options.features / (track.id + ".npz"), false);
      auto& queries = data.values.at("queries");
      const auto count = track.offsets.size();
      if (data.integers.at("offsets") != track.offsets || queries.size() < count * kElements) {
        throw std::runtime_error("Mismatched query grid for " + track.id);
      }
      auto matches = gpu.Search(queries.data(), count);
      for (size_t j = 0; j < count; ++j) {
        auto* row = matches.data() + j * gallery.size();
        auto order = Order(row, gallery.size());
        const int rank = 1 + (std::find(order.begin(), order.end(), correct) - order.begin());
        top1 += rank == 1;
        top5 += rank <= 5;
        top10 += rank <= 10;
        reciprocal += 1.0 / rank;
        ++total;
        if (csv.is_open()) {
          auto best = order.front();
          csv << track.id << ',' << j << ',' << target << ',' << gallery[best] << ',' << rank
              << std::setprecision(17) << ',' << row[best].score << ',' << row[correct].score << ','
              << std::setprecision(10) << row[best].begin / kFps << ',' << row[best].end / kFps << '\n';
        }
      }
    }
  }
  if (csv.is_open()) csv.close();
  std::cout << "Queries " << total << ", hits " << top1 << std::fixed << std::setprecision(6)
            << ", R@1 " << double(top1) / total << ", R@5 " << double(top5) / total
            << ", R@10 " << double(top10) / total << ", MRR " << reciprocal / total << '\n';
}

}  // namespace
}  // namespace music

int main(int argc, char** argv) try {
  if (argc < 2 || std::string(argv[1]) == "--help") {
    std::cout << music::kHelp;
    return argc == 1;
  }
  auto options = music::Parse(argc, argv);
  if (options.command == "build") {
    music::BuildIndex(options.index, options.method, options.features,
                      options.folder, options.model);
  } else if (options.command == "search") {
    music::Search(options);
  } else if (options.command == "benchmark") {
    music::Benchmark(options);
  } else {
    throw std::invalid_argument("Use build, search or benchmark");
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
