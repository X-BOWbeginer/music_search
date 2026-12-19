#include "music/retrieval/index.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string_view>

#include "music/audio/encoder.h"
#include "music/constants.h"
#include "music/io/npz.h"
#include "music/retrieval/gpu.h"

namespace fs = std::filesystem;

namespace music {
namespace {

constexpr std::string_view kMagic = "MERTIDX1";

Metric LoadMetric(const std::string& method) {
  static const std::set<std::string> supported = {"rank_filtered", "rank_all",    "frozen",
                                                  "frozen_all",    "C-L9",        "residual",
                                                  "full_shs",      "contrastive", "triplet"};
  std::string file = method;
  if (supported.count(method)) {
    auto name = method;
    if (method == "frozen") name = "rank_filtered";
    if (method == "frozen_all") name = "rank_all";
    file = name == "C-L9" ? "assets/covers_dev.npz" : "models/" + name + ".npz";
  } else if (fs::path(method).extension() != ".npz") {
    throw std::invalid_argument("Unknown method " + method);
  }
  auto arrays = ReadNpz(file);
  Metric metric{arrays.values.at("mean"), arrays.values.at("std"), {}};
  if (method != "frozen" && method != "frozen_all" && method != "C-L9") {
    metric.weights = std::move(arrays.values.at("weights"));
  }
  return metric;
}

void WriteSize(std::ostream& file, size_t count) {
  if (count > INT_MAX) throw std::length_error("Index field too large");
  int32_t value = count;
  file.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

int ReadSize(std::istream& file, int limit) {
  int32_t value;
  file.read(reinterpret_cast<char*>(&value), sizeof(value));
  if (value < 0 || value > limit) throw std::runtime_error("Invalid index length");
  return value;
}

void WriteText(std::ostream& file, const std::string& text) {
  WriteSize(file, text.size());
  file.write(text.data(), text.size());
}

std::string ReadText(std::istream& file) {
  std::string result(ReadSize(file, 8192), '\0');
  file.read(result.data(), result.size());
  return result;
}

void WriteFloats(std::ostream& file, const std::vector<float>& values) {
  if (!std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); })) {
    throw std::runtime_error("Non-finite index values");
  }
  if (!values.empty()) {
    file.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
  }
}

std::vector<Track> Scan(const fs::path& folder) {
  std::vector<Track> tracks;
  for (const auto& entry : fs::recursive_directory_iterator(folder)) {
    if (!entry.is_regular_file()) continue;
    std::string ext = entry.path().extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    if (ext == ".wav" || ext == ".flac" || ext == ".mp3" || ext == ".ogg") {
      tracks.push_back({"", fs::relative(entry.path(), folder).string(), {}});
    }
  }
  std::sort(tracks.begin(), tracks.end(),
            [](const Track& a, const Track& b) { return a.name < b.name; });
  for (size_t i = 0; i < tracks.size(); ++i) tracks[i].id = std::to_string(i);
  return tracks;
}

}  // namespace

void BuildIndex(const fs::path& path, const std::string& method, const fs::path& features,
                const fs::path& folder, const fs::path& model) {
  const auto metric = LoadMetric(method);
  SearchGpu gpu(metric);
  auto tracks = folder.empty() ? Catalog() : Scan(folder);
  if (tracks.empty() || tracks.size() > 65535) throw std::runtime_error("Invalid track count");
  std::unique_ptr<Encoder> encoder;
  if (!folder.empty()) encoder = std::make_unique<Encoder>(model);
  if (path.has_parent_path()) fs::create_directories(path.parent_path());
  const auto tmp = path.string() + ".tmp";
  std::ofstream out;
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.open(tmp, std::ios::binary);
  out.write(kMagic.data(), kMagic.size());
  WriteSize(out, tracks.size());
  WriteSize(out, metric.weights.size());
  WriteFloats(out, metric.mean);
  WriteFloats(out, metric.stddev);
  WriteFloats(out, metric.weights);
  size_t total = 0;
  for (const auto& track : tracks) {
    std::vector<float> views;
    int64_t frames;
    if (encoder) {
      auto audio = ReadAudio(folder / track.name);
      frames = audio.samples.size() * kFps / audio.rate;
      views = encoder->Views(audio);
    } else {
      auto data = ReadNpz(features / (track.id + ".npz"));
      frames = data.integers.at("frames").at(0);
      views = std::move(data.values.at("views"));
    }
    if (frames < kFrames || frames > INT_MAX || total + frames > INT_MAX / kFrames) {
      throw std::runtime_error("Invalid length or unsupported gallery size at " + track.name);
    }
    auto sequence = gpu.Fuse(views, frames);
    WriteText(out, track.id);
    WriteText(out, track.name);
    WriteSize(out, frames);
    WriteFloats(out, sequence);
    total += frames;
  }
  out.close();
  fs::rename(tmp, path);
  std::cout << "Indexed " << tracks.size() << " recordings, " << total << " frames with " << method
            << " in " << path << '\n';
}

Index LoadIndex(const fs::path& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("Cannot open index " + path.string());
  file.exceptions(std::ios::failbit | std::ios::badbit);
  std::string magic(kMagic.size(), '\0');
  file.read(magic.data(), magic.size());
  if (magic != kMagic) throw std::runtime_error("Invalid index signature");
  const auto count = ReadSize(file, 65535);
  if (!count) throw std::runtime_error("Empty index");
  const auto weights = ReadSize(file, kDim * kDim);
  Index index;
  auto load = [&](std::vector<float>& values, size_t n) {
    values.resize(n);
    if (n) file.read(reinterpret_cast<char*>(values.data()), n * sizeof(float));
  };
  load(index.metric.mean, kDim);
  load(index.metric.stddev, kDim);
  load(index.metric.weights, weights);
  auto bytes = fs::file_size(path);
  index.frames.reserve(bytes / sizeof(float));
  for (int i = 0; i < count; ++i) {
    index.tracks.push_back({ReadText(file), ReadText(file), {}});
    const int frames = ReadSize(file, INT_MAX / kFrames - index.offsets.back());
    const auto size = size_t(frames) * kDim;
    if (frames < kFrames || size * sizeof(float) > bytes - size_t(file.tellg())) {
      throw std::runtime_error("Invalid track length");
    }
    auto old = index.frames.size();
    index.frames.resize(old + size);
    file.read(reinterpret_cast<char*>(index.frames.data() + old), size * sizeof(float));
    index.offsets.push_back(index.offsets.back() + frames);
  }
  if (size_t(file.tellg()) != bytes) throw std::runtime_error("Unexpected trailing index data");
  return index;
}

}  // namespace music
