#pragma once

#include <cstddef>
#include <filesystem>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "audio/encoder.h"
#include "cuda/gpu.h"
#include "io/catalog.h"
#include "retrieval/index.h"

namespace music_search {

struct Hit {
  Track track;
  double score;
  double start_seconds;
  double end_seconds;
};

std::vector<size_t> RankMatches(const Match* matches, size_t count,
                                size_t limit = std::numeric_limits<size_t>::max());

struct Gallery {
  Gallery() = default;
  explicit Gallery(Index index);
  std::vector<Track> tracks;
  std::unique_ptr<SearchGpu> gpu;
  int frames = 0;
};

class SearchEngine {
 public:
  explicit SearchEngine(const std::filesystem::path& model) : encoder_(model) {}
  SearchEngine(const std::filesystem::path& index, const std::filesystem::path& model);
  std::vector<Hit> Search(const std::filesystem::path& audio, double start, int top);

  std::vector<Hit> Search(const Audio& audio, int top);
  const std::vector<Track>& Tracks() const { return gallery_.tracks; }
  int Frames() const { return gallery_.frames; }
  void Replace(Gallery gallery) noexcept { gallery_ = std::move(gallery); }
  void Rename(const std::string& id, std::string title, std::string artist);
  std::vector<PackedFrame> Encode(const Audio& audio);

 private:
  Gallery gallery_;
  Encoder encoder_;
};

}  // namespace music_search
