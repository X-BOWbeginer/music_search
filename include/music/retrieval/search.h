#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <vector>

#include "music/audio/encoder.h"
#include "music/io/catalog.h"
#include "music/retrieval/gpu.h"

namespace music {

struct Hit {
  Track track;
  double score;
  double start_seconds;
  double end_seconds;
};

std::vector<size_t> RankMatches(const Match* matches, size_t count);

class SearchEngine {
 public:
  SearchEngine(const std::filesystem::path& index, const std::filesystem::path& model);
  std::vector<Hit> Search(const std::filesystem::path& audio, double start, int top);

 private:
  std::vector<Track> tracks_;
  std::unique_ptr<SearchGpu> gpu_;
  Encoder encoder_;
};

}  // namespace music
