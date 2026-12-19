#include "music/retrieval/search.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "music/constants.h"
#include "music/retrieval/index.h"

namespace music {

std::vector<size_t> RankMatches(const Match* matches, size_t count) {
  std::vector<size_t> indices(count);
  std::iota(indices.begin(), indices.end(), 0);
  for (size_t i = 0; i < count; ++i) {
    if (!std::isfinite(matches[i].score)) throw std::runtime_error("Non-finite search score");
  }
  std::stable_sort(indices.begin(), indices.end(),
                   [&](size_t a, size_t b) { return matches[a].score > matches[b].score; });
  return indices;
}

SearchEngine::SearchEngine(const std::filesystem::path& index, const std::filesystem::path& model)
    : encoder_(model) {
  auto data = LoadIndex(index);
  tracks_ = std::move(data.tracks);
  gpu_ = std::make_unique<SearchGpu>(data.metric);
  gpu_->SetGallery(data.frames, data.offsets);
}

std::vector<Hit> SearchEngine::Search(const std::filesystem::path& audio, double start, int top) {
  if (!std::isfinite(start) || start < 0 || top < 1) {
    throw std::invalid_argument("Expected nonnegative start and positive top K");
  }
  std::vector<float> query(kElements);
  encoder_.Query(ReadAudio(audio, start), 0, query.data());
  auto matches = gpu_->Search(query.data(), 1);
  auto order = RankMatches(matches.data(), matches.size());
  std::vector<Hit> hits;
  for (size_t rank = 0; rank < std::min(order.size(), static_cast<size_t>(top)); ++rank) {
    size_t i = order[rank];
    const auto& match = matches[i];
    hits.push_back({tracks_[i], match.score, match.begin / kFps, match.end / kFps});
  }
  return hits;
}

}  // namespace music
