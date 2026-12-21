#include "retrieval/search.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "common/constants.h"
#include "retrieval/index.h"

namespace music_search {

std::vector<size_t> RankMatches(const Match* matches, size_t count, size_t limit) {
  std::vector<size_t> indices(count);
  std::iota(indices.begin(), indices.end(), 0);
  for (size_t i = 0; i < count; ++i) {
    if (!std::isfinite(matches[i].score)) throw std::runtime_error("Non-finite search score");
  }
  limit = std::min(count, limit);
  std::partial_sort(indices.begin(), indices.begin() + limit, indices.end(),
                    [&](size_t a, size_t b) {
                      if (matches[a].score == matches[b].score) return a < b;
                      return matches[a].score > matches[b].score;
                    });
  indices.resize(limit);
  return indices;
}

SearchEngine::SearchEngine(const std::filesystem::path& index, const std::filesystem::path& model)
    : gallery_(LoadIndex(index, model)), encoder_(model) {}

Gallery::Gallery(Index index)
    : tracks(std::move(index.tracks)),
      gpu(std::make_unique<SearchGpu>(index.metric)),
      frames(index.offsets.back()) {
  if (frames) gpu->SetGallery(index.frames, index.offsets);
  spdlog::info("Loaded {} recordings and {} frames", tracks.size(), frames);
}

void SearchEngine::Rename(const std::string& id, std::string title, std::string artist) {
  for (auto& track : gallery_.tracks) {
    if (track.id == id) {
      track.title = std::move(title);
      track.artist = std::move(artist);
      return;
    }
  }
}

std::vector<PackedFrame> SearchEngine::Encode(const Audio& audio) {
  int frames = audio.samples.size() * kFps / audio.rate;
  return gallery_.gpu->Fuse(encoder_.Views(audio), frames);
}

std::vector<Hit> SearchEngine::Search(const std::filesystem::path& audio, double start, int top) {
  if (!std::isfinite(start) || start < 0 || top < 1) {
    throw std::invalid_argument("Expected nonnegative start and positive top K");
  }
  return Search(ReadAudio(audio, start), top);
}

std::vector<Hit> SearchEngine::Search(const Audio& audio, int top) {
  if (top < 1) throw std::invalid_argument("Expected positive top K");
  if (gallery_.tracks.empty()) return {};
  using Clock = std::chrono::steady_clock;
  using Milliseconds = std::chrono::duration<double, std::milli>;
  auto start = Clock::now();
  std::vector<float> query(kElements);
  encoder_.Query(audio, 0, query.data());
  auto encoded = Clock::now();
  auto matches = gallery_.gpu->Search(query.data(), 1);
  spdlog::debug("Encode {:.1f} ms, DTW {:.1f} ms", Milliseconds(encoded - start).count(),
                Milliseconds(Clock::now() - encoded).count());
  auto order = RankMatches(matches.data(), matches.size(), top);
  std::vector<Hit> hits;
  hits.reserve(order.size());
  for (size_t i : order) {
    const auto& match = matches[i];
    hits.push_back({gallery_.tracks[i], match.score, match.begin / kFps, match.end / kFps});
  }
  return hits;
}

}  // namespace music_search
