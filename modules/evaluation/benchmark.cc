#include <algorithm>
#include <fstream>
#include <iomanip>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "audio/encoder.h"
#include "common/constants.h"
#include "common/paths.h"
#include "evaluation/covers80.h"
#include "io/catalog.h"
#include "io/npz.h"
#include "retrieval/index.h"
#include "retrieval/search.h"

namespace music_search {
namespace fs = std::filesystem;

Metrics BenchmarkCovers80(const fs::path& index_path, const fs::path& features,
                          const fs::path& output, const fs::path& model) {
  auto index = LoadIndex(index_path, model);
  std::unique_ptr<Encoder> encoder;
  if (features.empty()) encoder = std::make_unique<Encoder>(model);
  const auto catalog = Catalog();
  if (index.tracks.size() != catalog.size()) throw std::runtime_error("Need a Covers80 index");
  for (size_t i = 0; i < catalog.size(); ++i) {
    if (catalog[i].id != index.tracks[i].id || catalog[i].name != index.tracks[i].name) {
      throw std::runtime_error("Covers80 catalog does not match the index");
    }
  }
  std::ofstream csv;
  if (!output.empty()) {
    if (output.has_parent_path()) fs::create_directories(output.parent_path());
    csv.exceptions(std::ios::failbit | std::ios::badbit);
    csv.open(output);
    csv << "track,region,target,winner,rank,score,target_score,start,end\n";
  }
  SearchGpu gpu(index.metric);
  int total = 0, top1 = 0, top5 = 0, top10 = 0;
  double reciprocal = 0;
  for (char side : {'1', '2'}) {
    std::vector<PackedFrame> bank;
    std::vector<int> offsets{0};
    std::vector<std::string> gallery;
    for (size_t i = 0; i < catalog.size(); ++i) {
      if (catalog[i].id.back() == side) continue;
      gallery.push_back(catalog[i].id);
      bank.insert(bank.end(), index.frames.begin() + size_t(index.offsets[i]),
                  index.frames.begin() + size_t(index.offsets[i + 1]));
      offsets.push_back(bank.size());
    }
    if (gallery.size() != 80) throw std::runtime_error("Expected 80 candidate tracks");
    gpu.SetGallery(bank, offsets);
    for (const auto& track : catalog) {
      if (track.id.back() != side) continue;
      std::string target = track.id.substr(0, 3) + (side == '1' ? '2' : '1');
      auto pos = std::find(gallery.begin(), gallery.end(), target);
      if (pos == gallery.end()) throw std::runtime_error("Missing target " + target);
      size_t correct = pos - gallery.begin();
      const auto count = track.offsets.size();
      std::vector<float> queries;
      if (encoder) {
        const fs::path root = paths::kAudio;
        queries = EncodeQueries(*encoder, ReadAudio(root / (track.name + ".mp3")), track);
      } else {
        auto data = ReadNpz(features / (track.id + ".npz"), false);
        queries = std::move(data.values.at("queries"));
        if (data.integers.at("offsets") != track.offsets || queries.size() != count * kElements)
          throw std::runtime_error("Mismatched query grid for " + track.id);
      }
      auto matches = gpu.Search(queries.data(), count);
      for (size_t j = 0; j < count; ++j) {
        auto* row = matches.data() + j * gallery.size();
        auto order = RankMatches(row, gallery.size());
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
              << std::setprecision(10) << row[best].begin / kFps << ',' << row[best].end / kFps
              << '\n';
        }
      }
    }
  }
  if (csv.is_open()) csv.close();
  return {total,
          top1,
          double(top1) / total,
          double(top5) / total,
          double(top10) / total,
          reciprocal / total};
}

}  // namespace music_search
