#pragma once

#include <filesystem>
#include <vector>

namespace music_search {

class Encoder;
struct Track;
struct Audio;

std::vector<float> EncodeQueries(Encoder& encoder, const Audio& audio, const Track& track);

struct Metrics {
  int queries;
  int hits;
  double recall1;
  double recall5;
  double recall10;
  double mrr;
};

void EncodeCovers80(const std::filesystem::path& input, const std::filesystem::path& output,
                    const std::filesystem::path& model);
Metrics BenchmarkCovers80(const std::filesystem::path& index_path,
                          const std::filesystem::path& features,
                          const std::filesystem::path& output, const std::filesystem::path& model);

}  // namespace music_search
