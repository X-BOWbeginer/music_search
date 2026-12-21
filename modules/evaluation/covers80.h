#pragma once

#include <filesystem>

namespace music_search {

struct Metrics {
  int queries;
  int hits;
  double recall1;
  double recall5;
  double recall10;
  double mrr;
};

Metrics BenchmarkCovers80(const std::filesystem::path& index_path,
                          const std::filesystem::path& output);

}  // namespace music_search
