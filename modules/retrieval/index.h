#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "common/metric.h"
#include "common/packed.h"
#include "io/catalog.h"

namespace music_search {

class Database;

struct Index {
  Metric metric;
  std::vector<Track> tracks;
  std::vector<int> offsets{0};
  std::vector<PackedFrame> frames;
};

void BuildIndex(const std::filesystem::path& path, const std::string& method,
                const std::filesystem::path& features, const std::filesystem::path& folder,
                const std::filesystem::path& model, bool prune = false);
void RemoveRecording(Database& db, const std::string& id);
Index LoadIndex(Database& db, const std::string& encoder_hash);
Index LoadIndex(const std::filesystem::path& path, const std::filesystem::path& model = {});

}  // namespace music_search
