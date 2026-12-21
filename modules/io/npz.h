#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "common/packed.h"

namespace music_search {

struct Arrays {
  std::map<std::string, std::vector<float>> values;
  std::map<std::string, std::vector<int64_t>> integers;
  std::vector<uint16_t> half_frames;
  std::vector<PackedFrame> packed;
};

Arrays ReadNpz(const std::filesystem::path& path, bool load_views = true);
void WriteMetric(const std::filesystem::path& path, const std::vector<float>& mean,
                 const std::vector<float>& stddev, const std::vector<float>& weights);
void WritePacked(const std::filesystem::path& path, const std::vector<PackedFrame>& frames,
                 const std::vector<int64_t>& active);
void WriteBlocks(const std::filesystem::path& path, const std::vector<float>& frames,
                 const std::vector<int64_t>& active);
void WriteFeatures(const std::filesystem::path& path, const std::vector<float>& views,
                   int64_t frames, const std::vector<float>& queries,
                   const std::vector<int64_t>& offsets);

}  // namespace music_search
