#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "retrieval/search.h"

namespace music_search {

// Owns only the managed directory. The seed and its source audio are read-only.
class Storage {
 public:
  Storage(std::filesystem::path directory, std::filesystem::path seed, std::filesystem::path root);
  ~Storage();
  Storage(const Storage&) = delete;
  Storage& operator=(const Storage&) = delete;

  std::filesystem::path Path() const { return directory_ / "music.duckdb"; }
  std::filesystem::path Audio() const { return directory_ / "audio"; }
  std::filesystem::path Incoming(const std::string& extension) const;
  Gallery PrepareReset(const std::string& encoder_hash);
  void PublishReset();
  void Collect(const std::vector<Track>& tracks) const noexcept;

 private:
  std::filesystem::path directory_, seed_, root_;
  int lock_ = -1;
};

std::string AudioExtension(const std::filesystem::path& file);
std::filesystem::path AudioPath(const Track& track, const std::filesystem::path& root = {});

}  // namespace music_search
