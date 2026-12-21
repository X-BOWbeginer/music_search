#pragma once

#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "library/storage.h"

namespace music_search {

struct Upload {
  std::string name, content;
};

struct ImportResult {
  size_t added = 0, duplicates = 0;
  std::vector<std::string> errors;
};

struct LibraryStatus {
  size_t recordings, revision;
};

struct LibraryStats {
  size_t recordings, frames;
  uintmax_t database_bytes, audio_bytes;
};

class Library {
 public:
  Library(const std::filesystem::path& directory, const std::filesystem::path& seed,
          const std::filesystem::path& root, const std::filesystem::path& model);
  std::vector<Track> Tracks() const;
  LibraryStatus Status() const;
  std::optional<Track> FindTrack(const std::string& id) const;
  LibraryStats Stats() const;
  std::vector<Hit> Search(const Audio& audio);

  ImportResult Import(const std::vector<Upload>& uploads,
                      const std::function<void(size_t)>& progress);
  bool Rename(const std::string& id, std::string title, std::string artist);
  bool Remove(const std::string& id);
  void Reset();

 private:
  bool Add(Database& db, const Upload& file);
  void Commit(Database& db);
  void Collect();

  Storage storage_;
  const std::string encoder_hash_;
  SearchEngine engine_;
  size_t revision_ = 0;
  mutable std::mutex catalog_;
  std::mutex gpu_, writer_;
};

}  // namespace music_search
