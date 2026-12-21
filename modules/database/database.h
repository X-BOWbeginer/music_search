#pragma once

#include <duckdb.h>

#include <filesystem>
#include <set>
#include <string>
#include <vector>

#include "common/packed.h"

namespace music_search {

using Row = std::vector<std::string>;

class Database {
 public:
  enum class Mode { kReadOnly, kReadWrite, kManaged };
  Database(const std::filesystem::path& path, Mode mode);
  ~Database();
  Database(const Database&) = delete;
  Database& operator=(const Database&) = delete;

  std::vector<Row> Query(const std::string& sql, const Row& params = {});
  std::string Scalar(const std::string& sql, const Row& params = {});
  std::string FileHash(const std::filesystem::path& path);
  std::vector<Row> AudioShard(const std::filesystem::path& path, const std::set<std::string>& ids);
  void WriteFrames(const std::string& id, const std::vector<PackedFrame>& frames);
  void ReadFrames(const std::vector<std::string>& ids, const std::vector<int>& offsets,
                  std::vector<PackedFrame>& frames);

 private:
  duckdb_database database_ = nullptr;
  duckdb_connection connection_ = nullptr;
};

}  // namespace music_search
