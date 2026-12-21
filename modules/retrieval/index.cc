#include "retrieval/index.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <map>
#include <stdexcept>

#include "common/constants.h"
#include "common/paths.h"
#include "cuda/gpu.h"
#include "database/database.h"
#include "io/npz.h"

namespace fs = std::filesystem;

namespace music_search {
namespace {

constexpr char kPipeline[] = "mert-l9-pool5-15hz-c-dense-int4-g64-v1";
constexpr char kEncoder[] = "2f5acd4a9c29e892886f7f002081b667ce416f959e0b6a990f2daedf485d8a50";

Metric LoadMetric(const fs::path& checkpoint) {
  auto arrays = ReadNpz(checkpoint);
  if (!arrays.integers.count("query_frames") ||
      arrays.integers.at("query_frames").at(0) != kFrames ||
      arrays.values.at("weights").size() != kDim * kDim)
    throw std::runtime_error("Expected a Pooling 5 Dense checkpoint");
  return {std::move(arrays.values.at("mean")), std::move(arrays.values.at("std")),
          std::move(arrays.values.at("weights"))};
}

std::string DisplayName(std::string name) {
  std::replace(name.begin(), name.end(), '_', ' ');
  bool first = true;
  for (auto& c : name) {
    if (first) c = std::toupper(static_cast<unsigned char>(c));
    first = c == ' ';
  }
  return name;
}

void InitSchema(Database& db, const Row& config) {
  db.Query(
      "CREATE TABLE IF NOT EXISTS settings(pipeline VARCHAR, method VARCHAR, "
      "metric_hash VARCHAR, encoder_hash VARCHAR, collection VARCHAR, audio_root VARCHAR)");
  auto existing = db.Query("SELECT * FROM settings");
  if (!existing.empty()) {
    if (existing.size() != 1 || existing.front() != config) {
      throw std::runtime_error(
          "Different library, model or pipeline. Choose a new --database path.");
    }
    return;
  }
  db.Query("CREATE TABLE works(id VARCHAR PRIMARY KEY, title VARCHAR NOT NULL)");
  db.Query(
      "CREATE TABLE recordings(id VARCHAR PRIMARY KEY, work_id VARCHAR NOT NULL, "
      "name VARCHAR NOT NULL, artist VARCHAR NOT NULL, duration DOUBLE NOT NULL, "
      "frame_count INTEGER NOT NULL, source_hash VARCHAR NOT NULL)");
  db.Query("CREATE TABLE embeddings(recording_id VARCHAR PRIMARY KEY, embedding BLOB NOT NULL)");
  db.Query("INSERT INTO settings VALUES (?, ?, ?, ?, ?, ?)", config);
}

}  // namespace

void RemoveRecording(Database& db, const std::string& id) {
  db.Query("DELETE FROM embeddings WHERE recording_id = ?", {id});
  db.Query("DELETE FROM recordings WHERE id = ?", {id});
}

void BuildIndex(const fs::path& path, const fs::path& checkpoint, const fs::path& features,
                const fs::path& model, std::vector<Track> tracks) {
  if (checkpoint.extension() != ".npz") throw std::invalid_argument("Expected a .npz checkpoint");
  if (path.extension() != ".duckdb") throw std::invalid_argument("Choose a .duckdb database path");
  if (fs::weakly_canonical(path) == fs::weakly_canonical(paths::kSeed) ||
      (fs::exists(path) && fs::exists(paths::kSeed) && fs::equivalent(path, paths::kSeed)))
    throw std::invalid_argument("The bundled Covers80 database is read-only");
  if (path.has_parent_path()) fs::create_directories(path.parent_path());
  Database db(path, Database::Mode::kReadWrite);
  const auto model_hash = db.FileHash(model);
  if (model_hash != kEncoder) throw std::runtime_error("Expected the pinned Pooling 5 encoder");
  db.Query("BEGIN TRANSACTION");
  const auto method = checkpoint == paths::kMetric ? "pool5_int4" : checkpoint.string();
  InitSchema(db,
             {kPipeline, method, db.FileHash(checkpoint), model_hash, "covers80", paths::kAudio});
  if (tracks.empty() || tracks.size() > 65535) throw std::runtime_error("Invalid track count");
  std::map<std::string, std::string> existing;
  for (const auto& row : db.Query("SELECT id, source_hash FROM recordings")) {
    existing.emplace(row[0], row[1]);
  }
  std::unique_ptr<SearchGpu> gpu;
  size_t encoded = 0;
  for (auto& track : tracks) {
    const auto audio_hash = db.FileHash(fs::path(track.root) / (track.name + ".mp3"));
    auto previous = existing.extract(track.id);
    if (!previous.empty() && previous.mapped() == audio_hash) continue;
    if (!gpu) gpu = std::make_unique<SearchGpu>(LoadMetric(checkpoint));
    if (!previous.empty()) RemoveRecording(db, track.id);

    const auto data = ReadNpz(features / (track.id + ".npz"));
    const auto frames = data.integers.at("frames").at(0);
    const auto& views = data.values.at("views");
    const auto name = fs::path(track.name);
    const auto work = track.id.substr(0, 2);
    track.title = DisplayName(name.parent_path().string());
    const auto file = name.filename().string();
    track.artist = DisplayName(file.substr(0, file.find('+')));
    track.duration = double(frames) / kFps;
    if (frames < kFrames || frames > INT_MAX / kFrames) {
      throw std::runtime_error("Invalid length for " + track.name);
    }
    db.Query("INSERT INTO works VALUES (?, ?) ON CONFLICT(id) DO UPDATE SET title = excluded.title",
             {work, track.title});
    db.Query("INSERT INTO recordings VALUES (?, ?, ?, ?, ?, ?, ?)",
             {track.id, work, track.name, track.artist, std::to_string(track.duration),
              std::to_string(frames), audio_hash});
    db.WriteFrames(track.id, gpu->Fuse(views, static_cast<int>(frames)));
    ++encoded;
    spdlog::debug("Indexed {} ({} frames)", track.name, frames);
  }
  if (!existing.empty()) throw std::runtime_error("Unexpected recordings in Covers80 database");
  auto total = db.Scalar("SELECT sum(frame_count) FROM recordings");
  if (std::stoll(total) > INT_MAX / kFrames) throw std::runtime_error("Library is too large");
  db.Query("COMMIT");
  spdlog::info("{} recordings, {} frames, {} updated, {} reused", tracks.size(), total, encoded,
               tracks.size() - encoded);
}

Index LoadIndex(const fs::path& path, const fs::path& model) {
  if (!fs::is_regular_file(path)) throw std::runtime_error("Missing database: " + path.string());
  Database db(path, Database::Mode::kReadOnly);
  return LoadIndex(db, db.FileHash(model));
}

Index LoadIndex(Database& db, const std::string& encoder_hash) {
  auto settings = db.Query(
      "SELECT pipeline, method, metric_hash, encoder_hash, collection, audio_root FROM settings");
  if (settings.size() != 1 || settings[0][0] != kPipeline || settings[0][3] != kEncoder)
    throw std::runtime_error("Unknown database format");
  const auto& config = settings[0];
  if (config[4] != "covers80" && config[4] != "managed")
    throw std::runtime_error("Unknown recording collection");
  const fs::path checkpoint = config[1] == "pool5_int4" ? paths::kMetric : config[1];
  if (checkpoint.extension() != ".npz" || db.FileHash(checkpoint) != config[2] ||
      encoder_hash != config[3]) {
    throw std::runtime_error(
        "Model mismatch. Choose the original files or rebuild in a new database.");
  }
  Index index;
  index.metric = LoadMetric(checkpoint);
  std::vector<std::string> ids;
  const bool managed = config[4] == "managed";
  const std::string title = managed ? "r.title" : "w.title";
  for (const auto& row :
       db.Query("SELECT r.id, r.name, " + title +
                ", r.artist, r.duration, r.frame_count, w.id "
                "FROM recordings r LEFT JOIN works w ON r.work_id = w.id ORDER BY r.id")) {
    if (row[6].empty()) throw std::runtime_error("Missing work for " + row[0]);
    Track track{row[0], row[1]};
    track.title = row[2];
    track.artist = row[3];
    track.duration = std::stod(row[4]);
    track.root = config[5];
    track.covers80 = config[4] == "covers80";
    const auto count = std::stoi(row[5]);
    if (count < kFrames || count > INT_MAX / kFrames - index.offsets.back() ||
        !std::isfinite(track.duration) || track.duration < kSeconds) {
      throw std::runtime_error("Invalid recording length");
    }
    ids.push_back(track.id);
    index.tracks.push_back(std::move(track));
    index.offsets.push_back(index.offsets.back() + count);
  }
  if (managed && !ids.empty()) SearchGpu::CheckCapacity(index.offsets.back());
  if (managed && ids.empty() && db.Scalar("SELECT count(*) FROM embeddings") == "0" &&
      db.Scalar("SELECT count(*) FROM recordings") == "0")
    return index;
  if (ids.empty() || ids.size() > 65535) throw std::runtime_error("Invalid library size");
  db.ReadFrames(ids, index.offsets, index.frames);
  return index;
}

}  // namespace music_search
