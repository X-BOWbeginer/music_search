#include "retrieval/index.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>

#include "audio/encoder.h"
#include "common/constants.h"
#include "cuda/gpu.h"
#include "database/database.h"
#include "io/npz.h"

namespace fs = std::filesystem;

namespace music_search {
namespace {

constexpr char kPipeline[] = "mert-l9-24k-5s-5hz-c-v1";
constexpr char kOriginalEncoder[] =
    "afb783a9691f6151d5c5bd4f10d1ab4327ce3f875a6596c89327ddfe6d9487ba";

fs::path MetricPath(const std::string& method) {
  static const std::set<std::string> supported = {"rank_filtered", "rank_all",    "frozen",
                                                  "frozen_all",    "C-L9",        "residual",
                                                  "full_shs",      "contrastive", "triplet"};
  if (fs::path(method).extension() == ".npz") return method;
  if (!supported.count(method)) throw std::invalid_argument("Unknown method " + method);
  if (method == "C-L9") return "assets/covers_dev.npz";
  auto name = method;
  if (method == "frozen") name = "rank_filtered";
  if (method == "frozen_all") name = "rank_all";
  return "models/" + name + ".npz";
}

Metric LoadMetric(const std::string& method) {
  auto arrays = ReadNpz(MetricPath(method));
  Metric metric{arrays.values.at("mean"), arrays.values.at("std"), {}};
  if (method != "frozen" && method != "frozen_all" && method != "C-L9") {
    metric.weights = std::move(arrays.values.at("weights"));
  }
  return metric;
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

std::vector<Track> Scan(Database& db, const fs::path& folder) {
  std::vector<Track> tracks;
  for (const auto& entry : fs::recursive_directory_iterator(folder)) {
    if (!entry.is_regular_file() || entry.is_symlink()) continue;
    std::string ext = entry.path().extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    if (ext == ".wav" || ext == ".flac" || ext == ".mp3" || ext == ".ogg") {
      auto name = entry.path().lexically_relative(folder).generic_string();
      auto id = db.Scalar("SELECT sha256(CAST(? AS VARCHAR))", {name});
      tracks.push_back({id, name, {}});
    }
  }
  return tracks;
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
  db.Query(
      "CREATE TABLE embeddings(recording_id VARCHAR NOT NULL, frame_index INTEGER NOT NULL, "
      "embedding FLOAT[1024] NOT NULL)");
  db.Query("INSERT INTO settings VALUES (?, ?, ?, ?, ?, ?)", config);
}

}  // namespace

void RemoveRecording(Database& db, const std::string& id) {
  db.Query("DELETE FROM embeddings WHERE recording_id = ?", {id});
  db.Query("DELETE FROM recordings WHERE id = ?", {id});
}

void BuildIndex(const fs::path& path, const std::string& method, const fs::path& features,
                const fs::path& folder, const fs::path& model, bool prune) {
  if (path.extension() != ".duckdb") throw std::invalid_argument("Choose a .duckdb database path");
  if (path.has_parent_path()) fs::create_directories(path.parent_path());
  Database db(path, Database::Mode::kReadWrite);
  const bool covers = folder.empty();
  auto root = covers ? fs::path("data/audio/coversongs/covers32k") : folder.lexically_normal();
  if (root.has_relative_path() && root.filename().empty()) root = root.parent_path();
  const auto model_hash = covers && features.lexically_normal() == "data/covers"
                              ? std::string(kOriginalEncoder)
                              : db.FileHash(model);
  db.Query("BEGIN TRANSACTION");
  InitSchema(db, {kPipeline, method, db.FileHash(MetricPath(method)), model_hash,
                  covers ? "covers80" : "folder", root.string()});
  auto tracks = covers ? Catalog() : Scan(db, folder);
  if (tracks.empty() || tracks.size() > 65535) throw std::runtime_error("Invalid track count");
  std::map<std::string, std::string> existing;
  for (const auto& row : db.Query("SELECT id, source_hash FROM recordings")) {
    existing.emplace(row[0], row[1]);
  }
  std::unique_ptr<SearchGpu> gpu;
  std::unique_ptr<Encoder> encoder;
  size_t encoded = 0;
  for (auto& track : tracks) {
    auto source = covers ? features / (track.id + ".npz") : folder / track.name;
    auto hash = db.FileHash(source);
    auto previous = existing.extract(track.id);
    if (!previous.empty() && previous.mapped() == hash) continue;
    if (!gpu) gpu = std::make_unique<SearchGpu>(LoadMetric(method));
    if (!previous.empty()) RemoveRecording(db, track.id);

    std::vector<float> views;
    int64_t frames;
    auto work = track.id;
    if (covers) {
      auto data = ReadNpz(source);
      frames = data.integers.at("frames").at(0);
      views = std::move(data.values.at("views"));
      auto name = fs::path(track.name);
      work = track.id.substr(0, 2);
      track.title = DisplayName(name.parent_path().string());
      auto file = name.filename().string();
      track.artist = DisplayName(file.substr(0, file.find('+')));
      track.duration = double(frames) / kFps;
    } else {
      auto audio = ReadAudio(source);
      frames = static_cast<int64_t>(audio.samples.size()) * kFps / audio.rate;
      if (!encoder) encoder = std::make_unique<Encoder>(model);
      views = encoder->Views(audio);
      track.title = audio.title.empty() ? source.stem().string() : audio.title;
      track.artist = audio.artist;
      track.duration = double(audio.samples.size()) / audio.rate;
    }
    if (frames < kFrames || frames > INT_MAX / kFrames) {
      throw std::runtime_error("Invalid length for " + track.name);
    }
    db.Query("INSERT INTO works VALUES (?, ?) ON CONFLICT(id) DO UPDATE SET title = excluded.title",
             {work, track.title});
    db.Query("INSERT INTO recordings VALUES (?, ?, ?, ?, ?, ?, ?)",
             {track.id, work, track.name, track.artist, std::to_string(track.duration),
              std::to_string(frames), hash});
    db.WriteFrames(track.id, gpu->Fuse(views, static_cast<int>(frames)));
    ++encoded;
    spdlog::debug("Indexed {} ({} frames)", track.name, frames);
  }
  if (!existing.empty() && !prune) {
    throw std::runtime_error(
        "Missing recordings. Check the source folder or pass --prune to remove them.");
  }
  for (const auto& [id, hash] : existing) RemoveRecording(db, id);
  db.Query("DELETE FROM works WHERE id NOT IN (SELECT work_id FROM recordings)");
  auto total = db.Scalar("SELECT sum(frame_count) FROM recordings");
  if (std::stoll(total) > INT_MAX / kFrames) throw std::runtime_error("Library is too large");
  db.Query("COMMIT");
  spdlog::info("{} recordings, {} frames, {} updated, {} reused, {} removed", tracks.size(), total,
               encoded, tracks.size() - encoded, existing.size());
}

Index LoadIndex(const fs::path& path, const fs::path& model) {
  if (!fs::is_regular_file(path))
    throw std::runtime_error("Build the database first: " + path.string());
  Database db(path, Database::Mode::kReadOnly);
  return LoadIndex(db, model.empty() ? std::string{} : db.FileHash(model));
}

Index LoadIndex(Database& db, const std::string& encoder_hash) {
  auto settings = db.Query(
      "SELECT pipeline, method, metric_hash, encoder_hash, collection, audio_root FROM settings");
  if (settings.size() != 1 || settings[0][0] != kPipeline)
    throw std::runtime_error("Unknown database format");
  const auto& config = settings[0];
  if (db.FileHash(MetricPath(config[1])) != config[2] ||
      (!encoder_hash.empty() && encoder_hash != config[3])) {
    throw std::runtime_error(
        "Model mismatch. Choose the original files or rebuild in a new database.");
  }
  Index index;
  index.metric = LoadMetric(config[1]);
  std::vector<std::string> ids;
  const bool managed = config[4] == "managed";
  const std::string title = managed ? "r.title" : "w.title";
  const std::string order = config[4] == "folder" ? "r.name, r.id" : "r.id";
  for (const auto& row :
       db.Query("SELECT r.id, r.name, " + title +
                ", r.artist, r.duration, r.frame_count, w.id "
                "FROM recordings r LEFT JOIN works w ON r.work_id = w.id ORDER BY " +
                order)) {
    if (row[6].empty()) throw std::runtime_error("Missing work for " + row[0]);
    Track track{row[0], row[1], {}};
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
