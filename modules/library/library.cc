#include "library/library.h"

#include <algorithm>
#include <fstream>
#include <set>
#include <stdexcept>
#include <utility>

#include "common/constants.h"
#include "database/database.h"

namespace fs = std::filesystem;

namespace music_search {
namespace {

std::string Label(const std::string& text) {
  if (text.size() > 512 || text.find('\0') != std::string::npos)
    throw std::invalid_argument("Use a title and artist of up to 512 bytes each.");
  const auto begin = text.find_first_not_of(" \n\r\t");
  if (begin == std::string::npos) return {};
  return text.substr(begin, text.find_last_not_of(" \n\r\t") - begin + 1);
}

void SetRoot(Gallery& gallery, const fs::path& root) {
  for (auto& track : gallery.tracks) track.root = root.string();
}

}  // namespace

Library::Library(const fs::path& directory, const fs::path& seed, const fs::path& root,
                 const fs::path& model)
    : storage_(directory, seed, root),
      // Every refresh must match the encoder held by this process.
      encoder_hash_(Database(":memory:", Database::Mode::kReadWrite).FileHash(model)),
      engine_(model) {
  if (!fs::exists(storage_.Path())) {
    Reset();
    return;
  }
  // Open read-write to recover any committed WAL entries after an interrupted run.
  Database db(storage_.Path(), Database::Mode::kManaged);
  if (db.Scalar("SELECT collection FROM settings") != "managed")
    throw std::runtime_error("Unexpected database in library directory");
  Gallery gallery(LoadIndex(db, encoder_hash_));
  SetRoot(gallery, storage_.Audio());
  engine_.Replace(std::move(gallery));
  Collect();
}

std::vector<Track> Library::Tracks() const {
  std::lock_guard lock(catalog_);
  return engine_.Tracks();
}

LibraryStatus Library::Status() const {
  std::lock_guard lock(catalog_);
  return {engine_.Tracks().size(), revision_};
}

std::optional<Track> Library::FindTrack(const std::string& id) const {
  std::lock_guard lock(catalog_);
  const auto& tracks = engine_.Tracks();
  auto it =
      std::lower_bound(tracks.begin(), tracks.end(), id,
                       [](const Track& track, const std::string& key) { return track.id < key; });
  if (it == tracks.end() || it->id != id) return std::nullopt;
  return *it;
}

LibraryStats Library::Stats() const {
  std::lock_guard lock(catalog_);
  std::set<std::string> counted;
  uintmax_t bytes = 0;
  for (const auto& track : engine_.Tracks()) {
    if (!counted.insert(track.name).second) continue;
    auto file = AudioPath(track);
    std::error_code error;
    const auto size = fs::file_size(file, error);
    if (!error) bytes += size;
  }
  return {engine_.Tracks().size(), size_t(engine_.Frames()), fs::file_size(storage_.Path()), bytes};
}

std::vector<Hit> Library::Search(const Audio& audio) {
  std::lock_guard lock(gpu_);
  return engine_.Search(audio, 10);
}

void Library::Collect() { storage_.Collect(engine_.Tracks()); }

void Library::Reset() {
  std::lock_guard write(writer_);
  try {
    auto gallery = storage_.PrepareReset(encoder_hash_);
    SetRoot(gallery, storage_.Audio());
    std::scoped_lock lock(gpu_, catalog_);
    storage_.PublishReset();
    engine_.Replace(std::move(gallery));
    ++revision_;
  } catch (...) {
    Collect();
    throw;
  }
  Collect();
}

void Library::Commit(Database& db) {
  // Build from this transaction. A load or GPU allocation failure leaves the live view intact.
  Gallery gallery(LoadIndex(db, encoder_hash_));
  SetRoot(gallery, storage_.Audio());
  std::scoped_lock lock(gpu_, catalog_);
  db.Query("COMMIT");
  engine_.Replace(std::move(gallery));
  ++revision_;
}

bool Library::Add(Database& db, const Upload& file) {
  const auto extension = AudioExtension(file.name);
  const auto temporary = storage_.Incoming(extension);
  fs::remove(temporary);
  std::ofstream output(temporary, std::ios::binary);
  output.exceptions(std::ios::failbit | std::ios::badbit);
  output.write(file.content.data(), file.content.size());
  output.close();
  const auto hash = db.FileHash(temporary);
  if (!db.Query("SELECT id FROM recordings WHERE source_hash = ?", {hash}).empty()) return false;
  auto audio = ReadUpload(temporary);
  auto title = Label(audio.title);
  if (title.empty()) title = Label(fs::path(file.name).stem().string());
  if (title.empty()) title = "Untitled";
  auto artist = Label(audio.artist);
  const auto id = "u_" + hash;
  const auto name = hash + extension;
  std::vector<PackedFrame> frames;
  {
    std::lock_guard lock(gpu_);
    frames = engine_.Encode(audio);
  }
  fs::rename(temporary, storage_.Audio() / name);
  db.Query("INSERT INTO works VALUES (?, ?)", {id, title});
  db.Query(
      "INSERT INTO recordings (id, work_id, name, artist, duration, frame_count, source_hash, "
      "title) "
      "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
      {id, id, name, artist, std::to_string(double(audio.samples.size()) / audio.rate),
       std::to_string(frames.size()), hash, title});
  db.WriteFrames(id, frames);
  return true;
}

ImportResult Library::Import(const std::vector<Upload>& uploads,
                             const std::function<void(size_t)>& progress) {
  std::lock_guard write(writer_);
  ImportResult result;
  try {
    Database db(storage_.Path(), Database::Mode::kManaged);
    db.Query("BEGIN TRANSACTION");
    for (size_t i = 0; i < uploads.size(); ++i) {
      try {
        if (Add(db, uploads[i]))
          ++result.added;
        else
          ++result.duplicates;
      } catch (const std::invalid_argument& error) {
        result.errors.emplace_back(uploads[i].name + " — " + error.what());
      }
      progress(i + 1);
    }
    if (result.added) Commit(db);
  } catch (...) {
    Collect();
    throw;
  }
  Collect();
  return result;
}

bool Library::Rename(const std::string& id, std::string title, std::string artist) {
  title = Label(title);
  artist = Label(artist);
  if (title.empty()) throw std::invalid_argument("Enter a recording title.");
  std::lock_guard write(writer_);
  Database db(storage_.Path(), Database::Mode::kManaged);
  std::scoped_lock lock(gpu_, catalog_);
  if (db.Query("UPDATE recordings SET title = ?, artist = ? WHERE id = ? RETURNING id",
               {title, artist, id})
          .empty())
    return false;
  engine_.Rename(id, std::move(title), std::move(artist));
  ++revision_;
  return true;
}

bool Library::Remove(const std::string& id) {
  std::lock_guard write(writer_);
  Database db(storage_.Path(), Database::Mode::kManaged);
  if (db.Query("SELECT id FROM recordings WHERE id = ?", {id}).empty()) return false;
  db.Query("BEGIN TRANSACTION");
  RemoveRecording(db, id);
  db.Query("DELETE FROM works WHERE id NOT IN (SELECT work_id FROM recordings)");
  Commit(db);
  Collect();
  return true;
}

}  // namespace music_search
