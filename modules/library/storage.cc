#include "library/storage.h"

#include <fcntl.h>
#include <spdlog/spdlog.h>
#include <sys/file.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <set>
#include <stdexcept>
#include <utility>

#include "database/database.h"

namespace fs = std::filesystem;

namespace music_search {
namespace {

bool IsDigest(const std::string& name) {
  return name.size() == 64 && name.find_first_not_of("0123456789abcdef") == std::string::npos;
}

fs::path Next(const fs::path& directory) { return directory / "next.duckdb"; }

void CopySeedAudio(Database& db, const fs::path& root, const fs::path& audio, size_t expected) {
  const auto settings = db.Query("SELECT collection, audio_root FROM settings");
  if (settings.size() != 1 || (settings[0][0] != "covers80" && settings[0][0] != "folder"))
    throw std::runtime_error("Expected a Covers80 or folder database as the seed");
  const bool covers = settings[0][0] == "covers80";
  db.Query("ALTER TABLE recordings ADD COLUMN title VARCHAR");
  db.Query("UPDATE recordings SET title = works.title FROM works WHERE work_id = works.id");
  size_t missing = 0, copied = 0;
  for (const auto& row : db.Query("SELECT id, name, source_hash FROM recordings")) {
    Track track{row[0], row[1], {}};
    track.root = settings[0][1];
    track.covers80 = covers;
    const auto original = AudioPath(track, root);
    std::string name, hash = row[2];
    if (!original.empty()) {
      ++copied;
      hash = db.FileHash(original);
      if (!covers && hash != row[2]) throw std::runtime_error("Seed audio and index differ");
      name = hash + AudioExtension(original);
      const auto destination = audio / name;
      if (fs::is_symlink(destination)) throw std::runtime_error("Invalid managed audio path");
      if (!fs::exists(destination) || db.FileHash(destination) != hash) {
        auto temporary = audio / ("incoming" + AudioExtension(original));
        fs::remove(temporary);
        fs::copy_file(original, temporary);
        if (db.FileHash(temporary) != hash)
          throw std::runtime_error("Seed audio changed during copy");
        fs::rename(temporary, destination);
      }
    } else {
      ++missing;
    }
    db.Query("UPDATE recordings SET name = ?, source_hash = ? WHERE id = ?",
             {name, hash, track.id});
  }
  if (copied < expected)
    throw std::invalid_argument("Restore the original audio folder before resetting the library.");
  db.Query("ALTER TABLE settings ADD COLUMN seed_files INTEGER");
  db.Query("UPDATE settings SET collection = 'managed', audio_root = 'audio', seed_files = ?",
           {std::to_string(copied)});
  if (missing) spdlog::warn("{} seed recordings are searchable without playback", missing);
}

}  // namespace

std::string AudioExtension(const fs::path& file) {
  auto extension = file.extension().string();
  std::transform(extension.begin(), extension.end(), extension.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  if (extension != ".mp3" && extension != ".wav" && extension != ".flac" && extension != ".ogg")
    throw std::invalid_argument("Choose an MP3, WAV, FLAC or Ogg file.");
  return extension;
}

fs::path AudioPath(const Track& track, const fs::path& root) {
  const fs::path relative = track.name + (track.covers80 ? ".mp3" : "");
  if (relative.empty() || relative.is_absolute()) return {};
  const auto directory = root.empty() ? fs::path(track.root) : root;
  std::error_code error;
  auto base = fs::canonical(directory, error);
  if (error) return {};
  auto path = fs::canonical(base / relative, error);
  if (error || !fs::is_regular_file(path, error)) return {};
  auto local = path.lexically_relative(base);
  if (local.empty() || *local.begin() == "..") return {};
  return path;
}

Storage::Storage(fs::path directory, fs::path seed, fs::path root)
    : directory_(std::move(directory)), seed_(std::move(seed)), root_(std::move(root)) {
  if (directory_.empty() || fs::is_symlink(directory_))
    throw std::runtime_error("Choose a dedicated library directory");
  fs::create_directories(directory_);
  auto marker = directory_ / ".music-search";
  if (!fs::is_empty(directory_) && !fs::is_regular_file(marker))
    throw std::runtime_error("Refusing to use a nonempty directory without a library marker");
  if (fs::is_symlink(Audio()) || fs::is_symlink(Path()) ||
      fs::weakly_canonical(seed_).parent_path() == fs::canonical(directory_))
    throw std::runtime_error("Keep the seed separate from the managed library");
  lock_ = open(marker.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
  if (lock_ < 0 || flock(lock_, LOCK_EX | LOCK_NB) < 0) {
    if (lock_ >= 0) close(lock_);
    throw std::runtime_error("Managed library is in use or not writable");
  }
  try {
    fs::create_directories(Audio());
  } catch (...) {
    close(lock_);
    throw;
  }
}

Storage::~Storage() { close(lock_); }

fs::path Storage::Incoming(const std::string& extension) const {
  return Audio() / ("incoming" + extension);
}

Gallery Storage::PrepareReset(const std::string& encoder_hash) {
  if (!fs::is_regular_file(seed_) || fs::exists(seed_.string() + ".wal"))
    throw std::runtime_error("A complete, closed seed database is required");
  size_t expected = 0;
  if (fs::exists(Path())) {
    Database current(Path(), Database::Mode::kReadOnly);
    expected = std::stoull(current.Scalar("SELECT seed_files FROM settings"));
  }
  const auto next = Next(directory_);
  fs::remove(next);
  fs::remove(next.string() + ".wal");
  // Hold the seed's read lock while copying its checkpoint.
  Database source(seed_, Database::Mode::kReadOnly);
  fs::copy_file(seed_, next);
  Database db(next, Database::Mode::kManaged);
  db.Query("BEGIN TRANSACTION");
  CopySeedAudio(db, root_, Audio(), expected);
  Gallery gallery(LoadIndex(db, encoder_hash));
  if (gallery.tracks.empty()) throw std::runtime_error("Empty seed library");
  db.Query("COMMIT");
  db.Query("CHECKPOINT");
  return gallery;
}

void Storage::PublishReset() {
  if (fs::exists(Path().string() + ".wal") || fs::exists(Next(directory_).string() + ".wal"))
    throw std::runtime_error("Cannot replace an open library");
  fs::rename(Next(directory_), Path());
}

void Storage::Collect(const std::vector<Track>& tracks) const noexcept {
  // A crash can leave unreferenced audio before insertion or after deletion.
  try {
    std::set<std::string> keep;
    for (const auto& track : tracks) keep.insert(track.name);
    for (const auto& entry : fs::directory_iterator(Audio())) {
      const auto& path = entry.path();
      if (!entry.is_regular_file() || entry.is_symlink() || keep.count(path.filename().string()))
        continue;
      if (path.stem() != "incoming" && !IsDigest(path.stem().string())) continue;
      auto ext = path.extension();
      if (ext == ".mp3" || ext == ".flac" || ext == ".ogg" || ext == ".wav") fs::remove(path);
    }
    fs::remove(Next(directory_));
    fs::remove(Next(directory_).string() + ".wal");
  } catch (const std::exception& e) {
    spdlog::warn("Library cleanup deferred until the next update: {}", e.what());
  }
}

}  // namespace music_search
