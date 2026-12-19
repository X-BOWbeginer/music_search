#include "catalog.h"

#include <archive.h>
#include <archive_entry.h>

#include <algorithm>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string_view>

#include "audio.h"

namespace music {
namespace {

std::string Field(std::istringstream& line) {
  std::string result;
  if (!std::getline(line, result, ',') || result.empty()) {
    throw std::runtime_error("Malformed Covers80 CSV");
  }
  return result;
}

void Check(archive* file, bool ok) {
  if (!ok) {
    auto* error = archive_error_string(file);
    throw std::runtime_error(error ? error : "Invalid NPZ entry");
  }
}

void ReadBytes(archive* file, void* data, size_t bytes) {
  Check(file, archive_read_data(file, data, bytes) == static_cast<la_ssize_t>(bytes));
}

// These files contain little-endian, C-contiguous NumPy v1 arrays only.
template <class T>
void WriteArray(archive* file, std::string name, std::string shape,
                const T* data, size_t count) {
  std::string type = sizeof(T) == 4 ? "<f4" : "<i8";
  std::string header("\x93NUMPY\x01\x00\x76\x00", 10);
  header += "{'descr': '" + type + "', 'fortran_order': False, 'shape': (" + shape + "), }";
  if (header.size() > 127) throw std::runtime_error("Array header too large");
  header.resize(127, ' ');
  header += '\n';
  const size_t bytes = count * sizeof(T);
  std::unique_ptr<archive_entry, decltype(&archive_entry_free)> entry(
      archive_entry_new(), archive_entry_free);
  archive_entry_set_pathname(entry.get(), (name + ".npy").c_str());
  archive_entry_set_filetype(entry.get(), AE_IFREG);
  archive_entry_set_perm(entry.get(), 0644);
  archive_entry_set_size(entry.get(), header.size() + bytes);
  Check(file, archive_write_header(file, entry.get()) == ARCHIVE_OK);
  Check(file, archive_write_data(file, header.data(), header.size()) == 128);
  Check(file, archive_write_data(file, data, bytes) == static_cast<la_ssize_t>(bytes));
  Check(file, archive_write_finish_entry(file) == ARCHIVE_OK);
}

}  // namespace

std::vector<Track> Catalog() {
  std::ifstream manifest("assets/covers80.csv"), grid("assets/queries.csv");
  std::string row;
  if (!std::getline(manifest, row) || !std::getline(grid, row)) {
    throw std::runtime_error("Run from the repository root with assets/ available");
  }
  std::map<std::string, Track> tracks;
  while (std::getline(manifest, row)) {
    std::istringstream line(row);
    std::string id = Field(line);
    Field(line);
    std::string name = Field(line);
    if (id.size() != 4 || id.find_first_not_of("0123456789_") != std::string::npos ||
        id[2] != '_' || (id[3] != '1' && id[3] != '2') || name[0] == '/' ||
        name.find("..") != std::string::npos ||
        !tracks.emplace(id, Track{id, name, {}}).second) {
      throw std::runtime_error("Invalid track in manifest");
    }
  }
  while (std::getline(grid, row)) {
    std::istringstream line(row);
    auto& offsets = tracks.at(Field(line)).offsets;
    if (std::stoul(Field(line)) != offsets.size()) throw std::runtime_error("Invalid region");
    offsets.push_back(std::stoll(Field(line)));
  }
  std::vector<Track> result;
  for (auto& [id, track] : tracks) {
    if (track.offsets.size() != 10) throw std::runtime_error("Incomplete query grid");
    result.push_back(std::move(track));
  }
  if (result.size() != 160) throw std::runtime_error("Incomplete Covers80 manifest");
  return result;
}

Arrays ReadNpz(const std::filesystem::path& path, bool load_views) {
  std::unique_ptr<archive, decltype(&archive_read_free)> handle(
      archive_read_new(), archive_read_free);
  auto* file = handle.get();
  archive_read_support_format_zip_seekable(file);
  if (archive_read_open_filename(file, path.c_str(), 65536) != ARCHIVE_OK) {
    throw std::runtime_error("Cannot open " + path.string());
  }
  Arrays arrays;
  archive_entry* entry;
  int status;
  while ((status = archive_read_next_header(file, &entry)) == ARCHIVE_OK) {
    std::string key = std::filesystem::path(archive_entry_pathname(entry)).stem();
    if ((!load_views && key == "views") || key == "sha256") continue;
    unsigned char prefix[10];
    ReadBytes(file, prefix, sizeof(prefix));
    Check(file, std::string_view(reinterpret_cast<char*>(prefix), 8) ==
                    std::string_view("\x93NUMPY\x01\x00", 8));
    std::string header(prefix[8] + 256 * prefix[9], ' ');
    ReadBytes(file, header.data(), header.size());
    Check(file, header.find("'fortran_order': False") != std::string::npos);
    int64_t bytes = archive_entry_size(entry) - 10 - static_cast<int64_t>(header.size());
    Check(file, bytes >= 0 && bytes < (1LL << 30));
    if (header.find("'<f4'") != std::string::npos) {
      Check(file, bytes % 4 == 0);
      auto& values = arrays.values[key];
      values.resize(bytes / 4);
      ReadBytes(file, values.data(), bytes);
    } else if (header.find("'<i8'") != std::string::npos) {
      Check(file, bytes % 8 == 0);
      auto& values = arrays.integers[key];
      values.resize(bytes / 8);
      ReadBytes(file, values.data(), bytes);
    } else if (key == "frames" && header.find("'<f2'") != std::string::npos) {
      Check(file, bytes % 2 == 0);
      arrays.half_frames.resize(bytes / 2);
      ReadBytes(file, arrays.half_frames.data(), bytes);
    } else if (key == "active" && header.find("'|b1'") != std::string::npos) {
      arrays.active.resize(bytes);
      ReadBytes(file, arrays.active.data(), bytes);
    } else {
      throw std::runtime_error("Unsupported dtype in " + path.string() + " " + key);
    }
  }
  Check(file, status == ARCHIVE_EOF);
  return arrays;
}

template <class Writer>
void WriteNpz(const std::filesystem::path& path, Writer write) {
  std::unique_ptr<archive, decltype(&archive_write_free)> handle(
      archive_write_new(), archive_write_free);
  auto* file = handle.get();
  const auto temp = path.string() + ".tmp";
  Check(file, archive_write_set_format_zip(file) == ARCHIVE_OK);
  Check(file, archive_write_zip_set_compression_store(file) == ARCHIVE_OK);
  Check(file, archive_write_open_filename(file, temp.c_str()) == ARCHIVE_OK);
  write(file);
  Check(file, archive_write_close(file) == ARCHIVE_OK);
  std::filesystem::rename(temp, path);
}

void WriteMetric(const std::filesystem::path& path, const std::vector<float>& mean,
                 const std::vector<float>& stddev, const std::vector<float>& weights) {
  WriteNpz(path, [&](archive* file) {
    WriteArray(file, "mean", "1024,", mean.data(), mean.size());
    WriteArray(file, "std", "1024,", stddev.data(), stddev.size());
    WriteArray(file, "weights", "1024, 1024", weights.data(), weights.size());
  });
}

void WriteFeatures(const std::filesystem::path& path, const std::vector<float>& views,
                   int64_t frames, const std::vector<float>& queries,
                   const std::vector<int64_t>& offsets) {
  const auto blocks = std::to_string(views.size() / kElements);
  const auto crops = std::to_string(offsets.size());
  WriteNpz(path, [&](archive* file) {
    WriteArray(file, "views", blocks + ", 25, 1024", views.data(), views.size());
    WriteArray(file, "frames", "", &frames, 1);
    WriteArray(file, "queries", crops + ", 25, 1024", queries.data(), queries.size());
    WriteArray(file, "offsets", crops + ",", offsets.data(), offsets.size());
  });
}

}  // namespace music
