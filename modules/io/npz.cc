#include "io/npz.h"

#include <archive.h>
#include <archive_entry.h>

#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>

#include "common/constants.h"

namespace music_search {
namespace {

// NPY v1.0 stores a two-byte little-endian header length after the signature.
constexpr std::array<unsigned char, 8> kNpyV1Signature{0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
constexpr size_t kPrefixSize = kNpyV1Signature.size() + 2;
constexpr size_t kHeaderSize = 128;

void Check(archive* file, bool ok) {
  if (!ok) {
    auto* error = archive_error_string(file);
    throw std::runtime_error(error ? error : "Invalid NPZ entry");
  }
}

void ReadBytes(archive* file, void* data, size_t bytes) {
  Check(file, archive_read_data(file, data, bytes) == static_cast<la_ssize_t>(bytes));
}

// Store little-endian arrays in row-major order.
template <class T>
void WriteArray(archive* file, std::string name, std::string shape, const T* data, size_t count) {
  std::string type = sizeof(T) == 1   ? "|u1"
                     : sizeof(T) == 2 ? "<f2"
                     : sizeof(T) == 4 ? "<f4"
                                      : "<i8";
  std::string header(kNpyV1Signature.begin(), kNpyV1Signature.end());
  header.push_back(static_cast<char>(kHeaderSize - kPrefixSize));
  header.push_back('\0');
  header += "{'descr': '" + type + "', 'fortran_order': False, 'shape': (" + shape + "), }";
  if (header.size() >= kHeaderSize) throw std::runtime_error("Array header too large");
  header.resize(kHeaderSize - 1, ' ');
  header += '\n';
  const size_t bytes = count * sizeof(T);
  std::unique_ptr<archive_entry, decltype(&archive_entry_free)> entry(archive_entry_new(),
                                                                      archive_entry_free);
  archive_entry_set_pathname(entry.get(), (name + ".npy").c_str());
  archive_entry_set_filetype(entry.get(), AE_IFREG);
  archive_entry_set_perm(entry.get(), 0644);
  archive_entry_set_size(entry.get(), header.size() + bytes);
  Check(file, archive_write_header(file, entry.get()) == ARCHIVE_OK);
  Check(file, archive_write_data(file, header.data(), header.size()) == kHeaderSize);
  Check(file, archive_write_data(file, data, bytes) == static_cast<la_ssize_t>(bytes));
  Check(file, archive_write_finish_entry(file) == ARCHIVE_OK);
}

}  // namespace

Arrays ReadNpz(const std::filesystem::path& path, bool load_views) {
  std::unique_ptr<archive, decltype(&archive_read_free)> handle(archive_read_new(),
                                                                archive_read_free);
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
    unsigned char prefix[kPrefixSize];
    ReadBytes(file, prefix, sizeof(prefix));
    Check(file, std::equal(kNpyV1Signature.begin(), kNpyV1Signature.end(), prefix));
    std::string header(prefix[8] + 256 * prefix[9], ' ');
    ReadBytes(file, header.data(), header.size());
    Check(file, header.find("'fortran_order': False") != std::string::npos);
    int64_t bytes = archive_entry_size(entry) - static_cast<int64_t>(kPrefixSize + header.size());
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
    } else if (key == "int4" && header.find("'|u1'") != std::string::npos) {
      Check(file, bytes % sizeof(PackedFrame) == 0);
      arrays.packed.resize(bytes / sizeof(PackedFrame));
      ReadBytes(file, arrays.packed.data(), bytes);
    } else {
      throw std::runtime_error("Unsupported dtype in " + path.string() + " " + key);
    }
  }
  Check(file, status == ARCHIVE_EOF);
  return arrays;
}

template <class Writer>
void WriteNpz(const std::filesystem::path& path, Writer write) {
  std::unique_ptr<archive, decltype(&archive_write_free)> handle(archive_write_new(),
                                                                 archive_write_free);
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
    const int64_t frames = kFrames;
    WriteArray(file, "query_frames", "", &frames, 1);
    if (!weights.empty()) WriteArray(file, "weights", "1024, 1024", weights.data(), weights.size());
  });
}

void WriteFeatures(const std::filesystem::path& path, const std::vector<float>& views,
                   int64_t frames, const std::vector<float>& queries,
                   const std::vector<int64_t>& offsets) {
  const auto blocks = std::to_string(views.size() / kElements);
  const auto crops = std::to_string(offsets.size());
  WriteNpz(path, [&](archive* file) {
    WriteArray(file, "views", blocks + ", " + std::to_string(kFrames) + ", 1024", views.data(),
               views.size());
    WriteArray(file, "frames", "", &frames, 1);
    WriteArray(file, "queries", crops + ", " + std::to_string(kFrames) + ", 1024", queries.data(),
               queries.size());
    WriteArray(file, "offsets", crops + ",", offsets.data(), offsets.size());
  });
}

void WritePacked(const std::filesystem::path& path, const std::vector<PackedFrame>& frames,
                 const std::vector<int64_t>& active) {
  WriteNpz(path, [&](archive* file) {
    WriteArray(
        file, "int4", std::to_string(frames.size()) + ", " + std::to_string(sizeof(PackedFrame)),
        reinterpret_cast<const uint8_t*>(frames.data()), frames.size() * sizeof(PackedFrame));
    WriteArray(file, "eligible", std::to_string(active.size()) + ",", active.data(), active.size());
  });
}

void WriteBlocks(const std::filesystem::path& path, const std::vector<float>& frames,
                 const std::vector<int64_t>& active) {
  auto half = std::make_unique<_Float16[]>(frames.size());
  for (size_t i = 0; i < frames.size(); ++i) half[i] = static_cast<_Float16>(frames[i]);
  WriteNpz(path, [&](archive* file) {
    WriteArray(
        file, "frames",
        std::to_string(frames.size() / kElements) + ", " + std::to_string(kFrames) + ", 1024",
        half.get(), frames.size());
    WriteArray(file, "eligible", std::to_string(active.size()) + ",", active.data(), active.size());
  });
}
}  // namespace music_search
