#include <chrono>
#include <filesystem>
#include <future>
#include <set>
#include <stdexcept>

#include "audio/audio.h"
#include "audio/encoder.h"
#include "common/constants.h"
#include "common/logging.h"
#include "common/paths.h"
#include "database/database.h"
#include "io/npz.h"
#include "training/train.h"

namespace fs = std::filesystem;

namespace music_search {
namespace {

bool Active(const float* samples) {
  constexpr int kBin = kRate / 2;
  int active = 0;
  for (int i = 0; i < 2 * kSeconds; ++i) {
    double energy = 0;
    for (int j = 0; j < kBin; ++j) {
      const double value = samples[i * kBin + j];
      energy += value * value;
    }
    if (energy > kBin * 0.003 * 0.003) ++active;
  }
  return active >= 8;
}

void Prepare(const fs::path& corpus) {
  constexpr int kBlock = kSeconds * kRate;
  const fs::path output = paths::kShsRaw;
  fs::create_directories(output);
  std::set<std::string> expected;
  for (const auto& track : ShsCatalog()) {
    if (!fs::exists(output / (track.key + ".npz"))) expected.insert(track.key);
  }
  if (expected.empty()) {
    spdlog::info("All SHS recordings are already encoded");
    return;
  }
  std::set<fs::path> shards;
  for (const auto& entry : fs::directory_iterator(corpus)) {
    if (entry.path().extension() == ".parquet") shards.insert(entry.path());
  }
  Database db(":memory:", Database::Mode::kReadWrite);
  Encoder encoder(paths::kEncoder);
  auto start = std::chrono::steady_clock::now();
  int blocks = 0, eligible = 0, completed = 0;
  for (const auto& shard : shards) {
    if (expected.empty()) break;
    auto rows = db.AudioShard(shard, expected);
    std::future<Audio> pending;
    std::string current;
    auto encode = [&] {
      if (!pending.valid()) return;
      auto audio = pending.get();
      int count = audio.samples.size() / kBlock;
      std::vector<float> frames(size_t(count) * kElements);
      std::vector<int64_t> active;
      for (int i = 0; i < count; ++i) {
        auto offset = size_t(i) * kBlock;
        if (Active(audio.samples.data() + offset)) active.push_back(i);
        encoder.Query(audio, offset, frames.data() + size_t(i) * kElements);
      }
      if (active.empty()) throw std::runtime_error("No active block for " + current);
      WriteBlocks(output / (current + ".npz"), frames, active);
      blocks += count;
      eligible += active.size();
      ++completed;
      if (completed == 1 || completed % 10 == 0) {
        double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        spdlog::info("{} tracks, {} blocks, {} eligible, {:.2f} s", completed, blocks, eligible,
                     seconds);
      }
    };
    for (auto& row : rows) {
      if (!expected.erase(row[0])) continue;
      auto next = std::async(std::launch::async, DecodeM4a, std::move(row[1]));
      encode();
      pending = std::move(next);
      current = row[0];
    }
    encode();
  }
  if (!expected.empty()) throw std::runtime_error("Missing SHS key " + *expected.begin());
  spdlog::info("Encoded {} SHS recordings", completed);
}

}  // namespace
}  // namespace music_search

int main(int argc, char** argv) try {
  music_search::InitLogging();
  if (argc != 2) throw std::invalid_argument("Usage: music_search_prepare SHS_PARQUET_DIRECTORY");
  music_search::Prepare(argv[1]);
  return 0;
} catch (const std::exception& e) {
  spdlog::error("{}", e.what());
  return 1;
}
