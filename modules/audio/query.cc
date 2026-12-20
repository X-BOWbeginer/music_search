#include <sndfile.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>

#include "audio/audio.h"
#include "common/constants.h"

namespace music_search {
namespace {

struct Buffer {
  std::string_view bytes;
  sf_count_t cursor = 0;

  static sf_count_t Size(void* data) { return static_cast<Buffer*>(data)->bytes.size(); }
  static sf_count_t Tell(void* data) { return static_cast<Buffer*>(data)->cursor; }
  static sf_count_t Seek(sf_count_t offset, int origin, void* data) {
    sf_count_t base = 0;
    if (origin == SEEK_END)
      base = Size(data);
    else if (origin == SEEK_CUR)
      base = Tell(data);
    else if (origin != SEEK_SET)
      return -1;
    if (offset < -base || offset > Size(data) - base) return -1;
    return static_cast<Buffer*>(data)->cursor = base + offset;
  }
  static sf_count_t Read(void* output, sf_count_t count, void* data) {
    auto& buffer = *static_cast<Buffer*>(data);
    count = std::min(count, Size(data) - buffer.cursor);
    if (count <= 0) return 0;
    std::memcpy(output, buffer.bytes.data() + buffer.cursor, count);
    buffer.cursor += count;
    return count;
  }
};

}  // namespace

Audio ReadQueryWav(std::string_view bytes) {
  if (bytes.size() < 44 || bytes.substr(0, 4) != "RIFF" || bytes.substr(8, 4) != "WAVE") {
    throw std::invalid_argument("Expected a five-second WAV clip");
  }
  Buffer buffer{bytes};
  SF_VIRTUAL_IO io{Buffer::Size, Buffer::Seek, Buffer::Read, nullptr, Buffer::Tell};
  SF_INFO info{};
  std::unique_ptr<SNDFILE, decltype(&sf_close)> file(sf_open_virtual(&io, SFM_READ, &info, &buffer),
                                                     sf_close);
  if (!file || (info.format & SF_FORMAT_TYPEMASK) != SF_FORMAT_WAV ||
      (info.format & SF_FORMAT_SUBMASK) != SF_FORMAT_PCM_16 || info.samplerate < 8000 ||
      info.samplerate > 192000 || info.channels != 1 || info.frames != kSeconds * info.samplerate) {
    throw std::invalid_argument("Use exactly five seconds of mono 16-bit PCM WAV");
  }
  Audio audio{info.samplerate, std::vector<float>(info.frames)};
  if (sf_readf_float(file.get(), audio.samples.data(), info.frames) != info.frames) {
    throw std::invalid_argument("Truncated WAV clip");
  }
  return audio;
}

}  // namespace music_search
