#include "audio/audio.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avstring.h>
#include <libavutil/file.h>
#include <libswresample/swresample.h>
}

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>

#include "common/constants.h"

namespace music_search {
namespace {

enum class Source { kFile, kUpload, kQuery, kTraining, kPreview };

struct Format {
  std::string_view extension;
  const char* demuxer;
  const char* mime;
};

const Format* FindFormat(std::string_view extension) {
  static constexpr Format formats[] = {
      {".mp3", "mp3", "audio/mpeg"},       {".wav", "wav", "audio/wav"},
      {".flac", "flac", "audio/flac"},     {".ogg", "ogg", "audio/ogg"},
      {".oga", "ogg", "audio/ogg"},        {".opus", "ogg", "audio/ogg"},
      {".m4a", "mov", "audio/mp4"},        {".aac", "aac", "audio/aac"},
      {".webm", "matroska", "audio/webm"}, {".aif", "aiff", "audio/aiff"},
      {".aiff", "aiff", "audio/aiff"},
  };
  for (const auto& format : formats) {
    if (extension == format.extension) return &format;
  }
  return nullptr;
}

void Check(int result) {
  if (result < 0) {
    char text[AV_ERROR_MAX_STRING_SIZE];
    av_strerror(result, text, sizeof(text));
    throw std::runtime_error(std::string("FFmpeg: ") + text);
  }
}

// The MP4 sample table can follow the audio. Provide seekable, in-memory input.
struct Input {
  std::string_view bytes;
  int64_t offset = 0;

  static int Read(void* user, uint8_t* out, int requested) {
    auto& input = *static_cast<Input*>(user);
    size_t n = std::min<size_t>(requested, input.bytes.size() - input.offset);
    if (!n) return AVERROR_EOF;
    std::memcpy(out, input.bytes.data() + input.offset, n);
    input.offset += n;
    return static_cast<int>(n);
  }

  static int64_t Seek(void* user, int64_t count, int whence) {
    auto& input = *static_cast<Input*>(user);
    int64_t size = input.bytes.size();
    whence &= ~AVSEEK_FORCE;
    if (whence == AVSEEK_SIZE) return size;
    if (whence != SEEK_SET && whence != SEEK_CUR && whence != SEEK_END) return AVERROR(EINVAL);
    const int64_t base = whence == SEEK_END ? size : whence == SEEK_CUR ? input.offset : 0;
    if (count < -base || count > size - base) return AVERROR(EINVAL);
    return input.offset = base + count;
  }
};

struct MappedFile {
  uint8_t* data = nullptr;
  size_t size = 0;

  explicit MappedFile(const std::filesystem::path& path) {
    Check(av_file_map(path.c_str(), &data, &size, 0, nullptr));
  }
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  ~MappedFile() { av_file_unmap(data, size); }
};

struct Decoder {
  AVIOContext* io = nullptr;
  AVFormatContext* format = avformat_alloc_context();
  AVCodecContext* codec = nullptr;
  AVFrame* frame = av_frame_alloc();
  AVPacket* packet = av_packet_alloc();

  Decoder() = default;
  Decoder(const Decoder&) = delete;
  Decoder& operator=(const Decoder&) = delete;
  ~Decoder() {
    av_packet_free(&packet);
    av_frame_free(&frame);
    avcodec_free_context(&codec);
    avformat_close_input(&format);
    if (io) av_freep(&io->buffer);
    avio_context_free(&io);
  }

  int Open(Input& input) {
    // The sample count comes from decoding, not the MP3 bitrate estimate.
    static std::once_flag log_setup;
    std::call_once(log_setup, [] { av_log_set_level(AV_LOG_ERROR); });
    if (!format || !frame || !packet) throw std::bad_alloc();
    constexpr int kBuffer = 32768;
    auto* buffer = static_cast<uint8_t*>(av_malloc(kBuffer));
    if (!buffer) throw std::bad_alloc();
    io = avio_alloc_context(buffer, kBuffer, 0, &input, Input::Read, nullptr, Input::Seek);
    if (!io) {
      av_free(buffer);
      throw std::bad_alloc();
    }
    format->pb = io;
    Check(avformat_open_input(&format, nullptr, nullptr, nullptr));
    Check(avformat_find_stream_info(format, nullptr));
    const AVCodec* decoder = nullptr;
    int stream = av_find_best_stream(format, AVMEDIA_TYPE_AUDIO, -1, -1, &decoder, 0);
    Check(stream);
    codec = avcodec_alloc_context3(decoder);
    if (!codec) throw std::bad_alloc();
    Check(avcodec_parameters_to_context(codec, format->streams[stream]->codecpar));
    codec->pkt_timebase = format->streams[stream]->time_base;
    Check(avcodec_open2(codec, decoder, nullptr));
    return stream;
  }
};

class MonoConverter {
 public:
  MonoConverter() = default;
  MonoConverter(const MonoConverter&) = delete;
  MonoConverter& operator=(const MonoConverter&) = delete;
  ~MonoConverter() { swr_free(&context_); }

  void Init(const AVChannelLayout& layout, AVSampleFormat format, int rate, int output_rate,
            bool average_channels) {
    AVChannelLayout mono = AV_CHANNEL_LAYOUT_MONO;
    Check(swr_alloc_set_opts2(&context_, &mono, AV_SAMPLE_FMT_FLT, output_rate, &layout, format,
                              rate, 0, nullptr));
    if (average_channels && layout.nb_channels > 1) {
      // Match the browser's equal-weight downmix, including multichannel audio.
      std::vector<double> weights(layout.nb_channels, 1.0 / layout.nb_channels);
      Check(swr_set_matrix(context_, weights.data(), layout.nb_channels));
    }
    Check(swr_init(context_));
  }

  int Append(const uint8_t* const* data, int count, std::vector<float>& output) {
    const int capacity = swr_get_out_samples(context_, count);
    Check(capacity);
    const auto start = output.size();
    output.resize(start + capacity);
    auto* out = reinterpret_cast<uint8_t*>(output.data() + start);
    int n = swr_convert(context_, &out, capacity, data, count);
    Check(n);
    output.resize(start + n);
    return n;
  }

  void Finish(std::vector<float>& output) {
    while (Append(nullptr, 0, output)) {
    }
  }

 private:
  SwrContext* context_ = nullptr;
};

std::string Tag(const AVFormatContext& format, int stream, const char* name) {
  for (auto* metadata : {format.metadata, format.streams[stream]->metadata}) {
    if (auto* entry = av_dict_get(metadata, name, nullptr, 0)) return entry->value;
  }
  return {};
}

void ValidateUpload(const Decoder& d, std::string_view extension) {
  const auto* expected = FindFormat(extension);
  const auto codec = d.codec->codec_id;
  if (!expected || !av_match_name(expected->demuxer, d.format->iformat->name) ||
      (extension == ".opus" && codec != AV_CODEC_ID_OPUS) ||
      (extension == ".webm" && codec != AV_CODEC_ID_OPUS && codec != AV_CODEC_ID_VORBIS) ||
      (extension == ".m4a" && codec != AV_CODEC_ID_AAC && codec != AV_CODEC_ID_ALAC)) {
    throw std::invalid_argument("The file extension does not match the audio format.");
  }
  for (unsigned i = 0; i < d.format->nb_streams; ++i) {
    const auto* stream = d.format->streams[i];
    if (stream->codecpar->codec_type == AVMEDIA_TYPE_VIDEO &&
        !(stream->disposition & AV_DISPOSITION_ATTACHED_PIC)) {
      throw std::invalid_argument("Select an audio recording without video.");
    }
  }
  if (d.codec->sample_rate < 8000 || d.codec->sample_rate > 96000 ||
      d.codec->ch_layout.nb_channels > 8) {
    throw std::invalid_argument("Use audio at 8–96 kHz with at most eight channels.");
  }
}

constexpr char kBadQuery[] = "Use exactly five seconds of mono 16-bit PCM WAV";
constexpr size_t kMaxSeconds = 15 * 60;
constexpr char kBadLength[] = "Use 5 seconds to 15 minutes of audio.";

Audio Decode(std::string_view bytes, Source source, double start = -1,
             std::string_view extension = {}) {
  if (bytes.empty()) throw std::runtime_error("Empty recording");
  Input input{bytes};
  Decoder d;
  const int stream = d.Open(input);
  const auto& codec = *d.codec;
  const int rate = codec.sample_rate;
  const int channels = codec.ch_layout.nb_channels;
  if (rate <= 0 || channels <= 0) throw std::runtime_error("Invalid audio format");
  if (source == Source::kUpload) ValidateUpload(d, extension);
  if (source == Source::kQuery &&
      (codec.codec_id != AV_CODEC_ID_PCM_S16LE || channels != 1 || rate < 8000 || rate > 192000 ||
       !av_match_name("wav", d.format->iformat->name))) {
    throw std::invalid_argument(kBadQuery);
  }
  const bool training = source == Source::kTraining;
  Audio audio{training || source == Source::kPreview ? kRate : rate, {}};
  audio.title = Tag(*d.format, stream, "title");
  audio.artist = Tag(*d.format, stream, "artist");
  if (audio.artist.empty()) audio.artist = Tag(*d.format, stream, "author");
  MonoConverter converter;
  converter.Init(codec.ch_layout, codec.sample_fmt, rate, audio.rate, !training);

  // Query offsets refer to the original sample rate. Resample only after cropping.
  const size_t length = size_t{kSeconds} * rate;
  const bool crop = start != -1;
  if (crop && (!std::isfinite(start) || start < 0 || start > double(INT64_MAX / rate - kSeconds)))
    throw std::runtime_error("Invalid query start");
  size_t skip_left = crop ? std::llround(start * rate) : 0;
  // AAC packets can include padding after the end of the M4A edit list.
  const auto* track = d.format->streams[stream];
  const bool trim = !training && codec.codec_id == AV_CODEC_ID_AAC &&
                    av_match_name("mov", d.format->iformat->name) && track->duration > 0;
  const size_t duration =
      trim ? av_rescale_q(track->duration, track->time_base, {1, audio.rate}) : 0;
  const size_t padding = trim ? av_rescale_rnd(2048, audio.rate, rate, AV_ROUND_UP) : 0;
  if (crop && duration && skip_left + length > duration)
    throw std::runtime_error("Need five seconds of audio");
  std::vector<float> samples;
  auto decode_packet = [&](AVPacket* packet) {
    Check(avcodec_send_packet(d.codec, packet));
    while (true) {
      int status = avcodec_receive_frame(d.codec, d.frame);
      if (status == AVERROR_EOF || status == AVERROR(EAGAIN)) return;
      Check(status);
      const auto& frame = *d.frame;
      if (frame.sample_rate != rate || frame.format != codec.sample_fmt ||
          frame.ch_layout.nb_channels != channels)
        throw std::runtime_error("Audio format changed during decoding");
      if (crop) samples.clear();
      converter.Append(frame.extended_data, frame.nb_samples, crop ? samples : audio.samples);
      av_frame_unref(d.frame);
      if (crop) {
        const size_t skip = std::min(skip_left, samples.size());
        const size_t take = std::min(samples.size() - skip, length - audio.samples.size());
        audio.samples.insert(audio.samples.end(), samples.begin() + skip,
                             samples.begin() + skip + take);
        skip_left -= skip;
        if (audio.samples.size() == length) return;
      }
      if (source == Source::kQuery && audio.samples.size() > length)
        throw std::invalid_argument(kBadQuery);
      if ((source == Source::kUpload || source == Source::kPreview) &&
          audio.samples.size() > kMaxSeconds * audio.rate + padding)
        throw std::invalid_argument(kBadLength);
    }
  };
  while (true) {
    int status = av_read_frame(d.format, d.packet);
    if (status == AVERROR_EOF) {
      decode_packet(nullptr);
      if (!crop) converter.Finish(audio.samples);
      break;
    }
    Check(status);
    if (d.packet->stream_index == stream) {
      if (d.packet->flags & AV_PKT_FLAG_CORRUPT) throw std::runtime_error("Corrupt audio packet");
      decode_packet(d.packet);
    }
    av_packet_unref(d.packet);
    if (crop && audio.samples.size() == length) break;
  }
  if (!crop && duration && duration < audio.samples.size() &&
      audio.samples.size() - duration <= padding)
    audio.samples.resize(duration);
  if (crop && audio.samples.size() != length)
    throw std::runtime_error("Need five seconds of audio");
  if (source == Source::kQuery && audio.samples.size() != length)
    throw std::invalid_argument(kBadQuery);
  if (source == Source::kUpload &&
      (audio.samples.size() < length || audio.samples.size() > kMaxSeconds * rate))
    throw std::invalid_argument(kBadLength);
  if (audio.samples.empty() || !std::all_of(audio.samples.begin(), audio.samples.end(),
                                            [](float x) { return std::isfinite(x); }))
    throw std::runtime_error("Invalid audio samples");
  return audio;
}

struct WavOutput {
  AVFormatContext* format = nullptr;
  uint8_t* data = nullptr;

  WavOutput() = default;
  WavOutput(const WavOutput&) = delete;
  WavOutput& operator=(const WavOutput&) = delete;
  ~WavOutput() {
    if (format && format->pb) avio_close_dyn_buf(format->pb, &data);
    av_free(data);
    avformat_free_context(format);
  }
};

Audio DecodeFile(const std::filesystem::path& path, Source source, double start) {
  MappedFile file(path);
  if (!file.size) throw std::runtime_error("Empty recording");
  return Decode({reinterpret_cast<const char*>(file.data), file.size}, source, start,
                path.extension().string());
}

}  // namespace

const char* AudioMimeType(std::string_view extension) {
  auto* format = FindFormat(extension);
  return format ? format->mime : nullptr;
}

Audio ReadAudio(const std::filesystem::path& path, double start_seconds) {
  return DecodeFile(path, Source::kFile, start_seconds);
}

Audio ReadUpload(const std::filesystem::path& path) {
  try {
    return DecodeFile(path, Source::kUpload, -1);
  } catch (const std::runtime_error&) {
    throw std::invalid_argument("Could not decode the recording.");
  }
}

Audio ReadQueryWav(std::string_view bytes) {
  if (bytes.size() < 44 || bytes.substr(0, 4) != "RIFF" || bytes.substr(8, 4) != "WAVE")
    throw std::invalid_argument(kBadQuery);
  try {
    return Decode(bytes, Source::kQuery);
  } catch (const std::runtime_error&) {
    throw std::invalid_argument(kBadQuery);
  }
}

std::string PreviewWav(const std::filesystem::path& path) {
  auto audio = DecodeFile(path, Source::kPreview, -1);
  WavOutput output;
  Check(avformat_alloc_output_context2(&output.format, nullptr, "wav", nullptr));
  auto* stream = avformat_new_stream(output.format, nullptr);
  if (!stream) throw std::bad_alloc();
  auto& params = *stream->codecpar;
  params.codec_type = AVMEDIA_TYPE_AUDIO;
  params.codec_id = AV_CODEC_ID_PCM_S16LE;
  params.sample_rate = kRate;
  params.ch_layout = AV_CHANNEL_LAYOUT_MONO;
  params.bits_per_coded_sample = 16;
  Check(avio_open_dyn_buf(&output.format->pb));
  Check(avformat_write_header(output.format, nullptr));

  std::vector<int16_t> pcm(audio.samples.size());
  std::transform(audio.samples.begin(), audio.samples.end(), pcm.begin(), [](float sample) {
    return static_cast<int16_t>(std::lrint(std::clamp(sample * 32768.f, -32768.f, 32767.f)));
  });
  AVPacket packet{};
  packet.data = reinterpret_cast<uint8_t*>(pcm.data());
  packet.size = static_cast<int>(pcm.size() * sizeof(int16_t));
  packet.duration = static_cast<int64_t>(pcm.size());
  Check(av_write_frame(output.format, &packet));
  Check(av_write_trailer(output.format));
  int size = avio_close_dyn_buf(output.format->pb, &output.data);
  output.format->pb = nullptr;
  Check(size);
  return {reinterpret_cast<const char*>(output.data), static_cast<size_t>(size)};
}

Audio DecodeM4a(std::string_view bytes) { return Decode(bytes, Source::kTraining); }

std::vector<float> Resample(const float* samples, size_t count, int rate) {
  if (!samples || !count || rate <= 0 || count > std::numeric_limits<int>::max())
    throw std::invalid_argument("Invalid audio input");
  if (rate == kRate) return {samples, samples + count};
  AVChannelLayout mono = AV_CHANNEL_LAYOUT_MONO;
  MonoConverter converter;
  converter.Init(mono, AV_SAMPLE_FMT_FLT, rate, kRate, false);
  const auto* input = reinterpret_cast<const uint8_t*>(samples);
  std::vector<float> result;
  converter.Append(&input, static_cast<int>(count), result);
  converter.Finish(result);
  return result;
}

}  // namespace music_search
