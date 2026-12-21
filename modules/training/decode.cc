#include "training/decode.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libswresample/swresample.h>
}

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "common/constants.h"

namespace music_search {
namespace {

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

struct Decoder {
  AVIOContext* io = nullptr;
  AVFormatContext* format = avformat_alloc_context();
  AVCodecContext* codec = nullptr;
  AVFrame* frame = av_frame_alloc();
  AVPacket* packet = av_packet_alloc();
  SwrContext* resampler = nullptr;

  Decoder() = default;
  Decoder(const Decoder&) = delete;
  Decoder& operator=(const Decoder&) = delete;
  ~Decoder() {
    swr_free(&resampler);
    av_packet_free(&packet);
    av_frame_free(&frame);
    avcodec_free_context(&codec);
    avformat_close_input(&format);
    if (io) av_freep(&io->buffer);
    avio_context_free(&io);
  }
};

}  // namespace

Audio DecodeM4a(std::string_view bytes) {
  Input input{bytes};
  Decoder d;
  if (!d.format || !d.frame || !d.packet) throw std::bad_alloc();
  constexpr int kBuffer = 32768;
  auto* buffer = static_cast<uint8_t*>(av_malloc(kBuffer));
  if (!buffer) throw std::bad_alloc();
  d.io = avio_alloc_context(buffer, kBuffer, 0, &input, Input::Read, nullptr, Input::Seek);
  if (!d.io) {
    av_free(buffer);
    throw std::bad_alloc();
  }
  d.format->pb = d.io;
  Check(avformat_open_input(&d.format, nullptr, nullptr, nullptr));
  Check(avformat_find_stream_info(d.format, nullptr));
  const AVCodec* decoder = nullptr;
  int stream = av_find_best_stream(d.format, AVMEDIA_TYPE_AUDIO, -1, -1, &decoder, 0);
  Check(stream);
  d.codec = avcodec_alloc_context3(decoder);
  if (!d.codec) throw std::bad_alloc();
  Check(avcodec_parameters_to_context(d.codec, d.format->streams[stream]->codecpar));
  Check(avcodec_open2(d.codec, decoder, nullptr));

  AVChannelLayout mono = AV_CHANNEL_LAYOUT_MONO;
  Check(swr_alloc_set_opts2(&d.resampler, &mono, AV_SAMPLE_FMT_FLT, kRate, &d.codec->ch_layout,
                            d.codec->sample_fmt, d.codec->sample_rate, 0, nullptr));
  Check(swr_init(d.resampler));
  Audio audio{kRate, {}};
  auto convert = [&](const uint8_t* const* data, int count) {
    int capacity = swr_get_out_samples(d.resampler, count);
    Check(capacity);
    size_t start = audio.samples.size();
    audio.samples.resize(start + capacity);
    auto* out = reinterpret_cast<uint8_t*>(audio.samples.data() + start);
    int n = swr_convert(d.resampler, &out, capacity, data, count);
    Check(n);
    audio.samples.resize(start + n);
    return n;
  };
  auto decode = [&](AVPacket* packet) {
    Check(avcodec_send_packet(d.codec, packet));
    while (true) {
      int status = avcodec_receive_frame(d.codec, d.frame);
      if (status == AVERROR_EOF || status == AVERROR(EAGAIN)) return;
      Check(status);
      convert(d.frame->extended_data, d.frame->nb_samples);
      av_frame_unref(d.frame);
    }
  };
  int status;
  while ((status = av_read_frame(d.format, d.packet)) >= 0) {
    if (d.packet->stream_index == stream) decode(d.packet);
    av_packet_unref(d.packet);
  }
  if (status != AVERROR_EOF) Check(status);
  decode(nullptr);
  while (convert(nullptr, 0)) {
  }
  return audio;
}

}  // namespace music_search
