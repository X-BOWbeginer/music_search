#pragma once

namespace music_search {

constexpr int kRate = 24000;
constexpr int kSeconds = 5;
constexpr int kSupport = 80;
constexpr int kInput = kRate * kSeconds + kSupport;
constexpr int kFps = 15;
constexpr int kFrames = kFps * kSeconds;
constexpr int kDim = 1024;
constexpr int kElements = kFrames * kDim;

}  // namespace music_search
