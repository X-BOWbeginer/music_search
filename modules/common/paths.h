#pragma once

namespace music_search::paths {

inline constexpr char kEncoder[] = "data/models/mert-l9-pool5.onnx";
inline constexpr char kMetric[] = "data/models/pool5_int4.npz";
inline constexpr char kSeed[] = "data/covers80/music.duckdb";
inline constexpr char kAudio[] = "data/covers80/audio";
inline constexpr char kLibrary[] = "local/library";
inline constexpr char kFeatures[] = "local/research/covers80/features";
inline constexpr char kShsRaw[] = "local/research/shs/pool5";
inline constexpr char kShsPacked[] = "local/research/shs/int4";

}  // namespace music_search::paths
