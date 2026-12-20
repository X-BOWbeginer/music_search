#pragma once

#include <spdlog/cfg/env.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

namespace music_search {

inline void InitLogging() {
  spdlog::set_default_logger(spdlog::stderr_color_mt("music_search"));
  spdlog::set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%^%l%$] %v");
  spdlog::cfg::load_env_levels();
}

}  // namespace music_search
