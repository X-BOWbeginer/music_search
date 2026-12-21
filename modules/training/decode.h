#pragma once

#include <string_view>

#include "audio/audio.h"

namespace music_search {

Audio DecodeM4a(std::string_view bytes);

}  // namespace music_search
