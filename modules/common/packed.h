#pragma once

#include <cstdint>

#include "common/constants.h"

namespace music_search {

constexpr int kGroup = 64;
static_assert(kDim % kGroup == 0);

// One binary16 scale per group. The low nibble holds the even coordinate.
// Codes 0..14 represent -7..7. Code 15 is reserved for corruption checks.
struct PackedFrame {
  uint16_t scales[kDim / kGroup];
  uint8_t codes[kDim / 2];
};
static_assert(sizeof(PackedFrame) == 544);

}  // namespace music_search
