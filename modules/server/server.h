#pragma once

#include <filesystem>
#include <string>

#include "library/library.h"

namespace music_search {

void Serve(Library& library, const std::string& host, int port, const std::filesystem::path& web);

}  // namespace music_search
