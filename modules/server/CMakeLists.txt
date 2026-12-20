add_library(music_search_server_lib STATIC server.cc)
target_link_libraries(music_search_server_lib PUBLIC music_search_library
  PRIVATE httplib::httplib nlohmann_json::nlohmann_json spdlog::spdlog)
