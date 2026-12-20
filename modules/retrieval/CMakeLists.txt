add_library(music_search_retrieval STATIC index.cc search.cc)
target_link_libraries(music_search_retrieval PUBLIC music_search_audio music_search_cuda music_search_io
  PRIVATE music_search_database spdlog::spdlog)

music_search_add_test(retrieval)
