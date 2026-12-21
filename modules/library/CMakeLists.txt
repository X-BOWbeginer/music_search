add_library(music_search_library STATIC library.cc storage.cc)
target_link_libraries(music_search_library PUBLIC music_search_retrieval
  PRIVATE music_search_database spdlog::spdlog)

music_search_add_test(library)
if(BUILD_TESTING)
  target_link_libraries(library_test PRIVATE Audio::sndfile music_search_database music_search_io)
endif()
