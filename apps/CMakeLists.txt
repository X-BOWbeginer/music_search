set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")

add_executable(music_search search.cc)
target_link_libraries(music_search PRIVATE CLI11::CLI11 spdlog::spdlog music_search_retrieval music_search_evaluation)

add_executable(music_search_encode encode.cc)
target_link_libraries(music_search_encode PRIVATE CLI11::CLI11 spdlog::spdlog music_search_evaluation)

if(MUSIC_SEARCH_PREPARE_SHS)
  add_executable(music_search_prepare prepare.cc)
  target_link_libraries(music_search_prepare PRIVATE music_search_audio music_search_database
    music_search_decoder music_search_io music_search_training spdlog::spdlog)
endif()

add_executable(music_search_pack pack.cc)
target_link_libraries(music_search_pack PRIVATE CLI11::CLI11 spdlog::spdlog music_search_training)

add_executable(music_search_train train.cc)
target_link_libraries(music_search_train PRIVATE CLI11::CLI11 spdlog::spdlog music_search_training music_search_io)

add_executable(music_search_server server.cc)
target_link_libraries(music_search_server PRIVATE CLI11::CLI11 spdlog::spdlog music_search_server_lib)

if(BUILD_TESTING)
  include(tests.cmake)
endif()
