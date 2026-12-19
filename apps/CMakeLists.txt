set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")

add_executable(music-search search.cc)
target_link_libraries(music-search PRIVATE CLI11::CLI11 music_retrieval music_evaluation)

add_executable(music-encode encode.cc)
target_link_libraries(music-encode PRIVATE CLI11::CLI11 music_evaluation)

add_executable(music-train train.cc)
target_link_libraries(music-train PRIVATE CLI11::CLI11 music_training music_io)
