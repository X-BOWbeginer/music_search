add_library(music_search_training STATIC shs.cc sampling.cc trainer.cu pack.cu)
target_include_directories(music_search_training PRIVATE "${CUBLAS_INCLUDE_DIR}")
target_link_libraries(music_search_training PUBLIC music_search_common
  PRIVATE music_search_io music_search_cuda rapidcsv spdlog::spdlog CUDA::cublas)

music_search_add_test(training)
