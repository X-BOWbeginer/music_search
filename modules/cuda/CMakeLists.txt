add_library(music_search_cuda STATIC gpu.cu alignment.cu)
target_include_directories(music_search_cuda PRIVATE "${CUBLAS_INCLUDE_DIR}")
target_link_libraries(music_search_cuda PUBLIC music_search_common PRIVATE CUDA::cublas)

music_search_add_test(cuda)
