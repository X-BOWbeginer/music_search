add_library(music_headers INTERFACE)
target_include_directories(music_headers INTERFACE "${PROJECT_SOURCE_DIR}/include")

add_library(music_io STATIC io/catalog.cc io/npz.cc)
target_link_libraries(music_io PUBLIC music_headers PRIVATE LibArchive::LibArchive rapidcsv)

add_library(music_audio STATIC audio/audio.cc audio/encoder.cc)
target_link_libraries(music_audio PUBLIC music_headers
  PRIVATE Audio::sndfile Audio::soxr ONNXRuntime::ONNXRuntime)

add_library(music_cuda STATIC cuda/gpu.cu cuda/alignment.cu)
target_include_directories(music_cuda PRIVATE "${CUBLAS_INCLUDE_DIR}")
target_link_libraries(music_cuda PUBLIC music_headers PRIVATE CUDA::cublas)

add_library(music_retrieval STATIC retrieval/index.cc retrieval/search.cc)
target_link_libraries(music_retrieval PUBLIC music_audio music_cuda PRIVATE music_io)

add_library(music_evaluation STATIC evaluation/benchmark.cc evaluation/encode.cc)
target_link_libraries(music_evaluation PUBLIC music_headers PRIVATE music_io music_retrieval)

add_library(music_training STATIC training/shs.cc training/sampling.cc training/trainer.cu)
target_include_directories(music_training PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CUBLAS_INCLUDE_DIR}")
target_link_libraries(music_training PUBLIC music_headers PRIVATE music_io music_cuda rapidcsv CUDA::cublas)
