cmake_minimum_required(VERSION 3.22)
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

# Use the local WSL toolkit unless the caller selected another compiler.
set(local_cuda "$ENV{HOME}/.local/opt/cuda-12.8.1")
if(NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX}
   AND EXISTS "${local_cuda}/bin/nvcc")
  set(CMAKE_CUDA_COMPILER "${local_cuda}/bin/nvcc")
endif()
project(music_search LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

include(CTest)
include(cmake/Dependencies.cmake)

# ONNX Runtime loads CUDA provider dependencies dynamically on Linux.
set(CMAKE_BUILD_RPATH "${MUSIC_DEPS}/lib;${onnx_root}/lib;${CUDAToolkit_LIBRARY_DIR}")
add_link_options("LINKER:--disable-new-dtags")
add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>")

add_subdirectory(src)
add_subdirectory(apps)
if(BUILD_TESTING)
  add_subdirectory(tests)
endif()
