cmake_minimum_required(VERSION 3.24)

project(music_search LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

include(CTest)
include(cmake/Dependencies.cmake)

add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>")

add_subdirectory(modules)
add_subdirectory(apps)
