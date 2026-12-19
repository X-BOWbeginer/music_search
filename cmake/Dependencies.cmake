include(FetchContent)

# Pin the archives so an upstream change cannot silently change the build.
FetchContent_Declare(CLI11
  URL https://codeload.github.com/CLIUtils/CLI11/tar.gz/refs/tags/v2.5.0
  URL_HASH SHA256=17e02b4cddc2fa348e5dbdbb582c59a3486fa2b2433e70a0c3bacb871334fd55)
FetchContent_Declare(rapidcsv
  URL https://codeload.github.com/d99kris/rapidcsv/tar.gz/refs/tags/v8.84
  URL_HASH SHA256=213699f46a2a29fc2f45c2f9f66ccbe5383aebe6061445d91ac196e3cf7029c8)
FetchContent_Declare(googletest
  URL https://codeload.github.com/google/googletest/tar.gz/refs/tags/v1.17.0
  URL_HASH SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c)
FetchContent_MakeAvailable(CLI11 rapidcsv)
if(BUILD_TESTING)
  set(BUILD_GMOCK OFF CACHE BOOL "Build GoogleMock")
  set(INSTALL_GTEST OFF CACHE BOOL "Install GoogleTest")
  FetchContent_MakeAvailable(googletest)
endif()

set(MUSIC_DEPS "$ENV{HOME}/.local/opt/music-search" CACHE PATH "Native library prefix")
list(PREPEND CMAKE_PREFIX_PATH "${MUSIC_DEPS}")
find_package(CUDAToolkit 12 REQUIRED QUIET)
find_path(CUBLAS_INCLUDE_DIR cublas_v2.h HINTS ${CUDAToolkit_INCLUDE_DIRS} REQUIRED)
message(STATUS "CUDA ${CUDAToolkit_VERSION}, cuBLAS headers in ${CUBLAS_INCLUDE_DIR}")
find_package(LibArchive REQUIRED)

function(import_audio_library name header)
  find_path(${name}_INCLUDE_DIR "${header}" REQUIRED)
  find_library(${name}_LIBRARY "${name}" REQUIRED)
  add_library(Audio::${name} UNKNOWN IMPORTED)
  set_target_properties(Audio::${name} PROPERTIES
    IMPORTED_LOCATION "${${name}_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${${name}_INCLUDE_DIR}")
endfunction()
import_audio_library(sndfile sndfile.h)
import_audio_library(soxr soxr.h)

include("${CMAKE_CURRENT_LIST_DIR}/OnnxRuntime.cmake")
