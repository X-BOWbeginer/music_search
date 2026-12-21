include(FetchContent)

FetchContent_Declare(CLI11
  GIT_REPOSITORY https://github.com/CLIUtils/CLI11.git
  GIT_TAG v2.5.0
  GIT_SHALLOW TRUE
  GIT_SUBMODULES "")
FetchContent_Declare(rapidcsv
  GIT_REPOSITORY https://github.com/d99kris/rapidcsv.git
  GIT_TAG v8.84
  GIT_SHALLOW TRUE
  GIT_SUBMODULES "")
FetchContent_Declare(googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.17.0
  GIT_SHALLOW TRUE
  GIT_SUBMODULES "")

# Check system dependencies before fetching third-party dependencies.
include("${CMAKE_CURRENT_LIST_DIR}/Cuda.cmake")
find_package(LibArchive REQUIRED)

include("${CMAKE_CURRENT_LIST_DIR}/FFmpeg.cmake")

FetchContent_MakeAvailable(CLI11 rapidcsv)
if(BUILD_TESTING)
  set(BUILD_GMOCK OFF CACHE BOOL "Build GoogleMock")
  set(INSTALL_GTEST OFF CACHE BOOL "Install GoogleTest")
  FetchContent_MakeAvailable(googletest)
endif()
include("${CMAKE_CURRENT_LIST_DIR}/OnnxRuntime.cmake")

include("${CMAKE_CURRENT_LIST_DIR}/Server.cmake")

option(MUSIC_SEARCH_PREPARE_SHS "Build the offline SHS audio importer" OFF)
