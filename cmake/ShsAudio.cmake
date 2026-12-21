# FFmpeg is used only by the offline SHS importer. The server never links it.
FetchContent_Declare(ffmpeg
  URL https://ffmpeg.org/releases/ffmpeg-8.1.4.tar.xz
  URL_HASH SHA256=8155bdaf6640bfcec206d543a152832d1737a225eb64edf7d9e4f912f0f04bac)
FetchContent_MakeAvailable(ffmpeg)
find_program(FFMPEG_MAKE make REQUIRED)
file(MAKE_DIRECTORY "${ffmpeg_BINARY_DIR}")

set(ffmpeg_archives)
foreach(lib avformat avcodec swresample avutil)
  list(APPEND ffmpeg_archives "${ffmpeg_BINARY_DIR}/lib${lib}/lib${lib}.a")
endforeach()
# Upstream uses configure and Make. Keep its generated headers in the build tree.
add_custom_command(OUTPUT ${ffmpeg_archives}
  WORKING_DIRECTORY "${ffmpeg_BINARY_DIR}"
  COMMAND "${ffmpeg_SOURCE_DIR}/configure"
    --disable-autodetect --disable-programs --disable-doc --disable-debug
    --disable-x86asm --disable-network --disable-avdevice --disable-avfilter --disable-swscale
    --disable-everything --enable-demuxer=mov --enable-decoder=aac --enable-parser=aac
    --enable-pic
  COMMAND "${FFMPEG_MAKE}" -j6
  DEPENDS "${CMAKE_CURRENT_LIST_FILE}"
  VERBATIM)
add_custom_target(shs_codec DEPENDS ${ffmpeg_archives})
add_library(shs_audio INTERFACE)
add_dependencies(shs_audio shs_codec)
target_include_directories(shs_audio SYSTEM INTERFACE "${ffmpeg_BINARY_DIR}" "${ffmpeg_SOURCE_DIR}")
target_link_libraries(shs_audio INTERFACE ${ffmpeg_archives} m)
