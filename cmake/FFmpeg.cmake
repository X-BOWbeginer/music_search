FetchContent_Declare(ffmpeg
  GIT_REPOSITORY https://github.com/FFmpeg/FFmpeg.git
  GIT_TAG n8.1.4
  GIT_SHALLOW TRUE
  GIT_SUBMODULES "")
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
    --disable-everything --enable-pic
    --enable-demuxer=mp3,wav,flac,ogg,matroska,mov
    --enable-decoder=mp3float,flac,vorbis,opus,aac
    --enable-decoder=pcm_u8,pcm_s16le,pcm_s24le,pcm_s32le,pcm_f32le
    --enable-parser=mpegaudio,flac,vorbis,opus,aac
  COMMAND "${FFMPEG_MAKE}" -j6
  DEPENDS "${CMAKE_CURRENT_LIST_FILE}"
  VERBATIM)
add_custom_target(ffmpeg_build DEPENDS ${ffmpeg_archives})
add_library(ffmpeg_audio INTERFACE)
add_dependencies(ffmpeg_audio ffmpeg_build)
target_include_directories(ffmpeg_audio SYSTEM INTERFACE "${ffmpeg_BINARY_DIR}" "${ffmpeg_SOURCE_DIR}")
target_link_libraries(ffmpeg_audio INTERFACE ${ffmpeg_archives} m)
