add_library(music_search_audio STATIC audio.cc encoder.cc)
target_link_libraries(music_search_audio PUBLIC music_search_common
  PRIVATE ffmpeg_audio ONNXRuntime::ONNXRuntime)

music_search_add_test(audio)
