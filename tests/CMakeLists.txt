include(GoogleTest)
add_executable(music_tests audio_test.cc io_test.cc retrieval_test.cc training_test.cc)
target_link_libraries(music_tests PRIVATE
  GTest::gtest_main music_io music_retrieval music_training)
target_compile_definitions(music_tests PRIVATE MUSIC_TEST_ASSETS="${PROJECT_SOURCE_DIR}/assets")
gtest_discover_tests(music_tests)

foreach(tool music-search music-train music-encode)
  add_test(NAME ${tool}.help COMMAND ${tool} --help)
endforeach()
add_test(NAME cli.invalid_top COMMAND music-search search example.wav --top 3x)
set_tests_properties(cli.invalid_top PROPERTIES PASS_REGULAR_EXPRESSION "--top: Value 3x")
add_test(NAME cli.conflicting_inputs COMMAND music-search build --folder . --features . --index test.idx)
set_tests_properties(cli.conflicting_inputs PROPERTIES PASS_REGULAR_EXPRESSION "excludes --folder")

set(sample "data/audio/coversongs/covers32k/A_Whiter_Shade_Of_Pale/annie_lennox+Medusa+03-A_Whiter_Shade_Of_Pale.mp3")
if(EXISTS "${PROJECT_SOURCE_DIR}/${sample}" AND EXISTS "${PROJECT_SOURCE_DIR}/data/native/rank_filtered.idx"
   AND EXISTS "${PROJECT_SOURCE_DIR}/data/onnx/mert-l9.onnx")
  add_test(NAME integration.audio_search COMMAND music-search search "${sample}" --start 2.3805625 --top 1)
  set_tests_properties(integration.audio_search PROPERTIES WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
                       PASS_REGULAR_EXPRESSION "00_1.+2[.]4.7[.]4")
endif()
