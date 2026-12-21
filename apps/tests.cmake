foreach(tool music_search music_search_train music_search_pack music_search_encode music_search_server)
  add_test(NAME ${tool}.help COMMAND ${tool} --help)
endforeach()
add_test(NAME cli.invalid_top COMMAND music_search search example.wav --top 3x)
set_tests_properties(cli.invalid_top PROPERTIES PASS_REGULAR_EXPRESSION "--top: Value 3x")
add_test(NAME cli.custom_metric_requires_database COMMAND music_search build --checkpoint new.npz)
set_tests_properties(cli.custom_metric_requires_database PROPERTIES PASS_REGULAR_EXPRESSION "separate --database")

add_test(NAME cli.reject_cached_queries COMMAND music_search benchmark --features cache)
set_tests_properties(cli.reject_cached_queries PROPERTIES PASS_REGULAR_EXPRESSION "not expected")
add_test(NAME cli.reject_seed_output COMMAND music_search build --database data/covers80/music.duckdb)
set_tests_properties(cli.reject_seed_output PROPERTIES WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
                     PASS_REGULAR_EXPRESSION "read-only")

set(sample "data/covers80/audio/A_Whiter_Shade_Of_Pale/annie_lennox+Medusa+03-A_Whiter_Shade_Of_Pale.mp3")
if(EXISTS "${PROJECT_SOURCE_DIR}/${sample}" AND EXISTS "${PROJECT_SOURCE_DIR}/data/covers80/music.duckdb"
   AND EXISTS "${PROJECT_SOURCE_DIR}/data/models/pool5_int4.npz"
   AND EXISTS "${PROJECT_SOURCE_DIR}/data/models/mert-l9-pool5.onnx")
  add_test(NAME integration.audio_search COMMAND music_search search "${sample}" --start 2.3805625 --top 1)
  set_tests_properties(integration.audio_search PROPERTIES WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
                       PASS_REGULAR_EXPRESSION "00_1.+2[.][34].+7[.][34]")
endif()
