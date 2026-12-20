add_library(music_search_io STATIC catalog.cc npz.cc)
target_link_libraries(music_search_io PUBLIC music_search_common PRIVATE LibArchive::LibArchive rapidcsv)

music_search_add_test(io)
