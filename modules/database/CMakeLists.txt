add_library(music_search_database STATIC database.cc)
target_link_libraries(music_search_database PUBLIC music_search_common DuckDB::DuckDB)

music_search_add_test(database)
