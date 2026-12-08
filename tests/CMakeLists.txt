add_executable(test-units test-units.cpp)
target_link_libraries(test-units PRIVATE transcribe2)
target_include_directories(test-units PRIVATE ${CMAKE_SOURCE_DIR}/src)
add_test(NAME units COMMAND test-units)
