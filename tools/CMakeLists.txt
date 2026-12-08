add_executable(transcribe2-cli cli/main.cpp)
target_link_libraries(transcribe2-cli PRIVATE transcribe2)

add_executable(transcribe2-bench bench/bench.cpp)
target_link_libraries(transcribe2-bench PRIVATE transcribe2)

add_executable(transcribe2-quantize quantize/quantize.cpp)
target_link_libraries(transcribe2-quantize PRIVATE ggml)

# a minimal C program using the public API (also checks that the header is valid C)
add_executable(transcribe2-simple ${CMAKE_SOURCE_DIR}/examples/simple.c)
target_link_libraries(transcribe2-simple PRIVATE transcribe2)

# HF checkpoint -> GGUF without Python
add_executable(transcribe2-convert convert/convert.cpp)
target_link_libraries(transcribe2-convert PRIVATE ggml)
