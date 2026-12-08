add_executable(transcribe2-cli cli/main.cpp)
target_link_libraries(transcribe2-cli PRIVATE transcribe2)

add_executable(transcribe2-bench bench/bench.cpp)
target_link_libraries(transcribe2-bench PRIVATE transcribe2)

add_executable(transcribe2-quantize quantize/quantize.cpp)
target_link_libraries(transcribe2-quantize PRIVATE ggml)
