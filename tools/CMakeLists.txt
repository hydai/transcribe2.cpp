# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The transcribe2.cpp Authors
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

# real-time streaming; microphone capture through miniaudio (git submodule)
add_executable(transcribe2-stream stream/stream.cpp)
target_link_libraries(transcribe2-stream PRIVATE transcribe2)
if (T2_MINIAUDIO AND EXISTS ${CMAKE_SOURCE_DIR}/third_party/miniaudio/miniaudio.c)
    add_library(t2-miniaudio STATIC ${CMAKE_SOURCE_DIR}/third_party/miniaudio/miniaudio.c)
    target_include_directories(t2-miniaudio PUBLIC ${CMAKE_SOURCE_DIR}/third_party/miniaudio)
    target_compile_definitions(t2-miniaudio PUBLIC
        MA_NO_DECODING MA_NO_ENCODING MA_NO_GENERATION MA_NO_ENGINE MA_NO_NODE_GRAPH MA_NO_RESOURCE_MANAGER)
    if (APPLE)
        target_link_libraries(t2-miniaudio PUBLIC "-framework CoreFoundation" "-framework CoreAudio" "-framework AudioToolbox")
    elseif (UNIX)
        target_link_libraries(t2-miniaudio PUBLIC ${CMAKE_DL_LIBS} Threads::Threads m)
    endif()
    target_link_libraries(transcribe2-stream PRIVATE t2-miniaudio)
    target_compile_definitions(transcribe2-stream PRIVATE T2_WITH_MINIAUDIO)
endif()

install(TARGETS transcribe2-cli transcribe2-stream transcribe2-convert transcribe2-quantize
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
