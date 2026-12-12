# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The transcribe2.cpp Authors
cmake_minimum_required(VERSION 3.18)
project(transcribe2 VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(BUILD_SHARED_LIBS "build shared libraries" OFF)
option(T2_BUILD_TOOLS "transcribe2: build the command line tools" ON)
option(T2_BUILD_TESTS "transcribe2: build the tests"              ON)
option(T2_ALL_WARNINGS "transcribe2: enable compiler warnings"    ON)
option(T2_MINIAUDIO    "transcribe2: microphone capture in transcribe2-stream (miniaudio)" ON)

# ---------------------------------------------------------------------------
# ggml (git submodule). Backends are chosen with the usual GGML_* options,
# e.g. -DGGML_METAL=ON (default on Apple), -DGGML_CUDA=ON, -DGGML_VULKAN=ON.
# ---------------------------------------------------------------------------
if (NOT TARGET ggml)
    if (NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/ggml/CMakeLists.txt)
        message(FATAL_ERROR "ggml submodule missing: run `git submodule update --init --recursive`")
    endif()
    set(GGML_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
    set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    add_subdirectory(ggml)
endif()

# ---------------------------------------------------------------------------
# libtranscribe2
# ---------------------------------------------------------------------------
add_library(transcribe2
    src/transcribe2.cpp
    src/t2-common.cpp
    src/t2-audio.cpp
    src/t2-mel.cpp
    src/t2-model.cpp
    src/t2-tokenizer.cpp
    src/t2-align.cpp
    src/t2-unicode.cpp
    src/t2-stream.cpp
    src/t2-vad.cpp
    third_party/utf8proc/utf8proc.c
)
set_source_files_properties(third_party/utf8proc/utf8proc.c PROPERTIES COMPILE_DEFINITIONS UTF8PROC_STATIC)
target_include_directories(transcribe2 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/utf8proc)
target_include_directories(transcribe2 PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(transcribe2 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(transcribe2 PUBLIC ggml)
find_package(Threads REQUIRED)
target_link_libraries(transcribe2 PRIVATE Threads::Threads)

if (APPLE AND GGML_ACCELERATE)
    find_library(ACCELERATE_FRAMEWORK Accelerate)
    if (ACCELERATE_FRAMEWORK)
        target_compile_definitions(transcribe2 PRIVATE T2_USE_ACCELERATE)
        target_link_libraries(transcribe2 PRIVATE ${ACCELERATE_FRAMEWORK})
    endif()
endif()

if (BUILD_SHARED_LIBS)
    set_target_properties(transcribe2 PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(transcribe2 PRIVATE T2_BUILD PUBLIC T2_SHARED)
endif()

if (T2_ALL_WARNINGS AND NOT MSVC)
    set_source_files_properties(
        src/transcribe2.cpp src/t2-common.cpp src/t2-audio.cpp src/t2-mel.cpp src/t2-model.cpp
        src/t2-tokenizer.cpp src/t2-align.cpp src/t2-unicode.cpp src/t2-stream.cpp src/t2-vad.cpp
        PROPERTIES COMPILE_OPTIONS "-Wall;-Wextra;-Wno-unused-parameter")
endif()

# ---------------------------------------------------------------------------
# tools / tests
# ---------------------------------------------------------------------------
if (T2_BUILD_TOOLS)
    add_subdirectory(tools)
endif()

if (T2_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# ---------------------------------------------------------------------------
# install: library, headers, tools, and the license / notice files that binary
# distributions must carry (see THIRD_PARTY_NOTICES.md)
# ---------------------------------------------------------------------------
include(GNUInstallDirs)
install(TARGETS transcribe2
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/transcribe2.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
set(T2_DOC_DIR ${CMAKE_INSTALL_DATADIR}/doc/transcribe2)
install(FILES LICENSE NOTICE THIRD_PARTY_NOTICES.md DESTINATION ${T2_DOC_DIR})
install(FILES ggml/LICENSE DESTINATION ${T2_DOC_DIR} RENAME LICENSE.ggml)
install(FILES third_party/utf8proc/LICENSE.md DESTINATION ${T2_DOC_DIR} RENAME LICENSE.utf8proc.md)
if (EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/third_party/miniaudio/LICENSE)
    install(FILES third_party/miniaudio/LICENSE DESTINATION ${T2_DOC_DIR} RENAME LICENSE.miniaudio)
endif()
