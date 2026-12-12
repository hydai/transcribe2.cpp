# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The transcribe2.cpp Authors
add_executable(test-units test-units.cpp)
target_link_libraries(test-units PRIVATE transcribe2)
target_include_directories(test-units PRIVATE ${CMAKE_SOURCE_DIR}/src)
add_test(NAME units COMMAND test-units)

# End-to-end regression test against the reference outputs that ship with a checkpoint:
#   cmake -B build -DT2_TEST_MODEL=models/nano-f16.gguf \
#         -DT2_TEST_SAMPLES=models/cohere-transcribe-2.0-nano/tests
set(T2_TEST_MODEL   "" CACHE FILEPATH "GGUF model for the end-to-end test")
set(T2_TEST_SAMPLES "" CACHE PATH     "tests/ directory of the matching checkpoint (samples.json)")
if (T2_TEST_MODEL AND GGML_METAL)
    add_executable(test-metal test-metal.cpp)
    target_link_libraries(test-metal PRIVATE transcribe2)
    target_include_directories(test-metal PRIVATE ${CMAKE_SOURCE_DIR}/src)
    add_test(NAME metal-inference COMMAND test-metal ${T2_TEST_MODEL})
    set_tests_properties(metal-inference PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "T2_DUMP_DIR=")
endif()

if (T2_TEST_MODEL AND T2_TEST_SAMPLES AND TARGET transcribe2-cli)
    find_package(Python3 COMPONENTS Interpreter)
    if (Python3_FOUND)
        add_test(NAME cli-audio
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-cli-audio.py
                         $<TARGET_FILE:transcribe2-cli> ${T2_TEST_MODEL} ${T2_TEST_SAMPLES})
        add_test(NAME samples
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/run-samples.py
                         -m ${T2_TEST_MODEL} --samples ${T2_TEST_SAMPLES} --cli $<TARGET_FILE:transcribe2-cli>
                         --modes verbatim --timestamps boundary --min-match 0.9)
    endif()
endif()
