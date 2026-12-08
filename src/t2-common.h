// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
// internal helpers shared by the transcribe2 sources
#pragma once

#include "transcribe2.h"

#include <cstdint>
#include <string>
#include <vector>

#ifdef __GNUC__
#    define T2_ATTRIBUTE_FORMAT(...) __attribute__((format(printf, __VA_ARGS__)))
#else
#    define T2_ATTRIBUTE_FORMAT(...)
#endif

void t2_log_internal(enum t2_log_level level, const char * fmt, ...) T2_ATTRIBUTE_FORMAT(2, 3);

#define T2_LOG_ERROR(...) t2_log_internal(T2_LOG_LEVEL_ERROR, __VA_ARGS__)
#define T2_LOG_WARN(...)  t2_log_internal(T2_LOG_LEVEL_WARN, __VA_ARGS__)
#define T2_LOG_INFO(...)  t2_log_internal(T2_LOG_LEVEL_INFO, __VA_ARGS__)
#define T2_LOG_DEBUG(...) t2_log_internal(T2_LOG_LEVEL_DEBUG, __VA_ARGS__)

int64_t t2_time_us();

std::string t2_format(const char * fmt, ...) T2_ATTRIBUTE_FORMAT(1, 2);

// Debug dumps: when the environment variable T2_DUMP_DIR is set, intermediate tensors are
// written there as .npy files (float32), to compare against scripts/reference.py.
const char * t2_dump_dir();
bool         t2_write_npy(const std::string & path, const float * data, const std::vector<int64_t> & shape);
void         t2_dump(const std::string & name, const float * data, const std::vector<int64_t> & shape);

// route ggml's log messages through t2_log (ggml info / debug messages become T2 debug messages)
void t2_install_ggml_log();

// number of performance cores (or all cores when unknown)
int t2_default_n_threads();
