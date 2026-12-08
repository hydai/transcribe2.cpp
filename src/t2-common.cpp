// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
#include "t2-common.h"

#include "ggml.h"

#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#if defined(__APPLE__)
#    include <sys/sysctl.h>
#    include <sys/types.h>
#endif

static t2_log_callback g_log_callback  = nullptr;
static void *          g_log_user_data = nullptr;

void t2_log_set(t2_log_callback callback, void * user_data) {
    g_log_callback  = callback;
    g_log_user_data = user_data;
}

void t2_log_internal(enum t2_log_level level, const char * fmt, ...) {
    char    buf[1024];
    va_list args;
    va_start(args, fmt);
    int n = vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);

    std::string text;
    if (n >= (int) sizeof(buf)) {
        text.resize(n + 1);
        va_start(args, fmt);
        vsnprintf(&text[0], text.size(), fmt, args);
        va_end(args);
        text.resize(n);
    } else {
        text = buf;
    }

    if (g_log_callback) {
        g_log_callback(level, text.c_str(), g_log_user_data);
        return;
    }
    if (level == T2_LOG_LEVEL_DEBUG && !getenv("T2_DEBUG")) {
        return;
    }
    fputs(text.c_str(), stderr);
    fflush(stderr);
}

void t2_install_ggml_log() {
    static enum t2_log_level last = T2_LOG_LEVEL_DEBUG;
    ggml_log_set(
        [](enum ggml_log_level level, const char * text, void *) {
            enum t2_log_level l;
            switch (level) {
                case GGML_LOG_LEVEL_ERROR: l = T2_LOG_LEVEL_ERROR; break;
                case GGML_LOG_LEVEL_WARN:  l = T2_LOG_LEVEL_WARN; break;
                case GGML_LOG_LEVEL_CONT:  l = last; break;
                default:                   l = T2_LOG_LEVEL_DEBUG; break;
            }
            last = l;
            t2_log_internal(l, "%s", text);
        },
        nullptr);
}

int64_t t2_time_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

std::string t2_format(const char * fmt, ...) {
    va_list args;
    va_start(args, fmt);
    va_list args2;
    va_copy(args2, args);
    int n = vsnprintf(nullptr, 0, fmt, args);
    va_end(args);
    std::string s(n > 0 ? n : 0, '\0');
    if (n > 0) {
        vsnprintf(&s[0], n + 1, fmt, args2);
    }
    va_end(args2);
    return s;
}

const char * t2_dump_dir() {
    const char * d = getenv("T2_DUMP_DIR");
    return (d && *d) ? d : nullptr;
}

bool t2_write_npy(const std::string & path, const float * data, const std::vector<int64_t> & shape) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        return false;
    }
    std::string dims;
    int64_t     n = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        dims += std::to_string(shape[i]);
        dims += (shape.size() == 1 || i + 1 < shape.size()) ? ", " : "";
        n *= shape[i];
    }
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + dims + "), }";
    // magic (6) + version (2) + header len (2) + header, padded to a multiple of 64
    size_t total = 10 + header.size() + 1;
    header.append((64 - total % 64) % 64, ' ');
    header.push_back('\n');
    const unsigned char magic[8] = { 0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0 };
    fwrite(magic, 1, 8, f);
    uint16_t hlen = (uint16_t) header.size();
    fwrite(&hlen, 2, 1, f);
    fwrite(header.data(), 1, header.size(), f);
    fwrite(data, sizeof(float), (size_t) n, f);
    fclose(f);
    return true;
}

void t2_dump(const std::string & name, const float * data, const std::vector<int64_t> & shape) {
    const char * dir = t2_dump_dir();
    if (!dir) {
        return;
    }
    std::string path = std::string(dir) + "/" + name + ".npy";
    if (!t2_write_npy(path, data, shape)) {
        T2_LOG_WARN("%s: failed to write %s\n", __func__, path.c_str());
    }
}

int t2_default_n_threads() {
#if defined(__APPLE__)
    int    n   = 0;
    size_t len = sizeof(n);
    // all P-cores (perflevel0 and, on chips with two P-core levels, perflevel1 when perflevel0 is small)
    if (sysctlbyname("hw.perflevel0.physicalcpu", &n, &len, nullptr, 0) == 0 && n > 0) {
        return n;
    }
#endif
    unsigned int hc = std::thread::hardware_concurrency();
    if (hc == 0) {
        return 4;
    }
    return hc > 4 ? (int) hc / 2 : (int) hc;
}
