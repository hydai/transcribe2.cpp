// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
// transcribe2-bench: time transcription (after a warm-up run)
#include "transcribe2.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

int main(int argc, char ** argv) {
    std::string model, file, language = "en";
    int  runs = 3, n_threads = 0, n_batch = 0, beam = 1;
    bool gpu = true, fa = true, ts = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return i + 1 < argc ? argv[++i] : (char *) ""; };
        if (a == "-m") model = next();
        else if (a == "-f") file = next();
        else if (a == "-l") language = next();
        else if (a == "-n") runs = atoi(next());
        else if (a == "-t") n_threads = atoi(next());
        else if (a == "-b") n_batch = atoi(next());
        else if (a == "-bs") beam = atoi(next());
        else if (a == "-ng") gpu = false;
        else if (a == "-nfa") fa = false;
        else if (a == "-wt") ts = true;
        else {
            fprintf(stderr, "usage: %s -m MODEL -f AUDIO [-l LANG] [-n RUNS] [-t THREADS] [-b BATCH] [-bs BEAMS] [-ng] [-nfa] [-wt]\n", argv[0]);
            return 1;
        }
    }
    if (model.empty() || file.empty()) {
        fprintf(stderr, "usage: %s -m MODEL -f AUDIO [-n RUNS] [-t THREADS] [-b BATCH] [-ng] [-nfa] [-wt]\n", argv[0]);
        return 1;
    }
    t2_log_set([](enum t2_log_level level, const char * text, void *) {
        if (level <= T2_LOG_LEVEL_WARN) fputs(text, stderr);
    }, nullptr);

    t2_context_params cp = t2_context_default_params();
    cp.use_gpu = gpu;
    cp.flash_attn = fa;
    cp.n_threads = n_threads;
    cp.n_batch = n_batch;
    t2_context * ctx = t2_init_from_file(model.c_str(), cp);
    if (!ctx) return 1;
    float * pcm = nullptr;
    int n = 0;
    if (t2_load_audio_file(file.c_str(), &pcm, &n) != 0) return 1;

    t2_full_params fp = t2_full_default_params();
    fp.language = language.c_str();
    fp.timestamps = ts ? T2_TIMESTAMPS_BOUNDARY : T2_TIMESTAMPS_NONE;
    fp.beam_size = beam;

    t2_full(ctx, fp, pcm, n); // warm-up (pipeline compilation, caches)
    t2_reset_timings(ctx);
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < runs; ++r) {
        if (t2_full(ctx, fp, pcm, n) != 0) return 1;
    }
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / runs;
    const double audio = n / (double) T2_SAMPLE_RATE;
    t2_log_set(nullptr, nullptr);
    t2_print_timings(ctx);
    printf("%s | %s | %.2f s audio | %.1f ms per run | RTFx %.1f\n", t2_model_name(ctx), t2_backend_name(ctx), audio,
           s * 1e3, audio / s);
    t2_free_audio(pcm);
    t2_free(ctx);
    return 0;
}
