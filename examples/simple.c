// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
// Minimal use of the transcribe2 C API:
//   simple MODEL.gguf AUDIO [LANG]
#include "transcribe2.h"

#include <stdio.h>

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL.gguf AUDIO [LANG]\n", argv[0]);
        return 1;
    }
    struct t2_context * ctx = t2_init_from_file(argv[1], t2_context_default_params());
    if (!ctx) {
        return 1;
    }
    float * pcm = NULL;
    int     n   = 0;
    if (t2_load_audio_file(argv[2], &pcm, &n) != 0) {
        t2_free(ctx);
        return 1;
    }

    struct t2_full_params params = t2_full_default_params();
    params.language   = argc > 3 ? argv[3] : NULL; // NULL: detect the language
    params.timestamps = T2_TIMESTAMPS_BOUNDARY;

    if (t2_full(ctx, params, pcm, n) == 0) {
        printf("%s\n\n", t2_full_get_text(ctx));
        for (int i = 0; i < t2_full_n_words(ctx); ++i) {
            printf("%6.2f %6.2f  %s\n", t2_full_get_word_t0(ctx, i), t2_full_get_word_t1(ctx, i),
                   t2_full_get_word_text(ctx, i));
        }
    }
    t2_free_audio(pcm);
    t2_free(ctx);
    return 0;
}
