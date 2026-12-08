// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
// transcribe2.cpp — C/C++ inference for Cohere Transcribe 2 (cohere_asr_v2)
//
// Typical use:
//
//     struct t2_context * ctx = t2_init_from_file("cohere-transcribe-2.0-nano-f16.gguf",
//                                                 t2_context_default_params());
//     struct t2_full_params p = t2_full_default_params();
//     p.language = "en";                 // NULL or "auto": let the model detect it
//     p.word_timestamps = true;
//     if (t2_full(ctx, p, pcm, n_samples) == 0) {
//         printf("%s\n", t2_full_get_text(ctx));
//         for (int i = 0; i < t2_full_n_words(ctx); ++i) { ... }
//     }
//     t2_free(ctx);
//
// Audio is 16 kHz mono float PCM in [-1, 1] (see t2_load_audio_file()).

#ifndef TRANSCRIBE2_H
#define TRANSCRIBE2_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef T2_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__)
#        ifdef T2_BUILD
#            define T2_API __declspec(dllexport)
#        else
#            define T2_API __declspec(dllimport)
#        endif
#    else
#        define T2_API __attribute__((visibility("default")))
#    endif
#else
#    define T2_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define T2_SAMPLE_RATE 16000

struct t2_context;

enum t2_transcript_mode {
    T2_MODE_VERBATIM = 0, // keeps fillers ("uh") and repetitions
    T2_MODE_CLEAN    = 1, // removes them (dictation style)
};

enum t2_timestamps {
    T2_TIMESTAMPS_NONE     = 0,
    T2_TIMESTAMPS_CTC      = 1, // word timestamp (CTC) head only, 80 ms resolution
    T2_TIMESTAMPS_BOUNDARY = 2, // CTC head refined by the word boundary head, 10 ms resolution
};

enum t2_log_level {
    T2_LOG_LEVEL_ERROR = 0,
    T2_LOG_LEVEL_WARN  = 1,
    T2_LOG_LEVEL_INFO  = 2,
    T2_LOG_LEVEL_DEBUG = 3,
};

typedef void (*t2_log_callback)(enum t2_log_level level, const char * text, void * user_data);

struct t2_context_params {
    bool use_gpu;    // use a GPU backend (Metal, CUDA, Vulkan, ...) when available
    int  gpu_device; // index among the GPU devices
    int  n_threads;  // CPU threads (<= 0: number of performance cores)
    bool flash_attn; // use flash attention where the backend supports it
    int  n_batch;    // audio chunks decoded in parallel (<= 0: 8)
};

typedef void (*t2_progress_callback)(struct t2_context * ctx, int progress /* 0-100 */, void * user_data);
// called after each audio chunk is transcribed; return false to abort
typedef bool (*t2_segment_callback)(struct t2_context * ctx, int i_segment, void * user_data);

struct t2_full_params {
    const char *            language;        // ISO 639-1 code ("en", "zh", ...) or NULL / "auto"
    enum t2_transcript_mode transcript_mode;
    enum t2_timestamps      timestamps;
    int                     max_length;      // max decoder length incl. the prompt (<= 0: model default, 512)
    int                     beam_size;       // <= 1: greedy decoding (the official default), else beam search
    float                   length_penalty;  // beam search: score / generated_length^length_penalty (1.0)
    bool                    dither;          // feature-extractor dither, as transformers does (deterministic)
    int                     n_threads;       // <= 0: context default

    t2_progress_callback progress_callback;
    void *               progress_user_data;
    t2_segment_callback  segment_callback;
    void *               segment_user_data;
};

T2_API struct t2_context_params t2_context_default_params(void);
T2_API struct t2_full_params    t2_full_default_params(void);

T2_API struct t2_context * t2_init_from_file(const char * path_model, struct t2_context_params params);
T2_API void                t2_free(struct t2_context * ctx);

// Transcribe 16 kHz mono PCM. Audio longer than ~30 s is split at quiet points into chunks
// (each <= 35 s) that are transcribed independently and joined. Returns 0 on success.
T2_API int t2_full(struct t2_context * ctx, struct t2_full_params params, const float * samples, int n_samples);

// Forced alignment: time the words of `text` (which should cover all the speech) on the audio.
// The results are read with the t2_full_* word getters. Returns 0 on success.
T2_API int t2_align(struct t2_context * ctx, struct t2_full_params params, const float * samples, int n_samples,
                    const char * text);

// ---- results of the last t2_full() / t2_align() ----

T2_API const char * t2_full_get_text(struct t2_context * ctx); // the whole transcript

// one segment per audio chunk
T2_API int          t2_full_n_segments(struct t2_context * ctx);
T2_API const char * t2_full_get_segment_text(struct t2_context * ctx, int i_segment);
T2_API double       t2_full_get_segment_t0(struct t2_context * ctx, int i_segment); // seconds
T2_API double       t2_full_get_segment_t1(struct t2_context * ctx, int i_segment);
T2_API int          t2_full_n_tokens(struct t2_context * ctx, int i_segment);      // generated tokens (no prompt)
T2_API int          t2_full_get_token_id(struct t2_context * ctx, int i_segment, int i_token);

// words with timestamps (when params.timestamps != T2_TIMESTAMPS_NONE)
T2_API int          t2_full_n_words(struct t2_context * ctx);
T2_API const char * t2_full_get_word_text(struct t2_context * ctx, int i_word);
T2_API double       t2_full_get_word_t0(struct t2_context * ctx, int i_word); // seconds
T2_API double       t2_full_get_word_t1(struct t2_context * ctx, int i_word);
// words that could not be aligned (e.g. text past the end of the audio in t2_align)
T2_API int          t2_full_n_unaligned_words(struct t2_context * ctx);
T2_API const char * t2_full_get_unaligned_word_text(struct t2_context * ctx, int i);
T2_API const char * t2_full_get_alignment_error(struct t2_context * ctx); // NULL if none

// ---- model info / misc ----

T2_API int          t2_n_vocab(struct t2_context * ctx);
T2_API const char * t2_token_to_str(struct t2_context * ctx, int token_id);
T2_API int          t2_n_languages(struct t2_context * ctx);
T2_API const char * t2_language_str(struct t2_context * ctx, int i);
T2_API const char * t2_model_name(struct t2_context * ctx);
T2_API const char * t2_backend_name(struct t2_context * ctx);

T2_API void         t2_print_timings(struct t2_context * ctx);
T2_API void         t2_reset_timings(struct t2_context * ctx);
T2_API const char * t2_print_system_info(void);

T2_API void t2_log_set(t2_log_callback callback, void * user_data);

// Load an audio file as 16 kHz mono float PCM. WAV (PCM 8/16/24/32-bit, float32/64) is read
// natively; other formats are decoded with `ffmpeg` if it is installed.
// On success returns 0 and *samples must be released with t2_free_audio().
T2_API int  t2_load_audio_file(const char * path, float ** samples, int * n_samples);
T2_API void t2_free_audio(float * samples);

#ifdef __cplusplus
}
#endif

#endif // TRANSCRIBE2_H
