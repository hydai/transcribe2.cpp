// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
#include "transcribe2.h"

#include "t2-align.h"
#include "t2-audio.h"
#include "t2-common.h"
#include "t2-mel.h"
#include "t2-model.h"
#include "t2-tokenizer.h"
#include "t2-unicode.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct t2_segment {
    std::string          text;
    double               t0 = 0.0;
    double               t1 = 0.0;
    std::vector<int32_t> tokens; // generated tokens (no prompt, no eos)
};

struct t2_context {
    t2_context_params cparams;
    t2_model          model;
    t2_vocab          vocab;
    t2_runtime        rt;

    // results of the last run
    std::string                text;
    std::vector<t2_segment>    segments;
    std::vector<t2_timed_word> words;
    std::vector<std::string>   unaligned;
    std::string                align_error;
    bool                       has_align_error = false;

    // timings
    int64_t t_load_us = 0;
    int64_t t_mel_us  = 0;
    int64_t t_full_us = 0;
    int     n_full    = 0;
    double  audio_s   = 0.0;
};

// ---------------------------------------------------------------------------
// params
// ---------------------------------------------------------------------------

struct t2_context_params t2_context_default_params(void) {
    t2_context_params p;
    p.use_gpu    = true;
    p.gpu_device = 0;
    p.n_threads  = 0;
    p.flash_attn = true;
    p.n_batch    = 0;
    return p;
}

struct t2_full_params t2_full_default_params(void) {
    t2_full_params p;
    p.language           = nullptr;
    p.transcript_mode    = T2_MODE_VERBATIM;
    p.timestamps         = T2_TIMESTAMPS_NONE;
    p.max_length         = 0;
    p.dither             = true;
    p.n_threads          = 0;
    p.progress_callback  = nullptr;
    p.progress_user_data = nullptr;
    p.segment_callback   = nullptr;
    p.segment_user_data  = nullptr;
    return p;
}

// ---------------------------------------------------------------------------
// init / free
// ---------------------------------------------------------------------------

struct t2_context * t2_init_from_file(const char * path_model, struct t2_context_params params) {
    const int64_t t_start = t2_time_us();
    auto * ctx = new t2_context;
    ctx->cparams = params;
    if (!t2_backend_init(ctx->rt, params) ||
        !t2_model_load(path_model, ctx->model, ctx->vocab, t2_weights_buft(ctx->rt)) ||
        !t2_runtime_alloc(ctx->rt, ctx->model, params.n_batch > 0 ? params.n_batch : 8)) {
        t2_free(ctx);
        return nullptr;
    }
    ctx->t_load_us = t2_time_us() - t_start;
    return ctx;
}

void t2_free(struct t2_context * ctx) {
    if (!ctx) {
        return;
    }
    t2_runtime_free(ctx->rt);
    t2_model_free(ctx->model);
    delete ctx;
}

// ---------------------------------------------------------------------------
// transcription
// ---------------------------------------------------------------------------

static bool is_auto_language(const char * lang) {
    return lang == nullptr || lang[0] == '\0' || strcmp(lang, "auto") == 0 || strcmp(lang, "none") == 0;
}

static bool build_prompt(t2_context * ctx, const t2_full_params & params, std::vector<int32_t> & prompt,
                         std::string & language) {
    const auto & vocab = ctx->vocab;
    language.clear();
    std::string lang_tok = "<|unklang|>";
    if (!is_auto_language(params.language)) {
        language = params.language;
        const auto & langs = ctx->model.languages;
        if (std::find(langs.begin(), langs.end(), language) == langs.end()) {
            std::string all;
            for (const auto & l : langs) {
                all += (all.empty() ? "" : ", ") + l;
            }
            T2_LOG_ERROR("unsupported language '%s'; supported: %s, or auto\n", language.c_str(), all.c_str());
            return false;
        }
        lang_tok = "<|" + language + "|>";
    }
    const char * mode_tok = params.transcript_mode == T2_MODE_CLEAN ? "<|clean|>" : "<|verbatim|>";
    const std::string toks[] = { "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", mode_tok, lang_tok };
    prompt.clear();
    prompt.push_back(vocab.decoder_start_id);
    for (const auto & t : toks) {
        const int32_t id = vocab.token_id(t);
        if (id < 0) {
            T2_LOG_ERROR("prompt token %s is not in the vocabulary\n", t.c_str());
            return false;
        }
        prompt.push_back(id);
    }
    return true;
}

static void reset_results(t2_context * ctx) {
    ctx->text.clear();
    ctx->segments.clear();
    ctx->words.clear();
    ctx->unaligned.clear();
    ctx->align_error.clear();
    ctx->has_align_error = false;
}

// Greedy decoding of `n_seq` sequences (decoder slots 0 .. n_seq-1) in lockstep. Every sequence
// starts with the same prompt and stops at <|endoftext|> or when it reaches max_length tokens.
static int greedy_decode(t2_context * ctx, const std::vector<int32_t> & prompt, int max_length, int n_seq,
                         const std::vector<bool> & skip, std::vector<std::vector<int32_t>> & generated) {
    auto & rt    = ctx->rt;
    auto & model = ctx->model;
    const int n_vocab = model.hp.n_vocab;
    const bool dump   = t2_dump_dir() != nullptr;

    generated.assign(n_seq, {});
    std::vector<int32_t> input;
    for (int s = 0; s < n_seq; ++s) {
        input.insert(input.end(), prompt.begin(), prompt.end());
    }
    std::vector<float> logits;
    std::vector<float> dump_logits; // debug: logits of sequence 0 at every step
    if (!t2_decode(rt, model, input.data(), (int) prompt.size(), 0, n_seq, logits)) {
        return -1;
    }
    std::vector<bool> done = skip;
    int n_past = (int) prompt.size();
    int n_active_seq = n_seq; // sequences in the batch: up to the last unfinished one
    while (true) {
        if (dump && !done[0]) {
            dump_logits.insert(dump_logits.end(), logits.begin(), logits.begin() + n_vocab);
            t2_dump("dec_logits_gen", dump_logits.data(), { (int64_t) (dump_logits.size() / n_vocab), n_vocab });
        }
        input.assign(n_active_seq, ctx->vocab.eos_id);
        for (int s = 0; s < n_active_seq; ++s) {
            if (done[s]) {
                continue;
            }
            const float * l = logits.data() + (size_t) s * n_vocab;
            const int32_t next = (int32_t) (std::max_element(l, l + n_vocab) - l);
            if (next == ctx->vocab.eos_id) {
                done[s] = true;
                continue;
            }
            generated[s].push_back(next);
            input[s] = next;
            if (n_past + 1 >= max_length) {
                done[s] = true; // the sequence (prompt + tokens) reached max_length
            }
        }
        while (n_active_seq > 0 && done[n_active_seq - 1]) {
            --n_active_seq;
        }
        if (n_active_seq == 0) {
            break;
        }
        if (!t2_decode(rt, model, input.data(), 1, n_past, n_active_seq, logits)) {
            return -1;
        }
        ++n_past;
    }
    return 0;
}

static std::string join_texts(const std::vector<std::string> & texts, bool no_space) {
    std::string out;
    for (const auto & t : texts) {
        const std::string s = t2_strip(t);
        if (s.empty()) {
            continue;
        }
        if (!out.empty() && !no_space) {
            out += ' ';
        }
        out += s;
    }
    return out;
}

static bool no_space_language(const std::string & language, const std::vector<std::string> & texts) {
    if (language == "zh" || language == "ja") {
        return true;
    }
    if (!language.empty()) {
        return false;
    }
    std::string unspaced;
    for (const auto & t : texts) {
        unspaced += t2_strip(t);
    }
    return t2_is_cj_script(unspaced);
}

static int run(t2_context * ctx, const t2_full_params & params, const float * samples, int n_samples,
               const char * align_text) {
    const int64_t t_start = t2_time_us();
    reset_results(ctx);
    if (!ctx || !samples || n_samples < 0) {
        return -1;
    }
    auto & model = ctx->model;
    auto & hp    = model.hp;
    auto & vocab = ctx->vocab;

    std::vector<int32_t> prompt;
    std::string          language;
    if (!build_prompt(ctx, params, prompt, language)) {
        return -2;
    }
    const int max_length = std::min(params.max_length > 0 ? params.max_length : hp.max_length, ctx->rt.n_text_ctx);
    const int n_threads  = params.n_threads > 0 ? params.n_threads : ctx->rt.n_threads;
    const bool forced    = align_text != nullptr;
    const t2_timestamps ts_mode = forced && params.timestamps == T2_TIMESTAMPS_NONE ? T2_TIMESTAMPS_BOUNDARY
                                                                                   : params.timestamps;
    const int align_out = ts_mode == T2_TIMESTAMPS_BOUNDARY ? T2_ALIGN_OUT_BOUNDARY
                        : ts_mode == T2_TIMESTAMPS_CTC      ? T2_ALIGN_OUT_CTC
                                                            : T2_ALIGN_OUT_NONE;

    bool chunked = false;
    const auto chunks = t2_split_audio(samples, n_samples, hp.mel.sample_rate, hp.max_clip_s, hp.overlap_s,
                                       hp.min_energy_window, chunked);

    // forced alignment: the text is aligned over all the chunks at the end
    std::vector<t2_align_word>       fa_words;
    t2_align_classes                 fa_classes;
    std::vector<t2_align_chunk_data> fa_chunks;
    if (forced) {
        fa_words = t2_alignment_targets(vocab, align_text, language);
        fa_classes.init(fa_words, vocab.blank_id);
    }

    t2_align_params ap;
    ap.subsampling_factor = hp.sub_factor;
    ap.hop_s              = (double) hp.mel.hop_length / hp.mel.sample_rate;
    ap.window_frames      = hp.window_frames;
    ap.penalty            = hp.penalty;
    ap.min_duration       = hp.min_dur_frames;

    std::vector<float>       feats;
    double                   word_offset_s = 0.0; // transformers offsets each chunk by its mel frames * hop
    std::vector<std::string> errors;
    const int                n_chunks = (int) chunks.size();
    const int                n_batch  = forced ? 1 : ctx->rt.n_seq_max;
    bool                     aborted  = false;

    for (int g0 = 0; g0 < n_chunks && !aborted; g0 += n_batch) {
        const int n_group = std::min(n_batch, n_chunks - g0);
        std::vector<t2_encoder_out> enc(n_group);
        std::vector<int>            n_frames(n_group, 0);

        // encode every chunk of the group into its decoder slot
        for (int b = 0; b < n_group; ++b) {
            const auto & ch = chunks[g0 + b];
            const int64_t t_mel = t2_time_us();
            n_frames[b] = t2_compute_features(hp.mel, model.mel_filters.data(), model.window.data(),
                                              samples + ch.start, ch.end - ch.start, params.dither, n_threads, feats);
            ctx->t_mel_us += t2_time_us() - t_mel;
            if (n_frames[b] == 0) {
                ctx->rt.n_enc[forced ? 0 : b] = 0;
                continue;
            }
            if (!t2_encode(ctx->rt, model, feats.data(), n_frames[b], align_out, forced ? -1 : b, enc[b])) {
                return -3;
            }
            if (forced) {
                fa_chunks.emplace_back();
                t2_align_collect(fa_classes, enc[b].ctc_logits.data(), enc[b].n_enc, hp.n_ctc_vocab, enc[b].n_mel,
                                 hp.sub_factor, align_out == T2_ALIGN_OUT_BOUNDARY ? enc[b].bnd_logits.data() : nullptr,
                                 fa_chunks.back());
                enc[b].ctc_logits.clear();
                enc[b].bnd_logits.clear();
            }
        }

        // decode the group's chunks together
        std::vector<std::vector<int32_t>> tokens(n_group);
        if (!forced) {
            // chunks without frames (too short) keep their slot but are not decoded
            std::vector<bool> skip(n_group);
            for (int b = 0; b < n_group; ++b) {
                skip[b] = n_frames[b] == 0;
            }
            if (greedy_decode(ctx, prompt, max_length, n_group, skip, tokens) != 0) {
                return -4;
            }
        }

        for (int b = 0; b < n_group && !aborted; ++b) {
            const auto & ch = chunks[g0 + b];
            t2_segment seg;
            seg.t0 = (double) ch.start / hp.mel.sample_rate;
            seg.t1 = (double) ch.end / hp.mel.sample_rate;
            if (!forced && n_frames[b] > 0) {
                seg.tokens = tokens[b];
                std::vector<int32_t> seq = prompt;
                seq.insert(seq.end(), seg.tokens.begin(), seg.tokens.end());
                seg.text = vocab.decode(seq, true);

                if (align_out != T2_ALIGN_OUT_NONE && !seg.text.empty()) {
                    const int64_t t_al = t2_time_us();
                    const auto targets = t2_alignment_targets(vocab, seg.text, language);
                    std::vector<t2_timed_word> timed;
                    std::vector<std::string>   unaligned;
                    std::string                err;
                    t2_align_chunk(ap, targets, enc[b].ctc_logits.data(), enc[b].n_enc, hp.n_ctc_vocab, vocab.blank_id,
                                   align_out == T2_ALIGN_OUT_BOUNDARY ? enc[b].bnd_logits.data() : nullptr,
                                   enc[b].n_mel, timed, unaligned, err);
                    for (auto & w : timed) {
                        w.t0 = std::round((word_offset_s + w.t0) * 100.0) / 100.0;
                        w.t1 = std::round((word_offset_s + w.t1) * 100.0) / 100.0;
                        ctx->words.push_back(std::move(w));
                    }
                    for (auto & u : unaligned) {
                        ctx->unaligned.push_back(std::move(u));
                    }
                    if (!err.empty()) {
                        errors.push_back(err);
                    }
                    ctx->rt.t_align_us += t2_time_us() - t_al;
                    ctx->rt.n_align++;
                }
            }
            word_offset_s += n_frames[b] * ap.hop_s;
            ctx->segments.push_back(std::move(seg));
            if (params.segment_callback && !forced) {
                if (!params.segment_callback(ctx, (int) ctx->segments.size() - 1, params.segment_user_data)) {
                    aborted = true;
                }
            }
        }
        if (params.progress_callback) {
            params.progress_callback(ctx, (int) (100 * (g0 + n_group) / n_chunks), params.progress_user_data);
        }
    }

    if (forced) {
        const int64_t t_al = t2_time_us();
        std::string err;
        t2_align_text(ap, fa_words, fa_classes, fa_chunks, ctx->words, ctx->unaligned, err);
        for (auto & w : ctx->words) {
            w.t0 = std::round(w.t0 * 100.0) / 100.0;
            w.t1 = std::round(w.t1 * 100.0) / 100.0;
        }
        if (!err.empty()) {
            errors.push_back(err);
        }
        ctx->rt.t_align_us += t2_time_us() - t_al;
        ctx->rt.n_align++;
        ctx->text = t2_strip(align_text);
    } else {
        std::vector<std::string> texts;
        for (const auto & s : ctx->segments) {
            texts.push_back(s.text);
        }
        ctx->text = join_texts(texts, no_space_language(language, texts));
    }
    if (!errors.empty()) {
        for (const auto & e : errors) {
            ctx->align_error += (ctx->align_error.empty() ? "" : " ") + e;
        }
        ctx->has_align_error = true;
    }

    ctx->audio_s += (double) n_samples / hp.mel.sample_rate;
    ctx->t_full_us += t2_time_us() - t_start;
    ctx->n_full++;
    return 0;
}

int t2_full(struct t2_context * ctx, struct t2_full_params params, const float * samples, int n_samples) {
    return run(ctx, params, samples, n_samples, nullptr);
}

int t2_align(struct t2_context * ctx, struct t2_full_params params, const float * samples, int n_samples,
             const char * text) {
    if (!text) {
        return -1;
    }
    return run(ctx, params, samples, n_samples, text);
}

// ---------------------------------------------------------------------------
// results
// ---------------------------------------------------------------------------

const char * t2_full_get_text(struct t2_context * ctx) {
    return ctx->text.c_str();
}

int t2_full_n_segments(struct t2_context * ctx) {
    return (int) ctx->segments.size();
}

const char * t2_full_get_segment_text(struct t2_context * ctx, int i) {
    return ctx->segments.at(i).text.c_str();
}

double t2_full_get_segment_t0(struct t2_context * ctx, int i) {
    return ctx->segments.at(i).t0;
}

double t2_full_get_segment_t1(struct t2_context * ctx, int i) {
    return ctx->segments.at(i).t1;
}

int t2_full_n_tokens(struct t2_context * ctx, int i) {
    return (int) ctx->segments.at(i).tokens.size();
}

int t2_full_get_token_id(struct t2_context * ctx, int i, int j) {
    return ctx->segments.at(i).tokens.at(j);
}

int t2_full_n_words(struct t2_context * ctx) {
    return (int) ctx->words.size();
}

const char * t2_full_get_word_text(struct t2_context * ctx, int i) {
    return ctx->words.at(i).text.c_str();
}

double t2_full_get_word_t0(struct t2_context * ctx, int i) {
    return ctx->words.at(i).t0;
}

double t2_full_get_word_t1(struct t2_context * ctx, int i) {
    return ctx->words.at(i).t1;
}

int t2_full_n_unaligned_words(struct t2_context * ctx) {
    return (int) ctx->unaligned.size();
}

const char * t2_full_get_unaligned_word_text(struct t2_context * ctx, int i) {
    return ctx->unaligned.at(i).c_str();
}

const char * t2_full_get_alignment_error(struct t2_context * ctx) {
    return ctx->has_align_error ? ctx->align_error.c_str() : nullptr;
}

// ---------------------------------------------------------------------------
// info
// ---------------------------------------------------------------------------

int t2_n_vocab(struct t2_context * ctx) {
    return (int) ctx->vocab.main.tokens.size();
}

const char * t2_token_to_str(struct t2_context * ctx, int id) {
    if (id < 0 || id >= (int) ctx->vocab.main.tokens.size()) {
        return nullptr;
    }
    return ctx->vocab.main.tokens[id].c_str();
}

int t2_n_languages(struct t2_context * ctx) {
    return (int) ctx->model.languages.size();
}

const char * t2_language_str(struct t2_context * ctx, int i) {
    return ctx->model.languages.at(i).c_str();
}

const char * t2_model_name(struct t2_context * ctx) {
    return ctx->model.name.c_str();
}

const char * t2_backend_name(struct t2_context * ctx) {
    if (ctx->rt.backend_gpu) {
        return ggml_backend_name(ctx->rt.backend_gpu);
    }
    return ggml_backend_name(ctx->rt.backend_cpu);
}

void t2_print_timings(struct t2_context * ctx) {
    const auto & rt = ctx->rt;
    T2_LOG_INFO("\n");
    T2_LOG_INFO("%s:     load time = %8.2f ms\n", __func__, ctx->t_load_us / 1e3);
    T2_LOG_INFO("%s:      mel time = %8.2f ms\n", __func__, ctx->t_mel_us / 1e3);
    T2_LOG_INFO("%s:   encode time = %8.2f ms / %5d runs (%8.2f ms per run)\n", __func__, rt.t_encode_us / 1e3,
                rt.n_encode, rt.n_encode ? rt.t_encode_us / 1e3 / rt.n_encode : 0.0);
    T2_LOG_INFO("%s:   decode time = %8.2f ms / %5d runs (%8.2f ms per run)\n", __func__, rt.t_decode_us / 1e3,
                rt.n_decode, rt.n_decode ? rt.t_decode_us / 1e3 / rt.n_decode : 0.0);
    T2_LOG_INFO("%s:    align time = %8.2f ms / %5d runs (%8.2f ms per run)\n", __func__, rt.t_align_us / 1e3,
                rt.n_align, rt.n_align ? rt.t_align_us / 1e3 / rt.n_align : 0.0);
    const double total = ctx->t_full_us / 1e6;
    T2_LOG_INFO("%s:    total time = %8.2f ms for %.2f s of audio (RTFx %.1f)\n", __func__, ctx->t_full_us / 1e3,
                ctx->audio_s, total > 0 ? ctx->audio_s / total : 0.0);
}

void t2_reset_timings(struct t2_context * ctx) {
    ctx->t_mel_us = ctx->t_full_us = 0;
    ctx->n_full   = 0;
    ctx->audio_s  = 0.0;
    ctx->rt.t_encode_us = ctx->rt.t_decode_us = ctx->rt.t_align_us = 0;
    ctx->rt.n_encode = ctx->rt.n_decode = ctx->rt.n_align = 0;
}

const char * t2_print_system_info(void) {
    static std::string s;
    s.clear();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        s += t2_format("%s%s (%s)", s.empty() ? "" : ", ", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
    }
    return s.c_str();
}

// ---------------------------------------------------------------------------
// audio
// ---------------------------------------------------------------------------

int t2_load_audio_file(const char * path, float ** samples, int * n_samples) {
    if (!path || !samples || !n_samples) {
        return -1;
    }
    std::vector<float> pcm;
    std::string err;
    if (!t2_load_audio(path, T2_SAMPLE_RATE, pcm, err)) {
        T2_LOG_ERROR("%s\n", err.c_str());
        return -1;
    }
    *samples = (float *) malloc(sizeof(float) * std::max<size_t>(1, pcm.size()));
    if (!*samples) {
        return -1;
    }
    memcpy(*samples, pcm.data(), sizeof(float) * pcm.size());
    *n_samples = (int) pcm.size();
    return 0;
}

void t2_free_audio(float * samples) {
    free(samples);
}
