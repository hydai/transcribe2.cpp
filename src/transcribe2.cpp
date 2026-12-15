// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
//
// Portions of this file are derived from Hugging Face transformers and modified for this project:
//
// * The beam search is ported from GenerationMixin._beam_search (src/transformers/generation/utils.py).
//     Copyright 2020 The Google AI Language Team Authors, Facebook AI Research authors and
//     The HuggingFace Inc. team. Copyright (c) 2020, NVIDIA CORPORATION. All rights reserved.
//     Licensed under the Apache License, Version 2.0.
//
// * The decoder prompt and the joining of chunk transcripts follow CohereAsrV2Processor
//   (src/transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py).
//     Copyright 2026 Cohere and the HuggingFace Inc. team. All rights reserved.
//     Licensed under the Apache License, Version 2.0.

#include "transcribe2.h"

#include "t2-context.h"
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

#ifdef T2_USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#endif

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
    p.beam_size          = 1;
    p.length_penalty     = 1.0f;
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

bool t2_is_auto_language(const char * lang) {
    return lang == nullptr || lang[0] == '\0' || strcmp(lang, "auto") == 0 || strcmp(lang, "none") == 0;
}

bool t2_build_prompt(t2_context * ctx, const char * lang, enum t2_transcript_mode mode, std::vector<int32_t> & prompt,
                     std::string & language) {
    const auto & vocab = ctx->vocab;
    language.clear();
    std::string lang_tok = "<|unklang|>";
    if (!t2_is_auto_language(lang)) {
        language = lang;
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
    const char * mode_tok = mode == T2_MODE_CLEAN ? "<|clean|>" : "<|verbatim|>";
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

int32_t t2_greedy_token(const float * logits, int n_vocab) {
#ifdef T2_USE_ACCELERATE
    // vDSP_maxvi picks the first maximum for unit stride, but its NaN
    // handling differs from max_element. Keep this check vectorizable.
    bool has_nan = false;
    for (int i = 0; i < n_vocab; ++i) {
        has_nan |= std::isnan(logits[i]);
    }
    if (!has_nan) {
        float value;
        vDSP_Length index;
        vDSP_maxvi(logits, 1, &value, &index, n_vocab);
        return (int32_t) index;
    }
#endif
    return (int32_t) (std::max_element(logits, logits + n_vocab) - logits);
}

// Greedy decoding of `n_seq` sequences (decoder slots 0 .. n_seq-1) in lockstep. Every sequence
// starts with the same prompt and stops at <|endoftext|> or when it reaches max_length tokens.
int t2_greedy_decode(t2_context * ctx, const std::vector<int32_t> & prompt, int max_length, int n_seq,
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
    // A shrinking batch discards any pending steps. Without a second
    // scheduler, keep multi-chunk decodes at four steps and use the extra
    // step for a single chunk. With one, Metal starts each chain without
    // waiting for the CPU, so shorter chains discard less after the end.
    t2_decoder_graph step;
    if (rt.sched_alt) {
        step.lookahead = n_seq == 1 ? 1 : 2;
    } else {
        step.lookahead = n_seq == 1 ? t2_decoder_graph::max_steps : 4;
    }
    while (true) {
        if (dump && !done[0]) {
            dump_logits.insert(dump_logits.end(), logits.begin(), logits.begin() + n_vocab);
            t2_dump("dec_logits_gen", dump_logits.data(), { (int64_t) (dump_logits.size() / n_vocab), n_vocab });
        }
        // An already finished slot will never contribute another token.
        // Keep its predicted input so it cannot invalidate the other slots.
        if (step.next_pos == n_past && (int) step.predicted.size() == n_active_seq) {
            input = step.predicted;
        } else {
            input.assign(n_active_seq, ctx->vocab.eos_id);
        }
        for (int s = 0; s < n_active_seq; ++s) {
            if (done[s]) {
                continue;
            }
            const float * l = logits.data() + (size_t) s * n_vocab;
            const int32_t next = t2_greedy_token(l, n_vocab);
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
        if (!t2_decode(rt, model, input.data(), 1, n_past, n_active_seq, logits, &step, max_length - n_past - 1)) {
            return -1;
        }
        ++n_past;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// beam search (transformers' GenerationMixin._beam_search, batch size 1 per chunk:
// length_penalty, early_stopping=False, 2*num_beams candidates per step; float32 arithmetic)
// ---------------------------------------------------------------------------

namespace {

struct beam_chunk {
    std::vector<std::vector<int32_t>> running;   // generated tokens of the running beams
    std::vector<float>                running_scores;
    std::vector<std::vector<int32_t>> fin;       // the best finished hypotheses (generated tokens)
    std::vector<float>                fin_scores;
    std::vector<bool>                 fin_done;
    bool                              improvable = true; // !early-stop heuristic satisfied
    bool                              done       = false;
};

void log_softmax_f32(const float * x, int n, float * out) {
    float mx = -INFINITY;
#ifdef T2_USE_ACCELERATE
    vDSP_maxv(x, 1, &mx, n);
#else
    for (int i = 0; i < n; ++i) {
        mx = std::max(mx, x[i]);
    }
#endif
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += std::exp((double) (x[i] - mx));
    }
    const float lse = (float) std::log(sum);
    for (int i = 0; i < n; ++i) {
        out[i] = x[i] - mx - lse;
    }
}

} // namespace

std::vector<t2_beam_candidate> t2_beam_candidates(const float * logits, int n_vocab,
                                                  const std::vector<float> & running_scores, int n_threads) {
    const int N = (int) running_scores.size();
    const int K = 2 * N;
    const int per_beam = std::min(n_vocab, K);
    std::vector<t2_beam_candidate> all((size_t) N * per_beam);
    int jobs = 1;
#ifdef T2_USE_ACCELERATE
    jobs = std::max(1, std::min(n_threads, N));
#endif
    auto better = [](const t2_beam_candidate & a, const t2_beam_candidate & c) {
        if (a.score != c.score) {
            return a.score > c.score;
        }
        return a.beam != c.beam ? a.beam < c.beam : a.token < c.token;
    };
    // Each task owns its scratch space and writes only its beams' candidate ranges.
    auto score_rows = [&](size_t job) {
        std::vector<float> lp(n_vocab);
#ifndef T2_USE_ACCELERATE
        std::vector<int32_t> idx(n_vocab);
#endif
        for (int b = (int) job; b < N; b += jobs) {
            log_softmax_f32(logits + (size_t) b * n_vocab, n_vocab, lp.data());
#ifdef T2_USE_ACCELERATE
            for (int v = 0; v < n_vocab; ++v) {
                lp[v] += running_scores[b];
            }
            // Keep the worst retained candidate at the root. Later tokens
            // lose ties, and the final sort below orders all retained rows.
            auto first = all.begin() + (size_t) b * per_beam;
            auto last = first + per_beam;
            for (int v = 0; v < per_beam; ++v) {
                first[v] = { lp[v], b, v };
            }
            std::make_heap(first, last, better);
            for (int v = per_beam; v < n_vocab; ++v) {
                if (lp[v] > first->score) {
                    std::pop_heap(first, last, better);
                    *(last - 1) = { lp[v], b, v };
                    std::push_heap(first, last, better);
                }
            }
#else
            for (int v = 0; v < n_vocab; ++v) {
                lp[v] += running_scores[b];
                idx[v] = v;
            }
            std::partial_sort(idx.begin(), idx.begin() + per_beam, idx.end(), [&](int32_t a, int32_t c) {
                return lp[a] > lp[c] || (lp[a] == lp[c] && a < c);
            });
            for (int k = 0; k < per_beam; ++k) {
                all[(size_t) b * per_beam + k] = { lp[idx[k]], b, idx[k] };
            }
#endif
        }
    };
    if (jobs == 1) {
        score_rows(0);
#ifdef T2_USE_ACCELERATE
    } else {
        dispatch_apply_f(jobs, DISPATCH_APPLY_AUTO, &score_rows, [](void * ctx, size_t i) {
            (*static_cast<decltype(score_rows) *>(ctx))(i);
        });
#endif
    }
    std::stable_sort(all.begin(), all.end(), better);
    all.resize(K);
    return all;
}

namespace {

// one step for one chunk: logits [N][V] of the running beams -> parents / tokens of the next running beams
void beam_step(beam_chunk & bc, const float * logits, int n_vocab, int cur_len, int prompt_len, int max_length,
               int32_t eos, float length_penalty, int32_t * parents, int32_t * tokens, int n_threads) {
    const int N = (int) bc.running.size();
    const int K = 2 * N; // max(2, 1 + n_eos) * num_beams
    const auto all = t2_beam_candidates(logits, n_vocab, bc.running_scores, n_threads);

    std::vector<bool> hits(K);
    bool all_hit = true;
    for (int k = 0; k < K; ++k) {
        hits[k] = all[k].token == eos || cur_len + 1 >= max_length;
        all_hit = all_hit && hits[k];
    }

    // the best N unfinished continuations keep running
    std::vector<float> run_scores(K);
    std::vector<int>   order(K);
    for (int k = 0; k < K; ++k) {
        run_scores[k] = all[k].score + (hits[k] ? -1.0e9f : 0.0f);
        order[k] = k;
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int c) { return run_scores[a] > run_scores[c]; });

    // finished hypotheses: the top N candidates that hit EOS / max_length compete with the kept ones
    const float denom = (float) std::pow((double) (cur_len + 1 - prompt_len), (double) length_penalty);
    struct fin_item {
        float                score;
        bool                 done;
        std::vector<int32_t> seq;
    };
    std::vector<fin_item> merged;
    merged.reserve(N + K);
    for (int j = 0; j < N; ++j) {
        merged.push_back({ bc.fin_scores[j], bc.fin_done[j], bc.fin[j] });
    }
    for (int k = 0; k < K; ++k) {
        const bool eligible = hits[k] && k < N;
        float sc = all[k].score / denom;
        if (!bc.improvable) {
            sc += -1.0e9f;
        }
        if (!eligible) {
            sc += -1.0e9f;
        }
        std::vector<int32_t> seq = bc.running[all[k].beam];
        seq.push_back(all[k].token);
        merged.push_back({ sc, eligible, std::move(seq) });
    }
    std::stable_sort(merged.begin(), merged.end(), [](const fin_item & a, const fin_item & c) { return a.score > c.score; });

    std::vector<std::vector<int32_t>> new_running(N);
    std::vector<float> new_scores(N);
    for (int i = 0; i < N; ++i) {
        const auto & c = all[order[i]];
        new_running[i] = bc.running[c.beam];
        new_running[i].push_back(c.token);
        new_scores[i] = run_scores[order[i]];
        parents[i] = c.beam;
        tokens[i]  = c.token;
    }
    bc.running.swap(new_running);
    bc.running_scores.swap(new_scores);
    for (int j = 0; j < N; ++j) {
        bc.fin[j]        = std::move(merged[j].seq);
        bc.fin_scores[j] = merged[j].score;
        bc.fin_done[j]   = merged[j].done;
    }

    // early-stop heuristic (early_stopping=False): can the best running beam still beat a finished one?
    const int   new_len = cur_len + 1;
    const float best    = bc.running_scores[0] / (float) std::pow((double) (new_len - prompt_len), (double) length_penalty);
    const float worst   = *std::min_element(bc.fin_scores.begin(), bc.fin_scores.end());
    bool any = false;
    for (int j = 0; j < N; ++j) {
        any = any || best > (bc.fin_done[j] ? worst : -1.0e9f);
    }
    bc.improvable = bc.improvable && any;
    bc.done       = !(bc.improvable && !all_hit);
}

} // namespace

// Beam search over `n_chunks` chunks whose beams occupy the decoder slots [c*N, c*N + N).
static int beam_decode(t2_context * ctx, const std::vector<int32_t> & prompt, int max_length, int n_chunks, int N,
                       float length_penalty, const std::vector<bool> & skip, std::vector<std::vector<int32_t>> & out,
                       int n_threads) {
    auto & rt    = ctx->rt;
    auto & model = ctx->model;
    const int     n_vocab = model.hp.n_vocab;
    const int     P       = (int) prompt.size();
    const int32_t eos     = ctx->vocab.eos_id;

    std::vector<beam_chunk> bc(n_chunks);
    for (int c = 0; c < n_chunks; ++c) {
        bc[c].running.assign(N, {});
        bc[c].running_scores.assign(N, -1.0e9f);
        bc[c].running_scores[0] = 0.0f; // only the first beam is expanded at the first step
        bc[c].fin.assign(N, {});
        bc[c].fin_scores.assign(N, -1.0e9f);
        bc[c].fin_done.assign(N, false);
        bc[c].done = skip[c];
    }

    // prefill: every beam starts with the prompt
    std::vector<int32_t> input;
    for (int s = 0; s < n_chunks * N; ++s) {
        input.insert(input.end(), prompt.begin(), prompt.end());
    }
    std::vector<float> logits;
    if (!t2_decode(rt, model, input.data(), P, 0, n_chunks * N, logits)) {
        return -1;
    }
    int cur_len  = P;
    int n_active = n_chunks; // chunks in the batch: up to the last unfinished one
    std::vector<int32_t> parents(N), tokens(N);
    // Shared KV reordering does not reset the scheduler. Reuse just one
    // indexed step per call: beam parents still depend on the CPU scores.
    t2_decoder_graph step;
    auto * graph = t2_shared_kv_reorder(rt, model) ? &step : nullptr;
    while (true) {
        const int n_slots = n_active * N;
        std::vector<int32_t> src(n_slots), next(n_slots, eos);
        for (int s = 0; s < n_slots; ++s) {
            src[s] = s;
        }
        for (int c = 0; c < n_active; ++c) {
            if (bc[c].done) {
                continue;
            }
            beam_step(bc[c], logits.data() + (size_t) c * N * n_vocab, n_vocab, cur_len, P, max_length, eos,
                      length_penalty, parents.data(), tokens.data(), n_threads);
            for (int b = 0; b < N; ++b) {
                src[c * N + b]  = c * N + parents[b];
                next[c * N + b] = tokens[b];
            }
        }
        while (n_active > 0 && bc[n_active - 1].done) {
            --n_active;
        }
        if (n_active == 0) {
            break;
        }
        // the caches hold positions [0, cur_len); the new tokens go to position cur_len
        if (!t2_kv_reorder(rt, model, src.data(), n_active * N, cur_len) ||
            !t2_decode(rt, model, next.data(), 1, cur_len, n_active * N, logits, graph)) {
            return -1;
        }
        ++cur_len;
    }

    out.assign(n_chunks, {});
    for (int c = 0; c < n_chunks; ++c) {
        if (skip[c]) {
            continue;
        }
        out[c] = bc[c].fin[0];
        if (!out[c].empty() && out[c].back() == eos) {
            out[c].pop_back();
        }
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
    if (!t2_build_prompt(ctx, params.language, params.transcript_mode, prompt, language)) {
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
    std::vector<std::vector<float>> group_feats; // features of every chunk of a batched encoder group
    double                   word_offset_s = 0.0; // transformers offsets each chunk by its mel frames * hop
    std::vector<std::string> errors;
    const int                n_chunks = (int) chunks.size();
    const int                n_beams  = forced ? 1 : std::max(1, std::min(params.beam_size, ctx->rt.n_seq_max));
    const int                n_batch  = forced ? 1 : std::max(1, ctx->rt.n_seq_max / n_beams);
    if (!forced && !t2_prepare_kv(ctx->rt, model, std::min(n_chunks, n_batch) * n_beams)) {
        return -3;
    }
    if (params.beam_size > ctx->rt.n_seq_max) {
        T2_LOG_WARN("%s: beam size %d limited to the decoder batch capacity %d (t2_context_params.n_batch)\n",
                    __func__, params.beam_size, ctx->rt.n_seq_max);
    }
    bool                     aborted  = false;

    // Forced alignment has one chunk per group and no decoder. Keep the
    // frame count with its chunk so a prepared input can cross that boundary.
    std::vector<int> frame_counts(n_chunks, -1); // -1: pending, 0: too short
    for (int g0 = 0; g0 < n_chunks && !aborted; g0 += n_batch) {
        const int n_group = std::min(n_batch, n_chunks - g0);
        std::vector<t2_encoder_out> enc(n_group);
        int * n_frames = frame_counts.data() + g0;

        auto prepare_mel = [&](int b) {
            const auto & ch = chunks[g0 + b];
            const int64_t t_mel = t2_time_us();
            n_frames[b] = t2_compute_features(hp.mel, model.mel_filters.data(), model.window.data(),
                                              samples + ch.start, ch.end - ch.start, params.dither, n_threads, feats);
            ctx->t_mel_us += t2_time_us() - t_mel;
        };

        // Metal can run the chunks of a group through one encoder graph. Their
        // features are computed first, without overlapping the GPU.
        const bool batch_enc = !forced && n_group > 1 && t2_can_batch_encode(ctx->rt, model, align_out);
        if (batch_enc) {
            group_feats.resize(n_group);
            std::vector<t2_encoder_chunk> batch;
            std::vector<t2_encoder_out *> outs;
            for (int b = 0; b < n_group; ++b) {
                const auto & ch = chunks[g0 + b];
                const int64_t t_mel = t2_time_us();
                n_frames[b] = t2_compute_features(hp.mel, model.mel_filters.data(), model.window.data(),
                                                  samples + ch.start, ch.end - ch.start, params.dither, n_threads,
                                                  group_feats[b]);
                ctx->t_mel_us += t2_time_us() - t_mel;
                if (n_frames[b] == 0) {
                    for (int s = 0; s < n_beams; ++s) {
                        ctx->rt.n_enc[b * n_beams + s] = 0;
                    }
                } else if (t2_encoder_frames(model, n_frames[b]) < t2_enc_batch_min_frames) {
                    if (!t2_encode(ctx->rt, model, group_feats[b].data(), n_frames[b], align_out, b * n_beams,
                                   n_beams, enc[b], {}, nullptr, true)) {
                        return -3;
                    }
                } else {
                    batch.push_back({ group_feats[b].data(), n_frames[b], b * n_beams });
                    outs.push_back(&enc[b]);
                }
            }
            for (size_t i = 0; i < batch.size(); i += t2_enc_batch_max_chunks) {
                const size_t n = std::min(batch.size() - i, (size_t) t2_enc_batch_max_chunks);
                const std::vector<t2_encoder_chunk> part(batch.begin() + i, batch.begin() + i + n);
                const std::vector<t2_encoder_out *> part_outs(outs.begin() + i, outs.begin() + i + n);
                const bool ok = n == 1 ? t2_encode(ctx->rt, model, part[0].mel, part[0].n_frames, align_out,
                                                   part[0].slot, n_beams, *part_outs[0], {}, nullptr, true)
                                       : t2_encode_batch(ctx->rt, model, part, align_out, n_beams, part_outs);
                if (!ok) {
                    return -3;
                }
            }
        }

        // Encode in order. The previous encoder may have already prepared
        // this chunk in the same feature buffer while the GPU was busy.
        for (int b = 0; !batch_enc && b < n_group; ++b) {
            if (n_frames[b] < 0) {
                prepare_mel(b);
            }
            if (n_frames[b] == 0) {
                for (int s = 0; !forced && s < n_beams; ++s) {
                    ctx->rt.n_enc[b * n_beams + s] = 0;
                }
                continue;
            }
            auto prepare_next = [&]() {
                if (b + 1 < n_group || (forced && g0 + b + 1 < n_chunks)) {
                    prepare_mel(b + 1);
                }
            };
            if (!t2_encode(ctx->rt, model, feats.data(), n_frames[b], align_out, forced ? -1 : b * n_beams, n_beams,
                           enc[b], prepare_next, forced ? &fa_classes.ids : nullptr, !forced)) {
                return -3;
            }
            if (forced) {
                fa_chunks.emplace_back();
                t2_align_collect(fa_classes, enc[b].ctc_logits.data(), enc[b].n_enc, enc[b].n_ctc, enc[b].n_mel,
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
            const int rc = n_beams > 1
                ? beam_decode(ctx, prompt, max_length, n_group, n_beams, params.length_penalty, skip, tokens, n_threads)
                : t2_greedy_decode(ctx, prompt, max_length, n_group, skip, tokens);
            if (rc != 0) {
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
                    t2_align_classes classes;
                    classes.init(targets, vocab.blank_id);
                    if (!t2_project_ctc(ctx->rt, model, enc[b], classes.ids)) {
                        return -3;
                    }
                    t2_align_chunk(ap, targets, classes, enc[b].ctc_logits.data(), enc[b].n_enc, enc[b].n_ctc,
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
    std::string err;
    float * pcm = t2_load_audio(path, T2_SAMPLE_RATE, *n_samples, err);
    if (!pcm) {
        T2_LOG_ERROR("%s\n", err.c_str());
        return -1;
    }
    *samples = pcm;
    return 0;
}

void t2_free_audio(float * samples) {
    free(samples);
}
