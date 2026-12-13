// SPDX-License-Identifier: Apache-2.0 AND MIT
// Copyright 2026 The transcribe2.cpp Authors
//
// The LocalAgreement policy and the de-duplication of re-transcribed words follow whisper_streaming
// (https://github.com/ufal/whisper_streaming, whisper_online.py: HypothesisBuffer, OnlineASRProcessor),
// re-implemented and modified for this project.
//   Copyright (c) 2023 ÚFAL.
//   Licensed under the MIT License; see THIRD_PARTY_NOTICES.md for the full text.
//
//
// Streaming transcription on top of the offline model (see docs/streaming.md):
// LocalAgreement-n over re-transcriptions of a sliding buffer, committed words forced as decoder
// prefix, buffer trimming between words using the model's word timestamps, energy-VAD endpointing.
#include "transcribe2.h"

#include "t2-align.h"
#include "t2-common.h"
#include "t2-context.h"
#include "t2-mel.h"
#include "t2-model.h"
#include "t2-vad.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct sword {
    std::string text;
    double      t0 = 0.0, t1 = 0.0; // absolute seconds
    bool        space_before = true;
    bool        timed        = true;  // has a time from the aligner (punctuation-only words do not)
    double      commit_time  = 0.0;
};

bool is_sentence_end(const std::string & w) {
    static const char * ends[] = { ".", "?", "!", "\xE3\x80\x82" /* 。 */, "\xEF\xBC\x9F" /* ？ */, "\xEF\xBC\x81" /* ！ */,
                                   "\xD8\x9F" /* ؟ */, "\xE2\x80\xA6" /* … */ };
    for (const char * e : ends) {
        const size_t n = strlen(e);
        if (w.size() >= n && w.compare(w.size() - n, n, e) == 0) {
            return true;
        }
    }
    return false;
}

} // namespace

struct t2_stream {
    t2_context *         ctx = nullptr;
    t2_stream_params     p;
    std::string          language; // empty: detect
    std::vector<int32_t> prompt;
    int                  sr = 16000;

    // audio buffer [buf_start, buf_start + buf.size()) in absolute samples
    std::vector<float> buf;
    int64_t            buf_start   = 0;
    int64_t            n_fed       = 0;
    int64_t            last_update = 0;
    t2_vad             vad;

    std::vector<sword>              committed;
    size_t                          first_in_buffer = 0; // committed[first_in_buffer..] lie inside the buffer
    std::vector<std::vector<sword>> history;             // uncommitted words of the previous hypotheses
    std::vector<sword>              pending;             // uncommitted words of the last hypothesis

    std::string text, new_text, partial;
    bool        line_open = false;
    bool        endpoint  = false;
    int         n_new     = 0;

    std::vector<float> feats;
    t2_encoder_out     enc;
    int                reserved_frames = 0;

    double t_start() const { return (double) buf_start / sr; }
    double t_end() const { return (double) (buf_start + (int64_t) buf.size()) / sr; }
    double now() const { return (double) n_fed / sr; }
    int64_t frame_of(double t) const { return (int64_t) std::floor(t * sr / vad.frame_len); }
};

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

static std::string join_words(const std::vector<sword> & words, size_t from, size_t to, bool line_open) {
    std::string s;
    for (size_t i = from; i < to; ++i) {
        if ((line_open || !s.empty()) && words[i].space_before) {
            s += ' ';
        }
        s += words[i].text;
    }
    return s;
}

static void commit_word(t2_stream * st, sword w) {
    if (st->line_open && w.space_before) {
        st->text += ' ';
        st->new_text += ' ';
    }
    st->text += w.text;
    st->new_text += w.text;
    st->line_open   = true;
    w.commit_time   = st->now();
    st->committed.push_back(std::move(w));
    st->n_new++;
}

static void close_line(t2_stream * st) {
    if (st->line_open) {
        st->text += '\n';
        st->new_text += '\n';
        st->line_open = false;
    }
}

// drop the audio before absolute time t (the committed words before it leave the buffer)
static void cut_buffer(t2_stream * st, double t) {
    const int64_t cut = std::min<int64_t>((int64_t) std::llround(t * st->sr), st->buf_start + (int64_t) st->buf.size());
    if (cut <= st->buf_start) {
        return;
    }
    st->buf.erase(st->buf.begin(), st->buf.begin() + (cut - st->buf_start));
    st->buf_start = cut;
    while (st->first_in_buffer < st->committed.size() && st->committed[st->first_in_buffer].t0 < st->t_start()) {
        st->first_in_buffer++;
    }
    st->vad.forget_before(st->frame_of(st->t_start()) - 1);
}

// transcribe the buffer with `prefix` forced after the prompt; words with absolute times
static bool transcribe_buffer(t2_stream * st, const std::vector<int32_t> & prefix, std::vector<sword> & words) {
    t2_context * ctx   = st->ctx;
    auto &       model = ctx->model;
    const auto & hp    = model.hp;
    words.clear();

    const int align_out = st->p.timestamps == T2_TIMESTAMPS_CTC ? T2_ALIGN_OUT_CTC : T2_ALIGN_OUT_BOUNDARY;
    const int64_t t_mel = t2_time_us();
    const int n_frames = t2_compute_features(hp.mel, model.mel_filters.data(), model.window.data(), st->buf.data(),
                                             (int64_t) st->buf.size(), st->p.dither, ctx->rt.n_threads, st->feats);
    ctx->t_mel_us += t2_time_us() - t_mel;
    if (n_frames == 0) {
        return true;
    }
    if (!t2_prepare_kv(ctx->rt, model, 1) ||
        !t2_reserve_stream_encoder(ctx->rt, model, n_frames, align_out, st->reserved_frames) ||
        !t2_encode(ctx->rt, model, st->feats.data(), n_frames, align_out, 0, 1, st->enc)) {
        return false;
    }
    std::vector<int32_t> pp = st->prompt;
    pp.insert(pp.end(), prefix.begin(), prefix.end());
    std::vector<std::vector<int32_t>> gen;
    if (t2_greedy_decode(ctx, pp, ctx->rt.n_text_ctx, 1, { false }, gen) != 0) {
        return false;
    }
    std::vector<int32_t> seq = pp;
    seq.insert(seq.end(), gen[0].begin(), gen[0].end());
    const std::string text = ctx->vocab.decode(seq, true);
    if (text.empty()) {
        return true;
    }

    const int64_t t_al = t2_time_us();
    const auto targets = t2_alignment_targets(ctx->vocab, text, st->language, true);
    t2_align_params ap;
    ap.subsampling_factor = hp.sub_factor;
    ap.hop_s              = (double) hp.mel.hop_length / hp.mel.sample_rate;
    ap.window_frames      = hp.window_frames;
    ap.penalty            = hp.penalty;
    ap.min_duration       = hp.min_dur_frames;
    std::vector<t2_timed_word> timed;
    std::vector<std::string>   unaligned;
    std::string                err;
    t2_align_classes classes;
    classes.init(targets, ctx->vocab.blank_id);
    t2_align_chunk(ap, targets, classes, st->enc.ctc_logits.data(), st->enc.n_enc, st->enc.n_ctc,
                   align_out == T2_ALIGN_OUT_BOUNDARY ? st->enc.bnd_logits.data() : nullptr, st->enc.n_mel, timed,
                   unaligned, err);
    ctx->rt.t_align_us += t2_time_us() - t_al;
    ctx->rt.n_align++;

    // every word of the text, the ones without a CTC label (punctuation only) timed like their neighbour
    const double off = st->t_start();
    const bool   ok  = unaligned.empty();
    size_t ti = 0;
    bool pending_space = false; // an empty word (a lone "▁" piece) carries its space to the next one
    for (const auto & w : targets) {
        if (w.text.empty()) {
            pending_space = pending_space || w.space_before;
            if (!w.labels.empty() && ok && ti < timed.size()) {
                ++ti;
            }
            continue;
        }
        sword s;
        s.text         = w.text;
        s.space_before = w.space_before || pending_space;
        pending_space  = false;
        if (!w.labels.empty() && ok && ti < timed.size()) {
            s.t0 = off + timed[ti].t0;
            s.t1 = off + timed[ti].t1;
            ++ti;
        } else {
            s.timed = false;
            s.t0 = s.t1 = words.empty() ? off : words.back().t1;
        }
        words.push_back(std::move(s));
    }
    if (!ok) {
        // the aligner could not time this hypothesis: keep its words but never commit them by time
        for (auto & w : words) {
            w.timed = false;
            w.t0 = w.t1 = st->t_end();
        }
    }
    return true;
}

// the hypothesis words after the committed ones
static std::vector<sword> new_words(t2_stream * st, const std::vector<sword> & all, size_t n_prefix) {
    // with the committed words of the buffer forced as prefix, the hypothesis continues right after them
    const size_t n_in_buffer = st->committed.size() - st->first_in_buffer;
    bool match = n_prefix == n_in_buffer && all.size() >= n_prefix;
    for (size_t i = 0; match && i < n_prefix; ++i) {
        match = all[i].text == st->committed[st->first_in_buffer + i].text;
    }
    if (match) {
        return std::vector<sword>(all.begin() + n_prefix, all.end());
    }
    // not a clean continuation: keep the words after the last committed one, without a repeated tail
    const double last = st->first_in_buffer < st->committed.size() ? st->committed.back().t1 : st->t_start();
    std::vector<sword> out;
    for (const auto & w : all) {
        if (w.t0 >= last - 0.05) {
            out.push_back(w);
        }
    }
    const size_t nc = st->committed.size() - st->first_in_buffer;
    for (size_t n = std::min<size_t>({ nc, out.size(), 5 }); n > 0; --n) {
        bool same = true;
        for (size_t j = 0; same && j < n; ++j) {
            same = st->committed[st->committed.size() - n + j].text == out[j].text;
        }
        if (same) {
            out.erase(out.begin(), out.begin() + n);
            break;
        }
    }
    return out;
}

static size_t common_prefix(const std::vector<sword> & a, const std::vector<sword> & b) {
    size_t n = 0;
    while (n < a.size() && n < b.size() && a[n].text == b[n].text) {
        ++n;
    }
    return n;
}

// trim a long buffer after a committed word: preferably a sentence end, else the longest pause
static void trim_buffer(t2_stream * st, double limit_s) {
    if (st->t_end() - st->t_start() <= limit_s || st->first_in_buffer >= st->committed.size()) {
        return;
    }
    int    best = -1, best_sent = -1;
    double best_gap = -1.0;
    for (size_t i = st->first_in_buffer; i < st->committed.size(); ++i) {
        const sword & w = st->committed[i];
        if (!w.timed) {
            continue;
        }
        const double next = i + 1 < st->committed.size() ? st->committed[i + 1].t0
                          : !st->pending.empty()          ? st->pending[0].t0
                                                          : st->t_end();
        const double gap = next - w.t1;
        if (is_sentence_end(w.text)) {
            best_sent = (int) i;
        }
        if (gap >= best_gap) {
            best_gap = gap;
            best     = (int) i;
        }
    }
    const int i = best_sent >= 0 ? best_sent : best;
    if (i < 0) {
        return;
    }
    const sword & w   = st->committed[i];
    const double next = (size_t) i + 1 < st->committed.size() ? st->committed[i + 1].t0
                      : !st->pending.empty()                   ? st->pending[0].t0
                                                               : st->t_end();
    cut_buffer(st, w.t1 + std::max(0.0, std::min((next - w.t1) * 0.5, 0.1)));
    st->first_in_buffer = std::max(st->first_in_buffer, (size_t) i + 1);
}

// ---------------------------------------------------------------------------
// update
// ---------------------------------------------------------------------------

static int stream_update(t2_stream * st, bool final) {
    st->last_update = st->n_fed;
    const auto & p = st->p;
    const double endpoint_s = p.endpoint_ms / 1000.0;

    if (st->buf.empty()) {
        if (final) {
            close_line(st);
        }
        return 0;
    }

    // ---- skip silence (VAD) ----
    const double from = st->first_in_buffer < st->committed.size() ? st->committed.back().t1 : st->t_start();
    if (p.vad && !final && st->pending.empty() &&
        !st->vad.any_speech(st->frame_of(from), st->frame_of(st->t_end()) + 1)) {
        if (st->line_open && st->t_end() - from >= endpoint_s) {
            close_line(st);
            st->endpoint = true;
        }
        // keep the last second: speech may be starting
        if (!st->line_open || st->endpoint) {
            cut_buffer(st, std::max(from, st->t_end() - 1.0));
            st->first_in_buffer = st->committed.size();
        }
        return 0;
    }

    // ---- transcribe the buffer ----
    std::vector<int32_t> prefix;
    const size_t n_prefix = p.force_prefix ? st->committed.size() - st->first_in_buffer : 0;
    if (n_prefix > 0) {
        prefix = st->ctx->vocab.tokenize(join_words(st->committed, st->first_in_buffer, st->committed.size(), false));
    }
    std::vector<sword> all;
    if (!transcribe_buffer(st, prefix, all)) {
        return -1;
    }
    std::vector<sword> hyp = new_words(st, all, n_prefix);

    // ---- what to commit ----
    size_t n_commit = 0;
    bool   end_utt  = final;
    if (!final) {
        size_t agree = hyp.size();
        if (p.agreement > 1) {
            if ((int) st->history.size() < p.agreement - 1) {
                agree = 0;
            }
            for (const auto & h : st->history) {
                agree = std::min(agree, common_prefix(hyp, h));
            }
        }
        // the last word of a hypothesis is never committed before the end of the utterance: its form
        // and punctuation depend on what follows ("of." at the end of the buffer vs "of others")
        agree = std::min(agree, hyp.empty() ? (size_t) 0 : hyp.size() - 1);
        // words without a CTC label (punctuation) carry the end time of the word before them; when the
        // aligner failed every word is placed at the end of the buffer and nothing passes the guard
        const double guard_t = st->t_end() - p.guard_ms / 1000.0;
        while (n_commit < agree && hyp[n_commit].t1 <= guard_t) {
            ++n_commit;
        }

        // end of utterance: a pause after the last word
        const double last_word = hyp.empty() ? from : hyp.back().t1;
        const double pause     = st->t_end() - last_word;
        if (p.vad) {
            const double sil = st->vad.silence_before(st->frame_of(st->t_end()) + 1, st->frame_of(st->t_start())) *
                               (double) st->vad.frame_len / st->sr;
            end_utt = std::min(sil, pause) >= endpoint_s && (!hyp.empty() || st->line_open);
        } else {
            end_utt = pause >= endpoint_s && agree == hyp.size() && (!hyp.empty() || st->line_open);
        }
        if (end_utt) {
            n_commit = hyp.size();
        }
    } else {
        n_commit = hyp.size();
    }

    for (size_t i = 0; i < n_commit; ++i) {
        commit_word(st, hyp[i]);
    }
    st->pending.assign(hyp.begin() + n_commit, hyp.end());

    // the previous hypotheses lose the committed words, the new one joins them
    for (auto & h : st->history) {
        h.erase(h.begin(), h.begin() + std::min(n_commit, h.size()));
    }
    st->history.push_back(st->pending);
    while ((int) st->history.size() > std::max(0, p.agreement - 1)) {
        st->history.erase(st->history.begin());
    }

    if (end_utt) {
        close_line(st);
        st->endpoint = !final;
        const double last = st->committed.empty() ? st->t_start() : st->committed.back().t1;
        cut_buffer(st, std::max(last, st->t_end() - 0.3));
        st->first_in_buffer = st->committed.size();
        st->pending.clear();
        st->history.clear();
    } else {
        trim_buffer(st, p.trim_ms / 1000.0);
        // hard limit: commit what is old enough, then trim anywhere after a committed word
        const double max_s = p.max_buffer_ms / 1000.0;
        if (st->t_end() - st->t_start() > max_s) {
            size_t n = 0;
            while (n < st->pending.size() && st->pending[n].t1 <= st->t_end() - 5.0) {
                commit_word(st, st->pending[n]);
                ++n;
            }
            st->pending.erase(st->pending.begin(), st->pending.begin() + n);
            st->history.clear();
            trim_buffer(st, 0.0);
            if (st->t_end() - st->t_start() > max_s) {
                cut_buffer(st, st->t_end() - (max_s - 5.0)); // no words at all (noise): drop old audio
            }
        }
    }
    st->partial = join_words(st->pending, 0, st->pending.size(), st->line_open);
    return 1;
}

// ---------------------------------------------------------------------------
// API
// ---------------------------------------------------------------------------

struct t2_stream_params t2_stream_default_params(void) {
    t2_stream_params p;
    p.language        = nullptr;
    p.transcript_mode = T2_MODE_VERBATIM;
    p.step_ms         = 500;
    p.guard_ms        = 200;
    p.endpoint_ms     = 800;
    p.trim_ms         = 15000;
    p.max_buffer_ms   = 30000;
    p.agreement       = 2;
    p.force_prefix    = true;
    p.vad             = true;
    p.vad_snr_db      = 10.0f;
    p.timestamps      = T2_TIMESTAMPS_BOUNDARY;
    p.dither          = true;
    return p;
}

struct t2_stream * t2_stream_init(struct t2_context * ctx, struct t2_stream_params params) {
    if (!ctx) {
        return nullptr;
    }
    auto * st = new t2_stream;
    st->ctx = ctx;
    st->p   = params;
    st->sr  = ctx->model.hp.mel.sample_rate;
    if (!t2_build_prompt(ctx, params.language, params.transcript_mode, st->prompt, st->language)) {
        delete st;
        return nullptr;
    }
    st->p.language = nullptr; // not kept
    st->p.step_ms       = std::max(50, st->p.step_ms);
    st->p.agreement     = std::max(1, st->p.agreement);
    st->p.max_buffer_ms = std::min(st->p.max_buffer_ms, (int) (ctx->model.hp.max_clip_s * 1000.0f) - 1000);
    st->p.max_buffer_ms = std::max(st->p.max_buffer_ms, 5000);
    st->p.trim_ms       = std::min(st->p.trim_ms, st->p.max_buffer_ms);
    if (st->p.timestamps == T2_TIMESTAMPS_NONE) {
        st->p.timestamps = T2_TIMESTAMPS_BOUNDARY;
    }
    st->vad.sample_rate = st->sr;
    st->vad.frame_len   = st->sr / 50;
    st->vad.snr_db      = params.vad_snr_db;
    st->vad.reset();
    return st;
}

void t2_stream_free(struct t2_stream * st) {
    delete st;
}

static void begin_call(t2_stream * st) {
    st->new_text.clear();
    st->n_new    = 0;
    st->endpoint = false;
}

int t2_stream_feed(struct t2_stream * st, const float * samples, int n_samples) {
    if (!st || (!samples && n_samples > 0) || n_samples < 0) {
        return -1;
    }
    begin_call(st);
    st->buf.insert(st->buf.end(), samples, samples + n_samples);
    st->vad.push(samples, n_samples);
    st->n_fed += n_samples;
    if (st->n_fed - st->last_update >= (int64_t) st->p.step_ms * st->sr / 1000) {
        return stream_update(st, false) < 0 ? -1 : 1;
    }
    return 0;
}

int t2_stream_update(struct t2_stream * st) {
    if (!st) {
        return -1;
    }
    begin_call(st);
    return stream_update(st, false);
}

int t2_stream_finish(struct t2_stream * st) {
    if (!st) {
        return -1;
    }
    begin_call(st);
    const int rc = stream_update(st, true);
    close_line(st);
    st->buf.clear();
    st->buf_start       = st->n_fed;
    st->first_in_buffer = st->committed.size();
    st->pending.clear();
    st->history.clear();
    st->partial.clear();
    st->vad.forget_before(st->frame_of(st->t_start()));
    return rc < 0 ? -1 : 0;
}

void t2_stream_reset(struct t2_stream * st) {
    if (!st) {
        return;
    }
    close_line(st);
    st->buf.clear();
    st->buf_start       = st->n_fed;
    st->first_in_buffer = st->committed.size();
    st->pending.clear();
    st->history.clear();
    st->partial.clear();
}

const char * t2_stream_get_text(struct t2_stream * st) {
    return st->text.c_str();
}

const char * t2_stream_get_new_text(struct t2_stream * st) {
    return st->new_text.c_str();
}

const char * t2_stream_get_partial(struct t2_stream * st) {
    return st->partial.c_str();
}

bool t2_stream_is_endpoint(struct t2_stream * st) {
    return st->endpoint;
}

double t2_stream_get_time(struct t2_stream * st) {
    return st->now();
}

int t2_stream_n_words(struct t2_stream * st) {
    return (int) st->committed.size();
}

const char * t2_stream_get_word_text(struct t2_stream * st, int i) {
    return st->committed.at(i).text.c_str();
}

double t2_stream_get_word_t0(struct t2_stream * st, int i) {
    return st->committed.at(i).t0;
}

double t2_stream_get_word_t1(struct t2_stream * st, int i) {
    return st->committed.at(i).t1;
}

double t2_stream_get_word_commit_time(struct t2_stream * st, int i) {
    return st->committed.at(i).commit_time;
}

int t2_stream_n_new_words(struct t2_stream * st) {
    return st->n_new;
}
