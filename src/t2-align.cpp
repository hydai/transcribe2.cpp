// SPDX-License-Identifier: Apache-2.0 AND BSD-2-Clause
// Copyright 2026 The transcribe2.cpp Authors
//
// Portions of this file are derived from the following works and modified for this project:
//
// * t2_ctc_forced_align and t2_merge_tokens are ported from torchaudio
//   (src/libtorchaudio/forced_align/cpu/compute.cpp, src/torchaudio/functional/_alignment.py).
//     Copyright (c) 2017 Facebook Inc. (Soumith Chintala). All rights reserved.
//     Licensed under the BSD 2-Clause License; see THIRD_PARTY_NOTICES.md for the full text.
//
// * The word timing (targets, word boundary placement, alignment across chunks) is ported from
//   transformers' CohereAsrV2Processor (src/transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py).
//     Copyright 2026 Cohere and the HuggingFace Inc. team. All rights reserved.
//     Licensed under the Apache License, Version 2.0.

#include "t2-align.h"

#include "t2-common.h"
#include "t2-tokenizer.h"
#include "t2-unicode.h"

#include <algorithm>
#include <cmath>
#include <limits>

static const std::string k_word_start = "\xE2\x96\x81"; // "▁"

// ===========================================================================
// targets
// ===========================================================================

static std::vector<std::string> split_words(const t2_vocab & vocab, const std::string & text, bool no_space,
                                            std::vector<bool> * space_before = nullptr, bool merge_bytes = false) {
    std::vector<std::string> pieces;
    if (no_space) {
        std::vector<std::string> group; // consecutive byte-fallback pieces
        auto flush = [&]() {
            if (group.empty()) {
                return;
            }
            std::string joined;
            for (const auto & g : group) {
                joined += g;
            }
            pieces.push_back(joined); // decoded together below
            group.clear();
        };
        for (int32_t id : vocab.tokenize(text)) {
            const std::string & piece = vocab.main.tokens[id];
            if (merge_bytes && t2_vocab::is_byte_piece(piece)) {
                group.push_back(piece);
                continue;
            }
            flush();
            pieces.push_back(piece);
        }
        flush();
    } else {
        // Metaspace(split=True, prepend_scheme="never") on the normalized text: cut before every "▁"
        const std::string norm = vocab.normalize_main(text);
        size_t start = 0;
        size_t pos   = norm.find(k_word_start, 1);
        while (pos != std::string::npos) {
            if (pos > start) {
                pieces.push_back(norm.substr(start, pos - start));
            }
            start = pos;
            pos   = norm.find(k_word_start, pos + k_word_start.size());
        }
        if (start < norm.size()) {
            pieces.push_back(norm.substr(start));
        }
    }
    std::vector<std::string> words;
    words.reserve(pieces.size());
    for (const auto & p : pieces) {
        if (merge_bytes && p.size() > 6 && t2_vocab::is_byte_piece(p.substr(0, 6))) {
            std::vector<std::string> bytes;
            for (size_t i = 0; i + 6 <= p.size(); i += 6) {
                bytes.push_back(p.substr(i, 6));
            }
            words.push_back(vocab.pieces_to_string(bytes));
        } else {
            words.push_back(vocab.piece_to_string(p));
        }
        if (space_before) {
            space_before->push_back(p.compare(0, k_word_start.size(), k_word_start) == 0);
        }
    }
    return words;
}

std::vector<t2_align_word> t2_alignment_targets(const t2_vocab & vocab, const std::string & text,
                                                const std::string & language, bool merge_bytes) {
    const bool no_space = language == "zh" || language == "ja" || (language.empty() && t2_is_cj_script(text));
    std::vector<t2_align_word> out;
    std::vector<bool> space_before;
    const auto words = split_words(vocab, text, no_space, &space_before, merge_bytes);
    for (size_t i = 0; i < words.size(); ++i) {
        const std::string & w = words[i];
        t2_align_word aw;
        aw.text = w;
        aw.space_before = space_before[i];
        for (int32_t id : vocab.encode_align(t2_nfkc_casefold(w))) {
            if (id != vocab.blank_id) {
                aw.labels.push_back(id);
            }
        }
        out.push_back(std::move(aw));
    }
    return out;
}

// ===========================================================================
// CTC forced alignment (torchaudio/csrc/forced_align/cpu/compute.cpp)
// ===========================================================================

bool t2_ctc_forced_align(const float * lp, int T, int C, const std::vector<int32_t> & targets, int32_t blank,
                         std::vector<int32_t> & path) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const int   L       = (int) targets.size();
    const int   S       = 2 * L + 1;
    int R = 0;
    for (int i = 1; i < L; ++i) {
        if (targets[i] == targets[i - 1]) {
            ++R;
        }
    }
    if (T < L + R || T <= 0) {
        return false;
    }
    std::vector<float>  alphas(2 * (size_t) S, neg_inf);
    std::vector<int8_t> back((size_t) T * S, -1);
    auto A = [&](int t, int s) -> float & { return alphas[(size_t) (t % 2) * S + s]; };
    auto LP = [&](int t, int c) { return lp[(size_t) t * C + c]; };

    int start = T - (L + R) > 0 ? 0 : 1;
    int end   = (S == 1) ? 1 : 2;
    for (int i = start; i < end; ++i) {
        const int label = (i % 2 == 0) ? blank : targets[i / 2];
        A(0, i) = LP(0, label);
    }
    for (int t = 1; t < T; ++t) {
        if (T - t <= L + R) {
            if ((start % 2 == 1) && start / 2 + 1 < L && targets[start / 2] != targets[start / 2 + 1]) {
                start = start + 1;
            }
            start = start + 1;
        }
        if (t <= L + R) {
            if (end % 2 == 0 && end < 2 * L && targets[end / 2 - 1] != targets[end / 2]) {
                end = end + 1;
            }
            end = end + 1;
        }
        int startloop = start;
        for (int j = 0; j < S; ++j) {
            A(t, j) = neg_inf;
        }
        if (start == 0) {
            A(t, 0) = A(t - 1, 0) + LP(t, blank);
            back[(size_t) t * S + 0] = 0;
            startloop += 1;
        }
        for (int i = startloop; i < end; ++i) {
            const float x0 = A(t - 1, i);
            const float x1 = A(t - 1, i - 1);
            float       x2 = neg_inf;
            const int   label = (i % 2 == 0) ? blank : targets[i / 2];
            if (i % 2 != 0 && i != 1 && targets[i / 2] != targets[i / 2 - 1]) {
                x2 = A(t - 1, i - 2);
            }
            float result;
            if (x2 > x1 && x2 > x0) {
                result = x2;
                back[(size_t) t * S + i] = 2;
            } else if (x1 > x0 && x1 > x2) {
                result = x1;
                back[(size_t) t * S + i] = 1;
            } else {
                result = x0;
                back[(size_t) t * S + i] = 0;
            }
            A(t, i) = result + LP(t, label);
        }
    }
    const int idx1 = (T - 1) % 2;
    int ltr = alphas[(size_t) idx1 * S + S - 1] > (S >= 2 ? alphas[(size_t) idx1 * S + S - 2] : neg_inf) ? S - 1 : S - 2;
    if (ltr < 0) {
        ltr = 0;
    }
    path.assign(T, blank);
    for (int t = T - 1; t > -1; --t) {
        path[t] = (ltr % 2 == 0) ? blank : targets[ltr / 2];
        const int8_t b = back[(size_t) t * S + ltr];
        ltr -= b > 0 ? b : 0;
    }
    return true;
}

std::vector<t2_token_span> t2_merge_tokens(const std::vector<int32_t> & labels, int32_t blank) {
    std::vector<t2_token_span> spans;
    const int T = (int) labels.size();
    int t = 0;
    while (t < T) {
        int e = t + 1;
        while (e < T && labels[e] == labels[t]) {
            ++e;
        }
        if (labels[t] != blank) {
            spans.push_back({ labels[t], t, e });
        }
        t = e;
    }
    return spans;
}

// ===========================================================================
// word boundary dynamic program
// ===========================================================================

bool t2_place_word_boundaries(const std::vector<double> & start_scores, const std::vector<double> & end_scores,
                              const std::vector<std::pair<double, double>> & anchors, double window, double penalty,
                              int min_duration, std::vector<std::pair<int, int>> & out) {
    out.clear();
    if (anchors.empty()) {
        return true;
    }
    const int    num_positions = (int) start_scores.size();
    const double unreachable   = -1e18;
    const int    n_bound       = 2 * (int) anchors.size();

    struct backptr {
        int              start = 0;
        std::vector<int> index;
    };
    std::vector<backptr> backs(n_bound);

    int                 prev_start = 0;
    std::vector<double> prev_values, prev_best;
    std::vector<int>    prev_best_index;

    for (int bnd = 0; bnd < n_bound; ++bnd) {
        const double anchor = bnd % 2 == 0 ? anchors[bnd / 2].first : anchors[bnd / 2].second;
        const int    low    = (int) std::max(0.0, std::floor(anchor - window));
        const int    high   = (int) std::min((double) (num_positions - 1), std::ceil(anchor + window));
        if (low > high) {
            return false;
        }
        const int n = high - low + 1;
        const std::vector<double> & sc = bnd % 2 == 0 ? start_scores : end_scores;
        std::vector<double> values(n);
        if (bnd == 0) {
            for (int i = 0; i < n; ++i) {
                values[i] = sc[low + i] - penalty * std::fabs((double) (low + i) - anchor);
            }
        } else {
            const int gap = bnd % 2 == 1 ? min_duration : 0;
            backs[bnd].start = prev_start;
            backs[bnd].index.assign(n, 0);
            for (int i = 0; i < n; ++i) {
                const int    pos    = low + i;
                const double score  = sc[pos] - penalty * std::fabs((double) pos - anchor);
                const int    latest = std::min(pos - gap, prev_start + (int) prev_values.size() - 1) - prev_start;
                double       best   = unreachable;
                if (latest >= 0) {
                    best = prev_best[latest];
                    backs[bnd].index[i] = prev_best_index[latest];
                }
                values[i] = best > unreachable / 2 ? score + best : unreachable;
            }
        }
        if (*std::max_element(values.begin(), values.end()) < unreachable / 2) {
            return false;
        }
        prev_start  = low;
        prev_values = values;
        prev_best.resize(n);
        prev_best_index.resize(n);
        double run = -std::numeric_limits<double>::infinity();
        int    run_idx = 0;
        for (int i = 0; i < n; ++i) {
            run = std::max(run, values[i]);
            prev_best[i] = run;
            // the latest position among equal running maxima
            run_idx = std::max(run_idx, values[i] >= run ? i : 0);
            prev_best_index[i] = run_idx;
        }
    }

    int position = prev_start + (int) (std::max_element(prev_values.begin(), prev_values.end()) - prev_values.begin());
    std::vector<int> path = { position };
    int window_start = prev_start;
    for (int bnd = n_bound - 1; bnd > 0; --bnd) {
        const auto & b = backs[bnd];
        position     = b.start + b.index[position - window_start];
        window_start = b.start;
        path.push_back(position);
    }
    std::reverse(path.begin(), path.end());
    for (size_t w = 0; w < anchors.size(); ++w) {
        out.push_back({ path[2 * w], path[2 * w + 1] });
    }
    return true;
}

// ===========================================================================
// timing helpers
// ===========================================================================

static void log_softmax_rows(const float * x, int T, int C, std::vector<float> & out) {
    out.resize((size_t) T * C);
    for (int t = 0; t < T; ++t) {
        const float * r = x + (size_t) t * C;
        float *       o = out.data() + (size_t) t * C;
        float mx = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < C; ++c) {
            mx = std::max(mx, r[c]);
        }
        double sum = 0.0;
        for (int c = 0; c < C; ++c) {
            sum += std::exp((double) (r[c] - mx));
        }
        const float lse = (float) std::log(sum);
        for (int c = 0; c < C; ++c) {
            o[c] = r[c] - mx - lse;
        }
    }
}

struct word_span {
    std::string text;
    int         start; // spectrogram frames
    int         end;
    bool        space_before;
};

static int count_repeats(const std::vector<int32_t> & labels) {
    int r = 0;
    for (size_t i = 1; i < labels.size(); ++i) {
        r += labels[i] == labels[i - 1] ? 1 : 0;
    }
    return r;
}

static std::vector<int32_t> all_labels(const std::vector<t2_align_word> & words) {
    std::vector<int32_t> labels;
    for (const auto & w : words) {
        labels.insert(labels.end(), w.labels.begin(), w.labels.end());
    }
    return labels;
}

static void unaligned_from(const std::vector<t2_align_word> & words, size_t first_word, std::vector<std::string> & out) {
    for (size_t i = first_word; i < words.size(); ++i) {
        if (!words[i].labels.empty()) {
            out.push_back(words[i].text);
        }
    }
}

// transformers' _time_words: word spans from label spans (spectrogram frames over `n_mel` frames), then the
// word boundary head's refinement when `bnd` ([n_mel][2]) is given
static void time_words(const t2_align_params & p, const std::vector<t2_align_word> & words,
                       const std::vector<std::pair<int, int>> & label_spans, const float * bnd, int n_mel,
                       std::vector<t2_timed_word> & timed, std::string & error) {
    std::vector<word_span> spans;
    size_t li = 0;
    for (const auto & w : words) {
        if (w.labels.empty()) {
            continue;
        }
        if (li + w.labels.size() > label_spans.size()) {
            break;
        }
        spans.push_back({ w.text, label_spans[li].first, label_spans[li + w.labels.size() - 1].second, w.space_before });
        li += w.labels.size();
    }
    const double hop = p.hop_s;
    auto ctc_times = [&]() {
        for (const auto & w : spans) {
            timed.push_back({ w.text, w.start * hop, std::min(w.end, n_mel) * hop, w.space_before });
        }
    };
    if (!bnd || n_mel <= 0) {
        ctc_times();
        return;
    }
    // log-sigmoid scores of a word starting / ending at each frame, plus a repeated last position
    std::vector<double> s_start(n_mel + 1), s_end(n_mel + 1);
    for (int t = 0; t < n_mel; ++t) {
        for (int k = 0; k < 2; ++k) {
            const float x  = bnd[(size_t) t * 2 + k];
            const float ls = std::min(0.0f, x) - std::log1p(std::exp(-std::fabs(x)));
            (k == 0 ? s_start : s_end)[t] = ls;
        }
    }
    s_start[n_mel] = s_start[n_mel - 1];
    s_end[n_mel]   = s_end[n_mel - 1];

    std::vector<std::pair<double, double>> anchors;
    for (const auto & w : spans) {
        anchors.push_back({ (double) w.start, (double) w.end });
    }
    std::vector<std::pair<int, int>> bounds;
    if (!t2_place_word_boundaries(s_start, s_end, anchors, p.window_frames, p.penalty, p.min_duration, bounds)) {
        ctc_times();
        error = t2_format("Infeasible word boundary placement: %zu words in %d spectrogram frames with "
                          "`word_boundary_min_duration_frames=%d` and `word_boundary_window_frames=%d`; the words "
                          "keep the word timestamp head's times.",
                          spans.size(), n_mel, p.min_duration, p.window_frames);
        return;
    }
    for (size_t i = 0; i < spans.size(); ++i) {
        timed.push_back({ spans[i].text, bounds[i].first * hop, bounds[i].second * hop, spans[i].space_before });
    }
}

// transformers' _align_row on log-probabilities [num_frames][C] (labels / blank in that class space);
// returns the label spans on the spectrogram frames, or false with `error` set
static bool align_row(const t2_align_params & p, const float * lp_in, int num_frames, int C,
                      const std::vector<int32_t> & labels, int32_t blank, std::vector<std::pair<int, int>> & label_spans,
                      std::string & error) {
    const int repeats = count_repeats(labels);
    int split = 0;
    for (int parts : { 1, 2 }) {
        if (num_frames * parts >= (int) labels.size() + repeats) {
            split = parts;
            break;
        }
    }
    if (split == 0) {
        error = t2_format("%d frames are too few for %zu CTC labels with %d adjacent repeats, even with each frame "
                          "split in two.", num_frames, labels.size(), repeats);
        return false;
    }
    std::vector<float> rep;
    const float * lp = lp_in;
    if (split > 1) {
        rep.resize((size_t) num_frames * split * C);
        for (int t = 0; t < num_frames; ++t) {
            for (int s = 0; s < split; ++s) {
                std::copy(lp_in + (size_t) t * C, lp_in + (size_t) (t + 1) * C, rep.begin() + ((size_t) t * split + s) * C);
            }
        }
        lp = rep.data();
    }
    std::vector<int32_t> frame_labels;
    if (!t2_ctc_forced_align(lp, num_frames * split, C, labels, blank, frame_labels)) {
        error = "forced alignment failed";
        return false;
    }
    const int step = p.subsampling_factor / split;
    label_spans.clear();
    for (const auto & s : t2_merge_tokens(frame_labels, blank)) {
        label_spans.push_back({ s.start * step, s.end * step });
    }
    return true;
}

// ===========================================================================
// one chunk (transcription)
// ===========================================================================

void t2_align_chunk(const t2_align_params & p, const std::vector<t2_align_word> & words, const float * ctc_logits,
                    int n_enc, int n_ctc, int32_t blank, const float * bnd_logits, int n_mel,
                    std::vector<t2_timed_word> & timed, std::vector<std::string> & unaligned, std::string & error) {
    timed.clear();
    unaligned.clear();
    error.clear();
    const std::vector<int32_t> labels = all_labels(words);
    if (labels.empty()) {
        return;
    }
    // frames of the head on this chunk's valid spectrogram frames
    const int num_frames = std::min(n_enc, (n_mel + p.subsampling_factor - 1) / p.subsampling_factor);
    std::vector<float> lp;
    log_softmax_rows(ctc_logits, num_frames, n_ctc, lp);
    std::vector<std::pair<int, int>> label_spans;
    if (!align_row(p, lp.data(), num_frames, n_ctc, labels, blank, label_spans, error)) {
        unaligned_from(words, 0, unaligned);
        return;
    }
    time_words(p, words, label_spans, bnd_logits, n_mel, timed, error);
}

// ===========================================================================
// one text over many chunks (forced alignment)
// ===========================================================================

void t2_align_classes::init(const std::vector<t2_align_word> & words, int32_t blank) {
    ids = all_labels(words);
    ids.push_back(blank);
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    blank_index = index(blank);
}

int32_t t2_align_classes::index(int32_t id) const {
    auto it = std::lower_bound(ids.begin(), ids.end(), id);
    return (it != ids.end() && *it == id) ? (int32_t) (it - ids.begin()) : -1;
}

void t2_align_collect(const t2_align_classes & classes, const float * ctc_logits, int n_enc, int n_ctc, int n_mel,
                      int subsampling_factor, const float * bnd_logits, t2_align_chunk_data & out) {
    const int T = std::min(n_enc, (n_mel + subsampling_factor - 1) / subsampling_factor);
    const int C = (int) classes.ids.size();
    out.n_frames = T;
    out.n_mel    = n_mel;
    out.log_probs.resize((size_t) T * C);
    std::vector<float> row;
    for (int t = 0; t < T; ++t) {
        log_softmax_rows(ctc_logits + (size_t) t * n_ctc, 1, n_ctc, row);
        for (int c = 0; c < C; ++c) {
            out.log_probs[(size_t) t * C + c] = row[classes.ids[c]];
        }
    }
    out.bnd_logits.clear();
    if (bnd_logits) {
        out.bnd_logits.assign(bnd_logits, bnd_logits + (size_t) n_mel * 2);
    }
}

void t2_align_text(const t2_align_params & p, const std::vector<t2_align_word> & words, const t2_align_classes & classes,
                   const std::vector<t2_align_chunk_data> & chunks, std::vector<t2_timed_word> & timed,
                   std::vector<std::string> & unaligned, std::string & error) {
    timed.clear();
    unaligned.clear();
    error.clear();
    if (chunks.empty()) {
        return;
    }
    const int C = (int) classes.ids.size();
    std::vector<int32_t> labels;
    for (int32_t id : all_labels(words)) {
        labels.push_back(classes.index(id));
    }
    const int32_t blank = classes.blank_index;
    const bool    bnd   = !chunks[0].bnd_logits.empty();

    if (chunks.size() == 1) {
        if (labels.empty()) {
            return;
        }
        const auto & ch = chunks[0];
        std::vector<std::pair<int, int>> label_spans;
        if (!align_row(p, ch.log_probs.data(), ch.n_frames, C, labels, blank, label_spans, error)) {
            unaligned_from(words, 0, unaligned);
            return;
        }
        time_words(p, words, label_spans, bnd ? ch.bnd_logits.data() : nullptr, ch.n_mel, timed, error);
        return;
    }

    // _align_labels_across_chunks: frames of the head of all chunks taken as one sequence
    const int n_chunks = (int) chunks.size();
    std::vector<std::pair<int, int>> spans; // head frames over all chunks
    int first_chunk = 0;
    size_t first_label = 0;
    for (int cut = 1; cut <= n_chunks; ++cut) {
        if (first_label == labels.size()) {
            break;
        }
        const int  last_chunk  = std::min(cut + 2, n_chunks); // exclusive
        const bool reaches_end = last_chunk == n_chunks;
        size_t end_label = labels.size();
        if (!reaches_end) {
            size_t frames = 0;
            for (int c = first_chunk; c < last_chunk; ++c) {
                frames += chunks[c].n_frames;
            }
            end_label = std::min(labels.size(), first_label + frames);
        }
        std::vector<int32_t> piece(labels.begin() + first_label, labels.begin() + end_label);
        const int piece_repeats = count_repeats(piece);
        // the classes of this piece and the blank (sorted, the blank is the largest id)
        std::vector<int32_t> sub = piece;
        sub.push_back(blank);
        std::sort(sub.begin(), sub.end());
        sub.erase(std::unique(sub.begin(), sub.end()), sub.end());
        const int Cs = (int) sub.size();
        std::vector<int32_t> targets(piece.size());
        for (size_t i = 0; i < piece.size(); ++i) {
            targets[i] = (int32_t) (std::lower_bound(sub.begin(), sub.end(), piece[i]) - sub.begin());
        }
        const int32_t sub_blank = (int32_t) (std::lower_bound(sub.begin(), sub.end(), blank) - sub.begin());

        std::vector<float> lp;
        int T = 0;
        for (int c = first_chunk; c < last_chunk; ++c) {
            T += chunks[c].n_frames;
        }
        const int need = (int) piece.size() + piece_repeats;
        const int n_free = (!reaches_end || T < need) ? need : 0; // free frames let the text end anywhere
        lp.assign((size_t) (T + n_free) * Cs, 0.0f);
        int row = 0;
        for (int c = first_chunk; c < last_chunk; ++c) {
            for (int t = 0; t < chunks[c].n_frames; ++t, ++row) {
                for (int k = 0; k < Cs; ++k) {
                    lp[(size_t) row * Cs + k] = chunks[c].log_probs[(size_t) t * C + sub[k]];
                }
            }
        }
        std::vector<int32_t> frame_labels;
        if (!t2_ctc_forced_align(lp.data(), T + n_free, Cs, targets, sub_blank, frame_labels)) {
            error = "forced alignment failed";
            break;
        }
        for (auto & l : frame_labels) {
            l = sub[l]; // back to the classes of the text
        }
        int end = 0;
        for (int c = first_chunk; c < cut; ++c) {
            end += chunks[c].n_frames;
        }
        if (cut < n_chunks && !(frame_labels[end - 1] == blank && frame_labels[end] == blank)) {
            continue; // no clean cut on a blank: align from the same chunk with one more chunk
        }
        int offset = 0;
        for (int c = 0; c < first_chunk; ++c) {
            offset += chunks[c].n_frames;
        }
        const auto kept = t2_merge_tokens(std::vector<int32_t>(frame_labels.begin(), frame_labels.begin() + end), blank);
        for (const auto & s : kept) {
            spans.push_back({ s.start + offset, s.end + offset });
        }
        first_chunk = cut;
        first_label += kept.size();
    }

    // words with all their labels kept are timed; the rest run past the audio
    std::vector<t2_align_word> kept_words;
    size_t kept_labels = 0;
    size_t i_word = 0;
    for (; i_word < words.size(); ++i_word) {
        if (kept_labels + words[i_word].labels.size() > spans.size()) {
            break;
        }
        kept_words.push_back(words[i_word]);
        kept_labels += words[i_word].labels.size();
    }
    unaligned_from(words, i_word, unaligned);

    // head frames -> spectrogram frames of the whole audio, each frame from its own chunk's start
    std::vector<int> frame_starts, chunk_ends;
    int chunk_start = 0, n_mel_total = 0;
    for (const auto & ch : chunks) {
        for (int t = 0; t < ch.n_frames; ++t) {
            frame_starts.push_back(chunk_start + p.subsampling_factor * t);
            chunk_ends.push_back(chunk_start + ch.n_mel);
        }
        chunk_start += ch.n_mel;
        n_mel_total += ch.n_mel;
    }
    std::vector<std::pair<int, int>> label_spans;
    for (size_t k = 0; k < kept_labels; ++k) {
        const int s = spans[k].first, e = spans[k].second;
        label_spans.push_back({ frame_starts[s], std::min(frame_starts[e - 1] + p.subsampling_factor, chunk_ends[e - 1]) });
    }
    std::vector<float> bnd_all;
    if (bnd) {
        for (const auto & ch : chunks) {
            bnd_all.insert(bnd_all.end(), ch.bnd_logits.begin(), ch.bnd_logits.end());
        }
    }
    std::string err2;
    time_words(p, kept_words, label_spans, bnd ? bnd_all.data() : nullptr, n_mel_total, timed, err2);
    if (!unaligned.empty()) {
        error = t2_format("The last %zu words of the text could not be aligned; it may not match the audio.",
                          unaligned.size());
    }
    if (!err2.empty()) {
        error += (error.empty() ? "" : " ") + err2;
    }
}
