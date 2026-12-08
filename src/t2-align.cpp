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

static std::vector<std::string> split_words(const t2_vocab & vocab, const std::string & text, bool no_space) {
    std::vector<std::string> pieces;
    if (no_space) {
        for (int32_t id : vocab.tokenize(text)) {
            pieces.push_back(vocab.main.tokens[id]);
        }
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
        words.push_back(vocab.piece_to_string(p));
    }
    return words;
}

std::vector<t2_align_word> t2_alignment_targets(const t2_vocab & vocab, const std::string & text,
                                                const std::string & language) {
    const bool no_space = language == "zh" || language == "ja" || (language.empty() && t2_is_cj_script(text));
    std::vector<t2_align_word> out;
    for (const auto & w : split_words(vocab, text, no_space)) {
        t2_align_word aw;
        aw.text = w;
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
// one chunk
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

void t2_align_chunk(const t2_align_params & p, const std::vector<t2_align_word> & words, const float * ctc_logits,
                    int n_enc, int n_ctc, int32_t blank, const float * bnd_logits, int n_mel,
                    std::vector<t2_timed_word> & timed, std::vector<std::string> & unaligned, std::string & error) {
    timed.clear();
    unaligned.clear();
    error.clear();

    std::vector<int32_t> labels;
    for (const auto & w : words) {
        labels.insert(labels.end(), w.labels.begin(), w.labels.end());
    }
    if (labels.empty()) {
        return;
    }
    int repeats = 0;
    for (size_t i = 1; i < labels.size(); ++i) {
        repeats += labels[i] == labels[i - 1] ? 1 : 0;
    }
    // frames of the head on this chunk's valid spectrogram frames
    const int num_frames = std::min(n_enc, (n_mel + p.subsampling_factor - 1) / p.subsampling_factor);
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
        for (const auto & w : words) {
            if (!w.labels.empty()) {
                unaligned.push_back(w.text);
            }
        }
        return;
    }

    std::vector<float> lp;
    log_softmax_rows(ctc_logits, num_frames, n_ctc, lp);
    if (split > 1) {
        std::vector<float> rep((size_t) num_frames * split * n_ctc);
        for (int t = 0; t < num_frames; ++t) {
            for (int s = 0; s < split; ++s) {
                std::copy(lp.begin() + (size_t) t * n_ctc, lp.begin() + (size_t) (t + 1) * n_ctc,
                          rep.begin() + ((size_t) t * split + s) * n_ctc);
            }
        }
        lp.swap(rep);
    }
    std::vector<int32_t> frame_labels;
    if (!t2_ctc_forced_align(lp.data(), num_frames * split, n_ctc, labels, blank, frame_labels)) {
        error = "forced alignment failed";
        for (const auto & w : words) {
            if (!w.labels.empty()) {
                unaligned.push_back(w.text);
            }
        }
        return;
    }
    const int step = p.subsampling_factor / split;
    std::vector<std::pair<int, int>> label_spans;
    for (const auto & s : t2_merge_tokens(frame_labels, blank)) {
        label_spans.push_back({ s.start * step, s.end * step });
    }

    // each word: its first label's start, its last label's end (spectrogram frames)
    struct wspan {
        std::string text;
        int         start, end;
    };
    std::vector<wspan> word_spans;
    size_t li = 0;
    for (const auto & w : words) {
        if (w.labels.empty()) {
            continue;
        }
        if (li + w.labels.size() > label_spans.size()) {
            break; // cannot happen with a valid alignment
        }
        word_spans.push_back({ w.text, label_spans[li].first, label_spans[li + w.labels.size() - 1].second });
        li += w.labels.size();
    }

    const double hop = p.hop_s;
    if (!bnd_logits) {
        for (const auto & w : word_spans) {
            timed.push_back({ w.text, w.start * hop, std::min(w.end, n_mel) * hop });
        }
        return;
    }

    // log-sigmoid scores of a word starting / ending at each frame, plus a repeated last position
    std::vector<double> s_start(n_mel + 1), s_end(n_mel + 1);
    for (int t = 0; t < n_mel; ++t) {
        for (int k = 0; k < 2; ++k) {
            const float x  = bnd_logits[(size_t) t * 2 + k];
            const float ls = std::min(0.0f, x) - std::log1p(std::exp(-std::fabs(x)));
            (k == 0 ? s_start : s_end)[t] = ls;
        }
    }
    s_start[n_mel] = s_start[n_mel - 1];
    s_end[n_mel]   = s_end[n_mel - 1];

    std::vector<std::pair<double, double>> anchors;
    for (const auto & w : word_spans) {
        anchors.push_back({ (double) w.start, (double) w.end });
    }
    std::vector<std::pair<int, int>> bounds;
    if (!t2_place_word_boundaries(s_start, s_end, anchors, p.window_frames, p.penalty, p.min_duration, bounds)) {
        for (const auto & w : word_spans) {
            timed.push_back({ w.text, w.start * hop, std::min(w.end, n_mel) * hop });
        }
        error = t2_format("Infeasible word boundary placement: %zu words in %d spectrogram frames with "
                          "`word_boundary_min_duration_frames=%d` and `word_boundary_window_frames=%d`; the words "
                          "keep the word timestamp head's times.",
                          word_spans.size(), n_mel, p.min_duration, p.window_frames);
        return;
    }
    for (size_t i = 0; i < word_spans.size(); ++i) {
        timed.push_back({ word_spans[i].text, bounds[i].first * hop, bounds[i].second * hop });
    }
}
