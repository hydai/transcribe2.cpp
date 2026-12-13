// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
#define _USE_MATH_DEFINES
// unit tests for the model-independent parts of transcribe2
#include "t2-align.h"
#include "t2-audio.h"
#include "t2-context.h"
#include "t2-mel.h"
#include "t2-unicode.h"
#include "t2-vad.h"
#include "transcribe2.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <random>
#include <string>
#include <vector>

static int g_failures = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

static void test_greedy_token() {
    for (int n : { 1, 37, 16384 }) {
        std::vector<float> scores(n, -4.0f);
        auto check = [&]() {
            auto first = std::max_element(scores.begin(), scores.end());
            CHECK(t2_greedy_token(scores.data(), n) == first - scores.begin());
        };
        check(); // all equal
        scores.back() = -1.0f;
        check();
        scores[n / 3] = scores[n / 2] = -1.0f; // ties across SIMD lanes and blocks
        check();
        scores.back() = INFINITY;
        check();
        scores[n / 2] = NAN;
        check();
        scores.front() = NAN;
        check();
    }
}

static void test_beam_candidates() {
    // Seven beams split unevenly across six tasks. Each row has two tied
    // maxima, with the same normalizer despite the shift in token indices.
    const int beams = 7;
    for (int vocab : { 11, 37, 16384 }) {
        std::vector<float> logits(beams * vocab, -8.0f);
        std::vector<float> scores(beams, 0.0f);
        for (int b = 0; b < beams; ++b) {
            logits[b * vocab + b] = logits[(b + 1) * vocab - 1] = 0.0f;
        }
        auto tied = t2_beam_candidates(logits.data(), vocab, scores, 6);
        CHECK(tied.size() == 2 * beams);
        for (int b = 0; b < beams; ++b) {
            CHECK(tied[2 * b].beam == b && tied[2 * b].token == b);
            CHECK(tied[2 * b + 1].beam == b && tied[2 * b + 1].token == vocab - 1);
            scores[b] = (float) (b - beams) * 0.25f;
            logits[b * vocab + b] = (float) b / 3;
        }
        const auto serial = t2_beam_candidates(logits.data(), vocab, scores, 1);
        for (int threads : { 2, 6, 8 }) {
            const auto parallel = t2_beam_candidates(logits.data(), vocab, scores, threads);
            CHECK(serial.size() == parallel.size());
            for (size_t i = 0; i < serial.size(); ++i) {
                CHECK(serial[i].beam == parallel[i].beam && serial[i].token == parallel[i].token);
                CHECK(serial[i].score == parallel[i].score);
            }
        }
    }
}

static void test_beam_scores() {
    // Compare with scalar log-softmax and a full stable sort, including
    // masked tokens and a maximum in the last (possibly partial) block.
    const std::vector<float> scores = { 0.0f, -0.125f, -0.25f, -1e9f };
    for (int vocab : { 255, 256, 257, 513, 16384 }) {
        std::vector<float> logits(scores.size() * vocab);
        std::vector<t2_beam_candidate> expected;
        for (int b = 0; b < (int) scores.size(); ++b) {
            float * row = logits.data() + b * vocab;
            for (int v = 0; v < vocab; ++v) {
                row[v] = v % 17 == 0 ? -INFINITY : -0.125f * ((31 * v + b) % 113);
            }
            row[vocab - 1] = 1.0f;
            const float mx = *std::max_element(row, row + vocab);
            double sum = 0.0;
            for (int v = 0; v < vocab; ++v) {
                sum += std::exp((double) (row[v] - mx));
            }
            const float lse = (float) std::log(sum);
            for (int v = 0; v < vocab; ++v) {
                expected.push_back({ row[v] - mx - lse + scores[b], b, v });
            }
        }
        std::stable_sort(expected.begin(), expected.end(), [](const t2_beam_candidate & a,
                                                              const t2_beam_candidate & b) {
            return a.score > b.score;
        });
        const auto actual = t2_beam_candidates(logits.data(), vocab, scores, 6);
        CHECK(actual.size() == 2 * scores.size());
        for (size_t i = 0; i < actual.size(); ++i) {
            CHECK(actual[i].beam == expected[i].beam && actual[i].token == expected[i].token);
            CHECK(actual[i].score == expected[i].score);
        }
    }
}

static void test_torch_randn() {
    // Compare with the standard engine across both MT wrap points, including
    // a regenerated tail crossing into the next 624-word block.
    for (int n : { 226, 227, 228, 609, 623, 624, 625, 1248, 1249, 32771 }) {
        const uint64_t seed = 0x12345678ffffffffULL - n;
        std::mt19937 gen((uint32_t) seed);
        auto uniform = [&]() { return (float) ((gen() & 0xffffffu) / 16777216.0); };
        std::vector<float> expected(n), actual(n);
        std::generate(expected.begin(), expected.end(), uniform);
        auto block = [&](int start) {
            for (int j = start; j < start + 8; ++j) {
                const float r = std::sqrt(-2 * std::log(1.0f - expected[j]));
                const float a = (float) (2.0 * M_PI * expected[j + 8]);
                expected[j] = r * std::cos(a);
                expected[j + 8] = r * std::sin(a);
            }
        };
        for (int i = 0; i + 16 <= n; i += 16) {
            block(i);
        }
        if (n % 16) {
            std::generate(expected.end() - 16, expected.end(), uniform);
            block(n - 16);
        }
        t2_torch_randn(seed, n, actual.data(), 6);
        CHECK(std::memcmp(expected.data(), actual.data(), n * sizeof(float)) == 0);
    }
    // Exercise the dispatch threshold, uneven block counts and the overlapping
    // final block that PyTorch regenerates when n is not a multiple of 16.
    for (int n : { 32767, 32768, 160000, 160007 }) {
        std::vector<float> serial(n), parallel(n);
        t2_torch_randn(n, n, serial.data(), 1);
        t2_torch_randn(n, n, parallel.data(), 6);
        CHECK(std::memcmp(serial.data(), parallel.data(), n * sizeof(float)) == 0);
    }
    // torch.Generator().manual_seed(n); torch.randn(n, generator=g)
    {
        std::vector<float> v(16);
        t2_torch_randn(16, 16, v.data());
        CHECK(v[0] == -0x1.5bcb2ap-2f);
        CHECK(v[1] == -0x1.8a5bf4p-1f);
        CHECK(v[2] == 0x1.c9aee4p+0f);
        CHECK(v[3] == -0x1.3e1b6cp-1f);
        CHECK(v[14] == -0x1.854306p-1f);
        CHECK(v[15] == -0x1.26862cp+0f);
    }
    {
        // n % 16 != 0: the last 16 values are recomputed
        std::vector<float> v(37);
        t2_torch_randn(37, 37, v.data());
        CHECK(v[0] == -0x1.806642p-4f);
        CHECK(v[1] == -0x1.fbe4fap-2f);
        CHECK(v[35] == 0x1.435ddap+1f);
        CHECK(v[36] == 0x1.438d3ap+1f);
    }
}

static void test_mel_real_fft() {
    t2_mel_config cfg;
    cfg.n_fft = cfg.win_length = cfg.hop_length = 16;
    cfg.n_mels = 3;
    cfg.preemphasis = 0.0f;
    cfg.log_guard = 1.0f; // make the FFT scale observable after normalization
    std::vector<float> filters(3 * 9), window(16, 1.0f), pcm(64), mel;
    filters[0] = filters[9 + 4] = filters[18 + 8] = 1.0f; // DC, bin 4, Nyquist
    // The first centered frame starts eight samples before the signal.
    pcm[0] = pcm[8] = pcm[9] = pcm[24] = pcm[40] = pcm[42] = 1.0f;
    pcm[25] = -1.0f;
    CHECK(t2_compute_features(cfg, filters.data(), window.data(), pcm.data(), pcm.size(), false, 1, mel) == 4);
    CHECK(mel.size() == 12);
    if (mel.size() != 12) {
        return;
    }
    const float power[3][4] = { { 1, 4, 0, 4 }, { 1, 2, 2, 0 }, { 1, 0, 4, 4 } };
    for (int b = 0; b < 3; ++b) {
        double sum = 0.0, sum_sq = 0.0;
        for (float p : power[b]) {
            const double x = std::log(1.0 + p);
            sum += x;
            sum_sq += x * x;
        }
        const double den = std::sqrt((sum_sq - sum * sum / 4) / 3) + cfg.norm_eps;
        for (int t = 0; t < 4; ++t) {
            const double ref = (std::log(1.0 + power[b][t]) - sum / 4) / den;
            CHECK(std::fabs(mel[t * 3 + b] - ref) < 1e-5);
        }
    }
}

static void test_mel_center_padding() {
    t2_mel_config cfg;
    cfg.win_length = 6;
    cfg.hop_length = cfg.n_mels = 1;
    cfg.preemphasis = 0.5f;
    cfg.log_guard = 1.0f;
    // After pre-emphasis only samples 0 and 3 are nonzero, both equal to 1.
    // The centered window sees weights (4,0), (3,6), (2,5) and (1,4).
    const float pcm[]     = { 1, 0.5f, 0.25f, 1.125f, 0.5625f };
    const float window[]  = { 1, 2, 3, 4, 5, 6 };
    const float filters[] = { 1, 0, 0, 0, 0 }; // DC
    const double log_power[] = { std::log(17.0), std::log(82.0), std::log(50.0), std::log(26.0) };
    double mean = 0.0, sum_sq = 0.0;
    for (double x : log_power) {
        mean += x / 4;
        sum_sq += x * x;
    }
    const double den = std::sqrt((sum_sq - 4 * mean * mean) / 3) + cfg.norm_eps;
    for (int n : { 8, 9 }) {
        cfg.n_fft = n;
        std::vector<float> mel;
        CHECK(t2_compute_features(cfg, filters, window, pcm, n - 4, false, 1, mel) == 4);
        CHECK(mel.size() == 4);
        if (mel.size() == 4) {
            for (int f = 0; f < 4; ++f) {
                CHECK(std::fabs(mel[f] - (log_power[f] - mean) / den) < 1e-5);
            }
        }
    }
}

static void test_mel_dither() {
    t2_mel_config cfg;
    cfg.n_fft = cfg.win_length = 8;
    cfg.hop_length = 3;
    cfg.n_mels = 1;
    cfg.dither = 1.0f / 64; // exact scaling even when multiply-add is fused
    const float window[]  = { 1, 1, 1, 1, 1, 1, 1, 1 };
    const float filters[] = { 1, 0, 1, 0, 1 };
    for (int n : { 15, 16, 17, 37 }) {
        std::vector<float> pcm(n), dithered(n), expected, actual;
        t2_torch_randn(n, n, dithered.data());
        for (int i = 0; i < n; ++i) {
            pcm[i] = (i % 5 - 2) / 8.0f;
            dithered[i] = pcm[i] + cfg.dither * dithered[i];
        }
        CHECK(t2_compute_features(cfg, filters, window, dithered.data(), n, false, 1, expected) == n / 3);
        CHECK(t2_compute_features(cfg, filters, window, pcm.data(), n, true, 1, actual) == n / 3);
        CHECK(actual == expected);
    }
}

static void test_mel_parallel_frames() {
    t2_mel_config cfg;
    cfg.n_mels = 3;
    const int freq = cfg.n_fft / 2 + 1;
    std::vector<float> filters(cfg.n_mels * freq), window(cfg.win_length, 1.0f);
    filters[0] = filters[freq + 3] = filters[3 * freq - 1] = 1.0f;
    std::vector<float> serial, parallel;
    // Cross the 64-frame threshold and leave a shorter final job.
    for (int frames : { 64, 65, 321 }) {
        std::vector<float> pcm(frames * cfg.hop_length + 7);
        for (size_t i = 0; i < pcm.size(); ++i) {
            pcm[i] = ((int) (i % 37) - 18) / 32.0f;
        }
        CHECK(t2_compute_features(cfg, filters.data(), window.data(), pcm.data(), pcm.size(), true, 1, serial) == frames);
        CHECK(t2_compute_features(cfg, filters.data(), window.data(), pcm.data(), pcm.size(), true, 6, parallel) == frames);
        CHECK(parallel == serial);
    }
}

static void test_unicode() {
    CHECK(t2_nfkc_casefold("Straße") == "strasse");
    CHECK(t2_nfkc_casefold("ＡＢＣ") == "abc");  // fullwidth -> ASCII
    CHECK(t2_nfkc_casefold("ﬁ") == "fi");
    CHECK(t2_is_cj_script("我们今天去 park"));
    CHECK(!t2_is_cj_script("hello 世界"));
    CHECK(t2_graphemes("e\xCC\x81x").size() == 2); // e + combining acute, x
}

static void test_ctc_align() {
    // 6 frames, classes {0: a, 1: b, 2: blank}; the best path is a a _ b b _
    const int T = 6, C = 3;
    const float hi = std::log(0.9f), lo = std::log(0.05f);
    std::vector<float> lp = {
        hi, lo, lo,  hi, lo, lo,  lo, lo, hi,
        lo, hi, lo,  lo, hi, lo,  lo, lo, hi,
    };
    std::vector<int32_t> path;
    CHECK(t2_ctc_forced_align(lp.data(), T, C, { 0, 1 }, 2, path));
    CHECK((path == std::vector<int32_t>{ 0, 0, 2, 1, 1, 2 }));
    const auto spans = t2_merge_tokens(path, 2);
    CHECK(spans.size() == 2);
    CHECK(spans[0].start == 0 && spans[0].end == 2);
    CHECK(spans[1].start == 3 && spans[1].end == 5);
    // repeated labels need a blank in between
    CHECK(!t2_ctc_forced_align(lp.data(), 2, C, { 0, 0 }, 2, path));
    CHECK(t2_ctc_forced_align(lp.data(), 3, C, { 0, 0 }, 2, path));
    CHECK((path == std::vector<int32_t>{ 0, 2, 0 }));

    // At the last frame both advances into label 1 score higher than
    // staying, but tie each other. Preserve the reference stay rule.
    const float tie[] = { 0, 0, 1,  0, 0, 1,  0, 0, 0 };
    CHECK(t2_ctc_forced_align(tie, 3, C, { 0, 1 }, 2, path));
    CHECK((path == std::vector<int32_t>{ 0, 1, 1 }));
    CHECK(t2_ctc_forced_align(tie, 3, C, {}, 2, path));
    CHECK((path == std::vector<int32_t>{ 2, 2, 2 }));
}

static void test_ctc_word_times() {
    // Repeated label 3, blank 4 and label 1. Class 0 is unreachable even
    // though it has the highest logit. Per-frame offsets must cancel.
    const std::vector<t2_align_word> words = { { "a", { 3 } }, { "a", { 3 } }, { "b", { 1 } } };
    const int path[] = { 3, 4, 4, 4, 3, 1 };
    float logits[6 * 5];
    for (int t = 0; t < 6; ++t) {
        for (int c = 0; c < 5; ++c) {
            logits[t * 5 + c] = 1000.0f * (t - 3) + (c == 0 ? 10.0f : c == path[t] ? 5.0f : 0.0f);
        }
    }
    std::vector<t2_timed_word> timed;
    std::vector<std::string> unaligned;
    std::string error;
    auto check_times = [&]() {
        CHECK(error.empty() && unaligned.empty());
        CHECK(timed.size() == 3);
        if (timed.size() == 3) {
            CHECK(timed[0].t0 == 0.00 && timed[0].t1 == 0.08);
            CHECK(timed[1].t0 == 0.32 && timed[1].t1 == 0.40);
            CHECK(timed[2].t0 == 0.40 && timed[2].t1 == 0.46);
        }
    };
    t2_align_classes classes;
    classes.init(words, 4);
    t2_align_chunk({}, words, classes, logits, 6, 5, nullptr, 46, timed, unaligned, error);
    check_times();

    std::vector<t2_align_chunk_data> chunks(2);
    t2_align_collect(classes, logits, 3, 5, 24, 8, nullptr, chunks[0]);
    t2_align_collect(classes, logits + 3 * 5, 3, 5, 22, 8, nullptr, chunks[1]);
    // A reduced projection is packed in sorted label order, including blank.
    std::vector<float> compact;
    for (int t = 0; t < 3; ++t) {
        for (int id : classes.ids) {
            compact.push_back(logits[t * 5 + id]);
        }
    }
    t2_align_chunk_data reduced;
    t2_align_collect(classes, compact.data(), 3, (int) classes.ids.size(), 24, 8, nullptr, reduced);
    CHECK(reduced.scores == chunks[0].scores);
    t2_align_text({}, words, classes, chunks, timed, unaligned, error);
    check_times();

    // Two adjacent equal labels need a blank, forcing each frame to split in two.
    t2_align_chunk({}, words, classes, logits + 4 * 5, 2, 5, nullptr, 16, timed, unaligned, error);
    CHECK(error.empty() && timed.size() == 3 && timed[1].t0 == 0.08 && timed[2].t1 == 0.16);
    classes.init({}, 4);
    t2_align_chunk({}, {}, classes, nullptr, 0, 5, nullptr, 0, timed, unaligned, error);
    CHECK(error.empty() && unaligned.empty() && timed.empty());
}

static void test_split_audio() {
    const int sr = 16000;
    std::vector<float> x(sr * 70, 0.1f);
    // a quiet window near 33 s
    for (int i = 33 * sr; i < 33 * sr + 1600; ++i) {
        x[i] = 0.0f;
    }
    bool chunked = false;
    auto ch = t2_split_audio(x.data(), (int64_t) x.size(), sr, 35.0f, 5.0f, 1600, chunked);
    CHECK(chunked);
    CHECK(ch.size() == 3);
    CHECK(ch[0].start == 0 && ch[0].end == 33 * sr);
    CHECK(ch.back().end == (int64_t) x.size());
    auto one = t2_split_audio(x.data(), 30 * sr, sr, 35.0f, 5.0f, 1600, chunked);
    CHECK(!chunked && one.size() == 1);
}

static void check_wav(const uint8_t * wav, size_t size, const std::vector<float> & expected, bool valid = true,
                      int rate = 16000) {
    const char * path = "test-units-pcm.wav";
    FILE * f = fopen(path, "wbx");
    CHECK(f != nullptr);
    if (!f) return;
    CHECK(fwrite(wav, 1, size, f) == size);
    CHECK(fclose(f) == 0);
    std::vector<float> mono;
    std::string err;
    int sr = 0;
    const bool ok = t2_read_wav(path, mono, sr, err);
    CHECK(ok == valid);
    if (ok) {
        auto matches = [](const float * data, size_t n, const std::vector<float> & expected) {
            return n == expected.size() && (!n || memcmp(data, expected.data(), n * sizeof(float)) == 0);
        };
        CHECK(sr == rate && matches(mono.data(), mono.size(), expected));
        int count = -1;
        float * samples = nullptr;
        CHECK(t2_load_audio_file(path, &samples, &count) == 0);
        const auto converted = t2_resample(expected, rate, 16000);
        CHECK(samples && count >= 0 && matches(samples, (size_t) count, converted));
        t2_free_audio(samples);
    }
    CHECK(std::remove(path) == 0);
}

static void write_u32(uint8_t * dst, uint32_t x) {
    for (int k = 0; k < 4; ++k) {
        dst[k] = (uint8_t) (x >> (8 * k));
    }
}

static void test_wav_pcm16() {
    // Same 12 data bytes interpreted as mono, stereo or padded mono.
    uint8_t wav[] = {
        'R','I','F','F', 48,0,0,0, 'W','A','V','E', 'f','m','t',' ', 16,0,0,0,
        1,0, 1,0, 0x80,0x3e,0,0, 0x00,0x7d,0,0, 2,0, 16,0,
        'd','a','t','a', 12,0,0,0,
        0,0x80, 0xff,0x7f, 0,0x80, 0,0x80, 0xff,0x7f, 0xff,0x7f
    };
    auto check = [&](int channels, int frame, const std::vector<float> & expected, bool valid = true) {
        wav[22] = (uint8_t) channels;
        wav[29] = (uint8_t) (16000 * frame >> 8);
        wav[32] = (uint8_t) frame;
        check_wav(wav, sizeof(wav), expected, valid);
    };
    const float hi = 32767.0f / 32768.0f;
    check(1, 2, { -1, hi, -1, -1, hi, hi });
    check(2, 4, { -1.0f / 65536.0f, -1, hi });
    check(1, 4, { -1, -1, hi });
    check(2, 2, {}, false); // too few bytes per frame
}

static void test_wav_pcm24() {
    // A two-byte JUNK payload moves the first sample off a four-byte boundary.
    const int32_t values[] = { -8388608, 8388607, 1, -1, 8388607, 8388607, -8388608, -8388608, 0, 256, -257 };
    for (int channels : { 1, 2, 3 }) {
        for (int frames : { 1, 3, 4, 5, 7, 8, 9, 15, 16, 17 }) {
            const int stride = 3 * channels;
            std::vector<uint8_t> wav = {
                'R','I','F','F', 0,0,0,0, 'W','A','V','E', 'f','m','t',' ', 16,0,0,0,
                1,0, (uint8_t) channels,0, 0x80,0x3e,0,0, 0,0,0,0, (uint8_t) stride,0, 24,0,
                'J','U','N','K', 2,0,0,0, 0,0, 'd','a','t','a', (uint8_t) (stride * frames),0,0,0
            };
            std::vector<float> expected;
            for (int i = 0; i < frames; ++i) {
                double sum = 0.0;
                for (int c = 0; c < channels; ++c) {
                    const int32_t x = values[(i * channels + c) % std::size(values)];
                    sum += x / 8388608.0;
                    for (int k = 0; k < 3; ++k) {
                        wav.push_back((uint8_t) ((uint32_t) x >> (8 * k)));
                    }
                }
                expected.push_back((float) (sum / channels));
            }
            if (wav.size() % 2) wav.push_back(0);
            write_u32(wav.data() + 4, (uint32_t) wav.size() - 8);
            write_u32(wav.data() + 28, 16000 * stride);
            check_wav(wav.data(), wav.size(), expected);
        }
    }
}

static void test_wav32() {
    // Cancellation, 33-bit sums, subnormals and large finite floats. A JUNK
    // chunk leaves the first sample only two-byte aligned.
    const uint32_t bits[] = { 0x7fffffff, 0x80000000, 0x80000000, 0x80000000,
                              0x7f7fffff, 0x7f7fffff, 0x00000001, 0x00800000,
                              0x3f800000, 0xbf800000, 0x01000001, 0xfeffffff,
                              0x7fffffff, 0x7fffffff, 0x00000000, 0x80000000 };
    for (int format : { 1, 3 }) {
        for (int channels : { 1, 2, 3 }) {
            for (int frames : { 0, 1, 3, 4, 5, 8, 17 }) {
                const int stride = channels * 4;
                std::vector<uint8_t> wav = {
                    'R','I','F','F', 0,0,0,0, 'W','A','V','E', 'f','m','t',' ', 16,0,0,0,
                    (uint8_t) format,0, (uint8_t) channels,0, 0x80,0x3e,0,0, 0,0,0,0, (uint8_t) stride,0, 32,0,
                    'J','U','N','K', 2,0,0,0, 0,0, 'd','a','t','a', 0,0,0,0,
                };
                write_u32(wav.data() + 28, 16000 * stride);
                write_u32(wav.data() + 50, frames * stride);
                wav.resize(54 + frames * stride);
                write_u32(wav.data() + 4, (uint32_t) wav.size() - 8);
                std::vector<float> expected;
                for (int f = 0; f < frames; ++f) {
                    double sum = 0;
                    for (int c = 0; c < channels; ++c) {
                        const int i = f * channels + c;
                        const uint32_t word = bits[i % std::size(bits)];
                        write_u32(wav.data() + 54 + 4 * i, word);
                        float x;
                        memcpy(&x, &word, 4);
                        sum += format == 1 ? (int32_t) word / 2147483648.0 : (double) x;
                    }
                    expected.push_back((float) (sum / channels));
                }
                check_wav(wav.data(), wav.size(), expected);
            }
        }
    }
}

static void test_wav_blocks() {
    // Extensible PCM, a padded odd chunk and 6-byte frames that straddle
    // the first read boundary. Ignore trailing metadata.
    constexpr uint32_t frames = 280001;
    std::vector<uint8_t> wav = {
        'R','I','F','F', 0,0,0,0, 'W','A','V','E', 'f','m','t',' ', 40,0,0,0,
        0xfe,0xff, 2,0, 0x80,0x3e,0,0, 0,0x77,1,0, 6,0, 24,0, 22,0, 24,0, 3,0,0,0,
        1,0,0,0, 0,0,16,0, 0x80,0,0,0xaa,0,0x38,0x9b,0x71,
        'J','U','N','K', 3,0,0,0, 5,6,7,0, 'd','a','t','a', 0,0,0,0
    };
    size_t length_offset = wav.size() - 4;
    wav.reserve(wav.size() + frames * 6 + 12);
    std::vector<float> expected(frames);
    for (uint32_t i = 0; i < frames; ++i) {
        expected[i] = i / 16777216.0f;
        wav.insert(wav.end(), { (uint8_t) i, (uint8_t) (i >> 8), (uint8_t) (i >> 16), 0, 0, 0 });
    }
    auto check = [&](uint32_t declared) {
        write_u32(wav.data() + 4, (uint32_t) wav.size() - 8);
        write_u32(wav.data() + length_offset, declared);
        check_wav(wav.data(), wav.size(), expected);
    };
    check(0);
    check(UINT32_MAX);
    wav.insert(wav.end(), { 'L','I','S','T', 4,0,0,0, 0,0,0,0 });
    check(frames * 6);

    // Put the fmt chunk ID and its size on opposite sides of a refill.
    const size_t extra = 768 * 1024 - 4 - 12;
    wav.insert(wav.begin() + 12, extra, 0);
    memcpy(wav.data() + 12, "JUNK", 4);
    write_u32(wav.data() + 16, (uint32_t) extra - 8);
    length_offset += extra;
    check(frames * 6);
}

static void test_wav_resample() {
    // Compare the public loader with decoding and resampling in memory.
    // Include a zero-length result, upsampling and a partial final frame.
    for (int rate : { 8000, 44100, 48000, 192000 }) {
        // Cross the 768 KiB read boundary and vDSP block/worker boundaries.
        for (int frames : { 0, 1, 97, 7001, 196608, 196609, 393217 }) {
            std::vector<uint8_t> wav = {
                'R','I','F','F', 0,0,0,0, 'W','A','V','E', 'f','m','t',' ', 16,0,0,0,
                1,0, 2,0, 0,0,0,0, 0,0,0,0, 4,0, 16,0, 'd','a','t','a', 0,0,0,0,
            };
            wav.resize(44 + 4 * frames + 2);
            write_u32(wav.data() + 4, (uint32_t) wav.size() - 8);
            write_u32(wav.data() + 24, rate);
            write_u32(wav.data() + 28, rate * 4);
            write_u32(wav.data() + 40, frames * 4 + 2);
            std::vector<float> expected(frames);
            uint32_t seed = 1;
            for (int i = 0; i < frames; ++i) {
                seed = seed * 1664525u + 1013904223u;
                write_u32(wav.data() + 44 + i * 4, seed);
                expected[i] = ((int16_t) seed + (int16_t) (seed >> 16)) / 65536.0f;
            }
            check_wav(wav.data(), wav.size(), expected, true, rate);
        }
    }
}

static void test_resample() {
    // a 1 kHz tone at 48 kHz -> 16 kHz keeps its amplitude
    std::vector<float> x(48000);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = 0.5f * std::sin(2.0 * M_PI * 1000.0 * i / 48000.0);
    }
    auto y = t2_resample(x, 48000, 16000);
    CHECK(y.size() == 16000);
    double err = 0.0;
    for (size_t i = 1000; i < 15000; ++i) {
        const double ref = 0.5 * std::sin(2.0 * M_PI * 1000.0 * i / 16000.0);
        err = std::max(err, std::fabs(y[i] - ref));
    }
    CHECK(err < 1e-3);

    // Each phase-aligned 100 ms window plus 10 ms margins stays below
    // both the dispatch and vDSP thresholds. The margins cover every tap.
    for (int sr : { 24000, 32000, 44100, 48000, 88200, 96000, 176400, 192000 }) {
        std::vector<float> input(4 * sr + 37);
        uint32_t seed = 1;
        for (float & v : input) {
            seed = seed * 1664525u + 1013904223u;
            v = (seed >> 9) / 4194304.0f - 1.0f;
        }
        const auto whole = t2_resample(input, sr, 16000);
        const size_t expected = input.size() * 16000 / sr;
        CHECK(whole.size() == expected);
        for (int s = 0; s < 40; ++s) {
            const int start = s == 0 ? 0 : s * sr / 10 - sr / 100;
            const int end = s == 39 ? (int) input.size() : (s + 1) * sr / 10 + sr / 100;
            const std::vector<float> window(input.begin() + start, input.begin() + end);
            const auto part = t2_resample(window, sr, 16000);
            const size_t offset = s == 0 ? 0 : 160;
            const size_t count = s == 39 ? expected - s * 1600 : 1600;
            CHECK(part.size() >= offset + count && whole.size() >= s * 1600 + count &&
                  memcmp(part.data() + offset, whole.data() + s * 1600, count * sizeof(float)) == 0);
        }
    }
}

static void test_word_boundaries() {
    // two words; the boundary scores peak at 10/20 and 25/40
    std::vector<double> s(61, -5.0), e(61, -5.0);
    s[10] = 0.0;
    e[20] = 0.0;
    s[25] = 0.0;
    e[40] = 0.0;
    std::vector<std::pair<int, int>> out;
    CHECK(t2_place_word_boundaries(s, e, { { 8, 24 }, { 24, 40 } }, 48, 0.05, 6, out));
    CHECK(out.size() == 2);
    CHECK(out[0].first == 10 && out[0].second == 20);
    CHECK(out[1].first == 25 && out[1].second == 40);
}

static void test_vad() {
    // 1 s of low noise, 1 s of a loud tone, 1 s of low noise
    const int sr = 16000;
    std::vector<float> x(3 * sr);
    uint32_t seed = 1;
    for (size_t i = 0; i < x.size(); ++i) {
        seed = seed * 1664525u + 1013904223u;
        x[i] = 0.001f * ((seed >> 9) / 4194304.0f - 1.0f);
        if (i >= (size_t) sr && i < (size_t) 2 * sr) {
            x[i] += 0.3f * std::sin(2.0 * M_PI * 440.0 * i / sr);
        }
    }
    t2_vad vad;
    vad.reset();
    vad.push(x.data(), 7000); // in pieces
    vad.push(x.data() + 7000, (int64_t) x.size() - 7000);
    CHECK(vad.n_frames() == 150);
    CHECK(!vad.any_speech(5, 45));
    CHECK(vad.any_speech(55, 95));
    CHECK(vad.is_speech(75));
    CHECK(!vad.is_speech(140));
    CHECK(vad.silence_before(150, 0) >= 30);
    vad.forget_before(100);
    CHECK(vad.n_frames() == 150 && !vad.is_speech(75));
}

int main() {
    test_greedy_token();
    test_beam_candidates();
    test_beam_scores();
    test_vad();
    test_torch_randn();
    test_mel_real_fft();
    test_mel_center_padding();
    test_mel_dither();
    test_mel_parallel_frames();
    test_unicode();
    test_ctc_align();
    test_ctc_word_times();
    test_split_audio();
    test_wav_pcm16();
    test_wav_pcm24();
    test_wav32();
    test_wav_blocks();
    test_wav_resample();
    test_resample();
    test_word_boundaries();
    if (g_failures) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    fprintf(stderr, "all unit tests passed\n");
    return 0;
}
