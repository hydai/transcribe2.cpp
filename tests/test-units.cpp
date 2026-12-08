// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
#define _USE_MATH_DEFINES
// unit tests for the model-independent parts of transcribe2
#include "t2-align.h"
#include "t2-audio.h"
#include "t2-mel.h"
#include "t2-unicode.h"
#include "t2-vad.h"

#include <cmath>
#include <cstdio>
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

static void test_torch_randn() {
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
    test_vad();
    test_torch_randn();
    test_unicode();
    test_ctc_align();
    test_split_audio();
    test_resample();
    test_word_boundaries();
    if (g_failures) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    fprintf(stderr, "all unit tests passed\n");
    return 0;
}
