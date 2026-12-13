// SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
// Copyright 2026 The transcribe2.cpp Authors
//
// Portions of this file are derived from the following works and modified for this project:
//
// * The feature extraction follows transformers' CohereAsrFeatureExtractor
//   (src/transformers/models/cohere_asr/feature_extraction_cohere_asr.py).
//     Copyright 2025 The HuggingFace Inc. team. All rights reserved.
//     Licensed under the Apache License, Version 2.0.
//
// * t2_torch_randn reproduces PyTorch's CPU torch.randn
//   (aten/src/ATen/native/cpu/DistributionTemplates.h: normal_fill, normal_fill_16;
//   aten/src/ATen/core/TransformationHelper.h: uniform_real).
//     Copyright (c) 2016- Facebook, Inc (Adam Paszke) and the other PyTorch contributors.
//     Licensed under the BSD 3-Clause License; see THIRD_PARTY_NOTICES.md for the full text.

#define _USE_MATH_DEFINES
#include "t2-mel.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <random>
#include <thread>

#ifdef T2_USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#endif

// NOTE: this file must not be compiled with -ffast-math: the dither has to reproduce
// PyTorch's float32 arithmetic exactly.

// ---------------------------------------------------------------------------
// torch.randn (CPU, float32) — aten/src/ATen/native/cpu/DistributionTemplates.h: normal_fill
// ---------------------------------------------------------------------------

// at::uniform_real_distribution<float>: 24 random bits scaled to [0, 1)
static inline float torch_uniform_float(uint32_t bits) {
    return (bits & 0xffffffu) * 0x1p-24f;
}

#if defined(T2_USE_ACCELERATE) && defined(__aarch64__)
// Generate a block at a time so Apple Clang can vectorize the MT19937
// recurrence and tempering separately, without wrapping indices per sample.
class torch_uniforms {
    using mt = std::mt19937;
    static constexpr int N = mt::state_size;
    static constexpr int M = mt::shift_size;
    uint32_t state[N];
    int pos = N;

    static uint32_t twist(uint32_t a, uint32_t b, uint32_t other) {
        const uint32_t y = (a & 0x80000000u) | (b & 0x7fffffffu);
        return other ^ (y >> 1) ^ ((0u - (y & 1u)) & mt::xor_mask);
    }

    void advance() {
        // The second range reads words already updated in this block.
        for (int i = 0; i < N - M; ++i) {
            state[i] = twist(state[i], state[i + 1], state[i + M]);
        }
        for (int i = N - M; i < N - 1; ++i) {
            state[i] = twist(state[i], state[i + 1], state[i + M - N]);
        }
        state[N - 1] = twist(state[N - 1], state[0], state[M - 1]);
        pos = 0;
    }

public:
    explicit torch_uniforms(uint32_t seed) {
        state[0] = seed;
        for (int i = 1; i < N; ++i) {
            const uint32_t x = state[i - 1];
            state[i] = mt::initialization_multiplier * (x ^ (x >> 30)) + i;
        }
    }

    void fill(float * out, int64_t n) {
        while (n > 0) {
            if (pos == N) {
                advance();
            }
            const int count = (int) std::min<int64_t>(n, N - pos);
            for (int i = 0; i < count; ++i) {
                uint32_t x = state[pos + i];
                x ^= x >> mt::tempering_u;
                x ^= (x << mt::tempering_s) & mt::tempering_b;
                x ^= (x << mt::tempering_t) & mt::tempering_c;
                x ^= x >> mt::tempering_l;
                out[i] = torch_uniform_float(x);
            }
            pos += count;
            out += count;
            n -= count;
        }
    }
};
#else
class torch_uniforms {
    std::mt19937 gen;
public:
    explicit torch_uniforms(uint32_t seed) : gen(seed) {}
    void fill(float * out, int64_t n) {
        for (int64_t i = 0; i < n; ++i) {
            out[i] = torch_uniform_float(gen());
        }
    }
};
#endif

static void torch_normal_fill_16(float * data) {
    for (int j = 0; j < 8; ++j) {
        const float u1     = 1 - data[j];
        const float u2     = data[j + 8];
        const float radius = std::sqrt(-2 * std::log(u1));
        const float theta  = 2.0f * M_PI * u2; // computed in double, rounded to float as in PyTorch
        data[j]     = radius * std::cos(theta);
        data[j + 8] = radius * std::sin(theta);
    }
}

static void transform_normals(float * out, int64_t n, int n_threads) {
    // The generator is serial, but each 16-value Box-Muller block is independent.
    // Keep at least 16K samples per task to amortize dispatch on short clips.
#ifdef T2_USE_ACCELERATE
    const int64_t jobs = std::min<int64_t>(n_threads, n / 16384);
    if (jobs > 1) {
        struct batch {
            float * data;
            int64_t blocks, jobs;
        } work{ out, n / 16, jobs };
        dispatch_apply_f(jobs, DISPATCH_APPLY_AUTO, &work, [](void * ctx, size_t i) {
            const auto & w = *static_cast<const batch *>(ctx);
            const int64_t first = w.blocks * (int64_t) i / w.jobs;
            const int64_t end = w.blocks * (int64_t) (i + 1) / w.jobs;
            for (int64_t j = first; j < end; ++j) {
                torch_normal_fill_16(w.data + j * 16);
            }
        });
        return;
    }
#endif
    for (int64_t i = 0; i + 15 < n; i += 16) {
        torch_normal_fill_16(out + i);
    }
}

void t2_torch_randn(uint64_t seed, int64_t n, float * out, int n_threads) {
    if (n < 16) {
        // PyTorch uses a different (serial) path for tiny tensors; never needed for real audio
        std::mt19937 gen((uint32_t) seed);
        std::normal_distribution<float> nd;
        for (int64_t i = 0; i < n; ++i) {
            out[i] = nd(gen);
        }
        return;
    }
    torch_uniforms gen((uint32_t) seed);
    gen.fill(out, n);
    transform_normals(out, n, n_threads);
    if (n % 16 != 0) {
        // the last 16 values are recomputed from fresh uniforms
        float * p = out + n - 16;
        gen.fill(p, 16);
        torch_normal_fill_16(p);
    }
}

// ---------------------------------------------------------------------------
// FFT (radix-2, double precision)
// ---------------------------------------------------------------------------

namespace {

// Match torch's float32 magnitude and rounding before squaring.
float bin_power(double real, double imag) {
    const float re  = (float) real;
    const float im  = (float) imag;
    const float mag = std::sqrt(re * re + im * im);
    return mag * mag;
}

struct fft_plan {
    int n = 0;
    std::vector<int> rev;
    std::vector<std::complex<double>> tw; // exp(-2*pi*i*k/n), k < n/2
#ifdef T2_USE_ACCELERATE
    FFTSetupD setup = nullptr;
    vDSP_Length log2n = 0;
    std::vector<double> packed;

    ~fft_plan() { vDSP_destroy_fftsetupD(setup); }
    fft_plan(const fft_plan &) = delete;
    fft_plan & operator=(const fft_plan &) = delete;
#endif

    explicit fft_plan(int n_) : n(n_) {
        int bits = 0;
        while ((1 << bits) < n) {
            ++bits;
        }
#ifdef T2_USE_ACCELERATE
        if (n >= 4) {
            log2n = bits;
            packed.resize(n);
            setup = vDSP_create_fftsetupD(log2n, kFFTRadix2);
            if (setup) {
                return;
            }
        }
#endif
        rev.resize(n);
        for (int i = 0; i < n; ++i) {
            int r = 0;
            for (int b = 0; b < bits; ++b) {
                r |= ((i >> b) & 1) << (bits - 1 - b);
            }
            rev[i] = r;
        }
        tw.resize(n / 2);
        for (int k = 0; k < n / 2; ++k) {
            const double a = -2.0 * M_PI * k / n;
            tw[k] = { std::cos(a), std::sin(a) };
        }
    }

#ifdef T2_USE_ACCELERATE
    void power_vdsp(const float * frame, const double * win, float * power) {
        // Window directly into vDSP's split even/odd input.
        DSPDoubleSplitComplex z = { packed.data(), packed.data() + n / 2 };
        for (int k = 0; k < n / 2; ++k) {
            z.realp[k] = frame[2 * k]     * win[2 * k];
            z.imagp[k] = frame[2 * k + 1] * win[2 * k + 1];
        }
        vDSP_fft_zripD(setup, &z, 1, log2n, kFFTDirection_Forward);
        // vDSP doubles the forward real FFT and packs Nyquist alongside DC.
        power[0]     = bin_power(0.5 * z.realp[0], 0.0);
        power[n / 2] = bin_power(0.5 * z.imagp[0], 0.0);
        for (int k = 1; k < n / 2; ++k) {
            power[k] = bin_power(0.5 * z.realp[k], 0.5 * z.imagp[k]);
        }
    }
#endif

    void run_radix2(std::complex<double> * x) {
        for (int i = 0; i < n; ++i) {
            if (i < rev[i]) {
                std::swap(x[i], x[rev[i]]);
            }
        }
        for (int len = 2; len <= n; len <<= 1) {
            const int half = len / 2;
            const int step = n / len;
            for (int i = 0; i < n; i += len) {
                for (int k = 0; k < half; ++k) {
                    const std::complex<double> u = x[i + k];
                    const std::complex<double> v = x[i + k + half] * tw[k * step];
                    x[i + k]        = u + v;
                    x[i + k + half] = u - v;
                }
            }
        }
    }
};

bool is_pow2(int n) {
    return n > 0 && (n & (n - 1)) == 0;
}

} // namespace

// ---------------------------------------------------------------------------
// features
// ---------------------------------------------------------------------------

int t2_compute_features(const t2_mel_config & cfg, const float * mel_filters, const float * window, const float * pcm,
                        int64_t n_samples, bool dither, int n_threads, std::vector<float> & out) {
    const int     n_fft  = cfg.n_fft;
    const int     n_freq = n_fft / 2 + 1;
    const int     hop    = cfg.hop_length;
    const int     n_mels = cfg.n_mels;
    // transformers: features_lengths = (n + n_fft//2*2 - n_fft) // hop
    const int64_t n_frames = (n_samples + (n_fft / 2) * 2 - n_fft) / hop;
    out.clear();
    if (n_frames < 2) {
        return 0;
    }

    // dither + pre-emphasis, in float32 exactly as transformers does
    const float * x = pcm;
    std::vector<float> dithered;
    if (dither && cfg.dither > 0.0f) {
        dithered.resize((size_t) n_samples);
        t2_torch_randn((uint64_t) n_samples, n_samples, dithered.data(), n_threads);
        for (int64_t i = 0; i < n_samples; ++i) {
            dithered[i] = pcm[i] + cfg.dither * dithered[i];
        }
        x = dithered.data();
    }
    // Pad after pre-emphasis so each centered frame is a contiguous span,
    // including the frames that extend past either end of the signal.
    const int pad = n_fft / 2;
    std::vector<float> padded((size_t) n_samples + 2 * pad, 0.0f);
    float * y = padded.data() + pad;
    y[0] = x[0];
    for (int64_t i = 1; i < n_samples; ++i) {
        y[i] = x[i] - cfg.preemphasis * x[i - 1];
    }

    // window of win_length centered in n_fft (torch.stft pads it with zeros)
    std::vector<double> win(n_fft, 0.0);
    const int win_off = (n_fft - cfg.win_length) / 2;
    for (int i = 0; i < cfg.win_length; ++i) {
        win[win_off + i] = window[i];
    }

    out.assign((size_t) (n_frames * n_mels), 0.0f);

    // the triangular filters are sparse: only multiply their nonzero range
    std::vector<int> f_lo(n_mels, 0), f_hi(n_mels, 0);
    for (int b = 0; b < n_mels; ++b) {
        const float * fb = mel_filters + (size_t) b * n_freq;
        int lo = 0, hi = n_freq;
        while (lo < n_freq && fb[lo] == 0.0f) {
            ++lo;
        }
        while (hi > lo && fb[hi - 1] == 0.0f) {
            --hi;
        }
        f_lo[b] = lo;
        f_hi[b] = hi;
    }

    auto worker = [&](int64_t f0, int64_t f1) {
        fft_plan plan(is_pow2(n_fft) ? n_fft : 2);
        std::vector<std::complex<double>> buf;
        std::vector<float> power(n_freq);
        auto compute_power = [&](const float * frame) {
#ifdef T2_USE_ACCELERATE
            if (plan.setup) {
                plan.power_vdsp(frame, win.data(), power.data());
                return;
            }
#endif
            if (buf.empty()) {
                buf.resize(n_fft);
            }
            for (int k = 0; k < n_fft; ++k) {
                buf[k] = { frame[k] * win[k], 0.0 };
            }
            if (is_pow2(n_fft)) {
                plan.run_radix2(buf.data());
            } else {
                std::vector<std::complex<double>> tmp(n_freq);
                for (int m = 0; m < n_freq; ++m) {
                    std::complex<double> acc = 0.0;
                    for (int k = 0; k < n_fft; ++k) {
                        const double a = -2.0 * M_PI * (double) k * m / n_fft;
                        acc += buf[k] * std::complex<double>(std::cos(a), std::sin(a));
                    }
                    tmp[m] = acc;
                }
                std::copy(tmp.begin(), tmp.end(), buf.begin());
            }
            for (int m = 0; m < n_freq; ++m) {
                power[m] = bin_power(buf[m].real(), buf[m].imag());
            }
        };
        for (int64_t f = f0; f < f1; ++f) {
            compute_power(padded.data() + f * hop);
            float * o = out.data() + f * n_mels;
            for (int b = 0; b < n_mels; ++b) {
                const float * fb  = mel_filters + (size_t) b * n_freq;
                double        acc = 0.0;
                for (int m = f_lo[b]; m < f_hi[b]; ++m) {
                    acc += (double) fb[m] * power[m];
                }
                o[b] = std::log((float) acc + cfg.log_guard);
            }
        }
    };

    n_threads = std::max(1, std::min<int>(n_threads, (int) ((n_frames + 63) / 64)));
    if (n_threads == 1) {
        worker(0, n_frames);
    } else {
        const int64_t per = (n_frames + n_threads - 1) / n_threads;
#ifdef T2_USE_ACCELERATE
        // Reuse the dispatch pool across chunks. Each job owns its FFT
        // plan and writes a disjoint frame range before normalization.
        auto batch = [&](size_t i) {
            const int64_t f0 = (int64_t) i * per;
            worker(f0, std::min(n_frames, f0 + per));
        };
        dispatch_apply_f((size_t) n_threads, DISPATCH_APPLY_AUTO, &batch, [](void * ctx, size_t i) {
            (*static_cast<decltype(batch) *>(ctx))(i);
        });
#else
        std::vector<std::thread> th;
        for (int t = 0; t < n_threads; ++t) {
            const int64_t f0 = t * per;
            const int64_t f1 = std::min(n_frames, f0 + per);
            if (f0 < f1) {
                th.emplace_back(worker, f0, f1);
            }
        }
        for (auto & t : th) {
            t.join();
        }
#endif
    }

    // Walk contiguous mel bands together so the compiler can vectorize across
    // bands without reordering the frame reductions for any one band.
    std::vector<double> sum(n_mels, 0.0);
    std::vector<float> mean(n_mels), den(n_mels);
    for (int64_t f = 0; f < n_frames; ++f) {
        const float * row = out.data() + f * n_mels;
        for (int b = 0; b < n_mels; ++b) {
            sum[b] += row[b];
        }
    }
    for (int b = 0; b < n_mels; ++b) {
        mean[b] = (float) (sum[b] / n_frames);
        sum[b] = 0.0;
    }
    for (int64_t f = 0; f < n_frames; ++f) {
        const float * row = out.data() + f * n_mels;
        for (int b = 0; b < n_mels; ++b) {
            const double d = row[b] - mean[b]; // float subtraction before widening
            sum[b] += d * d;
        }
    }
    for (int b = 0; b < n_mels; ++b) {
        den[b] = std::sqrt((float) (sum[b] / (n_frames - 1))) + cfg.norm_eps;
    }
    for (int64_t f = 0; f < n_frames; ++f) {
        float * row = out.data() + f * n_mels;
        for (int b = 0; b < n_mels; ++b) {
            row[b] = (row[b] - mean[b]) / den[b];
        }
    }
    return (int) n_frames;
}
