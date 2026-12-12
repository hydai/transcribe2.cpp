// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
// log-mel feature extraction, matching transformers' CohereAsrFeatureExtractor
#pragma once

#include <cstdint>
#include <vector>

struct t2_mel_config {
    int   sample_rate = 16000;
    int   n_fft       = 512;
    int   win_length  = 400;
    int   hop_length  = 160;
    int   n_mels      = 128;
    float preemphasis = 0.97f;
    float dither      = 1e-5f;
    float log_guard   = 5.9604644775390625e-08f; // 2^-24
    float norm_eps    = 1e-5f;
};

// Bit-exact re-implementation of PyTorch's CPU torch.randn(n) after manual_seed(seed)
// (mt19937 + Box-Muller on 16-value blocks), used by the deterministic dither.
void t2_torch_randn(uint64_t seed, int64_t n, float * out, int n_threads = 1);

// Compute the normalized log-mel features of one (unpadded) audio chunk.
//   mel_filters: [n_mels][n_fft/2+1], window: [win_length]
//   out: [n_frames][n_mels] with n_frames = n_samples / hop_length (the valid frames)
// Returns n_frames (0 if the audio is too short).
int t2_compute_features(const t2_mel_config & cfg, const float * mel_filters, const float * window, const float * pcm,
                        int64_t n_samples, bool dither, int n_threads, std::vector<float> & out);
