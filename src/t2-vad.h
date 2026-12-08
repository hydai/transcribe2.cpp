// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
//
// a small energy-based voice activity detector with an adaptive noise floor, used by the streaming
// mode to skip silent audio and to detect the end of utterances
#pragma once

#include <cstdint>
#include <vector>

struct t2_vad {
    // settings
    int   sample_rate  = 16000;
    int   frame_len    = 320;    // 20 ms
    float snr_db       = 10.0f;  // speech: frame energy above the noise floor by this much ...
    float min_db       = -55.0f; // ... and above this absolute level (dBFS)
    float floor_db     = -80.0f; // the noise floor never goes below this
    float rise_db      = 0.05f;  // noise floor increase per frame while above it (2.5 dB/s)
    int   hangover     = 10;     // frames that stay "speech" after the last loud frame (200 ms)

    void reset();
    // process audio (any length); one decision per complete frame, frames counted from the first sample
    void push(const float * x, int64_t n);

    int64_t n_frames() const { return frame0 + (int64_t) speech.size(); }
    bool    is_speech(int64_t frame) const;
    // any speech in the frames [f0, f1)
    bool    any_speech(int64_t f0, int64_t f1) const;
    // trailing non-speech frames before frame f1 (scanning back to f0 at most)
    int64_t silence_before(int64_t f1, int64_t f0) const;
    // forget the decisions of frames before f (keeps memory bounded)
    void    forget_before(int64_t f);

    // state
    std::vector<uint8_t> speech;      // decisions of frames [frame0, n_frames())
    int64_t              frame0 = 0;
    std::vector<float>   partial;     // samples of the incomplete frame
    float                noise_db = -60.0f;
    int                  hang     = 0;
    float                hp_x = 0.0f, hp_y = 0.0f; // high-pass filter state
    bool                 started = false;
};
