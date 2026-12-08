// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
#define _USE_MATH_DEFINES
#include "t2-vad.h"

#include <algorithm>
#include <cmath>

void t2_vad::reset() {
    speech.clear();
    frame0   = 0;
    partial.clear();
    noise_db = -60.0f;
    hang     = 0;
    hp_x = hp_y = 0.0f;
    started  = false;
}

void t2_vad::push(const float * x, int64_t n) {
    // first-order high-pass at ~100 Hz removes DC offsets and rumble
    const float rc    = 1.0f / (2.0f * (float) M_PI * 100.0f);
    const float dt    = 1.0f / (float) sample_rate;
    const float alpha = rc / (rc + dt);
    for (int64_t i = 0; i < n; ++i) {
        const float y = alpha * (hp_y + x[i] - hp_x);
        hp_x = x[i];
        hp_y = y;
        partial.push_back(y);
        if ((int) partial.size() < frame_len) {
            continue;
        }
        double e = 0.0;
        for (float v : partial) {
            e += (double) v * v;
        }
        partial.clear();
        const float db = 10.0f * (float) std::log10(e / frame_len + 1e-12);
        if (!started) {
            noise_db = std::max(db, floor_db);
            started  = true;
        }
        // noise floor: follows quiet frames down immediately, rises slowly through loud ones
        if (db < noise_db) {
            noise_db = std::max(db, floor_db);
        } else {
            noise_db = std::min(db, noise_db + rise_db);
        }
        const bool loud = db > noise_db + snr_db && db > min_db;
        if (loud) {
            hang = hangover;
        } else if (hang > 0) {
            --hang;
        }
        speech.push_back(loud || hang > 0 ? 1 : 0);
    }
}

bool t2_vad::is_speech(int64_t f) const {
    if (f < frame0 || f >= n_frames()) {
        return false;
    }
    return speech[(size_t) (f - frame0)] != 0;
}

bool t2_vad::any_speech(int64_t f0, int64_t f1) const {
    f0 = std::max(f0, frame0);
    f1 = std::min(f1, n_frames());
    for (int64_t f = f0; f < f1; ++f) {
        if (speech[(size_t) (f - frame0)]) {
            return true;
        }
    }
    return false;
}

int64_t t2_vad::silence_before(int64_t f1, int64_t f0) const {
    f1 = std::min(f1, n_frames());
    f0 = std::max(f0, frame0);
    int64_t n = 0;
    for (int64_t f = f1 - 1; f >= f0 && !speech[(size_t) (f - frame0)]; --f) {
        ++n;
    }
    return n;
}

void t2_vad::forget_before(int64_t f) {
    if (f <= frame0) {
        return;
    }
    const int64_t k = std::min<int64_t>(f - frame0, (int64_t) speech.size());
    speech.erase(speech.begin(), speech.begin() + k);
    frame0 += k;
}
