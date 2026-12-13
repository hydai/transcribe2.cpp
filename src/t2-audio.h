// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
// audio input: file decoding, resampling and long-audio chunking
#pragma once

#include <cstdint>
#include <string>
#include <vector>

// Read a RIFF/WAVE file (PCM 8/16/24/32-bit, IEEE float 32/64, WAVE_FORMAT_EXTENSIBLE).
// Multi-channel audio is averaged to mono. Returns false (and sets err) on failure.
bool t2_read_wav(const std::string & path, std::vector<float> & mono, int & sample_rate, std::string & err);

// Decode any format ffmpeg understands to `sample_rate` Hz mono float.
bool t2_read_audio_ffmpeg(const std::string & path, int sample_rate, std::vector<float> & mono, std::string & err);

// Band-limited (windowed-sinc) resampling.
std::vector<float> t2_resample(const std::vector<float> & in, int sr_in, int sr_out);

// Return mono float samples at the requested rate, or nullptr on error.
// Release the returned buffer with t2_free_audio().
float * t2_load_audio(const std::string & path, int sample_rate, int & n_samples, std::string & err);

struct t2_chunk {
    int64_t start; // first sample
    int64_t end;   // one past the last sample
};

// Split long audio like CohereAsrFeatureExtractor: audio up to (max_clip_s - overlap_s) seconds is one
// chunk; longer audio is cut into chunks of at most max_clip_s seconds, each ending at the quietest
// `min_energy_window`-sample window within the last overlap_s seconds of the chunk.
// `chunked` is set to whether the audio was split (transformers reports chunk indices then).
std::vector<t2_chunk> t2_split_audio(const float * pcm, int64_t n, int sample_rate, float max_clip_s,
                                     float overlap_s, int min_energy_window, bool & chunked);
