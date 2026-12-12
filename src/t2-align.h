// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
// word timestamps: CTC forced alignment + word boundary refinement
// (transformers' CohereAsrV2Processor.align_word_timestamps)
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

struct t2_vocab;

// a word to time and its CTC labels (none for punctuation-only words)
struct t2_align_word {
    std::string          text;
    std::vector<int32_t> labels;
    bool                 space_before = true; // a space separates it from the previous word in the text
};

struct t2_timed_word {
    std::string text;
    double      t0 = 0.0; // seconds, relative to the start of the aligned audio
    double      t1 = 0.0;
    bool        space_before = true;
};

// The words of `text` with their CTC labels. Chinese / Japanese (or, with an unknown language,
// text mostly in Chinese characters or kana) are timed token by token, other languages word by word.
// merge_bytes: (not in transformers) consecutive byte-fallback tokens of Chinese / Japanese text form one
// word with the decoded character, instead of one "\uFFFD" word per byte without a CTC label
std::vector<t2_align_word> t2_alignment_targets(const t2_vocab & vocab, const std::string & text,
                                                const std::string & language, bool merge_bytes = false);

// torchaudio.functional.forced_align (CTC Viterbi) on additive scores [T][C]; returns the label of
// every frame (blank included), or false if the targets do not fit in T frames.
bool t2_ctc_forced_align(const float * scores, int T, int C, const std::vector<int32_t> & targets, int32_t blank,
                         std::vector<int32_t> & frame_labels);

struct t2_token_span {
    int32_t token;
    int     start; // first frame
    int     end;   // one past the last frame
};

// torchaudio.functional.merge_tokens: one span per run of a non-blank label
std::vector<t2_token_span> t2_merge_tokens(const std::vector<int32_t> & frame_labels, int32_t blank);

// The dynamic program placing every word's start and end (transformers' _place_word_boundaries).
// Returns false when no placement satisfies the constraints.
bool t2_place_word_boundaries(const std::vector<double> & start_scores, const std::vector<double> & end_scores,
                              const std::vector<std::pair<double, double>> & anchors, double window, double penalty,
                              int min_duration, std::vector<std::pair<int, int>> & out);

struct t2_align_params {
    int    subsampling_factor = 8;
    double hop_s              = 0.01; // seconds per spectrogram frame
    int    window_frames      = 48;
    double penalty            = 0.05;
    int    min_duration       = 6;
};

// Time `words` on one audio chunk (transformers' _align_row + _time_words):
//   ctc_logits: [n_enc][n_ctc] raw logits of the word timestamp head
//   bnd_logits: [n_mel][2] raw logits of the word boundary head (nullptr: CTC times only)
// On failure `error` is set and the words are reported as unaligned.
void t2_align_chunk(const t2_align_params & p, const std::vector<t2_align_word> & words, const float * ctc_logits,
                    int n_enc, int n_ctc, int32_t blank, const float * bnd_logits, int n_mel,
                    std::vector<t2_timed_word> & timed, std::vector<std::string> & unaligned, std::string & error);

// Alignment of one text over the chunks of long audio (forced alignment). The scores of
// the CTC head are kept only for the classes of the text and the blank.
struct t2_align_classes {
    std::vector<int32_t> ids; // sorted class ids (the labels of the text and the blank)
    int32_t              blank_index = -1;

    void    init(const std::vector<t2_align_word> & words, int32_t blank);
    int32_t index(int32_t id) const; // position of `id` in `ids`
};

struct t2_align_chunk_data {
    int                n_frames = 0; // frames of the CTC head on this chunk
    int                n_mel    = 0; // valid spectrogram frames
    std::vector<float> scores;       // [n_frames][classes] logits centered over the retained classes
    std::vector<float> bnd_logits;   // [n_mel][2] (empty: CTC times only)
};

// Select and center one chunk's CTC logits [n_enc][n_ctc]. Columns are either
// the full vocabulary or the requested classes in classes.ids order.
void t2_align_collect(const t2_align_classes & classes, const float * ctc_logits, int n_enc, int n_ctc, int n_mel,
                      int subsampling_factor, const float * bnd_logits, t2_align_chunk_data & out);

// transformers' _align_text_across_chunks (one chunk: _align_row)
void t2_align_text(const t2_align_params & p, const std::vector<t2_align_word> & words, const t2_align_classes & classes,
                   const std::vector<t2_align_chunk_data> & chunks, std::vector<t2_timed_word> & timed,
                   std::vector<std::string> & unaligned, std::string & error);
