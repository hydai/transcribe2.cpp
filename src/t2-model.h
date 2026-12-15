// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
//
// The model definition follows Hugging Face transformers' cohere_asr_v2 implementation
// (src/transformers/models/cohere_asr_v2/modeling_cohere_asr_v2.py), modified for this project.
//   Copyright 2026 Cohere and the HuggingFace Inc. team. All rights reserved.
//   Licensed under the Apache License, Version 2.0.
//
// model definition, GGUF loading and ggml compute graphs
#pragma once

#include "t2-mel.h"
#include "t2-tokenizer.h"
#include "transcribe2.h"

#include "ggml-backend.h"
#include "ggml.h"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

struct t2_hparams {
    // encoder (FastConformer variant)
    int   n_enc_state   = 1280;
    int   n_enc_layer   = 48;
    int   n_enc_head    = 8;
    int   enc_head_dim  = 160;
    int   n_enc_ff      = 3840;
    int   conv_kernel   = 9;
    int   sub_factor    = 8;
    int   sub_channels  = 256;
    int   sub_kernel    = 3;
    int   sub_stride    = 2;
    int   n_mels        = 128;
    float enc_eps       = 2.44140625e-10f;
    float enc_rope_base = 10000.0f;
    float ffn_scale     = 0.5f;

    // decoder
    int   n_dec_state   = 1024;
    int   n_dec_layer   = 8;
    int   n_dec_head    = 8;
    int   n_dec_head_kv = 4;
    int   dec_head_dim  = 128;
    int   n_dec_ff      = 3072;
    int   n_dec_ctx     = 4096; // max positions
    int   max_length    = 512;  // generation length incl. the prompt
    int   n_vocab       = 16384;
    float dec_eps       = 2.44140625e-10f;
    float dec_rope_base = 10000.0f;

    // alignment heads
    int              ts_layer      = 8;  // encoder block read by the word timestamp (CTC) head
    int              bnd_layer     = 24; // encoder block read by the word boundary head
    int              n_ctc_vocab   = 14965;
    int              n_align_state = 256;
    int              align_kernel  = 5;
    std::vector<int> dilations     = { 1, 2, 4, 8 };
    float            gn_eps        = 1e-5f;
    int              window_frames = 48;
    float            penalty       = 0.05f;
    int              min_dur_frames = 6;

    // audio
    t2_mel_config mel;
    float         max_clip_s        = 35.0f;
    float         overlap_s         = 5.0f;
    int           min_energy_window = 1600;
};

struct t2_enc_ffn {
    ggml_tensor * norm      = nullptr;
    ggml_tensor * gate_up_w = nullptr, * gate_up_b = nullptr; // [D, 2F]: gate rows then up rows
    ggml_tensor * down_w    = nullptr, * down_b    = nullptr;
};

struct t2_enc_layer {
    t2_enc_ffn ffn1, ffn2;

    ggml_tensor * attn_norm = nullptr;
    ggml_tensor * qkv_w = nullptr;                    // [D, 3D]
    ggml_tensor * o_w = nullptr, * o_b = nullptr;
    ggml_tensor * q_norm = nullptr, * k_norm = nullptr;
    ggml_tensor * qk_norm = nullptr;                  // [hd, 2H]: q_norm per q head, then k_norm (derived)

    ggml_tensor * conv_norm = nullptr;
    ggml_tensor * pw1_w = nullptr, * pw1_b = nullptr;
    ggml_tensor * dw_w  = nullptr, * dw_b  = nullptr; // BatchNorm folded in
    ggml_tensor * pw2_w = nullptr, * pw2_b = nullptr;
};

struct t2_dec_layer {
    ggml_tensor * attn_norm  = nullptr;
    ggml_tensor * qkv_w      = nullptr; // [D, hd*(H + 2*Hkv)]
    ggml_tensor * o_w        = nullptr;
    ggml_tensor * q_norm     = nullptr, * k_norm = nullptr;
    ggml_tensor * qk_norm    = nullptr; // [hd, H + Hkv]: q_norm per q head, then k_norm (derived)

    ggml_tensor * cross_norm = nullptr;
    ggml_tensor * cq_w       = nullptr;
    ggml_tensor * ckv_w      = nullptr; // [D, 2*hd*H]: K rows then V rows
    ggml_tensor * co_w       = nullptr;
    ggml_tensor * cq_norm    = nullptr, * ck_norm = nullptr;

    ggml_tensor * ffn_norm   = nullptr;
    ggml_tensor * gate_up_w  = nullptr, * down_w = nullptr;
};

struct t2_align_block {
    ggml_tensor * norm_w = nullptr, * norm_b = nullptr;
    ggml_tensor * conv_w = nullptr, * conv_b = nullptr; // [in, out, K] tap-major
    ggml_tensor * pw_w   = nullptr, * pw_b   = nullptr;
};

struct t2_model {
    t2_hparams  hp;
    std::string name;
    int         ftype = 0;

    // subsampling
    ggml_tensor * sub_conv0_w = nullptr, * sub_conv0_b = nullptr;
    ggml_tensor * sub_dw_w[2]  = {}, * sub_dw_b[2] = {};
    ggml_tensor * sub_pw_w[2]  = {}, * sub_pw_b[2] = {};
    ggml_tensor * sub_out_w = nullptr, * sub_out_b = nullptr;

    std::vector<t2_enc_layer> enc;
    ggml_tensor * enc_out_norm = nullptr;
    ggml_tensor * proj_w       = nullptr;

    ggml_tensor * tok_embd     = nullptr;
    std::vector<t2_dec_layer> dec;
    ggml_tensor * dec_out_norm = nullptr;

    // alignment heads
    ggml_tensor * ctc_w = nullptr, * ctc_b = nullptr;
    ggml_tensor * aenc_w = nullptr, * aenc_b = nullptr;
    ggml_tensor * subframe = nullptr;
    ggml_tensor * amel_w = nullptr, * amel_b = nullptr; // [in, out, K] tap-major
    std::vector<t2_align_block> ablk;
    ggml_tensor * aout_w = nullptr, * aout_b = nullptr;

    // feature extractor constants
    std::vector<float> mel_filters; // [n_mels][n_fft/2+1]
    std::vector<float> window;      // [win_length]

    std::vector<std::string> languages;

    // storage
    ggml_context *        ctx_w = nullptr;
    ggml_backend_buffer_t buf_w = nullptr;
    std::shared_ptr<void> mapped_weights; // keep the GGUF mapping alive until buf_w is released
    std::map<std::string, ggml_tensor *> tensors;

    // weights derived at load time, not part of the GGUF file
    ggml_context *        ctx_aux = nullptr;
    ggml_backend_buffer_t buf_aux = nullptr;
};

// backends, scheduler and the persistent decoder caches
struct t2_runtime {
    ggml_backend_t              backend_gpu = nullptr;
    ggml_backend_t              backend_cpu = nullptr;
    std::vector<ggml_backend_t> backends;
    ggml_backend_sched_t        sched       = nullptr;
    // Metal decoder chains alternate between sched and sched_alt, each with its own event,
    // so that one chain can compute while the CPU reads the other.
    ggml_backend_sched_t        sched_alt   = nullptr;
    ggml_backend_event_t        dec_events[2] = { nullptr, nullptr };
    int                         n_threads   = 4;
    bool                        flash_attn  = true;  // requested
    bool                        fa_dec      = false; // flash attention used in the decoder
    bool                        fa_enc      = false; // ... and in the encoder

    // cross-attention K/V of the audio chunks being decoded, and the self-attention KV cache, one slot
    // per sequence of the decoder batch:
    //   K:              [hd*H, n_ctx, n_seq_max]
    //   V (fa):         [hd*H, n_ctx, n_seq_max]
    //   V (no fa):      [n_ctx, hd*H, n_seq_max] (transposed)
    ggml_type                   kv_type = GGML_TYPE_F16;
    ggml_context *              ctx_kv = nullptr;
    ggml_backend_buffer_t       buf_kv = nullptr;
    std::vector<ggml_tensor *>  cross_k, cross_v;
    std::vector<ggml_tensor *>  self_k, self_v;
    ggml_tensor *               dec_ids     = nullptr; // [n_seq] first token IDs of a Metal decoder chain
    int                         n_audio_ctx = 0;  // capacity in encoder frames
    int                         n_text_ctx  = 0;  // capacity in decoder positions
    int                         kv_align    = 1;  // physical cache rows per attention tile
    int                         n_seq_max   = 1;  // configured decoder batch limit
    std::vector<int>            n_enc;            // encoder frames in each allocated KV slot

    std::vector<uint8_t> graph_meta;
    std::vector<uint8_t> graph_meta_alt; // decoder chains on sched_alt

    // timings (us)
    int64_t t_encode_us = 0, t_decode_us = 0, t_align_us = 0;
    int     n_encode    = 0, n_decode    = 0, n_align    = 0;
};

// 1. create the backends (GPU if requested and available, plus CPU)
bool t2_backend_init(t2_runtime & rt, const t2_context_params & params);
// buffer type for the weights (the GPU's when one is used)
ggml_backend_buffer_type_t t2_weights_buft(const t2_runtime & rt);
// 2. read the GGUF file: hyperparameters, vocabularies and weights (into `buft`)
bool t2_model_load(const std::string & path, t2_model & model, t2_vocab & vocab, ggml_backend_buffer_type_t buft);
void t2_model_free(t2_model & model);
// 3. allocate the decoder caches (for `n_seq_max` parallel sequences) and the scheduler
bool t2_runtime_alloc(t2_runtime & rt, const t2_model & model, int n_seq_max);
void t2_runtime_free(t2_runtime & rt);

// Call between transcriptions, before encoding any slots. Growth discards all previous KV rows.
bool t2_prepare_kv(t2_runtime & rt, const t2_model & model, int n_seq);

// Outputs of the encoder pass needed by the alignment heads (only filled when requested).
struct t2_encoder_out {
    int                n_enc  = 0;     // encoder frames
    int                n_mel  = 0;     // mel frames
    int                n_ctc  = 0;     // columns returned (full vocabulary or requested ids)
    std::vector<float> ctc_logits;     // [n_enc][n_ctc]
    std::vector<float> ctc_hidden;     // [n_enc][encoder width] when CTC is deferred until after decoding
    std::vector<float> bnd_logits;     // [n_mel][2]
};

enum t2_align_outputs {
    T2_ALIGN_OUT_NONE     = 0,
    T2_ALIGN_OUT_CTC      = 1,
    T2_ALIGN_OUT_BOUNDARY = 2, // implies CTC
};

// Grow the streaming encoder's Metal scratch space in blocks of mel frames.
bool t2_reserve_stream_encoder(t2_runtime & rt, const t2_model & model, int n_frames, int align_outputs, int & capacity);

// Run the encoder on [n_frames][n_mels] features: fills the cross-attention K/V of the decoder slots
// [slot, slot + n_slots) (unless slot < 0) and, optionally, the alignment head logits.
// Metal may call prepare_next on this thread after copying mel and submitting the graph.
// It may reuse the input storage, but must not touch the scheduler.
// For forced alignment, sorted unique ctc_ids allow a reduced projection on mapped Metal models.
// With defer_ctc, call t2_project_ctc after decoding to finish any deferred projection.
bool t2_encode(t2_runtime & rt, const t2_model & model, const float * mel, int n_frames, int align_outputs,
               int slot, int n_slots, t2_encoder_out & out, const std::function<void()> & prepare_next = {},
               const std::vector<int32_t> * ctc_ids = nullptr, bool defer_ctc = false);

bool t2_project_ctc(t2_runtime & rt, const t2_model & model, t2_encoder_out & out, const std::vector<int32_t> & ids);

// encoder frames of n_mel spectrogram frames
int t2_encoder_frames(const t2_model & model, int n_mel);

// Shorter chunks are encoded alone: Metal uses matrix-vector and vector attention
// kernels for them, which would not match their frames in a padded batch.
constexpr int t2_enc_batch_min_frames = 32;
// The compute buffer grows with every chunk of a batch, by about 6 MiB for 35 s
// with Nano. Larger decoder batches are encoded in several graphs.
constexpr int t2_enc_batch_max_chunks = 8;

struct t2_encoder_chunk {
    const float * mel      = nullptr; // [n_frames][n_mels]
    int           n_frames = 0;
    int           slot     = 0;       // first decoder slot of the chunk
};

// Whether t2_encode_batch can run several chunks through one encoder graph.
// It requires Metal flash attention and, with alignment outputs, a deferred CTC projection.
bool t2_can_batch_encode(const t2_runtime & rt, const t2_model & model, int align_outputs);

// Encode the chunks in one graph, padded to the longest chunk. Each fills the cross-attention K/V of
// slots [slot, slot + n_slots) and outs[i] like t2_encode with defer_ctc. Every chunk needs at
// least t2_enc_batch_min_frames encoder frames.
bool t2_encode_batch(t2_runtime & rt, const t2_model & model, const std::vector<t2_encoder_chunk> & chunks,
                     int align_outputs, int n_slots, const std::vector<t2_encoder_out *> & outs);

struct t2_decoder_step {
    ggml_tensor * ids        = nullptr; // [n_tokens * n_seq]
    ggml_tensor * pos        = nullptr; // [n_tokens * n_seq]
    ggml_tensor * mask       = nullptr; // causal and padding mask [n_kv, n_tokens]
    ggml_tensor * cross_mask = nullptr; // mask past each chunk's end [T, n_tokens, 1, n_seq]
    ggml_tensor * logits     = nullptr; // [n_vocab, n_seq]
    int           n_cross    = 0;       // encoder frames attended, including padding
};

// Shared Metal KV reordering leaves the decoder graph and scheduler intact.
inline bool t2_shared_kv_reorder(const t2_runtime & rt, const t2_model & model) {
    return rt.kv_align > 1 && model.mapped_weights;
}

// Consecutive decoder positions in one graph. Each step after the first embeds
// the argmax of the previous logits.
struct t2_decoder_chain {
    static constexpr int max_steps = 5;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{ nullptr, ggml_free };
    ggml_cgraph *        gf       = nullptr;
    t2_decoder_step      steps[max_steps];
    int                  n_steps  = 0;
    int                  n_seq    = 0;
    int                  n_past   = 0;       // position of steps[0]
    ggml_tensor *        last_ids = nullptr; // argmax of the last logits, the first IDs of the next chain
    bool                 pending  = false;   // submitted and not yet waited for
};

// The schedulers and graph metadata are shared. Only reuse this graph for consecutive
// single-token calls in one decode loop with no other graph in between. While the CPU
// checks one Metal chain, the other one can compute the next positions from the
// predicted IDs. Destruction waits for a chain that is still running.
struct t2_decoder_graph {
    static constexpr int max_steps = t2_decoder_chain::max_steps;
    t2_decoder_chain     chains[2];
    int                  cur       = 0;         // chain with the next result
    int                  next_step = 0;
    std::vector<int32_t> predicted;             // IDs used to compute the next result
    int                  next_pos  = -1;        // position of the next result, or -1
    int                  lookahead = max_steps; // steps per chain
    bool                 queued    = false;     // chains[cur ^ 1] continues chains[cur]
    ggml_backend_t       backend   = nullptr;

    const t2_decoder_chain & chain() const { return chains[cur]; }

    t2_decoder_graph() = default;
    t2_decoder_graph(const t2_decoder_graph &) = delete;
    t2_decoder_graph & operator=(const t2_decoder_graph &) = delete;
    ~t2_decoder_graph();
};

// Run the decoder on `n_seq` sequences (slots 0 .. n_seq-1) of `n_tokens` tokens each ([n_seq][n_tokens]),
// at positions [n_past, n_past + n_tokens); returns the logits of the last token of each sequence
// ([n_seq][n_vocab]). steps_left counts the remaining calls, including this one. Metal
// can compute up to step->lookahead positions per chain and queue the next chain, but
// each call still supplies its actual tokens. A mismatch discards all remaining results
// and rewrites the current KV row.
bool t2_decode(t2_runtime & rt, const t2_model & model, const int32_t * tokens, int n_tokens, int n_past, int n_seq,
               std::vector<float> & logits, t2_decoder_graph * step = nullptr, int steps_left = 1);

// Beam search: slot i of the self-attention caches takes the first n_past positions of slot src[i]
// (i < n_seq).
bool t2_kv_reorder(t2_runtime & rt, const t2_model & model, const int32_t * src, int n_seq, int n_past);
