// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
//
// The model definition follows Hugging Face transformers' cohere_asr_v2 implementation
// (src/transformers/models/cohere_asr_v2/modeling_cohere_asr_v2.py), re-implemented with ggml
// and modified for this project.
//   Copyright 2026 Cohere and the HuggingFace Inc. team. All rights reserved.
//   Licensed under the Apache License, Version 2.0.

#include "t2-model.h"

#include "t2-common.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#include <dispatch/dispatch.h>
#include <exception>
#include <sys/mman.h>
#include <sys/stat.h>
#endif
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <utility>

#define T2_ARCH "cohere_asr_v2"
#define T2_FORMAT_VERSION 2

static constexpr int T2_MAX_NODES = 16384;

// ===========================================================================
// backends
// ===========================================================================

static bool uses_metal(const t2_runtime & rt) {
#ifdef GGML_USE_METAL
    return rt.backend_gpu && ggml_backend_is_metal(rt.backend_gpu);
#else
    return false;
#endif
}

bool t2_backend_init(t2_runtime & rt, const t2_context_params & params) {
    t2_install_ggml_log();
    ggml_backend_load_all(); // no-op unless backends are built as dynamic libraries

    rt.n_threads  = params.n_threads > 0 ? params.n_threads : t2_default_n_threads();
    rt.flash_attn = params.flash_attn;

    if (params.use_gpu) {
        int idx = 0;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const auto type = ggml_backend_dev_type(dev);
            if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
                continue;
            }
            if (idx++ != params.gpu_device) {
                continue;
            }
            rt.backend_gpu = ggml_backend_dev_init(dev, nullptr);
            if (!rt.backend_gpu) {
                T2_LOG_WARN("%s: failed to initialize GPU device %s, falling back to CPU\n", __func__,
                            ggml_backend_dev_name(dev));
            } else {
                T2_LOG_INFO("%s: using %s (%s)\n", __func__, ggml_backend_dev_name(dev),
                            ggml_backend_dev_description(dev));
            }
            break;
        }
    }
    if (rt.backend_gpu) {
        rt.backends.push_back(rt.backend_gpu);
    } else {
        // accelerators (BLAS, AMX, ...) that work alongside the CPU backend
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t b = ggml_backend_dev_init(dev, nullptr);
                if (b) {
                    T2_LOG_INFO("%s: using accelerator %s\n", __func__, ggml_backend_dev_name(dev));
                    rt.backends.push_back(b);
                }
            }
        }
    }
    rt.backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!rt.backend_cpu) {
        T2_LOG_ERROR("%s: failed to initialize the CPU backend\n", __func__);
        return false;
    }
    rt.backends.push_back(rt.backend_cpu);

    // thread count for every backend that has one (CPU, BLAS, ...)
    for (ggml_backend_t b : rt.backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(b);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg) {
            auto fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
            if (fn) {
                fn(b, rt.n_threads);
            }
        }
    }
    if (!rt.backend_gpu) {
        T2_LOG_INFO("%s: using CPU backend with %d threads\n", __func__, rt.n_threads);
    }
    return true;
}

ggml_backend_buffer_type_t t2_weights_buft(const t2_runtime & rt) {
    if (rt.backend_gpu) {
        return ggml_backend_get_default_buffer_type(rt.backend_gpu);
    }
    return ggml_backend_cpu_buffer_type();
}

// ===========================================================================
// GGUF loading
// ===========================================================================

namespace {

struct gguf_reader {
    gguf_context * ctx;

    int64_t key(const std::string & k, bool required) const {
        const int64_t id = gguf_find_key(ctx, k.c_str());
        if (id < 0 && required) {
            throw std::runtime_error("missing key " + k);
        }
        return id;
    }
    void u32(const std::string & k, int & dst, bool required = true) const {
        const int64_t id = key(k, required);
        if (id >= 0) {
            dst = (int) gguf_get_val_u32(ctx, id);
        }
    }
    void f32(const std::string & k, float & dst, bool required = true) const {
        const int64_t id = key(k, required);
        if (id >= 0) {
            dst = gguf_get_val_f32(ctx, id);
        }
    }
    std::string str(const std::string & k, bool required = true) const {
        const int64_t id = key(k, required);
        return id >= 0 ? std::string(gguf_get_val_str(ctx, id)) : std::string();
    }
    std::vector<std::string> arr_str(const std::string & k) const {
        const int64_t id = key(k, true);
        std::vector<std::string> v(gguf_get_arr_n(ctx, id));
        for (size_t i = 0; i < v.size(); ++i) {
            v[i] = gguf_get_arr_str(ctx, id, i);
        }
        return v;
    }
    std::vector<int32_t> arr_i32(const std::string & k) const {
        const int64_t id = key(k, true);
        const size_t  n  = gguf_get_arr_n(ctx, id);
        const auto    t  = gguf_get_arr_type(ctx, id);
        std::vector<int32_t> v(n);
        const void * data = gguf_get_arr_data(ctx, id);
        for (size_t i = 0; i < n; ++i) {
            switch (t) {
                case GGUF_TYPE_INT32:  v[i] = ((const int32_t *) data)[i]; break;
                case GGUF_TYPE_UINT32: v[i] = (int32_t) ((const uint32_t *) data)[i]; break;
                case GGUF_TYPE_UINT8:  v[i] = ((const uint8_t *) data)[i]; break;
                case GGUF_TYPE_INT8:   v[i] = ((const int8_t *) data)[i]; break;
                default: throw std::runtime_error("unexpected array type for " + k);
            }
        }
        return v;
    }
    std::vector<uint8_t> arr_u8(const std::string & k) const {
        const int64_t id = key(k, true);
        if (gguf_get_arr_type(ctx, id) != GGUF_TYPE_UINT8) {
            throw std::runtime_error("expected an uint8 array for " + k);
        }
        const size_t n = gguf_get_arr_n(ctx, id);
        const uint8_t * data = (const uint8_t *) gguf_get_arr_data(ctx, id);
        return std::vector<uint8_t>(data, data + n);
    }
};

} // namespace

static void load_bpe(const gguf_reader & r, const std::string & prefix_tokens, const std::string & prefix_types,
                     const std::string & prefix_merges, t2_bpe & bpe) {
    bpe.tokens = r.arr_str(prefix_tokens);
    bpe.types  = r.arr_i32(prefix_types);
    if (bpe.types.size() != bpe.tokens.size()) {
        throw std::runtime_error("token types / tokens size mismatch");
    }
    const auto merges = r.arr_str(prefix_merges);
    bpe.merge_rank.reserve(merges.size());
    for (size_t i = 0; i < merges.size(); ++i) {
        bpe.merge_rank.emplace(merges[i], (int32_t) i);
    }
    bpe.build();
}

#if defined(GGML_USE_METAL) && defined(__aarch64__)
// Read the metadata and weights from one mapping of the same open file.
// Keep it local until every tensor can be bound to the Metal buffer.
static size_t map_metal_file(FILE * file, ggml_backend_buffer_type_t buft, std::shared_ptr<void> & mapping) {
    auto * dev = ggml_backend_buft_get_device(buft);
    if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU ||
        ggml_backend_dev_backend_reg(dev) != ggml_backend_metal_reg() ||
        std::getenv("GGML_METAL_SHARED_BUFFERS_DISABLE")) {
        return 0;
    }
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(dev, &props);
    struct stat st{};
    if (!props.caps.mmap_support || !props.caps.buffer_from_host_ptr ||
        fstat(fileno(file), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        return 0;
    }
    const size_t size = (size_t) st.st_size;
    if (size > ggml_backend_buft_get_max_size(buft)) {
        return 0;
    }
    void * base = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fileno(file), 0);
    if (base == MAP_FAILED) {
        return 0;
    }
    mapping.reset(base, [size](void * ptr) { munmap(ptr, size); });
    return size;
}

static ggml_backend_buffer_t bind_metal_weights(void * base, size_t size, gguf_context * gguf,
                                                ggml_backend_buffer_type_t buft) {
    const size_t data = gguf_get_data_offset(gguf);
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    if (data >= size) {
        return nullptr;
    }
    size_t largest = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(gguf); ++i) {
        const size_t off = gguf_get_tensor_offset(gguf, i);
        const size_t len = gguf_get_tensor_size(gguf, i);
        if (off > size - data || len > size - data - off || (data + off) % alignment != 0) {
            return nullptr;
        }
        largest = std::max(largest, len);
    }
    return ggml_backend_dev_buffer_from_host_ptr(ggml_backend_buft_get_device(buft), base, size, largest);
}
#endif

// q and k are adjacent in the fused qkv output. Repeat their per-head norm
// weights into one [hd, n_q + n_k] tensor, so that a single RMSNorm and RoPE
// cover both. Each row is still normalized and rotated on its own.
static bool concat_qk_norm(ggml_context * ctx, ggml_tensor * q_norm, ggml_tensor * k_norm, int n_q, int n_k,
                           ggml_tensor *& out, std::vector<std::pair<ggml_tensor *, std::vector<float>>> & data) {
    const int64_t hd = q_norm->ne[0];
    if (q_norm->type != GGML_TYPE_F32 || k_norm->type != GGML_TYPE_F32 || !ggml_is_contiguous(q_norm) ||
        !ggml_is_contiguous(k_norm) || ggml_nelements(q_norm) != hd || ggml_nelements(k_norm) != hd) {
        return false;
    }
    std::vector<float> q(hd), k(hd), w;
    ggml_backend_tensor_get(q_norm, q.data(), 0, ggml_nbytes(q_norm));
    ggml_backend_tensor_get(k_norm, k.data(), 0, ggml_nbytes(k_norm));
    w.reserve((size_t) hd * (n_q + n_k));
    for (int h = 0; h < n_q + n_k; ++h) {
        const auto & src = h < n_q ? q : k;
        w.insert(w.end(), src.begin(), src.end());
    }
    out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hd, n_q + n_k);
    data.emplace_back(out, std::move(w));
    return true;
}

static void build_qk_norms(t2_model & model, ggml_backend_buffer_type_t buft) {
    const auto & hp = model.hp;
    ggml_init_params ip = { ggml_tensor_overhead() * (size_t) (hp.n_enc_layer + hp.n_dec_layer), nullptr, true };
    model.ctx_aux = ggml_init(ip);
    std::vector<std::pair<ggml_tensor *, std::vector<float>>> data;
    bool ok = model.ctx_aux != nullptr;
    for (auto & L : model.enc) {
        ok = ok && concat_qk_norm(model.ctx_aux, L.q_norm, L.k_norm, hp.n_enc_head, hp.n_enc_head, L.qk_norm, data);
    }
    for (auto & L : model.dec) {
        ok = ok && concat_qk_norm(model.ctx_aux, L.q_norm, L.k_norm, hp.n_dec_head, hp.n_dec_head_kv, L.qk_norm, data);
    }
    if (ok) {
        model.buf_aux = ggml_backend_alloc_ctx_tensors_from_buft(model.ctx_aux, buft);
        ok = model.buf_aux != nullptr;
    }
    if (!ok) {
        // keep the separate per-tensor path
        for (auto & L : model.enc) L.qk_norm = nullptr;
        for (auto & L : model.dec) L.qk_norm = nullptr;
        if (model.ctx_aux) {
            ggml_free(model.ctx_aux);
            model.ctx_aux = nullptr;
        }
        return;
    }
    ggml_backend_buffer_set_usage(model.buf_aux, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (auto & d : data) {
        ggml_backend_tensor_set(d.first, d.second.data(), 0, ggml_nbytes(d.first));
    }
}

bool t2_model_load(const std::string & path, t2_model & model, t2_vocab & vocab, ggml_backend_buffer_type_t buft) {
    const int64_t t_start = t2_time_us();

    ggml_context *   ctx_meta = nullptr;
    gguf_init_params gp       = { /*.no_alloc =*/true, /*.ctx =*/&ctx_meta };
    // Parse and load through the same open file, even if its path is replaced.
    std::unique_ptr<FILE, decltype(&fclose)> file(ggml_fopen(path.c_str(), "rb"), fclose);
    FILE * f = file.get();
    gguf_context * gctx = nullptr;
#if defined(GGML_USE_METAL) && defined(__aarch64__)
    std::shared_ptr<void> mapping;
    const size_t mapped_size = f ? map_metal_file(f, buft, mapping) : 0;
    if (mapping) {
        gctx = gguf_init_from_buffer(mapping.get(), mapped_size, gp);
    } else
#endif
    if (f) {
        gctx = gguf_init_from_file_ptr(f, gp);
    }
    if (!gctx) {
        T2_LOG_ERROR("%s: failed to open %s as a GGUF file\n", __func__, path.c_str());
        return false;
    }

    auto & hp = model.hp;
    try {
        gguf_reader r{ gctx };
        const std::string arch = r.str("general.architecture");
        if (arch != T2_ARCH) {
            throw std::runtime_error("unsupported architecture " + arch + " (expected " T2_ARCH ")");
        }
        int format = 0;
        r.u32(T2_ARCH ".t2.format_version", format, false);
        if (format != T2_FORMAT_VERSION) {
            throw std::runtime_error(t2_format("model file format version %d, expected %d: re-run "
                                               "scripts/convert-hf-to-gguf.py", format, T2_FORMAT_VERSION));
        }
        model.name = r.str("general.name", false);
        model.ftype = 0;
        r.u32("general.file_type", model.ftype, false);

        const std::string a = T2_ARCH ".";
        r.u32(a + "encoder.embedding_length", hp.n_enc_state);
        r.u32(a + "encoder.block_count", hp.n_enc_layer);
        r.u32(a + "encoder.attention.head_count", hp.n_enc_head);
        r.u32(a + "encoder.attention.head_dim", hp.enc_head_dim);
        r.u32(a + "encoder.feed_forward_length", hp.n_enc_ff);
        r.u32(a + "encoder.conv_kernel_size", hp.conv_kernel);
        r.u32(a + "encoder.subsampling_factor", hp.sub_factor);
        r.u32(a + "encoder.subsampling_channels", hp.sub_channels);
        r.u32(a + "encoder.subsampling_kernel_size", hp.sub_kernel);
        r.u32(a + "encoder.subsampling_stride", hp.sub_stride);
        r.u32(a + "encoder.num_mel_bins", hp.n_mels);
        r.f32(a + "encoder.rms_norm_eps", hp.enc_eps);
        r.f32(a + "encoder.rope_theta", hp.enc_rope_base);
        r.f32(a + "encoder.ffn_residual_scale", hp.ffn_scale, false);

        r.u32(a + "decoder.embedding_length", hp.n_dec_state);
        r.u32(a + "decoder.block_count", hp.n_dec_layer);
        r.u32(a + "decoder.attention.head_count", hp.n_dec_head);
        r.u32(a + "decoder.attention.head_count_kv", hp.n_dec_head_kv);
        r.u32(a + "decoder.attention.head_dim", hp.dec_head_dim);
        r.u32(a + "decoder.feed_forward_length", hp.n_dec_ff);
        r.f32(a + "decoder.rms_norm_eps", hp.dec_eps);
        r.f32(a + "decoder.rope_theta", hp.dec_rope_base);
        r.u32(a + "decoder.context_length", hp.n_dec_ctx);
        r.u32(a + "decoder.max_length", hp.max_length, false);
        r.u32(a + "vocab_size", hp.n_vocab);

        r.u32(a + "align.word_timestamp_layer", hp.ts_layer);
        r.u32(a + "align.word_boundary_layer", hp.bnd_layer);
        r.u32(a + "align.vocab_size", hp.n_ctc_vocab);
        r.u32(a + "align.hidden_size", hp.n_align_state);
        r.u32(a + "align.kernel_size", hp.align_kernel);
        hp.dilations = r.arr_i32(a + "align.dilations");
        r.f32(a + "align.group_norm_eps", hp.gn_eps, false);
        r.u32(a + "align.window_frames", hp.window_frames, false);
        r.f32(a + "align.penalty", hp.penalty, false);
        r.u32(a + "align.min_duration_frames", hp.min_dur_frames, false);

        auto & mel = hp.mel;
        r.u32(a + "audio.sample_rate", mel.sample_rate);
        r.u32(a + "audio.n_fft", mel.n_fft);
        r.u32(a + "audio.win_length", mel.win_length);
        r.u32(a + "audio.hop_length", mel.hop_length);
        r.f32(a + "audio.preemphasis", mel.preemphasis);
        r.f32(a + "audio.dither", mel.dither);
        r.f32(a + "audio.log_zero_guard", mel.log_guard, false);
        r.f32(a + "audio.norm_eps", mel.norm_eps, false);
        r.f32(a + "audio.max_clip_s", hp.max_clip_s);
        r.f32(a + "audio.overlap_chunk_s", hp.overlap_s);
        r.u32(a + "audio.min_energy_window_samples", hp.min_energy_window, false);
        mel.n_mels = hp.n_mels;
        model.languages = r.arr_str(a + "languages");

        auto read_bpe = [&] {
            load_bpe(r, "tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges", vocab.main);
            load_bpe(r, "tokenizer.align.tokens", "tokenizer.align.token_type", "tokenizer.align.merges", vocab.align);
        };
#if defined(GGML_USE_METAL) && defined(__aarch64__)
        if (mapping) {
            // Both jobs only read GGUF metadata. Build the CPU vocabularies
            // while Metal registers the mapping, then join before consuming
            // either result. Never let an exception escape a dispatch callback.
            std::exception_ptr errors[2];
            auto prepare = [&](size_t i) {
                try {
                    if (i == 0) {
                        model.buf_w = bind_metal_weights(mapping.get(), mapped_size, gctx, buft);
                    } else {
                        read_bpe();
                    }
                } catch (...) {
                    errors[i] = std::current_exception();
                }
            };
            dispatch_apply_f(2, DISPATCH_APPLY_AUTO, &prepare, [](void * data, size_t i) {
                (*static_cast<decltype(prepare) *>(data))(i);
            });
            if (model.buf_w) {
                model.mapped_weights = std::move(mapping);
            } else {
                mapping.reset();
            }
            for (auto & error : errors) {
                if (error) std::rethrow_exception(error);
            }
        } else
#endif
        {
            read_bpe();
        }
        int v = 0;
        r.u32("tokenizer.ggml.eos_token_id", v);           vocab.eos_id = v;
        r.u32("tokenizer.ggml.bos_token_id", v);           vocab.bos_id = v;
        r.u32("tokenizer.ggml.padding_token_id", v, false); vocab.pad_id = v;
        r.u32("tokenizer.ggml.unknown_token_id", v, false); vocab.unk_id = v;
        r.u32("tokenizer.ggml.decoder_start_token_id", v); vocab.decoder_start_id = v;
        r.u32("tokenizer.align.blank_id", v);              vocab.blank_id = v;
        vocab.main.unk_id = vocab.unk_id;
        const auto cm = r.arr_u8("tokenizer.ggml.precompiled_charsmap");
        if (!vocab.charsmap.load(cm.data(), cm.size())) {
            throw std::runtime_error("invalid precompiled charsmap");
        }
        if ((int) vocab.main.tokens.size() != hp.n_vocab) {
            throw std::runtime_error("vocabulary size mismatch");
        }
    } catch (const std::exception & e) {
        T2_LOG_ERROR("%s: %s: %s\n", __func__, path.c_str(), e.what());
        gguf_free(gctx);
        ggml_free(ctx_meta);
        return false;
    }

    // ---- tensors ----
    model.ctx_w = ctx_meta;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx_meta); t; t = ggml_get_next_tensor(ctx_meta, t)) {
        model.tensors[ggml_get_name(t)] = t;
    }

    bool ok = true;
    auto get = [&](const std::string & name) -> ggml_tensor * {
        auto it = model.tensors.find(name);
        if (it == model.tensors.end()) {
            T2_LOG_ERROR("%s: tensor %s not found\n", __func__, name.c_str());
            ok = false;
            return nullptr;
        }
        return it->second;
    };

    model.sub_conv0_w = get("enc.sub.conv0.weight");
    model.sub_conv0_b = get("enc.sub.conv0.bias");
    for (int i = 0; i < 2; ++i) {
        model.sub_dw_w[i] = get(t2_format("enc.sub.dw%d.weight", i + 1));
        model.sub_dw_b[i] = get(t2_format("enc.sub.dw%d.bias", i + 1));
        model.sub_pw_w[i] = get(t2_format("enc.sub.pw%d.weight", i + 1));
        model.sub_pw_b[i] = get(t2_format("enc.sub.pw%d.bias", i + 1));
    }
    model.sub_out_w = get("enc.sub.out.weight");
    model.sub_out_b = get("enc.sub.out.bias");

    model.enc.resize(hp.n_enc_layer);
    for (int il = 0; il < hp.n_enc_layer; ++il) {
        auto & L = model.enc[il];
        const std::string p = t2_format("enc.blk.%d.", il);
        for (int f = 0; f < 2; ++f) {
            auto & F = f == 0 ? L.ffn1 : L.ffn2;
            const std::string q = p + (f == 0 ? "ffn1" : "ffn2");
            F.norm      = get(q + "_norm.weight");
            F.gate_up_w = get(q + ".gate_up.weight");
            F.gate_up_b = get(q + ".gate_up.bias");
            F.down_w    = get(q + ".down.weight");
            F.down_b    = get(q + ".down.bias");
        }
        L.attn_norm = get(p + "attn_norm.weight");
        L.qkv_w     = get(p + "attn.qkv.weight");
        L.o_w       = get(p + "attn.o.weight");
        L.o_b       = get(p + "attn.o.bias");
        L.q_norm    = get(p + "attn.q_norm.weight");
        L.k_norm    = get(p + "attn.k_norm.weight");
        L.conv_norm = get(p + "conv_norm.weight");
        L.pw1_w     = get(p + "conv.pw1.weight");
        L.pw1_b     = get(p + "conv.pw1.bias");
        L.dw_w      = get(p + "conv.dw.weight");
        L.dw_b      = get(p + "conv.dw.bias");
        L.pw2_w     = get(p + "conv.pw2.weight");
        L.pw2_b     = get(p + "conv.pw2.bias");
    }
    model.enc_out_norm = get("enc.out_norm.weight");
    model.proj_w       = get("proj.weight");

    model.tok_embd     = get("dec.tok_embd.weight");
    model.dec_out_norm = get("dec.out_norm.weight");
    model.dec.resize(hp.n_dec_layer);
    for (int il = 0; il < hp.n_dec_layer; ++il) {
        auto & L = model.dec[il];
        const std::string p = t2_format("dec.blk.%d.", il);
        L.attn_norm  = get(p + "attn_norm.weight");
        L.qkv_w      = get(p + "attn.qkv.weight");
        L.o_w        = get(p + "attn.o.weight");
        L.q_norm     = get(p + "attn.q_norm.weight");
        L.k_norm     = get(p + "attn.k_norm.weight");
        L.cross_norm = get(p + "cross_norm.weight");
        L.cq_w       = get(p + "cross.q.weight");
        L.ckv_w      = get(p + "cross.kv.weight");
        L.co_w       = get(p + "cross.o.weight");
        L.cq_norm    = get(p + "cross.q_norm.weight");
        L.ck_norm    = get(p + "cross.k_norm.weight");
        L.ffn_norm   = get(p + "ffn_norm.weight");
        L.gate_up_w  = get(p + "ffn.gate_up.weight");
        L.down_w     = get(p + "ffn.down.weight");
    }

    model.ctc_w    = get("align.ctc.weight");
    model.ctc_b    = get("align.ctc.bias");
    model.aenc_w   = get("align.enc_proj.weight");
    model.aenc_b   = get("align.enc_proj.bias");
    model.subframe = get("align.subframe");
    model.amel_w   = get("align.mel_proj.weight");
    model.amel_b   = get("align.mel_proj.bias");
    model.ablk.resize(hp.dilations.size());
    for (size_t j = 0; j < hp.dilations.size(); ++j) {
        auto & B = model.ablk[j];
        const std::string p = t2_format("align.blk.%zu.", j);
        B.norm_w = get(p + "norm.weight");
        B.norm_b = get(p + "norm.bias");
        B.conv_w = get(p + "conv.weight");
        B.conv_b = get(p + "conv.bias");
        B.pw_w   = get(p + "pw.weight");
        B.pw_b   = get(p + "pw.bias");
    }
    model.aout_w = get("align.out.weight");
    model.aout_b = get("align.out.bias");

    ggml_tensor * t_mel = get("audio.mel_filters");
    ggml_tensor * t_win = get("audio.window");
    if (!ok) {
        gguf_free(gctx);
        return false;
    }

    // ---- allocate and read the weights ----
    if (!model.buf_w) {
        model.buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_meta, buft);
    }
    if (!model.buf_w) {
        T2_LOG_ERROR("%s: failed to allocate the weights buffer\n", __func__);
        gguf_free(gctx);
        return false;
    }
    ggml_backend_buffer_set_usage(model.buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const bool host = ggml_backend_buffer_is_host(model.buf_w);

    const size_t data_offset = gguf_get_data_offset(gctx);
    std::vector<uint8_t> staging;
    size_t total = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(gctx); ++i) {
        const char *  name = gguf_get_tensor_name(gctx, i);
        ggml_tensor * t    = ggml_get_tensor(ctx_meta, name);
        const size_t  nb   = ggml_nbytes(t);
        const size_t  off  = data_offset + gguf_get_tensor_offset(gctx, i);
        total += nb;
        if (model.mapped_weights) {
            auto * addr = static_cast<uint8_t *>(model.mapped_weights.get()) + off;
            if (ggml_backend_tensor_alloc(model.buf_w, t, addr) != GGML_STATUS_SUCCESS) {
                T2_LOG_ERROR("%s: failed to bind tensor %s\n", __func__, name);
                gguf_free(gctx);
                return false;
            }
            continue;
        }
#if defined(_WIN32)
        const int seek = _fseeki64(f, (long long) off, SEEK_SET);
#else
        const int seek = fseeko(f, (off_t) off, SEEK_SET);
#endif
        void * dst = nullptr;
        if (host) {
            dst = t->data;
        } else {
            staging.resize(nb);
            dst = staging.data();
        }
        if (seek != 0 || fread(dst, 1, nb, f) != nb) {
            T2_LOG_ERROR("%s: failed to read tensor %s\n", __func__, name);
            gguf_free(gctx);
            return false;
        }
        if (!host) {
            ggml_backend_tensor_set(t, dst, 0, nb);
        }
    }

    build_qk_norms(model, buft);

    // feature-extractor constants are used on the CPU
    if (t_mel->type != GGML_TYPE_F32 || t_win->type != GGML_TYPE_F32 || t_mel->ne[0] != hp.mel.n_fft / 2 + 1 ||
        t_mel->ne[1] != hp.n_mels || t_win->ne[0] != hp.mel.win_length) {
        T2_LOG_ERROR("%s: unexpected mel filterbank / window shape\n", __func__);
        gguf_free(gctx);
        return false;
    }
    model.mel_filters.resize(ggml_nelements(t_mel));
    model.window.resize(ggml_nelements(t_win));
    ggml_backend_tensor_get(t_mel, model.mel_filters.data(), 0, ggml_nbytes(t_mel));
    ggml_backend_tensor_get(t_win, model.window.data(), 0, ggml_nbytes(t_win));

    gguf_free(gctx);

    T2_LOG_INFO("%s: %s: encoder %d x %d, decoder %d x %d, vocab %d, %.2f MB of weights (%s), loaded in %.2f s\n",
                __func__, model.name.c_str(), hp.n_enc_layer, hp.n_enc_state, hp.n_dec_layer, hp.n_dec_state,
                hp.n_vocab, total / 1e6, ggml_backend_buffer_name(model.buf_w), (t2_time_us() - t_start) / 1e6);
    return true;
}

void t2_model_free(t2_model & model) {
    if (model.buf_aux) {
        ggml_backend_buffer_free(model.buf_aux);
        model.buf_aux = nullptr;
    }
    if (model.ctx_aux) {
        ggml_free(model.ctx_aux);
        model.ctx_aux = nullptr;
    }
    if (model.buf_w) {
        ggml_backend_buffer_free(model.buf_w);
        model.buf_w = nullptr;
    }
    model.mapped_weights.reset();
    if (model.ctx_w) {
        ggml_free(model.ctx_w);
        model.ctx_w = nullptr;
    }
    model.tensors.clear();
}

// ===========================================================================
// runtime state
// ===========================================================================

// whether the primary backend runs flash attention with these shapes / types
static bool supports_flash_attn(const t2_runtime & rt, int head_dim, int n_head, int n_head_kv, ggml_type kv_type,
                                bool mask) {
    ggml_backend_t b = rt.backend_gpu ? rt.backend_gpu : rt.backend_cpu;
    ggml_init_params ip = { ggml_tensor_overhead() * 8, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, 4, n_head, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, kv_type, head_dim, 64, n_head_kv, 1);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, kv_type, head_dim, 64, n_head_kv, 1);
    ggml_tensor * m = mask ? ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 4, 1, 1) : nullptr;
    ggml_tensor * fa = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f, 0.0f, 0.0f);
    const bool ok = ggml_backend_supports_op(b, fa);
    ggml_free(ctx);
    return ok;
}

bool t2_runtime_alloc(t2_runtime & rt, const t2_model & model, int n_seq_max) {
    const auto & hp = model.hp;

    // encoder frames of the longest chunk (max_clip_s of audio)
    const int n_mel_max = (int) std::ceil(hp.max_clip_s * hp.mel.sample_rate / hp.mel.hop_length) + 1;
    int n_enc_max = n_mel_max;
    for (int f = hp.sub_factor; f > 1; f /= hp.sub_stride) {
        n_enc_max = (n_enc_max - 1) / hp.sub_stride + 1;
    }
    rt.n_audio_ctx = n_enc_max;
    rt.n_text_ctx  = std::min(hp.max_length, hp.n_dec_ctx);
    rt.n_seq_max   = std::max(1, n_seq_max);

    rt.kv_type = GGML_TYPE_F16;
    rt.fa_dec  = rt.flash_attn &&
                supports_flash_attn(rt, hp.dec_head_dim, hp.n_dec_head, hp.n_dec_head_kv, rt.kv_type, true) &&
                supports_flash_attn(rt, hp.dec_head_dim, hp.n_dec_head, hp.n_dec_head, rt.kv_type, true);
    rt.fa_enc  = rt.flash_attn && supports_flash_attn(rt, hp.enc_head_dim, hp.n_enc_head, hp.n_enc_head, GGML_TYPE_F32, false);
    if (!rt.fa_dec) {
        rt.kv_type = GGML_TYPE_F32;
    }

    // Metal's vector flash attention pads partial 32-row KV tiles on each
    // invocation. Give it whole tiles and mask the unused rows instead.
    if (rt.fa_dec && uses_metal(rt)) {
        rt.kv_align = 32;
    }

    // Registering and clearing a full Metal buffer is costly when an input
    // only uses a fraction of the batch. Wait for the actual chunk count.
    if ((!uses_metal(rt) || rt.n_seq_max == 1) && !t2_prepare_kv(rt, model, rt.n_seq_max)) {
        return false;
    }
    rt.sched = ggml_backend_sched_new(rt.backends.data(), nullptr, (int) rt.backends.size(), T2_MAX_NODES, false, true);
    if (!rt.sched) {
        T2_LOG_ERROR("%s: failed to create the backend scheduler\n", __func__);
        return false;
    }
    rt.graph_meta.resize(ggml_tensor_overhead() * T2_MAX_NODES + ggml_graph_overhead_custom(T2_MAX_NODES, false));

    // Indexed Metal decoding can queue the next chain on a second scheduler.
    if (rt.kv_align > 1) {
        ggml_backend_dev_t dev = ggml_backend_get_device(rt.backend_gpu);
        for (auto & e : rt.dec_events) {
            e = ggml_backend_event_new(dev);
        }
        if (rt.dec_events[0] && rt.dec_events[1]) {
            rt.sched_alt = ggml_backend_sched_new(rt.backends.data(), nullptr, (int) rt.backends.size(), T2_MAX_NODES,
                                                  false, true);
        }
        if (rt.sched_alt) {
            rt.graph_meta_alt.resize(rt.graph_meta.size());
        } else {
            for (auto & e : rt.dec_events) {
                if (e) {
                    ggml_backend_event_free(e);
                    e = nullptr;
                }
            }
        }
    }
    return true;
}

static void free_kv(t2_runtime & rt) {
    if (rt.buf_kv) {
        ggml_backend_buffer_free(rt.buf_kv);
        rt.buf_kv = nullptr;
    }
    if (rt.ctx_kv) {
        ggml_free(rt.ctx_kv);
        rt.ctx_kv = nullptr;
    }
    rt.cross_k.clear();
    rt.cross_v.clear();
    rt.self_k.clear();
    rt.self_v.clear();
    rt.dec_ids = nullptr;
    rt.n_enc.clear();
}

bool t2_prepare_kv(t2_runtime & rt, const t2_model & model, int n_seq) {
    if (n_seq < 0 || n_seq > rt.n_seq_max) {
        return false;
    }
    if (n_seq <= (int) rt.n_enc.size()) {
        return true;
    }
    if (rt.buf_kv) {
        // No graph from the previous request can be reused after growth.
        ggml_backend_sched_reset(rt.sched);
        if (rt.sched_alt) {
            ggml_backend_sched_reset(rt.sched_alt);
        }
        free_kv(rt);
    }
    const auto & hp = model.hp;
    const int audio_rows = GGML_PAD(rt.n_audio_ctx, rt.kv_align);
    const int text_rows  = GGML_PAD(rt.n_text_ctx, rt.kv_align);

    const int n_layer = hp.n_dec_layer;
    ggml_init_params ip = { ggml_tensor_overhead() * (size_t) (4 * n_layer + 4), nullptr, true };
    rt.ctx_kv = ggml_init(ip);

    const int n_cross = hp.dec_head_dim * hp.n_dec_head;
    const int n_self  = hp.dec_head_dim * hp.n_dec_head_kv;
    const int S       = n_seq;
    for (int il = 0; il < n_layer; ++il) {
        rt.cross_k.push_back(ggml_new_tensor_3d(rt.ctx_kv, rt.kv_type, n_cross, audio_rows, S));
        rt.self_k.push_back(ggml_new_tensor_3d(rt.ctx_kv, rt.kv_type, n_self, text_rows, S));
        if (rt.fa_dec) {
            rt.cross_v.push_back(ggml_new_tensor_3d(rt.ctx_kv, rt.kv_type, n_cross, audio_rows, S));
            rt.self_v.push_back(ggml_new_tensor_3d(rt.ctx_kv, rt.kv_type, n_self, text_rows, S));
        } else {
            rt.cross_v.push_back(ggml_new_tensor_3d(rt.ctx_kv, rt.kv_type, rt.n_audio_ctx, n_cross, S));
            rt.self_v.push_back(ggml_new_tensor_3d(rt.ctx_kv, rt.kv_type, rt.n_text_ctx, n_self, S));
        }
        ggml_format_name(rt.cross_k.back(), "cross_k_%d", il);
        ggml_format_name(rt.cross_v.back(), "cross_v_%d", il);
        ggml_format_name(rt.self_k.back(), "self_k_%d", il);
        ggml_format_name(rt.self_v.back(), "self_v_%d", il);
    }
    rt.dec_ids = ggml_new_tensor_1d(rt.ctx_kv, GGML_TYPE_I32, S);
    ggml_set_name(rt.dec_ids, "dec_ids_next");
    ggml_backend_buffer_type_t buft =
        rt.backend_gpu ? ggml_backend_get_default_buffer_type(rt.backend_gpu) : ggml_backend_cpu_buffer_type();
    rt.buf_kv = ggml_backend_alloc_ctx_tensors_from_buft(rt.ctx_kv, buft);
    if (!rt.buf_kv) {
        T2_LOG_ERROR("%s: failed to allocate the decoder caches\n", __func__);
        free_kv(rt);
        return false;
    }
    ggml_backend_buffer_clear(rt.buf_kv, 0);
    rt.n_enc.assign(n_seq, 0);

    T2_LOG_INFO("%s: caches: %d sequences x (%d encoder frames, %d decoder positions), %s, %.2f MB; flash "
                "attention: decoder %s, encoder %s\n",
                __func__, n_seq, rt.n_audio_ctx, rt.n_text_ctx, ggml_type_name(rt.kv_type),
                ggml_backend_buffer_get_size(rt.buf_kv) / 1e6, rt.fa_dec ? "on" : "off", rt.fa_enc ? "on" : "off");
    return true;
}

void t2_runtime_free(t2_runtime & rt) {
    if (rt.sched) {
        ggml_backend_sched_free(rt.sched);
        rt.sched = nullptr;
    }
    if (rt.sched_alt) {
        ggml_backend_sched_free(rt.sched_alt);
        rt.sched_alt = nullptr;
    }
    for (auto & e : rt.dec_events) {
        if (e) {
            ggml_backend_event_free(e);
            e = nullptr;
        }
    }
    free_kv(rt);
    for (ggml_backend_t b : rt.backends) {
        ggml_backend_free(b);
    }
    rt.backends.clear();
    rt.backend_gpu = nullptr;
    rt.backend_cpu = nullptr;
}

// ===========================================================================
// graph helpers
// ===========================================================================

static ggml_tensor * rms_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, float eps) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w);
}

static ggml_tensor * linear(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    x = ggml_mul_mat(ctx, w, x);
    if (b) {
        x = ggml_add(ctx, x, b);
    }
    return x;
}

// SwiGLU feed-forward with fused gate/up weights
static ggml_tensor * swiglu_ffn(ggml_context * ctx, ggml_tensor * x, ggml_tensor * gate_up_w, ggml_tensor * gate_up_b,
                                ggml_tensor * down_w, ggml_tensor * down_b) {
    ggml_tensor * gu = linear(ctx, x, gate_up_w, gate_up_b); // [2F, n]
    return linear(ctx, ggml_swiglu(ctx, gu), down_w, down_b);
}

// multi-head attention.
//   q: [hd, n_q, H, B]
//   flash: k, v: [hd, n_kv, H_kv, B]                 (mask F16 [n_kv, n_q, 1, 1|B] or null)
//   else:  k: [hd, n_kv, H_kv, B], v: [n_kv, hd, H_kv, B] (transposed)
// returns [hd*H, n_q*B]
static ggml_tensor * attention(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                               ggml_tensor * mask, float scale, bool flash) {
    const int64_t hd = q->ne[0];
    const int64_t nq = q->ne[1];
    const int64_t H  = q->ne[2];
    const int64_t B  = q->ne[3];
    if (flash) {
        ggml_tensor * o = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.0f, 0.0f); // [hd, H, n_q, B]
        return ggml_reshape_2d(ctx, o, hd * H, nq * B);
    }
    ggml_tensor * kq = ggml_mul_mat(ctx, k, q); // [n_kv, n_q, H, B]
    kq = ggml_soft_max_ext(ctx, kq, mask, scale, 0.0f);
    ggml_tensor * kqv = ggml_mul_mat(ctx, v, kq);                    // [hd, n_q, H, B]
    kqv = ggml_cont(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3));        // [hd, H, n_q, B]
    return ggml_reshape_2d(ctx, kqv, hd * H, nq * B);
}

// ===========================================================================
// encoder
// ===========================================================================

// One audio chunk of an encoder graph. Several chunks share the conformer
// layers in a [D, T * B] layout, each padded to the longest one (T frames).
struct enc_chunk {
    int           n_mel = 0;       // mel frames
    int           slot  = -1;      // first decoder slot, or -1
    int           n_enc = 0;       // encoder frames
    ggml_tensor * mel   = nullptr; // input [n_mels, n_mel]
    ggml_tensor * bnd   = nullptr; // output [2, n_mel]
};

struct enc_graph {
    ggml_cgraph *          gf         = nullptr;
    std::vector<enc_chunk> chunks;
    ggml_tensor *          mel        = nullptr; // input of the first chunk [n_mels, T_mel]
    ggml_tensor *          pos        = nullptr; // input [T * B]
    ggml_tensor *          kq_mask    = nullptr; // input [T, T, 1, B] when the chunk lengths differ
    ggml_tensor *          frame_mask = nullptr; // input [1, T * B] when the chunk lengths differ
    ggml_tensor *          ctc_w      = nullptr; // optional inputs for the requested CTC rows
    ggml_tensor *          ctc_b      = nullptr;
    ggml_tensor *          ctc_hidden = nullptr; // encoder output saved for post-decode projection [D, T * B]
    ggml_tensor *          ctc        = nullptr; // output [n_ctc, T_enc]
    ggml_tensor *          bnd        = nullptr; // output of the first chunk [2, T_mel]
    std::vector<std::pair<std::string, ggml_tensor *>> dumps;
    int n_enc = 0; // encoder frames per chunk in the layout (T)
};

static ggml_tensor * subsample(ggml_context * ctx, const t2_model & model, ggml_tensor * mel, int & n_frames_out) {
    const auto & hp = model.hp;
    const int    C  = hp.sub_channels;
    const int    K  = hp.sub_kernel;
    const int    S  = hp.sub_stride;
    const int    P  = (K - 1) / 2;

    // conv0 (1 -> C channels) via im2col: [K*K, W1, T1] then a matmul giving channel-major output
    ggml_tensor * x  = ggml_reshape_4d(ctx, mel, mel->ne[0], mel->ne[1], 1, 1);
    ggml_tensor * im = ggml_im2col(ctx, model.sub_conv0_w, x, S, S, P, P, 1, 1, true, GGML_TYPE_F32);
    int64_t W = im->ne[1];
    int64_t T = im->ne[2];
    ggml_tensor * h = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, model.sub_conv0_w, K * K, C),
                                   ggml_reshape_2d(ctx, im, im->ne[0], W * T)); // [C, W*T]
    h = ggml_silu(ctx, ggml_add(ctx, h, model.sub_conv0_b));

    for (int i = 0; i < 2; ++i) {
        // depthwise conv on a channels-contiguous (CWHN) view
        ggml_tensor * h3 = ggml_reshape_3d(ctx, h, C, W, T);
        ggml_tensor * hv = ggml_permute(ctx, h3, 2, 0, 1, 3); // ne [W, T, C], channels contiguous
        // kernel stored [C, KW, KH] (channels fastest) -> view ne [KW, KH, 1, C]
        ggml_tensor * kw = model.sub_dw_w[i];
        kw = ggml_permute(ctx, ggml_reshape_4d(ctx, kw, kw->ne[0], 1, kw->ne[1], kw->ne[2]), 3, 2, 0, 1);
        ggml_tensor * d  = ggml_conv_2d_dw_direct(ctx, kw, hv, S, S, P, P, 1, 1);
        W = d->ne[0];
        T = d->ne[1];
        d = ggml_permute(ctx, d, 1, 2, 0, 3);                 // ne [C, W, T], contiguous
        d = ggml_reshape_2d(ctx, ggml_cont(ctx, d), C, W * T);
        d = ggml_add(ctx, d, model.sub_dw_b[i]);
        // pointwise conv
        h = ggml_silu(ctx, linear(ctx, d, model.sub_pw_w[i], model.sub_pw_b[i]));
    }
    // (C, F, T) -> per frame: c * F + f, as torch's transpose(1, 2).reshape(B, T, C * F)
    h = ggml_reshape_3d(ctx, h, C, W, T);
    h = ggml_cont(ctx, ggml_permute(ctx, h, 1, 0, 2, 3)); // ne [F, C, T]
    h = ggml_reshape_2d(ctx, h, W * C, T);
    n_frames_out = (int) T;
    return linear(ctx, h, model.sub_out_w, model.sub_out_b);
}

// Conv1d over time with tap-major weights w: [in, out, K] (dilation d, same padding) on x: [in, T]
static ggml_tensor * conv1d_taps(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, int dilation) {
    const int64_t K   = w->ne[2];
    const int64_t T   = x->ne[1];
    const int     pad = dilation * (int) (K / 2);
    ggml_tensor * xp  = ggml_pad_ext(ctx, x, 0, 0, pad, pad, 0, 0, 0, 0); // [in, T + 2*pad]
    ggml_tensor * y   = nullptr;
    for (int64_t k = 0; k < K; ++k) {
        ggml_tensor * wk = ggml_view_2d(ctx, w, w->ne[0], w->ne[1], w->nb[1], k * w->nb[2]);
        ggml_tensor * xk = ggml_view_2d(ctx, xp, xp->ne[0], T, xp->nb[1], k * dilation * xp->nb[1]);
        ggml_tensor * yk = ggml_mul_mat(ctx, wk, xk);
        y = y ? ggml_add(ctx, y, yk) : yk;
    }
    return b ? ggml_add(ctx, y, b) : y;
}

static void build_ctc(ggml_context * ctx, const t2_model & model, ggml_tensor * h_ts, int n_ctc_rows, enc_graph & g) {
    if (n_ctc_rows > 0) {
        g.ctc_w = ggml_new_tensor_2d(ctx, model.ctc_w->type, model.ctc_w->ne[0], n_ctc_rows);
        g.ctc_b = ggml_new_tensor_1d(ctx, model.ctc_b->type, n_ctc_rows);
        ggml_set_input(g.ctc_w);
        ggml_set_input(g.ctc_b);
        g.ctc = linear(ctx, h_ts, g.ctc_w, g.ctc_b);
    } else {
        g.ctc = linear(ctx, h_ts, model.ctc_w, model.ctc_b);
    }
    ggml_set_name(g.ctc, "ctc_logits");
    ggml_set_output(g.ctc);
    ggml_build_forward_expand(g.gf, g.ctc);
}

// word boundary head of one chunk: encoder block h_bnd [D, n_enc] and the chunk's mel input
static ggml_tensor * build_boundary(ggml_context * ctx, const t2_model & model, ggml_tensor * h_bnd, ggml_tensor * mel,
                                    int n_enc, int n_mel) {
    const auto & hp  = model.hp;
    const int    A   = hp.n_align_state;
    const int    sub = hp.sub_factor;
    // encoder frames -> spectrogram frames: projection + learned sub-frame embedding
    ggml_tensor * p = linear(ctx, h_bnd, model.aenc_w, model.aenc_b);            // [A, T_enc]
    p = ggml_reshape_3d(ctx, p, A, 1, n_enc);
    ggml_tensor * sf = ggml_reshape_3d(ctx, model.subframe, A, sub, 1);
    p = ggml_add(ctx, ggml_repeat_4d(ctx, p, A, sub, n_enc, 1), sf);
    p = ggml_reshape_2d(ctx, p, A, (int64_t) sub * n_enc);                       // [A, 8*T_enc]
    if (p->ne[1] >= n_mel) {
        p = ggml_view_2d(ctx, p, A, n_mel, p->nb[1], 0);
    } else {
        p = ggml_pad_ext(ctx, p, 0, 0, 0, (int) (n_mel - p->ne[1]), 0, 0, 0, 0);
    }
    // + Conv1d(mel)
    ggml_tensor * mp = conv1d_taps(ctx, mel, model.amel_w, model.amel_b, 1);     // [A, T_mel]
    ggml_tensor * h  = ggml_add(ctx, p, mp);

    for (size_t j = 0; j < model.ablk.size(); ++j) {
        const auto & B = model.ablk[j];
        // GroupNorm(1 group): normalize over all channels and frames
        ggml_tensor * n = ggml_reshape_1d(ctx, ggml_cont(ctx, h), ggml_nelements(h));
        n = ggml_norm(ctx, n, hp.gn_eps);
        n = ggml_reshape_2d(ctx, n, A, n_mel);
        n = ggml_add(ctx, ggml_mul(ctx, n, B.norm_w), B.norm_b);
        n = conv1d_taps(ctx, n, B.conv_w, B.conv_b, hp.dilations[j]);
        n = ggml_gelu_erf(ctx, n);
        n = linear(ctx, n, B.pw_w, B.pw_b);
        h = ggml_add(ctx, h, n);
    }
    return linear(ctx, h, model.aout_w, model.aout_b); // [2, T_mel]
}

// Encoder graph for g.chunks (n_mel and slot filled in). A single chunk keeps
// its own shapes. Several chunks are padded to the longest one: padded keys
// are masked out of attention and padded frames are zeroed before the
// depthwise convolution, so the valid frames match separate graphs.
static bool build_encoder(ggml_context * ctx, const t2_runtime & rt, const t2_model & model, int align_outputs,
                          int n_slots, bool dump, int n_ctc_rows, bool defer_ctc, enc_graph & g) {
    const auto & hp = model.hp;
    const int    B  = (int) g.chunks.size();
    g.gf = ggml_new_graph_custom(ctx, T2_MAX_NODES, false);

    std::vector<ggml_tensor *> xs;
    int T = 0;
    for (int b = 0; b < B; ++b) {
        auto & c = g.chunks[b];
        c.mel = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_mels, c.n_mel);
        if (B == 1) {
            ggml_set_name(c.mel, "mel");
        } else {
            ggml_format_name(c.mel, "mel_%d", b);
        }
        ggml_set_input(c.mel);
        xs.push_back(subsample(ctx, model, c.mel, c.n_enc));
        if (c.slot >= 0 && c.n_enc > rt.n_audio_ctx) {
            T2_LOG_ERROR("%s: %d encoder frames exceed the capacity of %d\n", __func__, c.n_enc, rt.n_audio_ctx);
            return false;
        }
        T = std::max(T, c.n_enc);
    }
    g.mel   = g.chunks[0].mel;
    g.n_enc = T;

    bool ragged = false;
    for (int b = 0; b < B; ++b) {
        if (g.chunks[b].n_enc < T) {
            ragged = true;
            xs[b]  = ggml_pad(ctx, xs[b], 0, T - g.chunks[b].n_enc, 0, 0);
        }
    }
    // concatenate the chunks in order along the frames
    while (xs.size() > 1) {
        std::vector<ggml_tensor *> next;
        for (size_t i = 0; i + 1 < xs.size(); i += 2) {
            next.push_back(ggml_concat(ctx, xs[i], xs[i + 1], 1));
        }
        if (xs.size() % 2) {
            next.push_back(xs.back());
        }
        xs.swap(next);
    }
    ggml_tensor * x = xs[0]; // [D, T * B]
    const int     N = T * B;
    if (dump) {
        g.dumps.push_back({ "enc_sub", x });
    }

    g.pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N);
    ggml_set_name(g.pos, "enc_pos");
    ggml_set_input(g.pos);
    if (ragged) {
        g.kq_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, T, T, 1, B);
        ggml_set_name(g.kq_mask, "enc_kq_mask");
        ggml_set_input(g.kq_mask);
        g.frame_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, N);
        ggml_set_name(g.frame_mask, "enc_frame_mask");
        ggml_set_input(g.frame_mask);
    }

    const int   D     = hp.n_enc_state;
    const int   H     = hp.n_enc_head;
    const int   hd    = hp.enc_head_dim;
    const float eps   = hp.enc_eps;
    const float scale = 1.0f / std::sqrt((float) hd);
    const int   Kc    = hp.conv_kernel;
    const size_t es   = sizeof(float);
    const bool strided_pad = uses_metal(rt);

    ggml_tensor * h_ts  = nullptr;
    ggml_tensor * h_bnd = nullptr;

    for (int il = 0; il < hp.n_enc_layer; ++il) {
        const auto & L = model.enc[il];

        // feed-forward 1 (half-step)
        ggml_tensor * h = rms_norm(ctx, x, L.ffn1.norm, eps);
        h = swiglu_ffn(ctx, h, L.ffn1.gate_up_w, L.ffn1.gate_up_b, L.ffn1.down_w, L.ffn1.down_b);
        x = ggml_add(ctx, x, ggml_scale(ctx, h, hp.ffn_scale));

        // self-attention: per-head q/k RMSNorm, then RoPE (NeoX), bidirectional
        h = rms_norm(ctx, x, L.attn_norm, eps);
        ggml_tensor * qkv = ggml_mul_mat(ctx, L.qkv_w, h); // [3D, N]
        ggml_tensor * q = nullptr; // [hd, H, T, B]
        ggml_tensor * k = nullptr;
        ggml_tensor * v = ggml_view_4d(ctx, qkv, hd, H, T, B, hd * es, qkv->nb[1], qkv->nb[1] * T, (size_t) 2 * D * es);
        if (L.qk_norm) {
            // q and k heads together: [hd, 2H, N]
            ggml_tensor * qk = ggml_view_3d(ctx, qkv, hd, 2 * H, N, hd * es, qkv->nb[1], 0);
            qk = rms_norm(ctx, qk, L.qk_norm, eps);
            qk = ggml_rope_ext(ctx, qk, g.pos, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, hp.enc_rope_base, 1.0f, 0.0f,
                               1.0f, 0.0f, 0.0f);
            q = ggml_view_4d(ctx, qk, hd, H, T, B, qk->nb[1], qk->nb[2], qk->nb[2] * T, 0);
            k = ggml_view_4d(ctx, qk, hd, H, T, B, qk->nb[1], qk->nb[2], qk->nb[2] * T, (size_t) H * qk->nb[1]);
        } else {
            q = ggml_view_3d(ctx, qkv, hd, H, N, hd * es, qkv->nb[1], 0);
            k = ggml_view_3d(ctx, qkv, hd, H, N, hd * es, qkv->nb[1], (size_t) D * es);
            q = rms_norm(ctx, q, L.q_norm, eps);
            k = rms_norm(ctx, k, L.k_norm, eps);
            q = ggml_rope_ext(ctx, q, g.pos, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, hp.enc_rope_base, 1.0f, 0.0f, 1.0f,
                              0.0f, 0.0f);
            k = ggml_rope_ext(ctx, k, g.pos, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, hp.enc_rope_base, 1.0f, 0.0f, 1.0f,
                              0.0f, 0.0f);
            q = ggml_reshape_4d(ctx, q, hd, H, T, B);
            k = ggml_reshape_4d(ctx, k, hd, H, T, B);
        }
        ggml_tensor * Q = ggml_permute(ctx, q, 0, 2, 1, 3); // [hd, T, H, B]
        ggml_tensor * K = ggml_permute(ctx, k, 0, 2, 1, 3); // [hd, T, H, B]
        ggml_tensor * V = rt.fa_enc ? ggml_permute(ctx, v, 0, 2, 1, 3)                    // [hd, T, H, B]
                                    : ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));  // [T, hd, H, B]
        ggml_tensor * a = attention(ctx, Q, K, V, g.kq_mask, scale, rt.fa_enc);        // [D, N]
        x = ggml_add(ctx, x, linear(ctx, a, L.o_w, L.o_b));

        // convolution module: pointwise -> GLU -> depthwise (BN folded) -> SiLU -> pointwise
        h = rms_norm(ctx, x, L.conv_norm, eps);
        h = linear(ctx, h, L.pw1_w, L.pw1_b); // [2D, N]
        ggml_tensor * ga = ggml_view_2d(ctx, h, D, N, h->nb[1], 0);
        ggml_tensor * gb = ggml_view_2d(ctx, h, D, N, h->nb[1], (size_t) D * es);
        h = ggml_mul(ctx, ga, ggml_sigmoid(ctx, gb));                             // [D, N]
        if (g.frame_mask) {
            h = ggml_mul(ctx, h, g.frame_mask); // the padding of each chunk is zero, as in a separate graph
        }
        // Metal's pad kernel reads both input strides, so it can consume
        // the transpose directly without materializing another [T, D] tensor.
        ggml_tensor * ht = B == 1 ? ggml_transpose(ctx, h)
                                  : ggml_permute(ctx, ggml_reshape_3d(ctx, h, D, T, B), 1, 0, 2, 3); // [T, D, B]
        if (!strided_pad) {
            ht = ggml_cont(ctx, ht);
        }
        ht = ggml_pad_ext(ctx, ht, Kc / 2, Kc / 2, 0, 0, 0, 0, 0, 0);              // [T + K - 1, D, B]
        h = ggml_ssm_conv(ctx, ggml_reshape_3d(ctx, ht, ht->ne[0], D, B), L.dw_w); // [D, T, B]
        h = ggml_reshape_2d(ctx, h, D, N);
        h = ggml_silu(ctx, ggml_add(ctx, h, L.dw_b));
        x = ggml_add(ctx, x, linear(ctx, h, L.pw2_w, L.pw2_b));

        // feed-forward 2 (half-step)
        h = rms_norm(ctx, x, L.ffn2.norm, eps);
        h = swiglu_ffn(ctx, h, L.ffn2.gate_up_w, L.ffn2.gate_up_b, L.ffn2.down_w, L.ffn2.down_b);
        x = ggml_add(ctx, x, ggml_scale(ctx, h, hp.ffn_scale));

        if (il == hp.ts_layer) {
            h_ts = x;
        }
        if (il == hp.bnd_layer) {
            h_bnd = x;
        }
        if (dump) {
            g.dumps.push_back({ t2_format("enc_blk_%02d", il), x });
        }
    }
    x = rms_norm(ctx, x, model.enc_out_norm, eps);
    if (dump) {
        g.dumps.push_back({ "enc_out", x });
    }
    // frames [b*T, b*T + n_enc) of a [*, N] tensor
    auto frames = [&](ggml_tensor * t, int b) {
        return B == 1 ? t : ggml_view_2d(ctx, t, t->ne[0], g.chunks[b].n_enc, t->nb[1], (size_t) b * T * t->nb[1]);
    };

    // projection to the decoder width, then the cross-attention K/V of every decoder layer into each chunk's slots
    bool any_slot = false;
    for (const auto & c : g.chunks) {
        any_slot = any_slot || c.slot >= 0;
    }
    if (any_slot) {
        ggml_tensor * e = ggml_mul_mat(ctx, model.proj_w, x); // [D_dec, N]
        if (dump) {
            g.dumps.push_back({ "enc_proj", e });
        }
        const int dhd = hp.dec_head_dim;
        const int dH  = hp.n_dec_head;
        const int nc  = dhd * dH;
        for (int il = 0; il < hp.n_dec_layer; ++il) {
            const auto &  L   = model.dec[il];
            ggml_tensor * kv  = ggml_mul_mat(ctx, L.ckv_w, e); // [2*hd*H, N]
            ggml_tensor * k   = ggml_view_3d(ctx, kv, dhd, dH, N, dhd * es, kv->nb[1], 0);
            k = ggml_reshape_2d(ctx, rms_norm(ctx, k, L.ck_norm, hp.dec_eps), nc, N);
            ggml_tensor * v   = ggml_view_2d(ctx, kv, nc, N, kv->nb[1], (size_t) nc * es);

            ggml_tensor * ck = rt.cross_k[il];
            ggml_tensor * cv = rt.cross_v[il];
            for (int b = 0; b < B; ++b) {
                const int slot  = g.chunks[b].slot;
                const int n_enc = g.chunks[b].n_enc;
                if (slot < 0) {
                    continue;
                }
                ggml_tensor * kb = frames(k, b);
                ggml_tensor * vb = frames(v, b);
                // the same K/V into every slot of [slot, slot + n_slots) (the beams of one chunk)
                for (int s = slot; s < slot + n_slots; ++s) {
                    ggml_build_forward_expand(g.gf, ggml_cpy(ctx, kb, ggml_view_2d(ctx, ck, nc, n_enc, ck->nb[1], s * ck->nb[2])));
                    if (rt.fa_dec) {
                        ggml_build_forward_expand(g.gf, ggml_cpy(ctx, vb, ggml_view_2d(ctx, cv, nc, n_enc, cv->nb[1], s * cv->nb[2])));
                    } else {
                        ggml_build_forward_expand(g.gf, ggml_cpy(ctx, ggml_transpose(ctx, vb),
                                                                 ggml_view_2d(ctx, cv, n_enc, nc, cv->nb[1], s * cv->nb[2])));
                    }
                }
            }
        }
    }

    // ---- alignment heads ----
    if (align_outputs != T2_ALIGN_OUT_NONE && h_ts) {
        if (defer_ctc) {
            g.ctc_hidden = h_ts;
            ggml_set_output(g.ctc_hidden);
        } else if (B == 1) {
            build_ctc(ctx, model, h_ts, n_ctc_rows, g);
        } else {
            T2_LOG_ERROR("%s: batched chunks need a deferred CTC projection\n", __func__);
            return false;
        }
    }
    if (align_outputs == T2_ALIGN_OUT_BOUNDARY && h_bnd) {
        for (int b = 0; b < B; ++b) {
            auto & c = g.chunks[b];
            c.bnd = build_boundary(ctx, model, frames(h_bnd, b), c.mel, c.n_enc, c.n_mel);
            if (B == 1) {
                ggml_set_name(c.bnd, "boundary_logits");
            } else {
                ggml_format_name(c.bnd, "boundary_logits_%d", b);
            }
            ggml_set_output(c.bnd);
            ggml_build_forward_expand(g.gf, c.bnd);
        }
        g.bnd = g.chunks[0].bnd;
    }

    for (auto & d : g.dumps) {
        ggml_set_output(d.second);
        ggml_build_forward_expand(g.gf, d.second);
    }
    return true;
}

static bool build_encoder(ggml_context * ctx, const t2_runtime & rt, const t2_model & model, int n_mel,
                          int align_outputs, int slot, int n_slots, bool dump, int n_ctc_rows, bool defer_ctc,
                          enc_graph & g) {
    g.chunks.assign(1, {});
    g.chunks[0].n_mel = n_mel;
    g.chunks[0].slot  = slot;
    return build_encoder(ctx, rt, model, align_outputs, n_slots, dump, n_ctc_rows, defer_ctc, g);
}

bool t2_reserve_stream_encoder(t2_runtime & rt, const t2_model & model, int n_frames, int align_outputs, int & capacity) {
    if (n_frames <= capacity || !uses_metal(rt) || t2_dump_dir()) {
        return true;
    }

    // A growing window can otherwise replace the Metal compute buffer at
    // every update. Only size the scheduler here. Always encode the actual
    // frames, without changing padding, attention or timestamps.
    const auto & hp = model.hp;
    const int limit = (int) std::ceil(hp.max_clip_s * hp.mel.sample_rate / hp.mel.hop_length);
    const int target = std::min(GGML_PAD(n_frames, 256), limit);
    if (target <= n_frames) {
        capacity = n_frames;
        return true;
    }
    const int64_t start = t2_time_us();
    auto reserve = [&](int frames) {
        ggml_backend_sched_reset(rt.sched);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
            ggml_init({ rt.graph_meta.size(), rt.graph_meta.data(), true }), ggml_free);
        enc_graph g;
        return build_encoder(ctx.get(), rt, model, frames, align_outputs, 0, 1, false, 0, false, g) &&
               ggml_backend_sched_reserve(rt.sched, g.gf);
    };
    if (reserve(target)) {
        capacity = target;
    } else {
        // Retry with just the current window if there is no room to grow.
        if (!reserve(n_frames)) {
            return false;
        }
        capacity = n_frames;
    }
    rt.t_encode_us += t2_time_us() - start;
    return true;
}

// Streaming reuses the encoder output across updates. Keep its storage
// as the window grows instead of clearing and allocating all CTC scores.
static void read_tensor(ggml_tensor * t, std::vector<float> & v) {
    if (!t) {
        v.clear();
    } else if (ggml_is_contiguous(t)) {
        v.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    } else {
        v.assign(ggml_nelements(t), 0.0f);
    }
}

static bool alloc_encoder_graph(t2_runtime & rt, const t2_model & model, enc_graph & g,
                                const std::vector<int32_t> * ctc_ids) {
    ggml_backend_sched_reset(rt.sched);
    if (g.ctc_w) {
        ggml_backend_sched_set_tensor_backend(rt.sched, g.ctc_w, rt.backend_gpu);
        ggml_backend_sched_set_tensor_backend(rt.sched, g.ctc_b, rt.backend_gpu);
    }
    if (!ggml_backend_sched_alloc_graph(rt.sched, g.gf)) {
        T2_LOG_ERROR("%s: failed to allocate graph\n", __func__);
        return false;
    }
    if (g.ctc_w) {
        // Preserve the original quantization and the order used by the aligner.
        const auto * weights = static_cast<const uint8_t *>(model.ctc_w->data);
        const auto * bias = static_cast<const float *>(model.ctc_b->data);
        const size_t row = model.ctc_w->nb[1];
        for (int i = 0; i < g.ctc_w->ne[1]; ++i) {
            const int32_t id = (*ctc_ids)[i];
            if (id < 0 || id >= model.ctc_w->ne[1] || id >= ggml_nelements(model.ctc_b)) {
                T2_LOG_ERROR("%s: invalid CTC class %d\n", __func__, id);
                return false;
            }
            ggml_backend_tensor_set(g.ctc_w, weights + id * row, i * row, row);
            ggml_backend_tensor_set(g.ctc_b, bias + id, i * sizeof(float), sizeof(float));
        }
    }
    return true;
}

bool t2_project_ctc(t2_runtime & rt, const t2_model & model, t2_encoder_out & out, const std::vector<int32_t> & ids) {
    if (out.ctc_hidden.empty() || ids.size() <= 1) {
        return true; // already projected, or no labels besides blank
    }
    if (out.ctc_hidden.size() != (size_t) out.n_enc * model.ctc_w->ne[0]) {
        T2_LOG_ERROR("%s: incompatible CTC input dimensions\n", __func__);
        return false;
    }
    // The decoder reuses the encoder graph storage. Build a fresh projection
    // only after its final step, in the same class order as the aligner.
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({ rt.graph_meta.size(), rt.graph_meta.data(), true }), ggml_free);
    enc_graph g;
    g.gf = ggml_new_graph_custom(ctx.get(), 64, false);
    auto * h = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, model.ctc_w->ne[0], out.n_enc);
    ggml_set_input(h);
    build_ctc(ctx.get(), model, h, (int) ids.size(), g);
    if (!alloc_encoder_graph(rt, model, g, &ids)) {
        return false;
    }
    ggml_backend_tensor_set(h, out.ctc_hidden.data(), 0, ggml_nbytes(h));
    if (ggml_backend_sched_graph_compute(rt.sched, g.gf) != GGML_STATUS_SUCCESS) {
        T2_LOG_ERROR("%s: CTC projection failed\n", __func__);
        return false;
    }
    out.n_ctc = (int) ids.size();
    read_tensor(g.ctc, out.ctc_logits);
    return true;
}

// Whether the encoder can keep the CTC input for a reduced projection after decoding.
static bool can_select_ctc(const t2_runtime & rt, const t2_model & model, int align_outputs) {
    return align_outputs != T2_ALIGN_OUT_NONE && !t2_dump_dir() && uses_metal(rt) && model.mapped_weights &&
           model.ctc_w && model.ctc_b && ggml_is_contiguous(model.ctc_w) && ggml_is_contiguous(model.ctc_b) &&
           model.ctc_b->type == GGML_TYPE_F32;
}

int t2_encoder_frames(const t2_model & model, int n_mel) {
    int n = n_mel;
    for (int f = model.hp.sub_factor; f > 1; f /= model.hp.sub_stride) {
        n = (n - 1) / model.hp.sub_stride + 1;
    }
    return n;
}

bool t2_can_batch_encode(const t2_runtime & rt, const t2_model & model, int align_outputs) {
    return uses_metal(rt) && rt.fa_enc && !t2_dump_dir() &&
           (align_outputs == T2_ALIGN_OUT_NONE || can_select_ctc(rt, model, align_outputs));
}

bool t2_encode_batch(t2_runtime & rt, const t2_model & model, const std::vector<t2_encoder_chunk> & chunks,
                     int align_outputs, int n_slots, const std::vector<t2_encoder_out *> & outs) {
    const int64_t t_start = t2_time_us();
    const int     B       = (int) chunks.size();
    n_slots = std::max(1, n_slots);
    if (B < 1 || outs.size() != chunks.size() || !t2_can_batch_encode(rt, model, align_outputs)) {
        T2_LOG_ERROR("%s: unsupported batch\n", __func__);
        return false;
    }
    for (const auto & c : chunks) {
        if (c.slot < 0 || c.slot + n_slots > (int) rt.n_enc.size()) {
            T2_LOG_ERROR("%s: slots %d..%d out of range\n", __func__, c.slot, c.slot + n_slots - 1);
            return false;
        }
        if (t2_encoder_frames(model, c.n_frames) < t2_enc_batch_min_frames) {
            T2_LOG_ERROR("%s: %d mel frames are too short for a batch\n", __func__, c.n_frames);
            return false;
        }
    }

    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({ rt.graph_meta.size(), rt.graph_meta.data(), true }), ggml_free);
    enc_graph g;
    for (const auto & c : chunks) {
        g.chunks.push_back({});
        g.chunks.back().n_mel = c.n_frames;
        g.chunks.back().slot  = c.slot;
    }
    if (!build_encoder(ctx.get(), rt, model, align_outputs, n_slots, false, 0, align_outputs != T2_ALIGN_OUT_NONE, g) ||
        !alloc_encoder_graph(rt, model, g, nullptr)) {
        return false;
    }

    const int T = g.n_enc;
    for (int b = 0; b < B; ++b) {
        ggml_backend_tensor_set(g.chunks[b].mel, chunks[b].mel, 0, ggml_nbytes(g.chunks[b].mel));
    }
    {
        std::vector<int32_t> pos((size_t) T * B);
        for (size_t i = 0; i < pos.size(); ++i) {
            pos[i] = (int32_t) (i % T);
        }
        ggml_backend_tensor_set(g.pos, pos.data(), 0, ggml_nbytes(g.pos));
    }
    if (g.kq_mask) {
        // every query row of a chunk sees the same valid keys, padded queries included
        const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
        std::vector<ggml_fp16_t> mask((size_t) T * T * B);
        std::vector<float>       keep((size_t) T * B);
        for (int b = 0; b < B; ++b) {
            const int n = g.chunks[b].n_enc;
            ggml_fp16_t * row = mask.data() + (size_t) b * T * T;
            for (int t = 0; t < T; ++t) {
                row[t] = t < n ? zero : ninf;
                keep[(size_t) b * T + t] = t < n ? 1.0f : 0.0f;
            }
            for (int q = 1; q < T; ++q) {
                std::copy(row, row + T, row + (size_t) q * T);
            }
        }
        ggml_backend_tensor_set(g.kq_mask, mask.data(), 0, ggml_nbytes(g.kq_mask));
        ggml_backend_tensor_set(g.frame_mask, keep.data(), 0, ggml_nbytes(g.frame_mask));
    }
    if (ggml_backend_sched_graph_compute(rt.sched, g.gf) != GGML_STATUS_SUCCESS) {
        T2_LOG_ERROR("%s: encoder graph compute failed\n", __func__);
        return false;
    }

    for (int b = 0; b < B; ++b) {
        const auto & c   = g.chunks[b];
        auto &       out = *outs[b];
        for (int s = c.slot; s < c.slot + n_slots; ++s) {
            rt.n_enc[s] = c.n_enc;
        }
        out.n_enc = c.n_enc;
        out.n_mel = c.n_mel;
        out.n_ctc = 0;
        out.ctc_logits.clear();
        if (g.ctc_hidden) {
            const size_t row = g.ctc_hidden->nb[1];
            out.ctc_hidden.resize((size_t) c.n_enc * g.ctc_hidden->ne[0]);
            ggml_backend_tensor_get(g.ctc_hidden, out.ctc_hidden.data(), (size_t) b * T * row, (size_t) c.n_enc * row);
        } else {
            out.ctc_hidden.clear();
        }
        read_tensor(c.bnd, out.bnd_logits);
    }
    rt.t_encode_us += t2_time_us() - t_start;
    rt.n_encode++;
    return true;
}

bool t2_encode(t2_runtime & rt, const t2_model & model, const float * mel, int n_frames, int align_outputs, int slot,
               int n_slots, t2_encoder_out & out, const std::function<void()> & prepare_next,
               const std::vector<int32_t> * ctc_ids, bool defer_ctc) {
    const int64_t t_start = t2_time_us();
    const bool    dump    = t2_dump_dir() != nullptr;
    n_slots = std::max(1, n_slots);
    if (slot >= 0 && slot + n_slots > (int) rt.n_enc.size()) {
        T2_LOG_ERROR("%s: slots %d..%d out of range\n", __func__, slot, slot + n_slots - 1);
        return false;
    }

    ggml_init_params ip  = { rt.graph_meta.size(), rt.graph_meta.data(), true };
    ggml_context *   ctx = ggml_init(ip);

    // Only mapped weights can be read directly. Forced alignment can select
    // rows now. Offline transcription can retain the smaller state across decode.
    const bool select_ctc = can_select_ctc(rt, model, align_outputs);
    const int n_ctc_rows = select_ctc && slot < 0 && ctc_ids && ctc_ids->size() < (size_t) model.hp.n_ctc_vocab
                         ? (int) ctc_ids->size() : 0;
    enc_graph g;
    if (!build_encoder(ctx, rt, model, n_frames, align_outputs, slot, n_slots, dump, n_ctc_rows,
                       select_ctc && slot >= 0 && defer_ctc, g) || !alloc_encoder_graph(rt, model, g, ctc_ids)) {
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(g.mel, mel, 0, ggml_nbytes(g.mel));
    {
        std::vector<int32_t> pos(g.n_enc);
        for (int i = 0; i < g.n_enc; ++i) {
            pos[i] = i;
        }
        ggml_backend_tensor_set(g.pos, pos.data(), 0, ggml_nbytes(g.pos));
    }
    const auto status = ggml_backend_sched_graph_compute_async(rt.sched, g.gf);
    // The input tensor owns a copy. Only debug dumps still need the original
    // features. Use Metal's execution window before waiting for the outputs.
    if (status == GGML_STATUS_SUCCESS && prepare_next && !dump && uses_metal(rt)) {
        prepare_next();
    }
    ggml_backend_sched_synchronize(rt.sched);
    if (status != GGML_STATUS_SUCCESS) {
        T2_LOG_ERROR("%s: encoder graph compute failed\n", __func__);
        ggml_free(ctx);
        return false;
    }

    for (int s = slot; slot >= 0 && s < slot + n_slots; ++s) {
        rt.n_enc[s] = g.n_enc;
    }
    out.n_enc = g.n_enc;
    out.n_mel = n_frames;
    out.n_ctc = g.ctc ? (int) g.ctc->ne[0] : 0;
    read_tensor(g.ctc_hidden, out.ctc_hidden);
    read_tensor(g.ctc, out.ctc_logits);
    read_tensor(g.bnd, out.bnd_logits);
    if (dump) {
        t2_dump("mel", mel, { n_frames, model.hp.n_mels });
        for (auto & d : g.dumps) {
            std::vector<float> v;
            read_tensor(d.second, v);
            t2_dump(d.first, v.data(), { d.second->ne[1], d.second->ne[0] });
        }
        if (g.ctc) {
            t2_dump("ctc_logits", out.ctc_logits.data(), { g.ctc->ne[1], g.ctc->ne[0] });
        }
        if (g.bnd) {
            t2_dump("boundary_logits", out.bnd_logits.data(), { g.bnd->ne[1], g.bnd->ne[0] });
        }
    }

    ggml_free(ctx);
    rt.t_encode_us += t2_time_us() - t_start;
    rt.n_encode++;
    return true;
}

// ===========================================================================
// decoder (batched over the slots)
// ===========================================================================

static void build_decoder(ggml_context * ctx, const t2_runtime & rt, const t2_model & model, int n_tokens, int n_past,
                          int n_seq, int n_kv, bool indexed, ggml_cgraph * gf, t2_decoder_step & g,
                          const t2_decoder_step * prev = nullptr, ggml_tensor * ids = nullptr) {
    const auto & hp    = model.hp;
    const int    hd    = hp.dec_head_dim;
    const int    H     = hp.n_dec_head;
    const int    Hkv   = hp.n_dec_head_kv;
    const float  eps   = hp.dec_eps;
    const float  scale = 1.0f / std::sqrt((float) hd);
    const bool   fa    = rt.fa_dec;
    const size_t es    = sizeof(float);
    const int    nt    = n_tokens * n_seq;

    int T = 0;
    bool same = true;
    for (int s = 0; s < n_seq; ++s) {
        T    = std::max(T, rt.n_enc[s]);
        same = same && rt.n_enc[s] == rt.n_enc[0];
    }
    T = GGML_PAD(T, rt.kv_align);
    g.n_cross = T;

    if (prev) {
        // Metal argmax can choose a different tied token, or -1 for an
        // all-invalid row. Bound the provisional index before embedding it.
        ggml_tensor * idx = ggml_cast(ctx, ggml_argmax(ctx, prev->logits), GGML_TYPE_F32);
        g.ids = ggml_cast(ctx, ggml_clamp(ctx, idx, 0, hp.n_vocab - 1), GGML_TYPE_I32);
        ggml_set_output(g.ids);
    } else if (ids) {
        g.ids = ids;
    } else {
        g.ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nt);
        ggml_set_name(g.ids, "dec_ids");
        ggml_set_input(g.ids);
    }
    g.pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nt);
    ggml_set_name(g.pos, "dec_pos");
    ggml_set_input(g.pos);
    // Reuse the RoPE positions as KV write indices. Even the last position
    // of a tile needs the same mask input, filled with zeros on that step.
    ggml_tensor * rows = indexed ? ggml_reshape_2d(ctx, g.pos, n_tokens, n_seq) : nullptr;
    if (indexed || n_tokens > 1 || n_kv > n_past + n_tokens) {
        g.mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n_tokens);
        ggml_set_name(g.mask, "dec_mask");
        ggml_set_input(g.mask);
    }
    if (prev) {
        g.cross_mask = prev->cross_mask;
    } else if (!same || T > rt.n_enc[0]) {
        g.cross_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, T, n_tokens, 1, n_seq);
        ggml_set_name(g.cross_mask, "dec_cross_mask");
        ggml_set_input(g.cross_mask);
    }

    ggml_tensor * x = ggml_get_rows(ctx, model.tok_embd, g.ids); // [D, n_tokens * n_seq]

    for (int il = 0; il < hp.n_dec_layer; ++il) {
        const auto & L = model.dec[il];

        // causal self-attention (GQA) with the KV cache
        {
            ggml_tensor * h   = rms_norm(ctx, x, L.attn_norm, eps);
            ggml_tensor * qkv = ggml_mul_mat(ctx, L.qkv_w, h); // [hd*(H + 2*Hkv), nt]
            ggml_tensor * v = ggml_view_3d(ctx, qkv, hd * Hkv, n_tokens, n_seq, qkv->nb[1], qkv->nb[1] * n_tokens,
                                           (size_t) hd * (H + Hkv) * es);
            ggml_tensor * Q = nullptr; // [hd, H, n_tokens, n_seq]
            ggml_tensor * k = nullptr; // [hd*Hkv, n_tokens, n_seq]
            if (L.qk_norm) {
                // q and k heads together: [hd, H + Hkv, nt]
                ggml_tensor * qk = ggml_view_3d(ctx, qkv, hd, H + Hkv, nt, hd * es, qkv->nb[1], 0);
                qk = rms_norm(ctx, qk, L.qk_norm, eps);
                qk = ggml_rope_ext(ctx, qk, g.pos, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, hp.dec_rope_base, 1.0f, 0.0f,
                                   1.0f, 0.0f, 0.0f);
                Q = ggml_view_4d(ctx, qk, hd, H, n_tokens, n_seq, qk->nb[1], qk->nb[2], qk->nb[2] * n_tokens, 0);
                k = ggml_view_3d(ctx, qk, hd * Hkv, n_tokens, n_seq, qk->nb[2], qk->nb[2] * n_tokens,
                                 (size_t) H * qk->nb[1]);
            } else {
                ggml_tensor * q = ggml_view_3d(ctx, qkv, hd, H, nt, hd * es, qkv->nb[1], 0);
                k = ggml_view_3d(ctx, qkv, hd, Hkv, nt, hd * es, qkv->nb[1], (size_t) hd * H * es);
                q = rms_norm(ctx, q, L.q_norm, eps);
                k = rms_norm(ctx, k, L.k_norm, eps);
                q = ggml_rope_ext(ctx, q, g.pos, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, hp.dec_rope_base, 1.0f, 0.0f,
                                  1.0f, 0.0f, 0.0f);
                k = ggml_rope_ext(ctx, k, g.pos, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, hp.dec_rope_base, 1.0f, 0.0f,
                                  1.0f, 0.0f, 0.0f);
                Q = ggml_reshape_4d(ctx, q, hd, H, n_tokens, n_seq);
                k = ggml_reshape_3d(ctx, k, hd * Hkv, n_tokens, n_seq);
            }

            ggml_tensor * kc = rt.self_k[il];
            ggml_tensor * vc = rt.self_v[il];
            auto write_cache = [&](ggml_tensor * cache, ggml_tensor * src) {
                ggml_tensor * dst = ggml_view_3d(ctx, cache, hd * Hkv, indexed ? n_kv : n_tokens, n_seq,
                                                 cache->nb[1], cache->nb[2], indexed ? 0 : (size_t) n_past * cache->nb[1]);
                ggml_build_forward_expand(gf, indexed ? ggml_set_rows(ctx, dst, src, rows) : ggml_cpy(ctx, src, dst));
            };
            write_cache(kc, k);
            if (fa) {
                write_cache(vc, v);
            } else {
                ggml_tensor * v_dst = ggml_view_3d(ctx, vc, n_tokens, hd * Hkv, n_seq, vc->nb[1], vc->nb[2],
                                                   (size_t) n_past * ggml_element_size(vc));
                ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_permute(ctx, v, 1, 0, 2, 3), v_dst));
            }

            ggml_tensor * K = ggml_view_4d(ctx, kc, hd, n_kv, Hkv, n_seq, kc->nb[1], (size_t) hd * ggml_element_size(kc),
                                           kc->nb[2], 0);
            ggml_tensor * V = fa ? ggml_view_4d(ctx, vc, hd, n_kv, Hkv, n_seq, vc->nb[1],
                                                (size_t) hd * ggml_element_size(vc), vc->nb[2], 0)
                                 : ggml_view_4d(ctx, vc, n_kv, hd, Hkv, n_seq, vc->nb[1], (size_t) hd * vc->nb[1],
                                                vc->nb[2], 0);
            ggml_tensor * a = attention(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3), K, V, g.mask, scale, fa);
            x = ggml_add(ctx, x, ggml_mul_mat(ctx, L.o_w, a));
        }

        // cross-attention over the encoder output (no RoPE)
        {
            ggml_tensor * h = rms_norm(ctx, x, L.cross_norm, eps);
            ggml_tensor * q = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, L.cq_w, h), hd, H, n_tokens, n_seq);
            q = rms_norm(ctx, q, L.cq_norm, eps);
            ggml_tensor * kc = rt.cross_k[il];
            ggml_tensor * vc = rt.cross_v[il];
            ggml_tensor * K  = ggml_view_4d(ctx, kc, hd, T, H, n_seq, kc->nb[1], (size_t) hd * ggml_element_size(kc),
                                            kc->nb[2], 0);
            ggml_tensor * V  = fa ? ggml_view_4d(ctx, vc, hd, T, H, n_seq, vc->nb[1],
                                                 (size_t) hd * ggml_element_size(vc), vc->nb[2], 0)
                                  : ggml_view_4d(ctx, vc, T, hd, H, n_seq, vc->nb[1], (size_t) hd * vc->nb[1],
                                                 vc->nb[2], 0);
            ggml_tensor * Q  = ggml_permute(ctx, q, 0, 2, 1, 3);
            ggml_tensor * a  = attention(ctx, Q, K, V, g.cross_mask, scale, fa);
            x = ggml_add(ctx, x, ggml_mul_mat(ctx, L.co_w, a));
        }

        // SwiGLU MLP
        {
            ggml_tensor * h = rms_norm(ctx, x, L.ffn_norm, eps);
            h = swiglu_ffn(ctx, h, L.gate_up_w, nullptr, L.down_w, nullptr);
            x = ggml_add(ctx, x, h);
        }
    }

    // logits of the last token of every sequence
    if (n_tokens > 1) {
        x = ggml_view_2d(ctx, x, x->ne[0], n_seq, x->nb[1] * n_tokens, (size_t) (n_tokens - 1) * x->nb[1]);
    }
    x = rms_norm(ctx, x, model.dec_out_norm, eps);
    g.logits = ggml_mul_mat(ctx, model.tok_embd, x); // tied output projection, [n_vocab, n_seq]
    ggml_set_name(g.logits, "logits");
    ggml_set_output(g.logits);
    ggml_build_forward_expand(gf, g.logits);
}

static void set_decoder_inputs(const t2_runtime & rt, const t2_decoder_step & g, int n_tokens, int n_past,
                               int n_seq, bool set_cross) {
    {
        std::vector<int32_t> pos((size_t) n_tokens * n_seq);
        for (int s = 0; s < n_seq; ++s) {
            for (int i = 0; i < n_tokens; ++i) {
                pos[(size_t) s * n_tokens + i] = n_past + i;
            }
        }
        ggml_backend_tensor_set(g.pos, pos.data(), 0, ggml_nbytes(g.pos));
    }
    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
    if (g.mask) {
        const int n_kv = (int) g.mask->ne[0];
        std::vector<ggml_fp16_t> mask((size_t) n_kv * n_tokens);
        for (int i = 0; i < n_tokens; ++i) {
            for (int j = 0; j < n_kv; ++j) {
                mask[(size_t) i * n_kv + j] = j <= n_past + i ? zero : ninf;
            }
        }
        ggml_backend_tensor_set(g.mask, mask.data(), 0, ggml_nbytes(g.mask));
    }
    if (g.cross_mask && set_cross) {
        const int T = g.n_cross;
        std::vector<ggml_fp16_t> mask((size_t) T * n_tokens * n_seq);
        for (int s = 0; s < n_seq; ++s) {
            for (int i = 0; i < n_tokens; ++i) {
                for (int t = 0; t < T; ++t) {
                    mask[((size_t) s * n_tokens + i) * T + t] = t < rt.n_enc[s] ? zero : ninf;
                }
            }
        }
        ggml_backend_tensor_set(g.cross_mask, mask.data(), 0, ggml_nbytes(g.cross_mask));
    }
}

t2_decoder_graph::~t2_decoder_graph() {
    if (backend && (chains[0].pending || chains[1].pending)) {
        ggml_backend_synchronize(backend);
    }
}

// Build the graph of `count` steps from n_past, unless the chain already has
// one of the same shape, and set its position and mask inputs. Chain `which`
// uses sched or sched_alt.
static bool prepare_chain(t2_runtime & rt, const t2_model & model, t2_decoder_chain & c, int which, int n_tokens,
                          int n_past, int n_seq, int count, bool indexed) {
    ggml_backend_sched_t sched = which ? rt.sched_alt : rt.sched;
    auto &               meta  = which ? rt.graph_meta_alt : rt.graph_meta;
    // Reuse a multi-step Metal graph across four KV tiles. Size every
    // step for the last write and mask future rows until they are used.
    const int align = count > 1 ? 4 * rt.kv_align : rt.kv_align;
    const int n_kv  = std::min(GGML_PAD(n_past + n_tokens + count - 1, align), GGML_PAD(rt.n_text_ctx, rt.kv_align));
    if (!c.gf || c.n_steps != count || c.n_seq != n_seq || !c.steps[0].mask || c.steps[0].mask->ne[0] != n_kv) {
        ggml_backend_sched_reset(sched);
        c = {};
        c.ctx.reset(ggml_init({ meta.size(), meta.data(), true }));
        ggml_context * ctx = c.ctx.get();
        c.gf      = ggml_new_graph_custom(ctx, T2_MAX_NODES, false);
        c.n_steps = count;
        c.n_seq   = n_seq;
        // Indexed chains start from the runtime IDs, where each chain leaves
        // the argmax of its last step for the next one.
        ggml_tensor * ids = indexed ? ggml_view_1d(ctx, rt.dec_ids, n_seq, 0) : nullptr;
        for (int i = 0; i < count; ++i) {
            build_decoder(ctx, rt, model, n_tokens, n_past + i, n_seq, n_kv, indexed, c.gf, c.steps[i],
                          i ? &c.steps[i - 1] : nullptr, ids);
        }
        if (indexed) {
            ggml_tensor * idx = ggml_cast(ctx, ggml_argmax(ctx, c.steps[count - 1].logits), GGML_TYPE_F32);
            c.last_ids = ggml_cast(ctx, ggml_clamp(ctx, idx, 0, model.hp.n_vocab - 1), GGML_TYPE_I32);
            ggml_set_output(c.last_ids);
            ggml_build_forward_expand(c.gf, ggml_cpy(ctx, c.last_ids, ids));
            // The scheduler would copy CPU inputs only after waiting for every
            // queued graph. Allocate them in the Metal buffer instead.
            for (int i = 0; i < count; ++i) {
                for (ggml_tensor * t : { c.steps[i].pos, c.steps[i].mask, c.steps[i].cross_mask }) {
                    if (t && (t->flags & GGML_TENSOR_FLAG_INPUT)) {
                        ggml_backend_sched_set_tensor_backend(sched, t, rt.backend_gpu);
                    }
                }
            }
        }
        if (!ggml_backend_sched_alloc_graph(sched, c.gf)) {
            T2_LOG_ERROR("%s: failed to allocate the decoder graph\n", __func__);
            c = {};
            return false;
        }
    }
    c.n_past = n_past;
    for (int i = 0; i < count; ++i) {
        set_decoder_inputs(rt, c.steps[i], n_tokens, n_past + i, n_seq, i == 0);
    }
    return true;
}

bool t2_decode(t2_runtime & rt, const t2_model & model, const int32_t * tokens, int n_tokens, int n_past, int n_seq,
               std::vector<float> & logits, t2_decoder_graph * step, int steps_left) {
    const int64_t t_start = t2_time_us();
    if (n_past + n_tokens > rt.n_text_ctx) {
        T2_LOG_ERROR("%s: decoder context full (%d + %d > %d)\n", __func__, n_past, n_tokens, rt.n_text_ctx);
        return false;
    }
    if (n_seq < 1 || n_seq > (int) rt.n_enc.size()) {
        T2_LOG_ERROR("%s: %d sequences, capacity %zu\n", __func__, n_seq, rt.n_enc.size());
        return false;
    }

    const bool indexed   = step && n_tokens == 1 && rt.kv_align > 1;
    const bool multi     = indexed && model.hp.n_vocab <= (1 << 24); // exact argmax indices
    const bool pipelined = multi && rt.sched_alt;
    t2_decoder_graph local;
    auto & g = indexed ? *step : local;
    auto sched_of = [&](int which) { return which ? rt.sched_alt : rt.sched; };
    // Wait for a chain. Use its event only while a later chain is queued.
    auto wait = [&](int which) {
        auto & c = g.chains[which];
        if (!c.pending) {
            return;
        }
        if (g.chains[which ^ 1].pending) {
            ggml_backend_event_synchronize(rt.dec_events[which]);
        } else {
            ggml_backend_synchronize(rt.backend_gpu);
        }
        c.pending = false;
    };
    auto submit = [&](int which) {
        auto & c = g.chains[which];
        if (ggml_backend_sched_graph_compute_async(sched_of(which), c.gf) != GGML_STATUS_SUCCESS) {
            T2_LOG_ERROR("%s: decoder graph compute failed\n", __func__);
            return false;
        }
        ggml_backend_event_record(rt.dec_events[which], rt.backend_gpu);
        c.pending = true;
        g.backend = rt.backend_gpu;
        return true;
    };
    // Queue the chain that follows chains[g.cur], given the calls left after it.
    auto queue_next = [&](int left) {
        const auto & c = g.chains[g.cur];
        const int    p = c.n_past + c.n_steps;
        g.queued = false;
        if (!pipelined || left < 1 || p >= rt.n_text_ctx) {
            return true;
        }
        const int which = g.cur ^ 1;
        const int count = std::min({ g.lookahead, left, rt.n_text_ctx - p });
        if (!prepare_chain(rt, model, g.chains[which], which, 1, p, n_seq, count, true) || !submit(which)) {
            return false;
        }
        g.queued = true;
        return true;
    };

    // Each result depends on the entire preceding chain. On a miss, start
    // over here. Later KV rows stay masked until they are overwritten.
    const bool hit = g.next_pos == n_past && (int) g.predicted.size() == n_seq &&
                     std::equal(g.predicted.begin(), g.predicted.end(), tokens);
    int current = 0;
    if (hit && g.next_step < g.chains[g.cur].n_steps) {
        current = g.next_step;
    } else if (hit) {
        // The queued chain started from the predicted IDs. Queue the one
        // after it before waiting, so that Metal does not run dry.
        g.cur ^= 1;
        if (!queue_next(steps_left - g.chains[g.cur].n_steps)) {
            return false;
        }
        wait(g.cur);
    } else {
        if (g.chains[0].pending || g.chains[1].pending) {
            ggml_backend_synchronize(rt.backend_gpu);
            g.chains[0].pending = g.chains[1].pending = false;
        }
        g.queued = false;
        const int count = multi && steps_left > 1 ? std::min({ g.lookahead, steps_left, rt.n_text_ctx - n_past }) : 1;
        auto &    c     = g.chains[g.cur];
        if (!prepare_chain(rt, model, c, g.cur, n_tokens, n_past, n_seq, count, indexed)) {
            return false;
        }
        if (indexed) {
            ggml_backend_tensor_set(rt.dec_ids, tokens, 0, sizeof(int32_t) * n_seq);
        } else {
            ggml_backend_tensor_set(c.steps[0].ids, tokens, 0, ggml_nbytes(c.steps[0].ids));
        }
        if (pipelined && steps_left > count && n_past + count < rt.n_text_ctx) {
            if (!submit(g.cur) || !queue_next(steps_left - count)) {
                return false;
            }
            wait(g.cur);
        } else if (ggml_backend_sched_graph_compute(sched_of(g.cur), c.gf) != GGML_STATUS_SUCCESS) {
            T2_LOG_ERROR("%s: decoder graph compute failed\n", __func__);
            return false;
        }
    }

    const auto & c = g.chains[g.cur];
    g.next_step = current + 1;
    g.next_pos  = -1;
    const ggml_tensor * next = g.next_step < c.n_steps ? c.steps[g.next_step].ids : g.queued ? c.last_ids : nullptr;
    if (next) {
        g.predicted.resize(n_seq);
        ggml_backend_tensor_get(next, g.predicted.data(), 0, sizeof(int32_t) * n_seq);
        g.next_pos = n_past + 1;
    }
    logits.resize((size_t) model.hp.n_vocab * n_seq);
    ggml_backend_tensor_get(c.steps[current].logits, logits.data(), 0, logits.size() * sizeof(float));

    rt.t_decode_us += t2_time_us() - t_start;
    rt.n_decode++;
    return true;
}

// ===========================================================================
// beam search: reorder the self-attention caches between slots
// ===========================================================================

bool t2_kv_reorder(t2_runtime & rt, const t2_model & model, const int32_t * src, int n_seq, int n_past) {
    bool identity = true;
    for (int s = 0; s < n_seq; ++s) {
        identity = identity && src[s] == s;
    }
    if (identity || n_past <= 0) {
        return true;
    }
    const int64_t t_start = t2_time_us();
    if (t2_shared_kv_reorder(rt, model)) {
        // Metal flash attention stores both K and V prefixes contiguously.
        // The previous decode is synchronous. Shared Metal buffers implement
        // get/set as memcpy, so no additional graph or GPU wait is needed.
        const size_t bytes = rt.self_k[0]->nb[1] * n_past;
        std::vector<uint8_t> scratch(bytes * n_seq);
        for (int il = 0; il < model.hp.n_dec_layer; ++il) {
            for (auto * c : { rt.self_k[il], rt.self_v[il] }) {
                // Read every moving slot before writing any of them. Parents
                // can be repeated, swapped, or part of a longer cycle.
                for (int s = 0; s < n_seq; ++s) {
                    if (src[s] != s) {
                        ggml_backend_tensor_get(c, scratch.data() + s * bytes, src[s] * c->nb[2], bytes);
                    }
                }
                for (int s = 0; s < n_seq; ++s) {
                    if (src[s] != s) {
                        ggml_backend_tensor_set(c, scratch.data() + s * bytes, s * c->nb[2], bytes);
                    }
                }
            }
        }
        rt.t_decode_us += t2_time_us() - t_start;
        return true;
    }

    ggml_init_params ip  = { rt.graph_meta.size(), rt.graph_meta.data(), true };
    ggml_context *   ctx = ggml_init(ip);
    ggml_cgraph *    gf  = ggml_new_graph_custom(ctx, T2_MAX_NODES, false);

    ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seq);
    ggml_set_name(idx, "kv_reorder_idx");
    ggml_set_input(idx);

    for (int il = 0; il < model.hp.n_dec_layer; ++il) {
        for (int kv = 0; kv < 2; ++kv) {
            ggml_tensor * c = kv == 0 ? rt.self_k[il] : rt.self_v[il];
            // one row per slot: the first n_past positions (K and the flash-attention V layout keep them
            // contiguous), or the whole slot for the transposed V
            const bool    prefix = kv == 0 || rt.fa_dec;
            const int64_t row    = prefix ? c->ne[0] * n_past : c->ne[0] * c->ne[1];
            ggml_tensor * rows   = ggml_view_2d(ctx, c, row, c->ne[2], c->nb[2], 0);
            ggml_tensor * picked = ggml_get_rows(ctx, rows, idx); // [row, n_seq]
            ggml_build_forward_expand(gf, ggml_cpy(ctx, picked, ggml_view_2d(ctx, c, row, n_seq, c->nb[2], 0)));
        }
    }

    ggml_backend_sched_reset(rt.sched);
    if (!ggml_backend_sched_alloc_graph(rt.sched, gf)) {
        T2_LOG_ERROR("%s: failed to allocate the graph\n", __func__);
        ggml_free(ctx);
        return false;
    }
    ggml_backend_tensor_set(idx, src, 0, sizeof(int32_t) * n_seq);
    const bool ok = ggml_backend_sched_graph_compute(rt.sched, gf) == GGML_STATUS_SUCCESS;
    ggml_free(ctx);
    rt.t_decode_us += t2_time_us() - t_start;
    return ok;
}
