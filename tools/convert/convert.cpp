// SPDX-License-Identifier: Apache-2.0 AND ISC
// Copyright 2026 The transcribe2.cpp Authors
//
// The mel filterbank (slaney scale and normalization) is derived from transformers' audio_utils.py
// (mel_filter_bank, hertz_to_mel, mel_to_hertz), itself adapted from librosa; modified for this project.
//   Copyright 2023 The HuggingFace Inc. team and the librosa & torchaudio authors.
//   Licensed under the Apache License, Version 2.0.
//   librosa: Copyright (c) 2013--2026, librosa development team. Licensed under the ISC License;
//   see THIRD_PARTY_NOTICES.md for the full text.
//
// transcribe2-convert: Hugging Face checkpoint (safetensors + configs + tokenizers) -> GGUF, without Python.
//
//   transcribe2-convert models/cohere-transcribe-2.0-nano models/cohere-transcribe-2.0-nano-f16.gguf [f16]
//
// Produces the same file layout as scripts/convert-hf-to-gguf.py (GGUF format version 2).
#define _USE_MATH_DEFINES
#include "json.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

static const char * ARCH           = "cohere_asr_v2";
static const int    FORMAT_VERSION = 2;

static std::string read_file(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        throw std::runtime_error("cannot open " + path);
    }
    std::string s;
    char buf[1 << 16];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) {
        s.append(buf, n);
    }
    fclose(f);
    return s;
}

static bool file_exists(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (f) {
        fclose(f);
    }
    return f != nullptr;
}

static int seek64(FILE * f, uint64_t off) {
#if defined(_WIN32)
    return _fseeki64(f, (long long) off, SEEK_SET);
#else
    return fseeko(f, (off_t) off, SEEK_SET);
#endif
}

// ---------------------------------------------------------------------------
// safetensors
// ---------------------------------------------------------------------------

struct st_tensor {
    std::string          dtype;
    std::vector<int64_t> shape;
    uint64_t             begin = 0, end = 0;
};

struct safetensors {
    std::string                      path;
    uint64_t                         data_offset = 0;
    std::map<std::string, st_tensor> tensors;
    std::set<std::string>            used;

    void open(const std::string & p) {
        path = p;
        FILE * f = fopen(p.c_str(), "rb");
        if (!f) {
            throw std::runtime_error("cannot open " + p);
        }
        uint64_t n = 0;
        if (fread(&n, 8, 1, f) != 1) {
            fclose(f);
            throw std::runtime_error("bad safetensors header");
        }
        std::string header(n, '\0');
        if (fread(&header[0], 1, n, f) != n) {
            fclose(f);
            throw std::runtime_error("bad safetensors header");
        }
        fclose(f);
        data_offset = 8 + n;
        const mjson::value h = mjson::parse(header);
        for (const auto & kv : h.obj) {
            if (kv.first == "__metadata__") {
                continue;
            }
            st_tensor t;
            t.dtype = kv.second.at("dtype").as_str();
            for (const auto & d : kv.second.at("shape").arr) {
                t.shape.push_back(d.as_int());
            }
            t.begin = (uint64_t) kv.second.at("data_offsets").arr[0].as_int();
            t.end   = (uint64_t) kv.second.at("data_offsets").arr[1].as_int();
            tensors[kv.first] = t;
        }
    }

    // read as float32 (row-major, the PyTorch shape)
    std::vector<float> get(const std::string & name, std::vector<int64_t> * shape = nullptr) {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            throw std::runtime_error("tensor not found in the checkpoint: " + name);
        }
        used.insert(name);
        const st_tensor & t = it->second;
        std::vector<uint8_t> raw(t.end - t.begin);
        FILE * f = fopen(path.c_str(), "rb");
        seek64(f, data_offset + t.begin);
        const size_t got = fread(raw.data(), 1, raw.size(), f);
        fclose(f);
        if (got != raw.size()) {
            throw std::runtime_error("short read: " + name);
        }
        int64_t n = 1;
        for (int64_t d : t.shape) {
            n *= d;
        }
        std::vector<float> out((size_t) n);
        if (t.dtype == "F32") {
            memcpy(out.data(), raw.data(), n * 4);
        } else if (t.dtype == "BF16") {
            for (int64_t i = 0; i < n; ++i) {
                uint32_t u = (uint32_t) ((const uint16_t *) raw.data())[i] << 16;
                memcpy(&out[i], &u, 4);
            }
        } else if (t.dtype == "F16") {
            ggml_fp16_to_fp32_row((const ggml_fp16_t *) raw.data(), out.data(), n);
        } else {
            throw std::runtime_error("unsupported dtype " + t.dtype + " for " + name);
        }
        if (shape) {
            *shape = t.shape;
        }
        return out;
    }
};

// ---------------------------------------------------------------------------
// feature-extractor constants (transformers' audio_utils, slaney / slaney)
// ---------------------------------------------------------------------------

static double hz_to_mel(double f) {
    const double logstep = 27.0 / std::log(6.4);
    return f >= 1000.0 ? 15.0 + std::log(f / 1000.0) * logstep : 3.0 * f / 200.0;
}

static double mel_to_hz(double m) {
    const double logstep = std::log(6.4) / 27.0;
    return m >= 15.0 ? 1000.0 * std::exp(logstep * (m - 15.0)) : 200.0 * m / 3.0;
}

static std::vector<double> linspace(double a, double b, int n) {
    std::vector<double> y(n);
    const double step = (b - a) / (n - 1);
    for (int i = 0; i < n; ++i) {
        y[i] = i * step + a;
    }
    y[n - 1] = b;
    return y;
}

// [n_mels][n_freq]
static std::vector<float> mel_filters_slaney(int n_freq, int n_mels, double fmin, double fmax, int sr) {
    const auto mel_f = linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2);
    std::vector<double> filt(n_mels + 2);
    for (int i = 0; i < n_mels + 2; ++i) {
        filt[i] = mel_to_hz(mel_f[i]);
    }
    const auto fft_f = linspace(0.0, (double) (sr / 2), n_freq);
    std::vector<float> out((size_t) n_mels * n_freq);
    for (int m = 0; m < n_mels; ++m) {
        const double enorm = 2.0 / (filt[m + 2] - filt[m]);
        for (int k = 0; k < n_freq; ++k) {
            const double down = -(filt[m] - fft_f[k]) / (filt[m + 1] - filt[m]);
            const double up   = (filt[m + 2] - fft_f[k]) / (filt[m + 2] - filt[m + 1]);
            const float  tri  = (float) std::max(0.0, std::min(down, up));
            out[(size_t) m * n_freq + k] = (float) ((double) tri * enorm);
        }
    }
    return out;
}

// torch.hann_window(n, periodic=False), float32 arithmetic
static std::vector<float> hann_symmetric(int n) {
    std::vector<float> w(n);
    const float step = (float) (M_PI * 2.0 / (double) (n - 1));
    for (int i = 0; i < n; ++i) {
        w[i] = std::cos((float) i * step) * -0.5f + 0.5f;
    }
    return w;
}

// ---------------------------------------------------------------------------
// tokenizers
// ---------------------------------------------------------------------------

enum { TT_NORMAL = 1, TT_UNKNOWN = 2, TT_CONTROL = 3, TT_UNUSED = 5, TT_BYTE = 6 };

struct tokenizer_data {
    std::vector<std::string> tokens;
    std::vector<int32_t>     types;
    std::vector<std::string> merges;
    std::string              charsmap;
};

static std::string base64_decode(const std::string & in) {
    static const std::string chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    int val = 0, bits = -8;
    for (unsigned char c : in) {
        if (c == '=') {
            break;
        }
        const size_t p = chars.find((char) c);
        if (p == std::string::npos) {
            continue;
        }
        val = (val << 6) + (int) p;
        bits += 6;
        if (bits >= 0) {
            out.push_back((char) ((val >> bits) & 0xFF));
            bits -= 8;
        }
    }
    return out;
}

static bool is_byte_token(const std::string & t) {
    if (t.size() != 6 || t.compare(0, 3, "<0x") != 0 || t[5] != '>') {
        return false;
    }
    auto hex = [](char c) { return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'F'); };
    return hex(t[3]) && hex(t[4]);
}

static tokenizer_data load_tokenizer(const std::string & path) {
    const mjson::value tok   = mjson::parse(read_file(path));
    const mjson::value & mdl = tok.at("model");
    if (mdl.at("type").as_str() != "BPE") {
        throw std::runtime_error(path + ": expected a BPE tokenizer");
    }
    tokenizer_data d;
    int64_t n = 0;
    for (const auto & kv : mdl.at("vocab").obj) {
        n = std::max(n, kv.second.as_int() + 1);
    }
    d.tokens.assign(n, std::string());
    std::vector<bool> have(n, false);
    for (const auto & kv : mdl.at("vocab").obj) {
        d.tokens[kv.second.as_int()] = kv.first;
        have[kv.second.as_int()] = true;
    }
    std::set<int64_t> special;
    if (const auto * added = tok.find("added_tokens")) {
        for (const auto & t : added->arr) {
            if (t.find("special") && t.at("special").as_bool()) {
                special.insert(t.at("id").as_int());
            }
        }
    }
    std::string unk;
    if (const auto * u = mdl.find("unk_token"); u && u->is_string()) {
        unk = u->as_str();
    }
    for (int64_t i = 0; i < n; ++i) {
        if (!have[i]) {
            d.tokens[i] = "<unused_" + std::to_string(i) + ">";
            d.types.push_back(TT_UNUSED);
        } else if (!unk.empty() && d.tokens[i] == unk) {
            d.types.push_back(TT_UNKNOWN);
        } else if (special.count(i)) {
            d.types.push_back(TT_CONTROL);
        } else if (is_byte_token(d.tokens[i])) {
            d.types.push_back(TT_BYTE);
        } else {
            d.types.push_back(TT_NORMAL);
        }
    }
    for (const auto & m : mdl.at("merges").arr) {
        std::string a, b;
        if (m.is_array()) {
            a = m.arr.at(0).as_str();
            b = m.arr.at(1).as_str();
        } else {
            const std::string & s = m.as_str();
            const size_t sp = s.find(' ');
            a = s.substr(0, sp);
            b = s.substr(sp + 1);
        }
        if (a.find(' ') != std::string::npos || b.find(' ') != std::string::npos) {
            throw std::runtime_error("merge with a space cannot be serialized");
        }
        d.merges.push_back(a + " " + b);
    }
    if (const auto * norm = tok.find("normalizer"); norm && !norm->is_null()) {
        std::vector<const mjson::value *> list;
        if (const auto * ns = norm->find("normalizers")) {
            for (const auto & x : ns->arr) {
                list.push_back(&x);
            }
        } else {
            list.push_back(norm);
        }
        for (const auto * x : list) {
            if (x->at("type").as_str() == "Precompiled") {
                d.charsmap = base64_decode(x->at("precompiled_charsmap").as_str());
            }
        }
    }
    return d;
}

// ---------------------------------------------------------------------------
// output tensors
// ---------------------------------------------------------------------------

struct out_tensor {
    std::string                          name;
    std::vector<int64_t>                 ne;   // ggml order (ne[0] fastest)
    ggml_type                            type;
    std::function<std::vector<float>()> produce;
};

static std::vector<float> concat(std::vector<std::vector<float>> parts) {
    std::vector<float> out;
    for (auto & p : parts) {
        out.insert(out.end(), p.begin(), p.end());
    }
    return out;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s HF_MODEL_DIR OUT.gguf [f32|f16|bf16|q8_0]\n", argv[0]);
        return 1;
    }
    const std::string dir = argv[1], fout = argv[2];
    const std::string outtype = argc > 3 ? argv[3] : "f16";
    ggml_type big_type;
    int       ftype;
    if (outtype == "f32") { big_type = GGML_TYPE_F32; ftype = 0; }
    else if (outtype == "f16") { big_type = GGML_TYPE_F16; ftype = 1; }
    else if (outtype == "bf16") { big_type = GGML_TYPE_BF16; ftype = 32; }
    else if (outtype == "q8_0") { big_type = GGML_TYPE_Q8_0; ftype = 7; }
    else {
        fprintf(stderr, "error: unknown type %s\n", outtype.c_str());
        return 1;
    }

    try {
        const mjson::value cfg  = mjson::parse(read_file(dir + "/config.json"));
        const mjson::value pcfg = mjson::parse(read_file(dir + "/processor_config.json"));
        mjson::value gcfg;
        if (file_exists(dir + "/generation_config.json")) {
            gcfg = mjson::parse(read_file(dir + "/generation_config.json"));
        }
        if (cfg.at("model_type").as_str() != ARCH) {
            throw std::runtime_error("unsupported model_type " + cfg.at("model_type").as_str());
        }
        const mjson::value & ecfg = cfg.at("encoder_config");
        const mjson::value & dcfg = cfg.at("decoder_config");
        const mjson::value & acfg = cfg.at("alignment_head_config");
        const mjson::value & fcfg = pcfg.at("feature_extractor");
        auto num_or = [](const mjson::value & o, const char * k, double def) {
            const auto * v = o.find(k);
            return v && v->is_number() ? v->as_num() : def;
        };

        safetensors st;
        st.open(dir + "/model.safetensors");

        std::string name = dir;
        while (!name.empty() && (name.back() == '/' || name.back() == '\\')) {
            name.pop_back();
        }
        name = name.substr(name.find_last_of("/\\") + 1);

        // ---- metadata ----
        gguf_context * g = gguf_init_empty();
        auto key = [](const std::string & k) { return std::string(ARCH) + "." + k; };
        auto u32 = [&](const std::string & k, double v) { gguf_set_val_u32(g, key(k).c_str(), (uint32_t) v); };
        auto f32 = [&](const std::string & k, double v) { gguf_set_val_f32(g, key(k).c_str(), (float) v); };

        const int d_enc   = (int) ecfg.at("hidden_size").as_int();
        const int n_enc   = (int) ecfg.at("num_hidden_layers").as_int();
        const int n_head  = (int) ecfg.at("num_attention_heads").as_int();
        const int hd_enc  = (int) num_or(ecfg, "head_dim", d_enc / n_head);
        const int n_dec   = (int) dcfg.at("num_hidden_layers").as_int();

        gguf_set_val_str(g, "general.architecture", ARCH);
        gguf_set_val_str(g, "general.name", name.c_str());
        gguf_set_val_u32(g, key("t2.format_version").c_str(), FORMAT_VERSION);
        gguf_set_val_u32(g, "general.file_type", (uint32_t) ftype);
        gguf_set_val_str(g, "general.description", "Cohere Transcribe 2 (cohere_asr_v2) converted for transcribe2.cpp");

        u32("encoder.embedding_length", d_enc);
        u32("encoder.block_count", n_enc);
        u32("encoder.attention.head_count", n_head);
        u32("encoder.attention.head_dim", hd_enc);
        u32("encoder.feed_forward_length", ecfg.at("intermediate_size").as_num());
        u32("encoder.conv_kernel_size", ecfg.at("conv_kernel_size").as_num());
        u32("encoder.subsampling_factor", ecfg.at("subsampling_factor").as_num());
        u32("encoder.subsampling_channels", ecfg.at("subsampling_conv_channels").as_num());
        u32("encoder.subsampling_kernel_size", ecfg.at("subsampling_conv_kernel_size").as_num());
        u32("encoder.subsampling_stride", ecfg.at("subsampling_conv_stride").as_num());
        u32("encoder.num_mel_bins", ecfg.at("num_mel_bins").as_num());
        f32("encoder.rms_norm_eps", ecfg.at("rms_norm_eps").as_num());
        f32("encoder.rope_theta", ecfg.at("rope_parameters").at("rope_theta").as_num());
        f32("encoder.ffn_residual_scale", num_or(ecfg, "feed_forward_residual_scale", 0.5));

        u32("decoder.embedding_length", dcfg.at("hidden_size").as_num());
        u32("decoder.block_count", n_dec);
        u32("decoder.attention.head_count", dcfg.at("num_attention_heads").as_num());
        u32("decoder.attention.head_count_kv", dcfg.at("num_key_value_heads").as_num());
        u32("decoder.attention.head_dim", dcfg.at("head_dim").as_num());
        u32("decoder.feed_forward_length", dcfg.at("intermediate_size").as_num());
        f32("decoder.rms_norm_eps", dcfg.at("rms_norm_eps").as_num());
        f32("decoder.rope_theta", dcfg.at("rope_parameters").at("rope_theta").as_num());
        u32("decoder.context_length", dcfg.at("max_position_embeddings").as_num());
        u32("decoder.max_length", gcfg.is_object() ? num_or(gcfg, "max_length", 512) : 512);
        u32("vocab_size", cfg.at("vocab_size").as_num());

        u32("align.word_timestamp_layer", acfg.at("word_timestamp_layer").as_num());
        u32("align.word_boundary_layer", acfg.at("word_boundary_layer").as_num());
        u32("align.vocab_size", acfg.at("vocab_size").as_num());
        u32("align.hidden_size", acfg.at("hidden_size").as_num());
        u32("align.kernel_size", acfg.at("kernel_size").as_num());
        std::vector<int32_t> dil;
        for (const auto & x : acfg.at("word_boundary_dilations").arr) {
            dil.push_back((int32_t) x.as_int());
        }
        gguf_set_arr_data(g, key("align.dilations").c_str(), GGUF_TYPE_INT32, dil.data(), dil.size());
        f32("align.group_norm_eps", 1e-5);
        u32("align.window_frames", num_or(pcfg, "word_boundary_window_frames", 48));
        f32("align.penalty", num_or(pcfg, "word_boundary_penalty", 0.05));
        u32("align.min_duration_frames", num_or(pcfg, "word_boundary_min_duration_frames", 6));

        const int sr    = (int) fcfg.at("sampling_rate").as_int();
        const int n_fft = (int) fcfg.at("n_fft").as_int();
        const int win   = (int) fcfg.at("win_length").as_int();
        const int n_mel = (int) fcfg.at("feature_size").as_int();
        u32("audio.sample_rate", sr);
        u32("audio.n_fft", n_fft);
        u32("audio.win_length", win);
        u32("audio.hop_length", fcfg.at("hop_length").as_num());
        f32("audio.preemphasis", fcfg.at("preemphasis").as_num());
        f32("audio.dither", fcfg.at("dither").as_num());
        f32("audio.max_clip_s", fcfg.at("max_audio_clip_s").as_num());
        f32("audio.overlap_chunk_s", fcfg.at("overlap_chunk_second").as_num());
        u32("audio.min_energy_window_samples", num_or(fcfg, "min_energy_window_samples", 1600));
        f32("audio.log_zero_guard", std::ldexp(1.0, -24));
        f32("audio.norm_eps", 1e-5);

        std::vector<std::string> langs;
        for (const auto & l : pcfg.at("prompt_slots").at("language").at("values").arr) {
            langs.push_back(l.as_str());
        }
        auto set_strs = [&](const std::string & k, const std::vector<std::string> & v) {
            std::vector<const char *> p;
            for (const auto & s : v) {
                p.push_back(s.c_str());
            }
            gguf_set_arr_str(g, k.c_str(), p.data(), p.size());
        };
        set_strs(key("languages"), langs);

        // ---- tokenizers ----
        const tokenizer_data tk = load_tokenizer(dir + "/tokenizer.json");
        if ((int64_t) tk.tokens.size() != cfg.at("vocab_size").as_int()) {
            throw std::runtime_error("tokenizer size does not match vocab_size");
        }
        gguf_set_val_str(g, "tokenizer.ggml.model", "cohere_bpe");
        set_strs("tokenizer.ggml.tokens", tk.tokens);
        gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tk.types.data(), tk.types.size());
        set_strs("tokenizer.ggml.merges", tk.merges);
        gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", (uint32_t) cfg.at("bos_token_id").as_int());
        gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", (uint32_t) cfg.at("eos_token_id").as_int());
        gguf_set_val_u32(g, "tokenizer.ggml.padding_token_id", (uint32_t) cfg.at("pad_token_id").as_int());
        const auto unk = std::find(tk.tokens.begin(), tk.tokens.end(), "<unk>");
        gguf_set_val_u32(g, "tokenizer.ggml.unknown_token_id", (uint32_t) (unk - tk.tokens.begin()));
        gguf_set_val_u32(g, "tokenizer.ggml.decoder_start_token_id", (uint32_t) cfg.at("decoder_start_token_id").as_int());
        if (tk.charsmap.empty()) {
            throw std::runtime_error("tokenizer.json has no Precompiled normalizer");
        }
        gguf_set_arr_data(g, "tokenizer.ggml.precompiled_charsmap", GGUF_TYPE_UINT8, tk.charsmap.data(), tk.charsmap.size());

        const tokenizer_data ta = load_tokenizer(dir + "/alignment_tokenizer/tokenizer.json");
        if (ta.charsmap != tk.charsmap) {
            throw std::runtime_error("the alignment tokenizer's charsmap differs from the main one");
        }
        set_strs("tokenizer.align.tokens", ta.tokens);
        gguf_set_arr_data(g, "tokenizer.align.token_type", GGUF_TYPE_INT32, ta.types.data(), ta.types.size());
        set_strs("tokenizer.align.merges", ta.merges);
        const auto blank = std::find(ta.tokens.begin(), ta.tokens.end(), "\xE2\x96\x81");
        gguf_set_val_u32(g, "tokenizer.align.blank_id", (uint32_t) (blank - ta.tokens.begin()));

        // ---- tensors ----
        std::vector<out_tensor> outs;
        auto shape_of = [&](const std::string & n) { return st.tensors.at(n).shape; };
        // PyTorch (out, in, ...) row-major -> ggml ne reversed
        auto add = [&](const std::string & dst, std::vector<int64_t> torch_shape, bool big,
                       std::function<std::vector<float>()> fn) {
            std::vector<int64_t> ne(torch_shape.rbegin(), torch_shape.rend());
            ggml_type t = GGML_TYPE_F32;
            if (big && ne.size() == 2) {
                t = big_type;
                if (t == GGML_TYPE_Q8_0 && ne[0] % 32 != 0) {
                    t = GGML_TYPE_F16;
                }
            }
            outs.push_back({ dst, ne, t, fn });
        };
        auto copy = [&](const std::string & dst, const std::string & src, bool big = false) {
            add(dst, shape_of(src), big, [&st, src]() { return st.get(src); });
        };
        // squeeze trailing 1x1 kernel dims
        auto copy_sq = [&](const std::string & dst, const std::string & src, bool big = false) {
            auto s = shape_of(src);
            while (s.size() > 2 && s.back() == 1) {
                s.pop_back();
            }
            add(dst, s, big, [&st, src]() { return st.get(src); });
        };
        auto cat = [&](const std::string & dst, std::vector<std::string> srcs, bool big) {
            auto s = shape_of(srcs[0]);
            int64_t rows = 0;
            for (const auto & x : srcs) {
                rows += shape_of(x)[0];
            }
            s[0] = rows;
            add(dst, s, big, [&st, srcs]() {
                std::vector<std::vector<float>> parts;
                for (const auto & x : srcs) {
                    parts.push_back(st.get(x));
                }
                return concat(parts);
            });
        };
        // (out, in, K) -> tap-major (K, out, in)
        auto taps = [&](const std::string & dst, const std::string & src) {
            const auto s = shape_of(src);
            add(dst, { s[2], s[0], s[1] }, false, [&st, src, s]() {
                const auto w = st.get(src);
                std::vector<float> o(w.size());
                for (int64_t a = 0; a < s[0]; ++a) {
                    for (int64_t b = 0; b < s[1]; ++b) {
                        for (int64_t k = 0; k < s[2]; ++k) {
                            o[(k * s[0] + a) * s[1] + b] = w[(a * s[1] + b) * s[2] + k];
                        }
                    }
                }
                return o;
            });
        };

        add("audio.mel_filters", { n_mel, n_fft / 2 + 1 }, false,
            [=]() { return mel_filters_slaney(n_fft / 2 + 1, n_mel, 0.0, sr / 2.0, sr); });
        add("audio.window", { win }, false, [=]() { return hann_symmetric(win); });

        const std::string p = "encoder.pre_encode.";
        copy("enc.sub.conv0.weight", p + "conv.0.weight");
        copy("enc.sub.conv0.bias", p + "conv.0.bias");
        for (int i = 0; i < 2; ++i) {
            const std::string dw = p + "conv." + std::to_string(i == 0 ? 2 : 5) + ".";
            const std::string pw = p + "conv." + std::to_string(i == 0 ? 3 : 6) + ".";
            const std::string o  = "enc.sub.dw" + std::to_string(i + 1);
            // (C, 1, KH, KW) -> channel fastest (KH, KW, C)
            const auto s = shape_of(dw + "weight");
            add(o + ".weight", { s[2], s[3], s[0] }, false, [&st, dw, s]() {
                const auto w = st.get(dw + "weight");
                std::vector<float> r(w.size());
                for (int64_t c = 0; c < s[0]; ++c) {
                    for (int64_t y = 0; y < s[2]; ++y) {
                        for (int64_t x = 0; x < s[3]; ++x) {
                            r[(y * s[3] + x) * s[0] + c] = w[(c * s[2] + y) * s[3] + x];
                        }
                    }
                }
                return r;
            });
            copy(o + ".bias", dw + "bias");
            copy_sq("enc.sub.pw" + std::to_string(i + 1) + ".weight", pw + "weight");
            copy("enc.sub.pw" + std::to_string(i + 1) + ".bias", pw + "bias");
        }
        copy("enc.sub.out.weight", p + "out.weight", true);
        copy("enc.sub.out.bias", p + "out.bias");

        for (int i = 0; i < n_enc; ++i) {
            const std::string s = "encoder.layers." + std::to_string(i) + ".";
            const std::string o = "enc.blk." + std::to_string(i) + ".";
            for (const char * ff : { "1", "2" }) {
                const std::string f = s + "feed_forward" + ff + ".";
                const std::string q = o + "ffn" + ff;
                copy(q + "_norm.weight", s + "norm_feed_forward" + ff + ".weight");
                cat(q + ".gate_up.weight", { f + "gate_proj.weight", f + "up_proj.weight" }, true);
                cat(q + ".gate_up.bias", { f + "gate_proj.bias", f + "up_proj.bias" }, false);
                copy(q + ".down.weight", f + "down_proj.weight", true);
                copy(q + ".down.bias", f + "down_proj.bias");
            }
            copy(o + "attn_norm.weight", s + "norm_self_att.weight");
            cat(o + "attn.qkv.weight", { s + "self_attn.linear_q.weight", s + "self_attn.linear_k.weight",
                                         s + "self_attn.linear_v.weight" }, true);
            copy(o + "attn.o.weight", s + "self_attn.linear_out.weight", true);
            copy(o + "attn.o.bias", s + "self_attn.linear_out.bias");
            copy(o + "attn.q_norm.weight", s + "self_attn.q_norm.weight");
            copy(o + "attn.k_norm.weight", s + "self_attn.k_norm.weight");
            copy(o + "conv_norm.weight", s + "norm_conv.weight");
            copy_sq(o + "conv.pw1.weight", s + "conv.pointwise_conv1.weight", true);
            copy(o + "conv.pw1.bias", s + "conv.pointwise_conv1.bias");
            // depthwise conv with the inference BatchNorm folded in
            const auto ks = shape_of(s + "conv.depthwise_conv.weight"); // (D, 1, K)
            const std::string c = s + "conv.";
            st.used.insert(c + "batch_norm.num_batches_tracked");
            add(o + "conv.dw.weight", { ks[0], ks[2] }, false, [&st, c, ks]() {
                const auto w = st.get(c + "depthwise_conv.weight");
                const auto gm = st.get(c + "batch_norm.weight");
                const auto var = st.get(c + "batch_norm.running_var");
                std::vector<float> r(w.size());
                for (int64_t d = 0; d < ks[0]; ++d) {
                    const double sc = (double) gm[d] / std::sqrt((double) var[d] + 1e-5);
                    for (int64_t k = 0; k < ks[2]; ++k) {
                        r[d * ks[2] + k] = (float) ((double) w[d * ks[2] + k] * sc);
                    }
                }
                return r;
            });
            add(o + "conv.dw.bias", { ks[0] }, false, [&st, c, ks]() {
                const auto b = st.get(c + "depthwise_conv.bias");
                const auto gm = st.get(c + "batch_norm.weight");
                const auto bt = st.get(c + "batch_norm.bias");
                const auto mean = st.get(c + "batch_norm.running_mean");
                const auto var = st.get(c + "batch_norm.running_var");
                std::vector<float> r(ks[0]);
                for (int64_t d = 0; d < ks[0]; ++d) {
                    const double sc = (double) gm[d] / std::sqrt((double) var[d] + 1e-5);
                    r[d] = (float) ((double) b[d] * sc + (double) bt[d] - (double) mean[d] * sc);
                }
                return r;
            });
            copy_sq(o + "conv.pw2.weight", s + "conv.pointwise_conv2.weight", true);
            copy(o + "conv.pw2.bias", s + "conv.pointwise_conv2.bias");
        }
        copy("enc.out_norm.weight", "encoder.final_norm.weight");

        const std::string dp = "transf_decoder._decoder.";
        copy("proj.weight", dp + "encoder_bridge.weight", true);
        copy("dec.tok_embd.weight", dp + "embedding.token_embedding.weight", true);
        copy("dec.out_norm.weight", dp + "final_norm.weight");
        for (int i = 0; i < n_dec; ++i) {
            const std::string s = dp + "layers." + std::to_string(i) + ".";
            const std::string o = "dec.blk." + std::to_string(i) + ".";
            copy(o + "attn_norm.weight", s + "self_norm.weight");
            copy(o + "cross_norm.weight", s + "cross_norm.weight");
            copy(o + "ffn_norm.weight", s + "ffn_norm.weight");
            const std::string a = s + "self_attention.";
            cat(o + "attn.qkv.weight", { a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight" }, true);
            copy(o + "attn.o.weight", a + "o_proj.weight", true);
            copy(o + "attn.q_norm.weight", a + "q_norm.weight");
            copy(o + "attn.k_norm.weight", a + "k_norm.weight");
            const std::string cr = s + "cross_attention.";
            copy(o + "cross.q.weight", cr + "q_proj.weight", true);
            cat(o + "cross.kv.weight", { cr + "k_proj.weight", cr + "v_proj.weight" }, true);
            copy(o + "cross.o.weight", cr + "o_proj.weight", true);
            copy(o + "cross.q_norm.weight", cr + "q_norm.weight");
            copy(o + "cross.k_norm.weight", cr + "k_norm.weight");
            cat(o + "ffn.gate_up.weight", { s + "ffn.gate_proj.weight", s + "ffn.up_proj.weight" }, true);
            copy(o + "ffn.down.weight", s + "ffn.down_proj.weight", true);
        }

        const std::string L = std::to_string(acfg.at("word_timestamp_layer").as_int());
        copy_sq("align.ctc.weight", "aux_ctc.heads." + L + ".net.1.weight", true);
        copy("align.ctc.bias", "aux_ctc.heads." + L + ".net.1.bias");
        const std::string b = "aux_ctc.boundary_head.";
        copy("align.enc_proj.weight", b + "enc_proj.weight");
        copy("align.enc_proj.bias", b + "enc_proj.bias");
        copy("align.subframe", b + "sub");
        taps("align.mel_proj.weight", b + "mel_proj.weight");
        copy("align.mel_proj.bias", b + "mel_proj.bias");
        for (size_t j = 0; j < dil.size(); ++j) {
            const std::string s = b + "blocks." + std::to_string(j) + ".";
            const std::string o = "align.blk." + std::to_string(j) + ".";
            copy(o + "norm.weight", s + "norm.weight");
            copy(o + "norm.bias", s + "norm.bias");
            taps(o + "conv.weight", s + "conv.weight");
            copy(o + "conv.bias", s + "conv.bias");
            copy_sq(o + "pw.weight", s + "pw.weight");
            copy(o + "pw.bias", s + "pw.bias");
        }
        copy_sq("align.out.weight", b + "out.weight");
        copy("align.out.bias", b + "out.bias");

        // every checkpoint tensor must be used (except the featurizer constants)
        // (checked after writing, as `used` is filled by the producers)

        // ---- tensor infos ----
        ggml_init_params ip = { ggml_tensor_overhead() * (outs.size() + 1), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        for (auto & o : outs) {
            for (int64_t d : o.ne) {
                if (d <= 0) {
                    throw std::runtime_error("bad shape for " + o.name);
                }
            }
            ggml_tensor * t = ggml_new_tensor(ctx, o.type, (int) o.ne.size(), o.ne.data());
            ggml_set_name(t, o.name.c_str());
            gguf_add_tensor(g, t);
        }

        FILE * f = fopen(fout.c_str(), "wb");
        if (!f) {
            throw std::runtime_error("cannot write " + fout);
        }
        std::vector<uint8_t> meta(gguf_get_meta_size(g));
        gguf_get_meta_data(g, meta.data());
        fwrite(meta.data(), 1, meta.size(), f);
        const size_t align = gguf_get_alignment(g);
        size_t total = 0;
        std::vector<uint8_t> buf;
        for (auto & o : outs) {
            const std::vector<float> data = o.produce();
            int64_t n = 1;
            for (int64_t d : o.ne) {
                n *= d;
            }
            if ((int64_t) data.size() != n) {
                throw std::runtime_error("size mismatch for " + o.name);
            }
            const uint8_t * out = (const uint8_t *) data.data();
            size_t size = data.size() * sizeof(float);
            if (o.type == GGML_TYPE_F16) {
                buf.resize(n * 2);
                ggml_fp32_to_fp16_row(data.data(), (ggml_fp16_t *) buf.data(), n);
                out = buf.data();
                size = buf.size();
            } else if (o.type == GGML_TYPE_BF16) {
                buf.resize(n * 2);
                ggml_fp32_to_bf16_row_ref(data.data(), (ggml_bf16_t *) buf.data(), n);
                out = buf.data();
                size = buf.size();
            } else if (o.type != GGML_TYPE_F32) {
                buf.resize(ggml_row_size(o.type, o.ne[0]) * (n / o.ne[0]));
                ggml_quantize_chunk(o.type, data.data(), buf.data(), 0, n / o.ne[0], o.ne[0], nullptr);
                out = buf.data();
                size = buf.size();
            }
            fwrite(out, 1, size, f);
            static const uint8_t zeros[64] = { 0 };
            for (size_t pad = (align - size % align) % align; pad > 0;) {
                const size_t k = std::min(pad, sizeof(zeros));
                fwrite(zeros, 1, k, f);
                pad -= k;
            }
            total += size;
        }
        fclose(f);

        std::vector<std::string> unused;
        for (const auto & kv : st.tensors) {
            if (!st.used.count(kv.first) && kv.first.rfind("preprocessor.", 0) != 0) {
                unused.push_back(kv.first);
            }
        }
        if (!unused.empty()) {
            fprintf(stderr, "warning: %zu checkpoint tensors were not converted, e.g. %s\n", unused.size(),
                    unused[0].c_str());
        }
        gguf_free(g);
        ggml_free(ctx);
        ggml_quantize_free();
        printf("%s: %zu tensors, %.2f MB (%s)\n", fout.c_str(), outs.size(), total / 1e6, outtype.c_str());
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
