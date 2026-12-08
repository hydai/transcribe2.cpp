// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
// transcribe2-quantize: re-quantize the large weight matrices of a transcribe2 GGUF model
//
//   transcribe2-quantize cohere-transcribe-2.0-f16.gguf cohere-transcribe-2.0-q8_0.gguf q8_0
//
// Only the matrices of the encoder / decoder / CTC head are quantized; norms, biases, convolution
// kernels, the word boundary head and the feature-extractor constants are kept as they are.
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <string>
#include <thread>
#include <vector>

static int seek64(FILE * f, uint64_t off) {
#if defined(_WIN32)
    return _fseeki64(f, (long long) off, SEEK_SET);
#else
    return fseeko(f, (off_t) off, SEEK_SET);
#endif
}

struct qtype_info {
    const char * name;
    ggml_type    type;
    int          ftype; // general.file_type (llama.cpp numbering)
};

static const qtype_info k_types[] = {
    { "f32",  GGML_TYPE_F32,  0 },  { "f16",  GGML_TYPE_F16,  1 },  { "bf16", GGML_TYPE_BF16, 32 },
    { "q8_0", GGML_TYPE_Q8_0, 7 },  { "q5_0", GGML_TYPE_Q5_0, 8 },  { "q5_1", GGML_TYPE_Q5_1, 9 },
    { "q4_0", GGML_TYPE_Q4_0, 2 },  { "q4_1", GGML_TYPE_Q4_1, 3 },  { "q6_k", GGML_TYPE_Q6_K, 18 },
    { "q5_k", GGML_TYPE_Q5_K, 17 }, { "q4_k", GGML_TYPE_Q4_K, 15 }, { "q3_k", GGML_TYPE_Q3_K, 12 },
};

static bool is_quantizable(const std::string & name) {
    static const std::regex re(
        "^(enc\\.sub\\.out|proj|dec\\.tok_embd|align\\.ctc"
        "|enc\\.blk\\.\\d+\\.(ffn[12]\\.(gate_up|down)|attn\\.(qkv|o)|conv\\.(pw1|pw2))"
        "|dec\\.blk\\.\\d+\\.(attn\\.(qkv|o)|cross\\.(q|kv|o)|ffn\\.(gate_up|down)))\\.weight$");
    return std::regex_match(name, re);
}

static void to_f32(const ggml_tensor * t, const uint8_t * src, std::vector<float> & out) {
    const int64_t n = ggml_nelements(t);
    out.resize(n);
    switch (t->type) {
        case GGML_TYPE_F32:  memcpy(out.data(), src, n * sizeof(float)); break;
        case GGML_TYPE_F16:  ggml_fp16_to_fp32_row((const ggml_fp16_t *) src, out.data(), n); break;
        case GGML_TYPE_BF16: ggml_bf16_to_fp32_row((const ggml_bf16_t *) src, out.data(), n); break;
        default:
            fprintf(stderr, "error: %s is %s; re-quantize from an f32 / f16 / bf16 model\n", ggml_get_name(t),
                    ggml_type_name(t->type));
            exit(1);
    }
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s IN.gguf OUT.gguf TYPE [--keep-embd] [-t THREADS] [-v]\n  TYPE:", argv[0]);
        for (const auto & t : k_types) {
            fprintf(stderr, " %s", t.name);
        }
        fprintf(stderr, "\n  --keep-embd: keep the token embedding / output projection at 8 bits (q8_0) or more\n");
        return 1;
    }
    const std::string fin = argv[1], fout = argv[2], tname = argv[3];
    bool keep_embd = false;
    bool verbose   = false;
    int  n_threads = (int) std::max(1u, std::thread::hardware_concurrency() / 2);
    for (int i = 4; i < argc; ++i) {
        if (!strcmp(argv[i], "--keep-embd")) {
            keep_embd = true;
        } else if (!strcmp(argv[i], "-v")) {
            verbose = true;
        } else if (!strcmp(argv[i], "-t") && i + 1 < argc) {
            n_threads = atoi(argv[++i]);
        }
    }
    const qtype_info * qt = nullptr;
    for (const auto & t : k_types) {
        if (tname == t.name) {
            qt = &t;
        }
    }
    if (!qt) {
        fprintf(stderr, "error: unknown type %s\n", tname.c_str());
        return 1;
    }

    ggml_context *   ctx_meta = nullptr;
    gguf_init_params gp       = { true, &ctx_meta };
    gguf_context *   gin      = gguf_init_from_file(fin.c_str(), gp);
    if (!gin) {
        fprintf(stderr, "error: cannot read %s\n", fin.c_str());
        return 1;
    }
    gguf_context * gout = gguf_init_empty();
    gguf_set_kv(gout, gin);
    gguf_set_val_u32(gout, "general.file_type", (uint32_t) qt->ftype);

    const int64_t n_tensors = gguf_get_n_tensors(gin);
    std::vector<ggml_type> new_types(n_tensors);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char *  name = gguf_get_tensor_name(gin, i);
        ggml_tensor * t    = ggml_get_tensor(ctx_meta, name);
        ggml_type     nt   = t->type;
        if (is_quantizable(name) && ggml_n_dims(t) == 2) {
            nt = qt->type;
            if (keep_embd && !strcmp(name, "dec.tok_embd.weight") && ggml_type_size(nt) * 32 / ggml_blck_size(nt) < 34) {
                nt = GGML_TYPE_Q8_0;
            }
            if (t->ne[0] % ggml_blck_size(nt) != 0) {
                nt = t->ne[0] % 32 == 0 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
            }
        }
        new_types[i] = nt;
        gguf_add_tensor(gout, t);
        if (nt != t->type) {
            gguf_set_tensor_type(gout, name, nt);
        }
    }

    FILE * fi = fopen(fin.c_str(), "rb");
    FILE * fo = fopen(fout.c_str(), "wb");
    if (!fi || !fo) {
        fprintf(stderr, "error: cannot open the input / output file\n");
        return 1;
    }
    std::vector<uint8_t> meta(gguf_get_meta_size(gout));
    gguf_get_meta_data(gout, meta.data());
    fwrite(meta.data(), 1, meta.size(), fo);

    const size_t align       = gguf_get_alignment(gout);
    const size_t data_offset = gguf_get_data_offset(gin);
    std::vector<uint8_t> src, dst;
    std::vector<float>   f32;
    size_t total_in = 0, total_out = 0;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char *  name = gguf_get_tensor_name(gin, i);
        ggml_tensor * t    = ggml_get_tensor(ctx_meta, name);
        const size_t  nb   = ggml_nbytes(t);
        src.resize(nb);
        seek64(fi, data_offset + gguf_get_tensor_offset(gin, i));
        if (fread(src.data(), 1, nb, fi) != nb) {
            fprintf(stderr, "error: failed to read %s\n", name);
            return 1;
        }
        const ggml_type nt = new_types[i];
        const uint8_t * out = src.data();
        size_t out_size = nb;
        if (nt != t->type) {
            to_f32(t, src.data(), f32);
            const int64_t n_per_row = t->ne[0];
            const int64_t nrows     = ggml_nelements(t) / n_per_row;
            if (nt == GGML_TYPE_F32) {
                out = (const uint8_t *) f32.data();
                out_size = f32.size() * sizeof(float);
            } else {
                const size_t row_size = ggml_row_size(nt, n_per_row);
                dst.resize(row_size * nrows);
                std::vector<std::thread> th;
                const int64_t per = (nrows + n_threads - 1) / n_threads;
                for (int k = 0; k < n_threads; ++k) {
                    const int64_t r0 = k * per, r1 = std::min(nrows, r0 + per);
                    if (r0 >= r1) {
                        break;
                    }
                    th.emplace_back([&, r0, r1]() {
                        ggml_quantize_chunk(nt, f32.data(), dst.data(), r0 * n_per_row, r1 - r0, n_per_row, nullptr);
                    });
                }
                for (auto & x : th) {
                    x.join();
                }
                out = dst.data();
                out_size = dst.size();
            }
            if (verbose) printf("%-36s %-14s %6s -> %-6s %8.2f MB -> %8.2f MB\n", name,
                   (std::to_string(t->ne[0]) + "x" + std::to_string(t->ne[1])).c_str(), ggml_type_name(t->type),
                   ggml_type_name(nt), nb / 1e6, out_size / 1e6);
        }
        fwrite(out, 1, out_size, fo);
        const size_t pad = (align - out_size % align) % align;
        static const uint8_t zeros[64] = { 0 };
        for (size_t p = pad; p > 0;) {
            const size_t k = std::min(p, sizeof(zeros));
            fwrite(zeros, 1, k, fo);
            p -= k;
        }
        total_in += nb;
        total_out += out_size;
    }
    fclose(fi);
    fclose(fo);
    gguf_free(gin);
    gguf_free(gout);
    ggml_free(ctx_meta);
    ggml_quantize_free();
    printf("%s: %.2f MB -> %.2f MB (%s)\n", fout.c_str(), total_in / 1e6, total_out / 1e6, qt->name);
    return 0;
}
