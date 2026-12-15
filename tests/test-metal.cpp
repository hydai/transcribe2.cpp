// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
// Compare Metal inference with sequential feature preparation and a fresh graph per token.
#include "t2-context.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

// Use the file reader as an independent reference even when the model was
// parsed and bound directly from the Metal mapping.
static bool test_model_metadata(const t2_context & ctx, const char * path) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> ref(
        gguf_init_from_file(path, {true, nullptr}), gguf_free);
    if (!ref || (size_t) gguf_get_n_tensors(ref.get()) != ctx.model.tensors.size()) {
        return false;
    }
    const auto * base = static_cast<const uint8_t *>(ctx.model.mapped_weights.get());
    for (int64_t i = 0; i < gguf_get_n_tensors(ref.get()); ++i) {
        const char * name = gguf_get_tensor_name(ref.get(), i);
        const auto it = ctx.model.tensors.find(name);
        if (it == ctx.model.tensors.end() || it->second->type != gguf_get_tensor_type(ref.get(), i) ||
            ggml_nbytes(it->second) != gguf_get_tensor_size(ref.get(), i)) {
            fprintf(stderr, "Tensor metadata mismatch for %s\n", name);
            return false;
        }
        if (base && it->second->data != base + gguf_get_data_offset(ref.get()) + gguf_get_tensor_offset(ref.get(), i)) {
            fprintf(stderr, "Mapped address mismatch for %s\n", name);
            return false;
        }
    }
    auto tokens_match = [&](const char * key, const t2_bpe & bpe) {
        const int64_t id = gguf_find_key(ref.get(), key);
        if (id < 0 || gguf_get_arr_n(ref.get(), id) != bpe.tokens.size()) return false;
        for (size_t i = 0; i < bpe.tokens.size(); ++i) {
            if (bpe.tokens[i] != gguf_get_arr_str(ref.get(), id, i)) return false;
        }
        return true;
    };
    return tokens_match("tokenizer.ggml.tokens", ctx.vocab.main) &&
           tokens_match("tokenizer.align.tokens", ctx.vocab.align);
}

static bool run(t2_context & ctx, bool reuse, std::vector<std::vector<float>> & reference,
                bool lookahead = false, bool reorder = false, int chain = t2_decoder_graph::max_steps) {
    auto & rt = ctx.rt;
    auto & model = ctx.model;

    // Different lengths exercise reuse of the shared feature buffer and
    // changes to the cross-attention mask as the active batch shrinks.
    const int frames[] = { 256, 273, 117 };
    std::vector<float> mel;
    auto prepare = [&](int s) {
        mel.resize((size_t) frames[s] * model.hp.n_mels);
        for (size_t i = 0; i < mel.size(); ++i) {
            mel[i] = (float) ((int) ((i + 13 * s) % 37) - 18) / 16.0f;
        }
    };
    prepare(0);
    for (int s = 0; s < 3; ++s) {
        if (!reuse && s > 0) {
            prepare(s);
        }
        bool prepared = false;
        auto next = [&]() {
            if (reuse && s < 2) {
                prepare(s + 1);
                prepared = true;
            }
        };
        t2_encoder_out out;
        if (!t2_encode(rt, model, mel.data(), frames[s], T2_ALIGN_OUT_NONE, s, 1, out, next)) {
            return false;
        }
        if (reuse && s < 2 && !prepared) {
            fprintf(stderr, "Metal did not prepare the next input\n");
            return false;
        }
    }

    // Exercise the 32-row tiles and the 128-row graph boundary. Drop slots
    // inside tiles, including the longest encoder sequence at position 40.
    t2_decoder_graph step;
    step.lookahead = chain;
    std::vector<float> logits;
    int hits = 0;
    int chained = 0; // hits served by a queued chain
    int pending = 0;
    for (int past = 0; past < (int) reference.size(); ) {
        const int n = past == 0 ? 6 : 1;
        const int batch = past < 17 ? 3 : past < 40 ? 2 : 1;
        std::vector<int32_t> ids(n * batch);
        for (int i = 0; i < n * batch; ++i) {
            ids[i] = (123 + i * 17 + past * 29) % model.hp.n_vocab;
        }
        if (past > 6) {
            for (int i = 0; i < batch; ++i) {
                const float * row = reference[past - 1].data() + i * model.hp.n_vocab;
                ids[i] = t2_greedy_token(row, model.hp.n_vocab);
            }
            // Reject the second step, then the last step of the new graph.
            // Force a restart just before the graph grows past 128 rows.
            if (past == 7 || past == 6 + t2_decoder_graph::max_steps || past == 127) {
                ids[0] = (ids[0] + 1) % model.hp.n_vocab;
                if (lookahead && (step.next_pos != past || step.predicted == ids)) {
                    fprintf(stderr, "Expected a prediction mismatch at %d\n", past);
                    return false;
                }
            }
        }
        if (reorder && past && batch > 1) {
            const int32_t parents[] = { 1, 0, 1 };
            if (!t2_kv_reorder(rt, model, parents, batch, past)) {
                return false;
            }
        }
        const bool hit = step.next_pos == past && step.predicted == ids;
        const int remaining = lookahead ? (int) reference.size() - past : 1;
        if (!t2_decode(rt, model, ids.data(), n, past, batch, logits, reuse && past ? &step : nullptr, remaining)) {
            return false;
        }
        if (lookahead && past) {
            // A miss starts a chain here. A hit after the last result of a
            // chain continues with the chain queued behind it.
            const auto & c = step.chain();
            if (!hit || pending == 0) {
                pending = std::min(remaining, chain);
                const int align = pending > 1 ? 4 * rt.kv_align : rt.kv_align;
                const int rows = std::min(GGML_PAD(past + pending, align), GGML_PAD(rt.n_text_ctx, rt.kv_align));
                if (c.n_past != past || c.n_steps != pending) {
                    fprintf(stderr, "Unexpected chain at %d: %d steps from %d\n", past, c.n_steps, c.n_past);
                    return false;
                }
                for (int j = 0; j < c.n_steps; ++j) {
                    if (!c.steps[j].mask || c.steps[j].mask->ne[0] != rows) {
                        fprintf(stderr, "Unexpected mask width at %d, step %d\n", past, j);
                        return false;
                    }
                }
            }
            --pending;
            const bool queued = past + pending + 1 < (int) reference.size();
            if (pending != c.n_steps - step.next_step || step.queued != queued ||
                step.next_pos != (pending || queued ? past + 1 : -1)) {
                fprintf(stderr, "Unexpected lookahead state at %d\n", past);
                return false;
            }
            hits += hit;
            chained += hit && c.n_past == past;
        }
        if (reuse && past && !step.chain().gf) {
            fprintf(stderr, "Metal did not retain the step graph\n");
            return false;
        }
        if (!reuse) {
            reference[past] = logits;
        } else {
            const auto & expected = reference[past];
            if (logits.size() != expected.size()) {
                return false;
            }
            for (size_t i = 0; i < expected.size(); ++i) {
                if (!(std::fabs(expected[i] - logits[i]) <= 1e-5f * (1.0f + std::fabs(expected[i])))) {
                    fprintf(stderr, "position %d, logit %zu: expected %g, got %g\n", past, i, expected[i], logits[i]);
                    return false;
                }
            }
        }
        past += n;
    }
    return !lookahead || (hits > 0 && chained > 0);
}

static bool test_greedy_limits(t2_context & ctx) {
    // Reuse the three encoded chunks from run(). A skipped middle slot
    // must neither emit text nor change the other two continuations.
    std::vector<int32_t> prompt;
    std::string language;
    if (!t2_build_prompt(&ctx, "en", T2_MODE_VERBATIM, prompt, language)) {
        return false;
    }
    std::vector<std::vector<int32_t>> full, limited;
    const int limit = t2_decoder_graph::max_steps + 2;
    for (int slots : { 1, 3 }) {
        std::vector<bool> skip(slots, false);
        if (t2_greedy_decode(&ctx, prompt, (int) prompt.size() + limit, slots, skip, full) != 0) {
            return false;
        }
        if (slots == 3) {
            skip[1] = true;
        }
        for (int n = 1; n < limit; ++n) {
            if (t2_greedy_decode(&ctx, prompt, (int) prompt.size() + n, slots, skip, limited) != 0) {
                return false;
            }
            for (int i = 0; i < slots; ++i) {
                const size_t count = skip[i] ? 0 : std::min((size_t) n, full[i].size());
                if (limited[i].size() != count || !std::equal(limited[i].begin(), limited[i].end(), full[i].begin())) {
                    fprintf(stderr, "Unexpected continuation for slot %d at limit %d\n", i, n);
                    return false;
                }
            }
        }
    }
    return true;
}

static bool test_kv_growth(t2_context & ctx) {
    auto & rt = ctx.rt;
    auto sized = [&](int slots) {
        return rt.n_seq_max == 3 && (int) rt.n_enc.size() == slots && rt.buf_kv &&
               rt.cross_k.front()->ne[2] == slots && rt.self_v.front()->ne[2] == slots;
    };
    std::vector<float> pcm(T2_SAMPLE_RATE, 0.01f);
    auto fp = t2_full_default_params();
    fp.language = "en";
    fp.max_length = 12;
    if (t2_align(&ctx, fp, pcm.data(), (int) pcm.size(), "a") != 0 || rt.buf_kv || !rt.n_enc.empty()) {
        return false;
    }

    // A stream can also use a context configured for multiple chunks.
    auto sp = t2_stream_default_params();
    sp.language = "en";
    sp.vad = false;
    std::unique_ptr<t2_stream, decltype(&t2_stream_free)> stream(t2_stream_init(&ctx, sp), t2_stream_free);
    if (!stream || t2_stream_feed(stream.get(), pcm.data(), (int) pcm.size()) < 0 ||
        t2_stream_finish(stream.get()) != 0 || !sized(1)) {
        return false;
    }
    stream.reset();

    // Reorder beams below the configured limit, grow to it and reuse the
    // largest allocation for a smaller request.
    for (int beams : { 2, 3, 1 }) {
        fp.beam_size = beams;
        if (t2_full(&ctx, fp, pcm.data(), (int) pcm.size()) != 0 || !sized(beams == 2 ? 2 : 3)) {
            return false;
        }
    }
    return !t2_prepare_kv(rt, ctx.model, 4) && sized(3);
}

static bool test_kv_reorder(t2_context & ctx) {
    auto & rt = ctx.rt;
    // Check the active prefix, the following rows, and any dropped slot.
    // The last case still reads a parent outside the new active batch.
    struct reorder {
        int past, count;
        int32_t src[3];
    };
    const reorder cases[] = {
        { 0, 3, { 2, 0, 1 } }, { 6, 3, { 0, 1, 2 } }, { 31, 3, { 1, 0, 2 } },
        { 32, 3, { 2, 0, 1 } }, { 33, 3, { 1, 1, 1 } }, { 65, 2, { 2, 0, 0 } },
    };
    const size_t width = rt.self_k[0]->ne[0];
    const size_t size = 66 * width;
    std::vector<ggml_fp16_t> before(3 * size), after(size);
    for (size_t i = 0; i < before.size(); ++i) {
        before[i] = ggml_fp32_to_fp16((float) (i % 1021));
    }
    for (const auto & test : cases) {
        for (const auto * cache : { &rt.self_k, &rt.self_v }) {
            for (auto * c : *cache) {
                for (int s = 0; s < 3; ++s) {
                    ggml_backend_tensor_set(c, before.data() + s * size, s * c->nb[2], size * sizeof(ggml_fp16_t));
                }
            }
        }
        if (!t2_kv_reorder(rt, ctx.model, test.src, test.count, test.past)) {
            return false;
        }
        for (const auto * cache : { &rt.self_k, &rt.self_v }) {
            for (auto * c : *cache) {
                for (int s = 0; s < 3; ++s) {
                    ggml_backend_tensor_get(c, after.data(), s * c->nb[2], size * sizeof(ggml_fp16_t));
                    for (size_t i = 0; i < size; ++i) {
                        const int parent = s < test.count && i < width * test.past ? test.src[s] : s;
                        if (after[i] != before[parent * size + i]) {
                            fprintf(stderr, "KV mismatch in %s at past %d slot %d index %zu\n", c->name, test.past, s, i);
                            return false;
                        }
                    }
                }
            }
        }
    }
    ggml_backend_buffer_clear(rt.buf_kv, 0);
    return true;
}

static bool test_stream_reservation(t2_context & ctx) {
    int capacity = 0;
    t2_encoder_out out;
    const int windows[][2] = { { 127, 256 }, { 256, 256 }, { 257, 512 }, { 83, 512 } };
    for (const auto & [frames, expected_capacity] : windows) {
        std::vector<float> mel((size_t) frames * ctx.model.hp.n_mels);
        for (size_t i = 0; i < mel.size(); ++i) {
            mel[i] = ((int) (i % 37) - 18) / 16.0f;
        }
        t2_encoder_out ref;
        if (!t2_encode(ctx.rt, ctx.model, mel.data(), frames, T2_ALIGN_OUT_BOUNDARY, 0, 1, ref) ||
            !t2_reserve_stream_encoder(ctx.rt, ctx.model, frames, T2_ALIGN_OUT_BOUNDARY, capacity) ||
            capacity != expected_capacity ||
            !t2_encode(ctx.rt, ctx.model, mel.data(), frames, T2_ALIGN_OUT_BOUNDARY, 0, 1, out) ||
            out.n_mel != frames || out.n_enc != ref.n_enc || out.ctc_logits != ref.ctc_logits ||
            out.bnd_logits != ref.bnd_logits) {
            fprintf(stderr, "Streaming encoder mismatch at %d frames (capacity %d, expected %d)\n",
                    frames, capacity, expected_capacity);
            return false;
        }
    }
    return true;
}

// One padded encoder graph must reproduce every chunk of separate graphs:
// cross-attention K/V, the deferred CTC input and the boundary logits.
static bool test_encode_batch(t2_context & ctx) {
    auto & rt = ctx.rt;
    auto & model = ctx.model;
    if (!t2_can_batch_encode(rt, model, T2_ALIGN_OUT_BOUNDARY)) {
        return true;
    }
    if (!t2_prepare_kv(rt, model, 3)) {
        return false;
    }
    // 35, 32 and 42 encoder frames, then two chunks of the same length
    const std::vector<std::vector<int>> batches = { { 273, 256, 330 }, { 300, 300 } };
    for (const auto & frames : batches) {
        const int n = (int) frames.size();
        std::vector<std::vector<float>> mel(n);
        std::vector<t2_encoder_chunk>   chunks(n);
        for (int s = 0; s < n; ++s) {
            mel[s].resize((size_t) frames[s] * model.hp.n_mels);
            for (size_t i = 0; i < mel[s].size(); ++i) {
                mel[s][i] = (float) ((int) ((i * 7 + 5 * s) % 41) - 20) / 16.0f;
            }
            chunks[s] = { mel[s].data(), frames[s], s };
        }
        auto cross = [&](int s, int n_enc) {
            std::vector<uint8_t> v;
            for (int il = 0; il < model.hp.n_dec_layer; ++il) {
                for (auto * c : { rt.cross_k[il], rt.cross_v[il] }) {
                    const size_t bytes = c->nb[1] * n_enc;
                    v.resize(v.size() + bytes);
                    ggml_backend_tensor_get(c, v.data() + v.size() - bytes, s * c->nb[2], bytes);
                }
            }
            return v;
        };
        std::vector<t2_encoder_out> ref(n), got(n);
        std::vector<std::vector<uint8_t>> kv(n);
        for (int s = 0; s < n; ++s) {
            if (!t2_encode(rt, model, mel[s].data(), frames[s], T2_ALIGN_OUT_BOUNDARY, s, 1, ref[s], {}, nullptr,
                           true)) {
                return false;
            }
            kv[s] = cross(s, ref[s].n_enc);
        }
        ggml_backend_buffer_clear(rt.buf_kv, 0);
        std::vector<t2_encoder_out *> outs;
        for (auto & o : got) {
            outs.push_back(&o);
        }
        if (!t2_encode_batch(rt, model, chunks, T2_ALIGN_OUT_BOUNDARY, 1, outs)) {
            return false;
        }
        for (int s = 0; s < n; ++s) {
            if (got[s].n_enc != ref[s].n_enc || got[s].n_mel != frames[s] || rt.n_enc[s] != ref[s].n_enc ||
                got[s].ctc_hidden.empty() || got[s].ctc_hidden != ref[s].ctc_hidden ||
                got[s].bnd_logits.empty() || got[s].bnd_logits != ref[s].bnd_logits ||
                cross(s, ref[s].n_enc) != kv[s]) {
                fprintf(stderr, "Batched encoder mismatch for chunk %d of %d\n", s, n);
                return false;
            }
        }
    }
    return true;
}

static bool test_ctc_rows(t2_context & ctx) {
    const int frames = 273;
    const int vocab = ctx.model.hp.n_ctc_vocab;
    std::vector<float> mel((size_t) frames * ctx.model.hp.n_mels);
    for (size_t i = 0; i < mel.size(); ++i) {
        mel[i] = ((int) (i % 37) - 18) / 16.0f;
    }
    t2_encoder_out full;
    if (!t2_encode(ctx.rt, ctx.model, mel.data(), frames, T2_ALIGN_OUT_BOUNDARY, -1, 1, full) ||
        full.n_ctc != vocab || full.n_enc == 0 || full.bnd_logits.empty()) {
        return false;
    }
    // Transcription has no labels at encode time. Force scheduler reuse
    // before supplying them and compare with the full projection below.
    t2_encoder_out deferred;
    if (!t2_encode(ctx.rt, ctx.model, mel.data(), frames, T2_ALIGN_OUT_BOUNDARY, 0, 1, deferred, {}, nullptr, true) ||
        deferred.n_enc != full.n_enc || deferred.bnd_logits != full.bnd_logits ||
        deferred.n_ctc != (ctx.model.mapped_weights ? 0 : vocab) ||
        deferred.ctc_hidden.size() != (ctx.model.mapped_weights ? (size_t) full.n_enc * ctx.model.hp.n_enc_state : 0) ||
        deferred.ctc_logits.size() != (size_t) deferred.n_enc * deferred.n_ctc) {
        fprintf(stderr, "Unexpected pre-decode CTC output\n");
        return false;
    }
    // Streaming does not opt in. It must still get the entire head immediately.
    t2_encoder_out eager;
    if (!t2_encode(ctx.rt, ctx.model, mel.data(), frames, T2_ALIGN_OUT_CTC, 0, 1, eager) ||
        !eager.ctc_hidden.empty() || eager.ctc_logits != full.ctc_logits || !eager.bnd_logits.empty()) {
        fprintf(stderr, "Unexpected eager CTC output\n");
        return false;
    }
    // A stream can shrink its window after a trim. Reuse the output across
    // different frame counts and heads, then check the original scores again.
    if (!t2_encode(ctx.rt, ctx.model, mel.data(), 81, T2_ALIGN_OUT_BOUNDARY, 0, 1, eager) ||
        eager.n_enc >= full.n_enc || eager.ctc_logits.size() != (size_t) eager.n_enc * vocab ||
        eager.bnd_logits.size() != 2 * 81 ||
        !t2_encode(ctx.rt, ctx.model, mel.data(), frames, T2_ALIGN_OUT_CTC, 0, 1, eager) ||
        eager.ctc_logits != full.ctc_logits || !eager.bnd_logits.empty() ||
        !t2_encode(ctx.rt, ctx.model, mel.data(), frames, T2_ALIGN_OUT_NONE, 0, 1, eager) ||
        !eager.ctc_logits.empty() || !eager.bnd_logits.empty() || !eager.ctc_hidden.empty()) {
        fprintf(stderr, "Stale encoder output after a window change\n");
        return false;
    }
    for (int count : { 1, 33, 129 }) {
        std::vector<int32_t> ids;
        for (int i = 0; i < count - 1; ++i) {
            ids.push_back(i * (vocab - 1) / (count - 1));
        }
        ids.push_back(vocab - 1);
        t2_encoder_out out;
        if (!t2_encode(ctx.rt, ctx.model, mel.data(), frames, T2_ALIGN_OUT_BOUNDARY, -1, 1, out, {}, &ids) ||
            out.n_enc != full.n_enc || out.bnd_logits != full.bnd_logits ||
            out.n_ctc != (ctx.model.mapped_weights ? count : vocab)) {
            fprintf(stderr, "Unexpected CTC output for %d requested rows: %d columns\n", count, out.n_ctc);
            return false;
        }
        if (!t2_project_ctc(ctx.rt, ctx.model, deferred, ids) ||
            (count > 1 && (deferred.n_ctc != out.n_ctc || deferred.ctc_logits != out.ctc_logits))) {
            fprintf(stderr, "Unexpected post-decode CTC output for %d requested rows\n", count);
            return false;
        }
        for (int t = 0; t < out.n_enc; ++t) {
            for (int i = 0; i < out.n_ctc; ++i) {
                const int id = out.n_ctc == vocab ? i : ids[i];
                const float expected = full.ctc_logits[t * vocab + id];
                const float actual = out.ctc_logits[t * out.n_ctc + i];
                if (actual != expected) {
                    fprintf(stderr, "CTC frame %d class %d: expected %g, got %g\n", t, id, expected, actual);
                    return false;
                }
            }
        }
    }
    return true;
}

static bool test_alignment_progress(t2_context & ctx) {
    // Exercise forced alignment across groups, including a final chunk too
    // short for two mel frames. Only the first two chunks reach the encoder.
    ctx.model.hp.max_clip_s = 1.0f;
    ctx.model.hp.overlap_s = 0.0f;
    std::vector<float> pcm(2 * T2_SAMPLE_RATE + 64, 0.01f);
    std::vector<int> progress;
    auto params = t2_full_default_params();
    params.language = "en";
    params.timestamps = T2_TIMESTAMPS_CTC;
    params.progress_user_data = &progress;
    params.progress_callback = [](t2_context *, int pct, void * data) {
        static_cast<std::vector<int> *>(data)->push_back(pct);
    };
    t2_reset_timings(&ctx);
    if (t2_align(&ctx, params, pcm.data(), (int) pcm.size(), "a b") != 0 ||
        ctx.rt.n_encode != 2 || t2_full_n_segments(&ctx) != 3 || progress != std::vector<int>{ 33, 66, 100 }) {
        fprintf(stderr, "Unexpected chunk count or progress during forced alignment\n");
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        return 1;
    }
    auto params = t2_context_default_params();
    params.n_batch = 3;
    std::unique_ptr<t2_context, decltype(&t2_free)> ctx(t2_init_from_file(argv[1], params), t2_free);
    if (!ctx) {
        return 1;
    }
    if (ctx->rt.kv_align <= 1) {
        fprintf(stderr, "Skipping test without Metal flash attention\n");
        return 77;
    }
    if (!test_model_metadata(*ctx, argv[1])) {
        fprintf(stderr, "Model does not match the GGUF file reader\n");
        return 1;
    }
    if (!test_kv_growth(*ctx)) {
        fprintf(stderr, "Unexpected KV capacity after alignment, streaming or beam search\n");
        return 1;
    }
    std::vector<std::vector<float>> reference(131);
    if (!test_kv_reorder(*ctx) || !test_stream_reservation(*ctx) || !test_ctc_rows(*ctx) ||
        !test_encode_batch(*ctx) || !run(*ctx, false, reference)) {
        return 1;
    }
    // Stale rows from the reference run could conceal a missed indexed write.
    ggml_backend_buffer_clear(ctx->rt.buf_kv, 0);
    if (!run(*ctx, true, reference)) {
        return 1;
    }
    // Limit the context to 131 positions so the last group must stop at 160 rows.
    // Greedy decoding with a queued chain uses chains of one and two steps.
    const int capacity = ctx->rt.n_text_ctx;
    ctx->rt.n_text_ctx = (int) reference.size();
    for (int chain : { t2_decoder_graph::max_steps, 1, 2 }) {
        ggml_backend_buffer_clear(ctx->rt.buf_kv, 0);
        if (!run(*ctx, true, reference, true, false, chain)) {
            return 1;
        }
    }
    if (!test_greedy_limits(*ctx)) {
        return 1;
    }
    ctx->rt.n_text_ctx = capacity;
    if (t2_shared_kv_reorder(ctx->rt, ctx->model)) {
        // Compare every logit after repeated swaps and duplicated parents.
        for (bool reuse : { false, true }) {
            ggml_backend_buffer_clear(ctx->rt.buf_kv, 0);
            if (!run(*ctx, reuse, reference, false, true)) {
                return 1;
            }
        }
    }
    return test_alignment_progress(*ctx) ? 0 : 1;
}
