// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
// Compare Metal inference with sequential feature preparation and a fresh graph per token.
#include "t2-context.h"

#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

static bool run(t2_context & ctx, bool reuse, std::vector<std::vector<float>> & reference) {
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

    // Exercise both sides of the 32- and 64-row tile boundaries. Drop slots
    // inside tiles, including the longest encoder sequence at position 40.
    t2_decoder_graph step;
    std::vector<float> logits;
    for (int past = 0; past < 67; ) {
        const int n = past == 0 ? 6 : 1;
        const int batch = past < 17 ? 3 : past < 40 ? 2 : 1;
        std::vector<int32_t> ids(n * batch);
        for (int i = 0; i < n * batch; ++i) {
            ids[i] = (123 + i * 17 + past * 29) % model.hp.n_vocab;
        }
        if (!t2_decode(rt, model, ids.data(), n, past, batch, logits, reuse && past ? &step : nullptr)) {
            return false;
        }
        if (reuse && past && !step.gf) {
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
    std::vector<std::vector<float>> reference(67);
    if (!run(*ctx, false, reference)) {
        return 1;
    }
    // Stale rows from the reference run could conceal a missed indexed write.
    ggml_backend_buffer_clear(ctx->rt.buf_kv, 0);
    return run(*ctx, true, reference) ? 0 : 1;
}
