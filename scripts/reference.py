#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The transcribe2.cpp Authors
"""
Run the official `transformers` implementation of Cohere Transcribe 2 and dump
reference outputs / intermediate tensors, used to validate transcribe2.cpp.

Usage:
    python scripts/reference.py -m models/cohere-transcribe-2.0-nano \
        -a models/cohere-transcribe-2.0-nano/tests/audio/en_us-1671__row_000110.wav \
        -l en -o ref/nano-en1

Outputs (in the output directory):
    meta.json              text, token ids, shapes, word timestamps
    pcm.npy                float32 waveform as loaded by transformers (16 kHz mono)
    mel.npy                normalized log-mel features   (T_mel, 128)   [first chunk]
    enc_sub.npy            subsampling output            (T_enc, d_enc)
    enc_blk_XX.npy         output of encoder block XX (before the final norm)
    enc_out.npy            encoder output (after the final norm)
    enc_proj.npy           encoder output projected to the decoder width
    dec_logits.npy         teacher-forced decoder logits for every position (L, vocab)
    ctc_logits.npy         word timestamp (CTC) head logits (T_enc, n_ctc)
    boundary_logits.npy    word boundary head logits (T_mel, 2)
"""

import argparse
import json
import os
import sys

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-m", "--model", required=True, help="HF model directory or id")
    ap.add_argument("-a", "--audio", required=True, help="audio file")
    ap.add_argument("-l", "--language", default="en", help="language code or 'auto'")
    ap.add_argument("--mode", default="verbatim", choices=["verbatim", "clean"])
    ap.add_argument("-o", "--out", required=True, help="output directory")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--no-dither", action="store_true", help="disable the feature extractor dither")
    ap.add_argument("--blocks", default="all", help="encoder blocks to dump: 'all', 'none' or comma list")
    ap.add_argument("--no-timestamps", action="store_true")
    args = ap.parse_args()

    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    from transformers.audio_utils import load_audio

    torch.manual_seed(0)
    dtype = getattr(torch, args.dtype)
    processor = AutoProcessor.from_pretrained(args.model)
    if args.no_dither:
        processor.feature_extractor.dither = 0.0
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, dtype=dtype)
    model.eval()

    os.makedirs(args.out, exist_ok=True)
    language = None if args.language in ("auto", "none", "") else args.language

    pcm = load_audio(args.audio, sampling_rate=16000)
    np.save(os.path.join(args.out, "pcm.npy"), pcm.astype(np.float32))

    inputs = processor.apply_transcription_request(pcm, language=language, transcript_mode=args.mode)
    feats = inputs["input_features"].to(dtype)
    mask = inputs["attention_mask"]
    chunk_index = inputs["audio_chunk_index"]
    n_valid = mask.sum(-1).tolist()

    with torch.inference_mode():
        # ---- generation (same path as the model card) ----
        gen_kwargs = {}
        if not args.no_timestamps:
            gen_kwargs["return_alignment_logits"] = True
        out = model.generate(**{**inputs, "input_features": feats}, **gen_kwargs)
        sequences = out.sequences if hasattr(out, "sequences") else out
        texts = processor.decode(sequences, skip_special_tokens=True)
        joined = processor.decode(sequences, skip_special_tokens=True, audio_chunk_index=chunk_index)

        words = None
        ctc_words = None
        if not args.no_timestamps:
            ts = processor.align_word_timestamps(
                texts, out.alignment_logits, mask, language=language, audio_chunk_index=chunk_index
            )
            words = [[[w["text"], w["timestamp"][0], w["timestamp"][1]] for w in t["chunks"]] for t in ts]
            from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2AlignmentLogits

            ctc_only = CohereAsrV2AlignmentLogits(word_timestamp_logits=out.alignment_logits.word_timestamp_logits)
            ts_ctc = processor.align_word_timestamps(
                texts, ctc_only, mask, language=language, audio_chunk_index=chunk_index
            )
            ctc_words = [[[w["text"], w["timestamp"][0], w["timestamp"][1]] for w in t["chunks"]] for t in ts_ctc]

        # ---- intermediate tensors of the first chunk (row 0), on its valid frames ----
        row = 0
        L = int(n_valid[row])
        f0 = feats[row : row + 1, :L]
        np.save(os.path.join(args.out, "mel.npy"), f0[0].float().numpy())

        enc = model.model.encoder(f0, output_hidden_states=True)
        hs = enc.hidden_states
        np.save(os.path.join(args.out, "enc_sub.npy"), hs[0][0].float().numpy())
        if args.blocks == "all":
            blocks = list(range(len(hs) - 1))
        elif args.blocks == "none":
            blocks = []
        else:
            blocks = [int(b) for b in args.blocks.split(",")]
        for b in blocks:
            np.save(os.path.join(args.out, f"enc_blk_{b:02d}.npy"), hs[b + 1][0].float().numpy())
        np.save(os.path.join(args.out, "enc_out.npy"), enc.last_hidden_state[0].float().numpy())
        proj = model.model.multi_modal_projector(enc.last_hidden_state)
        np.save(os.path.join(args.out, "enc_proj.npy"), proj[0].float().numpy())

        # teacher-forced decoder logits over the generated sequence of row 0
        seq = sequences[row : row + 1]
        eos = model.config.eos_token_id
        ids = seq[0].tolist()
        if eos in ids:
            ids = ids[: ids.index(eos) + 1]
        dec_in = torch.tensor([ids[:-1]]) if ids[-1] == eos else torch.tensor([ids])
        dec_out = model.model.decoder(input_ids=dec_in, encoder_hidden_states=proj, use_cache=False)
        logits = model.proj_out(dec_out.last_hidden_state)
        np.save(os.path.join(args.out, "dec_logits.npy"), logits[0].float().numpy())

        if not args.no_timestamps:
            al = model.get_alignment_logits(enc, f0)
            np.save(os.path.join(args.out, "ctc_logits.npy"), al.word_timestamp_logits[0].float().numpy())
            np.save(os.path.join(args.out, "boundary_logits.npy"), al.word_boundary_logits[0].float().numpy())

    meta = {
        "model": args.model,
        "audio": args.audio,
        "language": language,
        "mode": args.mode,
        "dtype": args.dtype,
        "dither": processor.feature_extractor.dither,
        "n_samples": int(len(pcm)),
        "audio_chunk_index": chunk_index,
        "n_valid_mel": n_valid,
        "sequences": sequences.tolist(),
        "texts": texts,
        "text": joined,
        "words": words,
        "ctc_words": ctc_words,
        "enc_blocks_dumped": blocks,
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(json.dumps({"text": joined, "n_tokens": [len(s) for s in sequences.tolist()]}, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
