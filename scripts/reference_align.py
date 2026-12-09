#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The transcribe2.cpp Authors
"""Reference forced alignment with transformers (one text per audio, any length), following the
usage example of the model card (CohereLabs/cohere-transcribe-2.0, Apache-2.0)."""
import argparse
import json
import sys

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("-a", "--audio", required=True)
    ap.add_argument("-t", "--text", required=True, help="text or @file")
    ap.add_argument("-l", "--language", default="en")
    ap.add_argument("--ctc-only", action="store_true")
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args()
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    from transformers.audio_utils import load_audio
    from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2AlignmentLogits

    text = open(args.text[1:], encoding="utf-8").read() if args.text.startswith("@") else args.text
    language = None if args.language == "auto" else args.language
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, dtype=torch.float32).eval()
    pcm = load_audio(args.audio, sampling_rate=16000)
    inputs = processor.apply_transcription_request(pcm, language=language)
    with torch.inference_mode():
        enc = model.model.encoder(inputs["input_features"], attention_mask=inputs["attention_mask"], output_hidden_states=True)
        if args.ctc_only:
            al = model.get_word_timestamp_logits(enc)
        else:
            al = model.get_alignment_logits(enc, inputs["input_features"], inputs["attention_mask"])
    ts = processor.align_word_timestamps(text, al, inputs["attention_mask"], language=language,
                                         audio_chunk_index=inputs["audio_chunk_index"])
    out = {
        "words": [[w["text"], w["timestamp"][0], w["timestamp"][1]] for w in ts["chunks"]],
        "unaligned": [w["text"] for w in ts["unaligned_words"]],
        "error": ts["alignment_error"],
        "chunks": inputs["audio_chunk_index"],
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(len(out["words"]), "words,", len(out["unaligned"]), "unaligned, error:", out["error"])


if __name__ == "__main__":
    sys.exit(main())
