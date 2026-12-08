#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The transcribe2.cpp Authors
"""
Beam-search reference transcripts from transformers (generate(num_beams=N)) for the clips of a
checkpoint's tests/samples.json, in the format scripts/run-samples.py --refs reads:

    python scripts/reference_beam.py -m models/cohere-transcribe-2.0-nano -n 4 -o ref/beam4-nano.json
"""

import argparse
import json
import os
import sys

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("-n", "--num-beams", type=int, default=4)
    ap.add_argument("--length-penalty", type=float, default=1.0)
    ap.add_argument("--modes", default="verbatim,clean")
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args()

    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, dtype=torch.float32).eval()
    with open(os.path.join(args.model, "tests", "samples.json"), encoding="utf-8") as f:
        spec = json.load(f)

    out = {"num_beams": args.num_beams, "length_penalty": args.length_penalty, "samples": {}}
    for s in spec["samples"]:
        audio = os.path.join(args.model, "tests", s["audio"])
        out["samples"][s["sample_id"]] = {}
        for mode in args.modes.split(","):
            inputs = processor.apply_transcription_request(audio, language=s["language"], transcript_mode=mode)
            with torch.inference_mode():
                seq = model.generate(**inputs, num_beams=args.num_beams, length_penalty=args.length_penalty)
            text = processor.decode(seq, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0]
            out["samples"][s["sample_id"]][mode] = {"transcript": text, "tokens": seq[0].tolist()}
            print(f"{s['sample_id']} [{mode}] {text}", flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    sys.exit(main())
