#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The transcribe2.cpp Authors
"""
Validate transcribe2.cpp against the reference outputs that ship with the
official checkpoints (`tests/samples.json`: two FLEURS clips per language,
both transcript modes, word timestamps from the boundary head and from the
CTC head alone, produced by transformers in float32).

    python scripts/run-samples.py -m models/nano-f16.gguf \
        --samples models/cohere-transcribe-2.0-nano/tests

Reports exact transcript matches and how many word times agree within the
given tolerance.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import unicodedata
from collections import defaultdict

CER_LANGS = {"zh", "ja", "ko"}


def normalize(text):
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return " ".join(text.split())


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def error_units(lang, hyp, ref):
    hyp, ref = normalize(hyp), normalize(ref)
    if lang in CER_LANGS:
        hyp, ref = list(hyp.replace(" ", "")), list(ref.replace(" ", ""))
    else:
        hyp, ref = hyp.split(), ref.split()
    return edit_distance(hyp, ref), len(ref)


def run_cli(cli, model, files, language, mode, timestamps, extra):
    outdir = tempfile.mkdtemp(prefix="t2-samples-")
    results = {}
    args = [cli, "-m", model, "-l", language, "-np", "-ojson"]
    if mode == "clean":
        args.append("--clean")
    if timestamps == "boundary":
        args.append("-wt")
    elif timestamps == "ctc":
        args.append("--ctc-timestamps")
    args += extra
    for f in files:
        prefix = os.path.join(outdir, os.path.basename(f))
        r = subprocess.run(args + ["-of", prefix, f], capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stderr, file=sys.stderr)
            raise SystemExit(f"transcribe2-cli failed on {f}")
        with open(prefix + ".json", encoding="utf-8") as fh:
            results[f] = json.load(fh)
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("--samples", required=True, help="the checkpoint's tests/ directory")
    ap.add_argument("--cli", default="build/bin/transcribe2-cli")
    ap.add_argument("--modes", default="verbatim,clean")
    ap.add_argument("--timestamps", default="boundary,ctc", help="none, boundary, ctc (comma separated)")
    ap.add_argument("--tol", type=float, default=0.02, help="word time tolerance in seconds")
    ap.add_argument("--languages", default=None, help="subset of languages")
    ap.add_argument("--auto", action="store_true", help="let the model detect the language")
    ap.add_argument("--refs", default=None,
                    help="alternative reference transcripts (scripts/reference_beam.py output); word times are "
                         "then not compared")
    ap.add_argument("--min-match", type=float, default=1.0,
                    help="fraction of transcripts that must match exactly for exit code 0")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("extra", nargs="*", help="extra CLI arguments (after --)")
    args = ap.parse_args()

    with open(os.path.join(args.samples, "samples.json"), encoding="utf-8") as f:
        spec = json.load(f)
    by_lang = defaultdict(list)
    for s in spec["samples"]:
        if args.languages and s["language"] not in args.languages.split(","):
            continue
        by_lang[s["language"]].append(s)

    alt = None
    if args.refs:
        with open(args.refs, encoding="utf-8") as f:
            alt = json.load(f)["samples"]
        args.timestamps = "none"
    ts_kinds = [t for t in args.timestamps.split(",") if t and t != "none"]
    totals = defaultdict(lambda: [0, 0])
    wer = defaultdict(lambda: [0, 0])      # vs the ground truth (FLEURS) transcript
    wer_ref = defaultdict(lambda: [0, 0])  # transformers' output vs the ground truth
    failures = []
    for mode in args.modes.split(","):
        for lang, samples in sorted(by_lang.items()):
            files = [os.path.join(args.samples, s["audio"]) for s in samples]
            language = "auto" if args.auto else lang
            kinds = ts_kinds or ["none"]
            for kind in kinds:
                out = run_cli(args.cli, args.model, files, language, mode, kind, args.extra)
                for s, f in zip(samples, files):
                    ref = dict(s["outputs"][mode])
                    if alt is not None:
                        ref["transcript"] = alt[s["sample_id"]][mode]["transcript"]
                    got = out[f]
                    if kind == kinds[0]:
                        e, n = error_units(lang, got["text"], s["reference"])
                        wer[mode][0] += e
                        wer[mode][1] += n
                        e, n = error_units(lang, ref["transcript"], s["reference"])
                        wer_ref[mode][0] += e
                        wer_ref[mode][1] += n
                        ok = got["text"] == ref["transcript"]
                        totals["transcript"][0] += ok
                        totals["transcript"][1] += 1
                        if not ok:
                            failures.append(f"[{mode}] {s['sample_id']}\n   ref: {ref['transcript']}\n   got: {got['text']}")
                        elif args.verbose:
                            print(f"ok [{mode}] {s['sample_id']}: {got['text']}")
                    if kind == "none":
                        continue
                    ref_words = ref["words"] if kind == "boundary" else ref["ctc_words"]
                    got_words = [[w["text"], w["start"], w["end"]] for w in got["words"]]
                    if got["text"] != ref["transcript"]:
                        continue  # times of different transcripts are not comparable
                    key = f"words_{kind}"
                    if len(ref_words) != len(got_words):
                        failures.append(f"[{mode}/{kind}] {s['sample_id']}: {len(got_words)} words vs {len(ref_words)}")
                        totals[key][1] += len(ref_words)
                        continue
                    for (rt, r0, r1), (gt, g0, g1) in zip(ref_words, got_words):
                        good = rt == gt and abs(r0 - g0) <= args.tol + 1e-9 and abs(r1 - g1) <= args.tol + 1e-9
                        totals[key][0] += good
                        totals[key][1] += 1
                        exact = rt == gt and abs(r0 - g0) < 1e-6 and abs(r1 - g1) < 1e-6
                        totals[key + "_exact"][0] += exact
                        totals[key + "_exact"][1] += 1
                        if not good and args.verbose:
                            print(f"  [{mode}/{kind}] {s['sample_id']}: {rt!r} ({r0}, {r1}) vs {gt!r} ({g0}, {g1})")

    for f in failures:
        print(f)
    print()
    for k, (good, n) in totals.items():
        print(f"{k:<22} {good:5d} / {n:5d}  ({100.0 * good / max(n, 1):.1f}%)")
    for mode in wer:
        e, n = wer[mode]
        er, nr = wer_ref[mode]
        print(f"WER/CER [{mode}] vs FLEURS references: {100.0 * e / max(n, 1):.2f}%  "
              f"(transformers: {100.0 * er / max(nr, 1):.2f}%)")
    good, n = totals["transcript"]
    return 0 if n > 0 and good >= args.min_match * n else 1


if __name__ == "__main__":
    sys.exit(main())
