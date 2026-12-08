#!/usr/bin/env python3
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
from collections import defaultdict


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

    ts_kinds = [t for t in args.timestamps.split(",") if t and t != "none"]
    totals = defaultdict(lambda: [0, 0])
    failures = []
    for mode in args.modes.split(","):
        for lang, samples in sorted(by_lang.items()):
            files = [os.path.join(args.samples, s["audio"]) for s in samples]
            language = "auto" if args.auto else lang
            kinds = ts_kinds or ["none"]
            for kind in kinds:
                out = run_cli(args.cli, args.model, files, language, mode, kind, args.extra)
                for s, f in zip(samples, files):
                    ref = s["outputs"][mode]
                    got = out[f]
                    if kind == kinds[0]:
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
    return 0 if totals["transcript"][0] == totals["transcript"][1] else 1


if __name__ == "__main__":
    sys.exit(main())
