#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The transcribe2.cpp Authors
"""Compare two transcribe2-bench executables, alternating AB and BA pairs.

Example: python3 scripts/compare-bench.py --backend MTL0 old/bench new/bench -- -m model.gguf -f audio.wav -n 3
"""

import argparse
import re
import shlex
import statistics
import subprocess
import sys


def measure(binary, args):
    result = subprocess.run([binary, *args], capture_output=True, text=True)
    match = re.search(r"^(.+?) \| (.+?) \| ([\d.]+) s audio \| ([\d.]+) ms per run \| RTFx",
                      result.stdout, re.MULTILINE)
    if result.returncode or not match:
        raise SystemExit(f"{binary} failed or produced no timings\n{result.stderr}\n{result.stdout}")
    model, backend, audio, ms = match.groups()
    if float(ms) <= 0:
        raise SystemExit(f"Invalid timing from {binary}: {ms} ms")
    times = re.findall(r"t2_print_timings:\s+(mel|encode|decode|align) time =\s+([\d.]+) ms", result.stderr)
    return (model, backend, audio), float(ms), {k: float(v) for k, v in times}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--backend", help="fail on unexpected backend, e.g. MTL0")
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("bench_args", nargs=argparse.REMAINDER, help="shared transcribe2-bench arguments")
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2:
        parser.error("--pairs must be positive and even to balance the order")
    # t2_print_timings reports cumulative phase times across all timed runs.
    runs = 3
    for i, option in enumerate(args.bench_args):
        if option == "-n":
            try:
                runs = int(args.bench_args[i + 1])
            except (ValueError, IndexError):
                parser.error("-n requires a positive integer")
    if runs < 1:
        parser.error("-n requires a positive integer")
    # Preserve the extra precision from short, model-free audio loads.
    digits = 4 if "--audio-only" in args.bench_args else 1
    phases = {"A": [], "B": []}
    print(shlex.join(sys.argv), flush=True)
    expected = None
    before, after, changes = [], [], []
    for i in range(args.pairs):
        order = "BA" if i % 2 else "AB"
        pair = {}
        for label in order:
            binary = args.before if label == "A" else args.after
            info, pair[label], timings = measure(binary, args.bench_args)
            phases[label].append(timings)
            if args.backend and args.backend != info[1]:
                raise SystemExit(f"Expected {args.backend}, got {info[1]}")
            if expected is None:
                expected = info
                print(f"{info[0]} | {info[1]} | {info[2]} s audio", flush=True)
            if info != expected:
                raise SystemExit(f"Inconsistent benchmark: {info} vs {expected}")
        a, b = pair["A"], pair["B"]
        before.append(a)
        after.append(b)
        changes.append(100 * (1 - b / a))
        print(f"{i + 1:2} {order}   A {a:8.{digits}f} ms   B {b:8.{digits}f} ms   saved {changes[-1]:+6.2f}%", flush=True)
    for label, values in (("A", before), ("B", after)):
        print(f"{label} median {statistics.median(values):.{max(2, digits)}f} ms "
              f"[{min(values):.{digits}f}, {max(values):.{digits}f}]")
        for name in ("mel", "encode", "decode", "align"):
            if all(name in row for row in phases[label]):
                phase = statistics.median(row[name] for row in phases[label]) / runs
                print(f"  {name} median {phase:.2f} ms per transcription")
    print(f"Median paired time saved {statistics.median(changes):+.2f}% "
          f"[{min(changes):+.2f}%, {max(changes):+.2f}%], B faster in "
          f"{sum(v > 0 for v in changes)}/{args.pairs} pairs")


if __name__ == "__main__":
    main()
