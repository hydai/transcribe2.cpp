#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The transcribe2.cpp Authors
"""Compare two macOS CLI builds, including model initialization and the first transcription.

Example: python3 scripts/compare-startup.py old/cli new/cli -- -m model.gguf -l en sample.wav
"""

import argparse
import csv
import re
import statistics
import subprocess
import sys
import time


def measure(binary, args, backend):
    start = time.perf_counter_ns()
    result = subprocess.run(["/usr/bin/time", "-l", binary, *args], capture_output=True, text=True)
    wall_ms = (time.perf_counter_ns() - start) / 1e6
    if result.returncode:
        raise SystemExit(f"{binary} failed\n{result.stderr}")

    def field(pattern):
        match = re.search(pattern, result.stderr, re.MULTILINE)
        if not match:
            raise SystemExit(f"Missing {pattern} in {binary} output\n{result.stderr}")
        return match.group(1)

    actual = field(r"^t2_backend_init: using (\S+)")
    if actual != backend:
        raise SystemExit(f"Expected {backend}, got {actual}")
    load = float(field(r"^t2_print_timings:\s+load time =\s+([\d.]+) ms"))
    first = float(field(r"^t2_print_timings:\s+total time =\s+([\d.]+) ms"))
    rss = int(field(r"^\s*(\d+)\s+maximum resident set size"))
    footprint = int(field(r"^\s*(\d+)\s+peak memory footprint"))
    return (round(wall_ms, 3), load, first, rss, footprint), result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--backend", default="MTL0")
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("cli_args", nargs=argparse.REMAINDER, help="same CLI flags and one audio file")
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2:
        parser.error("--pairs must be positive and even")

    writer = csv.writer(sys.stdout, lineterminator="\n")
    metrics = ["wall_ms", "load_ms", "first_ms", "rss_bytes", "footprint_bytes"]
    writer.writerow(["pair", "order", *[label + "_" + m for label in "AB" for m in metrics]])
    binaries = {"A": args.before, "B": args.after}
    reference = None
    saved = []
    for i in range(args.pairs):
        order = "BA" if i % 2 else "AB"
        pair = {}
        for label in order:
            pair[label], transcript = measure(binaries[label], args.cli_args, args.backend)
            if reference is None:
                reference = transcript
            if transcript != reference:
                raise SystemExit(f"Transcript changed in pair {i + 1} ({label})")
        writer.writerow([i + 1, order, *pair["A"], *pair["B"]])
        saved.append(100 * (1 - pair["B"][0] / pair["A"][0]))
    sys.stdout.flush()
    print(f"Median paired wall time saved {statistics.median(saved):+.2f}%, "
          f"B faster in {sum(p > 0 for p in saved)}/{args.pairs} pairs", file=sys.stderr)


if __name__ == "__main__":
    main()
