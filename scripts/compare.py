#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The transcribe2.cpp Authors
"""
Compare the tensors dumped by transcribe2.cpp (T2_DUMP_DIR=...) with the
reference dumped by scripts/reference.py.

    python scripts/compare.py ref/nano-en1 tmp/dump-nano-en1
"""

import argparse
import glob
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("out")
    ap.add_argument("--names", default=None, help="comma separated subset")
    args = ap.parse_args()

    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(args.out, "*.npy")))
    if args.names:
        names = [n for n in names if n in args.names.split(",")]
    worst = 0.0
    print(f"{'tensor':<18} {'shape':<16} {'max_abs':>10} {'rel_rms':>10} {'ref_absmax':>10}")
    for n in names:
        rp = os.path.join(args.ref, n + ".npy")
        if not os.path.exists(rp):
            continue
        a = np.load(rp).astype(np.float64)
        b = np.load(os.path.join(args.out, n + ".npy")).astype(np.float64)
        if a.shape != b.shape:
            print(f"{n:<18} shape mismatch ref {a.shape} vs out {b.shape}")
            worst = float("inf")
            continue
        d = np.abs(a - b)
        rel = np.sqrt((d**2).mean()) / (np.sqrt((a**2).mean()) + 1e-12)
        worst = max(worst, rel)
        print(f"{n:<18} {str(a.shape):<16} {d.max():>10.3e} {rel:>10.3e} {np.abs(a).max():>10.3e}")
    print(f"worst relative rms error: {worst:.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
