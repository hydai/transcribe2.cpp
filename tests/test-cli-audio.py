#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The transcribe2.cpp Authors
"""Check first-file loading, ordering and error recovery against single-file runs."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    cli, model, samples = sys.argv[1:]
    root = Path(samples)
    data = json.loads((root / "samples.json").read_text(encoding="utf-8"))
    clips = [root / s["audio"] for s in data["samples"] if s["language"] == "en"]
    a, b = clips[:2]

    def run(*paths, checkpoint=model, status=0):
        command = [cli, "-m", checkpoint, "-np", "-l", "en", *paths]
        result = subprocess.run(command, capture_output=True, timeout=90)
        if result.returncode != status:
            raise RuntimeError(f"{command} returned {result.returncode}: {result.stderr!r}")
        return result

    first, second = run(a).stdout, run(b).stdout
    if not first or not second or first == second:
        raise RuntimeError("Expected two distinct transcripts")
    if run(a, b, a).stdout != first + second + first:
        raise RuntimeError("Transcripts were dropped, repeated or reordered")

    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "broken.wav"
        bad.write_bytes(b"invalid audio")
        missing = Path(tmp) / "missing.wav"
        for paths in [(bad, a, b), (a, bad, b), (missing, a, b), (a, b, missing)]:
            result = run(*paths, status=1)
            if result.stdout != first + second or result.stderr.count(b"error: failed to read ") != 1:
                raise RuntimeError(f"Unexpected audio error handling for {paths}: {result.stderr!r}")

        # The first transcript replaces a valid WAV before it becomes the
        # second input. Reading that WAV early would incorrectly succeed.
        prefix = Path(tmp) / "later"
        later = prefix.with_suffix(".txt")
        later.write_bytes(b.read_bytes())
        result = run("-otxt", "-of", prefix, a, later, status=1)
        if result.stdout != first or b"error: failed to read " not in result.stderr:
            raise RuntimeError(f"Unexpected input/output order: {result.stderr!r}")

        # A missing writer must not block the model error path.
        if hasattr(os, "mkfifo"):
            pipe = Path(tmp) / "input"
            os.mkfifo(pipe)
            result = run(pipe, checkpoint=bad, status=1)
            if b"error: failed to load " not in result.stderr:
                raise RuntimeError(f"Expected a model error: {result.stderr!r}")


if __name__ == "__main__":
    main()
