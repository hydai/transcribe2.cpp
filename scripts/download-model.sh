#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The transcribe2.cpp Authors
#
# Download the files of a Cohere Transcribe 2 checkpoint from Hugging Face with curl
# (no Python needed): weights, configs, tokenizers and the reference test clips.
#
#   scripts/download-model.sh CohereLabs/cohere-transcribe-2.0-nano models/cohere-transcribe-2.0-nano
#
# Set HF_TOKEN for authenticated (faster) downloads and HF_ENDPOINT to use a mirror.
set -euo pipefail

repo="${1:?usage: $0 OWNER/REPO OUT_DIR}"
out="${2:?usage: $0 OWNER/REPO OUT_DIR}"
endpoint="${HF_ENDPOINT:-https://huggingface.co}"
revision="${HF_REVISION:-main}"

auth=()
if [[ -n "${HF_TOKEN:-}" ]]; then
    auth=(-H "Authorization: Bearer ${HF_TOKEN}")
fi

fetch() {
    local path="$1"
    local dst="$out/$path"
    mkdir -p "$(dirname "$dst")"
    if [[ -f "$dst" && ! -f "$dst.part" ]]; then
        return 0
    fi
    echo "  $path"
    # resumable: keep the partial file until it is complete
    touch "$dst.part"
    curl -fL --retry 5 --retry-delay 2 -C - ${auth[@]+"${auth[@]}"} \
        -o "$dst" "$endpoint/$repo/resolve/$revision/$path"
    rm -f "$dst.part"
}

echo "downloading $repo -> $out"
for f in config.json generation_config.json processor_config.json tokenizer.json tokenizer_config.json \
         special_tokens_map.json chat_template.jinja alignment_tokenizer/tokenizer.json \
         alignment_tokenizer/tokenizer_config.json tests/samples.json; do
    fetch "$f"
done

# reference test clips (listed by the Hub API)
listing=$(curl -fsL ${auth[@]+"${auth[@]}"} "$endpoint/api/models/$repo/tree/$revision/tests/audio" || true)
for f in $(printf '%s' "$listing" | grep -o '"path":"tests/audio/[^"]*"' | sed 's/"path":"//; s/"$//'); do
    fetch "$f"
done

fetch model.safetensors
echo "done: $out"
