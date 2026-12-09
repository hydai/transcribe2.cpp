#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 AND ISC
# Copyright 2026 The transcribe2.cpp Authors
#
# hertz_to_mel_slaney, mel_to_hertz_slaney and mel_filter_bank_slaney are copied from transformers'
# audio_utils.py (hertz_to_mel, mel_to_hertz, mel_filter_bank), itself adapted from librosa, and
# reduced to the slaney scale / normalization.
#   Copyright 2023 The HuggingFace Inc. team and the librosa & torchaudio authors.
#   Licensed under the Apache License, Version 2.0.
#   librosa: Copyright (c) 2013--2026, librosa development team. Licensed under the ISC License;
#   see THIRD_PARTY_NOTICES.md for the full text.
"""
Convert a Cohere Transcribe 2 checkpoint (Hugging Face layout:
`CohereLabs/cohere-transcribe-2.0` or `CohereLabs/cohere-transcribe-2.0-nano`)
into a single GGUF file for transcribe2.cpp.

    python scripts/convert-hf-to-gguf.py models/cohere-transcribe-2.0-nano \
        --outtype f16 -o models/cohere-transcribe-2.0-nano-f16.gguf

Only numpy, safetensors-free parsing and the `gguf` package are needed
(torch is used, if installed, only to compute the STFT window bit-exactly
as `torch.hann_window`).

What the converter does besides copying weights:
  * renames the original (NeMo-style) tensor names to short ggml-style names
  * squeezes 1x1 convolutions into plain matrices
  * folds the inference-mode BatchNorm of every conformer conv module into its
    depthwise convolution (weight and bias)
  * rearranges the alignment-head 1D conv kernels tap-major ([K][out][in])
  * stores the mel filterbank and STFT window used by the feature extractor
  * stores both tokenizers (vocab, token types, BPE merges) and the
    SentencePiece precompiled normalization charsmap
"""

import argparse
import base64
import json
import math
import os
import re
import struct
import sys

import numpy as np

try:
    import gguf
except ImportError:  # pragma: no cover
    sys.exit("the `gguf` package is required: pip install gguf")

ARCH = "cohere_asr_v2"
# bump when the tensor layout changes (checked by transcribe2.cpp)
FORMAT_VERSION = 2
kv_format_key = f"{ARCH}.t2.format_version"

# ---------------------------------------------------------------------------
# safetensors reading (BF16 aware, without torch)
# ---------------------------------------------------------------------------

_ST_DTYPES = {
    "F32": np.float32,
    "F16": np.float16,
    "BF16": np.uint16,
    "I64": np.int64,
    "I32": np.int32,
    "F64": np.float64,
}


class SafeTensors:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
        self.metadata = self.header.pop("__metadata__", {}) or {}
        self.data_offset = 8 + n
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def keys(self):
        return list(self.header.keys())

    def get(self, name) -> np.ndarray:
        info = self.header[name]
        dtype = info["dtype"]
        start, end = info["data_offsets"]
        raw = self.mm[self.data_offset + start : self.data_offset + end]
        arr = np.frombuffer(raw, dtype=_ST_DTYPES[dtype]).reshape(info["shape"])
        if dtype == "BF16":
            arr = (arr.astype(np.uint32) << 16).view(np.float32)
        return np.array(arr)  # own the memory


# ---------------------------------------------------------------------------
# feature-extractor constants (bit-exact with transformers' audio_utils)
# ---------------------------------------------------------------------------


def hertz_to_mel_slaney(freq):
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = 27.0 / np.log(6.4)
    mels = 3.0 * freq / 200.0
    if isinstance(freq, np.ndarray):
        log_region = freq >= min_log_hertz
        mels[log_region] = min_log_mel + np.log(freq[log_region] / min_log_hertz) * logstep
    elif freq >= min_log_hertz:
        mels = min_log_mel + np.log(freq / min_log_hertz) * logstep
    return mels


def mel_to_hertz_slaney(mels):
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    freq = 200.0 * mels / 3.0
    if isinstance(mels, np.ndarray):
        log_region = mels >= min_log_mel
        freq[log_region] = min_log_hertz * np.exp(logstep * (mels[log_region] - min_log_mel))
    elif mels >= min_log_mel:
        freq = min_log_hertz * np.exp(logstep * (mels - min_log_mel))
    return freq


def mel_filter_bank_slaney(num_frequency_bins, num_mel_filters, min_frequency, max_frequency, sampling_rate):
    """transformers.audio_utils.mel_filter_bank(norm='slaney', mel_scale='slaney', dtype=float32)"""
    mel_min = hertz_to_mel_slaney(min_frequency)
    mel_max = hertz_to_mel_slaney(max_frequency)
    mel_freqs = np.linspace(mel_min, mel_max, num_mel_filters + 2)
    filter_freqs = mel_to_hertz_slaney(mel_freqs)
    fft_freqs = np.linspace(0, sampling_rate // 2, num_frequency_bins)
    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    mel_filters = np.maximum(np.zeros(1), np.minimum(down_slopes, up_slopes)).astype(np.float32, copy=False)
    enorm = 2.0 / (filter_freqs[2 : num_mel_filters + 2] - filter_freqs[:num_mel_filters])
    mel_filters *= np.expand_dims(enorm, 0)
    return mel_filters  # (num_frequency_bins, num_mel_filters)


def hann_window_symmetric(n):
    """torch.hann_window(n, periodic=False) in float32."""
    try:
        import torch

        return torch.hann_window(n, periodic=False, dtype=torch.float32).numpy()
    except Exception:
        k = np.arange(n, dtype=np.float32)
        return (np.cos(k * np.float32(2.0 * math.pi / (n - 1))) * np.float32(-0.5) + np.float32(0.5)).astype(
            np.float32
        )


# ---------------------------------------------------------------------------
# tokenizer helpers
# ---------------------------------------------------------------------------

TOKEN_TYPE_NORMAL = 1
TOKEN_TYPE_UNKNOWN = 2
TOKEN_TYPE_CONTROL = 3
TOKEN_TYPE_UNUSED = 5
TOKEN_TYPE_BYTE = 6


def load_tokenizer(path):
    with open(path, encoding="utf-8") as f:
        tok = json.load(f)
    model = tok["model"]
    if model["type"] != "BPE":
        raise ValueError(f"{path}: expected a BPE tokenizer, got {model['type']}")
    vocab = model["vocab"]
    n = max(vocab.values()) + 1
    tokens = [None] * n
    for piece, idx in vocab.items():
        tokens[idx] = piece
    # the alignment (CTC) vocabulary has holes: classes no text maps to
    unused = {i for i, t in enumerate(tokens) if t is None}
    for i in unused:
        tokens[i] = f"<unused_{i}>"
    special = {t["id"] for t in tok.get("added_tokens", []) if t.get("special")}
    types = []
    for i, t in enumerate(tokens):
        if i in unused:
            types.append(TOKEN_TYPE_UNUSED)
        elif t == model.get("unk_token"):
            types.append(TOKEN_TYPE_UNKNOWN)
        elif i in special:
            types.append(TOKEN_TYPE_CONTROL)
        elif re.fullmatch(r"<0x[0-9A-F]{2}>", t):
            types.append(TOKEN_TYPE_BYTE)
        else:
            types.append(TOKEN_TYPE_NORMAL)
    merges = []
    for m in model["merges"]:
        a, b = (m if isinstance(m, list) else m.split(" "))
        if " " in a or " " in b:
            raise ValueError("merge with a space cannot be serialized")
        merges.append(f"{a} {b}")
    charsmap = None
    norm = tok.get("normalizer") or {}
    for n_ in norm.get("normalizers", [norm]):
        if n_.get("type") == "Precompiled":
            charsmap = base64.b64decode(n_["precompiled_charsmap"])
    return tokens, types, merges, charsmap, tok


# ---------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------


def fold_batchnorm(dw_w, dw_b, gamma, beta, mean, var, eps=1e-5):
    """BN(conv(x) + b) == conv'(x) + b'  for an inference-mode BatchNorm."""
    dw_w = dw_w.astype(np.float64)
    s = gamma.astype(np.float64) / np.sqrt(var.astype(np.float64) + eps)
    w = dw_w * s[:, None, None]
    b = dw_b.astype(np.float64) * s + beta.astype(np.float64) - mean.astype(np.float64) * s
    return w.astype(np.float32), b.astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", help="directory with config.json, model.safetensors, tokenizer.json, ...")
    ap.add_argument("-o", "--outfile", help="output GGUF path")
    ap.add_argument(
        "--outtype",
        default="f16",
        choices=["f32", "f16", "bf16", "q8_0"],
        help="type of the large weight matrices (norms, biases and conv kernels stay f32)",
    )
    args = ap.parse_args()

    d = args.model_dir
    with open(os.path.join(d, "config.json")) as f:
        cfg = json.load(f)
    with open(os.path.join(d, "processor_config.json")) as f:
        pcfg = json.load(f)
    gen_cfg = {}
    if os.path.exists(os.path.join(d, "generation_config.json")):
        with open(os.path.join(d, "generation_config.json")) as f:
            gen_cfg = json.load(f)

    if cfg.get("model_type") != ARCH:
        sys.exit(f"unsupported model_type {cfg.get('model_type')!r}, expected {ARCH!r}")

    ecfg = cfg["encoder_config"]
    dcfg = cfg["decoder_config"]
    acfg = cfg["alignment_head_config"]
    fcfg = pcfg["feature_extractor"]

    name = os.path.basename(os.path.normpath(d))
    outfile = args.outfile or os.path.join(os.path.dirname(os.path.normpath(d)), f"{name}-{args.outtype}.gguf")

    st = SafeTensors(os.path.join(d, "model.safetensors"))
    remaining = set(st.keys())

    def take(key):
        remaining.discard(key)
        return st.get(key)

    big_qtype = {
        "f32": gguf.GGMLQuantizationType.F32,
        "f16": gguf.GGMLQuantizationType.F16,
        "bf16": gguf.GGMLQuantizationType.BF16,
        "q8_0": gguf.GGMLQuantizationType.Q8_0,
    }[args.outtype]
    ftype = {
        "f32": gguf.LlamaFileType.ALL_F32,
        "f16": gguf.LlamaFileType.MOSTLY_F16,
        "bf16": gguf.LlamaFileType.MOSTLY_BF16,
        "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0,
    }[args.outtype]

    w = gguf.GGUFWriter(outfile, ARCH)
    n_params = 0
    type_counts = {}

    def add(name_, arr, big=False):
        nonlocal n_params
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        n_params += arr.size
        qt = gguf.GGMLQuantizationType.F32
        if big and arr.ndim == 2:
            qt = big_qtype
            if qt == gguf.GGMLQuantizationType.Q8_0 and arr.shape[-1] % 32 != 0:
                qt = gguf.GGMLQuantizationType.F16
            if qt == gguf.GGMLQuantizationType.F16 and np.abs(arr).max() > 65000:
                print(f"warning: {name_} exceeds the f16 range, keeping it f32")
                qt = gguf.GGMLQuantizationType.F32
        if qt == gguf.GGMLQuantizationType.F32:
            w.add_tensor(name_, arr)
        elif qt == gguf.GGMLQuantizationType.F16:
            w.add_tensor(name_, arr.astype(np.float16))
        else:
            data = gguf.quants.quantize(arr, qt)
            w.add_tensor(name_, data, raw_shape=data.shape, raw_dtype=qt)
        type_counts[qt.name] = type_counts.get(qt.name, 0) + 1

    # ---------------- hyperparameters ----------------
    d_enc = ecfg["hidden_size"]
    n_enc_layers = ecfg["num_hidden_layers"]
    n_enc_heads = ecfg["num_attention_heads"]
    enc_head_dim = ecfg.get("head_dim") or d_enc // n_enc_heads
    d_dec = dcfg["hidden_size"]
    n_dec_layers = dcfg["num_hidden_layers"]

    w.add_name(name)
    w.add_uint32(kv_format_key, FORMAT_VERSION)
    w.add_file_type(ftype)
    w.add_description("Cohere Transcribe 2 (cohere_asr_v2) converted for transcribe2.cpp")
    kv = lambda k: f"{ARCH}.{k}"  # noqa: E731

    w.add_uint32(kv("encoder.embedding_length"), d_enc)
    w.add_uint32(kv("encoder.block_count"), n_enc_layers)
    w.add_uint32(kv("encoder.attention.head_count"), n_enc_heads)
    w.add_uint32(kv("encoder.attention.head_dim"), enc_head_dim)
    w.add_uint32(kv("encoder.feed_forward_length"), ecfg["intermediate_size"])
    w.add_uint32(kv("encoder.conv_kernel_size"), ecfg["conv_kernel_size"])
    w.add_uint32(kv("encoder.subsampling_factor"), ecfg["subsampling_factor"])
    w.add_uint32(kv("encoder.subsampling_channels"), ecfg["subsampling_conv_channels"])
    w.add_uint32(kv("encoder.subsampling_kernel_size"), ecfg["subsampling_conv_kernel_size"])
    w.add_uint32(kv("encoder.subsampling_stride"), ecfg["subsampling_conv_stride"])
    w.add_uint32(kv("encoder.num_mel_bins"), ecfg["num_mel_bins"])
    w.add_float32(kv("encoder.rms_norm_eps"), ecfg["rms_norm_eps"])
    w.add_float32(kv("encoder.rope_theta"), ecfg["rope_parameters"]["rope_theta"])
    w.add_float32(kv("encoder.ffn_residual_scale"), ecfg.get("feed_forward_residual_scale", 0.5))

    w.add_uint32(kv("decoder.embedding_length"), d_dec)
    w.add_uint32(kv("decoder.block_count"), n_dec_layers)
    w.add_uint32(kv("decoder.attention.head_count"), dcfg["num_attention_heads"])
    w.add_uint32(kv("decoder.attention.head_count_kv"), dcfg["num_key_value_heads"])
    w.add_uint32(kv("decoder.attention.head_dim"), dcfg["head_dim"])
    w.add_uint32(kv("decoder.feed_forward_length"), dcfg["intermediate_size"])
    w.add_float32(kv("decoder.rms_norm_eps"), dcfg["rms_norm_eps"])
    w.add_float32(kv("decoder.rope_theta"), dcfg["rope_parameters"]["rope_theta"])
    w.add_uint32(kv("decoder.context_length"), dcfg["max_position_embeddings"])
    w.add_uint32(kv("decoder.max_length"), gen_cfg.get("max_length", 512))
    w.add_uint32(kv("vocab_size"), cfg["vocab_size"])

    w.add_uint32(kv("align.word_timestamp_layer"), acfg["word_timestamp_layer"])
    w.add_uint32(kv("align.word_boundary_layer"), acfg["word_boundary_layer"])
    w.add_uint32(kv("align.vocab_size"), acfg["vocab_size"])
    w.add_uint32(kv("align.hidden_size"), acfg["hidden_size"])
    w.add_uint32(kv("align.kernel_size"), acfg["kernel_size"])
    w.add_array(kv("align.dilations"), [int(x) for x in acfg["word_boundary_dilations"]])
    w.add_float32(kv("align.group_norm_eps"), 1e-5)
    w.add_uint32(kv("align.window_frames"), pcfg.get("word_boundary_window_frames", 48))
    w.add_float32(kv("align.penalty"), pcfg.get("word_boundary_penalty", 0.05))
    w.add_uint32(kv("align.min_duration_frames"), pcfg.get("word_boundary_min_duration_frames", 6))

    sr = fcfg["sampling_rate"]
    n_fft = fcfg["n_fft"]
    w.add_uint32(kv("audio.sample_rate"), sr)
    w.add_uint32(kv("audio.n_fft"), n_fft)
    w.add_uint32(kv("audio.win_length"), fcfg["win_length"])
    w.add_uint32(kv("audio.hop_length"), fcfg["hop_length"])
    w.add_float32(kv("audio.preemphasis"), fcfg["preemphasis"])
    w.add_float32(kv("audio.dither"), fcfg["dither"])
    w.add_float32(kv("audio.max_clip_s"), fcfg["max_audio_clip_s"])
    w.add_float32(kv("audio.overlap_chunk_s"), fcfg["overlap_chunk_second"])
    w.add_uint32(kv("audio.min_energy_window_samples"), fcfg.get("min_energy_window_samples", 1600))
    w.add_float32(kv("audio.log_zero_guard"), 2.0**-24)
    w.add_float32(kv("audio.norm_eps"), 1e-5)

    languages = pcfg["prompt_slots"]["language"]["values"]
    w.add_array(kv("languages"), languages)

    # ---------------- tokenizers ----------------
    tokens, types, merges, charsmap, tok_json = load_tokenizer(os.path.join(d, "tokenizer.json"))
    if len(tokens) != cfg["vocab_size"]:
        sys.exit(f"tokenizer has {len(tokens)} tokens, config says {cfg['vocab_size']}")
    w.add_tokenizer_model("cohere_bpe")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_merges(merges)
    w.add_bos_token_id(cfg["bos_token_id"])
    w.add_eos_token_id(cfg["eos_token_id"])
    w.add_pad_token_id(cfg["pad_token_id"])
    w.add_unk_token_id(tokens.index("<unk>"))
    w.add_uint32("tokenizer.ggml.decoder_start_token_id", cfg["decoder_start_token_id"])
    if charsmap is None:
        sys.exit("tokenizer.json has no Precompiled normalizer")
    w.add_array("tokenizer.ggml.precompiled_charsmap", charsmap)  # bytes -> UINT8 array

    a_tokens, a_types, a_merges, a_charsmap, _ = load_tokenizer(
        os.path.join(d, "alignment_tokenizer", "tokenizer.json")
    )
    if a_charsmap != charsmap:
        sys.exit("the alignment tokenizer's charsmap differs from the main one (unsupported)")
    if len(a_tokens) != acfg["vocab_size"]:
        sys.exit(f"alignment tokenizer has {len(a_tokens)} tokens, config says {acfg['vocab_size']}")
    w.add_array("tokenizer.align.tokens", a_tokens)
    w.add_array("tokenizer.align.token_type", a_types)
    w.add_array("tokenizer.align.merges", a_merges)
    w.add_uint32("tokenizer.align.blank_id", a_tokens.index("\u2581"))

    # ---------------- feature extractor constants ----------------
    n_mels = fcfg["feature_size"]
    mel = mel_filter_bank_slaney(n_fft // 2 + 1, n_mels, 0.0, sr / 2, sr)  # (n_freq, n_mels)
    w.add_tensor("audio.mel_filters", np.ascontiguousarray(mel.T.astype(np.float32)))  # ggml [n_freq, n_mels]
    w.add_tensor("audio.window", hann_window_symmetric(fcfg["win_length"]).astype(np.float32))

    # ---------------- encoder ----------------
    p = "encoder.pre_encode."
    add("enc.sub.conv0.weight", take(p + "conv.0.weight"))
    add("enc.sub.conv0.bias", take(p + "conv.0.bias"))
    # depthwise kernels (C, 1, KH, KW) stored channel-fastest (KH, KW, C) == ggml [C, KW, KH], the layout
    # ggml_conv_2d_dw_direct needs for channel-contiguous (CWHN) inputs
    dw = lambda t: np.transpose(t[:, 0, :, :], (1, 2, 0))  # noqa: E731
    add("enc.sub.dw1.weight", dw(take(p + "conv.2.weight")))
    add("enc.sub.dw1.bias", take(p + "conv.2.bias"))
    add("enc.sub.pw1.weight", take(p + "conv.3.weight")[:, :, 0, 0])
    add("enc.sub.pw1.bias", take(p + "conv.3.bias"))
    add("enc.sub.dw2.weight", dw(take(p + "conv.5.weight")))
    add("enc.sub.dw2.bias", take(p + "conv.5.bias"))
    add("enc.sub.pw2.weight", take(p + "conv.6.weight")[:, :, 0, 0])
    add("enc.sub.pw2.bias", take(p + "conv.6.bias"))
    add("enc.sub.out.weight", take(p + "out.weight"), big=True)
    add("enc.sub.out.bias", take(p + "out.bias"))

    for i in range(n_enc_layers):
        s = f"encoder.layers.{i}."
        o = f"enc.blk.{i}."
        for ff in ("1", "2"):
            f = f"feed_forward{ff}."
            add(o + f"ffn{ff}_norm.weight", take(s + f"norm_feed_forward{ff}.weight"))
            # gate and up fused: one matmul, then SwiGLU on the two halves
            add(o + f"ffn{ff}.gate_up.weight",
                np.concatenate([take(s + f + "gate_proj.weight"), take(s + f + "up_proj.weight")]), big=True)
            add(o + f"ffn{ff}.gate_up.bias",
                np.concatenate([take(s + f + "gate_proj.bias"), take(s + f + "up_proj.bias")]))
            add(o + f"ffn{ff}.down.weight", take(s + f + "down_proj.weight"), big=True)
            add(o + f"ffn{ff}.down.bias", take(s + f + "down_proj.bias"))
        add(o + "attn_norm.weight", take(s + "norm_self_att.weight"))
        add(o + "attn.qkv.weight", np.concatenate([take(s + f"self_attn.linear_{x}.weight") for x in "qkv"]), big=True)
        add(o + "attn.o.weight", take(s + "self_attn.linear_out.weight"), big=True)
        add(o + "attn.o.bias", take(s + "self_attn.linear_out.bias"))
        add(o + "attn.q_norm.weight", take(s + "self_attn.q_norm.weight"))
        add(o + "attn.k_norm.weight", take(s + "self_attn.k_norm.weight"))
        add(o + "conv_norm.weight", take(s + "norm_conv.weight"))
        add(o + "conv.pw1.weight", take(s + "conv.pointwise_conv1.weight")[:, :, 0], big=True)
        add(o + "conv.pw1.bias", take(s + "conv.pointwise_conv1.bias"))
        dw_w, dw_b = fold_batchnorm(
            take(s + "conv.depthwise_conv.weight"),
            take(s + "conv.depthwise_conv.bias"),
            take(s + "conv.batch_norm.weight"),
            take(s + "conv.batch_norm.bias"),
            take(s + "conv.batch_norm.running_mean"),
            take(s + "conv.batch_norm.running_var"),
        )
        remaining.discard(s + "conv.batch_norm.num_batches_tracked")
        add(o + "conv.dw.weight", dw_w[:, 0, :])  # (D, K) -> ggml [K, D]
        add(o + "conv.dw.bias", dw_b)
        add(o + "conv.pw2.weight", take(s + "conv.pointwise_conv2.weight")[:, :, 0], big=True)
        add(o + "conv.pw2.bias", take(s + "conv.pointwise_conv2.bias"))
    add("enc.out_norm.weight", take("encoder.final_norm.weight"))

    # ---------------- projector + decoder ----------------
    p = "transf_decoder._decoder."
    add("proj.weight", take(p + "encoder_bridge.weight"), big=True)
    add("dec.tok_embd.weight", take(p + "embedding.token_embedding.weight"), big=True)
    add("dec.out_norm.weight", take(p + "final_norm.weight"))
    for i in range(n_dec_layers):
        s = f"{p}layers.{i}."
        o = f"dec.blk.{i}."
        add(o + "attn_norm.weight", take(s + "self_norm.weight"))
        add(o + "cross_norm.weight", take(s + "cross_norm.weight"))
        add(o + "ffn_norm.weight", take(s + "ffn_norm.weight"))
        a = s + "self_attention."
        add(o + "attn.qkv.weight", np.concatenate([take(a + f"{x}_proj.weight") for x in "qkv"]), big=True)
        add(o + "attn.o.weight", take(a + "o_proj.weight"), big=True)
        add(o + "attn.q_norm.weight", take(a + "q_norm.weight"))
        add(o + "attn.k_norm.weight", take(a + "k_norm.weight"))
        c = s + "cross_attention."
        add(o + "cross.q.weight", take(c + "q_proj.weight"), big=True)
        add(o + "cross.kv.weight", np.concatenate([take(c + "k_proj.weight"), take(c + "v_proj.weight")]), big=True)
        add(o + "cross.o.weight", take(c + "o_proj.weight"), big=True)
        add(o + "cross.q_norm.weight", take(c + "q_norm.weight"))
        add(o + "cross.k_norm.weight", take(c + "k_norm.weight"))
        add(o + "ffn.gate_up.weight",
            np.concatenate([take(s + "ffn.gate_proj.weight"), take(s + "ffn.up_proj.weight")]), big=True)
        add(o + "ffn.down.weight", take(s + "ffn.down_proj.weight"), big=True)

    # ---------------- alignment heads ----------------
    L = acfg["word_timestamp_layer"]
    add("align.ctc.weight", take(f"aux_ctc.heads.{L}.net.1.weight")[:, :, 0], big=True)
    add("align.ctc.bias", take(f"aux_ctc.heads.{L}.net.1.bias"))
    b = "aux_ctc.boundary_head."
    add("align.enc_proj.weight", take(b + "enc_proj.weight"))
    add("align.enc_proj.bias", take(b + "enc_proj.bias"))
    add("align.subframe", take(b + "sub"))
    # Conv1d kernels (out, in, K) -> tap-major (K, out, in) == ggml [in, out, K]
    add("align.mel_proj.weight", np.transpose(take(b + "mel_proj.weight"), (2, 0, 1)))
    add("align.mel_proj.bias", take(b + "mel_proj.bias"))
    for j in range(len(acfg["word_boundary_dilations"])):
        s = f"{b}blocks.{j}."
        o = f"align.blk.{j}."
        add(o + "norm.weight", take(s + "norm.weight"))
        add(o + "norm.bias", take(s + "norm.bias"))
        add(o + "conv.weight", np.transpose(take(s + "conv.weight"), (2, 0, 1)))
        add(o + "conv.bias", take(s + "conv.bias"))
        add(o + "pw.weight", take(s + "pw.weight")[:, :, 0])
        add(o + "pw.bias", take(s + "pw.bias"))
    add("align.out.weight", take(b + "out.weight")[:, :, 0])
    add("align.out.bias", take(b + "out.bias"))

    # the featurizer constants in the checkpoint are not used (recomputed above, as transformers does)
    for k in list(remaining):
        if k.startswith("preprocessor."):
            remaining.discard(k)
    if remaining:
        sys.exit(f"unconverted tensors: {sorted(remaining)[:20]} ...")

    print(f"writing {outfile}: {n_params / 1e6:.1f}M params, tensor types {type_counts}")
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    print(f"done: {os.path.getsize(outfile) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
