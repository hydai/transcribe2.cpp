// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
// BPE tokenizers of Cohere Transcribe 2 (SentencePiece-style pieces with byte fallback)
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

enum t2_token_type {
    T2_TOKEN_NORMAL  = 1,
    T2_TOKEN_UNKNOWN = 2,
    T2_TOKEN_CONTROL = 3,
    T2_TOKEN_UNUSED  = 5,
    T2_TOKEN_BYTE    = 6,
};

struct t2_bpe {
    std::vector<std::string> tokens;
    std::vector<int32_t>     types;
    std::unordered_map<std::string, int32_t> token_to_id;
    std::unordered_map<std::string, int32_t> merge_rank; // "left right" -> rank
    int32_t unk_id = 0;
    int32_t byte_id[256];                                // <0xXX> token ids (-1 if missing)

    void build(); // fill token_to_id / byte_id after tokens / types are set

    // HF tokenizers' BPE model (byte_fallback, fuse_unk) on one pre-normalized "word"
    void encode_word(const std::string & word, std::vector<int32_t> & out) const;
};

// SentencePiece precompiled charsmap normalizer (darts-clone double array + replacement strings)
struct t2_charsmap {
    std::vector<uint32_t> trie;
    std::string           normalized;

    bool load(const uint8_t * data, size_t size);
    bool empty() const { return trie.empty(); }
    // longest... (as HF: first) prefix match of `s` (length n); returns the replacement or nullptr
    const char * transform(const char * s, size_t n, size_t & match_len) const;
    // HF tokenizers' `Precompiled` normalizer (grapheme-wise)
    std::string normalize(const std::string & s) const;
};

struct t2_vocab {
    t2_bpe      main;  // decoder vocabulary
    t2_bpe      align; // CTC classes of the word timestamp head
    t2_charsmap charsmap;

    int32_t eos_id           = 3;
    int32_t bos_id           = 4;
    int32_t pad_id           = 2;
    int32_t unk_id           = 0;
    int32_t decoder_start_id = 13764; // "▁"
    int32_t blank_id         = 14964; // CTC blank ("▁" of the alignment vocabulary)

    int32_t token_id(const std::string & s) const; // -1 if unknown

    // decode like processor.decode(..., skip_special_tokens): pieces -> text, stripped
    std::string decode(const std::vector<int32_t> & ids, bool skip_special = true) const;
    // convert_tokens_to_string([piece]) (no outer strip)
    std::string piece_to_string(const std::string & piece) const;
    std::string pieces_to_string(const std::vector<std::string> & pieces) const;
    static bool is_byte_piece(const std::string & piece);

    // main tokenizer: normalize + BPE ("tokenize")
    std::vector<int32_t> tokenize(const std::string & text) const;
    // main normalizer: charsmap, prepend "▁", spaces -> "▁"
    std::string normalize_main(const std::string & text) const;

    // alignment tokenizer: CTC labels of one word (NFKC + casefold are applied by the caller)
    std::vector<int32_t> encode_align(const std::string & word) const;
    std::string          normalize_align(const std::string & text) const;
};

// Python's str.strip()
std::string t2_strip(const std::string & s);
