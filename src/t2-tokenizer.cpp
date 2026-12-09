// SPDX-License-Identifier: Apache-2.0 AND BSD-2-Clause
// Copyright 2026 The transcribe2.cpp Authors
//
// Portions of this file are derived from the following works and modified for this project:
//
// * The BPE model (byte fallback, fused unknowns, merge order), the Precompiled normalizer and the
//   ByteFallback / Strip decoders follow Hugging Face tokenizers (https://github.com/huggingface/tokenizers)
//   and the charsmap lookup follows spm_precompiled (https://github.com/huggingface/spm_precompiled).
//     Copyright The HuggingFace Inc. team.
//     Licensed under the Apache License, Version 2.0.
//
// * The double-array unit layout (has_leaf / value / label / offset) is that of darts-clone
//   (include/darts.h).
//     Copyright (c) 2008-2014, Susumu Yata. All rights reserved.
//     Licensed under the BSD 2-Clause License; see THIRD_PARTY_NOTICES.md for the full text.

#include "t2-tokenizer.h"

#include "t2-unicode.h"

#include <cstring>
#include <queue>

static const char * k_word_start = "\xE2\x96\x81"; // U+2581 "▁"

// ===========================================================================
// BPE
// ===========================================================================

void t2_bpe::build() {
    token_to_id.clear();
    token_to_id.reserve(tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (types[i] == T2_TOKEN_UNUSED) {
            continue;
        }
        token_to_id.emplace(tokens[i], (int32_t) i);
    }
    for (int b = 0; b < 256; ++b) {
        char buf[8];
        snprintf(buf, sizeof(buf), "<0x%02X>", b);
        auto it = token_to_id.find(buf);
        byte_id[b] = it == token_to_id.end() ? -1 : it->second;
    }
}

namespace {

struct bpe_symbol {
    int32_t id;
    int     prev;
    int     next;
    bool    alive;
};

struct bpe_merge {
    int     pos;
    int32_t rank;
    int32_t new_id;
    // max-heap: lowest rank first, then leftmost position
    bool operator<(const bpe_merge & o) const {
        if (rank != o.rank) {
            return rank > o.rank;
        }
        return pos > o.pos;
    }
};

} // namespace

void t2_bpe::encode_word(const std::string & w, std::vector<int32_t> & out) const {
    std::vector<bpe_symbol> sym;
    sym.reserve(w.size());

    // initial symbols: characters, byte fallback, fused unknowns (HF BPE::merge_word)
    int32_t unk_len = 0;
    auto push = [&](int32_t id) {
        const int idx = (int) sym.size();
        sym.push_back({ id, idx - 1, -1, true });
        if (idx > 0) {
            sym[idx - 1].next = idx;
        }
    };
    size_t i = 0;
    while (i < w.size()) {
        size_t len = t2_utf8_len((unsigned char) w[i]);
        if (i + len > w.size()) {
            len = w.size() - i;
        }
        const std::string ch = w.substr(i, len);
        auto it = token_to_id.find(ch);
        if (it != token_to_id.end()) {
            if (unk_len) {
                push(unk_id);
                unk_len = 0;
            }
            push(it->second);
        } else {
            bool all = true;
            for (unsigned char b : ch) {
                all = all && byte_id[b] >= 0;
            }
            if (all) {
                if (unk_len) {
                    push(unk_id);
                    unk_len = 0;
                }
                for (unsigned char b : ch) {
                    push(byte_id[b]);
                }
            } else {
                unk_len += (int32_t) len; // fuse_unk
            }
        }
        i += len;
    }
    if (unk_len) {
        push(unk_id);
    }

    auto find_merge = [&](int32_t a, int32_t b, int32_t & rank, int32_t & new_id) {
        const std::string & sa = tokens[a];
        const std::string & sb = tokens[b];
        std::string key;
        key.reserve(sa.size() + sb.size() + 1);
        key += sa;
        key += ' ';
        key += sb;
        auto it = merge_rank.find(key);
        if (it == merge_rank.end()) {
            return false;
        }
        auto jt = token_to_id.find(sa + sb);
        if (jt == token_to_id.end()) {
            return false;
        }
        rank   = it->second;
        new_id = jt->second;
        return true;
    };

    std::priority_queue<bpe_merge> queue;
    for (int k = 0; k + 1 < (int) sym.size(); ++k) {
        int32_t rank, new_id;
        if (find_merge(sym[k].id, sym[k + 1].id, rank, new_id)) {
            queue.push({ k, rank, new_id });
        }
    }
    while (!queue.empty()) {
        const bpe_merge top = queue.top();
        queue.pop();
        bpe_symbol & cur = sym[top.pos];
        if (!cur.alive || cur.next < 0) {
            continue;
        }
        bpe_symbol & right = sym[cur.next];
        int32_t rank, new_id;
        if (!find_merge(cur.id, right.id, rank, new_id) || new_id != top.new_id) {
            continue; // stale entry
        }
        cur.id      = new_id;
        right.alive = false;
        cur.next    = right.next;
        if (right.next >= 0) {
            sym[right.next].prev = top.pos;
        }
        if (cur.prev >= 0 && find_merge(sym[cur.prev].id, cur.id, rank, new_id)) {
            queue.push({ cur.prev, rank, new_id });
        }
        if (cur.next >= 0 && find_merge(cur.id, sym[cur.next].id, rank, new_id)) {
            queue.push({ top.pos, rank, new_id });
        }
    }
    for (const auto & s : sym) {
        if (s.alive) {
            out.push_back(s.id);
        }
    }
}

// ===========================================================================
// precompiled charsmap (sentencepiece normalizer, darts-clone double array)
// ===========================================================================

bool t2_charsmap::load(const uint8_t * data, size_t size) {
    trie.clear();
    normalized.clear();
    if (size < 4) {
        return false;
    }
    uint32_t trie_size;
    memcpy(&trie_size, data, 4);
    if (trie_size % 4 != 0 || 4 + (size_t) trie_size > size) {
        return false;
    }
    trie.resize(trie_size / 4);
    memcpy(trie.data(), data + 4, trie_size);
    normalized.assign((const char *) data + 4 + trie_size, size - 4 - trie_size);
    return true;
}

const char * t2_charsmap::transform(const char * s, size_t n, size_t & match_len) const {
    // spm_precompiled: common_prefix_search, first (shortest) result
    auto has_leaf = [](uint32_t u) { return ((u >> 8) & 1) == 1; };
    auto value    = [](uint32_t u) { return u & ((1u << 31) - 1); };
    auto label    = [](uint32_t u) { return u & ((1u << 31) | 0xFF); };
    auto offset   = [](uint32_t u) { return (u >> 10) << ((u & (1u << 9)) >> 6); };
    if (trie.empty()) {
        return nullptr;
    }
    size_t node = 0;
    uint32_t unit = trie[node];
    node ^= offset(unit);
    for (size_t i = 0; i < n; ++i) {
        const unsigned char c = (unsigned char) s[i];
        if (c == 0) {
            break;
        }
        node ^= c;
        if (node >= trie.size()) {
            return nullptr;
        }
        unit = trie[node];
        if (label(unit) != c) {
            return nullptr;
        }
        node ^= offset(unit);
        if (node >= trie.size()) {
            return nullptr;
        }
        if (has_leaf(unit)) {
            const uint32_t idx = value(trie[node]);
            if (idx >= normalized.size()) {
                return nullptr;
            }
            match_len = i + 1;
            return normalized.c_str() + idx; // null-terminated in the blob
        }
    }
    return nullptr;
}

std::string t2_charsmap::normalize(const std::string & s) const {
    if (empty()) {
        return s;
    }
    std::string out;
    out.reserve(s.size());
    for (const auto & g : t2_graphemes(s)) {
        const char * gs = s.data() + g.first;
        const size_t gl = g.second - g.first;
        size_t m = 0;
        if (gl < 6) {
            if (const char * r = transform(gs, gl, m)) {
                out += r; // the whole grapheme is replaced
                continue;
            }
        }
        size_t i = 0;
        while (i < gl) {
            size_t cl = t2_utf8_len((unsigned char) gs[i]);
            if (i + cl > gl) {
                cl = gl - i;
            }
            if (const char * r = transform(gs + i, cl, m)) {
                out += r;
            } else {
                out.append(gs + i, cl);
            }
            i += cl;
        }
    }
    return out;
}

// ===========================================================================
// vocabulary
// ===========================================================================

int32_t t2_vocab::token_id(const std::string & s) const {
    auto it = main.token_to_id.find(s);
    return it == main.token_to_id.end() ? -1 : it->second;
}

static void replace_all(std::string & s, const std::string & from, const std::string & to) {
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

static bool parse_byte_token(const std::string & t, uint8_t & b) {
    if (t.size() != 6 || t.compare(0, 3, "<0x") != 0 || t[5] != '>') {
        return false;
    }
    char hex[3] = { t[3], t[4], 0 };
    char * end = nullptr;
    long v = strtol(hex, &end, 16);
    if (*end != 0) {
        return false;
    }
    b = (uint8_t) v;
    return true;
}

// decoder chain: Replace("▁" -> " "), ByteFallback, Fuse, Strip(" ", 1, 0)
static std::string decode_pieces(const std::vector<std::string> & pieces) {
    std::string out;
    std::string bytes;
    auto flush = [&]() {
        if (bytes.empty()) {
            return;
        }
        if (t2_utf8_valid(bytes)) {
            out += bytes;
        } else {
            for (size_t i = 0; i < bytes.size(); ++i) {
                out += "\xEF\xBF\xBD"; // U+FFFD per byte
            }
        }
        bytes.clear();
    };
    for (std::string p : pieces) {
        replace_all(p, k_word_start, " ");
        uint8_t b;
        if (parse_byte_token(p, b)) {
            bytes.push_back((char) b);
            continue;
        }
        flush();
        out += p;
    }
    flush();
    if (!out.empty() && out[0] == ' ') {
        out.erase(0, 1);
    }
    return out;
}

std::string t2_strip(const std::string & s) {
    const auto cps = t2_utf8_to_cps(s);
    size_t b = 0, e = cps.size();
    while (b < e && t2_is_py_space(cps[b])) {
        ++b;
    }
    while (e > b && t2_is_py_space(cps[e - 1])) {
        --e;
    }
    if (b == 0 && e == cps.size()) {
        return s;
    }
    return t2_cps_to_utf8(std::vector<uint32_t>(cps.begin() + b, cps.begin() + e));
}

std::string t2_vocab::decode(const std::vector<int32_t> & ids, bool skip_special) const {
    std::vector<std::string> pieces;
    pieces.reserve(ids.size());
    for (int32_t id : ids) {
        if (id < 0 || id >= (int32_t) main.tokens.size()) {
            continue;
        }
        const int32_t type = main.types[id];
        if (skip_special && (type == T2_TOKEN_CONTROL || type == T2_TOKEN_UNKNOWN)) {
            continue;
        }
        pieces.push_back(main.tokens[id]);
    }
    return t2_strip(decode_pieces(pieces));
}

std::string t2_vocab::piece_to_string(const std::string & piece) const {
    return decode_pieces({ piece });
}

std::string t2_vocab::pieces_to_string(const std::vector<std::string> & pieces) const {
    return decode_pieces(pieces);
}

bool t2_vocab::is_byte_piece(const std::string & piece) {
    uint8_t b;
    return parse_byte_token(piece, b);
}

std::string t2_vocab::normalize_main(const std::string & text) const {
    std::string s = charsmap.normalize(text);
    if (!s.empty()) {
        s = std::string(k_word_start) + s;
    }
    replace_all(s, " ", k_word_start);
    return s;
}

std::vector<int32_t> t2_vocab::tokenize(const std::string & text) const {
    std::vector<int32_t> out;
    const std::string norm = normalize_main(text);
    if (!norm.empty()) {
        main.encode_word(norm, out);
    }
    return out;
}

std::string t2_vocab::normalize_align(const std::string & text) const {
    // 1. [\s\x{1C}-\x{1F}]+ -> " "
    std::vector<uint32_t> a;
    {
        const auto cps = t2_utf8_to_cps(text);
        bool in_space = false;
        for (uint32_t cp : cps) {
            const bool sp = t2_is_regex_space(cp) || (cp >= 0x1C && cp <= 0x1F);
            if (sp) {
                if (!in_space) {
                    a.push_back(' ');
                }
                in_space = true;
            } else {
                a.push_back(cp);
                in_space = false;
            }
        }
    }
    auto is_digit = [](uint32_t cp) {
        const t2_ucat c = t2_unicode_category(cp);
        return c == T2_UCAT_NUMBER_DECIMAL || c == T2_UCAT_NUMBER_OTHER;
    };
    // 2. Arabic decimal separator between digits -> "."
    for (size_t i = 1; i + 1 < a.size(); ++i) {
        if (a[i] == 0x066B && is_digit(a[i - 1]) && is_digit(a[i + 1])) {
            a[i] = '.';
        }
    }
    // 3. drop control / punctuation / symbol characters, and "." unless between two digits
    std::vector<uint32_t> b;
    b.reserve(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        const uint32_t cp = a[i];
        if (cp == '.') {
            const bool keep = i > 0 && i + 1 < a.size() && is_digit(a[i - 1]) && is_digit(a[i + 1]);
            if (keep) {
                b.push_back(cp);
            }
            continue;
        }
        const t2_ucat c = t2_unicode_category(cp);
        if (c == T2_UCAT_CONTROL || c == T2_UCAT_PUNCT || c == T2_UCAT_SYMBOL) {
            continue;
        }
        b.push_back(cp);
    }
    // 4. strip
    size_t s0 = 0, s1 = b.size();
    while (s0 < s1 && t2_is_white_space(b[s0])) {
        ++s0;
    }
    while (s1 > s0 && t2_is_white_space(b[s1 - 1])) {
        --s1;
    }
    std::string s = t2_cps_to_utf8(std::vector<uint32_t>(b.begin() + s0, b.begin() + s1));
    // 5. precompiled charsmap, 6. prepend "▁", 7. " " -> "▁"
    s = charsmap.normalize(s);
    if (!s.empty()) {
        s = std::string(k_word_start) + s;
    }
    replace_all(s, " ", k_word_start);
    return s;
}

std::vector<int32_t> t2_vocab::encode_align(const std::string & word) const {
    std::vector<int32_t> out;
    const std::string norm = normalize_align(word);
    if (!norm.empty()) {
        align.encode_word(norm, out);
    }
    return out;
}
