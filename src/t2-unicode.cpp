// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
//
// t2_is_cj_char and t2_is_cj_script are derived from transformers' CohereAsrV2Processor
// (src/transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py), modified for this project.
//   Copyright 2026 Cohere and the HuggingFace Inc. team. All rights reserved.
//   Licensed under the Apache License, Version 2.0.

#include "t2-unicode.h"

#define UTF8PROC_STATIC
#include "utf8proc.h"

#include <cstdlib>

size_t t2_utf8_len(unsigned char c) {
    if (c < 0x80) {
        return 1;
    }
    if ((c & 0xE0) == 0xC0) {
        return 2;
    }
    if ((c & 0xF0) == 0xE0) {
        return 3;
    }
    if ((c & 0xF8) == 0xF0) {
        return 4;
    }
    return 1;
}

std::vector<uint32_t> t2_utf8_to_cps(const std::string & s) {
    std::vector<uint32_t> cps;
    cps.reserve(s.size());
    const auto * p = (const utf8proc_uint8_t *) s.data();
    utf8proc_ssize_t left = (utf8proc_ssize_t) s.size();
    while (left > 0) {
        utf8proc_int32_t cp = 0;
        utf8proc_ssize_t n  = utf8proc_iterate(p, left, &cp);
        if (n <= 0) {
            cps.push_back(0xFFFD);
            n = 1;
        } else {
            cps.push_back((uint32_t) cp);
        }
        p += n;
        left -= n;
    }
    return cps;
}

void t2_append_utf8(std::string & out, uint32_t cp) {
    utf8proc_uint8_t buf[4];
    utf8proc_ssize_t n = utf8proc_encode_char((utf8proc_int32_t) cp, buf);
    out.append((const char *) buf, (size_t) n);
}

std::string t2_cps_to_utf8(const std::vector<uint32_t> & cps) {
    std::string s;
    s.reserve(cps.size());
    for (uint32_t cp : cps) {
        t2_append_utf8(s, cp);
    }
    return s;
}

bool t2_utf8_valid(const std::string & s) {
    const auto * p = (const utf8proc_uint8_t *) s.data();
    utf8proc_ssize_t left = (utf8proc_ssize_t) s.size();
    while (left > 0) {
        utf8proc_int32_t cp = 0;
        utf8proc_ssize_t n  = utf8proc_iterate(p, left, &cp);
        if (n <= 0) {
            return false;
        }
        p += n;
        left -= n;
    }
    return true;
}

static std::string utf8proc_apply(const std::string & s, int options) {
    utf8proc_uint8_t * out = nullptr;
    utf8proc_ssize_t n = utf8proc_map((const utf8proc_uint8_t *) s.data(), (utf8proc_ssize_t) s.size(), &out,
                                      (utf8proc_option_t) options);
    if (n < 0 || !out) {
        return s;
    }
    std::string r((const char *) out, (size_t) n);
    free(out);
    return r;
}

std::string t2_nfkc_casefold(const std::string & s) {
    // NFKC first, then full case folding on its own (as Python's str.casefold, without recomposing)
    std::string nfkc = utf8proc_apply(s, UTF8PROC_STABLE | UTF8PROC_COMPOSE | UTF8PROC_COMPAT);
    std::string out;
    out.reserve(nfkc.size());
    for (uint32_t cp : t2_utf8_to_cps(nfkc)) {
        utf8proc_int32_t dst[8];
        int last_boundclass = 0;
        utf8proc_ssize_t n = utf8proc_decompose_char((utf8proc_int32_t) cp, dst, 8, UTF8PROC_CASEFOLD, &last_boundclass);
        if (n <= 0 || n > 8) {
            t2_append_utf8(out, cp);
            continue;
        }
        for (utf8proc_ssize_t i = 0; i < n; ++i) {
            t2_append_utf8(out, (uint32_t) dst[i]);
        }
    }
    return out;
}

t2_ucat t2_unicode_category(uint32_t cp) {
    switch (utf8proc_category((utf8proc_int32_t) cp)) {
        case UTF8PROC_CATEGORY_LU:
        case UTF8PROC_CATEGORY_LL:
        case UTF8PROC_CATEGORY_LT:
        case UTF8PROC_CATEGORY_LM:
        case UTF8PROC_CATEGORY_LO: return T2_UCAT_LETTER;
        case UTF8PROC_CATEGORY_MN:
        case UTF8PROC_CATEGORY_MC:
        case UTF8PROC_CATEGORY_ME: return T2_UCAT_MARK;
        case UTF8PROC_CATEGORY_ND: return T2_UCAT_NUMBER_DECIMAL;
        case UTF8PROC_CATEGORY_NL: return T2_UCAT_NUMBER_LETTER;
        case UTF8PROC_CATEGORY_NO: return T2_UCAT_NUMBER_OTHER;
        case UTF8PROC_CATEGORY_PC:
        case UTF8PROC_CATEGORY_PD:
        case UTF8PROC_CATEGORY_PS:
        case UTF8PROC_CATEGORY_PE:
        case UTF8PROC_CATEGORY_PI:
        case UTF8PROC_CATEGORY_PF:
        case UTF8PROC_CATEGORY_PO: return T2_UCAT_PUNCT;
        case UTF8PROC_CATEGORY_SM:
        case UTF8PROC_CATEGORY_SC:
        case UTF8PROC_CATEGORY_SK:
        case UTF8PROC_CATEGORY_SO: return T2_UCAT_SYMBOL;
        case UTF8PROC_CATEGORY_ZS:
        case UTF8PROC_CATEGORY_ZL:
        case UTF8PROC_CATEGORY_ZP: return T2_UCAT_SEPARATOR;
        case UTF8PROC_CATEGORY_CC:
        case UTF8PROC_CATEGORY_CF:
        case UTF8PROC_CATEGORY_CS:
        case UTF8PROC_CATEGORY_CO:
        case UTF8PROC_CATEGORY_CN: return T2_UCAT_CONTROL;
        default: return T2_UCAT_OTHER;
    }
}

bool t2_is_regex_space(uint32_t cp) {
    if ((cp >= 0x09 && cp <= 0x0D) || cp == 0x85) {
        return true;
    }
    return t2_unicode_category(cp) == T2_UCAT_SEPARATOR;
}

bool t2_is_white_space(uint32_t cp) {
    // the White_Space property
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F ||
           cp == 0x3000;
}

bool t2_is_py_space(uint32_t cp) {
    // White_Space plus the information separators U+001C..U+001F
    return t2_is_white_space(cp) || (cp >= 0x1C && cp <= 0x1F);
}

std::vector<std::pair<size_t, size_t>> t2_graphemes(const std::string & s) {
    std::vector<std::pair<size_t, size_t>> out;
    const auto * p = (const utf8proc_uint8_t *) s.data();
    const size_t n = s.size();
    size_t pos = 0, start = 0;
    utf8proc_int32_t prev = -1;
    utf8proc_int32_t state = 0;
    while (pos < n) {
        utf8proc_int32_t cp = 0;
        utf8proc_ssize_t len = utf8proc_iterate(p + pos, (utf8proc_ssize_t) (n - pos), &cp);
        if (len <= 0) {
            cp  = 0xFFFD;
            len = 1;
        }
        if (prev >= 0 && utf8proc_grapheme_break_stateful(prev, cp, &state)) {
            out.push_back({ start, pos });
            start = pos;
        }
        prev = cp;
        pos += (size_t) len;
    }
    if (pos > start) {
        out.push_back({ start, pos });
    }
    return out;
}

bool t2_is_cj_char(uint32_t c) {
    return (0x4E00 <= c && c <= 0x9FFF) || (0x3400 <= c && c <= 0x4DBF) || (0x20000 <= c && c <= 0x2A6DF) ||
           (0x2A700 <= c && c <= 0x2B73F) || (0x2B740 <= c && c <= 0x2B81F) || (0x2B820 <= c && c <= 0x2CEAF) ||
           (0xF900 <= c && c <= 0xFAFF) || (0x2F800 <= c && c <= 0x2FA1F) || (0x3040 <= c && c <= 0x30FF) ||
           (0x31F0 <= c && c <= 0x31FF) || (0xFF66 <= c && c <= 0xFF9F);
}

bool t2_is_cj_script(const std::string & text) {
    size_t letters = 0, cj = 0;
    for (uint32_t cp : t2_utf8_to_cps(text)) {
        if (t2_unicode_category(cp) == T2_UCAT_LETTER) {
            ++letters;
            cj += t2_is_cj_char(cp) ? 1 : 0;
        }
    }
    return 2 * cj > letters;
}
