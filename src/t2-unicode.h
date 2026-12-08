// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
// Unicode helpers (backed by utf8proc)
#pragma once

#include <cstdint>
#include <string>
#include <vector>

std::vector<uint32_t> t2_utf8_to_cps(const std::string & s);
std::string           t2_cps_to_utf8(const std::vector<uint32_t> & cps);
void                  t2_append_utf8(std::string & out, uint32_t cp);
// byte length of the UTF-8 sequence starting with `c` (1 for invalid lead bytes)
size_t                t2_utf8_len(unsigned char c);
bool                  t2_utf8_valid(const std::string & s);

// Python: unicodedata.normalize("NFKC", s).casefold()
std::string t2_nfkc_casefold(const std::string & s);

enum t2_ucat {
    T2_UCAT_OTHER = 0,
    T2_UCAT_LETTER,
    T2_UCAT_MARK,
    T2_UCAT_NUMBER_DECIMAL, // Nd
    T2_UCAT_NUMBER_LETTER,  // Nl
    T2_UCAT_NUMBER_OTHER,   // No
    T2_UCAT_PUNCT,          // P*
    T2_UCAT_SYMBOL,         // S*
    T2_UCAT_SEPARATOR,      // Z*
    T2_UCAT_CONTROL,        // C* (Cc, Cf, Cs, Co, Cn)
};

t2_ucat t2_unicode_category(uint32_t cp);

// Oniguruma's \s (Unicode): \t \n \v \f \r, U+0085, and the Zs / Zl / Zp categories
bool t2_is_regex_space(uint32_t cp);
// Python's str.isspace()
bool t2_is_py_space(uint32_t cp);
// Rust's char::is_whitespace (White_Space property)
bool t2_is_white_space(uint32_t cp);

// extended grapheme clusters, as byte ranges of `s`
std::vector<std::pair<size_t, size_t>> t2_graphemes(const std::string & s);

// Chinese characters or kana (transformers' _is_chinese_or_japanese_char)
bool t2_is_cj_char(uint32_t cp);
// whether most letters of `text` are Chinese characters or kana
bool t2_is_cj_script(const std::string & text);
