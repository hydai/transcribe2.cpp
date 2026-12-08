// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
// Minimal JSON parser (enough for config.json, tokenizer.json and safetensors headers)
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace mjson {

struct value {
    enum kind_t { NUL, BOOL, NUMBER, STRING, ARRAY, OBJECT } kind = NUL;
    bool                                   b = false;
    double                                 num = 0.0;
    std::string                            str;
    std::vector<value>                     arr;
    std::vector<std::pair<std::string, value>> obj; // insertion order

    bool is_null() const { return kind == NUL; }
    bool is_array() const { return kind == ARRAY; }
    bool is_object() const { return kind == OBJECT; }
    bool is_string() const { return kind == STRING; }
    bool is_number() const { return kind == NUMBER; }

    const value * find(const std::string & k) const {
        for (const auto & kv : obj) {
            if (kv.first == k) {
                return &kv.second;
            }
        }
        return nullptr;
    }
    const value & at(const std::string & k) const {
        const value * v = find(k);
        if (!v) {
            throw std::runtime_error("missing JSON key: " + k);
        }
        return *v;
    }
    double      as_num() const { if (kind != NUMBER) throw std::runtime_error("JSON: expected a number"); return num; }
    int64_t     as_int() const { return (int64_t) as_num(); }
    const std::string & as_str() const { if (kind != STRING) throw std::runtime_error("JSON: expected a string"); return str; }
    bool        as_bool() const { if (kind != BOOL) throw std::runtime_error("JSON: expected a bool"); return b; }
};

class parser {
  public:
    parser(const char * s, size_t n) : p_(s), end_(s + n) {}

    value parse() {
        value v = parse_value();
        skip_ws();
        return v;
    }

  private:
    const char * p_;
    const char * end_;

    [[noreturn]] void fail(const char * what) { throw std::runtime_error(std::string("JSON parse error: ") + what); }

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) {
            ++p_;
        }
    }

    value parse_value() {
        skip_ws();
        if (p_ >= end_) {
            fail("unexpected end");
        }
        value v;
        switch (*p_) {
            case '{': parse_object(v); break;
            case '[': parse_array(v); break;
            case '"': v.kind = value::STRING; v.str = parse_string(); break;
            case 't': expect("true"); v.kind = value::BOOL; v.b = true; break;
            case 'f': expect("false"); v.kind = value::BOOL; v.b = false; break;
            case 'n': expect("null"); v.kind = value::NUL; break;
            default: parse_number(v); break;
        }
        return v;
    }

    void expect(const char * lit) {
        const size_t n = strlen(lit);
        if ((size_t) (end_ - p_) < n || strncmp(p_, lit, n) != 0) {
            fail("bad literal");
        }
        p_ += n;
    }

    void parse_number(value & v) {
        const char * s = p_;
        while (p_ < end_ && (strchr("+-0123456789.eE", *p_) != nullptr)) {
            ++p_;
        }
        if (s == p_) {
            fail("unexpected character");
        }
        v.kind = value::NUMBER;
        v.num  = strtod(std::string(s, p_).c_str(), nullptr);
    }

    static void put_utf8(std::string & out, uint32_t cp) {
        if (cp < 0x80) {
            out.push_back((char) cp);
        } else if (cp < 0x800) {
            out.push_back((char) (0xC0 | (cp >> 6)));
            out.push_back((char) (0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back((char) (0xE0 | (cp >> 12)));
            out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char) (0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char) (0xF0 | (cp >> 18)));
            out.push_back((char) (0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char) (0x80 | (cp & 0x3F)));
        }
    }

    uint32_t hex4() {
        if (end_ - p_ < 4) {
            fail("bad \\u escape");
        }
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = *p_++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t) (c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t) (c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t) (c - 'A' + 10);
            else fail("bad hex digit");
        }
        return v;
    }

    std::string parse_string() {
        ++p_; // opening quote
        std::string out;
        while (p_ < end_ && *p_ != '"') {
            char c = *p_++;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (p_ >= end_) {
                fail("bad escape");
            }
            c = *p_++;
            switch (c) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF && end_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
                        p_ += 2;
                        const uint32_t lo = hex4();
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    put_utf8(out, cp);
                    break;
                }
                default: fail("bad escape");
            }
        }
        if (p_ >= end_) {
            fail("unterminated string");
        }
        ++p_; // closing quote
        return out;
    }

    void parse_array(value & v) {
        v.kind = value::ARRAY;
        ++p_;
        skip_ws();
        if (p_ < end_ && *p_ == ']') {
            ++p_;
            return;
        }
        while (true) {
            v.arr.push_back(parse_value());
            skip_ws();
            if (p_ < end_ && *p_ == ',') {
                ++p_;
                continue;
            }
            if (p_ < end_ && *p_ == ']') {
                ++p_;
                return;
            }
            fail("expected , or ]");
        }
    }

    void parse_object(value & v) {
        v.kind = value::OBJECT;
        ++p_;
        skip_ws();
        if (p_ < end_ && *p_ == '}') {
            ++p_;
            return;
        }
        while (true) {
            skip_ws();
            if (p_ >= end_ || *p_ != '"') {
                fail("expected a key");
            }
            std::string k = parse_string();
            skip_ws();
            if (p_ >= end_ || *p_ != ':') {
                fail("expected :");
            }
            ++p_;
            v.obj.emplace_back(std::move(k), parse_value());
            skip_ws();
            if (p_ < end_ && *p_ == ',') {
                ++p_;
                continue;
            }
            if (p_ < end_ && *p_ == '}') {
                ++p_;
                return;
            }
            fail("expected , or }");
        }
    }
};

inline value parse(const std::string & s) {
    parser p(s.data(), s.size());
    return p.parse();
}

} // namespace mjson
