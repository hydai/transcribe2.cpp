// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
//
// transcribe2-stream: real-time transcription from the microphone, stdin or an audio file
//
//   transcribe2-stream -m model.gguf -l en                 microphone
//   transcribe2-stream -m model.gguf -l en talk.wav        a file, fed in real time
//   transcribe2-stream -m model.gguf --fast --compare a.wav  as fast as possible + offline comparison
//   ffmpeg -i in.mp4 -f s16le -ac 1 -ar 16000 - | transcribe2-stream -m model.gguf -
#include "transcribe2.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#    include <io.h>
#    define isatty _isatty
#    define fileno _fileno
#else
#    include <sys/ioctl.h>
#    include <unistd.h>
#endif

#ifdef T2_WITH_MINIAUDIO
#    include "miniaudio.h"
#endif

static std::atomic<bool> g_stop{ false };

static void on_signal(int) {
    g_stop = true;
}

struct options {
    std::string model;
    std::string input;      // "" = microphone, "-" = stdin
    std::string language = "auto";
    bool        clean      = false;
    bool        use_gpu    = true;
    int         n_threads  = 0;
    bool        fast       = false;
    bool        json       = false;
    bool        compare    = false;
    bool        list_devices = false;
    int         device     = -1;
    t2_stream_params sp    = t2_stream_default_params();
};

static void usage(const char * argv0) {
    const t2_stream_params d = t2_stream_default_params();
    fprintf(stderr,
            "usage: %s -m MODEL.gguf [options] [FILE | -]\n"
            "\n"
            "  no input   capture from the microphone (Ctrl+C to stop)\n"
            "  FILE       stream an audio file, fed in real time (--fast: as fast as possible)\n"
            "  -          read 16 kHz mono signed 16-bit PCM from stdin\n"
            "\n"
            "options:\n"
            "  -l, --language LANG   language code or auto (default: auto; set it for short utterances)\n"
            "      --clean           clean transcript instead of verbatim\n"
            "      --step MS         update every MS of new audio (default: %d)\n"
            "      --guard MS        do not commit words ending within MS of the audio end (default: %d)\n"
            "      --endpoint MS     a pause this long ends an utterance (default: %d)\n"
            "      --trim MS         trim the audio buffer beyond MS (default: %d)\n"
            "      --agreement N     hypotheses that must agree before words are committed (default: %d)\n"
            "      --no-prefix       do not force the committed words as decoder prefix\n"
            "      --no-vad          do not use the energy VAD\n"
            "      --vad-snr DB      VAD: speech is this much above the noise floor (default: %.0f)\n"
            "      --ctc             80 ms CTC word times instead of the 10 ms boundary head\n"
            "      --fast            file input: feed as fast as possible (latencies in stream time)\n"
            "      --compare         file input: also transcribe offline and report the difference\n"
            "      --json            print JSON events (partial / final / endpoint), one per line\n"
            "      --list-devices    list the capture devices\n"
            "      --device N        capture device index\n"
            "  -t, --threads N       CPU threads\n"
            "  -ng, --no-gpu         CPU only\n",
            argv0, d.step_ms, d.guard_ms, d.endpoint_ms, d.trim_ms, d.agreement, d.vad_snr_db);
}

static bool parse(int argc, char ** argv, options & o) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: %s needs a value\n", a.c_str());
                exit(1);
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            usage(argv[0]);
            exit(0);
        } else if (a == "-m" || a == "--model") {
            o.model = next();
        } else if (a == "-l" || a == "--language") {
            o.language = next();
        } else if (a == "--clean") {
            o.clean = true;
        } else if (a == "--step") {
            o.sp.step_ms = atoi(next());
        } else if (a == "--guard") {
            o.sp.guard_ms = atoi(next());
        } else if (a == "--endpoint") {
            o.sp.endpoint_ms = atoi(next());
        } else if (a == "--trim") {
            o.sp.trim_ms = atoi(next());
        } else if (a == "--agreement") {
            o.sp.agreement = atoi(next());
        } else if (a == "--no-prefix") {
            o.sp.force_prefix = false;
        } else if (a == "--no-vad") {
            o.sp.vad = false;
        } else if (a == "--vad-snr") {
            o.sp.vad_snr_db = (float) atof(next());
        } else if (a == "--ctc") {
            o.sp.timestamps = T2_TIMESTAMPS_CTC;
        } else if (a == "--fast") {
            o.fast = true;
        } else if (a == "--compare") {
            o.compare = true;
        } else if (a == "--json") {
            o.json = true;
        } else if (a == "--list-devices") {
            o.list_devices = true;
        } else if (a == "--device") {
            o.device = atoi(next());
        } else if (a == "-t" || a == "--threads") {
            o.n_threads = atoi(next());
        } else if (a == "-ng" || a == "--no-gpu") {
            o.use_gpu = false;
        } else if (a == "-" || a[0] != '-') {
            o.input = a;
        } else {
            fprintf(stderr, "error: unknown option %s\n", a.c_str());
            usage(argv[0]);
            return false;
        }
    }
    if (o.model.empty() && !o.list_devices) {
        usage(argv[0]);
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// output
// ---------------------------------------------------------------------------

static std::string json_escape(const std::string & s) {
    std::string r;
    for (unsigned char c : s) {
        switch (c) {
            case '"':  r += "\\\""; break;
            case '\\': r += "\\\\"; break;
            case '\n': r += "\\n"; break;
            case '\r': r += "\\r"; break;
            case '\t': r += "\\t"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    snprintf(b, sizeof(b), "\\u%04x", c);
                    r += b;
                } else {
                    r += (char) c;
                }
        }
    }
    return r;
}

// display width of UTF-8 text (CJK and full-width characters count 2)
static int display_width(const std::string & s) {
    int w = 0;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char) s[i];
        uint32_t cp = c;
        int len = 1;
        if (c >= 0xF0) { len = 4; cp = c & 0x07; }
        else if (c >= 0xE0) { len = 3; cp = c & 0x0F; }
        else if (c >= 0xC0) { len = 2; cp = c & 0x1F; }
        for (int k = 1; k < len && i + k < s.size(); ++k) {
            cp = (cp << 6) | ((unsigned char) s[i + k] & 0x3F);
        }
        i += len;
        const bool wide = (cp >= 0x1100 && cp <= 0x115F) || (cp >= 0x2E80 && cp <= 0xA4CF) ||
                          (cp >= 0xAC00 && cp <= 0xD7A3) || (cp >= 0xF900 && cp <= 0xFAFF) ||
                          (cp >= 0xFE30 && cp <= 0xFE4F) || (cp >= 0xFF00 && cp <= 0xFF60) ||
                          (cp >= 0xFFE0 && cp <= 0xFFE6) || (cp >= 0x20000 && cp <= 0x3FFFD);
        w += wide ? 2 : 1;
    }
    return w;
}

static int terminal_width() {
#if !defined(_WIN32)
    winsize ws{};
    if (ioctl(fileno(stdout), TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) {
        return ws.ws_col;
    }
#endif
    return 80;
}

// the last `width` columns of s (on UTF-8 boundaries)
static std::string tail_columns(const std::string & s, int width) {
    if (width <= 0) {
        return "";
    }
    if (display_width(s) <= width) {
        return s;
    }
    size_t start = s.size();
    while (start > 0) {
        size_t p = start - 1;
        while (p > 0 && ((unsigned char) s[p] & 0xC0) == 0x80) {
            --p;
        }
        if (display_width(s.substr(p)) > width - 1) {
            break;
        }
        start = p;
    }
    return "\xE2\x80\xA6" + s.substr(start); // …
}

struct printer {
    bool        tty   = false;
    bool        json  = false;
    bool        shown = false; // a partial is on screen after the saved cursor
    std::string line;          // committed text of the current line

    void update(t2_stream * st, double wall) {
        const std::string fresh   = t2_stream_get_new_text(st);
        const std::string partial = t2_stream_get_partial(st);
        if (json) {
            const int n = t2_stream_n_words(st), k = t2_stream_n_new_words(st);
            if (k > 0) {
                printf("{\"type\":\"final\",\"time\":%.2f,\"text\":\"%s\",\"words\":[", t2_stream_get_time(st),
                       json_escape(fresh).c_str());
                for (int i = n - k; i < n; ++i) {
                    printf("%s{\"word\":\"%s\",\"start\":%.2f,\"end\":%.2f}", i > n - k ? "," : "",
                           json_escape(t2_stream_get_word_text(st, i)).c_str(), t2_stream_get_word_t0(st, i),
                           t2_stream_get_word_t1(st, i));
                }
                printf("]}\n");
            }
            if (t2_stream_is_endpoint(st)) {
                printf("{\"type\":\"endpoint\",\"time\":%.2f}\n", t2_stream_get_time(st));
            }
            printf("{\"type\":\"partial\",\"time\":%.2f,\"text\":\"%s\"}\n", t2_stream_get_time(st),
                   json_escape(partial).c_str());
            fflush(stdout);
            (void) wall;
            return;
        }
        if (!tty) {
            if (!fresh.empty()) {
                fputs(fresh.c_str(), stdout);
                fflush(stdout);
            }
            return;
        }
        if (shown) {
            fputs("\0338\033[J", stdout); // back to the end of the committed text, clear the partial
            shown = false;
        }
        fputs(fresh.c_str(), stdout);
        const size_t nl = fresh.rfind('\n');
        line = nl == std::string::npos ? line + fresh : fresh.substr(nl + 1);
        if (!partial.empty()) {
            const int col   = display_width(line) % std::max(1, terminal_width());
            const int avail = terminal_width() - col - 1;
            const std::string p = tail_columns(partial, avail);
            if (!p.empty()) {
                fputs("\0337\033[90m", stdout); // save the cursor, dim
                fputs(p.c_str(), stdout);
                fputs("\033[0m", stdout);
                shown = true;
            }
        }
        fflush(stdout);
    }

    void done(t2_stream * st) {
        if (json) {
            update(st, 0.0);
            return;
        }
        if (tty && shown) {
            fputs("\0338\033[J", stdout);
            shown = false;
        }
        fputs(t2_stream_get_new_text(st), stdout);
        fflush(stdout);
    }
};

// ---------------------------------------------------------------------------
// comparison with the offline transcript
// ---------------------------------------------------------------------------

static std::vector<std::string> units(const std::string & text, bool chars) {
    std::vector<std::string> out;
    std::string cur;
    auto flush = [&]() {
        if (!cur.empty()) {
            out.push_back(cur);
            cur.clear();
        }
    };
    for (size_t i = 0; i < text.size();) {
        const unsigned char c = (unsigned char) text[i];
        const int len = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        const std::string ch = text.substr(i, len);
        i += len;
        if (ch == " " || ch == "\n" || ch == "\t") {
            flush();
        } else if (len == 1 && ispunct(c)) {
            continue; // punctuation is ignored
        } else if (chars) {
            flush();
            out.push_back(ch);
        } else {
            for (char k : ch) {
                cur += (char) tolower((unsigned char) k);
            }
        }
    }
    flush();
    return out;
}

static double error_rate(const std::string & hyp, const std::string & ref, bool chars) {
    const auto h = units(hyp, chars), r = units(ref, chars);
    std::vector<size_t> prev(h.size() + 1), cur(h.size() + 1);
    for (size_t j = 0; j <= h.size(); ++j) {
        prev[j] = j;
    }
    for (size_t i = 1; i <= r.size(); ++i) {
        cur[0] = i;
        for (size_t j = 1; j <= h.size(); ++j) {
            cur[j] = std::min({ prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]) });
        }
        std::swap(prev, cur);
    }
    return r.empty() ? 0.0 : (double) prev[h.size()] / r.size();
}

// ---------------------------------------------------------------------------
// microphone
// ---------------------------------------------------------------------------

struct capture_queue {
    std::mutex         mtx;
    std::vector<float> data;
};

#ifdef T2_WITH_MINIAUDIO
static void on_capture(ma_device * dev, void * out, const void * in, ma_uint32 n) {
    (void) out;
    auto * q = (capture_queue *) dev->pUserData;
    std::lock_guard<std::mutex> lock(q->mtx);
    q->data.insert(q->data.end(), (const float *) in, (const float *) in + n);
}
#endif

// ---------------------------------------------------------------------------

int main(int argc, char ** argv) {
    options o;
    if (!parse(argc, argv, o)) {
        return 1;
    }

#ifdef T2_WITH_MINIAUDIO
    if (o.list_devices) {
        ma_context mctx;
        if (ma_context_init(nullptr, 0, nullptr, &mctx) != MA_SUCCESS) {
            fprintf(stderr, "error: cannot initialize the audio backend\n");
            return 1;
        }
        ma_device_info * infos = nullptr;
        ma_uint32        n     = 0;
        ma_context_get_devices(&mctx, nullptr, nullptr, &infos, &n);
        for (ma_uint32 i = 0; i < n; ++i) {
            printf("%u: %s%s\n", i, infos[i].name, infos[i].isDefault ? " (default)" : "");
        }
        ma_context_uninit(&mctx);
        return 0;
    }
#else
    if (o.list_devices || o.input.empty()) {
        fprintf(stderr, "error: built without microphone support; pass a FILE or - (stdin)\n");
        return 1;
    }
#endif

    t2_log_set([](enum t2_log_level level, const char * text, void *) {
        if (level <= T2_LOG_LEVEL_WARN) {
            fputs(text, stderr);
        }
    }, nullptr);

    t2_context_params cp = t2_context_default_params();
    cp.use_gpu   = o.use_gpu;
    cp.n_threads = o.n_threads;
    cp.n_batch   = 1;
    t2_context * ctx = t2_init_from_file(o.model.c_str(), cp);
    if (!ctx) {
        fprintf(stderr, "error: failed to load %s\n", o.model.c_str());
        return 1;
    }
    o.sp.language        = o.language.c_str();
    o.sp.transcript_mode = o.clean ? T2_MODE_CLEAN : T2_MODE_VERBATIM;
    t2_stream * st = t2_stream_init(ctx, o.sp);
    if (!st) {
        t2_free(ctx);
        return 1;
    }

    printer pr;
    pr.json = o.json;
    pr.tty  = !o.json && isatty(fileno(stdout));
    signal(SIGINT, on_signal);

    const int sr    = T2_SAMPLE_RATE;
    const int chunk = sr / 50; // feed 20 ms at a time
    const auto wall0 = std::chrono::steady_clock::now();
    auto wall = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count(); };
    std::vector<double> latencies; // per committed word: when it was committed - when it ended
    double compute_s = 0.0;
    // live sources (microphone, a file paced in real time) measure latency on the wall clock; --fast and
    // stdin (which may arrive faster than real time) in stream time
    const bool stream_clock = o.fast || o.input == "-";

    auto feed = [&](const float * x, int n) -> bool {
        const auto t0 = std::chrono::steady_clock::now();
        const int rc = t2_stream_feed(st, x, n);
        compute_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (rc < 0) {
            fprintf(stderr, "error: streaming update failed\n");
            return false;
        }
        if (rc > 0 || t2_stream_n_new_words(st) > 0 || t2_stream_is_endpoint(st)) {
            const int nw = t2_stream_n_words(st), k = t2_stream_n_new_words(st);
            for (int i = nw - k; i < nw; ++i) {
                const double at = stream_clock ? t2_stream_get_word_commit_time(st, i) : wall();
                latencies.push_back(at - t2_stream_get_word_t1(st, i));
            }
            pr.update(st, wall());
        }
        return true;
    };

    std::vector<float> file_pcm;
    if (o.input.empty()) {
#ifdef T2_WITH_MINIAUDIO
        capture_queue q;
        ma_context mctx;
        ma_context_init(nullptr, 0, nullptr, &mctx);
        ma_device_info * infos = nullptr;
        ma_uint32        n_dev = 0;
        ma_context_get_devices(&mctx, nullptr, nullptr, &infos, &n_dev);
        ma_device_config cfg  = ma_device_config_init(ma_device_type_capture);
        cfg.capture.format    = ma_format_f32;
        cfg.capture.channels  = 1;
        cfg.sampleRate        = sr;
        cfg.dataCallback      = on_capture;
        cfg.pUserData         = &q;
        if (o.device >= 0 && (ma_uint32) o.device < n_dev) {
            cfg.capture.pDeviceID = &infos[o.device].id;
        }
        ma_device dev;
        if (ma_device_init(&mctx, &cfg, &dev) != MA_SUCCESS || ma_device_start(&dev) != MA_SUCCESS) {
            fprintf(stderr, "error: cannot open the capture device (microphone permission?)\n");
            return 1;
        }
        fprintf(stderr, "[listening on %s, Ctrl+C to stop]\n", dev.capture.name);
        std::vector<float> got;
        while (!g_stop) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            {
                std::lock_guard<std::mutex> lock(q.mtx);
                got.swap(q.data);
            }
            if (!got.empty() && !feed(got.data(), (int) got.size())) {
                break;
            }
            got.clear();
        }
        ma_device_uninit(&dev);
        ma_context_uninit(&mctx);
#endif
    } else if (o.input == "-") {
        std::vector<int16_t> s16(chunk);
        std::vector<float>   f32(chunk);
        size_t n;
        while (!g_stop && (n = fread(s16.data(), sizeof(int16_t), s16.size(), stdin)) > 0) {
            for (size_t i = 0; i < n; ++i) {
                f32[i] = s16[i] / 32768.0f;
            }
            if (!feed(f32.data(), (int) n)) {
                break;
            }
        }
    } else {
        float * pcm = nullptr;
        int     n   = 0;
        if (t2_load_audio_file(o.input.c_str(), &pcm, &n) != 0) {
            fprintf(stderr, "error: cannot read %s\n", o.input.c_str());
            return 1;
        }
        file_pcm.assign(pcm, pcm + n);
        t2_free_audio(pcm);
        for (int i = 0; i < n && !g_stop; i += chunk) {
            if (!o.fast) {
                // pace the input like a live source
                const double due = (double) i / sr;
                const double ahead = due - wall();
                if (ahead > 0) {
                    std::this_thread::sleep_for(std::chrono::duration<double>(ahead));
                }
            }
            if (!feed(file_pcm.data() + i, std::min(chunk, n - i))) {
                break;
            }
        }
    }

    // flush
    {
        const auto t0 = std::chrono::steady_clock::now();
        t2_stream_finish(st);
        compute_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const int nw = t2_stream_n_words(st), k = t2_stream_n_new_words(st);
        for (int i = nw - k; i < nw; ++i) {
            const double at = stream_clock ? t2_stream_get_word_commit_time(st, i) : wall();
            latencies.push_back(at - t2_stream_get_word_t1(st, i));
        }
        pr.done(st);
    }

    const double audio_s = t2_stream_get_time(st);
    if (!o.json) {
        std::vector<double> l = latencies;
        std::sort(l.begin(), l.end());
        auto pct = [&](double q) { return l.empty() ? 0.0 : l[(size_t) std::min<double>(l.size() - 1, q * l.size())]; };
        double mean = 0.0;
        for (double v : l) {
            mean += v;
        }
        mean = l.empty() ? 0.0 : mean / l.size();
        fprintf(stderr, "\n[%.1f s of audio, %d words, commit latency mean %.2f s / median %.2f s / p90 %.2f s, "
                        "compute %.2f s (%.2fx real time)]\n",
                audio_s, t2_stream_n_words(st), mean, pct(0.5), pct(0.9), compute_s,
                compute_s > 0 ? audio_s / compute_s : 0.0);
    }

    if (o.compare && !file_pcm.empty()) {
        t2_full_params fp = t2_full_default_params();
        fp.language        = o.language.c_str();
        fp.transcript_mode = o.sp.transcript_mode;
        if (t2_full(ctx, fp, file_pcm.data(), (int) file_pcm.size()) == 0) {
            const std::string off = t2_full_get_text(ctx);
            const std::string str = t2_stream_get_text(st);
            const bool chars = o.language == "zh" || o.language == "ja";
            fprintf(stderr, "[offline: %s]\n[difference streaming vs offline: %s %.2f%%]\n", off.c_str(),
                    chars ? "CER" : "WER", 100.0 * error_rate(str, off, chars));
        }
    }

    t2_stream_free(st);
    t2_free(ctx);
    return 0;
}
