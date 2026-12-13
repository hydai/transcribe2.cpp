// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
//
// t2_split_audio is derived from transformers' CohereAsrFeatureExtractor._split_audio_chunks_energy
// and _find_split_point_energy (src/transformers/models/cohere_asr/feature_extraction_cohere_asr.py),
// modified for this project.
//   Copyright 2025 The HuggingFace Inc. team. All rights reserved.
//   Licensed under the Apache License, Version 2.0.

#define _USE_MATH_DEFINES
#include "t2-audio.h"

#include "t2-common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>

#ifdef T2_USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#include <atomic>
#include <cerrno>
#include <unistd.h>
#include <dispatch/dispatch.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#endif

#if defined(_WIN32)
#    define t2_popen  _popen
#    define t2_pclose _pclose
#else
#    define t2_popen  popen
#    define t2_pclose pclose
#endif

// ---------------------------------------------------------------------------
// WAV
// ---------------------------------------------------------------------------

static uint16_t rd_u16(const uint8_t * p) {
    return (uint16_t) (p[0] | (p[1] << 8));
}

static int32_t rd_s24(const uint8_t * p) {
    return (int32_t) ((uint32_t) p[0] << 8 | (uint32_t) p[1] << 16 | (uint32_t) p[2] << 24) >> 8;
}

#if defined(T2_USE_ACCELERATE) && defined(__aarch64__)
template<int channels>
static void unpack_pcm24(const uint8_t * data, size_t frames, float * dst) {
    constexpr size_t step = 8 / channels;
    size_t i = 0;
    for (; i + step <= frames; i += step) {
        // Deinterleave the three bytes of eight samples. Zip their halves
        // into signed, left-aligned 32-bit lanes without reading past data.
        const uint8x8x3_t bytes = vld3_u8(data + 3 * channels * i);
        const uint16x8_t lo = vshll_n_u8(bytes.val[0], 8);
        const uint16x8_t hi = vorrq_u16(vmovl_u8(bytes.val[1]), vshll_n_u8(bytes.val[2], 8));
        const int32x4_t a = vreinterpretq_s32_u16(vzip1q_u16(lo, hi));
        const int32x4_t b = vreinterpretq_s32_u16(vzip2q_u16(lo, hi));
        if constexpr (channels == 1) {
            vst1q_f32(dst + i, vcvtq_n_f32_s32(a, 31));
            vst1q_f32(dst + i + 4, vcvtq_n_f32_s32(b, 31));
        } else {
            // Scale by an extra half before pairing L/R. The sum of two
            // signed 24-bit values is exactly representable in float.
            vst1q_f32(dst + i, vpaddq_f32(vcvtq_n_f32_s32(a, 32), vcvtq_n_f32_s32(b, 32)));
        }
    }
    for (; i < frames; ++i) {
        const uint8_t * p = data + 3 * channels * i;
        dst[i] = channels == 1 ? rd_s24(p) / 8388608.0f : (rd_s24(p) + rd_s24(p + 3)) / 16777216.0f;
    }
}
#endif

static uint32_t rd_u32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

static void decode_wav_frames(const uint8_t * data, size_t n_frames, float * mono, bool is_pcm, uint16_t channels,
                              uint16_t bits, size_t frame) {
    const size_t bytes = bits / 8;
    // Fixed strides let the compiler vectorize packed PCM16. The sum of
    // two int16 samples fits exactly in a float, including opposite signs.
    if (is_pcm && bits == 16 && channels == 1 && frame == 2) {
        for (size_t i = 0; i < n_frames; ++i) {
            mono[i] = (int16_t) rd_u16(data + 2 * i) / 32768.0f;
        }
        return;
    }
    if (is_pcm && bits == 16 && channels == 2 && frame == 4) {
        for (size_t i = 0; i < n_frames; ++i) {
            const uint8_t * p = data + 4 * i;
            mono[i] = ((int16_t) rd_u16(p) + (int16_t) rd_u16(p + 2)) / 65536.0f;
        }
        return;
    }
#if defined(T2_USE_ACCELERATE) && defined(__aarch64__)
    if (bits == 32 && (channels == 1 || channels == 2) && frame == (size_t) 4 * channels) {
        // Use byte loads even for unaligned chunks. The scalar accumulator
        // starts at +0, which also normalizes a first sample of -0.
        auto load = [](const uint8_t * p) { return vreinterpretq_s32_u8(vld1q_u8(p)); };
        auto as_float = [](int32x4_t v) { return vaddq_f32(vdupq_n_f32(0), vreinterpretq_f32_s32(v)); };
        auto mix = [&](int32x4_t v) {
            if (is_pcm) {
                // Widen before adding the channels: their sum needs 33 bits.
                return vcvtq_n_f64_s64(vpaddlq_s32(v), 32);
            }
            const float32x4_t x = as_float(v);
            return vmulq_n_f64(vpaddq_f64(vcvt_f64_f32(vget_low_f32(x)), vcvt_high_f64_f32(x)), 0.5);
        };
        for (; n_frames >= 4; n_frames -= 4, data += 4 * frame, mono += 4) {
            const int32x4_t a = load(data);
            if (channels == 1) {
                vst1q_f32(mono, is_pcm ? vcvtq_n_f32_s32(a, 31) : as_float(a));
            } else {
                const float64x2_t lo = mix(a);
                const float64x2_t hi = mix(load(data + 16));
                vst1q_f32(mono, vcvt_high_f32_f64(vcvt_f32_f64(lo), hi));
            }
        }
        // The generic loop below handles the final partial vector.
    }
    if (is_pcm && bits == 24 && channels == 1 && frame == 3) {
        unpack_pcm24<1>(data, n_frames, mono);
        return;
    }
    if (is_pcm && bits == 24 && channels == 2 && frame == 6) {
        unpack_pcm24<2>(data, n_frames, mono);
        return;
    }
#endif
    for (size_t i = 0; i < n_frames; ++i) {
        double acc = 0.0;
        for (size_t c = 0; c < channels; ++c) {
            const uint8_t * p = data + i * frame + c * bytes;
            double v = 0.0;
            if (!is_pcm) {
                if (bits == 32) {
                    float x;
                    memcpy(&x, p, 4);
                    v = x;
                } else {
                    double x;
                    memcpy(&x, p, 8);
                    v = x;
                }
            } else if (bits == 8) {
                v = ((int) p[0] - 128) / 128.0;
            } else if (bits == 16) {
                v = (int16_t) rd_u16(p) / 32768.0;
            } else if (bits == 24) {
                v = rd_s24(p) / 8388608.0;
            } else {
                v = (int32_t) rd_u32(p) / 2147483648.0;
            }
            acc += v;
        }
        mono[i] = (float) (acc / channels);
    }
}

namespace {
struct wav_region {
    int fd;
    size_t offset, frame;
    bool is_pcm;
    uint16_t channels, bits;

#ifdef T2_USE_ACCELERATE
    // Each worker reads its own range without moving the shared file position.
    bool decode(int64_t start, int64_t n, uint8_t * bytes, float * mono) const {
        const size_t length = (size_t) n * frame;
        const off_t pos = (off_t) (offset + (size_t) start * frame);
        for (size_t done = 0; done < length;) {
            const ssize_t got = pread(fd, bytes + done, length - done, pos + (off_t) done);
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) return false;
            done += (size_t) got;
        }
        decode_wav_frames(bytes, (size_t) n, mono, is_pcm, channels, bits, frame);
        return true;
    }
#endif
};

struct resample_plan {
    int64_t n_in, n_out, L, M;

    resample_plan(size_t n, int sr_in, int sr_out) : n_in((int64_t) n) {
        // Output j sits at input position j * M / L.
        const int g = std::gcd(sr_in, sr_out);
        L = sr_out / g;
        M = sr_in / g;
        n_out = n_in * L / M;
    }

#ifdef T2_USE_ACCELERATE
    static constexpr int64_t block = 2048;
#endif

    bool can_decimate() const {
#ifdef T2_USE_ACCELERATE
        // Each dispatch job has >= 16384 outputs when there is more than one.
        return M > L && M <= 12 * L && M <= 512 && n_out >= block;
#else
        return false;
#endif
    }

    bool run(const float * in, float * out, const wav_region * wav = nullptr) const;
};
} // namespace

// Choose the destination once the WAV header tells us the rate and length.
template<typename Allocate>
static bool read_wav(const std::string & path, std::string & err, Allocate allocate, int target_rate = 0) {
    std::unique_ptr<FILE, decltype(&fclose)> file(fopen(path.c_str(), "rb"), fclose);
    FILE * f = file.get();
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    const long length = fseek(f, 0, SEEK_END) == 0 ? ftell(f) : -1;
    if (length < 12 || fseek(f, 0, SEEK_SET) != 0) {
        err = "file too small to be a WAV file";
        return false;
    }

    // Read short files once. For larger files keep only one window, sized
    // for whole 16/24/32-bit mono and stereo frames after the first refill.
    const size_t size = (size_t) length;
    std::vector<uint8_t> buf(std::min<size_t>(size, 768 * 1024));
    size_t begin = 0, end = 0;
    auto read_at = [&](size_t pos, size_t need) -> const uint8_t * {
        if (pos < begin || pos + need > end) {
            if (pos != end && fseek(f, (long) pos, SEEK_SET) != 0) return nullptr;
            begin = pos;
            end = pos + fread(buf.data(), 1, std::min(buf.size(), size - pos), f);
            if (end - pos < need) return nullptr;
        }
        return buf.data() + (pos - begin);
    };
    const uint8_t * riff = read_at(0, 12);
    if (!riff || memcmp(riff, "RIFF", 4) != 0 || memcmp(riff + 8, "WAVE", 4) != 0) {
        err = "not a RIFF/WAVE file";
        return false;
    }

    uint16_t fmt_tag = 0, channels = 0, bits = 0, block_align = 0;
    uint32_t rate = 0;
    size_t data_pos = 0;
    size_t data_size = 0;

    size_t pos = 12;
    while (pos + 8 <= size) {
        // The largest header we inspect is an 8-byte chunk ID/size and
        // a 40-byte WAVEFORMATEXTENSIBLE body.
        const uint8_t * ck = read_at(pos, std::min<size_t>(48, size - pos));
        if (!ck) break;
        uint32_t ck_size = rd_u32(ck + 4);
        size_t body = pos + 8;
        size_t avail = size - body;
        if (memcmp(ck, "fmt ", 4) == 0) {
            if (ck_size < 16 || avail < 16) {
                err = "truncated fmt chunk";
                return false;
            }
            fmt_tag     = rd_u16(ck + 8);
            channels    = rd_u16(ck + 10);
            rate        = rd_u32(ck + 12);
            block_align = rd_u16(ck + 20);
            bits        = rd_u16(ck + 22);
            if (fmt_tag == 0xFFFE && ck_size >= 40 && avail >= 40) {
                fmt_tag = rd_u16(ck + 8 + 24); // sub-format GUID starts with the format tag
            }
        } else if (memcmp(ck, "data", 4) == 0) {
            data_pos  = body;
            // streaming writers may leave the size at 0 / 0xFFFFFFFF
            data_size = (ck_size == 0 || ck_size > avail) ? avail : ck_size;
            break;
        }
        if (ck_size >= avail) break;
        pos = body + ck_size + (ck_size & 1);
    }
    if (!data_pos || channels == 0 || rate == 0) {
        err = "missing fmt or data chunk";
        return false;
    }
    const bool is_pcm   = fmt_tag == 1;
    const bool is_float = fmt_tag == 3;
    if (!(is_pcm && (bits == 8 || bits == 16 || bits == 24 || bits == 32)) && !(is_float && (bits == 32 || bits == 64))) {
        err = t2_format("unsupported WAV encoding (format %u, %u bits)", fmt_tag, bits);
        return false;
    }
    const size_t bytes = bits / 8;
    const size_t frame = block_align ? block_align : bytes * channels;
    if (frame < bytes * channels) {
        err = "WAV block alignment is smaller than one frame";
        return false;
    }
    const size_t n_frames = data_size / frame;

    if (target_rate > 0 && rate != (uint32_t) target_rate) {
        T2_LOG_INFO("t2_load_audio: resampling %s from %u Hz to %d Hz\n", path.c_str(), rate, target_rate);
#ifdef T2_USE_ACCELERATE
        // Decode large WAVs one filter window at a time. Bound per-worker
        // storage even when frames have padding or many channels.
        if (rate > (uint32_t) target_rate && rate <= INT32_MAX && frame <= 8 && data_size > buf.size()) {
            const resample_plan plan(n_frames, (int) rate, target_rate);
            if (plan.can_decimate()) {
                const wav_region wav{ fileno(f), data_pos, frame, is_pcm, channels, bits };
                float * out = allocate((size_t) plan.n_out, target_rate);
                if (!out || !plan.run(nullptr, out, &wav)) {
                    err = out ? "truncated WAV data" : "cannot allocate WAV samples";
                    return false;
                }
                return true;
            }
        }
#endif
    }
    float * mono = allocate(n_frames, (int) rate);
    if (n_frames && !mono) {
        err = "cannot allocate WAV samples";
        return false;
    }
    for (size_t i = 0; i < n_frames;) {
        // Restart at the first undecoded frame, including any partial one.
        const size_t offset = data_pos + i * frame;
        const uint8_t * data = read_at(offset, frame);
        if (!data) {
            err = "truncated WAV data";
            return false;
        }
        const size_t n = std::min(n_frames - i, (end - offset) / frame);
        decode_wav_frames(data, n, mono + i, is_pcm, channels, bits, frame);
        i += n;
    }
    return true;
}

bool t2_read_wav(const std::string & path, std::vector<float> & mono, int & sample_rate, std::string & err) {
    return read_wav(path, err, [&](size_t n, int rate) {
        sample_rate = rate;
        mono.resize(n);
        return mono.data();
    });
}

// ---------------------------------------------------------------------------
// ffmpeg
// ---------------------------------------------------------------------------

static std::string shell_quote(const std::string & s) {
#if defined(_WIN32)
    std::string r = "\"";
    for (char c : s) {
        if (c == '"') {
            r += "\\\"";
        } else {
            r += c;
        }
    }
    return r + "\"";
#else
    std::string r = "'";
    for (char c : s) {
        if (c == '\'') {
            r += "'\\''";
        } else {
            r += c;
        }
    }
    return r + "'";
#endif
}

bool t2_read_audio_ffmpeg(const std::string & path, int sample_rate, std::vector<float> & mono, std::string & err) {
    std::string cmd = "ffmpeg -nostdin -hide_banner -loglevel error -i " + shell_quote(path) +
                      " -f f32le -acodec pcm_f32le -ac 1 -ar " + std::to_string(sample_rate) + " -";
    FILE * p = t2_popen(cmd.c_str(), "r");
    if (!p) {
        err = "failed to run ffmpeg";
        return false;
    }
    mono.clear();
    std::vector<float> buf(1 << 16);
    size_t n;
    while ((n = fread(buf.data(), sizeof(float), buf.size(), p)) > 0) {
        mono.insert(mono.end(), buf.begin(), buf.begin() + n);
    }
    int rc = t2_pclose(p);
    if (rc != 0 || mono.empty()) {
        err = "ffmpeg could not decode " + path + " (is ffmpeg installed?)";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// resampling: Kaiser-windowed sinc
// ---------------------------------------------------------------------------

static double bessel_i0(double x) {
    double sum = 1.0, term = 1.0, k = 1.0;
    const double q = x * x / 4.0;
    while (term > 1e-12 * sum) {
        term *= q / (k * k);
        sum += term;
        k += 1.0;
    }
    return sum;
}

bool resample_plan::run(const float * in, float * out, const wav_region * wav) const {
    if (!n_out) return true;
    if (!in && (!wav || !can_decimate())) return false;
    const double ratio  = (double) L / M;
    const double scale  = std::min(1.0, ratio);
    const double cutoff = 0.97 * scale; // relative to the input Nyquist frequency
    const int    zc     = 32;           // zero crossings on each side, at the lower rate
    const double width  = zc / scale;   // half filter length in input samples
    const double beta   = 8.6;
    const double i0b    = bessel_i0(beta);
    const int    n_taps = 2 * (int) std::ceil(width) + 1;
    const int    half   = n_taps / 2;

    auto kernel = [&](double x) {
        const double r = x / width;
        if (r <= -1.0 || r >= 1.0) {
            return 0.0;
        }
        const double win  = bessel_i0(beta * std::sqrt(1.0 - r * r)) / i0b;
        const double arg  = M_PI * x * cutoff;
        const double sinc = std::fabs(arg) < 1e-12 ? 1.0 : std::sin(arg) / arg;
        return sinc * win * cutoff;
    };

    // one normalized filter per phase (phase p: fractional offset p / L)
    const bool use_table = L <= 4096;
    std::vector<float> table;
    if (use_table) {
        table.resize((size_t) (L * n_taps));
        for (int64_t p = 0; p < L; ++p) {
            const double frac = (double) p / L;
            double sum = 0.0;
            for (int k = 0; k < n_taps; ++k) {
                const double w = kernel(frac - (k - half));
                table[(size_t) (p * n_taps + k)] = (float) w;
                sum += w;
            }
            for (int k = 0; k < n_taps; ++k) {
                table[(size_t) (p * n_taps + k)] = (float) (table[(size_t) (p * n_taps + k)] / sum);
            }
        }
    }

    int64_t jobs = 1;
#ifdef T2_USE_ACCELERATE
    // Amortize dispatch overhead and keep the on-demand filter path serial.
    if (use_table && n_out >= 32768) {
        // File windows can be read independently. Give libdispatch enough
        // ranges to balance the work across cores with different speeds.
        const int64_t ranges = n_out / 16384;
        jobs = wav ? ranges : std::min<int64_t>(ranges, t2_default_n_threads());
    }
    // Bound both the input span per block and the filter bank. This
    // includes 44.1 kHz -> 16 kHz (M=441, L=160) and integer decimation.
    std::atomic<bool> failed{false};
    std::vector<double> filters;
    if (can_decimate()) {
        filters.assign(table.begin(), table.end());
    }
#endif
    // Partition output indices, not input samples. Each range reads the full
    // input and uses the same absolute phase and tap order at its boundaries.
    auto resample = [&](size_t job) {
        const int64_t begin = n_out * (int64_t) job / jobs;
        const int64_t end   = n_out * (int64_t) (job + 1) / jobs;
#ifdef T2_USE_ACCELERATE
        if (!filters.empty()) {
            const size_t capacity = (size_t) (block * M / L + n_taps);
            std::vector<double> signal(capacity), result((block + L - 1) / L);
            std::vector<uint8_t> bytes(wav ? capacity * wav->frame : 0);
            std::vector<float> mono(wav ? capacity : 0);
            for (int64_t j = begin; j < end; j += block) {
                const int64_t count = std::min(block, end - j);
                const int64_t first = j * M / L;
                const int64_t start = first - half;
                const int64_t stop  = (j + count - 1) * M / L + half + 1;
                const int64_t lo    = std::max<int64_t>(0, start);
                const int64_t hi    = std::min(n_in, stop);
                if (hi < stop) {
                    std::fill(signal.begin() + (hi - start), signal.begin() + (stop - start), 0.0);
                }
                // Include the filter overlap on both sides. Only pad at file boundaries.
                if (wav && !wav->decode(lo, hi - lo, bytes.data(), mono.data())) {
                    failed = true;
                    return;
                }
                vDSP_vspdp(wav ? mono.data() : in + lo, 1, signal.data() + (lo - start), 1, hi - lo);
                // Every L outputs the same phase recurs M inputs later.
                // Start at the absolute phase, even inside a worker block.
                for (int64_t q = 0; q < std::min(L, count); ++q) {
                    const int64_t num = (j + q) * M;
                    const int64_t n = 1 + (count - 1 - q) / L;
                    const double * w = filters.data() + (num % L) * n_taps;
                    vDSP_desampD(signal.data() + (num / L - first), M, w, result.data(), n, n_taps);
                    vDSP_vdpsp(result.data(), 1, out + j + q, L, n);
                }
            }
            return;
        }
#endif
        std::vector<float> taps(use_table ? 0 : n_taps);
        for (int64_t j = begin; j < end; ++j) {
            const int64_t num  = j * M;
            const int64_t base = num / L;   // integer input position
            const int64_t p    = num % L;   // phase
            const float * w;
            if (use_table) {
                w = table.data() + p * n_taps;
            } else {
                double sum = 0.0;
                const double frac = (double) p / L;
                for (int k = 0; k < n_taps; ++k) {
                    taps[k] = (float) kernel(frac - (k - half));
                    sum += taps[k];
                }
                for (int k = 0; k < n_taps; ++k) {
                    taps[k] = (float) (taps[k] / sum);
                }
                w = taps.data();
            }
            double acc = 0.0;
            for (int k = 0; k < n_taps; ++k) {
                const int64_t i = base + k - half;
                if (i >= 0 && i < n_in) {
                    acc += (double) w[k] * in[(size_t) i];
                }
            }
            out[(size_t) j] = (float) acc;
        }
    };
    if (jobs == 1) {
        resample(0);
#ifdef T2_USE_ACCELERATE
    } else {
        dispatch_apply_f((size_t) jobs, DISPATCH_APPLY_AUTO, &resample, [](void * ctx, size_t i) {
            (*static_cast<decltype(resample) *>(ctx))(i);
        });
#endif
    }
#ifdef T2_USE_ACCELERATE
    return !failed;
#else
    return true;
#endif
}

std::vector<float> t2_resample(const std::vector<float> & in, int sr_in, int sr_out) {
    if (sr_in == sr_out || in.empty() || sr_in <= 0 || sr_out <= 0) return in;
    const resample_plan plan(in.size(), sr_in, sr_out);
    std::vector<float> out((size_t) plan.n_out);
    plan.run(in.data(), out.data());
    return out;
}

static float * alloc_samples(uint64_t n) {
    if (n > (size_t) std::numeric_limits<int>::max() || n > SIZE_MAX / sizeof(float)) return nullptr;
    return (float *) std::malloc(sizeof(float) * std::max<size_t>(1, n));
}

float * t2_load_audio(const std::string & path, int sample_rate, int & n_samples, std::string & err) {
    if (FILE * f = fopen(path.c_str(), "rb")) {
        fclose(f);
    } else {
        err = "cannot open " + path;
        return nullptr;
    }
    std::vector<float> mono;
    std::unique_ptr<float, decltype(&std::free)> pcm(nullptr, std::free);
    uint64_t count = 0;
    int sr = 0;
    std::string err_wav;
    const bool ok = read_wav(path, err_wav, [&](size_t n, int rate) {
        sr = rate;
        if (sr == sample_rate) {
            // Decode directly into the buffer returned by t2_load_audio_file.
            count = n;
            pcm.reset(alloc_samples(n));
            return pcm.get();
        }
        mono.resize(n);
        return mono.data();
    }, sample_rate);
    if (sr == sample_rate && !pcm) {
        err = "cannot allocate WAV samples";
        return nullptr;
    }
    if (!ok) {
        pcm.reset();
        std::string err_ff;
        if (!t2_read_audio_ffmpeg(path, sample_rate, mono, err_ff)) {
            err = "failed to read " + path + ": " + err_wav + "; " + err_ff;
            return nullptr;
        }
    }
    if (ok && !pcm && sr > 0 && sample_rate > 0) {
        const resample_plan plan(mono.size(), sr, sample_rate);
        count = plan.n_out;
        pcm.reset(alloc_samples(count));
        if (pcm) plan.run(mono.data(), pcm.get());
    } else if (!pcm) {
        count = mono.size();
        pcm.reset(alloc_samples(count));
        if (pcm && count) memcpy(pcm.get(), mono.data(), sizeof(float) * count);
    }
    if (!pcm) {
        err = "cannot allocate audio samples";
        return nullptr;
    }
    n_samples = (int) count;
    return pcm.release();
}

// ---------------------------------------------------------------------------
// chunking (CohereAsrFeatureExtractor._split_audio_chunks_energy)
// ---------------------------------------------------------------------------

static int64_t find_split_point_energy(const float * x, int64_t start, int64_t end, int win) {
    const int64_t len = end - start;
    if (len <= win) {
        return (start + end) / 2;
    }
    double  min_energy = std::numeric_limits<double>::infinity();
    int64_t quietest   = start;
    const int64_t upper = len - win;
    for (int64_t i = 0; i < upper; i += win) {
        double acc = 0.0;
        for (int64_t k = 0; k < win; ++k) {
            const double v = x[start + i + k];
            acc += v * v;
        }
        const double energy = std::sqrt(acc / win);
        if (energy < min_energy) {
            min_energy = energy;
            quietest   = start + i;
        }
    }
    return quietest;
}

std::vector<t2_chunk> t2_split_audio(const float * pcm, int64_t n, int sample_rate, float max_clip_s, float overlap_s,
                                     int min_energy_window, bool & chunked) {
    std::vector<t2_chunk> chunks;
    chunked = false;
    const double fast_path_s = std::max(0.0, (double) max_clip_s - (double) overlap_s);
    if ((double) n / sample_rate <= fast_path_s) {
        chunks.push_back({ 0, n });
        return chunks;
    }
    chunked = true;
    const int64_t chunk_size = std::max<int64_t>(1, (int64_t) std::llround((double) max_clip_s * sample_rate));
    const int64_t context    = std::max<int64_t>(1, (int64_t) std::llround((double) overlap_s * sample_rate));
    if (n <= chunk_size) {
        chunks.push_back({ 0, n });
        return chunks;
    }
    int64_t idx = 0;
    while (idx < n) {
        if (idx + chunk_size >= n) {
            chunks.push_back({ idx, n });
            break;
        }
        const int64_t search_start = std::max(idx, idx + chunk_size - context);
        const int64_t search_end   = std::min(idx + chunk_size, n);
        int64_t split;
        if (search_end <= search_start) {
            split = idx + chunk_size;
        } else {
            split = find_split_point_energy(pcm, search_start, search_end, min_energy_window);
        }
        split = std::max(idx + 1, std::min(split, n));
        chunks.push_back({ idx, split });
        idx = split;
    }
    return chunks;
}
