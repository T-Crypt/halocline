#include "cpu_expert.hpp"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace halo::models::mistral5 {
namespace {

constexpr int kLatent = 768;
constexpr int kHidden = 4096;
constexpr int kW2PadStride = kHidden + 32;
constexpr int kW1Bytes = kHidden * kLatent / 2;
constexpr int kW2Off = kW1Bytes + kHidden * (kLatent / 32);
constexpr int kW2Bytes = kLatent * kHidden / 2;
constexpr int kW2ScalesOff = kW2Off + kW2Bytes;

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#define CPU_AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq")))
#define CPU_AVX512_BF16 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16")))
#else
#define CPU_AVX512
#define CPU_AVX512_BF16
#endif

CPU_AVX512 inline float bf16_to_f32(uint16_t h) {
    const uint32_t i = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &i, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t i;
    std::memcpy(&i, &f, 4);
    if ((i & 0x7fffffffU) > 0x7f800000U) return (uint16_t) ((i >> 16) | 64U);
    i = (i + ((i >> 16) & 1U) + 0x7fffU) & 0xffff0000U;
    return (uint16_t) (i >> 16);
}

struct ScaleTable {
    alignas(64) float v[256];
    ScaleTable() {
        for (int i = 0; i < 256; ++i) {
            const uint32_t bits = i ? ((uint32_t) i << 23) : 0x00400000U;
            std::memcpy(&v[i], &bits, 4);
        }
    }
};
const ScaleTable kScaleTable;

CPU_AVX512 inline float scale_f(uint8_t b) {
    return kScaleTable.v[b];
}

CPU_AVX512 inline __m512 e2m1_lut() {
    return _mm512_setr_ps(0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                          -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f);
}

CPU_AVX512 inline void decode32(const uint8_t* codes, __m512 lut, __m512& r0, __m512& r1) {
    const __m128i c = _mm_loadu_si128((const __m128i*) codes);
    const __m128i lo = _mm_and_si128(c, _mm_set1_epi8(0x0f));
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(c, 4), _mm_set1_epi8(0x0f));
    const __m128i p0 = _mm_unpacklo_epi8(lo, hi);
    const __m128i p1 = _mm_unpackhi_epi8(lo, hi);
    r0 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(p0), lut);
    r1 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(p1), lut);
}

CPU_AVX512 inline void decode_row(const uint8_t* codes, const uint8_t* scales, int width, float* row, __m512 lut) {
    for (int b = 0; b < width / 32; ++b) {
        __m512 x0, x1;
        decode32(codes + b * 16, lut, x0, x1);
        const __m512 s = _mm512_set1_ps(scale_f(scales[b]));
        _mm512_storeu_ps(row + b * 32, _mm512_mul_ps(x0, s));
        _mm512_storeu_ps(row + b * 32 + 16, _mm512_mul_ps(x1, s));
    }
}

CPU_AVX512 inline float activate(float s) {
    const float cl = 16.f * std::tanh(s / 16.f);
    const float cb = bf16_to_f32(f32_to_bf16(cl));
    const float r = cb > 0.f ? cb : 0.f;
    return bf16_to_f32(f32_to_bf16(r * r));
}

struct SplitScratch {
    AlignedU16Vector hi, mid, lo, hbf;
};

bool host_avx512_bf16_ok();

CPU_AVX512_BF16 inline void split3_bf16(const float* x, int width, SplitScratch& sp) {
    int i = 0;
    for (; i + 16 <= width; i += 16) {
        const __m512 v = _mm512_loadu_ps(x + i);
        const __m256i h = (__m256i) _mm512_cvtneps_pbh(v);
        const __m512 hf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
        const __m512 r1 = _mm512_sub_ps(v, hf);
        const __m256i m = (__m256i) _mm512_cvtneps_pbh(r1);
        const __m512 mf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(m), 16));
        const __m512 r2 = _mm512_sub_ps(r1, mf);
        const __m256i l = (__m256i) _mm512_cvtneps_pbh(r2);
        _mm256_storeu_si256((__m256i*) (sp.hi.data() + i), h);
        _mm256_storeu_si256((__m256i*) (sp.mid.data() + i), m);
        _mm256_storeu_si256((__m256i*) (sp.lo.data() + i), l);
    }
    for (; i < width; ++i) {
        const float v = x[i];
        const uint16_t h = f32_to_bf16(v);
        const float r1 = v - bf16_to_f32(h);
        const uint16_t m = f32_to_bf16(r1);
        const float r2 = r1 - bf16_to_f32(m);
        sp.hi[(size_t) i] = h;
        sp.mid[(size_t) i] = m;
        sp.lo[(size_t) i] = f32_to_bf16(r2);
    }
}

CPU_AVX512_BF16 inline __m512i bf16_lut() {
    alignas(64) static const uint16_t lut[32] = {
        0x0000, 0x3f00, 0x3f80, 0x3fc0, 0x4000, 0x4040, 0x4080, 0x40c0,
        0x8000, 0xbf00, 0xbf80, 0xbfc0, 0xc000, 0xc040, 0xc080, 0xc0c0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    return _mm512_load_si512(lut);
}

CPU_AVX512_BF16 inline __m512i decode_w_bf16(const uint8_t* codes, __m512i lut) {
    const __m128i c = _mm_loadu_si128((const __m128i*) codes);
    const __m128i lo = _mm_and_si128(c, _mm_set1_epi8(0x0f));
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(c, 4), _mm_set1_epi8(0x0f));
    const __m128i p0 = _mm_unpacklo_epi8(lo, hi);
    const __m128i p1 = _mm_unpackhi_epi8(lo, hi);
    const __m256i idx8 = _mm256_inserti128_si256(_mm256_castsi128_si256(p0), p1, 1);
    const __m512i idx = _mm512_cvtepu8_epi16(idx8);
    return _mm512_permutexvar_epi16(idx, lut);
}

CPU_AVX512_BF16 inline __m512i decode_w_bf16_scaled(const uint8_t* codes, uint8_t scale,
                                                     __m512i lut) {
    const __m512i raw = decode_w_bf16(codes, lut);
    const __m512 s = _mm512_set1_ps(scale_f(scale));
    const __m512 f0 = _mm512_mul_ps(
        _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm512_castsi512_si256(raw)), 16)), s);
    const __m512 f1 = _mm512_mul_ps(
        _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(raw, 1)), 16)), s);
    const __m256i lo = (__m256i) _mm512_cvtneps_pbh(f0);
    const __m256i hi = (__m256i) _mm512_cvtneps_pbh(f1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

CPU_AVX512_BF16 inline void dot_one_bf16(const uint8_t* codes, const uint8_t* sc, __m512bh vh, __m512bh vm,
                                         __m512bh vl, __m512i lut, __m512& acc) {
    const __m512i w = decode_w_bf16(codes, lut);
    __m512 g = _mm512_dpbf16_ps(_mm512_setzero_ps(), (__m512bh) w, vh);
    g = _mm512_dpbf16_ps(g, (__m512bh) w, vm);
    g = _mm512_dpbf16_ps(g, (__m512bh) w, vl);
    acc = _mm512_fmadd_ps(g, _mm512_set1_ps(kScaleTable.v[sc[0]]), acc);
}

CPU_AVX512_BF16 inline void dot4_bf16(const uint8_t* c0, const uint8_t* c1, const uint8_t* c2,
                                      const uint8_t* c3, const uint8_t* s0, const uint8_t* s1,
                                      const uint8_t* s2, const uint8_t* s3, int width, const uint16_t* xh,
                                      const uint16_t* xm, const uint16_t* xl, __m512i lut, float out[4]) {
    __m512 acc0 = _mm512_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    for (int b = 0; b < width / 32; ++b) {
        const __m512bh vh = (__m512bh) _mm512_loadu_si512(xh + b * 32);
        const __m512bh vm = (__m512bh) _mm512_loadu_si512(xm + b * 32);
        const __m512bh vl = (__m512bh) _mm512_loadu_si512(xl + b * 32);
        dot_one_bf16(c0 + b * 16, s0 + b, vh, vm, vl, lut, acc0);
        dot_one_bf16(c1 + b * 16, s1 + b, vh, vm, vl, lut, acc1);
        dot_one_bf16(c2 + b * 16, s2 + b, vh, vm, vl, lut, acc2);
        dot_one_bf16(c3 + b * 16, s3 + b, vh, vm, vl, lut, acc3);
    }
    out[0] = _mm512_reduce_add_ps(acc0);
    out[1] = _mm512_reduce_add_ps(acc1);
    out[2] = _mm512_reduce_add_ps(acc2);
    out[3] = _mm512_reduce_add_ps(acc3);
}

CPU_AVX512_BF16 inline void dot4_bf16_exact(const uint8_t* c0, const uint8_t* c1, const uint8_t* c2,
                                            const uint8_t* c3, const uint8_t* s0, const uint8_t* s1,
                                            const uint8_t* s2, const uint8_t* s3, int width, const uint16_t* hbf,
                                            __m512i lut, float out[4]) {
    __m512 acc0 = _mm512_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    for (int b = 0; b < width / 32; ++b) {
        const __m512bh hv = (__m512bh) _mm512_loadu_si512(hbf + b * 32);
        const __m512i w0 = decode_w_bf16(c0 + b * 16, lut);
        const __m512i w1 = decode_w_bf16(c1 + b * 16, lut);
        const __m512i w2 = decode_w_bf16(c2 + b * 16, lut);
        const __m512i w3 = decode_w_bf16(c3 + b * 16, lut);
        acc0 = _mm512_fmadd_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), (__m512bh) w0, hv),
                               _mm512_set1_ps(scale_f(s0[b])), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), (__m512bh) w1, hv),
                               _mm512_set1_ps(scale_f(s1[b])), acc1);
        acc2 = _mm512_fmadd_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), (__m512bh) w2, hv),
                               _mm512_set1_ps(scale_f(s2[b])), acc2);
        acc3 = _mm512_fmadd_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), (__m512bh) w3, hv),
                               _mm512_set1_ps(scale_f(s3[b])), acc3);
    }
    out[0] = _mm512_reduce_add_ps(acc0);
    out[1] = _mm512_reduce_add_ps(acc1);
    out[2] = _mm512_reduce_add_ps(acc2);
    out[3] = _mm512_reduce_add_ps(acc3);
}

template <int NT>
CPU_AVX512_BF16 void w2_bf16_4rows(const uint16_t* wb, const uint16_t* hb, int t, int rbase, float* out) {
    __m512 acc[4][NT];
    for (int q = 0; q < 4; ++q)
        for (int j = 0; j < NT; ++j) acc[q][j] = _mm512_setzero_ps();
    for (int b = 0; b < kHidden / 32; ++b) {
        __m512bh hv[NT];
        for (int j = 0; j < NT; ++j)
            hv[j] = (__m512bh) _mm512_loadu_si512(hb + (size_t) (t + j) * kW2PadStride + b * 32);
        for (int q = 0; q < 4; ++q) {
            const __m512bh w =
                (__m512bh) _mm512_loadu_si512(wb + (size_t) q * kW2PadStride + b * 32);
            for (int j = 0; j < NT; ++j)
                acc[q][j] = _mm512_dpbf16_ps(acc[q][j], w, hv[j]);
        }
    }
    for (int q = 0; q < 4; ++q)
        for (int j = 0; j < NT; ++j)
            out[(size_t) (t + j) * kLatent + rbase + q] = _mm512_reduce_add_ps(acc[q][j]);
}

CPU_AVX512_BF16 void w2_range_bf16_large(const uint8_t* blob, const float* h, int n, int r0, int r1,
                                         float* out, uint16_t* wbf, SplitScratch& split) {
    if (split.hbf.size() < (size_t) n * kW2PadStride) split.hbf.resize((size_t) n * kW2PadStride);
    uint16_t* hb = split.hbf.data();
    for (int j = 0; j < n; ++j) {
        const float* src = h + (size_t) j * kHidden;
        uint16_t* dst = hb + (size_t) j * kW2PadStride;
        int i = 0;
        for (; i + 16 <= kHidden; i += 16) {
            const __m512 v = _mm512_loadu_ps(src + i);
            const __m256i b = (__m256i) _mm512_cvtneps_pbh(v);
            _mm256_storeu_si256((__m256i*) (dst + i), b);
        }
        for (; i < kHidden; ++i) dst[i] = f32_to_bf16(src[i]);
    }
    const __m512i lut = bf16_lut();
    for (int r = r0; r < r1; r += 8) {
        for (int q = 0; q < 8; ++q) {
            const uint8_t* codes = blob + kW2Off + (size_t) (r + q) * (kHidden / 2);
            const uint8_t* scales = blob + kW2ScalesOff + (size_t) (r + q) * (kHidden / 32);
            uint16_t* dst = wbf + (size_t) q * kW2PadStride;
            for (int b = 0; b < kHidden / 32; ++b) {
                const __m512i w = decode_w_bf16_scaled(codes + b * 16, scales[b], lut);
                _mm512_storeu_si512((__m512i*) (dst + b * 32), w);
            }
        }
        int t = 0;
        for (; t + 4 <= n; t += 4) {
            w2_bf16_4rows<4>(wbf, hb, t, r, out);
            w2_bf16_4rows<4>(wbf + 4 * kW2PadStride, hb, t, r + 4, out);
        }
        if (t < n) {
            const int nt = n - t;
            if (nt == 1) {
                w2_bf16_4rows<1>(wbf, hb, t, r, out);
                w2_bf16_4rows<1>(wbf + 4 * kW2PadStride, hb, t, r + 4, out);
            } else if (nt == 2) {
                w2_bf16_4rows<2>(wbf, hb, t, r, out);
                w2_bf16_4rows<2>(wbf + 4 * kW2PadStride, hb, t, r + 4, out);
            } else {
                w2_bf16_4rows<3>(wbf, hb, t, r, out);
                w2_bf16_4rows<3>(wbf + 4 * kW2PadStride, hb, t, r + 4, out);
            }
        }
    }
}

CPU_AVX512_BF16 void w1_range_bf16_n1(const uint8_t* blob, const float* x, const int32_t* rows, int r0, int r1,
                                      float* h, SplitScratch& sp) {
    split3_bf16(x + (size_t) rows[0] * kLatent, kLatent, sp);
    const __m512i lut = bf16_lut();
    for (int r = r0; r < r1; r += 4) {
        const uint8_t* c0 = blob + (size_t) r * (kLatent / 2);
        const uint8_t* c1 = c0 + kLatent / 2;
        const uint8_t* c2 = c0 + kLatent;
        const uint8_t* c3 = c2 + kLatent / 2;
        const uint8_t* s0 = blob + kW1Bytes + (size_t) r * (kLatent / 32);
        const uint8_t* s1 = s0 + kLatent / 32;
        const uint8_t* s2 = s0 + kLatent / 16;
        const uint8_t* s3 = s2 + kLatent / 32;
        float v[4];
        dot4_bf16(c0, c1, c2, c3, s0, s1, s2, s3, kLatent, sp.hi.data(), sp.mid.data(), sp.lo.data(), lut, v);
        for (int q = 0; q < 4; ++q) h[r + q] = activate(v[q]);
    }
}

CPU_AVX512_BF16 void w2_range_bf16_n1(const uint8_t* blob, const float* h, int r0, int r1, float* out,
                                      SplitScratch& sp) {
    for (int i = 0; i < kHidden; i += 16) {
        const __m512 v = _mm512_loadu_ps(h + i);
        _mm256_storeu_si256((__m256i*) (sp.hi.data() + i), (__m256i) _mm512_cvtneps_pbh(v));
    }
    const __m512i lut = bf16_lut();
    for (int r = r0; r < r1; r += 4) {
        const uint8_t* c0 = blob + kW2Off + (size_t) r * (kHidden / 2);
        const uint8_t* c1 = c0 + kHidden / 2;
        const uint8_t* c2 = c0 + kHidden;
        const uint8_t* c3 = c2 + kHidden / 2;
        const uint8_t* s0 = blob + kW2ScalesOff + (size_t) r * (kHidden / 32);
        const uint8_t* s1 = s0 + kHidden / 32;
        const uint8_t* s2 = s0 + kHidden / 16;
        const uint8_t* s3 = s2 + kHidden / 32;
        float v[4];
        dot4_bf16_exact(c0, c1, c2, c3, s0, s1, s2, s3, kHidden, sp.hi.data(), lut, v);
        for (int q = 0; q < 4; ++q) out[r + q] = v[q];
    }
}

template <int NT>
CPU_AVX512 inline void w1_tile(const float* wrow, const float* x, const int32_t* rows, int t, int r, float* h,
                               __m512* accs) {
    for (int j = 0; j < NT; ++j) accs[j] = _mm512_setzero_ps();
    const float* xp[NT];
    for (int j = 0; j < NT; ++j) xp[j] = x + (size_t) rows[t + j] * kLatent;
    for (int k = 0; k < kLatent; k += 16) {
        const __m512 wv = _mm512_loadu_ps(wrow + k);
        for (int j = 0; j < NT; ++j)
            accs[j] = _mm512_fmadd_ps(wv, _mm512_loadu_ps(xp[j] + k), accs[j]);
    }
    for (int j = 0; j < NT; ++j) h[(size_t) (t + j) * kHidden + r] = activate(_mm512_reduce_add_ps(accs[j]));
}

template <int NT>
CPU_AVX512 inline void w2_tile(const float* wrow, const float* h, int t, float* out, int r, __m512* accs) {
    for (int j = 0; j < NT; ++j) accs[j] = _mm512_setzero_ps();
    for (int k = 0; k < kHidden; k += 16) {
        const __m512 wv = _mm512_loadu_ps(wrow + k);
        for (int j = 0; j < NT; ++j)
            accs[j] = _mm512_fmadd_ps(wv, _mm512_loadu_ps(h + (size_t) (t + j) * kHidden + k), accs[j]);
    }
    for (int j = 0; j < NT; ++j) out[(size_t) (t + j) * kLatent + r] = _mm512_reduce_add_ps(accs[j]);
}

template <int TB>
CPU_AVX512 inline void w1_block8(const float* wrow, const float* x, const int32_t* rows, int t, float* h, int r) {
    __m512 acc[8][TB];
    const float* xp[TB];
    for (int j = 0; j < TB; ++j) xp[j] = x + (size_t) rows[t + j] * kLatent;
    for (int q = 0; q < 8; ++q)
        for (int j = 0; j < TB; ++j) acc[q][j] = _mm512_setzero_ps();
    for (int k = 0; k < kLatent; k += 16) {
        __m512 xv[TB];
        for (int j = 0; j < TB; ++j) xv[j] = _mm512_loadu_ps(xp[j] + k);
        for (int q = 0; q < 8; ++q) {
            const __m512 wv = _mm512_loadu_ps(wrow + (size_t) q * kLatent + k);
            for (int j = 0; j < TB; ++j) acc[q][j] = _mm512_fmadd_ps(wv, xv[j], acc[q][j]);
        }
    }
    for (int q = 0; q < 8; ++q)
        for (int j = 0; j < TB; ++j)
            h[(size_t) (t + j) * kHidden + r + q] = activate(_mm512_reduce_add_ps(acc[q][j]));
}

template <int TB>
CPU_AVX512 inline void w2_block8(const float* wrow, const float* h, int t, float* out, int r) {
    __m512 acc[8][TB];
    for (int q = 0; q < 8; ++q)
        for (int j = 0; j < TB; ++j) acc[q][j] = _mm512_setzero_ps();
    for (int k = 0; k < kHidden; k += 16) {
        __m512 xv[TB];
        for (int j = 0; j < TB; ++j) xv[j] = _mm512_loadu_ps(h + (size_t) (t + j) * kHidden + k);
        for (int q = 0; q < 8; ++q) {
            const __m512 wv = _mm512_loadu_ps(wrow + (size_t) q * kHidden + k);
            for (int j = 0; j < TB; ++j) acc[q][j] = _mm512_fmadd_ps(wv, xv[j], acc[q][j]);
        }
    }
    for (int q = 0; q < 8; ++q)
        for (int j = 0; j < TB; ++j)
            out[(size_t) (t + j) * kLatent + r + q] = _mm512_reduce_add_ps(acc[q][j]);
}

template <int TB>
CPU_AVX512 inline void w1_block4(const float* wrow, const float* x, const int32_t* rows, int t, float* h, int r) {
    __m512 acc[4][TB];
    const float* xp[TB];
    for (int j = 0; j < TB; ++j) xp[j] = x + (size_t) rows[t + j] * kLatent;
    for (int q = 0; q < 4; ++q)
        for (int j = 0; j < TB; ++j) acc[q][j] = _mm512_setzero_ps();
    for (int k = 0; k < kLatent; k += 16) {
        __m512 xv[TB];
        for (int j = 0; j < TB; ++j) xv[j] = _mm512_loadu_ps(xp[j] + k);
        for (int q = 0; q < 4; ++q) {
            const __m512 wv = _mm512_loadu_ps(wrow + (size_t) q * kLatent + k);
            for (int j = 0; j < TB; ++j) acc[q][j] = _mm512_fmadd_ps(wv, xv[j], acc[q][j]);
        }
    }
    for (int q = 0; q < 4; ++q)
        for (int j = 0; j < TB; ++j)
            h[(size_t) (t + j) * kHidden + r + q] = activate(_mm512_reduce_add_ps(acc[q][j]));
}

template <int TB>
CPU_AVX512 inline void w2_block4(const float* wrow, const float* h, int t, float* out, int r) {
    __m512 acc[4][TB];
    for (int q = 0; q < 4; ++q)
        for (int j = 0; j < TB; ++j) acc[q][j] = _mm512_setzero_ps();
    for (int k = 0; k < kHidden; k += 16) {
        __m512 xv[TB];
        for (int j = 0; j < TB; ++j) xv[j] = _mm512_loadu_ps(h + (size_t) (t + j) * kHidden + k);
        for (int q = 0; q < 4; ++q) {
            const __m512 wv = _mm512_loadu_ps(wrow + (size_t) q * kHidden + k);
            for (int j = 0; j < TB; ++j) acc[q][j] = _mm512_fmadd_ps(wv, xv[j], acc[q][j]);
        }
    }
    for (int q = 0; q < 4; ++q)
        for (int j = 0; j < TB; ++j)
            out[(size_t) (t + j) * kLatent + r + q] = _mm512_reduce_add_ps(acc[q][j]);
}

template <int TB>
CPU_AVX512 void w1_range_fused(const uint8_t* blob, const float* x, const int32_t* rows, int r0, int r1,
                               float* h, __m512 lut) {
    const float* xp[TB];
    for (int j = 0; j < TB; ++j) xp[j] = x + (size_t) rows[j] * kLatent;
    for (int r = r0; r < r1; r += 4) {
        __m512 acc[4][TB];
        for (int q = 0; q < 4; ++q)
            for (int j = 0; j < TB; ++j) acc[q][j] = _mm512_setzero_ps();
        for (int b = 0; b < kLatent / 32; ++b) {
            __m512 x0[TB], x1[TB];
            for (int j = 0; j < TB; ++j) {
                x0[j] = _mm512_loadu_ps(xp[j] + b * 32);
                x1[j] = _mm512_loadu_ps(xp[j] + b * 32 + 16);
            }
            for (int q = 0; q < 4; ++q) {
                const uint8_t* codes = blob + (size_t) (r + q) * (kLatent / 2) + b * 16;
                const uint8_t* scales = blob + kW1Bytes + (size_t) (r + q) * (kLatent / 32);
                __m512 w0, w1;
                decode32(codes, lut, w0, w1);
                const __m512 sc = _mm512_set1_ps(scale_f(scales[b]));
                w0 = _mm512_mul_ps(w0, sc);
                w1 = _mm512_mul_ps(w1, sc);
                for (int j = 0; j < TB; ++j) {
                    acc[q][j] = _mm512_fmadd_ps(w0, x0[j], acc[q][j]);
                    acc[q][j] = _mm512_fmadd_ps(w1, x1[j], acc[q][j]);
                }
            }
        }
        for (int q = 0; q < 4; ++q)
            for (int j = 0; j < TB; ++j)
                h[(size_t) j * kHidden + r + q] = activate(_mm512_reduce_add_ps(acc[q][j]));
    }
}

template <int TB>
CPU_AVX512 void w2_range_fused(const uint8_t* blob, const float* h, int r0, int r1, float* out, __m512 lut) {
    const float* hp[TB];
    for (int j = 0; j < TB; ++j) hp[j] = h + (size_t) j * kHidden;
    for (int r = r0; r < r1; r += 4) {
        __m512 acc[4][TB];
        for (int q = 0; q < 4; ++q)
            for (int j = 0; j < TB; ++j) acc[q][j] = _mm512_setzero_ps();
        for (int b = 0; b < kHidden / 32; ++b) {
            __m512 x0[TB], x1[TB];
            for (int j = 0; j < TB; ++j) {
                x0[j] = _mm512_loadu_ps(hp[j] + b * 32);
                x1[j] = _mm512_loadu_ps(hp[j] + b * 32 + 16);
            }
            for (int q = 0; q < 4; ++q) {
                const uint8_t* codes = blob + kW2Off + (size_t) (r + q) * (kHidden / 2) + b * 16;
                const uint8_t* scales = blob + kW2ScalesOff + (size_t) (r + q) * (kHidden / 32);
                __m512 w0, w1;
                decode32(codes, lut, w0, w1);
                const __m512 sc = _mm512_set1_ps(scale_f(scales[b]));
                w0 = _mm512_mul_ps(w0, sc);
                w1 = _mm512_mul_ps(w1, sc);
                for (int j = 0; j < TB; ++j) {
                    acc[q][j] = _mm512_fmadd_ps(w0, x0[j], acc[q][j]);
                    acc[q][j] = _mm512_fmadd_ps(w1, x1[j], acc[q][j]);
                }
            }
        }
        for (int q = 0; q < 4; ++q)
            for (int j = 0; j < TB; ++j)
                out[(size_t) j * kLatent + r + q] = _mm512_reduce_add_ps(acc[q][j]);
    }
}

template <int NT>
CPU_AVX512_BF16 void w2_range_bf16(const uint8_t* blob, const float* h, int r0, int r1, float* out, uint16_t* hb) {
    for (int j = 0; j < NT; ++j) {
        const float* src = h + (size_t) j * kHidden;
        uint16_t* dst = hb + (size_t) j * kW2PadStride;
        int i = 0;
        for (; i + 16 <= kHidden; i += 16) {
            const __m512 v = _mm512_loadu_ps(src + i);
            const __m256i b = (__m256i) _mm512_cvtneps_pbh(v);
            _mm256_storeu_si256((__m256i*) (dst + i), b);
        }
        for (; i < kHidden; ++i) dst[i] = f32_to_bf16(src[i]);
    }
    const __m512i lut = bf16_lut();
    for (int r = r0; r < r1; r += 4) {
        __m512 acc[4][NT];
        for (int q = 0; q < 4; ++q)
            for (int j = 0; j < NT; ++j) acc[q][j] = _mm512_setzero_ps();
        for (int b = 0; b < kHidden / 32; ++b) {
            __m512bh hv[NT];
            for (int j = 0; j < NT; ++j)
                hv[j] = (__m512bh) _mm512_loadu_si512(hb + (size_t) j * kW2PadStride + b * 32);
            for (int q = 0; q < 4; ++q) {
                const uint8_t* codes = blob + kW2Off + (size_t) (r + q) * (kHidden / 2) + b * 16;
                const uint8_t* scales = blob + kW2ScalesOff + (size_t) (r + q) * (kHidden / 32);
                const __m512i w = decode_w_bf16(codes, lut);
                const __m512 sc = _mm512_set1_ps(scale_f(scales[b]));
                for (int j = 0; j < NT; ++j) {
                    const __m512 g = _mm512_dpbf16_ps(_mm512_setzero_ps(), (__m512bh) w, hv[j]);
                    acc[q][j] = _mm512_fmadd_ps(g, sc, acc[q][j]);
                }
            }
        }
        for (int q = 0; q < 4; ++q)
            for (int j = 0; j < NT; ++j)
                out[(size_t) j * kLatent + r + q] = _mm512_reduce_add_ps(acc[q][j]);
    }
}

CPU_AVX512 void w1_range(const uint8_t* blob, const float* x, const int32_t* rows, int n, int r0, int r1,
                         float* wrow, float* h, SplitScratch* split) {
    const __m512 lut = e2m1_lut();
    __m512 accs[8];
    if (n == 1 && split != nullptr && host_avx512_bf16_ok() && ((r1 - r0) & 3) == 0) {
        w1_range_bf16_n1(blob, x, rows, r0, r1, h, *split);
        return;
    }
    if (n == 1) {
        const float* xp = x + (size_t) rows[0] * kLatent;
        int r = r0;
        for (; r + 2 <= r1; r += 2) {
            const uint8_t* c0 = blob + (size_t) r * (kLatent / 2);
            const uint8_t* c1 = c0 + kLatent / 2;
            const uint8_t* s0 = blob + kW1Bytes + (size_t) r * (kLatent / 32);
            const uint8_t* s1 = s0 + kLatent / 32;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
            for (int b = 0; b < kLatent / 32; ++b) {
                __m512 q0, q1;
                decode32(c0 + b * 16, lut, q0, q1);
                __m512 p0, p1;
                decode32(c1 + b * 16, lut, p0, p1);
                const __m512 sc0 = _mm512_set1_ps(scale_f(s0[b]));
                const __m512 sc1 = _mm512_set1_ps(scale_f(s1[b]));
                const __m512 x0 = _mm512_loadu_ps(xp + b * 32);
                const __m512 x1 = _mm512_loadu_ps(xp + b * 32 + 16);
                a0 = _mm512_fmadd_ps(_mm512_mul_ps(q0, sc0), x0, a0);
                a1 = _mm512_fmadd_ps(_mm512_mul_ps(q1, sc0), x1, a1);
                b0 = _mm512_fmadd_ps(_mm512_mul_ps(p0, sc1), x0, b0);
                b1 = _mm512_fmadd_ps(_mm512_mul_ps(p1, sc1), x1, b1);
            }
            h[r] = activate(_mm512_reduce_add_ps(_mm512_add_ps(a0, a1)));
            h[r + 1] = activate(_mm512_reduce_add_ps(_mm512_add_ps(b0, b1)));
        }
        for (; r < r1; ++r) {
            const uint8_t* codes = blob + (size_t) r * (kLatent / 2);
            const uint8_t* scales = blob + kW1Bytes + (size_t) r * (kLatent / 32);
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            for (int b = 0; b < kLatent / 32; ++b) {
                __m512 q0, q1;
                decode32(codes + b * 16, lut, q0, q1);
                const __m512 s = _mm512_set1_ps(scale_f(scales[b]));
                a0 = _mm512_fmadd_ps(_mm512_mul_ps(q0, s), _mm512_loadu_ps(xp + b * 32), a0);
                a1 = _mm512_fmadd_ps(_mm512_mul_ps(q1, s), _mm512_loadu_ps(xp + b * 32 + 16), a1);
            }
            h[r] = activate(_mm512_reduce_add_ps(_mm512_add_ps(a0, a1)));
        }
        return;
    }
    if (n >= 2 && n <= 4 && ((r1 - r0) & 3) == 0) {
        if (n == 2) w1_range_fused<2>(blob, x, rows, r0, r1, h, lut);
        else if (n == 3) w1_range_fused<3>(blob, x, rows, r0, r1, h, lut);
        else w1_range_fused<4>(blob, x, rows, r0, r1, h, lut);
        return;
    }
    if (n == 4) {
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            for (int q = 0; q < 4; ++q)
                decode_row(blob + (size_t) (r + q) * (kLatent / 2),
                           blob + kW1Bytes + (size_t) (r + q) * (kLatent / 32), kLatent,
                           wrow + (size_t) q * kLatent, lut);
            w1_block4<4>(wrow, x, rows, 0, h, r);
        }
        for (; r < r1; ++r) {
            decode_row(blob + (size_t) r * (kLatent / 2), blob + kW1Bytes + (size_t) r * (kLatent / 32), kLatent,
                       wrow, lut);
            w1_tile<4>(wrow, x, rows, 0, r, h, accs);
        }
        return;
    }
    int r = r0;
    for (; r + 8 <= r1; r += 8) {
        for (int q = 0; q < 8; ++q)
            decode_row(blob + (size_t) (r + q) * (kLatent / 2),
                       blob + kW1Bytes + (size_t) (r + q) * (kLatent / 32), kLatent, wrow + (size_t) q * kLatent,
                       lut);
        int t = 0;
        for (; t + 3 <= n; t += 3) w1_block8<3>(wrow, x, rows, t, h, r);
        if (t + 2 <= n) { w1_block8<2>(wrow, x, rows, t, h, r); t += 2; }
        if (t < n) w1_block8<1>(wrow, x, rows, t, h, r);
    }
    for (; r < r1; ++r) {
        decode_row(blob + (size_t) r * (kLatent / 2), blob + kW1Bytes + (size_t) r * (kLatent / 32), kLatent, wrow,
                   lut);
        int t = 0;
        for (; t + 8 <= n; t += 8) w1_tile<8>(wrow, x, rows, t, r, h, accs);
        if (t + 4 <= n) { w1_tile<4>(wrow, x, rows, t, r, h, accs); t += 4; }
        if (t + 2 <= n) { w1_tile<2>(wrow, x, rows, t, r, h, accs); t += 2; }
        for (; t < n; ++t) w1_tile<1>(wrow, x, rows, t, r, h, accs);
    }
}

CPU_AVX512 void w2_range(const uint8_t* blob, const float* h, int n, int r0, int r1, float* wrow, float* out,
                         SplitScratch* split) {
    const __m512 lut = e2m1_lut();
    __m512 accs[8];
    if (n == 1 && split != nullptr && host_avx512_bf16_ok() && ((r1 - r0) & 3) == 0) {
        w2_range_bf16_n1(blob, h, r0, r1, out, *split);
        return;
    }
    if (n == 1) {
        int r = r0;
        for (; r + 2 <= r1; r += 2) {
            const uint8_t* c0 = blob + kW2Off + (size_t) r * (kHidden / 2);
            const uint8_t* c1 = c0 + kHidden / 2;
            const uint8_t* s0 = blob + kW2ScalesOff + (size_t) r * (kHidden / 32);
            const uint8_t* s1 = s0 + kHidden / 32;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
            for (int b = 0; b < kHidden / 32; ++b) {
                __m512 q0, q1;
                decode32(c0 + b * 16, lut, q0, q1);
                __m512 p0, p1;
                decode32(c1 + b * 16, lut, p0, p1);
                const __m512 sc0 = _mm512_set1_ps(scale_f(s0[b]));
                const __m512 sc1 = _mm512_set1_ps(scale_f(s1[b]));
                const __m512 x0 = _mm512_loadu_ps(h + b * 32);
                const __m512 x1 = _mm512_loadu_ps(h + b * 32 + 16);
                a0 = _mm512_fmadd_ps(_mm512_mul_ps(q0, sc0), x0, a0);
                a1 = _mm512_fmadd_ps(_mm512_mul_ps(q1, sc0), x1, a1);
                b0 = _mm512_fmadd_ps(_mm512_mul_ps(p0, sc1), x0, b0);
                b1 = _mm512_fmadd_ps(_mm512_mul_ps(p1, sc1), x1, b1);
            }
            out[r] = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
            out[r + 1] = _mm512_reduce_add_ps(_mm512_add_ps(b0, b1));
        }
        for (; r < r1; ++r) {
            const uint8_t* codes = blob + kW2Off + (size_t) r * (kHidden / 2);
            const uint8_t* scales = blob + kW2ScalesOff + (size_t) r * (kHidden / 32);
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            for (int b = 0; b < kHidden / 32; ++b) {
                __m512 q0, q1;
                decode32(codes + b * 16, lut, q0, q1);
                const __m512 s = _mm512_set1_ps(scale_f(scales[b]));
                a0 = _mm512_fmadd_ps(_mm512_mul_ps(q0, s), _mm512_loadu_ps(h + b * 32), a0);
                a1 = _mm512_fmadd_ps(_mm512_mul_ps(q1, s), _mm512_loadu_ps(h + b * 32 + 16), a1);
            }
            out[r] = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
        }
        return;
    }
    if (n >= 5 && split != nullptr && wrow != nullptr && host_avx512_bf16_ok() && ((r1 - r0) & 7) == 0) {
        w2_range_bf16_large(blob, h, n, r0, r1, out, reinterpret_cast<uint16_t*>(wrow), *split);
        return;
    }
    if (n >= 2 && n <= 4 && ((r1 - r0) & 3) == 0) {
        if (host_avx512_bf16_ok() && wrow != nullptr) {
            uint16_t* hb = reinterpret_cast<uint16_t*>(wrow);
            if (n == 2) w2_range_bf16<2>(blob, h, r0, r1, out, hb);
            else if (n == 3) w2_range_bf16<3>(blob, h, r0, r1, out, hb);
            else w2_range_bf16<4>(blob, h, r0, r1, out, hb);
        } else if (n == 2) {
            w2_range_fused<2>(blob, h, r0, r1, out, lut);
        } else if (n == 3) {
            w2_range_fused<3>(blob, h, r0, r1, out, lut);
        } else {
            w2_range_fused<4>(blob, h, r0, r1, out, lut);
        }
        return;
    }
    if (n == 4) {
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            for (int q = 0; q < 4; ++q)
                decode_row(blob + kW2Off + (size_t) (r + q) * (kHidden / 2),
                           blob + kW2ScalesOff + (size_t) (r + q) * (kHidden / 32), kHidden,
                           wrow + (size_t) q * kHidden, lut);
            w2_block4<4>(wrow, h, 0, out, r);
        }
        for (; r < r1; ++r) {
            decode_row(blob + kW2Off + (size_t) r * (kHidden / 2),
                       blob + kW2ScalesOff + (size_t) r * (kHidden / 32), kHidden, wrow, lut);
            w2_tile<4>(wrow, h, 0, out, r, accs);
        }
        return;
    }
    int r = r0;
    for (; r + 8 <= r1; r += 8) {
        for (int q = 0; q < 8; ++q)
            decode_row(blob + kW2Off + (size_t) (r + q) * (kHidden / 2),
                       blob + kW2ScalesOff + (size_t) (r + q) * (kHidden / 32), kHidden,
                       wrow + (size_t) q * kHidden, lut);
        int t = 0;
        for (; t + 3 <= n; t += 3) w2_block8<3>(wrow, h, t, out, r);
        if (t + 2 <= n) { w2_block8<2>(wrow, h, t, out, r); t += 2; }
        if (t < n) w2_block8<1>(wrow, h, t, out, r);
    }
    for (; r < r1; ++r) {
        decode_row(blob + kW2Off + (size_t) r * (kHidden / 2), blob + kW2ScalesOff + (size_t) r * (kHidden / 32),
                   kHidden, wrow, lut);
        int t = 0;
        for (; t + 8 <= n; t += 8) w2_tile<8>(wrow, h, t, out, r, accs);
        if (t + 4 <= n) { w2_tile<4>(wrow, h, t, out, r, accs); t += 4; }
        if (t + 2 <= n) { w2_tile<2>(wrow, h, t, out, r, accs); t += 2; }
        for (; t < n; ++t) w2_tile<1>(wrow, h, t, out, r, accs);
    }
}

CPU_AVX512 void expert_kernel(const uint8_t* blob, const float* x, const int32_t* rows, int n, float* out,
                              float* wrow, float* h, SplitScratch& split) {
    w1_range(blob, x, rows, n, 0, kHidden, wrow, h, &split);
    w2_range(blob, h, n, 0, kLatent, wrow, out, &split);
}

struct Scratch {
    AlignedFloatVector wrow;
    SplitScratch split;
};

bool host_avx512_ok() {
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    static const bool ok = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq");
    return ok;
#else
    return false;
#endif
}

bool host_avx512_bf16_ok() {
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    static const bool ok = host_avx512_ok() && __builtin_cpu_supports("avx512bf16");
    return ok;
#else
    return false;
#endif
}

}  // namespace

struct CpuExpertPool::Impl {
    static constexpr int kMaxGroups = 512;
    struct GroupState {
        std::atomic<int> w1_done{0};
        std::atomic<int> next2{0};
        std::atomic<int> ready{0};
        int w1_total = 0;
        int w2_begin = 0;
        int w2_count = 0;
    };
    bool usable = false;
    int workers = 0;
    std::vector<std::thread> threads;
    std::vector<Scratch> scratch;
    Scratch main_scratch;
    std::mutex mu;
    std::condition_variable wake, done;
    bool stop = false;
    uint64_t epoch = 0;
    bool running = false;
    std::vector<CpuTask> w1, w2;
    std::atomic<int> next1{0}, completed{0};
    int total_tasks = 0;
    GroupState groups[kMaxGroups];
    std::atomic<int> active{0};
    int idle = 0;

    void run_tasks(Scratch& s) {
        bool finish = false;
        for (;;) {
            const int i = next1.fetch_add(1, std::memory_order_relaxed);
            if (i < (int) w1.size()) {
                const CpuTask& task = w1[(size_t) i];
                w1_range(task.blob, task.x, task.rows, task.n, task.row0, task.row1, s.wrow.data(), task.h,
                         &s.split);
                const int g = task.group;
                GroupState& gs = groups[g];
                if (gs.w1_done.fetch_add(1, std::memory_order_acq_rel) + 1 == gs.w1_total)
                    gs.ready.store(1, std::memory_order_release);
                if (completed.fetch_add(1, std::memory_order_acq_rel) + 1 == total_tasks) {
                    finish = true;
                    break;
                }
                continue;
            }
            bool worked = false;
            for (int g = 0; g <= max_group; ++g) {
                GroupState& gs = groups[g];
                if (gs.w2_count == 0 || !gs.ready.load(std::memory_order_acquire)) continue;
                const int j = gs.next2.fetch_add(1, std::memory_order_relaxed);
                if (j >= gs.w2_count) continue;
                const CpuTask& task = w2[(size_t) (gs.w2_begin + j)];
                w2_range(task.blob, task.h, task.n, task.row0, task.row1, s.wrow.data(), task.out, &s.split);
                worked = true;
                if (completed.fetch_add(1, std::memory_order_acq_rel) + 1 == total_tasks) finish = true;
                break;
            }
            if (finish) break;
            if (worked) continue;
            if (completed.load(std::memory_order_acquire) >= total_tasks) break;
            _mm_pause();
            std::this_thread::yield();
        }
    }

    void worker(int id) {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mu);
                wake.wait(lock, [&] { return stop || epoch != seen; });
                if (stop) return;
                seen = epoch;
            }
            const int active_now = active.load(std::memory_order_acquire);
            if (id < active_now) run_tasks(scratch[(size_t) id]);
            std::lock_guard<std::mutex> lock(mu);
            ++idle;
            if (idle == workers) done.notify_all();
        }
    }
    int max_group = 0;
};

CpuExpertPool::CpuExpertPool(int workers, bool enabled) : impl_(std::make_unique<Impl>()) {
    const char* off = std::getenv("HALO_MISTRAL_CPU");
    if (!enabled || (off != nullptr && *off != '\0' && std::strcmp(off, "0") == 0)) return;
    if (!host_avx512_ok()) return;
    const int count = std::max(1, std::min(workers, 64));
    impl_->workers = count;
    impl_->active.store(count, std::memory_order_relaxed);
    impl_->scratch.resize((size_t) count);
    for (int i = 0; i < count; ++i) {
        impl_->scratch[(size_t) i].wrow.resize(8 * kHidden);
        impl_->scratch[(size_t) i].split.hi.resize(kHidden);
        impl_->scratch[(size_t) i].split.mid.resize(kHidden);
        impl_->scratch[(size_t) i].split.lo.resize(kHidden);
    }
    impl_->main_scratch.wrow.resize(8 * kHidden);
    impl_->main_scratch.split.hi.resize(kHidden);
    impl_->main_scratch.split.mid.resize(kHidden);
    impl_->main_scratch.split.lo.resize(kHidden);
    impl_->threads.reserve((size_t) count);
    for (int i = 0; i < count; ++i)
        impl_->threads.emplace_back([this, i] { impl_->worker(i); });
    impl_->usable = true;
}

CpuExpertPool::~CpuExpertPool() {
    if (!impl_) return;
    {
        std::lock_guard<std::mutex> lock(impl_->mu);
        impl_->stop = true;
        impl_->epoch++;
    }
    impl_->wake.notify_all();
    for (std::thread& t : impl_->threads)
        if (t.joinable()) t.join();
}

bool CpuExpertPool::usable() const { return impl_->usable; }
int CpuExpertPool::workers() const { return impl_->workers; }
int CpuExpertPool::active_workers() const { return impl_->active.load(std::memory_order_relaxed); }

void CpuExpertPool::set_active_workers(int workers) {
    if (!impl_->usable) return;
    const int value = std::max(1, std::min(workers, impl_->workers));
    std::unique_lock<std::mutex> lock(impl_->mu);
    if (impl_->running) {
        impl_->done.wait(lock, [&] { return impl_->idle == impl_->workers; });
        impl_->running = false;
    }
    impl_->active.store(value, std::memory_order_release);
}

bool cpu_expert_usable() { return host_avx512_ok(); }

void cpu_mxfp4_expert_once(const uint8_t* blob, const float* x, const int32_t* rows, int n, float* out) {
    if (!cpu_expert_usable() || n <= 0) return;
    AlignedFloatVector wrow(8 * kHidden), h((size_t) n * kHidden);
    Scratch scratch;
    scratch.split.hi.resize(kHidden);
    scratch.split.mid.resize(kHidden);
    scratch.split.lo.resize(kHidden);
    expert_kernel(blob, x, rows, n, out, wrow.data(), h.data(), scratch.split);
}

double cpu_mxfp4_probe_us(CpuExpertPool& pool, const uint8_t* const* blobs, size_t n_blobs, int entries) {
    if (!pool.usable() || blobs == nullptr || n_blobs == 0 || entries < 1) return -1.0;
    constexpr int kIters = 24;
    std::vector<float> x(kLatent);
    for (int i = 0; i < kLatent; ++i) x[(size_t) i] = (float) ((i % 17) - 8) / 32.0f;
    AlignedFloatVector h((size_t) entries * kHidden);
    std::vector<float> out((size_t) entries * kLatent);
    const int32_t rows = 0;
    std::vector<double> us;
    us.reserve(kIters);
    size_t pick = 0;
    for (int it = 0; it < kIters + 2; ++it) {
        std::vector<CpuTask> w1, w2;
        w1.reserve((size_t) entries * 8);
        w2.reserve((size_t) entries * 6);
        for (int j = 0; j < entries; ++j) {
            const uint8_t* blob = blobs[pick++ % n_blobs];
            float* hj = h.data() + (size_t) j * kHidden;
            float* oj = out.data() + (size_t) j * kLatent;
            for (int r0 = 0; r0 < kHidden; r0 += 512)
                w1.push_back({blob, x.data(), &rows, 1, r0, std::min(kHidden, r0 + 512), hj, nullptr, j});
            for (int r0 = 0; r0 < kLatent; r0 += 128)
                w2.push_back({blob, nullptr, nullptr, 1, r0, std::min(kLatent, r0 + 128), hj, oj, j});
        }
        const auto t0 = std::chrono::steady_clock::now();
        pool.start(w1, w2);
        pool.wait();
        if (it >= 2)
            us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(us.begin(), us.end());
    return us[us.size() / 2];
}

void CpuExpertPool::start(const std::vector<CpuTask>& w1, const std::vector<CpuTask>& w2) {
    if (!impl_->usable || (w1.empty() && w2.empty())) return;
    {
        std::lock_guard<std::mutex> lock(impl_->mu);
        impl_->w1 = w1;
        impl_->w2 = w2;
        impl_->next1.store(0, std::memory_order_relaxed);
        impl_->completed.store(0, std::memory_order_relaxed);
        impl_->total_tasks = (int) w1.size() + (int) w2.size();
        int max_group = 0;
        for (const CpuTask& t : w1) max_group = std::max(max_group, t.group);
        for (const CpuTask& t : w2) max_group = std::max(max_group, t.group);
        if (max_group >= Impl::kMaxGroups) max_group = Impl::kMaxGroups - 1;
        impl_->max_group = max_group;
        for (int g = 0; g <= max_group; ++g) {
            Impl::GroupState& gs = impl_->groups[g];
            gs.w1_done.store(0, std::memory_order_relaxed);
            gs.next2.store(0, std::memory_order_relaxed);
            gs.ready.store(0, std::memory_order_relaxed);
            gs.w1_total = 0;
            gs.w2_begin = 0;
            gs.w2_count = 0;
        }
        for (const CpuTask& t : w1) ++impl_->groups[t.group].w1_total;
        for (int i = 0; i < (int) w2.size(); ++i) {
            Impl::GroupState& gs = impl_->groups[w2[(size_t) i].group];
            if (gs.w2_count == 0) gs.w2_begin = i;
            ++gs.w2_count;
        }
        for (int g = 0; g <= max_group; ++g)
            if (impl_->groups[g].w1_total == 0) impl_->groups[g].ready.store(1, std::memory_order_relaxed);
        impl_->idle = 0;
        impl_->epoch++;
        impl_->running = true;
    }
    impl_->wake.notify_all();
}

void CpuExpertPool::wait() {
    if (!impl_->usable || !impl_->running) return;
    impl_->run_tasks(impl_->main_scratch);
    std::unique_lock<std::mutex> lock(impl_->mu);
    impl_->done.wait(lock, [&] { return impl_->idle == impl_->workers; });
    impl_->running = false;
}

}  // namespace halo::models::mistral5
