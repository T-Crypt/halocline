#include "cpu_expert.hpp"

#include "halo/kernels/cpu/expert_layout.hpp"
#include "halo/kernels/cpu/iq_avx512.hpp"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

CPU_AVX512 inline __m512 bf_round_ps(__m512 x) {
    const __m512i u = _mm512_castps_si512(x);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    const __m512i rnd = _mm512_and_si512(
        _mm512_add_epi32(_mm512_add_epi32(u, lsb), _mm512_set1_epi32(0x7fff)),
        _mm512_set1_epi32((int) 0xffff0000u));
    const __mmask16 nanm = _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q);
    if (nanm) [[unlikely]] {
        const __m512i nan_bits = _mm512_or_si512(
            _mm512_and_si512(u, _mm512_set1_epi32((int) 0xffff0000u)), _mm512_set1_epi32(64 << 16));
        return _mm512_castsi512_ps(_mm512_mask_mov_epi32(rnd, nanm, nan_bits));
    }
    return _mm512_castsi512_ps(rnd);
}

CPU_AVX512 inline __m512 tanh_ps(__m512 x) {
    const __m512 absx = _mm512_abs_ps(x);
    const __mmask16 small = _mm512_cmp_ps_mask(absx, _mm512_set1_ps(0.5f), _CMP_LT_OQ);
    const __m512 y = _mm512_min_ps(absx, _mm512_set1_ps(10.f));
    const __m512 two_y = _mm512_add_ps(y, y);
    const __m512 z = _mm512_mul_ps(y, _mm512_set1_ps(2.8853900817779268f));
    const __m512 n = _mm512_roundscale_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.6931471805599453f), two_y);
    __m512 p = _mm512_set1_ps(1.f / 5040.f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.f / 720.f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.f / 120.f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.f / 24.f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.f / 6.f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.f));
    const __m512i ni = _mm512_cvtps_epi32(n);
    const __m512i scale_i = _mm512_slli_epi32(_mm512_add_epi32(ni, _mm512_set1_epi32(127)), 23);
    const __m512 e = _mm512_mul_ps(p, _mm512_castsi512_ps(scale_i));
    const __m512 one = _mm512_set1_ps(1.f);
    const __m512 tlarge = _mm512_div_ps(_mm512_sub_ps(e, one), _mm512_add_ps(e, one));
    const __m512 x2 = _mm512_mul_ps(x, x);
    __m512 q = _mm512_set1_ps(0.000239129f);
    q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(0.000590027f));
    q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(-0.00145573f));
    q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(0.00359213f));
    q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(-0.00886324f));
    q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(0.02186949f));
    q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(-0.05396825f));
    q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(0.13333333f));
    q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(-0.33333333f));
    const __m512 smallv = _mm512_fmadd_ps(_mm512_mul_ps(x, x2), q, x);
    const __m512 mag = _mm512_mask_blend_ps(small, tlarge, smallv);
    const __m512 res = _mm512_or_ps(mag, _mm512_and_ps(x, _mm512_set1_ps(-0.0f)));
    const __mmask16 nanm = _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q);
    return nanm ? _mm512_mask_mov_ps(res, nanm, x) : res;
}

CPU_AVX512 inline __m512 activate_ps(__m512 s) {
    const __m512 cl =
        _mm512_mul_ps(tanh_ps(_mm512_mul_ps(s, _mm512_set1_ps(0.0625f))), _mm512_set1_ps(16.f));
    const __m512 cb = bf_round_ps(cl);
    const __m512 r = _mm512_max_ps(cb, _mm512_setzero_ps());
    return bf_round_ps(_mm512_mul_ps(r, r));
}

CPU_AVX512 inline void activate4(float* dst, float a0, float a1, float a2, float a3) {
    const __m512 x = _mm512_setr_ps(a0, a1, a2, a3, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);
    _mm512_mask_storeu_ps(dst, (__mmask16) 0x0f, activate_ps(x));
}

CPU_AVX512 inline void activate8(float* dst, float a0, float a1, float a2, float a3, float a4, float a5,
                                 float a6, float a7) {
    const __m512 x = _mm512_setr_ps(a0, a1, a2, a3, a4, a5, a6, a7, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);
    _mm512_mask_storeu_ps(dst, (__mmask16) 0xff, activate_ps(x));
}

struct SplitScratch {
    AlignedU16Vector hi, mid, lo, hbf, w1w, w1x;
};

bool host_avx512_bf16_ok();
bool cpu_bf16_w1_on();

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
        if (b + 2 < width / 32) {
            const int nb = (b + 2) * 16;
            _mm_prefetch((const char*) (c0 + nb), _MM_HINT_T0);
            _mm_prefetch((const char*) (c1 + nb), _MM_HINT_T0);
            _mm_prefetch((const char*) (c2 + nb), _MM_HINT_T0);
            _mm_prefetch((const char*) (c3 + nb), _MM_HINT_T0);
        }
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
        if (b + 2 < width / 32) {
            const int nb = (b + 2) * 16;
            _mm_prefetch((const char*) (c0 + nb), _MM_HINT_T0);
            _mm_prefetch((const char*) (c1 + nb), _MM_HINT_T0);
            _mm_prefetch((const char*) (c2 + nb), _MM_HINT_T0);
            _mm_prefetch((const char*) (c3 + nb), _MM_HINT_T0);
        }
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
        activate4(h + r, v[0], v[1], v[2], v[3]);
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
    for (int j = 0; j < TB; ++j) {
        float v[8];
        for (int q = 0; q < 8; ++q) v[q] = _mm512_reduce_add_ps(acc[q][j]);
        activate8(h + (size_t) (t + j) * kHidden + r, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
    }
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
CPU_AVX512_BF16 inline void w1_bf16_block8(const uint16_t* w8, const uint16_t* xb, int t, float* h, int r) {
    __m512 acc[8][TB];
    for (int q = 0; q < 8; ++q)
        for (int j = 0; j < TB; ++j) acc[q][j] = _mm512_setzero_ps();
    for (int k = 0; k < kLatent; k += 32) {
        __m512bh xv[TB];
        for (int j = 0; j < TB; ++j)
            xv[j] = (__m512bh) _mm512_loadu_si512((const void*) (xb + (size_t) j * kLatent + k));
        for (int q = 0; q < 8; ++q) {
            const __m512bh wv = (__m512bh) _mm512_loadu_si512((const void*) (w8 + (size_t) q * kLatent + k));
            for (int j = 0; j < TB; ++j) acc[q][j] = _mm512_dpbf16_ps(acc[q][j], wv, xv[j]);
        }
    }
    for (int j = 0; j < TB; ++j) {
        float v[8];
#if defined(__clang__)
#pragma unroll
#endif
        for (int q = 0; q < 8; ++q) v[q] = _mm512_reduce_add_ps(acc[q][j]);
        activate8(h + (size_t) (t + j) * kHidden + r, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
    }
}

CPU_AVX512_BF16 void w1_range_bf16_multi(const uint8_t* blob, const float* x, const int32_t* rows, int n, int r0,
                                         int r1, float* h, SplitScratch& sp) {
    if (sp.w1w.size() < (size_t) 8 * kLatent) sp.w1w.resize((size_t) 8 * kLatent);
    if (sp.w1x.size() < (size_t) n * kLatent) sp.w1x.resize((size_t) n * kLatent);
    uint16_t* w8 = sp.w1w.data();
    uint16_t* xb = sp.w1x.data();
    for (int j = 0; j < n; ++j) {
        const float* src = x + (size_t) rows[j] * kLatent;
        uint16_t* dst = xb + (size_t) j * kLatent;
        for (int k = 0; k < kLatent; k += 16) {
            const __m512 v = _mm512_loadu_ps(src + k);
            _mm256_storeu_si256((__m256i*) (dst + k), (__m256i) _mm512_cvtneps_pbh(v));
        }
    }
    const __m512i lut = bf16_lut();
    for (int r = r0; r + 8 <= r1; r += 8) {
        for (int q = 0; q < 8; ++q) {
            const int row = r + q;
            const uint8_t* codes = blob + (size_t) row * (kLatent / 2);
            const uint8_t* scales = blob + kW1Bytes + (size_t) row * (kLatent / 32);
            uint16_t* dst = w8 + (size_t) q * kLatent;
            for (int b = 0; b < kLatent / 32; ++b) {
                const __m512i w = decode_w_bf16_scaled(codes + b * 16, scales[b], lut);
                _mm512_storeu_si512((void*) (dst + b * 32), w);
            }
        }
        int t = 0;
        for (; t + 3 <= n; t += 3) w1_bf16_block8<3>(w8, xb + (size_t) t * kLatent, t, h, r);
        if (t + 2 <= n) {
            w1_bf16_block8<2>(w8, xb + (size_t) t * kLatent, t, h, r);
            t += 2;
        }
        if (t < n) w1_bf16_block8<1>(w8, xb + (size_t) t * kLatent, t, h, r);
    }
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
    for (int j = 0; j < TB; ++j) {
        float v[4];
        for (int q = 0; q < 4; ++q) v[q] = _mm512_reduce_add_ps(acc[q][j]);
        activate4(h + (size_t) (t + j) * kHidden + r, v[0], v[1], v[2], v[3]);
    }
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
        for (int j = 0; j < TB; ++j) {
            float v[4];
            for (int q = 0; q < 4; ++q) v[q] = _mm512_reduce_add_ps(acc[q][j]);
            activate4(h + (size_t) j * kHidden + r, v[0], v[1], v[2], v[3]);
        }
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
            if (b + 2 < kHidden / 32) {
                const int nb = (b + 2) * 16;
                for (int q = 0; q < 4; ++q)
                    _mm_prefetch((const char*) (blob + kW2Off + (size_t) (r + q) * (kHidden / 2) + nb),
                                 _MM_HINT_T0);
            }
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
    if (n >= 8 && split != nullptr && cpu_bf16_w1_on() && host_avx512_bf16_ok() && (r0 & 7) == 0 &&
        ((r1 - r0) & 7) == 0) {
        w1_range_bf16_multi(blob, x, rows, n, r0, r1, h, *split);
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

// ---- sparse W_down over the column-major layout (mxfp4_permute_down_colmajor_host) ----
// W2 groups of 32 input columns hold 768 scales followed by 32 columns of nibbles; column j byte ch*32+k
// stores row ch*64+k in its low nibble and row ch*64+32+k in its high nibble. Only columns where some
// token's squared-ReLU value is nonzero are read; zero terms leave the FP32 sum unchanged.
constexpr int kMaxColGroups = kHidden / 32;
constexpr int kColGroupCodes = kLatent * 16;
constexpr int kColStride = kLatent / 2;
constexpr int kW2ColBytes = kLatent * (kHidden / 2);
constexpr int kW2ColScales = kLatent * (kHidden / 32);

CPU_AVX512 inline __m512 decode_e8m0_half16(const uint8_t* p) {
    const __m512i e = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) p));
    const __m512i normal = _mm512_slli_epi32(_mm512_sub_epi32(e, _mm512_set1_epi32(1)), 23);
    const __mmask16 sub_m = _mm512_cmplt_epu32_mask(e, _mm512_set1_epi32(2));
    if (sub_m == 0) [[likely]] return _mm512_castsi512_ps(normal);
    const __m512i sub = _mm512_sllv_epi32(_mm512_set1_epi32(0x00200000), e);
    return _mm512_castsi512_ps(_mm512_mask_mov_epi32(normal, sub_m, sub));
}

CPU_AVX512 inline __m512i mxfp4_int8_lut() {
    alignas(16) static const uint8_t table[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, 0xff, 0xfe, 0xfd, 0xfc, 0xfa, 0xf8, 0xf4};
    return _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) table));
}

template <int NT>
CPU_AVX512 void sparse_down_128(const uint8_t* wcodes, const uint8_t* wscales, const float* scale_table,
                                int scale_stride, const float* const* ff,
                                float* const* out, int r0, int r1) {
    const __m512i values = mxfp4_int8_lut();
    const __m512i m4b = _mm512_set1_epi8(0x0f);
    const __m512 z = _mm512_setzero_ps();
    uint32_t masks[kMaxColGroups];
    int active_cg[kMaxColGroups];
    int n_active = 0;
    for (int cg = 0; cg < kMaxColGroups; ++cg) {
        uint32_t mask = 0;
        for (int t = 0; t < NT; ++t) {
            const float* fp = ff[t] + cg * 32;
            const uint32_t m0 = (uint32_t) _mm512_cmp_ps_mask(_mm512_loadu_ps(fp), z, _CMP_NEQ_UQ);
            const uint32_t m1 = (uint32_t) _mm512_cmp_ps_mask(_mm512_loadu_ps(fp + 16), z, _CMP_NEQ_UQ);
            mask |= m0 | (m1 << 16);
        }
        if (mask != 0) {
            masks[n_active] = mask;
            active_cg[n_active] = cg;
            ++n_active;
        }
    }

    constexpr int kPfAhead = 3;
    for (int r_base = r0; r_base < r1; r_base += 128) {
        const size_t ch_byte = (size_t) (r_base >> 6) * 32u;
        __m512 acc[NT][8];
        for (int t = 0; t < NT; ++t)
            for (int k = 0; k < 8; ++k) acc[t][k] = z;
        const auto pf_group = [&](int idx) {
            const int cg = active_cg[idx];
            const uint8_t* pg = wcodes + (size_t) cg * kColGroupCodes + ch_byte;
            const uint8_t* ps = wscales + (size_t) cg * kLatent + r_base;
            _mm_prefetch((const char*) ps, _MM_HINT_T0);
            _mm_prefetch((const char*) (ps + 64), _MM_HINT_T0);
            uint32_t pm = masks[idx];
            while (pm) {
                const int pj = std::countr_zero(pm);
                pm &= pm - 1;
                _mm_prefetch((const char*) (pg + (size_t) pj * kColStride), _MM_HINT_T0);
            }
        };
        const int prime = std::min(n_active, kPfAhead);
        for (int pi = 0; pi < prime; ++pi) pf_group(pi);

        for (int ai = 0; ai < n_active; ++ai) {
            if (ai + kPfAhead < n_active) pf_group(ai + kPfAhead);
            const int cg = active_cg[ai];
            uint32_t mask = masks[ai];
            const uint8_t* cols = wcodes + (size_t) cg * kColGroupCodes + ch_byte;
            __m512 g[NT][8];
            for (int t = 0; t < NT; ++t)
                for (int k = 0; k < 8; ++k) g[t][k] = z;
            while (mask) {
                const int j = std::countr_zero(mask);
                mask &= mask - 1;
                const __m512i q = _mm512_loadu_si512((const void*) (cols + (size_t) j * kColStride));
                const __m512i lo = _mm512_and_si512(q, m4b);
                const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(q, 4), m4b);
                const __m512i w_lo = _mm512_shuffle_epi8(values, lo);
                const __m512i w_hi = _mm512_shuffle_epi8(values, hi);
                const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(w_lo)));
                const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_lo, 1)));
                const __m512 w2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(w_hi)));
                const __m512 w3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_hi, 1)));
                const __m512 w4 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_lo, 2)));
                const __m512 w5 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_lo, 3)));
                const __m512 w6 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_hi, 2)));
                const __m512 w7 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_hi, 3)));
                const int col = cg * 32 + j;
                for (int t = 0; t < NT; ++t) {
                    const __m512 a = _mm512_set1_ps(ff[t][col]);
                    g[t][0] = _mm512_fmadd_ps(w0, a, g[t][0]);
                    g[t][1] = _mm512_fmadd_ps(w1, a, g[t][1]);
                    g[t][2] = _mm512_fmadd_ps(w2, a, g[t][2]);
                    g[t][3] = _mm512_fmadd_ps(w3, a, g[t][3]);
                    g[t][4] = _mm512_fmadd_ps(w4, a, g[t][4]);
                    g[t][5] = _mm512_fmadd_ps(w5, a, g[t][5]);
                    g[t][6] = _mm512_fmadd_ps(w6, a, g[t][6]);
                    g[t][7] = _mm512_fmadd_ps(w7, a, g[t][7]);
                }
            }
            __m512 s0, s1, s2, s3, s4, s5, s6, s7;
            if (scale_table != nullptr) {
                const float* st =
                    scale_table + (size_t) cg * (size_t) scale_stride + (size_t) (r_base - r0);
                s0 = _mm512_loadu_ps(st);
                s1 = _mm512_loadu_ps(st + 16);
                s2 = _mm512_loadu_ps(st + 32);
                s3 = _mm512_loadu_ps(st + 48);
                s4 = _mm512_loadu_ps(st + 64);
                s5 = _mm512_loadu_ps(st + 80);
                s6 = _mm512_loadu_ps(st + 96);
                s7 = _mm512_loadu_ps(st + 112);
            } else {
                const uint8_t* sc = wscales + (size_t) cg * kLatent + r_base;
                s0 = decode_e8m0_half16(sc);
                s1 = decode_e8m0_half16(sc + 16);
                s2 = decode_e8m0_half16(sc + 32);
                s3 = decode_e8m0_half16(sc + 48);
                s4 = decode_e8m0_half16(sc + 64);
                s5 = decode_e8m0_half16(sc + 80);
                s6 = decode_e8m0_half16(sc + 96);
                s7 = decode_e8m0_half16(sc + 112);
            }
            for (int t = 0; t < NT; ++t) {
                acc[t][0] = _mm512_fmadd_ps(g[t][0], s0, acc[t][0]);
                acc[t][1] = _mm512_fmadd_ps(g[t][1], s1, acc[t][1]);
                acc[t][2] = _mm512_fmadd_ps(g[t][2], s2, acc[t][2]);
                acc[t][3] = _mm512_fmadd_ps(g[t][3], s3, acc[t][3]);
                acc[t][4] = _mm512_fmadd_ps(g[t][4], s4, acc[t][4]);
                acc[t][5] = _mm512_fmadd_ps(g[t][5], s5, acc[t][5]);
                acc[t][6] = _mm512_fmadd_ps(g[t][6], s6, acc[t][6]);
                acc[t][7] = _mm512_fmadd_ps(g[t][7], s7, acc[t][7]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            float* dst = out[t] + r_base;
            for (int k = 0; k < 8; ++k) _mm512_storeu_ps(dst + k * 16, acc[t][k]);
        }
    }
}

template <int NT>
CPU_AVX512 void sparse_down_64(const uint8_t* wcodes, const uint8_t* wscales, const float* scale_table,
                               int scale_stride, const float* const* ff,
                               float* const* out, int r0, int r1) {
    const __m512i values = mxfp4_int8_lut();
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m512 z = _mm512_setzero_ps();
    uint32_t masks[kMaxColGroups];
    int active_cg[kMaxColGroups];
    int n_active = 0;
    for (int cg = 0; cg < kMaxColGroups; ++cg) {
        uint32_t mask = 0;
        for (int t = 0; t < NT; ++t) {
            const float* fp = ff[t] + cg * 32;
            const uint32_t m0 = (uint32_t) _mm512_cmp_ps_mask(_mm512_loadu_ps(fp), z, _CMP_NEQ_UQ);
            const uint32_t m1 = (uint32_t) _mm512_cmp_ps_mask(_mm512_loadu_ps(fp + 16), z, _CMP_NEQ_UQ);
            mask |= m0 | (m1 << 16);
        }
        if (mask != 0) {
            masks[n_active] = mask;
            active_cg[n_active] = cg;
            ++n_active;
        }
    }

    constexpr int kPfAhead = 2;
    for (int r_base = r0; r_base < r1; r_base += 64) {
        const size_t ch_byte = (size_t) (r_base >> 6) * 32u;
        __m512 acc[NT][4];
        for (int t = 0; t < NT; ++t)
            for (int k = 0; k < 4; ++k) acc[t][k] = z;
        const auto pf_group = [&](int idx) {
            const int cg = active_cg[idx];
            const uint8_t* pg = wcodes + (size_t) cg * kColGroupCodes + ch_byte;
            const uint8_t* ps = wscales + (size_t) cg * kLatent + r_base;
            _mm_prefetch((const char*) ps, _MM_HINT_T0);
            uint32_t pm = masks[idx];
            while (pm) {
                const int pj = std::countr_zero(pm);
                pm &= pm - 1;
                _mm_prefetch((const char*) (pg + (size_t) pj * kColStride), _MM_HINT_T0);
            }
        };
        const int prime = std::min(n_active, kPfAhead);
        for (int pi = 0; pi < prime; ++pi) pf_group(pi);
        for (int ai = 0; ai < n_active; ++ai) {
            if (ai + kPfAhead < n_active) pf_group(ai + kPfAhead);
            const int cg = active_cg[ai];
            uint32_t mask = masks[ai];
            const uint8_t* cols = wcodes + (size_t) cg * kColGroupCodes + ch_byte;
            __m512 g[NT][4];
            for (int t = 0; t < NT; ++t)
                for (int k = 0; k < 4; ++k) g[t][k] = z;
            while (mask) {
                const int j = std::countr_zero(mask);
                mask &= mask - 1;
                const __m256i q = _mm256_loadu_si256((const __m256i*) (cols + (size_t) j * kColStride));
                const __m256i lo = _mm256_and_si256(q, m4b);
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b);
                const __m512i codes = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                const __m512i w_i8 = _mm512_shuffle_epi8(values, codes);
                const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(w_i8)));
                const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_i8, 1)));
                const __m512 w2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_i8, 2)));
                const __m512 w3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_i8, 3)));
                const int col = cg * 32 + j;
                for (int t = 0; t < NT; ++t) {
                    const __m512 a = _mm512_set1_ps(ff[t][col]);
                    g[t][0] = _mm512_fmadd_ps(w0, a, g[t][0]);
                    g[t][1] = _mm512_fmadd_ps(w1, a, g[t][1]);
                    g[t][2] = _mm512_fmadd_ps(w2, a, g[t][2]);
                    g[t][3] = _mm512_fmadd_ps(w3, a, g[t][3]);
                }
            }
            __m512 s0, s1, s2, s3;
            if (scale_table != nullptr) {
                const float* st =
                    scale_table + (size_t) cg * (size_t) scale_stride + (size_t) (r_base - r0);
                s0 = _mm512_loadu_ps(st);
                s1 = _mm512_loadu_ps(st + 16);
                s2 = _mm512_loadu_ps(st + 32);
                s3 = _mm512_loadu_ps(st + 48);
            } else {
                const uint8_t* sc = wscales + (size_t) cg * kLatent + r_base;
                s0 = decode_e8m0_half16(sc);
                s1 = decode_e8m0_half16(sc + 16);
                s2 = decode_e8m0_half16(sc + 32);
                s3 = decode_e8m0_half16(sc + 48);
            }
            for (int t = 0; t < NT; ++t) {
                acc[t][0] = _mm512_fmadd_ps(g[t][0], s0, acc[t][0]);
                acc[t][1] = _mm512_fmadd_ps(g[t][1], s1, acc[t][1]);
                acc[t][2] = _mm512_fmadd_ps(g[t][2], s2, acc[t][2]);
                acc[t][3] = _mm512_fmadd_ps(g[t][3], s3, acc[t][3]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            float* dst = out[t] + r_base;
            for (int k = 0; k < 4; ++k) _mm512_storeu_ps(dst + k * 16, acc[t][k]);
        }
    }
}

CPU_AVX512 void w2_range_colmajor(const uint8_t* blob, const float* h, int n, int r0, int r1, float* out,
                                  float* scale_buf) {
    const uint8_t* wcodes = blob + kW2Off;
    const uint8_t* wscales = blob + kW2ScalesOff;
    const bool align128 = ((r1 - r0) % 128) == 0 && (r0 % 128) == 0;
    const int rows = r1 - r0;
    constexpr int kScaleFloats = 8 * kHidden;
    float* scale_table = scale_buf != nullptr && n >= 8 && rows > 0 && rows <= 256 && (rows & 15) == 0 &&
                                 rows * kMaxColGroups <= kScaleFloats
                             ? scale_buf
                             : nullptr;
    if (scale_table != nullptr) {
        for (int cg = 0; cg < kMaxColGroups; ++cg) {
            const uint8_t* s = wscales + (size_t) cg * kLatent + r0;
            float* d = scale_table + (size_t) cg * (size_t) rows;
            for (int i = 0; i < rows; i += 16) _mm512_storeu_ps(d + i, decode_e8m0_half16(s + i));
        }
    }
    for (int t = 0; t < n; ++t) {
        const float* ff[1] = {h + (size_t) t * kHidden};
        float* oo[1] = {out + (size_t) t * kLatent};
        if (align128)
            sparse_down_128<1>(wcodes, wscales, scale_table, rows, ff, oo, r0, r1);
        else
            sparse_down_64<1>(wcodes, wscales, scale_table, rows, ff, oo, r0, r1);
    }
}

CPU_AVX512 void w2_range(const uint8_t* blob, const float* h, int n, int r0, int r1, float* wrow, float* out,
                         SplitScratch* split, bool colmajor_down = false) {
    if (colmajor_down) {
        w2_range_colmajor(blob, h, n, r0, r1, out, wrow);
        return;
    }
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

bool cpu_bf16_w1_on() {
    static const bool on = [] {
        const char* e = std::getenv("HALO_MISTRAL_CPU_BF16_W1");
        return !(e != nullptr && *e != '\0' && std::strcmp(e, "0") == 0);
    }();
    return on;
}

constexpr int kNativeMaxTok = 8;

CPU_AVX512 void native_w1_task(const CpuNativeFmt& fmt, const CpuTask& task, float* wrow) {
    if (task.n <= 0) return;
    const void* act_ptrs[kNativeMaxTok];
    float* out_ptrs[kNativeMaxTok];
    for (int j0 = 0; j0 < task.n; j0 += kNativeMaxTok) {
        const int nt = std::min(kNativeMaxTok, task.n - j0);
        for (int t = 0; t < nt; ++t) {
            act_ptrs[t] = fmt.xq + (size_t) task.rows[j0 + t] * (size_t) kCpuNativeXqBytes;
            out_ptrs[t] = wrow + (size_t) t * kHidden;
        }
        halo::kernels::cpu::iq512_rows(fmt.w1_type, task.blob, fmt.w1_row_bytes, kLatent, act_ptrs, nt, out_ptrs,
                                       task.row0, task.row1);
        for (int t = 0; t < nt; ++t) {
            const float* row = wrow + (size_t) t * kHidden;
            uint8_t* dst = task.hq + (size_t) (j0 + t) * (size_t) kCpuNativeHqBytes;
            halo::kernels::cpu::quantize_q8_K_activate_avx512(
                row + task.row0, dst + (size_t) (task.row0 / 256) * 292, task.row1 - task.row0);
        }
    }
}

void native_w2_task(const CpuNativeFmt& fmt, const CpuTask& task) {
    if (task.n <= 0) return;
    const void* act_ptrs[kNativeMaxTok];
    float* out_ptrs[kNativeMaxTok];
    const uint8_t* w2 = task.blob + fmt.w1_bytes;
    for (int j0 = 0; j0 < task.n; j0 += kNativeMaxTok) {
        const int nt = std::min(kNativeMaxTok, task.n - j0);
        for (int t = 0; t < nt; ++t) {
            const int j = j0 + t;
            act_ptrs[t] = task.hq + (size_t) j * (size_t) kCpuNativeHqBytes;
            out_ptrs[t] = task.out + (size_t) j * kLatent;
        }
        halo::kernels::cpu::iq512_rows(fmt.w2_type, w2, fmt.w2_row_bytes, kHidden, act_ptrs, nt, out_ptrs,
                                       task.row0, task.row1);
    }
}

}  // namespace

void mxfp4_permute_down_colmajor_host(uint8_t* blob) {
    if (blob == nullptr) return;
    uint8_t* codes = blob + kW2Off;
    uint8_t* scales = blob + kW2ScalesOff;
    thread_local std::vector<uint8_t> tmp;
    const size_t total = (size_t) kW2ColBytes + (size_t) kW2ColScales;
    if (tmp.size() < total) tmp.resize(total);
    std::memcpy(tmp.data(), codes, (size_t) kW2ColBytes);
    std::memcpy(tmp.data() + kW2ColBytes, scales, (size_t) kW2ColScales);
    const uint8_t* src_codes = tmp.data();
    const uint8_t* src_scales = tmp.data() + kW2ColBytes;
    constexpr int kRowBytes = kHidden / 2;
    constexpr int kScaleRowBytes = kHidden / 32;
    for (int cg = 0; cg < kMaxColGroups; ++cg) {
        for (int r = 0; r < kLatent; ++r) scales[(size_t) cg * kLatent + r] = src_scales[(size_t) r * kScaleRowBytes + cg];
        uint8_t* dst = codes + (size_t) cg * kColGroupCodes;
        for (int ch = 0; ch < kLatent / 64; ++ch) {
            const int r_lo = ch * 64;
            const int r_hi = r_lo + 32;
            for (int k = 0; k < 32; ++k) {
                const uint8_t* b_lo = src_codes + (size_t) (r_lo + k) * kRowBytes + (size_t) cg * 16;
                const uint8_t* b_hi = src_codes + (size_t) (r_hi + k) * kRowBytes + (size_t) cg * 16;
                const size_t at = (size_t) ch * 32 + k;
                for (int m = 0; m < 16; ++m) {
                    const uint8_t vlo = b_lo[m], vhi = b_hi[m];
                    const int jlo = 2 * m, jhi = jlo + 1;
                    dst[(size_t) jlo * kColStride + at] = (uint8_t) ((vlo & 0x0Fu) | ((vhi & 0x0Fu) << 4));
                    dst[(size_t) jhi * kColStride + at] = (uint8_t) ((vlo >> 4) | (vhi & 0xF0u));
                }
            }
        }
    }
}

struct CpuExpertPool::Impl {
    static constexpr int kMaxGroups = 512;
    static constexpr int kReadyWords = (kMaxGroups + 63) / 64;
    static constexpr int64_t kMinSpinNs = 4000;
    static constexpr int64_t kMaxSpinNs = 200000;
    static constexpr int64_t kSpinMarginNs = 10000;
    static constexpr int64_t kInitialSpinNs = 100000;
    static constexpr int kDoneSpinPauses = 1024;
    struct alignas(64) GroupState {
        std::atomic<int> w1_done{0};
        int w1_total = 0;
        int w2_begin = 0;
        int w2_count = 0;
        alignas(64) std::atomic<int> next2{0};
        alignas(64) std::atomic<int> w2_done{0};
    };
    bool usable = false;
    int workers = 0;
    std::vector<std::thread> threads;
    std::vector<Scratch> scratch;
    Scratch main_scratch;
    std::atomic<bool> running{false};
    std::atomic<int> active{0};
    std::atomic<bool> stop{false};
    std::atomic<bool> colmajor_down{false};
    // Batch fields are written by publish() before the epoch release and read by workers after its acquire.
    const std::vector<CpuTask>* batch_w1 = nullptr;
    const std::vector<CpuTask>* batch_w2 = nullptr;
    bool native_mode = false;
    CpuNativeFmt native_fmt;
    int max_group = 0;
    int batch_active = 0;
    int64_t last_wait_ns = 0;
    alignas(64) std::atomic<uint64_t> epoch{0};
    alignas(64) std::atomic<int> next1{0};
    alignas(64) std::atomic<int> groups_left{0};
    alignas(64) std::atomic<uint32_t> done_count{0};
    alignas(64) std::atomic<int> sleepers{0};
    // Spin window for the next batch, adapted from the measured inter-batch gap.
    alignas(64) std::atomic<int64_t> spin_ns{kInitialSpinNs};
    // Bit g is set when group g can run w2 (w1 complete or absent) and cleared when its last w2 task is claimed.
    alignas(64) std::atomic<uint64_t> ready_bits[kReadyWords]{};
    GroupState groups[kMaxGroups];

    static int64_t now_ns() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    int pick_ready(int cursor) const {
        const int nwords = (max_group >> 6) + 1;
        const int start_word = cursor >> 6;
        const int start_bit = cursor & 63;
        const uint64_t lowmask = ~0ull << start_bit;
        for (int idx = 0; idx < nwords; ++idx) {
            int word = start_word + idx;
            if (word >= nwords) word -= nwords;
            uint64_t w = ready_bits[word].load(std::memory_order_acquire);
            if (idx == 0) w &= lowmask;
            if (w) {
                const int g = word * 64 + std::countr_zero(w);
                if (g <= max_group) return g;
            }
        }
        if (start_bit != 0) {
            const uint64_t w = ready_bits[start_word].load(std::memory_order_acquire) & ~lowmask;
            if (w) {
                const int g = start_word * 64 + std::countr_zero(w);
                if (g <= max_group) return g;
            }
        }
        return -1;
    }

    void run_tasks(Scratch& s, int worker_id) {
        const std::vector<CpuTask>& w1v = *batch_w1;
        const std::vector<CpuTask>& w2v = *batch_w2;
        const int n1 = (int) w1v.size();
        const bool native = native_mode;
        const CpuNativeFmt& fmt = native_fmt;
        const bool colmajor = colmajor_down.load(std::memory_order_acquire);
        bool w1_left = n1 > 0;
        int cursor = max_group > 0 ? worker_id % (max_group + 1) : 0;
        int idle = 0;
        for (;;) {
            if (w1_left) {
                if (next1.load(std::memory_order_relaxed) < n1) {
                    const int i = next1.fetch_add(1, std::memory_order_relaxed);
                    if (i < n1) {
                        const CpuTask& task = w1v[(size_t) i];
                        if (native) {
                            native_w1_task(fmt, task, s.wrow.data());
                        } else {
                            w1_range(task.blob, task.x, task.rows, task.n, task.row0, task.row1, s.wrow.data(),
                                     task.h, &s.split);
                        }
                        const int g = task.group;
                        GroupState& gs = groups[g];
                        if (gs.w1_done.fetch_add(1, std::memory_order_acq_rel) + 1 == gs.w1_total) {
                            if (gs.w2_count > 0) {
                                ready_bits[g >> 6].fetch_or(1ull << (g & 63), std::memory_order_release);
                            } else if (groups_left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                                return;
                            }
                        }
                        continue;
                    }
                }
                w1_left = false;
            }
            const int g = pick_ready(cursor);
            if (g >= 0) {
                GroupState& gs = groups[g];
                const uint64_t bit = 1ull << (g & 63);
                const int j = gs.next2.fetch_add(1, std::memory_order_relaxed);
                if (j >= gs.w2_count) {
                    ready_bits[g >> 6].fetch_and(~bit, std::memory_order_relaxed);
                    continue;
                }
                if (j + 1 == gs.w2_count)
                    ready_bits[g >> 6].fetch_and(~bit, std::memory_order_relaxed);
                cursor = g;
                const CpuTask& task = w2v[(size_t) (gs.w2_begin + j)];
                if (native) {
                    native_w2_task(fmt, task);
                } else {
                    w2_range(task.blob, task.h, task.n, task.row0, task.row1, s.wrow.data(), task.out,
                             &s.split, colmajor);
                }
                if (gs.w2_done.fetch_add(1, std::memory_order_acq_rel) + 1 == gs.w2_count &&
                    groups_left.fetch_sub(1, std::memory_order_acq_rel) == 1)
                    return;
                continue;
            }
            if (groups_left.load(std::memory_order_acquire) == 0) return;
            _mm_pause();
            if ((++idle & 0x3ff) == 0) std::this_thread::yield();
        }
    }

    bool wait_epoch(uint64_t& seen) {
        const int64_t deadline = now_ns() + spin_ns.load(std::memory_order_relaxed);
        for (int spin = 1;; ++spin) {
            if (stop.load(std::memory_order_acquire)) return false;
            const uint64_t e = epoch.load(std::memory_order_acquire);
            if (e != seen) {
                seen = e;
                return true;
            }
            if ((spin & 255) == 0 && now_ns() >= deadline) break;
            _mm_pause();
        }
        sleepers.fetch_add(1, std::memory_order_relaxed);
        for (;;) {
            if (stop.load(std::memory_order_acquire)) {
                sleepers.fetch_sub(1, std::memory_order_relaxed);
                return false;
            }
            const uint64_t e = epoch.load(std::memory_order_acquire);
            if (e != seen) {
                seen = e;
                sleepers.fetch_sub(1, std::memory_order_relaxed);
                return true;
            }
            epoch.wait(e, std::memory_order_acquire);
        }
    }

    void finish_epoch() {
        const uint32_t d = done_count.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (d == (uint32_t) workers) done_count.notify_all();
    }

    void wait_done(int target) {
        if (target <= 0) return;
        const uint32_t n = (uint32_t) target;
        uint32_t d = done_count.load(std::memory_order_acquire);
        if (d >= n) return;
        for (int spin = 0; spin < kDoneSpinPauses; ++spin) {
            d = done_count.load(std::memory_order_acquire);
            if (d >= n) return;
            _mm_pause();
        }
        while ((d = done_count.load(std::memory_order_acquire)) < n)
            done_count.wait(d, std::memory_order_acquire);
    }

    void worker(int id) {
        uint64_t seen = 0;
        for (;;) {
            if (!wait_epoch(seen)) return;
            if (id < batch_active) run_tasks(scratch[(size_t) id], id);
            finish_epoch();
        }
    }

    void publish(const std::vector<CpuTask>& w1_in, const std::vector<CpuTask>& w2_in, bool native,
                 const CpuNativeFmt* fmt) {
        const int64_t now = now_ns();
        if (last_wait_ns != 0) {
            int64_t gap = now - last_wait_ns;
            if (gap < 0) gap = 0;
            int64_t target_ns = gap + gap / 4 + kSpinMarginNs;
            if (target_ns < kMinSpinNs) target_ns = kMinSpinNs;
            if (target_ns > kMaxSpinNs) target_ns = kMaxSpinNs;
            spin_ns.store(target_ns, std::memory_order_relaxed);
        }
        batch_w1 = &w1_in;
        batch_w2 = &w2_in;
        native_mode = native;
        if (fmt != nullptr) native_fmt = *fmt;
        int maxg = 0;
        for (const CpuTask& t : w1_in) maxg = std::max(maxg, t.group);
        for (const CpuTask& t : w2_in) maxg = std::max(maxg, t.group);
        if (maxg >= kMaxGroups) maxg = kMaxGroups - 1;
        max_group = maxg;
        const int nwords = (maxg >> 6) + 1;
        for (int w = 0; w < nwords; ++w) ready_bits[w].store(0, std::memory_order_relaxed);
        for (int g = 0; g <= maxg; ++g) {
            GroupState& gs = groups[g];
            gs.w1_done.store(0, std::memory_order_relaxed);
            gs.next2.store(0, std::memory_order_relaxed);
            gs.w2_done.store(0, std::memory_order_relaxed);
            gs.w1_total = 0;
            gs.w2_begin = 0;
            gs.w2_count = 0;
        }
        for (const CpuTask& t : w1_in) ++groups[t.group].w1_total;
        for (int i = 0; i < (int) w2_in.size(); ++i) {
            GroupState& gs = groups[w2_in[(size_t) i].group];
            if (gs.w2_count == 0) gs.w2_begin = i;
            ++gs.w2_count;
        }
        int active_groups = 0;
        for (int g = 0; g <= maxg; ++g) {
            GroupState& gs = groups[g];
            if (gs.w1_total > 0 || gs.w2_count > 0) {
                ++active_groups;
                if (gs.w1_total == 0)
                    ready_bits[g >> 6].fetch_or(1ull << (g & 63), std::memory_order_relaxed);
            }
        }
        groups_left.store(active_groups, std::memory_order_relaxed);
        next1.store(0, std::memory_order_relaxed);
        done_count.store(0, std::memory_order_relaxed);
        batch_active = active.load(std::memory_order_relaxed);
        running.store(true, std::memory_order_relaxed);
        epoch.fetch_add(1, std::memory_order_release);
        if (sleepers.load(std::memory_order_acquire) > 0) epoch.notify_all();
    }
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
        impl_->stop.store(true, std::memory_order_release);
        impl_->epoch.fetch_add(1, std::memory_order_release);
    }
    impl_->epoch.notify_all();
    for (std::thread& t : impl_->threads)
        if (t.joinable()) t.join();
}

bool CpuExpertPool::usable() const { return impl_->usable; }
int CpuExpertPool::workers() const { return impl_->workers; }
int CpuExpertPool::active_workers() const { return impl_->active.load(std::memory_order_relaxed); }
void CpuExpertPool::set_colmajor_down(bool enabled) {
    if (impl_) impl_->colmajor_down.store(enabled, std::memory_order_release);
}
bool CpuExpertPool::colmajor_down() const {
    return impl_ && impl_->colmajor_down.load(std::memory_order_acquire);
}

void CpuExpertPool::set_active_workers(int workers) {
    if (!impl_ || !impl_->usable) return;
    Impl& im = *impl_;
    const int value = std::max(1, std::min(workers, im.workers));
    if (!im.running.load(std::memory_order_acquire)) {
        im.active.store(value, std::memory_order_release);
        return;
    }
    im.wait_done(im.workers);
    im.running.store(false, std::memory_order_release);
    im.active.store(value, std::memory_order_release);
}

bool cpu_expert_usable() { return host_avx512_ok(); }

bool cpu_native_iq_supported(int w1_type, int w2_type) {
    return halo::kernels::cpu::cpu_avx512_ok() && halo::kernels::cpu::iq512_supported(w1_type) &&
           halo::kernels::cpu::iq512_supported(w2_type);
}

bool cpu_native_quant_x(const float* x, int n, uint8_t* dst) {
    if (!halo::kernels::cpu::cpu_avx512_ok() || n < 0) return false;
    if (n > 0 && (x == nullptr || dst == nullptr)) return false;
    for (int j = 0; j < n; ++j)
        halo::kernels::cpu::quantize_q8_K_avx512(x + (size_t) j * kLatent,
                                                 dst + (size_t) j * kCpuNativeXqBytes, kLatent);
    return true;
}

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
    impl_->publish(w1, w2, false, nullptr);
}

void CpuExpertPool::start_native(const CpuNativeFmt& fmt, const std::vector<CpuTask>& w1,
                                 const std::vector<CpuTask>& w2) {
    if (!impl_->usable || (w1.empty() && w2.empty())) return;
    if (!cpu_native_iq_supported(fmt.w1_type, fmt.w2_type) || fmt.xq == nullptr) return;
    for (const CpuTask& t : w1) {
        if (t.n < 0 || t.row0 < 0 || t.row1 < t.row0 || t.row1 > kHidden) return;
        if ((t.row0 & 255) != 0 || (t.row1 & 255) != 0) return;
        if (t.group < 0 || t.group >= Impl::kMaxGroups) return;
        if (t.n > 0 && (t.hq == nullptr || t.blob == nullptr || t.rows == nullptr)) return;
    }
    for (const CpuTask& t : w2) {
        if (t.n < 0 || t.row0 < 0 || t.row1 < t.row0 || t.row1 > kLatent) return;
        if (t.group < 0 || t.group >= Impl::kMaxGroups) return;
        if (t.n > 0 && (t.hq == nullptr || t.blob == nullptr || t.out == nullptr)) return;
    }
    impl_->publish(w1, w2, true, &fmt);
}

void CpuExpertPool::wait() {
    if (!impl_->usable) return;
    Impl& im = *impl_;
    if (!im.running.load(std::memory_order_acquire)) return;
    im.run_tasks(im.main_scratch, 0);
    im.wait_done(im.workers);
    im.running.store(false, std::memory_order_release);
    im.last_wait_ns = Impl::now_ns();
}

}  // namespace halo::models::mistral5
