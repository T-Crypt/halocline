// src/kernels/cpu/iq_avx2.cpp - the i-quant expert rows in 256-bit lanes, several tokens at once (iq_avx2_rows.inc),
// the activation quantizer, and the choice between this file's rows and the AVX-VNNI build of the same code.

#include "halo/kernels/cpu/iq_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "halo/ggml/ggml_common.h"
#include "halo/log.hpp"
#include "halo/platform/compiler.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstdlib>
#include <cstring>

#include "halo/kernels/cpu/expert_layout.hpp"

#define HALO_IQ_VNNI 0
#define HALO_IQ_BMI2 0
#define HALO_IQ_EXPORT(name) name##_base
#include "iq_avx2_rows.inc"

namespace halo::kernels::cpu {

// ggml's quantize_row_q8_K, bit for bit: the signed value of the first element of largest magnitude fixes the
// scale, codes are rounded to nearest-even (ggml's magic-number rounding) and capped at 127, and each 16 codes
// are summed.  An all-zero block writes d = 0 and zero codes and sums.
void quantize_q8_K_avx2(const float* x, void* dst, int64_t k) {
    block_q8_K* y = (block_q8_K*) dst;
    const int64_t nb = k / QK_K;
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256i top = _mm256_set1_epi32(127), ones = _mm256_set1_epi16(1);
    for (int64_t i = 0; i < nb; ++i, x += QK_K) {
        __m256 v[QK_K / 8];
        __m256 am = _mm256_setzero_ps();
        for (int j = 0; j < QK_K / 8; ++j) {
            v[j] = _mm256_loadu_ps(x + 8 * j);
            am = _mm256_max_ps(am, _mm256_and_ps(v[j], absmask));
        }
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        const float amax = _mm_cvtss_f32(_mm_max_ss(h, _mm_movehdup_ps(h)));
        if (amax == 0.f) {
            y[i].d = 0;
            std::memset(y[i].qs, 0, QK_K);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const __m256 amv = _mm256_set1_ps(amax);
        float mx = 0.f;
        for (int j = 0; j < QK_K / 8; ++j) {
            const int m = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_and_ps(v[j], absmask), amv, _CMP_EQ_OQ));
            if (m != 0) { mx = x[8 * j + lowest_bit((unsigned) m)]; break; }
        }
        const float iscale = -127.f / mx;
        const __m256 is = _mm256_set1_ps(iscale);
        for (int j = 0; j < QK_K / 16; ++j) {
            const __m256i q0 = _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(is, v[2 * j])), top);
            const __m256i q1 = _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(is, v[2 * j + 1])), top);
            // 16 codes in order as int16, then as bytes
            const __m256i p = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
            _mm_storeu_si128((__m128i*) (y[i].qs + 16 * j),
                             _mm_packs_epi16(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1)));
            const __m256i s = _mm256_madd_epi16(p, ones);
            __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
            y[i].bsums[j] = (int16_t) _mm_cvtsi128_si32(s4);
        }
        y[i].d = 1 / iscale;
    }
}

namespace {

// roundf for finite t in the quantizer's range: round to nearest even, then move exact half ties away from zero.
// x + copysign(0.5, x) is not exact: 0.49999997f + 0.5f rounds to 1.0f.
inline __m256 round_half_away_ps(__m256 t) {
    const __m256 r = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 diff = _mm256_sub_ps(t, r);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 pos = _mm256_cmp_ps(t, zero, _CMP_GT_OQ);
    const __m256 neg = _mm256_cmp_ps(t, zero, _CMP_LT_OQ);
    const __m256 ph = _mm256_and_ps(_mm256_cmp_ps(diff, _mm256_set1_ps(0.5f), _CMP_EQ_OQ), pos);
    const __m256 nh = _mm256_and_ps(_mm256_cmp_ps(diff, _mm256_set1_ps(-0.5f), _CMP_EQ_OQ), neg);
    return _mm256_add_ps(r, _mm256_add_ps(_mm256_and_ps(ph, _mm256_set1_ps(1.0f)),
                                          _mm256_and_ps(nh, _mm256_set1_ps(-1.0f))));
}

// 32 values -> GPU q8_1 scale (fp16 bits) and codes, bit-exact with the scalar quant_group.
void quant_group_avx2(const float* x, uint16_t& d16, int8_t* qs) {
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 v0 = _mm256_loadu_ps(x), v1 = _mm256_loadu_ps(x + 8);
    const __m256 v2 = _mm256_loadu_ps(x + 16), v3 = _mm256_loadu_ps(x + 24);
    __m256 am = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v0, absmask), _mm256_and_ps(v1, absmask)),
                              _mm256_max_ps(_mm256_and_ps(v2, absmask), _mm256_and_ps(v3, absmask)));
    __m128 h = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
    h = _mm_max_ps(h, _mm_movehl_ps(h, h));
    const float amax = _mm_cvtss_f32(_mm_max_ss(h, _mm_movehdup_ps(h)));
    float d = amax / 127.0f;
    if (std::fabs(d) > 65504.0f) d = std::copysign(65504.0f, d);
    d16 = (uint16_t) _cvtss_sh(d, 0);
    if (amax == 0.f) {
        _mm256_storeu_si256((__m256i*) qs, _mm256_setzero_si256());
        return;
    }
    if (d == 0.f) {
        for (int i = 0; i < 32; ++i) qs[i] = x[i] > 0.f ? 127 : x[i] < 0.f ? -127 : 0;
        return;
    }
    const __m256 vd = _mm256_set1_ps(d);
    const __m256 lo = _mm256_set1_ps(-127.f), hi = _mm256_set1_ps(127.f);
    __m256i q[4];
    const __m256 v[4] = {v0, v1, v2, v3};
    for (int j = 0; j < 4; ++j) {
        __m256 r = round_half_away_ps(_mm256_div_ps(v[j], vd));
        r = _mm256_min_ps(_mm256_max_ps(r, lo), hi);
        q[j] = _mm256_cvttps_epi32(r);
    }
    __m256i i0 = _mm256_packs_epi32(q[0], q[1]);
    __m256i i2 = _mm256_packs_epi32(q[2], q[3]);
    __m256i i = _mm256_packs_epi16(i0, i2);
    i = _mm256_permutevar8x32_epi32(i, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    _mm256_storeu_si256((__m256i*) qs, i);
}

}  // namespace

void quantize_q8_32_avx2(const float* x, void* dst, int64_t k) {
    auto* out = (block_q8_32*) dst;
    for (int64_t b = 0; b < k / 256; ++b)
        for (int g = 0; g < 8; ++g) {
            uint16_t d16;
            quant_group_avx2(x + b * 256 + g * 32, d16, out[b].qs + g * 32);
            out[b].d[g] = _cvtsh_ss(d16);
        }
}

void quantize_q8_0_gpu_avx2(const float* x, void* dst, int64_t k) {
    uint8_t* out = (uint8_t*) dst;
    for (int64_t b = 0; b < k / 32; ++b) {
        uint16_t d16;
        quant_group_avx2(x + b * 32, d16, (int8_t*) (out + b * 34 + 2));
        std::memcpy(out + b * 34, &d16, 2);
    }
}

void act_quant_actq_gpu_avx2(const float* x, int n, ActQ& a) {
    a.nchunks = n / 32;
    for (int k = 0; k < a.nchunks; ++k) {
        uint16_t d16;
        int8_t* q = a.q + k * 32;
        quant_group_avx2(x + k * 32, d16, q);
        const float s = _cvtsh_ss(d16);
        int32_t sum = 0;
        for (int j = 0; j < 32; ++j) sum += q[j];
        a.scale[k] = s;
        a.sum[k] = sum;
        a.hx[k] = s * (float) sum;
    }
}

bool iq256_supported(int type) noexcept {
    return type == 16 || type == 17 || type == 18 || type == 21 || type == 22 || type == 23;
}

void iq256_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) iq256_gu_rows_vnni(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
    else iq256_gu_rows_base(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
}

void iq256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) iq256_rows_vnni(type, w, row_bytes, n, act, nt, out, r0, r1);
    else iq256_rows_base(type, w, row_bytes, n, act, nt, out, r0, r1);
}

void iq32_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                  float* const* ff, int r0, int r1) {
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) iq32_gu_rows_vnni(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
    else iq32_gu_rows_base(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
}

void iq32_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
               int r0, int r1) {
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) iq32_rows_vnni(type, w, row_bytes, n, act, nt, out, r0, r1);
    else iq32_rows_base(type, w, row_bytes, n, act, nt, out, r0, r1);
}

void q6k32_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) q6k32_gu_rows_vnni(blob, gu_row, up_off, n, act, nt, ff, r0, r1);
    else q6k32_gu_rows_base(blob, gu_row, up_off, n, act, nt, ff, r0, r1);
}

void q6k32_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) q6k32_rows_vnni(w, row_bytes, n, act, nt, out, r0, r1);
    else q6k32_rows_base(w, row_bytes, n, act, nt, out, r0, r1);
}

bool iq4nl256_fits(int n) noexcept { return n > 0 && n % QK4_NL == 0 && n / QK4_NL <= iq4nl_max_blocks; }

void iq4nl256_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out,
                        int r0, int r1) {
    static const bool evex = cpu_avx512_ok();
    static const bool vnni = cpu_avxvnni_ok();
    if (evex) iq4nl256_down_rows_evex(w, row_bytes, n, hq, nt, out, r0, r1);
    else if (vnni) iq4nl256_down_rows_vnni(w, row_bytes, n, hq, nt, out, r0, r1);
    else iq4nl256_down_rows_base(w, row_bytes, n, hq, nt, out, r0, r1);
}

}  // namespace halo::kernels::cpu
