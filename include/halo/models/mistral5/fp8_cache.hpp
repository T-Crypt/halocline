// include/halo/models/mistral5/fp8_cache.hpp - reference FP8 KV / indexer cache layout and CPU helpers.
//
// Reference formats (Mistral5-NemoChonk-Preview):
//   FP8 sparse MQA KV row (528 bytes): [K e4m3 (256) | V e4m3 (256) | 4 fp32 power-of-two scales]
//     scales are K group0 (dims 0..127), K group1 (128..255), V group0, V group1. Each scale is the
//     upward power-of-two rounding of max(amax, amax_floor) / 448.0; the codes are E4M3 RNE (clamped
//     to +/-448). Inputs are the BF16 projection outputs (`write_fp8_rows` receives 16-bit K/V).
//   FP8 indexer K row (132 bytes): [k e4m3 (128) | fp32 scale]. The reference fused kernel rounds the
//     LayerNorm inputs and outputs to BF16, computes the same upward power-of-two scale with amax floor
//     (0 for this checkpoint's params), and stores the power-of-two scale as fp32 (the non-MX scale
//     variant of `_fp8_quant_and_cache_write`).
// The default --kv bf16 keeps the original BF16 cache layout; these helpers and the fp8_cache.cu
// kernels are used only by --kv fp8.
#pragma once

#include "halo/kernels/bf16_bits.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace halo::models::mistral5::fp8 {

inline constexpr int kKvHeadDim = 256;
inline constexpr int kKvGroupDim = 128;
inline constexpr int kKvGroups = 2;
inline constexpr int kKvRowBytes = 528;          // 256 + 256 + 4 * 4
inline constexpr int kIndexerDim = 128;
inline constexpr int kIndexerRowBytes = 132;     // 128 + 4
inline constexpr float kFp8Max = 448.0f;
// Both floors are 0.0 for this checkpoint: params.dsa has no fp8_kv_cache_scale_floor or
// fp8_indexer_*_amax_floor, and the reference config builder maps absent keys to 0.0.
inline constexpr float kKvScaleFloor = 0.0f;
inline constexpr float kIndexerAmaxFloor = 0.0f;

struct Scale {
    float scale = 0.0f;        // power of two (or 0 for an all-zero group)
    float quant_scale = 0.0f;  // 0 when scale == 0, else 1 / scale
};

inline uint32_t float_bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return u;
}

inline float bits_float(uint32_t u) {
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

inline float bf_round(float x) {
    return ::halo::kernels::f32_from_bf16(::halo::kernels::bf16_from_f32(x));
}

/// Upward power-of-two scale from an amax (the reference `_ue8m0_scale_from_amax` bit trick).
inline Scale scale_from_amax(float amax, float amax_floor = 0.0f, float fp8_max = kFp8Max) {
    const float a = std::max(amax, amax_floor);
    const float raw = a / fp8_max;
    const uint32_t bits = float_bits(raw);
    const float scale = bits_float((bits + 0x007FFFFFu) & 0x7F800000u);
    return {scale, scale == 0.0f ? 0.0f : 1.0f / scale};
}

/// E4M3FN decode; 0x7f/0xff are NaN and decode as NaN.
inline float e4m3_to_float(uint8_t code) {
    const uint32_t e = (code >> 3) & 0xF, m = code & 7;
    const float sign = (code & 0x80) ? -1.0f : 1.0f;
    if (e == 15 && m == 7) return NAN;
    const float v = e == 0 ? (float) m * std::ldexp(1.0f, -9) : (1.0f + (float) m / 8.0f) * std::ldexp(1.0f, (int) e - 7);
    return sign * v;
}

/// E4M3FN round-to-nearest-even with saturation at +/-448 (finite inputs; NaN maps to 0x7f).
inline uint8_t e4m3_from_float(float x) {
    const uint32_t b = float_bits(x);
    const uint8_t sign = (uint8_t) ((b >> 24) & 0x80u);
    uint32_t mag = b & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return (uint8_t) (sign | 0x7Fu);   // NaN
    if (mag >= 0x7F800000u || mag > 0x43E00000u) return (uint8_t) (sign | 0x7Eu);   // +-inf or >448 -> 448
    if (mag == 0) return sign;
    const int exp = (int) ((mag >> 23) & 0xFFu) - 127;
    const uint32_t frac = mag & 0x7FFFFFu;
    if (exp < -6) {
        // subnormal: quantum 2^-9; mant * 2^(exp-23) * 2^9 = mant * 2^(exp-14)
        const uint32_t mant = 0x800000u | frac;
        const int shift = 14 - exp;   // >= 21
        if (shift >= 63) return sign;
        const uint64_t m = mant;
        const uint64_t half = 1ull << (shift - 1);
        const uint64_t mask = (1ull << shift) - 1;
        uint64_t q = m >> shift;
        const uint64_t rem = m & mask;
        if (rem > half || (rem == half && (q & 1))) ++q;
        if (q > 8) q = 8;
        return (uint8_t) (sign | (uint8_t) q);
    }
    const uint32_t mant = 0x800000u | frac;
    const uint32_t rem = mant & 0xFFFFFu;
    uint32_t q = mant >> 20;          // 8..15
    const uint32_t half = 0x80000u;
    if (rem > half || (rem == half && (q & 1))) ++q;
    int e = exp;
    if (q == 16) { q = 8; ++e; }
    const int field = e + 7;
    if (field > 15 || (field == 15 && q > 14)) return (uint8_t) (sign | 0x7Eu);
    if (field < 1) return sign;
    return (uint8_t) (sign | (field << 3) | (q - 8));
}

inline uint8_t e4m3_quantize(float x, float quant_scale) {
    return e4m3_from_float(std::clamp(x * quant_scale, -kFp8Max, kFp8Max));
}

/// One 528-byte FP8 KV row from BF16-rounded K/V (256 values each). `row` must hold kKvRowBytes.
inline void quantize_kv_row(const float* k, const float* v, uint8_t* row) {
    for (int part = 0; part < 2; ++part) {
        const float* src = part == 0 ? k : v;
        for (int g = 0; g < kKvGroups; ++g) {
            float amax = 0.0f;
            for (int d = 0; d < kKvGroupDim; ++d) amax = std::max(amax, std::fabs(bf_round(src[g * kKvGroupDim + d])));
            const Scale s = scale_from_amax(amax, kKvScaleFloor);
            float* sp = reinterpret_cast<float*>(row + 2 * kKvHeadDim) + part * kKvGroups + g;
            *sp = s.scale;
            for (int d = 0; d < kKvGroupDim; ++d) {
                const int i = g * kKvGroupDim + d;
                row[part * kKvHeadDim + i] = e4m3_quantize(bf_round(src[i]), s.quant_scale);
            }
        }
    }
}

inline void dequantize_kv_row(const uint8_t* row, float* k, float* v) {
    const float* scales = reinterpret_cast<const float*>(row + 2 * kKvHeadDim);
    for (int part = 0; part < 2; ++part) {
        float* dst = part == 0 ? k : v;
        for (int g = 0; g < kKvGroups; ++g)
            for (int d = 0; d < kKvGroupDim; ++d) {
                const int i = g * kKvGroupDim + d;
                dst[i] = e4m3_to_float(row[part * kKvHeadDim + i]) * scales[part * kKvGroups + g];
            }
    }
}

/// One 132-byte indexer row from the post-LayerNorm values. The reference rounds the norm output to
/// BF16 before amax/quantization; this helper does that rounding as well.
inline void quantize_indexer_row(const float* normed, uint8_t* row) {
    float vals[kIndexerDim];
    float amax = 0.0f;
    for (int d = 0; d < kIndexerDim; ++d) {
        vals[d] = bf_round(normed[d]);
        amax = std::max(amax, std::fabs(vals[d]));
    }
    const Scale s = scale_from_amax(amax, kIndexerAmaxFloor);
    for (int d = 0; d < kIndexerDim; ++d) row[d] = e4m3_quantize(vals[d], s.quant_scale);
    reinterpret_cast<float*>(row + kIndexerDim)[0] = s.scale;
}

inline void dequantize_indexer_row(const uint8_t* row, float* k) {
    const float scale = reinterpret_cast<const float*>(row + kIndexerDim)[0];
    for (int d = 0; d < kIndexerDim; ++d) k[d] = e4m3_to_float(row[d]) * scale;
}

/// The reference fused indexer K path: BF16-rounded input, LayerNorm with BF16 weight/bias, BF16-rounded
/// output, then the 132-byte FP8 row. w/b are BF16 bit patterns (host values from a pack).
inline void quantize_indexer_norm_row(const float* raw, const uint16_t* w_bf16, const uint16_t* b_bf16,
                                      float eps, uint8_t* row) {
    float x[kIndexerDim];
    double sum = 0.0;
    for (int d = 0; d < kIndexerDim; ++d) {
        x[d] = bf_round(raw[d]);
        sum += x[d];
    }
    const float mean = (float) (sum / (double) kIndexerDim);
    double var = 0.0;
    for (int d = 0; d < kIndexerDim; ++d) {
        const double diff = (double) x[d] - (double) mean;
        var += diff * diff;
    }
    const float rstd = 1.0f / std::sqrt((float) (var / (double) kIndexerDim) + eps);
    for (int d = 0; d < kIndexerDim; ++d) {
        const float nw = ::halo::kernels::f32_from_bf16(w_bf16[d]);
        const float nb = ::halo::kernels::f32_from_bf16(b_bf16[d]);
        x[d] = (x[d] - mean) * rstd * nw + nb;
    }
    quantize_indexer_row(x, row);
}

struct CacheBytes {
    size_t target_kv_bf16 = 0, target_idx_bf16 = 0;
    size_t target_kv_fp8 = 0, target_idx_fp8 = 0;
    size_t mtp_kv_bf16 = 0, mtp_idx_bf16 = 0, mtp_idx_fp8 = 0;

    size_t total_bf16() const { return target_kv_bf16 + target_idx_bf16 + mtp_kv_bf16 + mtp_idx_bf16; }
    size_t total_fp8() const { return target_kv_fp8 + target_idx_fp8 + mtp_kv_bf16 + mtp_idx_fp8; }
    size_t total_bf16_target_only() const { return target_kv_bf16 + target_idx_bf16; }
    size_t total_fp8_target_only() const { return target_kv_fp8 + target_idx_fp8; }
};

/// Cache bytes for the Mistral5 geometry. BF16: target K/V 1024 B row, indexer 256 B row, MTP K/V 1024 B,
/// MTP indexer 256 B. FP8: target K/V 528 B row, target indexer 132 B row, MTP K/V stays BF16 1024 B,
/// MTP indexer 132 B (params mtp.dsa.fp8_indexer=true, fp8_kv_cache=false).
inline CacheBytes cache_bytes(int64_t max_ctx, int sparse_layers = 8, int mtp_layers = 1) {
    const size_t cells = (size_t) std::max<int64_t>(0, max_ctx);
    CacheBytes c;
    c.target_kv_bf16 = (size_t) sparse_layers * cells * 1024;
    c.target_idx_bf16 = (size_t) sparse_layers * cells * 256;
    c.target_kv_fp8 = (size_t) sparse_layers * cells * (size_t) kKvRowBytes;
    c.target_idx_fp8 = (size_t) sparse_layers * cells * (size_t) kIndexerRowBytes;
    c.mtp_kv_bf16 = (size_t) mtp_layers * cells * 1024;
    c.mtp_idx_bf16 = (size_t) mtp_layers * cells * 256;
    c.mtp_idx_fp8 = (size_t) mtp_layers * cells * (size_t) kIndexerRowBytes;
    return c;
}

}  // namespace halo::models::mistral5::fp8
