// tests/models/mistral5/mxfp4_host_model.hpp - the host model of the MXFP4 expert kernels' decode and accumulation.
//
// Shared by tests/models/mistral5/mxfp4_decoder_test.cpp (host-only checks of the decoder) and
// tests/models/mistral5/prefill_parity_test.cpp (GPU outputs against this model). It mirrors, line for line, the loops of
// src/models/mistral5/kernels/mxfp4.cu and mxfp4_group.cu at this branch: lane ownership (lane l owns bytes l, l+32, ...),
// the group scale, the pair decoder as the header's instruction sequence through a host model of prmt.b32, the warp_sum
// butterfly order (offsets 16, 8, 4, 2, 1), and w1_kernel's clamped relu^2 with its two BF16 rounding points.
//
// A float result equals the GPU's bit for bit on every input whose intermediate values are exact dyadic rationals within
// float's precision: then the host compiler's and nvcc's decisions about fusing multiply-adds cannot change the value,
// which is the regime prefill_parity_test's exact-input fixture uses. For everything else compare against the double
// reference below with the printed tolerance, because the GPU kernel's own rounding is what is under test.
#pragma once

#include "halo/kernels/bf16_bits.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace m5m {

inline uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
inline float from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// the scalar decoder the mxfp4 kernels used before (e2m1 in src/models/mistral5/kernels/mxfp4.cu at 20d1888)
inline float e2m1_scalar(uint8_t v) {
    const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float x = mag[v & 7u];
    return (v & 8u) ? -x : x;
}

/// the same eight magnitudes in double, for the reference
inline double e2m1_double(uint8_t v) {
    const double mag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double x = mag[v & 7u];
    return (v & 8u) ? -x : x;
}

/// host model of PTX `prmt.b32`: source byte j is byte j of a for j < 4 and byte j-4 of b for j >= 4 (byte 0 is the LOW
/// byte of the word); selector nibble j picks output byte j, values 0..7 select a source byte and 8..15 replicate that
/// byte's sign bit into all eight bits of the output byte
inline uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint8_t src[8];
    for (int j = 0; j < 4; ++j) src[j] = (uint8_t) (a >> (8 * j));
    for (int j = 0; j < 4; ++j) src[4 + j] = (uint8_t) (b >> (8 * j));
    uint32_t out = 0;
    for (int j = 0; j < 4; ++j) {
        const uint32_t s = (sel >> (4 * j)) & 0xfu;
        const uint8_t byte = src[s & 7u];
        const uint32_t v = (s & 8u) ? ((byte & 0x80u) ? 0xffu : 0u) : byte;
        out |= v << (8 * j);
    }
    return out;
}

/// e2m1x2_permute in include/halo/kernels/narrow_bf16.cuh, through the model above
inline uint32_t e2m1x2_permute_host(uint32_t w, int i, uint32_t hi_0, uint32_t hi_1, uint32_t lo_0, uint32_t lo_1) {
    const uint32_t b = (w >> (8 * i)) & 0xffu;
    const uint32_t sel = (b & 0x7u) | ((b & 0x70u) << 4);
    const uint32_t h = prmt_b32(hi_0, hi_1, sel << 4);
    const uint32_t l = prmt_b32(lo_0, lo_1, sel);
    return h | l | ((b & 0x08u) << 12) | ((b & 0x80u) << 24);
}

/// the pair decoder: e2m1x2_f32 in include/halo/kernels/narrow_bf16.cuh, with that header's table words
inline void e2m1x2_f32_host(uint8_t c, float& lo, float& hi) {
    const uint32_t p = e2m1x2_permute_host(c, 0, 0x3f3f3f00u, 0x40404040u, 0xc0800000u, 0xc0804000u);
    lo = from_bits(p << 16);
    hi = from_bits(p & 0xffff0000u);
}

/// one f16 half widened through f32 to bf16 bits, as f16x2_bf16x2 does; exact for the E2M1 patterns, which are zero or
/// normal f16 (their f32's low 16 bits are zero, so the bf16 is the f32's top half).  0xffffffff means "subnormal", which
/// no E2M1 pattern is: the comparison against the scalar decoder's values below rejects it.
inline uint32_t f16_to_bf16_bits(uint16_t h) {
    if ((h & 0x7fffu) == 0) return h;   // +-0
    if ((h & 0x7c00u) == 0) return 0xffffffffu;
    const uint32_t f = ((uint32_t) (h & 0x8000u) << 16) | (((uint32_t) ((h >> 10) & 0x1fu) + 112u) << 23) |
                       ((uint32_t) (h & 0x3ffu) << 13);
    return f >> 16;
}

/// e2m1x8_bf16x2_via_f16's bf16x2 word for one byte: the f16 magnitude tables, then each half through f32 to bf16
inline uint32_t e2m1x2_bf16x2_via_f16_host(uint8_t c) {
    const uint32_t f = e2m1x2_permute_host(c, 0, 0x3e3c3800u, 0x46444240u, 0u, 0u);
    return f16_to_bf16_bits((uint16_t) f) | (f16_to_bf16_bits((uint16_t) (f >> 16)) << 16);
}

/// group_scale in the two kernels: the MXFP4 UE8M0 block scale 2^(b-127), as the float path computes it
inline float group_scale(uint8_t b) { return std::ldexp(1.0f, (int) b - 127); }
inline double group_scale_f64(uint8_t b) { return std::ldexp(1.0, (int) b - 127); }

// ---- the blob geometry, as src/models/mistral5/kernels/mxfp4.cu lays it out

constexpr int kBlobBytes = 3342336;   // model.cpp:93, one expert blob
constexpr int kW1Bytes = 4096 * 384, kW1Scales = 4096 * 24;
constexpr int kW2Bytes = 768 * 2048, kW2Scales = 768 * 128;
constexpr int kW2Off = kW1Bytes + kW1Scales;
constexpr int kW2ScalesOff = kW2Off + kW2Bytes;

/// one warp row of the kernels' inner loop: lane l owns bytes l, l+32, ... (384 for w1, 2048 for w2) and the warp adds
/// the partials with warp_sum's __shfl_down_sync tree.  `pair` selects the new decoder or the scalar one.  lanes[0..31]
/// get the per-lane partials, which is the lane ownership and the accumulation order this check is about.
inline float dot_row(const uint8_t* codes, const uint8_t* scales, int nbytes, const float* x, bool pair, float* lanes) {
    for (int lane = 0; lane < 32; ++lane) {
        float acc = 0.f;
        for (int b = lane; b < nbytes; b += 32) {
            const uint8_t c = codes[b];
            const float sc = group_scale(scales[b >> 4]);
            float lo, hi;
            if (pair) {
                e2m1x2_f32_host(c, lo, hi);
            } else {
                lo = e2m1_scalar((uint8_t) (c & 15u));
                hi = e2m1_scalar((uint8_t) (c >> 4));
            }
            acc += sc * (lo * x[2 * b] + hi * x[2 * b + 1]);
        }
        lanes[lane] = acc;
    }
    for (int off = 16; off > 0; off >>= 1)
        for (int l = 0; l < off; ++l) lanes[l] += lanes[l + off];
    return lanes[0];
}

/// the same row in double: dequantize every code, then accumulate (the plain CPU reference)
inline double dot_row_ref(const uint8_t* codes, const uint8_t* scales, int nbytes, const float* x, double* terms) {
    double sum = 0.0, abs_sum = 0.0;
    for (int b = 0; b < nbytes; ++b) {
        const uint8_t c = codes[b];
        const double t = group_scale_f64(scales[b >> 4]) *
                         (e2m1_double((uint8_t) (c & 15u)) * x[2 * b] + e2m1_double((uint8_t) (c >> 4)) * x[2 * b + 1]);
        sum += t;
        abs_sum += std::fabs(t);
    }
    *terms = abs_sum;
    return sum;
}

/// w1_kernel's epilogue: the clamped relu^2 with its two BF16 rounding points (16*tanh(x/16), then the square).
/// std::tanh and CUDA tanhf may differ by an ULP; every comparison that goes through this uses a tolerance, never bits.
inline float clamped_relu2(float acc) {
    const float cl = 16.f * std::tanh(acc / 16.f);
    const float cb = halo::kernels::f32_from_bf16(halo::kernels::bf16_from_f32(cl));
    const float r0 = cb > 0.f ? cb : 0.f;
    const float sq = r0 * r0;
    return halo::kernels::f32_from_bf16(halo::kernels::bf16_from_f32(sq));
}

}  // namespace m5m
