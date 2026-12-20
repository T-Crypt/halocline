// include/halo/kernels/kv_q4_layout.hpp - the q4_0 KV block, its quantizer and the Walsh-Hadamard rotation: what the
// sparse model's 4-bit K/V kernels and what the dense path's K8V4 cache and rotated 4-bit cache use, so one quantizer
// and one dequant rule serve both.
//
// A block is ggml's q4_0: an fp16 scale and 16 bytes of 4-bit codes for 32 values, value j in the low nibble of qs[j]
// and j + 16 in the high one. The scale is the block's signed largest-|value| over -8, so the codes span -8..7 and
// the dequantized value is (code - 8) * d. On its own that rounds a head's outlier channels to nothing; the rotation
// spreads them over all 256 dimensions first, which is what makes 4 bits usable.
#pragma once

#include "halo/kernels/f16_bits.hpp"

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define HALO_KVQ4_HD __host__ __device__ __forceinline__
#else
#define HALO_KVQ4_HD inline
#endif

namespace halo::kernels {

inline constexpr int kKvQ4Block = 32;   // values one block holds (ggml's QK4_0)

#pragma pack(push, 1)
struct KvQ4Block {
    uint16_t d;                    // the block's scale, fp16 bits
    uint8_t qs[kKvQ4Block / 2];    // 32 codes: element j in the low nibble of qs[j], j + 16 in the high one
};
#pragma pack(pop)
static_assert(sizeof(KvQ4Block) == 18, "a q4_0 KV block is 18 bytes");

/// Bytes one KV head's row of blocks takes (head_dim / 32 blocks of 18).
HALO_KVQ4_HD uint64_t kv_q4_head_bytes(int head_dim) { return (uint64_t) (head_dim / kKvQ4Block) * sizeof(KvQ4Block); }

/// A value held to the finite fp16 range, so a block's delta stays finite and the codes' dequantized values fit in
/// fp16. A NaN stays NaN; the code reader maps it to the neutral code, and an all-NaN block stores a zero scale.
HALO_KVQ4_HD float kv_q4_finite(float x) {
    return fabsf(x) > 65504.0f ? copysignf(65504.0f, x) : x;
}

/// The block's delta from its signed largest-|value|: ggml's rule, that value over -8. A tie on |x| resolves to the
/// larger VALUE, so every lane of a warp (or a host loop in another order) picks the same scale. The codes are
/// rounded against this unrounded delta and the block stores it as fp16 (ggml's own q4_0 quantizer does the same).
HALO_KVQ4_HD float kv_q4_delta(float mval) {
    const float m = kv_q4_finite(mval);
    return (f32_is_finite(m) ? m : 0.0f) / -8.0f;
}

/// The block's stored scale bits: the delta as fp16, held to the finite half range.
HALO_KVQ4_HD uint16_t kv_q4_scale_bits(float mval) { return f16_from_f32(kv_q4_delta(mval)); }

/// A stored code's value: (code - 8) * d, d the STORED (fp16) scale as a float. A non-finite stored scale (an old or
/// corrupt block) reads as zero, so a zero code is 0 rather than 0 * inf = NaN.
HALO_KVQ4_HD float kv_q4_dequant(int code, float d) {
    return (float) (code - 8) * (f32_is_finite(d) ? d : 0.0f);
}

/// A value's code against the block's delta, ggml's rule: trunc(x / d + 8.5), clamped to 0..15 and capped so
/// (code - 8) * d stays inside the finite fp16 range. A NaN value or non-finite delta stores the neutral code 8.
HALO_KVQ4_HD uint8_t kv_q4_code(float x, float d) {
    const float xf = kv_q4_finite(x);
    if (!f32_is_finite(xf) || !f32_is_finite(d)) return 8;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    int q = (int) (xf * id + 8.5f);
    q = q < 0 ? 0 : (q > 15 ? 15 : q);
    const float ad = fabsf(d);
    if (ad > 0.0f) {
        const float capf = floorf(65504.0f / ad);
        if (capf < 8.0f) {
            const int cap = (int) capf;
            const int lo = 8 - cap, hi = 8 + (cap < 7 ? cap : 7);
            q = q < lo ? lo : (q > hi ? hi : q);
        }
    }
    return (uint8_t) q;
}

/// The eight codes of dims d8 .. d8 + 7 of a block, `d8` a multiple of 8. Element j sits in the low nibble of qs[j]
/// for j < 16 and in the high nibble of qs[j - 16] from 16 on, so the eight are eight bytes of qs from `d8 & 15` with
/// one nibble selected: a reader never has to know which 16-dim half of the block it is in.
HALO_KVQ4_HD void kv_q4_codes8(const uint8_t* qs, int d8, int codes[8]) {
    const int shift = (d8 & 16) ? 4 : 0, o = d8 & 15;
    for (int e = 0; e < 8; ++e) codes[e] = (qs[o + e] >> shift) & 0x0F;
}

/// One block from 32 contiguous values, on the host: the CPU reference and its tests. The scale is the same
/// lexicographic maximum of (|x|, x) that a warp reaches by shuffles, so the bytes are the kernel's.
inline KvQ4Block kv_q4_quantize_host(const float* x) {
    float amax = 0.0f, mval = 0.0f;
    for (int i = 0; i < kKvQ4Block; ++i) {
        const float v = kv_q4_finite(x[i]), a = std::fabs(v);
        if (a > amax || (a == amax && v > mval)) {
            amax = a;
            mval = v;
        }
    }
    KvQ4Block blk{};
    blk.d = kv_q4_scale_bits(mval);
    const float d = kv_q4_delta(mval);
    for (int i = 0; i < kKvQ4Block / 2; ++i)
        blk.qs[i] = (uint8_t) (kv_q4_code(x[i], d) | (kv_q4_code(x[i + 16], d) << 4));
    return blk;
}

/// The orthonormal 256-point Walsh-Hadamard transform (scale 1/16), rows of 256 contiguous floats: Hq . Hk = q . k,
/// and H is its own inverse, so the same call rotates V at the cache write and rotates the attention output back.
void fwht256_cuda(const float* src, float* dst, int64_t n_rows, void* stream);
inline void fwht256_inplace_cuda(float* data, int64_t n_rows, void* stream) { fwht256_cuda(data, data, n_rows, stream); }

#if defined(__CUDACC__)
/// One 32-value group in one warp (lane = element): the stored scale bits, and `byte` is lane t's packed byte for
/// t < 16 (element t in the low nibble, element t + 16 in the high one). The largest |value| is reduced by shuffles
/// with the tie rule above, so all 32 lanes agree on it without shared memory. The statements are the ones the sparse
/// path's kernels shipped with, so the blocks they write are the same bytes.
__device__ __forceinline__ uint16_t kv_q4_group(float x, uint8_t& byte) {
    const float xf = kv_q4_finite(x);
    float amax = fabsf(xf), mval = xf;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float a = __shfl_xor_sync(0xffffffffu, amax, o);
        const float v = __shfl_xor_sync(0xffffffffu, mval, o);
        if (a > amax || (a == amax && v > mval)) { amax = a; mval = v; }
    }
    const float d = kv_q4_delta(mval);
    const uint8_t qc = kv_q4_code(xf, d);
    const uint8_t qhi = __shfl_down_sync(0xffffffffu, qc, 16);
    byte = (uint8_t) (qc | (qhi << 4));
    return kv_q4_scale_bits(mval);
}
#endif

}  // namespace halo::kernels
