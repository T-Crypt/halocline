#pragma once

#include "halo/kernels/bf16_bits.hpp"
#include "halo/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace halo::models::mistral5::kernels {

// Quantize one 32-value block spread over a warp into a ggml Q8_0 block (fp16 scale, 32 int8 codes).
__device__ __forceinline__ void quantize_q8_0_block_warp(float v, uint8_t* __restrict__ dst, int lane) {
    using ::halo::kernels::f16_from_f32;
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if (amax == 0.f) {
        if (lane < 2) dst[lane] = 0;
        dst[2 + lane] = 0;
        return;
    }
    const float d32 = amax / 127.f;
    if (lane == 0) {
        const uint16_t d16 = f16_from_f32(d32);
        dst[0] = (uint8_t) (d16 & 0xffu);
        dst[1] = (uint8_t) (d16 >> 8);
    }
    const float x = v / d32;
    const float qr = rintf(x);
    int q;
    if (fabsf(x - qr) < 0.499f) {
        q = (int) qr;
    } else {
        double qd = rint((double) v / (double) d32);
        if (qd > 127.0) qd = 127.0;
        if (qd < -128.0) qd = -128.0;
        q = (int) qd;
    }
    q = q > 127 ? 127 : (q < -128 ? -128 : q);
    dst[2 + lane] = (uint8_t) (int8_t) q;
}

}  // namespace halo::models::mistral5::kernels
