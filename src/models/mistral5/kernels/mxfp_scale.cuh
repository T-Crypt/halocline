#pragma once

#include "halo/kernels/bf16_bits.hpp"

namespace halo::models::mistral5::kernels {

// UE8M0 and FP32 share the exponent bias. Byte 0 represents 2^-127 and 255 overflows to infinity.
#ifdef __CUDACC__
__host__ __device__
#endif
inline float group_scale(uint8_t b) {
    return ::halo::kernels::f32_from_bf16(b == 0 ? 0x0040u : (uint16_t) b << 7);
}

}  // namespace halo::models::mistral5::kernels
