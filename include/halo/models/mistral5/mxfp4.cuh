#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace halo::mistral5::kernels {

// The E2M1 lookup table contains twice the weight value.
__device__ __forceinline__ float mxfp4_half_scale(uint32_t e) {
    return __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23);
}

// Each GGUF block has a one-byte exponent before its sixteen code bytes.
// Rows start and end on word boundaries, but individual blocks need not.
__device__ __forceinline__ int mxfp4_codes(const uint8_t* qs, int word) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(qs);
    const auto* p = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t{3}) + word;
    const unsigned shift = (addr & 3) * 8;
    return __funnelshift_r(p[0], p[shift != 0], shift);
}

}  // namespace halo::mistral5::kernels
