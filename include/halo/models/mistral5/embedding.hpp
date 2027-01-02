#pragma once

#include "halo/artifact/dequant.hpp"
#include "halo/kernels/bf16_bits.hpp"

namespace halo::models::mistral5 {

// Keep the lookup table compressed. Only the requested row enters the BF16 staging buffer.
inline void copy_q5_k_embedding(const uint8_t* table, int token, int width, uint16_t* dst) {
    constexpr size_t block_bytes = 176;
    const auto* row = table + (size_t) token * (width / 256) * block_bytes;
    for (int i = 0; i < width; i += 256) {
        float values[256];
        dequantize_q5_K(row, values);
        for (int j = 0; j < 256; ++j) dst[i + j] = halo::kernels::bf16_from_f32(values[j]);
        row += block_bytes;
    }
}

}  // namespace halo::models::mistral5
