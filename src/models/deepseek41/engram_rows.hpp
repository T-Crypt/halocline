// src/models/deepseek41/engram_rows.hpp - an Engram table row as floats: IQ4_NL, MXFP4, Q3_K, Q5_K or Q6_K.
#pragma once

#include "halo/artifact/dequant.hpp"

#include <cstddef>
#include <cstdint>

namespace halo::models::deepseek41 {

inline constexpr int kEngramQ3K = 11, kEngramQ5K = 13, kEngramQ6K = 14, kEngramIq4Nl = 20, kEngramMxfp4 = 39;   // ggml ids

/// Values and bytes of one block of an Engram row type; {0, 0} for a type the rows cannot have. Q3_K, Q5_K and Q6_K
/// are one 256-value super-block. Keep in sync with ENGRAM_BLOCKS in tools/convert/arch/deepseek41.py.
struct EngramBlock {
    int values = 0;
    size_t bytes = 0;
};

inline EngramBlock engram_block(int type) {
    switch (type) {
        case kEngramQ3K: return {256, 110};
        case kEngramQ5K: return {256, 176};
        case kEngramQ6K: return {256, 210};
        case kEngramIq4Nl: return {32, 18};
        case kEngramMxfp4: return {32, 17};
        default: return {0, 0};
    }
}

/// Bytes of a row of `type` holding `row_values` values; 0 for a type the rows cannot have or a partial block.
inline size_t engram_row_bytes(int type, int row_values) {
    const EngramBlock b = engram_block(type);
    if (b.values == 0 || row_values <= 0 || row_values % b.values) return 0;
    return (size_t) row_values / (size_t) b.values * b.bytes;
}

/// `n` values (whole blocks of `type`) of a row of `type` as floats.
inline void engram_row_f32(int type, int n, const uint8_t* row, float* out) {
    const EngramBlock b = engram_block(type);
    if (b.values == 0) return;
    for (int i = 0; i < n / b.values; ++i) {
        const uint8_t* blk = row + (size_t) i * b.bytes;
        float* dst = out + (size_t) i * b.values;
        switch (type) {
            case kEngramQ3K: dequantize_q3_K(blk, dst); break;
            case kEngramQ5K: dequantize_q5_K(blk, dst); break;
            case kEngramQ6K: dequantize_q6_K(blk, dst); break;
            case kEngramIq4Nl: dequantize_iq4_nl(blk, dst); break;
            case kEngramMxfp4: dequantize_mxfp4(blk, dst); break;
        }
    }
}

}  // namespace halo::models::deepseek41
