// src/models/mistral5/topk_key.hpp - the total-order key of the indexer's GPU top-k.
//
// The key is the score's ordered float bits in the high 32 bits and the complement of the position index in the
// low 32 bits.  A larger key is a larger score, ties to the lower position, which is the CPU comparator's order
// (score descending, index ascending) including the -0 == +0 tie.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define MISTRAL5_TOPK_HD __host__ __device__
#else
#define MISTRAL5_TOPK_HD
#endif

namespace halo::models::mistral5 {

MISTRAL5_TOPK_HD inline uint64_t topk_order_key(float score, int32_t index) {
    union {
        float f;
        uint32_t u;
    } v;
    v.f = score;
    uint32_t bits = v.u;
    if (bits == 0x80000000u) bits = 0u;   // -0.0 and +0.0 compare equal: make their keys equal too
    const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return ((uint64_t) ordered << 32) | (uint64_t) (0xFFFFFFFFu - (uint32_t) index);
}

}  // namespace halo::models::mistral5
