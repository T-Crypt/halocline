// include/halo/models/mistral5/host_kv.hpp - byte accounting for Mistral 5 streamed sparse KV (--kv-resident).
#pragma once

#include <cstddef>
#include <cstdint>

namespace halo::models::mistral5::host_kv {

// One contiguous row scratch for FP8 target attention, plus identity ids; BF16 target and MTP share
// the two BF16 K/V plane scratches. A BF16 scratch is needed when the target is BF16 or a drafter is present.
inline size_t scratch_bytes(bool kv_fp8, bool draft, int top_k, int head_dim, size_t fp8_row_bytes, int fp8_rows = 1,
                            int bf16_rows = 1) {
    if (top_k <= 0 || head_dim <= 0 || fp8_rows <= 0 || bf16_rows <= 0) return 0;
    size_t bytes = 0;
    if (kv_fp8)
        bytes += (size_t) fp8_rows * ((size_t) top_k * fp8_row_bytes + (size_t) top_k * sizeof(int32_t));
    if (!kv_fp8 || draft) bytes += (size_t) bf16_rows * 2 * (size_t) top_k * (size_t) head_dim * sizeof(uint16_t);
    return bytes;
}

// One sparse layer's prefix staging buffer (cells = the prompt prefix) for a prefill chunk that copies it once.
inline size_t stage_bytes(int64_t cells, bool kv_fp8, int head_dim, size_t fp8_row_bytes) {
    if (cells <= 0) return 0;
    return (size_t) cells * (kv_fp8 ? fp8_row_bytes : (size_t) head_dim * 2 * sizeof(uint16_t));
}

}  // namespace halo::models::mistral5::host_kv
