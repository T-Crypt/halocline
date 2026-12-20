// include/halo/kernels/bf16_gemv.hpp - the GEMV for a BF16 weight.
//
// WHY THIS EXISTS WHEN `s_gemv` ALREADY DOES.  `s_gemv` decodes the S-family canonical forms (S2/S4/S8) from
// `codes` + `scales`, and a BF16 weight is not one of them - it has no codes and no scales, it is a plain
// 16-bit matrix.  Six tensors per layer are in that state:
//
//     ssm_alpha.weight, ssm_beta.weight                 GDN,  [n_embd, 48]
//     indexer.q_proj.weight, indexer.k_proj.weight      QSA,  [n_embd, 512] and [n_embd, 128]
//     ple_value.weight                                  layer 1, [n_embd, n_embd]
//     ffn_gate_inp.weight                               handled inside `router_top10`
//
// The original entry points take BF16 activation bits for the historical CPU-derived contract. The explicit
// FP32 entry point below follows the pinned CUDA single-token MMVF contract.
// for why activation precision depends on backend and batch geometry rather than weight type alone.
#pragma once

#include <cstdint>
#include <limits>

namespace halo::kernels {

/// `y[o] = sum_i f32(x[i]) * f32(w[o*n_in + i])`, with both sides bf16-valued so every product is exact in
/// f32 and only the summation order differs.
///
/// THE WEIGHT LAYOUT IS THE MANIFEST'S: shape [n_in, n_out] with ne0 = n_in CONTIGUOUS, so row `o` is a
/// contiguous run of `n_in` bf16 values.  That is the same convention `s_gemv` uses, and it is what
/// `halo::core::WeightRef::ne0/ne1` already report.
void bf16_gemv(const uint16_t* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, void* stream);

/// The row-split variant, for the same reason `s_gemv_split` exists: with one thread per output row the
/// parallelism IS the output width, and `ssm_alpha` has 48 of them over 48 SMs.  One warp per row, lanes
/// striding the reduction axis - which is also what makes the access pattern coalesced in this layout.
///
/// NOT bit-identical to `bf16_gemv`: the partial sums are added in a different order.  Both are kept and both
/// are tested, because the naive one is the reference the split one is checked against.
void bf16_gemv_split(const uint16_t* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out,
                     int threads_per_row, void* stream);

/// Single-token, contiguous 2D BF16-weight/F32-activation MMVF from the pinned llama.cpp CUDA path.
/// Preserves pair accumulation, adaptive block size and warp-XOR reduction order. This is a separate
/// opt-in entry point; the legacy BF16-activation kernels above retain their behavior.
/// `w[o*n_in+i]` is BF16 bits; x/y are F32. n_in must be positive and even, n_out positive, both <= INT_MAX.
/// x must be 8-byte aligned, w 4-byte aligned, and y 4-byte aligned. Throws on invalid geometry/pointers.
/// The device buffers must not overlap; allocation bounds remain the caller's responsibility.
/// No allocations or synchronization, including when stream is null (the CUDA default stream).
void bf16_gemv_fp32_mmvf(const float* x, const uint16_t* w, float* y,
                         int64_t n_in, int64_t n_out, void* stream);
/// `ncols` columns at once: x is [ncols][n_in], y is [ncols][n_out]; each column bitwise equal to a
/// `bf16_gemv_fp32_mmvf` call on it.
void bf16_gemv_fp32_mmvf_cols(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, int ncols,
                              void* stream);
/// bf16_gemv_fp32_mmvf for n_tok (1..8) activation rows x[t * ldx], outputs y[t * ldy + j]; one launch,
/// the weight read once, every output bit-identical to its own single-row call.
void bf16_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                               int64_t n_in, int64_t n_out, int n_tok, void* stream);
/// The block size the single-token BF16 MMVF kernel picks for a reduction length `n_in`.
inline int mmvf_block_size(int64_t n_in) {
    int best = 32;
    int64_t best_iterations = (n_in + 63) / 64;
    for (int candidate = 64; candidate <= 256; candidate += 32) {
        const int64_t iterations = (n_in + 2 * candidate - 1) / (2 * candidate);
        if (iterations < best_iterations) {
            best_iterations = iterations;
            best = candidate;
        }
    }
    return best;
}
/// Host-side guard for `bf16_gemv_fp32_mmvf_multi_if`: non-null pointers, n_tok 2..8, even n_in and ldx,
/// positive n_in and n_out <= INT_MAX, room for every row, x 8-byte and w 4-byte aligned, and a 256-thread
/// reduction. The launcher throws when this returns false.
inline bool mmvf_multi_if_geometry_ok(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                      int64_t n_in, int64_t n_out, int n_tok, const int32_t* enabled) {
    return enabled != nullptr && x != nullptr && w != nullptr && y != nullptr && n_tok >= 2 && n_tok <= 8 &&
           n_in > 0 && n_in <= std::numeric_limits<int>::max() && n_out > 0 &&
           n_out <= std::numeric_limits<int>::max() && ldx >= n_in && ldy >= n_out && ((ldx | n_in) & 1) == 0 &&
           (reinterpret_cast<std::uintptr_t>(x) & 7u) == 0 && (reinterpret_cast<std::uintptr_t>(w) & 3u) == 0 &&
           mmvf_block_size(n_in) == 256;
}
/// Row-tile pick for `bf16_gemv_fp32_mmvf_multi_if`: 4 tokens per tile for 2..4 rows, 8 for 5..8. The
/// geometry guard enforces the 2 <= n_tok <= 8 precondition.
inline int mmvf_multi_if_tile(int n_tok) { return n_tok <= 4 ? 4 : 8; }
/// Same for 2..8 rows with 256-thread reductions. Leave y untouched when the device word is zero.
void bf16_gemv_fp32_mmvf_multi_if(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                  int64_t n_in, int64_t n_out, int n_tok, const int32_t* enabled, void* stream);

}  // namespace halo::kernels
