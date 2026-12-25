// src/kernels/cuda/bf16_proj.cu - see include/halo/kernels/bf16_proj.hpp.
//
// The tensor-core product (--bf16-tc).  A CTA owns 16 output rows; its 8 warps split n_in into 8 equal ranges (whole
// k16 steps).  Per k16 step a warp loads its A fragment (16 rows x 16 values of w, 4-byte words: every 32-byte sector
// it touches is used whole) and its B fragment (the 8 columns' 16 values of x, rounded to BF16; columns >= n_tok are
// zero) and issues one mma.sync m16n8k16 with fp32 accumulate, steps in ascending order.  The warps' 16 x 8 partial
// sums meet in shared memory and are added in warp order.  A column's value depends only on its own x and w: the
// mma keeps columns apart and the zero columns add nothing, so it is the same for any n_tok.
#include "halo/kernels/bf16_proj.hpp"
#include "halo/kernels/bf16_bits.hpp"
#include "halo/kernels/bf16_gemv.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

namespace halo::kernels {
namespace {

constexpr int kRows = 16, kCols = 8, kWarps = 8;
std::atomic<bool> g_tc{false};

constexpr int kMmvfBlock = 256;

__device__ __forceinline__ float warp_sum_xor(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}

int mmvf_block_size_host(int64_t n_in) {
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

// One 256-thread block owns one output row and keeps the MMVF block-256 mapping: thread t
// accumulates pairs t, t + 256, ... in ascending order and the two reductions keep the
// warp/xor tree of bf16_gemv_fp32_mmvf_multi, so each output is bit-identical.
template <int NC>
__global__ void __launch_bounds__(kMmvfBlock) bf16_mmvf_fast_kernel(const float* __restrict__ x,
                                                                  const uint16_t* __restrict__ w,
                                                                  float* __restrict__ y, int n_in, int n_out) {
    const int row = (int) blockIdx.x;
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(w + (size_t) row * n_in);
    float acc[NC]{};
    const int pairs = n_in / 2;
    for (int pair = t; pair < pairs; pair += kMmvfBlock) {
        const uint32_t wv = wr[pair];
#pragma unroll
        for (int k = 0; k < NC; ++k) {
            const float2 in = reinterpret_cast<const float2*>(x + (size_t) k * n_in)[pair];
            acc[k] = __fmaf_rn(f32_from_bf16((uint16_t) wv), in.x, acc[k]);
            acc[k] = __fmaf_rn(f32_from_bf16((uint16_t) (wv >> 16)), in.y, acc[k]);
        }
    }
    __shared__ float part[NC][32];
    if (t >= 8 && t < 32)
#pragma unroll
        for (int k = 0; k < NC; ++k) part[k][t] = 0.f;
#pragma unroll
    for (int k = 0; k < NC; ++k) {
        const float v = warp_sum_xor(acc[k]);
        if (lane == 0) part[k][warp] = v;
    }
    __syncthreads();
    if (t < 32)
#pragma unroll
        for (int k = 0; k < NC; ++k) acc[k] = warp_sum_xor(part[k][t]);
    if (t == 0)
#pragma unroll
        for (int k = 0; k < NC; ++k) y[(size_t) k * n_out + row] = acc[k];
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const uint32_t a = __bfloat16_as_ushort(__float2bfloat16_rn(lo));
    const uint32_t b = __bfloat16_as_ushort(__float2bfloat16_rn(hi));
    return a | (b << 16);
}

__global__ void __launch_bounds__(kWarps * 32) bf16_tc_kernel(const uint16_t* __restrict__ w,
                                                              const float* __restrict__ x, float* __restrict__ y,
                                                              int n_in, int n_out, int n_tok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ float part[kWarps][kRows][kCols];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;                   // the fragment's group and thread in group
    const int r0 = blockIdx.x * kRows;
    const int span = n_in / kWarps, k_begin = warp * span, k_end = k_begin + span;
    const uint16_t* wa = w + (size_t) (r0 + g) * n_in;       // rows g and g + 8 of the tile
    const uint16_t* wb = wa + (size_t) 8 * n_in;
    const bool col_on = g < n_tok;                            // B column g
    const float* xc = x + (size_t) (col_on ? g : 0) * n_in;
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = k_begin; k < k_end; k += 16) {
        const int ka = k + t * 2;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(wa + ka);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(wb + ka);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(wa + ka + 8);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(wb + ka + 8);
        uint32_t b0 = 0, b1 = 0;
        if (col_on) {
            const float2 v0 = *reinterpret_cast<const float2*>(xc + ka);
            const float2 v1 = *reinterpret_cast<const float2*>(xc + ka + 8);
            b0 = pack_bf16(v0.x, v0.y);
            b1 = pack_bf16(v1.x, v1.y);
        }
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
            "{%0,%1,%2,%3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    part[warp][g][t * 2] = c[0];
    part[warp][g][t * 2 + 1] = c[1];
    part[warp][g + 8][t * 2] = c[2];
    part[warp][g + 8][t * 2 + 1] = c[3];
    __syncthreads();
    if (threadIdx.x < kRows * kCols) {
        const int row = threadIdx.x / kCols, col = threadIdx.x % kCols;
        if (col < n_tok) {
            float s = part[0][row][col];
#pragma unroll
            for (int i = 1; i < kWarps; ++i) s += part[i][row][col];
            y[(size_t) col * n_out + r0 + row] = s;
        }
    }
#endif
}

}  // namespace

void bf16_tc_set(bool on) { g_tc.store(on); }
bool bf16_tc_on() { return g_tc.load(); }

bool bf16_tc_supported(int n_in, int n_out, int n_tok) {
    return n_in > 0 && n_in % (kWarps * 16) == 0 && n_out > 0 && n_out % kRows == 0 && n_tok >= 1 && n_tok <= kCols;
}

bool bf16_tc_mm(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok, void* stream) {
    // 4-byte w words and 8-byte x pairs: the rows start where the arena and the slab put them (256-byte aligned)
    if (!bf16_tc_supported(n_in, n_out, n_tok) || ((uintptr_t) w & 3) != 0 || ((uintptr_t) x & 7) != 0) return false;
    bf16_tc_kernel<<<(unsigned) (n_out / kRows), kWarps * 32, 0, (cudaStream_t) stream>>>(w, x, y, n_in, n_out, n_tok);
    return true;
}

void bf16_proj(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok, void* stream) {
    if (g_tc.load() && bf16_tc_mm(w, x, y, n_in, n_out, n_tok, stream)) return;
    if (n_tok >= 1 && n_tok <= 8 && n_in > 0 && (n_in & 1) == 0 && n_out > 0 && w != nullptr && x != nullptr &&
        y != nullptr && ((uintptr_t) x & 7u) == 0 && ((uintptr_t) w & 3u) == 0 &&
        mmvf_block_size_host(n_in) == kMmvfBlock) {
        const cudaStream_t st = (cudaStream_t) stream;
        switch (n_tok) {
            case 1: bf16_mmvf_fast_kernel<1><<<(unsigned) n_out, kMmvfBlock, 0, st>>>(x, w, y, n_in, n_out); return;
            case 2: bf16_mmvf_fast_kernel<2><<<(unsigned) n_out, kMmvfBlock, 0, st>>>(x, w, y, n_in, n_out); return;
            case 3: bf16_mmvf_fast_kernel<3><<<(unsigned) n_out, kMmvfBlock, 0, st>>>(x, w, y, n_in, n_out); return;
            case 4: bf16_mmvf_fast_kernel<4><<<(unsigned) n_out, kMmvfBlock, 0, st>>>(x, w, y, n_in, n_out); return;
            case 5: bf16_mmvf_fast_kernel<5><<<(unsigned) n_out, kMmvfBlock, 0, st>>>(x, w, y, n_in, n_out); return;
            case 6: bf16_mmvf_fast_kernel<6><<<(unsigned) n_out, kMmvfBlock, 0, st>>>(x, w, y, n_in, n_out); return;
            case 7: bf16_mmvf_fast_kernel<7><<<(unsigned) n_out, kMmvfBlock, 0, st>>>(x, w, y, n_in, n_out); return;
            case 8: bf16_mmvf_fast_kernel<8><<<(unsigned) n_out, kMmvfBlock, 0, st>>>(x, w, y, n_in, n_out); return;
        }
    }
    bf16_gemv_fp32_mmvf_multi(x, n_in, w, y, n_out, n_in, n_out, n_tok, stream);
}

}  // namespace halo::kernels
