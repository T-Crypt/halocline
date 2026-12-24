// src/models/mistral5/kernels/q8_prefill.cu - BF16 weights to ggml Q8_0 blocks for MMQ prompt products.
#include "halo/models/mistral5/kernels.hpp"
#include "q8_block.cuh"

#include "halo/kernels/bf16_bits.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace halo::models::mistral5::kernels {
namespace {

using ::halo::kernels::f32_from_bf16;

__global__ void bf16_to_q8_0_kernel(const uint16_t* __restrict__ w, uint8_t* __restrict__ out,
                                    int64_t n_blocks) {
    const int lane = (int) (threadIdx.x & 31u);
    const int64_t b = (int64_t) (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const float v = f32_from_bf16(w[b * 32 + lane]);
    quantize_q8_0_block_warp(v, out + b * 34, lane);
}

__global__ void q8_bounds_kernel(int32_t* dst, int32_t rows) {
    if (threadIdx.x == 0) {
        dst[0] = 0;
        dst[1] = rows;
    }
}

}  // namespace

void q8_set_bounds(int32_t* dst, int32_t rows, void* stream) {
    q8_bounds_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(dst, rows);
}

void bf16_to_q8_0(const uint16_t* w, int64_t n, uint8_t* out, void* stream) {
    const int64_t blocks = n / 32;
    if (blocks <= 0) return;
    const int threads = 256;
    const int warps = threads / 32;
    const unsigned grid = (unsigned) ((blocks + warps - 1) / warps);
    bf16_to_q8_0_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(w, out, blocks);
}

}  // namespace halo::models::mistral5::kernels
