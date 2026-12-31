// tests/models/mistral5/mxfp8_parity_fill.cu - deterministic synthetic BF16 weights and power-of-two F32 qscale
// values for the MXFP8 projection parity test. One Pseudo-random BF16 value per weight and one UE8M0-compatible
// qscale exponent per 32-value block, so mxfp8_quantize_bf16 produces the MXFP8 codes and scales under test.
#include "halo/kernels/bf16_bits.hpp"

#include <cuda_runtime.h>

namespace halo::models::mistral5::test {
namespace {

__global__ void fill_source_kernel(uint16_t* __restrict__ weight, uint32_t* __restrict__ qscale,
                                   size_t weight_base, size_t scale_base, size_t weight_elems, size_t scale_elems) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < weight_elems) {
        const size_t idx = weight_base + i;
        uint32_t h = (uint32_t) (idx * 2654435761ull);
        h ^= h >> 15;
        h *= 2246822519u;
        h ^= h >> 13;
        h *= 3266489917u;
        h ^= h >> 16;
        const float mag = (float) (h & 0xffffu) / 65535.0f;
        const float value = ((h >> 16) & 1u ? 1.0f : -1.0f) * (0.01f + mag * 2.99f);
        weight[i] = ::halo::kernels::native_bf16_from_f32(value);
    }
    if (i < scale_elems) {
        const size_t idx = scale_base + i;
        uint32_t h = (uint32_t) (idx * 0x9e3779b1u);
        h ^= h >> 13;
        h *= 0x85ebca6bu;
        h ^= h >> 16;
        const uint32_t exp = 122u + (h % 7u);   // 2^-5 .. 2^1; |scaled| <= 3 / 2^-5 = 96 < 448
        qscale[i] = exp << 23;
    }
}

}  // namespace

void fill_mxfp8_source(uint16_t* weight, uint32_t* qscale, int n_in, int n_out, int row0, int rows, void* stream) {
    const size_t blocks = (size_t) n_in / 32u;
    const size_t weight_elems = (size_t) rows * (size_t) n_in;
    const size_t scale_elems = (size_t) rows * blocks;
    const size_t total = weight_elems > scale_elems ? weight_elems : scale_elems;
    const unsigned threads = 256;
    const unsigned grid = (unsigned) ((total + threads - 1) / threads);
    fill_source_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(
        weight, qscale, (size_t) row0 * (size_t) n_in, (size_t) row0 * blocks, weight_elems, scale_elems);
}

}  // namespace halo::models::mistral5::test
