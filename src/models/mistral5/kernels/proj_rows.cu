// src/models/mistral5/kernels/proj_rows.cu - BF16 trunk projection over a large prefill block, bitwise per column.
//
// One thread owns the same column pairs as the decode matvec. Its outer product reuses eight
// activations and eight weights across a tile, then reduces each output in the decode order.
#include "halo/models/mistral5/kernels.hpp"

#include "halo/kernels/bf16_bits.hpp"
#include "halo/log.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace halo::models::mistral5::kernels {
namespace {
using ::halo::kernels::f32_from_bf16;

constexpr int kBN = 8;
constexpr int kNT = 8;

__device__ __forceinline__ float mmvf_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}

template <int Rows>
__global__ void gdp_project_kernel(GdpProjections matrices, const float* __restrict__ x) {
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    constexpr int widths[] = {3072, 9216, 4608, 1536, 24, 72};
    int col = (int) blockIdx.x, stride = 0;
    const uint32_t* weights = nullptr;
    float* output = nullptr;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        if (col < widths[i]) {
            stride = widths[i];
            weights = reinterpret_cast<const uint32_t*>(matrices.weights[i]) + (size_t) col * 1536;
            output = matrices.outputs[i] + col;
            break;
        }
        col -= widths[i];
    }
    float acc[Rows]{};
#pragma unroll
    for (int p = tid; p < 1536; p += 256) {
        const uint32_t w = weights[p];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float2 v = reinterpret_cast<const float2*>(x)[r * 1536 + p];
            acc[r] = __fmaf_rn(f32_from_bf16((uint16_t) w), v.x, acc[r]);
            acc[r] = __fmaf_rn(f32_from_bf16((uint16_t) (w >> 16)), v.y, acc[r]);
        }
    }
    __shared__ float partial[Rows][8];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const float value = mmvf_warp_sum(acc[r]);
        if (lane == 0) partial[r][warp] = value;
    }
    __syncthreads();
    if (warp < Rows) {
        const float sum = mmvf_warp_sum(lane < 8 ? partial[warp][lane] : 0.f);
        if (lane == 0) output[warp * stride] = sum;
    }
}

template <int B, bool Full>
__global__ void __launch_bounds__(B) bf16_proj_rows_kernel(const uint16_t* __restrict__ w, const float* __restrict__ x,
                                                         float* __restrict__ y, int n_in, int n_out, int n_tok) {
    constexpr int warps = B / 32;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int o0 = (int) blockIdx.x * kBN, t0 = (int) blockIdx.y * kNT;
    const int pairs = n_in / 2;
    float acc[kBN][kNT]{};
    for (int p = tid; p < pairs; p += B) {
        float2 in[kNT];
#pragma unroll
        for (int t = 0; t < kNT; ++t)
            in[t] = Full || t0 + t < n_tok ? reinterpret_cast<const float2*>(x)[(size_t) (t0 + t) * pairs + p]
                                   : make_float2(0.f, 0.f);
#pragma unroll
        for (int o = 0; o < kBN; ++o) {
            const uint32_t v = Full || o0 + o < n_out ? reinterpret_cast<const uint32_t*>(w)[(size_t) (o0 + o) * pairs + p] : 0;
            const float lo = f32_from_bf16((uint16_t) v);
            const float hi = f32_from_bf16((uint16_t) (v >> 16));
#pragma unroll
            for (int t = 0; t < kNT; ++t) {
                acc[o][t] = __fmaf_rn(lo, in[t].x, acc[o][t]);
                acc[o][t] = __fmaf_rn(hi, in[t].y, acc[o][t]);
            }
        }
    }
    // At XOR distance d, the two lanes retain opposite halves of the outputs.
    // Each exchange reduces both outputs, in the same order as the decode dot product.
    constexpr int cells = kBN * kNT;
    __shared__ float partial[warps][cells];
#pragma unroll
    for (int start = 0; start < cells; start += 32) {
        float sums[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) sums[i] = acc[(start + i) % kBN][(start + i) / kBN];
#pragma unroll
        for (int d = 16; d; d >>= 1) {
#pragma unroll
            for (int i = 0; i < d; ++i) {
                const float lo = sums[i], hi = sums[i + d];
                const float peer = __shfl_xor_sync(0xffffffffu, (lane & d) ? lo : hi, d);
                sums[i] = ((lane & d) ? hi : lo) + peer;
            }
        }
        partial[warp][start + lane] = sums[0];
    }
    __syncthreads();
    for (int i = tid; i < cells; i += B) {
        float v[8]{};
#pragma unroll
        for (int j = 0; j < warps; ++j) v[j] = partial[j][i];
#pragma unroll
        for (int d = 4; d; d >>= 1)
#pragma unroll
            for (int j = 0; j < d; ++j) v[j] += v[j + d];
        const int o = o0 + i % kBN, t = t0 + i / kBN;
        if (Full || (o < n_out && t < n_tok)) y[(size_t) t * n_out + o] = warps == 1 ? partial[0][i] : v[0];
    }
}

int mmvf_block_size(int64_t n_in) {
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

__global__ void f32_to_bf16_split_kernel(const float* __restrict__ x, uint16_t* __restrict__ hi,
                                         uint16_t* __restrict__ mid, int64_t n) {
    const int64_t step = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) {
        const float v = x[i];
        const uint16_t h = ::halo::kernels::bf16_from_f32(v);
        hi[i] = h;
        mid[i] = ::halo::kernels::bf16_from_f32(v - f32_from_bf16(h));
    }
}

__global__ void f32_to_bf16_residual_kernel(const float* __restrict__ x, const uint16_t* __restrict__ hi,
                                            uint16_t* __restrict__ mid_lo, int64_t n) {
    const int64_t step = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) {
        const uint16_t m = mid_lo[i];
        mid_lo[i] = ::halo::kernels::bf16_from_f32(x[i] - f32_from_bf16(hi[i]) - f32_from_bf16(m));
    }
}

template <int B>
void project_tiles(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok, cudaStream_t stream) {
    const int full = n_out % kBN == 0 ? n_tok / kNT : 0;
    if (full) {
        const dim3 grid(n_out / kBN, full);
        bf16_proj_rows_kernel<B, true><<<grid, B, 0, stream>>>(w, x, y, n_in, n_out, n_tok);
    }
    const size_t offset = (size_t) full * kNT;
    const int tail = n_tok - (int) offset;
    if (tail) {
        const dim3 grid((n_out + kBN - 1) / kBN, (tail + kNT - 1) / kNT);
        bf16_proj_rows_kernel<B, false><<<grid, B, 0, stream>>>(w, x + offset * n_in, y + offset * n_out, n_in, n_out, tail);
    }
}

}  // namespace

void gdp_project_window(GdpProjections matrices, const float* x, int rows, void* stream) {
    constexpr int outputs = 3072 + 9216 + 4608 + 1536 + 24 + 72;
    const cudaStream_t st = (cudaStream_t) stream;
    switch (rows) {
        case 1: gdp_project_kernel<1><<<outputs, 256, 0, st>>>(matrices, x); break;
        case 2: gdp_project_kernel<2><<<outputs, 256, 0, st>>>(matrices, x); break;
        case 3: gdp_project_kernel<3><<<outputs, 256, 0, st>>>(matrices, x); break;
        case 4: gdp_project_kernel<4><<<outputs, 256, 0, st>>>(matrices, x); break;
        default:
            halo::log::error("halo mistral5", "gdp_project_window: bad rows T=%d", rows);
            std::abort();
    }
}

void f32_to_bf16_split(const float* x, uint16_t* hi, uint16_t* mid, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t blocks64 = (n + 255) / 256;
    const unsigned blocks = (unsigned) (blocks64 > 65535 ? 65535 : blocks64);
    f32_to_bf16_split_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(x, hi, mid, n);
}

void f32_to_bf16_residual(const float* x, const uint16_t* hi, uint16_t* mid_lo, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t blocks64 = (n + 255) / 256;
    const unsigned blocks = (unsigned) (blocks64 > 65535 ? 65535 : blocks64);
    f32_to_bf16_residual_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(x, hi, mid_lo, n);
}

void bf16_proj_rows(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok, void* stream) {
    if (n_in <= 0 || (n_in & 1) != 0 || n_out <= 0 || n_tok <= 0) return;
    const int block = mmvf_block_size(n_in);
    const cudaStream_t st = (cudaStream_t) stream;
#define HALO_M5_PROJ_CASE(N) \
    if (block == N) { \
        project_tiles<N>(w, x, y, n_in, n_out, n_tok, st); \
        return; \
    }
    HALO_M5_PROJ_CASE(32);
    HALO_M5_PROJ_CASE(64);
    HALO_M5_PROJ_CASE(96);
    HALO_M5_PROJ_CASE(128);
    HALO_M5_PROJ_CASE(160);
    HALO_M5_PROJ_CASE(192);
    HALO_M5_PROJ_CASE(224);
    HALO_M5_PROJ_CASE(256);
#undef HALO_M5_PROJ_CASE
}

}  // namespace halo::models::mistral5::kernels
