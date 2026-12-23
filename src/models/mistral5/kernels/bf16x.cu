// src/models/mistral5/kernels/bf16x.cu - fixed-rate BF16X block-32 decode and fused projections.
#include "halo/models/mistral5/bf16x.hpp"
#include "halo/kernels/bf16_bits.hpp"
#include "halo/log.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace halo::models::mistral5::kernels {
namespace {
constexpr int kBlock = 32;
constexpr int kBlockBytes = 46;

__device__ __forceinline__ uint32_t load_u32_unaligned(const uint8_t* p) {
    const uintptr_t a = (uintptr_t) p;
    const uint32_t* pa = reinterpret_cast<const uint32_t*>(a & ~(uintptr_t) 3);
    const int sh = (int) (a & 3) * 8;
    return sh == 0 ? __ldg(pa) : __funnelshift_r(__ldg(pa), __ldg(pa + 1), sh);
}

__device__ __forceinline__ uint16_t bf16x_bits(const uint8_t* blk, int lane) {
    const uint32_t emax = blk[lane >> 4];
    const uint32_t sign = (blk[2 + (lane >> 3)] >> (lane & 7)) & 1u;
    const int mb = 7 * lane;
    const uint32_t mw = load_u32_unaligned(blk + 6 + (mb >> 3));
    const uint32_t mant = (mw >> (mb & 7)) & 0x7Fu;
    const int db = 3 * lane;
    const uint32_t dw = load_u32_unaligned(blk + 34 + (db >> 3));
    const uint32_t delta = (dw >> (db & 7)) & 7u;
    const uint32_t expo = delta < 7 ? emax - delta : 0u;
    return (uint16_t) ((sign << 15) | (expo << 7) | mant);
}

__device__ __forceinline__ float bf16x_value(const uint8_t* blk, int lane) {
    const uint16_t bits = bf16x_bits(blk, lane);
    return __uint_as_float((uint32_t) bits << 16);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float relu2_round(float v) {
    const float cl = 16.f * tanhf(v / 16.f);
    const float cb = ::halo::kernels::f32_from_bf16(::halo::kernels::bf16_from_f32(cl));
    const float r = cb > 0.f ? cb : 0.f;
    return ::halo::kernels::f32_from_bf16(::halo::kernels::bf16_from_f32(r * r));
}

template <int NT, bool RELU2>
__global__ void bf16x_proj_kernel(Bf16xWeight w, const int32_t* map, const float* __restrict__ x,
                                  float* __restrict__ y, int n_in, int n_out, int n_tok) {
    const int lane = (int) (threadIdx.x & 31);
    const int warp = (int) (threadIdx.x >> 5);
    const int out_row = (int) blockIdx.x * (int) (blockDim.x >> 5) + warp;
    if (out_row >= n_out) return;
    const int src_row = map != nullptr ? map[out_row] : out_row;
    if (src_row < 0) return;
    const uint8_t* row_blocks =
        w.blocks + (size_t) src_row * (size_t) w.row_blocks * (size_t) kBlockBytes;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int b = 0; b < w.row_blocks; ++b) {
        const float wt = bf16x_value(row_blocks + (size_t) b * kBlockBytes, lane);
        const int k = b * kBlock + lane;
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (t < n_tok) acc[t] = fmaf(wt, x[(size_t) t * (size_t) n_in + k], acc[t]);
    }
    if (w.lossless) {
        const uint32_t* pairs = reinterpret_cast<const uint32_t*>(w.entries);
        const uint32_t begin = w.row_off[src_row];
        const uint32_t end = w.row_off[src_row + 1];
        for (uint32_t e = begin + (uint32_t) lane; e < end; e += 32u) {
            const uint32_t pair = pairs[e];
            const uint32_t col = pair & 0xFFFFu;
            const uint16_t obits = (uint16_t) (pair >> 16);
            const uint8_t* blk = row_blocks + (size_t) (col >> 5) * kBlockBytes;
            const float wrong = bf16x_value(blk, (int) (col & 31u));
            const float diff = __uint_as_float((uint32_t) obits << 16) - wrong;
            const int k = (int) col;
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (t < n_tok) acc[t] = fmaf(diff, x[(size_t) t * (size_t) n_in + k], acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < n_tok) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) y[(size_t) t * (size_t) n_out + out_row] = RELU2 ? relu2_round(v) : v;
        }
    }
}

template <int Rows>
__global__ void bf16x_gdp_project_kernel(Bf16xGdp m, const float* __restrict__ x) {
    const int out_col = (int) blockIdx.x;
    constexpr int widths[] = {3072, 9216, 4608, 1536, 24, 72};
    int which = 0, col = out_col;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        if (col < widths[i]) {
            which = i;
            break;
        }
        col -= widths[i];
    }
    const Bf16xWeight& w = m.weights[which];
    const int stride = widths[which];
    const uint8_t* row_blocks =
        w.blocks + (size_t) col * (size_t) w.row_blocks * (size_t) kBlockBytes;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    float acc[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) acc[r] = 0.0f;
    for (int b = warp; b < w.row_blocks; b += 8) {
        const float wt = bf16x_value(row_blocks + (size_t) b * kBlockBytes, lane);
        const int k = b * kBlock + lane;
#pragma unroll
        for (int r = 0; r < Rows; ++r) acc[r] = fmaf(wt, x[(size_t) r * 3072 + k], acc[r]);
    }
    if (w.lossless) {
        const uint32_t* pairs = reinterpret_cast<const uint32_t*>(w.entries);
        const uint32_t begin = w.row_off[col];
        const uint32_t end = w.row_off[col + 1];
        for (uint32_t e = begin + (uint32_t) tid; e < end; e += 256u) {
            const uint32_t pair = pairs[e];
            const uint32_t k = pair & 0xFFFFu;
            const uint16_t obits = (uint16_t) (pair >> 16);
            const uint8_t* blk = row_blocks + (size_t) (k >> 5) * kBlockBytes;
            const float wrong = bf16x_value(blk, (int) (k & 31u));
            const float diff = __uint_as_float((uint32_t) obits << 16) - wrong;
#pragma unroll
            for (int r = 0; r < Rows; ++r) acc[r] = fmaf(diff, x[(size_t) r * 3072 + k], acc[r]);
        }
    }
    __shared__ float part[8][Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const float v = warp_sum(acc[r]);
        if (lane == 0) part[warp][r] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < Rows) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum += part[i][lane];
        m.outputs[which][lane * stride + col] = sum;
    }
}

__global__ void bf16x_dequant_kernel(Bf16xWeight w, uint16_t* __restrict__ out, int64_t total, int n_in) {
    const int64_t step = (int64_t) gridDim.x * blockDim.x;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += step) {
        const int64_t row = idx / n_in;
        const int k = (int) (idx - row * n_in);
        const uint8_t* blk = w.blocks + ((size_t) row * (size_t) w.row_blocks + (size_t) (k >> 5)) * kBlockBytes;
        out[idx] = bf16x_bits(blk, k & 31);
    }
}

__global__ void bf16x_apply_ovf_kernel(uint16_t* __restrict__ out, const uint32_t* __restrict__ row_off,
                                       const uint16_t* __restrict__ entries, int n_in, int n_out) {
    const int row = (int) blockIdx.x;
    if (row >= n_out) return;
    const uint32_t* pairs = reinterpret_cast<const uint32_t*>(entries);
    const uint32_t begin = row_off[row], end = row_off[row + 1];
    for (uint32_t e = begin + threadIdx.x; e < end; e += blockDim.x) {
        const uint32_t pair = pairs[e];
        out[(size_t) row * (size_t) n_in + (pair & 0xFFFFu)] = (uint16_t) (pair >> 16);
    }
}

inline void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        halo::log::error("halo mistral5", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

}  // namespace

void bf16x_proj(const Bf16xWeight& w, const float* x, float* y, int n_in, int n_out, int n_tok, bool relu2,
                void* stream) {
    if (n_in <= 0 || (n_in & 31) != 0 || n_out <= 0 || n_tok < 1 || n_tok > 8 || w.blocks == nullptr ||
        w.row_blocks != n_in / kBlock) {
        halo::log::error("halo mistral5", "bf16x_proj: bad shape %d x %d x %d", n_tok, n_out, n_in);
        std::abort();
    }
    const dim3 grid((unsigned) ((n_out + 3) / 4));
    const dim3 block(128);
    const cudaStream_t st = (cudaStream_t) stream;
#define BX_CASE(N) \
    case N: \
        if (relu2) bf16x_proj_kernel<N, true><<<grid, block, 0, st>>>(w, nullptr, x, y, n_in, n_out, n_tok); \
        else bf16x_proj_kernel<N, false><<<grid, block, 0, st>>>(w, nullptr, x, y, n_in, n_out, n_tok); \
        break
    switch (n_tok) {
        BX_CASE(1); BX_CASE(2); BX_CASE(3); BX_CASE(4);
        BX_CASE(5); BX_CASE(6); BX_CASE(7); BX_CASE(8);
    }
#undef BX_CASE
    check("bf16x_proj");
}

void bf16x_proj_map_rows(const Bf16xWeight& w, const int32_t* map, const float* x, float* y, int n_in, int n_out,
                         int n_tok, void* stream) {
    if (n_in <= 0 || (n_in & 31) != 0 || n_out <= 0 || n_tok < 1 || n_tok > 8 || w.blocks == nullptr ||
        w.row_blocks != n_in / kBlock || map == nullptr) {
        halo::log::error("halo mistral5", "bf16x_proj_map_rows: bad shape %d x %d x %d", n_tok, n_out, n_in);
        std::abort();
    }
    const dim3 grid((unsigned) ((n_out + 3) / 4));
    const dim3 block(128);
    const cudaStream_t st = (cudaStream_t) stream;
#define BX_MAP_CASE(N) \
    case N: bf16x_proj_kernel<N, false><<<grid, block, 0, st>>>(w, map, x, y, n_in, n_out, n_tok); break
    switch (n_tok) {
        BX_MAP_CASE(1); BX_MAP_CASE(2); BX_MAP_CASE(3); BX_MAP_CASE(4);
        BX_MAP_CASE(5); BX_MAP_CASE(6); BX_MAP_CASE(7); BX_MAP_CASE(8);
    }
#undef BX_MAP_CASE
    check("bf16x_proj_map_rows");
}

void bf16x_gdp_project_window(const Bf16xGdp& m, const float* x, int rows, void* stream) {
    constexpr int outputs = 3072 + 9216 + 4608 + 1536 + 24 + 72;
    const cudaStream_t st = (cudaStream_t) stream;
    switch (rows) {
        case 1: bf16x_gdp_project_kernel<1><<<outputs, 256, 0, st>>>(m, x); break;
        case 2: bf16x_gdp_project_kernel<2><<<outputs, 256, 0, st>>>(m, x); break;
        case 3: bf16x_gdp_project_kernel<3><<<outputs, 256, 0, st>>>(m, x); break;
        case 4: bf16x_gdp_project_kernel<4><<<outputs, 256, 0, st>>>(m, x); break;
        case 5: bf16x_gdp_project_kernel<5><<<outputs, 256, 0, st>>>(m, x); break;
        case 6: bf16x_gdp_project_kernel<6><<<outputs, 256, 0, st>>>(m, x); break;
        case 7: bf16x_gdp_project_kernel<7><<<outputs, 256, 0, st>>>(m, x); break;
        case 8: bf16x_gdp_project_kernel<8><<<outputs, 256, 0, st>>>(m, x); break;
        default:
            halo::log::error("halo mistral5", "bf16x_gdp_project_window: bad rows T=%d", rows);
            std::abort();
    }
    check("bf16x_gdp_project_window");
}

void bf16x_to_bf16(const Bf16xWeight& w, uint16_t* out, int n_in, int n_out, void* stream) {
    if (n_in <= 0 || (n_in & 31) != 0 || n_out <= 0 || w.blocks == nullptr || w.row_blocks != n_in / kBlock) {
        halo::log::error("halo mistral5", "bf16x_to_bf16: bad shape %d x %d", n_out, n_in);
        std::abort();
    }
    const int64_t total = (int64_t) n_in * (int64_t) n_out;
    const int blocks = (int) std::min<int64_t>((total + 255) / 256, 65535);
    const cudaStream_t st = (cudaStream_t) stream;
    bf16x_dequant_kernel<<<blocks, 256, 0, st>>>(w, out, total, n_in);
    if (w.lossless) bf16x_apply_ovf_kernel<<<(unsigned) n_out, 256, 0, st>>>(out, w.row_off, w.entries, n_in, n_out);
    check("bf16x_to_bf16");
}

}  // namespace halo::models::mistral5::kernels
