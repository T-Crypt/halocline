// src/models/mistral5/kernels/bf16x.cu - fixed-rate BF16X block-32 decode and fused projections.
#include "halo/models/mistral5/bf16x.hpp"
#include "halo/kernels/bf16_bits.hpp"
#include "halo/log.hpp"
#include "q8_block.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace halo::models::mistral5::kernels {
namespace {
constexpr int kBlock = 32;

__device__ __forceinline__ int packed_emax_bytes_dev(int row_blocks) {
    return ((2 * row_blocks + 15) / 16) * 16;
}
__device__ __forceinline__ int packed_words_dev(int row_blocks) { return (11 * row_blocks + 31) / 32; }
__device__ __forceinline__ size_t packed_row_bytes_dev(int row_blocks) {
    return (size_t) packed_emax_bytes_dev(row_blocks) + (size_t) packed_words_dev(row_blocks) * 128;
}

__device__ __forceinline__ float bf16x_value_packed_at(const uint8_t* row, int row_blocks, int b, int lane) {
    const uint32_t emax = __ldcs(row + 2 * (size_t) b + (size_t) (lane >> 4));
    const int bit = 11 * b, w = bit >> 5, off = bit & 31;
    const uint32_t* bits = reinterpret_cast<const uint32_t*>(row + packed_emax_bytes_dev(row_blocks));
    uint64_t win = __ldcs(bits + (size_t) w * 32 + lane);
    if (off + 11 > 32) win |= (uint64_t) __ldcs(bits + (size_t) (w + 1) * 32 + lane) << 32;
    const uint32_t code = (uint32_t) (win >> off) & 0x7FFu;
    const uint32_t sign = (code >> 10) & 1u, mant = (code >> 3) & 0x7Fu, delta = code & 7u;
    const uint32_t expo = delta < 7u ? emax - delta : 0u;
    const uint16_t bf = (uint16_t) ((sign << 15) | (expo << 7) | mant);
    return __uint_as_float((uint32_t) bf << 16);
}

__device__ __forceinline__ float bf16x_value_packed_col(const uint8_t* row, int row_blocks, int col) {
    return bf16x_value_packed_at(row, row_blocks, col >> 5, col & 31);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float relu2_round(float v) {
    const float cl = 16.f * __tanhf(v / 16.f);
    const float cb = ::halo::kernels::f32_from_bf16(::halo::kernels::native_bf16_from_f32(cl));
    const float r = cb > 0.f ? cb : 0.f;
    return ::halo::kernels::f32_from_bf16(::halo::kernels::native_bf16_from_f32(r * r));
}

template <int NT, bool RELU2, int OR>
__global__ void bf16x_proj_kernel(Bf16xWeight w, const int32_t* map, const float* __restrict__ x,
                                  float* __restrict__ y, int n_in, int n_out) {
    const int lane = (int) (threadIdx.x & 31);
    const int warp = (int) (threadIdx.x >> 5);
    const int out_row = ((int) blockIdx.x * (int) (blockDim.x >> 5) + warp) * OR;
    if (out_row + OR > n_out) return;
    int src_row[OR];
    bool active[OR];
    if constexpr (OR == 1) {
        const int src = map != nullptr ? map[out_row] : out_row;
        if (src < 0) return;
        src_row[0] = src;
        active[0] = true;
    } else {
#pragma unroll
        for (int o = 0; o < OR; ++o) {
            const int target = out_row + o;
            const int src = map != nullptr ? map[target] : target;
            active[o] = src >= 0;
            src_row[o] = active[o] ? src : 0;
        }
    }
    const int B = w.row_blocks, W = packed_words_dev(B);
    const uint8_t* rows[OR];
    const uint32_t* bits[OR];
    uint32_t cur[OR], nxt[OR], ew[OR] = {};
#pragma unroll
    for (int o = 0; o < OR; ++o) {
        if (!active[o]) continue;
        rows[o] = w.blocks + (size_t) src_row[o] * packed_row_bytes_dev(B);
        bits[o] = reinterpret_cast<const uint32_t*>(rows[o] + packed_emax_bytes_dev(B));
        cur[o] = W > 0 ? __ldcs(bits[o] + lane) : 0u;
        nxt[o] = W > 1 ? __ldcs(bits[o] + 32 + lane) : 0u;
    }
    bool any_active = false;
#pragma unroll
    for (int o = 0; o < OR; ++o) any_active = any_active || active[o];
    if (!any_active) return;
    int plane = 0, shift = 0;
    float acc[OR][NT];
#pragma unroll
    for (int o = 0; o < OR; ++o)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[o][t] = 0.0f;
    for (int b = 0; b < B; ++b) {
        uint32_t code[OR];
#pragma unroll
        for (int o = 0; o < OR; ++o) {
            if (!active[o]) continue;
            const uint64_t win = (uint64_t) cur[o] | ((uint64_t) nxt[o] << 32);
            code[o] = (uint32_t) (win >> shift) & 0x7FFu;
        }
        shift += 11;
        if (shift >= 32) {
            ++plane;
#pragma unroll
            for (int o = 0; o < OR; ++o) {
                if (!active[o]) continue;
                cur[o] = nxt[o];
                nxt[o] = (plane + 1 < W) ? __ldcs(bits[o] + (size_t) (plane + 1) * 32 + lane) : 0u;
            }
            shift -= 32;
        }
        if ((b & 1) == 0)
#pragma unroll
            for (int o = 0; o < OR; ++o) {
                if (active[o])
                    ew[o] = __ldcs(reinterpret_cast<const uint32_t*>(rows[o] + 2 * (size_t) b));
            }
        const int emax_shift = ((b & 1) << 4) + ((lane >> 4) << 3);
        float wt[OR];
#pragma unroll
        for (int o = 0; o < OR; ++o) {
            if (!active[o]) continue;
            const uint32_t emax = (ew[o] >> emax_shift) & 0xFFu;
            const uint32_t sign = (code[o] >> 10) & 1u, mant = (code[o] >> 3) & 0x7Fu, delta = code[o] & 7u;
            const uint32_t expo = delta < 7u ? emax - delta : 0u;
            wt[o] = __uint_as_float((uint32_t) ((uint16_t) ((sign << 15) | (expo << 7) | mant)) << 16);
        }
        const int k = b * kBlock + lane;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float xv = __ldg(x + (size_t) t * (size_t) n_in + k);
#pragma unroll
            for (int o = 0; o < OR; ++o) {
                if (active[o]) acc[o][t] = fmaf(wt[o], xv, acc[o][t]);
            }
        }
    }
    if (w.lossless) {
        const uint32_t* pairs = reinterpret_cast<const uint32_t*>(w.entries);
#pragma unroll
        for (int o = 0; o < OR; ++o) {
            if (!active[o]) continue;
            const uint32_t begin = w.row_off[src_row[o]], end = w.row_off[src_row[o] + 1];
            for (uint32_t e = begin + (uint32_t) lane; e < end; e += 32u) {
                const uint32_t pair = __ldcs(pairs + e);
                const int col = (int) (pair & 0xFFFFu);
                const float wrong = bf16x_value_packed_col(rows[o], B, col);
                const float diff = __uint_as_float((uint32_t) (pair >> 16) << 16) - wrong;
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    acc[o][t] = fmaf(diff, __ldg(x + (size_t) t * (size_t) n_in + col), acc[o][t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int o = 0; o < OR; ++o) {
            if (!active[o]) continue;
            const float v = warp_sum(acc[o][t]);
            if (lane == 0) y[(size_t) t * (size_t) n_out + out_row + o] = RELU2 ? relu2_round(v) : v;
        }
    }
}

template <int NT, bool RELU2, int NW, int OR>
__global__ void bf16x_proj_split_kernel(Bf16xWeight w, const int32_t* map, const float* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    const int lane = (int) (threadIdx.x & 31);
    const int warp = (int) (threadIdx.x >> 5);
    const int out_row = (int) blockIdx.x * OR;
    if (out_row + OR > n_out) return;
    int src_row[OR];
    if constexpr (OR == 1) {
        const int src = map != nullptr ? map[out_row] : out_row;
        if (src < 0) return;
        src_row[0] = src;
    } else {
#pragma unroll
        for (int o = 0; o < OR; ++o) src_row[o] = out_row + o;
    }
    const int B = w.row_blocks;
    const uint8_t* rows[OR];
#pragma unroll
    for (int o = 0; o < OR; ++o) rows[o] = w.blocks + (size_t) src_row[o] * packed_row_bytes_dev(B);
    float acc[OR][NT];
#pragma unroll
    for (int o = 0; o < OR; ++o)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[o][t] = 0.0f;
    for (int b = warp; b < B; b += NW) {
        float wt[OR];
#pragma unroll
        for (int o = 0; o < OR; ++o) wt[o] = bf16x_value_packed_at(rows[o], B, b, lane);
        const int k = b * kBlock + lane;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float xv = __ldg(x + (size_t) t * (size_t) n_in + k);
#pragma unroll
            for (int o = 0; o < OR; ++o) acc[o][t] = fmaf(wt[o], xv, acc[o][t]);
        }
    }
    if (w.lossless) {
        const uint32_t* pairs = reinterpret_cast<const uint32_t*>(w.entries);
#pragma unroll
        for (int o = 0; o < OR; ++o) {
            const uint32_t begin = w.row_off[src_row[o]], end = w.row_off[src_row[o] + 1];
            const uint32_t first = (uint32_t) (warp * 32 + lane);
            for (uint32_t e = begin + first; e < end; e += 32u * (uint32_t) NW) {
                const uint32_t pair = __ldcs(pairs + e);
                const int col = (int) (pair & 0xFFFFu);
                const float wrong = bf16x_value_packed_col(rows[o], B, col);
                const float diff = __uint_as_float((uint32_t) (pair >> 16) << 16) - wrong;
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    acc[o][t] = fmaf(diff, __ldg(x + (size_t) t * (size_t) n_in + col), acc[o][t]);
            }
        }
    }
    __shared__ float part[OR][NW][NT];
#pragma unroll
    for (int o = 0; o < OR; ++o) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float v = warp_sum(acc[o][t]);
            if (lane == 0) part[o][warp][t] = v;
        }
    }
    __syncthreads();
    if (warp == 0 && lane < NT) {
#pragma unroll
        for (int o = 0; o < OR; ++o) {
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < NW; ++i) sum += part[o][i][lane];
            y[(size_t) lane * (size_t) n_out + out_row + o] = RELU2 ? relu2_round(sum) : sum;
        }
    }
}

constexpr int kGdpOutputs = 3072 + 9216 + 4608 + 1536 + 24 + 72;

template <int Rows>
__global__ void bf16x_gdp_project_kernel(Bf16xGdp m, const float* __restrict__ x) {
    const int lane = (int) (threadIdx.x & 31);
    const int warp = (int) (threadIdx.x >> 5);
    const int out_col = (int) blockIdx.x * 16 + warp * 4;
    if (out_col >= kGdpOutputs) return;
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
    const int stride = widths[which], B = w.row_blocks, W = packed_words_dev(B);
    const uint8_t* rows[4];
    const uint32_t* bits[4];
    uint32_t cur[4], nxt[4], ew[4] = {};
#pragma unroll
    for (int o = 0; o < 4; ++o) {
        rows[o] = w.blocks + (size_t) (col + o) * packed_row_bytes_dev(B);
        bits[o] = reinterpret_cast<const uint32_t*>(rows[o] + packed_emax_bytes_dev(B));
        cur[o] = W > 0 ? __ldcs(bits[o] + lane) : 0u;
        nxt[o] = W > 1 ? __ldcs(bits[o] + 32 + lane) : 0u;
    }
    int plane = 0, shift = 0;
    float acc[4][Rows];
#pragma unroll
    for (int o = 0; o < 4; ++o)
#pragma unroll
        for (int r = 0; r < Rows; ++r) acc[o][r] = 0.0f;
    for (int b = 0; b < B; ++b) {
        uint32_t code[4];
#pragma unroll
        for (int o = 0; o < 4; ++o) {
            const uint64_t win = (uint64_t) cur[o] | ((uint64_t) nxt[o] << 32);
            code[o] = (uint32_t) (win >> shift) & 0x7FFu;
        }
        shift += 11;
        if (shift >= 32) {
            ++plane;
#pragma unroll
            for (int o = 0; o < 4; ++o) {
                cur[o] = nxt[o];
                nxt[o] = (plane + 1 < W) ? __ldcs(bits[o] + (size_t) (plane + 1) * 32 + lane) : 0u;
            }
            shift -= 32;
        }
        if ((b & 1) == 0)
#pragma unroll
            for (int o = 0; o < 4; ++o)
                ew[o] = __ldcs(reinterpret_cast<const uint32_t*>(rows[o] + 2 * (size_t) b));
        const int emax_shift = ((b & 1) << 4) + ((lane >> 4) << 3);
        float wt[4];
#pragma unroll
        for (int o = 0; o < 4; ++o) {
            const uint32_t emax = (ew[o] >> emax_shift) & 0xFFu;
            const uint32_t sign = (code[o] >> 10) & 1u, mant = (code[o] >> 3) & 0x7Fu, delta = code[o] & 7u;
            const uint32_t expo = delta < 7u ? emax - delta : 0u;
            wt[o] = __uint_as_float((uint32_t) ((uint16_t) ((sign << 15) | (expo << 7) | mant)) << 16);
        }
        const int k = b * kBlock + lane;
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float xv = __ldg(x + (size_t) r * 3072 + k);
#pragma unroll
            for (int o = 0; o < 4; ++o) acc[o][r] = fmaf(wt[o], xv, acc[o][r]);
        }
    }
    if (w.lossless) {
        const uint32_t* pairs = reinterpret_cast<const uint32_t*>(w.entries);
#pragma unroll
        for (int o = 0; o < 4; ++o) {
            const uint32_t begin = w.row_off[col + o], end = w.row_off[col + o + 1];
            for (uint32_t e = begin + (uint32_t) lane; e < end; e += 32u) {
                const uint32_t pair = __ldcs(pairs + e);
                const int k = (int) (pair & 0xFFFFu);
                const float wrong = bf16x_value_packed_col(rows[o], B, k);
                const float diff = __uint_as_float((uint32_t) (pair >> 16) << 16) - wrong;
#pragma unroll
                for (int r = 0; r < Rows; ++r)
                    acc[o][r] = fmaf(diff, __ldg(x + (size_t) r * 3072 + k), acc[o][r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
        for (int o = 0; o < 4; ++o) {
            const float v = warp_sum(acc[o][r]);
            if (lane == 0) m.outputs[which][r * stride + col + o] = v;
        }
    }
}

__global__ void bf16x_dequant_kernel(Bf16xWeight w, uint16_t* __restrict__ out, int n_in, int n_out) {
    const int lane = (int) (threadIdx.x & 31), warp = (int) (threadIdx.x >> 5);
    const int row = (int) blockIdx.x * 4 + warp;
    if (row >= n_out) return;
    const int B = w.row_blocks, W = packed_words_dev(B);
    const uint8_t* rp = w.blocks + (size_t) row * packed_row_bytes_dev(B);
    const uint32_t* bits = reinterpret_cast<const uint32_t*>(rp + packed_emax_bytes_dev(B));
    uint32_t cur = W > 0 ? __ldcs(bits + lane) : 0u;
    uint32_t nxt = W > 1 ? __ldcs(bits + 32 + lane) : 0u;
    int plane = 0, shift = 0;
    uint32_t ew = 0u;
    uint16_t* dst = out + (size_t) row * (size_t) n_in;
    for (int b = 0; b < B; ++b) {
        const uint64_t win = (uint64_t) cur | ((uint64_t) nxt << 32);
        const uint32_t code = (uint32_t) (win >> shift) & 0x7FFu;
        shift += 11;
        if (shift >= 32) {
            ++plane;
            cur = nxt;
            nxt = (plane + 1 < W) ? __ldcs(bits + (size_t) (plane + 1) * 32 + lane) : 0u;
            shift -= 32;
        }
        if ((b & 1) == 0) ew = __ldcs(reinterpret_cast<const uint32_t*>(rp + 2 * (size_t) b));
        const uint32_t emax = (ew >> (((b & 1) << 4) + ((lane >> 4) << 3))) & 0xFFu;
        const uint32_t sign = (code >> 10) & 1u, mant = (code >> 3) & 0x7Fu, delta = code & 7u;
        const uint32_t expo = delta < 7u ? emax - delta : 0u;
        dst[b * kBlock + lane] = (uint16_t) ((sign << 15) | (expo << 7) | mant);
    }
    if (w.lossless) {
        __syncwarp();
        const uint32_t* pairs = reinterpret_cast<const uint32_t*>(w.entries);
        const uint32_t begin = w.row_off[row], end = w.row_off[row + 1];
        for (uint32_t e = begin + (uint32_t) lane; e < end; e += 32u) {
            const uint32_t pair = __ldcs(pairs + e);
            out[(size_t) row * (size_t) n_in + (pair & 0xFFFFu)] = (uint16_t) (pair >> 16);
        }
    }
}

__global__ void bf16x_to_q8_0_kernel(Bf16xWeight w, uint8_t* __restrict__ out, int n_out) {
    const int lane = (int) (threadIdx.x & 31), warp = (int) (threadIdx.x >> 5);
    const int row = (int) blockIdx.x * 4 + warp;
    if (row >= n_out) return;
    const int B = w.row_blocks, W = packed_words_dev(B);
    const uint8_t* rp = w.blocks + (size_t) row * packed_row_bytes_dev(B);
    const uint32_t* bits = reinterpret_cast<const uint32_t*>(rp + packed_emax_bytes_dev(B));
    uint32_t cur = W > 0 ? __ldcs(bits + lane) : 0u;
    uint32_t nxt = W > 1 ? __ldcs(bits + 32 + lane) : 0u;
    int plane = 0, shift = 0;
    uint32_t ew = 0u;
    for (int b = 0; b < B; ++b) {
        const uint64_t win = (uint64_t) cur | ((uint64_t) nxt << 32);
        const uint32_t code = (uint32_t) (win >> shift) & 0x7FFu;
        shift += 11;
        if (shift >= 32) {
            ++plane;
            cur = nxt;
            nxt = (plane + 1 < W) ? __ldcs(bits + (size_t) (plane + 1) * 32 + lane) : 0u;
            shift -= 32;
        }
        if ((b & 1) == 0) ew = __ldcs(reinterpret_cast<const uint32_t*>(rp + 2 * (size_t) b));
        const uint32_t emax = (ew >> (((b & 1) << 4) + ((lane >> 4) << 3))) & 0xFFu;
        const uint32_t sign = (code >> 10) & 1u, mant = (code >> 3) & 0x7Fu, delta = code & 7u;
        const uint32_t expo = delta < 7u ? emax - delta : 0u;
        const uint16_t bf = (uint16_t) ((sign << 15) | (expo << 7) | mant);
        const float v = ::halo::kernels::f32_from_bf16(bf);
        quantize_q8_0_block_warp(v, out + ((size_t) row * B + b) * 34, lane);
    }
}

inline void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        halo::log::error("halo mistral5", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

template <bool RELU2, int NW, int OR>
void launch_split_cases(const Bf16xWeight& w, const int32_t* map, const float* x, float* y, int n_in, int n_out,
                        int n_tok, cudaStream_t st) {
#define BX_SPLIT_CASE(N) \
    case N: \
        bf16x_proj_split_kernel<N, RELU2, NW, OR> \
            <<<(unsigned) ((n_out + OR - 1) / OR), (unsigned) (NW * 32), 0, st>>>(w, map, x, y, n_in, n_out); \
        break
    switch (n_tok) {
        BX_SPLIT_CASE(1); BX_SPLIT_CASE(2); BX_SPLIT_CASE(3); BX_SPLIT_CASE(4);
        BX_SPLIT_CASE(5); BX_SPLIT_CASE(6); BX_SPLIT_CASE(7); BX_SPLIT_CASE(8);
    }
#undef BX_SPLIT_CASE
}

template <bool RELU2, int OR>
void launch_normal_cases(const Bf16xWeight& w, const int32_t* map, const float* x, float* y, int n_in, int n_out,
                         int n_tok, cudaStream_t st) {
    const dim3 grid((unsigned) ((n_out + 4 * OR - 1) / (4 * OR)));
    const dim3 block(128);
#define BX_CASE(N) \
    case N: \
        bf16x_proj_kernel<N, RELU2, OR><<<grid, block, 0, st>>>(w, map, x, y, n_in, n_out); \
        break
    switch (n_tok) {
        BX_CASE(1); BX_CASE(2); BX_CASE(3); BX_CASE(4);
        BX_CASE(5); BX_CASE(6); BX_CASE(7); BX_CASE(8);
    }
#undef BX_CASE
}

template <bool RELU2>
void launch_bf16x_proj(const Bf16xWeight& w, const int32_t* map, const float* x, float* y, int n_in, int n_out,
                       int n_tok, cudaStream_t st) {
    const bool pair = map == nullptr && (n_out & 1) == 0;
    if (n_out <= 64) {
        if (pair)
            launch_split_cases<RELU2, 16, 2>(w, map, x, y, n_in, n_out, n_tok, st);
        else
            launch_split_cases<RELU2, 16, 1>(w, map, x, y, n_in, n_out, n_tok, st);
    } else if (n_out <= 1536) {
        if (pair)
            launch_split_cases<RELU2, 8, 2>(w, map, x, y, n_in, n_out, n_tok, st);
        else
            launch_split_cases<RELU2, 8, 1>(w, map, x, y, n_in, n_out, n_tok, st);
    } else if ((n_out & 3) == 0)
        launch_normal_cases<RELU2, 4>(w, map, x, y, n_in, n_out, n_tok, st);
    else if ((n_out & 1) == 0)
        launch_normal_cases<RELU2, 2>(w, map, x, y, n_in, n_out, n_tok, st);
    else
        launch_normal_cases<RELU2, 1>(w, map, x, y, n_in, n_out, n_tok, st);
}

}  // namespace

void bf16x_proj(const Bf16xWeight& w, const float* x, float* y, int n_in, int n_out, int n_tok, bool relu2,
                void* stream) {
    if (n_in <= 0 || (n_in & 31) != 0 || n_out <= 0 || n_tok < 1 || n_tok > 8 || w.blocks == nullptr ||
        w.row_blocks != n_in / kBlock) {
        halo::log::error("halo mistral5", "bf16x_proj: bad shape %d x %d x %d", n_tok, n_out, n_in);
        std::abort();
    }
    const cudaStream_t st = (cudaStream_t) stream;
    if (relu2) launch_bf16x_proj<true>(w, nullptr, x, y, n_in, n_out, n_tok, st);
    else launch_bf16x_proj<false>(w, nullptr, x, y, n_in, n_out, n_tok, st);
    check("bf16x_proj");
}

void bf16x_proj_map_rows(const Bf16xWeight& w, const int32_t* map, const float* x, float* y, int n_in, int n_out,
                         int n_tok, void* stream) {
    if (n_in <= 0 || (n_in & 31) != 0 || n_out <= 0 || n_tok < 1 || n_tok > 8 || w.blocks == nullptr ||
        w.row_blocks != n_in / kBlock || map == nullptr) {
        halo::log::error("halo mistral5", "bf16x_proj_map_rows: bad shape %d x %d x %d", n_tok, n_out, n_in);
        std::abort();
    }
    const cudaStream_t st = (cudaStream_t) stream;
    launch_bf16x_proj<false>(w, map, x, y, n_in, n_out, n_tok, st);
    check("bf16x_proj_map_rows");
}

void bf16x_gdp_project_window(const Bf16xGdp& m, const float* x, int rows, void* stream) {
    constexpr int blocks = (kGdpOutputs + 15) / 16;
    const cudaStream_t st = (cudaStream_t) stream;
    switch (rows) {
        case 1: bf16x_gdp_project_kernel<1><<<blocks, 128, 0, st>>>(m, x); break;
        case 2: bf16x_gdp_project_kernel<2><<<blocks, 128, 0, st>>>(m, x); break;
        case 3: bf16x_gdp_project_kernel<3><<<blocks, 128, 0, st>>>(m, x); break;
        case 4: bf16x_gdp_project_kernel<4><<<blocks, 128, 0, st>>>(m, x); break;
        case 5: bf16x_gdp_project_kernel<5><<<blocks, 128, 0, st>>>(m, x); break;
        case 6: bf16x_gdp_project_kernel<6><<<blocks, 128, 0, st>>>(m, x); break;
        case 7: bf16x_gdp_project_kernel<7><<<blocks, 128, 0, st>>>(m, x); break;
        case 8: bf16x_gdp_project_kernel<8><<<blocks, 128, 0, st>>>(m, x); break;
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
    const int blocks = (n_out + 3) / 4;
    const cudaStream_t st = (cudaStream_t) stream;
    bf16x_dequant_kernel<<<(unsigned) blocks, 128, 0, st>>>(w, out, n_in, n_out);
    check("bf16x_to_bf16");
}

void bf16x_to_q8_0(const Bf16xWeight& w, uint8_t* out, int n_in, int n_out, void* stream) {
    if (n_in <= 0 || (n_in & 127) != 0 || n_out <= 0 || w.blocks == nullptr || w.row_blocks != n_in / kBlock ||
        w.lossless) {
        halo::log::error("halo mistral5", "bf16x_to_q8_0: bad shape %d x %d or lossless weights", n_out, n_in);
        std::abort();
    }
    const unsigned blocks = (unsigned) ((n_out + 3) / 4);
    bf16x_to_q8_0_kernel<<<blocks, 128, 0, (cudaStream_t) stream>>>(w, out, n_out);
    check("bf16x_to_q8_0");
}

}  // namespace halo::models::mistral5::kernels
