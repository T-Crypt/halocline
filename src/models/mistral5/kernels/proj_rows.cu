// src/models/mistral5/kernels/proj_rows.cu - BF16 trunk projection over a large prefill block, bitwise per column.
//
// One thread owns the same column pairs as the decode matvec. Its outer product reuses eight
// activations and eight weights across a tile, then reduces each output in the decode order.
#include "halo/models/mistral5/kernels.hpp"

#include "halo/kernels/bf16_proj.hpp"
#include "halo/kernels/bf16_bits.hpp"
#include "halo/log.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <type_traits>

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
    int col = (int) blockIdx.x * 4, stride = 0;
    const uint32_t* weights[4] = {};
    float* output = nullptr;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        if (col < widths[i]) {
            stride = widths[i];
            for (int o = 0; o < 4; ++o)
                weights[o] = reinterpret_cast<const uint32_t*>(matrices.weights[i]) + (size_t) (col + o) * 1536;
            output = matrices.outputs[i] + col;
            break;
        }
        col -= widths[i];
    }
    float acc[4][Rows]{};
#pragma unroll
    for (int p = tid; p < 1536; p += 256) {
        float2 xv[Rows];
#pragma unroll
        for (int r = 0; r < Rows; ++r)
            xv[r] = reinterpret_cast<const float2*>(x)[r * 1536 + p];
#pragma unroll
        for (int o = 0; o < 4; ++o) {
            const uint32_t w = __ldcs(weights[o] + p);
            const float lo = f32_from_bf16((uint16_t) w);
            const float hi = f32_from_bf16((uint16_t) (w >> 16));
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                acc[o][r] = __fmaf_rn(lo, xv[r].x, acc[o][r]);
                acc[o][r] = __fmaf_rn(hi, xv[r].y, acc[o][r]);
            }
        }
    }
    __shared__ float partial[4][Rows][8];
#pragma unroll
    for (int o = 0; o < 4; ++o) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float value = mmvf_warp_sum(acc[o][r]);
            if (lane == 0) partial[o][r][warp] = value;
        }
    }
    __syncthreads();
    for (int idx = warp; idx < 4 * Rows; idx += 8) {
        const int o = idx / Rows, r = idx - o * Rows;
        const float sum = mmvf_warp_sum(lane < 8 ? partial[o][r][lane] : 0.f);
        if (lane == 0) output[r * stride + o] = sum;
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
            const uint32_t v = Full || o0 + o < n_out
                                   ? __ldcs(reinterpret_cast<const uint32_t*>(w) + (size_t) (o0 + o) * pairs + p)
                                   : 0;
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
        const uint16_t h = ::halo::kernels::native_bf16_from_f32(v);
        hi[i] = h;
        mid[i] = ::halo::kernels::native_bf16_from_f32(v - f32_from_bf16(h));
    }
}

__global__ void f32_to_bf16_split_vec_kernel(const float* __restrict__ x, uint16_t* __restrict__ hi,
                                             uint16_t* __restrict__ mid, int64_t n4) {
    const int64_t step = (int64_t) gridDim.x * blockDim.x;
    for (int64_t q = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += step) {
        const float4 v = reinterpret_cast<const float4*>(x)[q];
        const uint16_t h0 = ::halo::kernels::native_bf16_from_f32(v.x);
        const uint16_t h1 = ::halo::kernels::native_bf16_from_f32(v.y);
        const uint16_t h2 = ::halo::kernels::native_bf16_from_f32(v.z);
        const uint16_t h3 = ::halo::kernels::native_bf16_from_f32(v.w);
        reinterpret_cast<uint2*>(hi)[q] = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16),
                                                     (uint32_t) h2 | ((uint32_t) h3 << 16));
        const uint16_t m0 = ::halo::kernels::native_bf16_from_f32(v.x - f32_from_bf16(h0));
        const uint16_t m1 = ::halo::kernels::native_bf16_from_f32(v.y - f32_from_bf16(h1));
        const uint16_t m2 = ::halo::kernels::native_bf16_from_f32(v.z - f32_from_bf16(h2));
        const uint16_t m3 = ::halo::kernels::native_bf16_from_f32(v.w - f32_from_bf16(h3));
        reinterpret_cast<uint2*>(mid)[q] = make_uint2((uint32_t) m0 | ((uint32_t) m1 << 16),
                                                      (uint32_t) m2 | ((uint32_t) m3 << 16));
    }
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ out, int64_t n) {
    const int64_t step = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step)
        out[i] = ::halo::kernels::native_bf16_from_f32(x[i]);
}

__global__ void f32_to_bf16_vec_kernel(const float* __restrict__ x, uint16_t* __restrict__ out, int64_t n4) {
    const int64_t step = (int64_t) gridDim.x * blockDim.x;
    for (int64_t q = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += step) {
        const float4 v = reinterpret_cast<const float4*>(x)[q];
        const uint16_t b0 = ::halo::kernels::native_bf16_from_f32(v.x);
        const uint16_t b1 = ::halo::kernels::native_bf16_from_f32(v.y);
        const uint16_t b2 = ::halo::kernels::native_bf16_from_f32(v.z);
        const uint16_t b3 = ::halo::kernels::native_bf16_from_f32(v.w);
        reinterpret_cast<uint2*>(out)[q] = make_uint2((uint32_t) b0 | ((uint32_t) b1 << 16),
                                                      (uint32_t) b2 | ((uint32_t) b3 << 16));
    }
}

__global__ void f32_to_bf16_residual_kernel(const float* __restrict__ x, const uint16_t* __restrict__ hi,
                                            uint16_t* __restrict__ mid_lo, int64_t n) {
    const int64_t step = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) {
        const uint16_t m = mid_lo[i];
        mid_lo[i] = ::halo::kernels::native_bf16_from_f32(x[i] - f32_from_bf16(hi[i]) - f32_from_bf16(m));
    }
}

__global__ void f32_to_bf16_residual_vec_kernel(const float* __restrict__ x, const uint16_t* __restrict__ hi,
                                                uint16_t* __restrict__ mid_lo, int64_t n4) {
    const int64_t step = (int64_t) gridDim.x * blockDim.x;
    for (int64_t q = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += step) {
        const float4 v = reinterpret_cast<const float4*>(x)[q];
        const uint2 h = reinterpret_cast<const uint2*>(hi)[q];
        const uint2 m = reinterpret_cast<const uint2*>(mid_lo)[q];
        const uint16_t b0 = ::halo::kernels::native_bf16_from_f32(
            v.x - f32_from_bf16((uint16_t) h.x) - f32_from_bf16((uint16_t) m.x));
        const uint16_t b1 = ::halo::kernels::native_bf16_from_f32(
            v.y - f32_from_bf16((uint16_t) (h.x >> 16)) - f32_from_bf16((uint16_t) (m.x >> 16)));
        const uint16_t b2 = ::halo::kernels::native_bf16_from_f32(
            v.z - f32_from_bf16((uint16_t) h.y) - f32_from_bf16((uint16_t) m.y));
        const uint16_t b3 = ::halo::kernels::native_bf16_from_f32(
            v.w - f32_from_bf16((uint16_t) (h.y >> 16)) - f32_from_bf16((uint16_t) (m.y >> 16)));
        reinterpret_cast<uint2*>(mid_lo)[q] = make_uint2((uint32_t) b0 | ((uint32_t) b1 << 16),
                                                         (uint32_t) b2 | ((uint32_t) b3 << 16));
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
    constexpr int blocks = outputs / 4;
    switch (rows) {
        case 1: gdp_project_kernel<1><<<blocks, 256, 0, st>>>(matrices, x); break;
        case 2: gdp_project_kernel<2><<<blocks, 256, 0, st>>>(matrices, x); break;
        case 3: gdp_project_kernel<3><<<blocks, 256, 0, st>>>(matrices, x); break;
        case 4: gdp_project_kernel<4><<<blocks, 256, 0, st>>>(matrices, x); break;
        case 5: gdp_project_kernel<5><<<blocks, 256, 0, st>>>(matrices, x); break;
        case 6: gdp_project_kernel<6><<<blocks, 256, 0, st>>>(matrices, x); break;
        case 7: gdp_project_kernel<7><<<blocks, 256, 0, st>>>(matrices, x); break;
        case 8: gdp_project_kernel<8><<<blocks, 256, 0, st>>>(matrices, x); break;
        default:
            halo::log::error("halo mistral5", "gdp_project_window: bad rows T=%d", rows);
            std::abort();
    }
}

void f32_to_bf16(const float* x, uint16_t* out, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t blocks64 = (n + 255) / 256;
    const unsigned blocks = (unsigned) (blocks64 > 65535 ? 65535 : blocks64);
    if ((n & 3) == 0 && (((uintptr_t) x | (uintptr_t) out) & 15u) == 0) {
        const int64_t vb = (n / 4 + 255) / 256;
        f32_to_bf16_vec_kernel<<<(unsigned) (vb > 65535 ? 65535 : vb), 256, 0, (cudaStream_t) stream>>>(x, out,
                                                                                                        n / 4);
    } else {
        f32_to_bf16_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(x, out, n);
    }
}

void f32_to_bf16_split(const float* x, uint16_t* hi, uint16_t* mid, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t blocks64 = (n + 255) / 256;
    const unsigned blocks = (unsigned) (blocks64 > 65535 ? 65535 : blocks64);
    if ((n & 3) == 0 && (((uintptr_t) x | (uintptr_t) hi | (uintptr_t) mid) & 15u) == 0) {
        const int64_t vb = (n / 4 + 255) / 256;
        f32_to_bf16_split_vec_kernel<<<(unsigned) (vb > 65535 ? 65535 : vb), 256, 0, (cudaStream_t) stream>>>(
            x, hi, mid, n / 4);
    } else {
        f32_to_bf16_split_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(x, hi, mid, n);
    }
}

void f32_to_bf16_residual(const float* x, const uint16_t* hi, uint16_t* mid_lo, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t blocks64 = (n + 255) / 256;
    const unsigned blocks = (unsigned) (blocks64 > 65535 ? 65535 : blocks64);
    if ((n & 3) == 0 && (((uintptr_t) x | (uintptr_t) hi | (uintptr_t) mid_lo) & 15u) == 0) {
        const int64_t vb = (n / 4 + 255) / 256;
        f32_to_bf16_residual_vec_kernel<<<(unsigned) (vb > 65535 ? 65535 : vb), 256, 0,
                                          (cudaStream_t) stream>>>(x, hi, mid_lo, n / 4);
    } else {
        f32_to_bf16_residual_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(x, hi, mid_lo, n);
    }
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

template <int NT, int WARPS, bool Relu2 = false, int OR = 1>
__global__ void __launch_bounds__(WARPS * 32)
bf16_warp_mmvf_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ y, int n_in,
                      int n_out, int n_tok) {
    const int lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
    const int row = ((int) blockIdx.x * WARPS + warp) * OR;
    if (row >= n_out) return;
    const uint32_t* w32[OR];
#pragma unroll
    for (int o = 0; o < OR; ++o)
        w32[o] = reinterpret_cast<const uint32_t*>(w + (size_t) (row + o) * n_in);
    const int pairs = n_in / 2;
    float acc[OR][NT];
#pragma unroll
    for (int o = 0; o < OR; ++o)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[o][k] = 0.f;
    for (int base = 0; base < pairs; base += 128) {
        const int p = base + lane * 4;
        if (p + 3 < pairs) {
            uint32_t ww[OR][4];
#pragma unroll
            for (int o = 0; o < OR; ++o) {
                const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(w32[o] + p));
                ww[o][0] = wv.x; ww[o][1] = wv.y; ww[o][2] = wv.z; ww[o][3] = wv.w;
            }
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                const float4 xa = *reinterpret_cast<const float4*>(x + (size_t) k * n_in + p * 2);
                const float4 xb = *reinterpret_cast<const float4*>(x + (size_t) k * n_in + p * 2 + 4);
                const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                for (int o = 0; o < OR; ++o) {
                    float a = acc[o][k];
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        a = __fmaf_rn(::halo::kernels::f32_from_bf16((uint16_t) ww[o][q]), xv[q * 2], a);
                        a = __fmaf_rn(::halo::kernels::f32_from_bf16((uint16_t) (ww[o][q] >> 16)), xv[q * 2 + 1], a);
                    }
                    acc[o][k] = a;
                }
            }
        } else {
            for (int q = 0; q < 4 && p + q < pairs; ++q) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float2 v = *reinterpret_cast<const float2*>(x + (size_t) k * n_in + (p + q) * 2);
#pragma unroll
                    for (int o = 0; o < OR; ++o) {
                        const uint32_t ww = __ldcs(w32[o] + p + q);
                        acc[o][k] = __fmaf_rn(::halo::kernels::f32_from_bf16((uint16_t) ww), v.x, acc[o][k]);
                        acc[o][k] = __fmaf_rn(::halo::kernels::f32_from_bf16((uint16_t) (ww >> 16)), v.y, acc[o][k]);
                    }
                }
            }
        }
    }
    if constexpr (Relu2) {
        float mine = 0.f;
#pragma unroll
        for (int o = 0; o < OR; ++o)
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                float v = acc[o][k];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
                if (lane == k * OR + o) mine = v;
            }
        if (lane < OR * NT) {
            const int o = lane % OR, k = lane / OR;
            const float cl = 16.f * __tanhf(mine / 16.f);
            const float cb = ::halo::kernels::f32_from_bf16(::halo::kernels::native_bf16_from_f32(cl));
            const float r = cb > 0.f ? cb : 0.f;
            y[(size_t) k * n_out + row + o] =
                ::halo::kernels::f32_from_bf16(::halo::kernels::native_bf16_from_f32(r * r));
        }
    } else {
#pragma unroll
        for (int o = 0; o < OR; ++o)
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                float v = acc[o][k];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                if (lane == 0) y[(size_t) k * n_out + row + o] = v;
            }
    }
}

// Long-input small-row projection with OR = 4: the block stages each 128-pair activation slice once for its four warps.
// On the large-input dense projections at T >= 6 the double-buffered shared slice removes repeated L1/L2 activation traffic.
template <int NT>
__global__ void __launch_bounds__(128)
bf16_warp_mmvf_shared_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ y,
                             int n_in, int n_out) {
    constexpr int kWarps = 4, kOR = 4, kThreads = kWarps * 32;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row = ((int) blockIdx.x * kWarps + warp) * kOR;
    const uint32_t* w32[kOR];
#pragma unroll
    for (int o = 0; o < kOR; ++o) w32[o] = reinterpret_cast<const uint32_t*>(w + (size_t) (row + o) * n_in);
    __shared__ __align__(16) float sx[2][NT][256];
    float acc[kOR][NT];
#pragma unroll
    for (int o = 0; o < kOR; ++o)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[o][k] = 0.f;
    const int pairs = n_in / 2;
    const int chunks = pairs / 128;
    constexpr int kVec = NT * 64;
    constexpr int kLoads = (kVec + kThreads - 1) / kThreads;
    float4 pre[kLoads];
    auto load_regs = [&](int c) {
        const int off = c * 256;
#pragma unroll
        for (int j = 0; j < kLoads; ++j) {
            const int idx = tid + j * kThreads;
            if (idx < kVec) {
                const int k = idx >> 6, v = idx & 63;
                pre[j] = *reinterpret_cast<const float4*>(x + (size_t) k * n_in + off + v * 4);
            }
        }
    };
    auto store_regs = [&](int buf) {
#pragma unroll
        for (int j = 0; j < kLoads; ++j) {
            const int idx = tid + j * kThreads;
            if (idx < kVec) {
                const int k = idx >> 6, v = idx & 63;
                *reinterpret_cast<float4*>(&sx[buf][k][v * 4]) = pre[j];
            }
        }
    };
    load_regs(0);
    store_regs(0);
    __syncthreads();
    for (int c = 0; c < chunks; ++c) {
        const int cur = c & 1;
        if (c + 1 < chunks) load_regs(c + 1);
        const int p = c * 128 + lane * 4;
        uint32_t ww[kOR][4];
#pragma unroll
        for (int o = 0; o < kOR; ++o) {
            const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(w32[o] + p));
            ww[o][0] = wv.x; ww[o][1] = wv.y; ww[o][2] = wv.z; ww[o][3] = wv.w;
        }
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            const float4 xa = *reinterpret_cast<const float4*>(&sx[cur][k][lane * 8]);
            const float4 xb = *reinterpret_cast<const float4*>(&sx[cur][k][lane * 8 + 4]);
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
            for (int o = 0; o < kOR; ++o) {
                float a = acc[o][k];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    a = __fmaf_rn(::halo::kernels::f32_from_bf16((uint16_t) ww[o][q]), xv[q * 2], a);
                    a = __fmaf_rn(::halo::kernels::f32_from_bf16((uint16_t) (ww[o][q] >> 16)), xv[q * 2 + 1], a);
                }
                acc[o][k] = a;
            }
        }
        if (c + 1 < chunks) {
            store_regs(cur ^ 1);
            __syncthreads();
        }
    }
#pragma unroll
    for (int o = 0; o < kOR; ++o)
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            float v = acc[o][k];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) y[(size_t) k * n_out + row + o] = v;
        }
}

template <int NT, int OR>
__global__ void __launch_bounds__(128)
bf16_map_mmvf_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w, const int32_t* __restrict__ map,
                     float* __restrict__ y, int n_in, int n_out) {
    const int lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
    const int row = ((int) blockIdx.x * 4 + warp) * OR;
    if (row + OR > n_out) return;
    int src[OR];
    bool active[OR];
#pragma unroll
    for (int o = 0; o < OR; ++o) {
        const int s = map[row + o];
        active[o] = s >= 0;
        src[o] = active[o] ? s : 0;
    }
    const uint32_t* w32[OR];
#pragma unroll
    for (int o = 0; o < OR; ++o)
        w32[o] = reinterpret_cast<const uint32_t*>(w + (size_t) src[o] * (size_t) n_in);
    const int pairs = n_in / 2;
    float acc[OR][NT];
#pragma unroll
    for (int o = 0; o < OR; ++o)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[o][k] = 0.f;
    for (int base = 0; base < pairs; base += 128) {
        const int p = base + lane * 4;
        if (p < pairs) {
            float xv[NT][8];
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                const float4 xa = *reinterpret_cast<const float4*>(x + (size_t) k * n_in + p * 2);
                const float4 xb = *reinterpret_cast<const float4*>(x + (size_t) k * n_in + p * 2 + 4);
                xv[k][0] = xa.x; xv[k][1] = xa.y; xv[k][2] = xa.z; xv[k][3] = xa.w;
                xv[k][4] = xb.x; xv[k][5] = xb.y; xv[k][6] = xb.z; xv[k][7] = xb.w;
            }
#pragma unroll
            for (int o = 0; o < OR; ++o) {
                if (!active[o]) continue;
                const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(w32[o] + p));
                const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    float a = acc[o][k];
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        a = __fmaf_rn(::halo::kernels::f32_from_bf16((uint16_t) ww[q]), xv[k][q * 2], a);
                        a = __fmaf_rn(::halo::kernels::f32_from_bf16((uint16_t) (ww[q] >> 16)), xv[k][q * 2 + 1], a);
                    }
                    acc[o][k] = a;
                }
            }
        }
    }
#pragma unroll
    for (int o = 0; o < OR; ++o) {
        if (!active[o]) continue;
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            float v = acc[o][k];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) y[(size_t) k * n_out + row + o] = v;
        }
    }
}

__global__ void relu2_inplace_kernel(float* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float cl = 16.f * __tanhf(y[i] / 16.f);
    const float cb = ::halo::kernels::f32_from_bf16(::halo::kernels::native_bf16_from_f32(cl));
    const float r = cb > 0.f ? cb : 0.f;
    y[i] = ::halo::kernels::f32_from_bf16(::halo::kernels::native_bf16_from_f32(r * r));
}

namespace {
struct BF16BatchArgs {
    const uint16_t* w[kBF16BatchMax];
    float* y[kBF16BatchMax];
    int n_out[kBF16BatchMax];
    int row0[kBF16BatchMax + 1];
    int n;
    int total_rows;
};

template <int NC>
__global__ void __launch_bounds__(256) bf16_batch_mmvf_kernel(BF16BatchArgs a, int n_in, const float* __restrict__ x) {
    const int global_row = (int) blockIdx.x;
    if (global_row >= a.total_rows) return;
    int m = 0;
    while (m + 1 < a.n && global_row >= a.row0[m + 1]) ++m;
    const int row = global_row - a.row0[m];
    const int t = (int) threadIdx.x;
    const uint16_t* wrow = a.w[m] + (size_t) row * (size_t) n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(wrow);
    __shared__ float partials[NC][8];
    const int warp = t >> 5, lane = t & 31;
    float acc[NC] = {};
#pragma unroll (NC <= 4 ? 6 : 1)
    for (int pair = t; pair < n_in / 2; pair += 256) {
        const uint32_t weight = __ldcs(weights2 + pair);
        const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
        for (int k = 0; k < NC; ++k) {
            const float2 input = reinterpret_cast<const float2*>(x + (size_t) k * n_in)[pair];
            acc[k] = __fmaf_rn(w0, input.x, acc[k]);
            acc[k] = __fmaf_rn(w1, input.y, acc[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < NC; ++k) acc[k] = mmvf_warp_sum(acc[k]);
    if (lane == 0) {
#pragma unroll
        for (int k = 0; k < NC; ++k) partials[k][warp] = acc[k];
    }
    __syncthreads();
    // One warp per token keeps the zero-padded reduction tree without a shared-memory clear.
    if (warp < NC) {
        const float result = mmvf_warp_sum(lane < 8 ? partials[warp][lane] : 0.f);
        if (lane == 0) a.y[m][(size_t) warp * a.n_out[m] + row] = result;
    }
}
}  // namespace

bool bf16_proj_batch(const float* x, int n_in, int n_tok, const BF16BatchDesc* matrices, int n_matrices, void* stream) {
    if (x == nullptr || matrices == nullptr || n_in < 1024 || (n_in & 511) != 0 || n_tok < 1 || n_tok > 8 ||
        n_matrices < 1 || n_matrices > kBF16BatchMax || (((uintptr_t) x) & 7u) != 0)
        return false;
    BF16BatchArgs a{};
    int total = 0;
    for (int i = 0; i < n_matrices; ++i) {
        const BF16BatchDesc& d = matrices[i];
        if (d.w == nullptr || d.y == nullptr || d.n_out <= 0 || (((uintptr_t) d.w) & 3u) != 0 || d.n_out > 0x3fffffff - total)
            return false;
        a.w[i] = d.w;
        a.y[i] = d.y;
        a.n_out[i] = d.n_out;
        a.row0[i] = total;
        total += d.n_out;
    }
    a.n = n_matrices;
    a.total_rows = total;
    a.row0[n_matrices] = total;
    const dim3 grid((unsigned) total);
    const cudaStream_t st = (cudaStream_t) stream;
    switch (n_tok) {
#define BF16_BATCH_CASE(N) case N: bf16_batch_mmvf_kernel<N><<<grid, 256, 0, st>>>(a, n_in, x); break;
        BF16_BATCH_CASE(1)
        BF16_BATCH_CASE(2)
        BF16_BATCH_CASE(3)
        BF16_BATCH_CASE(4)
        BF16_BATCH_CASE(5)
        BF16_BATCH_CASE(6)
        BF16_BATCH_CASE(7)
        BF16_BATCH_CASE(8)
#undef BF16_BATCH_CASE
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        halo::log::error("halo mistral5", "bf16_proj_batch: %s", cudaGetErrorString(e));
        std::abort();
    }
    return true;
}

template <bool Relu2>
void launch_bf16_small_rows(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok,
                           cudaStream_t st) {
    constexpr int kWarps = 4;
    const bool or2 = n_tok >= 2 && (n_out & 1) == 0;
    const bool or4 = n_tok >= 4 && (n_out & 3) == 0;
    const int rows_per_block = kWarps * (or4 ? 4 : or2 ? 2 : 1);
    const dim3 grid((unsigned) ((n_out + rows_per_block - 1) / rows_per_block));
    const dim3 block(kWarps * 32);
    if constexpr (!Relu2) {
        if (n_tok >= 6 && n_in >= 8192 && (n_in & 255) == 0 && (n_out & 15) == 0) {
            switch (n_tok) {
                case 6: bf16_warp_mmvf_shared_kernel<6><<<grid, block, 0, st>>>(x, w, y, n_in, n_out); return;
                case 7: bf16_warp_mmvf_shared_kernel<7><<<grid, block, 0, st>>>(x, w, y, n_in, n_out); return;
                case 8: bf16_warp_mmvf_shared_kernel<8><<<grid, block, 0, st>>>(x, w, y, n_in, n_out); return;
                default: break;
            }
        }
    }
    switch (n_tok) {
#define BF16_SMALL_ROW_CASE1(N)                                                                                       \
    case N:                                                                                                           \
        bf16_warp_mmvf_kernel<N, kWarps, Relu2><<<grid, block, 0, st>>>(x, w, y, n_in, n_out, n_tok);                 \
        break;
#define BF16_SMALL_ROW_CASE(N)                                                                                        \
    case N:                                                                                                           \
        if constexpr (N >= 2) {                                                                                       \
            if (or4) {                                                                                                \
                bf16_warp_mmvf_kernel<N, kWarps, Relu2, 4><<<grid, block, 0, st>>>(x, w, y, n_in, n_out, n_tok);      \
                break;                                                                                                \
            }                                                                                                         \
            if (or2) {                                                                                                \
                bf16_warp_mmvf_kernel<N, kWarps, Relu2, 2><<<grid, block, 0, st>>>(x, w, y, n_in, n_out, n_tok);      \
                break;                                                                                                \
            }                                                                                                         \
        }                                                                                                             \
        bf16_warp_mmvf_kernel<N, kWarps, Relu2><<<grid, block, 0, st>>>(x, w, y, n_in, n_out, n_tok);                 \
        break;
        BF16_SMALL_ROW_CASE1(1)
        BF16_SMALL_ROW_CASE(2)
        BF16_SMALL_ROW_CASE(3)
        BF16_SMALL_ROW_CASE(4)
        BF16_SMALL_ROW_CASE(5)
        BF16_SMALL_ROW_CASE(6)
        BF16_SMALL_ROW_CASE(7)
        BF16_SMALL_ROW_CASE(8)
#undef BF16_SMALL_ROW_CASE
#undef BF16_SMALL_ROW_CASE1
        default: break;
    }
}

void bf16_proj_small_rows(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok, void* stream) {
    if (n_in <= 0 || (n_in & 7) != 0 || n_out < 1024 || n_tok < 1 || n_tok > 8 ||
        (reinterpret_cast<uintptr_t>(x) & 15u) != 0 || (reinterpret_cast<uintptr_t>(w) & 15u) != 0) {
        ::halo::kernels::bf16_proj(w, x, y, n_in, n_out, n_tok, stream);
        return;
    }
    launch_bf16_small_rows<false>(w, x, y, n_in, n_out, n_tok, (cudaStream_t) stream);
}

void bf16_proj_map_rows(const uint16_t* w, const int32_t* map, const float* x, float* y, int n_in, int n_out,
                        int n_tok, void* stream) {
    if (n_in <= 0 || (n_in & 7) != 0 || n_out <= 0 || n_tok < 1 || n_tok > 8 || map == nullptr) {
        halo::log::error("halo mistral5", "bf16_proj_map_rows: bad shape %d x %d x %d", n_tok, n_in, n_out);
        std::abort();
    }
    const auto launch = [&](auto or_constant) {
        constexpr int OR = decltype(or_constant)::value;
        const dim3 grid((unsigned) ((n_out + 4 * OR - 1) / (4 * OR)));
        const dim3 block(128);
#define HALO_M5_MAP_CASE(N)                                                                                    \
    case N:                                                                                                    \
        bf16_map_mmvf_kernel<N, OR><<<grid, block, 0, (cudaStream_t) stream>>>(x, w, map, y, n_in, n_out);      \
        return;
        switch (n_tok) {
            HALO_M5_MAP_CASE(1)
            HALO_M5_MAP_CASE(2)
            HALO_M5_MAP_CASE(3)
            HALO_M5_MAP_CASE(4)
            HALO_M5_MAP_CASE(5)
            HALO_M5_MAP_CASE(6)
            HALO_M5_MAP_CASE(7)
            HALO_M5_MAP_CASE(8)
            default: break;
        }
#undef HALO_M5_MAP_CASE
    };
    if ((n_out & 3) == 0)
        launch(std::integral_constant<int, 4>{});
    else if ((n_out & 1) == 0)
        launch(std::integral_constant<int, 2>{});
    else
        launch(std::integral_constant<int, 1>{});
}

void bf16_proj_small_rows_relu2(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok,
                                void* stream) {
    if (n_in <= 0 || (n_in & 7) != 0 || n_out < 1024 || n_tok < 1 || n_tok > 8 ||
        (reinterpret_cast<uintptr_t>(x) & 15u) != 0 || (reinterpret_cast<uintptr_t>(w) & 15u) != 0) {
        ::halo::kernels::bf16_proj(w, x, y, n_in, n_out, n_tok, stream);
        const int64_t n = (int64_t) n_out * n_tok;
        relu2_inplace_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(y, n);
        return;
    }
    launch_bf16_small_rows<true>(w, x, y, n_in, n_out, n_tok, (cudaStream_t) stream);
}

}  // namespace halo::models::mistral5::kernels
