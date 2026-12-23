// src/models/mistral5/kernels/mxfp4_group.cu - grouped MXFP4 routed experts for prefill and verify blocks.
//
// One unique expert blob is used by every (row, selection) that chose it: w1 computes that selection's latent
// activation rows, w2 computes its unweighted latent contribution, and one combine kernel adds the top-k
// contributions in the original selection order (fused multiply-add, as the old w2 kernel did).  The arithmetic of
// w1 and w2 is the same per warp as mxfp4.cu's single-row kernels, so a row's result is bit-identical.
#include "halo/models/mistral5/kernels.hpp"

#include "mxfp_scale.cuh"
#include "halo/kernels/narrow_bf16.cuh"
#include "halo/log.hpp"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace halo::models::mistral5::kernels {
namespace {
using ::halo::kernels::bf16_from_f32;
using ::halo::kernels::e2m1x2_f32;
using ::halo::kernels::f32_from_bf16;

constexpr int kW1Bytes = 4096 * 384;
constexpr int kW2Off = kW1Bytes + 4096 * 24;
constexpr int kW2Bytes = 768 * 2048;
constexpr int kW2ScalesOff = kW2Off + kW2Bytes;

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

inline void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        halo::log::error("halo mistral5", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

template <bool Down, int Rows, int OutRows>
__device__ __forceinline__ void expert_tile(const uint8_t* blob, const int32_t* ids, int local, int row0,
                                             const float* input, float* output, const float2* lut) {
    constexpr int width = Down ? 4096 : 768;
    const int lane = (int) threadIdx.x & 31;
    const uint8_t* codes[OutRows];
    const uint8_t* scales[OutRows];
    for (int o = 0; o < OutRows; ++o) {
        const int row = row0 + o;
        codes[o] = blob + (Down ? kW2Off : 0) + row * (width / 2);
        scales[o] = blob + (Down ? kW2ScalesOff : kW1Bytes) + row * (width / 32);
    }
    const float2* x[Rows];
    float acc[OutRows][Rows]{};
#pragma unroll
    for (int i = 0; i < Rows; ++i)
        x[i] = reinterpret_cast<const float2*>(input + (size_t) (Down ? local + i : ids[i]) * width);
#pragma unroll 8
    for (int b = lane; b < width / 2; b += 32) {
        float2 pair[Rows];
#pragma unroll
        for (int i = 0; i < Rows; ++i) pair[i] = x[i][b];
#pragma unroll
        for (int o = 0; o < OutRows; ++o) {
            float lo, hi;
            if constexpr (!Down) {
                const float2 wv = lut[codes[o][b]];
                lo = wv.x;
                hi = wv.y;
            } else {
                e2m1x2_f32(codes[o][b], lo, hi);
            }
            const float sc = group_scale(scales[o][b >> 4]);
            const float slo = sc * lo;
            const float shi = sc * hi;
#pragma unroll
            for (int i = 0; i < Rows; ++i) {
                acc[o][i] = __fmaf_rn(slo, pair[i].x, acc[o][i]);
                acc[o][i] = __fmaf_rn(shi, pair[i].y, acc[o][i]);
            }
        }
    }
#pragma unroll
    for (int o = 0; o < OutRows; ++o) {
        const int row = row0 + o;
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
            const float sum = warp_sum(acc[o][i]);
            if (lane == 0) {
                if constexpr (Down) {
                    output[(size_t) ids[i] * 768 + row] = sum;
                } else {
                    const float cl = 16.f * tanhf(sum / 16.f);
                    const float cb = f32_from_bf16(bf16_from_f32(cl));
                    const float r = cb > 0.f ? cb : 0.f;
                    output[(size_t) (local + i) * 4096 + row] = f32_from_bf16(bf16_from_f32(r * r));
                }
            }
        }
    }
}

template <bool Down, int Rows>
__global__ void group_kernel(const uint64_t* __restrict__ blobs, const int32_t* __restrict__ ids, int count,
                             const float* __restrict__ input, float* __restrict__ output) {
    __shared__ float2 lut[256];
    if constexpr (!Down) {
        float a, b;
        e2m1x2_f32((unsigned) threadIdx.x, a, b);
        lut[threadIdx.x] = make_float2(a, b);
        __syncthreads();
    }
    constexpr int kOutRows = 2;
    const int row = ((int) blockIdx.x * 8 + ((int) threadIdx.x >> 5)) * kOutRows;
    const int first = (int) blockIdx.y * Rows;
    if constexpr (Rows > 1) {
        const int last = min(first + Rows, count);
        if (last - first == 4 && blobs[first] == blobs[first + 1] && blobs[first] == blobs[first + 2] &&
            blobs[first] == blobs[first + 3]) {
            expert_tile<Down, 4, kOutRows>(reinterpret_cast<const uint8_t*>(blobs[first]), ids + first, first, row,
                                           input, output, lut);
            return;
        }
        bool duplicate = false;
        for (int i = first; i + 1 < last; ++i) duplicate = duplicate || blobs[i] == blobs[i + 1];
        if (!duplicate) {
            for (int i = first; i < last; ++i)
                expert_tile<Down, 1, kOutRows>(reinterpret_cast<const uint8_t*>(blobs[i]), ids + i, i, row, input,
                                               output, lut);
            return;
        }
        int i = first;
        while (i < last) {
            const uint64_t blob = blobs[i];
            int run = 1;
            while (run < 4 && i + run < last && blobs[i + run] == blob) ++run;
            const uint8_t* b = reinterpret_cast<const uint8_t*>(blob);
            if (run == 4) {
                expert_tile<Down, 4, kOutRows>(b, ids + i, i, row, input, output, lut);
                i += 4;
            } else if (run == 3) {
                expert_tile<Down, 3, kOutRows>(b, ids + i, i, row, input, output, lut);
                i += 3;
            } else if (run == 2) {
                expert_tile<Down, 2, kOutRows>(b, ids + i, i, row, input, output, lut);
                i += 2;
            } else {
                expert_tile<Down, 1, kOutRows>(b, ids + i, i, row, input, output, lut);
                i += 1;
            }
        }
        return;
    }
    if (first < count)
        expert_tile<Down, 1, kOutRows>(reinterpret_cast<const uint8_t*>(blobs[first]), ids + first, first, row, input,
                                       output, lut);
}

template <bool Down>
void launch_group(const uint64_t* blobs, const int32_t* ids, int count, const float* input, float* output, void* stream) {
    constexpr int blocks = (Down ? 768 : 4096) / 16;
    if (count >= 12)
        group_kernel<Down, 4><<<dim3(blocks, (count + 3) / 4), 256, 0, (cudaStream_t) stream>>>(blobs, ids, count, input, output);
    else
        group_kernel<Down, 1><<<dim3(blocks, count), 256, 0, (cudaStream_t) stream>>>(blobs, ids, count, input, output);
}

constexpr int kLatent = 768;
constexpr int kHidden = 4096;
constexpr int kElements = kLatent * kHidden;

__global__ void unpack_expert_precise(const uint8_t* __restrict__ blob, const float* __restrict__ x,
                                      const int32_t* __restrict__ rows, uint16_t* __restrict__ w,
                                      uint16_t* __restrict__ hi, uint16_t* __restrict__ mid,
                                      uint16_t* __restrict__ lo) {
    constexpr int groups_per_matrix = kElements / 32;
    constexpr int weight_groups = 2 * groups_per_matrix;
    const int i = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (i < weight_groups) {
        const bool down = i >= groups_per_matrix;
        const int group = i % groups_per_matrix;
        const uint4 codes = reinterpret_cast<const uint4*>(blob + (down ? kW2Off : 0))[group];
        const unsigned exp = blob[(down ? kW2ScalesOff : kW1Bytes) + group];
        const unsigned scale = exp ? exp << 7 : 0x40u;
        const uint32_t s2 = scale | (scale << 16);
        unsigned p0[4], p1[4], p2[4], p3[4];
        ::halo::kernels::e2m1x8_bf16x2_scaled(codes.x, s2, p0);
        ::halo::kernels::e2m1x8_bf16x2_scaled(codes.y, s2, p1);
        ::halo::kernels::e2m1x8_bf16x2_scaled(codes.z, s2, p2);
        ::halo::kernels::e2m1x8_bf16x2_scaled(codes.w, s2, p3);
        uint4* dst = reinterpret_cast<uint4*>(w) + (down ? kElements / 8 : 0) + group * 4;
        dst[0] = make_uint4(p0[0], p0[1], p0[2], p0[3]);
        dst[1] = make_uint4(p1[0], p1[1], p1[2], p1[3]);
        dst[2] = make_uint4(p2[0], p2[1], p2[2], p2[3]);
        dst[3] = make_uint4(p3[0], p3[1], p3[2], p3[3]);
    } else {
        const int j = i - weight_groups;
        const float v = x[(size_t) rows[j / kLatent] * kLatent + j % kLatent];
        const uint16_t h = bf16_from_f32(v);
        const float r1 = v - f32_from_bf16(h);
        const uint16_t m = bf16_from_f32(r1);
        const float r2 = r1 - f32_from_bf16(m);
        hi[j] = h;
        mid[j] = m;
        lo[j] = bf16_from_f32(r2);
    }
}

__global__ void activation_bf16(const float* __restrict__ h, uint16_t* __restrict__ act) {
    const int i = (int) blockIdx.x * 256 + (int) threadIdx.x;
    const float cl = f32_from_bf16(bf16_from_f32(16.f * tanhf(h[i] / 16.f)));
    const float r = cl > 0.f ? cl : 0.f;
    act[i] = bf16_from_f32(r * r);
}

__global__ void activation_bf16_sum3(const float* __restrict__ h, int elements, uint16_t* __restrict__ act) {
    const int i = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (i >= elements) return;
    const float v = __fadd_rn(__fadd_rn(h[i], h[elements + i]), h[2 * elements + i]);
    const float cl = f32_from_bf16(bf16_from_f32(16.f * tanhf(v / 16.f)));
    const float r = cl > 0.f ? cl : 0.f;
    act[i] = bf16_from_f32(r * r);
}

__global__ void combine_kernel(const int32_t* __restrict__ order, const float* __restrict__ weights, const float* __restrict__ partials, int rows, int topk,
                               int latent, float* __restrict__ out) {
    const size_t total = (size_t) rows * (size_t) latent;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
        const int r = (int) (i / (size_t) latent), c = (int) (i % (size_t) latent);
        float total_acc = 0.f;
        for (int s = 0; s < topk; ++s) {
            const size_t e = (size_t) r * (size_t) topk + (size_t) s;
            const size_t p = order ? (size_t) order[e] : e;
            total_acc = __fmaf_rn(weights[e], partials[p * (size_t) latent + (size_t) c], total_acc);
        }
        out[i] = total_acc;
    }
}

}  // namespace

void mxfp4_expert_w1_group(const uint64_t* blob_ptrs, const int32_t* rows, int start, int count, const float* x_rows,
                           float* h_group, int latent, int hidden, void* stream) {
    if (count <= 0 || latent != 768 || hidden != 4096) return;
    launch_group<false>(blob_ptrs + start, rows + start, count, x_rows, h_group, stream);
    check("mxfp4 w1 group");
}

void mxfp4_expert_w2_group(const uint64_t* blob_ptrs, const int32_t* entries, int start, int count, const float* h_group,
                           float* partials, int latent, int hidden, void* stream) {
    if (count <= 0 || latent != 768 || hidden != 4096) return;
    launch_group<true>(blob_ptrs + start, entries + start, count, h_group, partials, stream);
    check("mxfp4 w2 group");
}

bool mxfp4_prefill_precise(void* handle, const uint8_t* blob, const float* x, const int32_t* rows, int n,
                           uint16_t* scratch, float* hidden, int hidden_rows, float* out, void* stream) {
    // Three BF16 terms of the FP32 input recover its precision; w2's input is already the reference's
    // BF16-rounded activation. Weights unpack to exact BF16 values.
    uint16_t* act_hi = scratch + 2 * kElements;
    uint16_t* act_mid = act_hi + (size_t) n * kLatent;
    uint16_t* act_lo = act_mid + (size_t) n * kLatent;
    const int threads = 2 * kElements / 32 + n * kLatent;
    unpack_expert_precise<<<(threads + 255) / 256, 256, 0, (cudaStream_t) stream>>>(
        blob, x, rows, scratch, act_hi, act_mid, act_lo);
    check("unpack_expert_precise");
    const float alpha = 1.f;
    auto gemm = [&](const uint16_t* w, int k, int m, const uint16_t* act, float beta, float* y, int cols) {
        return cublasGemmEx((cublasHandle_t) handle, CUBLAS_OP_T, CUBLAS_OP_N, m, cols, k, &alpha, w, CUDA_R_16BF, k,
                            act, CUDA_R_16BF, k, &beta, y, CUDA_R_32F, m, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
    };
    if (n * 3 <= hidden_rows) {
        if (!gemm(scratch, kLatent, kHidden, act_hi, 0.f, hidden, 3 * n)) return false;
        const int elements = n * kHidden;
        activation_bf16_sum3<<<(elements + 255) / 256, 256, 0, (cudaStream_t) stream>>>(hidden, elements, act_hi);
        check("activation_bf16_sum3");
        return gemm(scratch + kElements, kHidden, kLatent, act_hi, 0.f, out, n);
    }
    if (!gemm(scratch, kLatent, kHidden, act_hi, 0.f, hidden, n)) return false;
    if (!gemm(scratch, kLatent, kHidden, act_mid, 1.f, hidden, n)) return false;
    if (!gemm(scratch, kLatent, kHidden, act_lo, 1.f, hidden, n)) return false;
    activation_bf16<<<n * kHidden / 256, 256, 0, (cudaStream_t) stream>>>(hidden, act_hi);
    check("activation_bf16");
    return gemm(scratch + kElements, kHidden, kLatent, act_hi, 0.f, out, n);
}

void mxfp4_expert_combine(const int32_t* order, const float* weights, const float* partials, int rows, int topk, int latent, float* out,
                          void* stream) {
    if (rows <= 0 || topk <= 0 || latent <= 0) return;
    const size_t total = (size_t) rows * (size_t) latent;
    const unsigned blocks = (unsigned) std::min<size_t>(65535, (total + 255) / 256);
    combine_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(order, weights, partials, rows, topk, latent, out);
    check("mxfp4 combine");
}

}  // namespace halo::models::mistral5::kernels
