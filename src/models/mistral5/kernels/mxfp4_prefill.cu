// src/models/mistral5/kernels/mxfp4_prefill.cu - grouped MXFP4 routed-expert prefill.
//
// The decode and verify kernels keep the mapped blob in registers and run the scalar E2M1 arithmetic.
// Prefill has many routed rows per expert, so the weight matrix is read as MXFP4, decoded into BF16
// fragments per warp, and multiplied with BF16 activations on the tensor cores.  A task is one expert and
// up to 96 routed rows; one work item is that task against 128 output rows.  The activation rows are
// converted once per K stage into shared memory.  The precise path carries the three-term BF16 split of
// the FP32 input through the same weight fragment and accumulates the three products in FP32.
#include "halo/models/mistral5/kernels.hpp"

#include "halo/kernels/bf16_bits.hpp"
#include "halo/kernels/narrow_bf16.cuh"
#include "halo/log.hpp"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>

namespace halo::models::mistral5::kernels {
namespace {

using ::halo::kernels::e2m1x2_permute;
using ::halo::kernels::f32_from_bf16;
using ::halo::kernels::mul_bf16x2;

__device__ __forceinline__ uint16_t bf16_bits(float v) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

constexpr int kW1Bytes = 4096 * 384;
constexpr int kW2Off = kW1Bytes + 4096 * 24;
constexpr int kW2Bytes = 768 * 2048;
constexpr int kW2ScalesOff = kW2Off + kW2Bytes;
constexpr int kLatent = 768;
constexpr int kHidden = 4096;
constexpr int kPrefillTaskRows = 96;   // routed rows per prefill task
constexpr int kBW = 128;         // output rows per work item
constexpr int kBK = 64;          // K values per prefill stage
constexpr int kStride = 66;      // padded activation row stride (halves) for conflict-free reads
constexpr int kDevStageW1 = 128;  // K values per decode stage (two 64-value halves per barrier)
constexpr int kDevStageW2 = 256;
constexpr int kDevBWW1 = 64;      // output rows per decode work item
constexpr int kDevBWW2 = 64;
constexpr int kThreads = 128;
constexpr int kFTiles = 32 / 8;     // 4 fragments per warp, 4 warps = 128 rows

__global__ void split3_input_kernel(const float* __restrict__ x, uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t row = i / kLatent, col = i - row * kLatent;
    const float v = x[i];
    const uint16_t h = bf16_bits(v);
    const float r1 = v - f32_from_bf16(h);
    const uint16_t m = bf16_bits(r1);
    const uint16_t l = bf16_bits(r1 - f32_from_bf16(m));
    uint16_t* dst = out + row * (3 * kLatent);
    dst[col] = h;
    dst[kLatent + col] = m;
    dst[2 * kLatent + col] = l;
}

inline void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        halo::log::error("halo mistral5", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

__device__ __forceinline__ unsigned decode_byte_bf16x2(unsigned w, int byte_i, unsigned sc2) {
    const unsigned p = e2m1x2_permute(w, byte_i, 0x3f3f3f00u, 0x40404040u, 0xc0800000u, 0xc0804000u);
    return mul_bf16x2(p, sc2);
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <bool W1, int TERMS, int BT>
__global__ __launch_bounds__(kThreads, 1) void grouped_prefill_kernel(
    const uint64_t* __restrict__ task_blob, const int32_t* __restrict__ task_start,
    const int32_t* __restrict__ task_rows, int n_tasks,
    const int32_t* __restrict__ token_rows,
    const void* __restrict__ input, void* __restrict__ output, const uint16_t* __restrict__ split_input) {
    constexpr int K = W1 ? kLatent : kHidden;
    constexpr int M = W1 ? kHidden : kLatent;
    constexpr int kCodeStride = W1 ? 384 : 2048;
    constexpr int kScaleStride = W1 ? 24 : 128;
    constexpr size_t kCodeOff = W1 ? 0 : kW2Off;
    constexpr size_t kScaleOff = W1 ? kW1Bytes : kW2ScalesOff;
    constexpr int kOutBlocks = M / kBW;
    constexpr int kStages = K / kBK;
    constexpr int kMTiles = BT / 16;
    constexpr int kActBytes = TERMS * BT * kStride * 2;
    constexpr int kWCodeBytes = kBW * (kBK / 2);
    extern __shared__ __align__(16) unsigned char smem[];
    uint16_t* act = reinterpret_cast<uint16_t*>(smem);
    uint8_t* wcode = smem + kActBytes;
    uint8_t* wscale = wcode + kWCodeBytes;
    __shared__ int32_t s_rows[BT];

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int warp_row = warp * 32;
    const int total_work = n_tasks * kOutBlocks;

    for (int work = (int) blockIdx.x; work < total_work; work += (int) gridDim.x) {
        const int task = work / kOutBlocks;
        const int outb = work - task * kOutBlocks;
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(task_blob[task]));
        const int start = task_start[task];
        const int nrows = task_rows[task];

        if constexpr (W1) {
            if (tid < BT)
                s_rows[tid] = tid < nrows ? token_rows[start + tid] : 0;
        }
        __syncthreads();

        float acc[kMTiles][kFTiles][4] = {};

#pragma unroll 1
        for (int kt = 0; kt < kStages; ++kt) {
            // Weight stage: 128 output rows x 32 code bytes and two UE8M0 scales per row.
            {
                const int row = outb * kBW + tid;
                const uint8_t* src =
                    blob + kCodeOff + (size_t) row * kCodeStride + (size_t) kt * (kBK / 2);
                const uint4 v0 = *reinterpret_cast<const uint4*>(src);
                const uint4 v1 = *reinterpret_cast<const uint4*>(src + 16);
                const unsigned swz = (unsigned) ((tid & 3) ^ ((tid >> 2) & 1));
                uint2 chunks[4] = {make_uint2(v0.x, v0.y), make_uint2(v0.z, v0.w),
                                   make_uint2(v1.x, v1.y), make_uint2(v1.z, v1.w)};
                uint2* dst = reinterpret_cast<uint2*>(wcode + (size_t) tid * 32);
#pragma unroll
                for (int j = 0; j < 4; ++j) dst[j ^ swz] = chunks[j];
                const uint16_t sc = *reinterpret_cast<const uint16_t*>(
                    blob + kScaleOff + (size_t) row * kScaleStride + (size_t) kt * 2);
                wscale[tid * 2] = (uint8_t) sc;
                wscale[tid * 2 + 1] = (uint8_t) (sc >> 8);
            }
            // Activation stage, converted to BF16 (or its three split terms) in shared memory.
            if constexpr (W1) {
                if (split_input != nullptr) {
                    constexpr int kVecs = kBK / 8;
                    for (int idx = tid; idx < nrows * kVecs; idx += kThreads) {
                        const int j = idx / kVecs, c8 = idx - j * kVecs;
                        const uint16_t* src = split_input + (size_t) s_rows[j] * (3 * kLatent) +
                                              (size_t) kt * kBK + c8 * 8;
                        const uint4 r0 = *reinterpret_cast<const uint4*>(src);
                        if constexpr (TERMS > 1) {
                            const uint4 r1 = *reinterpret_cast<const uint4*>(src + kLatent);
                            const uint4 r2 = *reinterpret_cast<const uint4*>(src + 2 * kLatent);
                            uint32_t* d1 = reinterpret_cast<uint32_t*>(
                                act + ((size_t) BT + j) * kStride + c8 * 8);
                            uint32_t* d2 = reinterpret_cast<uint32_t*>(
                                act + ((size_t) 2 * BT + j) * kStride + c8 * 8);
                            d1[0] = r1.x; d1[1] = r1.y; d1[2] = r1.z; d1[3] = r1.w;
                            d2[0] = r2.x; d2[1] = r2.y; d2[2] = r2.z; d2[3] = r2.w;
                        }
                        uint32_t* d0 = reinterpret_cast<uint32_t*>(
                            act + (size_t) j * kStride + c8 * 8);
                        d0[0] = r0.x; d0[1] = r0.y; d0[2] = r0.z; d0[3] = r0.w;
                    }
                } else {
                    const float* x = reinterpret_cast<const float*>(input);
                    for (int idx = tid; idx < nrows * (kBK / 4); idx += kThreads) {
                        const int j = idx / (kBK / 4);
                        const int c4 = idx - j * (kBK / 4);
                        const float4 v = *reinterpret_cast<const float4*>(
                            x + (size_t) s_rows[j] * kLatent + (size_t) kt * kBK + c4 * 4);
                        const float vals[4] = {v.x, v.y, v.z, v.w};
                        uint16_t out[TERMS][4];
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const float xv = vals[l];
                            const uint16_t hi = bf16_bits(xv);
                            out[0][l] = hi;
                            if constexpr (TERMS > 1) {
                                const float r1 = xv - f32_from_bf16(hi);
                                const uint16_t mid = bf16_bits(r1);
                                const float r2 = r1 - f32_from_bf16(mid);
                                out[1][l] = mid;
                                out[2][l] = bf16_bits(r2);
                            }
                        }
#pragma unroll
                        for (int t = 0; t < TERMS; ++t) {
                            uint16_t* row = act + ((size_t) t * BT + j) * kStride + c4 * 4;
                            const uint32_t p0 = (uint32_t) out[t][0] | ((uint32_t) out[t][1] << 16);
                            const uint32_t p1 = (uint32_t) out[t][2] | ((uint32_t) out[t][3] << 16);
                            *reinterpret_cast<uint32_t*>(row) = p0;
                            *reinterpret_cast<uint32_t*>(row + 2) = p1;
                        }
                    }
                }
            } else {
                const uint16_t* h = reinterpret_cast<const uint16_t*>(input);
                for (int idx = tid; idx < nrows * (kBK / 8); idx += kThreads) {
                    const int j = idx / (kBK / 8);
                    const int c8 = idx - j * (kBK / 8);
                    const uint4 raw = *reinterpret_cast<const uint4*>(
                        h + (size_t) (start + j) * kHidden + (size_t) kt * kBK + c8 * 8);
                    uint32_t* row = reinterpret_cast<uint32_t*>(act + (size_t) j * kStride + c8 * 8);
                    row[0] = raw.x;
                    row[1] = raw.y;
                    row[2] = raw.z;
                    row[3] = raw.w;
                }
            }
            __syncthreads();

#pragma unroll
            for (int step = 0; step < 4; ++step) {
                unsigned b0[kFTiles], b1[kFTiles];
#pragma unroll
                for (int f = 0; f < kFTiles; ++f) {
                    const int row = warp_row + f * 8 + g;
                    const unsigned swz = (unsigned) ((row & 3) ^ ((row >> 2) & 1));
                    const uint2 wd = *reinterpret_cast<const uint2*>(
                        wcode + (size_t) row * 32 + ((unsigned) (c ^ swz) << 3));
                    const unsigned two = step == 0   ? (wd.x & 0xffffu)
                                         : step == 1 ? (wd.x >> 16)
                                         : step == 2 ? (wd.y & 0xffffu)
                                                     : (wd.y >> 16);
                    const unsigned sc16 = *reinterpret_cast<const uint16_t*>(wscale + row * 2);
                    const unsigned sb = (sc16 >> (8 * (c >> 1))) & 0xffu;
                    const unsigned scbf = sb ? (sb << 7) : 0x40u;
                    const unsigned sc2 = scbf | (scbf << 16);
                    b0[f] = decode_byte_bf16x2(two, 0, sc2);
                    b1[f] = decode_byte_bf16x2(two, 1, sc2);
                }
#pragma unroll
                for (int t = 0; t < TERMS; ++t) {
#pragma unroll
                    for (int mt = 0; mt < kMTiles; ++mt) {
                        const int r0 = mt * 16 + g;
                        const int r1 = r0 + 8;
                        const int col = 16 * c + 4 * step;
                        const uint16_t* base = act + ((size_t) t * BT) * kStride;
                        const uint32_t p00 = *reinterpret_cast<const uint32_t*>(base + r0 * kStride + col);
                        const uint32_t p01 = *reinterpret_cast<const uint32_t*>(base + r0 * kStride + col + 2);
                        const uint32_t p10 = *reinterpret_cast<const uint32_t*>(base + r1 * kStride + col);
                        const uint32_t p11 = *reinterpret_cast<const uint32_t*>(base + r1 * kStride + col + 2);
                        const unsigned a[4] = {p00, p10, p01, p11};
#pragma unroll
                        for (int f = 0; f < kFTiles; ++f) mma_bf16(acc[mt][f], a, b0[f], b1[f]);
                    }
                }
            }
            __syncthreads();
        }

        // Epilogue: thread (g, c) holds token rows mt*16 + g and +8, and weight rows
        // outb*128 + warp*32 + f*8 + 2*c and +1.
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int j = mt * 16 + g + 8 * h;
                if (j >= nrows) continue;
#pragma unroll
                for (int f = 0; f < kFTiles; ++f) {
                    const int row = outb * kBW + warp_row + f * 8 + 2 * c;
                    const float v0 = acc[mt][f][2 * h];
                    const float v1 = acc[mt][f][2 * h + 1];
                    if constexpr (W1) {
                        const auto act_value = [](float v) -> uint16_t {
                            const float cl = f32_from_bf16(bf16_bits(16.f * tanhf(v / 16.f)));
                            const float r = cl > 0.f ? cl : 0.f;
                            return bf16_bits(r * r);
                        };
                        uint16_t* dst = reinterpret_cast<uint16_t*>(
                            static_cast<uint16_t*>(output) + (size_t) (start + j) * kHidden + row);
                        const uint32_t packed = (uint32_t) act_value(v0) | ((uint32_t) act_value(v1) << 16);
                        *reinterpret_cast<uint32_t*>(dst) = packed;
                    } else {
                        float* dst = static_cast<float*>(output) + (size_t) (start + j) * kLatent + row;
                        *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
                    }
                }
            }
        }
    }
}

// Decode-side transpose: weight rows are M=16 and tokens are N=8, so an eight-token tile fills the
// mma m16n8 tile without padding the M side to sixteen token rows.  Longer tasks take another tile.
template <bool W1, int TERMS>
__global__ __launch_bounds__(kThreads, 4) void grouped_verify_n8_kernel(
    const uint64_t* __restrict__ task_blob, const int32_t* __restrict__ task_start,
    const int32_t* __restrict__ task_rows, const int32_t* __restrict__ count_dev, int n_tasks,
    const int32_t* __restrict__ token_rows, const void* __restrict__ input, void* __restrict__ output,
    const uint16_t* __restrict__ split_input) {
    constexpr int BT = 8;
    constexpr int K = W1 ? kLatent : kHidden;
    constexpr int M = W1 ? kHidden : kLatent;
    constexpr int kCodeStride = W1 ? 384 : 2048;
    constexpr int kScaleStride = W1 ? 24 : 128;
    constexpr size_t kCodeOff = W1 ? 0 : kW2Off;
    constexpr size_t kScaleOff = W1 ? kW1Bytes : kW2ScalesOff;
    constexpr int kStage = W1 ? kDevStageW1 : kDevStageW2;
    constexpr int kDevBW = W1 ? kDevBWW1 : kDevBWW2;
    constexpr int kDevMTiles = kDevBW / (4 * 16);
    constexpr int kWarpRows = kDevMTiles * 16;
    constexpr int kOutBlocks = M / kDevBW;
    constexpr int kStageStride = kStage + 2;
    constexpr int kHalves = kStage / 64;
    constexpr int kScaleBytes = kStage / 32;
    constexpr int kStageThreads = kThreads / kDevBW;
    constexpr int kStages = K / kStage;
    constexpr int kActBytes = TERMS * BT * kStageStride * 2;
    constexpr int kWCodeBytes = kDevBW * (kStage / 2);
    extern __shared__ __align__(16) unsigned char smem[];
    uint16_t* act = reinterpret_cast<uint16_t*>(smem);
    uint8_t* wcode = smem + kActBytes;
    uint8_t* wscale = wcode + kWCodeBytes;
    __shared__ int32_t s_rows[BT];
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, c = lane & 3, warp_row = warp * kWarpRows;
    const int active_tasks = min(n_tasks, *count_dev);
    const int total_work = active_tasks * kOutBlocks;
    for (int work = (int) blockIdx.x; work < total_work; work += (int) gridDim.x) {
        const int task = work / kOutBlocks, outb = work - task * kOutBlocks;
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(task_blob[task]));
        const int start = task_start[task], nrows = task_rows[task];
#pragma unroll 1
        for (int tb = 0; tb < nrows; tb += BT) {
            const int tile_rows = min(BT, nrows - tb);
            if constexpr (W1)
                if (tid < BT) s_rows[tid] = tid < tile_rows ? token_rows[start + tb + tid] : 0;
            __syncthreads();
            float acc[2][4] = {};
#pragma unroll 1
            for (int kt = 0; kt < kStages; ++kt) {
                {
                    const int sub = tid & (kStageThreads - 1);
                    const int row_rel = tid / kStageThreads;
                    const int row = outb * kDevBW + row_rel;
                    const uint8_t* src =
                        blob + kCodeOff + (size_t) row * kCodeStride + (size_t) kt * (kStage / 2);
                    const unsigned swz = (unsigned) ((row & 3) ^ ((row >> 2) & 1));
                    constexpr int kHalvesPerThread = kHalves / kStageThreads;
#pragma unroll
                    for (int h = 0; h < kHalvesPerThread; ++h) {
                        const int half = sub * kHalvesPerThread + h;
                        const uint8_t* hs = src + half * 32;
                        const uint4 v0 = *reinterpret_cast<const uint4*>(hs);
                        const uint4 v1 = *reinterpret_cast<const uint4*>(hs + 16);
                        uint2 chunks[4] = {make_uint2(v0.x, v0.y), make_uint2(v0.z, v0.w),
                                           make_uint2(v1.x, v1.y), make_uint2(v1.z, v1.w)};
                        uint2* dst = reinterpret_cast<uint2*>(
                            wcode + (size_t) row_rel * (kStage / 2) + half * 32);
#pragma unroll
                        for (int j = 0; j < 4; ++j) dst[j ^ swz] = chunks[j];
                    }
                    constexpr int kScalePerThread = kScaleBytes / kStageThreads;
                    const int scale_base = sub * kScalePerThread;
                    if constexpr (kScalePerThread == 2) {
                        const uint16_t sc = *reinterpret_cast<const uint16_t*>(
                            blob + kScaleOff + (size_t) row * kScaleStride + (size_t) kt * kScaleBytes +
                            scale_base);
                        *reinterpret_cast<uint16_t*>(wscale + row_rel * kScaleBytes + scale_base) = sc;
                    } else {
#pragma unroll
                        for (int sb = 0; sb < kScalePerThread; sb += 4) {
                            const uint32_t sc = *reinterpret_cast<const uint32_t*>(
                                blob + kScaleOff + (size_t) row * kScaleStride + (size_t) kt * kScaleBytes +
                                scale_base + sb);
                            *reinterpret_cast<uint32_t*>(wscale + row_rel * kScaleBytes + scale_base + sb) = sc;
                        }
                    }
                }
                if constexpr (W1) {
                    constexpr int kVecs = kStage / 8;
                    if (split_input != nullptr) {
                        for (int idx = tid; idx < tile_rows * kVecs; idx += kThreads) {
                            const int j = idx / kVecs, c8 = idx - j * kVecs;
                            const uint16_t* src = split_input + (size_t) s_rows[j] * (3 * kLatent) +
                                                  (size_t) kt * kStage + c8 * 8;
                            const uint4 r0 = *reinterpret_cast<const uint4*>(src);
                            uint32_t* d0 = reinterpret_cast<uint32_t*>(
                                act + (size_t) j * kStageStride + c8 * 8);
                            d0[0] = r0.x; d0[1] = r0.y; d0[2] = r0.z; d0[3] = r0.w;
                            if constexpr (TERMS > 1) {
                                const uint4 r1 = *reinterpret_cast<const uint4*>(src + kLatent);
                                const uint4 r2 = *reinterpret_cast<const uint4*>(src + 2 * kLatent);
                                uint32_t* d1 = reinterpret_cast<uint32_t*>(
                                    act + ((size_t) BT + j) * kStageStride + c8 * 8);
                                uint32_t* d2 = reinterpret_cast<uint32_t*>(
                                    act + ((size_t) 2 * BT + j) * kStageStride + c8 * 8);
                                d1[0] = r1.x; d1[1] = r1.y; d1[2] = r1.z; d1[3] = r1.w;
                                d2[0] = r2.x; d2[1] = r2.y; d2[2] = r2.z; d2[3] = r2.w;
                            }
                        }
                    } else {
                        const float* x = reinterpret_cast<const float*>(input);
                        for (int idx = tid; idx < tile_rows * (kStage / 4); idx += kThreads) {
                            const int j = idx / (kStage / 4), c4 = idx - j * (kStage / 4);
                            const float4 v = *reinterpret_cast<const float4*>(
                                x + (size_t) s_rows[j] * kLatent + (size_t) kt * kStage + c4 * 4);
                            const float vals[4] = {v.x, v.y, v.z, v.w};
                            uint16_t out[TERMS][4];
#pragma unroll
                            for (int l = 0; l < 4; ++l) {
                                const float xv = vals[l];
                                const uint16_t hi = bf16_bits(xv);
                                out[0][l] = hi;
                                if constexpr (TERMS > 1) {
                                    const float r1 = xv - f32_from_bf16(hi);
                                    const uint16_t mid = bf16_bits(r1);
                                    const float r2 = r1 - f32_from_bf16(mid);
                                    out[1][l] = mid;
                                    out[2][l] = bf16_bits(r2);
                                }
                            }
#pragma unroll
                            for (int t = 0; t < TERMS; ++t) {
                                uint16_t* row = act + ((size_t) t * BT + j) * kStageStride + c4 * 4;
                                *reinterpret_cast<uint32_t*>(row) =
                                    (uint32_t) out[t][0] | ((uint32_t) out[t][1] << 16);
                                *reinterpret_cast<uint32_t*>(row + 2) =
                                    (uint32_t) out[t][2] | ((uint32_t) out[t][3] << 16);
                            }
                        }
                    }
                } else {
                    const uint16_t* h = reinterpret_cast<const uint16_t*>(input);
                    for (int idx = tid; idx < tile_rows * (kStage / 8); idx += kThreads) {
                        const int j = idx / (kStage / 8), c8 = idx - j * (kStage / 8);
                        const uint4 raw = *reinterpret_cast<const uint4*>(
                            h + (size_t) (start + tb + j) * kHidden + (size_t) kt * kStage + c8 * 8);
                        uint32_t* row = reinterpret_cast<uint32_t*>(
                            act + (size_t) j * kStageStride + c8 * 8);
                        row[0] = raw.x; row[1] = raw.y; row[2] = raw.z; row[3] = raw.w;
                    }
                }
                __syncthreads();
#pragma unroll
                for (int half = 0; half < kHalves; ++half) {
#pragma unroll
                    for (int step = 0; step < 4; ++step) {
                        unsigned b0[TERMS], b1[TERMS];
                        const int acol = half * 64 + 16 * c + 4 * step;
                        for (int t = 0; t < TERMS; ++t) {
                            const uint16_t* row = act + ((size_t) t * BT + g) * kStageStride + acol;
                            b0[t] = *reinterpret_cast<const uint32_t*>(row);
                            b1[t] = *reinterpret_cast<const uint32_t*>(row + 2);
                        }
                        for (int mt = 0; mt < kDevMTiles; ++mt) {
                            const int row0 = warp_row + mt * 16 + g, row1 = row0 + 8;
                            const auto decode_row = [&](int row, unsigned& first, unsigned& second) {
                                const int scale_byte = 2 * half + (c >> 1);
                                const uint32_t scw = *reinterpret_cast<const uint32_t*>(
                                    wscale + row * kScaleBytes + (scale_byte >> 2) * 4);
                                const unsigned sb = (scw >> (8 * (scale_byte & 3))) & 0xffu;
                                const unsigned scbf = sb ? (sb << 7) : 0x40u;
                                const unsigned sc2 = scbf | (scbf << 16);
                                const unsigned swz = (unsigned) ((row & 3) ^ ((row >> 2) & 1));
                                const uint2 wd = *reinterpret_cast<const uint2*>(
                                    wcode + (size_t) row * (kStage / 2) + half * 32 +
                                    ((unsigned) (c ^ swz) << 3));
                                const unsigned two = step == 0   ? (wd.x & 0xffffu)
                                                     : step == 1 ? (wd.x >> 16)
                                                     : step == 2 ? (wd.y & 0xffffu)
                                                                 : (wd.y >> 16);
                                first = decode_byte_bf16x2(two, 0, sc2);
                                second = decode_byte_bf16x2(two, 1, sc2);
                            };
                            unsigned r00, r01, r10, r11;
                            decode_row(row0, r00, r01);
                            decode_row(row1, r10, r11);
                            const unsigned a[4] = {r00, r10, r01, r11};
#pragma unroll
                            for (int t = 0; t < TERMS; ++t) mma_bf16(acc[mt], a, b0[t], b1[t]);
                        }
                    }
                }
                __syncthreads();
            }
#pragma unroll
            for (int mt = 0; mt < kDevMTiles; ++mt) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int wrow = outb * kDevBW + warp_row + mt * 16 + g + 8 * h;
                    const int j0 = tb + 2 * c, j1 = j0 + 1;
                    const float v0 = acc[mt][2 * h], v1 = acc[mt][2 * h + 1];
                    if constexpr (W1) {
                        const auto act_value = [](float v) -> uint16_t {
                            const float cl = f32_from_bf16(bf16_bits(16.f * tanhf(v / 16.f)));
                            const float r = cl > 0.f ? cl : 0.f;
                            return bf16_bits(r * r);
                        };
                        if (j0 < nrows)
                            static_cast<uint16_t*>(output)[(size_t) (start + j0) * kHidden + wrow] = act_value(v0);
                        if (j1 < nrows)
                            static_cast<uint16_t*>(output)[(size_t) (start + j1) * kHidden + wrow] = act_value(v1);
                    } else {
                        if (j0 < nrows)
                            static_cast<float*>(output)[(size_t) (start + j0) * kLatent + wrow] = v0;
                        if (j1 < nrows)
                            static_cast<float*>(output)[(size_t) (start + j1) * kLatent + wrow] = v1;
                    }
                }
            }
        }
    }
}

template <bool W1, int TERMS>
bool launch_grouped(const uint64_t* task_blob, const int32_t* task_start, const int32_t* task_rows, int n_tasks,
                    const int32_t* token_rows, const void* input, void* output, void* stream,
                    const uint16_t* split_input) {
    constexpr int kOutBlocks = (W1 ? kHidden : kLatent) / kBW;
    const int total = n_tasks * kOutBlocks;
    if (total <= 0) return true;
    constexpr int kShared = TERMS * kPrefillTaskRows * kStride * 2 + kBW * (kBK / 2) + kBW * 2;
    const int grid = std::min(total, 2048);
    grouped_prefill_kernel<W1, TERMS, kPrefillTaskRows><<<grid, kThreads, kShared, (cudaStream_t) stream>>>(
        task_blob, task_start, task_rows, n_tasks, token_rows, input, output, split_input);
    check("mxfp4 grouped prefill");
    return true;
}

}  // namespace

bool mxfp4_prefill_grouped_w1(const uint64_t* task_blob, const int32_t* task_start, const int32_t* task_rows,
                              int n_tasks, const int32_t* token_rows, const float* x, uint16_t* h_act, int terms,
                              void* stream, const uint16_t* split_x) {
    if (n_tasks <= 0) return true;
    if (terms == 1)
        return launch_grouped<true, 1>(task_blob, task_start, task_rows, n_tasks, token_rows, x, h_act, stream,
                                       split_x);
    if (terms == 3)
        return launch_grouped<true, 3>(task_blob, task_start, task_rows, n_tasks, token_rows, x, h_act, stream,
                                       split_x);
    return false;
}

bool mxfp4_prefill_grouped_w2(const uint64_t* task_blob, const int32_t* task_start, const int32_t* task_rows,
                              int n_tasks, const uint16_t* h_act, float* partials, void* stream) {
    if (n_tasks <= 0) return true;
    return launch_grouped<false, 1>(task_blob, task_start, task_rows, n_tasks, nullptr, h_act, partials, stream,
                                    nullptr);
}

void mxfp4_prefill_split3(const float* x, uint16_t* out, int64_t rows, void* stream) {
    if (rows <= 0) return;
    const int64_t n = rows * kLatent;
    const int blocks = (int) ((n + 255) / 256);
    split3_input_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(x, out, n);
    check("mxfp4 prefill split3");
}

bool mxfp4_prefill_grouped_w1_dev(const uint64_t* task_blob, const int32_t* task_start, const int32_t* task_rows,
                                  const int32_t* token_rows, const int32_t* count_dev, const float* x, uint16_t* h_act,
                                  int terms, int max_tasks, void* stream, const uint16_t* split_x) {
    if (max_tasks <= 0) return true;
    const int grid = std::min(max_tasks * (kHidden / kDevBWW1), 2048);
    if (terms == 1) {
        constexpr int kShared = 8 * (kDevStageW1 + 2) * 2 + kDevBWW1 * (kDevStageW1 / 2) +
                                kDevBWW1 * (kDevStageW1 / 32);
        grouped_verify_n8_kernel<true, 1><<<grid, kThreads, kShared, (cudaStream_t) stream>>>(
            task_blob, task_start, task_rows, count_dev, max_tasks, token_rows, x, h_act, split_x);
    } else if (terms == 3) {
        constexpr int kShared = 3 * 8 * (kDevStageW1 + 2) * 2 + kDevBWW1 * (kDevStageW1 / 2) +
                                kDevBWW1 * (kDevStageW1 / 32);
        grouped_verify_n8_kernel<true, 3><<<grid, kThreads, kShared, (cudaStream_t) stream>>>(
            task_blob, task_start, task_rows, count_dev, max_tasks, token_rows, x, h_act, split_x);
    } else {
        return false;
    }
    check("mxfp4 grouped prefill dev w1");
    return true;
}

bool mxfp4_prefill_grouped_w2_dev(const uint64_t* task_blob, const int32_t* task_start, const int32_t* task_rows,
                                  const int32_t* count_dev, const uint16_t* h_act, float* partials, int max_tasks,
                                  void* stream) {
    if (max_tasks <= 0) return true;
    constexpr int kShared = 8 * (kDevStageW2 + 2) * 2 + kDevBWW2 * (kDevStageW2 / 2) +
                            kDevBWW2 * (kDevStageW2 / 32);
    const int grid = std::min(max_tasks * (kLatent / kDevBWW2), 2048);
    grouped_verify_n8_kernel<false, 1><<<grid, kThreads, kShared, (cudaStream_t) stream>>>(
        task_blob, task_start, task_rows, count_dev, max_tasks, nullptr, h_act, partials, nullptr);
    check("mxfp4 grouped prefill dev w2");
    return true;
}

}  // namespace halo::models::mistral5::kernels
