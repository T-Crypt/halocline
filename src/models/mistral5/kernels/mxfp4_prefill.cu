// src/models/mistral5/kernels/mxfp4_prefill.cu - grouped MXFP4 routed-expert prefill.
//
// The decode and verify kernels keep the mapped blob in registers and run the scalar E2M1 arithmetic.
// Prefill has many routed rows per expert, so the weight matrix is read as MXFP4, decoded into BF16
// fragments per warp, and multiplied with BF16 activations on the tensor cores.  A task is one expert and
// up to 96 routed rows; one work item is that task against 256 output rows.  The activation rows are
// converted once per K stage into shared memory. The default path carries one BF16 term, the
// --diag-mistral-moe-terms 2 fallback carries two, and the precise reference path carries three.
#include "halo/models/mistral5/kernels.hpp"

#include "halo/kernels/bf16_bits.hpp"
#include "halo/kernels/narrow_bf16.cuh"
#include "halo/log.hpp"
#include "mxfp_scale.cuh"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>

namespace halo::models::mistral5::kernels {
namespace {

using ::halo::kernels::e2m1x2_permute;
using ::halo::kernels::e2m1x2_f32;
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
constexpr int kBW = 256;         // output rows per work item
constexpr int kBK = 64;          // K values per prefill stage
constexpr int kStride = 66;      // padded activation row stride (halves) for conflict-free reads
constexpr int kDevStageW1 = 128;  // K values per decode stage (two 64-value halves per barrier)
constexpr int kDevStageW2 = 256;
constexpr int kPrefillThreads = 256;
constexpr int kFTiles = 32 / 8;     // 4 fragments per warp, 8 warps = 256 rows

template <int TERMS>
__global__ void split_input_kernel(const float* __restrict__ x, uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t row = i / kLatent, col = i - row * kLatent;
    const float v = x[i];
    const uint16_t h = bf16_bits(v);
    uint16_t* dst = out + row * (TERMS * kLatent);
    dst[col] = h;
    if constexpr (TERMS > 1) {
        const float r1 = v - f32_from_bf16(h);
        const uint16_t m = bf16_bits(r1);
        dst[kLatent + col] = m;
        if constexpr (TERMS > 2) dst[2 * kLatent + col] = bf16_bits(r1 - f32_from_bf16(m));
    }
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

constexpr int kW2ColGroupCodes = kLatent * 16;
constexpr int kW2ColStride = kLatent / 2;

// Reorder one kBK=64 stage of column-major W2 (two 32-column groups) into the row-major swizzled
// shared tile consumed by the fragment decoder. Threads 0..255 load 256 output rows without copies.
__device__ __forceinline__ void load_w2_colmajor_stage(const uint8_t* blob, uint8_t* wcode, uint8_t* wscale,
                                                       int kt, int outb, int tid) {
    const int lane = tid & 31, warp = tid >> 5;
    const int g = warp >> 2, chunk = warp & 3;
    const int cg = kt * 2 + g;
    const int ch = outb * 4 + chunk;
    const uint8_t* base = blob + kW2Off + (size_t) cg * kW2ColGroupCodes + (size_t) ch * 32 + lane;
    uint32_t low[4] = {}, high[4] = {};
#pragma unroll
    for (int m = 0; m < 16; ++m) {
        const uint8_t be = base[(size_t) (2 * m) * kW2ColStride];
        const uint8_t bo = base[(size_t) (2 * m + 1) * kW2ColStride];
        const uint32_t lo = (be & 0x0fu) | ((bo & 0x0fu) << 4);
        const uint32_t hi = (be >> 4) | (bo & 0xf0u);
        low[m >> 2] |= lo << ((m & 3) * 8);
        high[m >> 2] |= hi << ((m & 3) * 8);
    }
    const int row_lo = chunk * 64 + lane;
    const int row_hi = row_lo + 32;
    uint2* dst_lo = reinterpret_cast<uint2*>(wcode + (size_t) row_lo * 32);
    uint2* dst_hi = reinterpret_cast<uint2*>(wcode + (size_t) row_hi * 32);
    const unsigned swz_lo = (unsigned) ((row_lo & 3) ^ ((row_lo >> 2) & 1));
    const unsigned swz_hi = (unsigned) ((row_hi & 3) ^ ((row_hi >> 2) & 1));
    dst_lo[(unsigned) (g * 2) ^ swz_lo] = make_uint2(low[0], low[1]);
    dst_lo[(unsigned) (g * 2 + 1) ^ swz_lo] = make_uint2(low[2], low[3]);
    dst_hi[(unsigned) (g * 2) ^ swz_hi] = make_uint2(high[0], high[1]);
    dst_hi[(unsigned) (g * 2 + 1) ^ swz_hi] = make_uint2(high[2], high[3]);
#pragma unroll
    for (int gg = 0; gg < 2; ++gg) {
        const int c = kt * 2 + gg;
        wscale[tid * 2 + gg] = blob[kW2ScalesOff + (size_t) c * kLatent + (size_t) outb * kBW + tid];
    }
}

template <bool W1, int TERMS, int BT, bool COL_DOWN = false>
__global__ __launch_bounds__(kPrefillThreads, 1) void grouped_prefill_kernel(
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
            __syncthreads();
        }

        float acc[kMTiles][kFTiles][4] = {};

#pragma unroll 1
        for (int kt = 0; kt < kStages; ++kt) {
            // Weight stage: 256 output rows x 32 code bytes and two UE8M0 scales per row.
            if constexpr (!W1 && COL_DOWN) {
                load_w2_colmajor_stage(blob, wcode, wscale, kt, outb, tid);
            } else {
                const int row = outb * kBW + tid;
#pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int row_rel = pass * (kPrefillThreads / 2) + (tid >> 1);
                    const int half = tid & 1;
                    const uint8_t* src = blob + kCodeOff +
                                         (size_t) (outb * kBW + row_rel) * kCodeStride +
                                         (size_t) kt * (kBK / 2) + half * 16;
                    const uint4 v = *reinterpret_cast<const uint4*>(src);
                    const unsigned swz = (unsigned) ((row_rel & 3) ^ ((row_rel >> 2) & 1));
                    uint2* dst = reinterpret_cast<uint2*>(wcode + (size_t) row_rel * 32);
                    dst[(unsigned) (half * 2) ^ swz] = make_uint2(v.x, v.y);
                    dst[(unsigned) (half * 2 + 1) ^ swz] = make_uint2(v.z, v.w);
                }
                const uint16_t sc = *reinterpret_cast<const uint16_t*>(
                    blob + kScaleOff + (size_t) row * kScaleStride + (size_t) kt * 2);
                wscale[tid * 2] = (uint8_t) sc;
                wscale[tid * 2 + 1] = (uint8_t) (sc >> 8);
            }
            // Activation stage, converted to BF16 (or its three split terms) in shared memory.
            if constexpr (W1) {
                if (split_input != nullptr) {
                    constexpr int kVecs = kBK / 8;
                    for (int idx = tid; idx < nrows * kVecs; idx += kPrefillThreads) {
                        const int j = idx / kVecs, c8 = idx - j * kVecs;
                        const uint16_t* src = split_input + (size_t) s_rows[j] * (TERMS * kLatent) +
                                              (size_t) kt * kBK + c8 * 8;
                        const uint4 r0 = *reinterpret_cast<const uint4*>(src);
                        if constexpr (TERMS > 1) {
                            const uint4 r1 = *reinterpret_cast<const uint4*>(src + kLatent);
                            uint32_t* d1 = reinterpret_cast<uint32_t*>(
                                act + ((size_t) BT + j) * kStride + c8 * 8);
                            d1[0] = r1.x; d1[1] = r1.y; d1[2] = r1.z; d1[3] = r1.w;
                            if constexpr (TERMS > 2) {
                                const uint4 r2 = *reinterpret_cast<const uint4*>(src + 2 * kLatent);
                                uint32_t* d2 = reinterpret_cast<uint32_t*>(
                                    act + ((size_t) 2 * BT + j) * kStride + c8 * 8);
                                d2[0] = r2.x; d2[1] = r2.y; d2[2] = r2.z; d2[3] = r2.w;
                            }
                        }
                        uint32_t* d0 = reinterpret_cast<uint32_t*>(
                            act + (size_t) j * kStride + c8 * 8);
                        d0[0] = r0.x; d0[1] = r0.y; d0[2] = r0.z; d0[3] = r0.w;
                    }
                } else {
                    const float* x = reinterpret_cast<const float*>(input);
                    for (int idx = tid; idx < nrows * (kBK / 4); idx += kPrefillThreads) {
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
                                out[1][l] = mid;
                                if constexpr (TERMS > 2) {
                                    const float r2 = r1 - f32_from_bf16(mid);
                                    out[2][l] = bf16_bits(r2);
                                }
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
                for (int idx = tid; idx < nrows * (kBK / 8); idx += kPrefillThreads) {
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

            uint2 wd[kFTiles];
            unsigned sc2[kFTiles];
#pragma unroll
            for (int f = 0; f < kFTiles; ++f) {
                const int row = warp_row + f * 8 + g;
                const unsigned swz = (unsigned) ((row & 3) ^ ((row >> 2) & 1));
                wd[f] = *reinterpret_cast<const uint2*>(
                    wcode + (size_t) row * 32 + ((unsigned) (c ^ swz) << 3));
                const unsigned sc16 = *reinterpret_cast<const uint16_t*>(wscale + row * 2);
                const unsigned sb = (sc16 >> (8 * (c >> 1))) & 0xffu;
                const unsigned scbf = sb ? (sb << 7) : 0x40u;
                sc2[f] = scbf | (scbf << 16);
            }
#pragma unroll
            for (int step = 0; step < 4; ++step) {
                unsigned b0[kFTiles], b1[kFTiles];
#pragma unroll
                for (int f = 0; f < kFTiles; ++f) {
                    const unsigned two = step == 0   ? (wd[f].x & 0xffffu)
                                         : step == 1 ? (wd[f].x >> 16)
                                         : step == 2 ? (wd[f].y & 0xffffu)
                                                     : (wd[f].y >> 16);
                    b0[f] = decode_byte_bf16x2(two, 0, sc2[f]);
                    b1[f] = decode_byte_bf16x2(two, 1, sc2[f]);
                }
#pragma unroll
                for (int t = 0; t < TERMS; ++t) {
                    const uint16_t* base = act + ((size_t) t * BT) * kStride;
#pragma unroll
                    for (int mt = 0; mt < kMTiles; ++mt) {
                        if (mt * 16 >= nrows) continue;
                        const int r0 = mt * 16 + g;
                        const int r1 = r0 + 8;
                        const int col = 16 * c + 4 * step;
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
        // outb*256 + warp*32 + f*8 + 2*c and +1.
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
                            const float cl = f32_from_bf16(bf16_bits(16.f * __tanhf(v / 16.f)));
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
template <int WARPS>
__device__ __forceinline__ void verify_sync() {
    if constexpr (WARPS == 1)
        __syncwarp();
    else
        __syncthreads();
}

template <bool W1, int TERMS, int WARPS = 4>
__global__ __launch_bounds__(WARPS * 32, 4) void grouped_verify_n8_kernel(
    const uint64_t* __restrict__ task_blob, const int32_t* __restrict__ task_start,
    const int32_t* __restrict__ task_rows, const int32_t* __restrict__ count_dev, int n_tasks,
    const int32_t* __restrict__ token_rows, const void* __restrict__ input, void* __restrict__ output,
    const uint16_t* __restrict__ split_input) {
    constexpr int BT = 8;
    constexpr int kBlockThreads = WARPS * 32;
    constexpr int K = W1 ? kLatent : kHidden;
    constexpr int M = W1 ? kHidden : kLatent;
    constexpr int kCodeStride = W1 ? 384 : 2048;
    constexpr int kScaleStride = W1 ? 24 : 128;
    constexpr size_t kCodeOff = W1 ? 0 : kW2Off;
    constexpr size_t kScaleOff = W1 ? kW1Bytes : kW2ScalesOff;
    constexpr int kStage = W1 ? kDevStageW1 : kDevStageW2;
    constexpr int kDevBW = WARPS * 16;
    constexpr int kDevMTiles = 1;
    constexpr int kWarpRows = kDevMTiles * 16;
    constexpr int kOutBlocks = M / kDevBW;
    constexpr int kStageStride = kStage + 2;
    constexpr int kHalves = kStage / 64;
    constexpr int kScaleBytes = kStage / 32;
    constexpr int kStageThreads = kBlockThreads / kDevBW;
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
            if constexpr (W1) {
                if (tid < BT) s_rows[tid] = tid < tile_rows ? token_rows[start + tb + tid] : 0;
                verify_sync<WARPS>();
            }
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
                    constexpr int kChunksPerThread = (kHalves * 2) / kStageThreads;
#pragma unroll
                    for (int c = 0; c < kChunksPerThread; ++c) {
                        const int chunk = c * kStageThreads + sub;
                        const int half = chunk >> 1;
                        const int j0 = (chunk & 1) * 2;
                        const uint4 v = *reinterpret_cast<const uint4*>(src + chunk * 16);
                        uint2* dst = reinterpret_cast<uint2*>(
                            wcode + (size_t) row_rel * (kStage / 2) + half * 32);
                        dst[(unsigned) j0 ^ swz] = make_uint2(v.x, v.y);
                        dst[(unsigned) (j0 + 1) ^ swz] = make_uint2(v.z, v.w);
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
                        for (int idx = tid; idx < tile_rows * kVecs; idx += kBlockThreads) {
                            const int j = idx / kVecs, c8 = idx - j * kVecs;
                            const uint16_t* src = split_input + (size_t) s_rows[j] * (TERMS * kLatent) +
                                                  (size_t) kt * kStage + c8 * 8;
                            const uint4 r0 = *reinterpret_cast<const uint4*>(src);
                            uint32_t* d0 = reinterpret_cast<uint32_t*>(
                                act + (size_t) j * kStageStride + c8 * 8);
                            d0[0] = r0.x; d0[1] = r0.y; d0[2] = r0.z; d0[3] = r0.w;
                            if constexpr (TERMS > 1) {
                                const uint4 r1 = *reinterpret_cast<const uint4*>(src + kLatent);
                                uint32_t* d1 = reinterpret_cast<uint32_t*>(
                                    act + ((size_t) BT + j) * kStageStride + c8 * 8);
                                d1[0] = r1.x; d1[1] = r1.y; d1[2] = r1.z; d1[3] = r1.w;
                                if constexpr (TERMS > 2) {
                                    const uint4 r2 = *reinterpret_cast<const uint4*>(src + 2 * kLatent);
                                    uint32_t* d2 = reinterpret_cast<uint32_t*>(
                                        act + ((size_t) 2 * BT + j) * kStageStride + c8 * 8);
                                    d2[0] = r2.x; d2[1] = r2.y; d2[2] = r2.z; d2[3] = r2.w;
                                }
                            }
                        }
                    } else {
                        const float* x = reinterpret_cast<const float*>(input);
                        for (int idx = tid; idx < tile_rows * (kStage / 4); idx += kBlockThreads) {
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
                                    out[1][l] = mid;
                                    if constexpr (TERMS > 2) {
                                        const float r2 = r1 - f32_from_bf16(mid);
                                        out[2][l] = bf16_bits(r2);
                                    }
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
                    for (int idx = tid; idx < tile_rows * (kStage / 8); idx += kBlockThreads) {
                        const int j = idx / (kStage / 8), c8 = idx - j * (kStage / 8);
                        const uint4 raw = *reinterpret_cast<const uint4*>(
                            h + (size_t) (start + tb + j) * kHidden + (size_t) kt * kStage + c8 * 8);
                        uint32_t* row = reinterpret_cast<uint32_t*>(
                            act + (size_t) j * kStageStride + c8 * 8);
                        row[0] = raw.x; row[1] = raw.y; row[2] = raw.z; row[3] = raw.w;
                    }
                }
                verify_sync<WARPS>();
#pragma unroll
                for (int half = 0; half < kHalves; ++half) {
                    // The weight and scale fragments of a row are the same for all four steps of a
                    // half; load them once per half instead of once per step.
                    uint2 wd0[kDevMTiles], wd1[kDevMTiles];
                    unsigned sc2_0[kDevMTiles], sc2_1[kDevMTiles];
#pragma unroll
                    for (int mt = 0; mt < kDevMTiles; ++mt) {
                        const int row0 = warp_row + mt * 16 + g, row1 = row0 + 8;
                        const int scale_byte = 2 * half + (c >> 1);
                        const auto load_scale = [&](int row) -> unsigned {
                            const uint32_t scw = *reinterpret_cast<const uint32_t*>(
                                wscale + row * kScaleBytes + (scale_byte >> 2) * 4);
                            const unsigned sb = (scw >> (8 * (scale_byte & 3))) & 0xffu;
                            const unsigned scbf = sb ? (sb << 7) : 0x40u;
                            return scbf | (scbf << 16);
                        };
                        const auto load_wd = [&](int row) -> uint2 {
                            const unsigned swz = (unsigned) ((row & 3) ^ ((row >> 2) & 1));
                            return *reinterpret_cast<const uint2*>(
                                wcode + (size_t) row * (kStage / 2) + half * 32 +
                                ((unsigned) (c ^ swz) << 3));
                        };
                        sc2_0[mt] = load_scale(row0);
                        sc2_1[mt] = load_scale(row1);
                        wd0[mt] = load_wd(row0);
                        wd1[mt] = load_wd(row1);
                    }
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
                            const auto decode_row = [&](const uint2& wd, unsigned sc2, unsigned& first,
                                                        unsigned& second) {
                                const unsigned two = step == 0   ? (wd.x & 0xffffu)
                                                     : step == 1 ? (wd.x >> 16)
                                                     : step == 2 ? (wd.y & 0xffffu)
                                                                 : (wd.y >> 16);
                                first = decode_byte_bf16x2(two, 0, sc2);
                                second = decode_byte_bf16x2(two, 1, sc2);
                            };
                            unsigned r00, r01, r10, r11;
                            decode_row(wd0[mt], sc2_0[mt], r00, r01);
                            decode_row(wd1[mt], sc2_1[mt], r10, r11);
                            const unsigned a[4] = {r00, r10, r01, r11};
#pragma unroll
                            for (int t = 0; t < TERMS; ++t) mma_bf16(acc[mt], a, b0[t], b1[t]);
                        }
                    }
                }
                verify_sync<WARPS>();
            }
#pragma unroll
            for (int mt = 0; mt < kDevMTiles; ++mt) {
                const int j0 = tb + 2 * c, j1 = j0 + 1;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int wrow = outb * kDevBW + warp_row + mt * 16 + g + 8 * h;
                    const float v0 = acc[mt][2 * h], v1 = acc[mt][2 * h + 1];
                    if constexpr (W1) {
                        const auto act_value = [](float v) -> uint16_t {
                            const float cl = f32_from_bf16(bf16_bits(16.f * __tanhf(v / 16.f)));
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

// Sparse W2 for decode/verify over the column-major layout. One block owns a 64-output-row tile of one
// expert task; four warps split the 128 input groups. Each group reads only columns whose squared-ReLU
// input is nonzero for some entry, and accumulates all entries that use the column into FP32.
// BT rows share one pass over the weight bytes; nrows <= BT takes a single pass.
template <int BT, int BATCH, bool FULL>
__device__ __forceinline__ void sparse_down_tile(const uint8_t* __restrict__ blob, int start, int tile, int tb,
                                                 int nrows, const uint16_t* __restrict__ h_act,
                                                 float* __restrict__ partials, float (*sred)[8][64], int tid,
                                                 int lane, int warp) {
    const int rows = FULL ? BT : min(BT, nrows - tb);
    const int cg0 = warp * 32;
    size_t hbase[BT];
#pragma unroll
    for (int t = 0; t < BT; ++t) {
        const bool on = FULL || t < rows;
        const int rt = on ? tb + t : tb;
        hbase[t] = (size_t) (start + rt) * kHidden;
    }
    float acc[BT][2];
#pragma unroll
    for (int t = 0; t < BT; ++t) acc[t][0] = acc[t][1] = 0.0f;
    uint16_t cur_bits[BT];
#pragma unroll
    for (int t = 0; t < BT; ++t) cur_bits[t] = __ldg(h_act + hbase[t] + (size_t) cg0 * 32 + lane);
    uint8_t cur_sb0 = (uint8_t) __ldcs(
        reinterpret_cast<const char*>(blob + kW2ScalesOff + (size_t) cg0 * kLatent + (size_t) tile * 64 + lane));
    uint8_t cur_sb1 = (uint8_t) __ldcs(
        reinterpret_cast<const char*>(blob + kW2ScalesOff + (size_t) cg0 * kLatent + (size_t) tile * 64 + lane + 32));
    for (int cg = cg0; cg < cg0 + 32; ++cg) {
        uint16_t next_bits[BT];
        uint8_t next_sb0 = 0, next_sb1 = 0;
        const bool more = cg + 1 < cg0 + 32;
        if (more) {
#pragma unroll
            for (int t = 0; t < BT; ++t)
                next_bits[t] = __ldg(h_act + hbase[t] + (size_t) (cg + 1) * 32 + lane);
            next_sb0 = (uint8_t) __ldcs(
                reinterpret_cast<const char*>(blob + kW2ScalesOff + (size_t) (cg + 1) * kLatent +
                                              (size_t) tile * 64 + lane));
            next_sb1 = (uint8_t) __ldcs(
                reinterpret_cast<const char*>(blob + kW2ScalesOff + (size_t) (cg + 1) * kLatent +
                                              (size_t) tile * 64 + lane + 32));
        }
        float hv[BT];
        uint32_t masks[BT], uni = 0;
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const bool on = FULL || t < rows;
            if (on) {
                hv[t] = f32_from_bf16(cur_bits[t]);
                masks[t] = __ballot_sync(0xffffffffu, cur_bits[t] != 0);
            } else {
                hv[t] = 0.0f;
                masks[t] = 0u;
            }
            uni |= masks[t];
        }
        if (uni != 0) {
            const uint8_t* wbase =
                blob + kW2Off + (size_t) cg * kW2ColGroupCodes + (size_t) tile * 32 + lane;
            float g[BT][2];
#pragma unroll
            for (int t = 0; t < BT; ++t) g[t][0] = g[t][1] = 0.0f;
            uint32_t m = uni;
            while (m != 0) {
                int js[BATCH] = {};
                bool vs[BATCH] = {};
#pragma unroll
                for (int u = 0; u < BATCH; ++u) {
                    if (m != 0) {
                        const int b = __ffs((int) m);
                        vs[u] = true;
                        js[u] = b - 1;
                        m &= m - 1;
                    }
                }
                uint8_t ws[BATCH];
#pragma unroll
                for (int u = 0; u < BATCH; ++u)
                    if (vs[u]) ws[u] = (uint8_t) __ldcs(
                        reinterpret_cast<const char*>(wbase + (size_t) js[u] * kW2ColStride));
#pragma unroll
                for (int u = 0; u < BATCH; ++u) {
                    if (!vs[u]) continue;
                    float wlo, whi;
                    e2m1x2_f32(ws[u], wlo, whi);
#pragma unroll
                    for (int t = 0; t < BT; ++t) {
                        const float hcol = __shfl_sync(0xffffffffu, hv[t], js[u]);
                        const bool on = ((masks[t] >> js[u]) & 1u) != 0;
                        const float n0 = __fmaf_rn(wlo, hcol, g[t][0]);
                        const float n1 = __fmaf_rn(whi, hcol, g[t][1]);
                        g[t][0] = on ? n0 : g[t][0];
                        g[t][1] = on ? n1 : g[t][1];
                    }
                }
            }
            const float slo = group_scale(cur_sb0);
            const float shi = group_scale(cur_sb1);
#pragma unroll
            for (int t = 0; t < BT; ++t) {
                acc[t][0] = __fmaf_rn(g[t][0], slo, acc[t][0]);
                acc[t][1] = __fmaf_rn(g[t][1], shi, acc[t][1]);
            }
        }
        if (more) {
#pragma unroll
            for (int t = 0; t < BT; ++t) cur_bits[t] = next_bits[t];
            cur_sb0 = next_sb0;
            cur_sb1 = next_sb1;
        }
    }
#pragma unroll
    for (int t = 0; t < BT; ++t) {
        if (FULL || t < rows) {
            sred[warp][t][lane] = acc[t][0];
            sred[warp][t][lane + 32] = acc[t][1];
        }
    }
    __syncthreads();
    if (tid < 64) {
        for (int t = 0; t < (FULL ? BT : rows); ++t) {
            const float sum = ((sred[0][t][tid] + sred[1][t][tid]) + (sred[2][t][tid] + sred[3][t][tid]));
            partials[(size_t) (start + tb + t) * kLatent + (size_t) tile * 64 + tid] = sum;
        }
    }
    if (!FULL && tb + BT < nrows) __syncthreads();
}

template <int BT, int BATCH>
__device__ __forceinline__ void sparse_down_task(const uint8_t* __restrict__ blob, int start, int tile, int nrows,
                                                 const uint16_t* __restrict__ h_act, float* __restrict__ partials,
                                                 float (*sred)[8][64], int tid, int lane, int warp) {
    if constexpr (BT <= 4) {
        sparse_down_tile<BT, BATCH, true>(blob, start, tile, 0, BT, h_act, partials, sred, tid, lane, warp);
    } else {
        for (int tb = 0; tb < nrows; tb += BT)
            sparse_down_tile<BT, BATCH, false>(blob, start, tile, tb, nrows, h_act, partials, sred, tid, lane, warp);
    }
}

__global__ __launch_bounds__(128, 4) void grouped_verify_down_sparse_kernel(
    const uint64_t* __restrict__ task_blob, const int32_t* __restrict__ task_start,
    const int32_t* __restrict__ task_rows, const int32_t* __restrict__ count_dev, int n_tasks,
    const uint16_t* __restrict__ h_act, float* __restrict__ partials) {
    const int task = (int) blockIdx.y;
    if (task >= n_tasks || task >= *count_dev) return;
    const int tile = (int) blockIdx.x;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(task_blob[task]));
    const int start = task_start[task], nrows = task_rows[task];
    if (nrows <= 0) return;
    __shared__ float sred[4][8][64];
    if (nrows <= 1)
        sparse_down_task<1, 16>(blob, start, tile, nrows, h_act, partials, sred, tid, lane, warp);
    else if (nrows <= 2)
        sparse_down_task<2, 16>(blob, start, tile, nrows, h_act, partials, sred, tid, lane, warp);
    else if (nrows <= 3)
        sparse_down_task<3, 16>(blob, start, tile, nrows, h_act, partials, sred, tid, lane, warp);
    else if (nrows <= 4)
        sparse_down_task<4, 16>(blob, start, tile, nrows, h_act, partials, sred, tid, lane, warp);
    else
        sparse_down_task<8, 8>(blob, start, tile, nrows, h_act, partials, sred, tid, lane, warp);
}

template <bool W1, int TERMS, bool COL_DOWN = false>
bool launch_grouped(const uint64_t* task_blob, const int32_t* task_start, const int32_t* task_rows, int n_tasks,
                    const int32_t* token_rows, const void* input, void* output, void* stream,
                    const uint16_t* split_input) {
    constexpr int kOutBlocks = (W1 ? kHidden : kLatent) / kBW;
    const int total = n_tasks * kOutBlocks;
    if (total <= 0) return true;
    constexpr int kShared = TERMS * kPrefillTaskRows * kStride * 2 + kBW * (kBK / 2) + kBW * 2;
    const int grid = std::min(total, 2048);
    grouped_prefill_kernel<W1, TERMS, kPrefillTaskRows, COL_DOWN>
        <<<grid, kPrefillThreads, kShared, (cudaStream_t) stream>>>(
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
    if (terms == 2)
        return launch_grouped<true, 2>(task_blob, task_start, task_rows, n_tasks, token_rows, x, h_act, stream,
                                       split_x);
    if (terms == 3)
        return launch_grouped<true, 3>(task_blob, task_start, task_rows, n_tasks, token_rows, x, h_act, stream,
                                       split_x);
    return false;
}

bool mxfp4_prefill_grouped_w2(const uint64_t* task_blob, const int32_t* task_start, const int32_t* task_rows,
                              int n_tasks, const uint16_t* h_act, float* partials, void* stream,
                              bool colmajor_down) {
    if (n_tasks <= 0) return true;
    if (colmajor_down)
        return launch_grouped<false, 1, true>(task_blob, task_start, task_rows, n_tasks, nullptr, h_act, partials,
                                              stream, nullptr);
    return launch_grouped<false, 1, false>(task_blob, task_start, task_rows, n_tasks, nullptr, h_act, partials,
                                           stream, nullptr);
}

void mxfp4_prefill_split2(const float* x, uint16_t* out, int64_t rows, void* stream) {
    if (rows <= 0) return;
    const int64_t n = rows * kLatent;
    const int blocks = (int) ((n + 255) / 256);
    split_input_kernel<2><<<blocks, 256, 0, (cudaStream_t) stream>>>(x, out, n);
    check("mxfp4 prefill split2");
}

template <bool W1, int TERMS, int WARPS>
void launch_verify(const uint64_t* task_blob, const int32_t* task_start, const int32_t* task_rows,
                   const int32_t* token_rows, const int32_t* count_dev, int max_tasks, const void* input,
                   void* output, const uint16_t* split_input, void* stream) {
    constexpr int kStage = W1 ? kDevStageW1 : kDevStageW2;
    constexpr int kDevBW = WARPS * 16;
    constexpr int kOutBlocks = (W1 ? kHidden : kLatent) / kDevBW;
    constexpr int kScaleBytes = kStage / 32;
    constexpr int kShared = TERMS * 8 * (kStage + 2) * 2 + kDevBW * (kStage / 2) + kDevBW * kScaleBytes;
    constexpr int kGridCap = WARPS == 1 ? 8192 : 2048;
    const int grid = std::min(max_tasks * kOutBlocks, kGridCap);
    grouped_verify_n8_kernel<W1, TERMS, WARPS><<<grid, WARPS * 32, kShared, (cudaStream_t) stream>>>(
        task_blob, task_start, task_rows, count_dev, max_tasks, token_rows, input, output, split_input);
}

bool mxfp4_prefill_grouped_w1_dev(const uint64_t* task_blob, const int32_t* task_start, const int32_t* task_rows,
                                  const int32_t* token_rows, const int32_t* count_dev, const float* x, uint16_t* h_act,
                                  int terms, int max_tasks, void* stream, const uint16_t* split_x) {
    if (max_tasks <= 0) return true;
    if (terms == 1) {
        if (max_tasks <= 10)
            launch_verify<true, 1, 1>(task_blob, task_start, task_rows, token_rows, count_dev, max_tasks, x, h_act,
                                      split_x, stream);
        else
            launch_verify<true, 1, 4>(task_blob, task_start, task_rows, token_rows, count_dev, max_tasks, x, h_act,
                                      split_x, stream);
    } else if (terms == 2)
        launch_verify<true, 2, 4>(task_blob, task_start, task_rows, token_rows, count_dev, max_tasks, x, h_act,
                                  split_x, stream);
    else if (terms == 3)
        launch_verify<true, 3, 4>(task_blob, task_start, task_rows, token_rows, count_dev, max_tasks, x, h_act,
                                  split_x, stream);
    else
        return false;
    check("mxfp4 grouped prefill dev w1");
    return true;
}

bool mxfp4_prefill_grouped_w2_dev(const uint64_t* task_blob, const int32_t* task_start, const int32_t* task_rows,
                                  const int32_t* count_dev, const uint16_t* h_act, float* partials, int max_tasks,
                                  void* stream, bool colmajor_down) {
    if (max_tasks <= 0) return true;
    if (colmajor_down) {
        const dim3 grid(kLatent / 64, (unsigned) std::min(max_tasks, 256));
        grouped_verify_down_sparse_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(
            task_blob, task_start, task_rows, count_dev, max_tasks, h_act, partials);
        check("mxfp4 grouped prefill dev sparse w2");
        return true;
    }
    if (max_tasks <= 10)
        launch_verify<false, 1, 1>(task_blob, task_start, task_rows, nullptr, count_dev, max_tasks, h_act,
                                   partials, nullptr, stream);
    else
        launch_verify<false, 1, 4>(task_blob, task_start, task_rows, nullptr, count_dev, max_tasks, h_act,
                                   partials, nullptr, stream);
    check("mxfp4 grouped prefill dev w2");
    return true;
}

__global__ void permute_down_colmajor_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst) {
    constexpr int kCodes = kW2Bytes;
    constexpr int kScales = kLatent * (kHidden / 32);
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < (size_t) kCodes + kScales;
         idx += (size_t) gridDim.x * blockDim.x) {
        if (idx < (size_t) kCodes) {
            const int cg = (int) (idx / kW2ColGroupCodes);
            const int rem = (int) (idx - (size_t) cg * kW2ColGroupCodes);
            const int j = rem / kW2ColStride;
            const int pos = rem - j * kW2ColStride;
            const int ch = pos >> 5, k = pos & 31;
            const int row_lo = ch * 64 + k, row_hi = row_lo + 32;
            const int col = cg * 32 + j;
            const uint8_t vlo = src[(size_t) row_lo * (kHidden / 2) + (size_t) (col >> 1)];
            const uint8_t vhi = src[(size_t) row_hi * (kHidden / 2) + (size_t) (col >> 1)];
            const uint8_t lo = (col & 1) ? (uint8_t) (vlo >> 4) : (uint8_t) (vlo & 0x0fu);
            const uint8_t hi = (col & 1) ? (uint8_t) (vhi >> 4) : (uint8_t) (vhi & 0x0fu);
            dst[idx] = (uint8_t) (lo | (hi << 4));
        } else {
            const size_t sidx = idx - (size_t) kCodes;
            const int cg = (int) (sidx / kLatent);
            const int r = (int) (sidx - (size_t) cg * kLatent);
            dst[idx] = src[(size_t) kCodes + (size_t) r * (kHidden / 32) + cg];
        }
    }
}

void mxfp4_permute_down_colmajor_dev(const uint8_t* src_w2, uint8_t* dst_w2, void* stream) {
    permute_down_colmajor_kernel<<<1024, 256, 0, (cudaStream_t) stream>>>(src_w2, dst_w2);
    check("mxfp4 permute down colmajor");
}

}  // namespace halo::models::mistral5::kernels
