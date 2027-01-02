// src/models/mistral5/kernels/gdp_tc.cu - tensor-core WY DeltaProduct prompt scan.
#include "halo/models/mistral5/kernels.hpp"

#include "halo/log.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace halo::models::mistral5::kernels {
namespace {

constexpr int kGdpTcHeads = 24;
constexpr int kGdpTcK = 128;
constexpr int kGdpTcV = 64;
constexpr int kGdpTcN = 3;
constexpr int kGdpTcC = 16;
constexpr int kGdpTcM = kGdpTcC * kGdpTcN;
constexpr int kGdpTcVTile = 16;
constexpr int kGdpTcCWarps = 8;
constexpr int kGdpTcStages = 2;
constexpr int kGdpTcUtLd = 56;
constexpr int kGdpTcWallLd = 24;
constexpr int kGdpTcScratchChunks = 64;

inline void check_tc(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        halo::log::error("halo mistral5", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    uint32_t done = 0;
    while (!done) {
        asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(done)
                     : "r"(su32(b)), "r"(parity)
                     : "memory");
        if (!done) __nanosleep(32);
    }
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void consumer_sync() { asm volatile("bar.sync 1, 256;" ::: "memory"); }

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

template <typename QkT>
__device__ __forceinline__ uint4 load_qk8(const QkT* src) {
    if constexpr (std::is_same_v<QkT, uint16_t>) {
        return *reinterpret_cast<const uint4*>(src);
    } else {
        const float4 f0 = *reinterpret_cast<const float4*>(src);
        const float4 f1 = *reinterpret_cast<const float4*>(src + 4);
        return make_uint4(pack_bf16x2(f0.x, f0.y), pack_bf16x2(f0.z, f0.w), pack_bf16x2(f1.x, f1.y),
                          pack_bf16x2(f1.z, f1.w));
    }
}

__device__ __forceinline__ void mma_bf16(float d[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void ldsm_x4(uint32_t r[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(su32(p)));
}
__device__ __forceinline__ void ldsm_x2(uint32_t r[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(su32(p)));
}
__device__ __forceinline__ void ldsm_x2_trans(uint32_t r[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(su32(p)));
}

__device__ __forceinline__ int swz_bf16(int row, int col) { return col ^ ((row & 7) << 3); }

struct alignas(16) PackedPre {
    __nv_bfloat16 Q[kGdpTcC][kGdpTcK];
    __nv_bfloat16 K[kGdpTcM][kGdpTcK];
    __nv_bfloat16 Tinv[6][16][16];
    __nv_bfloat16 QK[kGdpTcC][kGdpTcM];
    float eg[kGdpTcC];
    float beta[kGdpTcM];
    float4 g_end;  // Stage B copies the entire final 16-byte vector with cp.async.
};
static_assert(sizeof(PackedPre) == 21264 && sizeof(PackedPre) % 16 == 0, "PackedPre must be 16B aligned");

struct StageASmem {
    alignas(16) __nv_bfloat16 Q[kGdpTcC][kGdpTcK];
    alignas(16) __nv_bfloat16 K[kGdpTcM][kGdpTcK];
    alignas(16) __nv_bfloat16 T[kGdpTcM][kGdpTcM];
    alignas(16) __nv_bfloat16 T2[3][16][16];
    alignas(16) __nv_bfloat16 QK[kGdpTcC][kGdpTcM];
    alignas(16) float dmat[kGdpTcC][kGdpTcC];
    float gam[kGdpTcC], eg[kGdpTcC], eg_end[kGdpTcC];
    float beta[kGdpTcM];
    int zcnt[kGdpTcC];
    float g_end;
};

template <typename QkT>
__global__ void __launch_bounds__(256)
gdp_tc_stage_a_kernel(const QkT* __restrict__ q, const QkT* __restrict__ k, const float* __restrict__ decay,
                      const float* __restrict__ beta_in, int rows, int n_chunks, PackedPre* __restrict__ pre) {
    __shared__ StageASmem sm;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, wl = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int idx = (int) blockIdx.x;
    const int ci = idx / kGdpTcHeads, h = idx % kGdpTcHeads;
    const int r0 = ci * kGdpTcC;
    const int bn = min(kGdpTcC, rows - r0);
    const int qcols = kGdpTcHeads * kGdpTcK;
    const int kcols = kGdpTcHeads * kGdpTcN * kGdpTcK;

    {
        const int rr = tid >> 4, cc = (tid & 15) << 3;
        uint4 qv = make_uint4(0, 0, 0, 0);
        if (rr < bn) {
            const QkT* src = q + (size_t) (r0 + rr) * qcols + (size_t) h * kGdpTcK + cc;
            qv = load_qk8(src);
        }
        *reinterpret_cast<uint4*>(&sm.Q[rr][swz_bf16(rr, cc)]) = qv;
#pragma unroll
        for (int b = 0; b < 3; ++b) {
            const int p = b * 16 + rr;
            const int tok = p / kGdpTcN, j = p % kGdpTcN;
            uint4 kv = make_uint4(0, 0, 0, 0);
            if (tok < bn) {
                const QkT* src =
                    k + (size_t) (r0 + tok) * kcols + ((size_t) h * kGdpTcN + j) * kGdpTcK + cc;
                kv = load_qk8(src);
            }
            *reinterpret_cast<uint4*>(&sm.K[p][swz_bf16(p, cc)]) = kv;
        }
    }

    if (wl == 0 && lane < kGdpTcC) {
        float gv = 1.0f, b0 = 0.f, b1 = 0.f, b2 = 0.f;
        if (lane < bn) {
            const int r = r0 + lane;
            gv = decay[(size_t) r * kGdpTcHeads + h];
            const float* bp = beta_in + (size_t) r * kGdpTcHeads * kGdpTcN + (size_t) h * kGdpTcN;
            b0 = bp[0];
            b1 = bp[1];
            b2 = bp[2];
        }
        const bool pos_g = (gv > 1e-30f);
        float lg = pos_g ? __logf(gv) : 0.f;
        int zc = pos_g ? 0 : 1;
#pragma unroll
        for (int off = 1; off < kGdpTcC; off <<= 1) {
            const float pl = __shfl_up_sync(0x0000ffffu, lg, off);
            const int pz = __shfl_up_sync(0x0000ffffu, zc, off);
            if (lane >= off) {
                lg += pl;
                zc += pz;
            }
        }
        const float g_last = __shfl_sync(0x0000ffffu, lg, kGdpTcC - 1);
        const int z_last = __shfl_sync(0x0000ffffu, zc, kGdpTcC - 1);
        sm.gam[lane] = lg;
        sm.zcnt[lane] = zc;
        sm.eg[lane] = (zc == 0) ? __expf(lg) : 0.f;
        sm.eg_end[lane] = (z_last == zc) ? __expf(g_last - lg) : 0.f;
        sm.beta[lane * kGdpTcN + 0] = b0;
        sm.beta[lane * kGdpTcN + 1] = b1;
        sm.beta[lane * kGdpTcN + 2] = b2;
        if (lane == kGdpTcC - 1) sm.g_end = (z_last == 0) ? __expf(g_last) : 0.f;
    }
    __syncthreads();
    {
        const int rr = tid >> 4, ss = tid & 15;
        sm.dmat[rr][ss] = (ss <= rr && sm.zcnt[rr] == sm.zcnt[ss]) ? __expf(sm.gam[rr] - sm.gam[ss]) : 0.f;
    }
    if (tid < 96) {
        const int blk = tid >> 5, rem = tid & 31;
        const int rb = (blk == 2) ? 16 : 0;
        const int cb = (blk == 0) ? 16 : 32;
        const int rr = rb + (rem >> 1), cc = cb + (rem & 1) * 8;
        *reinterpret_cast<uint4*>(&sm.T[rr][cc]) = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    auto do_kk = [&](int m0, int n0) {
        float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
        const int ar = m0 + (lane & 15), br = n0 + (lane & 7);
#pragma unroll
        for (int k0 = 0; k0 < kGdpTcK; k0 += 16) {
            uint32_t a[4], b0[2], b1[2];
            ldsm_x4(a, &sm.K[ar][swz_bf16(ar, k0 + ((lane >> 4) << 3))]);
            const int bc = k0 + (((lane >> 3) & 1) << 3);
            ldsm_x2(b0, &sm.K[br][swz_bf16(br, bc)]);
            ldsm_x2(b1, &sm.K[br + 8][swz_bf16(br + 8, bc)]);
            mma_bf16(d0, a, b0);
            mma_bf16(d1, a, b1);
        }
        const int r0_ = m0 + g, r1_ = m0 + g + 8;
        const int tr0 = r0_ / kGdpTcN, tr1 = r1_ / kGdpTcN;
        const float b0_ = sm.beta[r0_], b1_ = sm.beta[r1_];
        const int c00 = n0 + 2 * t, c01 = c00 + 1, c10 = c00 + 8, c11 = c00 + 9;
        *reinterpret_cast<__nv_bfloat162*>(&sm.T[r0_][c00]) = __floats2bfloat162_rn(
            (c00 < r0_) ? (-b0_ * sm.dmat[tr0][c00 / kGdpTcN] * d0[0]) : 0.f,
            (c01 < r0_) ? (-b0_ * sm.dmat[tr0][c01 / kGdpTcN] * d0[1]) : 0.f);
        *reinterpret_cast<__nv_bfloat162*>(&sm.T[r1_][c00]) = __floats2bfloat162_rn(
            (c00 < r1_) ? (-b1_ * sm.dmat[tr1][c00 / kGdpTcN] * d0[2]) : 0.f,
            (c01 < r1_) ? (-b1_ * sm.dmat[tr1][c01 / kGdpTcN] * d0[3]) : 0.f);
        *reinterpret_cast<__nv_bfloat162*>(&sm.T[r0_][c10]) = __floats2bfloat162_rn(
            (c10 < r0_) ? (-b0_ * sm.dmat[tr0][c10 / kGdpTcN] * d1[0]) : 0.f,
            (c11 < r0_) ? (-b0_ * sm.dmat[tr0][c11 / kGdpTcN] * d1[1]) : 0.f);
        *reinterpret_cast<__nv_bfloat162*>(&sm.T[r1_][c10]) = __floats2bfloat162_rn(
            (c10 < r1_) ? (-b1_ * sm.dmat[tr1][c10 / kGdpTcN] * d1[2]) : 0.f,
            (c11 < r1_) ? (-b1_ * sm.dmat[tr1][c11 / kGdpTcN] * d1[3]) : 0.f);
    };
    auto store_qk = [&](int n0, const float* d0, const float* d1) {
        const int c00 = n0 + 2 * t, c01 = c00 + 1, c10 = c00 + 8, c11 = c00 + 9;
        *reinterpret_cast<__nv_bfloat162*>(&sm.QK[g][c00]) = __floats2bfloat162_rn(
            (c00 < (g + 1) * kGdpTcN) ? (sm.dmat[g][c00 / kGdpTcN] * d0[0]) : 0.f,
            (c01 < (g + 1) * kGdpTcN) ? (sm.dmat[g][c01 / kGdpTcN] * d0[1]) : 0.f);
        *reinterpret_cast<__nv_bfloat162*>(&sm.QK[g + 8][c00]) = __floats2bfloat162_rn(
            (c00 < (g + 9) * kGdpTcN) ? (sm.dmat[g + 8][c00 / kGdpTcN] * d0[2]) : 0.f,
            (c01 < (g + 9) * kGdpTcN) ? (sm.dmat[g + 8][c01 / kGdpTcN] * d0[3]) : 0.f);
        *reinterpret_cast<__nv_bfloat162*>(&sm.QK[g][c10]) = __floats2bfloat162_rn(
            (c10 < (g + 1) * kGdpTcN) ? (sm.dmat[g][c10 / kGdpTcN] * d1[0]) : 0.f,
            (c11 < (g + 1) * kGdpTcN) ? (sm.dmat[g][c11 / kGdpTcN] * d1[1]) : 0.f);
        *reinterpret_cast<__nv_bfloat162*>(&sm.QK[g + 8][c10]) = __floats2bfloat162_rn(
            (c10 < (g + 9) * kGdpTcN) ? (sm.dmat[g + 8][c10 / kGdpTcN] * d1[2]) : 0.f,
            (c11 < (g + 9) * kGdpTcN) ? (sm.dmat[g + 8][c11 / kGdpTcN] * d1[3]) : 0.f);
    };
    auto do_qk = [&](int n0) {
        float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
        const int ar = lane & 15, br = n0 + (lane & 7);
#pragma unroll
        for (int k0 = 0; k0 < kGdpTcK; k0 += 16) {
            uint32_t a[4], b0[2], b1[2];
            ldsm_x4(a, &sm.Q[ar][swz_bf16(ar, k0 + ((lane >> 4) << 3))]);
            const int bc = k0 + (((lane >> 3) & 1) << 3);
            ldsm_x2(b0, &sm.K[br][swz_bf16(br, bc)]);
            ldsm_x2(b1, &sm.K[br + 8][swz_bf16(br + 8, bc)]);
            mma_bf16(d0, a, b0);
            mma_bf16(d1, a, b1);
        }
        store_qk(n0, d0, d1);
    };
    auto do_qk_pair = [&]() {
        float da0[4] = {0.f, 0.f, 0.f, 0.f}, da1[4] = {0.f, 0.f, 0.f, 0.f};
        float db0[4] = {0.f, 0.f, 0.f, 0.f}, db1[4] = {0.f, 0.f, 0.f, 0.f};
        const int ar = lane & 15, br0 = lane & 7, br1 = 16 + br0;
#pragma unroll
        for (int k0 = 0; k0 < kGdpTcK; k0 += 16) {
            uint32_t a[4], b00[2], b01[2], b10[2], b11[2];
            ldsm_x4(a, &sm.Q[ar][swz_bf16(ar, k0 + ((lane >> 4) << 3))]);
            const int bc = k0 + (((lane >> 3) & 1) << 3);
            ldsm_x2(b00, &sm.K[br0][swz_bf16(br0, bc)]);
            ldsm_x2(b01, &sm.K[br0 + 8][swz_bf16(br0 + 8, bc)]);
            ldsm_x2(b10, &sm.K[br1][swz_bf16(br1, bc)]);
            ldsm_x2(b11, &sm.K[br1 + 8][swz_bf16(br1 + 8, bc)]);
            mma_bf16(da0, a, b00);
            mma_bf16(da1, a, b01);
            mma_bf16(db0, a, b10);
            mma_bf16(db1, a, b11);
        }
        store_qk(0, da0, da1);
        store_qk(16, db0, db1);
    };
    switch (wl) {
        case 0: do_kk(0, 0); break;
        case 1: do_kk(16, 0); break;
        case 2: do_kk(16, 16); break;
        case 3: do_kk(32, 0); break;
        case 4: do_kk(32, 16); break;
        case 5: do_kk(32, 32); break;
        case 6: do_qk_pair(); break;
        case 7: do_qk(32); break;
    }
    __syncthreads();

    auto mm16x8 = [&](const __nv_bfloat16* A, int ldA, const __nv_bfloat16* B, int ldB, int half, float d[4]) {
        uint32_t a[4], b[2];
        ldsm_x4(a, A + (lane & 15) * ldA + ((lane >> 4) << 3));
        ldsm_x2_trans(b, B + (lane & 15) * ldB + half);
        mma_bf16(d, a, b);
    };
    auto st16x8 = [&](__nv_bfloat16* dst, int ld, int half, const float d[4]) {
        *reinterpret_cast<__nv_bfloat162*>(dst + g * ld + half + 2 * t) = __floats2bfloat162_rn(d[0], d[1]);
        *reinterpret_cast<__nv_bfloat162*>(dst + (g + 8) * ld + half + 2 * t) = __floats2bfloat162_rn(d[2], d[3]);
    };
    if (wl < 3 && lane < 16) {
        const int b0 = wl * 16;
        const int c = lane;
        float Lcol[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) Lcol[r] = (r == c) ? 1.0f : 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            if (r > c) {
                float s = 0.0f;
#pragma unroll
                for (int m = 0; m < 16; ++m)
                    if (m >= c && m < r) s += __bfloat162float(sm.T[b0 + r][b0 + m]) * Lcol[m];
                Lcol[r] = s;
            }
        }
        __syncwarp(0x0000ffffu);
#pragma unroll
        for (int r = 0; r < 16; ++r) sm.T[b0 + r][b0 + c] = __float2bfloat16_rn(Lcol[r]);
    }
    __syncthreads();

    if (wl < 6) {
        const int blk = wl >> 1, half = (wl & 1) * 8;
        const int rb = (blk == 0) ? 16 : 32;
        const int cb = (blk == 1) ? 16 : 0;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        mm16x8(&sm.T[rb][cb], kGdpTcM, &sm.T[cb][cb], kGdpTcM, half, d);
        st16x8(&sm.T2[blk][0][0], 16, half, d);
    }
    __syncthreads();
    if (wl < 4) {
        const int blk = wl >> 1, half = (wl & 1) * 8;
        const int rb = (blk == 0) ? 16 : 32;
        const int cb = (blk == 0) ? 0 : 16;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        mm16x8(&sm.T[rb][rb], kGdpTcM, &sm.T2[blk][0][0], 16, half, d);
        st16x8(&sm.T[rb][cb], kGdpTcM, half, d);
    }
    __syncthreads();
    if (wl < 2) {
        const int half = (wl & 1) * 8;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        mm16x8(&sm.T[32][32], kGdpTcM, &sm.T2[2][0][0], 16, half, d);
        mm16x8(&sm.T[32][16], kGdpTcM, &sm.T2[0][0][0], 16, half, d);
        st16x8(&sm.T[32][0], kGdpTcM, half, d);
    }
    __syncthreads();

    {
        __nv_bfloat16* Qtmp = &sm.T2[0][0][0];
        if (wl < 6) {
            const int blk = wl >> 1, half = (wl & 1) * 8;
            const int cb = blk * 16;
            float d[4] = {0.f, 0.f, 0.f, 0.f};
            for (int kb = cb; kb < kGdpTcM; kb += 16)
                mm16x8(&sm.QK[0][kb], kGdpTcM, &sm.T[kb][cb], kGdpTcM, half, d);
            st16x8(Qtmp + cb, kGdpTcM, half, d);
        }
        __syncthreads();
        if (tid < (kGdpTcC * kGdpTcM) / 8)
            reinterpret_cast<uint4*>(&sm.QK[0][0])[tid] =
                reinterpret_cast<const uint4*>(Qtmp)[tid];
        if (tid < kGdpTcM * 4) {
            const int r = tid >> 2, c0 = tid & 3;
            const float scale = sm.eg_end[r / kGdpTcN];
            for (int c = c0; c <= r; c += 4)
                sm.T[r][c] = __float2bfloat16_rn(__bfloat162float(sm.T[r][c]) * scale);
        }
    }
    __syncthreads();

    PackedPre& dst = pre[(size_t) h * n_chunks + ci];
    {
        uint4* dq = reinterpret_cast<uint4*>(dst.Q);
        const uint4* sq = reinterpret_cast<const uint4*>(sm.Q);
        for (int i = tid; i < (kGdpTcC * kGdpTcK) / 8; i += 256) dq[i] = sq[i];
        uint4* dk = reinterpret_cast<uint4*>(dst.K);
        const uint4* sk = reinterpret_cast<const uint4*>(sm.K);
        for (int i = tid; i < (kGdpTcM * kGdpTcK) / 8; i += 256) dk[i] = sk[i];
        if (tid < 6 * 32) {
            const int blk = tid >> 5, rem = tid & 31;
            const int rblk = (blk == 0) ? 0 : (blk <= 2 ? 16 : 32);
            const int cblk = (blk == 0 || blk == 1 || blk == 3) ? 0 : ((blk == 2 || blk == 4) ? 16 : 32);
            const int rr = rem >> 1, cc = (rem & 1) * 8;
            *reinterpret_cast<uint4*>(&dst.Tinv[blk][rr][cc]) =
                *reinterpret_cast<const uint4*>(&sm.T[rblk + rr][cblk + cc]);
        }
        uint4* dqk = reinterpret_cast<uint4*>(dst.QK);
        const uint4* sqk = reinterpret_cast<const uint4*>(sm.QK);
        for (int i = tid; i < (kGdpTcC * kGdpTcM) / 8; i += 256) dqk[i] = sqk[i];
        if (tid < kGdpTcC) dst.eg[tid] = sm.eg[tid];
        if (tid < kGdpTcM) dst.beta[tid] = sm.beta[tid];
        if (tid == 0) dst.g_end = make_float4(sm.g_end, 0.f, 0.f, 0.f);
    }
}

struct StageBStage {
    alignas(16) PackedPre pre;
    alignas(16) float V[kGdpTcM][kGdpTcVTile];
};

struct StageBWork {
    alignas(16) __nv_bfloat16 w_all[4][kGdpTcCWarps][16][kGdpTcWallLd];
    alignas(16) __nv_bfloat16 Rb[kGdpTcM][kGdpTcVTile];
    alignas(16) __nv_bfloat16 Ut[kGdpTcVTile][kGdpTcUtLd];
    alignas(16) float sq[kGdpTcC][kGdpTcVTile];
};

struct StageBSmem {
    alignas(16) StageBStage stg[kGdpTcStages];
    alignas(16) uint64_t full[kGdpTcStages];
    alignas(16) uint64_t empty[kGdpTcStages];
    alignas(16) StageBWork wk;
};

__global__ void __launch_bounds__((kGdpTcCWarps + 1) * 32, 1)
gdp_tc_stage_b_kernel(const PackedPre* __restrict__ pre, const float* __restrict__ v,
                      const float* __restrict__ state, float* __restrict__ state_out, int rows, int n_chunks,
                      float* __restrict__ out) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    StageBSmem& sm = *reinterpret_cast<StageBSmem*>(smem_raw);
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, wl = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    constexpr int v_ctas = kGdpTcV / kGdpTcVTile;
    const int h = (int) blockIdx.x / v_ctas;
    const int v0 = ((int) blockIdx.x % v_ctas) * kGdpTcVTile;

    if (tid == 0) {
        for (int i = 0; i < kGdpTcStages; ++i) {
            mbar_init(&sm.full[i], 1);
            mbar_init(&sm.empty[i], kGdpTcCWarps);
        }
    }
    __syncthreads();

    if (wl == kGdpTcCWarps) {
        const PackedPre* hp = pre + (size_t) h * n_chunks;
        for (int ci = 0; ci < n_chunks; ++ci) {
            const int sl = ci & 1;
            if (ci >= kGdpTcStages) {
                if (lane == 0) mbar_wait(&sm.empty[sl], ((ci / kGdpTcStages) - 1) & 1);
                __syncwarp();
            }
            const int r0 = ci * kGdpTcC;
            const int bn = min(kGdpTcC, rows - r0);
            uint4* dst = reinterpret_cast<uint4*>(&sm.stg[sl].pre);
            const uint4* src = reinterpret_cast<const uint4*>(hp + ci);
            constexpr int kPreVecs = (int) (sizeof(PackedPre) / 16);
            for (int i = lane; i < kPreVecs; i += 32) cp_async16(&dst[i], &src[i]);
            float* vdst = &sm.stg[sl].V[0][0];
            constexpr int kVVecs = kGdpTcM * kGdpTcVTile / 4;
            for (int i = lane; i < kVVecs; i += 32) {
                const int row = i / 4, col = (i % 4) * 4;
                const int r = row / kGdpTcN, j = row % kGdpTcN;
                if (r < bn) {
                    const float* vsrc = v + (size_t) (r0 + r) * kGdpTcHeads * kGdpTcN * kGdpTcV +
                                        ((size_t) h * kGdpTcN + j) * kGdpTcV + v0 + col;
                    cp_async16(&vdst[row * kGdpTcVTile + col], vsrc);
                } else {
                    *reinterpret_cast<float4*>(&vdst[row * kGdpTcVTile + col]) = make_float4(0, 0, 0, 0);
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __threadfence_block();
            __syncwarp();
            if (lane == 0) mbar_arrive(&sm.full[sl]);
        }
        return;
    }

    const int kw0 = wl * 16;
    const int br = lane & 7, bc = kw0 + (((lane >> 3) & 1) << 3);
    const int cube = tid >> 6, ctid = tid & 63, cvr = ctid >> 2, ct4 = (ctid & 3) << 2;
    float s0[4], s1[4];
    {
        const int sr0 = v0 + g, sr1 = v0 + g + 8;
        const float* sptr0 = state + ((size_t) h * kGdpTcV + sr0) * kGdpTcK + kw0 + 2 * t;
        const float* sptr1 = state + ((size_t) h * kGdpTcV + sr1) * kGdpTcK + kw0 + 2 * t;
        const float2 f00 = *reinterpret_cast<const float2*>(sptr0);
        const float2 f01 = *reinterpret_cast<const float2*>(sptr1);
        const float2 f10 = *reinterpret_cast<const float2*>(sptr0 + 8);
        const float2 f11 = *reinterpret_cast<const float2*>(sptr1 + 8);
        s0[0] = f00.x; s0[1] = f00.y; s0[2] = f01.x; s0[3] = f01.y;
        s1[0] = f10.x; s1[1] = f10.y; s1[2] = f11.x; s1[3] = f11.y;
    }

    auto mm16x8 = [&](const __nv_bfloat16* A, int ldA, const __nv_bfloat16* B, int ldB, int half, float d[4]) {
        uint32_t a[4], b[2];
        ldsm_x4(a, A + (lane & 15) * ldA + ((lane >> 4) << 3));
        ldsm_x2_trans(b, B + (lane & 15) * ldB + half);
        mma_bf16(d, a, b);
    };

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int sl = ci & 1;
        if (lane == 0) mbar_wait(&sm.full[sl], (ci / kGdpTcStages) & 1);
        __syncwarp();
        const int r0 = ci * kGdpTcC;
        const int bn = min(kGdpTcC, rows - r0);
        StageBStage& in = sm.stg[sl];
        StageBWork& wk = sm.wk;

        uint32_t s_hi[4];
        s_hi[0] = pack_bf16x2(s0[0], s0[1]);
        s_hi[1] = pack_bf16x2(s0[2], s0[3]);
        s_hi[2] = pack_bf16x2(s1[0], s1[1]);
        s_hi[3] = pack_bf16x2(s1[2], s1[3]);
        auto store_wall = [&](int slot, const float d0[4], const float d1[4]) {
            *reinterpret_cast<__nv_bfloat162*>(&wk.w_all[slot][wl][g][2 * t]) = __floats2bfloat162_rn(d0[0], d0[1]);
            *reinterpret_cast<__nv_bfloat162*>(&wk.w_all[slot][wl][g + 8][2 * t]) =
                __floats2bfloat162_rn(d0[2], d0[3]);
            *reinterpret_cast<__nv_bfloat162*>(&wk.w_all[slot][wl][g][8 + 2 * t]) =
                __floats2bfloat162_rn(d1[0], d1[1]);
            *reinterpret_cast<__nv_bfloat162*>(&wk.w_all[slot][wl][g + 8][8 + 2 * t]) =
                __floats2bfloat162_rn(d1[2], d1[3]);
        };
        {
            uint32_t b0[2], b1[2];
            auto run_one = [&](int slot, const __nv_bfloat16* mat, int r_off) {
                float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
                ldsm_x2(b0, mat + (r_off + br) * kGdpTcK + swz_bf16(r_off + br, bc));
                ldsm_x2(b1, mat + (r_off + br + 8) * kGdpTcK + swz_bf16(r_off + br + 8, bc));
                mma_bf16(d0, s_hi, b0);
                mma_bf16(d1, s_hi, b1);
                store_wall(slot, d0, d1);
            };
            run_one(0, &in.pre.Q[0][0], 0);
            run_one(1, &in.pre.K[0][0], 0);
            run_one(2, &in.pre.K[0][0], 16);
            run_one(3, &in.pre.K[0][0], 32);
        }
        consumer_sync();
        {
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int w = 0; w < kGdpTcCWarps; ++w) {
                const uint2 vv = *reinterpret_cast<const uint2*>(&wk.w_all[cube][w][cvr][ct4]);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));
                sum.x += f0.x; sum.y += f0.y; sum.z += f1.x; sum.w += f1.y;
            }
            if (cube == 0) {
                wk.sq[ct4 + 0][cvr] = in.pre.eg[ct4 + 0] * sum.x;
                wk.sq[ct4 + 1][cvr] = in.pre.eg[ct4 + 1] * sum.y;
                wk.sq[ct4 + 2][cvr] = in.pre.eg[ct4 + 2] * sum.z;
                wk.sq[ct4 + 3][cvr] = in.pre.eg[ct4 + 3] * sum.w;
            } else {
                const int pbase = (cube - 1) * 16 + ct4;
                const float* vp = &in.V[pbase][cvr];
                wk.Rb[pbase + 0][cvr] = __float2bfloat16_rn(
                    in.pre.beta[pbase + 0] * (vp[0 * kGdpTcVTile] - in.pre.eg[(pbase + 0) / kGdpTcN] * sum.x));
                wk.Rb[pbase + 1][cvr] = __float2bfloat16_rn(
                    in.pre.beta[pbase + 1] * (vp[1 * kGdpTcVTile] - in.pre.eg[(pbase + 1) / kGdpTcN] * sum.y));
                wk.Rb[pbase + 2][cvr] = __float2bfloat16_rn(
                    in.pre.beta[pbase + 2] * (vp[2 * kGdpTcVTile] - in.pre.eg[(pbase + 2) / kGdpTcN] * sum.z));
                wk.Rb[pbase + 3][cvr] = __float2bfloat16_rn(
                    in.pre.beta[pbase + 3] * (vp[3 * kGdpTcVTile] - in.pre.eg[(pbase + 3) / kGdpTcN] * sum.w));
            }
        }
        consumer_sync();

        if (wl < 6) {
            const int blk = wl >> 1, half = (wl & 1) * 8;
            const int rb = blk * 16;
            const int tb0 = (blk * (blk + 1)) >> 1;
            float d[4] = {0.f, 0.f, 0.f, 0.f};
            for (int cbi = 0; cbi <= blk; ++cbi)
                mm16x8(&in.pre.Tinv[tb0 + cbi][0][0], 16, &wk.Rb[cbi * 16][0], kGdpTcVTile, half, d);
            const int c0_ = half + 2 * t, c1_ = c0_ + 1;
            const int p0_ = rb + g, p1_ = rb + g + 8;
            wk.Ut[c0_][p0_] = __float2bfloat16_rn(d[0]);
            wk.Ut[c1_][p0_] = __float2bfloat16_rn(d[1]);
            wk.Ut[c0_][p1_] = __float2bfloat16_rn(d[2]);
            wk.Ut[c1_][p1_] = __float2bfloat16_rn(d[3]);
        } else {
            const int half = (wl - 6) * 8;
            float o[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int p0 = 0; p0 < kGdpTcM; p0 += 16)
                mm16x8(&in.pre.QK[0][p0], kGdpTcM, &wk.Rb[p0][0], kGdpTcVTile, half, o);
            if (out) {
                const int c0_ = half + 2 * t;
                if (g < bn) {
                    const float2 ov = make_float2(wk.sq[g][c0_] + o[0], wk.sq[g][c0_ + 1] + o[1]);
                    *reinterpret_cast<float2*>(&out[((size_t) (r0 + g) * kGdpTcHeads + h) * kGdpTcV + v0 + c0_]) =
                        ov;
                }
                if (g + 8 < bn) {
                    const float2 ov =
                        make_float2(wk.sq[g + 8][c0_] + o[2], wk.sq[g + 8][c0_ + 1] + o[3]);
                    *reinterpret_cast<float2*>(
                        &out[((size_t) (r0 + g + 8) * kGdpTcHeads + h) * kGdpTcV + v0 + c0_]) = ov;
                }
            }
        }
        consumer_sync();

        const float ge = in.pre.g_end.x;
        s0[0] *= ge; s0[1] *= ge; s0[2] *= ge; s0[3] *= ge;
        s1[0] *= ge; s1[1] *= ge; s1[2] *= ge; s1[3] *= ge;
#pragma unroll
        for (int s_ = 0; s_ < 3; ++s_) {
            uint32_t a[4], b0[2], b1[2];
            const int p0 = s_ * 16;
            ldsm_x4(a, &wk.Ut[lane & 15][p0 + ((lane >> 4) << 3)]);
            const int pr = p0 + (lane & 15);
            ldsm_x2_trans(b0, &in.pre.K[pr][swz_bf16(pr, kw0)]);
            ldsm_x2_trans(b1, &in.pre.K[pr][swz_bf16(pr, kw0 + 8)]);
            mma_bf16(s0, a, b0);
            mma_bf16(s1, a, b1);
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.empty[sl]);
        consumer_sync();
    }

    {
        const int sr0 = v0 + g, sr1 = v0 + g + 8;
        float* optr0 = state_out + ((size_t) h * kGdpTcV + sr0) * kGdpTcK + kw0 + 2 * t;
        float* optr1 = state_out + ((size_t) h * kGdpTcV + sr1) * kGdpTcK + kw0 + 2 * t;
        *reinterpret_cast<float2*>(optr0) = make_float2(s0[0], s0[1]);
        *reinterpret_cast<float2*>(optr1) = make_float2(s0[2], s0[3]);
        *reinterpret_cast<float2*>(optr0 + 8) = make_float2(s1[0], s1[1]);
        *reinterpret_cast<float2*>(optr1 + 8) = make_float2(s1[2], s1[3]);
    }
}

bool scan_tc_eligible(const void* q, const void* k, const float* v, const float* state, const float* state_out,
                      int rows, const float* out, const void* scratch) {
    if (rows < 64 || state == nullptr || state_out == nullptr || scratch == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(q) & 15) != 0 || (reinterpret_cast<uintptr_t>(k) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(v) & 15) != 0 || (reinterpret_cast<uintptr_t>(state) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(state_out) & 15) != 0 ||
        (out != nullptr && (reinterpret_cast<uintptr_t>(out) & 7) != 0) ||
        (reinterpret_cast<uintptr_t>(scratch) & 15) != 0)
        return false;
    const size_t bytes = gdp_scan_tc_scratch_bytes();
    const size_t chunk_row_bytes = (size_t) kGdpTcHeads * sizeof(PackedPre);
    const size_t max_chunks = bytes / chunk_row_bytes;
    const size_t strip_rows = std::min<size_t>((size_t) rows, max_chunks * (size_t) kGdpTcC);
    return strip_rows >= 64;
}

template <typename QkT>
bool gdp_scan_tc_run(const QkT* q, const QkT* k, const float* v, const float* decay, const float* beta,
                     float* state, float* state_out, int rows, float* out, void* scratch, void* stream) {
    if (!scan_tc_eligible(q, k, v, state, state_out, rows, out, scratch)) return false;
    const size_t bytes = gdp_scan_tc_scratch_bytes();
    const size_t chunk_row_bytes = (size_t) kGdpTcHeads * sizeof(PackedPre);
    const size_t max_chunks = bytes / chunk_row_bytes;
    const int strip_rows = (int) std::min<size_t>((size_t) rows, max_chunks * (size_t) kGdpTcC);
    PackedPre* ws = reinterpret_cast<PackedPre*>(scratch);

    const cudaStream_t st = (cudaStream_t) stream;
    constexpr size_t kSmemB = sizeof(StageBSmem);
    static_assert(kSmemB <= 101376, "StageBSmem exceeds dynamic shared memory cap");
    static std::atomic<int> set_smem[64];
    int dev = 0;
    cudaGetDevice(&dev);
    const bool cached = dev >= 0 && dev < 64;
    if (!cached || (int) kSmemB > set_smem[dev].load(std::memory_order_acquire)) {
        const cudaError_t e = cudaFuncSetAttribute(gdp_tc_stage_b_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                   (int) kSmemB);
        if (e != cudaSuccess) {
            halo::log::error("halo mistral5", "gdp_tc_stage_b smem: %s", cudaGetErrorString(e));
            std::abort();
        }
        if (cached) set_smem[dev].store((int) kSmemB, std::memory_order_release);
    }

    for (int r0 = 0; r0 < rows; r0 += strip_rows) {
        const int sn = std::min(strip_rows, rows - r0);
        const QkT* q_s = q + (size_t) r0 * kGdpTcHeads * kGdpTcK;
        const QkT* k_s = k + (size_t) r0 * kGdpTcHeads * kGdpTcN * kGdpTcK;
        const float* v_s = v + (size_t) r0 * kGdpTcHeads * kGdpTcN * kGdpTcV;
        const float* d_s = decay + (size_t) r0 * kGdpTcHeads;
        const float* b_s = beta + (size_t) r0 * kGdpTcHeads * kGdpTcN;
        const float* st_in = (r0 == 0) ? state : state_out;
        float* out_s = out ? out + (size_t) r0 * kGdpTcHeads * kGdpTcV : nullptr;
        const int n_chunks = (sn + kGdpTcC - 1) / kGdpTcC;
        gdp_tc_stage_a_kernel<QkT><<<dim3((unsigned) (kGdpTcHeads * n_chunks)), 256, 0, st>>>(
            q_s, k_s, d_s, b_s, sn, n_chunks, ws);
        check_tc("gdp_tc_stage_a");
        gdp_tc_stage_b_kernel<<<dim3((unsigned) (kGdpTcHeads * (kGdpTcV / kGdpTcVTile))), (kGdpTcCWarps + 1) * 32,
                                kSmemB, st>>>(ws, v_s, st_in, state_out, sn, n_chunks, out_s);
        check_tc("gdp_tc_stage_b");
    }
    return true;
}

}  // namespace

size_t gdp_scan_tc_scratch_bytes() {
    return (size_t) kGdpTcScratchChunks * (size_t) kGdpTcHeads * sizeof(PackedPre);
}

bool gdp_scan_tc_eligible(const void* q, const void* k, const float* v, const float* state, const float* state_out,
                          int rows, const float* out, const void* scratch) {
    return scan_tc_eligible(q, k, v, state, state_out, rows, out, scratch);
}

bool gdp_scan_tc(const float* q, const float* k, const float* v, const float* decay, const float* beta,
                 float* state, float* state_out, int rows, float* out, void* scratch, void* stream) {
    return gdp_scan_tc_run(q, k, v, decay, beta, state, state_out, rows, out, scratch, stream);
}

bool gdp_scan_tc_bf16(const uint16_t* q, const uint16_t* k, const float* v, const float* decay, const float* beta,
                      float* state, float* state_out, int rows, float* out, void* scratch, void* stream) {
    return gdp_scan_tc_run(q, k, v, decay, beta, state, state_out, rows, out, scratch, stream);
}

}  // namespace halo::models::mistral5::kernels
