// src/models/mistral5/kernels/router.cu - the Mistral MoE router: sigmoid scores + score-space bias, top-10,
// renormalise, scale 3.16, all on the device.
#include "halo/models/mistral5/kernels.hpp"

#include "halo/log.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace halo::models::mistral5::kernels {
namespace {

// The old 46cb91a control binary's router used the host libm expf on this float:
//     1.0f / (1.0f + std::exp(-host_router_[e]))
// GCC resolves std::exp(float) to glibc expf and keeps the add and divide in float.  CUDA expf is
// not bit-identical to glibc expf, and a 1-ulp sigmoid change can flip greedy tokens on a near tie.
// This is glibc's sysdeps/ieee754/flt-32/e_expf.c with the table and polynomial, using explicit
// round-to-nearest double ops so no device FMA contraction changes its bits.  It matches glibc
// expf bit for bit on 2.2M tested inputs, including subnormals.
__device__ __constant__ uint64_t kExp2fTab[32] = {
    0x3ff0000000000000ULL, 0x3fefd9b0d3158574ULL, 0x3fefb5586cf9890fULL, 0x3fef9301d0125b51ULL,
    0x3fef72b83c7d517bULL, 0x3fef54873168b9aaULL, 0x3fef387a6e756238ULL, 0x3fef1e9df51fdee1ULL,
    0x3fef06fe0a31b715ULL, 0x3feef1a7373aa9cbULL, 0x3feedea64c123422ULL, 0x3feece086061892dULL,
    0x3feebfdad5362a27ULL, 0x3feeb42b569d4f82ULL, 0x3feeab07dd485429ULL, 0x3feea47eb03a5585ULL,
    0x3feea09e667f3bcdULL, 0x3fee9f75e8ec5f74ULL, 0x3feea11473eb0187ULL, 0x3feea589994cce13ULL,
    0x3feeace5422aa0dbULL, 0x3feeb737b0cdc5e5ULL, 0x3feec49182a3f090ULL, 0x3feed503b23e255dULL,
    0x3feee89f995ad3adULL, 0x3feeff76f2fb5e47ULL, 0x3fef199bdd85529cULL, 0x3fef3720dcef9069ULL,
    0x3fef5818dcfba487ULL, 0x3fef7c97337b9b5fULL, 0x3fefa4afa2a490daULL, 0x3fefd0765b6e4540ULL};

__device__ __forceinline__ float glibc_expf(float x, const uint64_t* tab) {
    const uint32_t bits = __float_as_uint(x);
    const uint32_t abstop = (bits >> 20) & 0x7ffu;
    if (abstop >= (__float_as_uint(88.0f) >> 20)) {
        if (bits == 0xff800000u) return 0.0f;                 // -inf
        if (abstop >= (__float_as_uint(INFINITY) >> 20)) return x + x;  // nan or +inf
        if (x > 0x1.62e42ep6f) return INFINITY;
        if (x < -0x1.9fe368p6f) return 0.0f;
    }
    const double shift = 0x1.8p+52;
    const double invln2n = 0x1.71547652b82fep+5;
    const double c0 = 0x1.c6af84b912394p-20;
    const double c1 = 0x1.ebfce50fac4f3p-13;
    const double c2 = 0x1.62e42ff0c52d6p-6;
    const double z = __dmul_rn(invln2n, (double) x);
    double kd = __dadd_rn(z, shift);
    const uint64_t ki = __double_as_longlong(kd);
    kd = __dadd_rn(kd, -shift);
    const double r = __dadd_rn(z, -kd);
    uint64_t t = tab[ki % 32];
    t += ki << 47;
    const double s = __longlong_as_double(t);
    const double zz = __dadd_rn(__dmul_rn(c0, r), c1);
    const double r2 = __dmul_rn(r, r);
    double y = __dadd_rn(__dmul_rn(c2, r), 1.0);
    y = __dadd_rn(__dmul_rn(zz, r2), y);
    y = __dmul_rn(y, s);
    return __double2float_rn(y);
}

inline void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        halo::log::error("halo mistral5", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

// The first 512 threads compute one sigmoid/key each; warp 0 then selects the
// k ranked experts without repeated block barriers. Lane l owns the contiguous
// expert range [16*l, 16*l+16), so the lowest lane and lowest slot reproduce the
// expert-ID tie break. Only the key includes the router bias. Scores are summed
// in rank order exactly as before.
template<int K>
__global__ void router_topk_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int n_expert,
                                   int count, int32_t* __restrict__ ids, float* __restrict__ weights) {
    const int k = K ? K : count;
    __shared__ unsigned s_keys[32][17];
    __shared__ float s_scores[512];
    __shared__ float s_sel[64];
    __shared__ uint64_t s_tab[32];
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (tid < 32) s_tab[tid] = kExp2fTab[tid];
    __syncthreads();
    float score = 0.f;
    unsigned key = 0;
    if (tid < n_expert) {
        score = 1.0f / (1.0f + glibc_expf(-logits[(size_t) row * n_expert + tid], s_tab));
        const float value = score + bias[tid];
        const unsigned bits = __float_as_uint(value == 0.f ? 0.f : value);
        key = (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u;
    }
    s_keys[tid / 16][tid % 16] = key;
    s_scores[tid] = score;
    __syncthreads();
    if (tid >= 32) return;
    const int lane = tid;
    unsigned lkey[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) lkey[j] = s_keys[lane][j];
    for (int rank = 0; rank < k; ++rank) {
        unsigned best = 0;
        int best_j = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (lkey[j] > best) best_j = j;
            best = max(best, lkey[j]);
        }
        const unsigned winner = __reduce_max_sync(0xffffffffu, best);
        const unsigned mask = __ballot_sync(0xffffffffu, best == winner);
        const int best_lane = __ffs(mask) - 1;
        // A dynamic subscript would spill the entire key array to local memory.
        const int clear = lane == best_lane ? best_j : -1;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if (j == clear) lkey[j] = 0;
        if (lane == best_lane) {
            const int expert = lane * 16 + best_j;
            ids[(size_t) row * k + rank] = expert;
            s_sel[rank] = s_scores[expert];
        }
    }
    __syncwarp();
    float sum = 0.f;
    for (int i = 0; i < k; ++i) sum += s_sel[i];
    for (int i = lane; i < k; i += 32) weights[(size_t) row * k + i] = s_sel[i] / sum * 3.16f;
}

}  // namespace

void router_topk(const float* logits, const float* bias, int n_rows, int n_expert, int k, int32_t* ids, float* weights,
                 void* stream) {
    if (n_rows <= 0 || n_expert <= 0 || n_expert > 512 || k <= 0 || k > n_expert || k > 64) {
        halo::log::error("halo mistral5", "router_topk: bad geometry rows=%d experts=%d k=%d", n_rows, n_expert, k);
        std::abort();
    }
    if (k == 10)
        router_topk_kernel<10><<<n_rows, 512, 0, (cudaStream_t) stream>>>(logits, bias, n_expert, k, ids, weights);
    else
        router_topk_kernel<0><<<n_rows, 512, 0, (cudaStream_t) stream>>>(logits, bias, n_expert, k, ids, weights);
    check("router_topk");
}

}  // namespace halo::models::mistral5::kernels
