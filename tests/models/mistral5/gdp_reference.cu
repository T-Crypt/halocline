// Independent scalar reference for the GDP window parity test.
#include "halo/kernels/bf16_bits.hpp"
#include "halo/log.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>

namespace halo::models::mistral5::kernels {
namespace {

__device__ __forceinline__ float bf_to_f(uint16_t h) { return ::halo::kernels::f32_from_bf16(h); }
inline void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        halo::log::error("halo mistral5", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float silence_sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }

// ---- GDP recurrence
__global__ void gdp_kernel(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                           const float* __restrict__ decay_logits, const float* __restrict__ beta_logits,
                           const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias, int heads, int kdim,
                           int vdim, int house, float* __restrict__ state, float* __restrict__ out) {
    // One block per head, 128 threads.
    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    __shared__ float qn[128];
    __shared__ float kn[3][128];
    __shared__ float red[4];
    __shared__ float gsh;
    __shared__ float betash[3];
    const int warp = tid >> 5, lane = tid & 31;

    auto block_sum = [&](float val) {
        val = warp_sum(val);
        if (lane == 0) red[warp] = val;
        __syncthreads();
        if (tid == 0) {
            float s = 0.f;
            for (int w = 0; w < 4; ++w) s += red[w];
            red[0] = s;
        }
        __syncthreads();
        const float r = red[0];
        __syncthreads();
        return r;
    };

    const float qv = (tid < kdim) ? q[h * kdim + tid] : 0.f;
    float qsq = block_sum(qv * qv);
    const float qscale = rsqrtf(qsq + 1e-6f) * rsqrtf((float) kdim);
    if (tid < kdim) qn[tid] = qv * qscale;

    for (int j = 0; j < house; ++j) {
        const float kv = (tid < kdim) ? k[(h * house + j) * kdim + tid] : 0.f;
        const float ksq = block_sum(kv * kv);
        if (tid < kdim) kn[j][tid] = kv * rsqrtf(ksq + 1e-6f);
    }

    if (tid == 0) {
        const float dl = decay_logits[h] + bf_to_f(dt_bias[h]);
        const float sp = dl > 20.f ? dl : log1pf(__expf(dl));
        gsh = -__expf(bf_to_f(a_log[h])) * sp;
        for (int j = 0; j < house; ++j) betash[j] = silence_sigmoid(beta_logits[h * house + j]);
    }
    __syncthreads();

    if (tid < vdim) {
        const int vi = tid;
        float* S = state + ((size_t) h * vdim + vi) * kdim;
        const float decay = __expf(gsh);
        for (int d = 0; d < kdim; ++d) S[d] *= decay;
        for (int j = 0; j < house; ++j) {
            float pred = 0.f;
            for (int d = 0; d < kdim; ++d) pred += S[d] * kn[j][d];
            const float vj = v[(h * house + j) * vdim + vi];
            const float delta = betash[j] * (vj - pred);
            for (int d = 0; d < kdim; ++d) S[d] += delta * kn[j][d];
        }
        float o = 0.f;
        for (int d = 0; d < kdim; ++d) o += S[d] * qn[d];
        out[h * vdim + vi] = o;
    }
}

}  // namespace

void reference_recurrence(const float* q, const float* k, const float* v, const float* decay_logits, const float* beta_logits,
                    const uint16_t* a_log, const uint16_t* dt_bias, int heads, int kdim, int vdim, int house, float* state,
                    float* out, void* stream) {
    if (kdim != 128 || vdim != 64 || house != 3) {
        halo::log::error("halo mistral5", "gdp_recurrence: unsupported geometry");
        std::abort();
    }
    gdp_kernel<<<heads, 128, 0, (cudaStream_t) stream>>>(q, k, v, decay_logits, beta_logits, a_log, dt_bias, heads, kdim, vdim,
                                                         house, state, out);
    check("gdp_recurrence");
}

}  // namespace halo::models::mistral5::kernels
