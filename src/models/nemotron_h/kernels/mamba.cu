// src/models/nemotron_h/kernels/mamba.cu - Mamba2 steps of NemotronH-MoE: causal depthwise conv + SiLU, the selective
// scan with its state, and the gated grouped RMSNorm.
#include "halo/models/nemotron_h/kernels.hpp"

#include <cuda_runtime.h>

namespace halo::models::nemotron_h::k {
namespace {

__global__ void mamba_conv_kernel(float* __restrict__ proj, int T, int ld, const float* __restrict__ w,
                                  const float* __restrict__ bias, float* __restrict__ state) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= kSsmConvDim) return;
    const int C = kSsmConvDim;
    float h0 = state[0 * C + c], h1 = state[1 * C + c], h2 = state[2 * C + c];
    const float w0 = w[c * kSsmConv + 0], w1 = w[c * kSsmConv + 1], w2 = w[c * kSsmConv + 2], w3 = w[c * kSsmConv + 3];
    const float b = bias ? bias[c] : 0.0f;
    for (int t = 0; t < T; ++t) {
        float* row = proj + (size_t) t * ld + kSsmInner;
        const float cur = row[c];
        float v = fmaf(w3, cur, fmaf(w2, h2, fmaf(w1, h1, fmaf(w0, h0, b))));
        h0 = h1;
        h1 = h2;
        h2 = cur;
        row[c] = v / (1.0f + expf(-v));
    }
    state[0 * C + c] = h0;
    state[1 * C + c] = h1;
    state[2 * C + c] = h2;
}

__device__ float warp_sum(float v) {
    for (int off = 16; off; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__global__ void mamba_scan_kernel(const float* __restrict__ proj, int T, int ld, const float* __restrict__ a,
                                  const float* __restrict__ dt_bias, const float* __restrict__ d,
                                  float* __restrict__ state, float* __restrict__ y) {
    const int h = blockIdx.x / kSsmHeadDim;
    const int dim = blockIdx.x % kSsmHeadDim;
    const int lane = threadIdx.x;
    if (lane >= 32) return;
    const int group = h / (kSsmHeads / kSsmGroups);
    const float a_h = a[h];
    const float dtb_h = dt_bias[h];
    const float d_h = d[h];
    float st[4];
    float* sbase = state + ((size_t) h * kSsmHeadDim + dim) * kSsmState;
#pragma unroll
    for (int j = 0; j < 4; ++j) st[j] = sbase[lane + 32 * j];

    const int x_ch = kSsmInner + h * kSsmHeadDim + dim;   // x in the xBC region of a proj row
    const int b_off = 2 * kSsmInner + group * kSsmState;
    const int c_off = 2 * kSsmInner + kSsmGroups * kSsmState + group * kSsmState;
    for (int t = 0; t < T; ++t) {
        const float* prow = proj + (size_t) t * ld;
        const float z = prow[kSsmDtOff + h] + dtb_h;
        const float dt = z > 20.0f ? z : log1pf(expf(z));
        const float dA = expf(dt * a_h);
        const float xv = prow[x_ch];
        const float dtx = dt * xv;
        float partial = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int s = lane + 32 * j;
            const float sv = st[j] * dA + dtx * prow[b_off + s];
            st[j] = sv;
            partial = fmaf(prow[c_off + s], sv, partial);
        }
        partial = warp_sum(partial);
        if (lane == 0) y[(size_t) t * kSsmInner + h * kSsmHeadDim + dim] = fmaf(d_h, xv, partial);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) sbase[lane + 32 * j] = st[j];
}

__global__ void mamba_norm_kernel(float* __restrict__ y, const float* __restrict__ proj, int ld,
                                  const float* __restrict__ norm_w, int T) {
    const int row = blockIdx.x / kSsmGroups;
    const int g = blockIdx.x % kSsmGroups;
    if (row >= T) return;
    constexpr int GS = kSsmInner / kSsmGroups;   // 512
    constexpr int THREADS = 128;
    constexpr int PER = GS / THREADS;             // 4
    const int base = g * GS;
    const float* yrow = y + (size_t) row * kSsmInner + base;
    const float* prow = proj + (size_t) row * ld + base;
    float v[PER];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int i = threadIdx.x + k * THREADS;
        const float z = prow[i];
        const float gz = z / (1.0f + expf(-z));
        v[k] = yrow[i] * gz;
        ss = fmaf(v[k], v[k], ss);
    }
    __shared__ float red[THREADS / 32];
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = ss;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int k = 0; k < THREADS / 32; ++k) total += red[k];
    const float rms = rsqrtf(total / (float) GS + kEps);
    float* yrow_mut = y + (size_t) row * kSsmInner + base;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int i = threadIdx.x + k * THREADS;
        yrow_mut[i] = v[k] * rms * norm_w[base + i];
    }
}

}  // namespace

void mamba_conv(float* proj, int T, int ld, const float* conv_w, const float* conv_b, float* state, void* stream) {
    if (T <= 0) return;
    mamba_conv_kernel<<<(kSsmConvDim + 255) / 256, 256, 0, (cudaStream_t) stream>>>(proj, T, ld, conv_w, conv_b, state);
}

void mamba_scan(const float* proj, int T, int ld, const float* a, const float* dt_bias, const float* d, float* state,
                float* y, void* stream) {
    if (T <= 0) return;
    mamba_scan_kernel<<<kSsmHeads * kSsmHeadDim, 32, 0, (cudaStream_t) stream>>>(proj, T, ld, a, dt_bias, d, state, y);
}

void mamba_norm(float* y, const float* proj, int ld, const float* norm_w, int T, void* stream) {
    if (T <= 0) return;
    mamba_norm_kernel<<<(unsigned) (T * kSsmGroups), 128, 0, (cudaStream_t) stream>>>(y, proj, ld, norm_w, T);
}

}  // namespace halo::models::nemotron_h::k
