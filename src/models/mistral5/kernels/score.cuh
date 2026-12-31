#pragma once

#include <cuda_runtime.h>

namespace halo::models::mistral5::kernels {

constexpr int kScoreLanes = 8;
constexpr int kScoreThreads = 256;
constexpr int kScorePositions = kScoreThreads / kScoreLanes;

struct ScoreKey {
    float kv[128 / kScoreLanes];

    template <class T, class Convert>
    __device__ ScoreKey(const T* key, Convert convert) {
#pragma unroll
        for (int j = 0; j < 128 / kScoreLanes; ++j)
            kv[j] = convert(key[j * kScoreLanes + threadIdx.x % kScoreLanes]);
    }

    // The first two stages of the 32-lane tree are local. Keep each product separately rounded.
    __device__ __forceinline__ float score(const float* q, const float* weights, int heads, float key_scale) const {
        const unsigned mask = 0xffu << (threadIdx.x & 24);
        const int lane = threadIdx.x % kScoreLanes;
        float total = 0.f;
        for (int h = 0; h < heads; ++h) {
            float dot = 0.f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float* x = q + h * 128 + w * 32 + lane;
                const float a = __fmul_rn(x[0], kv[4*w]) + __fmul_rn(x[16], kv[4*w+2]);
                const float b = __fmul_rn(x[8], kv[4*w+1]) + __fmul_rn(x[24], kv[4*w+3]);
                float part = a + b;
#pragma unroll
                for (int off = kScoreLanes / 2; off; off >>= 1)
                    part += __shfl_down_sync(mask, part, off, kScoreLanes);
                dot += part;
            }
            total += fmaxf(dot * key_scale, 0.f) * weights[h];
        }
        return total;
    }
};

}  // namespace halo::models::mistral5::kernels
