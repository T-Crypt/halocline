// tests/models/mistral5/router_test.cpp - GPU parity of mistral5 router_topk against the CPU reference.
#include "halo/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

int main() {
    using namespace halo::models::mistral5::kernels;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-6.f, 6.f);
    int failures = 0;
    for (int round = 0; round < 37; ++round) {
        const int rows = 1 + round % 4;
        const int n = round == 30 ? 19 : round == 31 ? 257 : 512;
        const int k = round == 30 ? n : round == 32 || round == 34 ? 64 : 10;
        std::vector<float> logits((size_t) rows * n), bias((size_t) n);
        for (float& v : bias) v = dist(rng) * 0.2f;
        for (float& v : logits) v = dist(rng);
        if (round == 0 || round == 31 || round == 34) {   // forced ties
            for (int e = 0; e < n; ++e) { logits[(size_t) e] = 0.f; bias[(size_t) e] = 0.f; }
        }
        if (round >= 35) {
            // Pick the last lane's keys in reverse, then force ties across 16-key boundaries.
            std::fill(logits.begin(), logits.end(), 0.f);
            for (int e = 0; e < n; ++e)
                bias[e] = round == 35 ? float(e - n) : (e % 16 == 0 || e % 16 == 15 ? -1.f : -2.f);
        }
        std::vector<int32_t> ref_ids((size_t) rows * k);
        std::vector<float> ref_w((size_t) rows * k);
        for (int r = 0; r < rows; ++r) {
            std::vector<int32_t> idx((size_t) n);
            std::iota(idx.begin(), idx.end(), 0);
            auto key = [&](int e) {
                const float sc = 1.0f / (1.0f + std::exp(-logits[(size_t) r * n + e]));
                return sc + bias[(size_t) e];
            };
            std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int c) {
                const float ka = key(a), kc = key(c);
                return ka != kc ? ka > kc : a < c;
            });
            float sum = 0.f;
            for (int i = 0; i < k; ++i) {
                ref_ids[(size_t) r * k + i] = idx[(size_t) i];
                ref_w[(size_t) r * k + i] = 1.0f / (1.0f + std::exp(-logits[(size_t) r * n + idx[(size_t) i]]));
                sum += ref_w[(size_t) r * k + i];
            }
            for (int i = 0; i < k; ++i) ref_w[(size_t) r * k + i] = ref_w[(size_t) r * k + i] / sum * 3.16f;
        }
        float *dl = nullptr, *db = nullptr, *dw = nullptr;
        int32_t* di = nullptr;
        if (cudaMalloc((void**) &dl, logits.size() * 4) != cudaSuccess || cudaMalloc((void**) &db, bias.size() * 4) != cudaSuccess ||
            cudaMalloc((void**) &dw, ref_w.size() * 4) != cudaSuccess || cudaMalloc((void**) &di, ref_ids.size() * 4) != cudaSuccess) {
            std::printf("FAIL cudaMalloc\n");
            return 1;
        }
        cudaMemcpy(dl, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(db, bias.data(), bias.size() * 4, cudaMemcpyHostToDevice);
        router_topk(dl, db, rows, n, k, di, dw, nullptr);
        cudaDeviceSynchronize();
        std::vector<int32_t> ids((size_t) rows * k);
        std::vector<float> w((size_t) rows * k);
        cudaMemcpy(ids.data(), di, ids.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(w.data(), dw, w.size() * 4, cudaMemcpyDeviceToHost);
        bool ok = ids == ref_ids;
        // Router weights must be bit-identical to the old host glibc expf + float add/div formula.
        for (size_t i = 0; i < w.size(); ++i) {
            uint32_t a = 0, b = 0;
            std::memcpy(&a, &w[i], 4);
            std::memcpy(&b, &ref_w[i], 4);
            ok = ok && a == b;
        }
        if (!ok) {
            std::printf("FAIL router round %d\n", round);
            ++failures;
        }
        cudaFree(dl); cudaFree(db); cudaFree(dw); cudaFree(di);
    }
    if (failures != 0) return 1;
    std::printf("all router parity tests passed\n");
    return 0;
}
