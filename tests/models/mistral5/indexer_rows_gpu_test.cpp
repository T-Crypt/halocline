// tests/models/mistral5/indexer_rows_gpu_test.cpp - GPU parity of the multi-row indexer scorer against the shipped
// single-row kernel: every valid score bit for bit, untouched space beyond each row's causal length, identical
// top-k output through tie duplicates, and partial tiles. Run on the card: mistral5_indexer_rows_gpu_test.
#include "halo/models/mistral5/kernels.hpp"

#include "halo/kernels/bf16_bits.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
bool same_bits(float a, float b) {
    uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}
constexpr float kSentinel = 12345.678f;
constexpr int kStride = 1024;  // the scores_ row pitch the engine uses (max_ctx_)
}  // namespace

int main() {
    using namespace halo::models::mistral5::kernels;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-2.f, 2.f);

    // rows {1,2,5,8}, causal starts {1,17,300}, strides {1,2}: against per-row indexer_scores, bit for bit.
    for (int rows : {1, 2, 5, 8})
        for (int n_base : {1, 17, 300})
            for (int n_inc : {1, 2}) {
                const int n_max = n_base + (rows - 1) * n_inc;
                std::vector<float> q((size_t) rows * 512), w((size_t) rows * 4);
                std::vector<uint16_t> kc((size_t) n_max * 128);
                for (float& v : q) v = dist(rng);
                for (float& v : w) v = dist(rng);
                for (uint16_t& v : kc) v = halo::kernels::bf16_from_f32(dist(rng));
                float *dq = nullptr, *dw = nullptr, *dref = nullptr, *drows = nullptr;
                uint16_t* dk = nullptr;
                const size_t score_bytes = (size_t) rows * kStride * 4;
                check(cudaMalloc((void**) &dq, q.size() * 4) == cudaSuccess, "malloc q");
                check(cudaMalloc((void**) &dw, w.size() * 4) == cudaSuccess, "malloc w");
                check(cudaMalloc((void**) &dref, score_bytes) == cudaSuccess, "malloc ref");
                check(cudaMalloc((void**) &drows, score_bytes) == cudaSuccess, "malloc rows");
                check(cudaMalloc((void**) &dk, kc.size() * 2) == cudaSuccess, "malloc kc");
                cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(dk, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice);
                std::vector<float> pre((size_t) rows * kStride, kSentinel);
                cudaMemcpy(dref, pre.data(), score_bytes, cudaMemcpyHostToDevice);
                cudaMemcpy(drows, pre.data(), score_bytes, cudaMemcpyHostToDevice);
                for (int r = 0; r < rows; ++r)
                    indexer_scores(dq + (size_t) r * 512, dw + (size_t) r * 4, 0.044194173824159216f, dk,
                                   n_base + r * n_inc, 4, 128, dref + (size_t) r * kStride, nullptr);
                indexer_scores_rows(dq, dw, 512, 4, 0.044194173824159216f, dk, n_base, n_inc, rows, 4, 128, drows,
                                    kStride, nullptr);
                cudaDeviceSynchronize();
                std::vector<float> ref((size_t) rows * kStride), got((size_t) rows * kStride);
                cudaMemcpy(ref.data(), dref, score_bytes, cudaMemcpyDeviceToHost);
                cudaMemcpy(got.data(), drows, score_bytes, cudaMemcpyDeviceToHost);
                bool ok_written = true, ok_space = true;
                for (int r = 0; r < rows; ++r)
                    for (int s = 0; s < kStride; ++s) {
                        const float a = ref[(size_t) r * kStride + s], b = got[(size_t) r * kStride + s];
                        if (s < n_base + r * n_inc) {
                            if (!same_bits(a, b)) ok_written = false;
                        } else if (!same_bits(b, kSentinel))
                            ok_space = false;
                    }
                check(ok_written, "indexer_scores_rows equals per-row indexer_scores bit for bit");
                check(ok_space, "indexer_scores_rows writes nothing beyond each row's causal length");
                cudaFree(dq); cudaFree(dw); cudaFree(dref); cudaFree(drows); cudaFree(dk);
            }

    // ties and large finite keys: duplicated key vectors tie exactly, huge-but-finite bf16 keys stay deterministic;
    // identical score bits must reach the unchanged top-k through identical ordered indices.
    {
        const int rows = 6, n_base = 40, n_inc = 3;
        const int n_max = n_base + (rows - 1) * n_inc;
        std::vector<float> q((size_t) rows * 512), w((size_t) rows * 4);
        std::vector<uint16_t> kc((size_t) n_max * 128);
        for (float& v : q) v = dist(rng);
        for (float& v : w) v = dist(rng);
        for (uint16_t& v : kc) v = halo::kernels::bf16_from_f32(dist(rng));
        for (int d = 0; d < 128; ++d) {  // two positions with identical keys tie at any weight
            kc[(size_t) 7 * 128 + d] = kc[(size_t) 19 * 128 + d];
            kc[(size_t) 8 * 128 + d] = halo::kernels::bf16_from_f32(3.3895313892515355e+38f);   // bf16 max finite
            kc[(size_t) 9 * 128 + d] = halo::kernels::bf16_from_f32(-3.3895313892515355e+38f);
        }
        float *dq = nullptr, *dw = nullptr, *dref = nullptr, *drows = nullptr;
        uint16_t* dk = nullptr;
        int32_t *dref_idx = nullptr, *drows_idx = nullptr;
        const int k = 16;  // power of two, as the engine requires
        const size_t score_bytes = (size_t) rows * kStride * 4;
        check(cudaMalloc((void**) &dq, q.size() * 4) == cudaSuccess, "tie malloc q");
        check(cudaMalloc((void**) &dw, w.size() * 4) == cudaSuccess, "tie malloc w");
        check(cudaMalloc((void**) &dref, score_bytes) == cudaSuccess, "tie malloc ref");
        check(cudaMalloc((void**) &drows, score_bytes) == cudaSuccess, "tie malloc rows");
        check(cudaMalloc((void**) &dk, kc.size() * 2) == cudaSuccess, "tie malloc kc");
        check(cudaMalloc((void**) &dref_idx, (size_t) rows * k * 4) == cudaSuccess, "tie malloc ref idx");
        check(cudaMalloc((void**) &drows_idx, (size_t) rows * k * 4) == cudaSuccess, "tie malloc rows idx");
        cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice);
        for (int r = 0; r < rows; ++r)
            indexer_scores(dq + (size_t) r * 512, dw + (size_t) r * 4, 0.044194173824159216f, dk, n_base + r * n_inc,
                           4, 128, dref + (size_t) r * kStride, nullptr);
        indexer_scores_rows(dq, dw, 512, 4, 0.044194173824159216f, dk, n_base, n_inc, rows, 4, 128, drows, kStride,
                            nullptr);
        indexer_topk(dref, rows, kStride, n_base, n_inc, k, dref_idx, nullptr);
        indexer_topk(drows, rows, kStride, n_base, n_inc, k, drows_idx, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> ref((size_t) rows * kStride), got((size_t) rows * kStride);
        std::vector<int32_t> ref_idx((size_t) rows * k), rows_idx((size_t) rows * k);
        cudaMemcpy(ref.data(), dref, score_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(got.data(), drows, score_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(ref_idx.data(), dref_idx, (size_t) rows * k * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(rows_idx.data(), drows_idx, (size_t) rows * k * 4, cudaMemcpyDeviceToHost);
        bool ok_bits = true;
        for (int r = 0; r < rows && ok_bits; ++r)
            for (int s = 0; s < n_base + r * n_inc; ++s)
                if (!same_bits(ref[(size_t) r * kStride + s], got[(size_t) r * kStride + s])) {
                    ok_bits = false;
                    break;
                }
        check(ok_bits, "tie and extreme-key scores bit for bit over every valid position");
        check(ref_idx == rows_idx, "tie and extreme keys: identical ordered indices through the unchanged top-k");
        cudaFree(dq); cudaFree(dw); cudaFree(dref); cudaFree(drows); cudaFree(dk); cudaFree(dref_idx);
        cudaFree(drows_idx);
    }

    std::printf("%s: %d failures\n", failures ? "FAIL" : "OK", failures);
    return failures ? 1 : 0;
}
