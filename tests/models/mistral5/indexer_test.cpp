// tests/models/mistral5/indexer_test.cpp - GPU parity of the mistral5 indexer score and top-k kernels.
// Run on the card: mistral5_indexer_test.
#include "halo/models/mistral5/kernels.hpp"

#include "halo/kernels/bf16_bits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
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
float warp_sum_ref(const float* in) {
    float a[32];
    for (int i = 0; i < 32; ++i) a[i] = in[i];
    for (int off = 16; off > 0; off >>= 1) {
        float b[32];
        for (int l = 0; l < 32; ++l) b[l] = a[l] + ((l + off < 32) ? a[l + off] : 0.0f);
        for (int l = 0; l < 32; ++l) a[l] = b[l];
    }
    return a[0];
}
}  // namespace

int main() {
    using namespace halo::models::mistral5::kernels;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-2.f, 2.f);

    // scores: same geometry and four-head formula; compare to a CPU transcription.
    for (int n : {1, 3, 16, 17, 300}) {
        std::vector<float> q(4 * 128), w(4), scores((size_t) n);
        std::vector<uint16_t> kc((size_t) n * 128);
        for (float& v : q) v = dist(rng);
        for (float& v : w) v = dist(rng);
        for (uint16_t& v : kc) v = halo::kernels::bf16_from_f32(dist(rng));
        float *dq = nullptr, *dw = nullptr, *ds = nullptr;
        uint16_t* dk = nullptr;
        check(cudaMalloc((void**) &dq, q.size() * 4) == cudaSuccess, "malloc q");
        check(cudaMalloc((void**) &dw, w.size() * 4) == cudaSuccess, "malloc w");
        check(cudaMalloc((void**) &ds, scores.size() * 4) == cudaSuccess, "malloc scores");
        check(cudaMalloc((void**) &dk, kc.size() * 2) == cudaSuccess, "malloc kc");
        cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice);
        indexer_scores(dq, dw, 0.044194173824159216f, dk, n, 4, 128, ds, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(scores.data(), ds, scores.size() * 4, cudaMemcpyDeviceToHost);
        double max_err = 0.0;
        for (int s = 0; s < n; ++s) {
            float total = 0.f;
            for (int h = 0; h < 4; ++h) {
                float dot = 0.f;
                for (int seg = 0; seg < 4; ++seg) {
                    float prod[32];
                    for (int l = 0; l < 32; ++l) {
                        const int d = seg * 32 + l;
                        const float kv = halo::kernels::f32_from_bf16(kc[(size_t) s * 128 + d]);
                        prod[l] = q[(size_t) h * 128 + d] * kv;
                    }
                    dot += warp_sum_ref(prod);
                }
                total += std::max(dot, 0.f) * w[(size_t) h];
            }
            const float ref = total * 0.044194173824159216f;
            max_err = std::max(max_err, (double) std::fabs(ref - scores[(size_t) s]));
        }
        check(max_err < 1e-4, "indexer_scores parity");
        cudaFree(dq); cudaFree(dw); cudaFree(ds); cudaFree(dk);
    }

    {
        constexpr int rows = 7, width = 259, pitch = 277;
        std::vector<float> dots(rows * 4 * width), weights(rows * 4), got(rows * pitch, -777.f), expected = got;
        for (int i = 0; i < rows * 4; ++i) {
            weights[i] = (float) (i % 5 - 2);
            for (int j = 0; j < width; ++j) dots[i * width + j] = (float) ((i + j) % 17 - 8);
        }
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j <= width - rows + r; ++j) {
                float sum = 0.f;
                for (int h = 4 * r; h < 4 * r + 4; ++h)
                    sum += weights[h] * std::max(0.f, dots[h * width + j]);
                expected[r * pitch + j] = sum * 0.5f;
            }
        }
        float *dd = nullptr, *dw = nullptr, *ds = nullptr;
        if (cudaMalloc(&dd, dots.size() * 4) != cudaSuccess || cudaMalloc(&dw, weights.size() * 4) != cudaSuccess ||
            cudaMalloc(&ds, got.size() * 4) != cudaSuccess) return 1;
        check(cudaMemcpy(dd, dots.data(), dots.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess, "head dots");
        check(cudaMemcpy(dw, weights.data(), weights.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess, "head weights");
        check(cudaMemcpy(ds, got.data(), got.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess, "head sentinel");
        indexer_sum_heads(dd, dw, width, rows, 0.5f, ds, pitch, nullptr);
        check(cudaMemcpy(got.data(), ds, got.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "head result");
        check(got == expected, "tensor scores preserve head order, causal limit and pitch");
        cudaFree(ds); cudaFree(dw); cudaFree(dd);
    }

    // top-k: exact indices and order against score-desc, index-asc.
    for (int n : {1, 2, 17, 32, 33, 128, 512, 1023, 1024, 2047, 2048, 2049, 5000, 65536, 65537}) {
        std::vector<float> s((size_t) n);
        for (int i = 0; i < n; ++i) {
            const int kind = n == 65537 ? 1 : (int) (rng() % 4);
            if (kind == 0) s[(size_t) i] = (float) ((int) (rng() % 9) - 4);
            else if (kind == 1) s[(size_t) i] = (rng() & 1) ? 0.f : -0.f;
            else s[(size_t) i] = dist(rng);
        }
        std::vector<int32_t> ref((size_t) n);
        std::iota(ref.begin(), ref.end(), 0);
        std::sort(ref.begin(), ref.end(), [&](int32_t a, int32_t b) {
            if (s[(size_t) a] != s[(size_t) b]) return s[(size_t) a] > s[(size_t) b];
            return a < b;
        });
        const int k = 2048;
        const int kk = std::min(k, n);
        float* dsc = nullptr;
        int32_t* dout = nullptr;
        check(cudaMalloc((void**) &dsc, s.size() * 4) == cudaSuccess, "malloc scores");
        check(cudaMalloc((void**) &dout, (size_t) k * 4) == cudaSuccess, "malloc out");
        cudaMemcpy(dsc, s.data(), s.size() * 4, cudaMemcpyHostToDevice);
        cudaMemset(dout, 0xFF, (size_t) k * 4);
        indexer_topk(dsc, 1, 0, n, 0, k, dout, nullptr);
        cudaDeviceSynchronize();
        std::vector<int32_t> got((size_t) k, -1);
        cudaMemcpy(got.data(), dout, (size_t) k * 4, cudaMemcpyDeviceToHost);
        bool ok = true;
        for (int i = 0; i < kk; ++i) ok = ok && got[(size_t) i] == ref[(size_t) i];
        if (!ok) std::printf("FAIL top-k n=%d\n", n);
        if (!ok) ++failures;
        cudaFree(dsc);
        cudaFree(dout);
    }
    if (failures != 0) return 1;
    std::printf("all indexer parity tests passed\n");
    return 0;
}
