// prefill_route_count_test - the routed-entry histogram kernel against a plain host count, on random routing at the
// model's geometry (512 experts, 10 per token) for chunk widths from one token to a full prompt chunk, with ids outside
// [0, n_expert) mixed in (skipped).  Counts are integers, so the match is exact, and a layer's counts accumulate across
// chunks.  Prints the kernel's time and the id bytes read per second.  Exit 77 without a CUDA device.
#include "halo/models/qwen4exp/prefill/kernels.hpp"
#include "models/qwen4exp/meta.hpp"
#include "models/qwen4exp/prefill/common.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "route: %s\n", cudaGetErrorString(e));
        std::exit(2);
    }
}

int check_route(int E, bool a3b) {
    auto g = a3b ? halo::models::qwen4exp::a3b_geometry() : halo::core::ModelGeometry{};
    g.n_expert = E;
    halo::prefill::detail::set_dims(g);
    const int K = (int) g.n_expert_used;
    constexpr int T = 9, capacity = T * 10 + 1;  // contain a wrong top-10 dispatch and check the entire tail
    if (K != (a3b ? 8 : 10) || E < K) return 1;
    std::vector<float> logits(T * E, 0.0f);
    auto winner = [E](int t) { return E - 1 - (3 * t) % E; };
    for (int t = 0; t < T; ++t) logits[t * E + winner(t)] = 1.0f;
    std::vector<int32_t> ids(capacity, -1);
    std::vector<float> weights(capacity, -1.0f);
    float *d_logits = nullptr, *d_weights = nullptr;
    int32_t* d_ids = nullptr;
    check(cudaMalloc(&d_logits, logits.size() * sizeof(float)));
    check(cudaMalloc(&d_ids, ids.size() * sizeof(int32_t)));
    check(cudaMalloc(&d_weights, weights.size() * sizeof(float)));
    check(cudaMemcpy(d_logits, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_weights, weights.data(), weights.size() * sizeof(float), cudaMemcpyHostToDevice));
    halo::prefill::route(d_logits, d_ids, d_weights, T, E, nullptr);
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(ids.data(), d_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(weights.data(), d_weights, weights.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaFree(d_logits));
    check(cudaFree(d_ids));
    check(cudaFree(d_weights));

    // The winner has mass exp(1). All other experts tie at unit mass, ordered by increasing ID.
    int errors = 0;
    const double mass = std::exp(1.0);
    for (int t = 0; t < T; ++t) {
        const int top = winner(t);
        for (int r = 0; r < K; ++r) {
            const int i = t * K + r;
            const int id = r == 0 ? top : r - (r <= top);
            const double weight = (r == 0 ? mass : 1.0) / (mass + K - 1);
            errors += ids[i] != id || !(std::abs(weights[i] - weight) <= 1e-5);
        }
    }
    for (int i = T * K; i < capacity; ++i) errors += ids[i] != -1 || weights[i] != -1.0f;
    std::printf("route E=%d K=%d errors=%d\n", E, K, errors);
    return errors;
}
}  // namespace

int main() {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) return 77;
    constexpr int NE = 512, K = 10;
    std::mt19937 rng(11);
    std::uniform_int_distribution<int> id(-2, NE + 1);
    int bad = 0;
    constexpr struct { int experts; bool a3b; } shapes[] = {
        {256, true}, {127, true}, {8, true}, {256, false}, {10, false}, {512, false},
    };
    for (const auto& [experts, a3b] : shapes) bad += check_route(experts, a3b);
    int32_t* d_ids = nullptr;
    uint32_t* d_hist = nullptr;
    cudaMalloc((void**) &d_ids, 8192 * K * 4);
    cudaMalloc((void**) &d_hist, NE * 4);
    cudaMemset(d_hist, 0, NE * 4);
    std::vector<uint32_t> want(NE, 0), got(NE);
    for (int T : {1, 2, 7, 64, 255, 256, 1024, 4096, 8192}) {
        std::vector<int32_t> ids((size_t) T * K);
        for (auto& v : ids) v = id(rng);
        for (int32_t v : ids)
            if (v >= 0 && v < NE) ++want[(size_t) v];
        cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
        halo::prefill::route_count(d_ids, (int64_t) T * K, d_hist, NE, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(got.data(), d_hist, NE * 4, cudaMemcpyDeviceToHost);
        int diff = 0;
        for (int e = 0; e < NE; ++e) diff += got[(size_t) e] != want[(size_t) e];
        std::printf("route_count T=%d: %d of %d counts differ\n", T, diff, NE);
        bad += diff;
    }
    const int R = 2000, T = 1024;
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < R; ++i) halo::prefill::route_count(d_ids, (int64_t) T * K, d_hist, NE, nullptr);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    const double us = 1000.0 * ms / R;
    std::printf("route_count microbench T=%d: %.2f us per call, %.1f GB/s of ids\n", T, us, (double) T * K * 4 / (us * 1e3));
    cudaFree(d_ids);
    cudaFree(d_hist);
    return bad != 0 ? 1 : 0;
}
