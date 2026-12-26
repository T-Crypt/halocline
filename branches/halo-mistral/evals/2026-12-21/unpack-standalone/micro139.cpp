// One token, ten different expert blobs. Rates count logical weight bytes, not DRAM traffic.
#include "halo/models/mistral5/kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <chrono>
#include <thread>
#include <vector>

namespace {
void check(cudaError_t rc) {
    if (rc == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(rc));
    std::exit(1);
}

template<class T> T* upload(const std::vector<T>& values) {
    T* p = nullptr;
    const size_t bytes = values.size() * sizeof(T);
    check(cudaMalloc(&p, bytes));
    check(cudaMemcpy(p, values.data(), bytes, cudaMemcpyHostToDevice));
    return p;
}

template<class F> void measure(const char* label, size_t bytes, F launch) {
    constexpr int reps = 64;
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    // Short bursts with a gap between them. Only the launches enter the event interval.
    for (int burst = 0; burst < 24; ++burst) {
        for (int i = 0; i < reps; ++i) launch();
        check(cudaDeviceSynchronize());
        std::this_thread::sleep_for(std::chrono::milliseconds(12));
    }
    for (int sample = 0; sample < 5; ++sample) {
        check(cudaEventRecord(start));
        for (int i = 0; i < reps; ++i) launch();
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        std::this_thread::sleep_for(std::chrono::milliseconds(12));
        float ms = 0;
        check(cudaEventElapsedTime(&ms, start, end));
        if (!std::isfinite(ms) || ms <= 0) std::exit(1);
        const double us = ms * 1000.0 / reps;
        std::printf("%s %d %zu %.6f %.6f\n", label, sample, bytes, us, bytes / (1000.0 * us));
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
}
}  // namespace

int main(int argc, char** argv) {
    using namespace halo::models::mistral5::kernels;
    if (argc != 2) return 2;
    constexpr int n = 10, latent = 768, hidden = 4096;
    constexpr size_t codes = latent * hidden / 2, half_blob = codes + codes / 16, blob = 2 * half_blob;
    static_assert(blob == 3342336);
    std::mt19937 rng(1419);
    std::vector<uint8_t> packed(n * blob);
    for (auto& v : packed) v = static_cast<uint8_t>(rng());
    for (size_t i = 0; i < packed.size(); i += half_blob)
        for (size_t j = codes; j < half_blob; ++j) packed[i + j] = 120 + rng() % 6;
    std::vector<float> input(latent);
    for (auto& v : input) v = (static_cast<int>(rng() % 257) - 128) / 128.0f;
    auto* data = upload(packed);
    std::vector<uint64_t> ptr(n);
    std::vector<int32_t> indices(n);
    for (int i = 0; i < n; ++i) {
        ptr[i] = reinterpret_cast<uint64_t>(data + i * blob);
        indices[i] = i;
    }
    auto* pointers = upload(ptr);
    auto* entries = upload(indices);
    auto* rows = upload(std::vector<int32_t>(n));
    auto* x = upload(input);
    auto* weights = upload(std::vector<float>(n, 0.1f));
    auto* h = upload(std::vector<float>(hidden * n));
    auto* partials = upload(std::vector<float>(latent * n));
    auto* solo = upload(std::vector<float>(latent));
    auto* combined = upload(std::vector<float>(latent));
    measure("ffn", n * blob, [&] {
        mxfp4_expert_ffn(reinterpret_cast<const uint8_t* const*>(pointers), n, x, weights, latent, hidden, h, solo, nullptr);
    });
    std::vector<float> before(hidden * n), after(before.size());
    check(cudaMemcpy(before.data(), h, before.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaMemset(h, 0, before.size() * sizeof(float)));
    measure("w1_group", n * half_blob, [&] {
        mxfp4_expert_w1_group(pointers, rows, 0, n, x, h, latent, hidden, nullptr);
    });
    measure("w2_group", n * half_blob, [&] {
        mxfp4_expert_w2_group(pointers, entries, 0, n, h, partials, latent, hidden, nullptr);
    });
    mxfp4_expert_combine(weights, partials, 1, n, latent, combined, nullptr);
    check(cudaMemcpy(after.data(), h, after.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<float> a(latent), b(latent);
    check(cudaMemcpy(a.data(), solo, latent * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(b.data(), combined, latent * sizeof(float), cudaMemcpyDeviceToHost));
    for (const auto* values : {&before, &a}) {
        if (!std::all_of(values->begin(), values->end(), [](float v) { return std::isfinite(v); }) ||
            std::none_of(values->begin(), values->end(), [](float v) { return v != 0; })) return 1;
    }
    if (std::memcmp(before.data(), after.data(), before.size() * sizeof(float)) ||
        std::memcmp(a.data(), b.data(), latent * sizeof(float))) return 1;
    FILE* out = std::fopen(argv[1], "wbx");
    if (!out || std::fwrite(before.data(), sizeof(float), before.size(), out) != before.size() ||
        std::fwrite(a.data(), sizeof(float), a.size(), out) != a.size() || std::fclose(out)) return 1;
    check(cudaFree(data));
    check(cudaFree(pointers));
    check(cudaFree(entries));
    check(cudaFree(rows));
    for (auto* p : {x, weights, h, partials, solo, combined}) check(cudaFree(p));
    return 0;
}
