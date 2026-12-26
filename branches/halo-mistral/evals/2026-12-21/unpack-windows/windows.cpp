#include "halo/models/mistral5/kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
void check(cudaError_t rc) {
    if (rc == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(rc));
    std::exit(2);
}

template<class T> T* upload(const std::vector<T>& v) {
    T* p = nullptr;
    check(cudaMalloc(&p, v.size() * sizeof(T)));
    check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

void equal(const float* got, const float* want, size_t n, const char* label, int width, int pos) {
    if (!std::memcmp(got, want, n * sizeof(float))) return;
    std::fprintf(stderr, "FAIL %s width %d position %d\n", label, width, pos);
    std::exit(1);
}
}  // namespace

int main(int argc, char** argv) {
    using namespace halo::models::mistral5::kernels;
    if (argc != 2) return 2;
    constexpr int n = 10, latent = 768, hidden = 4096, max_rows = 16;
    constexpr size_t codes = latent * hidden / 2, half_blob = codes + codes / 16, blob = 2 * half_blob;
    constexpr size_t stride = n * hidden + latent;
    std::vector<float> frozen(stride);
    FILE* file = std::fopen(argv[1], "rb");
    if (!file || std::fread(frozen.data(), sizeof(float), stride, file) != stride ||
        std::fgetc(file) != EOF || std::ferror(file) || std::fclose(file)) return 2;
    std::mt19937 rng(1419);
    std::vector<uint8_t> packed(n * blob);
    for (auto& v : packed) v = static_cast<uint8_t>(rng());
    for (size_t i = 0; i < packed.size(); i += half_blob)
        for (size_t j = codes; j < half_blob; ++j) packed[i + j] = 120 + rng() % 6;
    std::vector<float> input(max_rows * latent);
    for (auto& v : input) v = (static_cast<int>(rng() % 257) - 128) / 128.0f;
    auto* data = upload(packed);
    std::vector<uint64_t> ptr(n);
    for (int i = 0; i < n; ++i) ptr[i] = reinterpret_cast<uint64_t>(data + i * blob);
    auto* single = upload(ptr);
    auto* x = upload(input);
    auto* weights = upload(std::vector<float>(max_rows * n, 0.1f));
    auto* h = upload(std::vector<float>(max_rows * n * hidden));
    auto* partials = upload(std::vector<float>(max_rows * n * latent));
    auto* out = upload(std::vector<float>(max_rows * latent));
    std::vector<float> solo(max_rows * stride);
    for (int r = 0; r < max_rows; ++r) {
        mxfp4_expert_ffn(reinterpret_cast<const uint8_t* const*>(single), n, x + r * latent, weights,
                         latent, hidden, h, out, nullptr);
        float* row = solo.data() + r * stride;
        check(cudaMemcpy(row, h, n * hidden * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(row + n * hidden, out, latent * sizeof(float), cudaMemcpyDeviceToHost));
        if (!std::all_of(row, row + stride, [](float v) { return std::isfinite(v); })) return 1;
        if (r && !std::memcmp(row, frozen.data(), stride * sizeof(float))) return 1;
    }
    equal(solo.data(), frozen.data(), stride, "frozen", 1, 0);
    std::printf("single: %zu frozen floats matched\n", stride);
    std::vector<float> batch(input.size()), act(max_rows * n * hidden), result(input.size());
    for (int width : {1, 2, 3, 4, 5, 6, 7, 8, 9, max_rows}) {
        std::vector<uint64_t> grouped;
        std::vector<int32_t> rows, entries;
        for (int expert = 0; expert < n; ++expert) {
            for (int r = 0; r < width; ++r) {
                grouped.push_back(ptr[expert]);
                rows.push_back(r);
                entries.push_back(r * n + expert);
            }
        }
        auto* pointers = upload(grouped);
        auto* row_ids = upload(rows);
        auto* entry_ids = upload(entries);
        for (int pos = 0; pos < width; ++pos) {
            auto index = [=](int r) { return (r + width - pos) % width; };
            for (int r = 0; r < width; ++r)
                std::copy_n(input.data() + index(r) * latent, latent, batch.data() + r * latent);
            check(cudaMemcpy(x, batch.data(), width * latent * sizeof(float), cudaMemcpyHostToDevice));
            check(cudaMemset(h, 0xff, width * n * hidden * sizeof(float)));
            check(cudaMemset(partials, 0xff, width * n * latent * sizeof(float)));
            check(cudaMemset(out, 0xff, width * latent * sizeof(float)));
            mxfp4_expert_w1_group(pointers, row_ids, 0, width * n, x, h, latent, hidden, nullptr);
            mxfp4_expert_w2_group(pointers, entry_ids, 0, width * n, h, partials, latent, hidden, nullptr);
            mxfp4_expert_combine(weights, partials, width, n, latent, out, nullptr);
            check(cudaMemcpy(act.data(), h, width * n * hidden * sizeof(float), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(result.data(), out, width * latent * sizeof(float), cudaMemcpyDeviceToHost));
            for (int r = 0; r < width; ++r) {
                const float* want = solo.data() + index(r) * stride;
                for (int e = 0; e < n; ++e)
                    equal(act.data() + (e * width + r) * hidden, want + e * hidden, hidden, "W1", width, r);
                equal(result.data() + r * latent, want + n * hidden, latent, "combined", width, r);
            }
        }
        std::printf("width %d: %d rotations, %d rows matched W1 and combined\n", width, width, width * width);
        check(cudaFree(pointers));
        check(cudaFree(row_ids));
        check(cudaFree(entry_ids));
    }
    check(cudaFree(data));
    check(cudaFree(single));
    for (auto* p : {x, weights, h, partials, out}) check(cudaFree(p));
}
