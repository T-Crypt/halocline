// tests/models/mistral5/wide_rows_gpu_test.cpp - the row-batched wide residual kernels (WIDE-ROWS.md)
// against the frozen per-row kernels on the device, bitwise. The per-row wrappers stay exported exactly
// for this comparison. Also pins that cached gate factors drive the batched kernels to the bits the
// per-row kernels compute from the logits. GPU lease required (halo_gpu_test).
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "halo/kernels/bf16_bits.hpp"
#include "halo/models/mistral5/kernels.hpp"

namespace {

using halo::kernels::bf16_from_f32;
using namespace halo::models::mistral5::kernels;

int failures = 0;
int checks = 0;
#define CHECK(cond)                                                                                                    \
    do {                                                                                                               \
        ++checks;                                                                                                      \
        if (!(cond)) {                                                                                                 \
            ++failures;                                                                                                \
            std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond);                                                \
        }                                                                                                              \
    } while (0)

constexpr int kH = 4096;
constexpr float kEps = 1e-5f;   // model.cpp kEps
constexpr float kMaxForget = 0.1f;  // model.cpp kMaxForget

uint16_t* d_up16(std::mt19937& rng, size_t n) {
    std::uniform_real_distribution<float> uni(-4.f, 4.f);
    std::vector<uint16_t> h(n);
    for (auto& v : h) v = bf16_from_f32(uni(rng));
    uint16_t* d = nullptr;
    CHECK(cudaMalloc(&d, n * 2) == cudaSuccess);
    CHECK(cudaMemcpy(d, h.data(), n * 2, cudaMemcpyHostToDevice) == cudaSuccess);
    return d;
}

float* d_f32(std::mt19937& rng, size_t n) {
    std::uniform_real_distribution<float> uni(-6.f, 6.f);
    std::vector<float> h(n);
    for (auto& v : h) v = uni(rng);
    float* d = nullptr;
    CHECK(cudaMalloc(&d, n * 4) == cudaSuccess);
    CHECK(cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    return d;
}

bool bits_equal(float* a, float* b, size_t n, const char* what) {
    std::vector<float> ha(n), hb(n);
    CHECK(cudaMemcpy(ha.data(), a, n * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(hb.data(), b, n * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    size_t diff = 0;
    for (size_t i = 0; i < n; ++i) diff += std::memcmp(&ha[i], &hb[i], 4) == 0 ? 0 : 1;
    if (diff) std::printf("%s: %zu/%zu differ\n", what, diff, n);
    return diff == 0;
}

bool bits_equal16(uint16_t* a, uint16_t* b, size_t n, const char* what) {
    std::vector<uint16_t> ha(n), hb(n);
    CHECK(cudaMemcpy(ha.data(), a, n * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(hb.data(), b, n * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
    size_t diff = 0;
    for (size_t i = 0; i < n; ++i) diff += ha[i] == hb[i] ? 0 : 1;
    if (diff) std::printf("%s: %zu/%zu differ\n", what, diff, n);
    return diff == 0;
}

}  // namespace

int main() {
    std::mt19937 rng(20261219);
    const int Ts[] = {1, 2, 4};
    for (const int T : Ts) {
        // Read phase: per-row launches against the batched launch, same streams and norm weight.
        uint16_t* streams = d_up16(rng, (size_t) T * 3 * kH);
        uint16_t* norm_w = d_up16(rng, kH);
        uint16_t* read_logit = d_up16(rng, 3);
        float* out_ref = nullptr;
        float* out_batch = nullptr;
        CHECK(cudaMalloc(&out_ref, (size_t) T * kH * 4) == cudaSuccess);
        CHECK(cudaMalloc(&out_batch, (size_t) T * kH * 4) == cudaSuccess);
        for (int t = 0; t < T; ++t)
            wide_read_rms(streams + (size_t) t * 3 * kH, read_logit, norm_w, kH, kEps, out_ref + (size_t) t * kH, nullptr);
        float* gates = nullptr;
        CHECK(cudaMalloc(&gates, 9 * 4) == cudaSuccess);
        wide_gates(read_logit, nullptr, nullptr, kMaxForget, gates, nullptr);
        wide_read_rows(streams, gates, norm_w, kH, kEps, out_batch, T, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(bits_equal(out_batch, out_ref, (size_t) T * kH, "read rows"));

        // Write phase: same discipline on a fresh copy of the streams each side.
        uint16_t* streams_a = d_up16(rng, (size_t) T * 3 * kH);
        uint16_t* streams_b = nullptr;
        CHECK(cudaMalloc(&streams_b, (size_t) T * 3 * kH * 2) == cudaSuccess);
        CHECK(cudaMemcpy(streams_b, streams_a, (size_t) T * 3 * kH * 2, cudaMemcpyDeviceToDevice) == cudaSuccess);
        uint16_t* write_logit = d_up16(rng, 3);
        uint16_t* retention_logit = d_up16(rng, 3);
        float* update = d_f32(rng, (size_t) T * kH);
        wide_gates(read_logit, write_logit, retention_logit, kMaxForget, gates, nullptr);
        for (int t = 0; t < T; ++t)
            wide_write(streams_a + (size_t) t * 3 * kH, update + (size_t) t * kH, write_logit, retention_logit, kH,
                       kMaxForget, nullptr);
        wide_write_rows(streams_b, update, gates, kH, T, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(bits_equal16(streams_b, streams_a, (size_t) T * 3 * kH, "write rows"));

        // Discriminating control: a batched read over T rows must not equal the per-row result of any
        // other row. Compare row 0's batched output against a per-row read with row 1's streams (only
        // meaningful when T > 1).
        if (T > 1) {
            float* out_other = nullptr;
            CHECK(cudaMalloc(&out_other, (size_t) kH * 4) == cudaSuccess);
            wide_read_rms(streams + (size_t) 1 * 3 * kH, read_logit, norm_w, kH, kEps, out_other, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            std::vector<float> batch0(kH), other(kH);
            CHECK(cudaMemcpy(batch0.data(), out_batch, kH * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(cudaMemcpy(other.data(), out_other, kH * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::memcmp(batch0.data(), other.data(), kH * 4) != 0);
            cudaFree(out_other);
        }

        cudaFree(streams);
        cudaFree(streams_a);
        cudaFree(streams_b);
        cudaFree(norm_w);
        cudaFree(read_logit);
        cudaFree(write_logit);
        cudaFree(retention_logit);
        cudaFree(update);
        cudaFree(out_ref);
        cudaFree(out_batch);
        cudaFree(gates);
    }
    std::printf("%s: %d checks, %d failures\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
