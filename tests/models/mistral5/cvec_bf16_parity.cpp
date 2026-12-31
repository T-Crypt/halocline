// tests/models/mistral5/cvec_bf16_parity.cpp - the BF16 control-vector kernel against a host reference.
#include "halo/models/mistral5/cvec_m5.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
constexpr int kT = 3, kHC = 3, kN = 3072, kL = 4;
int failures = 0, checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    }
}

float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffU) > 0x7f800000U) return (uint16_t) ((u >> 16) | 64U);
    u = (u + ((u >> 16) & 1U) + 0x7fffU) & 0xffff0000U;
    return (uint16_t) (u >> 16);
}

float initial_value(int t, int c, int d) {
    return 0.05f * (float) ((d % 37) - 18) + 0.01f * (float) (c - 1) + 0.02f * (float) t;
}
}  // namespace

int main() {
    cudaSetDevice(0);
    std::vector<float> dir((size_t) kL * kN, 0.0f), s((size_t) kL, 0.0f);
    for (int l = 1; l < kL; ++l) {
        double nrm = 0.0;
        for (int d = 0; d < kN; ++d) {
            dir[(size_t) l * kN + d] = std::sin((float) (l * 131 + d * 7)) + 0.25f * (float) (d % 11);
            nrm += (double) dir[(size_t) l * kN + d] * dir[(size_t) l * kN + d];
        }
        nrm = std::sqrt(nrm);
        for (int d = 0; d < kN; ++d) dir[(size_t) l * kN + d] = (float) (dir[(size_t) l * kN + d] / nrm);
        s[(size_t) l] = 0.75f + 0.25f * (float) l;
    }
    std::vector<uint16_t> host((size_t) kT * kHC * kN);
    for (int t = 0; t < kT; ++t)
        for (int c = 0; c < kHC; ++c)
            for (int d = 0; d < kN; ++d)
                host[((size_t) t * kHC + c) * kN + d] = f32_to_bf16(initial_value(t, c, d));
    const size_t bytes = host.size() * sizeof(uint16_t);
    uint16_t* dev = nullptr;
    check(cudaMalloc(&dev, bytes) == cudaSuccess, "cudaMalloc streams");
    if (dev == nullptr) return 1;

    for (int mode : {0, 1}) {
        std::string err;
        check(halo::mistral5::kernels::cvec_upload(dir, s, mode, 1, 2, kN, kHC, err), "cvec_upload");
        check(cudaMemcpy(dev, host.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess, "upload streams");
        halo::mistral5::kernels::cvec_set_enabled(true);
        const int64_t layer = 1;
        halo::mistral5::kernels::cvec_apply_bf16(dev, layer, kT, kN, kHC, (int64_t) kHC * kN, nullptr);
        check(cudaDeviceSynchronize() == cudaSuccess, "cvec_apply_bf16 sync");
        std::vector<uint16_t> out(host.size());
        check(cudaMemcpy(out.data(), dev, bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "read streams");
        double max_rel = 0.0;
        for (int t = 0; t < kT; ++t) {
            for (int c = 0; c < kHC; ++c) {
                const size_t row = ((size_t) t * kHC + c) * kN;
                if (mode == 0) {
                    double dot = 0.0;
                    for (int d = 0; d < kN; ++d)
                        dot += (double) bf16_to_f32(host[row + d]) * (double) dir[(size_t) layer * kN + d];
                    dot *= (double) s[(size_t) layer];
                    for (int d = 0; d < kN; ++d) {
                        const double ref = (double) bf16_to_f32(host[row + d]) -
                                           dot * (double) dir[(size_t) layer * kN + d];
                        const double got = bf16_to_f32(out[row + d]);
                        const double rel = std::fabs(got - ref) / std::max(1.0, std::fabs(ref));
                        if (rel > max_rel) max_rel = rel;
                    }
                } else {
                    for (int d = 0; d < kN; ++d) {
                        const uint16_t ref = f32_to_bf16(bf16_to_f32(host[row + d]) + dir[(size_t) layer * kN + d]);
                        if (out[row + d] != ref) max_rel = std::max(max_rel, 1.0);
                    }
                }
            }
        }
        if (mode == 0) check(max_rel < 0.02, "project mode matches the FP64 reference");
        else check(max_rel == 0.0, "add mode is bitwise the BF16-rounded host reference");
    }

    // Disabled keeps the exact BF16 input, and a layer without a direction is untouched.
    std::string err;
    check(halo::mistral5::kernels::cvec_upload(dir, s, 1, 1, 2, kN, kHC, err), "cvec_upload disabled");
    check(cudaMemcpy(dev, host.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess, "upload disabled");
    halo::mistral5::kernels::cvec_set_enabled(false);
    halo::mistral5::kernels::cvec_apply_bf16(dev, 1, kT, kN, kHC, (int64_t) kHC * kN, nullptr);
    check(cudaDeviceSynchronize() == cudaSuccess, "disabled sync");
    std::vector<uint16_t> off(host.size());
    check(cudaMemcpy(off.data(), dev, bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "read disabled");
    check(off == host, "disabled leaves the streams bitwise unchanged");
    halo::mistral5::kernels::cvec_set_enabled(true);
    halo::mistral5::kernels::cvec_apply_bf16(dev, 0, kT, kN, kHC, (int64_t) kHC * kN, nullptr);
    check(cudaDeviceSynchronize() == cudaSuccess, "unsteered sync");
    check(cudaMemcpy(off.data(), dev, bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "read unsteered");
    check(off == host, "an uncovered layer stays untouched");
    halo::mistral5::kernels::cvec_set_enabled(false);
    cudaFree(dev);
    std::printf("%s: %d checks, %d failures\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
