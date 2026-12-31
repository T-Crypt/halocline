// tests/models/mistral5/mxfp8_gdp_parity_test.cpp - GPU parity of the runtime MXFP8 projection for the five GDP
// projection shapes and the 262,144-row output head, plus the mapped-row form (--draft-vocab draft head).
// Synthetic BF16 weights and power-of-two qscale values go through mxfp8_quantize_bf16 (the same code the loader
// uses for the runtime --trunk mxfp8 path); the projection then runs from the E4M3 codes and UE8M0 scales and is
// checked against a double CPU reference and against single-row calls. Without a device the test exits 77.
#include "halo/models/mistral5/kernels.hpp"
#include "halo/models/mistral5/fp8_cache.hpp"
#include "halo/kernels/bf16_bits.hpp"
#include "require_gpu.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace halo::models::mistral5::test {
void fill_mxfp8_source(uint16_t* weight, uint32_t* qscale, int n_in, int n_out, int row0, int rows, void* stream);
}

namespace {

using namespace halo::models::mistral5::kernels;
using halo::models::mistral5::fp8::e4m3_to_float;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++failures;
    }
}

bool same_bits(float a, float b) {
    uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}

void run_shape(const char* name, int n_in, int n_out, unsigned seed) {
    const int blocks = n_in / 32;
    std::vector<int> probe = {0, 1, n_out / 2, n_out - 2, n_out - 1};
    std::sort(probe.begin(), probe.end());
    probe.erase(std::unique(probe.begin(), probe.end()), probe.end());
    const int chunk_rows = std::min(n_out, 4096);

    uint8_t *dcodes = nullptr, *dscales = nullptr;
    uint16_t* dw = nullptr;
    uint32_t* dq = nullptr;
    if (cudaMalloc(&dcodes, (size_t) n_out * n_in) != cudaSuccess ||
        cudaMalloc(&dscales, (size_t) n_out * blocks) != cudaSuccess ||
        cudaMalloc(&dw, (size_t) chunk_rows * n_in * 2) != cudaSuccess ||
        cudaMalloc(&dq, (size_t) chunk_rows * blocks * 4) != cudaSuccess) {
        check(false, std::string(name) + ": synthetic MXFP8 allocations");
        cudaFree(dcodes);
        cudaFree(dscales);
        cudaFree(dw);
        cudaFree(dq);
        return;
    }

    std::vector<std::vector<uint16_t>> source_w(probe.size());
    std::vector<std::vector<uint32_t>> source_q(probe.size());
    for (int r0 = 0; r0 < n_out; r0 += chunk_rows) {
        const int nr = std::min(chunk_rows, n_out - r0);
        halo::models::mistral5::test::fill_mxfp8_source(dw, dq, n_in, n_out, r0, nr, nullptr);
        for (size_t pi = 0; pi < probe.size(); ++pi) {
            const int r = probe[pi];
            if (r < r0 || r >= r0 + nr) continue;
            source_w[pi].resize((size_t) n_in);
            source_q[pi].resize((size_t) blocks);
            cudaMemcpy(source_w[pi].data(), dw + (size_t) (r - r0) * n_in, (size_t) n_in * 2,
                       cudaMemcpyDeviceToHost);
            cudaMemcpy(source_q[pi].data(), dq + (size_t) (r - r0) * blocks, (size_t) blocks * 4,
                       cudaMemcpyDeviceToHost);
        }
        mxfp8_quantize_bf16(dw, dq, dcodes + (size_t) r0 * n_in, dscales + (size_t) r0 * blocks, n_in, nr, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            check(false, std::string(name) + ": mxfp8_quantize_bf16 failed");
            break;
        }
    }

    std::vector<std::vector<uint8_t>> codes(probe.size()), scales(probe.size());
    for (size_t pi = 0; pi < probe.size(); ++pi) {
        codes[pi].resize((size_t) n_in);
        scales[pi].resize((size_t) blocks);
        cudaMemcpy(codes[pi].data(), dcodes + (size_t) probe[pi] * n_in, (size_t) n_in, cudaMemcpyDeviceToHost);
        cudaMemcpy(scales[pi].data(), dscales + (size_t) probe[pi] * blocks, (size_t) blocks,
                   cudaMemcpyDeviceToHost);
    }

    // E4M3 round-to-nearest-even fidelity: |dequant(code) - source_bf16| <= half an E4M3 ulp
    // (max(|w| / 16, scale / 1024) covers normal and subnormal codes).
    double worst_ratio = 0.0;
    bool fidelity_ok = true;
    for (size_t pi = 0; pi < probe.size(); ++pi) {
        for (int blk = 0; blk < blocks; ++blk) {
            const double scale = std::ldexp(1.0, (int) scales[pi][(size_t) blk] - 127);
            for (int j = 0; j < 32; ++j) {
                const int k = blk * 32 + j;
                const double src = halo::kernels::f32_from_bf16(source_w[pi][(size_t) k]);
                const double deq = (double) e4m3_to_float(codes[pi][(size_t) k]) * scale;
                const double diff = std::fabs(deq - src);
                const double bound = std::max(std::fabs(src) / 16.0, scale / 1024.0) * 1.001 + 1e-6 * scale;
                if (diff > bound) fidelity_ok = false;
                worst_ratio = std::max(worst_ratio, diff / bound);
            }
        }
    }
    check(fidelity_ok, std::string(name) + ": quantized codes stay within the E4M3 rounding bound");
    std::printf("  %-8s %d x %d: worst E4M3 error/bound %.3f\n", name, n_out, n_in, worst_ratio);

    const int max_tokens = 9;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x((size_t) max_tokens * n_in);
    for (float& v : x) v = dist(rng);
    float *dx = nullptr, *dy = nullptr, *dy1 = nullptr;
    if (cudaMalloc(&dx, x.size() * 4) != cudaSuccess || cudaMalloc(&dy, (size_t) max_tokens * n_out * 4) != cudaSuccess ||
        cudaMalloc(&dy1, (size_t) n_out * 4) != cudaSuccess) {
        check(false, std::string(name) + ": projection buffers");
        cudaFree(dx);
        cudaFree(dy);
        cudaFree(dy1);
        cudaFree(dcodes);
        cudaFree(dscales);
        cudaFree(dw);
        cudaFree(dq);
        return;
    }
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);

    std::vector<float> y, y1((size_t) n_out);
    for (const int T : {1, 4, 9}) {
        mxfp8_proj(dcodes, dscales, dx, dy, n_in, n_out, T, nullptr);
        cudaDeviceSynchronize();
        y.resize((size_t) T * n_out);
        cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);

        // Every row of the T-row path must match the single-row decode path bit for bit on the probe rows.
        bool rows_match = true;
        for (int t = 0; t < T; ++t) {
            mxfp8_proj(dcodes, dscales, dx + (size_t) t * n_in, dy1, n_in, n_out, 1, nullptr);
            cudaDeviceSynchronize();
            cudaMemcpy(y1.data(), dy1, y1.size() * 4, cudaMemcpyDeviceToHost);
            for (int r : probe)
                rows_match = rows_match && same_bits(y[(size_t) t * n_out + r], y1[(size_t) r]);
        }
        check(rows_match, std::string(name) + " T=" + std::to_string(T) +
                              ": probe rows equal the single-row projection bitwise");

        // Double-precision CPU reference from the codes and scales, tokens 0 and T-1.
        bool ref_ok = true;
        for (int t : {0, T - 1}) {
            for (size_t pi = 0; pi < probe.size(); ++pi) {
                double sum = 0.0, abs_sum = 0.0;
                for (int k = 0; k < n_in; ++k) {
                    const float w = e4m3_to_float(codes[pi][(size_t) k]) *
                                    (float) std::ldexp(1.0, (int) scales[pi][(size_t) (k / 32)] - 127);
                    const double term = (double) w * (double) x[(size_t) t * n_in + k];
                    sum += term;
                    abs_sum += std::fabs(term);
                }
                const double got = (double) y[(size_t) t * n_out + probe[pi]];
                if (std::fabs(got - sum) > 5e-4 * abs_sum + 1e-6) ref_ok = false;
            }
        }
        check(ref_ok, std::string(name) + " T=" + std::to_string(T) +
                          ": probe rows match the double CPU reference within fp32 accumulation error");
    }
    std::printf("  %-8s %d x %d: rows and CPU reference checked at T=1,4,9\n", name, n_out, n_in);

    cudaFree(dx);
    cudaFree(dy);
    cudaFree(dy1);
    cudaFree(dcodes);
    cudaFree(dscales);
    cudaFree(dw);
    cudaFree(dq);
}

void run_map_rows() {
    const int n_in = 3072, n_out = 64, T = 3, mapped = 16;
    const int blocks = n_in / 32;
    const int map[mapped] = {63, 0, 17, 5, 42, 1, 8, 16, 32, 48, 7, 9, 11, 13, 15, 31};
    uint8_t *dcodes = nullptr, *dscales = nullptr;
    uint16_t* dw = nullptr;
    uint32_t* dq = nullptr;
    if (cudaMalloc(&dcodes, (size_t) n_out * n_in) != cudaSuccess ||
        cudaMalloc(&dscales, (size_t) n_out * blocks) != cudaSuccess ||
        cudaMalloc(&dw, (size_t) n_out * n_in * 2) != cudaSuccess ||
        cudaMalloc(&dq, (size_t) n_out * blocks * 4) != cudaSuccess) {
        check(false, "map rows: allocations");
        return;
    }
    halo::models::mistral5::test::fill_mxfp8_source(dw, dq, n_in, n_out, 0, n_out, nullptr);
    mxfp8_quantize_bf16(dw, dq, dcodes, dscales, n_in, n_out, nullptr);
    cudaDeviceSynchronize();

    std::mt19937 rng(77);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x((size_t) T * n_in);
    for (float& v : x) v = dist(rng);
    int32_t* dmap = nullptr;
    float *dx = nullptr, *dy_map = nullptr, *dy_full = nullptr;
    if (cudaMalloc(&dmap, mapped * sizeof(int32_t)) != cudaSuccess || cudaMalloc(&dx, x.size() * 4) != cudaSuccess ||
        cudaMalloc(&dy_map, (size_t) T * mapped * 4) != cudaSuccess ||
        cudaMalloc(&dy_full, (size_t) T * n_out * 4) != cudaSuccess) {
        check(false, "map rows: projection buffers");
        return;
    }
    cudaMemcpy(dmap, map, mapped * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    mxfp8_proj_map_rows(dcodes, dscales, dmap, dx, dy_map, n_in, mapped, T, nullptr);
    mxfp8_proj(dcodes, dscales, dx, dy_full, n_in, n_out, T, nullptr);
    cudaDeviceSynchronize();
    std::vector<float> ymap((size_t) T * mapped), yfull((size_t) T * n_out);
    cudaMemcpy(ymap.data(), dy_map, ymap.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(yfull.data(), dy_full, yfull.size() * 4, cudaMemcpyDeviceToHost);
    bool ok = true;
    for (int t = 0; t < T; ++t)
        for (int o = 0; o < mapped; ++o)
            ok = ok && same_bits(ymap[(size_t) t * mapped + o], yfull[(size_t) t * n_out + map[o]]);
    check(ok, "mxfp8_proj_map_rows matches the full projection on the mapped rows bitwise");
    cudaFree(dmap);
    cudaFree(dx);
    cudaFree(dy_map);
    cudaFree(dy_full);
    cudaFree(dcodes);
    cudaFree(dscales);
    cudaFree(dw);
    cudaFree(dq);
}

}  // namespace

int main() {
    if (const int status = halo::test::require_gpu()) return status;
    // The five GDP projection shapes: wq, wk, wv, wo_gate, wo.
    run_shape("wq", 3072, 3072, 11);
    run_shape("wk", 3072, 9216, 22);
    run_shape("wv", 3072, 4608, 33);
    run_shape("wo_gate", 3072, 1536, 44);
    run_shape("wo", 1536, 3072, 55);
    // The untied output head, including its trailing rows.
    run_shape("head", 3072, 262144, 66);
    run_map_rows();
    if (failures != 0) {
        std::printf("mxfp8 GDP parity test FAILED: %d\n", failures);
        return 1;
    }
    std::printf("all MXFP8 GDP/head parity tests passed\n");
    return 0;
}
