// Time the MXFP4 up product with prequantized inputs. The matrices stay hot in L2.
#include "halo/artifact/dequant.hpp"
#include "halo/models/mistral5/iq_native_m5.hpp"
#include "halo/models/mistral5/prefill_m5.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace k = halo::mistral5::kernels;
namespace mmq = halo::mistral5::mmq;
constexpr int width = 768, hidden = 4096, rows = 128, type = 39, repeats = 512;
constexpr int blocks = width / 32, stride = blocks * 17;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template<typename T> T* alloc(size_t n) {
    T* p = nullptr;
    check(cudaMalloc(&p, sizeof(T) * n));
    return p;
}

template<typename T> T* upload(const std::vector<T>& x) {
    auto p = alloc<T>(x.size());
    check(cudaMemcpy(p, x.data(), sizeof(T) * x.size(), cudaMemcpyHostToDevice));
    return p;
}

template<typename Op>
void measure(const char* name, int n, Op run, const float* result, const std::vector<double>& reference) {
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    for (int i = 0; i < 32; ++i) run();
    check(cudaGetLastError());
    check(cudaEventRecord(start));
    for (int i = 0; i < repeats; ++i) run();
    check(cudaGetLastError());
    check(cudaEventRecord(end));
    check(cudaEventSynchronize(end));
    float ms = 0;
    check(cudaEventElapsedTime(&ms, start, end));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    std::vector<float> values(n * hidden);
    check(cudaMemcpy(values.data(), result, values.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double absolute = 0, relative = 0;
    for (size_t i = 0; i < values.size(); ++i) {
        const double error = std::abs(values[i] - reference[i]);
        if (!(error <= 2e-5 * (1 + std::abs(reference[i])))) {
            std::fprintf(stderr, "%s[%zu] %.9g vs %.9g\n", name, i, values[i], reference[i]);
            throw std::runtime_error("product mismatch");
        }
        absolute = std::max(absolute, error);
        relative = std::max(relative, error / std::max(0.01, std::abs(reference[i])));
    }
    const double us = ms * 1000.0 / repeats;
    std::printf("%s %d %.7f %.7f %.9g %.9g\n", name, n, us, 2.0 * width * hidden * n / us / 1e6, absolute, relative);
}

int main() {
    std::mt19937 rng(235);
    std::vector<uint8_t> weight(stride * hidden);
    for (size_t j = 0; j < weight.size(); ++j) weight[j] = static_cast<uint8_t>(j % 17 ? rng() : 117 + rng() % 7);
    std::vector<float> x(width * rows);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (auto& value : x) value = dist(rng);
    auto* dx = upload(x);
    auto* dw = upload(weight);
    auto* out = alloc<float>(rows * hidden);
    auto* q = alloc<uint8_t>(rows * blocks * 36);
    k::quantize_q8_1_rows(dx, rows, width, q, nullptr);
    check(cudaGetLastError());
    std::vector<uint8_t> bytes(rows * blocks * 36);
    check(cudaMemcpy(bytes.data(), q, bytes.size(), cudaMemcpyDeviceToHost));
    mmq::load(type, hidden);
    auto* act = alloc<uint8_t>(mmq::q8_bytes(rows, width));
    mmq::quantize(dx, nullptr, act, type, width, width, rows, nullptr);
    check(cudaGetLastError());
    std::vector<uint8_t> packed(rows * blocks * 36);
    check(cudaMemcpy(packed.data(), act, packed.size(), cudaMemcpyDeviceToHost));
    std::vector<double> reference(16 * hidden), prompt(rows * hidden);
    for (int r = 0; r < hidden; ++r) {
        for (int b = 0; b < blocks; ++b) {
            float w[32];
            halo::dequantize_mxfp4(weight.data() + r * stride + b * 17, w);
            for (int t = 0; t < rows; ++t) {
                // MMQ D4 stores transposed FP32 scales. Decode uses row-major FP16 scales.
                const auto* group = packed.data() + ((b / 4) * rows + t) * 144;
                float scale;
                std::memcpy(&scale, group + (b % 4) * sizeof(float), sizeof(float));
                const auto* codes = group + 16 + (b % 4) * 32;
                for (int j = 0; j < 32; ++j) prompt[t * hidden + r] += double(w[j]) * scale * static_cast<int8_t>(codes[j]);
                if (t < 16) {
                    const auto* block = bytes.data() + (t * blocks + b) * 36;
                    uint16_t half;
                    std::memcpy(&half, block, sizeof(half));
                    const double d = halo::fp16_to_fp32(half);
                    for (int j = 0; j < 32; ++j) reference[t * hidden + r] += w[j] * d * static_cast<int8_t>(block[4 + j]);
                }
            }
        }
    }
    auto* pointers = upload(std::vector<uint64_t>(16, reinterpret_cast<uintptr_t>(dw)));
    std::vector<int32_t> indices(16);
    std::iota(indices.begin(), indices.end(), 0);
    auto* select = upload(indices);
    std::puts("kernel rows us tflops max_abs max_rel_floor_0.01");
    for (int n : {1, 4, 8, 16}) {
        measure("grouped", n, [&] {
            return k::iq_native_single_w1_grouped(type, stride, pointers, select, n, 16, q, out, nullptr);
        }, out, reference);
    }
    mmq::Context ctx;
    mmq::Product p{};
    p.w = dw;
    p.n = 1;
    p.total_rows = p.max_rows = p.opt_rows = rows;
    p.xq = act;
    p.type = type;
    p.ld_dst = p.w_rows = hidden;
    p.w_cols = width;
    p.dst = out;
    measure("mmq", rows, [&] { return ctx.run(p, nullptr); }, out, prompt);
    check(cudaFree(act));
    check(cudaFree(select));
    check(cudaFree(pointers));
    check(cudaFree(q));
    check(cudaFree(out));
    check(cudaFree(dw));
    check(cudaFree(dx));
}
