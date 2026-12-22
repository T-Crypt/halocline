// tests/models/qwen4exp/kernels/q27_dense_ffn_parity.cpp - the Q27 dense FFN (n_embd 5120, n_ff 17,408 or 14,336) through
// shared_expert_multi with gate_inp_bf16 == nullptr (the dense MTP and layer FFN branch), against a float64 CPU
// reference over the same BF16 weights.  Exits 77 with no CUDA device.
#include "halo/kernels/bf16_bits.hpp"
#include "halo/kernels/native_mmvq.hpp"
#include "halo/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "halo/models/qwen4exp/kernels/shared_expert.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace k = halo::kernels;

namespace {
constexpr int N = 5120;
using k::bf16_from_f32;
using k::f32_from_bf16;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}

uint32_t lcg = 0x27b27b27u;
uint16_t next_bf16() {
    lcg = lcg * 1664525u + 1013904223u;
    return bf16_from_f32(((float) (int) (lcg >> 16) - 32768.0f) * 3.0e-7f);
}

// deterministic weights use the same bytes on host and device; `fill` is called once per matrix
void make_weight(std::vector<uint16_t>& w, size_t n) {
    w.resize(n);
    for (auto& v : w) v = next_bf16();
}
double rel_l1(const std::vector<float>& got, const std::vector<double>& want, double* worst = nullptr) {
    double num = 0, mag = 0, wr = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double e = std::fabs((double) got[i] - want[i]);
        num += e; mag += std::fabs(want[i]);
        wr = std::max(wr, e / (std::fabs(want[i]) > 1e-8 ? std::fabs(want[i]) : 1e-8));
        if (!std::isfinite(got[i]) || !std::isfinite(want[i])) return 1e300;
    }
    if (worst) *worst = wr;
    return num / (mag > 1e-30 ? mag : 1e-30);
}

int run(const int FF) {
    std::vector<uint16_t> hg, hu, hd;
    make_weight(hg, (size_t) FF * N);
    make_weight(hu, (size_t) FF * N);
    make_weight(hd, (size_t) N * FF);
    std::vector<float> hx((size_t) N);
    for (int i = 0; i < N; ++i) {
        lcg = lcg * 1664525u + 1013904223u;
        hx[(size_t) i] = ((float) (int) (lcg >> 16) - 32768.0f) * 3.0e-5f;
    }

    uint16_t *dg = nullptr, *du = nullptr, *dd = nullptr;
    float *dx = nullptr, *dgate = nullptr, *dup = nullptr, *dout = nullptr;
    void* dq8 = nullptr;
    ck(cudaMalloc(&dg, hg.size() * 2), "malloc gate");
    ck(cudaMalloc(&du, hu.size() * 2), "malloc up");
    ck(cudaMalloc(&dd, hd.size() * 2), "malloc down");
    ck(cudaMalloc(&dx, (size_t) N * 4), "malloc x");
    ck(cudaMalloc(&dgate, (size_t) FF * 4), "malloc gate");
    ck(cudaMalloc(&dup, (size_t) FF * 4), "malloc up");
    ck(cudaMalloc(&dout, (size_t) N * 4), "malloc out");
    ck(cudaMalloc(&dq8, (size_t) k::native_q8_1_bytes(N, 1)), "malloc q8");
    ck(cudaMemcpy(dg, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice), "copy gate");
    ck(cudaMemcpy(du, hu.data(), hu.size() * 2, cudaMemcpyHostToDevice), "copy up");
    ck(cudaMemcpy(dd, hd.data(), hd.size() * 2, cudaMemcpyHostToDevice), "copy down");
    ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy x");
    k::NativeSharedWeights nw;
    nw.gate_type = 30; nw.gate_data = dg;       // GGML_TYPE_BF16
    nw.up_type = 30; nw.up_data = du;
    nw.down_type = 30; nw.down_data = dd;
    nw.q8_1 = dq8;
    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    try {
        k::shared_expert_multi(1, dx, nw, nullptr, dgate, dup, nullptr, dout, N, FF, st);
    } catch (const std::exception& e) {
        std::printf("FAIL shared_expert_multi threw: %s\n", e.what());
        return 1;
    }
    ck(cudaStreamSynchronize(st), "sync");
    std::vector<float> got((size_t) N);
    ck(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost), "out");

    // float64 reference: gate/up dense GEMV on the original fp32 x with the same BF16 weights, SwiGLU, dense down
    std::vector<double> h((size_t) FF);
    for (int r = 0; r < FF; ++r) {
        double g = 0, u = 0;
        const uint16_t* gr = hg.data() + (size_t) r * N;
        const uint16_t* ur = hu.data() + (size_t) r * N;
        for (int i = 0; i < N; ++i) {
            g += (double) f32_from_bf16(gr[i]) * (double) hx[(size_t) i];
            u += (double) f32_from_bf16(ur[i]) * (double) hx[(size_t) i];
        }
        h[(size_t) r] = (g / (1.0 + std::exp(-g))) * u;
    }
    std::vector<double> want((size_t) N);
    for (int j = 0; j < N; ++j) {
        double y = 0;
        const uint16_t* row = hd.data() + (size_t) j * FF;
        for (int r = 0; r < FF; ++r) y += (double) f32_from_bf16(row[r]) * h[(size_t) r];
        want[(size_t) j] = y;
    }
    double worst = 0;
    const double rel = rel_l1(got, want, &worst);
    const bool ok = std::isfinite(rel) && rel < 2e-3;
    std::printf("  dense FFN 5120 x %d vs float64: rel L1 %.3e (limit 2e-3), worst rel %.3e  %s\n", FF, rel, worst,
                ok ? "PASS" : "FAIL");
    if (std::isfinite(worst) && worst > 1e-2) std::printf("   worst relative error is high; check BF16 decoding or SwiGLU\n");
    ck(cudaStreamDestroy(st), "stream destroy");
    for (void* p : {(void*) dg, (void*) du, (void*) dd, (void*) dx, (void*) dgate, (void*) dup, (void*) dout, dq8})
        ck(cudaFree(p), "free");
    return ok ? 0 : 1;
}
}  // namespace

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const int failed = run(17408) + run(14336);
    std::printf("%s\n", failed == 0 ? "q27_dense_ffn_parity: OK" : "q27_dense_ffn_parity: FAILED");
    return failed == 0 ? 0 : 1;
}
