// tests/models/qwen4exp/kernels/q27_dense_mtp_step_parity.cpp - the Q27 dense MTP draft step's FFN branch
// (decode/mtp/forward.cpp g.n_expert == 0): Q8_0 dense FFN through shared_expert_multi with no scalar gate, then
// the gr_write residual, against a float64 CPU reference that applies the same q8_1 block quantization.
#include "halo/kernels/bf16_bits.hpp"
#include "halo/kernels/native_mmvq.hpp"
#include "halo/models/qwen4exp/kernels/gr.hpp"
#include "halo/models/qwen4exp/kernels/shared_expert.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace k = halo::kernels;

namespace {
constexpr int N = 5120, FF = 17408, HC = 4, LR = 640;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
double h2d(uint16_t h) { return (double) __half2float(__ushort_as_half(h)); }
uint16_t f2h(float f) { return __half_as_ushort(__float2half(f)); }
uint32_t lcg = 0x272b272b;
uint32_t nextu() { lcg = lcg * 1664525u + 1013904223u; return lcg; }

// Q8_0 weight: each 34-byte block is fp16 d + 32 signed codes; all values stay O(0.01).
struct Q8W {
    int rows, cols;
    std::vector<uint8_t> b;
    Q8W(int r, int c) : rows(r), cols(c), b((size_t) r * c / 32 * 34) {
        for (size_t blk = 0; blk < b.size() / 34; ++blk) {
            const uint16_t d = f2h(0.0010f + 0.004f * (float) (nextu() & 0xffffu) / 65536.0f);
            std::memcpy(&b[blk * 34], &d, 2);
            for (int j = 0; j < 32; ++j) b[blk * 34 + 2 + j] = (uint8_t) (int8_t) ((int) (nextu() >> 24) - 128);
        }
    }
    double at(int r, int c) const {
        const uint8_t* p = b.data() + ((size_t) r * cols + c) / 32 * 34;
        uint16_t d; std::memcpy(&d, p, 2);
        return h2d(d) * (double) (int8_t) p[2 + ((size_t) c % 32)];
    }
};

// q8_1 quantized activation blocks as the CUDA kernels use them: d rounded to fp16, q integer; value = q * d.
std::vector<double> q8_1_quant(const std::vector<double>& x) {
    std::vector<double> y(x.size());
    for (size_t b = 0; b < x.size(); b += 32) {
        double amax = 0;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b + i]));
        const double d = amax / 127.0;
        const float dh = __half2float(__float2half((float) d));
        for (int i = 0; i < 32; ++i) {
            int q = 0;
            if (amax > 0) {
                double z = std::round(x[b + i] / d);
                q = (int) std::max(-127.0, std::min(127.0, z));
            }
            y[b + i] = (double) q * (double) dh;
        }
    }
    return y;
}
double rel_l1(const std::vector<float>& got, const std::vector<double>& want, double* worst = nullptr) {
    double num = 0, mag = 0, wr = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(want[i])) return 1e300;
        const double e = std::fabs((double) got[i] - want[i]);
        num += e; mag += std::fabs(want[i]);
        wr = std::max(wr, e / (std::fabs(want[i]) > 1e-8 ? std::fabs(want[i]) : 1e-8));
    }
    if (worst) *worst = wr;
    return num / (mag > 1e-30 ? mag : 1e-30);
}
}  // namespace

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    Q8W wg(FF, N), wu(FF, N), wd(N, FF);
    std::vector<float> x((size_t) N), R((size_t) HC * N), inj(HC);
    for (auto& v : x) v = ((float) (int) (nextu() >> 16) - 32768.0f) * 3e-5f;
    for (auto& v : R) v = ((float) (int) (nextu() >> 16) - 32768.0f) * 3e-5f;
    for (auto& v : inj) v = ((float) (int) (nextu() >> 16) - 32768.0f) * 8e-5f;

    uint8_t *dg = nullptr, *du = nullptr, *dd = nullptr;
    float *dx = nullptr, *dgate = nullptr, *dup = nullptr, *dout = nullptr, *dR = nullptr, *dRo = nullptr, *dinj = nullptr;
    void* dq8 = nullptr;
    ck(cudaMalloc(&dg, wg.b.size()), "malloc gate"); ck(cudaMalloc(&du, wu.b.size()), "malloc up");
    ck(cudaMalloc(&dd, wd.b.size()), "malloc down");
    ck(cudaMalloc(&dx, x.size() * 4), "malloc x"); ck(cudaMalloc(&dgate, (size_t) FF * 4), "malloc gate");
    ck(cudaMalloc(&dup, (size_t) FF * 4), "malloc up"); ck(cudaMalloc(&dout, (size_t) N * 4), "malloc out");
    ck(cudaMalloc(&dR, R.size() * 4), "malloc R"); ck(cudaMalloc(&dRo, R.size() * 4), "malloc Ro");
    ck(cudaMalloc(&dinj, inj.size() * 4), "malloc inj");
    ck(cudaMalloc(&dq8, (size_t) k::native_q8_1_bytes(FF, 1)), "malloc q8");
    ck(cudaMemcpy(dg, wg.b.data(), wg.b.size(), cudaMemcpyHostToDevice), "copy gate");
    ck(cudaMemcpy(du, wu.b.data(), wu.b.size(), cudaMemcpyHostToDevice), "copy up");
    ck(cudaMemcpy(dd, wd.b.data(), wd.b.size(), cudaMemcpyHostToDevice), "copy down");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");
    ck(cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice), "copy R");
    ck(cudaMemcpy(dinj, inj.data(), inj.size() * 4, cudaMemcpyHostToDevice), "copy inj");
    k::NativeSharedWeights nw;
    nw.gate_type = 8; nw.gate_data = dg;   // Q8_0, the dense MTP index's projection format
    nw.up_type = 8; nw.up_data = du;
    nw.down_type = 8; nw.down_data = dd;
    nw.q8_1 = dq8;
    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    try {
        k::shared_expert_multi(1, dx, nw, nullptr, dgate, dup, nullptr, dout, N, FF, st);
    } catch (const std::exception& e) {
        std::printf("FAIL shared_expert_multi threw: %s\n", e.what());
        return 1;
    }
    const k::GrShapes gs{N, HC, LR};
    k::gr_write(dR, dout, dinj, gs, dRo, st);
    ck(cudaStreamSynchronize(st), "sync");
    std::vector<float> got_out((size_t) N), got_R((size_t) HC * N);
    ck(cudaMemcpy(got_out.data(), dout, got_out.size() * 4, cudaMemcpyDeviceToHost), "out");
    ck(cudaMemcpy(got_R.data(), dRo, got_R.size() * 4, cudaMemcpyDeviceToHost), "Ro");

    // float64 reference, with q8_1 activation quantization as the kernels apply it
    std::vector<double> xd((size_t) N);
    for (int i = 0; i < N; ++i) xd[(size_t) i] = (double) x[(size_t) i];
    const auto xq = q8_1_quant(xd);
    std::vector<double> gate((size_t) FF), up((size_t) FF), h((size_t) FF);
    for (int r = 0; r < FF; ++r) {
        double g = 0, u = 0;
        for (int i = 0; i < N; ++i) {
            g += wg.at(r, i) * xq[(size_t) i];
            u += wu.at(r, i) * xq[(size_t) i];
        }
        gate[(size_t) r] = g; up[(size_t) r] = u;
        h[(size_t) r] = (g / (1.0 + std::exp(-g))) * u;
    }
    const auto hq = q8_1_quant(h);
    std::vector<double> want_out((size_t) N), want_R((size_t) HC * N);
    for (int j = 0; j < N; ++j) {
        double y = 0;
        for (int r = 0; r < FF; ++r) y += wd.at(j, r) * hq[(size_t) r];
        want_out[(size_t) j] = y;
        for (int c = 0; c < HC; ++c) {
            const double wgt = 2.0 / (1.0 + std::exp(-(double) inj[(size_t) c] / HC));
            want_R[(size_t) c * N + j] = (double) R[(size_t) c * N + j] + y * wgt;
        }
    }
    double worst = 0;
    const double rel = rel_l1(got_out, want_out, &worst);
    const double relR = rel_l1(got_R, want_R);
    const bool ok = std::isfinite(rel) && rel < 4e-3 && std::isfinite(relR) && relR < 4e-3;
    std::printf("  dense MTP FFN (Q8_0, no gate) vs float64: rel L1 %.3e (worst %.3e); gr_write %.3e  %s\n",
                rel, worst, relR, ok ? "PASS" : "FAIL");
    std::printf("%s\n", ok ? "q27_dense_mtp_step_parity: OK" : "q27_dense_mtp_step_parity: FAILED");
    return ok ? 0 : 1;
}
