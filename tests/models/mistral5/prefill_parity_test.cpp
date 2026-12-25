// tests/models/mistral5/prefill_parity_test.cpp - GPU parity for the large-block prefill kernels:
// bf16_proj_rows and mxfp8_proj rows against the small-row projection, and grouped MXFP4 expert kernels against
// mxfp4_expert_ffn (bitwise).
#include "halo/models/mistral5/kernels.hpp"
#include "halo/models/mistral5/fp8_cache.hpp"
#include "halo/models/mistral5/bf16x.hpp"
#include "halo/kernels/bf16_bits.hpp"
#include "models/mistral5/expert_group.hpp"
#include "models/mistral5/cpu_expert.hpp"
#include "mxfp4_host_model.hpp"

#include "halo/kernels/bf16_proj.hpp"
#include "halo/kernels/bf16_gemv.hpp"
#include "halo/kernels/quantize_act.hpp"
#include "halo/prefill/moe_mmq.hpp"
#include "halo/ggml/ggml.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
bool same_bits(float a, float b) {
    uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}
}  // namespace

int main() {
    using namespace halo::models::mistral5;
    using namespace halo::models::mistral5::kernels;
    std::mt19937 rng(321);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    {
        constexpr int n = 32 * 512;
        std::vector<uint16_t> w16(n);
        std::vector<float> wf(n);
        for (int i = 0; i < n; ++i) {
            w16[(size_t) i] = halo::kernels::bf16_from_f32(dist(rng) * 6.f);
            wf[(size_t) i] = halo::kernels::f32_from_bf16(w16[(size_t) i]);
        }
        uint16_t* dw = nullptr;
        float* df = nullptr;
        uint8_t *dq0 = nullptr, *dq1 = nullptr;
        check(cudaMalloc(&dw, w16.size() * 2) == cudaSuccess && cudaMalloc(&df, wf.size() * 4) == cudaSuccess &&
                  cudaMalloc(&dq0, w16.size() / 32 * 34) == cudaSuccess &&
                  cudaMalloc(&dq1, w16.size() / 32 * 34) == cudaSuccess,
              "Q8_0 weight quantizer allocations");
        cudaMemcpy(dw, w16.data(), w16.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(df, wf.data(), wf.size() * 4, cudaMemcpyHostToDevice);
        bf16_to_q8_0(dw, n, dq0, nullptr);
        halo::kernels::quantize_q8_0(df, dq1, n, nullptr);
        check(cudaDeviceSynchronize() == cudaSuccess, "Q8_0 weight quantizer sync");
        std::vector<uint8_t> q0(w16.size() / 32 * 34), q1(q0.size());
        cudaMemcpy(q0.data(), dq0, q0.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(q1.data(), dq1, q1.size(), cudaMemcpyDeviceToHost);
        check(q0 == q1, "BF16 Q8_0 weight blocks match the reference quantizer");
        cudaFree(dw); cudaFree(df); cudaFree(dq0); cudaFree(dq1);
    }

    {
        constexpr int rows = 3, cols = 768;
        auto gen = rng;
        std::vector<uint16_t> x16(rows * cols);
        std::vector<float> xf(rows * cols);
        for (int i = 0; i < rows * cols; ++i) {
            x16[i] = halo::kernels::bf16_from_f32(dist(gen) * 6.f);
            xf[i] = halo::kernels::f32_from_bf16(x16[i]);
        }
        const size_t qbytes = halo::prefill::mmq::q8_bytes(rows, cols);
        uint16_t* dx = nullptr;
        float* dxf = nullptr;
        uint8_t *dq0 = nullptr, *dq1 = nullptr;
        check(cudaMalloc(&dx, x16.size() * 2) == cudaSuccess && cudaMalloc(&dxf, xf.size() * 4) == cudaSuccess &&
                  cudaMalloc(&dq0, qbytes) == cudaSuccess && cudaMalloc(&dq1, qbytes) == cudaSuccess,
              "BF16 MMQ activation quantizer allocations");
        cudaMemcpy(dx, x16.data(), x16.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dxf, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice);
        cudaMemset(dq0, 0, qbytes);
        cudaMemset(dq1, 0, qbytes);
        halo::prefill::mmq::quantize_bf16(dx, dq0, cols, rows, nullptr);
        halo::prefill::mmq::quantize_exact(dxf, dq1, cols, rows, nullptr);
        check(cudaDeviceSynchronize() == cudaSuccess, "BF16 MMQ activation quantizer sync");
        std::vector<uint8_t> q0(qbytes), q1(qbytes);
        cudaMemcpy(q0.data(), dq0, qbytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(q1.data(), dq1, qbytes, cudaMemcpyDeviceToHost);
        check(q0 == q1, "BF16 MMQ activation blocks match the float quantizer");
        cudaFree(dx); cudaFree(dxf); cudaFree(dq0); cudaFree(dq1);
    }

    // Fused clamped_relu2 + D4 q8_1 quantization: bitwise equal to clamped_relu2 then mmq::quantize for every D4
    // layout; non-D4 layouts are refused without launching anything.
    {
        const ggml_type d4_types[] = {GGML_TYPE_Q2_0,   GGML_TYPE_Q8_0,    GGML_TYPE_Q5_0,   GGML_TYPE_Q3_K,
                                      GGML_TYPE_Q6_K,   GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
                                      GGML_TYPE_IQ2_S,  GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,  GGML_TYPE_IQ4_NL,
                                      GGML_TYPE_IQ4_XS, GGML_TYPE_NVFP4};
        const ggml_type other_types[] = {GGML_TYPE_Q2_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q5_1,
                                         GGML_TYPE_IQ1_S, GGML_TYPE_Q8_1};
        struct Shape {
            int64_t rows, cols, ld;
        };
        const Shape shapes[] = {{17, 4096, 4096}, {5, 768, 768}, {4, 260, 272}, {3, 132, 132}, {1, 128, 128}};
        auto gen = rng;
        std::normal_distribution<float> nd(0.f, 1.f);
        auto run = [&](ggml_type t, const Shape& sh) {
            const int64_t rows = sh.rows, cols = sh.cols, ld = sh.ld;
            const size_t nq = halo::prefill::mmq::q8_bytes(rows, cols);
            std::vector<float> x((size_t) rows * (size_t) ld);
            for (int64_t r = 0; r < rows; ++r)
                for (int64_t c = 0; c < ld; ++c) {
                    float v = nd(gen) * (gen() % 200 == 0 ? 12.f : 1.f);
                    if (c >= cols) v = 100.f;   // padding between rows: never read
                    if (r == 1) v = -std::fabs(v) - 1.f;   // clamps to 0
                    if (r == 2) v = std::ldexp(nd(gen), -60 - (int) (gen() % 80));   // tiny / subnormal
                    if (r == 3 && c == 0) v = INFINITY;
                    if (r == 3 && c == 1) v = -INFINITY;
                    if (r == 3 && c == 2) v = NAN;
                    x[(size_t) r * ld + c] = v;
                }
            std::fill(x.begin(), x.begin() + cols, 0.f);   // row 0: all-zero blocks

            float *dx = nullptr, *dh = nullptr;
            uint8_t *dq_ref = nullptr, *dq_fused = nullptr;
            check(cudaMalloc(&dx, x.size() * 4) == cudaSuccess && cudaMalloc(&dh, x.size() * 4) == cudaSuccess &&
                      cudaMalloc(&dq_ref, nq) == cudaSuccess && cudaMalloc(&dq_fused, nq) == cudaSuccess,
                  "fused clamped_relu2 quantize allocations");
            cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dh, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
            cudaMemset(dq_ref, 0x5a, nq);
            cudaMemset(dq_fused, 0x5a, nq);
            bool ok = halo::prefill::mmq::q8_1_layout((int) t) == 0;
            if (ok) {
                clamped_relu2(dh, (int) (rows * ld), dh, nullptr);
                halo::prefill::mmq::quantize(dh, nullptr, dq_ref, (int) t, cols, ld, rows, nullptr);
                ok = halo::prefill::mmq::clamped_relu2_quantize(dx, dq_fused, (int) t, cols, ld, rows, nullptr);
            }
            check(cudaDeviceSynchronize() == cudaSuccess, "fused clamped_relu2 quantize sync");
            std::vector<uint8_t> q_ref(nq), q_fused(nq);
            cudaMemcpy(q_ref.data(), dq_ref, nq, cudaMemcpyDeviceToHost);
            cudaMemcpy(q_fused.data(), dq_fused, nq, cudaMemcpyDeviceToHost);
            ok = ok && std::memcmp(q_ref.data(), q_fused.data(), nq) == 0;
            std::vector<float> x_back(x.size());
            cudaMemcpy(x_back.data(), dx, x.size() * 4, cudaMemcpyDeviceToHost);
            ok = ok && std::memcmp(x.data(), x_back.data(), x.size() * 4) == 0;
            if (!ok) {
                std::printf("FAIL clamped_relu2_quantize type %d shape %lld x %lld (ld %lld)\n", (int) t,
                            (long long) rows, (long long) cols, (long long) ld);
                ++failures;
            }
            cudaFree(dx); cudaFree(dh); cudaFree(dq_ref); cudaFree(dq_fused);
        };
        for (ggml_type t : d4_types) {
            check(halo::prefill::mmq::q8_1_layout((int) t) == 0, "D4 test type reports layout 0");
            run(t, shapes[0]);
        }
        for (const Shape& sh : shapes) run(GGML_TYPE_Q8_0, sh);
        for (ggml_type t : other_types) {
            if (halo::prefill::mmq::supported((int) t))
                check(halo::prefill::mmq::q8_1_layout((int) t) != 0, "non-D4 test type reports a non-D4 layout");
            const size_t nq = halo::prefill::mmq::q8_bytes(3, 132);
            uint8_t* dq = nullptr;
            check(cudaMalloc(&dq, nq) == cudaSuccess, "non-D4 refusal allocation");
            cudaMemset(dq, 0x5a, nq);
            const bool handled = halo::prefill::mmq::clamped_relu2_quantize(nullptr, dq, (int) t, 132, 132, 3, nullptr);
            cudaDeviceSynchronize();
            std::vector<uint8_t> q(nq);
            cudaMemcpy(q.data(), dq, nq, cudaMemcpyDeviceToHost);
            bool untouched = true;
            for (uint8_t v : q) untouched = untouched && v == 0x5a;
            check(!handled && untouched, "non-D4 type refused without launching (buffer untouched)");
            cudaFree(dq);
        }
    }

    {
        constexpr int rows = 5, cols = 256;
        auto gen = rng;
        std::vector<uint16_t> w((size_t) rows * cols);
        for (auto& v : w) v = halo::kernels::bf16_from_f32(dist(gen) * 6.f);
        halo::models::mistral5::bf16x::HostTensor packed;
        std::string err;
        check(halo::models::mistral5::bf16x::encode_host_device(w.data(), cols, rows, false, packed, err) == 0 &&
                  err.empty(),
              "BF16X device layout encodes");
        const size_t qbytes = (size_t) rows * cols / 32 * 34;
        uint8_t *dblocks = nullptr, *dq0 = nullptr, *dq1 = nullptr;
        uint16_t* dbf = nullptr;
        check(cudaMalloc(&dblocks, packed.blocks.size()) == cudaSuccess &&
                  cudaMalloc(&dbf, w.size() * 2) == cudaSuccess && cudaMalloc(&dq0, qbytes) == cudaSuccess &&
                  cudaMalloc(&dq1, qbytes) == cudaSuccess,
              "fused BF16X Q8_0 allocations");
        cudaMemcpy(dblocks, packed.blocks.data(), packed.blocks.size(), cudaMemcpyHostToDevice);
        halo::models::mistral5::kernels::Bf16xWeight bw;
        bw.blocks = dblocks;
        bw.row_blocks = (int) packed.row_blocks;
        bw.lossless = false;
        bf16x_to_q8_0(bw, dq0, cols, rows, nullptr);
        bf16x_to_bf16(bw, dbf, cols, rows, nullptr);
        bf16_to_q8_0(dbf, (int64_t) rows * cols, dq1, nullptr);
        check(cudaDeviceSynchronize() == cudaSuccess, "fused BF16X Q8_0 sync");
        std::vector<uint8_t> q0(qbytes), q1(qbytes);
        cudaMemcpy(q0.data(), dq0, qbytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(q1.data(), dq1, qbytes, cudaMemcpyDeviceToHost);
        check(q0 == q1, "BF16X fused Q8_0 blocks match decode then quantize");
        cudaFree(dblocks); cudaFree(dbf); cudaFree(dq0); cudaFree(dq1);
    }

    if (halo::prefill::mmq::fits(GGML_TYPE_Q8_0, 256)) {
        constexpr int rows = 1024, n_in = 768, n_out = 256;
        auto gen = rng;
        std::vector<uint16_t> w((size_t) n_out * n_in), x16((size_t) rows * n_in);
        std::vector<float> wf(w.size()), xf(x16.size());
        for (size_t i = 0; i < w.size(); ++i) {
            w[i] = halo::kernels::bf16_from_f32(dist(gen) * 0.1f);
            wf[i] = halo::kernels::f32_from_bf16(w[i]);
        }
        for (size_t i = 0; i < x16.size(); ++i) {
            x16[i] = halo::kernels::bf16_from_f32(dist(gen));
            xf[i] = halo::kernels::f32_from_bf16(x16[i]);
        }
        const size_t wbytes = (size_t) n_in / 32 * n_out * 34;
        const size_t xbytes = halo::prefill::mmq::q8_bytes(rows, n_in);
        uint16_t *dw = nullptr, *dx = nullptr;
        uint8_t *dq8 = nullptr, *dxq = nullptr;
        float* dy = nullptr;
        int32_t *dids = nullptr, *dbounds = nullptr;
        check(cudaMalloc(&dw, w.size() * 2) == cudaSuccess && cudaMalloc(&dx, x16.size() * 2) == cudaSuccess &&
                  cudaMalloc(&dq8, wbytes) == cudaSuccess && cudaMalloc(&dxq, xbytes) == cudaSuccess &&
                  cudaMalloc(&dy, (size_t) rows * n_out * 4) == cudaSuccess &&
                  cudaMalloc(&dids, rows * 4) == cudaSuccess && cudaMalloc(&dbounds, 2 * 4) == cudaSuccess,
              "Q8_0 MMQ product allocations");
        cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x16.data(), x16.size() * 2, cudaMemcpyHostToDevice);
        bf16_to_q8_0(dw, (int64_t) n_in * n_out, dq8, nullptr);
        halo::prefill::mmq::quantize_bf16(dx, dxq, n_in, rows, nullptr);
        halo::prefill::mmq::iota(dids, rows, nullptr);
        kernels::q8_set_bounds(dbounds, rows, nullptr);
        halo::prefill::mmq::load(GGML_TYPE_Q8_0, n_out);
        halo::prefill::mmq::Context ctx;
        halo::prefill::mmq::Product p;
        p.w = dq8;
        p.type = GGML_TYPE_Q8_0;
        p.w_rows = n_out;
        p.w_cols = n_in;
        p.expert_bytes = wbytes;
        p.n = 1;
        p.xq = dxq;
        p.bounds = dbounds;
        p.ids = dids;
        p.total_rows = rows;
        p.max_rows = rows;
        p.dst = dy;
        p.ld_dst = n_out;
        ctx.run(p, nullptr);
        check(cudaDeviceSynchronize() == cudaSuccess, "Q8_0 MMQ product sync");
        std::vector<float> y((size_t) rows * n_out);
        cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
        double err2 = 0, ref2 = 0;
        for (int row : {0, 1, 17, 511, 1023}) {
            for (int o = 0; o < n_out; ++o) {
                double acc = 0;
                for (int k = 0; k < n_in; ++k)
                    acc += (double) wf[(size_t) o * n_in + k] * xf[(size_t) row * n_in + k];
                const double d = y[(size_t) row * n_out + o] - acc;
                err2 += d * d;
                ref2 += acc * acc;
            }
        }
        check(ref2 > 0 && err2 < 0.0004 * ref2, "Q8_0 MMQ product stays near the BF16 reference");
        cudaFree(dw); cudaFree(dx); cudaFree(dq8); cudaFree(dxq); cudaFree(dy); cudaFree(dids); cudaFree(dbounds);
    }

    {
        constexpr int width = 3072, cols[] = {3072, 9216, 4608, 1536, 24, 72};
        constexpr int total = 18528;
        std::vector<uint16_t> w(total * width);
        std::vector<float> x(8 * width), ref(8 * total), got(8 * total);
        auto gen = rng;
        for (auto& v : w) v = halo::kernels::bf16_from_f32(dist(gen));
        for (auto& v : x) v = dist(gen);
        uint16_t* dw = nullptr;
        float *dx = nullptr, *out = nullptr;
        if (cudaMalloc(&dw, w.size() * sizeof(uint16_t)) != cudaSuccess ||
            cudaMalloc(&dx, x.size() * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&out, ref.size() * sizeof(float)) != cudaSuccess) return 1;
        check(cudaMemcpy(dw, w.data(), w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess, "GDP weights");
        check(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "GDP input");
        GdpProjections m{};
        for (int i = 0, off = 0; i < 6; ++i) {
            m.weights[i] = dw + off * width;
            m.outputs[i] = out + 8 * off;
            off += cols[i];
        }
        const size_t bytes = got.size() * sizeof(float);
        for (int rows = 1; rows <= 8; ++rows) {
            check(cudaMemset(out, 0, bytes) == cudaSuccess, "clear separate GDP outputs");
            for (int i = 0; i < 6; ++i)
                halo::kernels::bf16_proj(m.weights[i], dx, m.outputs[i], width, cols[i], rows, nullptr);
            check(cudaMemcpy(ref.data(), out, bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "separate GDP readback");
            check(cudaMemset(out, 0, bytes) == cudaSuccess, "clear fused GDP outputs");
            gdp_project_window(m, dx, rows, nullptr);
            check(cudaMemcpy(got.data(), out, bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "fused GDP readback");
            check(std::memcmp(ref.data(), got.data(), bytes) == 0, "six GDP projections match bitwise including tails");
        }
        cudaFree(dw); cudaFree(dx); cudaFree(out);
    }

    {
        constexpr int n_in = 1536, n_out = 2048, rows = 4;
        std::vector<uint16_t> w((size_t) n_in * n_out);
        std::vector<float> x((size_t) rows * n_in), got((size_t) rows * n_out), ref((size_t) rows * n_out);
        auto gen = rng;
        for (uint16_t& v : w) v = halo::kernels::bf16_from_f32(dist(gen));
        for (float& v : x) v = dist(gen);
        uint16_t* dw = nullptr;
        float *dx = nullptr, *dy = nullptr, *dr = nullptr;
        check(cudaMalloc((void**) &dw, w.size() * 2) == cudaSuccess && cudaMalloc((void**) &dx, x.size() * 4) == cudaSuccess &&
                  cudaMalloc((void**) &dy, got.size() * 4) == cudaSuccess && cudaMalloc((void**) &dr, ref.size() * 4) == cudaSuccess,
              "alloc small-row BF16 projection");
        cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        bf16_proj_small_rows(dw, dx, dy, n_in, n_out, rows, nullptr);
        halo::kernels::bf16_proj(dw, dx, dr, n_in, n_out, rows, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(ref.data(), dr, ref.size() * 4, cudaMemcpyDeviceToHost);
        double err2 = 0, ref2 = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double diff = got[i] - ref[i];
            err2 += diff * diff;
            ref2 += (double) ref[i] * ref[i];
        }
        check(ref2 > 0 && err2 < 1e-10 * ref2, "small-row BF16 projection close to bf16_proj");
        const std::vector<float> got3 = got;
        bf16_proj_small_rows(dw, dx, dy, n_in, n_out, 1, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(got.data(), dy, (size_t) n_out * 4, cudaMemcpyDeviceToHost);
        check(std::memcmp(got.data(), got3.data(), (size_t) n_out * 4) == 0,
              "small-row BF16 projection columns match a single call");
        ::halo::kernels::bf16_proj(dw, dx, dr, n_in, n_out, rows, nullptr);
        clamped_relu2(dr, rows * n_out, dr, nullptr);
        bf16_proj_small_rows_relu2(dw, dx, dy, n_in, n_out, rows, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(ref.data(), dr, ref.size() * 4, cudaMemcpyDeviceToHost);
        check(std::memcmp(got.data(), ref.data(), got.size() * 4) == 0,
              "fused clamped_relu2 projection matches separate projection and activation bitwise");
        cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(dr);
    }

    // Small-row BF16 projection for every row count 1..8: each column bitwise equals the single-row call.
    {
        constexpr int n_in = 1536, n_out = 2048, max_rows = 8;
        std::vector<uint16_t> w((size_t) n_in * n_out);
        std::vector<float> x((size_t) max_rows * n_in), y((size_t) max_rows * n_out), one((size_t) max_rows * n_out);
        auto gen = rng;
        for (uint16_t& v : w) v = halo::kernels::bf16_from_f32(dist(gen));
        for (float& v : x) v = dist(gen);
        uint16_t* dw = nullptr;
        float *dx = nullptr, *dy = nullptr, *d1 = nullptr;
        check(cudaMalloc((void**) &dw, w.size() * 2) == cudaSuccess && cudaMalloc((void**) &dx, x.size() * 4) == cudaSuccess &&
                  cudaMalloc((void**) &dy, y.size() * 4) == cudaSuccess && cudaMalloc((void**) &d1, one.size() * 4) == cudaSuccess,
              "alloc small-row BF16 T=1..8 buffers");
        cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        for (int T = 1; T <= max_rows; ++T) {
            const size_t n = (size_t) T * n_out;
            bf16_proj_small_rows(dw, dx, dy, n_in, n_out, T, nullptr);
            for (int t = 0; t < T; ++t)
                bf16_proj_small_rows(dw, dx + (size_t) t * n_in, d1 + (size_t) t * n_out, n_in, n_out, 1, nullptr);
            cudaDeviceSynchronize();
            cudaMemcpy(y.data(), dy, n * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(one.data(), d1, n * 4, cudaMemcpyDeviceToHost);
            bool ok = std::memcmp(y.data(), one.data(), n * 4) == 0;
            bf16_proj_small_rows_relu2(dw, dx, dy, n_in, n_out, T, nullptr);
            for (int t = 0; t < T; ++t)
                bf16_proj_small_rows_relu2(dw, dx + (size_t) t * n_in, d1 + (size_t) t * n_out, n_in, n_out, 1,
                                           nullptr);
            cudaDeviceSynchronize();
            cudaMemcpy(y.data(), dy, n * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(one.data(), d1, n * 4, cudaMemcpyDeviceToHost);
            ok = ok && std::memcmp(y.data(), one.data(), n * 4) == 0;
            if (!ok) std::printf("FAIL small-row BF16 T=%d\n", T);
            check(ok, "small-row BF16 T=1..8 columns bitwise equal single-row calls");
        }
        cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(d1);
    }

    // Small-row BF16 projection across output layouts (OR tails and shared staging) and the fused relu2 epilogue.
    {
        struct SmallShape {
            int n_in, n_out;
        };
        const SmallShape shapes[] = {{8, 1024},    {136, 1025},  {520, 1030},  {1536, 2048}, {3072, 1024},
                                     {3072, 1031}, {8192, 1040}, {8320, 1024}, {8448, 1024}, {12288, 1024}};
        for (const SmallShape& s : shapes) {
            constexpr int max_rows = 8;
            std::vector<uint16_t> w((size_t) s.n_in * s.n_out);
            std::vector<float> x((size_t) max_rows * s.n_in);
            auto gen = rng;
            for (uint16_t& v : w) v = halo::kernels::bf16_from_f32(dist(gen));
            for (float& v : x) v = dist(gen);
            uint16_t* dw = nullptr;
            float *dx = nullptr, *dy = nullptr, *d1 = nullptr;
            const size_t max_out = (size_t) max_rows * s.n_out;
            if (cudaMalloc((void**) &dw, w.size() * 2) != cudaSuccess ||
                cudaMalloc((void**) &dx, x.size() * 4) != cudaSuccess ||
                cudaMalloc((void**) &dy, max_out * 4) != cudaSuccess ||
                cudaMalloc((void**) &d1, max_out * 4) != cudaSuccess) {
                check(false, "alloc small-row BF16 layout sweep buffers");
                cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(d1);
                continue;
            }
            cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
            std::vector<float> y(max_out), one(max_out), fused(max_out);
            bool plain_ok = true, relu_ok = true, epilogue_ok = true;
            for (int T = 1; T <= max_rows && plain_ok && relu_ok && epilogue_ok; ++T) {
                const size_t n = (size_t) T * s.n_out;
                bf16_proj_small_rows(dw, dx, dy, s.n_in, s.n_out, T, nullptr);
                for (int t = 0; t < T; ++t)
                    bf16_proj_small_rows(dw, dx + (size_t) t * s.n_in, d1 + (size_t) t * s.n_out, s.n_in, s.n_out,
                                         1, nullptr);
                cudaDeviceSynchronize();
                cudaMemcpy(y.data(), dy, n * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(one.data(), d1, n * 4, cudaMemcpyDeviceToHost);
                plain_ok = plain_ok && std::memcmp(y.data(), one.data(), n * 4) == 0;
                bf16_proj_small_rows_relu2(dw, dx, dy, s.n_in, s.n_out, T, nullptr);
                cudaDeviceSynchronize();
                cudaMemcpy(one.data(), dy, n * 4, cudaMemcpyDeviceToHost);
                for (int t = 0; t < T; ++t)
                    bf16_proj_small_rows_relu2(dw, dx + (size_t) t * s.n_in, d1 + (size_t) t * s.n_out, s.n_in,
                                               s.n_out, 1, nullptr);
                cudaDeviceSynchronize();
                cudaMemcpy(fused.data(), d1, n * 4, cudaMemcpyDeviceToHost);
                relu_ok = relu_ok && std::memcmp(one.data(), fused.data(), n * 4) == 0;
                bf16_proj_small_rows(dw, dx, dy, s.n_in, s.n_out, T, nullptr);
                cudaDeviceSynchronize();
                clamped_relu2(dy, (int) n, dy, nullptr);
                cudaDeviceSynchronize();
                cudaMemcpy(fused.data(), dy, n * 4, cudaMemcpyDeviceToHost);
                epilogue_ok = epilogue_ok && std::memcmp(one.data(), fused.data(), n * 4) == 0;
            }
            if (!plain_ok || !relu_ok || !epilogue_ok)
                std::printf("  small-row BF16 layout %d x %d: plain %d relu %d epilogue %d\n", s.n_in, s.n_out,
                            plain_ok, relu_ok, epilogue_ok);
            check(plain_ok && relu_ok && epilogue_ok,
                  "small-row BF16 layouts and relu2 epilogue match per-column calls bitwise");
            cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(d1);
        }
    }

    // bf16_proj default path against bf16_gemv_fp32_mmvf_multi across block-256 fast shapes and fallbacks.
    {
        struct ProjShape {
            int n_in, n_out;
        };
        const ProjShape shapes[] = {{512, 512},  {768, 512},  {1024, 128}, {1536, 1025}, {2080, 512},
                                    {3072, 4},   {3072, 128}, {3072, 768}, {3072, 2048}, {4096, 3072}};
        for (const ProjShape& s : shapes) {
            constexpr int max_rows = 8;
            std::vector<uint16_t> w((size_t) s.n_in * s.n_out);
            std::vector<float> x((size_t) max_rows * s.n_in);
            auto gen = rng;
            for (uint16_t& v : w) v = halo::kernels::bf16_from_f32(dist(gen));
            for (float& v : x) v = dist(gen);
            uint16_t* dw = nullptr;
            float *dx = nullptr, *dy = nullptr, *dr = nullptr;
            const size_t max_out = (size_t) max_rows * s.n_out;
            if (cudaMalloc((void**) &dw, w.size() * 2) != cudaSuccess ||
                cudaMalloc((void**) &dx, x.size() * 4) != cudaSuccess ||
                cudaMalloc((void**) &dy, max_out * 4) != cudaSuccess ||
                cudaMalloc((void**) &dr, max_out * 4) != cudaSuccess) {
                check(false, "alloc bf16_proj parity buffers");
                cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(dr);
                continue;
            }
            cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
            std::vector<float> y(max_out), r(max_out);
            bool ok = true;
            for (int T = 1; T <= max_rows && ok; ++T) {
                const size_t n = (size_t) T * s.n_out;
                halo::kernels::bf16_proj(dw, dx, dy, s.n_in, s.n_out, T, nullptr);
                halo::kernels::bf16_gemv_fp32_mmvf_multi(dx, s.n_in, dw, dr, s.n_out, s.n_in, s.n_out, T, nullptr);
                cudaDeviceSynchronize();
                cudaMemcpy(y.data(), dy, n * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(r.data(), dr, n * 4, cudaMemcpyDeviceToHost);
                ok = std::memcmp(y.data(), r.data(), n * 4) == 0;
            }
            if (!ok) std::printf("  bf16_proj parity mismatch %d x %d\n", s.n_in, s.n_out);
            check(ok, "bf16_proj default matches bf16_gemv_fp32_mmvf_multi bitwise");
            cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(dr);
        }
    }

    {
        for (const int n_out : {512, 4096, 8192}) {
            const int n_in = 3072, rows = 3;
            std::vector<uint8_t> codes((size_t) n_in * n_out), scales((size_t) (n_in / 32) * n_out);
            std::vector<float> x((size_t) rows * n_in), y((size_t) rows * n_out), one((size_t) rows * n_out);
            auto gen = rng;
            for (uint8_t& v : codes) v = (uint8_t) (gen() & 0x7f);
            for (uint8_t& v : scales) v = (uint8_t) (120 + (gen() % 8));
            for (float& v : x) v = dist(gen);
            uint8_t *dc = nullptr, *ds = nullptr;
            float *dx = nullptr, *dy = nullptr, *d1 = nullptr;
            check(cudaMalloc((void**) &dc, codes.size()) == cudaSuccess && cudaMalloc((void**) &ds, scales.size()) == cudaSuccess &&
                      cudaMalloc((void**) &dx, x.size() * 4) == cudaSuccess && cudaMalloc((void**) &dy, y.size() * 4) == cudaSuccess &&
                      cudaMalloc((void**) &d1, one.size() * 4) == cudaSuccess,
                  "alloc MXFP8 multi-row projection");
            cudaMemcpy(dc, codes.data(), codes.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(ds, scales.data(), scales.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
            mxfp8_proj(dc, ds, dx, dy, n_in, n_out, rows, nullptr);
            for (int t = 0; t < rows; ++t)
                mxfp8_proj(dc, ds, dx + (size_t) t * n_in, d1 + (size_t) t * n_out, n_in, n_out, 1, nullptr);
            cudaDeviceSynchronize();
            cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(one.data(), d1, one.size() * 4, cudaMemcpyDeviceToHost);
            bool bits = true;
            for (size_t i = 0; i < y.size(); ++i) bits = bits && same_bits(y[i], one[i]);
            check(bits, "MXFP8 multi-row projection columns match single-row calls");
            cudaFree(dc); cudaFree(ds); cudaFree(dx); cudaFree(dy); cudaFree(d1);
        }
    }

    {
        constexpr int qC = 3072, kC = 9216, vC = 4608;
        constexpr int qH = 3 * qC, kH = 3 * kC, vH = 3 * vC;
        constexpr int convLayer = qH + kH + vH;
        constexpr int slotStride = 2 * convLayer;
        constexpr int gdpIndex = 1;
        auto gen = rng;
        std::vector<uint16_t> qw((size_t) qC * 4), kw((size_t) kC * 4), vw((size_t) vC * 4);
        for (uint16_t& v : qw) v = halo::kernels::bf16_from_f32(dist(gen));
        for (uint16_t& v : kw) v = halo::kernels::bf16_from_f32(dist(gen));
        for (uint16_t& v : vw) v = halo::kernels::bf16_from_f32(dist(gen));
        std::vector<float> hist0(convLayer);
        for (float& v : hist0) v = dist(gen);
        std::vector<float> qraw(8 * qC), kraw(8 * kC), vraw(8 * vC);
        for (float& v : qraw) v = dist(gen);
        for (float& v : kraw) v = dist(gen);
        for (float& v : vraw) v = dist(gen);
        uint16_t *dqw = nullptr, *dkw = nullptr, *dvw = nullptr;
        float *dhist = nullptr, *dqraw = nullptr, *dkraw = nullptr, *dvraw = nullptr;
        float *dqout = nullptr, *dkout = nullptr, *dvout = nullptr;
        float *dqoutRef = nullptr, *dkoutRef = nullptr, *dvoutRef = nullptr;
        float *dslots = nullptr, *dslotsRef = nullptr;
        const size_t histBytes = hist0.size() * sizeof(float);
        const size_t slotBytes = (size_t) 8 * slotStride * sizeof(float);
        check(cudaMalloc((void**) &dqw, qw.size() * 2) == cudaSuccess &&
                  cudaMalloc((void**) &dkw, kw.size() * 2) == cudaSuccess &&
                  cudaMalloc((void**) &dvw, vw.size() * 2) == cudaSuccess &&
                  cudaMalloc((void**) &dhist, histBytes) == cudaSuccess &&
                  cudaMalloc((void**) &dqraw, qraw.size() * 4) == cudaSuccess &&
                  cudaMalloc((void**) &dkraw, kraw.size() * 4) == cudaSuccess &&
                  cudaMalloc((void**) &dvraw, vraw.size() * 4) == cudaSuccess &&
                  cudaMalloc((void**) &dqout, qraw.size() * 4) == cudaSuccess &&
                  cudaMalloc((void**) &dkout, kraw.size() * 4) == cudaSuccess &&
                  cudaMalloc((void**) &dvout, vraw.size() * 4) == cudaSuccess &&
                  cudaMalloc((void**) &dqoutRef, qraw.size() * 4) == cudaSuccess &&
                  cudaMalloc((void**) &dkoutRef, kraw.size() * 4) == cudaSuccess &&
                  cudaMalloc((void**) &dvoutRef, vraw.size() * 4) == cudaSuccess &&
                  cudaMalloc((void**) &dslots, slotBytes) == cudaSuccess &&
                  cudaMalloc((void**) &dslotsRef, slotBytes) == cudaSuccess,
              "allocate fused QKV test buffers");
        check(cudaMemcpy(dqw, qw.data(), qw.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(dkw, kw.data(), kw.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(dvw, vw.data(), vw.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(dqraw, qraw.data(), qraw.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(dkraw, kraw.data(), kraw.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(dvraw, vraw.data(), vraw.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess,
              "upload fused QKV inputs");
        std::vector<float> histGot((size_t) convLayer), outGot((size_t) 8 * convLayer);
        for (int T : {1, 2, 4, 8}) {
            const bool useSlots = T > 1;
            const size_t stride = useSlots ? slotStride : 0;
            check(cudaMemcpy(dhist, hist0.data(), histBytes, cudaMemcpyHostToDevice) == cudaSuccess,
                  "restore QKV history");
            cudaMemset(dqoutRef, 0, qraw.size() * 4);
            cudaMemset(dkoutRef, 0, kraw.size() * 4);
            cudaMemset(dvoutRef, 0, vraw.size() * 4);
            cudaMemset(dslotsRef, 0, slotBytes);
            if (T == 1) {
                conv4_silu(dqraw, dhist, dqw, qC, dqoutRef, nullptr);
                conv4_silu(dkraw, dhist + qH, dkw, kC, dkoutRef, nullptr);
                conv4_silu(dvraw, dhist + qH + kH, dvw, vC, dvoutRef, nullptr);
            } else {
                conv4_silu_window(dqraw, dhist, dqw, qC, dqoutRef, dslotsRef, stride, gdpIndex, T, nullptr);
                conv4_silu_window(dkraw, dhist + qH, dkw, kC, dkoutRef, dslotsRef, stride, gdpIndex, T, nullptr);
                conv4_silu_window(dvraw, dhist + qH + kH, dvw, vC, dvoutRef, dslotsRef, stride, gdpIndex, T, nullptr);
            }
            std::vector<float> histRef((size_t) convLayer), outRef((size_t) T * convLayer);
            std::vector<float> slotRef((size_t) T * slotStride);
            check(cudaMemcpy(histRef.data(), dhist, histBytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(outRef.data(), dqoutRef, (size_t) T * qC * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(outRef.data() + (size_t) T * qC, dkoutRef, (size_t) T * kC * 4,
                                 cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(outRef.data() + (size_t) T * (qC + kC), dvoutRef, (size_t) T * vC * 4,
                                 cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(slotRef.data(), dslotsRef, (size_t) T * slotStride * 4,
                                 cudaMemcpyDeviceToHost) == cudaSuccess,
                  "read separate QKV outputs");
            check(cudaMemcpy(dhist, hist0.data(), histBytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemset(dqout, 0, qraw.size() * 4) == cudaSuccess &&
                      cudaMemset(dkout, 0, kraw.size() * 4) == cudaSuccess &&
                      cudaMemset(dvout, 0, vraw.size() * 4) == cudaSuccess &&
                      cudaMemset(dslots, 0, slotBytes) == cudaSuccess,
                  "clear fused QKV outputs");
            conv4_silu_qkv_window({dqraw, dkraw, dvraw, dhist, dhist + qH, dhist + qH + kH, dqw, dkw, dvw,
                                   dqout, dkout, dvout}, useSlots ? dslots : nullptr, stride, gdpIndex, T, nullptr);
            check(cudaMemcpy(histGot.data(), dhist, histBytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(outGot.data(), dqout, (size_t) T * qC * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(outGot.data() + (size_t) T * qC, dkout, (size_t) T * kC * 4,
                                 cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(outGot.data() + (size_t) T * (qC + kC), dvout, (size_t) T * vC * 4,
                                 cudaMemcpyDeviceToHost) == cudaSuccess,
                  "read fused QKV outputs");
            check(std::memcmp(histRef.data(), histGot.data(), histBytes) == 0 &&
                      std::memcmp(outRef.data(), outGot.data(), (size_t) T * convLayer * 4) == 0,
                  "fused QKV matches separate conv windows bitwise");
            if (useSlots) {
                std::vector<float> slotGot((size_t) T * slotStride);
                check(cudaMemcpy(slotGot.data(), dslots, (size_t) T * slotStride * 4,
                                 cudaMemcpyDeviceToHost) == cudaSuccess &&
                          std::memcmp(slotRef.data(), slotGot.data(), (size_t) T * slotStride * 4) == 0,
                      "fused QKV matches separate verification slots bitwise");
            }
        }
        cudaFree(dqw); cudaFree(dkw); cudaFree(dvw); cudaFree(dhist);
        cudaFree(dqraw); cudaFree(dkraw); cudaFree(dvraw);
        cudaFree(dqout); cudaFree(dkout); cudaFree(dvout);
        cudaFree(dqoutRef); cudaFree(dkoutRef); cudaFree(dvoutRef);
        cudaFree(dslots); cudaFree(dslotsRef);
    }

    // BF16 large-block projection: each column bitwise equals bf16_proj on that row alone.
    for (auto [n_in, n_out] : {std::pair<int, int>{3072, 64}, {768, 48}, {12288, 32}, {770, 13}, {64, 9}, {64, 8}, {128, 16}, {192, 16}, {256, 16}, {320, 16}, {448, 16}}) {
        const int T = 33;
        std::vector<uint16_t> w((size_t) n_in * n_out);
        for (uint16_t& v : w) v = (uint16_t) ((rng() & 0x3fff) | 0x3c00);  // values near 1.0
        std::vector<float> x((size_t) T * n_in), y((size_t) T * n_out), ref((size_t) T * n_out);
        for (float& v : x) v = dist(rng);
        uint16_t* dw = nullptr;
        float *dx = nullptr, *dy = nullptr, *dr = nullptr;
        check(cudaMalloc((void**) &dw, w.size() * 2) == cudaSuccess, "malloc w");
        check(cudaMalloc((void**) &dx, x.size() * 4) == cudaSuccess, "malloc x");
        check(cudaMalloc((void**) &dy, y.size() * 4) == cudaSuccess, "malloc y");
        check(cudaMalloc((void**) &dr, ref.size() * 4) == cudaSuccess, "malloc ref");
        cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        bf16_proj_rows(dw, dx, dy, n_in, n_out, T, nullptr);
        for (int t = 0; t < T; ++t) halo::kernels::bf16_proj(dw, dx + (size_t) t * n_in, dr + (size_t) t * n_out, n_in, n_out, 1, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(ref.data(), dr, ref.size() * 4, cudaMemcpyDeviceToHost);
        bool ok = true;
        for (size_t i = 0; i < y.size(); ++i) ok = ok && same_bits(y[i], ref[i]);
        check(ok, "bf16_proj_rows bitwise equals bf16_proj per column");
        cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(dr);
    }

    // Split-BF16 tensor projection: two activation terms with FP32 sums stay near the exact row projection.
    {
        const int n_in = 3072, n_out = 3072, T = 1023;
        std::vector<uint16_t> w((size_t) n_in * n_out);
        for (uint16_t& v : w) v = halo::kernels::bf16_from_f32(dist(rng));
        std::vector<float> x((size_t) T * n_in), ref((size_t) T * n_out), got((size_t) T * n_out);
        for (float& v : x) v = dist(rng);
        uint16_t *dw = nullptr, *xhi = nullptr, *xlo = nullptr;
        float *dx = nullptr, *dr = nullptr, *dy = nullptr;
        check(cudaMalloc((void**) &dw, w.size() * 2) == cudaSuccess &&
                  cudaMalloc((void**) &dx, x.size() * 4) == cudaSuccess &&
                  cudaMalloc((void**) &dr, ref.size() * 4) == cudaSuccess &&
                  cudaMalloc((void**) &dy, got.size() * 4) == cudaSuccess &&
                  cudaMalloc((void**) &xhi, (size_t) T * n_in * 2) == cudaSuccess &&
                  cudaMalloc((void**) &xlo, (size_t) T * n_in * 2) == cudaSuccess,
              "malloc split projection buffers");
        cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        bf16_proj_rows(dw, dx, dr, n_in, n_out, T, nullptr);
        cublasHandle_t handle;
        check(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS, "split projection cublas handle");
        f32_to_bf16_split(dx, xhi, xlo, (int64_t) T * n_in, nullptr);
        const float alpha = 1.f;
        auto gemm = [&](const uint16_t* q, float beta) {
            return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n_out, T, n_in, &alpha, dw, CUDA_R_16BF, n_in, q,
                                CUDA_R_16BF, n_in, &beta, dy, CUDA_R_32F, n_out, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
        };
        check(gemm(xhi, 0.f) && gemm(xlo, 1.f), "split projection two terms");
        cudaDeviceSynchronize();
        cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(ref.data(), dr, ref.size() * 4, cudaMemcpyDeviceToHost);
        double err2 = 0, ref2 = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double diff = got[i] - ref[i];
            err2 += diff * diff;
            ref2 += (double) ref[i] * ref[i];
        }
        std::printf("split tensor projection relative L2: %.6g\n", std::sqrt(err2 / ref2));
        check(ref2 > 0 && err2 < 1e-10 * ref2, "split tensor projection relative L2 below 1e-5");
        cublasDestroy(handle);
        cudaFree(dw); cudaFree(dx); cudaFree(dr); cudaFree(dy); cudaFree(xhi); cudaFree(xlo);
    }

    // MXFP8 large-block projection: rows kernel bitwise equals 8-row kernels.
    {
        const int n_in = 3072, n_out = 64, T = 19;
        std::vector<uint8_t> codes((size_t) n_in * n_out), scales((size_t) (n_in / 32) * n_out);
        for (uint8_t& v : codes) v = (uint8_t) (rng() & 0x7f);
        for (uint8_t& v : scales) v = (uint8_t) (120 + (rng() % 8));
        std::vector<float> x((size_t) T * n_in), y((size_t) T * n_out), ref((size_t) T * n_out);
        for (float& v : x) v = dist(rng);
        uint8_t *dc = nullptr, *ds = nullptr;
        float *dx = nullptr, *dy = nullptr, *dr = nullptr;
        check(cudaMalloc((void**) &dc, codes.size()) == cudaSuccess, "malloc codes");
        check(cudaMalloc((void**) &ds, scales.size()) == cudaSuccess, "malloc scales");
        check(cudaMalloc((void**) &dx, x.size() * 4) == cudaSuccess, "malloc x");
        check(cudaMalloc((void**) &dy, y.size() * 4) == cudaSuccess, "malloc y");
        check(cudaMalloc((void**) &dr, ref.size() * 4) == cudaSuccess, "malloc ref");
        cudaMemcpy(dc, codes.data(), codes.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(ds, scales.data(), scales.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        mxfp8_proj(dc, ds, dx, dy, n_in, n_out, T, nullptr);
        for (int t0 = 0; t0 < T; t0 += 8) {
            const int n = T - t0 < 8 ? T - t0 : 8;
            mxfp8_proj(dc, ds, dx + (size_t) t0 * n_in, dr + (size_t) t0 * n_out, n_in, n_out, n, nullptr);
        }
        cudaDeviceSynchronize();
        cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(ref.data(), dr, ref.size() * 4, cudaMemcpyDeviceToHost);
        bool ok = true;
        for (size_t i = 0; i < y.size(); ++i) ok = ok && same_bits(y[i], ref[i]);
        check(ok, "mxfp8_proj rows bitwise equals 8-row calls");
        cudaFree(dc); cudaFree(ds); cudaFree(dx); cudaFree(dy); cudaFree(dr);
    }

    // Grouped MXFP4 experts: w1_group/w2_group/combine bitwise equals mxfp4_expert_ffn per row.
    {
        constexpr int kBlob = 3342336, kTopk = 10, T = 11, latent = 768, hidden = 4096, n_blob = 3;
        std::vector<uint8_t> blobs((size_t) n_blob * kBlob);
        for (uint8_t& v : blobs) v = (uint8_t) (rng() & 0xff);
        for (int b = 0; b < n_blob; ++b) {
            // valid UE8M0 scale exponents across the blob
            const size_t w1s = (size_t) b * kBlob + 4096 * 384;
            for (size_t i = 0; i < 4096 * 24; ++i) blobs[w1s + i] = (uint8_t) (125 + (rng() % 6));
            const size_t w2s = (size_t) b * kBlob + 4096 * 384 + 4096 * 24 + 768 * 2048;
            for (size_t i = 0; i < 768 * 128; ++i) blobs[w2s + i] = (uint8_t) (125 + (rng() % 6));
        }
        uint8_t* dblobs = nullptr;
        check(cudaMalloc((void**) &dblobs, blobs.size()) == cudaSuccess, "malloc blobs");
        cudaMemcpy(dblobs, blobs.data(), blobs.size(), cudaMemcpyHostToDevice);
        std::vector<int32_t> ids((size_t) T * kTopk);
        for (int r = 0; r < T; ++r)
            for (int s = 0; s < kTopk; ++s) ids[(size_t) r * kTopk + s] = (r * 3 + s) % n_blob;
        std::vector<float> x((size_t) T * latent), w((size_t) T * kTopk), out_old((size_t) T * latent), out_new((size_t) T * latent);
        for (float& v : x) v = dist(rng) * 0.1f;
        for (float& v : w) v = std::fabs(dist(rng));
        float *dx = nullptr, *dw = nullptr, *dold = nullptr, *dh = nullptr, *dpart = nullptr, *dhscr = nullptr;
        check(cudaMalloc((void**) &dx, x.size() * 4) == cudaSuccess, "malloc x");
        check(cudaMalloc((void**) &dw, w.size() * 4) == cudaSuccess, "malloc w");
        check(cudaMalloc((void**) &dold, out_old.size() * 4) == cudaSuccess, "malloc old");
        check(cudaMalloc((void**) &dh, (size_t) 128 * hidden * 4) == cudaSuccess, "malloc group h");
        check(cudaMalloc((void**) &dpart, (size_t) T * kTopk * latent * 4) == cudaSuccess, "malloc partials");
        check(cudaMalloc((void**) &dhscr, (size_t) kTopk * hidden * 4) == cudaSuccess, "malloc scratch");
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
        uint64_t* dptr = nullptr;
        int32_t* drows = nullptr;
        int32_t* dent = nullptr;
        uint64_t* dblobptr = nullptr;
        check(cudaMalloc((void**) &dptr, kTopk * 8) == cudaSuccess, "malloc ptrs");
        const ExpertGroupPlan plan = build_expert_group_plan(ids.data(), T, kTopk, n_blob);
        const int entries = plan.entries;
        check(cudaMalloc((void**) &drows, (size_t) entries * 4) == cudaSuccess, "malloc rows");
        check(cudaMalloc((void**) &dent, (size_t) entries * 4) == cudaSuccess, "malloc entries");
        check(cudaMalloc((void**) &dblobptr, (size_t) entries * 8) == cudaSuccess, "malloc blobptr");
        std::vector<int32_t> rows((size_t) entries), ents((size_t) entries);
        std::vector<uint64_t> bp((size_t) entries);
        for (int i = 0; i < entries; ++i) {
            rows[(size_t) i] = plan.uses[(size_t) i].row;
            ents[(size_t) i] = plan.uses[(size_t) i].row * kTopk + plan.uses[(size_t) i].sel;
            bp[(size_t) i] = (uint64_t) (dblobs + (size_t) plan.uses[(size_t) i].expert * kBlob);
        }
        cudaMemcpy(drows, rows.data(), (size_t) entries * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dent, ents.data(), (size_t) entries * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dblobptr, bp.data(), (size_t) entries * 8, cudaMemcpyHostToDevice);
        // old path
        for (int r = 0; r < T; ++r) {
            std::vector<uint64_t> rowptr((size_t) kTopk);
            for (int s = 0; s < kTopk; ++s) rowptr[(size_t) s] = (uint64_t) (dblobs + (size_t) ids[(size_t) r * kTopk + s] * kBlob);
            cudaMemcpy(dptr, rowptr.data(), (size_t) kTopk * 8, cudaMemcpyHostToDevice);
            mxfp4_expert_ffn((const uint8_t* const*) dptr, kTopk, dx + (size_t) r * latent, dw + (size_t) r * kTopk,
                             latent, hidden, dhscr, dold + (size_t) r * latent, nullptr);
        }
        // grouped path (two chunks of entries to exercise the chunk loop)
        for (int start = 0; start < entries; start += 73) {
            const int count = std::min(73, entries - start);
            mxfp4_expert_w1_group(dblobptr, drows, start, count, dx, dh, latent, hidden, nullptr);
            mxfp4_expert_w2_group(dblobptr, dent, start, count, dh, dpart, latent, hidden, nullptr);
        }
        std::vector<float> got_old((size_t) T * latent), got_new((size_t) T * latent);
        cudaDeviceSynchronize();
        cudaMemcpy(got_old.data(), dold, got_old.size() * 4, cudaMemcpyDeviceToHost);
        float* dnew = nullptr;
        check(cudaMalloc((void**) &dnew, got_new.size() * 4) == cudaSuccess, "malloc new");
        mxfp4_expert_combine(nullptr, dw, dpart, T, kTopk, latent, dnew, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(got_new.data(), dnew, got_new.size() * 4, cudaMemcpyDeviceToHost);
        bool ok = true;
        for (size_t i = 0; i < got_new.size(); ++i) ok = ok && same_bits(got_old[i], got_new[i]);
        check(ok, "grouped MXFP4 experts bitwise equal mxfp4_expert_ffn");
        cublasHandle_t handle;
        uint16_t* scratch = nullptr;
        if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS ||
            cudaMalloc(&scratch, (size_t) (2 * latent + entries) * hidden * sizeof(uint16_t)) != cudaSuccess) return 1;
        std::vector<int32_t> order(entries);
        for (int i = 0; i < entries; ++i) order[ents[i]] = i;
        check(cudaMemcpy(dent, order.data(), entries * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "inverse order");
        for (size_t g = 0; g < plan.group_expert.size(); ++g) {
            const int offset = plan.group_offset[g];
            check(mxfp4_prefill_precise(handle, (const uint8_t*) bp[offset], dx, drows + offset,
                                         plan.group_count[g], scratch, dh, 128, dpart + (size_t) offset * latent, nullptr),
                  "precise tensor expert products");
        }
        mxfp4_expert_combine(dent, dw, dpart, T, kTopk, latent, dnew, nullptr);
        check(cudaMemcpy(got_new.data(), dnew, got_new.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
              "precise tensor readback");
        double precise_err2 = 0, ref2 = 0;
        for (size_t i = 0; i < got_new.size(); ++i) {
            const double diff = got_new[i] - got_old[i];
            precise_err2 += diff * diff;
            ref2 += (double) got_old[i] * got_old[i];
        }
        std::printf("precise tensor experts relative L2: %.6g\n", std::sqrt(precise_err2 / ref2));
        check(ref2 > 0 && precise_err2 < 1e-10 * ref2, "precise tensor prefill relative L2 below 1e-5");
        cudaFree(scratch);
        cublasDestroy(handle);
        cudaFree(dblobs); cudaFree(dx); cudaFree(dw); cudaFree(dold); cudaFree(dnew); cudaFree(dh); cudaFree(dpart); cudaFree(dhscr);
        cudaFree(dptr); cudaFree(drows); cudaFree(dent); cudaFree(dblobptr);
    }
    if (cpu_expert_usable()) {
        constexpr int T = 2, latent = 768, hidden = 4096;
        std::vector<uint8_t> blob((size_t) m5m::kBlobBytes);
        for (uint8_t& v : blob) v = (uint8_t) (rng() & 0xff);
        for (size_t i = 0; i < 4096 * 24; ++i) blob[4096 * 384 + i] = (uint8_t) (125 + (rng() % 6));
        for (size_t i = 0; i < 768 * 128; ++i)
            blob[4096 * 384 + 4096 * 24 + 768 * 2048 + i] = (uint8_t) (125 + (rng() % 6));
        std::vector<float> x((size_t) T * latent), w(T, 1.f), got((size_t) T * latent);
        for (float& v : x) v = dist(rng) * 0.1f;
        const int32_t rows[T] = {0, 1};
        cpu_mxfp4_expert_once(blob.data(), x.data(), rows, T, got.data());
        uint8_t* db = nullptr;
        const uint8_t** dptrs = nullptr;
        float *dx = nullptr, *dw = nullptr, *dout = nullptr, *dh = nullptr;
        check(cudaMalloc((void**) &db, blob.size()) == cudaSuccess &&
                  cudaMalloc((void**) &dptrs, sizeof(*dptrs)) == cudaSuccess &&
                  cudaMalloc((void**) &dx, x.size() * 4) == cudaSuccess &&
                  cudaMalloc((void**) &dw, w.size() * 4) == cudaSuccess &&
                  cudaMalloc((void**) &dout, got.size() * 4) == cudaSuccess &&
                  cudaMalloc((void**) &dh, (size_t) hidden * 4) == cudaSuccess,
              "malloc CPU expert reference");
        cudaMemcpy(db, blob.data(), blob.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dptrs, &db, sizeof(db), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
        for (int t = 0; t < T; ++t)
            mxfp4_expert_ffn(dptrs, 1, dx + (size_t) rows[t] * latent, dw + t, latent, hidden, dh,
                             dout + (size_t) rows[t] * latent, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> ref((size_t) T * latent);
        cudaMemcpy(ref.data(), dout, ref.size() * 4, cudaMemcpyDeviceToHost);
        double err2 = 0, ref2 = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double diff = got[i] - ref[i];
            err2 += diff * diff;
            ref2 += (double) ref[i] * ref[i];
        }
        std::printf("CPU expert relative L2: %.6g\n", std::sqrt(err2 / ref2));
        check(ref2 > 0 && err2 < 1e-10 * ref2, "CPU expert relative L2 below 1e-5");
        std::vector<float> got1(latent);
        cpu_mxfp4_expert_once(blob.data(), x.data(), rows, 1, got1.data());
        double err1 = 0, ref1 = 0;
        for (int i = 0; i < latent; ++i) {
            const double diff = got1[(size_t) i] - ref[(size_t) i];
            err1 += diff * diff;
            ref1 += (double) ref[(size_t) i] * ref[(size_t) i];
        }
        std::printf("CPU expert n=1 relative L2: %.6g\n", std::sqrt(err1 / ref1));
        check(ref1 > 0 && err1 < 1e-10 * ref1, "CPU expert n=1 relative L2 below 1e-5");
        for (int tn : {2, 3, 5, 6, 11, 16, 64}) {
            std::vector<float> xn((size_t) tn * latent, 0.f), gotn((size_t) tn * latent, 0.f);
            for (float& v : xn) v = dist(rng) * 0.1f;
            std::vector<int32_t> rowsn((size_t) tn);
            for (int t = 0; t < tn; ++t) rowsn[(size_t) t] = t;
            cpu_mxfp4_expert_once(blob.data(), xn.data(), rowsn.data(), tn, gotn.data());
            float *dxn = nullptr, *dwn = nullptr, *doutn = nullptr;
            check(cudaMalloc((void**) &dxn, xn.size() * 4) == cudaSuccess &&
                      cudaMalloc((void**) &dwn, (size_t) tn * 4) == cudaSuccess &&
                      cudaMalloc((void**) &doutn, gotn.size() * 4) == cudaSuccess,
                  "malloc CPU n parity reference");
            const std::vector<float> wn((size_t) tn, 1.f);
            cudaMemcpy(dxn, xn.data(), xn.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dwn, wn.data(), (size_t) tn * 4, cudaMemcpyHostToDevice);
            for (int t = 0; t < tn; ++t)
                mxfp4_expert_ffn(dptrs, 1, dxn + (size_t) rowsn[(size_t) t] * latent, dwn + t, latent, hidden, dh,
                                 doutn + (size_t) rowsn[(size_t) t] * latent, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> refn((size_t) tn * latent);
            cudaMemcpy(refn.data(), doutn, refn.size() * 4, cudaMemcpyDeviceToHost);
            double errn = 0, refnn = 0;
            for (size_t i = 0; i < refn.size(); ++i) {
                const double diff = gotn[i] - refn[i];
                errn += diff * diff;
                refnn += (double) refn[i] * refn[i];
            }
            const double rel_l2 = std::sqrt(errn / refnn);
            std::printf("CPU expert n=%d relative L2: %.6g\n", tn, rel_l2);
            const double limit = tn >= 8 ? 1e-4 : 1e-10;
            check(refnn > 0 && errn < limit * refnn,
                  tn >= 8 ? "CPU expert large n relative L2 below 1e-2"
                           : "CPU expert n>=2 relative L2 below 1e-5");
            cudaFree(dxn); cudaFree(dwn); cudaFree(doutn);
        }
        {
            constexpr int T4 = 4;
            std::vector<float> x4((size_t) T4 * latent, 0.f), got4((size_t) T4 * latent, 0.f);
            for (float& v : x4) v = dist(rng) * 0.1f;
            const int32_t rows4[T4] = {0, 1, 2, 3};
            cpu_mxfp4_expert_once(blob.data(), x4.data(), rows4, T4, got4.data());
            float *dx4 = nullptr, *dw4 = nullptr, *dout4 = nullptr;
            check(cudaMalloc((void**) &dx4, x4.size() * 4) == cudaSuccess &&
                      cudaMalloc((void**) &dw4, T4 * 4) == cudaSuccess &&
                      cudaMalloc((void**) &dout4, got4.size() * 4) == cudaSuccess,
                  "malloc CPU n=4 reference");
            const std::vector<float> w4(T4, 1.f);
            cudaMemcpy(dx4, x4.data(), x4.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dw4, w4.data(), T4 * 4, cudaMemcpyHostToDevice);
            for (int t = 0; t < T4; ++t)
                mxfp4_expert_ffn(dptrs, 1, dx4 + (size_t) rows4[t] * latent, dw4 + t, latent, hidden, dh,
                                 dout4 + (size_t) rows4[t] * latent, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> ref4((size_t) T4 * latent);
            cudaMemcpy(ref4.data(), dout4, ref4.size() * 4, cudaMemcpyDeviceToHost);
            double err4 = 0, refn4 = 0;
            for (size_t i = 0; i < ref4.size(); ++i) {
                const double diff = got4[i] - ref4[i];
                err4 += diff * diff;
                refn4 += (double) ref4[i] * ref4[i];
            }
            std::printf("CPU expert n=4 relative L2: %.6g\n", std::sqrt(err4 / refn4));
            check(refn4 > 0 && err4 < 1e-10 * refn4, "CPU expert n=4 relative L2 below 1e-5");
            cudaFree(dx4); cudaFree(dw4); cudaFree(dout4);
        }
        cudaFree(db); cudaFree(dptrs); cudaFree(dx); cudaFree(dw); cudaFree(dout); cudaFree(dh);
    }
    // MXFP4 decode and accumulation against the host model of mxfp4_host_model.hpp (the gate 3 of MXFP4-UNPACK.md).
    // Exact regime: the w2 codes decode to +-1, the group scales are 2^-2..2^2, and h is 0 or a signed power of two to
    // 4. Every term, lane partial and warp sum is an exact dyadic value inside 18 significant bits, so host and device
    // must agree bit for bit whatever the two compilers decide about fusing multiply-adds.
    {
        constexpr int latent = 768, hidden = 4096, n_entry = 3;
        std::vector<uint8_t> blob((size_t) m5m::kBlobBytes, 0);
        for (int r = 0; r < latent; ++r) {
            uint8_t* codes = blob.data() + m5m::kW2Off + (size_t) r * 2048;
            for (int i = 0; i < 2048; ++i) {
                const uint8_t lo4 = (uint8_t) ((rng() % 2) ? 2u : 10u);   // magnitude 1, random sign
                const uint8_t hi4 = (uint8_t) ((rng() % 2) ? 2u : 10u);
                codes[i] = (uint8_t) ((hi4 << 4) | lo4);
            }
            uint8_t* sc = blob.data() + m5m::kW2ScalesOff + (size_t) r * 128;
            for (int i = 0; i < 128; ++i) sc[i] = (uint8_t) (125 + (rng() % 5u));   // 2^-2 .. 2^2
        }
        const float hpow[9] = {0.f, 0.5f, -0.5f, 1.f, -1.f, 2.f, -2.f, 4.f, -4.f};
        std::vector<float> h((size_t) n_entry * hidden);
        for (float& v : h) v = hpow[rng() % 9u];

        uint8_t* dblob = nullptr;
        float* dh = nullptr;
        float* dpart = nullptr;
        uint64_t* dblobptr = nullptr;
        int32_t* dent = nullptr;
        check(cudaMalloc((void**) &dblob, blob.size()) == cudaSuccess, "malloc gate3 blob");
        check(cudaMalloc((void**) &dh, h.size() * 4) == cudaSuccess, "malloc gate3 h");
        check(cudaMalloc((void**) &dpart, (size_t) n_entry * latent * 4) == cudaSuccess, "malloc gate3 partials");
        check(cudaMalloc((void**) &dblobptr, (size_t) n_entry * 8) == cudaSuccess, "malloc gate3 blobptr");
        check(cudaMalloc((void**) &dent, (size_t) n_entry * 4) == cudaSuccess, "malloc gate3 entries");
        cudaMemcpy(dblob, blob.data(), blob.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dh, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
        {
            std::vector<uint64_t> bp((size_t) n_entry, (uint64_t) dblob);
            std::vector<int32_t> en((size_t) n_entry);
            for (int i = 0; i < n_entry; ++i) en[(size_t) i] = i;
            cudaMemcpy(dblobptr, bp.data(), bp.size() * 8, cudaMemcpyHostToDevice);
            cudaMemcpy(dent, en.data(), en.size() * 4, cudaMemcpyHostToDevice);
        }
        mxfp4_expert_w2_group(dblobptr, dent, 0, n_entry, dh, dpart, latent, hidden, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> got((size_t) n_entry * latent);
        cudaMemcpy(got.data(), dpart, got.size() * 4, cudaMemcpyDeviceToHost);
        bool bits_ok = true;
        int bits_bad_first = -1;
        float lanes[32];
        for (int slot = 0; slot < n_entry && bits_ok; ++slot) {
            const float* hslot = h.data() + (size_t) slot * hidden;
            for (int r = 0; r < latent; ++r) {
                const uint8_t* codes = blob.data() + m5m::kW2Off + (size_t) r * 2048;
                const uint8_t* scs = blob.data() + m5m::kW2ScalesOff + (size_t) r * 128;
                const float want = m5m::dot_row(codes, scs, 2048, hslot, true, lanes);
                if (!same_bits(want, got[(size_t) slot * latent + (size_t) r])) {
                    bits_ok = false;
                    bits_bad_first = slot * 10000 + r;
                    break;
                }
            }
        }
        if (!bits_ok)
            std::printf("FAIL gate3 exact bits: first difference at slot row %d\n", bits_bad_first);
        check(bits_ok, "gate3 exact-input w2 partials bitwise equal the host model");

        // Random regime: full-range codes and scales, one third of the rows carrying the UE8M0 edge bytes 0 and 255.
        // The GPU's own float rounding is what runs, so the bar is the double reference with the sum-of-terms bound.
        for (int r = 0; r < latent; ++r) {
            uint8_t* codes = blob.data() + m5m::kW2Off + (size_t) r * 2048;
            for (int i = 0; i < 2048; ++i) codes[i] = (uint8_t) rng();
            uint8_t* sc = blob.data() + m5m::kW2ScalesOff + (size_t) r * 128;
            const bool edge = (r % 3) == 2;
            for (int i = 0; i < 128; ++i)
                sc[i] = edge ? (uint8_t) ((rng() % 2) ? 0u : 255u) : (uint8_t) (118 + (rng() % 19u));
        }
        for (float& v : h) v = dist(rng) * 2.f;
        cudaMemcpy(dblob, blob.data(), blob.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dh, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
        mxfp4_expert_w2_group(dblobptr, dent, 0, n_entry, dh, dpart, latent, hidden, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(got.data(), dpart, got.size() * 4, cudaMemcpyDeviceToHost);
        double abs_max = 0.0, rel_max = 0.0;
        int nonfinite = 0, checked = 0;
        bool classes_ok = true, tol_ok = true;
        for (int slot = 0; slot < n_entry; ++slot) {
            const float* hslot = h.data() + (size_t) slot * hidden;
            for (int r = 0; r < latent; ++r) {
                const uint8_t* codes = blob.data() + m5m::kW2Off + (size_t) r * 2048;
                const uint8_t* scs = blob.data() + m5m::kW2ScalesOff + (size_t) r * 128;
                double terms = 0.0;
                const double ref = m5m::dot_row_ref(codes, scs, 2048, hslot, &terms);
                const float g = got[(size_t) slot * latent + (size_t) r];
                // Only the edge rows contain scale 255. Its 2^128 factor overflows float, not double.
                const bool expect_finite = std::memchr(scs, 255, 128) == nullptr;
                if (std::isfinite(g) != expect_finite || !std::isfinite(ref) || !std::isfinite(terms)) classes_ok = false;
                if (!std::isfinite(g)) {
                    ++nonfinite;
                    continue;
                }
                ++checked;
                const double err = std::fabs((double) g - ref);
                abs_max = err > abs_max ? err : abs_max;
                const double rel = terms > 0.0 ? err / terms : 0.0;
                rel_max = rel > rel_max ? rel : rel_max;
                if (rel > 1e-5) tol_ok = false;
            }
        }
        std::printf("     gate3 random w2 vs double: checked %d, inf/nan %d, max abs %.4g, max rel(terms) %.3g\n", checked,
                    nonfinite, abs_max, rel_max);
        check(classes_ok, "gate3 W2 finite and overflow rows match their scale classes");
        check(tol_ok, "gate3 random w2 partials within 1e-5 of the double reference (sum-of-terms bound)");
        cudaFree(dblob); cudaFree(dh); cudaFree(dpart); cudaFree(dblobptr); cudaFree(dent);
    }
    // mxfp4_expert_combine bitwise against the host __fmaf_rn chain: fmaf is correctly rounded on both sides, so this
    // holds bitwise for any input.
    {
        constexpr int rows = 2, topk = 3, latent = 768;
        std::vector<float> w((size_t) rows * topk), part((size_t) rows * topk * latent), out((size_t) rows * latent);
        for (float& v : w) v = dist(rng) * 2.f;
        for (float& v : part) v = dist(rng) * 8.f;
        float *dw = nullptr, *dpart = nullptr, *dout = nullptr;
        check(cudaMalloc((void**) &dw, w.size() * 4) == cudaSuccess, "malloc combine w");
        check(cudaMalloc((void**) &dpart, part.size() * 4) == cudaSuccess, "malloc combine partials");
        check(cudaMalloc((void**) &dout, out.size() * 4) == cudaSuccess, "malloc combine out");
        cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dpart, part.data(), part.size() * 4, cudaMemcpyHostToDevice);
        mxfp4_expert_combine(nullptr, dw, dpart, rows, topk, latent, dout, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> got((size_t) rows * latent);
        cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
        bool ok = true;
        for (int r = 0; r < rows && ok; ++r) {
            for (int c = 0; c < latent; ++c) {
                float want = 0.f;
                for (int s = 0; s < topk; ++s) {
                    const size_t e = (size_t) r * (size_t) topk + (size_t) s;
                    want = std::fmaf(w[e], part[e * (size_t) latent + (size_t) c], want);
                }
                if (!same_bits(want, got[(size_t) r * latent + (size_t) c])) {
                    ok = false;
                    break;
                }
            }
        }
        check(ok, "mxfp4_expert_combine bitwise equals the host fmaf chain");
        cudaFree(dw); cudaFree(dpart); cudaFree(dout);
    }
    // Tensor-core prefill helpers: f32 -> BF16 RNE and MXFP8 E4M3/UE8M0 -> BF16 exact dequantization.
    {
        const int n_in = 64, n_out = 3;
        std::vector<uint8_t> codes((size_t) n_in * n_out), scales((size_t) (n_in / 32) * n_out);
        for (size_t i = 0; i < codes.size(); ++i) {
            uint8_t c = (uint8_t) (rng() & 0xff);
            if ((c & 0x7f) == 0x7f) c &= 0x7e;   // skip E4M3 NaN encodings
            codes[i] = c;
        }
        for (size_t i = 0; i < scales.size(); ++i) scales[i] = (uint8_t) (120 + (rng() % 16));
        uint8_t *dc = nullptr, *ds = nullptr;
        uint16_t* dw = nullptr;
        check(cudaMalloc((void**) &dc, codes.size()) == cudaSuccess, "malloc tc codes");
        check(cudaMalloc((void**) &ds, scales.size()) == cudaSuccess, "malloc tc scales");
        check(cudaMalloc((void**) &dw, codes.size() * 2) == cudaSuccess, "malloc tc bf16");
        cudaMemcpy(dc, codes.data(), codes.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(ds, scales.data(), scales.size(), cudaMemcpyHostToDevice);
        mxfp8_to_bf16(dc, ds, dw, n_in, n_out, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint16_t> got((size_t) codes.size()), want((size_t) codes.size());
        cudaMemcpy(got.data(), dw, got.size() * 2, cudaMemcpyDeviceToHost);
        for (int r = 0; r < n_out; ++r)
            for (int k = 0; k < n_in; ++k) {
                const int blk = k / 32;
                const float sc = std::ldexp(1.0f, (int) scales[(size_t) r * (n_in / 32) + blk] - 127);
                const float v = sc * fp8::e4m3_to_float(codes[(size_t) r * n_in + k]);
                want[(size_t) r * n_in + k] = halo::kernels::bf16_from_f32(v);
            }
        bool ok = true;
        for (size_t i = 0; i < got.size(); ++i) ok = ok && got[i] == want[i];
        check(ok, "mxfp8_to_bf16 matches the CPU E4M3*2^(e8m0-127) dequantization");
        cudaFree(dc); cudaFree(ds); cudaFree(dw);
    }
    if (failures != 0) return 1;
    std::printf("all prefill parity tests passed\n");
    return 0;
}
