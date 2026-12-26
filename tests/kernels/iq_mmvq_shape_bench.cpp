// tests/kernels/iq_mmvq_shape_bench.cpp - microbenchmark of iq_mmvq / iq_mmvq_batch on the deployed
// pack's native IQ types and projection shapes (synthetic bytes; no model, no GPU-side check).
//
// Not registered in CMake on purpose: build against build/libkernels.a in the existing build tree, e.g.
//   c++ -O3 -std=c++20 -Iinclude tests/kernels/iq_mmvq_shape_bench.cpp build/libkernels.a build/libcore.a \
//       build/libmodel_file.a build/libplatform.a -L/opt/cuda/targets/x86_64-linux/lib -lcudart -o /tmp/iq_shape_bench
//   /tmp/iq_shape_bench [--quick]
//
// Reports cold-L2 microseconds per call for the GDP batch, gdp_wo, moe and sa_wo shapes and all target types
// 16, 17, 18, 20, 21, 22, 23, with native_mmvq beside the types it supports (20, 23).
#include "halo/kernels/iq_kernels.hpp"
#include "halo/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace k = halo::kernels;

namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

const char* name_of(int t) {
    switch (t) {
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        default: return "?";
    }
}

void warm_gpu_clocks(cudaStream_t s) {
    float* h = nullptr;
    uint8_t* q = nullptr;
    ck(cudaMalloc((void**) &h, (size_t) 8 * 4096 * 4), "warm h");
    ck(cudaMalloc((void**) &q, (size_t) 8 * 128 * 36), "warm q");
    ck(cudaMemset(h, 0, (size_t) 8 * 4096 * 4), "warm fill");
    for (int i = 0; i < 2000; ++i) k::iq_native_act_quant_grouped(h, 8, q, s);
    ck(cudaStreamSynchronize(s), "warm sync");
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(500)) {
        for (int i = 0; i < 500; ++i) k::iq_native_act_quant_grouped(h, 8, q, s);
        ck(cudaStreamSynchronize(s), "warm sync");
    }
    cudaFree(h);
    cudaFree(q);
}

float time_us_cold(cudaStream_t s, int iters, void* flush, size_t flush_bytes, const std::function<void()>& fn) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    fn();
    ck(cudaStreamSynchronize(s), "warm");
    double total = 0.0;
    for (int i = 0; i < iters; ++i) {
        if (flush != nullptr) ck(cudaMemsetAsync(flush, i & 1, flush_bytes, s), "flush");
        cudaEventRecord(e0, s);
        fn();
        cudaEventRecord(e1, s);
        ck(cudaEventSynchronize(e1), "time");
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        total += ms;
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return (float) (total * 1000.0 / iters);
}

struct Buffer {
    void* p = nullptr;
    size_t bytes = 0;
    Buffer() = default;
    Buffer(size_t n, uint8_t fill) : bytes(n) { reset(n, fill); }
    void reset(size_t n, uint8_t fill) {
        if (p) cudaFree(p);
        p = nullptr;
        bytes = n;
        ck(cudaMalloc(&p, n ? n : 1), "buf");
        if (n) ck(cudaMemset(p, fill, n), "buf fill");
    }
    ~Buffer() { if (p) cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

float bench_call(cudaStream_t s, int it, void* flush, size_t flush_bytes, const std::function<void()>& fn) {
    return time_us_cold(s, it, flush, flush_bytes, fn);
}
}  // namespace

int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::string(argv[1]) == "--quick";
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    warm_gpu_clocks(s);
    const size_t flush_bytes = 96ull << 20;
    Buffer flush(flush_bytes, 0);
    const int it = quick ? 5 : 10;

    // ---- per-type at n_in=3072, 1024 rows, T=1,4,8 vs native_mmvq where supported
    std::printf("== n_in 3072, n_out 1024 ==\n");
    {
        const int n_in = 3072, n_out = 1024, maxT = 8;
        Buffer x((size_t) maxT * n_in * 4, 0);
        const auto xf = std::vector<float>((size_t) maxT * n_in, 1.0f);
        ck(cudaMemcpy(x.p, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice), "x");
        Buffer xq((size_t) maxT * (n_in / 32) * 36, 0);
        k::quantize_q8_1_rows((const float*) x.p, maxT, n_in, xq.p, s);
        Buffer y((size_t) maxT * n_out * 4, 0);
        for (int t : {16, 17, 18, 20, 21, 22, 23}) {
            const size_t rb = k::iq_row_bytes(t, n_in);
            Buffer w(rb * n_out, 0x3c);
            std::printf("  %-7s type %2d (%.2f MiB):", name_of(t), t, (double) rb * n_out / 1048576.0);
            for (int T : {1, 4, 8}) {
                const float a = bench_call(s, it, flush.p, flush_bytes,
                                           [&] { k::iq_mmvq(t, w.p, xq.p, (float*) y.p, n_in, n_out, T, s); });
                std::printf("  T%d iq %.1f", T, a);
                if (k::native_mmvq_supported(t)) {
                    const float b = bench_call(s, it, flush.p, flush_bytes,
                                               [&] { k::native_mmvq(t, w.p, xq.p, (float*) y.p, n_in, n_out, T, s); });
                    std::printf("/native %.1f", b);
                }
            }
            const k::MmvqBatchDesc d = {w.p, (float*) y.p, t, n_out};
            std::printf("  batch:");
            for (int T : {1, 4, 8}) {
                const float c = bench_call(s, it, flush.p, flush_bytes,
                                           [&] { k::iq_mmvq_batch(xq.p, n_in, T, &d, 1, s); });
                std::printf(" T%d %.1f", T, c);
            }
            std::printf("\n");
        }
    }

    // ---- GDP batch mix (actual pack types at layer 0): IQ2_S 3072x3072, IQ3_S 9216x3072,
    //      IQ3_XXS 4608x3072, IQ4_XS 1536x3072, plus the two tiny BF16-free native matrices not benchmarked.
    std::printf("== GDP batch mix, n_in 3072 (IQ2_S 3072, IQ3_S 9216, IQ3_XXS 4608, IQ4_XS 1536) ==\n");
    {
        const int types[4] = {22, 21, 18, 23};
        const int outs[4] = {3072, 9216, 4608, 1536};
        const int n_in = 3072, maxT = 8;
        Buffer w[4], y[4];
        size_t bytes = 0;
        for (int i = 0; i < 4; ++i) {
            const size_t rb = k::iq_row_bytes(types[i], n_in);
            bytes += rb * outs[i];
            w[i].reset(rb * outs[i], 0x3c);
            y[i].reset((size_t) maxT * outs[i] * 4, 0);
        }
        Buffer x((size_t) maxT * n_in * 4, 0);
        std::vector<float> xf((size_t) maxT * n_in, 1.0f);
        ck(cudaMemcpy(x.p, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice), "x");
        Buffer xq((size_t) maxT * (n_in / 32) * 36, 0);
        k::quantize_q8_1_rows((const float*) x.p, maxT, n_in, xq.p, s);
        std::printf("  weights %.2f MiB\n", bytes / 1048576.0);
        for (int T : {1, 2, 3, 4, 8}) {
            k::MmvqBatchDesc desc[4];
            for (int i = 0; i < 4; ++i) desc[i] = {w[i].p, (float*) y[i].p, types[i], outs[i]};
            const float tb = bench_call(s, it, flush.p, flush_bytes,
                                        [&] { k::iq_mmvq_batch(xq.p, n_in, T, desc, 4, s); });
            const float ti = bench_call(s, it, flush.p, flush_bytes, [&] {
                for (int i = 0; i < 4; ++i) k::iq_mmvq(types[i], w[i].p, xq.p, (float*) y[i].p, n_in, outs[i], T, s);
            });
            std::printf("  T=%d: batch %6.1f us (%6.0f GB/s), 4x iq %6.1f us", T, tb, bytes / (tb * 1e3), ti);
            if (T == 1 || T == 8) {
                std::printf(" | per-type:");
                for (int i = 0; i < 4; ++i) {
                    const float tq = bench_call(s, it, flush.p, flush_bytes, [&] {
                        k::iq_mmvq(types[i], w[i].p, xq.p, (float*) y[i].p, n_in, outs[i], T, s);
                    });
                    std::printf(" %s %.1f", name_of(types[i]), tq);
                }
            }
            std::printf("\n");
        }
    }

    // ---- other single-matrix shapes across the pack's IQ types: gdp_wo 1536->3072, moe shared w1 3072->4096,
    //      moe shared w2 / sa_wo 4096->3072, dense 12288->3072.
    struct Shape { const char* name; int t, n_in, n_out; };
    const Shape shapes[] = {
        {"gdp_wo IQ3_S", 21, 1536, 3072},  {"gdp_wo IQ4_XS", 23, 1536, 3072},
        {"shared_w1 IQ4_XS", 23, 3072, 4096}, {"shared_w2 IQ4_XS", 23, 4096, 3072},
        {"sa_wo IQ4_XS", 23, 4096, 3072},  {"sa_wo IQ3_S", 21, 4096, 3072},
        {"moe_down IQ8_0?", 23, 3072, 768}, {"dense_w2 IQ4_XS", 23, 12288, 3072},
    };
    std::printf("== projection shapes ==\n");
    for (const Shape& sh : shapes) {
        const size_t rb = k::iq_row_bytes(sh.t, sh.n_in);
        const size_t bytes = rb * (size_t) sh.n_out;
        if (bytes > (size_t) 400 << 20) continue;
        Buffer w(bytes, 0x3c);
        const int maxT = 8;
        Buffer x((size_t) maxT * sh.n_in * 4, 0);
        std::vector<float> xf((size_t) maxT * sh.n_in, 1.0f);
        ck(cudaMemcpy(x.p, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice), "x");
        Buffer xq((size_t) maxT * (sh.n_in / 32) * 36, 0);
        k::quantize_q8_1_rows((const float*) x.p, maxT, sh.n_in, xq.p, s);
        Buffer y((size_t) maxT * sh.n_out * 4, 0);
        std::printf("  %-18s type %2d %5dx%5d (%.2f MiB):", sh.name, sh.t, sh.n_out, sh.n_in,
                    bytes / 1048576.0);
        for (int T : {1, 2, 4, 8}) {
            const float a = bench_call(s, it, flush.p, flush_bytes, [&] {
                k::iq_mmvq(sh.t, w.p, xq.p, (float*) y.p, sh.n_in, sh.n_out, T, s);
            });
            std::printf("  T%d %.1f", T, a);
            if (k::native_mmvq_supported(sh.t)) {
                const float b = bench_call(s, it, flush.p, flush_bytes, [&] {
                    k::native_mmvq(sh.t, w.p, xq.p, (float*) y.p, sh.n_in, sh.n_out, T, s);
                });
                std::printf("/%.1f", b);
            }
        }
        std::printf("\n");
    }

    std::printf("iq_mmvq_shape_bench: %d failures\n", g_fail);
    cudaStreamDestroy(s);
    return g_fail ? 1 : 0;
}
