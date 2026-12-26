// tests/kernels/iq_dev_stage_bench.cpp - focused cold-L2 timing of the device-planned single-W grouped
// kernels (iq_native_single_w1_grouped_dev / act_quant / w2_grouped_dev) on verify-window task plans.
// Not registered in CMake; build against build/libkernels.a:
//   c++ -O3 -std=c++20 -Iinclude tests/kernels/iq_dev_stage_bench.cpp build/libkernels.a build/libcore.a \
//       build/libmodel_file.a build/libplatform.a -L/opt/cuda/targets/x86_64-linux/lib -lcudart -o /tmp/iq_dev_bench
#include "halo/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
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
struct Buffer {
    void* p = nullptr;
    size_t bytes = 0;
    Buffer() = default;
    Buffer(size_t n, uint8_t fill) : bytes(n) {
        ck(cudaMalloc(&p, n ? n : 1), "buf");
        if (n) ck(cudaMemset(p, fill, n), "fill");
    }
    ~Buffer() { if (p) cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
void warm_gpu_clocks(cudaStream_t s) {
    float* h = nullptr;
    uint8_t* q = nullptr;
    ck(cudaMalloc((void**) &h, (size_t) 8 * 4096 * 4), "warm h");
    ck(cudaMalloc((void**) &q, (size_t) 8 * 128 * 36), "warm q");
    ck(cudaMemset(h, 0, (size_t) 8 * 4096 * 4), "warm fill");
    for (int i = 0; i < 1000; ++i) k::iq_native_act_quant_grouped(h, 8, q, s);
    ck(cudaStreamSynchronize(s), "warm sync");
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(400)) {
        for (int i = 0; i < 300; ++i) k::iq_native_act_quant_grouped(h, 8, q, s);
        ck(cudaStreamSynchronize(s), "warm sync");
    }
    cudaFree(h);
    cudaFree(q);
}
float time_cold(cudaStream_t s, int iters, void* flush, size_t flush_bytes, const std::function<void()>& fn) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    fn();
    ck(cudaStreamSynchronize(s), "warm");
    double total = 0.0;
    for (int i = 0; i < iters; ++i) {
        ck(cudaMemsetAsync(flush, i & 1, flush_bytes, s), "flush");
        cudaEventRecord(e0, s);
        fn();
        cudaEventRecord(e1, s);
        ck(cudaEventSynchronize(e1), "time");
        float ms = 0.f;
        cudaEventElapsedTime(&ms, e0, e1);
        total += ms;
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return (float) (total * 1000.0 / iters);
}
}  // namespace

int main() {
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    warm_gpu_clocks(s);
    const size_t flush_bytes = 96ull << 20;
    Buffer flush(flush_bytes, 0);
    const int iters = 12;
    const int kH = 768, kFF = 4096;
    const struct { int w1, w2; } pairs[] = {{22, 17}, {21, 18}, {18, 18}};
    for (auto pr : pairs) {
        const size_t rb1 = k::iq_row_bytes(pr.w1, kH), rb2 = k::iq_row_bytes(pr.w2, kFF);
        const size_t w1_bytes = rb1 * (size_t) kFF;
        const int max_entries = 80;
        Buffer blobs((w1_bytes + rb2 * (size_t) kH) * (size_t) max_entries, 0x3c);
        std::printf("== w1 type %d, w2 type %d (blob %.2f MiB) ==\n", pr.w1, pr.w2,
                    (double) (w1_bytes + rb2 * kH) * max_entries / 1048576.0);
        for (int mode = 0; mode < 3; ++mode) {
            const char* mname = mode == 0 ? "rows1" : mode == 1 ? "rows2" : "rows4";
            const int rows_per_task = mode == 0 ? 1 : mode == 1 ? 2 : 4;
            for (int T : {1, 2, 4, 8}) {
                const int entries = T * 10;
                const int ntasks = (entries + rows_per_task - 1) / rows_per_task;
                std::vector<uint64_t> blob(ntasks);
                std::vector<int32_t> start(ntasks), rows(ntasks), tok(entries);
                int pos = 0;
                for (int t = 0; t < ntasks; ++t) {
                    const int e = std::min(max_entries - 1, t * rows_per_task);
                    blob[(size_t) t] = (uint64_t) (uintptr_t) ((uint8_t*) blobs.p + (size_t) e * (w1_bytes + rb2 * kH));
                    start[(size_t) t] = pos;
                    const int nr = std::min(rows_per_task, entries - pos);
                    rows[(size_t) t] = nr;
                    for (int j = 0; j < nr; ++j) tok[(size_t) pos + j] = (pos + j) % T;
                    pos += nr;
                }
                Buffer dblob(ntasks * 8, 0), dstart(ntasks * 4, 0), drows(ntasks * 4, 0), dtok(entries * 4, 0);
                Buffer dcount(4, 0);
                ck(cudaMemcpy(dblob.p, blob.data(), blob.size() * 8, cudaMemcpyHostToDevice), "blob");
                ck(cudaMemcpy(dstart.p, start.data(), start.size() * 4, cudaMemcpyHostToDevice), "start");
                ck(cudaMemcpy(drows.p, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice), "rows");
                ck(cudaMemcpy(dtok.p, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice), "tok");
                ck(cudaMemcpy(dcount.p, &ntasks, 4, cudaMemcpyHostToDevice), "count");
                const size_t xq_tok = (size_t) (kH / 32) * 36, hq_row = (size_t) (kFF / 32) * 36;
                Buffer dxq((size_t) T * xq_tok, 0x22);
                Buffer dh((size_t) entries * kFF * 4, 0);
                Buffer dhq((size_t) entries * hq_row, 0x22);
                Buffer dp((size_t) entries * kH * 4, 0);
                const float t_w1 = time_cold(s, iters, flush.p, flush_bytes, [&] {
                    k::iq_native_single_w1_grouped_dev(pr.w1, rb1, (const uint64_t*) dblob.p,
                                                       (const int32_t*) dstart.p, (const int32_t*) drows.p,
                                                       (const int32_t*) dtok.p, (const int32_t*) dcount.p, max_entries,
                                                       dxq.p, (float*) dh.p, max_entries, s);
                });
                const float t_aq = time_cold(s, iters, flush.p, flush_bytes, [&] {
                    k::iq_native_act_quant_grouped_dev((const float*) dh.p, (const int32_t*) dcount.p, max_entries,
                                                       dhq.p, s);
                });
                const float t_w2 = time_cold(s, iters, flush.p, flush_bytes, [&] {
                    k::iq_native_single_w2_grouped_dev(pr.w2, rb2, w1_bytes, (const uint64_t*) dblob.p,
                                                       (const int32_t*) dstart.p, (const int32_t*) drows.p,
                                                       (const int32_t*) dcount.p, max_entries, dhq.p,
                                                       (float*) dp.p, max_entries, s);
                });
                const double gb1 = (double) ntasks * (double) w1_bytes * rows_per_task / 1e9;
                const double gb2 = (double) ntasks * (double) rb2 * kH * rows_per_task / 1e9;
                std::printf("  %-5s T=%d tasks=%2d: w1 %6.1f us, aq %5.1f us, w2 %6.1f us  (sum %6.1f)\n", mname, T,
                            ntasks, t_w1, t_aq, t_w2, t_w1 + t_aq + t_w2);
                (void) gb1; (void) gb2;
            }
        }
    }
    cudaStreamDestroy(s);
    return g_fail ? 1 : 0;
}
