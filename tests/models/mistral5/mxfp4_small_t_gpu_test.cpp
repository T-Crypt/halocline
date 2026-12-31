// tests/models/mistral5/mxfp4_small_t_gpu_test.cpp - focused bitwise parity and golden checks for the small-T
// MXFP4 MTP draft paths: the column-major sparse W2 kernel, the dense W1/W2 verify kernels (one-warp and
// four-warp dispatch), the device plan (one-warp and eight-warp dispatch) and the combine tail.  Microbench
// lines at the end report T=1..3 step times with 1..10 resident tasks.
#include "halo/models/mistral5/kernels.hpp"
#include "halo/models/mistral5/device_moe.hpp"
#include "mxfp4_host_model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace halo::models::mistral5;
using namespace halo::models::mistral5::kernels;

constexpr int kBlob = 3342336;
constexpr int kLatent = 768;
constexpr int kHidden = 4096;
constexpr int kTopk = 10;
constexpr int kExperts = 16;
constexpr int kMaxT = 8;
constexpr int kMaxEntries = kMaxT * kTopk;
constexpr int kMaxSlots = kExperts;

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++failures;
    }
}
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA error %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
bool same_bits(float a, float b) {
    uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}

struct Fnv {
    uint64_t h = 1469598103934665603ull;
    void bytes(const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) {
            h ^= b[i];
            h *= 1099511628211ull;
        }
    }
    template <typename T>
    void value(const T& v) {
        bytes(&v, sizeof v);
    }
};

struct Bench {
    uint8_t* blobs = nullptr;
    float* x = nullptr;
    float* w = nullptr;
    uint16_t* split_x = nullptr;
    uint16_t* h_act = nullptr;
    float* partials = nullptr;
    float* out = nullptr;
    float* cpu_partials = nullptr;
    float* ref_h = nullptr;
    float* ref_partials = nullptr;
    float* ref_out = nullptr;
    uint64_t* task_blob = nullptr;
    int32_t* task_start = nullptr;
    int32_t* task_rows = nullptr;
    int32_t* token_rows = nullptr;
    int32_t* count_dev = nullptr;
    int32_t* order = nullptr;
    int32_t* kind = nullptr;
    int32_t* n_cpu_dev = nullptr;
    uint32_t* ack_dev = nullptr;
    uint32_t* release_dev = nullptr;
    DeviceMoeLayerPlan* plan = nullptr;
    MoeLayerMailbox* mb_h = nullptr;
    MoeLayerMailbox* mb_d = nullptr;
    int32_t* res_dev = nullptr;
    int32_t* ids_dev = nullptr;
    uint64_t* slot_ptrs = nullptr;
    int32_t* plan_res_host = nullptr;
    uint64_t* plan_slots_host = nullptr;
};

void alloc_all(Bench& b) {
    ck(cudaMalloc((void**) &b.blobs, (size_t) kExperts * kBlob), "blobs");
    ck(cudaMalloc((void**) &b.x, (size_t) kMaxT * kLatent * 4), "x");
    ck(cudaMalloc((void**) &b.w, (size_t) kMaxEntries * 4), "w");
    ck(cudaMalloc((void**) &b.split_x, (size_t) 2 * kMaxT * kLatent * 2), "split_x");
    ck(cudaMalloc((void**) &b.h_act, (size_t) kMaxEntries * kHidden * 2), "h_act");
    ck(cudaMalloc((void**) &b.partials, (size_t) kMaxEntries * kLatent * 4), "partials");
    ck(cudaMalloc((void**) &b.out, (size_t) kMaxT * kLatent * 4), "out");
    ck(cudaMalloc((void**) &b.cpu_partials, (size_t) kMaxEntries * kLatent * 4), "cpu_partials");
    ck(cudaMalloc((void**) &b.ref_h, (size_t) kMaxEntries * kHidden * 4), "ref_h");
    ck(cudaMalloc((void**) &b.ref_partials, (size_t) kMaxEntries * kLatent * 4), "ref_partials");
    ck(cudaMalloc((void**) &b.ref_out, (size_t) kMaxT * kLatent * 4), "ref_out");
    ck(cudaMalloc((void**) &b.task_blob, (size_t) kMaxEntries * 8), "task_blob");
    ck(cudaMalloc((void**) &b.task_start, (size_t) kMaxEntries * 4), "task_start");
    ck(cudaMalloc((void**) &b.task_rows, (size_t) kMaxEntries * 4), "task_rows");
    ck(cudaMalloc((void**) &b.token_rows, (size_t) kMaxEntries * 4), "token_rows");
    ck(cudaMalloc((void**) &b.count_dev, 4), "count_dev");
    ck(cudaMalloc((void**) &b.order, (size_t) kMaxEntries * 4), "order");
    ck(cudaMalloc((void**) &b.kind, (size_t) kMaxEntries * 4), "kind");
    ck(cudaMalloc((void**) &b.n_cpu_dev, 4), "n_cpu_dev");
    ck(cudaMalloc((void**) &b.ack_dev, 4), "ack_dev");
    ck(cudaMalloc((void**) &b.release_dev, 4), "release_dev");
    ck(cudaMalloc((void**) &b.plan, sizeof(DeviceMoeLayerPlan)), "plan");
    ck(cudaMalloc((void**) &b.res_dev, (size_t) kExperts * 4), "res");
    ck(cudaMalloc((void**) &b.ids_dev, (size_t) kMaxEntries * 4), "ids");
    ck(cudaMalloc((void**) &b.slot_ptrs, (size_t) kMaxSlots * 8), "slot_ptrs");
    void* h = nullptr;
    void* d = nullptr;
    ck(cudaHostAlloc(&h, sizeof(MoeLayerMailbox), cudaHostAllocMapped), "mb host");
    ck(cudaHostGetDevicePointer(&d, h, 0), "mb dev");
    b.mb_h = static_cast<MoeLayerMailbox*>(h);
    b.mb_d = static_cast<MoeLayerMailbox*>(d);
    std::memset(h, 0, sizeof(MoeLayerMailbox));
}

void init_blobs(Bench& b) {
    std::mt19937 rng(0xC0FFEEu);
    std::vector<uint8_t> blobs((size_t) kExperts * kBlob);
    for (uint8_t& v : blobs) v = (uint8_t) (rng() & 0xff);
    for (int e = 0; e < kExperts; ++e) {
        const size_t w1s = (size_t) e * kBlob + 4096 * 384;
        for (size_t i = 0; i < 4096 * 24; ++i) blobs[w1s + i] = (uint8_t) (125 + (rng() % 6));
        const size_t w2s = (size_t) e * kBlob + 4096 * 384 + 4096 * 24 + 768 * 2048;
        for (size_t i = 0; i < 768 * 128; ++i) blobs[w2s + i] = (uint8_t) (125 + (rng() % 6));
    }
    ck(cudaMemcpy(b.blobs, blobs.data(), blobs.size(), cudaMemcpyHostToDevice), "blob copy");
    std::vector<float> x((size_t) kMaxT * kLatent);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    for (float& v : x) v = dist(rng);
    ck(cudaMemcpy(b.x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x copy");
    std::vector<float> w((size_t) kMaxEntries);
    for (float& v : w) v = std::fabs(dist(rng)) + 0.01f;
    ck(cudaMemcpy(b.w, w.data(), w.size() * 4, cudaMemcpyHostToDevice), "w copy");
    std::vector<float> cpu((size_t) kMaxEntries * kLatent);
    for (float& v : cpu) v = dist(rng) * 0.01f;
    ck(cudaMemcpy(b.cpu_partials, cpu.data(), cpu.size() * 4, cudaMemcpyHostToDevice), "cpu partials");
}

// Tasks with a chosen row count per task, token_rows entries in [0, T).  task_start points into token_rows.
void set_tasks(Bench& b, int T, int tasks, int row_mode) {
    std::vector<uint64_t> tb((size_t) tasks);
    std::vector<int32_t> ts((size_t) tasks), tr((size_t) tasks);
    std::vector<int32_t> rows;
    for (int i = 0; i < tasks; ++i) {
        int n = 1;
        if (row_mode == 1) n = T;                              // every task uses T rows
        else if (row_mode == 2) n = 1 + (i % T);               // mixed 1..T
        else if (row_mode == 3) n = 1 + (i % 8);               // mixed 1..8 (covers the 8-row path)
        tb[(size_t) i] = (uint64_t) (b.blobs + (size_t) (i % kExperts) * kBlob);
        ts[(size_t) i] = (int32_t) rows.size();
        tr[(size_t) i] = n;
        for (int j = 0; j < n; ++j) rows.push_back(j % T);
    }
    ck(cudaMemcpy(b.task_blob, tb.data(), tb.size() * 8, cudaMemcpyHostToDevice), "tb");
    ck(cudaMemcpy(b.task_start, ts.data(), ts.size() * 4, cudaMemcpyHostToDevice), "ts");
    ck(cudaMemcpy(b.task_rows, tr.data(), tr.size() * 4, cudaMemcpyHostToDevice), "tr");
    ck(cudaMemcpy(b.token_rows, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice), "rows");
    ck(cudaMemcpy(b.count_dev, &tasks, 4, cudaMemcpyHostToDevice), "count");
}

// Fill h_act for the first `rows` rows with deterministic BF16 bits (about half zero, plus signed zero).
void fill_hact(Bench& b, int rows, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint16_t> h((size_t) rows * kHidden);
    for (uint16_t& v : h) {
        const uint32_t r = rng();
        if ((r & 1u) == 0) {
            v = (uint16_t) ((r & 2u) ? 0x8000u : 0x0000u);  // zero or negative zero
        } else {
            // finite BF16 in about [-8, 8], positive or negative
            const uint16_t mag = (uint16_t) (0x3c00u + (r % 0x0800u));
            v = (uint16_t) (mag | ((r & 0x4000u) ? 0x8000u : 0u));
        }
    }
    ck(cudaMemcpy(b.h_act, h.data(), h.size() * 2, cudaMemcpyHostToDevice), "hact");
}

// Host model of the old/current sparse W2 kernel: same per-warp group order, per-group j order (set bits
// of the ballot in increasing order), FMA chains, scale multiply-add, and 4-warp reduction tree.
void decode_w2(const uint8_t* blob, std::vector<float>& wlo, std::vector<float>& whi) {
    constexpr int kW2Off = 4096 * 384 + 4096 * 24;
    constexpr int kW2Bytes = 768 * 2048;
    wlo.resize(kW2Bytes);
    whi.resize(kW2Bytes);
    for (int i = 0; i < kW2Bytes; ++i) {
        float a, b;
        m5m::e2m1x2_f32_host(blob[kW2Off + i], a, b);
        wlo[(size_t) i] = a;
        whi[(size_t) i] = b;
    }
}

void sparse_down_reference(const uint8_t* blob, const std::vector<float>& wlo, const std::vector<float>& whi,
                           int start, int tile, int nrows, const std::vector<uint16_t>& h_act,
                           std::vector<float>& partials) {
    constexpr int kW2ScalesOff = 4096 * 384 + 4096 * 24 + 768 * 2048;
    for (int t = 0; t < nrows; ++t) {
        const int row = start + t;
        const uint16_t* ha = h_act.data() + (size_t) row * kHidden;
        float part_lo[4][32], part_hi[4][32];
        for (int warp = 0; warp < 4; ++warp) {
            float acc_lo[32] = {}, acc_hi[32] = {};
            for (int cg = warp * 32; cg < warp * 32 + 32; ++cg) {
                float g_lo[32] = {}, g_hi[32] = {};
                for (int j = 0; j < 32; ++j) {
                    const uint16_t bits = ha[(size_t) cg * 32 + j];
                    if (bits == 0) continue;
                    const float hcol = m5m::from_bits((uint32_t) bits << 16);
                    const size_t base = (size_t) cg * (kLatent * 16) + (size_t) j * (kLatent / 2) +
                                        (size_t) tile * 32;
                    for (int lane = 0; lane < 32; ++lane) {
                        g_lo[lane] = std::fmaf(wlo[base + lane], hcol, g_lo[lane]);
                        g_hi[lane] = std::fmaf(whi[base + lane], hcol, g_hi[lane]);
                    }
                }
                const uint8_t* sb = blob + kW2ScalesOff + (size_t) cg * kLatent + (size_t) tile * 64;
                for (int lane = 0; lane < 32; ++lane) {
                    const float slo = m5m::group_scale(sb[lane]);
                    const float shi = m5m::group_scale(sb[lane + 32]);
                    acc_lo[lane] = std::fmaf(g_lo[lane], slo, acc_lo[lane]);
                    acc_hi[lane] = std::fmaf(g_hi[lane], shi, acc_hi[lane]);
                }
            }
            for (int lane = 0; lane < 32; ++lane) {
                part_lo[warp][lane] = acc_lo[lane];
                part_hi[warp][lane] = acc_hi[lane];
            }
        }
        for (int lane = 0; lane < 32; ++lane) {
            partials[(size_t) row * kLatent + tile * 64 + lane] =
                (part_lo[0][lane] + part_lo[1][lane]) + (part_lo[2][lane] + part_lo[3][lane]);
            partials[(size_t) row * kLatent + tile * 64 + lane + 32] =
                (part_hi[0][lane] + part_hi[1][lane]) + (part_hi[2][lane] + part_hi[3][lane]);
        }
    }
}

void test_sparse_parity(Bench& b) {
    std::vector<uint8_t> blob_host((size_t) kExperts * kBlob);
    ck(cudaMemcpy(blob_host.data(), b.blobs, blob_host.size(), cudaMemcpyDeviceToHost), "blob readback");
    std::vector<float> wlo, whi;
    for (int T = 1; T <= 3; ++T) {
        for (int mode : {0, 2, 3}) {
            for (int tasks : {1, 10}) {
                set_tasks(b, T, tasks, mode);
                int total_rows = 0;
                {
                    std::vector<int32_t> tr((size_t) tasks);
                    ck(cudaMemcpy(tr.data(), b.task_rows, (size_t) tasks * 4, cudaMemcpyDeviceToHost), "tr read");
                    for (int i = 0; i < tasks; ++i) total_rows += tr[(size_t) i];
                }
                fill_hact(b, total_rows, 0x1234u + (uint32_t) (T * 100 + mode * 10 + tasks));
                ck(cudaMemset(b.partials, 0, (size_t) kMaxEntries * kLatent * 4), "partials zero");
                mxfp4_prefill_grouped_w2_dev(b.task_blob, b.task_start, b.task_rows, b.count_dev, b.h_act,
                                             b.partials, T * kTopk, nullptr, true);
                ck(cudaDeviceSynchronize(), "sparse w2 sync");
                std::vector<float> got((size_t) total_rows * kLatent);
                ck(cudaMemcpy(got.data(), b.partials, got.size() * 4, cudaMemcpyDeviceToHost), "partials read");
                std::vector<int32_t> ts((size_t) tasks), tr((size_t) tasks);
                std::vector<uint64_t> tb((size_t) tasks);
                ck(cudaMemcpy(ts.data(), b.task_start, (size_t) tasks * 4, cudaMemcpyDeviceToHost), "ts read");
                ck(cudaMemcpy(tr.data(), b.task_rows, (size_t) tasks * 4, cudaMemcpyDeviceToHost), "tr read");
                ck(cudaMemcpy(tb.data(), b.task_blob, (size_t) tasks * 8, cudaMemcpyDeviceToHost), "tb read");
                std::vector<uint16_t> hact((size_t) total_rows * kHidden);
                ck(cudaMemcpy(hact.data(), b.h_act, hact.size() * 2, cudaMemcpyDeviceToHost), "hact read");
                std::vector<float> ref((size_t) total_rows * kLatent, 0.f);
                int last_expert = -1;
                for (int task = 0; task < tasks; ++task) {
                    const int e = (int) ((tb[(size_t) task] - (uint64_t) (uintptr_t) b.blobs) / kBlob);
                    const uint8_t* blob = blob_host.data() + (size_t) e * kBlob;
                    if (e != last_expert) {
                        decode_w2(blob, wlo, whi);
                        last_expert = e;
                    }
                    for (int tile = 0; tile < kLatent / 64; ++tile)
                        sparse_down_reference(blob, wlo, whi, ts[(size_t) task], tile, tr[(size_t) task], hact, ref);
                }
                bool ok = true;
                for (size_t i = 0; i < got.size() && ok; ++i)
                    ok = same_bits(got[i], ref[i]);
                check(ok, "sparse w2 bitwise T=" + std::to_string(T) + " mode=" + std::to_string(mode) +
                              " tasks=" + std::to_string(tasks));
            }
        }
    }
}

void test_sparse_large_rows(Bench& b) {
    std::vector<uint8_t> blob_host((size_t) kBlob);
    ck(cudaMemcpy(blob_host.data(), b.blobs, blob_host.size(), cudaMemcpyDeviceToHost), "large blob readback");
    std::vector<float> wlo, whi;
    decode_w2(blob_host.data(), wlo, whi);
    for (int nrows : {9, 12, 16}) {
        const uint64_t ptr = (uint64_t) (uintptr_t) b.blobs;
        const int32_t zero = 0, tasks = 1;
        ck(cudaMemcpy(b.task_blob, &ptr, 8, cudaMemcpyHostToDevice), "large tb");
        ck(cudaMemcpy(b.task_start, &zero, 4, cudaMemcpyHostToDevice), "large ts");
        ck(cudaMemcpy(b.task_rows, &nrows, 4, cudaMemcpyHostToDevice), "large tr");
        ck(cudaMemcpy(b.count_dev, &tasks, 4, cudaMemcpyHostToDevice), "large cd");
        fill_hact(b, nrows, 0x9000u + (uint32_t) nrows);
        ck(cudaMemset(b.partials, 0, (size_t) kMaxEntries * kLatent * 4), "large p zero");
        mxfp4_prefill_grouped_w2_dev(b.task_blob, b.task_start, b.task_rows, b.count_dev, b.h_act, b.partials, 10,
                                     nullptr, true);
        ck(cudaDeviceSynchronize(), "large sparse sync");
        std::vector<float> got((size_t) nrows * kLatent);
        ck(cudaMemcpy(got.data(), b.partials, got.size() * 4, cudaMemcpyDeviceToHost), "large p read");
        std::vector<uint16_t> hact((size_t) nrows * kHidden);
        ck(cudaMemcpy(hact.data(), b.h_act, hact.size() * 2, cudaMemcpyDeviceToHost), "large h read");
        std::vector<float> ref((size_t) nrows * kLatent, 0.f);
        for (int tile = 0; tile < kLatent / 64; ++tile)
            sparse_down_reference(blob_host.data(), wlo, whi, 0, tile, nrows, hact, ref);
        bool ok = true;
        for (size_t i = 0; i < got.size() && ok; ++i) ok = same_bits(got[i], ref[i]);
        check(ok, "sparse w2 bitwise nrows=" + std::to_string(nrows));
    }
}

void test_w1_paths(Bench& b) {
    for (int T = 1; T <= 3; ++T) {
        for (int tasks = 1; tasks <= 10; ++tasks) {
            for (int mode = 0; mode < 3; ++mode) {
                set_tasks(b, T, tasks, mode);
                int total_rows = 0;
                {
                    std::vector<int32_t> tr((size_t) tasks);
                    ck(cudaMemcpy(tr.data(), b.task_rows, (size_t) tasks * 4, cudaMemcpyDeviceToHost), "tr");
                    for (int i = 0; i < tasks; ++i) total_rows += tr[(size_t) i];
                }
                for (int terms = 1; terms <= 2; ++terms) {
                    if (terms == 1)
                        f32_to_bf16(b.x, b.split_x, (int64_t) T * kLatent, nullptr);
                    else
                        mxfp4_prefill_split2(b.x, b.split_x, T, nullptr);
                    ck(cudaDeviceSynchronize(), "split");
                    ck(cudaMemset(b.h_act, 0, (size_t) kMaxEntries * kHidden * 2), "h zero");
                    mxfp4_prefill_grouped_w1_dev(b.task_blob, b.task_start, b.task_rows, b.token_rows, b.count_dev,
                                                 b.x, b.h_act, terms, T * kTopk, nullptr, b.split_x);
                    ck(cudaDeviceSynchronize(), "w1 split");
                    std::vector<uint16_t> a((size_t) total_rows * kHidden);
                    ck(cudaMemcpy(a.data(), b.h_act, a.size() * 2, cudaMemcpyDeviceToHost), "h split read");
                    ck(cudaMemset(b.h_act, 0, (size_t) kMaxEntries * kHidden * 2), "h zero2");
                    mxfp4_prefill_grouped_w1_dev(b.task_blob, b.task_start, b.task_rows, b.token_rows, b.count_dev,
                                                 b.x, b.h_act, terms, T * kTopk, nullptr, nullptr);
                    ck(cudaDeviceSynchronize(), "w1 direct");
                    std::vector<uint16_t> c((size_t) total_rows * kHidden);
                    ck(cudaMemcpy(c.data(), b.h_act, c.size() * 2, cudaMemcpyDeviceToHost), "h direct read");
                    check(std::memcmp(a.data(), c.data(), a.size() * 2) == 0,
                          "w1 split vs direct bitwise T=" + std::to_string(T) + " terms=" + std::to_string(terms) +
                              " mode=" + std::to_string(mode) + " tasks=" + std::to_string(tasks));
                }
            }
        }
    }
}

void test_w2_dense_warps(Bench& b) {
    for (int T = 1; T <= 3; ++T) {
        for (int tasks = 1; tasks <= 10; ++tasks) {
            for (int mode = 0; mode < 3; ++mode) {
                set_tasks(b, T, tasks, mode);
                int total_rows = 0;
                {
                    std::vector<int32_t> tr((size_t) tasks);
                    ck(cudaMemcpy(tr.data(), b.task_rows, (size_t) tasks * 4, cudaMemcpyDeviceToHost), "tr");
                    for (int i = 0; i < tasks; ++i) total_rows += tr[(size_t) i];
                }
                fill_hact(b, total_rows, 0x777u + (uint32_t) (T * 100 + mode * 10 + tasks));
                ck(cudaMemset(b.partials, 0, (size_t) kMaxEntries * kLatent * 4), "p zero");
                mxfp4_prefill_grouped_w2_dev(b.task_blob, b.task_start, b.task_rows, b.count_dev, b.h_act,
                                             b.partials, 10, nullptr, false);
                ck(cudaDeviceSynchronize(), "w2 w1 sync");
                std::vector<float> a((size_t) total_rows * kLatent);
                ck(cudaMemcpy(a.data(), b.partials, a.size() * 4, cudaMemcpyDeviceToHost), "w2 w1 read");
                ck(cudaMemset(b.partials, 0, (size_t) kMaxEntries * kLatent * 4), "p zero2");
                mxfp4_prefill_grouped_w2_dev(b.task_blob, b.task_start, b.task_rows, b.count_dev, b.h_act,
                                             b.partials, 20, nullptr, false);
                ck(cudaDeviceSynchronize(), "w2 w4 sync");
                std::vector<float> c((size_t) total_rows * kLatent);
                ck(cudaMemcpy(c.data(), b.partials, c.size() * 4, cudaMemcpyDeviceToHost), "w2 w4 read");
                check(std::memcmp(a.data(), c.data(), a.size() * 4) == 0,
                      "w2 dense one-warp vs four-warp bitwise T=" + std::to_string(T) + " mode=" +
                          std::to_string(mode) + " tasks=" + std::to_string(tasks));
            }
        }
    }
}

struct PlanRef {
    DeviceMoeLayerPlan plan{};
    std::vector<int32_t> mb_ids, mb_kind, cpu_rows, cpu_selection, cpu_group_expert, cpu_group_offset,
        cpu_group_count;
    int nvram = 0, ntasks = 0, ncpu = 0, ngroups = 0;
};

PlanRef plan_reference(const std::vector<int32_t>& ids, int topk, int n_experts,
                       const std::vector<int32_t>& res_layer, const std::vector<uint64_t>& slot_ptrs,
                       int n_slots) {
    PlanRef r;
    const int n = (int) ids.size();
    std::vector<int32_t> kind((size_t) n), pos((size_t) n), count((size_t) n), first_pos((size_t) n);
    std::vector<char> first((size_t) n, 1);
    r.plan.n_entries = n;
    for (int i = 0; i < n; ++i) {
        const int32_t e = ids[(size_t) i];
        const int slot = (e >= 0 && e < n_experts) ? res_layer[(size_t) e] : -1;
        kind[(size_t) i] = (slot >= 0 && slot < n_slots && slot_ptrs[(size_t) slot] != 0) ? 0 : 1;
    }
    for (int i = 0; i < n; ++i) {
        const int e = ids[(size_t) i];
        const int kd = kind[(size_t) i];
        int p = 0, c = 0, fp = 0;
        bool f = true;
        for (int j = 0; j < n; ++j) {
            const int ej = ids[(size_t) j];
            const int kj = kind[(size_t) j];
            const bool same = kj == kd;
            const bool eq = same && ej == e;
            const bool before = ej < e || (eq && j < i);
            p += (int) (same && before);
            c += (int) eq;
            f = f && !(eq && j < i);
            fp += (int) (kj == 0 && ej < e);
        }
        pos[(size_t) i] = p;
        count[(size_t) i] = c;
        first_pos[(size_t) i] = fp;
        first[(size_t) i] = f ? 1 : 0;
    }
    int nv = 0, nc = 0, nt = 0, ng = 0;
    for (int i = 0; i < n; ++i) {
        if (kind[(size_t) i] == 0) {
            ++nv;
            if (first[(size_t) i]) nt += (count[(size_t) i] + kDevMoeTaskRows - 1) / kDevMoeTaskRows;
        } else {
            ++nc;
            if (first[(size_t) i]) ++ng;
        }
    }
    r.plan.n_vram = nv;
    r.plan.n_vram_tasks = nt;
    r.plan.n_cpu = nc;
    r.plan.n_cpu_groups = ng;
    r.plan.wait_release = 0;
    r.mb_ids.assign(ids.begin(), ids.end());
    r.mb_kind = kind;
    r.cpu_rows.assign((size_t) nc, 0);
    r.cpu_selection.assign((size_t) nc, 0);
    r.cpu_group_expert.assign((size_t) ng, 0);
    r.cpu_group_offset.assign((size_t) ng, 0);
    r.cpu_group_count.assign((size_t) ng, 0);
    std::vector<int32_t> vram_rows((size_t) nv, 0);
    std::vector<int32_t> vram_start((size_t) nt, 0);
    std::vector<int32_t> vram_count((size_t) nt, 0);
    std::vector<uint64_t> vram_blobs((size_t) nt, 0);
    for (int i = 0; i < n; ++i) {
        const int kd = kind[(size_t) i];
        const int p = pos[(size_t) i];
        r.plan.kind[i] = kd;
        r.plan.order[i] = p;
        if (kd == 0) {
            vram_rows[(size_t) p] = i / topk;
            const int e = ids[(size_t) i];
            const int fp = first_pos[(size_t) i];
            const int off = p - fp;
            if ((off % kDevMoeTaskRows) == 0) {
                int g = 0;
                for (int j = 0; j < n; ++j)
                    if (kind[(size_t) j] == 0 && first[(size_t) j] && ids[(size_t) j] < e)
                        g += (count[(size_t) j] + kDevMoeTaskRows - 1) / kDevMoeTaskRows;
                g += off / kDevMoeTaskRows;
                const int slot = res_layer[(size_t) e];
                vram_blobs[(size_t) g] = slot_ptrs[(size_t) slot];
                vram_start[(size_t) g] = fp + off;
                vram_count[(size_t) g] = std::min(kDevMoeTaskRows, count[(size_t) i] - off);
            }
        } else {
            r.cpu_rows[(size_t) p] = i / topk;
            r.cpu_selection[(size_t) p] = i;
            if (first[(size_t) i]) {
                const int e = ids[(size_t) i];
                int g = 0;
                for (int j = 0; j < n; ++j)
                    if (kind[(size_t) j] == 1 && first[(size_t) j] && ids[(size_t) j] < e) ++g;
                r.cpu_group_expert[(size_t) g] = e;
                r.cpu_group_offset[(size_t) g] = p;
                r.cpu_group_count[(size_t) g] = count[(size_t) i];
            }
        }
    }
    for (int p = 0; p < nv; ++p) r.plan.vram_rows[p] = vram_rows[(size_t) p];
    for (int g = 0; g < nt; ++g) {
        r.plan.vram_start[g] = vram_start[(size_t) g];
        r.plan.vram_count[g] = vram_count[(size_t) g];
        r.plan.vram_blobs[g] = vram_blobs[(size_t) g];
    }
    return r;
}

void test_plan_parity(Bench& b) {
    std::vector<int32_t> res((size_t) kExperts);
    std::vector<uint64_t> slots((size_t) kMaxSlots);
    for (int i = 0; i < kMaxSlots; ++i)
        slots[(size_t) i] = (uint64_t) (b.blobs + (size_t) i * kBlob);
    std::mt19937 rng(0x5EEDu);
    for (int T = 1; T <= 8; ++T) {
        for (int mix = 0; mix < 4; ++mix) {
            // mix 0: all resident; 1: even experts resident; 2: first three resident; 3: none resident
            for (int i = 0; i < kExperts; ++i) {
                int slot = -1;
                if (mix == 0) slot = i;
                else if (mix == 1) slot = (i % 2 == 0) ? i : -1;
                else if (mix == 2) slot = (i < 3) ? i : -1;
                res[(size_t) i] = slot;
            }
            for (int i = 0; i < kMaxSlots; ++i) {
                // slots not referenced by res may still be non-null; plan only uses slot_ptrs[slot]
                slots[(size_t) i] = (uint64_t) (b.blobs + (size_t) i * kBlob);
            }
            ck(cudaMemcpy(b.res_dev, res.data(), res.size() * 4, cudaMemcpyHostToDevice), "res");
            ck(cudaMemcpy(b.slot_ptrs, slots.data(), slots.size() * 8, cudaMemcpyHostToDevice), "slots");
            std::vector<int32_t> ids((size_t) T * kTopk);
            for (int i = 0; i < (int) ids.size(); ++i) ids[(size_t) i] = (int32_t) (rng() % kExperts);
            ck(cudaMemcpy(b.ids_dev, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
            ck(cudaMemset(b.plan, 0, sizeof(DeviceMoeLayerPlan)), "plan zero");
            std::memset(b.mb_h, 0, sizeof(MoeLayerMailbox));
            const int seq = 7 + T;
            mxfp4_device_plan(b.ids_dev, T, kTopk, kExperts, seq, b.res_dev, b.slot_ptrs, kMaxSlots, b.plan,
                              b.mb_d, b.x, kLatent, nullptr);
            ck(cudaDeviceSynchronize(), "plan sync");
            PlanRef r = plan_reference(ids, kTopk, kExperts, res, slots, kMaxSlots);
            DeviceMoeLayerPlan p{};
            ck(cudaMemcpy(&p, b.plan, sizeof p, cudaMemcpyDeviceToHost), "plan read");
            bool ok = p.n_entries == r.plan.n_entries && p.n_vram == r.plan.n_vram &&
                      p.n_vram_tasks == r.plan.n_vram_tasks && p.n_cpu == r.plan.n_cpu &&
                      p.n_cpu_groups == r.plan.n_cpu_groups;
            for (int i = 0; i < r.plan.n_entries && ok; ++i)
                ok = p.kind[i] == r.plan.kind[i] && p.order[i] == r.plan.order[i];
            for (int i = 0; i < r.plan.n_vram && ok; ++i) ok = p.vram_rows[i] == r.plan.vram_rows[i];
            for (int g = 0; g < r.plan.n_vram_tasks && ok; ++g)
                ok = p.vram_start[g] == r.plan.vram_start[g] && p.vram_count[g] == r.plan.vram_count[g] &&
                     p.vram_blobs[g] == r.plan.vram_blobs[g];
            for (int i = 0; i < r.plan.n_entries && ok; ++i)
                ok = b.mb_h->ids[i] == r.mb_ids[(size_t) i] && b.mb_h->kind[i] == r.mb_kind[(size_t) i];
            for (int i = 0; i < r.plan.n_cpu && ok; ++i)
                ok = b.mb_h->cpu_rows[i] == r.cpu_rows[(size_t) i] &&
                     b.mb_h->cpu_selection[i] == r.cpu_selection[(size_t) i];
            for (int g = 0; g < r.plan.n_cpu_groups && ok; ++g)
                ok = b.mb_h->cpu_group_expert[g] == r.cpu_group_expert[(size_t) g] &&
                     b.mb_h->cpu_group_offset[g] == r.cpu_group_offset[(size_t) g] &&
                     b.mb_h->cpu_group_count[g] == r.cpu_group_count[(size_t) g];
            ok = ok && b.mb_h->n_entries == r.plan.n_entries && b.mb_h->n_cpu == r.plan.n_cpu &&
                 b.mb_h->n_cpu_groups == r.plan.n_cpu_groups && b.mb_h->ready == (uint32_t) seq;
            if (r.plan.n_cpu > 0 && ok) {
                std::vector<float> xh((size_t) T * kLatent);
                ck(cudaMemcpy(xh.data(), b.x, xh.size() * 4, cudaMemcpyDeviceToHost), "x read");
                ok = std::memcmp(b.mb_h->x, xh.data(), xh.size() * 4) == 0;
            }
            check(ok, "device plan parity T=" + std::to_string(T) + " mix=" + std::to_string(mix));
        }
    }
}

void test_combine(Bench& b) {
    for (int rows = 1; rows <= 3; ++rows) {
        const int entries = rows * kTopk;
        std::vector<int32_t> order((size_t) entries), kind((size_t) entries);
        std::vector<float> weights((size_t) entries);
        std::mt19937 rng(0xC0DEu + rows);
        std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
        for (int i = 0; i < entries; ++i) {
            order[(size_t) i] = (i * 7 + 3) % entries;
            kind[(size_t) i] = (i % 3 == 0) ? 1 : 0;
            weights[(size_t) i] = std::fabs(dist(rng)) + 0.01f;
        }
        std::vector<float> partials((size_t) entries * kLatent), cpu((size_t) entries * kLatent);
        for (float& v : partials) v = dist(rng);
        for (float& v : cpu) v = dist(rng) * 0.5f;
        ck(cudaMemcpy(b.order, order.data(), order.size() * 4, cudaMemcpyHostToDevice), "order");
        ck(cudaMemcpy(b.kind, kind.data(), kind.size() * 4, cudaMemcpyHostToDevice), "kind");
        ck(cudaMemcpy(b.w, weights.data(), weights.size() * 4, cudaMemcpyHostToDevice), "w");
        ck(cudaMemcpy(b.partials, partials.data(), partials.size() * 4, cudaMemcpyHostToDevice), "partials");
        ck(cudaMemcpy(b.cpu_partials, cpu.data(), cpu.size() * 4, cudaMemcpyHostToDevice), "cpu");
        int n_cpu = 1;
        uint32_t ack = 1, release = 0;
        ck(cudaMemcpy(b.n_cpu_dev, &n_cpu, 4, cudaMemcpyHostToDevice), "ncpu");
        ck(cudaMemcpy(b.ack_dev, &ack, 4, cudaMemcpyHostToDevice), "ack");
        ck(cudaMemcpy(b.release_dev, &release, 4, cudaMemcpyHostToDevice), "release");
        ck(cudaMemset(b.out, 0, (size_t) rows * kLatent * 4), "out zero");
        mxfp4_expert_combine_dev_wait(b.order, b.kind, b.w, b.partials, b.cpu_partials, rows, kTopk, kLatent,
                                      b.out, b.n_cpu_dev, b.ack_dev, 1, b.release_dev, nullptr);
        ck(cudaDeviceSynchronize(), "combine sync");
        std::vector<float> got((size_t) rows * kLatent);
        ck(cudaMemcpy(got.data(), b.out, got.size() * 4, cudaMemcpyDeviceToHost), "out read");
        std::vector<float> ref((size_t) rows * kLatent, 0.f);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < kLatent; ++c) {
                float acc = 0.f;
                for (int s = 0; s < kTopk; ++s) {
                    const int e = r * kTopk + s;
                    const int p = order[(size_t) e];
                    const float v = kind[(size_t) e] ? cpu[(size_t) p * kLatent + c]
                                                     : partials[(size_t) p * kLatent + c];
                    acc = std::fmaf(weights[(size_t) e], v, acc);
                }
                ref[(size_t) r * kLatent + c] = acc;
            }
        bool ok = true;
        for (size_t i = 0; i < got.size(); ++i) ok = ok && same_bits(got[i], ref[i]);
        check(ok, "combine dev wait parity rows=" + std::to_string(rows));
    }
}

// Fixed golden suite: run a deterministic mix of the changed kernels and hash all output bytes.
void golden_suite(Bench& b, uint64_t* out_hashes, int n_hashes) {
    // 3 hashes: w1 (terms 1..3), w2 (row and col), plan+mailbox.
    for (int i = 0; i < n_hashes; ++i) out_hashes[i] = 1469598103934665603ull;
    set_tasks(b, 2, 7, 2);
    int total_rows = 0;
    {
        std::vector<int32_t> tr((size_t) 7);
        ck(cudaMemcpy(tr.data(), b.task_rows, 7 * 4, cudaMemcpyDeviceToHost), "tr");
        for (int i = 0; i < 7; ++i) total_rows += tr[(size_t) i];
    }
    fill_hact(b, total_rows, 0xA11CEu);
    ck(cudaDeviceSynchronize(), "golden init");
    Fnv hw1, hw2, hplan;
    for (int terms = 1; terms <= 3; ++terms) {
        if (terms == 1)
            f32_to_bf16(b.x, b.split_x, (int64_t) 2 * kLatent, nullptr);
        else if (terms == 2)
            mxfp4_prefill_split2(b.x, b.split_x, 2, nullptr);
        ck(cudaDeviceSynchronize(), "golden split");
        ck(cudaMemset(b.h_act, 0, (size_t) kMaxEntries * kHidden * 2), "golden h zero");
        mxfp4_prefill_grouped_w1_dev(b.task_blob, b.task_start, b.task_rows, b.token_rows, b.count_dev, b.x, b.h_act,
                                     terms, 20, nullptr, terms <= 2 ? b.split_x : nullptr);
        ck(cudaDeviceSynchronize(), "golden w1");
        std::vector<uint16_t> h((size_t) total_rows * kHidden);
        ck(cudaMemcpy(h.data(), b.h_act, h.size() * 2, cudaMemcpyDeviceToHost), "golden h read");
        hw1.bytes(h.data(), h.size() * 2);
    }
    for (int col = 0; col < 2; ++col) {
        ck(cudaMemset(b.partials, 0, (size_t) kMaxEntries * kLatent * 4), "golden p zero");
        mxfp4_prefill_grouped_w2_dev(b.task_blob, b.task_start, b.task_rows, b.count_dev, b.h_act, b.partials, 20,
                                     nullptr, col != 0);
        ck(cudaDeviceSynchronize(), "golden w2");
        std::vector<float> p((size_t) total_rows * kLatent);
        ck(cudaMemcpy(p.data(), b.partials, p.size() * 4, cudaMemcpyDeviceToHost), "golden p read");
        hw2.bytes(p.data(), p.size() * 4);
    }
    {
        std::vector<int32_t> res((size_t) kExperts, -1), ids(20);
        std::vector<uint64_t> slots((size_t) kMaxSlots);
        for (int i = 0; i < kMaxSlots; ++i) slots[(size_t) i] = (uint64_t) (b.blobs + (size_t) i * kBlob);
        for (int i = 0; i < kExperts; ++i) res[(size_t) i] = (i % 3 == 0) ? i : -1;
        for (int i = 0; i < 20; ++i) ids[(size_t) i] = (int32_t) ((i * 5 + 1) % kExperts);
        ck(cudaMemcpy(b.res_dev, res.data(), res.size() * 4, cudaMemcpyHostToDevice), "golden res");
        ck(cudaMemcpy(b.slot_ptrs, slots.data(), slots.size() * 8, cudaMemcpyHostToDevice), "golden slots");
        ck(cudaMemcpy(b.ids_dev, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "golden ids");
        ck(cudaMemset(b.plan, 0, sizeof(DeviceMoeLayerPlan)), "golden plan zero");
        std::memset(b.mb_h, 0, sizeof(MoeLayerMailbox));
        mxfp4_device_plan(b.ids_dev, 2, kTopk, kExperts, 42, b.res_dev, b.slot_ptrs, kMaxSlots, b.plan, b.mb_d,
                          b.x, kLatent, nullptr);
        ck(cudaDeviceSynchronize(), "golden plan");
        DeviceMoeLayerPlan p{};
        ck(cudaMemcpy(&p, b.plan, sizeof p, cudaMemcpyDeviceToHost), "golden plan read");
        hplan.value(p.n_entries);
        hplan.value(p.n_vram);
        hplan.value(p.n_vram_tasks);
        hplan.value(p.n_cpu);
        hplan.value(p.n_cpu_groups);
        for (int i = 0; i < p.n_entries; ++i) {
            hplan.value(p.kind[i]);
            hplan.value(p.order[i]);
        }
        for (int i = 0; i < p.n_vram; ++i) hplan.value(p.vram_rows[i]);
        for (int g = 0; g < p.n_vram_tasks; ++g) {
            hplan.value(p.vram_start[g]);
            hplan.value(p.vram_count[g]);
            hplan.value(p.vram_blobs[g]);
        }
        for (int i = 0; i < p.n_entries; ++i) {
            hplan.value(b.mb_h->ids[i]);
            hplan.value(b.mb_h->kind[i]);
        }
        for (int i = 0; i < p.n_cpu; ++i) {
            hplan.value(b.mb_h->cpu_rows[i]);
            hplan.value(b.mb_h->cpu_selection[i]);
        }
        for (int g = 0; g < p.n_cpu_groups; ++g) {
            hplan.value(b.mb_h->cpu_group_expert[g]);
            hplan.value(b.mb_h->cpu_group_offset[g]);
            hplan.value(b.mb_h->cpu_group_count[g]);
        }
        if (p.n_cpu > 0) {
            std::vector<float> xh((size_t) 2 * kLatent);
            ck(cudaMemcpy(xh.data(), b.x, xh.size() * 4, cudaMemcpyDeviceToHost), "golden x read");
            hplan.bytes(xh.data(), xh.size() * 4);
        }
    }
    out_hashes[0] = hw1.h;
    out_hashes[1] = hw2.h;
    out_hashes[2] = hplan.h;
}

float time_best_us(void (*fn)(Bench&, int, int), Bench& b, int T, int tasks, int iters) {
    for (int i = 0; i < 5; ++i) fn(b, T, tasks);
    ck(cudaDeviceSynchronize(), "bench warm");
    float best = 1e30f;
    for (int rep = 0; rep < 3; ++rep) {
        cudaEvent_t a, e;
        ck(cudaEventCreate(&a), "ev");
        ck(cudaEventCreate(&e), "ev");
        ck(cudaEventRecord(a), "rec");
        for (int i = 0; i < iters; ++i) fn(b, T, tasks);
        ck(cudaEventRecord(e), "rec");
        ck(cudaEventSynchronize(e), "sync");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, a, e), "elapsed");
        best = std::min(best, ms * 1000.f / (float) iters);
        cudaEventDestroy(a);
        cudaEventDestroy(e);
    }
    return best;
}

void bench_w1(Bench& b, int T, int tasks) {
    (void) tasks;
    mxfp4_prefill_grouped_w1_dev(b.task_blob, b.task_start, b.task_rows, b.token_rows, b.count_dev, b.x, b.h_act, 1,
                                 T * kTopk, nullptr, b.split_x);
}
void bench_w2col(Bench& b, int T, int tasks) {
    (void) tasks;
    mxfp4_prefill_grouped_w2_dev(b.task_blob, b.task_start, b.task_rows, b.count_dev, b.h_act, b.partials,
                                 T * kTopk, nullptr, true);
}
void bench_w2row(Bench& b, int T, int tasks) {
    (void) tasks;
    mxfp4_prefill_grouped_w2_dev(b.task_blob, b.task_start, b.task_rows, b.count_dev, b.h_act, b.partials,
                                 T * kTopk, nullptr, false);
}
void bench_plan(Bench& b, int T, int tasks) {
    (void) tasks;
    mxfp4_device_plan(b.ids_dev, T, kTopk, kExperts, 1, b.res_dev, b.slot_ptrs, kMaxSlots, b.plan, b.mb_d, b.x,
                      kLatent, nullptr);
}
void bench_combine(Bench& b, int T, int tasks) {
    (void) tasks;
    mxfp4_expert_combine_dev_wait(b.order, b.kind, b.w, b.partials, b.cpu_partials, T, kTopk, kLatent, b.out,
                                  b.n_cpu_dev, b.ack_dev, 1, b.release_dev, nullptr);
}

void run_bench(Bench& b) {
    int32_t res[kExperts];
    uint64_t slots[kMaxSlots];
    for (int i = 0; i < kExperts; ++i) res[i] = i;
    for (int i = 0; i < kMaxSlots; ++i) slots[i] = (uint64_t) (b.blobs + (size_t) i * kBlob);
    ck(cudaMemcpy(b.res_dev, res, sizeof res, cudaMemcpyHostToDevice), "bench res");
    ck(cudaMemcpy(b.slot_ptrs, slots, sizeof slots, cudaMemcpyHostToDevice), "bench slots");
    int32_t ncpu = 0;
    ck(cudaMemcpy(b.n_cpu_dev, &ncpu, 4, cudaMemcpyHostToDevice), "bench ncpu");
    // Warm the card clocks with the per-row FFN before the small-T sweep.
    for (int i = 0; i < 4000; ++i)
        mxfp4_expert_ffn(reinterpret_cast<const uint8_t* const*>(b.slot_ptrs), kTopk, b.x, b.w, kLatent, kHidden,
                         b.ref_h, b.ref_out, nullptr);
    ck(cudaDeviceSynchronize(), "bench clock warm");
    auto boost = [&]() {
        for (int i = 0; i < 200; ++i)
            mxfp4_expert_ffn(reinterpret_cast<const uint8_t* const*>(b.slot_ptrs), kTopk, b.x, b.w, kLatent,
                             kHidden, b.ref_h, b.ref_out, nullptr);
        ck(cudaDeviceSynchronize(), "bench boost");
    };
    for (int T = 1; T <= 3; ++T) {
        for (int tasks : {1, 5, 10}) {
            set_tasks(b, T, tasks, 1);
            f32_to_bf16(b.x, b.split_x, (int64_t) T * kLatent, nullptr);
            ck(cudaDeviceSynchronize(), "bench split");
            boost();
            const float w1 = time_best_us(bench_w1, b, T, tasks, 50);
            boost();
            const float w2c = time_best_us(bench_w2col, b, T, tasks, 50);
            boost();
            const float w2r = time_best_us(bench_w2row, b, T, tasks, 50);
            boost();
            const float comb = time_best_us(bench_combine, b, T, tasks, 100);
            boost();
            const float plan = time_best_us(bench_plan, b, T, tasks, 100);
            std::printf("bench T=%d tasks=%2d | w1=%.2f w2col=%.2f w2row=%.2f combine=%.2f plan=%.2f us\n", T, tasks,
                        w1, w2c, w2r, comb, plan);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool print_golden = false;
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--print-golden") == 0) print_golden = true;
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }
    Bench b;
    alloc_all(b);
    init_blobs(b);

    // Core parity checks.
    test_sparse_parity(b);
    test_sparse_large_rows(b);
    test_w1_paths(b);
    test_w2_dense_warps(b);
    test_plan_parity(b);
    test_combine(b);

    // Golden hashes captured from the pre-change build for the fixed mixed-row suite.
    uint64_t gh[3];
    golden_suite(b, gh, 3);
    if (print_golden) {
        std::printf("golden %016llx %016llx %016llx\n", (unsigned long long) gh[0], (unsigned long long) gh[1],
                    (unsigned long long) gh[2]);
    } else {
        const uint64_t expect[3] = {
            0x10b5392ad9163adeull, 0x6c3ef74d3129cd19ull, 0xa85ff408a0b8dffdull};
        if (expect[0] != 0 || expect[1] != 0 || expect[2] != 0) {
            check(gh[0] == expect[0], "golden w1 hash " + std::to_string(gh[0]));
            check(gh[1] == expect[1], "golden w2 hash " + std::to_string(gh[1]));
            check(gh[2] == expect[2], "golden plan hash " + std::to_string(gh[2]));
        }
    }

    if (do_bench) run_bench(b);

    if (failures == 0) {
        std::printf("mxfp4 small-T parity: all checks passed\n");
        return 0;
    }
    std::printf("mxfp4 small-T parity: %d failures\n", failures);
    return 1;
}
