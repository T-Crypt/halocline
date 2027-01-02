// tests/models/mistral5/device_moe_gpu_test.cpp - device-planned decode MoE tail: plan grouping, resident grouped
// kernels, mapped CPU mailbox service, wait kernel and combined output against the per-row reference.
#include "halo/models/mistral5/kernels.hpp"
#include "halo/kernels/iq_kernels.hpp"
#include "halo/models/mistral5/iq_native_m5.hpp"
#include "models/mistral5/cpu_expert.hpp"
#include "require_gpu.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <thread>
#include <vector>

namespace {

using namespace halo::models::mistral5;
using namespace halo::models::mistral5::kernels;
namespace hk = ::halo::kernels;
namespace m5k = ::halo::mistral5::kernels;

constexpr int kBlob = 3342336;
constexpr int kLatent = 768;
constexpr int kHidden = 4096;
constexpr int kTopk = 10;
constexpr int kExperts = 16;
constexpr int kMaxT = 8;
constexpr int kSlots = 4;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

struct Fixture {
    uint8_t* blob_dev = nullptr;
    uint8_t* cache_base = nullptr;
    DeviceMoeLayerPlan* plan = nullptr;
    MoeLayerMailbox* mb_h = nullptr;
    MoeLayerMailbox* mb_d = nullptr;
    int32_t* res_dev = nullptr;
    int32_t* ids_dev = nullptr;
    float* x_dev = nullptr;
    float* w_dev = nullptr;
    float* h_group = nullptr;
    float* partials = nullptr;
    float* out = nullptr;
    float* ref = nullptr;
    uint64_t* slot_ptrs = nullptr;
    uint64_t* ref_ptrs = nullptr;
    float* ref_h = nullptr;
};

bool setup(Fixture& f) {
    bool ok = cudaMalloc((void**) &f.blob_dev, (size_t) kExperts * kBlob) == cudaSuccess &&
              cudaMalloc((void**) &f.cache_base, (size_t) kSlots * kBlob) == cudaSuccess &&
              cudaMalloc((void**) &f.plan, sizeof(DeviceMoeLayerPlan)) == cudaSuccess &&
              cudaMalloc((void**) &f.res_dev, kExperts * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc((void**) &f.ids_dev, kMaxT * kTopk * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc((void**) &f.x_dev, kMaxT * kLatent * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**) &f.w_dev, kMaxT * kTopk * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**) &f.h_group, kMaxT * kTopk * kHidden * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**) &f.partials, kMaxT * kTopk * kLatent * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**) &f.out, kMaxT * kLatent * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**) &f.ref, kMaxT * kLatent * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**) &f.slot_ptrs, kSlots * sizeof(uint64_t)) == cudaSuccess &&
              cudaMalloc((void**) &f.ref_ptrs, kTopk * sizeof(uint64_t)) == cudaSuccess &&
              cudaMalloc((void**) &f.ref_h, kTopk * kHidden * sizeof(float)) == cudaSuccess;
    void* h = nullptr;
    void* d = nullptr;
    ok = ok && cudaHostAlloc(&h, sizeof(MoeLayerMailbox), cudaHostAllocMapped) == cudaSuccess &&
         cudaHostGetDevicePointer(&d, h, 0) == cudaSuccess;
    if (ok) {
        f.mb_h = static_cast<MoeLayerMailbox*>(h);
        f.mb_d = static_cast<MoeLayerMailbox*>(d);
        std::memset(h, 0, sizeof(MoeLayerMailbox));
    }
    return ok;
}

void run_case(Fixture& f, const std::vector<uint8_t>& blobs, const std::vector<int32_t>& table,
              const std::vector<int32_t>& ids, int T, std::mt19937& rng, bool graph = false) {
    using namespace std::chrono;
    const int entries = T * kTopk;
    std::vector<float> x((size_t) T * kLatent);
    std::uniform_real_distribution<float> uniform(-0.25f, 0.25f);
    for (float& v : x) v = uniform(rng);
    std::vector<float> w((size_t) entries);
    for (float& v : w) v = uniform(rng);
    check(cudaMemcpy(f.res_dev, table.data(), kExperts * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess,
          "residency table upload");
    check(cudaMemcpy(f.ids_dev, ids.data(), (size_t) entries * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess,
          "ids upload");
    check(cudaMemcpy(f.x_dev, x.data(), (size_t) T * kLatent * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
          "x upload");
    check(cudaMemcpy(f.w_dev, w.data(), (size_t) entries * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
          "weights upload");
    // Reference: the per-row kernel over the source blobs.
    std::vector<float> ref((size_t) T * kLatent, 0.f);
    for (int r = 0; r < T; ++r) {
        std::vector<uint64_t> ptrs((size_t) kTopk);
        for (int s = 0; s < kTopk; ++s)
            ptrs[(size_t) s] = (uint64_t) (f.blob_dev + (size_t) ids[(size_t) r * kTopk + s] * kBlob);
        check(cudaMemcpy(f.ref_ptrs, ptrs.data(), kTopk * sizeof(uint64_t), cudaMemcpyHostToDevice) == cudaSuccess,
              "reference pointers");
        mxfp4_expert_ffn(reinterpret_cast<const uint8_t* const*>(f.ref_ptrs), kTopk, f.x_dev + (size_t) r * kLatent,
                         f.w_dev + (size_t) r * kTopk, kLatent, kHidden, f.ref_h, f.ref + (size_t) r * kLatent, nullptr);
    }
    check(cudaMemcpy(ref.data(), f.ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
          "reference readback");

    f.mb_h->ready = 0;
    f.mb_h->ack = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    cudaGraphExec_t graph_exec = nullptr;
    cudaStream_t cap_stream = nullptr;
    if (graph) {
        check(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking) == cudaSuccess, "capture stream");
        check(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "begin capture");
    }
    const cudaStream_t s = graph ? cap_stream : nullptr;
    mxfp4_device_plan(f.ids_dev, T, kTopk, kExperts, 1, f.res_dev, f.slot_ptrs, kSlots, f.plan, f.mb_d, f.x_dev,
                      kLatent, s);
    uint16_t* h_act = reinterpret_cast<uint16_t*>(f.h_group);
    check(mxfp4_prefill_grouped_w1_dev(f.plan->vram_blobs, f.plan->vram_start, f.plan->vram_count,
                                       f.plan->vram_rows, &f.plan->n_vram_tasks, f.x_dev, h_act, 2, entries, s),
          "device-plan tensor-core w1");
    check(mxfp4_prefill_grouped_w2_dev(f.plan->vram_blobs, f.plan->vram_start, f.plan->vram_count,
                                       &f.plan->n_vram_tasks, h_act, f.partials, entries, s),
          "device-plan tensor-core w2");
    mxfp4_device_wait(&f.plan->n_cpu, &f.mb_d->ack, 1, s);
    mxfp4_expert_combine_dev(f.plan->order, f.plan->kind, f.w_dev, f.partials, f.mb_d->partials, T, kTopk, kLatent,
                             f.out, s);
    if (graph) {
        cudaGraph_t cap = nullptr;
        check(cudaStreamEndCapture(cap_stream, &cap) == cudaSuccess && cap != nullptr, "end capture");
        check(cudaGraphInstantiate(&graph_exec, cap, 0) == cudaSuccess && graph_exec != nullptr, "instantiate");
        cudaGraphDestroy(cap);
        check(cudaGraphLaunch(graph_exec, cap_stream) == cudaSuccess, "graph launch");
    }

    const auto t0 = steady_clock::now();
    bool doorbell_timeout = false;
    while (*(volatile uint32_t*) &f.mb_h->ready < 1) {
        if (steady_clock::now() - t0 >= seconds(10)) {
            check(false, "plan doorbell");
            doorbell_timeout = true;
            break;
        }
        std::this_thread::yield();
    }
    if (doorbell_timeout) {
        // release a queued wait kernel so the stream can finish instead of spinning forever
        *(volatile uint32_t*) &f.mb_h->ack = 1;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        cudaDeviceSynchronize();
        if (graph_exec != nullptr) cudaGraphExecDestroy(graph_exec);
        if (cap_stream != nullptr) cudaStreamDestroy(cap_stream);
        return;
    }
    int n_cpu = f.mb_h->n_cpu;
    int n_groups = f.mb_h->n_cpu_groups;
    check(f.mb_h->n_entries == entries, "plan entries");
    check(n_cpu >= 0 && n_cpu <= entries, "plan CPU count");
    check(n_groups >= 0 && n_groups <= entries, "plan CPU groups");
    for (int g = 0; g < n_groups; ++g) {
        const int e = f.mb_h->cpu_group_expert[g];
        const int off = f.mb_h->cpu_group_offset[g];
        const int count = f.mb_h->cpu_group_count[g];
        check(e >= 0 && e < kExperts && off >= 0 && count > 0 && off + count <= n_cpu, "CPU group bounds");
        cpu_mxfp4_expert_once(blobs.data() + (size_t) e * kBlob, f.mb_h->x, f.mb_h->cpu_rows + off, count,
                              f.mb_h->partials + (size_t) off * kLatent);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *(volatile uint32_t*) &f.mb_h->ack = 1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    check((cap_stream != nullptr ? cudaStreamSynchronize(cap_stream) : cudaDeviceSynchronize()) == cudaSuccess,
          "device tail kernels completed");
    if (graph_exec != nullptr) cudaGraphExecDestroy(graph_exec);
    if (cap_stream != nullptr) cudaStreamDestroy(cap_stream);
    std::vector<float> got((size_t) T * kLatent);
    check(cudaMemcpy(got.data(), f.out, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
          "output readback");
    float max_abs = 0.f, max_ref = 0.f, max_diff = 0.f;
    for (size_t i = 0; i < got.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(got[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
        max_diff = std::max(max_diff, std::fabs(got[i] - ref[i]));
    }
    check(std::isfinite(max_abs), "output finite");
    check(max_diff <= 2e-3f * (1.f + max_ref), "device tail matches per-row reference");
    if (failures) std::printf("  T=%d max_diff=%g max_ref=%g\n", T, max_diff, max_ref);
}

std::vector<uint8_t> make_native_iq_blob(int w1_type, int w2_type, size_t w1_bytes, size_t w2_bytes,
                                        std::mt19937& rng) {
    std::vector<uint8_t> b(w1_bytes + w2_bytes);
    for (uint8_t& v : b) v = (uint8_t) (rng() & 0xff);
    const auto finite_scales = [&](size_t off, size_t bytes, int type) {
        if (type == 39) {
            for (size_t o = off; o < off + bytes; o += 17) b[o] = (uint8_t) (117 + rng() % 7);
            return;
        }
        const size_t bs = m5k::iq_row_bytes(type, 256);
        for (size_t o = off; o + 2 <= off + bytes; o += bs) {
            const uint16_t d = (uint16_t) (((2 + rng() % 5) << 10) | (rng() & 0x3ff));
            std::memcpy(&b[o], &d, 2);
        }
    };
    finite_scales(0, w1_bytes, w1_type);
    finite_scales(w1_bytes, w2_bytes, w2_type);
    return b;
}

bool device_bytes_equal(const void* a, const void* b, size_t bytes) {
    if (bytes == 0) return true;
    std::vector<uint8_t> x(bytes), y(bytes);
    if (cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    return std::memcmp(x.data(), y.data(), bytes) == 0;
}

bool device_bytes_equal_value(const void* base, size_t offset, size_t bytes, uint8_t value) {
    if (bytes == 0) return true;
    std::vector<uint8_t> x(bytes);
    const uint8_t* p = static_cast<const uint8_t*>(base) + offset;
    if (cudaMemcpy(x.data(), p, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    for (uint8_t v : x)
        if (v != value) return false;
    return true;
}

void test_native_iq_pair(Fixture& f, int w1_type, int w2_type, std::mt19937& rng) {
    constexpr int kNRes = 4;
    constexpr int kMaxEntries = kMaxT * kTopk;
    const size_t rb1 = m5k::iq_row_bytes(w1_type, kLatent);
    const size_t rb2 = m5k::iq_row_bytes(w2_type, kHidden);
    const size_t w1_bytes = rb1 * (size_t) kHidden;
    const size_t w2_bytes = rb2 * (size_t) kLatent;
    const size_t blob_bytes = w1_bytes + w2_bytes;
    std::vector<uint8_t> blobs((size_t) kNRes * blob_bytes);
    for (int e = 0; e < kNRes; ++e) {
        const std::vector<uint8_t> one = make_native_iq_blob(w1_type, w2_type, w1_bytes, w2_bytes, rng);
        std::memcpy(blobs.data() + (size_t) e * blob_bytes, one.data(), blob_bytes);
    }

    const size_t h_bytes = (size_t) kMaxEntries * kHidden * sizeof(float);
    const size_t hq_bytes = (size_t) kMaxEntries * (kHidden / 32) * 36;
    const size_t p_bytes = (size_t) kMaxEntries * kLatent * sizeof(float);
    const size_t xq_bytes = (size_t) kMaxT * (kLatent / 32) * 36;
    uint8_t *blob_dev = nullptr, *hq_dev = nullptr, *hq_ref = nullptr, *xq_dev = nullptr;
    float *h_dev = nullptr, *h_ref = nullptr, *partials_dev = nullptr, *partials_ref = nullptr;
    uint64_t* ref_blob_dev = nullptr;
    int32_t* ref_rows_dev = nullptr;
    bool alloc_ok =
        cudaMalloc((void**) &blob_dev, blobs.size()) == cudaSuccess &&
        cudaMalloc((void**) &h_dev, h_bytes) == cudaSuccess &&
        cudaMalloc((void**) &h_ref, h_bytes) == cudaSuccess &&
        cudaMalloc((void**) &hq_dev, hq_bytes) == cudaSuccess &&
        cudaMalloc((void**) &hq_ref, hq_bytes) == cudaSuccess &&
        cudaMalloc((void**) &partials_dev, p_bytes) == cudaSuccess &&
        cudaMalloc((void**) &partials_ref, p_bytes) == cudaSuccess &&
        cudaMalloc((void**) &xq_dev, xq_bytes) == cudaSuccess &&
        cudaMalloc((void**) &ref_blob_dev, (size_t) kMaxEntries * sizeof(uint64_t)) == cudaSuccess &&
        cudaMalloc((void**) &ref_rows_dev, (size_t) kMaxEntries * sizeof(int32_t)) == cudaSuccess;
    check(alloc_ok, "native IQ test allocations");
    if (alloc_ok) {
        alloc_ok = cudaMemcpy(blob_dev, blobs.data(), blobs.size(), cudaMemcpyHostToDevice) == cudaSuccess;
        const int32_t res_h[kNRes] = {0, 1, 2, 3};
        uint64_t slot_h[kNRes];
        for (int e = 0; e < kNRes; ++e)
            slot_h[e] = (uint64_t) reinterpret_cast<uintptr_t>(blob_dev + (size_t) e * blob_bytes);
        alloc_ok = alloc_ok &&
                   cudaMemcpy(f.res_dev, res_h, sizeof res_h, cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(f.slot_ptrs, slot_h, sizeof slot_h, cudaMemcpyHostToDevice) == cudaSuccess;
        check(alloc_ok, "native IQ test blob upload");
    }

    for (int T : {1, 3, 8}) {
        if (!alloc_ok) break;
        const int entries = T * kTopk;
        const int before = failures;
        std::vector<int32_t> ids((size_t) entries);
        for (int r = 0; r < T; ++r)
            for (int s = 0; s < kTopk; ++s) ids[(size_t) (r * kTopk + s)] = (r + 3 * s) % kNRes;
        std::uniform_real_distribution<float> uniform(-0.5f, 0.5f);
        std::vector<float> x((size_t) T * kLatent);
        for (float& v : x) v = uniform(rng);
        std::vector<float> w((size_t) entries);
        for (float& v : w) v = 0.05f + 0.95f * (uniform(rng) + 0.5f);
        check(cudaMemcpy(f.ids_dev, ids.data(), (size_t) entries * sizeof(int32_t), cudaMemcpyHostToDevice) ==
                  cudaSuccess &&
                  cudaMemcpy(f.x_dev, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(f.w_dev, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
              "native IQ test inputs");
        // The readback copies the entire plan, including padding and inactive task slots.
        check(cudaMemset(f.plan, 0x5A, sizeof(*f.plan)) == cudaSuccess, "native IQ plan poison");
        mxfp4_device_plan(f.ids_dev, T, kTopk, kNRes, 1, f.res_dev, f.slot_ptrs, kNRes, f.plan, f.mb_d, f.x_dev,
                          kLatent, nullptr);
        check(cudaDeviceSynchronize() == cudaSuccess, "native IQ plan sync");
        DeviceMoeLayerPlan plan_h{};
        check(cudaMemcpy(&plan_h, f.plan, sizeof plan_h, cudaMemcpyDeviceToHost) == cudaSuccess,
              "native IQ plan readback");
        check(plan_h.n_entries == entries && plan_h.n_vram == entries && plan_h.n_cpu == 0 &&
                  plan_h.n_vram_tasks > 0,
              "native IQ plan all resident");
        check(plan_h.n_vram_tasks <= kDevMoeMaxEntries, "native IQ plan task bound");

        std::vector<uint64_t> ref_blob_h((size_t) entries, 0);
        std::vector<int32_t> ref_rows_h((size_t) entries, 0);
        std::vector<int> seen((size_t) entries, 0);
        const uint64_t blob_lo = (uint64_t) reinterpret_cast<uintptr_t>(blob_dev);
        for (int g = 0; g < plan_h.n_vram_tasks; ++g) {
            const int st = plan_h.vram_start[g], n = plan_h.vram_count[g];
            check(st >= 0 && n > 0 && n <= kDevMoeTaskRows && st + n <= entries, "native IQ plan task bounds");
            if (st < 0 || n <= 0 || st + n > entries) continue;
            check(plan_h.vram_blobs[g] >= blob_lo && plan_h.vram_blobs[g] < blob_lo + blobs.size(),
                  "native IQ plan blob pointer");
            for (int j = 0; j < n; ++j) {
                const int pos = st + j;
                ++seen[(size_t) pos];
                ref_blob_h[(size_t) pos] = plan_h.vram_blobs[g];
                ref_rows_h[(size_t) pos] = plan_h.vram_rows[pos];
                check(plan_h.vram_rows[pos] >= 0 && plan_h.vram_rows[pos] < T, "native IQ plan token row");
            }
        }
        bool covered = true;
        for (int pos = 0; pos < entries; ++pos) covered = covered && seen[(size_t) pos] == 1;
        check(covered, "native IQ plan covers resident entries");
        check(cudaMemcpy(ref_blob_dev, ref_blob_h.data(), (size_t) entries * sizeof(uint64_t),
                         cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(ref_rows_dev, ref_rows_h.data(), (size_t) entries * sizeof(int32_t),
                             cudaMemcpyHostToDevice) == cudaSuccess,
              "native IQ reference arrays");

        hk::quantize_q8_1_rows(f.x_dev, T, kLatent, xq_dev, nullptr);
        m5k::iq_native_single_w1_grouped(w1_type, rb1, ref_blob_dev, ref_rows_dev, entries, T, xq_dev, h_ref, nullptr);
        m5k::iq_native_act_quant_grouped(h_ref, entries, hq_ref, nullptr);
        m5k::iq_native_single_w2_grouped(w2_type, rb2, w1_bytes, ref_blob_dev, entries, hq_ref, partials_ref,
                                        nullptr);

        check(cudaMemset(h_dev, 0xA5, h_bytes) == cudaSuccess && cudaMemset(hq_dev, 0xA5, hq_bytes) == cudaSuccess &&
                  cudaMemset(partials_dev, 0xA5, p_bytes) == cudaSuccess,
              "native IQ devplan poison");
        const bool w1_ok = m5k::iq_native_single_w1_grouped_dev(
            w1_type, rb1, f.plan->vram_blobs, f.plan->vram_start, f.plan->vram_count, f.plan->vram_rows,
            &f.plan->n_vram_tasks, entries, xq_dev, h_dev, entries, nullptr);
        const bool aq_ok = m5k::iq_native_act_quant_grouped_dev(h_dev, &f.plan->n_vram, entries, hq_dev, nullptr);
        const bool w2_ok = m5k::iq_native_single_w2_grouped_dev(
            w2_type, rb2, w1_bytes, f.plan->vram_blobs, f.plan->vram_start, f.plan->vram_count, &f.plan->n_vram_tasks,
            entries, hq_dev, partials_dev, entries, nullptr);
        check(w1_ok && aq_ok && w2_ok, "native IQ devplan calls");
        check(cudaDeviceSynchronize() == cudaSuccess, "native IQ devplan sync");

        check(device_bytes_equal(h_dev, h_ref, (size_t) entries * kHidden * sizeof(float)),
              "native IQ devplan w1 parity");
        check(device_bytes_equal(hq_dev, hq_ref, (size_t) entries * (kHidden / 32) * 36),
              "native IQ devplan act-quant parity");
        check(device_bytes_equal(partials_dev, partials_ref, (size_t) entries * kLatent * sizeof(float)),
              "native IQ devplan w2 parity");
        const size_t h_tail = (size_t) (kMaxEntries - entries) * kHidden * sizeof(float);
        const size_t hq_tail = (size_t) (kMaxEntries - entries) * (kHidden / 32) * 36;
        const size_t p_tail = (size_t) (kMaxEntries - entries) * kLatent * sizeof(float);
        check(device_bytes_equal_value(h_dev, (size_t) entries * kHidden * sizeof(float), h_tail, 0xA5),
              "native IQ devplan w1 tail untouched");
        check(device_bytes_equal_value(hq_dev, (size_t) entries * (kHidden / 32) * 36, hq_tail, 0xA5),
              "native IQ devplan act-quant tail untouched");
        check(device_bytes_equal_value(partials_dev, (size_t) entries * kLatent * sizeof(float), p_tail, 0xA5),
              "native IQ devplan w2 tail untouched");

        mxfp4_expert_combine_dev(f.plan->order, f.plan->kind, f.w_dev, partials_dev, f.mb_d->partials, T, kTopk,
                                 kLatent, f.out, nullptr);
        mxfp4_expert_combine_dev(f.plan->order, f.plan->kind, f.w_dev, partials_ref, f.mb_d->partials, T, kTopk,
                                 kLatent, f.ref, nullptr);
        check(cudaDeviceSynchronize() == cudaSuccess, "native IQ combine sync");
        check(device_bytes_equal(f.out, f.ref, (size_t) T * kLatent * sizeof(float)),
              "native IQ devplan combine parity");
        if (failures != before)
            std::printf("  native IQ type %d/%d T=%d\n", w1_type, w2_type, T);
    }

    cudaFree(blob_dev);
    cudaFree(h_dev);
    cudaFree(h_ref);
    cudaFree(hq_dev);
    cudaFree(hq_ref);
    cudaFree(partials_dev);
    cudaFree(partials_ref);
    cudaFree(xq_dev);
    cudaFree(ref_blob_dev);
    cudaFree(ref_rows_dev);
}

struct PlanRef {
    int32_t n_entries = 0, n_vram = 0, n_vram_tasks = 0, n_cpu = 0, n_cpu_groups = 0;
    std::vector<int32_t> kind, order, vram_rows, vram_start, vram_count;
    std::vector<uint64_t> vram_blobs;
    std::vector<int32_t> mb_ids, mb_kind, cpu_rows, cpu_selection, cpu_group_expert, cpu_group_offset,
        cpu_group_count;
};

PlanRef build_plan_ref(const std::vector<int32_t>& ids, int topk, int n_experts,
                       const std::vector<int32_t>& res_layer, const std::vector<uint64_t>& slot_ptrs, int n_slots) {
    constexpr int32_t kSentinel = (int32_t) 0x5A5A5A5A;
    constexpr uint64_t kSentinel64 = 0x5A5A5A5A5A5A5A5Aull;
    const int n = (int) ids.size();
    PlanRef r;
    r.n_entries = n;
    r.kind.assign(kDevMoeMaxEntries, kSentinel);
    r.order.assign(kDevMoeMaxEntries, kSentinel);
    r.vram_rows.assign(kDevMoeMaxEntries, kSentinel);
    r.vram_start.assign(kDevMoeMaxEntries, kSentinel);
    r.vram_count.assign(kDevMoeMaxEntries, kSentinel);
    r.vram_blobs.assign(kDevMoeMaxEntries, kSentinel64);
    r.mb_ids.assign(kDevMoeMaxEntries, 0);
    r.mb_kind.assign(kDevMoeMaxEntries, 0);
    r.cpu_rows.assign(kDevMoeMaxEntries, 0);
    r.cpu_selection.assign(kDevMoeMaxEntries, 0);
    r.cpu_group_expert.assign(kDevMoeMaxEntries, 0);
    r.cpu_group_offset.assign(kDevMoeMaxEntries, 0);
    r.cpu_group_count.assign(kDevMoeMaxEntries, 0);

    std::map<int32_t, int> count0, count1;
    for (int i = 0; i < n; ++i) {
        const int32_t e = ids[(size_t) i];
        const int slot = (e >= 0 && e < n_experts) ? res_layer[(size_t) e] : -1;
        const int kd = (slot >= 0 && slot < n_slots && slot_ptrs[(size_t) slot] != 0) ? 0 : 1;
        r.kind[(size_t) i] = kd;
        r.mb_kind[(size_t) i] = kd;
        r.mb_ids[(size_t) i] = e;
        if (kd == 0)
            ++count0[e];
        else
            ++count1[e];
    }
    std::vector<int32_t> pos((size_t) n, 0), cnt((size_t) n, 0);
    std::vector<char> first((size_t) n, 1);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (r.kind[(size_t) j] != r.kind[(size_t) i]) continue;
            if (ids[(size_t) j] < ids[(size_t) i] || (ids[(size_t) j] == ids[(size_t) i] && j < i))
                ++pos[(size_t) i];
            if (ids[(size_t) j] == ids[(size_t) i]) {
                ++cnt[(size_t) i];
                if (j < i) first[(size_t) i] = 0;
            }
        }
    }
    std::map<int32_t, int> task_base0, first_pos0, group_idx1;
    int run_tasks = 0, run_entries = 0, run_groups = 0;
    for (const auto& kv : count0) {
        task_base0[kv.first] = run_tasks;
        r.n_vram += kv.second;
        const int tasks = (kv.second + kDevMoeTaskRows - 1) / kDevMoeTaskRows;
        run_tasks += tasks;
        r.n_vram_tasks += tasks;
        first_pos0[kv.first] = run_entries;
        run_entries += kv.second;
    }
    for (const auto& kv : count1) {
        group_idx1[kv.first] = run_groups++;
        r.n_cpu += kv.second;
        ++r.n_cpu_groups;
    }
    for (int i = 0; i < n; ++i) {
        const int32_t e = ids[(size_t) i];
        const int kd = r.kind[(size_t) i];
        const int p = pos[(size_t) i];
        r.order[(size_t) i] = p;
        if (kd == 0) {
            r.vram_rows[(size_t) p] = i / topk;
            const int fp = first_pos0[e];
            const int offset = p - fp;
            if (offset % kDevMoeTaskRows == 0) {
                const int g = task_base0[e] + offset / kDevMoeTaskRows;
                const int slot = res_layer[(size_t) e];
                r.vram_blobs[(size_t) g] = slot_ptrs[(size_t) slot];
                r.vram_start[(size_t) g] = fp + offset;
                r.vram_count[(size_t) g] = std::min(kDevMoeTaskRows, cnt[(size_t) i] - offset);
            }
        } else {
            r.cpu_rows[(size_t) p] = i / topk;
            r.cpu_selection[(size_t) p] = i;
            if (first[(size_t) i]) {
                const int g = group_idx1[e];
                r.cpu_group_expert[(size_t) g] = e;
                r.cpu_group_offset[(size_t) g] = p;
                r.cpu_group_count[(size_t) g] = cnt[(size_t) i];
            }
        }
    }
    return r;
}

void test_plan_parity_all_T(Fixture& f) {
    constexpr int kNExperts = 512;
    constexpr int kNSlots = 64;
    int32_t* res_d = nullptr;
    uint64_t* slots_d = nullptr;
    check(cudaMalloc((void**) &res_d, (size_t) kNExperts * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc((void**) &slots_d, (size_t) kNSlots * sizeof(uint64_t)) == cudaSuccess,
          "plan parity buffers");
    for (int T = 1; T <= kMaxT; ++T) {
        const int entries = T * kTopk;
        std::vector<int32_t> ids((size_t) entries);
        for (int i = 0; i < entries; ++i)
            ids[(size_t) i] = (i % 2 == 0) ? 3 : (int32_t) ((i * 13 + (i / 5) * 7) % 23);
        std::vector<float> x((size_t) T * kLatent);
        for (size_t i = 0; i < x.size(); ++i) x[i] = (float) ((int) (i % 29) - 14) * 0.03125f;
        for (int mode = 0; mode < 6; ++mode) {
            // Distinct IDs put task starts on both sides of positions 32 and 64 in either tier.
            if (mode == 3)
                for (int i = 0; i < entries; ++i) ids[i] = (i * 37 + 23) % kNExperts;
            check(cudaMemcpy(f.ids_dev, ids.data(), (size_t) entries * sizeof(int32_t), cudaMemcpyHostToDevice) ==
                      cudaSuccess &&
                      cudaMemcpy(f.x_dev, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                  "plan parity inputs");
            std::vector<int32_t> res((size_t) kNExperts, -1);
            std::vector<uint64_t> slots((size_t) kNSlots);
            for (int s = 0; s < kNSlots; ++s)
                slots[(size_t) s] = 0x700000000000ull + (uint64_t) s * 0x400000ull;
            if (mode % 3 == 0) {
                for (int e = 0; e < kNExperts; ++e) res[(size_t) e] = e % kNSlots;
            } else if (mode % 3 == 1) {
                for (int e = 0; e < kNExperts; e += 3) res[(size_t) e] = e % kNSlots;
                slots[2] = 0;
            }
            const int seq = 100 + T * 7 + mode;
            check(cudaMemcpy(res_d, res.data(), (size_t) kNExperts * sizeof(int32_t), cudaMemcpyHostToDevice) ==
                      cudaSuccess &&
                      cudaMemcpy(slots_d, slots.data(), (size_t) kNSlots * sizeof(uint64_t),
                                 cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemset(f.plan, 0x5A, sizeof(DeviceMoeLayerPlan)) == cudaSuccess,
                  "plan parity setup");
            std::memset(f.mb_h, 0, sizeof(MoeLayerMailbox));
            std::memset(f.mb_h->x, 0xA5, sizeof(f.mb_h->x));
            const int before = failures;
            mxfp4_device_plan(f.ids_dev, T, kTopk, kNExperts, seq, res_d, slots_d, kNSlots, f.plan, f.mb_d, f.x_dev,
                              kLatent, nullptr);
            const auto t0 = std::chrono::steady_clock::now();
            while (*(volatile uint32_t*) &f.mb_h->ready < (uint32_t) seq) {
                check(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5), "plan ready timeout");
                if (failures != before) break;
                std::this_thread::yield();
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            DeviceMoeLayerPlan p{};
            check(cudaMemcpy(&p, f.plan, sizeof p, cudaMemcpyDeviceToHost) == cudaSuccess, "plan parity readback");
            const PlanRef r = build_plan_ref(ids, kTopk, kNExperts, res, slots, kNSlots);
            check(p.n_entries == r.n_entries && p.n_vram == r.n_vram && p.n_vram_tasks == r.n_vram_tasks &&
                      p.n_cpu == r.n_cpu && p.n_cpu_groups == r.n_cpu_groups,
                  "plan parity scalars");
            check(std::memcmp(p.kind, r.kind.data(), sizeof p.kind) == 0, "plan parity kind");
            check(std::memcmp(p.order, r.order.data(), sizeof p.order) == 0, "plan parity order");
            check(std::memcmp(p.vram_rows, r.vram_rows.data(), sizeof p.vram_rows) == 0, "plan parity vram_rows");
            check(std::memcmp(p.vram_start, r.vram_start.data(), sizeof p.vram_start) == 0,
                  "plan parity vram_start");
            check(std::memcmp(p.vram_count, r.vram_count.data(), sizeof p.vram_count) == 0,
                  "plan parity vram_count");
            check(std::memcmp(p.vram_blobs, r.vram_blobs.data(), sizeof p.vram_blobs) == 0,
                  "plan parity vram_blobs");
            check(f.mb_h->ready == (uint32_t) seq && f.mb_h->ack == 0, "plan parity ready/ack");
            check(f.mb_h->n_entries == r.n_entries && f.mb_h->n_cpu == r.n_cpu &&
                      f.mb_h->n_cpu_groups == r.n_cpu_groups,
                  "plan parity mailbox scalars");
            check(std::memcmp(f.mb_h->ids, r.mb_ids.data(), sizeof f.mb_h->ids) == 0, "plan parity mb ids");
            check(std::memcmp(f.mb_h->kind, r.mb_kind.data(), sizeof f.mb_h->kind) == 0, "plan parity mb kind");
            check(std::memcmp(f.mb_h->cpu_rows, r.cpu_rows.data(), sizeof f.mb_h->cpu_rows) == 0,
                  "plan parity cpu_rows");
            check(std::memcmp(f.mb_h->cpu_selection, r.cpu_selection.data(), sizeof f.mb_h->cpu_selection) == 0,
                  "plan parity cpu_selection");
            check(std::memcmp(f.mb_h->cpu_group_expert, r.cpu_group_expert.data(),
                              sizeof f.mb_h->cpu_group_expert) == 0,
                  "plan parity cpu_group_expert");
            check(std::memcmp(f.mb_h->cpu_group_offset, r.cpu_group_offset.data(),
                              sizeof f.mb_h->cpu_group_offset) == 0,
                  "plan parity cpu_group_offset");
            check(std::memcmp(f.mb_h->cpu_group_count, r.cpu_group_count.data(), sizeof f.mb_h->cpu_group_count) ==
                      0,
                  "plan parity cpu_group_count");
            std::vector<uint8_t> exp_x(sizeof f.mb_h->x, 0xA5);
            if (r.n_cpu > 0) std::memcpy(exp_x.data(), x.data(), x.size() * sizeof(float));
            check(std::memcmp(f.mb_h->x, exp_x.data(), exp_x.size()) == 0, "plan parity x copy");
            if (failures != before) std::printf("  plan parity T=%d mode=%d\n", T, mode);
        }
    }
    cudaFree(res_d);
    cudaFree(slots_d);
}

void check_combine_reference(const char* what, int T, int topk, int latent,
                             const std::vector<int32_t>& order, const std::vector<int32_t>& kind,
                             const std::vector<float>& weights, const std::vector<float>& dev_partials,
                             const std::vector<float>& cpu_partials, const float* out_dev) {
    const size_t total = (size_t) T * (size_t) latent;
    std::vector<float> got(total, 0.f), ref(total, 0.f);
    check(cudaMemcpy(got.data(), out_dev, total * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
          "combine parity readback");
    for (int r = 0; r < T; ++r) {
        for (int c = 0; c < latent; ++c) {
            float acc = 0.f;
            for (int s = 0; s < topk; ++s) {
                const int e = r * topk + s;
                const int p = order[(size_t) e];
                const float v = kind[(size_t) e] != 0 ? cpu_partials[(size_t) p * latent + c]
                                                      : dev_partials[(size_t) p * latent + c];
                acc = std::fmaf(weights[(size_t) e], v, acc);
            }
            ref[(size_t) r * latent + c] = acc;
        }
    }
    check(std::memcmp(got.data(), ref.data(), total * sizeof(float)) == 0, what);
}

void test_combine_parity_all_T(Fixture& f, std::mt19937& rng) {
    int32_t* kind_d = nullptr;
    check(cudaMalloc((void**) &kind_d, (size_t) kMaxT * kTopk * sizeof(int32_t)) == cudaSuccess,
          "combine parity kind buffer");
    std::uniform_real_distribution<float> wd(-0.3f, 0.3f);
    std::uniform_real_distribution<float> pd(-1.5f, 1.5f);
    for (int T = 1; T <= kMaxT; ++T) {
        const int entries = T * kTopk;
        const int latent = kLatent;
        for (int mix = 0; mix < 3; ++mix) {
            const int before = failures;
            std::vector<int32_t> order((size_t) entries, 0), kind((size_t) entries, 0);
            std::vector<float> weights((size_t) entries);
            std::vector<int32_t> dev_idx, cpu_idx;
            for (int e = 0; e < entries; ++e) {
                const bool cpu = mix == 2 || (mix == 1 && (e % 3 == 0));
                kind[(size_t) e] = cpu ? 1 : 0;
                if (cpu)
                    cpu_idx.push_back(e);
                else
                    dev_idx.push_back(e);
                weights[(size_t) e] = wd(rng);
            }
            std::shuffle(dev_idx.begin(), dev_idx.end(), rng);
            std::shuffle(cpu_idx.begin(), cpu_idx.end(), rng);
            for (size_t i = 0; i < dev_idx.size(); ++i) order[(size_t) dev_idx[i]] = (int32_t) i;
            for (size_t i = 0; i < cpu_idx.size(); ++i) order[(size_t) cpu_idx[i]] = (int32_t) i;
            std::vector<float> dev_part((size_t) entries * latent), cpu_part((size_t) entries * latent);
            for (float& v : dev_part) v = pd(rng);
            for (float& v : cpu_part) v = pd(rng);
            check(cudaMemcpy(f.ids_dev, order.data(), (size_t) entries * sizeof(int32_t), cudaMemcpyHostToDevice) ==
                      cudaSuccess &&
                      cudaMemcpy(kind_d, kind.data(), (size_t) entries * sizeof(int32_t), cudaMemcpyHostToDevice) ==
                          cudaSuccess &&
                      cudaMemcpy(f.w_dev, weights.data(), (size_t) entries * sizeof(float), cudaMemcpyHostToDevice) ==
                          cudaSuccess &&
                      cudaMemcpy(f.partials, dev_part.data(), dev_part.size() * sizeof(float),
                                 cudaMemcpyHostToDevice) == cudaSuccess,
                  "combine parity inputs");
            std::memcpy(f.mb_h->partials, cpu_part.data(), cpu_part.size() * sizeof(float));
            std::atomic_thread_fence(std::memory_order_seq_cst);
            check(cudaMemset(f.out, 0xA5, (size_t) kMaxT * latent * sizeof(float)) == cudaSuccess,
                  "combine parity poison");
            mxfp4_expert_combine_dev(f.ids_dev, kind_d, f.w_dev, f.partials, f.mb_d->partials, T, kTopk, latent,
                                     f.out, nullptr);
            check(cudaDeviceSynchronize() == cudaSuccess, "combine parity sync");
            check_combine_reference("combine topk10 bitwise parity", T, kTopk, latent, order, kind, weights,
                                    dev_part, cpu_part, f.out);
            check(device_bytes_equal_value(f.out, (size_t) T * latent * sizeof(float),
                                          (size_t) (kMaxT - T) * latent * sizeof(float), 0xA5),
                  "combine parity tail untouched");
            if (failures != before) std::printf("  combine parity T=%d mix=%d\n", T, mix);
        }
    }
    // Fallback path (topk != 10) keeps the original float4 combine.
    {
        constexpr int kRows = 3, kTopk7 = 7, kLatentC = 768;
        const int entries = kRows * kTopk7;
        std::vector<int32_t> order((size_t) entries), kind((size_t) entries);
        std::vector<float> weights((size_t) entries);
        int nd = 0, nc = 0;
        for (int e = 0; e < entries; ++e) {
            const bool cpu = (e % 4) == 1;
            kind[(size_t) e] = cpu ? 1 : 0;
            order[(size_t) e] = cpu ? nc++ : nd++;
            weights[(size_t) e] = wd(rng);
        }
        std::vector<float> dev_part((size_t) entries * kLatentC), cpu_part((size_t) entries * kLatentC);
        for (float& v : dev_part) v = pd(rng);
        for (float& v : cpu_part) v = pd(rng);
        check(cudaMemcpy(f.ids_dev, order.data(), (size_t) entries * sizeof(int32_t), cudaMemcpyHostToDevice) ==
                  cudaSuccess &&
                  cudaMemcpy(kind_d, kind.data(), (size_t) entries * sizeof(int32_t), cudaMemcpyHostToDevice) ==
                      cudaSuccess &&
                  cudaMemcpy(f.w_dev, weights.data(), (size_t) entries * sizeof(float), cudaMemcpyHostToDevice) ==
                      cudaSuccess &&
                  cudaMemcpy(f.partials, dev_part.data(), dev_part.size() * sizeof(float), cudaMemcpyHostToDevice) ==
                      cudaSuccess,
              "combine fallback inputs");
        std::memcpy(f.mb_h->partials, cpu_part.data(), cpu_part.size() * sizeof(float));
        std::atomic_thread_fence(std::memory_order_seq_cst);
        mxfp4_expert_combine_dev(f.ids_dev, kind_d, f.w_dev, f.partials, f.mb_d->partials, kRows, kTopk7, kLatentC,
                                 f.out, nullptr);
        check(cudaDeviceSynchronize() == cudaSuccess, "combine fallback sync");
        check_combine_reference("combine fallback bitwise parity", kRows, kTopk7, kLatentC, order, kind, weights,
                                dev_part, cpu_part, f.out);
    }
    cudaFree(kind_d);
}

void test_wait_blocks_and_orders(Fixture& f) {
    int32_t* n_cpu_d = nullptr;
    int32_t* order_d = nullptr;
    int32_t* kind_d = nullptr;
    float* w_d = nullptr;
    cudaStream_t s = nullptr;
    check(cudaMalloc((void**) &n_cpu_d, sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc((void**) &order_d, (size_t) 2 * kTopk * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc((void**) &kind_d, (size_t) 2 * kTopk * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc((void**) &w_d, (size_t) 2 * kTopk * sizeof(float)) == cudaSuccess &&
              cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess,
          "wait test setup");
    // No CPU entries: wait must return with ack below seq.
    int32_t count = 0;
    check(cudaMemcpy(n_cpu_d, &count, sizeof count, cudaMemcpyHostToDevice) == cudaSuccess, "wait n_cpu=0 upload");
    f.mb_h->ack = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    mxfp4_device_wait(n_cpu_d, &f.mb_d->ack, 11, s);
    bool returned = false;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < deadline) {
        const cudaError_t q = cudaStreamQuery(s);
        if (q == cudaSuccess) {
            returned = true;
            break;
        }
        check(q == cudaErrorNotReady, "wait no-CPU query");
        if (q != cudaErrorNotReady) break;
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    check(returned, "wait no-CPU path returns with ack below seq");

    // CPU entries: wait blocks the stream until ack; combine then reads host-written partials.
    const int rows = 2, topk = kTopk, entries = rows * topk, latent = kLatent;
    std::vector<int32_t> order((size_t) entries), kind((size_t) entries, 1);
    std::vector<float> weights((size_t) entries), cpu_part((size_t) entries * latent);
    std::vector<float> no_dev_part((size_t) entries * latent, 0.f);
    for (int e = 0; e < entries; ++e) {
        order[(size_t) e] = (int32_t) ((e * 3 + 1) % entries);
        weights[(size_t) e] = 0.05f * (float) (e + 1);
    }
    for (size_t i = 0; i < cpu_part.size(); ++i) cpu_part[i] = std::sin((float) i * 0.017f) * 0.75f;
    check(cudaMemcpy(order_d, order.data(), order.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(kind_d, kind.data(), kind.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(w_d, weights.data(), weights.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
          "wait combine inputs");
    count = 1;
    check(cudaMemcpy(n_cpu_d, &count, sizeof count, cudaMemcpyHostToDevice) == cudaSuccess, "wait n_cpu=1 upload");
    f.mb_h->ack = 0;
    for (size_t i = 0; i < (size_t) entries * latent; ++i) f.mb_h->partials[i] = 12345.0f;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    mxfp4_device_wait(n_cpu_d, &f.mb_d->ack, 17, s);
    mxfp4_expert_combine_dev(order_d, kind_d, w_d, f.partials, f.mb_d->partials, rows, topk, latent, f.out, s);
    bool completed_early = false;
    auto poll_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(2);
    while (std::chrono::steady_clock::now() < poll_end) {
        const cudaError_t q = cudaStreamQuery(s);
        if (q == cudaSuccess) {
            completed_early = true;
            break;
        }
        check(q == cudaErrorNotReady, "wait blocking query");
        if (q != cudaErrorNotReady) break;
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    check(!completed_early, "wait blocks stream while ack below seq");
    std::memcpy(f.mb_h->partials, cpu_part.data(), cpu_part.size() * sizeof(float));
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *(volatile uint32_t*) &f.mb_h->ack = 17;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    check(cudaStreamSynchronize(s) == cudaSuccess, "wait ack release sync");
    check_combine_reference("wait+combine host partials parity", rows, topk, latent, order, kind, weights,
                            no_dev_part, cpu_part, f.out);
    cudaStreamDestroy(s);
    cudaFree(n_cpu_d);
    cudaFree(order_d);
    cudaFree(kind_d);
    cudaFree(w_d);
}

void test_combined_wait_combine(Fixture& f, std::mt19937& rng) {
    int32_t *n_cpu_d = nullptr, *order_d = nullptr, *kind_d = nullptr;
    float* w_d = nullptr;
    cudaStream_t s = nullptr;
    check(cudaMalloc((void**) &n_cpu_d, sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc((void**) &order_d, (size_t) kMaxT * kTopk * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc((void**) &kind_d, (size_t) kMaxT * kTopk * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc((void**) &w_d, (size_t) kMaxT * kTopk * sizeof(float)) == cudaSuccess &&
              cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess,
          "combined wait test setup");
    std::uniform_real_distribution<float> wd(-0.3f, 0.3f);
    std::uniform_real_distribution<float> pd(-1.5f, 1.5f);
    for (int topk : {kTopk, 7}) {
        const int rows = topk == kTopk ? 2 : 3;
        const int entries = rows * topk;
        const int latent = kLatent;
        for (int mode = 0; mode < 3; ++mode) {
            const bool zero_cpu = mode == 0;
            const bool use_graph = mode == 2;
            const uint32_t seq = 23u;
            std::vector<int32_t> order((size_t) entries), kind((size_t) entries);
            std::vector<float> weights((size_t) entries), dev_part((size_t) entries * latent),
                cpu_part((size_t) entries * latent);
            int nc = 0, nd = 0;
            for (int e = 0; e < entries; ++e) {
                const bool cpu = !zero_cpu && (e % 3 == 1);
                kind[(size_t) e] = cpu ? 1 : 0;
                order[(size_t) e] = cpu ? nc++ : nd++;
                weights[(size_t) e] = wd(rng);
            }
            for (float& v : dev_part) v = pd(rng);
            for (float& v : cpu_part) v = pd(rng);
            check(cudaMemcpy(order_d, order.data(), order.size() * sizeof(int32_t), cudaMemcpyHostToDevice) ==
                      cudaSuccess &&
                      cudaMemcpy(kind_d, kind.data(), kind.size() * sizeof(int32_t), cudaMemcpyHostToDevice) ==
                          cudaSuccess &&
                      cudaMemcpy(w_d, weights.data(), weights.size() * sizeof(float), cudaMemcpyHostToDevice) ==
                          cudaSuccess &&
                      cudaMemcpy(f.partials, dev_part.data(), dev_part.size() * sizeof(float),
                                 cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(n_cpu_d, &nc, sizeof nc, cudaMemcpyHostToDevice) == cudaSuccess,
                  "combined wait inputs");
            for (size_t i = 0; i < cpu_part.size(); ++i) f.mb_h->partials[i] = 12345.0f;
            f.mb_h->ack = 0;
            const uint32_t rel0 = 0;
            check(cudaMemcpy(&f.plan->wait_release, &rel0, sizeof rel0, cudaMemcpyHostToDevice) == cudaSuccess,
                  "combined wait release reset");
            std::atomic_thread_fence(std::memory_order_seq_cst);
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t ex = nullptr;
            if (use_graph) {
                check(cudaStreamSynchronize(s) == cudaSuccess, "combined graph pre sync");
                check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
                      "combined graph begin capture");
                mxfp4_expert_combine_dev_wait(order_d, kind_d, w_d, f.partials, f.mb_d->partials, rows, topk, latent,
                                              f.out, n_cpu_d, &f.mb_d->ack, seq, &f.plan->wait_release, s);
                check(cudaStreamEndCapture(s, &graph) == cudaSuccess && graph != nullptr,
                      "combined graph end capture");
                check(cudaGraphInstantiate(&ex, graph, 0) == cudaSuccess && ex != nullptr,
                      "combined graph instantiate");
                if (graph != nullptr) cudaGraphDestroy(graph);
                check(cudaGraphLaunch(ex, s) == cudaSuccess, "combined graph launch");
            } else {
                mxfp4_expert_combine_dev_wait(order_d, kind_d, w_d, f.partials, f.mb_d->partials, rows, topk, latent,
                                              f.out, n_cpu_d, &f.mb_d->ack, seq, &f.plan->wait_release, s);
            }
            if (zero_cpu) {
                bool returned = false;
                auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
                while (std::chrono::steady_clock::now() < deadline) {
                    const cudaError_t q = cudaStreamQuery(s);
                    if (q == cudaSuccess) {
                        returned = true;
                        break;
                    }
                    check(q == cudaErrorNotReady, "combined zero-CPU query");
                    if (q != cudaErrorNotReady) break;
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
                check(returned, "combined zero-CPU path returns with ack below seq");
                check(cudaStreamSynchronize(s) == cudaSuccess, "combined zero-CPU sync");
            } else {
                bool completed_early = false;
                auto poll_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(2);
                while (std::chrono::steady_clock::now() < poll_end) {
                    const cudaError_t q = cudaStreamQuery(s);
                    if (q == cudaSuccess) {
                        completed_early = true;
                        break;
                    }
                    check(q == cudaErrorNotReady, "combined wait query");
                    if (q != cudaErrorNotReady) break;
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
                check(!completed_early, "combined wait blocks until ack");
                std::memcpy(f.mb_h->partials, cpu_part.data(), cpu_part.size() * sizeof(float));
                std::atomic_thread_fence(std::memory_order_seq_cst);
                *(volatile uint32_t*) &f.mb_h->ack = seq;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                check(cudaStreamSynchronize(s) == cudaSuccess, "combined wait ack release sync");
            }
            const char* what = topk == kTopk ? "combined topk10 wait parity" : "combined fallback wait parity";
            if (zero_cpu)
                check_combine_reference("combined zero-CPU fast parity", rows, topk, latent, order, kind, weights,
                                        dev_part, cpu_part, f.out);
            else
                check_combine_reference(what, rows, topk, latent, order, kind, weights, dev_part, cpu_part, f.out);
            if (ex != nullptr) cudaGraphExecDestroy(ex);
        }
    }
    cudaStreamDestroy(s);
    cudaFree(n_cpu_d);
    cudaFree(order_d);
    cudaFree(kind_d);
    cudaFree(w_d);
}

void test_mailbox_and_graphs(Fixture& f, std::mt19937& rng) {
    std::vector<uint8_t> blobs((size_t) kExperts * kBlob);
    for (uint8_t& v : blobs) v = (uint8_t) (rng() & 0xff);
    for (int e = 0; e < kExperts; ++e) {
        const size_t w1s = (size_t) e * kBlob + 4096 * 384;
        const size_t w2s = w1s + 4096 * 24 + 768 * 2048;
        for (size_t i = 0; i < 4096 * 24; ++i) blobs[w1s + i] = (uint8_t) (125 + (rng() % 6));
        for (size_t i = 0; i < 768 * 128; ++i) blobs[w2s + i] = (uint8_t) (125 + (rng() % 6));
    }
    check(cudaMemcpy(f.blob_dev, blobs.data(), blobs.size(), cudaMemcpyHostToDevice) == cudaSuccess, "blob upload");
    // Residency: experts 1, 3, 5, 7 resident in slots 0..3.
    std::vector<int32_t> table((size_t) kExperts, -1);
    for (int s = 0; s < kSlots; ++s) table[(size_t) (2 * s + 1)] = s;
    const int phys[kSlots] = {2, 0, 3, 1};
    for (int s = 0; s < kSlots; ++s)
        check(cudaMemcpy(f.cache_base + (size_t) phys[s] * kBlob, f.blob_dev + (size_t) (2 * s + 1) * kBlob, kBlob,
                         cudaMemcpyDeviceToDevice) == cudaSuccess,
              "slot copy");
    std::vector<uint64_t> slot_ptrs((size_t) kSlots);
    for (int s = 0; s < kSlots; ++s) slot_ptrs[(size_t) s] = (uint64_t) (f.cache_base + (size_t) phys[s] * kBlob);
    check(cudaMemcpy(f.slot_ptrs, slot_ptrs.data(), slot_ptrs.size() * sizeof(uint64_t),
                     cudaMemcpyHostToDevice) == cudaSuccess,
          "slot pointer upload");

    const bool cpu_pool = cpu_expert_usable();
    if (!cpu_pool)
        std::printf("skip: CPU expert pool needs AVX-512; mixed CPU mailbox parity cases skipped\n");
    if (cpu_pool) {
        // T=1 mixed resident/miss.
        {
            std::vector<int32_t> ids = {1, 3, 0, 5, 7, 2, 4, 1, 6, 0};
            run_case(f, blobs, table, ids, 1, rng);
        }
        // T=4 with repeated experts across rows and in-row misses.
        {
            std::vector<int32_t> ids(40);
            for (int r = 0; r < 4; ++r)
                for (int s = 0; s < kTopk; ++s) ids[(size_t) (r * kTopk + s)] = (int32_t) ((r * 3 + s * 5) % kExperts);
            run_case(f, blobs, table, ids, 4, rng);
        }
        // T=8, all entries CPU (empty residency table).
        {
            std::vector<int32_t> empty((size_t) kExperts, -1);
            std::vector<int32_t> ids(80);
            for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i % kExperts);
            run_case(f, blobs, empty, ids, 8, rng);
        }
        // Captured device-tail sequence: plan, grouped residents, mapped mailbox/wait and combine in one graph.
        {
            std::vector<int32_t> ids = {1, 0, 3, 2, 5, 4, 7, 6, 1, 3};
            run_case(f, blobs, table, ids, 1, rng, true);
        }
    }
    // T=8, all entries resident (zero CPU groups; the wait kernel must not spin).
    {
        std::vector<int32_t> resident((size_t) kExperts, -1);
        for (int s = 0; s < kSlots; ++s) resident[(size_t) (2 * s + 1)] = s;
        const int32_t pool[kSlots] = {1, 3, 5, 7};
        std::vector<int32_t> ids(80);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = pool[i % kSlots];
        run_case(f, blobs, resident, ids, 8, rng);
    }
    // Fast single-term BF16 prefill expert kernel: close to the exact three-term path and deterministic.
    {
        constexpr int kTestRows = 4;
        const int n = kTestRows;
        const size_t scratch_n = (size_t) 2 * kLatent * kHidden + (size_t) n * kHidden + 4;
        uint16_t* scratch = nullptr;
        float *hidden = nullptr, *out_precise = nullptr, *out_fast = nullptr, *x = nullptr;
        int32_t* rows = nullptr;
        check(cudaMalloc((void**) &scratch, scratch_n * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc((void**) &hidden, (size_t) n * kHidden * sizeof(float)) == cudaSuccess &&
                  cudaMalloc((void**) &out_precise, (size_t) n * kLatent * sizeof(float)) == cudaSuccess &&
                  cudaMalloc((void**) &out_fast, (size_t) n * kLatent * sizeof(float)) == cudaSuccess &&
                  cudaMalloc((void**) &x, (size_t) n * kLatent * sizeof(float)) == cudaSuccess &&
                  cudaMalloc((void**) &rows, (size_t) n * sizeof(int32_t)) == cudaSuccess,
              "fast prefill buffers");
        std::vector<float> xh((size_t) n * kLatent);
        std::uniform_real_distribution<float> ud(-1.f, 1.f);
        for (float& v : xh) v = ud(rng);
        const int32_t rh[kTestRows] = {0, 1, 2, 3};
        check(cudaMemcpy(x, xh.data(), xh.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(rows, rh, sizeof rh, cudaMemcpyHostToDevice) == cudaSuccess,
              "fast prefill inputs");
        cublasHandle_t h = nullptr;
        check(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS, "fast prefill cublas");
        check(mxfp4_prefill_precise(h, f.blob_dev, x, rows, n, scratch, hidden, n, out_precise, nullptr),
              "precise prefill call");
        check(mxfp4_prefill_fast(h, f.blob_dev, x, rows, n, scratch, hidden, n, out_fast, nullptr),
              "fast prefill call");
        cublasDestroy(h);
        std::vector<float> a((size_t) n * kLatent), b((size_t) n * kLatent);
        check(cudaMemcpy(a.data(), out_precise, a.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                  cudaMemcpy(b.data(), out_fast, b.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
              "fast prefill readback");
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = (double) b[i] - (double) a[i];
            num += d * d;
            den += (double) a[i] * (double) a[i];
        }
        const double rel = std::sqrt(num / std::max(1e-20, den));
        check(std::isfinite(rel) && rel < 0.02, "fast prefill close to exact split path");
        if (rel >= 0.02) std::printf("  fast prefill rel L2=%g\n", rel);
        cudaFree(scratch); cudaFree(hidden); cudaFree(out_precise); cudaFree(out_fast); cudaFree(x); cudaFree(rows);
    }
    // Grouped MXFP4 tensor-core prefill: two tiles of one expert plus one tile of another. Compare
    // both precision modes with the per-expert prefill reference over the same routed rows.
    {
        constexpr int kTokens = 8;
        constexpr int kTasks = 3;
        const int task_rows_h[kTasks] = {96, 54, 40};
        const int task_start_h[kTasks] = {0, 96, 150};
        const int entries = 190;
        std::vector<int32_t> token_rows_h((size_t) entries);
        std::mt19937 trng(97531);
        for (int i = 0; i < entries; ++i) token_rows_h[(size_t) i] = (int32_t) (trng() % kTokens);
        std::vector<float> xh((size_t) kTokens * kLatent);
        std::uniform_real_distribution<float> ud(-1.f, 1.f);
        for (float& v : xh) v = ud(trng);
        uint64_t* task_blob = nullptr;
        int32_t *task_start = nullptr, *task_rows = nullptr, *token_rows = nullptr;
        uint64_t task_blob_h[kTasks];
        for (int i = 0; i < kTasks; ++i)
            task_blob_h[i] = (uint64_t) (f.blob_dev + (size_t) (i == 2 ? 1 : 0) * kBlob);
        check(cudaMalloc((void**) &task_blob, kTasks * sizeof(uint64_t)) == cudaSuccess &&
                  cudaMalloc((void**) &task_start, kTasks * sizeof(int32_t)) == cudaSuccess &&
                  cudaMalloc((void**) &task_rows, kTasks * sizeof(int32_t)) == cudaSuccess &&
                  cudaMalloc((void**) &token_rows, (size_t) entries * sizeof(int32_t)) == cudaSuccess,
              "grouped task buffers");
        check(cudaMemcpy(task_blob, task_blob_h, sizeof task_blob_h, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(task_start, task_start_h, sizeof task_start_h, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(task_rows, task_rows_h, sizeof task_rows_h, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(token_rows, token_rows_h.data(), (size_t) entries * sizeof(int32_t),
                             cudaMemcpyHostToDevice) == cudaSuccess,
              "grouped task uploads");
        float* xg = nullptr;
        uint16_t* h_act = nullptr;
        float* out_fast_g = nullptr;
        float* out_exact_g = nullptr;
        float* ref_fast = nullptr;
        float* ref_exact = nullptr;
        constexpr int kMaxTask = 96;
        check(cudaMalloc((void**) &xg, (size_t) kTokens * kLatent * sizeof(float)) == cudaSuccess &&
                  cudaMalloc((void**) &h_act, (size_t) entries * kHidden * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc((void**) &out_fast_g, (size_t) entries * kLatent * sizeof(float)) == cudaSuccess &&
                  cudaMalloc((void**) &out_exact_g, (size_t) entries * kLatent * sizeof(float)) == cudaSuccess &&
                  cudaMalloc((void**) &ref_fast, (size_t) entries * kLatent * sizeof(float)) == cudaSuccess &&
                  cudaMalloc((void**) &ref_exact, (size_t) entries * kLatent * sizeof(float)) == cudaSuccess,
              "grouped output buffers");
        const size_t scratch_n = (size_t) 2 * kLatent * kHidden + (size_t) kMaxTask * kHidden +
                                 (size_t) 3 * kMaxTask * kLatent + 4;
        uint16_t* scratch2 = nullptr;
        float *hidden2 = nullptr, *tmp_out = nullptr;
        check(cudaMalloc((void**) &scratch2, scratch_n * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc((void**) &hidden2, (size_t) kMaxTask * kHidden * sizeof(float)) == cudaSuccess &&
                  cudaMalloc((void**) &tmp_out, (size_t) kMaxTask * kLatent * sizeof(float)) == cudaSuccess,
              "grouped reference buffers");
        check(cudaMemcpy(xg, xh.data(), xh.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
              "grouped x upload");
        cublasHandle_t h = nullptr;
        check(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS, "grouped cublas");
        for (int mode = 0; mode < 2; ++mode) {
            const int terms = mode == 0 ? 1 : 3;
            float* dst = mode == 0 ? out_fast_g : out_exact_g;
            float* ref = mode == 0 ? ref_fast : ref_exact;
            check(mxfp4_prefill_grouped_w1(task_blob, task_start, task_rows, kTasks, token_rows, xg, h_act, terms,
                                           nullptr),
                  "grouped w1 call");
            check(mxfp4_prefill_grouped_w2(task_blob, task_start, task_rows, kTasks, h_act, dst, nullptr),
                  "grouped w2 call");
            for (int t = 0; t < kTasks; ++t) {
                const int n = task_rows_h[t];
                const int st = task_start_h[t];
                const bool ok = mode == 0
                                    ? mxfp4_prefill_fast(h, f.blob_dev + (size_t) (t == 2 ? 1 : 0) * kBlob, xg,
                                                         token_rows + st, n, scratch2, hidden2, kMaxTask, tmp_out,
                                                         nullptr)
                                    : mxfp4_prefill_precise(h, f.blob_dev + (size_t) (t == 2 ? 1 : 0) * kBlob, xg,
                                                            token_rows + st, n, scratch2, hidden2, kMaxTask, tmp_out,
                                                            nullptr);
                check(ok, "grouped reference call");
                check(cudaMemcpy(ref + (size_t) st * kLatent, tmp_out, (size_t) n * kLatent * sizeof(float),
                                 cudaMemcpyDeviceToDevice) == cudaSuccess,
                      "grouped reference copy");
            }
        }
        cublasDestroy(h);
        auto rel_l2 = [&](float* got, float* ref) {
            std::vector<float> a((size_t) entries * kLatent), b((size_t) entries * kLatent);
            check(cudaMemcpy(a.data(), got, a.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(b.data(), ref, b.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "grouped readback");
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                const double d = (double) a[i] - (double) b[i];
                num += d * d;
                den += (double) b[i] * (double) b[i];
            }
            return std::sqrt(num / std::max(1e-20, den));
        };
        const double fast_rel = rel_l2(out_fast_g, ref_fast);
        const double exact_rel = rel_l2(out_exact_g, ref_exact);
        check(std::isfinite(fast_rel) && fast_rel < 0.01, "grouped fast close to fast reference");
        check(std::isfinite(exact_rel) && exact_rel < 0.01, "grouped exact close to precise reference");
        const double one_term_rel = rel_l2(out_fast_g, out_exact_g);
        std::printf("  grouped one-term rel=%g\n", one_term_rel);
        check(mxfp4_prefill_grouped_w1(task_blob, task_start, task_rows, kTasks, token_rows, xg, h_act, 2,
                                       nullptr) &&
                  mxfp4_prefill_grouped_w2(task_blob, task_start, task_rows, kTasks, h_act, out_fast_g, nullptr),
              "grouped two-term calls");
        const double mid_rel = rel_l2(out_fast_g, out_exact_g);
        check(std::isfinite(mid_rel) && mid_rel < 0.002, "grouped two-term stays close to the precise path");
        std::printf("  grouped two-term rel=%g\n", mid_rel);
        uint16_t* split2 = nullptr;
        check(cudaMalloc((void**) &split2, (size_t) kTokens * 2 * kLatent * sizeof(uint16_t)) == cudaSuccess,
              "grouped split2 allocation");
        mxfp4_prefill_split2(xg, split2, kTokens, nullptr);
        check(mxfp4_prefill_grouped_w1(task_blob, task_start, task_rows, kTasks, token_rows, xg, h_act, 2,
                                       nullptr, split2) &&
                  mxfp4_prefill_grouped_w2(task_blob, task_start, task_rows, kTasks, h_act, out_fast_g, nullptr),
              "grouped split2 calls");
        const double split_rel = rel_l2(out_fast_g, out_exact_g);
        check(std::isfinite(split_rel) && split_rel < 0.002, "grouped split2 matches the float split path");
        cudaFree(split2);
        if (fast_rel >= 0.01 || exact_rel >= 0.01)
            std::printf("  grouped rel fast=%g exact=%g\n", fast_rel, exact_rel);
        cudaFree(task_blob); cudaFree(task_start); cudaFree(task_rows); cudaFree(token_rows);
        cudaFree(xg); cudaFree(h_act); cudaFree(out_fast_g); cudaFree(out_exact_g); cudaFree(ref_fast);
        cudaFree(ref_exact); cudaFree(scratch2); cudaFree(hidden2); cudaFree(tmp_out);
    }
    // CUDA-graph-safe position kernels: exact output parity with their host-position counterparts.
    {
        constexpr int kIdxRows = 64, kKvCells = 8, kKvRes = 3;
        uint8_t *ik_old = nullptr, *ik_new = nullptr, *kv_d_old = nullptr, *kv_h_old = nullptr;
        uint8_t *kv_d_new = nullptr, *kv_h_new = nullptr;
        float *raw = nullptr, *k = nullptr, *v = nullptr, *sc_old = nullptr, *sc_new = nullptr;
        uint16_t *nw = nullptr, *nb = nullptr;
        int32_t *cell_dev = nullptr, *idx_old = nullptr, *idx_new = nullptr;
        uint8_t* q = nullptr; float* w = nullptr;
        check(cudaMalloc((void**) &ik_old, (size_t) kIdxRows * 132) == cudaSuccess &&
                  cudaMalloc((void**) &ik_new, (size_t) kIdxRows * 132) == cudaSuccess &&
                  cudaMalloc((void**) &kv_d_old, (size_t) kKvRes * 528) == cudaSuccess &&
                  cudaMalloc((void**) &kv_h_old, (size_t) (kKvCells - kKvRes) * 528) == cudaSuccess &&
                  cudaMalloc((void**) &kv_d_new, (size_t) kKvRes * 528) == cudaSuccess &&
                  cudaMalloc((void**) &kv_h_new, (size_t) (kKvCells - kKvRes) * 528) == cudaSuccess &&
                  cudaMalloc((void**) &raw, 128 * 4) == cudaSuccess &&
                  cudaMalloc((void**) &k, 256 * 4) == cudaSuccess &&
                  cudaMalloc((void**) &v, 256 * 4) == cudaSuccess &&
                  cudaMalloc((void**) &nw, 128 * 2) == cudaSuccess &&
                  cudaMalloc((void**) &nb, 128 * 2) == cudaSuccess &&
                  cudaMalloc((void**) &cell_dev, 4) == cudaSuccess &&
                  cudaMalloc((void**) &sc_old, 2500 * 4) == cudaSuccess &&
                  cudaMalloc((void**) &sc_new, 2500 * 4) == cudaSuccess &&
                  cudaMalloc((void**) &q, 4 * 512) == cudaSuccess &&
                  cudaMalloc((void**) &w, 4 * 4 * 4) == cudaSuccess &&
                  cudaMalloc((void**) &idx_old, 2048 * 4) == cudaSuccess &&
                  cudaMalloc((void**) &idx_new, 2048 * 4) == cudaSuccess,
              "dyn kernel buffers");
        std::vector<uint8_t> ikr((size_t) kIdxRows * 132);
        for (uint8_t& x : ikr) x = (uint8_t) (rng() & 0xff);
        std::vector<float> rawf(128), kf(256), vf(256);
        std::uniform_real_distribution<float> uf(-0.5f, 0.5f);
        for (float& x : rawf) x = uf(rng);
        for (float& x : kf) x = uf(rng);
        for (float& x : vf) x = uf(rng);
        std::vector<uint16_t> nwv(128), nbv(128);
        for (size_t i = 0; i < 128; ++i) {
            nwv[i] = (uint16_t) (0x3f00 | (rng() & 0x7f));
            nbv[i] = (uint16_t) (rng() & 0x3f);
        }
        check(cudaMemcpy(ik_old, ikr.data(), ikr.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(ik_new, ikr.data(), ikr.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(raw, rawf.data(), rawf.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(k, kf.data(), kf.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(v, vf.data(), vf.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(nw, nwv.data(), nwv.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(nb, nbv.data(), nbv.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess,
              "dyn kernel inputs");
        // KV store below and above kv-resident, indexer row store, score single/rows.
        for (int pos : {1, 5}) {
            check(cudaMemset(kv_d_old, 0, (size_t) kKvRes * 528) == cudaSuccess &&
                      cudaMemset(kv_h_old, 0, (size_t) (kKvCells - kKvRes) * 528) == cudaSuccess &&
                      cudaMemset(kv_d_new, 0, (size_t) kKvRes * 528) == cudaSuccess &&
                      cudaMemset(kv_h_new, 0, (size_t) (kKvCells - kKvRes) * 528) == cudaSuccess,
                  "kv clear");
            if (pos < kKvRes)
                store_sparse_kv_fp8(kv_d_old + (size_t) pos * 528, 0, k, v, nullptr);
            else
                store_sparse_kv_fp8(kv_h_old + (size_t) (pos - kKvRes) * 528, 0, k, v, nullptr);
            check(cudaMemcpy(cell_dev, &pos, 4, cudaMemcpyHostToDevice) == cudaSuccess, "cell upload");
            store_sparse_kv_fp8_dyn(kv_d_new, kv_h_new, kKvRes, cell_dev, 0, k, v, nullptr);
            std::vector<uint8_t> a((size_t) kKvRes * 528), b((size_t) (kKvCells - kKvRes) * 528);
            std::vector<uint8_t> a2(a.size()), b2(b.size());
            check(cudaMemcpy(a.data(), kv_d_old, a.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(a2.data(), kv_d_new, a2.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(b.data(), kv_h_old, b.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(b2.data(), kv_h_new, b2.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      a == a2 && b == b2,
                  "dyn KV store bitwise parity");
        }
        for (int pos : {1, 23}) {
            check(cudaMemcpy(cell_dev, &pos, 4, cudaMemcpyHostToDevice) == cudaSuccess, "cell upload");
            store_indexer_k_norm_fp8(raw, nw, nb, 1e-6f, 0.01f, ik_old + (size_t) pos * 132, nullptr);
            store_indexer_k_norm_fp8_dyn(ik_new, cell_dev, 0, raw, nw, nb, 1e-6f, 0.01f, nullptr);
            std::vector<uint8_t> a((size_t) kIdxRows * 132), b(a.size());
            check(cudaMemcpy(a.data(), ik_old, a.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(b.data(), ik_new, b.size(), cudaMemcpyDeviceToHost) == cudaSuccess && a == b,
                  "dyn indexer store bitwise parity");
        }
        std::vector<uint8_t> qv(4 * 512);
        for (uint8_t& x : qv) x = (uint8_t) (rng() & 0xff);
        std::vector<float> wv(16);
        for (float& x : wv) x = uf(rng);
        check(cudaMemcpy(q, qv.data(), qv.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(w, wv.data(), wv.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess,
              "score inputs");
        const int pos = 16;
        check(cudaMemcpy(cell_dev, &pos, 4, cudaMemcpyHostToDevice) == cudaSuccess, "pos upload");
        indexer_scores_fp8(q, w, ik_old, pos + 1, 4, 128, sc_old, nullptr);
        indexer_scores_fp8_dyn(q, w, ik_old, cell_dev, 1, 4, 128, sc_new, nullptr);
        std::vector<float> s1(2500), s2(2500);
        check(cudaMemcpy(s1.data(), sc_old, 17 * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                  cudaMemcpy(s2.data(), sc_new, 17 * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                  std::memcmp(s1.data(), s2.data(), 17 * 4) == 0,
              "dyn single score bitwise parity");
        indexer_scores_fp8_rows(q, w, 512, 4, ik_old, pos + 1, 1, 4, 4, 128, sc_old, pos + 4, nullptr);
        indexer_scores_fp8_rows_tc_dyn(q, w, 512, 4, ik_old, cell_dev, 1, 4, 4, sc_new, nullptr);
        check(cudaMemcpy(s1.data(), sc_old, 80 * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                  cudaMemcpy(s2.data(), sc_new, 80 * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
              "row score readback");
        bool row_score_ok = true;
        for (int r = 0; r < 4; ++r)
            for (int i = 0; i < pos + 1 + r; ++i)
                row_score_ok = row_score_ok && std::memcmp(&s1[(size_t) (r * (pos + 4) + i)],
                                                           &s2[(size_t) (r * (pos + 4) + i)], 4) == 0;
        check(row_score_ok, "dyn row score bitwise parity");
        // Top-k small branch and radix branch, including the multi-CTA workspace path.
        void* topk_ws = nullptr;
        check(cudaMalloc(&topk_ws, indexer_topk_workspace_bytes()) == cudaSuccess, "topk workspace");
        for (int n : {17, 2500}) {
            std::vector<float> scores((size_t) n);
            for (float& x : scores) x = uf(rng);
            check(cudaMemcpy(sc_old, scores.data(), scores.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(sc_new, scores.data(), scores.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess,
                  "topk scores");
            int p = n - 1;
            check(cudaMemcpy(cell_dev, &p, 4, cudaMemcpyHostToDevice) == cudaSuccess, "pos upload");
            indexer_topk(sc_old, 1, n, n, 0, 2048, idx_old, nullptr);
            if (n > 2048)
                indexer_topk_dyn_ws(sc_new, 1, cell_dev, 1, 1, 0, 2048, idx_new, topk_ws, nullptr);
            else
                indexer_topk_dyn(sc_new, 1, cell_dev, 1, 1, 0, 2048, idx_new, nullptr);
            std::vector<int32_t> a(2048, -7), b(2048, -7);
            check(cudaMemcpy(a.data(), idx_old, 2048 * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(b.data(), idx_new, 2048 * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
                  "topk readback");
            bool topk_ok = true;
            for (int i = 0; i < std::min(2048, n); ++i) topk_ok = topk_ok && a[(size_t) i] == b[(size_t) i];
            check(topk_ok, "dyn topk parity");
        }
        {
            constexpr int n = 65537;
            float* scores = nullptr;
            check(cudaMalloc(&scores, (size_t) n * sizeof(float)) == cudaSuccess &&
                      cudaMemset(scores, 0, (size_t) n * sizeof(float)) == cudaSuccess,
                  "tie topk scores");
            int p = n - 1;
            check(cudaMemcpy(cell_dev, &p, 4, cudaMemcpyHostToDevice) == cudaSuccess, "tie pos");
            indexer_topk(scores, 1, 0, n, 0, 2048, idx_old, nullptr);
            indexer_topk_dyn_ws(scores, 1, cell_dev, 1, 1, 0, 2048, idx_new, topk_ws, nullptr);
            std::vector<int32_t> a(2048, -7), b(2048, -7);
            check(cudaMemcpy(a.data(), idx_old, 2048 * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(b.data(), idx_new, 2048 * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
                  "tie topk readback");
            bool ok = true;
            for (int i = 0; i < 2048; ++i) ok = ok && a[(size_t) i] == b[(size_t) i];
            check(ok, "tie topk workspace parity");
            cudaFree(scores);
        }
        {
            constexpr int n = 100000;
            float* scores = nullptr;
            check(cudaMalloc(&scores, (size_t) n * sizeof(float)) == cudaSuccess, "compact topk scores");
            std::vector<float> host((size_t) n);
            for (int i = 0; i < n; ++i) host[(size_t) i] = std::sin((float) i * 0.137f) * 2.0f + (float) (i % 97) * 0.001f;
            check(cudaMemcpy(scores, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                  "compact topk upload");
            int p = n - 1;
            check(cudaMemcpy(cell_dev, &p, 4, cudaMemcpyHostToDevice) == cudaSuccess, "compact topk pos");
            indexer_topk(scores, 1, n, n, 0, 2048, idx_old, nullptr);
            indexer_topk_dyn_ws(scores, 1, cell_dev, 1, 1, 0, 2048, idx_new, topk_ws, nullptr);
            std::vector<int32_t> a(2048, -7), b(2048, -7);
            check(cudaMemcpy(a.data(), idx_old, 2048 * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(b.data(), idx_new, 2048 * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
                  "compact topk readback");
            bool ok = true;
            for (int i = 0; i < 2048; ++i) ok = ok && a[(size_t) i] == b[(size_t) i];
            check(ok, "compact topk workspace parity");
            cudaFree(scores);
        }
        {
            constexpr int kCells = 48, kWindow = 32;
            int cell = 55;
            check(cudaMemcpy(cell_dev, &cell, 4, cudaMemcpyHostToDevice) == cudaSuccess, "ring cell");
            mtp_indexer_scores_fp8_ring_dyn(q, w, ik_old, cell_dev, 0, kWindow, kCells, sc_new, nullptr, nullptr);
            const int start = cell + 1 - kWindow;
            const int slot_start = start % kCells;
            std::vector<float> got(kCells), ref(kCells);
            check(cudaMemcpy(got.data(), sc_new, kCells * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "ring scores readback");
            for (int s = 0; s < kCells; ++s) {
                const int rel = (s - slot_start + kCells) % kCells;
                if (rel < kWindow)
                    indexer_scores_fp8(q, w, ik_old + (size_t) s * 132, 1, 4, 128, sc_old + s, nullptr);
            }
            check(cudaMemcpy(ref.data(), sc_old, kCells * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "ring reference readback");
            bool ok = true;
            const int n_pos = std::min(cell + 1, kWindow);
            for (int rel = 0; rel < n_pos; ++rel) {
                const int s = (slot_start + rel) % kCells;
                ok = ok && std::memcmp(&got[rel], &ref[s], sizeof(float)) == 0;
            }
            check(ok, "ring score mask and parity");
            check(cudaMemset(ik_new, 0, (size_t) kIdxRows * 132) == cudaSuccess &&
                      cudaMemset(kv_d_new, 0, (size_t) kKvRes * 528) == cudaSuccess,
                  "ring store clear");
            store_indexer_k_norm_fp8_cell_mod(ik_new, cell_dev, 0, kCells, raw, nw, nb, 1e-6f, 0.01f, nullptr);
            store_indexer_k_norm_fp8(raw, nw, nb, 1e-6f, 0.01f, ik_old, nullptr);
            std::vector<uint8_t> a((size_t) kIdxRows * 132), b((size_t) kIdxRows * 132);
            check(cudaMemcpy(a.data(), ik_old, a.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(b.data(), ik_new, b.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "ring indexer store readback");
            bool store_ok = true;
            const int slot = cell % kCells;
            for (int d = 0; d < 132; ++d)
                store_ok = store_ok && a[(size_t) d] == b[(size_t) slot * 132 + d];
            check(store_ok, "ring indexer store parity");
            int cell2 = 2;
            check(cudaMemcpy(cell_dev, &cell2, 4, cudaMemcpyHostToDevice) == cudaSuccess, "ring kv cell");
            uint16_t* kd = reinterpret_cast<uint16_t*>(kv_d_new);
            uint16_t* kref = reinterpret_cast<uint16_t*>(kv_h_old);
            store_sparse_kv_cell_mod(kd, kd + (size_t) kKvRes * 256, cell_dev, 0, kKvRes, k, v, 256, nullptr);
            store_sparse_kv(kref, kref + 256, 0, k, v, 256, nullptr);
            std::vector<uint16_t> dk((size_t) kKvRes * 256), rk((size_t) kKvRes * 256);
            check(cudaMemcpy(dk.data(), kd, dk.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(rk.data(), kref, rk.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess,
                  "ring kv readback");
            bool kv_ok = true;
            for (int d = 0; d < 256; ++d)
                kv_ok = kv_ok && dk[(size_t) cell2 * 256 + d] == rk[(size_t) d];
            check(kv_ok, "ring kv store parity");
        }
        cudaFree(topk_ws);
        cudaFree(ik_old); cudaFree(ik_new); cudaFree(kv_d_old); cudaFree(kv_h_old); cudaFree(kv_d_new);
        cudaFree(kv_h_new); cudaFree(raw); cudaFree(k); cudaFree(v); cudaFree(sc_old); cudaFree(sc_new);
        cudaFree(nw); cudaFree(nb); cudaFree(cell_dev); cudaFree(idx_old); cudaFree(idx_new); cudaFree(q); cudaFree(w);
    }
}

}  // namespace

int main(int argc, char** argv) {
    // A sanitizer can serialize the device wait with the host code that acknowledges its mailbox.
    const bool native_only = argc == 2 && std::strcmp(argv[1], "--native-iq") == 0;
    if (argc != 1 && !native_only) {
        std::printf("usage: mistral5_device_moe_gpu_test [--native-iq]\n");
        return 2;
    }
    if (const int status = halo::test::require_gpu()) return status;
    Fixture f;
    if (!setup(f)) {
        std::printf("FAIL fixture setup\n");
        return 1;
    }
    std::mt19937 rng(321);
    if (!native_only) test_mailbox_and_graphs(f, rng);
    // Native IQ device-planned MoE kernels: plan task ordering, duplicate expert rows, bounds and bitwise parity with
    // the existing grouped single-W path for every supported type pair.
    {
        std::mt19937 iq_rng(777);
        check(m5k::iq_native_device_plan_supported(16, 16) && m5k::iq_native_device_plan_supported(17, 16) &&
                  m5k::iq_native_device_plan_supported(18, 18) && m5k::iq_native_device_plan_supported(21, 21) &&
                  m5k::iq_native_device_plan_supported(22, 22) && m5k::iq_native_device_plan_supported(39, 18) &&
                  m5k::iq_native_device_plan_supported(39, 17) && !m5k::iq_native_device_plan_supported(18, 39),
              "native IQ device-plan supported types");
        check(!m5k::iq_native_device_plan_supported(23, 23) && !m5k::iq_native_device_plan_supported(16, 20) &&
                  !m5k::iq_native_device_plan_supported(40, 40),
              "native IQ device-plan rejects unsupported types");
        check(!m5k::iq_native_single_w1_grouped_dev(23, m5k::iq_row_bytes(23, kLatent), nullptr, nullptr, nullptr,
                                                   nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr),
              "native IQ devplan w1 rejects unsupported type");
        check(!m5k::iq_native_single_w2_grouped_dev(20, m5k::iq_row_bytes(20, kHidden), 0, nullptr, nullptr, nullptr,
                                                   nullptr, 0, nullptr, nullptr, 0, nullptr),
              "native IQ devplan w2 rejects unsupported type");
        check(m5k::iq_native_single_w1_grouped_dev(16, m5k::iq_row_bytes(16, kLatent), nullptr, nullptr, nullptr,
                                                  nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr),
              "native IQ devplan w1 no-op");
        check(m5k::iq_native_act_quant_grouped_dev(nullptr, nullptr, 0, nullptr, nullptr),
              "native IQ devplan act-quant no-op");
        for (auto [w1, w2] : {std::pair<int, int>{16, 16}, {17, 17}, {18, 18}, {21, 21}, {22, 22}, {17, 16},
                              {39, 18}, {39, 17}, {18, 17}, {21, 17}}) {
            test_native_iq_pair(f, w1, w2, iq_rng);
        }
    }
    if (native_only) {
        if (failures == 0) std::printf("OK native IQ device plan\n");
        return failures == 0 ? 0 : 1;
    }
    test_plan_parity_all_T(f);
    test_combine_parity_all_T(f, rng);
    test_wait_blocks_and_orders(f);
    test_combined_wait_combine(f, rng);
    if (failures == 0) std::printf("OK device_moe_gpu_test\n");
    return failures == 0 ? 0 : 1;
}
