// tests/models/mistral5/device_moe_gpu_test.cpp - device-planned decode MoE tail: plan grouping, resident grouped
// kernels, mapped CPU mailbox service, wait kernel and combined output against the per-row reference.
#include "halo/models/mistral5/kernels.hpp"
#include "models/mistral5/cpu_expert.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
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
constexpr int kSlots = 4;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

bool have_cuda() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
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
    while (*(volatile uint32_t*) &f.mb_h->ready < 1) {
        check(steady_clock::now() - t0 < seconds(10), "plan doorbell");
        if (failures) return;
        std::this_thread::yield();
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

}  // namespace

int main() {
    if (!have_cuda()) {
        std::printf("SKIP no CUDA device\n");
        return 0;
    }
    Fixture f;
    if (!setup(f)) {
        std::printf("FAIL fixture setup\n");
        return 1;
    }
    std::mt19937 rng(321);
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
    // T=8, all entries resident (zero CPU groups; the wait kernel must not spin).
    {
        std::vector<int32_t> resident((size_t) kExperts, -1);
        for (int s = 0; s < kSlots; ++s) resident[(size_t) (2 * s + 1)] = s;
        const int32_t pool[kSlots] = {1, 3, 5, 7};
        std::vector<int32_t> ids(80);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = pool[i % kSlots];
        run_case(f, blobs, resident, ids, 8, rng);
    }
    // Captured device-tail sequence: plan, grouped residents, mapped mailbox/wait and combine in one graph.
    {
        std::vector<int32_t> ids = {1, 0, 3, 2, 5, 4, 7, 6, 1, 3};
        run_case(f, blobs, table, ids, 1, rng, true);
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
            mtp_indexer_scores_fp8_ring_dyn(q, w, ik_old, cell_dev, 0, kWindow, kCells, sc_new, nullptr);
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
            for (int s = 0; s < kCells; ++s) {
                const int rel = (s - slot_start + kCells) % kCells;
                if (rel < kWindow)
                    ok = ok && std::memcmp(&got[s], &ref[s], sizeof(float)) == 0;
                else
                    ok = ok && std::isinf(got[s]) && got[s] < 0.f;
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
    if (failures == 0) std::printf("OK device_moe_gpu_test\n");
    return failures == 0 ? 0 : 1;
}
