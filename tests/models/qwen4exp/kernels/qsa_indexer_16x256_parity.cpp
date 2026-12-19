// tests/models/qwen4exp/kernels/qsa_indexer_16x256_parity.cpp - the 16 x 256 indexer instantiations against the
// CPU double reference: block scores (single, segment and tensor-core refusal), top-k selection (reference kernel
// and CPU), and the indexer append (single token vs batch).  Exits 77 with no CUDA device.
#include "halo/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "halo/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "halo/models/qwen4exp/kernels/qsa.hpp"
#include "halo/models/qwen4exp/kernels/qsa_seg.hpp"
#include "halo/models/qwen4exp/kernels/qsa_select.hpp"
#include "halo/models/qwen4exp/kernels/rope_scaling.hpp"
#include "qsa_indexer_ref.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = halo::kernels;
using namespace qsa_ref;

namespace {

int g_fail = 0;

void step(const char* what) {
    std::printf("step: %s\n", what);
    std::fflush(stdout);
}

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}

template <typename T> void up(T* d, const std::vector<T>& h) {
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
}

template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}

void expect(bool ok, const char* what) {
    std::printf("%-64s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("qsa_indexer_16x256_parity: no CUDA device\n");
        return 77;
    }
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    constexpr int H = 16, D = 256, R = 4;
    k::QsaShapes s = k::qsa_real_shapes();
    s.idx_n_head = H;
    s.idx_dim = D;
    std::mt19937 rng(17);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // ---- block scores against the CPU double reference, and the segment kernel bitwise against single queries
    {
        const int64_t max_blocks = 130, nq = 3;
        const int64_t nkv[3] = {512, 505, 258};   // full block, 1-cell tail, 2-cell tail
        std::vector<float> pooled((size_t) max_blocks * D), dead((size_t) D), q((size_t) nq * H * D);
        for (auto& x : pooled) x = nd(rng);
        for (auto& x : dead) x = nd(rng);
        for (auto& x : q) x = nd(rng);
        std::vector<float> pooled2((size_t) max_blocks * D), dead2((size_t) D);
        for (auto& x : pooled2) x = nd(rng);
        for (auto& x : dead2) x = nd(rng);
        std::vector<int32_t> steps((size_t) nq * k::kStepCount, 0);
        for (int i = 0; i < nq; ++i) {
            steps[(size_t) i * k::kStepCount + k::kStepNKv] = (int32_t) nkv[i];
            steps[(size_t) i * k::kStepCount + k::kStepNBid] = (int32_t) (nkv[i] / R);
            steps[(size_t) i * k::kStepCount + k::kStepWidth] = 1;   // not the identity: scores are written
        }
        float *d_pooled = dalloc<float>(pooled.size()), *d_dead = dalloc<float>(dead.size());
        float *d_pooled2 = dalloc<float>(pooled2.size()), *d_dead2 = dalloc<float>(dead2.size());
        float* d_q = dalloc<float>(q.size());
        int32_t* d_steps = dalloc<int32_t>(steps.size());
        float* d_scores = dalloc<float>((size_t) nq * max_blocks);
        up(d_pooled, pooled); up(d_dead, dead); up(d_pooled2, pooled2); up(d_dead2, dead2);
        up(d_q, q); up(d_steps, steps);
        ck(cudaMemsetAsync(d_scores, 0, (size_t) nq * max_blocks * 4, st), "z");
        step("qsa_block_scores 16x256");
        k::qsa_block_scores(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, s, d_scores, st, -1, false);
        ck(cudaDeviceSynchronize(), "sync");
        const auto got = down(d_scores, (size_t) nq * max_blocks);
        double max_abs = 0.0, max_rel = 0.0;
        for (int i = 0; i < nq; ++i) {
            const int64_t n_bid = nkv[i] / R;
            std::vector<double> want((size_t) (n_bid + 1));
            block_scores(pooled.data(), dead.data(), q.data() + (size_t) i * H * D, H, D, R, nkv[i], n_bid, want.data());
            for (int64_t b = 0; b <= n_bid; ++b) {
                const double g = got[(size_t) i * max_blocks + b];
                max_abs = std::max(max_abs, std::fabs(g - want[(size_t) b]));
                max_rel = std::max(max_rel, std::fabs(g - want[(size_t) b]) / std::max(1.0, std::fabs(want[(size_t) b])));
            }
        }
        std::printf("scores 16x256 vs CPU double: max |d| %.3g, max rel %.3g\n", max_abs, max_rel);
        expect(max_rel < 1e-5, "16x256 block scores match the CPU double reference");

        // tensor-core path refuses the shape, so prefill uses the warp kernel
        step("qsa_block_scores_tc 16x256");
        const bool tc = k::qsa_block_scores_tc(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, s, d_scores, st, -1);
        expect(!tc, "16x256 tensor-core scorer returns false (warp kernel path)");

        // segment kernel: two slots, row 2 on slot 1's keys
        k::QsaSegSlot slots[2];
        slots[0].pooled = d_pooled; slots[0].dead = d_dead;
        slots[1].pooled = d_pooled2; slots[1].dead = d_dead2;
        k::QsaSegSlot* d_slots = dalloc<k::QsaSegSlot>(2);
        ck(cudaMemcpy(d_slots, slots, sizeof slots, cudaMemcpyHostToDevice), "slots");
        std::vector<k::QsaSeg> rows(3), segs(3);
        for (int i = 0; i < 3; ++i) {
            rows[i].slot = i < 2 ? 0 : 1;
            rows[i].first = 0; rows[i].len = 16;
            segs[i] = rows[i];
        }
        k::QsaSeg* d_rows = dalloc<k::QsaSeg>(3);
        k::QsaSeg* d_segs = dalloc<k::QsaSeg>(3);
        up(d_rows, rows); up(d_segs, segs);
        k::QsaSegTable tab{d_slots, d_rows, d_segs, 3, 3};
        float* d_seg_scores = dalloc<float>((size_t) nq * max_blocks);
        step("qsa_block_scores_seg 16x256");
        k::qsa_block_scores_seg(tab, d_q, d_steps, nq, max_blocks, s, d_seg_scores, st, false);
        ck(cudaDeviceSynchronize(), "sync");
        const auto got_seg = down(d_seg_scores, (size_t) nq * max_blocks);
        bool seg_same = true;
        for (int i = 0; i < nq && seg_same; ++i) {
            const float* p = rows[i].slot == 0 ? d_pooled : d_pooled2;
            const float* dd = rows[i].slot == 0 ? d_dead : d_dead2;
            float* one = dalloc<float>((size_t) max_blocks);
            ck(cudaMemsetAsync(one, 0, (size_t) max_blocks * 4, st), "z");
            char label[96];
            std::snprintf(label, sizeof label, "qsa_block_scores seg row %d", i);
            step(label);
            k::qsa_block_scores(p, dd, d_q + (size_t) i * H * D, d_steps + (size_t) i * k::kStepCount, 1, max_blocks,
                                s, one, st, -1, false);
            ck(cudaDeviceSynchronize(), "sync");
            const auto ref = down(one, (size_t) max_blocks);
            seg_same = std::memcmp(ref.data(), got_seg.data() + (size_t) i * max_blocks,
                                   (size_t) max_blocks * sizeof(float)) == 0;
            cudaFree(one);
        }
        expect(seg_same, "16x256 segment scores are bitwise the single-row kernel");

        // indexer append: the batch form is bitwise the per-token appends (16 x 256)
        const int64_t max_cells = 128;
        const int ntok = 64;
        const size_t pooled_rows = (size_t) (max_cells / R + 1);
        std::vector<float> raw((size_t) ntok * D), gamma((size_t) D);
        for (auto& x : raw) x = nd(rng);
        for (auto& x : gamma) x = nd(rng) * 0.1f + 1.0f;
        struct Bufs { float *tail, *dead, *pooled; int32_t* bpos; };
        auto make = [&]() -> Bufs {
            return {dalloc<float>((size_t) (R - 1) * D), dalloc<float>(D), dalloc<float>(pooled_rows * D),
                    dalloc<int32_t>(1)};
        };
        Bufs a = make(), b = make();
        float *d_raw = dalloc<float>(raw.size()), *d_gamma = dalloc<float>(gamma.size());
        int32_t* d_pos = dalloc<int32_t>(1);
        up(d_raw, raw); up(d_gamma, gamma);
        const k::RopeScaling scaling{};
        k::QsaIndexerBuffers ba{a.tail, a.dead, a.pooled, a.bpos};
        k::QsaIndexerBuffers bb{b.tail, b.dead, b.pooled, b.bpos};
        for (int t = 0; t < ntok; ++t) {
            const int32_t pos = t;
            char label[96];
            std::snprintf(label, sizeof label, "native_qsa_indexer_append token %d", t);
            step(label);
            ck(cudaMemcpy(d_pos, &pos, 4, cudaMemcpyHostToDevice), "pos");
            k::native_qsa_indexer_append(d_raw + (size_t) t * D, d_pos, 0, d_gamma, 1e-6f, ba, s, max_cells, scaling,
                                         st);
        }
        step("native_qsa_indexer_append_batch 16x256");
        k::native_qsa_indexer_append_batch(d_raw, ntok, 0, 0, d_gamma, 1e-6f, bb, s, max_cells, scaling, st);
        ck(cudaDeviceSynchronize(), "sync");
        const auto ta = down(a.tail, (size_t) (R - 1) * D), tb = down(b.tail, (size_t) (R - 1) * D);
        const auto da = down(a.dead, D), db = down(b.dead, D);
        const auto pa = down(a.pooled, pooled_rows * D), pb = down(b.pooled, pooled_rows * D);
        const auto posa = down(a.bpos, 1), posb = down(b.bpos, 1);
        const bool same = ta == tb && da == db && pa == pb && posa == posb;
        expect(same, "16x256 append batch is bitwise the per-token append");
        step("qsa_dec_fused_supported 16x256");
        expect(k::qsa_dec_fused_supported(s), "qsa_dec_fused_supported accepts 16x256");
    }

    // ---- top-k: dispatched 16x256 path (shape-independent R=4) vs reference kernel and CPU double selection
    {
        const int64_t max_blocks = 780, nq = 3;
        const int64_t nkv[3] = {2052, 3000, 2051};   // width 2051, 2051, and identity
        const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
        std::vector<int32_t> steps((size_t) nq * k::kStepCount, 0);
        for (int i = 0; i < nq; ++i) {
            steps[(size_t) i * k::kStepCount + k::kStepNKv] = (int32_t) nkv[i];
            steps[(size_t) i * k::kStepCount + k::kStepNBid] = (int32_t) (nkv[i] / R);
            steps[(size_t) i * k::kStepCount + k::kStepWidth] = (int32_t) k::qsa_selection_width(nkv[i], s);
        }
        int32_t* d_steps = dalloc<int32_t>(steps.size());
        up(d_steps, steps);
        int32_t* d_ids = dalloc<int32_t>((size_t) nq * cap);
        int32_t* d_ref = dalloc<int32_t>((size_t) nq * cap);
        float* d_scores = dalloc<float>((size_t) nq * max_blocks);
        static const char* names[3] = {"continuous", "64 levels", "all equal"};
        for (int pat = 0; pat < 3; ++pat) {
            std::vector<float> scores((size_t) nq * max_blocks);
            for (int i = 0; i < nq; ++i) {
                for (int64_t b = 0; b < max_blocks; ++b) {
                    float v = nd(rng);
                    if (pat == 1) v = std::floor(v * 8.0f) / 8.0f;
                    if (pat == 2) v = 0.25f;
                    scores[(size_t) i * max_blocks + b] = v;
                }
                const int64_t n_bid = nkv[i] / R;
                if (nkv[i] % R != 0) scores[(size_t) i * max_blocks + n_bid] += 1e9f;
            }
            up(d_scores, scores);
            ck(cudaMemsetAsync(d_ids, 0xff, (size_t) nq * cap * 4, st), "m");
            ck(cudaMemsetAsync(d_ref, 0xff, (size_t) nq * cap * 4, st), "m");
            char label[96];
            std::snprintf(label, sizeof label, "qsa_block_topk %s", names[pat]);
            step(label);
            k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, d_ids, st);
            std::snprintf(label, sizeof label, "qsa_block_topk_ref %s", names[pat]);
            step(label);
            k::qsa_block_topk_ref(d_scores, d_steps, nq, max_blocks, cap, s, d_ref, st);
            ck(cudaDeviceSynchronize(), "sync");
            const auto got = down(d_ids, (size_t) nq * cap);
            const auto ref = down(d_ref, (size_t) nq * cap);
            bool same = true, cpu_same = true;
            for (int i = 0; i < nq; ++i) {
                const int64_t n_kv = nkv[i], n_bid = n_kv / R;
                const int64_t w = steps[(size_t) i * k::kStepCount + k::kStepWidth];
                same = same && std::memcmp(got.data() + (size_t) i * cap, ref.data() + (size_t) i * cap,
                                           (size_t) w * sizeof(int32_t)) == 0;
                std::vector<double> bs((size_t) (n_bid + 1));
                for (int64_t b = 0; b <= n_bid; ++b) bs[(size_t) b] = scores[(size_t) i * max_blocks + b];
                const auto want = select_cells(bs.data(), n_kv, n_bid, R, 2048);
                cpu_same = cpu_same && want.size() == (size_t) w &&
                           std::memcmp(want.data(), got.data() + (size_t) i * cap, (size_t) w * sizeof(int32_t)) == 0;
            }
            char result_label[96];
            std::snprintf(result_label, sizeof result_label, "top-k 16x256 %s: reference and CPU double selection", names[pat]);
            expect(same && cpu_same, result_label);
        }
    }

    cudaStreamDestroy(st);
    std::printf("qsa_indexer_16x256_parity: %s\n", g_fail ? "FAIL" : "OK");
    return g_fail ? 1 : 0;
}
