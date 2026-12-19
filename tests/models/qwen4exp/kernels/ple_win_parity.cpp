// tests/models/qwen4exp/kernels/ple_win_parity.cpp - native_ple_window against the verify window's per-row chain (native_gr_post,
// ple_block_projected, ple_history_advance, the history copy), bitwise, for windows of 1..8 rows on both shapes.
// Replay each segmented graph with different slot assignments and compare against separate solo windows.
//   ple_win_parity [iters]
#include "halo/models/qwen4exp/kernels/dims.hpp"
#include "halo/models/qwen4exp/kernels/native_gr_postops.hpp"
#include "halo/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "halo/models/qwen4exp/kernels/ngram.hpp"
#include "halo/models/qwen4exp/kernels/ple.hpp"
#include "halo/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = halo::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
// a pageable copy may return before it lands and the non-blocking test stream does not wait for it: finish it here
template <typename T> void up(T* d, const std::vector<T>& h) {
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up");
    ck(cudaDeviceSynchronize(), "up sync");
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
size_t ndiff(const std::vector<float>& a, const std::vector<float>& b) {
    size_t c = 0;
    for (size_t i = 0; i < a.size(); ++i) c += std::memcmp(&a[i], &b[i], 4) != 0;
    return c;
}

int check_shape(k::Qwen4Shape shape, int iters) {
    k::set_active_shape(shape);
    const char* name = shape == k::Qwen4Shape::A3B ? "A3B" : "FlashNext";
    constexpr int H = k::NG_HC, MT = k::kVerifyMaxT;
    const int N = k::active_n_embd(), D = k::ple_hc_dim(), HS = k::NG_HIST * D;
    std::printf("geometry: %s N=%d D=%d HS=%d\n", name, N, D, HS);
    std::mt19937 rng(23);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto randv = [&](size_t n, float sc, float off) { std::vector<float> v(n); for (auto& x : v) x = off + sc * nd(rng); return v; };
    std::vector<uint16_t> conv(4 * (size_t) D);
    for (auto& w : conv) w = __half_as_ushort(__float2half(0.3f * nd(rng)));
    const auto h_R = randv((size_t) MT * D, 1.0f, 0.0f), h_bo = randv((size_t) MT * N, 0.5f, 0.0f),
               h_inj = randv((size_t) MT * H, 2.0f, 0.0f), h_key = randv((size_t) MT * D, 0.2f, 0.0f),
               h_val = randv((size_t) MT * N, 0.5f, 0.0f), h_hist = randv((size_t) HS, 1.0f, 0.0f),
               h_nk = randv(D, 0.1f, 1.0f), h_nq = randv(D, 0.1f, 1.0f), h_nc = randv(D, 0.1f, 1.0f);
    float *R = dalloc<float>((size_t) MT * D), *bo = dalloc<float>((size_t) MT * N), *inj = dalloc<float>((size_t) MT * H),
          *key = dalloc<float>((size_t) MT * D), *val = dalloc<float>((size_t) MT * N), *hist = dalloc<float>(HS),
          *snap = dalloc<float>((size_t) MT * HS), *nk = dalloc<float>(D), *nq = dalloc<float>(D), *nc = dalloc<float>(D),
          *win = dalloc<float>(2 * (size_t) MT * D);
    uint16_t* cw = dalloc<uint16_t>(4 * (size_t) D);
    up(bo, h_bo); up(inj, h_inj); up(key, h_key); up(val, h_val); up(nk, h_nk); up(nq, h_nq); up(nc, h_nc); up(cw, conv);
    void* scratch = nullptr;
    ck(cudaMalloc(&scratch, k::ple_block_scratch_bytes() + (size_t) D * 4 + 256), "scratch");
    float* normalized = (float*) ((uint8_t*) scratch + k::ple_block_scratch_bytes());
    k::PleWeights w;
    w.norm_key = nk; w.norm_query = nq; w.norm_conv = nc; w.conv1d_f16 = cw;
    cudaStream_t st;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");

    auto reference = [&](int T) {   // the verify window's per-row chain
        for (int t = 0; t < T; ++t) {
            float* Rt = R + (size_t) t * D;
            k::native_gr_post(Rt, bo + (size_t) t * N, inj + (size_t) t * H, Rt, N, H, st);
            k::PleOut po;
            po.normalized = normalized;
            po.result = Rt;
            k::ple_block_projected(key + (size_t) t * D, val + (size_t) t * N, Rt, hist, w, po, scratch, st);
            k::ple_history_advance(hist, normalized, st);
            ck(cudaMemcpyAsync(snap + (size_t) t * HS, hist, (size_t) HS * 4, cudaMemcpyDeviceToDevice, st), "snap");
        }
    };
    auto fused = [&](int T) {
        k::PleWindowArgs a;
        a.R = R; a.block_out = bo; a.inject = inj; a.key = key; a.value = val; a.history = hist; a.hist_snap = snap;
        a.scratch = win; a.T = T;
        k::native_ple_window(a, w, st);
    };
    auto reset = [&] {
        ck(cudaDeviceSynchronize(), "sync");
        up(R, h_R); up(hist, h_hist);
        ck(cudaMemsetAsync(snap, 0, (size_t) MT * HS * 4, st), "memset");
        ck(cudaStreamSynchronize(st), "sync");
    };
    int fail = 0;
    for (int T = 1; T <= MT; ++T) {
        std::vector<float> out[2][3];
        for (int v = 0; v < 2; ++v) {
            reset();
            if (v == 0) reference(T); else fused(T);
            ck(cudaStreamSynchronize(st), "sync");
            out[v][0] = down(R, (size_t) T * D);
            out[v][1] = down(hist, HS);
            out[v][2] = down(snap, (size_t) T * HS);
        }
        const size_t d0 = ndiff(out[0][0], out[1][0]), d1 = ndiff(out[0][1], out[1][1]), d2 = ndiff(out[0][2], out[1][2]);
        std::printf("T=%d  result %zu  history %zu  snapshots %zu  differing values%s\n", T, d0, d1, d2,
                    d0 + d1 + d2 ? "  DIFF" : "");
        fail += d0 + d1 + d2 != 0;
        for (int j = 0; j < 3 && T == 2; ++j)
            for (size_t i = 0; i < out[0][j].size(); ++i)
                if (std::memcmp(&out[0][j][i], &out[1][j][i], 4) != 0) {
                    std::printf("   first diff of %d at %zu: %.9g vs %.9g\n", j, i, out[0][j][i], out[1][j][i]);
                    break;
                }
    }
    auto capture = [&](auto launch) {
        cudaGraph_t g;
        cudaGraphExec_t ge;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
        launch();
        ck(cudaStreamEndCapture(st, &g), "end capture");
        ck(cudaGraphInstantiate(&ge, g, 0), "instantiate");
        ck(cudaGraphDestroy(g), "destroy graph");
        return ge;
    };
    auto time_us = [&](cudaGraphExec_t ge) {
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "create start"); ck(cudaEventCreate(&e1), "create end");
        for (int i = 0; i < 20; ++i) ck(cudaGraphLaunch(ge, st), "warmup");
        ck(cudaEventRecord(e0, st), "start");
        for (int i = 0; i < iters; ++i) ck(cudaGraphLaunch(ge, st), "timed launch");
        ck(cudaEventRecord(e1, st), "end");
        ck(cudaEventSynchronize(e1), "bench");
        float ms;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        ck(cudaEventDestroy(e0), "destroy start"); ck(cudaEventDestroy(e1), "destroy end");
        return 1000.0 * ms / iters;
    };
    for (int T = 1; T <= 4; ++T) {
        double us[2];
        for (int v = 0; v < 2; ++v) {
            reset();
            auto ge = capture([&] { if (v == 0) reference(T); else fused(T); });
            us[v] = time_us(ge);
            ck(cudaGraphExecDestroy(ge), "destroy solo");
        }
        std::printf("bench: T=%d  per-row chain %.2f us  window %.2f us\n", T, us[0], us[1]);
    }

    auto initial = randv((size_t) MT * HS, 1.0f, 0.0f);
    float* persistent = dalloc<float>(initial.size());
    float* solo_hist = dalloc<float>(initial.size());
    float** slots = dalloc<float*>(MT);
    k::SegRow* rows = dalloc<k::SegRow>(MT);
    std::vector<float*> pointers(MT);
    for (int i = 0; i < MT; ++i) pointers[i] = persistent + (size_t) i * HS;
    up(slots, pointers);
    auto segmented = [&](int T) {
        k::PleWindowArgs a;
        a.R = R; a.block_out = bo; a.inject = inj; a.key = key; a.value = val;
        a.hist_snap = snap; a.scratch = win; a.T = T; a.segs = rows;
        a.slot_history = slots;
        k::native_ple_window(a, w, st);
    };
    auto separate = [&](const std::vector<k::SegRow>& table) {
        for (const auto& e : table) {
            if (e.j != 0) continue;
            const size_t t = e.row0;
            k::PleWindowArgs a;
            a.R = R + t * D; a.block_out = bo + t * N; a.inject = inj + t * H;
            a.key = key + t * D; a.value = val + t * N; a.history = solo_hist + (size_t) e.slot * HS;
            a.hist_snap = snap + t * HS; a.scratch = win; a.T = e.n;
            k::native_ple_window(a, w, st);
        }
    };
    uint64_t digest = 14695981039346656037ull;
    auto hash = [&](const std::vector<float>& values) {
        for (const float& x : values) {
            uint32_t word;
            std::memcpy(&word, &x, sizeof word);
            digest = (digest ^ word) * 1099511628211ull;
        }
    };
    int trials = 0, zero = 0, partial = 0, full = 0;
    for (int T = 1; T <= MT; ++T) {
        auto graph = capture([&] { segmented(T); });
        for (int trial = 0; trial < 12; ++trial) {
            // At width eight, the first four splits also exercise the timed segment counts.
            std::vector<k::SegRow> table;
            int segments = 0;
            for (int t = 0; t < T;) {
                const int n = trial < 4 ? std::min(1 << trial, T - t) : 1 + (int) (rng() % (unsigned) (T - t));
                const int slot = (5 + trial + 3 * segments) % MT;
                for (int j = 0; j < n; ++j) table.push_back({nullptr, t, j, n, n, slot, 100 + j});
                ++segments;
                t += n;
            }
            std::rotate(initial.begin(), initial.begin() + 17, initial.end());
            reset(); up(solo_hist, initial);
            separate(table);
            ck(cudaStreamSynchronize(st), "separate");
            const auto expected_R = down(R, (size_t) T * D), expected_snap = down(snap, (size_t) T * HS);

            reset(); up(persistent, initial); up(rows, table);
            ck(cudaGraphLaunch(graph, st), "segmented");
            ck(cudaStreamSynchronize(st), "before commit");
            const auto result = down(R, expected_R.size()), snapshots = down(snap, expected_snap.size());
            const size_t dr = ndiff(result, expected_R), ds = ndiff(snapshots, expected_snap);
            const size_t before = ndiff(down(persistent, initial.size()), initial);

            // Only now supply the accepted lengths. The reference uses the solo snapshot of each last kept row.
            auto expected = initial;
            for (auto& e : table) {
                const int mode = (trial + e.row0) % 3;
                e.n_keep = mode == 0 ? 0 : mode == 1 && e.n > 1 ? e.n - 1 : e.n;
                if (e.j != 0) continue;
                if (!e.n_keep) { ++zero; continue; }
                if (e.n_keep == e.n) ++full; else ++partial;
                std::copy_n(expected_snap.data() + (size_t) (e.row0 + e.n_keep - 1) * HS, HS,
                            expected.data() + (size_t) e.slot * HS);
            }
            up(rows, table);
            k::ple_hist_scatter(slots, snap, rows, HS, T, st);
            ck(cudaStreamSynchronize(st), "commit");
            const auto committed = down(persistent, initial.size());
            const size_t after = ndiff(committed, expected);
            hash(result); hash(snapshots); hash(committed);
            ++trials;
            if (dr + ds + before + after != 0) {
                std::printf("segments T=%d trial=%d result %zu snapshots %zu before %zu after %zu  DIFF\n",
                            T, trial, dr, ds, before, after);
                ++fail;
            }
            if (T == 8 && trial < 4) {
                for (auto& e : table) e.n_keep = e.n;
                reset(); up(solo_hist, initial);
                auto solo = capture([&] { separate(table); });
                const double us = time_us(solo);
                ck(cudaGraphExecDestroy(solo), "destroy separate");
                reset(); up(persistent, initial); up(rows, table);
                std::printf("bench: 8 rows in %d segments  per-segment calls %.3f us  one segment-table call %.3f us\n",
                            segments, us, time_us(graph));
            }
        }
        ck(cudaGraphExecDestroy(graph), "destroy segmented");
    }
    fail += !zero || !partial || !full;
    std::printf("segments %s trials=%d zero=%d partial=%d full=%d digest=%016llx\n", name, trials, zero, partial, full,
                (unsigned long long) digest);
    ck(cudaStreamDestroy(st), "destroy stream");
    for (auto* p : {R, bo, inj, key, val, hist, snap, nk, nq, nc, win, persistent, solo_hist}) ck(cudaFree(p), "free");
    ck(cudaFree(cw), "free taps"); ck(cudaFree(scratch), "free scratch");
    ck(cudaFree(slots), "free slots"); ck(cudaFree(rows), "free rows");
    return fail;
}
}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 500;
    if (iters <= 0) return 2;
    const auto original = k::active_shape();
    int fail = check_shape(k::Qwen4Shape::FlashNext, iters);
    fail += check_shape(k::Qwen4Shape::A3B, iters);
    k::set_active_shape(original);
    std::printf("%s\n", fail ? "PLE WINDOW PARITY FAILED" : "PLE WINDOW PARITY OK (bitwise)");
    return fail ? 1 : 0;
}
