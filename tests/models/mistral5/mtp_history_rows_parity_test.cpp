// tests/models/mistral5/mtp_history_rows_parity_test.cpp - the batched MTP history row kernels against the per-row
// kernels they replace and a double CPU reference (branches/halo-mistral/MTP-HISTORY.md, CONTRIBUTING item 1).
// Covers a single-row tile, an uneven last tile and a continuation, and checks that a row's value does not depend
// on its position in the tile. Then prints a microbench line per rows kernel (us/call, GB/s over the bytes moved) and
// the per-row path over the same rows. GPU only; exits 77 without a card.
#include "halo/kernels/bf16_bits.hpp"
#include "halo/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace halo::models::mistral5::kernels;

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
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA %s: %s\n", what, cudaGetErrorString(e));
        ++failures;
    }
}
double err_abs = 0.0, err_rel = 0.0;
void note(double got, double want) {
    const double a = std::fabs(got - want);
    const double r = a / (std::fabs(want) > 1e-3 ? std::fabs(want) : 1e-3);
    if (a > err_abs) err_abs = a;
    if (r > err_rel) err_rel = r;
}

constexpr int kH = 3072;
constexpr int kRows = 8;
constexpr float kEps = 1e-5f;
constexpr float kIdxEps = 1e-6f;

void rmsnorm_case(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) kRows * kH);
    for (float& v : x) v = nd(rng);
    std::vector<uint16_t> w(kH);
    for (auto& v : w) v = halo::kernels::bf16_from_f32(nd(rng));
    float *dx = nullptr, *drows = nullptr, *dper = nullptr;
    uint16_t* dw = nullptr;
    ck(cudaMalloc(&dx, x.size() * 4), "malloc x");
    ck(cudaMalloc(&dw, w.size() * 2), "malloc w");
    ck(cudaMalloc(&drows, x.size() * 4), "malloc rows");
    ck(cudaMalloc(&dper, x.size() * 4), "malloc per");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");
    ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "copy w");
    rmsnorm_rows(dx, dw, kH, kRows, kEps, drows, nullptr);
    for (int r = 0; r < kRows; ++r) rmsnorm_vec(dx + (size_t) r * kH, dw, kH, kEps, dper + (size_t) r * kH, nullptr);
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> rows(x.size()), per(x.size());
    ck(cudaMemcpy(rows.data(), drows, x.size() * 4, cudaMemcpyDeviceToHost), "rows out");
    ck(cudaMemcpy(per.data(), dper, x.size() * 4, cudaMemcpyDeviceToHost), "per out");
    bool bitwise = true;
    for (size_t i = 0; i < rows.size(); ++i) bitwise = bitwise && same_bits(rows[i], per[i]);
    check(bitwise, "rmsnorm_rows is bitwise the per-row rmsnorm_vec");
    for (int r = 0; r < kRows; ++r) {
        double ssq = 0.0;
        for (int i = 0; i < kH; ++i) ssq += (double) x[(size_t) r * kH + i] * (double) x[(size_t) r * kH + i];
        const double inv = 1.0 / std::sqrt(ssq / (double) kH + (double) kEps);
        for (int i = 0; i < kH; ++i)
            note((double) rows[(size_t) r * kH + i],
                 (double) x[(size_t) r * kH + i] * inv * (double) halo::kernels::f32_from_bf16(w[(size_t) i]));
    }
    // Position in the tile: row 3 alone gives the same bits as row 3 of the eight-row tile.
    rmsnorm_rows(dx + (size_t) 3 * kH, dw, kH, 1, kEps, drows, nullptr);
    ck(cudaDeviceSynchronize(), "sync 1");
    std::vector<float> one(kH);
    ck(cudaMemcpy(one.data(), drows, one.size() * 4, cudaMemcpyDeviceToHost), "one out");
    bool same = true;
    for (int i = 0; i < kH; ++i) same = same && same_bits(one[(size_t) i], rows[(size_t) 3 * kH + i]);
    check(same, "rmsnorm_rows: a row alone matches the same row in a tile");
    cudaFree(dx); cudaFree(dw); cudaFree(drows); cudaFree(dper);
}

void layernorm_case(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const int n = 128;
    std::vector<float> x((size_t) kRows * n);
    for (float& v : x) v = nd(rng);
    std::vector<uint16_t> w(n), b(n);
    for (auto& v : w) v = halo::kernels::bf16_from_f32(nd(rng));
    for (auto& v : b) v = halo::kernels::bf16_from_f32(nd(rng));
    float *dx = nullptr, *drows = nullptr, *dper = nullptr;
    uint16_t *dw = nullptr, *db = nullptr;
    ck(cudaMalloc(&dx, x.size() * 4), "ln x");
    ck(cudaMalloc(&dw, w.size() * 2), "ln w");
    ck(cudaMalloc(&db, b.size() * 2), "ln b");
    ck(cudaMalloc(&drows, x.size() * 4), "ln rows");
    ck(cudaMalloc(&dper, x.size() * 4), "ln per");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "ln copy x");
    ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "ln copy w");
    ck(cudaMemcpy(db, b.data(), b.size() * 2, cudaMemcpyHostToDevice), "ln copy b");
    layernorm_rows(dx, dw, db, n, kRows, kIdxEps, drows, nullptr);
    for (int r = 0; r < kRows; ++r)
        layernorm_vec(dx + (size_t) r * n, dw, db, n, kIdxEps, dper + (size_t) r * n, nullptr);
    ck(cudaDeviceSynchronize(), "ln sync");
    std::vector<float> rows(x.size()), per(x.size());
    ck(cudaMemcpy(rows.data(), drows, x.size() * 4, cudaMemcpyDeviceToHost), "ln rows out");
    ck(cudaMemcpy(per.data(), dper, x.size() * 4, cudaMemcpyDeviceToHost), "ln per out");
    bool bitwise = true;
    for (size_t i = 0; i < rows.size(); ++i) bitwise = bitwise && same_bits(rows[i], per[i]);
    check(bitwise, "layernorm_rows is bitwise the per-row layernorm_vec");
    for (int r = 0; r < kRows; ++r) {
        double mean = 0.0;
        for (int i = 0; i < n; ++i) mean += (double) x[(size_t) r * n + i];
        mean /= (double) n;
        double var = 0.0;
        for (int i = 0; i < n; ++i) {
            const double d = (double) x[(size_t) r * n + i] - mean;
            var += d * d;
        }
        const double inv = 1.0 / std::sqrt(var / (double) n + (double) kIdxEps);
        for (int i = 0; i < n; ++i)
            note((double) rows[(size_t) r * n + i],
                 ((double) x[(size_t) r * n + i] - mean) * inv * (double) halo::kernels::f32_from_bf16(w[(size_t) i]) +
                     (double) halo::kernels::f32_from_bf16(b[(size_t) i]));
    }
    cudaFree(dx); cudaFree(dw); cudaFree(db); cudaFree(drows); cudaFree(dper);
}

void embed_case(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const int vocab = 16;
    std::vector<uint16_t> table((size_t) vocab * kH), w_e(kH), w_h(kH);
    for (auto& v : table) v = halo::kernels::bf16_from_f32(nd(rng));
    for (auto& v : w_e) v = halo::kernels::bf16_from_f32(nd(rng));
    for (auto& v : w_h) v = halo::kernels::bf16_from_f32(nd(rng));
    std::vector<int32_t> tok(kRows);
    for (auto& t : tok) t = (int32_t) (rng() % vocab);
    std::vector<float> hid((size_t) kRows * kH);
    for (float& v : hid) v = nd(rng);
    uint16_t *dtable = nullptr, *dwe = nullptr, *dwh = nullptr;
    float *dhid = nullptr, *dcat = nullptr, *dper = nullptr, *dtmp = nullptr;
    ck(cudaMalloc(&dtable, table.size() * 2), "e table");
    ck(cudaMalloc(&dwe, w_e.size() * 2), "e we");
    ck(cudaMalloc(&dwh, w_h.size() * 2), "e wh");
    ck(cudaMalloc(&dhid, hid.size() * 4), "e hid");
    ck(cudaMalloc(&dcat, (size_t) kRows * 2 * kH * 4), "e cat");
    ck(cudaMalloc(&dper, (size_t) kRows * 2 * kH * 4), "e per");
    ck(cudaMalloc(&dtmp, (size_t) kH * 4), "e tmp");
    ck(cudaMemcpy(dtable, table.data(), table.size() * 2, cudaMemcpyHostToDevice), "e c table");
    ck(cudaMemcpy(dwe, w_e.data(), w_e.size() * 2, cudaMemcpyHostToDevice), "e c we");
    ck(cudaMemcpy(dwh, w_h.data(), w_h.size() * 2, cudaMemcpyHostToDevice), "e c wh");
    ck(cudaMemcpy(dhid, hid.data(), hid.size() * 4, cudaMemcpyHostToDevice), "e c hid");
    std::vector<uint16_t> staged((size_t) kRows * kH);
    for (int r = 0; r < kRows; ++r)
        std::memcpy(staged.data() + (size_t) r * kH, table.data() + (size_t) tok[r] * kH, kH * 2);
    uint16_t* drows = nullptr;
    ck(cudaMalloc(&drows, staged.size() * 2), "embedding rows");
    ck(cudaMemcpy(drows, staged.data(), staged.size() * 2, cudaMemcpyHostToDevice), "stage embeddings");
    embed_rmsnorm2_rows(drows, dhid, kH, kRows, kEps, dwe, dwh, dcat, nullptr);
    uint16_t* dstreams = nullptr;
    const size_t bytes = staged.size() * 3 * sizeof(uint16_t);
    ck(cudaMalloc(&dstreams, bytes), "wide streams");
    for (const bool from_float : {false, true}) {
        if (from_float) wide_init(dhid, kH, kRows, dstreams, nullptr);
        else wide_init(drows, kH, kRows, dstreams, nullptr);
        std::vector<uint16_t> streams(staged.size() * 3);
        ck(cudaMemcpy(streams.data(), dstreams, bytes, cudaMemcpyDeviceToHost), "wide readback");
        bool match = true;
        for (size_t i = 0; i < streams.size(); ++i) {
            const size_t j = (i / (3 * kH)) * kH + i % kH;
            match &= streams[i] == (from_float ? halo::kernels::bf16_from_f32(hid[j]) : staged[j]);
        }
        check(match, "all three streams start from the correct row");
    }
    cudaFree(dstreams);
    cudaFree(drows);
    for (int r = 0; r < kRows; ++r) {
        embed_row(dtable, tok[(size_t) r], kH, dtmp, nullptr);
        rmsnorm_vec(dtmp, dwe, kH, kEps, dper + (size_t) r * 2 * kH, nullptr);
        rmsnorm_vec(dhid + (size_t) r * kH, dwh, kH, kEps, dper + (size_t) r * 2 * kH + kH, nullptr);
    }
    ck(cudaDeviceSynchronize(), "e sync");
    std::vector<float> cat((size_t) kRows * 2 * kH), per((size_t) kRows * 2 * kH);
    ck(cudaMemcpy(cat.data(), dcat, cat.size() * 4, cudaMemcpyDeviceToHost), "e cat out");
    ck(cudaMemcpy(per.data(), dper, per.size() * 4, cudaMemcpyDeviceToHost), "e per out");
    bool bitwise = true;
    for (size_t i = 0; i < cat.size(); ++i) bitwise = bitwise && same_bits(cat[i], per[i]);
    check(bitwise, "embed_rmsnorm2_rows is bitwise embed_row + rmsnorm_vec on both halves");
    for (int r = 0; r < kRows; ++r) {
        double se = 0.0, sh = 0.0;
        for (int i = 0; i < kH; ++i) {
            const double ev = (double) halo::kernels::f32_from_bf16(table[(size_t) tok[(size_t) r] * kH + i]);
            se += ev * ev;
            sh += (double) hid[(size_t) r * kH + i] * (double) hid[(size_t) r * kH + i];
        }
        const double ie = 1.0 / std::sqrt(se / (double) kH + (double) kEps);
        const double ih = 1.0 / std::sqrt(sh / (double) kH + (double) kEps);
        for (int i = 0; i < kH; ++i) {
            const double ev = (double) halo::kernels::f32_from_bf16(table[(size_t) tok[(size_t) r] * kH + i]);
            note((double) cat[(size_t) r * 2 * kH + i], ev * ie * (double) halo::kernels::f32_from_bf16(w_e[(size_t) i]));
            note((double) cat[(size_t) r * 2 * kH + kH + i],
                 (double) hid[(size_t) r * kH + i] * ih * (double) halo::kernels::f32_from_bf16(w_h[(size_t) i]));
        }
    }
    cudaFree(dtable); cudaFree(dwe); cudaFree(dwh);
    cudaFree(dhid); cudaFree(dcat); cudaFree(dper); cudaFree(dtmp);
}

void store_case(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const int max_ctx = 32;
    {
        const int hd = 256;
        std::vector<float> k((size_t) kRows * hd), v((size_t) kRows * hd);
        for (float& x : k) x = nd(rng);
        for (float& x : v) x = nd(rng);
        std::vector<uint16_t> kc((size_t) max_ctx * hd), vc((size_t) max_ctx * hd);
        for (auto& x : kc) x = 0x1111;
        for (auto& x : vc) x = 0x2222;
        std::vector<uint16_t> kcr = kc, vcr = vc;
        float *dk = nullptr, *dv = nullptr;
        uint16_t *dkc = nullptr, *dvc = nullptr, *dkcr = nullptr, *dvcr = nullptr;
        ck(cudaMalloc(&dk, k.size() * 4), "sk k");
        ck(cudaMalloc(&dv, v.size() * 4), "sk v");
        ck(cudaMalloc(&dkc, kc.size() * 2), "sk kc");
        ck(cudaMalloc(&dvc, vc.size() * 2), "sk vc");
        ck(cudaMalloc(&dkcr, kc.size() * 2), "sk kcr");
        ck(cudaMalloc(&dvcr, vc.size() * 2), "sk vcr");
        ck(cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice), "sk c k");
        ck(cudaMemcpy(dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "sk c v");
        ck(cudaMemcpy(dkc, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice), "sk seed kc");
        ck(cudaMemcpy(dvc, vc.data(), vc.size() * 2, cudaMemcpyHostToDevice), "sk seed vc");
        ck(cudaMemcpy(dkcr, kcr.data(), kcr.size() * 2, cudaMemcpyHostToDevice), "sk seed kcr");
        ck(cudaMemcpy(dvcr, vcr.data(), vcr.size() * 2, cudaMemcpyHostToDevice), "sk seed vcr");
        store_sparse_kv_rows(dkc, dvc, 3, dk, dv, hd, kRows, nullptr);            // one tile at p0 = 3
        store_sparse_kv_rows(dkc, dvc, 3 + kRows, dk, dv, hd, 2, nullptr);       // continuation: two more rows
        for (int r = 0; r < kRows + 2; ++r) {
            const int rr = r < kRows ? r : r - kRows;   // the continuation call read k rows 0 and 1 again
            store_sparse_kv(dkcr, dvcr, 3 + r, dk + (size_t) rr * hd, dv + (size_t) rr * hd, hd, nullptr);
        }
        ck(cudaDeviceSynchronize(), "sk sync");
        ck(cudaMemcpy(kc.data(), dkc, kc.size() * 2, cudaMemcpyDeviceToHost), "sk kc out");
        ck(cudaMemcpy(vc.data(), dvc, vc.size() * 2, cudaMemcpyDeviceToHost), "sk vc out");
        ck(cudaMemcpy(kcr.data(), dkcr, kcr.size() * 2, cudaMemcpyDeviceToHost), "sk kcr out");
        ck(cudaMemcpy(vcr.data(), dvcr, vcr.size() * 2, cudaMemcpyDeviceToHost), "sk vcr out");
        check(kc == kcr && vc == vcr, "store_sparse_kv_rows matches store_sparse_kv row for row");
        // Exact CPU reference: the stored cells are the bf16 rounding of k and v.
        bool exact = true;
        for (int r = 0; r < kRows; ++r) {
            const int pos = 3 + r;
            for (int i = 0; i < hd; ++i) {
                exact = exact && kc[(size_t) pos * hd + i] == halo::kernels::bf16_from_f32(k[(size_t) r * hd + i]);
                exact = exact && vc[(size_t) pos * hd + i] == halo::kernels::bf16_from_f32(v[(size_t) r * hd + i]);
            }
        }
        check(exact, "store_sparse_kv_rows stores the bf16 rounding of k and v");
        cudaFree(dk); cudaFree(dv); cudaFree(dkc); cudaFree(dvc); cudaFree(dkcr); cudaFree(dvcr);
    }
    {
        const int hd = 128;
        std::vector<float> k((size_t) kRows * hd);
        for (float& x : k) x = nd(rng);
        std::vector<uint16_t> kc((size_t) max_ctx * hd, 0x3333), kcr((size_t) max_ctx * hd, 0x3333);
        float* dk = nullptr;
        uint16_t *dkc = nullptr, *dkcr = nullptr;
        ck(cudaMalloc(&dk, k.size() * 4), "ik k");
        ck(cudaMalloc(&dkc, kc.size() * 2), "ik kc");
        ck(cudaMalloc(&dkcr, kc.size() * 2), "ik kcr");
        ck(cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice), "ik c k");
        ck(cudaMemcpy(dkc, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice), "ik seed kc");
        ck(cudaMemcpy(dkcr, kcr.data(), kcr.size() * 2, cudaMemcpyHostToDevice), "ik seed kcr");
        store_indexer_k_rows(dkc, 2, dk, hd, kRows, nullptr);
        for (int r = 0; r < kRows; ++r) store_indexer_k(dkcr, 2 + r, dk + (size_t) r * hd, hd, nullptr);
        ck(cudaDeviceSynchronize(), "ik sync");
        ck(cudaMemcpy(kc.data(), dkc, kc.size() * 2, cudaMemcpyDeviceToHost), "ik kc out");
        ck(cudaMemcpy(kcr.data(), dkcr, kcr.size() * 2, cudaMemcpyDeviceToHost), "ik kcr out");
        check(kc == kcr, "store_indexer_k_rows matches store_indexer_k row for row");
        bool exact = true;
        for (int r = 0; r < kRows; ++r)
            for (int i = 0; i < hd; ++i)
                exact = exact && kc[(size_t) (2 + r) * hd + i] == halo::kernels::bf16_from_f32(k[(size_t) r * hd + i]);
        check(exact, "store_indexer_k_rows stores the bf16 rounding of k");
        cudaFree(dk); cudaFree(dkc); cudaFree(dkcr);
    }
}

// Microbench: time each rows kernel on a tile against the per-row kernels over the same rows. Bytes moved per call
// (GB/s = bytes / us / 1e3):
//   rmsnorm_rows:         2 * rows * n * 4 + n * 2             (x read, out written, w BF16 read)
//   layernorm_rows:       2 * rows * n * 4 + 2 * n * 2         (x read, out written, w and b BF16 read)
//   embed_rmsnorm2_rows:  rows * H * 2 + rows * H * 4 + 2 * H * 2 + rows * 2 * H * 4
//                         (table row BF16 read, hidden read, w_e and w_h BF16 read, cat written)
//   store_sparse_kv_rows: rows * hd * (4 + 4 + 2 + 2)          (k and v read, kc and vc BF16 written)
//   store_indexer_k_rows: rows * hd * (4 + 2)                  (k read, kc BF16 written)
// The per-row path runs the replaced per-row kernel once per row, so its time covers the same rows as one tile call.
constexpr int kBenchWarm = 20;
constexpr int kBenchReps = 500;

template <typename F>
double time_us(F&& fn) {
    for (int i = 0; i < kBenchWarm; ++i) fn();
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    ck(cudaEventCreate(&e0), "bench event create");
    ck(cudaEventCreate(&e1), "bench event create");
    ck(cudaEventRecord(e0), "bench event record");
    for (int i = 0; i < kBenchReps; ++i) fn();
    ck(cudaEventRecord(e1), "bench event record");
    ck(cudaEventSynchronize(e1), "bench event sync");
    float ms = 0.f;
    ck(cudaEventElapsedTime(&ms, e0, e1), "bench elapsed");
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return (double) ms * 1000.0 / kBenchReps;
}

void report(const char* name, double tile_us, double bytes, double per_row_us) {
    std::printf("microbench %s: %.2f us/call, %.1f GB/s; per-row path: %.2f us/call\n", name, tile_us,
                bytes / tile_us / 1e3, per_row_us);
}

void microbench() {
    std::printf("microbench: mean of %d calls after %d warmup launches, CUDA events\n", kBenchReps, kBenchWarm);
    // rmsnorm_rows at kH = 3072, kRows = 8 (rmsnorm_case geometry).
    {
        std::vector<float> x((size_t) kRows * kH, 0.5f);
        std::vector<uint16_t> w(kH, 0x3f80);
        float *dx = nullptr, *dout = nullptr, *dper = nullptr;
        uint16_t* dw = nullptr;
        ck(cudaMalloc(&dx, x.size() * 4), "mb rms x");
        ck(cudaMalloc(&dw, w.size() * 2), "mb rms w");
        ck(cudaMalloc(&dout, x.size() * 4), "mb rms out");
        ck(cudaMalloc(&dper, x.size() * 4), "mb rms per");
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "mb rms c x");
        ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "mb rms c w");
        const double tile_us = time_us([&] { rmsnorm_rows(dx, dw, kH, kRows, kEps, dout, nullptr); });
        const double per_us = time_us([&] {
            for (int r = 0; r < kRows; ++r)
                rmsnorm_vec(dx + (size_t) r * kH, dw, kH, kEps, dper + (size_t) r * kH, nullptr);
        });
        report("rmsnorm_rows", tile_us, 2.0 * kRows * kH * 4 + (double) kH * 2, per_us);
        cudaFree(dx); cudaFree(dw); cudaFree(dout); cudaFree(dper);
    }
    // layernorm_rows at n = 128, kRows = 8 (layernorm_case geometry).
    {
        const int n = 128;
        std::vector<float> x((size_t) kRows * n, 0.5f);
        std::vector<uint16_t> w(n, 0x3f80), b(n, 0x0000);
        float *dx = nullptr, *dout = nullptr, *dper = nullptr;
        uint16_t *dw = nullptr, *db = nullptr;
        ck(cudaMalloc(&dx, x.size() * 4), "mb ln x");
        ck(cudaMalloc(&dw, w.size() * 2), "mb ln w");
        ck(cudaMalloc(&db, b.size() * 2), "mb ln b");
        ck(cudaMalloc(&dout, x.size() * 4), "mb ln out");
        ck(cudaMalloc(&dper, x.size() * 4), "mb ln per");
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "mb ln c x");
        ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "mb ln c w");
        ck(cudaMemcpy(db, b.data(), b.size() * 2, cudaMemcpyHostToDevice), "mb ln c b");
        const double tile_us = time_us([&] { layernorm_rows(dx, dw, db, n, kRows, kIdxEps, dout, nullptr); });
        const double per_us = time_us([&] {
            for (int r = 0; r < kRows; ++r)
                layernorm_vec(dx + (size_t) r * n, dw, db, n, kIdxEps, dper + (size_t) r * n, nullptr);
        });
        report("layernorm_rows", tile_us, 2.0 * kRows * n * 4 + 2.0 * n * 2, per_us);
        cudaFree(dx); cudaFree(dw); cudaFree(db); cudaFree(dout); cudaFree(dper);
    }
    // embed_rmsnorm2_rows at kH = 3072, kRows = 8, vocab 16 (embed_case geometry).
    {
        const int vocab = 16;
        std::vector<uint16_t> table((size_t) vocab * kH, 0x3f80), w_e(kH, 0x3f80), w_h(kH, 0x3f80);
        std::vector<int32_t> tok(kRows);
        for (int r = 0; r < kRows; ++r) tok[(size_t) r] = r % vocab;
        std::vector<float> hid((size_t) kRows * kH, 0.5f);
        uint16_t *dtable = nullptr, *dwe = nullptr, *dwh = nullptr;
        float *dhid = nullptr, *dcat = nullptr, *dper = nullptr, *dtmp = nullptr;
        ck(cudaMalloc(&dtable, table.size() * 2), "mb e table");
        ck(cudaMalloc(&dwe, w_e.size() * 2), "mb e we");
        ck(cudaMalloc(&dwh, w_h.size() * 2), "mb e wh");
        ck(cudaMalloc(&dhid, hid.size() * 4), "mb e hid");
        ck(cudaMalloc(&dcat, (size_t) kRows * 2 * kH * 4), "mb e cat");
        ck(cudaMalloc(&dper, (size_t) kRows * 2 * kH * 4), "mb e per");
        ck(cudaMalloc(&dtmp, (size_t) kH * 4), "mb e tmp");
        ck(cudaMemcpy(dtable, table.data(), table.size() * 2, cudaMemcpyHostToDevice), "mb e c table");
        ck(cudaMemcpy(dwe, w_e.data(), w_e.size() * 2, cudaMemcpyHostToDevice), "mb e c we");
        ck(cudaMemcpy(dwh, w_h.data(), w_h.size() * 2, cudaMemcpyHostToDevice), "mb e c wh");
        ck(cudaMemcpy(dhid, hid.data(), hid.size() * 4, cudaMemcpyHostToDevice), "mb e c hid");
        const double tile_us =
            time_us([&] { embed_rmsnorm2_rows(dtable, dhid, kH, kRows, kEps, dwe, dwh, dcat, nullptr); });
        const double per_us = time_us([&] {
            for (int r = 0; r < kRows; ++r) {
                embed_row(dtable, tok[(size_t) r], kH, dtmp, nullptr);
                rmsnorm_vec(dtmp, dwe, kH, kEps, dper + (size_t) r * 2 * kH, nullptr);
                rmsnorm_vec(dhid + (size_t) r * kH, dwh, kH, kEps, dper + (size_t) r * 2 * kH + kH, nullptr);
            }
        });
        const double bytes = (double) kRows * kH * 2 + (double) kRows * kH * 4 + 2.0 * kH * 2 +
                             (double) kRows * 2 * kH * 4;
        report("embed_rmsnorm2_rows", tile_us, bytes, per_us);
        cudaFree(dtable); cudaFree(dwe); cudaFree(dwh);
        cudaFree(dhid); cudaFree(dcat); cudaFree(dper); cudaFree(dtmp);
    }
    // store_sparse_kv_rows at hd = 256, kRows = 8, p0 = 3, max_ctx 32 (store_case geometry).
    {
        const int hd = 256, max_ctx = 32;
        std::vector<float> k((size_t) kRows * hd, 0.5f), v((size_t) kRows * hd, 0.5f);
        float *dk = nullptr, *dv = nullptr;
        uint16_t *dkc = nullptr, *dvc = nullptr;
        ck(cudaMalloc(&dk, k.size() * 4), "mb sk k");
        ck(cudaMalloc(&dv, v.size() * 4), "mb sk v");
        ck(cudaMalloc(&dkc, (size_t) max_ctx * hd * 2), "mb sk kc");
        ck(cudaMalloc(&dvc, (size_t) max_ctx * hd * 2), "mb sk vc");
        ck(cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice), "mb sk c k");
        ck(cudaMemcpy(dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "mb sk c v");
        const double tile_us = time_us([&] { store_sparse_kv_rows(dkc, dvc, 3, dk, dv, hd, kRows, nullptr); });
        const double per_us = time_us([&] {
            for (int r = 0; r < kRows; ++r)
                store_sparse_kv(dkc, dvc, 3 + r, dk + (size_t) r * hd, dv + (size_t) r * hd, hd, nullptr);
        });
        report("store_sparse_kv_rows", tile_us, (double) kRows * hd * (4 + 4 + 2 + 2), per_us);
        cudaFree(dk); cudaFree(dv); cudaFree(dkc); cudaFree(dvc);
    }
    // store_indexer_k_rows at hd = 128, kRows = 8, p0 = 2, max_ctx 32 (store_case geometry).
    {
        const int hd = 128, max_ctx = 32;
        std::vector<float> k((size_t) kRows * hd, 0.5f);
        float* dk = nullptr;
        uint16_t* dkc = nullptr;
        ck(cudaMalloc(&dk, k.size() * 4), "mb ik k");
        ck(cudaMalloc(&dkc, (size_t) max_ctx * hd * 2), "mb ik kc");
        ck(cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice), "mb ik c k");
        const double tile_us = time_us([&] { store_indexer_k_rows(dkc, 2, dk, hd, kRows, nullptr); });
        const double per_us = time_us([&] {
            for (int r = 0; r < kRows; ++r)
                store_indexer_k(dkc, 2 + r, dk + (size_t) r * hd, hd, nullptr);
        });
        report("store_indexer_k_rows", tile_us, (double) kRows * hd * (4 + 2), per_us);
        cudaFree(dk); cudaFree(dkc);
    }
}

}  // namespace

int main() {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev <= 0) {
        std::printf("skipped: no CUDA device\n");
        return 77;
    }
    std::mt19937 rng(4242);
    rmsnorm_case(rng);
    layernorm_case(rng);
    embed_case(rng);
    store_case(rng);
    std::printf("mtp history rows: rows vs per-row kernels bitwise; vs CPU double: max abs %.3e, max rel %.3e\n",
                err_abs, err_rel);
    check(err_abs < 1e-4 && err_rel < 1e-4, "the kernels match the double CPU reference");
    microbench();
    if (failures == 0) std::printf("mtp_history_rows_parity_test: ok\n");
    return failures == 0 ? 0 : 1;
}
