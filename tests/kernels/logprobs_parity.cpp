// tests/kernels/logprobs_parity.cpp - row_logprobs (halo/kernels/logprobs.hpp) against a double CPU reference.
//
// Random rows at the real head widths (Flash-Next 151,936; DeepSeek 129,280): normal rows, peaked rows, rows with ties
// and a masked (-inf) logit. The pick's log probability and each alternative's must be within 2e-6 of the reference
// and the ids exactly its order (larger first, ties to the lower id). A row's output must not depend on the batch width
// or its place in it: every row is also run alone and compared bit for bit. Then a microbench: us per call and GB/s
// over the bytes the rows hold (one pass: the chunks are read once into shared memory).
#include "halo/kernels/logprobs.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cfloat>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

using namespace halo::kernels;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)
#define CU(x)                                                                                       \
    do {                                                                                            \
        cudaError_t e_ = (x);                                                                       \
        if (e_ != cudaSuccess) { std::printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); return 1; } \
    } while (0)

uint64_t g_rng = 11;
uint64_t next_u64() {   // splitmix64
    uint64_t z = (g_rng += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
double unit() { return (double) (next_u64() >> 11) * (1.0 / 9007199254740992.0); }
float normal(float sd) { return (float) (sd * std::sqrt(-2.0 * std::log(unit() + 1e-300)) * std::cos(6.283185307179586 * unit())); }

struct Ref { double pick; std::vector<int> ids; std::vector<double> lps; };

Ref reference(const float* row, int n, int pick, int top) {
    double mx = -INFINITY, sum = 0;
    for (int i = 0; i < n; ++i) mx = std::max(mx, (double) row[i]);
    for (int i = 0; i < n; ++i) sum += std::exp((double) row[i] - mx);
    const double lse = mx + std::log(sum);
    std::vector<int> ord((size_t) n);
    std::iota(ord.begin(), ord.end(), 0);
    std::partial_sort(ord.begin(), ord.begin() + top, ord.end(), [&](int a, int b) {
        return row[a] > row[b] || (row[a] == row[b] && a < b);
    });
    Ref r;
    r.pick = (double) row[pick] - lse;
    for (int k = 0; k < top; ++k) { r.ids.push_back(ord[(size_t) k]); r.lps.push_back((double) row[ord[(size_t) k]] - lse); }
    return r;
}

int run_width(int n_vocab) {
    constexpr int R = 8;
    const int top = kLogprobMaxTop;
    std::vector<float> h((size_t) R * n_vocab);
    std::vector<int32_t> picks(R);
    for (int r = 0; r < R; ++r) {
        float* row = h.data() + (size_t) r * n_vocab;
        for (int i = 0; i < n_vocab; ++i) row[i] = normal(r % 2 ? 2.0f : 5.0f);
        if (r == 1) row[next_u64() % (uint64_t) n_vocab] = 40.0f;                                   // peaked
        if (r == 2) for (int k = 0; k < 40; ++k) row[next_u64() % (uint64_t) n_vocab] = 30.0f;     // ties at the top
        if (r == 3) row[17] = -INFINITY;                                                            // a masked logit
        picks[(size_t) r] = r == 3 ? 17 : (int32_t) (next_u64() % (uint64_t) n_vocab);
    }
    float* d_logits = nullptr;
    float* d_out = nullptr;
    float* d_scratch = nullptr;
    int32_t* d_picks = nullptr;
    CU(cudaMalloc((void**) &d_logits, h.size() * sizeof(float)));
    CU(cudaMalloc((void**) &d_out, (size_t) R * kLogprobStride * sizeof(float)));
    CU(cudaMalloc((void**) &d_picks, R * sizeof(int32_t)));
    CU(cudaMalloc((void**) &d_scratch, row_logprobs_scratch_floats(R, n_vocab) * sizeof(float)));
    CU(cudaMemcpy(d_logits, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_picks, picks.data(), R * sizeof(int32_t), cudaMemcpyHostToDevice));
    row_logprobs(d_logits, R, n_vocab, d_picks, top, d_out, d_scratch, nullptr);
    std::vector<float> out((size_t) R * kLogprobStride), alone((size_t) kLogprobStride);
    CU(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double max_abs = 0, max_rel = 0;
    for (int r = 0; r < R; ++r) {
        const float* o = out.data() + (size_t) r * kLogprobStride;
        const Ref ref = reference(h.data() + (size_t) r * n_vocab, n_vocab, picks[(size_t) r], top);
        if (std::isinf(ref.pick)) CHECK(std::isinf(o[0]) && o[0] < 0);
        else {
            max_abs = std::max(max_abs, std::fabs(o[0] - ref.pick));
            max_rel = std::max(max_rel, std::fabs(o[0] - ref.pick) / std::max(1e-12, std::fabs(ref.pick)));
        }
        for (int k = 0; k < top; ++k) {
            int32_t id = 0;
            std::memcpy(&id, &o[2 + 2 * k], sizeof id);
            CHECK(id == ref.ids[(size_t) k]);
            const double err = std::fabs(o[3 + 2 * k] - ref.lps[(size_t) k]);
            max_abs = std::max(max_abs, err);
            max_rel = std::max(max_rel, err / std::max(1e-12, std::fabs(ref.lps[(size_t) k])));
        }
        // the same row alone, at another place: the same bits
        row_logprobs(d_logits + (size_t) r * n_vocab, 1, n_vocab, d_picks + r, top, d_out, d_scratch, nullptr);
        CU(cudaMemcpy(alone.data(), d_out, alone.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(alone.data(), o, (size_t) (2 + 2 * top) * sizeof(float)) == 0);
    }
    CHECK(max_abs < 2e-6);
    std::printf("row_logprobs n_vocab=%d: vs the double reference max abs %.3g, max rel %.3g; ids exact; width-independent\n",
                n_vocab, max_abs, max_rel);

    // microbench: one decode window's rows
    for (int rows : {1, 3, 8})
        for (int t : {0, 5, 20}) {
            cudaEvent_t e0, e1;
            CU(cudaEventCreate(&e0));
            CU(cudaEventCreate(&e1));
            for (int i = 0; i < 5; ++i) row_logprobs(d_logits, rows, n_vocab, d_picks, t, d_out, d_scratch, nullptr);
            constexpr int N = 200;
            CU(cudaEventRecord(e0));
            for (int i = 0; i < N; ++i) row_logprobs(d_logits, rows, n_vocab, d_picks, t, d_out, d_scratch, nullptr);
            CU(cudaEventRecord(e1));
            CU(cudaEventSynchronize(e1));
            float ms = 0;
            CU(cudaEventElapsedTime(&ms, e0, e1));
            const double us = ms * 1000.0 / N;
            const double bytes = (double) rows * n_vocab * sizeof(float);
            std::printf("  rows %d top %2d: %7.1f us/call, %6.1f GB/s over %.1f MB read\n", rows, t, us, bytes / us / 1e3,
                        bytes / 1e6);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }
    cudaFree(d_logits);
    cudaFree(d_out);
    cudaFree(d_picks);
    cudaFree(d_scratch);
    return 0;
}

// ---- edge parity: ties, -inf, NaN, FLT_MAX, +inf; top 0..kLogprobMaxTop ----
double host_edge_lse(const float* row, int n_vocab) {
    const int nc = row_logprobs_chunks(n_vocab);
    std::vector<float> cmx((size_t) nc);
    std::vector<double> csum((size_t) nc);
    float mx = -FLT_MAX;
    for (int c = 0; c < nc; ++c) {
        const int lo = c * kLogprobChunk;
        const int hi = std::min(n_vocab, lo + kLogprobChunk);
        float m = -FLT_MAX;
        for (int i = lo; i < hi; ++i) m = std::fmax(m, row[i]);
        double s = 0.0;
        for (int i = lo; i < hi; ++i) s += (double) std::exp((float) (row[i] - m));
        cmx[(size_t) c] = m;
        csum[(size_t) c] = s;
        mx = std::fmax(mx, m);
    }
    double total = 0.0;
    for (int c = 0; c < nc; ++c)
        total += csum[(size_t) c] * std::exp((double) cmx[(size_t) c] - (double) mx);
    return (double) mx + std::log(total);
}

std::vector<int> host_edge_ids(const float* row, int n_vocab) {
    std::vector<int> ids;
    ids.reserve((size_t) n_vocab);
    for (int i = 0; i < n_vocab; ++i)
        if (row[i] <= FLT_MAX) ids.push_back(i);
    std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) {
        return row[a] > row[b] || (row[a] == row[b] && a < b);
    });
    return ids;
}

bool edge_near(float got, float want) {
    if (std::isnan(want)) return std::isnan(got);
    if (std::isinf(want)) return got == want;
    if (!std::isfinite(got)) return false;
    const double d = std::fabs((double) got - (double) want);
    return d <= 2e-6 || d <= 2e-6 * std::fabs((double) want);
}

void fill_edge_row(float* r, int nv, int kind, std::mt19937& rng) {
    std::normal_distribution<float> g(0.0f, 1.0f);
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (int i = 0; i < nv; ++i) r[i] = g(rng);
    auto at = [&](int i) -> float& { return r[i % nv]; };
    switch (kind) {
        case 0: break;
        case 1:
            for (int i = 0; i < nv; ++i) r[i] = std::round(r[i] * 2.0f) / 2.0f;
            if (nv > 3) { at(0) = at(nv / 2) = at(nv - 1) = 5.0f; }
            break;
        case 2: for (int i = 0; i < nv; ++i) r[i] = -inf; break;
        case 3: for (int i = 0; i < nv; ++i) r[i] = nan; break;
        case 4:
            for (int i = 0; i < nv; ++i) r[i] = -inf;
            for (int j = 0; j < 5 && j < nv; ++j) at((int) ((int64_t) j * nv / 5)) = (float) j;
            break;
        case 5:
            for (int i = 0; i < nv; ++i) r[i] = (i % 3 == 0) ? FLT_MAX : ((i % 3 == 1) ? -inf : nan);
            break;
        case 6: for (int i = 0; i < nv; ++i) r[i] = (i % 4 == 0) ? -FLT_MAX : ((i % 4 == 1) ? -inf : -FLT_MAX); break;
        case 7:
            for (int i = 0; i < nv; ++i) r[i] = (i % 5 == 0) ? inf : ((i % 5 == 1) ? -inf : (float) (i % 7));
            break;
        case 8: for (int i = 0; i < nv; ++i) r[i] = (i % 2) ? 0.0f : -0.0f; break;
        case 9:
            for (int i = 0; i < nv; ++i)
                r[i] = (i % 7 == 0) ? nan : ((i % 7 == 1) ? -inf : ((i % 7 == 2) ? 3.0f : (float) (i % 4)));
            if (nv > 10) at(nv - 1) = 3.0f;
            break;
        case 10:
            for (int i = 0; i < nv; ++i)
                r[i] = (i % 4 == 0) ? -inf : ((i % 4 == 1) ? 2.0f : ((i % 4 == 2) ? 2.0f : -inf));
            break;
        case 12:
            for (int i = 0; i < nv; ++i)
                r[i] = (i % 4 == 0) ? FLT_MAX : ((i % 4 == 1) ? -FLT_MAX : ((i % 4 == 2) ? -inf : -1.0f));
            break;
        default:
            for (int i = 0; i < nv; ++i) r[i] = (float) ((i * 17) % 5) - 2.0f;
            if (nv > 3) at(1) = at(nv - 1) = 1.5f;
            break;
    }
}

int edge_parity() {
    int bad = 0, checked = 0;
    const float inf = std::numeric_limits<float>::infinity();
    const int vocabs[] = {1, 2, 3, 4, 7, 17, 2047, 2048, 2049, 4096, 4097, 5000, 100003};
    const int T = 13;
    const uint32_t untouched = 0xA5A5A5A5u;
    for (int nv : vocabs) {
        std::mt19937 rng((unsigned) (7000 + nv));
        std::vector<float> h((size_t) T * (size_t) nv);
        for (int r = 0; r < T; ++r) fill_edge_row(h.data() + (size_t) r * nv, nv, r, rng);
        std::vector<int32_t> picks((size_t) T);
        for (int r = 0; r < T; ++r)
            picks[(size_t) r] = r == 5 ? -1 : (r == 6 ? nv + 3 : (int32_t) ((r * 37 + 3) % nv));
        std::vector<double> lse((size_t) T);
        std::vector<std::vector<int>> ids((size_t) T);
        for (int r = 0; r < T; ++r) {
            const float* row = h.data() + (size_t) r * nv;
            lse[(size_t) r] = host_edge_lse(row, nv);
            ids[(size_t) r] = host_edge_ids(row, nv);
        }
        float *d_l = nullptr, *d_out = nullptr, *d_one = nullptr, *d_scratch = nullptr;
        int32_t* d_picks = nullptr;
        const size_t outf = (size_t) T * (size_t) kLogprobStride;
        CU(cudaMalloc((void**) &d_l, h.size() * sizeof(float)));
        CU(cudaMalloc((void**) &d_picks, picks.size() * sizeof(int32_t)));
        CU(cudaMalloc((void**) &d_out, outf * sizeof(float)));
        CU(cudaMalloc((void**) &d_one, (size_t) kLogprobStride * sizeof(float)));
        CU(cudaMalloc((void**) &d_scratch, row_logprobs_scratch_floats(T, nv) * sizeof(float)));
        CU(cudaMemcpy(d_l, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_picks, picks.data(), picks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        std::vector<float> out(outf), one((size_t) kLogprobStride);
        for (int top = 0; top <= kLogprobMaxTop; ++top) {
            CU(cudaMemset(d_out, 0xA5, outf * sizeof(float)));
            row_logprobs(d_l, T, nv, d_picks, top, d_out, d_scratch, nullptr);
            CU(cudaMemcpy(out.data(), d_out, outf * sizeof(float), cudaMemcpyDeviceToHost));
            for (int r = 0; r < T; ++r) {
                const float* row = h.data() + (size_t) r * nv;
                const float* o = out.data() + (size_t) r * kLogprobStride;
                const int32_t pick = picks[(size_t) r];
                const double l = lse[(size_t) r];
                const float want0 = pick >= 0 && pick < nv ? (float) ((double) row[pick] - l) : -inf;
                const float want1 = (float) l;
                const int nvalid = std::min<int>(top, (int) ids[(size_t) r].size());
                bool ok = edge_near(o[0], want0) && edge_near(o[1], want1);
                for (int j = 0; j < top && ok; ++j) {
                    int32_t gid = 0;
                    std::memcpy(&gid, &o[2 + 2 * j], 4);
                    const int32_t wid = j < nvalid ? (int32_t) ids[(size_t) r][(size_t) j] : -1;
                    if (gid != wid) { ok = false; break; }
                    if (j < nvalid) {
                        const float wlp = (float) ((double) row[wid] - l);
                        if (!edge_near(o[3 + 2 * j], wlp)) ok = false;
                    } else if (!(o[3 + 2 * j] == -inf)) {
                        ok = false;
                    }
                }
                for (int j = top; j < kLogprobMaxTop && ok; ++j)
                    for (int k = 0; k < 2; ++k) {
                        uint32_t bits = 0;
                        std::memcpy(&bits, &o[2 + 2 * j + k], 4);
                        if (bits != untouched) ok = false;
                    }
                ++checked;
                if (!ok) {
                    ++bad;
                    int32_t got0 = -1;
                    if (top > 0) std::memcpy(&got0, &o[2], 4);
                    if (bad <= 8)
                        std::printf("  EDGE FAIL nv=%d row=%d top=%d: want lp %.6g lse %.6g id0 %d; got lp %.6g lse %.6g id0 %d\n",
                                    nv, r, top, (double) want0, (double) want1,
                                    top > 0 && nvalid > 0 ? ids[(size_t) r][0] : -1, (double) o[0], (double) o[1], got0);
                }
            }
            if (top == 0 || top == 5 || top == kLogprobMaxTop) {
                for (int r = 0; r < T; ++r) {
                    CU(cudaMemset(d_one, 0xA5, (size_t) kLogprobStride * sizeof(float)));
                    row_logprobs(d_l + (size_t) r * nv, 1, nv, d_picks + r, top, d_one, d_scratch, nullptr);
                    CU(cudaMemcpy(one.data(), d_one, (size_t) kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost));
                    if (std::memcmp(one.data(), out.data() + (size_t) r * kLogprobStride,
                                    (size_t) kLogprobStride * sizeof(float)) != 0) {
                        ++bad;
                        if (bad <= 8) std::printf("  EDGE ROW-ALONE differs nv=%d row=%d top=%d\n", nv, r, top);
                    }
                }
            }
        }
        cudaFree(d_l);
        cudaFree(d_picks);
        cudaFree(d_out);
        cudaFree(d_one);
        cudaFree(d_scratch);
    }
    std::printf("  edge parity (ties/-inf/NaN/FLT_MAX/+inf, top 0..%d): %d rows checked, %d mismatches\n",
                kLogprobMaxTop, checked, bad);
    return bad;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) { std::printf("logprobs_parity: no GPU, skipped\n"); return 0; }
    if (run_width(151936) || run_width(129280)) return 1;
    g_fail += edge_parity();
    if (g_fail) { std::printf("%d failures\n", g_fail); return 1; }
    std::printf("logprobs_parity: ok\n");
    return 0;
}
