// tests/kernels/draft_draw_parity.cpp - the drawn draft's kernel (draft_draw.cu) against its CPU rule.
//
//   1. random lists (up to 64 entries, masked rows, ties, scores that are not finite): q's ids equal the CPU rule's,
//      q's weights within 2 ulp of them (the device's double exp may differ from the host's in the last bit), and the
//      draft is the CPU rule's draw from the device's own q at the uniform the kernel reports;
//   2. one list drawn at 60000 counters on the draft stream: a chi-square of the drafts against q / sum(q);
//   3. an empty list leaves the argmax in place and q the point mass on it.
// Exit 77 without a GPU.
#include "halo/kernels/draft_draw.hpp"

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

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::printf("%s: %s\n", w, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Dev {
    int32_t *rows, *n, *map, *out, *qi;
    float *sc, *qp, *u;
    k::DraftDrawParams* par;
};

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("draft_draw_parity: no GPU\n");
        return 77;
    }
    Dev d{};
    ck(cudaMalloc(&d.rows, 64 * 4), "rows"); ck(cudaMalloc(&d.n, 4), "n"); ck(cudaMalloc(&d.map, 256 * 4), "map");
    ck(cudaMalloc(&d.out, 4), "out"); ck(cudaMalloc(&d.qi, k::kDraftQ * 4), "qi"); ck(cudaMalloc(&d.sc, 64 * 4), "sc");
    ck(cudaMalloc(&d.qp, k::kDraftQ * 4), "qp"); ck(cudaMalloc(&d.u, 4), "u"); ck(cudaMalloc(&d.par, sizeof(k::DraftDrawParams)), "par");
    k::DraftDrawArgs a;
    a.rows = d.rows; a.scores = d.sc; a.n_rows = d.n; a.map = d.map; a.params = d.par; a.out_id = d.out;
    a.q_ids = d.qi; a.q_p = d.qp; a.u_out = d.u;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<int32_t> map(256);
    for (int r = 0; r < 256; ++r) map[(size_t) r] = r % 11 == 5 ? -1 : 1000 + 3 * r;
    ck(cudaMemcpy(d.map, map.data(), 256 * 4, cudaMemcpyHostToDevice), "map up");
    int fail = 0;
    // 1. random lists
    int id_bad = 0, w_bad = 0, draw_bad = 0, lists = 0;
    for (int c = 0; c < 2000; ++c) {
        const int n = 1 + (int) (rng() % 64);
        std::vector<int32_t> rows((size_t) n);
        std::vector<float> sc((size_t) n);
        std::vector<int32_t> perm(256);
        for (int i = 0; i < 256; ++i) perm[(size_t) i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int i = 0; i < n; ++i) {
            rows[(size_t) i] = rng() % 12 == 0 ? -1 : perm[(size_t) i];
            sc[(size_t) i] = rng() % 20 == 0 ? -INFINITY : std::round(nd(rng) * 4.0f) / 4.0f;
        }
        k::DraftDrawParams p;
        p.seed = 0x1234567ull + (uint64_t) c;
        p.counter = 1000ull * (uint64_t) c;
        p.temperature = 0.3f + 0.01f * (float) (rng() % 120);
        a.step = (int) (rng() % 8);
        const int32_t sentinel = -77;
        ck(cudaMemcpy(d.rows, rows.data(), (size_t) n * 4, cudaMemcpyHostToDevice), "rows up");
        ck(cudaMemcpy(d.sc, sc.data(), (size_t) n * 4, cudaMemcpyHostToDevice), "sc up");
        ck(cudaMemcpy(d.n, &n, 4, cudaMemcpyHostToDevice), "n up");
        ck(cudaMemcpy(d.par, &p, sizeof p, cudaMemcpyHostToDevice), "par up");
        ck(cudaMemcpy(d.out, &sentinel, 4, cudaMemcpyHostToDevice), "out up");
        k::draft_draw(a, nullptr);
        ck(cudaDeviceSynchronize(), "draw");
        int32_t out = 0, qi[k::kDraftQ];
        float qp[k::kDraftQ], u = 0;
        ck(cudaMemcpy(&out, d.out, 4, cudaMemcpyDeviceToHost), "out");
        ck(cudaMemcpy(qi, d.qi, sizeof qi, cudaMemcpyDeviceToHost), "qi");
        ck(cudaMemcpy(qp, d.qp, sizeof qp, cudaMemcpyDeviceToHost), "qp");
        ck(cudaMemcpy(&u, d.u, 4, cudaMemcpyDeviceToHost), "u");
        int32_t hqi[k::kDraftQ];
        float hqp[k::kDraftQ];
        const int hid = k::draft_q_draw(n, rows.data(), [&](int i) { return sc[(size_t) i]; }, map.data(), p.temperature,
                                        u, hqi, hqp);
        if (hid < 0) { id_bad += out != sentinel || qi[0] != sentinel || qp[0] != 1.0f; continue; }
        ++lists;
        for (int j = 0; j < k::kDraftQ; ++j) {
            id_bad += qi[j] != hqi[j];
            const float ulp = std::nextafter(std::fabs(hqp[j]), INFINITY) - std::fabs(hqp[j]);
            w_bad += std::fabs(qp[j] - hqp[j]) > 2.0f * ulp;
        }
        // the draw from the device's own q at the device's uniform
        double mass = 0, cum = 0;
        for (int j = 0; j < k::kDraftQ; ++j) mass += (double) qp[j];
        int want = qi[0];
        for (int j = 0; j < k::kDraftQ; ++j) {
            cum += (double) qp[j];
            if ((double) u * mass < cum) { want = qi[j]; break; }
        }
        draw_bad += out != want;
    }
    std::printf("draft_draw: %d lists: %d ids differ from the CPU rule, %d weights beyond 2 ulp, %d draws differ\n", lists,
                id_bad, w_bad, draw_bad);
    if (id_bad || w_bad || draw_bad) fail = 1;
    // 2. one list, many counters
    {
        const int n = 30;
        std::vector<int32_t> rows((size_t) n);
        std::vector<float> sc((size_t) n);
        for (int i = 0; i < n; ++i) { rows[(size_t) i] = 2 * i; sc[(size_t) i] = 0.25f * (float) (i % 9) - 0.1f * (float) i; }
        ck(cudaMemcpy(d.rows, rows.data(), (size_t) n * 4, cudaMemcpyHostToDevice), "rows up");
        ck(cudaMemcpy(d.sc, sc.data(), (size_t) n * 4, cudaMemcpyHostToDevice), "sc up");
        ck(cudaMemcpy(d.n, &n, 4, cudaMemcpyHostToDevice), "n up");
        a.u_out = nullptr;
        a.step = 3;
        const int draws = 60000;
        std::vector<double> hist(k::kDraftQ, 0.0);
        int32_t qi[k::kDraftQ];
        float qp[k::kDraftQ];
        for (int c = 0; c < draws; ++c) {
            k::DraftDrawParams p;
            p.seed = 99;
            p.counter = (uint64_t) c * 64;
            p.temperature = 0.8f;
            ck(cudaMemcpy(d.par, &p, sizeof p, cudaMemcpyHostToDevice), "par up");
            k::draft_draw(a, nullptr);
            int32_t out = 0;
            ck(cudaMemcpy(&out, d.out, 4, cudaMemcpyDeviceToHost), "out");
            if (c == 0) {
                ck(cudaMemcpy(qi, d.qi, sizeof qi, cudaMemcpyDeviceToHost), "qi");
                ck(cudaMemcpy(qp, d.qp, sizeof qp, cudaMemcpyDeviceToHost), "qp");
            }
            for (int j = 0; j < k::kDraftQ; ++j)
                if (qi[j] == out) { hist[(size_t) j] += 1; break; }
        }
        double mass = 0, x = 0;
        int df = -1;
        for (int j = 0; j < k::kDraftQ; ++j) mass += (double) qp[j];
        for (int j = 0; j < k::kDraftQ; ++j) {
            const double e = draws * (double) qp[j] / mass;
            if (e <= 0) continue;
            x += (hist[(size_t) j] - e) * (hist[(size_t) j] - e) / e;
            ++df;
        }
        const double h = 2.0 / (9.0 * df), lim = df * std::pow(1.0 - h + 3.719 * std::sqrt(h), 3.0);   // p = 1e-4
        std::printf("draft_draw: %d draws of one list: chi-square %.1f (df %d, p = 1e-4 at %.1f)\n", draws, x, df, lim);
        if (!(x < lim)) fail = 1;
        a.u_out = d.u;
    }
    // 3. an empty list
    {
        const int n = 3;
        const int32_t rows[3] = {-1, 5, 16};   // map[5] and map[16] are -1
        const int32_t argmax = 4242;
        ck(cudaMemcpy(d.rows, rows, sizeof rows, cudaMemcpyHostToDevice), "rows up");
        ck(cudaMemcpy(d.n, &n, 4, cudaMemcpyHostToDevice), "n up");
        ck(cudaMemcpy(d.out, &argmax, 4, cudaMemcpyHostToDevice), "out up");
        k::draft_draw(a, nullptr);
        int32_t out = 0, qi[k::kDraftQ];
        float qp[k::kDraftQ];
        ck(cudaMemcpy(&out, d.out, 4, cudaMemcpyDeviceToHost), "out");
        ck(cudaMemcpy(qi, d.qi, sizeof qi, cudaMemcpyDeviceToHost), "qi");
        ck(cudaMemcpy(qp, d.qp, sizeof qp, cudaMemcpyDeviceToHost), "qp");
        const bool ok = out == argmax && qi[0] == argmax && qp[0] == 1.0f && qi[1] == -1 && qp[1] == 0.0f;
        std::printf("draft_draw: an empty list keeps the argmax with q its point mass: %s\n", ok ? "yes" : "NO");
        if (!ok) fail = 1;
    }
    std::printf("%s\n", fail ? "FAIL" : "PASS");
    return fail;
}
