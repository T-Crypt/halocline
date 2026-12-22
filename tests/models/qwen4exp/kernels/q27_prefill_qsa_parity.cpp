// tests/models/qwen4exp/kernels/q27_prefill_qsa_parity.cpp - the Q27 prompt-path QSA layer at n_embd 5120 with
// 4 KV heads (24 query heads, group 6): BF16 Q/K/V projections, K norm+RoPE, KV append, QSA prompt attention and
// the attention gate against a float64 CPU reference.  The final section runs the 16 x 256 indexer with the same
// 24 / 4 heads through the prefill and decode chains (T = 1 and T = 4).  Exits 77 without a CUDA device.
#include "halo/kernels/bf16_bits.hpp"
#include "halo/kernels/bf16_proj.hpp"
#include "halo/models/qwen4exp/kernels/dims.hpp"
#include "halo/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "halo/models/qwen4exp/kernels/qsa.hpp"
#include "halo/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "halo/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "halo/models/qwen4exp/kernels/qsa_select.hpp"
#include "halo/models/qwen4exp/prefill/kernels.hpp"
#include "models/qwen4exp/prefill/common.hpp"
#include "qsa_indexer_ref.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = halo::kernels;
namespace p = halo::prefill;

namespace {
constexpr int N = 5120, NKV = 4, NH = 24, HD = 256, QD = NH * HD, G = NH / NKV;
constexpr int T = 2, PS = 4, PAGES = 1;
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
template <typename T> void up(T* d, const std::vector<T>& h) {
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up");
    ck(cudaDeviceSynchronize(), "up sync");
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    ck(cudaDeviceSynchronize(), "down sync");
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
double bf16f(uint16_t b) { return (double) k::f32_from_bf16(b); }
double h2f(uint16_t h) { return (double) __half2float(__ushort_as_half(h)); }

uint32_t lcg = 0x51a7u;
float nextf(float span) {
    lcg = lcg * 1664525u + 1013904223u;
    return ((float) (int) (lcg >> 16) - 32768.0f) * span;
}
void fill_bf16(std::vector<uint16_t>& w, size_t n, float span) {
    w.resize(n);
    for (auto& v : w) v = k::bf16_from_f32(nextf(span));
}
double rel_l1(const std::vector<float>& got, const std::vector<double>& want, double* max_rel = nullptr) {
    double num = 0, mag = 0, worst = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(want[i])) return 1e300;
        const double e = std::fabs((double) got[i] - want[i]);
        num += e; mag += std::fabs(want[i]);
        worst = std::max(worst, e / (std::fabs(want[i]) > 1e-8 ? std::fabs(want[i]) : 1e-8));
    }
    if (max_rel) *max_rel = worst;
    return num / (mag > 1e-30 ? mag : 1e-30);
}
std::vector<double> matvec(const std::vector<uint16_t>& w, const std::vector<float>& x, int out, int in, int t) {
    std::vector<double> y((size_t) out);
    const float* xr = x.data() + (size_t) t * in;
    for (int r = 0; r < out; ++r) {
        const uint16_t* wr = w.data() + (size_t) r * in;
        double a = 0;
        for (int i = 0; i < in; ++i) a += bf16f(wr[i]) * (double) xr[i];
        y[(size_t) r] = a;
    }
    return y;
}
void rms(std::vector<double>& x, const std::vector<float>& g, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        double* row = x.data() + (size_t) r * cols;
        double ss = 0;
        for (int i = 0; i < cols; ++i) ss += row[i] * row[i];
        const double s = 1.0 / std::sqrt(ss / cols + 1e-6);
        for (int i = 0; i < cols; ++i) row[i] = s * row[i] * (double) g[(size_t) i];
    }
}
void rope_row(double* row, int dim, int rot, int pos) {
    const double theta_scale = std::pow(1e7, -2.0 / 64.0);
    for (int pair = 0; pair < rot / 2; ++pair) {
        const double theta = (double) pos * std::pow(theta_scale, (double) pair);
        const double c = std::cos(theta), s = std::sin(theta);
        const double a = row[pair], b = row[pair + rot / 2];
        row[pair] = a * c - b * s;
        row[pair + rot / 2] = a * s + b * c;
    }
    (void) dim;
}
void proj_tokens(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok, void* st) {
    for (int t0 = 0; t0 < n_tok; t0 += 8) {
        const int nb = std::min(8, n_tok - t0);
        k::bf16_proj(w, x + (size_t) t0 * n_in, y + (size_t) t0 * n_out, n_in, n_out, nb, st);
    }
}
bool attention_matches(const float* got, const std::vector<double>& want, double* out_rel, double* out_worst) {
    double d = 0, m = 0, worst = 0, max_ref = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(want[i])) {
            if (out_rel) *out_rel = 1e300;
            if (out_worst) *out_worst = 1e300;
            return false;
        }
        const double e = std::fabs((double) got[i] - want[i]);
        d += e; m += std::fabs(want[i]);
        worst = std::max(worst, e);
        max_ref = std::max(max_ref, std::fabs(want[i]));
    }
    const double rel = d / (m > 1e-30 ? m : 1e-30);
    if (out_rel) *out_rel = rel;
    if (out_worst) *out_worst = worst / std::max(max_ref, 1e-6);
    return std::isfinite(rel) && rel < 2e-3 && worst <= 5e-3 * std::max(max_ref, 1e-6);
}
double score_max_rel(const float* got, const double* want, int n) {
    double worst = 0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(want[i])) return 1e300;
        worst = std::max(worst, std::fabs((double) got[i] - want[i]) / std::max(1.0, std::fabs(want[i])));
    }
    return worst;
}
// One indexer key from a 4-cell mean: RMS norm with `gamma`, then the NEOX rotation at `pos`.
void indexer_key_ref(const std::vector<double>& mean, const std::vector<float>& gamma, int dim, int pos,
                     std::vector<double>& out) {
    double ss = 0;
    for (int d = 0; d < dim; ++d) ss += mean[(size_t) d] * mean[(size_t) d];
    const double scale = 1.0 / std::sqrt(ss / dim + 1e-6);
    out.resize((size_t) dim);
    for (int d = 0; d < dim; ++d) out[(size_t) d] = scale * mean[(size_t) d] * (double) gamma[(size_t) d];
    rope_row(out.data(), dim, 64, pos);
}

// The 16 x 256 indexer with 24 query heads and 4 KV heads at n_embd 5120: projections at 5120, batch and per-token
// indexer appends, block scores and selection, prefill prompt attention and decode attention (T = 1 and T = 4),
// each against the fp64 CPU reference, with negative controls on the head count and the head mapping.
void indexer_16x256_case(const std::vector<uint16_t>& wq, const std::vector<uint16_t>& wk,
                         const std::vector<uint16_t>& wv, const uint16_t* dqw, const uint16_t* dkw,
                         const uint16_t* dvw, const std::vector<float>& qn, const std::vector<float>& kn,
                         cudaStream_t st) {
    constexpr int TQ = 12, TOPK = 4, IQ = 16, IDW = 256, MAXC = 32, TP = 3;
    k::QsaShapes s = k::qsa_real_shapes();
    s.n_head = NH; s.n_head_kv = NKV; s.head_dim = HD;
    s.idx_n_head = IQ; s.idx_dim = IDW; s.idx_top_k = TOPK;
    const int max_blocks = MAXC / (int) s.idx_block + 2;
    const int cap = (int) k::qsa_selection_width(k::kTopkMaxCells, s);

    std::vector<uint16_t> w_ik, w_iq;
    fill_bf16(w_ik, (size_t) IDW * N, 3e-4f);
    fill_bf16(w_iq, (size_t) (IQ * IDW) * N, 3e-4f);
    std::vector<float> wikn((size_t) IDW), wiqn((size_t) IDW), xq((size_t) TQ * N);
    for (auto& v : wikn) v = 1.0f + nextf(0.1f);
    for (auto& v : wiqn) v = 1.0f + nextf(0.1f);
    for (auto& v : xq) v = nextf(4e-4f);
    std::vector<int32_t> table_h(TP);
    table_h[0] = 2; table_h[1] = 0; table_h[2] = 1;

    uint16_t *dwik = dalloc<uint16_t>((size_t) IDW * N), *dwiq = dalloc<uint16_t>((size_t) (IQ * IDW) * N);
    float *dxq = dalloc<float>((size_t) TQ * N), *dqk = dalloc<float>((size_t) TQ * IDW);
    float *dqq = dalloc<float>((size_t) TQ * IQ * IDW), *dqidx = dalloc<float>((size_t) TQ * IQ * IDW);
    float *dqfull = dalloc<float>((size_t) TQ * 2 * QD), *dkcur = dalloc<float>((size_t) TQ * NKV * HD);
    float *dvcur = dalloc<float>((size_t) TQ * NKV * HD), *dqcur = dalloc<float>((size_t) TQ * QD);
    float *dk_n = dalloc<float>((size_t) HD), *dq_n = dalloc<float>((size_t) HD);
    float *dwikn = dalloc<float>((size_t) IDW), *dwiqn = dalloc<float>((size_t) IDW);
    uint16_t *dkpool = dalloc<uint16_t>((size_t) TP * NKV * PS * HD), *dvpool = dalloc<uint16_t>((size_t) TP * NKV * PS * HD);
    int32_t *dtable = dalloc<int32_t>((size_t) TP), *dpos = dalloc<int32_t>((size_t) TQ);
    int32_t *dsteps = dalloc<int32_t>((size_t) TQ * k::kStepCount);
    float *tailP = dalloc<float>((size_t) (s.idx_block - 1) * IDW), *deadP = dalloc<float>((size_t) IDW);
    float *pooledP = dalloc<float>((size_t) max_blocks * IDW);
    int32_t *bposP = dalloc<int32_t>(1);
    float *tailD = dalloc<float>((size_t) (s.idx_block - 1) * IDW), *deadD = dalloc<float>((size_t) IDW);
    float *pooledD = dalloc<float>((size_t) max_blocks * IDW);
    int32_t *bposD = dalloc<int32_t>(1);
    float *d_scoresP = dalloc<float>((size_t) TQ * max_blocks), *d_scores1 = dalloc<float>(max_blocks);
    float *d_scores4 = dalloc<float>((size_t) 4 * max_blocks);
    int32_t *d_idsP = dalloc<int32_t>((size_t) TQ * cap), *d_ids1 = dalloc<int32_t>(cap);
    int32_t *d_ids4 = dalloc<int32_t>((size_t) 4 * cap);
    float *d_attnP = dalloc<float>((size_t) TQ * QD), *d_attn1 = dalloc<float>(QD);
    float *d_attn4 = dalloc<float>((size_t) 4 * QD);
    const uint64_t scratch_n = k::qsa_decode_attn_scratch_floats(cap, s);
    float *d_scratch1 = dalloc<float>((size_t) scratch_n), *d_scratch4 = dalloc<float>((size_t) (4 * scratch_n));

    up(dwik, w_ik); up(dwiq, w_iq); up(dwikn, wikn); up(dwiqn, wiqn); up(dxq, xq);
    up(dtable, table_h); up(dk_n, kn); up(dq_n, qn);
    std::vector<int32_t> pos_h((size_t) TQ), steps_h((size_t) TQ * k::kStepCount, 0);
    for (int t = 0; t < TQ; ++t) {
        pos_h[(size_t) t] = t;
        k::qsa_step_fill(steps_h.data() + (size_t) t * k::kStepCount, t, s);
    }
    up(dpos, pos_h); up(dsteps, steps_h);

    proj_tokens(dwik, dxq, dqk, N, IDW, TQ, st);
    proj_tokens(dwiq, dxq, dqq, N, IQ * IDW, TQ, st);
    proj_tokens(dqw, dxq, dqfull, N, 2 * QD, TQ, st);
    proj_tokens(dkw, dxq, dkcur, N, NKV * HD, TQ, st);
    proj_tokens(dvw, dxq, dvcur, N, NKV * HD, TQ, st);
    ck(cudaMemcpyAsync(dqidx, dqq, (size_t) TQ * IQ * IDW * 4, cudaMemcpyDeviceToDevice, st), "copy q_idx");
    p::rms_rows(dqidx, dwiqn, TQ * IQ, IDW, IDW, 1e-6f, st);
    p::rope(dqidx, TQ, IQ, IDW, IQ * IDW, 0, k::RopeScaling{}, st);
    k::QsaIndexerBuffers ibP{tailP, deadP, pooledP, bposP};
    k::native_qsa_indexer_append_batch(dqk, TQ, 0, 0, dwikn, 1e-6f, ibP, s, MAXC, k::RopeScaling{}, st);
    k::QsaIndexerBuffers ibD{tailD, deadD, pooledD, bposD};
    for (int t = 0; t < TQ; ++t)
        k::native_qsa_indexer_append(dqk + (size_t) t * IDW, dpos + t, 0, dwikn, 1e-6f, ibD, s, MAXC,
                                     k::RopeScaling{}, st);
    p::rms_rows(dkcur, dk_n, TQ * NKV, HD, HD, 1e-6f, st);
    p::rope(dkcur, TQ, NKV, HD, NKV * HD, 0, k::RopeScaling{}, st);
    p::kv_append(dkcur, dvcur, TQ, 0, dtable, PS, NKV, HD, dkpool, dvpool, nullptr, nullptr, nullptr, nullptr, st);
    p::split_q(dqfull, dqcur, TQ, st);
    p::rms_rows(dqcur, dq_n, TQ * NH, HD, HD, 1e-6f, st);
    p::rope(dqcur, TQ, NH, HD, QD, 0, k::RopeScaling{}, st);
    k::qsa_block_scores(pooledP, deadP, dqidx, dsteps, TQ, max_blocks, s, d_scoresP, st, -1, false);
    k::qsa_block_topk(d_scoresP, dsteps, TQ, max_blocks, cap, s, d_idsP, st, -1);
    const int t1 = TQ - 1, t4 = TQ - 4;
    k::qsa_block_scores(pooledP, deadP, dqidx + (size_t) t1 * IQ * IDW, dsteps + t1 * k::kStepCount, 1, max_blocks,
                        s, d_scores1, st, -1, false);
    k::qsa_block_topk(d_scores1, dsteps + t1 * k::kStepCount, 1, max_blocks, cap, s, d_ids1, st, -1);
    k::qsa_block_scores(pooledP, deadP, dqidx + (size_t) t4 * IQ * IDW, dsteps + t4 * k::kStepCount, 4, max_blocks,
                        s, d_scores4, st, -1, false);
    k::qsa_block_topk(d_scores4, dsteps + t4 * k::kStepCount, 4, max_blocks, cap, s, d_ids4, st, -1);
    k::QsaAttnPools pools;
    pools.k_pool = dkpool; pools.v_pool = dvpool; pools.page_table = dtable;
    const bool prompt_ok = k::qsa_prompt_attn_batch(dqcur, pools, d_idsP, dsteps, cap, s, d_attnP, TQ, st);
    k::qsa_decode_attn_step(dqcur + (size_t) t1 * QD, pools, d_ids1, dsteps + t1 * k::kStepCount, cap, s, d_scratch1,
                            d_attn1, st);
    k::qsa_decode_attn_batch(dqcur + (size_t) t4 * QD, pools, d_ids4, dsteps + t4 * k::kStepCount, cap, s,
                             d_scratch4, d_attn4, 4, st);
    ck(cudaStreamSynchronize(st), "q27 indexer chain sync");

    const auto raw_k = down(dqk, (size_t) TQ * IDW), raw_q = down(dqq, (size_t) TQ * IQ * IDW);
    const auto qidx_gpu = down(dqidx, (size_t) TQ * IQ * IDW);
    const auto tP = down(tailP, (size_t) (s.idx_block - 1) * IDW), dP = down(deadP, (size_t) IDW);
    const auto pP = down(pooledP, (size_t) max_blocks * IDW);
    const auto bP = down(bposP, 1);
    const auto tD = down(tailD, (size_t) (s.idx_block - 1) * IDW), dD = down(deadD, (size_t) IDW);
    const auto pD = down(pooledD, (size_t) max_blocks * IDW);
    const auto bD = down(bposD, 1);
    const auto idsP = down(d_idsP, (size_t) TQ * cap);
    const auto scoresP = down(d_scoresP, (size_t) TQ * max_blocks);
    const auto ids1 = down(d_ids1, cap);
    const auto scores1 = down(d_scores1, max_blocks);
    const auto ids4 = down(d_ids4, (size_t) 4 * cap);
    const auto scores4 = down(d_scores4, (size_t) 4 * max_blocks);
    const auto attnP = down(d_attnP, (size_t) TQ * QD);
    const auto attn1 = down(d_attn1, QD);
    const auto attn4 = down(d_attn4, (size_t) 4 * QD);

    check(tP == tD && dP == dD && pP == pD && bP == bD,
          "16x256 indexer decode and prefill appends leave bitwise equal states");

    {
        std::vector<double> want_k((size_t) TQ * IDW), want_q((size_t) TQ * IQ * IDW);
        for (int t = 0; t < TQ; ++t) {
            const auto yk = matvec(w_ik, xq, IDW, N, t);
            std::copy(yk.begin(), yk.end(), want_k.begin() + (size_t) t * IDW);
            const auto yq = matvec(w_iq, xq, IQ * IDW, N, t);
            std::copy(yq.begin(), yq.end(), want_q.begin() + (size_t) t * IQ * IDW);
        }
        double wk = 0, wq2 = 0;
        const double rel_k = rel_l1(raw_k, want_k, &wk), rel_q = rel_l1(raw_q, want_q, &wq2);
        const bool ok = std::isfinite(rel_k) && rel_k < 2e-3 && std::isfinite(rel_q) && rel_q < 2e-3;
        std::printf("  indexer k_proj 5120 -> 256: rel L1 %.3e (worst %.3e); q_proj 5120 -> 4096: rel L1 %.3e (worst %.3e)  %s\n",
                    rel_k, wk, rel_q, wq2, ok ? "PASS" : "FAIL");
        check(ok, "Q27 5120 indexer k_proj and q_proj match the float64 reference");
    }
    {
        std::vector<double> ref((size_t) TQ * IQ * IDW);
        for (int t = 0; t < TQ; ++t)
            for (int h = 0; h < IQ; ++h) {
                const float* rq = raw_q.data() + ((size_t) t * IQ + h) * IDW;
                double* rr = ref.data() + ((size_t) t * IQ + h) * IDW;
                double ss = 0;
                for (int d = 0; d < IDW; ++d) { rr[d] = (double) rq[d]; ss += rr[d] * rr[d]; }
                const double sc = 1.0 / std::sqrt(ss / IDW + 1e-6);
                for (int d = 0; d < IDW; ++d) rr[d] = sc * rr[d] * (double) wiqn[(size_t) d];
                rope_row(rr, IDW, 64, t);
            }
        double worst = 0;
        const double rel = rel_l1(qidx_gpu, ref, &worst);
        const bool ok = std::isfinite(rel) && rel < 1e-4;
        std::printf("  indexer query norm+RoPE vs float64: rel L1 %.3e (worst %.3e)  %s\n", rel, worst, ok ? "PASS" : "FAIL");
        check(ok, "Q27 5120 16x256 indexer query norm and RoPE match the float64 reference");
    }
    const int n_bid = TQ / (int) s.idx_block;
    {
        std::vector<double> inc0((size_t) IDW);
        for (int d = 0; d < IDW; ++d)
            inc0[(size_t) d] = (double) __half2float(__float2half((float) raw_k[(size_t) d]));
        std::vector<double> dead_ref;
        indexer_key_ref(inc0, wikn, IDW, 0, dead_ref);
        std::vector<double> pooled_ref((size_t) (n_bid + 1) * IDW, 0.0), mean((size_t) IDW), key;
        for (int b = 0; b < n_bid; ++b) {
            for (int d = 0; d < IDW; ++d) {
                double sum = 0;
                for (int j = 0; j < 4; ++j)
                    sum += (double) __half2float(__float2half((float) raw_k[((size_t) (b * 4 + j) * IDW + d)]));
                mean[(size_t) d] = 0.25 * sum;
            }
            indexer_key_ref(mean, wikn, IDW, b * 4, key);
            std::copy(key.begin(), key.end(), pooled_ref.begin() + (size_t) b * IDW);
        }
        std::copy(dead_ref.begin(), dead_ref.end(), pooled_ref.begin() + (size_t) n_bid * IDW);
        const std::vector<float> got_pool(pP.begin(), pP.begin() + (ptrdiff_t) ((n_bid + 1) * IDW));
        double worst_p = 0;
        const double rel_p = rel_l1(got_pool, pooled_ref, &worst_p);
        const bool ok_p = std::isfinite(rel_p) && rel_p < 5e-5;
        std::printf("  indexer pooled keys vs float64: rel L1 %.3e (worst %.3e)  %s\n", rel_p, worst_p,
                    ok_p ? "PASS" : "FAIL");
        check(ok_p, "Q27 5120 16x256 indexer pooled block keys match the float64 reference");
        const std::vector<float> got_dead(dP.begin(), dP.end());
        double worst_d = 0;
        const double rel_d = rel_l1(got_dead, dead_ref, &worst_d);
        const bool ok_d = std::isfinite(rel_d) && rel_d < 5e-5;
        std::printf("  indexer spare key vs float64: rel L1 %.3e (worst %.3e)  %s\n", rel_d, worst_d,
                    ok_d ? "PASS" : "FAIL");
        check(ok_d, "Q27 5120 16x256 indexer spare key matches the float64 reference");
        bool tail_ok = true;
        for (int slot = 0; slot < 3; ++slot)
            for (int d = 0; d < IDW; ++d) {
                const float want = __half2float(__float2half((float) raw_k[((size_t) ((n_bid - 1) * 4 + slot) * IDW + d)]));
                tail_ok = tail_ok && tP[(size_t) slot * IDW + d] == want;
            }
        check(tail_ok, "Q27 5120 16x256 indexer raw tail holds the fp16-rounded raw keys");
    }

    std::vector<std::vector<int32_t>> sel_cpu((size_t) TQ);
    {
        double max_rel = 0;
        bool ids_ok = true;
        for (int t = 0; t < TQ; ++t) {
            const int n_kv = t + 1, nb = n_kv / (int) s.idx_block;
            std::vector<double> want((size_t) nb + 1);
            qsa_ref::block_scores(pP.data(), dP.data(), qidx_gpu.data() + (size_t) t * IQ * IDW, IQ, IDW,
                                  (int) s.idx_block, n_kv, nb, want.data());
            max_rel = std::max(max_rel, score_max_rel(scoresP.data() + (size_t) t * max_blocks, want.data(), nb + 1));
            sel_cpu[(size_t) t] = qsa_ref::select_cells(want.data(), n_kv, nb, (int) s.idx_block, TOPK);
            const int64_t w = k::qsa_selection_width(n_kv, s);
            ids_ok = ids_ok && sel_cpu[(size_t) t].size() == (size_t) w &&
                     std::memcmp(sel_cpu[(size_t) t].data(), idsP.data() + (size_t) t * cap,
                                 (size_t) w * sizeof(int32_t)) == 0;
        }
        std::printf("  16x256 indexer block scores vs CPU double: max rel %.3g\n", max_rel);
        check(max_rel < 1e-5, "Q27 24 / 4 16x256 indexer block scores match the CPU double reference");
        check(ids_ok, "Q27 24 / 4 16x256 indexer selected ids match the CPU double selection exactly");
    }
    auto decode_check = [&](const std::vector<float>& sc, const std::vector<int32_t>& ids, int t_base, int nq,
                            const char* label) {
        double max_rel = 0;
        bool ids_ok = true;
        for (int i = 0; i < nq; ++i) {
            const int t = t_base + i, n_kv = t + 1, nb = n_kv / (int) s.idx_block;
            std::vector<double> want((size_t) nb + 1);
            qsa_ref::block_scores(pP.data(), dP.data(), qidx_gpu.data() + (size_t) t * IQ * IDW, IQ, IDW,
                                  (int) s.idx_block, n_kv, nb, want.data());
            max_rel = std::max(max_rel, score_max_rel(sc.data() + (size_t) i * max_blocks, want.data(), nb + 1));
            const int64_t w = k::qsa_selection_width(n_kv, s);
            ids_ok = ids_ok && std::memcmp(ids.data() + (size_t) i * cap, idsP.data() + (size_t) t * cap,
                                           (size_t) w * sizeof(int32_t)) == 0 &&
                     std::memcmp(ids.data() + (size_t) i * cap, sel_cpu[(size_t) t].data(),
                                 (size_t) w * sizeof(int32_t)) == 0;
        }
        std::printf("  decode %s indexer scores vs CPU double: max rel %.3g\n", label, max_rel);
        check(max_rel < 1e-5, std::string("decode ") + label + " 16x256 indexer scores match the CPU double reference");
        check(ids_ok, std::string("decode ") + label + " 16x256 indexer selected ids match prefill and CPU selection");
    };
    decode_check(scores1, ids1, t1, 1, "T = 1");
    decode_check(scores4, ids4, t4, 4, "T = 4");
    {
        const int n_kv = t1 + 1, nb = n_kv / (int) s.idx_block;
        std::vector<double> wrong((size_t) nb + 1);
        qsa_ref::block_scores(pP.data(), dP.data(), qidx_gpu.data() + ((size_t) t1 * IQ + 1) * IDW, 4, IDW,
                              (int) s.idx_block, n_kv, nb, wrong.data());
        const double mr = score_max_rel(scores1.data(), wrong.data(), nb + 1);
        std::printf("  negative control: 4 indexer heads at a shifted row vs 16 x 256 scores max rel %.3g\n", mr);
        check(!(mr < 1e-5), "negative control: a wrong indexer head count and row fails the score comparison");
    }

    std::vector<double> qref((size_t) TQ * QD);
    for (int t = 0; t < TQ; ++t) {
        const auto qf = matvec(wq, xq, 2 * QD, N, t);
        for (int h = 0; h < NH; ++h)
            for (int d = 0; d < HD; ++d) qref[((size_t) t * NH + h) * HD + d] = qf[(size_t) h * 2 * HD + d];
    }
    rms(qref, qn, TQ * NH, HD);
    for (int t = 0; t < TQ; ++t)
        for (int h = 0; h < NH; ++h) rope_row(&qref[((size_t) t * NH + h) * HD], HD, 64, t);
    std::vector<double> kk((size_t) TQ * NKV * HD), vv((size_t) TQ * NKV * HD);
    for (int t = 0; t < TQ; ++t) {
        const auto kv = matvec(wk, xq, NKV * HD, N, t), vv2 = matvec(wv, xq, NKV * HD, N, t);
        std::copy(kv.begin(), kv.end(), kk.begin() + (size_t) t * NKV * HD);
        std::copy(vv2.begin(), vv2.end(), vv.begin() + (size_t) t * NKV * HD);
    }
    rms(kk, kn, TQ * NKV, HD);
    for (int t = 0; t < TQ; ++t)
        for (int h = 0; h < NKV; ++h) rope_row(&kk[((size_t) t * NKV + h) * HD], HD, 64, t);
    std::vector<double> kref_pool((size_t) TP * NKV * PS * HD, 0.0), vref_pool(kref_pool.size(), 0.0);
    for (int t = 0; t < TQ; ++t)
        for (int h = 0; h < NKV; ++h) {
            const size_t row = ((size_t) table_h[(size_t) (t / PS)] * NKV + h) * PS + (size_t) (t % PS);
            for (int d = 0; d < HD; ++d) {
                kref_pool[row * HD + d] =
                    (double) __half2float(__float2half((float) kk[((size_t) t * NKV + h) * HD + d]));
                vref_pool[row * HD + d] =
                    (double) __half2float(__float2half((float) vv[((size_t) t * NKV + h) * HD + d]));
            }
        }
    auto want_attn = [&](int t, bool wrong_map, std::vector<double>& out, double& max_ref) {
        out.assign((size_t) QD, 0.0);
        max_ref = 0;
        const std::vector<int32_t>& ids = sel_cpu[(size_t) t];
        for (int h = 0; h < NH; ++h) {
            const int kvh = wrong_map ? (h % NKV) : (h / G);
            std::vector<double> sc(ids.size());
            double mx = -1e300;
            for (size_t j = 0; j < ids.size(); ++j) {
                const int cell = ids[j];
                const size_t row = ((size_t) table_h[(size_t) (cell / PS)] * NKV + kvh) * PS + (size_t) (cell % PS);
                double a = 0;
                for (int d = 0; d < HD; ++d)
                    a += qref[((size_t) t * NH + h) * HD + d] * kref_pool[row * HD + d];
                sc[j] = a / std::sqrt((double) HD);
                mx = std::max(mx, sc[j]);
            }
            double l = 0;
            for (auto& z : sc) { z = std::exp(z - mx); l += z; }
            for (int d = 0; d < HD; ++d) {
                double a = 0;
                for (size_t j = 0; j < ids.size(); ++j) {
                    const int cell = ids[j];
                    const size_t row =
                        ((size_t) table_h[(size_t) (cell / PS)] * NKV + kvh) * PS + (size_t) (cell % PS);
                    a += sc[j] * vref_pool[row * HD + d];
                }
                const double val = a / l;
                out[(size_t) h * HD + d] = val;
                max_ref = std::max(max_ref, std::fabs(val));
            }
        }
    };

    check(prompt_ok, "qsa_prompt_attn_batch accepted 24 query / 4 KV heads with a 16 x 256 indexer (group 6)");
    {
        bool ok = true;
        double worst_rel = 0, worst_ratio = 0;
        for (int t = 0; t < TQ; ++t) {
            std::vector<double> want;
            double max_ref = 0;
            want_attn(t, false, want, max_ref);
            double rel = 0, ratio = 0;
            ok = attention_matches(attnP.data() + (size_t) t * QD, want, &rel, &ratio) && ok;
            worst_rel = std::max(worst_rel, rel);
            worst_ratio = std::max(worst_ratio, ratio);
        }
        std::printf("  prefill prompt attention 24 / 4 / 16x256 vs float64: worst rel L1 %.3e, worst |d|/max %.3e  %s\n",
                    worst_rel, worst_ratio, ok ? "PASS" : "FAIL");
        check(ok, "Q27 5120 16x256 prefill prompt attention matches the float64 reference");
    }
    {
        std::vector<double> want;
        double max_ref = 0;
        want_attn(t1, false, want, max_ref);
        double rel = 0, ratio = 0;
        const bool ok = attention_matches(attn1.data(), want, &rel, &ratio);
        std::printf("  decode T = 1 attention 24 / 4 / 16x256 vs float64: rel L1 %.3e, |d|/max %.3e  %s\n", rel,
                    ratio, ok ? "PASS" : "FAIL");
        check(ok, "Q27 5120 16x256 decode attention T = 1 matches the float64 reference");
    }
    {
        bool ok = true;
        double worst_rel = 0, worst_ratio = 0;
        for (int i = 0; i < 4; ++i) {
            std::vector<double> want;
            double max_ref = 0;
            want_attn(t4 + i, false, want, max_ref);
            double rel = 0, ratio = 0;
            ok = attention_matches(attn4.data() + (size_t) i * QD, want, &rel, &ratio) && ok;
            worst_rel = std::max(worst_rel, rel);
            worst_ratio = std::max(worst_ratio, ratio);
        }
        std::printf("  decode T = 4 attention 24 / 4 / 16x256 vs float64: worst rel L1 %.3e, worst |d|/max %.3e  %s\n",
                    worst_rel, worst_ratio, ok ? "PASS" : "FAIL");
        check(ok, "Q27 5120 16x256 decode attention T = 4 matches the float64 reference");
    }
    {
        std::vector<double> wrong;
        double max_ref = 0;
        want_attn(t1, true, wrong, max_ref);
        double rel = 0, ratio = 0;
        const bool ok = attention_matches(attn1.data(), wrong, &rel, &ratio);
        std::printf("  negative control: wrong KV head mapping rel L1 %.3e, |d|/max %.3e  %s\n", rel, ratio,
                    ok ? "UNEXPECTED PASS" : "rejected");
        check(!ok, "negative control: a wrong KV head mapping fails the attention comparison");
    }
    for (void* p : {(void*) dwik, (void*) dwiq, (void*) dxq, (void*) dqk, (void*) dqq, (void*) dqidx,
                   (void*) dqfull, (void*) dkcur, (void*) dvcur, (void*) dqcur, (void*) dk_n, (void*) dq_n,
                   (void*) dwikn, (void*) dwiqn, (void*) dkpool, (void*) dvpool, (void*) dtable, (void*) dpos,
                   (void*) dsteps, (void*) tailP, (void*) deadP, (void*) pooledP, (void*) bposP, (void*) tailD,
                   (void*) deadD, (void*) pooledD, (void*) bposD, (void*) d_scoresP, (void*) d_scores1,
                   (void*) d_scores4, (void*) d_idsP, (void*) d_ids1, (void*) d_ids4, (void*) d_attnP,
                   (void*) d_attn1, (void*) d_attn4, (void*) d_scratch1, (void*) d_scratch4})
        cudaFree(p);
}
}  // namespace

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    k::set_active_shape(k::Qwen4Shape::Q27);
    halo::core::ModelGeometry q27;
    q27.n_embd = N; q27.n_head = NH; q27.n_head_kv = NKV; q27.head_dim = HD; q27.hc = 4; q27.hc_lr = 640;
    q27.n_layers = 64; q27.n_ff = 17408; q27.n_expert = 0; q27.n_expert_used = 0;
    q27.ssm_state_size = 128; q27.ssm_k_heads = 16; q27.ssm_v_heads = 48; q27.idx_q_heads = 4; q27.idx_key_dim = 128;
    q27.qsa_interval = 4; q27.ssm_value_dim = 6144; q27.ssm_conv_channels = 10240;
    p::detail::set_dims(q27);

    std::vector<uint16_t> wq, wk, wv, wo;
    fill_bf16(wq, (size_t) (2 * QD) * N, 3e-4f);
    fill_bf16(wk, (size_t) (NKV * HD) * N, 3e-4f);
    fill_bf16(wv, (size_t) (NKV * HD) * N, 3e-4f);
    fill_bf16(wo, (size_t) N * QD, 3e-4f);
    std::vector<float> x((size_t) T * N), qn(HD), kn(HD);
    for (auto& v : x) v = nextf(4e-4f);
    for (auto& v : qn) v = 1.0f + nextf(0.1f);
    for (auto& v : kn) v = 1.0f + nextf(0.1f);

    uint16_t *dqw = nullptr, *dkw = nullptr, *dvw = nullptr, *dow = nullptr;
    float *dx = nullptr, *dqfull = nullptr, *dk = nullptr, *dv = nullptr, *dq = nullptr, *dq_n = nullptr, *dk_n = nullptr,
          *dattn = nullptr, *do_out = nullptr;
    uint16_t *dkpool = nullptr, *dvpool = nullptr, *dgate16 = nullptr;
    int32_t *dtable = nullptr, *dids = nullptr, *dsteps = nullptr;
    ck(cudaMalloc(&dqw, wq.size() * 2), "malloc wq");
    ck(cudaMalloc(&dkw, wk.size() * 2), "malloc wk");
    ck(cudaMalloc(&dvw, wv.size() * 2), "malloc wv");
    ck(cudaMalloc(&dow, wo.size() * 2), "malloc wo");
    ck(cudaMalloc(&dx, (size_t) T * QD * 4), "malloc x");
    ck(cudaMalloc(&dqfull, (size_t) T * 2 * QD * 4), "malloc qfull");
    ck(cudaMalloc(&dk, (size_t) T * NKV * HD * 4), "malloc k");
    ck(cudaMalloc(&dv, (size_t) T * NKV * HD * 4), "malloc v");
    ck(cudaMalloc(&dq, (size_t) T * QD * 4), "malloc q");
    ck(cudaMalloc(&dq_n, (size_t) HD * 4), "malloc qn");
    ck(cudaMalloc(&dk_n, (size_t) HD * 4), "malloc kn");
    ck(cudaMalloc(&dattn, (size_t) T * QD * 4), "malloc attn");
    ck(cudaMalloc(&do_out, (size_t) T * N * 4), "malloc o");
    ck(cudaMalloc(&dkpool, (size_t) PAGES * NKV * PS * HD * 2), "malloc kpool");
    ck(cudaMalloc(&dvpool, (size_t) PAGES * NKV * PS * HD * 2), "malloc vpool");
    ck(cudaMalloc(&dgate16, (size_t) T * QD * 2), "malloc gate");
    ck(cudaMalloc(&dtable, PAGES * 4), "malloc table");
    ck(cudaMalloc(&dids, (size_t) T * T * 4), "malloc ids");
    ck(cudaMalloc(&dsteps, (size_t) T * k::kStepCount * 4), "malloc steps");
    ck(cudaMemcpy(dqw, wq.data(), wq.size() * 2, cudaMemcpyHostToDevice), "copy wq");
    ck(cudaMemcpy(dkw, wk.data(), wk.size() * 2, cudaMemcpyHostToDevice), "copy wk");
    ck(cudaMemcpy(dvw, wv.data(), wv.size() * 2, cudaMemcpyHostToDevice), "copy wv");
    ck(cudaMemcpy(dow, wo.data(), wo.size() * 2, cudaMemcpyHostToDevice), "copy wo");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");
    ck(cudaMemcpy(dq_n, qn.data(), qn.size() * 4, cudaMemcpyHostToDevice), "copy qn");
    ck(cudaMemcpy(dk_n, kn.data(), kn.size() * 4, cudaMemcpyHostToDevice), "copy kn");
    std::vector<int32_t> table(PAGES); for (int i = 0; i < PAGES; ++i) table[(size_t) i] = i;
    ck(cudaMemcpy(dtable, table.data(), PAGES * 4, cudaMemcpyHostToDevice), "copy table");

    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    const k::QsaShapes s = k::qsa_real_shapes();
    k::QsaShapes qs = s; qs.n_head = NH; qs.n_head_kv = NKV; qs.idx_n_head = 4; qs.idx_dim = 128;
    const int64_t cap = k::qsa_selection_width(T, qs);
    ck(cudaMemset(dids, 0, (size_t) T * cap * 4), "memset ids");
    std::vector<int32_t> hids((size_t) T * cap, 0), hsteps((size_t) T * k::kStepCount, 0);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c <= t; ++c) hids[(size_t) t * cap + c] = c;
        k::qsa_step_fill(hsteps.data() + (size_t) t * k::kStepCount, t, qs);
    }
    ck(cudaMemcpy(dids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "copy ids");
    ck(cudaMemcpy(dsteps, hsteps.data(), hsteps.size() * 4, cudaMemcpyHostToDevice), "copy steps");

    k::bf16_proj(dqw, dx, dqfull, N, 2 * QD, T, st);
    k::bf16_proj(dkw, dx, dk, N, NKV * HD, T, st);
    k::bf16_proj(dvw, dx, dv, N, NKV * HD, T, st);
    p::rms_rows(dk, dk_n, T * NKV, HD, HD, 1e-6f, st);
    p::rope(dk, T, NKV, HD, NKV * HD, 0, k::RopeScaling{}, st);
    p::kv_append(dk, dv, T, 0, dtable, PS, NKV, HD, dkpool, dvpool, nullptr, nullptr, nullptr, nullptr, st);
    p::split_q(dqfull, dq, T, st);
    p::rms_rows(dq, dq_n, T * NH, HD, HD, 1e-6f, st);
    p::rope(dq, T, NH, HD, QD, 0, k::RopeScaling{}, st);
    k::QsaAttnPools pools;
    pools.k_pool = dkpool; pools.v_pool = dvpool; pools.page_table = dtable;
    const bool took = k::qsa_prompt_attn_batch(dq, pools, dids, dsteps, cap, qs, dattn, T, st);
    p::gate_attn(dattn, dqfull, dgate16, T, st);
    // output projection on the fp16 gate output (the gate's real input form)
    std::vector<uint16_t> gate_h = down(dgate16, (size_t) T * QD);
    std::vector<float> gate_f(gate_h.size());
    for (size_t i = 0; i < gate_h.size(); ++i) gate_f[i] = (float) h2f(gate_h[i]);
    ck(cudaMemcpy(dx, gate_f.data(), gate_f.size() * 4, cudaMemcpyHostToDevice), "upload gated");
    k::bf16_proj(dow, dx, do_out, QD, N, T, st);
    ck(cudaStreamSynchronize(st), "sync");
    const auto gqfull = down(dqfull, (size_t) T * 2 * QD), gattn = down(dattn, (size_t) T * QD),
               gout = down(do_out, (size_t) T * N);
    std::vector<uint16_t> gkpool = down(dkpool, (size_t) PAGES * NKV * PS * HD),
                          gvpool = down(dvpool, (size_t) PAGES * NKV * PS * HD);

    // float64 reference of the same path
    std::vector<double> qfull((size_t) T * 2 * QD), kk((size_t) T * NKV * HD), vv((size_t) T * NKV * HD),
                        q((size_t) T * QD);
    for (int t = 0; t < T; ++t) {
        const auto qf = matvec(wq, x, 2 * QD, N, t);
        std::copy(qf.begin(), qf.end(), qfull.begin() + (size_t) t * 2 * QD);
        const auto kv = matvec(wk, x, NKV * HD, N, t), vv2 = matvec(wv, x, NKV * HD, N, t);
        for (int i = 0; i < NKV * HD; ++i) {
            kk[(size_t) t * NKV * HD + i] = kv[(size_t) i];
            vv[(size_t) t * NKV * HD + i] = vv2[(size_t) i];
        }
        for (int h = 0; h < NH; ++h) {
            for (int d = 0; d < HD; ++d) q[((size_t) t * NH + h) * HD + d] = qf[(size_t) h * 2 * HD + d];
        }
    }
    rms(kk, std::vector<float>(kn.begin(), kn.end()), T * NKV, HD);
    rms(q, std::vector<float>(qn.begin(), qn.end()), T * NH, HD);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < NKV; ++h) rope_row(&kk[((size_t) t * NKV + h) * HD], HD, 64, t);
        for (int h = 0; h < NH; ++h) rope_row(&q[((size_t) t * NH + h) * HD], HD, 64, t);
    }
    // pool: FP16 rounding as kv_append stores it; page table identity, rows [page][kv_head][page_size][HD]
    std::vector<double> kref((size_t) PAGES * NKV * PS * HD, 0.0), vref(kref.size(), 0.0);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < NKV; ++h) {
            const size_t row = ((size_t) (table[(size_t) (t / PS)]) * NKV + h) * PS + (t % PS);
            for (int d = 0; d < HD; ++d) {
                kref[row * HD + d] = (double) __half2float(__float2half((float) kk[((size_t) t * NKV + h) * HD + d]));
                vref[row * HD + d] = (double) __half2float(__float2half((float) vv[((size_t) t * NKV + h) * HD + d]));
            }
        }
    // check kv_append's stored values against the fp16-rounded reference
    {
        std::vector<double> kp, vp;
        for (size_t i = 0; i < gkpool.size(); ++i) { kp.push_back(h2f(gkpool[i])); vp.push_back(h2f(gvpool[i])); }
        double d = 0, m = 0;
        for (size_t i = 0; i < kp.size(); ++i) {
            d += std::fabs(kp[i] - kref[i]) + std::fabs(vp[i] - vref[i]);
            m += std::fabs(kref[i]) + std::fabs(vref[i]);
        }
        check(d / (m > 1e-30 ? m : 1e-30) < 2e-4, "Q27 4x256 kv_append pools match the float64 reference");
    }
    check(took, "qsa_prompt_attn_batch accepted 24 query heads over 4 KV heads (group 6)");
    std::vector<double> want_attn((size_t) T * QD, 0.0);
    double max_ref = 0;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < NH; ++h) {
            const int kvh = h / G;
            const int w = t + 1;
            std::vector<double> sc((size_t) w);
            double mx = -1e300;
            for (int c = 0; c < w; ++c) {
                const size_t row = ((size_t) table[(size_t) c / PS] * NKV + kvh) * PS + (size_t) c % PS;
                double a = 0;
                for (int d = 0; d < HD; ++d) a += q[((size_t) t * NH + h) * HD + d] * kref[row * HD + d];
                sc[(size_t) c] = a / std::sqrt((double) HD);
                mx = std::max(mx, sc[(size_t) c]);
            }
            double l = 0;
            for (auto& z : sc) { z = std::exp(z - mx); l += z; }
            for (int d = 0; d < HD; ++d) {
                double a = 0;
                for (int c = 0; c < w; ++c) {
                    const size_t row = ((size_t) table[(size_t) c / PS] * NKV + kvh) * PS + (size_t) c % PS;
                    a += sc[(size_t) c] * vref[row * HD + d];
                }
                const double val = a / l;
                want_attn[((size_t) t * NH + h) * HD + d] = val;
                max_ref = std::max(max_ref, std::fabs(val));
            }
        }
    }
    {
        std::vector<float> got((size_t) T * QD);
        for (size_t i = 0; i < got.size(); ++i) got[i] = (float) want_attn[i];   // compare deviations below
        double d = 0, m = 0, worst = 0;
        for (size_t i = 0; i < gattn.size(); ++i) {
            const double e = std::fabs((double) gattn[i] - want_attn[i]);
            d += e; m += std::fabs(want_attn[i]);
            worst = std::max(worst, e);
        }
        const double rel = d / (m > 1e-30 ? m : 1e-30);
        const bool ok = std::isfinite(rel) && rel < 2e-3 && worst <= 5e-3 * std::max(max_ref, 1e-6);
        std::printf("  QSA attention 5120/4KV/G6 vs float64: rel L1 %.3e, max |d| %.3e (output max %.3g)  %s\n", rel, worst,
                    max_ref, ok ? "PASS" : "FAIL");
        check(ok, "Q27 5120 prefill QSA attention (4 KV heads, query group 6) matches the float64 reference");
    }
    // gate: compare the fp16 gate output against the reference product on the GPU's own attention output
    {
        double d = 0, m = 0;
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < NH; ++h)
                for (int x2 = 0; x2 < HD; ++x2) {
                    const size_t i = ((size_t) t * NH + h) * HD + x2;
                    const double prod = (double) gattn[i] / (1.0 + std::exp(-(double) gqfull[(size_t) t * 2 * QD + h * 2 * HD + HD + x2]));
                    const double got = h2f(gate_h[i]);
                    d += std::fabs(got - prod); m += std::fabs(prod);
                }
        check(d / (m > 1e-30 ? m : 1e-30) < 2e-3, "Q27 5120 prefill attention gate matches the float64 reference");
    }
    // output projection of the gated attention values (fp16 input from gate_attn)
    {
        std::vector<double> want_o((size_t) T * N, 0.0);
        for (int t = 0; t < T; ++t) {
            std::vector<float> gf((size_t) QD);
            for (int i = 0; i < QD; ++i) gf[(size_t) i] = gate_f[(size_t) t * QD + i];
            const auto y = matvec(wo, gf, N, QD, 0);
            for (int j = 0; j < N; ++j) want_o[(size_t) t * N + j] = y[(size_t) j];
        }
        double worst = 0;
        const double rel = rel_l1(gout, want_o, &worst);
        const bool ok = std::isfinite(rel) && rel < 2e-3;
        std::printf("  prefill output projection 6144 -> 5120 vs float64: rel L1 %.3e (worst %.3e)  %s\n", rel, worst,
                    ok ? "PASS" : "FAIL");
        check(ok, "Q27 5120 prefill output projection matches the float64 reference");
    }
    indexer_16x256_case(wq, wk, wv, dqw, dkw, dvw, qn, kn, st);
    std::printf(failures ? "q27_prefill_qsa_parity: FAILED\n" : "q27_prefill_qsa_parity: OK\n");
    return failures ? 1 : 0;
}
