// tests/models/qwen4exp/kernels/qsa_16x256_chain_parity.cpp - the 16 x 256 indexer through the decode and prefill
// QSA chains on synthetic tensors: raw keys to pooled keys, scores, selection and attention in both orders, the
// fused verify post, and the CPU double reference for scores, selection and attention.  Exits 77 with no device.
// Built only with -DHALO_TEST_16X256_CHAIN=ON.
#include "halo/kernels/elementwise.hpp"
#include "halo/kernels/f16_bits.hpp"
#include "halo/models/qwen4exp/kernels/kv_q8.hpp"
#include "halo/models/qwen4exp/kernels/native_qsa.hpp"
#include "halo/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "halo/models/qwen4exp/kernels/native_rope.hpp"
#include "halo/models/qwen4exp/kernels/qsa.hpp"
#include "halo/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "halo/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "halo/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "halo/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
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

void sync_step(cudaStream_t cs, const char* what) {
    const cudaError_t e = cudaStreamSynchronize(cs);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "step failed: %s: %s\n", what, cudaGetErrorString(e));
        std::fflush(stderr);
        std::exit(2);
    }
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
    std::printf("%-68s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

float f16f(uint16_t b) { return k::f32_from_f16(b); }

struct Fp16State {
    float *tail, *dead, *pooled;
    int32_t* bpos;
    uint16_t *kp, *vp;
    int32_t* table;
};

uint64_t fp16_rows(const k::QsaShapes& s, int64_t max_cells) {
    const int64_t pages = max_cells / s.page_size;
    return (uint64_t) pages * (uint64_t) s.n_head_kv * (uint64_t) s.page_size;
}

Fp16State make_fp16_state(const k::QsaShapes& s, int64_t max_cells) {
    Fp16State x;
    const uint64_t rows = fp16_rows(s, max_cells);
    const int64_t max_blocks = max_cells / s.idx_block + 2;
    x.tail = dalloc<float>((size_t) (s.idx_block - 1) * s.idx_dim);
    x.dead = dalloc<float>((size_t) s.idx_dim);
    x.pooled = dalloc<float>((size_t) max_blocks * s.idx_dim);
    x.bpos = dalloc<int32_t>(1);
    x.kp = dalloc<uint16_t>(rows * s.head_dim);
    x.vp = dalloc<uint16_t>(rows * s.head_dim);
    x.table = dalloc<int32_t>((size_t) (max_cells / s.page_size));
    return x;
}

std::vector<double> cpu_attn(const std::vector<float>& qrow, const std::vector<uint16_t>& kp,
                             const std::vector<uint16_t>& vp, const std::vector<int32_t>& table,
                             const std::vector<int32_t>& ids, int width, const k::QsaShapes& s) {
    const int NH = (int) s.n_head, NKV = (int) s.n_head_kv, HD = (int) s.head_dim, P = (int) s.page_size;
    const int group = NH / NKV;
    std::vector<double> out((size_t) NH * HD);
    std::vector<double> sc((size_t) width);
    for (int h = 0; h < NH; ++h) {
        const int kv = h / group;
        double mx = -1e300;
        for (int j = 0; j < width; ++j) {
            const int64_t cell = ids[(size_t) j];
            const int64_t page = table[(size_t) (cell / P)];
            const int64_t row = (page * NKV + kv) * P + cell % P;
            double d = 0.0;
            for (int x = 0; x < HD; ++x) d += (double) f16f(kp[(size_t) row * HD + x]) * (double) qrow[(size_t) h * HD + x];
            sc[(size_t) j] = d / std::sqrt((double) HD);
            mx = std::max(mx, sc[(size_t) j]);
        }
        double sum = 0.0;
        for (int j = 0; j < width; ++j) { sc[(size_t) j] = std::exp(sc[(size_t) j] - mx); sum += sc[(size_t) j]; }
        for (int j = 0; j < width; ++j) {
            const int64_t cell = ids[(size_t) j];
            const int64_t page = table[(size_t) (cell / P)];
            const int64_t row = (page * NKV + kv) * P + cell % P;
            const double w = sc[(size_t) j] / sum;
            for (int x = 0; x < HD; ++x)
                out[(size_t) h * HD + x] += w * (double) f16f(vp[(size_t) row * HD + x]);
        }
    }
    return out;
}

void chain_case(const k::QsaShapes& base_s, int64_t top_k, cudaStream_t cs) {
    k::QsaShapes s = base_s;
    s.idx_top_k = top_k;
    constexpr int H = 16, D = 256;
    const int NH = (int) s.n_head, NKV = (int) s.n_head_kv, HD = (int) s.head_dim;
    const int64_t max_cells = 128, N = 64;
    const int64_t max_blocks = max_cells / s.idx_block + 2;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t pages = max_cells / s.page_size;
    const uint64_t rows = fp16_rows(s, max_cells);
    const k::RopeScaling scaling = k::rope_scaling();
    const float EPS = 1e-6f;
    std::mt19937 rng((uint32_t) (99 + top_k));
    std::normal_distribution<float> nd(0.f, 1.f);
    auto rvec = [&](size_t n, float scale) {
        std::vector<float> v(n);
        for (auto& x : v) x = nd(rng) * scale;
        return v;
    };
    const auto raw_h = rvec((size_t) N * D, 2.0f);
    const auto qraw_h = rvec((size_t) N * H * D, 1.2f);
    const auto qfull_h = rvec((size_t) N * NH * 2 * HD, 1.2f);
    const auto kcur_h = rvec((size_t) N * NKV * HD, 1.2f);
    const auto vcur_h = rvec((size_t) N * NKV * HD, 1.0f);
    auto gamma_h = rvec((size_t) D, 0.2f);
    for (auto& x : gamma_h) x += 1.0f;
    auto iqnorm_h = rvec((size_t) D, 0.2f);
    for (auto& x : iqnorm_h) x += 1.0f;
    auto qnorm_h = rvec((size_t) HD, 0.2f);
    for (auto& x : qnorm_h) x += 1.0f;
    auto knorm_h = rvec((size_t) HD, 0.2f);
    for (auto& x : knorm_h) x += 1.0f;
    std::vector<int32_t> table_h((size_t) pages);
    for (int64_t i = 0; i < pages; ++i) table_h[(size_t) i] = (int32_t) ((i * 7 + 3) % pages);
    std::vector<int32_t> steps_h((size_t) N * k::kStepCount);
    for (int64_t t = 0; t < N; ++t) k::qsa_step_fill(steps_h.data() + t * k::kStepCount, t, s);
    std::vector<int32_t> pos_q_h((size_t) N * NH), pos_k_h((size_t) N * NKV), pos_i_h((size_t) N * H);
    for (int64_t t = 0; t < N; ++t) {
        for (int h = 0; h < NH; ++h) pos_q_h[(size_t) (t * NH + h)] = (int32_t) t;
        for (int h = 0; h < NKV; ++h) pos_k_h[(size_t) (t * NKV + h)] = (int32_t) t;
        for (int h = 0; h < H; ++h) pos_i_h[(size_t) (t * H + h)] = (int32_t) t;
    }

    float* raw = dalloc<float>(raw_h.size());
    float* qraw = dalloc<float>(qraw_h.size());
    float* qfull = dalloc<float>(qfull_h.size());
    float* kcur = dalloc<float>(kcur_h.size());
    float* vcur = dalloc<float>(vcur_h.size());
    float *gamma = dalloc<float>(gamma_h.size()), *iqnorm = dalloc<float>(iqnorm_h.size());
    float *qnorm = dalloc<float>(qnorm_h.size()), *knorm = dalloc<float>(knorm_h.size());
    int32_t* steps = dalloc<int32_t>(steps_h.size());
    int32_t *pos_q = dalloc<int32_t>(pos_q_h.size()), *pos_k = dalloc<int32_t>(pos_k_h.size()),
            *pos_i = dalloc<int32_t>(pos_i_h.size());
    up(raw, raw_h); up(qraw, qraw_h); up(qfull, qfull_h); up(kcur, kcur_h); up(vcur, vcur_h);
    up(gamma, gamma_h); up(iqnorm, iqnorm_h); up(qnorm, qnorm_h); up(knorm, knorm_h);
    up(steps, steps_h); up(pos_q, pos_q_h); up(pos_k, pos_k_h); up(pos_i, pos_i_h);

    // The row-wise norm and RoPE inputs both chains share (decode layer and prefill run the same math per row).
    float *kcur_nr = dalloc<float>(kcur_h.size()), *qcur_nr = dalloc<float>(qfull_h.size() / 2);
    float* qidx_nr = dalloc<float>(qraw_h.size());
    ck(cudaMemcpy(kcur_nr, kcur, kcur_h.size() * 4, cudaMemcpyDeviceToDevice), "cpy k");
    step("chain K rms norm");
    k::native_qsa_rms_norm_weighted(kcur_nr, knorm, kcur_nr, HD, (int) (N * NKV), EPS, cs);
    sync_step(cs, "chain K rms norm");
    step("chain K rope");
    k::native_rope_apply(kcur_nr, kcur_nr, (int) (N * NKV), HD, (int) s.n_rot, scaling, pos_k, cs);
    sync_step(cs, "chain K rope");
    step("chain Q split");
    ck(cudaMemcpy2DAsync(qcur_nr, (size_t) HD * 4, qfull, (size_t) HD * 2 * 4, (size_t) HD * 4,
                         (size_t) (N * NH), cudaMemcpyDeviceToDevice, cs), "split q");
    sync_step(cs, "chain Q split");
    step("chain Q rms norm");
    k::native_qsa_rms_norm_weighted(qcur_nr, qnorm, qcur_nr, HD, (int) (N * NH), EPS, cs);
    sync_step(cs, "chain Q rms norm");
    step("chain Q rope");
    k::native_rope_apply(qcur_nr, qcur_nr, (int) (N * NH), HD, (int) s.n_rot, scaling, pos_q, cs);
    sync_step(cs, "chain Q rope");
    ck(cudaMemcpy(qidx_nr, qraw, qraw_h.size() * 4, cudaMemcpyDeviceToDevice), "cpy qi");
    step("chain indexer Q rms norm");
    k::native_qsa_rms_norm_weighted(qidx_nr, iqnorm, qidx_nr, D, (int) (N * H), EPS, cs);
    sync_step(cs, "chain indexer Q rms norm");
    step("chain indexer Q rope");
    k::native_rope_apply(qidx_nr, qidx_nr, (int) (N * H), D, (int) s.n_rot, scaling, pos_i, cs);
    sync_step(cs, "chain indexer Q rope");

    // ---- decode chain: token by token, the layer.cpp kernel order
    Fp16State dS = make_fp16_state(s, max_cells);
    up(dS.table, table_h);
    float* score1 = dalloc<float>((size_t) max_blocks);
    int32_t* ids_d = dalloc<int32_t>((size_t) N * cap);
    float* attn_d = dalloc<float>((size_t) N * NH * HD);
    const uint64_t scratch_n = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>((size_t) N * scratch_n);
    k::QsaAttnPools pools_d;
    pools_d.k_pool = dS.kp; pools_d.v_pool = dS.vp; pools_d.page_table = dS.table;
    for (int64_t t = 0; t < N; ++t) {
        const k::QsaIndexerBuffers ib{dS.tail, dS.dead, dS.pooled, dS.bpos};
        char label[128];
        std::snprintf(label, sizeof label, "decode t=%lld native_qsa_indexer_append", (long long) t);
        step(label);
        k::native_qsa_indexer_append(raw + t * D, steps + t * k::kStepCount + k::kStepPos, 0, gamma, EPS, ib, s,
                                     max_cells, scaling, cs);
        sync_step(cs, label);
        std::snprintf(label, sizeof label, "decode t=%lld kv_append_step", (long long) t);
        step(label);
        k::kv_append_step(dS.kp, dS.vp, dS.table, steps + t * k::kStepCount, kcur_nr + t * NKV * HD,
                          vcur + t * NKV * HD, s, cs);
        sync_step(cs, label);
        std::snprintf(label, sizeof label, "decode t=%lld qsa_block_scores", (long long) t);
        step(label);
        k::qsa_block_scores(dS.pooled, dS.dead, qidx_nr + t * H * D, steps + t * k::kStepCount, 1, max_blocks, s,
                            score1, cs, -1, false);
        sync_step(cs, label);
        std::snprintf(label, sizeof label, "decode t=%lld qsa_block_topk", (long long) t);
        step(label);
        k::qsa_block_topk(score1, steps + t * k::kStepCount, 1, max_blocks, cap, s, ids_d + t * cap, cs);
        sync_step(cs, label);
        std::snprintf(label, sizeof label, "decode t=%lld qsa_decode_attn_step", (long long) t);
        step(label);
        k::qsa_decode_attn_step(qcur_nr + t * NH * HD, pools_d, ids_d + t * cap, steps + t * k::kStepCount, cap, s,
                                scratch, attn_d + t * NH * HD, cs);
        sync_step(cs, label);
    }
    ck(cudaDeviceSynchronize(), "sync decode");

    // ---- prefill chain: one batched indexer append, then all queries scores, selection and prompt attention
    Fp16State qS = make_fp16_state(s, max_cells);
    up(qS.table, table_h);
    {
        const k::QsaIndexerBuffers ib{qS.tail, qS.dead, qS.pooled, qS.bpos};
        step("prefill native_qsa_indexer_append_batch");
        k::native_qsa_indexer_append_batch(raw, N, 0, 0, gamma, EPS, ib, s, max_cells, scaling, cs);
        sync_step(cs, "prefill native_qsa_indexer_append_batch");
    }
    for (int64_t t = 0; t < N; ++t) {
        char label[128];
        std::snprintf(label, sizeof label, "prefill t=%lld kv_append_step", (long long) t);
        step(label);
        k::kv_append_step(qS.kp, qS.vp, qS.table, steps + t * k::kStepCount, kcur_nr + t * NKV * HD,
                          vcur + t * NKV * HD, s, cs);
        sync_step(cs, label);
    }
    float* scores_p = dalloc<float>((size_t) N * max_blocks);
    int32_t* ids_p = dalloc<int32_t>((size_t) N * cap);
    float* attn_prompt = dalloc<float>((size_t) N * NH * HD);
    float* attn_fallback = dalloc<float>((size_t) N * NH * HD);
    step("prefill qsa_block_scores_tc 16x256");
    const bool tc = k::qsa_block_scores_tc(qS.pooled, qS.dead, qidx_nr, steps, N, max_blocks, s, scores_p, cs, -1);
    sync_step(cs, "prefill qsa_block_scores_tc 16x256");
    expect(!tc, "prefill 16x256 tensor-core scorer falls back to the warp scorer");
    step("prefill qsa_block_scores 16x256");
    k::qsa_block_scores(qS.pooled, qS.dead, qidx_nr, steps, N, max_blocks, s, scores_p, cs, -1, false);
    sync_step(cs, "prefill qsa_block_scores 16x256");
    step("prefill qsa_block_topk 16x256");
    k::qsa_block_topk(scores_p, steps, N, max_blocks, cap, s, ids_p, cs);
    sync_step(cs, "prefill qsa_block_topk 16x256");
    step("prefill qsa_prompt_attn_batch");
    const bool prompt = k::qsa_prompt_attn_batch(qcur_nr, [&] {
        k::QsaAttnPools p;
        p.k_pool = qS.kp; p.v_pool = qS.vp; p.page_table = qS.table;
        return p;
    }(), ids_p, steps, cap, s, attn_prompt, N, cs);
    sync_step(cs, "prefill qsa_prompt_attn_batch");
    expect(prompt, "prefill 16x256 prompt attention takes the tensor-core path");
    k::QsaAttnPools pools_q;
    pools_q.k_pool = qS.kp; pools_q.v_pool = qS.vp; pools_q.page_table = qS.table;
    step("prefill qsa_decode_attn_batch");
    k::qsa_decode_attn_batch(qcur_nr, pools_q, ids_p, steps, cap, s, scratch, attn_fallback, N, cs);
    sync_step(cs, "prefill qsa_decode_attn_batch");
    ck(cudaDeviceSynchronize(), "sync prefill");

    // ---- states: the batch append leaves the same indexer state as token appends
    const bool state_same = [&] {
        const size_t pn = (size_t) max_blocks * D;
        return down(dS.tail, (size_t) 3 * D) == down(qS.tail, (size_t) 3 * D) &&
               down(dS.dead, D) == down(qS.dead, D) && down(dS.pooled, pn) == down(qS.pooled, pn) &&
               down(dS.bpos, 1) == down(qS.bpos, 1) &&
               down(dS.kp, rows * HD) == down(qS.kp, rows * HD) &&
               down(dS.vp, rows * HD) == down(qS.vp, rows * HD);
    }();
    expect(state_same, "decode and prefill chains leave bitwise equal indexer and KV states");

    const auto ids_dh = down(ids_d, (size_t) N * cap);
    const auto ids_ph = down(ids_p, (size_t) N * cap);
    const auto scores_ph = down(scores_p, (size_t) N * max_blocks);
    const auto pooled_h = down(qS.pooled, (size_t) max_blocks * D);
    const auto dead_h = down(qS.dead, D);
    const auto qidx_h = down(qidx_nr, (size_t) N * H * D);
    double max_score_rel = 0.0;
    bool ids_same = true, ids_cpu = true;
    for (int64_t t = 0; t < N; ++t) {
        const int64_t n_kv = t + 1, n_bid = n_kv / s.idx_block;
        const int64_t w = k::qsa_selection_width(n_kv, s);
        ids_same = ids_same && std::memcmp(ids_dh.data() + t * cap, ids_ph.data() + t * cap,
                                           (size_t) w * sizeof(int32_t)) == 0;
        std::vector<double> want((size_t) (n_bid + 1));
        block_scores(pooled_h.data(), dead_h.data(), qidx_h.data() + (size_t) t * H * D, H, D, (int) s.idx_block,
                     n_kv, n_bid, want.data());
        for (int64_t b = 0; b <= n_bid; ++b) {
            const double g = scores_ph[(size_t) t * max_blocks + b];
            max_score_rel = std::max(max_score_rel, std::fabs(g - want[(size_t) b]) /
                                                           std::max(1.0, std::fabs(want[(size_t) b])));
        }
        const auto want_ids = select_cells(want.data(), n_kv, n_bid, (int) s.idx_block, s.idx_top_k);
        ids_cpu = ids_cpu && want_ids.size() == (size_t) w &&
                  std::memcmp(want_ids.data(), ids_ph.data() + t * cap, (size_t) w * sizeof(int32_t)) == 0;
    }
    std::printf("chain top_k %lld: score vs CPU double max rel %.3g\n", (long long) top_k, max_score_rel);
    expect(max_score_rel < 1e-5, "chain block scores match the CPU double reference");
    expect(ids_same, "decode and prefill select identical ids");
    expect(ids_cpu, "chain selected ids match the CPU double selection");

    const auto attn_dh = down(attn_d, (size_t) N * NH * HD);
    const auto attn_ph = down(attn_prompt, (size_t) N * NH * HD);
    const auto attn_fh = down(attn_fallback, (size_t) N * NH * HD);
    const auto kp_h = down(qS.kp, rows * HD), vp_h = down(qS.vp, rows * HD);
    const auto qcur_h = down(qcur_nr, (size_t) N * NH * HD);
    double rel_d = 0.0, rel_f = 0.0, rel_p = 0.0;
    for (int64_t t = 0; t < N; ++t) {
        const int64_t w = k::qsa_selection_width(t + 1, s);
        std::vector<int32_t> ids(ids_ph.begin() + t * cap, ids_ph.begin() + t * cap + w);
        const auto want = cpu_attn(std::vector<float>(qcur_h.begin() + t * NH * HD, qcur_h.begin() + (t + 1) * NH * HD),
                                   kp_h, vp_h, table_h, ids, (int) w, s);
        for (int i = 0; i < NH * HD; ++i) {
            const double den = std::max(1.0, std::fabs(want[(size_t) i]));
            rel_d = std::max(rel_d, std::fabs(attn_dh[(size_t) (t * NH * HD + i)] - want[(size_t) i]) / den);
            rel_f = std::max(rel_f, std::fabs(attn_fh[(size_t) (t * NH * HD + i)] - want[(size_t) i]) / den);
            rel_p = std::max(rel_p, std::fabs(attn_ph[(size_t) (t * NH * HD + i)] - want[(size_t) i]) / den);
        }
    }
    std::printf("chain top_k %lld attention vs CPU double: decode %.3g, decode-batch %.3g, prompt %.3g\n",
                (long long) top_k, rel_d, rel_f, rel_p);
    expect(rel_d < 1e-4, "decode attention matches the CPU double reference");
    expect(rel_f < 1e-4, "prefill decode-batch attention matches the CPU double reference");
    expect(rel_p < 2e-3, "prefill prompt attention matches the CPU double reference");

    cudaFree(raw); cudaFree(qraw); cudaFree(qfull); cudaFree(kcur); cudaFree(vcur);
    cudaFree(gamma); cudaFree(iqnorm); cudaFree(qnorm); cudaFree(knorm);
    cudaFree(steps); cudaFree(pos_q); cudaFree(pos_k); cudaFree(pos_i);
    cudaFree(kcur_nr); cudaFree(qcur_nr); cudaFree(qidx_nr);
    cudaFree(score1); cudaFree(ids_d); cudaFree(attn_d); cudaFree(scratch);
    cudaFree(scores_p); cudaFree(ids_p); cudaFree(attn_prompt); cudaFree(attn_fallback);
    for (Fp16State* x : {&dS, &qS}) {
        cudaFree(x->tail); cudaFree(x->dead); cudaFree(x->pooled); cudaFree(x->bpos);
        cudaFree(x->kp); cudaFree(x->vp); cudaFree(x->table);
    }
}

void fused_post_case(const k::QsaShapes& base_s, cudaStream_t cs) {
    k::QsaShapes s = base_s;
    constexpr int H = 16, D = 256;
    const int NH = (int) s.n_head, NKV = (int) s.n_head_kv, HD = (int) s.head_dim, P = (int) s.page_size;
    const int n = 5, max_cells = 32, TS = (int) (s.idx_block - 1) * D;
    const int pages = max_cells / P;
    const uint64_t rows = (uint64_t) pages * NKV * P;
    const int64_t max_blocks = max_cells / s.idx_block + 2;
    const k::RopeScaling scaling = k::rope_scaling();
    const float EPS = 1e-6f;
    std::mt19937 rng(404);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto rvec = [&](size_t N, float sc) {
        std::vector<float> v(N);
        for (auto& x : v) x = nd(rng) * sc;
        return v;
    };
    const auto raw_h = rvec((size_t) n * D, 2.f), qraw_h = rvec((size_t) n * H * D, 1.2f);
    const auto qfull_h = rvec((size_t) n * NH * 2 * HD, 1.2f);
    const auto kcur_h = rvec((size_t) n * NKV * HD, 1.2f), vcur_h = rvec((size_t) n * NKV * HD, 1.f);
    auto g_h = rvec((size_t) D, 0.2f), iqn_h = rvec((size_t) D, 0.2f), qn_h = rvec((size_t) HD, 0.2f),
         kn_h = rvec((size_t) HD, 0.2f);
    for (auto* v : {&g_h, &iqn_h, &qn_h, &kn_h}) for (auto& x : *v) x += 1.f;
    std::vector<int32_t> table_h((size_t) pages), steps_h((size_t) n * k::kStepCount);
    for (int i = 0; i < pages; ++i) table_h[(size_t) i] = i;
    for (int t = 0; t < n; ++t) k::qsa_step_fill(steps_h.data() + t * k::kStepCount, t, s);
    std::vector<int32_t> pq_h((size_t) n * NH), pk_h((size_t) n * NKV), pi_h((size_t) n * H);
    for (int t = 0; t < n; ++t) {
        for (int h = 0; h < NH; ++h) pq_h[(size_t) (t * NH + h)] = t;
        for (int h = 0; h < NKV; ++h) pk_h[(size_t) (t * NKV + h)] = t;
        for (int h = 0; h < H; ++h) pi_h[(size_t) (t * H + h)] = t;
    }
    float *raw = dalloc<float>(raw_h.size()), *qraw = dalloc<float>(qraw_h.size());
    float *qfull = dalloc<float>(qfull_h.size()), *kcur = dalloc<float>(kcur_h.size()),
          *vcur = dalloc<float>(vcur_h.size());
    float *g = dalloc<float>(g_h.size()), *iqn = dalloc<float>(iqn_h.size());
    float *qn = dalloc<float>(qn_h.size()), *kn = dalloc<float>(kn_h.size());
    int32_t* table = dalloc<int32_t>((size_t) pages);
    int32_t* steps = dalloc<int32_t>(steps_h.size());
    int32_t *pq = dalloc<int32_t>(pq_h.size()), *pk = dalloc<int32_t>(pk_h.size()), *pi = dalloc<int32_t>(pi_h.size());
    up(raw, raw_h); up(qraw, qraw_h); up(qfull, qfull_h); up(kcur, kcur_h); up(vcur, vcur_h);
    up(g, g_h); up(iqn, iqn_h); up(qn, qn_h); up(kn, kn_h);
    up(table, table_h); up(steps, steps_h); up(pq, pq_h); up(pk, pk_h); up(pi, pi_h);
    struct I8 {
        int8_t *kq, *vq;
        uint16_t *ks, *vs;
        float *tail, *dead, *pooled, *snap;
        int32_t* bpos;
    };
    auto make_i8 = [&]() -> I8 {
        return {dalloc<int8_t>(rows * HD), dalloc<int8_t>(rows * HD),
                dalloc<uint16_t>(rows * HD / k::KV_Q8_GROUP), dalloc<uint16_t>(rows * HD / k::KV_Q8_GROUP),
                dalloc<float>((size_t) TS), dalloc<float>((size_t) D), dalloc<float>((size_t) max_blocks * D),
                dalloc<float>((size_t) TS), dalloc<int32_t>(1)};
    };
    I8 F = make_i8(), S = make_i8();
    float *kcurF = dalloc<float>(kcur_h.size()), *kcurS = dalloc<float>(kcur_h.size());
    float *qcurF = dalloc<float>((size_t) n * NH * HD), *qcurS = dalloc<float>((size_t) n * NH * HD);
    float *qidxF = dalloc<float>(qraw_h.size()), *qidxS = dalloc<float>(qraw_h.size());
    ck(cudaMemcpy(kcurF, kcur, kcur_h.size() * 4, cudaMemcpyDeviceToDevice), "cpy");
    ck(cudaMemcpy(kcurS, kcur, kcur_h.size() * 4, cudaMemcpyDeviceToDevice), "cpy");
    ck(cudaMemcpy(qidxF, qraw, qraw_h.size() * 4, cudaMemcpyDeviceToDevice), "cpy");
    ck(cudaMemcpy(qidxS, qraw, qraw_h.size() * 4, cudaMemcpyDeviceToDevice), "cpy");

    k::QsaDecKvPost kp;
    kp.kcur = kcurF; kp.vcur = vcur; kp.pos_k = pk; kp.pos_stride = NKV; kp.k_norm = kn; kp.steps = steps;
    kp.k_q = F.kq; kp.v_q = F.vq; kp.k_scale = F.ks; kp.v_scale = F.vs; kp.page_table = table;
    kp.host.k_q = nullptr; kp.idx_raw = raw; kp.idx_k_norm = g; kp.tail = F.tail; kp.dead = F.dead;
    kp.pooled = F.pooled; kp.block_pos = F.bpos; kp.tail_snap = F.snap; kp.max_cells = max_cells; kp.eps = EPS;
    step("fused qsa_dec_kv_post 16x256");
    k::qsa_dec_kv_post(kp, n, s, scaling, cs);
    sync_step(cs, "fused qsa_dec_kv_post 16x256");
    k::QsaDecQPost qp;
    qp.q_full = qfull; qp.qcur = qcurF; qp.pos_q = pq; qp.q_norm = qn; qp.q_idx = qidxF; qp.pos_i = pi;
    qp.idx_q_norm = iqn; qp.eps = EPS;
    step("fused qsa_dec_q_post 16x256");
    k::qsa_dec_q_post(qp, n, s, scaling, cs);
    sync_step(cs, "fused qsa_dec_q_post 16x256");

    // separate kernels of the verify path
    step("fused separate copy_from_mapped");
    k::copy_from_mapped(S.snap, S.tail, TS, cs);
    sync_step(cs, "fused separate copy_from_mapped");
    step("fused separate K rms norm");
    k::native_qsa_rms_norm_weighted(kcurS, kn, kcurS, HD, n * NKV, EPS, cs);
    sync_step(cs, "fused separate K rms norm");
    step("fused separate K rope");
    k::native_rope_apply(kcurS, kcurS, n * NKV, HD, (int) s.n_rot, scaling, pk, cs);
    sync_step(cs, "fused separate K rope");
    for (int t = 0; t < n; ++t) {
        char label[128];
        std::snprintf(label, sizeof label, "fused separate kv_append_q8_step token %d", t);
        step(label);
        k::kv_append_q8_step(S.kq, S.vq, S.ks, S.vs, table, steps + t * k::kStepCount,
                             kcurS + t * NKV * HD, vcur + t * NKV * HD, s, cs, nullptr);
        sync_step(cs, label);
    }
    const k::QsaIndexerBuffers ib{S.tail, S.dead, S.pooled, S.bpos};
    for (int t = 0; t < n; ++t) {
        char label[128];
        std::snprintf(label, sizeof label, "fused separate native_qsa_indexer_append token %d", t);
        step(label);
        k::native_qsa_indexer_append(raw + t * D, steps + t * k::kStepCount + k::kStepPos, 0, g, EPS, ib, s, max_cells,
                                     scaling, cs);
        sync_step(cs, label);
    }
    step("fused separate Q split");
    ck(cudaMemcpy2DAsync(qcurS, (size_t) HD * 4, qfull, (size_t) HD * 2 * 4, (size_t) HD * 4, (size_t) (n * NH),
                         cudaMemcpyDeviceToDevice, cs), "split");
    sync_step(cs, "fused separate Q split");
    step("fused separate Q rms norm");
    k::native_qsa_rms_norm_weighted(qcurS, qn, qcurS, HD, n * NH, EPS, cs);
    sync_step(cs, "fused separate Q rms norm");
    step("fused separate Q rope");
    k::native_rope_apply(qcurS, qcurS, n * NH, HD, (int) s.n_rot, scaling, pq, cs);
    sync_step(cs, "fused separate Q rope");
    step("fused separate indexer Q rms norm");
    k::native_qsa_rms_norm_weighted(qidxS, iqn, qidxS, D, n * H, EPS, cs);
    sync_step(cs, "fused separate indexer Q rms norm");
    step("fused separate indexer Q rope");
    k::native_rope_apply(qidxS, qidxS, n * H, D, (int) s.n_rot, scaling, pi, cs);
    sync_step(cs, "fused separate indexer Q rope");
    ck(cudaDeviceSynchronize(), "sync fused");
    const bool ok = [&] {
        const size_t pn = (size_t) max_blocks * D;
        return down(F.kq, rows * HD) == down(S.kq, rows * HD) && down(F.vq, rows * HD) == down(S.vq, rows * HD) &&
               down(F.ks, rows * HD / k::KV_Q8_GROUP) == down(S.ks, rows * HD / k::KV_Q8_GROUP) &&
               down(F.vs, rows * HD / k::KV_Q8_GROUP) == down(S.vs, rows * HD / k::KV_Q8_GROUP) &&
               down(F.tail, TS) == down(S.tail, TS) && down(F.snap, TS) == down(S.snap, TS) &&
               down(F.dead, D) == down(S.dead, D) && down(F.pooled, pn) == down(S.pooled, pn) &&
               down(F.bpos, 1) == down(S.bpos, 1) && down(kcurF, kcur_h.size()) == down(kcurS, kcur_h.size()) &&
               down(qcurF, (size_t) n * NH * HD) == down(qcurS, (size_t) n * NH * HD) &&
               down(qidxF, qraw_h.size()) == down(qidxS, qraw_h.size());
    }();
    expect(ok, "16x256 fused kv_post and q_post are bitwise the separate verify kernels");

    // segment kv_post on one slot must match the solo call
    I8 T = make_i8();
    float* kcurT = dalloc<float>(kcur_h.size());
    ck(cudaMemcpy(kcurT, kcur, kcur_h.size() * 4, cudaMemcpyDeviceToDevice), "cpy");
    k::QsaSegSlot slot;
    slot.k_q = T.kq; slot.v_q = T.vq; slot.k_scale = T.ks; slot.v_scale = T.vs; slot.page_table = table;
    slot.tail = T.tail; slot.dead = T.dead; slot.pooled = T.pooled; slot.tail_snap = T.snap; slot.block_pos = T.bpos;
    slot.max_cells = max_cells;
    k::QsaSegSlot* d_slots = dalloc<k::QsaSegSlot>(1);
    ck(cudaMemcpy(d_slots, &slot, sizeof slot, cudaMemcpyHostToDevice), "slots");
    k::QsaSeg row{0, 0, n, 0}, seg{0, 0, n, 0};
    k::QsaSeg *d_rows = dalloc<k::QsaSeg>(1), *d_segs = dalloc<k::QsaSeg>(1);
    up(d_rows, std::vector<k::QsaSeg>{row}); up(d_segs, std::vector<k::QsaSeg>{seg});
    k::QsaSegTable tab{d_slots, d_rows, d_segs, n, 1};
    k::QsaDecKvPost ks;
    ks.kcur = kcurT; ks.vcur = vcur; ks.pos_k = pk; ks.pos_stride = NKV; ks.k_norm = kn; ks.steps = steps;
    ks.idx_raw = raw; ks.idx_k_norm = g; ks.tail_snap = T.snap; ks.max_cells = max_cells; ks.eps = EPS;
    step("fused qsa_dec_kv_post_seg 16x256");
    k::qsa_dec_kv_post_seg(ks, tab, n, s, scaling, cs);
    sync_step(cs, "fused qsa_dec_kv_post_seg 16x256");
    ck(cudaDeviceSynchronize(), "sync seg");
    const size_t pn = (size_t) max_blocks * D;
    expect(down(T.kq, rows * HD) == down(F.kq, rows * HD) && down(T.pooled, pn) == down(F.pooled, pn) &&
               down(T.snap, TS) == down(F.snap, TS) && down(kcurT, kcur_h.size()) == down(kcurF, kcur_h.size()),
           "16x256 segment kv_post is bitwise the solo fused kernel");
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("qsa_16x256_chain_parity: no CUDA device\n");
        return 77;
    }
    cudaStream_t cs = nullptr;
    ck(cudaStreamCreate(&cs), "stream");
    k::QsaShapes s = k::qsa_real_shapes();
    s.idx_n_head = 16;
    s.idx_dim = 256;
    chain_case(s, 2048, cs);
    chain_case(s, 8, cs);
    fused_post_case(s, cs);
    cudaStreamDestroy(cs);
    std::printf("qsa_16x256_chain_parity: %s\n", g_fail ? "FAIL" : "OK");
    return g_fail ? 1 : 0;
}
