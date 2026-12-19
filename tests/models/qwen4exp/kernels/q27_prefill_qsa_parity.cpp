// tests/models/qwen4exp/kernels/q27_prefill_qsa_parity.cpp - the Q27 prompt-path QSA layer at n_embd 5120 with
// 4 KV heads (24 query heads, group 6): BF16 Q/K/V projections, K norm+RoPE, KV append, QSA prompt attention and
// the attention gate against a float64 CPU reference.  Exits 77 without a CUDA device.
#include "halo/kernels/bf16_bits.hpp"
#include "halo/kernels/bf16_proj.hpp"
#include "halo/models/qwen4exp/kernels/dims.hpp"
#include "halo/models/qwen4exp/kernels/qsa.hpp"
#include "halo/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "halo/models/qwen4exp/prefill/kernels.hpp"
#include "models/qwen4exp/prefill/common.hpp"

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
    std::printf(failures ? "q27_prefill_qsa_parity: FAILED\n" : "q27_prefill_qsa_parity: OK\n");
    return failures ? 1 : 0;
}
