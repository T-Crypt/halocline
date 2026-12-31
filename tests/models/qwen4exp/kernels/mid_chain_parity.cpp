// tests/models/qwen4exp/kernels/mid_chain_parity.cpp - the sm_89 mid chain (mid_chain_ada.cu) against the engine's unfused
// sequence of a GDN layer's middle, bit for bit on every output, with real geometry, random inputs and the packs'
// projection-type triples (Q8_0/Q8_0/Q8_0, Q6_K/Q6_K/Q6_K and the QFN packs' Q6_K/Q6_K/Q8_0); window-width invariance and
// the projection rows' independence of their place in the window; then the time per call, hot and cold, next to that
// sequence.  See ada_main.
//
//     build/mid_chain_parity [iters] [--a3b]      (--a3b: Qwen4-35B-A3B's GDN widths)
#include "halo/kernels/gdn_window.hpp"
#include "halo/models/qwen4exp/kernels/dense_tc.hpp"
#include "halo/models/qwen4exp/kernels/hc_fused.hpp"
#include "halo/models/qwen4exp/kernels/mid_chain.hpp"
#include "halo/kernels/native_mmvq.hpp"
#include "halo/kernels/pdl.hpp"
#include "halo/models/qwen4exp/kernels/verify_kernels.hpp"
#include "halo/kernels/wait_abort.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace K = halo::kernels;


namespace {
// Flash-Next by default; --a3b (compute capability 8.9 only) takes Qwen4-35B-A3B's GDN widths: n_embd 2048, 32 value heads.
constexpr int HC = 4, LR = 320, NE = 512, KT = 10, S = 128, HK = 16, TM = K::kMidChainMaxT;
int N = 2560, D = N * HC, HV = 48;
int C = 2 * HK * S + HV * S, ZV = HV * S, NQ = C, NZ = ZV, NO_IN = ZV;
void set_a3b() { N = 2048; D = N * HC; HV = 32; C = 2 * HK * S + HV * S; ZV = HV * S; NQ = C; NZ = ZV; NO_IN = ZV; }

#define CK(x) do { cudaError_t e_ = (x); if (e_) { std::printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

uint16_t bf16(float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16); }
uint16_t sane_half(std::mt19937& r) { const uint32_t v = r(); return (uint16_t) (((v >> 31) << 15) | ((5u + (v >> 10) % 5u) << 10) | (v & 0x3ffu)); }
template <typename V> V* upload(const std::vector<V>& h) {
    V* d;
    CK(cudaMalloc(&d, h.size() * sizeof(V) + 64));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(V), cudaMemcpyHostToDevice));
    return d;
}
std::vector<float> randn(size_t n, float sd, std::mt19937& r) {
    std::normal_distribution<float> nd(0.f, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(r);
    return v;
}
int sb_bytes(int type) { return type == 12 ? 144 : type == 13 ? 176 : type == 14 ? 210 : type == 21 ? 110 : type == 8 ? 272 : 136; }
// random super-blocks of a type with finite scales (d, and dmin for Q4_K / Q5_K; Q6_K's d is its last 2 bytes)
std::vector<uint8_t> rand_type_host(int type, size_t nb, std::mt19937& r) {
    const int sb = sb_bytes(type);
    std::vector<uint8_t> w(nb * sb);
    for (auto& v : w) v = (uint8_t) (r() & 0xff);
    for (size_t k = 0; k < nb; ++k) {
        const uint16_t h = sane_half(r), h2 = sane_half(r);
        if (type == 8) { for (int j = 0; j < 8; ++j) { const uint16_t hj = sane_half(r); std::memcpy(&w[k * sb + 34 * j], &hj, 2); } }   // eight Q8_0 blocks
        else if (type == 14) std::memcpy(&w[k * sb + 208], &h, 2);
        else { std::memcpy(&w[k * sb], &h, 2); if (type == 12 || type == 13) std::memcpy(&w[k * sb + 2], &h2, 2); }
    }
    return w;
}
struct Hc {   // the two reads' weights (shared by every layer)
    uint16_t *wd[2], *wu[2], *wi[2], *wr;
    float* wn[2];
};
struct Layer {
    uint8_t *wq, *wz, *wo;
    K::DecRecArgs rec;
    int tq, tz, to;
    std::vector<uint8_t> hq, hz, ho;   // host copies (CPU reference)
};
struct Bufs {
    float *R0, *R, *boM, *injB0, *injA, *injB, *mixed1, *mixed2, *lo, *rs, *xn, *qkv, *z, *hh, *gate, *beta, *yrec, *bo2, *logits, *wts;
    uint8_t *xq1, *xq2, *yq;
    int32_t* ids;
};

// Compute capability 8.9: the mid chain's kernel there against the engine's unfused sequence it runs
// (native_quantize_q8_1, dense_tc qkv, native_mmvq z, gdn_conv_l2_multi, gdn_ab_multi, gdn_step_norm_multi,
// native_quantize_q8_1, dense_tc out), bit for bit on every output, with real geometry, random inputs, the projection
// triples with an instance (8/8/8, 14/14/14, 14/14/8), the device's grid and smaller ones, and its z_dense_tc form
// against that sequence with z on dense_tc; window-width invariance and projection rows independent of their place in
// the window; then the time per call in a graph of 48 layers (cold: 8 distinct layers in turn; hot: one) next to the
// engine's sequence, and the pair phase next to its four kernels.
int ada_main(int iters) {
    K::mid_chain_ada_enable(true, false);
    K::mid_chain_init();
    std::mt19937 rng(23);
    auto zf = [&](size_t n) { return upload(std::vector<float>(n)); };
    float* x = upload(randn((size_t) TM * N, 1.f, rng));
    float *qkv = zf((size_t) TM * C), *z = zf((size_t) TM * ZV), *hh = zf((size_t) TM * C), *gate = zf((size_t) TM * HV),
          *beta = zf((size_t) TM * HV), *y = zf((size_t) TM * ZV), *bo = zf((size_t) TM * N);
    const size_t XQB = (size_t) TM * (N / 32) * 36, YQB = (size_t) TM * (ZV / 32) * 36;
    uint8_t* xq = upload(std::vector<uint8_t>(XQB));
    uint8_t* yq = upload(std::vector<uint8_t>(YQB));
    struct AL { uint8_t *wq, *wz, *wo; K::DecRecArgs rec; int tq, tz, to; };
    auto make = [&](int tq, int tz, int to) {
        AL w{};
        w.tq = tq; w.tz = tz; w.to = to;
        w.wq = upload(rand_type_host(tq, (size_t) NQ * (N / 256), rng));
        w.wz = upload(rand_type_host(tz, (size_t) NZ * (N / 256), rng));
        w.wo = upload(rand_type_host(to, (size_t) N * (NO_IN / 256), rng));
        K::DecRecArgs& a = w.rec;
        a.state = upload(randn((size_t) S * HV * S + (size_t) C * 3, 0.1f, rng));
        a.conv_w = upload(randn((size_t) C * 4, 0.5f, rng));
        std::vector<float> dt = randn(HV, 1.f, rng), sa(HV), gm(S);
        for (auto& v : sa) v = -std::exp(randn(1, 1.f, rng)[0]);
        for (auto& v : gm) v = 1.f + randn(1, 0.1f, rng)[0];
        a.dt = upload(dt); a.ssm_a = upload(sa); a.gamma = upload(gm);
        std::vector<uint16_t> wa((size_t) HV * N), wbt((size_t) HV * N);
        std::normal_distribution<float> nd3(0.f, 0.03f);
        for (auto& v : wa) v = bf16(nd3(rng));
        for (auto& v : wbt) v = bf16(nd3(rng));
        a.w_alpha = upload(wa); a.w_beta = upload(wbt);
        a.x = x; a.qkv = qkv; a.z = z; a.h = hh; a.gate = gate; a.beta = beta; a.y = y; a.yq = yq;
        a.C = C; a.n_embd = N; a.h_k = HK; a.h_v = HV; a.eps = 1e-6f;
        return w;
    };
    // the unfused sequence; pair: its first four kernels; zd: z on dense_tc
    auto seq = [&](const AL& w, int T, bool pair, bool zd, cudaStream_t s) {
        const K::DecRecArgs& a = w.rec;
        K::native_quantize_q8_1(x, xq, N, T, s);
        K::dense_tc(w.tq, w.wq, xq, qkv, N, C, T, s);
        if (!pair) K::gdn_conv_l2_multi(a.state + (size_t) S * HV * S, qkv, a.conv_w, hh, C, 2 * HK, a.eps, T, s, 0);
        K::gdn_ab_multi(x, a.w_alpha, a.w_beta, a.dt, a.ssm_a, gate, beta, N, HV, T, s);
        if (zd) K::dense_tc(w.tz, w.wz, xq, z, N, ZV, T, s);
        else K::native_mmvq(w.tz, w.wz, xq, z, N, ZV, T, s);
        if (pair) return;
        K::gdn_step_norm_multi(const_cast<float*>(a.state), hh, C, gate, beta, z, a.gamma, a.eps, y, HK, HV, T, nullptr, s, 0);
        K::native_quantize_q8_1(y, yq, ZV, T, s);
        K::dense_tc(w.to, w.wo, yq, bo, ZV, N, T, s);
    };
    int grid = 0;
    auto margs = [&](const AL& w, int T) {
        K::MidChainArgs m;
        m.T = T; m.xq = xq; m.wq = w.wq; m.wz = w.wz; m.wo = w.wo;
        m.type_q = w.tq; m.type_z = w.tz; m.type_o = w.to;
        m.rec = w.rec; m.bo = bo; m.ctas = grid;
        return m;
    };
    auto mid = [&](const AL& w, int T, bool pair_only, int ord, cudaStream_t s) {
        K::MidChainArgs m = margs(w, T);
        m.ord = ord; m.pair_only = pair_only;
        K::mid_chain(m, s);
    };
    const std::pair<void*, size_t> bufs[] = {{xq, XQB}, {qkv, (size_t) TM * C * 4}, {z, (size_t) TM * ZV * 4}, {hh, (size_t) TM * C * 4},
                                             {gate, (size_t) TM * HV * 4}, {beta, (size_t) TM * HV * 4}, {y, (size_t) TM * ZV * 4},
                                             {yq, YQB}, {bo, (size_t) TM * N * 4}};
    const char* names[] = {"xq", "qkv", "z", "h", "gate", "beta", "y", "yq", "bo"};
    // a token row's bytes of each output
    const size_t per_row[] = {(size_t) (N / 32) * 36, (size_t) C * 4, (size_t) ZV * 4, (size_t) C * 4, (size_t) HV * 4,
                              (size_t) HV * 4, (size_t) ZV * 4, (size_t) (ZV / 32) * 36, (size_t) N * 4};
    auto reset = [&] { for (const auto& [p, n] : bufs) CK(cudaMemset(p, 0x7f, n)); };
    auto snap = [&](int T) {
        std::vector<std::vector<uint8_t>> v;
        for (size_t k = 0; k < 9; ++k) {
            std::vector<uint8_t> h(per_row[k] * T);
            CK(cudaMemcpy(h.data(), bufs[k].first, h.size(), cudaMemcpyDeviceToHost));
            v.push_back(h);
        }
        return v;
    };
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    int bad = 0;
    struct Trip { int q, z, o; };
    const Trip trips[] = {{8, 8, 8}, {14, 14, 14}, {14, 14, 8}};   // the last: QFN-UD-IQ4_XS's 35 GDN layers
    std::vector<AL> layers;
    for (const Trip& t : trips) layers.push_back(make(t.q, t.z, t.o));
    {   // the output's q8_1 rows in the read's buffer: not covered (the output projection's cached loads)
        K::MidChainArgs m = margs(layers[0], 1);
        m.rec.yq = xq;
        if (K::mid_chain_supported(m)) { std::printf("sm_89: yq in xq accepted\n"); ++bad; }
    }
    for (const bool zd : {false, true}) for (const int gr : {0, 64, 20}) for (const AL& w : layers) {
        K::mid_chain_ada_enable(true, zd);
        grid = gr;
        if (!K::mid_chain_supported(margs(w, 1))) {
            std::printf("sm_89 grid %d types %d/%d/%d: not supported\n", gr, w.tq, w.tz, w.to); ++bad; continue;
        }
        size_t tot = 0;
        std::vector<size_t> perk(9, 0);
        for (int T = 1; T <= TM; ++T) {
            reset(); seq(w, T, false, zd, s); CK(cudaStreamSynchronize(s));
            const auto ref = snap(T);
            for (int it = 0; it < iters; ++it) {
                reset(); mid(w, T, false, 0, s); CK(cudaStreamSynchronize(s));
                const auto g = snap(T);
                for (size_t k = 0; k < ref.size(); ++k)
                    for (size_t j = 0; j < ref[k].size(); ++j) { const size_t d = ref[k][j] != g[k][j]; tot += d; perk[k] += d; }
            }
        }
        std::printf("sm_89 grid %3d types %2d/%2d/%2d z on %s: T1-T%d x%d vs the unfused sequence %zu differing bytes\n", gr,
                    w.tq, w.tz, w.to, zd ? "dense_tc   " : "native_mmvq", TM, iters, tot);
        if (tot) { std::printf("  differing bytes by output:"); for (size_t k = 0; k < perk.size(); ++k) std::printf(" %s %zu", names[k], perk[k]); std::printf("\n"); }
        bad += (int) tot;
    }
    grid = 0;
    K::mid_chain_ada_enable(true, false);
    if (K::wait_abort_code() != 0) { std::printf("sm_89: abort word %s\n", K::wait_abort_text(K::wait_abort_code()).c_str()); ++bad; }

    // window-width invariance: the layer is causal, so rows 0..T-1 at width T are the first T rows at width TM bit for
    // bit; and the projection rows (qkv, z) do not depend on the row's place in the window: row r of the TM window
    // equals row 0 of a one-row window holding row r's input
    for (const AL& w : layers) {
        reset();
        mid(w, TM, false, 0, s); CK(cudaStreamSynchronize(s));
        const auto wide = snap(TM);
        size_t dbad = 0, pbad = 0;
        for (int T = 1; T < TM; ++T) {
            reset();
            mid(w, T, false, 0, s); CK(cudaStreamSynchronize(s));
            const auto g = snap(T);
            for (size_t k = 0; k < wide.size(); ++k)
                for (size_t j = 0; j < per_row[k] * (size_t) T; ++j) dbad += wide[k][j] != g[k][j];
        }
        for (int r = 0; r < TM; ++r) {
            AL one = w;
            one.rec.x = x + (size_t) r * N;
            reset();
            mid(one, 1, false, 0, s); CK(cudaStreamSynchronize(s));
            const auto g = snap(1);
            for (const size_t k : {1u, 2u})   // qkv and z rows
                for (size_t j = 0; j < per_row[k]; ++j)
                    pbad += wide[k][(size_t) r * per_row[k] + j] != g[k][j];
        }
        std::printf("sm_89 types %2d/%2d/%2d: width invariance %zu differing bytes, projection position %zu\n",
                    w.tq, w.tz, w.to, dbad, pbad);
        bad += (int) (dbad + pbad);
    }

    // time per call in a graph of 48 layers
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto tname = [](int t) { return t == 8 ? "Q8_0" : t == 14 ? "Q6_K" : "?"; };
    for (size_t ti = 0; ti < sizeof(trips) / sizeof(trips[0]); ++ti) {
        const Trip& tr = trips[ti];
        std::vector<AL> cold;
        for (int i = 0; i < 8; ++i) cold.push_back(make(tr.q, tr.z, tr.o));
        const AL& hot = layers[ti];
        const double bytes = sb_bytes(tr.q) * (double) NQ * (N / 256) + sb_bytes(tr.z) * (double) NZ * (N / 256) +
                             sb_bytes(tr.o) * (double) N * (NO_IN / 256);
        for (const int T : {1, 2, 4, 8}) for (int cold_run = 1; cold_run >= 0; --cold_run) {
            enum { kEngine, kMid, kMidZd, kSeqPair, kMidPair, kModes };
            double us[kModes] = {};
            for (int m = 0; m < kModes; ++m) {
                reset();
                K::mid_chain_ada_enable(true, m == kMidZd);
                cudaGraph_t g; cudaGraphExec_t ge;
                CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
                for (int i = 0; i < 48; ++i) {
                    const AL& w = cold_run ? cold[(size_t) i % cold.size()] : hot;
                    if (m == kEngine) seq(w, T, false, false, s);
                    else if (m == kSeqPair) seq(w, T, true, false, s);
                    else mid(w, T, m == kMidPair, i, s);
                }
                CK(cudaStreamEndCapture(s, &g));
                CK(cudaGraphInstantiate(&ge, g, 0));
                for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(ge, s));
                CK(cudaStreamSynchronize(s));
                const int reps = 20;
                CK(cudaEventRecord(e0, s));
                for (int i = 0; i < reps; ++i) CK(cudaGraphLaunch(ge, s));
                CK(cudaEventRecord(e1, s));
                CK(cudaEventSynchronize(e1));
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                us[m] = 1e3 * ms / reps / 48;
                CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g));
            }
            std::printf("sm_89 %s/%s/%s T=%d %s (us per call, graph of 48): engine sequence %.2f, mid_chain %.2f "
                        "(%.1f%% of the engine's, %.0f GB/s of %.1f MB), z on dense_tc %.2f (%.1f%%); pair: 4 kernels %.2f, "
                        "mid_chain %.2f (%.1f%%)\n",
                        tname(tr.q), tname(tr.z), tname(tr.o), T, cold_run ? "cold" : "hot ", us[kEngine], us[kMid],
                        100.0 * us[kMid] / us[kEngine], bytes / us[kMid] / 1e3, bytes / 1e6, us[kMidZd],
                        100.0 * us[kMidZd] / us[kEngine], us[kSeqPair], us[kMidPair], 100.0 * us[kMidPair] / us[kSeqPair]);
        }
    }
    if (K::wait_abort_code() != 0) { std::printf("sm_89: abort word %s\n", K::wait_abort_text(K::wait_abort_code()).c_str()); ++bad; }
    K::mid_chain_ada_enable(true, false);
    std::printf(bad == 0 ? "mid_chain_parity (sm_89): bitwise\n" : "mid_chain_parity (sm_89): %d differing\n", bad);
    return bad != 0;
}
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool a3b = false;
    for (int i = 1; i < argc; ++i) if (std::strcmp(argv[i], "--a3b") == 0) a3b = true;
    if (a3b) { set_a3b(); std::printf("geometry: Qwen4-35B-A3B (n_embd %d, %d value heads)\n", N, HV); }
    const int iters = argc > 1 && argv[1][0] != '-' ? std::atoi(argv[1]) : 20;
    int dev = 0, major = 0, minor = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    CK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    if (major != 8 || minor != 9) { std::printf("mid_chain_parity: compute capability 8.9 only\n"); return 77; }
    return ada_main(iters);
}
