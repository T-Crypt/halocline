// tests/models/nemotron_h/kernels_test.cpp - the NemotronH-MoE kernels against CPU references on random inputs at the
// real shapes (run with ctest -L gpu on the card).
#include "halo/models/nemotron_h/kernels.hpp"
#include "halo/kernels/bf16_bits.hpp"
#include "halo/kernels/f16_bits.hpp"
#include "halo/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace halo::models::nemotron_h;
namespace k = halo::models::nemotron_h::k;
using namespace k;

namespace {

int failures = 0;
std::mt19937 rng(1234);
std::uniform_real_distribution<float> uni(-1.0f, 1.0f);

template <class T>
T* dev(const std::vector<T>& v) {
    T* p = nullptr;
    if (cudaMalloc(&p, v.size() * sizeof(T)) != cudaSuccess) std::abort();
    if (!v.empty()) cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T>
T* dev_zero(size_t n) {
    T* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) std::abort();
    cudaMemset(p, 0, n * sizeof(T));
    return p;
}
template <class T>
void down(const T* p, std::vector<T>& v) { cudaMemcpy(v.data(), p, v.size() * sizeof(T), cudaMemcpyDeviceToHost); }

void check(const char* name, const std::vector<float>& a, const std::vector<float>& b, float tol) {
    double max_abs = 0.0, max_rel = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double) a[i] - (double) b[i]);
        max_abs = std::max(max_abs, d);
        const double denom = std::max(1.0, std::fabs((double) b[i]));
        max_rel = std::max(max_rel, d / denom);
    }
    const bool ok = max_abs <= tol || max_rel <= tol;
    if (!ok) {
        std::fprintf(stderr, "FAIL %s: max_abs %.3g max_rel %.3g (tol %.3g)\n", name, max_abs, max_rel, tol);
        ++failures;
    } else {
        std::printf("ok   %s: max_abs %.3g max_rel %.3g\n", name, max_abs, max_rel);
    }
}

void test_mamba() {
    const int T = 3, ld = k::kSsmProj;
    std::vector<float> proj((size_t) T * ld);
    for (float& v : proj) v = uni(rng);
    std::vector<float> w((size_t) k::kSsmConvDim * k::kSsmConv), b(k::kSsmConvDim), st((size_t) 3 * k::kSsmConvDim);
    for (float& v : w) v = uni(rng);
    for (float& v : b) v = uni(rng);
    for (float& v : st) v = uni(rng);
    std::vector<float> p0 = proj, st0 = st;
    // conv reference
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < k::kSsmConvDim; ++c) {
            const int off = t * ld + k::kSsmInner + c;
            const float cur = p0[off];
            float acc = b[c];
            acc += w[(size_t) c * k::kSsmConv + 0] * st0[0 * k::kSsmConvDim + c];
            acc += w[(size_t) c * k::kSsmConv + 1] * st0[1 * k::kSsmConvDim + c];
            acc += w[(size_t) c * k::kSsmConv + 2] * st0[2 * k::kSsmConvDim + c];
            acc += w[(size_t) c * k::kSsmConv + 3] * cur;
            st0[0 * k::kSsmConvDim + c] = st0[1 * k::kSsmConvDim + c];
            st0[1 * k::kSsmConvDim + c] = st0[2 * k::kSsmConvDim + c];
            st0[2 * k::kSsmConvDim + c] = cur;
            p0[off] = acc / (1.0f + std::exp(-acc));
        }
    float* dproj = dev(proj);
    float *dw = dev(w), *db = dev(b), *dst = dev(st);
    k::mamba_conv(dproj, T, ld, dw, db, dst, 0);
    cudaDeviceSynchronize();
    down(dproj, proj);
    down(dst, st);
    std::vector<float> got, want;
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < k::kSsmConvDim; ++c) {
            got.push_back(proj[t * ld + k::kSsmInner + c]);
            want.push_back(p0[t * ld + k::kSsmInner + c]);
        }
    check("mamba_conv xBC", got, want, 1e-5f);
    check("mamba_conv state", st, st0, 1e-5f);
    cudaFree(dproj); cudaFree(dw); cudaFree(db); cudaFree(dst);

    // scan + norm
    const int hd = k::kSsmHeadDim, hs = k::kSsmState, nh = k::kSsmHeads;
    std::vector<float> scan_in((size_t) T * ld);
    for (float& v : scan_in) v = uni(rng);
    std::vector<float> a(nh), dtb(nh), dd(nh), nw(k::kSsmInner);
    for (float& v : a) v = -std::fabs(uni(rng));
    for (float& v : dtb) v = uni(rng);
    for (float& v : dd) v = uni(rng);
    for (float& v : nw) v = uni(rng);
    std::vector<float> sst((size_t) nh * hd * hs);
    for (float& v : sst) v = uni(rng);
    std::vector<float> y_ref((size_t) T * k::kSsmInner), sst_ref = sst;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < nh; ++h) {
            const int grp = h / (nh / k::kSsmGroups);
            float z = scan_in[t * ld + k::kSsmDtOff + h] + dtb[h];
            const float dt = z > 20.0f ? z : std::log1p(std::exp(z));
            const float dA = std::exp(dt * a[h]);
            for (int d = 0; d < hd; ++d) {
                const float x = scan_in[t * ld + k::kSsmInner + h * hd + d];
                float acc = 0.0f;
                for (int s = 0; s < hs; ++s) {
                    const float B = scan_in[t * ld + 2 * k::kSsmInner + grp * hs + s];
                    const float C = scan_in[t * ld + 2 * k::kSsmInner + k::kSsmGroups * hs + grp * hs + s];
                    float& S = sst_ref[((size_t) h * hd + d) * hs + s];
                    S = S * dA + dt * B * x;
                    acc += C * S;
                }
                y_ref[t * k::kSsmInner + h * hd + d] = acc + dd[h] * x;
            }
        }
    float* dscan = dev(scan_in);
    float *da = dev(a), *ddtb = dev(dtb), *ddd = dev(dd), *dsst = dev(sst);
    float* dy = dev_zero<float>((size_t) T * k::kSsmInner);
    k::mamba_scan(dscan, T, ld, da, ddtb, ddd, dsst, dy, 0);
    cudaDeviceSynchronize();
    std::vector<float> y_got((size_t) T * k::kSsmInner);
    down(dy, y_got);
    down(dsst, sst);
    check("mamba_scan y", y_got, y_ref, 1e-4f);
    check("mamba_scan state", sst, sst_ref, 1e-4f);

    std::vector<float> y_norm = y_ref;
    for (int t = 0; t < T; ++t)
        for (int g = 0; g < k::kSsmGroups; ++g) {
            const int base = g * (k::kSsmInner / k::kSsmGroups);
            const int gs = k::kSsmInner / k::kSsmGroups;
            std::vector<float> v(gs);
            double ss = 0;
            for (int i = 0; i < gs; ++i) {
                const int c = base + i;
                const float z = scan_in[t * ld + c];
                v[i] = y_ref[t * k::kSsmInner + c] * (z / (1.0f + std::exp(-z)));
                ss += (double) v[i] * v[i];
            }
            const float rms = (float) (1.0 / std::sqrt(ss / gs + kEps));
            for (int i = 0; i < gs; ++i) y_norm[t * k::kSsmInner + base + i] = v[i] * rms * nw[base + i];
        }
    float* dnw = dev(nw);
    k::mamba_norm(dy, dscan, ld, dnw, T, 0);
    cudaDeviceSynchronize();
    down(dy, y_got);
    check("mamba_norm", y_got, y_norm, 1e-5f);
    cudaFree(dscan); cudaFree(da); cudaFree(ddtb); cudaFree(ddd); cudaFree(dsst); cudaFree(dy); cudaFree(dnw);
}

void test_attention() {
    const int T = 3, pos0 = 2;
    const int cells = pos0 + T;
    const int AQ = k::kAttnHead * k::kAttnDim, KV = k::kAttnKv * k::kAttnDim;
    std::vector<float> q(T * AQ), kk(T * KV), vv(T * KV);
    for (float& v : q) v = uni(rng);
    for (float& v : kk) v = uni(rng);
    for (float& v : vv) v = uni(rng);
    std::vector<uint16_t> hk(cells * KV), hv(cells * KV);
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < KV; ++c) {
            hk[(pos0 + t) * KV + c] = halo::kernels::f16_from_f32(kk[t * KV + c]);
            hv[(pos0 + t) * KV + c] = halo::kernels::f16_from_f32(vv[t * KV + c]);
        }
    float* dq = dev(q);
    uint16_t *dk = dev_zero<uint16_t>(cells * KV), *dv = dev_zero<uint16_t>(cells * KV);
    // kv_store from the input k/v
    float* dkin = dev(kk);
    float* dvin = dev(vv);
    k::kv_store(dkin, dvin, dk, dv, T, pos0, 0);
    cudaDeviceSynchronize();
    std::vector<uint16_t> hk_got(cells * KV), hv_got(cells * KV);
    down(dk, hk_got);
    down(dv, hv_got);
    if (hk_got != hk || hv_got != hv) {
        std::fprintf(stderr, "FAIL kv_store\n");
        ++failures;
    } else {
        std::printf("ok   kv_store\n");
    }
    float* dout = dev_zero<float>(T * AQ);
    k::nope_attn(dq, dk, dv, dout, T, pos0, 0);
    cudaDeviceSynchronize();
    std::vector<float> got(T * AQ);
    down(dout, got);
    // CPU reference using the fp16-rounded cache values
    std::vector<float> want(T * AQ);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < k::kAttnHead; ++h) {
            const int kvh = h / (k::kAttnHead / k::kAttnKv);
            std::vector<double> acc(k::kAttnDim, 0.0);
            double mx = -1e300;
            std::vector<double> sc(t + pos0 + 1);
            for (int c = 0; c <= pos0 + t; ++c) {
                double dot = 0;
                for (int d = 0; d < k::kAttnDim; ++d)
                    dot += (double) q[(t * k::kAttnHead + h) * k::kAttnDim + d] *
                           halo::kernels::f32_from_f16(hk[c * KV + kvh * k::kAttnDim + d]);
                sc[c] = dot * k::kAttnScale;
                mx = std::max(mx, sc[c]);
            }
            double z = 0;
            for (int c = 0; c <= pos0 + t; ++c) {
                sc[c] = std::exp(sc[c] - mx);
                z += sc[c];
            }
            for (int c = 0; c <= pos0 + t; ++c)
                for (int d = 0; d < k::kAttnDim; ++d)
                    acc[d] += sc[c] / z * halo::kernels::f32_from_f16(hv[c * KV + kvh * k::kAttnDim + d]);
            for (int d = 0; d < k::kAttnDim; ++d) want[(t * k::kAttnHead + h) * k::kAttnDim + d] = (float) acc[d];
        }
    check("nope_attn", got, want, 2e-3f);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dkin); cudaFree(dvin); cudaFree(dout);
}

void test_moe_and_misc() {
    const int T = 3, E = k::kExperts, K = k::kTopK, D = 32;
    std::vector<float> logits(T * E), bias(E);
    for (float& v : logits) v = uni(rng);
    for (float& v : bias) v = uni(rng);
    std::vector<int> sel_ref(T * K);
    std::vector<float> w_ref(T * K);
    for (int t = 0; t < T; ++t) {
        std::vector<std::pair<float, int>> ch(E);
        std::vector<float> sc(E);
        for (int e = 0; e < E; ++e) {
            const float p = 1.0f / (1.0f + std::exp(-logits[t * E + e]));
            sc[e] = p;
            ch[e] = {p + bias[e], e};
        }
        std::sort(ch.begin(), ch.end(), [](auto& a, auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
        float sum = 0;
        for (int j = 0; j < K; ++j) sum += sc[ch[j].second];
        for (int j = 0; j < K; ++j) {
            sel_ref[t * K + j] = ch[j].second;
            w_ref[t * K + j] = sc[ch[j].second] / (sum + 1e-20f) * kRoutedScale;
        }
    }
    float *dl = dev(logits), *db = dev(bias);
    int32_t* dsel = dev_zero<int32_t>(T * K);
    float* dw = dev_zero<float>(T * K);
    k::moe_route(dl, db, T, E, K, kRoutedScale, dsel, dw, 0);
    cudaDeviceSynchronize();
    std::vector<int32_t> sel(T * K);
    std::vector<float> wgot(T * K);
    down(dsel, sel);
    down(dw, wgot);
    double wdiff = 0;
    for (int i = 0; i < T * K; ++i) {
        if (sel[i] != sel_ref[i]) { std::fprintf(stderr, "FAIL moe_route id %d: %d vs %d\n", i, sel[i], sel_ref[i]); ++failures; }
        wdiff = std::max(wdiff, (double) std::fabs(wgot[i] - w_ref[i]));
    }
    if (wdiff > 1e-5) { std::fprintf(stderr, "FAIL moe_route weights %.3g\n", wdiff); ++failures; }
    else std::printf("ok   moe_route (weight max_abs %.3g)\n", wdiff);

    int32_t *dbounds = dev_zero<int32_t>(E + 1), *drow = dev_zero<int32_t>(T * K);
    int32_t *dsrc = dev_zero<int32_t>(T * K), *dexp = dev_zero<int32_t>(T * K);
    k::moe_plan(dsel, T, K, E, dbounds, drow, dsrc, dexp, 0);
    cudaDeviceSynchronize();
    std::vector<int32_t> bounds(E + 1), row_of(T * K), src(T * K), ex(T * K);
    down(dbounds, bounds); down(drow, row_of); down(dsrc, src); down(dexp, ex);
    bool ok = bounds[0] == 0 && bounds[E] == T * K;
    for (int e = 0; e < E; ++e) {
        for (int r = bounds[e]; r < bounds[e + 1]; ++r) ok = ok && ex[r] == e;
        int n = bounds[e + 1] - bounds[e];
        int cnt = 0;
        for (int i = 0; i < T * K; ++i) cnt += sel[i] == e;
        ok = ok && n == cnt;
    }
    for (int i = 0; i < T * K; ++i) {
        const int r = row_of[i];
        ok = ok && r >= 0 && r < T * K;
        ok = ok && ex[r] == sel[i] && src[r] == i / K;
    }
    if (!ok) { std::fprintf(stderr, "FAIL moe_plan\n"); ++failures; }
    else std::printf("ok   moe_plan\n");
    {
        int32_t *fs = dev_zero<int32_t>(T * K), *fb = dev_zero<int32_t>(E + 1), *fr = dev_zero<int32_t>(T * K);
        int32_t *ft = dev_zero<int32_t>(T * K), *fe = dev_zero<int32_t>(T * K);
        float* fw = dev_zero<float>(T * K);
        k::moe_route_plan(dl, db, T, E, K, kRoutedScale, fs, fw, fb, fr, ft, fe, 0);
        cudaDeviceSynchronize();
        std::vector<int32_t> fsv(T * K), fbv(E + 1), frv(T * K), ftv(T * K), fev(T * K);
        std::vector<float> fwv(T * K);
        down(fs, fsv); down(fw, fwv); down(fb, fbv); down(fr, frv); down(ft, ftv); down(fe, fev);
        bool same = std::memcmp(fsv.data(), sel.data(), fsv.size() * 4) == 0 &&
                    std::memcmp(fbv.data(), bounds.data(), fbv.size() * 4) == 0 &&
                    std::memcmp(frv.data(), row_of.data(), frv.size() * 4) == 0 &&
                    std::memcmp(ftv.data(), src.data(), ftv.size() * 4) == 0 &&
                    std::memcmp(fev.data(), ex.data(), fev.size() * 4) == 0;
        double wd = 0;
        for (int i = 0; i < T * K; ++i) wd = std::max(wd, (double) std::fabs(fwv[i] - wgot[i]));
        if (!same || wd > 1e-6) { std::fprintf(stderr, "FAIL moe_route_plan same=%d wdiff=%.3g\n", (int) same, wd); ++failures; }
        else std::printf("ok   moe_route_plan (weight max_abs %.3g)\n", wd);
        cudaFree(fs); cudaFree(fw); cudaFree(fb); cudaFree(fr); cudaFree(ft); cudaFree(fe);
    }

    std::vector<float> downv((size_t) T * K * D), shared(T * D), out_ref(T * D);
    for (float& v : downv) v = uni(rng);
    for (float& v : shared) v = uni(rng);
    for (int t = 0; t < T; ++t)
        for (int d = 0; d < D; ++d) {
            float v = shared[t * D + d];
            for (int s = 0; s < K; ++s) v += w_ref[t * K + s] * downv[(size_t) row_of[t * K + s] * D + d];
            out_ref[t * D + d] = v;
        }
    float *dd = dev(downv), *dsh = dev(shared), *dout = dev_zero<float>(T * D);
    k::moe_combine(dd, drow, dw, dsh, T, K, D, dout, 0);
    cudaDeviceSynchronize();
    std::vector<float> out_got(T * D);
    down(dout, out_got);
    check("moe_combine", out_got, out_ref, 1e-4f);

    // relu2
    std::vector<float> rx(17);
    for (float& v : rx) v = uni(rng);
    std::vector<float> rr = rx;
    for (float& v : rr) { const float t = v > 0 ? v : 0; v = t * t; }
    float* drx = dev(rx);
    k::relu2_inplace(drx, rx.size(), 0);
    cudaDeviceSynchronize();
    down(drx, rx);
    check("relu2", rx, rr, 1e-6f);

    // f32 matvec and embedding gather
    const int NI = 17, NO = 8;
    std::vector<float> W(NO * NI), x(T * NI), y_ref(T * NO), y_got(T * NO);
    for (float& v : W) v = uni(rng);
    for (float& v : x) v = uni(rng);
    for (int t = 0; t < T; ++t)
        for (int o = 0; o < NO; ++o) {
            float a = 0;
            for (int i = 0; i < NI; ++i) a += W[o * NI + i] * x[t * NI + i];
            y_ref[t * NO + o] = a;
        }
    float *dW = dev(W), *dx = dev(x), *dy = dev_zero<float>(T * NO);
    k::f32_matvec(dW, dx, dy, T, NI, NO, 0);
    cudaDeviceSynchronize();
    down(dy, y_got);
    check("f32_matvec", y_got, y_ref, 1e-5f);

    std::vector<uint16_t> table(4 * NI);
    for (uint16_t& v : table) v = halo::kernels::bf16_from_f32(uni(rng));
    std::vector<int32_t> toks = {2, 0};
    std::vector<float> eg_ref = {halo::kernels::f32_from_bf16(table[2 * NI + 0]), halo::kernels::f32_from_bf16(table[2 * NI + NI - 1]),
                                 halo::kernels::f32_from_bf16(table[0 * NI + 0]), halo::kernels::f32_from_bf16(table[0 * NI + NI - 1])};
    uint16_t* dtab = dev(table);
    int32_t* dtok = dev(toks);
    float* deg = dev_zero<float>(2 * NI);
    k::embed_gather(dtok, dtab, 2, NI, deg, 0);
    cudaDeviceSynchronize();
    std::vector<float> eg(2 * NI);
    down(deg, eg);
    const float eg_check[4] = {eg[0], eg[NI - 1], eg[NI], eg[2 * NI - 1]};
    check("embed_gather", std::vector<float>(eg_check, eg_check + 4), eg_ref, 0.0f);
    (void) dw;
}


void test_moe_gemv() {
    // grouped expert GEMV (IQ4_NL, Q8_0) must give the same row as native_mmvq on the same matrix and activation
    for (int ty : {20, 8}) {
        cudaStream_t st = nullptr;
        cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
        const int n_in = 256, n_out = 37, experts = 4;
        const size_t row_bytes = (size_t) (n_in / 32) * (ty == 20 ? 18 : 34);
        const size_t ex_bytes = row_bytes * n_out;
        std::vector<uint8_t> w(ex_bytes * experts, 0);
        const int blocks_per_row = n_in / 32;
        for (int e = 0; e < experts; ++e)
            for (int r = 0; r < n_out; ++r)
                for (int b = 0; b < blocks_per_row; ++b) {
                    uint8_t* blk = w.data() + e * ex_bytes + ((size_t) r * blocks_per_row + b) * (ty == 20 ? 18 : 34);
                    const float sc = 0.01f * (1.0f + (rng() % 7));
                    if (ty == 20) {
                        const uint16_t h = halo::kernels::f16_from_f32(sc);
                        std::memcpy(blk, &h, 2);
                        for (int i = 0; i < 16; ++i) blk[2 + i] = (uint8_t) (rng() & 0xff);
                    } else {
                        const uint16_t h = halo::kernels::f16_from_f32(sc);
                        std::memcpy(blk, &h, 2);
                        for (int i = 0; i < 32; ++i) blk[2 + i] = (uint8_t) ((int) (rng() % 255) - 127);
                    }
                }
        std::vector<float> xin(n_in);
        for (float& v : xin) v = uni(rng);
        std::vector<uint8_t> xq((size_t) (n_in / 32) * 36);
        uint8_t* dW = dev(w);
        uint8_t* dX = dev(xq);
        float* dXf = dev(xin);
        halo::kernels::native_quantize_q8_1(dXf, dX, n_in, 1, st);
        cudaStreamSynchronize(st);
        down(dX, xq);
        // reference: native_mmvq on expert 2's slice
        float* dref = dev_zero<float>(n_out);
        halo::kernels::native_mmvq(ty, dW + 2 * ex_bytes, dX, dref, n_in, n_out, 1, st);
        std::vector<float> ref(n_out);
        cudaStreamSynchronize(st);
        down(dref, ref);
        // grouped: 3 entries, entry 1 uses expert 2 and input row 0
        std::vector<int32_t> eof = {0, 2, 1};
        std::vector<int32_t> stok = {0, 0, 0};
        int32_t *dE = dev(eof), *dS = dev(stok);
        float* dY = dev_zero<float>(3 * n_out);
        k::moe_gemv(ty, dW, ex_bytes, dE, dS, dX, n_in, n_out, 3, dY, st);
        cudaStreamSynchronize(st);
        std::vector<float> got(3 * n_out);
        down(dY, got);
        std::vector<float> row(got.begin() + n_out, got.begin() + 2 * n_out);
        check(ty == 20 ? "moe_gemv IQ4_NL" : "moe_gemv Q8_0", row, ref, 0.0f);
        cudaFree(dW); cudaFree(dX); cudaFree(dXf); cudaFree(dref); cudaFree(dE); cudaFree(dS); cudaFree(dY);
        cudaStreamDestroy(st);
    }
}


void test_attention_split() {
    // one decode row through the split-K/grouped-head kernel against the CPU reference
    const int pos0 = 70, cells = pos0 + 1;
    const int AQ = k::kAttnHead * k::kAttnDim, KV = k::kAttnKv * k::kAttnDim;
    std::vector<float> q(AQ), kk(KV), vv(KV);
    for (float& v : q) v = uni(rng);
    for (float& v : kk) v = uni(rng);
    for (float& v : vv) v = uni(rng);
    std::vector<uint16_t> hk(cells * KV), hv(cells * KV);
    for (int c = 0; c < cells; ++c)
        for (int i = 0; i < KV; ++i) {
            hk[c * KV + i] = halo::kernels::f16_from_f32(uni(rng));
            hv[c * KV + i] = halo::kernels::f16_from_f32(uni(rng));
        }
    float *dq = dev(q), *dkf = dev(kk), *dvf = dev(vv);
    uint16_t *dk = dev(hk), *dv = dev(hv);
    k::kv_store(dkf, dvf, dk, dv, 1, pos0, 0);
    cudaDeviceSynchronize();
    down(dk, hk);
    down(dv, hv);
    float* dscratch = dev_zero<float>(nope_attn_scratch_floats());
    float* dout = dev_zero<float>(AQ);
    k::nope_attn(dq, dk, dv, dout, 1, pos0, 0, nullptr, dscratch);
    cudaDeviceSynchronize();
    std::vector<float> got(AQ), want(AQ);
    down(dout, got);
    for (int h = 0; h < k::kAttnHead; ++h) {
        const int kvh = h / (k::kAttnHead / k::kAttnKv);
        std::vector<double> acc(k::kAttnDim, 0.0), sc(cells);
        double mx = -1e300;
        for (int c = 0; c < cells; ++c) {
            double dot = 0;
            for (int d = 0; d < k::kAttnDim; ++d)
                dot += (double) q[h * k::kAttnDim + d] *
                       halo::kernels::f32_from_f16(hk[c * KV + kvh * k::kAttnDim + d]);
            sc[c] = dot * k::kAttnScale;
            mx = std::max(mx, sc[c]);
        }
        double z = 0;
        for (int c = 0; c < cells; ++c) { sc[c] = std::exp(sc[c] - mx); z += sc[c]; }
        for (int c = 0; c < cells; ++c)
            for (int d = 0; d < k::kAttnDim; ++d)
                acc[d] += sc[c] / z * halo::kernels::f32_from_f16(hv[c * KV + kvh * k::kAttnDim + d]);
        for (int d = 0; d < k::kAttnDim; ++d) want[h * k::kAttnDim + d] = (float) acc[d];
    }
    check("nope_attn split 71", got, want, 2e-3f);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dkf); cudaFree(dvf); cudaFree(dscratch); cudaFree(dout);
}

}  // namespace

int main() {
    test_attention_split();
    test_moe_gemv();
    test_mamba();
    test_attention();
    test_moe_and_misc();
    if (failures) {
        std::fprintf(stderr, "%d kernel checks failed\n", failures);
        return 1;
    }
    std::printf("all nemotron_h kernel checks passed\n");
    return 0;
}
