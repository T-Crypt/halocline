// tests/models/qwen4exp/kernels/q27_ple_postops_parity.cpp - the PLE post-ops (native_ple_postops,
// native_ple_postops_batch and native_ple_window) at Q27 (n_embd 5120 / hc_dim 20480, 320-value PLE head) and the
// window at Flash-Next (n_embd 2560 / hc_dim 10240, 160), against a float64 CPU reference of the same arithmetic.
// Exits 77 with no CUDA device.
#include "halo/models/qwen4exp/kernels/dims.hpp"
#include "halo/models/qwen4exp/kernels/ngram.hpp"
#include "halo/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "halo/models/qwen4exp/kernels/ple.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = halo::kernels;
namespace d = k::qwen4exp_dims;

namespace {
constexpr int N = d::Q27::N, H = d::Q27::HC, D = N * H, HD = k::PLE_HEAD_DIM_MAX;
constexpr int KERN = k::PLE_CONV_KERNEL, HIST = k::NG_HIST;
static_assert(N / k::PLE_N_HEADS == HD, "the Q27 PLE head width is 320");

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
double halff(uint16_t h) { return (double) __half2float(__ushort_as_half(h)); }
uint16_t to_half(float f) { return __half_as_ushort(__float2half(f)); }

// normalized L1 against the reference magnitude, and the largest relative element error
bool close(const std::vector<float>& got, const std::vector<double>& want, double tol, const char* name, double* rel = nullptr) {
    double num = 0, mag = 0, worst = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(want[i])) {
            std::printf("   %s: non-finite value at %zu\n", name, i);
            return false;
        }
        const double e = std::fabs((double) got[i] - want[i]);
        num += e; mag += std::fabs(want[i]);
        worst = std::max(worst, e / (std::fabs(want[i]) > 1e-8 ? std::fabs(want[i]) : 1e-8));
    }
    const double r = num / (mag > 1e-30 ? mag : 1e-30);
    if (rel) *rel = r;
    if (!(r <= tol)) {
        std::printf("   %s: relative L1 %.3e (limit %.1e), worst element %.3e\n", name, r, tol, worst);
        return false;
    }
    return true;
}

struct Ref {
    std::vector<double> norm(const std::vector<double>& x, const std::vector<float>& g) const {
        std::vector<double> y(D);
        for (int h = 0; h < H; ++h) {
            double ss = 0;
            for (int i = 0; i < N; ++i) { const double v = x[(size_t) h * N + i]; ss += v * v; }
            const double scale = 1.0 / std::sqrt(ss / N + (double) k::NG_RMS_EPS);
            for (int i = 0; i < N; ++i) {
                const size_t c = (size_t) h * N + i;
                y[c] = scale * x[c] * (double) g[c];
            }
        }
        return y;
    }
    // one native_ple_postops row; returns key, gate, gated, normalized, conv, result
    struct Out { std::vector<double> key, gate, gated, normalized, conv, result; };
    Out post(const std::vector<float>& key_f, const std::vector<float>& hidden_f, const std::vector<float>& value_f,
             const std::vector<float>& hist_f, const std::vector<float>& nk, const std::vector<float>& nq,
             const std::vector<float>& nc, const std::vector<uint16_t>& conv) const {
        std::vector<double> x(D), hid(D), val(N);
        for (int i = 0; i < D; ++i) { x[i] = key_f[i]; hid[i] = hidden_f[i]; }
        for (int i = 0; i < N; ++i) val[i] = value_f[i];
        Out o;
        o.key = norm(x, nk);
        const auto qn = norm(hid, nq);
        o.gate.resize(H);
        for (int h = 0; h < H; ++h) {
            double s = 0;
            for (int i = 0; i < N; ++i) s += o.key[(size_t) h * N + i] * qn[(size_t) h * N + i];
            s /= std::sqrt((double) N);
            const double mag = std::sqrt(std::max(std::fabs(s), 1e-6));
            const double sign = (s > 0) - (s < 0);
            o.gate[h] = 1.0 / (1.0 + std::exp(-sign * mag));
        }
        o.gated.resize(D);
        for (int h = 0; h < H; ++h)
            for (int i = 0; i < N; ++i) o.gated[(size_t) h * N + i] = val[i] * o.gate[h];
        o.normalized = norm(o.gated, nc);
        o.conv.resize(D); o.result.resize(D);
        for (int c = 0; c < D; ++c) {
            double sum = 0;
            for (int tap = 0; tap < KERN; ++tap) {
                const double xv = tap == KERN - 1 ? o.normalized[c] : (double) hist_f[(size_t) c * HIST + 3 * tap];
                sum += xv * halff(conv[(size_t) c * KERN + tap]);
            }
            o.conv[c] = sum;
            o.result[c] = (double) hidden_f[c] + o.gated[c] + sum / (1.0 + std::exp(-sum));
        }
        return o;
    }
    static void advance(std::vector<double>& hist, const std::vector<double>& normalized) {
        for (int c = 0; c < D; ++c) {
            double* col = hist.data() + (size_t) c * HIST;
            for (int r = 0; r + 1 < HIST; ++r) col[r] = col[r + 1];
            col[HIST - 1] = normalized[c];
        }
    }
};

template <int N>
void window_case(const char* label, k::Qwen4Shape shape) {
    constexpr int H = 4, D = N * H, MT = 3;
    static_assert(N / k::PLE_N_HEADS == (N == 5120 ? 320 : 160), "the shape's PLE head width");
    k::set_active_shape(shape);
    std::mt19937 rng(2727u + (unsigned) N);
    std::normal_distribution<float> ndist(0.f, 1.f);
    auto randv = [&](size_t n, float sc) { std::vector<float> v(n); for (auto& x : v) x = sc * ndist(rng); return v; };
    const auto nk = randv(D, 0.2f), nq = randv(D, 0.2f), nc = randv(D, 0.2f);
    std::vector<uint16_t> conv(4 * (size_t) D);
    for (auto& w : conv) w = to_half(0.3f * ndist(rng));
    const auto key = randv((size_t) MT * D, 0.5f), value = randv((size_t) MT * N, 0.5f),
               hist = randv((size_t) HIST * D, 1.0f), R = randv((size_t) MT * D, 1.0f),
               bo = randv((size_t) MT * N, 0.5f), inj = randv((size_t) MT * H, 1.0f);
    float *d_key = dalloc<float>((size_t) MT * D), *d_value = dalloc<float>((size_t) MT * N),
          *d_hist = dalloc<float>((size_t) HIST * D), *d_R = dalloc<float>((size_t) MT * D),
          *d_bo = dalloc<float>((size_t) MT * N), *d_inj = dalloc<float>((size_t) MT * H),
          *d_nk = dalloc<float>(D), *d_nq = dalloc<float>(D), *d_nc = dalloc<float>(D);
    uint16_t* d_conv = dalloc<uint16_t>(conv.size());
    float* d_scratch = dalloc<float>(2 * (size_t) MT * D);
    float* d_snap = dalloc<float>((size_t) MT * HIST * D);
    up(d_key, key); up(d_value, value); up(d_hist, hist); up(d_R, R); up(d_bo, bo); up(d_inj, inj);
    up(d_nk, nk); up(d_nq, nq); up(d_nc, nc); up(d_conv, conv);
    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    k::PleWeights w;
    w.norm_key = d_nk; w.norm_query = d_nq; w.norm_conv = d_nc; w.conv1d_f16 = d_conv;
    k::PleWindowArgs a;
    a.R = d_R; a.block_out = d_bo; a.inject = d_inj; a.key = d_key; a.value = d_value; a.history = d_hist;
    a.hist_snap = d_snap; a.scratch = d_scratch; a.T = MT;
    k::native_ple_window(a, w, st);
    ck(cudaStreamSynchronize(st), "window sync");

    auto norm = [&](const std::vector<double>& x, const std::vector<float>& g) {
        std::vector<double> y(D);
        for (int h = 0; h < H; ++h) {
            double ss = 0;
            for (int i = 0; i < N; ++i) { const double v = x[(size_t) h * N + i]; ss += v * v; }
            const double scale = 1.0 / std::sqrt(ss / N + (double) k::NG_RMS_EPS);
            for (int i = 0; i < N; ++i) {
                const size_t c = (size_t) h * N + i;
                y[c] = scale * x[c] * (double) g[c];
            }
        }
        return y;
    };
    std::vector<double> h((size_t) HIST * D);
    for (size_t i = 0; i < h.size(); ++i) h[i] = hist[i];
    std::vector<double> want_R, want_snap, current_norm((size_t) MT * D);
    for (int t = 0; t < MT; ++t) {
        std::vector<float> Rf(R.begin() + (size_t) t * D, R.begin() + (size_t) (t + 1) * D);
        std::vector<float> bof(bo.begin() + (size_t) t * N, bo.begin() + (size_t) (t + 1) * N);
        std::vector<float> injf(inj.begin() + (size_t) t * H, inj.begin() + (size_t) (t + 1) * H);
        std::vector<double> hid(D);
        for (int hh = 0; hh < H; ++hh) {
            const double wgt = 2.0 / (1.0 + std::exp(-(double) injf[hh] / H));
            for (int i = 0; i < N; ++i)
                hid[(size_t) hh * N + i] = (double) Rf[(size_t) hh * N + i] + (double) bof[i] * wgt;
        }
        std::vector<double> x(D);
        for (int i = 0; i < D; ++i) x[i] = key[(size_t) t * D + i];
        const auto kn = norm(x, nk);
        const auto qn = norm(hid, nq);
        std::vector<double> gate(H);
        for (int hh = 0; hh < H; ++hh) {
            double s = 0;
            for (int i = 0; i < N; ++i) s += kn[(size_t) hh * N + i] * qn[(size_t) hh * N + i];
            s /= std::sqrt((double) N);
            const double mag = std::sqrt(std::max(std::fabs(s), 1e-6));
            gate[hh] = 1.0 / (1.0 + std::exp(-((s > 0) - (s < 0)) * mag));
        }
        std::vector<double> gated(D);
        for (int hh = 0; hh < H; ++hh)
            for (int i = 0; i < N; ++i) gated[(size_t) hh * N + i] = (double) value[(size_t) t * N + i] * gate[hh];
        const auto normalized = norm(gated, nc);
        for (int i = 0; i < D; ++i) current_norm[(size_t) t * D + i] = normalized[i];
        std::vector<double> res(D);
        for (int c = 0; c < D; ++c) {
            double sum = 0;
            for (int tap = 0; tap < KERN; ++tap) {
                const int p = t - HIST + 3 * tap;
                const double xv = p >= 0 ? current_norm[(size_t) p * D + c] : h[(size_t) c * HIST + (HIST + p)];
                sum += xv * halff(conv[(size_t) c * KERN + tap]);
            }
            res[c] = hid[c] + gated[c] + sum / (1.0 + std::exp(-sum));
        }
        for (double v : res) want_R.push_back(v);
        for (int c = 0; c < D; ++c)
            for (int r = 0; r < HIST; ++r) {
                const int p = t - (HIST - 1) + r;
                want_snap.push_back(p >= 0 ? current_norm[(size_t) p * D + c] : h[(size_t) c * HIST + (t + 1 + r)]);
            }
    }
    std::vector<double> want_h((size_t) HIST * D);
    for (int c = 0; c < D; ++c)
        for (int r = 0; r < HIST; ++r) want_h[(size_t) c * HIST + r] = want_snap[(size_t) ((MT - 1) * D + c) * HIST + r];
    check(close(down(d_R, (size_t) MT * D), want_R, 5e-4, "window result"), std::string(label) + " native_ple_window result matches the float64 reference");
    check(close(down(d_hist, (size_t) HIST * D), want_h, 5e-4, "window history"), std::string(label) + " native_ple_window history matches the float64 reference");
    check(close(down(d_snap, (size_t) MT * HIST * D), want_snap, 5e-4, "window snapshots"), std::string(label) + " native_ple_window snapshots match the float64 reference");
    cudaFree(d_key); cudaFree(d_value); cudaFree(d_hist); cudaFree(d_R); cudaFree(d_bo); cudaFree(d_inj);
    cudaFree(d_nk); cudaFree(d_nq); cudaFree(d_nc); cudaFree(d_conv); cudaFree(d_scratch); cudaFree(d_snap);
    ck(cudaStreamDestroy(st), "stream destroy");
}
}  // namespace

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    k::set_active_shape(k::Qwen4Shape::Q27);
    std::mt19937 rng(2727);
    std::normal_distribution<float> ndist(0.f, 1.f);
    auto randv = [&](size_t n, float sc) { std::vector<float> v(n); for (auto& x : v) x = sc * ndist(rng); return v; };
    const auto nk = randv(D, 0.2f), nq = randv(D, 0.2f), nc = randv(D, 0.2f);
    std::vector<uint16_t> conv(4 * (size_t) D);
    for (auto& w : conv) w = to_half(0.3f * ndist(rng));
    const int MT = 3;
    const auto key = randv((size_t) MT * D, 0.5f), hidden = randv((size_t) MT * D, 1.0f),
               value = randv((size_t) MT * N, 0.5f), hist = randv((size_t) HIST * D, 1.0f);
    float *d_key = dalloc<float>((size_t) MT * D), *d_hidden = dalloc<float>((size_t) MT * D),
          *d_value = dalloc<float>((size_t) MT * N), *d_hist = dalloc<float>((size_t) HIST * D);
    float *d_nk = dalloc<float>(D), *d_nq = dalloc<float>(D), *d_nc = dalloc<float>(D);
    uint16_t* d_conv = dalloc<uint16_t>(conv.size());
    float *o_key = dalloc<float>(D), *o_query = dalloc<float>(D), *o_gate = dalloc<float>(H), *o_gated = dalloc<float>(D),
          *o_norm = dalloc<float>(D), *o_conv = dalloc<float>(D), *o_res = dalloc<float>(D);
    float *b_query = dalloc<float>((size_t) MT * D), *b_gated = dalloc<float>((size_t) MT * D),
          *b_gate = dalloc<float>((size_t) MT * H);
    up(d_key, key); up(d_hidden, hidden); up(d_value, value); up(d_hist, hist);
    up(d_nk, nk); up(d_nq, nq); up(d_nc, nc); up(d_conv, conv);
    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    k::PleWeights w;
    w.norm_key = d_nk; w.norm_query = d_nq; w.norm_conv = d_nc; w.conv1d_f16 = d_conv;

    // 1. single token: native_ple_postops
    {
        k::NativePlePostopsBuffers b{o_key, o_query, o_gate, o_gated, o_norm, o_conv, o_res};
        k::native_ple_postops(d_key, d_hidden, d_value, d_hist, w, b, st);
        ck(cudaStreamSynchronize(st), "single sync");
        Ref ref; const Ref::Out want = ref.post(key, hidden, value, hist, nk, nq, nc, conv);
        check(close(down(o_res, D), want.result, 5e-4, "single result"), "Q27 5120 native_ple_postops result matches the float64 reference");
        check(close(down(o_gate, H), want.gate, 5e-4, "single gate"), "Q27 5120 native_ple_postops gate matches the float64 reference");
        check(close(down(o_norm, D), want.normalized, 5e-4, "single normalized"), "Q27 5120 native_ple_postops normalized matches the float64 reference");
    }
    // 2. batch: native_ple_postops_batch, sequential reference
    {
        up(d_key, key); up(d_hidden, hidden); up(d_hist, hist);
        k::native_ple_postops_batch(d_key, d_hidden, d_value, d_hist, w, b_query, b_gated, b_gate, MT, st);
        ck(cudaStreamSynchronize(st), "batch sync");
        Ref ref;
        std::vector<double> h((size_t) HIST * D);
        for (size_t i = 0; i < h.size(); ++i) h[i] = hist[i];
        std::vector<double> want_key, want_res, want_hist;
        std::vector<double> bres, bkey;
        {
            // compute one batch token with the current history h
            auto one = [&](int t, std::vector<double>& out_res, std::vector<double>& out_key) {
                std::vector<double> x(D), hid(D), val(N);
                for (int i = 0; i < D; ++i) { x[i] = key[(size_t) t * D + i]; hid[i] = hidden[(size_t) t * D + i]; }
                for (int i = 0; i < N; ++i) val[i] = value[(size_t) t * N + i];
                out_key = ref.norm(x, nk);
                const auto qn = ref.norm(hid, nq);
                std::vector<double> gate(H);
                for (int hh = 0; hh < H; ++hh) {
                    double s = 0;
                    for (int i = 0; i < N; ++i) s += out_key[(size_t) hh * N + i] * qn[(size_t) hh * N + i];
                    s /= std::sqrt((double) N);
                    const double mag = std::sqrt(std::max(std::fabs(s), 1e-6));
                    gate[hh] = 1.0 / (1.0 + std::exp(-((s > 0) - (s < 0)) * mag));
                }
                std::vector<double> gated(D);
                for (int hh = 0; hh < H; ++hh)
                    for (int i = 0; i < N; ++i) gated[(size_t) hh * N + i] = val[i] * gate[hh];
                const auto normalized = ref.norm(gated, nc);
                std::vector<double> histF((size_t) HIST * D);
                for (size_t i = 0; i < histF.size(); ++i) histF[i] = h[i];
                out_res.resize(D);
                for (int c = 0; c < D; ++c) {
                    double sum = 0;
                    for (int tap = 0; tap < KERN; ++tap) {
                        const double xv = tap == KERN - 1 ? normalized[c] : h[(size_t) c * HIST + 3 * tap];
                        sum += xv * halff(conv[(size_t) c * KERN + tap]);
                    }
                    out_res[c] = (double) hidden[(size_t) t * D + c] + gated[c] + sum / (1.0 + std::exp(-sum));
                }
                // advance history
                for (int c = 0; c < D; ++c) {
                    double* col = h.data() + (size_t) c * HIST;
                    for (int r = 0; r + 1 < HIST; ++r) col[r] = col[r + 1];
                    col[HIST - 1] = normalized[c];
                }
            };
            for (int t = 0; t < MT; ++t) {
                one(t, bres, bkey);
                for (double v : bkey) want_key.push_back(v);
                for (double v : bres) want_res.push_back(v);
            }
            want_hist = h;
        }
        check(close(down(d_hidden, (size_t) MT * D), want_res, 5e-4, "batch result"), "Q27 5120 native_ple_postops_batch result matches the float64 reference");
        check(close(down(d_key, (size_t) MT * D), want_key, 5e-4, "batch key"), "Q27 5120 native_ple_postops_batch normalized key matches the float64 reference");
        check(close(down(d_hist, (size_t) HIST * D), want_hist, 5e-4, "batch history"), "Q27 5120 native_ple_postops_batch history matches the float64 reference");
    }
    // 3. window at both widths: native_ple_window against the float64 reference (gr_post + attention + conv)
    window_case<5120>("Q27 5120", k::Qwen4Shape::Q27);
    window_case<2560>("Flash-Next 2560", k::Qwen4Shape::FlashNext);
    std::printf(failures ? "q27_ple_postops_parity: FAILED\n" : "q27_ple_postops_parity: OK\n");
    return failures ? 1 : 0;
}
