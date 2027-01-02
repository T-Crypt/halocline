// tests/models/mistral5/gdp_window_test.cpp - GPU parity of the GDP window kernels (conv, recurrence, gated
// RMSNorm) against the per-token chain, including the intermediate slot writes.
// Run on the card: mistral5_gdp_window_test. Without a device the test exits 77.
#include "halo/models/mistral5/kernels.hpp"

#include "halo/kernels/bf16_bits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace halo::models::mistral5::kernels {
void reference_recurrence(const float* q, const float* k, const float* v, const float* decay_logits, const float* beta_logits,
                    const uint16_t* a_log, const uint16_t* dt_bias, int heads, int kdim, int vdim, int house, float* state,
                    float* out, void* stream);
}  // namespace halo::models::mistral5::kernels

namespace {

using namespace halo::models::mistral5::kernels;

constexpr int kHeads = 24;
constexpr int kKdim = 128;
constexpr int kVdim = 64;
constexpr int kHouse = 3;
constexpr int kQCh = kHeads * kKdim;                 // 3072
constexpr int kKCh = kHeads * kHouse * kKdim;        // 9216
constexpr int kVCh = kHeads * kHouse * kVdim;        // 4608
constexpr int kQHist = 3 * kQCh;                     // 9216
constexpr int kKHist = 3 * kKCh;                     // 27648
constexpr int kVHist = 3 * kVCh;                     // 13824
constexpr int kConvLayer = kQHist + kKHist + kVHist; // 50688, the [3][3072]|[3][9216]|[3][4608] layout
constexpr int kGdpLayer = kHeads * kVdim * kKdim;    // 196608
constexpr int kOutStride = kHeads * kVdim;           // 1536
constexpr int kPackedStride = kOutStride / 32 * 36;
constexpr int kMaxT = 4;
constexpr float kEps = 1e-5f;
constexpr uint32_t kPoisonBits = 0x3f800000u;        // float 1.0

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

bool all_poison(const std::vector<float>& v) {
    for (float x : v) {
        uint32_t b;
        std::memcpy(&b, &x, 4);
        if (b != kPoisonBits) return false;
    }
    return true;
}

void fill_poison(std::vector<float>& v) {
    float f;
    std::memcpy(&f, &kPoisonBits, 4);
    std::fill(v.begin(), v.end(), f);
}

template <typename T>
void h2d(T* dst, const std::vector<T>& src, const char* what) {
    check(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess, what);
}

template <typename T>
std::vector<T> download(const T* src, size_t n, const char* what) {
    std::vector<T> out(n);
    check(cudaMemcpy(out.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess, what);
    return out;
}

void device_copy(float* dst, const float* src, size_t n, const char* what) {
    check(cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyDeviceToDevice) == cudaSuccess, what);
}

void expect_same_device(const float* a, const float* b, size_t n, const char* what) {
    const std::vector<float> ha = download(a, n, "download for comparison");
    const std::vector<float> hb = download(b, n, "download for comparison");
    bool ok = true;
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!same_bits(ha[i], hb[i])) {
            ok = false;
            bad = i;
            break;
        }
    }
    if (!ok) std::printf("  first mismatch at index %zu\n", bad);
    check(ok, what);
}

template <typename T>
void expect_bits_device(const T* a, const T* b, size_t n, const char* what) {
    const std::vector<T> ha = download(a, n, "download for bitwise comparison");
    const std::vector<T> hb = download(b, n, "download for bitwise comparison");
    bool ok = true;
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(&ha[i], &hb[i], sizeof(T)) != 0) {
            ok = false;
            bad = i;
            break;
        }
    }
    if (!ok) std::printf("  first mismatch at index %zu\n", bad);
    check(ok, what);
}

void expect_same_host(const float* dev, const std::vector<float>& want, const char* what) {
    const std::vector<float> got = download(dev, want.size(), "download for host comparison");
    bool ok = got.size() == want.size();
    if (ok) {
        for (size_t i = 0; i < got.size(); ++i) {
            if (!same_bits(got[i], want[i])) {
                ok = false;
                break;
            }
        }
    }
    check(ok, what);
}

void expect_poison_device(const float* dev, size_t n, const char* what) {
    const std::vector<float> got = download(dev, n, "download for poison check");
    check(all_poison(got), what);
}

struct Inputs {
    std::vector<uint16_t> qw, kw, vw;
    std::vector<float> qraw, kraw, vraw;
    std::vector<float> hist, state;
    std::vector<float> decay, beta, gate;
    std::vector<uint16_t> a_log, dt_bias, onorm;
};

Inputs make_inputs(std::mt19937& rng, int rows = kMaxT) {
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> dist_sym(-1.0f, 1.0f);
    std::uniform_real_distribution<float> dist_weight(0.5f, 1.5f);
    Inputs in;
    auto conv_w = [&]() -> uint16_t { return (uint16_t) ((rng() & 0x3fffu) | 0x3c00u); };
    in.qw.resize((size_t) kQCh * 4);
    for (uint16_t& v : in.qw) v = conv_w();
    in.kw.resize((size_t) kKCh * 4);
    for (uint16_t& v : in.kw) v = conv_w();
    in.vw.resize((size_t) kVCh * 4);
    for (uint16_t& v : in.vw) v = conv_w();
    in.qraw.resize((size_t) rows * kQCh);
    for (float& v : in.qraw) v = dist(rng);
    in.kraw.resize((size_t) rows * kKCh);
    for (float& v : in.kraw) v = dist(rng);
    in.vraw.resize((size_t) rows * kVCh);
    for (float& v : in.vraw) v = dist(rng);
    in.hist.resize(kConvLayer);
    for (float& v : in.hist) v = dist(rng);
    in.state.resize(kGdpLayer);
    for (float& v : in.state) v = dist(rng);
    in.decay.resize((size_t) rows * kHeads);
    for (float& v : in.decay) v = dist(rng);
    in.beta.resize((size_t) rows * kHeads * kHouse);
    for (float& v : in.beta) v = dist(rng);
    in.gate.resize((size_t) rows * kOutStride);
    for (float& v : in.gate) v = dist(rng);
    in.a_log.resize(kHeads);
    for (uint16_t& v : in.a_log) v = halo::kernels::bf16_from_f32(dist_sym(rng));
    in.dt_bias.resize(kHeads);
    for (uint16_t& v : in.dt_bias) v = halo::kernels::bf16_from_f32(dist_sym(rng));
    in.onorm.resize(kOutStride);
    for (uint16_t& v : in.onorm) v = halo::kernels::bf16_from_f32(dist_weight(rng));
    return in;
}

struct DevInputs {
    uint16_t *qw = nullptr, *kw = nullptr, *vw = nullptr;
    uint16_t *a_log = nullptr, *dt_bias = nullptr, *onorm = nullptr;
    float *qraw = nullptr, *kraw = nullptr, *vraw = nullptr;
    float *decay = nullptr, *beta = nullptr, *gate = nullptr;

    void alloc(const Inputs& in) {
        check(cudaMalloc((void**) &qw, in.qw.size() * sizeof(uint16_t)) == cudaSuccess, "malloc qw");
        check(cudaMalloc((void**) &kw, in.kw.size() * sizeof(uint16_t)) == cudaSuccess, "malloc kw");
        check(cudaMalloc((void**) &vw, in.vw.size() * sizeof(uint16_t)) == cudaSuccess, "malloc vw");
        check(cudaMalloc((void**) &a_log, in.a_log.size() * sizeof(uint16_t)) == cudaSuccess, "malloc a_log");
        check(cudaMalloc((void**) &dt_bias, in.dt_bias.size() * sizeof(uint16_t)) == cudaSuccess, "malloc dt_bias");
        check(cudaMalloc((void**) &onorm, in.onorm.size() * sizeof(uint16_t)) == cudaSuccess, "malloc onorm");
        check(cudaMalloc((void**) &qraw, in.qraw.size() * sizeof(float)) == cudaSuccess, "malloc qraw");
        check(cudaMalloc((void**) &kraw, in.kraw.size() * sizeof(float)) == cudaSuccess, "malloc kraw");
        check(cudaMalloc((void**) &vraw, in.vraw.size() * sizeof(float)) == cudaSuccess, "malloc vraw");
        check(cudaMalloc((void**) &decay, in.decay.size() * sizeof(float)) == cudaSuccess, "malloc decay");
        check(cudaMalloc((void**) &beta, in.beta.size() * sizeof(float)) == cudaSuccess, "malloc beta");
        check(cudaMalloc((void**) &gate, in.gate.size() * sizeof(float)) == cudaSuccess, "malloc gate");
        h2d(qw, in.qw, "upload qw");
        h2d(kw, in.kw, "upload kw");
        h2d(vw, in.vw, "upload vw");
        h2d(a_log, in.a_log, "upload a_log");
        h2d(dt_bias, in.dt_bias, "upload dt_bias");
        h2d(onorm, in.onorm, "upload onorm");
        h2d(qraw, in.qraw, "upload qraw");
        h2d(kraw, in.kraw, "upload kraw");
        h2d(vraw, in.vraw, "upload vraw");
        h2d(decay, in.decay, "upload decay");
        h2d(beta, in.beta, "upload beta");
        h2d(gate, in.gate, "upload gate");
    }

    void free() {
        cudaFree(qw); cudaFree(kw); cudaFree(vw);
        cudaFree(a_log); cudaFree(dt_bias); cudaFree(onorm);
        cudaFree(qraw); cudaFree(kraw); cudaFree(vraw);
        cudaFree(decay); cudaFree(beta); cudaFree(gate);
    }
};

struct PathBufs {
    float *hist = nullptr, *state = nullptr;
    float *qconv = nullptr, *kconv = nullptr, *vconv = nullptr;
    float *gdp_out = nullptr, *gated = nullptr;
    uint8_t* packed = nullptr;

    void alloc(const Inputs& in) {
        const size_t rows = in.qraw.size() / kQCh;
        check(cudaMalloc((void**) &hist, (size_t) kConvLayer * sizeof(float)) == cudaSuccess, "malloc hist");
        check(cudaMalloc((void**) &state, (size_t) kGdpLayer * sizeof(float)) == cudaSuccess, "malloc state");
        check(cudaMalloc((void**) &qconv, rows * kQCh * sizeof(float)) == cudaSuccess, "malloc qconv");
        check(cudaMalloc((void**) &kconv, rows * kKCh * sizeof(float)) == cudaSuccess, "malloc kconv");
        check(cudaMalloc((void**) &vconv, rows * kVCh * sizeof(float)) == cudaSuccess, "malloc vconv");
        check(cudaMalloc((void**) &gdp_out, rows * kOutStride * sizeof(float)) == cudaSuccess, "malloc gdp_out");
        check(cudaMalloc((void**) &gated, rows * kOutStride * sizeof(float)) == cudaSuccess, "malloc gated");
        check(cudaMalloc(&packed, rows * kPackedStride) == cudaSuccess, "malloc gated Q8_1");
        h2d(hist, in.hist, "upload hist");
        h2d(state, in.state, "upload state");
    }

    void free() {
        cudaFree(hist); cudaFree(state);
        cudaFree(qconv); cudaFree(kconv); cudaFree(vconv);
        cudaFree(gdp_out); cudaFree(gated); cudaFree(packed);
    }
};

struct SlotBufs {
    float *conv = nullptr, *gdp = nullptr;
    size_t conv_stride = 0, gdp_stride = 0;
    int layers = 0;
    std::vector<float> conv0_host, gdp0_host;

    void alloc(int n) {
        layers = n;
        conv_stride = (size_t) n * kConvLayer;
        gdp_stride = (size_t) n * kGdpLayer;
        check(cudaMalloc((void**) &conv, 4 * conv_stride * sizeof(float)) == cudaSuccess, "malloc conv slots");
        check(cudaMalloc((void**) &gdp, 4 * gdp_stride * sizeof(float)) == cudaSuccess, "malloc gdp slots");
    }

    void init(const std::vector<const Inputs*>& ins) {
        if (ins.size() != (size_t) layers) {
            check(false, "slot init layer count");
            return;
        }
        std::vector<float> c(4 * conv_stride), g(4 * gdp_stride);
        fill_poison(c);
        fill_poison(g);
        for (int l = 0; l < layers; ++l) {
            std::memcpy(c.data() + (size_t) l * kConvLayer, ins[(size_t) l]->hist.data(),
                        (size_t) kConvLayer * sizeof(float));
            std::memcpy(g.data() + (size_t) l * kGdpLayer, ins[(size_t) l]->state.data(),
                        (size_t) kGdpLayer * sizeof(float));
        }
        h2d(conv, c, "upload conv slot init");
        h2d(gdp, g, "upload gdp slot init");
        conv0_host.assign(c.begin(), c.begin() + (ptrdiff_t) conv_stride);
        gdp0_host.assign(g.begin(), g.begin() + (ptrdiff_t) gdp_stride);
    }

    void poison_all() {
        std::vector<float> c(4 * conv_stride), g(4 * gdp_stride);
        fill_poison(c);
        fill_poison(g);
        h2d(conv, c, "upload poison conv slots");
        h2d(gdp, g, "upload poison gdp slots");
        conv0_host.assign(c.begin(), c.begin() + (ptrdiff_t) conv_stride);
        gdp0_host.assign(g.begin(), g.begin() + (ptrdiff_t) gdp_stride);
    }

    void free() {
        cudaFree(conv);
        cudaFree(gdp);
    }
};

void run_old_chain(const DevInputs& din, PathBufs& pb, SlotBufs& slots, int layer, int T) {
    for (int t = 0; t < T; ++t) {
        conv4_silu(din.qraw + (size_t) t * kQCh, pb.hist, din.qw, kQCh, pb.qconv + (size_t) t * kQCh, nullptr);
        conv4_silu(din.kraw + (size_t) t * kKCh, pb.hist + kQHist, din.kw, kKCh, pb.kconv + (size_t) t * kKCh,
                   nullptr);
        conv4_silu(din.vraw + (size_t) t * kVCh, pb.hist + kQHist + kKHist, din.vw, kVCh,
                   pb.vconv + (size_t) t * kVCh, nullptr);
        reference_recurrence(pb.qconv + (size_t) t * kQCh, pb.kconv + (size_t) t * kKCh,
                       pb.vconv + (size_t) t * kVCh, din.decay + (size_t) t * kHeads,
                       din.beta + (size_t) t * kHeads * kHouse, din.a_log, din.dt_bias, kHeads, kKdim, kVdim, kHouse,
                       pb.state, pb.gdp_out + (size_t) t * kOutStride, nullptr);
        rmsnorm_gated_groups(pb.gdp_out + (size_t) t * kOutStride, din.gate + (size_t) t * kOutStride, din.onorm,
                             kHeads, kVdim, kEps, pb.gated + (size_t) t * kOutStride, nullptr,
                             pb.packed + (size_t) t * kPackedStride);
        if (slots.gdp && t < T - 1) {
            device_copy(slots.gdp + (size_t) (t + 1) * slots.gdp_stride + (size_t) layer * kGdpLayer, pb.state,
                        kGdpLayer, "copy GDP state into reference slot");
            device_copy(slots.conv + (size_t) (t + 1) * slots.conv_stride + (size_t) layer * kConvLayer, pb.hist,
                        kConvLayer, "copy conv history into reference slot");
        }
    }
}

void run_window_chain(const DevInputs& din, PathBufs& pb, SlotBufs& slots, int layer, int T) {
    conv4_silu_window(din.qraw, pb.hist, din.qw, kQCh, pb.qconv, slots.conv, slots.conv_stride, layer, T, nullptr);
    conv4_silu_window(din.kraw, pb.hist + kQHist, din.kw, kKCh, pb.kconv, slots.conv, slots.conv_stride, layer, T,
                      nullptr);
    conv4_silu_window(din.vraw, pb.hist + kQHist + kKHist, din.vw, kVCh, pb.vconv, slots.conv, slots.conv_stride,
                      layer, T, nullptr);
    gdp_recurrence_window(pb.qconv, pb.kconv, pb.vconv, din.decay, din.beta, din.a_log, din.dt_bias, kHeads, kKdim,
                          kVdim, kHouse, T, layer, kQCh, kKCh, kVCh, pb.state, slots.gdp, slots.gdp_stride,
                          {din.gate, din.onorm, kEps, pb.gated, pb.packed, pb.gdp_out}, kOutStride, nullptr);
}

void compare_run(const PathBufs& ref, const PathBufs& got, int T, const char* tag) {
    char name[192];
    auto cmp = [&](const float* a, const float* b, size_t n, const char* what) {
        std::snprintf(name, sizeof name, "%s: %s", tag, what);
        expect_same_device(a, b, n, name);
    };
    cmp(got.qconv, ref.qconv, (size_t) T * kQCh, "conv q results match per-token chain bitwise");
    cmp(got.kconv, ref.kconv, (size_t) T * kKCh, "conv k results match per-token chain bitwise");
    cmp(got.vconv, ref.vconv, (size_t) T * kVCh, "conv v results match per-token chain bitwise");
    cmp(got.gdp_out, ref.gdp_out, (size_t) T * kOutStride, "GDP outputs match per-token chain bitwise");
    cmp(got.gated, ref.gated, (size_t) T * kOutStride, "gated outputs match per-token chain bitwise");
    expect_bits_device(got.packed, ref.packed, (size_t) T * kPackedStride, "gated Q8_1 matches per-token chain");
    cmp(got.state, ref.state, kGdpLayer, "live GDP state matches per-token chain bitwise");
    cmp(got.hist, ref.hist, kConvLayer, "live conv history matches per-token chain bitwise");
}

void compare_slots(const SlotBufs& ref, const SlotBufs& got, int T, const char* tag) {
    char name[384];
    for (int s = 1; s < T; ++s) {
        std::snprintf(name, sizeof name, "%s: GDP slot %d matches per-token chain bitwise", tag, s);
        expect_same_device(got.gdp + (size_t) s * got.gdp_stride, ref.gdp + (size_t) s * ref.gdp_stride,
                           got.gdp_stride, name);
        std::snprintf(name, sizeof name, "%s: conv slot %d matches per-token chain bitwise", tag, s);
        expect_same_device(got.conv + (size_t) s * got.conv_stride, ref.conv + (size_t) s * ref.conv_stride,
                           got.conv_stride, name);
    }
    if (T < kMaxT) {
        std::snprintf(name, sizeof name, "%s: GDP slots %d..%d stay poison", tag, T, kMaxT - 1);
        expect_poison_device(got.gdp + (size_t) T * got.gdp_stride, (size_t) (kMaxT - T) * got.gdp_stride, name);
        std::snprintf(name, sizeof name, "%s: conv slots %d..%d stay poison", tag, T, kMaxT - 1);
        expect_poison_device(got.conv + (size_t) T * got.conv_stride, (size_t) (kMaxT - T) * got.conv_stride, name);
    }
}

void compare_slot0(const SlotBufs& slots, const std::vector<float>& gdp0, const std::vector<float>& conv0,
                   const char* tag) {
    char name[384];
    std::snprintf(name, sizeof name, "%s: GDP slot 0 unchanged", tag);
    expect_same_host(slots.gdp, gdp0, name);
    std::snprintf(name, sizeof name, "%s: conv slot 0 unchanged", tag);
    expect_same_host(slots.conv, conv0, name);
}

void check_double(const Inputs& in, const PathBufs& got) {
    using halo::kernels::f32_from_bf16;
    using Vec = std::vector<double>;
    auto report = [](const char* stage, const Vec& ref, const float* dev) {
        const auto actual = download(dev, ref.size(), stage);
        double absolute = 0, relative = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double err = std::abs(ref[i] - actual[i]);
            check(std::isfinite(err), stage);
            absolute = std::max(absolute, err);
            relative = std::max(relative, err / std::max(std::abs(ref[i]), 1e-12));
        }
        std::printf("%s vs double: max abs %.9g max rel (floor 1e-12) %.9g\n", stage, absolute, relative);
    };
    auto conv = [&](const std::vector<float>& raw, const std::vector<uint16_t>& w, int offset, int channels) {
        Vec result(raw.size());
        for (int i = 0; i < channels; ++i) {
            for (int t = 0; t < kMaxT; ++t) {
                double sum = 0;
                for (int j = 0; j < 4; ++j) {
                    const int row = t + j - 3;
                    const double x = row < 0 ? in.hist[offset + (row + 3) * channels + i] : raw[row * channels + i];
                    sum += x * f32_from_bf16(w[4 * i + j]);
                }
                result[t * channels + i] = sum / (1 + std::exp(-sum));
            }
        }
        return result;
    };
    Vec q = conv(in.qraw, in.qw, 0, kQCh);
    Vec k = conv(in.kraw, in.kw, kQHist, kKCh);
    const Vec v = conv(in.vraw, in.vw, kQHist + kKHist, kVCh);
    report("conv q", q, got.qconv);
    report("conv k", k, got.kconv);
    report("conv v", v, got.vconv);
    auto normalize = [](double* x, double scale) {
        double sum = 1e-6;
        for (int d = 0; d < kKdim; ++d) sum += x[d] * x[d];
        for (int d = 0; d < kKdim; ++d) x[d] *= scale / std::sqrt(sum);
    };
    Vec state(in.state.begin(), in.state.end()), out(in.gate.size()), gated(out.size());
    for (int r = 0; r < kMaxT * kHeads; ++r) {
        const int h = r % kHeads;
        normalize(q.data() + r * kKdim, 1 / std::sqrt(double(kKdim)));
        for (int j = 0; j < kHouse; ++j) normalize(k.data() + (r * kHouse + j) * kKdim, 1);
        const double dl = double(in.decay[r]) + f32_from_bf16(in.dt_bias[h]);
        const double decay = std::exp(-std::exp(double(f32_from_bf16(in.a_log[h]))) * std::log1p(std::exp(dl)));
        double sum = 0;
        for (int i = 0; i < kVdim; ++i) {
            double* s = state.data() + (h * kVdim + i) * kKdim;
            for (int d = 0; d < kKdim; ++d) s[d] *= decay;
            for (int j = 0; j < kHouse; ++j) {
                const int b = r * kHouse + j;
                const double* key = k.data() + b * kKdim;
                double pred = 0;
                for (int d = 0; d < kKdim; ++d) pred += s[d] * key[d];
                const double delta = (v[b * kVdim + i] - pred) / (1 + std::exp(-double(in.beta[b])));
                for (int d = 0; d < kKdim; ++d) s[d] += delta * key[d];
            }
            const int p = r * kVdim + i;
            for (int d = 0; d < kKdim; ++d) out[p] += s[d] * q[r * kKdim + d];
            const double z = in.gate[p];
            gated[p] = out[p] * z / (1 + std::exp(-z));
            sum += gated[p] * gated[p];
        }
        for (int i = 0; i < kVdim; ++i)
            gated[r * kVdim + i] *= f32_from_bf16(in.onorm[h * kVdim + i]) / std::sqrt(sum / kVdim + kEps);
    }
    report("recurrence", out, got.gdp_out);
    report("state", state, got.state);
    report("gated norm", gated, got.gated);
}

void run_abort_checks(const char* exe) {
    struct Case {
        const char* flag;
        const char* message;
    };
    const Case cases[] = {
        {"--abort-rows", "halo mistral5: error: conv4_window: bad rows T=9"},
        {"--abort-geom", "halo mistral5: error: gdp_window: unsupported geometry"},
        {"--abort-slot", "halo mistral5: error: gdp_window: missing slot buffer"},
    };
    for (const auto& c : cases) {
        const std::string cmd = std::string("\"") + exe + "\" " + c.flag + " 2>&1 1>/dev/null";
        std::FILE* p = popen(cmd.c_str(), "r");
        if (p == nullptr) {
            std::printf("FAIL popen for %s\n", c.flag);
            ++failures;
            continue;
        }
        std::string out;
        char buf[256];
        while (std::fgets(buf, sizeof buf, p) != nullptr) out += buf;
        const int status = pclose(p);
        if (status == 0 || out.find(c.message) == std::string::npos) {
            std::printf("FAIL abort %s: status=%d stderr=[%s] want substring [%s]\n", c.flag, status, out.c_str(),
                        c.message);
            ++failures;
        }
    }
}

bool run_abort_mode(const char* mode) {
    if (std::strcmp(mode, "--abort-rows") == 0) {
        conv4_silu_window(nullptr, nullptr, nullptr, kQCh, nullptr, nullptr, 4096, 0, 9, nullptr);
        std::printf("no abort\n");
        return true;
    }
    if (std::strcmp(mode, "--abort-geom") == 0) {
        gdp_recurrence_window(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, kHeads, 96, kVdim,
                              kHouse, 2, 0, kQCh, kKCh, kVCh, nullptr, nullptr, 0, {}, kOutStride, nullptr);
        std::printf("no abort\n");
        return true;
    }
    if (std::strcmp(mode, "--abort-slot") == 0) {
        conv4_silu_window(nullptr, nullptr, nullptr, kQCh, nullptr, nullptr, 4096, 0, 2, nullptr);
        std::printf("no abort\n");
        return true;
    }
    return false;
}

// ---- microbench: print only, never increments failures
// CUDA events with the warmup and repetitions stated in the printed header. Every stage runs over the test
// geometry (T = 4, heads = 24, kdim = 128, vdim = 64, house = 3, one layer, slot stride = one layer).
constexpr int kMicroWarmup = 10;
constexpr int kMicroReps = 200;

template <typename T>
struct MicroDev {
    T* p = nullptr;

    explicit MicroDev(size_t n) {
        if (cudaMalloc((void**) &p, n * sizeof(T)) != cudaSuccess) p = nullptr;
    }
    ~MicroDev() {
        if (p != nullptr) cudaFree(p);
    }
    MicroDev(const MicroDev&) = delete;
    MicroDev& operator=(const MicroDev&) = delete;
};

template <typename T>
bool micro_upload(T* dst, const std::vector<T>& src) {
    return cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
}

template <typename F>
bool micro_time(F&& fn, double& us) {
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    if (cudaEventCreate(&e0) != cudaSuccess) return false;
    if (cudaEventCreate(&e1) != cudaSuccess) {
        cudaEventDestroy(e0);
        return false;
    }
    bool ok = true;
    for (int i = 0; i < kMicroWarmup && ok; ++i) fn();
    if (ok) ok = cudaDeviceSynchronize() == cudaSuccess;
    if (ok) ok = cudaEventRecord(e0) == cudaSuccess;
    for (int i = 0; i < kMicroReps && ok; ++i) fn();
    if (ok) ok = cudaEventRecord(e1) == cudaSuccess;
    if (ok) ok = cudaEventSynchronize(e1) == cudaSuccess;
    float ms = 0.f;
    if (ok) ok = cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess;
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    if (!ok) return false;
    us = (double) ms * 1000.0 / (double) kMicroReps;
    return true;
}

void run_microbench() {
    // Bytes moved formulas (T rows, one layer, FP32 activations 4 B, BF16 weights 2 B; inputs read once,
    // outputs written once):
    //   conv (q, k, v; three launches per window stage): for each C in {kQCh, kKCh, kVCh},
    //     raw 4*T*C + hist in 12*C + weights 8*C + out 4*T*C + hist out 12*C + conv slots 12*(T-1)*C
    //     = (20*T + 20) * C; summed over the three sections it is (20*T + 20) * (kQCh + kKCh + kVCh).
    //   GDP recurrence with gated output:
    //     q 4*T*kQCh + k 4*T*kKCh + v 4*T*kVCh + decay 4*T*kHeads + beta 4*T*kHeads*kHouse
    //     + out 4*T*kOutStride + a_log/dt_bias 4*kHeads + state read/write 8*kGdpLayer
    //     + gdp slots 4*(T-1)*kGdpLayer
    //     = 4*T*(kQCh + kKCh + kVCh + kHeads + kHeads*kHouse + kOutStride)
    //       + 4*kHeads + 4*(T+1)*kGdpLayer.
    //   gated RMSNorm: x 4*T*kOutStride + gate 4*T*kOutStride + out 4*T*kOutStride + weight 2*kOutStride
    //     = 4*T*3*kOutStride + 2*kOutStride.
    // Dominant recurrence arithmetic (context; the printed rate is the byte GB/s above):
    //   T * kHeads * kVdim * kKdim * (3 + 4*kHouse) FLOPs = 15 per state element at house = 3
    //   (1 decay multiply, 3 x (2-FLOP dot + 2-FLOP rank-1 update), 2-FLOP output dot).
    // per-token is the T-row stage through the per-token wrappers (conv: 3*T calls, gdp: T, gated: T),
    // reported as us per stage call so it compares with one window stage call (conv: 3 window launches).
    MicroDev<uint16_t> qw((size_t) kQCh * 4), kw((size_t) kKCh * 4), vw((size_t) kVCh * 4);
    MicroDev<uint16_t> a_log(kHeads), dt_bias(kHeads), onorm(kOutStride);
    MicroDev<float> qraw((size_t) kMaxT * kQCh), kraw((size_t) kMaxT * kKCh), vraw((size_t) kMaxT * kVCh);
    MicroDev<float> hist(kConvLayer), qconv((size_t) kMaxT * kQCh), kconv((size_t) kMaxT * kKCh),
        vconv((size_t) kMaxT * kVCh);
    MicroDev<float> decay((size_t) kMaxT * kHeads), beta((size_t) kMaxT * kHeads * kHouse);
    MicroDev<float> state(kGdpLayer), gdp_out((size_t) kMaxT * kOutStride), gate((size_t) kMaxT * kOutStride);
    MicroDev<float> gated((size_t) kMaxT * kOutStride);
    MicroDev<float> conv_slot((size_t) kMaxT * kConvLayer), gdp_slot((size_t) kMaxT * kGdpLayer);

    bool ok = qw.p && kw.p && vw.p && a_log.p && dt_bias.p && onorm.p && qraw.p && kraw.p && vraw.p && hist.p &&
              qconv.p && kconv.p && vconv.p && decay.p && beta.p && state.p && gdp_out.p && gate.p && gated.p &&
              conv_slot.p && gdp_slot.p;
    if (ok) {
        const uint16_t wv = halo::kernels::bf16_from_f32(1.0f);
        auto up_w = [&](uint16_t* dst, size_t n) { return micro_upload(dst, std::vector<uint16_t>(n, wv)); };
        auto up_f = [&](float* dst, size_t n, float v) { return micro_upload(dst, std::vector<float>(n, v)); };
        ok = up_w(qw.p, (size_t) kQCh * 4) && up_w(kw.p, (size_t) kKCh * 4) && up_w(vw.p, (size_t) kVCh * 4) &&
             up_w(a_log.p, kHeads) && up_w(dt_bias.p, kHeads) && up_w(onorm.p, kOutStride) &&
             up_f(qraw.p, (size_t) kMaxT * kQCh, 0.125f) && up_f(kraw.p, (size_t) kMaxT * kKCh, 0.125f) &&
             up_f(vraw.p, (size_t) kMaxT * kVCh, 0.125f) && up_f(hist.p, kConvLayer, 0.125f) &&
             up_f(qconv.p, (size_t) kMaxT * kQCh, 0.125f) && up_f(kconv.p, (size_t) kMaxT * kKCh, 0.125f) &&
             up_f(vconv.p, (size_t) kMaxT * kVCh, 0.125f) && up_f(decay.p, (size_t) kMaxT * kHeads, 0.0f) &&
             up_f(beta.p, (size_t) kMaxT * kHeads * kHouse, 0.125f) && up_f(state.p, kGdpLayer, 0.125f) &&
             up_f(gdp_out.p, (size_t) kMaxT * kOutStride, 0.125f) &&
             up_f(gate.p, (size_t) kMaxT * kOutStride, 0.125f) &&
             up_f(gated.p, (size_t) kMaxT * kOutStride, 0.125f) &&
             up_f(conv_slot.p, (size_t) kMaxT * kConvLayer, 0.125f) &&
             up_f(gdp_slot.p, (size_t) kMaxT * kGdpLayer, 0.125f);
    }

    auto conv_win = [&]() {
        conv4_silu_window(qraw.p, hist.p, qw.p, kQCh, qconv.p, conv_slot.p, (size_t) kConvLayer, 0, kMaxT, nullptr);
        conv4_silu_window(kraw.p, hist.p + kQHist, kw.p, kKCh, kconv.p, conv_slot.p, (size_t) kConvLayer, 0, kMaxT,
                          nullptr);
        conv4_silu_window(vraw.p, hist.p + kQHist + kKHist, vw.p, kVCh, vconv.p, conv_slot.p, (size_t) kConvLayer, 0,
                          kMaxT, nullptr);
    };
    auto conv_tok = [&]() {
        for (int t = 0; t < kMaxT; ++t) {
            conv4_silu(qraw.p + (size_t) t * kQCh, hist.p, qw.p, kQCh, qconv.p + (size_t) t * kQCh, nullptr);
            conv4_silu(kraw.p + (size_t) t * kKCh, hist.p + kQHist, kw.p, kKCh, kconv.p + (size_t) t * kKCh, nullptr);
            conv4_silu(vraw.p + (size_t) t * kVCh, hist.p + kQHist + kKHist, vw.p, kVCh,
                       vconv.p + (size_t) t * kVCh, nullptr);
        }
    };
    auto gdp_win = [&]() {
        gdp_recurrence_window(qconv.p, kconv.p, vconv.p, decay.p, beta.p, a_log.p, dt_bias.p, kHeads, kKdim, kVdim,
                              kHouse, kMaxT, 0, kQCh, kKCh, kVCh, state.p, gdp_slot.p, (size_t) kGdpLayer,
                              {gate.p, onorm.p, kEps, gated.p, nullptr, gdp_out.p}, kOutStride, nullptr);
    };
    auto gdp_tok = [&]() {
        for (int t = 0; t < kMaxT; ++t) {
            reference_recurrence(qconv.p + (size_t) t * kQCh, kconv.p + (size_t) t * kKCh, vconv.p + (size_t) t * kVCh,
                           decay.p + (size_t) t * kHeads, beta.p + (size_t) t * kHeads * kHouse, a_log.p, dt_bias.p,
                           kHeads, kKdim, kVdim, kHouse, state.p, gdp_out.p + (size_t) t * kOutStride, nullptr);
        }
    };
    auto norm_win = [&]() {
        rmsnorm_gated_groups_window(gdp_out.p, gate.p, onorm.p, kHeads, kVdim, kEps, kMaxT, kOutStride, gated.p,
                                    kOutStride, nullptr);
    };
    auto norm_tok = [&]() {
        for (int t = 0; t < kMaxT; ++t) {
            rmsnorm_gated_groups(gdp_out.p + (size_t) t * kOutStride, gate.p + (size_t) t * kOutStride, onorm.p,
                                 kHeads, kVdim, kEps, gated.p + (size_t) t * kOutStride, nullptr);
        }
    };

    double us_conv = 0.0, us_conv_tok = 0.0, us_gdp = 0.0, us_gdp_tok = 0.0, us_norm = 0.0, us_norm_tok = 0.0;
    bool timed = ok && micro_time(conv_win, us_conv) && micro_time(conv_tok, us_conv_tok) &&
                 micro_time(gdp_win, us_gdp) && micro_time(gdp_tok, us_gdp_tok) && micro_time(norm_win, us_norm) &&
                 micro_time(norm_tok, us_norm_tok);
    if (!timed) {
        std::printf("microbench skipped: CUDA setup or timing failed\n");
        return;
    }

    const double t = (double) kMaxT;
    const double bytes_conv = (20.0 * t + 20.0) * (double) (kQCh + kKCh + kVCh);
    const double bytes_gdp = 4.0 * t * (double) (kQCh + kKCh + kVCh + kHeads + kHeads * kHouse + kOutStride) +
                             4.0 * (double) kHeads + 4.0 * (t + 1.0) * (double) kGdpLayer;
    const double bytes_norm = 4.0 * t * 3.0 * (double) kOutStride + 2.0 * (double) kOutStride;

    std::printf("microbench geometry: T=%d heads=%d kdim=%d vdim=%d house=%d; CUDA events, warmup %d, reps %d\n",
                kMaxT, kHeads, kKdim, kVdim, kHouse, kMicroWarmup, kMicroReps);
    auto report = [](const char* kernel, double us, double bytes, double us_tok) {
        std::printf("microbench %s: %.2f us/call, %.1f GB/s; per-token: %.2f us/call\n", kernel, us,
                    bytes / (us * 1e3), us_tok);
    };
    report("conv", us_conv, bytes_conv, us_conv_tok);
    report("gdp_recurrence_and_gate", us_gdp, bytes_gdp + bytes_norm - 4 * t * kOutStride, us_gdp_tok + us_norm_tok);
    report("gated_norm", us_norm, bytes_norm, us_norm_tok);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && run_abort_mode(argv[1])) return 0;

    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }

    std::mt19937 rng(321);

    {
        constexpr int rows = 17;
        auto prompt_rng = rng;
        const Inputs in = make_inputs(prompt_rng, rows);
        DevInputs din;
        din.alloc(in);
        SlotBufs none{};
        PathBufs ref, got;
        ref.alloc(in);
        got.alloc(in);
        run_old_chain(din, ref, none, 0, 1);
        run_window_chain(din, got, none, 0, 1);
        compare_run(ref, got, 1, "single-row decode without state slots");
        run_old_chain(din, ref, none, 0, rows);
        run_window_chain(din, got, none, 0, rows);
        check(cudaDeviceSynchronize() == cudaSuccess, "prefill sync");
        compare_run(ref, got, rows, "prefill without state slots");
        run_old_chain(din, ref, none, 0, rows);
        for (int t = 0; t < rows; ++t) {
            conv4_silu(din.qraw + t * kQCh, got.hist, din.qw, kQCh, got.qconv + t * kQCh, nullptr);
            conv4_silu(din.kraw + t * kKCh, got.hist + kQHist, din.kw, kKCh, got.kconv + t * kKCh, nullptr);
            conv4_silu(din.vraw + t * kVCh, got.hist + kQHist + kKHist, din.vw, kVCh, got.vconv + t * kVCh, nullptr);
        }
        gdp_prefill(got.qconv, got.kconv, got.vconv, din.decay, din.beta, din.a_log, din.dt_bias, got.state, rows,
                    got.gdp_out, nullptr);
        auto close = [&](const float* a, const float* b, size_t count, const char* what) {
            const auto lhs = download(a, count, what), rhs = download(b, count, what);
            double diff = 0, norm = 0;
            for (size_t i = 0; i < count; ++i) {
                const double d = lhs[i] - rhs[i];
                diff += d * d;
                norm += (double) lhs[i] * lhs[i];
            }
            std::printf("%s relative L2: %.6g\n", what, std::sqrt(diff / norm));
            check(norm > 0 && diff < 1e-8 * norm, what);
        };
        close(ref.gdp_out, got.gdp_out, rows * kOutStride, "parallel scan outputs");
        close(ref.state, got.state, kGdpLayer, "parallel scan final state");
        got.free();
        ref.free();
        din.free();
    }

    // One GDP layer, T = 4: bitwise parity of the three window kernels and the slot schedule.
    {
        const Inputs in = make_inputs(rng);
        DevInputs din;
        din.alloc(in);

        SlotBufs ref_slots, win_slots;
        ref_slots.alloc(1);
        ref_slots.init({&in});
        win_slots.alloc(1);
        win_slots.init({&in});
        const std::vector<float> win_gdp0 = win_slots.gdp0_host;
        const std::vector<float> win_conv0 = win_slots.conv0_host;

        PathBufs ref_pb, win_pb;
        ref_pb.alloc(in);
        win_pb.alloc(in);

        run_old_chain(din, ref_pb, ref_slots, 0, kMaxT);
        run_window_chain(din, win_pb, win_slots, 0, kMaxT);
        check(cudaDeviceSynchronize() == cudaSuccess, "one-layer sync");

        compare_run(ref_pb, win_pb, kMaxT, "one-layer T=4");
        compare_slots(ref_slots, win_slots, kMaxT, "one-layer T=4");
        compare_slot0(win_slots, win_gdp0, win_conv0, "one-layer T=4");
        check_double(in, win_pb);

        // Window-width independence: T = 2 on the same prefix of the T = 4 run.
        SlotBufs t2_slots;
        t2_slots.alloc(1);
        t2_slots.init({&in});
        const std::vector<float> t2_gdp0 = t2_slots.gdp0_host;
        const std::vector<float> t2_conv0 = t2_slots.conv0_host;
        PathBufs t2_pb;
        t2_pb.alloc(in);
        run_window_chain(din, t2_pb, t2_slots, 0, 2);
        check(cudaDeviceSynchronize() == cudaSuccess, "T=2 sync");

        expect_same_device(t2_pb.qconv, win_pb.qconv, (size_t) 2 * kQCh,
                           "T=2 conv q rows 0..1 match T=4 bitwise");
        expect_same_device(t2_pb.kconv, win_pb.kconv, (size_t) 2 * kKCh,
                           "T=2 conv k rows 0..1 match T=4 bitwise");
        expect_same_device(t2_pb.vconv, win_pb.vconv, (size_t) 2 * kVCh,
                           "T=2 conv v rows 0..1 match T=4 bitwise");
        expect_same_device(t2_pb.gdp_out, win_pb.gdp_out, (size_t) 2 * kOutStride,
                           "T=2 GDP outputs rows 0..1 match T=4 bitwise");
        expect_same_device(t2_pb.gated, win_pb.gated, (size_t) 2 * kOutStride,
                           "T=2 gated outputs rows 0..1 match T=4 bitwise");
        expect_same_device(t2_pb.state, win_slots.gdp + (size_t) 2 * win_slots.gdp_stride, kGdpLayer,
                           "T=2 live GDP state matches T=4 slot 2 bitwise");
        expect_same_device(t2_pb.hist, win_slots.conv + (size_t) 2 * win_slots.conv_stride, kConvLayer,
                           "T=2 live conv history matches T=4 slot 2 bitwise");
        compare_slots(win_slots, t2_slots, 2, "T=2 prefix");
        compare_slot0(t2_slots, t2_gdp0, t2_conv0, "T=2 prefix");

        // Replay rows 1..3 at positions 0..2 from the old chain's post-row-0 state.
        Inputs tail = in;
        tail.hist = download(ref_slots.conv + ref_slots.conv_stride, kConvLayer, "history after row 0");
        tail.state = download(ref_slots.gdp + ref_slots.gdp_stride, kGdpLayer, "state after row 0");
        auto shift = [](std::vector<float>& x) { x.erase(x.begin(), x.begin() + x.size() / kMaxT); };
        shift(tail.qraw);
        shift(tail.kraw);
        shift(tail.vraw);
        shift(tail.beta);
        shift(tail.decay);
        shift(tail.gate);
        DevInputs suffix;
        suffix.alloc(tail);
        PathBufs replay;
        replay.alloc(tail);
        SlotBufs saved;
        saved.alloc(1);
        saved.init({&tail});
        run_window_chain(suffix, replay, saved, 0, 3);
        check(cudaDeviceSynchronize() == cudaSuccess, "T=3 suffix sync");
        PathBufs expected = ref_pb;
        expected.qconv += kQCh;
        expected.kconv += kKCh;
        expected.vconv += kVCh;
        expected.gdp_out += kOutStride;
        expected.gated += kOutStride;
        expected.packed += kPackedStride;
        compare_run(expected, replay, 3, "T=3 suffix");
        compare_slot0(saved, tail.state, tail.hist, "T=3 suffix");
        for (int s = 1; s < 3; ++s) {
            expect_same_device(saved.gdp + s * saved.gdp_stride, ref_slots.gdp + (s + 1) * ref_slots.gdp_stride,
                               kGdpLayer, "T=3 shifted GDP slot");
            expect_same_device(saved.conv + s * saved.conv_stride, ref_slots.conv + (s + 1) * ref_slots.conv_stride,
                               kConvLayer, "T=3 shifted conv slot");
        }
        expect_poison_device(saved.gdp + 3 * saved.gdp_stride, kGdpLayer, "T=3 unused GDP slot");
        expect_poison_device(saved.conv + 3 * saved.conv_stride, kConvLayer, "T=3 unused conv slot");
        saved.free();
        replay.free();
        suffix.free();

        din.free();
        ref_slots.free();
        win_slots.free();
        ref_pb.free();
        win_pb.free();
        t2_slots.free();
        t2_pb.free();
    }

    // Two GDP layers: layer bases inside the slot blocks and no cross-layer writes.
    {
        Inputs ins[2];
        ins[0] = make_inputs(rng);
        ins[1] = make_inputs(rng);
        DevInputs din[2];
        din[0].alloc(ins[0]);
        din[1].alloc(ins[1]);
        PathBufs ref_pb[2], win_pb[2];
        SlotBufs ref_slots, win_slots;
        ref_slots.alloc(2);
        ref_slots.init({&ins[0], &ins[1]});
        win_slots.alloc(2);
        win_slots.init({&ins[0], &ins[1]});
        const std::vector<float> win_gdp0 = win_slots.gdp0_host;
        const std::vector<float> win_conv0 = win_slots.conv0_host;

        for (int l = 0; l < 2; ++l) {
            ref_pb[l].alloc(ins[l]);
            win_pb[l].alloc(ins[l]);
            run_old_chain(din[l], ref_pb[l], ref_slots, l, kMaxT);
            run_window_chain(din[l], win_pb[l], win_slots, l, kMaxT);
        }
        check(cudaDeviceSynchronize() == cudaSuccess, "two-layer sync");

        compare_run(ref_pb[0], win_pb[0], kMaxT, "two-layer L0");
        compare_run(ref_pb[1], win_pb[1], kMaxT, "two-layer L1");
        compare_slots(ref_slots, win_slots, kMaxT, "two-layer");
        compare_slot0(win_slots, win_gdp0, win_conv0, "two-layer");

        // Layer 1 alone into poison slots: layer 0's slot range stays poison, layer 1's range matches the chain.
        SlotBufs iso_slots;
        iso_slots.alloc(2);
        iso_slots.poison_all();
        PathBufs iso_pb;
        iso_pb.alloc(ins[1]);
        run_window_chain(din[1], iso_pb, iso_slots, 1, kMaxT);
        check(cudaDeviceSynchronize() == cudaSuccess, "layer 1 isolation sync");
        compare_run(ref_pb[1], iso_pb, kMaxT, "layer 1 alone");

        char name[192];
        for (int s = 1; s < kMaxT; ++s) {
            std::snprintf(name, sizeof name, "layer 1 alone: GDP slot %d leaves layer 0 range poison", s);
            expect_poison_device(iso_slots.gdp + (size_t) s * iso_slots.gdp_stride, kGdpLayer, name);
            std::snprintf(name, sizeof name, "layer 1 alone: conv slot %d leaves layer 0 range poison", s);
            expect_poison_device(iso_slots.conv + (size_t) s * iso_slots.conv_stride, kConvLayer, name);
            std::snprintf(name, sizeof name, "layer 1 alone: GDP slot %d lands at layer 1 range", s);
            expect_same_device(iso_slots.gdp + (size_t) s * iso_slots.gdp_stride + kGdpLayer,
                               ref_slots.gdp + (size_t) s * ref_slots.gdp_stride + kGdpLayer, kGdpLayer, name);
            std::snprintf(name, sizeof name, "layer 1 alone: conv slot %d lands at layer 1 range", s);
            expect_same_device(iso_slots.conv + (size_t) s * iso_slots.conv_stride + kConvLayer,
                               ref_slots.conv + (size_t) s * ref_slots.conv_stride + kConvLayer, kConvLayer, name);
        }

        for (int l = 0; l < 2; ++l) {
            din[l].free();
            ref_pb[l].free();
            win_pb[l].free();
        }
        ref_slots.free();
        win_slots.free();
        iso_slots.free();
        iso_pb.free();
    }

    // Batched segments share one projection/output row buffer and mix row counts (1, 2 and 4).
    // Compare every segment, verification slot and unused slot with the per-token chain.
    {
        constexpr int nseg = 3;
        const int ts[nseg] = {1, 2, 4};
        int row0[nseg];
        int total = 0;
        for (int i = 0; i < nseg; ++i) {
            row0[i] = total;
            total += ts[i];
        }
        Inputs base = make_inputs(rng);
        Inputs seg_in[nseg];
        DevInputs seg_din[nseg];
        PathBufs ref_pb[nseg], batch_pb[nseg];
        SlotBufs ref_slots[nseg], batch_slots[nseg];
        std::vector<float> fqraw((size_t) total * kQCh), fkraw((size_t) total * kKCh),
            fvraw((size_t) total * kVCh), fgate((size_t) total * kOutStride),
            fdecay((size_t) total * kHeads), fbeta((size_t) total * kHeads * kHouse);
        for (int i = 0; i < nseg; ++i) {
            seg_in[i] = make_inputs(rng, ts[i]);
            seg_in[i].qw = base.qw;
            seg_in[i].kw = base.kw;
            seg_in[i].vw = base.vw;
            seg_in[i].a_log = base.a_log;
            seg_in[i].dt_bias = base.dt_bias;
            seg_in[i].onorm = base.onorm;
            std::memcpy(fqraw.data() + (size_t) row0[i] * kQCh, seg_in[i].qraw.data(),
                        seg_in[i].qraw.size() * sizeof(float));
            std::memcpy(fkraw.data() + (size_t) row0[i] * kKCh, seg_in[i].kraw.data(),
                        seg_in[i].kraw.size() * sizeof(float));
            std::memcpy(fvraw.data() + (size_t) row0[i] * kVCh, seg_in[i].vraw.data(),
                        seg_in[i].vraw.size() * sizeof(float));
            std::memcpy(fgate.data() + (size_t) row0[i] * kOutStride, seg_in[i].gate.data(),
                        seg_in[i].gate.size() * sizeof(float));
            std::memcpy(fdecay.data() + (size_t) row0[i] * kHeads, seg_in[i].decay.data(),
                        seg_in[i].decay.size() * sizeof(float));
            std::memcpy(fbeta.data() + (size_t) row0[i] * kHeads * kHouse, seg_in[i].beta.data(),
                        seg_in[i].beta.size() * sizeof(float));
            seg_din[i].alloc(seg_in[i]);
            ref_pb[i].alloc(seg_in[i]);
            batch_pb[i].alloc(seg_in[i]);
            ref_slots[i].alloc(2);
            ref_slots[i].init({&seg_in[i], &seg_in[i]});
            batch_slots[i].alloc(2);
            batch_slots[i].init({&seg_in[i], &seg_in[i]});
            run_old_chain(seg_din[i], ref_pb[i], ref_slots[i], 1, ts[i]);
        }
        MicroDev<float> qraw((size_t) total * kQCh), kraw((size_t) total * kKCh),
            vraw((size_t) total * kVCh), gate((size_t) total * kOutStride),
            decay((size_t) total * kHeads), beta((size_t) total * kHeads * kHouse);
        MicroDev<float> qconv((size_t) total * kQCh), kconv((size_t) total * kKCh),
            vconv((size_t) total * kVCh), raw((size_t) total * kOutStride),
            gated((size_t) total * kOutStride);
        const bool uploaded = qraw.p && kraw.p && vraw.p && gate.p && decay.p && beta.p && qconv.p && kconv.p &&
                              vconv.p && raw.p && gated.p && micro_upload(qraw.p, fqraw) &&
                              micro_upload(kraw.p, fkraw) && micro_upload(vraw.p, fvraw) &&
                              micro_upload(gate.p, fgate) && micro_upload(decay.p, fdecay) &&
                              micro_upload(beta.p, fbeta);
        check(uploaded, "batch parity buffers");
        MicroDev<uint8_t> packed((size_t) total * kPackedStride);
        check(packed.p != nullptr, "batch gated Q8_1 buffer");
        GdpBatchSeg batch[nseg] = {};
        for (int i = 0; i < nseg; ++i) {
            GdpBatchSeg& d = batch[i];
            d.qraw = qraw.p + (size_t) row0[i] * kQCh;
            d.kraw = kraw.p + (size_t) row0[i] * kKCh;
            d.vraw = vraw.p + (size_t) row0[i] * kVCh;
            d.qhist = batch_pb[i].hist;
            d.khist = batch_pb[i].hist + kQHist;
            d.vhist = batch_pb[i].hist + kQHist + kKHist;
            d.qconv = qconv.p + (size_t) row0[i] * kQCh;
            d.kconv = kconv.p + (size_t) row0[i] * kKCh;
            d.vconv = vconv.p + (size_t) row0[i] * kVCh;
            d.conv_slot = batch_slots[i].conv;
            d.conv_slot_stride = batch_slots[i].conv_stride;
            d.gate = gate.p + (size_t) row0[i] * kOutStride;
            d.decay = decay.p + (size_t) row0[i] * kHeads;
            d.beta = beta.p + (size_t) row0[i] * kHeads * kHouse;
            d.raw = raw.p + (size_t) row0[i] * kOutStride;
            d.gated = gated.p + (size_t) row0[i] * kOutStride;
            d.gated_q8 = packed.p + (size_t) row0[i] * kPackedStride;
            d.state = batch_pb[i].state;
            d.gdp_slot = batch_slots[i].gdp;
            d.gdp_slot_stride = batch_slots[i].gdp_stride;
            d.rows = ts[i];
        }
        conv4_silu_qkv_batch(batch, nseg, seg_din[0].qw, seg_din[0].kw, seg_din[0].vw, 1, nullptr);
        gdp_recurrence_batch(batch, nseg, seg_din[0].a_log, seg_din[0].dt_bias, 1, seg_din[0].onorm, kEps, nullptr);
        check(cudaDeviceSynchronize() == cudaSuccess, "batch parity sync");
        for (int i = 0; i < nseg; ++i) {
            char name[192];
            const int r = row0[i], T = ts[i];
            std::snprintf(name, sizeof name, "batch segment %d: conv q matches per-token chain bitwise", i);
            expect_same_device(qconv.p + (size_t) r * kQCh, ref_pb[i].qconv, (size_t) T * kQCh, name);
            std::snprintf(name, sizeof name, "batch segment %d: conv k matches per-token chain bitwise", i);
            expect_same_device(kconv.p + (size_t) r * kKCh, ref_pb[i].kconv, (size_t) T * kKCh, name);
            std::snprintf(name, sizeof name, "batch segment %d: conv v matches per-token chain bitwise", i);
            expect_same_device(vconv.p + (size_t) r * kVCh, ref_pb[i].vconv, (size_t) T * kVCh, name);
            std::snprintf(name, sizeof name, "batch segment %d: GDP raw matches per-token chain bitwise", i);
            expect_same_device(raw.p + (size_t) r * kOutStride, ref_pb[i].gdp_out, (size_t) T * kOutStride, name);
            std::snprintf(name, sizeof name, "batch segment %d: gated norm matches per-token chain bitwise", i);
            expect_same_device(gated.p + (size_t) r * kOutStride, ref_pb[i].gated, (size_t) T * kOutStride, name);
            expect_bits_device(packed.p + (size_t) r * kPackedStride, ref_pb[i].packed, (size_t) T * kPackedStride,
                               "batch gated Q8_1 matches per-token chain");
            std::snprintf(name, sizeof name, "batch segment %d: live state matches per-token chain", i);
            expect_same_device(batch_pb[i].state, ref_pb[i].state, kGdpLayer, name);
            std::snprintf(name, sizeof name, "batch segment %d: live conv history matches", i);
            expect_same_device(batch_pb[i].hist, ref_pb[i].hist, kConvLayer, name);
            std::snprintf(name, sizeof name, "batch segment %d", i);
            compare_slots(ref_slots[i], batch_slots[i], T, name);
            compare_slot0(batch_slots[i], batch_slots[i].gdp0_host, batch_slots[i].conv0_host, name);
        }
        for (int i = 0; i < nseg; ++i) {
            seg_din[i].free();
            ref_pb[i].free();
            batch_pb[i].free();
            ref_slots[i].free();
            batch_slots[i].free();
        }
    }

    {
        constexpr int H = 3072;
        std::mt19937 rng(99);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        for (const int rows : {1, 4, 8}) {
            std::vector<uint16_t> streams0((size_t) rows * 3 * H);
            for (auto& v : streams0) v = halo::kernels::bf16_from_f32(dist(rng));
            std::vector<float> update((size_t) rows * H), add((size_t) rows * H);
            for (auto& v : update) v = dist(rng);
            for (auto& v : add) v = dist(rng);
            uint16_t wlogit[3], rlogit[3], nlogit[3], nlogit2[3], norm[H], norm2[H];
            for (auto& v : wlogit) v = halo::kernels::bf16_from_f32(dist(rng));
            for (auto& v : rlogit) v = halo::kernels::bf16_from_f32(dist(rng));
            for (auto& v : nlogit) v = halo::kernels::bf16_from_f32(dist(rng));
            for (auto& v : nlogit2) v = halo::kernels::bf16_from_f32(dist(rng));
            for (auto& v : norm) v = halo::kernels::bf16_from_f32(0.5f + dist(rng));
            for (auto& v : norm2) v = halo::kernels::bf16_from_f32(0.5f + dist(rng));
            uint16_t *sa = nullptr, *sb = nullptr, *dl = nullptr, *dn = nullptr, *dn2 = nullptr;
            float *up = nullptr, *ad = nullptr, *oa = nullptr, *ob = nullptr, *oc = nullptr, *od = nullptr;
            check(cudaMalloc(&sa, streams0.size() * 2) == cudaSuccess &&
                      cudaMalloc(&sb, streams0.size() * 2) == cudaSuccess &&
                      cudaMalloc(&dl, 12 * 2) == cudaSuccess &&
                      cudaMalloc(&dn, H * 2) == cudaSuccess &&
                      cudaMalloc(&dn2, H * 2) == cudaSuccess &&
                      cudaMalloc(&up, update.size() * 4) == cudaSuccess &&
                      cudaMalloc(&ad, add.size() * 4) == cudaSuccess &&
                      cudaMalloc(&oa, (size_t) rows * H * 4) == cudaSuccess &&
                      cudaMalloc(&ob, (size_t) rows * H * 4) == cudaSuccess &&
                      cudaMalloc(&oc, (size_t) rows * H * 4) == cudaSuccess &&
                      cudaMalloc(&od, (size_t) rows * H * 4) == cudaSuccess,
                  "wide parity buffers");
            check(cudaMemcpy(dl, wlogit, 6, cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(dl + 3, rlogit, 6, cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(dl + 6, nlogit, 6, cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(dl + 9, nlogit2, 6, cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(dn, norm, H * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(dn2, norm2, H * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(up, update.data(), update.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(ad, add.data(), add.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess,
                  "wide parity inputs");
            for (const bool use_add : {false, true}) {
                check(cudaMemcpy(sa, streams0.data(), streams0.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
                          cudaMemcpy(sb, streams0.data(), streams0.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess,
                      "wide parity streams reset");
                const float* add_ptr = use_add ? ad : nullptr;
                wide_write(sa, up, dl, dl + 3, H, rows, 0.1f, add_ptr, nullptr);
                wide_read_rms(sa, dl + 6, dn, H, rows, 1e-5f, oa, nullptr);
                wide_read_rms(sa, dl + 9, dn2, H, rows, 1e-5f, oc, nullptr);
                wide_write_read(sb, up, dl, dl + 3, H, rows, 0.1f, add_ptr, dl + 6, dn, 1e-5f, ob, nullptr,
                                nullptr, dl + 9, dn2, od, nullptr);
                check(cudaDeviceSynchronize() == cudaSuccess, "wide parity sync");
                const auto ha = download(sa, streams0.size(), "wide parity streams a");
                const auto hb = download(sb, streams0.size(), "wide parity streams b");
                check(ha == hb, "wide_write_read streams match separate calls bitwise");
                expect_same_device(oa, ob, (size_t) rows * H, "wide_write_read norm matches separate calls bitwise");
                expect_same_device(oc, od, (size_t) rows * H,
                                   "wide_write_read second norm matches separate calls bitwise");
                float sw[3], sr[3], fac[3], fac2[3];
                for (int s = 0; s < 3; ++s) {
                    auto sig = [](float x) { return 1.f / (1.f + std::exp(-x)); };
                    auto rnd = [](float x) {
                        return halo::kernels::f32_from_bf16(halo::kernels::bf16_from_f32(x));
                    };
                    sw[s] = rnd(2.f * sig(halo::kernels::f32_from_bf16(wlogit[s])));
                    sr[s] = rnd(1.f - 0.1f * sig(-halo::kernels::f32_from_bf16(rlogit[s])));
                    fac[s] = rnd(sig(halo::kernels::f32_from_bf16(nlogit[s])));
                    fac2[s] = rnd(sig(halo::kernels::f32_from_bf16(nlogit2[s])));
                }
                std::vector<float> want_out((size_t) rows * H), want_out2((size_t) rows * H);
                std::vector<uint16_t> want_streams = streams0;
                for (int r = 0; r < rows; ++r) {
                    double sq = 0.0, sq2 = 0.0;
                    for (int i = 0; i < H; ++i) {
                        float up = update[(size_t) r * H + i];
                        if (use_add) up += add[(size_t) r * H + i];
                        up = halo::kernels::f32_from_bf16(halo::kernels::bf16_from_f32(up));
                        for (int s = 0; s < 3; ++s) {
                            const size_t at = ((size_t) r * 3 + s) * H + i;
                            const float old = halo::kernels::f32_from_bf16(streams0[at]);
                            want_streams[at] = halo::kernels::bf16_from_f32(up * sw[s] + old * sr[s]);
                        }
                        float v = 0.f, v2 = 0.f;
                        for (int s = 0; s < 3; ++s) {
                            const size_t at = ((size_t) r * 3 + s) * H + i;
                            const float sv = halo::kernels::f32_from_bf16(want_streams[at]);
                            v += fac[s] * sv;
                            v2 += fac2[s] * sv;
                        }
                        want_out[(size_t) r * H + i] = v;
                        want_out2[(size_t) r * H + i] = v2;
                        sq += (double) v * (double) v;
                        sq2 += (double) v2 * (double) v2;
                    }
                    const float inv = 1.f / std::sqrt((float) (sq / (double) H) + 1e-5f);
                    const float inv2 = 1.f / std::sqrt((float) (sq2 / (double) H) + 1e-5f);
                    for (int i = 0; i < H; ++i) {
                        want_out[(size_t) r * H + i] *=
                            inv * halo::kernels::f32_from_bf16(norm[i]);
                        want_out2[(size_t) r * H + i] *=
                            inv2 * halo::kernels::f32_from_bf16(norm2[i]);
                    }
                }
                bool stream_ok = true;
                for (int r = 0; r < rows && stream_ok; ++r) {
                    for (int i = 0; i < H; ++i) {
                        for (int s = 0; s < 3; ++s) {
                            const size_t at = ((size_t) r * 3 + s) * H + i;
                            if (ha[at] != want_streams[at]) {
                                stream_ok = false;
                                break;
                            }
                        }
                        if (!stream_ok) break;
                    }
                }
                check(stream_ok, "wide_write streams match host reference");
                const std::vector<float> ho = download(oa, (size_t) rows * H, "wide norm host check");
                const std::vector<float> ho2 = download(oc, (size_t) rows * H, "wide norm2 host check");
                float max_err = 0.f, max_err2 = 0.f;
                for (size_t i = 0; i < ho.size(); ++i) {
                    max_err = std::max(max_err, std::fabs(ho[i] - want_out[i]));
                    max_err2 = std::max(max_err2, std::fabs(ho2[i] - want_out2[i]));
                }
                check(max_err < 1e-4f, "wide_read norm matches host reference");
                check(max_err2 < 1e-4f, "wide_read second norm matches host reference");
            }
            cudaFree(sa); cudaFree(sb); cudaFree(dl); cudaFree(dn); cudaFree(dn2); cudaFree(up); cudaFree(ad);
            cudaFree(oa); cudaFree(ob); cudaFree(oc); cudaFree(od);
        }
    }

    {
        constexpr int rows = 1025;  // one full 1,024-row scratch strip plus a partial strip
        const size_t nq = (size_t) rows * kQCh, nk = (size_t) rows * kKCh, nv = (size_t) rows * kVCh;
        const size_t nd = (size_t) rows * kHeads, nb = (size_t) rows * kHeads * kHouse;
        std::uniform_real_distribution<float> dist(-0.125f, 0.125f);
        std::vector<float> q(nq), k(nk), v(nv), d(nd), b(nb), s(kGdpLayer);
        for (float& x : q) x = dist(rng);
        for (float& x : k) x = dist(rng);
        for (float& x : v) x = dist(rng);
        std::normal_distribution<float> ctrl(0.f, 1.f);
        for (float& x : d) x = ctrl(rng);
        for (float& x : b) x = ctrl(rng);
        for (float& x : s) x = dist(rng);
        std::vector<uint16_t> alog(kHeads), dtb(kHeads);
        for (int i = 0; i < kHeads; ++i) {
            alog[i] = halo::kernels::bf16_from_f32(-1.5f);
            dtb[i] = halo::kernels::bf16_from_f32(0.f);
        }
        auto alloc_copy = [&](const std::vector<float>& x) {
            float* p = nullptr;
            check(cudaMalloc(&p, x.size() * sizeof(float)) == cudaSuccess, "tc gdp alloc");
            h2d(p, x, "tc gdp copy");
            return p;
        };
        float *q0 = alloc_copy(q), *k0 = alloc_copy(k), *v0 = alloc_copy(v), *d0 = alloc_copy(d), *b0 = alloc_copy(b),
              *s0 = alloc_copy(s);
        float *q1 = alloc_copy(q), *k1 = alloc_copy(k), *v1 = alloc_copy(v), *d1 = alloc_copy(d), *b1 = alloc_copy(b),
              *s1 = alloc_copy(s);
        float *o0 = nullptr, *o1 = nullptr;
        uint16_t *da = nullptr, *dt = nullptr;
        void* scratch = nullptr;
        check(cudaMalloc(&o0, (size_t) rows * kOutStride * sizeof(float)) == cudaSuccess, "tc out0 alloc");
        check(cudaMalloc(&o1, (size_t) rows * kOutStride * sizeof(float)) == cudaSuccess, "tc out1 alloc");
        check(cudaMalloc(&da, kHeads * sizeof(uint16_t)) == cudaSuccess, "tc alog alloc");
        check(cudaMalloc(&dt, kHeads * sizeof(uint16_t)) == cudaSuccess, "tc dtb alloc");
        check(cudaMalloc(&scratch, gdp_scan_tc_scratch_bytes()) == cudaSuccess, "tc scratch alloc");
        h2d(da, alog, "tc alog copy");
        h2d(dt, dtb, "tc dtb copy");
        gdp_prefill(q0, k0, v0, d0, b0, da, dt, s0, rows, o0, nullptr, nullptr);
        gdp_prefill(q1, k1, v1, d1, b1, da, dt, s1, rows, o1, nullptr, scratch);
        check(cudaDeviceSynchronize() == cudaSuccess, "tc gdp sync");
        auto rel = [&](const float* a, const float* c, size_t count, const char* what) {
            const auto lhs = download(a, count, what), rhs = download(c, count, what);
            double diff = 0, norm = 0;
            for (size_t i = 0; i < count; ++i) {
                const double x = lhs[i] - rhs[i];
                diff += x * x;
                norm += (double) lhs[i] * lhs[i];
            }
            const double err = std::sqrt(diff / norm);
            std::printf("%s relative L2: %.6g\n", what, err);
            return err;
        };
        const double out_err = rel(o0, o1, (size_t) rows * kOutStride, "tensor-core scan outputs");
        const double state_err = rel(s0, s1, kGdpLayer, "tensor-core scan final state");
        check(out_err < 1e-2, "tensor-core scan outputs within 1e-2 relative L2");
        check(state_err < 1e-2, "tensor-core scan final state within 1e-2 relative L2");
        h2d(q0, q, "tc normalized q reset");
        h2d(q1, q, "tc normalized q reset");
        h2d(k0, k, "tc normalized k reset");
        h2d(k1, k, "tc normalized k reset");
        h2d(d0, d, "tc normalized decay reset");
        h2d(d1, d, "tc normalized decay reset");
        h2d(b0, b, "tc normalized beta reset");
        h2d(b1, b, "tc normalized beta reset");
        h2d(s0, s, "tc normalized state reset");
        h2d(s1, s, "tc normalized state reset");
        gdp_prefill_normalized(q0, k0, v0, d0, b0, da, dt, s0, rows, o0, nullptr, nullptr);
        gdp_prefill_normalized(q1, k1, v1, d1, b1, da, dt, s1, rows, o1, nullptr, scratch);
        check(cudaDeviceSynchronize() == cudaSuccess, "tc normalized gdp sync");
        const double norm_out_err = rel(o0, o1, (size_t) rows * kOutStride, "tensor-core normalized outputs");
        const double norm_state_err = rel(s0, s1, kGdpLayer, "tensor-core normalized final state");
        check(norm_out_err < 1e-2, "tensor-core normalized outputs within 1e-2 relative L2");
        check(norm_state_err < 1e-2, "tensor-core normalized final state within 1e-2 relative L2");

        // Stage B copies every byte of a full strip, including the end of each packed record.
        // Leave the earlier calls on fresh allocations for initcheck.
        constexpr int strip = 1024;
        const size_t bytes = gdp_scan_tc_scratch_bytes();
        auto scan = [&](float* out) {
            check(gdp_scan_tc(q1, k1, v1, d1, b1, s0, s1, strip, out, scratch, nullptr), "full strip scan");
        };
        check(cudaMemset(scratch, 0xa5, bytes) == cudaSuccess, "first scratch fill");
        scan(o0);
        const auto first = download(static_cast<const uint8_t*>(scratch), bytes, "first packed strip");
        check(cudaMemset(scratch, 0x5a, bytes) == cudaSuccess, "second scratch fill");
        scan(o1);
        check(download(static_cast<const uint8_t*>(scratch), bytes, "second packed strip") == first,
              "packed GDP records must not retain previous scratch bytes");
        expect_bits_device(o0, o1, (size_t) strip * kOutStride, "full strip output independent of scratch");

        double us = 0;
        if (micro_time([&] { scan(o1); }, us) && us > 0)
            std::printf("microbench GDP scan: %d rows, %.2f us/call, %.1f GB/s of packed writes\n",
                        strip, us, (double) bytes / (us * 1000.0));
        cudaFree(q0); cudaFree(k0); cudaFree(v0); cudaFree(d0); cudaFree(b0); cudaFree(s0);
        cudaFree(q1); cudaFree(k1); cudaFree(v1); cudaFree(d1); cudaFree(b1); cudaFree(s1);
        cudaFree(o0); cudaFree(o1); cudaFree(da); cudaFree(dt); cudaFree(scratch);
    }

    // BF16 Q/K prefill parity: FP32 conv+norm -> gdp_prefill_normalized versus BF16 conv+norm ->
    // gdp_prefill_normalized_bf16. Covers the 16-row conv tile, 16-row TC chunk and 1,024-row scratch strip.
    {
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::uniform_real_distribution<float> dist_ctrl(-1.5f, 1.5f);
        std::normal_distribution<float> ctrl(0.f, 1.f);
        auto make_conv_w = [&](int C) {
            std::vector<uint16_t> w((size_t) C * 4);
            for (uint16_t& x : w) x = halo::kernels::bf16_from_f32(0.5f + dist(rng));
            return w;
        };
        const std::vector<uint16_t> qw = make_conv_w(kQCh);
        const std::vector<uint16_t> kw = make_conv_w(kKCh);
        const std::vector<uint16_t> vw = make_conv_w(kVCh);
        std::vector<uint16_t> alog(kHeads), dtb(kHeads);
        for (int i = 0; i < kHeads; ++i) {
            alog[i] = halo::kernels::bf16_from_f32(-1.5f);
            dtb[i] = halo::kernels::bf16_from_f32(0.f);
        }
        auto alloc_copy_u16 = [&](const std::vector<uint16_t>& x, const char* what) {
            uint16_t* p = nullptr;
            check(cudaMalloc(&p, x.size() * sizeof(uint16_t)) == cudaSuccess, what);
            h2d(p, x, what);
            return p;
        };
        auto alloc_copy_f32 = [&](const std::vector<float>& x, const char* what) {
            float* p = nullptr;
            check(cudaMalloc(&p, x.size() * sizeof(float)) == cudaSuccess, what);
            h2d(p, x, what);
            return p;
        };
        uint16_t* da = alloc_copy_u16(alog, "bf16 parity alog");
        uint16_t* dt = alloc_copy_u16(dtb, "bf16 parity dtb");
        uint16_t* qw_d = alloc_copy_u16(qw, "bf16 parity qw");
        uint16_t* kw_d = alloc_copy_u16(kw, "bf16 parity kw");
        uint16_t* vw_d = alloc_copy_u16(vw, "bf16 parity vw");
        void* scratch = nullptr;
        check(cudaMalloc(&scratch, gdp_scan_tc_scratch_bytes()) == cudaSuccess, "bf16 parity scratch");

        for (const int rows : {64, 100, 1025}) {
            const size_t nq = (size_t) rows * kQCh, nk = (size_t) rows * kKCh, nv = (size_t) rows * kVCh;
            const size_t nd = (size_t) rows * kHeads, nb = (size_t) rows * kHeads * kHouse;
            const size_t no = (size_t) rows * kOutStride;
            std::vector<float> qraw(nq), kraw(nk), vraw(nv), decay(nd), beta(nb), state0(kGdpLayer);
            for (float& x : qraw) x = dist(rng);
            for (float& x : kraw) x = dist(rng);
            for (float& x : vraw) x = dist(rng);
            for (float& x : decay) x = dist_ctrl(rng);
            for (float& x : beta) x = ctrl(rng);
            for (float& x : state0) x = dist(rng);
            std::vector<float> qhist0((size_t) 3 * kQCh), khist0((size_t) 3 * kKCh), vhist0((size_t) 3 * kVCh);
            for (float& x : qhist0) x = dist_ctrl(rng);
            for (float& x : khist0) x = dist_ctrl(rng);
            for (float& x : vhist0) x = dist_ctrl(rng);

            float* qraw_d = alloc_copy_f32(qraw, "bf16 parity qraw");
            float* kraw_d = alloc_copy_f32(kraw, "bf16 parity kraw");
            float* vraw_d = alloc_copy_f32(vraw, "bf16 parity vraw");
            float* qhist_old = alloc_copy_f32(qhist0, "bf16 parity qhist old");
            float* qhist_new = alloc_copy_f32(qhist0, "bf16 parity qhist new");
            float* khist_old = alloc_copy_f32(khist0, "bf16 parity khist old");
            float* khist_new = alloc_copy_f32(khist0, "bf16 parity khist new");
            float* vhist_d = alloc_copy_f32(vhist0, "bf16 parity vhist");
            float *qconv_f = nullptr, *kconv_f = nullptr, *vconv = nullptr;
            uint16_t *qconv_b = nullptr, *kconv_b = nullptr;
            check(cudaMalloc(&qconv_f, nq * sizeof(float)) == cudaSuccess, "bf16 parity qconv fp32");
            check(cudaMalloc(&kconv_f, nk * sizeof(float)) == cudaSuccess, "bf16 parity kconv fp32");
            check(cudaMalloc(&qconv_b, nq * sizeof(uint16_t)) == cudaSuccess, "bf16 parity qconv bf16");
            check(cudaMalloc(&kconv_b, nk * sizeof(uint16_t)) == cudaSuccess, "bf16 parity kconv bf16");
            check(cudaMalloc(&vconv, nv * sizeof(float)) == cudaSuccess, "bf16 parity vconv");
            float* d_old = alloc_copy_f32(decay, "bf16 parity decay old");
            float* b_old = alloc_copy_f32(beta, "bf16 parity beta old");
            float* d_new = alloc_copy_f32(decay, "bf16 parity decay new");
            float* b_new = alloc_copy_f32(beta, "bf16 parity beta new");
            float* s_old = alloc_copy_f32(state0, "bf16 parity state old");
            float* s_new = alloc_copy_f32(state0, "bf16 parity state new");
            float *o_old = nullptr, *o_new = nullptr;
            check(cudaMalloc(&o_old, no * sizeof(float)) == cudaSuccess, "bf16 parity out old");
            check(cudaMalloc(&o_new, no * sizeof(float)) == cudaSuccess, "bf16 parity out new");

            conv4_silu_norm_window(qraw_d, qhist_old, qw_d, kQCh, qconv_f, rows, true, nullptr);
            conv4_silu_norm_window(kraw_d, khist_old, kw_d, kKCh, kconv_f, rows, false, nullptr);
            conv4_silu_window(vraw_d, vhist_d, vw_d, kVCh, vconv, nullptr, 0, 0, rows, nullptr);
            check(conv4_silu_norm_window_bf16(qraw_d, qhist_new, qw_d, kQCh, qconv_b, rows, true, nullptr),
                  "BF16 conv Q window launches");
            check(conv4_silu_norm_window_bf16(kraw_d, khist_new, kw_d, kKCh, kconv_b, rows, false, nullptr),
                  "BF16 conv K window launches");
            check(cudaDeviceSynchronize() == cudaSuccess, "bf16 parity conv sync");

            const std::vector<float> qf = download(qconv_f, nq, "bf16 parity qconv fp32 download");
            const std::vector<float> kf = download(kconv_f, nk, "bf16 parity kconv fp32 download");
            const std::vector<uint16_t> qb = download(qconv_b, nq, "bf16 parity qconv bf16 download");
            const std::vector<uint16_t> kb = download(kconv_b, nk, "bf16 parity kconv bf16 download");
            bool qround_ok = true, kround_ok = true;
            for (size_t i = 0; i < nq; ++i) {
                if (qb[i] != halo::kernels::bf16_from_f32(qf[i])) {
                    qround_ok = false;
                    break;
                }
            }
            for (size_t i = 0; i < nk; ++i) {
                if (kb[i] != halo::kernels::bf16_from_f32(kf[i])) {
                    kround_ok = false;
                    break;
                }
            }
            check(qround_ok, "BF16 conv Q rows equal RNE rounding of FP32 rows");
            check(kround_ok, "BF16 conv K rows equal RNE rounding of FP32 rows");
            expect_bits_device(qhist_old, qhist_new, (size_t) 3 * kQCh, "BF16 conv Q history matches FP32 path");
            expect_bits_device(khist_old, khist_new, (size_t) 3 * kKCh, "BF16 conv K history matches FP32 path");

            gdp_prefill_normalized(qconv_f, kconv_f, vconv, d_old, b_old, da, dt, s_old, rows, o_old, nullptr, scratch);
            check(gdp_prefill_normalized_bf16(qconv_b, kconv_b, vconv, d_new, b_new, da, dt, s_new, rows, o_new,
                                              nullptr, scratch),
                  "gdp_prefill_normalized_bf16 launches");
            check(cudaDeviceSynchronize() == cudaSuccess, "bf16 parity gdp sync");

            expect_bits_device(d_old, d_new, nd, "BF16 prefill decay controls match FP32 path bitwise");
            expect_bits_device(b_old, b_new, nb, "BF16 prefill beta controls match FP32 path bitwise");
            expect_bits_device(o_old, o_new, no, "BF16 prefill outputs match FP32 path bitwise");
            expect_bits_device(s_old, s_new, (size_t) kGdpLayer, "BF16 prefill state matches FP32 path bitwise");

            cudaFree(qraw_d); cudaFree(kraw_d); cudaFree(vraw_d);
            cudaFree(qhist_old); cudaFree(qhist_new); cudaFree(khist_old); cudaFree(khist_new); cudaFree(vhist_d);
            cudaFree(qconv_f); cudaFree(kconv_f); cudaFree(qconv_b); cudaFree(kconv_b); cudaFree(vconv);
            cudaFree(d_old); cudaFree(b_old); cudaFree(d_new); cudaFree(b_new);
            cudaFree(s_old); cudaFree(s_new); cudaFree(o_old); cudaFree(o_new);
            std::printf("BF16 conv+norm -> gdp_prefill_normalized_bf16 parity: rows=%d\n", rows);
        }

        // Guard checks: the BF16 entry points refuse the FP32/fallback geometry without launching.
        check(!conv4_silu_norm_window_bf16(nullptr, nullptr, nullptr, kQCh, nullptr, 63, true, nullptr),
              "BF16 conv window rejects T < 64");
        check(!conv4_silu_norm_window_bf16(nullptr, nullptr, nullptr, 100, nullptr, 64, false, nullptr),
              "BF16 conv window rejects C not a multiple of 256");
        std::vector<float> guard_d((size_t) 63 * kHeads), guard_b((size_t) 63 * kHeads * kHouse);
        for (float& x : guard_d) x = dist(rng);
        for (float& x : guard_b) x = dist(rng);
        float* gd = alloc_copy_f32(guard_d, "bf16 guard decay");
        float* gb = alloc_copy_f32(guard_b, "bf16 guard beta");
        check(!gdp_prefill_normalized_bf16(nullptr, nullptr, nullptr, gd, gb, da, dt, nullptr, 63, nullptr, nullptr,
                                          scratch),
              "gdp_prefill_normalized_bf16 rejects rows < 64");
        expect_same_host(gd, guard_d, "gdp_prefill_normalized_bf16 rejection leaves decay unchanged");
        expect_same_host(gb, guard_b, "gdp_prefill_normalized_bf16 rejection leaves beta unchanged");
        check(!gdp_scan_tc_eligible(nullptr, nullptr, nullptr, nullptr, nullptr, 64, nullptr, nullptr),
              "gdp_scan_tc_eligible rejects absent state and scratch");

        cudaFree(gd); cudaFree(gb);
        cudaFree(da); cudaFree(dt); cudaFree(qw_d); cudaFree(kw_d); cudaFree(vw_d); cudaFree(scratch);
    }

    run_abort_checks(argv[0]);
    run_microbench();

    if (failures != 0) {
        std::printf("gdp_window_test FAILED: %d\n", failures);
        return 1;
    }
    std::printf("all gdp window parity tests passed\n");
    return 0;
}
