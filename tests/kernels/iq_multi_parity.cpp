// tests/kernels/iq_multi_parity.cpp - the IQ kernels that decode each weight part once for every
// column / entry, against the older kernels that decode it again per column.  Synthetic blocks, no model.
//
//     build/iq_multi_parity            the checks (a ctest; needs the GPU)
//     build/iq_multi_parity --bench    the checks, then old/new timings of both paths
//
// (1) iq_mmvq, every format it takes, ncols 1..8 and 11 (the > 8 split): the new output must be BITWISE equal to
//     the old one (iq_set_old_kernels), and within float rounding of a double reference built from the GPU's own
//     dequantizer (validated against gguf-py by iq_parity) and the dequantized q8_1 activations - a gross-error
//     guard, not the contract.
// (2) native_expert_grouped, every gate/up format with the down formats: groups of 0..11 entries (more than a pass
//     of GRP_NC), unused grid rows (cap_groups > groups), scattered destinations; bitwise, new vs old, the rows it
//     must not write included.
// (3) iq_mmvq's IQ3_S columns on the tensor-core kernel (MMVQ_MMA, turned on here where the device has it)
//     against the old kernel, bitwise; with MMVQ_MMA=1 in the environment (1) takes it as well.
//
// NVFP4 blocks come in three scale profiles (narrow; pack-like block values with 2e-5..2e-4 tails; pack-like with scale
// bytes 0x7F, 0xFF, bit 7 set, 0 and subnormals), all of which every path must decode alike.
//
// Random bytes are valid codes for every format here (all grid indices are in range); only the fp16 block scales
// are set, small enough that the grouped path's SwiGLU output keeps a finite fp16 q8_1 scale.
#include "halo/kernels/f16_bits.hpp"
#include "halo/kernels/iq_kernels.hpp"
#include "halo/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace k = halo::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template<typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}

const char* name_of(int t) {
    switch (t) {
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 29: return "IQ1_M";
        case 42: return "Q2_0";
        case 40: return "NVFP4";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        default: return "?";
    }
}
int block_values(int t) { return t == 20 || t == 7 || t == 8 ? 32 : t == 42 || t == 40 ? 64 : 256; }
// A UE4M3 sub-block scale byte.  Profile 0: exponent 1..4 (small blocks).  Profile 1: exponent 6..14, block values in
// the hundreds as the packs' are (their tails are 1e-5..1e-4).  Profile 2: profile 1 with the odd bytes mixed in: 0x7F
// (the NaN code, decoded as 0), the sign bit set (ignored), zero and subnormals.
uint8_t nvfp4_scale_byte(int prof, std::mt19937& rng) {
    if (prof == 0) return (uint8_t) (((1 + rng() % 4) << 3) | (rng() & 7));
    const uint8_t v = (uint8_t) (((6 + rng() % 9) << 3) | (rng() & 7));
    if (prof == 1) return v;
    switch (rng() % 8) {
        case 0: return 0x7F;
        case 1: return (uint8_t) (v | 0x80);
        case 2: return 0xFF;
        case 3: return 0x00;
        case 4: return (uint8_t) (rng() & 7);   // subnormal
        default: return v;
    }
}
// The FP32 tail scale: profile 0 in 0.5 .. 2, else log-uniform in 2e-5 .. 2e-4 (what the packs carry).
float nvfp4_tail_scale(int prof, std::mt19937& rng) {
    if (prof == 0) return std::uniform_real_distribution<float>(0.5f, 2.0f)(rng);
    return 2e-5f * std::exp(std::uniform_real_distribution<float>(0.0f, std::log(10.0f))(rng));
}
// The NVFP4 scale profile of the blob being made (-1: a random one per matrix)
int g_nv_profile = -1;
// NVFP4 experts end in {s_gate, s_up, s_down, 0}: FP32 scales
void append_nvfp4_tail(std::vector<uint8_t>& b, std::mt19937& rng) {
    const int prof = g_nv_profile >= 0 ? g_nv_profile : 0;
    const float t[4] = {nvfp4_tail_scale(prof, rng), nvfp4_tail_scale(prof, rng), nvfp4_tail_scale(prof, rng), 0.0f};
    const uint8_t* p = (const uint8_t*) t;
    b.insert(b.end(), p, p + sizeof t);
}


// `rows` rows of `n` values of format t: random bytes, then a finite fp16 scale in every block
std::vector<uint8_t> random_rows(int t, int64_t rows, int64_t n, std::mt19937& rng) {
    const size_t rb = k::iq_row_bytes(t, n), bs = k::iq_row_bytes(t, block_values(t));
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255), ex(2, 8), man(0, 1023), sgn(0, 3);
    for (auto& b : w) b = (uint8_t) byte(rng);
    for (size_t o = 0; o < w.size(); o += bs) {
        if (t == 40) {
            // NVFP4: four UE4M3 sub-block scales (profiles in nvfp4_scale_byte)
            const int prof = g_nv_profile >= 0 ? g_nv_profile : (int) (rng() % 3);
            for (int j = 0; j < 4; ++j) w[o + j] = nvfp4_scale_byte(prof, rng);
        } else if (t == 29) {
            // IQ1_M: the fp16 scale is the top nibbles of the four scale words (bytes 48..55); nibble 3 carries the
            // sign and the exponent's top bits: 0x1 / 0x2 (or 0x9 / 0xA) keeps it in 2^-11 .. 2^-3
            const uint8_t nib = (uint8_t) ((sgn(rng) == 0 ? 0x8 : 0x0) | (1 + (byte(rng) & 1)));
            w[o + 55] = (uint8_t) ((w[o + 55] & 0x0F) | (nib << 4));
        } else if (t == 12 || t == 13 || t == 7) {
            // K-quants and Q5_1: two fp16 scales {d, dmin} / {d, m}, small so SwiGLU keeps a finite fp16 q8_1 scale
            for (int j = 0; j < 2; ++j) {
                const uint16_t h = (uint16_t) ((sgn(rng) == 0 ? 0x8000 : 0) | ((2 + byte(rng) % 4) << 10) | man(rng));
                std::memcpy(&w[o + 2 * j], &h, 2);
            }
        } else {
            const uint16_t h = (uint16_t) ((sgn(rng) == 0 ? 0x8000 : 0) | (ex(rng) << 10) | man(rng));   // 2^-13 .. 2^-6
            std::memcpy(&w[o], &h, 2);
        }
    }
    return w;
}

std::vector<float> random_x(size_t n, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(n);
    for (auto& v : x) v = nd(rng);
    return x;
}

// q8_1 blocks (fp16 scale, fp16 sum, 32 int8) back to floats
std::vector<double> dequant_q8_1(const std::vector<uint8_t>& q, size_t n) {
    std::vector<double> v(n);
    for (size_t b = 0; b < n / 32; ++b) {
        uint16_t dh;
        std::memcpy(&dh, &q[b * 36], 2);
        const double d = k::f32_from_f16(dh);
        for (int i = 0; i < 32; ++i) v[b * 32 + i] = d * (int8_t) q[b * 36 + 4 + i];
    }
    return v;
}

// ------------------------------------------------------------------------------------------------ (1) iq_mmvq
void check_mmvq(int t, int n_in, int n_out, cudaStream_t s, std::mt19937& rng) {
    const auto w = random_rows(t, n_out, n_in, rng);
    uint8_t* dw = dalloc<uint8_t>(w.size());
    ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "w");
    // the double reference's weights: the GPU dequantizer (iq_parity checks it against gguf-py)
    float* dwf = dalloc<float>((size_t) n_out * n_in);
    k::iq_dequant_f32(t, dw, (int64_t) n_out * n_in, dwf, s);
    std::vector<float> wf((size_t) n_out * n_in);
    ck(cudaMemcpy(wf.data(), dwf, wf.size() * 4, cudaMemcpyDeviceToHost), "wf");
    const int max_cols = 11;
    const auto x = random_x((size_t) max_cols * n_in, rng);
    float* dx = dalloc<float>(x.size());
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    const size_t xq_bytes = (size_t) max_cols * (n_in / 32) * 36;
    uint8_t* dxq = dalloc<uint8_t>(xq_bytes);
    k::quantize_q8_1_rows(dx, max_cols, n_in, dxq, s);
    std::vector<uint8_t> xq(xq_bytes);
    ck(cudaMemcpy(xq.data(), dxq, xq_bytes, cudaMemcpyDeviceToHost), "xq");
    const auto xd = dequant_q8_1(xq, (size_t) max_cols * n_in);
    float* dy_old = dalloc<float>((size_t) max_cols * n_out);
    float* dy_new = dalloc<float>((size_t) max_cols * n_out);
    std::vector<float> y_old((size_t) max_cols * n_out), y_new(y_old.size());
    const int cols[] = {1, 2, 3, 4, 5, 6, 7, 8, 11};
    int bad = 0;
    double worst = 0.0;
    for (int nc : cols) {
        ck(cudaMemset(dy_old, 0xFF, y_old.size() * 4), "memset");
        ck(cudaMemset(dy_new, 0xFF, y_new.size() * 4), "memset");
        k::iq_set_old_kernels(true);
        k::iq_mmvq(t, dw, dxq, dy_old, n_in, n_out, nc, s);
        k::iq_set_old_kernels(false);
        k::iq_mmvq(t, dw, dxq, dy_new, n_in, n_out, nc, s);
        ck(cudaStreamSynchronize(s), "sync");
        ck(cudaMemcpy(y_old.data(), dy_old, y_old.size() * 4, cudaMemcpyDeviceToHost), "y_old");
        ck(cudaMemcpy(y_new.data(), dy_new, y_new.size() * 4, cudaMemcpyDeviceToHost), "y_new");
        size_t diff = 0;
        for (size_t i = 0; i < y_old.size(); ++i) diff += std::memcmp(&y_old[i], &y_new[i], 4) != 0;
        double num = 0, den = 0;
        bool finite = true;
        for (int c = 0; c < nc; ++c)
            for (int r = 0; r < n_out; ++r) {
                double acc = 0;
                for (int i = 0; i < n_in; ++i) acc += (double) wf[(size_t) r * n_in + i] * xd[(size_t) c * n_in + i];
                const float g = y_new[(size_t) c * n_out + r];
                finite = finite && std::isfinite(g);
                num += std::fabs(g - acc);
                den += std::fabs(acc);
            }
        const double rel = num / (den + 1e-30);
        worst = std::max(worst, rel);
        if (diff != 0 || !finite || !(rel < 1e-2)) {
            std::printf("  %-8s %5d x %5d  ncols %2d: %zu outputs differ from the old kernel, ref rel %.2e%s  FAIL\n",
                        name_of(t), n_out, n_in, nc, diff, rel, finite ? "" : ", non-finite");
            ++bad;
        }
    }
    std::printf("%-8s type %2d  %5d x %5d  iq_mmvq ncols 1..8, 11: %s (ref rel <= %.2e)\n", name_of(t), t, n_out, n_in,
                bad ? "FAIL" : "bitwise equal to the old kernel", worst);
    g_fail += bad;
    cudaFree(dw); cudaFree(dwf); cudaFree(dx); cudaFree(dxq); cudaFree(dy_old); cudaFree(dy_new);
}

// (3) MMVQ_MMA: iq_mmvq's IQ3_S columns on the tensor-core kernel, turned on here where the device has it,
// against the old per-column kernel (iq_set_old_kernels, which the tensor-core path never takes), bitwise; with row
// tails, both block sizes the launcher picks, and weights / activations off their 4- and 16-byte alignment.  Every
// call must take the tensor-core kernel (its launch counter), or the check checked nothing.
void check_mmvq_mma(cudaStream_t s, std::mt19937& rng) {
    if (!k::iq_mmvq_mma_available()) {
        std::printf("IQ3_S    tensor-core iq_mmvq (MMVQ_MMA): not available on this device or build "
                    "(needs int8 tensor cores): skipped\n");
        return;
    }
    const bool env = k::iq_mmvq_mma();
    struct Shape { int n_in, n_out, w_off, x_off; };
    const Shape shapes[] = {{2560, 6144, 0, 0}, {2560, 67, 0, 0}, {1024, 5, 0, 0}, {5120, 300, 0, 0},
                            {512, 6000, 0, 0},  {2560, 1000, 2, 4}};
    for (const Shape& sh : shapes) {
        const auto w = random_rows(21, sh.n_out, sh.n_in, rng);
        uint8_t* dw = dalloc<uint8_t>(w.size() + 16);
        ck(cudaMemcpy(dw + sh.w_off, w.data(), w.size(), cudaMemcpyHostToDevice), "w");
        const auto x = random_x((size_t) 8 * sh.n_in, rng);
        float* dx = dalloc<float>(x.size());
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        uint8_t* dxq = dalloc<uint8_t>((size_t) 8 * (sh.n_in / 32) * 36 + 16);
        k::quantize_q8_1_rows(dx, 8, sh.n_in, dxq + sh.x_off, s);
        float* dy_old = dalloc<float>((size_t) 8 * sh.n_out);
        float* dy_new = dalloc<float>((size_t) 8 * sh.n_out);
        std::vector<uint32_t> y_old((size_t) 8 * sh.n_out), y_new(y_old.size());
        int bad = 0;
        for (int nc = 2; nc <= 8; ++nc) {
            ck(cudaMemset(dy_old, 0xFF, y_old.size() * 4), "memset");
            ck(cudaMemset(dy_new, 0xFE, y_new.size() * 4), "memset");
            k::iq_set_old_kernels(true);
            k::iq_mmvq(21, dw + sh.w_off, dxq + sh.x_off, dy_old, sh.n_in, sh.n_out, nc, s);
            k::iq_set_old_kernels(false);
            k::iq_set_mmvq_mma(true);
            const long before = k::iq_mmvq_mma_launches();
            k::iq_mmvq(21, dw + sh.w_off, dxq + sh.x_off, dy_new, sh.n_in, sh.n_out, nc, s);
            const long launches = k::iq_mmvq_mma_launches() - before;
            k::iq_set_mmvq_mma(env);
            ck(cudaStreamSynchronize(s), "sync");
            ck(cudaMemcpy(y_old.data(), dy_old, y_old.size() * 4, cudaMemcpyDeviceToHost), "y_old");
            ck(cudaMemcpy(y_new.data(), dy_new, y_new.size() * 4, cudaMemcpyDeviceToHost), "y_new");
            size_t diff = 0;
            bool finite = true;
            for (size_t i = 0; i < (size_t) nc * sh.n_out; ++i) {   // the columns written (the rest keep their fills)
                diff += y_old[i] != y_new[i];
                float f;
                std::memcpy(&f, &y_new[i], 4);
                finite = finite && std::isfinite(f);
            }
            for (size_t i = (size_t) nc * sh.n_out; i < y_new.size(); ++i)   // and nothing past them
                diff += y_new[i] != 0xFEFEFEFEu;
            if (diff != 0 || !finite || launches != 1) {
                std::printf("  IQ3_S    %5d x %5d  ncols %d%s: %zu outputs differ from the old kernel%s%s  FAIL\n",
                            sh.n_out, sh.n_in, nc, sh.w_off || sh.x_off ? " (off-aligned)" : "", diff,
                            finite ? "" : ", non-finite", launches == 1 ? "" : ", the tensor-core kernel did not run");
                ++bad;
            }
        }
        std::printf("IQ3_S    type 21  %5d x %5d  tensor-core iq_mmvq ncols 2..8%s: %s\n", sh.n_out, sh.n_in,
                    sh.w_off || sh.x_off ? " (off-aligned)" : "", bad ? "FAIL" : "bitwise equal to the old kernel");
        g_fail += bad;
        cudaFree(dw); cudaFree(dx); cudaFree(dxq); cudaFree(dy_old); cudaFree(dy_new);
    }
}

// ---------------------------------------------------------------------------------- (2) native_expert_grouped
struct Grouped {
    k::NativeExpertLayout L;
    int n_groups = 0, n_ent = 0, cap_groups = 0, cap_ent = 0, n_tok = 0;
    std::vector<uint8_t*> blobs;
    unsigned long long* dptr = nullptr;
    int32_t *dstart = nullptr, *dn = nullptr, *ddst = nullptr, *dtok = nullptr;
    float* dx = nullptr;
    uint8_t *dxq = nullptr, *dscr = nullptr;
    float* dout = nullptr;
    size_t out_floats = 0;

    Grouped(int gu, int dt, int64_t H, int64_t FF, const std::vector<int>& counts, int tokens, std::mt19937& rng) {
        L = k::native_expert_layout(gu, dt, H, FF);
        n_groups = (int) counts.size();
        cap_groups = n_groups + 2;              // the extra grid rows must exit
        n_tok = tokens;
        std::vector<int32_t> start(1, 0), tok, dst;
        for (int c : counts) start.push_back(start.back() + c);
        n_ent = start.back();
        cap_ent = n_ent + 3;
        std::uniform_int_distribution<int> tk(0, tokens - 1);
        for (int e = 0; e < n_ent; ++e) tok.push_back(tk(rng));
        dst.resize(n_ent);
        std::iota(dst.begin(), dst.end(), 0);
        std::shuffle(dst.begin(), dst.end(), rng);
        std::vector<unsigned long long> ptr;
        for (int g = 0; g < n_groups; ++g) {
            // one blob per group: gate rows | up rows (format gu, H values) | down rows (format dt, FF values)
            g_nv_profile = g % 3;   // the narrow, the pack-like, the pack-like with odd scale bytes
            auto b = random_rows(gu, 2 * FF, H, rng);
            const auto d = random_rows(dt, H, FF, rng);
            b.insert(b.end(), d.begin(), d.end());
            if (gu == 40) append_nvfp4_tail(b, rng);
            g_nv_profile = -1;
            if (b.size() != L.bytes) { std::fprintf(stderr, "blob size %zu != %zu\n", b.size(), L.bytes); std::exit(2); }
            uint8_t* db = dalloc<uint8_t>(b.size());
            ck(cudaMemcpy(db, b.data(), b.size(), cudaMemcpyHostToDevice), "blob");
            blobs.push_back(db);
            ptr.push_back((unsigned long long) db);
        }
        dptr = dalloc<unsigned long long>(cap_groups);
        dstart = dalloc<int32_t>(cap_groups + 1);
        dn = dalloc<int32_t>(1);
        ddst = dalloc<int32_t>(cap_ent);
        dtok = dalloc<int32_t>(cap_ent);
        ck(cudaMemcpy(dptr, ptr.data(), ptr.size() * 8, cudaMemcpyHostToDevice), "ptr");
        ck(cudaMemcpy(dstart, start.data(), start.size() * 4, cudaMemcpyHostToDevice), "start");
        ck(cudaMemcpy(dn, &n_groups, 4, cudaMemcpyHostToDevice), "n");
        if (n_ent) {
            ck(cudaMemcpy(ddst, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice), "dst");
            ck(cudaMemcpy(dtok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice), "tok");
        }
        const auto x = random_x((size_t) tokens * H, rng);
        dx = dalloc<float>(x.size());
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        dxq = dalloc<uint8_t>((size_t) tokens * (H / 32) * 36);
        dscr = dalloc<uint8_t>(k::native_expert_scratch_bytes(cap_ent, FF));
        out_floats = (size_t) cap_ent * H;
        dout = dalloc<float>(out_floats);
    }
    ~Grouped() {
        for (auto* b : blobs) cudaFree(b);
        cudaFree(dptr); cudaFree(dstart); cudaFree(dn); cudaFree(ddst); cudaFree(dtok);
        cudaFree(dx); cudaFree(dxq); cudaFree(dscr); cudaFree(dout);
    }
    void run(bool old, cudaStream_t s) {
        k::iq_set_old_kernels(old);
        k::quantize_q8_1_rows(dx, n_tok, L.n_embd, dxq, s);
        k::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, cap_groups, cap_ent, dxq, dscr, dout, s);
        k::iq_set_old_kernels(false);
    }
    std::vector<float> result(bool old, cudaStream_t s) {
        ck(cudaMemset(dout, 0xFF, out_floats * 4), "memset");      // NaN rows: must stay NaN where nothing writes
        ck(cudaMemset(dscr, 0, k::native_expert_scratch_bytes(cap_ent, L.n_ff)), "memset");
        run(old, s);
        ck(cudaStreamSynchronize(s), "sync");
        std::vector<float> o(out_floats);
        ck(cudaMemcpy(o.data(), dout, o.size() * 4, cudaMemcpyDeviceToHost), "out");
        return o;
    }
};

void check_grouped(int gu, int dt, int64_t H, int64_t FF, cudaStream_t s, std::mt19937& rng) {
    // 0..11 entries per group: one pass, a partial pass, two passes and three passes of GRP_NC = 4
    Grouped G(gu, dt, H, FF, {1, 3, 4, 5, 0, 8, 2, 11, 1}, 8, rng);
    const auto a = G.result(true, s), b = G.result(false, s);
    size_t diff = 0;
    bool finite = true;
    for (size_t i = 0; i < a.size(); ++i) {
        diff += std::memcmp(&a[i], &b[i], 4) != 0;
        if (i < (size_t) G.n_ent * H) finite = finite && std::isfinite(b[i]);
    }
    const bool ok = diff == 0 && finite;
    std::printf("%-8s/%-7s %5lld x %4lld  native_expert_grouped, %d groups, %d entries: %s\n", name_of(gu),
                name_of(dt), (long long) H, (long long) FF, G.n_groups, G.n_ent,
                ok ? "bitwise equal to the old kernels" : "FAIL");
    if (!ok) {
        std::printf("  %zu of %zu floats differ%s\n", diff, a.size(), finite ? "" : ", non-finite outputs");
        ++g_fail;
    }
}

void check_q8_1_indexed(cudaStream_t s, std::mt19937& rng) {
    const int rows = 8, cols = 768;
    const auto x = random_x((size_t) rows * cols, rng);
    std::vector<int32_t> ids((size_t) rows);
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), rng);
    std::vector<float> gathered(x.size());
    for (int r = 0; r < rows; ++r)
        std::copy_n(x.begin() + (size_t) ids[(size_t) r] * cols, cols, gathered.begin() + (size_t) r * cols);
    float* dx = dalloc<float>(x.size());
    float* dg = dalloc<float>(gathered.size());
    int32_t* di = dalloc<int32_t>((size_t) rows);
    const size_t bytes = (size_t) rows * (cols / 32) * 36;
    uint8_t* dr = dalloc<uint8_t>(bytes);
    uint8_t* dn = dalloc<uint8_t>(bytes);
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMemcpy(dg, gathered.data(), gathered.size() * 4, cudaMemcpyHostToDevice), "gathered");
    ck(cudaMemcpy(di, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
    k::quantize_q8_1_rows(dg, rows, cols, dr, s);
    k::quantize_q8_1_rows_indexed(dx, di, rows, cols, dn, s);
    ck(cudaStreamSynchronize(s), "sync");
    std::vector<uint8_t> r(bytes), n(bytes);
    ck(cudaMemcpy(r.data(), dr, bytes, cudaMemcpyDeviceToHost), "ref");
    ck(cudaMemcpy(n.data(), dn, bytes, cudaMemcpyDeviceToHost), "new");
    const bool ok = std::memcmp(r.data(), n.data(), bytes) == 0;
    std::printf("quantize_q8_1_rows_indexed %d x %d: %s\n", rows, cols, ok ? "bitwise equal" : "FAIL");
    if (!ok) ++g_fail;
    cudaFree(dx); cudaFree(dg); cudaFree(di); cudaFree(dr); cudaFree(dn);
}

// ------------------------------------------------------------------ (4) grouped single-W1 clamped-ReLU^2 path
// Compared against the current per-group sequence (quantize_q8_1_rows_indexed + iq_mmvq, clamped_relu2,
// quantize_q8_1_rows, iq_mmvq).  The activation uses iq_native_clamped_relu2, the exact device clamped_relu2
// formula (the model_mistral5 library is not linked into this target), so every stage is checked bitwise.
void check_single_grouped(int w1, int w2, cudaStream_t s, std::mt19937& rng) {
    constexpr int kH = 768, kFF = 4096, kMaxTok = 4, kMaxEnt = 8;
    const size_t rb1 = k::iq_row_bytes(w1, kH), rb2 = k::iq_row_bytes(w2, kFF);
    const size_t w1_bytes = rb1 * (size_t) kFF;
    const size_t xq_tok = (size_t) (kH / 32) * 36, hq_row = (size_t) (kFF / 32) * 36;
    // two synthetic experts; adjacent and separated duplicate pointers across entries 1..8
    const int pat[kMaxEnt] = {0, 0, 1, 0, 1, 1, 0, 1};
    uint8_t* dblob[2] = {};
    uint64_t blob_addr[2] = {};
    for (int b = 0; b < 2; ++b) {
        auto blob = random_rows(w1, kFF, kH, rng);
        const auto down = random_rows(w2, kH, kFF, rng);
        blob.insert(blob.end(), down.begin(), down.end());
        const size_t off = (size_t) b * 2;   // 0 and 2: blob pointers need not be 4-byte aligned
        dblob[b] = dalloc<uint8_t>(off + blob.size());
        ck(cudaMemcpy(dblob[b] + off, blob.data(), blob.size(), cudaMemcpyHostToDevice), "blob");
        blob_addr[b] = (uint64_t) (uintptr_t) (dblob[b] + off);
    }
    uint64_t* dptr = dalloc<uint64_t>(kMaxEnt);
    int32_t* drows = dalloc<int32_t>(kMaxEnt);
    int32_t* dids = dalloc<int32_t>(kMaxTok);
    float* dx = dalloc<float>((size_t) kMaxTok * kH);
    uint8_t* dxq = dalloc<uint8_t>((size_t) kMaxTok * xq_tok);
    uint8_t* dxq_grp = dalloc<uint8_t>((size_t) kMaxEnt * xq_tok);
    float* dh_new = dalloc<float>((size_t) kMaxEnt * kFF);
    uint8_t* dhq_new = dalloc<uint8_t>((size_t) kMaxEnt * hq_row);
    float* dpart_new = dalloc<float>((size_t) kMaxEnt * kH);
    float* dh_ref = dalloc<float>((size_t) kMaxEnt * kFF);
    uint8_t* dhq_ref = dalloc<uint8_t>((size_t) kMaxEnt * hq_row);
    float* dpart_ref = dalloc<float>((size_t) kMaxEnt * kH);
    float* dpart_stage = dalloc<float>((size_t) kMaxEnt * kH);
    const int32_t ids[kMaxTok] = {0, 1, 2, 3};
    ck(cudaMemcpy(dids, ids, sizeof ids, cudaMemcpyHostToDevice), "ids");

    long long total_w1_diff = 0, total_w2_stage_diff = 0, total_hq_diff = 0, total_full_diff = 0;
    long long total_floats = 0;
    double worst_max_rel = 0.0, worst_mean_rel = 0.0;
    int bad = 0;
    for (int nt = 1; nt <= kMaxTok; ++nt) {
        const auto xh = random_x((size_t) nt * kH, rng);
        ck(cudaMemcpy(dx, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice), "x");
        for (int ent = 1; ent <= kMaxEnt; ++ent) {
            std::vector<uint64_t> ptrs((size_t) ent);
            std::vector<int32_t> rows((size_t) ent);
            for (int e = 0; e < ent; ++e) {
                ptrs[(size_t) e] = blob_addr[pat[e]];
                rows[(size_t) e] = e == 0 ? 0 : (e == 1 ? 0 : e % nt);   // duplicate token rows
            }
            ck(cudaMemcpy(dptr, ptrs.data(), ptrs.size() * 8, cudaMemcpyHostToDevice), "dptr");
            ck(cudaMemcpy(drows, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice), "rows");
            const size_t h_floats = (size_t) ent * kFF, p_floats = (size_t) ent * kH;
            const size_t hq_bytes = (size_t) ent * hq_row;
            ck(cudaMemsetAsync(dh_new, 0xFE, (size_t) kMaxEnt * kFF * 4, s), "memset");
            ck(cudaMemsetAsync(dhq_new, 0xFE, (size_t) kMaxEnt * hq_row, s), "memset");
            ck(cudaMemsetAsync(dpart_new, 0xFE, (size_t) kMaxEnt * kH * 4, s), "memset");

            k::quantize_q8_1_rows_indexed(dx, dids, nt, kH, dxq, s);
            k::iq_native_single_w1_grouped(w1, rb1, dptr, drows, ent, nt, dxq, dh_new, s);
            k::iq_native_act_quant_grouped(dh_new, ent, dhq_new, s);
            k::iq_native_single_w2_grouped(w2, rb2, w1_bytes, dptr, ent, dhq_new, dpart_new, s);
            ck(cudaStreamSynchronize(s), "sync new");

            bool tail_ok = true;
            if (ent < kMaxEnt) {
                std::vector<uint8_t> htail((size_t) (kMaxEnt - ent) * kFF * 4),
                    qtail((size_t) (kMaxEnt - ent) * hq_row),
                    ptail((size_t) (kMaxEnt - ent) * kH * 4);
                ck(cudaMemcpy(htail.data(), dh_new + h_floats, htail.size(), cudaMemcpyDeviceToHost), "htail");
                ck(cudaMemcpy(qtail.data(), dhq_new + hq_bytes, qtail.size(), cudaMemcpyDeviceToHost), "qtail");
                ck(cudaMemcpy(ptail.data(), dpart_new + p_floats, ptail.size(), cudaMemcpyDeviceToHost), "ptail");
                for (uint8_t v : htail) tail_ok = tail_ok && v == 0xFE;
                for (uint8_t v : qtail) tail_ok = tail_ok && v == 0xFE;
                for (uint8_t v : ptail) tail_ok = tail_ok && v == 0xFE;
            }

            // current path: per-group quantize_q8_1_rows_indexed + iq_mmvq, clamped_relu2, quantize_q8_1_rows, iq_mmvq
            for (int e0 = 0; e0 < ent;) {
                int e1 = e0 + 1;
                while (e1 < ent && pat[e1] == pat[e0]) ++e1;
                const int n = e1 - e0;
                k::quantize_q8_1_rows_indexed(dx, drows + e0, n, kH, dxq_grp, s);
                k::iq_mmvq(w1, (const void*) (uintptr_t) ptrs[(size_t) e0], dxq_grp, dh_ref + (size_t) e0 * kFF, kH,
                           kFF, n, s);
                e0 = e1;
            }
            ck(cudaStreamSynchronize(s), "sync ref w1");
            std::vector<float> h_new_host(h_floats), h_ref_host(h_floats);
            ck(cudaMemcpy(h_new_host.data(), dh_new, h_floats * 4, cudaMemcpyDeviceToHost), "h_new");
            ck(cudaMemcpy(h_ref_host.data(), dh_ref, h_floats * 4, cudaMemcpyDeviceToHost), "h_ref");
            long long w1_diff = 0;
            bool finite = true;
            for (size_t i = 0; i < h_floats; ++i) {
                w1_diff += std::memcmp(&h_new_host[i], &h_ref_host[i], 4) != 0;
                finite = finite && std::isfinite(h_new_host[i]);
            }
            k::iq_native_clamped_relu2(dh_ref, (int) h_floats, dh_ref, s);
            k::quantize_q8_1_rows(dh_ref, ent, kFF, dhq_ref, s);
            for (int e0 = 0; e0 < ent;) {
                int e1 = e0 + 1;
                while (e1 < ent && pat[e1] == pat[e0]) ++e1;
                const int n = e1 - e0;
                const void* w2p = (const void*) (uintptr_t) (ptrs[(size_t) e0] + w1_bytes);
                k::iq_mmvq(w2, w2p, dhq_ref + (size_t) e0 * hq_row, dpart_ref + (size_t) e0 * kH, kFF, kH, n, s);
                k::iq_mmvq(w2, w2p, dhq_new + (size_t) e0 * hq_row, dpart_stage + (size_t) e0 * kH, kFF, kH, n, s);
                e0 = e1;
            }
            ck(cudaStreamSynchronize(s), "sync ref w2");

            std::vector<uint8_t> hq_new_host(hq_bytes), hq_ref_host(hq_bytes);
            ck(cudaMemcpy(hq_new_host.data(), dhq_new, hq_bytes, cudaMemcpyDeviceToHost), "hq_new");
            ck(cudaMemcpy(hq_ref_host.data(), dhq_ref, hq_bytes, cudaMemcpyDeviceToHost), "hq_ref");
            long long hq_diff = 0;
            for (size_t i = 0; i < hq_bytes; ++i) hq_diff += hq_new_host[i] != hq_ref_host[i];
            std::vector<float> p_new(p_floats), p_ref(p_floats), p_stage(p_floats);
            ck(cudaMemcpy(p_new.data(), dpart_new, p_floats * 4, cudaMemcpyDeviceToHost), "p_new");
            ck(cudaMemcpy(p_ref.data(), dpart_ref, p_floats * 4, cudaMemcpyDeviceToHost), "p_ref");
            ck(cudaMemcpy(p_stage.data(), dpart_stage, p_floats * 4, cudaMemcpyDeviceToHost), "p_stage");
            long long w2_stage_diff = 0, full_diff = 0;
            double sum_abs_diff = 0.0, sum_abs_ref = 0.0, max_rel = 0.0;
            for (size_t i = 0; i < p_floats; ++i) {
                w2_stage_diff += std::memcmp(&p_new[i], &p_stage[i], 4) != 0;
                full_diff += std::memcmp(&p_new[i], &p_ref[i], 4) != 0;
                finite = finite && std::isfinite(p_new[i]) && std::isfinite(p_ref[i]);
                const double d = std::fabs((double) p_new[i] - (double) p_ref[i]);
                sum_abs_diff += d;
                sum_abs_ref += std::fabs((double) p_ref[i]);
                max_rel = std::max(max_rel, d / (std::fabs((double) p_ref[i]) + 1e-6));
            }
            const double mean_rel = sum_abs_diff / (sum_abs_ref + 1e-30);
            total_w1_diff += w1_diff;
            total_w2_stage_diff += w2_stage_diff;
            total_hq_diff += hq_diff;
            total_full_diff += full_diff;
            total_floats += (long long) p_floats;
            worst_max_rel = std::max(worst_max_rel, max_rel);
            worst_mean_rel = std::max(worst_mean_rel, mean_rel);
            const bool cfg_ok = w1_diff == 0 && w2_stage_diff == 0 && hq_diff == 0 && full_diff == 0 && tail_ok &&
                                finite;
            if (!cfg_ok) {
                std::printf("  %-8s/%-8s nt %d ent %d: w1_diff %lld w2_stage_diff %lld hq_diff %lld full_diff %lld "
                            "tail %s finite %s mean rel %.2e max rel %.2e  FAIL\n",
                            name_of(w1), name_of(w2), nt, ent, w1_diff, w2_stage_diff, hq_diff, full_diff,
                            tail_ok ? "ok" : "BAD", finite ? "ok" : "BAD", mean_rel, max_rel);
                ++bad;
            }
        }
    }
    std::printf("%-8s/%-8s single-W1 grouped (n_tokens 1..4, entries 1..8): W1 %s, W2(same hq) %s, full path %s "
                "(%lld/%lld floats differ, max rel %.2e, mean rel %.2e, hq bytes differ %lld)\n",
                name_of(w1), name_of(w2), total_w1_diff == 0 ? "bitwise" : "DIFF",
                total_w2_stage_diff == 0 ? "bitwise" : "DIFF",
                total_full_diff == 0 && total_hq_diff == 0 ? "bitwise" : "not bitwise", total_full_diff, total_floats,
                worst_max_rel, worst_mean_rel, total_hq_diff);
    g_fail += bad;
    for (auto* p : dblob) cudaFree(p);
    cudaFree(dptr); cudaFree(drows); cudaFree(dids); cudaFree(dx); cudaFree(dxq); cudaFree(dxq_grp);
    cudaFree(dh_new); cudaFree(dhq_new); cudaFree(dpart_new);
    cudaFree(dh_ref); cudaFree(dhq_ref); cudaFree(dpart_ref); cudaFree(dpart_stage);
}

void check_single_grouped_noop(cudaStream_t s) {
    const int kH = 768, kFF = 4096;
    float* dpart = dalloc<float>(16);
    ck(cudaMemset(dpart, 0xAB, 16 * 4), "memset");
    k::iq_native_single_w1_grouped(16, k::iq_row_bytes(16, kH), nullptr, nullptr, 0, 1, nullptr, nullptr, s);
    k::iq_native_act_quant_grouped(nullptr, 0, nullptr, s);
    k::iq_native_single_w2_grouped(16, k::iq_row_bytes(16, kFF), 0, nullptr, 0, nullptr, dpart, s);
    ck(cudaStreamSynchronize(s), "sync");
    std::vector<uint8_t> got(16 * 4);
    ck(cudaMemcpy(got.data(), dpart, got.size(), cudaMemcpyDeviceToHost), "got");
    bool ok = true;
    for (uint8_t v : got) ok = ok && v == 0xAB;
    std::printf("single-W1 grouped entries==0: %s\n", ok ? "no-op" : "FAIL (wrote output)");
    if (!ok) ++g_fail;
    cudaFree(dpart);
}

// ------------------------------------------------------------------------------------------------ --bench
float time_ms(cudaStream_t s, int it, const auto& fn) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    fn();
    cudaEventRecord(e0, s);
    for (int i = 0; i < it; ++i) fn();
    cudaEventRecord(e1, s);
    ck(cudaEventSynchronize(e1), "bench");
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return ms / it;
}

void bench(cudaStream_t s, std::mt19937& rng) {
    std::printf("\n--bench: microseconds per call, old (per-column decode) / new (decode once), idle GPU assumed\n");
    const int n_in = 2560, n_out = 8192, it = 200;
    for (int t : {16, 17, 18, 21, 22, 29, 12, 13, 7, 8}) {
        const auto w = random_rows(t, n_out, n_in, rng);
        uint8_t* dw = dalloc<uint8_t>(w.size());
        ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "w");
        const auto x = random_x((size_t) 8 * n_in, rng);
        float* dx = dalloc<float>(x.size());
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        uint8_t* dxq = dalloc<uint8_t>((size_t) 8 * (n_in / 32) * 36);
        k::quantize_q8_1_rows(dx, 8, n_in, dxq, s);
        float* dy = dalloc<float>((size_t) 8 * n_out);
        std::printf("%-8s iq_mmvq %d x %d:", name_of(t), n_out, n_in);
        for (int nc = 1; nc <= 8; ++nc) {
            float us[2];
            for (int old = 1; old >= 0; --old) {
                k::iq_set_old_kernels(old != 0);
                us[old] = 1e3f * time_ms(s, it, [&] { k::iq_mmvq(t, dw, dxq, dy, n_in, n_out, nc, s); });
            }
            std::printf("  %d: %.1f/%.1f", nc, us[1], us[0]);
        }
        std::printf("\n");
        k::iq_set_old_kernels(false);
        cudaFree(dw); cudaFree(dx); cudaFree(dxq); cudaFree(dy);
    }
    if (k::iq_mmvq_mma_available()) {   // the dense gate's shape: decode-once dp4a / tensor-core
        const bool env = k::iq_mmvq_mma();
        const int gi = 2560, go = 6144;
        const auto w = random_rows(21, go, gi, rng);
        uint8_t* dw = dalloc<uint8_t>(w.size());
        ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "w");
        const auto x = random_x((size_t) 8 * gi, rng);
        float* dx = dalloc<float>(x.size());
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        uint8_t* dxq = dalloc<uint8_t>((size_t) 8 * (gi / 32) * 36);
        k::quantize_q8_1_rows(dx, 8, gi, dxq, s);
        float* dy = dalloc<float>((size_t) 8 * go);
        std::printf("IQ3_S    iq_mmvq %d x %d, dp4a / tensor-core:", go, gi);
        for (int nc = 2; nc <= 8; ++nc) {
            float us[2];
            for (int mma = 0; mma < 2; ++mma) {
                k::iq_set_mmvq_mma(mma == 1);
                us[mma] = 1e3f * time_ms(s, it, [&] { k::iq_mmvq(21, dw, dxq, dy, gi, go, nc, s); });
            }
            std::printf("  %d: %.1f/%.1f", nc, us[0], us[1]);
        }
        std::printf("\n");
        k::iq_set_mmvq_mma(env);
        cudaFree(dw); cudaFree(dx); cudaFree(dxq); cudaFree(dy);
    }
    // the verify window's shape: 2560 x 640 experts, 16 groups of m entries each
    // (GB/s: the 16 experts' bytes once per call, at the new kernel's time)
    for (auto [gu, dt] : {std::pair<int, int>{16, 42}, {17, 42}, {18, 42}, {21, 42}, {22, 42}, {29, 42}, {40, 40},
                          {12, 7}, {12, 8}, {13, 8}, {8, 8}, {21, 8}, {23, 8}}) {   // NVFP4, Q4_K_XL, Q8_0, i-quant pairs
        std::printf("%-8s/%-5s grouped, 16 groups of m entries:", name_of(gu), name_of(dt));
        std::string gbs;
        for (int m : {1, 2, 3, 4, 8}) {
            Grouped G(gu, dt, 2560, 640, std::vector<int>(16, m), 8, rng);
            float us[2];
            for (int old = 1; old >= 0; --old)
                us[old] = 1e3f * time_ms(s, 50, [&] { G.run(old != 0, s); });
            std::printf("  m=%d: %.1f/%.1f", m, us[1], us[0]);
            char b[32];
            std::snprintf(b, sizeof b, " %.0f", 16.0 * (double) G.L.bytes / (us[0] * 1e3));
            gbs += b;
        }
        std::printf("   GB/s (new):%s\n", gbs.c_str());
    }
}

// both q8_1 activation quantizers (quantize_q8_1_rows and native_quantize_q8_1) against a host transcription
// of the formula: every finite block bit for bit; a block whose sum (or scale) overflows fp16 is stored
// finite (the largest half, its sign), with its values in the int8 range.
void check_q8_1_finite(cudaStream_t s, std::mt19937& rng) {
    const int n = 2560, rows = 3, nb = n / 32;
    std::vector<float> x = random_x((size_t) rows * n, rng);
    for (int i = 0; i < 32; ++i) x[(size_t) 5 * 32 + i] = 3000.0f;                  // sum 96,000: overflowed
    for (int i = 0; i < 32; ++i) x[(size_t) 9 * 32 + i] = i == 3 ? -70000.0f : 0.5f;   // sum -69,984.5
    for (int i = 0; i < 32; ++i) x[(size_t) 13 * 32 + i] = 2000.0f + i;            // sum 64,496: finite, kept
    x[(size_t) n + 40] = 2.0e7f;                                                    // amax / 127 overflowed too
    float* dx = dalloc<float>(x.size());
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    uint8_t* dq = dalloc<uint8_t>((size_t) rows * nb * 36);
    for (int path = 0; path < 2; ++path) {
        if (path == 0) k::quantize_q8_1_rows(dx, rows, n, dq, s);
        else k::native_quantize_q8_1(dx, dq, n, rows, s);
        ck(cudaStreamSynchronize(s), "quantize");
        std::vector<uint8_t> got((size_t) rows * nb * 36);
        ck(cudaMemcpy(got.data(), dq, got.size(), cudaMemcpyDeviceToHost), "q");
        int same = 0, clamped = 0, bad = 0;
        for (int b = 0; b < rows * nb; ++b) {
            const float* v = x.data() + (size_t) b * 32;
            float lane[32], amax = 0.0f;
            for (int i = 0; i < 32; ++i) { lane[i] = v[i]; amax = std::max(amax, std::fabs(v[i])); }
            for (int o = 16; o > 0; o >>= 1) {   // the warp's butterfly: every lane ends with the same sum
                float nx[32];
                for (int i = 0; i < 32; ++i) nx[i] = lane[i] + lane[i ^ o];
                std::memcpy(lane, nx, sizeof lane);
            }
            const float d = amax / 127.0f, sum = lane[0];
            const uint8_t* g = got.data() + (size_t) b * 36;
            uint16_t gd, gs;
            std::memcpy(&gd, g, 2);
            std::memcpy(&gs, g + 2, 2);
            const uint16_t od = k::f16_from_f32(d), os = k::f16_from_f32(sum);
            const bool finite_before = (od & 0x7c00) != 0x7c00 && (os & 0x7c00) != 0x7c00;
            if (finite_before) {
                uint8_t want[36];
                std::memcpy(want, &od, 2);
                std::memcpy(want + 2, &os, 2);
                for (int i = 0; i < 32; ++i)   // CUDA's roundf: half away from zero, as std::round
                    want[4 + i] = (uint8_t) (int8_t) (amax == 0.0f ? 0.0f : std::round(v[i] / d));
                // native_mmvq.cu is built with --use_fast_math (its divisions are approximate): there the sum must be
                // the same bits, the scale within one fp16 step and each value within one step
                bool near = path == 1 && gs == os && std::abs((int) gd - (int) od) <= 1;
                for (int i = 0; near && i < 32; ++i) near = std::abs((int) (int8_t) g[4 + i] - (int) (int8_t) want[4 + i]) <= 1;
                if (std::memcmp(want, g, 36) == 0 || near) ++same;
                else { ++bad; std::printf("  q8_1 path %d block %d: changed although it was finite\n", path, b); }
            } else {
                const float fd = k::f32_from_f16(gd), fs = k::f32_from_f16(gs);
                bool ok = std::isfinite(fd) && std::isfinite(fs) && fd > 0.0f &&
                          ((os & 0x7c00) != 0x7c00 ? gs == os : std::fabs(fs) == 65504.0f && (fs < 0) == (sum < 0));
                for (int i = 0; i < 32; ++i) ok = ok && (int8_t) g[4 + i] >= -127;
                if (ok) ++clamped;
                else { ++bad; std::printf("  q8_1 path %d block %d: d %g sum %g not finite and clamped\n", path, b, fd, fs); }
            }
        }
        std::printf("q8_1 finite (%s): %d finite blocks as before, %d overflowed blocks clamped finite%s\n",
                    path == 0 ? "quantize_q8_1_rows" : "native_quantize_q8_1", same, clamped, bad ? "  FAIL" : "");
        g_fail += bad + (clamped != 3);
    }
    cudaFree(dx);
    cudaFree(dq);
}

// ------------------------------------------------------------------------------ batch & native dev-plan checks
void check_mmvq_batch(cudaStream_t s, std::mt19937& rng) {
    const int all[] = {16, 17, 18, 19, 20, 21, 22, 23, 29, 42, 10, 11, 12, 13, 7, 6, 8, 40};
    const int n_in = 768;
    const int max_T = 8;
    int bad = 0, bad_small = 0;
    for (int g = 0; g < 18; g += 4) {
        const int nm = std::min(4, 18 - g);
        int types[4], outs[4];
        std::vector<uint8_t> w[4];
        uint8_t* dw[4] = {};
        for (int i = 0; i < nm; ++i) {
            types[i] = all[g + i];
            outs[i] = 5 + 7 * i + g;   // partial row blocks inside a matrix
            w[i] = random_rows(types[i], outs[i], n_in, rng);
            dw[i] = dalloc<uint8_t>(w[i].size());
            ck(cudaMemcpy(dw[i], w[i].data(), w[i].size(), cudaMemcpyHostToDevice), "batch w");
        }
        const auto x = random_x((size_t) max_T * n_in, rng);
        float* dx = dalloc<float>(x.size());
        uint8_t* dxq = dalloc<uint8_t>((size_t) max_T * (n_in / 32) * 36);
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "batch x");
        k::quantize_q8_1_rows(dx, max_T, n_in, dxq, s);
        float *d_old[4] = {}, *d_one[4] = {}, *d_bat[4] = {};
        const size_t ycap = (size_t) max_T * (outs[0] + 8 * 4 + 100);
        for (int i = 0; i < nm; ++i) {
            d_old[i] = dalloc<float>(ycap);
            d_one[i] = dalloc<float>(ycap);
            d_bat[i] = dalloc<float>(ycap);
        }
        std::vector<float> yold, yone, ybat;
        for (int T = 1; T <= max_T; ++T) {
            for (int i = 0; i < nm; ++i) {
                ck(cudaMemset(d_old[i], 0xFE, ycap * 4), "batch poison");
                ck(cudaMemset(d_one[i], 0xFE, ycap * 4), "batch poison");
                ck(cudaMemset(d_bat[i], 0xFE, ycap * 4), "batch poison");
            }
            k::iq_set_old_kernels(true);
            for (int i = 0; i < nm; ++i) k::iq_mmvq(types[i], dw[i], dxq, d_old[i], n_in, outs[i], T, s);
            k::iq_set_old_kernels(false);
            for (int i = 0; i < nm; ++i) k::iq_mmvq(types[i], dw[i], dxq, d_one[i], n_in, outs[i], T, s);
            k::MmvqBatchDesc desc[4];
            for (int i = 0; i < nm; ++i) desc[i] = {dw[i], d_bat[i], types[i], outs[i]};
            if (!k::iq_mmvq_batch(dxq, n_in, T, desc, nm, s)) {
                std::printf("  iq_mmvq_batch refused group %d T=%d\n", g, T);
                ++bad_small;
                continue;
            }
            ck(cudaStreamSynchronize(s), "batch sync");
            for (int i = 0; i < nm; ++i) {
                const size_t n = (size_t) T * outs[i];
                yold.resize(n); yone.resize(n); ybat.resize(n);
                ck(cudaMemcpy(yold.data(), d_old[i], n * 4, cudaMemcpyDeviceToHost), "batch old");
                ck(cudaMemcpy(yone.data(), d_one[i], n * 4, cudaMemcpyDeviceToHost), "batch one");
                ck(cudaMemcpy(ybat.data(), d_bat[i], n * 4, cudaMemcpyDeviceToHost), "batch bat");
                const bool eq = std::memcmp(yold.data(), yone.data(), n * 4) == 0 &&
                                std::memcmp(yold.data(), ybat.data(), n * 4) == 0;
                if (!eq) {
                    std::printf("  batch type %d T=%d n_out=%d: outputs differ\n", types[i], T, outs[i]);
                    ++bad_small;
                }
                std::vector<uint32_t> guard(ycap - n, 0);
                ck(cudaMemcpy(guard.data(), d_bat[i] + n, guard.size() * 4, cudaMemcpyDeviceToHost), "batch guard");
                for (uint32_t v : guard) if (v != 0xFEFEFEFEu) { ++bad_small; break; }
            }
        }
        for (int i = 0; i < nm; ++i) { cudaFree(dw[i]); cudaFree(d_old[i]); cudaFree(d_one[i]); cudaFree(d_bat[i]); }
        cudaFree(dx); cudaFree(dxq);
    }
    std::printf("iq_mmvq_batch 18 mixed types x ncols 1..8: %s\n",
                bad_small ? "FAIL" : "bitwise equal to iq_mmvq (old and new)");
    g_fail += bad_small;
    // Real GDP shapes and the pack's mixed IQ formats at n_in 3072.
    {
        const int types[4] = {22, 21, 18, 23};
        const int outs[4] = {3072, 9216, 4608, 1536};
        const int n_in_gdp = 3072;
        uint8_t* dw[4] = {};
        for (int i = 0; i < 4; ++i) {
            const auto w = random_rows(types[i], outs[i], n_in_gdp, rng);
            dw[i] = dalloc<uint8_t>(w.size());
            ck(cudaMemcpy(dw[i], w.data(), w.size(), cudaMemcpyHostToDevice), "gdp w");
        }
        const int max_T = 8;
        const auto x = random_x((size_t) max_T * n_in_gdp, rng);
        float* dx = dalloc<float>(x.size());
        uint8_t* dxq = dalloc<uint8_t>((size_t) max_T * (n_in_gdp / 32) * 36);
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "gdp x");
        k::quantize_q8_1_rows(dx, max_T, n_in_gdp, dxq, s);
        float *done[4] = {}, *dbat[4] = {};
        for (int i = 0; i < 4; ++i) {
            ck(cudaMalloc((void**) &done[i], (size_t) max_T * outs[i] * 4), "gdp y");
            ck(cudaMalloc((void**) &dbat[i], (size_t) max_T * outs[i] * 4), "gdp y");
        }
        for (int T : {1, 3, 8}) {
            k::MmvqBatchDesc desc[4];
            for (int i = 0; i < 4; ++i) {
                k::iq_mmvq(types[i], dw[i], dxq, done[i], n_in_gdp, outs[i], T, s);
                desc[i] = {dw[i], dbat[i], types[i], outs[i]};
            }
            const bool ok = k::iq_mmvq_batch(dxq, n_in_gdp, T, desc, 4, s);
            ck(cudaStreamSynchronize(s), "gdp batch sync");
            bool eq = ok;
            if (ok) {
                for (int i = 0; i < 4 && eq; ++i) {
                    const size_t n = (size_t) T * outs[i];
                    std::vector<float> a(n), b(n);
                    ck(cudaMemcpy(a.data(), done[i], n * 4, cudaMemcpyDeviceToHost), "gdp a");
                    ck(cudaMemcpy(b.data(), dbat[i], n * 4, cudaMemcpyDeviceToHost), "gdp b");
                    eq = std::memcmp(a.data(), b.data(), n * 4) == 0;
                }
            }
            if (!eq) { std::printf("  iq_mmvq_batch GDP shapes T=%d: FAIL\n", T); ++bad; }
        }
        std::printf("iq_mmvq_batch GDP shapes (IQ2_S/IQ3_S/IQ3_XXS/IQ4_XS, n_in 3072) T=1,3,8: %s\n",
                    bad ? "FAIL" : "bitwise equal to iq_mmvq");
        for (int i = 0; i < 4; ++i) { cudaFree(dw[i]); cudaFree(done[i]); cudaFree(dbat[i]); }
        cudaFree(dx); cudaFree(dxq);
        g_fail += bad;
    }
}

// Device-planned single-W1/act-quant/single-W2 against the per-group iq_mmvq sequence, for resident/CPU mixes,
// duplicate experts, several token counts, plus the non-dev grouped path on the same plan positions.
void check_dev_grouped(int w1, int w2, cudaStream_t s, std::mt19937& rng) {
    constexpr int kH = 768, kFF = 4096, kTopK = 10, kMaxT = 8, kMaxEnt = kMaxT * kTopK;
    const size_t rb1 = k::iq_row_bytes(w1, kH), rb2 = k::iq_row_bytes(w2, kFF);
    const size_t w1_bytes = rb1 * (size_t) kFF;
    const size_t xq_tok = (size_t) (kH / 32) * 36, hq_row = (size_t) (kFF / 32) * 36;
    const int n_experts = 16;   // mapped to two blobs; top-k distinct per token
    uint8_t* dblob[2] = {};
    uint64_t blob_addr[2] = {};
    for (int b = 0; b < 2; ++b) {
        auto blob = random_rows(w1, kFF, kH, rng);
        const auto down = random_rows(w2, kH, kFF, rng);
        blob.insert(blob.end(), down.begin(), down.end());
        const size_t off = (size_t) b * 2;
        dblob[b] = dalloc<uint8_t>(off + blob.size());
        ck(cudaMemcpy(dblob[b] + off, blob.data(), blob.size(), cudaMemcpyHostToDevice), "dev blob");
        blob_addr[b] = (uint64_t) (uintptr_t) (dblob[b] + off);
    }
    uint64_t* dref_blob = dalloc<uint64_t>(kMaxEnt);
    uint64_t* dtask_blob = dalloc<uint64_t>(kMaxEnt);
    int32_t* dref_rows = dalloc<int32_t>(kMaxEnt);
    int32_t* dstart = dalloc<int32_t>(kMaxEnt);
    int32_t* drows = dalloc<int32_t>(kMaxEnt);
    int32_t* dtok = dalloc<int32_t>(kMaxEnt);
    int32_t* dcount_tasks = dalloc<int32_t>(1);
    int32_t* dcount_ent = dalloc<int32_t>(1);
    int32_t* dids = dalloc<int32_t>(kMaxT);
    float* dx = dalloc<float>((size_t) kMaxT * kH);
    uint8_t* dxq = dalloc<uint8_t>((size_t) kMaxT * xq_tok);
    uint8_t* dxq_grp = dalloc<uint8_t>((size_t) kMaxEnt * xq_tok);
    float* dh_dev = dalloc<float>((size_t) kMaxEnt * kFF);
    uint8_t* dhq_dev = dalloc<uint8_t>((size_t) kMaxEnt * hq_row);
    float* dp_dev = dalloc<float>((size_t) kMaxEnt * kH);
    float* dh_ref = dalloc<float>((size_t) kMaxEnt * kFF);
    float* dh_ref_raw = dalloc<float>((size_t) kMaxEnt * kFF);
    uint8_t* dhq_ref = dalloc<uint8_t>((size_t) kMaxEnt * hq_row);
    float* dp_ref = dalloc<float>((size_t) kMaxEnt * kH);
    float* dh_nd = dalloc<float>((size_t) kMaxEnt * kFF);
    uint8_t* dhq_nd = dalloc<uint8_t>((size_t) kMaxEnt * hq_row);
    float* dp_nd = dalloc<float>((size_t) kMaxEnt * kH);
    const int32_t ids[kMaxT] = {0, 1, 2, 3, 4, 5, 6, 7};
    ck(cudaMemcpy(dids, ids, sizeof ids, cudaMemcpyHostToDevice), "dev ids");
    int bad = 0;
    long long floats_checked = 0, hq_checked = 0;
    for (int T : {1, 3, 8}) {
        const auto xh = random_x((size_t) T * kH, rng);
        ck(cudaMemcpy(dx, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice), "dev x");
        for (int mix = 0; mix < 2; ++mix) {   // all resident, then ~20% of expert ids on the CPU path
            struct Entry { int expert, row; };
            std::vector<Entry> res;
            std::vector<int> task_e, task_start, task_count;
            for (int r = 0; r < T; ++r)
                for (int j = 0; j < kTopK; ++j) {
                    const int e = (j + 3 * r) % n_experts;
                    if (mix && (e % 5) == 4) continue;   // CPU entry: not in the VRAM plan
                    res.push_back({e, r});
                }
            std::vector<int> pos_row, pos_expert, pos_blob;
            for (int e = 0; e < n_experts; ++e) {
                std::vector<int> rows;
                for (const auto& en : res) if (en.expert == e) rows.push_back(en.row);
                for (size_t o = 0; o < rows.size(); o += 16) {
                    const int n = (int) std::min<size_t>(16, rows.size() - o);
                    task_e.push_back(e);
                    task_start.push_back((int) pos_row.size());
                    task_count.push_back(n);
                    for (int k = 0; k < n; ++k) {
                        pos_row.push_back(rows[o + k]);
                        pos_expert.push_back(e);
                        pos_blob.push_back(e % 2);
                    }
                }
            }
            const int n_vram = (int) pos_row.size();
            const int n_tasks = (int) task_e.size();
            std::vector<uint64_t> task_blob((size_t) kMaxEnt, 0xDEADBEEFull);
            std::vector<int32_t> start_h((size_t) kMaxEnt, -77), rows_h((size_t) kMaxEnt, -1),
                tok_h((size_t) kMaxEnt, -1);
            std::vector<uint64_t> ref_blob((size_t) n_vram);
            std::vector<int32_t> ref_rows((size_t) n_vram);
            for (int t = 0; t < n_tasks; ++t) {
                task_blob[(size_t) t] = blob_addr[(size_t) (task_e[(size_t) t] % 2)];
                start_h[(size_t) t] = task_start[(size_t) t];
                rows_h[(size_t) t] = task_count[(size_t) t];
                for (int k = 0; k < task_count[(size_t) t]; ++k) {
                    const int p = task_start[(size_t) t] + k;
                    tok_h[(size_t) p] = pos_row[(size_t) p];
                    ref_blob[(size_t) p] = task_blob[(size_t) t];
                    ref_rows[(size_t) p] = pos_row[(size_t) p];
                }
            }
            ck(cudaMemcpy(dtask_blob, task_blob.data(), (size_t) kMaxEnt * 8, cudaMemcpyHostToDevice), "task blob");
            ck(cudaMemcpy(dstart, start_h.data(), (size_t) kMaxEnt * 4, cudaMemcpyHostToDevice), "task start");
            ck(cudaMemcpy(drows, rows_h.data(), (size_t) kMaxEnt * 4, cudaMemcpyHostToDevice), "task rows");
            ck(cudaMemcpy(dtok, tok_h.data(), (size_t) kMaxEnt * 4, cudaMemcpyHostToDevice), "task tok");
            ck(cudaMemcpy(dcount_tasks, &n_tasks, 4, cudaMemcpyHostToDevice), "count tasks");
            ck(cudaMemcpy(dcount_ent, &n_vram, 4, cudaMemcpyHostToDevice), "count ent");
            if (n_vram > 0) {
                ck(cudaMemcpy(dref_blob, ref_blob.data(), (size_t) n_vram * 8, cudaMemcpyHostToDevice), "ref blob");
                ck(cudaMemcpy(dref_rows, ref_rows.data(), (size_t) n_vram * 4, cudaMemcpyHostToDevice), "ref rows");
            }
            const size_t h_floats = (size_t) n_vram * kFF, p_floats = (size_t) n_vram * kH,
                         hq_bytes = (size_t) n_vram * hq_row;
            ck(cudaMemset(dh_dev, 0xFE, (size_t) kMaxEnt * kFF * 4), "poison h");
            ck(cudaMemset(dhq_dev, 0xFE, (size_t) kMaxEnt * hq_row), "poison hq");
            ck(cudaMemset(dp_dev, 0xFE, (size_t) kMaxEnt * kH * 4), "poison p");
            ck(cudaMemset(dh_nd, 0xFE, (size_t) kMaxEnt * kFF * 4), "poison hnd");
            ck(cudaMemset(dhq_nd, 0xFE, (size_t) kMaxEnt * hq_row), "poison hqnd");
            ck(cudaMemset(dp_nd, 0xFE, (size_t) kMaxEnt * kH * 4), "poison pnd");
            k::quantize_q8_1_rows_indexed(dx, dids, T, kH, dxq, s);
            const bool ok1 = k::iq_native_single_w1_grouped_dev(
                w1, rb1, dtask_blob, dstart, drows, dtok, dcount_tasks, kMaxEnt, dxq, dh_dev, kMaxEnt, s);
            const bool ok2 = k::iq_native_act_quant_grouped_dev(dh_dev, dcount_ent, kMaxEnt, dhq_dev, s);
            const bool ok3 = k::iq_native_single_w2_grouped_dev(
                w2, rb2, w1_bytes, dtask_blob, dstart, drows, dcount_tasks, kMaxEnt, dhq_dev, dp_dev, kMaxEnt, s);
            const bool ok4 = n_vram > 0 && [&] {
                k::iq_native_single_w1_grouped(w1, rb1, dref_blob, dref_rows, n_vram, T, dxq, dh_nd, s);
                k::iq_native_act_quant_grouped(dh_nd, n_vram, dhq_nd, s);
                k::iq_native_single_w2_grouped(w2, rb2, w1_bytes, dref_blob, n_vram, dhq_nd, dp_nd, s);
                return true;
            }();
            bool cfg_ok = ok1 && ok2 && ok3 && ok4;
            const bool flags_ok = cfg_ok;
            long long diff_h_dev = -1, diff_h_nd = -1, diff_q = -1, diff_p_dev = -1, diff_p_nd = -1;
            bool tail_ok = true;
            // Reference: per-expert groups through the old per-column iq_mmvq sequence.
            ck(cudaMemset(dh_ref, 0, (size_t) kMaxEnt * kFF * 4), "zero h");
            ck(cudaMemset(dhq_ref, 0, (size_t) kMaxEnt * hq_row), "zero hq");
            ck(cudaMemset(dp_ref, 0, (size_t) kMaxEnt * kH * 4), "zero p");
            if (n_vram > 0) {
                k::iq_set_old_kernels(true);
                for (int e = 0; e < n_experts; ++e) {
                    // contiguous positions of one expert may be split into several tasks of <=16; here count <=T<=8
                    int st = -1, cnt = 0;
                    for (int t = 0; t < n_tasks; ++t)
                        if (task_e[(size_t) t] == e) {
                            if (st < 0) st = task_start[(size_t) t];
                            cnt += task_count[(size_t) t];
                        }
                    if (st < 0 || cnt <= 0) continue;
                    // build a device row map for this expert's positions
                    std::vector<int32_t> rr((size_t) cnt);
                    for (int k = 0; k < cnt; ++k) rr[(size_t) k] = pos_row[(size_t) (st + k)];
                    int32_t* drr = dalloc<int32_t>((size_t) cnt);
                    ck(cudaMemcpy(drr, rr.data(), (size_t) cnt * 4, cudaMemcpyHostToDevice), "rr");
                    k::quantize_q8_1_rows_indexed(dx, drr, cnt, kH, dxq_grp, s);
                    const void* w1p = (const void*) (uintptr_t) blob_addr[(size_t) (e % 2)];
                    k::iq_mmvq(w1, w1p, dxq_grp, dh_ref + (size_t) st * kFF, kH, kFF, cnt, s);
                    cudaFree(drr);
                }
                k::iq_set_old_kernels(false);
                ck(cudaStreamSynchronize(s), "ref w1");
                ck(cudaMemcpy(dh_ref_raw, dh_ref, h_floats * 4, cudaMemcpyDeviceToDevice), "ref raw");
                k::iq_native_clamped_relu2(dh_ref, (int) h_floats, dh_ref, s);
                k::quantize_q8_1_rows(dh_ref, n_vram, kFF, dhq_ref, s);
                k::iq_set_old_kernels(true);
                for (int e = 0; e < n_experts; ++e) {
                    int st = -1, cnt = 0;
                    for (int t = 0; t < n_tasks; ++t)
                        if (task_e[(size_t) t] == e) {
                            if (st < 0) st = task_start[(size_t) t];
                            cnt += task_count[(size_t) t];
                        }
                    if (st < 0 || cnt <= 0) continue;
                    const void* w2p = (const void*) (uintptr_t) (blob_addr[(size_t) (e % 2)] + w1_bytes);
                    k::iq_mmvq(w2, w2p, dhq_ref + (size_t) st * hq_row, dp_ref + (size_t) st * kH, kFF, kH, cnt, s);
                }
                k::iq_set_old_kernels(false);
            }
            ck(cudaStreamSynchronize(s), "dev ref sync");
            if (cfg_ok && n_vram > 0) {
                std::vector<float> hd(h_floats), hr(h_floats), hnd(h_floats);
                std::vector<uint8_t> qd(hq_bytes), qr(hq_bytes), qnd(hq_bytes);
                std::vector<float> pd(p_floats), pr(p_floats), pnd(p_floats);
                ck(cudaMemcpy(hd.data(), dh_dev, h_floats * 4, cudaMemcpyDeviceToHost), "hd");
                ck(cudaMemcpy(hr.data(), dh_ref_raw, h_floats * 4, cudaMemcpyDeviceToHost), "hr");
                ck(cudaMemcpy(hnd.data(), dh_nd, h_floats * 4, cudaMemcpyDeviceToHost), "hnd");
                ck(cudaMemcpy(qd.data(), dhq_dev, hq_bytes, cudaMemcpyDeviceToHost), "qd");
                ck(cudaMemcpy(qr.data(), dhq_ref, hq_bytes, cudaMemcpyDeviceToHost), "qr");
                ck(cudaMemcpy(qnd.data(), dhq_nd, hq_bytes, cudaMemcpyDeviceToHost), "qnd");
                ck(cudaMemcpy(pd.data(), dp_dev, p_floats * 4, cudaMemcpyDeviceToHost), "pd");
                ck(cudaMemcpy(pr.data(), dp_ref, p_floats * 4, cudaMemcpyDeviceToHost), "pr");
                ck(cudaMemcpy(pnd.data(), dp_nd, p_floats * 4, cudaMemcpyDeviceToHost), "pnd");
                for (size_t i = 0; i < h_floats; ++i) {
                    if (diff_h_dev < 0 && std::memcmp(&hd[i], &hr[i], 4)) diff_h_dev = (long long) i;
                    if (diff_h_nd < 0 && std::memcmp(&hnd[i], &hr[i], 4)) diff_h_nd = (long long) i;
                }
                for (size_t i = 0; i < hq_bytes; ++i)
                    if (diff_q < 0 && (qd[i] != qr[i] || qnd[i] != qr[i])) diff_q = (long long) i;
                for (size_t i = 0; i < p_floats; ++i) {
                    if (diff_p_dev < 0 && std::memcmp(&pd[i], &pr[i], 4)) diff_p_dev = (long long) i;
                    if (diff_p_nd < 0 && std::memcmp(&pnd[i], &pr[i], 4)) diff_p_nd = (long long) i;
                }
                cfg_ok = diff_h_dev < 0 && diff_h_nd < 0 && diff_q < 0 && diff_p_dev < 0 && diff_p_nd < 0;
                floats_checked += (long long) p_floats;
                hq_checked += (long long) hq_bytes;
            }
            // Poisoned tails must stay untouched for dev and non-dev.
            auto tail_is = [&](const void* ptr, size_t off, size_t len) {
                std::vector<uint8_t> t(len);
                ck(cudaMemcpy(t.data(), (const uint8_t*) ptr + off, len, cudaMemcpyDeviceToHost), "tail");
                for (uint8_t v : t) if (v != 0xFE) return false;
                return true;
            };
            if (n_vram < kMaxEnt) {
                tail_ok = true;
                tail_ok = tail_ok && tail_is(dh_dev, h_floats * 4, ((size_t) kMaxEnt - n_vram) * kFF * 4);
                tail_ok = tail_ok && tail_is(dhq_dev, hq_bytes, ((size_t) kMaxEnt - n_vram) * hq_row);
                tail_ok = tail_ok && tail_is(dp_dev, p_floats * 4, ((size_t) kMaxEnt - n_vram) * kH * 4);
                tail_ok = tail_ok && tail_is(dh_nd, h_floats * 4, ((size_t) kMaxEnt - n_vram) * kFF * 4);
                tail_ok = tail_ok && tail_is(dhq_nd, hq_bytes, ((size_t) kMaxEnt - n_vram) * hq_row);
                tail_ok = tail_ok && tail_is(dp_nd, p_floats * 4, ((size_t) kMaxEnt - n_vram) * kH * 4);
                cfg_ok = cfg_ok && tail_ok;
            }
            if (!cfg_ok) {
                std::printf("  %-8s/%-8s dev grouped T=%d mix=%d n_vram=%d tasks=%d: FAIL flags=%d%d%d%d tail=%d "
                            "hdev=%lld hnd=%lld q=%lld pdev=%lld pnd=%lld\n", name_of(w1), name_of(w2), T, mix, n_vram,
                            n_tasks, ok1, ok2, ok3, ok4, tail_ok, diff_h_dev, diff_h_nd, diff_q, diff_p_dev, diff_p_nd);
                ++bad;
            }
        }
    }
    std::printf("%-8s/%-8s device-planned single-W grouped (T=1,3,8, resident/CPU): %s (%lld partial floats, %lld hq bytes)\n",
                name_of(w1), name_of(w2), bad ? "FAIL" : "bitwise equal to old iq_mmvq sequence",
                floats_checked, hq_checked);
    g_fail += bad;
    // count_dev == 0 is a no-op.
    {
        int32_t z = 0;
        int32_t* dz = dalloc<int32_t>(1);
        ck(cudaMemcpy(dz, &z, 4, cudaMemcpyHostToDevice), "zero");
        ck(cudaMemset(dh_dev, 0xFE, (size_t) kMaxEnt * kFF * 4), "poison zero h");
        const bool a = k::iq_native_single_w1_grouped_dev(w1, rb1, dtask_blob, dstart, drows, dtok, dz, kMaxEnt,
                                                         dxq, dh_dev, kMaxEnt, s);
        const bool b = k::iq_native_act_quant_grouped_dev(dh_dev, dz, kMaxEnt, dhq_dev, s);
        const bool c = k::iq_native_single_w2_grouped_dev(w2, rb2, w1_bytes, dtask_blob, dstart, drows, dz, kMaxEnt,
                                                         dhq_dev, dp_dev, kMaxEnt, s);
        ck(cudaStreamSynchronize(s), "zero sync");
        std::vector<uint8_t> hb((size_t) kMaxEnt * kFF * 4);        ck(cudaMemcpy(hb.data(), dh_dev, hb.size(), cudaMemcpyDeviceToHost), "zero h read");
        bool ok = a && b && c;
        for (uint8_t v : hb) if (v != 0xFE) { ok = false; break; }
        if (!ok) { std::printf("  dev grouped count 0 no-op: FAIL\n"); ++g_fail; }
        cudaFree(dz);
    }
    for (auto* p : dblob) cudaFree(p);
    cudaFree(dref_blob); cudaFree(dtask_blob); cudaFree(dref_rows); cudaFree(dstart); cudaFree(drows); cudaFree(dtok);
    cudaFree(dcount_tasks); cudaFree(dcount_ent); cudaFree(dids); cudaFree(dx); cudaFree(dxq); cudaFree(dxq_grp);
    cudaFree(dh_dev); cudaFree(dhq_dev); cudaFree(dp_dev);
    cudaFree(dh_ref); cudaFree(dh_ref_raw); cudaFree(dhq_ref); cudaFree(dp_ref);
    cudaFree(dh_nd); cudaFree(dhq_nd); cudaFree(dp_nd);
}

// ------------------------------------------------------------------------------------------- microbench helpers
// Keep the SM clock boosted between cases: an idle RTX 4090 sits at 435 MHz against a 3105 MHz ceiling and the
// cold-L2 kernel times then vary by more than an order of magnitude across the first cases of a bench.
void warm_gpu_clocks(cudaStream_t s) {
    float* h = nullptr;
    uint8_t* q = nullptr;
    ck(cudaMalloc((void**) &h, (size_t) 8 * 4096 * 4), "warm h");
    ck(cudaMalloc((void**) &q, (size_t) 8 * 128 * 36), "warm q");
    ck(cudaMemset(h, 0, (size_t) 8 * 4096 * 4), "warm fill");
    for (int i = 0; i < 2000; ++i) k::iq_native_act_quant_grouped(h, 8, q, s);
    ck(cudaStreamSynchronize(s), "warm sync");
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(700)) {
        for (int i = 0; i < 500; ++i) k::iq_native_act_quant_grouped(h, 8, q, s);
        ck(cudaStreamSynchronize(s), "warm sync");
    }
    cudaFree(h);
    cudaFree(q);
}

float time_us_cold(cudaStream_t s, int iters, void* flush, size_t flush_bytes, const std::function<void()>& fn) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    fn();
    ck(cudaStreamSynchronize(s), "warm");
    double total = 0.0;
    for (int i = 0; i < iters; ++i) {
        if (flush != nullptr) ck(cudaMemsetAsync(flush, i & 1, flush_bytes, s), "flush");
        cudaEventRecord(e0, s);
        fn();
        cudaEventRecord(e1, s);
        ck(cudaEventSynchronize(e1), "time");
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        total += ms;
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return (float) (total * 1000.0 / iters);
}

struct DevBenchPlan {
    int entries = 0, n_vram = 0, n_tasks = 0, max_entries = 0, T = 0;
    std::vector<int> task_expert, task_start, task_count, pos_row;
};

// mode 0: every entry a distinct expert, resident; 1: the same ten experts for every token (max duplicate reuse);
// 2: distinct experts with 20% of expert ids on the CPU path.
DevBenchPlan build_dev_bench_plan(int T, int mode, int n_experts) {
    constexpr int kTopK = 10;
    DevBenchPlan p;
    p.T = T;
    p.entries = T * kTopK;
    p.max_entries = p.entries;
    struct E { int expert, row; };
    std::vector<E> res;
    for (int r = 0; r < T; ++r) {
        for (int j = 0; j < kTopK; ++j) {
            int e = mode == 1 ? j : (r * kTopK + j) % n_experts;
            if (mode == 2 && (e % 5) == 4) continue;
            if (mode == 0 || mode == 2) e = std::min(e, n_experts - 1);
            res.push_back({e, r});
        }
    }
    std::vector<int> seen((size_t) n_experts, 0);
    for (int e = 0; e < n_experts; ++e) {
        std::vector<int> rows;
        for (const auto& en : res) if (en.expert == e) rows.push_back(en.row);
        for (size_t o = 0; o < rows.size(); o += 16) {
            const int n = (int) std::min<size_t>(16, rows.size() - o);
            p.task_expert.push_back(e);
            p.task_start.push_back((int) p.pos_row.size());
            p.task_count.push_back(n);
            for (int k = 0; k < n; ++k) p.pos_row.push_back(rows[o + (size_t) k]);
        }
    }
    p.n_vram = (int) p.pos_row.size();
    p.n_tasks = (int) p.task_expert.size();
    return p;
}

void bench_dev(cudaStream_t s, std::mt19937& rng) {
    std::printf("\n--bench-dev: cold-L2 microseconds per call (verify window kTopK=10; distinct/dup/cpu-mix)\n");
    warm_gpu_clocks(s);
    constexpr int kH = 768, kFF = 4096;
    const size_t flush_bytes = 96ull << 20;
    void* flush = nullptr;
    ck(cudaMalloc(&flush, flush_bytes), "flush");
    {
        void* cal = nullptr;
        const size_t cal_bytes = 64ull << 20;
        ck(cudaMalloc(&cal, cal_bytes), "cal");
        const float t_copy = time_us_cold(s, 8, flush, flush_bytes, [&] {
            ck(cudaMemcpyAsync(cal, (const uint8_t*) cal + (cal_bytes / 2), cal_bytes / 2,
                               cudaMemcpyDeviceToDevice, s), "cal copy");
        });
        std::printf("bandwidth calibration: 32 MiB D2D copy %.1f us (%.0f GB/s read+write)\n", t_copy,
                    (double) cal_bytes / (t_copy * 1e3));
        cudaFree(cal);
    }
    const int pairs[][2] = {{16, 16}, {17, 16}, {17, 17}, {18, 18}, {21, 18}, {22, 22}, {21, 21}};
    for (const auto& pr : pairs) {
        const int w1 = pr[0], w2 = pr[1];
        const size_t rb1 = k::iq_row_bytes(w1, kH), rb2 = k::iq_row_bytes(w2, kFF);
        const size_t w1_bytes = rb1 * (size_t) kFF;
        const size_t blob_bytes = w1_bytes + rb2 * (size_t) kH;
        const int max_entries = 8 * 10;
        const int nblob = max_entries;
        uint8_t* dblobs = nullptr;
        ck(cudaMalloc(&dblobs, (size_t) nblob * blob_bytes), "bench blobs");
        ck(cudaMemset(dblobs, 0x3c, (size_t) nblob * blob_bytes), "fill blobs");
        const size_t xq_tok = (size_t) (kH / 32) * 36, hq_row = (size_t) (kFF / 32) * 36;
        float* dx = dalloc<float>((size_t) 8 * kH);
        uint8_t* dxq = dalloc<uint8_t>((size_t) 8 * xq_tok);
        float* dh = dalloc<float>((size_t) max_entries * kFF);
        uint8_t* dhq = dalloc<uint8_t>((size_t) max_entries * hq_row);
        float* dp = dalloc<float>((size_t) max_entries * kH);
        uint64_t* dptr = dalloc<uint64_t>(max_entries);
        uint64_t* dent_ptr = dalloc<uint64_t>(max_entries);
        int32_t* dstart = dalloc<int32_t>(max_entries);
        int32_t* drows = dalloc<int32_t>(max_entries);
        int32_t* dtok = dalloc<int32_t>(max_entries);
        int32_t* dcount_tasks = dalloc<int32_t>(1);
        int32_t* dcount_ent = dalloc<int32_t>(1);
        int32_t* drowent = dalloc<int32_t>(max_entries);
        const auto x = random_x((size_t) 8 * kH, rng);
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "bench x");
        k::quantize_q8_1_rows(dx, 8, kH, dxq, s);
        const int Ts[] = {1, 2, 3, 4, 5, 8};
        for (int mode = 0; mode < 3; ++mode) {
            const char* mname = mode == 0 ? "distinct" : mode == 1 ? "dup" : "cpu-mix";
            for (int T : Ts) {
                const DevBenchPlan plan = build_dev_bench_plan(T, mode, mode == 1 ? 10 : max_entries);
                if (plan.n_vram <= 0) continue;
                std::vector<uint64_t> ptr((size_t) plan.n_tasks), eptr((size_t) plan.n_vram);
                std::vector<int32_t> st((size_t) max_entries, 0), rw((size_t) max_entries, 0),
                    tk((size_t) max_entries, 0), re((size_t) plan.n_vram);
                for (int t = 0; t < plan.n_tasks; ++t) {
                    ptr[(size_t) t] = (uint64_t) (uintptr_t) (dblobs + (size_t) std::min(plan.task_expert[(size_t) t], nblob - 1) * blob_bytes);
                    st[(size_t) t] = plan.task_start[(size_t) t];
                    rw[(size_t) t] = plan.task_count[(size_t) t];
                }
                for (int p = 0; p < plan.n_vram; ++p) {
                    tk[(size_t) p] = plan.pos_row[(size_t) p];
                    re[(size_t) p] = plan.pos_row[(size_t) p];
                }
                for (int t = 0; t < plan.n_tasks; ++t) {
                    const uint64_t bp = ptr[(size_t) t];
                    for (int k = 0; k < plan.task_count[(size_t) t]; ++k)
                        eptr[(size_t) (plan.task_start[(size_t) t] + k)] = bp;
                }
                ck(cudaMemcpy(dptr, ptr.data(), ptr.size() * 8, cudaMemcpyHostToDevice), "bench ptr");
                ck(cudaMemcpy(dent_ptr, eptr.data(), eptr.size() * 8, cudaMemcpyHostToDevice), "bench eptr");
                ck(cudaMemcpy(dstart, st.data(), st.size() * 4, cudaMemcpyHostToDevice), "bench st");
                ck(cudaMemcpy(drows, rw.data(), rw.size() * 4, cudaMemcpyHostToDevice), "bench rw");
                ck(cudaMemcpy(dtok, tk.data(), tk.size() * 4, cudaMemcpyHostToDevice), "bench tk");
                ck(cudaMemcpy(drowent, re.data(), re.size() * 4, cudaMemcpyHostToDevice), "bench re");
                ck(cudaMemcpy(dcount_tasks, &plan.n_tasks, 4, cudaMemcpyHostToDevice), "bench ct");
                ck(cudaMemcpy(dcount_ent, &plan.n_vram, 4, cudaMemcpyHostToDevice), "bench ce");
                // prime h/hq for the standalone timings
                k::iq_native_single_w1_grouped_dev(w1, rb1, dptr, dstart, drows, dtok, dcount_tasks, plan.max_entries,
                                                   dxq, dh, plan.max_entries, s);
                k::iq_native_act_quant_grouped_dev(dh, dcount_ent, plan.max_entries, dhq, s);
                ck(cudaStreamSynchronize(s), "prime");
                const int it = 12;
                const float dev_w1 = time_us_cold(s, it, flush, flush_bytes, [&] {
                    k::iq_native_single_w1_grouped_dev(w1, rb1, dptr, dstart, drows, dtok, dcount_tasks, plan.max_entries,
                                                       dxq, dh, plan.max_entries, s);
                });
                const float dev_aq = time_us_cold(s, it, flush, flush_bytes, [&] {
                    k::iq_native_act_quant_grouped_dev(dh, dcount_ent, plan.max_entries, dhq, s);
                });
                const float dev_w2 = time_us_cold(s, it, flush, flush_bytes, [&] {
                    k::iq_native_single_w2_grouped_dev(w2, rb2, w1_bytes, dptr, dstart, drows, dcount_tasks,
                                                       plan.max_entries, dhq, dp, plan.max_entries, s);
                });
                const float nd_w1 = time_us_cold(s, it, flush, flush_bytes, [&] {
                    k::iq_native_single_w1_grouped(w1, rb1, dent_ptr, drowent, plan.n_vram, T, dxq, dh, s);
                });
                const float nd_aq = time_us_cold(s, it, flush, flush_bytes, [&] {
                    k::iq_native_act_quant_grouped(dh, plan.n_vram, dhq, s);
                });
                const float nd_w2 = time_us_cold(s, it, flush, flush_bytes, [&] {
                    k::iq_native_single_w2_grouped(w2, rb2, w1_bytes, dent_ptr, plan.n_vram, dhq, dp, s);
                });
                std::printf("%-8s/%-8s %-8s T=%d nvram=%2d tasks=%2d | dev %6.1f %5.1f %6.1f (sum %6.1f) | "
                            "nond %6.1f %5.1f %6.1f (sum %6.1f)\n",
                            name_of(w1), name_of(w2), mname, T, plan.n_vram, plan.n_tasks, dev_w1, dev_aq, dev_w2,
                            dev_w1 + dev_aq + dev_w2, nd_w1, nd_aq, nd_w2, nd_w1 + nd_aq + nd_w2);
            }
        }
        cudaFree(dblobs); cudaFree(dx); cudaFree(dxq); cudaFree(dh); cudaFree(dhq); cudaFree(dp);
        cudaFree(dptr); cudaFree(dent_ptr); cudaFree(dstart); cudaFree(drows); cudaFree(dtok);
        cudaFree(dcount_tasks); cudaFree(dcount_ent); cudaFree(drowent);
    }
    cudaFree(flush);
}

void bench_batch(cudaStream_t s, std::mt19937& rng) {
    std::printf("\n--bench-batch: cold-L2 microseconds per call, GDP input matrices n_in 3072\n");
    warm_gpu_clocks(s);
    const int types[4] = {22, 21, 18, 23};
    const int outs[4] = {3072, 9216, 4608, 1536};
    const int n_in = 3072;
    uint8_t* dw[4] = {};
    float* dy[4] = {};
    size_t bytes = 0;
    for (int i = 0; i < 4; ++i) {
        const size_t rb = k::iq_row_bytes(types[i], n_in);
        bytes += rb * (size_t) outs[i];
        ck(cudaMalloc(&dw[i], rb * (size_t) outs[i]), "batch bench w");
        ck(cudaMemset(dw[i], 0x3c, rb * (size_t) outs[i]), "batch bench fill");
        ck(cudaMalloc(&dy[i], (size_t) 8 * outs[i] * 4), "batch bench y");
    }
    const auto x = random_x((size_t) 8 * n_in, rng);
    float* dx = dalloc<float>(x.size());
    uint8_t* dxq = dalloc<uint8_t>((size_t) 8 * (n_in / 32) * 36);
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "batch bench x");
    k::quantize_q8_1_rows(dx, 8, n_in, dxq, s);
    const size_t flush_bytes = 96ull << 20;
    void* flush = nullptr;
    ck(cudaMalloc(&flush, flush_bytes), "flush batch");
    std::printf("weights %.1f MiB\n", bytes / 1048576.0);
    for (int T = 1; T <= 8; ++T) {
        k::MmvqBatchDesc desc[4];
        for (int i = 0; i < 4; ++i) desc[i] = {dw[i], dy[i], types[i], outs[i]};
        const int it = 10;
        const float t_batch = time_us_cold(s, it, flush, flush_bytes, [&] {
            if (!k::iq_mmvq_batch(dxq, n_in, T, desc, 4, s)) std::printf("  batch refused T=%d\n", T);
        });
        const float t_ind = time_us_cold(s, it, flush, flush_bytes, [&] {
            for (int i = 0; i < 4; ++i) k::iq_mmvq(types[i], dw[i], dxq, dy[i], n_in, outs[i], T, s);
        });
        const float t_native23 = time_us_cold(s, it, flush, flush_bytes, [&] {
            k::native_mmvq(23, dw[3], dxq, dy[3], n_in, outs[3], T, s);
        });
        std::printf("T=%d: batch %7.1f us, 4x iq_mmvq %7.1f us, native_mmvq(IQ4_XS) %7.1f us\n", T, t_batch, t_ind,
                    t_native23);
    }
    // Each GDP matrix alone through the batch kernel's NC path and iq_mmvq, and every supported format at one
    // matrix shape, so a format or width regression is visible.
    std::printf("GDP matrix per type (n_in 3072):\n");
    for (int i = 0; i < 4; ++i) {
        std::printf("  %-8s %5d x %4d:", name_of(types[i]), outs[i], n_in);
        for (int T = 1; T <= 8; ++T) {
            k::MmvqBatchDesc desc = {dw[i], dy[i], types[i], outs[i]};
            const float t_batch = time_us_cold(s, 8, flush, flush_bytes, [&] {
                if (!k::iq_mmvq_batch(dxq, n_in, T, &desc, 1, s)) std::printf(" refused T=%d", T);
            });
            const float t_one =
                time_us_cold(s, 8, flush, flush_bytes, [&] { k::iq_mmvq(types[i], dw[i], dxq, dy[i], n_in, outs[i], T, s); });
            std::printf("  T%d %.1f/%.1f", T, t_batch, t_one);
        }
        std::printf("\n");
    }
    std::printf("All formats, one matrix 1024 x 3072, batch/iq_mmvq T=1,4,8:\n");
    for (int t : {16, 17, 18, 19, 20, 21, 22, 23, 29, 42, 10, 11, 12, 13, 7, 6, 8, 40}) {
        const int n_out = 1024;
        const size_t rb = k::iq_row_bytes(t, n_in);
        uint8_t* w = nullptr;
        ck(cudaMalloc(&w, rb * (size_t) n_out), "fmt w");
        ck(cudaMemset(w, 0x3c, rb * (size_t) n_out), "fmt fill");
        float* y = nullptr;
        ck(cudaMalloc(&y, (size_t) 8 * n_out * 4), "fmt y");
        std::printf("  %-8s:", name_of(t));
        for (int T : {1, 4, 8}) {
            k::MmvqBatchDesc desc = {w, y, t, n_out};
            const float t_batch = time_us_cold(s, 8, flush, flush_bytes, [&] {
                if (!k::iq_mmvq_batch(dxq, n_in, T, &desc, 1, s)) std::printf(" refused T=%d", T);
            });
            const float t_one = time_us_cold(s, 8, flush, flush_bytes, [&] { k::iq_mmvq(t, w, dxq, y, n_in, n_out, T, s); });
            std::printf("  T%d %.1f/%.1f", T, t_batch, t_one);
        }
        std::printf("\n");
        cudaFree(w);
        cudaFree(y);
    }
    for (int i = 0; i < 4; ++i) { cudaFree(dw[i]); cudaFree(dy[i]); }
    cudaFree(dx); cudaFree(dxq); cudaFree(flush);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string arg = argc > 1 ? argv[1] : "";
    const bool do_bench = arg == "--bench" || arg == "--bench-all";
    const bool do_bench_dev = arg == "--bench-dev" || arg == "--bench-all";
    const bool do_bench_batch = arg == "--bench-batch" || arg == "--bench-all";
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    std::mt19937 rng(18);
    for (int t : {16, 17, 18, 20, 21, 22, 23, 29, 42, 40, 12, 13, 7, 8}) {
        check_mmvq(t, 2560, 67, s, rng);   // the model's n_embd; 67 rows: a partial block of 4 rows
        check_mmvq(t, 1024, 5, s, rng);
    }
    for (int gu : {16, 17, 18, 21, 22, 23, 29, 42}) {
        for (int dt : {20, 42}) check_grouped(gu, dt, 2560, 640, s, rng);   // the model's shape
        check_grouped(gu, 23, 1024, 512, s, rng);                           // IQ4_XS down needs n_ff % 256 == 0
    }
    for (auto [gu, dt] : {std::pair<int, int>{12, 7}, {12, 8}, {13, 8}, {13, 7}, {8, 8},
                          {21, 8}, {23, 8}}) {   // the Q4_K_XL and Q8_0 pairs, i-quant gate/up with Q8_0 down
        check_grouped(gu, dt, 2560, 640, s, rng);
        check_grouped(gu, dt, 1024, 512, s, rng);
    }
    check_grouped(40, 40, 2560, 640, s, rng);                               // NVFP4: its own pair, with the scale tail
    check_grouped(40, 40, 1024, 512, s, rng);
    check_mmvq_mma(s, rng);
    check_q8_1_indexed(s, rng);
    check_q8_1_finite(s, rng);
    for (auto [w1, w2] : {std::pair<int, int>{16, 16}, {17, 17}, {22, 22}, {18, 18}, {21, 21}, {17, 16}}) {
        check_single_grouped(w1, w2, s, rng);   // five IQ types plus the compact pack's IQ2_XS/IQ2_XXS mix
    }
    check_single_grouped_noop(s);
    check_mmvq_batch(s, rng);
    for (auto [w1, w2] : {std::pair<int, int>{16, 16}, {17, 16}, {17, 17}, {18, 18}, {21, 21}, {22, 22}, {21, 18}}) {
        check_dev_grouped(w1, w2, s, rng);
    }
    if (do_bench) bench(s, rng);
    if (do_bench_dev) bench_dev(s, rng);
    if (do_bench_batch) bench_batch(s, rng);
    std::printf("iq_multi_parity: %d failures\n", g_fail);
    cudaStreamDestroy(s);
    return g_fail ? 1 : 0;
}
