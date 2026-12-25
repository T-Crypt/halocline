// tests/kernels/cpu/iq_avx512_test.cpp - the AVX-512 i-quant rows against their frozen output hashes and a plain
// double-precision reference.
//
//     build/iq_avx512_test [--print] [--bench]
//
// Gate/up rows (`iq512_gu_rows`) and plain dot rows (`iq512_rows`) of IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S and IQ2_S at the
// model's row geometry, 1 to 8 tokens, on random weights, on weights pinned to their extreme codes (every grid index and
// sign bit set, and every one clear) and with saturating activations.  Checks: (1) every dot-row word hashes to the value
// the kernels gave when the hash was frozen (the decode may change, the bits may not); (2) a token's rows do not depend on
// how many tokens share the call; (3) the dot rows and the gate/up rows against a double reference (dequantize, then sum in
// double), whose error is reported.  The dot rows are hashed: their integer decode and float reduction are the same on
// every compiler.  The gate/up rows carry the silu, whose expf comes from the C library and does not agree between MSVC
// and glibc, so they are checked against the reference instead of a frozen bit pattern.  The fixture uses only the raw
// generator output, so it is the same on every standard library.
// `--print` prints the hashes, `--bench` one in-cache thread's rate per format and token count.
#include "halo/models/qwen4exp/geometry.hpp"
#include "halo/ggml/ggml.h"
#include "halo/kernels/cpu/expert.hpp"
#include "halo/kernels/cpu/expert_layout.hpp"
#include "halo/kernels/cpu/iq_avx512.hpp"
#include "halo/kernels/cpu/native_expert.hpp"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = halo::kernels::cpu;

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#define TEST_AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq")))
#else
#define TEST_AVX512
#endif

namespace {

// The old separate post-pass: the Mistral5 native expert activation (src/models/mistral5/cpu_expert.cpp)
// followed by quantize_q8_K_avx512, kept here as the bitwise reference for the fused kernel.
TEST_AVX512 inline __m512 ref_bf_round_ps(__m512 x) {
    const __m512i u = _mm512_castps_si512(x);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    const __m512i rnd = _mm512_and_si512(
        _mm512_add_epi32(_mm512_add_epi32(u, lsb), _mm512_set1_epi32(0x7fff)),
        _mm512_set1_epi32((int) 0xffff0000u));
    const __mmask16 nanm = _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q);
    if (nanm) [[unlikely]] {
        const __m512i nan_bits = _mm512_or_si512(
            _mm512_and_si512(u, _mm512_set1_epi32((int) 0xffff0000u)), _mm512_set1_epi32(64 << 16));
        return _mm512_castsi512_ps(_mm512_mask_mov_epi32(rnd, nanm, nan_bits));
    }
    return _mm512_castsi512_ps(rnd);
}

TEST_AVX512 inline __m512 ref_tanh_ps(__m512 x) {
    const __m512 absx = _mm512_abs_ps(x);
    const __mmask16 small = _mm512_cmp_ps_mask(absx, _mm512_set1_ps(0.5f), _CMP_LT_OQ);
    const __m512 y = _mm512_min_ps(absx, _mm512_set1_ps(10.f));
    const __m512 two_y = _mm512_add_ps(y, y);
    const __m512 z = _mm512_mul_ps(y, _mm512_set1_ps(2.8853900817779268f));
    const __m512 n = _mm512_roundscale_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.6931471805599453f), two_y);
    __m512 p = _mm512_set1_ps(1.f / 5040.f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.f / 720.f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.f / 120.f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.f / 24.f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.f / 6.f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.f));
    const __m512i ni = _mm512_cvtps_epi32(n);
    const __m512i scale_i = _mm512_slli_epi32(_mm512_add_epi32(ni, _mm512_set1_epi32(127)), 23);
    const __m512 e = _mm512_mul_ps(p, _mm512_castsi512_ps(scale_i));
    const __m512 one = _mm512_set1_ps(1.f);
    const __m512 tlarge = _mm512_div_ps(_mm512_sub_ps(e, one), _mm512_add_ps(e, one));
    const __m512 x2 = _mm512_mul_ps(x, x);
    __m512 q = _mm512_set1_ps(0.000239129f);
    q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(0.000590027f));
    q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(-0.00145573f));
    q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(0.00359213f));
    q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(-0.00886324f));
    q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(0.02186949f));
    q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(-0.05396825f));
    q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(0.13333333f));
    q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(-0.33333333f));
    const __m512 smallv = _mm512_fmadd_ps(_mm512_mul_ps(x, x2), q, x);
    const __m512 mag = _mm512_mask_blend_ps(small, tlarge, smallv);
    const __m512 res = _mm512_or_ps(mag, _mm512_and_ps(x, _mm512_set1_ps(-0.0f)));
    const __mmask16 nanm = _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q);
    return nanm ? _mm512_mask_mov_ps(res, nanm, x) : res;
}

TEST_AVX512 inline __m512 ref_activate_ps(__m512 s) {
    const __m512 cl =
        _mm512_mul_ps(ref_tanh_ps(_mm512_mul_ps(s, _mm512_set1_ps(0.0625f))), _mm512_set1_ps(16.f));
    const __m512 cb = ref_bf_round_ps(cl);
    const __m512 r = _mm512_max_ps(cb, _mm512_setzero_ps());
    return ref_bf_round_ps(_mm512_mul_ps(r, r));
}

TEST_AVX512 void ref_activate(const float* src, float* dst, int n) {
    for (int i = 0; i + 16 <= n; i += 16)
        _mm512_storeu_ps(dst + i, ref_activate_ps(_mm512_loadu_ps(src + i)));
}

constexpr int H = cpu::H, FF = cpu::FF, MAXT = 8, MODES = 4;
constexpr int kLatent = 768, kHidden = 4096, kHqBytes = 16 * 292;

struct Frozen {
    int type;
    uint64_t hash;
};
// FNV-1a over every dot-row word of every mode and token count, in the order main() computes them
constexpr Frozen kFrozen[] = {
    {16, 0x5863fdcf90fa4725ull}, {17, 0x3acf759ebce5f2a1ull}, {18, 0x5861282d89bf5a41ull},
    {21, 0x931a4e9ae9822c6aull}, {22, 0xacaaeba7bf448c1eull},
};

// mode 0 random bytes, 1 every code bit set, 2 random, 3 every code bit clear; a valid small fp16 scale at the start of
// each block (IQ2_XS / IQ3_S / IQ2_S scale nibbles stay in the code bytes)
void fill(std::vector<uint8_t>& v, int type, uint64_t seed, int mode) {
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i + 8 <= v.size(); i += 8) {
        const uint64_t x = mode == 1 ? ~0ull : mode == 3 ? 0ull : rng();
        std::memcpy(v.data() + i, &x, 8);
    }
    const size_t bs = ggml_type_size((ggml_type) type);
    for (size_t b = 0; b + bs <= v.size(); b += bs) {
        const uint16_t d = (uint16_t) (0x2800 + (rng() & 0xff));
        std::memcpy(&v[b], &d, 2);
    }
}

// block_q8_K: float d, int8 qs[256], int16 bsums[16]
void dequant_q8_K(const uint8_t* p, float* y, int n) {
    for (int b = 0; b < n / 256; ++b, p += 292) {
        float d;
        std::memcpy(&d, p, 4);
        for (int i = 0; i < 256; ++i) *y++ = d * (float) (int8_t) p[4 + i];
    }
}

void fnv(uint64_t& h, const float* p, size_t n) {
    const auto* b = (const unsigned char*) p;
    for (size_t i = 0; i < 4 * n; ++i) h = (h ^ b[i]) * 1099511628211ull;
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char** argv) {
    bool print = false, bench = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        print |= a == "--print";
        bench |= a == "--bench";
    }
    if (!cpu::cpu_avx512_ok()) {
        std::printf("iq_avx512_test SKIPPED: this CPU lacks the AVX-512 set the kernels need\n");
        return 0;
    }
    std::printf("iq_avx512_test: %s\n", cpu::cpu_name().c_str());
    int bad = 0;
    for (const Frozen& fz : kFrozen) {
        const int type = fz.type;
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(type, 20, H, FF, f, err)) { std::printf("native_fmt(%d): %s\n", type, err.c_str()); return 1; }
        const ggml_type_traits* tr = ggml_get_type_traits((ggml_type) type);
        uint64_t h = 1469598103934665603ull;
        double max_rel = 0, max_gu = 0;
        size_t tok_diff = 0;
        std::mt19937 rng(11 + (unsigned) type);
        for (int mode = 0; mode < MODES; ++mode) {
            std::vector<uint8_t> blob(2 * f.up_off);
            fill(blob, type, 100 + (uint64_t) type * 7 + (uint64_t) mode, mode);
            std::vector<std::vector<uint8_t>> act(MAXT, std::vector<uint8_t>(cpu::kNativeActBytes));
            std::vector<std::vector<float>> actf(MAXT, std::vector<float>(H));
            std::vector<float> x(H);
            for (int t = 0; t < MAXT; ++t) {
                for (auto& v : x) v = mode == 2 ? ((rng() & 1) ? 1.f : -1.f) : (float) ((int) (rng() % 2001) - 1000) / 400.f;
                cpu::native_quant_act(f, x.data(), act[(size_t) t].data());
                dequant_q8_K(act[(size_t) t].data(), actf[(size_t) t].data(), H);
            }
            // each token alone: the rows every wider call must reproduce
            std::vector<std::vector<float>> one_ff(MAXT, std::vector<float>(FF)), one_d(MAXT, std::vector<float>(FF));
            for (int t = 0; t < MAXT; ++t) {
                const void* a1[1] = {act[(size_t) t].data()};
                float* f1[1] = {one_ff[(size_t) t].data()};
                float* d1[1] = {one_d[(size_t) t].data()};
                cpu::iq512_gu_rows(type, blob.data(), f.gu_row, f.up_off, H, a1, 1, f1, 0, FF);
                cpu::iq512_rows(type, blob.data(), f.gu_row, H, a1, 1, d1, 0, FF);
            }
            for (int nt = 1; nt <= MAXT; ++nt) {
                const void* ap[MAXT];
                std::vector<std::vector<float>> ff(nt, std::vector<float>(FF)), dd(nt, std::vector<float>(FF));
                float *fp[MAXT], *dp[MAXT];
                for (int t = 0; t < nt; ++t) {
                    ap[t] = act[(size_t) t].data();
                    fp[t] = ff[(size_t) t].data();
                    dp[t] = dd[(size_t) t].data();
                }
                cpu::iq512_gu_rows(type, blob.data(), f.gu_row, f.up_off, H, ap, nt, fp, 0, FF);
                cpu::iq512_rows(type, blob.data(), f.gu_row, H, ap, nt, dp, 0, FF);
                for (int t = 0; t < nt; ++t) {
                    fnv(h, dp[t], FF);
                    for (int r = 0; r < FF; ++r)
                        tok_diff += std::memcmp(&fp[t][r], &one_ff[(size_t) t][(size_t) r], 4) != 0 ||
                                    std::memcmp(&dp[t][r], &one_d[(size_t) t][(size_t) r], 4) != 0;
                }
                std::vector<float> wrow(H), wup(H);
                for (int r : {0, 1, 97, FF - 1}) {
                    tr->to_float(blob.data() + (size_t) r * f.gu_row, wrow.data(), H);
                    tr->to_float(blob.data() + f.up_off + (size_t) r * f.gu_row, wup.data(), H);
                    for (int t = 0; t < nt; ++t) {
                        double want = 0, up = 0;
                        for (int i = 0; i < H; ++i) {
                            const double a = (double) actf[(size_t) t][(size_t) i];
                            want += (double) wrow[(size_t) i] * a;
                            up += (double) wup[(size_t) i] * a;
                        }
                        max_rel = std::max(max_rel, std::fabs(dp[t][r] - want) / std::max(1e-3, std::fabs(want)));
                        const double gu = (want / (1.0 + std::exp(-want))) * up;   // silu(gate_r . a) * (up_r . a)
                        max_gu = std::max(max_gu, std::fabs(fp[t][r] - gu) / std::max(1e-3, std::fabs(gu)));
                    }
                }
            }
            // odd row ranges: a row pair plus a single-row tail must equal each token's nt=1 row words
            for (int nt : {1, 2, 5, 8}) {
                const int ranges[3][2] = {{1, 2}, {1, 6}, {3, FF - 1}};
                const void* ap[MAXT];
                std::vector<std::vector<float>> sub(nt, std::vector<float>(FF));
                float* sp[MAXT];
                for (int t = 0; t < nt; ++t) {
                    ap[t] = act[(size_t) t].data();
                    sp[t] = sub[(size_t) t].data();
                }
                for (const auto& rg : ranges) {
                    cpu::iq512_rows(type, blob.data(), f.gu_row, H, ap, nt, sp, rg[0], rg[1]);
                    for (int t = 0; t < nt; ++t)
                        for (int r = rg[0]; r < rg[1]; ++r)
                            tok_diff += std::memcmp(&sub[(size_t) t][(size_t) r], &one_d[(size_t) t][(size_t) r], 4) != 0;
                }
            }
        }
        const bool hash_ok = h == fz.hash;
        std::printf("  type %2d: hash %016llx %s, token-count dependence %zu words, dot rows vs double: max rel %.3g, "
                    "gate/up rows vs double: max rel %.3g\n",
                    type, (unsigned long long) h, hash_ok ? "(frozen)" : "(DIFFERS from the frozen hash)", tok_diff, max_rel,
                    max_gu);
        if (print) std::printf("    {%d, 0x%016llxull},\n", type, (unsigned long long) h);
        bad += !hash_ok;
        bad += tok_diff != 0;
        if (max_rel > 1e-3) { std::printf("REFERENCE ERROR too large for type %d (dot rows)\n", type); ++bad; }
        if (max_gu > 1e-4) { std::printf("REFERENCE ERROR too large for type %d (gate/up rows)\n", type); ++bad; }
    }
    std::printf("iq_avx512_test: %s\n", bad ? "FAIL" : "PASS");

    {
        // Fused Mistral5 native W1 post-pass: activation + Q8_K in one pass, bitwise the separate path.
        int fbad = 0;
        std::vector<float> edge(256 * 8);
        auto set_bits = [&](size_t at, uint32_t u) {
            float f;
            std::memcpy(&f, &u, 4);
            edge[at] = f;
        };
        for (int i = 0; i < 256 * 8; ++i) edge[(size_t) i] = (float) ((i * 37) % 41 - 20) / 3.f;
        for (int i = 0; i < 256; ++i) {
            edge[(size_t) i] = (i & 1) ? -0.0f : 0.0f;
            edge[(size_t) (256 + i)] = -(float) (i % 64) * 0.25f;
            edge[(size_t) (512 + i)] = 16.f + (float) (i % 31) * 0.5f;
            edge[(size_t) (768 + i)] = i % 7 == 0 ? std::nanf("") : (float) ((i % 17) - 8) * 0.125f;
            edge[(size_t) (1024 + i)] = i % 5 == 0 ? INFINITY : i % 11 == 0 ? -INFINITY : (float) (i % 9) - 4.f;
            set_bits((size_t) (1280 + i), i % 4 == 0 ? 0x7fc00001u : i % 4 == 1 ? 0x7f800001u
                                                              : i % 4 == 2 ? 0x00000001u : 0x807fffffu);
            edge[(size_t) (1536 + i)] = (float) ((i % 65) - 32) * 0.0625f;
            set_bits((size_t) (1792 + i), (uint32_t) (0x3f800000u + (uint32_t) (i % 256)) ^
                                                   ((i % 3 == 0) ? 0x80000000u : 0u));
        }
        std::vector<float> act_got(edge.size()), act_ref(edge.size());
        cpu::activate_clamped_relu2_avx512(edge.data(), act_got.data(), (int64_t) edge.size());
        ref_activate(edge.data(), act_ref.data(), (int) edge.size());
        for (size_t i = 0; i < edge.size(); ++i)
            if (std::memcmp(&act_got[i], &act_ref[i], 4) != 0) ++fbad;
        std::vector<uint8_t> qgot(edge.size() / 256 * 292), qref(edge.size() / 256 * 292);
        cpu::quantize_q8_K_activate_avx512(edge.data(), qgot.data(), (int64_t) edge.size());
        for (size_t b = 0; b < edge.size() / 256; ++b) {
            std::vector<float> blk(edge.begin() + (ptrdiff_t) (b * 256), edge.begin() + (ptrdiff_t) ((b + 1) * 256));
            ref_activate(blk.data(), blk.data(), 256);
            cpu::quantize_q8_K_avx512(blk.data(), qref.data() + b * 292, 256);
        }
        if (std::memcmp(qgot.data(), qref.data(), qgot.size()) != 0) ++fbad;
        std::vector<uint8_t> qgot_one(292), qref_one(292);
        const float zero_block[256] = {};
        float zero_act[256];
        ref_activate(zero_block, zero_act, 256);
        cpu::quantize_q8_K_activate_avx512(zero_block, qgot_one.data(), 256);
        cpu::quantize_q8_K_avx512(zero_act, qref_one.data(), 256);
        if (std::memcmp(qgot_one.data(), qref_one.data(), 292) != 0) ++fbad;

        for (int type : {18, 21}) {
            const size_t row_bytes = ggml_row_size((ggml_type) type, kLatent);
            std::vector<uint8_t> blob(row_bytes * kHidden);
            fill(blob, type, 900 + (uint64_t) type, 0);
            std::mt19937 rng(17 + (unsigned) type);
            std::uniform_real_distribution<float> nd(-3.f, 3.f);
            std::vector<float> x((size_t) MAXT * kLatent);
            for (float& v : x) v = nd(rng);
            std::vector<uint8_t> xq((size_t) MAXT * kLatent / 256 * 292);
            for (int t = 0; t < MAXT; ++t)
                cpu::quantize_q8_K_avx512(x.data() + (size_t) t * kLatent,
                                          xq.data() + (size_t) t * (kLatent / 256 * 292), kLatent);
            for (int nt = 1; nt <= MAXT; ++nt) {
                const void* ap[MAXT];
                float* wp[MAXT];
                std::vector<std::vector<float>> wrow(nt, std::vector<float>(kHidden));
                for (int t = 0; t < nt; ++t) {
                    ap[t] = xq.data() + (size_t) t * (kLatent / 256 * 292);
                    wp[t] = wrow[(size_t) t].data();
                }
                cpu::iq512_rows(type, blob.data(), row_bytes, kLatent, ap, nt, wp, 0, kHidden);
                std::vector<uint8_t> hq_fused((size_t) nt * kHqBytes), hq_ref((size_t) nt * kHqBytes);
                for (int t = 0; t < nt; ++t) {
                    cpu::quantize_q8_K_activate_avx512(wrow[(size_t) t].data(),
                                                       hq_fused.data() + (size_t) t * kHqBytes, kHidden);
                    for (int r = 0; r < kHidden; r += 256) {
                        float blk[256];
                        std::memcpy(blk, wrow[(size_t) t].data() + r, sizeof(blk));
                        ref_activate(blk, blk, 256);
                        cpu::quantize_q8_K_avx512(blk, hq_ref.data() + (size_t) t * kHqBytes + (size_t) (r / 256) * 292,
                                                  256);
                    }
                }
                if (std::memcmp(hq_fused.data(), hq_ref.data(), hq_fused.size()) != 0) {
                    std::printf("  fused type %d nt %d: Q8_K mismatch\n", type, nt);
                    ++fbad;
                }
            }
        }
        std::printf("fused activation+q8_K parity (edge/NaN, IQ3_XXS/IQ3_S nt 1..8): %s\n",
                    fbad ? "MISMATCH" : "ok");
        bad += fbad != 0;
    }

    if (bench) {   // 200 gate/up rows (the pool's task) per call, the weights cache-resident: one thread's decode rate
        std::mt19937 rng(5);
        for (const Frozen& fz : kFrozen) {
            const int type = fz.type;
            cpu::NativeFmt f;
            std::string err;
            cpu::native_fmt(type, 20, H, FF, f, err);
            std::vector<uint8_t> blob(2 * f.up_off);
            fill(blob, type, 5, 0);
            std::vector<uint8_t> act(cpu::kNativeActBytes);
            std::vector<float> x(H);
            for (auto& v : x) v = (float) ((int) (rng() % 2001) - 1000) / 400.f;
            cpu::native_quant_act(f, x.data(), act.data());
            for (int nt : {1, 2, 4}) {
                const void* ap[MAXT];
                std::vector<std::vector<float>> ff(nt, std::vector<float>(FF));
                float* fp[MAXT];
                for (int t = 0; t < nt; ++t) { ap[t] = act.data(); fp[t] = ff[(size_t) t].data(); }
                const int reps = 400;
                double best = 1e30;
                for (int k = 0; k < 5; ++k) {
                    const double t0 = now_ms();
                    for (int r = 0; r < reps; ++r) cpu::iq512_gu_rows(type, blob.data(), f.gu_row, f.up_off, H, ap, nt, fp, 0, 200);
                    best = std::min(best, now_ms() - t0);
                }
                std::printf("  bench type %2d nt %d: %.2f us per 200 rows, %.2f GB/s (in cache, one thread)\n", type, nt,
                            best * 1e3 / reps, (double) reps * 400.0 * (double) f.gu_row / (best * 1e6));
            }
        }
    }
    return bad == 0 ? 0 : 1;
}
