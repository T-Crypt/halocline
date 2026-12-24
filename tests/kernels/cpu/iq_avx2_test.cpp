// tests/kernels/cpu/iq_avx2_test.cpp - the AVX2 i-quant and Q2_0 rows: the `madd`+`add` build against the AVX-VNNI build,
// and both against a plain double-precision reference.
//
//     build/iq_avx2_test [--bench]
//
// The two builds must agree to the bit (the VNNI instructions are the same arithmetic in one step): gate/up rows of
// IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S and IQ4_XS, the plain dot rows, and the IQ4_NL and Q2_0 down rows, on random
// weights and activations with the model's row geometry, 1 to 8 tokens, plus weights and activations pinned to their
// extreme codes.  The down rows must also not depend on the number of tokens in a call or on the row range.
// IQ3_S, IQ3_XXS and IQ2_S also run with their grid rows gathered (iq256_gu_rows_mode 1), on both builds, bitwise
// against mode 0.
// The reference dequantizes the weights and the activation and sums in double; its error is reported (the float order of
// the kernels differs from it by rounding only). On a CPU without AVX-VNNI the base build is checked against the
// reference alone. Every build's gate/up and dot rows must also hash to the values frozen from the kernels (the decode
// may change, the bits may not), on a fixture made from the raw generator output only, so it is the same on every
// standard library. The AVX-512 quantizer must match to the bit and its Q2_0 rows to rounding, where the CPU has them. A token's rows must not depend on how many tokens share the call. `--print` prints the hashes,
// `--bench` one row range per format on each build.
#include "halo/models/qwen4exp/geometry.hpp"
#include "halo/ggml/ggml.h"
#include "halo/kernels/cpu/expert.hpp"
#include "halo/kernels/cpu/expert_layout.hpp"
#include "halo/kernels/cpu/iq_avx2.hpp"
#include "halo/kernels/cpu/native_expert.hpp"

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

namespace {

constexpr int H = cpu::H, FF = cpu::FF, MAXT = cpu::MAXT;

// Random bytes with a valid small fp16 scale at the start of each block; mode 1 pins every code to its extreme.
void fill(std::vector<uint8_t>& v, int type, uint64_t seed, int mode) {
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i + 8 <= v.size(); i += 8) {
        const uint64_t x = mode == 1 ? ~0ull : rng();
        std::memcpy(v.data() + i, &x, 8);
    }
    const size_t bs = ggml_type_size((ggml_type) type);
    for (size_t b = 0; b + bs <= v.size(); b += bs) {
        const uint16_t d = (uint16_t) (0x2800 + (v[b] & 0xff));
        std::memcpy(&v[b], &d, 2);
    }
}

struct Stats {
    double max_abs = 0, max_rel = 0;
    void add(double got, double want) {
        const double a = std::fabs(got - want);
        max_abs = std::max(max_abs, a);
        max_rel = std::max(max_rel, a / std::max(1e-3, std::fabs(want)));
    }
};

// block_q8_K: float d, int8 qs[256], int16 bsums[16]
void dequant_q8_K(const uint8_t* p, float* y, int n) {
    for (int b = 0; b < n / 256; ++b, p += 292) {
        float d;
        std::memcpy(&d, p, 4);
        for (int i = 0; i < 256; ++i) *y++ = d * (float) (int8_t) p[4 + i];
    }
}

// FNV-1a over every output word of every mode, token count and kernel, in the order frozen_rows() computes them
struct Frozen {
    int type;
    uint64_t hash;
};
constexpr Frozen kFrozen[] = {
    {16, 0x5aa6c46c476d9374ull}, {17, 0xe26b83c9c9f6e0beull}, {18, 0x8556519b365713e7ull},
    {21, 0x055866d379808976ull}, {22, 0x0dcbe782e8793820ull}, {23, 0xdb60269c60d1f256ull},
};
constexpr uint64_t kFrozenAlt[] = {
    0xa65fee8082879c41ull, 0x43a3ea42817d6f1eull, 0xeab1bc49e11e13abull,
    0x7cdeeb74013926b6ull, 0x494f6b6e8bd06e40ull, 0xdb60269c60d1f256ull,
};

void fnv(uint64_t& h, const float* p, size_t n) {
    const auto* b = (const unsigned char*) p;
    for (size_t i = 0; i < 4 * n; ++i) h = (h ^ b[i]) * 1099511628211ull;
}

using GuFn = void (*)(int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int);
using DotFn = void (*)(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int);

// One build's rows against the frozen hashes: mode 0 random codes, 1 every code bit set, 2 random codes with saturating
// activations, 3 every code bit clear; 1 to MAXT tokens over all FF rows. Returns the number of failures.
int frozen_rows(const char* build, GuFn gu, DotFn dot, bool print) {
    int bad = 0;
    for (const Frozen& fz : kFrozen) {
        const int type = fz.type;
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(type, 20, H, FF, f, err)) { std::printf("native_fmt(%d): %s\n", type, err.c_str()); return 1; }
        uint64_t h = 1469598103934665603ull;
        size_t tok_diff = 0;
        std::mt19937 rng(11 + (unsigned) type);
        for (int mode = 0; mode < 4; ++mode) {
            std::vector<uint8_t> blob(2 * f.up_off);
            std::mt19937_64 wr(300 + (uint64_t) type * 7 + (uint64_t) mode);
            for (size_t i = 0; i + 8 <= blob.size(); i += 8) {
                const uint64_t x = mode == 1 ? ~0ull : mode == 3 ? 0ull : wr();
                std::memcpy(blob.data() + i, &x, 8);
            }
            const size_t bs = ggml_type_size((ggml_type) type);
            for (size_t b = 0; b + bs <= blob.size(); b += bs) {
                const uint16_t d = (uint16_t) (0x2800 + (wr() & 0xff));
                std::memcpy(&blob[b], &d, 2);
            }
            std::vector<std::vector<uint8_t>> act(MAXT, std::vector<uint8_t>(cpu::kNativeActBytes));
            std::vector<float> x(H);
            for (int t = 0; t < MAXT; ++t) {
                for (auto& v : x) v = mode == 2 ? ((rng() & 1) ? 1.f : -1.f) : (float) ((int) (rng() % 2001) - 1000) / 400.f;
                cpu::native_quant_act(f, x.data(), act[(size_t) t].data());
            }
            std::vector<std::vector<float>> one_ff(MAXT, std::vector<float>(FF)), one_d(MAXT, std::vector<float>(FF));
            for (int t = 0; t < MAXT; ++t) {
                const void* a1[1] = {act[(size_t) t].data()};
                float* f1[1] = {one_ff[(size_t) t].data()};
                float* d1[1] = {one_d[(size_t) t].data()};
                gu(type, blob.data(), f.gu_row, f.up_off, H, a1, 1, f1, 0, FF);
                dot(type, blob.data(), f.gu_row, H, a1, 1, d1, 0, FF);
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
                gu(type, blob.data(), f.gu_row, f.up_off, H, ap, nt, fp, 0, FF);
                dot(type, blob.data(), f.gu_row, H, ap, nt, dp, 0, FF);
                for (int t = 0; t < nt; ++t) {
                    fnv(h, fp[t], FF);
                    fnv(h, dp[t], FF);
                    tok_diff += (size_t) (std::memcmp(fp[t], one_ff[(size_t) t].data(), FF * 4) != 0) +
                                (size_t) (std::memcmp(dp[t], one_d[(size_t) t].data(), FF * 4) != 0);
                }
            }
        }
        const bool ok = h == fz.hash || h == kFrozenAlt[&fz - kFrozen];
        std::printf("  type %2d %s rows: hash %016llx %s, token-count dependence %zu\n", type, build, (unsigned long long) h,
                    ok ? "(frozen)" : "(DIFFERS from the frozen hash)", tok_diff);
        if (print) std::printf("    {%d, 0x%016llxull},\n", type, (unsigned long long) h);
        bad += !ok;
        bad += tok_diff != 0;
    }
    return bad;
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
    if (!cpu::cpu_avx2_ok()) {
        std::printf("iq_avx2_test SKIPPED: this CPU lacks AVX2\n");
        return 0;
    }
    const bool vnni = cpu::cpu_avxvnni_ok();
    const bool avx512 = cpu::cpu_avx512_ok();
    std::printf("iq_avx2_test: %s, AVX-VNNI %s\n", cpu::cpu_name().c_str(), vnni ? "yes" : "no (base build only)");
    int bad = 0, compared = 0;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);

    // ---- gate/up and plain dot rows against the frozen hashes
    bad += frozen_rows("base", cpu::iq256_gu_rows_base, cpu::iq256_rows_base, print);
    if (vnni) bad += frozen_rows("vnni", cpu::iq256_gu_rows_vnni, cpu::iq256_rows_vnni, false);

    // ---- gate/up and plain dot rows (Q8_K activations)
    for (int type : {16, 17, 18, 21, 22, 23}) {
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(type, 20, H, FF, f, err)) { std::printf("native_fmt(%d): %s\n", type, err.c_str()); return 1; }
        const ggml_type_traits* tr = ggml_get_type_traits((ggml_type) type);
        Stats st_base, st_vnni;
        for (int mode = 0; mode < 3; ++mode) {   // random, extreme codes, random weights with saturating activations
            std::vector<uint8_t> blob(2 * f.up_off);
            fill(blob, type, 100 + (uint64_t) type * 7 + (uint64_t) mode, mode == 1 ? 1 : 0);
            std::vector<std::vector<uint8_t>> act(MAXT, std::vector<uint8_t>(cpu::kNativeActBytes));
            std::vector<std::vector<float>> actf(MAXT, std::vector<float>(H));
            std::vector<float> x(H);
            for (int t = 0; t < MAXT; ++t) {
                for (auto& v : x) v = (mode == 2 ? (rng() & 1 ? 1.f : -1.f) : nd(rng));
                cpu::native_quant_act(f, x.data(), act[(size_t) t].data());
                dequant_q8_K(act[(size_t) t].data(), actf[(size_t) t].data(), H);
            }
            for (int nt = 1; nt <= MAXT; ++nt) {
                const void* ap[MAXT];
                for (int t = 0; t < nt; ++t) ap[t] = act[(size_t) t].data();
                std::vector<std::vector<float>> ff_b(nt, std::vector<float>(FF)), ff_v(nt, std::vector<float>(FF)),
                    d_b(nt, std::vector<float>(FF)), d_v(nt, std::vector<float>(FF));
                float *fb[MAXT], *fv[MAXT], *db[MAXT], *dv[MAXT];
                for (int t = 0; t < nt; ++t) { fb[t] = ff_b[(size_t) t].data(); fv[t] = ff_v[(size_t) t].data(); db[t] = d_b[(size_t) t].data(); dv[t] = d_v[(size_t) t].data(); }
                cpu::iq256_gu_rows_base(type, blob.data(), f.gu_row, f.up_off, H, ap, nt, fb, 0, FF);
                cpu::iq256_rows_base(type, blob.data(), f.gu_row, H, ap, nt, db, 0, FF);
                if (vnni) {
                    cpu::iq256_gu_rows_vnni(type, blob.data(), f.gu_row, f.up_off, H, ap, nt, fv, 0, FF);
                    cpu::iq256_rows_vnni(type, blob.data(), f.gu_row, H, ap, nt, dv, 0, FF);
                    for (int t = 0; t < nt; ++t) {
                        ++compared;
                        if (std::memcmp(fb[t], fv[t], FF * 4) || std::memcmp(db[t], dv[t], FF * 4)) {
                            std::printf("MISMATCH type %d nt %d mode %d token %d\n", type, nt, mode, t);
                            ++bad;
                        }
                    }
                }
                if (type == 18 || type == 21 || type == 22) {   // the gathering kernels against the half-at-a-time decode
                    std::vector<std::vector<float>> g0(nt, std::vector<float>(FF)), gm(nt, std::vector<float>(FF)),
                        o0(nt, std::vector<float>(FF)), om(nt, std::vector<float>(FF));
                    float *g0p[MAXT], *gmp[MAXT], *o0p[MAXT], *omp[MAXT];
                    for (int t = 0; t < nt; ++t) {
                        g0p[t] = g0[(size_t) t].data(); gmp[t] = gm[(size_t) t].data();
                        o0p[t] = o0[(size_t) t].data(); omp[t] = om[(size_t) t].data();
                    }
                    cpu::iq256_gu_rows_mode_base(0, type, blob.data(), f.gu_row, f.up_off, H, ap, nt, g0p, 0, FF);
                    cpu::iq256_rows_mode_base(0, type, blob.data(), f.gu_row, H, ap, nt, o0p, 0, FF);
                    for (int v = 0; v < (vnni ? 2 : 1); ++v) {
                        (v ? cpu::iq256_gu_rows_mode_vnni : cpu::iq256_gu_rows_mode_base)(1, type, blob.data(), f.gu_row,
                                                                                        f.up_off, H, ap, nt, gmp, 0, FF);
                        (v ? cpu::iq256_rows_mode_vnni : cpu::iq256_rows_mode_base)(1, type, blob.data(), f.gu_row, H, ap,
                                                                                  nt, omp, 0, FF);
                        for (int t = 0; t < nt; ++t) {
                            ++compared;
                            if (std::memcmp(g0p[t], gmp[t], FF * 4) || std::memcmp(o0p[t], omp[t], FF * 4)) {
                                std::printf("MISMATCH type %d nt %d mode %d token %d: gathered rows (%s) against mode 0\n",
                                            type, nt, mode, t, v ? "vnni" : "base");
                                ++bad;
                            }
                        }
                    }
                }
                // reference on a few rows of the dot output
                std::vector<float> wrow(H);
                for (int r : {0, 1, 97, FF - 1}) {
                    tr->to_float(blob.data() + (size_t) r * f.gu_row, wrow.data(), H);
                    for (int t = 0; t < nt; ++t) {
                        double want = 0;
                        for (int i = 0; i < H; ++i) want += (double) wrow[(size_t) i] * (double) actf[(size_t) t][(size_t) i];
                        st_base.add(db[t][r], want);
                        if (vnni) st_vnni.add(dv[t][r], want);
                    }
                }
            }
        }
        std::printf("  type %2d rows: vs double reference: max abs %.3g rel %.3g (base)%s\n", type, st_base.max_abs, st_base.max_rel,
                    vnni ? (std::string("; vnni ") + std::to_string(st_vnni.max_abs) + " / " + std::to_string(st_vnni.max_rel)).c_str() : "");
        if (st_base.max_rel > 1e-3) { std::printf("REFERENCE ERROR too large for type %d\n", type); ++bad; }
    }

    // ---- IQ4_NL down rows (Q8_0 activations)
    {
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(22, 20, H, FF, f, err)) return 1;
        const ggml_type_traits* tr = ggml_get_type_traits(GGML_TYPE_IQ4_NL);
        const ggml_type_traits* ta = ggml_get_type_traits(GGML_TYPE_Q8_0);
        Stats st;
        for (int mode = 0; mode < 3; ++mode) {
            std::vector<uint8_t> blob(f.d_row * (size_t) H);
            fill(blob, 20, 900 + (uint64_t) mode, mode == 1 ? 1 : 0);
            if (mode == 1)   // nibbles 0x0 and 0xF: the most negative and positive table values
                for (size_t b = 0; b + 18 <= blob.size(); b += 18)
                    for (int i = 2; i < 18; ++i) blob[b + (size_t) i] = (i & 1) ? 0x0F : 0xF0;
            std::vector<std::vector<uint8_t>> hq(MAXT, std::vector<uint8_t>(cpu::kNativeHBytes));
            std::vector<std::vector<float>> hf(MAXT, std::vector<float>(FF));
            std::vector<float> h(FF);
            for (int t = 0; t < MAXT; ++t) {
                for (auto& v : h) v = mode == 2 ? (rng() & 1 ? 1.f : -1.f) : nd(rng);
                cpu::native_quant_h(f, h.data(), hq[(size_t) t].data());
                ta->to_float(hq[(size_t) t].data(), hf[(size_t) t].data(), FF);
            }
            for (int nt = 1; nt <= MAXT; ++nt) {
                const void* hp[MAXT];
                for (int t = 0; t < nt; ++t) hp[t] = hq[(size_t) t].data();
                std::vector<std::vector<float>> ob(nt, std::vector<float>(H)), ov(nt, std::vector<float>(H));
                float *pb[MAXT], *pv[MAXT];
                for (int t = 0; t < nt; ++t) { pb[t] = ob[(size_t) t].data(); pv[t] = ov[(size_t) t].data(); }
                cpu::iq4nl256_down_rows_base(blob.data(), f.d_row, FF, hp, nt, pb, 0, H);
                if (vnni) {
                    cpu::iq4nl256_down_rows_vnni(blob.data(), f.d_row, FF, hp, nt, pv, 0, H);
                    for (int t = 0; t < nt; ++t) {
                        ++compared;
                        if (std::memcmp(pb[t], pv[t], H * 4)) { std::printf("MISMATCH IQ4_NL down nt %d mode %d token %d\n", nt, mode, t); ++bad; }
                    }
                }
                // width invariance: each token alone gives the bits it gets in the group; row ranges of any length
                // and start give the bits of the full range
                for (int v = 0; v < (vnni ? 2 : 1); ++v) {
                    auto fn = v ? cpu::iq4nl256_down_rows_vnni : cpu::iq4nl256_down_rows_base;
                    float* const* full = v ? pv : pb;
                    std::vector<float> one(H, 0.f);
                    for (int t = 0; t < nt; ++t) {
                        float* op[1] = {one.data()};
                        fn(blob.data(), f.d_row, FF, hp + t, 1, op, 0, H);
                        ++compared;
                        if (std::memcmp(op[0], full[t], H * 4)) { std::printf("MISMATCH IQ4_NL down %s token %d alone vs nt %d\n", v ? "vnni" : "base", t, nt); ++bad; }
                    }
                    std::vector<std::vector<float>> part(nt, std::vector<float>(H, 0.f));
                    float* pp[MAXT];
                    for (int t = 0; t < nt; ++t) pp[t] = part[(size_t) t].data();
                    for (int r = 0; r < H;) {   // ranges of 1..13 rows: every pass width and remainder
                        const int r1 = std::min(H, r + 1 + (r * 7 + nt) % 13);
                        fn(blob.data(), f.d_row, FF, hp, nt, pp, r, r1);
                        r = r1;
                    }
                    for (int t = 0; t < nt; ++t) {
                        ++compared;
                        if (std::memcmp(pp[t], full[t], H * 4)) { std::printf("MISMATCH IQ4_NL down %s row ranges nt %d token %d\n", v ? "vnni" : "base", nt, t); ++bad; }
                    }
                }
                std::vector<float> wrow(FF);
                for (int r : {0, 5, 1234, H - 1}) {
                    tr->to_float(blob.data() + (size_t) r * f.d_row, wrow.data(), FF);
                    for (int t = 0; t < nt; ++t) {
                        double want = 0;
                        for (int i = 0; i < FF; ++i) want += (double) wrow[(size_t) i] * (double) hf[(size_t) t][(size_t) i];
                        st.add(pb[t][r], want);
                    }
                }
            }
        }
        std::printf("  IQ4_NL down rows: vs double reference: max abs %.3g rel %.3g\n", st.max_abs, st.max_rel);
        if (st.max_rel > 1e-3) { std::printf("REFERENCE ERROR too large for IQ4_NL down\n"); ++bad; }
    }
    // ---- IQ4_NL down rows, the extreme grid: weight nibbles and activation codes pinned to their largest magnitudes, so
    // the four-wise sums the VNNI build takes in one step are the ones a saturating pair sum would clip first.  Codes
    // -127..127 (what the Q8_0 quantizer writes in a scaled block) give the same bits in both builds; -128 is exact in
    // the VNNI build (checked against the double reference) and wraps in the madd build's sign step, as in ggml's dot.
    if (vnni) {
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(22, 20, H, FF, f, err)) return 1;
        const ggml_type_traits* tr = ggml_get_type_traits(GGML_TYPE_IQ4_NL);
        const ggml_type_traits* ta = ggml_get_type_traits(GGML_TYPE_Q8_0);
        int grid_bad = 0, grid_n = 0;
        double worst128 = 0;
        for (int wmode = 0; wmode < 5; ++wmode) {        // random, all nibbles 0, 15, and both mixed
            std::vector<uint8_t> blob(f.d_row * (size_t) H);
            fill(blob, 20, 1700 + (uint64_t) wmode, 0);
            if (wmode > 0) {
                const uint8_t pat = wmode == 1 ? 0x00 : wmode == 2 ? 0xFF : wmode == 3 ? 0x0F : 0xF0;
                for (size_t b = 0; b + 18 <= blob.size(); b += 18)
                    for (int i = 2; i < 18; ++i) blob[b + (size_t) i] = pat;
            }
            for (int amode = 0; amode < 6; ++amode) {    // random, all 127, all -127, random 127 / -127, all -128, random 127 / -128
                std::vector<std::vector<uint8_t>> hq(MAXT, std::vector<uint8_t>(cpu::kNativeHBytes, 0));
                for (int t = 0; t < MAXT; ++t)
                    for (int b = 0; b < FF / 32; ++b) {   // block_q8_0: fp16 scale, 32 int8 codes
                        uint8_t* blk = hq[(size_t) t].data() + (size_t) b * 34;
                        const uint16_t d = (uint16_t) (0x2800 + t);
                        std::memcpy(blk, &d, 2);
                        for (int i = 0; i < 32; ++i) {
                            int8_t q = 0;
                            switch (amode) {
                                case 0: q = (int8_t) ((int) (rng() % 255) - 127); break;
                                case 1: q = 127; break;
                                case 2: q = -127; break;
                                case 3: q = (rng() & 1) ? 127 : -127; break;
                                case 4: q = -128; break;
                                default: q = (rng() & 1) ? 127 : -128; break;
                            }
                            blk[2 + i] = (uint8_t) q;
                        }
                    }
                for (int nt = 1; nt <= MAXT; ++nt) {
                    const void* hp[MAXT];
                    for (int t = 0; t < nt; ++t) hp[t] = hq[(size_t) t].data();
                    for (auto range : {std::pair<int, int>{0, H}, {1, 200}, {2047, H}}) {
                        std::vector<std::vector<float>> ob(nt, std::vector<float>(H, 0.f)), ov(nt, std::vector<float>(H, 0.f));
                        float *pb[MAXT], *pv[MAXT];
                        for (int t = 0; t < nt; ++t) { pb[t] = ob[(size_t) t].data(); pv[t] = ov[(size_t) t].data(); }
                        cpu::iq4nl256_down_rows_base(blob.data(), f.d_row, FF, hp, nt, pb, range.first, range.second);
                        cpu::iq4nl256_down_rows_vnni(blob.data(), f.d_row, FF, hp, nt, pv, range.first, range.second);
                        if (amode < 4) {
                            for (int t = 0; t < nt; ++t) {
                                ++grid_n;
                                if (std::memcmp(pb[t], pv[t], H * 4)) { ++grid_bad; std::printf("MISMATCH IQ4_NL extreme grid w %d a %d nt %d\n", wmode, amode, nt); }
                            }
                            continue;
                        }
                        // -128: the VNNI rows against the double reference, relative to the sum of the terms' magnitudes
                        std::vector<float> wrow(FF), hf(FF);
                        for (int r : {range.first, (range.first + range.second) / 2, range.second - 1}) {
                            tr->to_float(blob.data() + (size_t) r * f.d_row, wrow.data(), FF);
                            for (int t = 0; t < nt; ++t) {
                                ta->to_float(hq[(size_t) t].data(), hf.data(), FF);
                                double want = 0, mag = 0;
                                for (int i = 0; i < FF; ++i) {
                                    want += (double) wrow[(size_t) i] * (double) hf[(size_t) i];
                                    mag += std::fabs((double) wrow[(size_t) i] * (double) hf[(size_t) i]);
                                }
                                const double e = std::fabs((double) pv[t][r] - want) / std::max(mag, 1e-30);
                                worst128 = std::max(worst128, e);
                                ++grid_n;
                                if (e > 1e-5) { ++grid_bad; std::printf("REFERENCE ERROR IQ4_NL -128 codes w %d a %d nt %d row %d: %.3g\n", wmode, amode, nt, r, e); }
                            }
                        }
                    }
                }
            }
        }
        std::printf("  IQ4_NL down, extreme weights x extreme activations: %d comparisons, %d mismatches; -128 codes (vnni) vs "
                    "double reference: worst %.3g of the terms' magnitude\n", grid_n, grid_bad, worst128);
        compared += grid_n;
        bad += grid_bad;
    }
    // ---- the down activation's Q8_0 codes: the quantizer writes -128 only in a block whose fp16 scale is 0 (a block too
    // small for 127 / amax to be finite), where every product is multiplied by that 0: the builds' different -128
    // products cannot reach an output bit.  Magnitudes at, just under and far from powers of two, both signs at amax.
    {
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(22, 20, H, FF, f, err)) return 1;
        int codes128 = 0, scaled128 = 0;
        std::vector<float> h(FF);
        std::vector<uint8_t> hq(cpu::kNativeHBytes);
        for (int mode = 0; mode < 9; ++mode)
            for (int rep = 0; rep < 64; ++rep) {
                const float scale = mode == 0 ? 1.f : mode == 1 ? std::nextafter(2.f, 0.f) : mode == 2 ? 3e38f
                                  : mode == 3 ? 1e-30f : mode == 4 ? 1e-40f : mode == 5 ? std::ldexp(1.f, -149 + 4 * rep)
                                  : mode == 6 ? 65504.f : mode == 7 ? 1e-7f : std::nextafter(std::ldexp(1.f, rep - 32), 0.f);
                for (int i = 0; i < FF; ++i) {
                    const int k = (int) (rng() % 4);
                    h[(size_t) i] = scale * (k == 0 ? 1.f : k == 1 ? -1.f : (float) ((int) (rng() % 2001) - 1000) / 1000.f);
                }
                cpu::native_quant_h(f, h.data(), hq.data());
                for (int b = 0; b < FF / 32; ++b) {
                    const uint8_t* blk = hq.data() + (size_t) b * 34;
                    uint16_t d;
                    std::memcpy(&d, blk, 2);
                    for (int i = 0; i < 32; ++i)
                        if ((int8_t) blk[2 + i] == -128) {
                            ++codes128;
                            if ((d & 0x7fff) != 0) ++scaled128;
                        }
                }
            }
        std::printf("  Q8_0 down activations: %d codes -128, %d of them in a block with a nonzero scale\n", codes128, scaled128);
        if (scaled128 != 0) { std::printf("QUANTIZER wrote -128 in a block with a nonzero scale\n"); ++bad; }
    }
    // ---- Q2_0 down rows (the pool's ActQ activations): 64-value blocks of 18 bytes, value i in byte i/4 bits 2*(i%4)
    {
        constexpr int NB = FF / 64;
        constexpr size_t ROW = (size_t) NB * 18;
        Stats st, st512;
        int q2_512_diff = 0;
        for (int mode = 0; mode < 3; ++mode) {   // random, all codes 3, random codes with activations at +-127
            std::vector<uint8_t> blob(ROW * (size_t) H);
            std::mt19937_64 wr(2300 + (uint64_t) mode);
            for (auto& b : blob) b = mode == 1 ? 0xFF : (uint8_t) wr();
            for (size_t b = 0; b + 18 <= blob.size(); b += 18) {
                const uint16_t d = (uint16_t) (0x2800 + (blob[b] & 0xff));
                std::memcpy(&blob[b], &d, 2);
            }
            std::vector<cpu::ActQ> a(MAXT);
            std::vector<float> h(FF);
            for (int t = 0; t < MAXT; ++t) {
                for (auto& v : h) v = mode == 2 ? (rng() & 1 ? 1.f : -1.f) : nd(rng);
                cpu::act_quant_q8_1_avx2(h.data(), FF, a[(size_t) t]);
                if (avx512) {   // the AVX-512 quantizer is the same rule
                    cpu::ActQ a512;
                    cpu::act_quant_q8_1(h.data(), FF, a512);
                    ++compared;
                    const cpu::ActQ& a2 = a[(size_t) t];
                    bool same = a512.nchunks == a2.nchunks && !std::memcmp(a512.q, a2.q, FF);
                    for (int c = 0; same && c < a2.nchunks; ++c)
                        same = !std::memcmp(&a512.scale[c], &a2.scale[c], 4) && a512.sum[c] == a2.sum[c];
                    if (!same) {
                        std::printf("MISMATCH act_quant avx512 mode %d token %d\n", mode, t);
                        ++bad;
                    }
                }
            }
            const cpu::ActQ* ap[MAXT];
            for (int t = 0; t < MAXT; ++t) ap[t] = &a[(size_t) t];
            for (int nt = 1; nt <= MAXT; ++nt) {
                std::vector<std::vector<float>> ob(nt, std::vector<float>(H)), ov(nt, std::vector<float>(H));
                float *pb[MAXT], *pv[MAXT];
                for (int t = 0; t < nt; ++t) { pb[t] = ob[(size_t) t].data(); pv[t] = ov[(size_t) t].data(); }
                cpu::q2_0_gguf_rows_multi_avx2_base(blob.data(), ROW, NB, ap, nt, pb, 0, H);
                if (avx512) {   // the AVX-512 rows give the same bits
                    std::vector<std::vector<float>> oa(nt, std::vector<float>(H));
                    float* pa[MAXT];
                    for (int t = 0; t < nt; ++t) pa[t] = oa[(size_t) t].data();
                    cpu::q2_0_gguf_rows_multi(blob.data(), ROW, NB, ap, nt, pa, 0, H);
                    for (int t = 0; t < nt; ++t) {
                        ++compared;
                        if (std::memcmp(pa[t], pb[t], H * 4)) ++q2_512_diff;
                        for (int r = 0; r < H; ++r) st512.add(pa[t][r], pb[t][r]);
                    }
                }
                if (vnni) {
                    cpu::q2_0_gguf_rows_multi_avx2_vnni(blob.data(), ROW, NB, ap, nt, pv, 0, H);
                    for (int t = 0; t < nt; ++t) {
                        ++compared;
                        if (std::memcmp(pb[t], pv[t], H * 4)) { std::printf("MISMATCH Q2_0 down nt %d mode %d token %d\n", nt, mode, t); ++bad; }
                    }
                }
                for (int v = 0; v < (vnni ? 2 : 1); ++v) {
                    auto fn = v ? cpu::q2_0_gguf_rows_multi_avx2_vnni : cpu::q2_0_gguf_rows_multi_avx2_base;
                    float* const* full = v ? pv : pb;
                    std::vector<float> one(H, 0.f);
                    for (int t = 0; t < nt; ++t) {
                        float* op[1] = {one.data()};
                        fn(blob.data(), ROW, NB, ap + t, 1, op, 0, H);
                        ++compared;
                        if (std::memcmp(op[0], full[t], H * 4)) { std::printf("MISMATCH Q2_0 down %s token %d alone vs nt %d\n", v ? "vnni" : "base", t, nt); ++bad; }
                    }
                    std::vector<std::vector<float>> part(nt, std::vector<float>(H, 0.f));
                    float* pp[MAXT];
                    for (int t = 0; t < nt; ++t) pp[t] = part[(size_t) t].data();
                    for (int r = 0; r < H;) {
                        const int r1 = std::min(H, r + 1 + (r * 7 + nt) % 13);
                        fn(blob.data(), ROW, NB, ap, nt, pp, r, r1);
                        r = r1;
                    }
                    for (int t = 0; t < nt; ++t) {
                        ++compared;
                        if (std::memcmp(pp[t], full[t], H * 4)) { std::printf("MISMATCH Q2_0 down %s row ranges nt %d token %d\n", v ? "vnni" : "base", nt, t); ++bad; }
                    }
                }
                for (int r : {0, 5, 1234, H - 1}) {   // (code - 1) * d_w * q * scale, in double
                    const uint8_t* row = blob.data() + (size_t) r * ROW;
                    for (int t = 0; t < nt; ++t) {
                        double want = 0;
                        for (int b = 0; b < NB; ++b) {
                            uint16_t dh;
                            std::memcpy(&dh, row + b * 18, 2);
                            const double dw = ggml_fp16_to_fp32(dh);
                            for (int i = 0; i < 64; ++i) {
                                const int code = (row[b * 18 + 2 + i / 4] >> (2 * (i % 4))) & 3;
                                want += dw * (code - 1) * (double) a[(size_t) t].q[b * 64 + i] * (double) a[(size_t) t].scale[(b * 64 + i) / 32];
                            }
                        }
                        st.add(pb[t][r], want);
                    }
                }
            }
        }
        std::printf("  Q2_0 down rows: vs double reference: max abs %.3g rel %.3g\n", st.max_abs, st.max_rel);
        if (st.max_rel > 1e-3) { std::printf("REFERENCE ERROR too large for Q2_0 down\n"); ++bad; }
        if (avx512) {
            std::printf("  Q2_0 down rows: avx512 vs avx2: %d tokens differ, max abs %.3g rel %.3g\n", q2_512_diff, st512.max_abs, st512.max_rel);
            if (st512.max_rel > 1e-3) { std::printf("AVX-512 Q2_0 down rows too far from AVX2\n"); ++bad; }
        }
    }
    // ---- the 32-value activation rows (--exp cpu_act32=1): AVX2 and AVX-VNNI against the scalar rows, bit for
    // bit, 1 to 8 tokens, every row split, width invariance, and a double reference.
    {
        int a32_compared = 0, a32_bad = 0;
        for (int type : {18, 22, 23}) {
            cpu::NativeFmt f;
            std::string err;
            if (!cpu::native_fmt(type, 20, H, FF, f, err)) { std::printf("native_fmt(%d): %s\n", type, err.c_str()); return 1; }
            const ggml_type_traits* tr = ggml_get_type_traits((ggml_type) type);
            std::vector<uint8_t> blob(2 * f.up_off);
            fill(blob, type, 500 + (uint64_t) type, 0);
            const size_t abytes = (size_t) (H / 256) * sizeof(cpu::block_q8_32);
            std::vector<std::vector<uint8_t>> act(MAXT, std::vector<uint8_t>(abytes));
            std::vector<std::vector<double>> xd(MAXT, std::vector<double>((size_t) H));
            std::vector<float> x(H);
            for (int t = 0; t < MAXT; ++t) {
                for (auto& v : x) v = nd(rng);
                if (t == 3)   // outliers widen the 32-value scales
                    for (int k = 0; k < 4; ++k) x[(size_t) (rng() % (unsigned) H)] *= 30.f;
                cpu::quantize_q8_32(x.data(), act[(size_t) t].data(), H);
                const auto* blk = (const cpu::block_q8_32*) act[(size_t) t].data();
                for (int b = 0; b < H / 256; ++b)
                    for (int g = 0; g < 8; ++g) {
                        const double d = blk[b].d[g];
                        for (int k = 0; k < 32; ++k)
                            xd[(size_t) t][(size_t) (b * 256 + g * 32 + k)] = d * (double) blk[b].qs[g * 32 + k];
                    }
            }
            Stats st;
            for (int nt = 1; nt <= MAXT; ++nt) {
                const void* ap[MAXT];
                for (int t = 0; t < nt; ++t) ap[t] = act[(size_t) t].data();
                std::vector<std::vector<float>> fb(nt, std::vector<float>(FF)), fv(nt, std::vector<float>(FF)),
                    fs(nt, std::vector<float>(FF));
                float *pb[MAXT], *pv[MAXT], *ps[MAXT];
                for (int t = 0; t < nt; ++t) {
                    pb[t] = fb[(size_t) t].data(); pv[t] = fv[(size_t) t].data(); ps[t] = fs[(size_t) t].data();
                }
                cpu::iq32_gu_rows_base(type, blob.data(), f.gu_row, f.up_off, H, ap, nt, pb, 0, FF);
                if (vnni) cpu::iq32_gu_rows_vnni(type, blob.data(), f.gu_row, f.up_off, H, ap, nt, pv, 0, FF);
                cpu::iq32_gu_rows_scalar(type, blob.data(), f.gu_row, f.up_off, H, ap, nt, ps, 0, FF);
                for (int t = 0; t < nt; ++t) {
                    ++a32_compared;
                    if (std::memcmp(fb[(size_t) t].data(), fs[(size_t) t].data(), FF * 4)) {
                        std::printf("MISMATCH act32 type %d nt %d base vs scalar token %d\n", type, nt, t);
                        ++a32_bad;
                    }
                    if (vnni) {
                        ++a32_compared;
                        if (std::memcmp(fv[(size_t) t].data(), fs[(size_t) t].data(), FF * 4)) {
                            std::printf("MISMATCH act32 type %d nt %d vnni vs scalar token %d\n", type, nt, t);
                            ++a32_bad;
                        }
                    }
                }
                // width invariance: each token alone gives its rows of the nt-token call
                for (int v = 0; v < (vnni ? 3 : 2); ++v) {
                    const float* const* full = v == 0 ? (const float* const*) pb : v == 1 ? (const float* const*) pv : (const float* const*) ps;
                    auto fn = v == 0 ? cpu::iq32_gu_rows_base : v == 1 ? cpu::iq32_gu_rows_vnni : cpu::iq32_gu_rows_scalar;
                    if (v == 1 && !vnni) continue;
                    for (int t = 0; t < nt; ++t) {
                        std::vector<float> one(FF, 0.f);
                        float* op[1] = {one.data()};
                        const void* a1[1] = {ap[t]};
                        fn(type, blob.data(), f.gu_row, f.up_off, H, a1, 1, op, 0, FF);
                        ++a32_compared;
                        if (std::memcmp(one.data(), full[t], FF * 4)) {
                            std::printf("MISMATCH act32 type %d %s token %d alone vs nt %d\n", type,
                                        v == 0 ? "base" : v == 1 ? "vnni" : "scalar", t, nt);
                            ++a32_bad;
                        }
                    }
                    // row splits of 1..13 rows, every range covered
                    std::vector<std::vector<float>> part(nt, std::vector<float>(FF, -1.2345e30f));
                    float* pp[MAXT];
                    for (int t = 0; t < nt; ++t) pp[t] = part[(size_t) t].data();
                    for (int r = 0; r < FF;) {
                        const int r1 = std::min(FF, r + 1 + (r * 7 + nt) % 13);
                        fn(type, blob.data(), f.gu_row, f.up_off, H, ap, nt, pp, r, r1);
                        r = r1;
                    }
                    for (int t = 0; t < nt; ++t) {
                        ++a32_compared;
                        if (std::memcmp(part[(size_t) t].data(), full[t], FF * 4)) {
                            std::printf("MISMATCH act32 type %d %s row ranges nt %d token %d\n", type,
                                        v == 0 ? "base" : v == 1 ? "vnni" : "scalar", nt, t);
                            ++a32_bad;
                        }
                    }
                }
                if (nt <= 2) {   // double reference on a few rows
                    std::vector<float> wg(H), wu(H);
                    for (int r : {0, 97, FF - 1}) {
                        tr->to_float(blob.data() + (size_t) r * f.gu_row, wg.data(), H);
                        tr->to_float(blob.data() + f.up_off + (size_t) r * f.gu_row, wu.data(), H);
                        for (int t = 0; t < nt; ++t) {
                            double g = 0, u = 0;
                            for (int i = 0; i < H; ++i) {
                                g += (double) wg[(size_t) i] * xd[(size_t) t][(size_t) i];
                                u += (double) wu[(size_t) i] * xd[(size_t) t][(size_t) i];
                            }
                            const double want = (g / (1.0 + std::exp(-g))) * u;
                            st.add(fb[(size_t) t][(size_t) r], want);
                            st.add(fs[(size_t) t][(size_t) r], want);
                        }
                    }
                }
            }
            if (st.max_rel > 1e-4) {
                std::printf("REFERENCE ERROR act32 type %d: max rel %.3g\n", type, st.max_rel);
                ++a32_bad;
            }
            std::printf("  act32 type %2d gate/up: vs double reference max abs %.3g rel %.3g\n", type, st.max_abs, st.max_rel);
        }
        std::printf("  act32 rows: %d comparisons, %d mismatches\n", a32_compared, a32_bad);
        compared += a32_compared;
        bad += a32_bad;
    }
    // ---- the 32-value quantizers (--exp cpu_act32=1): AVX2 bit-exact with scalar, exact halves and neighbors
    {
        int q_compared = 0, q_bad = 0;
        std::vector<float> x(H);
        std::vector<uint8_t> a32s((size_t) (H / 256) * sizeof(cpu::block_q8_32)), a32v(a32s.size());
        std::vector<uint8_t> q80s((size_t) (H / 32) * 34), q80v(q80s.size());
        cpu::ActQ aqs, aqv;
        auto check_vec = [&](const char* tag, bool direct_ref) {
            cpu::quantize_q8_32(x.data(), a32s.data(), H);
            cpu::quantize_q8_32_avx2(x.data(), a32v.data(), H);
            ++q_compared;
            if (std::memcmp(a32s.data(), a32v.data(), a32s.size()) != 0) {
                std::printf("MISMATCH q8_32 quantizer %s\n", tag);
                ++q_bad;
            }
            if (direct_ref) {
                const auto* bs = (const cpu::block_q8_32*) a32s.data();
                for (int b = 0; b < H / 256; ++b)
                    for (int g = 0; g < 8; ++g) {
                        const float* xb = x.data() + b * 256 + g * 32;
                        float amax = 0.f;
                        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(xb[i]));
                        float d = amax / 127.0f;
                        if (std::fabs(d) > 65504.f) d = std::copysign(65504.f, d);
                        const float dref = ggml_fp16_to_fp32(ggml_fp32_to_fp16(d));
                        if (std::memcmp(&bs[b].d[g], &dref, 4) != 0) { std::printf("Q8_32 scale mismatch %s\n", tag); ++q_bad; }
                        for (int i = 0; i < 32; ++i) {
                            float q = 0.f;
                            if (amax != 0.f) {
                                if (d == 0.f) q = xb[i] > 0.f ? 127.f : xb[i] < 0.f ? -127.f : 0.f;
                                else {
                                    q = std::roundf(xb[i] / d);
                                    if (q > 127.f) q = 127.f;
                                    if (q < -127.f) q = -127.f;
                                }
                            }
                            if (bs[b].qs[g * 32 + i] != (int8_t) q) {
                                std::printf("Q8_32 code mismatch %s\n", tag);
                                ++q_bad;
                                break;
                            }
                        }
                    }
            }
            cpu::quantize_q8_0_gpu(x.data(), q80s.data(), H);
            cpu::quantize_q8_0_gpu_avx2(x.data(), q80v.data(), H);
            ++q_compared;
            if (std::memcmp(q80s.data(), q80v.data(), q80s.size()) != 0) {
                std::printf("MISMATCH q8_0 GPU quantizer %s\n", tag);
                ++q_bad;
            }
            cpu::act_quant_actq_gpu(x.data(), H, aqs);
            cpu::act_quant_actq_gpu_avx2(x.data(), H, aqv);
            ++q_compared;
            const bool same = aqs.nchunks == aqv.nchunks && std::memcmp(aqs.q, aqv.q, H) == 0 &&
                              std::memcmp(aqs.scale, aqv.scale, sizeof(float) * aqs.nchunks) == 0 &&
                              std::memcmp(aqs.sum, aqv.sum, sizeof(int32_t) * aqs.nchunks) == 0 &&
                              std::memcmp(aqs.hx, aqv.hx, sizeof(float) * aqs.nchunks) == 0;
            if (!same) {
                std::printf("MISMATCH ActQ quantizer %s\n", tag);
                ++q_bad;
            }
        };
        for (int mode = 0; mode < 3; ++mode) {
            for (auto& v : x) v = nd(rng);
            if (mode == 1)
                for (int k = 0; k < 8; ++k) x[(size_t) (rng() % H)] *= 30.f;
            if (mode == 2) {
                std::student_t_distribution<float> td3(3.0f);
                for (auto& v : x) v = td3(rng);
            }
            check_vec(mode == 0 ? "normal" : mode == 1 ? "outlier" : "heavy", true);
        }
        for (float amax : {127.f, 254.f, 381.f}) {
            const float d = amax / 127.f;
            std::fill(x.begin(), x.end(), 0.f);
            x[0] = amax;
            for (int i = 1; i < H; ++i) {
                const int k = (i % 254) - 127;
                float v = ((float) k + 0.5f) * d;
                if (i % 7 == 0) v = std::nextafter(v, 0.f);
                if (i % 7 == 1) v = std::nextafter(v, std::copysign(1e9f, v));
                if (std::fabs(v) > amax) v = std::copysign(amax, v);
                x[(size_t) i] = v;
            }
            check_vec("halves", true);
        }
        for (int rep = 0; rep < 64; ++rep) {
            const float amax = std::exp2((float) (rep % 20) - 5.f) * (1.f + (float) (rep % 7) * 0.13f);
            const float d = amax / 127.f;
            for (auto& v : x) v = nd(rng) * amax * 0.1f;
            x[0] = amax;
            for (int i = 1; i < 64; ++i) {
                const int k = (i % 20) - 10;
                float v = ((float) k + 0.5f) * d;
                if (i % 3 == 0) v = std::nextafter(v, 0.f);
                if (i % 3 == 1) v = std::nextafter(v, std::copysign(1e9f, v));
                x[(size_t) (rng() % H)] = v;
            }
            check_vec("near-half", false);
        }
        std::fill(x.begin(), x.end(), 0.f);
        check_vec("zero", true);
        std::fill(x.begin(), x.end(), 0.f);
        x[0] = 1e-44f;
        x[1] = -1e-44f;
        check_vec("underflow", true);
        std::printf("  quantizers: %d comparisons, %d mismatches\n", q_compared, q_bad);
        compared += q_compared;
        bad += q_bad;
    }

    // ---- Q6_K rows against block_q8_32: AVX2/VNNI vs scalar, width and row splits, double reference
    {
        constexpr int QH = 2048, QFF = 512;
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(14, 14, QH, QFF, f, err)) { std::printf("native_fmt Q6_K: %s\n", err.c_str()); return 1; }
        std::vector<uint8_t> blob(f.bytes);
        auto fill_q6k = [](uint8_t* p, size_t bytes, uint64_t seed) {
            std::mt19937_64 r(seed);
            for (size_t i = 0; i + 8 <= bytes; i += 8) { const uint64_t v = r(); std::memcpy(p + i, &v, 8); }
            for (size_t i = (bytes / 8) * 8; i < bytes; ++i) p[i] = (uint8_t) r();
            for (size_t b = 0; b + 210 <= bytes; b += 210) {
                const uint16_t d = (uint16_t) (0x0400 + (r() & 0xff));
                std::memcpy(p + b + 208, &d, 2);
            }
        };
        fill_q6k(blob.data(), 2 * f.up_off, 901);
        fill_q6k(blob.data() + f.down_off, f.bytes - f.down_off, 902);
        const ggml_type_traits* tr = ggml_get_type_traits(GGML_TYPE_Q6_K);
        const size_t abytes = (size_t) (QH / 256) * sizeof(cpu::block_q8_32);
        std::vector<std::vector<uint8_t>> act(MAXT, std::vector<uint8_t>(abytes));
        std::vector<std::vector<double>> xd(MAXT, std::vector<double>((size_t) QH));
        std::vector<float> x(QH);
        for (int t = 0; t < MAXT; ++t) {
            for (auto& v : x) v = nd(rng);
            if (t == 3)
                for (int k = 0; k < 4; ++k) x[(size_t) (rng() % QH)] *= 30.f;
            cpu::quantize_q8_32(x.data(), act[(size_t) t].data(), QH);
            const auto* blk = (const cpu::block_q8_32*) act[(size_t) t].data();
            for (int b = 0; b < QH / 256; ++b)
                for (int g = 0; g < 8; ++g)
                    for (int k = 0; k < 32; ++k)
                        xd[(size_t) t][(size_t) (b * 256 + g * 32 + k)] =
                            (double) blk[b].d[g] * (double) blk[b].qs[g * 32 + k];
        }
        int qk_compared = 0, qk_bad = 0;
        Stats st_gu, st_dn;
        for (int nt = 1; nt <= MAXT; ++nt) {
            const void* ap[MAXT];
            for (int t = 0; t < nt; ++t) ap[t] = act[(size_t) t].data();
            std::vector<std::vector<float>> fb(nt, std::vector<float>(QFF)), fv(nt, std::vector<float>(QFF)),
                fs(nt, std::vector<float>(QFF));
            float *pb[MAXT], *pv[MAXT], *ps[MAXT];
            for (int t = 0; t < nt; ++t) {
                pb[t] = fb[(size_t) t].data();
                pv[t] = fv[(size_t) t].data();
                ps[t] = fs[(size_t) t].data();
            }
            cpu::q6k32_gu_rows_base(blob.data(), f.gu_row, f.up_off, QH, ap, nt, pb, 0, QFF);
            if (vnni) cpu::q6k32_gu_rows_vnni(blob.data(), f.gu_row, f.up_off, QH, ap, nt, pv, 0, QFF);
            cpu::q6k_gu_rows_scalar(blob.data(), f.gu_row, f.up_off, QH, ap, nt, ps, 0, QFF);
            for (int t = 0; t < nt; ++t) {
                ++qk_compared;
                if (std::memcmp(fb[(size_t) t].data(), fs[(size_t) t].data(), QFF * 4)) {
                    std::printf("MISMATCH Q6_K gu base vs scalar nt %d token %d\n", nt, t);
                    ++qk_bad;
                }
                if (vnni) {
                    ++qk_compared;
                    if (std::memcmp(fv[(size_t) t].data(), fs[(size_t) t].data(), QFF * 4)) {
                        std::printf("MISMATCH Q6_K gu vnni vs scalar nt %d token %d\n", nt, t);
                        ++qk_bad;
                    }
                }
            }
            for (int v = 0; v < (vnni ? 3 : 2); ++v) {
                if (v == 1 && !vnni) continue;
                auto fn = v == 0 ? cpu::q6k32_gu_rows_base : v == 1 ? cpu::q6k32_gu_rows_vnni : cpu::q6k_gu_rows_scalar;
                const float* const* full = v == 0 ? (const float* const*) pb : v == 1 ? (const float* const*) pv : (const float* const*) ps;
                for (int t = 0; t < nt; ++t) {
                    std::vector<float> one(QFF, 0.f);
                    float* op[1] = {one.data()};
                    const void* a1[1] = {ap[t]};
                    fn(blob.data(), f.gu_row, f.up_off, QH, a1, 1, op, 0, QFF);
                    ++qk_compared;
                    if (std::memcmp(one.data(), full[t], QFF * 4)) {
                        std::printf("MISMATCH Q6_K gu %s token %d alone vs nt %d\n", v == 0 ? "base" : v == 1 ? "vnni" : "scalar", t, nt);
                        ++qk_bad;
                    }
                }
                std::vector<std::vector<float>> part(nt, std::vector<float>(QFF, -1.2345e30f));
                float* pp[MAXT];
                for (int t = 0; t < nt; ++t) pp[t] = part[(size_t) t].data();
                for (int r = 0; r < QFF;) {
                    const int r1 = std::min(QFF, r + 1 + (r * 7 + nt) % 13);
                    fn(blob.data(), f.gu_row, f.up_off, QH, ap, nt, pp, r, r1);
                    r = r1;
                }
                for (int t = 0; t < nt; ++t) {
                    ++qk_compared;
                    if (std::memcmp(part[(size_t) t].data(), full[t], QFF * 4)) {
                        std::printf("MISMATCH Q6_K gu %s row ranges nt %d token %d\n", v == 0 ? "base" : v == 1 ? "vnni" : "scalar", nt, t);
                        ++qk_bad;
                    }
                }
            }
            std::vector<std::vector<float>> ob(nt, std::vector<float>(QH)), ov(nt, std::vector<float>(QH)),
                os(nt, std::vector<float>(QH));
            float *opb[MAXT], *opv[MAXT], *ops[MAXT];
            for (int t = 0; t < nt; ++t) {
                opb[t] = ob[(size_t) t].data();
                opv[t] = ov[(size_t) t].data();
                ops[t] = os[(size_t) t].data();
            }
            const uint8_t* dw = blob.data() + f.down_off;
            cpu::q6k32_rows_base(dw, f.d_row, QFF, ap, nt, opb, 0, QH);
            if (vnni) cpu::q6k32_rows_vnni(dw, f.d_row, QFF, ap, nt, opv, 0, QH);
            cpu::q6k_rows_scalar(dw, f.d_row, QFF, ap, nt, ops, 0, QH);
            for (int t = 0; t < nt; ++t) {
                ++qk_compared;
                if (std::memcmp(ob[(size_t) t].data(), os[(size_t) t].data(), QH * 4)) {
                    std::printf("MISMATCH Q6_K down base vs scalar nt %d token %d\n", nt, t);
                    ++qk_bad;
                }
                if (vnni) {
                    ++qk_compared;
                    if (std::memcmp(ov[(size_t) t].data(), os[(size_t) t].data(), QH * 4)) {
                        std::printf("MISMATCH Q6_K down vnni vs scalar nt %d token %d\n", nt, t);
                        ++qk_bad;
                    }
                }
            }
            for (int v = 0; v < (vnni ? 3 : 2); ++v) {
                if (v == 1 && !vnni) continue;
                auto fn = v == 0 ? cpu::q6k32_rows_base : v == 1 ? cpu::q6k32_rows_vnni : cpu::q6k_rows_scalar;
                const float* const* full = v == 0 ? (const float* const*) opb : v == 1 ? (const float* const*) opv : (const float* const*) ops;
                for (int t = 0; t < nt; ++t) {
                    std::vector<float> one(QH, 0.f);
                    float* op[1] = {one.data()};
                    const void* a1[1] = {ap[t]};
                    fn(dw, f.d_row, QFF, a1, 1, op, 0, QH);
                    ++qk_compared;
                    if (std::memcmp(one.data(), full[t], QH * 4)) {
                        std::printf("MISMATCH Q6_K down %s token %d alone vs nt %d\n", v == 0 ? "base" : v == 1 ? "vnni" : "scalar", t, nt);
                        ++qk_bad;
                    }
                }
                std::vector<std::vector<float>> part(nt, std::vector<float>(QH, -1.2345e30f));
                float* pp[MAXT];
                for (int t = 0; t < nt; ++t) pp[t] = part[(size_t) t].data();
                for (int r = 0; r < QH;) {
                    const int r1 = std::min(QH, r + 1 + (r * 7 + nt) % 13);
                    fn(dw, f.d_row, QFF, ap, nt, pp, r, r1);
                    r = r1;
                }
                for (int t = 0; t < nt; ++t) {
                    ++qk_compared;
                    if (std::memcmp(part[(size_t) t].data(), full[t], QH * 4)) {
                        std::printf("MISMATCH Q6_K down %s row ranges nt %d token %d\n", v == 0 ? "base" : v == 1 ? "vnni" : "scalar", nt, t);
                        ++qk_bad;
                    }
                }
            }
            if (nt <= 2) {
                std::vector<float> wg(QH), wu(QH), wd(QFF);
                for (int r : {0, 97, QFF - 1}) {
                    tr->to_float(blob.data() + (size_t) r * f.gu_row, wg.data(), QH);
                    tr->to_float(blob.data() + f.up_off + (size_t) r * f.gu_row, wu.data(), QH);
                    for (int t = 0; t < nt; ++t) {
                        double g = 0, u = 0;
                        for (int i = 0; i < QH; ++i) {
                            g += (double) wg[(size_t) i] * xd[(size_t) t][(size_t) i];
                            u += (double) wu[(size_t) i] * xd[(size_t) t][(size_t) i];
                        }
                        const double want = (g / (1.0 + std::exp(-g))) * u;
                        st_gu.add(fb[(size_t) t][(size_t) r], want);
                        st_gu.add(fs[(size_t) t][(size_t) r], want);
                    }
                }
                for (int r : {0, 97, QH - 1}) {
                    tr->to_float(dw + (size_t) r * f.d_row, wd.data(), QFF);
                    for (int t = 0; t < nt; ++t) {
                        double want = 0;
                        for (int i = 0; i < QFF; ++i) want += (double) wd[(size_t) i] * xd[(size_t) t][(size_t) i];
                        st_dn.add(ob[(size_t) t][(size_t) r], want);
                        st_dn.add(os[(size_t) t][(size_t) r], want);
                    }
                }
            }
        }
        if (st_gu.max_rel > 1e-4) { std::printf("REFERENCE ERROR Q6_K gu: max rel %.3g\n", st_gu.max_rel); ++qk_bad; }
        if (st_dn.max_rel > 1e-4) { std::printf("REFERENCE ERROR Q6_K down: max rel %.3g\n", st_dn.max_rel); ++qk_bad; }
        std::printf("  Q6_K rows: %d comparisons, %d mismatches; vs double reference gu rel %.3g, down rel %.3g\n",
                    qk_compared, qk_bad, st_gu.max_rel, st_dn.max_rel);
        compared += qk_compared;
        bad += qk_bad;
    }
    std::printf("iq_avx2_test: %d base/vnni and gathered-row comparisons, %d failures\n", compared, bad);

    if (bench) {   // 200 gate/up rows (the pool's task) per call, the arena far larger than the caches
        for (int type : {22, 18, 21}) {
            cpu::NativeFmt f;
            std::string err;
            cpu::native_fmt(type, 20, H, FF, f, err);
            std::vector<uint8_t> blob(2 * f.up_off);
            fill(blob, type, 5, 0);
            std::vector<uint8_t> act(cpu::kNativeActBytes);
            std::vector<float> x(H);
            for (auto& v : x) v = nd(rng);
            cpu::native_quant_act(f, x.data(), act.data());
            for (int nt : {1, 2, 4}) {
                const void* ap[MAXT];
                for (int t = 0; t < nt; ++t) ap[t] = act.data();
                std::vector<std::vector<float>> ff(nt, std::vector<float>(FF));
                float* fp[MAXT];
                for (int t = 0; t < nt; ++t) fp[t] = ff[(size_t) t].data();
                for (int v = 0; v < (vnni ? 2 : 1); ++v)
                    for (int m = 0; m <= 1; ++m) {
                        auto fn = v ? cpu::iq256_gu_rows_mode_vnni : cpu::iq256_gu_rows_mode_base;
                        const int reps = 400;
                        const double t0 = now_ms();
                        for (int r = 0; r < reps; ++r) fn(m, type, blob.data(), f.gu_row, f.up_off, H, ap, nt, fp, 0, 200);
                        const double ms = now_ms() - t0;
                        std::printf("  type %2d nt %d %s mode %d: %.2f GB/s (in cache, one thread)\n", type, nt,
                                    v ? "vnni" : "base", m, (double) reps * 400.0 * (double) f.gu_row / (ms * 1e6));
                    }
            }
        }
    }
    if (bench) {   // one expert's down rows (2560) per call, one thread, the expert in cache
        cpu::NativeFmt f;
        std::string err;
        cpu::native_fmt(22, 20, H, FF, f, err);
        std::vector<uint8_t> blob(f.d_row * (size_t) H), q2blob((size_t) FF / 64 * 18 * H);
        fill(blob, 20, 6, 0);
        std::mt19937_64 wr(7);
        for (auto& b : q2blob) b = (uint8_t) wr();
        for (size_t b = 0; b + 18 <= q2blob.size(); b += 18) { const uint16_t d = 0x2800; std::memcpy(&q2blob[b], &d, 2); }
        std::vector<uint8_t> hq(cpu::kNativeHBytes);
        cpu::ActQ a;
        std::vector<float> h(FF);
        for (auto& v : h) v = nd(rng);
        cpu::native_quant_h(f, h.data(), hq.data());
        cpu::act_quant_q8_1_avx2(h.data(), FF, a);
        for (int nt : {1, 2, 4}) {
            const void* hp[MAXT];
            const cpu::ActQ* ap[MAXT];
            for (int t = 0; t < nt; ++t) { hp[t] = hq.data(); ap[t] = &a; }
            std::vector<std::vector<float>> o(nt, std::vector<float>(H));
            float* op[MAXT];
            for (int t = 0; t < nt; ++t) op[t] = o[(size_t) t].data();
            for (int v = 0; v < (vnni ? 2 : 1); ++v) {
                auto fi = v ? cpu::iq4nl256_down_rows_vnni : cpu::iq4nl256_down_rows_base;
                auto fq = v ? cpu::q2_0_gguf_rows_multi_avx2_vnni : cpu::q2_0_gguf_rows_multi_avx2_base;
                const int reps = 200;
                for (int r = 0; r < 5; ++r) fi(blob.data(), f.d_row, FF, hp, nt, op, 0, H);
                double t0 = now_ms();
                for (int r = 0; r < reps; ++r) fi(blob.data(), f.d_row, FF, hp, nt, op, 0, H);
                const double ui = (now_ms() - t0) * 1e3 / reps;
                for (int r = 0; r < 5; ++r) fq(q2blob.data(), (size_t) FF / 64 * 18, FF / 64, ap, nt, op, 0, H);
                t0 = now_ms();
                for (int r = 0; r < reps; ++r) fq(q2blob.data(), (size_t) FF / 64 * 18, FF / 64, ap, nt, op, 0, H);
                const double uq = (now_ms() - t0) * 1e3 / reps;
                std::printf("  down nt %d %s: IQ4_NL %.1f us (%.2f GB/s), Q2_0 %.1f us (%.2f GB/s) per expert (in cache, one thread)\n",
                            nt, v ? "vnni" : "base", ui, (double) blob.size() / ui / 1e3, uq, (double) q2blob.size() / uq / 1e3);
            }
        }
    }
    return bad == 0 ? 0 : 1;
}
