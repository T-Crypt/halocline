// tests/models/mistral5/mxfp4_decoder_test.cpp - CPU checks for the packed MXFP4 pair decoder the mxfp4 kernels use.
//
// The decoder is `e2m1x2_f32` in include/halo/kernels/narrow_bf16.cuh: `e2m1x2_permute` with the eight magnitudes' bf16
// patterns, each half widened to f32 by a shift.  This program models the `prmt.b32` instruction on the host and runs the
// header's instruction sequence through that model.  It checks, for every one of the 256 packed bytes, that the pair the
// decoder returns is the pair the kernels' previous scalar decoder returned, bit for bit; that it equals the f16 route's
// bits (`e2m1x8_bf16x2_via_f16`, same header); and that dot products built from it match a double-precision CPU
// dequantize and accumulate (CONTRIBUTING.md "What every change must include", item 1) on the w1 and w2 strides of a real
// 3342336-byte expert blob.  The UE8M0 scale bytes 0 and 255 are covered, signed zero included.
//
// What a host run cannot check is the real kernel's output bits: that is the GPU gate listed in
// branches/halo-mistral/MXFP4-UNPACK.md.
#include "models/mistral5/kernels/mxfp_scale.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
float from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ---- the decoders

/// the scalar decoder the mxfp4 kernels used before (e2m1 in src/models/mistral5/kernels/mxfp4.cu at 20d1888)
float e2m1_scalar(uint8_t v) {
    const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float x = mag[v & 7u];
    return (v & 8u) ? -x : x;
}

/// the same eight magnitudes in double, for the reference
double e2m1_double(uint8_t v) {
    const double mag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double x = mag[v & 7u];
    return (v & 8u) ? -x : x;
}

/// host model of PTX `prmt.b32`: source byte j is byte j of a for j < 4 and byte j-4 of b for j >= 4 (byte 0 is the LOW
/// byte of the word); selector nibble j picks output byte j, values 0..7 select a source byte and 8..15 replicate that
/// byte's sign bit into all eight bits of the output byte
uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint8_t src[8];
    for (int j = 0; j < 4; ++j) src[j] = (uint8_t) (a >> (8 * j));
    for (int j = 0; j < 4; ++j) src[4 + j] = (uint8_t) (b >> (8 * j));
    uint32_t out = 0;
    for (int j = 0; j < 4; ++j) {
        const uint32_t s = (sel >> (4 * j)) & 0xfu;
        const uint8_t byte = src[s & 7u];
        const uint32_t v = (s & 8u) ? ((byte & 0x80u) ? 0xffu : 0u) : byte;
        out |= v << (8 * j);
    }
    return out;
}

/// e2m1x2_permute in include/halo/kernels/narrow_bf16.cuh, through the model above
uint32_t e2m1x2_permute_host(uint32_t w, int i, uint32_t hi_0, uint32_t hi_1, uint32_t lo_0, uint32_t lo_1) {
    const uint32_t b = (w >> (8 * i)) & 0xffu;
    const uint32_t sel = (b & 0x7u) | ((b & 0x70u) << 4);
    const uint32_t h = prmt_b32(hi_0, hi_1, sel << 4);
    const uint32_t l = prmt_b32(lo_0, lo_1, sel);
    return h | l | ((b & 0x08u) << 12) | ((b & 0x80u) << 24);
}

/// the pair decoder: e2m1x2_f32 in include/halo/kernels/narrow_bf16.cuh, with that header's table words
void e2m1x2_f32_host(uint8_t c, float& lo, float& hi) {
    const uint32_t p = e2m1x2_permute_host(c, 0, 0x3f3f3f00u, 0x40404040u, 0xc0800000u, 0xc0804000u);
    lo = from_bits(p << 16);
    hi = from_bits(p & 0xffff0000u);
}

/// one f16 half widened through f32 to bf16 bits, as f16x2_bf16x2 does; exact for the E2M1 patterns, which are zero or
/// normal f16 (their f32's low 16 bits are zero, so the bf16 is the f32's top half).  0xffffffff means "subnormal", which
/// no E2M1 pattern is: the comparison against the scalar decoder's values below rejects it.
uint32_t f16_to_bf16_bits(uint16_t h) {
    if ((h & 0x7fffu) == 0) return h;   // +-0
    if ((h & 0x7c00u) == 0) return 0xffffffffu;
    const uint32_t f = ((uint32_t) (h & 0x8000u) << 16) | (((uint32_t) ((h >> 10) & 0x1fu) + 112u) << 23) |
                       ((uint32_t) (h & 0x3ffu) << 13);
    return f >> 16;
}

/// e2m1x8_bf16x2_via_f16's bf16x2 word for one byte: the f16 magnitude tables, then each half through f32 to bf16
uint32_t e2m1x2_bf16x2_via_f16_host(uint8_t c) {
    const uint32_t f = e2m1x2_permute_host(c, 0, 0x3e3c3800u, 0x46444240u, 0u, 0u);
    return f16_to_bf16_bits((uint16_t) f) | (f16_to_bf16_bits((uint16_t) (f >> 16)) << 16);
}

using halo::models::mistral5::kernels::group_scale;
double group_scale_f64(uint8_t b) { return std::ldexp(1.0, (int) b - 127); }

// ---- the error table

struct Err {
    double abs_max = 0.0;
    double rel_ref_max = 0.0;    // against the magnitude of the reference sum: large when the terms cancel
    double rel_terms_max = 0.0;  // against the sum of the |terms|: independent of cancellation
    int cases = 0;
    int nonfinite = 0;   // the float result was inf or NaN, so only the bit-for-bit comparison says anything
    int zero_ref = 0;    // the reference sum cancelled to zero, so rel(sum) has no denominator

    void add(float got, double ref, double terms) {
        ++cases;
        if (!std::isfinite(got)) {
            ++nonfinite;
            return;
        }
        const double err = std::fabs((double) got - ref);
        abs_max = std::max(abs_max, err);
        if (std::fabs(ref) >= 1e-300)
            rel_ref_max = std::max(rel_ref_max, err / std::fabs(ref));
        else
            ++zero_ref;
        if (terms > 0.0) rel_terms_max = std::max(rel_terms_max, err / terms);
    }
    void print(const std::string& what) const {
        std::printf("     %-56s cases %6d  max abs %10.4g  max rel(sum) %10.3g  max rel(terms) %10.3g  inf/nan %5d  "
                    "zero-ref %5d\n",
                    what.c_str(), cases, abs_max, rel_ref_max, rel_terms_max, nonfinite, zero_ref);
    }
};

// ---- the blob geometry, as src/models/mistral5/kernels/mxfp4.cu lays it out

constexpr int kBlobBytes = 3342336;   // model.cpp:93, one expert blob
constexpr int kW1Bytes = 4096 * 384, kW1Scales = 4096 * 24;
constexpr int kW2Bytes = 768 * 2048, kW2Scales = 768 * 128;
constexpr int kW2Off = kW1Bytes + kW1Scales;
constexpr int kW2ScalesOff = kW2Off + kW2Bytes;

struct Rng {
    uint32_t s = 0x5bf03d17u;
    uint32_t next() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    }
    uint8_t code() { return (uint8_t) next(); }
    uint8_t scale() { return (uint8_t) (118 + next() % 19u); }   // 2^-9 .. 2^9, the range a real blob's rows sit in
    float act() { return ((int) (next() % 257u) - 128) * 0.0078125f; }   // [-1,1] in exact binary steps
};

/// one warp row of the kernels' inner loop: lane l owns bytes l, l+32, ... (384 for w1, 2048 for w2) and the warp adds
/// the partials with warp_sum's __shfl_down_sync tree.  `pair` selects the new decoder or the scalar one.  lanes[0..31]
/// get the per-lane partials, which is the lane ownership and the accumulation order this check is about.
float dot_row(const uint8_t* codes, const uint8_t* scales, int nbytes, const float* x, bool pair, float* lanes) {
    for (int lane = 0; lane < 32; ++lane) {
        float acc = 0.f;
        for (int b = lane; b < nbytes; b += 32) {
            const uint8_t c = codes[b];
            const float sc = group_scale(scales[b >> 4]);
            float lo, hi;
            if (pair) {
                e2m1x2_f32_host(c, lo, hi);
            } else {
                lo = e2m1_scalar((uint8_t) (c & 15u));
                hi = e2m1_scalar((uint8_t) (c >> 4));
            }
            acc += sc * (lo * x[2 * b] + hi * x[2 * b + 1]);
        }
        lanes[lane] = acc;
    }
    for (int off = 16; off > 0; off >>= 1)
        for (int l = 0; l < off; ++l) lanes[l] += lanes[l + off];
    return lanes[0];
}

/// the same row in double: dequantize every code, then accumulate (the plain CPU reference)
double dot_row_ref(const uint8_t* codes, const uint8_t* scales, int nbytes, const float* x, double* terms) {
    double sum = 0.0, abs_sum = 0.0;
    for (int b = 0; b < nbytes; ++b) {
        const uint8_t c = codes[b];
        const double t = group_scale_f64(scales[b >> 4]) *
                         (e2m1_double((uint8_t) (c & 15u)) * x[2 * b] + e2m1_double((uint8_t) (c >> 4)) * x[2 * b + 1]);
        sum += t;
        abs_sum += std::fabs(t);
    }
    *terms = abs_sum;
    return sum;
}

/// w1_kernel's epilogue: the clamped relu^2 with its two BF16 rounding points (16*tanh(x/16), then the square)
float clamped_relu2(float acc) {
    const float cl = 16.f * std::tanh(acc / 16.f);
    const float cb = halo::kernels::f32_from_bf16(halo::kernels::bf16_from_f32(cl));
    const float r0 = cb > 0.f ? cb : 0.f;
    const float sq = r0 * r0;
    return halo::kernels::f32_from_bf16(halo::kernels::bf16_from_f32(sq));
}

}  // namespace

int main() {
    // ---- the prmt model, against byte selections written out by hand from the instruction's definition
    check(prmt_b32(0x44332211u, 0x88776655u, 0x3210u) == 0x44332211u, "prmt: selector 0x3210 passes a through");
    check(prmt_b32(0x44332211u, 0x88776655u, 0x7654u) == 0x88776655u, "prmt: selector 0x7654 passes b through");
    check(prmt_b32(0x44332211u, 0x88776655u, 0x0000u) == 0x11111111u, "prmt: one source byte copied to all four");
    check(prmt_b32(0x00000080u, 0u, 0x8888u) == 0xffffffffu, "prmt: selector nibble 8 replicates a set sign bit");
    check(prmt_b32(0x0000007fu, 0u, 0x8888u) == 0u, "prmt: selector nibble 8 replicates a clear sign bit");

    // ---- the pair decoder against the values it must produce, written out for all 16 codes
    {
        const uint32_t want[16] = {0x00000000u, 0x3f000000u, 0x3f800000u, 0x3fc00000u, 0x40000000u, 0x40400000u,
                                   0x40800000u, 0x40c00000u, 0x80000000u, 0xbf000000u, 0xbf800000u, 0xbfc00000u,
                                   0xc0000000u, 0xc0400000u, 0xc0800000u, 0xc0c00000u};
        bool ok = true;
        for (int n = 0; n < 16; ++n) {
            float lo, hi;
            e2m1x2_f32_host((uint8_t) n, lo, hi);   // the low nibble is the code, the high nibble is code 0
            if (bits(lo) != want[n] || bits(hi) != 0u) ok = false;
        }
        check(ok, "pair decoder returns the 16 E2M1 values' f32 bits exactly");
        float lo, hi;
        e2m1x2_f32_host(0x08, lo, hi);   // code 8 is -0 in the low half
        check(bits(lo) == 0x80000000u && std::signbit(lo), "pair decoder keeps signed zero in the low half");
        e2m1x2_f32_host(0x80, lo, hi);   // and in the high half
        check(bits(hi) == 0x80000000u && std::signbit(hi), "pair decoder keeps signed zero in the high half");
    }

    // ---- all 256 packed bytes: against the scalar decoder the kernels used, and against the f16 route's bits
    {
        int diff_scalar = 0, diff_f16 = 0;
        for (int c = 0; c < 256; ++c) {
            const uint8_t cbyte = (uint8_t) c;
            float lo, hi;
            e2m1x2_f32_host(cbyte, lo, hi);
            if (bits(lo) != bits(e2m1_scalar((uint8_t) (c & 15))) || bits(hi) != bits(e2m1_scalar((uint8_t) (c >> 4))))
                ++diff_scalar;
            const uint32_t w = e2m1x2_bf16x2_via_f16_host(cbyte);
            if (((w & 0xffffu) << 16) != bits(lo) || (w & 0xffff0000u) != bits(hi)) ++diff_f16;
        }
        check(diff_scalar == 0, "all 256 packed bytes: pair decoder == scalar decoder, bit for bit");
        check(diff_f16 == 0, "all 256 packed bytes: pair decoder == e2m1x8_bf16x2_via_f16's halves, bit for bit");
    }

    bool exact = true;
    for (int b = 0; b < 256; ++b)
        exact &= bits(group_scale((uint8_t) b)) == bits(std::ldexp(1.0f, b - 127));
    check(exact, "all UE8M0 scales match ldexp bitwise");
    check(bits(group_scale((uint8_t) 0)) == 0x00400000u, "UE8M0 scale byte 0 gives 2^-127, the subnormal below the normals");
    check(bits(group_scale((uint8_t) 1)) == 0x00800000u, "UE8M0 scale byte 1 gives 2^-126, the smallest normal");
    check(group_scale((uint8_t) 126) == 0.5f && group_scale((uint8_t) 127) == 1.0f && group_scale((uint8_t) 128) == 2.0f,
          "UE8M0 scale bytes 126, 127, 128 give 0.5, 1 and 2");
    check(bits(group_scale((uint8_t) 254)) == 0x7f000000u, "UE8M0 scale byte 254 gives 2^127, the largest float");
    check(std::isinf(group_scale((uint8_t) 255)), "UE8M0 scale byte 255 overflows the float path to +inf, as before");

    // ---- every packed byte at every UE8M0 scale byte and six activation pairs: one term, new decoder against the
    // scalar decoder bit for bit, and against the double reference.  The scale arithmetic is unchanged, so any
    // difference between the two float results could only come from the decoder.
    {
        const float xs[6][2] = {{1.f, 1.f}, {0.5f, -3.25f}, {-2.5f, 0.75f}, {0.f, 4.f}, {0.1f, 0.3f},
                                {-1.f / 3.f, 2.f / 7.f}};   // the last two are not exact in f32: their terms do round
        int diff = 0;
        Err all, mid, edges;
        for (int sb = 0; sb < 256; ++sb) {
            const uint8_t sbyte = (uint8_t) sb;
            const bool mid_range = sb >= 20 && sb <= 230;   // 2^-107 .. 2^103: no overflow or underflow in a term
            const bool edge = sb == 0 || sb == 1 || sb == 126 || sb == 127 || sb == 128 || sb == 254 || sb == 255;
            for (int c = 0; c < 256; ++c)
                for (int xi = 0; xi < 6; ++xi) {
                    const uint8_t cbyte = (uint8_t) c;
                    const float sc = group_scale(sbyte);
                    float lo, hi;
                    e2m1x2_f32_host(cbyte, lo, hi);
                    const float slo = e2m1_scalar((uint8_t) (c & 15));
                    const float shi = e2m1_scalar((uint8_t) (c >> 4));
                    const float got = sc * (lo * xs[xi][0] + hi * xs[xi][1]);
                    const float old = sc * (slo * xs[xi][0] + shi * xs[xi][1]);
                    if (bits(got) != bits(old)) ++diff;
                    const double s64 = group_scale_f64(sbyte);
                    const double l64 = e2m1_double((uint8_t) (c & 15)), h64 = e2m1_double((uint8_t) (c >> 4));
                    all.add(got, s64 * (l64 * xs[xi][0] + h64 * xs[xi][1]),
                            std::fabs(s64 * l64 * xs[xi][0]) + std::fabs(s64 * h64 * xs[xi][1]));
                    if (mid_range) mid.add(got, s64 * (l64 * xs[xi][0] + h64 * xs[xi][1]),
                                           std::fabs(s64 * l64 * xs[xi][0]) + std::fabs(s64 * h64 * xs[xi][1]));
                    if (edge) edges.add(got, s64 * (l64 * xs[xi][0] + h64 * xs[xi][1]),
                                        std::fabs(s64 * l64 * xs[xi][0]) + std::fabs(s64 * h64 * xs[xi][1]));
                }
        }
        check(diff == 0, "every packed byte at every scale byte, six activation pairs: one term, bit for bit");
        std::printf("     max rel(sum) grows where the two terms cancel; max rel(terms) is the conditioning-independent "
                    "one\n");
        all.print("one term vs double (all 256 scale bytes)");
        mid.print("one term vs double (scale bytes 20..230, no term overflow)");
        edges.print("one term vs double (scale bytes 0,1,126,127,128,254,255)");
    }

    // ---- real expert shapes: one 3342336-byte blob with the w1 and w2 section strides, small representative matrices of
    // rows, one warp row each: per-lane partials, the warp sum and w1's epilogue, new against scalar, and the warp sum
    // against the double reference.
    check(kW2ScalesOff + kW2Scales == kBlobBytes,
          "w1 + w2 sections fill the 3342336-byte blob exactly: " + std::to_string(kW2ScalesOff + kW2Scales));
    {
        Rng rng;
        std::vector<uint8_t> blob((size_t) kBlobBytes);
        for (int i = 0; i < kW1Bytes; ++i) blob[(size_t) i] = rng.code();
        for (int i = 0; i < kW1Scales; ++i) blob[(size_t) kW1Bytes + (size_t) i] = rng.scale();
        for (int i = 0; i < kW2Bytes; ++i) blob[(size_t) kW2Off + (size_t) i] = rng.code();
        for (int i = 0; i < kW2Scales; ++i) blob[(size_t) kW2ScalesOff + (size_t) i] = rng.scale();

        float lanes_new[32], lanes_old[32];
        // the activations are not exact binary fractions everywhere, so the float dot products do round
        std::vector<float> x((size_t) 4096);
        for (int i = 0; i < 4096; ++i) x[(size_t) i] = (i % 5 == 0) ? 0.1f * (float) (i % 23) : rng.act();

        // w1: rows of 384 bytes (768 codes) over the 768-wide latent row; eight rows, spread over the row range
        Err w1_err;
        int w1_lane_diff = 0, w1_total_diff = 0, w1_epi_diff = 0;
        for (int k = 0; k < 8; ++k) {
            const int r = k * 511 + 3;   // rows 3, 514, ... 3580: every scale group of a row is hit somewhere
            const uint8_t* codes = blob.data() + (size_t) r * 384;
            const uint8_t* scales = blob.data() + (size_t) kW1Bytes + (size_t) r * 24;
            const float got_new = dot_row(codes, scales, 384, x.data(), true, lanes_new);
            const float got_old = dot_row(codes, scales, 384, x.data(), false, lanes_old);
            for (int l = 0; l < 32; ++l)
                if (bits(lanes_new[l]) != bits(lanes_old[l])) ++w1_lane_diff;
            if (bits(got_new) != bits(got_old)) ++w1_total_diff;
            if (bits(clamped_relu2(got_new)) != bits(clamped_relu2(got_old))) ++w1_epi_diff;
            double terms = 0.0;
            const double ref = dot_row_ref(codes, scales, 384, x.data(), &terms);
            check(std::isfinite(got_new) && std::isfinite(ref) && std::isfinite(terms),
                  "w1 ordinary row and double reference are finite");
            w1_err.add(got_new, ref, terms);
        }
        check(w1_lane_diff == 0 && w1_total_diff == 0,
              "w1 rows (384-byte codes, 24-byte scales): 32 lane partials and the warp sum bit for bit");
        check(w1_epi_diff == 0, "w1 rows: the clamped relu^2 and its two BF16 rounding points see identical inputs");
        w1_err.print("w1 warp sum vs double (8 rows x 384 bytes, real strides)");
        check(w1_err.rel_terms_max < 1e-5, "w1 warp sum: relative error against the sum of |terms| under 1e-5");

        // w2: rows of 2048 bytes (4096 codes) over the 4096-wide hidden row; eight rows
        Err w2_err;
        int w2_lane_diff = 0, w2_total_diff = 0;
        for (int k = 0; k < 8; ++k) {
            const int row = k * 97 + 5;
            const uint8_t* codes = blob.data() + (size_t) kW2Off + (size_t) row * 2048;
            const uint8_t* scales = blob.data() + (size_t) kW2ScalesOff + (size_t) row * 128;
            const float got_new = dot_row(codes, scales, 2048, x.data(), true, lanes_new);
            const float got_old = dot_row(codes, scales, 2048, x.data(), false, lanes_old);
            for (int l = 0; l < 32; ++l)
                if (bits(lanes_new[l]) != bits(lanes_old[l])) ++w2_lane_diff;
            if (bits(got_new) != bits(got_old)) ++w2_total_diff;
            double terms = 0.0;
            const double ref = dot_row_ref(codes, scales, 2048, x.data(), &terms);
            check(std::isfinite(got_new) && std::isfinite(ref) && std::isfinite(terms),
                  "w2 ordinary row and double reference are finite");
            w2_err.add(got_new, ref, terms);
        }
        check(w2_lane_diff == 0 && w2_total_diff == 0,
              "w2 rows (2048-byte codes, 128-byte scales): 32 lane partials and the warp sum bit for bit");
        w2_err.print("w2 warp sum vs double (8 rows x 2048 bytes, real strides)");
        check(w2_err.rel_terms_max < 1e-5, "w2 warp sum: relative error against the sum of |terms| under 1e-5");

        // one real w1 row through the two scale edge bytes, term by term, over the lane ownership it has in the kernel
        {
            const uint8_t* codes = blob.data();
            int edge_diff = 0, edge_nonfinite = 0;
            for (int lane = 0; lane < 32; ++lane)
                for (int b = lane; b < 384; b += 32)
                    for (int sb = 0; sb < 2; ++sb) {   // scale bytes 0 and 255
                        const uint8_t c = codes[b];
                        const float sc = group_scale((uint8_t) (sb * 255));
                        float lo, hi;
                        e2m1x2_f32_host(c, lo, hi);
                        const float got = sc * (lo * x[2 * b] + hi * x[2 * b + 1]);
                        const float old = sc * (e2m1_scalar((uint8_t) (c & 15)) * x[2 * b] +
                                                e2m1_scalar((uint8_t) (c >> 4)) * x[2 * b + 1]);
                        if (bits(got) != bits(old)) ++edge_diff;
                        if (!std::isfinite(got)) ++edge_nonfinite;
                    }
            check(edge_diff == 0, "w1 row at UE8M0 scale bytes 0 and 255: every term bit for bit, 2^-127 and +inf included");
            std::printf("     of those %d terms, %d are not finite (scale byte 255 makes the scale +inf)\n", 384 * 2,
                        edge_nonfinite);
        }
    }

    std::printf("%s: %d failures\n", failures ? "FAIL" : "OK", failures);
    return failures ? 1 : 0;
}
