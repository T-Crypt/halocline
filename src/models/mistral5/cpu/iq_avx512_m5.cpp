// src/kernels/cpu/iq_avx512.cpp - the i-quant expert rows in 512-bit lanes, several tokens at once.
//
// Each token shares the decoded weights, sign mask and scales. A masked subtract applies the signs to Q8_K,
// `maddubs` forms pairs and `dpwssd` accumulates the scaled products. The arithmetic is ggml's: integer sums
// per block, times d_x * d_y * the format's constant - only the order of the float additions differs.
//
// IQ1_S (19) has an exact kernel, every token bit for bit ggml's single-token dot; so have IQ2_XXS, IQ2_XS and IQ1_M
// (29), for limited-SwiGLU layers, whose output stays ggml's.  They too decode a block once for up to four tokens.
// Multi-token formats: IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22).
//
// Both XXS formats unpack 32 sign indices at once. IQ3 and paired IQ2_S rows decode 64 grid indices with VBMI.
#include "halo/models/mistral5/iq_avx512_m5.hpp"
#include "halo/artifact/dequant.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "halo/ggml/ggml_common.h"
#include "halo/platform/compiler.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace halo::mistral5::cpu {
namespace {

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
inline uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint64_t u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// the index of the lowest set bit of a nonzero mask: the compiler's own scan
inline int lowest_bit(unsigned m) { return platform::ctz32(m); }

// software prefetch distance in bytes: the rows are streamed from DRAM, so ask for them a few blocks ahead
constexpr int prefetch_ahead = 2048;

// ksigns_iq2xs[i] for eight 7-bit sign indices at once: the table is i | parity(i) << 7.  `x` holds the indices back to
// back (index l in bits 7l..7l+6); byte l of the result is sign byte l, as the table lookups place it.
inline uint64_t ksigns8(uint64_t x) {
    const uint64_t s = _pdep_u64(x, 0x7F7F7F7F7F7F7F7Full);
    uint64_t p = s ^ (s >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    return s | ((p & 0x0101010101010101ull) << 7);
}

// lanes 0-7 -> s0, 8-15 -> s1, 16-23 -> s2, 24-31 -> s3 (int16 lanes of a maddubs result: two values each)
inline __m512i scales4_packed(uint64_t packed) {
    const __m512i idx = _mm512_set_epi16(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1,
                                         0, 0, 0, 0, 0, 0, 0, 0);
    return _mm512_permutexvar_epi16(idx, _mm512_set1_epi64((long long) packed));
}

inline __m512i odd_scales(uint16_t nibbles) {
    return scales4_packed(_pdep_u64(nibbles, 0x001e001e001e001eull) | 0x0001000100010001ull);
}

struct XxsSigns {
    __m256i signs, scales;
    void load_signs(__m256i aux) {
        scales = _mm256_or_si256(_mm256_set1_epi32(1), _mm256_slli_epi32(_mm256_srli_epi32(aux, 28), 1));
        // Each word starts four sign indices at bits 0, 7, 14 and 21. The permute ignores bit 7.
        const __m256i shift = _mm256_set1_epi64x(0x352e2720150e0700LL);
        const __m512i k = _mm512_castsi256_si512(_mm256_multishift_epi64_epi8(shift, aux));
        signs = _mm512_castsi512_si256(_mm512_permutex2var_epi8(_mm512_loadu_si512(ksigns_iq2xs), k,
                                                               _mm512_loadu_si512(ksigns_iq2xs + 64)));
    }
    void decode_signs(int j, __mmask64& m, __m512i& sc) const {
        m = _cvtu64_mask64(u64((const uint8_t*) &signs + 8 * j));
        const __m512i idx = _mm512_mask_set1_epi16(_mm512_set1_epi16(4 * j), 0xffff0000u, 4 * j + 2);
        sc = _mm512_permutexvar_epi16(idx, _mm512_castsi256_si512(scales));
    }
};

// ---- per format: 64 values (chunk j of a 256-value block) -> grid magnitudes, sign mask, scales
template <int TY> struct Fmt;

template <> struct Fmt<16> : XxsSigns {   // IQ2_XXS: d, eight pairs of grid and sign words
    static constexpr int bytes = 66;
    static constexpr float K = 0.125f;
    void load(const uint8_t* b) {
        const __m512i pairs = _mm512_loadu_si512(b + 2);
        load_signs(_mm512_cvtepi64_epi32(_mm512_srli_epi64(pairs, 32)));
    }
    void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) const {
        const uint8_t* q = b + 2 + 16 * j;
        const uint32_t a0 = u32(q), b0 = u32(q + 8);
        g = _mm512_set_epi64((long long) iq2xxs_grid[b0 >> 24], (long long) iq2xxs_grid[(b0 >> 16) & 255],
                             (long long) iq2xxs_grid[(b0 >> 8) & 255], (long long) iq2xxs_grid[b0 & 255],
                             (long long) iq2xxs_grid[a0 >> 24], (long long) iq2xxs_grid[(a0 >> 16) & 255],
                             (long long) iq2xxs_grid[(a0 >> 8) & 255], (long long) iq2xxs_grid[a0 & 255]);
        decode_signs(j, m, sc);
    }
};

template <> struct Fmt<17> {   // IQ2_XS: d, qs[32] u16 (9-bit grid index + 7-bit sign index), scales[8]
    static constexpr int bytes = 74;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        uint16_t v[8];
        std::memcpy(v, q, 16);
        g = _mm512_set_epi64((long long) iq2xs_grid[v[7] & 511], (long long) iq2xs_grid[v[6] & 511],
                             (long long) iq2xs_grid[v[5] & 511], (long long) iq2xs_grid[v[4] & 511],
                             (long long) iq2xs_grid[v[3] & 511], (long long) iq2xs_grid[v[2] & 511],
                             (long long) iq2xs_grid[v[1] & 511], (long long) iq2xs_grid[v[0] & 511]);
        // the top 7 bits of each u16 are its sign index
        const uint64_t s = ksigns8(_pext_u64(u64(q), 0xFE00FE00FE00FE00ull) | (_pext_u64(u64(q + 8), 0xFE00FE00FE00FE00ull) << 28));
        m = _cvtu64_mask64(s);
        sc = odd_scales(u16(b + 66 + 2 * j));
    }
};

template <> struct Fmt<22> {   // IQ2_S: d, qs[64] (32 grid bytes, 32 sign bytes), qh[8], scales[8]
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    static void decode_signs(const uint8_t* b, int j, __mmask64& m, __m512i& sc) {
        m = _cvtu64_mask64(u64(b + 34 + 8 * j));
        sc = odd_scales(u16(b + 74 + 2 * j));
    }
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* qs = b + 2 + 8 * j;
        const uint64_t high = _pdep_u64(u16(b + 66 + 2 * j), 0x0303030303030303ull);
        const __m128i lo = _mm_loadl_epi64((const __m128i*) qs);
        const __m256i idx = _mm256_cvtepu16_epi32(_mm_unpacklo_epi8(lo, _mm_cvtsi64_si128(high)));
        g = _mm512_i32gather_epi64(idx, (const void*) iq2s_grid, 8);
        decode_signs(b, j, m, sc);
    }
};

template <size_t N, size_t Planes>
struct alignas(64) GridTable {
    uint8_t plane[Planes][N]{};

    consteval explicit GridTable(const uint64_t (&grid)[N]) {
        static_assert(N == 1024 && Planes == 2);
        // IQ2_S has three magnitudes. Two masks select the exceptions to the default value 8.
        for (size_t i = 0; i < N; ++i)
            for (int j = 0; j < 8; ++j) {
                const uint8_t v = (uint8_t) (grid[i] >> (8 * j));
                if (v == 25) plane[0][i] |= 1u << j;
                else if (v == 43) plane[1][i] |= 1u << j;
                else if (v != 8) std::abort();
            }
    }

    consteval explicit GridTable(const uint32_t (&grid)[N]) {
        static_assert((N == 512 && Planes == 2) || (N == 256 && Planes == 4));
        for (size_t i = 0; i < N; ++i) {
            const uint32_t v = grid[i];
            if constexpr (N == 512) {
                if (v & 0xf0f0f0f0u) std::abort();  // The two magnitudes in each byte must fit without truncation.
                plane[0][i] = (uint8_t) (v | (v >> 12));
                plane[1][i] = (uint8_t) ((v >> 8) | (v >> 20));
            } else {
                for (int j = 0; j < 4; ++j) plane[j][i] = (uint8_t) (v >> (8 * j));
            }
        }
    }

    __m512i lookup(int p, __m512i idx, int base) const {
        const auto* table = plane[p] + base;
        const __m512i lo = _mm512_permutex2var_epi8(_mm512_load_si512(table), idx, _mm512_load_si512(table + 64));
        const __m512i hi = _mm512_permutex2var_epi8(_mm512_load_si512(table + 128), idx, _mm512_load_si512(table + 192));
        return _mm512_mask_blend_epi8(_mm512_movepi8_mask(idx), lo, hi);
    }
};

constexpr GridTable<256, 4> iq3xxs_table(iq3xxs_grid);
constexpr GridTable<512, 2> iq3s_table(iq3s_grid);
constexpr GridTable<1024, 2> iq2s_table(iq2s_grid);

struct Iq2Pair {
    __m512i mid, high;
    void load(const uint8_t* a, const uint8_t* b) {
        const auto idx = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) (a + 2))),
                                            _mm256_loadu_si256((const __m256i*) (b + 2)), 1);
        const uint64_t x = u64(a + 66), y = u64(b + 66);
        auto bits = [&](uint64_t mask) { return _pext_u64(x, mask) | (_pext_u64(y, mask) << 32); };
        const __mmask64 bit8 = bits(0x5555555555555555ull), bit9 = bits(0xaaaaaaaaaaaaaaaaull);
        auto get = [&](int p) {
            const auto lo = _mm512_mask_blend_epi8(bit8, iq2s_table.lookup(p, idx, 0), iq2s_table.lookup(p, idx, 256));
            const auto hi = _mm512_mask_blend_epi8(bit8, iq2s_table.lookup(p, idx, 512), iq2s_table.lookup(p, idx, 768));
            return _mm512_mask_blend_epi8(bit9, lo, hi);
        };
        mid = get(0);
        high = get(1);
    }
    __m512i grid(int row, int j) const {
        const int off = 32 * row + 8 * j;
        const __mmask64 m = u64((const uint8_t*) &mid + off), h = u64((const uint8_t*) &high + off);
        const auto base = _mm512_set1_epi8(8);
        const auto g = _mm512_mask_add_epi8(base, m, base, _mm512_set1_epi8(17));
        return _mm512_mask_add_epi8(g, h, base, _mm512_set1_epi8(35));
    }
};

struct Iq3Block {
    __m512i grid[4];

    // Move consecutive groups of four indices into separate 128-bit lanes before the lane-local unpacks.
    static __m512i transpose(__m512i v) {
        return _mm512_permutexvar_epi32(_mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15), v);
    }
    void interleave(__m512i a, __m512i b, __m512i c, __m512i d) {
        const __m512i ab0 = _mm512_unpacklo_epi8(a, b), ab1 = _mm512_unpackhi_epi8(a, b);
        const __m512i cd0 = _mm512_unpacklo_epi8(c, d), cd1 = _mm512_unpackhi_epi8(c, d);
        grid[0] = _mm512_unpacklo_epi16(ab0, cd0);
        grid[1] = _mm512_unpackhi_epi16(ab0, cd0);
        grid[2] = _mm512_unpacklo_epi16(ab1, cd1);
        grid[3] = _mm512_unpackhi_epi16(ab1, cd1);
    }
};

template <> struct Fmt<18> : Iq3Block, XxsSigns {   // IQ3_XXS: d, qs[64] grid bytes, eight sign words
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    void load(const uint8_t* b) {
        load_signs(_mm256_loadu_si256((const __m256i*) (b + 66)));
        const __m512i idx = transpose(_mm512_loadu_si512(b + 2));
        interleave(iq3xxs_table.lookup(0, idx, 0), iq3xxs_table.lookup(1, idx, 0),
                   iq3xxs_table.lookup(2, idx, 0), iq3xxs_table.lookup(3, idx, 0));
    }
    void decode(const uint8_t*, int j, __m512i& g, __mmask64& m, __m512i& sc) const {
        g = grid[j];
        decode_signs(j, m, sc);
    }
};

template <> struct Fmt<21> : Iq3Block {   // IQ3_S: d, qs[64], qh[8], signs[32], scales[4]
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    __m128i scales;
    void load(const uint8_t* b) {
        scales = _mm_cvtsi64_si128(_pdep_u64(u32(b + 106), 0x1e1e1e1e1e1e1e1eull) | 0x0101010101010101ull);
        const __m512i idx = _mm512_loadu_si512(b + 2);
        const __mmask64 high = _cvtu64_mask64(u64(b + 66));
        auto pair = [&](int p) {
            return transpose(_mm512_mask_blend_epi8(high, iq3s_table.lookup(p, idx, 0), iq3s_table.lookup(p, idx, 256)));
        };
        const __m512i ac = pair(0), bd = pair(1), low = _mm512_set1_epi8(15);
        for (int i = 0; i < 2; ++i) {
            const auto packed = i ? _mm512_unpackhi_epi8(ac, bd) : _mm512_unpacklo_epi8(ac, bd);
            const auto ab = _mm512_and_si512(packed, low);
            const auto cd = _mm512_and_si512(_mm512_srli_epi16(packed, 4), low);
            grid[2 * i] = _mm512_unpacklo_epi16(ab, cd);
            grid[2 * i + 1] = _mm512_unpackhi_epi16(ab, cd);
        }
    }
    void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) const {
        g = grid[j];
        m = _cvtu64_mask64(u64(b + 74 + 8 * j));
        const __m512i idx = _mm512_mask_set1_epi16(_mm512_set1_epi16(2 * j), 0xffff0000u, 2 * j + 1);
        sc = _mm512_permutexvar_epi16(idx, _mm512_castsi256_si512(_mm256_cvtepu8_epi16(scales)));
    }
};


// ---- IQ1_S (19), NT tokens: per token ggml's AVX2 dot with the 64-value steps widened to 512 bits.  The integer sums
// are exact and folded to ggml's eight int32 lanes, and each token's float accumulation keeps ggml's order, so every
// token's result is bit for bit ggml's single-token dot.  The block is decoded once for all NT tokens.
inline float hsum8(__m256 x) {
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

template <int NT>
inline void iq1s_row_dot(const uint8_t* row, int nb, const block_q8_K* const* y, float* res) {
    // lane i of the 32 grid indices of a block takes its high bits from qh word i/4, shifted by 3 * (i % 4)
    const __m512i rep = _mm512_set_epi16(7, 7, 7, 7, 6, 6, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1,
                                         0, 0, 0, 0);
    const __m512i sh = _mm512_set1_epi64(0x0009000600030000LL);
    const __m512i c0 = _mm512_set_epi16(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i ones = _mm512_set1_epi16(1);
    __m256 accum[NT];
    float accum1[NT];
    for (int t = 0; t < NT; ++t) {
        accum[t] = _mm256_setzero_ps();
        accum1[t] = 0;
    }
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = row + (size_t) i * sizeof(block_iq1_s);
        _mm_prefetch((const char*) blk + prefetch_ahead, _MM_HINT_T0);
        const __m128i qh = _mm_loadu_si128((const __m128i*) (blk + 34));
        const __m512i hv = _mm512_permutexvar_epi16(rep, _mm512_castsi128_si512(qh));
        const __m512i hi = _mm512_slli_epi16(_mm512_and_si512(_mm512_srlv_epi16(hv, sh), _mm512_set1_epi16(7)), 8);
        const __m512i idx16 = _mm512_or_si512(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*) (blk + 2))), hi);
        // per group scale 2 * ((qh >> 12) & 7) + 1 (int16 lanes 0..7) and the sign of the delta term
        const __m128i ls = _mm_add_epi16(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh, 12), _mm_set1_epi16(7)), 1), _mm_set1_epi16(1));
        const __m128i sg = _mm_srai_epi16(qh, 15);
        const __m256i lss = _mm256_cvtepi16_epi32(_mm_sub_epi16(_mm_xor_si128(ls, sg), sg));
        const __m512i ls512 = _mm512_castsi128_si512(ls);
        __m512i acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = zero;
        alignas(64) uint16_t ix[32];
        _mm512_store_si512((void*) ix, idx16);
        for (int j = 0; j < 4; ++j) {
            const uint16_t* q = ix + 8 * j;
            const __m512i g = _mm512_set_epi64((long long) iq1s_grid[q[7]], (long long) iq1s_grid[q[6]], (long long) iq1s_grid[q[5]],
                                               (long long) iq1s_grid[q[4]], (long long) iq1s_grid[q[3]], (long long) iq1s_grid[q[2]],
                                               (long long) iq1s_grid[q[1]], (long long) iq1s_grid[q[0]]);
            const __mmask64 gm = _mm512_movepi8_mask(g);
            const __m512i ga = _mm512_abs_epi8(g);
            const __m512i lsj = _mm512_permutexvar_epi16(_mm512_add_epi16(c0, _mm512_set1_epi16((short) (2 * j))), ls512);
            // (the permute index: lanes 0-15 -> word 2j, lanes 16-31 -> word 2j + 1)
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                const __m512i ys = _mm512_mask_sub_epi8(yv, gm, zero, yv);
                acc[t] = _mm512_add_epi32(acc[t], _mm512_madd_epi16(_mm512_maddubs_epi16(ga, ys), lsj));
            }
        }
        const float dw = h2f(u16(blk));
        for (int t = 0; t < NT; ++t) {
            const __m256i sumi = _mm256_add_epi32(_mm512_castsi512_si256(acc[t]), _mm512_extracti64x4_epi64(acc[t], 1));
            // the delta term: sum over the 8 groups of bsums pair * sign * scale (exact integers)
            const __m256i pairs = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i*) y[t][i].bsums), _mm512_castsi512_si256(ones));
            const __m256i s8 = _mm256_mullo_epi32(pairs, lss);
            __m128i t4 = _mm_add_epi32(_mm256_castsi256_si128(s8), _mm256_extracti128_si256(s8, 1));
            t4 = _mm_add_epi32(t4, _mm_unpackhi_epi64(t4, t4));
            const int sumi1 = _mm_cvtsi128_si32(_mm_add_epi32(t4, _mm_shuffle_epi32(t4, 1)));
            const float d = y[t][i].d * dw;
            accum[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), accum[t]);
            accum1[t] += d * sumi1;
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(accum[t]) + IQ1S_DELTA * accum1[t];
}

// ---- IQ2_XXS, IQ2_XS, NT tokens: integer sums folded to ggml's eight int32 lanes, its float accumulation order per
// token, so every token's result is bit for bit ggml's single-token dot.
template <int TY, int NT>
inline void row_dot_exact(const uint8_t* row, int nb, const block_q8_K* const* y, float* res) {
    __m256 accum[NT];
    for (int t = 0; t < NT; ++t) accum[t] = _mm256_setzero_ps();
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = row + (size_t) i * Fmt<TY>::bytes;
        Fmt<TY> fmt;
        if constexpr (TY == 16) fmt.load(blk);
        _mm_prefetch((const char*) blk + prefetch_ahead, _MM_HINT_T0);
        __m512i acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = zero;
        for (int j = 0; j < 4; ++j) {
            __m512i g, sc;
            __mmask64 m;
            fmt.decode(blk, j, g, m, sc);
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
                acc[t] = _mm512_add_epi32(acc[t], _mm512_madd_epi16(_mm512_maddubs_epi16(g, ys), sc));
            }
        }
        const float dw = h2f(u16(blk));
        for (int t = 0; t < NT; ++t) {
            const __m256i sumi = _mm256_add_epi32(_mm512_castsi512_si256(acc[t]), _mm512_extracti64x4_epi64(acc[t], 1));
            accum[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * y[t][i].d), _mm256_cvtepi32_ps(sumi), accum[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = Fmt<TY>::K * hsum8(accum[t]);
}

// ---- IQ1_M (29), NT tokens, each bit for bit ggml's dot: the same folding, with the grid-shift term in its own lanes.
template <int NT>
inline void iq1m_row_dot(const uint8_t* row, int nb, const block_q8_K* const* y, float* res) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i one8 = _mm512_set1_epi8(1);
    __m256 accum1[NT], accum2[NT];
    for (int t = 0; t < NT; ++t) accum1[t] = accum2[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const block_iq1_m* blk = (const block_iq1_m*) (row + (size_t) i * sizeof(block_iq1_m));
        _mm_prefetch((const char*) blk + prefetch_ahead, _MM_HINT_T0);
        uint16_t sc[4];
        std::memcpy(sc, blk->scales, 8);
        iq1m_scale_t scale;
        scale.u16 = (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
        __m512i acc1[NT], acc2[NT];
        for (int t = 0; t < NT; ++t) acc1[t] = acc2[t] = zero;
        for (int j = 0; j < 4; ++j) {
            const uint32_t qh = u32(blk->qh + 4 * j);
            const uint8_t* qs = blk->qs + 8 * j;
            // grid index k: qs[k] | (low 3 bits of qh nibble k) << 8; the nibble's top bit is the group's shift sign
            const uint64_t i0 = _pdep_u64(u32(qs), 0x00ff00ff00ff00ffULL) | _pdep_u64(qh & 0x7777u, 0x0f000f000f000f00ULL);
            const uint64_t i1 = _pdep_u64(u32(qs + 4), 0x00ff00ff00ff00ffULL) | _pdep_u64((qh >> 16) & 0x7777u, 0x0f000f000f000f00ULL);
            const __m512i g = _mm512_set_epi64((long long) iq1s_grid[i1 >> 48], (long long) iq1s_grid[(i1 >> 32) & 0xffff],
                                               (long long) iq1s_grid[(i1 >> 16) & 0xffff], (long long) iq1s_grid[i1 & 0xffff],
                                               (long long) iq1s_grid[i0 >> 48], (long long) iq1s_grid[(i0 >> 32) & 0xffff],
                                               (long long) iq1s_grid[(i0 >> 16) & 0xffff], (long long) iq1s_grid[i0 & 0xffff]);
            const __mmask64 gm = _mm512_movepi8_mask(g);
            const __m512i ga = _mm512_abs_epi8(g);
            const __mmask64 ds = _cvtu64_mask64(_pdep_u64(_pext_u32(qh, 0x88888888u), 0x0101010101010101ULL) * 0xff);
            const int w = sc[j];
            const __m512i ls = scales4_packed(_pdep_u64(w, 0x000e000e000e000eull) | 0x0001000100010001ull);
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                const __m512i dot = _mm512_maddubs_epi16(ga, _mm512_mask_sub_epi8(yv, gm, zero, yv));
                const __m512i dd = _mm512_maddubs_epi16(one8, _mm512_mask_sub_epi8(yv, ds, zero, yv));
                acc1[t] = _mm512_add_epi32(acc1[t], _mm512_madd_epi16(dot, ls));
                acc2[t] = _mm512_add_epi32(acc2[t], _mm512_madd_epi16(dd, ls));
            }
        }
        const float dw = h2f(scale.u16);
        for (int t = 0; t < NT; ++t) {
            const __m256 d = _mm256_set1_ps(y[t][i].d * dw);
            accum1[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(_mm256_add_epi32(_mm512_castsi512_si256(acc1[t]), _mm512_extracti64x4_epi64(acc1[t], 1))), accum1[t]);
            accum2[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(_mm256_add_epi32(_mm512_castsi512_si256(acc2[t]), _mm512_extracti64x4_epi64(acc2[t], 1))), accum2[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(accum1[t]) + IQ1M_DELTA * hsum8(accum2[t]);
}

// the exact dots of one row for NT tokens: IQ1_S, IQ2_XXS, IQ2_XS, IQ1_M
template <int TY, int NT>
inline void exact_dot(const uint8_t* row, int nb, const block_q8_K* const* y, float* res) {
    if constexpr (TY == 19) iq1s_row_dot<NT>(row, nb, y, res);
    else if constexpr (TY == 29) iq1m_row_dot<NT>(row, nb, y, res);
    else row_dot_exact<TY, NT>(row, nb, y, res);
}

// gate/up rows r0..r1 of NT tokens at once, then each token's scale, limit and SwiGLU as one token alone takes them
template <int TY, int NT>
void exact_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int nb, float sg, float su, bool scaled, float limit,
                   const void* const* act, float* const* ff, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        exact_dot<TY, NT>(blob + (size_t) r * gu_row, nb, y, g);
        exact_dot<TY, NT>(blob + up_off + (size_t) r * gu_row, nb, y, u);
        for (int t = 0; t < NT; ++t) {
            if (scaled) {
                g[t] *= sg;
                u[t] *= su;
            }
            if (limit > 0.f) {
                g[t] = std::fmin(g[t], limit);
                u[t] = std::fmax(std::fmin(u[t], limit), -limit);
            }
            ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
        }
    }
}

template <int TY, int NT>
void exact_rows(const uint8_t* w, size_t row_bytes, int nb, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    float res[NT];
    for (int r = r0; r < r1; ++r) {
        exact_dot<TY, NT>(w + (size_t) r * row_bytes, nb, y, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[t];
    }
}

// k = 1..4 tokens (the accumulators of four tokens stay in registers)
template <int TY>
void exact_gu_rows_k(int k, const uint8_t* blob, size_t gu_row, size_t up_off, int nb, float sg, float su, bool scaled,
                     float limit, const void* const* act, float* const* ff, int r0, int r1) {
    switch (k) {
        case 1: exact_gu_rows<TY, 1>(blob, gu_row, up_off, nb, sg, su, scaled, limit, act, ff, r0, r1); break;
        case 2: exact_gu_rows<TY, 2>(blob, gu_row, up_off, nb, sg, su, scaled, limit, act, ff, r0, r1); break;
        case 3: exact_gu_rows<TY, 3>(blob, gu_row, up_off, nb, sg, su, scaled, limit, act, ff, r0, r1); break;
        default: exact_gu_rows<TY, 4>(blob, gu_row, up_off, nb, sg, su, scaled, limit, act, ff, r0, r1); break;
    }
}

template <int TY>
void exact_rows_k(int k, const uint8_t* w, size_t row_bytes, int nb, const void* const* act, float* const* out, int r0, int r1) {
    switch (k) {
        case 1: exact_rows<TY, 1>(w, row_bytes, nb, act, out, r0, r1); break;
        case 2: exact_rows<TY, 2>(w, row_bytes, nb, act, out, r0, r1); break;
        case 3: exact_rows<TY, 3>(w, row_bytes, nb, act, out, r0, r1); break;
        default: exact_rows<TY, 4>(w, row_bytes, nb, act, out, r0, r1); break;
    }
}

// tokens in groups of up to four
void exact_gu_rows_nt(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, bool scaled,
                      float limit, const void* const* act, int nt, float* const* ff, int r0, int r1) {
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int k = nt - t0 < 4 ? nt - t0 : 4;
        switch (type) {
        case 19: exact_gu_rows_k<19>(k, blob, gu_row, up_off, nb, sg, su, scaled, limit, act + t0, ff + t0, r0, r1); break;
        case 16: exact_gu_rows_k<16>(k, blob, gu_row, up_off, nb, sg, su, scaled, limit, act + t0, ff + t0, r0, r1); break;
        case 17: exact_gu_rows_k<17>(k, blob, gu_row, up_off, nb, sg, su, scaled, limit, act + t0, ff + t0, r0, r1); break;
        case 29: exact_gu_rows_k<29>(k, blob, gu_row, up_off, nb, sg, su, scaled, limit, act + t0, ff + t0, r0, r1); break;
        default: break;
        }
    }
}

void exact_rows_nt(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                   int r0, int r1) {
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int k = nt - t0 < 4 ? nt - t0 : 4;
        switch (type) {
        case 19: exact_rows_k<19>(k, w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
        case 16: exact_rows_k<16>(k, w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
        case 17: exact_rows_k<17>(k, w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
        case 29: exact_rows_k<29>(k, w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
        default: break;
        }
    }
}

template <int TY, int NT>
inline void row_dot(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    __m512 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm512_setzero_ps();
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * Fmt<TY>::bytes;
        // E-2: the weight rows stream from DRAM (4 KB pages when large pages are refused): ask for the bytes a few
        // blocks ahead (the next row's start included) before the decode needs them
        if (prefetch_ahead > 0) {
            const uint8_t* ahead = blk + (size_t) prefetch_ahead;
            _mm_prefetch((const char*) ahead, _MM_HINT_T0);
            _mm_prefetch((const char*) ahead + 64, _MM_HINT_T0);
        }
        Fmt<TY> fmt;
        if constexpr (TY == 16 || TY == 18 || TY == 21) fmt.load(blk);
        __m512i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = _mm512_setzero_si512();
        for (int j = 0; j < 4; ++j) {
            __m512i g, sc;
            __mmask64 m;
            fmt.decode(blk, j, g, m, sc);
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
                acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g, ys), sc);
            }
        }
        const float dx = h2f(u16(blk)) * Fmt<TY>::K;
        for (int t = 0; t < NT; ++t)
            accf[t] = _mm512_fmadd_ps(_mm512_set1_ps(dx * y[t][i].d), _mm512_cvtepi32_ps(acci[t]), accf[t]);
    }
    for (int t = 0; t < NT; ++t) res[t] = _mm512_reduce_add_ps(accf[t]);
}

template <int TY, int NT>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff,
             int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot<TY, NT>(blob + (size_t) r * gu_row, nb, y, g);
        row_dot<TY, NT>(blob + up_off + (size_t) r * gu_row, nb, y, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

// R rows r..r+R-1 at once, all NT tokens: two-row batching shares the activation loads and the decode loop.
template <int TY, int NT, int R>
void dot_rows_batch(const uint8_t* w, size_t row_bytes, int nblocks, const void* const* act, float* const* out,
                    int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const __m512i zero = _mm512_setzero_si512();
    for (int r = r0; r + R <= r1; r += R) {
        __m512 accf[R][NT];
        for (int q = 0; q < R; ++q)
            for (int t = 0; t < NT; ++t) accf[q][t] = _mm512_setzero_ps();
        for (int i = 0; i < nblocks; ++i) {
            const uint8_t* blk[R];
            Fmt<TY> fmt[R];
            for (int q = 0; q < R; ++q) {
                blk[q] = w + (size_t) (r + q) * row_bytes + (size_t) i * Fmt<TY>::bytes;
                if constexpr (TY == 16 || TY == 18 || TY == 21) fmt[q].load(blk[q]);
                if constexpr (TY == 21 || TY == 18) {
                    // Stream IQ3 weights once. Skip the second line if the next block will request it.
                    constexpr int line = 64;
                    const uintptr_t ahead = reinterpret_cast<uintptr_t>(blk[q]) + 40 * line;
                    _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_NTA);
                    if (ahead % line + Fmt<TY>::bytes >= 2 * line)
                        _mm_prefetch(reinterpret_cast<const char*>(ahead + line), _MM_HINT_NTA);
                } else {
                    const uint8_t* ahead = blk[q] + (size_t) prefetch_ahead;
                    _mm_prefetch((const char*) ahead, _MM_HINT_T0);
                    _mm_prefetch((const char*) ahead + 64, _MM_HINT_T0);
                }
            }
            Iq2Pair pair;
            if constexpr (TY == 22 && R == 2) pair.load(blk[0], blk[1]);
            __m512i acci[R][NT];
            for (int q = 0; q < R; ++q)
                for (int t = 0; t < NT; ++t) acci[q][t] = _mm512_setzero_si512();
#if defined(__GNUC__)
#pragma GCC unroll 4
#endif
            for (int j = 0; j < 4; ++j) {
                __m512i yv[NT];
                for (int t = 0; t < NT; ++t)
                    yv[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                for (int q = 0; q < R; ++q) {
                    __m512i g, sc;
                    __mmask64 m;
                    if constexpr (TY == 22 && R == 2) {
                        g = pair.grid(q, j);
                        Fmt<TY>::decode_signs(blk[q], j, m, sc);
                    } else {
                        fmt[q].decode(blk[q], j, g, m, sc);
                    }
                    for (int t = 0; t < NT; ++t) {
                        const __m512i ys = _mm512_mask_sub_epi8(yv[t], m, zero, yv[t]);
                        acci[q][t] = _mm512_dpwssd_epi32(acci[q][t], _mm512_maddubs_epi16(g, ys), sc);
                    }
                }
            }
            for (int q = 0; q < R; ++q) {
                const float dx = h2f(u16(blk[q])) * Fmt<TY>::K;
                for (int t = 0; t < NT; ++t)
                    accf[q][t] =
                        _mm512_fmadd_ps(_mm512_set1_ps(dx * y[t][i].d), _mm512_cvtepi32_ps(acci[q][t]), accf[q][t]);
            }
        }
        for (int t = 0; t < NT; ++t)
            for (int q = 0; q < R; ++q) out[t][r + q] = _mm512_reduce_add_ps(accf[q][t]);
    }
}

// Two consecutive E2M1 blocks fill one VNNI vector. Keep the Q8_K magnitude
// unsigned: its most negative value (-128) cannot be negated in signed bytes.
template <int NT>
void mxfp4_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) ::kvalues_fp4));
    const __m512i zero = _mm512_setzero_si512();
    const __m512i shift = _mm512_mask_set1_epi32(zero, 0xf0f0, 4);
    for (int r = r0; r < r1; ++r) {
        const auto* blocks = reinterpret_cast<const block_mxfp4*>(w + (size_t) r * row_bytes);
        __m512 acc[NT] = {};
        for (int i = 0; i < n / QK_K; ++i) {
            for (int j = 0; j < 8; j += 2) {
                const auto* pair = blocks + 8 * i + j;
                const __m512i lo = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) pair[0].qs));
                const __m512i packed = _mm512_mask_broadcast_i32x4(lo, 0xff00, _mm_loadu_si128((const __m128i*) pair[1].qs));
                const __m512i codes = _mm512_and_si512(_mm512_srlv_epi32(packed, shift), _mm512_set1_epi8(15));
                const __m512i weights = _mm512_shuffle_epi8(lut, codes);
                const __m512 scales = _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(e8m0_to_fp32_half(pair[0].e)),
                                                           _mm512_set1_ps(e8m0_to_fp32_half(pair[1].e)));
                for (int t = 0; t < NT; ++t) {
                    const auto& a = static_cast<const block_q8_K*>(act[t])[i];
                    const __m512i q = _mm512_loadu_si512(a.qs + 32 * j);
                    const __m512i signed_w = _mm512_mask_sub_epi8(weights, _mm512_movepi8_mask(q), zero, weights);
                    const __m512i dp = _mm512_dpbusd_epi32(zero, _mm512_abs_epi8(q), signed_w);
                    acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), _mm512_mul_ps(scales, _mm512_set1_ps(a.d)), acc[t]);
                }
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = _mm512_reduce_add_ps(acc[t]);
    }
}

// two rows per pass share the activation loads and the decode loop, with the same per-row arithmetic
// (five to eight token accumulators fill the register file, so those rows stay single-row and only lose the split)
template <int TY, int NT>
void dot_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    if constexpr (TY == 39) {
        mxfp4_rows<NT>(w, row_bytes, n, act, out, r0, r1);
    } else {
        constexpr int R = NT <= 4 ? 2 : 1;
        const int nb = n / QK_K;
        const int rend = r0 + (r1 - r0) / R * R;
        if (r0 < rend) dot_rows_batch<TY, NT, R>(w, row_bytes, nb, act, out, r0, rend);
        if (rend < r1) dot_rows_batch<TY, NT, 1>(w, row_bytes, nb, act, out, rend, r1);
    }
}

template <int TY>
void gu_rows_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                float* const* ff, int r0, int r1) {
    switch (nt) {
        case 1: gu_rows<TY, 1>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 2: gu_rows<TY, 2>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 3: gu_rows<TY, 3>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 4: gu_rows<TY, 4>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 5: gu_rows<TY, 5>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 6: gu_rows<TY, 6>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 7: gu_rows<TY, 7>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: gu_rows<TY, 8>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
    }
}

template <int TY>
void dot_rows_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0,
                 int r1) {
    switch (nt) {
        case 1: dot_rows<TY, 1>(w, row_bytes, n, act, out, r0, r1); break;
        case 2: dot_rows<TY, 2>(w, row_bytes, n, act, out, r0, r1); break;
        case 3: dot_rows<TY, 3>(w, row_bytes, n, act, out, r0, r1); break;
        case 4: dot_rows<TY, 4>(w, row_bytes, n, act, out, r0, r1); break;
        case 5: dot_rows<TY, 5>(w, row_bytes, n, act, out, r0, r1); break;
        case 6: dot_rows<TY, 6>(w, row_bytes, n, act, out, r0, r1); break;
        case 7: dot_rows<TY, 7>(w, row_bytes, n, act, out, r0, r1); break;
        case 8: dot_rows<TY, 8>(w, row_bytes, n, act, out, r0, r1); break;
        default:
            for (int t0 = 0; t0 < nt; t0 += 8) {
                const int k = nt - t0 < 8 ? nt - t0 : 8;
                dot_rows_nt<TY>(k, w, row_bytes, n, act + t0, out + t0, r0, r1);
            }
    }
}

}  // namespace

namespace {

inline __m512 bf_round_ps(__m512 x) {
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

inline __m512 tanh_ps(__m512 x) {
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

inline __m512 activate_ps(__m512 s) {
    const __m512 cl =
        _mm512_mul_ps(tanh_ps(_mm512_mul_ps(s, _mm512_set1_ps(0.0625f))), _mm512_set1_ps(16.f));
    const __m512 cb = bf_round_ps(cl);
    const __m512 r = _mm512_max_ps(cb, _mm512_setzero_ps());
    return bf_round_ps(_mm512_mul_ps(r, r));
}

inline void quantize_q8_K_block(const __m512 v[QK_K / 16], float mx, block_q8_K* y) {
    if (mx == 0.f) {
        y->d = 0;
        std::memset(y->qs, 0, QK_K);
        std::memset(y->bsums, 0, sizeof(y->bsums));
        return;
    }
    const float iscale = -127.f / mx;
    const __m512 is = _mm512_set1_ps(iscale);
    const __m512i top = _mm512_set1_epi32(127);
    __m512i sums[4];
    for (int i = 0; i < 4; ++i) {
        auto pack = [&](int j) {
            const __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(is, v[4 * i + j]));
            return _mm512_cvtepi32_epi8(_mm512_min_epi32(q, top));
        };
        __m512i bytes = _mm512_castsi128_si512(pack(0));
        bytes = _mm512_inserti32x4(bytes, pack(1), 1);
        bytes = _mm512_inserti32x4(bytes, pack(2), 2);
        bytes = _mm512_inserti32x4(bytes, pack(3), 3);
        _mm512_storeu_si512(y->qs + 64 * i, bytes);
        // SAD sums eight unsigned bytes. Remove the sign bias after merging each pair of sums.
        sums[i] = _mm512_sad_epu8(_mm512_xor_si512(bytes, _mm512_set1_epi8(-128)), _mm512_setzero_si512());
    }
    const __m512 a = _mm512_shuffle_ps(_mm512_castsi512_ps(sums[0]), _mm512_castsi512_ps(sums[1]), 0x88);
    const __m512 b = _mm512_shuffle_ps(_mm512_castsi512_ps(sums[2]), _mm512_castsi512_ps(sums[3]), 0x88);
    const __m512i pairs = _mm512_add_epi32(_mm512_castps_si512(_mm512_shuffle_ps(a, b, 0x88)),
                                           _mm512_castps_si512(_mm512_shuffle_ps(a, b, 0xdd)));
    const __m512i total = Iq3Block::transpose(_mm512_sub_epi32(pairs, _mm512_set1_epi32(16 * 128)));
    _mm256_storeu_si256((__m256i*) y->bsums, _mm512_cvtepi32_epi16(total));
    y->d = 1 / iscale;
}

}  // namespace

void quantize_q8_K_avx512(const float* x_in, void* dst, int64_t k) {
    block_q8_K* y = (block_q8_K*) dst;
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; ++i, x_in += QK_K) {
        __m512 v[QK_K / 16];
        __m512 am = _mm512_setzero_ps();
        for (int j = 0; j < QK_K / 16; ++j) {
            v[j] = _mm512_loadu_ps(x_in + 16 * j);
            am = _mm512_max_ps(am, _mm512_abs_ps(v[j]));
        }
        // The first element of largest magnitude determines the sign of the scale.
        const __m512 peak = _mm512_set1_ps(_mm512_reduce_max_ps(am));
        float mx = 0.f;
        for (int j = 0; j < QK_K / 16; ++j) {
            const __mmask16 m = _mm512_cmp_ps_mask(_mm512_abs_ps(v[j]), peak, _CMP_EQ_OQ);
            if (m) { mx = x_in[16 * j + lowest_bit(m)]; break; }
        }
        quantize_q8_K_block(v, mx, &y[i]);
    }
}

void activate_clamped_relu2_avx512(const float* x, float* dst, int64_t k) {
    for (int64_t i = 0; i + 16 <= k; i += 16)
        _mm512_storeu_ps(dst + i, activate_ps(_mm512_loadu_ps(x + i)));
}

void quantize_q8_K_activate_avx512(const float* x, void* dst, int64_t k) {
    block_q8_K* y = (block_q8_K*) dst;
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; ++i, x += QK_K) {
        __m512 v[QK_K / 16];
        __m512 am = _mm512_setzero_ps();
        for (int j = 0; j < QK_K / 16; ++j) {
            v[j] = activate_ps(_mm512_loadu_ps(x + 16 * j));
            am = _mm512_max_ps(am, v[j]);
        }
        quantize_q8_K_block(v, _mm512_reduce_max_ps(am), &y[i]);
    }
}

bool iq512_supported(int type) noexcept {
    return type == 16 || type == 17 || type == 18 || type == 21 || type == 22;
}

void iq512_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    switch (type) {
        case 16: gu_rows_nt<16>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 17: gu_rows_nt<17>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 18: gu_rows_nt<18>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21: gu_rows_nt<21>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22: gu_rows_nt<22>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: break;
    }
}

void iq512_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    switch (type) {
        case 16: dot_rows_nt<16>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 17: dot_rows_nt<17>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18: dot_rows_nt<18>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21: dot_rows_nt<21>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22: dot_rows_nt<22>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 39: dot_rows_nt<39>(nt, w, row_bytes, n, act, out, r0, r1); break;
        default: break;
    }
}

bool iq1s_512_fits(int n) noexcept { return n > 0 && n % QK_K == 0; }

void iq1s_512_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, bool scaled,
                      float limit, const void* const* act, int nt, float* const* ff, int r0, int r1) {
    exact_gu_rows_nt(19, blob, gu_row, up_off, n, sg, su, scaled, limit, act, nt, ff, r0, r1);
}

void iq1s_512_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                   int r0, int r1) {
    exact_rows_nt(19, w, row_bytes, n, act, nt, out, r0, r1);
}

bool iq_exact_512_supported(int type) noexcept { return type == 16 || type == 17 || type == 29; }

void iq_exact_512_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su,
                          bool scaled, float limit, const void* const* act, int nt, float* const* ff, int r0, int r1) {
    exact_gu_rows_nt(type, blob, gu_row, up_off, n, sg, su, scaled, limit, act, nt, ff, r0, r1);
}

void iq_exact_512_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                       float* const* out, int r0, int r1) {
    exact_rows_nt(type, w, row_bytes, n, act, nt, out, r0, r1);
}

}  // namespace halo::mistral5::cpu
