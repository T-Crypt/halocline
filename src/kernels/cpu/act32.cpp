// src/kernels/cpu/act32.cpp - the CPU expert path's 32-value activation format (--exp cpu_act32=1).
//
// The quantizers follow the GPU q8_1 rule (iq_kernels.cu q8_1_store and q8_1_finite.hpp): amax over 32 values,
// d = amax/127 in fp32, codes roundf(x/d) clamped to +-127, and the stored scale is fp16(d).  The scalar i-quant
// rows mirror the AVX2/VNNI row arithmetic exactly (eight int32 lanes, one float FMA per lane per 32-value half,
// the same horizontal sum) so the two paths are bit-exact.  Q6_K and every other Q8_K format have a scalar
// fallback; the fast rows cover the three Flash-Next gate/up types.
#include "halo/kernels/cpu/act32.hpp"
#include "halo/kernels/cpu/expert.hpp"
#include "halo/kernels/cpu/native_expert.hpp"

#include "halo/core/diag.hpp"
#include "halo/ggml/ggml.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "halo/ggml/ggml_common.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace halo::kernels::cpu {
namespace {

inline float h2f(uint16_t h) { return ggml_fp16_to_fp32((ggml_fp16_t) h); }
inline uint16_t f2h(float f) { return (uint16_t) ggml_fp32_to_fp16(f); }
inline uint32_t u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline uint16_t u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline float q8_1_finite(float v) { return std::fabs(v) > 65504.0f ? std::copysign(65504.0f, v) : v; }

// One 32-value group -> fp16 scale and codes.  Same arithmetic as the GPU q8_1 quantizer.
inline void quant_group(const float* x, uint16_t& d16, int8_t* qs) {
    float amax = 0.f;
    for (int i = 0; i < 32; ++i) amax = (std::max)(amax, std::fabs(x[i]));
    float d = q8_1_finite(amax / 127.0f);
    d16 = f2h(d);
    if (amax == 0.f) {
        for (int i = 0; i < 32; ++i) qs[i] = 0;
        return;
    }
    if (d == 0.f) {   // amax/127 underflowed: the GPU's roundf clamp gives the sign of x
        for (int i = 0; i < 32; ++i) qs[i] = x[i] > 0.f ? 127 : x[i] < 0.f ? -127 : 0;
        return;
    }
    for (int i = 0; i < 32; ++i) {
        float q = std::roundf(x[i] / d);
        if (q > 127.f) q = 127.f;
        if (q < -127.f) q = -127.f;
        qs[i] = (int8_t) q;
    }
}

inline float hsum8(const float* a) {
    const float s0 = a[0] + a[4], s1 = a[1] + a[5], s2 = a[2] + a[6], s3 = a[3] + a[7];
    const float t0 = s0 + s1, t1 = s2 + s3;
    return t0 + t1;
}

// 32 weight codes and the int16 scale of each 4-value lane, for one 32-value half of a 256-value block.
void decode_w32(int type, const uint8_t* blk, int j, int half, int16_t sc[8], int wcode[32]) {
    if (type == 18) {   // IQ3_XXS
        const uint8_t* q = blk + 2 + 16 * j + 8 * half;
        const uint32_t w = u32(blk + 2 + 64 + 8 * j + 4 * half);
        const int16_t s = (int16_t) (2 * (int) (w >> 28) + 1);
        for (int k = 0; k < 8; ++k) {
            const uint32_t g = iq3xxs_grid[q[k]];
            const uint8_t signs = ksigns_iq2xs[(w >> (7 * (k / 2))) & 127];
            for (int m = 0; m < 4; ++m) {
                const int v = 4 * k + m;
                const int mag = (int) ((g >> (8 * m)) & 0xff);
                wcode[v] = (signs >> (v & 7)) & 1 ? -mag : mag;
            }
            sc[k] = s;
        }
    } else if (type == 22) {   // IQ2_S
        const uint8_t* qs = blk + 2 + 8 * j + 4 * half;
        const uint8_t h = blk[66 + 2 * j + half];
        const uint32_t signs = u32(blk + 2 + 32 + 8 * j + 4 * half);
        const uint8_t sb = blk[74 + 2 * j + half];
        const int16_t sl = (int16_t) (2 * (sb & 15) + 1), sh = (int16_t) (2 * (sb >> 4) + 1);
        for (int k = 0; k < 4; ++k) {
            const uint64_t g = iq2s_grid[qs[k] | ((h << (8 - 2 * k)) & 0x300)];
            for (int m = 0; m < 8; ++m) {
                const int v = 8 * k + m;
                const int mag = (int) ((g >> (8 * m)) & 0xff);
                wcode[v] = (signs >> v) & 1 ? -mag : mag;
            }
        }
        for (int k = 0; k < 8; ++k) sc[k] = k < 4 ? sl : sh;
    } else {   // IQ4_XS (23)
        const int H = 2 * j + half;
        const uint8_t* bits = blk + 8 + 16 * H;
        const int ls = ((blk[4 + (H >> 1)] >> (4 * (H & 1))) & 0xf) | (((u16(blk + 2) >> (2 * H)) & 3) << 4);
        const int16_t s = (int16_t) (ls - 32);
        for (int k = 0; k < 8; ++k) {
            for (int m = 0; m < 4; ++m) {
                const int nib = k < 4 ? (bits[4 * k + m] & 0xf) : (bits[4 * (k - 4) + m] >> 4);
                wcode[4 * k + m] = kvalues_iq4nl[nib];
            }
            sc[k] = s;
        }
    }
}

void iq32_row_scalar(int type, const uint8_t* row, int nblocks, const block_q8_32* const* y, int nt, float* res) {
    const size_t blk_bytes = type == 18 ? 98 : type == 22 ? 82 : 136;
    const float K = type == 18 ? 0.25f : type == 22 ? 0.125f : 1.0f;
    for (int t = 0; t < nt; ++t) {
        float acc[8] = {};
        for (int i = 0; i < nblocks; ++i) {
            const uint8_t* blk = row + (size_t) i * blk_bytes;
            const float dx = h2f(u16(blk)) * K;
            float s[8];
            for (int g = 0; g < 8; ++g) s[g] = dx * y[t][i].d[g];
            for (int p = 3; p >= 0; --p) {
                int16_t sc0[8], sc1[8];
                int w0[32], w1[32];
                decode_w32(type, blk, p, 0, sc0, w0);
                decode_w32(type, blk, p, 1, sc1, w1);
                const int8_t* a0 = y[t][i].qs + 64 * p;
                const int8_t* a1 = a0 + 32;
                int32_t l0[8], l1[8];
                for (int k = 0; k < 8; ++k) {
                    int32_t s0 = 0, s1 = 0;
                    for (int m = 0; m < 4; ++m) {
                        s0 += w0[4 * k + m] * (int32_t) a0[4 * k + m];
                        s1 += w1[4 * k + m] * (int32_t) a1[4 * k + m];
                    }
                    l0[k] = s0 * (int32_t) sc0[k];
                    l1[k] = s1 * (int32_t) sc1[k];
                }
                const int32_t h[8] = {l0[0] + l0[1], l0[2] + l0[3], l1[0] + l1[1], l1[2] + l1[3],
                                      l0[4] + l0[5], l0[6] + l0[7], l1[4] + l1[5], l1[6] + l1[7]};
                const int g0 = 2 * p, g1 = 2 * p + 1;
                const float sp[8] = {s[g0], s[g0], s[g1], s[g1], s[g0], s[g0], s[g1], s[g1]};
                for (int k = 0; k < 8; ++k) acc[k] = std::fmaf(sp[k], (float) h[k], acc[k]);
            }
        }
        res[t] = hsum8(acc);
    }
}

// Q6_K: exact integer dot per 16-value sub-block, one activation scale per 32 values, pair-hadd order.
void q6k_group_lanes(const block_q6_K& blk, int h2, int qidx, const int8_t* act, int32_t lanes[8]) {
    const uint8_t* ql = blk.ql + 64 * h2;
    const uint8_t* qh = blk.qh + 32 * h2;
    const int32_t sl = blk.scales[8 * h2 + 2 * qidx];
    const int32_t sh = blk.scales[8 * h2 + 2 * qidx + 1];
    int32_t sum[8] = {};
    for (int l = 0; l < 32; ++l) {
        int code;
        if (qidx == 0) code = (int) ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) - 32;
        else if (qidx == 1) code = (int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        else if (qidx == 2) code = (int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        else code = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        sum[l / 4] += code * (int32_t) act[l];
    }
    for (int k = 0; k < 8; ++k) lanes[k] = sum[k] * (k < 4 ? sl : sh);
}

void q6k_row_dot(const block_q6_K* row, int nblocks, const block_q8_32* const* y, int nt, float* res) {
    for (int t = 0; t < nt; ++t) {
        float acc[8] = {};
        for (int i = 0; i < nblocks; ++i) {
            const block_q6_K& blk = row[i];
            const float dx = h2f(blk.d);
            float s[8];
            for (int g = 0; g < 8; ++g) s[g] = dx * y[t][i].d[g];
            for (int h2 = 0; h2 < 2; ++h2) {
                for (int p = 0; p < 2; ++p) {
                    const int q0 = 2 * p, q1 = 2 * p + 1;
                    const int g0 = 4 * h2 + q0, g1 = 4 * h2 + q1;
                    int32_t l0[8], l1[8];
                    q6k_group_lanes(blk, h2, q0, y[t][i].qs + 32 * g0, l0);
                    q6k_group_lanes(blk, h2, q1, y[t][i].qs + 32 * g1, l1);
                    const int32_t h[8] = {l0[0] + l0[1], l0[2] + l0[3], l1[0] + l1[1], l1[2] + l1[3],
                                          l0[4] + l0[5], l0[6] + l0[7], l1[4] + l1[5], l1[6] + l1[7]};
                    const float sp[8] = {s[g0], s[g0], s[g1], s[g1], s[g0], s[g0], s[g1], s[g1]};
                    for (int k = 0; k < 8; ++k) acc[k] = std::fmaf(sp[k], (float) h[k], acc[k]);
                }
            }
        }
        res[t] = hsum8(acc);
    }
}

void dequant_q8_32(const block_q8_32* blk, int nblocks, double* out) {
    for (int i = 0; i < nblocks; ++i)
        for (int g = 0; g < 8; ++g) {
            const double d = (double) blk[i].d[g];
            for (int k = 0; k < 32; ++k)
                out[(size_t) (i * 256 + g * 32 + k)] = d * (double) blk[i].qs[g * 32 + k];
        }
}

}  // namespace

bool act32_enabled() {
    const auto& exp = halo::core::diagnostics().exp;
    if (exp.empty()) return false;   // the common case: no --exp flags, no map lookup
    const auto it = exp.find("cpu_act32");
    return it != exp.end() && it->second != 0.0;
}

void quantize_q8_32(const float* x, void* dst, int64_t k) {
    auto* out = (block_q8_32*) dst;
    for (int64_t b = 0; b < k / 256; ++b)
        for (int g = 0; g < 8; ++g) {
            uint16_t d16;
            quant_group(x + b * 256 + g * 32, d16, out[b].qs + g * 32);
            out[b].d[g] = h2f(d16);
        }
}

void quantize_q8_0_gpu(const float* x, void* dst, int64_t k) {
    uint8_t* out = (uint8_t*) dst;
    for (int64_t b = 0; b < k / 32; ++b) {
        uint16_t d16;
        quant_group(x + b * 32, d16, (int8_t*) (out + b * 34 + 2));
        std::memcpy(out + b * 34, &d16, 2);
    }
}

void act_quant_actq_gpu(const float* x, int n, ActQ& a) {
    a.nchunks = n / 32;
    for (int k = 0; k < a.nchunks; ++k) {
        uint16_t d16;
        int8_t* q = a.q + k * 32;
        quant_group(x + k * 32, d16, q);
        const float s = h2f(d16);
        int32_t sum = 0;
        for (int j = 0; j < 32; ++j) sum += q[j];
        a.scale[k] = s;
        a.sum[k] = sum;
        a.hx[k] = s * (float) sum;
    }
}

bool iq32_supported(int type) noexcept { return type == 18 || type == 22 || type == 23; }

void iq32_gu_rows_scalar(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                         int nt, float* const* ff, int r0, int r1) {
    const block_q8_32* y[8];
    for (int t = 0; t < nt; ++t) y[t] = (const block_q8_32*) act[t];
    const int nb = n / 256;
    float g[8], u[8];
    for (int r = r0; r < r1; ++r) {
        iq32_row_scalar(type, blob + (size_t) r * gu_row, nb, y, nt, g);
        iq32_row_scalar(type, blob + up_off + (size_t) r * gu_row, nb, y, nt, u);
        for (int t = 0; t < nt; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

void q6k_rows_scalar(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                     int r0, int r1) {
    const block_q8_32* y[8];
    for (int t = 0; t < nt; ++t) y[t] = (const block_q8_32*) act[t];
    float s[8];
    for (int r = r0; r < r1; ++r) {
        q6k_row_dot((const block_q6_K*) (w + (size_t) r * row_bytes), n / 256, y, nt, s);
        for (int t = 0; t < nt; ++t) out[t][r] = s[t];
    }
}

void q6k_gu_rows_scalar(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                        float* const* ff, int r0, int r1) {
    const block_q8_32* y[8];
    for (int t = 0; t < nt; ++t) y[t] = (const block_q8_32*) act[t];
    const int nb = n / 256;
    float g[8], u[8];
    for (int r = r0; r < r1; ++r) {
        q6k_row_dot((const block_q6_K*) (blob + (size_t) r * gu_row), nb, y, nt, g);
        q6k_row_dot((const block_q6_K*) (blob + up_off + (size_t) r * gu_row), nb, y, nt, u);
        for (int t = 0; t < nt; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

void act32_gu_rows_generic(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                           int r0, int r1) {
    const auto* tr = ggml_get_type_traits((ggml_type) f.gu_type);
    const int n = (int) f.n_embd, nb = n / 256;
    std::vector<double> xd[8];
    for (int t = 0; t < nt; ++t) {
        xd[t].resize((size_t) n);
        dequant_q8_32((const block_q8_32*) act[t], nb, xd[t].data());
    }
    std::vector<float> w((size_t) n);
    for (int r = r0; r < r1; ++r) {
        double g[8], u[8];
        tr->to_float(blob + (size_t) r * f.gu_row, w.data(), n);
        for (int t = 0; t < nt; ++t) {
            double s = 0.0;
            for (int i = 0; i < n; ++i) s += (double) w[(size_t) i] * xd[t][(size_t) i];
            g[t] = s;
        }
        tr->to_float(blob + f.up_off + (size_t) r * f.gu_row, w.data(), n);
        for (int t = 0; t < nt; ++t) {
            double s = 0.0;
            for (int i = 0; i < n; ++i) s += (double) w[(size_t) i] * xd[t][(size_t) i];
            u[t] = s;
        }
        for (int t = 0; t < nt; ++t) ff[t][r] = (float) ((g[t] / (1.0 + std::exp(-g[t]))) * u[t]);
    }
}

void act32_down_rows_generic(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt,
                             float* const* out, int r0, int r1) {
    const auto* tr = ggml_get_type_traits((ggml_type) f.d_type);
    const int n = (int) f.n_ff, nb = n / 256;
    std::vector<double> hd[8];
    for (int t = 0; t < nt; ++t) {
        hd[t].resize((size_t) n);
        dequant_q8_32((const block_q8_32*) hq[t], nb, hd[t].data());
    }
    std::vector<float> w((size_t) n);
    for (int r = r0; r < r1; ++r) {
        tr->to_float(blob + f.down_off + (size_t) r * f.d_row, w.data(), n);
        for (int t = 0; t < nt; ++t) {
            double s = 0.0;
            for (int i = 0; i < n; ++i) s += (double) w[(size_t) i] * hd[t][(size_t) i];
            out[t][r] = (float) s;
        }
    }
}

}  // namespace halo::kernels::cpu
