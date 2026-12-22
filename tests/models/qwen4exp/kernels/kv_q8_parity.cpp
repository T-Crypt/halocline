// tests/models/qwen4exp/kernels/kv_q8_parity.cpp - INT8 KV append/gather against a host reference (GPU, no model).
//
// Appends random K/V cells at scattered positions through a non-identity page table into both the INT8 pools
// (kv_append_q8_step) and the FP16 pools (kv_append_step), gathers random cell sets from both, and checks:
//   1. INT8 codes and FP16 scales are BITWISE equal to the host reference (same f16_from_f32 rounding);
//   2. the INT8 gather is BITWISE equal to the host dequantization of those codes;
//   3. against the FP16 path, the INT8 values differ by at most half a quantization step of their group plus the
//      fp16 rounding of both sides (0.624 steps);
//   4. extreme groups (1e30, inf, a lone NaN, an all-NaN group) store finite scales whose codes dequantize inside
//      fp16's range and gather finite values, and an old poisoned (inf or NaN) stored scale reads as zero;
//   5. the sparse FP16 append clamps past-range values to the finite half range;
//   6. the prefill append matches the decode append bit-for-bit on the same extreme values, matches a host mirror of
//      the shared quantization on its own extreme groups, and its FP16-pool branch clamps past-range values.
#include "halo/kernels/f16_bits.hpp"
#include "halo/models/qwen4exp/kernels/kv_q8.hpp"
#include "halo/models/qwen4exp/kernels/qsa.hpp"
#include "halo/models/qwen4exp/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace k = halo::kernels;

namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) { T* p = nullptr; ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc"); ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset"); return p; }
// the finite-scale quantization every writer runs (q8_group_quant), as a host mirror
struct group_ref {
    uint16_t sbits;
    float sf;
    int qcap;
};
group_ref group_quant_ref(float amax) {
    group_ref r{0, 0.0f, 0};
    if (amax > 0.0f) {
        r.sbits = k::f16_from_f32(std::min(amax / 127.0f, 65504.0f));
        r.sf = k::f32_from_f16(r.sbits);
        r.qcap = r.sf > 0.0f ? (int) std::min(127.0f, std::floor(65504.0f / r.sf)) : 0;
    }
    return r;
}
float finite_ref(float x) { return std::fabs(x) > 65504.0f ? std::copysign(65504.0f, x) : x; }
}  // namespace

int main() {
    k::QsaShapes s = k::qsa_real_shapes();
    s.page_size = 64;                                                              // several pages in a small pool
    const int H = (int) s.n_head_kv, D = (int) s.head_dim, P = (int) s.page_size, G = D / k::KV_Q8_GROUP;
    const int pages = 8, cells = pages * P;
    std::mt19937 rng(17);
    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = (i * 5 + 3) % pages;            // a non-identity permutation
    int32_t* d_table = dalloc<int32_t>(pages);
    ck(cudaMemcpy(d_table, table.data(), pages * 4, cudaMemcpyHostToDevice), "table");
    int8_t *kq = dalloc<int8_t>((size_t) cells * H * D), *vq = dalloc<int8_t>((size_t) cells * H * D);
    uint16_t *ks = dalloc<uint16_t>((size_t) cells * H * G), *vs = dalloc<uint16_t>((size_t) cells * H * G);
    uint16_t *kp = dalloc<uint16_t>((size_t) cells * H * D), *vp = dalloc<uint16_t>((size_t) cells * H * D);
    float *kcur = dalloc<float>(H * D), *vcur = dalloc<float>(H * D);
    int32_t* step = dalloc<int32_t>(k::kStepCount);
    std::vector<std::vector<float>> hk(cells), hv(cells);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<int> positions(cells);
    for (int i = 0; i < cells; ++i) positions[i] = i;
    std::shuffle(positions.begin(), positions.end(), rng);
    const int n_fill = cells - 37;                                                  // leave some cells empty
    for (int n = 0; n < n_fill; ++n) {
        const int pos = positions[n];
        std::vector<float> kv(H * D), vv(H * D);
        const float scale = (n % 7 == 0) ? 1e-3f : (n % 11 == 0 ? 40.f : 1.f);    // small and large groups
        for (auto& x : kv) x = nd(rng) * scale;
        for (auto& x : vv) x = nd(rng) * scale;
        if (n % 13 == 0) std::fill(kv.begin(), kv.begin() + 64, 0.f);              // an all-zero group
        hk[pos] = kv; hv[pos] = vv;
        int32_t hstep[k::kStepCount] = {pos, pos + 1, 0, 0};
        ck(cudaMemcpy(step, hstep, sizeof hstep, cudaMemcpyHostToDevice), "step");
        ck(cudaMemcpy(kcur, kv.data(), kv.size() * 4, cudaMemcpyHostToDevice), "k");
        ck(cudaMemcpy(vcur, vv.data(), vv.size() * 4, cudaMemcpyHostToDevice), "v");
        k::kv_append_q8_step(kq, vq, ks, vs, d_table, step, kcur, vcur, s, nullptr);
        k::kv_append_step(kp, vp, d_table, step, kcur, vcur, s, nullptr);
        ck(cudaDeviceSynchronize(), "append");
    }
    // 1. codes and scales bitwise vs the host reference
    std::vector<int8_t> hkq((size_t) cells * H * D), hvq(hkq.size());
    std::vector<uint16_t> hks((size_t) cells * H * G), hvs(hks.size());
    ck(cudaMemcpy(hkq.data(), kq, hkq.size(), cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(hvq.data(), vq, hvq.size(), cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(hks.data(), ks, hks.size() * 2, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(hvs.data(), vs, hvs.size() * 2, cudaMemcpyDeviceToHost), "d2h");
    long bad_codes = 0;
    for (int n = 0; n < n_fill; ++n) {
        const int pos = positions[n];
        for (int kvsel = 0; kvsel < 2; ++kvsel)
            for (int h = 0; h < H; ++h)
                for (int g = 0; g < G; ++g) {
                    const float* x = (kvsel ? hv[pos] : hk[pos]).data() + h * D + g * 64;
                    float amax = 0.f;
                    for (int t = 0; t < 64; ++t) amax = std::fmax(amax, std::fabs(x[t]));
                    const uint16_t sb = k::f16_from_f32(amax / 127.0f);
                    const float sf = k::f32_from_f16(sb);
                    const long long row = ((long long) table[pos / P] * H + h) * P + pos % P;
                    if ((kvsel ? hvs : hks)[row * G + g] != sb) ++bad_codes;
                    for (int t = 0; t < 64; ++t) {
                        int q = sf > 0.f ? (int) std::nearbyint(x[t] / sf) : 0;
                        q = std::clamp(q, -127, 127);
                        if ((kvsel ? hvq : hkq)[row * D + g * 64 + t] != (int8_t) q) ++bad_codes;
                    }
                }
    }
    if (bad_codes) { std::fprintf(stderr, "FAIL: %ld codes/scales differ from the host reference\n", bad_codes); ++g_fail; }
    // 2 + 3. gather random selections from both paths
    const int max_ids = 200;
    int32_t* d_ids = dalloc<int32_t>(max_ids);
    uint16_t *k8 = dalloc<uint16_t>((size_t) max_ids * H * D), *v8 = dalloc<uint16_t>((size_t) max_ids * H * D);
    uint16_t *k16 = dalloc<uint16_t>((size_t) max_ids * H * D), *v16 = dalloc<uint16_t>((size_t) max_ids * H * D);
    double worst = 0.0;
    for (int trial = 0; trial < 20; ++trial) {
        const int n_ids = 1 + (int) (rng() % max_ids);
        std::vector<int32_t> ids(n_ids);
        for (auto& id : ids) id = positions[rng() % n_fill];
        ck(cudaMemcpy(d_ids, ids.data(), n_ids * 4, cudaMemcpyHostToDevice), "ids");
        int32_t hstep[k::kStepCount] = {0, 0, 0, n_ids};
        ck(cudaMemcpy(step, hstep, sizeof hstep, cudaMemcpyHostToDevice), "step");
        k::kv_gather_q8_step(kq, vq, ks, vs, d_table, d_ids, step, max_ids, s, k8, v8, nullptr);
        k::kv_gather_step(kp, vp, d_table, d_ids, step, max_ids, s, k16, v16, nullptr);
        ck(cudaDeviceSynchronize(), "gather");
        std::vector<uint16_t> a8((size_t) n_ids * H * D), b8(a8.size()), a16(a8.size()), b16(a8.size());
        ck(cudaMemcpy(a8.data(), k8, a8.size() * 2, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(b8.data(), v8, b8.size() * 2, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(a16.data(), k16, a16.size() * 2, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(b16.data(), v16, b16.size() * 2, cudaMemcpyDeviceToHost), "d2h");
        for (int j = 0; j < n_ids; ++j)
            for (int h = 0; h < H; ++h) {
                const long long row = ((long long) table[ids[j] / P] * H + h) * P + ids[j] % P;
                for (int d = 0; d < D; ++d) {
                    const size_t o = ((size_t) j * H + h) * D + d;
                    for (int kvsel = 0; kvsel < 2; ++kvsel) {
                        const float sf = k::f32_from_f16((kvsel ? hvs : hks)[row * G + d / 64]);
                        const int8_t q = (kvsel ? hvq : hkq)[row * D + d];
                        const uint16_t want = k::f16_from_f32((float) q * sf);
                        const uint16_t got = (kvsel ? b8 : a8)[o];
                        if (got != want) { if (g_fail < 5) std::fprintf(stderr, "FAIL: gather id %d h %d d %d\n", j, h, d); ++g_fail; }
                        const float ref = k::f32_from_f16((kvsel ? b16 : a16)[o]);
                        const double err = std::fabs(k::f32_from_f16(got) - ref) / (sf > 0 ? sf : 1.0);
                        worst = std::max(worst, err);
                    }
                }
            }
    }
    // |x - q*sf| <= sf/2 (the stored scale keeps |x|/sf <= 127.06, so no clamping), plus the fp16 rounding of each
    // side: at most 2^-11 relative of a value up to 127*sf, i.e. 127/2048 = 0.062 steps each -> 0.5 + 0.124
    if (!(worst <= 0.5 + 2.0 * 127.0 / 2048.0 + 1e-3)) { std::fprintf(stderr, "FAIL: INT8 vs FP16 error %.3f steps\n", worst); ++g_fail; }
    // 4. extreme groups: 1e30 and inf are clamped to the finite half range before quantization; a lone NaN among
    //    finite values stores code 0 with a finite scale from its peers; an all-NaN group stores scale 0. Every stored
    //    scale is finite, every code respects its group's cap, and every gathered value is finite.
    {
        int8_t *ke = dalloc<int8_t>((size_t) cells * H * D), *ve = dalloc<int8_t>((size_t) cells * H * D);
        uint16_t *kse = dalloc<uint16_t>((size_t) cells * H * G), *vse = dalloc<uint16_t>((size_t) cells * H * G);
        const int pos = 0;
        long bad_ref = 0, bad_finite = 0, bad_gather = 0;
        const int variants = 5;
        for (int variant = 0; variant < variants; ++variant) {
            std::vector<float> kv(H * D, 1.0f), vv(H * D, 1.0f);
            if (variant == 0) {
                kv[0] = 1e30f;
                vv[D + 2 * 64 + 5] = 1e30f;
            } else if (variant == 1) {
                kv[0] = INFINITY;
                vv[0] = -INFINITY;
                vv[D + 64 + 7] = INFINITY;
            } else if (variant == 2) {
                kv[64 + 3] = std::numeric_limits<float>::quiet_NaN();
                vv[D + 64 + 5] = std::numeric_limits<float>::quiet_NaN();
            } else if (variant == 3) {
                std::fill(kv.begin(), kv.begin() + 64, std::numeric_limits<float>::quiet_NaN());
                std::fill(vv.begin() + D + 64, vv.begin() + D + 128, std::numeric_limits<float>::quiet_NaN());
            } else {
                kv[5] = 7e4f;
                vv[D + 3] = -7e4f;
                kv[64 + 2] = 1e5f;
                vv[D + 70] = 6.6e4f;
            }
            int32_t hstep[k::kStepCount] = {pos, pos + 1, 0, 0};
            ck(cudaMemcpy(step, hstep, sizeof hstep, cudaMemcpyHostToDevice), "step");
            ck(cudaMemcpy(kcur, kv.data(), kv.size() * 4, cudaMemcpyHostToDevice), "k");
            ck(cudaMemcpy(vcur, vv.data(), vv.size() * 4, cudaMemcpyHostToDevice), "v");
            k::kv_append_q8_step(ke, ve, kse, vse, d_table, step, kcur, vcur, s, nullptr);
            ck(cudaDeviceSynchronize(), "extreme append");
            // the cache lives on the device: read the appended rows and scales through host copies
            std::vector<int8_t> hke((size_t) cells * H * D), hve(hke.size());
            std::vector<uint16_t> hkse((size_t) cells * H * G), hvse(hkse.size());
            ck(cudaMemcpy(hke.data(), ke, hke.size(), cudaMemcpyDeviceToHost), "d2h ke");
            ck(cudaMemcpy(hve.data(), ve, hve.size(), cudaMemcpyDeviceToHost), "d2h ve");
            ck(cudaMemcpy(hkse.data(), kse, hkse.size() * 2, cudaMemcpyDeviceToHost), "d2h kse");
            ck(cudaMemcpy(hvse.data(), vse, hvse.size() * 2, cudaMemcpyDeviceToHost), "d2h vse");
            for (int kvsel = 0; kvsel < 2; ++kvsel)
                for (int h = 0; h < H; ++h)
                    for (int g = 0; g < G; ++g) {
                        const float* x = (kvsel ? vv : kv).data() + h * D + g * 64;
                        float amax = 0.f;
                        for (int i = 0; i < 64; ++i) {
                            const float fv = finite_ref(x[i]);
                            if (fv == fv) amax = std::fmax(amax, std::fabs(fv));
                        }
                        const group_ref r = group_quant_ref(amax);
                        const long long row = ((long long) table[pos / P] * H + h) * P + pos % P;
                        const uint16_t sbits = (kvsel ? hvse : hkse)[(size_t) (row * G + g)];
                        if (sbits != r.sbits) ++bad_ref;
                        if (!std::isfinite(k::f32_from_f16(sbits)) || !std::isfinite(r.sf)) ++bad_finite;
                        for (int i = 0; i < 64; ++i) {
                            int q = 0;
                            if (r.sf > 0.f) {
                                const float d = finite_ref(x[i]) / r.sf;
                                if (std::isfinite(d)) q = (int) std::nearbyint(d);
                            }
                            q = std::clamp(q, -r.qcap, r.qcap);
                            if ((kvsel ? hve : hke)[(size_t) (row * D + g * 64 + i)] != (int8_t) q) ++bad_ref;
                            const float deq = (float) q * r.sf;
                            if (!std::isfinite(deq) || std::fabs(deq) > 65504.0f) ++bad_finite;
                        }
                    }
            int32_t id = pos;
            ck(cudaMemcpy(d_ids, &id, 4, cudaMemcpyHostToDevice), "id");
            int32_t hstepg[k::kStepCount] = {0, 0, 0, 1};
            ck(cudaMemcpy(step, hstepg, sizeof hstepg, cudaMemcpyHostToDevice), "stepg");
            k::kv_gather_q8_step(ke, ve, kse, vse, d_table, d_ids, step, max_ids, s, k8, v8, nullptr);
            ck(cudaDeviceSynchronize(), "extreme gather");
            std::vector<uint16_t> gk((size_t) H * D), gv(gk.size());
            ck(cudaMemcpy(gk.data(), k8, gk.size() * 2, cudaMemcpyDeviceToHost), "d2h k");
            ck(cudaMemcpy(gv.data(), v8, gv.size() * 2, cudaMemcpyDeviceToHost), "d2h v");
            for (int kvsel = 0; kvsel < 2; ++kvsel)
                for (int h = 0; h < H; ++h)
                    for (int g = 0; g < G; ++g) {
                        const float* x = (kvsel ? vv : kv).data() + h * D + g * 64;
                        float amax = 0.f;
                        for (int i = 0; i < 64; ++i) {
                            const float fv = finite_ref(x[i]);
                            if (fv == fv) amax = std::fmax(amax, std::fabs(fv));
                        }
                        const group_ref r = group_quant_ref(amax);
                        for (int i = 0; i < 64; ++i) {
                            int q = 0;
                            if (r.sf > 0.f) {
                                const float d = finite_ref(x[i]) / r.sf;
                                if (std::isfinite(d)) q = (int) std::nearbyint(d);
                            }
                            q = std::clamp(q, -r.qcap, r.qcap);
                            const uint16_t want = k::f16_from_f32((float) q * r.sf);
                            const uint16_t got = (kvsel ? gv : gk)[h * D + g * 64 + i];
                            if (got != want) ++bad_gather;
                            if (!std::isfinite(k::f32_from_f16(got))) ++bad_finite;
                        }
                    }
        }
        // a page written before the write clamp (or by a corrupt cache): an inf or NaN scale with zero codes. The
        // reader must not form 0 * inf = NaN: the group reads as zero.
        ck(cudaMemset(ke, 0, (size_t) cells * H * D), "zero codes k");
        ck(cudaMemset(ve, 0, (size_t) cells * H * D), "zero codes v");
        for (uint16_t poison : {(uint16_t) 0x7C00u, (uint16_t) 0xFC00u, (uint16_t) 0x7E00u}) {
            std::vector<uint16_t> pat((size_t) cells * H * G, poison);
            ck(cudaMemcpy(kse, pat.data(), pat.size() * 2, cudaMemcpyHostToDevice), "poison k scale");
            ck(cudaMemcpy(vse, pat.data(), pat.size() * 2, cudaMemcpyHostToDevice), "poison v scale");
            int32_t id = pos;
            ck(cudaMemcpy(d_ids, &id, 4, cudaMemcpyHostToDevice), "id");
            int32_t hstepg[k::kStepCount] = {0, 0, 0, 1};
            ck(cudaMemcpy(step, hstepg, sizeof hstepg, cudaMemcpyHostToDevice), "stepg");
            k::kv_gather_q8_step(ke, ve, kse, vse, d_table, d_ids, step, max_ids, s, k8, v8, nullptr);
            ck(cudaDeviceSynchronize(), "poisoned gather");
            std::vector<uint16_t> gk((size_t) H * D), gv(gk.size());
            ck(cudaMemcpy(gk.data(), k8, gk.size() * 2, cudaMemcpyDeviceToHost), "d2h k");
            ck(cudaMemcpy(gv.data(), v8, gv.size() * 2, cudaMemcpyDeviceToHost), "d2h v");
            for (uint16_t b : gk) bad_gather += b != 0;
            for (uint16_t b : gv) bad_gather += b != 0;
        }
        if (bad_ref) { std::fprintf(stderr, "FAIL: %ld extreme Q8 codes/scales differ from the host reference\n", bad_ref); ++g_fail; }
        if (bad_finite) { std::fprintf(stderr, "FAIL: %ld extreme Q8 stored values are not finite\n", bad_finite); ++g_fail; }
        if (bad_gather) { std::fprintf(stderr, "FAIL: %ld gathered Q8 values differ or a poisoned scale did not read as zero\n", bad_gather); ++g_fail; }
        ck(cudaFree(ke), "free"); ck(cudaFree(ve), "free"); ck(cudaFree(kse), "free"); ck(cudaFree(vse), "free");
    }
    // 5. the sparse FP16 append holds past-range values to the finite half range; a NaN stays NaN
    {
        std::vector<float> kv(H * D, 0.5f), vv(H * D, 0.5f);
        kv[0] = 1e30f; kv[1] = -1e30f; kv[2] = INFINITY; kv[3] = -INFINITY; kv[4] = 7e4f;
        kv[5] = std::numeric_limits<float>::quiet_NaN();
        vv[D] = 1e30f; vv[D + 1] = INFINITY; vv[D + 2] = -7e4f;
        vv[D + 3] = std::numeric_limits<float>::quiet_NaN();
        const int pos = 0;
        int32_t hstep[k::kStepCount] = {pos, pos + 1, 0, 0};
        ck(cudaMemcpy(step, hstep, sizeof hstep, cudaMemcpyHostToDevice), "step");
        ck(cudaMemcpy(kcur, kv.data(), kv.size() * 4, cudaMemcpyHostToDevice), "k");
        ck(cudaMemcpy(vcur, vv.data(), vv.size() * 4, cudaMemcpyHostToDevice), "v");
        k::kv_append_step(kp, vp, d_table, step, kcur, vcur, s, nullptr);
        ck(cudaDeviceSynchronize(), "fp16 append");
        long bad_fp = 0;
        for (int h = 0; h < H; ++h) {
            const long long rh = ((long long) table[pos / P] * H + h) * P + pos % P;
            std::vector<uint16_t> pk((size_t) D), pv((size_t) D);
            ck(cudaMemcpy(pk.data(), kp + rh * D, pk.size() * 2, cudaMemcpyDeviceToHost), "d2h kp");
            ck(cudaMemcpy(pv.data(), vp + rh * D, pv.size() * 2, cudaMemcpyDeviceToHost), "d2h vp");
            for (int i = 0; i < D; ++i) {
                const float kx = kv[h * D + i], vx = vv[h * D + i];
                if (std::isnan(kx)) {
                    bad_fp += std::isnan(k::f32_from_f16(pk[i])) ? 0 : 1;
                } else {
                    if (pk[i] != k::f16_from_f32(finite_ref(kx))) ++bad_fp;
                    bad_fp += std::isfinite(k::f32_from_f16(pk[i])) ? 0 : 1;
                }
                if (std::isnan(vx)) {
                    bad_fp += std::isnan(k::f32_from_f16(pv[i])) ? 0 : 1;
                } else {
                    if (pv[i] != k::f16_from_f32(finite_ref(vx))) ++bad_fp;
                    bad_fp += std::isfinite(k::f32_from_f16(pv[i])) ? 0 : 1;
                }
            }
        }
        if (bad_fp) { std::fprintf(stderr, "FAIL: %ld sparse FP16 pool words are not the clamped value or NaN\n", bad_fp); ++g_fail; }
    }
    // 6. the prefill append (the prompt path's twin of kv_append_q8_step): the same values must store the same codes
    //    and scales bit-for-bit, and its own extreme groups must match the shared quantization with every stored value
    //    finite. The FP16-pool branch holds past-range values to the finite half range.
    {
        const int T = 6, pos0 = 100;
        std::vector<float> kin((size_t) T * 2 * D), vin(kin.size());
        for (int t = 0; t < T; ++t) {
            float* k = kin.data() + (size_t) t * 2 * D;
            float* v = vin.data() + (size_t) t * 2 * D;
            const float scale = (t == 5) ? 40.f : 1.f;
            for (int i = 0; i < 2 * D; ++i) { k[i] = nd(rng) * scale; v[i] = nd(rng) * scale; }
            if (t == 1) { k[0] = 1e30f; v[D + 2 * 64 + 5] = INFINITY; }
            else if (t == 2) v[D + 64 + 3] = std::numeric_limits<float>::quiet_NaN();
            else if (t == 3) std::fill(v + D + 3 * 64, v + D + 3 * 64 + 64, std::numeric_limits<float>::quiet_NaN());
            else if (t == 4) { std::fill(k + 2 * 64, k + 2 * 64 + 64, 0.f); k[3 * 64 + 1] = -INFINITY; }
        }
        int8_t *kq5 = dalloc<int8_t>((size_t) cells * H * D), *vq5 = dalloc<int8_t>((size_t) cells * H * D);
        uint16_t *ks5 = dalloc<uint16_t>((size_t) cells * H * G), *vs5 = dalloc<uint16_t>((size_t) cells * H * G);
        int8_t *kq6 = dalloc<int8_t>((size_t) cells * H * D), *vq6 = dalloc<int8_t>((size_t) cells * H * D);
        uint16_t *ks6 = dalloc<uint16_t>((size_t) cells * H * G), *vs6 = dalloc<uint16_t>((size_t) cells * H * G);
        float *kcur5 = dalloc<float>(H * D), *vcur5 = dalloc<float>(H * D);
        float *K5 = dalloc<float>(kin.size()), *V5 = dalloc<float>(vin.size());
        ck(cudaMemcpy(K5, kin.data(), kin.size() * 4, cudaMemcpyHostToDevice), "K");
        ck(cudaMemcpy(V5, vin.data(), vin.size() * 4, cudaMemcpyHostToDevice), "V");
        halo::prefill::kv_append(K5, V5, T, pos0, d_table, P, H, D, nullptr, nullptr, kq5, vq5, ks5, vs5, nullptr);
        for (int t = 0; t < T; ++t) {
            int32_t hstep[k::kStepCount] = {pos0 + t, pos0 + t + 1, 0, 0};
            ck(cudaMemcpy(step, hstep, sizeof hstep, cudaMemcpyHostToDevice), "step");
            ck(cudaMemcpy(kcur5, kin.data() + (size_t) t * 2 * D, H * D * 4, cudaMemcpyHostToDevice), "k");
            ck(cudaMemcpy(vcur5, vin.data() + (size_t) t * 2 * D, H * D * 4, cudaMemcpyHostToDevice), "v");
            k::kv_append_q8_step(kq6, vq6, ks6, vs6, d_table, step, kcur5, vcur5, s, nullptr);
        }
        ck(cudaDeviceSynchronize(), "prefill append");
        std::vector<int8_t> aq((size_t) cells * H * D), bq(aq.size()), av(aq.size()), bv(aq.size());
        std::vector<uint16_t> as((size_t) cells * H * G), bs(as.size()), avs(as.size()), bvs(as.size());
        ck(cudaMemcpy(aq.data(), kq5, aq.size(), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(bq.data(), kq6, bq.size(), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(av.data(), vq5, av.size(), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(bv.data(), vq6, bv.size(), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(as.data(), ks5, as.size() * 2, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(bs.data(), ks6, bs.size() * 2, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(avs.data(), vs5, avs.size() * 2, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(bvs.data(), vs6, bvs.size() * 2, cudaMemcpyDeviceToHost), "d2h");
        long bad_twin = 0;
        for (size_t i = 0; i < aq.size(); ++i) { bad_twin += aq[i] == bq[i] ? 0 : 1; bad_twin += av[i] == bv[i] ? 0 : 1; }
        for (size_t i = 0; i < as.size(); ++i) { bad_twin += as[i] == bs[i] ? 0 : 1; bad_twin += avs[i] == bvs[i] ? 0 : 1; }
        if (bad_twin) { std::fprintf(stderr, "FAIL: %ld prefill code/scale words differ from the decode append\n", bad_twin); ++g_fail; }
        long bad_ref = 0, bad_finite = 0;
        for (int t = 0; t < T; ++t) {
            const int pos = pos0 + t;
            const long long page5 = table[pos / P];
            for (int kvsel = 0; kvsel < 2; ++kvsel)
                for (int h = 0; h < H; ++h)
                    for (int g = 0; g < G; ++g) {
                        const float* x = (kvsel ? vin.data() : kin.data()) + (size_t) t * 2 * D + h * D + g * 64;
                        const long long row = (page5 * H + h) * P + pos % P;
                        const int8_t* codes = (kvsel ? av.data() : aq.data()) + row * D + g * 64;
                        const uint16_t* scales = (kvsel ? avs.data() : as.data()) + row * G + g;
                        float amax = 0.f;
                        for (int i = 0; i < 64; ++i) {
                            const float fv = finite_ref(x[i]);
                            if (fv == fv) amax = std::fmax(amax, std::fabs(fv));
                        }
                        const group_ref r = group_quant_ref(amax);
                        if (*scales != r.sbits) ++bad_ref;
                        if (!std::isfinite(k::f32_from_f16(*scales)) || !std::isfinite(r.sf)) ++bad_finite;
                        for (int i = 0; i < 64; ++i) {
                            int q = 0;
                            if (r.sf > 0.f) {
                                const float d = finite_ref(x[i]) / r.sf;
                                if (std::isfinite(d)) q = (int) std::nearbyint(d);
                            }
                            q = std::clamp(q, -r.qcap, r.qcap);
                            if (codes[i] != (int8_t) q) ++bad_ref;
                            const float deq = (float) q * r.sf;
                            if (!std::isfinite(deq) || std::fabs(deq) > 65504.0f) ++bad_finite;
                        }
                    }
        }
        if (bad_ref) { std::fprintf(stderr, "FAIL: %ld prefill codes/scales differ from the host reference\n", bad_ref); ++g_fail; }
        if (bad_finite) { std::fprintf(stderr, "FAIL: %ld prefill stored values are not finite\n", bad_finite); ++g_fail; }
        {
            const int pos = 200;
            std::vector<float> kf(2 * D, 1.f), vf(2 * D, 1.f);
            kf[0] = 1e30f; vf[D + 64] = INFINITY;
            float *Kf = dalloc<float>(2 * D), *Vf = dalloc<float>(2 * D);
            uint16_t *kp5 = dalloc<uint16_t>((size_t) cells * H * D), *vp5 = dalloc<uint16_t>((size_t) cells * H * D);
            ck(cudaMemcpy(Kf, kf.data(), kf.size() * 4, cudaMemcpyHostToDevice), "Kf");
            ck(cudaMemcpy(Vf, vf.data(), vf.size() * 4, cudaMemcpyHostToDevice), "Vf");
            halo::prefill::kv_append(Kf, Vf, 1, pos, d_table, P, H, D, kp5, vp5, nullptr, nullptr, nullptr, nullptr, nullptr);
            ck(cudaDeviceSynchronize(), "prefill fp16 append");
            long bad_fp = 0;
            for (int h = 0; h < H; ++h) {
                const long long rh = ((long long) table[pos / P] * H + h) * P + pos % P;
                std::vector<uint16_t> pk((size_t) D), pv((size_t) D);
                ck(cudaMemcpy(pk.data(), kp5 + rh * D, pk.size() * 2, cudaMemcpyDeviceToHost), "d2h");
                ck(cudaMemcpy(pv.data(), vp5 + rh * D, pv.size() * 2, cudaMemcpyDeviceToHost), "d2h");
                for (int i = 0; i < D; ++i) {
                    if (pk[i] != k::f16_from_f32(finite_ref(kf[h * D + i]))) ++bad_fp;
                    if (pv[i] != k::f16_from_f32(finite_ref(vf[h * D + i]))) ++bad_fp;
                    bad_fp += std::isfinite(k::f32_from_f16(pk[i])) ? 0 : 1;
                    bad_fp += std::isfinite(k::f32_from_f16(pv[i])) ? 0 : 1;
                }
            }
            if (bad_fp) { std::fprintf(stderr, "FAIL: %ld prefill fp16-pool words are not the clamped value or are not finite\n", bad_fp); ++g_fail; }
            ck(cudaFree(Kf), "free"); ck(cudaFree(Vf), "free"); ck(cudaFree(kp5), "free"); ck(cudaFree(vp5), "free");
        }
        ck(cudaFree(kq5), "free"); ck(cudaFree(vq5), "free"); ck(cudaFree(ks5), "free"); ck(cudaFree(vs5), "free");
        ck(cudaFree(kq6), "free"); ck(cudaFree(vq6), "free"); ck(cudaFree(ks6), "free"); ck(cudaFree(vs6), "free");
        ck(cudaFree(kcur5), "free"); ck(cudaFree(vcur5), "free"); ck(cudaFree(K5), "free"); ck(cudaFree(V5), "free");
    }
    std::printf("kv_q8_parity: %s (worst INT8-vs-FP16 error %.3f quantization steps)\n", g_fail ? "FAILED" : "OK", worst);
    return g_fail ? 1 : 0;
}
