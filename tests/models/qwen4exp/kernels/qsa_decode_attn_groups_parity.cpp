// tests/models/qwen4exp/kernels/qsa_decode_attn_groups_parity.cpp - the QSA attention kernels at the group sizes
// they are built for, 12 query heads per KV head (Flash-Next, 24 / 2), 8 (35B-A3B, 16 / 2) and 6 (27B, 24 / 4,
// docs/qwen4-27b.md), against a CPU
// reference in double precision (dequantize, then accumulate), on FP16 and INT8 pools through a permuted page table
// with masked pages, one and four queries, a full and a partial last chunk.  qsa_decode_attn_batch and qsa_dec_attn
// (the decode kernel, bitwise equal to it; at cap 8192 the draft layer's tensor-core form) and qsa_prompt_attn_batch.
//   qsa_decode_attn_groups_parity
#include "halo/models/qwen4exp/kernels/qsa.hpp"
#include "halo/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "halo/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "halo/models/qwen4exp/kernels/qsa_prompt_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = halo::kernels;

namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::printf("CUDA %s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)), "malloc");
    ck(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)), "memset");
    return p;
}
template <typename T> void up(T* d, const std::vector<T>& h) {
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up");
}
uint16_t f16(float x) { return __half_as_ushort(__float2half(x)); }
float f32(uint16_t b) { return __half2float(__ushort_as_half(b)); }

void run(int n_head, int mode, int cap, int n_q, int width, bool masked, std::mt19937& rng, int n_head_kv = 2) {
    k::QsaShapes s = k::qsa_real_shapes();
    s.n_head = n_head;
    s.n_head_kv = n_head_kv;
    const int H = (int) s.n_head_kv, D = (int) s.head_dim, NH = n_head, P = (int) s.page_size, G = NH / H;
    const int cells = 6000, pages = cells / P;
    const size_t rows = (size_t) pages * H * P;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.002f, 0.05f);
    // pools: FP16 rows, or INT8 codes with one FP16 scale per 64 values (kv_q8.hpp)
    std::vector<uint16_t> kp(rows * D), vp(rows * D), ks(rows * D / 64), vs(rows * D / 64);
    std::vector<int8_t> kq(rows * D), vq(rows * D);
    for (auto& x : kp) x = f16(nd(rng) * 0.7f);
    for (auto& x : vp) x = f16(nd(rng) * 0.7f);
    for (auto& x : kq) x = (int8_t) ((int) (rng() % 255) - 127);
    for (auto& x : vq) x = (int8_t) ((int) (rng() % 255) - 127);
    for (auto& x : ks) x = f16(ud(rng));
    for (auto& x : vs) x = f16(ud(rng));
    auto kval = [&](size_t row, int d) {
        return mode == 0 ? (double) f32(kp[row * D + d]) : (double) kq[row * D + d] * f32(ks[(row * D + d) / 64]);
    };
    auto vval = [&](size_t row, int d) {
        return mode == 0 ? (double) f32(vp[row * D + d]) : (double) vq[row * D + d] * f32(vs[(row * D + d) / 64]);
    };
    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = i;
    std::shuffle(table.begin(), table.end(), rng);
    if (masked) for (int i = 0; i < pages; i += 7) table[i] = -1;
    std::vector<float> q((size_t) n_q * NH * D);
    for (auto& x : q) x = nd(rng) * 2.0f;
    std::vector<int32_t> ids((size_t) n_q * cap, 0), steps((size_t) n_q * k::kStepCount);
    for (int i = 0; i < n_q; ++i) {
        k::qsa_step_fill(steps.data() + i * k::kStepCount, cells - 1, s);
        steps[i * k::kStepCount + k::kStepWidth] = width;
        std::vector<int32_t> pick(cells);
        for (int c = 0; c < cells; ++c) pick[c] = c;
        std::shuffle(pick.begin(), pick.end(), rng);
        pick.resize(width);
        std::sort(pick.begin(), pick.end());
        for (int c = 0; c < width; ++c) ids[(size_t) i * cap + c] = pick[c];
    }

    k::QsaAttnPools a;
    int32_t* dtable = dalloc<int32_t>(pages);
    up(dtable, table);
    a.page_table = dtable;
    uint16_t *dkp = nullptr, *dvp = nullptr, *dks = nullptr, *dvs = nullptr;
    int8_t *dkq = nullptr, *dvq = nullptr;
    if (mode == 0) {
        dkp = dalloc<uint16_t>(kp.size()); dvp = dalloc<uint16_t>(vp.size());
        up(dkp, kp); up(dvp, vp);
        a.k_pool = dkp; a.v_pool = dvp;
    } else {
        dkq = dalloc<int8_t>(kq.size()); dvq = dalloc<int8_t>(vq.size());
        dks = dalloc<uint16_t>(ks.size()); dvs = dalloc<uint16_t>(vs.size());
        up(dkq, kq); up(dvq, vq); up(dks, ks); up(dvs, vs);
        a.k_q = dkq; a.v_q = dvq; a.k_scale = dks; a.v_scale = dvs;
    }
    float* dq = dalloc<float>(q.size());
    up(dq, q);
    int32_t* dids = dalloc<int32_t>(ids.size());
    up(dids, ids);
    int32_t* dsteps = dalloc<int32_t>(steps.size());
    up(dsteps, steps);
    float* scr = dalloc<float>(k::qsa_decode_attn_scratch_floats(cap, s) * n_q);
    float* dout = dalloc<float>((size_t) n_q * NH * D);
    float* ddec = dalloc<float>((size_t) n_q * NH * D);
    float* dpro = dalloc<float>((size_t) n_q * NH * D);
    const bool draft = mode == 1 && n_q == 1 && cap >= 8192;   // qsa_dec_attn's tensor-core form
    if (!draft) k::qsa_decode_attn_batch(dq, a, dids, dsteps, cap, s, scr, dout, n_q, nullptr);
    const bool dec_ok = k::qsa_dec_attn_supported(a, s);
    if (dec_ok) k::qsa_dec_attn(dq, a, dids, dsteps, cap, s, scr, ddec, n_q, nullptr);
    // the prompt kernel reads resident pools only (no masked pages: qsa_prompt_attn.hpp)
    const bool pro_run = !draft && !masked;
    const bool pro_ok = pro_run && k::qsa_prompt_attn_batch(dq, a, dids, dsteps, cap, s, dpro, n_q, nullptr);
    ck(cudaDeviceSynchronize(), "kernel");
    std::vector<float> out((size_t) n_q * NH * D), dec(out.size()), pro(out.size());
    ck(cudaMemcpy(out.data(), dout, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(dec.data(), ddec, dec.size() * sizeof(float), cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(pro.data(), dpro, pro.size() * sizeof(float), cudaMemcpyDeviceToHost), "down");
    if (draft) out = dec;   // no reference kernel at this width: the decode kernel itself goes against the CPU

    // the reference: softmax(q.k / sqrt(D)) . v over the selected cells, a masked page's cells left out
    double max_abs = 0, max_rel = 0, ref_scale = 0, pro_abs = 0;
    bool bitwise = true;
    const double scale = 1.0 / std::sqrt((double) D);
    for (int i = 0; i < n_q; ++i)
        for (int h = 0; h < NH; ++h) {
            const int kvh = h / G;
            std::vector<double> sc;
            std::vector<size_t> rr;
            for (int c = 0; c < width; ++c) {
                const int cell = ids[(size_t) i * cap + c];
                const int page = table[cell / P];
                if (page < 0) continue;
                const size_t row = ((size_t) page * H + kvh) * P + cell % P;
                double dot = 0;
                for (int d = 0; d < D; ++d) dot += (double) q[((size_t) i * NH + h) * D + d] * kval(row, d);
                sc.push_back(dot * scale);
                rr.push_back(row);
            }
            const double m = sc.empty() ? 0 : *std::max_element(sc.begin(), sc.end());
            double l = 0;
            for (double& x : sc) { x = std::exp(x - m); l += x; }
            for (int d = 0; d < D; ++d) {
                double acc = 0;
                for (size_t c = 0; c < sc.size(); ++c) acc += sc[c] * vval(rr[c], d);
                const double ref = l > 0 ? acc / l : 0.0;
                const double got = out[((size_t) i * NH + h) * D + d];
                const double e = std::fabs(got - ref);
                const size_t at = ((size_t) i * NH + h) * D + d;
                ref_scale = std::max(ref_scale, std::fabs(ref));
                if (dec_ok && !draft && std::memcmp(&dec[at], &out[at], sizeof(float)) != 0) bitwise = false;
                if (pro_ok) pro_abs = std::max(pro_abs, std::fabs((double) pro[at] - ref));
                max_abs = std::max(max_abs, e);
                max_rel = std::max(max_rel, e / std::max(std::fabs(ref), 1e-2));
            }
        }
    // the draft form multiplies in FP16 (it only proposes tokens): the prompt kernel's bound
    const bool ref_ok = draft ? max_abs <= 1.5e-3 * ref_scale : max_abs < 2e-3 && max_rel < 2e-2;
    const bool ok = ref_ok && dec_ok && bitwise && (!pro_run || (pro_ok && pro_abs <= 1.5e-3 * ref_scale));
    if (!ok) ++g_fail;
    std::printf("%s heads %d/%d (G %2d) %s cap %5d n_q %d width %5d%s: %s max abs %.2e rel %.2e; dec_attn %s; "
                "prompt_attn %s max abs %.2e (scale %.2f)\n",
                ok ? "ok  " : "FAIL", NH, H, G, mode == 0 ? "fp16" : "int8", cap, n_q, width, masked ? " masked" : "",
                draft ? "draft" : "decode", max_abs, max_rel, !dec_ok ? "REFUSED" : draft ? "-" : bitwise ? "bitwise" : "DIFFERS",
                !pro_run ? "-" : pro_ok ? "ran" : "REFUSED", pro_abs, ref_scale);
    for (void* p : {(void*) dtable, (void*) dkp, (void*) dvp, (void*) dks, (void*) dvs, (void*) dkq, (void*) dvq,
                    (void*) dq, (void*) dids, (void*) dsteps, (void*) scr, (void*) dout, (void*) ddec, (void*) dpro})
        if (p) cudaFree(p);
}
}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) { std::puts("no CUDA device: skipped"); return 77; }
    std::mt19937 rng(11);
    for (int n_head : {24, 16})       // G 12 (Flash-Next) and G 8 (35B-A3B)
        for (int mode : {0, 1}) {
            run(n_head, mode, 2048, 1, 2048, false, rng);   // the full budget, whole chunks
            run(n_head, mode, 2048, 4, 1500, true, rng);    // batched, partial last chunk, masked pages
            run(n_head, mode, 2048, 4, 1777, false, rng);   // batched, resident (the prompt kernel's case)
            run(n_head, mode, 256, 1, 37, false, rng);      // a short selection
        }
    for (int n_head : {24, 16}) run(n_head, 1, 8192, 1, 5900, true, rng);   // the draft layer's wide window
    // G 6 (27B: 24 query heads over 4 KV heads), after the others so their inputs stay as they were
    for (int mode : {0, 1}) {
        run(24, mode, 2048, 1, 2048, false, rng, 4);
        run(24, mode, 2048, 4, 1500, true, rng, 4);
        run(24, mode, 2048, 4, 1777, false, rng, 4);
        run(24, mode, 256, 1, 37, false, rng, 4);
    }
    run(24, 1, 8192, 1, 5900, true, rng, 4);
    std::printf(g_fail ? "qsa_decode_attn_groups_parity: %d FAILED\n" : "qsa_decode_attn_groups_parity: all passed\n",
                g_fail);
    return g_fail ? 1 : 0;
}
