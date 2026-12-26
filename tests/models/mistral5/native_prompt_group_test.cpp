// tests/models/mistral5/native_prompt_group_test.cpp - short-prompt native expert path parity.
//
// Checks two properties the prompt compaction and the pending_n == 1 MMQ shortcut rely on:
// 1. The grouped single-W1/act/quant/W2 sequence over a group's entries is bitwise equal to the per-group
//    iq_mmvq sequence.
// 2. One pending group of n > 8 entries produces bitwise equal partials through the staged blob copy and
//    through the direct single-expert MMQ call (no blob copy).
#include "halo/kernels/iq_kernels.hpp"
#include "halo/models/mistral5/kernels.hpp"
#include "halo/prefill/moe_mmq.hpp"
#include "halo/ggml/ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

namespace k = halo::kernels;
namespace mk = halo::models::mistral5::kernels;
namespace mmq = halo::prefill::mmq;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}
}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    constexpr int kLatent = 768, kHidden = 4096, kMaxT = 16;
    const int pairs[][2] = {{18, 18}, {17, 16}, {22, 17}, {21, 18}};
    std::mt19937 rng(20251225);
    cudaStream_t s = nullptr;
    if (cudaStreamCreate(&s) != cudaSuccess) return 1;
    auto dalloc = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        return p;
    };
    std::vector<float> xh((size_t) kMaxT * kLatent);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (float& v : xh) v = dist(rng);
    float* d_x = static_cast<float*>(dalloc(xh.size() * sizeof(float)));
    if (d_x == nullptr) return 1;
    cudaMemcpy(d_x, xh.data(), xh.size() * sizeof(float), cudaMemcpyHostToDevice);
    for (const auto& pair : pairs) {
        const int w1 = pair[0], w2 = pair[1];
        if (!mmq::built() || !mmq::supported(w1) || !mmq::supported(w2) || !mmq::fits(w1, kHidden) ||
            !mmq::fits(w2, kLatent)) {
            std::printf("skip MMQ pair %d/%d (unsupported on this device)\n", w1, w2);
            continue;
        }
        mmq::load(w1, kHidden);
        mmq::load(w2, kLatent);
        const size_t rb1 = k::iq_row_bytes(w1, kLatent);
        const size_t rb2 = k::iq_row_bytes(w2, kHidden);
        const size_t w1_bytes = rb1 * (size_t) kHidden;
        const size_t w2_bytes = rb2 * (size_t) kLatent;
        const size_t blob_bytes = w1_bytes + w2_bytes;
        const size_t w1_row = w1_bytes / (size_t) kHidden;
        const size_t w2_row = w2_bytes / (size_t) kLatent;
        if (w1_row % 3 != 0 || w2_row % 16 != 0) {
            check(false, "native expert row alignment");
            continue;
        }
        const size_t t1 = w1_row / 3, t2 = w2_row / 16;
        const size_t lcm = t1 / std::gcd(t1, t2) * t2;
        const size_t align = lcm / std::gcd(lcm, (size_t) 16) * 16;
        const size_t stride = (blob_bytes + align - 1) / align * align;
        std::vector<uint8_t> blob(blob_bytes);
        for (uint8_t& v : blob) v = (uint8_t) (rng() & 0xff);
        auto finite_scales = [&](size_t off, size_t bytes, int type) {
            const size_t bs = k::iq_row_bytes(type, 256);
            for (size_t o = off; o + 2 <= off + bytes; o += bs) {
                const uint16_t d = (uint16_t) (((2 + rng() % 5) << 10) | (rng() & 0x3ff));
                std::memcpy(&blob[o], &d, 2);
            }
        };
        finite_scales(0, w1_bytes, w1);
        finite_scales(w1_bytes, w2_bytes, w2);

        uint8_t* d_blob = static_cast<uint8_t*>(dalloc(blob_bytes));
        void* d_stage = dalloc(stride);
        void* d_xq = dalloc((size_t) kMaxT * (kLatent / 32) * 36);
        void* d_xq_grp = dalloc((size_t) kMaxT * (kLatent / 32) * 36);
        float* d_h = static_cast<float*>(dalloc((size_t) kMaxT * kHidden * sizeof(float)));
        float* d_hact = static_cast<float*>(dalloc((size_t) kMaxT * kHidden * sizeof(float)));
        void* d_hq = dalloc((size_t) kMaxT * (kHidden / 32) * 36);
        float* d_part_grouped = static_cast<float*>(dalloc((size_t) kMaxT * kLatent * sizeof(float)));
        float* d_part_mmvq = static_cast<float*>(dalloc((size_t) kMaxT * kLatent * sizeof(float)));
        float* d_part_staged = static_cast<float*>(dalloc((size_t) kMaxT * kLatent * sizeof(float)));
        float* d_part_direct = static_cast<float*>(dalloc((size_t) kMaxT * kLatent * sizeof(float)));
        uint64_t* d_ptrs = static_cast<uint64_t*>(dalloc((size_t) kMaxT * sizeof(uint64_t)));
        int32_t* d_rows = static_cast<int32_t*>(dalloc((size_t) kMaxT * sizeof(int32_t)));
        int32_t* d_bounds = static_cast<int32_t*>(dalloc((mmq::kBlobGroupMax + 1) * sizeof(int32_t)));
        int32_t* d_iota = static_cast<int32_t*>(dalloc((size_t) kMaxT * sizeof(int32_t)));
        void* d_act = dalloc(std::max(mmq::q8_bytes(kMaxT, kLatent), mmq::q8_bytes(kMaxT, kHidden)));
        void* d_act2 = dalloc(std::max(mmq::q8_bytes(kMaxT, kLatent), mmq::q8_bytes(kMaxT, kHidden)));
        bool ok = d_blob && d_stage && d_xq && d_xq_grp && d_h && d_hact && d_hq && d_part_grouped &&
                  d_part_mmvq && d_part_staged && d_part_direct && d_ptrs && d_rows && d_bounds && d_iota &&
                  d_act && d_act2;
        check(ok, "native prompt group allocations");
        if (!ok) {
            cudaFree(d_blob); cudaFree(d_stage); cudaFree(d_xq); cudaFree(d_xq_grp); cudaFree(d_h);
            cudaFree(d_hact); cudaFree(d_hq); cudaFree(d_part_grouped); cudaFree(d_part_mmvq);
            cudaFree(d_part_staged); cudaFree(d_part_direct); cudaFree(d_ptrs); cudaFree(d_rows);
            cudaFree(d_bounds); cudaFree(d_iota); cudaFree(d_act); cudaFree(d_act2);
            continue;
        }
        cudaMemcpy(d_blob, blob.data(), blob_bytes, cudaMemcpyHostToDevice);
        mmq::iota(d_iota, kMaxT, s);
        auto ctx = std::make_unique<mmq::Context>();
        for (int n = 1; n <= kMaxT; ++n) {
            std::vector<int32_t> rows((size_t) n);
            std::vector<uint64_t> ptrs((size_t) n, (uint64_t) (uintptr_t) d_blob);
            for (int i = 0; i < n; ++i) rows[(size_t) i] = (i * 3 + 1) % kMaxT;
            cudaMemcpy(d_rows, rows.data(), (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_ptrs, ptrs.data(), (size_t) n * sizeof(uint64_t), cudaMemcpyHostToDevice);

            // grouped single-W path vs per-group iq_mmvq
            cudaMemset(d_part_grouped, 0xA5, (size_t) n * kLatent * sizeof(float));
            cudaMemset(d_part_mmvq, 0xA5, (size_t) n * kLatent * sizeof(float));
            k::quantize_q8_1_rows(d_x, kMaxT, kLatent, d_xq, s);
            k::iq_native_single_w1_grouped(w1, rb1, d_ptrs, d_rows, n, kMaxT, d_xq, d_h, s);
            k::iq_native_act_quant_grouped(d_h, n, d_hq, s);
            k::iq_native_single_w2_grouped(w2, rb2, w1_bytes, d_ptrs, n, d_hq, d_part_grouped, s);
            k::quantize_q8_1_rows_indexed(d_x, d_rows, n, kLatent, d_xq_grp, s);
            k::iq_mmvq(w1, d_blob, d_xq_grp, d_h, kLatent, kHidden, n, s);
            k::iq_clamped_relu2_quant(d_h, n * kHidden, d_hact, d_hq, s);
            k::iq_mmvq(w2, d_blob + w1_bytes, d_hq, d_part_mmvq, kHidden, kLatent, n, s);

            // staged single-expert MMQ vs direct single-expert MMQ (the pending_n == 1 shortcut)
            cudaMemset(d_part_staged, 0xA5, (size_t) n * kLatent * sizeof(float));
            cudaMemset(d_part_direct, 0xA5, (size_t) n * kLatent * sizeof(float));
            mmq::BlobGroup group;
            group.n = 1;
            group.src[0] = d_blob;
            group.rows[0] = n;
            if (!mmq::copy_blob_group(group, blob_bytes, d_stage, stride, d_bounds, s)) {
                check(false, "copy_blob_group");
                break;
            }
            mmq::quantize(d_x, d_rows, d_act, w1, kLatent, kLatent, n, s);
            mmq::Product p;
            p.w = d_stage;
            p.type = w1;
            p.w_rows = kHidden;
            p.w_cols = kLatent;
            p.expert_bytes = stride;
            p.n = 1;
            p.xq = d_act;
            p.bounds = d_bounds;
            p.ids = d_iota;
            p.total_rows = n;
            p.max_rows = n;
            p.opt_rows = n;
            p.dst = d_h;
            p.ld_dst = kHidden;
            ctx->run(p, s);
            if (!mmq::clamped_relu2_quantize(d_h, d_act, w2, kHidden, kHidden, n, s)) {
                mk::clamped_relu2(d_h, n * kHidden, d_h, s);
                mmq::quantize(d_h, nullptr, d_act, w2, kHidden, kHidden, n, s);
            }
            p.w = static_cast<const uint8_t*>(d_stage) + w1_bytes;
            p.type = w2;
            p.w_rows = kLatent;
            p.w_cols = kHidden;
            p.expert_bytes = stride;
            p.dst = d_part_staged;
            p.ld_dst = kLatent;
            ctx->run(p, s);

            mk::q8_set_bounds(d_bounds, n, s);
            mmq::quantize(d_x, d_rows, d_act2, w1, kLatent, kLatent, n, s);
            p.w = d_blob;
            p.type = w1;
            p.w_rows = kHidden;
            p.w_cols = kLatent;
            p.expert_bytes = w1_bytes;
            p.n = 1;
            p.xq = d_act2;
            p.bounds = d_bounds;
            p.ids = d_iota;
            p.total_rows = n;
            p.max_rows = n;
            p.opt_rows = n;
            p.dst = d_h;
            p.ld_dst = kHidden;
            ctx->run(p, s);
            if (!mmq::clamped_relu2_quantize(d_h, d_act2, w2, kHidden, kHidden, n, s)) {
                mk::clamped_relu2(d_h, n * kHidden, d_h, s);
                mmq::quantize(d_h, nullptr, d_act2, w2, kHidden, kHidden, n, s);
            }
            p.w = d_blob + w1_bytes;
            p.type = w2;
            p.w_rows = kLatent;
            p.w_cols = kHidden;
            p.expert_bytes = w2_bytes;
            p.dst = d_part_direct;
            p.ld_dst = kLatent;
            ctx->run(p, s);

            if (cudaStreamSynchronize(s) != cudaSuccess) {
                check(false, "native prompt group sync");
                break;
            }
            std::vector<float> pg((size_t) n * kLatent), pm((size_t) n * kLatent), ps((size_t) n * kLatent),
                pd((size_t) n * kLatent);
            cudaMemcpy(pg.data(), d_part_grouped, pg.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(pm.data(), d_part_mmvq, pm.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(ps.data(), d_part_staged, ps.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(pd.data(), d_part_direct, pd.size() * sizeof(float), cudaMemcpyDeviceToHost);
            check(same_bits(pg, pm), "grouped single-W matches per-group iq_mmvq bitwise");
            check(same_bits(ps, pd), "direct single-expert MMQ matches staged MMQ bitwise");
        }
        cudaFree(d_blob);
        cudaFree(d_stage);
        cudaFree(d_xq);
        cudaFree(d_xq_grp);
        cudaFree(d_h);
        cudaFree(d_hact);
        cudaFree(d_hq);
        cudaFree(d_part_grouped);
        cudaFree(d_part_mmvq);
        cudaFree(d_part_staged);
        cudaFree(d_part_direct);
        cudaFree(d_ptrs);
        cudaFree(d_rows);
        cudaFree(d_bounds);
        cudaFree(d_iota);
        cudaFree(d_act);
        cudaFree(d_act2);
    }
    cudaFree(d_x);
    cudaStreamDestroy(s);
    if (failures != 0) {
        std::printf("%d native prompt group failures\n", failures);
        return 1;
    }
    std::printf("native prompt group: PASS\n");
    return 0;
}
