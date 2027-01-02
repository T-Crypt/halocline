// tests/models/mistral5/native_prompt_group_test.cpp - native prompt expert parity.
#include "halo/models/mistral5/iq_native_m5.hpp"
#include "halo/artifact/dequant.hpp"
#include "halo/models/mistral5/prefill_m5.hpp"
#include "require_gpu.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <type_traits>
#include <vector>

namespace k = halo::mistral5::kernels;
namespace mmq = halo::mistral5::mmq;

namespace {
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        std::exit(1);
    }
}
void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "FAIL %s: %s\n", what, cudaGetErrorString(status));
        std::exit(1);
    }
}
template <class F>
void checked(F op, const char* what) {
    if constexpr (std::is_void_v<decltype(op())>) {
        op();
        check(cudaGetLastError(), what);
    } else {
        check(op(), what);
    }
}
#define CHECK(call) checked([&] { return (call); }, #call)

struct Buffers {
    std::vector<void*> allocations;
    template <class T = uint8_t>
    T* alloc(size_t count) {
        void* p = nullptr;
        CHECK(cudaMalloc(&p, count * sizeof(T)));
        allocations.push_back(p);
        return static_cast<T*>(p);
    }
    ~Buffers() {
        for (void* p : allocations) CHECK(cudaFree(p));
    }
};

template <class T>
std::vector<T> readback(const T* src, size_t count, cudaStream_t s) {
    std::vector<T> data(count);
    CHECK(cudaStreamSynchronize(s));
    CHECK(cudaMemcpy(data.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost));
    return data;
}

bool same_rows(const std::vector<float>& a, const std::vector<float>& b, size_t cols) {
    if (a.empty() || a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float))) return false;
    for (size_t row = 0; row < a.size(); row += cols) {
        bool nonzero = false;
        for (size_t i = row; i < row + cols; ++i) {
            if (!std::isfinite(a[i])) return false;
            nonzero |= a[i] != 0.0f;
        }
        if (!nonzero) return false;
    }
    return true;
}
}  // namespace

int main() {
    if (const int status = halo::test::require_gpu()) return status;
    if (!mmq::built()) {
        std::printf("skip: MMQ not built\n");
        return 77;
    }
    constexpr int kLatent = 768, kHidden = 4096, kMaxT = 16, kMaxRows = 2048;
    constexpr size_t kXqRow = (kLatent / 32) * 36, kHqRow = (kHidden / 32) * 36;
    const int pairs[][2] = {{18, 18}, {17, 16}, {22, 17}, {21, 18}, {16, 22}, {18, 22}, {21, 22}, {18, 21}, {21, 21},
                           {39, 18}, {39, 17}, {21, 17}, {18, 17}};
    // Uneven tails and partial tiles exercise stream-K fixups. The last batch fills all 2048 rows.
    const std::vector<int> batches[] = {
        {1}, {19}, {9, 33}, {129, 17, 65},
        {113, 115, 117, 119, 121, 123, 125, 127, 129, 131, 133, 135, 137, 139, 141, 143},
    };
    std::mt19937 rng(20251225);
    cudaStream_t s = nullptr;
    CHECK(cudaStreamCreate(&s));
    Buffers common;
    std::vector<float> xh((size_t) kMaxRows * kLatent);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (float& v : xh) v = dist(rng);
    auto* d_x = common.alloc<float>(xh.size());
    CHECK(cudaMemcpy(d_x, xh.data(), xh.size() * sizeof(float), cudaMemcpyHostToDevice));
    auto* d_h = common.alloc<float>((size_t) kMaxRows * kHidden);
    auto* d_part = common.alloc<float>((size_t) kMaxRows * kLatent);
    auto* d_iota = common.alloc<int32_t>(kMaxRows + 256);
    auto* d_bounds = common.alloc<int32_t>(mmq::kBlobGroupMax + 1);
    CHECK(mmq::iota(d_iota, kMaxRows + 256, s));
    const size_t act_bytes = std::max(mmq::q8_bytes(kMaxRows, kLatent), mmq::q8_bytes(kMaxRows, kHidden));
    check(act_bytes >= kMaxRows * kHqRow, "MMQ quantized H capacity");
    auto* d_act = common.alloc(act_bytes);
    auto* d_xq = common.alloc(kMaxT * kXqRow);
    auto* d_xq_grp = common.alloc(kMaxT * kXqRow);
    auto* d_hq = common.alloc(kMaxT * kHqRow);
    auto* d_hact = common.alloc<float>(kMaxT * kHidden);
    auto* d_ptrs = common.alloc<uint64_t>(kMaxT);
    auto* d_rows = common.alloc<int32_t>(kMaxT);
    int32_t rows[kMaxT];
    for (int i = 0; i < kMaxT; ++i) rows[i] = (i * 3 + 1) % kMaxT;
    CHECK(cudaMemcpy(d_rows, rows, sizeof(rows), cudaMemcpyHostToDevice));
    CHECK(k::quantize_q8_1_rows(d_x, kMaxT, kLatent, d_xq, s));
    int tested = 0;
    for (const auto& pair : pairs) {
        const int w1 = pair[0], w2 = pair[1];
        if (!mmq::supported(w1) || !mmq::supported(w2) || !mmq::fits(w1, kHidden) || !mmq::fits(w2, kLatent)) {
            check(w1 != 39, "missing MXFP4 prompt product");
            std::printf("skip MMQ pair %d/%d (unsupported on this device)\n", w1, w2);
            continue;
        }
        CHECK(mmq::load(w1, kHidden));
        CHECK(mmq::load(w2, kLatent));
        const size_t rb1 = k::iq_row_bytes(w1, kLatent), rb2 = k::iq_row_bytes(w2, kHidden);
        const size_t t1 = k::iq_row_bytes(w1, 256), t2 = k::iq_row_bytes(w2, 256);
        check(t1 && t2 && rb1 == 3 * t1 && rb2 == 16 * t2, "native expert row alignment");
        const size_t w1_bytes = rb1 * kHidden, w2_bytes = rb2 * kLatent;
        const size_t blob_bytes = w1_bytes + w2_bytes;
        const size_t align = std::lcm(std::lcm(t1, t2), size_t{16});
        const size_t stride = (blob_bytes + align - 1) / align * align;
        Buffers weights;
        auto* scattered = weights.alloc(mmq::kBlobGroupMax * blob_bytes);
        auto* strided = weights.alloc(mmq::kBlobGroupMax * stride);
        std::vector<uint8_t> blob(blob_bytes);
        auto finite_scales = [&](size_t off, size_t bytes, size_t bs) {
            for (size_t o = off; o < off + bytes; o += bs) {
                const uint16_t d = (uint16_t) (((2 + rng() % 5) << 10) | (rng() & 0x3ff));
                std::memcpy(&blob[o], &d, sizeof(d));
            }
        };
        mmq::MatrixGroup matrices{};
        std::vector<uint8_t> first;
        for (int i = 0; i < mmq::kBlobGroupMax; ++i) {
            for (uint8_t& v : blob) v = (uint8_t) (rng() & 0xff);
            if (w1 == 39) {
                for (size_t o = 0; o < w1_bytes; o += 17) blob[o] = (uint8_t) (117 + rng() % 7);
                if (i == 0) first.assign(blob.begin(), blob.begin() + w1_bytes);
            } else {
                finite_scales(0, w1_bytes, t1);
            }
            finite_scales(w1_bytes, w2_bytes, t2);
            const int slot = (10 + 7 * i) % mmq::kBlobGroupMax;
            auto* dst = scattered + slot * blob_bytes;
            CHECK(cudaMemcpy(dst, blob.data(), blob_bytes, cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(strided + i * stride, dst, blob_bytes, cudaMemcpyDeviceToDevice));
            matrices.weights[i] = dst;
        }

        const auto* d_blob = matrices.weights[0];
        std::vector<uint64_t> ptrs(kMaxT, (uint64_t) (uintptr_t) d_blob);
        CHECK(cudaMemcpy(d_ptrs, ptrs.data(), ptrs.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        for (int n = 1; n <= kMaxT; ++n) {
            const size_t count = (size_t) n * kLatent;
            CHECK(cudaMemsetAsync(d_part, 0xff, count * sizeof(float), s));
            CHECK(k::iq_native_single_w1_grouped(w1, rb1, d_ptrs, d_rows, n, kMaxT, d_xq, d_h, s));
            if (w1 == 39) {
                const auto got = readback(d_h, (size_t) n * kHidden, s);
                const auto xq = readback(d_xq, kMaxT * kXqRow, s);
                for (int r = 0; r < kHidden; r += 97) {
                    for (int t = 0; t < n; ++t) {
                        double sum = 0;
                        for (int b = 0; b < kLatent / 32; ++b) {
                            float w[32];
                            halo::dequantize_mxfp4(first.data() + r * rb1 + b * 17, w);
                            const auto* q = xq.data() + rows[t] * kXqRow + b * 36;
                            uint16_t scale;
                            std::memcpy(&scale, q, sizeof(scale));
                            for (int j = 0; j < 32; ++j)
                                sum += (double) w[j] * halo::fp16_to_fp32(scale) * (int8_t) q[4 + j];
                        }
                        check(std::abs(got[t * kHidden + r] - sum) <= 2e-5 * (1 + std::abs(sum)), "MXFP4 decode dot");
                    }
                }
            }
            CHECK(k::iq_native_act_quant_grouped(d_h, n, d_hq, s));
            CHECK(k::iq_native_single_w2_grouped(w2, rb2, w1_bytes, d_ptrs, n, d_hq, d_part, s));
            const auto grouped = readback(d_part, count, s);
            CHECK(cudaMemsetAsync(d_part, 0, count * sizeof(float), s));
            CHECK(cudaMemsetAsync(d_h, 0, (size_t) n * kHidden * sizeof(float), s));
            CHECK(cudaMemsetAsync(d_hq, 0, n * kHqRow, s));
            CHECK(k::quantize_q8_1_rows_indexed(d_x, d_rows, n, kLatent, d_xq_grp, s));
            CHECK(k::iq_mmvq(w1, d_blob, d_xq_grp, d_h, kLatent, kHidden, n, s));
            CHECK(k::iq_clamped_relu2_quant(d_h, n * kHidden, d_hact, d_hq, s));
            CHECK(k::iq_mmvq(w2, d_blob + w1_bytes, d_hq, d_part, kHidden, kLatent, n, s));
            check(same_rows(grouped, readback(d_part, count, s), kLatent), "grouped single-W vs iq_mmvq");
        }

        mmq::Context ctx;
        for (const auto& batch : batches) {
            const int n = (int) batch.size();
            auto group = matrices;
            std::partial_sum(batch.begin(), batch.end(), group.bounds + 1);
            const int total = group.bounds[n];
            check(total <= kMaxRows, "MMQ row capacity");
            CHECK(cudaMemcpy(d_bounds, group.bounds, sizeof(group.bounds), cudaMemcpyHostToDevice));
            struct Output {
                std::vector<float> h;
                std::vector<uint8_t> hq;
                std::vector<float> part;
            };
            std::vector<uint8_t> prompt_q8;
            auto run = [&](bool direct) {
                const int fill = direct ? 0 : 0xff;
                CHECK(cudaMemsetAsync(d_h, fill, (size_t) total * kHidden * sizeof(float), s));
                CHECK(cudaMemsetAsync(d_part, fill, (size_t) total * kLatent * sizeof(float), s));
                // MMQ loads whole tiles. Vary the unused activation padding between the two layouts.
                CHECK(cudaMemsetAsync(d_act, fill, act_bytes, s));
                CHECK(mmq::quantize(d_x, nullptr, d_act, w1, kLatent, kLatent, total, s));
                if (direct && w1 == 39) prompt_q8 = readback(d_act, (size_t) total * kXqRow, s);
                mmq::Product p{};
                if (!direct) {
                    p.w = strided;
                    p.expert_bytes = stride;
                    p.bounds = d_bounds;
                    p.ids = d_iota;
                } else if (n == 1) {
                    p.w = d_blob;
                } else {
                    p.group = &group;
                }
                p.n = n;
                p.total_rows = total;
                p.max_rows = p.opt_rows = *std::max_element(batch.begin(), batch.end());
                p.xq = d_act;
                p.type = w1;
                p.ld_dst = p.w_rows = kHidden;
                p.w_cols = kLatent;
                p.dst = d_h;
                CHECK(ctx.run(p, s));
                Output out;
                out.h = readback(d_h, (size_t) total * kHidden, s);
                CHECK(cudaMemsetAsync(d_act, fill, act_bytes, s));
                CHECK(mmq::clamped_relu2_quantize(d_h, d_act, w2, kHidden, kHidden, total, s));
                // q8_bytes also reserves tile padding, which is not part of the quantized output.
                out.hq = readback(d_act, total * kHqRow, s);
                if (p.group) {
                    for (int i = 0; i < n; ++i) group.weights[i] += w1_bytes;
                } else {
                    p.w = static_cast<const uint8_t*>(p.w) + w1_bytes;
                }
                p.type = w2;
                p.ld_dst = p.w_rows = kLatent;
                p.w_cols = kHidden;
                p.dst = d_part;
                CHECK(ctx.run(p, s));
                out.part = readback(d_part, (size_t) total * kLatent, s);
                return out;
            };
            const auto ref = run(false);
            const auto direct = run(true);
            check(same_rows(ref.h, direct.h, kHidden), "scattered MMQ W1");
            if (w1 == 39) {
                for (int r = 0; r < kHidden; r += 97) {
                    double sum = 0;
                    for (int b = 0; b < kLatent / 32; ++b) {
                        float w[32];
                        halo::dequantize_mxfp4(first.data() + r * rb1 + b * 17, w);
                        // D4 groups four 32-value blocks, transposed over the input rows.
                        const auto* group_q = prompt_q8.data() + (b / 4) * total * 144;
                        float d;
                        std::memcpy(&d, group_q + (b % 4) * sizeof(float), sizeof(d));
                        const auto* x = group_q + 16 + (b % 4) * 32;
                        for (int j = 0; j < 32; ++j) sum += (double) w[j] * (int8_t) x[j] * d;
                    }
                    check(std::abs(direct.h[r] - sum) <= 2e-5 * (1 + std::abs(sum)), "MXFP4 prefill dot");
                }
            }
            check(ref.hq == direct.hq && std::any_of(ref.hq.begin(), ref.hq.end(), [](uint8_t v) { return v != 0; }),
                  "scattered MMQ fused quantized H");
            check(same_rows(ref.part, direct.part, kLatent), "scattered MMQ W2");
        }
        ++tested;
    }
    CHECK(cudaStreamDestroy(s));
    if (!tested) return 77;
    std::printf("native prompt group: PASS (%d pairs)\n", tested);
    return 0;
}
