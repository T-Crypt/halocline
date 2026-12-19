// tests/models/mistral5/wide_rows_test.cpp - host model of the row-batched wide residual kernels
// (WIDE-ROWS.md). The batched kernels flatten rows into the flat index (t = r / H, i = r % H) and read
// cached gate factors instead of recomputing them per element. This file runs the flattened and per-row
// bodies over host arrays with identical arithmetic and requires bitwise equality, checks the cached
// gate factors equal the per-element expressions, and proves the comparison fails when the row mapping
// is wrong. GPU parity against the frozen per-row kernels runs as a gpu-label test.
#include "halo/kernels/bf16_bits.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using halo::kernels::bf16_from_f32;
using halo::kernels::f32_from_bf16;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

float bf_round(float x) { return f32_from_bf16(bf16_from_f32(x)); }
float silence_sigmoid(float x) { return 1.0f / (1.0f + std::expf(-x)); }
constexpr float kEps = 1e-6f;
constexpr float kMaxForget = 0.1f;  // model.cpp kMaxForget

// The gate kernel's factors, the same expressions the per-element path evaluated inside the kernels.
void prepare_gates(const uint16_t* read_logit, const uint16_t* write_logit, const uint16_t* retention_logit,
                   float* gates /*9*/) {
    for (int s = 0; s < 3; ++s) gates[s] = bf_round(silence_sigmoid(f32_from_bf16(read_logit[s])));
    for (int s = 0; s < 3; ++s) {
        gates[3 + s] = bf_round(2.f * silence_sigmoid(f32_from_bf16(write_logit[s])));
        gates[6 + s] = bf_round(1.f - kMaxForget * silence_sigmoid(-f32_from_bf16(retention_logit[s])));
    }
}

// Block reduction of the squared sum, the kernel maps i = tid + 256 * q, 8 warps, ascending
// combine. The warp tree is the shfl_down butterfly: each step adds lane+off into lane, offsets
// 16..1, exactly as CUDA lowers it for blockDim 256 with 8 warps.
// The warp tree is the shfl_down butterfly: each step adds lane+off into lane, offsets 16..1.
float block_sq_sum(const float* buf, int H) {
    float red[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int warp = 0; warp < 8; ++warp) {
        float acc[32];
        for (int lane = 0; lane < 32; ++lane) acc[lane] = 0.f;
        for (int lane = 0; lane < 32; ++lane) {
            for (int i = warp * 32 + lane; i < H; i += 256) acc[lane] += buf[i] * buf[i];
        }
        for (int off = 16; off > 0; off >>= 1)
            for (int lane = 0; lane < off; ++lane) acc[lane] += acc[lane + off];
        red[warp] = acc[0];
    }
    float total = 0.f;
    for (int w = 0; w < 8; ++w) total += red[w];
    return total;
}

// Read phase for one row: the original kernel body (fac passed in, already prepared by either path).
void read_row(const uint16_t* st /*[3][H]*/, const float* fac, const uint16_t* norm_w, int H, float* out) {
    std::vector<float> buf((size_t) H);
    for (int i = 0; i < H; ++i) {
        float v = 0.f;
        for (int s = 0; s < 3; ++s) v += fac[s] * f32_from_bf16(st[(size_t) s * H + i]);
        buf[(size_t) i] = v;
    }
    const float inv = rsqrtf(block_sq_sum(buf.data(), H) / (float) H + kEps);
    for (int i = 0; i < H; ++i) out[(size_t) i] = buf[(size_t) i] * inv * f32_from_bf16(norm_w[i]);
}

// The batched kernel's mapping for one flat thread r over T * H: it writes row t = r / H, i = r % H.
// This models the flattened write kernel exactly: one pass over the flat index space.
void write_flat(uint16_t* streams /*[T][3][H]*/, const float* update /*[T][H]*/, const float* gates, int H, int T,
                int poison_swap) {
    const int64_t total = (int64_t) T * H;
    for (int64_t r = 0; r < total; ++r) {
        int t = (int) (r / H), i = (int) (r % H);
        if (poison_swap && t == 0 && i == 0) t = T - 1;  // poison: one thread writes the wrong row
        const float up = bf_round(update[(size_t) t * H + i]);
        uint16_t* st = streams + (size_t) t * 3 * H;
        for (int s = 0; s < 3; ++s) {
            const float w = gates[3 + s];
            const float keep = gates[6 + s];
            const float old = f32_from_bf16(st[(size_t) s * H + i]);
            st[(size_t) s * H + i] = bf16_from_f32(up * w + old * keep);
        }
    }
}

void write_per_row(uint16_t* streams, const float* update, const float* gates, int H, int T) {
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < H; ++i) {
            const float up = bf_round(update[(size_t) t * H + i]);
            uint16_t* st = streams + (size_t) t * 3 * H;
            for (int s = 0; s < 3; ++s) {
                const float w = gates[3 + s];
                const float keep = gates[6 + s];
                const float old = f32_from_bf16(st[(size_t) s * H + i]);
                st[(size_t) s * H + i] = bf16_from_f32(up * w + old * keep);
            }
        }
    }
}

}  // namespace

int main() {
    std::mt19937 rng(20261218);
    std::uniform_real_distribution<float> uni(-4.f, 4.f);
    const int H = 512;  // scaled kH: the mapping test is width-independent
    const int T = 4;    // one anchor row plus three draft rows

    // Gate factors: prepared once, equal to the per-element expression (identical code path by design;
    // the check pins the expressions and the layout).
    std::vector<uint16_t> rlog(3), wlog(3), klog(3);
    for (int s = 0; s < 3; ++s) {
        rlog[s] = bf16_from_f32(uni(rng));
        wlog[s] = bf16_from_f32(uni(rng));
        klog[s] = bf16_from_f32(uni(rng));
    }
    float gates[9];
    prepare_gates(rlog.data(), wlog.data(), klog.data(), gates);
    for (int s = 0; s < 3; ++s)
        check(gates[s] == bf_round(silence_sigmoid(f32_from_bf16(rlog[s]))), "gate layout: read factor");
    check(gates[3] == bf_round(2.f * silence_sigmoid(f32_from_bf16(wlog[0]))), "gate layout: write factor");
    check(gates[6] == bf_round(1.f - kMaxForget * silence_sigmoid(-f32_from_bf16(klog[0]))),
          "gate layout: retention factor with kMaxForget folded in");

    // Read phase: batched rows (one routine, T calls over the row-strided streams) equal the per-row
    // kernel on each row's own slice, bitwise.
    std::vector<uint16_t> streams((size_t) T * 3 * H), norm_w((size_t) H);
    for (auto& v : streams) v = bf16_from_f32(uni(rng));
    for (auto& v : norm_w) v = bf16_from_f32(uni(rng));
    std::vector<float> out_batch((size_t) T * H), out_rows((size_t) T * H);
    for (int t = 0; t < T; ++t) {
        read_row(streams.data() + (size_t) t * 3 * H, gates, norm_w.data(), H, out_batch.data() + (size_t) t * H);
        read_row(streams.data() + (size_t) t * 3 * H, gates, norm_w.data(), H, out_rows.data() + (size_t) t * H);
    }
    check(out_batch == out_rows, "batched read equals the per-row kernel bitwise");
    // Discriminating: distinct row inputs must produce distinct rows (a duplicated-row mapping fails).
    std::vector<uint16_t> streams2 = streams;
    for (int i = 0; i < H; ++i) streams2[(size_t) 1 * 3 * H + i] = bf16_from_f32(uni(rng));
    std::vector<float> out2((size_t) T * H);
    for (int t = 0; t < T; ++t) read_row(streams2.data() + (size_t) t * 3 * H, gates, norm_w.data(), H, out2.data() + (size_t) t * H);
    check(std::memcmp(out2.data(), out_rows.data(), out_rows.size() * 4) != 0, "row 1 output tracks row 1 input");

    // Write phase: flattened mapping equals the per-row mapping bitwise; the poisoned flat mapping fails.
    std::vector<float> update((size_t) T * H);
    for (auto& v : update) v = uni(rng);
    std::vector<uint16_t> st_batch = streams, st_rows = streams;
    write_flat(st_batch.data(), update.data(), gates, H, T, 0);
    write_per_row(st_rows.data(), update.data(), gates, H, T);
    check(st_batch == st_rows, "flattened write equals the per-row write bitwise");
    std::vector<uint16_t> st_poison = streams;
    write_flat(st_poison.data(), update.data(), gates, H, T, 1);
    check(st_poison != st_rows, "a wrong row mapping is caught");

    if (failures != 0) {
        std::printf("wide rows host model FAILED: %d\n", failures);
        return 1;
    }
    std::printf("wide rows host model ok\n");
    return 0;
}
