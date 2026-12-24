// tests/models/mistral5/fp8_cache_gpu_test.cpp - GPU parity of the --kv fp8 cache kernels against the CPU reference.
// Run on the card: mistral5_fp8_cache_gpu_test.
#include "halo/models/mistral5/fp8_cache.hpp"
#include "halo/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
using namespace halo::models::mistral5;
using namespace halo::models::mistral5::fp8;
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
bool cuda_ok(const char* what) {
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::printf("FAIL %s: %s\n", what, cudaGetErrorString(e));
        ++failures;
        return false;
    }
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("starting fp8 cache GPU parity test\n");
    // 1. 528-byte KV row, byte-for-byte against the CPU helper
    {
        std::vector<float> k(256), v(256);
        for (int i = 0; i < 256; ++i) {
            k[i] = std::sin((float) i * 0.37f) * 3.0f;
            v[i] = std::cos((float) i * 0.11f) * 0.004f;
        }
        std::vector<float> dk(256), dv(256);
        float *dk_d = nullptr, *dv_d = nullptr;
        uint8_t* cache_d = nullptr;
        check(cudaMalloc(&dk_d, 256 * 4) == cudaSuccess && cudaMalloc(&dv_d, 256 * 4) == cudaSuccess &&
              cudaMalloc(&cache_d, 4 * kKvRowBytes) == cudaSuccess, "allocate KV buffers");
        check(cudaMemcpy(dk_d, k.data(), 256 * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(dv_d, v.data(), 256 * 4, cudaMemcpyHostToDevice) == cudaSuccess, "upload K/V");
        kernels::store_sparse_kv_fp8(cache_d, 3, dk_d, dv_d, nullptr);
        if (cuda_ok("store_sparse_kv_fp8")) {
            std::vector<uint8_t> row(kKvRowBytes);
            check(cudaMemcpy(row.data(), cache_d + 3 * kKvRowBytes, kKvRowBytes, cudaMemcpyDeviceToHost) == cudaSuccess,
                  "download KV row");
            std::vector<uint8_t> want(kKvRowBytes);
            quantize_kv_row(k.data(), v.data(), want.data());
            check(std::memcmp(row.data(), want.data(), kKvRowBytes) == 0,
                  "528-byte KV row matches CPU quantization byte for byte");
            dequantize_kv_row(row.data(), dk.data(), dv.data());
            float maxerr_k = 0.0f, maxerr_v = 0.0f;
            for (int i = 0; i < 256; ++i) {
                maxerr_k = std::fmax(maxerr_k, std::fabs(dk[i] - k[i]));
                maxerr_v = std::fmax(maxerr_v, std::fabs(dv[i] - v[i]));
            }
            // K values are ~3.0 with scale 2^-7 (E4M3 half-step 0.125 plus BF16 input rounding up to 0.0078);
            // V values are ~0.004 (half-step 0.000244 plus BF16 rounding). CPU measurement: 0.1303 and 0.000128.
            check(maxerr_k <= 0.15f && maxerr_v <= 0.0003f, "dequantized KV stays within one E4M3 half-step of the source");
        }
        cudaFree(dk_d); cudaFree(dv_d); cudaFree(cache_d);
    }
    // 2. 132-byte indexer K row (fused LayerNorm + BF16 rounding + FP8)
    {
        std::vector<float> raw(128);
        for (int i = 0; i < 128; ++i) raw[i] = (float) (i - 64) * 0.25f + 0.5f;
        std::vector<uint16_t> w(128, 0x3F80), b(128, 0x0000);
        for (int i = 0; i < 128; ++i) w[i] = (uint16_t) (0x3F80 + (i % 5));
        float *raw_d = nullptr;
        uint16_t *w_d = nullptr, *b_d = nullptr;
        uint8_t* cache_d = nullptr;
        check(cudaMalloc(&raw_d, 128 * 4) == cudaSuccess && cudaMalloc(&w_d, 128 * 2) == cudaSuccess &&
              cudaMalloc(&b_d, 128 * 2) == cudaSuccess && cudaMalloc(&cache_d, kIndexerRowBytes) == cudaSuccess,
              "allocate indexer buffers");
        check(cudaMemcpy(raw_d, raw.data(), 128 * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(w_d, w.data(), 128 * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(b_d, b.data(), 128 * 2, cudaMemcpyHostToDevice) == cudaSuccess, "upload indexer K inputs");
        kernels::store_indexer_k_norm_fp8(raw_d, w_d, b_d, 1e-6f, kIndexerAmaxFloor, cache_d, nullptr);
        if (cuda_ok("store_indexer_k_norm_fp8")) {
            std::vector<uint8_t> row(kIndexerRowBytes);
            check(cudaMemcpy(row.data(), cache_d, kIndexerRowBytes, cudaMemcpyDeviceToHost) == cudaSuccess, "download indexer row");
            std::vector<uint8_t> want(kIndexerRowBytes);
            quantize_indexer_norm_row(raw.data(), w.data(), b.data(), 1e-6f, want.data());
            // GPU float reductions vs CPU double mean/var may shift a code by one near a boundary; compare scale and
            // dequantized values within one E4M3 quantum.
            float rs, ws;
            std::memcpy(&rs, row.data() + 128, 4);
            std::memcpy(&ws, want.data() + 128, 4);
            check(rs == ws, "indexer row scale matches CPU helper");
            std::vector<float> a(128), bv(128);
            dequantize_indexer_row(row.data(), a.data());
            dequantize_indexer_row(want.data(), bv.data());
            float maxerr = 0.0f;
            for (int i = 0; i < 128; ++i) maxerr = std::fmax(maxerr, std::fabs(a[i] - bv[i]));
            check(maxerr <= rs * 1.1f, "indexer dequantized row within one quantum of CPU reference");
        }
        cudaFree(raw_d); cudaFree(w_d); cudaFree(b_d); cudaFree(cache_d);
    }
    // 3. FP8 indexer scores: q quantization + score kernel against a CPU reference
    {
        const int n = 5, heads = 4;
        std::vector<float> q(heads * 128), w(heads);
        for (int h = 0; h < heads; ++h) {
            w[h] = 0.25f + 0.1f * h;
            for (int d = 0; d < 128; ++d) q[h * 128 + d] = std::sin((float) (h * 31 + d) * 0.13f) * (1.0f + 0.2f * h);
        }
        std::vector<float> raw(128);
        std::vector<uint16_t> nw(128, 0x3F80), nb(128, 0);
        for (int i = 0; i < 128; ++i) raw[i] = std::cos((float) i * 0.07f) * 2.0f;
        std::vector<uint8_t> rows_host((size_t) n * kIndexerRowBytes, 0);
        for (int t = 0; t < n; ++t) {
            for (int d = 0; d < 128; ++d) raw[d] = std::cos((float) (t * 128 + d) * 0.07f) * 2.0f;
            quantize_indexer_norm_row(raw.data(), nw.data(), nb.data(), 1e-6f, rows_host.data() + (size_t) t * kIndexerRowBytes);
        }
        // CPU q quantization and weights_out
        std::vector<uint8_t> q_codes_cpu(heads * 128);
        std::vector<float> w_out_cpu(heads);
        for (int h = 0; h < heads; ++h) {
            float amax = 0.0f;
            for (int d = 0; d < 128; ++d) amax = std::fmax(amax, std::fabs(bf_round(q[h * 128 + d])));
            const Scale s = scale_from_amax(amax, kIndexerAmaxFloor);
            w_out_cpu[h] = bf_round(w[h]) * s.scale * 0.044194173824159216f;
            for (int d = 0; d < 128; ++d)
                q_codes_cpu[h * 128 + d] = e4m3_from_float(std::clamp(bf_round(q[h * 128 + d]) * s.quant_scale, -kFp8Max, kFp8Max));
        }
        float scores_cpu[5] = {0};
        for (int t = 0; t < n; ++t) {
            const uint8_t* row = rows_host.data() + (size_t) t * kIndexerRowBytes;
            float ks;
            std::memcpy(&ks, row + 128, 4);
            float total = 0.0f;
            for (int h = 0; h < heads; ++h) {
                float dot = 0.0f;
                for (int d = 0; d < 128; ++d)
                    dot += e4m3_to_float(q_codes_cpu[h * 128 + d]) * e4m3_to_float(row[d]);
                total += std::fmax(dot * ks, 0.0f) * w_out_cpu[h];
            }
            scores_cpu[t] = total;
        }
        float *q_d = nullptr, *w_d = nullptr, *scores_d = nullptr;
        uint8_t *qc_d = nullptr, *qc_out_d = nullptr, *cache_d = nullptr;
        float* wo_d = nullptr;
        check(cudaMalloc(&q_d, heads * 128 * 4) == cudaSuccess && cudaMalloc(&w_d, heads * 4) == cudaSuccess &&
              cudaMalloc(&qc_d, heads * 128) == cudaSuccess && cudaMalloc(&wo_d, heads * 4) == cudaSuccess &&
              cudaMalloc(&qc_out_d, heads * 128) == cudaSuccess && cudaMalloc(&scores_d, n * 4) == cudaSuccess &&
              cudaMalloc(&cache_d, (size_t) n * kIndexerRowBytes) == cudaSuccess, "allocate indexer score buffers");
        check(cudaMemcpy(q_d, q.data(), heads * 128 * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(w_d, w.data(), heads * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(cache_d, rows_host.data(), rows_host.size(), cudaMemcpyHostToDevice) == cudaSuccess,
              "upload indexer score inputs");
        kernels::quantize_indexer_q_fp8(q_d, w_d, 1, heads, 0.044194173824159216f, kIndexerAmaxFloor, qc_d, wo_d, nullptr);
        kernels::indexer_scores_fp8(qc_d, wo_d, cache_d, n, heads, 128, scores_d, nullptr);
        if (cuda_ok("quantize_indexer_q_fp8/indexer_scores_fp8")) {
            std::vector<uint8_t> qc(heads * 128);
            std::vector<float> wo(heads), got(n);
            check(cudaMemcpy(qc.data(), qc_d, qc.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                  cudaMemcpy(wo.data(), wo_d, wo.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                  cudaMemcpy(got.data(), scores_d, n * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
                  "download indexer score outputs");
            check(qc == q_codes_cpu, "FP8 query codes match CPU helper");
            float wmax = 0.0f, smax = 0.0f;
            for (int h = 0; h < heads; ++h) wmax = std::fmax(wmax, std::fabs(wo[h] - w_out_cpu[h]));
            for (int t = 0; t < n; ++t) smax = std::fmax(smax, std::fabs(got[t] - scores_cpu[t]));
            check(wmax <= 1e-6f, "folded head weights match CPU helper");
            check(smax <= 1e-3f * (1.0f + std::fabs(scores_cpu[0])), "FP8 indexer scores match CPU reference");
        }
        cudaFree(q_d); cudaFree(w_d); cudaFree(qc_d); cudaFree(wo_d); cudaFree(qc_out_d);
        cudaFree(scores_d); cudaFree(cache_d);
    }
    // 4. FP8 sparse attention against a CPU reference
    {
        const int n = 4, idx_n = 3;
        const int idx_vals[idx_n] = {0, 2, 3};
        std::vector<uint8_t> rows_host((size_t) n * kKvRowBytes, 0);
        std::vector<float> k(256), v(256);
        for (int t = 0; t < n; ++t) {
            for (int d = 0; d < 256; ++d) {
                k[d] = std::sin((float) (t * 256 + d) * 0.05f);
                v[d] = std::cos((float) (t * 256 + d) * 0.03f) * 0.5f;
            }
            quantize_kv_row(k.data(), v.data(), rows_host.data() + (size_t) t * kKvRowBytes);
        }
        std::vector<float> q(16 * 256);
        for (int d = 0; d < 16 * 256; ++d) q[d] = std::sin((float) d * 0.021f);
        // CPU reference (same formula as the kernel)
        std::vector<float> out_cpu(16 * 256, 0.0f);
        for (int h = 0; h < 16; ++h) {
            float scores[idx_n], mx = -1e30f;
            for (int j = 0; j < idx_n; ++j) {
                const uint8_t* row = rows_host.data() + (size_t) idx_vals[j] * kKvRowBytes;
                float ks[4];
                std::memcpy(ks, row + 512, 16);
                float d0 = 0, d1 = 0;
                for (int d = 0; d < 128; ++d) {
                    d0 += bf_round(q[h * 256 + d]) * e4m3_to_float(row[d]);
                    d1 += bf_round(q[h * 256 + 128 + d]) * e4m3_to_float(row[128 + d]);
                }
                scores[j] = (d0 * ks[0] + d1 * ks[1]) * (1.0f / 16.0f);
                mx = std::fmax(mx, scores[j]);
            }
            float sum = 0;
            for (int j = 0; j < idx_n; ++j) sum += std::exp(scores[j] - mx);
            for (int d = 0; d < 256; ++d) {
                float acc = 0;
                for (int j = 0; j < idx_n; ++j) {
                    const uint8_t* row = rows_host.data() + (size_t) idx_vals[j] * kKvRowBytes;
                    float vs;
                    std::memcpy(&vs, row + 512 + 8 + (d >= 128 ? 4 : 0), 4);
                    acc += (std::exp(scores[j] - mx) / sum) * vs * e4m3_to_float(row[256 + d]);
                }
                out_cpu[h * 256 + d] = acc;
            }
        }
        float* q_d = nullptr; uint8_t* cache_d = nullptr; float* out_d = nullptr; int32_t* idx_d = nullptr;
        check(cudaMalloc(&q_d, q.size() * 4) == cudaSuccess && cudaMalloc(&cache_d, rows_host.size()) == cudaSuccess &&
              cudaMalloc(&out_d, out_cpu.size() * 4) == cudaSuccess && cudaMalloc(&idx_d, idx_n * 4) == cudaSuccess,
              "allocate attention buffers");
        check(cudaMemcpy(q_d, q.data(), q.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(cache_d, rows_host.data(), rows_host.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(idx_d, idx_vals, idx_n * 4, cudaMemcpyHostToDevice) == cudaSuccess, "upload attention inputs");
        kernels::sparse_attn_fp8(q_d, cache_d, idx_d, idx_n, 16, 1.0f / 16.0f, out_d, nullptr);
        if (cuda_ok("sparse_attn_fp8")) {
            std::vector<float> got(out_cpu.size());
            check(cudaMemcpy(got.data(), out_d, got.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "download attention");
            float maxerr = 0.0f;
            for (size_t i = 0; i < got.size(); ++i) maxerr = std::fmax(maxerr, std::fabs(got[i] - out_cpu[i]));
            check(maxerr <= 1e-5f, "FP8 sparse attention matches CPU reference");
        }
        cudaFree(q_d); cudaFree(cache_d); cudaFree(out_d); cudaFree(idx_d);
    }
    // 5. multi-row FP8 indexer scoring tiles are bitwise equal to one call per row
    {
        constexpr int n_rows = 9, n_base = 5, n_inc = 3, heads = 4, head_dim = 128;
        constexpr int n_cache = n_base + (n_rows - 1) * n_inc, score_stride = 64;
        std::vector<uint8_t> q_codes((size_t) n_rows * heads * head_dim);
        std::vector<float> weights((size_t) n_rows * heads);
        for (size_t i = 0; i < q_codes.size(); ++i) q_codes[i] = (uint8_t) ((i * 37 + 11) % 0x7e);
        for (size_t i = 0; i < weights.size(); ++i) weights[i] = std::sin((float) i * 0.17f);
        std::vector<uint8_t> cache((size_t) n_cache * kIndexerRowBytes, 0);
        for (int s = 0; s < n_cache; ++s) {
            uint8_t* row = cache.data() + (size_t) s * kIndexerRowBytes;
            for (int d = 0; d < kIndexerDim; ++d) row[d] = (uint8_t) ((s * 13 + d * 7 + 3) % 0x7e);
            const float scale = 0.5f + 0.01f * (float) (s % 7);
            std::memcpy(row + kIndexerDim, &scale, sizeof(scale));
        }
        uint8_t *q_d = nullptr, *cache_d = nullptr;
        float *w_d = nullptr, *single_d = nullptr, *rows_d = nullptr;
        check(cudaMalloc(&q_d, q_codes.size()) == cudaSuccess && cudaMalloc(&cache_d, cache.size()) == cudaSuccess &&
                  cudaMalloc(&w_d, weights.size() * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&single_d, (size_t) n_rows * score_stride * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&rows_d, (size_t) n_rows * score_stride * sizeof(float)) == cudaSuccess,
              "allocate FP8 row score buffers");
        check(cudaMemcpy(q_d, q_codes.data(), q_codes.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(cache_d, cache.data(), cache.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(w_d, weights.data(), weights.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
              "upload FP8 row score inputs");
        for (int r = 0; r < n_rows; ++r)
            kernels::indexer_scores_fp8(q_d + (size_t) r * 512, w_d + (size_t) r * 4, cache_d,
                                        n_base + r * n_inc, heads, head_dim,
                                        single_d + (size_t) r * score_stride, nullptr);
        kernels::indexer_scores_fp8_rows(q_d, w_d, 512, 4, cache_d, n_base, n_inc, n_rows, heads, head_dim,
                                         rows_d, score_stride, nullptr);
        if (cuda_ok("indexer_scores_fp8_rows")) {
            std::vector<float> single((size_t) n_rows * score_stride), rows((size_t) n_rows * score_stride);
            check(cudaMemcpy(single.data(), single_d, single.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(rows.data(), rows_d, rows.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "download FP8 row scores");
            float max_diff = 0.f, max_abs = 0.f;
            for (int r = 0; r < n_rows; ++r)
                for (int i = 0; i < n_base + r * n_inc; ++i) {
                    const float a = single[(size_t) r * score_stride + (size_t) i];
                    const float b = rows[(size_t) r * score_stride + (size_t) i];
                    max_abs = std::fmax(max_abs, std::fabs(a));
                    max_diff = std::fmax(max_diff, std::fabs(a - b));
                }
            check(max_diff <= 2e-5f * (1.f + max_abs), "multi-row FP8 indexer scores match single-row calls");
        }
        cudaFree(q_d); cudaFree(cache_d); cudaFree(w_d); cudaFree(single_d); cudaFree(rows_d);
    }
    // 5b. tensor-core multi-row FP8 indexer scores match the scalar row kernel
    {
        constexpr int n_rows = 33, n_base = 5, n_inc = 1, heads = 4, head_dim = 128;
        constexpr int n_cache = n_base + (n_rows - 1) * n_inc, score_stride = 64;
        std::vector<uint8_t> q_codes((size_t) n_rows * heads * head_dim);
        std::vector<float> weights((size_t) n_rows * heads);
        for (size_t i = 0; i < q_codes.size(); ++i) q_codes[i] = (uint8_t) ((i * 37 + 11) % 0x7e);
        for (size_t i = 0; i < weights.size(); ++i) weights[i] = std::sin((float) i * 0.17f);
        std::vector<uint8_t> cache((size_t) n_cache * kIndexerRowBytes, 0);
        for (int s = 0; s < n_cache; ++s) {
            uint8_t* row = cache.data() + (size_t) s * kIndexerRowBytes;
            for (int d = 0; d < kIndexerDim; ++d) row[d] = (uint8_t) ((s * 13 + d * 7 + 3) % 0x7e);
            const float scale = 0.5f + 0.01f * (float) (s % 7);
            std::memcpy(row + kIndexerDim, &scale, sizeof(scale));
        }
        uint8_t *q_d = nullptr, *cache_d = nullptr;
        float *w_d = nullptr, *ref_d = nullptr, *tc_d = nullptr;
        check(cudaMalloc(&q_d, q_codes.size()) == cudaSuccess && cudaMalloc(&cache_d, cache.size()) == cudaSuccess &&
                  cudaMalloc(&w_d, weights.size() * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&ref_d, (size_t) n_rows * score_stride * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&tc_d, (size_t) n_rows * score_stride * sizeof(float)) == cudaSuccess,
              "allocate TC FP8 row score buffers");
        check(cudaMemcpy(q_d, q_codes.data(), q_codes.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(cache_d, cache.data(), cache.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(w_d, weights.data(), weights.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
              "upload TC FP8 row score inputs");
        kernels::indexer_scores_fp8_rows(q_d, w_d, 512, 4, cache_d, n_base, n_inc, n_rows, heads, head_dim,
                                         ref_d, score_stride, nullptr);
        kernels::indexer_scores_fp8_rows_tc(q_d, w_d, 512, 4, cache_d, n_base, n_inc, n_rows,
                                            tc_d, score_stride, nullptr);
        if (cuda_ok("indexer_scores_fp8_rows_tc")) {
            std::vector<float> ref((size_t) n_rows * score_stride), tc((size_t) n_rows * score_stride);
            check(cudaMemcpy(ref.data(), ref_d, ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(tc.data(), tc_d, tc.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "download TC FP8 row scores");
            float max_diff = 0.f, max_abs = 0.f;
            for (int r = 0; r < n_rows; ++r)
                for (int i = 0; i < n_base + r * n_inc; ++i) {
                    const float a = ref[(size_t) r * score_stride + (size_t) i];
                    const float b = tc[(size_t) r * score_stride + (size_t) i];
                    max_abs = std::fmax(max_abs, std::fabs(a));
                    max_diff = std::fmax(max_diff, std::fabs(a - b));
                }
            check(std::isfinite(max_diff) && max_diff <= 2e-5f * (1.f + max_abs),
                  "TC multi-row FP8 indexer scores match scalar rows");
        }
        cudaFree(q_d); cudaFree(cache_d); cudaFree(w_d); cudaFree(ref_d); cudaFree(tc_d);
    }
    // 6. batched FP8 sparse attention is bitwise equal to one call per row
    {
        constexpr int n = 4, heads = 16, head_dim = 256, k_base = 2, idx_stride = 2048;
        std::vector<uint8_t> rows_host((size_t) n * kKvRowBytes, 0);
        for (int r = 0; r < n; ++r) {
            std::vector<float> k(256), v(256);
            for (int d = 0; d < 256; ++d) {
                k[d] = std::sin((float) (r * 257 + d) * 0.04f);
                v[d] = std::cos((float) (r * 131 + d) * 0.025f) * 0.5f;
            }
            quantize_kv_row(k.data(), v.data(), rows_host.data() + (size_t) r * kKvRowBytes);
        }
        for (const int n_rows : {3, 9, 33, 65}) {
            std::vector<float> q((size_t) n_rows * heads * head_dim);
            for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin((float) i * 0.019f);
            std::vector<int32_t> idx((size_t) n_rows * idx_stride, 0);
            for (int r = 0; r < n_rows; ++r)
                for (int j = 0; j < k_base + r; ++j) idx[(size_t) r * idx_stride + j] = (r + j * 3) % n;
            float *q_d = nullptr, *single_d = nullptr, *batch_d = nullptr;
            uint8_t* cache_d = nullptr;
            int32_t* idx_d = nullptr;
            check(cudaMalloc(&q_d, q.size() * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&cache_d, rows_host.size()) == cudaSuccess &&
                      cudaMalloc(&idx_d, idx.size() * sizeof(int32_t)) == cudaSuccess &&
                      cudaMalloc(&single_d, q.size() * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&batch_d, q.size() * sizeof(float)) == cudaSuccess,
                  "allocate FP8 batched attention buffers");
            check(cudaMemcpy(q_d, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(cache_d, rows_host.data(), rows_host.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(idx_d, idx.data(), idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess,
                  "upload FP8 batched attention inputs");
            for (int r = 0; r < n_rows; ++r)
                kernels::sparse_attn_fp8(q_d + (size_t) r * heads * head_dim, cache_d,
                                         idx_d + (size_t) r * idx_stride, k_base + r, heads, 1.0f / 16.0f,
                                         single_d + (size_t) r * heads * head_dim, nullptr);
            kernels::sparse_attn_fp8_batch(q_d, cache_d, 0, idx_d, k_base, n_rows, heads, 1.0f / 16.0f, batch_d,
                                           nullptr);
            if (cuda_ok("sparse_attn_fp8_batch")) {
                std::vector<float> single(q.size()), batch(q.size());
                check(cudaMemcpy(single.data(), single_d, single.size() * sizeof(float),
                                 cudaMemcpyDeviceToHost) == cudaSuccess &&
                          cudaMemcpy(batch.data(), batch_d, batch.size() * sizeof(float),
                                     cudaMemcpyDeviceToHost) == cudaSuccess,
                      "download FP8 batched attention");
                check(std::memcmp(single.data(), batch.data(), single.size() * sizeof(float)) == 0,
                      "batched FP8 sparse attention is bitwise equal to single-row calls");
            }
            cudaFree(q_d); cudaFree(cache_d); cudaFree(idx_d); cudaFree(single_d); cudaFree(batch_d);
        }
    }
    // 6b. online prompt FP8 attention against the batch kernel (FP32 tolerance from online softmax order)
    {
        constexpr int n_keys = 1024, n_rows = 33, heads = 16, head_dim = 256, k_base = 300, idx_stride = 2048;
        std::vector<uint8_t> rows_host((size_t) n_keys * kKvRowBytes, 0);
        for (int r = 0; r < n_keys; ++r) {
            std::vector<float> k(256), v(256);
            for (int d = 0; d < 256; ++d) {
                k[d] = std::sin((float) (r * 257 + d) * 0.04f);
                v[d] = std::cos((float) (r * 131 + d) * 0.025f) * 0.5f;
            }
            quantize_kv_row(k.data(), v.data(), rows_host.data() + (size_t) r * kKvRowBytes);
        }
        std::vector<float> q((size_t) n_rows * heads * head_dim);
        for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin((float) i * 0.019f);
        std::vector<int32_t> idx((size_t) n_rows * idx_stride, 0);
        for (int r = 0; r < n_rows; ++r)
            for (int j = 0; j < k_base + r; ++j) idx[(size_t) r * idx_stride + j] = (r * 7 + j * 3) % n_keys;
        float *q_d = nullptr, *batch_d = nullptr, *online_d = nullptr, *split_d = nullptr;
        float *part_out_d = nullptr, *part_m_d = nullptr, *part_l_d = nullptr;
        uint8_t* cache_d = nullptr;
        int32_t* idx_d = nullptr;
        constexpr int splits = 3;
        check(cudaMalloc(&q_d, q.size() * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&cache_d, rows_host.size()) == cudaSuccess &&
                  cudaMalloc(&idx_d, idx.size() * sizeof(int32_t)) == cudaSuccess &&
                  cudaMalloc(&batch_d, q.size() * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&online_d, q.size() * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&split_d, q.size() * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&part_out_d, (size_t) n_rows * splits * heads * head_dim * sizeof(float)) ==
                      cudaSuccess &&
                  cudaMalloc(&part_m_d, (size_t) n_rows * splits * heads * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&part_l_d, (size_t) n_rows * splits * heads * sizeof(float)) == cudaSuccess,
              "allocate online FP8 attention buffers");
        check(cudaMemcpy(q_d, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(cache_d, rows_host.data(), rows_host.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(idx_d, idx.data(), idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess,
              "upload online FP8 attention inputs");
        kernels::sparse_attn_fp8_batch(q_d, cache_d, 0, idx_d, k_base, n_rows, heads, 1.0f / 16.0f, batch_d, nullptr);
        kernels::sparse_attn_fp8_online(q_d, cache_d, 0, idx_d, k_base, n_rows, heads, 1.0f / 16.0f, online_d, nullptr);
        if (cuda_ok("sparse_attn_fp8_online")) {
            std::vector<float> batch(q.size()), online(q.size());
            check(cudaMemcpy(batch.data(), batch_d, batch.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(online.data(), online_d, online.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                          cudaSuccess,
                  "download online FP8 attention");
            float max_diff = 0.0f, max_ref = 0.0f;
            for (size_t i = 0; i < batch.size(); ++i) {
                max_diff = std::fmax(max_diff, std::fabs(batch[i] - online[i]));
                max_ref = std::fmax(max_ref, std::fabs(batch[i]));
            }
            check(std::isfinite(max_diff) && max_diff <= 2e-4f * (1.0f + max_ref),
                  "online FP8 sparse attention matches batch reference");
            if (!(max_diff <= 2e-4f * (1.0f + max_ref)))
                std::printf("  online max_diff=%g max_ref=%g\n", max_diff, max_ref);

            kernels::sparse_attn_fp8_online_split(q_d, cache_d, 0, idx_d, k_base, n_rows, heads, 1.0f / 16.0f,
                                                  part_out_d, part_m_d, part_l_d, splits, split_d, nullptr);
            if (cuda_ok("sparse_attn_fp8_online_split")) {
                std::vector<float> split(q.size());
                check(cudaMemcpy(split.data(), split_d, split.size() * sizeof(float), cudaMemcpyDeviceToHost) ==
                          cudaSuccess,
                      "download split online FP8 attention");
                float split_diff = 0.0f, split_ref = 0.0f;
                for (size_t i = 0; i < online.size(); ++i) {
                    split_diff = std::fmax(split_diff, std::fabs(online[i] - split[i]));
                    split_ref = std::fmax(split_ref, std::fabs(online[i]));
                }
                check(std::isfinite(split_diff) && split_diff <= 2e-4f * (1.0f + split_ref),
                      "split online FP8 attention matches single-split reference");
                if (!(split_diff <= 2e-4f * (1.0f + split_ref)))
                    std::printf("  split online max_diff=%g max_ref=%g\n", split_diff, split_ref);
            }
        }
        cudaFree(q_d); cudaFree(cache_d); cudaFree(idx_d); cudaFree(batch_d); cudaFree(online_d); cudaFree(split_d);
        cudaFree(part_out_d); cudaFree(part_m_d); cudaFree(part_l_d);
    }
    if (argc > 1 && std::string(argv[1]) == "--bench-attn") {
        constexpr int n_keys = 2048, n_rows = 128, heads = 16, head_dim = 256, k_base = 1920, idx_stride = 2048;
        std::vector<uint8_t> rows_host((size_t) n_keys * kKvRowBytes, 0);
        for (int r = 0; r < n_keys; ++r) {
            std::vector<float> k(256), v(256);
            for (int d = 0; d < 256; ++d) {
                k[d] = std::sin((float) (r * 257 + d) * 0.04f);
                v[d] = std::cos((float) (r * 131 + d) * 0.025f) * 0.5f;
            }
            quantize_kv_row(k.data(), v.data(), rows_host.data() + (size_t) r * kKvRowBytes);
        }
        std::vector<float> q((size_t) n_rows * heads * head_dim);
        for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin((float) i * 0.019f);
        std::vector<int32_t> idx((size_t) n_rows * idx_stride, 0);
        for (int r = 0; r < n_rows; ++r)
            for (int j = 0; j < k_base + r; ++j) idx[(size_t) r * idx_stride + j] = (r * 7 + j * 3) % n_keys;
        float *q_d = nullptr, *batch_d = nullptr, *online_d = nullptr;
        uint8_t* cache_d = nullptr;
        int32_t* idx_d = nullptr;
        if (cudaMalloc(&q_d, q.size() * 4) != cudaSuccess || cudaMalloc(&cache_d, rows_host.size()) != cudaSuccess ||
            cudaMalloc(&idx_d, idx.size() * 4) != cudaSuccess || cudaMalloc(&batch_d, q.size() * 4) != cudaSuccess ||
            cudaMalloc(&online_d, q.size() * 4) != cudaSuccess) {
            std::printf("SKIP bench-attn allocation\n");
            return 0;
        }
        cudaMemcpy(q_d, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(cache_d, rows_host.data(), rows_host.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(idx_d, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice);
        cudaEvent_t a, b;
        cudaEventCreate(&a); cudaEventCreate(&b);
        for (int kind = 0; kind < 2; ++kind) {
            for (int it = 0; it < 2; ++it) {
                if (kind == 0)
                    kernels::sparse_attn_fp8_batch(q_d, cache_d, 0, idx_d, k_base, n_rows, heads, 1.0f / 16.0f, batch_d, nullptr);
                else
                    kernels::sparse_attn_fp8_online(q_d, cache_d, 0, idx_d, k_base, n_rows, heads, 1.0f / 16.0f, online_d, nullptr);
            }
            cudaDeviceSynchronize();
            cudaEventRecord(a);
            for (int it = 0; it < 10; ++it) {
                if (kind == 0)
                    kernels::sparse_attn_fp8_batch(q_d, cache_d, 0, idx_d, k_base, n_rows, heads, 1.0f / 16.0f, batch_d, nullptr);
                else
                    kernels::sparse_attn_fp8_online(q_d, cache_d, 0, idx_d, k_base, n_rows, heads, 1.0f / 16.0f, online_d, nullptr);
            }
            cudaEventRecord(b);
            cudaEventSynchronize(b);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, a, b);
            std::printf("%s: %.2f ms / 10 calls\n", kind == 0 ? "batch" : "online", ms);
        }
        cudaFree(q_d); cudaFree(cache_d); cudaFree(idx_d); cudaFree(batch_d); cudaFree(online_d);
        return 0;
    }
    // 7. split-key FP8 sparse attention matches the batch kernel including empty splits.
    {
        constexpr int rows = 4, heads = 16, head_dim = 256, cache_cells = 16, k_base = 5;
        std::vector<uint8_t> rows_host((size_t) cache_cells * kKvRowBytes, 0);
        for (int s = 0; s < cache_cells; ++s) {
            std::vector<float> k(256), v(256);
            for (int d = 0; d < 256; ++d) {
                k[d] = std::sin((float) (s * 131 + d) * 0.035f) * 0.7f;
                v[d] = std::cos((float) (s * 97 + d) * 0.021f) * 0.3f;
            }
            quantize_kv_row(k.data(), v.data(), rows_host.data() + (size_t) s * kKvRowBytes);
        }
        std::vector<float> q((size_t) rows * heads * head_dim);
        for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin((float) i * 0.017f) * 0.5f;
        std::vector<int32_t> idx((size_t) rows * 2048, 0);
        for (int r = 0; r < rows; ++r)
            for (int j = 0; j < k_base + r; ++j) idx[(size_t) r * 2048 + j] = (r * 5 + j * 3) % cache_cells;
        uint8_t* cache_d = nullptr;
        float *q_d = nullptr, *batch_d = nullptr, *split_d = nullptr, *po = nullptr, *pm = nullptr, *pl = nullptr;
        int32_t* idx_d = nullptr;
        check(cudaMalloc(&cache_d, rows_host.size()) == cudaSuccess &&
                  cudaMalloc(&q_d, q.size() * 4) == cudaSuccess &&
                  cudaMalloc(&idx_d, idx.size() * 4) == cudaSuccess &&
                  cudaMalloc(&batch_d, q.size() * 4) == cudaSuccess &&
                  cudaMalloc(&split_d, q.size() * 4) == cudaSuccess &&
                  cudaMalloc(&po, (size_t) rows * heads * 8 * 256 * 4) == cudaSuccess &&
                  cudaMalloc(&pm, (size_t) rows * heads * 8 * 4) == cudaSuccess &&
                  cudaMalloc(&pl, (size_t) rows * heads * 8 * 4) == cudaSuccess,
              "allocate split attention buffers");
        check(cudaMemcpy(cache_d, rows_host.data(), rows_host.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(q_d, q.data(), q.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(idx_d, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess,
              "upload split attention inputs");
        kernels::sparse_attn_fp8_batch(q_d, cache_d, 0, idx_d, k_base, rows, heads, 1.0f / 16.0f, batch_d, nullptr);
        kernels::sparse_attn_fp8_split(q_d, cache_d, 0, idx_d, k_base, rows, heads, 1.0f / 16.0f, po, pm, pl, 8,
                                       split_d, nullptr);
        if (cuda_ok("sparse_attn_fp8_split")) {
            std::vector<float> a(q.size()), b(q.size());
            check(cudaMemcpy(a.data(), batch_d, a.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(b.data(), split_d, b.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
                  "download split attention");
            float max_abs = 0.f, max_ref = 0.f;
            for (size_t i = 0; i < a.size(); ++i) {
                max_abs = std::fmax(max_abs, std::fabs(a[i] - b[i]));
                max_ref = std::fmax(max_ref, std::fabs(a[i]));
            }
            check(max_abs <= 2e-5f * (1.f + max_ref), "split attention matches batch attention");
        }
        cudaFree(cache_d); cudaFree(q_d); cudaFree(idx_d); cudaFree(batch_d); cudaFree(split_d);
        cudaFree(po); cudaFree(pm); cudaFree(pl);
    }
    // 8. recent-window KV ring serves tagged rows from VRAM and falls back to host for evicted ones.
    {
        constexpr int prefix = 4, ring = 64, tail = 256, stored_rows = 100;
        std::vector<uint8_t> prefix_ref((size_t) prefix * kKvRowBytes), host_ref((size_t) tail * kKvRowBytes);
        uint8_t *dev = nullptr, *host = nullptr, *scratch = nullptr;
        int32_t* tags = nullptr;
        float *k = nullptr, *v = nullptr;
        const int total_rows = prefix + stored_rows;
        std::vector<float> kh((size_t) total_rows * 256), vh((size_t) total_rows * 256);
        for (int r = 0; r < total_rows; ++r)
            for (int d = 0; d < 256; ++d) {
                kh[(size_t) r * 256 + d] = std::sin((float) (r * 17 + d) * 0.031f) * (0.01f + 0.001f * (r % 5));
                vh[(size_t) r * 256 + d] = std::cos((float) (r * 13 + d) * 0.027f) * (0.2f + 0.01f * (r % 7));
            }
        check(cudaMalloc(&dev, (size_t) (prefix + ring) * kKvRowBytes) == cudaSuccess &&
                  cudaMalloc(&host, (size_t) tail * kKvRowBytes) == cudaSuccess &&
                  cudaMalloc(&scratch, (size_t) 2048 * kKvRowBytes) == cudaSuccess &&
                  cudaMalloc(&tags, (size_t) ring * sizeof(int32_t)) == cudaSuccess &&
                  cudaMalloc(&k, kh.size() * 4) == cudaSuccess &&
                  cudaMalloc(&v, vh.size() * 4) == cudaSuccess,
              "allocate KV ring buffers");
        check(cudaMemset(tags, 0xFF, (size_t) ring * sizeof(int32_t)) == cudaSuccess &&
                  cudaMemcpy(k, kh.data(), kh.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(v, vh.data(), vh.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess,
              "initialize KV ring inputs");
        kernels::store_sparse_kv_fp8_rows(dev, nullptr, prefix, 0, prefix, k, v, nullptr);
        kernels::store_sparse_kv_fp8_rows_ring(dev, host, prefix, ring, tags, prefix, stored_rows,
                                               k + (size_t) prefix * 256, v + (size_t) prefix * 256, nullptr);
        if (cuda_ok("KV ring stores")) {
            check(cudaMemcpy(prefix_ref.data(), dev, prefix_ref.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(host_ref.data(), host, host_ref.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "download KV ring references");
            const int cells[7] = {0, 1, 2, 3, prefix + 5, prefix + 40, prefix + 99};
            std::vector<int32_t> ids(2048, 0);
            for (int i = 0; i < 7; ++i) ids[(size_t) i] = cells[i];
            int32_t* ids_d = nullptr;
            check(cudaMalloc(&ids_d, ids.size() * 4) == cudaSuccess &&
                      cudaMemcpy(ids_d, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess,
                  "upload KV ring ids");
            check(cudaMemset(host + (size_t) 40 * kKvRowBytes, 0, kKvRowBytes) == cudaSuccess &&
                      cudaMemset(host + (size_t) 99 * kKvRowBytes, 0, kKvRowBytes) == cudaSuccess,
                  "corrupt host copies of ring-resident cells");
            kernels::gather_kv_rows_fp8_split_batch_ring(dev, host, prefix, ring, tags, ids_d, 7, 1, scratch,
                                                         2048 * kKvRowBytes, nullptr);
            if (cuda_ok("ring gather")) {
                std::vector<uint8_t> got((size_t) 7 * kKvRowBytes);
                check(cudaMemcpy(got.data(), scratch, got.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "download ring gather");
                bool ok = true;
                for (int i = 0; i < 4; ++i)
                    ok = ok && std::memcmp(got.data() + (size_t) i * kKvRowBytes,
                                           prefix_ref.data() + (size_t) cells[i] * kKvRowBytes, kKvRowBytes) == 0;
                ok = ok && std::memcmp(got.data() + (size_t) 4 * kKvRowBytes,
                                       host_ref.data() + (size_t) 5 * kKvRowBytes, kKvRowBytes) == 0;
                ok = ok && std::memcmp(got.data() + (size_t) 5 * kKvRowBytes,
                                       host_ref.data() + (size_t) 40 * kKvRowBytes, kKvRowBytes) == 0;
                ok = ok && std::memcmp(got.data() + (size_t) 6 * kKvRowBytes,
                                       host_ref.data() + (size_t) 99 * kKvRowBytes, kKvRowBytes) == 0;
                check(ok, "ring gather uses prefix, host fallback and tagged ring rows");
            }
            cudaFree(ids_d);
        }
        cudaFree(dev); cudaFree(host); cudaFree(scratch); cudaFree(tags); cudaFree(k); cudaFree(v);
    }
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        constexpr int n = 1048576, n_rows = 8, heads = 4, head_dim = 128;
        uint8_t *q_d = nullptr, *cache_d = nullptr;
        float *w_d = nullptr, *single_d = nullptr, *rows_d = nullptr;
        check(cudaMalloc(&q_d, (size_t) n_rows * 512) == cudaSuccess &&
                  cudaMalloc(&cache_d, (size_t) n * kIndexerRowBytes) == cudaSuccess &&
                  cudaMalloc(&w_d, (size_t) n_rows * heads * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&single_d, (size_t) n_rows * n * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&rows_d, (size_t) n_rows * n * sizeof(float)) == cudaSuccess,
              "allocate FP8 indexer bench buffers");
        check(cudaMemset(q_d, 0x3c, (size_t) n_rows * 512) == cudaSuccess &&
                  cudaMemset(cache_d, 0x38, (size_t) n * kIndexerRowBytes) == cudaSuccess &&
                  cudaMemset(w_d, 0, (size_t) n_rows * heads * sizeof(float)) == cudaSuccess,
              "initialize FP8 indexer bench buffers");
        cudaEvent_t a, b;
        check(cudaEventCreate(&a) == cudaSuccess && cudaEventCreate(&b) == cudaSuccess, "FP8 indexer bench events");
        const int reps = 5;
        for (int warm = 0; warm < 20; ++warm) {
            for (int r = 0; r < n_rows; ++r)
                kernels::indexer_scores_fp8(q_d + (size_t) r * 512, w_d + (size_t) r * 4, cache_d, n, heads, head_dim,
                                            single_d + (size_t) r * n, nullptr);
            kernels::indexer_scores_fp8_rows(q_d, w_d, 512, 4, cache_d, n, 0, n_rows, heads, head_dim, rows_d, n,
                                             nullptr);
        }
        check(cudaDeviceSynchronize() == cudaSuccess, "warm FP8 indexer benchmark");
        float single_ms = 0.0f, rows_ms = 0.0f;
        for (int rep = 0; rep < reps; ++rep) {
            check(cudaEventRecord(a) == cudaSuccess, "record single start");
            for (int r = 0; r < n_rows; ++r)
                kernels::indexer_scores_fp8(q_d + (size_t) r * 512, w_d + (size_t) r * 4, cache_d, n, heads, head_dim,
                                            single_d + (size_t) r * n, nullptr);
            check(cudaEventRecord(b) == cudaSuccess && cudaEventSynchronize(b) == cudaSuccess,
                  "time single-row FP8 indexer");
            float ms = 0.0f;
            check(cudaEventElapsedTime(&ms, a, b) == cudaSuccess, "read single-row FP8 indexer time");
            single_ms += ms;
            check(cudaEventRecord(a) == cudaSuccess, "record rows start");
            kernels::indexer_scores_fp8_rows(q_d, w_d, 512, 4, cache_d, n, 0, n_rows, heads, head_dim, rows_d, n,
                                             nullptr);
            check(cudaEventRecord(b) == cudaSuccess && cudaEventSynchronize(b) == cudaSuccess,
                  "time multi-row FP8 indexer");
            check(cudaEventElapsedTime(&ms, a, b) == cudaSuccess, "read multi-row FP8 indexer time");
            rows_ms += ms;
        }
        std::printf("FP8 indexer 1M positions x 8 rows: single %.3f ms, rows %.3f ms\n", single_ms / reps,
                    rows_ms / reps);
        cudaEventDestroy(a); cudaEventDestroy(b);
        cudaFree(q_d); cudaFree(cache_d); cudaFree(w_d); cudaFree(single_d); cudaFree(rows_d);
    }
    if (failures) {
        std::printf("%d FAILURE(S)\n", failures);
        return 1;
    }
    std::printf("all fp8 GPU cache checks passed\n");
    return 0;
}
