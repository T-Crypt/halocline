// tests/models/mistral5/indexer_rows_gpu_test.cpp - GPU parity of the multi-row indexer scorer against the shipped
// single-row kernel: every valid score bit for bit, untouched space beyond each row's causal length, identical
// top-k output through tie duplicates, and partial tiles. Prints an informational microbench line (us/call, GB/s)
// for the tiled scorer at C = 8 rows against eight single-row calls at n = 4096 and n = 256.
// Run on the card: mistral5_indexer_rows_gpu_test.
#include "halo/models/mistral5/kernels.hpp"

#include "halo/kernels/bf16_bits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
bool same_bits(float a, float b) {
    uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}
constexpr float kSentinel = 12345.678f;
constexpr int kStride = 1024;  // the scores_ row pitch the engine uses (max_ctx_)
constexpr int kBenchRows = 8;
constexpr int kBenchHeads = 4;
constexpr int kBenchHeadDim = 128;
constexpr float kIdxScale = 0.044194173824159216f;
constexpr int kBenchWarmup = 20;
constexpr int kBenchRounds = 7;
constexpr int kBenchReps = 100;

float score_fp32(const float* q, const float* weights, const uint16_t* key, int heads) {
    float total = 0.f;
    for (int h = 0; h < heads; ++h) {
        float dot = 0.f;
        for (int base = 0; base < 128; base += 32) {
            float lanes[32];
            for (int i = 0; i < 32; ++i) {
                // Round each product before the first shuffle add, even with FP contraction enabled.
                const volatile float product = q[h * 128 + base + i] * halo::kernels::f32_from_bf16(key[base + i]);
                lanes[i] = product;
            }
            for (int offset = 16; offset > 0; offset /= 2)
                for (int i = 0; i < offset; ++i) lanes[i] += lanes[i + offset];
            dot += lanes[0];
        }
        total = std::fma(std::max(dot, 0.f), weights[h], total);
    }
    return total * kIdxScale;
}

void check_score_bits(int heads) {
    using namespace halo::models::mistral5::kernels;
    constexpr int rows = 17, n_base = 32, n_inc = 2, cells = n_base + (rows - 1) * n_inc;
    constexpr int q_stride = 520, w_stride = 8, stride = 71, add = 2, window = 35;
    struct Fixture {
        float q[rows * q_stride], w[rows * w_stride];
        uint16_t keys[cells * 128];
        int32_t cell, npos;
        float single[rows * stride], tiled[rows * stride], ring[cells];
    } data{};
    std::mt19937 rng(7421);
    std::uniform_real_distribution<float> dist(-2.f, 2.f);
    for (float& v : data.q) v = dist(rng);
    for (float& v : data.w) v = dist(rng);
    for (uint16_t& v : data.keys) v = halo::kernels::bf16_from_f32(dist(rng));
    data.cell = cells + 6;
    std::fill_n(data.single, rows * stride, kSentinel);
    std::fill_n(data.tiled, rows * stride, kSentinel);
    std::fill_n(data.ring, cells, kSentinel);

    Fixture* d = nullptr;
    if (cudaMalloc((void**) &d, sizeof(data)) != cudaSuccess ||
        cudaMemcpy(d, &data, sizeof(data), cudaMemcpyHostToDevice) != cudaSuccess) {
        check(false, "FP32 oracle fixture upload");
        cudaFree(d);
        return;
    }
    float expected[rows * stride];
    std::fill_n(expected, rows * stride, kSentinel);
    for (int r = 0; r < rows; ++r) {
        const int n = n_base + r * n_inc;
        indexer_scores(d->q + r * q_stride, d->w + r * w_stride, kIdxScale, d->keys, n, heads, 128,
                       d->single + r * stride, nullptr);
        for (int s = 0; s < n; ++s)
            expected[r * stride + s] = score_fp32(data.q + r * q_stride, data.w + r * w_stride,
                                                  data.keys + s * 128, heads);
    }
    indexer_scores_rows(d->q, d->w, q_stride, w_stride, kIdxScale, d->keys, n_base, n_inc, rows, heads, 128,
                        d->tiled, stride, nullptr);
    auto compare = [heads](const char* name, const float* device, const float* ref, int count) {
        std::vector<float> got(count);
        if (cudaMemcpy(got.data(), device, count * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            check(false, name);
            return;
        }
        for (int i = 0; i < count; ++i) {
            if (same_bits(got[i], ref[i])) continue;
            std::printf("FAIL %s heads=%d index=%d GPU=%a CPU=%a\n", name, heads, i, got[i], ref[i]);
            ++failures;
            break;
        }
    };
    compare("indexer_scores", d->single, expected, rows * stride);
    compare("indexer_scores_rows", d->tiled, expected, rows * stride);
    if (heads == 4) {
        // The last query covers every physical key. Read its CPU scores in wrapped chronological order.
        constexpr int last = rows - 1;
        mtp_indexer_scores_bf16_ring_dyn(d->q + last * q_stride, d->w + last * w_stride, kIdxScale, d->keys,
                                         &d->cell, add, window, cells, d->ring, &d->npos, nullptr);
        const int first = data.cell + add + 1 - window;
        float ring[cells];
        std::fill_n(ring, cells, kSentinel);
        for (int s = 0; s < window; ++s) ring[s] = expected[last * stride + (first + s) % cells];
        compare("mtp_indexer_scores_bf16_ring_dyn", d->ring, ring, cells);
        int32_t last_index = -1;
        check(cudaMemcpy(&last_index, &d->npos, sizeof(last_index), cudaMemcpyDeviceToHost) == cudaSuccess &&
                  last_index == window - 1, "MTP causal limit");
    }
    cudaFree(d);
}

// Median per-call time in microseconds over kBenchRounds event-timed rounds of kBenchReps calls each, after
// kBenchWarmup untimed calls. A failed CUDA event call records a failure and yields 0.
template <typename F>
double bench_us(F&& call) {
    for (int i = 0; i < kBenchWarmup; ++i) call();
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess) {
        check(false, "bench event create");
        if (e0) cudaEventDestroy(e0);
        if (e1) cudaEventDestroy(e1);
        return 0.0;
    }
    std::vector<double> samples;
    for (int round = 0; round < kBenchRounds; ++round) {
        bool ok = cudaEventRecord(e0) == cudaSuccess;
        for (int i = 0; i < kBenchReps && ok; ++i) call();
        ok = ok && cudaEventRecord(e1) == cudaSuccess;
        ok = ok && cudaEventSynchronize(e1) == cudaSuccess;
        float ms = 0.f;
        ok = ok && cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess;
        check(ok, "bench event timing");
        if (!ok) break;
        samples.push_back((double) ms * 1000.0 / kBenchReps);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    if (samples.empty()) return 0.0;
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}
}  // namespace

int main() {
    using namespace halo::models::mistral5::kernels;
    for (int heads : {4, 3}) check_score_bits(heads);
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-2.f, 2.f);
    double max_abs = 0.0, max_rel = 0.0, gpu_abs = 0.0, gpu_rel = 0.0;

    // one or more tiles, causal starts {1,17,300}, strides {1,2}: against per-row indexer_scores, bit for bit.
    for (int rows : {1, 2, 5, 8, 9, 19, 128})
        for (int n_base : {1, 17, 300})
            for (int n_inc : {1, 2}) {
                const int n_max = n_base + (rows - 1) * n_inc;
                std::vector<float> q((size_t) rows * 512), w((size_t) rows * 4);
                std::vector<uint16_t> kc((size_t) n_max * 128);
                for (float& v : q) v = dist(rng);
                for (float& v : w) v = dist(rng);
                for (uint16_t& v : kc) v = halo::kernels::bf16_from_f32(dist(rng));
                float *dq = nullptr, *dw = nullptr, *dref = nullptr, *drows = nullptr;
                uint16_t* dk = nullptr;
                const size_t score_bytes = (size_t) rows * kStride * 4;
                check(cudaMalloc((void**) &dq, q.size() * 4) == cudaSuccess, "malloc q");
                check(cudaMalloc((void**) &dw, w.size() * 4) == cudaSuccess, "malloc w");
                check(cudaMalloc((void**) &dref, score_bytes) == cudaSuccess, "malloc ref");
                check(cudaMalloc((void**) &drows, score_bytes) == cudaSuccess, "malloc rows");
                check(cudaMalloc((void**) &dk, kc.size() * 2) == cudaSuccess, "malloc kc");
                check(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess, "copy q");
                check(cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess, "copy w");
                check(cudaMemcpy(dk, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess, "copy keys");
                std::vector<float> pre((size_t) rows * kStride, kSentinel);
                check(cudaMemcpy(dref, pre.data(), score_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "seed ref");
                check(cudaMemcpy(drows, pre.data(), score_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "seed tile");
                for (int r = 0; r < rows; ++r)
                    indexer_scores(dq + (size_t) r * 512, dw + (size_t) r * 4, 0.044194173824159216f, dk,
                                   n_base + r * n_inc, 4, 128, dref + (size_t) r * kStride, nullptr);
                indexer_scores_rows(dq, dw, 512, 4, 0.044194173824159216f, dk, n_base, n_inc, rows, 4, 128, drows,
                                    kStride, nullptr);
                check(cudaDeviceSynchronize() == cudaSuccess, "score sync");
                std::vector<float> ref((size_t) rows * kStride), got((size_t) rows * kStride);
                check(cudaMemcpy(ref.data(), dref, score_bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "read ref");
                check(cudaMemcpy(got.data(), drows, score_bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "read tile");
                bool ok_written = true, ok_space = true;
                for (int r = 0; r < rows; ++r)
                    for (int s = 0; s < kStride; ++s) {
                        const float a = ref[(size_t) r * kStride + s], b = got[(size_t) r * kStride + s];
                        if (s < n_base + r * n_inc) {
                            if (!same_bits(a, b)) ok_written = false;
                            double cpu = 0.0;
                            for (int h = 0; h < 4; ++h) {
                                double dot = 0.0;
                                for (int d = 0; d < 128; ++d) {
                                    const double key = halo::kernels::f32_from_bf16(kc[s * 128 + d]);
                                    dot += q[r * 512 + h * 128 + d] * key;
                                }
                                cpu += std::max(0.0, dot) * w[r * 4 + h];
                            }
                            cpu *= kIdxScale;
                            const double err = std::abs(cpu - b), delta = std::abs(double(a) - b);
                            check(std::isfinite(b) && err < 1e-4, "tile vs double reference");
                            max_abs = std::max(max_abs, err);
                            gpu_abs = std::max(gpu_abs, delta);
                            if (cpu != 0.0) max_rel = std::max(max_rel, err / std::abs(cpu));
                            if (a != 0.f) gpu_rel = std::max(gpu_rel, delta / std::abs(a));
                        } else if (!same_bits(b, kSentinel))
                            ok_space = false;
                    }
                check(ok_written, "indexer_scores_rows equals per-row indexer_scores bit for bit");
                check(ok_space, "indexer_scores_rows writes nothing beyond each row's causal length");
                if (rows == 8 && n_base == 300 && n_inc == 1) {
                    // Keep the same token and causal prefix while moving it across tile positions.
                    for (int first = 1; first < rows; ++first) {
                        check(cudaMemcpy(drows, pre.data(), score_bytes, cudaMemcpyHostToDevice) == cudaSuccess,
                              "seed suffix");
                        indexer_scores_rows(dq + first * 512, dw + first * 4, 512, 4, kIdxScale, dk, n_base + first,
                                            1, rows - first, 4, 128, drows, kStride, nullptr);
                        check(cudaMemcpy(got.data(), drows, score_bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
                              "read suffix");
                        for (int r = first; r < rows; ++r)
                            check(std::memcmp(got.data() + (r - first) * kStride, ref.data() + r * kStride,
                                              kStride * sizeof(float)) == 0, "suffix scores and causal padding");
                    }
                }
                cudaFree(dq); cudaFree(dw); cudaFree(dref); cudaFree(drows); cudaFree(dk);
            }
    std::printf("random scores: max abs/rel (relative excludes zero references): CPU %.9g/%.9g GPU %.9g/%.9g\n",
                max_abs, max_rel, gpu_abs, gpu_rel);

    // ties and large finite keys: duplicated key vectors tie exactly, huge-but-finite bf16 keys stay deterministic;
    // identical score bits must reach the unchanged top-k through identical ordered indices.
    {
        const int rows = 6, n_base = 40, n_inc = 3;
        const int n_max = n_base + (rows - 1) * n_inc;
        std::vector<float> q((size_t) rows * 512), w((size_t) rows * 4);
        std::vector<uint16_t> kc((size_t) n_max * 128);
        for (float& v : q) v = dist(rng);
        for (float& v : w) v = dist(rng);
        std::fill_n(q.begin(), 512, 0.f);  // All positions tie across the first row's cutoff.
        for (uint16_t& v : kc) v = halo::kernels::bf16_from_f32(dist(rng));
        for (int d = 0; d < 128; ++d) {  // two positions with identical keys tie at any weight
            kc[(size_t) 7 * 128 + d] = kc[(size_t) 19 * 128 + d];
            kc[(size_t) 8 * 128 + d] = halo::kernels::bf16_from_f32(3.3895313892515355e+38f);   // bf16 max finite
            kc[(size_t) 9 * 128 + d] = halo::kernels::bf16_from_f32(-3.3895313892515355e+38f);
        }
        float *dq = nullptr, *dw = nullptr, *dref = nullptr, *drows = nullptr;
        uint16_t* dk = nullptr;
        int32_t *dref_idx = nullptr, *drows_idx = nullptr;
        const int k = 16;  // power of two, as the engine requires
        const size_t score_bytes = (size_t) rows * kStride * 4;
        check(cudaMalloc((void**) &dq, q.size() * 4) == cudaSuccess, "tie malloc q");
        check(cudaMalloc((void**) &dw, w.size() * 4) == cudaSuccess, "tie malloc w");
        check(cudaMalloc((void**) &dref, score_bytes) == cudaSuccess, "tie malloc ref");
        check(cudaMalloc((void**) &drows, score_bytes) == cudaSuccess, "tie malloc rows");
        check(cudaMalloc((void**) &dk, kc.size() * 2) == cudaSuccess, "tie malloc kc");
        check(cudaMalloc((void**) &dref_idx, (size_t) rows * k * 4) == cudaSuccess, "tie malloc ref idx");
        check(cudaMalloc((void**) &drows_idx, (size_t) rows * k * 4) == cudaSuccess, "tie malloc rows idx");
        check(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess, "tie copy q");
        check(cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess, "tie copy w");
        check(cudaMemcpy(dk, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess, "tie copy keys");
        for (int r = 0; r < rows; ++r)
            indexer_scores(dq + (size_t) r * 512, dw + (size_t) r * 4, 0.044194173824159216f, dk, n_base + r * n_inc,
                           4, 128, dref + (size_t) r * kStride, nullptr);
        indexer_scores_rows(dq, dw, 512, 4, 0.044194173824159216f, dk, n_base, n_inc, rows, 4, 128, drows, kStride,
                            nullptr);
        indexer_topk(dref, rows, kStride, n_base, n_inc, k, dref_idx, nullptr);
        indexer_topk(drows, rows, kStride, n_base, n_inc, k, drows_idx, nullptr);
        check(cudaDeviceSynchronize() == cudaSuccess, "tie sync");
        std::vector<float> ref((size_t) rows * kStride), got((size_t) rows * kStride);
        std::vector<int32_t> ref_idx((size_t) rows * k), rows_idx((size_t) rows * k);
        check(cudaMemcpy(ref.data(), dref, score_bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "tie ref");
        check(cudaMemcpy(got.data(), drows, score_bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "tie tile");
        check(cudaMemcpy(ref_idx.data(), dref_idx, ref_idx.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
              "tie ref indices");
        check(cudaMemcpy(rows_idx.data(), drows_idx, rows_idx.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
              "tie tile indices");
        for (int i = 0; i < k; ++i) check(rows_idx[i] == i, "lower positions win the cutoff tie");
        bool ok_bits = true;
        for (int r = 0; r < rows && ok_bits; ++r)
            for (int s = 0; s < n_base + r * n_inc; ++s)
                if (!same_bits(ref[(size_t) r * kStride + s], got[(size_t) r * kStride + s])) {
                    ok_bits = false;
                    break;
                }
        check(ok_bits, "tie and extreme-key scores bit for bit over every valid position");
        check(ref_idx == rows_idx, "tie and extreme keys: identical ordered indices through the unchanged top-k");
        cudaFree(dq); cudaFree(dw); cudaFree(dref); cudaFree(drows); cudaFree(dk); cudaFree(dref_idx);
        cudaFree(drows_idx);
    }

    // Informational microbench of the tiled scorer: one indexer_scores_rows call at C = 8 rows against eight
    // per-row indexer_scores calls on the same inputs. Geometry matches the engine: heads = 4, head_dim = 128,
    // q row stride 512, weight row stride 4, row r's causal length n + r (n_inc = 1), scores row stride n_max.
    // Bytes moved per call (key row = head_dim * 2 = 256 B BF16, q row = 512 * 4 B, weight row = 4 * 4 B,
    // score = 4 B; positions = sum_{r=0..C-1} (n + r)):
    //   rows call:        n_max * 256 + C * 512 * 4 + C * 4 * 4 + positions * 4
    //   single row r:     (n + r) * 256 + 512 * 4 + 4 * 4 + (n + r) * 4
    //   single-row x8:    positions * 256 + C * 512 * 4 + C * 4 * 4 + positions * 4
    // The rows call reads each key once; the eight single calls each read their row's keys. GB/s uses 1e9 bytes.
    // Buffers stay warm (same allocations every call, no L2 flush). Timing never fails the test; CUDA errors do.
    std::printf("microbench: warm buffers, median of %d rounds x %d event-timed calls after %d warmup calls\n",
                kBenchRounds, kBenchReps, kBenchWarmup);
    for (int n : {4096, 256}) {
        const int n_max = n + (kBenchRows - 1);
        const int stride = n_max;
        double positions = 0.0;
        for (int r = 0; r < kBenchRows; ++r) positions += (double) (n + r);
        std::vector<float> q((size_t) kBenchRows * kBenchHeads * kBenchHeadDim);
        std::vector<float> w((size_t) kBenchRows * kBenchHeads);
        std::vector<uint16_t> kc((size_t) n_max * kBenchHeadDim);
        for (float& v : q) v = dist(rng);
        for (float& v : w) v = dist(rng);
        for (uint16_t& v : kc) v = halo::kernels::bf16_from_f32(dist(rng));
        float *dq = nullptr, *dw = nullptr, *ds_rows = nullptr, *ds_single = nullptr;
        uint16_t* dk = nullptr;
        const size_t score_bytes = (size_t) kBenchRows * (size_t) stride * 4;
        check(cudaMalloc((void**) &dq, q.size() * 4) == cudaSuccess, "bench malloc q");
        check(cudaMalloc((void**) &dw, w.size() * 4) == cudaSuccess, "bench malloc w");
        check(cudaMalloc((void**) &dk, kc.size() * 2) == cudaSuccess, "bench malloc kc");
        check(cudaMalloc((void**) &ds_rows, score_bytes) == cudaSuccess, "bench malloc rows scores");
        check(cudaMalloc((void**) &ds_single, score_bytes) == cudaSuccess, "bench malloc single scores");
        check(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess, "bench copy q");
        check(cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess, "bench copy w");
        check(cudaMemcpy(dk, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess, "bench copy kc");
        const double rows_us = bench_us([&] {
            indexer_scores_rows(dq, dw, kBenchHeads * kBenchHeadDim, kBenchHeads, kIdxScale, dk, n, 1, kBenchRows,
                                kBenchHeads, kBenchHeadDim, ds_rows, stride, nullptr);
        });
        const double single_group_us = bench_us([&] {
            for (int r = 0; r < kBenchRows; ++r)
                indexer_scores(dq + (size_t) r * (kBenchHeads * kBenchHeadDim),
                               dw + (size_t) r * kBenchHeads, kIdxScale, dk, n + r, kBenchHeads, kBenchHeadDim,
                               ds_single + (size_t) r * stride, nullptr);
        });
        const double key_bytes = (double) kBenchHeadDim * 2.0;
        const double q_bytes = (double) kBenchRows * (double) (kBenchHeads * kBenchHeadDim) * 4.0;
        const double w_bytes = (double) kBenchRows * (double) kBenchHeads * 4.0;
        const double score_out_bytes = positions * 4.0;
        const double bytes_rows = (double) n_max * key_bytes + q_bytes + w_bytes + score_out_bytes;
        const double bytes_single = positions * key_bytes + q_bytes + w_bytes + score_out_bytes;
        const double rows_gbps = rows_us > 0.0 ? bytes_rows / (rows_us * 1e3) : 0.0;
        const double single_us = single_group_us / kBenchRows;
        const double single_gbps = single_group_us > 0.0 ? bytes_single / (single_group_us * 1e3) : 0.0;
        const double speedup = rows_us > 0.0 ? single_group_us / rows_us : 0.0;
        std::printf("microbench n=%d rows C=%d: %.2f us/call, %.1f GB/s; single-row x8: %.2f us/call, %.1f GB/s; "
                    "speedup %.2fx\n",
                    n, kBenchRows, rows_us, rows_gbps, single_us, single_gbps, speedup);
        cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(ds_rows); cudaFree(ds_single);
    }

    std::printf("%s: %d failures\n", failures ? "FAIL" : "OK", failures);
    return failures ? 1 : 0;
}
