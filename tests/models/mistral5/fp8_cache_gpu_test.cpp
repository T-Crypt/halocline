// tests/models/mistral5/fp8_cache_gpu_test.cpp - GPU parity of the --kv fp8 cache kernels against the CPU reference.
// Run on the card: mistral5_fp8_cache_gpu_test.
#include "halo/models/mistral5/fp8_cache.hpp"
#include "halo/models/mistral5/kernels.hpp"
#include "halo/models/mistral5/kv_union.hpp"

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
bool mapped_alloc(size_t bytes, void** host, void** dev) {
    *host = nullptr;
    *dev = nullptr;
    if (cudaHostAlloc(host, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) return false;
    if (cudaHostGetDevicePointer(dev, *host, 0) != cudaSuccess) {
        cudaFreeHost(*host);
        *host = nullptr;
        return false;
    }
    return true;
}

bool same_device_bytes(const void* a, const void* b, size_t bytes) {
    std::vector<uint8_t> ha(bytes), hb(bytes);
    if (cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    return std::memcmp(ha.data(), hb.data(), bytes) == 0;
}

constexpr int kSessions = 8, kMaxSelected = 2048;
constexpr int kSessionCounts[kSessions] = {1, 128, 17, 32, 2047, 256, 513, kMaxSelected};

void run_session_score_tests() {
    constexpr int kPitch = kMaxSelected + 16;
    constexpr size_t kBytes = kSessions * kPitch * sizeof(float);
    uint8_t q[kSessions * 512];
    float weights[kSessions * 4];
    for (int i = 0; i < kSessions * 512; ++i) q[i] = (uint8_t) ((i * 37 + 11) % 0x7e);
    for (int i = 0; i < kSessions * 4; ++i) weights[i] = std::sin((float) i * 0.17f);
    std::vector<uint8_t> cache((size_t) kSessions * kMaxSelected * kIndexerRowBytes);
    for (int i = 0; i < kSessions * kMaxSelected; ++i) {
        uint8_t* key = cache.data() + (size_t) i * kIndexerRowBytes;
        for (int d = 0; d < kIndexerDim; ++d)
            key[d] = (uint8_t) ((i * 13 + d * 7 + 3) % 0x7e | ((i + d) & 1) << 7);
        const float scale = 0.5f + 0.0001f * i;
        std::memcpy(key + kIndexerDim, &scale, sizeof(scale));
    }
    uint8_t *q_d = nullptr, *cache_d = nullptr;
    float *w_d = nullptr, *ref_d = nullptr, *scores_d = nullptr;
    const bool ready = cudaMalloc(&q_d, sizeof(q)) == cudaSuccess &&
                       cudaMalloc(&w_d, sizeof(weights)) == cudaSuccess &&
                       cudaMalloc(&cache_d, cache.size()) == cudaSuccess &&
                       cudaMalloc(&ref_d, kBytes) == cudaSuccess && cudaMalloc(&scores_d, kBytes) == cudaSuccess &&
                       cudaMemcpy(q_d, q, sizeof(q), cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(w_d, weights, sizeof(weights), cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(cache_d, cache.data(), cache.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemset(ref_d, 0x5a, kBytes) == cudaSuccess && cudaMemset(scores_d, 0x5a, kBytes) == cudaSuccess;
    check(ready, "prepare FP8 session score buffers");
    if (ready) {
        kernels::Fp8ScoreBatch batch{};
        for (int r = 0; r < kSessions; ++r) {
            const uint8_t* keys = cache_d + (size_t) r * kMaxSelected * kIndexerRowBytes;
            batch.row[r] = {keys, kSessionCounts[r]};
            kernels::indexer_scores_fp8(q_d + r * 512, w_d + r * 4, keys, kSessionCounts[r], 4, 128,
                                        ref_d + r * kPitch, nullptr);
        }
        kernels::indexer_scores_fp8_sessions(q_d, w_d, batch, kSessions, scores_d, kPitch, nullptr);
        check(same_device_bytes(ref_d, scores_d, kBytes),
              "FP8 session scores match independent rows bitwise and preserve pitch padding");
    }
    cudaFree(q_d); cudaFree(w_d); cudaFree(cache_d); cudaFree(ref_d); cudaFree(scores_d);
}

void run_session_kv_tests() {
    constexpr int kPrefix = 8, kRing = 64, kCells = kPrefix + kMaxSelected + kSessions;
    constexpr size_t kStride = (size_t) kCells * kKvRowBytes;
    constexpr size_t kDevStride = (size_t) (kPrefix + kRing) * kKvRowBytes;
    void *host_h = nullptr, *host_d = nullptr;
    if (!mapped_alloc(kSessions * kStride, &host_h, &host_d)) {
        check(false, "allocate mapped FP8 session tails");
        return;
    }
    std::vector<uint8_t> dev(kSessions * kDevStride), got(kSessions * kStride);
    std::vector<uint8_t> gathered(got.size(), 0x5a), staged(got.size(), 0x5a);
    std::vector<int32_t> tags(kSessions * kRing), ids(kSessions * kMaxSelected);
    for (int r = 0; r < kSessions; ++r) {
        const int end = kCells - 1 - r, first = end - kSessionCounts[r];
        uint8_t* rows = static_cast<uint8_t*>(host_h) + r * kStride;
        for (int c = 0; c < end; ++c) {
            const int cell = r * kCells + c;
            for (int d = 0; d < kKvRowBytes; ++d)
                rows[c * kKvRowBytes + d] = (uint8_t) (d * 37 + (d >> 8) + (d % 2 ? cell >> 8 : cell));
        }
        int32_t* selected = ids.data() + r * kMaxSelected;
        for (int j = 0; j < kMaxSelected; ++j) selected[j] = (j * 37 + r * 13) % end;
        selected[0] = r;
        selected[1] = end - 1;
        selected[2] = end - 1 - kRing;
        selected[3] = selected[1];
        for (int j = 0; j < kSessionCounts[r]; ++j)
            std::memcpy(gathered.data() + r * kStride + j * kKvRowBytes, rows + selected[j] * kKvRowBytes,
                        kKvRowBytes);
        std::memcpy(staged.data() + r * kStride + first * kKvRowBytes, rows + first * kKvRowBytes,
                    kSessionCounts[r] * kKvRowBytes);

        uint8_t* gpu = dev.data() + r * kDevStride;
        std::memcpy(gpu, rows, kPrefix * kKvRowBytes);
        std::memset(rows, 0xa5, kPrefix * kKvRowBytes);
        // Leave one stale slot inside the recent window and poison mapped copies of all hits.
        for (int c = end - kRing; c < end; ++c) {
            const int slot = c & (kRing - 1), tag = c == end - 2 ? c - kRing : c;
            tags[r * kRing + slot] = tag;
            std::memcpy(gpu + (kPrefix + slot) * kKvRowBytes, rows + tag * kKvRowBytes, kKvRowBytes);
            std::memset(rows + tag * kKvRowBytes, 0xa5, kKvRowBytes);
        }
    }
    uint8_t *dev_d = nullptr, *dst_d = nullptr;
    int32_t *tags_d = nullptr, *ids_d = nullptr;
    const size_t tag_bytes = tags.size() * sizeof(int32_t), id_bytes = ids.size() * sizeof(int32_t);
    const bool ready = cudaMalloc(&dev_d, dev.size()) == cudaSuccess && cudaMalloc(&dst_d, got.size()) == cudaSuccess &&
                       cudaMalloc(&tags_d, tag_bytes) == cudaSuccess && cudaMalloc(&ids_d, id_bytes) == cudaSuccess &&
                       cudaMemcpy(dev_d, dev.data(), dev.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(tags_d, tags.data(), tag_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(ids_d, ids.data(), id_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    check(ready, "prepare FP8 session ring buffers");
    if (ready) {
        kernels::Fp8GatherBatch batch{};
        const auto* tail = static_cast<const uint8_t*>(host_d) + kPrefix * kKvRowBytes;
        for (int r = 0; r < kSessions; ++r)
            batch.row[r] = {dev_d + r * kDevStride, tail + r * kStride, tags_d + r * kRing,
                            ids_d + r * kMaxSelected, dst_d + r * kStride, kSessionCounts[r]};
        check(cudaMemset(dst_d, 0x5a, got.size()) == cudaSuccess, "initialize FP8 session gather padding");
        kernels::gather_kv_fp8_sessions(batch, kSessions, kPrefix, kRing, nullptr);
        check(cudaMemcpy(got.data(), dst_d, got.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                  std::memcmp(got.data(), gathered.data(), got.size()) == 0,
              "FP8 session gather preserves ordered prefix, ring and host rows and padding");
        check(cudaMemset(dst_d, 0x5a, got.size()) == cudaSuccess, "initialize FP8 recent stage padding");
        for (int r = 0; r < kSessions; ++r) {
            const auto& row = batch.row[r];
            const int end = kCells - 1 - r;
            kernels::stage_kv_fp8_recent(row.dev, row.host, kPrefix, kRing, row.tags, end - row.count, end,
                                         row.dst, nullptr);
        }
        check(cudaMemcpy(got.data(), dst_d, got.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                  std::memcmp(got.data(), staged.data(), got.size()) == 0,
              "FP8 recent stage writes only absolute [first,end) across ring hits and stale tags");
    }
    cudaFree(dev_d); cudaFree(dst_d); cudaFree(tags_d); cudaFree(ids_d);
    cudaFreeHost(host_h);
}

void run_dynamic_fp8_tests() {
    constexpr int kPrefix = 8, kTail = 256, kCache = kPrefix + kTail, kRing = 64;
    constexpr int kHeads = 16, kDim = 256, kMaxRows = 8, kIdxStride = 2048;
    constexpr int64_t kRowStride = (int64_t) kIdxStride * kKvRowBytes;
    constexpr float kScale = 1.0f / 16.0f;
    const int counts[] = {1, 2, 17, 2047, 2048};

    std::vector<uint8_t> cache_h((size_t) kCache * kKvRowBytes);
    std::vector<float> kh(256), vh(256);
    for (int r = 0; r < kCache; ++r) {
        for (int d = 0; d < 256; ++d) {
            kh[d] = std::sin((float) (r * 131 + d) * 0.031f) * (0.5f + 0.01f * (r % 5));
            vh[d] = std::cos((float) (r * 97 + d) * 0.027f) * (0.2f + 0.005f * (r % 7));
        }
        quantize_kv_row(kh.data(), vh.data(), cache_h.data() + (size_t) r * kKvRowBytes);
    }

    std::vector<uint8_t> dev_h((size_t) (kPrefix + kRing) * kKvRowBytes, 0);
    std::vector<int32_t> tags_h(kRing, -1);
    for (int c = 0; c < kPrefix; ++c)
        std::memcpy(dev_h.data() + (size_t) c * kKvRowBytes, cache_h.data() + (size_t) c * kKvRowBytes,
                    kKvRowBytes);
    for (int c = kCache - kRing; c < kCache; ++c) {
        const int slot = c & (kRing - 1);
        std::memcpy(dev_h.data() + (size_t) (kPrefix + slot) * kKvRowBytes,
                    cache_h.data() + (size_t) c * kKvRowBytes, kKvRowBytes);
        tags_h[slot] = c;
    }
    void* host_h = nullptr;
    void* host_d = nullptr;
    if (!mapped_alloc((size_t) kTail * kKvRowBytes, &host_h, &host_d)) {
        check(false, "allocate dynamic FP8 mapped host tail");
        return;
    }
    std::memcpy(host_h, cache_h.data() + (size_t) kPrefix * kKvRowBytes, (size_t) kTail * kKvRowBytes);

    std::vector<int32_t> ids_h((size_t) kMaxRows * kIdxStride), ident_h((size_t) kMaxRows * kIdxStride);
    for (int r = 0; r < kMaxRows; ++r) {
        for (int j = 0; j < kIdxStride; ++j) {
            int v = (r * 13 + j * 37 + (j / 17) * 5 + 3) % kCache;
            if (j == 1) v = ids_h[(size_t) r * kIdxStride];
            ids_h[(size_t) r * kIdxStride + j] = v;
            ident_h[(size_t) r * kIdxStride + j] = j;
        }
    }
    std::vector<float> q_h((size_t) kMaxRows * kHeads * kDim);
    for (size_t i = 0; i < q_h.size(); ++i) q_h[i] = std::sin((float) i * 0.013f);

    const size_t kScratchBytes = (size_t) kMaxRows * (size_t) kRowStride;
    const size_t kPartialOutMax = (size_t) kMaxRows * kHeads * 8u * kDim;
    const size_t kPartialMLMax = (size_t) kMaxRows * kHeads * 8u;
    uint8_t *full_d = nullptr, *dev_d = nullptr, *scratch_a = nullptr, *scratch_b = nullptr;
    int32_t *tags_d = nullptr, *pos_d = nullptr, *ids_d = nullptr, *ident_d = nullptr;
    float *q_d = nullptr, *out_a = nullptr, *out_b = nullptr;
    float *po_a = nullptr, *po_b = nullptr, *pm_a = nullptr, *pm_b = nullptr, *pl_a = nullptr, *pl_b = nullptr;
    bool alloc = cudaMalloc(&full_d, cache_h.size()) == cudaSuccess &&
                 cudaMalloc(&dev_d, dev_h.size()) == cudaSuccess &&
                 cudaMalloc(&scratch_a, kScratchBytes) == cudaSuccess &&
                 cudaMalloc(&scratch_b, kScratchBytes) == cudaSuccess &&
                 cudaMalloc(&tags_d, tags_h.size() * sizeof(int32_t)) == cudaSuccess &&
                 cudaMalloc(&pos_d, sizeof(int32_t)) == cudaSuccess &&
                 cudaMalloc(&ids_d, ids_h.size() * sizeof(int32_t)) == cudaSuccess &&
                 cudaMalloc(&ident_d, ident_h.size() * sizeof(int32_t)) == cudaSuccess &&
                 cudaMalloc(&q_d, q_h.size() * sizeof(float)) == cudaSuccess &&
                 cudaMalloc(&out_a, (size_t) kMaxRows * kHeads * kDim * sizeof(float)) == cudaSuccess &&
                 cudaMalloc(&out_b, (size_t) kMaxRows * kHeads * kDim * sizeof(float)) == cudaSuccess &&
                 cudaMalloc(&po_a, kPartialOutMax * sizeof(float)) == cudaSuccess &&
                 cudaMalloc(&po_b, kPartialOutMax * sizeof(float)) == cudaSuccess &&
                 cudaMalloc(&pm_a, kPartialMLMax * sizeof(float)) == cudaSuccess &&
                 cudaMalloc(&pm_b, kPartialMLMax * sizeof(float)) == cudaSuccess &&
                 cudaMalloc(&pl_a, kPartialMLMax * sizeof(float)) == cudaSuccess &&
                 cudaMalloc(&pl_b, kPartialMLMax * sizeof(float)) == cudaSuccess;
    check(alloc, "allocate dynamic FP8 attention/gather buffers");
    if (alloc) {
        const bool uploaded =
            cudaMemcpy(full_d, cache_h.data(), cache_h.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(dev_d, dev_h.data(), dev_h.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(tags_d, tags_h.data(), tags_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(ids_d, ids_h.data(), ids_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(ident_d, ident_h.data(), ident_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice) ==
                cudaSuccess &&
            cudaMemcpy(q_d, q_h.data(), q_h.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
        check(uploaded, "upload dynamic FP8 attention/gather inputs");
        if (uploaded) {
            struct AttnCase {
                int rows;
                int splits;
            };
            const AttnCase attn_cases[] = {{1, 1}, {1, 8}, {3, 1}, {3, 2}, {3, 8}, {8, 1}};
            for (const AttnCase& tc : attn_cases) {
                bool ok = true;
                const size_t out_bytes = (size_t) tc.rows * kHeads * kDim * sizeof(float);
                const size_t po_bytes = (size_t) tc.rows * kHeads * (size_t) tc.splits * kDim * sizeof(float);
                const size_t pml_bytes = (size_t) tc.rows * kHeads * (size_t) tc.splits * sizeof(float);
                for (int count : counts) {
                    const int32_t p = count - 1;
                    ok = ok && cudaMemcpy(pos_d, &p, sizeof(p), cudaMemcpyHostToDevice) == cudaSuccess;
                    if (tc.splits == 1) {
                        kernels::sparse_attn_fp8_batch(q_d, full_d, 0, ids_d, count, tc.rows, kHeads, kScale, out_a,
                                                       nullptr);
                        ok = ok && kernels::sparse_attn_fp8_dyn_k(q_d, full_d, 0, ids_d, pos_d, tc.rows, kHeads,
                                                                  kScale, out_b, nullptr);
                        ok = ok && same_device_bytes(out_a, out_b, out_bytes);
                    } else {
                        ok = ok && cudaMemset(po_a, 0, po_bytes) == cudaSuccess &&
                             cudaMemset(po_b, 0, po_bytes) == cudaSuccess &&
                             cudaMemset(pm_a, 0, pml_bytes) == cudaSuccess &&
                             cudaMemset(pm_b, 0, pml_bytes) == cudaSuccess &&
                             cudaMemset(pl_a, 0, pml_bytes) == cudaSuccess &&
                             cudaMemset(pl_b, 0, pml_bytes) == cudaSuccess;
                        kernels::sparse_attn_fp8_split(q_d, full_d, 0, ids_d, count, tc.rows, kHeads, kScale, po_a,
                                                       pm_a, pl_a, tc.splits, out_a, nullptr);
                        ok = ok && kernels::sparse_attn_fp8_dyn_k(q_d, full_d, 0, ids_d, pos_d, tc.rows, kHeads,
                                                                  kScale, out_b, nullptr, tc.splits, po_b, pm_b,
                                                                  pl_b);
                        ok = ok && same_device_bytes(po_a, po_b, po_bytes) &&
                             same_device_bytes(pm_a, pm_b, pml_bytes) &&
                             same_device_bytes(pl_a, pl_b, pml_bytes) &&
                             same_device_bytes(out_a, out_b, out_bytes);
                    }
                }
                char label[160];
                std::snprintf(label, sizeof(label),
                              "dynamic FP8 attention rows=%d splits=%d matches staged across counts", tc.rows,
                              tc.splits);
                check(ok, label);
            }

            for (int rows : {1, 3}) {
                bool ok = true;
                const size_t bytes = (size_t) rows * (size_t) kRowStride;
                for (int count : counts) {
                    const int32_t p = count - 1;
                    ok = ok && cudaMemcpy(pos_d, &p, sizeof(p), cudaMemcpyHostToDevice) == cudaSuccess &&
                         cudaMemset(scratch_a, 0x5a, bytes) == cudaSuccess &&
                         cudaMemset(scratch_b, 0x5a, bytes) == cudaSuccess;
                    kernels::gather_kv_rows_fp8_split_batch_ring(
                        dev_d, static_cast<const uint8_t*>(host_d), kPrefix, kRing, tags_d, ids_d, count, rows,
                        scratch_a, kRowStride, nullptr);
                    ok = ok && kernels::gather_kv_rows_fp8_split_batch_ring_dyn(
                                   dev_d, static_cast<const uint8_t*>(host_d), kPrefix, kRing, tags_d, ids_d, pos_d,
                                   rows, scratch_b, kRowStride, nullptr);
                    ok = ok && same_device_bytes(scratch_a, scratch_b, bytes);
                }
                char label[160];
                std::snprintf(label, sizeof(label),
                              "dynamic FP8 ring gather rows=%d is byte-identical across counts", rows);
                check(ok, label);
            }

            const bool attn_refused =
                !kernels::sparse_attn_fp8_dyn_k(nullptr, full_d, 0, ids_d, pos_d, 1, kHeads, kScale, out_a,
                                                nullptr) &&
                !kernels::sparse_attn_fp8_dyn_k(q_d, nullptr, 0, ids_d, pos_d, 1, kHeads, kScale, out_a, nullptr) &&
                !kernels::sparse_attn_fp8_dyn_k(q_d, full_d, 0, nullptr, pos_d, 1, kHeads, kScale, out_a,
                                                nullptr) &&
                !kernels::sparse_attn_fp8_dyn_k(q_d, full_d, 0, ids_d, nullptr, 1, kHeads, kScale, out_a,
                                                nullptr) &&
                !kernels::sparse_attn_fp8_dyn_k(q_d, full_d, 0, ids_d, pos_d, 1, kHeads, kScale, nullptr,
                                                nullptr) &&
                !kernels::sparse_attn_fp8_dyn_k(q_d, full_d, 0, ids_d, pos_d, 0, kHeads, kScale, out_a,
                                                nullptr) &&
                !kernels::sparse_attn_fp8_dyn_k(q_d, full_d, 0, ids_d, pos_d, 70000, kHeads, kScale, out_a,
                                                nullptr) &&
                !kernels::sparse_attn_fp8_dyn_k(q_d, full_d, 0, ids_d, pos_d, 1, 0, kScale, out_a, nullptr) &&
                !kernels::sparse_attn_fp8_dyn_k(q_d, full_d, -1, ids_d, pos_d, 1, kHeads, kScale, out_a,
                                                nullptr) &&
                !kernels::sparse_attn_fp8_dyn_k(q_d, full_d, 0, ids_d, pos_d, 1, kHeads, kScale, out_a, nullptr,
                                                0) &&
                !kernels::sparse_attn_fp8_dyn_k(q_d, full_d, 0, ids_d, pos_d, 1, kHeads, kScale, out_a, nullptr,
                                                17) &&
                !kernels::sparse_attn_fp8_dyn_k(q_d, full_d, 0, ids_d, pos_d, 1, kHeads, kScale, out_a, nullptr,
                                                2, nullptr, nullptr, nullptr);
            check(attn_refused, "dynamic FP8 attention refuses unsupported geometry");
            const bool gather_refused =
                !kernels::gather_kv_rows_fp8_split_batch_ring_dyn(
                    nullptr, static_cast<const uint8_t*>(host_d), kPrefix, kRing, tags_d, ids_d, pos_d, 1, scratch_a,
                    kRowStride, nullptr) &&
                !kernels::gather_kv_rows_fp8_split_batch_ring_dyn(
                    dev_d, nullptr, kPrefix, kRing, tags_d, ids_d, pos_d, 1, scratch_a, kRowStride, nullptr) &&
                !kernels::gather_kv_rows_fp8_split_batch_ring_dyn(
                    dev_d, static_cast<const uint8_t*>(host_d), kPrefix, kRing, tags_d, nullptr, pos_d, 1,
                    scratch_a, kRowStride, nullptr) &&
                !kernels::gather_kv_rows_fp8_split_batch_ring_dyn(
                    dev_d, static_cast<const uint8_t*>(host_d), kPrefix, kRing, tags_d, ids_d, nullptr, 1,
                    scratch_a, kRowStride, nullptr) &&
                !kernels::gather_kv_rows_fp8_split_batch_ring_dyn(
                    dev_d, static_cast<const uint8_t*>(host_d), kPrefix, kRing, tags_d, ids_d, pos_d, 1, nullptr,
                    kRowStride, nullptr) &&
                !kernels::gather_kv_rows_fp8_split_batch_ring_dyn(
                    dev_d, static_cast<const uint8_t*>(host_d), kPrefix, kRing, tags_d, ids_d, pos_d, 0,
                    scratch_a, kRowStride, nullptr) &&
                !kernels::gather_kv_rows_fp8_split_batch_ring_dyn(
                    dev_d, static_cast<const uint8_t*>(host_d), kPrefix, kRing, tags_d, ids_d, pos_d, 70000,
                    scratch_a, kRowStride, nullptr) &&
                !kernels::gather_kv_rows_fp8_split_batch_ring_dyn(
                    dev_d, static_cast<const uint8_t*>(host_d), kPrefix, kRing, tags_d, ids_d, pos_d, 1,
                    scratch_a, kRowStride - 1, nullptr) &&
                !kernels::gather_kv_rows_fp8_split_batch_ring_dyn(
                    dev_d, static_cast<const uint8_t*>(host_d), -1, kRing, tags_d, ids_d, pos_d, 1, scratch_a,
                    kRowStride, nullptr) &&
                !kernels::gather_kv_rows_fp8_split_batch_ring_dyn(
                    dev_d, static_cast<const uint8_t*>(host_d), kPrefix, 3, tags_d, ids_d, pos_d, 1, scratch_a,
                    kRowStride, nullptr) &&
                !kernels::gather_kv_rows_fp8_split_batch_ring_dyn(
                    dev_d, static_cast<const uint8_t*>(host_d), kPrefix, 4, nullptr, ids_d, pos_d, 1, scratch_a,
                    kRowStride, nullptr);
            check(gather_refused, "dynamic FP8 ring gather refuses unsupported geometry");
            check(cuda_ok("dynamic FP8 refusal checks"), "dynamic FP8 refusal checks leave no device error");

            cudaStream_t cs = nullptr;
            const bool stream_ok = cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) == cudaSuccess;
            check(stream_ok, "create dynamic FP8 graph stream");
            if (stream_ok) {
                const AttnCase graph_cases[] = {{1, 8}, {3, 2}, {8, 1}};
                for (const AttnCase& tc : graph_cases) {
                    const size_t scratch_bytes = (size_t) tc.rows * (size_t) kRowStride;
                    const size_t out_bytes = (size_t) tc.rows * kHeads * kDim * sizeof(float);
                    const size_t po_bytes = (size_t) tc.rows * kHeads * (size_t) tc.splits * kDim * sizeof(float);
                    const size_t pml_bytes = (size_t) tc.rows * kHeads * (size_t) tc.splits * sizeof(float);
                    cudaGraph_t graph = nullptr;
                    bool cap = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
                    if (cap) {
                        cap = kernels::gather_kv_rows_fp8_split_batch_ring_dyn(
                                  dev_d, static_cast<const uint8_t*>(host_d), kPrefix, kRing, tags_d, ids_d, pos_d,
                                  tc.rows, scratch_a, kRowStride, static_cast<void*>(cs)) &&
                              kernels::sparse_attn_fp8_dyn_k(
                                  q_d, scratch_a, kRowStride, ident_d, pos_d, tc.rows, kHeads, kScale, out_a,
                                  static_cast<void*>(cs), tc.splits, po_a, pm_a, pl_a);
                        if (cap)
                            cap = cudaStreamEndCapture(cs, &graph) == cudaSuccess && graph != nullptr;
                        else
                            (void) cudaStreamEndCapture(cs, &graph);
                    }
                    cudaGraphExec_t exec = nullptr;
                    const bool inst = cap && graph != nullptr &&
                                      cudaGraphInstantiateWithFlags(&exec, graph, 0) == cudaSuccess &&
                                      exec != nullptr;
                    if (graph != nullptr) cudaGraphDestroy(graph);
                    char capture_label[160];
                    std::snprintf(capture_label, sizeof(capture_label),
                                  "capture/instantiate dynamic FP8 graph rows=%d splits=%d", tc.rows, tc.splits);
                    check(inst, capture_label);
                    if (inst) {
                        bool ok = true;
                        for (int count : counts) {
                            const int32_t p = count - 1;
                            ok = ok && cudaMemcpyAsync(pos_d, &p, sizeof(p), cudaMemcpyHostToDevice, cs) ==
                                           cudaSuccess &&
                                 cudaMemsetAsync(scratch_a, 0x5a, scratch_bytes, cs) == cudaSuccess &&
                                 cudaMemsetAsync(scratch_b, 0x5a, scratch_bytes, cs) == cudaSuccess &&
                                 cudaGraphLaunch(exec, cs) == cudaSuccess &&
                                 cudaStreamSynchronize(cs) == cudaSuccess;
                            kernels::gather_kv_rows_fp8_split_batch_ring(
                                dev_d, static_cast<const uint8_t*>(host_d), kPrefix, kRing, tags_d, ids_d, count,
                                tc.rows, scratch_b, kRowStride, nullptr);
                            if (tc.splits == 1) {
                                kernels::sparse_attn_fp8_batch(q_d, scratch_b, kRowStride, ident_d, count, tc.rows,
                                                               kHeads, kScale, out_b, nullptr);
                            } else {
                                kernels::sparse_attn_fp8_split(q_d, scratch_b, kRowStride, ident_d, count, tc.rows,
                                                               kHeads, kScale, po_b, pm_b, pl_b, tc.splits, out_b,
                                                               nullptr);
                            }
                            ok = ok && same_device_bytes(scratch_a, scratch_b, scratch_bytes) &&
                                 same_device_bytes(out_a, out_b, out_bytes);
                            if (tc.splits > 1)
                                ok = ok && same_device_bytes(po_a, po_b, po_bytes) &&
                                     same_device_bytes(pm_a, pm_b, pml_bytes) &&
                                     same_device_bytes(pl_a, pl_b, pml_bytes);
                        }
                        char replay_label[160];
                        std::snprintf(replay_label, sizeof(replay_label),
                                      "captured FP8 graph rows=%d splits=%d replays counts 1,2,17,2047,2048",
                                      tc.rows, tc.splits);
                        check(ok, replay_label);
                        cudaGraphExecDestroy(exec);
                    }
                }
                cudaStreamDestroy(cs);
            }
        }
    }
    cudaFree(full_d);
    cudaFree(dev_d);
    cudaFree(scratch_a);
    cudaFree(scratch_b);
    cudaFree(tags_d);
    cudaFree(pos_d);
    cudaFree(ids_d);
    cudaFree(ident_d);
    cudaFree(q_d);
    cudaFree(out_a);
    cudaFree(out_b);
    cudaFree(po_a);
    cudaFree(po_b);
    cudaFree(pm_a);
    cudaFree(pm_b);
    cudaFree(pl_a);
    cudaFree(pl_b);
    cudaFreeHost(host_h);
}

void run_split_cache_online_tests() {
    constexpr int kPrefix = 8, kRing = 64, kTail = 320, kCells = kPrefix + kTail;
    constexpr int kRingStart = kCells - kRing;
    constexpr int kHeads = 16, kDim = 256, kMaxRows = 8, kIdxStride = 2048;
    constexpr int kMaxSplits = 8;
    constexpr int64_t kRowStride = (int64_t) kIdxStride * kKvRowBytes;
    constexpr float kScale = 1.0f / 16.0f;
    const int kValues[] = {1, 17, 300, 511, 2048};
    const int kSplitValues[] = {2, 3, 8};

    std::vector<uint8_t> rows_h((size_t) kCells * kKvRowBytes);
    std::vector<float> kh(256), vh(256);
    for (int c = 0; c < kCells; ++c) {
        for (int d = 0; d < 256; ++d) {
            kh[d] = std::sin((float) (c * 131 + d) * 0.031f) * (0.5f + 0.01f * (c % 5));
            vh[d] = std::cos((float) (c * 97 + d) * 0.027f) * (0.2f + 0.005f * (c % 7));
        }
        quantize_kv_row(kh.data(), vh.data(), rows_h.data() + (size_t) c * kKvRowBytes);
    }

    void* host_map = nullptr;
    void* host_dev = nullptr;
    if (!mapped_alloc((size_t) kTail * kKvRowBytes, &host_map, &host_dev)) {
        check(false, "allocate split-cache mapped host rows");
        return;
    }
    uint8_t* host_hbuf = static_cast<uint8_t*>(host_map);
    std::vector<uint8_t> dev_h((size_t) (kPrefix + kRing) * kKvRowBytes, 0);
    std::vector<int32_t> tags_h(kRing, -1);
    for (int c = 0; c < kPrefix; ++c)
        std::memcpy(dev_h.data() + (size_t) c * kKvRowBytes, rows_h.data() + (size_t) c * kKvRowBytes,
                    kKvRowBytes);
    for (int c = kPrefix; c < kCells; ++c)
        std::memcpy(host_hbuf + (size_t) (c - kPrefix) * kKvRowBytes,
                    rows_h.data() + (size_t) c * kKvRowBytes, kKvRowBytes);
    for (int c = kRingStart; c < kCells; ++c) {
        const int slot = c & (kRing - 1);
        std::memcpy(dev_h.data() + (size_t) (kPrefix + slot) * kKvRowBytes,
                    rows_h.data() + (size_t) c * kKvRowBytes, kKvRowBytes);
        tags_h[slot] = c;
        // Ring-resident cells must read from VRAM; poison their mapped host copies.
        std::memcpy(host_hbuf + (size_t) (c - kPrefix) * kKvRowBytes,
                    rows_h.data() + (size_t) (c % kPrefix) * kKvRowBytes, kKvRowBytes);
    }

    auto pick_cell = [&](int r, int j) -> int32_t {
        const int step = j >> 2;
        switch (j & 3) {
        case 0: return (r * 3 + step) % kPrefix;
        case 1: return kRingStart + ((r * 5 + step * 7) % kRing);
        case 2: return kRingStart - kRing + ((r * 5 + step * 7) % kRing);
        default: return kPrefix + ((r * 13 + step * 5) % (kRingStart - kPrefix));
        }
    };
    bool has_prefix = false, has_ring = false, has_wrap = false, has_host = false;
    std::vector<int32_t> ids_h((size_t) kMaxRows * kIdxStride);
    for (int r = 0; r < kMaxRows; ++r) {
        for (int j = 0; j < kIdxStride; ++j) {
            const int32_t c = pick_cell(r, j);
            ids_h[(size_t) r * kIdxStride + j] = c;
            if (c < kPrefix)
                has_prefix = true;
            else if (tags_h[c & (kRing - 1)] == c) {
                has_ring = true;
                if ((c & (kRing - 1)) < (kRingStart & (kRing - 1))) has_wrap = true;
            } else
                has_host = true;
        }
    }
    check(has_prefix && has_ring && has_wrap && has_host,
          "split-cache selection pattern covers prefix, ring wrap and host tail");

    std::vector<int32_t> ident_h((size_t) kMaxRows * kIdxStride);
    for (int r = 0; r < kMaxRows; ++r)
        for (int j = 0; j < kIdxStride; ++j) ident_h[(size_t) r * kIdxStride + j] = j;
    std::vector<float> q_h((size_t) kMaxRows * kHeads * kDim);
    for (size_t i = 0; i < q_h.size(); ++i) q_h[i] = std::sin((float) i * 0.013f);

    uint8_t *dev_d = nullptr, *scratch = nullptr;
    int32_t *tags_d = nullptr, *ids_d = nullptr, *ident_d = nullptr;
    float *q_d = nullptr, *out_ref = nullptr, *out_new = nullptr;
    float *po_ref = nullptr, *po_new = nullptr, *pm_ref = nullptr, *pm_new = nullptr;
    float *pl_ref = nullptr, *pl_new = nullptr;
    const size_t out_max = (size_t) kMaxRows * kHeads * kDim * sizeof(float);
    const size_t po_max = (size_t) kMaxRows * kHeads * kMaxSplits * kDim * sizeof(float);
    const size_t pml_max = (size_t) kMaxRows * kHeads * kMaxSplits * sizeof(float);
    const bool alloc =
        cudaMalloc(&dev_d, dev_h.size()) == cudaSuccess &&
        cudaMalloc(&tags_d, tags_h.size() * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&ids_d, ids_h.size() * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&ident_d, ident_h.size() * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&scratch, (size_t) kMaxRows * (size_t) kRowStride) == cudaSuccess &&
        cudaMalloc(&q_d, q_h.size() * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&out_ref, out_max) == cudaSuccess && cudaMalloc(&out_new, out_max) == cudaSuccess &&
        cudaMalloc(&po_ref, po_max) == cudaSuccess && cudaMalloc(&po_new, po_max) == cudaSuccess &&
        cudaMalloc(&pm_ref, pml_max) == cudaSuccess && cudaMalloc(&pm_new, pml_max) == cudaSuccess &&
        cudaMalloc(&pl_ref, pml_max) == cudaSuccess && cudaMalloc(&pl_new, pml_max) == cudaSuccess;
    check(alloc, "allocate split-cache online attention buffers");
    if (alloc) {
        const bool uploaded =
            cudaMemcpy(dev_d, dev_h.data(), dev_h.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(tags_d, tags_h.data(), tags_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice) ==
                cudaSuccess &&
            cudaMemcpy(ids_d, ids_h.data(), ids_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(ident_d, ident_h.data(), ident_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice) ==
                cudaSuccess &&
            cudaMemcpy(q_d, q_h.data(), q_h.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
        check(uploaded, "upload split-cache online inputs");
        if (uploaded) {
            for (int k : kValues) {
                bool single_ok = true, split_ok = true;
                for (int T = 1; T <= kMaxRows; ++T) {
                    const size_t out_bytes = (size_t) T * kHeads * kDim * sizeof(float);
                    kernels::gather_kv_rows_fp8_split_batch_ring(
                        dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, k, T, scratch,
                        kRowStride, nullptr);
                    kernels::sparse_attn_fp8_online(q_d, scratch, kRowStride, ident_d, k, T, kHeads, kScale,
                                                    out_ref, nullptr);
                    const bool single_ok_t = kernels::sparse_attn_fp8_online_split_cache(
                                                  q_d, dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing,
                                                  tags_d, ids_d, k, T, kHeads, kScale, out_new, nullptr) &&
                                              same_device_bytes(out_ref, out_new, out_bytes);
                    if (!single_ok_t) {
                        std::printf("  split-cache single mismatch k=%d T=%d\n", k, T);
                        single_ok = false;
                    }
                    for (int splits : kSplitValues) {
                        const size_t po_bytes = (size_t) T * kHeads * splits * kDim * sizeof(float);
                        const size_t pml_bytes = (size_t) T * kHeads * splits * sizeof(float);
                        kernels::sparse_attn_fp8_online_split(q_d, scratch, kRowStride, ident_d, k, T, kHeads,
                                                              kScale, po_ref, pm_ref, pl_ref, splits, out_ref,
                                                              nullptr);
                        const bool split_ok_t = kernels::sparse_attn_fp8_online_split_cache(
                                                    q_d, dev_d, static_cast<const uint8_t*>(host_dev), kPrefix,
                                                    kRing, tags_d, ids_d, k, T, kHeads, kScale, out_new, nullptr,
                                                    splits, po_new, pm_new, pl_new) &&
                                                same_device_bytes(out_ref, out_new, out_bytes) &&
                                                same_device_bytes(po_ref, po_new, po_bytes) &&
                                                same_device_bytes(pm_ref, pm_new, pml_bytes) &&
                                                same_device_bytes(pl_ref, pl_new, pml_bytes);
                        if (!split_ok_t) {
                            std::printf("  split-cache split mismatch k=%d T=%d splits=%d\n", k, T, splits);
                            split_ok = false;
                        }
                    }
                }
                char label[160];
                std::snprintf(label, sizeof(label), "split-cache online single parity k=%d T=1..8", k);
                check(single_ok, label);
                std::snprintf(label, sizeof(label),
                              "split-cache online split parity k=%d splits=2,3,8 T=1..8", k);
                check(split_ok, label);
            }

            const int kNoRing = 300, kNoRingRows = 3;
            const size_t no_ring_bytes = (size_t) kNoRingRows * kHeads * kDim * sizeof(float);
            kernels::gather_kv_rows_fp8_split_batch_ring(
                dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, 0, nullptr, ids_d, kNoRing, kNoRingRows,
                scratch, kRowStride, nullptr);
            kernels::sparse_attn_fp8_online(q_d, scratch, kRowStride, ident_d, kNoRing, kNoRingRows, kHeads, kScale,
                                            out_ref, nullptr);
            const bool no_ring_ok = kernels::sparse_attn_fp8_online_split_cache(
                                        q_d, dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, 0, nullptr,
                                        ids_d, kNoRing, kNoRingRows, kHeads, kScale, out_new, nullptr) &&
                                    same_device_bytes(out_ref, out_new, no_ring_bytes);
            check(no_ring_ok, "split-cache online matches gather path with ring_cells=0");

            auto refuse = [&](const float* qv, const uint8_t* dv, const uint8_t* hv, int prefix, int ring,
                              const int32_t* tg, const int32_t* ids, int kval, int rows, int heads, float* outv,
                              int splits, float* po, float* pm, float* pl) {
                return !kernels::sparse_attn_fp8_online_split_cache(qv, dv, hv, prefix, ring, tg, ids, kval, rows,
                                                                    heads, kScale, outv, nullptr, splits, po, pm, pl);
            };
            const bool refused =
                refuse(nullptr, dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, 17, 1,
                       kHeads, out_ref, 1, nullptr, nullptr, nullptr) &&
                refuse(q_d, nullptr, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, 17, 1,
                       kHeads, out_ref, 1, nullptr, nullptr, nullptr) &&
                refuse(q_d, dev_d, nullptr, kPrefix, kRing, tags_d, ids_d, 17, 1, kHeads, out_ref, 1, nullptr,
                       nullptr, nullptr) &&
                refuse(q_d, dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, nullptr, 17, 1,
                       kHeads, out_ref, 1, nullptr, nullptr, nullptr) &&
                refuse(q_d, dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, 17, 1,
                       kHeads, nullptr, 1, nullptr, nullptr, nullptr) &&
                refuse(q_d, dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, 0, 1,
                       kHeads, out_ref, 1, nullptr, nullptr, nullptr) &&
                refuse(q_d, dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, 2049, 1,
                       kHeads, out_ref, 1, nullptr, nullptr, nullptr) &&
                refuse(q_d, dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, 17, 0,
                       kHeads, out_ref, 1, nullptr, nullptr, nullptr) &&
                refuse(q_d, dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, 17, 70000,
                       kHeads, out_ref, 1, nullptr, nullptr, nullptr) &&
                refuse(q_d, dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, 17, 1, 8,
                       out_ref, 1, nullptr, nullptr, nullptr) &&
                refuse(q_d, dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, 17, 1, 32,
                       out_ref, 1, nullptr, nullptr, nullptr) &&
                refuse(q_d, dev_d, static_cast<const uint8_t*>(host_dev), -1, kRing, tags_d, ids_d, 17, 1, kHeads,
                       out_ref, 1, nullptr, nullptr, nullptr) &&
                refuse(q_d, dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, -1, tags_d, ids_d, 17, 1,
                       kHeads, out_ref, 1, nullptr, nullptr, nullptr) &&
                refuse(q_d, dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, 3, tags_d, ids_d, 17, 1, kHeads,
                       out_ref, 1, nullptr, nullptr, nullptr) &&
                refuse(q_d, dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, nullptr, ids_d, 17, 1,
                       kHeads, out_ref, 1, nullptr, nullptr, nullptr) &&
                refuse(q_d, dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, 17, 1,
                       kHeads, out_ref, 0, nullptr, nullptr, nullptr) &&
                refuse(q_d, dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, 17, 1,
                       kHeads, out_ref, 17, nullptr, nullptr, nullptr) &&
                refuse(q_d, dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, 17, 1,
                       kHeads, out_ref, 2, nullptr, pm_ref, pl_ref) &&
                refuse(q_d, dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, 17, 1,
                       kHeads, out_ref, 2, po_ref, nullptr, pl_ref) &&
                refuse(q_d, dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, 17, 1,
                       kHeads, out_ref, 2, po_ref, pm_ref, nullptr);
            check(refused, "split-cache online refuses unsupported geometry");
            check(cuda_ok("split-cache online refusal checks"),
                  "split-cache online refusal checks leave no device error");

            cudaStream_t cs = nullptr;
            bool cap = cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) == cudaSuccess;
            if (!cap) check(false, "create split-cache online capture stream");
            if (cap) {
                const int T = 3, splits = 3, k = 300;
                const size_t out_bytes = (size_t) T * kHeads * kDim * sizeof(float);
                const size_t po_bytes = (size_t) T * kHeads * splits * kDim * sizeof(float);
                const size_t pml_bytes = (size_t) T * kHeads * splits * sizeof(float);
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                bool captured = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
                if (captured) {
                    captured = kernels::sparse_attn_fp8_online_split_cache(
                        q_d, dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, k, T,
                        kHeads, kScale, out_new, static_cast<void*>(cs), splits, po_new, pm_new, pl_new);
                    if (captured)
                        captured = cudaStreamEndCapture(cs, &graph) == cudaSuccess && graph != nullptr;
                    else
                        (void) cudaStreamEndCapture(cs, &graph);
                }
                const bool inst = captured && graph != nullptr &&
                                  cudaGraphInstantiateWithFlags(&exec, graph, 0) == cudaSuccess && exec != nullptr;
                if (graph != nullptr) cudaGraphDestroy(graph);
                bool graph_ok = inst;
                if (inst) {
                    graph_ok = cudaGraphLaunch(exec, cs) == cudaSuccess && cudaStreamSynchronize(cs) == cudaSuccess;
                    kernels::gather_kv_rows_fp8_split_batch_ring(
                        dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, k, T,
                        scratch, kRowStride, nullptr);
                    kernels::sparse_attn_fp8_online_split(q_d, scratch, kRowStride, ident_d, k, T, kHeads, kScale,
                                                          po_ref, pm_ref, pl_ref, splits, out_ref, nullptr);
                    graph_ok = graph_ok && same_device_bytes(out_ref, out_new, out_bytes) &&
                               same_device_bytes(po_ref, po_new, po_bytes) &&
                               same_device_bytes(pm_ref, pm_new, pml_bytes) &&
                               same_device_bytes(pl_ref, pl_new, pml_bytes);
                    cudaGraphExecDestroy(exec);
                }
                check(graph_ok, "split-cache online captures and replays in a CUDA graph");
                cudaStreamDestroy(cs);
            }
        }
    }
    cudaFree(dev_d);
    cudaFree(tags_d);
    cudaFree(ids_d);
    cudaFree(ident_d);
    cudaFree(scratch);
    cudaFree(q_d);
    cudaFree(out_ref);
    cudaFree(out_new);
    cudaFree(po_ref);
    cudaFree(po_new);
    cudaFree(pm_ref);
    cudaFree(pm_new);
    cudaFree(pl_ref);
    cudaFree(pl_new);
    cudaFreeHost(host_map);
}

// Golden hashes, alignment-fallback parity, path parity and CUDA graph replay for the optimized
// short-context FP8 attention path at model geometry (heads=16, head_dim=256, k=2048).
void run_optimized_fp8_attention_tests() {
    constexpr int kCells = 2048, kHeads = 16, kDim = 256, kMaxRows = 8, kMaxSplits = 8;
    constexpr float kScale = 1.0f / 16.0f;
    const uint64_t kGolden[kMaxRows] = {
        0x5bc4e0ee54d5a23full, 0xe93f7e9b9609baa5ull, 0x334d11632b096bf4ull, 0x091c295afd4130a6ull,
        0x9a612f24e60d8e4full, 0x50f69e0267c784c8ull, 0x316fde652cfd6110ull, 0x5b511dd36f8c0c73ull};
    auto splits_for = [](int rows) { return rows == 1 ? 8 : rows == 2 ? 4 : rows <= 4 ? 2 : 1; };
    auto fnv64 = [](const void* data, size_t bytes) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        uint64_t h = 1469598103934665603ull;
        for (size_t i = 0; i < bytes; ++i) {
            h ^= p[i];
            h *= 1099511628211ull;
        }
        return h;
    };

    std::vector<uint8_t> rows_h((size_t) kCells * kKvRowBytes);
    for (int c = 0; c < kCells; ++c) {
        float k[256], v[256];
        for (int d = 0; d < 256; ++d) {
            k[d] = (float) (((c * 37 + d * 11) % 251) - 125) * (1.0f / 128.0f);
            v[d] = (float) (((c * 53 + d * 7) % 197) - 98) * (1.0f / 64.0f);
        }
        quantize_kv_row(k, v, rows_h.data() + (size_t) c * kKvRowBytes);
    }
    std::vector<uint8_t> urows_h(rows_h.size() + 16, 0);
    std::memcpy(urows_h.data() + 4, rows_h.data(), rows_h.size());
    std::vector<float> q_h((size_t) kMaxRows * kHeads * kDim);
    for (size_t i = 0; i < q_h.size(); ++i)
        q_h[i] = (float) ((((int) ((i * 37) % 251))) - 125) * (1.0f / 64.0f);
    std::vector<int32_t> idx_h((size_t) kMaxRows * 2048);
    for (int r = 0; r < kMaxRows; ++r)
        for (int j = 0; j < 2048; ++j)
            idx_h[(size_t) r * 2048 + j] =
                (int32_t) (((uint64_t) j * 2654435761ull + (uint64_t) r * 40503ull) % kCells);

    uint8_t *rows_d = nullptr, *urows_d = nullptr;
    float *q_d = nullptr, *out_a = nullptr, *out_b = nullptr;
    float *po_a = nullptr, *po_b = nullptr, *pm_a = nullptr, *pm_b = nullptr, *pl_a = nullptr, *pl_b = nullptr;
    int32_t *idx_d = nullptr, *pos_d = nullptr;
    const size_t out_max = (size_t) kMaxRows * kHeads * kDim * sizeof(float);
    const size_t po_max = (size_t) kMaxRows * kHeads * kMaxSplits * kDim * sizeof(float);
    const size_t pml_max = (size_t) kMaxRows * kHeads * kMaxSplits * sizeof(float);
    const bool alloc =
        cudaMalloc(&rows_d, rows_h.size()) == cudaSuccess && cudaMalloc(&urows_d, urows_h.size()) == cudaSuccess &&
        cudaMalloc(&q_d, q_h.size() * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&out_a, out_max) == cudaSuccess && cudaMalloc(&out_b, out_max) == cudaSuccess &&
        cudaMalloc(&po_a, po_max) == cudaSuccess && cudaMalloc(&po_b, po_max) == cudaSuccess &&
        cudaMalloc(&pm_a, pml_max) == cudaSuccess && cudaMalloc(&pm_b, pml_max) == cudaSuccess &&
        cudaMalloc(&pl_a, pml_max) == cudaSuccess && cudaMalloc(&pl_b, pml_max) == cudaSuccess &&
        cudaMalloc(&idx_d, idx_h.size() * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&pos_d, sizeof(int32_t)) == cudaSuccess;
    check(alloc, "allocate optimized FP8 attention test buffers");
    if (!alloc) return;
    const bool uploaded =
        cudaMemcpy(rows_d, rows_h.data(), rows_h.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(urows_d, urows_h.data(), urows_h.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(q_d, q_h.data(), q_h.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(idx_d, idx_h.data(), idx_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess;
    check(uploaded, "upload optimized FP8 attention test inputs");
    if (!uploaded) return;
    int32_t pos = 2047;
    cudaMemcpy(pos_d, &pos, sizeof(pos), cudaMemcpyHostToDevice);

    bool golden_ok = true, unaligned_ok = true, path_ok = true;
    for (int T = 1; T <= kMaxRows; ++T) {
        const int splits = splits_for(T);
        const size_t out_bytes = (size_t) T * kHeads * kDim * sizeof(float);
        const size_t po_bytes = (size_t) T * kHeads * splits * kDim * sizeof(float);
        const size_t pml_bytes = (size_t) T * kHeads * splits * sizeof(float);
        bool ok = kernels::sparse_attn_fp8_dyn_k(q_d, rows_d, 0, idx_d, pos_d, T, kHeads, kScale, out_a, nullptr,
                                                 splits, splits > 1 ? po_a : nullptr,
                                                 splits > 1 ? pm_a : nullptr, splits > 1 ? pl_a : nullptr);
        cudaDeviceSynchronize();
        std::vector<float> out((size_t) T * kHeads * kDim);
        ok = ok && cudaMemcpy(out.data(), out_a, out_bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
        const uint64_t h = fnv64(out.data(), out_bytes);
        if (h != kGolden[T - 1]) {
            std::printf("  golden mismatch T=%d splits=%d got=%016llx want=%016llx\n", T, splits,
                        (unsigned long long) h, (unsigned long long) kGolden[T - 1]);
            golden_ok = false;
        }
        // Misaligned cache base (4-byte aligned, not 16-byte) exercises the scalar dot fallback.
        ok = ok && kernels::sparse_attn_fp8_dyn_k(q_d, urows_d + 4, 0, idx_d, pos_d, T, kHeads, kScale, out_b,
                                                 nullptr, splits, splits > 1 ? po_b : nullptr,
                                                 splits > 1 ? pm_b : nullptr, splits > 1 ? pl_b : nullptr);
        cudaDeviceSynchronize();
        unaligned_ok = unaligned_ok && ok && same_device_bytes(out_a, out_b, out_bytes) &&
                       (splits == 1 || (same_device_bytes(po_a, po_b, po_bytes) &&
                                        same_device_bytes(pm_a, pm_b, pml_bytes) &&
                                        same_device_bytes(pl_a, pl_b, pml_bytes)));
        if (splits == 1) {
            kernels::sparse_attn_fp8_batch(q_d, rows_d, 0, idx_d, 2048, T, kHeads, kScale, out_b, nullptr);
            cudaDeviceSynchronize();
            path_ok = path_ok && same_device_bytes(out_a, out_b, out_bytes);
            for (int r = 0; r < T; ++r)
                kernels::sparse_attn_fp8(q_d + (size_t) r * kHeads * kDim, rows_d,
                                         idx_d + (size_t) r * 2048, 2048, kHeads, kScale,
                                         out_b + (size_t) r * kHeads * kDim, nullptr);
            cudaDeviceSynchronize();
            path_ok = path_ok && same_device_bytes(out_a, out_b, out_bytes);
        } else {
            kernels::sparse_attn_fp8_split(q_d, rows_d, 0, idx_d, 2048, T, kHeads, kScale, po_b, pm_b, pl_b,
                                           splits, out_b, nullptr);
            cudaDeviceSynchronize();
            path_ok = path_ok && same_device_bytes(out_a, out_b, out_bytes) &&
                      same_device_bytes(po_a, po_b, po_bytes) &&
                      same_device_bytes(pm_a, pm_b, pml_bytes) &&
                      same_device_bytes(pl_a, pl_b, pml_bytes);
        }
    }
    check(golden_ok, "optimized FP8 attention T=1..8 matches golden output hashes");
    check(unaligned_ok, "misaligned FP8 cache fallback matches aligned cache bitwise T=1..8");
    check(path_ok, "optimized dynamic FP8 attention matches batch/split/single-row paths bitwise T=1..8");

    std::rotate(rows_h.begin(), rows_h.begin() + kKvRowBytes, rows_h.end());
    check(cudaMemcpy(urows_d + 4, rows_h.data(), rows_h.size(), cudaMemcpyHostToDevice) == cudaSuccess,
          "give alternate FP8 sessions different cache contents");
    for (int width : {1, 2}) {
        const int splits = splits_for(width);
        const int counts[] = {1, 95, 517, kCells};
        kernels::SparseFp8Batch batch{};
        for (int s = 0; s < 4; ++s) {
            const int row = s * width;
            const size_t qoff = (size_t) row * kHeads * kDim;
            const size_t off = (size_t) row * kHeads * splits;
            const uint8_t* cache = s % 2 ? urows_d + 4 : rows_d;
            kernels::sparse_attn_fp8_split(q_d + qoff, cache, 0, idx_d + row * kCells, counts[s], width,
                                           kHeads, kScale, po_a + off * kDim, pm_a + off, pl_a + off, splits,
                                           out_a + qoff, nullptr);
            for (int r = 0; r < width; ++r)
                batch.row[row + r] = {cache, idx_d + (row + r) * kCells, std::min(kCells, counts[s] + r)};
        }
        kernels::sparse_attn_fp8_sessions(q_d, batch, 4 * width, kHeads, kScale, po_b, pm_b, pl_b, splits, out_b, nullptr);
        const size_t n = (size_t) 4 * width * kHeads * sizeof(float);
        check(cudaDeviceSynchronize() == cudaSuccess && same_device_bytes(out_a, out_b, n * kDim) &&
                  same_device_bytes(po_a, po_b, n * splits * kDim) && same_device_bytes(pm_a, pm_b, n * splits) &&
                  same_device_bytes(pl_a, pl_b, n * splits), "FP8 session grid matches independent splits and outputs");
    }

    cudaStream_t cs = nullptr;
    const bool stream_ok = cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) == cudaSuccess;
    check(stream_ok, "create optimized FP8 attention graph stream");
    for (int T = 1; T <= kMaxRows && stream_ok; ++T) {
        const int splits = splits_for(T);
        const size_t out_bytes = (size_t) T * kHeads * kDim * sizeof(float);
        const size_t po_bytes = (size_t) T * kHeads * splits * kDim * sizeof(float);
        const size_t pml_bytes = (size_t) T * kHeads * splits * sizeof(float);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        bool cap = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
        if (cap) {
            cap = kernels::sparse_attn_fp8_dyn_k(
                q_d, rows_d, 0, idx_d, pos_d, T, kHeads, kScale, out_a, static_cast<void*>(cs), splits,
                splits > 1 ? po_a : nullptr, splits > 1 ? pm_a : nullptr, splits > 1 ? pl_a : nullptr);
            if (cap)
                cap = cudaStreamEndCapture(cs, &graph) == cudaSuccess && graph != nullptr;
            else
                (void) cudaStreamEndCapture(cs, &graph);
        }
        const bool inst = cap && graph != nullptr &&
                          cudaGraphInstantiateWithFlags(&exec, graph, 0) == cudaSuccess && exec != nullptr;
        if (graph != nullptr) cudaGraphDestroy(graph);
        bool graph_ok = inst;
        if (inst) {
            for (int count : {1, 17, 2047, 2048}) {
                const int32_t p = count - 1;
                graph_ok = graph_ok && cudaMemcpyAsync(pos_d, &p, sizeof(p), cudaMemcpyHostToDevice, cs) == cudaSuccess &&
                           cudaMemsetAsync(out_a, 0, out_bytes, cs) == cudaSuccess &&
                           cudaGraphLaunch(exec, cs) == cudaSuccess &&
                           cudaStreamSynchronize(cs) == cudaSuccess;
                graph_ok = graph_ok && kernels::sparse_attn_fp8_dyn_k(
                                          q_d, rows_d, 0, idx_d, pos_d, T, kHeads, kScale, out_b, nullptr, splits,
                                          splits > 1 ? po_b : nullptr, splits > 1 ? pm_b : nullptr,
                                          splits > 1 ? pl_b : nullptr);
                cudaDeviceSynchronize();
                graph_ok = graph_ok && same_device_bytes(out_a, out_b, out_bytes) &&
                           (splits == 1 || (same_device_bytes(po_a, po_b, po_bytes) &&
                                            same_device_bytes(pm_a, pm_b, pml_bytes) &&
                                            same_device_bytes(pl_a, pl_b, pml_bytes)));
            }
            cudaGraphExecDestroy(exec);
        }
        char label[160];
        std::snprintf(label, sizeof(label), "optimized FP8 attention T=%d splits=%d captures and replays counts", T,
                      splits);
        check(graph_ok, label);
    }
    if (cs) cudaStreamDestroy(cs);
    cudaFree(rows_d); cudaFree(urows_d); cudaFree(q_d); cudaFree(out_a); cudaFree(out_b);
    cudaFree(po_a); cudaFree(po_b); cudaFree(pm_a); cudaFree(pm_b); cudaFree(pl_a); cudaFree(pl_b);
    cudaFree(idx_d); cudaFree(pos_d);
}

void run_union_fp8_tests() {
    constexpr int kPrefix = 8, kRing = 64, kTail = 320, kCells = kPrefix + kTail;
    constexpr int kRingStart = kCells - kRing;
    constexpr int kHeads = 16, kDim = 256, kMaxRows = 8, kStride = 2048;
    constexpr int kMaxSplits = 8;
    constexpr int64_t kRowStride = (int64_t) kStride * kKvRowBytes;
    constexpr float kScale = 1.0f / 16.0f;
    const size_t workspace_bytes = kernels::kv_union_workspace_bytes();
    check(workspace_bytes > 0, "union FP8 workspace size");

    std::vector<uint8_t> rows_h((size_t) kCells * kKvRowBytes);
    std::vector<float> kh(256), vh(256);
    for (int c = 0; c < kCells; ++c) {
        for (int d = 0; d < 256; ++d) {
            kh[d] = std::sin((float) (c * 131 + d) * 0.031f) * (0.5f + 0.01f * (c % 5));
            vh[d] = std::cos((float) (c * 97 + d) * 0.027f) * (0.2f + 0.005f * (c % 7));
        }
        quantize_kv_row(kh.data(), vh.data(), rows_h.data() + (size_t) c * kKvRowBytes);
    }

    void* host_map = nullptr;
    void* host_dev = nullptr;
    if (!mapped_alloc((size_t) kTail * kKvRowBytes, &host_map, &host_dev)) {
        check(false, "allocate union FP8 mapped host tail");
        return;
    }
    uint8_t* host_h = static_cast<uint8_t*>(host_map);
    std::vector<uint8_t> dev_h((size_t) (kPrefix + kRing) * kKvRowBytes, 0);
    std::vector<int32_t> tags_h(kRing, -1);
    for (int c = kPrefix; c < kCells; ++c)
        std::memcpy(host_h + (size_t) (c - kPrefix) * kKvRowBytes, rows_h.data() + (size_t) c * kKvRowBytes,
                    kKvRowBytes);
    for (int c = 0; c < kPrefix; ++c)
        std::memcpy(dev_h.data() + (size_t) c * kKvRowBytes, rows_h.data() + (size_t) c * kKvRowBytes,
                    kKvRowBytes);
    for (int c = kRingStart; c < kCells; ++c) {
        const int slot = c & (kRing - 1);
        std::memcpy(dev_h.data() + (size_t) (kPrefix + slot) * kKvRowBytes,
                    rows_h.data() + (size_t) c * kKvRowBytes, kKvRowBytes);
        tags_h[slot] = c;
        // Poison the host mirror so a wrong fallback read for a tagged ring cell differs.
        std::memcpy(host_h + (size_t) (c - kPrefix) * kKvRowBytes,
                    rows_h.data() + (size_t) (c % kPrefix) * kKvRowBytes, kKvRowBytes);
    }
    const int mismatch_cells[3] = {kRingStart + 3, kRingStart + 31, kCells - 2};
    const int stale_tags[3] = {-1, mismatch_cells[1] + 1, mismatch_cells[2] - 1};
    for (int i = 0; i < 3; ++i) {
        const int c = mismatch_cells[i];
        const int slot = c & (kRing - 1);
        tags_h[slot] = stale_tags[i];
        // Host holds the true row; the ring slot holds a different row. Matching the tag without
        // checking the cell id would read the wrong bytes.
        std::memcpy(host_h + (size_t) (c - kPrefix) * kKvRowBytes, rows_h.data() + (size_t) c * kKvRowBytes,
                    kKvRowBytes);
        std::memcpy(dev_h.data() + (size_t) (kPrefix + slot) * kKvRowBytes,
                    rows_h.data() + (size_t) (slot % kPrefix) * kKvRowBytes, kKvRowBytes);
    }

    std::vector<int32_t> ids_h((size_t) kMaxRows * kStride);
    for (int r = 0; r < kMaxRows; ++r) {
        for (int j = 0; j < kStride; ++j) {
            const int q = j / 5;
            int32_t c;
            switch (j % 5) {
            case 0: c = (q + r) % kPrefix; break;
            case 1: c = kPrefix + ((q * 7 + r * 3) % (kRingStart - kPrefix)); break;
            case 2: c = kRingStart + ((q * 11 + r) % kRing); break;
            case 3: c = mismatch_cells[(q + r) % 3]; break;
            default:
                c = (r % 2 == 0) ? (kPrefix + (q % 16)) : (kRingStart + (q % kRing));
                break;
            }
            ids_h[(size_t) r * kStride + j] = c;
        }
    }
    std::vector<int32_t> ident_h((size_t) kMaxRows * kStride);
    for (int r = 0; r < kMaxRows; ++r)
        for (int j = 0; j < kStride; ++j) ident_h[(size_t) r * kStride + j] = j;
    std::vector<float> q_h((size_t) kMaxRows * kHeads * kDim);
    for (size_t i = 0; i < q_h.size(); ++i) q_h[i] = std::sin((float) i * 0.013f);

    uint8_t *dev_d = nullptr, *scratch_old = nullptr, *scratch_new = nullptr;
    int32_t *tags_d = nullptr, *ids_d = nullptr, *ident_d = nullptr, *remap_d = nullptr, *pos_d = nullptr;
    void* workspace_d = nullptr;
    float *q_d = nullptr, *out_ref = nullptr, *out_new = nullptr;
    float *po_ref = nullptr, *po_new = nullptr, *pm_ref = nullptr, *pm_new = nullptr;
    float *pl_ref = nullptr, *pl_new = nullptr;
    const size_t out_max = (size_t) kMaxRows * kHeads * kDim * sizeof(float);
    const size_t po_max = (size_t) kMaxRows * kHeads * kMaxSplits * kDim * sizeof(float);
    const size_t pml_max = (size_t) kMaxRows * kHeads * kMaxSplits * sizeof(float);
    const bool alloc =
        cudaMalloc(&dev_d, dev_h.size()) == cudaSuccess &&
        cudaMalloc(&tags_d, tags_h.size() * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&ids_d, ids_h.size() * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&ident_d, ident_h.size() * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&remap_d, ids_h.size() * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&pos_d, sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&workspace_d, workspace_bytes) == cudaSuccess &&
        cudaMalloc(&scratch_old, (size_t) kMaxRows * kRowStride) == cudaSuccess &&
        cudaMalloc(&scratch_new, (size_t) kMaxRows * kRowStride) == cudaSuccess &&
        cudaMalloc(&q_d, q_h.size() * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&out_ref, out_max) == cudaSuccess && cudaMalloc(&out_new, out_max) == cudaSuccess &&
        cudaMalloc(&po_ref, po_max) == cudaSuccess && cudaMalloc(&po_new, po_max) == cudaSuccess &&
        cudaMalloc(&pm_ref, pml_max) == cudaSuccess && cudaMalloc(&pm_new, pml_max) == cudaSuccess &&
        cudaMalloc(&pl_ref, pml_max) == cudaSuccess && cudaMalloc(&pl_new, pml_max) == cudaSuccess;
    check(alloc, "allocate union FP8 parity buffers");
    if (!alloc) {
        cudaFreeHost(host_map);
        return;
    }
    const bool uploaded =
        cudaMemsetAsync(workspace_d, 0x5a, workspace_bytes) == cudaSuccess &&
        cudaMemcpy(dev_d, dev_h.data(), dev_h.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(tags_d, tags_h.data(), tags_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(ids_d, ids_h.data(), ids_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(ident_d, ident_h.data(), ident_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(q_d, q_h.data(), q_h.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    check(uploaded, "upload union FP8 parity inputs");
    if (!uploaded) return;

    auto row_width = [&](int nk_base, int dyn_pos, int row) {
        if (dyn_pos >= 0) return std::min(kStride, dyn_pos + 1 + row);
        return std::min(kStride, nk_base + row);
    };
    std::vector<int32_t> remap_h((size_t) kMaxRows * kStride);
    auto validate_map = [&](int T, int nk_base, int dyn_pos, int& out_unique) {
        bool ok = true;
        const int max_entries = T * kStride;
        std::vector<int32_t> cell_u(kCells, -1), u_cell(max_entries, -1);
        int max_u = -1;
        for (int r = 0; r < T && ok; ++r) {
            const int width = row_width(nk_base, dyn_pos, r);
            for (int s = 0; s < width; ++s) {
                const int32_t cell = ids_h[(size_t) r * kStride + s];
                const int32_t u = remap_h[(size_t) r * kStride + s];
                if (u < 0 || u >= max_entries || cell < 0 || cell >= kCells) {
                    ok = false;
                    break;
                }
                if (cell_u[cell] < 0)
                    cell_u[cell] = u;
                else if (cell_u[cell] != u)
                    ok = false;
                if (u_cell[u] < 0)
                    u_cell[u] = cell;
                else if (u_cell[u] != cell)
                    ok = false;
                max_u = std::max(max_u, (int) u);
            }
        }
        for (int u = 0; u <= max_u && ok; ++u)
            if (u_cell[u] < 0) ok = false;
        out_unique = max_u + 1;
        return ok;
    };
    auto download_remap = [&](int T) {
        return cudaMemcpy(remap_h.data(), remap_d, (size_t) T * kStride * sizeof(int32_t),
                          cudaMemcpyDeviceToHost) == cudaSuccess;
    };
    auto static_case = [&](int T, int nk_base, int splits, int& unique) {
        bool ok = kernels::gather_kv_rows_fp8_split_batch_ring_union(
            dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, nk_base, nullptr, T,
            scratch_new, remap_d, workspace_d, nullptr);
        kernels::gather_kv_rows_fp8_split_batch_ring(dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing,
                                                     tags_d, ids_d, nk_base, T, scratch_old, kRowStride, nullptr);
        ok = ok && download_remap(T) && validate_map(T, nk_base, -1, unique);
        const size_t out_bytes = (size_t) T * kHeads * kDim * sizeof(float);
        if (splits == 1) {
            kernels::sparse_attn_fp8_batch(q_d, scratch_old, kRowStride, ident_d, nk_base, T, kHeads, kScale,
                                           out_ref, nullptr);
            kernels::sparse_attn_fp8_batch(q_d, scratch_new, 0, remap_d, nk_base, T, kHeads, kScale, out_new,
                                           nullptr);
            ok = ok && same_device_bytes(out_ref, out_new, out_bytes);
        } else {
            const size_t po_bytes = (size_t) T * kHeads * splits * kDim * sizeof(float);
            const size_t pml_bytes = (size_t) T * kHeads * splits * sizeof(float);
            kernels::sparse_attn_fp8_split(q_d, scratch_old, kRowStride, ident_d, nk_base, T, kHeads, kScale,
                                           po_ref, pm_ref, pl_ref, splits, out_ref, nullptr);
            kernels::sparse_attn_fp8_split(q_d, scratch_new, 0, remap_d, nk_base, T, kHeads, kScale, po_new,
                                           pm_new, pl_new, splits, out_new, nullptr);
            ok = ok && same_device_bytes(out_ref, out_new, out_bytes) &&
                 same_device_bytes(po_ref, po_new, po_bytes) &&
                 same_device_bytes(pm_ref, pm_new, pml_bytes) && same_device_bytes(pl_ref, pl_new, pml_bytes);
        }
        return ok;
    };
    auto dyn_case = [&](int T, int pos, int splits, bool validate, int& unique) {
        const int32_t p = pos;
        bool ok = cudaMemcpy(pos_d, &p, sizeof(p), cudaMemcpyHostToDevice) == cudaSuccess;
        ok = ok && kernels::gather_kv_rows_fp8_split_batch_ring_union(
                       dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, 0, pos_d, T,
                       scratch_new, remap_d, workspace_d, nullptr);
        kernels::gather_kv_rows_fp8_split_batch_ring_dyn(
            dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, pos_d, T, scratch_old,
            kRowStride, nullptr);
        if (validate) ok = ok && download_remap(T) && validate_map(T, 0, pos, unique);
        const size_t out_bytes = (size_t) T * kHeads * kDim * sizeof(float);
        if (splits == 1) {
            kernels::sparse_attn_fp8_dyn_k(q_d, scratch_old, kRowStride, ident_d, pos_d, T, kHeads, kScale, out_ref,
                                           nullptr);
            kernels::sparse_attn_fp8_dyn_k(q_d, scratch_new, 0, remap_d, pos_d, T, kHeads, kScale, out_new,
                                           nullptr);
            ok = ok && same_device_bytes(out_ref, out_new, out_bytes);
        } else {
            const size_t po_bytes = (size_t) T * kHeads * splits * kDim * sizeof(float);
            const size_t pml_bytes = (size_t) T * kHeads * splits * sizeof(float);
            kernels::sparse_attn_fp8_dyn_k(q_d, scratch_old, kRowStride, ident_d, pos_d, T, kHeads, kScale, out_ref,
                                           nullptr, splits, po_ref, pm_ref, pl_ref);
            kernels::sparse_attn_fp8_dyn_k(q_d, scratch_new, 0, remap_d, pos_d, T, kHeads, kScale, out_new,
                                           nullptr, splits, po_new, pm_new, pl_new);
            ok = ok && same_device_bytes(out_ref, out_new, out_bytes) &&
                 same_device_bytes(po_ref, po_new, po_bytes) &&
                 same_device_bytes(pm_ref, pm_new, pml_bytes) && same_device_bytes(pl_ref, pl_new, pml_bytes);
        }
        return ok;
    };

    for (int nk_base : {1, 17, 300, 511, 2048}) {
        bool ok = true;
        for (int T = 1; T <= kMaxRows; ++T) {
            int unique = 0;
            ok = ok && static_case(T, nk_base, 1, unique);
        }
        char label[176];
        std::snprintf(label, sizeof(label), "union FP8 static gather + batch attention parity k=%d T=1..8",
                      nk_base);
        check(ok, label);
    }
    for (int pos : {0, 16, 299, 510, 2047}) {
        bool ok = true;
        for (int T = 1; T <= kMaxRows; ++T) {
            int unique = 0;
            ok = ok && dyn_case(T, pos, 1, true, unique);
        }
        char label[176];
        std::snprintf(label, sizeof(label), "union FP8 dyn gather + dyn_k(splits=1) parity p=%d T=1..8", pos);
        check(ok, label);
    }
    for (int splits : {2, 3, 8}) {
        bool ok = true;
        for (int T = 1; T <= kMaxRows; ++T) {
            int unique = 0;
            ok = ok && static_case(T, 511, splits, unique) && static_case(T, 2048, splits, unique);
            ok = ok && dyn_case(T, 510, splits, false, unique) && dyn_case(T, 2047, splits, false, unique);
        }
        char label[176];
        std::snprintf(label, sizeof(label), "union FP8 split attention parity splits=%d T=1..8", splits);
        check(ok, label);
    }

    // Direct byte check: every remapped union row equals the expected source row bytes, including
    // prefix, tagged ring, mismatched-tag host fallback and plain host-tail cells.
    {
        bool ok = kernels::gather_kv_rows_fp8_split_batch_ring_union(
            dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, 2048, nullptr, kMaxRows,
            scratch_new, remap_d, workspace_d, nullptr);
        int unique = 0;
        ok = ok && download_remap(kMaxRows) && validate_map(kMaxRows, 2048, -1, unique);
        std::vector<uint8_t> got((size_t) unique * kKvRowBytes);
        ok = ok && unique > 0 &&
             cudaMemcpy(got.data(), scratch_new, got.size(), cudaMemcpyDeviceToHost) == cudaSuccess;
        bool bytes_ok = ok;
        for (int r = 0; r < kMaxRows && bytes_ok; ++r) {
            for (int s = 0; s < kStride; ++s) {
                const int32_t cell = ids_h[(size_t) r * kStride + s];
                const int32_t u = remap_h[(size_t) r * kStride + s];
                if (std::memcmp(got.data() + (size_t) u * kKvRowBytes,
                                rows_h.data() + (size_t) cell * kKvRowBytes, kKvRowBytes) != 0) {
                    bytes_ok = false;
                    break;
                }
            }
        }
        check(ok && bytes_ok, "union FP8 unique scratch rows match resolved source bytes (prefix/ring/host/mismatch)");
    }
    // Ring disabled: cells beyond prefix resolve to the mapped host copy even when a stale tag
    // would match; parity follows the existing ring_cells=0 gather.
    {
        bool ok = true;
        int unique = 0;
        for (int T : {1, 3, 8}) {
            ok = ok && kernels::gather_kv_rows_fp8_split_batch_ring_union(
                           dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, 0, nullptr, ids_d, 300,
                           nullptr, T, scratch_new, remap_d, workspace_d, nullptr);
            kernels::gather_kv_rows_fp8_split_batch_ring(
                dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, 0, nullptr, ids_d, 300, T, scratch_old,
                kRowStride, nullptr);
            ok = ok && download_remap(T) && validate_map(T, 300, -1, unique);
            const size_t out_bytes = (size_t) T * kHeads * kDim * sizeof(float);
            kernels::sparse_attn_fp8_batch(q_d, scratch_old, kRowStride, ident_d, 300, T, kHeads, kScale, out_ref,
                                           nullptr);
            kernels::sparse_attn_fp8_batch(q_d, scratch_new, 0, remap_d, 300, T, kHeads, kScale, out_new, nullptr);
            ok = ok && same_device_bytes(out_ref, out_new, out_bytes);
        }
        check(ok, "union FP8 ring_cells=0 host fallback parity");
    }

    // Edge cases: maximum duplicates (every selection is one cell), all-distinct selections,
    // and null ids (contiguous selection).
    {
        bool ok = true;
        std::vector<int32_t> edge_ids((size_t) kMaxRows * kStride, 300);
        ok = ok && cudaMemcpy(ids_d, edge_ids.data(), edge_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) ==
                       cudaSuccess;
        ok = ok && kernels::gather_kv_rows_fp8_split_batch_ring_union(
                       dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, 2048, nullptr,
                       kMaxRows, scratch_new, remap_d, workspace_d, nullptr);
        kernels::gather_kv_rows_fp8_split_batch_ring(
            dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, 2048, kMaxRows, scratch_old,
            kRowStride, nullptr);
        ok = ok && download_remap(kMaxRows);
        for (size_t i = 0; i < (size_t) kMaxRows * kStride && ok; ++i)
            if (remap_h[i] != 0) ok = false;
        kernels::sparse_attn_fp8_batch(q_d, scratch_old, kRowStride, ident_d, 2048, kMaxRows, kHeads, kScale,
                                       out_ref, nullptr);
        kernels::sparse_attn_fp8_batch(q_d, scratch_new, 0, remap_d, 2048, kMaxRows, kHeads, kScale, out_new,
                                       nullptr);
        ok = ok && same_device_bytes(out_ref, out_new, (size_t) kMaxRows * kHeads * kDim * sizeof(float));
        check(ok, "union FP8 maximum-duplicate selections map to one union row");

        edge_ids.assign((size_t) kMaxRows * kStride, 0);
        std::vector<uint8_t> expected_seen(kCells, 0);
        int total = 0;
        for (int r = 0; r < kMaxRows; ++r) {
            const int width = std::min(kStride, 9 + r);
            for (int s = 0; s < width; ++s) {
                const int32_t cell = (total * 3) % kCells;
                edge_ids[(size_t) r * kStride + s] = cell;
                expected_seen[(size_t) cell] = 1;
                ++total;
            }
        }
        int expected_unique = 0;
        for (uint8_t v : expected_seen) expected_unique += v;
        ok = cudaMemcpy(ids_d, edge_ids.data(), edge_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) ==
             cudaSuccess;
        ok = ok && kernels::gather_kv_rows_fp8_split_batch_ring_union(
                       dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, 9, nullptr,
                       kMaxRows, scratch_new, remap_d, workspace_d, nullptr);
        kernels::gather_kv_rows_fp8_split_batch_ring(
            dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, 9, kMaxRows, scratch_old,
            kRowStride, nullptr);
        ok = ok && download_remap(kMaxRows);
        std::vector<int32_t> cell_u(kCells, -1), u_cell(total, -1);
        int max_u = -1;
        for (int r = 0; r < kMaxRows && ok; ++r) {
            const int width = std::min(kStride, 9 + r);
            for (int s = 0; s < width; ++s) {
                const int32_t cell = edge_ids[(size_t) r * kStride + s];
                const int32_t u = remap_h[(size_t) r * kStride + s];
                if (u < 0 || u >= total) {
                    ok = false;
                    break;
                }
                if (cell_u[cell] < 0)
                    cell_u[cell] = u;
                else if (cell_u[cell] != u)
                    ok = false;
                if (u_cell[u] < 0)
                    u_cell[u] = cell;
                else if (u_cell[u] != cell)
                    ok = false;
                max_u = std::max(max_u, (int) u);
            }
        }
        ok = ok && max_u + 1 == expected_unique;
        kernels::sparse_attn_fp8_batch(q_d, scratch_old, kRowStride, ident_d, 9, kMaxRows, kHeads, kScale, out_ref,
                                       nullptr);
        kernels::sparse_attn_fp8_batch(q_d, scratch_new, 0, remap_d, 9, kMaxRows, kHeads, kScale, out_new, nullptr);
        ok = ok && same_device_bytes(out_ref, out_new, (size_t) kMaxRows * kHeads * kDim * sizeof(float));
        check(ok, "union FP8 all-distinct selections keep one union row per cell");

        edge_ids.assign((size_t) kMaxRows * kStride, 0);
        for (int r = 0; r < 3; ++r)
            for (int s = 0; s < 300 + r; ++s) edge_ids[(size_t) r * kStride + s] = s;
        ok = kernels::gather_kv_rows_fp8_split_batch_ring_union(
            dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, nullptr, 300, nullptr, 3,
            scratch_new, remap_d, workspace_d, nullptr);
        ok = ok && cudaMemcpy(ids_d, edge_ids.data(), edge_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) ==
                       cudaSuccess;
        kernels::gather_kv_rows_fp8_split_batch_ring(
            dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, 300, 3, scratch_old,
            kRowStride, nullptr);
        kernels::sparse_attn_fp8_batch(q_d, scratch_old, kRowStride, ident_d, 300, 3, kHeads, kScale, out_ref,
                                       nullptr);
        kernels::sparse_attn_fp8_batch(q_d, scratch_new, 0, remap_d, 300, 3, kHeads, kScale, out_new, nullptr);
        ok = ok && same_device_bytes(out_ref, out_new, (size_t) 3 * kHeads * kDim * sizeof(float));
        check(ok, "union FP8 null ids selects the contiguous prefix");
        ok = cudaMemcpy(ids_d, ids_h.data(), ids_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess;
        if (!ok) check(false, "restore union FP8 ids after edge cases");
    }

    // Stream capture: the self-incrementing workspace epoch and the position word must replay
    // inside a captured graph without host synchronization.
    {
        cudaStream_t cs = nullptr;
        const bool cs_ok = cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) == cudaSuccess;
        check(cs_ok, "create union FP8 graph stream");
        if (cs_ok) {
            const int T = kMaxRows, splits = 2;
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            bool cap = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
            if (cap) {
                cap = kernels::gather_kv_rows_fp8_split_batch_ring_union(
                          dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, 0, pos_d, T,
                          scratch_new, remap_d, workspace_d, static_cast<void*>(cs)) &&
                      kernels::sparse_attn_fp8_dyn_k(q_d, scratch_new, 0, remap_d, pos_d, T, kHeads, kScale, out_new,
                                                     static_cast<void*>(cs), splits, po_new, pm_new, pl_new);
                if (cap)
                    cap = cudaStreamEndCapture(cs, &graph) == cudaSuccess && graph != nullptr;
                else
                    (void) cudaStreamEndCapture(cs, &graph);
            }
            const bool inst = cap && graph != nullptr &&
                              cudaGraphInstantiateWithFlags(&exec, graph, 0) == cudaSuccess && exec != nullptr;
            if (graph != nullptr) cudaGraphDestroy(graph);
            check(inst, "capture/instantiate union FP8 graph");
            if (inst) {
                bool ok = true;
                const int counts[] = {1, 17, 300, 511, 2048};
                for (int count : counts) {
                    const int32_t p = count - 1;
                    ok = ok && cudaMemcpy(pos_d, &p, sizeof(p), cudaMemcpyHostToDevice) == cudaSuccess &&
                         cudaGraphLaunch(exec, cs) == cudaSuccess && cudaStreamSynchronize(cs) == cudaSuccess;
                    kernels::gather_kv_rows_fp8_split_batch_ring_dyn(
                        dev_d, static_cast<const uint8_t*>(host_dev), kPrefix, kRing, tags_d, ids_d, pos_d, T,
                        scratch_old, kRowStride, nullptr);
                    kernels::sparse_attn_fp8_dyn_k(q_d, scratch_old, kRowStride, ident_d, pos_d, T, kHeads, kScale,
                                                   out_ref, nullptr, splits, po_ref, pm_ref, pl_ref);
                    ok = ok && same_device_bytes(out_new, out_ref, (size_t) T * kHeads * kDim * sizeof(float)) &&
                         same_device_bytes(po_new, po_ref, (size_t) T * kHeads * splits * kDim * sizeof(float)) &&
                         same_device_bytes(pm_new, pm_ref, (size_t) T * kHeads * splits * sizeof(float)) &&
                         same_device_bytes(pl_new, pl_ref, (size_t) T * kHeads * splits * sizeof(float));
                }
                check(ok, "captured union FP8 graph replays match dyn gather + attention");
                cudaGraphExecDestroy(exec);
            }
        }
        if (cs) cudaStreamDestroy(cs);
    }

    // Invalid geometry returns false without launching.
    {
        const int32_t zero = 0;
        check(cudaMemcpy(pos_d, &zero, sizeof(zero), cudaMemcpyHostToDevice) == cudaSuccess,
              "upload union FP8 refusal position");
        const uint8_t* hrows = static_cast<const uint8_t*>(host_dev);
        void* misaligned_ws = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(workspace_d) + 1);
        const bool refused =
            !kernels::gather_kv_rows_fp8_split_batch_ring_union(dev_d, hrows, kPrefix, kRing, tags_d, ids_d, 1,
                                                                nullptr, 0, scratch_new, remap_d, workspace_d,
                                                                nullptr) &&
            !kernels::gather_kv_rows_fp8_split_batch_ring_union(dev_d, hrows, kPrefix, kRing, tags_d, ids_d, 1,
                                                                nullptr, 9, scratch_new, remap_d, workspace_d,
                                                                nullptr) &&
            !kernels::gather_kv_rows_fp8_split_batch_ring_union(dev_d, hrows, kPrefix, kRing, tags_d, ids_d, 0,
                                                                nullptr, 1, scratch_new, remap_d, workspace_d,
                                                                nullptr) &&
            !kernels::gather_kv_rows_fp8_split_batch_ring_union(dev_d, hrows, kPrefix, kRing, tags_d, ids_d, 2049,
                                                                nullptr, 1, scratch_new, remap_d, workspace_d,
                                                                nullptr) &&
            !kernels::gather_kv_rows_fp8_split_batch_ring_union(dev_d, hrows, -1, kRing, tags_d, ids_d, 1, nullptr,
                                                                1, scratch_new, remap_d, workspace_d, nullptr) &&
            !kernels::gather_kv_rows_fp8_split_batch_ring_union(dev_d, hrows, kPrefix, 3, tags_d, ids_d, 1,
                                                                nullptr, 1, scratch_new, remap_d, workspace_d,
                                                                nullptr) &&
            !kernels::gather_kv_rows_fp8_split_batch_ring_union(dev_d, hrows, kPrefix, kRing, nullptr, ids_d, 1,
                                                                nullptr, 1, scratch_new, remap_d, workspace_d,
                                                                nullptr) &&
            !kernels::gather_kv_rows_fp8_split_batch_ring_union(nullptr, hrows, kPrefix, kRing, tags_d, ids_d, 1,
                                                                nullptr, 1, scratch_new, remap_d, workspace_d,
                                                                nullptr) &&
            !kernels::gather_kv_rows_fp8_split_batch_ring_union(dev_d, nullptr, kPrefix, kRing, tags_d, ids_d, 1,
                                                                nullptr, 1, scratch_new, remap_d, workspace_d,
                                                                nullptr) &&
            !kernels::gather_kv_rows_fp8_split_batch_ring_union(dev_d, hrows, kPrefix, kRing, tags_d, ids_d, 1,
                                                                nullptr, 1, nullptr, remap_d, workspace_d, nullptr) &&
            !kernels::gather_kv_rows_fp8_split_batch_ring_union(dev_d, hrows, kPrefix, kRing, tags_d, ids_d, 1,
                                                                nullptr, 1, scratch_new, nullptr, workspace_d,
                                                                nullptr) &&
            !kernels::gather_kv_rows_fp8_split_batch_ring_union(dev_d, hrows, kPrefix, kRing, tags_d, ids_d, 1,
                                                                nullptr, 1, scratch_new, remap_d, nullptr, nullptr) &&
            !kernels::gather_kv_rows_fp8_split_batch_ring_union(dev_d, hrows, kPrefix, kRing, tags_d, ids_d, 1,
                                                                nullptr, 1, scratch_new, remap_d, misaligned_ws,
                                                                nullptr);
        check(refused, "union FP8 refuses unsupported geometry");
        check(cuda_ok("union FP8 refusal checks"), "union FP8 refusal checks leave no device error");
    }

    // Duplicate-overlap microbenchmark against the per-row gather path on a larger mapped host tail.
    {
        constexpr int kBenchCells = 8192;
        void* bench_map = nullptr;
        void* bench_dev = nullptr;
        const size_t bench_bytes = (size_t) kBenchCells * kKvRowBytes;
        if (mapped_alloc(bench_bytes, &bench_map, &bench_dev)) {
            std::memset(bench_map, 0x3c, bench_bytes);
            std::vector<int32_t> bench_ids((size_t) kMaxRows * kStride);
            auto fill_case = [&](int mode) {
                for (int r = 0; r < kMaxRows; ++r) {
                    for (int j = 0; j < kStride; ++j) {
                        int32_t c;
                        if (mode == 0) {
                            c = j;
                        } else if (mode == 1) {
                            c = r == 0 ? j
                                       : (j < 1843 ? (j + r * 17) % 2048
                                                   : 2048 + (r - 1) * 205 + (j - 1843));
                        } else {
                            c = r == 0 ? j
                                       : (j < 1536 ? (j + r * 13) % 2048
                                                   : 2048 + (r - 1) * 512 + (j - 1536));
                        }
                        bench_ids[(size_t) r * kStride + j] = c;
                    }
                }
            };
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            const bool bench_ready = cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess;
            check(bench_ready, "create union FP8 bench events");
            if (bench_ready) {
                const int reps = 8;
                fill_case(0);
                check(cudaMemcpy(ids_d, bench_ids.data(), bench_ids.size() * sizeof(int32_t),
                                 cudaMemcpyHostToDevice) == cudaSuccess,
                      "upload union FP8 bench warmup ids");
                for (int i = 0; i < 20; ++i) {
                    kernels::gather_kv_rows_fp8_split_batch_ring(
                        dev_d, static_cast<const uint8_t*>(bench_dev), 0, 0, nullptr, ids_d, 2048, kMaxRows,
                        scratch_old, kRowStride, nullptr);
                    kernels::gather_kv_rows_fp8_split_batch_ring_union(
                        dev_d, static_cast<const uint8_t*>(bench_dev), 0, 0, nullptr, ids_d, 2048, nullptr,
                        kMaxRows, scratch_new, remap_d, workspace_d, nullptr);
                    kernels::sparse_attn_fp8_batch(q_d, scratch_old, kRowStride, ident_d, 2048, kMaxRows, kHeads,
                                                   kScale, out_ref, nullptr);
                    kernels::sparse_attn_fp8_batch(q_d, scratch_new, 0, remap_d, 2048, kMaxRows, kHeads, kScale,
                                                   out_new, nullptr);
                }
                cudaDeviceSynchronize();
                for (int mode = 0; mode < 3; ++mode) {
                    fill_case(mode);
                    std::vector<uint8_t> seen(kBenchCells, 0);
                    int unique_host = 0;
                    for (int r = 0; r < kMaxRows; ++r)
                        for (int j = 0; j < kStride; ++j) {
                            const int32_t c = bench_ids[(size_t) r * kStride + j];
                            if (!seen[c]) {
                                seen[c] = 1;
                                ++unique_host;
                            }
                        }
                    check(cudaMemcpy(ids_d, bench_ids.data(), bench_ids.size() * sizeof(int32_t),
                                     cudaMemcpyHostToDevice) == cudaSuccess,
                          "upload union FP8 bench ids");
                    bool ok = kernels::gather_kv_rows_fp8_split_batch_ring_union(
                        dev_d, static_cast<const uint8_t*>(bench_dev), 0, 0, nullptr, ids_d, 2048, nullptr,
                        kMaxRows, scratch_new, remap_d, workspace_d, nullptr);
                    std::vector<int32_t> bench_remap((size_t) kMaxRows * kStride);
                    ok = ok && cudaMemcpy(bench_remap.data(), remap_d, bench_remap.size() * sizeof(int32_t),
                                          cudaMemcpyDeviceToHost) == cudaSuccess;
                    std::vector<uint8_t> used(bench_remap.size(), 0);
                    int max_u = -1;
                    for (size_t i = 0; i < bench_remap.size(); ++i) {
                        const int32_t u = bench_remap[i];
                        if (u < 0 || u >= (int32_t) used.size()) {
                            ok = false;
                            break;
                        }
                        used[(size_t) u] = 1;
                        max_u = std::max(max_u, (int) u);
                    }
                    ok = ok && max_u + 1 == unique_host;
                    char bench_label[128];
                    std::snprintf(bench_label, sizeof(bench_label), "union FP8 bench remap mode=%d unique=%d", mode,
                                  unique_host);
                    check(ok, bench_label);

                    auto old_gather = [&]() {
                        kernels::gather_kv_rows_fp8_split_batch_ring(
                            dev_d, static_cast<const uint8_t*>(bench_dev), 0, 0, nullptr, ids_d, 2048, kMaxRows,
                            scratch_old, kRowStride, nullptr);
                    };
                    auto new_gather = [&]() {
                        kernels::gather_kv_rows_fp8_split_batch_ring_union(
                            dev_d, static_cast<const uint8_t*>(bench_dev), 0, 0, nullptr, ids_d, 2048, nullptr,
                            kMaxRows, scratch_new, remap_d, workspace_d, nullptr);
                    };
                    auto old_total = [&]() {
                        old_gather();
                        kernels::sparse_attn_fp8_batch(q_d, scratch_old, kRowStride, ident_d, 2048, kMaxRows, kHeads,
                                                       kScale, out_ref, nullptr);
                    };
                    auto new_total = [&]() {
                        new_gather();
                        kernels::sparse_attn_fp8_batch(q_d, scratch_new, 0, remap_d, 2048, kMaxRows, kHeads, kScale,
                                                       out_new, nullptr);
                    };
                    auto measure = [&](auto&& fn) {
                        for (int i = 0; i < 3; ++i) fn();
                        cudaDeviceSynchronize();
                        float best = 1e9f;
                        for (int trial = 0; trial < 5; ++trial) {
                            cudaEventRecord(ev0);
                            for (int i = 0; i < reps; ++i) fn();
                            cudaEventRecord(ev1);
                            cudaEventSynchronize(ev1);
                            float ms = 0.0f;
                            cudaEventElapsedTime(&ms, ev0, ev1);
                            best = std::min(best, ms / (float) reps);
                        }
                        return best;
                    };
                    const float old_gather_ms = measure(old_gather);
                    const float new_gather_ms = measure(new_gather);
                    const float old_total_ms = measure(old_total);
                    const float new_total_ms = measure(new_total);
                    const char* names[3] = {"identical", "90% overlap", "75% overlap"};
                    std::printf("FP8 union bench %-11s U=%4d gather old=%7.3f ms union=%7.3f ms | "
                                "gather+attn old=%7.3f ms union=%7.3f ms\n",
                                names[mode], unique_host, old_gather_ms, new_gather_ms, old_total_ms,
                                new_total_ms);
                }
            }
            if (ev0) cudaEventDestroy(ev0);
            if (ev1) cudaEventDestroy(ev1);
            cudaFreeHost(bench_map);
        } else {
            check(false, "allocate union FP8 bench mapped host tail");
        }
    }

    cudaFree(dev_d); cudaFree(tags_d); cudaFree(ids_d); cudaFree(ident_d); cudaFree(remap_d);
    cudaFree(pos_d); cudaFree(workspace_d); cudaFree(scratch_old); cudaFree(scratch_new);
    cudaFree(q_d); cudaFree(out_ref); cudaFree(out_new);
    cudaFree(po_ref); cudaFree(po_new); cudaFree(pm_ref); cudaFree(pm_new);
    cudaFree(pl_ref); cudaFree(pl_new);
    cudaFreeHost(host_map);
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
            int* pos = nullptr;
            check(cudaMalloc(&pos, sizeof(int)) == cudaSuccess && cudaMemset(pos, 0, sizeof(int)) == cudaSuccess,
                  "allocate FP8 reference position");
            kernels::indexer_scores_fp8_rows_dyn(qc_d, wo_d, 512, 4, cache_d, pos, n, 1, n, heads, 128,
                                                 scores_d, nullptr);
            std::vector<float> reference(n);
            check(cudaMemcpy(reference.data(), scores_d, n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      !std::memcmp(got.data(), reference.data(), n * sizeof(float)),
                  "FP8 subgroup matches the full warp reduction bitwise");
            cudaFree(pos);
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
    // 9. Batched graph-safe FP8 stores match the staged per-row dyn sequences for T=1..8,
    //    across resident, ring and host-tail boundaries and multiple sparse layers.
    {
        constexpr int kLayers = 8, kMaxT = 8, kHeads = 4;
        int32_t* pos_dev = nullptr;
        check(cudaMalloc(&pos_dev, sizeof(int32_t)) == cudaSuccess, "allocate FP8 dyn position word");
        if (pos_dev != nullptr) {
            // 9a. FP8 KV rows with ring tags.
            {
                float *k_dev = nullptr, *v_dev = nullptr;
                bool src_ok = cudaMalloc(&k_dev, (size_t) kLayers * kMaxT * 256 * sizeof(float)) == cudaSuccess &&
                              cudaMalloc(&v_dev, (size_t) kLayers * kMaxT * 256 * sizeof(float)) == cudaSuccess;
                check(src_ok, "allocate batched FP8 KV sources");
                if (src_ok) {
                    std::vector<float> kh((size_t) kLayers * kMaxT * 256), vh(kh.size());
                    for (int l = 0; l < kLayers; ++l)
                        for (int r = 0; r < kMaxT; ++r)
                            for (int d = 0; d < 256; ++d) {
                                const size_t at = ((size_t) l * kMaxT + (size_t) r) * 256 + (size_t) d;
                                kh[at] = std::sin((float) (l * 131 + r * 17 + d) * 0.031f) *
                                         (0.02f + 0.003f * (float) (r % 5));
                                vh[at] = std::cos((float) (l * 97 + r * 13 + d) * 0.027f) *
                                         (0.2f + 0.01f * (float) (l % 7));
                            }
                    check(cudaMemcpy(k_dev, kh.data(), kh.size() * sizeof(float), cudaMemcpyHostToDevice) ==
                              cudaSuccess &&
                              cudaMemcpy(v_dev, vh.data(), vh.size() * sizeof(float), cudaMemcpyHostToDevice) ==
                                  cudaSuccess,
                          "upload batched FP8 KV sources");
                    auto run_kv = [&](int res, int ring, int total, const std::vector<int>& positions) {
                        const int tail = total - res;
                        const int dev_cells = res + ring;
                        std::vector<uint8_t*> dn(kLayers, nullptr), dr(kLayers, nullptr);
                        std::vector<void*> hn_h(kLayers, nullptr), hn_d(kLayers, nullptr);
                        std::vector<void*> hr_h(kLayers, nullptr), hr_d(kLayers, nullptr);
                        std::vector<int32_t*> tn(kLayers, nullptr), tr(kLayers, nullptr);
                        bool alloc_ok = true;
                        for (int l = 0; l < kLayers; ++l) {
                            alloc_ok = alloc_ok &&
                                       cudaMalloc(&dn[l], (size_t) dev_cells * kKvRowBytes) == cudaSuccess &&
                                       cudaMalloc(&dr[l], (size_t) dev_cells * kKvRowBytes) == cudaSuccess &&
                                       cudaMalloc(&tn[l], (size_t) std::max(ring, 1) * sizeof(int32_t)) == cudaSuccess &&
                                       cudaMalloc(&tr[l], (size_t) std::max(ring, 1) * sizeof(int32_t)) == cudaSuccess;
                            if (tail > 0)
                                alloc_ok = alloc_ok &&
                                           mapped_alloc((size_t) tail * kKvRowBytes, &hn_h[l], &hn_d[l]) &&
                                           mapped_alloc((size_t) tail * kKvRowBytes, &hr_h[l], &hr_d[l]);
                        }
                        check(alloc_ok, "allocate batched FP8 dyn ring parity buffers");
                        bool ok = alloc_ok;
                        if (alloc_ok) {
                            auto compare_case = [&](int l, int pos, int base_off, int n) -> bool {
                                int32_t p = pos;
                                if (cudaMemcpy(pos_dev, &p, sizeof(p), cudaMemcpyHostToDevice) != cudaSuccess)
                                    return false;
                                if (cudaMemset(dn[l], 0, (size_t) dev_cells * kKvRowBytes) != cudaSuccess ||
                                    cudaMemset(dr[l], 0, (size_t) dev_cells * kKvRowBytes) != cudaSuccess)
                                    return false;
                                if (ring > 0 && (cudaMemset(tn[l], 0xFF, (size_t) ring * 4) != cudaSuccess ||
                                                 cudaMemset(tr[l], 0xFF, (size_t) ring * 4) != cudaSuccess))
                                    return false;
                                if (tail > 0) {
                                    std::memset(hn_h[l], 0, (size_t) tail * kKvRowBytes);
                                    std::memset(hr_h[l], 0, (size_t) tail * kKvRowBytes);
                                }
                                const float* kl = k_dev + (size_t) l * kMaxT * 256;
                                const float* vl = v_dev + (size_t) l * kMaxT * 256;
                                for (int t = 0; t < n; ++t)
                                    kernels::store_sparse_kv_fp8_dyn_ring(
                                        dr[l], static_cast<const uint8_t*>(hr_d[l]), res, ring,
                                        ring > 0 ? tr[l] : nullptr, pos_dev, base_off + t,
                                        kl + (size_t) (base_off + t) * 256, vl + (size_t) (base_off + t) * 256,
                                        nullptr);
                                if (!kernels::store_sparse_kv_fp8_rows_dyn_ring(
                                        dn[l], static_cast<const uint8_t*>(hn_d[l]), res, ring,
                                        ring > 0 ? tn[l] : nullptr, pos_dev, base_off, n,
                                        kl + (size_t) base_off * 256, vl + (size_t) base_off * 256, nullptr))
                                    return false;
                                if (cudaDeviceSynchronize() != cudaSuccess) return false;
                                std::vector<uint8_t> a((size_t) dev_cells * kKvRowBytes), b(a.size());
                                if (cudaMemcpy(a.data(), dr[l], a.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
                                    cudaMemcpy(b.data(), dn[l], b.size(), cudaMemcpyDeviceToHost) != cudaSuccess)
                                    return false;
                                if (std::memcmp(a.data(), b.data(), a.size()) != 0) return false;
                                if (tail > 0 &&
                                    std::memcmp(hr_h[l], hn_h[l], (size_t) tail * kKvRowBytes) != 0)
                                    return false;
                                if (ring > 0) {
                                    std::vector<int32_t> ta(ring), tb(ring);
                                    if (cudaMemcpy(ta.data(), tr[l], (size_t) ring * 4,
                                                   cudaMemcpyDeviceToHost) != cudaSuccess ||
                                        cudaMemcpy(tb.data(), tn[l], (size_t) ring * 4,
                                                   cudaMemcpyDeviceToHost) != cudaSuccess)
                                        return false;
                                    if (std::memcmp(ta.data(), tb.data(), (size_t) ring * 4) != 0) return false;
                                }
                                return true;
                            };
                            for (int pos : positions)
                                for (int T = 1; T <= kMaxT; ++T) {
                                    if (pos + T > total) continue;
                                    for (int l = 0; l < kLayers; ++l)
                                        ok = ok && compare_case(l, pos, 0, T);
                                }
                            if (res == 16 && ring == 8 && total == 128)
                                for (int l = 0; l < kLayers; ++l) ok = ok && compare_case(l, 20, 2, 6);
                            char label[160];
                            std::snprintf(label, sizeof(label),
                                          "batched FP8 dyn ring matches staged rows (res=%d ring=%d total=%d)", res,
                                          ring, total);
                            check(ok, label);
                        }
                        for (int l = 0; l < kLayers; ++l) {
                            cudaFree(dn[l]); cudaFree(dr[l]); cudaFree(tn[l]); cudaFree(tr[l]);
                            if (hn_h[l]) cudaFreeHost(hn_h[l]);
                            if (hr_h[l]) cudaFreeHost(hr_h[l]);
                        }
                    };
                    run_kv(16, 8, 128, {0, 5, 12, 15, 16, 17, 20, 23, 24, 25, 30, 31, 32, 47, 48, 56, 60, 100, 118});
                    run_kv(16, 4, 64, {13, 16, 17, 20, 30, 48, 56});
                    run_kv(16, 0, 64, {0, 12, 15, 16, 17, 30, 56});
                    run_kv(64, 0, 64, {0, 15, 16, 30, 48, 56});
                    run_kv(0, 8, 64, {0, 3, 7, 8, 9, 20, 55});
                }
                cudaFree(k_dev); cudaFree(v_dev);
            }
            // 9b. Indexer K rows.
            {
                constexpr int kCells = 128;
                float* raw_dev = nullptr;
                uint16_t *nw_dev = nullptr, *nb_dev = nullptr;
                std::vector<uint8_t*> ik_n(kLayers, nullptr), ik_r(kLayers, nullptr);
                bool alloc_ok =
                    cudaMalloc(&raw_dev, (size_t) kLayers * kMaxT * 128 * sizeof(float)) == cudaSuccess &&
                    cudaMalloc(&nw_dev, 128 * sizeof(uint16_t)) == cudaSuccess &&
                    cudaMalloc(&nb_dev, 128 * sizeof(uint16_t)) == cudaSuccess;
                for (int l = 0; l < kLayers; ++l)
                    alloc_ok = alloc_ok &&
                               cudaMalloc(&ik_n[l], (size_t) kCells * kIndexerRowBytes) == cudaSuccess &&
                               cudaMalloc(&ik_r[l], (size_t) kCells * kIndexerRowBytes) == cudaSuccess;
                check(alloc_ok, "allocate batched FP8 indexer store parity buffers");
                if (alloc_ok) {
                    std::vector<float> rawh((size_t) kLayers * kMaxT * 128);
                    for (int l = 0; l < kLayers; ++l)
                        for (int r = 0; r < kMaxT; ++r)
                            for (int d = 0; d < 128; ++d)
                                rawh[((size_t) l * kMaxT + (size_t) r) * 128 + (size_t) d] =
                                    std::sin((float) (l * 71 + r * 29 + d) * 0.041f) *
                                    (0.5f + 0.1f * (float) (r % 3));
                    std::vector<uint16_t> nw(128), nb(128);
                    for (int i = 0; i < 128; ++i) {
                        nw[i] = (uint16_t) (0x3f00 | ((i * 7 + 3) & 0x7f));
                        nb[i] = (uint16_t) ((i * 5) & 0x3f);
                    }
                    check(cudaMemcpy(raw_dev, rawh.data(), rawh.size() * sizeof(float), cudaMemcpyHostToDevice) ==
                              cudaSuccess &&
                              cudaMemcpy(nw_dev, nw.data(), nw.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
                                  cudaSuccess &&
                              cudaMemcpy(nb_dev, nb.data(), nb.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
                                  cudaSuccess,
                          "upload batched FP8 indexer store inputs");
                    bool ok = true;
                    for (int pos : {0, 5, 16, 17, 63, 100, 120})
                        for (int T = 1; T <= kMaxT; ++T) {
                            if (pos + T > kCells) continue;
                            int32_t p = pos;
                            ok = ok && cudaMemcpy(pos_dev, &p, sizeof(p), cudaMemcpyHostToDevice) == cudaSuccess;
                            for (int l = 0; l < kLayers; ++l) {
                                ok = ok &&
                                     cudaMemset(ik_n[l], 0, (size_t) kCells * kIndexerRowBytes) == cudaSuccess &&
                                     cudaMemset(ik_r[l], 0, (size_t) kCells * kIndexerRowBytes) == cudaSuccess;
                                const float* rl = raw_dev + (size_t) l * kMaxT * 128;
                                for (int t = 0; t < T; ++t)
                                    kernels::store_indexer_k_norm_fp8_dyn(ik_r[l], pos_dev, t, rl + (size_t) t * 128,
                                                                           nw_dev, nb_dev, 1e-6f, 0.0f, nullptr);
                                ok = ok && kernels::store_indexer_k_norm_fp8_rows_dyn(
                                               ik_n[l], pos_dev, T, rl, nw_dev, nb_dev, 1e-6f, 0.0f, nullptr);
                            }
                            ok = ok && cudaDeviceSynchronize() == cudaSuccess;
                            for (int l = 0; l < kLayers && ok; ++l) {
                                std::vector<uint8_t> a((size_t) kCells * kIndexerRowBytes), b(a.size());
                                ok = cudaMemcpy(a.data(), ik_r[l], a.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                                     cudaMemcpy(b.data(), ik_n[l], b.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                                     std::memcmp(a.data(), b.data(), a.size()) == 0;
                            }
                        }
                    {
                        int32_t p = 17;
                        ok = ok && cudaMemcpy(pos_dev, &p, sizeof(p), cudaMemcpyHostToDevice) == cudaSuccess;
                        for (int l = 0; l < kLayers && ok; ++l) {
                            ok = ok &&
                                 cudaMemset(ik_n[l], 0, (size_t) kCells * kIndexerRowBytes) == cudaSuccess &&
                                 cudaMemset(ik_r[l], 0, (size_t) kCells * kIndexerRowBytes) == cudaSuccess;
                            const float* rl = raw_dev + (size_t) l * kMaxT * 128;
                            for (int t = 0; t < kMaxT; ++t)
                                kernels::store_indexer_k_norm_fp8_dyn(ik_r[l], pos_dev, t, rl + (size_t) t * 128,
                                                                       nw_dev, nb_dev, 1e-6f, 0.01f, nullptr);
                            ok = ok && kernels::store_indexer_k_norm_fp8_rows_dyn(ik_n[l], pos_dev, kMaxT, rl, nw_dev,
                                                                                  nb_dev, 1e-6f, 0.01f, nullptr);
                        }
                        ok = ok && cudaDeviceSynchronize() == cudaSuccess;
                        for (int l = 0; l < kLayers && ok; ++l) {
                            std::vector<uint8_t> a((size_t) kCells * kIndexerRowBytes), b(a.size());
                            ok = cudaMemcpy(a.data(), ik_r[l], a.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                                 cudaMemcpy(b.data(), ik_n[l], b.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                                 std::memcmp(a.data(), b.data(), a.size()) == 0;
                        }
                    }
                    check(ok, "batched FP8 indexer K rows match staged dyn rows across layers");
                }
                for (int l = 0; l < kLayers; ++l) {
                    cudaFree(ik_n[l]);
                    cudaFree(ik_r[l]);
                }
                cudaFree(raw_dev);
                cudaFree(nw_dev);
                cudaFree(nb_dev);
            }
            // 9c. Query quantization.
            {
                constexpr float scale = 0.044194173824159216f;
                std::vector<float*> q_d(kLayers, nullptr), w_d(kLayers, nullptr), w8_n(kLayers, nullptr),
                    w8_r(kLayers, nullptr);
                std::vector<uint8_t*> q8_n(kLayers, nullptr), q8_r(kLayers, nullptr);
                bool alloc_ok = true;
                for (int l = 0; l < kLayers; ++l)
                    alloc_ok = alloc_ok &&
                               cudaMalloc(&q_d[l], (size_t) kMaxT * kHeads * 128 * sizeof(float)) == cudaSuccess &&
                               cudaMalloc(&w_d[l], (size_t) kMaxT * kHeads * sizeof(float)) == cudaSuccess &&
                               cudaMalloc(&w8_n[l], (size_t) kMaxT * kHeads * sizeof(float)) == cudaSuccess &&
                               cudaMalloc(&w8_r[l], (size_t) kMaxT * kHeads * sizeof(float)) == cudaSuccess &&
                               cudaMalloc(&q8_n[l], (size_t) kMaxT * kHeads * 128) == cudaSuccess &&
                               cudaMalloc(&q8_r[l], (size_t) kMaxT * kHeads * 128) == cudaSuccess;
                check(alloc_ok, "allocate batched FP8 query quantization parity buffers");
                if (alloc_ok) {
                    std::vector<float> qh((size_t) kLayers * kMaxT * kHeads * 128),
                        wh((size_t) kLayers * kMaxT * kHeads);
                    for (int l = 0; l < kLayers; ++l) {
                        for (int r = 0; r < kMaxT; ++r)
                            for (int h = 0; h < kHeads; ++h) {
                                const size_t wi = ((size_t) l * kMaxT + (size_t) r) * kHeads + (size_t) h;
                                wh[wi] = std::sin((float) (l * 13 + r * 7 + h) * 0.37f) *
                                         (0.2f + 0.1f * (float) h);
                                for (int d = 0; d < 128; ++d) {
                                    const size_t qi = ((((size_t) l * kMaxT + (size_t) r) * kHeads +
                                                        (size_t) h) *
                                                       128) +
                                                      (size_t) d;
                                    qh[qi] = std::sin((float) (l * 53 + r * 19 + h * 11 + d) * 0.017f) *
                                             (0.5f + 0.25f * (float) ((r + h) % 3));
                                }
                            }
                        check(cudaMemcpy(q_d[l], qh.data() + (size_t) l * kMaxT * kHeads * 128,
                                         (size_t) kMaxT * kHeads * 128 * sizeof(float), cudaMemcpyHostToDevice) ==
                                  cudaSuccess &&
                                  cudaMemcpy(w_d[l], wh.data() + (size_t) l * kMaxT * kHeads,
                                             (size_t) kMaxT * kHeads * sizeof(float), cudaMemcpyHostToDevice) ==
                                      cudaSuccess,
                              "upload batched FP8 query inputs");
                    }
                    bool ok = true;
                    for (int pos : {0, 17, 100000})
                        for (int T = 1; T <= kMaxT; ++T) {
                            int32_t p = pos;
                            ok = ok && cudaMemcpy(pos_dev, &p, sizeof(p), cudaMemcpyHostToDevice) == cudaSuccess;
                            const float floor = (T & 1) ? 0.01f : 0.0f;
                            for (int l = 0; l < kLayers; ++l) {
                                ok = ok &&
                                     cudaMemset(q8_n[l], 0, (size_t) kMaxT * kHeads * 128) == cudaSuccess &&
                                     cudaMemset(q8_r[l], 0, (size_t) kMaxT * kHeads * 128) == cudaSuccess &&
                                     cudaMemset(w8_n[l], 0, (size_t) kMaxT * kHeads * sizeof(float)) == cudaSuccess &&
                                     cudaMemset(w8_r[l], 0, (size_t) kMaxT * kHeads * sizeof(float)) == cudaSuccess;
                                for (int t = 0; t < T; ++t)
                                    kernels::quantize_indexer_q_fp8(
                                        q_d[l] + (size_t) t * kHeads * 128,
                                        w_d[l] + (size_t) t * kHeads, 1, kHeads, scale, floor,
                                        q8_r[l] + (size_t) t * kHeads * 128,
                                        w8_r[l] + (size_t) t * kHeads, nullptr);
                                ok = ok && kernels::quantize_indexer_q_fp8_dyn(
                                               q_d[l], w_d[l], pos_dev, T, kHeads, scale, floor, q8_n[l],
                                               w8_n[l], nullptr);
                            }
                            ok = ok && cudaDeviceSynchronize() == cudaSuccess;
                            for (int l = 0; l < kLayers && ok; ++l) {
                                std::vector<uint8_t> a((size_t) kMaxT * kHeads * 128), b(a.size());
                                std::vector<float> fa((size_t) kMaxT * kHeads), fb(fa.size());
                                ok = cudaMemcpy(a.data(), q8_r[l], a.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                                     cudaMemcpy(b.data(), q8_n[l], b.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                                     std::memcmp(a.data(), b.data(), a.size()) == 0 &&
                                     cudaMemcpy(fa.data(), w8_r[l], fa.size() * sizeof(float),
                                                cudaMemcpyDeviceToHost) == cudaSuccess &&
                                     cudaMemcpy(fb.data(), w8_n[l], fb.size() * sizeof(float),
                                                cudaMemcpyDeviceToHost) == cudaSuccess &&
                                     std::memcmp(fa.data(), fb.data(), fa.size() * sizeof(float)) == 0;
                            }
                        }
                    check(ok, "batched FP8 query quantization matches staged rows across layers");
                }
                for (int l = 0; l < kLayers; ++l) {
                    cudaFree(q_d[l]); cudaFree(w_d[l]); cudaFree(w8_n[l]); cudaFree(w8_r[l]);
                    cudaFree(q8_n[l]); cudaFree(q8_r[l]);
                }
            }
            // 9d. Geometry refusals return false without launching.
            {
                uint8_t *dev = nullptr, *host_h = nullptr, *host_d = nullptr, *ik = nullptr;
                int32_t* tags = nullptr;
                float *k = nullptr, *v = nullptr, *raw = nullptr, *q = nullptr, *qw = nullptr, *w8 = nullptr;
                uint16_t *nw = nullptr, *nb = nullptr;
                uint8_t* q8 = nullptr;
                bool alloc_ok = cudaMalloc(&dev, 4 * kKvRowBytes) == cudaSuccess &&
                                mapped_alloc(4 * kKvRowBytes, (void**) &host_h, (void**) &host_d) &&
                                cudaMalloc(&tags, 4 * sizeof(int32_t)) == cudaSuccess &&
                                cudaMalloc(&ik, 4 * kIndexerRowBytes) == cudaSuccess &&
                                cudaMalloc(&k, 256 * sizeof(float)) == cudaSuccess &&
                                cudaMalloc(&v, 256 * sizeof(float)) == cudaSuccess &&
                                cudaMalloc(&raw, 128 * sizeof(float)) == cudaSuccess &&
                                cudaMalloc(&nw, 128 * sizeof(uint16_t)) == cudaSuccess &&
                                cudaMalloc(&nb, 128 * sizeof(uint16_t)) == cudaSuccess &&
                                cudaMalloc(&q, 128 * sizeof(float)) == cudaSuccess &&
                                cudaMalloc(&qw, 4 * sizeof(float)) == cudaSuccess &&
                                cudaMalloc(&q8, 128) == cudaSuccess &&
                                cudaMalloc(&w8, 4 * sizeof(float)) == cudaSuccess;
                check(alloc_ok, "allocate FP8 dyn refusal buffers");
                if (alloc_ok) {
                    int32_t p = 1;
                    check(cudaMemcpy(pos_dev, &p, sizeof(p), cudaMemcpyHostToDevice) == cudaSuccess,
                          "upload FP8 dyn refusal position");
                    check(!kernels::store_sparse_kv_fp8_rows_dyn_ring(dev, host_d, 4, 3, tags, pos_dev, 0, 1, k, v,
                                                                      nullptr) &&
                              !kernels::store_sparse_kv_fp8_rows_dyn_ring(dev, host_d, 4, 4, nullptr, pos_dev, 0, 1,
                                                                          k, v, nullptr) &&
                              !kernels::store_sparse_kv_fp8_rows_dyn_ring(dev, host_d, 4, 4, tags, pos_dev, 0, 0,
                                                                          k, v, nullptr) &&
                              !kernels::store_sparse_kv_fp8_rows_dyn_ring(dev, host_d, 4, 4, tags, pos_dev, -1, 1,
                                                                          k, v, nullptr) &&
                              !kernels::store_sparse_kv_fp8_rows_dyn_ring(dev, host_d, 4, 4, tags, nullptr, 0, 1,
                                                                          k, v, nullptr) &&
                              !kernels::store_sparse_kv_fp8_rows_dyn_ring(dev, host_d, 4, 4, tags, pos_dev, 0,
                                                                          70000, k, v, nullptr),
                          "batched FP8 dyn ring refuses unsupported geometry");
                    check(!kernels::store_indexer_k_norm_fp8_rows_dyn(ik, pos_dev, 0, raw, nw, nb, 1e-6f, 0.0f,
                                                                      nullptr) &&
                              !kernels::store_indexer_k_norm_fp8_rows_dyn(nullptr, pos_dev, 1, raw, nw, nb, 1e-6f,
                                                                          0.0f, nullptr) &&
                              !kernels::store_indexer_k_norm_fp8_rows_dyn(ik, nullptr, 1, raw, nw, nb, 1e-6f, 0.0f,
                                                                          nullptr) &&
                              !kernels::store_indexer_k_norm_fp8_rows_dyn(ik, pos_dev, 70000, raw, nw, nb, 1e-6f,
                                                                          0.0f, nullptr),
                          "batched FP8 dyn indexer store refuses unsupported geometry");
                    check(!kernels::quantize_indexer_q_fp8_dyn(q, qw, pos_dev, 0, 4, 0.044f, 0.0f, q8, w8, nullptr) &&
                              !kernels::quantize_indexer_q_fp8_dyn(q, qw, pos_dev, 1, 0, 0.044f, 0.0f, q8, w8, nullptr) &&
                              !kernels::quantize_indexer_q_fp8_dyn(q, qw, pos_dev, 1, 4, 0.044f, 0.0f, nullptr, w8,
                                                                   nullptr) &&
                              !kernels::quantize_indexer_q_fp8_dyn(q, qw, nullptr, 1, 4, 0.044f, 0.0f, q8, w8,
                                                                   nullptr) &&
                              !kernels::quantize_indexer_q_fp8_dyn(q, qw, pos_dev, 65535, 65535, 0.044f, 0.0f, q8,
                                                                   w8, nullptr),
                          "batched FP8 dyn query quantization refuses unsupported geometry");
                }
                cudaFree(dev); cudaFree(tags); cudaFree(ik); cudaFree(k); cudaFree(v); cudaFree(raw);
                cudaFree(nw); cudaFree(nb); cudaFree(q); cudaFree(qw); cudaFree(q8); cudaFree(w8);
                if (host_h) cudaFreeHost(host_h);
            }
            // 9e. CUDA graph capture and replay read the position word at launch time.
            {
                constexpr int kRes = 16, kRing = 8, kCells = 64, kTail = kCells - kRes;
                constexpr float scale = 0.044194173824159216f;
                uint8_t *dev = nullptr, *host_h = nullptr, *host_d = nullptr, *ik = nullptr;
                int32_t* tags = nullptr;
                int32_t* pos_pin = nullptr;
                float *k = nullptr, *v = nullptr, *raw = nullptr, *q = nullptr, *qw = nullptr, *w8 = nullptr;
                uint16_t *nw = nullptr, *nb = nullptr;
                uint8_t* q8 = nullptr;
                cudaStream_t cs = nullptr;
                bool alloc_ok = cudaMalloc(&dev, (size_t) (kRes + kRing) * kKvRowBytes) == cudaSuccess &&
                                mapped_alloc((size_t) kTail * kKvRowBytes, (void**) &host_h, (void**) &host_d) &&
                                cudaMalloc(&tags, kRing * sizeof(int32_t)) == cudaSuccess &&
                                cudaMalloc(&ik, (size_t) kCells * kIndexerRowBytes) == cudaSuccess &&
                                cudaMalloc(&k, 8 * 256 * sizeof(float)) == cudaSuccess &&
                                cudaMalloc(&v, 8 * 256 * sizeof(float)) == cudaSuccess &&
                                cudaMalloc(&raw, 8 * 128 * sizeof(float)) == cudaSuccess &&
                                cudaMalloc(&nw, 128 * sizeof(uint16_t)) == cudaSuccess &&
                                cudaMalloc(&nb, 128 * sizeof(uint16_t)) == cudaSuccess &&
                                cudaMalloc(&q, 8 * kHeads * 128 * sizeof(float)) == cudaSuccess &&
                                cudaMalloc(&qw, 8 * kHeads * sizeof(float)) == cudaSuccess &&
                                cudaMalloc(&q8, 8 * kHeads * 128) == cudaSuccess &&
                                cudaMalloc(&w8, 8 * kHeads * sizeof(float)) == cudaSuccess &&
                                cudaHostAlloc(&pos_pin, sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess &&
                                cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) == cudaSuccess;
                check(alloc_ok, "allocate FP8 dyn graph capture buffers");
                if (alloc_ok) {
                    std::vector<float> kh(8 * 256), vh(8 * 256), rawh(8 * 128), qh(8 * kHeads * 128),
                        qwh(8 * kHeads);
                    std::vector<uint16_t> nwv(128), nbv(128);
                    for (size_t i = 0; i < kh.size(); ++i) {
                        kh[i] = std::sin((float) i * 0.031f) * 0.05f;
                        vh[i] = std::cos((float) i * 0.027f) * 0.2f;
                    }
                    for (size_t i = 0; i < rawh.size(); ++i) rawh[i] = std::sin((float) i * 0.041f);
                    for (size_t i = 0; i < qh.size(); ++i) qh[i] = std::sin((float) i * 0.017f);
                    for (size_t i = 0; i < qwh.size(); ++i) qwh[i] = std::sin((float) i * 0.37f);
                    for (int i = 0; i < 128; ++i) {
                        nwv[i] = (uint16_t) (0x3f00 | ((i * 7 + 3) & 0x7f));
                        nbv[i] = (uint16_t) ((i * 5) & 0x3f);
                    }
                    check(cudaMemcpy(k, kh.data(), kh.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                              cudaMemcpy(v, vh.data(), vh.size() * sizeof(float), cudaMemcpyHostToDevice) ==
                                  cudaSuccess &&
                              cudaMemcpy(raw, rawh.data(), rawh.size() * sizeof(float), cudaMemcpyHostToDevice) ==
                                  cudaSuccess &&
                              cudaMemcpy(nw, nwv.data(), nwv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
                                  cudaSuccess &&
                              cudaMemcpy(nb, nbv.data(), nbv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) ==
                                  cudaSuccess &&
                              cudaMemcpy(q, qh.data(), qh.size() * sizeof(float), cudaMemcpyHostToDevice) ==
                                  cudaSuccess &&
                              cudaMemcpy(qw, qwh.data(), qwh.size() * sizeof(float), cudaMemcpyHostToDevice) ==
                                  cudaSuccess,
                          "upload FP8 dyn graph inputs");
                    cudaGraph_t graph = nullptr;
                    cudaGraphExec_t exec = nullptr;
                    const bool cap_started =
                        cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
                    const bool cap_ok =
                        cap_started &&
                        kernels::store_sparse_kv_fp8_rows_dyn_ring(dev, host_d, kRes, kRing, tags, pos_dev, 0, 8,
                                                                   k, v, (void*) cs) &&
                        kernels::store_indexer_k_norm_fp8_rows_dyn(ik, pos_dev, 8, raw, nw, nb, 1e-6f, 0.0f,
                                                                   (void*) cs) &&
                        kernels::quantize_indexer_q_fp8_dyn(q, qw, pos_dev, 8, kHeads, scale, 0.0f, q8, w8,
                                                           (void*) cs) &&
                        cudaStreamEndCapture(cs, &graph) == cudaSuccess && graph != nullptr;
                    if (!cap_ok && graph != nullptr) cudaGraphDestroy(graph);
                    check(cap_ok, "capture FP8 dyn batch graph");
                    bool inst_ok = cap_ok && cudaGraphInstantiateWithFlags(&exec, graph, 0) == cudaSuccess &&
                                   exec != nullptr;
                    if (cap_ok) check(inst_ok, "instantiate FP8 dyn batch graph");
                    if (inst_ok) {
                        auto clear_buffers = [&]() {
                            return cudaMemsetAsync(dev, 0, (size_t) (kRes + kRing) * kKvRowBytes, cs) ==
                                       cudaSuccess &&
                                   cudaMemsetAsync(tags, 0xFF, kRing * sizeof(int32_t), cs) == cudaSuccess &&
                                   cudaMemsetAsync(ik, 0, (size_t) kCells * kIndexerRowBytes, cs) == cudaSuccess &&
                                   cudaMemsetAsync(q8, 0, 8 * kHeads * 128, cs) == cudaSuccess &&
                                   cudaMemsetAsync(w8, 0, 8 * kHeads * sizeof(float), cs) == cudaSuccess &&
                                   (std::memset(host_h, 0, (size_t) kTail * kKvRowBytes), true);
                        };
                        struct Snap {
                            std::vector<uint8_t> dev, host, ik, q8;
                            std::vector<int32_t> tags;
                            std::vector<float> w8;
                        };
                        auto snapshot = [&](Snap& s) {
                            s.dev.resize((size_t) (kRes + kRing) * kKvRowBytes);
                            s.host.resize((size_t) kTail * kKvRowBytes);
                            s.tags.resize(kRing);
                            s.ik.resize((size_t) kCells * kIndexerRowBytes);
                            s.q8.resize((size_t) 8 * kHeads * 128);
                            s.w8.resize((size_t) 8 * kHeads);
                            std::memcpy(s.host.data(), host_h, s.host.size());
                            return cudaMemcpy(s.dev.data(), dev, s.dev.size(), cudaMemcpyDeviceToHost) ==
                                       cudaSuccess &&
                                   cudaMemcpy(s.tags.data(), tags, s.tags.size() * sizeof(int32_t),
                                              cudaMemcpyDeviceToHost) == cudaSuccess &&
                                   cudaMemcpy(s.ik.data(), ik, s.ik.size(), cudaMemcpyDeviceToHost) ==
                                       cudaSuccess &&
                                   cudaMemcpy(s.q8.data(), q8, s.q8.size(), cudaMemcpyDeviceToHost) ==
                                       cudaSuccess &&
                                   cudaMemcpy(s.w8.data(), w8, s.w8.size() * sizeof(float),
                                              cudaMemcpyDeviceToHost) == cudaSuccess;
                        };
                        bool graph_ok = true;
                        for (int pos : {17, 20}) {
                            *pos_pin = pos;
                            graph_ok = graph_ok && clear_buffers() &&
                                       cudaMemcpyAsync(pos_dev, pos_pin, sizeof(int32_t), cudaMemcpyHostToDevice,
                                                       cs) == cudaSuccess &&
                                       cudaGraphLaunch(exec, cs) == cudaSuccess &&
                                       cudaStreamSynchronize(cs) == cudaSuccess;
                            Snap got, ref;
                            graph_ok = graph_ok && snapshot(got) && clear_buffers();
                            for (int t = 0; t < 8; ++t)
                                kernels::store_sparse_kv_fp8_dyn_ring(dev, host_d, kRes, kRing, tags, pos_dev, t,
                                                                       k + (size_t) t * 256,
                                                                       v + (size_t) t * 256, (void*) cs);
                            for (int t = 0; t < 8; ++t)
                                kernels::store_indexer_k_norm_fp8_dyn(ik, pos_dev, t, raw + (size_t) t * 128, nw,
                                                                       nb, 1e-6f, 0.0f, (void*) cs);
                            for (int t = 0; t < 8; ++t)
                                kernels::quantize_indexer_q_fp8(q + (size_t) t * kHeads * 128,
                                                                qw + (size_t) t * kHeads, 1, kHeads, scale,
                                                                0.0f, q8 + (size_t) t * kHeads * 128,
                                                                w8 + (size_t) t * kHeads, (void*) cs);
                            graph_ok = graph_ok && cudaStreamSynchronize(cs) == cudaSuccess && snapshot(ref);
                            graph_ok = graph_ok && got.dev == ref.dev && got.host == ref.host &&
                                       got.tags == ref.tags && got.ik == ref.ik && got.q8 == ref.q8 &&
                                       std::memcmp(got.w8.data(), ref.w8.data(), got.w8.size() * sizeof(float)) == 0;
                        }
                        check(graph_ok, "captured FP8 dyn graph replays staged parity at new positions");
                        cudaGraphExecDestroy(exec);
                    }
                    if (graph != nullptr) cudaGraphDestroy(graph);
                }
                if (cs) cudaStreamDestroy(cs);
                if (pos_pin) cudaFreeHost(pos_pin);
                cudaFree(dev); cudaFree(tags); cudaFree(ik); cudaFree(k); cudaFree(v); cudaFree(raw);
                cudaFree(nw); cudaFree(nb); cudaFree(q); cudaFree(qw); cudaFree(q8); cudaFree(w8);
                if (host_h) cudaFreeHost(host_h);
            }
        }
        cudaFree(pos_dev);
    }
    run_session_score_tests();
    run_session_kv_tests();
    run_dynamic_fp8_tests();
    run_split_cache_online_tests();
    run_union_fp8_tests();
    run_optimized_fp8_attention_tests();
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
    // 14. FP8 tile attention (n_rows >= 64) matches per-row attention.
    {
        constexpr int rows = 64, heads = 16, dim = 256, cells = 32, k_base = 300;
        constexpr float scale = 1.0f / 16.0f;
        std::vector<uint8_t> cache_h((size_t) cells * kKvRowBytes, 0);
        for (int s = 0; s < cells; ++s) {
            std::vector<float> kh(256), vh(256);
            for (int d = 0; d < 256; ++d) {
                kh[d] = std::sin((float) (s * 131 + d) * 0.035f) * 0.7f;
                vh[d] = std::cos((float) (s * 97 + d) * 0.021f) * 0.3f;
            }
            quantize_kv_row(kh.data(), vh.data(), cache_h.data() + (size_t) s * kKvRowBytes);
        }
        std::vector<float> q_h((size_t) rows * heads * dim);
        for (size_t i = 0; i < q_h.size(); ++i) q_h[i] = std::sin((float) i * 0.017f) * 0.5f;
        std::vector<int32_t> idx_h((size_t) rows * 2048, 0);
        for (int r = 0; r < rows; ++r)
            for (int j = 0; j < k_base + r; ++j) idx_h[(size_t) r * 2048 + j] = (r * 5 + j * 3) % cells;
        uint8_t* cache_d = nullptr;
        float *q_d = nullptr, *tile_d = nullptr, *ref_d = nullptr;
        int32_t* idx_d = nullptr;
        check(cudaMalloc(&cache_d, cache_h.size()) == cudaSuccess &&
                  cudaMalloc(&q_d, q_h.size() * 4) == cudaSuccess &&
                  cudaMalloc(&idx_d, idx_h.size() * 4) == cudaSuccess &&
                  cudaMalloc(&tile_d, q_h.size() * 4) == cudaSuccess &&
                  cudaMalloc(&ref_d, q_h.size() * 4) == cudaSuccess,
              "allocate FP8 tile attention buffers");
        check(cudaMemcpy(cache_d, cache_h.data(), cache_h.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(q_d, q_h.data(), q_h.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(idx_d, idx_h.data(), idx_h.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess,
              "upload FP8 tile attention inputs");
        kernels::sparse_attn_fp8_batch(q_d, cache_d, 0, idx_d, k_base, rows, heads, scale, tile_d, nullptr);
        for (int r = 0; r < rows; ++r)
            kernels::sparse_attn_fp8_batch(q_d + (size_t) r * heads * dim, cache_d, 0,
                                           idx_d + (size_t) r * 2048, k_base + r, 1, heads, scale,
                                           ref_d + (size_t) r * heads * dim, nullptr);
        if (cuda_ok("sparse_attn_fp8 tile attention")) {
            std::vector<float> a(q_h.size()), b(q_h.size());
            check(cudaMemcpy(a.data(), tile_d, a.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(b.data(), ref_d, b.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
                  "download FP8 tile attention");
            float max_abs = 0.f, max_ref = 0.f;
            for (size_t i = 0; i < a.size(); ++i) {
                max_abs = std::fmax(max_abs, std::fabs(a[i] - b[i]));
                max_ref = std::fmax(max_ref, std::fabs(b[i]));
            }
            check(max_abs <= 2e-5f * (1.f + max_ref), "FP8 tile attention matches per-row attention");
        }
        cudaFree(cache_d); cudaFree(q_d); cudaFree(idx_d); cudaFree(tile_d); cudaFree(ref_d);
    }
    if (failures) {
        std::printf("%d FAILURE(S)\n", failures);
        return 1;
    }
    std::printf("all fp8 GPU cache checks passed\n");
    return 0;
}
