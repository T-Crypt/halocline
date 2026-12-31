// tests/models/mistral5/host_kv_gpu_test.cpp - GPU parity of the streamed KV row gather and scratch attention.
// Run on the card: mistral5_host_kv_gpu_test.
#include "halo/models/mistral5/fp8_cache.hpp"
#include "halo/models/mistral5/kernels.hpp"
#include "halo/models/mistral5/kv_union.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
using namespace halo::models::mistral5;
namespace f8 = halo::models::mistral5::fp8;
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
// Reference sequence matching store_target_kv_bf16_into in model.cpp.
void store_target_kv_bf16_ref(uint16_t* dk, uint16_t* dv, uint16_t* hk, uint16_t* hv, int kv_resident,
                              int ring_cells, int32_t* tags, int64_t pos, int T, const float* k, const float* v) {
    using namespace halo::models::mistral5::kernels;
    const int64_t end = pos + T;
    if (pos < kv_resident) {
        const int64_t n = std::min<int64_t>(end, kv_resident) - pos;
        store_sparse_kv_rows(dk, dv, (int) pos, k, v, 256, (int) n, nullptr);
    }
    if (end > kv_resident) {
        const int64_t p0 = std::max<int64_t>(pos, kv_resident);
        const int64_t t0 = p0 - pos;
        const int64_t n = end - p0;
        store_sparse_kv_rows(hk, hv, (int) (p0 - kv_resident), k + (size_t) t0 * 256,
                             v + (size_t) t0 * 256, 256, (int) n, nullptr);
        if (ring_cells > 0) {
            const int64_t ring_start = std::max<int64_t>(p0, end - ring_cells);
            uint16_t* rk = dk + (size_t) kv_resident * 256;
            uint16_t* rv = dv + (size_t) kv_resident * 256;
            int64_t off = ring_start;
            while (off < end) {
                const int64_t slot = off & (ring_cells - 1);
                const int64_t chunk = std::min<int64_t>(end - off, ring_cells - slot);
                store_sparse_kv_rows(rk, rv, (int) slot, k + (size_t) (off - pos) * 256,
                                     v + (size_t) (off - pos) * 256, 256, (int) chunk, nullptr);
                off += chunk;
            }
            kv_ring_tag_rows(tags, ring_cells - 1, ring_start, (int) (end - ring_start), nullptr);
        }
    }
}

bool same_device_bytes(const void* a, const void* b, size_t bytes) {
    std::vector<uint8_t> ha(bytes), hb(bytes);
    if (cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    return std::memcmp(ha.data(), hb.data(), bytes) == 0;
}

void run_union_bf16_tests() {
    using namespace halo::models::mistral5::kernels;
    constexpr int kPrefix = 8, kRing = 64, kTail = 320, kCells = kPrefix + kTail;
    constexpr int kRingStart = kCells - kRing;
    constexpr int kDim = 256, kHeads = 16, kMaxRows = 8, kStride = 2048;
    constexpr int64_t kRowStride = (int64_t) kStride * kDim;
    constexpr float kScale = 1.0f / 16.0f;
    const size_t workspace_bytes = kv_union_workspace_bytes();
    check(workspace_bytes > 0, "union BF16 workspace size");

    std::vector<uint16_t> k_rows((size_t) kCells * kDim), v_rows((size_t) kCells * kDim);
    for (int c = 0; c < kCells; ++c) {
        for (int d = 0; d < kDim; ++d) {
            k_rows[(size_t) c * kDim + d] = (uint16_t) (0x3c00 + ((c * 37 + d * 17) & 0x03ff));
            v_rows[(size_t) c * kDim + d] = (uint16_t) (0x3c00 + ((c * 19 + d * 29) & 0x03ff));
        }
    }
    void *hk_map = nullptr, *hk_dev = nullptr, *hv_map = nullptr, *hv_dev = nullptr;
    const bool mapped = mapped_alloc((size_t) kTail * kDim * sizeof(uint16_t), &hk_map, &hk_dev) &&
                        mapped_alloc((size_t) kTail * kDim * sizeof(uint16_t), &hv_map, &hv_dev);
    check(mapped, "allocate union BF16 mapped host tail");
    if (!mapped) return;
    uint16_t* hk_h = static_cast<uint16_t*>(hk_map);
    uint16_t* hv_h = static_cast<uint16_t*>(hv_map);
    std::vector<uint16_t> dev_k((size_t) (kPrefix + kRing) * kDim, 0);
    std::vector<uint16_t> dev_v((size_t) (kPrefix + kRing) * kDim, 0);
    std::vector<int32_t> tags_h(kRing, -1);
    for (int c = kPrefix; c < kCells; ++c) {
        std::memcpy(hk_h + (size_t) (c - kPrefix) * kDim, k_rows.data() + (size_t) c * kDim, kDim * sizeof(uint16_t));
        std::memcpy(hv_h + (size_t) (c - kPrefix) * kDim, v_rows.data() + (size_t) c * kDim, kDim * sizeof(uint16_t));
    }
    for (int c = 0; c < kPrefix; ++c) {
        std::memcpy(dev_k.data() + (size_t) c * kDim, k_rows.data() + (size_t) c * kDim, kDim * sizeof(uint16_t));
        std::memcpy(dev_v.data() + (size_t) c * kDim, v_rows.data() + (size_t) c * kDim, kDim * sizeof(uint16_t));
    }
    for (int c = kRingStart; c < kCells; ++c) {
        const int slot = c & (kRing - 1);
        std::memcpy(dev_k.data() + (size_t) (kPrefix + slot) * kDim, k_rows.data() + (size_t) c * kDim,
                    kDim * sizeof(uint16_t));
        std::memcpy(dev_v.data() + (size_t) (kPrefix + slot) * kDim, v_rows.data() + (size_t) c * kDim,
                    kDim * sizeof(uint16_t));
        tags_h[slot] = c;
        std::memcpy(hk_h + (size_t) (c - kPrefix) * kDim, k_rows.data() + (size_t) (c % kPrefix) * kDim,
                    kDim * sizeof(uint16_t));
        std::memcpy(hv_h + (size_t) (c - kPrefix) * kDim, v_rows.data() + (size_t) (c % kPrefix) * kDim,
                    kDim * sizeof(uint16_t));
    }
    const int mismatch_cells[3] = {kRingStart + 3, kRingStart + 31, kCells - 2};
    const int stale_tags[3] = {-1, mismatch_cells[1] + 1, mismatch_cells[2] - 1};
    for (int i = 0; i < 3; ++i) {
        const int c = mismatch_cells[i];
        const int slot = c & (kRing - 1);
        tags_h[slot] = stale_tags[i];
        std::memcpy(hk_h + (size_t) (c - kPrefix) * kDim, k_rows.data() + (size_t) c * kDim, kDim * sizeof(uint16_t));
        std::memcpy(hv_h + (size_t) (c - kPrefix) * kDim, v_rows.data() + (size_t) c * kDim, kDim * sizeof(uint16_t));
        std::memcpy(dev_k.data() + (size_t) (kPrefix + slot) * kDim, k_rows.data() + (size_t) (slot % kPrefix) * kDim,
                    kDim * sizeof(uint16_t));
        std::memcpy(dev_v.data() + (size_t) (kPrefix + slot) * kDim, v_rows.data() + (size_t) (slot % kPrefix) * kDim,
                    kDim * sizeof(uint16_t));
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
    for (size_t i = 0; i < q_h.size(); ++i) q_h[i] = std::cos((float) i * 0.011f);

    uint16_t *dev_k_d = nullptr, *dev_v_d = nullptr, *k_old = nullptr, *v_old = nullptr, *k_new = nullptr,
             *v_new = nullptr;
    int32_t *tags_d = nullptr, *ids_d = nullptr, *ident_d = nullptr, *remap_d = nullptr, *pos_d = nullptr;
    void* workspace_d = nullptr;
    float *q_d = nullptr, *out_ref = nullptr, *out_new = nullptr, *score_scratch = nullptr;
    const size_t out_max = (size_t) kMaxRows * kHeads * kDim * sizeof(float);
    const bool alloc =
        cudaMalloc(&dev_k_d, dev_k.size() * sizeof(uint16_t)) == cudaSuccess &&
        cudaMalloc(&dev_v_d, dev_v.size() * sizeof(uint16_t)) == cudaSuccess &&
        cudaMalloc(&tags_d, tags_h.size() * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&ids_d, ids_h.size() * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&ident_d, ident_h.size() * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&remap_d, ids_h.size() * sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&pos_d, sizeof(int32_t)) == cudaSuccess &&
        cudaMalloc(&workspace_d, workspace_bytes) == cudaSuccess &&
        cudaMalloc(&k_old, (size_t) kMaxRows * kRowStride * sizeof(uint16_t)) == cudaSuccess &&
        cudaMalloc(&v_old, (size_t) kMaxRows * kRowStride * sizeof(uint16_t)) == cudaSuccess &&
        cudaMalloc(&k_new, (size_t) kMaxRows * kRowStride * sizeof(uint16_t)) == cudaSuccess &&
        cudaMalloc(&v_new, (size_t) kMaxRows * kRowStride * sizeof(uint16_t)) == cudaSuccess &&
        cudaMalloc(&score_scratch, (size_t) kMaxRows * kHeads * kStride * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&q_d, q_h.size() * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&out_ref, out_max) == cudaSuccess && cudaMalloc(&out_new, out_max) == cudaSuccess;
    check(alloc, "allocate union BF16 parity buffers");
    if (!alloc) return;
    const bool uploaded =
        cudaMemsetAsync(workspace_d, 0xa5, workspace_bytes) == cudaSuccess &&
        cudaMemcpy(dev_k_d, dev_k.data(), dev_k.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(dev_v_d, dev_v.data(), dev_v.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(tags_d, tags_h.data(), tags_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(ids_d, ids_h.data(), ids_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(ident_d, ident_h.data(), ident_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(q_d, q_h.data(), q_h.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    check(uploaded, "upload union BF16 parity inputs");
    if (!uploaded) return;

    auto row_width = [&](int nk_base, int dyn_pos, int row) {
        if (dyn_pos >= 0) return std::min(kStride, dyn_pos + 1 + row);
        return std::min(kStride, nk_base + row);
    };
    std::vector<int32_t> remap_h((size_t) kMaxRows * kStride);
    auto download_remap = [&](int T) {
        return cudaMemcpy(remap_h.data(), remap_d, (size_t) T * kStride * sizeof(int32_t),
                          cudaMemcpyDeviceToHost) == cudaSuccess;
    };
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
    auto static_case = [&](int T, int nk_base, int& unique) {
        bool ok = gather_kv_rows_bf16_split_batch_ring_union(
            dev_k_d, dev_v_d, static_cast<const uint16_t*>(hk_dev), static_cast<const uint16_t*>(hv_dev), kPrefix,
            kRing, tags_d, ids_d, nk_base, nullptr, T, k_new, v_new, remap_d, workspace_d, nullptr);
        gather_kv_rows_bf16_split_batch_ring(dev_k_d, dev_v_d, static_cast<const uint16_t*>(hk_dev),
                                             static_cast<const uint16_t*>(hv_dev), kPrefix, kRing, tags_d, ids_d,
                                             nk_base, T, k_old, v_old, kRowStride, nullptr);
        ok = ok && download_remap(T) && validate_map(T, nk_base, -1, unique);
        const size_t out_bytes = (size_t) T * kHeads * kDim * sizeof(float);
        sparse_attn(q_d, k_old, v_old, nullptr, nk_base, T, kHeads, kDim, kScale, out_ref, nullptr, kRowStride);
        sparse_attn(q_d, k_new, v_new, remap_d, nk_base, T, kHeads, kDim, kScale, out_new, nullptr, 0);
        ok = ok && same_device_bytes(out_ref, out_new, out_bytes);
        return ok;
    };
    auto dyn_case = [&](int T, int pos, bool validate, int& unique) {
        const int32_t p = pos;
        bool ok = cudaMemcpy(pos_d, &p, sizeof(p), cudaMemcpyHostToDevice) == cudaSuccess;
        ok = ok && gather_kv_rows_bf16_split_batch_ring_union(
                       dev_k_d, dev_v_d, static_cast<const uint16_t*>(hk_dev),
                       static_cast<const uint16_t*>(hv_dev), kPrefix, kRing, tags_d, ids_d, 0, pos_d, T, k_new,
                       v_new, remap_d, workspace_d, nullptr);
        // Existing BF16 gather has a static base width: nk_base = pos + 1 gives min(nk_base + r, 2048).
        gather_kv_rows_bf16_split_batch_ring(dev_k_d, dev_v_d, static_cast<const uint16_t*>(hk_dev),
                                             static_cast<const uint16_t*>(hv_dev), kPrefix, kRing, tags_d, ids_d,
                                             pos + 1, T, k_old, v_old, kRowStride, nullptr);
        if (validate) ok = ok && download_remap(T) && validate_map(T, 0, pos, unique);
        const size_t out_bytes = (size_t) T * kHeads * kDim * sizeof(float);
        sparse_attn_dyn_k(q_d, k_old, v_old, ident_d, pos_d, T, kHeads, kDim, kScale, out_ref, nullptr, kRowStride);
        sparse_attn_dyn_k(q_d, k_new, v_new, remap_d, pos_d, T, kHeads, kDim, kScale, out_new, nullptr, 0, score_scratch);
        ok = ok && same_device_bytes(out_ref, out_new, out_bytes);
        return ok;
    };

    for (int nk_base : {1, 17, 511, 2048}) {
        bool ok = true;
        for (int T = 1; T <= kMaxRows; ++T) {
            int unique = 0;
            ok = ok && static_case(T, nk_base, unique);
        }
        char label[176];
        std::snprintf(label, sizeof(label), "union BF16 static gather + attn parity k=%d T=1..8", nk_base);
        check(ok, label);
    }
    for (int pos : {0, 16, 510, 2047}) {
        bool ok = true;
        for (int T = 1; T <= kMaxRows; ++T) {
            int unique = 0;
            ok = ok && dyn_case(T, pos, true, unique);
        }
        char label[176];
        std::snprintf(label, sizeof(label), "union BF16 dyn gather + dyn attention parity p=%d T=1..8", pos);
        check(ok, label);
    }

    for (int first_rows : {1, 3, 5}) {
        SparseBatch batch{};
        int row = 0;
        for (int slot = 0; slot < 4; ++slot) {
            const int rows = slot == 0 ? first_rows : 1;
            const int width = slot == 2 ? 511 : 2048;
            const bool swap = slot % 2 != 0;
            const auto* dk = swap ? dev_v_d : dev_k_d;
            const auto* dv = swap ? dev_k_d : dev_v_d;
            const auto* kh = static_cast<const uint16_t*>(swap ? hv_dev : hk_dev);
            const auto* vh = static_cast<const uint16_t*>(swap ? hk_dev : hv_dev);
            auto* keys = k_new + (size_t) row * kRowStride;
            auto* values = v_new + (size_t) row * kRowStride;
            auto* indices = ids_d + row * kStride;
            auto* map = remap_d + row * kStride;
            gather_kv_rows_bf16_split_batch_ring(dk, dv, kh, vh, kPrefix, kRing, tags_d, indices, width, rows,
                                                 k_old, v_old, kRowStride, nullptr);
            sparse_attn(q_d + row * kHeads * kDim, k_old, v_old, nullptr, width, rows, kHeads, kDim, kScale,
                        out_ref + row * kHeads * kDim, nullptr, kRowStride);
            if (rows == 1) {
                gather_kv_rows_bf16_split_batch_ring(dk, dv, kh, vh, kPrefix, kRing, tags_d, indices, width, rows,
                                                     keys, values, kRowStride, nullptr);
                batch.row[row] = {keys, values, nullptr, width};
            } else {
                check(gather_kv_rows_bf16_split_batch_ring_union(dk, dv, kh, vh, kPrefix, kRing, tags_d, indices,
                                                                 width, nullptr, rows, keys, values, map, workspace_d,
                                                                 nullptr), "batched BF16 gather");
                for (int r = 0; r < rows; ++r) batch.row[row + r] = {keys, values, map + r * kStride, width};
            }
            row += rows;
        }
        sparse_attn_batch(q_d, batch, row, kHeads, kScale, out_new, nullptr, score_scratch);
        check(same_device_bytes(out_ref, out_new, (size_t) row * kHeads * kDim * sizeof(float)),
              "BF16 session grid matches independent ring gathers and attention");
    }

    // Direct byte check of unique BF16 K/V scratch rows against the resolved source rows.
    {
        bool ok = gather_kv_rows_bf16_split_batch_ring_union(
            dev_k_d, dev_v_d, static_cast<const uint16_t*>(hk_dev), static_cast<const uint16_t*>(hv_dev), kPrefix,
            kRing, tags_d, ids_d, 2048, nullptr, kMaxRows, k_new, v_new, remap_d, workspace_d, nullptr);
        int unique = 0;
        ok = ok && download_remap(kMaxRows) && validate_map(kMaxRows, 2048, -1, unique);
        std::vector<uint16_t> gk((size_t) unique * kDim), gv((size_t) unique * kDim);
        ok = ok && unique > 0 &&
             cudaMemcpy(gk.data(), k_new, gk.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(gv.data(), v_new, gv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess;
        bool bytes_ok = ok;
        for (int r = 0; r < kMaxRows && bytes_ok; ++r) {
            for (int s = 0; s < kStride; ++s) {
                const int32_t cell = ids_h[(size_t) r * kStride + s];
                const int32_t u = remap_h[(size_t) r * kStride + s];
                if (std::memcmp(gk.data() + (size_t) u * kDim, k_rows.data() + (size_t) cell * kDim,
                                kDim * sizeof(uint16_t)) != 0 ||
                    std::memcmp(gv.data() + (size_t) u * kDim, v_rows.data() + (size_t) cell * kDim,
                                kDim * sizeof(uint16_t)) != 0) {
                    bytes_ok = false;
                    break;
                }
            }
        }
        check(ok && bytes_ok, "union BF16 unique scratch rows match resolved K/V source bytes");
    }
    {
        bool ok = true;
        int unique = 0;
        for (int T : {1, 3, 8}) {
            ok = ok && gather_kv_rows_bf16_split_batch_ring_union(
                           dev_k_d, dev_v_d, static_cast<const uint16_t*>(hk_dev),
                           static_cast<const uint16_t*>(hv_dev), kPrefix, 0, nullptr, ids_d, 300, nullptr, T, k_new,
                           v_new, remap_d, workspace_d, nullptr);
            gather_kv_rows_bf16_split_batch_ring(
                dev_k_d, dev_v_d, static_cast<const uint16_t*>(hk_dev), static_cast<const uint16_t*>(hv_dev), kPrefix,
                0, nullptr, ids_d, 300, T, k_old, v_old, kRowStride, nullptr);
            ok = ok && download_remap(T) && validate_map(T, 300, -1, unique);
            const size_t out_bytes = (size_t) T * kHeads * kDim * sizeof(float);
            sparse_attn(q_d, k_old, v_old, nullptr, 300, T, kHeads, kDim, kScale, out_ref, nullptr, kRowStride);
            sparse_attn(q_d, k_new, v_new, remap_d, 300, T, kHeads, kDim, kScale, out_new, nullptr, 0);
            ok = ok && same_device_bytes(out_ref, out_new, out_bytes);
        }
        check(ok, "union BF16 ring_cells=0 host fallback parity");
    }
    {
        cudaStream_t cs = nullptr;
        const bool cs_ok = cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) == cudaSuccess;
        check(cs_ok, "create union BF16 graph stream");
        if (cs_ok) {
            const int T = kMaxRows;
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            bool cap = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
            if (cap) {
                cap = gather_kv_rows_bf16_split_batch_ring_union(
                    dev_k_d, dev_v_d, static_cast<const uint16_t*>(hk_dev),
                    static_cast<const uint16_t*>(hv_dev), kPrefix, kRing, tags_d, ids_d, 0, pos_d, T, k_new, v_new,
                    remap_d, workspace_d, static_cast<void*>(cs));
                if (cap) {
                    sparse_attn_dyn_k(q_d, k_new, v_new, remap_d, pos_d, T, kHeads, kDim, kScale, out_new,
                                      static_cast<void*>(cs), 0, score_scratch);
                    cap = cudaStreamEndCapture(cs, &graph) == cudaSuccess && graph != nullptr;
                } else {
                    (void) cudaStreamEndCapture(cs, &graph);
                }
            }
            const bool inst = cap && graph != nullptr &&
                              cudaGraphInstantiateWithFlags(&exec, graph, 0) == cudaSuccess && exec != nullptr;
            if (graph != nullptr) cudaGraphDestroy(graph);
            check(inst, "capture/instantiate union BF16 graph");
            if (inst) {
                bool ok = true;
                const int counts[] = {1, 17, 300, 511, 2048};
                for (int count : counts) {
                    const int32_t p = count - 1;
                    ok = ok && cudaMemcpy(pos_d, &p, sizeof(p), cudaMemcpyHostToDevice) == cudaSuccess &&
                         cudaGraphLaunch(exec, cs) == cudaSuccess && cudaStreamSynchronize(cs) == cudaSuccess;
                    gather_kv_rows_bf16_split_batch_ring(
                        dev_k_d, dev_v_d, static_cast<const uint16_t*>(hk_dev),
                        static_cast<const uint16_t*>(hv_dev), kPrefix, kRing, tags_d, ids_d, count, T, k_old, v_old,
                        kRowStride, nullptr);
                    sparse_attn_dyn_k(q_d, k_old, v_old, ident_d, pos_d, T, kHeads, kDim, kScale, out_ref, nullptr,
                                      kRowStride);
                    ok = ok && same_device_bytes(out_new, out_ref, (size_t) T * kHeads * kDim * sizeof(float));
                }
                check(ok, "captured union BF16 graph replays match gather + attention");
                cudaGraphExecDestroy(exec);
            }
        }
        if (cs) cudaStreamDestroy(cs);
    }
    {
        const int32_t zero = 0;
        check(cudaMemcpy(pos_d, &zero, sizeof(zero), cudaMemcpyHostToDevice) == cudaSuccess,
              "upload union BF16 refusal position");
        const uint16_t* hk = static_cast<const uint16_t*>(hk_dev);
        const uint16_t* hv = static_cast<const uint16_t*>(hv_dev);
        const bool refused =
            !gather_kv_rows_bf16_split_batch_ring_union(dev_k_d, dev_v_d, hk, hv, kPrefix, kRing, tags_d, ids_d, 1,
                                                        nullptr, 0, k_new, v_new, remap_d, workspace_d, nullptr) &&
            !gather_kv_rows_bf16_split_batch_ring_union(dev_k_d, dev_v_d, hk, hv, kPrefix, kRing, tags_d, ids_d, 1,
                                                        nullptr, 9, k_new, v_new, remap_d, workspace_d, nullptr) &&
            !gather_kv_rows_bf16_split_batch_ring_union(dev_k_d, dev_v_d, hk, hv, kPrefix, kRing, tags_d, ids_d, 0,
                                                        nullptr, 1, k_new, v_new, remap_d, workspace_d, nullptr) &&
            !gather_kv_rows_bf16_split_batch_ring_union(dev_k_d, dev_v_d, hk, hv, kPrefix, kRing, tags_d, ids_d,
                                                        2049, nullptr, 1, k_new, v_new, remap_d, workspace_d,
                                                        nullptr) &&
            !gather_kv_rows_bf16_split_batch_ring_union(dev_k_d, dev_v_d, hk, hv, -1, kRing, tags_d, ids_d, 1,
                                                        nullptr, 1, k_new, v_new, remap_d, workspace_d, nullptr) &&
            !gather_kv_rows_bf16_split_batch_ring_union(dev_k_d, dev_v_d, hk, hv, kPrefix, 3, tags_d, ids_d, 1,
                                                        nullptr, 1, k_new, v_new, remap_d, workspace_d, nullptr) &&
            !gather_kv_rows_bf16_split_batch_ring_union(dev_k_d, dev_v_d, hk, hv, kPrefix, kRing, nullptr, ids_d, 1,
                                                        nullptr, 1, k_new, v_new, remap_d, workspace_d, nullptr) &&
            !gather_kv_rows_bf16_split_batch_ring_union(nullptr, dev_v_d, hk, hv, kPrefix, kRing, tags_d, ids_d, 1,
                                                        nullptr, 1, k_new, v_new, remap_d, workspace_d, nullptr) &&
            !gather_kv_rows_bf16_split_batch_ring_union(dev_k_d, dev_v_d, nullptr, hv, kPrefix, kRing, tags_d,
                                                        ids_d, 1, nullptr, 1, k_new, v_new, remap_d, workspace_d,
                                                        nullptr) &&
            !gather_kv_rows_bf16_split_batch_ring_union(dev_k_d, dev_v_d, hk, hv, kPrefix, kRing, tags_d, ids_d, 1,
                                                        nullptr, 1, nullptr, v_new, remap_d, workspace_d, nullptr) &&
            !gather_kv_rows_bf16_split_batch_ring_union(dev_k_d, dev_v_d, hk, hv, kPrefix, kRing, tags_d, ids_d, 1,
                                                        nullptr, 1, k_new, v_new, nullptr, workspace_d, nullptr) &&
            !gather_kv_rows_bf16_split_batch_ring_union(dev_k_d, dev_v_d, hk, hv, kPrefix, kRing, tags_d, ids_d, 1,
                                                        nullptr, 1, k_new, v_new, remap_d, nullptr, nullptr);
        check(refused, "union BF16 refuses unsupported geometry");
        check(cuda_ok("union BF16 refusal checks"), "union BF16 refusal checks leave no device error");
    }

    // Duplicate-overlap microbenchmark against the per-row BF16 gather path.
    {
        constexpr int kBenchCells = 8192;
        void *bk_map = nullptr, *bk_dev = nullptr, *bv_map = nullptr, *bv_dev = nullptr;
        const size_t bench_bytes = (size_t) kBenchCells * kDim * sizeof(uint16_t);
        if (mapped_alloc(bench_bytes, &bk_map, &bk_dev) && mapped_alloc(bench_bytes, &bv_map, &bv_dev)) {
            std::memset(bk_map, 0, bench_bytes);
            std::memset(bv_map, 0, bench_bytes);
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
            check(bench_ready, "create union BF16 bench events");
            if (bench_ready) {
                const int reps = 8;
                fill_case(0);
                check(cudaMemcpy(ids_d, bench_ids.data(), bench_ids.size() * sizeof(int32_t),
                                 cudaMemcpyHostToDevice) == cudaSuccess,
                      "upload union BF16 bench warmup ids");
                for (int i = 0; i < 20; ++i) {
                    gather_kv_rows_bf16_split_batch_ring(
                        dev_k_d, dev_v_d, static_cast<const uint16_t*>(bk_dev),
                        static_cast<const uint16_t*>(bv_dev), 0, 0, nullptr, ids_d, 2048, kMaxRows, k_old, v_old,
                        kRowStride, nullptr);
                    gather_kv_rows_bf16_split_batch_ring_union(
                        dev_k_d, dev_v_d, static_cast<const uint16_t*>(bk_dev),
                        static_cast<const uint16_t*>(bv_dev), 0, 0, nullptr, ids_d, 2048, nullptr, kMaxRows, k_new,
                        v_new, remap_d, workspace_d, nullptr);
                    sparse_attn(q_d, k_old, v_old, nullptr, 2048, kMaxRows, kHeads, kDim, kScale, out_ref, nullptr,
                                kRowStride);
                    sparse_attn(q_d, k_new, v_new, remap_d, 2048, kMaxRows, kHeads, kDim, kScale, out_new, nullptr, 0);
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
                          "upload union BF16 bench ids");
                    bool ok = gather_kv_rows_bf16_split_batch_ring_union(
                        dev_k_d, dev_v_d, static_cast<const uint16_t*>(bk_dev),
                        static_cast<const uint16_t*>(bv_dev), 0, 0, nullptr, ids_d, 2048, nullptr, kMaxRows, k_new,
                        v_new, remap_d, workspace_d, nullptr);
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
                    std::snprintf(bench_label, sizeof(bench_label), "union BF16 bench remap mode=%d unique=%d",
                                  mode, unique_host);
                    check(ok, bench_label);
                    auto old_gather = [&]() {
                        gather_kv_rows_bf16_split_batch_ring(
                            dev_k_d, dev_v_d, static_cast<const uint16_t*>(bk_dev),
                            static_cast<const uint16_t*>(bv_dev), 0, 0, nullptr, ids_d, 2048, kMaxRows, k_old, v_old,
                            kRowStride, nullptr);
                    };
                    auto new_gather = [&]() {
                        gather_kv_rows_bf16_split_batch_ring_union(
                            dev_k_d, dev_v_d, static_cast<const uint16_t*>(bk_dev),
                            static_cast<const uint16_t*>(bv_dev), 0, 0, nullptr, ids_d, 2048, nullptr, kMaxRows, k_new,
                            v_new, remap_d, workspace_d, nullptr);
                    };
                    auto old_total = [&]() {
                        old_gather();
                        sparse_attn(q_d, k_old, v_old, nullptr, 2048, kMaxRows, kHeads, kDim, kScale, out_ref,
                                    nullptr, kRowStride);
                    };
                    auto new_total = [&]() {
                        new_gather();
                        sparse_attn(q_d, k_new, v_new, remap_d, 2048, kMaxRows, kHeads, kDim, kScale, out_new,
                                    nullptr, 0);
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
                    std::printf("BF16 union bench %-11s U=%4d gather old=%7.3f ms union=%7.3f ms | "
                                "gather+attn old=%7.3f ms union=%7.3f ms\n",
                                names[mode], unique_host, old_gather_ms, new_gather_ms, old_total_ms,
                                new_total_ms);
                }
            }
            if (ev0) cudaEventDestroy(ev0);
            if (ev1) cudaEventDestroy(ev1);
        } else {
            check(false, "allocate union BF16 bench mapped host tail");
        }
        if (bk_map) cudaFreeHost(bk_map);
        if (bv_map) cudaFreeHost(bv_map);
    }

    cudaFree(dev_k_d); cudaFree(dev_v_d); cudaFree(tags_d); cudaFree(ids_d); cudaFree(ident_d);
    cudaFree(remap_d); cudaFree(pos_d); cudaFree(workspace_d);
    cudaFree(k_old); cudaFree(v_old); cudaFree(k_new); cudaFree(v_new);
    cudaFree(q_d); cudaFree(out_ref); cudaFree(out_new);
    cudaFree(score_scratch);
    cudaFreeHost(hk_map);
    cudaFreeHost(hv_map);
}
}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("starting host KV gather GPU parity test\n");

    // 1. FP8: gather arbitrary ordered cells from mapped host memory, then compare attention with the full cache.
    {
        constexpr int kRows = 64, kDim = 256, kHeads = 16;
        constexpr int kSel = 37;
        const int32_t ids[kSel] = {5,  63, 2,  40, 0,  17, 31, 9,  55, 12, 27, 48, 3,  60, 21, 44, 8,  33, 1,
                                   57, 14, 29, 50, 6,  39, 19, 52, 10, 25, 46, 4,  61, 22, 35, 7,  41, 16};
        std::vector<uint8_t> rows((size_t) kRows * f8::kKvRowBytes);
        for (int r = 0; r < kRows; ++r) {
            std::vector<float> k(kDim), v(kDim);
            for (int d = 0; d < kDim; ++d) {
                k[d] = std::sin((float) (r * 257 + d) * 0.031f);
                v[d] = std::cos((float) (r * 131 + d) * 0.017f) * 0.5f;
            }
            f8::quantize_kv_row(k.data(), v.data(), rows.data() + (size_t) r * f8::kKvRowBytes);
        }
        void* host_kv = nullptr;
        void* mapped_kv = nullptr;
        const bool mapped = mapped_alloc(rows.size(), &host_kv, &mapped_kv);
        check(mapped, "FP8 mapped host KV allocation");
        if (!mapped) return 1;
        std::memcpy(host_kv, rows.data(), rows.size());

        uint8_t* cache_d = nullptr;
        uint8_t* stage_d = nullptr;
        int32_t* ids_d = nullptr;
        int32_t* ident_d = nullptr;
        uint8_t* scratch_d = nullptr;
        float* q_d = nullptr;
        float* ref_d = nullptr;
        float* got_d = nullptr;
        std::vector<float> q((size_t) kHeads * kDim);
        for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin((float) i * 0.013f);
        std::vector<int32_t> ident(kSel);
        for (int i = 0; i < kSel; ++i) ident[(size_t) i] = i;
        check(cudaMalloc(&cache_d, rows.size()) == cudaSuccess &&
                  cudaMalloc(&ids_d, kSel * sizeof(int32_t)) == cudaSuccess &&
                  cudaMalloc(&ident_d, kSel * sizeof(int32_t)) == cudaSuccess &&
                  cudaMalloc(&scratch_d, (size_t) kSel * f8::kKvRowBytes) == cudaSuccess &&
                  cudaMalloc(&stage_d, rows.size()) == cudaSuccess &&
                  cudaMalloc(&q_d, q.size() * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&ref_d, (size_t) kHeads * kDim * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&got_d, (size_t) kHeads * kDim * sizeof(float)) == cudaSuccess,
              "FP8 allocations");
        check(cudaMemcpy(cache_d, rows.data(), rows.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(ids_d, ids, sizeof(ids), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(ident_d, ident.data(), ident.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(q_d, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
              "FP8 uploads");
        kernels::gather_kv_rows_fp8(static_cast<const uint8_t*>(mapped_kv), ids_d, kSel, scratch_d, nullptr);
        if (cuda_ok("gather_kv_rows_fp8")) {
            std::vector<uint8_t> got((size_t) kSel * f8::kKvRowBytes);
            check(cudaMemcpy(got.data(), scratch_d, got.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "FP8 gather download");
            bool exact = true;
            for (int i = 0; i < kSel; ++i)
                exact = exact && std::memcmp(got.data() + (size_t) i * f8::kKvRowBytes,
                                             rows.data() + (size_t) ids[i] * f8::kKvRowBytes, f8::kKvRowBytes) == 0;
            check(exact, "FP8 gather copies selected rows in ids order byte for byte");
            kernels::gather_kv_rows_fp8(static_cast<const uint8_t*>(mapped_kv), nullptr, kSel, scratch_d, nullptr);
            if (cuda_ok("gather_kv_rows_fp8 contiguous")) {
                check(cudaMemcpy(got.data(), scratch_d, got.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                          std::memcmp(got.data(), rows.data(), (size_t) kSel * f8::kKvRowBytes) == 0,
                      "FP8 gather without ids copies the contiguous prefix");
            }
            // Re-run the indexed gather before the attention comparison.
            kernels::gather_kv_rows_fp8(static_cast<const uint8_t*>(mapped_kv), ids_d, kSel, scratch_d, nullptr);
            kernels::sparse_attn_fp8(q_d, cache_d, ids_d, kSel, kHeads, 1.0f / 16.0f, ref_d, nullptr);
            kernels::sparse_attn_fp8(q_d, scratch_d, ident_d, kSel, kHeads, 1.0f / 16.0f, got_d, nullptr);
            if (cuda_ok("FP8 sparse attention parity")) {
                std::vector<float> ref((size_t) kHeads * kDim), got_f((size_t) kHeads * kDim);
                check(cudaMemcpy(ref.data(), ref_d, ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                          cudaMemcpy(got_f.data(), got_d, got_f.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "FP8 attention download");
                check(std::memcmp(ref.data(), got_f.data(), ref.size() * sizeof(float)) == 0,
                      "FP8 attention over the scratch is bitwise equal to the indexed cache");
            }
            check(cudaMemcpyAsync(stage_d, mapped_kv, rows.size(), cudaMemcpyDefault, nullptr) == cudaSuccess,
                  "FP8 prefix staging copy from mapped host");
            kernels::sparse_attn_fp8(q_d, stage_d, ids_d, kSel, kHeads, 1.0f / 16.0f, got_d, nullptr);
            if (cuda_ok("FP8 staged sparse attention parity")) {
                std::vector<float> ref((size_t) kHeads * kDim), got_f((size_t) kHeads * kDim);
                check(cudaMemcpy(ref.data(), ref_d, ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                          cudaMemcpy(got_f.data(), got_d, got_f.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "FP8 staged attention download");
                check(std::memcmp(ref.data(), got_f.data(), ref.size() * sizeof(float)) == 0,
                      "FP8 attention over the staged prefix is bitwise equal to the indexed cache");
            }
        }
        cudaFree(cache_d); cudaFree(stage_d); cudaFree(ids_d); cudaFree(ident_d); cudaFree(scratch_d);
        cudaFree(q_d); cudaFree(ref_d); cudaFree(got_d); cudaFreeHost(host_kv);
    }

    // 2. BF16 K/V (target and MTP share this path): gather ordered rows and compare sparse attention bitwise.
    {
        constexpr int kRows = 64, kDim = 256, kHeads = 16;
        constexpr int kSel = 53;
        std::vector<uint16_t> k_rows((size_t) kRows * kDim), v_rows((size_t) kRows * kDim);
        for (int r = 0; r < kRows; ++r) {
            for (int d = 0; d < kDim; ++d) {
                k_rows[(size_t) r * kDim + d] = (uint16_t) (0x3c00 + ((r * 37 + d * 17) & 0x03ff));
                v_rows[(size_t) r * kDim + d] = (uint16_t) (0x3c00 + ((r * 19 + d * 29) & 0x03ff));
            }
        }
        int32_t ids[kSel];
        for (int i = 0; i < kSel; ++i) ids[i] = (i * 29 + 7) % kRows;
        std::vector<int32_t> ident(kSel);
        for (int i = 0; i < kSel; ++i) ident[(size_t) i] = i;
        void* kh_host = nullptr;
        void* vh_host = nullptr;
        void* kh_dev = nullptr;
        void* vh_dev = nullptr;
        const bool mapped = mapped_alloc(k_rows.size() * sizeof(uint16_t), &kh_host, &kh_dev) &&
                            mapped_alloc(v_rows.size() * sizeof(uint16_t), &vh_host, &vh_dev);
        check(mapped, "BF16 mapped host K/V allocations");
        if (!mapped) return 1;
        std::memcpy(kh_host, k_rows.data(), k_rows.size() * sizeof(uint16_t));
        std::memcpy(vh_host, v_rows.data(), v_rows.size() * sizeof(uint16_t));

        uint16_t *k_d = nullptr, *v_d = nullptr, *ks_d = nullptr, *vs_d = nullptr;
        uint16_t *sk_d = nullptr, *sv_d = nullptr;
        int32_t* ids_d = nullptr;
        float* q_d = nullptr;
        float* ref_d = nullptr;
        float* got_d = nullptr;
        std::vector<float> q((size_t) kHeads * kDim);
        for (size_t i = 0; i < q.size(); ++i) q[i] = std::cos((float) i * 0.011f);
        check(cudaMalloc(&k_d, k_rows.size() * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&v_d, v_rows.size() * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&ks_d, (size_t) kSel * kDim * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&vs_d, (size_t) kSel * kDim * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&sk_d, k_rows.size() * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&sv_d, v_rows.size() * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&ids_d, kSel * sizeof(int32_t)) == cudaSuccess &&
                  cudaMalloc(&q_d, q.size() * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&ref_d, (size_t) kHeads * kDim * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&got_d, (size_t) kHeads * kDim * sizeof(float)) == cudaSuccess,
              "BF16 allocations");
        check(cudaMemcpy(k_d, k_rows.data(), k_rows.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(v_d, v_rows.data(), v_rows.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(ids_d, ids, sizeof(ids), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(q_d, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
              "BF16 uploads");
        kernels::gather_kv_rows_bf16(static_cast<const uint16_t*>(kh_dev), static_cast<const uint16_t*>(vh_dev),
                                     ids_d, kSel, ks_d, vs_d, nullptr);
        if (cuda_ok("gather_kv_rows_bf16")) {
            std::vector<uint16_t> kg((size_t) kSel * kDim), vg((size_t) kSel * kDim);
            check(cudaMemcpy(kg.data(), ks_d, kg.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(vg.data(), vs_d, vg.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "BF16 gather download");
            bool exact = true;
            for (int i = 0; i < kSel; ++i) {
                exact = exact && std::memcmp(kg.data() + (size_t) i * kDim, k_rows.data() + (size_t) ids[i] * kDim,
                                             kDim * sizeof(uint16_t)) == 0;
                exact = exact && std::memcmp(vg.data() + (size_t) i * kDim, v_rows.data() + (size_t) ids[i] * kDim,
                                             kDim * sizeof(uint16_t)) == 0;
            }
            check(exact, "BF16 gather copies selected K and V rows in ids order");
            kernels::gather_kv_rows_bf16(static_cast<const uint16_t*>(kh_dev), static_cast<const uint16_t*>(vh_dev),
                                         nullptr, kSel, ks_d, vs_d, nullptr);
            if (cuda_ok("gather_kv_rows_bf16 contiguous")) {
                check(cudaMemcpy(kg.data(), ks_d, kg.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess &&
                          std::memcmp(kg.data(), k_rows.data(), (size_t) kSel * kDim * sizeof(uint16_t)) == 0,
                      "BF16 gather without ids copies the contiguous prefix");
            }
            // Re-run the indexed gather before the attention comparison.
            kernels::gather_kv_rows_bf16(static_cast<const uint16_t*>(kh_dev), static_cast<const uint16_t*>(vh_dev),
                                         ids_d, kSel, ks_d, vs_d, nullptr);
            kernels::sparse_attn(q_d, k_d, v_d, ids_d, kSel, 1, kHeads, kDim, 1.0f / 16.0f, ref_d, nullptr);
            kernels::sparse_attn(q_d, ks_d, vs_d, nullptr, kSel, 1, kHeads, kDim, 1.0f / 16.0f, got_d, nullptr);
            if (cuda_ok("BF16 sparse attention parity")) {
                std::vector<float> ref((size_t) kHeads * kDim), got_f((size_t) kHeads * kDim);
                check(cudaMemcpy(ref.data(), ref_d, ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                          cudaMemcpy(got_f.data(), got_d, got_f.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "BF16 attention download");
                check(std::memcmp(ref.data(), got_f.data(), ref.size() * sizeof(float)) == 0,
                      "BF16 attention over the scratch is bitwise equal to the indexed cache");
            }
            check(cudaMemcpyAsync(sk_d, kh_dev, k_rows.size() * sizeof(uint16_t), cudaMemcpyDefault, nullptr) == cudaSuccess &&
                      cudaMemcpyAsync(sv_d, vh_dev, v_rows.size() * sizeof(uint16_t), cudaMemcpyDefault, nullptr) == cudaSuccess,
                  "BF16 prefix staging copies from mapped host");
            kernels::sparse_attn(q_d, sk_d, sv_d, ids_d, kSel, 1, kHeads, kDim, 1.0f / 16.0f, got_d, nullptr);
            if (cuda_ok("BF16 staged sparse attention parity")) {
                std::vector<float> ref((size_t) kHeads * kDim), got_f((size_t) kHeads * kDim);
                check(cudaMemcpy(ref.data(), ref_d, ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                          cudaMemcpy(got_f.data(), got_d, got_f.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "BF16 staged attention download");
                check(std::memcmp(ref.data(), got_f.data(), ref.size() * sizeof(float)) == 0,
                      "BF16 attention over the staged prefix is bitwise equal to the indexed cache");
            }
        }
        cudaFree(k_d); cudaFree(v_d); cudaFree(ks_d); cudaFree(vs_d); cudaFree(sk_d); cudaFree(sv_d); cudaFree(ids_d);
        cudaFree(q_d); cudaFree(ref_d); cudaFree(got_d); cudaFreeHost(kh_host); cudaFreeHost(vh_host);
    }

    // 3. Batched FP8 gather writes per-row scratch segments with the requested causal widths.
    {
        constexpr int n_src = 16, row_stride = 2048 * f8::kKvRowBytes, n_rows = 2, nk_base = 3;
        std::vector<uint8_t> host((size_t) n_src * f8::kKvRowBytes);
        for (size_t i = 0; i < host.size(); ++i) host[i] = (uint8_t) ((i * 37 + 11) % 251);
        std::vector<int32_t> ids((size_t) n_rows * 2048, 0);
        const int32_t picks[n_rows][4] = {{5, 1, 9, 3}, {12, 0, 8, 15}};
        for (int r = 0; r < n_rows; ++r)
            for (int j = 0; j < 4; ++j) ids[(size_t) r * 2048 + j] = picks[r][j];
        void* host_kv = nullptr;
        void* mapped_kv = nullptr;
        const bool mapped = mapped_alloc(host.size(), &host_kv, &mapped_kv);
        check(mapped, "batched FP8 mapped host KV allocation");
        if (!mapped) return 1;
        std::memcpy(host_kv, host.data(), host.size());
        uint8_t* scratch_d = nullptr;
        int32_t* ids_d = nullptr;
        check(cudaMalloc(&scratch_d, (size_t) n_rows * row_stride) == cudaSuccess &&
                  cudaMalloc(&ids_d, ids.size() * sizeof(int32_t)) == cudaSuccess &&
                  cudaMemcpy(ids_d, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess,
              "allocate batched FP8 gather buffers");
        kernels::gather_kv_rows_fp8_batch(static_cast<const uint8_t*>(mapped_kv), ids_d, nk_base, n_rows, scratch_d,
                                          row_stride, nullptr);
        if (cuda_ok("gather_kv_rows_fp8_batch")) {
            std::vector<uint8_t> got((size_t) n_rows * row_stride);
            check(cudaMemcpy(got.data(), scratch_d, got.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "download batched FP8 gather");
            bool exact = true;
            for (int r = 0; r < n_rows; ++r) {
                const int nk = std::min(2048, nk_base + r);
                for (int j = 0; j < nk; ++j)
                    exact = exact && std::memcmp(got.data() + (size_t) r * row_stride + (size_t) j * f8::kKvRowBytes,
                                                 host.data() + (size_t) picks[r][j] * f8::kKvRowBytes,
                                                 f8::kKvRowBytes) == 0;
            }
            check(exact, "batched FP8 gather writes each row segment in selection order");
        }
        cudaFree(scratch_d); cudaFree(ids_d); cudaFreeHost(host_kv);
    }

    // 4. Batched BF16 gather and strided sparse attention match single-row calls.
    {
        constexpr int n_src = 16, kDim = 256, heads = 16, n_rows = 2, nk_base = 3;
        constexpr int64_t row_stride = (int64_t) 2048 * kDim;
        std::vector<uint16_t> k_host((size_t) n_src * kDim), v_host((size_t) n_src * kDim);
        for (int r = 0; r < n_src; ++r)
            for (int d = 0; d < kDim; ++d) {
                k_host[(size_t) r * kDim + d] = (uint16_t) (0x3c00 + ((r * 31 + d * 13) & 0x03ff));
                v_host[(size_t) r * kDim + d] = (uint16_t) (0x3c00 + ((r * 17 + d * 29) & 0x03ff));
            }
        const int32_t picks[n_rows][4] = {{5, 1, 9, 3}, {12, 0, 8, 15}};
        std::vector<int32_t> ids((size_t) n_rows * 2048, 0);
        for (int r = 0; r < n_rows; ++r)
            for (int j = 0; j < 4; ++j) ids[(size_t) r * 2048 + j] = picks[r][j];
        void *kh_host = nullptr, *vh_host = nullptr, *kh_dev = nullptr, *vh_dev = nullptr;
        const bool mapped = mapped_alloc(k_host.size() * sizeof(uint16_t), &kh_host, &kh_dev) &&
                            mapped_alloc(v_host.size() * sizeof(uint16_t), &vh_host, &vh_dev);
        check(mapped, "batched BF16 mapped host K/V allocations");
        if (!mapped) return 1;
        std::memcpy(kh_host, k_host.data(), k_host.size() * sizeof(uint16_t));
        std::memcpy(vh_host, v_host.data(), v_host.size() * sizeof(uint16_t));
        uint16_t *ks_d = nullptr, *vs_d = nullptr;
        int32_t* ids_d = nullptr;
        float *q_d = nullptr, *ref_d = nullptr, *batch_d = nullptr;
        std::vector<float> q((size_t) n_rows * heads * kDim);
        for (size_t i = 0; i < q.size(); ++i) q[i] = std::cos((float) i * 0.015f);
        check(cudaMalloc(&ks_d, (size_t) n_rows * row_stride * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&vs_d, (size_t) n_rows * row_stride * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&ids_d, ids.size() * sizeof(int32_t)) == cudaSuccess &&
                  cudaMalloc(&q_d, q.size() * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&ref_d, q.size() * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&batch_d, q.size() * sizeof(float)) == cudaSuccess,
              "allocate batched BF16 gather/attention buffers");
        check(cudaMemcpy(ids_d, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(q_d, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
              "upload batched BF16 gather/attention inputs");
        kernels::gather_kv_rows_bf16_batch(static_cast<const uint16_t*>(kh_dev), static_cast<const uint16_t*>(vh_dev),
                                           ids_d, nk_base, n_rows, ks_d, vs_d, row_stride, nullptr);
        if (cuda_ok("gather_kv_rows_bf16_batch")) {
            std::vector<uint16_t> kg((size_t) n_rows * row_stride), vg((size_t) n_rows * row_stride);
            check(cudaMemcpy(kg.data(), ks_d, kg.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(vg.data(), vs_d, vg.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "download batched BF16 gather");
            bool exact = true;
            for (int r = 0; r < n_rows; ++r) {
                const int nk = std::min(2048, nk_base + r);
                for (int j = 0; j < nk; ++j) {
                    exact = exact && kg[(size_t) r * row_stride + (size_t) j * kDim + 0] ==
                                         k_host[(size_t) picks[r][j] * kDim + 0];
                    exact = exact && vg[(size_t) r * row_stride + (size_t) j * kDim + 0] ==
                                         v_host[(size_t) picks[r][j] * kDim + 0];
                }
            }
            check(exact, "batched BF16 gather writes each selected row segment");
        }
        for (int r = 0; r < n_rows; ++r)
            kernels::sparse_attn(q_d + (size_t) r * heads * kDim, static_cast<const uint16_t*>(kh_dev),
                                 static_cast<const uint16_t*>(vh_dev), ids_d + (size_t) r * 2048, nk_base + r, 1,
                                 heads, kDim, 1.0f / 16.0f, ref_d + (size_t) r * heads * kDim, nullptr);
        kernels::sparse_attn(q_d, ks_d, vs_d, nullptr, nk_base, n_rows, heads, kDim, 1.0f / 16.0f, batch_d, nullptr,
                             row_stride);
        if (cuda_ok("sparse_attn strided batch")) {
            std::vector<float> ref(q.size()), batch(q.size());
            check(cudaMemcpy(ref.data(), ref_d, ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(batch.data(), batch_d, batch.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "download strided BF16 attention");
            check(std::memcmp(ref.data(), batch.data(), ref.size() * sizeof(float)) == 0,
                  "strided BF16 sparse attention is bitwise equal to single-row calls");
        }
        cudaFree(ks_d); cudaFree(vs_d); cudaFree(ids_d); cudaFree(q_d); cudaFree(ref_d); cudaFree(batch_d);
        cudaFreeHost(kh_host); cudaFreeHost(vh_host);
    }

    // 5. Split KV streaming: store rows across a VRAM prefix and a mapped host tail, gather both back, and
    //    stage the prefix into VRAM.  The bytes must match the all-VRAM store of the same source rows.
    {
        constexpr int kPrefix = 512, kTail = 1536, kRows = kPrefix + kTail, kDim = 256;
        std::vector<float> k_src((size_t) kRows * kDim), v_src((size_t) kRows * kDim);
        for (int r = 0; r < kRows; ++r)
            for (int d = 0; d < kDim; ++d) {
                k_src[(size_t) r * kDim + d] = std::sin((float) (r * 131 + d) * 0.0031f);
                v_src[(size_t) r * kDim + d] = std::cos((float) (r * 257 + d) * 0.0017f);
            }
        float *kf = nullptr, *vf = nullptr;
        uint16_t *full_k = nullptr, *full_v = nullptr, *dev_k = nullptr, *dev_v = nullptr;
        void *hk_host = nullptr, *vk_host = nullptr, *hk_dev = nullptr, *vk_dev = nullptr;
        uint16_t *scratch_k = nullptr, *scratch_v = nullptr, *stage_k = nullptr, *stage_v = nullptr;
        const bool mapped =
            mapped_alloc((size_t) kTail * kDim * sizeof(uint16_t), &hk_host, &hk_dev) &&
            mapped_alloc((size_t) kTail * kDim * sizeof(uint16_t), &vk_host, &vk_dev);
        check(mapped, "split KV mapped host tail allocations");
        if (!mapped) return 1;
        check(cudaMalloc(&kf, k_src.size() * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&vf, v_src.size() * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&full_k, (size_t) kRows * kDim * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&full_v, (size_t) kRows * kDim * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&dev_k, (size_t) kPrefix * kDim * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&dev_v, (size_t) kPrefix * kDim * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&scratch_k, (size_t) kRows * kDim * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&scratch_v, (size_t) kRows * kDim * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&stage_k, (size_t) kRows * kDim * sizeof(uint16_t)) == cudaSuccess &&
                  cudaMalloc(&stage_v, (size_t) kRows * kDim * sizeof(uint16_t)) == cudaSuccess,
              "split KV allocations");
        check(cudaMemcpy(kf, k_src.data(), k_src.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(vf, v_src.data(), v_src.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
              "split KV source upload");
        cudaStream_t split_stream = nullptr;
        check(cudaStreamCreateWithFlags(&split_stream, cudaStreamNonBlocking) == cudaSuccess, "split KV stream");
        kernels::store_sparse_kv_rows(full_k, full_v, 0, kf, vf, kDim, kRows, split_stream);
        kernels::store_sparse_kv_rows(dev_k, dev_v, 0, kf, vf, kDim, kPrefix, split_stream);
        kernels::store_sparse_kv_rows(static_cast<uint16_t*>(hk_dev), static_cast<uint16_t*>(vk_dev), 0,
                                      kf + (size_t) kPrefix * kDim, vf + (size_t) kPrefix * kDim, kDim, kTail,
                                      split_stream);
        kernels::gather_kv_rows_bf16_split(dev_k, dev_v, static_cast<const uint16_t*>(hk_dev),
                                           static_cast<const uint16_t*>(vk_dev), kPrefix, nullptr, kRows, scratch_k,
                                           scratch_v, split_stream);
        check(cudaMemcpyAsync(stage_k, dev_k, (size_t) kPrefix * kDim * sizeof(uint16_t),
                              cudaMemcpyDeviceToDevice, split_stream) == cudaSuccess &&
                  cudaMemcpyAsync(stage_v, dev_v, (size_t) kPrefix * kDim * sizeof(uint16_t),
                                  cudaMemcpyDeviceToDevice, split_stream) == cudaSuccess &&
                  cudaMemcpyAsync(stage_k + (size_t) kPrefix * kDim, hk_dev,
                                  (size_t) kTail * kDim * sizeof(uint16_t), cudaMemcpyDefault, split_stream) ==
                      cudaSuccess &&
                  cudaMemcpyAsync(stage_v + (size_t) kPrefix * kDim, vk_dev,
                                  (size_t) kTail * kDim * sizeof(uint16_t), cudaMemcpyDefault, split_stream) ==
                      cudaSuccess,
              "split KV staging copies");
        check(cudaStreamSynchronize(split_stream) == cudaSuccess, "split KV stream sync");
        cudaStreamDestroy(split_stream);
        if (cuda_ok("split KV store/gather/stage")) {
            std::vector<uint16_t> fk((size_t) kRows * kDim), fv((size_t) kRows * kDim);
            std::vector<uint16_t> gk((size_t) kRows * kDim), gv((size_t) kRows * kDim);
            std::vector<uint16_t> sk((size_t) kRows * kDim), sv((size_t) kRows * kDim);
            check(cudaMemcpy(fk.data(), full_k, fk.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(fv.data(), full_v, fv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(gk.data(), scratch_k, gk.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) ==
                          cudaSuccess &&
                      cudaMemcpy(gv.data(), scratch_v, gv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) ==
                          cudaSuccess &&
                      cudaMemcpy(sk.data(), stage_k, sk.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) ==
                          cudaSuccess &&
                      cudaMemcpy(sv.data(), stage_v, sv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) ==
                          cudaSuccess,
                  "split KV download");
            check(std::memcmp(fk.data(), gk.data(), fk.size() * sizeof(uint16_t)) == 0 &&
                      std::memcmp(fv.data(), gv.data(), fv.size() * sizeof(uint16_t)) == 0,
                  "split gather equals the all-VRAM store byte for byte");
            check(std::memcmp(fk.data(), sk.data(), fk.size() * sizeof(uint16_t)) == 0 &&
                      std::memcmp(fv.data(), sv.data(), fv.size() * sizeof(uint16_t)) == 0,
                  "split staging equals the all-VRAM store byte for byte");
        }
        cudaFree(kf); cudaFree(vf); cudaFree(full_k); cudaFree(full_v); cudaFree(dev_k); cudaFree(dev_v);
        cudaFree(scratch_k); cudaFree(scratch_v); cudaFree(stage_k); cudaFree(stage_v);
        cudaFreeHost(hk_host); cudaFreeHost(vk_host);
    }

    // 6. BF16 recent-window ring: tagged ring rows come from VRAM, evicted rows from the host tail.
    {
        constexpr int prefix = 4, ring = 64, stored = 100, dim = 256, total = prefix + stored;
        float *kf = nullptr, *vf = nullptr;
        uint16_t *full_k = nullptr, *full_v = nullptr, *dev_k = nullptr, *dev_v = nullptr;
        uint16_t *host_k = nullptr, *host_v = nullptr, *sk = nullptr, *sv = nullptr;
        int32_t* tags = nullptr;
        int32_t* ids = nullptr;
        std::vector<float> kh((size_t) total * dim), vh((size_t) total * dim);
        for (int r = 0; r < total; ++r)
            for (int d = 0; d < dim; ++d) {
                kh[(size_t) r * dim + d] = std::sin((float) (r * 19 + d) * 0.029f) * (0.01f * (r % 5 + 1));
                vh[(size_t) r * dim + d] = std::cos((float) (r * 23 + d) * 0.023f) * (0.1f * (r % 7 + 1));
            }
        check(cudaMalloc(&kf, kh.size() * 4) == cudaSuccess && cudaMalloc(&vf, vh.size() * 4) == cudaSuccess &&
                  cudaMalloc(&full_k, (size_t) total * dim * 2) == cudaSuccess &&
                  cudaMalloc(&full_v, (size_t) total * dim * 2) == cudaSuccess &&
                  cudaMalloc(&dev_k, (size_t) (prefix + ring) * dim * 2) == cudaSuccess &&
                  cudaMalloc(&dev_v, (size_t) (prefix + ring) * dim * 2) == cudaSuccess &&
                  cudaMalloc(&host_k, (size_t) stored * dim * 2) == cudaSuccess &&
                  cudaMalloc(&host_v, (size_t) stored * dim * 2) == cudaSuccess &&
                  cudaMalloc(&sk, (size_t) total * dim * 2) == cudaSuccess &&
                  cudaMalloc(&sv, (size_t) total * dim * 2) == cudaSuccess &&
                  cudaMalloc(&tags, (size_t) ring * 4) == cudaSuccess &&
                  cudaMalloc(&ids, (size_t) 2048 * 4) == cudaSuccess,
              "BF16 ring allocations");
        check(cudaMemcpy(kf, kh.data(), kh.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(vf, vh.data(), vh.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemset(tags, 0xFF, (size_t) ring * 4) == cudaSuccess,
              "BF16 ring inputs");
        kernels::store_sparse_kv_rows(full_k, full_v, 0, kf, vf, dim, total, nullptr);
        kernels::store_sparse_kv_rows(dev_k, dev_v, 0, kf, vf, dim, prefix, nullptr);
        kernels::store_sparse_kv_rows(host_k, host_v, 0, kf + (size_t) prefix * dim, vf + (size_t) prefix * dim,
                                      dim, stored, nullptr);
        const int ring_start = prefix + stored - ring;
        const int slot0 = ring_start & (ring - 1);
        const int first_chunk = std::min(ring, ring - slot0);
        kernels::store_sparse_kv_rows(dev_k + (size_t) prefix * dim, dev_v + (size_t) prefix * dim, slot0,
                                      kf + (size_t) ring_start * dim, vf + (size_t) ring_start * dim, dim, first_chunk,
                                      nullptr);
        kernels::store_sparse_kv_rows(dev_k + (size_t) prefix * dim, dev_v + (size_t) prefix * dim, 0,
                                      kf + (size_t) (ring_start + first_chunk) * dim,
                                      vf + (size_t) (ring_start + first_chunk) * dim, dim, ring - first_chunk, nullptr);
        kernels::kv_ring_tag_rows(tags, ring - 1, ring_start, ring, nullptr);
        std::vector<int32_t> idh(2048, 0);
        idh[0] = 0;
        idh[1] = prefix + 5;
        idh[2] = prefix + 77;
        check(cudaMemcpy(ids, idh.data(), idh.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess, "BF16 ring ids");
        kernels::gather_kv_rows_bf16_split_batch_ring(dev_k, dev_v, host_k, host_v, prefix, ring, tags, ids, 3, 1,
                                                      sk, sv, 2048 * dim, nullptr);
        if (cuda_ok("BF16 ring gather")) {
            std::vector<uint16_t> fk((size_t) total * dim), fv((size_t) total * dim), gk((size_t) 3 * dim),
                gv((size_t) 3 * dim);
            check(cudaMemcpy(fk.data(), full_k, fk.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(fv.data(), full_v, fv.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(gk.data(), sk, gk.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(gv.data(), sv, gv.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess,
                  "BF16 ring readback");
            bool ok = true;
            for (int i = 0; i < 3; ++i) {
                const int cell = idh[(size_t) i];
                ok = ok && std::memcmp(gk.data() + (size_t) i * dim, fk.data() + (size_t) cell * dim,
                                       dim * 2) == 0 &&
                     std::memcmp(gv.data() + (size_t) i * dim, fv.data() + (size_t) cell * dim, dim * 2) == 0;
            }
            check(ok, "BF16 ring gather matches all-VRAM rows");
            constexpr int pos = total - 17, stale = 60, hit = 67;
            const size_t bytes = (size_t) dim * sizeof(uint16_t);
            const size_t bad = (prefix + (stale & (ring - 1))) * dim;
            const size_t cold = (hit - prefix) * dim;
            check(cudaMemset(tags + (stale & (ring - 1)), 0xff, sizeof(int32_t)) == cudaSuccess &&
                      cudaMemset(dev_k + bad, 0, bytes) == cudaSuccess && cudaMemset(dev_v + bad, 0, bytes) == cudaSuccess &&
                      cudaMemset(host_k + cold, 0, bytes) == cudaSuccess && cudaMemset(host_v + cold, 0, bytes) == cudaSuccess &&
                      cudaMemset(sk, 0, total * bytes) == cudaSuccess && cudaMemset(sv, 0, total * bytes) == cudaSuccess,
                  "poison stale VRAM and valid-tag host row");
            kernels::stage_kv_bf16_recent(dev_k, dev_v, host_k, host_v, prefix, ring, tags, ring_start, pos,
                                          sk, sv, nullptr);
            kernels::store_sparse_kv_rows(sk, sv, pos, kf + pos * dim, vf + pos * dim, dim, total - pos, nullptr);
            gk.resize(fk.size());
            gv.resize(fv.size());
            std::fill_n(fk.begin(), ring_start * dim, 0);
            std::fill_n(fv.begin(), ring_start * dim, 0);
            check(cudaMemcpy(gk.data(), sk, total * bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(gv.data(), sv, total * bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      gk == fk && gv == fv, "BF16 prompt staging preserves prefix and handles wrap, misses and new rows");
        }
        cudaFree(kf); cudaFree(vf); cudaFree(full_k); cudaFree(full_v); cudaFree(dev_k); cudaFree(dev_v);
        cudaFree(host_k); cudaFree(host_v); cudaFree(sk); cudaFree(sv); cudaFree(tags); cudaFree(ids);
    }

    // 7. Fused BF16 streamed-KV row store matches the staged store_target_kv_bf16_into sequence for T=1..8
    //    across resident, ring and host-tail boundaries and multiple sparse layers.
    {
        constexpr int kLayers = 8, kMaxT = 8;
        float *k_dev = nullptr, *v_dev = nullptr;
        bool src_ok = cudaMalloc(&k_dev, (size_t) kLayers * kMaxT * 256 * sizeof(float)) == cudaSuccess &&
                      cudaMalloc(&v_dev, (size_t) kLayers * kMaxT * 256 * sizeof(float)) == cudaSuccess;
        check(src_ok, "allocate BF16 fused ring parity sources");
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
            check(cudaMemcpy(k_dev, kh.data(), kh.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(v_dev, vh.data(), vh.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                  "upload BF16 fused ring sources");
            auto run_case = [&](int res, int ring, int total, const std::vector<int>& positions) {
                const int tail = total - res;
                const int dev_cells = res + ring;
                std::vector<uint16_t*> dn_k(kLayers, nullptr), dn_v(kLayers, nullptr);
                std::vector<uint16_t*> dr_k(kLayers, nullptr), dr_v(kLayers, nullptr);
                std::vector<void*> hn_kh(kLayers, nullptr), hn_kd(kLayers, nullptr);
                std::vector<void*> hn_vh(kLayers, nullptr), hn_vd(kLayers, nullptr);
                std::vector<void*> hr_kh(kLayers, nullptr), hr_kd(kLayers, nullptr);
                std::vector<void*> hr_vh(kLayers, nullptr), hr_vd(kLayers, nullptr);
                std::vector<int32_t*> tn(kLayers, nullptr), tr(kLayers, nullptr);
                bool alloc_ok = true;
                for (int l = 0; l < kLayers; ++l) {
                    alloc_ok = alloc_ok &&
                               cudaMalloc(&dn_k[l], (size_t) dev_cells * 256 * sizeof(uint16_t)) == cudaSuccess &&
                               cudaMalloc(&dn_v[l], (size_t) dev_cells * 256 * sizeof(uint16_t)) == cudaSuccess &&
                               cudaMalloc(&dr_k[l], (size_t) dev_cells * 256 * sizeof(uint16_t)) == cudaSuccess &&
                               cudaMalloc(&dr_v[l], (size_t) dev_cells * 256 * sizeof(uint16_t)) == cudaSuccess &&
                               cudaMalloc(&tn[l], (size_t) std::max(ring, 1) * sizeof(int32_t)) == cudaSuccess &&
                               cudaMalloc(&tr[l], (size_t) std::max(ring, 1) * sizeof(int32_t)) == cudaSuccess;
                    if (tail > 0)
                        alloc_ok = alloc_ok &&
                                   mapped_alloc((size_t) tail * 256 * sizeof(uint16_t), &hn_kh[l], &hn_kd[l]) &&
                                   mapped_alloc((size_t) tail * 256 * sizeof(uint16_t), &hn_vh[l], &hn_vd[l]) &&
                                   mapped_alloc((size_t) tail * 256 * sizeof(uint16_t), &hr_kh[l], &hr_kd[l]) &&
                                   mapped_alloc((size_t) tail * 256 * sizeof(uint16_t), &hr_vh[l], &hr_vd[l]);
                }
                check(alloc_ok, "allocate BF16 fused ring parity buffers");
                bool ok = alloc_ok;
                if (alloc_ok) {
                    const size_t dev_bytes = (size_t) dev_cells * 256 * sizeof(uint16_t);
                    const size_t host_bytes = (size_t) tail * 256 * sizeof(uint16_t);
                    for (int pos : positions)
                        for (int T = 1; T <= kMaxT; ++T) {
                            if (pos + T > total) continue;
                            for (int l = 0; l < kLayers; ++l) {
                                ok = ok && cudaMemset(dn_k[l], 0, dev_bytes) == cudaSuccess &&
                                     cudaMemset(dn_v[l], 0, dev_bytes) == cudaSuccess &&
                                     cudaMemset(dr_k[l], 0, dev_bytes) == cudaSuccess &&
                                     cudaMemset(dr_v[l], 0, dev_bytes) == cudaSuccess;
                                if (ring > 0)
                                    ok = ok && cudaMemset(tn[l], 0xFF, (size_t) ring * 4) == cudaSuccess &&
                                         cudaMemset(tr[l], 0xFF, (size_t) ring * 4) == cudaSuccess;
                                if (tail > 0) {
                                    std::memset(hn_kh[l], 0, host_bytes);
                                    std::memset(hn_vh[l], 0, host_bytes);
                                    std::memset(hr_kh[l], 0, host_bytes);
                                    std::memset(hr_vh[l], 0, host_bytes);
                                }
                                const float* kl = k_dev + (size_t) l * kMaxT * 256;
                                const float* vl = v_dev + (size_t) l * kMaxT * 256;
                                store_target_kv_bf16_ref(
                                    dr_k[l], dr_v[l], static_cast<uint16_t*>(hr_kd[l]),
                                    static_cast<uint16_t*>(hr_vd[l]), res, ring, ring > 0 ? tr[l] : nullptr, pos,
                                    T, kl, vl);
                                ok = ok && kernels::store_sparse_kv_bf16_rows_ring(
                                               dn_k[l], dn_v[l], static_cast<uint16_t*>(hn_kd[l]),
                                               static_cast<uint16_t*>(hn_vd[l]), res, ring,
                                               ring > 0 ? tn[l] : nullptr, pos, T, kl, vl, nullptr);
                            }
                            ok = ok && cudaDeviceSynchronize() == cudaSuccess;
                            for (int l = 0; l < kLayers && ok; ++l) {
                                std::vector<uint16_t> ak(dev_cells * 256), bk(dev_cells * 256), av(dev_cells * 256),
                                    bv(dev_cells * 256);
                                ok = cudaMemcpy(ak.data(), dr_k[l], dev_bytes, cudaMemcpyDeviceToHost) ==
                                         cudaSuccess &&
                                     cudaMemcpy(bk.data(), dn_k[l], dev_bytes, cudaMemcpyDeviceToHost) ==
                                         cudaSuccess &&
                                     cudaMemcpy(av.data(), dr_v[l], dev_bytes, cudaMemcpyDeviceToHost) ==
                                         cudaSuccess &&
                                     cudaMemcpy(bv.data(), dn_v[l], dev_bytes, cudaMemcpyDeviceToHost) ==
                                         cudaSuccess &&
                                     std::memcmp(ak.data(), bk.data(), dev_bytes) == 0 &&
                                     std::memcmp(av.data(), bv.data(), dev_bytes) == 0;
                                if (tail > 0)
                                    ok = ok && std::memcmp(hr_kh[l], hn_kh[l], host_bytes) == 0 &&
                                         std::memcmp(hr_vh[l], hn_vh[l], host_bytes) == 0;
                                if (ring > 0) {
                                    std::vector<int32_t> ta(ring), tb(ring);
                                    ok = ok &&
                                         cudaMemcpy(ta.data(), tr[l], (size_t) ring * 4,
                                                    cudaMemcpyDeviceToHost) == cudaSuccess &&
                                         cudaMemcpy(tb.data(), tn[l], (size_t) ring * 4,
                                                    cudaMemcpyDeviceToHost) == cudaSuccess &&
                                         std::memcmp(ta.data(), tb.data(), (size_t) ring * 4) == 0;
                                }
                            }
                        }
                    char label[160];
                    std::snprintf(label, sizeof(label),
                                  "fused BF16 ring store matches staged sequence (res=%d ring=%d total=%d)", res,
                                  ring, total);
                    check(ok, label);
                }
                for (int l = 0; l < kLayers; ++l) {
                    cudaFree(dn_k[l]); cudaFree(dn_v[l]); cudaFree(dr_k[l]); cudaFree(dr_v[l]);
                    cudaFree(tn[l]); cudaFree(tr[l]);
                    if (hn_kh[l]) cudaFreeHost(hn_kh[l]);
                    if (hn_vh[l]) cudaFreeHost(hn_vh[l]);
                    if (hr_kh[l]) cudaFreeHost(hr_kh[l]);
                    if (hr_vh[l]) cudaFreeHost(hr_vh[l]);
                }
            };
            run_case(16, 8, 128, {0, 5, 12, 15, 16, 17, 20, 23, 24, 25, 30, 31, 32, 47, 48, 56, 60, 100, 118});
            run_case(16, 4, 64, {13, 16, 17, 20, 30, 48, 56});
            run_case(16, 0, 64, {0, 12, 15, 16, 17, 30, 56});
            run_case(64, 0, 64, {0, 15, 16, 30, 48, 56});
            run_case(0, 8, 64, {0, 3, 7, 8, 9, 20, 55});
        }
        // Refusals return false without launching.
        {
            uint16_t *dk = nullptr, *dv = nullptr, *hk = nullptr, *hv = nullptr;
            int32_t* tags = nullptr;
            float *k = nullptr, *v = nullptr;
            bool alloc_ok = cudaMalloc(&dk, 4 * 256 * 2) == cudaSuccess &&
                            cudaMalloc(&dv, 4 * 256 * 2) == cudaSuccess &&
                            cudaMalloc(&hk, 4 * 256 * 2) == cudaSuccess &&
                            cudaMalloc(&hv, 4 * 256 * 2) == cudaSuccess &&
                            cudaMalloc(&tags, 4 * sizeof(int32_t)) == cudaSuccess &&
                            cudaMalloc(&k, 256 * sizeof(float)) == cudaSuccess &&
                            cudaMalloc(&v, 256 * sizeof(float)) == cudaSuccess;
            check(alloc_ok, "allocate BF16 fused ring refusal buffers");
            if (alloc_ok) {
                check(!kernels::store_sparse_kv_bf16_rows_ring(dk, dv, hk, hv, 2, 3, tags, 1, 1, k, v, nullptr) &&
                          !kernels::store_sparse_kv_bf16_rows_ring(dk, dv, hk, hv, 2, 4, nullptr, 1, 1, k, v,
                                                                   nullptr) &&
                          !kernels::store_sparse_kv_bf16_rows_ring(dk, dv, hk, hv, 2, 4, tags, 1, 0, k, v, nullptr) &&
                          !kernels::store_sparse_kv_bf16_rows_ring(dk, dv, hk, hv, 2, 4, tags, -1, 1, k, v,
                                                                   nullptr) &&
                          !kernels::store_sparse_kv_bf16_rows_ring(dk, dv, nullptr, hv, 2, 4, tags, 3, 1, k, v,
                                                                   nullptr) &&
                          !kernels::store_sparse_kv_bf16_rows_ring(nullptr, dv, hk, hv, 2, 4, tags, 1, 1, k, v,
                                                                   nullptr) &&
                          !kernels::store_sparse_kv_bf16_rows_ring(dk, dv, hk, hv, 2, 4, tags, 1, 70000, k, v,
                                                                   nullptr),
                      "fused BF16 ring store refuses unsupported geometry");
            }
            cudaFree(dk); cudaFree(dv); cudaFree(hk); cudaFree(hv); cudaFree(tags); cudaFree(k); cudaFree(v);
        }
        cudaFree(k_dev); cudaFree(v_dev);
    }
    run_union_bf16_tests();

    if (failures) {
        std::printf("%d FAILURE(S)\n", failures);
        return 1;
    }
    std::printf("all host KV gather GPU checks passed\n");
    return 0;
}
