// tests/models/mistral5/host_kv_gpu_test.cpp - GPU parity of the streamed KV row gather and scratch attention.
// Run on the card: mistral5_host_kv_gpu_test.
#include "halo/models/mistral5/fp8_cache.hpp"
#include "halo/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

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
                  cudaMalloc(&sk, (size_t) 3 * dim * 2) == cudaSuccess &&
                  cudaMalloc(&sv, (size_t) 3 * dim * 2) == cudaSuccess &&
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
        }
        cudaFree(kf); cudaFree(vf); cudaFree(full_k); cudaFree(full_v); cudaFree(dev_k); cudaFree(dev_v);
        cudaFree(host_k); cudaFree(host_v); cudaFree(sk); cudaFree(sv); cudaFree(tags); cudaFree(ids);
    }

    if (failures) {
        std::printf("%d FAILURE(S)\n", failures);
        return 1;
    }
    std::printf("all host KV gather GPU checks passed\n");
    return 0;
}
