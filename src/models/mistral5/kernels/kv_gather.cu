// src/models/mistral5/kernels/kv_gather.cu - gather selected sparse KV rows from mapped host memory into VRAM.
#include "halo/models/mistral5/kernels.hpp"

#include "halo/log.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace halo::models::mistral5::kernels {
namespace {

constexpr int kKvDim = 256;
constexpr int kFp8RowBytes = 528;
constexpr int kGatherMax = 2048;
constexpr int kRowsPerBlock = 8;
constexpr int kThreads = kRowsPerBlock * 32;

inline void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        halo::log::error("halo mistral5", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

__global__ void __launch_bounds__(kThreads) gather_bf16_kernel(
    const uint16_t* __restrict__ k_cache, const uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ ids, int n, uint16_t* __restrict__ k_out, uint16_t* __restrict__ v_out) {
    const int lane = (int) threadIdx.x & 31;
    const int row = (int) blockIdx.x * kRowsPerBlock + (int) (threadIdx.x >> 5);
    if (row >= n) return;
    const int src = ids ? __ldg(ids + row) : row;
    const uint4* ks = reinterpret_cast<const uint4*>(k_cache + (size_t) src * kKvDim);
    const uint4* vs = reinterpret_cast<const uint4*>(v_cache + (size_t) src * kKvDim);
    uint4* kd = reinterpret_cast<uint4*>(k_out + (size_t) row * kKvDim);
    uint4* vd = reinterpret_cast<uint4*>(v_out + (size_t) row * kKvDim);
    kd[lane] = ks[lane];
    vd[lane] = vs[lane];
}

__global__ void __launch_bounds__(kThreads) gather_bf16_batch_kernel(
    const uint16_t* __restrict__ k_cache, const uint16_t* __restrict__ v_cache, const int32_t* __restrict__ ids,
    int nk_base, int n_rows, uint16_t* __restrict__ k_out, uint16_t* __restrict__ v_out, int64_t row_stride) {
    const int row_id = (int) blockIdx.y;
    const int s = (int) blockIdx.x * kRowsPerBlock + (int) (threadIdx.x >> 5);
    const int nk = min(nk_base + row_id, 2048);
    if (row_id >= n_rows || s >= nk) return;
    const int lane = (int) threadIdx.x & 31;
    const int src_cell = ids ? __ldg(ids + (size_t) row_id * 2048 + (size_t) s) : s;
    const uint4* ks = reinterpret_cast<const uint4*>(k_cache + (size_t) src_cell * kKvDim);
    const uint4* vs = reinterpret_cast<const uint4*>(v_cache + (size_t) src_cell * kKvDim);
    uint4* kd = reinterpret_cast<uint4*>(k_out + (size_t) row_id * (size_t) row_stride + (size_t) s * kKvDim);
    uint4* vd = reinterpret_cast<uint4*>(v_out + (size_t) row_id * (size_t) row_stride + (size_t) s * kKvDim);
    kd[lane] = ks[lane];
    vd[lane] = vs[lane];
}

__global__ void __launch_bounds__(kThreads) gather_fp8_kernel(const uint8_t* __restrict__ cache,
                                                             const int32_t* __restrict__ ids, int n,
                                                             uint8_t* __restrict__ out) {
    const int lane = (int) threadIdx.x & 31;
    const int row = (int) blockIdx.x * kRowsPerBlock + (int) (threadIdx.x >> 5);
    if (row >= n) return;
    const int src = ids ? __ldg(ids + row) : row;
    const uint4* s = reinterpret_cast<const uint4*>(cache + (size_t) src * kFp8RowBytes);
    uint4* d = reinterpret_cast<uint4*>(out + (size_t) row * kFp8RowBytes);
    d[lane] = s[lane];
    if (lane == 0) d[32] = s[32];
}

__global__ void __launch_bounds__(kThreads) gather_fp8_batch_kernel(
    const uint8_t* __restrict__ cache, const int32_t* __restrict__ ids, int nk_base, int n_rows,
    uint8_t* __restrict__ out, int64_t row_stride) {
    const int row_id = (int) blockIdx.y;
    const int s = (int) blockIdx.x * kRowsPerBlock + (int) (threadIdx.x >> 5);
    const int nk = min(nk_base + row_id, 2048);
    if (row_id >= n_rows || s >= nk) return;
    const int lane = (int) threadIdx.x & 31;
    const int src_cell = __ldg(ids + (size_t) row_id * 2048 + (size_t) s);
    const uint4* src = reinterpret_cast<const uint4*>(cache + (size_t) src_cell * kFp8RowBytes);
    uint4* dst = reinterpret_cast<uint4*>(out + (size_t) row_id * (size_t) row_stride +
                                          (size_t) s * kFp8RowBytes);
    dst[lane] = src[lane];
    if (lane == 0) dst[32] = src[32];
}

__global__ void __launch_bounds__(kThreads) gather_bf16_split_kernel(
    const uint16_t* __restrict__ dev_k, const uint16_t* __restrict__ dev_v,
    const uint16_t* __restrict__ host_k, const uint16_t* __restrict__ host_v, int prefix,
    const int32_t* __restrict__ ids, int n, uint16_t* __restrict__ k_out, uint16_t* __restrict__ v_out) {
    const int lane = (int) threadIdx.x & 31;
    const int row = (int) blockIdx.x * kRowsPerBlock + (int) (threadIdx.x >> 5);
    if (row >= n) return;
    const int src = ids ? __ldg(ids + row) : row;
    const bool on_dev = src < prefix;
    const int at = on_dev ? src : src - prefix;
    const uint4* ks = reinterpret_cast<const uint4*>((on_dev ? dev_k : host_k) + (size_t) at * kKvDim);
    const uint4* vs = reinterpret_cast<const uint4*>((on_dev ? dev_v : host_v) + (size_t) at * kKvDim);
    uint4* kd = reinterpret_cast<uint4*>(k_out + (size_t) row * kKvDim);
    uint4* vd = reinterpret_cast<uint4*>(v_out + (size_t) row * kKvDim);
    kd[lane] = ks[lane];
    vd[lane] = vs[lane];
}

__global__ void __launch_bounds__(kThreads) gather_bf16_split_batch_kernel(
    const uint16_t* __restrict__ dev_k, const uint16_t* __restrict__ dev_v,
    const uint16_t* __restrict__ host_k, const uint16_t* __restrict__ host_v, int prefix,
    const int32_t* __restrict__ ids, int nk_base, int n_rows, uint16_t* __restrict__ k_out,
    uint16_t* __restrict__ v_out, int64_t row_stride) {
    const int row_id = (int) blockIdx.y;
    const int s = (int) blockIdx.x * kRowsPerBlock + (int) (threadIdx.x >> 5);
    const int nk = min(nk_base + row_id, 2048);
    if (row_id >= n_rows || s >= nk) return;
    const int lane = (int) threadIdx.x & 31;
    const int src_cell = ids ? __ldg(ids + (size_t) row_id * 2048 + (size_t) s) : s;
    const bool on_dev = src_cell < prefix;
    const int at = on_dev ? src_cell : src_cell - prefix;
    const uint4* ks = reinterpret_cast<const uint4*>((on_dev ? dev_k : host_k) + (size_t) at * kKvDim);
    const uint4* vs = reinterpret_cast<const uint4*>((on_dev ? dev_v : host_v) + (size_t) at * kKvDim);
    uint4* kd = reinterpret_cast<uint4*>(k_out + (size_t) row_id * (size_t) row_stride + (size_t) s * kKvDim);
    uint4* vd = reinterpret_cast<uint4*>(v_out + (size_t) row_id * (size_t) row_stride + (size_t) s * kKvDim);
    kd[lane] = ks[lane];
    vd[lane] = vs[lane];
}

__global__ void __launch_bounds__(kThreads) gather_fp8_split_kernel(
    const uint8_t* __restrict__ dev_rows, const uint8_t* __restrict__ host_rows, int prefix,
    const int32_t* __restrict__ ids, int n, uint8_t* __restrict__ out) {
    const int lane = (int) threadIdx.x & 31;
    const int row = (int) blockIdx.x * kRowsPerBlock + (int) (threadIdx.x >> 5);
    if (row >= n) return;
    const int src = ids ? __ldg(ids + row) : row;
    const bool on_dev = src < prefix;
    const int at = on_dev ? src : src - prefix;
    const uint4* s = reinterpret_cast<const uint4*>((on_dev ? dev_rows : host_rows) + (size_t) at * kFp8RowBytes);
    uint4* d = reinterpret_cast<uint4*>(out + (size_t) row * kFp8RowBytes);
    d[lane] = s[lane];
    if (lane == 0) d[32] = s[32];
}

__global__ void __launch_bounds__(kThreads) gather_fp8_split_batch_kernel(
    const uint8_t* __restrict__ dev_rows, const uint8_t* __restrict__ host_rows, int prefix,
    const int32_t* __restrict__ ids, int nk_base, int n_rows, uint8_t* __restrict__ out, int64_t row_stride) {
    const int row_id = (int) blockIdx.y;
    const int s = (int) blockIdx.x * kRowsPerBlock + (int) (threadIdx.x >> 5);
    const int nk = min(nk_base + row_id, 2048);
    if (row_id >= n_rows || s >= nk) return;
    const int lane = (int) threadIdx.x & 31;
    const int src_cell = ids ? __ldg(ids + (size_t) row_id * 2048 + (size_t) s) : s;
    const bool on_dev = src_cell < prefix;
    const int at = on_dev ? src_cell : src_cell - prefix;
    const uint4* src = reinterpret_cast<const uint4*>((on_dev ? dev_rows : host_rows) + (size_t) at * kFp8RowBytes);
    uint4* dst = reinterpret_cast<uint4*>(out + (size_t) row_id * (size_t) row_stride +
                                          (size_t) s * kFp8RowBytes);
    dst[lane] = src[lane];
    if (lane == 0) dst[32] = src[32];
}

__global__ void __launch_bounds__(kThreads) gather_bf16_split_batch_ring_kernel(
    const uint16_t* __restrict__ dev_k, const uint16_t* __restrict__ dev_v,
    const uint16_t* __restrict__ host_k, const uint16_t* __restrict__ host_v, int prefix, int ring_cells,
    const int32_t* __restrict__ ring_tags, const int32_t* __restrict__ ids, int nk_base, int n_rows,
    uint16_t* __restrict__ k_out, uint16_t* __restrict__ v_out, int64_t row_stride) {
    const int row_id = (int) blockIdx.y;
    const int s = (int) blockIdx.x * kRowsPerBlock + (int) (threadIdx.x >> 5);
    const int nk = min(nk_base + row_id, 2048);
    if (row_id >= n_rows || s >= nk) return;
    const int lane = (int) threadIdx.x & 31;
    const int src_cell = ids ? __ldg(ids + (size_t) row_id * 2048 + (size_t) s) : s;
    const uint16_t* kbase;
    const uint16_t* vbase;
    int at;
    if (src_cell < prefix) {
        kbase = dev_k;
        vbase = dev_v;
        at = src_cell;
    } else if (ring_cells > 0 && __ldg(ring_tags + (src_cell & (ring_cells - 1))) == src_cell) {
        kbase = dev_k;
        vbase = dev_v;
        at = prefix + (src_cell & (ring_cells - 1));
    } else {
        kbase = host_k;
        vbase = host_v;
        at = src_cell - prefix;
    }
    const uint4* ks = reinterpret_cast<const uint4*>(kbase + (size_t) at * kKvDim);
    const uint4* vs = reinterpret_cast<const uint4*>(vbase + (size_t) at * kKvDim);
    uint4* kd = reinterpret_cast<uint4*>(k_out + (size_t) row_id * (size_t) row_stride + (size_t) s * kKvDim);
    uint4* vd = reinterpret_cast<uint4*>(v_out + (size_t) row_id * (size_t) row_stride + (size_t) s * kKvDim);
    kd[lane] = ks[lane];
    vd[lane] = vs[lane];
}

__global__ void __launch_bounds__(kThreads) gather_fp8_split_batch_ring_kernel(
    const uint8_t* __restrict__ dev_rows, const uint8_t* __restrict__ host_rows, int prefix, int ring_cells,
    const int32_t* __restrict__ ring_tags, const int32_t* __restrict__ ids, int nk_base, int n_rows,
    uint8_t* __restrict__ out, int64_t row_stride) {
    const int row_id = (int) blockIdx.y;
    const int s = (int) blockIdx.x * kRowsPerBlock + (int) (threadIdx.x >> 5);
    const int nk = min(nk_base + row_id, 2048);
    if (row_id >= n_rows || s >= nk) return;
    const int lane = (int) threadIdx.x & 31;
    const int src_cell = ids ? __ldg(ids + (size_t) row_id * 2048 + (size_t) s) : s;
    const uint8_t* src;
    if (src_cell < prefix) {
        src = dev_rows + (size_t) src_cell * kFp8RowBytes;
    } else if (ring_cells > 0 && __ldg(ring_tags + (src_cell & (ring_cells - 1))) == src_cell) {
        src = dev_rows + (size_t) (prefix + (src_cell & (ring_cells - 1))) * kFp8RowBytes;
    } else {
        src = host_rows + (size_t) (src_cell - prefix) * kFp8RowBytes;
    }
    const uint4* sp = reinterpret_cast<const uint4*>(src);
    uint4* dst = reinterpret_cast<uint4*>(out + (size_t) row_id * (size_t) row_stride +
                                          (size_t) s * kFp8RowBytes);
    dst[lane] = sp[lane];
    if (lane == 0) dst[32] = sp[32];
}

__global__ void kv_ring_tag_rows_kernel(int32_t* __restrict__ tags, int ring_mask, int64_t pos, int rows) {
    for (int t = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x; t < rows; t += (int) gridDim.x * (int) blockDim.x)
        tags[(pos + t) & ring_mask] = (int32_t) (pos + t);
}

}  // namespace

void gather_kv_rows_bf16(const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* ids, int n,
                         uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    if (n <= 0) return;
    if (n > kGatherMax || !k_cache || !v_cache || !k_scratch || !v_scratch) {
        halo::log::error("halo mistral5", "gather_kv_rows_bf16: bad geometry n=%d", n);
        std::abort();
    }
    const unsigned blocks = (unsigned) ((n + kRowsPerBlock - 1) / kRowsPerBlock);
    gather_bf16_kernel<<<blocks, kThreads, 0, (cudaStream_t) stream>>>(k_cache, v_cache, ids, n, k_scratch, v_scratch);
    check("gather_kv_rows_bf16");
}

void gather_kv_rows_bf16_batch(const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* ids, int nk_base,
                               int n_rows, uint16_t* k_scratch, uint16_t* v_scratch, int64_t row_stride, void* stream) {
    if (nk_base <= 0 || nk_base > 2048 || n_rows <= 0 || n_rows > 65535 || row_stride < 2048 * kKvDim ||
        !k_cache || !v_cache || !k_scratch || !v_scratch) {
        halo::log::error("halo mistral5", "gather_kv_rows_bf16_batch: bad geometry base=%d rows=%d", nk_base, n_rows);
        std::abort();
    }
    const int max_nk = std::min(2048, nk_base + n_rows - 1);
    const unsigned blocks = (unsigned) ((max_nk + kRowsPerBlock - 1) / kRowsPerBlock);
    gather_bf16_batch_kernel<<<dim3(blocks, (unsigned) n_rows), kThreads, 0, (cudaStream_t) stream>>>(
        k_cache, v_cache, ids, nk_base, n_rows, k_scratch, v_scratch, row_stride);
    check("gather_kv_rows_bf16_batch");
}

void gather_kv_rows_fp8(const uint8_t* cache_rows, const int32_t* ids, int n, uint8_t* scratch, void* stream) {
    if (n <= 0) return;
    if (n > kGatherMax || !cache_rows || !scratch) {
        halo::log::error("halo mistral5", "gather_kv_rows_fp8: bad geometry n=%d", n);
        std::abort();
    }
    const unsigned blocks = (unsigned) ((n + kRowsPerBlock - 1) / kRowsPerBlock);
    gather_fp8_kernel<<<blocks, kThreads, 0, (cudaStream_t) stream>>>(cache_rows, ids, n, scratch);
    check("gather_kv_rows_fp8");
}

void gather_kv_rows_fp8_batch(const uint8_t* cache_rows, const int32_t* ids, int nk_base, int n_rows, uint8_t* scratch,
                              int64_t row_stride, void* stream) {
    if (nk_base <= 0 || nk_base > 2048 || n_rows <= 0 || n_rows > 65535 || row_stride < 2048 * kFp8RowBytes ||
        !cache_rows || !ids || !scratch) {
        halo::log::error("halo mistral5", "gather_kv_rows_fp8_batch: bad geometry base=%d rows=%d", nk_base, n_rows);
        std::abort();
    }
    const int max_nk = std::min(2048, nk_base + n_rows - 1);
    const unsigned blocks = (unsigned) ((max_nk + kRowsPerBlock - 1) / kRowsPerBlock);
    gather_fp8_batch_kernel<<<dim3(blocks, (unsigned) n_rows), kThreads, 0, (cudaStream_t) stream>>>(
        cache_rows, ids, nk_base, n_rows, scratch, row_stride);
    check("gather_kv_rows_fp8_batch");
}

void gather_kv_rows_bf16_split(const uint16_t* dev_k, const uint16_t* dev_v, const uint16_t* host_k,
                               const uint16_t* host_v, int prefix, const int32_t* ids, int n,
                               uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    if (n <= 0) return;
    if (n > kGatherMax || prefix < 0 || !dev_k || !dev_v || !host_k || !host_v || !k_scratch || !v_scratch) {
        halo::log::error("halo mistral5", "gather_kv_rows_bf16_split: bad geometry n=%d prefix=%d", n, prefix);
        std::abort();
    }
    const unsigned blocks = (unsigned) ((n + kRowsPerBlock - 1) / kRowsPerBlock);
    gather_bf16_split_kernel<<<blocks, kThreads, 0, (cudaStream_t) stream>>>(
        dev_k, dev_v, host_k, host_v, prefix, ids, n, k_scratch, v_scratch);
    check("gather_kv_rows_bf16_split");
}

void gather_kv_rows_bf16_split_batch(const uint16_t* dev_k, const uint16_t* dev_v, const uint16_t* host_k,
                                     const uint16_t* host_v, int prefix, const int32_t* ids, int nk_base, int n_rows,
                                     uint16_t* k_scratch, uint16_t* v_scratch, int64_t row_stride, void* stream) {
    if (nk_base <= 0 || nk_base > 2048 || n_rows <= 0 || n_rows > 65535 || row_stride < 2048 * kKvDim ||
        prefix < 0 || !dev_k || !dev_v || !host_k || !host_v || !k_scratch || !v_scratch) {
        halo::log::error("halo mistral5", "gather_kv_rows_bf16_split_batch: bad geometry base=%d rows=%d prefix=%d",
                         nk_base, n_rows, prefix);
        std::abort();
    }
    const int max_nk = std::min(2048, nk_base + n_rows - 1);
    const unsigned blocks = (unsigned) ((max_nk + kRowsPerBlock - 1) / kRowsPerBlock);
    gather_bf16_split_batch_kernel<<<dim3(blocks, (unsigned) n_rows), kThreads, 0, (cudaStream_t) stream>>>(
        dev_k, dev_v, host_k, host_v, prefix, ids, nk_base, n_rows, k_scratch, v_scratch, row_stride);
    check("gather_kv_rows_bf16_split_batch");
}

void gather_kv_rows_fp8_split(const uint8_t* dev_rows, const uint8_t* host_rows, int prefix, const int32_t* ids,
                              int n, uint8_t* scratch, void* stream) {
    if (n <= 0) return;
    if (n > kGatherMax || prefix < 0 || !dev_rows || !host_rows || !scratch) {
        halo::log::error("halo mistral5", "gather_kv_rows_fp8_split: bad geometry n=%d prefix=%d", n, prefix);
        std::abort();
    }
    const unsigned blocks = (unsigned) ((n + kRowsPerBlock - 1) / kRowsPerBlock);
    gather_fp8_split_kernel<<<blocks, kThreads, 0, (cudaStream_t) stream>>>(
        dev_rows, host_rows, prefix, ids, n, scratch);
    check("gather_kv_rows_fp8_split");
}

void gather_kv_rows_fp8_split_batch(const uint8_t* dev_rows, const uint8_t* host_rows, int prefix,
                                    const int32_t* ids, int nk_base, int n_rows, uint8_t* scratch,
                                    int64_t row_stride, void* stream) {
    if (nk_base <= 0 || nk_base > 2048 || n_rows <= 0 || n_rows > 65535 || row_stride < 2048 * kFp8RowBytes ||
        prefix < 0 || !dev_rows || !host_rows || !ids || !scratch) {
        halo::log::error("halo mistral5", "gather_kv_rows_fp8_split_batch: bad geometry base=%d rows=%d prefix=%d",
                         nk_base, n_rows, prefix);
        std::abort();
    }
    const int max_nk = std::min(2048, nk_base + n_rows - 1);
    const unsigned blocks = (unsigned) ((max_nk + kRowsPerBlock - 1) / kRowsPerBlock);
    gather_fp8_split_batch_kernel<<<dim3(blocks, (unsigned) n_rows), kThreads, 0, (cudaStream_t) stream>>>(
        dev_rows, host_rows, prefix, ids, nk_base, n_rows, scratch, row_stride);
    check("gather_kv_rows_fp8_split_batch");
}

void gather_kv_rows_bf16_split_batch_ring(const uint16_t* dev_k, const uint16_t* dev_v, const uint16_t* host_k,
                                          const uint16_t* host_v, int prefix, int ring_cells, const int32_t* ring_tags,
                                          const int32_t* ids, int nk_base, int n_rows, uint16_t* k_scratch,
                                          uint16_t* v_scratch, int64_t row_stride, void* stream) {
    if (nk_base <= 0 || nk_base > 2048 || n_rows <= 0 || n_rows > 65535 || row_stride < 2048 * kKvDim ||
        prefix < 0 || ring_cells < 0 || (ring_cells > 0 && (ring_cells & (ring_cells - 1)) != 0) ||
        !dev_k || !dev_v || !host_k || !host_v || !k_scratch || !v_scratch) {
        halo::log::error("halo mistral5", "gather_kv_rows_bf16_split_batch_ring: bad geometry base=%d rows=%d",
                         nk_base, n_rows);
        std::abort();
    }
    if (ring_cells > 0 && !ring_tags) {
        halo::log::error("halo mistral5", "gather_kv_rows_bf16_split_batch_ring: missing ring tags");
        std::abort();
    }
    const int max_nk = std::min(2048, nk_base + n_rows - 1);
    const unsigned blocks = (unsigned) ((max_nk + kRowsPerBlock - 1) / kRowsPerBlock);
    gather_bf16_split_batch_ring_kernel<<<dim3(blocks, (unsigned) n_rows), kThreads, 0, (cudaStream_t) stream>>>(
        dev_k, dev_v, host_k, host_v, prefix, ring_cells, ring_tags, ids, nk_base, n_rows, k_scratch, v_scratch,
        row_stride);
    check("gather_kv_rows_bf16_split_batch_ring");
}

void gather_kv_rows_fp8_split_batch_ring(const uint8_t* dev_rows, const uint8_t* host_rows, int prefix,
                                         int ring_cells, const int32_t* ring_tags, const int32_t* ids, int nk_base,
                                         int n_rows, uint8_t* scratch, int64_t row_stride, void* stream) {
    if (nk_base <= 0 || nk_base > 2048 || n_rows <= 0 || n_rows > 65535 || row_stride < 2048 * kFp8RowBytes ||
        prefix < 0 || ring_cells < 0 || (ring_cells > 0 && (ring_cells & (ring_cells - 1)) != 0) ||
        !dev_rows || !host_rows || !ids || !scratch) {
        halo::log::error("halo mistral5", "gather_kv_rows_fp8_split_batch_ring: bad geometry base=%d rows=%d",
                         nk_base, n_rows);
        std::abort();
    }
    if (ring_cells > 0 && !ring_tags) {
        halo::log::error("halo mistral5", "gather_kv_rows_fp8_split_batch_ring: missing ring tags");
        std::abort();
    }
    const int max_nk = std::min(2048, nk_base + n_rows - 1);
    const unsigned blocks = (unsigned) ((max_nk + kRowsPerBlock - 1) / kRowsPerBlock);
    gather_fp8_split_batch_ring_kernel<<<dim3(blocks, (unsigned) n_rows), kThreads, 0, (cudaStream_t) stream>>>(
        dev_rows, host_rows, prefix, ring_cells, ring_tags, ids, nk_base, n_rows, scratch, row_stride);
    check("gather_kv_rows_fp8_split_batch_ring");
}

void kv_ring_tag_rows(int32_t* ring_tags, int ring_mask, int64_t pos, int rows, void* stream) {
    if (rows <= 0) return;
    if (!ring_tags || ring_mask <= 0) {
        halo::log::error("halo mistral5", "kv_ring_tag_rows: bad geometry rows=%d", rows);
        std::abort();
    }
    const int threads = 256;
    const int blocks = (rows + threads - 1) / threads;
    kv_ring_tag_rows_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(ring_tags, ring_mask, pos, rows);
    check("kv_ring_tag_rows");
}

}  // namespace halo::models::mistral5::kernels
