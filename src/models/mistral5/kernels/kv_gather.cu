// src/models/mistral5/kernels/kv_gather.cu - gather selected sparse KV rows from mapped host memory into VRAM.
#include "halo/models/mistral5/kernels.hpp"
#include "halo/models/mistral5/kv_union.hpp"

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

// Per-row valid selection count. k_dev == nullptr keeps the host nk_base + row convention;
// otherwise the device word is the last causal position, so row r has min(*k_dev + 1 + r, 2048) entries.
__device__ __forceinline__ int gather_row_width(int nk_base, int row, const int32_t* k_dev) {
    if (k_dev == nullptr) return min(nk_base + row, 2048);
    const int64_t end = (int64_t) __ldg(k_dev) + 1 + (int64_t) row;
    return end <= 0 ? 0 : end >= 2048 ? 2048 : (int) end;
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

__device__ __forceinline__ void copy_bf16_cell(
    const uint16_t* dev_k, const uint16_t* dev_v, const uint16_t* host_k, const uint16_t* host_v,
    int prefix, int ring_cells, const int32_t* ring_tags, int cell, uint16_t* kd, uint16_t* vd) {
    const int lane = (int) threadIdx.x & 31;
    int at = cell;
    if (cell >= prefix) {
        const int slot = cell & (ring_cells - 1);
        if (ring_cells > 0 && __ldg(ring_tags + slot) == cell) {
            at = prefix + slot;
        } else {
            dev_k = host_k;
            dev_v = host_v;
            at = cell - prefix;
        }
    }
    const size_t offset = (size_t) at * kKvDim;
    reinterpret_cast<uint4*>(kd)[lane] = reinterpret_cast<const uint4*>(dev_k + offset)[lane];
    reinterpret_cast<uint4*>(vd)[lane] = reinterpret_cast<const uint4*>(dev_v + offset)[lane];
}

__global__ void __launch_bounds__(kThreads) stage_bf16_recent_kernel(
    const uint16_t* dev_k, const uint16_t* dev_v, const uint16_t* host_k, const uint16_t* host_v,
    int prefix, int ring_cells, const int32_t* ring_tags, int first, int end, uint16_t* k_stage, uint16_t* v_stage) {
    const int cell = first + (int) blockIdx.x * kRowsPerBlock + (int) (threadIdx.x >> 5);
    if (cell >= end) return;
    const size_t dst = (size_t) cell * kKvDim;
    copy_bf16_cell(dev_k, dev_v, host_k, host_v, prefix, ring_cells, ring_tags, cell, k_stage + dst, v_stage + dst);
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
    const int cell = ids ? __ldg(ids + (size_t) row_id * 2048 + (size_t) s) : s;
    const size_t dst = (size_t) row_id * row_stride + (size_t) s * kKvDim;
    copy_bf16_cell(dev_k, dev_v, host_k, host_v, prefix, ring_cells, ring_tags, cell, k_out + dst, v_out + dst);
}

__device__ __forceinline__ void copy_fp8_cell(const uint8_t* dev, const uint8_t* host, int prefix, int ring_cells,
                                               const int32_t* tags, int cell, uint8_t* out) {
    const int lane = threadIdx.x & 31;
    const int slot = cell & (ring_cells - 1);
    const uint8_t* src;
    if (cell < prefix) src = dev + (size_t) cell * kFp8RowBytes;
    else if (ring_cells && __ldg(tags + slot) == cell) src = dev + (size_t) (prefix + slot) * kFp8RowBytes;
    else src = host + (size_t) (cell - prefix) * kFp8RowBytes;
    const uint4* sp = reinterpret_cast<const uint4*>(src);
    uint4* dst = reinterpret_cast<uint4*>(out);
    dst[lane] = sp[lane];
    if (!lane) dst[32] = sp[32];
}

__global__ void __launch_bounds__(kThreads) stage_fp8_recent_kernel(
    const uint8_t* dev, const uint8_t* host, int prefix, int ring_cells, const int32_t* tags,
    int first, int end, uint8_t* stage) {
    const int cell = first + blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5);
    if (cell < end) copy_fp8_cell(dev, host, prefix, ring_cells, tags, cell, stage + (size_t) cell * kFp8RowBytes);
}

__global__ void __launch_bounds__(kThreads) gather_fp8_sessions_kernel(
    const __grid_constant__ Fp8GatherBatch batch, int prefix, int ring_cells) {
    const auto& row = batch.row[blockIdx.y];
    const int s = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5);
    if (s < row.count)
        copy_fp8_cell(row.dev, row.host, prefix, ring_cells, row.tags, __ldg(row.ids + s),
                      row.dst + (size_t) s * kFp8RowBytes);
}

__global__ void __launch_bounds__(kThreads) gather_fp8_split_batch_ring_kernel(
    const uint8_t* __restrict__ dev_rows, const uint8_t* __restrict__ host_rows, int prefix, int ring_cells,
    const int32_t* __restrict__ ring_tags, const int32_t* __restrict__ ids, int nk_base, int n_rows,
    uint8_t* __restrict__ out, int64_t row_stride, const int32_t* __restrict__ k_dev) {
    const int row_id = (int) blockIdx.y;
    const int s = (int) blockIdx.x * kRowsPerBlock + (int) (threadIdx.x >> 5);
    const int nk = gather_row_width(nk_base, row_id, k_dev);
    if (row_id >= n_rows || s >= nk) return;
    const int cell = ids ? __ldg(ids + (size_t) row_id * 2048 + (size_t) s) : s;
    copy_fp8_cell(dev_rows, host_rows, prefix, ring_cells, ring_tags, cell,
                  out + (size_t) row_id * row_stride + (size_t) s * kFp8RowBytes);
}

__global__ void kv_ring_tag_rows_kernel(int32_t* __restrict__ tags, int ring_mask, int64_t pos, int rows) {
    for (int t = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x; t < rows; t += (int) gridDim.x * (int) blockDim.x)
        tags[(pos + t) & ring_mask] = (int32_t) (pos + t);
}

constexpr int kUnionMaxRows = kKvUnionMaxRows;
constexpr int kUnionTopK = kKvUnionTopK;
constexpr int kUnionMaxUnique = kUnionMaxRows * kUnionTopK;
constexpr int kUnionTableCap = 2 * kUnionMaxUnique;
constexpr uint32_t kUnionClaimBit = 0x80000000u;
constexpr uint32_t kUnionMagic = 0x4b56554eu;
constexpr int kUnionGatherMaxBlocks = 512;

struct alignas(8) UnionWorkspace {
    uint32_t epoch;
    int32_t count;
    uint32_t magic;
    uint32_t pad[61];
    uint64_t data[kUnionTableCap];
    uint32_t stamp[kUnionTableCap];
    int32_t cells[kUnionMaxUnique];
};
static_assert(sizeof(UnionWorkspace) == kKvUnionWorkspaceBytes, "union workspace layout changed");

__device__ __forceinline__ uint32_t union_hash(int32_t cell) {
    uint32_t x = (uint32_t) cell;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Advance the workspace epoch and reset the unique counter. The first call after allocation (or
// after an epoch overflow) also clears the tag array, so the workspace needs no host memset.
__global__ void __launch_bounds__(256) union_prepare_kernel(UnionWorkspace* __restrict__ ws) {
    __shared__ int reset_table;
    if (threadIdx.x == 0) {
        if (ws->magic != kUnionMagic) {
            reset_table = 1;
        } else {
            const uint32_t next = ws->epoch + 1;
            if (next == 0 || next >= kUnionClaimBit) {
                reset_table = 1;
            } else {
                reset_table = 0;
                ws->epoch = next;
                ws->count = 0;
            }
        }
    }
    __syncthreads();
    if (reset_table) {
        for (int i = (int) threadIdx.x; i < kUnionTableCap; i += (int) blockDim.x)
            ws->stamp[i] = 0;
        if (threadIdx.x == 0) {
            ws->magic = kUnionMagic;
            ws->epoch = 1;
            ws->count = 0;
        }
    }
}

// One thread per selected position inserts its cell into the open-addressing table and writes
// the union index into remap[row * 2048 + s]. The winning thread appends the cell to cells[count].
__global__ void __launch_bounds__(256) union_build_kernel(const int32_t* __restrict__ ids, int nk_base,
                                                          const int32_t* __restrict__ k_dev, int rows,
                                                          UnionWorkspace* __restrict__ ws,
                                                          int32_t* __restrict__ remap) {
    const int row = (int) blockIdx.y;
    const int s = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (row >= rows) return;
    const int width = gather_row_width(nk_base, row, k_dev);
    if (s >= width) return;
    const int32_t cell = ids != nullptr ? __ldg(ids + (size_t) row * kUnionTopK + (size_t) s) : s;
    const uint32_t epoch = ws->epoch;
    const uint32_t mask = (uint32_t) (kUnionTableCap - 1);
    uint32_t slot = union_hash(cell) & mask;
    int32_t u = -1;
    bool done = false;
    for (int probe = 0; probe < kUnionTableCap && !done; ++probe) {
        while (true) {
            unsigned int* stamp = reinterpret_cast<unsigned int*>(&ws->stamp[slot]);
            const uint32_t st = atomicAdd(stamp, 0u);
            if (st == epoch) {
                const unsigned long long d =
                    atomicAdd(reinterpret_cast<unsigned long long*>(&ws->data[slot]), 0ull);
                if ((int32_t) (uint32_t) (d >> 32) == cell) {
                    u = (int32_t) (uint32_t) d;
                    done = true;
                }
                break;
            }
            if (st == (kUnionClaimBit | epoch)) {
                __nanosleep(32);
                continue;
            }
            if (atomicCAS(stamp, st, kUnionClaimBit | epoch) == st) {
                const int32_t u_new = atomicAdd(&ws->count, 1);
                if (u_new < kUnionMaxUnique) {
                    ws->cells[u_new] = cell;
                    const unsigned long long packed =
                        ((unsigned long long) (uint32_t) cell << 32) | (uint32_t) u_new;
                    atomicExch(reinterpret_cast<unsigned long long*>(&ws->data[slot]), packed);
                    __threadfence();
                    atomicExch(stamp, epoch);
                    u = u_new;
                    done = true;
                } else {
                    atomicExch(stamp, 0u);
                }
                break;
            }
        }
        if (!done) slot = (slot + 1u) & mask;
    }
    remap[(size_t) row * kUnionTopK + (size_t) s] = u;
}

__global__ void __launch_bounds__(kThreads) union_gather_fp8_kernel(
    const uint8_t* __restrict__ dev_rows, const uint8_t* __restrict__ host_rows, int prefix, int ring_cells,
    const int32_t* __restrict__ ring_tags, const int32_t* __restrict__ union_cells,
    const int32_t* __restrict__ count_dev, uint8_t* __restrict__ out) {
    const int warp = (int) threadIdx.x >> 5;
    const int count = __ldg(count_dev);
    for (int u = (int) blockIdx.x * kRowsPerBlock + warp; u < count; u += (int) gridDim.x * kRowsPerBlock)
        copy_fp8_cell(dev_rows, host_rows, prefix, ring_cells, ring_tags, __ldg(union_cells + u),
                      out + (size_t) u * kFp8RowBytes);
}

__global__ void __launch_bounds__(kThreads) union_gather_bf16_kernel(
    const uint16_t* __restrict__ dev_k, const uint16_t* __restrict__ dev_v, const uint16_t* __restrict__ host_k,
    const uint16_t* __restrict__ host_v, int prefix, int ring_cells, const int32_t* __restrict__ ring_tags,
    const int32_t* __restrict__ union_cells, const int32_t* __restrict__ count_dev, uint16_t* __restrict__ k_out,
    uint16_t* __restrict__ v_out) {
    const int warp = (int) threadIdx.x >> 5;
    const int count = __ldg(count_dev);
    for (int u = (int) blockIdx.x * kRowsPerBlock + warp; u < count; u += (int) gridDim.x * kRowsPerBlock) {
        const size_t dst = (size_t) u * kKvDim;
        copy_bf16_cell(dev_k, dev_v, host_k, host_v, prefix, ring_cells, ring_tags, __ldg(union_cells + u),
                       k_out + dst, v_out + dst);
    }
}

inline bool union_geometry_ok(int prefix, int ring_cells, const int32_t* ring_tags, int nk_base,
                              const int32_t* k_dev, int rows, void* workspace) {
    return rows > 0 && rows <= kUnionMaxRows && nk_base >= 0 && nk_base <= kUnionTopK &&
           (k_dev != nullptr || nk_base > 0) && prefix >= 0 && ring_cells >= 0 &&
           (ring_cells == 0 || ((ring_cells & (ring_cells - 1)) == 0 && ring_tags != nullptr)) &&
           workspace != nullptr && (reinterpret_cast<uintptr_t>(workspace) & 7u) == 0;
}

inline unsigned union_build_blocks_x(int nk_base, const int32_t* k_dev, int rows) {
    if (k_dev != nullptr) return (unsigned) ((kUnionTopK + 255) / 256);
    const int max_width = std::min(kUnionTopK, nk_base + rows - 1);
    return (unsigned) std::max(1, (max_width + 255) / 256);
}

inline unsigned union_gather_blocks(int nk_base, const int32_t* k_dev, int rows) {
    int upper;
    if (k_dev != nullptr) {
        upper = rows * kUnionTopK;
    } else {
        upper = 0;
        for (int r = 0; r < rows; ++r) upper += std::min(kUnionTopK, nk_base + r);
    }
    const int need = (upper + kRowsPerBlock - 1) / kRowsPerBlock;
    const int blocks = need < 1 ? 1 : need > kUnionGatherMaxBlocks ? kUnionGatherMaxBlocks : need;
    return (unsigned) blocks;
}

inline void union_launch_index(const int32_t* ids, int nk_base, const int32_t* k_dev, int rows, int32_t* remap,
                               UnionWorkspace* ws, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    union_prepare_kernel<<<1, 256, 0, s>>>(ws);
    check("gather_kv_rows_union prepare");
    union_build_kernel<<<dim3(union_build_blocks_x(nk_base, k_dev, rows), (unsigned) rows), 256, 0, s>>>(
        ids, nk_base, k_dev, rows, ws, remap);
    check("gather_kv_rows_union build");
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

void stage_kv_fp8_recent(const uint8_t* dev, const uint8_t* host, int prefix, int ring_cells, const int32_t* tags,
                         int first, int end, uint8_t* stage, void* stream) {
    const int blocks = (end - first + kRowsPerBlock - 1) / kRowsPerBlock;
    stage_fp8_recent_kernel<<<blocks, kThreads, 0, (cudaStream_t) stream>>>(
        dev, host, prefix, ring_cells, tags, first, end, stage);
    check("stage_kv_fp8_recent");
}

void gather_kv_fp8_sessions(const Fp8GatherBatch& batch, int rows, int prefix, int ring_cells, void* stream) {
    if (rows < 1 || rows > (int) std::size(batch.row) || prefix < 0 || ring_cells < 0 || (ring_cells & (ring_cells - 1))) {
        halo::log::error("halo mistral5", "gather_kv_fp8_sessions: bad geometry");
        std::abort();
    }
    gather_fp8_sessions_kernel<<<dim3(kGatherMax / kRowsPerBlock, rows), kThreads, 0, (cudaStream_t) stream>>>(
        batch, prefix, ring_cells);
    check("gather_kv_fp8_sessions");
}

void stage_kv_bf16_recent(const uint16_t* dev_k, const uint16_t* dev_v, const uint16_t* host_k,
                          const uint16_t* host_v, int prefix, int ring_cells, const int32_t* ring_tags,
                          int first, int end, uint16_t* k_stage, uint16_t* v_stage, void* stream) {
    const int blocks = (end - first + kRowsPerBlock - 1) / kRowsPerBlock;
    stage_bf16_recent_kernel<<<blocks, kThreads, 0, (cudaStream_t) stream>>>(
        dev_k, dev_v, host_k, host_v, prefix, ring_cells, ring_tags, first, end, k_stage, v_stage);
    check("stage_kv_bf16_recent");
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
        dev_rows, host_rows, prefix, ring_cells, ring_tags, ids, nk_base, n_rows, scratch, row_stride, nullptr);
    check("gather_kv_rows_fp8_split_batch_ring");
}

bool gather_kv_rows_fp8_split_batch_ring_dyn(const uint8_t* dev_rows, const uint8_t* host_rows, int prefix,
                                             int ring_cells, const int32_t* ring_tags, const int32_t* ids,
                                             const int32_t* pos_dev, int n_rows, uint8_t* scratch,
                                             int64_t row_stride, void* stream) {
    if (n_rows <= 0 || n_rows > 65535 || row_stride < 2048 * kFp8RowBytes || prefix < 0 || ring_cells < 0 ||
        (ring_cells > 0 && ((ring_cells & (ring_cells - 1)) != 0 || ring_tags == nullptr)) || !dev_rows ||
        !host_rows || !ids || !pos_dev || !scratch)
        return false;
    const unsigned blocks = (unsigned) ((2048 + kRowsPerBlock - 1) / kRowsPerBlock);
    gather_fp8_split_batch_ring_kernel<<<dim3(blocks, (unsigned) n_rows), kThreads, 0, (cudaStream_t) stream>>>(
        dev_rows, host_rows, prefix, ring_cells, ring_tags, ids, 0, n_rows, scratch, row_stride, pos_dev);
    check("gather_kv_rows_fp8_split_batch_ring_dyn");
    return true;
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

bool gather_kv_rows_fp8_split_batch_ring_union(const uint8_t* dev_rows, const uint8_t* host_rows, int prefix,
                                               int ring_cells, const int32_t* ring_tags, const int32_t* ids,
                                               int nk_base, const int32_t* k_dev, int rows, uint8_t* scratch,
                                               int32_t* remap, void* workspace, void* stream) {
    if (!dev_rows || !host_rows || !scratch || !remap ||
        !union_geometry_ok(prefix, ring_cells, ring_tags, nk_base, k_dev, rows, workspace))
        return false;
    UnionWorkspace* ws = static_cast<UnionWorkspace*>(workspace);
    union_launch_index(ids, nk_base, k_dev, rows, remap, ws, stream);
    const unsigned blocks = union_gather_blocks(nk_base, k_dev, rows);
    union_gather_fp8_kernel<<<blocks, kThreads, 0, (cudaStream_t) stream>>>(
        dev_rows, host_rows, prefix, ring_cells, ring_tags, ws->cells, &ws->count, scratch);
    check("gather_kv_rows_fp8_split_batch_ring_union gather");
    return true;
}

bool gather_kv_rows_bf16_split_batch_ring_union(const uint16_t* dev_k, const uint16_t* dev_v,
                                                const uint16_t* host_k, const uint16_t* host_v, int prefix,
                                                int ring_cells, const int32_t* ring_tags, const int32_t* ids,
                                                int nk_base, const int32_t* k_dev, int rows, uint16_t* k_scratch,
                                                uint16_t* v_scratch, int32_t* remap, void* workspace, void* stream) {
    if (!dev_k || !dev_v || !host_k || !host_v || !k_scratch || !v_scratch || !remap ||
        !union_geometry_ok(prefix, ring_cells, ring_tags, nk_base, k_dev, rows, workspace))
        return false;
    UnionWorkspace* ws = static_cast<UnionWorkspace*>(workspace);
    union_launch_index(ids, nk_base, k_dev, rows, remap, ws, stream);
    const unsigned blocks = union_gather_blocks(nk_base, k_dev, rows);
    union_gather_bf16_kernel<<<blocks, kThreads, 0, (cudaStream_t) stream>>>(
        dev_k, dev_v, host_k, host_v, prefix, ring_cells, ring_tags, ws->cells, &ws->count, k_scratch, v_scratch);
    check("gather_kv_rows_bf16_split_batch_ring_union gather");
    return true;
}

}  // namespace halo::models::mistral5::kernels
