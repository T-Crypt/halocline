// src/models/mistral5/kernels/indexer_tc.cu - FP8 indexer scores for small decode windows and prompt tiles on
// the f16 tensor cores.
//
// Each block owns 32 cached keys and 32 query rows. Its eight warps are two key fragments of 16 rows by four
// query groups of 8 rows (four heads each = 32 N columns). A warp runs four m16n8k16 f16 products per K step.
// E4M3 values are exact in f16, so every product is exact and the accumulation is FP32. The four head dots are
// combined in the warp after the products: relu(dot * key_scale) * weight, in head order.
#include "halo/models/mistral5/kernels.hpp"

#include "halo/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace halo::models::mistral5::kernels {
namespace {

constexpr int kDim = 128;
constexpr int kRowBytes = 132;
constexpr int kBM = 32;
constexpr int kGroupRows = 8;
constexpr int kMaxQGroups = 4;
constexpr int kMaxBlockRows = kGroupRows * kMaxQGroups;

inline void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        halo::log::error("halo mistral5", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

constexpr size_t tc_shared_bytes(int q_groups) {
    return (size_t) kBM * kDim + (size_t) q_groups * kGroupRows * 4 * kDim +
           (size_t) kBM * sizeof(float) + (size_t) q_groups * kGroupRows * 4 * sizeof(float);
}

int tc_q_groups(int n_rows) {
    if (n_rows <= kGroupRows || n_rows > kMaxBlockRows) return kMaxQGroups;
    return std::min((n_rows + kGroupRows - 1) / kGroupRows, kMaxQGroups);
}

#ifndef TC_CAP1
#define TC_CAP1 1408
#endif
#ifndef TC_CAP2
#define TC_CAP2 768
#endif
#ifndef TC_CAP3
#define TC_CAP3 512
#endif
#ifndef TC_CAP4
#define TC_CAP4 384
#endif

int tc_grid_blocks(int q_groups) {
    switch (q_groups) {
        case 1: return TC_CAP1;
        case 2: return TC_CAP2;
        case 3: return TC_CAP3;
        default: return TC_CAP4;
    }
}

__device__ __forceinline__ unsigned e4m3x2_f16x2(unsigned x) {
    unsigned f;
    const unsigned short v = (unsigned short) x;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f) : "h"(v));
    return f;
}

__device__ __forceinline__ void mma_f16(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                        unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Physical byte offset of logical word 0..31 in a 128-byte row. The row's low three bits rotate both the
// 16-byte chunk (three bits) and the word inside it (two bits), so the 32 lanes of a warp read distinct banks.
__device__ __forceinline__ int swz_off(int row, int word) {
    const int g = row & 7;
    const int chunk = ((word >> 2) + g) & 7;
    const int inner = ((word & 3) + g) & 3;
    return (chunk * 4 + inner) * 4;
}

template <bool Dyn, int kQGroups>
__global__ __launch_bounds__(64 * kQGroups) void indexer_scores_fp8_rows_tc_kernel(
    const uint8_t* __restrict__ q_codes, const float* __restrict__ weights, int64_t q_row_stride,
    int64_t w_row_stride, const uint8_t* __restrict__ rows, int n_base_arg, int n_inc, int n_rows,
    int64_t score_stride_arg, const int32_t* __restrict__ pos_dev, int base_off, int stride_off,
    float* __restrict__ scores) {
    constexpr int kBlockRows = kQGroups * kGroupRows;
    constexpr int kThreads = 64 * kQGroups;
    extern __shared__ __align__(16) unsigned char smem[];
    uint8_t* sk = smem;                      // 32 key rows x 128 bytes
    uint8_t* sq = sk + kBM * kDim;           // kBlockRows x 4 query-head rows x 128 bytes
    float* sk_scale = reinterpret_cast<float*>(sq + kBlockRows * 4 * kDim);   // 32 floats
    float* sw = sk_scale + kBM;              // kBlockRows x 4 heads
    const int tid = (int) threadIdx.x;
    const int q0 = (int) blockIdx.y * kBlockRows;
    const int active = min(kBlockRows, n_rows - q0);
    const int pos = Dyn ? *pos_dev : 0;
    const int n_base = Dyn ? pos + base_off : n_base_arg;
    const int64_t score_stride = Dyn ? (int64_t) (pos + stride_off) : score_stride_arg;
    const int n_max = n_base + (n_rows - 1) * n_inc;
    const int n_tiles = (n_max + kBM - 1) / kBM;
    if ((int) blockIdx.x >= n_tiles) return;

    for (int idx = tid; idx < active * 4 * 32; idx += kThreads) {
        const int qrow = idx >> 5;
        const int word = idx & 31;
        const int ql = qrow >> 2;
        const int head = qrow & 3;
        const int r = q0 + ql;
        uint32_t v = 0u;
        if (r < n_rows)
            v = *reinterpret_cast<const uint32_t*>(
                q_codes + (size_t) r * (size_t) q_row_stride + head * kDim + word * 4);
        *reinterpret_cast<uint32_t*>(sq + qrow * kDim + swz_off(qrow, word)) = v;
    }
    if (tid < active * 4) {
        const int ql = tid >> 2;
        const int head = tid & 3;
        const int r = q0 + ql;
        sw[tid] = r < n_rows ? weights[(size_t) r * (size_t) w_row_stride + head] : 0.f;
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int mt = warp / kQGroups;  // key fragment: 0 or 1
    const int qg = warp % kQGroups;  // query group of 8 rows

    for (int tile = (int) blockIdx.x; tile < n_tiles; tile += (int) gridDim.x) {
        const int key0 = tile * kBM;
        for (int idx = tid; idx < kBM * 32; idx += kThreads) {
            const int kr = idx >> 5;
            const int word = idx & 31;
            const int key = key0 + kr;
            uint32_t v = 0u;
            if (key < n_max) v = *reinterpret_cast<const uint32_t*>(rows + (size_t) key * kRowBytes + word * 4);
            *reinterpret_cast<uint32_t*>(sk + kr * kDim + swz_off(kr, word)) = v;
        }
        if (tid < kBM) {
            const int key = key0 + tid;
            float s = 0.f;
            if (key < n_max)
                s = *reinterpret_cast<const float*>(rows + (size_t) key * kRowBytes + kDim);
            sk_scale[tid] = s;
        }
        __syncthreads();

        float acc[4][4] = {};
        if (qg * 8 < active) {
#pragma unroll
            for (int step = 0; step < 8; ++step) {
                const int kbase = 64 * (step >> 2) + 16 * c + 4 * (step & 3);
                const int word = kbase >> 2;
                const int r0 = mt * 16 + g;
                const int r1 = r0 + 8;
                const uint32_t w0 = *reinterpret_cast<const uint32_t*>(sk + r0 * kDim + swz_off(r0, word));
                const uint32_t w1 = *reinterpret_cast<const uint32_t*>(sk + r1 * kDim + swz_off(r1, word));
                const unsigned a0 = e4m3x2_f16x2(w0);
                const unsigned a1 = e4m3x2_f16x2(w1);
                const unsigned a2 = e4m3x2_f16x2(w0 >> 16);
                const unsigned a3 = e4m3x2_f16x2(w1 >> 16);
#pragma unroll
                for (int nf = 0; nf < 4; ++nf) {
                    if (qg * 8 + nf * 2 >= active) continue;
                    const int ql = qg * 8 + nf * 2 + (g >> 2);
                    const int head = g & 3;
                    const int qrow = ql * 4 + head;
                    const uint32_t wq = *reinterpret_cast<const uint32_t*>(sq + qrow * kDim + swz_off(qrow, word));
                    const unsigned b0 = e4m3x2_f16x2(wq);
                    const unsigned b1 = e4m3x2_f16x2(wq >> 16);
                    mma_f16(acc[nf], a0, a1, a2, a3, b0, b1);
                }
            }

#pragma unroll
            for (int nf = 0; nf < 4; ++nf) {
                if (qg * 8 + nf * 2 >= active) continue;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int key_local = mt * 16 + g + 8 * h;
                    const int key = key0 + key_local;
                    const float ks = key_local < kBM ? sk_scale[key_local] : 0.f;
                    const float d0 = acc[nf][2 * h];
                    const float d1 = acc[nf][2 * h + 1];
                    const float p0 = __shfl_xor_sync(0xffffffffu, d0, 1);
                    const float p1 = __shfl_xor_sync(0xffffffffu, d1, 1);
                    if ((c & 1) == 0) {
                        const int ql = qg * 8 + nf * 2 + (c >> 1);
                        const int r = q0 + ql;
                        if (r < n_rows && key < n_max) {
                            const long long lim = (long long) n_base + (long long) r * (long long) n_inc;
                            if ((long long) key < lim) {
                                const float* w = sw + ql * 4;
                                float total = 0.f;
                                total = __fadd_rn(total, __fmul_rn(fmaxf(__fmul_rn(d0, ks), 0.f), w[0]));
                                total = __fadd_rn(total, __fmul_rn(fmaxf(__fmul_rn(d1, ks), 0.f), w[1]));
                                total = __fadd_rn(total, __fmul_rn(fmaxf(__fmul_rn(p0, ks), 0.f), w[2]));
                                total = __fadd_rn(total, __fmul_rn(fmaxf(__fmul_rn(p1, ks), 0.f), w[3]));
                                scores[(size_t) r * (size_t) score_stride + key] = total;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <bool Dyn, int kQGroups>
void launch_tc_kernel(dim3 grid, const uint8_t* q_codes, const float* weights, int64_t q_row_stride,
                      int64_t w_row_stride, const uint8_t* rows, int n_base, int n_inc, int n_rows,
                      int64_t score_stride, const int32_t* pos_dev, int base_off, int stride_off, float* scores,
                      cudaStream_t stream) {
    indexer_scores_fp8_rows_tc_kernel<Dyn, kQGroups><<<grid, 64 * kQGroups, tc_shared_bytes(kQGroups), stream>>>(
        q_codes, weights, q_row_stride, w_row_stride, rows, n_base, n_inc, n_rows, score_stride, pos_dev, base_off,
        stride_off, scores);
}

template <bool Dyn>
void launch_tc_rows(dim3 grid, int q_groups, const uint8_t* q_codes, const float* weights, int64_t q_row_stride,
                    int64_t w_row_stride, const uint8_t* rows, int n_base, int n_inc, int n_rows,
                    int64_t score_stride, const int32_t* pos_dev, int base_off, int stride_off, float* scores,
                    cudaStream_t stream) {
    switch (q_groups) {
        case 1:
            launch_tc_kernel<Dyn, 1>(grid, q_codes, weights, q_row_stride, w_row_stride, rows, n_base, n_inc,
                                     n_rows, score_stride, pos_dev, base_off, stride_off, scores, stream);
            break;
        case 2:
            launch_tc_kernel<Dyn, 2>(grid, q_codes, weights, q_row_stride, w_row_stride, rows, n_base, n_inc,
                                     n_rows, score_stride, pos_dev, base_off, stride_off, scores, stream);
            break;
        case 3:
            launch_tc_kernel<Dyn, 3>(grid, q_codes, weights, q_row_stride, w_row_stride, rows, n_base, n_inc,
                                     n_rows, score_stride, pos_dev, base_off, stride_off, scores, stream);
            break;
        default:
            launch_tc_kernel<Dyn, 4>(grid, q_codes, weights, q_row_stride, w_row_stride, rows, n_base, n_inc,
                                     n_rows, score_stride, pos_dev, base_off, stride_off, scores, stream);
            break;
    }
}

}  // namespace

void indexer_scores_fp8_rows_tc(const uint8_t* q_codes, const float* weights_out, int64_t q_row_stride,
                                int64_t w_row_stride, const uint8_t* rows, int n_base, int n_inc, int n_rows,
                                float* scores, int64_t score_stride, void* stream) {
    if (n_rows <= 0 || n_base <= 0 || n_inc < 0) return;
    const int n_max = n_base + (n_rows - 1) * n_inc;
    const int n_tiles = (n_max + kBM - 1) / kBM;
    const int q_groups = tc_q_groups(n_rows);
    const int block_rows = q_groups * kGroupRows;
    const int y = (n_rows + block_rows - 1) / block_rows;
    const int grid_x = std::min(n_tiles, std::max(1, tc_grid_blocks(q_groups) / y));
    const dim3 grid((unsigned) grid_x, (unsigned) y);
    launch_tc_rows<false>(grid, q_groups, q_codes, weights_out, q_row_stride, w_row_stride, rows, n_base, n_inc,
                          n_rows, score_stride, nullptr, 0, 0, scores, (cudaStream_t) stream);
    check("indexer_scores_fp8_rows_tc");
}

void indexer_scores_fp8_rows_tc_dyn(const uint8_t* q_codes, const float* weights_out, int64_t q_row_stride,
                                    int64_t w_row_stride, const uint8_t* rows, const int32_t* pos_dev, int base_off,
                                    int n_rows, int stride_off, float* scores, void* stream) {
    if (n_rows <= 0 || q_row_stride < 4 * kDim || w_row_stride < 4 || pos_dev == nullptr) {
        halo::log::error("halo mistral5", "indexer_scores_fp8_rows_tc_dyn: bad geometry rows=%d", n_rows);
        std::abort();
    }
    const int q_groups = tc_q_groups(n_rows);
    const int block_rows = q_groups * kGroupRows;
    const int y = (n_rows + block_rows - 1) / block_rows;
    const int grid_x = std::max(1, tc_grid_blocks(q_groups) / y);
    const dim3 grid((unsigned) grid_x, (unsigned) y);
    launch_tc_rows<true>(grid, q_groups, q_codes, weights_out, q_row_stride, w_row_stride, rows, 0, 1, n_rows, 0,
                         pos_dev, base_off, stride_off, scores, (cudaStream_t) stream);
    check("indexer_scores_fp8_rows_tc_dyn");
}

}  // namespace halo::models::mistral5::kernels
