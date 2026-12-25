// src/models/mistral5/kernels/mxfp4_group.cu - grouped MXFP4 routed experts for prefill and verify blocks.
//
// One unique expert blob is used by every (row, selection) that chose it: w1 computes that selection's latent
// activation rows, w2 computes its unweighted latent contribution, and one combine kernel adds the top-k
// contributions in the original selection order (fused multiply-add, as the old w2 kernel did).  The arithmetic of
// w1 and w2 is the same per warp as mxfp4.cu's single-row kernels, so a row's result is bit-identical.
#include "halo/models/mistral5/kernels.hpp"

#include "mxfp_scale.cuh"
#include "halo/kernels/narrow_bf16.cuh"
#include "halo/log.hpp"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace halo::models::mistral5::kernels {
namespace {
using ::halo::kernels::native_bf16_from_f32;
using ::halo::kernels::e2m1x2_f32;
using ::halo::kernels::f32_from_bf16;

constexpr int kW1Bytes = 4096 * 384;
constexpr int kW2Off = kW1Bytes + 4096 * 24;
constexpr int kW2Bytes = 768 * 2048;
constexpr int kW2ScalesOff = kW2Off + kW2Bytes;

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ int warp_sum_int(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

inline void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        halo::log::error("halo mistral5", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

template <bool Down, int Rows, int OutRows>
__device__ __forceinline__ void expert_tile(const uint8_t* blob, const int32_t* ids, int local, int row0,
                                             const float* input, float* output, const float2* lut) {
    constexpr int width = Down ? 4096 : 768;
    const int lane = (int) threadIdx.x & 31;
    const uint8_t* codes[OutRows];
    const uint8_t* scales[OutRows];
    for (int o = 0; o < OutRows; ++o) {
        const int row = row0 + o;
        codes[o] = blob + (Down ? kW2Off : 0) + row * (width / 2);
        scales[o] = blob + (Down ? kW2ScalesOff : kW1Bytes) + row * (width / 32);
    }
    const float2* x[Rows];
    float acc[OutRows][Rows]{};
#pragma unroll
    for (int i = 0; i < Rows; ++i)
        x[i] = reinterpret_cast<const float2*>(input + (size_t) (Down ? local + i : ids[i]) * width);
#pragma unroll 8
    for (int b = lane; b < width / 2; b += 32) {
        float2 pair[Rows];
#pragma unroll
        for (int i = 0; i < Rows; ++i) pair[i] = x[i][b];
#pragma unroll
        for (int o = 0; o < OutRows; ++o) {
            float lo, hi;
            if constexpr (!Down) {
                const float2 wv = lut[codes[o][b]];
                lo = wv.x;
                hi = wv.y;
            } else {
                e2m1x2_f32(codes[o][b], lo, hi);
            }
            const float sc = group_scale(scales[o][b >> 4]);
            const float slo = sc * lo;
            const float shi = sc * hi;
#pragma unroll
            for (int i = 0; i < Rows; ++i) {
                acc[o][i] = __fmaf_rn(slo, pair[i].x, acc[o][i]);
                acc[o][i] = __fmaf_rn(shi, pair[i].y, acc[o][i]);
            }
        }
    }
#pragma unroll
    for (int o = 0; o < OutRows; ++o) {
        const int row = row0 + o;
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
            const float sum = warp_sum(acc[o][i]);
            if (lane == 0) {
                if constexpr (Down) {
                    output[(size_t) ids[i] * 768 + row] = sum;
                } else {
                    const float cl = 16.f * tanhf(sum / 16.f);
                    const float cb = f32_from_bf16(native_bf16_from_f32(cl));
                    const float r = cb > 0.f ? cb : 0.f;
                    output[(size_t) (local + i) * 4096 + row] = f32_from_bf16(native_bf16_from_f32(r * r));
                }
            }
        }
    }
}

template <bool Down, int Rows>
__global__ void group_kernel(const uint64_t* __restrict__ blobs, const int32_t* __restrict__ ids, int count,
                             const int32_t* __restrict__ count_dev, const float* __restrict__ input,
                             float* __restrict__ output) {
    if (count_dev != nullptr) count = *count_dev;
    if (count <= 0) return;
    __shared__ float2 lut[256];
    if constexpr (!Down) {
        float a, b;
        e2m1x2_f32((unsigned) threadIdx.x, a, b);
        lut[threadIdx.x] = make_float2(a, b);
        __syncthreads();
    }
    constexpr int kOutRows = 2;
    const int row = ((int) blockIdx.x * 8 + ((int) threadIdx.x >> 5)) * kOutRows;
    const int first = (int) blockIdx.y * Rows;
    if constexpr (Rows > 1) {
        const int last = min(first + Rows, count);
        if (last - first == 4 && blobs[first] == blobs[first + 1] && blobs[first] == blobs[first + 2] &&
            blobs[first] == blobs[first + 3]) {
            expert_tile<Down, 4, kOutRows>(reinterpret_cast<const uint8_t*>(blobs[first]), ids + first, first, row,
                                           input, output, lut);
            return;
        }
        bool duplicate = false;
        for (int i = first; i + 1 < last; ++i) duplicate = duplicate || blobs[i] == blobs[i + 1];
        if (!duplicate) {
            for (int i = first; i < last; ++i)
                expert_tile<Down, 1, kOutRows>(reinterpret_cast<const uint8_t*>(blobs[i]), ids + i, i, row, input,
                                               output, lut);
            return;
        }
        int i = first;
        while (i < last) {
            const uint64_t blob = blobs[i];
            int run = 1;
            while (run < 4 && i + run < last && blobs[i + run] == blob) ++run;
            const uint8_t* b = reinterpret_cast<const uint8_t*>(blob);
            if (run == 4) {
                expert_tile<Down, 4, kOutRows>(b, ids + i, i, row, input, output, lut);
                i += 4;
            } else if (run == 3) {
                expert_tile<Down, 3, kOutRows>(b, ids + i, i, row, input, output, lut);
                i += 3;
            } else if (run == 2) {
                expert_tile<Down, 2, kOutRows>(b, ids + i, i, row, input, output, lut);
                i += 2;
            } else {
                expert_tile<Down, 1, kOutRows>(b, ids + i, i, row, input, output, lut);
                i += 1;
            }
        }
        return;
    }
    if (first < count)
        expert_tile<Down, 1, kOutRows>(reinterpret_cast<const uint8_t*>(blobs[first]), ids + first, first, row, input,
                                       output, lut);
}

template <bool Down>
void launch_group(const uint64_t* blobs, const int32_t* ids, int count, const float* input, float* output, void* stream) {
    constexpr int blocks = (Down ? 768 : 4096) / 16;
    if (count >= 12)
        group_kernel<Down, 4><<<dim3(blocks, (count + 3) / 4), 256, 0, (cudaStream_t) stream>>>(blobs, ids, count,
                                                                                              nullptr, input, output);
    else
        group_kernel<Down, 1><<<dim3(blocks, count), 256, 0, (cudaStream_t) stream>>>(blobs, ids, count, nullptr,
                                                                                     input, output);
}

template <bool Down>
void launch_group_dev(const uint64_t* blobs, const int32_t* ids, const int32_t* count_dev, const float* input,
                      float* output, int max_entries, void* stream) {
    constexpr int blocks = (Down ? 768 : 4096) / 16;
    const int chunks = (std::min(max_entries, kDevMoeMaxEntries) + 3) / 4;
    group_kernel<Down, 4><<<dim3(blocks, (unsigned) chunks), 256, 0, (cudaStream_t) stream>>>(blobs, ids, 0, count_dev,
                                                                                              input, output);
}

constexpr int kLatent = 768;
constexpr int kHidden = 4096;
constexpr int kElements = kLatent * kHidden;

__device__ __forceinline__ void unpack_expert_weight_group(const uint8_t* __restrict__ blob, int i,
                                                             uint16_t* __restrict__ w) {
    constexpr int groups_per_matrix = kElements / 32;
    const bool down = i >= groups_per_matrix;
    const int group = i % groups_per_matrix;
    const uint4 codes = reinterpret_cast<const uint4*>(blob + (down ? kW2Off : 0))[group];
    const unsigned exp = blob[(down ? kW2ScalesOff : kW1Bytes) + group];
    const unsigned scale = exp ? exp << 7 : 0x40u;
    const uint32_t s2 = scale | (scale << 16);
    unsigned p0[4], p1[4], p2[4], p3[4];
    ::halo::kernels::e2m1x8_bf16x2_scaled(codes.x, s2, p0);
    ::halo::kernels::e2m1x8_bf16x2_scaled(codes.y, s2, p1);
    ::halo::kernels::e2m1x8_bf16x2_scaled(codes.z, s2, p2);
    ::halo::kernels::e2m1x8_bf16x2_scaled(codes.w, s2, p3);
    uint4* dst = reinterpret_cast<uint4*>(w) + (down ? kElements / 8 : 0) + group * 4;
    dst[0] = make_uint4(p0[0], p0[1], p0[2], p0[3]);
    dst[1] = make_uint4(p1[0], p1[1], p1[2], p1[3]);
    dst[2] = make_uint4(p2[0], p2[1], p2[2], p2[3]);
    dst[3] = make_uint4(p3[0], p3[1], p3[2], p3[3]);
}

__global__ void unpack_expert_precise(const uint8_t* __restrict__ blob, const float* __restrict__ x,
                                      const int32_t* __restrict__ rows, uint16_t* __restrict__ w,
                                      uint16_t* __restrict__ hi, uint16_t* __restrict__ mid,
                                      uint16_t* __restrict__ lo) {
    constexpr int groups_per_matrix = kElements / 32;
    constexpr int weight_groups = 2 * groups_per_matrix;
    const int i = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (i < weight_groups) {
        unpack_expert_weight_group(blob, i, w);
    } else {
        const int j = i - weight_groups;
        const float v = x[(size_t) rows[j / kLatent] * kLatent + j % kLatent];
        const uint16_t h = native_bf16_from_f32(v);
        const float r1 = v - f32_from_bf16(h);
        const uint16_t m = native_bf16_from_f32(r1);
        const float r2 = r1 - f32_from_bf16(m);
        hi[j] = h;
        mid[j] = m;
        lo[j] = native_bf16_from_f32(r2);
    }
}

__global__ void unpack_expert_fast(const uint8_t* __restrict__ blob, const float* __restrict__ x,
                                   const int32_t* __restrict__ rows, uint16_t* __restrict__ w,
                                   uint16_t* __restrict__ act) {
    constexpr int groups_per_matrix = kElements / 32;
    constexpr int weight_groups = 2 * groups_per_matrix;
    const int i = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (i < weight_groups) {
        unpack_expert_weight_group(blob, i, w);
    } else {
        const int j = i - weight_groups;
        const float v = x[(size_t) rows[j / kLatent] * kLatent + j % kLatent];
        act[j] = native_bf16_from_f32(v);
    }
}

__global__ void activation_bf16(const float* __restrict__ h, uint16_t* __restrict__ act) {
    const int i = (int) blockIdx.x * 256 + (int) threadIdx.x;
    const float cl = f32_from_bf16(native_bf16_from_f32(16.f * tanhf(h[i] / 16.f)));
    const float r = cl > 0.f ? cl : 0.f;
    act[i] = native_bf16_from_f32(r * r);
}

__global__ void activation_bf16_sum3(const float* __restrict__ h, int elements, uint16_t* __restrict__ act) {
    const int i = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (i >= elements) return;
    const float v = __fadd_rn(__fadd_rn(h[i], h[elements + i]), h[2 * elements + i]);
    const float cl = f32_from_bf16(native_bf16_from_f32(16.f * tanhf(v / 16.f)));
    const float r = cl > 0.f ? cl : 0.f;
    act[i] = native_bf16_from_f32(r * r);
}

__global__ void combine_kernel(const int32_t* __restrict__ order, const float* __restrict__ weights, const float* __restrict__ partials, int rows, int topk,
                               int latent, float* __restrict__ out) {
    const size_t total = (size_t) rows * (size_t) latent;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
        const int r = (int) (i / (size_t) latent), c = (int) (i % (size_t) latent);
        float total_acc = 0.f;
        for (int s = 0; s < topk; ++s) {
            const size_t e = (size_t) r * (size_t) topk + (size_t) s;
            const size_t p = order ? (size_t) order[e] : e;
            total_acc = __fmaf_rn(weights[e], partials[p * (size_t) latent + (size_t) c], total_acc);
        }
        out[i] = total_acc;
    }
}

template <int NWARPS>
__device__ __forceinline__ void plan_sync() {
    if constexpr (NWARPS == 1)
        __syncwarp();
    else
        __syncthreads();
}

template <int NWARPS>
__global__ void device_plan_kernel(const int32_t* __restrict__ ids, int n_entries, int topk, int n_experts, int seq,
                                   const int32_t* __restrict__ res_layer, const uint64_t* __restrict__ slot_ptrs,
                                   int n_slots, DeviceMoeLayerPlan* plan, MoeLayerMailbox* mb,
                                   const float* __restrict__ x, int rows, int latent) {
    constexpr int kPlanThreads = NWARPS * 32;
    __shared__ __align__(16) int32_t s_ids[kDevMoeMaxEntries];
    __shared__ __align__(16) int32_t s_slot[kDevMoeMaxEntries];
    __shared__ __align__(16) int32_t s_kind[kDevMoeMaxEntries];
    __shared__ __align__(16) int32_t s_pos[kDevMoeMaxEntries];
    __shared__ __align__(16) int32_t s_count[kDevMoeMaxEntries];
    __shared__ __align__(16) int32_t s_first_pos[kDevMoeMaxEntries];
    __shared__ __align__(16) int32_t s_first[kDevMoeMaxEntries];
    __shared__ int32_t s_warp[NWARPS][4];
    const int tid = (int) threadIdx.x;
    if (tid < n_entries) {
        const int e = ids[tid];
        s_ids[tid] = e;
        const int slot = (e >= 0 && e < n_experts) ? res_layer[e] : -1;
        s_slot[tid] = slot;
        s_kind[tid] = (slot >= 0 && slot < n_slots && slot_ptrs[slot] != 0) ? 0 : 1;
    }
    plan_sync<NWARPS>();
    if (tid < n_entries) {
        const int e = s_ids[tid];
        const int kd = s_kind[tid];
        int pos = 0, count = 0, first_pos = 0;
        bool first = true;
        int j = 0;
        for (; j + 3 < n_entries; j += 4) {
            const int4 kj = *reinterpret_cast<const int4*>(s_kind + j);
            const int4 ej = *reinterpret_cast<const int4*>(s_ids + j);
            const int ks[4] = {kj.x, kj.y, kj.z, kj.w};
            const int es[4] = {ej.x, ej.y, ej.z, ej.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int jj = j + k;
                const bool same = ks[k] == kd;
                const bool eq = same && es[k] == e;
                const bool before = es[k] < e || (eq && jj < tid);
                pos += same && before;
                count += eq;
                first = first && !(eq && jj < tid);
                first_pos += ks[k] == 0 && es[k] < e;
            }
        }
        for (; j < n_entries; ++j) {
            const int kj = s_kind[j];
            const int ej = s_ids[j];
            const bool same = kj == kd;
            const bool eq = same && ej == e;
            const bool before = ej < e || (eq && j < tid);
            pos += same && before;
            count += eq;
            first = first && !(eq && j < tid);
            first_pos += kj == 0 && ej < e;
        }
        s_pos[tid] = pos;
        s_count[tid] = count;
        s_first_pos[tid] = first_pos;
        s_first[tid] = first ? 1 : 0;
    }
    plan_sync<NWARPS>();
    int lv = 0, lc = 0, lt = 0, lg = 0;
    if (tid < n_entries) {
        const int e = s_ids[tid];
        const int kd = s_kind[tid];
        const int pos = s_pos[tid];
        const int count = s_count[tid];
        plan->kind[tid] = kd;
        plan->order[tid] = pos;
        mb->ids[tid] = e;
        mb->kind[tid] = kd;
        if (kd == 0) {
            lv = 1;
            if (s_first[tid]) lt = (count + kDevMoeTaskRows - 1) / kDevMoeTaskRows;
            plan->vram_rows[pos] = tid / topk;
            const int first_pos = s_first_pos[tid];
            const int offset = pos - first_pos;
            if ((offset % kDevMoeTaskRows) == 0) {
                int g = 0, j = 0;
                for (; j + 3 < n_entries; j += 4) {
                    const int4 kj = *reinterpret_cast<const int4*>(s_kind + j);
                    const int4 fj = *reinterpret_cast<const int4*>(s_first + j);
                    const int4 ej = *reinterpret_cast<const int4*>(s_ids + j);
                    const int4 cj = *reinterpret_cast<const int4*>(s_count + j);
                    const int ks[4] = {kj.x, kj.y, kj.z, kj.w};
                    const int fs[4] = {fj.x, fj.y, fj.z, fj.w};
                    const int es[4] = {ej.x, ej.y, ej.z, ej.w};
                    const int cs[4] = {cj.x, cj.y, cj.z, cj.w};
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const bool hit = ks[k] == 0 && fs[k] && es[k] < e;
                        g += hit ? (cs[k] + kDevMoeTaskRows - 1) / kDevMoeTaskRows : 0;
                    }
                }
                for (; j < n_entries; ++j) {
                    if (s_kind[j] == 0 && s_first[j] && s_ids[j] < e)
                        g += (s_count[j] + kDevMoeTaskRows - 1) / kDevMoeTaskRows;
                }
                g += offset / kDevMoeTaskRows;
                plan->vram_blobs[g] = slot_ptrs[s_slot[tid]];
                plan->vram_start[g] = first_pos + offset;
                plan->vram_count[g] = min(kDevMoeTaskRows, count - offset);
            }
        } else {
            lc = 1;
            if (s_first[tid]) lg = 1;
            mb->cpu_rows[pos] = tid / topk;
            mb->cpu_selection[pos] = tid;
            if (s_first[tid]) {
                int g = 0, j = 0;
                for (; j + 3 < n_entries; j += 4) {
                    const int4 kj = *reinterpret_cast<const int4*>(s_kind + j);
                    const int4 fj = *reinterpret_cast<const int4*>(s_first + j);
                    const int4 ej = *reinterpret_cast<const int4*>(s_ids + j);
                    const int ks[4] = {kj.x, kj.y, kj.z, kj.w};
                    const int fs[4] = {fj.x, fj.y, fj.z, fj.w};
                    const int es[4] = {ej.x, ej.y, ej.z, ej.w};
#pragma unroll
                    for (int k = 0; k < 4; ++k) g += ks[k] == 1 && fs[k] && es[k] < e;
                }
                for (; j < n_entries; ++j) g += s_kind[j] == 1 && s_first[j] && s_ids[j] < e;
                mb->cpu_group_expert[g] = e;
                mb->cpu_group_offset[g] = pos;
                mb->cpu_group_count[g] = count;
            }
        }
    }
    lv = warp_sum_int(lv);
    lc = warp_sum_int(lc);
    lt = warp_sum_int(lt);
    lg = warp_sum_int(lg);
    if ((tid & 31) == 0) {
        const int w = tid >> 5;
        s_warp[w][0] = lv;
        s_warp[w][1] = lc;
        s_warp[w][2] = lt;
        s_warp[w][3] = lg;
    }
    plan_sync<NWARPS>();
    if (tid == 0) {
        int nv = 0, ntasks = 0, nc = 0, ng = 0;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            nv += s_warp[w][0];
            nc += s_warp[w][1];
            ntasks += s_warp[w][2];
            ng += s_warp[w][3];
        }
        plan->n_entries = n_entries;
        plan->n_vram = nv;
        plan->n_vram_tasks = ntasks;
        plan->n_cpu = nc;
        plan->n_cpu_groups = ng;
        plan->wait_release = 0;
        mb->n_entries = n_entries;
        mb->n_cpu = nc;
        mb->n_cpu_groups = ng;
    }
    int nc = 0;
#pragma unroll
    for (int w = 0; w < NWARPS; ++w) nc += s_warp[w][1];
    if (nc > 0) {
        const int total4 = rows * latent / 4;
        for (int i = tid; i < total4; i += kPlanThreads)
            reinterpret_cast<float4*>(mb->x)[i] = reinterpret_cast<const float4*>(x)[i];
    }
    __threadfence_system();
    plan_sync<NWARPS>();
    if (tid == 0) {
        *(volatile uint32_t*) &mb->ready = (uint32_t) seq;
        __threadfence_system();
    }
}

__global__ void device_wait_kernel(const int32_t* __restrict__ n_cpu, const volatile uint32_t* __restrict__ ack,
                                   uint32_t seq) {
    if ((int) threadIdx.x == 0) {
        if (*n_cpu > 0) {
            unsigned int ns = 64;
            while (*ack < seq) {
                __nanosleep(ns);
                if (ns < 512) ns <<= 1;
            }
            __threadfence_system();
        }
    }
}

__device__ __forceinline__ void wait_cpu_partials(const int32_t* __restrict__ n_cpu,
                                                  const volatile uint32_t* __restrict__ ack, uint32_t seq,
                                                  uint32_t* __restrict__ release) {
    if (n_cpu == nullptr || *n_cpu <= 0) return;
    if (release != nullptr && !(blockIdx.x == 0 && blockIdx.y == 0)) {
        if ((int) threadIdx.x == 0) {
            while (atomicAdd(release, 0u) < seq) __nanosleep(128);
            __threadfence();
        }
        __syncthreads();
        return;
    }
    if ((int) threadIdx.x == 0) {
        unsigned int ns = 64;
        while (*ack < seq) {
            __nanosleep(ns);
            if (ns < 512) ns <<= 1;
        }
        __threadfence_system();
        if (release != nullptr) atomicExch(release, seq);
    }
    __syncthreads();
}

__global__ void combine_dev_kernel(const int32_t* __restrict__ order, const int32_t* __restrict__ kind,
                                   const float* __restrict__ weights, const float* __restrict__ partials,
                                   const float* __restrict__ cpu_partials_m, int rows, int topk, int latent,
                                   float* __restrict__ out, const int32_t* __restrict__ n_cpu,
                                   const volatile uint32_t* __restrict__ ack, uint32_t seq,
                                   uint32_t* __restrict__ release) {
    wait_cpu_partials(n_cpu, ack, seq, release);
    const int cols4 = latent / 4;
    const size_t total4 = (size_t) rows * (size_t) cols4;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total4; i += (size_t) gridDim.x * blockDim.x) {
        const int r = (int) (i / (size_t) cols4);
        const int c = (int) (i % (size_t) cols4) * 4;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int s = 0; s < topk; ++s) {
            const int e = r * topk + s;
            const int p = order[e];
            const float4 v = kind[e] == 0
                                 ? *reinterpret_cast<const float4*>(partials + (size_t) p * latent + c)
                                 : __ldcv(reinterpret_cast<const float4*>(cpu_partials_m + (size_t) p * latent + c));
            acc.x = __fmaf_rn(weights[e], v.x, acc.x);
            acc.y = __fmaf_rn(weights[e], v.y, acc.y);
            acc.z = __fmaf_rn(weights[e], v.z, acc.z);
            acc.w = __fmaf_rn(weights[e], v.w, acc.w);
        }
        *reinterpret_cast<float4*>(out + (size_t) r * latent + c) = acc;
    }
}

constexpr int kCombineDevBlock = 64;

// Load all ten partial vectors before the ordered FMA chain so independent loads overlap without changing
// the per-column rounding order.
__global__ void combine_dev_topk10_kernel(const int32_t* __restrict__ order, const int32_t* __restrict__ kind,
                                          const float* __restrict__ weights, const float* __restrict__ partials,
                                          const float* __restrict__ cpu_partials_m, int latent,
                                          float* __restrict__ out, const int32_t* __restrict__ n_cpu,
                                          const volatile uint32_t* __restrict__ ack, uint32_t seq,
                                          uint32_t* __restrict__ release) {
    wait_cpu_partials(n_cpu, ack, seq, release);
    const int c = (int) blockIdx.x * kCombineDevBlock + (int) threadIdx.x;
    if (c >= latent) return;
    const int base = (int) blockIdx.y * 10;
    int p[10];
    float w[10];
    bool cpu[10];
#pragma unroll
    for (int s = 0; s < 10; ++s) {
        const int e = base + s;
        p[s] = order[e];
        w[s] = weights[e];
        cpu[s] = kind[e] != 0;
    }
    float v[10];
#pragma unroll
    for (int s = 0; s < 10; ++s) {
        const float* ptr = (cpu[s] ? cpu_partials_m : partials) + (size_t) p[s] * latent + c;
        v[s] = cpu[s] ? __ldcv(ptr) : *ptr;
    }
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < 10; ++s) acc = __fmaf_rn(w[s], v[s], acc);
    out[(size_t) (int) blockIdx.y * latent + c] = acc;
}

}  // namespace

void mxfp4_expert_w1_group(const uint64_t* blob_ptrs, const int32_t* rows, int start, int count, const float* x_rows,
                           float* h_group, int latent, int hidden, void* stream) {
    if (count <= 0 || latent != 768 || hidden != 4096) return;
    launch_group<false>(blob_ptrs + start, rows + start, count, x_rows, h_group, stream);
    check("mxfp4 w1 group");
}

void mxfp4_expert_w2_group(const uint64_t* blob_ptrs, const int32_t* entries, int start, int count, const float* h_group,
                           float* partials, int latent, int hidden, void* stream) {
    if (count <= 0 || latent != 768 || hidden != 4096) return;
    launch_group<true>(blob_ptrs + start, entries + start, count, h_group, partials, stream);
    check("mxfp4 w2 group");
}

bool mxfp4_prefill_fast(void* handle, const uint8_t* blob, const float* x, const int32_t* rows, int n,
                        uint16_t* scratch, float* hidden, int hidden_rows, float* out, void* stream) {
    if (n <= 0 || n > hidden_rows) return false;
    uint16_t* act = scratch + 2 * kElements;
    const int threads = 2 * kElements / 32 + n * kLatent;
    unpack_expert_fast<<<(threads + 255) / 256, 256, 0, (cudaStream_t) stream>>>(blob, x, rows, scratch, act);
    check("unpack_expert_fast");
    const float alpha = 1.f;
    auto gemm = [&](const uint16_t* w, int k, int m, const uint16_t* a, float beta, float* y, int cols) {
        return cublasGemmEx((cublasHandle_t) handle, CUBLAS_OP_T, CUBLAS_OP_N, m, cols, k, &alpha, w, CUDA_R_16BF, k,
                            a, CUDA_R_16BF, k, &beta, y, CUDA_R_32F, m, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
    };
    if (!gemm(scratch, kLatent, kHidden, act, 0.f, hidden, n)) return false;
    activation_bf16<<<n * kHidden / 256, 256, 0, (cudaStream_t) stream>>>(hidden, act);
    check("activation_bf16");
    return gemm(scratch + kElements, kHidden, kLatent, act, 0.f, out, n);
}

bool mxfp4_prefill_precise(void* handle, const uint8_t* blob, const float* x, const int32_t* rows, int n,
                           uint16_t* scratch, float* hidden, int hidden_rows, float* out, void* stream) {
    // Three BF16 terms of the FP32 input recover its precision; w2's input is already the reference's
    // BF16-rounded activation. Weights unpack to exact BF16 values.
    uint16_t* act_hi = scratch + 2 * kElements;
    uint16_t* act_mid = act_hi + (size_t) n * kLatent;
    uint16_t* act_lo = act_mid + (size_t) n * kLatent;
    const int threads = 2 * kElements / 32 + n * kLatent;
    unpack_expert_precise<<<(threads + 255) / 256, 256, 0, (cudaStream_t) stream>>>(
        blob, x, rows, scratch, act_hi, act_mid, act_lo);
    check("unpack_expert_precise");
    const float alpha = 1.f;
    auto gemm = [&](const uint16_t* w, int k, int m, const uint16_t* act, float beta, float* y, int cols) {
        return cublasGemmEx((cublasHandle_t) handle, CUBLAS_OP_T, CUBLAS_OP_N, m, cols, k, &alpha, w, CUDA_R_16BF, k,
                            act, CUDA_R_16BF, k, &beta, y, CUDA_R_32F, m, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
    };
    if (n * 3 <= hidden_rows) {
        if (!gemm(scratch, kLatent, kHidden, act_hi, 0.f, hidden, 3 * n)) return false;
        const int elements = n * kHidden;
        activation_bf16_sum3<<<(elements + 255) / 256, 256, 0, (cudaStream_t) stream>>>(hidden, elements, act_hi);
        check("activation_bf16_sum3");
        return gemm(scratch + kElements, kHidden, kLatent, act_hi, 0.f, out, n);
    }
    if (!gemm(scratch, kLatent, kHidden, act_hi, 0.f, hidden, n)) return false;
    if (!gemm(scratch, kLatent, kHidden, act_mid, 1.f, hidden, n)) return false;
    if (!gemm(scratch, kLatent, kHidden, act_lo, 1.f, hidden, n)) return false;
    activation_bf16<<<n * kHidden / 256, 256, 0, (cudaStream_t) stream>>>(hidden, act_hi);
    check("activation_bf16");
    return gemm(scratch + kElements, kHidden, kLatent, act_hi, 0.f, out, n);
}

void mxfp4_expert_combine(const int32_t* order, const float* weights, const float* partials, int rows, int topk, int latent, float* out,
                          void* stream) {
    if (rows <= 0 || topk <= 0 || latent <= 0) return;
    const size_t total = (size_t) rows * (size_t) latent;
    const unsigned blocks = (unsigned) std::min<size_t>(65535, (total + 255) / 256);
    combine_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(order, weights, partials, rows, topk, latent, out);
    check("mxfp4 combine");
}

void mxfp4_device_plan(const int32_t* ids, int rows, int topk, int n_experts, int seq, const int32_t* res_layer,
                       const uint64_t* slot_ptrs, int n_slots, DeviceMoeLayerPlan* plan, MoeLayerMailbox* mailbox_m,
                       const float* x, int latent, void* stream) {
    const int entries = rows * topk;
    if (entries <= 0 || entries > kDevMoeMaxEntries || latent != kDevMoeLatent) return;
    if (entries <= 32)
        device_plan_kernel<1><<<1, 32, 0, (cudaStream_t) stream>>>(
            ids, entries, topk, n_experts, seq, res_layer, slot_ptrs, n_slots, plan, mailbox_m, x, rows, latent);
    else
        device_plan_kernel<8><<<1, 256, 0, (cudaStream_t) stream>>>(
            ids, entries, topk, n_experts, seq, res_layer, slot_ptrs, n_slots, plan, mailbox_m, x, rows, latent);
    check("mxfp4 device plan");
}

void mxfp4_expert_w1_group_dev(const uint64_t* blob_ptrs, const int32_t* rows, const int32_t* count_dev,
                               const float* x_rows, float* h_group, int latent, int hidden, int max_entries,
                               void* stream) {
    if (latent != 768 || hidden != 4096 || max_entries <= 0) return;
    launch_group_dev<false>(blob_ptrs, rows, count_dev, x_rows, h_group, max_entries, stream);
    check("mxfp4 w1 group dev");
}

void mxfp4_expert_w2_group_dev(const uint64_t* blob_ptrs, const int32_t* entries, const int32_t* count_dev,
                               const float* h_group, float* partials, int latent, int hidden, int max_entries,
                               void* stream) {
    if (latent != 768 || hidden != 4096 || max_entries <= 0) return;
    launch_group_dev<true>(blob_ptrs, entries, count_dev, h_group, partials, max_entries, stream);
    check("mxfp4 w2 group dev");
}

void mxfp4_device_wait(const int32_t* count_cpu_dev, const uint32_t* ack_dev, uint32_t seq, void* stream) {
    device_wait_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(count_cpu_dev, ack_dev, seq);
    check("mxfp4 device wait");
}

void mxfp4_expert_combine_dev(const int32_t* order, const int32_t* kind, const float* weights, const float* partials,
                              const float* cpu_partials_m, int rows, int topk, int latent, float* out, void* stream) {
    if (rows <= 0 || topk <= 0 || latent <= 0) return;
    if (topk == 10 && (latent & 3) == 0 && rows <= 65535) {
        const unsigned bx = (unsigned) ((latent + kCombineDevBlock - 1) / kCombineDevBlock);
        combine_dev_topk10_kernel<<<dim3(bx, (unsigned) rows), kCombineDevBlock, 0, (cudaStream_t) stream>>>(
            order, kind, weights, partials, cpu_partials_m, latent, out, nullptr, nullptr, 0, nullptr);
        check("mxfp4 combine dev");
        return;
    }
    const size_t total4 = (size_t) rows * (size_t) (latent / 4);
    const unsigned blocks = (unsigned) std::min<size_t>(65535, (total4 + 255) / 256);
    combine_dev_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(order, kind, weights, partials, cpu_partials_m, rows,
                                                                 topk, latent, out, nullptr, nullptr, 0, nullptr);
    check("mxfp4 combine dev");
}

void mxfp4_expert_combine_dev_wait(const int32_t* order, const int32_t* kind, const float* weights,
                                   const float* partials, const float* cpu_partials_m, int rows, int topk, int latent,
                                   float* out, const int32_t* count_cpu_dev, const uint32_t* ack_dev, uint32_t seq,
                                   uint32_t* release_dev, void* stream) {
    if (rows <= 0 || topk <= 0 || latent <= 0) return;
    if (topk == 10 && (latent & 3) == 0 && rows <= 65535) {
        const unsigned bx = (unsigned) ((latent + kCombineDevBlock - 1) / kCombineDevBlock);
        combine_dev_topk10_kernel<<<dim3(bx, (unsigned) rows), kCombineDevBlock, 0, (cudaStream_t) stream>>>(
            order, kind, weights, partials, cpu_partials_m, latent, out, count_cpu_dev, ack_dev, seq, release_dev);
        check("mxfp4 combine dev wait");
        return;
    }
    const size_t total4 = (size_t) rows * (size_t) (latent / 4);
    const unsigned blocks = (unsigned) std::min<size_t>(65535, (total4 + 255) / 256);
    combine_dev_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(order, kind, weights, partials, cpu_partials_m, rows,
                                                                 topk, latent, out, count_cpu_dev, ack_dev, seq, release_dev);
    check("mxfp4 combine dev wait");
}

}  // namespace halo::models::mistral5::kernels
