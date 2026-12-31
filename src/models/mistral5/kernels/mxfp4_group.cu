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
                const uint8_t code = (uint8_t) __ldcs(reinterpret_cast<const char*>(codes[o] + b));
                const float2 wv = lut[code];
                lo = wv.x;
                hi = wv.y;
            } else {
                const uint8_t code = (uint8_t) __ldcs(reinterpret_cast<const char*>(codes[o] + b));
                e2m1x2_f32(code, lo, hi);
            }
            const float sc = group_scale((uint8_t) __ldcs(reinterpret_cast<const char*>(scales[o] + (b >> 4))));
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

template <int TOPK>
__global__ void combine_kernel(const int32_t* __restrict__ order, const float* __restrict__ weights, const float* __restrict__ partials, int rows, int topk,
                               int latent, float* __restrict__ out) {
    const int count = TOPK > 0 ? TOPK : topk;
    for (int r = (int) blockIdx.y; r < rows; r += (int) gridDim.y) {
        for (int c = (int) blockIdx.x * blockDim.x + (int) threadIdx.x; c < latent;
             c += (int) gridDim.x * blockDim.x) {
            float total_acc = 0.f;
            #pragma unroll
            for (int s = 0; s < count; ++s) {
                const size_t e = (size_t) r * (size_t) topk + (size_t) s;
                const size_t p = order ? (size_t) order[e] : e;
                total_acc = __fmaf_rn(weights[e], partials[p * (size_t) latent + (size_t) c], total_acc);
            }
            out[(size_t) r * (size_t) latent + (size_t) c] = total_acc;
        }
    }
}

constexpr int kPlanThreads = 256;
static_assert(kPlanThreads >= kDevMoeMaxEntries);

__global__ void device_plan_kernel(const int32_t* __restrict__ ids, int n_entries, int topk, int n_experts, int seq,
                                   const int32_t* __restrict__ res_layer, const uint64_t* __restrict__ slot_ptrs,
                                   int n_slots, DeviceMoeLayerPlan* plan, MoeLayerMailbox* mb,
                                   const float* __restrict__ x, int rows, int latent) {
    constexpr int words = (kDevMoeMaxEntries + 31) / 32;
    __shared__ int expert[kDevMoeMaxEntries], kind[kDevMoeMaxEntries];
    __shared__ unsigned heads[2][words];
    const int tid = threadIdx.x;
    const bool active = tid < n_entries;
    const int e = active ? ids[tid] : -1;
    const int slot = e >= 0 && e < n_experts ? res_layer[e] : -1;
    const uint64_t ptr = slot >= 0 && slot < n_slots ? slot_ptrs[slot] : 0;
    const int cpu = ptr == 0;
    if (tid < words) heads[0][tid] = heads[1][tid] = 0;
    if (active) {
        expert[tid] = mb->ids[tid] = e;
        kind[tid] = mb->kind[tid] = plan->kind[tid] = cpu;
    }
    const int nc = __syncthreads_count(active && cpu);
    if (nc > 0) {
        for (int i = tid; i < rows * latent / 4; i += kPlanThreads)
            reinterpret_cast<float4*>(mb->x)[i] = reinterpret_cast<const float4*>(x)[i];
    }
    int pos = 0, count = 0;
    bool head = false;
    if (active) {
        int before = 0, offset = 0;
#pragma unroll 4
        for (int j = 0; j < n_entries; ++j) {
            const int other = expert[j];
            before += kind[j] == cpu && other < e;
            offset += other == e && j < tid;
            count += other == e;
        }
        pos = before + offset;
        // Mark task boundaries in sorted order. GPU runs can span several tasks.
        head = cpu ? offset == 0 : offset % kDevMoeTaskRows == 0;
        if (head) atomicOr(&heads[cpu][pos / 32], 1u << (pos & 31));
        plan->order[tid] = pos;
        if (cpu) {
            mb->cpu_rows[pos] = tid / topk;
            mb->cpu_selection[pos] = tid;
        } else {
            plan->vram_rows[pos] = tid / topk;
            count -= offset;
        }
    }
    __syncthreads();
    if (head) {
        int g = 0;
#pragma unroll
        for (int j = 0; j < words; ++j) {
            const unsigned mask = j < pos / 32 ? ~0u : j == pos / 32 ? (1u << (pos & 31)) - 1 : 0;
            g += __popc(heads[cpu][j] & mask);
        }
        if (cpu) {
            mb->cpu_group_expert[g] = e;
            mb->cpu_group_offset[g] = pos;
            mb->cpu_group_count[g] = count;
        } else {
            plan->vram_blobs[g] = ptr;
            plan->vram_start[g] = pos;
            plan->vram_count[g] = min(kDevMoeTaskRows, count);
        }
    }
    if (tid == 0) {
        int ng = 0, nt = 0;
#pragma unroll
        for (int j = 0; j < words; ++j) {
            nt += __popc(heads[0][j]);
            ng += __popc(heads[1][j]);
        }
        plan->n_entries = mb->n_entries = n_entries;
        plan->n_vram = n_entries - nc;
        plan->n_vram_tasks = nt;
        plan->n_cpu = mb->n_cpu = nc;
        plan->n_cpu_groups = mb->n_cpu_groups = ng;
        plan->wait_release = 0;
    }
    __threadfence_system();
    __syncthreads();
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
    const int c4 = (int) blockIdx.x * blockDim.x + (int) threadIdx.x;
    if (c4 >= cols4) return;
    const int c = c4 * 4;
    for (int r = (int) blockIdx.y; r < rows; r += (int) gridDim.y) {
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

constexpr int kCombineDevBlock = 256;

// Load all ten partial vectors before the ordered FMA chain so independent loads overlap without changing
// the per-column rounding order.
__global__ void combine_dev_topk10_kernel(const int32_t* __restrict__ order, const int32_t* __restrict__ kind,
                                          const float* __restrict__ weights, const float* __restrict__ partials,
                                          const float* __restrict__ cpu_partials_m, int latent,
                                          float* __restrict__ out, const int32_t* __restrict__ n_cpu,
                                          const volatile uint32_t* __restrict__ ack, uint32_t seq,
                                          uint32_t* __restrict__ release) {
    wait_cpu_partials(n_cpu, ack, seq, release);
    __shared__ int sp[10];
    __shared__ float sw[10];
    __shared__ int scpu[10];
    if ((int) threadIdx.x < 10) {
        const int e = (int) blockIdx.y * 10 + (int) threadIdx.x;
        sp[threadIdx.x] = order[e];
        sw[threadIdx.x] = weights[e];
        scpu[threadIdx.x] = kind[e] != 0;
    }
    __syncthreads();
    const int c = (int) blockIdx.x * kCombineDevBlock + (int) threadIdx.x;
    if (c >= latent) return;
    float v[10];
#pragma unroll
    for (int s = 0; s < 10; ++s) {
        const float* ptr = (scpu[s] ? cpu_partials_m : partials) + (size_t) sp[s] * latent + c;
        v[s] = scpu[s] ? __ldcv(ptr) : *ptr;
    }
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < 10; ++s) acc = __fmaf_rn(sw[s], v[s], acc);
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
    const unsigned bx = (unsigned) ((latent + 255) / 256);
    const unsigned by = (unsigned) std::min<int>(rows, 65535);
    if (topk == 10)
        combine_kernel<10><<<dim3(bx, by), 256, 0, (cudaStream_t) stream>>>(order, weights, partials, rows, topk,
                                                                            latent, out);
    else
        combine_kernel<0><<<dim3(bx, by), 256, 0, (cudaStream_t) stream>>>(order, weights, partials, rows, topk,
                                                                           latent, out);
    check("mxfp4 combine");
}

void mxfp4_device_plan(const int32_t* ids, int rows, int topk, int n_experts, int seq, const int32_t* res_layer,
                       const uint64_t* slot_ptrs, int n_slots, DeviceMoeLayerPlan* plan, MoeLayerMailbox* mailbox_m,
                       const float* x, int latent, void* stream) {
    const int entries = rows * topk;
    if (entries <= 0 || entries > kDevMoeMaxEntries || latent != kDevMoeLatent) return;
    device_plan_kernel<<<1, kPlanThreads, 0, (cudaStream_t) stream>>>(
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
    const int cols4 = latent / 4;
    if (cols4 <= 0) return;
    const unsigned threads = (unsigned) std::min(256, ((cols4 + 31) / 32) * 32);
    const unsigned bx = (unsigned) ((cols4 + (int) threads - 1) / (int) threads);
    const unsigned by = (unsigned) std::min<int>(rows, 65535);
    combine_dev_kernel<<<dim3(bx, by), threads, 0, (cudaStream_t) stream>>>(
        order, kind, weights, partials, cpu_partials_m, rows, topk, latent, out, nullptr, nullptr, 0, nullptr);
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
    const int cols4 = latent / 4;
    if (cols4 <= 0) return;
    const unsigned threads = (unsigned) std::min(256, ((cols4 + 31) / 32) * 32);
    const unsigned bx = (unsigned) ((cols4 + (int) threads - 1) / (int) threads);
    const unsigned by = (unsigned) std::min<int>(rows, 65535);
    combine_dev_kernel<<<dim3(bx, by), threads, 0, (cudaStream_t) stream>>>(
        order, kind, weights, partials, cpu_partials_m, rows, topk, latent, out, count_cpu_dev, ack_dev, seq,
        release_dev);
    check("mxfp4 combine dev wait");
}

}  // namespace halo::models::mistral5::kernels
