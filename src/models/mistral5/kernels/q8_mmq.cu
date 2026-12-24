// src/models/mistral5/kernels/q8_mmq.cu - the Q8_0-only MMQ host surface for Mistral5 prompt projections.
#include "halo/prefill/moe_mmq.hpp"

#include "mmq/mmq.cuh"
#include "mmq/quantize.cuh"

#include "halo/kernels/bf16_bits.hpp"
#include "halo/log.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace halo::prefill::mmq {
namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        halo::log::error("halo", "prefill mmq q8: %s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

int64_t pad512(int64_t n) { return (n + 511) / 512 * 512; }

__global__ void iota_kernel(int32_t* dst, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = (int32_t) i;
}

// Exact-width activations to the D4 MMQ Q8_1 layout (the layout Q8_0 weights multiply against).
template <bool BF16>
__global__ void quantize_mmq_q8_1_exact_kernel(const void* __restrict__ x, void* __restrict__ vy,
                                               int64_t cols, int64_t rows) {
    const int64_t row = blockIdx.x;
    const int64_t k_block = blockIdx.y;
    const int64_t iqs = (int64_t) threadIdx.x * 4;
    const int64_t i0 = k_block * QK8_1_MMQ + iqs;
    float4 xi = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (BF16) {
        const uint16_t* src = (const uint16_t*) x + row * cols + i0;
        xi.x = halo::kernels::f32_from_bf16(src[0]);
        xi.y = halo::kernels::f32_from_bf16(src[1]);
        xi.z = halo::kernels::f32_from_bf16(src[2]);
        xi.w = halo::kernels::f32_from_bf16(src[3]);
    } else {
        xi = reinterpret_cast<const float4*>(x)[(row * cols + i0) / 4];
    }
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));

    char4 q = make_char4(0, 0, 0, 0);
    float d = 0.f;
    if (amax > 0.f) {
        const float d_inv = 127.0f / amax;
        q.x = (char) roundf(xi.x * d_inv);
        q.y = (char) roundf(xi.y * d_inv);
        q.z = (char) roundf(xi.z * d_inv);
        q.w = (char) roundf(xi.w * d_inv);
        d = 1.0f / d_inv;
    }

    block_q8_1_mmq* y = (block_q8_1_mmq*) vy;
    const int64_t ib = k_block * rows + row;
    char4* yqs4 = (char4*) y[ib].qs;
    yqs4[iqs / 4] = q;
    if (iqs % 32 == 0) y[ib].d4[iqs / 32] = d;
}

}  // namespace

bool built() { return true; }

bool supported(int t) { return (ggml_type) t == GGML_TYPE_Q8_0; }

bool fits(int t, int64_t w_rows) {
    if (!supported(t)) return false;
    const bool fallback = w_rows % 128 != 0;
    const ggml_cuda_device_info& info = ggml_cuda_info();
    for (int id = 0; id < info.device_count; ++id) {
        const size_t smpbo = info.devices[id].smpbo;
        bool any = false;
        for (int J = 8; J <= 128 && !any; J += 8) {
            const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config(GGML_TYPE_Q8_0, J, fallback);
            any = c.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(c) <= smpbo;
        }
        if (!any) {
            halo::log::warn("halo", "prompt kernels: MMQ Q8_0 has no tile for %lld rows on GPU %d", (long long) w_rows,
                            id);
            return false;
        }
    }
    return info.device_count > 0;
}

size_t q8_bytes(int64_t rows, int64_t cols) {
    return (size_t) rows * (size_t) pad512(cols) * sizeof(block_q8_1_mmq) / (4 * QK8_1) +
           128 * sizeof(block_q8_1_mmq);
}

void quantize(const float* x, const int32_t* ids, void* xq, int t, int64_t cols, int64_t ld, int64_t rows,
              void* stream) {
    if (rows <= 0) return;
    if (t != GGML_TYPE_Q8_0) {
        halo::log::error("halo", "prefill mmq q8: unsupported type %d", t);
        std::abort();
    }
    quantize_mmq_q8_1_cuda(x, ids, xq, GGML_TYPE_Q8_0, cols, ld, rows * ld, rows * ld, pad512(cols), rows, 1, 1,
                           (cudaStream_t) stream);
    ck(cudaGetLastError(), "quantize");
}

void quantize_bf16(const uint16_t* x, void* xq, int64_t cols, int64_t rows, void* stream) {
    if (rows <= 0) return;
    if (cols <= 0 || (cols & 127) != 0) {
        halo::log::error("halo", "prefill mmq q8: quantize_bf16 width %lld is not a positive multiple of 128",
                         (long long) cols);
        std::abort();
    }
    const dim3 grid((unsigned) rows, (unsigned) (cols / 128), 1);
    quantize_mmq_q8_1_exact_kernel<true><<<grid, 32, 0, (cudaStream_t) stream>>>(x, xq, cols, rows);
    ck(cudaGetLastError(), "quantize_bf16");
}

void quantize_exact(const float* x, void* xq, int64_t cols, int64_t rows, void* stream) {
    if (rows <= 0) return;
    if (cols <= 0 || (cols & 127) != 0) {
        halo::log::error("halo", "prefill mmq q8: quantize_exact width %lld is not a positive multiple of 128",
                         (long long) cols);
        std::abort();
    }
    const dim3 grid((unsigned) rows, (unsigned) (cols / 128), 1);
    quantize_mmq_q8_1_exact_kernel<false><<<grid, 32, 0, (cudaStream_t) stream>>>(x, xq, cols, rows);
    ck(cudaGetLastError(), "quantize_exact");
}

void iota(int32_t* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    const int threads = 256;
    const int blocks = (int) ((n + threads - 1) / threads);
    iota_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(dst, n);
    ck(cudaGetLastError(), "iota");
}

void load(int t, int64_t w_rows) {
    if (t != GGML_TYPE_Q8_0) return;
    mul_mat_q_load<GGML_TYPE_Q8_0>(w_rows);
}

Context::Context() {
    int dev = 0;
    cudaGetDevice(&dev);
    ctx_ = new ggml_backend_cuda_context(dev);
}

Context::~Context() { delete (ggml_backend_cuda_context*) ctx_; }

void Context::run(const Product& p, void* stream) {
    if (p.n <= 0 || p.max_rows <= 0) return;
    if (p.type != GGML_TYPE_Q8_0) {
        halo::log::error("halo", "prefill mmq q8: unsupported product type %d", p.type);
        std::abort();
    }
    const int64_t bpr = p.w_cols / 32;
    const int64_t opt = p.opt_rows > 0 && p.opt_rows < p.max_rows ? p.opt_rows : p.max_rows;
    const mmq_args a = {(const char*) p.w, GGML_TYPE_Q8_0, (const int*) p.xq, p.ids, p.bounds, p.dst,
                        p.w_cols, p.w_rows, p.total_rows, bpr, p.total_rows, p.ld_dst,
                        p.n, p.n, (int64_t) (p.expert_bytes / ggml_type_size(GGML_TYPE_Q8_0)), 0, 0,
                        1, 1, 0, 0, 0, p.max_rows, opt};
    auto& ctx = *(ggml_backend_cuda_context*) ctx_;
    mul_mat_q_case<GGML_TYPE_Q8_0>(ctx, a, (cudaStream_t) stream);
    ck(cudaGetLastError(), "mul_mat_q");
}

}  // namespace halo::prefill::mmq
