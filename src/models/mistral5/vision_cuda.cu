// src/models/mistral5/vision_cuda.cu - the Pixtral vision encoder on one CUDA device.
#include "vision.hpp"

#include "halo/core/model_file.hpp"
#include "halo/kernels/bf16_bits.hpp"
#include "halo/log.hpp"
#include "halo/vision/mmproj.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace halo::models::mistral5::vision {
namespace {

using ::halo::kernels::bf16_from_f32;
using ::halo::kernels::f32_from_bf16;

constexpr int E = 2048;          // hidden size
constexpr int HEADS = 16;
constexpr int HEAD_DIM = 128;
constexpr int FFN = 6144;
constexpr int LAYERS = 30;
constexpr int PROJ = 3072;
constexpr int PATCH_DIM = 3 * 14 * 14;      // 588
constexpr int PATCH_DIM_PAD = 592;          // multiple of 8 for BF16 GEMM leading dims
constexpr int QB = 128;                     // attention query block
constexpr int CHUNK = 2048;                 // rows per linear chunk
constexpr size_t BLAS_WORKSPACE = 32ull << 20;
constexpr float EPS = 1e-5f;

size_t up256(size_t n) { return (n + 255) / 256 * 256; }

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ uint16_t f2bf(float f) { return ::halo::kernels::bf16_from_f32(f); }

__global__ void rmsnorm_bf16_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, int D, float eps,
                                    uint16_t* __restrict__ out) {
    __shared__ float red[8];
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    const uint16_t* xr = x + (size_t) row * D;
    float sq = 0.f;
    for (int i = tid; i < D; i += nt) {
        const float v = f32_from_bf16(xr[i]);
        sq += v * v;
    }
    sq = warp_sum(sq);
    if ((tid & 31) == 0) red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int i = 0; i < (nt >> 5); ++i) s += red[i];
        red[0] = rsqrtf(s / (float) D + eps);
    }
    __syncthreads();
    const float inv = red[0];
    uint16_t* yr = out + (size_t) row * D;
    for (int i = tid; i < D; i += nt) yr[i] = f2bf(f32_from_bf16(xr[i]) * inv * f32_from_bf16(w[i]));
}

__global__ void cast_f32_bf16_kernel(const float* __restrict__ in, uint16_t* __restrict__ out, int n) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i < n) out[i] = f2bf(in[i]);
}

__global__ void add_f32_bf16_kernel(uint16_t* __restrict__ x, const float* __restrict__ add, int n) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i < n) {
        // the linear layer's output is BF16 before the residual add (as the reference's F.linear returns)
        const float r = f32_from_bf16(f2bf(add[i]));
        x[i] = f2bf(f32_from_bf16(x[i]) + r);
    }
}

__global__ void rope_2d_kernel(uint16_t* __restrict__ q, uint16_t* __restrict__ k, int N, int width,
                               const float* __restrict__ freq) {
    const int idx = (int) blockIdx.x;          // token * HEADS + head
    if (idx >= N * HEADS) return;
    const int head = idx % HEADS;
    const int p = idx / HEADS;
    const int row = p / width, col = p % width;
    const int pair = (int) threadIdx.x;         // 0..63
    if (pair >= HEAD_DIM / 2) return;
    const float angle = (pair < 32 ? (float) row : (float) col) * freq[pair];
    float s, c;
    sincosf(angle, &s, &c);
    for (uint16_t* buf : {q, k}) {
        uint16_t* base = buf + (size_t) p * E + (size_t) head * HEAD_DIM + 2 * pair;
        const float x0 = f32_from_bf16(base[0]), x1 = f32_from_bf16(base[1]);
        base[0] = f2bf(x0 * c - x1 * s);
        base[1] = f2bf(x0 * s + x1 * c);
    }
}

__global__ void copy_head_kernel(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, int N, int head) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= N * HEAD_DIM) return;
    const int p = i / HEAD_DIM, d = i % HEAD_DIM;
    dst[(size_t) p * HEAD_DIM + d] = src[(size_t) p * E + (size_t) head * HEAD_DIM + d];
}

__global__ void copy_qblock_kernel(const uint16_t* __restrict__ q, uint16_t* __restrict__ dst, int head, int qb0,
                                   int m) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= m * HEAD_DIM) return;
    const int r = i / HEAD_DIM, d = i % HEAD_DIM;
    dst[i] = q[((size_t) qb0 + r) * E + (size_t) head * HEAD_DIM + d];
}

__global__ void softmax_rows_kernel(const float* __restrict__ scores, uint16_t* __restrict__ p, int M, int N, int ld) {
    __shared__ float red[8];
    __shared__ float sh_max, sh_sum;
    const int row = (int) blockIdx.x;
    if (row >= M) return;
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    const float* s = scores + (size_t) row * ld;
    float mx = -INFINITY;
    for (int j = tid; j < N; j += nt) mx = fmaxf(mx, s[j]);
    mx = warp_max(mx);
    if ((tid & 31) == 0) red[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float m = red[0];
        for (int i = 1; i < (nt >> 5); ++i) m = fmaxf(m, red[i]);
        sh_max = m;
    }
    __syncthreads();
    const float m = sh_max;
    float sum = 0.f;
    for (int j = tid; j < N; j += nt) sum += expf(s[j] - m);
    sum = warp_sum(sum);
    if ((tid & 31) == 0) red[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float v = 0.f;
        for (int i = 0; i < (nt >> 5); ++i) v += red[i];
        sh_sum = 1.0f / v;
    }
    __syncthreads();
    const float inv = sh_sum;
    uint16_t* pr = p + (size_t) row * ld;
    for (int j = tid; j < N; j += nt) pr[j] = f2bf(expf(s[j] - m) * inv);
    for (int j = N + tid; j < ld; j += nt) pr[j] = 0;
}

__global__ void cast_attn_out_kernel(const float* __restrict__ o, uint16_t* __restrict__ attn_out, int row0, int m,
                                     int head) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= m * HEAD_DIM) return;
    const int r = i / HEAD_DIM, d = i % HEAD_DIM;
    attn_out[((size_t) row0 + r) * E + (size_t) head * HEAD_DIM + d] = f2bf(o[i]);
}

__global__ void silu_mul_kernel(uint16_t* __restrict__ gate, const float* __restrict__ up, int n) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= n) return;
    const float g = f32_from_bf16(gate[i]);
    const float u = f32_from_bf16(f2bf(up[i]));
    const float silu = g / (1.0f + expf(-g));
    gate[i] = f2bf(silu * u);
}

__global__ void gelu_tanh_kernel(const float* __restrict__ in, uint16_t* __restrict__ out, int n) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= n) return;
    const float x = f32_from_bf16(f2bf(in[i]));
    const float k = 0.7978845608028654f;      // sqrt(2/pi)
    const float v = 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
    out[i] = f2bf(v);
}

inline void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        halo::log::error("halo mistral5", "vision %s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

}  // namespace

struct Encoder::Impl {
    halo::vision::Mmproj mp;
    bool opened = false;
    bool on_demand = false;
    bool mapped = false;
    halo::core::FileRange range;
    void* pinned = nullptr;
    size_t pinned_bytes = 0;
    std::vector<uint8_t> on_demand_bytes;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    std::string err;

    // device workspace
    uint16_t* wbuf = nullptr;
    size_t wbuf_bytes = 0;
    uint16_t *x = nullptr, *xnorm = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *attn_out = nullptr, *gate = nullptr;
    float *f32buf = nullptr, *scores = nullptr, *obuf = nullptr;
    uint16_t *p = nullptr, *khead = nullptr, *vhead = nullptr, *qblk = nullptr;
    float* freq = nullptr;
    uint8_t* blasws = nullptr;
    int cap_n = 0, cap_np = 0, cap_chunk = 0, cap_g = 0;
    size_t cap_f32 = 0;

    ~Impl() {
        close_map();
        if (pinned != nullptr) {
            (void) cudaFreeHost(pinned);
            pinned = nullptr;
            pinned_bytes = 0;
        }
        release();
        if (blas) cublasDestroy(blas);
        if (stream) cudaStreamDestroy(stream);
    }

    void fail(const std::string& s) { err = s; }

    template <class T>
    static void release_buf(T*& p) {
        if (p) { cudaFree((void*) p); p = nullptr; }
    }
    void release() {
        release_buf(wbuf);
        release_buf(x); release_buf(xnorm);
        release_buf(q); release_buf(k); release_buf(v); release_buf(attn_out);
        release_buf(gate);
        release_buf(f32buf); release_buf(scores); release_buf(obuf);
        release_buf(p); release_buf(khead); release_buf(vhead); release_buf(qblk);
        release_buf(freq); release_buf(blasws);
        cap_n = cap_np = cap_chunk = cap_g = 0; cap_f32 = 0; wbuf_bytes = 0;
    }

    bool open_map(std::string& e) {
        if (mapped) return true;
        if (!on_demand) {
            if (pinned == nullptr) {
                const uint64_t bytes = range.size();
                if (bytes == 0 || bytes > (uint64_t) std::numeric_limits<size_t>::max()) {
                    e = "vision/mmproj has an invalid size";
                    return false;
                }
                if (cudaHostAlloc(&pinned, (size_t) bytes, cudaHostAllocDefault) != cudaSuccess) {
                    (void) cudaGetLastError();
                    e = "cannot allocate the page-locked vision weight image";
                    return false;
                }
                pinned_bytes = (size_t) bytes;
                if (!halo::core::read_range_at(range, 0, pinned, bytes, e)) {
                    (void) cudaFreeHost(pinned);
                    pinned = nullptr;
                    pinned_bytes = 0;
                    return false;
                }
            }
            if (!mp.open_bytes((const uint8_t*) pinned, pinned_bytes, e, "pixtral")) return false;
        } else {
            if (!halo::core::read_range(range, on_demand_bytes, e)) return false;
            if (!mp.open_bytes(on_demand_bytes.data(), on_demand_bytes.size(), e, "pixtral")) return false;
        }
        const auto& hp = mp.hp();
        if (hp.patch != 14 || hp.embd != E || hp.ffn != FFN || hp.layers != LAYERS || hp.heads != HEADS ||
            hp.merge != 2 || hp.proj != PROJ) {
            e = "unexpected Pixtral projector hyper-parameters";
            return false;
        }
        mapped = true;
        return true;
    }

    void close_map() {
        if (!mapped) return;
        mp.release();
        std::vector<uint8_t>().swap(on_demand_bytes);
        mapped = false;
    }

    bool open(const halo::core::FileRange& r, bool on_demand_weights, std::string& e) {
        range = r;
        on_demand = on_demand_weights;
        if (!open_map(e)) return false;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
            cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS) {
            e = "cannot create the vision encoder's stream and product handle";
            return false;
        }
        if (on_demand) close_map();
        opened = true;
        return true;
    }

    size_t layer_w_bytes() const {
        size_t cur = 0;
        cur = up256(cur + 2 * E * 2);
        cur += up256((size_t) 4 * E * E * 2);
        cur += up256((size_t) 3 * FFN * E * 2);
        return cur;
    }
    size_t weights_need() const {
        const size_t layer = layer_w_bytes();
        const size_t merger = (size_t) E * (4 * E) * 2;
        const size_t inw = (size_t) PROJ * E * 2, outw = (size_t) PROJ * PROJ * 2;
        size_t base = up256((size_t) E * PATCH_DIM_PAD * 2) + up256((size_t) E * 2);
        return std::max({layer, merger, inw, outw, base});
    }

    bool alloc_workspace(int N, int np, int G) {
        if (!opened) { fail("the vision encoder was not opened"); return false; }
        const int chunk = std::min(N, CHUNK);
        const size_t f32 = std::max((size_t) chunk * FFN, (size_t) G * PROJ);
        bool grow = N > cap_n || np > cap_np || chunk > cap_chunk || G > cap_g || f32 > cap_f32;
        if (grow) {
            release();
            auto alloc = [&](size_t bytes, void** out) -> bool {
                if (cudaMalloc(out, bytes) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
                return true;
            };
            const size_t wn = weights_need();
            // free old first, then allocate for the requested size (cap gets the new size)
            if (!alloc(wn, (void**)&wbuf) ||
                !alloc((size_t) N * E * 2, (void**)&x) || !alloc((size_t) N * E * 2, (void**)&xnorm) ||
                !alloc((size_t) N * E * 2, (void**)&q) || !alloc((size_t) N * E * 2, (void**)&k) ||
                !alloc((size_t) N * E * 2, (void**)&v) || !alloc((size_t) N * E * 2, (void**)&attn_out) ||
                !alloc((size_t) chunk * FFN * 2, (void**)&gate) ||
                !alloc(f32 * 4, (void**)&f32buf) || !alloc((size_t) QB * np * 4, (void**)&scores) ||
                !alloc((size_t) QB * np * 2, (void**)&p) || !alloc((size_t) np * HEAD_DIM * 2, (void**)&khead) ||
                !alloc((size_t) np * HEAD_DIM * 2, (void**)&vhead) || !alloc((size_t) QB * HEAD_DIM * 2, (void**)&qblk) ||
                !alloc((size_t) QB * HEAD_DIM * 4, (void**)&obuf) || !alloc(64 * 4, (void**)&freq) ||
                !alloc(BLAS_WORKSPACE, (void**)&blasws)) {
                release();
                char msg[256];
                std::snprintf(msg, sizeof msg, "out of device memory for the vision workspace (about %zu MiB); lower "
                              "--max-context or free VRAM", (size_t) (wn + (size_t) N * E * 2 * 6 + f32 * 4 +
                              (size_t) chunk * FFN * 2) >> 20);
                fail(msg);
                return false;
            }
            if (cublasSetWorkspace(blas, blasws, BLAS_WORKSPACE) != CUBLAS_STATUS_SUCCESS) {
                fail("cublasSetWorkspace failed");
                return false;
            }
            cap_n = N; cap_np = np; cap_chunk = chunk; cap_g = G; cap_f32 = f32; wbuf_bytes = wn;
        }
        return true;
    }

    bool gemm(const uint16_t* X, const uint16_t* W, float* Y, int M, int N, int K, int ldY, bool transW,
              float alpha = 1.f) {
        if (M <= 0 || N <= 0 || K <= 0) return true;
        const float beta = 0.f;
        cublasStatus_t st;
        if (transW) {
            st = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, (const __nv_bfloat16*) W, CUDA_R_16BF, K,
                              (const __nv_bfloat16*) X, CUDA_R_16BF, K, &beta, Y, CUDA_R_32F, ldY,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        } else {
            st = cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, (const __nv_bfloat16*) W, CUDA_R_16BF, N,
                              (const __nv_bfloat16*) X, CUDA_R_16BF, K, &beta, Y, CUDA_R_32F, ldY,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        }
        if (st != CUBLAS_STATUS_SUCCESS) {
            char msg[128];
            std::snprintf(msg, sizeof msg, "cuBLAS GEMM failed (%d) for %dx%dx%d", (int) st, M, N, K);
            fail(msg);
            return false;
        }
        return true;
    }

    bool upload_weight(size_t off, const std::string& name, int64_t elems) {
        const auto* t = mp.need(name, 30, elems, err);
        if (!t) return false;
        if (cudaMemcpyAsync((uint8_t*) wbuf + off, t->data, (size_t) elems * 2, cudaMemcpyHostToDevice, stream) !=
            cudaSuccess) {
            fail("vision weight upload failed for " + name);
            return false;
        }
        return true;
    }

    bool upload_layer(int layer, size_t& o_wq, size_t& o_wk, size_t& o_wv, size_t& o_wo, size_t& o_w1, size_t& o_w2,
                      size_t& o_w3, size_t& o_an, size_t& o_fn) {
        const std::string p = "vision_encoder.transformer.layers." + std::to_string(layer) + ".";
        size_t cur = 0;
        auto take = [&](size_t bytes) { const size_t o = cur; cur += up256(bytes); return o; };
        o_an = take((size_t) E * 2);
        o_fn = take((size_t) E * 2);
        o_wq = take((size_t) E * E * 2);
        o_wk = take((size_t) E * E * 2);
        o_wv = take((size_t) E * E * 2);
        o_wo = take((size_t) E * E * 2);
        o_w1 = take((size_t) FFN * E * 2);
        o_w2 = take((size_t) E * FFN * 2);
        o_w3 = take((size_t) FFN * E * 2);
        return upload_weight(o_an, p + "attention_norm.weight", E) &&
               upload_weight(o_fn, p + "ffn_norm.weight", E) &&
               upload_weight(o_wq, p + "attention.wq.weight", (int64_t) E * E) &&
               upload_weight(o_wk, p + "attention.wk.weight", (int64_t) E * E) &&
               upload_weight(o_wv, p + "attention.wv.weight", (int64_t) E * E) &&
               upload_weight(o_wo, p + "attention.wo.weight", (int64_t) E * E) &&
               upload_weight(o_w1, p + "feed_forward.w1.weight", (int64_t) FFN * E) &&
               upload_weight(o_w2, p + "feed_forward.w2.weight", (int64_t) E * FFN) &&
               upload_weight(o_w3, p + "feed_forward.w3.weight", (int64_t) FFN * E);
    }

    bool run(const std::vector<float>& patches, int ph, int pw, std::vector<float>& out) {
        const int N = ph * pw;
        if (N <= 0 || (ph & 1) || (pw & 1)) { fail("Pixtral patch grid must be positive and even"); return false; }
        if ((int) patches.size() != (size_t) N * PATCH_DIM) { fail("Pixtral patch buffer has the wrong size"); return false; }
        const int np = (N + 7) / 8 * 8;
        const int G = N / 4;
        if (!alloc_workspace(N, np, G)) return false;
        // frequency table: first 32 pairs from row, next 32 from column (precompute_freqs_cis_2d)
        {
            float f[64];
            for (int pair = 0; pair < 64; ++pair) {
                const double expo = pair < 32 ? (4.0 * pair / 128.0) : (4.0 * (pair - 32) + 2.0) / 128.0;
                f[pair] = (float) std::pow(10000.0, -expo);
            }
            if (cudaMemcpyAsync(freq, f, sizeof f, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                fail("vision frequency upload failed");
                return false;
            }
        }
        // patch embedding: patches bf16 padded to 592, weight [2048][588] padded to 592 columns
        {
            std::vector<uint16_t> hbuf((size_t) N * PATCH_DIM_PAD, 0);
            for (int i = 0; i < N; ++i)
                for (int d = 0; d < PATCH_DIM; ++d) hbuf[(size_t) i * PATCH_DIM_PAD + d] = bf16_from_f32(patches[(size_t) i * PATCH_DIM + d]);
            if (cudaMemcpyAsync(xnorm, hbuf.data(), hbuf.size() * 2, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                fail("vision patch upload failed");
                return false;
            }
            const auto* pc = mp.need("vision_encoder.patch_conv.weight", 30, (int64_t) E * PATCH_DIM, err);
            if (!pc) return false;
            std::vector<uint16_t> wpad((size_t) E * PATCH_DIM_PAD, 0);
            const uint16_t* pcs = (const uint16_t*) pc->data;
            for (int r = 0; r < E; ++r)
                std::copy_n(pcs + (size_t) r * PATCH_DIM, PATCH_DIM, wpad.data() + (size_t) r * PATCH_DIM_PAD);
            const size_t o_pc = 0, o_ln = up256((size_t) E * PATCH_DIM_PAD * 2);
            if (cudaMemcpyAsync((uint8_t*) wbuf + o_pc, wpad.data(), wpad.size() * 2, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                fail("vision patch weight upload failed");
                return false;
            }
            if (!upload_weight(o_ln, "vision_encoder.ln_pre.weight", E)) return false;
            const float scale = 1.f;   // patch product
            for (int start = 0; start < N; start += CHUNK) {
                const int m = std::min(CHUNK, N - start);
                if (!gemm(xnorm + (size_t) start * PATCH_DIM_PAD, wbuf + o_pc / 2, f32buf, m, E, PATCH_DIM_PAD, E, true,
                          scale))
                    return false;
                cast_f32_bf16_kernel<<<(m * E + 255) / 256, 256, 0, stream>>>(f32buf, x + (size_t) start * E, m * E);
                check_cuda("patch cast");
            }
            rmsnorm_bf16_kernel<<<N, 256, 0, stream>>>(x, wbuf + o_ln / 2, E, EPS, xnorm);
            check_cuda("ln_pre");
        }
        // transformer layers
        for (int layer = 0; layer < LAYERS; ++layer) {
            size_t o_wq, o_wk, o_wv, o_wo, o_w1, o_w2, o_w3, o_an, o_fn;
            if (!upload_layer(layer, o_wq, o_wk, o_wv, o_wo, o_w1, o_w2, o_w3, o_an, o_fn)) return false;
            rmsnorm_bf16_kernel<<<N, 256, 0, stream>>>(x, wbuf + o_an / 2, E, EPS, xnorm);
            check_cuda("attn norm");
            for (int start = 0; start < N; start += CHUNK) {
                const int m = std::min(CHUNK, N - start);
                const uint16_t* xn = xnorm + (size_t) start * E;
                if (!gemm(xn, wbuf + o_wq / 2, f32buf, m, E, E, E, true)) return false;
                cast_f32_bf16_kernel<<<(m * E + 255) / 256, 256, 0, stream>>>(f32buf, q + (size_t) start * E, m * E);
                check_cuda("q cast");
                if (!gemm(xn, wbuf + o_wk / 2, f32buf, m, E, E, E, true)) return false;
                cast_f32_bf16_kernel<<<(m * E + 255) / 256, 256, 0, stream>>>(f32buf, k + (size_t) start * E, m * E);
                check_cuda("k cast");
                if (!gemm(xn, wbuf + o_wv / 2, f32buf, m, E, E, E, true)) return false;
                cast_f32_bf16_kernel<<<(m * E + 255) / 256, 256, 0, stream>>>(f32buf, v + (size_t) start * E, m * E);
                check_cuda("v cast");
            }
            rope_2d_kernel<<<N * HEADS, 64, 0, stream>>>(q, k, N, pw, freq);
            check_cuda("rope 2d");
            const float attn_scale = 1.0f / std::sqrt((float) HEAD_DIM);
            for (int head = 0; head < HEADS; ++head) {
                if (cudaMemsetAsync(khead, 0, (size_t) np * HEAD_DIM * 2, stream) != cudaSuccess ||
                    cudaMemsetAsync(vhead, 0, (size_t) np * HEAD_DIM * 2, stream) != cudaSuccess) {
                    fail("vision attention zero pad failed");
                    return false;
                }
                copy_head_kernel<<<((N * HEAD_DIM) + 255) / 256, 256, 0, stream>>>(k, khead, N, head);
                copy_head_kernel<<<((N * HEAD_DIM) + 255) / 256, 256, 0, stream>>>(v, vhead, N, head);
                check_cuda("head copy");
                for (int qb0 = 0; qb0 < N; qb0 += QB) {
                    const int m = std::min(QB, N - qb0);
                    copy_qblock_kernel<<<(m * HEAD_DIM + 255) / 256, 256, 0, stream>>>(q, qblk, head, qb0, m);
                    check_cuda("qblock copy");
                    if (!gemm(qblk, khead, scores, m, np, HEAD_DIM, np, true, attn_scale)) return false;
                    softmax_rows_kernel<<<m, 256, 0, stream>>>(scores, p, m, N, np);
                    check_cuda("softmax");
                    if (!gemm(p, vhead, obuf, m, HEAD_DIM, np, HEAD_DIM, false)) return false;
                    cast_attn_out_kernel<<<(m * HEAD_DIM + 255) / 256, 256, 0, stream>>>(obuf, attn_out, qb0, m, head);
                    check_cuda("attn out cast");
                }
            }
            for (int start = 0; start < N; start += CHUNK) {
                const int m = std::min(CHUNK, N - start);
                if (!gemm(attn_out + (size_t) start * E, wbuf + o_wo / 2, f32buf, m, E, E, E, true)) return false;
                add_f32_bf16_kernel<<<(m * E + 255) / 256, 256, 0, stream>>>(x + (size_t) start * E, f32buf, m * E);
                check_cuda("o_proj add");
            }
            rmsnorm_bf16_kernel<<<N, 256, 0, stream>>>(x, wbuf + o_fn / 2, E, EPS, xnorm);
            check_cuda("ffn norm");
            for (int start = 0; start < N; start += CHUNK) {
                const int m = std::min(CHUNK, N - start);
                const uint16_t* xn = xnorm + (size_t) start * E;
                if (!gemm(xn, wbuf + o_w1 / 2, f32buf, m, FFN, E, FFN, true)) return false;
                cast_f32_bf16_kernel<<<(m * FFN + 255) / 256, 256, 0, stream>>>(f32buf, gate, m * FFN);
                check_cuda("gate cast");
                if (!gemm(xn, wbuf + o_w3 / 2, f32buf, m, FFN, E, FFN, true)) return false;
                silu_mul_kernel<<<(m * FFN + 255) / 256, 256, 0, stream>>>(gate, f32buf, m * FFN);
                check_cuda("silu mul");
                if (!gemm(gate, wbuf + o_w2 / 2, f32buf, m, E, FFN, E, true)) return false;
                add_f32_bf16_kernel<<<(m * E + 255) / 256, 256, 0, stream>>>(x + (size_t) start * E, f32buf, m * E);
                check_cuda("ffn add");
            }
        }
        // pre_mm_projector_norm -> host -> 2x2 merge permutation -> patch_merger -> adapter
        if (!upload_weight(0, "pre_mm_projector_norm.weight", E)) return false;
        rmsnorm_bf16_kernel<<<N, 256, 0, stream>>>(x, wbuf, E, EPS, xnorm);
        check_cuda("projector norm");
        std::vector<uint16_t> xh((size_t) N * E);
        if (cudaMemcpyAsync(xh.data(), xnorm, xh.size() * 2, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            fail("vision feature download failed");
            return false;
        }
        const int hb = ph / 2, wb = pw / 2;
        std::vector<uint16_t> merged((size_t) G * (4 * E));
        for (int gy = 0; gy < hb; ++gy)
            for (int gx = 0; gx < wb; ++gx) {
                const int g = gy * wb + gx;
                const int p00 = (2 * gy) * pw + 2 * gx;
                const int p01 = p00 + 1, p10 = p00 + pw, p11 = p10 + 1;
                uint16_t* d = merged.data() + (size_t) g * (4 * E);
                for (int dd = 0; dd < E; ++dd) {
                    d[4 * dd + 0] = xh[(size_t) p00 * E + dd];
                    d[4 * dd + 1] = xh[(size_t) p01 * E + dd];
                    d[4 * dd + 2] = xh[(size_t) p10 * E + dd];
                    d[4 * dd + 3] = xh[(size_t) p11 * E + dd];
                }
            }
        if (cudaMemcpyAsync(xnorm, merged.data(), merged.size() * 2, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            fail("vision merger input upload failed");
            return false;
        }
        if (!upload_weight(0, "patch_merger.merging_layer.weight", (int64_t) E * (4 * E))) return false;
        if (!gemm(xnorm, wbuf, f32buf, G, E, 4 * E, E, true)) return false;
        cast_f32_bf16_kernel<<<(G * E + 255) / 256, 256, 0, stream>>>(f32buf, x, G * E);
        check_cuda("merger cast");
        if (!upload_weight(0, "vision_language_adapter.w_in.weight", (int64_t) PROJ * E)) return false;
        if (!gemm(x, wbuf, f32buf, G, PROJ, E, PROJ, true)) return false;
        gelu_tanh_kernel<<<(G * PROJ + 255) / 256, 256, 0, stream>>>(f32buf, xnorm, G * PROJ);
        check_cuda("gelu tanh");
        if (!upload_weight(0, "vision_language_adapter.w_out.weight", (int64_t) PROJ * PROJ)) return false;
        if (!gemm(xnorm, wbuf, f32buf, G, PROJ, PROJ, PROJ, true)) return false;
        out.resize((size_t) G * PROJ);
        if (cudaMemcpyAsync(out.data(), f32buf, out.size() * 4, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            fail("vision output download failed");
            return false;
        }
        return true;
    }
};

Encoder::Encoder() : impl_(std::make_unique<Impl>()) {}
Encoder::~Encoder() = default;

bool Encoder::open(const core::FileRange& range, bool on_demand, std::string& err) {
    return impl_->open(range, on_demand, err);
}

bool Encoder::encode_patches(const std::vector<float>& patches, int patch_rows, int patch_cols, std::vector<float>& rows,
                             std::string& err) {
    if (!impl_->open_map(err)) return false;
    const bool ok = impl_->run(patches, patch_rows, patch_cols, rows);
    if (impl_->on_demand) impl_->close_map();
    if (!ok) {
        err = impl_->err;
        return false;
    }
    return true;
}

bool Encoder::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, int& grid_nx,
                           int& grid_ny, std::string& err) {
    Fit fit;
    std::vector<float> patches;
    if (!preprocess_image(data, bytes, fit, patches, err)) return false;
    if (!encode_patches(patches, fit.ny * 2, fit.nx * 2, rows, err)) return false;
    n_rows = fit.nx * fit.ny;
    grid_nx = fit.nx;
    grid_ny = fit.ny;
    return true;
}

void Encoder::release_workspace() { impl_->release(); }

}  // namespace halo::models::mistral5::vision
