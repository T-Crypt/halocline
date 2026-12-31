// src/kernels/cuda/expert_fetch.cu - shared GPU staging of mapped host expert blobs (see expert_fetch.hpp).
#include "halo/models/mistral5/expert_fetch_m5.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

#include "halo/log.hpp"

namespace halo::mistral5::kernels {
namespace {

void check_fetch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        halo::log::error("halo", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__global__ void fetch_blobs_kernel(const unsigned long long* __restrict__ src, const int32_t* __restrict__ n,
                                   uint4* __restrict__ dst, long long per) {
    const long long total = (long long) *n * per;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long k = i / per, off = i - k * per;
        dst[i] = ((const uint4*) src[k])[off];
    }
}

__global__ void rebase_ptrs_kernel(unsigned long long* ptr, const int32_t* n, unsigned long long base, long long bytes) {
    const int k = threadIdx.x;
    if (k < *n) ptr[k] = base + (unsigned long long) k * (unsigned long long) bytes;
}

}  // namespace

void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap,
                 void* stream) {
    if (cap <= 0) return;
    if (blob_bytes % 16 != 0) {
        halo::log::error("halo", "fetch_blobs: blob size must be a multiple of 16");
        std::exit(1);
    }
    fetch_blobs_kernel<<<48 * 8, 256, 0, (cudaStream_t) stream>>>(src, n, (uint4*) dst,
                                                                  (long long) (blob_bytes / 16));
    check_fetch("fetch_blobs");
}

void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream) {
    rebase_ptrs_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(ptr, n, (unsigned long long) base,
                                                              (long long) blob_bytes);
    check_fetch("rebase_ptrs");
}

}  // namespace halo::mistral5::kernels
