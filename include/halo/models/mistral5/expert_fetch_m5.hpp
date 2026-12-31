// include/halo/kernels/expert_fetch.hpp - GPU staging of mapped host expert blobs over PCIe.
#pragma once

#include <cstdint>

namespace halo::mistral5::kernels {

/// Copy *n (device memory) blobs of `blob_bytes` from mapped host memory (src[k], device aliases) into
/// dst + k * blob_bytes with coalesced 16-byte loads, then the grouped expert kernel can read them from VRAM.
/// Launched for a capacity of `cap` blobs.
void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap,
                 void* stream);

/// ptr[k] = base + k * blob_bytes for k < *n (the staged copies `fetch_blobs` made).
void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream);

}  // namespace halo::mistral5::kernels
