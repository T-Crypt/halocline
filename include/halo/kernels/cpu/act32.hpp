// include/halo/kernels/cpu/act32.hpp - the CPU expert path's 32-value activation blocks (--exp cpu_act32=1).
//
// The GPU quantizes expert activations as q8_1: one fp16 scale per 32 values, d = amax/127 in fp32,
// roundf(x/d) and a stored fp16(d).  The CPU's i-quant path uses ggml's Q8_K: one fp32 scale per 256 values.
// With cpu_act32 on, the CPU quantizes per 32 values with the GPU's rule and the i-quant rows apply one scale per
// 32 values.  The integer weight decode is unchanged.
#pragma once

#include "halo/ggml/ggml.h"

#include <cstddef>
#include <cstdint>

namespace halo::kernels::cpu {

struct NativeFmt;
struct ActQ;

/// One 256-value activation block: codes in order, then the eight scales (group g is values 32g..32g+31).
/// The scales are the GPU's fp16 q8_1 d widened to fp32, so one unaligned 32-byte load reads all eight.
/// 288 bytes, less than block_q8_K's 292 bytes.
struct block_q8_32 {
    int8_t qs[256];
    float d[8];
};
static_assert(sizeof(block_q8_32) == 288, "block_q8_32 layout");

/// Bytes of an activation row in the 32-value format (0 when the activation type keeps its ggml layout).
inline constexpr size_t act32_row_size(int act_type, int64_t n) {
    if (act_type == GGML_TYPE_Q8_K) return (size_t) (n / 256) * sizeof(block_q8_32);
    if (act_type == GGML_TYPE_Q8_0) return (size_t) (n / 32) * 34;
    return 0;
}

/// Whether --exp cpu_act32=1 is set.
bool act32_enabled();

/// 256-value blocks with one scale per 32 values (the GPU's fp16 d as fp32), GPU q8_1 rounding rule.  k is a
/// multiple of 256.  The `_avx2` versions are bit-exact with the scalar ones.
void quantize_q8_32(const float* x, void* dst, int64_t k);
void quantize_q8_32_avx2(const float* x, void* dst, int64_t k);
/// block_q8_0 layout (34 bytes: fp16 d, 32 codes) filled with the same GPU rule.  k is a multiple of 32.
void quantize_q8_0_gpu(const float* x, void* dst, int64_t k);
void quantize_q8_0_gpu_avx2(const float* x, void* dst, int64_t k);
/// The Q2_0 path's ActQ chunks with the GPU rule and its fp16-rounded scale.
void act_quant_actq_gpu(const float* x, int n, ActQ& a);
void act_quant_actq_gpu_avx2(const float* x, int n, ActQ& a);

/// The i-quant gate/up types with an AVX2 row: IQ3_XXS (18), IQ2_S (22), IQ4_XS (23).
bool iq32_supported(int ggml_type) noexcept;
/// Scalar version of the AVX2 i-quant rows, bit-exact with them for every token count and row range.
void iq32_gu_rows_scalar(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                         const void* const* act, int nt, float* const* ff, int r0, int r1);

/// Q6_K (14) rows against block_q8_32 activations (scalar, exact integer dot per 32 values).
void q6k_gu_rows_scalar(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                        float* const* ff, int r0, int r1);
void q6k_rows_scalar(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                     int r0, int r1);

/// Generic scalar fallback for any other Q8_K weight type: dequantize the row with ggml to_float, dot in double.
void act32_gu_rows_generic(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt,
                           float* const* ff, int r0, int r1);
void act32_down_rows_generic(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt,
                             float* const* out, int r0, int r1);

}  // namespace halo::kernels::cpu
