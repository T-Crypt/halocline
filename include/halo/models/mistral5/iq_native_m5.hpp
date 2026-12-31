// include/halo/kernels/iq_kernels.hpp - the i-quant formats (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
// IQ4_NL) and Q2_0 on the GPU for the IQ2_XS / IQ3_XXS model files, and Q4_K / Q5_K / Q5_1 / Q8_0 for Unsloth's
// UD-Q4_K_XL (gate/up Q4_K or Q5_K, down Q5_1 or Q8_0, a Q8_0 embedding).
//
// The block layouts, codebook grids and dot products are llama.cpp's (ggml-common.h, ggml-cuda/vecdotq.cuh,
// ggml-cuda/dequantize.cuh; MIT, llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d, see THIRD_PARTY_LICENSES), so a weight means exactly what it
// means in llama.cpp.  Activations are q8_1 (32 values, fp16 scale and fp16 sum), the llama.cpp CUDA contract.
#pragma once

#include <cstddef>
#include <cstdint>

namespace halo::mistral5::kernels {

/// ggml type ids handled here.
bool iq_supported(int ggml_type) noexcept;
/// The token-embedding types iq_embed_rows and iq_dequant_f32 read: the i-quants above and BF16 (30).
bool embed_type_supported(int ggml_type) noexcept;
/// Bytes of one row of `n` values of `ggml_type` (n a multiple of the type's block).
size_t iq_row_bytes(int ggml_type, int64_t n) noexcept;

/// q8_1 blocks for `n_rows` rows of `n_cols` floats (n_cols a multiple of 32): y is n_rows * n_cols/32 blocks.
void quantize_q8_1_rows(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream);
/// quantize_q8_1_rows for rows selected by a device row-id map: output row i is input row row_ids[i].
void quantize_q8_1_rows_indexed(const float* x, const int32_t* row_ids, int64_t n_rows, int64_t n_cols, void* y,
                                void* stream);
/// quantize_q8_1_rows that also copies `n_words` 32-bit words from `src` to `dst` in the same launch.  Every pointer
/// may be mapped host memory: the card's SMs read it, so a copy queued on the card's copy engines does not delay it.
void quantize_q8_1_rows_copy(const float* x, int64_t n_rows, int64_t n_cols, void* y, const void* src, void* dst,
                             int n_words, void* stream);

/// y[c][r] = W[r] . x[c] for `ncols` columns of q8_1 activations (x stride n_in/32 blocks per column).
void iq_mmvq(int ggml_type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);

/// Up to kMmvqBatchMax native matrices sharing one Q8_1 activation and input width, decoded in one launch.
/// Each descriptor keeps the exact arithmetic and output layout of iq_mmvq; returns false without launching when
/// a type, shape, count or alignment is unsupported, so the caller can fall back to individual iq_mmvq calls.
constexpr int kMmvqBatchMax = 8;
struct MmvqBatchDesc {
    const void* w = nullptr;
    float* y = nullptr;
    int type = -1;
    int n_out = 0;
};
bool iq_mmvq_batch(const void* x_q8_1, int n_in, int ncols, const MmvqBatchDesc* matrices, int n_matrices,
                   void* stream);

/// Grouped single-W1 clamped-ReLU^2 native IQ expert path for a decode/verify window.  `blob_ptrs` and `rows` are
/// device-readable arrays of `entries` elements.  Entry i reads W1 rows at blob_ptrs[i] (4096 rows of 768 inputs,
/// w1_row_bytes per row) against token row rows[i]'s q8_1 activation in xq_scratch (24 blocks per token) and writes
/// 4096 floats to h_scratch + i * 4096.  One launch; entries <= 0 is a no-op.
void iq_native_single_w1_grouped(int w1_type, size_t w1_row_bytes, const uint64_t* blob_ptrs, const int32_t* rows,
                                 int entries, int n_tokens, const void* xq_scratch, float* h_scratch, void* stream);
/// Applies clamped ReLU^2 (the clamped_relu2 BF16 rounding points) to each of `entries` rows of 4096 floats in
/// h_scratch and quantizes each row to 128 q8_1 blocks at hq_scratch + i * 4608 bytes.  One launch; entries <= 0 is
/// a no-op.
void iq_native_act_quant_grouped(const float* h_scratch, int entries, void* hq_scratch, void* stream);
/// Clamped ReLU^2 with the model's BF16 rounding points: out[i] = bf(r * r), r = max(bf(16 * tanh(in[i] / 16)), 0).
/// `in` and `out` may alias.  One launch; n <= 0 is a no-op.
void iq_native_clamped_relu2(const float* in, int n, float* out, void* stream);
/// Clamped ReLU^2 with the model's BF16 rounding points, also writing the same Q8_1 blocks quantize_q8_1_rows
/// writes for the activated values.  `n` is a multiple of 32 and >= 1; `in`/`out` may alias; `q8` has n/32 blocks.
void iq_clamped_relu2_quant(const float* in, int n, float* out, void* q8, void* stream);
/// Grouped single-W2 for the same entries: entry i reads W2 rows at blob_ptrs[i] + w1_bytes (768 rows of 4096
/// inputs, w2_row_bytes per row) against hq_scratch + i * 4608 bytes and writes 768 floats to partials + i * 768.
/// One launch; entries <= 0 is a no-op.
void iq_native_single_w2_grouped(int w2_type, size_t w2_row_bytes, size_t w1_bytes, const uint64_t* blob_ptrs,
                                 int entries, const void* hq_scratch, float* partials, void* stream);

/// Whether both expert matrix types can use the device-planned grouped single-W kernels (16, 17, 18, 21 or 22).
bool iq_native_device_plan_supported(int w1_type, int w2_type) noexcept;
/// Device-planned form of iq_native_single_w1_grouped: task t has task_rows[t] resident entries at sorted plan
/// positions [task_start[t], task_start[t] + task_rows[t]); token_rows[position] is the token row in xq_scratch.
/// The active task count is read from *count_dev. Each task decodes each output row once for up to eight token
/// rows (row_dot_multi), writing FP32 rows to h_scratch[(task_start[t] + i) * 4096 + row]. The grid is bounded by
/// max_tasks and max_entries, so the same launch is valid in a captured graph. Returns false for an unsupported type.
bool iq_native_single_w1_grouped_dev(int w1_type, size_t w1_row_bytes, const uint64_t* task_blob,
                                     const int32_t* task_start, const int32_t* task_rows, const int32_t* token_rows,
                                     const int32_t* count_dev, int max_tasks, const void* xq_scratch, float* h_scratch,
                                     int max_entries, void* stream);
/// Device-planned activation and q8_1 quantization: transforms the first *count_dev entries of h_scratch (at most
/// max_entries) into 128 q8_1 blocks per entry at hq_scratch with the same arithmetic as iq_native_act_quant_grouped.
/// The grid is bounded by max_entries, so the same launch is valid in a captured graph.
bool iq_native_act_quant_grouped_dev(const float* h_scratch, const int32_t* count_dev, int max_entries,
                                     void* hq_scratch, void* stream);
/// Device-planned form of iq_native_single_w2_grouped: each task reads W2 rows at task_blob[t] + w1_bytes (768
/// rows, w2_row_bytes per row) against hq_scratch rows [task_start[t], task_start[t] + task_rows[t]) and writes
/// partials[(task_start[t] + i) * 768 + row]. The active task count is read from *count_dev; the grid is bounded
/// by max_tasks and max_entries. Returns false for an unsupported type.
bool iq_native_single_w2_grouped_dev(int w2_type, size_t w2_row_bytes, size_t w1_bytes, const uint64_t* task_blob,
                                     const int32_t* task_start, const int32_t* task_rows, const int32_t* count_dev,
                                     int max_tasks, const void* hq_scratch, float* partials, int max_entries,
                                     void* stream);

/// Dequantize `n` contiguous values (n a multiple of 256) to fp16 / fp32.  `scale` (device, NVFP4 only): the
/// matrix's FP32 scale, applied in fp32 before the fp16 rounding.
void iq_dequant_f16(int ggml_type, const void* src, int64_t n, uint16_t* dst, void* stream,
                    const float* scale = nullptr);
void iq_dequant_f32(int ggml_type, const void* src, int64_t n, float* dst, void* stream);
/// Rows `tokens[0..n_tok)` (device ids) of a GGUF embedding table (`row_bytes` per row; the table may be mapped
/// host memory) dequantized to fp32, `n_embd` per row (a multiple of 256).  `hot` (optional): a device copy of the
/// table's first `n_hot` rows, read instead of the table for those ids (the same bytes).
void iq_embed_rows(int ggml_type, const void* table, size_t row_bytes, const int32_t* tokens, int64_t n_tok,
                   int64_t n_embd, float* out, void* stream, const void* hot = nullptr, int64_t n_hot = 0);
/// One expert's gate and up matrices (n_ff rows of n_embd each) into the interleaved fp16 layout the prompt path
/// uses: row 2r = gate row r, row 2r+1 = up row r.  `scale` (device, NVFP4 only): {s_gate, s_up}, as iq_dequant_f16.
/// `up_type`: the up rows' type (-1: ggml_type).
void iq_dequant_gu_f16(int ggml_type, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* dst,
                       void* stream, const float* scale = nullptr, int up_type = -1);

/// The layout of one native expert blob: [gate rows | up rows | down rows], raw GGUF blocks.  Up rows usually have the
/// gate's type; a layer that mixes two (up_type != gu_type) runs the gate rows on gu_type's code and the up rows on
/// up_type's.
struct NativeExpertLayout {
    int gu_type = -1, d_type = -1;
    int up_type = -1;                   // the up rows' type (gu_type when they agree)
    int64_t n_embd = 0, n_ff = 0;
    size_t gu_row = 0, d_row = 0;       // bytes per gate row and per down row
    size_t up_row = 0;                  // bytes per up row
    size_t up_off = 0, down_off = 0;    // byte offsets inside the blob
    size_t bytes = 0;                   // the whole blob (NVFP4: with its 16-byte FP32 scale tail)
    float swiglu_limit = 0.0f;          // > 0: native_expert_grouped limits the SwiGLU (gate capped, up clamped to +-limit)
};
/// `swiglu_limit` rides in the layout, so every caller of `native_expert_grouped` (the VRAM cache,
/// the peer card, the remote tier) applies it without a signature change.
/// `up_type`: the up rows' type (-1: gu_type).
NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, float swiglu_limit = 0.0f,
                                        int up_type = -1);
/// Whether `native_expert_grouped` has kernels for this gate/up and down type pair at these dimensions, and the
/// prompt path's dequantizer takes both (checked for every layer at startup, before anything is allocated).  A layer
/// whose up type differs (`up_type`, -1: the same) is covered only for the mixes the kernels are built for.
bool native_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int up_type = -1) noexcept;

/// Bytes of scratch `native_expert_grouped` needs for `cap_entries` entries.
size_t native_expert_scratch_bytes(int64_t cap_entries, int64_t n_ff);

/// Grouped experts in the native format: group g's blob at device address grp_ptr[g]; its entries
/// [grp_start[g], grp_start[g+1]) read token ent_tok[e]'s q8_1 activation (n_embd/32 blocks per token in x_q8_1)
/// and write row ent_dst[e] of `out` (n_embd floats).  Counts are read on the device.
/// `grid_groups` (1 .. cap_groups; 0 = cap_groups) groups run side by side, a block row each striding over the rest:
/// a call that usually has few groups or none (the verify window's PCIe share) launches less for the ones it does
/// not have.  The results do not depend on it.
void native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                           int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                           int64_t grid_groups = 0);
/// native_expert_grouped with the SwiGLU limited: gate capped above at `swiglu_limit`, up clamped to
/// [-swiglu_limit, swiglu_limit] before the product.  Everything else is the same launches.
void native_expert_grouped_clamped(const NativeExpertLayout& L, float swiglu_limit, const unsigned long long* grp_ptr,
                                   const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                   const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const void* x_q8_1,
                                   void* scratch, float* out, void* stream, int64_t grid_groups = 0);
/// A dense gated MLP with the limited SwiGLU (a shared expert): `blob` (device) is [gate rows | up rows | down rows] as a
/// native expert's, `n_tok` (<= cap_tok) q8_1 rows go through it, row t of `out` (n_embd floats) is token t's output.
/// `scratch`: gated_mlp_scratch_bytes(cap_tok, n_ff), caller-owned (nothing is allocated, so it can be captured).
size_t gated_mlp_scratch_bytes(int64_t cap_tok, int64_t n_ff);
void gated_mlp_clamped(const NativeExpertLayout& L, float swiglu_limit, const void* blob, int n_tok, int64_t cap_tok,
                       const void* x_q8_1, void* scratch, float* out, void* stream);
/// true: `native_expert_grouped`'s launches before the group stride (GROUPED_V1=1 at startup) - a block row
/// per possible group, SwiGLU and the q8_1 quantization as two kernels over all cap_entries, and gate/up on the dp4a
/// kernels even with GU_MMA=1.  Bitwise the same results (native_grouped_parity checks it); kept for A/B
/// timing.  Set before graph capture; captured graphs keep theirs.
void native_grouped_set_v1(bool v1);
/// What those switches say now, for kernels built on this file's device code elsewhere.
int native_grouped_gu2();
bool native_grouped_v1();
int native_expert_phase();
/// GU_MMA=2: this thread's next grouped calls take the tensor-core gate/up (where it applies) when on
void native_grouped_set_mma_hint(bool on);
/// DEC_GU2: 1 the grid formats' gate/up rows on native_gu2_kernel, 2 also the SwiGLU pass inside the down
/// kernel (bitwise the same; not with v1).  Set before graph capture.
void native_grouped_set_gu2(int mode);

/// The bench only: the kernel layout (EXP_MODE values; -1 = the environment's) and the phase
/// (0 all, 1 gate/up + SwiGLU + quantize, 2 down).
void native_expert_set_mode(int mode, int phase);
/// `iq_mmvq` and `native_expert_grouped` decode each weight part once and apply it to every column / entry;
/// true selects the older kernels that decode it again per column (OLD_IQ_MMVQ=1 at startup).  Both give
/// bitwise the same results.  Set before graph capture; captured graphs keep the kernels they captured.
void iq_set_old_kernels(bool old);
bool iq_old_kernels();
/// The setter enables it for tests (off by default): `iq_mmvq`'s IQ3_S calls of 2..8 columns
/// with n_in % 512 == 0 run on int8 tensor cores where the device has them (int8 MMA), never with the old kernels;
/// bitwise the same results.  Set before graph capture; captured graphs keep the kernels they captured.
void iq_set_mmvq_mma(bool on);
bool iq_mmvq_mma();
/// Whether the current device runs the tensor-core kernel.
bool iq_mmvq_mma_available();
/// Tensor-core launches so far in this process (tests: proof that the path ran).
long iq_mmvq_mma_launches();

}  // namespace halo::mistral5::kernels
