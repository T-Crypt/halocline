// include/halo/models/nemotron_h/kernels.hpp - the non-GEMM kernels of NemotronH-MoE (NVIDIA Nemotron-Cascade-3
// 30B-A3B) on sm_89. The matrix products run on the engine's MMQ and native mmvq; these kernels are the layers'
// element-wise, recurrent and attention steps. All arithmetic is FP32 unless stated. Geometry is the Cascade shape
// (src/models/nemotron_h/model.cpp validates the pack against these constants).
#pragma once

#include <cstddef>
#include <cstdint>

namespace halo::models::nemotron_h::k {

constexpr int kHidden = 2688;
constexpr int kLayers = 52;
constexpr int kAttnHead = 32, kAttnKv = 2, kAttnDim = 128;
constexpr int kSsmHeads = 64, kSsmHeadDim = 64, kSsmInner = 4096, kSsmState = 128, kSsmGroups = 8, kSsmConv = 4;
constexpr int kSsmConvDim = kSsmInner + 2 * kSsmGroups * kSsmState;          // 6144 conv channels
constexpr int kSsmProj = kSsmInner + kSsmConvDim + kSsmHeads;                // 10304 in_proj outputs
constexpr int kSsmDtOff = kSsmInner + kSsmConvDim;                           // 10240: dt starts here in a proj row
constexpr int kExperts = 128, kTopK = 6, kExpertFf = 1856, kSharedFf = 3712;
constexpr int kVocab = 131072;
constexpr float kRoutedScale = 2.5f;
constexpr float kEps = 1e-5f;
constexpr float kAttnScale = 0.08838834764831845f;   // 128^-0.5

/// Mamba2 convolution: xBC (proj + kSsmInner from each row) in place: causal depthwise conv (width kSsmConv) + bias +
/// SiLU, keeping the last kSsmConv-1 raw inputs in `state` [3][kSsmConvDim] (row k = k-th oldest).
void mamba_conv(float* proj, int T, int ld, const float* conv_w, const float* conv_b, float* state, void* stream);
/// Mamba2 selective scan: xBC holds the conv output, `proj` rows hold z [0..kSsmInner), xBC, dt [kSsmDtOff..).
/// Updates `state` [kSsmHeads][kSsmHeadDim][kSsmState] and writes y + D*x to `y [T][kSsmInner]`. `a`, `dt_bias` and `d`
/// are the pack's ssm_a (-exp(A_log)), ssm_dt.bias and ssm_d.
void mamba_scan(const float* proj, int T, int ld, const float* a, const float* dt_bias, const float* d, float* state,
                float* y, void* stream);
/// Gated grouped RMSNorm: in place on `y [T][kSsmInner]`: v = y * silu(z), group RMS (kSsmInner / kSsmGroups values,
/// eps kEps), multiply by `norm_w` (the GGUF [group][inner] flat order).
void mamba_norm(float* y, const float* proj, int ld, const float* norm_w, int T, void* stream);

/// K and V rows [T][kAttnKv][kAttnDim] fp32 into the fp16 caches [cell][kAttnKv][kAttnDim] at cells pos0 + t. When
/// `pos_dev` is not null it holds pos0 on the device (a captured decode graph).
void kv_store(const float* k, const float* v, uint16_t* kc, uint16_t* vc, int T, int64_t pos0, void* stream,
              const int64_t* pos_dev = nullptr);
/// Causal NoPE GQA: q [T][kAttnHead][kAttnDim] fp32, fp16 caches, out [T][kAttnHead][kAttnDim] fp32; row t sees cells
/// 0 .. pos0 + t. A one-row window with `scratch` non-null split its keys over kAttnDecodeSplits blocks with the 16
/// query heads of a KV head in one block (one K/V read per cell); scratch is nope_attn_scratch_floats() floats.
constexpr int kAttnDecodeSplits = 64;
constexpr int kAttnSplitStride = kAttnDim + 2;
inline size_t nope_attn_scratch_floats() { return (size_t) kAttnHead * kAttnDecodeSplits * kAttnSplitStride; }
void nope_attn(const float* q, const uint16_t* kc, const uint16_t* vc, float* out, int T, int64_t pos0, void* stream,
                const int64_t* pos_dev = nullptr, float* scratch = nullptr);

/// y[t][o] = W[o] . x[t] for an F32 W [n_out][n_in]. Used for the 128x2688 F32 router.
void f32_matvec(const float* w, const float* x, float* y, int T, int n_in, int n_out, void* stream);
/// Router: sigmoid(logits) + bias selects the top k (ties to the lower index); weights are the selected sigmoids
/// normalised to sum 1 (+1e-20) times `scale`. sel and weight are [T * k], pick t * k + slot.
void moe_route(const float* logits, const float* bias, int T, int n_expert, int k, float scale, int32_t* sel,
               float* weight, void* stream);
/// moe_route and moe_plan in one launch for a small window (T <= 8, k <= 8): the router's scores are computed by a
/// block of threads instead of one, and the picks are planned without the round trip through global memory.
void moe_route_plan(const float* logits, const float* bias, int T, int n_expert, int k, float scale, int32_t* sel,
                    float* weight, int32_t* bounds, int32_t* row_of, int32_t* src_tok, int32_t* expert_of,
                    void* stream);
/// Picks -> per-expert sorted rows: bounds [n_expert + 1], row_of [T * k] (pick -> sorted row), src_tok and expert_of
/// [T * k] per sorted row.
void moe_plan(const int32_t* sel, int T, int k, int n_expert, int32_t* bounds, int32_t* row_of, int32_t* src_tok,
              int32_t* expert_of, void* stream);
/// x[i] = relu(x[i])^2 in place.
void relu2_inplace(float* x, int64_t n, void* stream);
/// out[t][d] = shared[t][d] + sum_slot weight[t * k + slot] * down[row_of[t * k + slot]][d].
void moe_combine(const float* down, const int32_t* row_of, const float* weight, const float* shared, int T, int k,
                 int D, float* out, void* stream);
/// Embedding gather from a BF16 table [n_vocab][D] into fp32 rows [T][D].
void embed_gather(const int32_t* tokens, const uint16_t* table, int T, int D, float* out, void* stream);
/// dst[r][c] = src[r * ld + c], rows x width floats.
void copy_rows_f32(const float* src, int64_t ld, float* dst, int64_t width, int rows, void* stream);

/// Grouped expert GEMV for the small decode windows: entry s reads expert expert_of[s]'s matrix (one contiguous
/// GGUF slice of expert_bytes from the stacked tensor w), its q8_1 activation row (src_tok[s] when src_tok is not
/// null, else row s) from x_q8_1, and writes row s of out [n_entries][n_out]. Types: Q4_0 (2), Q5_0 (6), Q8_0 (8),
/// IQ4_NL (20) - the 32-element blocks the Cascade hidden and FF widths allow.
bool moe_gemv_supported(int ggml_type);
void moe_gemv(int ggml_type, const void* w, size_t expert_bytes, const int32_t* expert_of, const int32_t* src_tok,
              const void* x_q8_1, int n_in, int n_out, int n_entries, float* out, void* stream);

}  // namespace halo::models::nemotron_h::k
