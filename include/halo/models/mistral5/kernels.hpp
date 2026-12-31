// include/halo/models/mistral5/kernels.hpp - device kernels of the Mistral 5 Nano (mistral5) model.
#pragma once

#include "halo/models/mistral5/device_moe.hpp"

#include <cstddef>
#include <cstdint>

namespace halo::models::mistral5::kernels {

// A row of the BF16 token embedding table as float32 values.
void embed_row(const uint16_t* table, int32_t token, int n_embd, float* out, void* stream);
// Same, with the token id read from device memory (a draft chain's previous pick).
void embed_row_dev(const uint16_t* table, const int32_t* token, int n_embd, float* out, void* stream);
// out[i] = a[i] + b[i].
void residual_add(const float* a, const float* b, int n, float* out, void* stream);
void round_bf16_inplace(float* x, int64_t n, void* stream);

// Initial wide residual streams: all three streams copy the embedding row as BF16.
void wide_init(const float* embed, int H, int rows, uint16_t* streams, void* stream);
void wide_init(const uint16_t* embed, int H, int rows, uint16_t* streams, void* stream);

// RMSNorm over one vector with a BF16 weight. Optional q8_out receives n/32 Q8_1 blocks at q8_block_offset.
void rmsnorm_vec(const float* x, const uint16_t* w, int n, float eps, float* out, void* stream, void* q8_out = nullptr,
                 int q8_block_offset = 0);

// Each row has three BF16 streams of width H. The read, write and retention gates are shared across rows.
// q8_out (optional, H==3072) receives the output row's Q8_1 blocks in the same kernel.
void wide_read_rms(const uint16_t* streams, const uint16_t* read_logit, const uint16_t* norm_w, int H, int rows,
                   float eps, float* out, void* stream, void* q8_out = nullptr);
void wide_write(uint16_t* streams, const float* update, const uint16_t* write_logit, const uint16_t* retention_logit, int H,
                int rows, float max_forget, const float* add, void* stream);
/// Fused wide write followed by the next wide read and RMSNorm for 1..8 row windows, bitwise equal to the separate calls.
/// q8_out (optional, H==3072) receives the next norm's Q8_1 blocks from the same kernel.
/// The optional second norm output (next2_*) reuses the same updated BF16 streams without another write/read launch.
void wide_write_read(uint16_t* streams, const float* update, const uint16_t* write_logit,
                     const uint16_t* retention_logit, int H, int rows, float max_forget, const float* add,
                     const uint16_t* next_read_logit, const uint16_t* next_norm_w, float eps, float* next_out,
                     void* stream, void* q8_out = nullptr, const uint16_t* next2_read_logit = nullptr,
                     const uint16_t* next2_norm_w = nullptr, float* next2_out = nullptr,
                     void* next2_q8_out = nullptr);

// Causal depthwise conv of width 4 followed by SiLU. hist is [3][C] oldest first; conv_w is [C][4] BF16.
void conv4_silu(const float* raw, float* hist, const uint16_t* conv_w, int C, float* out, void* stream);

// Per-layer conv history layout: [3][3072] | [3][9216] | [3][4608]. The q, k and v calls write their own
// section of conv_slots_ inside the layer region.
inline int conv4_window_section_offset(int C) {
    return C == 3072 ? 0 : C == 9216 ? 3 * 3072 : C == 4608 ? 3 * 3072 + 3 * 9216 : -1;
}

// With state slots, T is at most 4. Without slots, T can span a prefill block.
// raw and out carry T rows at stride C. Thread i owns
// channel i across all rows, so the history shift across rows needs no barrier. conv_slot stores row t's
// post-row triple at conv_slot + (t+1) * slot_stride + gdp_index * 3 * 16896 + section offset. Slot 0 is
// never written and row T-1 writes no slot. slot_stride == 0 selects no slot writes.
void conv4_silu_window(const float* raw, float* hist, const uint16_t* conv_w, int C, float* out, float* conv_slot,
                       size_t slot_stride, int gdp_index, int T, void* stream);
// Q, K and V conv windows in one launch. Each section keeps the single-section arithmetic and slot layout.
struct Conv4Qkv {
    const float *qraw, *kraw, *vraw;
    float *qhist, *khist, *vhist;
    const uint16_t *qw, *kw, *vw;
    float *qout, *kout, *vout;
};
void conv4_silu_qkv_window(const Conv4Qkv& p, float* conv_slot, size_t slot_stride, int gdp_index, int T,
                           void* stream);
struct GdpBatchSeg {
    const float *qraw, *kraw, *vraw;
    float *qhist, *khist, *vhist;
    float *qconv, *kconv, *vconv;
    float *conv_slot;
    size_t conv_slot_stride;
    const float *gate, *decay, *beta;
    float *raw, *gated;
    void* gated_q8;
    float *state;
    float *gdp_slot;
    size_t gdp_slot_stride;
    int rows;
};
struct GdpBatch {
    GdpBatchSeg seg[8];
    int nseg;
};
void conv4_silu_qkv_batch(const GdpBatchSeg* segs, int nseg, const uint16_t* qw, const uint16_t* kw,
                          const uint16_t* vw, int gdp_index, void* stream);
void gdp_recurrence_batch(const GdpBatchSeg* segs, int nseg, const uint16_t* a_log, const uint16_t* dt_bias,
                          int gdp_index, const uint16_t* norm, float eps, void* stream);
// Covers 256-channel blocks (two 128-wide normalization groups) and writes normalized values.
void conv4_silu_norm_window(const float* raw, float* hist, const uint16_t* conv_w, int C, float* out, int T,
                            bool scale_q, void* stream);
// Same conv, SiLU, per-128 RMSNorm and Q scaling, writing BF16 bits with the RNE conversion that stage A of
// gdp_scan_tc applies to the FP32 rows. Valid only for the tensor-core scan geometry: T >= 64 and C a positive
// multiple of 256. Returns false without launching for any other geometry.
bool conv4_silu_norm_window_bf16(const float* raw, float* hist, const uint16_t* conv_w, int C, uint16_t* out, int T,
                                 bool scale_q, void* stream);

// Mixed-precision prompt scan. Overwrites Q, K, decay and beta. Never saves verification slots.
void gdp_prefill(float* q, float* k, const float* v, float* decay, float* beta, const uint16_t* a_log,
                 const uint16_t* dt_bias, float* state, int rows, float* out, void* stream, void* tc_scratch = nullptr);
// Same scan when Q and K already contain normalized conv outputs.
void gdp_prefill_normalized(float* q, float* k, const float* v, float* decay, float* beta, const uint16_t* a_log,
                            const uint16_t* dt_bias, float* state, int rows, float* out, void* stream,
                            void* tc_scratch = nullptr);
// Same scan when Q and K are packed BF16 rows from conv4_silu_norm_window_bf16. Runs the tensor-core scan only:
// returns false without launching when gdp_scan_tc_eligible is false.
bool gdp_prefill_normalized_bf16(const uint16_t* q, const uint16_t* k, const float* v, float* decay, float* beta,
                                 const uint16_t* a_log, const uint16_t* dt_bias, float* state, int rows, float* out,
                                 void* stream, void* tc_scratch = nullptr);
size_t gdp_scan_tc_scratch_bytes();
// Shared eligibility rule for gdp_scan_tc and gdp_scan_tc_bf16: rows >= 64, non-null state/state_out/scratch,
// 16-byte aligned Q/K/V/state buffers, 8-byte aligned out when present, and a scratch strip of at least 64 rows.
bool gdp_scan_tc_eligible(const void* q, const void* k, const float* v, const float* state, const float* state_out,
                          int rows, const float* out, const void* scratch);
bool gdp_scan_tc(const float* q, const float* k, const float* v, const float* decay, const float* beta,
                 float* state, float* state_out, int rows, float* out, void* scratch, void* stream);
// Same scan reading packed BF16 Q/K rows (conv4_silu_norm_window_bf16 output).
bool gdp_scan_tc_bf16(const uint16_t* q, const uint16_t* k, const float* v, const float* decay, const float* beta,
                      float* state, float* state_out, int rows, float* out, void* scratch, void* stream);

// GDP recurrence: 24 heads, kdim 128, vdim 64, 3 householder updates.
// q: [heads][kdim], k: [heads][house][kdim], v: [heads][house][vdim], decay_logits: [heads],
// beta_logits: [heads][house], a_log/dt_bias: [heads] BF16, state: [heads][vdim][kdim] float.
// T rows (at most 8 with slots). Each head retains its state across rows. q, k and v carry their rows at the
// given strides (the model passes 3072, 9216 and 4608), decay_logits T x heads and beta_logits T x heads x house.
// After row t (t < T-1) the post-row state lands at gdp_slot + (t+1) * slot_stride + gdp_index * 24 * 64 * 128;
// Slot 0 stays untouched. The final state remains live. Raw and Q8_1 outputs are optional.
struct GdpOutput {
    const float* gate;
    const uint16_t* norm;
    float eps;
    float* gated;
    void* q8;
    float* raw;
};
void gdp_recurrence_window(const float* q, const float* k, const float* v, const float* decay_logits,
                           const float* beta_logits, const uint16_t* a_log, const uint16_t* dt_bias, int heads, int kdim,
                           int vdim, int house, int T, int gdp_index, size_t q_stride, size_t k_stride, size_t v_stride,
                           float* state, float* gdp_slot, size_t slot_stride, GdpOutput out, size_t out_stride, void* stream);

// RMSNormGated over groups of group_size (x * silu(gate), RMS norm per group, multiply weight). weight: BF16.
// Optional q8_out receives the output Q8_1 blocks in the same launch (group_size a multiple of 32).
void rmsnorm_gated_groups(const float* x, const float* gate, const uint16_t* weight, int groups, int group_size, float eps,
                          float* out, void* stream, void* q8_out = nullptr);

// The same gated RMSNorm for T rows: one block per group per row, x and gate at
// T rows of row_stride, out at T rows of out_stride, and the shared weight at g * group_size + thread.
// The rows share nothing. q8_out (optional) receives every output row's Q8_1 blocks.
void rmsnorm_gated_groups_window(const float* x, const float* gate, const uint16_t* weight, int groups, int group_size,
                                 float eps, int T, size_t row_stride, float* out, size_t out_stride, void* stream,
                                 void* q8_out = nullptr);

// LayerNorm over one vector of n values with BF16 weight and bias.
void layernorm_vec(const float* x, const uint16_t* w, const uint16_t* b, int n, float eps, float* out, void* stream,
                   void* q8_out = nullptr);

// Indexer scores against n cached positions: scores[s] = sum_h weights[h] * weights_scale * relu(q_h . k_cache[s]).
void indexer_scores(const float* q, const float* weights, float weights_scale, const uint16_t* k_cache, int n, int heads,
                    int head_dim, float* scores, void* stream);
void store_indexer_k_norm_bf16_cell_mod(uint16_t* base, const int32_t* cell_dev, int add, int mod, const float* raw,
                                        const uint16_t* norm_w, const uint16_t* norm_b, float eps, void* stream);
void mtp_indexer_scores_bf16_ring_dyn(const float* q, const float* weights, float wscale, const uint16_t* rows,
                                      const int32_t* cell_dev, int add, int window, int cells, float* scores,
                                      int32_t* npos_dev, void* stream);
// Score up to 256 adjacent rows in tiles of sixteen. Each position's key is
// read and converted once for the whole tile. Row r reads q + r * q_row_stride, weights + r * w_row_stride, scores
// scores + r * score_row_stride, and its causal length is n_base + r * n_inc, the indexer_topk row convention.
// Per-row arithmetic is bit-identical to indexer_scores on the same inputs.
void indexer_scores_rows(const float* q, const float* weights, int64_t q_row_stride, int64_t w_row_stride,
                         float weights_scale, const uint16_t* k_cache, int n_base, int n_inc, int n_rows, int heads,
                         int head_dim, float* scores, int64_t score_row_stride, void* stream);
void indexer_sum_heads(const float* dots, const float* weights, int width, int rows, float scale,
                       float* scores, int64_t stride, void* stream);
// Top-k positions per row, descending score then ascending index, into out_idx[row][k].  Row r scores
// scores + r * row_stride, first n_base + r * n_inc (>= 1) positions; k must be a power of two <= 2048.
void indexer_topk(const float* scores, int n_rows, int64_t row_stride, int n_base, int n_inc, int k, int32_t* out_idx,
                  void* stream);
struct TopkBatch {
    struct Row {
        const float* scores;
        int length;
    } row[8];
};
struct Fp8ScoreBatch {
    struct Row {
        const uint8_t* cache;
        int length;
    } row[8];
};
void indexer_scores_fp8_sessions(const uint8_t* q, const float* weights, const Fp8ScoreBatch& batch, int rows,
                                 float* scores, int64_t pitch, void* stream);
// A zero length denotes a bypassed row. The workspace is only needed for long rows.
void indexer_topk_sessions(const TopkBatch& batch, int rows, int k, int32_t* out_idx, void* workspace, void* stream);
/// Map n selected local indices into a ring: idx[i] = (idx[i] + add) % mod.
void indexer_add_mod(int32_t* idx, int n, int add, int mod, void* stream);

// Store one sparse layer's KV row and one indexer K row.
void store_sparse_kv(uint16_t* k_cache, uint16_t* v_cache, int pos, const float* k, const float* v, int head_dim, void* stream);

// Batched MTP history rows (branches/halo-mistral/MTP-HISTORY.md): the caller stages BF16 rows in token order,
// hidden is [rows][H] device, cat is [rows][2H] device, and the K/V stores write rows at consecutive
// positions p0, p0+1, ... The projections run through bf16_proj_rows in the caller, not proj().
void embed_rmsnorm2_rows(const uint16_t* table, const float* hidden, int H, int rows, float eps,
                         const uint16_t* w_e, const uint16_t* w_h, float* cat, void* stream,
                         void* q8_out = nullptr);
void embed_rmsnorm2_f32_rows(const float* embed, const float* hidden, int H, int rows, float eps,
                             const uint16_t* w_e, const uint16_t* w_h, float* cat, void* stream,
                             void* q8_out = nullptr);
void rmsnorm_rows(const float* x, const uint16_t* w, int n, int rows, float eps, float* out, void* stream,
                  void* q8_out = nullptr);
void layernorm_rows(const float* x, const uint16_t* w, const uint16_t* b, int n, int rows, float eps, float* out,
                    void* stream, void* q8_out = nullptr);
void store_sparse_kv_rows(uint16_t* k_cache, uint16_t* v_cache, int p0, const float* k, const float* v, int head_dim,
                          int rows, void* stream);
void store_sparse_kv_cell_mod(uint16_t* k_cache, uint16_t* v_cache, const int32_t* cell_dev, int add, int mod,
                              const float* k, const float* v, int head_dim, void* stream);
void store_indexer_k_rows(uint16_t* k_cache, int p0, const float* k, int head_dim, int rows, void* stream);
void store_indexer_k(uint16_t* k_cache, int pos, const float* k, int head_dim, void* stream);

// Sparse MQA attention over k selected positions. q: [heads][head_dim], kv caches: [max_ctx][head_dim] BF16,
// Row r uses min(k + r, 2048) positions from idx[r][0..2048) or a contiguous prefix for null idx.
// Queries and output have shape [rows][heads][head_dim].
// With score_scratch [8][16][2048], small decode grids can distribute independent key tiles across SMs.
// Large prompt blocks can use online softmax.
void sparse_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* idx, int k, int rows,
                 int heads, int head_dim, float scale, float* out, void* stream, int64_t cache_row_stride = 0,
                 float* score_scratch = nullptr);
struct SparseBatch {
    struct Row {
        const uint16_t* keys;
        const uint16_t* values;
        const int32_t* indices;
        int count;
    } row[8];
};
/// Independent BF16 decode rows. Indices refer to each row's own cache bases.
void sparse_attn_batch(const float* q, const SparseBatch& batch, int rows, int heads, float scale, float* out,
                       void* stream, float* score_scratch);
/// sparse_attn whose selection length is read from device (`*k_dev + 1`, capped at 2048), for captured MTP steps.
void sparse_attn_dyn_k(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* idx,
                       const int32_t* k_dev, int rows, int heads, int head_dim, float scale, float* out, void* stream,
                       int64_t cache_row_stride = 0, float* score_scratch = nullptr);

// The tile kernel stays internal to ops.cu: naming a host function after a __global__ makes CUDA 13.5
// reject the kernel's own launch, so the gpu parity test reaches the frozen per-head kernel through the
// test-only sparse_attn_ref_for_test entry in ops.cu (declared in the test) and reads the block constants
// and shared-size helper above.
inline constexpr int kSparseTileG = 2;
inline constexpr int kSparseTileC = 128;
inline constexpr int kSparseQStride = 257;
constexpr size_t sparse_tile_shared_bytes(int g, int c) {
    return static_cast<size_t>(g) * 2048 * 4 + static_cast<size_t>(g) * kSparseQStride * 4 +
           static_cast<size_t>(c) * 516;
}

// Mistral MoE router: scores = sigmoid(logits), keys = scores + bias, top-k by key descending then index
// ascending, weights = selected scores renormalised and multiplied by 3.16.  ids: [n_rows][k] int32,
// weights: [n_rows][k] float (device).
void router_topk(const float* logits, const float* bias, int n_rows, int n_expert, int k, int32_t* ids, float* weights,
                 void* stream);

// MXFP8 block-32 projection: y[t][o] = sum_k x[t][k] * e4m3(code[o,k]) * 2^(scale[o,k/32]-127), t < n_tok.
// codes: [n_out][n_in] E4M3 bytes; scales: [n_out][n_in/32] UE8M0 bytes; x: [n_tok][n_in] fp32; y: [n_tok][n_out] fp32.
void mxfp8_proj(const uint8_t* codes, const uint8_t* scales, const float* x, float* y, int n_in, int n_out, int n_tok,
                void* stream);
// As mxfp8_proj, but output row o reads source weight row map[o] (map: [n_out] int32, device).
void mxfp8_proj_map_rows(const uint8_t* codes, const uint8_t* scales, const int32_t* map, const float* x, float* y,
                         int n_in, int n_out, int n_tok, void* stream);

// Six GDP input matrices in Q, K, V, gate, decay and beta order. Each output keeps its own stride.
struct GdpProjections {
    const uint16_t* weights[6];
    float* outputs[6];
};
void gdp_project_window(GdpProjections matrices, const float* x, int rows, void* stream);

// BF16 projection over a large row block: eight output columns and eight token rows per block
// with the same per-column arithmetic order as bf16_proj.  Bit-identical per column to bf16_proj.
void bf16_proj_rows(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok, void* stream);
void bf16_proj_small_rows(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok, void* stream);
constexpr int kBF16BatchMax = 8;
struct BF16BatchDesc {
    const uint16_t* w = nullptr;
    float* y = nullptr;
    int n_out = 0;
};
/// Batches up to kBF16BatchMax BF16 matrices sharing one float activation and width (n_in a multiple of 512,
/// >=1024) into one 256-thread-block launch; same arithmetic as bf16_gemv_fp32_mmvf_multi. Returns false without
/// launching when the shape, count or alignment is unsupported.
bool bf16_proj_batch(const float* x, int n_in, int n_tok, const BF16BatchDesc* matrices, int n_matrices, void* stream);
void bf16_proj_map_rows(const uint16_t* w, const int32_t* map, const float* x, float* y, int n_in, int n_out,
                        int n_tok, void* stream);
/// Same projection with clamped_relu2 and the BF16 rounding points applied to the output.
void bf16_proj_small_rows_relu2(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_tok,
                                void* stream);
// BF16 tensor-core prefill helpers: round fp32 activations to BF16 (RNE), and dequantize
// MXFP8 block-32 weights to BF16 exactly (E4M3 values have 4 significand bits, so scale * code fits BF16).
// Three-term split of an fp32 vector: hi = bf16(x), mid = bf16(x - hi), lo = bf16(x - hi - mid).
// f32_to_bf16_split writes hi and mid; f32_to_bf16_residual rewrites the mid buffer in place with lo.
void f32_to_bf16_split(const float* x, uint16_t* hi, uint16_t* mid, int64_t n, void* stream);
void f32_to_bf16_residual(const float* x, const uint16_t* hi, uint16_t* mid_lo, int64_t n, void* stream);
void f32_to_bf16(const float* x, uint16_t* out, int64_t n, void* stream);
void bf16_to_q8_0(const uint16_t* w, int64_t n, uint8_t* out, void* stream);
void mxfp8_to_bf16(const uint8_t* codes, const uint8_t* scales, uint16_t* out, int n_in, int n_out, void* stream);
void mxfp8_quantize_bf16(const uint16_t* weight_bf16, const uint32_t* qscale_f32, uint8_t* codes,
                         uint8_t* scales, int n_in, int n_out, void* stream);

// Reference FP8 cache paths (selectable --kv fp8):
// 528-byte sparse MQA KV row: [K e4m3(256) | V e4m3(256) | 4 fp32 power-of-two scales]; 132-byte
// indexer K row: [k e4m3(128) | fp32 power-of-two scale]. Inputs to the KV writer and the indexer
// K writer are BF16-rounded first, as the reference receives BF16 projection outputs.
void store_sparse_kv_fp8(uint8_t* cache_rows, int pos, const float* k, const float* v, void* stream);
void sparse_attn_fp8(const float* q, const uint8_t* cache_rows, const int32_t* idx, int k, int heads, float scale,
                     float* out, void* stream);
// Batch form: row r reads q[r][heads][256], idx[r][2048], and computes min(k + r, 2048) selected rows.
// Output is [n_rows][heads][256]. Per-row arithmetic matches sparse_attn_fp8 bit for bit.
void sparse_attn_fp8_batch(const float* q, const uint8_t* cache_rows, int64_t cache_row_stride, const int32_t* idx,
                           int k, int n_rows, int heads, float scale, float* out, void* stream);
// Prompt-oriented FP8 attention: sixteen heads per block, 32-key online-softmax tiles, 43 KiB shared memory.
void sparse_attn_fp8_online(const float* q, const uint8_t* cache_rows, int64_t cache_row_stride, const int32_t* idx,
                            int k, int n_rows, int heads, float scale, float* out, void* stream);
// Split the online key tiles across blocks to fill the card on short query batches, then combine in split order.
void sparse_attn_fp8_online_split(const float* q, const uint8_t* cache_rows, int64_t cache_row_stride,
                                  const int32_t* idx, int k, int n_rows, int heads, float scale,
                                  float* partial_out, float* partial_m, float* partial_l, int splits, float* out,
                                  void* stream);
// Split-cache FP8 online attention: reads selected logical cells directly from the split KV cache.
// dev_rows holds [prefix] resident rows followed by [ring_cells] ring slots; host_rows is the mapped
// device pointer to cells >= prefix. Cell p resolves to dev_rows[p] when p < prefix, to
// dev_rows[prefix + (p & (ring_cells - 1))] when ring_cells > 0 and ring_tags[p & (ring_cells - 1)] == p,
// and otherwise to host_rows[p - prefix]. Rows are 528-byte FP8 rows. Arithmetic, tile boundaries,
// split selection/combine and output order match sparse_attn_fp8_online(_split) after gathering the same
// cells. k is in [1, 2048] with row r selecting min(k + r, 2048) entries from idx[r][2048]; heads must
// be 16, n_rows in [1, 65535], splits in [1, 16] (splits > 1 requires partial_out, partial_m and
// partial_l), prefix >= 0, and ring_cells == 0 or a power of two with ring_tags. Launches kernels only
// and returns false without launching for unsupported geometry, so valid calls are stream-capture safe.
bool sparse_attn_fp8_online_split_cache(const float* q, const uint8_t* dev_rows, const uint8_t* host_rows,
                                        int prefix, int ring_cells, const int32_t* ring_tags, const int32_t* idx,
                                        int k, int n_rows, int heads, float scale, float* out, void* stream,
                                        int splits = 1, float* partial_out = nullptr, float* partial_m = nullptr,
                                        float* partial_l = nullptr);
// Split-key FP8 attention for small decode windows: each split writes unnormalized output plus its max and sum,
// and the combine kernel merges splits in order. Arithmetic matches no single-split call bit for bit.
void sparse_attn_fp8_split(const float* q, const uint8_t* cache_rows, int64_t cache_row_stride, const int32_t* idx,
                           int k, int n_rows, int heads, float scale, float* partial_out, float* partial_m,
                           float* partial_l, int splits, float* out, void* stream);
struct SparseFp8Batch {
    struct Row {
        const uint8_t* cache;
        const int32_t* indices;
        int count;
    } row[8];
};
void sparse_attn_fp8_sessions(const float* q, const SparseFp8Batch& batch, int n_rows, int heads, float scale,
                              float* partial_out, float* partial_m, float* partial_l, int splits, float* out, void* stream);
// Graph-safe dynamic-count FP8 sparse attention. Row r selects min(*k_dev + 1 + r, 2048) keys from idx[r][2048].
// splits == 1 runs the batch/tile path, matching sparse_attn_fp8_batch at the same width. splits in [2, 16]
// runs the split path and combines in split order, matching sparse_attn_fp8_split at the same width.
// Returns false without launching for unsupported geometry or missing split buffers.
bool sparse_attn_fp8_dyn_k(const float* q, const uint8_t* cache_rows, int64_t cache_row_stride,
                           const int32_t* idx, const int32_t* k_dev, int n_rows, int heads, float scale,
                           float* out, void* stream, int splits = 1, float* partial_out = nullptr,
                           float* partial_m = nullptr, float* partial_l = nullptr);
// Gather selected sparse KV rows, in ids order, from a host-backed (mapped) cache into a VRAM scratch.
// ids == nullptr selects the contiguous prefix [0, n).  n must be in [1, 2048].
void gather_kv_rows_bf16(const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* ids, int n,
                         uint16_t* k_scratch, uint16_t* v_scratch, void* stream);
// Gather selected BF16 rows for several query rows into per-row scratch segments. Row r selects
// min(nk_base + r, 2048) cells from ids[r][2048] (or contiguous positions when ids is null) and writes
// them at scratch + r * row_stride (row_stride in uint16 elements).
void gather_kv_rows_bf16_batch(const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* ids, int nk_base,
                               int n_rows, uint16_t* k_scratch, uint16_t* v_scratch, int64_t row_stride, void* stream);
void gather_kv_rows_fp8(const uint8_t* cache_rows, const int32_t* ids, int n, uint8_t* scratch, void* stream);
// Gather indexed FP8 rows for several query rows into per-row scratch segments. Row r selects
// min(nk_base + r, 2048) cells from ids[r][2048] and writes them at scratch + r * row_stride.
void gather_kv_rows_fp8_batch(const uint8_t* cache_rows, const int32_t* ids, int nk_base, int n_rows,
                              uint8_t* scratch, int64_t row_stride, void* stream);
// Split KV streaming (--kv-resident): cells [0, prefix) live in the VRAM arrays, cells [prefix, ...) in the
// mapped host arrays.  The selects are the same as the single-array gathers above.
void gather_kv_rows_bf16_split(const uint16_t* dev_k, const uint16_t* dev_v, const uint16_t* host_k,
                               const uint16_t* host_v, int prefix, const int32_t* ids, int n,
                               uint16_t* k_scratch, uint16_t* v_scratch, void* stream);
void gather_kv_rows_bf16_split_batch(const uint16_t* dev_k, const uint16_t* dev_v, const uint16_t* host_k,
                                     const uint16_t* host_v, int prefix, const int32_t* ids, int nk_base, int n_rows,
                                     uint16_t* k_scratch, uint16_t* v_scratch, int64_t row_stride, void* stream);
void gather_kv_rows_fp8_split(const uint8_t* dev_rows, const uint8_t* host_rows, int prefix, const int32_t* ids,
                              int n, uint8_t* scratch, void* stream);
void gather_kv_rows_fp8_split_batch(const uint8_t* dev_rows, const uint8_t* host_rows, int prefix, const int32_t* ids,
                                    int nk_base, int n_rows, uint8_t* scratch, int64_t row_stride, void* stream);
struct Fp8GatherBatch {
    struct Row {
        const uint8_t* dev;
        const uint8_t* host;
        const int32_t* tags;
        const int32_t* ids;
        uint8_t* dst;
        int count;
    } row[8];
};
void gather_kv_fp8_sessions(const Fp8GatherBatch& batch, int rows, int prefix, int ring_cells, void* stream);
// Beyond the prefix, read VRAM only when the direct-mapped slot holds the requested logical cell.
void stage_kv_fp8_recent(const uint8_t* dev, const uint8_t* host, int prefix, int ring_cells, const int32_t* tags,
                         int first, int end, uint8_t* stage, void* stream);
void stage_kv_bf16_recent(const uint16_t* dev_k, const uint16_t* dev_v, const uint16_t* host_k,
                          const uint16_t* host_v, int prefix, int ring_cells, const int32_t* ring_tags,
                          int first, int end, uint16_t* k_stage, uint16_t* v_stage, void* stream);
void gather_kv_rows_bf16_split_batch_ring(const uint16_t* dev_k, const uint16_t* dev_v, const uint16_t* host_k,
                                          const uint16_t* host_v, int prefix, int ring_cells, const int32_t* ring_tags,
                                          const int32_t* ids, int nk_base, int n_rows, uint16_t* k_scratch,
                                          uint16_t* v_scratch, int64_t row_stride, void* stream);
void gather_kv_rows_fp8_split_batch_ring(const uint8_t* dev_rows, const uint8_t* host_rows, int prefix,
                                         int ring_cells, const int32_t* ring_tags, const int32_t* ids, int nk_base,
                                         int n_rows, uint8_t* scratch, int64_t row_stride, void* stream);
// Graph-safe dynamic-count form of gather_kv_rows_fp8_split_batch_ring: row r copies
// min(*pos_dev + 1 + r, 2048) selected rows from ids[r][2048], byte-identical to the host-count gather at that width.
// Returns false without launching for unsupported geometry.
bool gather_kv_rows_fp8_split_batch_ring_dyn(const uint8_t* dev_rows, const uint8_t* host_rows, int prefix,
                                             int ring_cells, const int32_t* ring_tags, const int32_t* ids,
                                             const int32_t* pos_dev, int n_rows, uint8_t* scratch,
                                             int64_t row_stride, void* stream);
void kv_ring_tag_rows(int32_t* ring_tags, int ring_mask, int64_t pos, int rows, void* stream);
void store_sparse_kv_fp8_dyn_ring(const uint8_t* dev_rows, const uint8_t* host_rows, int kv_resident, int ring_cells,
                                  int32_t* ring_tags, const int32_t* cell_dev, int add, const float* k, const float* v,
                                  void* stream);
void store_sparse_kv_fp8_rows_ring(const uint8_t* dev_rows, const uint8_t* host_rows, int64_t keep_cells,
                                   int ring_cells, int32_t* ring_tags, int64_t pos, int rows, const float* k,
                                   const float* v, void* stream);
// Fused streamed BF16 row store: writes device prefix cells [0, kv_resident), mapped host tail cells
// [kv_resident, ...), recent-window ring slots and ring tags in one launch. Matches store_target_kv_bf16_into
// bytes and tag updates. Returns false without launching for unsupported geometry.
bool store_sparse_kv_bf16_rows_ring(uint16_t* dev_k, uint16_t* dev_v, uint16_t* host_k, uint16_t* host_v,
                                    int kv_resident, int ring_cells, int32_t* ring_tags, int64_t pos, int rows,
                                    const float* k, const float* v, void* stream);
// Quantize indexer queries q[n_tokens][heads][128] and weights[n_tokens][heads] into q_codes and
// weights_out = bf16(weight) * q_scale * weights_scale (the q scale folded into the head weights).
void quantize_indexer_q_fp8(const float* q, const float* weights, int n_tokens, int heads, float weights_scale,
                            float amax_floor, uint8_t* q_codes, float* weights_out, void* stream);
// Fused indexer K LayerNorm + BF16 rounding + FP8 quantize into one 132-byte row.
void store_indexer_k_norm_fp8(const float* k_raw, const uint16_t* norm_w, const uint16_t* norm_b, float eps,
                              float amax_floor, uint8_t* row, void* stream);
void indexer_scores_fp8(const uint8_t* q_codes, const float* weights_out, const uint8_t* cache_rows, int n, int heads,
                        int head_dim, float* scores, void* stream);
// Score adjacent FP8 query rows while each cached key row is read once. Row r has causal length
// n_base + r * n_inc, q_codes at r * q_row_stride bytes, weights_out at r * w_row_stride floats, and
// scores at r * score_stride. Per-row arithmetic matches indexer_scores_fp8 bit for bit.
void indexer_scores_fp8_rows(const uint8_t* q_codes, const float* weights_out, int64_t q_row_stride,
                             int64_t w_row_stride, const uint8_t* cache_rows, int n_base, int n_inc, int n_rows,
                             int heads, int head_dim, float* scores, int64_t score_stride, void* stream);
// Prompt-tile FP8 indexer scores on the f16 tensor cores (E4M3 is exact in f16; FP32 accumulation), for
// four heads of 128 values. The head dots are combined in head order.
void indexer_scores_fp8_rows_tc(const uint8_t* q_codes, const float* weights_out, int64_t q_row_stride,
                                int64_t w_row_stride, const uint8_t* rows, int n_base, int n_inc, int n_rows,
                                float* scores, int64_t score_stride, void* stream);
void indexer_scores_fp8_rows_tc_dyn(const uint8_t* q_codes, const float* weights_out, int64_t q_row_stride,
                                    int64_t w_row_stride, const uint8_t* rows, const int32_t* pos_dev, int base_off,
                                    int n_rows, int stride_off, float* scores, void* stream);
// CUDA-graph-safe variants whose causal position is read from a device word (updated before a graph launch).
void store_sparse_kv_fp8_dyn(const uint8_t* dev_rows, const uint8_t* host_rows, int kv_resident,
                             const int32_t* cell_dev, int add, const float* k, const float* v, void* stream);
void store_sparse_kv_fp8_rows(const uint8_t* dev_rows, const uint8_t* host_rows, int64_t keep_cells, int64_t pos,
                              int rows, const float* k, const float* v, void* stream);
// Batched graph-safe variants: row t reads cell *pos_dev + base_off + t (or *pos_dev + t for indexer K).
// Returns false without launching for unsupported geometry.
bool store_sparse_kv_fp8_rows_dyn_ring(const uint8_t* dev_rows, const uint8_t* host_rows, int kv_resident,
                                       int ring_cells, int32_t* ring_tags, const int32_t* pos_dev, int base_off,
                                       int rows, const float* k, const float* v, void* stream);
bool store_indexer_k_norm_fp8_rows_dyn(uint8_t* base, const int32_t* pos_dev, int rows, const float* raw,
                                       const uint16_t* norm_w, const uint16_t* norm_b, float eps, float amax_floor,
                                       void* stream);
// Query quantization is position-independent and writes rows 0..rows-1 of q_codes and weights_out.
bool quantize_indexer_q_fp8_dyn(const float* q, const float* weights, const int32_t* pos_dev, int rows, int heads,
                                float weights_scale, float amax_floor, uint8_t* q_codes, float* weights_out,
                                void* stream);
void store_indexer_k_norm_fp8_dyn(uint8_t* base, const int32_t* cell_dev, int add, const float* raw,
                                  const uint16_t* norm_w, const uint16_t* norm_b, float eps, float amax_floor,
                                  void* stream);
void store_indexer_k_norm_fp8_cell_mod(uint8_t* base, const int32_t* cell_dev, int add, int mod, const float* raw,
                                       const uint16_t* norm_w, const uint16_t* norm_b, float eps, float amax_floor,
                                       void* stream);
void store_indexer_k_norm_fp8_rows(uint8_t* base, int64_t pos, int rows, const float* raw, const uint16_t* norm_w,
                                   const uint16_t* norm_b, float eps, float amax_floor, void* stream);
void indexer_scores_fp8_dyn(const uint8_t* q_codes, const float* weights_out, const uint8_t* cache_rows,
                            const int32_t* pos_dev, int base_off, int heads, int head_dim, float* scores, void* stream);
void indexer_scores_fp8_rows_dyn(const uint8_t* q_codes, const float* weights_out, int64_t q_row_stride,
                                 int64_t w_row_stride, const uint8_t* cache_rows, const int32_t* pos_dev,
                                 int base_off, int n_rows, int stride_off, int heads, int head_dim, float* scores,
                                 void* stream);
void mtp_indexer_scores_fp8_ring_dyn(const uint8_t* q_codes, const float* weights_out, const uint8_t* rows,
                                     const int32_t* cell_dev, int add, int window, int cells, float* scores,
                                     int32_t* npos_dev, void* stream);
void indexer_ring_add_mod_dyn(int32_t* idx, int n, const int32_t* cell_dev, int add, int window, int cells,
                              void* stream);
void indexer_topk_dyn(const float* scores, int n_rows, const int32_t* pos_dev, int base_off, int stride_off,
                      int n_inc, int k, int32_t* out_idx, void* stream);
size_t indexer_topk_workspace_bytes();
void indexer_topk_dyn_ws(const float* scores, int n_rows, const int32_t* pos_dev, int base_off, int stride_off,
                         int n_inc, int k, int32_t* out_idx, void* workspace, void* stream);
// Host-known positions variant of indexer_topk_dyn_ws: row r scores scores + r * row_stride over its first
// n_base + r * n_inc (>= 1) positions, with the same 128-block histogram and ordered result as
// indexer_topk_kernel.  n_rows <= 256, k a power of two <= 2048, workspace from indexer_topk_workspace_bytes().
void indexer_topk_ws_host(const float* scores, int n_rows, int64_t row_stride, int n_base, int n_inc, int k,
                          int32_t* out_idx, void* workspace, void* stream);

// Clamped squared ReLU with the reference BF16 rounding point.
void clamped_relu2(const float* in, int n, float* out, void* stream);
// Same activation written directly as BF16 bits, ready for a BF16 GEMM input.
void clamped_relu2_bf16(const float* in, int n, uint16_t* out, void* stream);

// One MoE layer's selected experts. blobs: device array of n_exp blob pointers, each blob_bytes; x: [latent];
// weights: [n_exp] routing weights; scratch_h: [n_exp][hidden] float; out: [latent].
void mxfp4_expert_ffn(const uint8_t* const* blobs, int n_exp, const float* x, const float* weights, int latent, int hidden,
                      float* scratch_h, float* out, void* stream);
// Grouped routed experts: for a block's selection entries [start, start+count) sorted by expert, blob_ptrs[e] is
// the blob of entry e, rows[e] its token row and entries[e] its row*topk+sel index.  w1 computes the activation
// for each active entry into h_group, w2 its unweighted latent contribution into partials[entry*latent], and
// combine adds the top-k contributions in selection order into out[rows][latent].
void mxfp4_expert_w1_group(const uint64_t* blob_ptrs, const int32_t* rows, int start, int count, const float* x_rows,
                           float* h_group, int latent, int hidden, void* stream);
void mxfp4_expert_w2_group(const uint64_t* blob_ptrs, const int32_t* entries, int start, int count, const float* h_group,
                           float* partials, int latent, int hidden, void* stream);
// Split-activation tensor prefill: w1 multiplies three BF16 activation terms and sums them in FP32
// before the reference activation rounding; w2 takes the reference's already BF16-rounded activation.
bool mxfp4_prefill_precise(void* handle, const uint8_t* blob, const float* x, const int32_t* rows, int n,
                           uint16_t* scratch, float* hidden, int hidden_rows, float* out, void* stream);
bool mxfp4_prefill_fast(void* handle, const uint8_t* blob, const float* x, const int32_t* rows, int n,
                        uint16_t* scratch, float* hidden, int hidden_rows, float* out, void* stream);
// Grouped MXFP4 prefill: task_blob/start/rows describe expert tiles of up to 96 routed rows. w1 reads
// FP32 x through the BF16 activation split (1, 2 or 3 terms) into BF16 h_act; w2 multiplies BF16 h_act into
// FP32 partials. Both decode weights in shared memory and use BF16 tensor cores.
bool mxfp4_prefill_grouped_w1(const uint64_t* task_blob, const int32_t* task_start, const int32_t* task_rows,
                              int n_tasks, const int32_t* token_rows, const float* x, uint16_t* h_act, int terms,
                              void* stream, const uint16_t* split_x = nullptr);
void mxfp4_prefill_split2(const float* x, uint16_t* out, int64_t rows, void* stream);
bool mxfp4_prefill_grouped_w2(const uint64_t* task_blob, const int32_t* task_start, const int32_t* task_rows,
                              int n_tasks, const uint16_t* h_act, float* partials, void* stream,
                              bool colmajor_down = false);
// Device-plan decode form: each task is one unique resident expert, with task_rows[i] token rows starting at
// task_start[i] in token_rows.  The active task count is read from count_dev so the same kernels run inside a
// captured decode graph.
bool mxfp4_prefill_grouped_w1_dev(const uint64_t* task_blob, const int32_t* task_start, const int32_t* task_rows,
                                  const int32_t* token_rows, const int32_t* count_dev, const float* x,
                                  uint16_t* h_act, int terms, int max_tasks, void* stream,
                                  const uint16_t* split_x = nullptr);
bool mxfp4_prefill_grouped_w2_dev(const uint64_t* task_blob, const int32_t* task_start, const int32_t* task_rows,
                                  const int32_t* count_dev, const uint16_t* h_act, float* partials, int max_tasks,
                                  void* stream, bool colmajor_down = false);
/// Permute a row-major W2 region [codes][scales] into the lossless column-major layout in another buffer.
void mxfp4_permute_down_colmajor_dev(const uint8_t* src_w2, uint8_t* dst_w2, void* stream);
void mxfp4_expert_combine(const int32_t* order, const float* weights, const float* partials, int rows, int topk, int latent, float* out,
                          void* stream);

// Device-planned decode MoE tail: the plan kernel classifies this layer's entries against the device residency
// table, builds grouped resident pointers/rows and publishes the CPU job list in the mapped mailbox.  The CPU
// service writes its partials into the mapped mailbox and raises `ack`; the wait kernel holds combine until then.
void mxfp4_device_plan(const int32_t* ids, int rows, int topk, int n_experts, int seq,
                       const int32_t* res_layer, const uint64_t* slot_ptrs, int n_slots, DeviceMoeLayerPlan* plan,
                       MoeLayerMailbox* mailbox_m, const float* x, int latent, void* stream);
void mxfp4_expert_w1_group_dev(const uint64_t* blob_ptrs, const int32_t* rows, const int32_t* count_dev,
                               const float* x_rows, float* h_group, int latent, int hidden, int max_entries,
                               void* stream);
void mxfp4_expert_w2_group_dev(const uint64_t* blob_ptrs, const int32_t* entries, const int32_t* count_dev,
                               const float* h_group, float* partials, int latent, int hidden, int max_entries,
                               void* stream);
void mxfp4_device_wait(const int32_t* count_cpu_dev, const uint32_t* ack_dev, uint32_t seq, void* stream);
void mxfp4_expert_combine_dev(const int32_t* order, const int32_t* kind, const float* weights,
                              const float* partials, const float* cpu_partials_m, int rows, int topk, int latent,
                              float* out, void* stream);
/// Combined wait and combine: each block waits for count_cpu_dev > 0 until ack_dev >= seq, then combines.
void mxfp4_expert_combine_dev_wait(const int32_t* order, const int32_t* kind, const float* weights,
                                   const float* partials, const float* cpu_partials_m, int rows, int topk, int latent,
                                   float* out, const int32_t* count_cpu_dev, const uint32_t* ack_dev, uint32_t seq,
                                   uint32_t* release_dev, void* stream);

}  // namespace halo::models::mistral5::kernels
