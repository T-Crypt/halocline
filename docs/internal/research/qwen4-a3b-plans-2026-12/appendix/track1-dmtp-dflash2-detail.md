# Appendix C: Track 1 detail: DMTP(D2) topology, kernels and decode cycle

> **Unverified external draft. Not a plan.** The maintainer brought this text to a research session on
> 2026-12-08 and 09, and this page keeps it word for word below the rule. It has known defects: wrong hardware numbers, misattributed
> citations, kernels that have never compiled, and performance figures with no run behind them. Do not build from it
> and do not quote its numbers. The review is in [`../post-day4-review.md`](../post-day4-review.md); the ranked plan is in
> [`../README.md`](../README.md).

---

Research in: 

(Note: I couldn't access arxiv.org/html/2611.37561 directly due to a fetch error, so the DMTP anchor-handoff mechanics draw from the corresponding Google Search summaries on similar webpages alongside the directly inspected RadixArk/Qwen4-35B-A3B-Dflash2 checkpoint configuration, Inco AI’s DFlash 2 technical release, and SpecForge’s DFlash2 specification.)1. Exact DMTP(D2) Topology & sm_89 Roofline EconomicsInspecting RadixArk/Qwen4-35B-A3B-Dflash2/config.json and SpecForge’s DFlash2DraftModel contract reveals an architectural gift for a 24 GB RTX 4090 (sm_89). Every hyperparameter of the 395M-parameter DFlash2 drafter aligns cleanly with Qwen4-35B-A3B and sm_89’s 72 MiB L2 cache:Shared Vocabulary Spine (0 B Extra Embedding/Head VRAM): has_embed_tokens = false, tie_word_embeddings = false, and vocab_size = draft_vocab_size = 248,320, meaning DFlash2 reuses the target model's pinned/VRAM token embeddings and LM head directly with mask_token_id = 248077 (<|MASK|>)Fixed 10.57 MiB L2-Resident KV Ring Buffer (Even at 1M Context): All num_hidden_layers = 5 layers (hidden_size = 2048, intermediate_size = 6144 SiLU SwiGLU, 16 Q heads / 2 KV heads, head_dim = 128, full Neox RoPE rope_theta = 1e7, partial_rotary_factor = 1.0) use sliding_attention with sliding_window = 2048—capping DFlash2’s entire KV cache at 5 × 2064 × 2 × 128 × 2 × 2 B = 10.57 MiB regardless of whether target context is 8K, 262K, or 1,048,576 tokensTarget Context Feature Taps: Taps target_layer_ids = [19, 23, 27, 31, 35] (5 × 2048 = 10,240 dims) from the last target verify pass and fuses them into 2048 dims for verified context KV2-Tap Grouped Dynamic Causal Convolutions (Suffix Decay Fix): Wraps before and after each attention and MLP sublayer (4 per layer × 5 layers = 20 nodes) with conv_kernel_size = 2 and conv_group_size = 16 (128 channel groups): $y_t = (w_{\text{base},0} + \Delta k_{t,0}) \odot x_t + (w_{\text{base},1} + \Delta k_{t,1}) \odot x_{t-1}$Low-Rank Bilinear Path Selector (+20% Coherent Block Survival): Retains selector_top_k = 16 unary candidates per slot and scores all adjacent candidate pairs $(a, b)$ in parallel with selector_rank = 256 codebooks via $S_t(a, b) = U_t(b) + \langle A(a) \odot H(h_t), B(b) \rangle$How DMTP(D2) Eliminates Slot-1 Mask Blindness (T = 8 Tensor-Core Tile Alignment)In standalone DFlash2, input slot 0 holds the target’s newly sampled bonus token $y_0$ (at sequence index $P$), while slots 1..7 hold blind <|MASK|> tokens (248077). In DMTP(D2), we exploit Qwen4-35B-A3B’s pretrained BF16 native mtp.* head (~89–93% top-1 accuracy on $y_1$) to advance the known-token frontier by one full position before DFlash2 executes:Native MTP (T = 1): Consumes (h_target[P - 1], Embed(y_0)) and drafts $y_1$ (at $P + 1$).Parallel DFlash2 (7 Active Slots $\rightarrow$ T_verify = 8): Feeds [y_0 (slot 0), y_1 (slot 1, concrete token!), <|MASK|> × 5 (slots 2..6)].Slot 1 has zero <|MASK|> tokens in its causal attention or dynamic 2-tap convolution history ((y_0, y_1) are both real tokens) and predicts $y_2$.Slots 2..6 condition their causal convolutions and attention on concrete (y_0, y_1) and predict $y_3 \dots y_7$.The bilinear path selector pins slot 1’s predecessor strictly to $a_1 = y_1$ and traces the coherent 6-token continuation $(y_2, \dots, y_7)$ across the 16 × 16 pairwise lattice.Target Verify (T = 8, Exact mma.sync.m16n8k32 N = 8 Hardware Tile): Evaluates [y_0, y_1, y_2, y_3, y_4, y_5, y_6, y_7] in a single batch-invariant pass (0 tile padding waste, 0.000000 KLD).Graph Stage (Single Captured Iteration)Active Weights / Bytes Readsm_89 Latency (1,008 GB/s)Extra VRAM Cost1. Async Pinned FP8 Layer-2 PLE (T=8)16.9 KiB over PCIe (overlapped w/ L0–L1)0.00 ms (hidden)0 MiB2. Target 40-Layer Verify (T=8, UD-Q8_K_XL + FP8-TC)~3.35 GiB experts/dense + 22.3 MiB QSA KV~3.42 ms0 MiB (base)3. Exact INT8/FP8 TC Target LM Head + Rejection + GDN Commit508 MiB shared LM head + 1.4 MiB L2 GDN delta~0.55 ms1.5 MiB scratch4. Native mtp.* Draft Step (T=1 $\rightarrow y_1$)~145 MiB active MTP layer (Q8/FP8) + shortlist/head~0.24 ms(already in pack)5. Parallel DFlash2 5-Layer Block (7 slots) + Path Selector262 MiB backbone + 10.6 MiB L2 KV + head/selector~0.45–0.76 ms~402 MiB totalFull DMTP(D2) Graphed Cycle (\tau \approx 5.2–6.1 tok/round)~4.27–4.65 GiB / round~4.66–4.97 ms18.58 / 24.0 GiB @ 262KAt 5.2 to 6.1 accepted tokens per 4.75 ms CUDA-graphed cycle, single-4090 UD-Q8_K_XL throughput scales directly into the 410–490+ tok/s range while holding 100% VRAM expert residency and exact 0.000000 KLD to T=1 decoding.2. Persistent CUDA-Graph State & Weight Contracts (include/halo/dmtp_dflash2.cuh)To capture the entire verify-rollback-draft cycle in a single persistent CUDA Graph, zero host scalars may depend on the dynamically accepted token count $k \in [0, 7]$. All ring-buffer pointers, causal masks, GDN state commits, and output buffers operate on device-resident state DMTPDeviceState:Code snippet#pragma once
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace halo::dmtp {

constexpr int VERIFY_W          = 8;      // [y_0, y_1(MTP), y_2..y_7(DFlash2)] -> exact m16n8k32 N=8 tile
constexpr int DFLASH_SLOTS      = 7;      // Slots 0..6: [y_0, y_1, MASK, MASK, MASK, MASK, MASK]
constexpr int DFLASH_PRED_SLOTS = 6;      // Slots 1..6 predict y_2..y_7
constexpr int DFLASH_LAYERS     = 5;
constexpr int DFLASH_HIDDEN     = 2048;
constexpr int DFLASH_INTER      = 6144;
constexpr int DFLASH_Q_HEADS    = 16;
constexpr int DFLASH_KV_HEADS   = 2;
constexpr int DFLASH_HEAD_DIM   = 128;
constexpr int DFLASH_WINDOW     = 2048;
constexpr int DFLASH_RING_CAP   = 2064;   // 2048 sliding window + 16 lookahead guard (10.57 MiB total)
constexpr int DFLASH_CONV_GROUPS= 128;    // hidden_size(2048) / group_size(16)
constexpr int SELECTOR_RANK     = 256;
constexpr int SELECTOR_TOPK     = 16;
constexpr int VOCAB_SIZE        = 248320;
constexpr int32_t MASK_TOKEN_ID = 248077; // <|MASK|> from RadixArk/Qwen4-35B-A3B-Dflash2 config.json

// Target layers tapped during the 40-layer verify forward pass
constexpr int TARGET_TAP_LAYERS[5] = {19, 23, 27, 31, 35};

struct DFlash2ConvNode {
    const __nv_bfloat16* w_dyn_proj; // [256, 2048] -> projects x_t to [128 groups, 2 taps] (zero-init)
    const float*         w_base;     // [2048, 2]   -> base channel weights (init [1.0f, 0.0f])
};

struct DFlash2LayerWeights {
    const float*         input_norm;    // [2048]
    DFlash2ConvNode      pre_attn_conv;
    const uint8_t*       wq_fp8;        // [2048, 2048] FP8_E4M3 + block-32 FP16 scale
    const __half*        wq_scale;
    const uint8_t*       wk_fp8;        // [256,  2048]
    const __half*        wk_scale;
    const uint8_t*       wv_fp8;        // [256,  2048]
    const __half*        wv_scale;
    const uint8_t*       wo_fp8;        // [2048, 2048]
    const __half*        wo_scale;
    DFlash2ConvNode      post_attn_conv;

    const float*         post_attn_norm;// [2048]
    DFlash2ConvNode      pre_mlp_conv;
    const uint8_t*       w_gate_fp8;    // [6144, 2048]
    const __half*        w_gate_scale;
    const uint8_t*       w_up_fp8;      // [6144, 2048]
    const __half*        w_up_scale;
    const uint8_t*       w_down_fp8;    // [2048, 6144]
    const __half*        w_down_scale;
    DFlash2ConvNode      post_mlp_conv;
};

struct DFlash2ModelWeights {
    // Context conditioning from target_layer_ids [19, 23, 27, 31, 35]
    const uint8_t*       fc_target_fp8;    // [2048, 10240]
    const __half*        fc_target_scale;
    const float*         fc_norm;          // [2048]

    // Optional DMTP fine-tuned residual bridge (nullptr for zero-shot stock MTP + stock DFlash2)
    const __nv_bfloat16* w_dmtp_bridge;    // [2048, 2048] or nullptr

    DFlash2LayerWeights  layers[DFLASH_LAYERS];
    const float*         final_norm;       // [2048]

    // Low-Rank Bilinear Path Selector: S_t(a,b) = U_t(b) + <A(a) * H(h_t), B(b)>
    const __nv_bfloat16* selector_W_H;     // [256, 2048] (1.0 MiB)
    const uint8_t*       selector_A_fp8;   // [248320, 256] FP8_E4M3 (60.6 MiB)
    const __half*        selector_A_scale; // [248320] per-token row scale (0.47 MiB)
    const uint8_t*       selector_B_fp8;   // [248320, 256] FP8_E4M3 (60.6 MiB)
    const __half*        selector_B_scale; // [248320] per-token row scale (0.47 MiB)

    // Shared references to Target Model's embedding & LM head (0 duplicate VRAM bytes)
    const uint8_t*       shared_lm_head_q8;
    const __half*        shared_lm_head_scale;
};

// Device-resident control & ring-buffer block (100% mutated on-GPU inside the CUDA Graph)
struct alignas(64) DMTPDeviceState {
    int32_t  cur_pos;                       // Sequence index of InputTokens[0] (current anchor y_0)
    int32_t  last_acc_k;                    // Number of draft tokens accepted in current round (0..7)
    int32_t  next_verify_tokens[VERIFY_W];  // [y_0, y_1(MTP), y_2..y_7(DFlash2)] fed into NEXT graph launch
    int32_t  dflash_input_tokens[DFLASH_SLOTS]; // [y_0, y_1, 248077, 248077, 248077, 248077, 248077]

    // Streamed output ring buffer mapped to pinned host memory so the HTTP SSE thread polls tokens with 0 sync!
    int32_t* host_mapped_out_tokens;        // [max_gen_tokens]cudaHostAllocMapped
    int32_t* host_mapped_out_count;         // Atomic/monotonic total generated token counter

    // Target feature taps captured during 40-layer verify: [5 layers, VERIFY_W=8, 2048] (640 KiB, L2-resident!)
    float    target_taps[5][VERIFY_W][DFLASH_HIDDEN];
    float    target_final_h[VERIFY_W][DFLASH_HIDDEN]; // Final norm hidden state for Native MTP handoff

    // DFlash2 10.57 MiB fixed sliding-window KV circular buffer: [5 layers, 2064 slots, 2 KV heads, 128 dim]
    __half   dflash_k_ring[DFLASH_LAYERS][DFLASH_RING_CAP][DFLASH_KV_HEADS][DFLASH_HEAD_DIM];
    __half   dflash_v_ring[DFLASH_LAYERS][DFLASH_RING_CAP][DFLASH_KV_HEADS][DFLASH_HEAD_DIM];

    // Causal 2-tap depthwise conv boundary state x_{-1} at cur_pos - 1: [5 layers, 4 sublayers, 2048] (160 KiB)
    float    conv_prev_x[DFLASH_LAYERS][4][DFLASH_HIDDEN];

    // Exact Lossless Proposal Distribution Metadata for Stochastic Rejection Sampling (temp > 0)
    float    mtp_y1_prob;                                         // q_mtp(y_1)
    float    mtp_full_probs[VOCAB_SIZE];                          // Full MTP softmax for t=0 residual resampling
    int32_t  sel_cand_ids[DFLASH_PRED_SLOTS][SELECTOR_TOPK];      // [6, 16] unary candidate IDs
    float    sel_cand_probs[DFLASH_PRED_SLOTS][SELECTOR_TOPK];    // [6, 16] exact conditional path softmax q_s(b)

    uint64_t rng_seed;
    uint64_t rng_step;
};

} // namespace halo::dmtp
3. Drop-In sm_89 CUDA Kernels (src/kernels/sm89_dmtp_dflash2.cu)These four kernels implement every specialized operator in DMTP(D2):dflash2_dyn_conv2_g16_kernel: Single-launch fused 2-tap grouped dynamic depthwise convolution (kernel_size=2, group_size=16) across all 7 parallel block positions.dflash2_sliding_gqa8_attn_kernel: 16Q / 2KV (head_dim = 128, full Neox RoPE theta = 1e7) GQA-8 sliding-window (W = 2048) + causal within-block attention reading directly from the L2-resident 10.57 MiB ring buffer.dflash2_bilinear_path_selector_kernel: Parallel 16 × 16 low-rank (rank = 256) bilinear pair scorer + exact Viterbi DP (temp == 0) / conditional softmax sampler (temp > 0) pinned at Native MTP’s $y_1$.dmtp_exact_verify_and_commit_kernel: Zero-truncation Leviathan/Chen rejection sampler over all 248,320 exact target logits + device-side pointer advancement + zero-sync mapped SSE token emission.Code snippet#include "halo/dmtp_dflash2.cuh"
#include "halo/sm89_qsa_fp8_hadamard.cuh" // Reuses cvt_e4m3x4_to_f32x4_sm89
#include <cmath>

namespace halo::dmtp {

__device__ __forceinline__ float warp_sum_det(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float philox_uniform01(uint64_t seed, uint64_t step, uint32_t salt) {
    uint64_t z = seed + (step * 0x9E3779B97F4A7C15ULL) + (uint64_t(salt) * 0xBF58476D1CE4E5B9ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    // Strict (0, 1) open interval
    return (float((z >> 40) & 0xFFFFFFULL) + 0.5f) * (1.0f / 16777216.0f);
}

// ============================================================================
// KERNEL 1: Fused 2-Tap Grouped Dynamic Causal Depthwise Convolution
// Equation: y_t[c] = (w_base[c,0] + dk_t[g,0]) * x_t[c] + (w_base[c,1] + dk_t[g,1]) * x_{t-1}[c]
// where g = c / 16 (128 groups), dk_t = W_dyn_proj * x_t ([256, 2048] x [2048]).
// Launch: dim3 grid(128 /*groups*/); dim3 block(32, 2); (2 warps per group = tap 0 & tap 1)
// ============================================================================
__global__ void __launch_bounds__(64, 16)
dflash2_dyn_conv2_g16_kernel(
    const float*         __restrict__ X_in,      // [DFLASH_SLOTS=7, 2048]
    const float*         __restrict__ X_prev,    // [2048] boundary state at cur_pos - 1
    const __nv_bfloat16* __restrict__ W_dyn,     // [256, 2048] (row 2*g = tap0, row 2*g+1 = tap1)
    const float*         __restrict__ W_base,    // [2048, 2]
    float*               __restrict__ Y_out      // [DFLASH_SLOTS=7, 2048]
) {
    const int lane = threadIdx.x; // 0..31
    const int tap  = threadIdx.y; // 0 or 1
    const int grp  = blockIdx.x;  // 0..127 (owns channels grp*16 .. grp*16 + 15)

    __shared__ float s_dk[DFLASH_SLOTS][2];

    const __nv_bfloat162* w_row = reinterpret_cast<const __nv_bfloat162*>(
        W_dyn + (grp * 2 + tap) * DFLASH_HIDDEN
    );

    // 1. Compute dynamic group correction dk[t][tap] across all 7 parallel slots
    #pragma unroll
    for (int t = 0; t < DFLASH_SLOTS; ++t) {
        const float4* x_row = reinterpret_cast<const float4*>(X_in + t * DFLASH_HIDDEN);
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int idx4 = i * 32 + lane;
            float4 xv = x_row[idx4];
            float2 w01 = __bfloat1622float2(w_row[idx4 * 2 + 0]);
            float2 w23 = __bfloat1622float2(w_row[idx4 * 2 + 1]);
            acc = __fmaf_rn(w01.x, xv.x, acc);
            acc = __fmaf_rn(w01.y, xv.y, acc);
            acc = __fmaf_rn(w23.x, xv.z, acc);
            acc = __fmaf_rn(w23.y, xv.w, acc);
        }
        float sum = warp_sum_det(acc);
        if (lane == 0) s_dk[t][tap] = sum;
    }
    __syncthreads();

    // 2. Warp 0 lanes 0..15 apply the 2-tap filter to the 16 channels in group `grp`
    if (tap == 0 && lane < 16) {
        const int c = grp * 16 + lane;
        const float wb0 = W_base[c * 2 + 0];
        const float wb1 = W_base[c * 2 + 1];

        float x_prev_c = X_prev[c];
        #pragma unroll
        for (int t = 0; t < DFLASH_SLOTS; ++t) {
            float x_cur_c = X_in[t * DFLASH_HIDDEN + c];
            float k0 = wb0 + s_dk[t][0];
            float k1 = wb1 + s_dk[t][1];
            Y_out[t * DFLASH_HIDDEN + c] = __fmaf_rn(k0, x_cur_c, __fmul_rn(k1, x_prev_c));
            x_prev_c = x_cur_c;
        }
    }
}

// ============================================================================
// KERNEL 2: DFlash2 Sliding-Window (W=2048) + Intra-Block GQA-8 Attention
// Reads from the fixed 10.57 MiB L2-resident circular ring buffer.
// Full Neox-style RoPE (partial_rotary_factor = 1.0, head_dim = 128, theta = 1e7).
// Launch: dim3 grid(DFLASH_KV_HEADS=2, DFLASH_SLOTS=7); dim3 block(32, 8); (8 Q heads per CTA!)
// ============================================================================
__global__ void __launch_bounds__(256, 4)
dflash2_sliding_gqa8_attn_kernel(
    const float*           __restrict__ Q_blk,     // [7, 16, 128] pre-RoPE
    const float*           __restrict__ K_blk,     // [7,  2, 128] pre-RoPE
    const float*           __restrict__ V_blk,     // [7,  2, 128]
    DMTPDeviceState*       __restrict__ State,
    int                                 layer_id,
    float*                 __restrict__ Attn_out   // [7, 16, 128]
) {
    const int lane    = threadIdx.x; // 0..31 -> 4 floats (float4) per lane = 128 head_dim!
    const int g_q     = threadIdx.y; // 0..7  -> Q head within KV group
    const int kv_head = blockIdx.x;  // 0..1
    const int s       = blockIdx.y;  // 0..6  -> block slot
    const int q_head  = kv_head * 8 + g_q;

    const int abs_pos = State->cur_pos + s;
    const int d0      = lane * 2;          // First half [0..63] (2 elements per lane)
    const int d1      = d0 + 64;           // Neox second half [64..127]

    // 1. Apply Neox RoPE (theta = 1e7) in registers to Q_blk[s, q_head] and write K_blk/V_blk to ring
    const float* q_src = Q_blk + (s * 16 + q_head) * 128;
    float q_lo0 = q_src[d0],     q_lo1 = q_src[d0 + 1];
    float q_hi0 = q_src[d1],     q_hi1 = q_src[d1 + 1];

    float freq0 = powf(10000000.0f, -float(2 * d0)     * (1.0f / 128.0f));
    float freq1 = powf(10000000.0f, -float(2 * (d0+1)) * (1.0f / 128.0f));
    float ang0  = float(abs_pos) * freq0;
    float ang1  = float(abs_pos) * freq1;
    float cs0, sn0, cs1, sn1;
    __sincosf(ang0, &sn0, &cs0);
    __sincosf(ang1, &sn1, &cs1);

    // Fold 1/sqrt(128) = 0.08838834764f directly into rotated Q
    constexpr float INV_SQRT_128 = 0.08838834764831845f;
    float qr_lo0 = (q_lo0 * cs0 - q_hi0 * sn0) * INV_SQRT_128;
    float qr_hi0 = (q_hi0 * cs0 + q_lo0 * sn0) * INV_SQRT_128;
    float qr_lo1 = (q_lo1 * cs1 - q_hi1 * sn1) * INV_SQRT_128;
    float qr_hi1 = (q_hi1 * cs1 + q_lo1 * sn1) * INV_SQRT_128;

    // Warp 0 writes this slot's rotated K_blk and V_blk into the circular ring buffer at (abs_pos % 2064)
    // Wait: to avoid cross-block race between s=0..6, K_blk/V_blk for all 7 slots are pre-written into
    // ring slots [(cur_pos + 0) % 2064 .. (cur_pos + 6) % 2064] right before this kernel launches!
    // Here we read cleanly from [win_start .. abs_pos].
    const int win_start = max(0, abs_pos - DFLASH_WINDOW + 1);

    __shared__ __half s_k[128];
    __shared__ __half s_v[128];
    const int tid = g_q * 32 + lane;

    float m_i = -1e30f, l_i = 0.0f;
    float o_lo0 = 0.0f, o_lo1 = 0.0f, o_hi0 = 0.0f, o_hi1 = 0.0f;

    for (int p = win_start; p <= abs_pos; ++p) {
        const int ring_slot = p % DFLASH_RING_CAP;
        __syncthreads();
        if (tid < 128) {
            s_k[tid] = State->dflash_k_ring[layer_id][ring_slot][kv_head][tid];
        } else {
            s_v[tid - 128] = State->dflash_v_ring[layer_id][ring_slot][kv_head][tid - 128];
        }
        __syncthreads();

        float kl0 = __half2float(s_k[d0]),     kl1 = __half2float(s_k[d0 + 1]);
        float kh0 = __half2float(s_k[d1]),     kh1 = __half2float(s_k[d1 + 1]);

        float dot4 = __fmaf_rn(qr_lo0, kl0, __fmaf_rn(qr_lo1, kl1,
                     __fmaf_rn(qr_hi0, kh0, __fmul_rn(qr_hi1, kh1))));
        float score = warp_sum_det(dot4);
        score = __shfl_sync(0xffffffffu, score, 0);

        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float prob  = expf(score - m_new);
        l_i         = __fmaf_rn(l_i, alpha, prob);
        m_i         = m_new;

        o_lo0 = __fmaf_rn(o_lo0, alpha, prob * __half2float(s_v[d0]));
        o_lo1 = __fmaf_rn(o_lo1, alpha, prob * __half2float(s_v[d0 + 1]));
        o_hi0 = __fmaf_rn(o_hi0, alpha, prob * __half2float(s_v[d1]));
        o_hi1 = __fmaf_rn(o_hi1, alpha, prob * __half2float(s_v[d1 + 1]));
    }

    float inv_l = 1.0f / fmaxf(l_i, 1e-20f);
    float* out_dst = Attn_out + (s * 16 + q_head) * 128;
    out_dst[d0]     = o_lo0 * inv_l;
    out_dst[d0 + 1] = o_lo1 * inv_l;
    out_dst[d1]     = o_hi0 * inv_l;
    out_dst[d1 + 1] = o_hi1 * inv_l;
}

// ============================================================================
// KERNEL 3: Low-Rank Bilinear Path Selector (Rank=256, TopK=16) + Viterbi / Walk
// S_s(a, b) = U_s(b) + <A(a) * H(h_s), B(b)>
// Predecessor at s=0 is pinned to Native MTP's chosen y_1!
// Launch: 1 CTA of 256 threads (8 warps) executes the entire 6-slot lattice in ~6 us!
// ============================================================================
__global__ void __launch_bounds__(256, 1)
dflash2_bilinear_path_selector_kernel(
    const float*         __restrict__ DraftHidden, // [7, 2048] (uses slots 1..6 -> s=0..5)
    const int32_t*       __restrict__ TopK_Ids,    // [6, 16] unary top-16 candidate IDs
    const float*         __restrict__ TopK_Logits, // [6, 16] U_s(b)
    const __nv_bfloat16* __restrict__ W_H,         // [256, 2048]
    const uint8_t*       __restrict__ Codebook_A,  // [248320, 256] FP8_E4M3
    const __half*        __restrict__ Scale_A,     // [248320]
    const uint8_t*       __restrict__ Codebook_B,  // [248320, 256] FP8_E4M3
    const __half*        __restrict__ Scale_B,     // [248320]
    DMTPDeviceState*     __restrict__ State,
    float                             temperature,
    bool                              use_viterbi_greedy
) {
    const int tid     = threadIdx.x;      // 0..255 (1 thread per selector_rank=256 dimension!)
    const int lane    = tid & 31;
    const int warp_id = tid >> 5;         // 0..7

    __shared__ float s_H[DFLASH_PRED_SLOTS][SELECTOR_RANK];          // [6, 256] = 6 KiB
    __shared__ float s_scores[DFLASH_PRED_SLOTS][SELECTOR_TOPK][SELECTOR_TOPK]; // [6, 16, 16] = 6 KiB

    // 1. Compute H(h_s) = W_H * h_{s+1} for s = 0..5 (each thread tid owns output row `tid` of W_H!)
    const __nv_bfloat162* wh_row = reinterpret_cast<const __nv_bfloat162*>(W_H + tid * DFLASH_HIDDEN);
    for (int s = 0; s < DFLASH_PRED_SLOTS; ++s) {
        const float4* h_vec = reinterpret_cast<const float4*>(DraftHidden + (s + 1) * DFLASH_HIDDEN);
        float acc = 0.0f;
        for (int k4 = 0; k4 < 512; ++k4) {
            float4 hv = h_vec[k4];
            float2 w01 = __bfloat1622float2(wh_row[k4 * 2 + 0]);
            float2 w23 = __bfloat1622float2(wh_row[k4 * 2 + 1]);
            acc = __fmaf_rn(w01.x, hv.x, __fmaf_rn(w01.y, hv.y,
                  __fmaf_rn(w23.x, hv.z, __fmaf_rn(w23.y, hv.w, acc))));
        }
        s_H[s][tid] = acc;
    }
    __syncthreads();

    // 2. Score all adjacent pairs (i, j) across s = 0..5 using 8 warps in parallel
    // Each warp evaluates one (s, i, j) inner product of length 256 (8 FP8 bytes = 2x uint32_t per lane)
    const int32_t y1_tok = State->next_verify_tokens[1]; // Pinned Native MTP token y_1!
    for (int s = 0; s < DFLASH_PRED_SLOTS; ++s) {
        // Store unary top-16 IDs into State for exact rejection sampling
        if (tid < SELECTOR_TOPK) {
            State->sel_cand_ids[s][tid] = TopK_Ids[s * SELECTOR_TOPK + tid];
        }
        const int n_pred = (s == 0) ? 1 : SELECTOR_TOPK;
        const int total_pairs = n_pred * SELECTOR_TOPK;

        for (int pair_idx = warp_id; pair_idx < total_pairs; pair_idx += 8) {
            const int i = pair_idx >> 4;
            const int j = pair_idx & 15;

            const int32_t tok_a = (s == 0) ? y1_tok : TopK_Ids[(s - 1) * SELECTOR_TOPK + i];
            const int32_t tok_b = TopK_Ids[s * SELECTOR_TOPK + j];

            const float sc_a = __half2float(Scale_A[tok_a]);
            const float sc_b = __half2float(Scale_B[tok_b]);

            uint32_t pa0 = reinterpret_cast<const uint32_t*>(Codebook_A + size_t(tok_a) * 256)[lane * 2 + 0];
            uint32_t pa1 = reinterpret_cast<const uint32_t*>(Codebook_A + size_t(tok_a) * 256)[lane * 2 + 1];
            uint32_t pb0 = reinterpret_cast<const uint32_t*>(Codebook_B + size_t(tok_b) * 256)[lane * 2 + 0];
            uint32_t pb1 = reinterpret_cast<const uint32_t*>(Codebook_B + size_t(tok_b) * 256)[lane * 2 + 1];

            float a0, a1, a2, a3, a4, a5, a6, a7;
            float b0, b1, b2, b3, b4, b5, b6, b7;
            halo::qsa::cvt_e4m3x4_to_f32x4_sm89(pa0, a0, a1, a2, a3);
            halo::qsa::cvt_e4m3x4_to_f32x4_sm89(pa1, a4, a5, a6, a7);
            halo::qsa::cvt_e4m3x4_to_f32x4_sm89(pb0, b0, b1, b2, b3);
            halo::qsa::cvt_e4m3x4_to_f32x4_sm89(pb1, b4, b5, b6, b7);

            const float* hs = &s_H[s][lane * 8];
            float prod = a0 * hs[0] * b0 + a1 * hs[1] * b1 + a2 * hs[2] * b2 + a3 * hs[3] * b3
                       + a4 * hs[4] * b4 + a5 * hs[5] * b5 + a6 * hs[6] * b6 + a7 * hs[7] * b7;
            float bilinear = warp_sum_det(prod) * (sc_a * sc_b);
            if (lane == 0) {
                s_scores[s][i][j] = TopK_Logits[s * SELECTOR_TOPK + j] + bilinear;
            }
        }
    }
    __syncthreads();

    // 3. Path Selection (Warp 0, lanes 0..15): Viterbi DP (temp == 0) or Exact Conditional Softmax (temp > 0)
    if (warp_id == 0 && lane < SELECTOR_TOPK) {
        if (temperature <= 0.0f && use_viterbi_greedy) {
            __shared__ float   dp[DFLASH_PRED_SLOTS][SELECTOR_TOPK];
            __shared__ uint8_t parent[DFLASH_PRED_SLOTS][SELECTOR_TOPK];

            dp[0][lane] = s_scores[0][0][lane];
            parent[0][lane] = 0;
            __syncwarp(0xffffu);

            for (int s = 1; s < DFLASH_PRED_SLOTS; ++s) {
                float best_v = -1e30f;
                int   best_i = 0;
                #pragma unroll
                for (int i = 0; i < SELECTOR_TOPK; ++i) {
                    float cand = dp[s - 1][i] + s_scores[s][i][lane];
                    if (cand > best_v) { best_v = cand; best_i = i; }
                }
                dp[s][lane] = best_v;
                parent[s][lane] = static_cast<uint8_t>(best_i);
                __syncwarp(0xffffu);
            }

            if (lane == 0) {
                int cur_j = 0;
                float best_final = dp[DFLASH_PRED_SLOTS - 1][0];
                for (int j = 1; j < SELECTOR_TOPK; ++j) {
                    if (dp[DFLASH_PRED_SLOTS - 1][j] > best_final) {
                        best_final = dp[DFLASH_PRED_SLOTS - 1][j];
                        cur_j = j;
                    }
                }
                for (int s = DFLASH_PRED_SLOTS - 1; s >= 0; --s) {
                    State->next_verify_tokens[s + 2] = TopK_Ids[s * SELECTOR_TOPK + cur_j];
                    cur_j = parent[s][cur_j];
                }
            }
        } else {
            // Sequential conditional walk over the 6 precomputed 16-wide rows
            int prev_i = 0;
            const float inv_temp = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;
            for (int s = 0; s < DFLASH_PRED_SLOTS; ++s) {
                float sc = s_scores[s][prev_i][lane];
                if (temperature <= 0.0f) {
                    // Local greedy walk
                    float best_sc = sc;
                    int   best_j  = lane;
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        float osc = __shfl_down_sync(0xffffu, best_sc, off);
                        int   oj  = __shfl_down_sync(0xffffu, best_j,  off);
                        if (osc > best_sc || (osc == best_sc && oj < best_j)) {
                            best_sc = osc; best_j = oj;
                        }
                    }
                    prev_i = __shfl_sync(0xffffu, best_j, 0);
                } else {
                    // Exact conditional softmax over top-16 support + CDF inverse sample
                    float m = sc;
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1)
                        m = fmaxf(m, __shfl_xor_sync(0xffffu, m, off));
                    float e = expf((sc - m) * inv_temp);
                    float z = e;
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1)
                        z += __shfl_xor_sync(0xffffu, z, off);
                    float prob = e / fmaxf(z, 1e-20f);
                    State->sel_cand_probs[s][lane] = prob;
                    __syncwarp(0xffffu);

                    if (lane == 0) {
                        float u = philox_uniform01(State->rng_seed, State->rng_step, uint32_t(100 + s));
                        float cdf = 0.0f;
                        int picked = SELECTOR_TOPK - 1;
                        for (int j = 0; j < SELECTOR_TOPK; ++j) {
                            cdf += State->sel_cand_probs[s][j];
                            if (u <= cdf) { picked = j; break; }
                        }
                        prev_i = picked;
                    }
                    prev_i = __shfl_sync(0xffffu, prev_i, 0);
                }
                if (lane == 0) {
                    State->next_verify_tokens[s + 2] = TopK_Ids[s * SELECTOR_TOPK + prev_i];
                }
            }
        }
    }
}

// ============================================================================
// KERNEL 4: Zero-Truncation Target Verification + Residual Resampler + State Commit
// Evaluates exact acceptance across all 248,320 target logits (0.000000 KLD!),
// advances cur_pos by (acc_k + 1), streams accepted + bonus tokens to host-mapped SSE,
// and prepares anchor y'_0 for Native MTP inside the exact same CUDA Graph!
// Launch: 1 CTA of 1024 threads (covers all 248,320 vocab items in 243 iterations/thread)
// ============================================================================
__global__ void __launch_bounds__(1024, 1)
dmtp_exact_verify_and_commit_kernel(
    const float*     __restrict__ TargetLogits, // [VERIFY_W=8, 248320] exact FP32 TC output
    DMTPDeviceState* __restrict__ State,
    float                         temperature
) {
    const int tid = threadIdx.x;
    __shared__ float   s_warp_max[32];
    __shared__ int32_t s_warp_idx[32];
    __shared__ float   s_warp_sum[32];
    __shared__ int32_t s_acc_k;
    __shared__ int32_t s_bonus_tok;
    __shared__ int32_t s_decision; // 1 = accepted, 0 = rejected

    const int lane    = tid & 31;
    const int warp_id = tid >> 5;

    if (tid == 0) s_acc_k = 0;
    __syncthreads();

    const float inv_temp = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;

    for (int t = 0; t < VERIFY_W; ++t) {
        const float* row = TargetLogits + size_t(t) * VOCAB_SIZE;

        // 1. Parallel Max & Argmax over 248,320 logits
        float local_max = -1e30f;
        int   local_arg = 0;
        for (int v = tid; v < VOCAB_SIZE; v += 1024) {
            float val = row[v];
            if (val > local_max || (val == local_max && v < local_arg)) {
                local_max = val;
                local_arg = v;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float om = __shfl_down_sync(0xffffffffu, local_max, off);
            int   oa = __shfl_down_sync(0xffffffffu, local_arg, off);
            if (om > local_max || (om == local_max && oa < local_arg)) {
                local_max = om; local_arg = oa;
            }
        }
        if (lane == 0) { s_warp_max[warp_id] = local_max; s_warp_idx[warp_id] = local_arg; }
        __syncthreads();

        if (warp_id == 0) {
            float gm = s_warp_max[lane];
            int   ga = s_warp_idx[lane];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float om = __shfl_down_sync(0xffffffffu, gm, off);
                int   oa = __shfl_down_sync(0xffffffffu, ga, off);
                if (om > gm || (om == gm && oa < ga)) { gm = om; ga = oa; }
            }
            if (lane == 0) { s_warp_max[0] = gm; s_warp_idx[0] = ga; }
        }
        __syncthreads();
        const float row_max    = s_warp_max[0];
        const int   row_argmax = s_warp_idx[0];

        // 2A. Greedy Exact Verification (temp == 0)
        if (temperature <= 0.0f) {
            if (tid == 0) {
                if (t < VERIFY_W - 1) {
                    int32_t draft_tok = State->next_verify_tokens[t + 1];
                    if (draft_tok == row_argmax) {
                        s_acc_k    = t + 1;
                        s_decision = 1;
                    } else {
                        s_bonus_tok = row_argmax;
                        s_decision  = 0;
                    }
                } else {
                    // All 7 draft tokens accepted -> bonus token from slot 7!
                    s_bonus_tok = row_argmax;
                    s_decision  = 0;
                }
            }
            __syncthreads();
            if (s_decision == 0) break;
        }
        // 2B. Stochastic Exact Rejection Sampling (temp > 0, zero vocab truncation!)
        else {
            float local_z = 0.0f;
            for (int v = tid; v < VOCAB_SIZE; v += 1024) {
                local_z += expf((row[v] - row_max) * inv_temp);
            }
            local_z = warp_sum_det(local_z);
            if (lane == 0) s_warp_sum[warp_id] = local_z;
            __syncthreads();
            if (warp_id == 0) {
                float gz = warp_sum_det(s_warp_sum[lane]);
                if (lane == 0) s_warp_sum[0] = gz;
            }
            __syncthreads();
            const float inv_z = 1.0f / fmaxf(s_warp_sum[0], 1e-20f);

            // Helper lambda: exact sparse/dense proposal probability q_t(v)
            auto get_q_prob = [&](int v) -> float {
                if (t == 0) return State->mtp_full_probs[v];
                const int s = t - 1;
                #pragma unroll
                for (int j = 0; j < SELECTOR_TOPK; ++j) {
                    if (State->sel_cand_ids[s][j] == v) return State->sel_cand_probs[s][j];
                }
                return 0.0f;
            };

            if (t < VERIFY_W - 1) {
                if (tid == 0) {
                    int32_t draft_tok = State->next_verify_tokens[t + 1];
                    float p_cand = expf((row[draft_tok] - row_max) * inv_temp) * inv_z;
                    float q_cand = fmaxf(get_q_prob(draft_tok), 1e-20f);
                    float u = philox_uniform01(State->rng_seed, State->rng_step, uint32_t(t));
                    if (u <= fminf(1.0f, p_cand / q_cand)) {
                        s_acc_k    = t + 1;
                        s_decision = 1;
                    } else {
                        s_decision = 0;
                    }
                }
                __syncthreads();
                if (s_decision == 1) continue;
            }

            // Rejected at t (or bonus sample at t == 7): sample from exact residual max(0, p(v) - q(v))
            // via Gumbel-Max trick: argmax_v [ log(max(0, p(v) - q(v))) - log(-log(U_v)) ] (1 pass, 0 race!)
            float best_gumbel = -1e30f;
            int   best_tok    = row_argmax;
            for (int v = tid; v < VOCAB_SIZE; v += 1024) {
                float pv   = expf((row[v] - row_max) * inv_temp) * inv_z;
                float mass = (t == VERIFY_W - 1) ? pv : fmaxf(0.0f, pv - get_q_prob(v));
                if (mass > 0.0f) {
                    float uv = philox_uniform01(State->rng_seed, State->rng_step, uint32_t((t + 1) * VOCAB_SIZE + v));
                    float g  = logf(mass) - logf(-logf(uv));
                    if (g > best_gumbel) { best_gumbel = g; best_tok = v; }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float og = __shfl_down_sync(0xffffffffu, best_gumbel, off);
                int   ot = __shfl_down_sync(0xffffffffu, best_tok,    off);
                if (og > best_gumbel) { best_gumbel = og; best_tok = ot; }
            }
            if (lane == 0) { s_warp_max[warp_id] = best_gumbel; s_warp_idx[warp_id] = best_tok; }
            __syncthreads();
            if (warp_id == 0) {
                float gg = s_warp_max[lane];
                int   gt = s_warp_idx[lane];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float og = __shfl_down_sync(0xffffffffu, gg, off);
                    int   ot = __shfl_down_sync(0xffffffffu, gt, off);
                    if (og > gg) { gg = og; gt = ot; }
                }
                if (lane == 0) s_bonus_tok = gt;
            }
            __syncthreads();
            break;
        }
    }

    // 3. Commit Accepted Prefix + Bonus Token y'_0 & Stream Directly to Host-Mapped Buffer!
    if (tid == 0) {
        const int acc_k   = s_acc_k;             // 0..7 accepted draft tokens
        const int emitted = acc_k + 1;           // 1..8 new verified tokens generated this cycle!
        const int out_idx = *State->host_mapped_out_count;

        // Emit accepted draft tokens y_1..y_{acc_k} + newly sampled target bonus token y'_0
        for (int i = 0; i < acc_k; ++i) {
            State->host_mapped_out_tokens[out_idx + i] = State->next_verify_tokens[i + 1];
        }
        State->host_mapped_out_tokens[out_idx + acc_k] = s_bonus_tok;
        __threadfence_system(); // Ensures PCIe visibility to host SSE polling thread before count updates!
        *State->host_mapped_out_count = out_idx + emitted;

        // Advance persistent sequence cursor & seed next verify/draft anchor y'_0
        State->last_acc_k            = acc_k;
        State->cur_pos              += emitted;
        State->next_verify_tokens[0] = s_bonus_tok;
        State->dflash_input_tokens[0]= s_bonus_tok;
        for (int s = 2; s < DFLASH_SLOTS; ++s) {
            State->dflash_input_tokens[s] = MASK_TOKEN_ID;
        }
        State->rng_step += 1;
    }
}

} // namespace halo::dmtp
4. Persistent CUDA-Graph Orchestrator & QSA ShadowKV Seam (src/models/qwen4exp/decode/dmtp_graph_runner.cpp)This orchestrator wires the entire DMTP(D2) iteration into a single cudaGraphExec_t and exposes the exact async stream/event seam (shadowkv_prefetch_hook) where our next module (QSA ShadowKV 500K–1M VRAM/DDR5 block tiering) will slot in without breaking graph capture:C++#include "halo/dmtp_dflash2.cuh"

namespace halo::dmtp {

// Seam reserved for Days 7-8: QSA ShadowKV 500K-1M 4-token block tiering (zero K8V4 fallback)
struct QSAShadowKVGraphSeam {
    bool enabled = false;
    // Device-driven async gather of missed top-512 4-token blocks (4.25 KiB each) from pinned DDR5
    // into the 160K-token VRAM QSACellFP8H LRU pool, overlapped behind the 3 preceding GDN layers!
    void enqueue_layer_prefetch_nodes(cudaStream_t shadow_stream, int qsa_idx, DMTPDeviceState* d_state);
};

class DMTPGraphRunner {
public:
    cudaGraph_t     graph_      = nullptr;
    cudaGraphExec_t graph_exec_ = nullptr;
    cudaStream_t    main_stream_ = nullptr;
    cudaStream_t    ple_stream_  = nullptr;
    cudaStream_t    kv_stream_   = nullptr;
    cudaEvent_t     ev_tokens_ready_, ev_ple_done_;

    void capture_persistent_cycle(
        DMTPDeviceState* d_state,
        const DFlash2ModelWeights& df_weights,
        QSAShadowKVGraphSeam& shadow_kv,
        float temperature,
        bool use_viterbi
    ) {
        cudaStreamBeginCapture(main_stream_, cudaStreamCaptureModeGlobal);

        // 1. Fork async zero-VRAM Layer-2 FP8 PLE gather on ple_stream_ (hidden behind L0 & L1)
        cudaEventRecord(ev_tokens_ready_, main_stream_);
        cudaStreamWaitEvent(ple_stream_, ev_tokens_ready_, 0);
        launch_ple_hash_and_pinned_gather(ple_stream_, d_state->next_verify_tokens, VERIFY_W);
        cudaEventRecord(ev_ple_done_, ple_stream_);

        // 2. Target 40-Layer Batch-Invariant Forward (T = 8)
        //    - GDN layers do NOT mutate S_committed in-place yet; they step scratch S_verify
        //      and cache L2 delta tuples (k_t, v_t, alpha_t, beta_t) for t=0..7.
        //    - Layers 19, 23, 27, 31, 35 copy hidden activations into d_state->target_taps[0..4].
        for (int l = 0; l < 40; ++l) {
            if (l == 2) cudaStreamWaitEvent(main_stream_, ev_ple_done_, 0);

            // QSA layers sit at l = 3, 7, 11, ..., 39 (every 4th layer).
            // ShadowKV hook triggers 3 GDN layers earlier (at l = 0, 4, 8, ..., 36) once idx_pooled selects top-512!
            if ((l & 3) == 0 && shadow_kv.enabled) {
                shadow_kv.enqueue_layer_prefetch_nodes(kv_stream_, l >> 2, d_state);
            }
            launch_target_qwen4_layer_bi(main_stream_, l, d_state, VERIFY_W);
        }

        // 3. Exact sm_89 INT8/FP8 Tensor-Core Target LM Head (T = 8 x 248,320 -> exact FP32 TargetLogits)
        launch_target_exact_tc_lm_head(main_stream_, d_state, VERIFY_W, d_TargetLogits_);

        // 4. Zero-Truncation Rejection Sample + Emit SSE Tokens + Advance cur_pos
        dmtp_exact_verify_and_commit_kernel<<<1, 1024, 0, main_stream_>>>(
            d_TargetLogits_, d_state, temperature
        );

        // 5. Commit ONLY the accepted (last_acc_k + 1) steps into:
        //    (a) Target GDN S_committed (sequential per-token FP32 step -> bit-exact with T=1!)
        //    (b) DFlash2 10.57 MiB sliding-window KV ring via fc(target_taps[0..4])
        launch_gdn_commit_accepted_prefix(main_stream_, d_state);
        launch_dflash2_commit_target_context_kv(main_stream_, d_state, df_weights);

        // 6. Native MTP Step (T = 1): consumes target_final_h[last_acc_k] + Embed(y'_0)
        //    Writes chosen y_1 into d_state->next_verify_tokens[1] AND d_state->dflash_input_tokens[1]!
        launch_native_mtp_step(main_stream_, d_state, temperature);

        // 7. Parallel DFlash2 5-Layer Block Forward (7 slots: [y'_0, y_1, MASK, MASK, MASK, MASK, MASK])
        //    Includes pre/post-attn & pre/post-mlp 2-tap grouped dynamic convolutions + W=2048 GQA-8!
        launch_dflash2_backbone_parallel7(main_stream_, d_state, df_weights);

        // 8. Unary Top-16 Extraction (slots 1..6) + Bilinear Path Selector -> fills next_verify_tokens[2..7]
        launch_dflash2_unary_top16_head(main_stream_, d_state, df_weights, d_TopKIds_, d_TopKLogits_);
        dflash2_bilinear_path_selector_kernel<<<1, 256, 0, main_stream_>>>(
            d_DFlashFinalHidden_, d_TopKIds_, d_TopKLogits_,
            df_weights.selector_W_H,
            df_weights.selector_A_fp8, df_weights.selector_A_scale,
            df_weights.selector_B_fp8, df_weights.selector_B_scale,
            d_state, temperature, use_viterbi
        );

        cudaStreamEndCapture(main_stream_, &graph_);
        cudaGraphInstantiate(&graph_exec_, graph_, nullptr, nullptr, 0);
    }

    // Host generation loop launches 4-8 graphed cycles back-to-back while SSE thread polls host_mapped_out_count!
    void step_burst(int n_cycles = 4) {
        for (int i = 0; i < n_cycles; ++i) {
            cudaGraphLaunch(graph_exec_, main_stream_);
        }
    }

private:
    float*   d_TargetLogits_      = nullptr; // [8, 248320] FP32 (7.94 MiB)
    float*   d_DFlashFinalHidden_ = nullptr; // [7, 2048]   FP32 (56 KiB)
    int32_t* d_TopKIds_           = nullptr; // [6, 16]     int32
    float*   d_TopKLogits_        = nullptr; // [6, 16]     FP32
};

} // namespace halo::dmtp
Notice step_burst(4): because *host_mapped_out_count updates asynchronously over PCIe via __threadfence_system(), the host CPU can enqueue bursts of 4–8 cudaGraphLaunch calls ahead of the GPU, eliminating inter-round launch bubbles completely while the HTTP server streams verified tokens the microsecond dmtp_exact_verify_and_commit_kernel commits them.Queued Next — QSA ShadowKV (500K–1M Context Without K8V4): Notice QSAShadowKVGraphSeam in capture_persistent_cycle above. When you are ready in the next turn, we will flesh out that exact seam—keeping 100% of UD-Q8_K_XL experts + idx_pooled pinned in VRAM alongside a 160K-token (40,000-block) GPU LRU pool of QSACellFP8H (K8V8) blocks and an async 3-GDN-layer-lookahead DMA prefetcher from pinned DDR5 so Halocline scales cleanly to 500,000 and 1,048,576 tokens without ever dropping to K8V4. (If you still want an answer cross-checked directly against the arXiv:2611.37561 DMTP page that failed to fetch, you can paste its content here and I’ll incorporate any specific bridge-layer details from it as well.)
