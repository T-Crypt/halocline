# Appendix A: Split-Hadamard FP8 E4M3 K8V8 QSA cache and the route record/replay harness (Days 1-4)

> **Unverified external draft. Not a plan.** The maintainer brought this text to a research session on
> 2026-12-08 and 09, and this page keeps it word for word below the rule. It has known defects: wrong hardware numbers, misattributed
> citations, kernels that have never compiled, and performance figures with no run behind them. Do not build from it
> and do not quote its numbers. The review is in [`../kv-format.md`](../kv-format.md); the ranked plan is in
> [`../README.md`](../README.md).

---

This complete implementation blueprint and drop-in `sm_89` CUDA/C++ and Python scaffolding covers both core subsystems required to beat Basalt (`sm_120`) on KLD fidelity while pushing the RTX 4090 toward its 1,008 GB/s memory bandwidth and 660 TFLOPS FP8 roofline—without ever falling back to `K8V4` or 4-bit KV formats.
Everything below is matched directly to `Qwen4-35B-A3B`’s exact tensor topology:

* 40 Layers: 10 repeating blocks of `[3 × Gated DeltaNet + MoE] → [1 × QSA + MoE]`.
* Hidden & Residual Spine: `n_embd = 2048`, 4-stream HyperConnections (`hc`, rank-256 gated read/write with per-stream RMSNorm), 256 routed experts (`top-8` + `1` shared, `n_ff = 512`), Layer-2 Engram (`PLE`, 160M rows × 128 width, 8 bigram + 8 trigram hashes).
* QSA Geometry: `16` Query heads, `2` KV heads (8:1 GQA), `head_dim = 256` with `partial_rotary_factor = 0.25` (`rotary_dim = 64` RoPE, `192` unrotated); Indexer MQA (`4Q + 1K`), 4-token blocks (`compress_ratio = 4`), `top-512` causal blocks + incomplete tail (`max ~2,051` attended keys), `idx_pooled` held in `FP32`.

Part 1: Locking Down the Gate — `A3` Route-Replay Harness & Batch-Invariant Router Spine
1.1 Why `T=1, 3, 8` Diverge (`H7`) and How We Eliminate It
In standard CUDA GEMV/GEMM and RMSNorm implementations (and stock vLLM/SGLang, as formalized in Detent, arXiv:2611.10611), changing the verify window width $T \in \{1, 3, 8\}$ alters kernel selection or tile splitting across the reduction axis $K = 2048$. Floating-point addition is non-associative: $(a + b) + c \neq a + (b + c)$. When the 8th-to-9th expert logit margin $g = z_{(8)} - z_{(9)}$ sits at $1.3 \times 10^{-4}$, a 1-ULP shift in any upstream `RMSNorm`, HyperConnection `hc` mix, GDN output projection, or router `project_bf16` flips an expert ($\Delta y = \mathcal{O}(1)$) and triggers the `~0.0175` KLD floor.
The Batch-Invariant Invariant: Every operator upstream of the router must partition parallel work strictly across `(token_idx t, out_row n)` and reduce along `k = 0..2047` with a fixed per-lane strided accumulator + fixed 5-step warp butterfly tree, completely independent of $T$.
File: `include/halo/route_trace.hpp`
Defines a compact, mmap-friendly binary format (`.hroute`) to record or replay both MoE top-8 expert IDs (40 layers) and QSA top-512 block IDs (10 QSA layers) per sequence position (`Arm A3`).
C++

```
#pragma once
#include <cstdint>
#include <cstdio>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdexcept>

namespace halo {

enum class RouteMode : uint8_t {
    LIVE   = 0, // Normal execution
    RECORD = 1, // Dump Halocline's chosen top-8 experts & top-512 QSA blocks
    REPLAY = 2  // Force reference top-8 experts (renormalizing live weights) & QSA blocks
};

// Header: 64 bytes aligned
struct alignas(64) RouteTraceHeader {
    uint32_t magic;          // 0x48525431 ("HRT1")
    uint32_t version;        // 1
    uint32_t n_positions;    // e.g., 25,500 for wikitext-2 100x512 gate, or depth probes
    uint32_t n_layers;       // 40 for Qwen4-35B-A3B
    uint32_t n_qsa_layers;   // 10 for Qwen4-35B-A3B
    uint32_t top_k_experts;  // 8
    uint32_t top_k_qsa;      // 512
    uint32_t flags;          // bit 0: has_router_margins, bit 1: has_qsa_blocks
    uint8_t  reserved[32];
};

// Per-position record for MoE routing across all 40 layers:
// 40 * 8 * uint16_t = 640 bytes + optional 40 * float (z_8 - z_9 margin) = 800 bytes
struct PosMoERecord {
    uint16_t expert_ids[40][8];
    float    margin_8_9[40]; // Diagnostic: g = z_(8) - z_(9) at each layer
};

// Per-position record for QSA block selection across the 10 QSA layers:
// 10 * 512 * int32_t = 20,480 bytes (only populated/read when pos >= 2051 or flags & 2)
struct PosQSARecord {
    int32_t block_ids[10][512];
};

class RouteTraceSession {
public:
    RouteMode mode = RouteMode::LIVE;
    RouteTraceHeader* hdr = nullptr;
    PosMoERecord* d_moe_records = nullptr; // Device mirror or host-pinned zero-copy pointer
    PosQSARecord* d_qsa_records = nullptr;

    void open_mmap(const char* path, RouteMode m, uint32_t n_pos = 0, bool with_qsa = false);
    void close_mmap();
private:
    int fd_ = -1;
    size_t mapped_bytes_ = 0;
    void* host_ptr_ = nullptr;
};

} // namespace halo
```

File: `src/kernels/sm89_router_bi.cu`
Replaces `project_bf16` + top-8 selection (`src/models/qwen4exp/decode/layer.cpp:292`) with a strictly batch-invariant (`T=1..8` bit-exact) BF16×FP32 router GEMV + deterministic Top-8 selector + `A3` Replay hook.

* Zero `T`-dependence: Grid is `(N_EXPERTS / 4, T, 1)` = `(64, T, 1)`. Each warp (`32` threads) owns one expert row for one token $t \in [0, T)$. Whether $T=1$, $T=3$, or $T=8$, thread `lane` accumulates the exact same strided `k` elements in the exact same order and reduces via the exact same 5-step `__shfl_down_sync` tree.
* Tie-break determinism: Sorts pairs `(logit, expert_id)` requiring strict `>` on value and `<` on `expert_id` if bit-equal.
* Causal `A3` Replay: When `mode == RouteMode::REPLAY`, it loads the reference `uint16_t[8]` expert IDs for position `pos_offset + t`, gathers Halocline’s live softmax probabilities for those 8 experts, and renormalizes them (`sum_w`). That isolates pure smooth arithmetic error while holding the discrete routing path frozen!

Code snippet

```
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include "halo/route_trace.hpp"

namespace halo::kernels {

// Strict IEEE-754 order-preserving warp sum (never reordered by compiler)
__device__ __forceinline__ float warp_reduce_sum_bi(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xffffffffu, val, offset);
        val = __fadd_rn(val, other); // Explicit round-to-nearest-even FADD (no FMA contraction across lanes)
    }
    return val;
}

// Stage 1: Batch-Invariant BF16 Weight x FP32 Activation Router Projection
// W_router: [256, 2048] in __nv_bfloat16
// X_act:    [T, 2048] in float (post-HC pre-router RMSNorm, also computed with warp_reduce_sum_bi)
// Logits:   [T, 256] in float
// Launch: dim3 grid(256 / 4, T); dim3 block(32, 4); -> 4 warps per CTA, 1 expert per warp
__global__ void __launch_bounds__(128, 8)
router_project_bf16_bi_kernel(
    const __nv_bfloat16* __restrict__ W_router, // [256, 2048]
    const float*         __restrict__ X_act,    // [T, 2048]
    float*               __restrict__ Logits,   // [T, 256]
    int T
) {
    const int lane      = threadIdx.x;                  // 0..31
    const int warp_id   = threadIdx.y;                  // 0..3
    const int expert_id = blockIdx.x * 4 + warp_id;     // 0..255
    const int t         = blockIdx.y;                   // 0..T-1
    if (t >= T) return;

    const __nv_bfloat162* w_row = reinterpret_cast<const __nv_bfloat162*>(W_router + expert_id * 2048);
    const float4*         x_row = reinterpret_cast<const float4*>(X_act + t * 2048);

    // 2048 floats = 512 float4s. 32 lanes -> exactly 16 iterations per lane.
    // Fixed sequential accumulation order per lane independent of T or grid load.
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int idx4 = i * 32 + lane; // Coalesced 128-byte warp read on X, 64-byte read on W
        float4 xv = x_row[idx4];
        __nv_bfloat162 w01 = w_row[idx4 * 2 + 0];
        __nv_bfloat162 w23 = w_row[idx4 * 2 + 1];

        float2 wf01 = __bfloat1622float2(w01);
        float2 wf23 = __bfloat1622float2(w23);

        // Explicit __fmaf_rn chain locks instruction selection against -ffast-math / nvcc contractions
        acc = __fmaf_rn(wf01.x, xv.x, acc);
        acc = __fmaf_rn(wf01.y, xv.y, acc);
        acc = __fmaf_rn(wf23.x, xv.z, acc);
        acc = __fmaf_rn(wf23.y, xv.w, acc);
    }

    float logit = warp_reduce_sum_bi(acc);
    if (lane == 0) {
        Logits[t * 256 + expert_id] = logit;
    }
}

// Stage 2: Softmax -> Top-8 Selection (with z_8 - z_9 margin logging & A3 Record/Replay)
// Qwen4-35B-A3B specification: softmax over 256 experts -> top-8 -> renormalize top-8 weights.
// Launch: dim3 grid(T); dim3 block(256); (1 thread per expert per token)
__global__ void __launch_bounds__(256, 4)
router_top8_select_or_replay_kernel(
    const float*    __restrict__ Logits,        // [T, 256]
    uint16_t*       __restrict__ OutExpertIds,  // [T, 8]
    float*          __restrict__ OutWeights,    // [T, 8]
    PosMoERecord*   __restrict__ TraceBuf,      // host-pinned or device [n_positions]
    int layer_idx,
    int pos_offset,
    RouteMode mode,
    float noise_sigma,                          // Arm A2: experiment-only pre-router Gaussian perturbation
    uint64_t rng_seed
) {
    const int t   = blockIdx.x;
    const int eid = threadIdx.x; // 0..255

    __shared__ float s_logits[256];
    __shared__ float s_probs[256];
    __shared__ float s_warp_val[8];

    float z = Logits[t * 256 + eid];

    // Optional Arm A2 perturbation: Box-Muller deterministic hash noise
    if (noise_sigma > 0.0f) {
        uint64_t h = rng_seed ^ (uint64_t(pos_offset + t) * 0x9E3779B97F4A7C15ULL)
                              ^ (uint64_t(layer_idx * 256 + eid) * 0xBF58476D1CE4E5B9ULL);
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
        h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
        float u1 = fmaxf(1e-7f, float((h >> 11) & 0x1FFFFFULL) / float(0x200000ULL));
        float u2 = float((h >> 32) & 0x1FFFFFULL) / float(0x200000ULL);
        float g_noise = sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
        z = __fmaf_rn(noise_sigma, g_noise, z);
    }
    s_logits[eid] = z;

    // 1. Deterministic Max over 256 for Softmax stability
    float vmax = z;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, off));
    if ((eid & 31) == 0) s_warp_val[eid >> 5] = vmax;
    __syncthreads();

    if (eid < 8) {
        float m = s_warp_val[eid];
        // Active sub-mask reduction across 8 warps
        for (int off = 4; off > 0; off >>= 1)
            m = fmaxf(m, __shfl_xor_sync(0xffu, m, off));
        s_warp_val[0] = m;
    }
    __syncthreads();
    const float global_max = s_warp_val[0];

    // 2. Deterministic Softmax Sum over 256
    float exp_z = expf(z - global_max);
    float wsum  = warp_reduce_sum_bi(exp_z);
    if ((eid & 31) == 0) s_warp_val[eid >> 5] = wsum;
    __syncthreads();

    if (eid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total = __fadd_rn(total, s_warp_val[w]);
        s_warp_val[0] = total;
    }
    __syncthreads();
    s_probs[eid] = exp_z / s_warp_val[0];
    __syncthreads();

    // 3. Single-warp (warp 0) deterministic Top-9 peel (gives Top-8 + z_(8)-z_(9) margin)
    if (eid < 32) {
        uint16_t chosen_id[9];
        float    chosen_z[9];
        uint32_t used_mask[8] = {0,0,0,0,0,0,0,0}; // 256-bit mask across 8x32-bit words

        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            float best_z = -1e30f;
            int   best_i = 0x7fff;
            // Each lane scans 8 experts: eid, eid+32, ..., eid+224
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                int idx = blk * 32 + eid;
                bool taken = (used_mask[blk] >> eid) & 1u;
                if (!taken) {
                    float val = s_logits[idx];
                    if (val > best_z || (val == best_z && idx < best_i)) {
                        best_z = val;
                        best_i = idx;
                    }
                }
            }
            // Deterministic tournament across 32 lanes
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float oz = __shfl_down_sync(0xffffffffu, best_z, off);
                int   oi = __shfl_down_sync(0xffffffffu, best_i, off);
                if (oz > best_z || (oz == best_z && oi < best_i)) {
                    best_z = oz;
                    best_i = oi;
                }
            }
            best_z = __shfl_sync(0xffffffffu, best_z, 0);
            best_i = __shfl_sync(0xffffffffu, best_i, 0);

            chosen_id[k] = static_cast<uint16_t>(best_i);
            chosen_z[k]  = best_z;
            used_mask[best_i >> 5] |= (1u << (best_i & 31));
        }

        if (eid == 0) {
            const int abs_pos = pos_offset + t;
            const float margin = chosen_z[7] - chosen_z[8];

            if (mode == RouteMode::REPLAY && TraceBuf != nullptr) {
                // Arm A3: Override expert IDs with reference trace, renormalize live probs
                float renorm = 0.0f;
                float w_tmp[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    uint16_t ref_id = TraceBuf[abs_pos].expert_ids[layer_idx][k];
                    OutExpertIds[t * 8 + k] = ref_id;
                    w_tmp[k] = s_probs[ref_id];
                    renorm = __fadd_rn(renorm, w_tmp[k]);
                }
                float inv_renorm = 1.0f / fmaxf(renorm, 1e-20f);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    OutWeights[t * 8 + k] = __fmul_rn(w_tmp[k], inv_renorm);
                }
            } else {
                // LIVE or RECORD
                float renorm = 0.0f;
                float w_tmp[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    uint16_t id = chosen_id[k];
                    OutExpertIds[t * 8 + k] = id;
                    w_tmp[k] = s_probs[id];
                    renorm = __fadd_rn(renorm, w_tmp[k]);
                }
                float inv_renorm = 1.0f / fmaxf(renorm, 1e-20f);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    OutWeights[t * 8 + k] = __fmul_rn(w_tmp[k], inv_renorm);
                }
                if (mode == RouteMode::RECORD && TraceBuf != nullptr) {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        TraceBuf[abs_pos].expert_ids[layer_idx][k] = chosen_id[k];
                    }
                    TraceBuf[abs_pos].margin_8_9[layer_idx] = margin;
                }
            }
        }
    }
}

} // namespace halo::kernels
```

1.2 Note on Upstream Batch-Invariance (`RMSNorm` + HyperConnections + GDN State)
To make `router_project_bf16_bi_kernel` receive bit-identical `X_act[t, 0..2047]` across `T=1, 3, 8`:

1. 4-Stream `hc` RMSNorm & Mix: Launch `dim3 grid(T)` so each token $t$ computes its 4-stream `RMSNorm` sum-of-squares using `warp_reduce_sum_bi` independently of $T$.
2. GDN Recurrent State (`midada` persistent kernel): Confirm the persistent `30-layer` Gated DeltaNet state tensor $S_t \in \mathbb{R}^{d_v \times d_k}$ accumulates its outer-product delta update $S_t = \alpha_t S_{t-1} + \beta_t (v_t - S_{t-1} k_t) k_t^\top$ in FP32 registers and writes FP32 (or deterministically rounded sequentially per token $t=0 \dots T-1$, never parallelized across $T$ via matrix-chunked WY representations during speculative verify!). Chunked WY parallelization across `T=8` vs sequential `T=1` changes floating-point grouping on $S_t$—running sequential token recurrence inside the `T<=8` speculative verify loop keeps $S_t$ 100% bit-identical between `T=1`, `T=3`, and `T=8` at negligible cost since `T` is tiny (`<= 8`).

1.3 Pilot (`Section 6`) + `A1` + `A3` Stratified Analyzer (`tools/route_kld_gate.py`)
Drops directly into Halocline’s `tools/` directory to score `llama.cpp` callback dumps (`Pilot P`), verify `T=1 vs 3 vs 8` bit-exactness (`A1`), and stratify KLD by router flip depth, base entropy decile, and top-1 margin `< 0.5` nats.
Python

```
#!/usr/bin/env python3
"""
tools/route_kld_gate.py
Unified analyzer for:
  1. Section 6 Pilot & Arm A3: Stratified KLD by MoE routing flips, first-flip layer,
     per-layer top-8 Jaccard decay, entropy decile, and top-1 margin (< 0.5 nats).
  2. Arm A1 Gate Invariance: Hard assertion that T=1, T=3, and T=8 produce 0.000000 KLD
     and 100.00% top-1 and route agreement.
"""
import argparse
import struct
import numpy as np

HRT1_MAGIC = 0x48525431
HEADER_FMT = "<8I32x"  # 64 bytes
MOE_REC_DTYPE = np.dtype([
    ("expert_ids", np.uint16, (40, 8)),
    ("margin_8_9", np.float32, (40,))
])

def load_hroute(path: str):
    with open(path, "rb") as f:
        hdr_bytes = f.read(64)
        magic, ver, n_pos, n_lay, n_qsa, topk_e, topk_q, flags = struct.unpack(HEADER_FMT, hdr_bytes)
        assert magic == HRT1_MAGIC, f"Bad magic in {path}: {hex(magic)}"
        moe = np.fromfile(f, dtype=MOE_REC_DTYPE, count=n_pos)
    return moe, (n_pos, n_lay, n_qsa, flags)

def compute_kld_and_stats(logits_ref: np.ndarray, logits_cand: np.ndarray):
    """
    logits_ref, logits_cand: [N, V] float32 log-probs or raw logits
    Returns per-position: kld [N], entropy_ref [N], margin_ref [N], top1_agree [N]
    """
    # Stable log-softmax
    m_ref = logits_ref.max(axis=-1, keepdims=True)
    lse_ref = m_ref + np.log(np.exp(logits_ref - m_ref).sum(axis=-1, keepdims=True))
    logp = logits_ref - lse_ref
    p = np.exp(logp)

    m_cand = logits_cand.max(axis=-1, keepdims=True)
    lse_cand = m_cand + np.log(np.exp(logits_cand - m_cand).sum(axis=-1, keepdims=True))
    logq = logits_cand - lse_cand

    kld = np.sum(p * (logp - logq), axis=-1)
    entropy = -np.sum(p * logp, axis=-1)

    # Top-1 margin in nats: logp_(1) - logp_(2)
    top2 = np.partition(logp, -2, axis=-1)[:, -2:]
    margin = top2[:, 1] - top2[:, 0]
    top1_agree = (logits_ref.argmax(axis=-1) == logits_cand.argmax(axis=-1))
    return kld, entropy, margin, top1_agree

def jaccard_top8(a_ids: np.ndarray, b_ids: np.ndarray) -> np.ndarray:
    """
    Vectorized Top-8 Jaccard per (position, layer). a_ids, b_ids: [N, 40, 8] uint16
    """
    # Broadcast comparison [N, 40, 8, 1] == [N, 40, 1, 8] -> intersection size
    inter = (a_ids[..., :, None] == b_ids[..., None, :]).any(axis=-1).sum(axis=-1)
    union = 16 - inter
    return inter / np.maximum(union, 1)

def run_analysis(args):
    moe_a, _ = load_hroute(args.route_a)
    moe_b, _ = load_hroute(args.route_b)
    logits_a = np.memmap(args.logits_a, dtype=np.float32, mode="r").reshape(len(moe_a), -1)
    logits_b = np.memmap(args.logits_b, dtype=np.float32, mode="r").reshape(len(moe_b), -1)

    kld, entropy, margin, agree = compute_kld_and_stats(logits_a, logits_b)
    jacc = jaccard_top8(moe_a["expert_ids"], moe_b["expert_ids"])  # [N, 40]
    layer_diff = (jacc < 1.0)                                      # [N, 40]
    any_flip = layer_diff.any(axis=-1)                             # [N]
    first_flip_layer = np.where(any_flip, layer_diff.argmax(axis=-1), -1)

    if args.assert_bit_exact:
        max_kld = float(kld.max())
        n_flips = int(any_flip.sum())
        if max_kld > 0.0 or n_flips > 0 or not agree.all():
            raise SystemExit(
                f"[FAIL A1 INVARIANCE] max_kld={max_kld:.9f}, flipped_pos={n_flips}, "
                f"top1_agree={agree.mean()*100:.4f}%"
            )
        print("[PASS A1 INVARIANCE] Bit-exact across verify window widths (0 flips, 0.000000 KLD).")
        return

    total_kld = kld.sum()
    flip_kld_share = kld[any_flip].sum() / max(total_kld, 1e-12)
    print(f"=== Route-Flip KLD Decomposition (N={len(kld)}) ===")
    print(f"Mean KLD:         {kld.mean():.6f} ± {kld.std()/np.sqrt(len(kld)):.6f}")
    print(f"Median / p99 KLD: {np.median(kld):.6f} / {np.percentile(kld, 99):.6f}")
    print(f"Top-1 Agreement:  {agree.mean()*100:.3f}%")
    print(f"Flipped Pos Rate: {any_flip.mean()*100:.3f}% ({any_flip.sum()}/{len(kld)})")
    print(f"Flipped KLD Share:{flip_kld_share*100:.2f}% (H1 threshold: >= 70.0%)")
    print(f"Mean KLD | Flip:  {kld[any_flip].mean() if any_flip.any() else 0.0:.6f}")
    print(f"Mean KLD | NoFlip:{kld[~any_flip].mean() if (~any_flip).any() else 0.0:.6f}")

    # Edge slice: base top-1 margin < 0.5 nats
    low_m = margin < 0.5
    print(f"\n[Slice: top-1 margin < 0.5 nats (n={low_m.sum()})]")
    print(f"  Flip rate: {any_flip[low_m].mean()*100:.2f}% | Mean KLD: {kld[low_m].mean():.6f}")

    # Confound control: Stratify by Base Entropy Deciles
    deciles = np.quantile(entropy, np.linspace(0, 1, 11))
    print("\n=== Entropy-Stratified Confound Check (H1) ===")
    print("Decile | Entropy Range | Flip %  | KLD(NoFlip) | KLD(Flip)  | Flip Share")
    for d in range(10):
        mask = (entropy >= deciles[d]) & (entropy <= (deciles[d+1] if d == 9 else deciles[d+1] - 1e-12))
        f_m = mask & any_flip
        nf_m = mask & (~any_flip)
        sh = kld[f_m].sum() / max(kld[mask].sum(), 1e-12)
        print(f"  D{d:02d}  | {deciles[d]:4.2f} - {deciles[d+1]:4.2f}   | {any_flip[mask].mean()*100:6.2f}% | "
              f"{(kld[nf_m].mean() if nf_m.any() else 0.0):11.6f} | "
              f"{(kld[f_m].mean() if f_m.any() else 0.0):10.6f} | {sh*100:6.2f}%")

    # Depth compounding check: Jaccard decay along flipped trajectories
    if any_flip.any():
        print("\n=== Per-Layer Mean Top-8 Jaccard (Flipped Trajectories) ===")
        j_mean = jacc[any_flip].mean(axis=0)
        print("  " + " ".join(f"L{l:02d}:{j_mean[l]:.3f}" for l in range(0, 40, 4)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--route-a", required=True)
    ap.add_argument("--route-b", required=True)
    ap.add_argument("--logits-a", required=True)
    ap.add_argument("--logits-b", required=True)
    ap.add_argument("--assert-bit-exact", action="store_true")
    run_analysis(ap.parse_args())
```

Part 2: Split-Hadamard `192/64` RoPE-Partitioned `FP8_E4M3` (`K8V8`) + `KVLinC` QSA Kernel (`sm_89`)
2.1 Exact Math & Memory Budget: Staying 100% VRAM-Resident at 262K Without `K8V4`
Let’s audit every byte of a QSA KV cell in `Qwen4-35B-A3B`:

* 10 QSA layers (the 30 GDN layers use fixed-size recurrent states and zero growing KV cache).
* 2 KV heads per QSA layer (`head_dim = 256`), serving 16 Query heads (8 Q heads per KV head).
* Current Halocline `int8` cell (`1,056 B` / QSA layer):
   * `K` (`2 × 256 = 512 B`) + `V` (`2 × 256 = 512 B`) = `1,024 B` codes.
   * Block-64 scales: `8` scales for `K` + `8` scales for `V` = `16 × FP16 = 32 B`.
   * Total across 10 QSA layers at `262,144` tokens: `262,144 × 10 × 1,056 B = 2.768 GiB` (+ FP32 `idx_pooled` indexer keys: `262,144 / 4 × 10 × 256 × 4 B = 0.671 GiB`) $\rightarrow$ all 10,240 `UD-Q8_K_XL` expert slots (15.9 GiB) fit in 24 GB VRAM!

Why did `int8` block-64 suffer `0.097` KLD drift at 250K?

1. Partial-RoPE Outlier Asymmetry: Dimensions `[0..63]` are M-RoPE rotated (`partial_rotary_factor = 0.25`), naturally mixing pairs across token positions. Dimensions `[64..255]` (`192` dims) are completely unrotated and harbor massive static channel outliers (up to `15–40×` median magnitude in Qwen3/4 families). One outlier channel forces an absmax scale $s = \max\vert{}k\vert{}/127$ across 64 dims, wiping out lower-magnitude channels.
2. Zero-Mean Asymmetry on Unrotated Keys (`KVLinC`, Saxena & Roy, arXiv:2510.05373): Raw unrotated key channels have a non-zero channel mean $\mu_k \in \mathbb{R}^{256}$ across sequence positions. Centering $K_{\text{centered}} = K - \mu_k$ before rotation/quantization dramatically shrinks block dynamic range, and the attention logit recovers the exact mean term cleanly via a precomputed scalar per query:
$$q^\top k_i = q^\top (k_i - \mu_k) + \underbrace{(q^\top \mu_k)}_{\text{scalar } b_q \text{ computed ONCE per query!}}$$
Even better: unlike learned low-rank adapters that require fine-tuning, channel-mean centering + 64-point Split-Hadamard rotation is 100% calibration-free (or optionally seeded from 128 tokens of static channel mean $\mu_k$ stored in `.halo` = `10 × 2 × 256 × 2 B = 10 KiB` total!) and mathematically exact:
   * Partition $d = 256$ into 4 sub-blocks of 64:
      * Block 0 (`[0..63]`, RoPE): Center post-RoPE or leave uncentered, split into two 32-element sub-blocks (`block-32`), optionally 32-point Hadamard rotated (since $H_{32}$ is orthogonal: $(H_{32} q_{\text{rope}})^\top (H_{32} k_{\text{rope}}) = q_{\text{rope}}^\top k_{\text{rope}}$!).
      * Blocks 1, 2, 3 (`[64..127]`, `[128..191]`, `[192..255]`, Unrotated): Subtract channel mean $\mu_k$ (`KVLinC` zero-point shift), apply orthogonal 64-point Fast Walsh-Hadamard Transform ($H_{64}$) to redistribute any outlier evenly across all 64 coordinates ($\Vert{}H_{64} x\Vert{}_\infty \approx \mathcal{O}(\Vert{}x\Vert{}_2 / \sqrt{64})$), and quantize into native `sm_89` `FP8_E4M3` (`[-448, 448]`) with `FP16` scales per 32 elements!
   * Apply `H_64` across all four 64-dim blocks `[0..255]` of $V$ (`V` has no RoPE), store in `FP8_E4M3` block-32, and apply the inverse `H_64` once on the final accumulated `256`-dim attention output vector!

2.2 Cell Byte-Exactness Check (`1,088 B` vs `1,056 B`)

* Codes (`FP8_E4M3`, full 8-bit `K` and full 8-bit `V` — NO `K8V4`!): `2 heads × 256 B (K) + 2 heads × 256 B (V) = 1,024 B`.
* Scales (`block-32` instead of `block-64`, stored in `FP16` for full exponent range and zero scale clipping): `2 heads × 8 scales (K) + 2 heads × 8 scales (V) = 32 × 2 B = 64 B`.
* New Cell Size: `1,088 B` (`+32 B` over `1,056 B`, a `+3.03%` change = `+80 MiB` total across all 10 QSA layers at 262,144 tokens!).
* Result: Total VRAM at 262K shifts from `18.10 GiB` to `18.18 GiB` on your 24 GiB RTX 4090—10,240 of 10,240 expert slots remain 100% VRAM-resident, while upgrading from unrotated absmax `int8` block-64 to Split-Hadamard Centered `FP8_E4M3` block-32!

2.3 Drop-In `sm_89` PTX Intrinsics & Split-Hadamard QSA Kernel
Ada Lovelace (`sm_89`, PTX ISA 8.1+) provides native hardware instructions `cvt.rn.satfinite.e4m3x2.f32` (packing two FP32 values into two E4M3 bytes in 1 instruction) and `cvt.rn.f16x2.e4m3x2` (unpacking two E4M3 bytes into `half2` in 1 instruction).
File: `include/halo/sm89_qsa_fp8_hadamard.cuh`
Code snippet

```
#pragma once
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace halo::qsa {

// 1,088-byte aligned QSA KV Cell per QSA layer (2 KV heads, head_dim = 256, block-32 FP8_E4M3)
// Alignment to 64 bytes ensures zero-split L2 cache sector loads (17 sectors per cell).
struct alignas(64) QSA CellFP8H {
    uint8_t k_e4m3[2][256]; // 512 B: Head 0 & Head 1 Keys (RoPE [0..63] H32, Non-RoPE [64..255] Centered + H64)
    uint8_t v_e4m3[2][256]; // 512 B: Head 0 & Head 1 Values (All [0..255] H64 rotated)
    __half  k_scale[2][8];  //  32 B: 8x block-32 FP16 dequant scales per head (s = absmax / 448.0f)
    __half  v_scale[2][8];  //  32 B: 8x block-32 FP16 dequant scales per head
};
static_assert(sizeof(QSACellFP8H) == 1088, "QSACellFP8H must be exactly 1088 bytes");

// Native sm_89 hardware FP32x2 -> FP8_E4M3x2 (packed uint16_t)
__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2_sm89(float a, float b) {
    uint16_t out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    // PTX operand order: cvt.rn.satfinite.e4m3x2.f32 d, a, b packs b into low byte, a into high byte!
    // Pass (b, a) so low byte = lane element 0 (a), high byte = lane element 1 (b).
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
#else
    __nv_fp8x2_e4m3 tmp = __nv_fp8x2_e4m3(make_float2(a, b));
    out = *reinterpret_cast<uint16_t*>(&tmp);
#endif
    return out;
}

// Native sm_89 hardware FP8_E4M3x4 (uint32_t) -> two float2 pairs via 2-cycle cvt.rn.f16x2.e4m3x2
__device__ __forceinline__ void cvt_e4m3x4_to_f32x4_sm89(
    uint32_t packed4, float& f0, float& f1, float& f2, float& f3
) {
    uint16_t lo = static_cast<uint16_t>(packed4 & 0xFFFFu);
    uint16_t hi = static_cast<uint16_t>(packed4 >> 16);
    uint32_t h01_raw, h23_raw;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01_raw) : "h"(lo));
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h23_raw) : "h"(hi));
#else
    __nv_fp8x2_e4m3 p01 = *reinterpret_cast<__nv_fp8x2_e4m3*>(&lo);
    __nv_fp8x2_e4m3 p23 = *reinterpret_cast<__nv_fp8x2_e4m3*>(&hi);
    __half2 h01_fb = static_cast<__half2>(p01);
    __half2 h23_fb = static_cast<__half2>(p23);
    h01_raw = *reinterpret_cast<uint32_t*>(&h01_fb);
    h23_raw = *reinterpret_cast<uint32_t*>(&h23_fb);
#endif
    float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&h01_raw));
    float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&h23_raw));
    f0 = v01.x; f1 = v01.y; f2 = v23.x; f3 = v23.y;
}

// In-register 64-point Normalized Orthogonal Fast Walsh-Hadamard Transform (H_64 / sqrt(64))
// 1 warp (32 lanes) holds 64 floats (2 contiguous floats per lane: v.x = 2*lane, v.y = 2*lane+1).
// Zero shared memory! Completes in 1 in-thread step + 5 __shfl_xor_sync butterfly steps (~18 cycles).
__device__ __forceinline__ float2 fwht64_warp(float2 v) {
    // Stage 0: stride 1 (inside register pair)
    {
        float a = v.x + v.y;
        float b = v.x - v.y;
        v.x = a; v.y = b;
    }
    // Stages 1..5: strides 2, 4, 8, 16, 32 -> lane xor 1, 2, 4, 8, 16
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int xor_mask = 1; xor_mask <= 16; xor_mask <<= 1) {
        float ox = __shfl_xor_sync(0xffffffffu, v.x, xor_mask);
        float oy = __shfl_xor_sync(0xffffffffu, v.y, xor_mask);
        bool hi  = (lane & xor_mask) != 0;
        v.x = hi ? (ox - v.x) : (v.x + ox);
        v.y = hi ? (oy - v.y) : (v.y + oy);
    }
    // Orthogonal normalization: 1 / sqrt(64) = 0.125f (exact power-of-two exponent decrement, 0 rounding error!)
    v.x *= 0.125f;
    v.y *= 0.125f;
    return v;
}

// In-register 32-point Normalized FWHT (for optional 32-dim half-RoPE sub-blocks; scale = 1/sqrt(32))
// Note: 64-point FWHT on RoPE [0..63] is ALSO strictly orthogonal and has an EXACT 0.125f power-of-2
// normalization factor (zero mantissa rounding!), while preserving RoPE inner products:
// (H_64 q_rope)^T (H_64 k_rope) = q_rope^T (H_64^T H_64) k_rope = q_rope^T k_rope.
// Keeping RoPE [0..63] isolated in Block 0 prevents RoPE phase frequencies from mixing with
// unrotated semantic channels [64..255], while equalizing RoPE frequency spikes across Block 0!

} // namespace halo::qsa
```

File: `src/kernels/sm89_qsa_fp8_hadamard.cu`
Contains three tightly integrated `sm_89` kernels:

1. `qsa_write_kv_fp8h_kernel`: Writes new $K$ and $V$ tokens (after RoPE has already been applied to `[0..63]`) into `QSACellFP8H`. Applies `KVLinC` channel-mean subtraction $\mu_k$ exclusively on the unrotated dims `[64..255]`, runs the register-only `fwht64_warp` independently on each 64-dim partition (`[0..63]` RoPE isolated from `[64..127]`, `[128..191]`, `[192..255]`), computes exact `block-32` FP8_E4M3 scales (`absmax / 448.0f`), and writes `1,088 B` coalesced cells.
2. `qsa_prep_query_fp8h_kernel`: Pre-rotates the 16 Query heads per token (`[0..63]` via `H_64`, `[64..255]` via `H_64`) and precomputes the exact scalar `KVLinC` bias $b_{q} = \frac{1}{\sqrt{256}} \sum_{d=64}^{255} q_d \mu_{k,d}$ once per query head!
3. `qsa_sparse_decode_gqa8_fp8h_kernel`: High-throughput GQA (`8` Q heads sharing `1` KV head loaded once into registers/shared memory!) Flash-Decoding kernel over the QSA `top-512` selected blocks + incomplete causal tail (`<= 2,052` keys). Each KV cell is fetched once from L2/VRAM for all 8 grouped Query heads, unpacked with `cvt.rn.f16x2.e4m3x2`, accumulated via online FP32 softmax, and inverted through `fwht64_warp` at the very end!

Code snippet

```
#include "halo/sm89_qsa_fp8_hadamard.cuh"
#include <cmath>

namespace halo::qsa {

// Helper: Block-32 absmax across half-warp (16 lanes x 2 floats = 32 elements)
__device__ __forceinline__ float halfwarp_absmax_b32(float2 v) {
    float m = fmaxf(fabsf(v.x), fabsf(v.y));
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    }
    return m; // Lanes 0..15 hold block-32[0] max; Lanes 16..31 hold block-32[1] max
}

// ============================================================================
// KERNEL 1: Partitioned RoPE (64) / Centered Non-RoPE (192) Split-Hadamard KV Write
// ============================================================================
// K_in, V_in: [T, 2, 256] float (K_in[0..63] already M-RoPE rotated)
// K_mean:     [2, 256] float (optional KVLinC channel mean on [64..255]; nullptr = zero-mean)
// Cache:      [max_seq_len] QSACellFP8H for this QSA layer
// Launch: dim3 grid(T, 2); dim3 block(32, 4); (4 warps = 4x 64-dim partitions = 256 dims)
__global__ void __launch_bounds__(128, 8)
qsa_write_kv_fp8h_kernel(
    const float*  __restrict__ K_in,      // [T, 2, 256]
    const float*  __restrict__ V_in,      // [T, 2, 256]
    const float*  __restrict__ K_mean,    // [2, 256] or nullptr
    QSACellFP8H*  __restrict__ Cache,     // [max_seq_len]
    const int*    __restrict__ PosIdx,    // [T] physical cache slot indices
    int T
) {
    const int lane    = threadIdx.x; // 0..31 (covers 64 floats via float2)
    const int part    = threadIdx.y; // 0: [0..63] RoPE, 1: [64..127], 2: [128..191], 3: [192..255]
    const int t       = blockIdx.x;
    const int kv_head = blockIdx.y;  // 0 or 1
    if (t >= T) return;

    const int slot = PosIdx[t];
    const int dim2 = part * 32 + lane; // float2 index inside [0..127] (maps to dims 2*dim2, 2*dim2+1)
    const int base = (t * 2 + kv_head) * 256;

    float2 kv = reinterpret_cast<const float2*>(K_in + base)[dim2];
    float2 vv = reinterpret_cast<const float2*>(V_in + base)[dim2];

    // KVLinC Centering strictly on the 3 unrotated partitions (parts 1, 2, 3 -> dims [64..255])
    if (part > 0 && K_mean != nullptr) {
        float2 mu = reinterpret_cast<const float2*>(K_mean + kv_head * 256)[dim2];
        kv.x -= mu.x;
        kv.y -= mu.y;
    }

    // Orthogonal 64-point FWHT per partition (RoPE [0..63] isolated in part 0; V rotated across all 4 parts)
    float2 kr = fwht64_warp(kv);
    float2 vr = fwht64_warp(vv);

    // Block-32 FP8_E4M3 dynamic scaling (max finite E4M3 = 448.0f)
    float k_amax = halfwarp_absmax_b32(kr);
    float v_amax = halfwarp_absmax_b32(vr);

    float k_sc   = fmaxf(k_amax * (1.0f / 448.0f), 1e-7f);
    float v_sc   = fmaxf(v_amax * (1.0f / 448.0f), 1e-7f);
    float k_inv  = 1.0f / k_sc;
    float v_inv  = 1.0f / v_sc;

    uint16_t k_packed = cvt_f32x2_to_e4m3x2_sm89(kr.x * k_inv, kr.y * k_inv);
    uint16_t v_packed = cvt_f32x2_to_e4m3x2_sm89(vr.x * v_inv, vr.y * v_inv);

    QSACellFP8H& cell = Cache[slot];
    reinterpret_cast<uint16_t*>(cell.k_e4m3[kv_head])[dim2] = k_packed;
    reinterpret_cast<uint16_t*>(cell.v_e4m3[kv_head])[dim2] = v_packed;

    // Lanes 0 and 16 write the two block-32 FP16 scales for this 64-dim partition
    if ((lane & 15) == 0) {
        int b32_idx = part * 2 + (lane >> 4); // 0..7
        cell.k_scale[kv_head][b32_idx] = __float2half_rn(k_sc);
        cell.v_scale[kv_head][b32_idx] = __float2half_rn(v_sc);
    }
}

// ============================================================================
// KERNEL 2: Query Pre-Rotation + One-Shot KVLinC Mean Bias Precomputation
// ============================================================================
// Q_in:     [T, 16, 256] float (Q_in[0..63] already M-RoPE rotated)
// K_mean:   [2, 256] float or nullptr
// Q_rot:    [T, 16, 256] float (pre-scaled by 1/sqrt(256) = 0.0625f and Split-Hadamard rotated!)
// Q_bias:   [T, 16] float (exact b_q = (1/sqrt(256)) * sum_{d=64..255} Q_in[d] * K_mean[kv_h, d])
// Launch: dim3 grid(T, 16); dim3 block(32, 4);
__global__ void __launch_bounds__(128, 8)
qsa_prep_query_fp8h_kernel(
    const float* __restrict__ Q_in,
    const float* __restrict__ K_mean,
    float*       __restrict__ Q_rot,
    float*       __restrict__ Q_bias,
    int T
) {
    const int lane   = threadIdx.x;
    const int part   = threadIdx.y; // 0..3
    const int t      = blockIdx.x;
    const int q_head = blockIdx.y;  // 0..15
    const int kv_head = q_head >> 3; // 8:1 GQA -> heads 0..7 map to KV 0, 8..15 map to KV 1
    if (t >= T) return;

    __shared__ float s_part_bias[4];

    const int dim2 = part * 32 + lane;
    const int base = (t * 16 + q_head) * 256;
    float2 qv = reinterpret_cast<const float2*>(Q_in + base)[dim2];

    // Exact 1/sqrt(256) = 0.0625f attention scaling folded directly into Q (power of 2 -> 0 ULP loss!)
    qv.x *= 0.0625f;
    qv.y *= 0.0625f;

    // Precompute KVLinC bias on unrotated dims [64..255] BEFORE Hadamard rotation
    float b_acc = 0.0f;
    if (part > 0 && K_mean != nullptr) {
        float2 mu = reinterpret_cast<const float2*>(K_mean + kv_head * 256)[dim2];
        b_acc = __fmaf_rn(qv.x, mu.x, __fmul_rn(qv.y, mu.y));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        b_acc = __fadd_rn(b_acc, __shfl_down_sync(0xffffffffu, b_acc, off));
    }
    if (lane == 0) s_part_bias[part] = b_acc;

    // Apply matching Split-Hadamard H_64 to Q
    float2 qr = fwht64_warp(qv);
    reinterpret_cast<float2*>(Q_rot + base)[dim2] = qr;

    __syncthreads();
    if (part == 0 && lane == 0) {
        // Fixed addition order for parts 1, 2, 3
        Q_bias[t * 16 + q_head] = __fadd_rn(__fadd_rn(s_part_bias[1], s_part_bias[2]), s_part_bias[3]);
    }
}

// ============================================================================
// KERNEL 3: GQA-8 Split-K Sparse QSA Decode Kernel (8 Q Heads Share 1 KV Fetch!)
// ============================================================================
// Evaluates exact QSA attention over:
//   - Top-512 selected 4-token blocks (up to 2,048 tokens) from SelBlocks[t, 0..n_sel_blocks-1]
//   - Plus the causal incomplete tail [tail_start .. cur_pos] (0..3 tokens), OR dense [0..cur_pos] if cur_pos < 2051.
// Fixed SPLIT_K = 16 splits across attended tokens -> deterministic tree merge across splits -> BATCH INVARIANT!
//
// Launch: dim3 grid(16 /*SPLIT_K*/, 2 /*KV_HEADS*/, T); dim3 block(32, 8); (8 warps = 8 grouped Q heads!)
constexpr int QSA_SPLIT_K = 16;

__global__ void __launch_bounds__(256, 4)
qsa_sparse_decode_gqa8_splitk_kernel(
    const float*        __restrict__ Q_rot,          // [T, 16, 256]
    const float*        __restrict__ Q_bias,         // [T, 16]
    const QSACellFP8H*  __restrict__ Cache,          // [max_seq_len]
    const int32_t*      __restrict__ SelBlocks,      // [T, 512] 4-token block IDs (sorted ascending for determinism!)
    const int32_t*      __restrict__ NumSelBlocks,   // [T] (0 if forced dense below 2051 tokens)
    const int32_t*      __restrict__ CurPos,         // [T] causal position of token t
    float*              __restrict__ PartialOut,     // [T, 16, QSA_SPLIT_K, 256]
    float2*             __restrict__ PartialLSE,     // [T, 16, QSA_SPLIT_K] (.x = max_logit, .y = sum_exp)
    int T
) {
    const int lane    = threadIdx.x;             // 0..31 -> each lane owns 8 floats (2x float4) of head_dim 256!
    const int g_q     = threadIdx.y;             // 0..7  -> Q head within KV group
    const int split_id = blockIdx.x;             // 0..15
    const int kv_head = blockIdx.y;              // 0..1
    const int t       = blockIdx.z;              // 0..T-1
    if (t >= T) return;

    const int q_head  = kv_head * 8 + g_q;
    const int cur_pos = CurPos[t];
    const int n_blk   = NumSelBlocks[t];
    const bool is_dense = (cur_pos < 2051) || (n_blk <= 0);

    // Total attended tokens:
    // Dense mode (< 2051): cur_pos + 1 tokens [0 .. cur_pos]
    // Sparse QSA (>= 2051): n_blk * 4 selected tokens + causal incomplete tail ((cur_pos + 1) & 3, plus current partial block)
    const int tail_start = (cur_pos >> 2) << 2; // Start of current 4-token block containing cur_pos
    const int tail_len   = cur_pos - tail_start + 1; // 1..4 tokens in incomplete causal tail
    const int total_att  = is_dense ? (cur_pos + 1) : (n_blk * 4 + tail_len);

    // Contiguous chunk assignment per split guarantees deterministic accumulation order!
    const int chunk      = (total_att + QSA_SPLIT_K - 1) / QSA_SPLIT_K;
    const int att_start  = split_id * chunk;
    const int att_end    = min(total_att, att_start + chunk);

    // Each lane owns dims [lane*8 .. lane*8 + 7] -> falls cleanly inside ONE block-32 scale (b32 = lane >> 2)!
    const int d_base = lane * 8;
    const int b32    = lane >> 2; // 0..7 (32 floats per scale = 4 lanes x 8 floats!)

    // Load this Q head's 8 pre-rotated query floats into registers once
    const float* q_ptr = Q_rot + (t * 16 + q_head) * 256 + d_base;
    float4 q0 = reinterpret_cast<const float4*>(q_ptr)[0];
    float4 q1 = reinterpret_cast<const float4*>(q_ptr)[1];
    const float q_kvlinc_bias = Q_bias[t * 16 + q_head];

    // Shared memory staging for 1 KV cell (1,088 B -> only 544 B for this kv_head!) shared across all 8 Q-head warps!
    __shared__ uint32_t s_k_packed[64]; // 256 B
    __shared__ uint32_t s_v_packed[64]; // 256 B
    __shared__ float    s_k_scale[8];
    __shared__ float    s_v_scale[8];

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    const int tid = g_q * 32 + lane; // 0..255 across CTA

    for (int idx = att_start; idx < att_end; ++idx) {
        int cache_slot;
        if (is_dense) {
            cache_slot = idx;
        } else if (idx < n_blk * 4) {
            int blk_id = SelBlocks[t * 512 + (idx >> 2)];
            cache_slot = (blk_id << 2) + (idx & 3);
        } else {
            cache_slot = tail_start + (idx - n_blk * 4);
        }

        // Cooperative 256-thread single-cycle coalesced load of KV head into shared memory
        __syncthreads();
        const QSACellFP8H& cell = Cache[cache_slot];
        if (tid < 64) {
            s_k_packed[tid] = reinterpret_cast<const uint32_t*>(cell.k_e4m3[kv_head])[tid];
        } else if (tid < 128) {
            s_v_packed[tid - 64] = reinterpret_cast<const uint32_t*>(cell.v_e4m3[kv_head])[tid - 64];
        } else if (tid < 136) {
            s_k_scale[tid - 128] = __half2float(cell.k_scale[kv_head][tid - 128]);
        } else if (tid < 144) {
            s_v_scale[tid - 136] = __half2float(cell.v_scale[kv_head][tid - 136]);
        }
        __syncthreads();

        if (cache_slot > cur_pos) continue; // Guard in case a selected 4-token block overlaps cur_pos

        // Hardware FP8x4 -> FP32x4 unpack + block-32 scale
        float ks = s_k_scale[b32];
        float k0, k1, k2, k3, k4, k5, k6, k7;
        cvt_e4m3x4_to_f32x4_sm89(s_k_packed[lane * 2 + 0], k0, k1, k2, k3);
        cvt_e4m3x4_to_f32x4_sm89(s_k_packed[lane * 2 + 1], k4, k5, k6, k7);

        // Local 8-dim dot product (defer multiplying by ks until after the 8-element sum to save 7 FMAs!)
        float dot8 = __fmaf_rn(q0.x, k0, __fmaf_rn(q0.y, k1, __fmaf_rn(q0.z, k2, __fmul_rn(q0.w, k3))));
        dot8 = __fmaf_rn(q1.x, k4, __fmaf_rn(q1.y, k5, __fmaf_rn(q1.z, k6, __fmaf_rn(q1.w, k7, dot8))));
        dot8 = __fmul_rn(dot8, ks);

        // Deterministic 32-lane butterfly reduction + KVLinC exact mean bias recovery
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot8 = __fadd_rn(dot8, __shfl_down_sync(0xffffffffu, dot8, off));
        }
        float score = __shfl_sync(0xffffffffu, dot8, 0) + q_kvlinc_bias;

        // Online Softmax update
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p     = expf(score - m_new);
        l_i         = __fmaf_rn(l_i, alpha, p);
        m_i         = m_new;

        // Unpack rotated V and fuse V_scale into probability weight p_scaled = p * vs!
        float p_vs = __fmul_rn(p, s_v_scale[b32]);
        float v0, v1, v2, v3, v4, v5, v6, v7;
        cvt_e4m3x4_to_f32x4_sm89(s_v_packed[lane * 2 + 0], v0, v1, v2, v3);
        cvt_e4m3x4_to_f32x4_sm89(s_v_packed[lane * 2 + 1], v4, v5, v6, v7);

        o0 = __fmaf_rn(o0, alpha, __fmul_rn(p_vs, v0));
        o1 = __fmaf_rn(o1, alpha, __fmul_rn(p_vs, v1));
        o2 = __fmaf_rn(o2, alpha, __fmul_rn(p_vs, v2));
        o3 = __fmaf_rn(o3, alpha, __fmul_rn(p_vs, v3));
        o4 = __fmaf_rn(o4, alpha, __fmul_rn(p_vs, v4));
        o5 = __fmaf_rn(o5, alpha, __fmul_rn(p_vs, v5));
        o6 = __fmaf_rn(o6, alpha, __fmul_rn(p_vs, v6));
        o7 = __fmaf_rn(o7, alpha, __fmul_rn(p_vs, v7));
    }

    // Write unnormalized partial output & LSE for deterministic split-K merge
    const size_t split_base = ((size_t(t) * 16 + q_head) * QSA_SPLIT_K + split_id);
    if (lane == 0) {
        PartialLSE[split_base] = make_float2(m_i, l_i);
    }
    float* out_ptr = PartialOut + split_base * 256 + d_base;
    reinterpret_cast<float4*>(out_ptr)[0] = make_float4(o0, o1, o2, o3);
    reinterpret_cast<float4*>(out_ptr)[1] = make_float4(o4, o5, o6, o7);
}

// ============================================================================
// KERNEL 4: Deterministic Split-K Merge + Inverse 64-Point FWHT on Output V
// ============================================================================
// Merges the 16 fixed Split-K partials in sequential order k=0..15 and applies
// inverse H_64 (since H_64 is symmetric & orthogonal: H_64^{-1} = H_64!) ONCE per query head!
// Launch: dim3 grid(T, 16); dim3 block(32, 4); (4 warps = 4x 64-dim partitions)
__global__ void __launch_bounds__(128, 8)
qsa_merge_and_ifwht_kernel(
    const float*  __restrict__ PartialOut, // [T, 16, QSA_SPLIT_K, 256]
    const float2* __restrict__ PartialLSE, // [T, 16, QSA_SPLIT_K]
    float*        __restrict__ AttnOut,    // [T, 16, 256] FP32 ready for O-Proj
    int T
) {
    const int lane   = threadIdx.x; // 0..31
    const int part   = threadIdx.y; // 0..3
    const int t      = blockIdx.x;
    const int q_head = blockIdx.y;  // 0..15
    if (t >= T) return;

    const int dim2 = part * 32 + lane;
    const size_t head_base = (size_t(t) * 16 + q_head) * QSA_SPLIT_K;

    // 1. Sequential max & LSE reduction across fixed 16 splits
    float m_glob = -1e30f;
    #pragma unroll
    for (int s = 0; s < QSA_SPLIT_K; ++s) {
        float2 lse = PartialLSE[head_base + s];
        if (lse.y > 0.0f) m_glob = fmaxf(m_glob, lse.x);
    }

    float l_glob = 0.0f;
    float2 acc = make_float2(0.0f, 0.0f);
    #pragma unroll
    for (int s = 0; s < QSA_SPLIT_K; ++s) {
        float2 lse = PartialLSE[head_base + s];
        if (lse.y > 0.0f) {
            float w = expf(lse.x - m_glob);
            l_glob = __fmaf_rn(lse.y, w, l_glob);
            float2 pv = reinterpret_cast<const float2*>(PartialOut + (head_base + s) * 256)[dim2];
            acc.x = __fmaf_rn(pv.x, w, acc.x);
            acc.y = __fmaf_rn(pv.y, w, acc.y);
        }
    }

    float inv_l = 1.0f / fmaxf(l_glob, 1e-20f);
    acc.x *= inv_l;
    acc.y *= inv_l;

    // 2. Inverse 64-point Hadamard Transform (H_64 == H_64^{-1}) restores original V basis!
    float2 out_v = fwht64_warp(acc);
    reinterpret_cast<float2*>(AttnOut + (size_t(t) * 16 + q_head) * 256)[dim2] = out_v;
}

} // namespace halo::qsa
```

Why this QSA kernel hits `sm_89`’s theoretical ceiling: At decode, each query attends to at most `2,052` keys (`~2.23 MiB` per QSA layer across all 16 query heads because `GQA-8` loads each `1,088 B` KV cell once into shared memory for 8 Q heads). Across all 10 QSA layers, total KV traffic per decode round is just `22.3 MiB`—taking `~22 microseconds` at `1,008 GB/s` (and often hitting the 4090’s massive 72 MiB L2 cache directly!).
Part 3: Remaining System-Wide Scaffolding to Close the Speed & Quality Gap to Basalt
3.1 Zero-VRAM Async Layer-2 Engram (`PLE`) Streamer (`Q8_0` / `FP8_E4M3`)
Decoder Layer 2 looks up 8 bigram hashes + 8 trigram hashes = 16 rows per token out of `160,003,584 × 128` rows (`20.5B` params).

* Traffic per verify round (`T=8`): $8 \text{ tokens} \times 16 \text{ rows} \times 132 \text{ bytes (`FP8_E4M3` + `FP32` row scale)} = \mathbf{16.9\text{ KiB}}$!
* Over PCIe Gen4 x16 (`~25 GB/s`), `16.9 KiB` transfers in `0.68 microseconds`, completely hidden behind Layer 0 and Layer 1 (`~800 µs`). Keeping this table in pinned host DDR5 in lossless `FP8_E4M3` (matching NVIDIA/Qwen’s released FP8 PLE table) or `Q8_0` instead of `IQ4_NL` costs 0 bytes of VRAM and eliminates the 33% upstream router noise penalty (`H6`).

Code snippet

```
// src/models/qwen4exp/decode/ple_async.cu
// Pinned Host Gather launched on side stream `ple_stream` right after token IDs are known (before Layer 0)
// Event `ple_ready_ev` is waited on by `main_stream` right before Layer 2's gated residual read.

struct alignas(4) PLERowFP8 {
    uint8_t codes[128]; // 128 B
    float   scale;      // 4 B (132 B per row; or 128 B codes + __half4 per-32 scales = 136 B)
};

// Host-pinned mapped gather kernel: 16 warps per token, reads directly over PCIe zero-copy into device staging!
// For 16.9 KiB, a single device kernel reading `cudaHostAllocMapped` pointers avoids even `cudaMemcpyAsync`
// driver dispatch overhead AND is 100% CUDA-Graph capturable!
__global__ void __launch_bounds__(128)
ple_gather_pinned_fp8_kernel(
    const PLERowFP8* __restrict__ HostPinnedTable, // 160,003,584 rows in pinned DDR5 (21.1 GB host RAM)
    const int64_t*   __restrict__ HashRowIds,      // [T, 16] precomputed 8 bigram + 8 trigram row indices
    float*           __restrict__ DevPLEStaging,   // [T, 16, 128] FP32 device buffer for Layer 2
    int T
) {
    const int lane   = threadIdx.x; // 0..31 -> 4 bytes (uint32_t = 4x FP8_E4M3) per lane = 128 dims!
    const int h_slot = threadIdx.y; // 0..3
    const int grp    = blockIdx.x;  // 0..3 -> h_idx = grp * 4 + h_slot (0..15)
    const int t      = blockIdx.y;  // 0..T-1
    if (t >= T) return;

    const int h_idx = grp * 4 + h_slot;
    const int64_t row_id = HashRowIds[t * 16 + h_idx];
    const PLERowFP8& row = HostPinnedTable[row_id];

    uint32_t packed = reinterpret_cast<const uint32_t*>(row.codes)[lane];
    float sc = row.scale;

    float f0, f1, f2, f3;
    halo::qsa::cvt_e4m3x4_to_f32x4_sm89(packed, f0, f1, f2, f3);

    float4 out = make_float4(f0 * sc, f1 * sc, f2 * sc, f3 * sc);
    reinterpret_cast<float4*>(DevPLEStaging + ((t * 16 + h_idx) * 128))[lane] = out;
}
```

Notice the killer detail above: By reading `HostPinnedTable` (`cudaHostAllocMapped`) inside a small 4-warp device kernel on `ple_stream` synchronized via `cudaEventRecord` / `cudaStreamWaitEvent`, the entire Layer-2 host PLE lookup becomes 100% native CUDA-Graph capturable without needing CPU callbacks between steps!
3.2 Exact Tail-Safe `q80_vhead` Fallback (Fixing Stochastic Sampling Truncation)
In `Section 5`, your `.md` flagged that `q80_vhead.hpp` computes exact logits for at most `K=64` bit-plane survivors and upper-bounds the remaining `248,256` vocabulary rows.

* When `temp == 0` (greedy): If $\ell_{(1)} > \max_{i \notin S_{64}} U_i$, the argmax is mathematically guaranteed exact.
* When `temp > 0` (speculative rejection sampling): Standard speculative verify requires $p_{\text{target}}(x) = \frac{\exp(\ell_x - m)}{\sum_{j=1}^{V} \exp(\ell_j - m)}$. Upper-bounding the tail biases $Z = \sum_j \exp(\ell_j - m)$ and starves tail tokens on rejection.
* Zero-Truncation Fix:
   1. During speculative drafting (`MTP`), have the drafter propose from its `FR-Spec` (`32,768`-token) shortlist or full head with temperature $T_{\text{temp}}$, storing $(x_t, q(x_t))$.
   2. Run a fused `sm_89` FP8/Q8_0 Tensor-Core Verify Head (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` or `s8.s8.s32` dp4a) for `T=4..8` tokens simultaneously! Why? For `T=1`, `q80_vhead` saves bandwidth by skipping low bit-planes. For `T=4` or `T=8` (`verify`), the `248,320 × 2,048` Q8_0 LM head (`536 MiB`) is read ONCE for all `T` tokens (`67 MiB/token` amortized at `T=8`, taking just `0.53 ms` total at `1,008 GB/s`)!
   3. Computing all `248,320` exact logits across `T=8` tokens via `sm_89` INT8 Tensor Core (`m16n8k32.s32.s8.s8.s32`, 1,321 TOPS on RTX 4090!) takes `0.54 ms` (strictly memory-bound, zero extra latency over reading the top bit-planes once $T \ge 4$) and gives exact log-sum-exp $Z_t$ and exact residual resampling $p_{\text{res}}(x) \propto \max(0, p_{\text{target}}(x) - p_{\text{draft}}(x))$ for every `top_k=0`, `top_p`, or `logit_bias` request! Keep `q80_vhead` exclusively for `T=1` greedy (`temp == 0`), and route `temp > 0` or `T >= 4` verify directly through the exact `sm_89` Tensor Core head.

3.3 `sm_89` Block-FP8 Tensor Core Dense Projections (Replacing Slow/Lossy `--bf16-tc` and Heavy `MMVF`)
In `UD-Q8_K_XL`, dense projections (QSA `q/k/v/o`, GDN `in_proj/out_proj`, shared expert `gate/up/down`, and `hc` matrices) are stored in `BF16` and evaluated via `MMVF` (`BF16 × FP32` vector math), costing `~25%` decode speed vs `UD-Q6_K_XL` (`171` vs `223 tok/s`). Meanwhile `--bf16-tc` was marked lossy because truncating raw FP32 activations with channel outliers to BF16 (`7` mantissa bits) degrades pre-router accuracy.
The `sm_89` Hadamard-FP8 Tensor Core Replacement (`--fp8-h-tc`):

1. Offline in `.halo` packer (Zero Runtime Overhead): Multiply each `BF16` dense weight matrix $W \in \mathbb{R}^{N \times 2048}$ on the right by block-diagonal $H_{64}$: $\tilde{W} = W \cdot \text{diag}(H_{64}, \dots, H_{64})$, and quantize each row in 32-element blocks to `FP8_E4M3` + `FP16` block scale (cutting dense weight bytes by 50% vs `BF16`, recovering all `52+ tok/s` lost between `Q6_K_XL` and `Q8_K_XL`!).
2. Online Activation Quantization: Before the projection, apply `fwht64_warp` to the `FP32` activation $x \in \mathbb{R}^{2048}$ in registers (eliminating activation outliers so `E4M3`’s 3-bit mantissa + per-32 scale achieves lower L2 quantization MSE than raw unrotated BF16 truncation!) and execute `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` with FP32 inner accumulation (still keeping the tiny `[256 × 2048]` `W_router` itself in pure `BF16 × FP32` `router_project_bf16_bi_kernel`!).

3.4 Offline `VSRAQ` Router-Margin Scale Calibrator (`tools/vsraq_pack_calibrate.py`)
Implements Routing-Consistent MoE Quantization (arXiv:2606.05688) as a lightweight 10-minute post-pack step on your single 4090 (works on `UD-Q8_K_XL`, `UD-Q6_K_XL`, and `UD-IQ4_XS`!). Because every sublayer reads from the 4-stream HyperConnection through an `RMSNorm` vector $\gamma_l \in \mathbb{R}^{2048}$, optimizing $\gamma_l$ slightly ($\gamma_l \leftarrow \gamma_l \odot s_l$, with $\Vert{}s_l - \mathbf{1}\Vert{}_\infty \le 0.02$) requires zero changes to any runtime CUDA kernel or `.halo` tensor layout!
Python

```
#!/usr/bin/env python3
"""
tools/vsraq_pack_calibrate.py
Zero-overhead VSRAQ (arXiv:2606.05688) post-quantization router alignment for Halocline .halo packs.
Optimizes a multiplicative fold into each layer's pre-MoE RMSNorm weight `gamma` (2048 floats/layer)
to minimize Router Top-8 Softmax KL + Expert Output L2 drift between BF16 and Quantized weights.
Runtime cost: ZERO (folded directly into existing pre-MoE RMSNorm FP32 weights in the .halo file).
"""
import torch
import torch.nn.functional as F

def calibrate_layer_pre_moe_norm(
    x_quant: torch.Tensor,      # [N_tok, 2048] FP32 activations arriving at layer l in quantized run
    gamma_orig: torch.Tensor,   # [2048] FP32 pre-MoE RMSNorm weight
    w_router_bf16: torch.Tensor,# [256, 2048] BF16 router weight
    z_ref_bf16: torch.Tensor,   # [N_tok, 256] FP32 reference router logits from BF16 checkpoint
    rms_eps: float = 1e-6,
    steps: int = 250,
    lr: float = 5e-3,
    max_delta: float = 0.025,   # Clamp scale adjustment within ±2.5% to prevent overfitting
) -> torch.Tensor:
    device = x_quant.device
    log_s = torch.zeros(2048, device=device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.AdamW([log_s], lr=lr, weight_decay=1e-2)

    # Precompute normalized x without gamma
    inv_rms = torch.rsqrt(x_quant.pow(2).mean(dim=-1, keepdim=True) + rms_eps)
    x_normed = x_quant * inv_rms
    w_r = w_router_bf16.float()

    # Target top-8 margin-weighted distribution (focuses gradient on near-tied 8th/9th boundary!)
    with torch.no_grad():
        p_ref = F.softmax(z_ref_bf16, dim=-1)
        top9_vals, _ = torch.topk(z_ref_bf16, k=9, dim=-1)
        gap_8_9 = (top9_vals[:, 7] - top9_vals[:, 8]).clamp(min=1e-5)
        # Upweight tokens with thin 8th-to-9th router margins (where linear O(eps) flips occur)
        token_weights = (1.0 / (gap_8_9 + 1e-3))
        token_weights = token_weights / token_weights.mean()

    for _ in range(steps):
        opt.zero_grad()
        s = torch.exp(log_s).clamp(1.0 - max_delta, 1.0 + max_delta)
        x_scaled = x_normed * (gamma_orig * s)
        z_pred = F.linear(x_scaled, w_r)

        log_p_pred = F.log_softmax(z_pred, dim=-1)
        per_tok_kl = F.kl_div(log_p_pred, p_ref, reduction="none").sum(dim=-1)
        loss = (per_tok_kl * token_weights).mean() + 1e-2 * F.mse_loss(z_pred, z_ref_bf16)
        loss.backward()
        opt.step()

    with torch.no_grad():
        s_final = torch.exp(log_s).clamp(1.0 - max_delta, 1.0 + max_delta)
        return (gamma_orig * s_final).detach()
```

Part 4: Execution Sequence (Ordered by Signal-to-Hour on One RTX 4090)

1. Day 1 — Lock the Gate (`Part 1`):
   * Wire `router_project_bf16_bi_kernel` + `router_top8_select_or_replay_kernel` into `src/models/qwen4exp/decode/layer.cpp:292` and confirm sequential per-token GDN state updates during speculative verify (`T <= 8`).
   * Run `route_kld_gate.py --assert-bit-exact` across `T=1`, `T=3`, and `T=8` (`Arm A1`). Gate path and served `--spec 8` path are now 100% bit-identical.
   * Record `B1` (`llama.cpp` BF16 / Q8 same-weights) `.hroute` trace and run Halocline in `RouteMode::REPLAY` (`Arm A3`). You now have a sub-`0.0001` smooth-error microscope completely immune to the `0.0175` routing-flip floor.
2. Day 2 — Zero-VRAM Lossless Layer-2 `PLE` + Exact Verify Head (`Parts 3.1 & 3.2`):
   * Move Layer-2 Engram (`PLE`) to mapped pinned DDR5 in `FP8_E4M3` / `Q8_0` via `ple_gather_pinned_fp8_kernel` on an async stream overlapped with Layers 0–1. Measure `UD-Q8_K_XL` and `UD-IQ4_XS` KLD drop (`H6`).
   * Route `temp > 0` and `T >= 4` verify rounds through the full `sm_89` INT8 Tensor Core head so stochastic `sampling_dist` has zero top-64 truncation.
3. Day 3 — Split-Hadamard `192/64` `FP8_E4M3` (`1,088 B`) + `KVLinC` QSA Cache (`Part 2`):
   * Integrate `QSACellFP8H` and the 4-kernel suite (`qsa_write_kv_fp8h`, `qsa_prep_query_fp8h`, `qsa_sparse_decode_gqa8_splitk`, `qsa_merge_and_ifwht`).
   * Benchmark `tools/depth_kld` at `32K`, `128K`, and `262K` with `RouteMode::REPLAY` and `RouteMode::LIVE`: verify `100%` expert slot residency (`10,240 / 10,240`) in `24 GiB` VRAM with zero rollback to `K8V4`.
4. Day 4 — `VSRAQ` `.halo` Calibration + Block-FP8 Tensor Core Dense Spine + CUDA Graph Capture (`Parts 3.3 & 3.4`):
   * Run `vsraq_pack_calibrate.py` across 512 calibration chunks to fold margin-stabilizing scales into pre-MoE `RMSNorm` weights.
   * Capture the multi-step `MTP` draft + verify forward pass into a single persistent CUDA Graph (enabled by device-side QSA block indexing, device-side MoE expert pointers, and mapped `ple_gather_pinned_fp8_kernel`) to push single-4090 `UD-Q8_K_XL` / `FP8-TC` decode into the 285–370+ tok/s band while holding a lower KLD to BF16 than Basalt’s NVFP4 Blackwell packs.
