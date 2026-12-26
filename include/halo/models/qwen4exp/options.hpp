// halo/models/qwen4exp/options.hpp - Flash-Next's flags on top of the common ones.
#pragma once

#include "halo/models/qwen4exp/shared_names.hpp"
#include "halo/program/options.hpp"

namespace halo::models::qwen4exp {

struct Options : CommonOptions {
    /// How the n-gram table is read.  Direct (default) = unbuffered SSD reads, table never in RAM.
    std::string ple_io = "direct";
    int64_t ple_row_cache = 1 << 20;   ///< bounded row cache (rows of 90 B); 0 disables
    int ple_inflight = 256;   // the prompt path reads a chunk's rows at once, so the SSD stays busy
    double ple_delay_us = 0;           ///< fault injection: every row read completes no earlier than this
    std::string dump_residual;
    /// The head input, `bb.mixed`.  It exists so the head can be SPLIT: steps 1-4 (the per-stream norm, the two
    /// bf16 projections and the stream mean) recompute cheaply in Python, and only the large GEMV does not.
    std::string dump_mixed;
    /// The routing trace: one record per layer per position: `int32 layer, int32 k, k int32 ids, k float weights`.  It is
    /// what a hit-rate curve for a candidate VRAM expert cache is computed from, and it needs no new kernels - the
    /// doorbell already publishes exactly this much to pinned memory.
    std::string dump_routing;
    /// Per-stage CUDA-event timings inside the layer halves.  `--no-capture` only: an event recorded inside a
    /// stream capture is silently dropped, so the captured path cannot carry this.
    bool stage_timing = false;
    /// Launch the 48 captured `pre` graphs back to back with no host work between them and report the pure GPU
    /// time per token.  This is the only measurement that separates host-bound from GPU-bound, because the
    /// stage events include every gap where the GPU waited for the host.
    bool graph_only = false;
    bool gpu_only_full = false;   ///< pre + post + head, the true per-token GPU floor
    std::string shared_expert_arena; ///< optional file backing for the resident arena shared by processes
    /// Capture each layer as THREE graphs and time them from outside the capture, which is the only
    /// valid way to get a per-stage table on the real graph.  Prints and exits; it is a measurement, not a run.
    bool gpu_stages = false;
    bool stats = false;
    /// Validation: batch only positions [0, P) and run the rest of the prompt through the token path (teacher-forced),
    /// so the logits of positions >= P - which depend on the batched state - can be scored against the oracle at many
    /// positions.  0 = the whole prompt but the last position.
    int64_t prefill_until = 0;
    /// After every processed position, append the residual after the last layer (hc x n_embd floats, the MTP draft
    /// head's input) to this file.  Token path only.
    std::string dump_final_r;
    /// --relaxed-drafting [P]: under sampling, a draft the target gives probability >= P is kept even when the target's
    /// own draw differs (0 = exact; the flag alone = kRelaxedDraftingDefault).  This changes the output distribution:
    /// docs/precision/qwen38-flash-next.md#relaxed-drafting.  Solo decode only; a request's relax=P key overrides it.
    float relaxed_drafting = 0.0f;
    /// --bf16-tc: BF16 projections on tensor cores with BF16-rounded activations (lossy; default the fp32 MMVF product)
    bool bf16_tc = false;
    /// --route-tail-skip [R]: in a decode window an expert no GPU holds is neither copied nor computed when every
    /// entry of the window that names it ranks R or lower by router weight (0 = off; the flag alone =
    /// kRouteTailSkipDefault).  The others keep their router weights.  This changes the output:
    /// docs/precision/qwen38-flash-next.md#lossy-routing-flags.
    int route_tail_skip = 0;
    /// --route-prior [LAMBDA]: a decode window picks its top-10 as if every expert a GPU holds had LAMBDA added to its
    /// router logit; the weights stay the router's own (0 = off; the flag alone = kRoutePriorDefault). This changes
    /// the output:
    /// docs/precision/qwen38-flash-next.md#lossy-routing-flags.
    float route_prior = 0.0f;
    /// Never relaxed: the added tokens (control and tool tags, ids from relax_special_from on) and every token
    /// between the tool-call tags, so tool calls are sampled exactly.
    int64_t relax_special_from = 248044;
    int64_t relax_call_open = 248058, relax_call_close = 248059;
    int spec_corrupt = 0;         // --spec-corrupt N > 0 replaces every Nth draft with a wrong token
    /// Names the model's draft layer when it has one (the file); empty means no drafter.
    std::string mtp;
    /// The share (0..1) of each layer's distinct missed experts the GPU reads over PCIe from the pinned arena while the
    /// CPU computes the rest (host-planned verify windows).  Set from the startup link probe.
    double pcie_frac = -1.0;
    /// The startup probe's host-to-device bandwidth and the host RAM read rate, in GB/s.  The batch window's staged
    /// share uses both; 0 when the probe failed.
    double pcie_gbps = -1.0;
    double ram_gbps = -1.0;
    /// Every `adapt_every` rounds, swap up to `adapt_swaps` of the most-routed missing experts into the VRAM tier in
    /// place of the least-routed resident ones (decayed counts).  0 = static residency.
    int adapt_every = 4;
    bool adapt_every_given = false;   // --adapt-every on the command line
    float adapt_decay = 0.7f;   ///< the usage counts are multiplied by this after each adaptation (--adapt-decay)
    bool adapt_decay_set = false;
    /// The most experts one adaptive round swaps into the main card's tier; a saturated pipeline (see `kSatBoost`) may
    /// swap `kSatBoost` times as many.
    int adapt_swaps = 96;
};

}  // namespace halo::models::qwen4exp
