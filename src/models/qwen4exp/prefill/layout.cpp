#include "state.hpp"
#include "layout.hpp"
#include "halo/ggml/ggml.h"
#include "halo/models/qwen4exp/prefill/prefill.hpp"
#include "halo/models/qwen4exp/decode/mtp.hpp"
#include "halo/models/qwen4exp/decode/layout.hpp"
#include "halo/models/qwen4exp/kernels/ngram.hpp"
#include "halo/kernels/cpu/expert_layout.hpp"
#include "halo/models/qwen4exp/geometry.hpp"
#include "halo/kernels/cpu/pool.hpp"
#include "halo/models/qwen4exp/kernels/qsa.hpp"
#include "halo/models/qwen4exp/kernels/kv_stream.hpp"
#include "halo/models/qwen4exp/kernels/kv_q4.hpp"
#include "halo/models/qwen4exp/decode/layer.hpp"
#include "halo/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "halo/models/qwen4exp/prefill/gemm.hpp"
#include "halo/models/qwen4exp/prefill/moe_fused.hpp"
#include "halo/models/qwen4exp/prefill/moe_fused_iq.hpp"
#include "halo/prefill/moe_mmq.hpp"
#include "halo/models/qwen4exp/prefill/kernels.hpp"
#include "halo/log.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <memory>

namespace halo::prefill {
using namespace detail;

namespace detail {
int64_t g_stream_all_min = 6144;
int g_ring_depth = kPrefillRingDeep;
double g_pinned_share = 1.0;
// Whether the fused experts' buffers apply: a streamed chunk of a pack the fused kernels cover.
bool fused_ring() {
    if (!fused::enabled()) return false;
    // The fused prompt kernels carry Flash-Next's widths as compile-time constants.  An A3B pack takes the generic
    // MMQ path until the A3B variants exist (docs/qwen4-a3b.md, wave 6).
    if (halo::kernels::active_shape() == halo::kernels::Qwen4Shape::A3B) return false;
    const halo::kernels::cpu::ExpertLayout& lay = halo::kernels::cpu::expert_layout();
    if (!lay.native) return true;
    // EVERY layer: fused_layout() shrinks the MoE buffers to the fused path's needs, so a layer the native kernels do
    // not cover would run MMQ in them at the full chunk and overflow them.  A pack with such a layer keeps MMQ's
    // buffers; its covered layers still take the fused kernels.
    static const bool all = [&lay] {
        for (const auto& f : lay.fmt)
            if (!fused::native_supported(f.gu_type, f.d_type, f.up_type)) return false;
        return !lay.fmt.empty();
    }();
    return all;
}

// The host copy includes the last partial page. Count and carve the same complete pages.
// The staging pool of a streamed session: the requested prefix's pages of one layer (same sequence in init and bytes_needed)
int64_t take_stage(Alloc& o, const core::SessionState& ss, const halo::kernels::QsaShapes& s,
                   halo::kernels::KvHostPools& st, bool& ok, int64_t prefix_cells) {
    const core::QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    if (q0.kv_mode != 1) return 0;
    const int64_t requested = prefix_cells > 0 ? 1 + (prefix_cells - 1) / s.page_size : q0.n_pages;
    if (prefix_cells < 0 || requested > q0.n_pages) ok = false;
    const int64_t pages = std::min(requested, q0.n_pages);
    const size_t rows = (size_t) pages * s.n_head_kv * s.page_size;
    if (q0.kv_q4) {
        st.k_q4 = o.take<uint8_t>(rows * halo::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
        st.v_q4 = o.take<uint8_t>(rows * halo::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_int8) {
        st.k_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.v_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.k_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
        st.v_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
    } else {
        st.k_pool = o.take<uint16_t>(rows * s.head_dim, ok);
        st.v_pool = o.take<uint16_t>(rows * s.head_dim, ok);
    }
    return pages * s.page_size;
}

// Each QSA layer rebuilds the prefix and consumes it on the compute stream. Its pools follow
// the QSA scratch, so GDN and MoE can reuse them. PLE and draft K/V batch by scratch alone.
struct Region { uint8_t* base; uint64_t scratch; int64_t cells; };
static Region take_region(Alloc& o, uint64_t qsa, uint64_t other, const core::SessionState& ss,
                          const halo::kernels::QsaShapes& s, halo::kernels::KvHostPools& stage,
                          bool& ok, int64_t prefix_cells) {
    Alloc b;
    b.count_only = true;
    b.used = qsa;
    stage = {};
    const int64_t cells = take_stage(b, ss, s, stage, ok, prefix_cells);
    const uint64_t scratch = std::max(qsa, other);
    const uint64_t stage_bytes = b.used - qsa;
    auto* base = o.take<uint8_t>(scratch + stage_bytes, ok);
    if (base && cells) {
        b.count_only = false;
        b.base = base;
        b.cap = qsa + stage_bytes;
        b.used = qsa;
        take_stage(b, ss, s, stage, ok, prefix_cells);
    }
    return {base, scratch, cells};
}

halo::kernels::QsaAttnPools pools_of(const halo::kernels::KvHostPools& h, const int32_t* table) {
    halo::kernels::QsaAttnPools p;
    p.k_pool = h.k_pool; p.v_pool = h.v_pool; p.k_q = h.k_q; p.v_q = h.v_q; p.k_scale = h.k_scale; p.v_scale = h.v_scale;
    p.k_q4 = h.k_q4; p.v_q4 = h.v_q4;
    p.page_table = table;
    return p;
}

// THE ATTENTION HALF AND THE MoE HALF SHARE THEIR BUFFERS.  A layer runs its attention (GDN or QSA), writes it back
// into the residual, and only then its MoE, so the three sets of scratch are never live at once: one region the size
// of the largest holds them all.  That is a large part of what a prompt token costs, which is what lets a chunk
// grow (every expert is streamed once per chunk, so a bigger chunk streams fewer bytes per token).  The sizes are
// counted with the same `take` sequence `init` uses; a mismatch makes `init` fail with "do not fit", never overlap.
// the conv input, which the recurrence reuses as its scratch
uint64_t gdn_qkv_bytes(size_t T) { return std::max<uint64_t>((uint64_t) T * C * 4, gdn_work_bytes((int64_t) T)); }
uint64_t gdn_set_bytes(size_t T) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<uint8_t>(gdn_qkv_bytes(T), ok); a.take<float>(T * ZV, ok); a.take<float>(T * 2 * HV, ok); a.take<float>(T * HV, ok);
    a.take<float>(T * HV, ok); a.take<float>(T * C, ok); a.take<float>(T * ZV, ok); a.take<uint16_t>(T * ZV, ok);
    return a.used;
}
// the hyper-connection's rows kept between halves: the mix weights, the bottleneck, the normed residual and its scales
uint64_t hc_set_bytes(size_t T) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * D, ok); a.take<float>(T * LR, ok); a.take<uint16_t>(T * LR, ok);
    a.take<uint16_t>(T * D, ok); a.take<float>(T * HC, ok);
    return a.used;
}
uint64_t qsa_set_bytes(size_t T, int64_t cap, int64_t max_blocks, int64_t sel_batch, int64_t attn_batch,
                       const halo::kernels::QsaShapes& s) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * 512, ok); a.take<float>(T * 512, ok); a.take<float>(T * 2 * QD, ok); a.take<float>(T * QD, ok);
    a.take<float>(T * (size_t) s.idx_dim, ok);
    a.take<float>(T * (size_t) s.idx_n_head * (size_t) s.idx_dim, ok);
    a.take<float>(T * QD, ok); a.take<uint16_t>(T * QD, ok);
    a.take<int32_t>(T * (size_t) cap, ok);
    a.take<float>((size_t) sel_batch * (size_t) max_blocks, ok);
    a.take<float>((size_t) attn_batch * halo::kernels::qsa_decode_attn_scratch_floats(cap, s), ok);
    return a.used;
}
const MmqPlan& mmq_plan() {
    static const MmqPlan plan = [] {
        MmqPlan p;
        const auto& lay = halo::kernels::cpu::expert_layout();
        const bool on = mmq::built();
        const int64_t layers = lay.native ? (int64_t) lay.fmt.size() : lay.n_layers;
        p.layer.assign((size_t) std::max<int64_t>(layers, 0), 0);
        p.fallback = !on || layers <= 0;
        for (int64_t l = 0; on && l < layers; ++l) {
            const int gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42, dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
            const int ut = lay.native ? lay.fmt[(size_t) l].up_type : 42;
            // a tile on every GPU for these shapes (gate+up: 1280 rows, or 640 each when their types differ; down: N
            // rows), else the FP16 path
            if (!mmq::fits(gt, ut == gt ? 2 * FF : FF) || !mmq::fits(ut, FF) || !mmq::fits(dt, N)) {
                // Q6_K experts never take the FP16 path: a build without their MMQ instance refuses the pack
                if (gt == 14 || dt == 14) {
                    halo::log::error("halo", "prefill: layer %lld has Q6_K experts and no MMQ kernel takes them", (long long) l);
                    std::exit(1);
                }
                p.fallback = true;
                continue;
            }
            p.layer[(size_t) l] = 1;
            p.any = true;
            p.gu_max = std::max(p.gu_max, mmq::gu_slot_bytes(gt, ut, FF, N));
            p.d_max = std::max(p.d_max, mmq::matrix_bytes(dt, N, FF));
        }
        return p;
    }();
    return plan;
}
// The scale slots of a group buffer (see MMQ_SCALES)
float* grp_scales(uint8_t* grp_d) { return (float*) (grp_d + MMQ_GROUP * mmq_plan().d_max + MMQ_TAIL); }
// A layout whose chunks run the fused experts (a streamed chunk of stream_all_min() tokens or more).  Its GU, H and Xq hold only the fused path's grouping tables, int8 H and per-token
// int8 activations, and Hq nothing: far less than MMQ's FP32 GU / H and per-slot q8_1 rows, which is what
// lets a bigger chunk or ring fit in the slots the prompt path borrows.  A last chunk below stream_all_min() still runs
// MMQ in the same buffers, so each keeps MMQ's size for stream_all_min() - 1 tokens.  `src`: the layout streams experts
// (Prefill::init got an ExpertSource; without one no chunk takes the streamed walk, so no chunk is fused).
bool fused_layout(size_t T, bool src) {
    return src && fused_ring() && mmq_plan().any && ring_slots(T) > STAGE && (int64_t) T >= stream_all_min();
}
// The MoE buffers MMQ and the fused path share: GU and H in floats, Xq and Hq in bytes.  Without `fused` (the
// default): MMQ's, for T tokens.
struct MoeBufs {
    size_t gu, h, xq, hq;
    // Only A3B rules out fused experts on every layer. Include the MMQ reader's guard in hq.
    bool share() const {
        return halo::kernels::active_shape() == halo::kernels::Qwen4Shape::A3B && FF <= N && hq <= gu * sizeof(float);
    }
};
// Rows of GU and H a group's products hold at once: MMQ indexes them by the layer's absolute row.
size_t group_rows_cap(size_t T) { return T * K; }
MoeBufs moe_bufs(size_t T, int64_t n_expert, bool fused) {
    if (!fused) {
        const size_t gr = group_rows_cap(T);
        return {gr * 2 * FF, gr * FF, mmq::q8_bytes((int64_t) (T * K), N), mmq::q8_bytes((int64_t) (T * K), FF)};
    }
    const size_t ts = (size_t) std::min<int64_t>((int64_t) T, stream_all_min() - 1);   // MMQ's last small chunk
    return {std::max(ts * K * 2 * FF, (fused::group_bytes((int64_t) (T * K), (int) n_expert) + 3) / 4),
            std::max(ts * K * FF, (fused::act_bytes((int64_t) (T * K), FF) + 3) / 4),
            std::max(mmq::q8_bytes((int64_t) (ts * K), N), fused::act_bytes((int64_t) T, N)),
            mmq::q8_bytes((int64_t) (ts * K), FF)};
}
struct MoeBytes { uint64_t physical, draft; };
struct Projections { float *logits, *gate, *up; uint16_t* hidden; };
Projections take_projections(Alloc& a, size_t T, int64_t n_expert, bool& ok) {
    return {a.take<float>(T * n_expert, ok), a.take<float>(T * FF, ok),
            a.take<float>(T * FF, ok), a.take<uint16_t>(T * FF, ok)};
}
MoeBytes moe_set_bytes(size_t T, int64_t n_expert, const MoeBufs& mb) {
    const MmqPlan& mp = mmq_plan();
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * K, ok); a.take<int32_t>(T * K, ok);
    a.take<int32_t>(T * K, ok); a.take<int32_t>(T * K, ok);
    if (mp.fallback) a.take<uint16_t>(T * K * N, ok);
    a.take<float>(mb.gu, ok);
    if (mp.fallback) a.take<uint16_t>(T * K * FF, ok);
    a.take<float>(T * K * N, ok); a.take<float>(T * N, ok); a.take<float>(T, ok);
    if (mp.any) a.take<uint8_t>(mb.xq, ok);
    const uint64_t compact = a.used;
    if (mp.any) {
        a.take<float>(mb.h, ok);
        a.take<uint8_t>(mb.hq, ok);
    }
    const uint64_t physical = mb.share() ? compact : a.used;
    // Keep the unshared count for draft K/V so a smaller allocation cannot repartition a projection.
    return {physical, a.used};
}

// Stream-K fixup reads a full tile of ids even for a shorter expert on the group's launch grid.
// The widest expert gets at most T rows. A tile covers at most 128 rows.
size_t identity_entries(size_t T) { return T * K + T + 128; }

}

bool Prefill::carve(size_t T, void* alloc, int64_t prefix_cells) {
    Impl& m = *impl_;
    Alloc& o = *static_cast<Alloc*>(alloc);
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    bool ok = true;
    m.R = o.take<float>(T * D, ok);
    m.inj = o.take<float>(T * HC, ok);
    m.bo = o.take<float>(T * N, ok);
    // Each half consumes both 16-bit images before it writes bo. PLE finishes before layer 1 mixes.
    static_assert(sizeof(float) == 2 * sizeof(uint16_t));
    m.mixed_bf = reinterpret_cast<uint16_t*>(m.bo);
    m.mixed_h = m.mixed_bf ? m.mixed_bf + T * N : nullptr;
    m.steps_dev = o.take<int32_t>(T * halo::kernels::kStepCount, ok);
    halo::kernels::QsaShapes s = halo::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    m.cap = halo::kernels::qsa_selection_width(halo::kernels::kTopkMaxCells, s);
    m.max_blocks = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    {
        // one region for the attention half's and the MoE half's scratch (see gdn_set_bytes)
        const bool fz = fused_layout(T, m.src != nullptr);
        const MoeBufs mb = moe_bufs(T, m.g->n_expert, fz);
        const MoeBytes moe = moe_set_bytes(T, m.g->n_expert, mb);
        const uint64_t qsa = qsa_set_bytes(T, m.cap, m.max_blocks, m.sel_batch, m.attn_batch, s);
        const uint64_t other = std::max({gdn_set_bytes(T), moe.physical, hc_set_bytes(T)});
        const auto [base, region, cells] = take_region(o, qsa, other, ss, s, m.stage, ok, prefix_cells);
        if (!base || !ok) return false;
        m.region = base;
        m.region_bytes = region;
        m.draft_budget = std::max(region, moe.draft);
        m.stage_cells = cells;
        {
            // the hyper-connection's rows are only live between one half's end and the next half's mix, when the
            // region holds no scratch, and the embedding rows before the first layer's: they sit at its start
            Alloc h;
            h.base = base; h.cap = region; h.owned = &m.owned;
            m.gated = h.take<float>(T * D, ok); m.lo = h.take<float>(T * LR, ok); m.lo16 = h.take<uint16_t>(T * LR, ok);
            m.xn16 = h.take<uint16_t>(T * D, ok); m.grs = h.take<float>(T * HC, ok);
            m.emb = m.gated;
        }
        Alloc a;
        a.base = base; a.cap = region; a.owned = &m.owned;
        m.qkv = (float*) a.take<uint8_t>(gdn_qkv_bytes(T), ok); m.z = a.take<float>(T * ZV, ok); m.ab = a.take<float>(T * 2 * HV, ok);
        m.gate = a.take<float>(T * HV, ok); m.beta = a.take<float>(T * HV, ok); m.hbuf = a.take<float>(T * C, ok);
        m.y = a.take<float>(T * ZV, ok); m.y_h = a.take<uint16_t>(T * ZV, ok);
        Alloc b;
        b.base = base; b.cap = qsa; b.owned = &m.owned;
        m.Kc = b.take<float>(T * 512, ok); m.Vc = b.take<float>(T * 512, ok); m.Qf = b.take<float>(T * 2 * QD, ok);
        m.q = b.take<float>(T * QD, ok); m.idx_raw = b.take<float>(T * (size_t) s.idx_dim, ok);
        m.q_idx = b.take<float>(T * (size_t) s.idx_n_head * (size_t) s.idx_dim, ok);
        m.attn = b.take<float>(T * QD, ok); m.attn_h = b.take<uint16_t>(T * QD, ok);
        m.sel_ids = b.take<int32_t>(T * (size_t) m.cap, ok);
        m.sel_scores = b.take<float>((size_t) m.sel_batch * (size_t) m.max_blocks, ok);
        m.attn_scratch = b.take<float>((size_t) m.attn_batch * halo::kernels::qsa_decode_attn_scratch_floats(m.cap, s), ok);
        Alloc c;
        c.base = base; c.cap = region; c.owned = &m.owned;
        m.w = c.take<float>(T * K, ok); m.ids = c.take<int32_t>(T * K, ok);
        m.slot_dev = c.take<int32_t>(T * K, ok); m.src_dev = c.take<int32_t>(T * K, ok);
        const MmqPlan& mp = mmq_plan();
        m.Xs = mp.fallback ? c.take<uint16_t>(T * K * N, ok) : nullptr;
        m.GU = c.take<float>(mb.gu, ok);
        m.Hh = mp.fallback ? c.take<uint16_t>(T * K * FF, ok) : nullptr;
        m.Dm = c.take<float>(T * K * N, ok);
        if (!m.Dm || K < 1) return false;
        // Only the FFN writes the FP32 mix. Quantization and any CPU download finish before
        // the expert outputs overwrite it. Use the tail to clear the live hyper-connection rows.
        m.mixed = m.Dm + T * (K - 1) * N;
        if (reinterpret_cast<uint8_t*>(m.mixed) < base + h.used) return false;
        // Routing and the shared expert finish on m.cs before routed outputs start. Pack their
        // projections in the front T * (K - 1) rows of Dm and leave the last T rows free.
        Alloc early;
        early.base = reinterpret_cast<uint8_t*>(m.Dm);
        early.cap = T * (K - 1) * N * sizeof(float);
        const auto p = take_projections(early, T, g.n_expert, ok);
        m.logits = p.logits; m.sgate = p.gate; m.sup = p.up; m.sh_h = p.hidden;
        m.shared = c.take<float>(T * N, ok); m.sg = c.take<float>(T, ok);
        if (mp.any) {
            m.Xq = c.take<uint8_t>(mb.xq, ok);
            if (mb.share()) {
                m.H = nullptr;
                m.Hq = m.GU;
            } else {
                m.H = c.take<float>(mb.h, ok);
                m.Hq = c.take<uint8_t>(mb.hq, ok);
            }
        }
        if (c.used != moe.physical) return false;
        if (base == nullptr) ok = false;
    }
    for (int i = 0; i < DQ; ++i) { m.dq_gu[i] = o.take<uint16_t>(2 * FF * N, ok); m.dq_d[i] = o.take<uint16_t>(N * FF, ok); }
    if (mmq_plan().any) {
        m.ids_identity = o.take<int32_t>(identity_entries(T), ok);
        m.bounds_dev = o.take<int32_t>((size_t) (2 * (m.g->n_expert + m.g->n_expert / MMQ_GROUP + 2)), ok);
        // (written at every run's start, not here: when serving, these are live expert-cache slots until a request
        // lends them - a write now would corrupt a resident expert)
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
    }
    m.ring = ring_slots(T);
    for (int i = 0; i < m.ring; ++i) {
        m.stage_dev[i] = o.take<uint8_t>((size_t) MAXBLOB(), ok);
        m.stage_live[i] = false;                        // a new buffer: nothing of an earlier layout to wait for
        m.used_of[i] = i;
    }
    // On the compute stream, PLE runs after layer 0 consumes bo and before layer 1 writes it.
    // Only the per-token path needs a normalized row. Batched PLE uses the region directly.
    m.ple_emb = m.bo;
    m.ple_norm = m.gated;
    m.T = (int64_t) T;
    return ok;
}

bool Prefill::stage_covers(int64_t pos0, int64_t n) const {
    return pos0 >= 0 && n >= 0 && (impl_->stage_cells == 0 || n <= impl_->stage_cells - pos0);
}

bool Prefill::relayout(int64_t chunk, int64_t prefix_cells, void* borrow, uint64_t borrow_bytes, std::string& err) {
    Impl& m = *impl_;
    if (!m.borrowed || borrow == nullptr || chunk <= 0 || chunk > m.T_max) {
        err = "prefill: relayout needs borrowed buffers and a chunk of at most " + std::to_string(m.T_max);
        return false;
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess || cudaStreamSynchronize(m.copy) != cudaSuccess) {
        err = "prefill: relayout: the stream failed";
        return false;
    }
    bool ok = true;
    Alloc o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.owned = &m.owned;
    const int64_t elems = gemm_scratch_elems(*m.g);
    m.weights = take_weights(o, elems, mmq_plan(), ok);
    void* ws = o.take<uint8_t>(GEMM_WS, ok);
    if (ok) m.gemm.rebind(m.weights.dense, elems, ws, GEMM_WS);
    if (!ok || !carve((size_t) chunk, &o, prefix_cells)) {
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit";
        return false;
    }
    return true;
}

int64_t Prefill::chunk() const { return impl_->T; }

void Prefill::set_pinned_share(double share) { g_pinned_share = share; }
void Prefill::set_stream_all_min(int64_t tokens) { g_stream_all_min = tokens; }
void Prefill::set_cpu_pool(kernels::cpu::ExpertPool* pool) { cpu_pool_ = pool; }
void Prefill::set_cpu_share(double share) { impl_->cpu_share_now = std::max(0.0, std::min(share, 1.0)); }
void Prefill::set_ring_depth(int slots) { g_ring_depth = std::max(STAGE + 1, std::min(slots, kPrefillRingDeep)); }
int Prefill::ring_depth() const { return impl_->ring; }
double Prefill::pinned_share() { return g_pinned_share; }

uint64_t Prefill::bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                               int64_t prefix_cells) {
    set_dims(g);
    // the same allocation sequence as `init`, counted
    const size_t T = (size_t) chunk;
    bool ok = true;
    Alloc o;
    o.count_only = true;
    take_weights(o, gemm_scratch_elems(g), mmq_plan(), ok);
    o.take<uint8_t>(GEMM_WS, ok);
    auto f = [&](size_t n) { o.take<float>(n, ok); };
    // `carve`'s order, buffer for buffer: R, inj, bo (mixed_bf and mixed_h alias bo; the FP32 mix is in Dm's
    // tail; the hyper-connection rows live in the region).
    f(T * D);
    f(T * HC); f(T * N);
    o.take<int32_t>(T * halo::kernels::kStepCount, ok);
    halo::kernels::QsaShapes s = halo::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    const int64_t cap = halo::kernels::qsa_selection_width(halo::kernels::kTopkMaxCells, s);
    const int64_t max_blocks = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    // A fused pack always reaches Prefill with an ExpertSource: sources.cpp fails when no source opens and both
    // callers pass the non-null srcp, so carve uses the streamed fused layout priced here.
    const MoeBufs mb = moe_bufs(T, g.n_expert, fused_layout(T, true));
    const uint64_t qsa = qsa_set_bytes(T, cap, max_blocks, 256, 32, s);
    const uint64_t other = std::max({gdn_set_bytes(T), moe_set_bytes(T, g.n_expert, mb).physical, hc_set_bytes(T)});
    halo::kernels::KvHostPools stage;
    take_region(o, qsa, other, ss, s, stage, ok, prefix_cells);
    for (int i = 0; i < DQ; ++i) { o.take<uint16_t>(2 * FF * N, ok); o.take<uint16_t>(N * FF, ok); }
    if (mmq_plan().any) {
        o.take<int32_t>(identity_entries(T), ok);
        o.take<int32_t>((size_t) (2 * (g.n_expert + g.n_expert / MMQ_GROUP + 2)), ok);
    }
    for (int i = 0; i < ring_slots(T); ++i) o.take<uint8_t>((size_t) MAXBLOB(), ok);
    return o.used;   // Alloc::take includes each buffer's padding and alignment.
}

bool Prefill::layout_fits(const core::ModelGeometry& g, core::SessionState& ss, int64_t chunk, bool with_source,
                          uint64_t* used, uint64_t* capacity, int64_t prefix_cells) {
    set_dims(g);
    Prefill p;
    Impl& m = *p.impl_;
    m.g = &g;
    m.ss = &ss;
    m.src = with_source ? reinterpret_cast<core::ExpertSource*>(alignof(std::max_align_t)) : nullptr;   // only tested for null
    const uint64_t cap = bytes_needed(g, ss, chunk, prefix_cells);
    bool ok = true;
    Alloc o;
    o.base = reinterpret_cast<uint8_t*>(uint64_t{1} << 20);   // never dereferenced
    o.cap = cap;
    o.owned = &m.owned;
    const MmqPlan& mp = mmq_plan();
    m.weights = take_weights(o, gemm_scratch_elems(g), mp, ok);
    auto* ws = o.take<uint8_t>(GEMM_WS, ok);
    if (mp.any) {
        ok = ok && m.weights.gu == reinterpret_cast<uint8_t*>(m.weights.dense) &&
             m.weights.down >= m.weights.gu + MMQ_GROUP * mp.gu_max + MMQ_TAIL &&
             m.weights.down + MMQ_GROUP * mp.d_max + MMQ_TAIL + MMQ_SCALES <= ws;
    }
    ok = p.carve((size_t) chunk, &o, prefix_cells) && ok;
    if (m.stage_cells > 0) {
        const int64_t last = m.stage_cells - 1;
        ok = ok && p.stage_covers(0, prefix_cells) && p.stage_covers(last, 1) && !p.stage_covers(last, 2);
    }
    ok = ok && m.ple_emb == m.bo && m.ple_norm == m.gated && halo::kernels::ple_hc_dim() <= D;
    ok = ok && m.mixed_bf == reinterpret_cast<uint16_t*>(m.bo) && m.mixed_h == m.mixed_bf + chunk * N;
    ok = ok && m.mixed + chunk * N == m.Dm + chunk * K * N;
    ok = ok && m.logits == m.Dm && m.sgate >= m.logits + chunk * g.n_expert && m.sup >= m.sgate + chunk * FF &&
         m.sh_h >= reinterpret_cast<uint16_t*>(m.sup + chunk * FF) &&
         m.sh_h + chunk * FF <= reinterpret_cast<uint16_t*>(m.Dm + chunk * (K - 1) * N) &&
         m.shared >= m.Dm + chunk * K * N && m.sg >= m.shared + chunk * N;
    if (mmq_plan().any && halo::kernels::active_shape() == halo::kernels::Qwen4Shape::A3B) {
        ok = ok && !m.H && m.Hq == m.GU && m.draft_budget >= m.region_bytes;
    }
    if (used) *used = o.used;
    if (capacity) *capacity = cap;
    return ok && o.used <= cap;
}

int64_t Prefill::ring_slots_for(int64_t chunk) { return ring_slots((size_t) chunk); }

}  // namespace halo::prefill
