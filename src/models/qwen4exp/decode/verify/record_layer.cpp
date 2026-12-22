#include "common.hpp"
#include "record.hpp"
#include "expert_plan.hpp"
#include "halo/core/load_progress.hpp"
#include "halo/models/qwen4exp/decode/verify.hpp"
#include "halo/models/qwen4exp/decode/native_head.hpp"
#include "halo/kernels/iq_kernels.hpp"
#include "halo/kernels/cpu/expert_layout.hpp"
#include "halo/models/qwen4exp/geometry.hpp"
#include "halo/kernels/bf16_gemv.hpp"
#include "halo/models/qwen4exp/kernels/native_router.hpp"
#include "halo/kernels/elementwise.hpp"
#include "halo/models/qwen4exp/kernels/fused_gr.hpp"
#include "halo/models/qwen4exp/kernels/mid_chain.hpp"
#include "halo/models/qwen4exp/kernels/hc_read_ada.hpp"
#include "halo/models/qwen4exp/kernels/cvec.hpp"
#include "halo/kernels/gdn_window.hpp"
#include "halo/models/qwen4exp/kernels/dense_tc.hpp"
#include "halo/models/qwen4exp/kernels/gr.hpp"
#include "halo/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "halo/kernels/native_mmvq.hpp"
#include "halo/kernels/pdl.hpp"
#include "halo/models/qwen4exp/kernels/ple.hpp"
#include "halo/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "halo/kernels/quantize_act.hpp"
#include "halo/models/qwen4exp/kernels/shared_expert.hpp"
#include "halo/models/qwen4exp/kernels/verify_kernels.hpp"
#include "halo/models/qwen4exp/kernels/dec_moe.hpp"
#include <algorithm>
#include <exception>
#include <string>

namespace halo::core {
using namespace verify_detail;

// pre(l, group): up to the ring
bool Verifier::WindowRecorder::pre(int64_t l) {
    using namespace halo::kernels;
    const int n = T;
    stamp(l, 0);
    const LayerView v(wt, l);
    const char* pfx[2] = {"hc_attn_", "hc_ffn_"};
    const WeightRef *wn[2], *wd[2], *wu[2], *wi[2];
    for (int h = 0; h < 2; ++h) {
        wn[h] = need(v, (std::string(pfx[h]) + "norm.weight").c_str(), err);
        wd[h] = need(v, (std::string(pfx[h]) + "down.weight").c_str(), err);
        wu[h] = need(v, (std::string(pfx[h]) + "up.weight").c_str(), err);
        wi[h] = need(v, (std::string(pfx[h]) + "inject.weight").c_str(), err);
        if (!wn[h] || !wd[h] || !wu[h] || !wi[h]) return false;
    }
    // the previous layer's FFN write, folded into this layer's first read (a control vector after it has
    // already applied it)
    bool pending = l > 0 && !cvec().covers(l - 1);
    if (l == 1 && ple_on) {
        if (!ple_side) {
            if (v_.ar_on() || dm) wait_flag_ge(v_.m_flag_, 1, cs);
            copy_from_mapped(v_.ple_, v_.m_ple_, (int64_t) T * N, cs);
        }
        // the rows' write, post-ops, history advance and snapshots in two launches, the value projection on the side
        // stream beside the key's
        cudaStream_t pside = v_.sh_hi_ != nullptr ? v_.sh_hi_ : v_.sh_cs_;
        const bool ple_fork = pside != nullptr && v_.ev_fork_ != nullptr && v_.ev_join_ != nullptr;
        if (ple_side) {
            cudaStreamWaitEvent(cs, v_.ev_ple_join_, 0);
            ple_open = false;
        } else {
            try {
                if (ple_fork) {
                    cudaEventRecord(v_.ev_fork_, cs);
                    cudaStreamWaitEvent(pside, v_.ev_fork_, 0);
                    bf16_gemv_fp32_mmvf_multi(v_.ple_, N, ss.ple.w.value_bf16,
                                              v_.z_, N, N, N, n, pside);
                    cudaEventRecord(v_.ev_join_, pside);
                }
                ple_key_rows(v_.ple_, n, ss.ple.w, v_.xn_, v_.ple_q8_, cs);
                if (ple_fork) cudaStreamWaitEvent(cs, v_.ev_join_, 0);
                else bf16_gemv_fp32_mmvf_multi(v_.ple_, N, ss.ple.w.value_bf16,
                                               v_.z_, N, N, N, n, cs);
            } catch (const std::exception& e) {
                err = std::string("verify PLE multi: ") + e.what();
                return false;
            }
        }
        PleWindowArgs pa;
        pa.R = Rt(0); pa.block_out = v_.bo_; pa.inject = v_.inj2_;
        pa.key = ple_side ? v_.ple_key_ : v_.xn_;
        pa.value = ple_side ? v_.ple_val_ : v_.z_;
        pa.history = v_.batch_rec_ ? v_.ple_work_ : ss.ple.hist; pa.segs = v_.batch_rec_ ? v_.segb_ : nullptr;
        pa.hist_snap = v_.hist_snap_; pa.scratch = v_.ple_win_; pa.T = n;
        try {
            native_ple_window(pa, ss.ple.w, cs);
        } catch (const std::exception& e) {
            err = std::string("verify PLE window: ") + e.what();
            return false;
        }
        pending = false;
    }
    auto gr_read_group = [&](int half, bool apply, float* inj_prev, float* inj_out) {
        FusedGrArgs fa[kFusedGrMaxT];
        for (int t = 0; t < T; ++t) {
            FusedGrArgs& a = fa[t];
            a.R = Rt(t); a.R_out = Rt(t); a.apply = apply;
            a.bo_prev = v_.bo_ + t * N; a.inj_prev = inj_prev + t * HC;
            a.w_norm = (const float*) wn[half]->data; a.w_down = (const uint16_t*) wd[half]->data;
            a.w_up = (const uint16_t*) wu[half]->data; a.w_inject = (const uint16_t*) wi[half]->data;
            a.eps = EPS; a.lo = v_.lo_ + t * g.hc_lr; a.rs = v_.rs_ + t * HC;
            a.inject_out = inj_out + t * HC; a.mixed = v_.mixed_ + t * N;
        }
        // compute capability 8.9: one persistent kernel with these bits; it needs every SM, so no side branch beside it
        if (!v_.prof_on_ && !v_.batch_rec_ && !ple_open && !lz_open && hc_read_ada_supported(fa, n)) {
            if (l2a_open) {
                cudaStreamWaitEvent(cs, v_.l2a_join_, 0);
                l2a_open = false;
            }
            hc_read_ada(fa, n, cs);
            return;
        }
        fused_gr_read_multi(fa, n, v_.xn_, cs, v_.prof_on_ ? v_.prof_ : nullptr,
                            (int) (l * kProfPer + (half == 0 ? 27 : 30)));
    };
    // the hc read writes no q8_1 rows on sm_89 (only the removed sm_120 read did)
    constexpr bool read_q8 = false;
    const WeightRef* w_router = v.get("ffn_gate_inp.weight");
    const bool router_multi = w_router != nullptr && NE == 512 && K == 10;
    {
        PdlScope ps(pdl, true);
        gr_read_group(0, pending, v_.inj2_, v_.inj_);
    }
    stamp(l, 1);
    if (lazy_layer(l)) {   // the layer's commit, forked in the previous post
        cudaStreamWaitEvent(cs, v_.lz_join_, 0);
        lz_open = false;
    }
    float* xm = v_.mixed_;
    try {
        if (!is_qsa_layer(g, l)) {
            if (!gdn(l, v, read_q8)) return false;
        } else {
            if (!qsa(l, v, read_q8)) return false;
        }
    } catch (const std::exception& e) {
        err = "verify layer " + std::to_string(l) + ": " + e.what();
        return false;
    }
    if (ple_side && l == 0 && !ple_fork()) return false;   // after layer 0's middle: no mid chain before layer 1's join
    stamp(l, 16);
    bool routed = false;   // the fused read ran the router too
    const bool sh_fork = !v_.prof_on_ && v_.sh_cs_ != nullptr && v_.ev_fork_ != nullptr &&
                         v_.ev_join_ != nullptr;
    cudaStream_t sh_stream = sh_fork ? (v_.sh_hi_ != nullptr ? v_.sh_hi_ : v_.sh_cs_) : cs;
    // the ring on its own stream, forked after the router, joined where the side branch is
    const bool pk_ring = dm && sh_fork && sh_stream == v_.sh_hi_ && v_.ring_hi_ != nullptr;
    ring_fork = pk_ring;
    // the glue ring and the shared expert's read-side rows came only from the removed sm_120 read
    glue_on = false;
    sh_read = false;
    {
        PdlScope ps(pdl);   // after the out projection's kernel
        gr_read_group(1, true, v_.inj_, v_.inj2_);
    }
    // no routed experts: the layer's FFN is one SwiGLU on the half-1 read's rows, written into bo_; no router or ring
    if (NE == 0) return dense_ffn(l, v, xm);
    if (sh_fork) {
        cudaEventRecord(v_.ev_fork_, cs);
        cudaStreamWaitEvent(sh_stream, v_.ev_fork_, 0);
        if (sh_read) cudaStreamWaitEvent(v_.sh_hi2_, v_.ev_fork_, 0);
    }
    // the window's rows routed in 2 launches (one router GEMV reading the weight once, one top-10) instead of 2
    // per token; every row's arithmetic is the single-token call's
    if (routed) {
    } else if (router_multi) {
        try {
            PdlScope ps(pdl);   // after the hc read's last kernel (the fork adds no node on this stream)
            bf16_gemv_fp32_mmvf_multi(v_.mixed_, N, (const uint16_t*) w_router->data, v_.logits_, NE, N,
                                      NE, n, cs);
            native_router_top10_multi(v_.logits_, v_.ids_, v_.w_, n, cs);
        } catch (const std::exception& e) { err = "verify router: " + std::string(e.what()); return false; }
    } else
    for (int t = 0; t < T; ++t) {
        MoEBuffers mb = ss.moe;
        mb.logits = v_.logits_ + t * NE; mb.ids = v_.ids_ + t * K; mb.weights = v_.w_ + t * K;
        if (!moe_route(wt, g, l, K, mb, v_.mixed_ + t * N, cs, err, nullptr)) return false;
    }
    if (dm && (v_.route_prior_ > 0.0f || v_.route_tail_skip_ > 0) && n * (int) K <= kDmCap) {   // opt-in routing changes
        ResidentTabs held;
        held.add(v_.dm_->res0 + l * g.n_expert);
        PdlScope pt(false);
        try {
            if (v_.route_prior_ > 0.0f && NE == 512 && K == 10)   // the selection again, biased toward the held experts
                route_prior_top10(v_.logits_, held, v_.route_prior_, v_.ids_, v_.w_, n, v_.dm_->route_counts, cs);
        } catch (const std::exception& e) { err = "verify route-prior: " + std::string(e.what()); return false; }
        if (v_.route_tail_skip_ > 0)   // then drop the tail experts no GPU holds
            route_tail_skip(v_.ids_, v_.w_, held, n * (int) K, (int) K, v_.route_tail_skip_, (int) g.n_expert,
                            v_.dm_->route_counts, cs);
    }
    if (dm) {   // the tiers, CUDA0's plan, the q8_1 rows and the rings in one launch
        DmRouteArgs ra;
        ra.ids = v_.ids_; ra.x = xm; ra.n_tok = n; ra.k = (int) K; ra.n_embd = (int) N;
        ra.n_expert = (int) g.n_expert; ra.layer = (int) l;
        ra.res0 = v_.dm_->res0 + l * g.n_expert;
        ra.cache_base = v_.hits_.cache_base; ra.slot_off = v_.dm_->slot_off; ra.blob = (long long) v_.hits_.blob;
        ra.plan = v_.dm_->plan; ra.xq = v_.nat_xq_;
        const int64_t r = l - v_.lb_;
        ra.ring_m = v_.dm_->m_ring + r; ra.x_m = v_.dm_->m_x + (size_t) r * v_.dm_->x_stride;
        ra.xq_m = v_.dm_->m_xq + (size_t) r * v_.dm_->xq_stride;
        ra.host_seq_m = v_.m_seq_;
        ra.ring = (uint32_t) (r + 1); ra.ctr = v_.dm_->ctr;
        ra.stats = v_.dm_->wstat;
        ra.rows = v_.dm_->warm != nullptr;
        if (v_.dm_->stage_src != nullptr && v_.batch_rec_) {   // batch windows: many rows, many misses
            ra.stage_src = v_.dm_->stage_src + l * g.n_expert;
            ra.stage_k = v_.dm_->stage_k;
        }
        PdlScope pr(false);   // after the router's kernel: a plain launch
        if (pk_ring) {   // the ring beside, CUDA0's plan and rows here
            cudaEventRecord(v_.ev_ring_, cs);
            cudaStreamWaitEvent(v_.ring_hi_, v_.ev_ring_, 0);
            DmRouteArgs rp = ra;
            rp.mode = 2; rp.xq_pub = v_.dm_->xq_pub; rp.kinds = glue_on;
            {
                PdlScope pp(false);
                dec_moe_route(rp, v_.ring_hi_);
            }
            cudaEventRecord(v_.ev_ring_join_, v_.ring_hi_);
            ra.mode = 1;
        }
        if (!glue_on) dec_moe_route(ra, cs);
        if (ra.stage_src != nullptr) {   // the staged share's copy, beside the ring and CUDA0's own experts
            cudaEventRecord(v_.dm_->st_fork, cs);
            cudaStreamWaitEvent(v_.dm_->st_s, v_.dm_->st_fork, 0);
            PdlScope pst(false);
            dec_moe_stage(ra, v_.staging_, v_.dm_->stage_stride,
                          (int64_t) halo::kernels::cpu::expert_layout().blob_bytes(l), v_.dm_->stage_blocks, v_.dm_->st_s);
            cudaEventRecord(v_.dm_->st_join, v_.dm_->st_s);
        }
    } else if (v_.ar_on()) {
        resident_plan(v_.ids_, n * (int) K, (int) K, v_.hits_.d_res + l * g.n_expert, (int) g.n_expert,
                      v_.hits_.cache_base, v_.slot_off_d_, (long long) v_.hits_.blob,
                      v_.plan_, (long long) v_.max_t_ * K, nullptr, 0, cs,
                      v_.m_plan_err_);
    } else {
        if (v_.device_plan_)   // every routed expert resident: this group's plan without the host
            resident_plan(v_.ids_, n * (int) K, (int) K, v_.hits_.d_res + l * g.n_expert, (int) g.n_expert,
                          v_.hits_.cache_base, v_.slot_off_d_, (long long) v_.hits_.blob,
                          v_.plan_, (long long) v_.max_t_ * K, v_.skip_,
                          (uint32_t) (l - v_.lb_ + 1), cs);
        const int32_t* layer_res = v_.hits_.d_res != nullptr ? (v_.hits_.d_res + l * g.n_expert) : nullptr;
        doorbell_publish_res(xm, v_.ids_, layer_res, (int) g.n_expert, (int64_t) n * N, (int64_t) n * K,
                             v_.m_x_, v_.m_ids_, v_.m_seq_, cs);
    }
    stamp(l, 17);
    {
        const WeightRef *wgi = need(v, "ffn_gate_inp_shexp.weight", err), *wsg = need(v, "ffn_gate_shexp.weight", err),
                        *wsu = need(v, "ffn_up_shexp.weight", err), *wsd = need(v, "ffn_down_shexp.weight", err);
        if (!wgi || !wsg || !wsu || !wsd) return false;
        if (!native_of(wsg, v.name("ffn_gate_shexp.weight"), err) || !native_of(wsu, v.name("ffn_up_shexp.weight"), err) ||
            !native_of(wsd, v.name("ffn_down_shexp.weight"), err))
            return false;
        NativeSharedWeights nsw;
        nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
        nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
        nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
        nsw.q8_1 = sh_fork ? v_.sh_xq_ : v_.xq_;
        {
        try {
            PdlScope psh(false);   // the side chain's kernels follow each other
            if (sh_read)
                shared_expert_multi_rows(n, nsw, v_.sh_gate_, v_.sh_up_, v_.shared_, N, g.n_ff, sh_stream, v_.sh_hi2_,
                                         v_.ev_sh2_);
            else
                shared_expert_multi(n, xm, nsw, (const uint16_t*) wgi->data, v_.sh_gate_,
                                    v_.sh_up_, v_.sh_g_, v_.shared_, N, g.n_ff, sh_stream);
        } catch (const std::exception& e) {
            err = std::string("verify shared expert: ") + e.what();
            return false;
        }
        if (sh_fork) cudaEventRecord(v_.ev_join_, sh_stream);
        }
    }
    if (dm) {}   // the route kernel wrote nat_xq_
    else if (halo::kernels::cpu::expert_layout().native)
        quantize_q8_1_rows(xm, n, N, v_.nat_xq_, cs);
    else
        quantize_q8_0_scaled(xm, v_.hit_xq_, v_.hit_xs_, (int64_t) n * N, cs);
    stamp(l, 18);
    return true;
}

// A dense layer's FFN (the 27B: ffn_gate, ffn_up, ffn_down at n_ff): the shared expert's projections without its
// scalar gate, the window's rows at once, written straight into the block output the MoE combine would write.  No
// router, no ring and no expert stream; the window runs the zero-doorbell graph (Verifier::init).
bool Verifier::WindowRecorder::dense_ffn(int64_t l, const LayerView& v, const float* xm) {
    using namespace halo::kernels;
    const WeightRef *wg = need(v, "ffn_gate.weight", err), *wu = need(v, "ffn_up.weight", err),
                    *wd = need(v, "ffn_down.weight", err);
    if (!wg || !wu || !wd) return false;
    if (!native_of(wg, v.name("ffn_gate.weight"), err) || !native_of(wu, v.name("ffn_up.weight"), err) ||
        !native_of(wd, v.name("ffn_down.weight"), err))
        return false;
    NativeSharedWeights nw;
    nw.gate_type = wg->native_type; nw.gate_data = wg->native_data;
    nw.up_type = wu->native_type; nw.up_data = wu->native_data;
    nw.down_type = wd->native_type; nw.down_data = wd->native_data;
    nw.q8_1 = v_.xq_;   // n_tok columns of max(n_embd, n_ff) (Verifier::init)
    try {
        PdlScope ps(false);
        shared_expert_multi(T, xm, nw, nullptr, v_.sh_gate_, v_.sh_up_, v_.sh_g_, v_.bo_, N, g.n_ff, cs);
    } catch (const std::exception& e) {
        err = "verify dense FFN, layer " + std::to_string(l) + ": " + e.what();
        return false;
    }
    stamp(l, 18);
    return true;
}

}  // namespace halo::core
