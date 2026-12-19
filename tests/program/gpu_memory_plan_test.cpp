// tests/program/gpu_memory_plan_test.cpp - --gpu-plan's memory section against the planners' own figures (CPU, no GPU).
//
// Two profiles, the ones --gpu-plan prints:
//   1. dense (Qwen3.8-27B geometry): the session bytes and the shared scratch are the dense planner's own
//      (dense::session_bytes, dense::shared_bytes); the printed JSON carries the same numbers, the total, and fits
//      beside the free figure.  A free figure too small flips the verdict to "no" with the shortfall.
//   2. sparse with an expert cache (Flash-Next): the KV, state and cache bytes are the sparse planner's own
//      (plan.hpp's make_plan: kv_bytes, state_bytes, cache_bytes, cache_slots); the printed JSON matches them, the
//      total adds them with the weights, the scratch and the capture margin, and fits is read against free VRAM.
//   3. no free figure: the plan says so ("no", free VRAM is unknown).  A sparse plan with no expert slot is "no".
#include "halo/program/memory_plan.hpp"

#include "halo/dense/model.hpp"
#include "halo/models/qwen4exp/plan/plan.hpp"

#include <cctype>
#include <cstdio>
#include <string>

namespace p = halo::program;
namespace d = halo::dense;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// The number after `"key":` in the printed JSON (first match), or UINT64_MAX when absent.
uint64_t json_num(const std::string& s, const std::string& key) {
    const std::string pat = "\"" + key + "\":";
    size_t at = s.find(pat);
    if (at == std::string::npos) return UINT64_MAX;
    at += pat.size();
    if (s.compare(at, 9, "{\"bytes\":") == 0) at += 9;   // expert_cache's first member
    if (at >= s.size() || !std::isdigit((unsigned char) s[at])) return UINT64_MAX;
    return std::strtoull(s.c_str() + at, nullptr, 10);
}
bool json_has(const std::string& s, const std::string& what) { return s.find(what) != std::string::npos; }

d::Geometry qwen3827b() {
    d::Geometry g;
    g.n_layers = 64;
    g.n_embd = 5120;
    g.n_ff = 17408;
    g.n_vocab = 248320;
    g.n_head = 24;
    g.n_kv = 4;
    g.head_dim = 256;
    g.rope.rot = 64;
    g.rope.theta = 1e7f;
    g.gdn_state = 128;
    g.gdn_k_heads = 16;
    g.gdn_v_heads = 48;
    g.gdn_conv = 4;
    for (int il = 0; il < g.n_layers; ++il) g.kinds.push_back((il + 1) % 4 == 0 ? d::Mixer::Attention : d::Mixer::Gdn);
    return g;
}

}  // namespace

int main() {
    std::printf("gpu_memory_plan_test\n");
    constexpr uint64_t kMib = 1ull << 20;
    // ---- 1. dense profile, the dense planner's figures
    {
        const d::Geometry g = qwen3827b();
        const d::Options o = [&] {
            d::Options x;
            x.max_context = 32768;
            x.sessions = 1;
            x.drafter = d::Drafter::Mtp;
            x.kv = d::KvFormat::Int8;
            x.arch = "qwen35";
            return x;
        }();
        const d::ScratchPaths paths{false, false};
        const uint64_t session = d::session_bytes(g, o.max_context, true, o.kv, 0, o.mtp_format, o.mtp_window, 0);
        const uint64_t shared = d::shared_bytes(g, o.max_context, o.kv, 0, paths, o.drafter);
        const uint64_t capture = 512ull << 20;
        p::MemoryProfile prof;
        prof.arch = "qwen35";
        prof.model = "Qwen3.8-27B";
        prof.kv_format = "int8";
        prof.context = o.max_context;
        prof.weights = {{"layers", 16000000000ull}, {"head", 2000000000ull}, {"drafter", 300000000ull}};
        prof.host_weights = 400ull << 20;
        prof.sparse = false;
        prof.dense = 16000000000ull + 2000000000ull + 300000000ull;
        prof.kv = session;
        prof.scratch = shared - capture;
        prof.capture = capture;
        prof.reserve = (700ull << 20) + (512ull << 20);
        prof.free_bytes = 24ull << 30;
        prof.total_vram = 25ull << 30;
        const p::MemoryPlan plan = p::compute_memory_plan(prof);
        const std::string js = p::memory_plan_json(prof, plan);
        const uint64_t want_total = prof.dense + session + (shared - capture) + capture;
        std::printf("  dense: session %.1f MiB, shared %.1f MiB, total %.1f MiB, free after %.1f MiB\n",
                    (double) session / kMib, (double) shared / kMib, (double) plan.total / kMib,
                    (double) plan.free_after / kMib);
        check(json_num(js, "kv_bytes") == session, "dense: printed kv_bytes is dense::session_bytes");
        check(json_num(js, "scratch_bytes") == shared - capture, "dense: printed scratch is dense::shared_bytes less the capture term");
        check(json_num(js, "capture_bytes") == capture, "dense: printed capture_bytes is the planner's 512 MiB term");
        check(json_num(js, "dense_bytes") == prof.dense, "dense: printed dense_bytes is the on-card weight total");
        check(json_num(js, "weights_bytes") == prof.dense, "dense: printed weights_bytes sums the sections");
        check(json_num(js, "total_bytes") == want_total, "dense: printed total_bytes adds the sections");
        check(json_num(js, "host_bytes") == prof.host_weights, "dense: printed host_bytes is the pinned embedding");
        check(json_num(js, "free_bytes") == prof.free_bytes && json_num(js, "total_vram_bytes") == prof.total_vram,
              "dense: printed free_bytes and total_vram_bytes are the card's");
        check(plan.fits && json_has(js, "\"fits\":true") && json_has(js, "\"verdict\":\"fits\""),
              "dense: fits in 24 GiB free");
        check(plan.free_after == prof.free_bytes - want_total - prof.reserve && json_num(js, "free_after_bytes") == plan.free_after,
              "dense: free_after is free less total less reserve");
        p::MemoryProfile tight = prof;
        tight.free_bytes = want_total + prof.reserve - 1;
        const p::MemoryPlan tp = p::compute_memory_plan(tight);
        const std::string tj = p::memory_plan_json(tight, tp);
        check(!tp.fits && json_has(tj, "\"verdict\":\"no\"") && json_has(tj, "1 bytes short"),
              "dense: one byte short is \"no\" with the shortfall");
    }
    // ---- 2. sparse profile with an expert cache, the sparse planner's figures
    {
        const halo::plan::Geometry g;
        halo::plan::Costs c;
        c.dense_bytes = 3000000000ull;
        c.embd_bytes = 1000000000ull;
        c.mtp_bytes = 400000000ull;
        c.workspace_bytes = 256ull << 20;
        c.state_bytes = halo::plan::state_bytes(g);
        const uint64_t pool = halo::plan::vram_pool_bytes();
        const halo::plan::Plan sp = halo::plan::make_plan(32768, g, c, pool);
        const uint64_t capture = 96ull << 20, reserve = 700ull << 20;
        p::MemoryProfile prof;
        prof.arch = "qwen4exp";
        prof.model = "Qwen3.8-Flash-Next";
        prof.kv_format = "int8";
        prof.context = 32768;
        prof.weights = {{"dense", c.dense_bytes}, {"embedding", c.embd_bytes}, {"drafter", c.mtp_bytes}};
        prof.sparse = true;
        prof.kv = sp.kv_bytes;
        prof.state = sp.state_bytes;
        prof.scratch = c.workspace_bytes;
        prof.capture = capture;
        prof.expert_cache = sp.cache_bytes;
        prof.expert_slots = (int64_t) sp.cache_slots;
        prof.expert_blob = c.expert_blob;
        prof.experts_total = (int64_t) g.n_layers * 512;
        prof.reserve = reserve;
        const uint64_t fixed = c.dense_bytes + c.embd_bytes + c.mtp_bytes + c.workspace_bytes + sp.state_bytes + sp.kv_bytes +
                               sp.cache_bytes + capture;
        prof.free_bytes = fixed + reserve + (1ull << 30);
        prof.total_vram = 24ull << 30;
        const p::MemoryPlan plan = p::compute_memory_plan(prof);
        const std::string js = p::memory_plan_json(prof, plan);
        std::printf("  sparse: kv %.1f MiB, state %.1f MiB, cache %.1f MiB (%llu slots), total %.1f MiB\n",
                    (double) sp.kv_bytes / kMib, (double) sp.state_bytes / kMib, (double) sp.cache_bytes / kMib,
                    (unsigned long long) sp.cache_slots, (double) plan.total / kMib);
        check(js.find("\"kv_bytes\":" + std::to_string(sp.kv_bytes) + ",") != std::string::npos,
              "sparse: printed kv_bytes is the planner's kv_bytes");
        check(js.find("\"state_bytes\":" + std::to_string(sp.state_bytes) + ",") != std::string::npos,
              "sparse: printed state_bytes is the planner's state_bytes");
        check(json_num(js, "expert_cache") == sp.cache_bytes, "sparse: printed expert_cache bytes are the planner's cache_bytes");
        check(json_num(js, "slots") == (uint64_t) sp.cache_slots, "sparse: printed expert slots are the planner's cache_slots");
        check(json_num(js, "total_bytes") == fixed, "sparse: printed total_bytes adds every section and no double count");
        check(plan.fits && json_has(js, "\"fits\":true"), "sparse: fits with a GiB to spare");
        p::MemoryProfile noslot = prof;
        noslot.expert_slots = 0;
        const p::MemoryPlan np = p::compute_memory_plan(noslot);
        check(!np.fits && np.verdict == "no" && np.why.find("expert cache") != std::string::npos,
              "sparse: no expert slot is \"no\"");
    }
    // ---- 3. no free figure
    {
        p::MemoryProfile prof;
        prof.arch = "qwen35";
        prof.dense = 1000;
        const p::MemoryPlan plan = p::compute_memory_plan(prof);
        check(!plan.fits && plan.verdict == "no" && plan.why == "free VRAM is unknown",
              "no free figure: \"no\", free VRAM is unknown");
        check(json_has(p::memory_plan_null_json("x"), "\"ok\":false") && json_has(p::memory_plan_null_json("x"), "\"reason\":\"x\""),
              "a null memory section names its reason");
    }
    std::printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
