// The flags Flash-Next takes on top of the common ones.
#include "models/qwen4exp/adapter.hpp"

#include "halo/core/diag.hpp"
#include "halo/log.hpp"
#include "halo/model/flags.hpp"
#include "halo/model/rope_flags.hpp"
#include "halo/models/qwen4exp/options.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>

namespace halo::models::qwen4exp {
namespace {
constexpr float kRelaxedDraftingDefault = 0.5f;
constexpr int kRouteTailSkipDefault = 9;
constexpr float kRoutePriorDefault = 0.5f;
}  // namespace

bool parse_flag(const std::string& a, model::FlagArgs& args, Options& o, int& code) {
    if (model::parse_rope_flag(a, args, o.rope)) {}
    else if (halo::program::parse_common_flag(a, args, o, code)) {}
    else if (halo::program::parse_expert_flag(a, args, o, code)) {}
    else if (a == "--dump-residual") o.dump_residual = args.next("--dump-residual");
    else if (a == "--dump-mixed") o.dump_mixed = args.next("--dump-mixed");
    else if (a == "--dump-routing") o.dump_routing = args.next("--dump-routing");
    else if (a == "--ple-io") o.ple_io = args.next("--ple-io");
    else if (a == "--ple-row-cache") o.ple_row_cache = std::atoll(args.next("--ple-row-cache"));
    else if (a == "--ple-inflight") o.ple_inflight = std::atoi(args.next("--ple-inflight"));
    else if (a == "--ple-delay-us") o.ple_delay_us = std::atof(args.next("--ple-delay-us"));
    else if (a == "--kv-resident") o.kv_resident = std::atoll(args.next("--kv-resident"));
    else if (a == "--stage-timing") o.stage_timing = true;
    else if (a == "--graph-only") { o.graph_only = true; o.generates = false; }
    else if (a == "--gpu-only-full") o.gpu_only_full = true;
    else if (a == "--prefill-until") o.prefill_until = std::atoll(args.next("--prefill-until"));
    else if (a == "--dump-final-r") o.dump_final_r = args.next("--dump-final-r");
    else if (a == "--spec-oracle") o.spec_oracle = args.next("--spec-oracle");
    else if (a == "--spec-corrupt") o.spec_corrupt = std::atoi(args.next("--spec-corrupt"));
    else if (a == "--bf16-tc") o.bf16_tc = true;
    else if (a == "--adapt-every") { o.adapt_every = std::atoi(args.next("--adapt-every")); o.adapt_every_given = true; }
    else if (a == "--adapt-decay") { o.adapt_decay = (float) std::atof(args.next("--adapt-decay")); o.adapt_decay_set = true; }
    else if (a == "--relaxed-drafting") {   // the value is optional: a number in (0, 1] when one follows
        o.relaxed_drafting = kRelaxedDraftingDefault;
        if (args.peek() != nullptr) {
            char* e = nullptr;
            const float v = std::strtof(args.peek(), &e);
            if (e != args.peek() && *e == '\0') {
                args.take();
                if (!(v > 0.0f && v <= 1.0f)) { halo::log::error("halo", "--relaxed-drafting: P must be in (0, 1]"); { code = 2; return true; } }
                o.relaxed_drafting = v;
            }
        }
    }
    else if (a == "--route-tail-skip") {   // the value is optional: an integer 1..9 when one follows
        o.route_tail_skip = kRouteTailSkipDefault;
        if (args.peek() != nullptr) {
            char* e = nullptr;
            const long v = std::strtol(args.peek(), &e, 10);
            if (e != args.peek() && *e == '\0') {
                args.take();
                if (v < 1 || v > 9) { halo::log::error("halo", "--route-tail-skip: R must be 1..9"); { code = 2; return true; } }
                o.route_tail_skip = (int) v;
            }
        }
    }
    else if (a == "--route-prior") {   // the value is optional: a number in (0, 16] when one follows
        o.route_prior = kRoutePriorDefault;
        if (args.peek() != nullptr) {
            char* e = nullptr;
            const float v = std::strtof(args.peek(), &e);
            if (e != args.peek() && *e == '\0') {
                args.take();
                if (!(v > 0.0f && v <= 16.0f)) { halo::log::error("halo", "--route-prior: LAMBDA must be in (0, 16]"); { code = 2; return true; } }
                o.route_prior = v;
            }
        }
    }
    else if (a == "--adapt-swaps") o.adapt_swaps = std::atoi(args.next("--adapt-swaps"));
    else if (a == "--gpu-stages") o.gpu_stages = true;
    else if (a == "--shared-expert-arena") o.shared_expert_arena = args.next("--shared-expert-arena");
    else if (a == "--stats") o.stats = true;
    else if (a == "--profile") halo::core::diagnostics().profile = true;
    else if (a == "--wait-stats") halo::core::diagnostics().wait_stats = true;
    else if (a == "--force-zero-doorbell") halo::core::diagnostics().zero_doorbell = true;
    else if (a == "--decode-timing") halo::core::diagnostics().decode_timing = true;
    else if (a == "--exp") {
        const std::string list = args.next("--exp");   // NAME=VALUE[,NAME=VALUE...]
        for (size_t at = 0; at < list.size();) {
            size_t end = list.find(',', at);
            if (end == std::string::npos) end = list.size();
            const std::string kv = list.substr(at, end - at);
            at = end + 1;
            const size_t eq = kv.find('=');
            if (eq == std::string::npos || eq == 0) { halo::log::error("halo generate", "--exp needs NAME=VALUE"); { code = 2; return true; } }
            halo::core::diagnostics().exp[kv.substr(0, eq)] = std::atof(kv.c_str() + eq + 1);
        }
    }
    else return false;
    return true;
}

std::optional<int> finish_flags(Options& o) {
    if (!o.mtp_window_given) o.mtp_window = 32768;
    if (o.resident_budget_given) {   // the resident mode with a RAM budget
        o.mmap_experts = o.resident_cpu_experts = o.resident_pin = true;
        o.resident_headroom = 0;
    }
    char effect[128];
    if (o.relaxed_drafting > 0.0f) {
        std::snprintf(effect, sizeof effect, "--relaxed-drafting %g accepts draft tokens the model would not pick", (double) o.relaxed_drafting);
        o.lossy.push_back({"--relaxed-drafting", effect});
    }
    if (o.route_prior > 0.0f) {
        std::snprintf(effect, sizeof effect, "--route-prior %g changes expert routing", (double) o.route_prior);
        o.lossy.push_back({"--route-prior", effect});
    }
    if (o.bf16_tc)
        o.lossy.push_back({"--bf16-tc", "--bf16-tc rounds the activations of BF16 projections to BF16 (tensor cores)"});
    if (o.route_tail_skip > 0) {
        std::snprintf(effect, sizeof effect, "--route-tail-skip %d drops low-ranked missed experts", o.route_tail_skip);
        o.lossy.push_back({"--route-tail-skip", effect});
    }
    return std::nullopt;
}

}  // namespace halo::models::qwen4exp
