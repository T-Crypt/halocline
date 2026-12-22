// src/models/qwen4exp/plan/plan_main.cpp - the `halocline-plan` CLI: print the memory plan, or say why it does not close.
//
// The engine must adapt to the GPU it is running on, so the plan is computed from measured free VRAM and the
// requested context rather than configured by hand.  This tool is that computation on its own, which is what
// makes it testable without a GPU.
#include "halo/models/qwen4exp/plan/plan.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "halo/log.hpp"

int main(int argc, char** argv) {
    uint64_t ctx = 20480;
    uint64_t free_vram = 12ull * 1000 * 1000 * 1000; // a small card; overridden by --vram
    halo::plan::Costs costs;
    bool state_given = false;
    halo::plan::Geometry geom;   // Flash-Next defaults; --indexer-heads/--indexer-key-dim select 16 x 256
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](uint64_t& out) {
            if (i + 1 >= argc) {
                halo::log::error("halo", "%s needs a value", a.c_str());
                std::exit(2);
            }
            out = std::strtoull(argv[++i], nullptr, 10);
        };
        if (a == "--max-context")
            next(ctx);
        else if (a == "--vram")
            next(free_vram);
        else if (a == "--dense")
            next(costs.dense_bytes);
        else if (a == "--embd")
            next(costs.embd_bytes);
        else if (a == "--workspace")
            next(costs.workspace_bytes);
        else if (a == "--state") {
            next(costs.state_bytes);
            state_given = true;
        } else if (a == "--pool") {
            uint64_t v = 0;
            next(v);
            free_vram = v;
        } else if (a == "--indexer-heads") {
            uint64_t v = 0;
            next(v);
            if (v == 0 || v > 64) {
                halo::log::error("halo", "--indexer-heads needs a value in 1..64");
                return 2;
            }
            geom.indexer_q_heads = (int) v;
        } else if (a == "--indexer-key-dim") {
            uint64_t v = 0;
            next(v);
            if (v == 0 || v > 4096) {
                halo::log::error("halo", "--indexer-key-dim needs a value in 1..4096");
                return 2;
            }
            geom.indexer_key_dim = (int) v;
        } else if (a == "--help" || a == "-h") {
            std::printf("usage: halocline-plan [--max-context N] [--vram BYTES] [--dense B] [--embd B]\n"
                        "                   [--workspace B] [--state B] [--pool B]\n"
                        "                   [--indexer-heads N] [--indexer-key-dim N]\n"
                        "  --state defaults to the geometry's own GDN recurrence + conv history, NOT to 0:\n"
                        "  a planner fed zero would silently plan without 117.7 MB (85 expert slots) of\n"
                        "  non-evictable state.\n"
                        "  --indexer-heads and --indexer-key-dim default to Flash-Next's 4 and 128; use 16 and\n"
                        "  256 for a pack with the 16 x 256 indexer.  Only the shared key is cached.\n");
            return 0;
        } else {
            halo::log::error("halo", "unknown argument: %s", a.c_str());
            return 2;
        }
    }
    // DEFAULT THE STATE FROM THE GEOMETRY.  A `--state` that defaults to 0 and is never passed is not a
    // default, it is an omission - and this one was worth 85 cache slots of overcommit.
    if (!state_given) costs.state_bytes = halo::plan::state_bytes(geom);
    // The pool is what the KV cache and the expert cache share.  Derived from the card's free VRAM less the
    // resident dense weights; `--pool` overrides it for reproducing the standard-tier numbers exactly.
    const uint64_t pool = free_vram > costs.dense_bytes + costs.embd_bytes
                              ? free_vram - costs.dense_bytes - costs.embd_bytes
                              : 0;
    try {
        const halo::plan::Plan p = halo::plan::make_plan(ctx, geom, costs,
                                                             pool ? pool : halo::plan::vram_pool_bytes());
        std::printf("%s", halo::plan::to_string(p).c_str());
        return 0;
    } catch (const halo::plan::DoesNotClose& e) {
        halo::log::error("halocline-plan", "%s", e.what());
        return 1;
    }
}
