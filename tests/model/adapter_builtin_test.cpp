// tests/model/adapter_builtin_test.cpp - the program's own registration: every adapter the build holds, once each, DeepSeek's
// load error and the flags each model reports as lossy. Linking the models needs the CUDA runtime, so this runs where
// that is installed; no GPU work.
#include "halo/model/adapter.hpp"
#include "halo/model/flags.hpp"
#include "halo/core/expert_source.hpp"
#include "halo/models/mistral5/options.hpp"
#include "halo/models/builtin.hpp"
#include "halo/program/options.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

int main() {
    using namespace halo;
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
        if (!ok) ++failures;
    };
    models::register_builtin_models();
    models::register_builtin_models();
    // HALO_MODELS decides which adapters exist: each built model is registered once, each left out is refused by name
    size_t built = 0;
    const auto expect = [&](const char* arch, bool is_built) {
        built += is_built ? 1 : 0;
        check((model::find_adapter(arch) != nullptr) == is_built, is_built ? "a built model is registered" : "a model left out is not registered");
        if (!is_built) {
            const std::string why = model::unavailable_architecture(arch);
            check(why.find("left out") != std::string::npos && why.find("HALO_MODELS=") != std::string::npos &&
                      why.find(std::string("-DHALO_MODELS=\"")) != std::string::npos && why.find(arch) != std::string::npos,
                  "a model left out is refused with the option that adds it");
        }
    };
#ifdef HALO_MODEL_QWEN4EXP
    expect("qwen4exp", true);
#else
    expect("qwen4exp", false);
#endif
#ifdef HALO_MODEL_QWEN35
    expect("qwen35", true);
#else
    expect("qwen35", false);
#endif
#ifdef HALO_MODEL_MISTRAL5
    expect("mistral5", true);
#else
    expect("mistral5", false);
#endif
    check(model::adapter_names().size() == built, "registering twice keeps one adapter per name");
    // DeepSeek was removed from the tree, not left out of this build: it is an unknown architecture
    check(model::find_adapter("deepseek41") == nullptr &&
              model::unavailable_architecture("deepseek41").find("no model adapter is registered") != std::string::npos,
          "deepseek41 is not a known model");
    // the flags as the command line gives them, through the model's own parser and finish_flags
    const auto lossy_of = [](const model::ModelAdapter& a, std::vector<std::string> words) {
        const auto o = a.make_options();
        words.insert(words.begin(), "halo");
        std::vector<char*> argv;
        for (auto& w : words) argv.push_back(w.data());
        for (int i = 1; i < (int) argv.size(); ++i) {
            int code = 0;
            model::FlagArgs args((int) argv.size(), argv.data(), i);
            if (!a.parse_flag(argv[i], args, *o, code) || code != 0) return std::vector<program::CommonOptions::LossyFlag>{{"?", argv[i]}};
        }
        (void) a.finish_flags(*o);
        return o->lossy;
    };
    if (const auto* m = model::find_adapter("mistral5")) {
        const auto form = m->tool_form();
        check(form.call_open == "[TOOL_CALLS]" && form.fn_mid == "[ARGS]" &&
                  form.trigger == "[TOOL_CALLS]" && form.arguments == program::grammar::ToolArguments::JsonObject,
              "Mistral advertises its JSON-arguments tool grammar");
        check(lossy_of(*m, {}).empty(), "Mistral prefill is not reported lossy");
        const auto lossy_tc = lossy_of(*m, {"--prefill-tc", "--spec", "0"});
        check(lossy_tc.size() == 1 && lossy_tc[0].flag == "--prefill-tc",
              "Mistral reports --prefill-tc as the lossy opt-in");
        const auto retired_fast = lossy_of(*m, {"--prefill-fast", "--spec", "0"});
        check(retired_fast.size() == 1 && retired_fast[0].flag == "?" && retired_fast[0].effect == "--prefill-fast",
              "Mistral rejects the retired --prefill-fast flag");
        const auto retired_prefetch = lossy_of(*m, {"--prefetch-misses", "--spec", "0"});
        check(retired_prefetch.size() == 1 && retired_prefetch[0].effect == "--prefetch-misses",
              "Mistral rejects the retired --prefetch-misses flag");
        {
            auto ro = m->make_options();
            char program_name[] = "halo", flag[] = "--resident-experts";
            char* argv[] = {program_name, flag};
            int i = 1, code = 0;
            model::FlagArgs args(2, argv, i);
            check(m->parse_flag(flag, args, *ro, code) && code == 0 && ro->mmap_experts &&
                      ro->resident_cpu_experts && ro->resident_pin && ro->resident_soft &&
                      ro->resident_headroom == 0,
                  "Mistral --resident-experts enables the pinned soft resident mode");
            auto budget = m->make_options();
            budget->resident_budget_given = true;
            budget->resident_budget = 8ull << 30;
            const auto br = m->finish_flags(*budget);
            check(!br && budget->mmap_experts && budget->resident_cpu_experts && budget->resident_pin &&
                      budget->resident_headroom == 0,
                  "Mistral --resident-budget-gib enables the pinned resident mode");
            auto bad = m->make_options();
            bad->resident_cpu_experts = true;
            const auto rr = m->finish_flags(*bad);
            check(rr && *rr == 2, "Mistral --resident-cpu-experts requires --mmap-experts");
            auto flags = m->make_options();
            char p_program_name[] = "halo", p_prefill[] = "--prefill", p_prefill_val[] = "4096",
                 p_share[] = "--prefill-cpu-share", p_share_val[] = "0.5", p_no_pool[] = "--no-pool",
                 p_no_capture[] = "--no-capture";
            char* p_argv[] = {p_program_name, p_prefill, p_prefill_val, p_share, p_share_val, p_no_pool,
                              p_no_capture};
            int pcode = 0;
            int pi = 1;
            {
                model::FlagArgs args(7, p_argv, pi);
                check(m->parse_flag("--prefill", args, *flags, pcode) && pcode == 0,
                      "Mistral accepts --prefill");
            }
            pi = 3;
            {
                model::FlagArgs args(7, p_argv, pi);
                check(m->parse_flag("--prefill-cpu-share", args, *flags, pcode) && pcode == 0,
                      "Mistral accepts --prefill-cpu-share");
            }
            pi = 5;
            {
                model::FlagArgs args(7, p_argv, pi);
                check(m->parse_flag("--no-pool", args, *flags, pcode) && pcode == 0,
                      "Mistral accepts --no-pool");
            }
            pi = 6;
            {
                model::FlagArgs args(7, p_argv, pi);
                check(m->parse_flag("--no-capture", args, *flags, pcode) && pcode == 0,
                      "Mistral accepts --no-capture");
            }
            check(!m->finish_flags(*flags) && flags->prefill_given && !flags->prefill_auto &&
                      flags->prefill_chunk == 4096 && flags->prefill_cpu_share == 0.5 && flags->no_pool &&
                      static_cast<const models::mistral5::Options&>(*flags).diag_no_gdp_graphs,
                  "Mistral shared QFN flags retain their values");
            {
                auto vo = m->make_options();
                char vp[] = "--vision-weights", on[] = "on-demand";
                char* va[] = {p_program_name, vp, on};
                int vi = 1, vcode = 0;
                model::FlagArgs vargs(3, va, vi);
                check(m->parse_flag("--vision-weights", vargs, *vo, vcode) && vcode == 0 &&
                          vo->vision_weights == "on-demand" && !m->finish_flags(*vo),
                      "Mistral accepts --vision-weights on-demand");
                auto vr = m->make_options();
                char resident[] = "resident";
                char* ra[] = {p_program_name, vp, resident};
                int ri = 1, rcode = 0;
                model::FlagArgs rargs(3, ra, ri);
                const bool parsed = m->parse_flag("--vision-weights", rargs, *vr, rcode) && rcode == 0;
                check(parsed && !m->finish_flags(*vr) && vr->vision_weights == "resident",
                      "Mistral accepts --vision-weights resident");
                auto eo = m->make_options();
                eo->serve = true;
                char ev[] = "--vram-elastic";
                char* ea[] = {p_program_name, ev};
                int ei = 1, ecode = 0;
                model::FlagArgs eargs(2, ea, ei);
                check(m->parse_flag("--vram-elastic", eargs, *eo, ecode) && ecode == 0 &&
                          !m->finish_flags(*eo) && eo->vram_elastic && eo->vram_segment_mib == 512,
                      "Mistral accepts --vram-elastic in serve mode");
                auto off = m->make_options();
                off->vram_elastic = true;
                off->serve = false;
                check(!m->finish_flags(*off) && !off->vram_elastic,
                      "Mistral clears --vram-elastic outside serve mode");
                auto low_reserve = m->make_options();
                low_reserve->vram_reserve_given = true;
                low_reserve->vram_reserve_mib = 64;
                const auto low_code = m->finish_flags(*low_reserve);
                check(low_code && *low_code == 2, "Mistral refuses a --vram-reserve-mib below the floor");
                auto bad_vision = m->make_options();
                bad_vision->vision_weights = "invalid";
                const auto bad_vision_code = m->finish_flags(*bad_vision);
                check(bad_vision_code && *bad_vision_code == 2,
                      "Mistral refuses an invalid --vision-weights value");
                auto bad_workers = m->make_options();
                bad_workers->pool_workers = -1;
                const auto bad_workers_code = m->finish_flags(*bad_workers);
                check(bad_workers_code && *bad_workers_code == 2,
                      "Mistral refuses a negative --pool-workers");
                auto bad_cache = m->make_options();
                bad_cache->expert_cache = -2;
                const auto bad_cache_code = m->finish_flags(*bad_cache);
                check(bad_cache_code && *bad_cache_code == 2,
                      "Mistral refuses an invalid --expert-cache");
                auto no_spec = m->make_options();
                no_spec->serve = true;
                no_spec->spec = 0;
                no_spec->suffix_draft = 3;
                check(!m->finish_flags(*no_spec) && no_spec->spec == 1 && no_spec->suffix_draft == 0,
                      "Mistral serve without speculation uses one-token windows and no lookup");
                auto mistral_only = m->make_options();
                char kr[] = "--kv-resident", krv[] = "5120", dg[] = "--diag-no-gdp-graphs",
                     dt[] = "--diag-mistral-timing";
                {
                    char* a1[] = {program_name, kr, krv};
                    int ai = 1, ac = 0;
                    model::FlagArgs fa(3, a1, ai);
                    check(m->parse_flag(kr, fa, *mistral_only, ac) && ac == 0 &&
                              mistral_only->kv_resident == 5120,
                          "Mistral accepts the shared --kv-resident N");
                }
                {
                    char* a2[] = {program_name, dg};
                    int ai = 1, ac = 0;
                    model::FlagArgs fa(2, a2, ai);
                    check(m->parse_flag(dg, fa, *mistral_only, ac) && ac == 0,
                          "Mistral accepts --diag-no-gdp-graphs");
                }
                {
                    char* a3[] = {program_name, dt};
                    int ai = 1, ac = 0;
                    model::FlagArgs fa(2, a3, ai);
                    check(m->parse_flag(dt, fa, *mistral_only, ac) && ac == 0,
                          "Mistral accepts --diag-mistral-timing");
                }
                model::LoadRequest lr;
                m->fill_load_request(*mistral_only, lr);
                const auto* mo = dynamic_cast<const models::mistral5::LoadOptions*>(lr.model_options.get());
                check(lr.kv_resident == 5120 && mo != nullptr && mo->diag_no_gdp_graphs && mo->diag_mistral_timing &&
                          mo->runtime_bf16x == 1 && !mo->runtime_mxfp8,
                      "Mistral copies its model-only options into the load request");
                {
                    auto dopt = m->make_options();
                    std::vector<std::string> words = {"--diag-mistral-layer-major", "--diag-mistral-moe-terms", "2"};
                    std::vector<char*> av;
                    for (auto& w : words) av.push_back(w.data());
                    int ai = 0, ac = 0;
                    bool parsed = true;
                    while (ai < (int) av.size()) {
                        model::FlagArgs fa((int) av.size(), av.data(), ai);
                        if (!m->parse_flag(av[ai], fa, *dopt, ac) || ac != 0) {
                            parsed = false;
                            break;
                        }
                        ++ai;
                    }
                    model::LoadRequest dlr;
                    m->fill_load_request(*dopt, dlr);
                    const auto* dlo = dynamic_cast<const models::mistral5::LoadOptions*>(dlr.model_options.get());
                    check(parsed && dlo != nullptr && dlo->layer_major && dlo->moe_terms == 2,
                          "Mistral copies diagnostic layer-major and MoE-term controls into load options");
                }
                {
                    auto plain = m->make_options();
                    char flag[] = "--trunk", value[] = "bf16";
                    char* argv[] = {program_name, flag, value};
                    int ai = 1, ac = 0;
                    model::FlagArgs fa(3, argv, ai);
                    check(m->parse_flag(flag, fa, *plain, ac) && ac == 0, "Mistral accepts --trunk bf16");
                    model::LoadRequest plr;
                    m->fill_load_request(*plain, plr);
                    const auto* pmo = dynamic_cast<const models::mistral5::LoadOptions*>(plr.model_options.get());
                    check(pmo != nullptr && pmo->runtime_bf16x == 0 && !pmo->runtime_mxfp8,
                          "Mistral --trunk bf16 selects the stored BF16 trunk");
                }
                {
                    auto ao = m->make_options();
                    std::vector<std::string> words = {"--adapt-every", "2", "--adapt-swaps", "8",
                                                      "--adapt-decay", "0.75"};
                    std::vector<char*> av;
                    for (auto& w : words) av.push_back(w.data());
                    int ai = 0, ac = 0;
                    bool parsed = true;
                    while (ai < (int) av.size()) {
                        model::FlagArgs fa((int) av.size(), av.data(), ai);
                        if (!m->parse_flag(av[ai], fa, *ao, ac) || ac != 0) {
                            parsed = false;
                            break;
                        }
                        ++ai;
                    }
                    check(parsed && !m->finish_flags(*ao) &&
                              static_cast<const models::mistral5::Options&>(*ao).adapt_every == 2 &&
                              static_cast<const models::mistral5::Options&>(*ao).adapt_swaps == 8 &&
                              static_cast<const models::mistral5::Options&>(*ao).adapt_decay == 0.75f,
                          "Mistral accepts adaptive tier controls and keeps explicit values");
                    model::LoadRequest alr;
                    m->fill_load_request(*ao, alr);
                    check(alr.adapt_every == 2 && alr.adapt_swaps == 8 && alr.adapt_decay == 0.75f,
                          "Mistral copies adaptive tier controls into the load request");
                    auto sd = m->make_options();
                    sd->serve = true;
                    check(!m->finish_flags(*sd) &&
                              static_cast<const models::mistral5::Options&>(*sd).adapt_swaps == 16 &&
                              static_cast<const models::mistral5::Options&>(*sd).adapt_every == 1 &&
                              static_cast<const models::mistral5::Options&>(*sd).adapt_decay == 0.85f,
                          "Mistral serve adaptive defaults use 16 swaps, every window and 0.85 decay");
                    auto bad_adapt = m->make_options();
                    static_cast<models::mistral5::Options&>(*bad_adapt).adapt_swaps = -1;
                    const auto ba = m->finish_flags(*bad_adapt);
                    check(ba && *ba == 2, "Mistral refuses negative adaptive swap counts");
                }
                auto shared = m->make_options();
                std::vector<std::string> words = {"--short-read", "16", "--prompt-cache-every", "32",
                                                  "--mtp-max-t", "2", "--mtp-window", "1024",
                                                  "--expert-profile-save", "/tmp/a.prof",
                                                  "--expert-profile-save-every", "3",
                                                  "--control-vector-scaled", "/tmp/cv.gguf:1.5",
                                                  "--control-vector-layer-range", "2", "9",
                                                  "--cvec-mode", "project", "--cvec-dir", "single:4"};
                std::vector<char*> shared_argv;
                for (auto& w : words) shared_argv.push_back(w.data());
                int si = 0, sc = 0;
                bool shared_ok = true;
                while (si < (int) shared_argv.size()) {
                    model::FlagArgs fa((int) shared_argv.size(), shared_argv.data(), si);
                    if (!m->parse_flag(shared_argv[si], fa, *shared, sc) || sc != 0) {
                        shared_ok = false;
                        break;
                    }
                    ++si;
                }
                check(shared_ok && shared->short_read == 16 && shared->prompt_cache_every == 32 &&
                          shared->mtp_max_t == 2 && shared->mtp_window == 1024 &&
                          shared->expert_profile_save == "/tmp/a.prof" &&
                          shared->expert_profile_save_min == 3.0 && shared->cvec_files.size() == 1 &&
                          shared->cvec_files[0].first == "/tmp/cv.gguf" && shared->cvec_files[0].second == 1.5 &&
                          shared->cvec_first == 2 && shared->cvec_last == 9 && shared->cvec_mode == 0 &&
                          shared->cvec_single == 4,
                      "Mistral accepts shared short-read, checkpoint, MTP, profile-save and control-vector options");
            }
        }
    }
    if (const model::ModelAdapter* q = model::find_adapter("qwen4exp")) {
        check(lossy_of(*q, {}).empty(), "qwen4exp with no flag is not lossy");
        const auto one = lossy_of(*q, {"--route-tail-skip", "7"});
        check(one.size() == 1 && one[0].flag == "--route-tail-skip" &&
                  one[0].effect == "--route-tail-skip 7 drops low-ranked missed experts",
              "qwen4exp --route-tail-skip 7 is lossy, with its warning");
        const auto all = lossy_of(*q, {"--relaxed-drafting", "--route-prior", "1.5", "--route-tail-skip"});
        check(all.size() == 3 && all[0].flag == "--relaxed-drafting" && all[1].effect == "--route-prior 1.5 changes expert routing" &&
                  all[2].effect == "--route-tail-skip 9 drops low-ranked missed experts",
              "qwen4exp: every lossy flag, bare ones at their defaults, in the warning order");
    }
    {
        using namespace halo::core;
        constexpr uint64_t kGiB = 1ull << 30;
        const FileCache cache{(uint64_t) (1.6 * kGiB), 3584ull << 20};
        const uint64_t avail = 55 * kGiB, configured = 2 * kGiB, complement = 67 * kGiB;
        const ResidentRamRoom pinned = resident_ram_room(avail, configured, true, complement, cache);
        const ResidentRamRoom pageable = resident_ram_room(avail, configured, false, complement, cache);
        check(pinned.headroom == resident_headroom_bytes(configured) + pinned.cache_keep &&
                  pinned.room == ram_tier_room(avail, pinned.headroom, true) &&
                  pinned.room + pin_tracking_bytes(pinned.room) <= avail - pinned.headroom &&
                  pageable.room == avail - pageable.headroom,
              "resident RAM room uses the shared headroom, file-cache floor and tracking rules");
    }
    // qwen35 --long-context: the 262K profile (rotated 4-bit K and V), a lossy flag; given flags win, a different --kv
    // is refused. No model file here, so no drafter: the drafter's ring defaults are not set.
    if (const model::ModelAdapter* q = model::find_adapter("qwen35")) {
        const auto finish = [&](std::vector<std::string> words, int& rc) {
            auto o = q->make_options();
            words.insert(words.begin(), "halo");
            std::vector<char*> argv;
            for (auto& w : words) argv.push_back(w.data());
            for (int i = 1; i < (int) argv.size(); ++i) {
                int code = 0;
                model::FlagArgs args((int) argv.size(), argv.data(), i);
                if (!q->parse_flag(argv[i], args, *o, code)) {
                    if (std::string(argv[i]) == "--max-context") {   // a common flag: the program's parser sets it
                        o->max_context = std::atoll(args.next("--max-context"));
                        o->max_context_given = true;
                    } else {
                        rc = -1;
                        return o;
                    }
                }
            }
            const auto r = q->finish_flags(*o);
            rc = r ? *r : 0;
            return o;
        };
        int rc = 0;
        auto plain = finish({}, rc);
        check(rc == 0 && plain->kv.empty() && plain->max_context == program::kDefaultContext && plain->lossy.empty(),
              "qwen35 without --long-context keeps its default cache and context and is not lossy");
        auto lc = finish({"--long-context"}, rc);
        check(rc == 0 && lc->kv == "q4_0" && lc->max_context == 262144 && lc->lossy.size() == 1 &&
                  lc->lossy[0].flag == "--long-context",
              "qwen35 --long-context: --kv q4_0, 262,144 cells, reported lossy");
        auto mc = finish({"--long-context", "--max-context", "200000"}, rc);
        check(rc == 0 && mc->kv == "q4_0" && mc->max_context == 200000, "qwen35 --long-context keeps a given --max-context");
        auto same = finish({"--kv", "q4_0", "--long-context"}, rc);
        check(rc == 0 && same->kv == "q4_0", "qwen35 --long-context with --kv q4_0 is the same choice");
        (void) finish({"--long-context", "--kv", "k8v4"}, rc);
        check(rc == 2, "qwen35 --long-context refuses a different --kv");
        const auto rejects = [&](const char* flag, const char* value = nullptr) {
            char program_name[] = "halo";
            std::vector<char> f(flag, flag + std::strlen(flag) + 1);
            std::vector<char> v;
            std::vector<char*> argv = {program_name, f.data()};
            if (value != nullptr) {
                v.assign(value, value + std::strlen(value) + 1);
                argv.push_back(v.data());
            }
            int code = 0, at = 1;
            model::FlagArgs args((int) argv.size(), argv.data(), at);
            auto o = q->make_options();
            return !q->parse_flag(flag, args, *o, code);
        };
        check(rejects("--prefill", "4096") && rejects("--mmap-experts") && rejects("--vram-elastic") &&
                  rejects("--vision-weights", "on-demand") && rejects("--control-vector", "/tmp/cv.gguf") &&
                  rejects("--diag-mistral-layer-major") && rejects("--diag-mistral-moe-terms", "2"),
              "qwen35 rejects expert-model and Mistral-only flags");
    }
    return failures ? 1 : 0;
}
