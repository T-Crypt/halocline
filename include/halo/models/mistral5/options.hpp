#pragma once

#include "halo/core/diag.hpp"
#include "halo/log.hpp"
#include "halo/model/adapter.hpp"
#include "halo/model/flags.hpp"
#include "halo/model/rope_flags.hpp"
#include "halo/platform/memory.hpp"
#include "halo/platform/system.hpp"
#include "halo/program/options.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace halo::models::mistral5 {

struct Options : program::CommonOptions {
    bool diag_mistral_timing = false;   ///< --diag-mistral-timing: teardown timing and scratch-reuse counters
    bool diag_no_gdp_graphs = false;    ///< --diag-no-gdp-graphs: run the GDP mixer direct, never capture
    std::string diag_sparse_force;      ///< --diag-sparse-force full|bypass
    bool diag_layer_major = false;      ///< --diag-mistral-layer-major: layer-major prefill loop
    int diag_moe_terms = 1;             ///< --diag-mistral-moe-terms 1|2: grouped expert activation terms
    int adapt_every = 4;                ///< --adapt-every: adaptive tier round every N decode windows (0: off)
    bool adapt_every_given = false;
    int adapt_swaps = 16;               ///< --adapt-swaps: most experts one round moves across layers (0: off)
    float adapt_decay = 0.7f;           ///< --adapt-decay: usage multiplier after each round
    bool adapt_decay_set = false;
    std::string trunk;                  ///< --trunk bf16|mxfp8|bf16x|bf16x-lossless: BF16 pack trunk format at load (empty: bf16x)
    bool prefill_tc = false;            ///< --prefill-tc: single-term BF16 prefill (lossy, opt-in)
};

/// Mistral5 load-time options carried through the shared ModelLoadOptions hook.
struct LoadOptions final : model::ModelLoadOptions {
    bool diag_mistral_timing = false;
    bool diag_no_gdp_graphs = false;
    std::string diag_sparse_force;
    bool prefill_tc = false;
    bool runtime_mxfp8 = false;
    int runtime_bf16x = 0;
    bool layer_major = false;
    int moe_terms = 1;
};

// Mistral5's own copies of the shared flag helpers: the shared options.hpp keeps main's fields and flags, and only
// the Mistral 5 adapter calls these.

inline int common_vram_floor_mib() {
    return halo::platform::gpu_memory_pages() ? 256 : 128;
}

/// Values every model rejects before its adapter-specific range checks.
inline std::optional<int> validate_common_options(program::CommonOptions& o, int min_vram_reserve_mib) {
    if (o.max_context > 2147483647LL - 8) {
        halo::log::error("halo generate", "--max-context must be below 2^31");
        return 2;
    }
    if (o.max_new <= 0 || o.max_context <= 0 || o.max_new > o.max_context ||
        (int64_t) o.tokens.size() > o.max_context - o.max_new) {
        halo::log::error("halo generate", "positive --max-new and --max-context must fit the prompt and generation");
        return 2;
    }
    if (const auto code = halo::model::check_rope_flags(o.rope, "halo generate")) return code;
    if (!std::isfinite(o.temperature) || o.temperature < 0 || !std::isfinite(o.top_p) || o.top_p <= 0 ||
        o.top_p > 1 || o.top_k < 0 || o.expert_cache < -1 || o.pool_workers < 0) {
        halo::log::error("halo generate", "invalid sampling or resource parameter");
        return 2;
    }
    if (!(o.prefill_cpu_share >= 0.0 && o.prefill_cpu_share <= 1.0)) {
        halo::log::error("halo generate", "--prefill-cpu-share must be a number from 0 to 1");
        return 2;
    }
    if (o.vram_reserve_given && o.vram_reserve_mib < min_vram_reserve_mib) {
        halo::log::error("halo", "--vram-reserve-mib %d leaves less VRAM free than the engine needs once everything "
                         "is loaded; the smallest safe value is %d", o.vram_reserve_mib, min_vram_reserve_mib);
        return 2;
    }
    if (o.vision_weights != "resident" && o.vision_weights != "on-demand") {
        halo::log::error("halo", "--vision-weights must be resident or on-demand");
        return 2;
    }
    if (o.vram_elastic) {
        const char* why = !o.serve ? "it works between requests of --serve"
                                   : o.vram_segment_mib < 64 ? "--vram-segment-mib is below 64" : nullptr;
        if (why != nullptr) {
            halo::log::warn("halo", "--vram-elastic is off: %s", why);
            o.vram_elastic = false;
        }
    }
    return std::nullopt;
}

inline bool parse_common_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int& code) {
    (void) code;
    if (a == "--kv") o.kv = args.next("--kv");
    else if (a == "--spec") { o.spec = std::atoi(args.next("--spec")); o.spec_given = true; }
    else if (a == "--draft-vocab") o.draft_vocab = args.next("--draft-vocab");
    else if (a == "--draft-log") halo::core::diagnostics().draft_log = args.next("--draft-log");
    else if (a == "--suffix-draft") o.suffix_draft = std::max(0, std::atoi(args.next("--suffix-draft")));
    else if (a == "--mtp-window") {
        o.mtp_window = std::atoll(args.next("--mtp-window"));
        o.mtp_window_given = true;
    }
    else return false;
    return true;
}

/// Parse the expert-cache, prompt-chunking and control-vector flags shared by the expert models.
inline bool parse_expert_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int& code) {
    if (a == "--mmap-experts") o.mmap_experts = true;
    else if (a == "--resident-cpu-experts") { o.resident_cpu_experts = true; o.resident_headroom = 0; }
    else if (a == "--resident-experts") {
        o.mmap_experts = o.resident_cpu_experts = o.resident_pin = o.resident_soft = true;
        o.resident_headroom = 0;
    }
    else if (a == "--no-pool") o.no_pool = true;
    else if (a == "--no-capture") o.no_capture = true;
    else if (a == "--vision-weights") {
        o.vision_weights = args.next("--vision-weights");
    }
    else if (a == "--prefill") {
        const std::string v = args.next("--prefill");
        o.prefill_given = true;
        o.prefill_auto = v == "auto" || v.rfind("auto:", 0) == 0;
        const long long want_max = v.rfind("auto:", 0) == 0 ? std::atoll(v.c_str() + 5) : 8192;
        o.prefill_auto_fit = v == "auto";
        o.prefill_auto_max = o.prefill_auto_fit || want_max >= 32768 ? 32768
                             : want_max >= 16384                     ? 16384
                                                                     : 8192;
        o.prefill_chunk = o.prefill_auto ? o.prefill_auto_max : std::atoll(v.c_str());
    }
    else if (a == "--prefill-cpu-share") {
        o.prefill_cpu_share = std::atof(args.next("--prefill-cpu-share"));
        o.prefill_cpu_share_given = true;
    }
    else if (a == "--short-read") o.short_read = std::max(0LL, std::atoll(args.next("--short-read")));
    else if (a == "--prompt-cache-every")
        o.prompt_cache_every = std::max(0LL, std::atoll(args.next("--prompt-cache-every")));
    else if (a == "--expert-profile-save") o.expert_profile_save = args.next("--expert-profile-save");
    else if (a == "--expert-profile-save-every")
        o.expert_profile_save_min = std::atof(args.next("--expert-profile-save-every"));
    else if (a == "--mtp-max-t") o.mtp_max_t = std::max(0, std::atoi(args.next("--mtp-max-t")));
    else if (a == "--control-vector") o.cvec_files.push_back({args.next("--control-vector"), 1.0f});
    else if (a == "--control-vector-scaled") {
        std::stringstream list(args.next("--control-vector-scaled"));
        std::string item;
        while (std::getline(list, item, ',')) {
            const size_t colon = item.rfind(':');
            char* end = nullptr;
            const float sc = colon == std::string::npos ? 0.0f : std::strtof(item.c_str() + colon + 1, &end);
            if (colon == std::string::npos || colon == 0 || end == item.c_str() + colon + 1 || *end != '\0') {
                halo::log::error("halo", "--control-vector-scaled: expected FILE:SCALE, got '%s'", item.c_str());
                code = 2;
                return true;
            }
            o.cvec_files.push_back({item.substr(0, colon), sc});
        }
    }
    else if (a == "--control-vector-layer-range") {
        o.cvec_first = std::atoi(args.next("--control-vector-layer-range"));
        o.cvec_last = std::atoi(args.next("--control-vector-layer-range"));
    }
    else if (a == "--cvec-mode") {
        const std::string m = args.next("--cvec-mode");
        if (m == "project") o.cvec_mode = 0;
        else if (m == "add") o.cvec_mode = 1;
        else { halo::log::error("halo", "--cvec-mode: add or project, got '%s'", m.c_str()); code = 2; return true; }
    }
    else if (a == "--cvec-dir") {
        const std::string d = args.next("--cvec-dir");
        if (d == "per-layer") o.cvec_single = -1;
        else if (d.rfind("single:", 0) == 0) o.cvec_single = std::atoi(d.c_str() + 7);
        else { halo::log::error("halo", "--cvec-dir: per-layer or single:L, got '%s'", d.c_str()); code = 2; return true; }
    }
    else if (a == "--vram-elastic") o.vram_elastic = true;
    else if (a == "--vram-segment-mib") o.vram_segment_mib = std::atoll(args.next("--vram-segment-mib"));
    else return false;
    return true;
}

}  // namespace halo::models::mistral5
