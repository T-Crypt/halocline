// halo/program/options.hpp - the `halo generate` flag set, resolved into one struct.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "halo/core/diag.hpp"
#include "halo/kernels/cpu/pool.hpp"
#include "halo/log.hpp"
#include "halo/model/flags.hpp"
#include "halo/model/rope_flags.hpp"
#include "halo/platform/memory.hpp"
#include "halo/platform/system.hpp"

namespace halo::program {

/// The context of every model without --max-context.
inline constexpr int64_t kDefaultContext = 8192;

/// The flags every model takes.
struct CommonOptions {
    virtual ~CommonOptions() = default;
    std::string model;                ///< --model: the .halo file every loader reads from
    std::vector<int64_t> tokens;      // the prompt, PRE-TOKENIZED
    int64_t max_new = 16;
    int64_t max_context = kDefaultContext;
    bool max_context_given = false;   ///< --max-context on the command line (a preset such as --long-context keeps it)
    bool greedy = true;
    uint64_t seed = 0;
    int top_k = 20;
    float top_p = 0.95f;
    float temperature = 1.0f;
    /// The files the source tensors are read from: the model file, which serves them as a GGUF.
    std::vector<std::string> native_shards;
    int pool_workers = 0;         ///< >0 = the user's worker count; otherwise the start-up pick
    /// The pool's core layout; the start-up pick unless given
    halo::kernels::cpu::PoolAffinity pool_affinity = halo::kernels::cpu::PoolAffinity::Auto;
    /// CS-T `--resident-budget-gib N`: the resident mode with a RAM budget - the N GiB of experts the GPU cache does
    /// not hold that the expert profile ranks hottest are copied into RAM, the rest are read from the files in place
    /// (the GGUF shards when the model file has no experts section).  0 = the whole complement (--resident-experts).
    uint64_t resident_budget = 0;
    /// --mmap-experts: keep the experts in the model file mapping instead of a resident RAM copy.
    bool mmap_experts = false;
    /// --resident-cpu-experts: keep the experts the GPU cache does not hold in RAM.
    bool resident_cpu_experts = false;
    /// Page-lock the resident expert copy when the driver allows it.
    bool resident_pin = false;
    /// --resident-experts: keep the hottest experts that fit when the whole complement does not fit.
    bool resident_soft = false;
    uint64_t resident_headroom = 8ull << 30;   ///< RAM left free by a resident expert copy
    /// --no-pool: do not start the CPU expert pool.
    bool no_pool = false;
    /// --no-capture: run the layers directly instead of replaying captured graphs.
    bool no_capture = false;
    /// --prefill: prompt block geometry for models that take it.
    int64_t prefill_chunk = 0;
    bool prefill_auto = false;
    bool prefill_given = false;
    int64_t prefill_auto_max = 8192;
    bool prefill_auto_fit = false;
    /// --prefill-cpu-share: share of streamed prompt experts the CPU computes.
    double prefill_cpu_share = 0.6;
    bool prefill_cpu_share_given = false;
    /// --short-read N: read a fresh prompt part of at most N tokens through decode windows.
    int64_t short_read = 64;
    /// --prompt-cache-every N: also checkpoint every N fresh prompt tokens (0 = only at part boundaries).
    int64_t prompt_cache_every = 16384;
    /// --expert-profile-save FILE: write the learned expert placement at exit and periodically.
    std::string expert_profile_save;
    double expert_profile_save_min = 10.0;
    /// Slots of VRAM-resident experts.  **0 = off, and off is the default.**  Switching the cache on moves work off the
    /// CPU pool (the model's hit kernel).
    int expert_cache = 0;
    std::string kv;               ///< --kv: the KV storage, as each model names it (empty: the model's default)
    /// --rope-scaling, --rope-scale, --yarn-* ...: taken by the models that extend their context (halo/model/rope_flags.hpp)
    halo::model::RopeFlags rope;
    /// --kv-resident N: K/V streaming, N cells of each attention layer in VRAM and the rest in page-locked RAM (0: all in
    /// VRAM), for the models that take it
    int64_t kv_resident = 0;
    /// --mtp-kv fp16|int8: the dense drafter's own K/V in half the bytes (empty: the model's default)
    std::string mtp_kv;
    /// --mtp-window N: cells of context the dense drafter reads, its cache a ring of N + 15 (0: every cell, the default)
    int64_t mtp_window = 0;
    bool mtp_window_given = false;
    /// Control vectors on the residual stream, with llama.cpp's flags. None by default; --serve switches a loaded
    /// one per request.
    std::vector<std::pair<std::string, float>> cvec_files;
    int cvec_first = -1, cvec_last = -1;   ///< llama.cpp's defaults: 1 .. the last layer
    int cvec_mode = 1;                     ///< 0 = project, 1 = add (llama.cpp's default)
    int cvec_single = -1;                  ///< --cvec-dir single:L (project mode): layer L's direction everywhere
    /// --long-context (dense): the 262,144-cell profile, rotated 4-bit K and V with the drafter's int8 ring, for a task
    /// that needs the context and accepts the measured KLD cost (docs/precision/qwen38-27b.md); flags given win
    bool long_context = false;
    /// --draft-vocab FILE: the dense MTP drafter scores a head over the token ids the file lists (tools/draft_vocab),
    /// instead of the full head.  The verify pass still scores every row, so the output does not change.
    std::string draft_vocab;
    /// The engine's expert profile for the model (--expert-profile, else data/profiles/<key>.prof, cli::profile_key),
    /// or the --expert-profile-save file a start places from; empty means none.  A profile decides residency by routing
    /// frequency instead of by first use.
    std::string expert_profile;
    /// `--expert-cache auto` sizes the VRAM tier from what is free after the weights, the session and the KV state, minus
    /// this reserve for the graphs, the hit scratch and the head.
    int vram_reserve_mib = 700;
    bool vram_reserve_given = false;   // --vram-reserve-mib on the command line (no smaller automatic reserve)
    /// --vram-elastic: the VRAM expert cache in physical segments so `VRAM [mib]` can give VRAM back and take it again.
    bool vram_elastic = false;
    int64_t vram_segment_mib = 512;
    /// --grammar on|off: a request's "grammar" key is enforced on the sampled tokens (the vocabulary is read from the
    /// pack at start).  Off: the key is ignored and the decode loop pays one pointer test per window.
    bool grammar = false;
    /// --serve runs up to this many sequences at once, one token each per batch window (0 = off).  A request
    /// sent as `BGEN <slot> <max_new> ...` reads its prompt and its first token through the usual path, then
    /// continues in slot <slot> of the batch windows (`BT <slot> <id> [<id> ...]` lines, then `BDONE <slot> ...`).
    int batch = 0;
    bool resident_budget_given = false;  // --resident-budget-gib on the command line
    bool pool_affinity_given = false;    // --pool-affinity on the command line
    bool pool_workers_given = false;     // --pool-workers on the command line
    /// Stop when the model emits an end-of-turn token (the pack's own, or --eos-ids).
    bool stop_eos = false;
    /// --ram-reserve-mib: the RAM left free for the rest of the system (platform::ram_reserve); 0 turns the guard off.
    int64_t ram_reserve_mib = (int64_t) (halo::platform::kDefaultRamReserveBytes >> 20);
    std::vector<int64_t> eos_ids;
    /// --gpu: the cards this run uses (gpu_select.hpp); empty = GPU 0 alone.  --gpu-plan prints the choice and exits.
    std::string gpu;
    bool gpu_plan = false;
    std::string arch;                  ///< the --model file's architecture
    std::string ppl_base, ppl_out;     ///< --ppl-base, --ppl-out
    std::string model_name;            ///< the adapter's community-row name, for --gpu-plan
    std::string quality_flags;         ///< the flags the quality gate starts this model with, for --gpu-plan
    int quality_window = 1;            ///< the widest window the gate scores on this model (0: as the request asks)
    int plan_spec = 0;                 ///< the verify window this start would run, for --gpu-plan (0: plain decode)
    /// Speculative decoding with a verify window of this many tokens (the last accepted token and spec-1 drafts);
    /// 0 = plain decode.  `spec_oracle` drafts from a token file (the expected continuation, for the exactness test).
    int spec = 0;
    bool spec_given = false;           ///< --spec on the command line
    /// The suffix drafter (prompt lookup): when the text being written repeats an earlier stretch of the context (code
    /// edits, quoted input, tool-call JSON) by at least this many tokens, a window may hold what followed it there instead
    /// of the drafter's drafts, where the draft policy expects it to pay (halo/spec/draft_policy.hpp).  Read by the models
    /// that take --suffix-draft; 0 = the drafter only.
    int suffix_draft = 3;
    /// --mtp-max-t M: cap the drafter's own windows at M tokens (0 = --spec; prompt lookup may use --spec).
    int mtp_max_t = 0;
    std::string spec_oracle;
    bool diag_teacher = false;         ///< --diag-teacher: --spec-oracle's tokens go on whatever the picks
    bool diag_serial_prompt = false;       ///< --diag-serial-prompt: an adapter model reads its prompt one decode step at a time
    std::string diag_logits;               ///< --diag-logits FILE: an adapter model writes the logits of each decoded row
    std::vector<std::string> images;       ///< --image FILE ... with --image-at N: the picture's block goes before token N
    std::vector<int64_t> image_at;
    bool image_pad_given = false;
    int64_t image_pad_id = -1;             ///< --image-pad-id: the prompt token that stands for a picture's rows (--serve)
    int64_t video_pad_id = -1;             ///< the token that stands for a video group's rows: the pack's own, -1 for none
    /// Stay resident and take requests on stdin (see the --serve block in main).
    bool serve = false;
    bool generates = true;             ///< false: this run produces no tokens (a model flag says so)
    /// The vision path: keep a per-cell (t, h, w) rotary position table so --serve can take GENI requests (--vision and
    /// --vision-external).
    bool vision = false;
    /// --vision (not --vision-external): the image encoder runs in this process on the model's GPU.  It reads the
    /// model file's `vision/mmproj` section in place; its weights stay in pinned host memory; each ENC command borrows
    /// expert-cache slots, encodes in them and refills them.
    bool vision_in_engine = false;
    /// `--vision-weights resident|on-demand`: where the image encoder's weights wait between images.
    std::string vision_weights = "resident";
    /// --serve: how many conversation checkpoints to keep between requests (0 = every request reads its whole prompt
    /// again).  One is the GDN recurrence of the 36 layers, the QSA indexer tails and the PLE history (~118 MB of host
    /// RAM); the KV cache itself is positional and stays where it is.
    int prompt_cache = 6;
    int64_t conversation_cache_mib = 0; // opt-in host RAM for independent conversations
    int conversation_cache_slots = 4;
    int64_t conversation_cache_min_free_mib = 2560;
    int conversation_cache_min_tokens = 0;   ///< --serve: park only conversations of at least N tokens (0 = park every one)
    /// --serve: the folder of the disk tier (the server names one inside the model cache folder): a conversation
    /// that leaves the session or the RAM cache, and every one the process holds when it ends, is written there and
    /// read back when a prompt starts with it, after a restart too (conversation_store.hpp)
    std::string conversation_cache_dir;
    int64_t conversation_cache_disk_mib = 0;   ///< byte budget of the disk tier, least recently used first; above 0 turns it on
    /// --serve: a prompt read from token 0 is also checkpointed at its first turn boundary - the end of the system
    /// prompt, which every chat of the same client shares - when that is at least N tokens (0 = never)
    int64_t prompt_cache_root = 2048;
    /// --serve: the token that opens a chat turn (the pack's own, or --turn-token).  The last one in a prompt is where the chat's
    /// history ends and the new assistant turn begins, which is the checkpoint the next request can reuse.
    int64_t turn_token = -1;
    bool turn_token_given = false;
    /// The token of the role that opens the model's reply after turn_token (the template's TokenNames::reply_role; -1:
    /// none): a boundary that opens the reply is the new turn's header, never the chain's root.
    int64_t reply_role_token = -1;
    /// --serve (opt-in): the role token of a short turn the server puts right before the new assistant turn (the
    /// "system" of a trailing reasoning-effort turn).  When the turn before the last <|im_start|> opens with it,
    /// the checkpoint goes in front of that turn instead, so it holds the conversation and not the effort text.
    /// -1 = off (the checkpoint at the last <|im_start|>).
    int64_t tail_role_token = -1;
    /// A flag on in this start that changes the model's output: the flag as typed and the warning line that says how.
    struct LossyFlag {
        std::string flag, effect;
    };
    /// Filled by the model's finish_flags; the start warns about each and --serve reports them (INFO lossy=).
    std::vector<LossyFlag> lossy;
};

inline constexpr int kVramStallMib = 256;
inline constexpr int kVramFloorMib = 128;
inline int common_vram_floor_mib() { return halo::platform::gpu_memory_pages() ? kVramStallMib : kVramFloorMib; }

/// Values every model rejects before its adapter-specific range checks.
inline std::optional<int> validate_common_options(CommonOptions& o, int min_vram_reserve_mib) {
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

/// Parse the flags whose meaning and representation are shared by every model.
inline bool parse_common_flag(const std::string& a, model::FlagArgs& args, CommonOptions& o, int& code) {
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

/// Parse the expert-cache, prompt-chunking and control-vector flags shared by the expert models
/// (qwen4exp and mistral5). The dense qwen35 stack rejects these flags.
inline bool parse_expert_flag(const std::string& a, model::FlagArgs& args, CommonOptions& o, int& code) {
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
        // auto:N (N = 16384 or 32768) lets auto take chunks above 8192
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

}  // namespace halo::program
