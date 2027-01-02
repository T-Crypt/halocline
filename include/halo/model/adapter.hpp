// include/halo/model/adapter.hpp - the seam between the shared engine and one model.
//
// Shared code (core, kernels, tiers, cache, server) sees a model only through `ModelDesc` and this interface.
// Each model lives in src/models/<arch>/ and registers an adapter under its architecture name. Shared code
// never includes a model's headers, and models never include each other (tools/check_model_layering.sh).
#pragma once

#include "halo/core/checkpoint_regions.hpp"
#include "halo/kernels/cpu/pool.hpp"
#include "halo/kernels/sampler.hpp"
#include "halo/model/rope_flags.hpp"
#include "halo/program/grammar/tool_form.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace halo {
class GgufFile;
}
namespace halo::core {
struct ConversationKv;
}
namespace halo::program {
struct CommonOptions;
struct GpuCard;
struct MemoryProfile;
struct ProbeEnv;
}

namespace halo::model {

/// Geometry of the model as shared code needs it. A model fills what it has; the rest stays zero.
struct ModelDesc {
    std::string arch;
    int64_t n_layers = 0;
    int64_t n_embd = 0;
    int64_t n_vocab = 0;
    int64_t n_expert = 0;        ///< routed experts per layer
    int64_t n_expert_used = 0;   ///< router top-k
    int64_t n_ff_exp = 0;        ///< routed expert hidden width
    int64_t n_expert_shared = 0;
    int64_t context_length = 0;  ///< the longest context the model supports (0: not stated)
    bool prefill_first = false;  ///< drain scheduled prompt reads before decode windows
    /// ggml type id of the gate/up/down blobs of one routed expert, per layer (empty: read from the tensors).
    std::vector<int32_t> expert_gate_up_type;
    std::vector<int32_t> expert_down_type;
};

/// A per-token side table read from storage (a per-layer embedding or an Engram table).
struct SideTableSpec {
    enum class Kind { Ple, Engram };
    Kind kind = Kind::Ple;
    std::string tensor;          ///< tensor name in the pack
    int64_t row_values = 0;
    int64_t rows = 0;
};

/// Tokenizer source: where the vocabulary lives and which chat template family the server uses.
struct TokenizerSpec {
    std::string vocab_key;       ///< metadata key holding the token list
    std::string chat_format;     ///< server-side chat format name
};

/// Outcome of a model operation.
enum class Status { Ok, NotImplemented, Error, RamLimit, VramLimit };

struct Result {
    Status status = Status::Ok;
    std::string message;
    // RamLimit is a refusal before any forward work. Only this input leaves the batch.
    int batch_index = 0;
    bool ok() const { return status == Status::Ok; }
    bool ram_limit(size_t inputs = 1) const {
        return status == Status::RamLimit && !message.empty() && (size_t) batch_index < inputs;
    }
};

/// Model-owned load options carried by `LoadRequest::model_options`.
struct ModelLoadOptions {
    virtual ~ModelLoadOptions() = default;
};

struct LoadRequest {
    std::vector<std::string> paths;   ///< pack or GGUF shards
    std::string diag_dump;            ///< diagnostic: directory for per-layer tensor dumps (empty = off)
    int diag_tier_ram = -1;           ///< diagnostic: fixed RAM-tier experts per layer (-1 = sized from free memory)
    int diag_tier_vram = -1;          ///< diagnostic: fixed VRAM-tier experts per layer (-1 = sized from free memory)
    int64_t max_context = 0;          ///< --max-context, or the default every model shares
    int sessions = 1;                 ///< sessions the model will be asked for (--batch)
    bool vision = false;              ///< --vision: requests may carry images (each slot keeps buffers for one)
    bool vision_in_engine = false;    ///< --vision (not --vision-external): the image encoder runs in this process
    std::string vision_weights = "resident"; ///< --vision-weights: resident or on-demand encoder weights
    std::string expert_profile;       ///< the routing order of the experts (empty: the file's own order)
    int expert_cache = 0;             ///< VRAM expert slots over all layers (0 or -1: from the free memory)
    uint64_t resident_budget = 0;     ///< bytes the RAM tier may take (0: from the free memory)
    bool mmap_experts = false;        ///< --mmap-experts: use the file mapping instead of a resident RAM copy
    bool resident_cpu_experts = false; ///< --resident-cpu-experts: mirror non-cached experts in RAM
    bool resident_pin = false;        ///< page-lock the resident expert copy when possible
    bool resident_soft = false;       ///< --resident-experts: keep what fits when the complement does not
    uint64_t resident_headroom = 8ull << 30;   ///< RAM left free by a resident expert copy
    bool no_pool = false;             ///< --no-pool: do not start the CPU expert pool
    bool prefill_given = false;       ///< --prefill was given
    int64_t prefill_chunk = 0;        ///< --prefill tokens
    bool prefill_auto = false;        ///< --prefill auto
    int64_t prefill_auto_max = 8192;  ///< automatic block ceiling
    bool prefill_auto_fit = false;    ///< bare --prefill auto
    double prefill_cpu_share = 0.6;   ///< --prefill-cpu-share
    bool prefill_cpu_share_given = false;   ///< --prefill-cpu-share was given
    int adapt_every = 4;              ///< adaptive expert tier: a round every N decode windows (0: off)
    int adapt_swaps = 16;             ///< adaptive expert tier: most experts one round moves across layers (0: off)
    float adapt_decay = 0.7f;         ///< adaptive expert tier: usage multiplier after each round
    int pool_workers = 0;             ///< CPU pool workers (0: the machine's physical cores)
    kernels::cpu::PoolAffinity pool_affinity = kernels::cpu::PoolAffinity::All;
    bool pool_affinity_given = false;
    bool prompt_skip = true;          ///< a prompt's far rows may stop at the layer a model says is the last they matter to
    int vram_reserve_mib = 0;         ///< VRAM the main card leaves free beyond what the model needs (0: none)
    bool vram_elastic = false;        ///< --vram-elastic: segmented VRAM expert cache
    int64_t vram_segment_mib = 512;   ///< --vram-segment-mib: segment size for the elastic cache
    int spec = 0;                     ///< rows a decode window may hold (0 or 1: one)
    bool draft = false;               ///< run the drafter the pack carries, if any
    int drafter_device = -1;          ///< diagnostic: the CUDA device it runs on (-1: the main card)
    std::string profile_dir;          ///< the engine's data/profiles, where a model finds the files its name keys
    int draft_experts = 32;           ///< the drafter's routed experts each stage keeps (0: all)
    bool diag_tier_frozen = false;    ///< diagnostic: the VRAM tier keeps what it holds, no bus copy and no promotion
    std::string kv;                   ///< --kv: the KV storage as the model names it, checked by its flags (empty: default)
    std::shared_ptr<const ModelLoadOptions> model_options;   ///< model-owned load options set by the adapter
    RopeFlags rope;                   ///< the rope scaling flags, for a model that takes them (rope_flags.hpp)
    int64_t kv_resident = 0;          ///< --kv-resident: K/V cells per attention layer kept in VRAM (0: all)
    std::string mtp_kv;               ///< --mtp-kv: the dense drafter's own K/V ("fp16" or "int8"; empty: the model's default)
    int64_t mtp_window = 0;           ///< --mtp-window: cells of context the dense drafter reads (0: every cell)
    std::string draft_vocab;          ///< --draft-vocab: the MTP drafter's token subset (empty: the full head)
    std::vector<std::pair<std::string, float>> cvec_files;   ///< --control-vector files and scales
    int cvec_first = -1, cvec_last = -1;   ///< --control-vector-layer-range
    int cvec_mode = 1;                     ///< 0 = project, 1 = add
    int cvec_single = -1;                  ///< project mode: one direction layer everywhere
};

struct DecodeRequest {
    const int32_t* tokens = nullptr;  ///< window of tokens, row 0 is the next position
    int n_tokens = 0;
    int64_t pos = 0;
    int32_t* next_token = nullptr;    ///< greedy token after the window's last row (optional)
    /// The pick after each row (optional, [n_tokens]). The window's rows then stay until a later call starts at an earlier
    /// position, which drops those past it.
    int32_t* row_tokens = nullptr;
    float* logits = nullptr;          ///< n_vocab logits after the window's last row (optional)
    const kernels::SamplerParams* sampling = nullptr;   ///< how next_token is drawn (null: greedy)
    const int32_t* history = nullptr; ///< per row, the last `history_len` tokens the pick follows (host), for the penalties
    int history_len = 0;
    /// Rows 1 .. n_tokens-1 are the drafts the session's own drafter left last (draft_end), in order. A sampled window may
    /// then keep each by the drafter's proposal (speculative sampling) instead of comparing it with its own draw.
    bool drawn_drafts = false;
};

struct PrefillRequest {
    const int32_t* tokens = nullptr;
    int n_tokens = 0;
    int64_t pos = 0;
    /// Positions between these tokens and the read's stop, -1 unknown. State is saved or resumed only at that stop: a model
    /// may leave rows further back short of its last layers.
    int64_t rows_after = -1;
    std::function<void(int)> progress;   ///< optional: called with the tokens of this request read so far
    std::function<void(int)> live;       ///< optional: an estimate of the same, from a driver thread, inside a chunk
    std::function<bool()> stop;          ///< optional: true ends the read at a chunk's end; nothing can continue from there
    int total_tokens = 0;                ///< what the whole prompt still has to read, this part included: sizes the workspaces
    bool more = false;                   ///< another part follows: the workspaces stay until end_prompt()
};

/// The merged tokens of an encoded picture or video group: `nx` across, `ny` down (0: placed as a sequence).
struct ImageGrid {
    int nx = 0, ny = 0;
};

/// Model-owned per-conversation state (recurrent state, KV, windows).
class ModelSession {
public:
    virtual ~ModelSession() = default;
    virtual Result decode_window(const DecodeRequest& r) = 0;
    virtual Result prefill_chunk(const PrefillRequest& r) = 0;
    /// Total row budget for one prefill across distinct sessions. Zero keeps prompt reads inline.
    virtual int prefill_batch_rows() const { return 0; }
    virtual Result prefill_batch(ModelSession* const*, const PrefillRequest*, int) {
        return {Status::NotImplemented, "this model does not batch prompt reads"};
    }
    /// The rows a decode_batch call holds in all; 0: this model's sessions do not batch their windows.
    virtual int batch_rows() const { return 0; }
    /// The windows reqs[0..n) of the distinct sessions[0..n) (sessions of one model, this one among them) as one batch, the
    /// model's weights read once: each session ends as after its own decode_window(reqs[i]). The windows' rows total at most
    /// batch_rows().
    virtual Result decode_batch(ModelSession* const* sessions, const DecodeRequest* reqs, int n) {
        for (int i = 0; i < n; ++i)
            if (Result r = sessions[i]->decode_window(reqs[i]); !r.ok()) return r;
        return {};
    }
    /// Takes the memory the session will hold (expert tiers), so the first request does not wait for it.
    virtual Result prepare() { return {}; }
    /// The prompt is read: workspaces a part kept with `more` go back.
    virtual void end_prompt() {}
    /// A logit bias (device copy, n_vocab floats) for the next draws; null clears it.
    virtual Result set_logit_bias(const float* bias) { (void) bias; return {Status::NotImplemented, "this model takes no logit bias"}; }
    /// Draws the token of row `row` of the last decoded window again under `bias` (n_vocab floats): the grammar's mask.
    virtual Result resample_row(int row, const float* bias, int32_t& token) { (void) row; (void) bias; (void) token; return {Status::NotImplemented, "this model cannot draw again"}; }
    /// The rows a decode window may hold; 1 when the session drafts nothing.
    virtual int max_window() const { return 1; }
    virtual void set_mtp_enabled(bool) {}
    /// A control vector loaded for this model (its state is the model's, not the model_id's): prompt batching is off.
    virtual bool cvec_loaded() const { return false; }
    virtual void cvec_enable(bool) {}
    /// Batch windows cap their drafts with each slot's cumulative acceptance threshold and row budget.
    virtual bool batch_cumulative_drafts() const { return false; }
    /// Shared verify-state slots available to one batch window (0: no shared state capture).
    virtual int batch_state_slots() const { return 0; }
    /// Whether the engine may fill a window with prompt-lookup drafts (CommonOptions::suffix_draft) in place of the
    /// drafter's: any window's rows are verified the same way, so only speed changes.
    virtual bool copy_drafts() const { return false; }
    /// Whether the session's drafter draws its drafts from its own distribution (a block drafter); an MTP drafter keeps
    /// argmax drafts.  The serve engine gates DraftPolicy's drawn window rule on this and kernels::may_draw_drafts.
    virtual bool block_drafter() const { return false; }
    /// Starts `n` drafts (at most max_window() - 1) after `anchor`, the token at position `pos`. The rows of the last window
    /// before `pos` were accepted.
    virtual Result draft_begin(int32_t anchor, int64_t pos, int n) { (void) anchor; (void) pos; (void) n; return {Status::NotImplemented, "this model has no drafter"}; }
    /// draft_begin for `count` sessions of this model (peers[i] after anchors[i] at pos[i], n[i] drafts), in one pass where
    /// the model can; each session's draft_end then reads its own.  The default starts each in turn.
    virtual Result draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
        for (int i = 0; i < count; ++i)
            if (Result r = peers[i]->draft_begin(anchors[i], pos[i], n[i]); !r.ok()) return r;
        return {};
    }
    /// The drafts draft_begin started: `n` tokens and each one's estimated chance of acceptance, at most `max_n`.
    virtual Result draft_end(int32_t* ids, float* conf, int max_n, int& n) { (void) ids; (void) conf; (void) max_n; (void) n; return {Status::NotImplemented, "this model has no drafter"}; }
    /// Rows row0..row0+n of the last decoded window: picks[t]'s log probability and the row's `top` likeliest tokens,
    /// kernels::kLogprobStride floats a row to the host `out` (halo/kernels/logprobs.hpp).
    virtual Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) { (void) row0; (void) n; (void) picks; (void) top; (void) out; return {Status::NotImplemented, "this model keeps no logits"}; }
    /// The logits of row `row` of the last decoded window (n_vocab floats).
    virtual Result copy_logits(int row, float* out) { (void) row; (void) out; return {Status::NotImplemented, "this model keeps no logits"}; }
    /// A short fresh prompt part may be read through decode windows (`--short-read`).
    virtual bool supports_short_read() const { return false; }
    /// The engine may checkpoint every N fresh prompt tokens (`--prompt-cache-every`).
    virtual bool supports_periodic_checkpoints() const { return false; }
    /// Largest prompt chunk the model handles as one prefill span (0: no span preference).
    virtual int64_t prefill_span_tokens() const { return 0; }
    /// Saves the learned expert placement as an expert profile (`--expert-profile-save`).
    virtual Result save_expert_profile(const std::string& path) {
        (void) path;
        return {Status::NotImplemented, "this model has no adaptive expert profile"};
    }
    /// low: the VRAM the session can give back goes back to the driver; else it is taken again. The slots it holds now,
    /// left at -1 by a session with no cache to lend (it answers ok and SLEEP goes on to the driver). Without this the
    /// model cannot sleep.
    virtual Result set_low_memory(bool low, int64_t& expert_slots) { (void) low; (void) expert_slots; return {Status::NotImplemented, "this model cannot give VRAM back"}; }
    /// What the session leaves free on the main card from now on (`mib` < 0: the start's reserve), through prompts and
    /// images too; its VRAM use is resized to that now. The slots it holds now.
    virtual Result set_vram_reserve(int64_t mib, int64_t& expert_slots) { (void) mib; (void) expert_slots; return {Status::NotImplemented, "this model cannot give VRAM back"}; }
    /// The running state at position `pos`: what cannot be rewound. Positional state stays valid below it.  Its size, which
    /// a checkpoint's host buffer takes, and the device regions it lives in (packed in this order into the checkpoint's
    /// bytes, the same list whatever the position) with the stream the session works on: the shared engine copies them
    /// (halo/core/checkpoint_transfer.hpp).  `save`: a checkpoint is about to be taken at `pos`; the session brings its
    /// state to `pos` first, or refuses.
    virtual size_t running_bytes() const { return 0; }
    virtual Result running_state(int64_t pos, bool save, core::RunningState& s) { (void) pos; (void) save; (void) s; return {Status::NotImplemented, "this model keeps no checkpoint"}; }
    /// The regions of running_state() hold a checkpoint's bytes again, `head` (its size as running_state gave it) the host
    /// part saved with them: the session's own record of them follows.
    virtual Result running_restored(int64_t pos, const uint8_t* head) { (void) pos; (void) head; return {}; }
    /// The positional state below `positions`, one entry per layer that holds any, in the store's K/V form: a layer's
    /// `page_size` is the positions behind one of its rows, `cells` its rows times that.  What a conversation parked
    /// out of VRAM takes along; a store cuts it at any position, so restore takes what a cut left.
    virtual size_t cells_bytes(int64_t positions) const { (void) positions; return 0; }
    /// Whether save_cells can write this session's cells at all: a cache whose cell for a position lives at that position
    /// modulo a ring's size has no linear image a store can cut, so its conversation is read again instead of parked.
    virtual bool parks_cells() const { return true; }
    virtual Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) { (void) kv; (void) positions; return {Status::NotImplemented, "this model keeps no cells"}; }
    virtual Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) { (void) kv; (void) positions; return {Status::NotImplemented, "this model keeps no cells"}; }
    /// A restore reports the rows it is about to overwrite; a session that tracks dirty cache extents raises its
    /// clearing bound. The default does nothing; a session with a reset-extent guard overrides it.
    virtual void raise_dirty_bounds(int64_t) {}
    /// The tokens the session holds from now on, position by position (a restored conversation's).
    virtual Result set_history(const int32_t* tokens, int64_t n) { (void) tokens; (void) n; return {}; }
    /// What `PROBE rates` measures this model's paths with (after prepare).
    virtual Result probe_env(program::ProbeEnv& env) { (void) env; return {Status::NotImplemented, "this model has no probe"}; }
    /// `PROBE adapt ...`: reset the adaptive expert tier to its start placement and apply live settings. Returns the
    /// `PROBE end adapt ...` reply line.
    virtual Result probe_adapt(const std::string& cmd, std::string& reply) {
        (void) cmd;
        (void) reply;
        return {Status::NotImplemented, "this model has no adaptive tier probe"};
    }
    /// Conversations shorter than this are cheaper to read again than to keep on disk.
    virtual int64_t disk_min_tokens() const { return 8192; }
    /// The routed experts of decode so far: `lookups` the main card or the CPU served, `hits` the main card's share of
    /// those, `offloaded` what a bus copy or another card served, `files` those of `lookups`
    /// read from the file.
    struct ExpertCounts { int64_t hits = 0, lookups = 0, offloaded = 0, files = 0; };
    virtual ExpertCounts expert_counts() const { return {}; }
    /// Device time spent restoring rejected rows during the last decode_window or draft_begin/draft_end pair.
    virtual float last_restore_ms() const { return 0; }
    /// Facts for the engine's INFO lines once the session is prepared: `key=value` words.
    virtual std::string info_words() const { return {}; }
    /// An encoded picture: `n_rows` embedding rows of the model's width (the encoder's whole block), and its grid of
    /// merged tokens when the model places rows by it (else {0, 0}). Rows with no vision support leave the default.
    virtual Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, ImageGrid& grid) {
        (void) data; (void) bytes; (void) rows; (void) n_rows; (void) grid;
        return {Status::NotImplemented, "this model takes no images"};
    }
    /// For a model whose encoder reads the shared preprocessor's patches (halo/vision/preprocess.hpp and video.hpp):
    /// one picture's [n][768] or one two-frame video group's [n][1536] patch rows, in merge order, of a w x h canvas,
    /// to n / 4 embedding rows.  What lets the server send it video.
    virtual Result encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) {
        (void) patches; (void) w; (void) h; (void) rows;
        return {Status::NotImplemented, "this model reads no video"};
    }
    virtual bool reads_patches() const { return false; }
    /// An image's embedding rows may sit on pad tokens separated by break/end tokens; false: one contiguous
    /// pad run per picture (the original layout).
    virtual bool images_spread() const { return false; }
    /// A request's pictures are encoded: the encoder gives its memory back.
    virtual void images_done() {}
    /// Feeds `n_rows` embedding rows (from encode_image) at positions pos.. instead of token embeddings; `grid` as
    /// encode_image gave it.
    virtual Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, ImageGrid grid) {
        (void) rows; (void) n_rows; (void) pos; (void) grid;
        return {Status::NotImplemented, "this model takes no images"};
    }
    /// INFO start-line media ceiling words for this model's in-engine encoder (empty: the shared preprocessor's).
    virtual std::string vision_media_words() const { return {}; }
};

/// A loaded model: weights resolved, ready to make sessions.
class LoadedModel {
public:
    virtual ~LoadedModel() = default;
    virtual const ModelDesc& desc() const = 0;
    /// The context the loaded model runs with, when it sizes that itself (0: the caller's --max-context stands).
    virtual int64_t context() const { return 0; }
    virtual Result make_session(std::unique_ptr<ModelSession>& out) = 0;
};

/// The texts of the model's own tokens in the pack's vocabulary: the defaults of --eos-ids, --turn-token, --image-pad-id,
/// and a video group's pad ("" for a model that reads no video).
struct TokenNames {
    std::vector<std::string> eos;
    std::string turn;
    std::string image_pad;
    std::string video_pad;
    /// The role word after `turn` that opens the model's own reply (empty: the turn token opens no reply).
    std::string reply_role;
    std::string think_open = "<think>";
    std::string think_close = "</think>";
};

class FlagArgs;

class ModelAdapter {
public:
    virtual ~ModelAdapter() = default;
    /// Architecture name: the pack `meta.arch` and the GGUF `general.architecture`.
    virtual const char* arch() const = 0;
    /// Refuses a file that is not this model; empty string when it is.
    virtual std::string validate(const GgufFile& meta) const = 0;
    /// Geometry from the file's metadata.
    virtual ModelDesc describe(const GgufFile& meta) const = 0;
    virtual Result load(const LoadRequest& req, std::unique_ptr<LoadedModel>& out) const = 0;
    /// The file names under data/profiles the engine ships for the pack `key` ("<arch>-<layers>x<experts>") names; the
    /// start refuses when one is missing. Empty for a pack the engine ships no profile for.
    virtual std::vector<std::string> shipped_profiles(const std::string& /*key*/) const { return {}; }
    virtual std::vector<SideTableSpec> side_tables(const ModelDesc&) const { return {}; }
    virtual TokenizerSpec tokenizer_spec() const = 0;
    /// A model with its own start and serving runs them here to the exit code; nullopt: the shared server runs load()'s sessions.
    virtual std::optional<int> run(program::CommonOptions& o, std::vector<program::GpuCard>& cards) const {
        (void) o; (void) cards;
        return std::nullopt;
    }
    /// The verify window a start with these flags runs (0: plain decode), once finish_flags() has run.
    virtual int planned_spec(const program::CommonOptions& o) const;
    /// The flags the quality gate starts this model with, space separated.
    virtual const char* quality_flags() const { return ""; }
    /// The model's name as a community benchmark row records it; empty for a model that has none.
    virtual const char* model_name() const { return ""; }
    /// The widest window the gate scores on this model; 0 takes what the request asks.
    virtual int quality_window() const { return 1; }
    virtual TokenNames token_names() const = 0;
    /// The pre-tokenizer's name in the pack's tokenizer.json and its rule.
    struct PreTokenizer {
        const char* name = "";
        void (*split)(const char* text, size_t size, std::vector<size_t>& ends) = nullptr;
    };
    virtual PreTokenizer pretokenizer() const = 0;
    virtual program::grammar::ToolForm tool_form() const = 0;
    /// --gpu-plan's memory section: a dry run of this model's start from the pack's tables (its meta and index
    /// sections alone; no weight byte is read and the card is not opened for weights).  `free_bytes` is the card's
    /// free VRAM read by the caller.  Fills `out` and returns true, or returns false with `err` set.
    virtual bool plan_memory(const program::CommonOptions& /*o*/, const std::string& /*path*/, uint64_t /*free_bytes*/,
                             program::MemoryProfile& /*out*/, std::string& /*err*/) const {
        return false;
    }
    /// The options object of this model: the common flags and its own.
    virtual std::unique_ptr<program::CommonOptions> make_options() const;
    /// Takes a flag outside the common set; false when this model has no such flag. `code`: an exit code for a bad value.
    virtual bool parse_flag(const std::string& name, FlagArgs& args, program::CommonOptions& o, int& code) const {
        (void) name; (void) args; (void) o; (void) code;
        return false;
    }
    /// After the last flag: what the model's flags imply; an exit code when they conflict.
    virtual std::optional<int> finish_flags(program::CommonOptions& o) const { (void) o; return std::nullopt; }
    /// Copies this model's options into the shared load request. Only a model with its own option fields overrides it.
    virtual void fill_load_request(const program::CommonOptions& o, LoadRequest& req) const {
        (void) o;
        (void) req;
    }
};

/// Registry of adapters by architecture name. Registration is explicit (`models::register_builtin_models()`
/// from the program's main), so linking order never decides what exists.
void register_adapter(std::unique_ptr<ModelAdapter> a);
/// Null when no adapter has that architecture.
const ModelAdapter* find_adapter(const std::string& arch);
std::vector<std::string> adapter_names();
/// Why no adapter serves `arch`: a Halocline model this build left out (what the build holds and the option that adds
/// it), or an architecture Halocline does not have.
std::string unavailable_architecture(const std::string& arch);
/// The adapter for a file's `general.architecture`, or null with `err` set.
const ModelAdapter* adapter_for(const GgufFile& meta, std::string& err);
/// Replaces the old architecture guard: empty when the file belongs to a registered model and validates.
std::string check_architecture(const GgufFile& meta);

}  // namespace halo::model
