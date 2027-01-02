// src/program/serve/session_engine.cpp - the shared server over a model's ModelSession: one token per window.
#include "session_engine.hpp"

#include "batch_plan.hpp"
#include "prompt_batch.hpp"
#include "decode_loop.hpp"
#include "draw_window.hpp"
#include "halo/core/diag.hpp"
#include "halo/core/device.hpp"
#include "halo/program/community_row.hpp"
#include "halo/program/conv_cache.hpp"
#include "halo/program/probe_rates.hpp"
#include "halo/protocol.hpp"
#include "halo/spec/draft_policy.hpp"
#include "halo/vision/ffmpeg_api.hpp"
#include "halo/vision/video.hpp"

#include <iterator>
#include <sstream>

namespace halo::program::serve {

namespace {

constexpr int32_t kEmbeddingsMagic = 0x31455653;
constexpr int kInlineReadChunk = 512;
constexpr double kInlineDecodeShare = 0.5;
constexpr double kInlineTargetMs = 75.0;
class SessionRuntime;
struct SlotWin;

/// The drafts to ask for the next window: up to one more than the window just verified used (at least 2), so a chained
/// drafter's long window grows a row at a time where its drafts pay.  A block drafter makes its whole block in one pass and
/// offers every draft of it; the drafts read back are as many as the session made.
int drafts_ahead(int T, int most) { return std::clamp(std::max(T, 2), 1, most - 1); }

/// The drafts a scheduler asks the drafter for next: the width the policy expects to verify from its calibrated
/// state on `chance[0..n-1]` minus one, at least one while `max_mtp > 1`, and one row wider after a fully accepted
/// window so a chained drafter can grow where its drafts pay.  `max_mtp` is the MTP window cap (1 + drafts).
int drafts_to_request(const halo::spec::DraftPolicy& pol, const float* chance, int n, int t_used, int accepted,
                      int max_mtp) {
    if (max_mtp <= 1 || halo::spec::DraftPolicy::kMaxT <= 1) return 0;
    const int cap = std::min(max_mtp - 1, halo::spec::DraftPolicy::kMaxT - 1);
    if (cap <= 0) return 0;
    if (chance == nullptr || n <= 0) return std::min(2, cap);
    const int expected = pol.window(chance, n);
    int want = std::min(cap, std::max(1, expected - 1));
    if (t_used > 1 && accepted >= t_used - 1) want = std::min(cap, std::max(want, t_used));
    return want;
}

/// A picture's (or a video group's) embedding rows, placed at prompt position `at`, and its grid.
struct Block {
    int64_t at = 0;
    std::vector<float> rows;
    int n_rows = 0;
    halo::model::ImageGrid grid;
    /// Pad positions of a picture whose pad tokens are separated by break/end tokens; empty: contiguous.
    std::vector<int64_t> positions;
    int64_t end() const { return positions.empty() ? at + n_rows : positions.back() + 1; }
};

class SessionRuntime final : public Runtime {
public:
    SessionRuntime(CommonOptions& options, halo::core::ModelFile& file, std::string& error,
                   halo::model::LoadedModel& model, const halo::model::TokenNames& names)
        : Runtime(options, file, error, model.desc().n_vocab, vocab_), model_(model),
          think_open_(names.think_open), think_close_(names.think_close) {}

    int init_before_input() override {
        const int slots = std::max(o.batch, 1);
        sessions_.resize((size_t) slots);
        for (auto& s : sessions_) {
            const halo::model::Result r = model_.make_session(s);
            if (!r.ok()) { halo::log::error("halo serve", "%s", r.message.c_str()); return 1; }
        }
        if (const halo::model::Result r = sessions_[0]->prepare(); !r.ok()) {
            halo::log::error("halo serve", "%s", r.message.c_str());
            return 1;
        }
        reads_.prefill_first = model_.desc().prefill_first;
        // one policy for the solo windows and one for the batch windows, whose rounds cost differently; a model with
        // cumulative drafts (Mistral 5) keeps one per slot instead
        const halo::spec::DraftCosts costs = o.draft_costs == "fixed" ? halo::spec::DraftCosts::DenseFixed
                                                                      : halo::spec::DraftCosts::Measured;
        policy.emplace(session().max_window(), 0.03, costs);
        bpolicy.emplace(session().max_window(), 0.03, costs);
        slot_policy_.reserve((size_t) std::max(o.batch, 1));
        if (sessions_[0]->batch_cumulative_drafts())
            for (int i = 0; i < std::max(o.batch, 1); ++i) slot_policy_.emplace_back(session().max_window(), 0.03, costs);
        if (lookup_on()) sfx.emplace(std::max(1, o.suffix_draft), 64, (size_t) o.max_context + 4096);
        if (o.batch > 0) {
            bs.resize((size_t) o.batch);
            slot_sampling_.resize((size_t) o.batch);
        }
        conversations.emplace((size_t) o.conversation_cache_mib << 20, (size_t) o.conversation_cache_slots);
        if (o.conversation_cache_disk_mib > 0) {
            const auto t0 = Clock::now();
            std::string text = "halo conversation state " + model_.desc().arch + " vision_in_engine " + (o.vision_in_engine ? "1" : "0");
            if (const std::string rope = halo::model::rope_flag_words(o.rope); !rope.empty()) text += " " + rope;
            // a drafter's own cache: an image of another format is not this run's, and a window's ring has none
            if (!o.mtp_kv.empty()) text += " mtp_kv " + o.mtp_kv;
            if (o.mtp_window > 0) text += " mtp_window " + std::to_string((long long) o.mtp_window);
            const uint64_t identity = halo::core::conversation_store_hash_file(
                o.model, halo::core::conversation_store_hash(text.data(), text.size(), 1));
            std::string de;
            if (o.prompt_cache <= 0) {
                halo::log::warn("halo serve", "conversation cache on disk off: --prompt-cache 0");
            } else if (!disk.open(o.conversation_cache_dir, identity, (uint64_t) o.conversation_cache_disk_mib << 20, de)) {
                halo::log::warn("halo serve", "conversation cache on disk off: %s", de.c_str());
            } else {
                conversations->set_spill(true);
                const auto st = disk.stats();
                halo::log::info("halo serve", "conversation cache on disk: %s, %zu conversations of this model "
                                  "(%.2f GiB), budget %lld MiB, indexed in %.0f ms", o.conversation_cache_dir.c_str(),
                                  st.files, (double) st.bytes / 1073741824.0, (long long) o.conversation_cache_disk_mib,
                                  std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            }
        }
        if (o.grammar) {   // the token texts the grammar walks, read from the pack's tokenizer files
            std::vector<uint8_t> vj, tj;
            std::string gerr;
            halo::program::grammar::PackVocab pv;
            std::vector<int32_t> ends(o.eos_ids.begin(), o.eos_ids.end());
            if (!halo::core::read_range(model_file.range("tokenizer/vocab.json"), vj, gerr) ||
                !halo::core::read_range(model_file.range("tokenizer/token_type.json"), tj, gerr) ||
                !halo::program::grammar::vocab_from_pack(std::string_view((const char*) vj.data(), vj.size()),
                                                           std::string_view((const char*) tj.data(), tj.size()),
                                                           (size_t) n_vocab, ends, pv, gerr, think_open_,
                                                           think_close_)) {
                halo::log::error("halo serve", "--grammar on: %s", gerr.c_str());
                return 2;
            }
            vocab_ = std::move(pv);
        }
        return 0;
    }
    // the pack's quantization label and the PCI bus ids of the cards this engine computes on, primary first: what a
    // benchmark row records
    std::string identity_words() const {
        const halo::core::Json* nm = model_file.meta().get("name");
        std::string ids;
        if (std::string bus; halo::core::device_pci_bus_id(0, bus)) ids = bus;
        return "quant=" + halo::program::pack_quant_label(nm != nullptr && nm->is_string() ? nm->s : std::string()) +
               " gpus=" + ids + " ";
    }
    int init_after_input() override {
        reserve_checkpoints();
        for (auto& s : sessions_)
            if (const halo::model::Result r = s->prepare(); !r.ok()) {
                halo::log::error("halo serve", "%s", r.message.c_str());
                return 1;
            }
        start_guard();
        // whether the in-engine encoder reads video: FFmpeg found, for a model that reads the shared patches
        if (o.vision_in_engine && sessions_[0]->reads_patches()) std::printf("%s\n", halo::vision::video_line().c_str());
        // the ceilings that encoder charges for a picture and a video, on the INFO line the server reads its other
        // facts from. A counted prompt needs the room before anything is encoded, and these are the options the encode
        // sites build, so they hold whether or not the weights are in memory yet.
        std::string start_words = identity_words() + sessions_[0]->info_words();
        if (batches_prompts()) start_words += " batch_prefill=1";
        if (o.vision_in_engine) {
            const std::string vw = sessions_[0]->vision_media_words();
            start_words += " " + (vw.empty() ? halo::vision::media_words(halo::vision::Geometry{},
                                                                         halo::vision::VideoOptions{})
                                              : vw);
        }
        std::printf("INFO %s\n", start_words.c_str());
        std::printf("READY %lld stop\n", (long long) o.max_context);
        std::fflush(stdout);
        return 0;
    }
    void print_info() override {
        const std::string slots = o.batch > 0 ? " batch_slots=" + std::to_string(o.batch) + " slot_cache=" +
                                                    std::to_string(o.prompt_cache > 0 ? 1 : 0) + " slot0_solo=1 solo_any_slot=1"
                                              : std::string();
        const int lookup = lookup_on() ? o.suffix_draft : 0;
        std::printf("INFO logit_bias=%lld context=%lld spec=%d mtp_max=%d lookup=%d%s engine=" HALO_VERSION "\n",
                    (long long) n_vocab, (long long) o.max_context, o.spec, o.mtp_max_t, lookup, slots.c_str());
    }
    struct SfxProposal {
        bool ready = false, lookup = false;
        int k = 0, match = 0, t = 1;
    };
    bool next_batch_window() override;
    bool batches_prompts() {
        return o.batch > 1 && prompt_batch_rows() >= o.batch && !sessions_[0]->cvec_loaded();
    }
    int prompt_batch_rows() const { return sessions_[0]->prefill_batch_rows(); }
    void end_prompt(int b) { sessions_[(size_t) b]->end_prompt(); }
    halo::model::Result read_prompts(std::span<const PromptSlice> parts);
    bool save_prompt(int b, ConvCheckpoint& ck);
    void slot_window_begin(int b, SlotWin& w, int limit, int cap_t = 0, const SfxProposal* sfx_hint = nullptr);
    bool slot_window_finish(int b, SlotWin& w);
    bool slot_window_accept(int b, SlotWin& w);
    bool slot_window_end(int b, SlotWin& w);
    void script_command(const std::string&) override {
        std::printf("ERR BSCRIPT: this model's slots take no scripts\n");
        std::fflush(stdout);
    }
    void probe_command(const std::string& line, std::string& e) override {
        halo::program::ProbeEnv env;
        if (const halo::model::Result r = session().probe_env(env); !r.ok()) { e = "PROBE: " + r.message; return; }
        if (line.rfind("PROBE set ", 0) == 0) {   // PROBE set workers=K: a live value for the next requests
            std::istringstream kvs(line.substr(10));
            for (std::string kv; kvs >> kv;) {
                const int v = kv.rfind("workers=", 0) == 0 ? std::atoi(kv.c_str() + 8) : -1;
                if (v >= 1 && env.pool) env.pool->set_active_workers(v);
                else if (v >= 1 && env.set_host_workers) env.host_active_workers = env.set_host_workers(v);
                else e = "PROBE: bad setting " + kv;
            }
            if (e.empty()) {
                const int active = env.pool ? env.pool->active_workers() : env.host_active_workers;
                std::printf("PROBE end workers=%d\n", active);
            }
        } else if (line == "PROBE rates") {
            halo::program::probe_rates(env, stdout, e);
        } else if (line == "PROBE adapt" || line.rfind("PROBE adapt ", 0) == 0) {
            std::string reply;
            const halo::model::Result r = session().probe_adapt(line, reply);
            if (!r.ok()) {
                e = r.message;
            } else {
                ckd_finish();
                live.clear();
                live_imgs.clear();
                live_ok = false;
                checks.clear();
                cvec_cached = false;
                if (conversations) {
                    while (conversations->size() > 0) (void) conversations->take(0);
                }
                std::printf("%s\n", reply.c_str());
            }
        } else {
            e = "PROBE: expected PROBE rates, PROBE set or PROBE adapt";
        }
    }
    // VRAM <mib>: the session leaves that much free from now on; VRAM alone: the start's reserve.  One reply line.
    bool vram_command(const std::string& cmd, std::string& e, bool, std::string* reply) override {
        const bool bare = cmd.find_first_not_of(' ', 4) == std::string::npos;
        char* end = nullptr;
        const long long parsed = bare ? (long long) o.vram_reserve_mib : std::strtoll(cmd.c_str() + 4, &end, 10);
        if (!bare && (end == cmd.c_str() + 4 || parsed < 0)) { e = "expected: VRAM [reserve_mib]"; return false; }
        if (parsed < vram_floor_mib()) {
            e = "VRAM: a reserve below " + std::to_string(vram_floor_mib()) + " MiB is too small for what is allocated "
                "after loading; the smallest safe value is " + std::to_string(vram_floor_mib());
            return false;
        }
        int64_t slots = 0;
        if (const halo::model::Result r = session().set_vram_reserve(bare ? -1 : parsed, slots); !r.ok()) {
            e = r.message;
            return false;
        }
        return memory_reply(parsed, slots, reply);
    }
    void sleep_command(bool down, std::string& e) override {
        std::string reply;
        int64_t slots = -1;
        if (const halo::model::Result r = session().set_low_memory(down, slots); !r.ok()) {
            e = r.message;
            return;
        }
        memory_reply(down ? 1024 : o.vram_reserve_mib, slots, &reply);
        std::fputs(reply.c_str(), stdout);
    }
    void save_profile(const char* why) {
        if (o.expert_profile_save.empty() || sessions_.empty()) return;
        const halo::model::Result r = sessions_[0]->save_expert_profile(o.expert_profile_save);
        if (r.ok()) halo::log::info("halo serve", "expert profile saved to %s (%s)", o.expert_profile_save.c_str(), why);
        else halo::log::warn("halo serve", "the expert profile was not saved: %s", r.message.c_str());
        profile_saved_at = Clock::now();
    }
    void between_requests(const std::string&) override {
        if (!o.expert_profile_save.empty() && o.expert_profile_save_min > 0 &&
            Clock::now() - profile_saved_at >= std::chrono::duration<double>(o.expert_profile_save_min * 60.0))
            save_profile("periodic");
    }
    void at_exit() override { save_profile("exit"); }
    Flow run_request() override;
    void enc_command(const std::string& cmd) override;
    // The conversations the engine holds go to the disk tier when no stored copy reaches them: the RAM tier's at exit,
    // the solo session's and every idle slot's.
    int64_t disk_min_tokens() const override { return sessions_[0]->disk_min_tokens(); }
    size_t spill_to_disk(bool at_exit, size_t limit) override {
        ckd_finish();   // a turn checkpoint's state may still be on its way to the host
        if (!sessions_[0]->parks_cells()) return 0;   // a drafter's ring has no image to store
        size_t written = 0;
        if (at_exit)
            while (conversations->size() > 0) {
                halo::core::SavedConversation s = conversations->take(conversations->size() - 1);
                const size_t n = s.live.ids.size();
                if (disk_has(s.live.ids, s.live.imgs, s.checkpoints, s.cvec)) continue;
                if (disk.put(std::move(s), kDiskQueueCap)) ++written;
                else if (n > 0) halo::log::warn("halo serve", "conversation cache: %zu tokens not written to disk", n);
            }
        const uint64_t floor = std::max<uint64_t>((uint64_t) o.conversation_cache_min_free_mib << 20, disk_floor);
        const auto spill = [&](const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks, bool cvec) {
            if (at_exit) disk.flush();   // one image in RAM at a time
            const int64_t positions = (int64_t) ids.size();
            const halo::core::ConversationDiskPlan plan = halo::core::conversation_disk_plan(cks, ids.size());
            const size_t live_meta = ids.size() * sizeof(int32_t) + imgs.size() * sizeof(ImgKey);
            const size_t running = plan.live_cut > 0 ? 0 : session().running_bytes();
            if (!capture_admit(live_meta + running + session().cells_bytes(positions) + plan.bytes, floor)) {
                halo::log::info("halo serve", "conversation cache: %zu tokens not written to disk (physical RAM admission)", ids.size());
                return;
            }
            halo::core::SavedConversation image;
            std::string se;
            if (!capture(image, ids, imgs, plan.live_cut, cvec, se)) {
                halo::log::warn("halo serve", "conversation cache: not written to disk (%s)", se.c_str());
                return;
            }
            image.checkpoints = halo::core::conversation_copy_checkpoints(cks, plan.keep);
            if (disk.put(std::move(image), kDiskQueueCap)) ++written;
            else halo::log::warn("halo serve", "conversation cache: %zu tokens not written to disk", ids.size());
        };
        const int active = active_;
        const bool slot0_cached = o.batch > 0 && !bs.empty() && bs[0].cached;
        if (live_ok && !live.empty() && !slot0_cached && !disk_has(live, live_imgs, checks, cvec_cached)) {
            set_active(0);
            spill(live, live_imgs, checks, cvec_cached);
        }
        for (int b = 0; b < (int) bs.size() && written < limit; ++b) {
            BSlot& sl = bs[(size_t) b];
            if (!sl.cached || sl.active || sl.partial || disk_has(sl.ids, sl.imgs, sl.checks, sl.cvec)) continue;
            set_active(b);
            spill(sl.ids, sl.imgs, sl.checks, sl.cvec);
        }
        set_active(active);
        if (at_exit) disk.flush();
        return written;
    }
    bool park_idle_engine(std::string&) override { return false; }
    bool capture_admit(uint64_t need, uint64_t floor) override {
        return halo::platform::ram_guard_level() == halo::platform::RamLevel::Ok &&
               halo::core::conversation_memory_admit(halo::core::conversation_available_memory(), need, floor);
    }
    /// The session's conversation as an image: its running state and its positional state by layer.  A disk image
    /// whose live end the disk tier stores as of a checkpoint skips saving the live state.
    bool capture(halo::core::SavedConversation& image, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                 int64_t disk_live_cut, bool cvec, std::string& e,
                 halo::core::ConversationKvReuse reuse = {}, size_t* reused_bytes = nullptr) {
        const int64_t positions = (int64_t) ids.size();
        if (disk_live_cut > 0) {
            image.live.ids.assign(ids.begin(), ids.begin() + disk_live_cut);
            image.live.imgs = imgs_below(imgs, disk_live_cut);
        } else {
            image.live.ids = ids;
            image.live.imgs = imgs;
            halo::model::Result r = save_running_now(image.live.state_a, positions);
            if (!r.ok()) { e = r.message; return false; }
        }
        halo::model::Result r;
        if (auto* cap = dynamic_cast<halo::core::ConversationCellReuse*>(&session())) {
            size_t reused = 0;
            std::string ce;
            if (cap->capture_cells_reuse(image.kv, positions, std::move(reuse), reused, ce)) {
                if (reused_bytes != nullptr) *reused_bytes = reused;
            } else {
                r = {halo::model::Status::Error, ce};
            }
        } else {
            r = session().save_cells(image.kv, positions);
        }
        if (!r.ok()) { e = r.message; return false; }
        image.cvec = cvec;
        return true;
    }
    // The outgoing conversation leaves the session for the RAM tier, or the disk tier when there is no room or the
    // session goes on holding it (`kept`) and only the disk lacks it.
    bool park_current(size_t held, int64_t kept) override {
        ckd_finish();   // a turn checkpoint's state may still be on its way to the host
        // a cache whose cell for a position lives at that position modulo a ring's size has no linear image: the
        // conversation is read again rather than kept (a parked one would fail to restore)
        if (!sessions_[0]->parks_cells()) return true;
        if ((!conversations->enabled() && !disk.enabled()) || !live_ok || live.empty()) return true;
        if (o.conversation_cache_min_tokens > 0 && (int64_t) live.size() < o.conversation_cache_min_tokens) return true;
        int64_t deepest = 0;
        for (const ConvCheckpoint& c : checks) deepest = std::max<int64_t>(deepest, (int64_t) c.ids.size());
        const bool disk_wants = disk.enabled() && !(kept > 0 && kept >= deepest) && !disk_has(live, live_imgs, checks, cvec_cached);
        bool to_disk = !conversations->enabled() || kept > 0;
        if (to_disk && !disk_wants) return true;
        const int64_t positions = (int64_t) live.size();
        auto* cap = dynamic_cast<halo::core::ConversationCellReuse*>(&session());
        halo::core::ConversationKvReuse reuse;
        bool reuse_taken = false;
        size_t cell_estimate = session().cells_bytes(positions);
        size_t retained = 0;
        if (cap != nullptr) {
            reuse = conversations->take_reuse(&session());
            if (!reuse.kv.empty()) {
                size_t peak = 0;
                std::string pe;
                if (!cap->capture_cells_reuse_bytes(reuse, positions, peak, pe)) {
                    reuse = {};
                } else {
                    reuse_taken = true;
                    retained = reuse.bytes();
                    cell_estimate = peak;
                }
            }
        }
        const auto restore_reuse = [&] {
            if (reuse_taken) {
                conversations->restore_reuse(std::move(reuse), &session());
                reuse_taken = false;
            }
        };
        const auto drain_spilled = [&] {
            for (auto& s : conversations->take_spilled()) {
                const size_t n = s.live.ids.size();
                if (!disk_has(s.live.ids, s.live.imgs, s.checkpoints, s.cvec) &&
                    !disk.put(std::move(s), kDiskQueueCap) && n > 0)
                    halo::log::warn("halo serve", "conversation cache: %zu tokens not written to disk", n);
            }
        };
        const halo::core::ConversationDiskPlan disk_plan = halo::core::conversation_disk_plan(checks, live.size());
        const size_t live_meta = live.size() * sizeof(int32_t) + live_imgs.size() * sizeof(ImgKey);
        const size_t running = session().running_bytes();
        const size_t ram_estimate = live_meta + running + cell_estimate +
                                    halo::core::conversation_checkpoint_bytes(checks);
        const size_t disk_estimate = live_meta + (disk_plan.live_cut > 0 ? 0 : running) + cell_estimate + disk_plan.bytes;
        const bool move_checks = kept == 0;
        bool ram_room = false;
        if (!to_disk) {
            ram_room = conversations->make_room(ram_estimate, held);
            if (!ram_room && disk_wants) to_disk = true;   // larger than the RAM tier: the disk tier takes it
        }
        const size_t image_estimate = to_disk ? disk_estimate : ram_estimate;
        if (to_disk ? disk.queued_bytes() + image_estimate > kDiskQueueCap : !ram_room) {
            restore_reuse();
            drain_spilled();
            return true;
        }
        const uint64_t floor = std::max<uint64_t>((uint64_t) o.conversation_cache_min_free_mib << 20, disk.enabled() ? disk_floor : 0);
        const size_t checkpoint_new = !to_disk || move_checks
                                          ? (to_disk ? disk_plan.keep.size() * sizeof(ConvCheckpoint) : size_t(0))
                                          : disk_plan.bytes;
        const size_t run_new = to_disk && disk_plan.live_cut > 0 ? 0 : running;
        const size_t cells_new = cell_estimate > retained ? cell_estimate - retained : 0;
        if (!capture_admit(live_meta + run_new + cells_new + checkpoint_new, floor)) {
            restore_reuse();
            drain_spilled();
            halo::log::info("halo serve", "conversation cache: %zu tokens not parked (physical RAM admission)", live.size());
            return true;
        }
        halo::core::SavedConversation image;
        size_t reused_bytes = 0;
        const int64_t live_cut = to_disk ? disk_plan.live_cut : 0;
        reuse_taken = false;
        if (!capture(image, live, live_imgs, live_cut, cvec_cached, err, std::move(reuse), &reused_bytes)) return false;
        if (move_checks) image.checkpoints = std::move(checks);
        else if (to_disk) image.checkpoints = halo::core::conversation_copy_checkpoints(checks, disk_plan.keep);
        else image.checkpoints = checks;
        const bool stored = to_disk ? disk.put(std::move(image), kDiskQueueCap)
                                    : conversations->put(std::move(image), held);
        if (!stored) {
            if (move_checks) checks = std::move(image.checkpoints);
            halo::log::warn("halo serve", "conversation cache: %zu tokens not %s", live.size(),
                              to_disk ? "written to disk" : "parked");
        }
        report_conversations();
        drain_spilled();
        return true;
    }
    bool copy_from_slot(int, const ConvCheckpoint*, std::string& e) override { e = "this model's slots copy no cells"; return false; }
    // slot 0 is the solo session, the only way a request reaches this with its state elsewhere
    bool copy_to_slot(int b, const std::vector<int32_t>&, std::string& e) override {
        if (b == 0 || b == active_) return true;
        e = "this model's slots copy no cells";
        return false;
    }
    bool slots_share_cells() const override { return false; }
    int64_t slot_context(int) const override { return o.max_context; }
    bool slot0_solo() const override { return o.batch > 0; }

    /// The running state at `to`, kept in the chain; the oldest goes first past --prompt-cache.
    bool checkpoint_at(int64_t to, ConvCheckpoint::Source source, const std::vector<int32_t>& prompt) {
        if (o.prompt_cache <= 0 || to < 1) return true;
        ckd_finish();   // the save before this one lands first; one that failed has left the chain
        if (touch_check(to, source)) return true;
        ConvCheckpoint c;
        c.source = source;
        c.ids.assign(prompt.begin(), prompt.begin() + to);
        c.imgs = imgs_below(req_imgs, to);
        halo::core::RunningState rs;
        if (const halo::model::Result r = session().running_state(to, true, rs); !r.ok()) {
            err = r.message;
            return false;
        }
        c.state_a.resize(rs.bytes());
        std::memcpy(c.state_a.data(), rs.head.data(), rs.head.size());
        // the state is snapshotted on the device now and moves to the host while the request goes on
        const std::vector<halo::core::SaveSegment> seg{{c.state_a.data() + rs.head.size(), rs.regions}};
        if (!ckd.save(seg, (cudaStream_t) rs.stream, c.state_a.data(), err)) return false;
        keep_check(std::move(c));
        return true;
    }

    /// The running state as it is now, into `to`: when this returns it has landed.
    halo::model::Result save_running_now(halo::core::CheckpointBytes& to, int64_t pos) {
        halo::core::RunningState rs;
        if (const halo::model::Result r = session().running_state(pos, true, rs); !r.ok()) return r;
        to.resize(rs.bytes());
        std::memcpy(to.data(), rs.head.data(), rs.head.size());
        std::string e;
        if (!halo::core::running_copy_out(rs, to.data(), e)) return {halo::model::Status::Error, e};
        return {};
    }
    /// A checkpoint's or a parked conversation's running state back into the session.
    halo::model::Result restore_running_from(const halo::core::CheckpointBytes& from, int64_t pos) {
        halo::core::RunningState rs;
        if (const halo::model::Result r = session().running_state(pos, false, rs); !r.ok()) return r;
        if (from.size() != rs.bytes()) return {halo::model::Status::Error, "a checkpoint's running state has the wrong size"};
        std::string e;
        if (!halo::core::running_copy_in(rs, from.data(), e)) return {halo::model::Status::Error, e};
        return session().running_restored(pos, from.data());
    }

    /// The host blocks the checkpoints take (page-locked, their pages written) and the device buffer a save is
    /// snapshotted into, held before the models' RAM and VRAM tiers are sized so they plan beside them.
    void reserve_checkpoints() {
        if (o.prompt_cache <= 0) return;
        const size_t bytes = session().running_bytes();
        if (bytes == 0) return;
        const size_t keep = (size_t) (o.prompt_cache + 1) * (size_t) std::max(o.batch, 1);
        if (!halo::core::CheckpointBytes::allocator_type::reserve(bytes, keep, &halo::core::kCheckpointPin))
            halo::log::warn("halo serve", "checkpoint blocks not reserved: out of host memory");
        if (std::string e; !ckd.reserve(bytes, e)) halo::log::warn("halo serve", "deferred checkpoint copy off: %s", e.c_str());
    }

    halo::model::ModelSession& session() { return *sessions_[(size_t) active_]; }
    void set_active(int slot) { active_ = slot; }
    void set_slot_sampling(int slot, const halo::kernels::SamplerParams& sp) { slot_sampling_[(size_t) slot] = sp; }
    halo::spec::DraftPolicy& slot_policy(int slot) { return slot_policy_.empty() ? *bpolicy : slot_policy_[(size_t) slot]; }
    void begin_slot_request(int slot, bool) {
        if (!slot_policy_.empty() && o.draft_costs == "fixed" && slot >= 0 && slot < (int) slot_policy_.size())
            slot_policy_[slot].reset();
    }
    const halo::model::ModelDesc& desc() const { return model_.desc(); }
    /// The draft windows' policy (halo/spec/draft_policy.hpp): learns this machine's round times and the drafter's
    /// acceptance across requests.
    std::optional<halo::spec::DraftPolicy> policy, bpolicy;
    std::vector<halo::spec::DraftPolicy> slot_policy_;
    /// Prompt lookup (--suffix-draft) for a model whose sessions take copied drafts: the solo request's history.
    bool lookup_on() const { return o.suffix_draft > 0 && sessions_[0]->copy_drafts(); }
    bool cvec_wanted(bool requested) const override { return requested || !sessions_[0]->cvec_loaded(); }
    std::optional<halo::spec::SuffixDrafter> sfx;
    /// --draft-log FILE, opened once.
    FILE* draft_log() {
        static FILE* const f = std::fopen(halo::core::diagnostics().draft_log.c_str(), "a");
        return f;
    }

private:
    bool memory_reply(long long reserve, int64_t slots, std::string* reply) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        char line[160];
        char held[48] = "";   // a session with no cache names no slots
        if (slots >= 0) std::snprintf(held, sizeof held, " expert_slots=%lld", (long long) slots);
        std::snprintf(line, sizeof line, "VRAM reserve_mib=%lld%s vram_free_mib=%lld\n", reserve, held,
                      (long long) (free_b >> 20));
        if (reply != nullptr) *reply = line;
        else std::fputs(line, stdout);
        return true;
    }

    std::optional<halo::program::grammar::PackVocab> vocab_;
    Clock::time_point profile_saved_at = Clock::now();
    halo::model::LoadedModel& model_;
    std::string think_open_, think_close_;
    std::vector<std::unique_ptr<halo::model::ModelSession>> sessions_;
    std::vector<halo::kernels::SamplerParams> slot_sampling_;
    PromptBatch reads_;
    std::vector<halo::model::ModelSession*> peers_;
    std::vector<halo::model::PrefillRequest> prompt_reads_;
    int active_ = 0;
};

class SessionRequest final : public Request {
public:
    explicit SessionRequest(SessionRuntime& runtime) : Request(runtime), rt_(runtime) {}

    static constexpr bool kSpeculates = true;
    /// No adaptive step: the model's tiers move by themselves.
    struct TierStep {
        explicit TierStep(SessionRequest&) {}
        void before_window(int, int, bool) {}
        void after_commit() {}
        void finish() {}
        bool ok() const { return true; }
    };
    Flow decode_begin() {
        rt_.session().set_mtp_enabled(true);
        if (!halo::core::diagnostics().draft_log.empty()) {
            draft_log_ = rt_.draft_log();
            if (!draft_log_) {
                std::printf("ERR cannot open the draft log\n");
                return Flow::error;
            }
        }
        return Flow::proceed;
    }
    void seed_tiers() {}
    void decode_state_begin() {
        if (runtime_.o.draft_costs == "fixed" && rt_.policy) rt_.policy->reset();
        draws_ = 0;
        n_draft_ = 0;
        drafts_.assign((size_t) max_window(), 0);
        conf_.assign((size_t) max_window(), 0.0f);
        sbuf_.assign((size_t) max_window(), 0);
        if (rt_.sfx && (!in_slot || solo_req)) {
            rt_.sfx->reset();
            for (int64_t t : ids) rt_.sfx->append((int32_t) t);
        }
    }
    void decode_stats_begin() {
        counts0_ = rt_.session().expert_counts();
        if (draft_log_ != nullptr) {
            std::fprintf(draft_log_, "R temp=%g S=%d\n", (double) req_temperature, max_window());
            std::fflush(draft_log_);
        }
    }
    int max_window() const { return rt_.session().max_window(); }
    int draft_window() {
        // --draft-window N caps every timed solo window at N rows, but never above the drafts actually drawn for
        // it (n_draft_ comes from the previous draft_next): a stale or unset draft row is never verified.
        if (const int forced = halo::core::diagnostics().draft_window; forced > 0)
            return (int) std::max<int64_t>(1, std::min<int64_t>({(int64_t) forced, (int64_t) n_draft_ + 1,
                                                                 (int64_t) max_window(), runtime_.o.max_context - p}));
        const bool drawn = halo::kernels::may_draw_drafts(req_sp, rt_.session().block_drafter(), (int) runtime_.n_vocab);
        const int T = window_for_drafts(*rt_.policy, conf_.data(), n_draft_, drawn);
        return (int) std::max<int64_t>(1, std::min<int64_t>(T, runtime_.o.max_context - p));
    }
    // a lookup proposal takes the window when its first token is the drafter's (or the drafter has none) and the policy
    // expects more tokens per ms from it.  Drawn drafts skip the first-token test: it reads draft 0's own value, so
    // whether draft 0 is verified would depend on it (DraftPolicy, drawn rule).
    void lookup_window(int& T, bool& from_sfx, int& sfx_match) {
        if (!rt_.sfx || first_window || ppl != nullptr || halo::core::diagnostics().draft_window > 0) return;
        const int most = (int) std::min<int64_t>(max_window(), runtime_.o.max_context - p);
        if (most < 2) return;
        const int k = rt_.sfx->propose(most - 1, sbuf_.data());
        sfx_match = rt_.sfx->last_match();
        const bool drawn = halo::kernels::may_draw_drafts(req_sp, rt_.session().block_drafter(), (int) runtime_.n_vocab);
        const halo::spec::DraftPolicy::Pick pk =
            lookup_choice(*rt_.policy, conf_.data(), n_draft_, k, sfx_match, drawn, sbuf_[0], drafts_[0]);
        if (pk.lookup) {
            T = std::min(pk.t, most);
            from_sfx = true;
        }
    }
    void fill_drafts(int T, bool from_sfx) {
        for (int i = 1; i < T; ++i) window[(size_t) i] = from_sfx ? sbuf_[(size_t) i - 1] : drafts_[(size_t) i - 1];
        own_drafts_ = !from_sfx;
    }
    int before_window(int, int64_t) { return 0; }
    int32_t* history_stage() {
        history_.resize((size_t) max_window() * hist_n);
        return history_.data();
    }
    void upload_history(int) {}
    void mark_before_run() {}
    bool run_window(int T, int e0) {
        halo::model::DecodeRequest d;
        d.tokens = window.data();
        d.n_tokens = T;
        d.pos = p;
        d.drawn_drafts = own_drafts_ && e0 == 0 && ppl == nullptr && T > 1;
        (T > 1 ? d.row_tokens : d.next_token) = outv.data();
        d.sampling = &req_sp;
        d.history = hist_n > 0 ? history_.data() : nullptr;
        d.history_len = hist_n;
        req_sp.counter = draws_;
        const halo::model::Result r = rt_.session().decode_window(d);
        if (r.ram_limit()) kv_stop = r.message;
        else if (!r.ok()) error_ = r.message;
        if (draft_log_ && r.ok()) decode_restore_ms_ = rt_.session().last_restore_ms();
        return r.ok();
    }
    bool window_failed() const { return false; }
    const char* window_error() const { return error_.c_str(); }
    void relax_note_forced(int) {}
    int accept_drafts(int T) {
        int a = 0;
        while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
        return a;
    }
    bool resample_row(int row, int64_t, const std::vector<float>& bias, int32_t& tok, std::string& e) {
        const halo::model::Result r = rt_.session().resample_row(row, bias.data(), tok);
        if (!r.ok()) e = r.message;
        return r.ok();
    }
    bool copy_logits(int row, float* out) { return rt_.session().copy_logits(row, out).ok(); }
    bool row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
        return rt_.session().row_logprobs(row0, n, picks, top, out).ok();
    }
    bool after_accept(int, int&, int, bool) { return true; }
    void note_draft_probs(bool from_sfx) {
        if (from_sfx) window_conf_.clear();
        else window_conf_.assign(conf_.begin(), conf_.begin() + n_draft_);
    }
    void stamp_before_commit() {}
    // each row's pick is the draw of its own index, whatever the width of the window
    bool commit(int keep, std::string&, int phase) {
        if (phase == 2) draws_ += (uint64_t) keep;
        return true;
    }
    void on_token(int32_t tok) {
        if (rt_.sfx) rt_.sfx->append(tok);
    }
    void count_round() {}
    // The next window's drafts start before this window's tokens go out, which run in their shadow.
    template <class After>
    bool draft_next(int T, int a, int, bool from_sfx, bool will_draft, After& after_launch) {
        last_dms_ = dms_;
        last_requested_drafts_ = requested_drafts_;
        last_drawn_drafts_ = n_draft_;
        const int prior_drafts = n_draft_;
        n_draft_ = 0;
        dms_ = 0.0;
        requested_drafts_ = 0;
        draft_restore_ms_ = 0;
        if (!will_draft || max_window() < 2) return true;
        const int forced = halo::core::diagnostics().draft_window;
        const int max_mtp = runtime_.o.mtp_max_t > 0 ? std::min(max_window(), runtime_.o.mtp_max_t) : max_window();
        int n;
        if (forced > 0) {
            n = forced - 1;
        } else if (ppl != nullptr) {
            n = drafts_ahead(a + 1, max_window());
        } else if (rt_.session().batch_cumulative_drafts()) {
            // Request the width the policy expects to verify after this round's outcome, not an unused tail. The
            // measured round time stays with the real observation; the copy only projects acceptance and confidence.
            halo::spec::DraftPolicy projected = *rt_.policy;
            if (!from_sfx) projected.observe_window(window_conf_.data(), T, a, 0.0);
            const int chance_n = from_sfx ? prior_drafts : std::min(prior_drafts, T - 1);
            n = drafts_to_request(projected, conf_.data(), chance_n, from_sfx ? 1 : T, a, max_mtp);
        } else {
            n = drafts_ahead(T, max_window());
        }
        if (runtime_.o.mtp_max_t > 0) n = std::min(n, std::max(0, runtime_.o.mtp_max_t - 1));
        if (n < 1) return true;
        requested_drafts_ = n;
        const Clock::time_point d0 = draft_log_ ? Clock::now() : Clock::time_point{};
        if (halo::model::Result r = rt_.session().draft_begin(outv[(size_t) a], p + a + 1, n); !r.ok()) {
            if (r.status == halo::model::Status::NotImplemented) return true;
            runtime_.err = r.message;
            return false;
        }
        after_launch();
        // room for every draft the session makes (a block drafter may make more than asked, the policy picks)
        if (halo::model::Result r = rt_.session().draft_end(drafts_.data(), conf_.data(), max_window() - 1, n_draft_); !r.ok()) {
            runtime_.err = r.message;
            return false;
        }
        if (draft_log_) {
            dms_ = std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
            draft_restore_ms_ = rt_.session().last_restore_ms();
        }
        return true;
    }
    bool draft_fatal() const { return false; }
    void window_timing(int T, int a, bool from_sfx, Clock::time_point round0, Clock::time_point tw0, Clock::time_point tw1, Clock::time_point) {
        if (draft_log_ == nullptr) return;
        const auto msd = [](Clock::time_point x, Clock::time_point y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
        if (rt_.session().batch_cumulative_drafts()) {
            // The draft counts describe the inputs to this window. Restore times belong to the calls that ran here:
            // decode can settle the previous window, and starting the next draft can settle this one.
            std::fprintf(draft_log_, "W %d %d %d %.3f %.3f %.3f %.3f %d %d %.6f %.6f", T, a, from_sfx ? 1 : 0,
                         msd(round0, tw0), msd(tw0, tw1), msd(tw1, Clock::now()), last_dms_, last_requested_drafts_,
                         last_drawn_drafts_, decode_restore_ms_, draft_restore_ms_);
        } else {
            std::fprintf(draft_log_, "W %d %d %d %.3f %.3f %.3f", T, a, from_sfx ? 1 : 0, msd(round0, tw0),
                         msd(tw0, tw1), msd(tw1, Clock::now()));
        }
        for (float c : window_conf_) std::fprintf(draft_log_, " %.4f", (double) c);
        std::fputc('\n', draft_log_);
    }
    void observe_policy(bool from_sfx, int T, int a, int sfx_match, Clock::time_point round0) {
        if (ppl != nullptr) return;   // a quality gate's windows are forced, not drafted
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - round0).count();
        if (from_sfx) rt_.policy->observe(true, T, a, sfx_match, ms);
        else rt_.policy->observe_window(window_conf_.data(), T, a, ms);
    }
    void mark_after_window() {}
    void mark_loop_end() {}
    void shed_low() { rt_.shed_if_low(); }
    void stamp_loop_end() {}
    void decode_end() {}

private:
    int64_t il_chunk_ = kInlineReadChunk;
    int64_t solo_prompt_chunk() const {
        int64_t chunk = 16384;
        if (runtime_.o.prefill_given) {
            const int64_t configured = runtime_.o.prefill_auto ? runtime_.o.prefill_auto_max : runtime_.o.prefill_chunk;
            if (configured > 0) chunk = std::min(chunk, configured);
        }
        if (runtime_.o.prompt_cache > 0 && runtime_.o.prompt_cache_every > 0 &&
            rt_.session().supports_periodic_checkpoints())
            chunk = std::min(chunk, runtime_.o.prompt_cache_every);
        return std::max<int64_t>(8, std::min<int64_t>(16384, chunk));
    }
    Flow prepare_image() override;
    Flow decode() override { return decode_loop(*this); }
    bool release_room() override { return true; }
    bool checkpoint_mount(const ConvCheckpoint& c) override {
        const halo::model::Result r = rt_.restore_running_from(c.state_a, (int64_t) c.ids.size());
        if (!r.ok()) runtime_.err = r.message;
        return r.ok();
    }
    Flow set_sampling() override {
        hist_n = req_sp.penalty_last_n;
        const halo::model::Result r = rt_.session().set_logit_bias(req_bias_present ? req_bias.data() : nullptr);
        if (!r.ok()) {
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::next;
        }
        return Flow::proceed;
    }
    Flow read_to(int64_t to) override;
    int64_t short_read_limit() const override {
        return rt_.session().supports_short_read() ? runtime_.o.short_read : 0;
    }
    bool batch_prefill() const override {
        return runtime_.admit_slot >= 0 && !geni && !ppl && rt_.batches_prompts() &&
               n - 1 - read_from > short_read_limit() && !runtime_.halted();
    }
    halo::model::Result read_short_span(int64_t end);
    bool can_yield(int64_t q, int ys) const;
    bool park_read(int64_t q, int ys, std::string& e, int64_t chunk);
    bool prompt_begin() override {
        il_chunks_ = 0;
        il_windows_ = 0;
        il_ms_ = 0.0;
        il_chunk_ = resumed_chunk > 0 ? std::clamp<int64_t>(resumed_chunk, 256, 2048) : kInlineReadChunk;
        resumed_chunk = 0;   // one read's mixed plan, consumed once
        if (in_slot) rt_.set_active(slot_b);
        return true;
    }
    Flow slot_bind() override { rt_.set_active(slot_b); return Flow::proceed; }
    void set_cvec() override { if (rt_.session().cvec_loaded()) rt_.session().cvec_enable(want_cvec); }
    // a slot's prompt lookup history: the conversation, then the token its first window feeds
    void slot_init(BSlot& sl) override {
        if (runtime_.o.draft_costs == "fixed" && rt_.bpolicy) rt_.bpolicy->reset();
        if (!rt_.lookup_on()) return;
        const size_t horizon = runtime_.live.size() + 1 + (size_t) std::max<int64_t>(sl.max_new, 0);
        const size_t capacity = std::min<size_t>((size_t) std::max<int64_t>(runtime_.o.max_context, 0) + 4096, horizon);
        sl.sfx = std::make_unique<halo::spec::SuffixDrafter>(std::max(1, runtime_.o.suffix_draft), 64,
                                                               std::max<size_t>(1, capacity));
        for (int32_t t : runtime_.live) sl.sfx->append(t);
        sl.sfx->append(x);
    }
    Flow restore_image() override {
        const int64_t positions = in_live ? (int64_t) incoming->live.ids.size() : in_tokens;
        // a conversation stored by a build whose running state had another layout is read again, not mounted
        bool sized = incoming->live.state_a.size() == rt_.session().running_bytes();
        for (const ConvCheckpoint& c : incoming->checkpoints) sized = sized && c.state_a.size() == rt_.session().running_bytes();
        halo::model::Result r = sized ? rt_.session().restore_cells(incoming->kv, positions)
                                        : halo::model::Result{halo::model::Status::Error, "its running state has another size"};
        if (r.ok() && in_live) r = rt_.restore_running_from(incoming->live.state_a, positions);
        if (r.ok()) r = rt_.session().set_history(incoming->live.ids.data(), positions);
        if (!r.ok()) {
            halo::log::warn("halo serve", "conversation cache: restoring a parked conversation failed (%s); reading the prompt from the start", r.message.c_str());
            incoming.reset();
            runtime_.live.clear();
            runtime_.live_imgs.clear();
            runtime_.checks.clear();
            resume = 0;
            from_live = false;
        }
        return Flow::proceed;
    }
    void retain_image() override {
        if (!incoming) return;
        if (dynamic_cast<halo::core::ConversationCellReuse*>(&rt_.session()) == nullptr) return;
        const int64_t positions = in_live ? (int64_t) runtime_.live.size() : in_tokens;
        runtime_.conversations->retain(std::move(incoming->kv), positions, &rt_.session());
    }
    void drop_stale_reuse() override { runtime_.conversations->drop_reuse_unless(&rt_.session()); }
    void adopt_checkpoints() override { runtime_.checks = std::move(incoming->checkpoints); }
    bool slot_leave() override { rt_.set_active(0); return true; }
    void slot_set_sampling(int slot) override {
        rt_.set_slot_sampling(slot, req_sp);
        rt_.begin_slot_request(slot, req_sp.greedy);
    }
    Flow prompt_end() override {
        if (in_slot) rt_.set_active(slot_b);
        rt_.session().end_prompt();
        if (il_windows_ > 0)
            halo::log::info("halo batch", "prompt read shared the GPU: %lld chunks, %lld decode windows (%.1f ms)",
                            (long long) il_chunks_, (long long) il_windows_, il_ms_);
        return Flow::proceed;
    }
    bool turn_checkpoint_at_last_token() const override { return true; }
    DoneCounts done_counts() override {
        const halo::model::ModelSession::ExpertCounts c = rt_.session().expert_counts();
        DoneCounts dc;
        dc.hits = c.hits - counts0_.hits;
        dc.lookups = c.lookups - counts0_.lookups;
        dc.offloaded = c.offloaded - counts0_.offloaded;
        dc.file_blobs = c.files - counts0_.files;
        return dc;
    }
    void report_request(const DoneCounts& dc) override { report_expert_counts(dc); }

    void progress_line(const char* tag, int64_t at_pos) {
        runtime_.pp_reached = std::max(runtime_.pp_reached, at_pos);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
        halo::protocol::emit("%s %lld %lld %.0f %.1f\n", tag, (long long) at_pos, (long long) n, ms,
                               ms > 0.0 ? 1000.0 * (double) (at_pos - resume) / ms : 0.0);
    }

    SessionRuntime& rt_;
    std::vector<Block> blocks_;
    std::vector<int32_t> history_;
    uint64_t draws_ = 0;
    bool own_drafts_ = false;   // the window's drafts are the drafter's (fill_drafts), not a lookup proposal
    std::vector<int32_t> drafts_, sbuf_;
    std::vector<float> conf_, window_conf_;
    int n_draft_ = 0;
    int requested_drafts_ = 0;   // the count the last round asked the drafter for (the --draft-log W line)
    double dms_ = 0.0;           // the last round's draft_begin-to-draft_end span in ms (the --draft-log W line)
    int last_requested_drafts_ = 0;   // the timed window's draft counts, before draft_next starts the next round
    int last_drawn_drafts_ = 0;
    double last_dms_ = 0.0;
    float decode_restore_ms_ = 0;
    float draft_restore_ms_ = 0;
    FILE* draft_log_ = nullptr;
    halo::model::ModelSession::ExpertCounts counts0_;
    std::string error_;
    size_t next_block_ = 0;
    double live_ms_ = -1e9;
    int64_t il_chunks_ = 0;
    int64_t il_windows_ = 0;
    double il_ms_ = 0.0;
};

// A slot's window of one round: what it feeds, what it drew, and the penalty history rows of its draws.
struct SlotWin {
    int T = 1;
    bool from_sfx = false;   // the drafts are a lookup proposal behind a match of `match` tokens
    int match = 0;
    std::vector<int32_t> win, out, history;
    float chance[halo::spec::DraftPolicy::kMaxT] = {};
    Clock::time_point round0;
    halo::model::DecodeRequest d;
    // set by slot_window_accept: the accepted drafts, the tokens' line, the finish reason, the drafts to start next
    int a = 0;
    std::string line;
    const char* fin = nullptr;
    int want = 0;
    bool drafting = false;
    int batch_rows = 0;
};

// The slot's next window: its anchor and the drafts its drafter left (as many as the draft policy takes).
void SessionRuntime::slot_window_begin(int b, SlotWin& w, int limit, int cap_t, const SfxProposal* sfx_hint) {
    BSlot& sl = bs[(size_t) b];
    halo::spec::DraftPolicy& pol = slot_policy(b);
    const int most = (int) std::min<int64_t>({(int64_t) sessions_[(size_t) b]->max_window(), o.max_context - sl.p, (int64_t) std::size(sl.dr) + 1, (int64_t) limit});
    const bool drawn = halo::kernels::may_draw_drafts(slot_sampling_[(size_t) b], sessions_[(size_t) b]->block_drafter(),
                                                       (int) n_vocab);
    w.T = cap_t > 0 ? std::max(1, std::min(cap_t, most))
                    : std::max(1, std::min(window_for_drafts(pol, sl.dprob, sl.n_dr, drawn), most));
    w.from_sfx = false;
    w.match = 0;
    if (sl.sfx && most >= 2 && cap_t != 1) {   // a lookup proposal, as in the solo loop
        int k = 0, match = 0;
        halo::spec::DraftPolicy::Pick pk{};
        if (sfx_hint != nullptr && sfx_hint->ready) {
            k = sfx_hint->k;
            match = sfx_hint->match;
            pk.lookup = sfx_hint->lookup;
            pk.t = sfx_hint->t;
        } else {
            k = sl.sfx->propose(most - 1, sl.sbuf);
            match = sl.sfx->last_match();
            pk = lookup_choice(pol, sl.dprob, std::min(sl.n_dr, most - 1), k, match, drawn, sl.sbuf[0], sl.dr[0]);
        }
        w.match = match;
        if (k > 0 && pk.lookup) {
            w.T = std::min(pk.t, most);
            w.from_sfx = true;
        }
    }
    if (cap_t > 0) w.T = std::min(w.T, cap_t);
    if (w.T <= 1) w.from_sfx = false;
    const int T = w.T;
    std::copy(sl.dprob, sl.dprob + (T - 1), w.chance);
    w.win.resize((size_t) T);
    w.out.resize((size_t) T);
    w.win[0] = sl.x;
    std::copy(w.from_sfx ? sl.sbuf : sl.dr, (w.from_sfx ? sl.sbuf : sl.dr) + (T - 1), w.win.begin() + 1);
    halo::kernels::SamplerParams& sp = slot_sampling_[(size_t) b];
    w.d = {};
    w.d.tokens = w.win.data();
    w.d.n_tokens = T;
    w.d.pos = sl.p;
    (T > 1 ? w.d.row_tokens : w.d.next_token) = w.out.data();
    w.d.sampling = &sp;
    w.d.drawn_drafts = !w.from_sfx && T > 1;
    if (sl.pen_n > 0) {
        w.history.resize((size_t) T * sl.pen_n);
        halo::kernels::penalty_rows(sl.ids.data(), (int64_t) sl.ids.size(), w.win.data(), T, sl.pen_n, w.history.data());
        w.d.history = w.history.data();
        w.d.history_len = sl.pen_n;
    }
    sp.counter = (uint64_t) sl.produced;
}

// The slot's window is drawn: the accepted drafts, the grammar's mask, the logprobs, the tokens out, the slot's next drafts
// (made while the tokens go out), and its end.
bool SessionRuntime::slot_window_finish(int b, SlotWin& w) {
    if (!slot_window_accept(b, w)) return false;
    if (w.want > 0) {
        const halo::model::Result r = session().draft_begin(bs[(size_t) b].x, bs[(size_t) b].p, w.want);
        if (!r.ok() && r.status != halo::model::Status::NotImplemented) {
            std::printf("ERR %s\n", r.message.c_str());
            set_active(0);
            return false;
        }
        w.drafting = r.ok();
    }
    return slot_window_end(b, w);
}

// The window's accepted drafts, grammar, logprobs and tokens; whether drafts follow (w.want).
bool SessionRuntime::slot_window_accept(int b, SlotWin& w) {
    std::vector<float> grammar_bias;
    std::vector<float> lp_rows;   // a logprobs slot's kept rows (row_logprobs)
    const auto failed = [&](const std::string& m) {
        std::printf("ERR %s\n", m.c_str());
        set_active(0);
        return false;
    };
    BSlot& sl = bs[(size_t) b];
    set_active(b);
    const int T = w.T;
    std::vector<int32_t>& win_ = w.win;
    std::vector<int32_t>& out_ = w.out;
    int a = 0;
    while (a < T - 1 && win_[(size_t) a + 1] == out_[(size_t) a]) ++a;
    if (sl.guard != nullptr && sl.guard->on()) {
        // the first pick the grammar refuses is drawn again under its mask, and the window ends there
        const int miss = sl.guard->scan(out_.data(), a + 1);
        if (miss >= 0) {
            sl.guard->mask_bias({}, grammar_bias);
            int32_t y = -1;
            if (const halo::model::Result r = session().resample_row(miss, grammar_bias.data(), y); !r.ok()) return failed(r.message);
            out_[(size_t) miss] = y;
            a = miss;
            if (!sl.guard->take(y)) halo::log::info("halo grammar", "slot %d: the masked draw was token %d", b, (int) y);
        }
    }
    sl.drafts_offered += T - 1;
    sl.drafts_accepted += a;
    std::string line = "BT " + std::to_string(b);
    const char* fin = nullptr;
    if (sl.lp_top >= 0) {   // the kept rows' logprobs, read before the drafts touch the head
        lp_rows.resize((size_t) (a + 1) * halo::kernels::kLogprobStride);
        if (const halo::model::Result r = session().row_logprobs(0, a + 1, out_.data(), sl.lp_top, lp_rows.data()); !r.ok())
            return failed(r.message);
    }
    for (int i = 0; i <= a && fin == nullptr; ++i) {
        const int32_t y = out_[(size_t) i];
        if (sl.lp_top >= 0)   // ahead of the BT line
            halo::protocol::emit_text("BP " + std::to_string(b) +
                                        logprob_fields(lp_rows.data() + (size_t) i * halo::kernels::kLogprobStride, y, sl.lp_top) + "\n");
        sl.ids.push_back(win_[(size_t) i]);
        ++sl.produced;
        ++sl.p;
        sl.x = y;
        if (sl.sfx) sl.sfx->append(y);
        line += " " + std::to_string(y);
        const bool eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
        fin = eos ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new || sl.p + 2 > o.max_context ? "length" : nullptr;
    }
    const int prior_drafts = sl.n_dr;
    sl.n_dr = 0;
    w.a = a;
    w.line = line;
    w.fin = fin;
    if (session().batch_cumulative_drafts() && T > 1) {
        sl.acc = 0.8 * sl.acc + 0.2 * ((double) a / (double) (T - 1));
    }
    w.want = 0;
    if (fin == nullptr && session().max_window() > 1) {
        const int max_mtp = o.mtp_max_t > 0 ? std::min(session().max_window(), o.mtp_max_t) : session().max_window();
        if (max_mtp > 1) {
            halo::spec::DraftPolicy projected = slot_policy(b);
            if (!w.from_sfx) projected.observe_window(w.chance, T, a, 0.0);
            const int chance_n = w.from_sfx ? prior_drafts : std::min(prior_drafts, T - 1);
            w.want = session().batch_cumulative_drafts()
                         ? drafts_to_request(projected, sl.dprob, chance_n, w.from_sfx ? 1 : T, a, max_mtp)
                         : drafts_ahead(T, session().max_window());
        }
    }
    w.drafting = false;
    return true;
}

// The tokens go out while the drafts run; then the drafts are read, and the slot ends or goes on.
bool SessionRuntime::slot_window_end(int b, SlotWin& w) {
    const auto failed = [&](const std::string& m) {
        std::printf("ERR %s\n", m.c_str());
        set_active(0);
        return false;
    };
    BSlot& sl = bs[(size_t) b];
    set_active(b);
    const int T = w.T, a = w.a;
    const char* fin = w.fin;
    halo::protocol::emit_text(w.line + "\n");
    halo::core::progress_beat();
    if (w.drafting) {
        const int max_n = std::min(session().max_window() - 1, (int) std::size(sl.dr));
        if (const halo::model::Result r = session().draft_end(sl.dr, sl.dprob, max_n, sl.n_dr); !r.ok()) return failed(r.message);
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - w.round0).count();
        if (session().batch_cumulative_drafts() && w.batch_rows > 0) ms *= (double) T / (double) w.batch_rows;
        if (w.from_sfx) slot_policy(b).observe(true, T, a, w.match, ms);
        else slot_policy(b).observe_window(w.chance, T, a, ms);
    }
    if (fin != nullptr) {
        finish_slot(b, fin);
    }
    std::fflush(stdout);
    return true;
}

halo::model::Result SessionRuntime::read_prompts(std::span<const PromptSlice> parts) {
    peers_.clear();
    prompt_reads_.clear();
    for (const auto& part : parts) {
        const auto b = (size_t) part.slot;
        const auto& sl = bs[b];
        peers_.push_back(sessions_[b].get());
        auto& req = prompt_reads_.emplace_back();
        req.tokens = sl.ids.data() + sl.read_at;
        req.pos = sl.read_at;
        req.n_tokens = part.rows;
        req.total_tokens = (int) (sl.p - sl.read_at);
        req.more = req.n_tokens < req.total_tokens;
    }
    auto& lead = *peers_.front();
    if (parts.size() == 1) return lead.prefill_chunk(prompt_reads_.front());
    return lead.prefill_batch(peers_.data(), prompt_reads_.data(), (int) parts.size());
}

bool SessionRuntime::save_prompt(int b, ConvCheckpoint& ck) {
    const int prev = active_;
    set_active(b);
    const auto saved = save_running_now(ck.state_a, (int64_t) ck.ids.size());
    set_active(prev);
    if (!saved.ok()) err = saved.message;
    return saved.ok();
}

// One window of every active slot.  A model that does not batch decodes them one session at a time: the slot's drafts as a
// solo window takes them, then the drafts of its next window, which run while its tokens go out.  A model that does packs the
// windows into groups of at most batch_rows() rows (first fit); a group of several runs as one batch through the weights,
// a lone window as a solo one, and every slot then finishes as above.
bool SessionRuntime::next_batch_window() {
    std::vector<int> act;
    const auto failed = [&](const std::string& m) {
        std::printf("ERR %s\n", m.c_str());
        set_active(0);
        return false;
    };
    if (!reads_.step(*this)) return failed(err);
    for (int b = 0; b < (int) bs.size(); ++b)
        if (bs[(size_t) b].decoding()) act.push_back(b);
    if (act.empty()) return true;
    const auto refuse = [&](int b, const std::string& message) {
        halo::log::warn("halo batch", "slot %d decode refused: %s", b, message.c_str());
        finish_slot(b, "ram");
        bs[(size_t) b] = BSlot{};
        std::fflush(stdout);
    };
    // Charge only the decode portion, after any prefill in step.
    const auto decode_start = Clock::now();
    const int cap = sessions_[(size_t) act[0]]->batch_rows();
    if (cap <= 0) {
        SlotWin w;
        for (const int b : act) {
            set_active(b);
            w.round0 = Clock::now();
            slot_window_begin(b, w, 1 << 20);
            if (const auto r = session().decode_window(w.d); !r.ok()) {
                if (!r.ram_limit()) return failed(r.message);
                refuse(b, r.message);
                continue;
            }
            if (!slot_window_finish(b, w)) return false;
        }
        reads_.decoded(Clock::now() - decode_start);
        set_active(0);
        return true;
    }
    // the windows of a round share the batch's rows: with no more slots than rows each takes its share, so one pass serves all
    const int n_act = (int) act.size();
    const bool cumulative = sessions_[(size_t) act[0]]->batch_cumulative_drafts();
    std::vector<SlotWin> wins(act.size());
    std::vector<int> rows(act.size());
    // A verify row competes with a fresh batch row for MoE misses: at more than one active
    // slot the measured break-even acceptance exceeds what the drafter reaches, so the batch
    // path does not draft. A lone active slot runs the drafter and pays.
    const bool allow_mtp = n_act <= 1;
    for (const int b : act) sessions_[(size_t) b]->set_mtp_enabled(allow_mtp);
    std::vector<int> cap_t(n_act, 0);
    std::vector<SfxProposal> sfx_hints((size_t) n_act);
    if (cumulative) {
        std::vector<int> want_t((size_t) n_act, 1);
        for (int i = 0; i < n_act; ++i) {
            BSlot& sl = bs[(size_t) act[(size_t) i]];
            const int max_window = sessions_[(size_t) act[(size_t) i]]->max_window();
            const int max_mtp = o.mtp_max_t > 0 ? std::min(max_window, o.mtp_max_t) : max_window;
            const int room = (int) std::min<int64_t>(
                {(int64_t) max_window, o.max_context - sl.p, (int64_t) std::size(sl.dr) + 1});
            const int most_mtp = std::min(max_mtp, room);
            const halo::spec::DraftPolicy& pol = slot_policy(act[(size_t) i]);
            const bool drawn = halo::kernels::may_draw_drafts(
                slot_sampling_[(size_t) act[(size_t) i]], sessions_[(size_t) act[(size_t) i]]->block_drafter(),
                (int) n_vocab);
            int T = allow_mtp && most_mtp > 1 && sl.n_dr > 0
                        ? std::min(most_mtp, window_for_drafts(pol, sl.dprob, std::min(sl.n_dr, most_mtp - 1), drawn))
                        : 1;
            SfxProposal& hint = sfx_hints[(size_t) i];
            if (allow_mtp && sl.sfx && room >= 2) {
                hint.ready = true;
                hint.k = sl.sfx->propose(room - 1, sl.sbuf);
                hint.match = sl.sfx->last_match();
                if (hint.k > 0 && (sl.n_dr == 0 || sl.sbuf[0] == sl.dr[0])) {
                    const halo::spec::DraftPolicy::Pick pk = lookup_choice(
                        pol, sl.dprob, std::min(sl.n_dr, room - 1), hint.k, hint.match, drawn, sl.sbuf[0], sl.dr[0]);
                    hint.lookup = pk.lookup;
                    hint.t = std::min(pk.t, room);
                    if (hint.lookup) T = hint.t;
                }
            }
            want_t[(size_t) i] = std::max(1, T);
        }
        int sum = 0;
        for (int t : want_t) sum += t;
        if (sum > cap) {
            std::vector<int> ord((size_t) n_act);
            std::iota(ord.begin(), ord.end(), 0);
            std::stable_sort(ord.begin(), ord.end(),
                             [&](int a, int b) { return want_t[(size_t) a] < want_t[(size_t) b]; });
            int left = cap;
            for (int r = 0; r < n_act; ++r) {
                const int idx = ord[(size_t) r];
                const int share = (left + (n_act - r) - 1) / (n_act - r);
                want_t[(size_t) idx] = std::max(1, std::min(want_t[(size_t) idx], share));
                left -= want_t[(size_t) idx];
            }
        }
        const int state_cap = sessions_[(size_t) act[0]]->batch_state_slots();
        if (state_cap > 0) {
            std::vector<int> ord((size_t) n_act);
            std::iota(ord.begin(), ord.end(), 0);
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
                const BSlot& sa = bs[(size_t) act[(size_t) a]];
                const BSlot& sb = bs[(size_t) act[(size_t) b]];
                const float pa = sa.n_dr > 0 ? sa.dprob[0] : 0.0f;
                const float pb = sb.n_dr > 0 ? sb.dprob[0] : 0.0f;
                return pa > pb;
            });
            int used = 0;
            for (const int idx : ord) {
                if (want_t[(size_t) idx] <= 1) continue;
                const int take = std::min(want_t[(size_t) idx], state_cap - used);
                want_t[(size_t) idx] = std::max(1, take);
                if (want_t[(size_t) idx] > 1) used += want_t[(size_t) idx];
            }
        }
        cap_t = std::move(want_t);
    }
    for (int i = 0; i < n_act; ++i) {
        slot_window_begin(act[(size_t) i], wins[(size_t) i],
                          cumulative ? (1 << 20) : batch_share(i, n_act, cap), cap_t[(size_t) i],
                          cumulative ? &sfx_hints[(size_t) i] : nullptr);
        rows[(size_t) i] = wins[(size_t) i].T;
    }
    for (const std::vector<size_t>& group : batch_groups(rows, cap)) {
        const Clock::time_point t0 = Clock::now();
        halo::model::Result result;
        if (group.size() == 1) {
            result = sessions_[(size_t) act[group[0]]]->decode_window(wins[group[0]].d);
        } else {
            std::vector<halo::model::ModelSession*> ss;
            std::vector<halo::model::DecodeRequest> rq;
            for (const size_t i : group) {
                ss.push_back(sessions_[(size_t) act[i]].get());
                rq.push_back(wins[i].d);
            }
            result = ss[0]->decode_batch(ss.data(), rq.data(), (int) group.size());
        }
        if (!result.ok()) {
            if (!result.ram_limit(group.size())) return failed(result.message);
            refuse(act[group[(size_t) result.batch_index]], result.message);
            continue;   // No output row is valid. The other slots still own their next window.
        }
        int group_rows = 0;
        for (const size_t i : group) group_rows += wins[i].T;
        for (const size_t i : group) wins[i].batch_rows = group_rows;
        // every slot's tokens, then the group's drafts as one pass, then each slot's tokens out and drafts read
        std::vector<halo::model::ModelSession*> ds;
        std::vector<int32_t> anchors;
        std::vector<int64_t> dpos;
        std::vector<int> dn;
        for (const size_t i : group) {
            wins[i].round0 = t0;
            if (!slot_window_accept(act[i], wins[i])) return false;
        }
        if (cumulative) {
            struct Cont {
                size_t i;
                double score;
            };
            std::vector<Cont> cont;
            for (const size_t i : group) {
                BSlot& sl = bs[(size_t) act[i]];
                if (wins[i].fin == nullptr && sessions_[(size_t) act[i]]->max_window() > 1)
                    cont.push_back({i, sl.acc + 0.05 * (double) sl.since_draft});
            }
            std::stable_sort(cont.begin(), cont.end(), [](const Cont& a, const Cont& b) { return a.score > b.score; });
            const int nc = (int) cont.size();
            const int active_cont = (int) std::count_if(group.begin(), group.end(), [&](size_t i) {
                return wins[i].fin == nullptr && sessions_[(size_t) act[i]]->max_window() > 1;
            });
            const int nfull = allow_mtp ? std::min(nc, std::max(0, cap - active_cont)) : 0;
            for (int ci = 0; ci < nfull; ++ci) {
                const size_t i = cont[(size_t) ci].i;
                bs[(size_t) act[i]].since_draft = 0;
            }
            for (size_t ci = (size_t) nfull; ci < cont.size(); ++ci) {
                wins[cont[ci].i].want = 0;
                ++bs[(size_t) act[cont[ci].i]].since_draft;
            }
        } else {
            for (const size_t i : group)
                wins[i].want = std::min(wins[i].want, batch_draft_allowance((int) i, n_act, cap));
        }
        for (const size_t i : group) {
            if (wins[i].want > 0) {
                const BSlot& sl = bs[(size_t) act[i]];
                ds.push_back(sessions_[(size_t) act[i]].get());
                anchors.push_back(sl.x);
                dpos.push_back(sl.p);
                dn.push_back(wins[i].want);
            }
        }
        if (!ds.empty()) {
            const halo::model::Result r =
                ds.size() == 1 ? ds[0]->draft_begin(anchors[0], dpos[0], dn[0])
                               : ds[0]->draft_batch(ds.data(), anchors.data(), dpos.data(), dn.data(), (int) ds.size());
            if (!r.ok() && r.status != halo::model::Status::NotImplemented) return failed(r.message);
            for (const size_t i : group) wins[i].drafting = r.ok() && wins[i].want > 0;
        }
        for (const size_t i : group)
            if (!slot_window_end(act[i], wins[i])) return false;
    }
    reads_.decoded(Clock::now() - decode_start);
    set_active(0);
    return true;
}

Flow SessionRuntime::run_request() {
    SessionRequest request(*this);
    return request.execute();
}

// Each run of pad tokens takes the next picture's rows from the request's embeddings file.
Flow SessionRequest::prepare_image() {
    // a session keeps one row of logits, so the gate scores one row per window
    if (const Flow flow = begin_quality_gate(runtime_.o.ppl_base, runtime_.o.ppl_out, 1); flow != Flow::proceed) return flow;
    if (!geni) return Flow::proceed;
    std::string bad;
    std::ifstream ef(emb_path, std::ios::binary);
    if (!ef) bad = "cannot open " + emb_path;
    const int64_t vpad = runtime_.o.video_pad_id;
    const auto is_pad = [&](int64_t id) { return id == runtime_.o.image_pad_id || (vpad >= 0 && id == vpad); };
    for (int64_t i = 0; bad.empty() && i < n;) {
        if (!is_pad(ids[(size_t) i])) { ++i; continue; }
        int32_t hdr[5];
        if (!ef.read((char*) hdr, sizeof hdr) || hdr[0] != kEmbeddingsMagic) { bad = "bad embeddings file"; break; }
        // a picture's rows sit on its image_pad tokens; a run may be split by break/end tokens
        const int64_t want = hdr[1];
        int64_t run = 0;
        while (i + run < n && run < want && ids[(size_t) (i + run)] == ids[(size_t) i]) ++run;
        Block b;
        b.at = i;
        b.n_rows = hdr[1];
        int64_t next_at = i + run;
        const bool contiguous = run == want && !(i + run < n && ids[(size_t) (i + run)] == ids[(size_t) i]);
        if (!contiguous) {
            const bool spread = rt_.session().images_spread() && want > 0 && run < want;
            if (!spread) { bad = "the prompt and its images do not match"; break; }
            b.positions.clear();
            for (int64_t j = i; j < n && (int64_t) b.positions.size() < want; ++j)
                if (ids[(size_t) j] == ids[(size_t) i]) b.positions.push_back(j);
            if ((int64_t) b.positions.size() != want) { bad = "the prompt and its images do not match"; break; }
            next_at = b.positions.back() + 1;
        }
        if (hdr[2] > 0 && hdr[3] > 0 && (int64_t) hdr[2] * hdr[3] == hdr[1]) b.grid = {hdr[2], hdr[3]};
        b.rows.resize((size_t) hdr[1] * (size_t) hdr[4]);
        if (!ef.read((char*) b.rows.data(), (std::streamsize) (b.rows.size() * sizeof(float)))) { bad = "short embeddings file"; break; }
        const int64_t grid[3] = {hdr[1], hdr[2], hdr[3]};
        uint64_t h = fnv1a(grid, sizeof grid);
        h = fnv1a(b.rows.data(), b.rows.size() * sizeof(float), h);
        runtime_.req_imgs.push_back({i, h});
        blocks_.push_back(std::move(b));
        i = next_at;
    }
    if (bad.empty() && is_pad(ids[(size_t) (n - 1)])) bad = "the prompt must end with text";
    if (!bad.empty()) {
        std::printf("ERR %s\n", bad.c_str());
        std::fflush(stdout);
        return Flow::next;
    }
    return Flow::proceed;
}

bool SessionRequest::can_yield(int64_t q, int ys) const {
    const int64_t chunk = runtime_.batch_on() ? il_chunk_ : solo_prompt_chunk();
    return ys >= 0 && ys < (int) rt_.bs.size() && !rt_.bs[(size_t) ys].active &&
           n + request_max + 8 <= runtime_.slot_context(ys) &&
           (runtime_.admit_slot < 0 || ys == runtime_.admit_slot) &&
           runtime_.req_imgs.empty() && runtime_.o.prompt_cache > 0 &&
           slot_b >= 0 && ys == slot_b && !runtime_.halted() &&
           n - 1 - q > std::max<int64_t>(chunk, runtime_.o.short_read);
}

bool SessionRequest::park_read(int64_t q, int ys, std::string& e, int64_t chunk) {
    if (in_slot) rt_.set_active(slot_b);
    runtime_.ckd_finish();
    std::vector<int32_t> pre(ids.begin(), ids.begin() + q);
    if (!runtime_.copy_to_slot(ys, pre, e)) return false;
    BSlot& sl = rt_.bs[(size_t) ys];
    const bool pending_stop = sl.stop;
    sl = BSlot{};
    sl.stop = pending_stop;
    sl.ids = std::move(pre);
    sl.cached = true;
    sl.partial = true;
    sl.partial_from0 = read_from == 0 || resumed_from0;
    // Only a read beside decoding slots has a mixed chunk plan to resume; a solo read starts mixed scheduling
    // from its default when it continues beside active slots.
    sl.partial_chunk = runtime_.batch_on() ? chunk : 0;
    sl.cvec = runtime_.cvec_cached;
    for (const ConvCheckpoint& c : runtime_.checks)
        if ((int64_t) c.ids.size() <= q &&
            halo::core::conversation_ids_equal(c.ids.data(), c.ids.size(), ids32.data()))
            sl.checks.push_back(c);
    yielded_at = q;
    yielded_slot = ys;
    return true;
}

// Positions at..to: text through the model's prompt path, pictures as rows, then the checkpoint of a turn or root part.
Flow SessionRequest::read_to(int64_t to) {
    const auto source = to == root_at ? ConvCheckpoint::kRoot :
                        to == tail_at ? ConvCheckpoint::kTail : ConvCheckpoint::kTurnEnd;
    if (at == tail_at) runtime_.pp_next_check = turn_at;
    if (at == read_from)
        for (next_block_ = 0; next_block_ < blocks_.size() && blocks_[next_block_].end() <= at;) ++next_block_;
    auto text_span = [&](int64_t end) -> halo::model::Result {
        auto try_yield = [&](int ys) -> bool {
            if (ys < 0) return false;
            if (!can_yield(at, ys)) {
                halo::log::info("halo batch", "BYIELD %d not taken at %lld of %lld", ys, (long long) at, (long long) n);
                return false;
            }
            if (at == to && part_checkpoint(to)) {
                if (in_slot) rt_.set_active(slot_b);
                if (!rt_.checkpoint_at(to, source, ids32)) {
                    halo::log::info("halo batch", "BYIELD %d not taken at %lld of %lld: %s", ys, (long long) at,
                                    (long long) n, runtime_.err.c_str());
                    return false;
                }
            }
            std::string ye;
            const auto ty = Clock::now();
            if (!park_read(at, ys, ye, runtime_.batch_on() ? il_chunk_ : solo_prompt_chunk())) {
                halo::log::info("halo batch", "BYIELD %d not taken at %lld of %lld: %s", ys, (long long) at,
                                (long long) n, ye.c_str());
                return false;
            }
            cancelled = true;
            halo::log::info("halo batch", "the prompt read gives way at %lld of %lld tokens; slot %d holds it "
                             "(copied in %.1f ms)", (long long) at, (long long) n, ys,
                             std::chrono::duration<double, std::milli>(Clock::now() - ty).count());
            return true;
        };
        while (at < end) {
            if (in_slot) rt_.set_active(slot_b);
            if (runtime_.halted()) {
                cancelled = true;
                return {};
            }
            int64_t step_end = end;
            const int64_t span_hint = rt_.session().prefill_span_tokens();
            if (span_hint > 0) {
                step_end = std::min(end, at + span_hint);
            } else if (runtime_.o.prompt_cache > 0 && runtime_.o.prompt_cache_every > 0 &&
                       rt_.session().supports_periodic_checkpoints()) {
                const int64_t next = runtime_.pp_next_check > at ? runtime_.pp_next_check
                                                                 : at + runtime_.o.prompt_cache_every;
                step_end = std::min(end, next);
                if (step_end <= at) step_end = std::min(end, at + 1);
            }
            const bool batch_chunk = runtime_.o.batch > 0 && runtime_.batch_on();
            if (runtime_.o.batch > 0) {
                const int64_t chunk = batch_chunk ? il_chunk_ : solo_prompt_chunk();
                if (step_end > at + chunk) step_end = at + chunk;
            }
            const int64_t chunk_rows = step_end - at;
            halo::model::PrefillRequest pr;
            pr.tokens = ids32.data() + at;
            pr.n_tokens = (int) (step_end - at);
            pr.pos = at;
            pr.total_tokens = (int) (n - 1 - at);
            pr.rows_after = to - step_end;
            pr.more = step_end < n - 1;
            const int64_t base = at;
            int64_t reached = -1;
            pr.progress = [this, base, &reached](int k) {
                reached = k;
                progress_line("PP", base + k);
                halo::core::progress_beat();
            };
            pr.live = [this, base](int k) {
                halo::core::progress_beat();
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
                if (ms - live_ms_ < 500.0 && ms >= live_ms_) return;
                live_ms_ = ms;
                progress_line("PL", base + k);
            };
            pr.stop = [this] { return runtime_.halted(); };
            const auto tq = Clock::now();
            const halo::model::Result r = rt_.session().prefill_chunk(pr);
            if (!r.ok()) return r;
            if (reached < 0) {
                if (runtime_.halted()) {
                    cancelled = true;
                    return {};
                }
                at = step_end;
            } else {
                at = base + std::min<int64_t>(reached, step_end - base);
                if (runtime_.halted()) {
                    cancelled = true;
                    return {};
                }
                if (at != step_end)
                    return {halo::model::Status::Error, "prompt prefill stopped before the chunk end"};
            }
            if (runtime_.o.prompt_cache > 0 && runtime_.o.prompt_cache_every > 0 &&
                rt_.session().supports_periodic_checkpoints() &&
                at >= runtime_.pp_next_check) {
                if (at < n - 1 && !part_checkpoint(at) &&
                    !rt_.checkpoint_at(at, ConvCheckpoint::kPeriodic, ids32)) {
                    return {halo::model::Status::Error, runtime_.err};
                }
                runtime_.pp_next_check = at + runtime_.o.prompt_cache_every;
            }
            int ys = -1;
            runtime_.take_batch_controls(ys);
            if (try_yield(ys)) return {};
            if (!runtime_.batch_on()) continue;
            const double chunk_ms = std::chrono::duration<double, std::milli>(Clock::now() - tq).count();
            if (batch_chunk && chunk_ms > 0.5) {
                const double want = (double) std::max<int64_t>(1, chunk_rows) * (kInlineTargetMs / chunk_ms);
                il_chunk_ = (int64_t) std::max(256.0, std::min(2048.0, want));
            }
            const double budget = kInlineDecodeShare * chunk_ms;
            const auto td = Clock::now();
            bool yielded = false;
            do {
                if (!runtime_.next_batch_window()) {
                    return {halo::model::Status::Error, "a batch window failed"};
                }
                ++il_windows_;
                if (runtime_.halted()) {
                    cancelled = true;
                    yielded = true;
                    break;
                }
                int y2 = -1;
                runtime_.take_batch_controls(y2);
                if (try_yield(y2)) {
                    yielded = true;
                    break;
                }
            } while (runtime_.batch_on() &&
                     std::chrono::duration<double, std::milli>(Clock::now() - td).count() < budget);
            il_ms_ += std::chrono::duration<double, std::milli>(Clock::now() - td).count();
            ++il_chunks_;
            if (in_slot) rt_.set_active(slot_b);
            if (yielded) return {};
        }
        return {};
    };
    while (at < to) {
        while (next_block_ < blocks_.size() && blocks_[next_block_].end() <= at) ++next_block_;
        const bool in_image = next_block_ < blocks_.size() && blocks_[next_block_].at <= at &&
                              at < blocks_[next_block_].end();
        halo::model::Result r;
        if (in_image) {
            Block& b = blocks_[next_block_];
            if (b.positions.empty()) {
                r = rt_.session().prefill_embeddings(b.rows.data(), b.n_rows, at, b.grid);
                at += b.n_rows;
                ++next_block_;
            } else {
                // spread picture rows are separated by break/end tokens: feed each pad row and the text tokens between
                auto it = std::lower_bound(b.positions.begin(), b.positions.end(), at);
                const int width = b.n_rows > 0 ? (int) (b.rows.size() / (size_t) b.n_rows) : 0;
                while (at < to && at < b.end()) {
                    while (it != b.positions.end() && *it < at) ++it;
                    if (it != b.positions.end() && *it == at) {
                        const size_t k = (size_t) (it - b.positions.begin());
                        r = rt_.session().prefill_embeddings(b.rows.data() + k * (size_t) width, 1, at,
                                                             halo::model::ImageGrid{});
                        if (r.ok()) { ++it; ++at; }
                    } else {
                        int64_t end = std::min(to, b.end());
                        if (it != b.positions.end()) end = std::min(end, *it);
                        if (end <= at) end = at + 1;
                        r = text_span(end);
                        if (yielded_at >= 0) { cancelled = true; return Flow::quit; }
                    }
                    if (!r.ok() || runtime_.halted()) break;
                    progress_line("PP", at);
                }
            }
        } else {
            int64_t end = to;
            if (next_block_ < blocks_.size()) end = std::min(end, blocks_[next_block_].at);
            if (end <= at) end = at + 1;
            // A checkpoint split must not turn the end of a long prefill into decode windows.
            if (tail_at < 0 && end - at <= short_read_limit() && max_window() > 1 && blocks_.empty()) {
                r = read_short_span(end);
            } else {
                r = text_span(end);
            }
        }
        if (yielded_at >= 0) { cancelled = true; return Flow::quit; }
        if (r.ram_limit()) {
            kv_stop = r.message;
            cancelled = true;
            return Flow::quit;   // Finish the workspace and slot view through the stopped-read path.
        }
        if (!r.ok()) {
            halo::log::error("halo serve", "%s", r.message.c_str());
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::error;
        }
        if (runtime_.halted()) { cancelled = true; return Flow::quit; }
        progress_line("PP", at);
    }
    if (in_slot) rt_.set_active(slot_b);
    if (part_checkpoint(to) && !rt_.checkpoint_at(to, source, ids32)) {
        std::printf("ERR saving a conversation checkpoint failed: %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    return Flow::proceed;
}

// A short text span goes through decode windows instead of a prefill chunk. The window state is settled by the
// next call (or by checkpoint_at), as in the decode loop.
halo::model::Result SessionRequest::read_short_span(int64_t end) {
    const int cap = max_window();
    std::vector<int32_t> picks((size_t) cap);
    while (at < end) {
        if (runtime_.halted()) break;
        const int T = (int) std::min<int64_t>(cap, end - at);
        halo::model::DecodeRequest d;
        d.tokens = ids32.data() + at;
        d.n_tokens = T;
        d.pos = at;
        d.row_tokens = picks.data();
        const halo::model::Result r = rt_.session().decode_window(d);
        if (!r.ok()) return r;
        at += T;
        if (runtime_.o.prompt_cache > 0 && runtime_.o.prompt_cache_every > 0 &&
            rt_.session().supports_periodic_checkpoints() && at >= runtime_.pp_next_check) {
            if (at < n - 1 && !part_checkpoint(at) &&
                !rt_.checkpoint_at(at, ConvCheckpoint::kPeriodic, ids32)) {
                return {halo::model::Status::Error, runtime_.err};
            }
            runtime_.pp_next_check = at + runtime_.o.prompt_cache_every;
        }
        progress_line("PP", at);
        halo::core::progress_beat();
    }
    return {};
}

// ENC <image> <out> [<image> <out> ...]: one `ENC OK <n> <nx> <ny> <ms>` per image, or one `ENC ERR <message>`.
// ENCV <video> <out> [k=v ...] (a model that reads the shared preprocessor's patches): one `ENC OK <groups> <nx> <ny>
// <ms> <time,time,...>`, the file holding one record per two-frame group.
void SessionRuntime::enc_command(const std::string& cmd) {
    const bool video = cmd.rfind("ENCV ", 0) == 0;
    std::vector<std::string> replies;
    std::string fail;
    const auto ms_since = [](Clock::time_point t) { return (int) std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    const auto write_record = [&](std::FILE* fo, const std::vector<float>& rows, int n, halo::model::ImageGrid grid) {
        const int32_t width = n > 0 ? (int32_t) (rows.size() / (size_t) n) : 0;
        const int32_t hdr[5] = {kEmbeddingsMagic, n, grid.nx, grid.ny, width};
        return std::fwrite(hdr, sizeof hdr, 1, fo) == 1 && std::fwrite(rows.data(), sizeof(float), rows.size(), fo) == rows.size();
    };
    if (video) {
        std::string vpath, opath;
        halo::vision::VideoOptions vo;
        const halo::vision::Geometry geo;
        vo.group_tokens = geo.max_tokens;
        halo::vision::Video v;
        const auto te = Clock::now();
        if (!session().reads_patches()) fail = "this model reads no video";
        else if (!halo::vision::parse_encv(cmd, vpath, opath, vo, fail)) {
        } else if (!halo::vision::read_video(vpath, vo, v, fail)) {
        } else {
            std::vector<float> patches, rows;
            halo::vision::patchify_video(v.frames, (int) v.indices.size(), v.canvas, geo, patches);
            const int groups = v.groups(), nx = v.canvas.w / 32, ny = v.canvas.h / 32;
            const size_t per = patches.size() / (size_t) groups;
            std::FILE* fo = std::fopen(opath.c_str(), "wb");
            if (!fo) fail = "cannot write " + opath;
            for (int gi = 0; fail.empty() && gi < groups; ++gi) {
                const std::vector<float> part(patches.begin() + (ptrdiff_t) (gi * per), patches.begin() + (ptrdiff_t) ((gi + 1) * per));
                const halo::model::Result er = session().encode_patches(part, v.canvas.w, v.canvas.h, rows);
                if (!er.ok()) fail = er.message;
                else if (!write_record(fo, rows, nx * ny, {nx, ny})) fail = "short write to " + opath;
            }
            if (fo) std::fclose(fo);
            if (fail.empty())
                replies.push_back("ENC OK " + std::to_string(groups) + " " + std::to_string(nx) + " " + std::to_string(ny) + " " +
                                  std::to_string(ms_since(te)) + " " +
                                  halo::vision::times_text(halo::vision::group_times(v.indices, v.fps)));
        }
    } else {
        std::istringstream in(cmd);
        std::string word;
        in >> word;
        std::vector<std::string> words;
        while (in >> word) words.push_back(word);
        for (size_t i = 0; i + 1 < words.size() && fail.empty(); i += 2) {
            std::ifstream f(words[i], std::ios::binary);
            const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            std::vector<float> rows;
            int rows_n = 0;
            halo::model::ImageGrid grid;
            const auto te = Clock::now();
            const halo::model::Result er = bytes.empty() ? halo::model::Result{halo::model::Status::Error, "cannot read the image " + words[i]}
                                                           : session().encode_image(bytes.data(), bytes.size(), rows, rows_n, grid);
            if (!er.ok()) { fail = er.message; break; }
            std::FILE* fo = std::fopen(words[i + 1].c_str(), "wb");
            const bool ok = fo && write_record(fo, rows, rows_n, grid);
            if (fo) std::fclose(fo);
            if (!ok) { fail = "cannot write " + words[i + 1]; break; }
            replies.push_back("ENC OK " + std::to_string(rows_n) + " " + std::to_string(grid.nx) + " " + std::to_string(grid.ny) + " " +
                              std::to_string(ms_since(te)));
        }
    }
    session().images_done();
    if (!fail.empty()) std::printf("ENC ERR %s\n", fail.c_str());
    else for (const std::string& r : replies) std::printf("%s\n", r.c_str());
    std::fflush(stdout);
}

}  // namespace

int run_session(CommonOptions& o, halo::core::ModelFile& file, const halo::model::ModelAdapter& adapter,
                halo::model::LoadedModel& model) {
    std::string err;
    SessionRuntime runtime(o, file, err, model, adapter.token_names());
    runtime.pre_ = adapter.pretokenizer();
    return runtime.execute();
}

}  // namespace halo::program::serve
