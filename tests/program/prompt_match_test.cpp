// Exercise the shared restore path with synthetic token bytes and no device state.
#include "program/serve/request.hpp"

using namespace halo::program::serve;

namespace {
using Ids = std::vector<int32_t>;
const Ids prompt = {0, 0, 5, 6, 0, 0, 0, 0};   // xxabcdxxxx
const Ids split = {0, 0, 1, 2};                 // xxab, one extra token
const Ids longer = {0, 0, 1, 2, 3, 4};          // xxabcd, two extra tokens
int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

struct Cpu final : Runtime {
    using Runtime::Runtime;
    bool slot0_solo() const override { return true; }
    int64_t slot_context(int) const override { return o.max_context; }
    bool park_current(size_t, int64_t) override { return true; }
    bool copy_from_slot(int b, const ConvCheckpoint* c, std::string&) override {
        check(b == 1 && !c && bs[1].ids == longer, "copy the full longer match");
        return true;
    }
    int init_before_input() override { std::abort(); }
    int init_after_input() override { std::abort(); }
    void print_info() override { std::abort(); }
    bool next_batch_window() override { std::abort(); }
    void script_command(const std::string&) override { std::abort(); }
    void probe_command(const std::string&, std::string&) override { std::abort(); }
    bool vram_command(const std::string&, std::string&, bool, std::string*) override { std::abort(); }
    void sleep_command(bool, std::string&) override { std::abort(); }
    void between_requests(const std::string&) override { std::abort(); }
    Flow run_request() override { std::abort(); }
    bool capture_admit(uint64_t, uint64_t) override { std::abort(); }
    bool copy_to_slot(int, const Ids&, std::string&) override { std::abort(); }
    void enc_command(const std::string&) override { std::abort(); }
    size_t spill_to_disk(bool, size_t) override { std::abort(); }
    bool park_idle_engine(std::string&) override { std::abort(); }
    int64_t disk_min_tokens() const override { std::abort(); }
};

struct Read final : Request {
    using Request::Request;
    Flow prepare_image() override { return Flow::proceed; }
    Flow decode() override { std::abort(); }
    Flow set_sampling() override { std::abort(); }
    Flow read_to(int64_t) override { std::abort(); }
    bool release_room() override { return true; }
    bool checkpoint_mount(const ConvCheckpoint& c) override { return c.ids == Ids{0, 0}; }
    int64_t short_pass(bool clip) {
        runtime_.line = std::string("GEN 3 request=48 ") + (clip ? "clip=1 " : "") + "0,0,5,6,0,0,0,0";
        check(parse() == Flow::proceed && prepare_prompt() == Flow::proceed, "short solo pass admitted");
        check(restore() == Flow::proceed, "short solo pass restored");
        check(max_new == 3 && request_max == (clip ? 47 : 48), "keep the pass separate from the request");
        return resume;
    }
    int64_t run(bool clip, int64_t expected_n, int64_t expected_cap) {
        const auto handle = runtime_.hold_prompt({prompt, false});
        runtime_.line = std::string("GEN 1 ") + (clip ? "clip=1 " : "") + "#" + std::to_string(handle);
        check(parse() == Flow::proceed && prepare_prompt() == Flow::proceed, "valid admission");
        check(restore() == Flow::proceed, "restore succeeded");
        check(n == expected_n, "physical prompt length");
        check(max_new == 1 && runtime_.admit_max_new == expected_cap, "BGEN settles the slot, not its first token");
        check(n + runtime_.admit_max_new + 8 <= runtime_.slot_context(0), "answer still fits");
        return resume;
    }
};

struct BoundaryRead final : Request {
    using Request::Request;
    std::vector<int64_t> stops;
    bool last_token = true;
    Flow prepare_image() override { return Flow::proceed; }
    Flow decode() override { std::abort(); }
    Flow set_sampling() override { return Flow::proceed; }
    Flow read_to(int64_t to) override {
        stops.push_back(to);
        at = to;
        return Flow::proceed;
    }
    bool release_room() override { return true; }
    bool checkpoint_mount(const ConvCheckpoint&) override { return true; }
    bool turn_checkpoint_at_last_token() const override { return last_token; }
    Flow boundaries() {
        stops.clear();
        ids = {0, 0, 9, 2, 5, 9, 3, 5};
        n = (int64_t) ids.size();
        resume = 0;
        read_from = 0;
        at = 0;
        yielded_at = -1;
        cancelled = false;
        return read_prompt();
    }
};

void replay(int spare, const Ids& other, int64_t expected, const char* label, bool clip = false, int64_t ctx = 64,
            bool solo = false) {
    halo::program::CommonOptions opts;
    opts.batch = 3;
    opts.prompt_cache = 2;
    opts.max_context = ctx;
    halo::core::ModelFile file;
    std::string err;
    const int64_t vocab = 7;
    std::optional<halo::program::grammar::PackVocab> tables;
    Cpu r(opts, file, err, vocab, tables);
    check(r.text_tokenizer.load(R"({"x":0,"a":1,"b":2,"c":3,"d":4,"ab":5,"cd":6})", "a b\nc d", "[]", err), "load token bytes");
    r.conversations.emplace(0, 0);
    r.bs.resize(3);
    r.bs[0].cached = true;
    r.bs[0].ids = split;
    r.bs[0].checks.resize(1);
    r.bs[0].checks.front().ids = {0, 0};
    r.bs[1].cached = !other.empty();
    r.bs[1].ids = other;
    r.bs[2].active = true;
    r.solo_slot = -1;
    if (solo) {
        r.solo_slot = 0;
        r.admit_slot = -1;
        check(Read(r).short_pass(clip) == expected, label);
        return;
    }
    r.admit_slot = 0;
    r.admit_max_new = ctx - 16 - spare;
    const auto matches = r.slot_meets(prompt, false, r.admit_max_new, clip);
    check(matches[0].held == 4 && matches[0].match == (expected >= 4 ? 4 : 2), "use the turn checkpoint when the reply cannot fit");
    check(matches[1].held == (int64_t) other.size(), "keep the idle length even on a miss");
    check(matches[1].match == (expected == 6 ? 6 : 0), "do not advertise an oversized reply without a checkpoint");
    const int64_t physical = expected == 6 ? 10 : expected == 4 ? 9 : 8;
    check(Read(r).run(clip, physical, clip ? ctx - 8 - physical : r.admit_max_new) == expected, label);
}
}  // namespace

int main() {
    replay(1, {}, 4, "the shorter prefix fits alone");
    replay(1, longer, 4, "an oversized candidate must not hide a feasible prefix");
    replay(2, longer, 6, "the longest prefix wins when both fit");
    replay(0, longer, 2, "only the checkpoint fits");
    replay(0, {}, 2, "strict short pass", false, 64, true);
    replay(0, {}, 4, "flexible short pass", true, 64, true);
    replay(0, {}, 4, "clipping permits growth", true);
    replay(0, longer, 6, "both candidates fit with clipping", true);
    replay(0, {}, 2, "even a clipped answer must have room for one token", true, 17);

    // One idle slot scored for a prompt: what it holds, the control vectors it was read with, and whether the
    // prompt carries pictures - the same scoring the engine answers PMATCH with.
    auto scored = [](const Ids& held, const Ids& checkpoint, bool slot_cvec, bool media, int64_t ask) {
        halo::program::CommonOptions opts;
        opts.batch = 2;
        opts.prompt_cache = 2;
        opts.max_context = 64;
        halo::core::ModelFile file;
        std::string err;
        const int64_t vocab = 7;
        std::optional<halo::program::grammar::PackVocab> tables;
        Cpu r(opts, file, err, vocab, tables);
        check(r.text_tokenizer.load(R"({"x":0,"a":1,"b":2,"c":3,"d":4,"ab":5,"cd":6})", "a b\nc d", "[]", err),
              "load the token bytes for one slot");
        r.cvec_cached = true;   // the setting the session and the idle slots were read with
        r.bs.resize(2);
        r.bs[1].cached = true;
        r.bs[1].ids = held;
        r.bs[1].cvec = slot_cvec;
        if (!checkpoint.empty()) {
            r.bs[1].checks.resize(1);
            r.bs[1].checks.back().ids = checkpoint;   // the source is kTurnEnd
        }
        return r.slot_meets(prompt, media, ask);
    };
    {   // A conversation read with the other control-vector setting is no source: the restore behind PMATCH drops it
        // again, so the client would pay for a slot that cannot continue its chat.
        const auto same = scored(longer, {}, true, false, 40);
        check(same[1].match == 6 && same[1].held == 6, "a slot read with the same control vectors is a source");
        const auto diff = scored(longer, {}, false, false, 40);
        check(diff[1].match == 0, "a slot read with the other control vectors offers no match");
        check(diff[1].held == 6, "an incompatible slot still occupies its cells");
        const auto ck_on = scored(Ids{0, 0, 9}, Ids{0, 0, 5}, true, false, 40);
        check(ck_on[1].match == 3 && ck_on[1].held == 3, "a turn checkpoint in a compatible slot is a source");
        const auto ck_off = scored(Ids{0, 0, 9}, Ids{0, 0, 5}, false, false, 40);
        check(ck_off[1].match == 0, "a turn checkpoint rescues nothing in a slot read with the other control vectors");
        check(ck_off[1].held == 3, "a checkpoint miss preserves occupancy");
    }
    {   // The pictures are placed by the request that reads the prompt, so at PMATCH time a held conversation can
        // only meet a media prompt as the exact start of it: neither its pieces of the same bytes nor its checkpoints.
        const auto pieces = scored(split, {}, true, true, 40);
        check(pieces[1].match == 0 && pieces[1].held == 4, "the model's own pieces do not meet a media prompt");
        const auto words = scored(split, {}, true, false, 40);
        check(words[1].match == 4, "the same pieces do meet the prompt with no pictures");
        const auto turn = scored(Ids{0, 0, 9}, Ids{0, 0, 5}, true, true, 40);
        check(turn[1].match == 0 && turn[1].held == 3, "a turn checkpoint does not meet a media prompt either");
        const auto start = scored(Ids{0, 0}, {}, true, true, 40);
        check(start[1].match == 2, "the exact start of the prompt still meets a media prompt");
        const auto full = scored(prompt, {}, true, true, 40);
        check(full[1].match == 0 && full[1].held == 8, "a held conversation is never the whole media prompt");
    }
    {   // A scanned turn boundary stays the checkpoint; a template without one falls back to the token before the
        // generation prompt.
        halo::program::CommonOptions opts;
        opts.prompt_cache = 2;
        opts.turn_token = 9;
        opts.reply_role_token = -1;
        opts.tail_role_token = -1;
        opts.prompt_cache_root = 0;
        halo::core::ModelFile file;
        std::string err;
        const int64_t vocab = 7;
        std::optional<halo::program::grammar::PackVocab> tables;
        Cpu r(opts, file, err, vocab, tables);
        BoundaryRead read(r);
        check(read.boundaries() == Flow::proceed && read.stops == std::vector<int64_t>({5, 7}),
              "a scanned turn boundary is not overwritten by the last token");
        r.o.turn_token = -1;
        check(read.boundaries() == Flow::proceed && read.stops == std::vector<int64_t>({7}),
              "a template without a turn token checkpoints before the last token");
    }
    return failures ? 1 : 0;
}
