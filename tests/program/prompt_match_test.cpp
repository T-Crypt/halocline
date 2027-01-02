// Exercise the shared restore path with synthetic token bytes and no device state.
#include "program/serve/request.hpp"
#include "program/serve/prompt_batch.hpp"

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
    PromptBatch batch;
    int decode_rounds = 0;
    Clock::duration decode_time = std::chrono::milliseconds(1);
    int budget = 6, passes = 0;
    std::vector<Ids> consumed{2};
    std::vector<int> ended;
    int prompt_batch_rows() const { return budget; }
    void end_prompt(int b) { ended.push_back(b); }
    bool read_prompts(std::span<const PromptSlice> parts) {
        ++passes;
        int total = 0;
        for (const auto& part : parts) {
            auto& dst = consumed[(size_t) part.slot];
            const auto& sl = bs[(size_t) part.slot];
            check(sl.read_at == (int64_t) dst.size() && part.rows > 0, "advance each slot from its own position");
            const auto start = sl.ids.begin() + sl.read_at;
            dst.insert(dst.end(), start, start + part.rows);
            total += part.rows;
        }
        check(total <= budget, "bound the combined rows");
        return true;
    }
    bool save_prompt(int b, ConvCheckpoint& ck) {
        check(ck.ids == consumed[(size_t) b], "checkpoint only the consumed prefix");
        ck.state_a.push_back(1);
        return true;
    }
    bool next_batch_window() override {
        if (!batch.step(*this)) return false;
        for (const auto& sl : bs)
            if (sl.decoding()) {
                ++decode_rounds;
                batch.decoded(decode_time);
                break;
            }
        return true;
    }
    void script_command(const std::string&) override { std::abort(); }
    void probe_command(const std::string&, std::string&) override { std::abort(); }
    bool vram_command(const std::string&, std::string&, bool, std::string*) override { std::abort(); }
    void sleep_command(bool, std::string&) override { std::abort(); }
    void between_requests(const std::string&) override {}
    Flow run_request() override;
    bool capture_admit(uint64_t, uint64_t) override { std::abort(); }
    bool copy_to_slot(int b, const Ids&, std::string&) override { return b == 0; }
    void enc_command(const std::string&) override { std::abort(); }
    size_t spill_to_disk(bool, size_t) override { std::abort(); }
    bool park_idle_engine(std::string&) override { std::abort(); }
    int64_t disk_min_tokens() const override { std::abort(); }
};

struct Read final : Request {
    using Request::Request;
    using Request::parse;
    Flow prepare_image() override { return Flow::proceed; }
    Flow decode() override { std::abort(); }
    Flow set_sampling() override { return Flow::proceed; }
    Flow read_to(int64_t) override { return Flow::error; }
    bool batch_prefill() const override { return true; }
    bool final_checkpoint = false;
    bool turn_checkpoint_at_last_token() const override { return final_checkpoint; }
    int64_t short_read_limit() const override { return runtime_.o.short_read; }
    void enqueue(int slot, const Ids& text, int cached) {
        runtime_.admit_slot = slot_b = slot;
        runtime_.admit_max_new = 1;
        in_slot = slot > 0;
        n = text.size();
        ids.assign(text.begin(), text.end());
        ids32 = text;
        read_from = resume = cached;
        r0 = Clock::now();
        check(read_prompt() == Flow::next, "admit before reading a prompt chunk");
    }
    bool release_room() override { return true; }
    bool checkpoint_mount(const ConvCheckpoint& c) override { return c.ids == Ids{0, 0} || c.ids == split; }
    void admit(int slot, int limit) {
        runtime_.admit_slot = slot_b = slot;
        runtime_.admit_max_new = limit;
        in_slot = slot > 0;
        n = prompt.size();
        produced_n = in_slot ? 0 : 1;
        p = n - 1 + produced_n;
        consumed.assign(prompt.begin(), prompt.begin() + p);
        finish = "length";
        yielded_at = -1;
        d0 = Clock::now();
        int yield = -1;
        runtime_.take_batch_controls(yield);
        check(complete() == Flow::next, "complete batch admission");
    }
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

Flow Cpu::run_request() {
    Read(*this).admit(admit_slot, (int) admit_max_new);
    return Flow::next;
}

// A BSTOP ends the request it was sent for, whenever it comes, and never the slot's next one.
void slot_stops() {
    halo::program::CommonOptions opts;
    opts.batch = 2;
    opts.prompt_cache = 2;
    opts.max_context = 64;
    halo::core::ModelFile file;
    std::string err;
    const int64_t vocab = 7;
    std::optional<halo::program::grammar::PackVocab> tables;
    Cpu r(opts, file, err, vocab, tables);
    r.bs.resize(2);
    auto& slot = r.bs[1];
    const std::string begin = "BGEN 1 8 0,0,5,6,0,0,0,0";
    const auto send = [&](const std::string& line) {
        r.in_lines.push_back({0, line});
        check(r.dispatch() == Flow::next, "the line is taken");
    };
    send(begin);
    check(slot.active && !slot.stop, "a request starts without a stop");
    send("BSTOP 1");
    check(slot.active && slot.stop, "a stop reaches the running request");
    r.finish_slot(1, "cancel");
    check(!slot.active && slot.cached && !slot.stop, "a stop ends with its request");
    send(begin);
    check(slot.active && !slot.stop, "a cancelled request does not cancel the slot's next one");

    r.finish_slot(1, "stop");
    send("BSTOP 1");
    check(!slot.stop, "a stop after BDONE finds no request");
    r.in_lines.push_back({0, "BSTOP 1"});
    int yield = -1;
    r.take_batch_controls(yield);
    check(!slot.stop && r.in_lines.empty(), "a stop after BDONE is dropped beside another read too");
    slot.stop = true;
    send(begin);
    check(slot.active && !slot.stop, "admission starts without an earlier stop");
    r.finish_slot(1, "stop");

    r.in_lines.push_back({0, begin});
    r.in_lines.push_back({0, "BSTOP 1"});
    r.take_batch_controls(yield);
    check(r.in_lines.size() == 2, "a stop stays behind the admission it is for");
    check(r.dispatch() == Flow::next, "admit with the stop waiting");
    check(slot.active && slot.stop && r.in_lines.empty(), "a stop during its own admission ends that request");
    r.finish_slot(1, "cancel");

    slot.partial = true;   // the slot holds a read that gave way
    send("BSTOP 1");
    send(begin);
    check(slot.active && slot.stop, "a stop between a parked read and its return ends that request");
}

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
    {
        halo::program::CommonOptions opts;
        opts.batch = 2;
        opts.prompt_cache = 2;
        opts.max_context = 64;
        halo::core::ModelFile file;
        std::string err;
        const int64_t vocab = 7;
        std::optional<halo::program::grammar::PackVocab> tables;
        Cpu r(opts, file, err, vocab, tables);
        r.bs.resize(2);
        Read(r).enqueue(0, prompt, 0);
        Read(r).enqueue(1, longer, 0);
        check(r.bs[0].active && r.bs[1].active, "two live slots before the first forward pass");
        check(r.bs[0].p == 7 && r.bs[1].p == 5 && r.bs[1].x == 4, "reserve the final token for decode");
        r.bs[0].read_root = 2;
        check(r.batch.step(r) && r.passes == 1 && r.bs[0].read_at == 2 && r.bs[1].read_at == 4,
              "share one pass and redistribute rows at the root checkpoint");
        check(r.dispatch() == Flow::next && r.passes == 2 && r.decode_rounds == 1 &&
              r.bs[0].decoding() && r.bs[1].decoding(), "both reach decode");
        check(r.consumed[0] == Ids(prompt.begin(), prompt.end() - 1) &&
              r.consumed[1] == Ids(longer.begin(), longer.end() - 1), "preserve both prompts in order");
        r.bs[0].read_at = 0;
        r.bs[0].stop = true;
        check(r.batch.step(r) && !r.bs[0].active && !r.bs[0].cached && r.bs[1].decoding() && r.passes == 2,
              "cancel only the reading slot without publishing unprocessed tokens");
        r.in_lines.push_back({0, "BSTOP 1"});
        check(r.dispatch() == Flow::next && r.dispatch() == Flow::next && !r.bs[1].active && r.decode_rounds == 1,
              "a cancelled decoder must not start another window");
        r.bs[0].active = true;
        r.bs[0].produced = 3;
        r.bs[0].t0 = Clock::now();
        r.stdin_lost.store(true);
        check(r.dispatch() == Flow::next && !r.bs[0].active && r.decode_rounds == 1,
              "end of input stops decode before another window");
    }
    {
        halo::program::CommonOptions opts;
        opts.batch = 4;
        opts.max_context = 65536;
        halo::core::ModelFile file;
        std::string err;
        const int64_t vocab = 7;
        std::optional<halo::program::grammar::PackVocab> tables;
        Cpu r(opts, file, err, vocab, tables);
        r.bs.resize(4);
        r.consumed.resize(4);
        r.budget = 16384;
        opts.prompt_cache_every = 0;  // Measure the row budget without the 16K checkpoint split.
        Read(r).enqueue(1, Ids(32769, 1), 0);
        Read(r).enqueue(2, Ids(32769, 2), 0);
        check(r.dispatch() == Flow::next && r.decode_rounds == 0 && r.bs[1].read_at == 8192 && r.bs[2].read_at == 8192,
              "a burst can take the full budget");
        r.bs[0].active = true;
        check(r.dispatch() == Flow::next && r.decode_rounds == 1 && r.bs[1].read_at == 8704 && r.bs[2].read_at == 8704,
              "one bounded read before the first decode window");
        r.bs[0].produced = 128;
        r.bs[0].read_after = {};
        check(r.dispatch() == Flow::next && r.decode_rounds == 2 && r.bs[1].read_at == 9216 && r.bs[2].read_at == 9216,
              "a running stream advances after each shared pass");
        r.bs[0] = Runtime::BSlot{};
        check(r.dispatch() == Flow::next && r.decode_rounds == 2 && r.bs[1].read_at == 17408 && r.bs[2].read_at == 17408,
              "restore the full budget when decode ends");
        check(r.dispatch() == Flow::next && r.dispatch() == Flow::next && r.passes == 6 && r.decode_rounds == 3 &&
              r.bs[1].decoding() && r.bs[2].decoding(), "resume decode as soon as readers finish");
    }
    // Bounded prefill: the row cap and the decode slice decision at its boundaries.
    {
        check(PromptBatch::kPrefillRowCap == 6144 && PromptBatch::kDecodeSlicePermille == 125,
              "bounded prefill uses the 6,144-row cap and the 12.5% decode slice");
        check(PromptBatch::prefill_rows(16384, true) == 6144, "an active decoder caps a prefill read at 6,144 rows");
        check(PromptBatch::prefill_rows(4096, true) == 4096, "a budget below the cap is kept");
        check(PromptBatch::prefill_rows(16384, false) == 16384,
              "with no active decoder the full prefill budget applies");
        check(PromptBatch::decode_slice(std::chrono::milliseconds(8000)) == std::chrono::milliseconds(1000),
              "the decode slice is 12.5% of the prefill read time");
        check(PromptBatch::decode_slice(Clock::duration::zero()) == Clock::duration::zero(),
              "a zero-length prefill read earns no decode slice");
    }
    {
        halo::program::CommonOptions opts;
        opts.batch = 2;
        opts.prompt_cache = 2;
        opts.max_context = 64;
        halo::core::ModelFile file;
        std::string err;
        std::optional<halo::program::grammar::PackVocab> tables;
        const int64_t vocab = 7;
        Cpu r(opts, file, err, vocab, tables);
        check(r.text_tokenizer.load(R"({"x":0,"a":1,"b":2,"c":3,"d":4,"ab":5,"cd":6})", "a b\nc d", "[]", err), "load bytes");
        r.conversations.emplace(0, 0);
        r.bs.resize(2);
        auto& sl = r.bs[0];
        sl.cached = true;
        sl.ids = {0, 0, 1, 2, 1};
        sl.checks.resize(1);
        sl.checks.front().ids = split;
        check(!r.slot_meets(prompt, false, 48)[0].match, "checkpoint growth must leave room for the answer");
        check(r.slot_meets(prompt, false, 8)[0].match == 4, "a changed reply still meets the respelled checkpoint");
        r.admit_slot = 0;
        r.admit_max_new = 8;
        check(Read(r).run(false, 9, 8) == 4, "restore the same checkpoint advertised by slot matching");
    }
    slot_stops();
    {
        halo::program::CommonOptions opts;
        halo::core::ModelFile file;
        std::string err;
        const int64_t vocab = 7;
        std::optional<halo::program::grammar::PackVocab> tables;
        Cpu r(opts, file, err, vocab, tables);
        r.stop_before.store(1);
        r.gent_ids[1] = prompt;
        r.in_lines.push_back({0, "GEN 4 @1"});
        r.in_lines.push_back({1, "GEN 4 0,1"});
        check(r.next_line(r.line) && Read(r).parse() == Flow::proceed, "parse the tokenized request");
        check(r.halted(), "STOP received during tokenization survives parsing");
        check(r.try_next_line(r.line) && Read(r).parse() == Flow::proceed && !r.halted(),
              "a later request does not inherit the STOP");
        r.stdin_lost.store(true);
        check(r.halted(), "EOF stops requests regardless of their input sequence");
    }
    {
        halo::program::CommonOptions opts;
        opts.batch = 2;
        opts.prompt_cache = 3;
        opts.short_read = 3;
        opts.max_context = 64;
        halo::core::ModelFile file;
        std::string err;
        std::optional<halo::program::grammar::PackVocab> tables;
        const int64_t vocab = 7;
        Cpu r(opts, file, err, vocab, tables);
        r.bs.resize(2);
        r.budget = 8;
        r.cvec_cached = true;
        Read read(r);
        read.final_checkpoint = true;
        read.enqueue(0, prompt, 0);
        for (int pass = 0; pass < 4 && r.bs[0].read_at >= 0; ++pass)
            check(r.next_batch_window(), "read through both anchors");
        auto& sl = r.bs[0];
        sl.active = false;
        sl.cached = true;
        check(sl.checks.size() == 2 && sl.checks.front().ids.size() == 4 && sl.checks.back().ids.size() == 7,
              "save a near-tail checkpoint without losing the exact prompt checkpoint");
        check(halo::core::conversation_disk_checkpoint_indices(sl.checks) == std::vector<size_t>{1},
              "a tail anchor does not use a disk turn slot");
        Ids merged = prompt;
        merged[6] = 2;
        check(r.slot_meets(merged, false, 8)[0].match == 4, "a two-token rewrite keeps the stable prefix");
        check(r.slot_meets(prompt, false, 8)[0].match == 7, "an exact replay keeps the last checkpoint");
        merged[2] = 4;
        check(!r.slot_meets(merged, false, 8)[0].match, "an earlier edit invalidates both checkpoints");
        r.o.prompt_cache_every = 2;
        read.enqueue(1, prompt, 0);
        auto& other = r.bs[1];
        other.read_root = 2;
        for (int pass = 0; pass < 4 && other.read_at >= 0; ++pass)
            check(r.next_batch_window(), "finish reading through the root and periodic boundaries");
        check(other.decoding() && other.checks.size() == 3 && other.checks[0].ids.size() == 2 &&
              other.checks[1].ids.size() == 4 && other.checks[2].ids.size() == 7,
              "a periodic save between the tail and turn cannot evict the tail");
        r.checks = std::move(other.checks);
        check(r.touch_check(4, ConvCheckpoint::kTurnEnd) &&
              halo::core::conversation_disk_checkpoint_indices(r.checks) == std::vector<size_t>({0, 1, 2}),
              "a real turn at the same position promotes a resident tail to a disk turn");
        r.checks.clear();
        r.o.short_read = 0;
        read.enqueue(0, prompt, 0);
        check(sl.read_tail < 0 && sl.read_turn == 7, "zero disables the tail only");
        r.o.short_read = 3;
        r.o.prompt_cache = 2;
        read.enqueue(0, prompt, 0);
        check(sl.read_tail < 0 && sl.read_turn == 7, "a small cache leaves room for the root and turn");
    }
    {
        halo::program::CommonOptions opts;
        opts.batch = 2;
        opts.prompt_cache = 3;
        opts.max_context = 64;
        halo::core::ModelFile file;
        std::string err;
        std::optional<halo::program::grammar::PackVocab> tables;
        const int64_t vocab = 7;
        Cpu r(opts, file, err, vocab, tables);
        check(r.text_tokenizer.load(R"({"x":0,"a":1,"b":2,"c":3,"d":4,"ab":5,"cd":6})", "a b\nc d", "[]", err), "load bytes");
        r.conversations.emplace(0, 0);
        r.bs.resize(2);
        auto& sl = r.bs[0];
        sl.cached = true;
        sl.ids = {0, 0, 1, 2, 1};
        sl.checks.resize(1);
        sl.checks.front().ids = split;
        check(!r.slot_meets(prompt, false, 48)[0].match, "checkpoint growth must leave room for the answer");
        check(r.slot_meets(prompt, false, 8)[0].match == 4, "a changed reply still meets the respelled checkpoint");
        r.admit_slot = 0;
        r.admit_max_new = 8;
        check(Read(r).run(false, 9, 8) == 4, "restore the same checkpoint advertised by slot matching");
    }
    {
        halo::program::CommonOptions opts;
        opts.batch = 2;
        opts.prompt_cache = 2;
        opts.max_context = 64;
        halo::core::ModelFile file;
        std::string err;
        const int64_t vocab = 7;
        std::optional<halo::program::grammar::PackVocab> tables;
        Cpu r(opts, file, err, vocab, tables);
        r.bs.resize(2);
        r.in_lines.push_back(Runtime::InputLine{0, "BSTOP 0"});
        Read(r).admit(0, 1);
        check(!r.bs[0].active && r.in_lines.empty(), "one-token request ended during admission");
        Read(r).admit(0, 8);
        check(r.bs[0].active && !r.bs[0].stop, "a completed admission cannot cancel the next request");

        r.in_lines.push_back(Runtime::InputLine{1, "BSTOP 1"});
        r.cvec_cached = true;
        r.checks.resize(2);
        r.checks[0].ids = {0, 0};
        r.checks[1].ids.assign(prompt.begin(), prompt.end() - 1);
        Read(r).admit(1, 8);
        auto& slot = r.bs[1];
        check(slot.active && slot.stop, "preserve a stop for the continuing admission");
        check(slot.checks.size() == 2 && slot.checks.back().ids == slot.ids, "retain the prompt-end checkpoint");
        slot.ids.push_back(prompt.back());
        slot.active = false;
        slot.cached = true;
        check(r.slot_meets(prompt, false, 8)[1].match == 7, "repeat prompt reuses its prefix after a batch window");
    }
    {
        halo::program::CommonOptions opts;
        opts.batch = 2;
        opts.prompt_cache = 2;
        opts.max_context = 64;
        halo::core::ModelFile file;
        std::string err;
        const int64_t vocab = 7;
        std::optional<halo::program::grammar::PackVocab> tables;
        Cpu r(opts, file, err, vocab, tables);
        r.bs.resize(2);
        Read(r).enqueue(0, prompt, 0);
        Read(r).enqueue(1, longer, 2);
        r.consumed[1] = {0, 0};
        check(r.bs[0].active && r.bs[1].active, "both prompts must be live before the first forward pass");
        check(r.bs[0].p == 7 && r.bs[1].p == 5 && r.bs[1].x == 4, "keep the last token for decode");
        r.bs[1].read_turn = 4;
        r.budget = 1;
        check(!r.next_batch_window() && r.passes == 0, "reject too few rows before either session advances");
        r.budget = 6;
        check(r.next_batch_window() && r.passes == 1 && r.bs[0].read_at == 4 && r.bs[1].read_at == 4,
              "redistribute unused rows from a later slot to the lead");
        check(r.bs[1].checks.size() == 1 && r.bs[1].checks.front().ids == split, "stop at the turn checkpoint");
        check(r.next_batch_window() && r.passes == 2 && r.bs[0].decoding() && r.bs[1].decoding(), "both reach decode");
        check(r.consumed[0] == Ids(prompt.begin(), prompt.end() - 1) && r.consumed[1] == Ids(longer.begin(), longer.end() - 1),
              "read the two prompts in order without their final tokens");
        check(r.ended.size() == 2, "release both prompt workspaces");
        r.bs[0] = Runtime::BSlot{};
        r.consumed[0].clear();
        Read(r).enqueue(0, prompt, 0);
        r.bs[0].stop = true;
        check(r.next_batch_window() && !r.bs[0].active && !r.bs[0].cached && r.bs[1].decoding() && r.passes == 2 &&
              r.ended.size() == 3 && r.ended.back() == 0, "cancel only the reading slot before its next pass");
    }
    {
        halo::program::CommonOptions opts;
        opts.batch = 4;
        opts.max_context = 65536;
        halo::core::ModelFile file;
        std::string err;
        const int64_t vocab = 7;
        std::optional<halo::program::grammar::PackVocab> tables;
        Cpu r(opts, file, err, vocab, tables);
        r.bs.resize(4);
        r.consumed.resize(4);
        r.budget = 16384;
        r.decode_time = std::chrono::milliseconds(50);
        r.bs[0].active = true;
        r.bs[0].produced = 128;
        r.bs[0].read_after = Clock::time_point::max();
        Read(r).enqueue(1, Ids(32769, 1), 0);
        Read(r).enqueue(2, Ids(32769, 2), 0);
        r.batch.prefill_first = true;
        int bounded_passes = 0;
        while (r.bs[1].read_at >= 0 || r.bs[2].read_at >= 0) {
            const int before = r.passes;
            check(r.next_batch_window() && r.passes == before + 1, "a bounded prefill step advances both reads");
            ++bounded_passes;
            check(r.bs[1].read_at == r.bs[2].read_at &&
                      (r.bs[1].read_at < 0 || r.bs[1].read_at <= 3072 * bounded_passes),
                  "each bounded pass reads at most 3,072 rows per slot");
        }
        check(bounded_passes == 12 && r.bs[1].decoding() && r.bs[2].decoding() && r.decode_rounds == 12,
              "12 bounded passes drain both prompts beside the active decoder (the 16,384 checkpoint splits one pass)");
        check(r.next_batch_window() && r.passes == 12 && r.decode_rounds == 13,
              "decode-only windows continue after the reads drain");
    }
    {
        halo::program::CommonOptions opts;
        opts.batch = 4;
        opts.max_context = 65536;
        halo::core::ModelFile file;
        std::string err;
        const int64_t vocab = 7;
        std::optional<halo::program::grammar::PackVocab> tables;
        Cpu r(opts, file, err, vocab, tables);
        r.bs.resize(4);
        r.consumed.resize(4);
        r.budget = 16384;
        r.bs[0].active = true;
        r.bs[0].produced = 128;
        Read(r).enqueue(1, Ids(40000, 1), 0);
        r.batch.prefill_first = true;
        check(r.next_batch_window() && r.passes == 1 && r.bs[1].read_at == 6144,
              "one reader beside an active decoder takes the full 6,144-row cap");
        r.batch.remaining = std::chrono::milliseconds(100);
        r.decode_time = std::chrono::milliseconds(30);
        check(r.next_batch_window() && r.passes == 1 && r.decode_rounds == 2 &&
              r.batch.remaining == std::chrono::milliseconds(70),
              "the incumbent decoder yields the prefill read during its decode slice");
        check(r.next_batch_window() && r.passes == 1 && r.batch.remaining == std::chrono::milliseconds(40),
              "each decode window is charged against the slice");
        r.decode_time = std::chrono::milliseconds(50);
        check(r.next_batch_window() && r.passes == 1 && r.batch.remaining == std::chrono::milliseconds(-10),
              "the slice runs out after the charged decode time");
        r.decode_time = std::chrono::milliseconds(1);
        check(r.next_batch_window() && r.passes == 2 && r.bs[1].read_at == 12288,
              "the next bounded prefill read resumes after the slice");
    }
    {
        halo::program::CommonOptions opts;
        opts.batch = 4;
        opts.max_context = 65536;
        halo::core::ModelFile file;
        std::string err;
        const int64_t vocab = 7;
        std::optional<halo::program::grammar::PackVocab> tables;
        Cpu r(opts, file, err, vocab, tables);
        r.bs.resize(4);
        r.consumed.resize(4);
        r.budget = 16384;
        Read(r).enqueue(1, Ids(16385, 1), 0);
        Read(r).enqueue(2, Ids(16385, 2), 0);
        r.batch.prefill_first = true;
        check(r.next_batch_window() && r.passes == 1 && r.bs[1].read_at == 8192 && r.bs[2].read_at == 8192,
              "with no active decoder a prefill-first read keeps the full 16,384-row budget");
        check(r.next_batch_window() && r.passes == 2 && r.bs[1].decoding() && r.bs[2].decoding(),
              "the prompts finish reading and become decoders");
    }
    {
        halo::program::CommonOptions opts;
        opts.batch = 4;
        opts.max_context = 64;
        halo::core::ModelFile file;
        std::string err;
        const int64_t vocab = 7;
        std::optional<halo::program::grammar::PackVocab> tables;
        Cpu r(opts, file, err, vocab, tables);
        r.bs.resize(4);
        r.consumed.resize(4);
        r.budget = 6;
        Read(r).enqueue(0, Ids(2, 1), 0);
        for (int b = 1; b < 4; ++b) Read(r).enqueue(b, Ids(24, b), 0);
        check(r.next_batch_window() && r.bs[0].decoding() && !r.bs[1].decoding(), "the short prompt reaches decode first");
        check(r.bs[0].read_after == Clock::time_point{}, "do not charge a decode interval for a prefill-only pass");
        r.bs[0].produced = 1;
        check(r.next_batch_window() && r.passes == 2 && r.bs[0].read_after != Clock::time_point{},
              "resume prefill after the first window and protect the active stream");
        r.bs[0].read_after = Clock::time_point::max();
        check(r.next_batch_window() && r.passes == 2, "yield during the decode interval");
        r.bs[0] = Runtime::BSlot{};
        r.bs[0].active = true;
        check(r.next_batch_window() && r.passes == 3, "a new decoder does not inherit its predecessor's interval");
        check(r.decode_divisor(3, true) == 2 && r.decode_divisor(1, false) == 2 && r.decode_divisor(2, false) == 3 &&
              r.decode_divisor(3, false) == 8 && r.decode_divisor(7, false) == 8,
              "shorten the decode interval only when established streams compete with several prompts");
    }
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
