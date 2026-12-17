// CPU replay of native PMATCH. No model, GPU work or saved user prompts.
#include "program/serve/state.hpp"

using namespace halo::program::serve;

struct Replay final : Runtime {
    using Runtime::Runtime;
    bool slot0_solo() const override { return true; }
    int64_t slot_context(int) const override { return 262144; }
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
    bool park_current(size_t, int64_t) override { std::abort(); }
    bool copy_from_slot(int, const ConvCheckpoint*, std::string&) override { std::abort(); }
    bool copy_to_slot(int, const std::vector<int32_t>&, std::string&) override { std::abort(); }
    void enc_command(const std::string&) override { std::abort(); }
    size_t spill_to_disk(bool, size_t) override { std::abort(); }
    bool park_idle_engine(std::string&) override { std::abort(); }
    int64_t disk_min_tokens() const override { std::abort(); }
};

constexpr int64_t kAnswerReserve = 262144 - 261776 - 8;   // room after the longest prompt

int main() {
    halo::program::CommonOptions opts;
    opts.batch = 4;
    opts.prompt_cache = 2;
    halo::core::ModelFile file;
    std::string err;
    const int64_t vocab = 248320;
    std::optional<halo::program::grammar::PackVocab> tables;
    Replay r(opts, file, err, vocab, tables);
    r.text_tokenizer_note = "IDs only";
    r.bs.resize(4);
    for (int i = 0; i < 4; ++i) {
        auto& slot = r.bs[i];
        slot.cached = true;
        slot.ids.assign(261775, 42);
        slot.ids[1000] = 10 + i;
        slot.checks.resize(2);
        slot.checks[0].source = ConvCheckpoint::kRoot;
        slot.checks[0].ids.assign(slot.ids.begin(), slot.ids.begin() + 1000);
        slot.checks[1].source = ConvCheckpoint::kTurnEnd;
        slot.checks[1].ids.assign(slot.ids.begin(), slot.ids.begin() + 250271);
    }
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; }
    };
    for (int i = 0; i < 4; ++i) {
        auto prompt = r.bs[i].checks[1].ids;
        prompt.resize(250276, 55);
        const auto handle = r.hold_prompt({prompt, false});
        r.prompt_command("PMATCH " + std::to_string(handle) + " " + std::to_string(kAnswerReserve));
        const auto matches = r.slot_meets(prompt, false, kAnswerReserve);
        for (int b = 0; b < 4; ++b) {
            check(matches[b].held == 261775, "held count still includes generated text");
            check(matches[b].match == (b == i ? 250271 : 0), "only the matching turn attracts the replay");
        }
    }
    auto& slot = r.bs[3];
    auto prompt = slot.ids;
    prompt.push_back(55);
    check(r.slot_meets(prompt, false, kAnswerReserve)[3].match == 261775, "a full continuation wins");
    prompt = slot.checks.back().ids;
    check(!r.slot_meets(prompt, false, kAnswerReserve)[3].match, "leave the final token for verification");
    prompt.push_back(55);
    check(!r.slot_meets(prompt, true, kAnswerReserve)[3].match, "a media request lacks image keys at admission");
    slot.active = true;
    check(!r.slot_meets(prompt, false, kAnswerReserve)[3].match, "no active slot");
    slot.active = false;
    slot.checks.back().imgs.push_back({1, 47});
    check(!r.slot_meets(prompt, false, kAnswerReserve)[3].match, "no checkpoint containing an image");
    slot.checks.back().imgs.clear();
    slot.checks.back().source = ConvCheckpoint::kPeriodic;
    check(!r.slot_meets(prompt, false, kAnswerReserve)[3].match, "a stride is not a turn");
    r.live_ok = true;
    r.cvec_cached = true;
    r.live = r.bs[0].ids;
    r.checks = std::move(r.bs[0].checks);
    r.bs[0].cached = false;
    prompt = r.checks.back().ids;
    prompt.push_back(55);
    check(r.slot_meets(prompt, false, kAnswerReserve)[0].match == 250271, "solo state in slot zero");
    r.checks.front().source = ConvCheckpoint::kTurnEnd;
    std::swap(r.checks.front(), r.checks.back());
    check(r.slot_meets(prompt, false, kAnswerReserve)[0].match == 250271,
          "a later short turn cannot displace a longer match");
    r.bs[1].checks.front().source = ConvCheckpoint::kTurnEnd;
    prompt[1000] = 99;
    const auto shared = r.slot_meets(prompt, false, kAnswerReserve);
    check(shared[0].match == 1000 && shared[1].match == 1000, "equal shared turns have equal scores");
    r.cvec_cached = false;
    check(!r.slot_meets(prompt, false, kAnswerReserve)[0].match, "a different projection cannot claim a turn");
    r.cvec_cached = true;
    r.live_ok = false;
    check(!r.slot_meets(prompt, false, kAnswerReserve)[0].match, "an invalid solo session cannot claim a turn");

    auto& turn = r.checks.front();
    turn.source = ConvCheckpoint::kPeriodic;
    check(r.touch_check(250271, ConvCheckpoint::kTurnEnd) && turn.source == ConvCheckpoint::kTurnEnd,
          "a turn at a stride becomes a turn checkpoint");
    turn.source = ConvCheckpoint::kTurnEnd;
    check(r.touch_check(250271, ConvCheckpoint::kPeriodic) && turn.source == ConvCheckpoint::kTurnEnd,
          "a stride cannot demote a turn");
    check(r.touch_check(250271, ConvCheckpoint::kRoot) && r.touch_check(250271, ConvCheckpoint::kTurnEnd) &&
          turn.source == ConvCheckpoint::kRoot, "the root keeps priority");
    return failures ? 1 : 0;
}
