// Drive the private serving loop without a GPU or a second implementation of the scheduler.
#include "program/serve/session_engine.cpp"

namespace {
using namespace halo::model;
using namespace halo::program::serve;

int failures = 0;
void check(bool ok, const char* name) {
    if (!ok) {
        std::printf("FAIL %s\n", name);
        ++failures;
    }
}

struct Session final : ModelSession {
    int rows = 8, states = 3, pending = 0, calls = 0;
    bool enabled = true, reject = false;
    float confidence = 1;

    int max_window() const override { return 4; }
    bool batch_cumulative_drafts() const override { return true; }
    int batch_rows() const override { return rows; }
    int batch_state_slots() const override { return states; }
    void set_mtp_enabled(bool on) override { enabled = on; }
    Result prefill_chunk(const PrefillRequest&) override { return {}; }
    Result decode_window(const DecodeRequest& r) override {
        if (r.row_tokens) std::fill_n(r.row_tokens, r.n_tokens, 7);
        if (r.next_token) *r.next_token = 7;
        return {};
    }
    Result decode_batch(ModelSession* const* peers, const DecodeRequest* req, int n) override {
        int total = 0, saved = 0;
        for (int i = 0; i < n; ++i) {
            total += req[i].n_tokens;
            if (req[i].n_tokens > 1) saved += req[i].n_tokens;
        }
        check(total <= rows && (!states || saved <= states), "verify budget");
        return ModelSession::decode_batch(peers, req, n);
    }
    Result draft_begin(int32_t, int64_t, int n) override {
        check(enabled && pending == 0 && n > 0, "valid draft start");
        pending = n;
        ++calls;
        return {};
    }
    Result draft_end(int32_t* ids, float* chance, int cap, int& n) override {
        check(pending > 0 && pending <= cap, "one read per draft start");
        n = std::exchange(pending, 0);
        std::fill_n(ids, n, reject ? 6 : 7);
        std::fill_n(chance, n, confidence);
        return {};
    }
};

struct Model final : LoadedModel {
    ModelDesc d;
    std::vector<Session*> sessions;
    const ModelDesc& desc() const override { return d; }
    Result make_session(std::unique_ptr<ModelSession>& out) override {
        auto s = std::make_unique<Session>();
        sessions.push_back(s.get());
        out = std::move(s);
        return {};
    }
    int calls() const {
        int n = 0;
        for (auto s : sessions) n += s->calls;
        return n;
    }
};

struct Pair {
    halo::program::CommonOptions options;
    halo::core::ModelFile file;
    std::string err;
    Model model;
    SessionRuntime rt;

    Pair() : rt(options, file, err, model, {}) {
        options.batch = 3;
        options.max_context = 512;
        options.suffix_draft = 0;
        model.d.n_vocab = 16;
        check(rt.init_before_input() == 0, "session setup");
        start(0);
        start(2);
    }
    void start(int slot) {
        auto& s = rt.bs[slot];
        s = Runtime::BSlot{};
        s.active = true;
        s.x = 7;
        s.max_new = 256;
        s.t0 = Clock::now();
    }
    int step() {
        check(rt.next_batch_window(), "decode round");
        return rt.bs[0].n_dr + rt.bs[2].n_dr;
    }
};
}  // namespace

int main() {
    {
        Pair p;
        bool reserved = true;
        for (int i = 0; i < 6; ++i) reserved &= p.step() == 2 && p.model.calls() == i + 1;
        check(reserved, "reserve one three-row window before drafting");
        for (int b : {0, 2}) {
            const auto& s = p.rt.bs[b];
            check(p.model.sessions[b]->calls == 3 && s.drafts_accepted > 0 && s.drafts_accepted == s.drafts_offered,
                  "both nonadjacent decoders use the budget");
        }
        const int calls = p.model.calls();
        p.start(1);
        check(p.step() == 0 && p.rt.bs[1].n_dr == 0 && p.model.calls() == calls, "third decoder suppresses all drafts");
        p.rt.bs[0].active = p.rt.bs[1].active = false;
        check(p.step() == 2, "solo drafting resumes");
    }
    for (bool reject : {true, false}) {
        Pair p;
        for (auto s : p.model.sessions) {
            s->reject = reject;
            s->confidence = reject ? 1 : 0;
        }
        for (int i = 0; i < 10; ++i) p.step();
        check(p.model.calls() == 2, reject ? "pause after rejected drafts" : "pause after unused drafts");
        for (int i = 0; i < 16; ++i) p.step();
        check(p.model.calls() == 4, "retry both decoders after the pause");
        p.start(0);
        check(p.step() == 2, "a new request does not inherit a pause");
    }
    for (int limit : {0, 1, 2, 3, 4}) {
        Pair p;
        for (auto s : p.model.sessions) {
            if (limit == 0) s->rows = 3;
            if (limit == 1) s->states = 2;
        }
        if (limit == 2) p.options.mtp_max_t = 2;
        if (limit == 3) p.options.max_context = 4;
        if (limit == 4) p.rt.bs[0].max_new = p.rt.bs[2].max_new = 3;
        check(p.step() == 1, "respect row, state, MTP, context and output limits at draft start");
    }
    {
        Pair p;
        p.options.mtp_max_t = 1;
        check(p.step() == 0 && p.model.calls() == 0, "disabled MTP");
        p.options.mtp_max_t = 0;
        for (auto s : p.model.sessions) s->rows = 2;
        check(p.step() == 0 && p.model.calls() == 0, "a full batch never splits for drafts");
    }
    std::printf("paired_draft_test: %d failures\n", failures);
    return failures != 0;
}
