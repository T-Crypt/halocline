#include "program/serve/session_engine.cpp"

#include <iostream>

using namespace halo::program::serve;
using namespace halo::model;

namespace {

enum class Stage { Pass, Read, Verify };

struct Session final : ModelSession {
    Stage fault = Stage::Pass;
    int target = 0;
    Status status = Status::RamLimit;
    int closed = 0;
    int reads = 0;
    int verified = 0;

    Result result(Stage stage) const {
        if (fault != stage) return {};
        return {status, "fixture pressure", target};
    }

    Result set_logit_bias(const float*) override { return {}; }
    int prefill_batch_rows() const override { return 32; }
    int batch_rows() const override { return 8; }

    Result prefill_chunk(const PrefillRequest&) override {
        ++reads;
        return result(Stage::Read);
    }

    Result prefill_batch(ModelSession* const*, const PrefillRequest*, int) override {
        ++reads;
        return result(Stage::Read);
    }

    Result decode_window(const DecodeRequest& r) override {
        ++verified;
        auto v = result(Stage::Verify);
        if (v.ok()) *r.next_token = 3;
        return v;
    }

    Result decode_batch(ModelSession* const* ss, const DecodeRequest* rq, int n) override {
        if (auto v = result(Stage::Verify); !v.ok()) return v;
        return ModelSession::decode_batch(ss, rq, n);
    }

    void end_prompt() override { ++closed; }
};

struct Model final : LoadedModel {
    ModelDesc d;
    std::vector<Session*> sessions;

    Model() {
        d.n_vocab = 16;
        d.prefill_first = true;
    }

    const ModelDesc& desc() const override { return d; }

    Result make_session(std::unique_ptr<ModelSession>& s) override {
        auto session = std::make_unique<Session>();
        sessions.push_back(session.get());
        s = std::move(session);
        return {};
    }
};

}  // namespace

int main() {
    int errors = 0;
    auto check = [&](bool ok, const char* tag) {
        if (!ok) {
            std::cerr << "FAIL: " << tag << '\n';
            ++errors;
        }
    };

    for (int kind : {0, 1, 2, 3, 4, 5, 6, 7, 8}) {
        halo::program::CommonOptions o;
        o.batch = 3;
        o.max_context = 512;
        o.grammar = false;
        o.prompt_cache = 0;
        o.short_read = 0;
        o.suffix_draft = 0;

        halo::core::ModelFile file;
        std::string err;
        Model m;
        SessionRuntime rt(o, file, err, m, {});
        if (rt.init_before_input()) return 3;

        Session& lead = *m.sessions[0];
        auto send = [&](std::string text) {
            rt.in_lines.push_back({0, std::move(text)});
            return rt.dispatch();
        };

        std::cout << "CASE " << kind << '\n';

        if (kind >= 6) {
            auto& current = *m.sessions[1];
            current.fault = kind == 6 ? Stage::Read : Stage::Verify;
            if (kind == 8) current.status = Status::Error;

            const auto result = send("SGEN 1 1 1,2,3,4,5,1");
            const auto expected = kind == 8 ? Flow::error : Flow::next;
            const char* tag = kind == 6 ? "inline prompt refusal"
                              : kind == 7 ? "inline decode refusal"
                                          : "inline fatal";
            check(result == expected, tag);

            if (kind != 8 && result == Flow::next) {
                check(current.closed == 1 && !rt.bs[1].cached && rt.solo_out == nullptr &&
                          &rt.session() == m.sessions[0],
                      "inline release");
                current.fault = Stage::Pass;
                check(send("SGEN 1 1 1,2,3,4,5,1") == Flow::next, "next inline request");
            }
            continue;
        }

        for (int i = 0; i < 3; ++i) {
            auto& s = rt.bs[i];
            s.active = true;
            s.ids = {1, 2, 3, 4};
            s.read_at = (kind <= 3 && i < 2) ? 0 : -1;
            s.x = 2;
            s.p = 4;
            s.max_new = 1;
            s.t0 = Clock::now();
        }

        lead.fault = kind <= 3 ? Stage::Read : Stage::Verify;
        lead.target = 1;
        if (kind == 1 || kind == 5) lead.status = Status::Error;
        if (kind == 2) lead.target = 9;
        if (kind == 3) {
            rt.bs[1].active = false;
            lead.target = 0;
        }

        const bool fatal = kind == 1 || kind == 2 || kind == 5;
        const auto flow = rt.dispatch();
        const char* tag = kind == 0 ? "packed prompt refusal"
                          : kind == 3 ? "single reader refusal"
                          : kind == 4 ? "decode group refusal"
                                      : "fatal and malformed results stay fatal";
        check(flow == (fatal ? Flow::error : Flow::next), tag);
        if (fatal || flow != Flow::next) continue;

        auto& slot = rt.bs[static_cast<size_t>(lead.target)];
        check(!slot.active && !slot.cached && slot.ids.empty(), "discard only refused slot");

        if (kind <= 3) {
            check(m.sessions[lead.target]->closed == 1 && m.sessions[2]->verified == 1,
                  "healthy decoder ran and prompt ended");
            if (kind == 0) check(rt.bs[0].read_at == 0, "other prompt did not advance");
        } else {
            check(rt.bs[0].active && rt.bs[2].active && rt.bs[0].produced == 0,
                  "no uninitialized output committed");
        }

        lead.fault = Stage::Pass;
        for (int i = 0; i < 3 && rt.batch_on(); ++i) {
            check(rt.dispatch() == Flow::next, "resume peers");
        }
        check(!rt.batch_on(), "healthy peers finish");

        check(send("BGEN 1 1 1,2,3,4,5,1") == Flow::next && rt.batch_on(), "next request stages");
        if (rt.batch_on()) {
            check(rt.dispatch() == Flow::next && !rt.batch_on(), "slot reuse");
        }
    }

    std::cout << "TOTAL " << errors << '\n';
    return errors ? 1 : 0;
}
