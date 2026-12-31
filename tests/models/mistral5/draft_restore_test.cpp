#include "halo/core/diag.hpp"
#include "halo/model/adapter.hpp"
#include "halo/model/flags.hpp"
#include "halo/models/mistral5/options.hpp"
#include "halo/program/options.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

namespace halo::models::mistral5 {
std::unique_ptr<halo::model::ModelAdapter> make_adapter();
}

namespace {
bool success(const halo::model::Result& result) {
    if (!result.ok()) std::printf("FAIL: %s\n", result.message.c_str());
    return result.ok();
}

bool check_restore(const halo::model::ModelSession& session, const char* step, bool expected) {
    const float ms = session.last_restore_ms();
    const bool ok = std::isfinite(ms) && (expected ? ms > 0 : ms == 0);
    std::printf("%s: %s restore %s\n", step, expected ? "expect" : "no", ok ? "PASS" : "FAIL");
    return ok;
}
}  // namespace

int main(int argc, char** argv) {
    const auto adapter = halo::models::mistral5::make_adapter();
    char option[] = "--draft-log", path[] = "windows.log";
    char* args[] = {option, path};
    int index = 0, code = 0;
    halo::model::FlagArgs cursor(2, args, index);
    const auto options = adapter->make_options();
    if (!adapter->parse_flag(option, cursor, *options, code) || code != 0 || index != 1 ||
        halo::core::diagnostics().draft_log != path) {
        std::printf("FAIL: Mistral did not consume --draft-log FILE\n");
        return 1;
    }
    char kv_res_arg[] = "--kv-resident", kv_num[] = "5120";
    char* kv_args[] = {kv_res_arg, kv_num};
    int kv_index = 0;
    halo::model::FlagArgs kv_cursor(2, kv_args, kv_index);
    const auto kv_options = adapter->make_options();
    if (!adapter->parse_flag(kv_res_arg, kv_cursor, *kv_options, code) || code != 0 || kv_index != 1 ||
        kv_options->kv_resident != 5120) {
        std::printf("FAIL: Mistral did not consume --kv-resident N\n");
        return 1;
    }
    if (argc == 2 && std::string(argv[1]) == "--flags") return 0;
    const char* pack = argc >= 2 ? argv[1] : std::getenv("HALO_MISTRAL5_PACK");
    if (!pack || !*pack) {
        std::printf("skip: pass a Mistral MTP pack or set HALO_MISTRAL5_PACK\n");
        return 77;
    }
    halo::model::LoadRequest load;
    load.paths = {pack};
    load.max_context = 8192;
    load.sessions = 2;
    load.adapt_swaps = 0;
    load.spec = 4;
    load.draft = true;
    if (argc == 3) load.draft_vocab = argv[2];
    std::unique_ptr<halo::model::LoadedModel> model;
    std::unique_ptr<halo::model::ModelSession> session;
    std::unique_ptr<halo::model::ModelSession> peer;
    if (!success(adapter->load(load, model)) || !success(model->make_session(session)) ||
        !success(model->make_session(peer)) || !success(session->prepare()) || !success(peer->prepare())) return 1;
    if (session->max_window() != 4) {
        std::printf("FAIL: expected an active four-row drafter\n");
        return 1;
    }

    // Keep only the first row of each four-row window. Change which call consumes the pending state.
    const int32_t tokens[] = {451, 8923, 17, 3401};
    int32_t picks[4]{};
    halo::model::DecodeRequest request;
    request.tokens = tokens;
    request.n_tokens = 4;
    request.row_tokens = picks;
    if (!success(session->decode_window(request)) || !check_restore(*session, "initial", false)) return 1;
    request.pos = 1;
    if (!success(session->decode_window(request)) || !check_restore(*session, "decode", true)) return 1;
    int32_t draft[3]{};
    float confidence[3]{};
    int drawn = 0;
    if (!success(session->draft_begin(picks[0], 2, 3)) ||
        !success(session->draft_end(draft, confidence, 3, drawn)) ||
        !check_restore(*session, "draft", true)) return 1;
    if (drawn != 3) return 1;
    std::vector<int32_t> vocab;
    if (!load.draft_vocab.empty()) {
        std::ifstream f(load.draft_vocab, std::ios::binary);
        int32_t id;
        while (f.read(reinterpret_cast<char*>(&id), sizeof(id))) vocab.push_back(id);
        if (vocab.empty()) return 1;
    }
    for (int i = 0; i < drawn; ++i) {
        if (draft[i] < 0 || !std::isfinite(confidence[i])) return 1;
        if (!vocab.empty() && !std::binary_search(vocab.begin(), vocab.end(), draft[i])) return 1;
        std::printf("draft %d id=%d confidence=%a\n", i, draft[i], (double) confidence[i]);
    }
    request.pos = 2;
    if (!success(session->decode_window(request)) || !check_restore(*session, "already settled", false)) return 1;
    request.pos += request.n_tokens;
    if (!success(session->decode_window(request)) || !check_restore(*session, "full acceptance", false)) return 1;

    halo::model::ModelSession* sessions[] = {session.get(), peer.get()};
    std::vector<int32_t> words[2] = {std::vector<int32_t>(129), std::vector<int32_t>(97)};
    halo::model::PrefillRequest reads[2];
    auto next_pick = [&](int i, int32_t& result) {
        halo::model::DecodeRequest d;
        d.tokens = &words[i].back();
        d.pos = reads[i].n_tokens;
        d.n_tokens = 1;
        d.next_token = &result;
        return success(sessions[i]->decode_window(d));
    };
    int32_t expected[2];
    for (int i = 0; i < 2; ++i) {
        for (size_t j = 0; j < words[i].size(); ++j) words[i][j] = tokens[(j + i) % 4] + i;
        reads[i].tokens = words[i].data();
        reads[i].n_tokens = reads[i].total_tokens = (int) words[i].size() - 1;
        if (!success(sessions[i]->prefill_chunk(reads[i]))) return 1;
        sessions[i]->end_prompt();
        if (!next_pick(i, expected[i])) return 1;
    }
    halo::model::ModelSession* duplicate[] = {session.get(), session.get()};
    if (session->prefill_batch(duplicate, reads, 2).ok()) return 1;
    if (!success(session->prefill_batch(sessions, reads, 2))) return 1;
    session->end_prompt();
    for (int i = 1; i >= 0; --i) {
        int32_t pick;
        if (!next_pick(i, pick) || pick != expected[i]) {
            std::printf("FAIL: packed prompt changed slot %d's greedy pick\n", i);
            return 1;
        }
    }
    halo::model::DecodeRequest batch[2]{};
    batch[0].tokens = tokens;
    batch[1].tokens = tokens + 1;
    batch[0].n_tokens = batch[1].n_tokens = 1;
    if (!success(session->decode_batch(sessions, batch, 2))) return 1;
    batch[0].pos = batch[1].pos = 1;
    batch[0].n_tokens = 3;
    batch[1].n_tokens = 2;
    if (session->decode_batch(sessions, batch, 2).ok()) {
        std::printf("FAIL: accepted a batch wider than the shared state slots\n");
        return 1;
    }
    batch[0].n_tokens = batch[1].n_tokens = 1;
    if (!success(session->decode_batch(sessions, batch, 2))) return 1;
    batch[0].pos = batch[1].pos = 2;
    if (!success(session->decode_batch(sessions, batch, 2))) return 1;
    bool ok = check_restore(*session, "retry after rejected batch", false);

    std::vector<float> reference(262144), actual(reference.size());
    request.pos = 0;
    auto after_first_row = [&](bool interleave, float* logits) {
        if (!success(session->decode_window(request))) return false;
        auto other = request;
        other.tokens = tokens + 1;
        other.n_tokens = 3;
        if (interleave && !success(peer->decode_window(other))) return false;
        auto next = request;
        next.pos = 1;
        next.n_tokens = 1;
        next.logits = logits;
        return success(session->decode_window(next));
    };
    if (!after_first_row(false, reference.data()) || !after_first_row(true, actual.data())) return 1;
    if (actual != reference) {
        std::printf("FAIL: another session overwrote pending verification state\n");
        ok = false;
    }
    batch[0].pos = batch[1].pos = 0;
    batch[0].n_tokens = batch[1].n_tokens = 2;
    batch[1].logits = reference.data();
    if (!success(session->decode_batch(sessions, batch, 2))) return 1;
    session.reset();
    if (!success(peer->copy_logits(1, actual.data())) || actual != reference) {
        std::printf("FAIL: peer logits did not survive lead destruction\n");
        ok = false;
    }
    if (!ok) return 1;
    std::printf("PASS: batch admission, independent rollback and logits lifetime\n");
    return 0;
}
