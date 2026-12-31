// tests/models/mistral5/prefill_batch_test.cpp - real Mistral session prefill batches at the model's
// maximum aggregate row count, including continuation across a split pass.
#include "halo/model/adapter.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace halo::models::mistral5 {
std::unique_ptr<halo::model::ModelAdapter> make_adapter();
}

namespace {
using halo::model::DecodeRequest;
using halo::model::ModelSession;
using halo::model::PrefillRequest;

int fail(const char* what, const std::string& detail = {}) {
    std::printf("FAIL: %s%s%s\n", what, detail.empty() ? "" : ": ", detail.c_str());
    return 1;
}

// Both slots decode a comma. Their prefixes, not that last token, must select different continuations.
constexpr int32_t kRed = 6309, kBlue = 18677, kComma = 1044;

std::vector<int32_t> prompt_tokens(size_t n, int32_t color) {
    std::vector<int32_t> ids(n);
    for (size_t i = 0; i < n - 64; ++i) ids[i] = 1000 + (int32_t) ((i * 7919) % 30000);
    for (size_t i = n - 64; i < n; i += 2) {
        ids[i] = color;
        ids[i + 1] = kComma;
    }
    return ids;
}

bool next_pick(ModelSession& s, const std::vector<int32_t>& tokens, int64_t pos, int32_t& out) {
    DecodeRequest d;
    d.tokens = &tokens[(size_t) pos];
    d.n_tokens = 1;
    d.pos = pos;
    d.next_token = &out;
    const auto r = s.decode_window(d);
    if (!r.ok()) {
        fail("decode after prefill", r.message);
        return false;
    }
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    const char* pack = argc >= 2 ? argv[1] : std::getenv("HALO_MISTRAL5_PACK");
    int devices = 0;
    if (!pack || !*pack || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Mistral pack or GPU\n");
        return 77;
    }
    const auto adapter = halo::models::mistral5::make_adapter();
    halo::model::LoadRequest load;
    load.paths = {pack};
    load.max_context = 18432;
    load.sessions = 2;
    load.spec = 0;
    load.draft = false;
    load.adapt_swaps = 0;
    load.kv = "fp8";
    load.kv_resident = 5120;
    load.prefill_given = true;
    load.prefill_auto = false;
    load.prefill_chunk = 16384;
    std::unique_ptr<halo::model::LoadedModel> model;
    std::unique_ptr<ModelSession> s0, s1;
    const auto loaded = adapter->load(load, model);
    if (!loaded.ok() || !model || !model->make_session(s0).ok() || !model->make_session(s1).ok() ||
        !s0->prepare().ok() || !s1->prepare().ok()) {
        return fail("load or prepare real Mistral sessions", loaded.message);
    }
    if (s0->prefill_batch_rows() != 16384) return fail("planned 16,384-row prompt budget");
    ModelSession* sessions[] = {s0.get(), s1.get()};

    constexpr int64_t kSingleRows = 16384;
    const int64_t single_each = kSingleRows / 2;
    std::vector<int32_t> single[2] = {prompt_tokens((size_t) single_each + 1, kRed),
                                      prompt_tokens((size_t) single_each + 1, kBlue)};
    int32_t ref[2]{}, got[2]{};
    {
        for (int i = 0; i < 2; ++i) {
            PrefillRequest r;
            r.tokens = single[i].data();
            r.n_tokens = (int) single_each;
            r.total_tokens = (int) single_each;
            if (!sessions[i]->prefill_chunk(r).ok()) return fail("single-session reference prefill");
            sessions[i]->end_prompt();
            if (!next_pick(*sessions[i], single[i], single_each, ref[i])) return 1;
        }
        if (ref[0] != kRed || ref[1] != kBlue) return fail("unexpected single-pass reference continuations");
        PrefillRequest reads[2];
        for (int i = 0; i < 2; ++i) {
            reads[i].tokens = single[i].data();
            reads[i].n_tokens = (int) single_each;
            reads[i].total_tokens = (int) single_each;
        }
        if (!sessions[0]->prefill_batch(sessions, reads, 2).ok()) return fail("single 16,384-row prefill batch");
        for (int i = 0; i < 2; ++i) {
            sessions[i]->end_prompt();
            if (!next_pick(*sessions[i], single[i], single_each, got[i])) return 1;
            std::printf("single slot %d: reference %d, batch %d\n", i, ref[i], got[i]);
            if (got[i] != ref[i]) return fail("16,384-row batch differs from individual prefill");
        }
    }

    constexpr int64_t kSplitRows = 32768;
    const int64_t split_each = kSplitRows / 2;
    const int64_t half = split_each / 2;
    std::vector<int32_t> split[2] = {prompt_tokens((size_t) split_each + 1, kBlue),
                                     prompt_tokens((size_t) split_each + 1, kRed)};
    for (int i = 0; i < 2; ++i) {
        PrefillRequest r;
        r.tokens = split[i].data();
        r.n_tokens = (int) split_each;
        r.total_tokens = (int) split_each;
        if (!sessions[i]->prefill_chunk(r).ok()) return fail("split reference prefill");
        sessions[i]->end_prompt();
        if (!next_pick(*sessions[i], split[i], split_each, ref[i])) return 1;
    }
    if (ref[0] != kBlue || ref[1] != kRed) return fail("unexpected split reference continuations");
    for (int pass = 0; pass < 2; ++pass) {
        PrefillRequest reads[2];
        for (int i = 0; i < 2; ++i) {
            reads[i].tokens = split[i].data() + (size_t) (pass * half);
            reads[i].n_tokens = (int) half;
            reads[i].pos = pass * half;
            reads[i].total_tokens = (int) (split_each - pass * half);
            reads[i].more = pass == 0;
        }
        const auto rr = sessions[0]->prefill_batch(sessions, reads, 2);
        if (!rr.ok()) return fail("split 16,384-row prefill batch", rr.message);
    }
    for (int i = 0; i < 2; ++i) {
        sessions[i]->end_prompt();
        if (!next_pick(*sessions[i], split[i], split_each, got[i])) return 1;
        std::printf("split slot %d: reference %d, batch %d\n", i, ref[i], got[i]);
        if (got[i] != ref[i]) return fail("split batch differs from individual prefill");
    }
    std::printf("PASS: Mistral real prefill batch (single and split 16,384-row passes)\n");
    return 0;
}
