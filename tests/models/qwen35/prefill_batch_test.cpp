// tests/models/qwen35/prefill_batch_test.cpp - real dense-Qwen session prefill batches.
#include "halo/core/model_file.hpp"
#include "halo/model/adapter.hpp"
#include "models/qwen35/adapter.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace {
using halo::model::DecodeRequest;
using halo::model::ModelSession;
using halo::model::PrefillRequest;

int fail(const char* what, const std::string& detail = {}) {
    std::printf("FAIL: %s%s%s\n", what, detail.empty() ? "" : ": ", detail.c_str());
    return 1;
}

std::vector<int32_t> prompt_tokens(size_t n) {
    std::vector<int32_t> ids(n);
    for (size_t i = 0; i < n; ++i) ids[i] = 1000 + (int32_t) ((i * 7919) % 30000);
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
    const char* pack = argc >= 2 ? argv[1] : std::getenv("HALO_QWEN35_PACK");
    int devices = 0;
    if (!pack || !*pack || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no dense-Qwen pack or GPU\n");
        return 77;
    }
    halo::core::ModelFile file;
    std::string err;
    if (!file.open(pack, err) || !file.load_meta(err) || !file.register_gguf_view(err))
        return fail("open dense-Qwen pack", err);
    const auto adapter = halo::models::qwen35::make_adapter();
    halo::model::LoadRequest load;
    load.paths = {pack};
    load.max_context = 8192;
    load.sessions = 2;
    load.spec = 0;
    load.draft = false;
    std::unique_ptr<halo::model::LoadedModel> model;
    std::unique_ptr<ModelSession> s0, s1;
    const auto loaded = adapter->load(load, model);
    if (!loaded.ok() || !model || !model->make_session(s0).ok() || !model->make_session(s1).ok() ||
        !s0->prepare().ok() || !s1->prepare().ok()) {
        return fail("load or prepare real dense-Qwen sessions", loaded.message);
    }
    if (s0->prefill_batch_rows() != 4096) return fail("dense-Qwen planned 4,096-row prompt budget");
    ModelSession* sessions[] = {s0.get(), s1.get()};

    constexpr int64_t kRows = 4096;
    const int64_t each = kRows / 2;
    std::vector<int32_t> words[2] = {prompt_tokens((size_t) each + 1), prompt_tokens((size_t) each + 1)};
    int32_t ref[2]{}, got[2]{};
    for (int i = 0; i < 2; ++i) {
        PrefillRequest r;
        r.tokens = words[i].data();
        r.n_tokens = (int) each;
        r.total_tokens = (int) each;
        if (!sessions[i]->prefill_chunk(r).ok()) return fail("dense-Qwen reference prefill");
        sessions[i]->end_prompt();
        if (!next_pick(*sessions[i], words[i], each, ref[i])) return 1;
    }
    PrefillRequest reads[2];
    for (int i = 0; i < 2; ++i) {
        reads[i].tokens = words[i].data();
        reads[i].n_tokens = (int) each;
        reads[i].total_tokens = (int) each;
    }
    const auto rr = sessions[0]->prefill_batch(sessions, reads, 2);
    if (!rr.ok()) return fail("dense-Qwen 4,096-row prefill batch", rr.message);
    for (int i = 0; i < 2; ++i) {
        sessions[i]->end_prompt();
        if (!next_pick(*sessions[i], words[i], each, got[i])) return 1;
        if (got[i] != ref[i]) return fail("dense-Qwen batch matches individual prefill");
    }
    std::printf("PASS: dense-Qwen real prefill batch\n");
    return 0;
}
