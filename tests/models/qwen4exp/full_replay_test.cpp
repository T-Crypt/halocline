// Run the real startup and capture path without a card. An empty weight table stops the first
// pre graph before any kernel launch. Replay of an empty graph set would fail elsewhere.
#include "models/qwen4exp/load/context.hpp"

#include <cstdio>

namespace halo::core {
struct WeightTableFixture {
    static bool check_projections() {
        WeightTable table;
        for (const char* name : {"attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "ssm_alpha.weight",
                                 "ssm_beta.weight", "ssm_conv1d.weight", "ssm_norm.weight", "ssm_dt.bias", "ssm_a"}) {
            table.table_.emplace(std::string("blk.0.") + name, WeightRef{});
        }
        ModelGeometry g;
        float input = 0;
        for (const char* name : {"attn_qkv.weight", "attn_gate.weight", "ssm_out.weight"}) {
            auto& w = table.table_.at(std::string("blk.0.") + name);
            w.ne0 = g.n_embd;
            w.ne1 = g.ssm_conv_channels;
            w.code_bits = 4;
            w.native_type = 23;
            w.native_data = &input;
            w.resident = false;
        }
        std::string err;
        auto refused = [&](const char* reason) {
            err.clear();
            if (!gdn_layer(table, g, 0, {}, &input, nullptr, &table, err) && err.find(reason) == 0) return true;
            std::fprintf(stderr, "expected %s, got %s\n", reason, err.c_str());
            return false;
        };
        // Missing scratch stops native dispatch before its first kernel. A canonical output still needs planes.
        if (!refused("blk.0.attn_qkv.weight: native projection requires matching FP32 input and session scratch"))
            return false;
        auto& out = table.table_.at("blk.0.ssm_out.weight");
        out.native_data = nullptr;
        out.resident = true;
        return refused("blk.0.ssm_out.weight: the planes add up to 0 B");
    }
};
}  // namespace halo::core

namespace {
int stream_tag, graph_tag;
int created, begun, ended, streams_freed, graphs_freed;
bool fail_begin;
}

extern "C" cudaError_t __wrap_cudaStreamCreate(cudaStream_t* stream) {
    ++created;
    *stream = reinterpret_cast<cudaStream_t>(&stream_tag);
    return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode) {
    ++begun;
    return fail_begin ? cudaErrorInvalidValue : cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaStreamEndCapture(cudaStream_t, cudaGraph_t* graph) {
    ++ended;
    *graph = reinterpret_cast<cudaGraph_t>(&graph_tag);
    return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaStreamDestroy(cudaStream_t stream) {
    if (stream == reinterpret_cast<cudaStream_t>(&stream_tag)) ++streams_freed;
    return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaGraphDestroy(cudaGraph_t graph) {
    if (graph == reinterpret_cast<cudaGraph_t>(&graph_tag)) ++graphs_freed;
    return cudaSuccess;
}

int main() {
    if (!halo::core::WeightTableFixture::check_projections()) return 5;
    namespace q = halo::models::qwen4exp;
    q::Options o;
    o.tokens = {42};
    o.expert_cache = 0;
    o.gpu_only_full = true;
    halo::core::ModelGeometry g;
    g.n_layers = g.qsa_interval = 1;
    halo::core::SessionState ss;
    halo::core::QsaState state;
    ss.qsa_states = &state;
    halo::core::Doorbell db;
    ss.db = &db;
    halo::core::WeightTable weights;
    halo::core::ExpertCache cache;
    halo::core::NativeHead head;
    halo::core::ExpertSource* source = nullptr;
    std::vector<std::pair<int32_t, int32_t>> profile;
    std::string err;
    const int64_t vocab = 128;
    float part = 0, logits[vocab]{};
    float* parts = &part;
    void* stream = &ss;
    q::generate::Context c;
    c.o = &o;
    c.err = &err;
    c.g = &g;
    c.K = &g.n_expert_used;
    c.profile = &profile;
    c.wt = &weights;
    c.ss = &ss;
    c.main_cs = &stream;
    c.db = &db;
    c.d_parts = &parts;
    c.native_head = &head;
    c.n_vocab = &vocab;
    c.d_logits = logits;
    c.srcp = &source;
    c.xcache = &cache;

    if (q::generate::token_path(c) != 1 || begun != 1 ||
        err != "session_capture: pre layer 0: blk.0.hc_attn_{norm,down,up,inject}.weight is missing") {
        std::fprintf(stderr, "expected capture before replay, got %d begins: %s\n", begun, err.c_str());
        return 1;
    }
    if (ended != 1 || graphs_freed != 1 || streams_freed != 1) return 2;
    fail_begin = true;
    if (q::generate::token_path(c) != 1 || err != "session_capture: begin failed at layer 0" ||
        begun != 2 || ended != 1 || graphs_freed != 1 || streams_freed != 2) return 3;

    o.no_pool = true;
    for (bool* flag : {&o.no_capture, &o.graph_only, &o.gpu_stages}) {
        *flag = true;
        if (q::generate::token_path(c) != 2 || created != 2) return 4;
        *flag = false;
    }
    return 0;
}
