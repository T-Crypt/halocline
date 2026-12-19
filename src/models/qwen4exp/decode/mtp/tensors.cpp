#include "common.hpp"

namespace halo::core {

using namespace mtp_detail;

const float* MtpDrafter::f32(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "f32") return (const float*) (dense_ + t.off);
    return nullptr;
}
const uint16_t* MtpDrafter::bf16(const char* name) const {
    for (const auto& t : tensors_)
        if (t.name == name && t.kind == "bf16") return t.dev ? (const uint16_t*) t.dev : (const uint16_t*) (dense_ + t.off);
    return nullptr;
}
const void* MtpDrafter::q8(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "q8_0") return dense_ + t.off;
    return nullptr;
}

bool MtpDrafter::parse_index(const FileRange& index, std::vector<Tensor>& out, std::string& err) {
    std::vector<uint8_t> idx_text;
    if (!read_file(index, idx_text)) { err = "mtp: cannot open " + index.path; return false; }
    std::istringstream idx(std::string(idx_text.begin(), idx_text.end()));
    std::string line;
    while (std::getline(idx, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        Tensor t;
        is >> t.name >> t.kind >> t.rows >> t.cols >> t.off >> t.bytes;
        if (!is) { err = "mtp: malformed dense index line: " + line; return false; }
        out.push_back(t);
    }
    return true;
}

bool MtpDrafter::is_hc8_matrix(const Tensor& t) {
    return t.kind == "bf16" && t.name.find("hyper_connection") != std::string::npos &&
           t.name.find("input_mix_weight_") != std::string::npos && (uint64_t) t.rows * (uint64_t) t.cols * 2 == t.bytes;
}

bool MtpDrafter::dense_tensors_ok(const std::vector<Tensor>& tensors, const ModelGeometry& g,
                                  const char*& gate, const char*& up, const char*& down, std::string& err) {
    const int64_t N = g.n_embd, QD = g.n_head * g.head_dim, KV = g.n_head_kv * g.head_dim, FF = g.n_ff;
    auto find = [&](const char* name, int64_t values, const char* what) -> bool {
        for (const Tensor& t : tensors) {
            if (t.name != name) continue;
            if (t.kind != "q8_0") {
                err = std::string("mtp: ") + name + " is " + t.kind + ", not q8_0";
                return false;
            }
            if (t.rows <= 0 || t.cols <= 0 || t.rows * t.cols != values) {
                err = std::string("mtp: ") + name + " has shape " + std::to_string(t.rows) + " x " +
                      std::to_string(t.cols) + ", not the dense drafter's " + what + " (" +
                      std::to_string(values) + " values)";
                return false;
            }
            return true;
        }
        err = std::string("mtp: ") + name + " is missing (q8_0)";
        return false;
    };
    if (!find("fc_embedding.weight", N * N, "fc_embedding")) return false;
    if (!find("fc_hidden.weight", N * N, "fc_hidden")) return false;
    if (!find("self_attn.q_proj.weight", 2 * N * QD, "q_proj")) return false;
    if (!find("self_attn.k_proj.weight", N * KV, "k_proj")) return false;
    if (!find("self_attn.v_proj.weight", N * KV, "v_proj")) return false;
    if (!find("self_attn.o_proj.weight", N * QD, "o_proj")) return false;
    static const char* const sets[2][3] = {
        {"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"},
        {"mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"},
    };
    int set = -1;
    for (int s = 0; s < 2 && set < 0; ++s)
        for (int i = 0; i < 3 && set < 0; ++i)
            for (const Tensor& t : tensors)
                if (t.name == sets[s][i]) { set = s; break; }
    if (set < 0) {
        err = "mtp: the dense drafter needs ffn_gate.weight, ffn_up.weight and ffn_down.weight (q8_0)";
        return false;
    }
    if (!find(sets[set][0], N * FF, "ffn_gate")) return false;
    if (!find(sets[set][1], N * FF, "ffn_up")) return false;
    if (!find(sets[set][2], N * FF, "ffn_down")) return false;
    gate = sets[set][0]; up = sets[set][1]; down = sets[set][2];
    return true;
}

uint64_t MtpDrafter::proxy_bytes(int head_type, int64_t n_cap, int64_t n_embd) {
    return head_type == mtp_detail::GGML_Q8_0 ? halo::kernels::q80_proxy_bytes(n_cap, (int) n_embd)
                                              : halo::kernels::q5k_proxy_bytes(n_cap);
}

bool MtpDrafter::plan_bytes(const MtpFiles& files, const ModelGeometry& g, uint64_t& out, std::string& err) {
    const bool dense_pack = g.n_expert == 0;
    std::vector<Tensor> tensors;
    if (dense_pack || halo::kernels::hc8_only()) {
        if (files.dense.empty()) { err = "mtp: the dense section is missing"; return false; }
        if (!parse_index(files.index, tensors, err)) return false;
    }
    if (dense_pack) {
        const char *gate = nullptr, *up = nullptr, *down = nullptr;
        if (!dense_tensors_ok(tensors, g, gate, up, down, err)) return false;
    }
    uint64_t dense = files.dense.size();
    if (halo::kernels::hc8_only()) {   // the dense blob without the matrices that are held as 8-bit copies only
        uint64_t kept = 0;
        for (const Tensor& t : tensors) {
            if (is_hc8_matrix(t)) continue;
            kept = ((kept + 255) & ~(uint64_t) 255) + t.bytes;
        }
        dense = kept;
    }
    out = dense + (uint64_t) g.n_expert * mtp_blob_bytes(g);
    return true;
}

}
