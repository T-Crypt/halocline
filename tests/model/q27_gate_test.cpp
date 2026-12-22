// tests/model/q27_gate_test.cpp - a normal build refuses the Qwen4-27B shape by name; HALO_Q27_GATE_BUILD=ON
// accepts it for the card gate.  CPU only: metadata only, no model, no GPU.
#include "models/qwen4exp/meta.hpp"
#include "../core/gguf_fixture.hpp"

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

int main() {
    using namespace fixture;
    const auto dir = std::filesystem::temp_directory_path() / "halo_q27_gate_test";
    std::filesystem::create_directories(dir);
    std::vector<Kv> kv = {str("general.architecture", "qwen4exp"),
                          u32("qwen4exp.block_count", 64), u32("qwen4exp.embedding_length", 5120),
                          u32("qwen4exp.feed_forward_length", 17408),
                          u32("qwen4exp.attention.head_count", 24), u32("qwen4exp.attention.head_count_kv", 4),
                          u32("qwen4exp.attention.key_length", 256),
                          u32("qwen4exp.attention.indexer.head_count", 4),
                          u32("qwen4exp.attention.indexer.key_length", 128),
                          u32("qwen4exp.attention.indexer.top_k", 2048),
                          u32("qwen4exp.full_attention_interval", 4),
                          u32("qwen4exp.ssm.state_size", 128), u32("qwen4exp.ssm.group_count", 16),
                          u32("qwen4exp.ssm.time_step_rank", 48), u32("qwen4exp.ssm.conv_kernel", 4),
                          u32("qwen4exp.ssm.inner_size", 6144),
                          u32("qwen4exp.hyper_connection.count", 4), u32("qwen4exp.hyper_connection.low_rank", 640)};
    write(dir / "q27.gguf", kv, {});
    const halo::GgufFile f((dir / "q27.gguf").string());
    const std::string e = halo::models::qwen4exp::validate_meta(f);
#ifdef HALO_Q27_GATE_BUILD
    const bool ok = e.empty();
    if (!ok) std::printf("q27_gate_test: accepted build refused: %s\n", e.c_str());
#else
    const bool ok = e.find("Qwen4-27B shape, whose kernels are not finished yet") != std::string::npos;
    if (!ok) std::printf("q27_gate_test: normal build did not refuse by name: '%s'\n", e.c_str());
#endif
    std::filesystem::remove_all(dir);
    if (ok) std::puts("q27_gate_test: passed");
    return ok ? 0 : 1;
}
