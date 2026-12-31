#include "halo/models/qwen4exp/decode/session.hpp"
#include "halo/models/qwen4exp/prefill/prefill.hpp"
#include "layout.hpp"
#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <iterator>

int main(int argc, char** argv) {
    using halo::prefill::Prefill;
    namespace layout = halo::prefill::detail;
    namespace kernels = halo::kernels;
    if (argc != 2) return 1;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices != 1) return 77;
    cudaDeviceProp props{};
    if (cudaGetDeviceProperties(&props, 0) != cudaSuccess || props.major != 8 || props.minor != 9) return 1;
    halo::core::ModelGeometry g;
    std::ifstream in(argv[1]);
    std::string text(std::istreambuf_iterator<char>(in), {}), error;
    if (!kernels::cpu::expert_layout_load_text(text, g.n_layers, g.n_expert, error, g.n_embd, g.n_ff)) {
        std::cerr << error << '\n';
        return 1;
    }
    layout::set_dims(g);
    const auto& plan = layout::mmq_plan();
    auto s = kernels::qsa_real_shapes();
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    const auto selection = kernels::qsa_selection_width(kernels::kTopkMaxCells, s);
    if (!plan.any || plan.fallback || g.n_layers != 48 || g.n_expert != 512 || s.page_size != 4) return 1;
    std::cout << "context streamed prefix chunk ring fused gdn qsa moe hc used budget\n";
    for (int context : {32768, 262144}) {
        halo::core::QsaState state;
        halo::core::SessionState session;
        state.max_cells = context;
        state.n_pages = context / s.page_size;
        state.kv_int8 = true;
        session.qsa_states = &state;
        for (int mode : {0, 1}) {
            state.kv_mode = mode;
            for (int prefix : {0, 4095, 4096, 4097, 24577, 66633, context - 1}) {
                if (prefix > context || (!mode && prefix != 0)) continue;
                for (int t = 256; t <= 32768; t += 256) {
                    uint64_t used = 0, cap = 0;
                    const auto budget = Prefill::bytes_needed(g, session, t PREFIX_ARG);
                    if (!Prefill::layout_fits(g, session, t, true, &used, &cap PREFIX_ARG) ||
                        used != cap || budget - used != (8u << 20)) return 1;
                    const bool fused = layout::fused_layout(t, true);
                    const auto qsa = layout::qsa_set_bytes(t, selection, context / s.idx_block + 2, 256, 32, s);
                    std::cout << context << ' ' << mode << ' ' << prefix << ' ' << t << ' ' << Prefill::ring_slots_for(t)
                              << ' ' << fused << ' ' << layout::gdn_set_bytes(t) << ' ' << qsa << ' '
                              << layout::moe_set_bytes(t, g.n_expert, fused) << ' ' << layout::hc_set_bytes(t)
                              << ' ' << used << ' ' << budget << '\n';
                }
            }
        }
        session.qsa_states = nullptr;
    }
}
