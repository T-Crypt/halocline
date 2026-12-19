// prefill_layout_test - the prompt path's buffer layout against its sizing, without allocating device memory.
// `Prefill::bytes_needed` counts every buffer `init` carves, and the attention half's, the MoE half's and the
// hyper-connection rows' scratch share one region sized as the largest of them; `Prefill::layout_fits` carves the
// same sequence over a region of exactly that count and fails when a buffer or an aliased set overruns it.  Swept over
// chunk sizes around every threshold (the FP4 minimum, the streamed walk, the largest chunk), with and without an
// expert source, a resident and a streamed KV, and the ring depths.  The expert layout is process-wide, so the layout
// is the argument: nvfp4 (every layer NVFP4 with a tail: the FP4 path), mixed (NVFP4 and K-quant layers),
// kquant (Q4_K / Q5_1), q2 (no native layout) and a3b (native IQ4_XS). Needs CUDA for the MMQ plan (exit 77 without).
#include "models/qwen4exp/meta.hpp"
#include "halo/models/qwen4exp/decode/layout.hpp"
#include "halo/models/qwen4exp/decode/session.hpp"
#include "halo/kernels/cpu/expert_layout.hpp"
#include "halo/models/qwen4exp/geometry.hpp"
#include "halo/kernels/cpu/native_expert.hpp"
#include "halo/models/qwen4exp/prefill/prefill.hpp"
#include "halo/models/qwen4exp/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace {
namespace cpu = halo::kernels::cpu;
using halo::prefill::Prefill;

constexpr int kNvfp4 = 40, kQ4K = 12, kQ51 = 7, kIq4Xs = 23;

bool load_layout(const std::string& mode, const halo::core::ModelGeometry& g, std::string& err) {
    if (mode == "q2") return true;   // no layout: the IQ and Q2_0 packs'
    std::ostringstream t;
    t << "# experts v6: test\n";
    uint64_t off = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        int gt = kNvfp4, dt = kNvfp4;
        if (mode == "a3b") gt = dt = kIq4Xs;
        if (mode == "kquant") { gt = kQ4K; dt = kQ51; }
        if (mode == "mixed" && l % 2 == 1) { gt = kQ4K; dt = kQ51; }
        cpu::NativeFmt f;
        if (!cpu::native_fmt(gt, dt, g.n_embd, g.n_ff, f, err)) return false;
        t << l << ' ' << gt << ' ' << dt << ' ' << off << ' ' << f.bytes << '\n';
        off += f.bytes * g.n_expert;
    }
    return cpu::expert_layout_load_text(t.str(), g.n_layers, g.n_expert, err, g.n_embd, g.n_ff);
}
}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const std::string mode = argc > 1 ? argv[1] : "nvfp4";
    halo::core::ModelGeometry g;
    if (mode == "a3b") {
        g = halo::models::qwen4exp::a3b_geometry();
        halo::kernels::set_active_shape(halo::kernels::Qwen4Shape::A3B);
    }
    std::string err;
    if (!load_layout(mode, g, err)) {
        std::printf("layout %s: %s\n", mode.c_str(), err.c_str());
        return 1;
    }
    int fails = 0, cases = 0;
    uint64_t worst_headroom = ~0ull;
    for (int kv_mode : {0, 1}) {
        halo::core::SessionState ss;
        halo::core::QsaState qs;
        qs.max_cells = 300000;
        qs.kv_mode = kv_mode;
        qs.kv_int8 = true;
        const int64_t page = halo::kernels::qsa_real_shapes().page_size;
        qs.n_pages = (qs.max_cells + page - 1) / page;
        ss.qsa_states = &qs;
        // At 32768 rows the GDN set alone exceeds QSA plus the full INT8 pool. Staging costs no extra bytes.
        qs.kv_mode = 0;
        const uint64_t large = Prefill::bytes_needed(g, ss, 32768);
        if (mode == "a3b" && !kv_mode) {
            // Both sizes use the same deep ring. MoE keeps four route arrays, GU, Dm, shared, sg and Xq.
            const uint64_t moe = 4 * (g.n_expert_used * (4 + 2 * g.n_ff + g.n_embd) + g.n_embd + 1) +
                                 g.n_expert_used * g.n_embd * 9 / 8;
            const uint64_t row = moe + 4 * (g.hc_dim() + g.hc + g.n_embd + halo::kernels::kStepCount + g.n_expert_used + 1);
            ++cases;
            if (large != Prefill::bytes_needed(g, ss, 16384) + 16384 * row) {
                std::printf("  FAIL A3B grouped MMQ allocation\n");
                ++fails;
            }
        }
        qs.kv_mode = kv_mode;
        // At 256 rows QSA dominates. A resumed read can need a much longer prefix than its chunk.
        const uint64_t full = Prefill::bytes_needed(g, ss, 256);
        for (int64_t end : {1, 4093, 4096, 4097, 299999, 300000}) {
            const uint64_t cells = (end + page - 1) / page * page;
            auto aligned = [](uint64_t bytes) { return (bytes + 255) & ~255ull; };
            auto pool = [&](uint64_t count) {
                const uint64_t codes = count * g.n_head_kv * g.head_dim;
                return 2 * (aligned(codes) + aligned(codes / 64 * sizeof(uint16_t)));
            };
            const uint64_t saved = kv_mode ? pool(qs.max_cells) - pool(cells) : 0;
            uint64_t used = 0, cap = 0;
            ++cases;
            if (Prefill::bytes_needed(g, ss, 256, end) + saved != full ||
                !Prefill::layout_fits(g, ss, 256, true, &used, &cap, end) || used != cap ||
                Prefill::bytes_needed(g, ss, 32768, end) != large ||
                !Prefill::layout_fits(g, ss, 32768, true, &used, &cap, end) || used != cap) {
                ++fails;
                std::printf("  FAIL prefix layout=%s kv_mode=%d end=%lld\n", mode.c_str(), kv_mode, (long long) end);
            }
        }
        if (kv_mode) {
            ++cases;
            if (Prefill::layout_fits(g, ss, 256, true, nullptr, nullptr, qs.max_cells + 1)) {
                ++fails;
                std::printf("  FAIL oversized prefix layout=%s\n", mode.c_str());
            }
        }
        for (int64_t stream_min : {int64_t{1024}, int64_t{6144}}) {
            Prefill::set_stream_all_min(stream_min);
            for (int ring : {9, 40, 256, 384}) {
                Prefill::set_ring_depth(ring);
                for (int64_t T : {1, 63, 256, 1023, 1024, 1025, 2048, 4096, 6143, 6144, 8192, 16384, 16385, 32768}) {
                    for (bool src : {true, false}) {
                        uint64_t used = 0, cap = 0;
                        const bool ok = Prefill::layout_fits(g, ss, T, src, &used, &cap);
                        ++cases;
                        if (cap >= used) worst_headroom = std::min<uint64_t>(worst_headroom, cap - used);
                        const uint64_t planned = Prefill::bytes_needed(g, ss, T);
                        if (!ok || cap != planned || (src && used != planned)) {
                            ++fails;
                            std::printf("  FAIL layout=%s kv_mode=%d stream_min=%lld ring=%d T=%lld src=%d: used %llu of %llu, planned %llu\n",
                                        mode.c_str(), kv_mode, (long long) stream_min, ring, (long long) T, (int) src,
                                        (unsigned long long) used, (unsigned long long) cap, (unsigned long long) planned);
                        }
                    }
                }
            }
        }
        ss.qsa_states = nullptr;
    }
    std::printf("layout %s: %d cases, %d failed, least headroom %llu B\n", mode.c_str(), cases, fails,
                (unsigned long long) (worst_headroom == ~0ull ? 0 : worst_headroom));
    return fails ? 1 : 0;
}
