// prefill_layout_test - the prompt path's buffer layout against its sizing, without allocating device memory.
// `Prefill::bytes_needed` counts every buffer `init` carves, and the attention half's, the MoE half's and the
// hyper-connection rows' scratch share one region sized as the largest of them; `Prefill::layout_fits` carves the
// same sequence over a region of exactly that count and fails when a buffer or an aliased set overruns it.  Swept over
// chunk sizes around every threshold (the FP4 minimum, the streamed walk, the largest chunk), with and without an
// expert source, a resident and a streamed KV, and the ring depths.  The expert layout is process-wide, so the layout
// is the argument: nvfp4 (every layer NVFP4 with a tail: the FP4 path), mixed (NVFP4 and K-quant layers),
// kquant (Q4_K / Q5_1), q2 (no native layout) and fused_iq (IQ4_XS / IQ4_NL with an expert source).
// Needs a CUDA device for the MMQ plan (exit 77 without).
#include "halo/ggml/ggml.h"
#include "halo/prefill/moe_mmq.hpp"
#include "halo/models/qwen4exp/decode/layout.hpp"
#include "halo/models/qwen4exp/decode/session.hpp"
#include "halo/kernels/cpu/expert_layout.hpp"
#include "halo/models/qwen4exp/geometry.hpp"
#include "halo/kernels/cpu/native_expert.hpp"
#include "halo/models/qwen4exp/prefill/prefill.hpp"

#include <cuda_runtime.h>

#include "layout.hpp"

#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace {
namespace cpu = halo::kernels::cpu;
using halo::prefill::Prefill;

constexpr int kNvfp4 = 40, kQ4K = 12, kQ51 = 7;

bool load_layout(const std::string& mode, int64_t layers, std::string& err) {
    if (mode == "q2") return true;   // no layout: the IQ and Q2_0 packs'
    std::ostringstream t;
    t << "# experts v6: test\n";
    uint64_t off = 0;
    for (int64_t l = 0; l < layers; ++l) {
        int gt = kNvfp4, dt = kNvfp4;
        if (mode == "fused_iq") { gt = GGML_TYPE_IQ4_XS; dt = GGML_TYPE_IQ4_NL; }
        if (mode == "kquant") { gt = kQ4K; dt = kQ51; }
        if (mode == "mixed" && l % 2 == 1) { gt = kQ4K; dt = kQ51; }
        cpu::NativeFmt f;
        if (!cpu::native_fmt(gt, dt, 2560, 640, f, err)) return false;
        t << l << ' ' << gt << ' ' << dt << ' ' << off << ' ' << f.bytes << '\n';
        off += f.bytes * 512;
    }
    return cpu::expert_layout_load_text(t.str(), layers, 512, err, 2560, 640);
}

bool weight_case(bool any, size_t elems, size_t expected) {
    using namespace halo::prefill::detail;
    MmqPlan plan;
    plan.any = any;
    plan.gu_max = 17;
    plan.d_max = 32;
    bool ok = true;
    Alloc count;
    count.count_only = true;
    const auto empty = take_weights(count, elems, plan, ok);
    if (!ok || count.used != expected || empty.dense || empty.gu || empty.down) return false;

    alignas(256) uint8_t storage[16640];
    Alloc exact;
    exact.base = storage;
    exact.cap = expected;
    const auto w = take_weights(exact, elems, plan, ok);
    if (!ok || exact.used != expected || reinterpret_cast<uint8_t*>(w.dense) != storage) return false;
    if (w.gu != (any ? storage : nullptr) || w.down != (any ? storage + 4608 : nullptr)) return false;

    Alloc small;
    small.base = storage;
    small.cap = expected - 1;
    const auto refused = take_weights(small, elems, plan, ok);
    return !ok && small.used == 0 && !refused.dense && !refused.gu && !refused.down;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "weights") == 0) {
        // GU rounds from 16*17 + 4096 to 4608. Down adds 16*32 + 4096 + 256.
        // The allocator adds one 256-byte guard to the larger span.
        if (!weight_case(false, 512, 1280)) { std::puts("FAIL dense only"); return 1; }
        if (!weight_case(true, 512, 9728)) { std::puts("FAIL MMQ larger"); return 1; }
        if (!weight_case(true, 8192, 16640)) { std::puts("FAIL dense larger"); return 1; }
        return 0;
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const std::string mode = argc > 1 ? argv[1] : "nvfp4";
    halo::core::ModelGeometry g;
    std::string err;
    if (!load_layout(mode, g.n_layers, err)) {
        std::printf("layout %s: %s\n", mode.c_str(), err.c_str());
        return 1;
    }
    const bool fused_iq = mode == "fused_iq";
    if (fused_iq && (!halo::prefill::mmq::built() || !halo::prefill::mmq::fits(GGML_TYPE_IQ4_XS, 1280) ||
                     !halo::prefill::mmq::fits(GGML_TYPE_IQ4_XS, 640) ||
                     !halo::prefill::mmq::fits(GGML_TYPE_IQ4_NL, 2560))) {
        std::printf("fused_iq requires MMQ for both projections\n");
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
        qs.n_pages = 1024;
        ss.qsa_states = &qs;
        for (int64_t stream_min : {int64_t{1024}, int64_t{6144}}) {
            Prefill::set_stream_all_min(stream_min);
            for (int ring : {9, 40, 256, 384}) {
                Prefill::set_ring_depth(ring);
                for (int64_t T : {1, 63, 256, 1023, 1024, 1025, 2048, 4096, 6143, 6144, 6145, 8192, 16383, 16384, 16385, 32768}) {
                    for (bool src : {true, false}) {
                        if (fused_iq && !src) continue;   // fused buffers require a streamed expert source
                        uint64_t used = 0, cap = 0;
                        const bool ok = Prefill::layout_fits(g, ss, T, src, &used, &cap);
                        ++cases;
                        if (cap >= used) worst_headroom = std::min<uint64_t>(worst_headroom, cap - used);
                        const uint64_t planned = Prefill::bytes_needed(g, ss, T);
                        if (ring == 384 && (mode == "kquant" || fused_iq) && T >= stream_min - 1 && T <= stream_min + 1) {
                            const int expected = T >= stream_min ? 256 : (stream_min == 1024 ? 94 : 160);
                            const int slots = Prefill::ring_slots_for(T);
                            if (slots != expected) {
                                ++fails;
                                std::printf("  FAIL stream layout=%s min=%lld T=%lld slots=%d expected=%d\n",
                                            mode.c_str(), (long long) stream_min, (long long) T, slots, expected);
                            }
                        }
                        if (ring == 384 && (mode == "kquant" || fused_iq) && T >= 16383 && T <= 16385) {
                            const int expected = !fused_iq && T >= 16384 ? 384 : 256;
                            const int slots = Prefill::ring_slots_for(T);
                            Prefill::set_ring_depth(256);
                            const uint64_t shallow = Prefill::bytes_needed(g, ss, T);
                            Prefill::set_ring_depth(ring);
                            const uint64_t blob = cpu::expert_layout().max_blob;
                            const uint64_t stride = ((blob + 255) / 256 + 1) * 256;
                            if (!blob || slots != expected || planned != shallow + (expected - 256) * stride) {
                                ++fails;
                                std::printf("  FAIL ring layout=%s T=%lld slots=%d expected=%d plan=%llu shallow=%llu stride=%llu\n",
                                            mode.c_str(), (long long) T, slots, expected, (unsigned long long) planned,
                                            (unsigned long long) shallow, (unsigned long long) stride);
                            }
                        }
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
