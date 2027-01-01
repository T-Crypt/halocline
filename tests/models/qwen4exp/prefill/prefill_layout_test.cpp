// prefill_layout_test - the prompt path's buffer layout against its sizing, without allocating device memory.
// `Prefill::bytes_needed` counts every buffer `init` carves, and the attention half's, the MoE half's and the
// hyper-connection rows' scratch share one region sized as the largest of them; `Prefill::layout_fits` carves the
// same sequence over a region of exactly that count and fails when a buffer or an aliased set overruns it.  Swept over
// chunk sizes around every threshold (the FP4 minimum, the streamed walk, the largest chunk), with and without an
// expert source, a resident and a streamed KV, and the ring depths.  The expert layout is process-wide, so the layout
// is the argument: nvfp4 (every layer NVFP4 with a tail: the FP4 path), mixed (NVFP4 and K-quant layers),
// kquant (Q4_K / Q5_1), q2 (no native layout), fused_iq (IQ4_XS / IQ4_NL with an expert source) and a3b
// (A3B native IQ4_XS).  Needs a CUDA device for the MMQ plan (exit 77 without).
#include "halo/ggml/ggml.h"
#include "halo/prefill/moe_mmq.hpp"
#include "models/qwen4exp/meta.hpp"
#include "halo/models/qwen4exp/decode/layout.hpp"
#include "halo/models/qwen4exp/decode/session.hpp"
#include "halo/kernels/cpu/expert_layout.hpp"
#include "halo/models/qwen4exp/geometry.hpp"
#include "halo/kernels/cpu/native_expert.hpp"
#include "halo/models/qwen4exp/prefill/prefill.hpp"
#include "halo/models/qwen4exp/kernels/qsa.hpp"
#include "halo/models/qwen4exp/kernels/kv_q4.hpp"

#include "halo/platform/file.hpp"
#include "halo/platform/system.hpp"
#include <cuda_runtime.h>

#include "layout.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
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
        if (mode == "fused_iq") { gt = GGML_TYPE_IQ4_XS; dt = GGML_TYPE_IQ4_NL; }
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

// The real readiness predicate requires an open table. No inference uses the dummy weights.
bool open_table(halo::kernels::PleTable& table, std::string& err) {
    namespace k = halo::kernels;
    std::vector<uint8_t> bytes;
    auto put = [&](auto v) {
        const auto offset = bytes.size();
        bytes.resize(offset + sizeof(v));
        std::memcpy(bytes.data() + offset, &v, sizeof(v));
    };
    put(uint32_t{0x46554747}); put(uint32_t{3}); put(uint64_t{1}); put(uint64_t{0});
    const std::string name = "per_layer_token_embd.weight";
    put(uint64_t{name.size()});
    bytes.insert(bytes.end(), name.begin(), name.end());
    put(uint32_t{2}); put(uint64_t{k::PLE_HEAD_DIM}); put(uint64_t{1});
    put(uint32_t{30}); put(uint64_t{0});   // BF16, offset zero in the data section
    bytes.resize((bytes.size() + 31) / 32 * 32 + k::PLE_HEAD_DIM * sizeof(uint16_t));
    // Reserve a fresh directory in the test working directory before opening the owner-only file.
    const auto dir = "prefill-ple-" + std::to_string(halo::platform::process_id());
    if (!std::filesystem::create_directory(dir)) { err = "PLE fixture directory exists"; return false; }
    const auto path = dir + "/table.gguf";
    const int fd = halo::platform::open_write_utf8(path);
    const bool saved = fd >= 0 && halo::platform::pwrite_all(fd, bytes.data(), bytes.size(), 0);
    if (fd >= 0) halo::platform::close_fd(fd);
    k::PleIoOptions io;
    io.mode = k::PleIo::Mmap;
    const bool opened = saved && table.open(path, err, io);
    if ((fd >= 0 && !halo::platform::remove_file(path)) || !std::filesystem::remove(dir)) {
        err = "cannot remove PLE fixture";
        return false;
    }
    if (!saved) { err = "cannot write PLE fixture"; return false; }
    if (!opened) return false;
    if (table.rows() != 1 || table.head_dim() != k::PLE_HEAD_DIM || std::strcmp(table.format(), "BF16") != 0) {
        err = "unexpected PLE table geometry or format";
        return false;
    }
    return true;
}

struct Space {
    uint64_t needed = 0, used = 0, cap = 0;
    bool operator==(const Space&) const = default;
};

bool check_ple(const halo::core::ModelGeometry& g, bool fixture_only, bool fused_iq = false) {
    static_assert(sizeof(float) == 4 && sizeof(uint16_t) == 2);
    if (g.n_embd != halo::kernels::ple_n_embd() || g.hc_dim() != halo::kernels::ple_hc_dim()) {
        std::printf("PLE setup: the geometry does not match the active shape (n_embd %lld, hc_dim %lld)\n",
                    (long long) g.n_embd, (long long) g.hc_dim());
        return false;
    }
    halo::kernels::PleTable table;
    std::string err;
    if (!open_table(table, err)) { std::printf("PLE setup: %s\n", err.c_str()); return false; }
    float row = 0;
    uint16_t weight = 0;
    bool ok = true;
    for (int mode : {0, 1}) for (int64_t t : {1, 63}) for (bool src : {false, true}) {
        if (fused_iq && !src) continue;
        halo::core::QsaState qs{};
        qs.max_cells = 300000; qs.kv_mode = mode; qs.kv_int8 = true; qs.n_pages = 1024;
        halo::core::SessionState ss{};
        ss.qsa_states = &qs;
        auto& p = ss.ple;
        auto capture = [&](const char* state, bool ready, Space& s) {
            if (p.ready() != ready) { std::printf("PLE setup: wrong readiness at %s\n", state); return false; }
            if (fixture_only) return true;   // MMQ planning requires a device
            s.needed = Prefill::bytes_needed(g, ss, t);
            const bool fits = Prefill::layout_fits(g, ss, t, src, &s.used, &s.cap);
            std::printf("PLE kv=%d T=%lld src=%d %s needed=%llu used=%llu cap=%llu fits=%d\n",
                        mode, (long long) t, (int) src, state, (unsigned long long) s.needed,
                        (unsigned long long) s.used, (unsigned long long) s.cap, (int) fits);
            return fits && s.used > 0 && s.cap == s.needed && s.used <= s.cap && (!src || s.used == s.cap);
        };
        Space disabled, incomplete, ready;
        if (!capture("disabled", false, disabled)) return false;
        p.table = &table;
        p.hist = p.emb_dev = p.emb_host = p.scratch = &row;
        p.token = &ss.ple_token; p.prev = ss.ple_prev;
        p.w.key_bf16 = p.w.value_bf16 = &weight;
        p.w.norm_key = p.w.norm_query = p.w.norm_conv = &row;
        if (!capture("incomplete", false, incomplete)) return false;
        p.w.conv1d_f16 = &weight;
        if (!capture("ready", true, ready)) return false;
        if (fixture_only) { std::printf("PLE fixture: disabled=0 incomplete=0 ready=1\n"); return true; }
        if (incomplete != disabled) { std::printf("FAIL incomplete PLE changed workspace\n"); return false; }
        if (ready != disabled) {
            std::printf("FAIL ready PLE changed workspace kv=%d T=%lld src=%d\n", mode, (long long) t, (int) src);
            ok = false;
        }
    }
    return ok;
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
    if (argc == 2 && std::strcmp(argv[1], "--ple-fixture") == 0)
        return check_ple(halo::core::ModelGeometry{}, true) ? 0 : 1;
    if (argc == 2 && std::strcmp(argv[1], "weights") == 0) {
        // GU rounds from 16*17 + 4096 to 4608. Down adds 16*32 + 4096 + 256.
        // The allocator adds one 256-byte guard to the larger span.
        if (!weight_case(false, 512, 1280)) { std::puts("FAIL dense only"); return 1; }
        if (!weight_case(true, 512, 9728)) { std::puts("FAIL MMQ larger"); return 1; }
        if (!weight_case(true, 8192, 16640)) { std::puts("FAIL dense larger"); return 1; }
        return 0;
    }
    const std::string mode = argc > 1 ? argv[1] : "nvfp4";
    if (argc > 2 || (mode != "nvfp4" && mode != "mixed" && mode != "kquant" && mode != "q2" && mode != "fused_iq" &&
                     mode != "a3b")) {
        std::puts("expected one layout: nvfp4, mixed, kquant, q2, fused_iq or a3b");
        return 2;
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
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
    const bool fused_iq = mode == "fused_iq";
    if (fused_iq && (!halo::prefill::mmq::built() || !halo::prefill::mmq::fits(GGML_TYPE_IQ4_XS, 1280) ||
                     !halo::prefill::mmq::fits(GGML_TYPE_IQ4_XS, 640) ||
                     !halo::prefill::mmq::fits(GGML_TYPE_IQ4_NL, 2560))) {
        std::printf("fused_iq requires MMQ for both projections\n");
        return 1;
    }
    if (!check_ple(g, false, fused_iq)) return 1;
    int fails = 0, cases = 0;
    uint64_t worst_headroom = ~0ull;
    for (int kv_fmt : {0, 1, 2}) {   // 0 FP16, 1 INT8, 2 Q4_0
        for (int kv_mode : {0, 1}) {
            halo::core::SessionState ss;
            halo::core::QsaState qs;
            qs.max_cells = 300000;
            qs.kv_mode = kv_mode;
            qs.kv_int8 = kv_fmt == 1;
            qs.kv_q4 = kv_fmt == 2;
            const int64_t page = halo::kernels::qsa_real_shapes().page_size;
            qs.n_pages = (qs.max_cells + page - 1) / page;
            ss.qsa_states = &qs;
            // Both sizes use the same deep ring. MoE keeps the route arrays, projections, GU, Dm,
            // shared, sg and Xq; the shared layout drops H and Hq.
            qs.kv_mode = 0;
            if (mode == "a3b" && !kv_mode) {
                const uint64_t large = Prefill::bytes_needed(g, ss, 32768);
                // A3B MMQ compact MoE region per token: routing arrays (w, ids, slot, src: 4*T*K int32),
                // GU (T*K*2*FF floats), Dm (T*K*N floats), shared (T*N floats), sg (T floats) and Xq
                // (T*K q8_1 rows of N: 9/8 B/value). Logits and shared projections sit in Dm's front rows.
                // Outside the region: R (T*hc_dim floats), inj (T*hc floats), bo (T*N floats), steps
                // (T*kStepCount int32); identity_entries(T) adds T*(K+1).
                const uint64_t moe = 16 * g.n_expert_used + 4 * g.n_expert_used * (2 * g.n_ff + g.n_embd) +
                                     4 * g.n_embd + 4 + g.n_expert_used * g.n_embd * 9 / 8;
                const uint64_t row = moe + 4 * (g.hc_dim() + g.hc + g.n_embd +
                                                halo::kernels::kStepCount + g.n_expert_used + 1);
                ++cases;
                const uint64_t small = Prefill::bytes_needed(g, ss, 16384);
                if (large != small + 16384 * row) {
                    std::printf("  FAIL A3B grouped MMQ allocation: large=%llu small=%llu delta=%llu row=%llu expected_delta=%llu diff=%lld\n",
                                (unsigned long long) large, (unsigned long long) small, (unsigned long long) (large - small),
                                (unsigned long long) row, (unsigned long long) (16384 * row),
                                (long long) (large - small) - (long long) (16384 * row));
                    ++fails;
                }
            }
            qs.kv_mode = kv_mode;
            // At 256 rows QSA dominates. A resumed read can need a much longer prefix than its chunk.
            const uint64_t full = Prefill::bytes_needed(g, ss, 256);
            const uint64_t large = Prefill::bytes_needed(g, ss, 32768);
            for (int64_t end : {1, 4093, 4096, 4097, 299999, 300000}) {
                const uint64_t cells = (end + page - 1) / page * page;
                auto aligned = [](uint64_t bytes) { return (bytes + 255) & ~255ull; };
                auto pool = [&](uint64_t count) {
                    const uint64_t rows = count * g.n_head_kv;
                    const uint64_t codes = rows * g.head_dim;
                    if (kv_fmt == 0) return 2 * aligned(codes * sizeof(uint16_t));
                    if (kv_fmt == 1) return 2 * (aligned(codes) + aligned(codes / 64 * sizeof(uint16_t)));
                    return 2 * aligned(rows * halo::kernels::kv_q4_bytes_per_head((int) g.head_dim));
                };
                const uint64_t saved = kv_mode ? pool(qs.max_cells) - pool(cells) : 0;
                uint64_t used = 0, cap = 0;
                ++cases;
                if (Prefill::bytes_needed(g, ss, 256, end) + saved != full ||
                    !Prefill::layout_fits(g, ss, 256, true, &used, &cap, end) || used != cap ||
                    Prefill::bytes_needed(g, ss, 32768, end) + saved != large ||
                    !Prefill::layout_fits(g, ss, 32768, true, &used, &cap, end) || used != cap) {
                    ++fails;
                    std::printf("  FAIL prefix layout=%s kv_fmt=%d kv_mode=%d end=%lld\n", mode.c_str(), kv_fmt, kv_mode,
                                (long long) end);
                }
            }
            if (kv_mode) {
                ++cases;
                if (Prefill::layout_fits(g, ss, 256, true, nullptr, nullptr, qs.max_cells + 1)) {
                    ++fails;
                    std::printf("  FAIL oversized prefix layout=%s kv_fmt=%d\n", mode.c_str(), kv_fmt);
                }
            }
            // Synthetic carve only: at top-1 the mix starts at Dm, inside the live gated row.
            auto overlap = g;
            overlap.n_expert_used = 1;
            const bool accepted = Prefill::layout_fits(overlap, ss, 1, false, nullptr, nullptr);
            const bool control = Prefill::layout_fits(g, ss, 1, false, nullptr, nullptr);
            cases += 2;
            if (accepted || !control) {
                fails += static_cast<int>(accepted) + static_cast<int>(!control);
                std::printf("  FAIL tail layout=%s kv_mode=%d overlap=%d control=%d\n",
                            mode.c_str(), kv_mode, (int) accepted, (int) control);
            }
            for (int64_t stream_min : {int64_t{1024}, int64_t{6144}}) {
                Prefill::set_stream_all_min(stream_min);
                for (int ring : {9, 40, 256, 384}) {
                    Prefill::set_ring_depth(ring);
                    for (int64_t T : {1, 63, 256, 1023, 1024, 1025, 2048, 4096, 6143, 6144, 6145, 8192, 16383, 16384,
                                      16385, 32768}) {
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
    }
    std::printf("layout %s: %d cases, %d failed, least headroom %llu B\n", mode.c_str(), cases, fails,
                (unsigned long long) (worst_headroom == ~0ull ? 0 : worst_headroom));
    return fails ? 1 : 0;
}
