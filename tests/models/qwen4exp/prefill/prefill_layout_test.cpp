// prefill_layout_test - the prompt path's buffer layout against its sizing, without allocating device memory.
// `Prefill::bytes_needed` counts every buffer `init` carves, and the attention half's, the MoE half's and the
// hyper-connection rows' scratch share one region sized as the largest of them; `Prefill::layout_fits` carves the
// same sequence over a region of exactly that count and fails when a buffer or an aliased set overruns it.  Swept over
// chunk sizes around every threshold (the FP4 minimum, the streamed walk, the largest chunk), with and without an
// expert source, a resident and a streamed KV, and the ring depths.  The expert layout is process-wide, so the layout
// is the argument: nvfp4 (every layer NVFP4 with a tail: the FP4 path), mixed (NVFP4 and K-quant layers),
// kquant (Q4_K / Q5_1) and q2 (no native layout, as in the IQ and Q2_0 packs).  Needs a CUDA device for the MMQ plan (exit 77 without).
#include "halo/models/qwen4exp/decode/layout.hpp"
#include "halo/models/qwen4exp/decode/session.hpp"
#include "halo/kernels/cpu/expert_layout.hpp"
#include "halo/models/qwen4exp/geometry.hpp"
#include "halo/kernels/cpu/native_expert.hpp"
#include "halo/models/qwen4exp/prefill/prefill.hpp"

#include "halo/platform/file.hpp"
#include "halo/platform/system.hpp"
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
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
        if (mode == "kquant") { gt = kQ4K; dt = kQ51; }
        if (mode == "mixed" && l % 2 == 1) { gt = kQ4K; dt = kQ51; }
        cpu::NativeFmt f;
        if (!cpu::native_fmt(gt, dt, 2560, 640, f, err)) return false;
        t << l << ' ' << gt << ' ' << dt << ' ' << off << ' ' << f.bytes << '\n';
        off += f.bytes * 512;
    }
    return cpu::expert_layout_load_text(t.str(), layers, 512, err, 2560, 640);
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

bool check_ple(const halo::core::ModelGeometry& g, bool fixture_only) {
    static_assert(sizeof(float) == 4 && sizeof(uint16_t) == 2);
    if (g.n_embd != 2560 || g.hc_dim() != 10240 || halo::kernels::ple_hc_dim() != g.hc_dim()) {
        std::printf("PLE setup: unexpected Flash-Next geometry\n");
        return false;
    }
    halo::kernels::PleTable table;
    std::string err;
    if (!open_table(table, err)) { std::printf("PLE setup: %s\n", err.c_str()); return false; }
    float row = 0;
    uint16_t weight = 0;
    bool ok = true;
    for (int mode : {0, 1}) for (int64_t t : {1, 63}) for (bool src : {false, true}) {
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
            return fits && s.used > 0 && s.used <= s.cap && (!src || s.used == s.cap);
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
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--ple-fixture") == 0)
        return check_ple(halo::core::ModelGeometry{}, true) ? 0 : 1;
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
    if (!check_ple(g, false)) return 1;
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
                for (int64_t T : {1, 63, 256, 1023, 1024, 1025, 2048, 4096, 6143, 6144, 8192, 16384, 16385, 32768}) {
                    for (bool src : {true, false}) {
                        uint64_t used = 0, cap = 0;
                        const bool ok = Prefill::layout_fits(g, ss, T, src, &used, &cap);
                        ++cases;
                        if (cap >= used) worst_headroom = std::min<uint64_t>(worst_headroom, cap - used);
                        if (!ok || (src && used != cap)) {
                            ++fails;
                            std::printf("  FAIL layout=%s kv_mode=%d stream_min=%lld ring=%d T=%lld src=%d: used %llu of %llu\n",
                                        mode.c_str(), kv_mode, (long long) stream_min, ring, (long long) T, (int) src,
                                        (unsigned long long) used, (unsigned long long) cap);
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
