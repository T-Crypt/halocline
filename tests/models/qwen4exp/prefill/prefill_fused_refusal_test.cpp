// prefill_fused_refusal_test - a resolved expert with no place: the GPU-grouped fused int8 path refuses it.  A stale
// residency entry - a slot at or past the cache's live count - resolves device_slot to null; the path passed it into
// its blob table unchecked, and the kernel read address 0 instead of ending the request.  The path is driven to its
// blob table with the stale entry and no routing, so every expert takes the resident branch: the refusal is the exact
// words, returned before any launch.  The cache is checked first - the live slots resolve, the one past them does
// not.  The geometry is the active shape's, with a small expert count and layer range; the layout is loaded
// process-wide, because the fused path reads it when the experts are constructed.  Exit 77 without a CUDA device.
// The struct's name is the friend declaration prefill.hpp makes for it (the WeightTableFixture pattern).
#include "halo/models/qwen4exp/prefill/prefill.hpp"
#include "halo/models/qwen4exp/decode/layout.hpp"
#include "halo/models/qwen4exp/decode/layer.hpp"
#include "halo/models/qwen4exp/decode/session.hpp"
#include "halo/core/expert_cache.hpp"
#include "halo/kernels/cpu/expert_layout.hpp"
#include "models/qwen4exp/prefill/run.hpp"
#include "models/qwen4exp/prefill/experts.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

namespace {
namespace cpu = halo::kernels::cpu;
using halo::core::ExpertCache;
using halo::core::ModelGeometry;
using halo::core::QsaState;
using halo::core::SessionState;
using halo::core::WeightTable;
using halo::prefill::Prefill;

constexpr int64_t LAYERS = 2, NEXP = 16, LIVE = 4, CHUNK = 256;
constexpr int kNvfp4 = 40;

const char* const want = "prefill: a resident expert's slot is past the expert cache's live end";

// the pack's layout, process-wide: every layer NVFP4 with a tail, as prefill_layout_test's is
bool load_layout(int embd, int ff, std::string& err) {
    std::ostringstream t;
    t << "# experts v6: test\n";
    uint64_t off = 0;
    for (int64_t l = 0; l < LAYERS; ++l) {
        cpu::NativeFmt f;
        if (!cpu::native_fmt(kNvfp4, kNvfp4, embd, ff, f, err)) return false;
        t << l << ' ' << kNvfp4 << ' ' << kNvfp4 << ' ' << off << ' ' << f.bytes << '\n';
        off += f.bytes * NEXP;
    }
    return cpu::expert_layout_load_text(t.str(), LAYERS, NEXP, err, embd, ff);
}
}  // namespace

// in the befriending class's namespace, as the WeightTableFixture pattern does
namespace halo::prefill {

struct PrefillFusedRefusalTest {
    static int run() {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
            std::printf("no CUDA device: skipped\n");
            return 77;
        }
        std::string err;
        ModelGeometry g;   // Flash-Next's widths, with a small expert count and layer range
        if (!load_layout((int) g.n_embd, (int) g.n_ff, err)) {
            std::printf("FAIL: layout: %s\n", err.c_str());
            return 1;
        }
        g.n_layers = LAYERS;
        g.n_expert = NEXP;
        // the session: k is the geometry's, and one QSA state - init reads the primary's kv_mode (0: every page in VRAM)
        SessionState ss;
        ss.k = g.n_expert_used;
        QsaState qsa{};
        ss.qsa_states = &qsa;
        // the cache: LIVE slots, all of them live; the stale entry is the one past them
        ExpertCache cache;
        const int64_t blob = (int64_t) cpu::expert_layout().max_blob;
        if (!cache.open(LIVE, LAYERS, NEXP, blob, err)) {
            std::printf("FAIL: cache: %s\n", err.c_str());
            return 1;
        }
        if (cache.device_slot((int32_t) (LIVE - 1)) == nullptr || cache.device_slot((int32_t) LIVE) != nullptr) {
            std::printf("FAIL: the live slots do not resolve, or the one past them does\n");
            return 1;
        }
        // the stale residency: every entry a slot past the live count
        std::vector<int32_t> host_res((size_t) LAYERS * NEXP, (int32_t) LIVE);
        cudaStream_t cs = nullptr;
        if (cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) != cudaSuccess) {
            std::printf("FAIL: the stream\n");
            return 1;
        }
        WeightTable wt;
        int bad = 0;
        {
            Prefill p;
            if (!p.init(wt, g, ss, nullptr, &cache, host_res.data(), CHUNK, (void*) cs, err, nullptr, 0)) {
                std::printf("FAIL: init: %s\n", err.c_str());
                bad = 1;
            } else {
                // no routing: every expert takes the resident branch, and the stale entry is what the path resolves
                std::vector<int64_t> tokens((size_t) CHUNK, 0);
                Prefill::Run r(p, tokens.data(), CHUNK, 0, err);
                Prefill::Run::Chunk ch(r, 0);
                ch.seq_start.assign((size_t) LAYERS + 1, 0);
                Prefill::Run::Chunk::Experts e(ch, 0);
                err.clear();
                const bool got = e.fused();
                if (got || err != want) {
                    std::printf("FAIL: fused int8: %s\n", got ? "accepted the stale slot" : err.c_str());
                    bad = 1;
                }
            }
        }   // the destructor frees what init made
        cudaStreamDestroy(cs);
        if (bad) return 1;
        std::printf("ok - the fused path refuses a stale slot\n");
        return 0;
    }
};

}  // namespace halo::prefill

int main() { return halo::prefill::PrefillFusedRefusalTest::run(); }
