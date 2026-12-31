"""Exercise the adaptive swap queue and completion code on a single host-backed slot."""
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[3]
MODEL = (ROOT / 'src/models/mistral5/model.cpp').read_text()


def section(start, end):
    a = MODEL.index(start)
    return MODEL[a:MODEL.index(end, a)]


STUBS = r'''
#include "models/mistral5/expert_group.hpp"
#include <chrono>
#include <cstring>
#include <iostream>
#include <string>
using namespace halo::models::mistral5;
constexpr int kExperts = 2, kMtpLayer = kMoeLayers;
enum cudaError_t { cudaSuccess, cudaErrorNotReady, failed };
enum cudaMemcpyKind { cudaMemcpyDeviceToHost, cudaMemcpyHostToDevice };
using cudaStream_t = int*;
int stream;
cudaError_t copy_result = cudaSuccess, query_result = cudaSuccess;
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t bytes, cudaMemcpyKind, cudaStream_t) {
    if (copy_result == cudaSuccess) std::memcpy(dst, src, bytes);
    return copy_result;
}
cudaError_t cudaStreamQuery(cudaStream_t) { return query_result; }
cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaGetLastError() { return cudaSuccess; }
const char* cudaGetErrorString(cudaError_t) { return "copy error"; }

struct Model {
    struct {
        int owner = 0;
        uint8_t data = 42;
        int slot_of(int layer, int expert) const { return layer == owner && expert == owner ? 0 : -1; }
        bool slot_backed(int slot) const { return slot == 0; }
        uint64_t slot_capacity(int) const { return 1; }
        uint8_t* device_slot(int) { return &data; }
        void evict(int layer, int expert) { if (slot_of(layer, expert) == 0) owner = -1; }
        bool place_global(int layer, int slot, int expert) {
            if (slot || layer != expert) return false;
            owner = expert;
            return true;
        }
    } expert_cache;
    struct {
        uint8_t data = 99;
        const uint8_t* blob(int, int) { return &data; }
        bool has_resident(int, int) { return true; }
        uint8_t* spare_take(int, uint64_t&) { return nullptr; }
        void spare_return(int, uint64_t) {}
        bool spare_land(int, int, uint64_t) { return true; }
        bool spare_release(int, int) { return true; }
    } expert_source;
    int planned_cache_layers = 2, adapt_swaps = 1, adapt_swaps_left_ = 1, adapt_swaps_total_ = 0;
    bool adapt_multi = false, adapt_rate_seen = false;
    float adapt_target_multi = 0, adapt_target_single = 0, adapt_hit_rate_ema = 0;
    double adapt_host_ms = 0, adapt_finish_ms = 0;
    uint64_t use_clock = 0;
    cudaStream_t adapt_stream_ = &stream;
    std::vector<int32_t> slot_expert{0}, slot_layer{0};
    std::vector<uint64_t> slot_stamp{0};
    std::vector<float> expert_usage{0, 0, 0, 10};
    uint64_t expert_blob_bytes(int) const { return 1; }
'''

CASES = r'''
int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* msg) { if (!ok) { std::cerr << "FAIL: " << msg << '\n'; ++failures; } };
    std::string err;
    for (auto result : {cudaSuccess, failed}) {
        Model m;
        m.queue_proactive_swaps();
        check(m.expert_cache.data == 99, "fixture copied the incoming byte");
        check(m.expert_cache.slot_of(0, 0) < 0, "overwritten slot still maps the previous expert");
        check(m.slot_expert[0] == kPendingExpertSlot && m.slot_layer[0] == 1, "reserve the overwritten slot");
        check(m.adapt_jobs_.size() == 1 && m.pending_expert(1, 1), "retain the incoming job");
        query_result = cudaErrorNotReady;
        check(m.finish_adapt_swaps(err, false) && m.pending_expert(1, 1) && m.expert_cache.owner == -1, "wait for completion");
        query_result = result;
        const bool ok = m.finish_adapt_swaps(err, false);
        check(m.adapt_jobs_.empty(), "settle the job");
        if (result == cudaSuccess) {
            check(ok && m.expert_cache.slot_of(1, 1) == 0 && m.slot_expert[0] == 1, "publish only the incoming expert");
        } else {
            check(!ok && !err.empty() && m.expert_cache.owner == -1 && m.slot_expert[0] == -1 && m.slot_layer[0] == -1,
                  "a failed stream must not publish either expert");
        }
    }
    Model sync;
    sync.queue_proactive_swaps();
    query_result = cudaErrorNotReady;
    check(sync.finish_adapt_swaps(err, true) && sync.expert_cache.owner == 1 && sync.adapt_jobs_.empty(),
          "blocking completion must synchronize and publish the incoming expert");
    Model m;
    copy_result = failed;
    m.queue_proactive_swaps();
    check(m.adapt_jobs_.empty() && m.finish_adapt_swaps(err, false), "rejected copy queued work");
    check(m.expert_cache.slot_of(0, 0) == 0 && m.expert_cache.slot_of(1, 1) < 0 && m.slot_expert[0] == 0 &&
          m.slot_layer[0] == 0 && m.expert_cache.data == 42, "rejected copy changed data or mapping");
    return failures != 0;
}
'''

with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp) / 'swap.cpp'
    exe = src.with_suffix('')
    src.write_text(STUBS + section('    struct AdaptSwapPlan {', '    int adapt_every =')
                   + section('    void queue_proactive_swaps();', '    struct PlacementSlot {')
                   + '    std::vector<AdaptJob> adapt_jobs_; std::vector<EvictedSlot> vrefill_pending;\n'
                   + section('    bool finish_adapt_swaps(', '    int layer_owned_slots(')
                   + section('    bool pending_expert(', '    size_t reserve_bytes(') + '};\n'
                   + section('void Model::queue_proactive_swaps()', 'bool Model::finish_pending_refills(') + CASES)
    subprocess.run([sys.argv[1], '-std=c++20', '-Wall', '-Wextra', '-Werror', '-I', ROOT / 'src', src, '-o', exe], check=True)
    sys.exit(subprocess.run([exe]).returncode)
