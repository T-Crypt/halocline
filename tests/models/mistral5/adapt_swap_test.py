"""Exercise adaptive swaps: one host slot, then shrink, regrow and swap on a layered host cache."""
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
#include "halo/core/expert_source.hpp"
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
        uint64_t capacity = 1;
        uint64_t slot_capacity(int) const { return capacity; }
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
    std::vector<uint64_t> bytes;
    Model(uint64_t old_bytes = 1, uint64_t new_bytes = 1) : bytes{old_bytes, new_bytes} {
        expert_cache.capacity = old_bytes;
        adapt_victim_buf.configure(bytes);
    }
    uint64_t expert_blob_bytes(int layer) const { return bytes.at(layer); }
'''

CASES = r'''
int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* msg) { if (!ok) { std::cerr << "FAIL: " << msg << '\n'; ++failures; } };
    std::string err;
    for (auto result : {cudaSuccess, failed}) {
        Model m;
        m.queue_proactive_swaps();
        check(m.pending_expert(0, 0), "evicted expert is pending while its save is in flight");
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
    {
        Model mixed(1, 2);
        mixed.expert_usage[1] = 5;
        mixed.queue_proactive_swaps();
        check(mixed.pending_expert(0, 1), "oversized candidate discarded the only compatible victim");
    }
    {
        Model shrink(2, 1);
        shrink.queue_proactive_swaps();
        check(shrink.adapt_jobs_.empty(), "a smaller expert consumed a larger RAM spare class");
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

RESIZE_STUBS = r'''
#include "halo/core/expert_source.hpp"
#include "halo/model/adapter.hpp"
#include "models/mistral5/expert_group.hpp"
#include <algorithm>
#include <cstring>
#include <functional>
#include <iostream>
#include <string>
#include <utility>
#include <vector>
namespace model = halo::model;
using model::Result;
using namespace halo::models::mistral5;
enum cudaError_t { cudaSuccess, cudaErrorNotReady, failed };
enum cudaMemcpyKind { cudaMemcpyDeviceToHost, cudaMemcpyHostToDevice };
using cudaStream_t = int*;
using cudaEvent_t = void*;
int stream;
int fail_copy_after = -1;
int copy_calls = 0;
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t bytes, cudaMemcpyKind, cudaStream_t) {
    if (fail_copy_after >= 0 && copy_calls++ >= fail_copy_after) return failed;
    std::memcpy(dst, src, bytes);
    return cudaSuccess;
}
cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind) {
    std::memcpy(dst, src, bytes);
    return cudaSuccess;
}
cudaError_t cudaStreamQuery(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaStreamWaitEvent(cudaStream_t, void*, unsigned) { return cudaSuccess; }
cudaError_t cudaGetLastError() { return cudaSuccess; }
const char* cudaGetErrorString(cudaError_t) { return "copy error"; }
cudaError_t cudaMemGetInfo(size_t* f, size_t* t) { *f = 1 << 20; *t = 2 << 20; return cudaSuccess; }

namespace halo::core {
static constexpr int64_t kSlotBytes = 64;
struct StubCache {
    int32_t res[3][2] = {{0, 1}, {2, 3}, {4, 5}};
    int live = 6;
    uint8_t data[6][64] = {};
    bool valid() const { return true; }
    bool segmented() const { return true; }
    int64_t mapped_bytes() const { return live * kSlotBytes; }
    int64_t full_bytes() const { return 6 * kSlotBytes; }
    int64_t slots_after_shrink(int64_t keep) const { return keep / kSlotBytes; }
    bool shrink(int64_t keep, std::string&) {
        live = (int) (keep / kSlotBytes);
        for (auto& row : res)
            for (auto& s : row)
                if (s >= live) s = -1;
        return true;
    }
    bool grow(int64_t want, std::string&) {
        live = (int) std::min<int64_t>(6, want / kSlotBytes);
        return true;
    }
    int32_t slot_of(int32_t l, int32_t e) const { return (l >= 0 && l < 3 && e >= 0 && e < 2) ? res[l][e] : -1; }
    bool slot_backed(int32_t s) const { return s >= 0 && s < live; }
    bool slot_backed_within(int32_t s, int64_t n) const { return s >= 0 && s < 6 && s < n; }
    uint64_t slot_capacity(int32_t) const { return (uint64_t) kSlotBytes; }
    uint8_t* device_slot(int32_t s) { return (s >= 0 && s < 6) ? data[s] : nullptr; }
    void evict(int32_t l, int32_t e) {
        if (l >= 0 && l < 3 && e >= 0 && e < 2) res[l][e] = -1;
    }
    bool fail_place = false;
    bool place_global(int32_t l, int32_t s, int32_t e) {
        if (fail_place || l < 0 || l >= 3 || e < 0 || e >= 2 || !slot_backed(s)) return false;
        res[l][e] = s;
        return true;
    }
};
struct StubSource {
    bool held[3][2] = {};
    uint64_t place_off[3][2] = {};
    std::vector<std::pair<uint64_t, uint64_t>> free;
    uint64_t next = 0;
    uint8_t ram[1 << 16] = {};
    uint8_t file[3][2][64] = {};
    StubSource() {
        for (int l = 0; l < 3; ++l)
            for (int e = 0; e < 2; ++e)
                for (int k = 0; k < 64; ++k) file[l][e][k] = (uint8_t) (1 + l * 41 + e * 13 + k);
    }
    const uint8_t* ram_place(int32_t l, int32_t e) const {
        return has_resident(l, e) ? ram + place_off[l][e] : nullptr;
    }
    bool equals_file(int32_t l, int32_t e, const uint8_t* bytes) const {
        return l >= 0 && l < 3 && e >= 0 && e < 2 && bytes != nullptr &&
               std::memcmp(file[l][e], bytes, 64) == 0;
    }
    bool complement_ready() const { return true; }
    bool has_resident(int32_t l, int32_t e) const { return l >= 0 && l < 3 && e >= 0 && e < 2 && held[l][e]; }
    const uint8_t* blob(int32_t l, int32_t e) { return file[l][e]; }
    bool home_release(int32_t l, int32_t e) {
        if (!has_resident(l, e)) return false;
        held[l][e] = false;
        place_off[l][e] = 0;
        return true;
    }
    uint64_t homes_bytes() const {
        uint64_t n = 0;
        for (auto& row : held)
            for (bool h : row)
                if (h) n += kSlotBytes;
        return n;
    }
    void homes_reclaim() {}
    uint8_t* spare_take(int32_t, uint64_t& off) {
        for (size_t i = 0; i < free.size(); ++i) {
            if (free[i].second == (uint64_t) kSlotBytes) {
                off = free[i].first;
                free.erase(free.begin() + (ptrdiff_t) i);
                return ram + off;
            }
        }
        off = next;
        next += kSlotBytes;
        return ram + off;
    }
    bool spare_land(int32_t l, int32_t out, uint64_t off) {
        if (l < 0 || l >= 3 || out < 0 || out >= 2 || has_resident(l, out)) return false;
        held[l][out] = true;
        place_off[l][out] = off;
        return true;
    }
    bool fail_release = false;
    bool spare_release(int32_t l, int32_t in) {
        if (!has_resident(l, in)) return false;
        if (fail_release) return false;
        held[l][in] = false;
        place_off[l][in] = 0;
        return true;
    }
    void spare_return(int32_t, uint64_t off) { free.emplace_back(off, (uint64_t) kSlotBytes); }
};
HOME_STATUS home_experts(StubSource& source, const StubCache&, const std::vector<ExpertHomePlace>& places,
                  const std::function<uint64_t(int32_t)>&, size_t* moved, std::string&) {
    if (moved) *moved = 0;
    for (const auto& p : places) {
        if (source.has_resident(p.layer, p.expert)) continue;
        source.held[p.layer][p.expert] = true;
        if (moved) ++*moved;
    }
    return HOME_OK;
}
}  // namespace halo::core

constexpr int kExperts = 2, kMtpLayer = kMoeLayers;
namespace core = halo::core;
struct Model {
    EVICTED_ALIAS
    core::StubCache expert_cache;
    core::StubSource expert_source;
    int planned_cache_layers = 3;
    std::vector<int32_t> slot_expert{0, 1, 0, 1, 0, 1};
    std::vector<int32_t> slot_layer{0, 0, 1, 1, 2, 2};
    std::vector<uint64_t> slot_stamp{0, 0, 0, 0, 0, 0};
    std::vector<float> expert_usage;
    std::vector<core::ExpertHomePlace> vram_evicted;
    std::vector<AdaptCandidate> adapt_cand_buf;
    ADAPT_VICTIMS_FIELD
    ADAPT_PLAN_SECTION
    std::vector<AdaptSwapPlan> adapt_plan_buf;
    int adapt_swaps = 2, adapt_swaps_left_ = 2, adapt_swaps_total_ = 0;
    bool adapt_multi = false, adapt_rate_seen = false;
    float adapt_target_multi = 0, adapt_target_single = 0, adapt_hit_rate_ema = 0;
    double adapt_host_ms = 0, adapt_finish_ms = 0;
    uint64_t use_clock = 0;
    cudaStream_t adapt_stream_ = &stream;
    int sessions = 1;
    int64_t free_floor_bytes_ = 64;
    std::vector<core::ExpertHomePlace> vrefill_pending;
    ADAPT_JOB_SECTION
    std::vector<AdaptJob> adapt_jobs_;
    uint64_t expert_blob_bytes(int32_t) const { return 64; }
    size_t reserve_bytes(int) const { return 64; }
    bool finish_pending_refills(std::string&) { return true; }
    bool refill_evicted_slots(std::string&) { return true; }
    bool refill_evicted_slots_async(std::string&) { return true; }
    SHRINK_DECL
    bool grow_expert_cache_to_free(std::string& err, GROW_LAZY_PARAM);
    void queue_proactive_swaps();
    bool finish_adapt_swaps(std::string& err, bool wait);
    PENDING_SECTION
    ADMIT_SECTION
};
'''

RESIZE_CASES = r'''
int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* msg) {
        if (!ok) {
            std::cerr << "FAIL: " << msg << '\n';
            ++failures;
        }
    };
    Model m;
    m.expert_usage.assign(6, 0.0f);
    CONFIGURE_VICTIMS
    std::string err;
    auto shrink = [&](Model& target, int64_t keep, std::string& error) -> bool {
        SHRINK_BODY
    };
    check(shrink(m, 4 * 64, err), "shrink to four slots");
    check(m.slot_expert[4] == -1 && m.slot_expert[5] == -1 && m.slot_layer[4] == -1 && m.slot_layer[5] == -1,
          "shrink clears the reverse mapping of unbacked slots");
    check(m.expert_cache.slot_of(2, 0) < 0 && m.expert_cache.slot_of(2, 1) < 0, "shrink retires residency");
    check(m.expert_source.has_resident(2, 0) && m.expert_source.has_resident(2, 1),
          "shrink moves tail experts to RAM");
    check(m.grow_expert_cache_to_free(err, LAZY_CALL), "lazy regrowth");
    check(m.slot_expert[4] == -1 && m.slot_expert[5] == -1 && m.slot_layer[4] == 2 && m.slot_layer[5] == 2,
          "lazy regrowth restores layer ownership without experts");
    check(m.expert_cache.place_global(2, 4, 1), "re-admit the displaced expert at slot 4");
    m.slot_expert[4] = 1;
    m.slot_layer[4] = 2;
    m.slot_stamp[4] = ++m.use_clock;
    check(m.expert_source.home_release(2, 1), "release the duplicate RAM home");
    m.expert_cache.evict(1, 1);
    m.slot_expert[3] = -1;
    m.slot_layer[3] = 1;
    for (float& u : m.expert_usage) u = 10.0f;
    m.expert_usage[5] = 0.0f;
    m.expert_usage[4] = 10.0f;
    m.expert_usage[3] = 9.0f;
    CONFIGURE_VICTIMS
    m.adapt_swaps = 2;
    m.adapt_swaps_left_ = 2;
    m.queue_proactive_swaps();
    check(m.adapt_jobs_.size() == 1, "one victim for the cold expert after regrowth");
    check(m.finish_adapt_swaps(err, true), "swap completes after shrink and regrowth");
    check(m.adapt_jobs_.empty() && err.empty(), "swap settled without error");
    if (!err.empty()) std::cerr << "  error: " << err << '\n';
    {
        Model d;
        d.expert_cache.res[0][1] = -1;
        d.slot_expert[2] = kPendingExpertSlot;
        d.slot_layer[2] = 0;
        d.expert_source.held[0][0] = true;
        d.adapt_jobs_.push_back({0, 1, 2, 0, 0, 1, true, false});
        std::string e2;
        check(!d.finish_adapt_swaps(e2, true) && e2.find("duplicate save") != std::string::npos,
              "duplicate old save reports an error");
        check(!d.expert_source.has_resident(0, 0) && d.slot_expert[2] == 1 && d.expert_cache.slot_of(0, 1) == 2,
              "duplicate old save drops both places and still places the incoming expert");
    }
    {
        Model d;
        d.expert_cache.live = 4;
        d.slot_expert[4] = kPendingExpertSlot;
        d.slot_layer[4] = 2;
        d.adapt_jobs_.push_back({2, 0, 4, -1, -1, 0, false, false});
        std::string e2;
        check(!d.finish_adapt_swaps(e2, true) && e2.find("cannot place an incoming expert") != std::string::npos,
              "unbacked slot reports a placement failure");
        check(d.slot_expert[4] == -1 && d.slot_layer[4] == -1, "failed placement leaves no pending reverse entry");
    }
    {
        Model r;
        r.expert_source.held[0][1] = true;
        r.slot_expert[2] = kPendingExpertSlot;
        r.slot_layer[2] = 0;
        r.adapt_jobs_.push_back({0, 1, 2, -1, -1, 0, false, false});
        std::string e2;
        check(r.finish_adapt_swaps(e2, true) && !r.expert_source.has_resident(0, 1) && r.slot_expert[2] == 1,
              "an incoming RAM place that appeared before completion is released");
    }
    {
        Model x;
        x.expert_cache.res[0][1] = -1;
        x.slot_expert[0] = 0;
        x.slot_layer[0] = 0;
        x.expert_source.held[0][1] = true;
        bool copied = false;
        bool queued = false;
        std::string e2;
        fail_copy_after = 1;
        copy_calls = 0;
        check(!x.admit_exchanged_slot(0, 0, 1, 0, 0, copied, &stream, &stream, nullptr, false, queued),
              "a failed new copy after the old save fails the admission");
        fail_copy_after = -1;
        check(!x.expert_source.has_resident(0, 0) && x.expert_cache.slot_of(0, 0) == 0 && !copied,
              "a failed new copy keeps the old cache mapping and releases the spare");
        Model y;
        y.expert_cache.res[0][1] = -1;
        y.slot_expert[0] = 0;
        y.slot_layer[0] = 0;
        y.expert_source.held[0][1] = true;
        y.expert_source.fail_release = true;
        copied = queued = false;
        check(y.admit_exchanged_slot(0, 0, 1, 0, 0, copied, &stream, &stream, nullptr, true, queued) && copied,
              "a failed spare release does not fail the admission after the copy landed");
        check(y.expert_cache.slot_of(0, 0) < 0 && y.expert_cache.slot_of(0, 1) == 0 && y.slot_layer[0] == 0 &&
              y.expert_source.has_resident(0, 1),
              "a failed spare release publishes the new mapping and keeps the safe duplicate");
    }
    {
        Model w;
        w.expert_usage.assign(6, 0.0f);
        for (int s = 0; s < 6; ++s) {
            const int l = (int) w.slot_layer[(size_t) s], e = (int) w.slot_expert[(size_t) s];
            std::memcpy(w.expert_cache.data[s], w.expert_source.file[l][e], 64);
        }
        std::string e2;
        check(shrink(w, 4 * 64, e2) && w.grow_expert_cache_to_free(e2, LAZY_CALL),
              "regrowth before the stale-slot byte check");
        std::memset(w.expert_cache.data[4], 0xEE, 64);
        std::memset(w.expert_cache.data[5], 0xEE, 64);
        check(w.expert_cache.place_global(2, 4, 1), "re-admit (2,1) at slot 4");
        std::memcpy(w.expert_cache.data[4], w.expert_source.file[2][1], 64);
        w.slot_expert[4] = 1;
        w.slot_layer[4] = 2;
        w.slot_stamp[4] = 5;
        w.slot_stamp[5] = 0;
        check(w.expert_source.home_release(2, 1), "release the duplicate RAM home");
        for (float& u : w.expert_usage) u = 10.0f;
        w.expert_usage[5] = 0.0f;
        CONFIGURE_VICTIMS_W
        w.adapt_swaps = 1;
        w.adapt_swaps_left_ = 1;
        w.queue_proactive_swaps();
        check(w.finish_adapt_swaps(e2, true), "swap finishes with the re-admitted expert");
        const uint8_t* place = w.expert_source.ram_place(2, 1);
        check(place != nullptr && w.expert_source.equals_file(2, 1, place),
              "saved expert RAM copy matches the file bytes");
    }
    {
        Model x;
        x.expert_cache.res[0][1] = -1;
        x.slot_expert[0] = 0;
        x.slot_layer[0] = 0;
        std::memcpy(x.expert_cache.data[0], x.expert_source.file[0][0], 64);
        x.expert_source.held[0][1] = true;
        x.expert_cache.fail_place = true;
        bool copied = false, queued = false;
        check(!x.admit_exchanged_slot(0, 0, 1, 0, 0, copied, &stream, &stream, nullptr, true, queued),
              "failed placement rejects the exchange");
        check(x.expert_cache.slot_of(0, 0) < 0 && x.slot_expert[0] == -1 && x.slot_layer[0] == -1,
              "failed exchange clears the slot reverse entry");
        const uint8_t* old_place = x.expert_source.ram_place(0, 0);
        check(old_place != nullptr && x.expert_source.equals_file(0, 0, old_place),
              "old expert keeps a valid RAM copy after failed placement");
    }
    {
        Model x;
        x.expert_cache.res[0][1] = -1;
        x.slot_expert[0] = 0;
        x.slot_layer[0] = 0;
        x.expert_cache.fail_place = true;
        bool copied = false, queued = false;
        check(!x.admit_exchanged_slot(0, 0, 1, 0, 0, copied, &stream, &stream, nullptr, true, queued),
              "failed placement rejects the non-resident exchange");
        check(x.expert_cache.slot_of(0, 0) < 0 && !x.expert_source.has_resident(0, 0),
              "old expert has no slot and no RAM copy after failed placement");
        const uint8_t* file = x.expert_source.blob(0, 0);
        check(file != nullptr && x.expert_source.equals_file(0, 0, file),
              "old expert stays readable from the file source");
    }
    {
        Model c;
        c.expert_usage.assign(6, 0.0f);
        auto usable = [&] {
            int n = 0;
            for (int s = 0; s < 6; ++s)
                if (c.expert_cache.slot_backed(s) && c.slot_expert[(size_t) s] == -1 &&
                    c.slot_layer[(size_t) s] >= 0 && c.expert_cache.slot_capacity(s) >= 64)
                    ++n;
            return n;
        };
        std::string e2;
        check(usable() == 0, "full cache starts with no free slot");
        check(shrink(c, 4 * 64, e2) && c.grow_expert_cache_to_free(e2, LAZY_CALL),
              "first shrink and regrowth");
        check(usable() == 2, "first regrowth recovers two usable slots");
        check(shrink(c, 3 * 64, e2) && c.grow_expert_cache_to_free(e2, LAZY_CALL),
              "second shrink and regrowth");
        check(usable() == 3, "second regrowth recovers the third usable slot");
        for (int round = 0; round < 4; ++round) {
            check(shrink(c, 4 * 64, e2) && c.grow_expert_cache_to_free(e2, LAZY_CALL),
                  "repeated shrink and regrowth");
            check(usable() == 3, "repeated regrowth keeps all free slots usable");
        }
    }
    if (!failures) std::puts("PASS: shrink, regrow and swap sequence");
    return failures != 0;
}
'''

MODEL = (ROOT / 'src/models/mistral5/model.cpp').read_text()
args = sys.argv[2:]
base = '--base' in args
resize_model = Path(args[args.index('--resize-model') + 1]) if '--resize-model' in args else None
if resize_model is not None:
    MODEL = resize_model.read_text()


def run_first():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / 'swap.cpp'
        exe = src.with_suffix('')
        src.write_text(STUBS + section('    struct AdaptSwapPlan {', '    int adapt_every =')
                       + section('    void queue_proactive_swaps();', '    struct PlacementSlot {')
                       + '    std::vector<AdaptJob> adapt_jobs_; std::vector<halo::core::ExpertHomePlace> vrefill_pending;\n'
                       + section('    bool finish_adapt_swaps(', '    int layer_owned_slots(')
                       + section('    bool pending_expert(', '    size_t reserve_bytes(') + '};\n'
                       + section('void Model::queue_proactive_swaps()', 'bool Model::finish_pending_refills(') + CASES)
        subprocess.run([sys.argv[1], '-std=c++20', '-Wall', '-Wextra', '-Werror', '-I', ROOT / 'src',
                        '-I', ROOT / 'include', src, '-o', exe], check=True)
        return subprocess.run([exe]).returncode


def run_resize():
    fixture = RESIZE_STUBS
    cases = RESIZE_CASES
    if base:
        fixture = fixture.replace('EVICTED_ALIAS', 'using EvictedSlot = core::ExpertHomePlace;')
        fixture = fixture.replace('ADAPT_VICTIMS_FIELD', 'std::vector<AdaptVictim> adapt_victim_buf;')
    else:
        fixture = fixture.replace('EVICTED_ALIAS', '')
        fixture = fixture.replace('ADAPT_VICTIMS_FIELD', 'AdaptVictims adapt_victim_buf;')
    fixture = fixture.replace('ADAPT_JOB_SECTION', section('    struct RefillJob {', '    struct PlacementSlot {'))
    fixture = fixture.replace('ADAPT_PLAN_SECTION',
                              section('    struct AdaptSwapPlan {', '    std::vector<AdaptCandidate> adapt_cand_buf;'))
    fixture = fixture.replace('PENDING_SECTION', section('    bool pending_expert(', '    size_t reserve_bytes('))
    fixture = fixture.replace('ADMIT_SECTION', section('    bool admit_exchanged_slot(', '    bool refill_evicted_slots('))
    if base:
        fixture = fixture.replace('GROW_LAZY_PARAM', 'bool async_refill, bool lazy_refill')
        fixture = fixture.replace('HOME_STATUS', 'bool')
        fixture = fixture.replace('HOME_OK', 'true')
        fixture = fixture.replace(
            'SHRINK_DECL', 'bool shrink_expert_cache(int64_t keep_bytes, std::string& err);')
        cases = cases.replace('LAZY_CALL', 'false, true')
        cases = cases.replace('CONFIGURE_VICTIMS_W', '')
        cases = cases.replace('CONFIGURE_VICTIMS', '')
        cases = cases.replace('SHRINK_BODY', 'return target.shrink_expert_cache(keep, error);')
    else:
        fixture = fixture.replace('GROW_LAZY_PARAM', 'bool lazy_refill = false')
        fixture = fixture.replace('HOME_STATUS', 'HomeStatus')
        fixture = fixture.replace('HOME_OK', 'HomeStatus::Ok')
        fixture = fixture.replace('SHRINK_DECL', 'Result shrink_expert_cache(int64_t keep_bytes);')
        cases = cases.replace('LAZY_CALL', 'true')
        cases = cases.replace('CONFIGURE_VICTIMS_W', 'w.adapt_victim_buf.configure({64, 64, 64});')
        cases = cases.replace('CONFIGURE_VICTIMS', 'm.adapt_victim_buf.configure({64, 64, 64});')
        cases = cases.replace(
            'SHRINK_BODY',
            'auto result = target.shrink_expert_cache(keep);\n'
            '        error = result.message;\n'
            '        return result.ok();')
    shrink_start = 'bool Model::shrink_expert_cache(' if base else 'Result Model::shrink_expert_cache('
    body = (fixture + section(shrink_start, 'size_t Model::release_resident_homes()')
            + section('bool Model::grow_expert_cache_to_free(', 'void Model::queue_proactive_swaps()')
            + section('void Model::queue_proactive_swaps()', 'bool Model::finish_pending_refills(')
            + cases)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / 'resize_swap.cpp'
        exe = src.with_suffix('')
        src.write_text(body)
        subprocess.run([sys.argv[1], '-std=c++20', '-Wall', '-Wextra', '-Werror', '-I', ROOT / 'src',
                        '-I', ROOT / 'include', src, '-o', exe], check=True)
        return subprocess.run([exe]).returncode


rc = 0
if resize_model is None:
    rc = run_first()
rc = run_resize() or rc
sys.exit(rc)
