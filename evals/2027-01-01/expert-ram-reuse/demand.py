"""Exercise the host-only RAM-demand part of shrink_expert_cache."""
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path.cwd()
MODEL = ROOT / "src/models/mistral5/model.cpp"
source = MODEL.read_text()
start = source.index("bool Model::shrink_expert_cache(int64_t keep_bytes, std::string& err)")
end = source.index("size_t Model::release_resident_homes()", start)
shrink = source[start:end]

FIXTURE = r'''
#include <algorithm>
#include <cstdint>
#include <map>
#include <functional>
#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace halo::core {
struct ExpertHomePlace {
    int32_t layer;
    int32_t expert;
    int32_t slot;
};

struct ExpertCache {
    int64_t slots_after_shrink(int64_t) const { return 2; }
    int32_t slot_of(int32_t layer, int32_t expert) const { return layer * 2 + expert; }
    bool slot_backed_within(int32_t slot, int64_t) const {
        return slot == 0 || slot == 2;
    }
    bool slot_backed(int32_t) const { return true; }
    bool shrink(int64_t, std::string&) { return false; }
    void evict(int32_t, int32_t) {}
};

struct Homes {
    std::set<int> held;
    std::set<int> released;
    size_t free_count = 0;
    uint64_t free_bytes = 0;

    bool has_resident(int32_t layer, int32_t expert) const {
        return held.count(layer * 2 + expert) != 0;
    }
    bool home_release(int32_t layer, int32_t expert) {
        const int key = layer * 2 + expert;
        if (!held.erase(key)) return false;
        released.insert(key);
        return true;
    }
    uint64_t homes_bytes() const {
        uint64_t total = 0;
        for (int key : held) total += key < 2 ? 4096 : 8192;
        return total;
    }
    size_t free_home_places(uint64_t bytes) const {
        return bytes == free_bytes ? free_count : 0;
    }
    void homes_reclaim() {}
};

std::set<int> seen_homes;
std::set<int> seen_released;
std::vector<int> seen_places;
uint64_t seen_bytes = 0;
bool called = false;

bool home_experts(Homes& h, ExpertCache&, const std::vector<ExpertHomePlace>& places,
                  const std::function<uint64_t(int32_t)>&, size_t*, std::string& err) {
    called = true;
    seen_homes = h.held;
    seen_released = h.released;
    seen_bytes = h.homes_bytes();
    for (const auto& p : places) seen_places.push_back(p.slot);
    err = "stop before unmap";
    return false;
}
}
namespace core = halo::core;
namespace halo::log {
template <typename... Args>
void info(Args&&...) {}
}

constexpr int kExperts = 2;
struct Model {
    core::ExpertCache expert_cache;
    core::Homes expert_source;
    int planned_cache_layers = 2;
    std::vector<int> slot_expert{0, 1, 0, 1};
    std::vector<int> slot_layer{0, 0, 1, 1};
    std::vector<core::ExpertHomePlace> vram_evicted;
    uint64_t expert_blob_bytes(int32_t layer) const { return layer == 0 ? 4096 : 8192; }
    bool shrink_expert_cache(int64_t keep_bytes, std::string& err);
};
'''

CASES = r'''
bool run_case(const char* name, std::set<int> initial, size_t free_count,
              uint64_t free_bytes, const std::set<int>& expected) {
    Model m;
    m.expert_source.held = initial;
    m.expert_source.free_count = free_count;
    m.expert_source.free_bytes = free_bytes;
    core::seen_homes.clear();
    core::seen_released.clear();
    core::seen_places.clear();
    core::seen_bytes = 0;
    core::called = false;
    std::string err;
    const bool result = m.shrink_expert_cache(8192, err);
    if (result || !core::called) {
        std::cerr << name << ": home_experts was not reached\n";
        return false;
    }
    const std::vector<int> places{1, 3};
    if (core::seen_places != places) {
        std::cerr << name << ": unexpected eviction places\n";
        return false;
    }
    if (core::seen_homes != expected) {
        std::cerr << name << ": wrong homes at home_experts\n";
        return false;
    }
    std::set<int> released;
    for (int key : initial)
        if (!expected.count(key)) released.insert(key);
    if (core::seen_released != released) {
        std::cerr << name << ": wrong released homes\n";
        return false;
    }
    uint64_t expected_bytes = 0;
    for (int key : expected) expected_bytes += key < 2 ? 4096 : 8192;
    if (core::seen_bytes != expected_bytes) {
        std::cerr << name << ": wrong homes_bytes at home_experts\n";
        return false;
    }
    return true;
}

int main() {
    int failures = 0;
    failures += !run_case("small spare satisfies small missing home", {0, 3}, 1, 4096, {0, 3});
    failures += !run_case("no missing home preserves warm duplicate", {0, 1, 3}, 0, 0, {0, 1, 3});
    failures += !run_case("small spare cannot satisfy large home", {1, 2}, 1, 4096, {1});
    failures += !run_case("large spare cannot satisfy small home", {0, 3}, 1, 8192, {3});
    if (!failures) std::cout << "RAM demand fixture PASS\n";
    return failures != 0;
}
'''

with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp) / "demand.cpp"
    src.write_text(FIXTURE + shrink + CASES)
    exe = src.with_suffix("")
    subprocess.run(["c++", "-std=c++20", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)], check=True)
    sys.exit(subprocess.run([str(exe)]).returncode)
