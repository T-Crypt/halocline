// The layered expert cache's physical slot order interleaves the layers, so a segmented shrink gives back the
// tail of every layer's quota instead of whole layers.  Logical slot ranges stay contiguous and stable.
#include "halo/core/expert_cache.hpp"
#include "halo/core/vmm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace {
int fail(const char* what, const std::string& err = "") {
    std::fprintf(stderr, "FAIL %s %s\n", what, err.c_str());
    return 1;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    if (!halo::core::vmm::supported()) {
        std::puts("virtual memory management unavailable: skipped");
        return 77;
    }
    const int64_t gran = (int64_t) halo::core::vmm::granularity();
    const int64_t blob = 1ll << 20;
    const std::vector<int32_t> layer_slots = {4, 4, 4, 4};
    int total = 0;
    for (int32_t v : layer_slots) total += v;
    halo::core::ExpertCache c;
    c.set_segment_bytes(gran);
    std::string err;
    if (!c.open_layered(layer_slots, 64, blob, err)) {
        if (err.find("virtual memory management") != std::string::npos) {
            std::printf("skipped: %s\n", err.c_str());
            return 77;
        }
        return fail("open layered", err);
    }
    std::vector<uint8_t*> original((size_t) total);
    for (int i = 0; i < total; ++i) {
        original[(size_t) i] = c.device_slot(i);
        if (original[(size_t) i] == nullptr) return fail("device_slot null");
        std::vector<uint8_t> data((size_t) blob);
        std::fill(data.begin(), data.end(), (uint8_t) (i * 11 + 3));
        if (cudaMemcpy(original[(size_t) i], data.data(), data.size(), cudaMemcpyHostToDevice) != cudaSuccess)
            return fail("fill slot");
    }
    const int64_t full_bytes = c.full_bytes();
    const int64_t half_live = c.slots_after_shrink(full_bytes / 2);
    int backed_in_half = 0;
    for (int i = 0; i < total; ++i)
        if (c.slot_backed_within(i, half_live)) ++backed_in_half;
    if (backed_in_half != half_live) return fail("slot_backed_within counts the physical live prefixes");
    if (!c.shrink(full_bytes / 2, err)) return fail("shrink half", err);
    const int64_t live = c.slots();
    if (live != total / 2) return fail("shrink slot count");
    for (int i = 0; i < total; ++i)
        if (c.slot_backed_within(i, live) != c.slot_backed(i))
            return fail("slot_backed_within matches the live slot set");
    for (size_t l = 0; l < layer_slots.size(); ++l) {
        int64_t lo = 0, hi = 0;
        c.layer_slot_range((int64_t) l, lo, hi);
        if (hi - lo != 2) return fail("shrink does not leave two slots per layer");
        for (int64_t s = lo; s < hi; ++s)
            if (!c.slot_backed((int32_t) s)) return fail("live layer range has an unbacked slot");
        for (int64_t s = hi; s < lo + layer_slots[l]; ++s)
            if (c.slot_backed((int32_t) s)) return fail("unbacked tail slot reported backed");
    }
    // The surviving logical slots keep their addresses and bytes; the tail slots cannot be placed.
    for (int i = 0; i < total; ++i) {
        if (!c.slot_backed(i)) continue;
        if (c.device_slot(i) != original[(size_t) i]) return fail("address moved after shrink");
        std::vector<uint8_t> got((size_t) blob);
        if (cudaMemcpy(got.data(), c.device_slot(i), got.size(), cudaMemcpyDeviceToHost) != cudaSuccess)
            return fail("read kept slot");
        for (uint8_t x : got)
            if (x != (uint8_t) (i * 11 + 3)) return fail("kept slot bytes changed");
    }
    for (size_t l = 0; l < layer_slots.size(); ++l) {
        int64_t lo = 0, hi = 0;
        c.layer_slot_range((int64_t) l, lo, hi);
        if (c.place((int64_t) l, (int32_t) lo, 1) == false) return fail("place on a backed slot");
        if (c.place((int64_t) l, (int32_t) (lo + layer_slots[l] - 1), 2)) return fail("place on an unbacked slot");
    }
    if (!c.grow(c.full_bytes(), err)) return fail("grow", err);
    if (c.slots() != total) return fail("grow slot count");
    for (int i = 0; i < total; ++i) {
        if (!c.slot_backed(i)) return fail("slot unbacked after grow");
        if (c.device_slot(i) != original[(size_t) i]) return fail("address moved after grow");
    }
    c.close();
    std::puts("expert cache layered shrink/grow: all layers keep their live prefix and addresses");
    return 0;
}
