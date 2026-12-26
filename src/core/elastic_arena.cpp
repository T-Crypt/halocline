// src/core/elastic_arena.cpp - see include/halo/core/elastic_arena.hpp.
#include "halo/core/elastic_arena.hpp"
#include "halo/core/vmm.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace halo::core {
namespace {
uint64_t round_up(uint64_t n, uint64_t a) { return a > 0 ? (n + a - 1) / a * a : n; }
}  // namespace

ElasticArena::~ElasticArena() { close(); }

bool ElasticArena::open(int arrays, uint64_t max_bytes, std::string& err) {
    close();
    if (arrays <= 0 || max_bytes == 0) {
        err = "ElasticArena: empty layout";
        return false;
    }
    if (!vmm::supported() || (gran_ = vmm::granularity()) == 0) {
        err = "ElasticArena: elastic VRAM needs the driver's virtual memory management, which this GPU or driver "
              "does not offer";
        return false;
    }
    max_bytes_ = max_bytes;
    reserved_ = round_up(max_bytes, gran_);
    arrays_.reserve((size_t) arrays);
    for (int i = 0; i < arrays; ++i) {
        Array a;
        a.base = vmm::reserve(reserved_);
        if (a.base == nullptr) {
            err = "ElasticArena: cannot reserve the address range";
            close();
            return false;
        }
        arrays_.push_back(std::move(a));
    }
    return true;
}

void ElasticArena::close() {
    if (!arrays_.empty()) cudaDeviceSynchronize();
    for (Array& a : arrays_) {
        for (const Extent& x : a.extents) (void) vmm::unmap(a.base + x.off, x.bytes, x.handle);
        vmm::release_range(a.base, reserved_);
    }
    arrays_.clear();
    max_bytes_ = 0;
    reserved_ = 0;
    gran_ = 0;
}

uint64_t ElasticArena::total_mapped_bytes() const {
    uint64_t n = 0;
    for (const Array& a : arrays_) n += a.mapped;
    return n;
}

uint64_t ElasticArena::grow_bytes_for(uint64_t bytes) const {
    if (arrays_.empty()) return 0;
    const uint64_t want = std::min(reserved_, round_up(bytes, gran_));
    uint64_t total = 0;
    for (const Array& a : arrays_)
        if (want > a.mapped) total += want - a.mapped;
    return total;
}

bool ElasticArena::map(uint64_t bytes, bool zero, std::string& err) {
    if (arrays_.empty()) {
        err = "ElasticArena::map: arena is not open";
        return false;
    }
    const uint64_t want = std::min(reserved_, round_up(bytes, gran_));
    const uint64_t chunk = std::max<uint64_t>(gran_, (512ull << 20) / gran_ * gran_);
    std::vector<size_t> before_extents;
    std::vector<uint64_t> before_mapped;
    before_extents.reserve(arrays_.size());
    before_mapped.reserve(arrays_.size());
    for (const Array& a : arrays_) {
        before_extents.push_back(a.extents.size());
        before_mapped.push_back(a.mapped);
    }
    const auto rollback = [&](std::string& why) {
        bool added = false;
        for (size_t i = 0; i < arrays_.size(); ++i)
            if (arrays_[i].extents.size() > before_extents[i]) added = true;
        if (!added) return true;
        if (cudaDeviceSynchronize() != cudaSuccess) {
            why = std::string("device sync failed before rollback: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        bool complete = true;
        for (size_t i = 0; i < arrays_.size(); ++i) {
            Array& a = arrays_[i];
            while (a.extents.size() > before_extents[i]) {
                const Extent x = a.extents.back();
                const vmm::UnmapResult u = vmm::unmap(a.base + x.off, x.bytes, x.handle);
                if (!u.unmapped) {
                    if (why.empty()) why = "the driver refused to unmap a rollback extent";
                    complete = false;
                    break;
                }
                a.extents.pop_back();
                a.mapped = a.extents.empty() ? 0 : a.extents.back().off + a.extents.back().bytes;
                if (!u.released) {
                    if (why.empty()) why = "a rollback extent was unmapped but its handle release failed";
                    complete = false;
                }
            }
        }
        return complete;
    };
    const auto fail = [&](std::string message) {
        std::string rollback_err;
        if (!rollback(rollback_err)) message += "; rollback incomplete: " + rollback_err;
        err = std::move(message);
        return false;
    };
    bool any = false;
    for (Array& a : arrays_) {
        if (want <= a.mapped) continue;
        while (a.mapped < want) {
            const uint64_t len = std::min(chunk, want - a.mapped);
            const unsigned long long h = vmm::map(a.base + a.mapped, len);
            if (h == 0) {
                (void) cudaGetLastError();
                return fail("ElasticArena: the driver has no VRAM for another mapping");
            }
            a.extents.push_back({a.mapped, len, h});
            a.mapped += len;
        }
        any = true;
    }
    if (zero && any) {
        for (size_t i = 0; i < arrays_.size(); ++i) {
            Array& a = arrays_[i];
            if (want <= before_mapped[i]) continue;
            if (cudaMemset(a.base + before_mapped[i], 0, (size_t) (want - before_mapped[i])) != cudaSuccess)
                return fail(std::string("ElasticArena: zeroing new bytes failed: ") +
                            cudaGetErrorString(cudaGetLastError()));
        }
        if (cudaDeviceSynchronize() != cudaSuccess)
            return fail(std::string("ElasticArena: zeroing new bytes failed: ") +
                        cudaGetErrorString(cudaGetLastError()));
    }
    return true;
}

bool ElasticArena::unmap(uint64_t keep_bytes, std::string& err) {
    if (arrays_.empty()) return true;
    const uint64_t keep = std::min(reserved_, round_up(keep_bytes, gran_));
    bool synced = false;
    bool ok = true;
    for (Array& a : arrays_) {
        while (!a.extents.empty() && a.extents.back().off >= keep) {
            if (!synced) {
                if (cudaDeviceSynchronize() != cudaSuccess) {
                    err = std::string("ElasticArena: the device failed before the arena shrank: ") +
                          cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                synced = true;
            }
            const Extent x = a.extents.back();
            const vmm::UnmapResult u = vmm::unmap(a.base + x.off, x.bytes, x.handle);
            if (!u.unmapped) {
                if (ok) err = "ElasticArena: the driver refused to release a mapping";
                ok = false;
                break;
            }
            a.extents.pop_back();
            a.mapped = a.extents.empty() ? 0 : a.extents.back().off + a.extents.back().bytes;
            if (!u.released && ok) {
                err = "ElasticArena: a mapping was unmapped but its handle release failed";
                ok = false;
            }
        }
    }
    return ok;
}

}  // namespace halo::core
