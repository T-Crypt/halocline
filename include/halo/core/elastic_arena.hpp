// include/halo/core/elastic_arena.hpp - equal VMM-backed arrays that grow and shrink in whole granules.
//
// This is the byte-granular form of the elastic KV arena.  Each array reserves its maximum address range once;
// map() backs more of every array from the host's requested byte size (rounded up to the driver allocation
// granularity), and unmap() gives back the tail extents.  Addresses never move, so captured graphs and kernel
// arguments remain valid across map/unmap.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace halo::core {

class ElasticArena {
public:
    ElasticArena() = default;
    ~ElasticArena();
    ElasticArena(const ElasticArena&) = delete;
    ElasticArena& operator=(const ElasticArena&) = delete;

    /// Reserves `arrays` equal address ranges of `max_bytes` each.  Nothing is backed yet.
    bool open(int arrays, uint64_t max_bytes, std::string& err);
    void close();
    bool valid() const { return !arrays_.empty(); }
    int arrays() const { return (int) arrays_.size(); }
    uint8_t* array(size_t i) const {
        return i < arrays_.size() ? arrays_[i].base : nullptr;
    }

    uint64_t max_bytes() const { return max_bytes_; }
    /// The common backed prefix of every array.
    uint64_t mapped_bytes() const {
        if (arrays_.empty()) return 0;
        uint64_t n = arrays_[0].mapped;
        for (const Array& a : arrays_) n = std::min(n, a.mapped);
        return n;
    }
    /// VRAM backing all arrays now.
    uint64_t total_mapped_bytes() const;
    /// VRAM that map(bytes) would add across all arrays (0 when covered already).
    uint64_t grow_bytes_for(uint64_t bytes) const;

    /// Backs at least the first `bytes` of every array.  `zero` zeroes each array's newly backed range and waits
    /// for it, as a fresh cache page must read as zero.  On failure, this call's new mappings are rolled back
    /// after a device sync; if rollback cannot complete, `err` reports the incomplete rollback.
    bool map(uint64_t bytes, bool zero, std::string& err);
    /// Releases every backing extent that starts at or after `keep_bytes` (rounded up to a granule).
    /// Waits for the device before releasing.  On a driver failure, the other arrays still release what they can
    /// and mapped_bytes() reports the common backed prefix.
    bool unmap(uint64_t keep_bytes, std::string& err);

private:
    struct Extent {
        uint64_t off = 0;
        uint64_t bytes = 0;
        unsigned long long handle = 0;
    };
    struct Array {
        uint8_t* base = nullptr;
        uint64_t mapped = 0;
        uint64_t ready = 0;   // prefix accepted by a completed map; zeroed when requested
        std::vector<Extent> extents;
    };

    std::vector<Array> arrays_;
    uint64_t max_bytes_ = 0;
    uint64_t reserved_ = 0;
    uint64_t gran_ = 0;
};

}  // namespace halo::core
