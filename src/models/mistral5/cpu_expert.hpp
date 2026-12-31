#pragma once

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <span>
#include <vector>

namespace halo::models::mistral5 {

template <class T>
struct Aligned64 {
    using value_type = T;
    template <class U>
    struct rebind {
        using other = Aligned64<U>;
    };
    Aligned64() noexcept = default;
    template <class U>
    Aligned64(const Aligned64<U>&) noexcept {}
    T* allocate(size_t n) {
        if (n == 0) return nullptr;
        const size_t bytes = ((n * sizeof(T) + 63) / 64) * 64;
        void* p = std::aligned_alloc(64, bytes);
        if (p == nullptr) throw std::bad_alloc();
        return static_cast<T*>(p);
    }
    void deallocate(T* p, size_t) noexcept { std::free(p); }
    template <class U>
    bool operator==(const Aligned64<U>&) const noexcept { return true; }
    template <class U>
    bool operator!=(const Aligned64<U>&) const noexcept { return false; }
};

using AlignedFloatVector = std::vector<float, Aligned64<float>>;
using AlignedU16Vector = std::vector<uint16_t, Aligned64<uint16_t>>;

inline constexpr int kCpuHostEntries = 8192;
inline constexpr int kCpuMaxRows = 512;

class CpuExpertPool;

bool cpu_expert_usable();
void cpu_mxfp4_expert_once(const uint8_t* blob, const float* x, const int32_t* rows, int n, float* out);
/// Reorders one expert blob's MXFP4 W_down into the lossless column-major layout used by CPU and GPU sparse
/// projection. The W1 region and total blob size stay unchanged.
void mxfp4_permute_down_colmajor_host(uint8_t* blob);
/// Median time of one MXFP4 expert batch through `pool` (for PROBE rates).
double cpu_mxfp4_probe_us(CpuExpertPool& pool, const uint8_t* const* blobs, size_t n_blobs, int entries);

inline constexpr int kCpuNativeXqBytes = 3 * 292;   // Q8_K row for 768 inputs
inline constexpr int kCpuNativeHqBytes = 16 * 292;  // Q8_K row for 4096 hidden

struct CpuNativeFmt {
    int w1_type = 0;
    int w2_type = 0;
    size_t w1_row_bytes = 0;
    size_t w2_row_bytes = 0;
    size_t w1_bytes = 0;
    const uint8_t* xq = nullptr;
};

bool cpu_native_iq_supported(int w1_type, int w2_type);
bool cpu_native_quant_x(const float* x, int n, uint8_t* dst);

struct CpuGroup {
    const uint8_t* blob;
    const int32_t* rows;
    int n;
    float* out;
    float* h;
    uint8_t* hq;  // native: kCpuNativeHqBytes per token
};

struct CpuTiles {
    int w1;
    int w2;
};

inline constexpr CpuTiles native_decode_tiles(int up, int down, int groups, bool device_plan) {
    if (up == 21 && down == 18 && groups >= 12) return {1024, 64};
    return {groups >= (device_plan ? 8 : 16) ? 512 : 256, 64};
}

/// Persistent host workers for MXFP4 and native IQ routed experts whose weights are missing from VRAM.
class CpuExpertPool {
public:
    explicit CpuExpertPool(int workers = 0, bool enabled = true);
    ~CpuExpertPool();
    CpuExpertPool(const CpuExpertPool&) = delete;
    CpuExpertPool& operator=(const CpuExpertPool&) = delete;

    bool usable() const;
    int workers() const;
    int active_workers() const;
    void set_active_workers(int workers);
    void set_colmajor_down(bool enabled);
    bool colmajor_down() const;
    /// The groups and their buffers must stay valid until wait() returns. Each group releases W2 after its last W1 tile.
    bool start(std::span<const CpuGroup> groups, CpuTiles tiles, const float* x);
    bool start_native(std::span<const CpuGroup> groups, CpuTiles tiles, const CpuNativeFmt& fmt);
    /// Executes outstanding work and waits for the workers that joined this batch.
    void wait();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace halo::models::mistral5
