#pragma once

#include <cstdint>
#include <cstdlib>
#include <memory>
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

struct CpuTask {
    const uint8_t* blob = nullptr;
    const float* x = nullptr;
    const int32_t* rows = nullptr;
    int n = 0;
    int row0 = 0;
    int row1 = 0;
    float* h = nullptr;
    float* out = nullptr;
    int group = 0;
    uint8_t* hq = nullptr;  // native: kCpuNativeHqBytes per token
};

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
    /// Starts the w1 tasks, waits for all workers at the w1/w2 barrier, then runs the w2 tasks.
    /// Returns at once. The task vectors and the task data and buffers they reference must stay
    /// valid until wait() returns.
    void start(const std::vector<CpuTask>& w1, const std::vector<CpuTask>& w2);
    /// Same start/wait contract as start(), for native IQ W1 + clamped-ReLU^2 + W2 tasks.
    void start_native(const CpuNativeFmt& fmt, const std::vector<CpuTask>& w1, const std::vector<CpuTask>& w2);
    /// Waits until every worker has finished the jobs from the last start().
    void wait();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace halo::models::mistral5
