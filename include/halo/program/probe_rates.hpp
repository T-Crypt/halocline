// include/halo/program/probe_rates.hpp - the engine's `PROBE rates` serve command: it measures this machine's
// transfer and compute rates inside the loaded engine and prints one result block.
//
// It runs between requests and leaves the engine as it found it: no tier, cache, KV or RNG is touched, the CPU pool's
// active worker count is restored, and every buffer it allocates is freed before it returns.  A model supplies its
// expert format and its RAM-resident blobs.
#pragma once

#include "halo/core/on_device.hpp"
#include "halo/kernels/cpu/native_expert.hpp"
#include "halo/kernels/cpu/pool.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace halo::program {

struct ProbeEnv {
    kernels::cpu::ExpertPool* pool = nullptr;   ///< the engine's native CPU pool (idle between requests)
    int host_workers = 0, host_active_workers = 0, p_cores = 0, e_cores = 0;
    bool host_hybrid = false;
    /// A model with its own CPU pool supplies this instead of `pool`. It returns the new active count.
    std::function<int(int)> set_host_workers;
    std::function<const uint8_t*(int64_t layer, int64_t expert)> ram_blob;   ///< a RAM-resident blob, or null
    std::vector<kernels::cpu::NativeFmt> fmt;   ///< [layer] the expert format; empty: none the steps can run
    /// A model with its own expert format sets its blob size and optional CPU expert probe hook.
    size_t blob_bytes = 0;
    std::string blob_format;
    std::function<double(int entries, const uint8_t* const* blobs, size_t n_blobs)> cpu_expert_median_us;
    int64_t n_layers = 0, n_expert = 0;
    int top_k = 10;                             ///< routed experts per token
};

/// Measures hardware facts, each PCIe link both ways, GPU memory bandwidth, host memory bandwidth by CPU worker
/// count, the CPU expert rate, and the copy cost into the card.  Writes
/// the block to `out` as lines `PROBE <section> key=value ...` from `PROBE begin rates` to `PROBE end ms=<wall>`.
/// False (with `err`) only when nothing could be measured; a step that cannot run says so in the block.
bool probe_rates(const ProbeEnv& env, std::FILE* out, std::string& err);

using ProbeClock = std::chrono::steady_clock;
inline double us_since(ProbeClock::time_point t0) {
    return std::chrono::duration<double, std::micro>(ProbeClock::now() - t0).count();
}

struct DevBuf {
    void* p = nullptr;
    int dev = 0;
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    bool alloc(int d, size_t n) {
        dev = d;
        core::OnDevice od(d);
        if (cudaMalloc(&p, n) == cudaSuccess) return true;
        (void) cudaGetLastError();
        p = nullptr;
        return false;
    }
    ~DevBuf() {
        if (p == nullptr) return;
        core::OnDevice od(dev);
        cudaFree(p);
    }
};

struct HostBuf {
    void* p = nullptr;
    HostBuf() = default;
    HostBuf(const HostBuf&) = delete;
    HostBuf& operator=(const HostBuf&) = delete;
    bool alloc(size_t n, unsigned flags) {
        if (cudaHostAlloc(&p, n, flags) == cudaSuccess) {
            std::memset(p, 0, n);
            return true;
        }
        (void) cudaGetLastError();
        p = nullptr;
        return false;
    }
    ~HostBuf() { if (p != nullptr) cudaFreeHost(p); }
};

struct Stream {
    cudaStream_t s = nullptr;
    int dev = 0;
    Stream() = default;
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    bool make(int d) {
        dev = d;
        core::OnDevice od(d);
        return cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess;
    }
    ~Stream() {
        if (s == nullptr) return;
        core::OnDevice od(dev);
        cudaStreamSynchronize(s);
        cudaStreamDestroy(s);
    }
};

}  // namespace halo::program
