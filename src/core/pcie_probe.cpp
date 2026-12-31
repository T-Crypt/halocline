// src/core/pcie_probe.cpp - shared PCIe host-to-device bandwidth probe (see include/halo/core/pcie_probe.hpp).
#include "halo/core/pcie_probe.hpp"

#include "halo/platform/system.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace halo::core {
namespace {

void read_sysfs_line(const char* path, char* out, size_t cap) {
    out[0] = 0;
    std::FILE* f = std::fopen(path, "rb");
    if (f == nullptr) return;
    if (std::fgets(out, (int) cap, f) == nullptr) out[0] = 0;
    std::fclose(f);
    char* nl = std::strchr(out, '\n');
    if (nl != nullptr) *nl = 0;
}

struct LinkReport {
    std::string text = "?";
    double running_gt = -1.0;
    double max_gt = -1.0;
    int running_width = 0;
    int max_width = 0;
};

LinkReport read_link_report() {
    LinkReport r;
    char bus[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetPCIBusId(bus, sizeof bus, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return r;
    }
    const std::string dir = halo::platform::pci_device_dir(bus);
    if (dir.empty()) return r;
    const char* state[2] = {"current", "max"};
    for (int i = 0; i < 2; ++i) {
        char speed[32];
        char width[16];
        read_sysfs_line((dir + "/" + state[i] + "_link_speed").c_str(), speed, sizeof speed);
        read_sysfs_line((dir + "/" + state[i] + "_link_width").c_str(), width, sizeof width);
        (i == 0 ? r.running_gt : r.max_gt) = pcie_link_speed_gt(speed);
        (i == 0 ? r.running_width : r.max_width) = width[0] != 0 ? std::atoi(width) : 0;
    }
    if (r.running_gt > 0.0 && r.running_width > 0) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.1fx%d", r.running_gt, r.running_width);
        r.text = buf;
    }
    return r;
}

}  // namespace

double probe_pcie_h2d_gbps(std::string* samples) {
    constexpr size_t kBytes = 64ull << 20;
    constexpr int kBursts = 32;
    constexpr int kTrained = 3;
    void* h = nullptr;
    void* d = nullptr;
    if (cudaMallocHost(&h, kBytes) != cudaSuccess) return -1.0;
    if (cudaMalloc(&d, kBytes) != cudaSuccess) {
        cudaFreeHost(h);
        return -1.0;
    }
    std::memset(h, 0, kBytes);
    cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    double bw = -1.0;
    if (samples != nullptr) samples->clear();
    cudaEvent_t a = nullptr;
    cudaEvent_t b = nullptr;
    bool ok = cudaEventCreate(&a) == cudaSuccess && cudaEventCreate(&b) == cudaSuccess;
    int trained = 0;
    for (int bu = 0; bu < kBursts && ok; ++bu) {
        const LinkReport link = read_link_report();
        float ms = 0.0f;
        ok = cudaEventRecord(a) == cudaSuccess &&
             cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaEventRecord(b) == cudaSuccess && cudaEventSynchronize(b) == cudaSuccess &&
             cudaEventElapsedTime(&ms, a, b) == cudaSuccess;
        const double s = ok && ms > 0.01f ? (double) kBytes / (ms * 1e-3) / 1e9 : -1.0;
        bw = std::max(bw, s);
        if (samples != nullptr) {
            char buf[96];
            std::snprintf(buf, sizeof buf, "%s%.1f[%s]", bu == 0 ? "" : " ", s, link.text.c_str());
            *samples += buf;
        }
        if (!pcie_link_at_maximum(link.running_gt, link.running_width, link.max_gt, link.max_width)) {
            trained = 0;
            continue;
        }
        if (++trained >= kTrained) break;
    }
    if (a != nullptr) cudaEventDestroy(a);
    if (b != nullptr) cudaEventDestroy(b);
    if (!ok) (void) cudaGetLastError();
    cudaFree(d);
    cudaFreeHost(h);
    return bw;
}

}  // namespace halo::core
