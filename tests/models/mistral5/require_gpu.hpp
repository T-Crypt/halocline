#pragma once

#include <cuda_runtime.h>
#include <cstdio>

namespace halo::test {
inline int require_gpu() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || (status == cudaSuccess && count == 0)) {
        std::puts("skip: no GPU");
        return 77;
    }
    if (status != cudaSuccess) {
        std::fprintf(stderr, "cudaGetDeviceCount: %s\n", cudaGetErrorString(status));
        return 1;
    }
    return 0;
}
}  // namespace halo::test
