// Diagnostic only. Link separately to the original ops.cu and its one-barrier scratch copy.
#include "halo/models/mistral5/kernels.hpp"
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace halo::models::mistral5::kernels {
void sparse_attn_ref_for_test(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* idx,
                              int k, int heads, int head_dim, float scale, float* out, void* stream);
}

namespace {
void require(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}

template<class T>
T* upload(const std::vector<T>& host) {
    T* ptr = nullptr;
    const size_t bytes = host.size() * sizeof(T);
    require(cudaMalloc(&ptr, bytes));
    require(cudaMemcpy(ptr, host.data(), bytes, cudaMemcpyHostToDevice));
    return ptr;
}
}  // namespace

int main(int argc, char** argv) {
    using namespace halo::models::mistral5::kernels;
    if (argc != 2 || (std::strcmp(argv[1], "ref") && std::strcmp(argv[1], "tile"))) return 2;
    constexpr int k = 64, heads = 16, dim = 256;
    cudaDeviceProp prop{};
    require(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 8 || prop.minor != 9 || prop.warpSize != 32) return 2;
    // Uniform logits. Probabilities are exactly 1/64. The two producer warps contribute 1/2 and 3/2.
    std::vector<int32_t> index(k);
    std::vector<uint16_t> values(k * dim);
    for (int j = 0; j < k; ++j) {
        index[j] = j;
        for (int d = 0; d < dim; ++d) values[j * dim + d] = j < 32 ? 0x3f80u : 0x4040u;
    }
    float* query = upload(std::vector<float>(heads * dim, 0.f));
    uint16_t* keys = upload(std::vector<uint16_t>(k * dim, 0));
    uint16_t* vals = upload(values);
    int32_t* indices = upload(index);
    std::vector<float> result(heads * dim, -1.f);
    float* out = upload(result);
    const auto launch = std::strcmp(argv[1], "ref") == 0 ? sparse_attn_ref_for_test : sparse_attn;
    launch(query, keys, vals, indices, k, heads, dim, 1.f / 16.f, out, nullptr);
    require(cudaDeviceSynchronize());
    require(cudaMemcpy(result.data(), out, result.size() * sizeof(float), cudaMemcpyDeviceToHost));
    size_t wrong = 0;
    for (float x : result) wrong += x != 2.f;
    std::printf("%s k=%d expected=2.0 wrong=%zu/%zu\n", argv[1], k, wrong, result.size());
    require(cudaFree(out));
    require(cudaFree(indices));
    require(cudaFree(vals));
    require(cudaFree(keys));
    require(cudaFree(query));
    return wrong ? 3 : 0;
}
