#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>

static bool snapshot(const char* mode, const float* logits, int count, int64_t vocab, const int32_t* inputs,
                     const int32_t* picks, int64_t first, const int* slots, const int* lengths,
                     const int64_t* positions, int segments) {
    if (count < 1 || count > 8 || vocab != 248320) return false;
    std::vector<float> data((size_t)count * vocab);
    if (cudaMemcpy(data.data(), logits, data.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    FILE* out = std::fopen("rows.bin", "ab");
    if (!out) return false;
    const bool ok = std::fwrite(data.data(), sizeof(float), data.size(), out) == data.size();
    if (std::fclose(out) != 0 || !ok) return false;
    int row = 0;
    for (int s = 0; s < segments; ++s) {
        const int n = slots ? (lengths ? lengths[s] : 1) : count;
        for (int i = 0; i < n; ++i, ++row) {
            if (row >= count) return false;
            std::fprintf(stderr, "ROW %s %d %d %d %d %lld %d %d\n", mode, count, row, segments, slots ? slots[s] : 0,
                         (long long)(positions ? positions[s] : first) + i, (int)inputs[row], (int)picks[row]);
        }
    }
    return row == count;
}
