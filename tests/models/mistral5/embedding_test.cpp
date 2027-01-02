#include "halo/ggml/ggml.h"
#include "halo/models/mistral5/embedding.hpp"

#include <array>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    using namespace halo::models::mistral5;
    constexpr int width = 3072, rows = 3;
    std::mt19937 rng(47);
    std::array<float, width * rows> input;
    for (auto& x : input) x = std::uniform_real_distribution<float>(-0.2f, 0.2f)(rng);
    const size_t stride = ggml_row_size(GGML_TYPE_Q5_K, width);
    std::vector<uint8_t> packed(stride * rows);
    if (ggml_quantize_chunk(GGML_TYPE_Q5_K, input.data(), packed.data(), 0, rows, width) != packed.size()) return 1;
    for (int id : {2, 0, 1}) {
        std::array<float, width> ref;
        std::array<uint16_t, width> got;
        ggml_get_type_traits(GGML_TYPE_Q5_K)->to_float(packed.data() + id * stride, ref.data(), width);
        copy_q5_k_embedding(packed.data(), id, width, got.data());
        for (int i = 0; i < width; ++i)
            if (got[i] != halo::kernels::bf16_from_f32(ref[i])) return 1;
    }
    std::puts("Q5_K host embedding: all BF16 rows match ggml");
}
