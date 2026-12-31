#pragma once

#include <cstddef>
#include <cstdint>

namespace halo::models::mistral5 {

struct BatchLogitsView {
    const float* data = nullptr;
    int rows = 0;
    uint64_t generation = 0;

    const float* resolve(const float* own, int own_rows, int row0, int n, int vocab,
                         uint64_t current_generation) const noexcept {
        if (row0 < 0 || n <= 0 || vocab <= 0) return nullptr;
        if (data != nullptr) {
            if (generation != current_generation || row0 > rows - n) return nullptr;
            return data + (size_t) row0 * (size_t) vocab;
        }
        if (row0 > own_rows - n) return nullptr;
        return own + (size_t) row0 * (size_t) vocab;
    }
};

}  // namespace halo::models::mistral5
