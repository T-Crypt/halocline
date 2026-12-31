// Pixtral composites transparent pixels on white before normalization and patch extraction.
#include "models/mistral5/vision.hpp"

#include <cmath>
#include <cstdio>

namespace {
using halo::models::mistral5::vision::Fit;
using halo::models::mistral5::vision::preprocess_image;

bool check_pixel(bool transparent) {
    // One GIF pixel at palette index zero. Only the transparency flag changes.
    const uint8_t gif[] = {
        'G', 'I', 'F', '8', '9', 'a', 1, 0, 1, 0, 0x80, 0, 0,
        17, 83, 209, 0, 0, 0,
        0x21, 0xf9, 4, static_cast<uint8_t>(transparent), 0, 0, 0, 0,
        0x2c, 0, 0, 0, 0, 1, 0, 1, 0, 0, 2, 2, 0x44, 1, 0, 0x3b,
    };
    const char* name = transparent ? "transparent" : "opaque";
    Fit fit;
    std::vector<float> patches;
    std::string err;
    if (!preprocess_image(gif, sizeof(gif), fit, patches, err)) {
        std::printf("FAIL %s decode: %s\n", name, err.c_str());
        return false;
    }
    if (fit.nx != 1 || fit.ny != 1 || fit.w != 28 || fit.h != 28 || patches.size() != 4 * 3 * 14 * 14) {
        std::printf("FAIL %s grid or patch size\n", name);
        return false;
    }
    constexpr int rgb[] = {17, 83, 209};
    constexpr double mean[] = {0.48145466, 0.4578275, 0.40821073};
    constexpr double stddev[] = {0.26862954, 0.26130258, 0.27577711};
    for (size_t i = 0; i < patches.size(); ++i) {
        const size_t c = i / (14 * 14) % 3;
        const double expected = ((transparent ? 1.0 : rgb[c] / 255.0) - mean[c]) / stddev[c];
        if (!(std::abs(patches[i] - expected) < 1e-6)) {
            std::printf("FAIL %s sample %zu: got %g expected %g\n", name, i, patches[i], expected);
            return false;
        }
    }
    return true;
}

bool check_rejection(const uint8_t* data, size_t size) {
    Fit fit;
    std::vector<float> patches;
    std::string err;
    if (preprocess_image(data, size, fit, patches, err) || err.empty() || (err == "empty image") != (size == 0)) {
        std::printf("FAIL %s rejection: %s\n", size ? "malformed" : "empty", err.c_str());
        return false;
    }
    return true;
}
}  // namespace

int main() {
    const uint8_t malformed[] = {'n', 'o', 't', ' ', 'a', 'n', ' ', 'i', 'm', 'a', 'g', 'e'};
    const bool transparent = check_pixel(true);
    const bool opaque = check_pixel(false);
    const bool invalid = check_rejection(malformed, sizeof(malformed));
    const bool empty = check_rejection(malformed, 0);
    return transparent && opaque && invalid && empty ? 0 : 1;
}
