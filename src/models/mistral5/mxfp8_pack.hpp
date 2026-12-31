// src/models/mistral5/mxfp8_pack.hpp - MXFP8 block-32 pack tensor pairing (GGUF type 44 codes + type 24 UE8M0 scales).
// Host-only geometry shared by the loader (model.cpp) and the pack validation test.
#pragma once

#include "halo/artifact/gguf_reader.hpp"

#include <cstdint>
#include <string>

namespace halo::models::mistral5 {

inline constexpr int kMxfp8Group = 32;

// `<name>.weight` -> `<name>.qscale_weight`; false for any other tensor name.
inline bool mxfp8_qscale_name(const std::string& weight_name, std::string& out) {
    if (weight_name.size() <= 7 || weight_name.compare(weight_name.size() - 7, 7, ".weight") != 0) return false;
    out = weight_name.substr(0, weight_name.size() - 7) + ".qscale_weight";
    return true;
}

// `<name>.qscale_weight` -> `<name>.weight`; false for any other tensor name.
inline bool mxfp8_weight_name(const std::string& scale_name, std::string& out) {
    static constexpr size_t kSuffixLen = 14;   // ".qscale_weight"
    if (scale_name.size() <= kSuffixLen ||
        scale_name.compare(scale_name.size() - kSuffixLen, kSuffixLen, ".qscale_weight") != 0)
        return false;
    out = scale_name.substr(0, scale_name.size() - kSuffixLen) + ".weight";
    return true;
}

// A type 44 E4M3 block-32 code tensor and its type 24 UE8M0 scale tensor: both two-dimensional,
// one scale byte per 32 values, no zero-size matrix.
inline bool mxfp8_pair_ok(const TensorInfo& weight, const TensorInfo& qscale) {
    return weight.type == 44 && qscale.type == 24 && weight.shape.size() == 2 && qscale.shape.size() == 2 &&
           weight.elements() > 0 && (weight.elements() % (uint64_t) kMxfp8Group) == 0 &&
           qscale.elements() == weight.elements() / (uint64_t) kMxfp8Group;
}

}  // namespace halo::models::mistral5
