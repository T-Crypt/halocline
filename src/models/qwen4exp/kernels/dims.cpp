// src/models/qwen4exp/kernels/dims.cpp - see include/halo/models/qwen4exp/kernels/dims.hpp.
#include "halo/models/qwen4exp/kernels/dims.hpp"

#include "halo/log.hpp"

#include <atomic>
#include <cstdlib>

namespace halo::kernels {
namespace {
std::atomic<int> g_shape{(int) Qwen4Shape::FlashNext};
}  // namespace

Qwen4Shape active_shape() { return (Qwen4Shape) g_shape.load(std::memory_order_relaxed); }
void set_active_shape(Qwen4Shape s) { g_shape.store((int) s, std::memory_order_relaxed); }

const char* shape_name(Qwen4Shape s) {
    switch (s) {
    case Qwen4Shape::FlashNext: return "Qwen3.8-Flash-Next";
    case Qwen4Shape::A3B: return "Qwen4-35B-A3B";
    case Qwen4Shape::Q27: return "Qwen4-27B";
    }
    return "an unknown qwen4exp shape";
}

void refuse_active_shape(const char* what) {
    halo::log::error("halo", "%s has no variant for the %s shape yet (docs/qwen4-27b.md)", what,
                     shape_name(active_shape()));
    std::exit(1);
}

}  // namespace halo::kernels
