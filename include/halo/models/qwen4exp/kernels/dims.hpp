// halo/models/qwen4exp/kernels/dims.hpp - the qwen4exp shapes the kernels are compiled for, and the one this process runs.
//
// A kernel tuned to one shape keeps its widths as compile-time constants.  Such a kernel's body lives in a `.cuh` that
// reads them from `HALO_DIMS`, and one thin `.cu` per shape defines `HALO_DIMS` and `HALO_DIMS_NS` and includes it
// (CONTRIBUTING, "Build structure").  The Flash-Next build of a body is the text it was before, so its output does not
// change.  The public entry points pick the variant from `active_shape()`, which the start sets from the pack.
#pragma once

namespace halo::kernels::qwen4exp_dims {

/// Qwen3.8-Flash-Next (the shipped packs).
struct FlashNext {
    static constexpr int N = 2560;    ///< n_embd
    static constexpr int HC = 4;      ///< gated-residual streams
    static constexpr int LR = 320;    ///< gated-residual low rank
    static constexpr int NE = 512;    ///< routed experts
    static constexpr int KT = 10;     ///< experts routed per token
    static constexpr int FF = 640;    ///< expert and shared-expert width
    static constexpr int NH = 24;     ///< QSA query heads
    static constexpr int NKV = 2;     ///< QSA key/value heads
    static constexpr int HK = 16;     ///< GDN key heads
    static constexpr int HV = 48;     ///< GDN value heads
    static constexpr int S = 128;     ///< GDN head width
};

/// Qwen4-35B-A3B as predicted (docs/qwen4-a3b.md): the Qwen3.6-35B-A3B backbone with Flash-Next's layers.
struct A3B {
    static constexpr int N = 2048;
    static constexpr int HC = 4;
    static constexpr int LR = 256;
    static constexpr int NE = 256;
    static constexpr int KT = 8;
    static constexpr int FF = 512;
    static constexpr int NH = 16;
    static constexpr int NKV = 2;
    static constexpr int HK = 16;
    static constexpr int HV = 32;
    static constexpr int S = 128;
};

/// Qwen4-27B as predicted (docs/qwen4-27b.md, 2026-12-06): the Qwen3.8-27B backbone with the Qwen4 layers.  Dense:
/// no routed experts, one SwiGLU per layer at FF.  No kernel is built at these widths yet (port plan step 3); a
/// shape switch that meets it refuses it by name (`refuse_active_shape`).
struct Q27 {
    static constexpr int N = 5120;
    static constexpr int HC = 4;
    static constexpr int LR = 640;
    static constexpr int NE = 0;      ///< no routed experts
    static constexpr int KT = 0;
    static constexpr int FF = 17408;  ///< the dense SwiGLU width (feed_forward_length)
    static constexpr int NH = 24;
    static constexpr int NKV = 4;
    static constexpr int HK = 16;
    static constexpr int HV = 48;
    static constexpr int S = 128;
};

}  // namespace halo::kernels::qwen4exp_dims

namespace halo::kernels {

enum class Qwen4Shape : int { FlashNext = 0, A3B = 1, Q27 = 2 };

/// The shape this process runs; Flash-Next until the start sets it from the pack.  An engine serves one model.
Qwen4Shape active_shape();
void set_active_shape(Qwen4Shape s);
/// The model name of a shape, for messages.
const char* shape_name(Qwen4Shape s);
/// Ends the process with an error that names `what` and the active shape: a shape switch with no variant for the
/// active shape calls it instead of running another shape's widths.
[[noreturn]] void refuse_active_shape(const char* what);
/// The active shape's n_embd, for a kernel whose arguments do not carry the width.
inline int active_n_embd() {
    switch (active_shape()) {
    case Qwen4Shape::A3B: return qwen4exp_dims::A3B::N;
    case Qwen4Shape::Q27: return qwen4exp_dims::Q27::N;
    case Qwen4Shape::FlashNext: break;
    }
    return qwen4exp_dims::FlashNext::N;
}

}  // namespace halo::kernels
