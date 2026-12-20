// tests/kernels/cpu/mmvf_multi_if_guard_test.cpp - the host-side contract of bf16_gemv_fp32_mmvf_multi_if: its
// geometry and buffer guard and its row-tile pick (no CUDA call).
#include "halo/kernels/bf16_gemv.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>

using halo::kernels::mmvf_block_size;
using halo::kernels::mmvf_multi_if_geometry_ok;
using halo::kernels::mmvf_multi_if_tile;

int main() {
    int bad = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::printf("FAIL %s\n", what);
            ++bad;
        }
    };

    // Even n_in values whose reduction block size is 256, and one whose block size is not 256.
    check(mmvf_block_size(512) == 256, "block size 256 for n_in 512");
    check(mmvf_block_size(1024) == 256, "block size 256 for n_in 1024");
    check(mmvf_block_size(256) != 256, "block size not 256 for n_in 256");

    alignas(16) float x[1024] = {};
    alignas(4) uint16_t w[1024] = {};
    alignas(4) float y[16] = {};
    alignas(16) unsigned char x_bytes[1024] = {};
    alignas(4) unsigned char w_bytes[1024] = {};
    const int32_t enabled = 1;
    const int64_t n_in = 512, n_out = 16, ldx = 512, ldy = 16;

    // Valid geometry at every supported token count, with exact strides, wider strides and n_in 1024.
    for (int n_tok = 2; n_tok <= 8; ++n_tok)
        check(mmvf_multi_if_geometry_ok(x, ldx, w, y, ldy, n_in, n_out, n_tok, &enabled), "valid geometry, n_tok 2..8");
    check(mmvf_multi_if_geometry_ok(x, n_in + 2, w, y, n_out + 1, n_in, n_out, 2, &enabled),
          "valid geometry, wider strides");
    check(mmvf_multi_if_geometry_ok(x, 1024, w, y, ldy, 1024, n_out, 8, &enabled), "valid geometry, n_in 1024");

    // Rejects: null pointers and buffers.
    check(!mmvf_multi_if_geometry_ok(x, ldx, w, y, ldy, n_in, n_out, 2, nullptr), "null enabled");
    check(!mmvf_multi_if_geometry_ok(nullptr, ldx, w, y, ldy, n_in, n_out, 2, &enabled), "null x");
    check(!mmvf_multi_if_geometry_ok(x, ldx, nullptr, y, ldy, n_in, n_out, 2, &enabled), "null w");
    check(!mmvf_multi_if_geometry_ok(x, ldx, w, nullptr, ldy, n_in, n_out, 2, &enabled), "null y");

    // Rejects: token count outside 2..8.
    check(!mmvf_multi_if_geometry_ok(x, ldx, w, y, ldy, n_in, n_out, 1, &enabled), "n_tok 1");
    check(!mmvf_multi_if_geometry_ok(x, ldx, w, y, ldy, n_in, n_out, 9, &enabled), "n_tok 9");

    // Rejects: matrix, stride and range errors.
    check(!mmvf_multi_if_geometry_ok(x, 514, w, y, ldy, 513, n_out, 2, &enabled), "odd n_in");
    check(!mmvf_multi_if_geometry_ok(x, 513, w, y, ldy, n_in, n_out, 2, &enabled), "odd ldx");
    check(!mmvf_multi_if_geometry_ok(x, ldx, w, y, ldy, 0, n_out, 2, &enabled), "n_in 0");
    check(!mmvf_multi_if_geometry_ok(x, ldx, w, y, ldy, -2, n_out, 2, &enabled), "n_in negative");
    check(!mmvf_multi_if_geometry_ok(x, ldx, w, y, ldy, n_in, 0, 2, &enabled), "n_out 0");
    check(!mmvf_multi_if_geometry_ok(x, ldx, w, y, ldy, n_in, -2, 2, &enabled), "n_out negative");
    check(!mmvf_multi_if_geometry_ok(x, n_in - 2, w, y, ldy, n_in, n_out, 2, &enabled), "ldx < n_in");
    check(!mmvf_multi_if_geometry_ok(x, ldx, w, y, n_out - 1, n_in, n_out, 2, &enabled), "ldy < n_out");
    check(!mmvf_multi_if_geometry_ok(x, ldx, w, y, ldy, 256, n_out, 2, &enabled), "n_in with block size not 256");
    const int64_t over_int = (int64_t) std::numeric_limits<int>::max() + 1;
    check(!mmvf_multi_if_geometry_ok(x, over_int, w, y, ldy, over_int, n_out, 2, &enabled), "n_in > INT_MAX");
    check(!mmvf_multi_if_geometry_ok(x, ldx, w, y, over_int, n_in, over_int, 2, &enabled), "n_out > INT_MAX");

    // Rejects: misaligned x (needs 8 bytes) and w (needs 4 bytes).
    const float* x_misaligned = reinterpret_cast<const float*>(x_bytes + 4);
    const uint16_t* w_misaligned = reinterpret_cast<const uint16_t*>(w_bytes + 2);
    check(!mmvf_multi_if_geometry_ok(x_misaligned, ldx, w, y, ldy, n_in, n_out, 2, &enabled), "x misaligned by 4 bytes");
    check(!mmvf_multi_if_geometry_ok(x, ldx, w_misaligned, y, ldy, n_in, n_out, 2, &enabled), "w misaligned by 2 bytes");

    // Tile pick: 4 rows for n_tok 2..4, 8 rows for n_tok 5..8.
    check(mmvf_multi_if_tile(2) == 4, "tile 2 -> 4");
    check(mmvf_multi_if_tile(3) == 4, "tile 3 -> 4");
    check(mmvf_multi_if_tile(4) == 4, "tile 4 -> 4");
    check(mmvf_multi_if_tile(5) == 8, "tile 5 -> 8");
    check(mmvf_multi_if_tile(6) == 8, "tile 6 -> 8");
    check(mmvf_multi_if_tile(7) == 8, "tile 7 -> 8");
    check(mmvf_multi_if_tile(8) == 8, "tile 8 -> 8");

    if (bad == 0) std::printf("mmvf_multi_if_guard_test: ok\n");
    return bad == 0 ? 0 : 1;
}
