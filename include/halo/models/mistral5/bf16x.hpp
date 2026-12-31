// include/halo/models/mistral5/bf16x.hpp - fixed-rate BF16 recompression (BF16X) and its lossless overflow table.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace halo::models::mistral5::bf16x {

constexpr int64_t kBlock = 32;
constexpr int64_t kBlockBytes = 46;
constexpr int64_t kPackedHeaderAlign = 16;

inline int64_t packed_emax_bytes(int64_t row_blocks) {
    return ((2 * row_blocks + kPackedHeaderAlign - 1) / kPackedHeaderAlign) * kPackedHeaderAlign;
}
inline int64_t packed_words(int64_t row_blocks) { return (11 * row_blocks + 31) / 32; }
inline int64_t packed_row_bytes(int64_t row_blocks) {
    return packed_emax_bytes(row_blocks) + packed_words(row_blocks) * 128;
}

struct HostTensor {
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t row_blocks = 0;
    bool lossless = false;
    bool device_layout = false;
    std::vector<uint8_t> blocks;
    std::vector<uint32_t> row_off;
    std::vector<uint16_t> entries;

    uint64_t entry_count() const { return entries.size() / 2; }
};

/// Pack rows x cols BF16 bits into 46-byte blocks. When `lossless` is true, build the CSR overflow table
/// (col, original BF16 bits) for every element the 3-bit exponent delta cannot represent.
uint64_t encode_host(const uint16_t* src, int64_t cols, int64_t rows, bool lossless, HostTensor& out,
                     std::string& err);

/// Encode with the word-plane row layout consumed by the GPU kernels.
uint64_t encode_host_device(const uint16_t* src, int64_t cols, int64_t rows, bool lossless, HostTensor& out,
                            std::string& err);

/// Decode one row of a host BF16X tensor into `dst[cols]`, applying the overflow table when present.
void decode_row_host(const HostTensor& table, int64_t row, uint16_t* dst);

}  // namespace halo::models::mistral5::bf16x

namespace halo::models::mistral5::kernels {

struct Bf16xWeight {
    const uint8_t* blocks = nullptr;
    const uint32_t* row_off = nullptr;
    const uint16_t* entries = nullptr;
    int row_blocks = 0;
    bool lossless = false;
};

struct Bf16xGdp {
    Bf16xWeight weights[6];
    float* outputs[6] = {};
};

/// y[t][o] = sum_k x[t][k] * bf16x(o,k), optionally with the clamped_relu2 epilogue on each output.
void bf16x_proj(const Bf16xWeight& w, const float* x, float* y, int n_in, int n_out, int n_tok, bool relu2,
                void* stream);
/// As bf16x_proj, but output row o reads source weight row map[o].
void bf16x_proj_map_rows(const Bf16xWeight& w, const int32_t* map, const float* x, float* y, int n_in, int n_out,
                         int n_tok, void* stream);
/// Six GDP input projections (fixed kH = 3072 input width) with compressed weights.
void bf16x_gdp_project_window(const Bf16xGdp& m, const float* x, int rows, void* stream);
/// Dequantize a compressed weight matrix into BF16 scratch, then apply its lossless overflow table when present.
void bf16x_to_bf16(const Bf16xWeight& w, uint16_t* out, int n_in, int n_out, void* stream);
/// Decode a non-lossless compressed weight matrix directly into Q8_0 blocks (`n_in` a multiple of 128).
void bf16x_to_q8_0(const Bf16xWeight& w, uint8_t* out, int n_in, int n_out, void* stream);

}  // namespace halo::models::mistral5::kernels
