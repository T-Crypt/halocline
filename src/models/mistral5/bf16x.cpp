#include "halo/models/mistral5/bf16x.hpp"

#include <algorithm>
#include <cstring>
#include <thread>

namespace halo::models::mistral5::bf16x {
namespace {

void encode_row(const uint16_t* src, int64_t cols, uint8_t* dst, uint32_t* overflow_count) {
    const int64_t row_blocks = cols / kBlock;
    uint32_t overflow = 0;
    for (int64_t b = 0; b < row_blocks; ++b) {
        const uint16_t* w = src + b * kBlock;
        uint8_t* out = dst + b * kBlockBytes;
        uint8_t expo[32], mant[32], sign[32];
        uint8_t emax[2] = {7, 7};
        for (int j = 0; j < 32; ++j) {
            const uint16_t bits = w[j];
            const uint8_t e = (uint8_t) ((bits >> 7) & 0xFFu);
            const int h = j >> 4;
            if (e > emax[h]) emax[h] = e;
            expo[j] = e;
            mant[j] = (uint8_t) (bits & 0x7Fu);
            sign[j] = (uint8_t) ((bits >> 15) & 1u);
        }
        out[0] = emax[0];
        out[1] = emax[1];
        uint32_t sign_bits = 0;
        uint64_t macc = 0, dacc = 0;
        int mbits = 0, dbits = 0;
        uint8_t* mp = out + 6;
        uint8_t* dp = out + 34;
        for (int j = 0; j < 32; ++j) {
            sign_bits |= (uint32_t) sign[j] << j;
            macc |= (uint64_t) mant[j] << mbits;
            mbits += 7;
            while (mbits >= 8) {
                *mp++ = (uint8_t) macc;
                macc >>= 8;
                mbits -= 8;
            }
            const int d = (int) emax[j >> 4] - (int) expo[j];
            const uint8_t d3 = (uint8_t) (d > 7 ? 7 : d);
            dacc |= (uint64_t) d3 << dbits;
            dbits += 3;
            while (dbits >= 8) {
                *dp++ = (uint8_t) dacc;
                dacc >>= 8;
                dbits -= 8;
            }
            if (d >= 7 && (w[j] & 0x7FFFu) != 0) ++overflow;
        }
        out[2] = (uint8_t) sign_bits;
        out[3] = (uint8_t) (sign_bits >> 8);
        out[4] = (uint8_t) (sign_bits >> 16);
        out[5] = (uint8_t) (sign_bits >> 24);
        // All 28 mantissa bytes and all 12 delta bytes have been flushed exactly by the bit counts above.
    }
    if (overflow_count != nullptr) *overflow_count = overflow;
}

void encode_row_device(const uint16_t* src, int64_t cols, uint8_t* dst, uint32_t* overflow_count) {
    const int64_t row_blocks = cols / kBlock;
    const int64_t emax_bytes = packed_emax_bytes(row_blocks);
    std::memset(dst, 0, (size_t) packed_row_bytes(row_blocks));
    uint32_t* bits = reinterpret_cast<uint32_t*>(dst + emax_bytes);
    uint32_t overflow = 0;
    for (int64_t b = 0; b < row_blocks; ++b) {
        const uint16_t* w = src + b * kBlock;
        uint8_t expo[32], mant[32], sign[32], emax[2] = {7, 7};
        for (int j = 0; j < 32; ++j) {
            const uint16_t v = w[j];
            const uint8_t e = (uint8_t) ((v >> 7) & 0xFFu);
            const int h = j >> 4;
            if (e > emax[h]) emax[h] = e;
            expo[j] = e;
            mant[j] = (uint8_t) (v & 0x7Fu);
            sign[j] = (uint8_t) ((v >> 15) & 1u);
        }
        dst[2 * b] = emax[0];
        dst[2 * b + 1] = emax[1];
        const int bit = (int) (11 * b);
        const int word = bit >> 5, off = bit & 31;
        for (int j = 0; j < 32; ++j) {
            const int d = (int) emax[j >> 4] - (int) expo[j];
            const uint32_t d3 = (uint32_t) (d > 7 ? 7 : d);
            const uint32_t code = ((uint32_t) sign[j] << 10) | ((uint32_t) mant[j] << 3) | d3;
            const uint64_t placed = (uint64_t) code << off;
            uint32_t* p = bits + (size_t) word * 32 + j;
            *p |= (uint32_t) placed;
            if (off + 11 > 32) p[32] |= (uint32_t) (placed >> 32);
            if (d >= 7 && (w[j] & 0x7FFFu) != 0) ++overflow;
        }
    }
    if (overflow_count != nullptr) *overflow_count = overflow;
}

void collect_row_overflow(const uint16_t* src, int64_t cols, uint16_t* entries, uint64_t at) {
    const int64_t row_blocks = cols / kBlock;
    for (int64_t b = 0; b < row_blocks; ++b) {
        const uint16_t* w = src + b * kBlock;
        uint8_t emax[2] = {7, 7};
        for (int j = 0; j < 32; ++j) {
            const uint8_t e = (uint8_t) ((w[j] >> 7) & 0xFFu);
            const int h = j >> 4;
            if (e > emax[h]) emax[h] = e;
        }
        for (int j = 0; j < 32; ++j) {
            const uint16_t bits = w[j];
            const uint8_t e = (uint8_t) ((bits >> 7) & 0xFFu);
            const int d = (int) emax[j >> 4] - (int) e;
            if (d >= 7 && (bits & 0x7FFFu) != 0) {
                entries[at * 2] = (uint16_t) (b * kBlock + j);
                entries[at * 2 + 1] = bits;
                ++at;
            }
        }
    }
}

template <typename Fn>
void parallel_rows(int64_t rows, int64_t cols, Fn&& fn) {
    const int64_t work = rows * cols;
    unsigned threads = std::thread::hardware_concurrency();
    if (threads == 0) threads = 1;
    threads = (unsigned) std::min<int64_t>(threads, rows);
    if (work < (1ll << 20) || threads <= 1) {
        fn(0, rows);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (unsigned t = 0; t < threads; ++t) {
        const int64_t r0 = rows * (int64_t) t / (int64_t) threads;
        const int64_t r1 = rows * (int64_t) (t + 1) / (int64_t) threads;
        pool.emplace_back([&, r0, r1]() { fn(r0, r1); });
    }
    for (auto& th : pool) th.join();
}

}  // namespace

namespace {
uint64_t encode_host_impl(const uint16_t* src, int64_t cols, int64_t rows, bool lossless, bool device_layout,
                          HostTensor& out, std::string& err) {
    out = HostTensor{};
    err.clear();
    if (src == nullptr || cols <= 0 || rows <= 0 || (cols % kBlock) != 0) {
        err = "bf16x: shape must be rows x cols with cols a multiple of 32";
        return 0;
    }
    out.rows = rows;
    out.cols = cols;
    out.row_blocks = cols / kBlock;
    out.lossless = lossless;
    out.device_layout = device_layout;
    const int64_t row_bytes =
        device_layout ? packed_row_bytes(out.row_blocks) : out.row_blocks * kBlockBytes;
    out.blocks.resize((size_t) rows * (size_t) row_bytes);
    std::vector<uint32_t> counts(lossless ? (size_t) rows : 0, 0);
    parallel_rows(rows, cols, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            uint32_t cnt = 0;
            uint8_t* dst = out.blocks.data() + (size_t) r * (size_t) row_bytes;
            const uint16_t* src_row = src + (size_t) r * (size_t) cols;
            if (device_layout)
                encode_row_device(src_row, cols, dst, lossless ? &cnt : nullptr);
            else
                encode_row(src_row, cols, dst, lossless ? &cnt : nullptr);
            if (lossless) counts[(size_t) r] = cnt;
        }
    });
    if (!lossless) return 0;
    out.row_off.resize((size_t) rows + 1);
    uint64_t total = 0;
    for (int64_t r = 0; r < rows; ++r) {
        out.row_off[(size_t) r] = (uint32_t) total;
        total += counts[(size_t) r];
    }
    out.row_off[(size_t) rows] = (uint32_t) total;
    out.entries.resize((size_t) total * 2);
    parallel_rows(rows, cols, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            collect_row_overflow(src + (size_t) r * (size_t) cols, cols, out.entries.data(),
                                 out.row_off[(size_t) r]);
        }
    });
    return total;
}
}  // namespace

uint64_t encode_host(const uint16_t* src, int64_t cols, int64_t rows, bool lossless, HostTensor& out,
                     std::string& err) {
    return encode_host_impl(src, cols, rows, lossless, false, out, err);
}

uint64_t encode_host_device(const uint16_t* src, int64_t cols, int64_t rows, bool lossless, HostTensor& out,
                            std::string& err) {
    return encode_host_impl(src, cols, rows, lossless, true, out, err);
}

void decode_row_host(const HostTensor& table, int64_t row, uint16_t* dst) {
    const uint8_t* src = table.blocks.data() + (size_t) row * (size_t) table.row_blocks * kBlockBytes;
    for (int64_t b = 0; b < table.row_blocks; ++b) {
        const uint8_t* blk = src + b * kBlockBytes;
        uint32_t sign_bits;
        uint32_t mw[8] = {};
        uint32_t dw[4] = {};
        std::memcpy(&sign_bits, blk + 2, 4);
        std::memcpy(mw, blk + 6, 28);
        std::memcpy(dw, blk + 34, 12);
        const uint32_t emax0 = blk[0], emax1 = blk[1];
        uint16_t* out = dst + b * kBlock;
#pragma GCC unroll 32
        for (int j = 0; j < 32; ++j) {
            const int mb = 7 * j, mw_idx = mb >> 5, moff = mb & 31;
            const uint32_t mant =
                (uint32_t) (((uint64_t) mw[mw_idx] | ((uint64_t) mw[mw_idx + 1] << 32)) >> moff) & 0x7Fu;
            const int db = 3 * j, dw_idx = db >> 5, doff = db & 31;
            const uint32_t delta =
                (uint32_t) (((uint64_t) dw[dw_idx] | ((uint64_t) dw[dw_idx + 1] << 32)) >> doff) & 7u;
            const uint32_t emax = (j < 16 ? emax0 : emax1);
            const uint32_t expo = delta < 7u ? emax - delta : 0u;
            const uint32_t sign = (sign_bits >> j) & 1u;
            out[j] = (uint16_t) ((sign << 15) | (expo << 7) | mant);
        }
    }
    if (table.lossless) {
        const uint32_t begin = table.row_off[(size_t) row], end = table.row_off[(size_t) row + 1];
        for (uint32_t e = begin; e < end; ++e)
            dst[table.entries[(size_t) e * 2]] = table.entries[(size_t) e * 2 + 1];
    }
}

}  // namespace halo::models::mistral5::bf16x
