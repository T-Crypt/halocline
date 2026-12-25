// tests/models/qwen4exp/gdn_buffers_test.cpp - the GdnBuffers scratch layout and null-state contract (host only).
//
// The expected region sizes and order below mirror the comments on the GdnBuffers fields in
// include/halo/models/qwen4exp/decode/layer.hpp and the Cursor/align_up16/q8k_bytes arithmetic in
// src/models/qwen4exp/decode/layer.cpp: every region starts 16-byte aligned, a Q8_K image is
// (n / 256) * 292 bytes, and a Q8_0 image is (n / 32) * 34 bytes.
#include "halo/models/qwen4exp/decode/layer.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using namespace halo::core;

namespace {

constexpr int64_t Q8K_BYTES_PER_BLOCK = 292;
constexpr int64_t Q8K_ELEMS_PER_BLOCK = 256;

uint64_t mirror_align16(uint64_t n) { return (n + 15) & ~15ull; }
uint64_t mirror_q8k_bytes(int64_t n) {
    return (uint64_t) (n / Q8K_ELEMS_PER_BLOCK) * Q8K_BYTES_PER_BLOCK;
}

struct Region {
    const char* name;
    uint64_t offset;
    uint64_t size;
};

struct ExpectedLayout {
    uint64_t total;
    std::vector<Region> regions;
};

ExpectedLayout expected_layout(const ModelGeometry& g) {
    const uint64_t n = (uint64_t) g.n_embd;
    const uint64_t c = (uint64_t) g.ssm_conv_channels;
    const uint64_t v = (uint64_t) g.ssm_value_dim;
    const uint64_t h = (uint64_t) g.ssm_v_heads;
    const uint64_t s = (uint64_t) g.ssm_state_size;
    const uint64_t sizes[] = {
        mirror_q8k_bytes(g.n_embd),          // x_q8k: n_embd, block_q8_K
        (n / 32) * 34,                       // x_q8_0: n_embd, block_q8_0
        c * 4,                               // qkv: conv_channels floats
        c * 4,                               // conv_out: conv_channels floats
        c * 4,                               // h: conv_channels floats
        h * 4,                               // alpha: h_v floats
        h * 4,                               // beta: h_v floats
        h * 4,                               // gate: h_v floats
        (h * s) * 4,                         // o: h_v * S floats
        v * 4,                               // z: value_dim floats
        v * 4,                               // y: value_dim floats
        mirror_q8k_bytes(g.ssm_value_dim),   // y_q8k: value_dim, block_q8_K
        (v / 32) * 34,                       // y_q8_0: value_dim, block_q8_0
    };
    const char* names[] = {
        "x_q8k", "x_q8_0", "qkv", "conv_out", "h", "alpha", "beta", "gate", "o", "z", "y", "y_q8k", "y_q8_0",
    };
    ExpectedLayout e;
    e.total = 0;
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
        e.regions.push_back(Region{names[i], e.total, sizes[i]});
        e.total += mirror_align16(sizes[i]);
    }
    return e;
}

}  // namespace

int main() {
    int bad = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::printf("FAIL %s\n", what);
            ++bad;
        }
    };
    float dummy = 0.0f;

    auto check_geometry = [&](const ModelGeometry& g) -> uint64_t {
        const ExpectedLayout e = expected_layout(g);
        const uint64_t bytes = gdn_buffers_bytes(g);
        check(bytes == e.total, "gdn_buffers_bytes equals the expected aligned sum");

        // Null base: pure count mode. Cursor::take_bytes forms no pointer without a base, so every
        // scratch pointer is null; both borrowed state pointers are cleared even when set before.
        GdnBuffers counted;
        counted.state = &dummy;
        counted.conv_state = &dummy;
        const uint64_t cb = gdn_buffers_init(g, nullptr, counted);
        check(cb == bytes, "gdn_buffers_init(null) returns gdn_buffers_bytes");
        check(counted.state == nullptr, "null base clears state");
        check(counted.conv_state == nullptr, "null base clears conv_state");
        check(counted.x_q8k == nullptr && counted.x_q8_0 == nullptr && counted.qkv == nullptr &&
                  counted.conv_out == nullptr && counted.h == nullptr && counted.alpha == nullptr &&
                  counted.beta == nullptr && counted.gate == nullptr && counted.o == nullptr &&
                  counted.z == nullptr && counted.y == nullptr && counted.y_q8k == nullptr &&
                  counted.y_q8_0 == nullptr,
              "null base leaves every scratch pointer null");

        // Host buffer base: all scratch pointers lie inside [base, base + bytes), are 16-byte aligned,
        // follow the struct order without overlap, and the last region ends at base + bytes.
        std::vector<uint8_t> storage((size_t) bytes + 16);
        const uintptr_t raw = (uintptr_t) storage.data();
        uint8_t* const base = (uint8_t*) ((raw + 15) & ~(uintptr_t) 15);
        check((uintptr_t) base % 16 == 0, "test base is 16-byte aligned");
        check((size_t) bytes <= storage.size() - (size_t) (base - storage.data()), "test buffer is large enough");
        GdnBuffers b;
        b.state = &dummy;
        b.conv_state = &dummy;
        const uint64_t used = gdn_buffers_init(g, base, b);
        check(used == bytes, "host base returns the counted bytes");
        check(b.state == nullptr, "host base clears state");
        check(b.conv_state == nullptr, "host base clears conv_state");

        struct Field {
            const char* name;
            void* ptr;
            uint64_t expected_offset;
            uint64_t size;
        };
        const Field fields[] = {
            {"x_q8k", b.x_q8k, e.regions[0].offset, e.regions[0].size},
            {"x_q8_0", b.x_q8_0, e.regions[1].offset, e.regions[1].size},
            {"qkv", b.qkv, e.regions[2].offset, e.regions[2].size},
            {"conv_out", b.conv_out, e.regions[3].offset, e.regions[3].size},
            {"h", b.h, e.regions[4].offset, e.regions[4].size},
            {"alpha", b.alpha, e.regions[5].offset, e.regions[5].size},
            {"beta", b.beta, e.regions[6].offset, e.regions[6].size},
            {"gate", b.gate, e.regions[7].offset, e.regions[7].size},
            {"o", b.o, e.regions[8].offset, e.regions[8].size},
            {"z", b.z, e.regions[9].offset, e.regions[9].size},
            {"y", b.y, e.regions[10].offset, e.regions[10].size},
            {"y_q8k", b.y_q8k, e.regions[11].offset, e.regions[11].size},
            {"y_q8_0", b.y_q8_0, e.regions[12].offset, e.regions[12].size},
        };
        uint64_t prev_end = 0;
        uintptr_t last_end = 0;
        for (size_t i = 0; i < sizeof(fields) / sizeof(fields[0]); ++i) {
            const uintptr_t p = (uintptr_t) fields[i].ptr;
            check(fields[i].ptr != nullptr, "every scratch pointer is non-null with a host base");
            check(p % 16 == 0, "scratch pointer is 16-byte aligned");
            check(p >= (uintptr_t) base && p < (uintptr_t) (base + bytes), "scratch pointer lies inside the buffer");
            check(p == (uintptr_t) (base + fields[i].expected_offset), "scratch pointer matches the struct-order offset");
            check(p >= (uintptr_t) base + prev_end, "regions follow the struct order without overlap");
            check(fields[i].size <= bytes - fields[i].expected_offset, "region ends inside the buffer");
            check(p + fields[i].size <= (uintptr_t) (base + bytes), "region end lies inside the buffer");
            prev_end = fields[i].expected_offset + fields[i].size;
            last_end = p + fields[i].size;
        }
        check(prev_end == bytes, "the regions end exactly at base + bytes");
        check(last_end == (uintptr_t) (base + bytes), "last region end pointer is base + bytes");
        return bytes;
    };

    const ModelGeometry g1;
    const uint64_t bytes1 = check_geometry(g1);
    check(bytes1 > 0, "real geometry has scratch bytes");

    ModelGeometry g2;
    g2.n_embd = 1024;
    g2.ssm_state_size = 64;
    g2.ssm_k_heads = 8;
    g2.ssm_d_conv = 4;
    g2.ssm_v_heads = 32;
    g2.ssm_conv_channels = 2 * g2.ssm_state_size * g2.ssm_k_heads + g2.ssm_state_size * g2.ssm_v_heads;
    g2.ssm_value_dim = g2.ssm_state_size * g2.ssm_v_heads;
    const uint64_t bytes2 = check_geometry(g2);
    check(bytes2 != bytes1, "a different geometry gives a different byte count");

    if (bad == 0) std::printf("gdn_buffers_test: ok\n");
    return bad == 0 ? 0 : 1;
}
