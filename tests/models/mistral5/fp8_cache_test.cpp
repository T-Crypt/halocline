// tests/models/mistral5/fp8_cache_test.cpp - CPU reference checks for the --kv fp8 cache formats.
// Host only: E4M3 rounding, power-of-two block scales, 528/132-byte cache rows and cache byte math.
#include "halo/models/mistral5/fp8_cache.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}
bool near(float a, float b, float tol) { return std::fabs(a - b) <= tol; }
}  // namespace

int main() {
    using namespace halo::models::mistral5::fp8;
    // ---- E4M3 known rounding bytes (same cases as the converter's E4M3 tests)
    {
        struct Case { float x; uint8_t code; };
        const Case cases[] = {
            {1.0f, 0x38}, {1.0625f, 0x38}, {1.1875f, 0x3A}, {-1.0f, 0xB8}, {448.0f, 0x7E},
            {512.0f, 0x7E}, {-512.0f, 0xFE}, {0.015625f, 0x08}, {0.017578125f, 0x09}, {0.0f, 0x00},
            {0.001953125f, 0x01}, {-0.001953125f, 0x81}, {1.75f, 0x3E}, {0.01953125f, 0x0A},
        };
        for (const Case& c : cases) {
            const uint8_t got = e4m3_from_float(c.x);
            check(got == c.code, "e4m3(" + std::to_string(c.x) + ") = 0x" + std::to_string(got) + " expected 0x" +
                                     std::to_string(c.code));
        }
        check(e4m3_from_float(1000.0f) == 0x7E && e4m3_from_float(-1000.0f) == 0xFE, "saturation at +/-448");
    }
    // Every finite E4M3 value round-trips exactly; and the helper matches an independent nearest-value
    // search (ties to even) on a deterministic grid.
    {
        bool roundtrip = true;
        for (int unsigned sign = 0; sign < 2; ++sign)
            for (int c = 0; c < 0x7F; ++c) {
                const uint8_t code = (uint8_t) (c | (sign << 7));
                if (c == 0 && sign == 1) continue;
                const float v = e4m3_to_float(code);
                if (e4m3_from_float(v) != code) roundtrip = false;
            }
        check(roundtrip, "all finite E4M3 codes round-trip");
        bool nearest = true;
        for (int i = 0; i < 256; ++i) {
            const float x = (float) (i - 128) * 0.137f;
            const float ax = std::fabs(x);
            float best_d = 1e30f;
            int best_c = 0;
            for (int c = 0; c < 0x7F; ++c) {
                const float v = e4m3_to_float((uint8_t) c);
                const float d = std::fabs(ax - v);
                if (d < best_d || (d == best_d && (c & 1) == 0)) {
                    best_d = d;
                    best_c = c;
                }
            }
            const uint8_t want = (uint8_t) ((x < 0 ? 0x80 : 0) | best_c);
            if (e4m3_from_float(x) != want) nearest = false;
        }
        check(nearest, "E4M3 encoding equals nearest representable (ties to even)");
        check(e4m3_from_float(std::nanf("")) == 0x7F, "NaN encodes to 0x7f");
    }
    // ---- power-of-two scale from amax
    {
        const Scale one = scale_from_amax(448.0f, 0.0f);
        check(one.scale == 1.0f && one.quant_scale == 1.0f, "amax 448 gives scale 1");
        const Scale half = scale_from_amax(224.0f, 0.0f);
        check(half.scale == 0.5f && half.quant_scale == 2.0f, "amax 224 gives scale 0.5");
        const Scale s1 = scale_from_amax(1.0f, 0.0f);
        check(s1.scale == 0.00390625f && s1.quant_scale == 256.0f, "amax 1 rounds up to scale 2^-8");
        const Scale s449 = scale_from_amax(449.0f, 0.0f);
        check(s449.scale == 2.0f && s449.quant_scale == 0.5f, "amax 449 rounds up to scale 2");
        const Scale z = scale_from_amax(0.0f, 0.0f);
        check(z.scale == 0.0f && z.quant_scale == 0.0f, "amax 0 gives scale 0 and quant scale 0");
        const Scale floored = scale_from_amax(0.0f, 1.0f);
        check(floored.scale == 0.00390625f, "amax floor applies before the power-of-two rounding");
    }
    // ---- 528-byte FP8 KV rows
    {
        std::vector<float> k(256, 0.0f), v(256, 0.0f), dk(256), dv(256);
        for (int i = 0; i < 128; ++i) k[i] = 1.0f;          // K group 0: amax 1 -> scale 2^-8
        k[128] = 448.0f;                                    // K group 1: amax 448 -> scale 1
        for (int i = 0; i < 128; ++i) v[i] = 2.0f;          // V group 0: amax 2 -> scale 2^-7
        v[128] = 0.5f;                                      // V group 1: amax 0.5 -> scale 2^-9
        std::vector<uint8_t> row(kKvRowBytes, 0xAA);
        quantize_kv_row(k.data(), v.data(), row.data());
        float scales[4];
        std::memcpy(scales, row.data() + 512, sizeof scales);
        check(scales[0] == 0.00390625f && scales[1] == 1.0f && scales[2] == 0.0078125f && scales[3] == 0.001953125f,
              "528-byte KV row scales are per-128 upward powers of two");
        check(row[0] == 0x78, "K[0]=1.0 * 256 = 256 encodes E4M3 0x78");
        check(row[128] == 0x7E, "K[128]=448 with scale 1 encodes 0x7e");
        check(row[256] == 0x78, "V[0]=2.0 / 2^-7 = 256 encodes 0x78");
        dequantize_kv_row(row.data(), dk.data(), dv.data());
        check(near(dk[0], 1.0f, 1e-6f) && near(dk[128], 448.0f, 1e-3f) && near(dv[0], 2.0f, 1e-6f),
              "dequantized KV reproduces the exact representable values");
        // zero row: scale 0, code 0 (no NaN from 0 * 0)
        std::vector<float> z(256, 0.0f);
        std::vector<uint8_t> zrow(kKvRowBytes, 0xFF);
        quantize_kv_row(z.data(), z.data(), zrow.data());
        bool zok = true;
        for (int i = 0; i < 512; ++i) zok = zok && zrow[(size_t) i] == 0;
        float zs[4];
        std::memcpy(zs, zrow.data() + 512, sizeof zs);
        check(zok && zs[0] == 0 && zs[1] == 0 && zs[2] == 0 && zs[3] == 0, "zero KV row has scale 0 and zero codes");
    }
    // ---- 132-byte FP8 indexer rows
    {
        std::vector<float> normed(128, 0.0f);
        for (int i = 0; i < 128; ++i) normed[i] = (float) (i - 64) * 0.5f;   // amax 32 -> scale 2^-4? 32/448=0.0714 -> 0.125
        std::vector<uint8_t> row(kIndexerRowBytes, 0xAA);
        quantize_indexer_row(normed.data(), row.data());
        float scale;
        std::memcpy(&scale, row.data() + 128, 4);
        const Scale want = scale_from_amax(32.0f, kIndexerAmaxFloor);
        check(scale == want.scale, "indexer row scale is the upward power of two of amax/448");
        std::vector<float> deq(128);
        dequantize_indexer_row(row.data(), deq.data());
        float maxrel = 0.0f;
        for (int i = 0; i < 128; ++i)
            if (normed[i] != 0.0f)
                maxrel = std::fmax(maxrel, std::fabs(deq[i] - normed[i]) / std::fabs(normed[i]));
        check(maxrel <= 0.0625f + 1e-5f, "indexer dequantization relative error is within E4M3's 1/16 half-step");
        // zero vector
        std::vector<float> z(128, 0.0f);
        std::vector<uint8_t> zrow(kIndexerRowBytes, 0xFF);
        quantize_indexer_row(z.data(), zrow.data());
        float zscale;
        std::memcpy(&zscale, zrow.data() + 128, 4);
        bool zcodes = true;
        for (int i = 0; i < 128; ++i) zcodes = zcodes && zrow[(size_t) i] == 0;
        check(zcodes && zscale == 0.0f, "zero indexer row has zero scale/codes");
    }
    // ---- fused indexer LayerNorm + BF16 rounding + FP8 quantization
    {
        std::vector<float> raw(128, 5.0f);
        std::vector<uint16_t> w(128), b(128);
        for (int i = 0; i < 128; ++i) {
            w[(size_t) i] = (uint16_t) 0x3F80;   // 1.0 BF16
            b[(size_t) i] = (uint16_t) 0x3F80;   // 1.0 BF16
        }
        std::vector<uint8_t> row(kIndexerRowBytes);
        quantize_indexer_norm_row(raw.data(), w.data(), b.data(), 1e-6f, row.data());
        float scale;
        std::memcpy(&scale, row.data() + 128, 4);
        check(scale == 0.00390625f && row[0] == 0x78, "constant input layernorm+bias=1 quantizes to 1.0");
        for (int i = 0; i < 128; ++i) {
            w[(size_t) i] = 0;
            b[(size_t) i] = 0;
        }
        std::vector<uint8_t> zrow(kIndexerRowBytes, 0xFF);
        quantize_indexer_norm_row(raw.data(), w.data(), b.data(), 1e-6f, zrow.data());
        float zscale;
        std::memcpy(&zscale, zrow.data() + 128, 4);
        bool zcodes = true;
        for (int i = 0; i < 128; ++i) zcodes = zcodes && zrow[(size_t) i] == 0;
        check(zcodes && zscale == 0.0f, "zero layernorm output quantizes to zero scale/codes");
    }
    // ---- cache byte math at 262,144 tokens
    {
        const CacheBytes c = cache_bytes(262144, 8, 1);
        check(c.target_kv_bf16 == 2147483648ull, "BF16 target KV 2.0000 GiB at 262K");
        check(c.target_idx_bf16 == 536870912ull, "BF16 target indexer 0.5000 GiB at 262K");
        check(c.target_kv_fp8 == 1107296256ull, "FP8 target KV 528 B rows = 1.03125 GiB");
        check(c.target_idx_fp8 == 276824064ull, "FP8 target indexer 132 B rows = 0.2578125 GiB");
        check(c.mtp_kv_bf16 == 268435456ull && c.mtp_idx_bf16 == 67108864ull && c.mtp_idx_fp8 == 34603008ull,
              "MTP cache byte sizes (BF16 KV 0.25 GiB, BF16 indexer 64 MiB, FP8 indexer 33 MiB)");
        check(c.total_bf16_target_only() == 2684354560ull, "BF16 target total 2.5000 GiB");
        check(c.total_fp8_target_only() == 1384120320ull, "FP8 target total 1.2890625 GiB");
        check(c.total_bf16() == 3019898880ull, "BF16 target+MTP total 2.8125 GiB");
        check(c.total_fp8() == 1687158784ull, "FP8 target+MTP total 1.5712891 GiB");
        const size_t save_target = c.total_bf16_target_only() - c.total_fp8_target_only();
        const size_t save_total = c.total_bf16() - c.total_fp8();
        check(save_target == 1300234240ull, "target-only saving 1,300,234,240 bytes (1.211 GiB)");
        check(save_total == 1332740096ull, "target+MTP saving 1,332,740,096 bytes (1.241 GiB)");
        check(save_total / 3342336 == 398, "total saving in whole expert slots");
        check(save_target / 3342336 == 389, "target-only saving in whole expert slots");
    }
    if (failures) {
        std::printf("%d FAILURE(S)\n", failures);
        return 1;
    }
    std::printf("all fp8 cache checks passed\n");
    return 0;
}
