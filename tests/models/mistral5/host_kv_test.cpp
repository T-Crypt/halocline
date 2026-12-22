// tests/models/mistral5/host_kv_test.cpp - host-only byte accounting for Mistral 5 --kv-host.
#include "halo/models/mistral5/host_kv.hpp"
#include "halo/models/mistral5/fp8_cache.hpp"

#include <cstdio>
#include <cstdint>

namespace {
using namespace halo::models::mistral5;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
}  // namespace

int main() {
    namespace h = host_kv;
    constexpr int64_t k64k = 65536;
    constexpr int64_t k1m = 1048576;
    constexpr int kLayers = 8;
    constexpr int kDim = 256;
    constexpr int kTopK = 2048;
    constexpr size_t kRowFp8 = fp8::kKvRowBytes;

    check(h::bf16_row_bytes(kDim) == 1024, "BF16 K+V row is 1024 bytes");
    check(h::target_bytes(k64k, kLayers, kRowFp8) == 8ull * 65536 * 528, "64K FP8 target KV bytes");
    check(h::target_bytes(k1m, kLayers, h::bf16_row_bytes(kDim)) == 8ull * 1048576 * 1024,
          "1M BF16 target KV bytes");
    check(h::mtp_bytes(k1m, kDim) == 1048576ull * 1024, "1M BF16 MTP KV bytes");

    const fp8::CacheBytes b = fp8::cache_bytes(k1m, kLayers, 1);
    check(h::host_bytes(k1m, kLayers, true, true, kDim, kRowFp8) ==
              static_cast<uint64_t>(b.target_kv_fp8 + b.mtp_kv_bf16),
          "1M FP8 host bytes match the packed target KV plus BF16 MTP KV");
    check(h::host_bytes(k1m, kLayers, false, true, kDim, kRowFp8) ==
              static_cast<uint64_t>(b.target_kv_bf16 + b.mtp_kv_bf16),
          "1M BF16 host bytes match target and MTP KV");
    check(h::host_bytes(k64k, kLayers, true, true, kDim, kRowFp8) ==
              static_cast<uint64_t>(fp8::cache_bytes(k64k, kLayers, 1).target_kv_fp8 +
                                    fp8::cache_bytes(k64k, kLayers, 1).mtp_kv_bf16),
          "64K FP8 host bytes match target and MTP KV");
    check(h::host_bytes(k64k, kLayers, true, false, kDim, kRowFp8) ==
              static_cast<uint64_t>(fp8::cache_bytes(k64k, kLayers, 0).target_kv_fp8),
          "64K FP8 target-only host bytes exclude MTP");

    check(h::scratch_bytes(false, false, kTopK, kDim, kRowFp8) == 2ull * 2048 * 256 * 2,
          "BF16 target scratch is two K/V planes");
    check(h::scratch_bytes(false, true, kTopK, kDim, kRowFp8) == 2ull * 2048 * 256 * 2,
          "BF16 target and MTP share the two K/V scratch planes");
    check(h::scratch_bytes(true, false, kTopK, kDim, kRowFp8) == 2048ull * 528 + 2048ull * 4,
          "FP8 target scratch is the row buffer plus identity ids");
    check(h::scratch_bytes(true, true, kTopK, kDim, kRowFp8) ==
              2048ull * 528 + 2048ull * 4 + 2ull * 2048 * 256 * 2,
          "FP8 target plus MTP needs both scratch layouts");
    check(h::scratch_bytes(true, false, kTopK, kDim, kRowFp8, 4) ==
              4ull * (2048ull * 528 + 2048ull * 4),
          "four-row FP8 target scratch holds four row buffers and identity ids");
    check(h::scratch_bytes(false, false, kTopK, kDim, kRowFp8, 4, 4) ==
              4ull * 2ull * 2048 * 256 * 2,
          "four-row BF16 target scratch holds four K and four V planes");
    check(h::scratch_bytes(true, false, 0, kDim, kRowFp8) == 0 &&
              h::host_bytes(0, kLayers, true, true, kDim, kRowFp8) == 0,
          "zero context has no host or scratch bytes");
    check(h::stage_bytes(k1m, true, kDim, kRowFp8) == 1048576ull * 528,
          "1M FP8 staging is one layer's 528-byte rows");
    check(h::stage_bytes(k1m, false, kDim, kRowFp8) == 1048576ull * 1024,
          "1M BF16 staging is one layer's two 512-byte planes");
    check(h::stage_bytes(0, true, kDim, kRowFp8) == 0, "zero context has no staging bytes");

    if (failures) {
        std::printf("%d FAILURE(S)\n", failures);
        return 1;
    }
    std::printf("mistral5_host_kv_test: ok\n");
    return 0;
}
