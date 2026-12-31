# Mistral 5 reference FP8 KV and indexer cache (`--kv fp8`, 2026-12-17)

`--kv fp8` selects the reference serving cache layout; the default stays the original BF16 layout (`--kv bf16`,
`--kv fp16`, or empty) with unchanged math and greedy output.

## Formats (reference `sparse_mqa_fp8_cache.py`, `indexer.py`)

- Target sparse MQA KV (8 layers): 528-byte row `[K e4m3(256) | V e4m3(256) | 4 fp32 power-of-two scales]`.
  Per 128-value group: `amax = max(|x|)` on the BF16-rounded projection output, `scale = ceil_pow2(amax / 448)`
  (bit trick `(bits + 0x7fffff) & 0x7f800000`), `code = clamp(x / scale, -448, 448)` in E4M3 RNE. A zero group has
  scale 0 and zero codes. Scales are stored as fp32: K group0, K group1, V group0, V group1.
- Target DSA indexer (8 layers): 132-byte row `[k e4m3(128) | fp32 scale]`. The fused kernel rounds the linear
  output to BF16, computes LayerNorm 1e-6 with BF16 weight/bias, rounds the normed output to BF16, then applies the
  same upward power-of-two scale (`amax_floor = 0.0`) and E4M3 RNE quantization. Indexer query q (4 heads x 128) is
  quantized per head with the same UE8M0 ceiling scale; `weights_out = bf16(weight) * q_scale * weights_scale`
  (`weights_scale = 1/sqrt(512)`), and score = `sum_h weights_out[h] * relu(dot(q_fp8[h], k_fp8) * k_scale)`.
- MTP (when drafted): KV cache stays BF16 (1024 B/token, `mtp.dsa.fp8_kv_cache=false`), MTP indexer cache is the
  132-byte FP8 row (64 B/row saved; `mtp.dsa.fp8_indexer=true`).
- Floors: this checkpoint's `params.json` omits `dsa_fp8_kv_cache_scale_floor` and
  `dsa_fp8_indexer_{q,k}_amax_floor`; the reference config builder maps absent keys to 0.0. Constants live in
  `include/halo/models/mistral5/fp8_cache.hpp` (`kKvScaleFloor = 0`, `kIndexerAmaxFloor = 0`).

## Byte math at 262,144 tokens (verified by `mistral5_fp8_cache_test`)

| Cache | BF16 | FP8 (`--kv fp8`) |
|---|---:|---:|
| Target KV (8 layers) | 2,147,483,648 B | 1,107,296,256 B (528 B rows) |
| Target indexer (8 layers) | 536,870,912 B | 276,824,064 B (132 B rows) |
| Target total | 2,684,354,560 B (2.5000 GiB) | 1,384,120,320 B (1.2891 GiB) |
| MTP KV | 268,435,456 B (BF16) | 268,435,456 B (BF16) |
| MTP indexer | 67,108,864 B (BF16) | 34,603,008 B (FP8) |
| Target + MTP total | 3,019,898,880 B (2.8125 GiB) | 1,687,158,784 B (1.5713 GiB) |

Target-only saving is 1,300,234,240 B (1.211 GiB = 13 more expert blobs per layer at 3,342,336 B/blob over 28
layers); with MTP the saving is 1,332,740,096 B (1.241 GiB = 14 more expert slots per layer). The engine allocates
caches before sizing the expert cache, so the freed VRAM goes directly to slots.

## CPU tests and GPU checks to run

- `ctest -R mistral5_fp8_cache_test` (host): E4M3 rounding/saturation, power-of-two scales, 528/132-byte row
  helpers, fused indexer LayerNorm, and all cache byte math.
- `ctest -L gpu -R mistral5_fp8_cache_gpu_test` (card, not run here): kernels `store_sparse_kv_fp8`,
  `store_indexer_k_norm_fp8`, `quantize_indexer_q_fp8`, `indexer_scores_fp8`, `sparse_attn_fp8` against CPU
  references.
- On aphotic with the card free: run a control binary vs new binary `--serve` greedy identity on the text pack with
  no `--kv` (default BF16 must be identical), then `--kv fp8` 8K load/chat smoke and check the engine log line
  `KV cache: fp8 528/132-byte reference rows ...`, expert slot count, VRAM free, and `INFO kv=fp8`; then the KLD
  gate against the frozen base (`branches/halo-mistral/scripts/KLD_BASE.md`) for the `--kv fp8` arm (greedy
  identity is not claimed with `--kv fp8`; it changes numerics).
