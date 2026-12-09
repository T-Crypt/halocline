# Qwen4-35B-A3B BF16 against its own base: the floor without quantization, 2026-12-09

Issue #42's 2026-12-07 run found that any change to llama.cpp's arithmetic on the UD-Q8_K_XL weights costs about
0.0175 mean KLD against a base written from those same weights (`evals/2026-12-07/a3b-q8kxl-same-weights`). This run
asks the same question of the BF16 weights, which carry no quantization: score the BF16 GGUF against the BF16 base that
it wrote, once in the base's own batch shape and twice with the arithmetic changed.

- Weights: `unsloth/Qwen4-35B-A3B-GGUF` BF16 @ `85a51187`. The 113 GB GGUF was scratch and was deleted after the run.
- Base: `qwen4-35b-a3b-bf16-base.kld`, the base of `evals/2026-12-05/a3b-q6kxl-kld-vs-llamacpp` and of every A3B KLD
  row (sha256 `ca42cdb0a114c9192e6f854279725ed74be09ea43d91fbdcf082574b2d70f641`, checked at the start of the run).
  wikitext-2, 100 chunks of 512 tokens, 255 scored positions per chunk.
- llama.cpp `fb8774a79`, the build that wrote the base: `-ngl 99 -fa on -ot per_layer_token_embd=CPU --n-cpu-moe 40
  -c 512 -t 16`. BF16 needs 40 expert layers on the CPU to fit.
- RTX 4090, Berth booking `b292` (06:10 to 06:39 MST). Lowest available RAM during the run: 53,290 MiB.

## Result

| arm | what changes against the base | chunks | mean KLD | median | max | same top-1 |
|---|---|---|---|---|---|---|
| BZ | nothing: `-b 8192 -ub 8192`, the base's batch shape | 1-16 | 0.000000 ± 0.000000 | 0.000000 | 0.000058 | 99.975 ± 0.025% |
| BB | `-b 2048 -ub 2048`: 4 sequences per batch instead of 16 | 1-20 | 0.016183 ± 0.000832 | 0.004274 | 1.5638 | 95.529 ± 0.289% |
| BN | `--no-op-offload`: the CPU's experts run on the CPU | 1-20 | 0.013585 ± 0.000587 | 0.003918 | 1.0332 | 95.490 ± 0.291% |

The same arms on UD-Q8_K_XL against its own base, from `evals/2026-12-07/a3b-q8kxl-same-weights`:

| arm | weights | chunks | mean KLD | same top-1 |
|---|---|---|---|---|
| zero control | Q8 | 1-16 | 0.000000 | 100.000% |
| another batch shape | Q8 | 17-20 | 0.0180 | 94.41% |
| another batch shape (BB) | BF16 | 1-20 | 0.016183 ± 0.000832 | 95.529% |
| `--no-op-offload` | Q8 | 1-20 | 0.017348 ± 0.000729 | 94.647% |
| `--no-op-offload` (BN) | BF16 | 1-20 | 0.013585 ± 0.000587 | 95.490% |
| Q8 against the BF16 base (L1) | Q8 | 1-100 | 0.021203 ± 0.000398 | 94.016% |

## What it shows

1. **The floor belongs to the model, not to Q8.** With no quantization at all, changing only llama.cpp's arithmetic
   costs 0.0136 to 0.0162 mean KLD and flips about 4.5% of top-1 tokens. Q8 weights cannot be the cause.
2. **The BF16 floor is lower than the Q8 floor.** On the same 20 chunks and the same flag, `--no-op-offload` costs
   0.01359 on BF16 and 0.01735 on Q8: 0.0038 ± 0.0009 apart, about four standard errors. The two runs are not paired,
   and the arms differ in one more setting (`--n-cpu-moe` 40 against 26). The cause is untested.
3. **Q8's excess over the floor is 0.005 to 0.008.** Q8 against the BF16 base scores 0.0212 (L1). The BF16 floor arms
   score 0.0136 and 0.0162. KLD does not add, so this difference is a bound on what Q8 rounding costs on this gate, not
   a subtraction.
4. **The base reads back almost exactly, not bit for bit.** In its own batch shape, BF16 lands at mean KLD 0 to six
   decimals, but the maximum is 0.000058 and one position in 4,080 flips its top-1 token. The Q8 zero control was
   exact. The one recipe difference this run can name is `--n-cpu-moe 40` here against 10 when the base was written.
   The effect is three orders of magnitude below the floor, so the floor figures stand.
5. **The UD-Q6_K_XL engine gap is inside the spread of lossless paths.** Halocline 0.02690 against llama.cpp 0.03053
   (`evals/2026-12-05/a3b-q6kxl-kld-vs-llamacpp`) is 0.0036 apart. Two lossless changes to llama.cpp's arithmetic on
   BF16 (BB and BN) land 0.0026 apart from each other. The Q6 gap does not show an engine difference.

## Next

- Count routing flips directly (experiment P in `docs/internal/research/qwen4-a3b-plans-2026-12/quality-floor.md`):
  per position, how often the top-8 expert set differs between two llama.cpp runs, and whether those positions carry
  the KLD. A lower BF16 floor fits the router story if Q8's rounding moves more router inputs near a decision edge.
- Repeat BN with `--n-cpu-moe 26` to remove the one setting that differs from the Q8 arm.
- Issue #43, the per-layer fp32 reference, is still the way to measure arithmetic error before the router.

## Files

- `llama-BZ.txt`, `llama-BB.txt`, `llama-BN.txt`: llama-perplexity output.
- `steps.sh`: the three arms; `run.log`: the wrapper's log; `summary.txt`: the means it wrote. Paths are reduced to
  file names.
