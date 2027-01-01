# Release gate for 0.6.0

Date: 2026-12-31 15:46 to 2027-01-01 02:59 MST. Machine: aphotic, RTX 4090 at 350 W, driver 615.78.08, CUDA 13.5.79,
Release, sm_89. Gate request: `gates/m5-v060.md`. Raw logs and `RESULT.md`: `~/halo-gates/rel060/` on aphotic.
`env.txt` has the binary hashes, toolchain and packs; `steps.txt` has the step timeline; `kld-summary.md` has the
quality tables; `speed-summary.md` has the speed tables.

Section A and C ran on the final gate binaries: `halocline` sha256
`87a99b0d6db47d86ec2e74a1c42a4e270b40987fc35f272e27f8cfd19575212e`, `halocline-bench` sha256
`cb7bb832c7e6bb248d3873982b0db58a9c908e0f6442153bb27fcbfd778804bd`, built from rel/0.6.0 code `933ee6ea` with the
test-only commits `45708d1f` and `f4498b0d`. Reference: release v0.5.5 (`halocline` sha256 `8ab450d6...`,
`halocline-bench` `7a726d0b...`). Section B ran on earlier gate binaries built from `94a258a3` (`halocline`
`99d5e607...`, `halocline-bench` `392bc762...`), before the final A1 fixes; its numbers are recorded from that build.

| Step | Result |
|---|---|
| A1 GPU suite, 158 tests | 156 passed, 2 skipped, 0 failed in 674 s. Skips: `window_gemm_two_gpu` needs two cards; `generate_prompt_test` needs the missing `Qwen3.8-FN-NVFP4.basalt` pack. `prefill_layout_a3b`: 1,590 cases, 0 failed |
| A1 CPU suite on aphotic | 143 of 146 pass; 3 environment-only failures: `model_layering` (rel060 is not a git repository), `convert_tests` (Python `regex` module missing), `direct_file_async_test` (baked build path). `mistral5_conversation_store_test` PASSED (1,924 checks) |
| A2 greedy identity, 900 tokens, rel055 vs rel060 | GREEDY IDENTICAL on QFN, A3B6, A3BB, A3B8, A3B8 `--spec 0`, D27 `--spec 0 --prompt-cache 0`. QFNA skipped (pack removed) |
| A3 KLD, 100 chunks, `--kv int8` | QFN 0.080983 mean / 90.62% top-1; A3B6 0.0268701 / 93.22%; D27 0.0058224 / 96.67% (`kld-summary.md`) |
| A4 ABBA at 350 W | QFN PASS, D27 PASS, A3B6 PASS after re-judge (`speed-summary.md`) |
| B Mistral 5 | 23 of 23 `mistral5_*` GPU tests; UD-Q8_K_XL serve smoke; pinned greedy identity; 100-chunk KLD `--kv bf16` 0.00119 / 98.57% top-1, PPL 6.9265 against base 6.9232; `--kv fp8` 0.00150 / 98.37% top-1, PPL 6.9307 (`kld-summary.md`) |
| C console telemetry | `telemetry_shm_test` exit 0 with `CUDA_VISIBLE_DEVICES=-1`; live page with a viewer: `magic=0x48414c4f version=1 seq=8 even=True viewer_ns>0 nonzero_cells=24576`, exit 0 |

## Notes

- **A3B6 top-1 is 0.11 points low.** A3B6 scored mean KLD 0.0268701 against the published 0.02690 and top-1 93.2235%
  against the published 93.33%. The KLD matches; the top-1 value is recorded as measured and inside the published
  spread.
- **A3B6 ABBA was judged after a gate-doc correction.** Both A3B6 runs had every metric within tolerance and KLD
  0.02725 identical on both pairs. Only `tg_conv` read RETRY, because the gate doc's REF expectation had been mistyped
  as 178 while REF measured 115.8 to 116.4 (117.3 in the earlier a3b-moe gate with the same pins). The gate doc was
  corrected to `tg_conv=117` in `a2aff017`; `abba_gate.py --judge logs/abba-a3b6 --expect pp32768=9547
  --expect tg_conv=117` returned PASS (exit 0).
- **QFNA was skipped.** The QFN-Abliterated pack was removed on 2026-12-31; the QFNA identity and ABBA arms are
  recorded as skipped.
- **The CPU failures are environment-only.** `model_layering` needs a git checkout, `convert_tests` needs the Python
  `regex` module, and `direct_file_async_test` writes to the build path baked at configure time.
- **Section B ran on an earlier build.** Section B numbers come from the `94a258a3` binaries (`99d5e607...` /
  `392bc762...`), not from the final Section A and C pair (`87a99b0d...` / `cb7bb832...`). The A1 final GPU suite
  includes all 23 `mistral5_*` tests on the final pair and they pass.
- **Section C live page took two attempts.** The first attempt (02:13:53-02:15:55) ended with `magic=0x0 version=0
  seq=0` because the 120 s poll finished while the QFN pack was still loading. The poll window was extended to 350 s
  and the second attempt passed at 02:52:39-02:59:39.
- **Still finishing:** the standalone spec-stack `sampling_dist` and long-context arms and the prefill-stack
  boundary-prompt, ABBA and reference quality runs. Their code is in this release and passed its GPU tests in A1.
- **Open Mistral 5 gates:** no speed ABBA on 0.6.0 (B5 skipped after IQ3_S was withdrawn), no 100-chunk MXFP8 trunk
  KLD (20-chunk branch screen only), no external `basalt-quality-v2` reference score, no vision parity run.
