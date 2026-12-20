# Card gates for PRs #186, #187, #188, #190 and #193 together

Date: 2026-12-19. Machine: aphotic, RTX 4090, power limit 350 W, driver 615.78.08. Build: CUDA 13.5 (nvcc from
`/var/tmp/halo-cuda/p135`), Release, sm_89, built on omarchy and copied to aphotic. Every run held the card through a
berth training lease; nothing else used the GPU.

- REF: main `4275fc5`.
- NEW: main `4275fc5` with the five PR heads merged as merge commits, in the order #186, #187, #188, #190, #193. No
  conflicts.

## Results

| gate | result | file |
|---|---|---|
| GPU suite (`ctest -L gpu -j 1`) | 126 of 129 pass. The 3 others fail the same way on REF (see below). | `ctest-gpu-summary.txt` |
| Greedy identity, `--spec 0` | identical on Flash-Next (`QFN-UD-IQ4_XS-v3.1-compat-mtp-vision`), A3B (`Qwen4-35B-A3B-UD-Q6_K_XL-v3.1-vision`) and dense 27B (`Qwen3.8-27B-UD-Q4_K_XL-vision`), 900 of 900 tokens each | `identity-spec0.txt` |
| SASS, per function | 2756 of 2758 REF functions identical, 2 changed, 6 new, 0 removed. Every change is in a source a PR touches. | `sass-report.txt`, `sass-compare.funcs.txt` |
| Speed ABBA, Flash-Next, 32K prompt, `--kv int8` | no change outside the REF spread (below) | `speed-summary.md`, `speed-raw.txt`, `speed-env.txt` |

The three suite failures on both trees: `host_registration_test` and `checkpoint_transfer_test` (the memlock cap
that #196 fixed after `4275fc5`) and `generate_prompt_test` (not run: it looks for the build host's Python path).

SASS changes: `q_post_kernel<false>` and `q_post_kernel<true>` in `qsa_dec_fused.cu` (#193); new
`native_q6_k_staged_kernel<5..8,8>` in `native_mmvq.cu` (#190); new `mmvf_multi_if_kernel<4>`, `<8>` in
`native_bf16.cu` (#193). `prefill/kernels.cu` (#186) and `q6k_head.cu` (#190) keep every function identical.
#187 and #188 change no CUDA source.

## Speed

Decode tokens per second, REF1 / NEW1 / NEW2 / REF2:

| test | REF1 | NEW1 | NEW2 | REF2 |
|---|---|---|---|---|
| tg conv | 143.0 | 140.5 | 141.3 | 143.7 |
| tg struct | 278.7 | 277.2 | 277.8 | 282.1 |
| tg prose | 150.5 | 146.3 | 146.2 | 144.2 |
| prompt 32K (engine) | 5940 | 5933 | 5917 | 5946 |

Struct, prose and prompt fall inside the REF spread. Conv is 1.7% lower, but it is not the same work: NEW wrote 1040
tokens and REF 852 (both stop on end of text). With speculation on, greedy text depends on draft window timing
(issue #204), so the conv rows compare different texts. This run shows no speed gain and no speed loss from the five
PRs on single-request decode. #187 changes batch scheduling, which a single request does not exercise.

## Not covered

- Batch serving speed for #187.
- KLD: not run. With `--spec 0` the greedy text is identical, and the SASS changes are new kernels or the
  `RopeArgs` path that the identity run exercises.

## Scripts

`run-gpu-suite.sh`, `run-identity.sh` (`IDENTITY_ARGS="--spec 0"` passes `--spec 0` to both engines through
`tools/greedy_identity.py`), `run-speed-ab.sh`.
