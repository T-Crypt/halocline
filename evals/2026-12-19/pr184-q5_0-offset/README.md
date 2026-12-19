# PR #184: Q5_0 expert dot offset, GPU gates (2026-12-19)

Card: RTX 4090, driver 615.78.08, 350 W, on aphotic under a berth training lease. Builds: CUDA 13.5, Release, sm_89,
built on omarchy and run from the same paths. REF is main `4275fc5`; NEW is this branch at `5b41e99`.

## GPU suite (`ctest -L gpu -j 1`, NEW)

127 of 130 pass, including the new `native_expert_parity_q5_0_offset`. The three that do not pass fail the same way
on main `4275fc5`:

- `host_registration_test` and `checkpoint_transfer_test`: the RLIMIT_MEMLOCK cap from #179. PR #196 fixes it.
- `generate_prompt_test`: not run, because the build machine's Python path does not exist on the card host.

Output: `ctest-gpu.txt`.

## Sparse KLD (`halocline-bench --quality 100 --seed 1 -- --kv int8`, ABBA: ref1, new1, new2, ref2)

Pack `QFN-UD-IQ4_XS-v3.1-compat-mtp-vision.halo`, base `flashnext-bf16-base.kld`. Paired over 100 chunks:

| run | PPL | mean KLD | top-1 % | paired dKLD vs REF [95% CI] |
|---|---|---|---|---|
| REF (ref1 = ref2) | 3.2341 | 0.08183 | 90.53 | reference |
| NEW (new1 = new2) | 3.2290 | 0.08149 | 90.45 | -0.00034 [-0.00132, +0.00064] |

Each build repeats to the bit (ref1 against ref2 and new1 against new2: +0.00000). The interval of the difference
contains 0, so the fix moves KLD by less than this gate resolves; it does not make it worse. Files: `paired-*.md`,
`env.txt` (binary hashes, run times).
